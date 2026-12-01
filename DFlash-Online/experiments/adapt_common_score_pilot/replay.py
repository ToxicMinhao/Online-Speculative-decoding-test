"""Five CPU allocation views on the same retained shared-parent observations.

Only pre-E5 JSON observations and the already fitted P5/J5 are read. The replay
never loads draft parameters, fits a predictor, or reads post-event outcomes.
"""

import csv
from itertools import combinations
import json
from pathlib import Path
import resource
import time

import numpy as np
import torch

from experiments.adapt_low_continuation_cpu.allocation import (
    _check_coefficients, _chunk_moment, _geometry, graded_coefficients,
    generalized_scores_from_margins,
)
from experiments.adapt_online_refresh_pilot.readout import choose_inputs
from experiments.adaptive_continuation_pilot.readout import score_parent_receipt, validate_receipt
from online_feedback.adaptive_continuation import FrozenDiscount, adaptive_scores_from_margins
from online_feedback.common_continuation import common_pool_coefficients
from online_feedback.continuation_repair import high_pool_coefficients
from online_feedback.storage import write_json

VIEWS = ('BETA', 'CURRENT', 'JOINT_GATED', 'JOINT_SOFT', 'COMMON_SCORE')
RTOL, ATOL = 5e-6, 2e-7
QUANTILES = (0., .05, .25, .5, .75, .95, 1.)


def _quantiles(values, prefix):
    values = np.asarray(values, dtype=np.float64)
    return {f'{prefix}_p{round(100*q):02d}': float(np.quantile(values, q)) if len(values) else None
            for q in QUANTILES}


@torch.no_grad()
def score_response(receipt, current_model, joint_model):
    """Return repair and response rows; each view allocates one whole response."""
    geometry = _geometry(receipt)
    inputs = [geometry[key] for key in ('margins', 'correct', 'valid')]
    current = adaptive_scores_from_margins(*inputs, FrozenDiscount('ADAPT', current_model))
    joint = generalized_scores_from_margins(*inputs, FrozenDiscount('ADAPT', joint_model))
    repair, beta, native = geometry['repair'], geometry['beta'], geometry['native']
    high = joint['high'][repair]
    budget = native['kplus_W1'] + native['kplus_W2']
    scores = dict(CURRENT=current['score'], JOINT_GATED=joint['score'],
                  JOINT_SOFT=joint['score'], COMMON_SCORE=joint['score'], BETA=joint['score'])
    coefficients, moments = {}, {}
    for view in VIEWS:
        all_scores = scores[view]
        q_high = _chunk_moment(geometry['block_beta'] * joint['high'] * all_scores)
        q_low = _chunk_moment(geometry['block_beta'] * joint['low'] * all_scores)
        moments[view] = q_high + q_low
        if view == 'BETA':
            coefficient = beta.clone()
        elif view in ('CURRENT', 'JOINT_GATED'):
            coefficient, _, _ = high_pool_coefficients(beta, high, all_scores[repair], native, q_high)
        elif view == 'JOINT_SOFT':
            coefficient = graded_coefficients(beta, high, all_scores[repair], native, q_high, q_low)
        else:
            coefficient = common_pool_coefficients(beta, all_scores[repair],
                budget=budget, weighted_score=q_high + q_low)
        if view != 'COMMON_SCORE':
            _check_coefficients(coefficient, beta, high)
        coefficients[view] = coefficient

    # Preserve the original independent CURRENT entry point and physical chunks.
    binding = dict(ordinal=0, anchors=receipt['anchors'])
    oracle = score_parent_receipt(receipt, binding, {
        'CONST': FrozenDiscount('CONST', current_model),
        'ADAPT': FrozenDiscount('ADAPT', current_model)})
    expected = torch.tensor(oracle['allocations'].get('ADAPT', {}).get('coefficients', []))
    torch.testing.assert_close(coefficients['CURRENT'], expected, rtol=RTOL, atol=ATOL)
    torch.testing.assert_close(geometry['denominator'], torch.tensor(oracle['denominator']),
                               rtol=2e-6, atol=ATOL)
    if len(beta):
        u, ratio = joint['score'][repair], coefficients['COMMON_SCORE'] / beta
        order = torch.argsort(u, stable=True)
        tolerance = ATOL + RTOL * ratio[order][:-1].abs()
        if bool((ratio[order][1:] < ratio[order][:-1] - tolerance).any()):
            raise ValueError('COMMON_SCORE ratios are not monotone in continuation score')

    pool = ('EMPTY' if not len(beta) else 'ALL_HIGH' if bool(high.all())
            else 'ALL_LOW' if not bool(high.any()) else 'MIXED')
    blocks, responses = [], []
    for view in VIEWS:
        coefficient, u = coefficients[view], scores[view][repair]
        responses.append(dict(view=view, repair_count=len(beta), high_count=int(high.sum()),
            low_count=int((~high).sum()), pool=pool, B=float(budget),
            D_R=float(geometry['denominator']), Q=float(moments[view]),
            coefficient_sum=float(coefficient.sum()),
            mass_error=float(coefficient.sum() - budget),
            singleton=len(beta) == 1,
            equal_scores=bool(len(u) and (u == u[0]).all()),
            all_scores_zero=bool(len(u) and (u == 0).all())))
        for offset, block_index in enumerate(repair.nonzero().flatten().tolist()):
            blocks.append(dict(view=view, block_index=block_index,
                anchor=receipt['anchors'][block_index], role='HIGH' if high[offset] else 'LOW',
                first_error=int(geometry['first'][block_index]), beta=float(beta[offset]),
                score=float(u[offset]), coefficient=float(coefficient[offset]),
                ratio=float(coefficient[offset] / beta[offset]),
                effective_coefficient=float(coefficient[offset] / geometry['denominator'])))
    return blocks, responses


def summarize(blocks, responses):
    """Descriptive FP64 summaries of realized FP32 allocation coefficients."""
    score_rows, coefficient_rows = [], []
    for view in VIEWS:
        for role in ('ALL', 'HIGH', 'LOW'):
            rows = [r for r in blocks if r['view'] == view and (role == 'ALL' or r['role'] == role)]
            beta = np.asarray([r['beta'] for r in rows])
            scores = np.asarray([r['score'] for r in rows])
            budget = float(beta.sum())
            mean = float(beta @ scores / budget) if budget else None
            score_rows.append(dict(view=view, role=role, repairs=len(rows), beta_sum=budget,
                score_source='P5' if view == 'CURRENT' else 'J5',
                zero_scores=int((scores == 0).sum()),
                zero_fraction=float((scores == 0).mean()) if len(rows) else None,
                beta_weighted_zero_fraction=float(beta[scores == 0].sum() / budget) if budget else None,
                beta_weighted_mean=mean,
                beta_weighted_std=float(np.sqrt(beta @ (scores - mean)**2 / budget)) if budget else None,
                **_quantiles(scores, 'score')))
            coefficient_rows.append(dict(view=view, role=role, repairs=len(rows), beta_sum=budget,
                coefficient_sum=sum(r['coefficient'] for r in rows),
                **_quantiles([r['ratio'] for r in rows], 'ratio')))

    by_view = {(r['record_id'], r['anchor'], r['view']): r for r in blocks}
    by_response = {(r['record_id'], r['view']): r for r in responses}
    records = sorted({r['record_id'] for r in responses})
    movement, movement_responses, crossovers, prevalence = [], [], [], []
    for reference, candidate in combinations(VIEWS, 2):
        local_rows = []
        for record in records:
            row = by_response[record, candidate]
            selected = [r for r in blocks if r['record_id'] == record and r['view'] == candidate]
            changes = [(r, r['coefficient'] - by_view[record, r['anchor'], reference]['coefficient'])
                       for r in selected]
            moved = .5 * sum(abs(change) for _, change in changes)
            summary = dict(record_id=record, candidate=candidate, reference=reference,
                repair_count=len(changes), B=row['B'], moved_mass=moved,
                moved_share=moved / row['B'] if row['B'] else 0.)
            for role in ('HIGH', 'LOW'):
                net = sum(change for r, change in changes if r['role'] == role)
                summary[role + '_signed_mass'] = net
                summary[role + '_signed_share'] = net / row['B'] if row['B'] else 0.
            local_rows.append(summary)
        total = sum(row['B'] for row in local_rows)
        moved = sum(row['moved_mass'] for row in local_rows)
        movement.append(dict(candidate=candidate, reference=reference, responses=len(local_rows),
            B=total, moved_mass=moved, moved_share=moved / total if total else 0.,
            **{role + '_signed_mass': sum(r[role + '_signed_mass'] for r in local_rows) for role in ('HIGH', 'LOW')},
            **{role + '_signed_share': sum(r[role + '_signed_mass'] for r in local_rows) / total if total else 0.
               for role in ('HIGH', 'LOW')}))
        movement_responses.extend(local_rows)

    for view in VIEWS:
        selected = [r for r in responses if r['view'] == view]
        prevalence.append(dict(view=view, responses=len(selected),
            **{field: sum(bool(r[field]) for r in selected) for field in ('singleton', 'equal_scores', 'all_scores_zero')},
            **{pool: sum(r['pool'] == pool for r in selected) for pool in ('EMPTY', 'MIXED', 'ALL_HIGH', 'ALL_LOW')}))
        for record in records:
            local = [r for r in blocks if r['view'] == view and r['record_id'] == record]
            high = np.asarray([r['ratio'] for r in local if r['role'] == 'HIGH'])
            low = np.asarray([r['ratio'] for r in local if r['role'] == 'LOW'])
            delta = low[:, None] - high[None, :]
            tolerance = ATOL + RTOL * np.abs(high[None, :])
            crossovers.append(dict(view=view, record_id=record, high_low_pairs=delta.size,
                low_above_high=int((delta > tolerance).sum()), high_above_low=int((delta < -tolerance).sum()),
                tied_within_tolerance=int((np.abs(delta) <= tolerance).sum()),
                maximum_low_minus_high=float(delta.max()) if delta.size else None))
    return dict(SCORES=score_rows, COEFFICIENTS=coefficient_rows, MOVEMENT=movement,
        MOVEMENT_RESPONSES=movement_responses, CROSSOVERS=crossovers, PREVALENCE=prevalence)


def _read(path):
    return json.loads(Path(path).read_text())


def load_inputs(reference_root):
    """Authenticate common pre-E5 geometry without loading any post-E5 file."""
    root = Path(reference_root)
    current_state = _read(root / 'arms/CURRENT/events/event_005/STATE.json')
    joint_state = _read(root / 'arms/JOINT_SOFT/events/event_005/STATE.json')
    joint_model = _read(root / 'sealed/J5.json')
    if (current_state['event'] != 5 or current_state['predictor_version'] != 'P5'
            or joint_state['predictor_version'] != 'J5' or joint_state['predictor_model'] != joint_model):
        raise ValueError('Replay must use the retained E5 P5 and exact saved J5')
    stages = {}
    for arm in ('CURRENT', 'JOINT_SOFT'):
        directory = root / f'arms/{arm}/events/event_005/diagnostics'
        bindings, status = _read(directory / 'BINDINGS.json'), _read(directory / 'before.json')
        if (bindings['status'] != 'sealed' or bindings['event'] != 5
                or bindings['input_indices'] != choose_inputs()['5'] or len(bindings['features']) != 64
                or status['status'] != 'completed' or status['phase'] != 'before' or status['event'] != 5):
            raise ValueError('Incomplete or changed shared-parent replay bindings')
        receipts = []
        for binding in bindings['features']:
            name = f"{binding['ordinal']:03d}.json"
            if name not in status['receipts']:
                raise ValueError('Shared-parent receipt is missing from the completed boundary')
            receipt = _read(directory / 'before' / name)
            validate_receipt(receipt, binding, 'event005_before')
            receipts.append((binding, receipt))
        stages[arm] = receipts
    for (left_binding, left), (right_binding, right) in zip(stages['CURRENT'], stages['JOINT_SOFT'], strict=True):
        for field in ('ordinal', 'source_index', 'record_id', 'anchors'):
            if left_binding[field] != right_binding[field]:
                raise ValueError('Shared-parent replay bindings differ between PR73 arms')
        for field in ('record_id', 'anchors', 'blocks', 'input_shape', 'target_features_shape', 'geometry'):
            if left[field] != right[field]:
                raise ValueError('PR73 pre-E5 observations differ: ' + field)
    return stages['CURRENT'], current_state['predictor_model'], joint_model


def run_replay(reference_root, output_root):
    """Write compact five-view tables; return a CPU-only execution receipt."""
    started = time.perf_counter()
    output = Path(output_root)
    output.mkdir(parents=True, exist_ok=False)
    receipts, current_model, joint_model = load_inputs(reference_root)
    blocks, responses = [], []
    for binding, receipt in receipts:
        local_blocks, local_responses = score_response(receipt, current_model, joint_model)
        identity = {key: binding[key] for key in ('record_id', 'source_index', 'ordinal')}
        blocks.extend(dict(row, **identity) for row in local_blocks)
        responses.extend(dict(row, **identity) for row in local_responses)
    tables = dict(REPAIR_ALLOCATIONS=blocks, RESPONSE_ALLOCATIONS=responses, **summarize(blocks, responses))
    for name, rows in tables.items():
        with (output / (name + '.csv')).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else [])
            writer.writeheader()
            writer.writerows(rows)
    result = dict(status='completed', reference_root=str(reference_root), output_root=str(output),
        responses=len(receipts), blocks=sum(len(receipt['blocks']) for _, receipt in receipts),
        repairs=sum(r['view'] == 'BETA' for r in blocks), views=list(VIEWS),
        tables={name: len(rows) for name, rows in tables.items()},
        shared_before_observations_exact=True, current_parity=True, common_ratios_monotone=True,
        predictor_fit_calls=0, checkpoint_loads=0, draft_forwards=0, optimizer_steps=0, generations=0,
        predictor_versions=dict(CURRENT='P5', JOINT='J5'),
        observation_scope='PR73 shared-parent pre-E5 only; at most64 diagnostic anchors per response',
        arithmetic='FP32 coefficients; FP64 descriptive summaries of realized coefficients',
        outcome_gate=False, wall_s=time.perf_counter() - started,
        process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
    write_json(output / 'REPLAY.json', result)
    return result
