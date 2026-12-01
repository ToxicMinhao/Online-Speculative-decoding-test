"""Joint pre-event forecasts and matched labels on the inherited readout path."""

from functools import partial
import time

import numpy as np
import torch

from experiments.adapt_low_continuation_cpu.allocation import (
    _geometry, _chunk_moment, _check_coefficients, graded_coefficients,
    generalized_scores_from_margins,
)
from experiments.adapt_low_continuation_cpu.records import expanded_block, FEATURE_RTOL, FEATURE_ATOL
from experiments.adapt_online_refresh_pilot import readout as original
from experiments.adapt_online_refresh_pilot.predictor import make_bucket
from experiments.continuation_credit_cpu.prediction import _losses, _sample_weights
from online_feedback.adaptive_continuation import FrozenDiscount, adaptive_scores_from_margins
from online_feedback.continuation_repair import high_pool_coefficients


@torch.no_grad()
def score_predictions(receipt, binding, discounts, predictor_version, *, shadow_model, shadow_version, low_constant):
    """Save production FP32 vectors before any post-event outcomes are available."""
    started = time.perf_counter()
    geometry = _geometry(receipt)
    margins, correct, valid = (geometry[key] for key in ('margins', 'correct', 'valid'))
    joint = generalized_scores_from_margins(margins, correct, valid, discounts['ADAPT'])
    shadow = adaptive_scores_from_margins(margins, correct, valid, FrozenDiscount('ADAPT', shadow_model))
    repairs, beta = geometry['repair'], geometry['beta']
    high = joint['high'][repairs]
    Q_H = _chunk_moment(geometry['block_beta'] * joint['high'] * joint['score'])
    Q_L = _chunk_moment(geometry['block_beta'] * joint['low'] * joint['score'])
    candidate = graded_coefficients(beta, high, joint['score'][repairs], geometry['native'], Q_H, Q_L)
    current_Q = _chunk_moment(geometry['block_beta'] * shadow['high'] * shadow['score'])
    current, _, _ = high_pool_coefficients(beta, high, shadow['score'][repairs], geometry['native'], current_Q)
    _check_coefficients(candidate, beta, high)
    block_rows, followers = [], []
    for index, (anchor, parent) in enumerate(zip(binding['anchors'], receipt['blocks'], strict=True)):
        # The parent-as-child call supplies the unchanged raw feature definitions.
        # Its temporary labels are discarded: only the post-event join makes targets.
        block, eligible = expanded_block(parent, parent, response_ordinal=binding['ordinal'],
                                         record_id=binding['record_id'], anchor=anchor)
        block_rows.append(dict(anchor=anchor, role=block['role'],
            **{key: block[key] for key in ('L', 'e', 'K', 'm', 'high', 'pattern', 'pattern_stratum')},
            scores=dict(JOINT_SOFT=float(joint['score'][index]), CURRENT=float(shadow['score'][index]))))
        for source in eligible:
            position = source['position']
            features = joint['features'][index, position].cpu().tolist()
            np.testing.assert_allclose(features, source['features'], rtol=FEATURE_RTOL, atol=FEATURE_ATOL)
            if not bool(joint['eligible'][index, position]):
                raise ValueError('Expanded scalar cohort and production eligibility disagree')
            row = {key: value for key, value in source.items() if key not in ('target', 'features')}
            joint_probability = float(joint['discounts'][index, position])
            # The HIGH shadow sees the same feature vectors and future outcomes.
            current_probability = float(shadow['discounts'][index, position]) if source['role'] == 'HIGH' else None
            row.update(features=features, joint_probability=joint_probability,
                current_probability=current_probability, constant_probability=float(np.float32(low_constant)),
                rho_JOINT=joint_probability, rho_CURRENT=current_probability,
                shadow_version=shadow_version)
            followers.append(row)
    if len(followers) != int(joint['eligible'].sum()):
        raise ValueError('Expanded saved forecast lost an eligible occurrence')
    denominator = geometry['denominator']
    allocations = {name: dict(coefficients=coefficients.tolist(),
                             effective_coefficients=(coefficients / denominator).tolist())
                   for name, coefficients in (('JOINT_SOFT', candidate), ('CURRENT', current))}
    return dict(record_id=receipt['record_id'], response_ordinal=binding['ordinal'],
        predictor_version=predictor_version, shadow_version=shadow_version,
        low_constant=float(np.float32(low_constant)), blocks=block_rows, followers=followers,
        allocations=allocations, denominator=float(denominator),
        repair_budget=float(geometry['native']['kplus_W1'] + geometry['native']['kplus_W2']),
        repair_anchors=[anchor for anchor, selected in zip(binding['anchors'], repairs.tolist(), strict=True) if selected],
        scope='At most64 diagnostic anchors; expanded HIGH+LOW forecasts before training',
        draft_forwards=0, head_projections=0, wall_s=time.perf_counter() - started)


def read_boundary(trainer, bindings, output, *, phase, event, p0_model=None,
                  deployed_model=None, predictor_version=None, shadow_model=None,
                  shadow_version=None, low_constant=None):
    """Use the exact existing read-only native loop with only a new CPU scorer."""
    scorer = None
    if phase == 'before':
        if shadow_model is None or shadow_version is None or low_constant is None:
            raise ValueError('Joint pre-event readout needs CURRENT shadow and past-LOW constant')
        scorer = partial(score_predictions, shadow_model=shadow_model, shadow_version=shadow_version,
                         low_constant=low_constant)
    return original.read_boundary(trainer, bindings, output, phase=phase, event=event,
        p0_model=p0_model, deployed_model=deployed_model, predictor_version=predictor_version, score_fn=scorer)


def prospective_metrics(rows):
    result = {}
    for role, reference in (('LOW', 'constant_probability'), ('HIGH', 'current_probability')):
        selected = [row for row in rows if row['role'] == role]
        if not selected:
            result[role] = dict(status='unavailable', reason='no eligible followers')
            continue
        weights = _sample_weights(selected)
        weights /= weights.sum()
        target = np.asarray([row['target'] for row in selected], dtype=np.float64)
        metrics = dict(status='scored_before_refresh', followers=len(selected),
            responses=len({row['record_id'] for row in selected}), label_prevalence=float(weights @ target))
        for name, field in (('JOINT', 'joint_probability'), ('REFERENCE', reference)):
            probability = np.asarray([row[field] for row in selected], dtype=np.float64)
            metrics[name] = {key: float(weights @ values) for key, values in _losses(probability, target).items()}
        metrics['improvement'] = {key: metrics['REFERENCE'][key] - metrics['JOINT'][key]
                                  for key in ('log_loss', 'brier')}
        result[role] = metrics
    return result


def complete_transition(directory, *, event):
    """Join post-event prefix reachability to the exact saved joint forecasts."""
    data = original.load_stage(directory, event=event)
    rows, blocks, responses = [], [], []
    for binding in data['bindings']:
        record = binding['record_id']
        before, after = data['before'][record], data['after'][record]
        forecast = data['forecasts'][record]
        if (forecast['record_id'] != record or forecast['response_ordinal'] != binding['ordinal']
                or forecast['predictor_version'] != data['predictor_version']):
            raise ValueError('Joint forecast belongs to another pre-event response/version')
        predictions = {(row['anchor'], row['position']): row for row in forecast['followers']}
        if len(predictions) != len(forecast['followers']):
            raise ValueError('Duplicated joint pre-event forecast')
        expected = set()
        for anchor, parent, child in zip(binding['anchors'], before['blocks'], after['blocks'], strict=True):
            block, followers = expanded_block(parent, child, response_ordinal=binding['ordinal'],
                                              record_id=record, anchor=anchor)
            blocks.append(dict(block, event=event, source_index=binding['source_index']))
            for follower in followers:
                key = (anchor, follower['position'])
                expected.add(key)
                saved = predictions[key]
                if saved['role'] != follower['role']:
                    raise ValueError('Post-event join changed the pre-event HIGH/LOW role')
                np.testing.assert_allclose(saved['features'], follower['features'], rtol=FEATURE_RTOL, atol=FEATURE_ATOL)
                fields = ('joint_probability', 'constant_probability')
                if saved['role'] == 'HIGH':
                    fields += ('current_probability',)
                if not all(np.isfinite(saved[field]) and 0 <= saved[field] <= 1 for field in fields):
                    raise ValueError('Invalid saved joint forecast probability')
                rows.append(dict(saved, record_id=record, response_ordinal=binding['ordinal'],
                    source_index=binding['source_index'], event=event, target=follower['target'],
                    predictor_version=data['predictor_version']))
        if set(predictions) != expected:
            raise ValueError('Expanded saved forecast and matched follower cohort differ')
        responses.append(dict(record_id=record, source_index=binding['source_index'],
            response_ordinal=binding['ordinal'], anchors=binding['anchors'], forecast=forecast))
    bucket = make_bucket(f'D{event}', rows, event=event, predictor_version=data['predictor_version'],
        selected_responses=64, selected_blocks=len(blocks), paired_blocks=blocks,
        response_readouts=responses, costs=data['costs'])
    bucket['prospective_metrics'] = prospective_metrics(bucket['rows'])
    return bucket
