"""Final two-arm decision and descriptive one-event forecast transfer."""

from collections import defaultdict
import hashlib

import numpy as np

from experiments.adaptive_continuation_pilot.analysis import prospective_prediction
from experiments.continuation_credit_cpu.records import paired_block
from experiments.opencode_native_comparison.analysis import _interval
from experiments.repair_conditional_kl_pilot.analysis import _reduce_requests
from experiments.repair_conditional_kl_pilot.evaluation import COUNT_FIELDS


ARMS = ('TAIL', 'ADAPT')
STAGES = (4, 16, 32, 58)
SEED = 20261128
TIMES = ('request_latency_s', 'native_generate_s', 'cache_maintenance_s', 'residual_s')
ROLES = ('HIGH', 'LOW', 'NO_ERROR')
PREFIX_METRICS = ('Y_full', 'useful_repair', 'lost_prefix', 'beyond_K', 'crossed_next')


def serving_accounting(rows):
    """Only completed scheduled slots enter this check; attempts stay separate."""
    groups = defaultdict(list)
    for row in rows:
        groups[row['activation']].append(row)
    if len(rows) != 6192 or set(groups) != set(range(24)):
        raise ValueError('Require6144scored/48warmup completions across24activations')
    panel_groups, warmups = {}, set()
    for slot, records in groups.items():
        repeat, inner = divmod(slot, 8)
        group, position = divmod(inner, 2)
        expected = ARMS[((repeat + group) % 2 + position) % 2]
        if any(row['repeat'] != repeat or row['group'] != group or row['method'] != expected for row in records):
            raise ValueError('Balanced final serving order changed')
        scored = [row['request_id'] for row in records if row['phase'] == 'scored']
        heated = [row['request_id'] for row in records if row['phase'] == 'warmup']
        if len(scored) != 256 or len(set(scored)) != 256 or len(heated) != 2 or len(set(heated)) != 2:
            raise ValueError('An activation lost a scored request or warmup')
        if group in panel_groups and panel_groups[group] != scored:
            raise ValueError('A final panel group changed order between activations')
        panel_groups[group] = scored
        warmups.update(heated)
    panel = [request for group in range(4) for request in panel_groups[group]]
    if len(set(panel)) != 1024 or len(warmups) != 2 or set(panel) & warmups:
        raise ValueError('Final panel groups and warmups are not distinct')
    return dict(scored=6144, warmups=48, activations=24, completed=6192, valid=6192)


def summarize_serving(rows, *, expected_requests=1024):
    paired = _reduce_requests(rows, expected_requests=expected_requests, methods=ARMS)
    accounting = serving_accounting(rows) if expected_requests == 1024 else None
    for row in paired:
        for arm in ARMS:
            times = row[arm]['repeat_times']
            times['residual_s'] = [times['request_latency_s'][i] - times['native_generate_s'][i]
                                   - times['cache_maintenance_s'][i] for i in range(3)]
            row[arm]['residual_s'] = float(np.mean(times['residual_s']))
    arrays = {arm: {key: np.asarray([row[arm][key] for row in paired], dtype=np.float64)
                    for key in (*TIMES, *COUNT_FIELDS)} for arm in ARMS}
    draws = np.random.Generator(np.random.PCG64(SEED)).integers(
        0, len(paired), size=(10000, len(paired)))
    totals = {}
    for arm, values in arrays.items():
        totals[arm] = {key: float(value.sum()) for key, value in values.items()}
        calls = totals[arm]['verification_calls']
        totals[arm].update(
            native_accepted_per_call=totals[arm]['native_accepted_draft_tokens'] / calls if calls else None,
            stop_clipped_accepted_per_call=totals[arm]['accepted_draft_tokens'] / calls if calls else None,
            committed_per_call=totals[arm]['committed_progress'] / calls if calls else None,
            repeat_totals={key: [sum(row[arm]['repeat_times'][key][i] for row in paired) for i in range(3)]
                           for key in TIMES},
            termination_counts={key: sum(row[arm]['finish_reason'] == key for row in paired)
                                for key in ('eos', 'length')})
    contrast = dict(candidate='ADAPT', baseline='TAIL')
    for key in (*TIMES, 'verification_calls'):
        candidate, baseline = arrays['ADAPT'][key], arrays['TAIL'][key]
        sign = -1 if key == 'verification_calls' else 1
        name = 'verification_call_reduction_pct' if sign == -1 else key + '_degradation_pct'
        with np.errstate(divide='ignore', invalid='ignore'):
            point = sign * 100 * (candidate.sum() / baseline.sum() - 1)
            samples = sign * 100 * (candidate[draws].sum(1) / baseline[draws].sum(1) - 1)
        contrast[name] = _interval(point, samples)
    difference = arrays['TAIL']['verification_calls'] - arrays['ADAPT']['verification_calls']
    contrast.update(wins=int((difference > 0).sum()), regressions=int((difference < 0).sum()),
        ties=int((difference == 0).sum()), gross_calls_saved=int(np.maximum(difference, 0).sum()),
        gross_calls_added=int(np.maximum(-difference, 0).sum()), net_calls_saved=int(difference.sum()))
    contrast['time_request_outcomes'] = {key: dict(
        wins=int((arrays['ADAPT'][key] < arrays['TAIL'][key]).sum()),
        regressions=int((arrays['ADAPT'][key] > arrays['TAIL'][key]).sum()),
        ties=int((arrays['ADAPT'][key] == arrays['TAIL'][key]).sum())) for key in TIMES}
    latency = contrast['request_latency_s_degradation_pct']
    selected = 'ADAPT' if latency['value'] <= .1 else 'TAIL'
    decision = dict(selected=selected, observed_degradation_pct=latency['value'], threshold_pct=.1,
        criterion='Unrounded observed summed complete-request mean latency degradation <=+0.1%',
        degradation_bound_supported=latency['ci95'][1] <= .1,
        speed_improvement_supported=latency['ci95'][1] < 0,
        uncertainty='Confidence bounds are separate; no significance or secondary-metric veto is added')
    return dict(requests=len(paired), paired=paired, totals=totals,
        contrasts={'ADAPT_vs_TAIL': contrast}, decision=decision, generation_accounting=accounting,
        bootstrap=dict(seed=SEED, generator='PCG64', draws=10000, unit='paired whole request',
            input_order=[row['request_id'] for row in paired], percentiles='linear2.5/97.5',
            draw_sha256=hashlib.sha256(draws.astype('<i8', copy=False).tobytes()).hexdigest(),
            shared_across_metrics=True),
        timing_scope='Residual=request-native-cache; measured components may overlap; no clipping')


def within_trajectory(blocks, bindings):
    """Aggregate one arm's origins; zero-anchor responses remain in its cohort."""
    indices = {row['record_id']: i for i, row in enumerate(sorted(bindings, key=lambda row: row['record_id']))}
    ordinals = {row['record_id']: row['ordinal'] for row in bindings}
    names = ('blocks', 'origin_errors', 'next_error_eligible', *PREFIX_METRICS)
    values = {role: {name: np.zeros(len(indices)) for name in names} for role in ROLES}
    for row in blocks:
        role = 'HIGH' if row['high'] else 'LOW' if row['has_error'] else 'NO_ERROR'
        i = indices[row['record_id']]
        values[role]['blocks'][i] += 1
        values[role]['origin_errors'][i] += row['has_error']
        values[role]['next_error_eligible'][i] += row['K'] < row['m']
        for name in PREFIX_METRICS:
            values[role][name][i] += row[name] or 0
    draws = np.random.Generator(np.random.PCG64(SEED)).integers(
        0, len(indices), size=(2000, len(indices)))
    groups, per_response = {}, []
    for role, metrics in values.items():
        totals = {name: int(value.sum()) for name, value in metrics.items()}
        totals['useful_repair_rate'] = totals['useful_repair'] / totals['origin_errors'] if totals['origin_errors'] else None
        totals['crossed_next_rate'] = totals['crossed_next'] / totals['next_error_eligible'] if totals['next_error_eligible'] else None
        groups[role] = dict(totals=totals, mean_per_response={name: _interval(float(value.mean()), value[draws].mean(1))
            for name, value in metrics.items() if name in PREFIX_METRICS})
        for record_id, i in indices.items():
            per_response.append(dict(record_id=record_id, response_ordinal=ordinals[record_id], role=role,
                **{name: int(value[i]) for name, value in metrics.items()}))
    return dict(status='complete', responses=len(indices), blocks=len(blocks), groups=groups,
        per_response=per_response, bootstrap=dict(seed=SEED, draws=2000, generator='PCG64', unit='whole response'),
        scope='Within-trajectory before/after observations; different arms do not share a common origin or feedback cohort')


def analyze_stage(stage, model):
    """One endpoint transition, with TAIL-only prospective forecast labels."""
    bindings, blocks, followers = stage['bindings'], [], []
    if (len(bindings) != 16 or len({row['record_id'] for row in bindings}) != 16
            or any(row['anchors'] != sorted(set(row['anchors'])) or len(row['anchors']) > 32 for row in bindings)):
        raise ValueError('Require16 distinct responses with at most32 fixed native anchors')
    for binding in bindings:
        record_id = binding['record_id']
        before, after = stage['before'][record_id], stage['after'][record_id]
        if any(receipt['status'] != 'passed' or receipt['record_id'] != record_id
               or receipt['anchors'] != binding['anchors']
               or len(receipt['blocks']) != len(binding['anchors']) for receipt in (before, after)):
            raise ValueError('Readout identity or fixed before/after anchor geometry changed')
        for anchor, parent, child in zip(binding['anchors'], before['blocks'], after['blocks'], strict=True):
            row, eligible = paired_block(parent, child, response_ordinal=binding['ordinal'], record_id=record_id, anchor=anchor)
            blocks.append(row)
            followers.extend(eligible)
    result = dict(arm=stage['arm'], event=stage['event'], mechanism=within_trajectory(blocks, bindings))
    if stage['arm'] == 'TAIL':
        result['prediction'] = prospective_prediction(followers, model, saved_forecasts=stage['forecasts'])
    return result, blocks, followers


def summarize_diagnostics(stages, model):
    """Accept eight load_stage dictionaries, or a run root containing them."""
    if not isinstance(stages, list):
        from .readout import load_stage
        stages = [load_stage(stages, arm, event) for arm in ARMS for event in STAGES]
    if {(row['arm'], row['event']) for row in stages} != {(arm, event) for arm in ARMS for event in STAGES} or len(stages) != 8:
        raise ValueError('Require both own trajectories at all four fixed stages')
    results, pooled = [], {arm: dict(blocks=[], bindings=[]) for arm in ARMS}
    followers, forecasts = [], {}
    for stage in sorted(stages, key=lambda row: (row['event'], row['arm'])):
        result, blocks, eligible = analyze_stage(stage, model)
        results.append(result)
        # Public pooled ordinals identify the stage as well as its local response.
        offset = STAGES.index(stage['event']) * 16
        pooled[stage['arm']]['blocks'].extend(dict(row, response_ordinal=offset + row['response_ordinal']) for row in blocks)
        pooled[stage['arm']]['bindings'].extend(dict(row, ordinal=offset + row['ordinal']) for row in stage['bindings'])
        if stage['arm'] == 'TAIL':
            followers.extend(dict(row, response_ordinal=offset + row['response_ordinal']) for row in eligible)
            forecasts.update(stage['forecasts'])
    for arm, rows in pooled.items():
        if len({row['record_id'] for row in rows['bindings']}) != 64:
            raise ValueError('The four stages must retain64 distinct responses per trajectory')
    return dict(stages=results, pooled_mechanism={arm: within_trajectory(**rows) for arm, rows in pooled.items()},
        pooled_prediction=prospective_prediction(followers, model, saved_forecasts=forecasts),
        scope='Descriptive pooled transitions at the predictor\'s fixed128-update horizon; no refit or common-feedback causal contrast')
