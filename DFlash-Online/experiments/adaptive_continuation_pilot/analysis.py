"""Fixed serving, whole-response mechanism and prospective forecast comparisons."""

from collections import defaultdict
import hashlib

import numpy as np

from experiments.continuation_credit_cpu.prediction import _features, _losses, _sample_weights
from experiments.continuation_credit_cpu.records import paired_block
from experiments.opencode_native_comparison.analysis import _interval
from experiments.repair_conditional_kl_pilot.analysis import _reduce_requests, TIMES
from experiments.repair_conditional_kl_pilot.evaluation import COUNT_FIELDS
from .discount import predict_discount


METHODS = ('TAIL', 'CONST', 'ADAPT')
CONTRASTS = (('ADAPT', 'CONST'), ('ADAPT', 'TAIL'), ('CONST', 'TAIL'))
SEED = 20261128
ORDERS = (
    (('TAIL', 'CONST', 'ADAPT'), ('ADAPT', 'CONST', 'TAIL')),
    (('CONST', 'ADAPT', 'TAIL'), ('TAIL', 'ADAPT', 'CONST')),
    (('ADAPT', 'TAIL', 'CONST'), ('CONST', 'TAIL', 'ADAPT')),
)
MECHANISM_METRICS = ('Y_full', 'beyond_K', 'crossed_next', 'useful_repair', 'lost_prefix')
ROLES = ('HIGH', 'LOW', 'NO_ERROR')


def complete_generation_accounting(rows):
    """All 18 balanced activations, including their two separate warmups."""
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['activation']].append(row)
    if len(rows) != 1188 or set(grouped) != set(range(18)):
        raise ValueError('Require 1152 scored executions and36 warmups across18 activations')
    warmup_ids = {row['request_id'] for row in rows if row['phase'] == 'warmup'}
    if len(warmup_ids) != 2:
        raise ValueError('Require exactly two separate warmup requests')
    groups = {}
    for activation, records in grouped.items():
        repeat, group = divmod(activation // 3, 2)
        method = ORDERS[repeat][group][activation % 3]
        if any((row['repeat'], row['group'], row['method']) != (repeat, group, method)
               for row in records):
            raise ValueError('Serving order differs from the prescribed balanced table')
        scored = [row for row in records if row['phase'] == 'scored']
        warmups = [row for row in records if row['phase'] == 'warmup']
        identifiers = frozenset(row['request_id'] for row in scored)
        if (len(scored) != 64 or len(identifiers) != 64 or len(warmups) != 2
                or {row['request_id'] for row in warmups} != warmup_ids):
            raise ValueError('An activation lost or duplicated scheduled work')
        if group in groups and groups[group] != identifiers:
            raise ValueError('Serving groups changed across checkpoints or repeats')
        groups[group] = identifiers
    if groups[0] & groups[1] or (groups[0] | groups[1]) & warmup_ids:
        raise ValueError('Scored groups and warmups must be disjoint')
    return dict(scored=1152, warmups=36, activations=18, returned=1188, valid=1188)


def summarize_serving(rows, *, expected_requests=128):
    """Average repeats within requests, then use shared paired bootstrap draws."""
    paired = _reduce_requests(rows, expected_requests=expected_requests, methods=METHODS)
    accounting = complete_generation_accounting(rows) if expected_requests == 128 else None
    draws = np.random.Generator(np.random.PCG64(SEED)).integers(
        0, len(paired), size=(10000, len(paired)))
    values = {arm: {key: np.asarray([row[arm][key] for row in paired], dtype=np.float64)
                    for key in (*TIMES, *COUNT_FIELDS)} for arm in METHODS}
    totals = {}
    for arm, metrics in values.items():
        sums = {key: float(value.sum()) for key, value in metrics.items()}
        calls = sums['verification_calls']
        for name, key in (('native_accepted_per_call', 'native_accepted_draft_tokens'),
                          ('stop_clipped_accepted_per_call', 'accepted_draft_tokens'),
                          ('committed_per_call', 'committed_progress')):
            sums[name] = sums[key] / calls if calls else None
        sums['repeat_totals'] = {key: [sum(row[arm]['repeat_times'][key][repeat] for row in paired)
                                      for repeat in range(3)] for key in TIMES}
        sums['termination_counts'] = {reason: sum(row[arm]['finish_reason'] == reason for row in paired)
                                     for reason in ('eos', 'length')}
        totals[arm] = sums
    contrasts = {}
    for candidate, baseline in CONTRASTS:
        comparison = dict(candidate=candidate, baseline=baseline)
        for key in (*TIMES, 'verification_calls'):
            current, reference = values[candidate][key], values[baseline][key]
            sign = -1 if key == 'verification_calls' else 1
            name = 'verification_call_reduction_pct' if sign < 0 else key + '_degradation_pct'
            with np.errstate(divide='ignore', invalid='ignore'):
                point = sign * 100 * (current.sum() / reference.sum() - 1)
                samples = sign * 100 * (current[draws].sum(1) / reference[draws].sum(1) - 1)
            comparison[name] = _interval(point, samples)
        differences = values[baseline]['verification_calls'] - values[candidate]['verification_calls']
        comparison.update(wins=int((differences > 0).sum()), regressions=int((differences < 0).sum()),
            ties=int((differences == 0).sum()), gross_calls_saved=int(np.maximum(differences, 0).sum()),
            gross_calls_added=int(np.maximum(-differences, 0).sum()), net_calls_saved=int(differences.sum()))
        comparison['time_request_outcomes'] = {}
        for key in TIMES:
            differences = values[baseline][key] - values[candidate][key]
            comparison['time_request_outcomes'][key] = dict(wins=int((differences > 0).sum()),
                regressions=int((differences < 0).sum()), ties=int((differences == 0).sum()))
        contrasts[candidate + '_vs_' + baseline] = comparison
    practical = {}
    for candidate in ('CONST', 'ADAPT'):
        latency = contrasts[candidate + '_vs_TAIL']['request_latency_s_degradation_pct']
        practical[candidate] = dict(observed_rule_met=latency['value'] <= .1,
            degradation_bound_supported=latency['ci95'][1] <= .1,
            speed_improvement_supported=latency['ci95'][1] < 0)
    return dict(requests=len(paired), paired=paired, totals=totals, contrasts=contrasts,
        practical=practical, generation_accounting=accounting,
        bootstrap=dict(seed=SEED, generator='PCG64', draws=10000, unit='paired whole request',
            input_order=[row['request_id'] for row in paired],
            draw_sha256=hashlib.sha256(draws.astype('<i8', copy=False).tobytes()).hexdigest(),
            shared_across_contrasts_and_metrics=True, percentiles='linear2.5/97.5',
            scope='Fixed endpoints on a reused development panel; repeats are not training seeds'))


def paired_readout_rows(bindings, parent, children):
    """Reuse PR67 native roles and full-prefix labels at identical saved anchors."""
    if set(children) != set(METHODS):
        raise ValueError('Mechanism comparison requires TAIL,CONST,ADAPT')
    expected = {binding['record_id'] for binding in bindings}
    if len(expected) != len(bindings) or set(parent) != expected or any(set(v) != expected for v in children.values()):
        raise ValueError('Mechanism response identities or coverage changed')
    blocks, followers = {arm: [] for arm in METHODS}, []
    for binding in sorted(bindings, key=lambda item: item['ordinal']):
        record_id, anchors = binding['record_id'], binding['anchors']
        before = parent[record_id]
        receipts = [before, *[children[arm][record_id] for arm in METHODS]]
        if (len(set(anchors)) != len(anchors) or not 0 <= len(anchors) <= 64
                or any(row['status'] != 'passed' or row['record_id'] != record_id
                       or row['anchors'] != anchors or len(row['blocks']) != len(anchors) for row in receipts)):
            raise ValueError('Readout status or saved block geometry changed')
        for arm in METHODS:
            for anchor, origin, child in zip(anchors, before['blocks'], children[arm][record_id]['blocks'], strict=True):
                row, eligible = paired_block(origin, child, response_ordinal=binding['ordinal'],
                    record_id=record_id, anchor=anchor)
                blocks[arm].append(row)
                if arm == 'TAIL':
                    followers.extend(eligible)
    return blocks, followers


def summarize_mechanism(blocks_by_arm, *, bindings=None):
    """Keep overlapping blocks within their response bootstrap cluster."""
    indexed = {arm: {(row['record_id'], row['anchor']): row for row in blocks_by_arm[arm]}
               for arm in METHODS}
    if any(len(indexed[arm]) != len(blocks_by_arm[arm]) or indexed[arm].keys() != indexed['TAIL'].keys()
           for arm in METHODS):
        raise ValueError('Mechanism rows require unique matched response/anchor pairs')
    public_ordinals = {row['record_id']: row['response_ordinal'] for row in blocks_by_arm['TAIL']}
    if bindings is not None:
        public_ordinals = {row['record_id']: row['ordinal'] for row in bindings}
    identifiers = sorted(public_ordinals)
    if not identifiers:
        return dict(status='unavailable', reason='No valid diagnostic anchors', per_response=[])
    ordinal = {record_id: i for i, record_id in enumerate(identifiers)}
    arrays = {arm: {role: {name: np.zeros(len(identifiers), dtype=np.float64)
                           for name in ('blocks', 'origin_errors', 'next_error_eligible', *MECHANISM_METRICS)}
                   for role in ROLES} for arm in METHODS}
    for key, origin in indexed['TAIL'].items():
        role = 'HIGH' if origin['high'] else 'LOW' if origin['has_error'] else 'NO_ERROR'
        for arm in METHODS:
            row = indexed[arm][key]
            if any(row[field] != origin[field] for field in ('L', 'e', 'K', 'm', 'high', 'has_error')):
                raise ValueError('Mechanism roles must remain defined by the common parent')
            values = arrays[arm][role]
            i = ordinal[key[0]]
            values['blocks'][i] += 1
            values['origin_errors'][i] += row['has_error']
            values['next_error_eligible'][i] += row['K'] < row['m']
            for metric in MECHANISM_METRICS:
                values[metric][i] += row[metric] or 0
    draws = np.random.Generator(np.random.PCG64(SEED)).integers(0, len(identifiers), size=(2000, len(identifiers)))
    groups = {}
    records = []
    for role in ROLES:
        totals = {arm: {key: int(value.sum()) for key, value in arrays[arm][role].items()} for arm in METHODS}
        for arm, row in totals.items():
            row['useful_repair_rate'] = row['useful_repair'] / row['origin_errors'] if row['origin_errors'] else None
            row['crossed_next_rate'] = row['crossed_next'] / row['next_error_eligible'] if row['next_error_eligible'] else None
        differences = {}
        for candidate, baseline in CONTRASTS:
            difference = {}
            for metric in MECHANISM_METRICS:
                values = arrays[candidate][role][metric] - arrays[baseline][role][metric]
                difference[metric] = dict(total=float(values.sum()),
                    mean_per_response=_interval(float(values.mean()), values[draws].mean(1)))
            differences[candidate + '_vs_' + baseline] = difference
        groups[role] = dict(totals=totals, contrasts=differences)
        for record_id in identifiers:
            i = ordinal[record_id]
            row = dict(record_id=record_id, response_ordinal=public_ordinals[record_id], role=role)
            row.update({arm + '_' + metric: int(value[i]) for arm in METHODS
                        for metric, value in arrays[arm][role].items()})
            records.append(row)
    return dict(status='complete', responses=len(identifiers), matched_blocks=len(indexed['TAIL']),
        groups=groups, per_response=records,
        bootstrap=dict(seed=SEED, generator='PCG64', draws=2000, unit='whole response',
            scope='Mean paired response totals; same draws across roles, endpoints and metrics; overlapping blocks are occurrences'))


def prospective_prediction(follower_rows, model, *, saved_forecasts=None):
    """Evaluate the frozen historical fit on parent features and TAIL outcomes."""
    rows = sorted(follower_rows, key=lambda row: (row['record_id'], row['anchor'], row['position']))
    if not rows:
        return dict(status='unavailable', reason='No eligible HIGH followers beyond the initial correct run',
                    eligible_rows=0, predictions=[], response_losses=[])
    identities = [(row['record_id'], row['anchor'], row['position']) for row in rows]
    if len(set(identities)) != len(rows):
        raise ValueError('Duplicate prospective follower occurrences')
    weights = _sample_weights(rows)
    target = np.asarray([row['target'] for row in rows], dtype=np.float64)
    probability = dict(CONST=np.full(len(rows), np.float32(model['constant']), dtype=np.float32),
                       ADAPT=predict_discount(_features(rows, severity=True), model))
    forecast_check = dict(source='CPU FP32 recomputation from retained parent margins',
                          saved_vs_cpu_max_abs_difference=None)
    if saved_forecasts is not None:
        forecast_rows = [(receipt['record_id'], row) for receipt in saved_forecasts.values()
                         for row in receipt['followers']]
        lookup = {(record_id, row['anchor'], row['position']): row for record_id, row in forecast_rows}
        if len(lookup) != len(forecast_rows) or set(lookup) != set(identities):
            raise ValueError('Saved parent forecasts changed eligible follower identities')
        saved = {arm: np.asarray([lookup[key]['rho_' + arm] for key in identities], dtype=np.float32)
                 for arm in ('CONST', 'ADAPT')}
        if (not all(np.isfinite(value).all() and ((0 <= value) & (value <= 1)).all() for value in saved.values())
                or not np.array_equal(saved['CONST'], probability['CONST'])):
            raise ValueError('Saved frozen forecasts are invalid or changed the constant')
        forecast_check = dict(source='Saved pre-training FP32 parent forecasts',
            saved_vs_cpu_max_abs_difference=float(np.max(np.abs(saved['ADAPT'] - probability['ADAPT']))),
            comparison_scope='Numerical diagnostic only; retained native forecast values define prediction evaluation')
        probability = saved
    if not np.isin(target, [0, 1]).all() or not all(np.isfinite(p).all() for p in probability.values()):
        raise ValueError('Invalid prospective targets or frozen predictions')
    losses = {arm: _losses(p.astype(np.float64), target) for arm, p in probability.items()}
    identifiers = sorted({row['record_id'] for row in rows})
    by_response = {record_id: np.asarray([row['record_id'] == record_id for row in rows]) for record_id in identifiers}
    response_losses = []
    response_ordinals = {row['record_id']: row['response_ordinal'] for row in rows}
    for record_id in identifiers:
        selected = by_response[record_id]
        response_losses.append(dict(response_ordinal=response_ordinals[record_id], record_id=record_id,
            **{arm + '_' + metric: float(np.average(value[selected], weights=weights[selected]))
               for arm, metrics in losses.items() for metric, value in metrics.items()}))
    draws = np.random.Generator(np.random.PCG64(SEED)).integers(0, len(identifiers), size=(2000, len(identifiers)))
    improvement = {}
    for metric in ('log_loss', 'brier'):
        differences = np.asarray([row['CONST_' + metric] - row['ADAPT_' + metric] for row in response_losses])
        improvement[metric] = _interval(float(differences.mean()), differences[draws].mean(1))
    predictions = [{**{key: value for key, value in row.items() if key != 'record_id'},
                    'sample_weight': float(weights[i]),
                    'rho_CONST': float(probability['CONST'][i]), 'rho_ADAPT': float(probability['ADAPT'][i])}
                   for i, row in enumerate(rows)]
    return dict(status='complete', eligible_rows=len(rows), eligible_blocks=len({key[:2] for key in identities}),
        eligible_responses=len(identifiers), predictions=predictions, response_losses=response_losses,
        metrics={arm: {metric: float(np.average(value, weights=weights)) for metric, value in metrics.items()}
                 for arm, metrics in losses.items()},
        ADAPT_over_CONST=improvement,
        forecast_check=forecast_check,
        bootstrap=dict(seed=SEED, generator='PCG64', draws=2000, unit='whole eligible response'),
        scope='Frozen historical native-CONTROL fit tested on new parent features and TAIL child labels; no refit or causal allocation-utility claim')


def analyze_readouts(bindings, parent, children, model, *, parent_scoring=None):
    blocks, followers = paired_readout_rows(bindings, parent, children)
    return dict(mechanism=summarize_mechanism(blocks, bindings=bindings),
                prediction=prospective_prediction(followers, model, saved_forecasts=parent_scoring))
