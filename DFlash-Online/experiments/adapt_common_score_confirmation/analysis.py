"""Paired endpoint inference for the fixed warm-continuation confirmation."""
from collections import defaultdict
import hashlib

import numpy as np

from experiments.opencode_native_comparison.analysis import _interval
from experiments.repair_conditional_kl_pilot.analysis import _reduce_requests
from experiments.repair_conditional_kl_pilot.evaluation import COUNT_FIELDS

ARMS = ('CURRENT', 'COMMON_SCORE')
EVENTS = tuple(range(7, 59))
TIMES = ('request_latency_s', 'native_generate_s', 'cache_maintenance_s', 'residual_s')
SEED, DRAWS = 20261202, 10000
ACCEPTANCE = ('native_accepted_per_call', 'committed_per_call', 'adaflash_request_mean',
              'stop_clipped_accepted_per_call')


def serving_accounting(rows, schedule, methods, expected_requests):
    """Bind every scored/warmup occurrence to the sealed activation schedule."""
    groups = defaultdict(list)
    for row in rows:
        groups[row['activation']].append(row)
    if set(groups) != set(range(len(schedule))):
        raise ValueError('Serving omitted or added an activation')
    warmups = None
    for index, slot in enumerate(schedule):
        records = groups[index]
        if any((r['repeat'], r['group'], r['method']) !=
               (slot['repeat'], slot['group'], slot['method']) for r in records):
            raise ValueError('Serving differs from the sealed order')
        scored = [r['request_id'] for r in records if r['phase'] == 'scored']
        actual_warmups = [r['request_id'] for r in records if r['phase'] == 'warmup']
        if scored != slot['request_ids'] or len(actual_warmups) != 2 or len(set(actual_warmups)) != 2:
            raise ValueError('Serving lost, duplicated or reordered scheduled requests')
        if warmups is not None and actual_warmups != warmups:
            raise ValueError('Warmup identities or order changed')
        warmups = actual_warmups
    scored_ids = {r['request_id'] for r in rows if r['phase'] == 'scored'}
    if set(warmups or ()) & scored_ids:
        raise ValueError('Warmups overlap scored requests')
    expected_scored = expected_requests * len(methods) * 3
    expected_warmups = len(schedule) * 2
    if len(rows) != expected_scored + expected_warmups:
        raise ValueError('Final serving does not cover its complete fixed budget')
    return dict(scored=expected_scored, warmups=expected_warmups, activations=len(schedule),
                completed=len(rows), valid=len(rows))


def decision(summary):
    """The unrounded point rule is independent of interval-based evidence."""
    latency = summary['contrasts']['COMMON_SCORE_vs_CURRENT']['request_latency_s_degradation_pct']
    value, bounds = latency['value'], latency['ci95']
    within = value is not None and value <= .1
    return dict(recommendation='Inconclusive' if value is None else
                'Retain COMMON_SCORE' if within else 'Retain CURRENT',
                observed_degradation_pct=value, threshold_pct=.1,
                observed_within_tolerance=within,
                degradation_bound_supported=bool(bounds and bounds[1] <= .1),
                faster_serving_supported=bool(bounds and bounds[1] < 0),
                scope='Point-estimate retention is not equivalence or demonstrated improvement.')


def summarize_serving(rows, methods, *, expected_requests=1024, schedule=None):
    methods = tuple(methods)
    if (len(set(methods)) != len(methods) or not set((*ARMS, 'F')).issubset(methods)
            or set(methods) - {'CURRENT', 'COMMON_SCORE', 'F', 'OSD', 'AREPO'}):
        raise ValueError('Require both continued endpoints, F and only declared optional baselines')
    paired = _reduce_requests(rows, expected_requests=expected_requests, methods=methods)
    accounting = serving_accounting(rows, schedule, methods, expected_requests) if schedule is not None else None
    for row in paired:
        for method in methods:
            times = row[method]['repeat_times']
            times['residual_s'] = [times['request_latency_s'][i] - times['native_generate_s'][i]
                                   - times['cache_maintenance_s'][i] for i in range(3)]
            row[method]['residual_s'] = float(np.mean(times['residual_s']))
    values = {method: {key: np.asarray([r[method][key] for r in paired], dtype=np.float64)
                       for key in (*TIMES, *COUNT_FIELDS)} for method in methods}
    draws = np.random.Generator(np.random.PCG64(SEED)).integers(0, len(paired), (DRAWS, len(paired)))
    totals, sampled = {}, {}
    for method, arrays in values.items():
        sums = {key: float(value.sum()) for key, value in arrays.items()}
        sampled[method] = {key: value[draws].sum(1) for key, value in arrays.items()}
        calls = sums['verification_calls']
        for name, key in (('native_accepted_per_call', 'native_accepted_draft_tokens'),
                          ('committed_per_call', 'committed_progress'),
                          ('stop_clipped_accepted_per_call', 'accepted_draft_tokens')):
            sums[name] = sums[key] / calls if calls else None
            with np.errstate(divide='ignore', invalid='ignore'):
                sampled[method][name] = sampled[method][key] / sampled[method]['verification_calls']
        zero_calls = int(np.count_nonzero(arrays['verification_calls'] == 0))
        # T/V is a request mean, not a ratio of totals and not pooled acceptance+1.
        with np.errstate(divide='ignore', invalid='ignore'):
            ratios = arrays['output_tokens'] / arrays['verification_calls']
        sums['adaflash_request_mean'] = float(ratios.mean()) if not zero_calls else None
        sums['zero_call_requests'] = zero_calls
        sampled[method]['adaflash_request_mean'] = ratios[draws].mean(1)
        sums['repeat_totals'] = {key: [sum(r[method]['repeat_times'][key][i] for r in paired)
                                       for i in range(3)] for key in TIMES}
        sums['termination_counts'] = {reason: sum(r[method]['finish_reason'] == reason for r in paired)
                                      for reason in ('eos', 'length')}
        sums['output_length'] = dict(min=int(arrays['output_tokens'].min()), max=int(arrays['output_tokens'].max()),
                                    mean=float(arrays['output_tokens'].mean()))
        totals[method] = sums
    comparisons = [('COMMON_SCORE', 'CURRENT')]
    comparisons += [(arm, baseline) for arm in ARMS for baseline in methods if baseline not in ARMS]
    contrasts = {}
    for candidate, baseline in comparisons:
        result = dict(candidate=candidate, baseline=baseline)
        for key in (*TIMES, 'verification_calls', 'output_tokens'):
            sign = -1 if key == 'verification_calls' else 1
            name = ('verification_call_reduction_pct' if key == 'verification_calls'
                    else 'output_tokens_change_pct' if key == 'output_tokens' else key + '_degradation_pct')
            with np.errstate(divide='ignore', invalid='ignore'):
                point = sign * 100 * (np.divide(totals[candidate][key], totals[baseline][key]) - 1)
                bootstrap = sign * 100 * (sampled[candidate][key] / sampled[baseline][key] - 1)
            result[name] = _interval(point, bootstrap)
        for key in ACCEPTANCE:
            point = (totals[candidate][key] - totals[baseline][key]
                     if totals[candidate][key] is not None and totals[baseline][key] is not None else np.nan)
            with np.errstate(invalid='ignore'):
                result[key + '_difference'] = _interval(point, sampled[candidate][key] - sampled[baseline][key])
        delta = values[baseline]['verification_calls'] - values[candidate]['verification_calls']
        result.update(wins=int((delta > 0).sum()), regressions=int((delta < 0).sum()), ties=int((delta == 0).sum()),
                      gross_calls_saved=int(np.maximum(delta, 0).sum()), gross_calls_added=int(np.maximum(-delta, 0).sum()),
                      net_calls_saved=int(delta.sum()))
        result['time_request_outcomes'] = {key: dict(
            wins=int((values[candidate][key] < values[baseline][key]).sum()),
            regressions=int((values[candidate][key] > values[baseline][key]).sum()),
            ties=int((values[candidate][key] == values[baseline][key]).sum())) for key in TIMES}
        contrasts[candidate + '_vs_' + baseline] = result
    contrasts['COMMON_SCORE_vs_CURRENT']['request_latency_s_degradation_pct']['status'] = 'prespecified_primary'
    summary = dict(status='complete', requests=len(paired), methods=list(methods), totals=totals, paired=paired,
                   contrasts=contrasts, generation_accounting=accounting,
                   bootstrap=dict(seed=SEED, draws=DRAWS, generator='PCG64', unit='paired whole request',
                       input_order=[r['request_id'] for r in paired], shared_across_metrics=True,
                       draw_sha256=hashlib.sha256(draws.astype('<i8', copy=False).tobytes()).hexdigest(),
                       percentiles='linear 2.5/97.5; three repeats averaged within each request'),
                   acceptance_scope='Counts use one validated trajectory. T/V includes initial target token; zero-call requests make that mean undefined rather than silently excluded.')
    summary['assessment'] = decision(summary)
    return summary
