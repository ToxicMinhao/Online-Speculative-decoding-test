"""Prespecified paired serving and prospective same-trajectory forecast reductions."""
from collections import defaultdict
import hashlib
import numpy as np

from experiments.continuation_credit_cpu.prediction import _losses, _sample_weights
from experiments.opencode_native_comparison.analysis import _interval
from experiments.repair_conditional_kl_pilot.analysis import _reduce_requests
from experiments.repair_conditional_kl_pilot.evaluation import COUNT_FIELDS

ARMS = ('FROZEN', 'ONLINE')
SEED = 20261130
TIMES = ('request_latency_s', 'native_generate_s', 'cache_maintenance_s', 'residual_s')
PREFIX_METRICS = ('Y_full', 'useful_repair', 'lost_prefix', 'beyond_K', 'crossed_next')


def serving_accounting(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row['activation']].append(row)
    if len(rows) != 792 or set(groups) != set(range(12)):
        raise ValueError('Require 768 scored and 24 warmup completions across 12 activations')
    panel_groups, warmup_ids = {}, None
    for slot, records in groups.items():
        repeat, inner = divmod(slot, 4)
        group, position = divmod(inner, 2)
        expected = ARMS[((repeat + group) % 2 + position) % 2]
        if any((row['repeat'], row['group'], row['method']) != (repeat, group, expected)
               for row in records):
            raise ValueError('Fixed final serving order changed')
        scored = [r['request_id'] for r in records if r['phase'] == 'scored']
        warmups = [r['request_id'] for r in records if r['phase'] == 'warmup']
        if len(scored) != 64 or len(set(scored)) != 64 or len(warmups) != 2 or len(set(warmups)) != 2:
            raise ValueError('An activation lost or duplicated scheduled work')
        if group in panel_groups and panel_groups[group] != scored:
            raise ValueError('Fixed panel group order changed')
        if warmup_ids is not None and warmup_ids != warmups:
            raise ValueError('Warmup requests or order changed')
        panel_groups[group], warmup_ids = scored, warmups
    panel = panel_groups[0] + panel_groups[1]
    if len(set(panel)) != 128 or set(panel) & set(warmup_ids):
        raise ValueError('Scored groups and warmups must be disjoint')
    return dict(scored=768, warmups=24, activations=12, completed=792, valid=792)


def summarize_serving(rows, *, expected_requests=128):
    paired = _reduce_requests(rows, expected_requests=expected_requests, methods=ARMS)
    accounting = serving_accounting(rows) if expected_requests == 128 else None
    for row in paired:
        for arm in ARMS:
            t = row[arm]['repeat_times']
            t['residual_s'] = [t['request_latency_s'][i]-t['native_generate_s'][i]
                               -t['cache_maintenance_s'][i] for i in range(3)]
            row[arm]['residual_s'] = float(np.mean(t['residual_s']))
    arrays = {arm: {key: np.asarray([row[arm][key] for row in paired], dtype=np.float64)
                    for key in (*TIMES, *COUNT_FIELDS)} for arm in ARMS}
    draws = np.random.Generator(np.random.PCG64(SEED)).integers(0, len(paired), (10000, len(paired)))
    totals = {}
    for arm, values in arrays.items():
        total = {key: float(value.sum()) for key, value in values.items()}
        calls = total['verification_calls']
        for name, key in (('native_accepted_per_call', 'native_accepted_draft_tokens'),
                          ('stop_clipped_accepted_per_call', 'accepted_draft_tokens'),
                          ('committed_per_call', 'committed_progress')):
            total[name] = total[key]/calls if calls else None
        total['repeat_totals'] = {key: [sum(r[arm]['repeat_times'][key][i] for r in paired)
                                        for i in range(3)] for key in TIMES}
        total['termination_counts'] = {key: sum(r[arm]['finish_reason'] == key for r in paired)
                                       for key in ('eos', 'length')}
        totals[arm] = total
    contrast = dict(candidate='ONLINE', baseline='FROZEN')
    for key in (*TIMES, 'verification_calls'):
        candidate, baseline = arrays['ONLINE'][key], arrays['FROZEN'][key]
        sign = -1 if key == 'verification_calls' else 1
        name = 'verification_call_reduction_pct' if sign == -1 else key + '_degradation_pct'
        with np.errstate(divide='ignore', invalid='ignore'):
            point = sign*100*(candidate.sum()/baseline.sum()-1)
            samples = sign*100*(candidate[draws].sum(1)/baseline[draws].sum(1)-1)
        contrast[name] = _interval(point, samples)
    delta = arrays['FROZEN']['verification_calls']-arrays['ONLINE']['verification_calls']
    contrast.update(wins=int((delta > 0).sum()), regressions=int((delta < 0).sum()),
        ties=int((delta == 0).sum()), gross_calls_saved=int(np.maximum(delta, 0).sum()),
        gross_calls_added=int(np.maximum(-delta, 0).sum()), net_calls_saved=int(delta.sum()))
    contrast['time_request_outcomes'] = {key: dict(
        wins=int((arrays['ONLINE'][key] < arrays['FROZEN'][key]).sum()),
        regressions=int((arrays['ONLINE'][key] > arrays['FROZEN'][key]).sum()),
        ties=int((arrays['ONLINE'][key] == arrays['FROZEN'][key]).sum())) for key in TIMES}
    # Native accepted/call is a ratio of sums, with the same paired draws.
    native = {}
    for arm in ARMS:
        with np.errstate(divide='ignore', invalid='ignore'):
            native[arm] = arrays[arm]['native_accepted_draft_tokens'][draws].sum(1) / arrays[arm]['verification_calls'][draws].sum(1)
    point = (totals['ONLINE']['native_accepted_per_call']-totals['FROZEN']['native_accepted_per_call']
             if all(totals[a]['native_accepted_per_call'] is not None for a in ARMS) else float('nan'))
    contrast['native_accepted_per_call_difference'] = _interval(point, native['ONLINE']-native['FROZEN'])
    return dict(status='complete', requests=len(paired), paired=paired, totals=totals,
        contrasts={'ONLINE_vs_FROZEN': contrast}, generation_accounting=accounting,
        bootstrap=dict(seed=SEED, generator='PCG64', draws=10000, unit='paired whole request',
            input_order=[r['request_id'] for r in paired], shared_across_metrics=True,
            draw_sha256=hashlib.sha256(draws.astype('<i8', copy=False).tobytes()).hexdigest(),
            percentiles='linear 2.5/97.5; average all three repeats within each request'),
        timing_scope='Reused development panel; residual=request-native-cache, no clipping; counts use one trajectory')


def prediction_summary(rows, *, stratified=False):
    """Precompute response losses; bootstrap duplicates retain their multiplicity."""
    rows = sorted(rows, key=lambda r: (r['event'], r['record_id'], r['anchor'], r['position']))
    if not rows:
        return dict(status='unavailable', reason='No eligible prospective followers', eligible_rows=0,
                    eligible_blocks=0, eligible_responses=0, response_losses=[], predictions=[])
    keys = [(r['event'], r['record_id'], r['anchor'], r['position']) for r in rows]
    if len(set(keys)) != len(keys):
        raise ValueError('Duplicate prospective follower occurrence')
    # Namespacing is repeated explicitly here to prevent accidental event merging
    # in an independently supplied readout cohort.
    weighted_rows = [dict(r, record_id=(r['event'], r['record_id'])) for r in rows]
    weights = _sample_weights(weighted_rows)
    targets = np.asarray([r['target'] for r in rows], dtype=np.float64)
    probability = {arm: np.asarray([r['rho_'+arm] for r in rows], dtype=np.float64)
                   for arm in ('P0', 'ONLINE')}
    if not np.isin(targets, [0, 1]).all() or any(
            not np.isfinite(p).all() or ((p < 0) | (p > 1)).any() for p in probability.values()):
        raise ValueError('Invalid saved prospective probabilities or prefix labels')
    losses = {arm: _losses(p, targets) for arm, p in probability.items()}
    by_response = defaultdict(list)
    for index, row in enumerate(rows):
        by_response[row['event'], row['record_id']].append(index)
    response_losses = []
    for (event, record), indices in sorted(by_response.items()):
        local = weights[indices]/weights[indices].sum()
        row = dict(event=event, record_id=record, response_ordinal=rows[indices[0]]['response_ordinal'],
                   followers=len(indices), blocks=len({rows[i]['anchor'] for i in indices}),
                   prevalence=float(local @ targets[indices]))
        row.update({arm+'_'+metric: float(local @ value[indices])
                    for arm, metrics in losses.items() for metric, value in metrics.items()})
        row.update({arm+'_mean_probability': float(local @ p[indices]) for arm, p in probability.items()})
        response_losses.append(row)
    rng = np.random.Generator(np.random.PCG64(SEED))
    if stratified:
        event_indices = {e: np.asarray([i for i,r in enumerate(response_losses) if r['event'] == e])
                         for e in sorted({r['event'] for r in response_losses})}
        draws = np.concatenate([indices[rng.integers(0, len(indices), (2000, len(indices)))]
                                for indices in event_indices.values()], axis=1)
    else:
        draws = rng.integers(0, len(response_losses), (2000, len(response_losses)))
    improvements = {}
    for metric in ('log_loss', 'brier'):
        delta = np.asarray([r['P0_'+metric]-r['ONLINE_'+metric] for r in response_losses])
        improvements[metric] = _interval(float(delta.mean()), delta[draws].mean(1))
    return dict(status='complete', eligible_rows=len(rows), eligible_responses=len(response_losses),
        eligible_blocks=len({key[:3] for key in keys}),
        label_prevalence=float(weights @ targets), unweighted_label_prevalence=float(targets.mean()),
        mean_probabilities={arm: float(weights @ p) for arm,p in probability.items()},
        metrics={arm: {metric: float(weights @ value) for metric,value in metrics.items()}
                 for arm,metrics in losses.items()}, ONLINE_over_P0=improvements,
        response_losses=response_losses,
        predictions=[dict(row, sample_weight=float(weights[i])) for i,row in enumerate(rows)],
        bootstrap=dict(seed=SEED, generator='PCG64', draws=2000, unit='whole eligible response',
            stratified_by_event=stratified, multiplicity='precomputed response losses indexed with repeated draws',
            input_order=[dict(event=r['event'], record_id=r['record_id']) for r in response_losses],
            draw_sha256=hashlib.sha256(draws.astype('<i8', copy=False).tobytes()).hexdigest(),
            scope='Recorded adaptive trajectory; not independent replications of adaptive training'),
        weighting='equal eligible response then equal block then equal follower; no equal-event weighting')


def mechanism_summary(bucket):
    """Diagnostic-anchor allocation replay and same-block signed prefix outcomes."""
    responses = []
    for response in bucket['response_readouts']:
        forecast = response['forecast']
        blocks = forecast['blocks']
        score_delta = np.asarray([b['scores']['ONLINE']-b['scores']['P0'] for b in blocks], dtype=float)
        allocations = forecast['allocations']
        differences = {}
        for key in ('coefficients', 'effective_coefficients'):
            if not blocks:
                delta = np.asarray([], dtype=float)
            else:
                before, after = (np.asarray(allocations[a][key], dtype=float) for a in ('P0', 'ONLINE'))
                if before.shape != after.shape or before.ndim != 1:
                    raise ValueError('Same-forward coefficient support changed')
                delta = after-before
            if not np.isfinite(delta).all():
                raise ValueError('Nonfinite diagnostic allocation movement')
            differences[key+'_l1'] = float(np.abs(delta).sum())
            differences[key+'_moved_mass'] = float(.5*np.abs(delta).sum())
            differences[key+'_changed'] = int(np.count_nonzero(delta))
        if not np.isfinite(score_delta).all():
            raise ValueError('Nonfinite diagnostic score movement')
        responses.append(dict(event=bucket['event'], response_ordinal=response['response_ordinal'],
            record_id=response['record_id'], anchors=len(response['anchors']),
            score_l1=float(np.abs(score_delta).sum()), score_signed_sum=float(score_delta.sum()),
            changed_scores=int(np.count_nonzero(score_delta)), native_high_mass=forecast.get('native_high_mass', 0.),
            **differences))
    totals = {key: sum(row[key] for row in responses) for key in (
        'anchors', 'score_l1', 'score_signed_sum', 'changed_scores', 'native_high_mass',
        'coefficients_l1', 'coefficients_moved_mass', 'coefficients_changed',
        'effective_coefficients_l1', 'effective_coefficients_moved_mass', 'effective_coefficients_changed')}
    totals['coefficient_moved_share'] = (totals['coefficients_moved_mass']/totals['native_high_mass']
                                       if totals['native_high_mass'] else None)
    roles = {}
    for role in ('HIGH', 'LOW', 'NO_ERROR'):
        blocks = [b for b in bucket['paired_blocks']
                  if ('HIGH' if b['high'] else 'LOW' if b['has_error'] else 'NO_ERROR') == role]
        roles[role] = dict(blocks=len(blocks), lost_prefix_blocks=sum(b['lost_prefix'] > 0 for b in blocks),
            **{k: sum(b[k] or 0 for b in blocks) for k in PREFIX_METRICS})
    return dict(status='complete', selected_responses=bucket['selected_responses'],
        zero_anchor_responses=sum(not row['anchors'] for row in responses),
        totals=totals, prefix_by_origin_role=roles, per_response=responses,
        scope='Same-forward P0 versus deployed predictor on at most 64 diagnostic anchors per selected response; '
              'prefix outcomes are within ONLINE trajectory, not causal repair effects')


def summarize_diagnostics(buckets, publications):
    if [b['event'] for b in buckets] != [4, 5, 6, 7] or [p['event'] for p in publications] != [4, 5, 6, 7]:
        raise ValueError('Require shared E4 and ONLINE E5-E7 completed transitions in order')
    stages = []
    for bucket, publication in zip(buckets, publications, strict=True):
        if bucket['status'] != 'completed' or bucket['predictor_version'] != publication['deployed_version']:
            raise ValueError('Completed forecast version differs from published event history')
        stages.append(dict(event=bucket['event'], predictor_version=bucket['predictor_version'],
            prediction=prediction_summary(bucket['rows']), mechanism=mechanism_summary(bucket),
            refresh=publication['refresh'], costs=bucket['costs']))
    prospective = prediction_summary([r for b in buckets if b['event'] >= 5 for r in b['rows']], stratified=True)
    refreshes = [p['refresh'] for p in publications]
    deployed = [p['refresh'] for p in publications if p['event'] < 7]
    return dict(status='complete', stages=stages, pooled_prediction=prospective,
        refreshes=dict(successful=sum(r['status'] == 'fitted' for r in refreshes),
            skipped=sum(r['status'] == 'skipped' for r in refreshes),
            successful_deployed=sum(r['status'] == 'fitted' for r in deployed),
            successful_saved_only=int(refreshes[-1]['status'] == 'fitted'), records=refreshes),
        prospective_allocation_l1=sum(s['mechanism']['totals']['coefficients_l1'] for s in stages if s['event'] >= 5),
        scope='E4 common bootstrap is context; only E5-E7 enter the prospective pooled comparison')


def decision(serving, diagnostics):
    latency = serving['contrasts']['ONLINE_vs_FROZEN']['request_latency_s_degradation_pct']
    prediction = diagnostics['pooled_prediction']
    available = (prediction['status'] == 'complete' and diagnostics['refreshes']['successful_deployed'] > 0)
    improvement = prediction['ONLINE_over_P0']['log_loss']['value'] if prediction['status'] == 'complete' else None
    movement = diagnostics['prospective_allocation_l1']
    rule = bool(available and movement > 0 and improvement is not None and improvement > 0
                and latency['value'] is not None and latency['value'] <= .1)
    return dict(selected='ONLINE' if rule else 'FROZEN', observed_rule_met=rule,
        observed_degradation_pct=latency['value'], threshold_pct=.1,
        prospective_log_loss_improvement=improvement, allocation_l1=movement,
        eligible_observations_and_deployed_refresh_available=available,
        degradation_bound_supported=bool(latency['ci95'] is not None and latency['ci95'][1] <= .1),
        speed_improvement_supported=bool(latency['ci95'] is not None and latency['ci95'][1] < 0),
        criterion='Unrounded observed D_request <= +0.1%, positive prospective pooled log-loss improvement, '
                  'and nonzero deployed allocation movement; otherwise retain frozen ADAPT',
        limitation=('No eligible prospective observations or no successful deployed refresh; prefer established frozen ADAPT'
                    if not available else 'One trajectory on a reused development panel; intervals are descriptive, '
                    'not extra selection gates or causal repair evidence'))
