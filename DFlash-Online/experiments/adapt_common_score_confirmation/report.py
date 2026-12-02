"""Stream completed event receipts into the warm E6-to-E58 confirmation report."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

import numpy as np

from experiments.adapt_common_score_pilot.report import allocation_summary as common_allocation_summary, quantiles
from experiments.adapt_low_continuation_cpu.analysis import _response_losses, _prediction_summary, _reliability
from experiments.adapt_online_refresh_pilot.report import table, compact, actual_commands, estimate
from experiments.tail_adapt_confirmation.runtime import read, write_json, work_summary
from .analysis import ARMS, EVENTS, TIMES, COUNT_FIELDS, ACCEPTANCE, summarize_serving

PREFIX_METRICS = ('Y_full', 'useful_repair', 'lost_prefix', 'beyond_K', 'crossed_next')
COST_FIELDS = ('training_s', 'collection_s', 'teacher_preparation_s', 'feature_persistence_s',
               'checkpoint_save_s', 'export_s', 'readout_before_s', 'readout_after_s', 'fit_s')


def current_allocation_summary(observations):
    """Summarize actual CURRENT coefficients; never infer them from arm-average loss."""
    pooled = defaultdict(list)
    movement = {name: dict(moved_mass=0., high_mass_change=0., low_mass_change=0.) for name in ('beta', 'native')}
    budget = 0.
    for observation in observations:
        saved = observation['allocation']
        arrays = {key: np.asarray(saved[key], dtype=bool if key == 'high' else float)
                  for key in ('beta', 'high', 'scores', 'native', 'candidate')}
        beta, high, candidate = (arrays[k] for k in ('beta', 'high', 'candidate'))
        if (any(x.shape != beta.shape for x in arrays.values()) or np.any(beta <= 0)
                or any(not np.isfinite(x).all() for x in arrays.values())
                or not np.isclose(candidate.sum(), beta.sum(), rtol=2e-6, atol=2e-7)):
            raise ValueError('CURRENT saved coefficients lost shape, finiteness or conserved budget')
        budget += float(beta.sum())
        for name, result in movement.items():
            delta = candidate - arrays[name]
            result['moved_mass'] += float(np.abs(delta).sum() / 2)
            result['high_mass_change'] += float(delta[high].sum())
            result['low_mass_change'] += float(delta[~high].sum())
        for role, mask in (('ALL', np.ones(len(beta), dtype=bool)), ('HIGH', high), ('LOW', ~high)):
            for key, values in (('ratio', candidate / beta), ('beta', beta), ('coefficient', candidate), ('score', arrays['scores'])):
                pooled[role + '_' + key].extend(values[mask].tolist())
    for result in movement.values():
        for key in ('moved_mass', 'high_mass_change', 'low_mass_change'):
            result[key.replace('mass', 'share')] = result[key] / budget if budget else None
    roles = {role: dict(coefficient_ratio=quantiles(pooled[role + '_ratio']),
                        coefficient=quantiles(pooled[role + '_coefficient']), score=quantiles(pooled[role + '_score']),
                        beta_mass=float(np.sum(pooled[role + '_beta'])),
                        coefficient_mass=float(np.sum(pooled[role + '_coefficient']))) for role in ('ALL', 'HIGH', 'LOW')}
    return dict(presentations=len(observations), repair_budget=budget, roles=roles, movements=movement,
                scope='Original-forward complete response repair pools; ratios pooled across occurrences within this event.')


def training_tables(plan):
    root = Path(plan['root'])
    activity, events, allocations, statuses = [], [], [], {}
    for arm in ARMS:
        base = root / 'arms' / arm
        status = read(base / 'STATUS.json')
        if (status['status'], status['events_completed'], status['global_step'], status['presentations']) != ('completed', 58, 7424, 14848):
            raise ValueError('Only complete own E58/7424/14848 endpoints may enter final report: ' + arm)
        if status['final_state_check']['status'] != 'passed':
            raise ValueError('Final recovery/export check failed: ' + arm)
        measured = {r['event']: r for r in status['event_costs']}
        if set(measured) != set(EVENTS) or len(status['event_costs']) != len(EVENTS):
            raise ValueError('New costs must contain E7 through E58 exactly once')
        statuses[arm] = status
        for event in EVENTS:
            receipt = read(base / 'trainer/events' / f'event_{event:03d}' / 'RESULT.json')
            if (receipt['status'], receipt['optimizer_steps'], receipt['response_presentations'], receipt['start_step'], receipt['end_step']) != ('completed', 128, 256, (event - 1) * 128, event * 128):
                raise ValueError('Event budget or cumulative boundary changed')
            identifiers = {r['record_id']: i for i, r in enumerate(receipt['features'])}
            records = receipt['records']
            if len(identifiers) != 128 or Counter((r['record_id'], r['pass']) for r in records) != Counter({(key, p): 1 for key in identifiers for p in (0, 1)}):
                raise ValueError('Each of 128 feedback responses must occur once in both passes')
            observations = []
            for ordinal, row in enumerate(records):
                observation = row['response_observation']
                if observation['record_id'] != row['record_id']:
                    raise ValueError('Allocation observation lost its original response identity')
                numeric = observation['continuation_repair']
                if not math.isfinite(observation['loss']) or any(not math.isfinite(v) for v in numeric.values()):
                    raise ValueError('Nonfinite original-forward training observation')
                observations.append(observation)
                activity.append(dict(arm=arm, event=event, presentation_ordinal=ordinal,
                    response_ordinal=(event - 1) * 128 + identifiers[row['record_id']], pass_index=row['pass'],
                    optimizer_step_after=row['optimizer_step_after'], loss=observation['loss'], **numeric))
            allocation = (common_allocation_summary(observations) if arm == 'COMMON_SCORE'
                          else current_allocation_summary(observations))
            allocations.append(dict(arm=arm, event=event, **allocation))
            cost = measured[event]
            events.append(dict(arm=arm, event=event, predictor_version=cost['predictor_version'], presentations=256,
                optimizer_steps=128, feedback_responses=128, repair_budget=allocation['repair_budget'],
                **{k: v for k, v in cost['training'].items() if isinstance(v, (int, float))},
                collection_s=cost['collection_s'], teacher_preparation_s=cost['teacher_preparation_s'],
                feature_persistence_s=cost['feature_persistence_s'], readout_before_s=cost['readout_before'],
                readout_after_s=cost['readout_after'], fit_s=cost['refresh']['fit_wall_s']))
    return dict(activity=activity, events=events, allocations=allocations, statuses=statuses)


def forecast_rows(bucket, arm):
    """Adapt CURRENT's existing P0 forecast without changing either outcome cohort."""
    if arm == 'COMMON_SCORE':
        return bucket['rows']
    return [dict(row, role='HIGH', joint_probability=row['rho_ONLINE'],
                 current_probability=row['rho_P0'], constant_probability=None) for row in bucket['rows']]


def diagnostic_tables(plan, output):
    root = Path(plan['root'])
    prefixes, predictors, metrics, reliability, readouts = [], [], [], [], []
    response_losses = defaultdict(list)
    for arm in ARMS:
        for event in EVENTS:
            base = root / 'arms' / arm / 'events' / f'event_{event:03d}'
            bucket, publication = read(base / 'TRANSITION.json'), read(base / 'PREDICTOR_PUBLICATION.json')
            if bucket['status'] != 'completed' or bucket['predictor_version'] != publication['deployed_version']:
                raise ValueError('Prospective transition lost its actual training predictor')
            for role in ('HIGH', 'LOW', 'NO_ERROR'):
                blocks = [b for b in bucket['paired_blocks'] if ('HIGH' if b['high'] else 'LOW' if b['has_error'] else 'NO_ERROR') == role]
                prefixes.append(dict(arm=arm, event=event, role=role, blocks=len(blocks),
                    original_prefix_occurrences=sum(b['L'] for b in blocks),
                    repair_opportunities=sum(b['has_error'] for b in blocks), lost_prefix_blocks=sum(b['lost_prefix'] > 0 for b in blocks),
                    **{key: sum(b[key] or 0 for b in blocks) for key in PREFIX_METRICS}))
            for phase, receipt in bucket['costs'].items():
                readouts.append(dict(arm=arm, event=event, phase=phase, wall_s=receipt['wall_s'], work=receipt['work'],
                                     parent_scoring_s=receipt.get('parent_scoring_s', 0.)))
            history, refresh = publication['history'], publication['refresh']
            expected = ['D0', 'D4'] + [f'D{e}' for e in range(5, event + 1)]
            if [b['transition'] for b in history['buckets']] != expected:
                raise ValueError('History omitted or duplicated own completed transitions')
            predictors.append(dict(arm=arm, event=event, used_version=publication['deployed_version'],
                next_version=publication['next_version'], fit_status=refresh['status'], fit_wall_s=refresh['fit_wall_s'],
                history=' + '.join(expected), fitting_rows=sum(b['cohort']['rows'] for b in history['buckets']),
                fitting_blocks=sum(b['cohort']['blocks'] for b in history['buckets']),
                fitting_responses=sum(b['cohort']['responses'] for b in history['buckets']),
                saved_only=event == 58, next_training_event=event + 1 if event < 58 else None))
            write_json(output / f'HISTORY_{arm}_{event:03d}.json', dict(
                used_version=publication['deployed_version'], next_version=publication['next_version'], refresh=compact(refresh),
                buckets=[dict(transition=b['transition'], cohort=b['cohort']) for b in history['buckets']]))
            # Read one publication at a time; keep only compact per-response loss rows.
            for version in {publication['deployed_version'], publication['next_version']}:
                model = history.get('versions', {}).get(version)
                if model is not None:
                    write_json(output / 'predictors' / f'{arm}_{version}.json', model)
            rows = forecast_rows(bucket, arm)
            for role in ('HIGH', 'LOW') if arm == 'COMMON_SCORE' else ('HIGH',):
                summaries = _response_losses(rows, role)
                response_losses[arm, role].extend(summaries)
                for metric in _prediction_summary(summaries, role, f'D{event}'):
                    metric.update(arm=arm, reference=('FROZEN_P0' if arm == 'CURRENT' else metric['reference']))
                    metrics.append(metric)
            if arm == 'COMMON_SCORE':
                reliability.extend(dict(arm=arm, **row) for row in _reliability(rows, f'D{event}'))
    for (arm, role), rows in response_losses.items():
        for metric in _prediction_summary(rows, role, 'POOLED'):
            metric.update(arm=arm, reference='FROZEN_P0' if arm == 'CURRENT' else metric['reference'])
            metrics.append(metric)
    return dict(prefixes=prefixes, predictors=predictors, predictive_metrics=metrics, reliability=reliability,
                readouts=readouts, response_losses=[dict(arm=arm, role=role, **r)
                    for (arm, role), rows in response_losses.items() for r in rows])


def work_accounting(plan, diagnostics, serving):
    root = Path(plan['root'])
    physical = {arm: work_summary(root / 'arms' / arm / 'WORK.jsonl') for arm in ARMS}
    physical['serving'] = work_summary(root / 'SERVING_WORK.jsonl')
    expected = dict(adam=6656, presentation=13312, response_forward=13312, response_backward=13312,
                    feedback_generation=6656, teacher_preparation=6656)
    for arm in ARMS:
        work = physical[arm]
        if work['unresolved'] or any(work['completed'].get('production.' + key, 0) < count for key, count in expected.items()):
            raise ValueError('Training work ledger does not cover committed continuation: ' + arm)
        work['completed_excess_over_committed'] = {key: work['completed']['production.' + key] - count for key, count in expected.items()}
        if any(value for key, value in work['completed'].items() if key.endswith('.adam') and not key.startswith('production.')):
            raise ValueError('No extra qualification optimizer updates are prescribed')
    served = physical['serving']
    expected_serving = dict(canonical_generation=1024, scored_generation=1024 * len(plan['serving_methods']) * 3,
                            warmup_generation=24 * len(plan['serving_methods']), activation=12 * len(plan['serving_methods']))
    if served['unresolved'] or any(served['completed'].get('production.' + key, 0) < count for key, count in expected_serving.items()):
        raise ValueError('Serving ledger does not cover canonical and final scored work')
    served['completed_excess_over_fixed_schedule'] = {
        key: served['completed']['production.' + key] - count for key, count in expected_serving.items()}
    canonical = read(root / 'canonicals/STATUS.json')
    if (canonical['status'] != 'completed' or canonical['completed'] != 1024
            or any(canonical[key] for key in ('invalid', 'unknown', 'unattempted')) or canonical.get('pending')):
        raise ValueError('Frozen-F canonical collection is incomplete or invalid')
    reads = sum(r['work'].get('response_reads_completed', 0) for r in diagnostics['readouts'])
    forwards = sum(r['work'].get('draft_forwards_completed', 0) for r in diagnostics['readouts'])
    if reads != 13312 or forwards > 13312:
        raise ValueError('Per-event diagnostic sample must cover exactly 64 before/after responses')
    return dict(committed_new=dict(events=104, adam=13312, presentations=26624, feedback=13312, teacher_preparation=13312),
                inherited_per_arm=[768, 1536, 6], final_per_arm=[7424, 14848, 58],
                diagnostic_reads=reads, diagnostic_forwards=forwards,
                serving=serving['generation_accounting'], canonical_generations=1024, physical=physical,
                scope='Committed continuation separate from inherited pilot and physical failed/replayed work.')


def report_lines(plan, serving, training, diagnostics, costs, accounting):
    assessment = serving['assessment']
    contrast = serving['contrasts']['COMMON_SCORE_vs_CURRENT']
    lines = ['# Cumulative CURRENT and COMMON_SCORE: E6–E58 continuation', '',
             '**' + assessment['recommendation'] + '.**', '', '## Material Passport', '',
             f"Executed `{plan['execution_commit']}`; starting publication `7e607c6`. Completed native run, analyzed fixed-endpoint uncertainty.", '',
             'Both arms resumed their own complete E6 weights, warm optimizer, RNG and cumulative history. '
             'The P7/J7 publications initialized E7. Each completed 52 new own-feedback events, 6,656 Adam updates '
             'and 13,312 presentations, finishing E58 / 7,424 / 14,848. COMMON_SCORE was introduced after shared E4; '
             'this is not COMMON_SCORE training from released initialization.', '',
             '## Fresh paired serving', '',
             'COMMON_SCORE request-latency degradation (%; positive means slower): **' + estimate(contrast['request_latency_s_degradation_pct']) + '**. '
             f"The unrounded +0.1% point rule is {'met' if assessment['observed_within_tolerance'] else 'not met'}. "
             f"The 95% interval {'supports' if assessment['degradation_bound_supported'] else 'does not establish'} that degradation bound; "
             f"faster serving is {'supported' if assessment['faster_serving_supported'] else 'not established'}.", '',
             'Verification-call reduction: **' + estimate(contrast['verification_call_reduction_pct']) + '**. '
             f"Request wins/regressions/ties: {contrast['wins']}/{contrast['regressions']}/{contrast['ties']}; "
             f"gross calls saved/added: {contrast['gross_calls_saved']}/{contrast['gross_calls_added']}.", '',
             '| Endpoint | Calls | Request seconds | Native accepted/call | Committed progress/call | Mean(output/calls) |',
             '|---|---:|---:|---:|---:|---:|']
    for arm, total in serving['totals'].items():
        show = lambda x: 'undefined' if x is None else f'{x:.6f}'
        lines.append('| ' + arm + ' | ' + ' | '.join(show(total[key]) for key in
            ('verification_calls', 'request_latency_s', 'native_accepted_per_call', 'committed_per_call', 'adaflash_request_mean')) + ' |')
    lines.extend(['', '| Candidate versus baseline | Request degradation% [95% CI] | Call reduction% [95% CI] |', '|---|---|---|'])
    for name, comparison in serving['contrasts'].items():
        lines.append(f"| {name} | {estimate(comparison['request_latency_s_degradation_pct'])} | {estimate(comparison['verification_call_reduction_pct'])} |")
    lines.extend(['', 'The primary contrast is COMMON_SCORE versus CURRENT; full-method baseline gains are secondary and distinct. '
        'AREPO is the released AdaFlash loss in this common framework, not its complete adaptive-serving system. '
        'All arms use this same fresh input-only 1,024-request OpenCode panel. Frozen F canonical outputs are generated separately. '
        'Timing uses three-repeat request means; deterministic counts use one validated trajectory. '
        '10,000 paired whole-request PCG64 seed 20261202 draws and linear percentiles are shared across metrics/contrasts. '
        'Native generation, cache and residual time remain separate in the tables. Mean(output/calls) includes the initial target token; '
        'it is neither pooled acceptance nor pooled acceptance plus one.', '', '## Training, prediction and allocation', '',
        'COMMON_SCORE changes both the predictor cohort and the allocator relative to CURRENT. Predictor versions are fixed within each event; '
        'only completed own transitions are appended before the next fit. E58 uses its actual recorded version; P59/J59 may be published '
        'for future use, with no E59 training. Fallback versions remain explicit in PREDICTOR_EVENTS.csv.', '',
        'Prospective COMMON_SCORE LOW forecasts compare with the past-LOW constant; HIGH forecasts compare with contemporaneous CURRENT '
        'shadow predictions on the same COMMON_SCORE outcomes. CURRENT forecasts compare with frozen P0 on its own outcomes. '
        'Forecast intervals retain the existing 2,000 whole-source-response event-membership bootstrap; these conditional trajectory '
        'diagnostics do not establish serving benefit or a causal intervention effect. Prefix outcomes retain original HIGH/LOW/no-error roles. '
        'Allocation tables describe actual original-forward training pools and per-event coefficient-ratio distributions, not 64-anchor diagnostic replay.', '',
        '| Arm | New training seconds | Collection seconds | Diagnostic seconds | Fit seconds |', '|---|---:|---:|---:|---:|'])
    for arm, value in costs['new_totals'].items():
        lines.append(f"| {arm} | {value['training_s']:.3f} | {value['collection_s']:.3f} | "
                     f"{value['readout_before_s'] + value['readout_after_s']:.3f} | {value['fit_s']:.3f} |")
    lines.extend(['', f"Campaign elapsed {costs['campaign']['elapsed_s']/3600:.3f}h; occupied-card {costs['campaign']['occupied_card_s']/3600:.3f}h. "
        'New continuation costs exclude inherited pilot training. Own-feedback trajectories differ, so cost differences are not matched-batch '
        'kernel benchmarks. Nested timers overlap; serving benefit is not training-inclusive speedup.', '',
        'This is one warm continuation, domain and seed. The practical decision does not prove equivalence or general superiority; '
        'all intervals are conditional and unadjusted. Invalid/incomplete evidence cannot support an efficacy claim. '
        'No additional training arm, predictor variant, tuning or E59 event is included. Graduate remains unchanged.'])
    return lines


def write_report(plan, output=None):
    root, output = Path(plan['root']), Path(output or Path(plan['root']) / 'report')
    output.mkdir(parents=True, exist_ok=True)
    required = [root / 'evaluation/STATUS.json'] + [root / 'arms' / arm / 'STATUS.json' for arm in ARMS]
    missing = [str(p) for p in required if not p.is_file() or read(p).get('status') != 'completed']
    if missing:
        write_json(output / 'INCOMPLETE.json', dict(status='incomplete', missing=missing, efficacy=None))
        (output / 'REPORT.md').write_text('# Warm continuation\n\nInconclusive: required execution is incomplete.\n')
        return dict(status='incomplete', report=str(output / 'REPORT.md'))
    inputs, schedule = read(plan['evaluation_inputs']), read(plan['serving_schedule'])
    rows = [json.loads(line) for line in (root / 'evaluation/MEASUREMENTS.jsonl').read_text().splitlines()]
    serving = summarize_serving(rows, plan['serving_methods'], schedule=schedule)
    evaluated = read(root / 'evaluation/STATUS.json')
    if evaluated['completed_valid'] != len(rows) or any(evaluated[key] for key in ('invalid', 'unknown', 'unattempted')):
        raise ValueError('All sealed final serving work must be valid and complete')
    training = training_tables(plan)
    diagnostics = diagnostic_tables(plan, output)
    accounting = work_accounting(plan, diagnostics, serving)
    clock = read(root / 'CLOCK.json')
    if not clock['processes'] or any(row.get('ended_epoch') is None for row in clock['processes']):
        raise ValueError('Close model processes before final cost accounting')
    campaign = dict(elapsed_s=max(r['ended_epoch'] for r in clock['processes']) - clock['first_model_load_epoch'],
        occupied_card_s=sum((r['ended_epoch'] - r['started_epoch']) * len(r['physical_gpus']) for r in clock['processes']),
        processes=clock['processes'])
    totals = {arm: {key: sum(row.get(key, 0.) for row in training['events'] if row['arm'] == arm) for key in COST_FIELDS} for arm in ARMS}
    activations = [json.loads(line) for line in (root / 'evaluation/ACTIVATIONS.jsonl').read_text().splitlines()]
    if set(row['activation'] for row in activations) != set(range(len(schedule))):
        raise ValueError('Activation overhead receipts do not cover the sealed schedule')
    if any(row.get('weight_errors') for row in activations):
        raise ValueError('A checkpoint activation failed its native weight check')
    costs = dict(new_totals=totals, campaign=campaign, event_costs=training['events'],
        startup={arm: compact(status.get('startup', {})) for arm, status in training['statuses'].items()},
        worker_loading={arm: {key: status.get(key) for key in ('worker_wall_s', 'backend_loading_s', 'trainer_loading_s')}
                        for arm, status in training['statuses'].items()},
        serving_phase_wall_s=evaluated['wall_s'], activation_costs=activations,
        repeated_activation_count=len(activations)-len(schedule),
        resume_warmup_generations=evaluated.get('resume_warmup_generations', 0),
        inherited_parent_locators=plan.get('parents', {}), scope='New continuation only; nested timers overlap. No training-inclusive speedup claim.')
    export_identities = read(root / 'evaluation/EXPORTS_UNCHANGED.json')
    if set(export_identities) != set(plan['serving_methods']):
        raise ValueError('Final unchanged-weight receipt omits a scored endpoint')
    endpoints = dict(plan['endpoints'])
    for arm, status in training['statuses'].items():
        if status['checkpoint'] != plan['endpoints'][arm]['checkpoint']:
            raise ValueError('Final trained endpoint differs from the sealed serving locator')
        endpoints[arm] = dict(event=58, checkpoint=status['checkpoint'], recovery=status['recovery'],
                             global_step=7424, presentations=14848, final_state_check=status['final_state_check'])
    ordinals = {r['request_id']: i for i, r in enumerate(inputs['evaluation_requests'])}
    warmups = {r['request_id']: i for i, r in enumerate(inputs['warmup_requests'])}
    for name, value in [('SERVING_SUMMARY', compact(serving)), ('ASSESSMENT', serving['assessment']), ('COSTS', costs),
                        ('ENDPOINTS', endpoints), ('WORK_ACCOUNTING', accounting), ('ALLOCATION_SUMMARY', training['allocations'])]:
        write_json(output / (name + '.json'), value)
    table(output / 'PER_REQUEST.csv', [dict(request_ordinal=ordinals[r['request_id']], **{
        arm + '_' + key: r[arm][key] for arm in plan['serving_methods'] for key in (*TIMES, *COUNT_FIELDS, 'finish_reason')}) for r in serving['paired']])
    for phase, filename, lookup in [('scored', 'ALL_REPEATS', ordinals), ('warmup', 'WARMUPS', warmups)]:
        table(output / (filename + '.csv'), [dict(request_ordinal=lookup[r['request_id']], **{key: r[key] for key in
            ('activation', 'repeat', 'group', 'method', *TIMES[:-1], *COUNT_FIELDS, 'finish_reason', 'valid_measurement')},
            residual_s=r['request_latency_s']-r['native_generate_s']-r['cache_maintenance_s']) for r in rows if r['phase'] == phase])
    table(output / 'REPEAT_TOTALS.csv', [dict(arm=arm, repeat=i, **{k: totals_["repeat_totals"][k][i] for k in TIMES})
                                       for arm, totals_ in serving['totals'].items() for i in range(3)])
    table(output / 'ENDPOINT_SUMMARY.csv', [dict(arm=arm, **{key: value[key] for key in (*TIMES, *COUNT_FIELDS, *ACCEPTANCE, 'zero_call_requests')})
                                           for arm, value in serving['totals'].items()])
    table(output / 'CONTRASTS.csv', [dict(contrast=name, metric=key, value=value['value'],
        ci95_low=value['ci95'][0] if value['ci95'] else None, ci95_high=value['ci95'][1] if value['ci95'] else None)
        for name, comparison in serving['contrasts'].items() for key, value in comparison.items()
        if isinstance(value, dict) and 'ci95' in value])
    table(output / 'EVENT_SUMMARY.csv', training['events'])
    table(output / 'ALLOCATION_ACTIVITY.csv', training['activity'])
    for key, filename in [('predictors', 'PREDICTOR_EVENTS'), ('prefixes', 'PREFIX_OUTCOMES'), ('predictive_metrics', 'PREDICTIVE_METRICS'),
                          ('reliability', 'LOW_RELIABILITY'), ('response_losses', 'FORECAST_RESPONSES')]:
        table(output / (filename + '.csv'), [compact(row) for row in diagnostics[key]])
    write_json(output / 'DIAGNOSTIC_COSTS.json', diagnostics['readouts'])
    write_json(output / 'RUN.json', dict(status='completed', execution_commit=plan['execution_commit'],
        scientific_reference='c6f86a65f59f103a7dfa948de6b6c59cbcca24af', starting_publication='7e607c6b232ea729bdf46f544de4760ae3c70579',
        parents=plan.get('parents'), root=str(root), endpoints=endpoints, commands=actual_commands(root, plan),
        serving_configuration=plan['serving'], configs=plan.get('configs'), training_manifest=plan.get('manifest'),
        sealed_selection=compact(read(root / 'sealed/SELECTION.json')) if (root / 'sealed/SELECTION.json').exists() else None,
        evaluation_inputs=plan['evaluation_inputs'], serving_schedule=plan['serving_schedule'], serving_methods=plan['serving_methods'],
        final_export_identities=export_identities,
        original_training_horizon=7424, new_work=accounting, predictor_policy='Own cumulative D_init+D4 onward; P7/J7 for E7; no E59 training'))
    (output / 'REPORT.md').write_text('\n'.join(report_lines(plan, serving, training, diagnostics, costs, accounting)) + '\n')
    return dict(status='completed', report=str(output / 'REPORT.md'), assessment=serving['assessment'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', required=True, type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    print(json.dumps(write_report(read(args.plan), args.output), indent=2))


if __name__ == '__main__':
    main()
