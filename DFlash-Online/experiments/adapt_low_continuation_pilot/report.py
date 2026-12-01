"""Reduce the fixed two-event pilot without model work or historical timing substitutes."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from experiments.opencode_native_comparison.analysis import _interval
from experiments.repair_conditional_kl_pilot.analysis import _reduce_requests
from experiments.repair_conditional_kl_pilot.evaluation import COUNT_FIELDS
from experiments.adapt_online_refresh_pilot.report import table, compact, actual_commands, estimate
from experiments.adapt_low_continuation_cpu.analysis import predictive_metrics, _response_losses
from experiments.tail_adapt_confirmation.runtime import read, write_json, work_summary

ARMS = ('CURRENT', 'JOINT_SOFT')
EVENTS = (5, 6)
SEED = 20261201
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
    contrast = dict(candidate='JOINT_SOFT', baseline='CURRENT')
    for key in (*TIMES, 'verification_calls'):
        candidate, baseline = arrays['JOINT_SOFT'][key], arrays['CURRENT'][key]
        sign = -1 if key == 'verification_calls' else 1
        name = 'verification_call_reduction_pct' if sign == -1 else key + '_degradation_pct'
        with np.errstate(divide='ignore', invalid='ignore'):
            point = sign*100*(candidate.sum()/baseline.sum()-1)
            samples = sign*100*(candidate[draws].sum(1)/baseline[draws].sum(1)-1)
        contrast[name] = _interval(point, samples)
    delta = arrays['CURRENT']['verification_calls']-arrays['JOINT_SOFT']['verification_calls']
    contrast.update(wins=int((delta > 0).sum()), regressions=int((delta < 0).sum()),
        ties=int((delta == 0).sum()), gross_calls_saved=int(np.maximum(delta, 0).sum()),
        gross_calls_added=int(np.maximum(-delta, 0).sum()), net_calls_saved=int(delta.sum()))
    contrast['time_request_outcomes'] = {key: dict(
        wins=int((arrays['JOINT_SOFT'][key] < arrays['CURRENT'][key]).sum()),
        regressions=int((arrays['JOINT_SOFT'][key] > arrays['CURRENT'][key]).sum()),
        ties=int((arrays['JOINT_SOFT'][key] == arrays['CURRENT'][key]).sum())) for key in TIMES}
    # Native accepted/call is a ratio of sums, with the same paired draws.
    native = {}
    for arm in ARMS:
        with np.errstate(divide='ignore', invalid='ignore'):
            native[arm] = arrays[arm]['native_accepted_draft_tokens'][draws].sum(1) / arrays[arm]['verification_calls'][draws].sum(1)
    point = (totals['JOINT_SOFT']['native_accepted_per_call']-totals['CURRENT']['native_accepted_per_call']
             if all(totals[a]['native_accepted_per_call'] is not None for a in ARMS) else float('nan'))
    contrast['native_accepted_per_call_difference'] = _interval(point, native['JOINT_SOFT']-native['CURRENT'])
    return dict(status='complete', requests=len(paired), paired=paired, totals=totals,
        contrasts={'JOINT_SOFT_vs_CURRENT': contrast}, generation_accounting=accounting,
        bootstrap=dict(seed=SEED, generator='PCG64', draws=10000, unit='paired whole request',
            input_order=[r['request_id'] for r in paired], shared_across_metrics=True,
            draw_sha256=hashlib.sha256(draws.astype('<i8', copy=False).tobytes()).hexdigest(),
            percentiles='linear 2.5/97.5; average all three repeats within each request'),
        timing_scope='Reused development panel; residual=request-native-cache, no clipping; counts use one trajectory')



def allocation_summary(rows):
    """Sum original-forward training observations, with the full repair budget."""
    budget = sum(r['continuation_repair_budget'] for r in rows)
    moved = sum(r['continuation_moved_weight'] for r in rows)
    return dict(presentations=len(rows), repair_budget=budget, moved_mass=moved,
        moved_share=moved/budget if budget else None,
        graded_vs_current_same_predictor_moved_mass=sum(r.get('graded_coefficient_moved_mass', 0.) for r in rows),
        graded_vs_current_same_predictor_moved_share=(sum(r.get('graded_coefficient_moved_mass', 0.) for r in rows)/budget if budget else None),
        high_to_low_transfer=sum(r.get('graded_low_net_mass', 0.) for r in rows),
        low_increased=sum(r.get('graded_low_increased', 0) for r in rows),
        low_decreased=sum(r.get('graded_low_decreased', 0) for r in rows),
        low_unchanged=sum(r.get('graded_low_unchanged', r['continuation_low_count']) for r in rows),
        all_low_pools=sum(r['continuation_low_count'] > 0 and r['continuation_high_count'] == 0 for r in rows),
        all_low_active_pools=sum(r.get('graded_all_low', False) and r.get('graded_coefficient_moved_mass', 0.) > 0 for r in rows),
        active_presentations=sum(r['continuation_active_response'] for r in rows),
        high_occurrences=sum(r['continuation_high_count'] for r in rows),
        low_occurrences=sum(r['continuation_low_count'] for r in rows),
        loss_mean=float(np.mean([r['loss'] for r in rows])),
        scope='Complete native training pools; moved_mass compares native C+K+PAIR; graded movement and transfer compare HIGH-only continuation at same predictor scores; one original-forward row per presentation')


def training_tables(root):
    activity, events, costs, endpoints = [], [], {}, {}
    committed = Counter()
    for arm in ARMS:
        base = root/'arms'/arm
        status = read(base/'STATUS.json')
        if (status['status'], status['events_completed'], status['global_step'], status['presentations']) != (
                'completed', 6, 768, 1536):
            raise ValueError('Require the complete own event-six state: '+arm)
        measured_events = {r['event']: r for r in status['event_costs']}
        if len(measured_events) != len(status['event_costs']) or set(measured_events) != set(EVENTS):
            raise ValueError('Event costs must name E5 and E6 once each')
        costs[arm] = dict(worker_wall_s=status['worker_wall_s'],
            backend_loading_s=status['backend_loading_s'], trainer_loading_s=status['trainer_loading_s'],
            events=status['event_costs'], startup=compact(status.get('startup', {})),
            final_state_check=status['final_state_check'])
        endpoints[arm] = dict(event=6, checkpoint=status['checkpoint'], recovery=status['recovery'],
            global_step=status['global_step'], presentations=status['presentations'],
            final_state_check=status['final_state_check'])
        for event in EVENTS:
            receipt = read(base/'trainer/events'/f'event_{event:03d}'/'RESULT.json')
            if (receipt['status'], receipt['optimizer_steps'], receipt['response_presentations'],
                    receipt['start_step'], receipt['end_step']) != ('completed', 128, 256, (event-1)*128, event*128):
                raise ValueError('Committed event accounting differs from the fixed two-pass event')
            identifiers = {r['record_id']: i for i, r in enumerate(receipt['features'])}
            records = receipt['records']
            if len(identifiers) != 128 or len(records) != 256 or Counter((r['record_id'], r['pass']) for r in records) != Counter(
                    {(key, p): 1 for key in identifiers for p in (0, 1)}):
                raise ValueError('Each of 128 responses must occur exactly once per pass')
            observations = []
            for ordinal, row in enumerate(records):
                observation = row['response_observation']
                if observation['record_id'] != row['record_id']:
                    raise ValueError('Original-forward allocation lost its response identity')
                item = dict(arm=arm, event=event, presentation_ordinal=ordinal,
                    response_ordinal=(event-1)*128+identifiers[row['record_id']], pass_index=row['pass'],
                    optimizer_step_after=row['optimizer_step_after'], loss=observation['loss'],
                    **observation['continuation_repair'])
                if any(isinstance(v, (int, float)) and not math.isfinite(v) for v in item.values()):
                    raise ValueError('Nonfinite training observation')
                observations.append(item)
            activity.extend(observations)
            measured = measured_events[event]
            events.append(dict(arm=arm, event=event, predictor_version=measured['predictor_version'],
                **allocation_summary(observations),
                **{k:v for k,v in measured['training'].items() if isinstance(v, (int, float))},
                collection_s=measured['collection_s'], teacher_preparation_s=measured['teacher_preparation_s'],
                feature_persistence_s=measured['feature_persistence_s'],
                readout_before_s=measured.get('readout_before', 0.), readout_after_s=measured.get('readout_after', 0.),
                fit_s=measured.get('refresh', {}).get('fit_wall_s', 0.)))
            committed.update(adam=128, presentations=256, feedback=128)
    if dict(committed) != dict(adam=512, presentations=1024, feedback=512):
        raise ValueError('Only two events per arm may enter committed new work')
    return activity, events, costs, endpoints, dict(committed)


def diagnostic_tables(root):
    """Arm outcomes are descriptive; predictor contrasts share JOINT outcomes."""
    prefixes, publications, forecasts, readouts, predictors = [], [], [], [], []
    for arm in ARMS:
        for event in EVENTS:
            base = root/'arms'/arm/'events'/f'event_{event:03d}'
            bucket = read(base/'TRANSITION.json')
            publication = read(base/'PREDICTOR_PUBLICATION.json')
            if bucket['status'] != 'completed' or bucket['predictor_version'] != publication['deployed_version']:
                raise ValueError('A transition must retain its actual pre-event predictor version')
            publications.append(dict(arm=arm, **publication))
            for role in ('HIGH', 'LOW', 'NO_ERROR'):
                blocks = [b for b in bucket['paired_blocks']
                          if ('HIGH' if b['high'] else 'LOW' if b['has_error'] else 'NO_ERROR') == role]
                prefixes.append(dict(arm=arm, event=event, role=role, blocks=len(blocks),
                    original_prefix_occurrences=sum(b['L'] for b in blocks),
                    repair_opportunities=sum(b['has_error'] for b in blocks),
                    lost_prefix_blocks=sum(b['lost_prefix'] > 0 for b in blocks),
                    **{key: sum(b[key] or 0 for b in blocks) for key in PREFIX_METRICS},
                    scope='Matched native training-conditioning diagnostics; cross-arm outcomes follow different trajectories'))
            for phase, receipt in bucket['costs'].items():
                readouts.append(dict(arm=arm, event=event, phase=phase, wall_s=receipt['wall_s'],
                    work=receipt['work'], parent_scoring_s=receipt.get('parent_scoring_s', 0.)))
            refresh, history = publication['refresh'], publication['history']
            predictors.append(dict(arm=arm, event=event, used_version=publication['deployed_version'],
                next_version=publication['next_version'], fit_status=refresh['status'],
                fit_wall_s=refresh['fit_wall_s'], fitting_rows=sum(b['cohort']['rows'] for b in history['buckets']),
                fitting_blocks=sum(b['cohort']['blocks'] for b in history['buckets']),
                fitting_responses=sum(b['cohort']['responses'] for b in history['buckets']),
                history=' + '.join(b['transition'] for b in history['buckets']),
                published_for_next_event=event == 5, saved_only=event == 6))
            if arm == 'JOINT_SOFT':
                forecasts.extend(bucket['rows'])
    metrics, reliability = predictive_metrics(forecasts)
    # Each row uses the candidate's post-event labels. CURRENT is only a shadow
    # HIGH predictor here; its own trajectory labels never enter this contrast.
    for row in metrics:
        row['scope'] = 'Same JOINT_SOFT outcomes; HIGH compares CURRENT shadow, LOW compares past-LOW constant'
    response_losses = [dict(r, role=role) for role in ('LOW', 'HIGH') for r in _response_losses(forecasts, role)]
    return dict(prefixes=prefixes, publications=publications, forecasts=forecasts,
                predictive_metrics=metrics, reliability=reliability, response_losses=response_losses,
                readouts=readouts, predictors=predictors)


def readiness(root):
    paths = [root/'evaluation/STATUS.json'] + [root/'arms'/a/'STATUS.json' for a in ARMS]
    missing = [str(p) for p in paths if not p.is_file() or read(p).get('status') != 'completed']
    for arm in ARMS:
        for event in EVENTS:
            for name in ('TRANSITION.json', 'PREDICTOR_PUBLICATION.json'):
                path = root/'arms'/arm/'events'/f'event_{event:03d}'/name
                if not path.is_file():
                    missing.append(str(path))
    return missing


def outcome(serving):
    """The prespecified latency threshold is separate from statistical certainty."""
    comparison = serving['contrasts']['JOINT_SOFT_vs_CURRENT']
    latency = comparison['request_latency_s_degradation_pct']
    calls = comparison['verification_call_reduction_pct']
    within = latency['value'] is not None and latency['value'] <= .1
    return dict(observed_within_plus_0_1_pct=within,
        observed_request_degradation_pct=latency['value'], threshold_pct=.1,
        degradation_bound_supported=bool(latency['ci95'] and latency['ci95'][1] <= .1),
        speed_improvement_supported=bool(latency['ci95'] and latency['ci95'][1] < 0),
        acceptance_point_favors_joint=bool(calls['value'] is not None and calls['value'] > 0),
        recommendation=('Inconclusive' if latency['value'] is None else 'Keep current cumulative ADAPT' if not within else
                        'Keep provisionally' if calls['value'] is not None and calls['value'] >= 0 else 'Inconclusive'),
        recommendation_scope='Reporting judgment uses serving and acceptance together; no added execution gate or tuning',
        limitation='A point estimate within tolerance does not establish the +0.1% bound, equivalence or training-seed robustness')



def first_update_probe(root):
    """Compare scheduled first updates on CPU; preserve evidence before failing."""
    import torch
    from experiments.ok_continuation.resume import differences

    records = {arm: torch.load(root/'arms'/arm/'trainer/FIRST_UPDATE_PROBE.pt',
                              map_location='cpu', weights_only=False) for arm in ARMS}
    current, joint = (records[arm] for arm in ARMS)
    errors = []
    named = ('parameter', 'observation')
    if any(current[key] != joint[key] for key in named):
        errors.append('projection identity or gradient observation point changed')
    if current['parameter'] != 'layers.0.self_attn.k_proj.weight' or current['observation'] != 'response_mean_pre_clip':
        errors.append('prespecified projection or preclip observation missing')
    inputs = {arm: [{k:v for k,v in row.items() if k != 'record_id'} for row in record['inputs']]
              for arm,record in records.items()}
    if len(inputs['CURRENT']) != 2 or inputs['CURRENT'] != inputs['JOINT_SOFT']:
        errors.append('first-update response tokens or supervision differ')
    anchors = {arm: [r['sampled_anchors'] for r in record['responses']] for arm,record in records.items()}
    if len(anchors['CURRENT']) != 2 or anchors['CURRENT'] != anchors['JOINT_SOFT']:
        errors.append('first-update sampled anchors differ')
    rng_differences = differences(current['rng'], joint['rng'], 'rng')
    errors.extend(rng_differences)
    if not torch.equal(current['before'], joint['before']):
        errors.append('pre-update projection weights differ')
    if any(not torch.isfinite(record[name]).all() for record in records.values() for name in ('gradient','before','after')):
        errors.append('nonfinite first-update probe')
    difference = joint['gradient'].float()-current['gradient'].float()
    norm = float(current['gradient'].float().norm())
    result = dict(status='passed' if not errors else 'failed', errors=errors,
        parameter=current['parameter'], observation=current['observation'],
        shape=list(current['before'].shape), dtype=str(current['before'].dtype),
        input_and_anchor_match=inputs['CURRENT'] == inputs['JOINT_SOFT'] and anchors['CURRENT'] == anchors['JOINT_SOFT'],
        rng_equal=not rng_differences, parent_matrix_equal=torch.equal(current['before'],joint['before']),
        gradient_norm={a:float(r['gradient'].float().norm()) for a,r in records.items()},
        gradient_difference_norm=float(difference.norm()), gradient_max_absolute_difference=float(difference.abs().max()),
        gradient_relative_l2=float(difference.norm())/norm if norm else None,
        gradient_changed_elements=int((current['gradient'] != joint['gradient']).sum()),
        bf16_endpoint_changed_elements=int((current['after'] != joint['after']).sum()),
        bf16_elements_changed_from_parent={a:int((r['after'] != r['before']).sum()) for a,r in records.items()},
        matrices_elements=current['before'].numel(), cumulative_step=513, extra_optimizer_steps=0,
        response_summaries={a:compact(r['responses']) for a,r in records.items()},
        limitation='One named matrix; an unchanged probe does not prove whole-model equality')
    write_json(root/'FIRST_UPDATE_PROBE.json',result)
    if errors:
        raise ValueError('First scheduled update comparison failed: '+repr(errors))
    return result

def write_report(plan, output=None):
    root = Path(plan['root']); output = Path(output or root/'report')
    output.mkdir(parents=True, exist_ok=True)
    missing = readiness(root)
    if missing:
        write_json(output/'INCOMPLETE.json', dict(status='incomplete', execution_commit=plan['execution_commit'],
            missing_or_incomplete=missing, commands=actual_commands(root, plan), efficacy=None))
        (output/'REPORT.md').write_text('# Graded LOW-continuation GPU pilot\n\n'
            '**Inconclusive: execution is incomplete.**\n\n## Material Passport\n\n'
            'Experiment-agent run/validate; status INCOMPLETE. The fixed pilot has not completed. '
            'No benefit or rejection is inferred from missing work. See INCOMPLETE.json for preserved status.\n')
        return dict(status='incomplete', report=str(output/'REPORT.md'), recommendation=None)
    activity, events, costs, endpoints, committed = training_tables(root)
    diagnostics = diagnostic_tables(root)
    evaluated = read(root/'evaluation/STATUS.json')
    if (evaluated['completed_valid'], evaluated['invalid'], evaluated['unknown'], evaluated['unattempted']) != (792, 0, 0, 0):
        raise ValueError('The fixed serving work is incomplete or invalid')
    rows = [json.loads(line) for line in (root/'evaluation/MEASUREMENTS.jsonl').read_text().splitlines()]
    serving = summarize_serving(rows)
    assessment = outcome(serving)
    physical = {arm: work_summary(root/'arms'/arm/'WORK.jsonl') for arm in ARMS}
    physical['serving'] = work_summary(root/'SERVING_WORK.jsonl')
    for arm in ARMS:
        work = physical[arm]
        expected = dict(adam=256, presentation=512, response_forward=512, response_backward=512,
                        feedback_generation=256, teacher_preparation=256)
        if work['unresolved'] or any(work['completed'].get('production.'+key, 0) != count for key,count in expected.items()):
            raise ValueError('Committed physical work differs from two new events: '+arm)
        if work['completed'].get('startup.adam', 0):
            raise ValueError('Disposable startup must not add optimizer steps')
    expected_serving = {'production.scored_generation':768, 'production.warmup_generation':24, 'production.activation':12}
    if (physical['serving']['unresolved'] or physical['serving']['attempted'] != expected_serving
            or physical['serving']['completed'] != expected_serving):
        raise ValueError('Serving work ledger differs from the fixed schedule')
    readout_work = diagnostics['readouts']
    reads = sum(r['work'].get('response_reads_completed', 0) for r in readout_work)
    forwards = sum(r['work'].get('draft_forwards_completed', 0) for r in readout_work)
    if reads != 512 or forwards > 512:
        raise ValueError('Matched diagnostic work exceeds or omits the four event cohorts')
    clock = read(root/'CLOCK.json')
    if not clock['processes'] or any(p.get('ended_epoch') is None for p in clock['processes']):
        raise ValueError('Finish model phases before final CPU reduction')
    campaign = dict(elapsed_s=max(p['ended_epoch'] for p in clock['processes'])-clock['first_model_load_epoch'],
        occupied_card_s=sum((p['ended_epoch']-p['started_epoch'])*len(p['physical_gpus']) for p in clock['processes']),
        processes=clock['processes'], scope='Nested phase timers are not summed into occupied card time')
    cost_totals = {arm: {key:sum(r.get(key, 0.) for r in events if r['arm'] == arm) for key in (
        'training_s', 'collection_s', 'teacher_preparation_s', 'feature_persistence_s', 'checkpoint_save_s',
        'export_s', 'readout_before_s', 'readout_after_s', 'fit_s')} for arm in ARMS}
    activations = [json.loads(line) for line in (root/'evaluation/ACTIVATIONS.jsonl').read_text().splitlines()]
    if len(activations) != 12:
        raise ValueError('Serving activation costs must cover all twelve scheduled loads')
    serving_overhead = dict(activations=activations,
        backend_loading_s=sum(r['loading_s'] for r in activations),
        checkpoint_activation_s=sum(r['publication']['activation_s'] for r in activations),
        native_checkpoint_activation_s=sum(r['publication']['native_activation_s'] for r in activations),
        scope='Activation includes native load/cache/helper work; nested native time is not additive')
    costs.update(totals=cost_totals, campaign=campaign, serving_phase_wall_s=evaluated['wall_s'],
        serving_overhead=serving_overhead,
        readouts=readout_work, scope='Serving gains exclude feedback/training/readouts/loading; no training-inclusive speedup')
    accounting = dict(committed_new=committed, inherited_common_E4=[512,1024,4],
        final_each_arm=[768,1536,6], diagnostic_reads=reads, diagnostic_forwards=forwards,
        serving=serving['generation_accounting'], physical=physical)
    inputs = read(plan['evaluation_inputs'])
    ordinals = {r['request_id']:i for i,r in enumerate(inputs['evaluation_requests'])}
    warmups = {r['request_id']:i for i,r in enumerate(inputs['warmup_requests'])}
    probe = first_update_probe(root)
    allocations = {arm:allocation_summary([r for r in activity if r['arm']==arm]) for arm in ARMS}
    for name,value in [('SERVING_SUMMARY',compact(serving)), ('COSTS',costs), ('ENDPOINTS',endpoints),
        ('FIRST_UPDATE_PROBE',probe), ('WORK_ACCOUNTING',accounting), ('ASSESSMENT',assessment),
        ('ALLOCATION_SUMMARY',allocations)]:
        write_json(output/(name+'.json'),value)
    table(output/'PER_REQUEST.csv', [dict(request_ordinal=ordinals[r['request_id']],
        **{a+'_'+k:r[a][k] for a in ARMS for k in (*TIMES,*COUNT_FIELDS,'finish_reason')}) for r in serving['paired']])
    for phase,name,lookup in [('scored','ALL_REPEATS',ordinals),('warmup','WARMUPS',warmups)]:
        table(output/(name+'.csv'), [dict(request_ordinal=lookup[r['request_id']],
            **{k:r[k] for k in ('activation','repeat','group','method',*TIMES[:-1],*COUNT_FIELDS,'finish_reason','valid_measurement')},
            residual_s=r['request_latency_s']-r['native_generate_s']-r['cache_maintenance_s']) for r in rows if r['phase']==phase])
    table(output/'REPEAT_TOTALS.csv', [dict(arm=a,repeat=i,**{k:serving['totals'][a]['repeat_totals'][k][i] for k in TIMES})
                                      for a in ARMS for i in range(3)])
    for name,data in [('EVENT_SUMMARY',events), ('ALLOCATION_ACTIVITY',activity), ('PREFIX_OUTCOMES',diagnostics['prefixes']),
        ('PREDICTIVE_METRICS',diagnostics['predictive_metrics']), ('LOW_RELIABILITY',diagnostics['reliability']),
        ('FORECAST_FOLLOWERS',[compact(r) for r in diagnostics['forecasts']]),
        ('FORECAST_RESPONSES',[compact(r) for r in diagnostics['response_losses']]),
        ('PREDICTOR_EVENTS',diagnostics['predictors'])]:
        table(output/(name+'.csv'),data)
    for publication in diagnostics['publications']:
        arm,event,history = publication['arm'],publication['event'],publication['history']
        write_json(output/f'{arm}_HISTORY_AFTER_{event:03d}.json',dict(event=event,
            deployed_version=publication['deployed_version'],next_version=publication['next_version'],
            refresh=publication['refresh'],buckets=[dict(transition=b['transition'],cohort=b['cohort']) for b in history['buckets']]))
        for version,model in history['versions'].items():
            write_json(output/(arm+'_'+version+'.json'),model)
    write_json(output/'RUN.json',dict(status='completed',execution_commit=plan['execution_commit'],root=str(root),
        scientific_reference='6ce55605963aa2ec2dcbf5af41f03fd5c0f39a1e',endpoints=endpoints,
        commands=actual_commands(root,plan),serving_configuration=plan['serving'],configs=plan.get('configs'),
        original_training_horizon=7424,shared_root=plan.get('shared_root'),cpu_root=plan.get('cpu_root'),
        new_work=accounting,predictor_policy='Fixed within E5/E6; cumulative own labels; P7/J7 saved only'))
    write_json(output/'STATISTICAL_SCOPE.json',dict(status='ANALYZED',fallacy_types_checked=11,
        checks={'Simpson':'Eventwise and pooled predictive directions reported',
            'ecological':'Request-level latency/call pairs; no inference about all users or seeds',
            'selection':'Reused development panel and pre-event follower eligibility limit coverage',
            'collider':'Eligibility fixed before event outcome; no output-based panel selection',
            'base_rate':'Role-specific prevalence, losses and reliability retained',
            'regression_to_mean':'Arms share parent; role diagnostics alone do not establish causal repair',
            'survivorship':'Invalid/incomplete work cannot enter gain estimates',
            'multiple_searching':'Prespecified metrics all reported; intervals unadjusted',
            'forking_paths':'Fixed formula, seed, panels and endpoints; no result-dependent tuning',
            'causality':'Serving contrast is endpoint evidence; local correlations do not isolate mechanism',
            'reverse_causality':'Forecasts persisted before labels and next-event fitting'},
        interval_scope='Conditional on these fitted trajectories and repeated panel; no refits or training-seed uncertainty'))
    (output/'REPORT.md').write_text('\n'.join(report_lines(plan,serving,assessment,diagnostics,cost_totals,campaign,accounting,allocations,probe))+'\n')
    return dict(status='completed',report=str(output/'REPORT.md'),assessment=assessment)


def report_lines(plan, serving, assessment, diagnostics, costs, campaign, accounting, allocations, probe):
    comparison = serving['contrasts']['JOINT_SOFT_vs_CURRENT']; totals = serving['totals']
    rows = ['# Graded LOW-continuation GPU pilot', '', '**'+assessment['recommendation']+'.**', '',
        '## Material Passport', '', 'Experiment-agent run/validate; execution COMPLETED and interpretation ANALYZED. '
        f"Execution commit `{plan['execution_commit']}`; source PR72 `6ce5560`. Stage 1/project None and Graduate unchanged.", '',
        'Both arms restored the same complete E4 state (512 updates / 1,024 presentations), then ran their own '
        'E5 and E6 feedback trajectories. CURRENT retained HIGH-only cumulative ADAPT; JOINT_SOFT used the fixed '
        'PR72 joint predictor and graded LOW allocation. The final E6 states each have 768 updates / 1,536 presentations. '
        'No E7 training or hyperparameter tuning occurred.', '', '## Fresh paired serving', '',
        '| Metric | CURRENT | JOINT_SOFT |', '|---|---:|---:|']
    for title,key in [('Verification calls','verification_calls'),('Request seconds','request_latency_s'),
        ('Native generation seconds','native_generate_s'),('Cache-maintenance seconds','cache_maintenance_s'),
        ('Residual request seconds','residual_s'),('Native accepted draft tokens/call','native_accepted_per_call'),
        ('Stop-clipped accepted draft tokens/call','stop_clipped_accepted_per_call'),('Committed progress/call','committed_per_call')]:
        formatted = ['unavailable' if totals[a][key] is None else f'{totals[a][key]:.6f}' for a in ARMS]
        rows.append(f'| {title} | {formatted[0]} | {formatted[1]} |')
    rows.extend(['', 'JOINT_SOFT request-latency degradation (%; positive is slower): **'+
        estimate(comparison['request_latency_s_degradation_pct'])+'**. '
        f"The unrounded observed +0.1% tolerance is {'met' if assessment['observed_within_plus_0_1_pct'] else 'not met'}; "
        f"the 95% upper bound {'supports' if assessment['degradation_bound_supported'] else 'does not establish'} that limit.", '',
        'Verification-call reduction (%; positive favors JOINT_SOFT): **'+estimate(comparison['verification_call_reduction_pct'])+'**. '
        f"Request wins/regressions/ties: {comparison['wins']}/{comparison['regressions']}/{comparison['ties']}; "
        f"gross saved/added calls: {comparison['gross_calls_saved']}/{comparison['gross_calls_added']}, net {comparison['net_calls_saved']}.", '',
        'All 768 scored and 24 warmup executions match retained canonical tokens and termination, with repeat-consistent counts. '
        'Counts use one validated trajectory per request; timings use each request’s three-repeat mean. '
        'The 10,000 PCG64 seed-20261201 paired whole-request draws are shared across metrics. '
        'See SERVING_SUMMARY.json, PER_REQUEST.csv, ALL_REPEATS.csv and REPEAT_TOTALS.csv.', '',
        '## Learning and prediction evidence', '',
        'ALLOCATION_ACTIVITY.csv records complete native training pools, one row per original-forward presentation. '
        'Movement uses the complete repair budget and is distinct from the PR72 at-most-64-anchor CPU replay. '
        'ALLOCATION_SUMMARY.json includes HIGH-to-LOW transfer, LOW gains/losses and all-LOW behavior. '
        'FIRST_UPDATE_PROBE.json compares the prespecified first-layer projection gradient and BF16 post-step values. '
        'A changed probe establishes execution differences; an unchanged probe cannot establish whole-model equality.', '',
        f"First update: {probe['gradient_changed_elements']:,}/{probe['matrices_elements']:,} gradient elements differ; "
        f"gradient relative L2 difference {probe['gradient_relative_l2']}; {probe['bf16_endpoint_changed_elements']:,} BF16 endpoint elements differ. "
        f"Input/anchor/RNG/parent checks: {probe['status']}.", '',
        '| Arm | Repair budget | Movement vs native | Additional graded movement | HIGH-to-LOW transfer | All-LOW pools/active |',
        '|---|---:|---:|---:|---:|---:|'])
    for arm in ARMS:
        a=allocations[arm]
        rows.append(f"| {arm} | {a['repair_budget']:.6f} | {a['moved_mass']:.6f} | "
            f"{a['graded_vs_current_same_predictor_moved_mass']:.6f} | {a['high_to_low_transfer']:.6f} | "
            f"{int(a['all_low_pools'])}/{int(a['all_low_active_pools'])} |")
    rows.extend(['', 'Additional graded movement compares JOINT_SOFT against HIGH-only continuation with the same joint predictor scores. '
        'It is not a direct cross-arm coefficient comparison after trajectories diverge. CURRENT has no LOW redistribution.', '',
        '| Arm | Original role | Blocks | Repair opportunities | Useful repairs | Lost prefix occurrences | Net prefix gain |',
        '|---|---|---:|---:|---:|---:|---:|'])
    for arm in ARMS:
        for role in ('HIGH','LOW','NO_ERROR'):
            local=[r for r in diagnostics['prefixes'] if r['arm']==arm and r['role']==role]
            total={k:sum(r[k] for r in local) for k in ('blocks','repair_opportunities','useful_repair','lost_prefix','Y_full')}
            rows.append(f"| {arm} | {role} | {total['blocks']} | {total['repair_opportunities']} | "
                f"{total['useful_repair']} | {total['lost_prefix']} | {total['Y_full']:+} |")
    rows.extend(['', '| Event | Role | Metric | Reference loss | JOINT loss | Improvement [95% CI] |',
        '|---|---|---|---:|---:|---|'])
    for item in diagnostics['predictive_metrics']:
        if item['status']=='complete':
            rows.append(f"| {item['transition']} | {item['role']} | {item['metric']} | {item['reference_loss']:.6f} | "
                f"{item['joint_loss']:.6f} | {item['improvement']:+.6f} [{item['ci95_low']:+.6f}, {item['ci95_high']:+.6f}] |")
    rows.extend(['', 'LOW compares JOINT with its past-LOW constant; HIGH compares J5/J6 with CURRENT P5/P6 '
        'shadow predictions on the **same JOINT features and outcomes**. Shadow predictions affect neither learning nor fitting. '
        'Intervals use 2,000 whole-response draws, event-stratified when pooled, and the inherited response/block/follower weights. '
        'They condition on these fitted trajectories; all intervals are unadjusted.', '',
        'PREFIX_OUTCOMES.csv reports matched pre/post progress, useful repairs and losses by original HIGH/LOW/no-error role. '
        'Direct arm outcome differences follow different generated-feedback trajectories; they do not isolate a causal repair effect. '
        'PREDICTOR_EVENTS.csv and snapshots retain causal versions/cohort sizes; only shared D_init+D4 initialized E5, '
        'each arm’s own completed D5 initialized E6, and the after-E6 P7/J7 models were saved without use.', '',
        '## Cost and limits', '',
        f"Campaign elapsed {campaign['elapsed_s']/60:.2f} minutes; occupied-card time {campaign['occupied_card_s']/3600:.4f} hours. "
        f"New committed work: {accounting['committed_new']['feedback']} feedback responses, "
        f"{accounting['committed_new']['adam']} Adam updates and {accounting['committed_new']['presentations']} training presentations. "
        f"Matched diagnostic reads/forwards: {accounting['diagnostic_reads']}/{accounting['diagnostic_forwards']}.", '',
        '| Cost, seconds | CURRENT | JOINT_SOFT |','|---|---:|---:|'])
    for key in ('collection_s','teacher_preparation_s','training_s','readout_before_s','readout_after_s','fit_s','checkpoint_save_s','export_s'):
        rows.append(f"| {key} | {costs['CURRENT'][key]:.3f} | {costs['JOINT_SOFT'][key]:.3f} |")
    rows.extend(['', 'COSTS.json separates initialization/publication, preparation, training, diagnostics, fitting and serving; '
        'nested timers are not added into campaign time. Serving gains are not training-inclusive speedup. '
        'This is one fixed two-event screen on a reused development panel, not training-seed robustness, a 58-event result, '
        'or proof that predictor accuracy alone yields causal repair benefits. A wide interval or valid negative result remains a completed test. '
        'No additional arm, automatic tuning, new event or Graduate port follows. The 11-item ARS interpretation check is recorded in STATISTICAL_SCOPE.json.'])
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True)
    parser.add_argument('--output')
    arguments = parser.parse_args()
    write_report(read(arguments.plan), arguments.output)
