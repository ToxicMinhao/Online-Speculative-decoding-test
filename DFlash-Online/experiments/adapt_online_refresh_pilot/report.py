"""Reduce completed pilot receipts; incomplete work cannot produce efficacy claims."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path

from experiments.tail_adapt_confirmation.runtime import read, write_json, work_summary
from experiments.tail_adapt_confirmation.report import activity_summary
from .analysis import ARMS, TIMES, COUNT_FIELDS, summarize_serving, summarize_diagnostics, decision

PHYSICAL_ARMS = ('BOOTSTRAP', 'FROZEN', 'ONLINE')


def table(path, rows):
    rows = list(rows)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def compact(value):
    omitted = {'record_id', 'source_record_id', 'request_id', 'source_id', 'input_order', 'raw_path',
               'per_response', 'predictions', 'response_losses', 'paired', 'rows', 'buckets',
               'paired_blocks', 'response_readouts', 'p0_model', 'model', 'versions'}
    if isinstance(value, dict):
        return {k: compact(v) for k,v in value.items() if k not in omitted}
    if isinstance(value, list):
        return [compact(v) for v in value]
    return value


def training_tables(root):
    activity, events, costs, endpoints = [], [], {}, {}
    committed = Counter()
    for arm in PHYSICAL_ARMS:
        base = root/'arms'/arm
        status = read(base/'STATUS.json')
        expected_event = 4 if arm == 'BOOTSTRAP' else 7
        event_numbers = (4,) if arm == 'BOOTSTRAP' else (5, 6, 7)
        if (status['status'],status['events_completed'],status['global_step'],status['presentations']) != (
                'completed',expected_event,expected_event*128,expected_event*256):
            raise ValueError('Require complete shared bootstrap and final logical arms: '+arm)
        event_costs = {row['event']: row for row in status['event_costs']}
        if len(event_costs) != len(status['event_costs']) or set(event_costs) != set(event_numbers):
            raise ValueError('Missing or duplicate physical event cost: '+arm)
        costs[arm] = dict(worker_wall_s=status['worker_wall_s'],
            backend_loading_s=status['backend_loading_s'], trainer_loading_s=status['trainer_loading_s'],
            events=status['event_costs'], final_state_check=status['final_state_check'],
            startup=compact(status.get('startup', {})),
            physical_work=work_summary(base/'WORK.jsonl'))
        endpoints[arm] = dict(event=expected_event, checkpoint=status['checkpoint'], recovery=status['recovery'],
            global_step=status['global_step'], presentations=status['presentations'],
            final_state_check=status['final_state_check'])
        for event in event_numbers:
            receipt = read(base/'trainer/events'/f'event_{event:03d}'/'RESULT.json')
            if (receipt['status'],receipt['optimizer_steps'],receipt['response_presentations'],
                    receipt['start_step'],receipt['end_step']) != ('completed',128,256,(event-1)*128,event*128):
                raise ValueError('Committed event counters differ from the prescribed update horizon')
            identifiers = {r['record_id']: i for i,r in enumerate(receipt['features'])}
            if len(identifiers) != 128 or len(receipt['records']) != 256:
                raise ValueError('Committed feedback/presentation coverage changed')
            if Counter((r['record_id'],r['pass']) for r in receipt['records']) != Counter(
                    {(key,p): 1 for key in identifiers for p in (0,1)}):
                raise ValueError('Each feedback response must occur exactly once per pass')
            observations = []
            for ordinal,row in enumerate(receipt['records']):
                observation = row['response_observation']
                if observation['record_id'] != row['record_id']:
                    raise ValueError('Original-forward allocation observation lost response identity')
                entry = dict(arm=arm,event=event,presentation_ordinal=ordinal,
                    response_ordinal=(event-1)*128+identifiers[row['record_id']],pass_index=row['pass'],
                    optimizer_step_after=row['optimizer_step_after'],loss=observation['loss'],
                    **observation['continuation_repair'])
                if any(not math.isfinite(float(v)) for k,v in entry.items() if k != 'arm'):
                    raise ValueError('Nonfinite original-forward allocation observation')
                observations.append(entry)
            activity.extend(observations)
            measured = event_costs[event]
            events.append(dict(arm=arm,event=event,predictor_version=measured['predictor_version'],
                **activity_summary(observations),
                **{k:v for k,v in measured['training'].items() if isinstance(v,(int,float))},
                collection_s=measured['collection_s'],teacher_preparation_s=measured['teacher_preparation_s'],
                feature_persistence_s=measured['feature_persistence_s'],
                readout_before_s=measured.get('readout_before',0.),readout_after_s=measured.get('readout_after',0.),
                fit_s=measured.get('refresh',{}).get('fit_wall_s',0.)))
            committed.update(adam=128,presentations=256,feedback=128)
    if dict(committed) != dict(adam=896,presentations=1792,feedback=896):
        raise ValueError('Shared event must count once in physical work')
    return activity,events,costs,endpoints,dict(committed)


def estimate(value, digits=6):
    if value['value'] is None or value['ci95'] is None:
        return 'unavailable'
    return f"{value['value']:+.{digits}f} [{value['ci95'][0]:+.{digits}f}, {value['ci95'][1]:+.{digits}f}]"


def actual_commands(root, plan):
    evidence = {}
    for name in ('RUN.json','COMMANDS.json','LAUNCH.json'):
        if (root/name).is_file():
            evidence[name] = read(root/name)
    if 'actual_commands' in plan:
        evidence['sealed_actual_commands'] = plan['actual_commands']
    return evidence


def readiness(root):
    missing = []
    for arm in PHYSICAL_ARMS:
        path = root/'arms'/arm/'STATUS.json'
        if not path.is_file() or read(path).get('status') != 'completed':
            missing.append(str(path))
    for arm,event in [('BOOTSTRAP',4),('ONLINE',5),('ONLINE',6),('ONLINE',7)]:
        for name in ('TRANSITION.json','PREDICTOR_PUBLICATION.json'):
            path = root/'arms'/arm/'events'/f'event_{event:03d}'/name
            if not path.is_file():
                missing.append(str(path))
    path = root/'evaluation/STATUS.json'
    if not path.is_file() or read(path).get('status') != 'completed':
        missing.append(str(path))
    return missing


def incomplete_report(plan, output, missing):
    root = Path(plan['root'])
    statuses = {arm: read(path) for arm in PHYSICAL_ARMS
                if (path := root/'arms'/arm/'STATUS.json').is_file()}
    evaluation = read(root/'evaluation/STATUS.json') if (root/'evaluation/STATUS.json').is_file() else None
    result = dict(status='incomplete',execution_commit=plan['execution_commit'],missing_or_incomplete=missing,
        arms=compact(statuses),evaluation=evaluation,efficacy=None,decision=None,
        commands=actual_commands(root,plan),reason='The fixed pilot is unfinished; no endpoint selection is inferred')
    write_json(output/'INCOMPLETE.json', result)
    (output/'REPORT.md').write_text('# ADAPT predictor refresh pilot: incomplete\n\n'
        '## Material Passport\n\nMode: experiment-agent run/validate. Status: INCOMPLETE. '
        'Source: retained pilot receipts. Stage 1/project None unchanged.\n\n'
        f"Execution `{plan['execution_commit']}`. The fixed two-arm pilot has not completed. "
        'No serving gain, predictive advantage or pilot mechanism selection is available. '
        'The established frozen ADAPT remains the prior method; this is not a negative refresh result.\n\n'
        'Missing or unfinished artifacts:\n\n'+'\n'.join('- `'+p+'`' for p in missing)+'\n\n'
        'Available statuses, failures, commands and recorded costs are retained in `INCOMPLETE.json`. '
        'Do not replace missing results with historical endpoint measurements.\n')
    return dict(status='incomplete',report=str(output/'REPORT.md'),decision=None)


def write_report(plan, output=None):
    root = Path(plan['root']); output = Path(output or root/'report')
    output.mkdir(parents=True,exist_ok=True)
    missing = readiness(root)
    if missing:
        return incomplete_report(plan,output,missing)
    activity,events,costs,endpoints,committed = training_tables(root)
    rows = [json.loads(line) for line in (root/'evaluation/MEASUREMENTS.jsonl').read_text().splitlines()]
    evaluated = read(root/'evaluation/STATUS.json')
    if (evaluated['completed_valid'],evaluated['invalid'],evaluated['unknown'],evaluated['unattempted']) != (792,0,0,0):
        raise ValueError('Serving completion is incomplete or invalid')
    serving = summarize_serving(rows)
    buckets,publications = [],[]
    for arm,event in [('BOOTSTRAP',4),('ONLINE',5),('ONLINE',6),('ONLINE',7)]:
        base = root/'arms'/arm/'events'/f'event_{event:03d}'
        buckets.append(read(base/'TRANSITION.json'))
        publications.append(read(base/'PREDICTOR_PUBLICATION.json'))
    diagnostics = summarize_diagnostics(buckets,publications)
    selected = decision(serving,diagnostics)
    serving['decision'] = selected
    readout_costs = [dict(event=b['event'],phase=phase,wall_s=receipt['wall_s'],work=receipt['work'],
                         parent_scoring_s=receipt.get('parent_scoring_s',0.))
                    for b in buckets for phase,receipt in b['costs'].items()]
    reads = sum(r['work'].get('response_reads_completed',0) for r in readout_costs)
    forwards = sum(r['work'].get('draft_forwards_completed',0) for r in readout_costs)
    if reads != 512 or forwards != 2*sum(bool(r['anchors']) for b in buckets for r in b['response_readouts']):
        raise ValueError('Readout response/forward accounting does not match the four saved cohorts')
    physical = {arm:work_summary(root/'arms'/arm/'WORK.jsonl') for arm in PHYSICAL_ARMS}
    physical['serving'] = work_summary(root/'SERVING_WORK.jsonl')
    for arm in PHYSICAL_ARMS:
        expected = 128 if arm == 'BOOTSTRAP' else 384
        completed = physical[arm]['completed']
        for key,count in dict(adam=expected,presentation=2*expected,response_forward=2*expected,
                              response_backward=2*expected,feedback_generation=expected,teacher_preparation=expected).items():
            if completed.get('production.'+key,0) != count:
                raise ValueError('Physical committed work mismatch: '+arm+' '+key)
        if physical[arm]['unresolved']:
            raise ValueError('Unresolved physical work cannot silently enter a final report')
    for key,count in dict(scored_generation=768,warmup_generation=24,activation=12).items():
        if physical['serving']['completed'].get('production.'+key,0) != count:
            raise ValueError('Serving work ledger differs from fixed two-arm work')
    allocation = {arm:activity_summary([r for r in activity if r['arm']==arm]) for arm in PHYSICAL_ARMS}
    clock = read(root/'CLOCK.json') if (root/'CLOCK.json').exists() else None
    campaign_cost = dict(status='unavailable',reason='No original-clock receipt retained')
    if clock and clock.get('processes'):
        if any(r.get('ended_epoch') is None for r in clock['processes']):
            raise ValueError('Model process is still active during final CPU reduction')
        campaign_cost = dict(status='complete',
            elapsed_s=max(r['ended_epoch'] for r in clock['processes'])-clock['first_model_load_epoch'],
            occupied_card_s=sum((r['ended_epoch']-r['started_epoch'])*len(r['physical_gpus']) for r in clock['processes']),
            processes=clock['processes'],scope='Nested phase timers are not added to occupied-card totals')
    cost_totals = {arm:{key:sum(r[key] for r in events if r['arm']==arm)
                        for key in ('training_s','collection_s','teacher_preparation_s','feature_persistence_s',
                                    'readout_before_s','readout_after_s','fit_s')}
                   for arm in PHYSICAL_ARMS}
    added = dict(readout_s=sum(r['wall_s'] for r in readout_costs),
        fitting_s=sum(p['refresh']['fit_wall_s'] for p in publications),
        online_minus_frozen_training_s=cost_totals['ONLINE']['training_s']-cost_totals['FROZEN']['training_s'],
        online_minus_frozen_worker_s=costs['ONLINE']['worker_wall_s']-costs['FROZEN']['worker_wall_s'],
        serving_phase_wall_s=evaluated['wall_s'],
        scope='Readout includes scoring; fitting separate; shared bootstrap counted once; no training-inclusive speedup')
    accounting = dict(committed_physical=committed,inherited_parent=[384,768,3],
        shared_event4=[512,1024,4],final_per_logical_arm=[896,1792,7],physical=physical,
        diagnostic_response_reads=reads,diagnostic_forwards=forwards,serving=serving['generation_accounting'])
    forecast = diagnostics['pooled_prediction']
    inputs = read(plan['evaluation_inputs'])
    ordinal = {r['request_id']:i for i,r in enumerate(inputs['evaluation_requests'])}
    warmup_ordinal = {r['request_id']:i for i,r in enumerate(inputs['warmup_requests'])}
    for name,value in [('SERVING_SUMMARY',compact(serving)),('DIAGNOSTICS',compact(diagnostics)),
            ('TRAINING_COSTS',costs),('COST_TOTALS',dict(by_physical_arm=cost_totals,added=added)),
            ('READOUT_COSTS',readout_costs),('CAMPAIGN_COSTS',campaign_cost),('ENDPOINTS',endpoints),
            ('WORK_ACCOUNTING',accounting),('ALLOCATION_SUMMARY',allocation),('DECISION',selected),
            ('COMMANDS',actual_commands(root,plan))]:
        write_json(output/(name+'.json'),value)
    for publication in publications:
        event = publication['event']; history = publication['history']
        write_json(output/f'PREDICTOR_HISTORY_AFTER_{event:03d}.json',dict(event=event,
            deployed_version=publication['deployed_version'],next_version=publication['next_version'],
            refresh=publication['refresh'],window=history['window'],
            history=[dict(transition=b['transition'],cohort=b['cohort']) for b in history['buckets']]))
        for version,model in history['versions'].items():
            write_json(output/(version+'.json'),model)
    table(output/'PER_REQUEST.csv',[dict(request_ordinal=ordinal[r['request_id']],
        **{a+'_'+k:r[a][k] for a in ARMS for k in (*TIMES,*COUNT_FIELDS,'finish_reason')}) for r in serving['paired']])
    for phase,name,lookup in [('scored','ALL_REPEATS',ordinal),('warmup','WARMUPS',warmup_ordinal)]:
        table(output/(name+'.csv'),[dict(request_ordinal=lookup[r['request_id']],
            **{k:r[k] for k in ('activation','repeat','group','method',*TIMES[:-1],*COUNT_FIELDS,'finish_reason','valid_measurement')},
            residual_s=r['request_latency_s']-r['native_generate_s']-r['cache_maintenance_s']) for r in rows if r['phase']==phase])
    table(output/'REPEAT_TOTALS.csv',[dict(arm=a,repeat=i,**{k:serving['totals'][a]['repeat_totals'][k][i] for k in TIMES})
                                    for a in ARMS for i in range(3)])
    table(output/'EVENT_SUMMARY.csv',events)
    table(output/'ALLOCATION_ACTIVITY.csv',activity)
    table(output/'DIAGNOSTIC_RESPONSES.csv',[compact(r) for s in diagnostics['stages'] for r in s['mechanism']['per_response']])
    table(output/'FORECAST_RESPONSES.csv',[compact(r) for s in diagnostics['stages'] for r in s['prediction']['response_losses']])
    table(output/'FORECAST_FOLLOWERS.csv',[compact(r) for s in diagnostics['stages'] for r in s['prediction']['predictions']])
    table(output/'PREDICTOR_EVENTS.csv',[event_row(s) for s in diagnostics['stages']])
    run = dict(execution_commit=plan['execution_commit'],scientific_reference=plan.get('scientific_reference_commit',
        '45ea401b7ebe65c0e80b0de1634be4cdb280ba5b'),root=str(root),status='completed',
        parent=plan.get('parents',{}),endpoints=endpoints,commands=actual_commands(root,plan),
        serving_configuration=plan.get('serving'),configs=plan.get('configs'),
        panel='Reused PR68/PR65 128-request OpenCode development panel and two warmups',
        predictor_snapshots='P0/P5/P6/P7/P8 when successfully fitted; P8 is saved only',
        original_training_horizon=7424)
    write_json(output/'RUN.json',run)
    write_json(output/'STATISTICAL_SCOPE.json', statistical_scope(diagnostics))
    (output/'REPORT.md').write_text('\n'.join(report_lines(plan,serving,diagnostics,cost_totals,added,campaign_cost,accounting))+'\n')
    return dict(status='completed',report=str(output/'REPORT.md'),decision=selected)


def event_row(stage):
    p,m = stage['prediction'],stage['mechanism']
    row = dict(event=stage['event'],predictor_version=stage['predictor_version'],
        eligible_responses=p['eligible_responses'],eligible_blocks=p['eligible_blocks'],eligible_followers=p['eligible_rows'],
        label_prevalence=p.get('label_prevalence'),mean_P0=p.get('mean_probabilities',{}).get('P0'),
        mean_ONLINE=p.get('mean_probabilities',{}).get('ONLINE'),refresh_status=stage['refresh']['status'],
        next_version=stage['refresh']['version'],fit_history=' + '.join(stage['refresh']['fit_history']),
        **m['totals'])
    for metric in ('log_loss','brier'):
        val=p.get('ONLINE_over_P0',{}).get(metric,{})
        row[metric+'_improvement']=val.get('value')
        row[metric+'_ci95']=json.dumps(val.get('ci95'))
    row.update({role+'_'+key:value for role,data in m['prefix_by_origin_role'].items() for key,value in data.items()})
    return row


def statistical_scope(diagnostics):
    prediction=diagnostics['pooled_prediction']
    signs=[s['prediction'].get('ONLINE_over_P0',{}).get('log_loss',{}).get('value')
           for s in diagnostics['stages'] if s['event']>=5]
    return dict(status='ANALYZED',fallacy_types_checked=11,checks={
        'Simpson':dict(per_event_log_loss_improvement=signs,pooled=prediction.get('ONLINE_over_P0')),
        'ecological':'Claims restricted to this request panel and recorded response cohorts',
        'selection_Berkson':'Reused development panel and HIGH eligibility restrict generalization',
        'collider':'Eligibility derived only from pre-event state, not future labels',
        'base_rate':'Weighted label prevalence and mean probabilities reported per event and pooled',
        'regression_to_mean':'No improvement attributed to selected difficult blocks alone',
        'survivorship':'All scheduled valid serving and zero-anchor diagnostic responses retained; failed work separately retained',
        'look_elsewhere':'All planned per-event/pooled primary and secondary metrics reported; intervals descriptive, no significance search',
        'forking_paths':'Fixed W=3, feature set, endpoint7, seeds, threshold and weights; no tuning',
        'causation':'Forecast/allocation observations do not establish causal repair value',
        'reverse_causality':'Probabilities saved before128 drafter updates; labels assessed before next-event fit'},
        uncertainty='95% intervals conditional on one adaptive trajectory; no multiplicity-adjusted joint inference or seed robustness claim')


def report_lines(plan,serving,diagnostics,costs,added,campaign,accounting):
    chosen=serving['decision']; contrast=serving['contrasts']['ONLINE_vs_FROZEN']
    prediction=diagnostics['pooled_prediction']
    forecast='unavailable' if prediction['status']!='complete' else estimate(prediction['ONLINE_over_P0']['log_loss'])
    brier='unavailable' if prediction['status']!='complete' else estimate(prediction['ONLINE_over_P0']['brier'])
    frozen,online=(serving['totals'][a] for a in ARMS)
    lines=['# ADAPT online predictor refresh: short pilot','','## Material Passport','',
        'Mode: experiment-agent run/validate. Status: ANALYZED. Sources: retained execution receipts; '
        'this CPU reduction is not an independent model replication. Stage 1/project None unchanged.','',
        f"Execution `{plan['execution_commit']}`. **Recommendation: retain {chosen['selected']} ADAPT for the mechanism freeze.** "
        'This applies the fixed unrounded pilot rule; no window/feature/optimizer search or large experiment follows.','',
        '| Decision measure | Observed result (paired 95% CI where applicable) |','|---|---|',
        f"| Complete-request change, ONLINE vs FROZEN | {estimate(contrast['request_latency_s_degradation_pct'])}% |",
        f"| Verification calls | {frozen['verification_calls']:.0f} → {online['verification_calls']:.0f}; reduction {estimate(contrast['verification_call_reduction_pct'])}% |",
        f"| Native accepted tokens/call | {frozen['native_accepted_per_call']} → {online['native_accepted_per_call']} |",
        f"| Prospective E5–E7 log-loss improvement, P0−ONLINE | {forecast} |",
        f"| Prospective E5–E7 Brier improvement, P0−ONLINE | {brier} |",
        f"| Refreshes | {diagnostics['refreshes']['successful']} fitted / {diagnostics['refreshes']['skipped']} skipped; {diagnostics['refreshes']['successful_deployed']} newly fitted versions deployed before E5–E7 |",
        f"| Diagnostic repair-coefficient movement, E5–E7 | L1 {diagnostics['prospective_allocation_l1']:.9g} |",
        f"| Added measurement/fitting cost | Readouts {added['readout_s']:.3f}s; fits {added['fitting_s']:.3f}s |",
        f"| ONLINE−FROZEN E5–E7 training time | {added['online_minus_frozen_training_s']:+.3f}s |",'',
        f"Observed +0.1% serving rule met: {chosen['observed_degradation_pct'] <= .1}. "
        f"The interval supports the +0.1% bound: {chosen['degradation_bound_supported']}; "
        f"faster serving supported: {chosen['speed_improvement_supported']}. "
        'Statistical significance is not an additional selection gate, and an interval crossing zero is not equivalence. '
        +chosen['limitation']+'.','',
        'Both variants restored the retained PR68 ADAPT event-3 complete recovery: 384 Adam updates/768 presentations. '
        'One shared P0 event4 (128 new updates) produced the common branch point. FROZEN and ONLINE each completed '
        'events5–7 with their own target-verified feedback. Each logical endpoint is event7 at896 updates/1792 presentations; '
        'physical work is seven events/896 new updates/1792 presentations, counting the shared event once. '
        'The original7424-update horizon, training objective, FP32 score/PAIR arithmetic, BF16 drafter and decoding remain fixed.','',
        'Serving reused the PR68/PR65 128-request OpenCode development panel, two warmups and retained native-F references. '
        'Both new event7 exports were measured on designated GPU0, with no concurrent training. All768 scored generations '
        'and24 warmups across12 activations passed canonical-token/termination and repeated-count checks. '
        'Three repeats are averaged within request, then complete-request sums define degradation; negative means faster. '
        'Calls use one deterministic trajectory, with no historical-state call gate.','',
        f"Call wins/regressions/ties: {contrast['wins']}/{contrast['regressions']}/{contrast['ties']}; "
        f"gross calls saved/added: {contrast['gross_calls_saved']}/{contrast['gross_calls_added']}. "
        f"Complete-request wins/regressions/ties: {contrast['time_request_outcomes']['request_latency_s']}. "
        'The serving intervals use10000 paired whole-request PCG64 draws, seed20261130, common across metrics. '
        'Native generation, cache, other/residual time, acceptance, repeats and terminations are in the accompanying tables.','',
        '| Event | Deployed | Eligible responses / blocks / followers | Log-loss improvement [95% CI] | Brier improvement [95% CI] | Coefficient L1 |',
        '|---|---|---|---|---|---:|']
    for stage in diagnostics['stages']:
        p=stage['prediction']; complete=p['status']=='complete'
        lines.append(f"| E{stage['event']}{' (bootstrap context)' if stage['event']==4 else ''} | {stage['predictor_version']} | "
            f"{p['eligible_responses']} / {p['eligible_blocks']} / {p['eligible_rows']} | "
            f"{estimate(p['ONLINE_over_P0']['log_loss']) if complete else 'unavailable'} | "
            f"{estimate(p['ONLINE_over_P0']['brier']) if complete else 'unavailable'} | "
            f"{stage['mechanism']['totals']['coefficients_l1']:.8g} |")
    lines += ['',
        'Forecasts compare P0 and the deployed predictor on the same pre-event features and same ONLINE outcomes, '
        'after128 updates on exactly the same response/anchor. Eligibility uses the pre-event HIGH/later-follower rules, '
        'including correctly predicted zero-margin ties; the target is complete-prefix reachability. '
        'E4 is shared bootstrap context; only E5–E7 enter prospective pooled results. The2000 whole-response PCG64 draws '
        '(seed20261130) are stratified by event when pooled. Precomputed equal-block/equal-follower response losses '
        'preserve sampled-response multiplicity and equal eligible-response weighting; events do not receive equal mass.','',
        'Same-forward score and repair-coefficient movement use the saved diagnostic anchors (at most64 per selected '
        'response), not the full native training anchor pool. Signed prefix change, lost-prefix token/block counts, '
        'prevalence, mean probabilities and history membership appear per event in PREDICTOR_EVENTS.csv/DIAGNOSTICS.json. '
        'Full-training allocation activity is preserved separately. Better forecasts and allocation movement alone '
        'do not establish the causal value of additional repair weight.','',
        '| Physical branch | Training s | Collection s | Teacher preparation s | Readout s | Fitting s |',
        '|---|---:|---:|---:|---:|---:|']
    for arm in PHYSICAL_ARMS:
        c=costs[arm]
        lines.append(f"| {arm} | {c['training_s']:.3f} | {c['collection_s']:.3f} | {c['teacher_preparation_s']:.3f} | "
                     f"{c['readout_before_s']+c['readout_after_s']:.3f} | {c['fit_s']:.3f} |")
    lines += ['',f"Serving phase wall time {added['serving_phase_wall_s']:.3f}s; diagnostic response readouts "
        f"{accounting['diagnostic_response_reads']}/512, actual forwards {accounting['diagnostic_forwards']}. "
        'Readout wall time includes allocation replay; fit times are separate. Worker, training, checkpoint, publication '
        'and persistence timers can nest and must not be summed blindly. Shared/bootstrap work, startup work and any '
        'failed physical attempts remain separate in WORK_ACCOUNTING.json and TRAINING_COSTS.json. '
        'No training-inclusive speedup is claimed.','',
        ('Campaign elapsed/occupied-card hours: '+f"{campaign['elapsed_s']/3600:.4f}/{campaign['occupied_card_s']/3600:.4f}."
         if campaign['status']=='complete' else 'Original-clock campaign total is unavailable; recorded component costs remain explicit.'),'',
        'Actual prepare/run/resume/report command receipts are in COMMANDS.json; endpoint/recovery locations in '
        'ENDPOINTS.json; execution revision and configuration references in RUN.json. Predictor snapshots and three-bucket '
        'history membership are retained; P8 is saved afterE7 and was not deployed in scored training. '
        'Private feedback/tokens and compact observations stay in the run directory. Transient teacher tensors may '
        'have been retired after labels were preserved; they are not described as archived.','',
        'This is one inherited training origin and one reused development panel. Timing repeats and response '
        'bootstrap samples are not independent adaptive-training replications. The eleven statistical interpretation '
        'checks and scope limits are recorded in STATISTICAL_SCOPE.json. The pilot closes this extension choice; '
        'it does not authorize a58-event continuation, Graduate integration or another search.']
    return lines


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',required=True); parser.add_argument('--output')
    args=parser.parse_args()
    print(write_report(read(args.plan),args.output))
