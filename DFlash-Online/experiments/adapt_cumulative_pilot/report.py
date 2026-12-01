"""Report one new cumulative trajectory against explicit historical PR70 references."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

from experiments.adapt_online_refresh_pilot.report import table, compact, actual_commands, estimate
from experiments.tail_adapt_confirmation.report import activity_summary
from experiments.tail_adapt_confirmation.runtime import read, write_json, work_summary
from .analysis import (ARMS, REFERENCES, TIMES, COUNT_FIELDS, summarize_candidate, load_historical,
                       compare_historical, summarize_diagnostics, display_names, TIMING_LIMITATION)

PHYSICAL_ARMS = ARMS


def training_tables(root):
    activity, events, costs, endpoints = [], [], {}, {}
    committed = Counter()
    for arm in PHYSICAL_ARMS:
        base = root/'arms'/arm
        status = read(base/'STATUS.json')
        expected_event = 7
        event_numbers = (5, 6, 7)
        if (status['status'],status['events_completed'],status['global_step'],status['presentations']) != (
                'completed',expected_event,expected_event*128,expected_event*256):
            raise ValueError('Require the complete candidate endpoint: '+arm)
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
    if dict(committed) != dict(adam=384,presentations=768,feedback=384):
        raise ValueError('Only three candidate events may enter new physical work')
    return activity,events,costs,endpoints,dict(committed)


def readiness(root):
    paths=[root/'arms/CUMULATIVE/STATUS.json',root/'evaluation/STATUS.json']
    missing=[str(p) for p in paths if not p.is_file() or read(p).get('status')!='completed']
    for event in (5,6,7):
        for name in ('TRANSITION.json','PREDICTOR_PUBLICATION.json'):
            path=root/'arms/CUMULATIVE/events'/f'event_{event:03d}'/name
            if not path.is_file():missing.append(str(path))
    return missing


def write_report(plan,output=None):
    root=Path(plan['root']);output=Path(output or root/'report')
    output.mkdir(parents=True,exist_ok=True)
    missing=readiness(root)
    if missing:
        receipt=dict(status='incomplete',execution_commit=plan['execution_commit'],missing_or_incomplete=missing,
                     commands=actual_commands(root,plan),efficacy=None,recommendation=None)
        write_json(output/'INCOMPLETE.json',receipt)
        (output/'REPORT.md').write_text('# ADAPT cumulative-history pilot: incomplete\n\n'
            '## Material Passport\n\nMode: experiment-agent run/validate. Status: INCOMPLETE. Stage 1/project None unchanged.\n\n'
            f"Execution `{plan['execution_commit']}` has not completed the fixed candidate trajectory and evaluation. "
            'No result or recommendation is inferred from missing work. Historical PR70 references do not substitute '
            'for a new candidate measurement. Missing artifacts and actual commands are in INCOMPLETE.json.\n')
        return dict(status='incomplete',report=str(output/'REPORT.md'),recommendation=None)
    activity,events,costs,endpoints,committed=training_tables(root)
    inputs=read(plan['evaluation_inputs'])
    rows=[json.loads(line) for line in (root/'evaluation/MEASUREMENTS.jsonl').read_text().splitlines()]
    evaluated=read(root/'evaluation/STATUS.json')
    if (evaluated['completed_valid'],evaluated['invalid'],evaluated['unknown'],evaluated['unattempted'])!=(396,0,0,0):
        raise ValueError('The new single-arm schedule is incomplete or invalid')
    candidate=summarize_candidate(rows)
    historical=load_historical(plan,inputs)
    serving=compare_historical(candidate,historical)
    buckets=[];publications=[]
    for event in (5,6,7):
        base=root/'arms/CUMULATIVE/events'/f'event_{event:03d}'
        buckets.append(read(base/'TRANSITION.json'));publications.append(read(base/'PREDICTOR_PUBLICATION.json'))
    diagnostics=summarize_diagnostics(buckets,publications)
    physical={arm:work_summary(root/'arms'/arm/'WORK.jsonl') for arm in ARMS}
    physical['serving']=work_summary(root/'SERVING_WORK.jsonl')
    expected=dict(adam=384,presentation=768,response_forward=768,response_backward=768,
                  feedback_generation=384,teacher_preparation=384)
    completed=physical['CUMULATIVE']['completed']
    if physical['CUMULATIVE']['unresolved'] or any(completed.get('production.'+k,0)!=v for k,v in expected.items()):
        raise ValueError('Candidate committed physical work does not match three new events')
    if completed.get('startup.adam',0)!=0:
        raise ValueError('Startup must execute zero Adam steps')
    serving_work=physical['serving']
    expected_serving={'production.scored_generation':384,'production.warmup_generation':12,'production.activation':6}
    if serving_work['unresolved'] or serving_work['attempted']!=expected_serving or serving_work['completed']!=expected_serving:
        raise ValueError('A comparator, retry or missing call entered the fixed new serving budget')
    readout_costs=[dict(event=b['event'],phase=phase,wall_s=r['wall_s'],work=r['work'])
                  for b in buckets for phase,r in b['costs'].items()]
    reads=sum(r['work'].get('response_reads_completed',0) for r in readout_costs)
    forwards=sum(r['work'].get('draft_forwards_completed',0) for r in readout_costs)
    if reads!=384 or forwards!=2*sum(bool(r['anchors']) for b in buckets for r in b['response_readouts']):
        raise ValueError('Only matched candidate E5-E7 response readouts may enter new costs')
    clock=read(root/'CLOCK.json')
    if not clock['processes'] or any(p.get('ended_epoch') is None for p in clock['processes']):
        raise ValueError('Finish model phases before final CPU report')
    campaign=dict(elapsed_s=max(p['ended_epoch'] for p in clock['processes'])-clock['first_model_load_epoch'],
        occupied_card_s=sum((p['ended_epoch']-p['started_epoch'])*len(p['physical_gpus']) for p in clock['processes']),
        processes=clock['processes'],scope='Only this candidate campaign; inherited PR70 work excluded')
    cost_totals={key:sum(r[key] for r in events) for key in ('training_s','collection_s','teacher_preparation_s',
        'feature_persistence_s','checkpoint_save_s','export_s','readout_before_s','readout_after_s','fit_s')}
    cost_totals.update(readout_s=sum(r['wall_s'] for r in readout_costs),serving_phase_wall_s=evaluated['wall_s'],
        inherited_P5_fit_new_seconds=0.,inherited_E4_new_adam=0,
        new_fit_count=len(publications),startup_forward=completed.get('startup.response_forward',0),
        startup_backward=completed.get('startup.response_backward',0),startup_adam=completed.get('startup.adam',0))
    accounting=dict(committed_new=committed,inherited_E4=[512,1024,4],final_cumulative=[896,1792,7],
        new_readout_responses=reads,new_readout_forwards=forwards,new_serving=candidate['generation_accounting'],
        new_comparator_generations=0,new_canonical_generations=0,physical=physical)
    assessment=dict(primary='CUMULATIVE_vs_ONLINE',observed_plus_0_1_pct={a:serving['contrasts']['CUMULATIVE_vs_'+a]
        ['observed_within_plus_0_1_pct'] for a in REFERENCES},latency_bound_established=False,
        automatic_adoption_rule=None,recommendation='Reserved for review of the fixed results; no new automatic multi-condition gate',
        prospective_log_loss_improvement=diagnostics['pooled_prediction'].get('CUMULATIVE_over_P0',{}).get('log_loss'),
        allocation_l1=diagnostics['allocation_l1'])
    for name,value in [('SERVING_SUMMARY',compact(serving)),('DIAGNOSTICS',compact(diagnostics)),
        ('TRAINING_COSTS',costs),('COST_TOTALS',cost_totals),('READOUT_COSTS',readout_costs),
        ('CAMPAIGN_COSTS',campaign),('ENDPOINTS',endpoints),('WORK_ACCOUNTING',accounting),
        ('ASSESSMENT',assessment),('ALLOCATION_SUMMARY',activity_summary(activity)),
        ('HISTORICAL_SOURCE',historical['source']),('COMMANDS',actual_commands(root,plan))]:
        write_json(output/(name+'.json'),value)
    for publication in publications:
        event=publication['event'];history=publication['history']
        write_json(output/f'PREDICTOR_HISTORY_AFTER_{event:03d}.json',dict(event=event,retention='cumulative',
            deployed_version=publication['deployed_version'],next_version=publication['next_version'],
            refresh=display_names(publication['refresh']),
            history=[dict(internal_id=b['transition'],label=display_names(b['transition']),cohort=b['cohort'])
                     for b in history['buckets']]))
        for version,model in history['versions'].items():
            write_json(output/(version+'.json'),model)
    ordinal={r['request_id']:i for i,r in enumerate(inputs['evaluation_requests'])}
    warmup_ord={r['request_id']:i for i,r in enumerate(inputs['warmup_requests'])}
    table(output/'PER_REQUEST.csv',[dict(request_ordinal=ordinal[r['request_id']],
        **{a+'_'+k:r[a][k] for a in (*ARMS,*REFERENCES) for k in (*TIMES,*COUNT_FIELDS,'finish_reason')})
        for r in serving['paired']])
    for phase,name,lookup in [('scored','ALL_REPEATS',ordinal),('warmup','WARMUPS',warmup_ord)]:
        table(output/(name+'.csv'),[dict(request_ordinal=lookup[r['request_id']],measurement_origin='new_CUMULATIVE',
            **{k:r[k] for k in ('activation','repeat','group','method',*TIMES[:-1],*COUNT_FIELDS,'finish_reason','valid_measurement')},
            residual_s=r['request_latency_s']-r['native_generate_s']-r['cache_maintenance_s']) for r in rows if r['phase']==phase])
    table(output/'HISTORICAL_REPEATS.csv',[dict(request_ordinal=ordinal[r['request_id']],measurement_origin='historical_PR70',
        **{k:r[k] for k in ('activation','repeat','group','method',*TIMES,*COUNT_FIELDS,'finish_reason')})
        for r in historical['rows']])
    table(output/'REPEAT_TOTALS.csv',[dict(arm=a,repeat=i,measurement_origin='new' if a=='CUMULATIVE' else 'historical_PR70',
        **{k:serving['totals'][a]['repeat_totals'][k][i] for k in TIMES}) for a in (*ARMS,*REFERENCES) for i in range(3)])
    table(output/'EVENT_SUMMARY.csv',events);table(output/'ALLOCATION_ACTIVITY.csv',activity)
    table(output/'PREDICTOR_EVENTS.csv',[event_row(s) for s in diagnostics['stages']])
    table(output/'DIAGNOSTIC_RESPONSES.csv',[compact(r) for s in diagnostics['stages'] for r in s['mechanism']['per_response']])
    table(output/'FORECAST_RESPONSES.csv',[compact(r) for s in diagnostics['stages'] for r in s['prediction']['response_losses']])
    table(output/'FORECAST_FOLLOWERS.csv',[compact(r) for s in diagnostics['stages'] for r in s['prediction']['predictions']])
    write_json(output/'RUN.json',dict(execution_commit=plan['execution_commit'],status='completed',root=str(root),
        scientific_reference='b15b4a3cecd1c5bde7e1d2c9cfc2461709b327e2',endpoints=endpoints,
        inherited_source=plan['historical_root'],historical_serving=historical['source'],commands=actual_commands(root,plan),
        serving_configuration=plan['serving'],configs=plan.get('configs'),original_training_horizon=7424,
        predictor_retention='cumulative D_init + D4 + candidate D5/D6/D7; P5 inherited and not refitted',
        raw_schema='PR70 readout rho_ONLINE/ONLINE slots denote the candidate deployed predictor; public forecast tables say CUMULATIVE'))
    write_json(output/'STATISTICAL_SCOPE.json',statistical_scope(diagnostics))
    (output/'REPORT.md').write_text('\n'.join(report_lines(plan,serving,diagnostics,cost_totals,campaign,accounting))+'\n')
    return dict(status='completed',report=str(output/'REPORT.md'),assessment=assessment)


def event_row(stage):
    p,m=stage['prediction'],stage['mechanism']
    row=dict(event=stage['event'],predictor_version=stage['predictor_version'],
        eligible_responses=p['eligible_responses'],eligible_blocks=p['eligible_blocks'],eligible_followers=p['eligible_rows'],
        label_prevalence=p.get('label_prevalence'),mean_P0=p.get('mean_probabilities',{}).get('P0'),
        mean_CUMULATIVE=p.get('mean_probabilities',{}).get('CUMULATIVE'),
        refresh_status=stage['refresh']['status'],next_version=stage['refresh']['version'],
        history_after=' + '.join(stage['history_after']),**m['totals'])
    for metric in ('log_loss','brier'):
        value=p.get('CUMULATIVE_over_P0',{}).get(metric,{})
        row[metric+'_improvement']=value.get('value');row[metric+'_ci95']=json.dumps(value.get('ci95'))
    row.update({role+'_'+key:value for role,data in m['prefix_by_origin_role'].items() for key,value in data.items()})
    return row


def statistical_scope(diagnostics):
    return dict(status='ANALYZED',fallacy_types_checked=11,checks={
        'Simpson':'All E5-E7 directions and response-weighted pooled comparison reported',
        'ecological':'Inference limited to the matched request panel and candidate response cohorts',
        'selection_Berkson':'Reused development panel and pre-event HIGH eligibility restrict generalization',
        'collider':'Selection uses inputs/anchors and pre-event roles, never future outcomes',
        'base_rate':'Weighted prevalence and mean forecast probabilities retained',
        'regression_to_mean':'No causal repair benefit inferred from difficult-block pre/post changes',
        'survivorship':'All scheduled valid measurements and zero-anchor responses retained',
        'look_elsewhere':'Fixed three events and all planned outcomes reported; no significance search',
        'forking_paths':'One candidate, fixed cumulative retention and inherited estimator; no tuning',
        'causation':'Historical timing drift and own-feedback trajectories prohibit paired causal attribution',
        'reverse_causality':'Pre-event forecasts scored on completed same-block outcomes before next fit'},
        forecast_scope=diagnostics['scope'],timing_limitation=TIMING_LIMITATION,
        intervals='Descriptive conditional intervals, not independent training replications or joint multiplicity claims')


def report_lines(plan,serving,diagnostics,costs,campaign,accounting):
    lines=['# ADAPT cumulative-history pilot','','## Material Passport','',
        'Mode: experiment-agent run/validate. Status: ANALYZED. Source: retained native receipts and fixed CPU reductions. '
        'Stage 1/project None unchanged.','',
        f"Execution `{plan['execution_commit']}`. Only CUMULATIVE was newly trained and measured. "
        'ONLINE/W3 and FROZEN/P0 below are retained PR70 references; both historical drafters trained, '
        'and FROZEN refers to the predictor. The primary retention comparison is CUMULATIVE versus historical ONLINE/W3.','',
        '| Endpoint | Measurement | Calls | Native accepted/call | Request s | Native s | Cache s | Other/residual s |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for arm in (*ARMS,*REFERENCES):
        t=serving['totals'][arm]
        accepted='unavailable' if t['native_accepted_per_call'] is None else f"{t['native_accepted_per_call']:.6f}"
        lines.append(f"| {arm} | {'New' if arm=='CUMULATIVE' else 'Historical PR70'} | {t['verification_calls']:.0f} | "
            f"{accepted} | {t['request_latency_s']:.6f} | {t['native_generate_s']:.6f} | {t['cache_maintenance_s']:.6f} | {t['residual_s']:.6f} |")
    lines+=['','| New CUMULATIVE versus | Request degradation [95% CI], % | Observed ≤+0.1% | Call reduction [95% CI], % | Call wins/regressions/ties |',
        '|---|---|---|---|---|']
    for arm in REFERENCES:
        c=serving['contrasts']['CUMULATIVE_vs_'+arm]
        lines.append(f"| Historical {arm} | {estimate(c['request_latency_s_degradation_pct'])} | "
            f"{c['observed_within_plus_0_1_pct']} | {estimate(c['verification_call_reduction_pct'])} | "
            f"{c['wins']}/{c['regressions']}/{c['ties']} |")
    lines+=['',TIMING_LIMITATION,'',
        'Negative request degradation means faster. Three repeats are averaged within each matched request before '
        'taking the ratio of summed times; call totals use one deterministic trajectory per request. '
        'Intervals use10,000 common paired whole-request PCG64 draws, seed20261130. Public ordinals are joined '
        'through the retained input identities, not table row order. All384 new scored generations and12 warmups '
        'across six activations passed the same canonical-token, termination and repeat-count checks. '
        'No comparator or new canonical generation was run.','',
        'The exact PR70 shared E4 complete state supplied512 updates/1024 presentations and warm Adam/RNG/history. '
        'P5 was imported from the completed E4 publication, not refitted; the E4 drafter snapshot itself stored P0. '
        'Only candidate E5–E7 ran:384 new updates/768 presentations/384 own-feedback responses, ending at896 '
        'cumulative updates/1792 presentations/event7. The original7424-update horizon and all drafter/serving settings stayed fixed.','',
        'D_init denotes internal D0: one historical calibration transition, not events0–3 pooled. '
        'P5 uses D_init+D4; P6 adds candidate D5; P7 retains four buckets D_init+D4+D5+D6; '
        'saved-only P8 adds candidate D7 for five buckets. Every new bucket is from this candidate. '
        'The historical scaler, feature transforms, response/block/follower weights and estimator are unchanged.','',
        '| Event | Deployed | Eligible responses / blocks / followers | P0−CUMULATIVE log-loss [95% CI] | P0−CUMULATIVE Brier [95% CI] | Coefficient L1 |',
        '|---|---|---|---|---|---:|']
    for stage in diagnostics['stages']:
        p=stage['prediction'];gain=p.get('CUMULATIVE_over_P0')
        lines.append(f"| E{stage['event']} | {stage['predictor_version']} | {p['eligible_responses']} / {p['eligible_blocks']} / {p['eligible_rows']} | "
            f"{estimate(gain['log_loss']) if gain else 'unavailable'} | {estimate(gain['brier']) if gain else 'unavailable'} | "
            f"{stage['mechanism']['totals']['coefficients_l1']:.9g} |")
    p=diagnostics['pooled_prediction'];gain=p.get('CUMULATIVE_over_P0')
    lines+=['',('Pooled E5–E7 log-loss improvement '+estimate(gain['log_loss'])+'; Brier improvement '+estimate(gain['brier'])+'.'
               if gain else 'No eligible pooled forecast observations; predictive value is unavailable.'),
        'Both forecasts use identical new candidate pre-event rows and same candidate outcomes after128 updates. '
        'The2,000 whole-response bootstrap draws use PCG64 seed20261130, stratified by event when pooled, '
        'with repeated sample multiplicity preserved. Forecast differences across historical and candidate trajectories '
        'are not paired model comparisons. Prevalence, mean probabilities, skipped fits, prefix gains/losses and '
        'diagnostic-anchor allocation movement remain in the event tables. The retained raw legacy ONLINE forecast '
        'slot means this candidate’s deployed model; public forecast tables label it CUMULATIVE.','',
        f"New refreshes: {diagnostics['refreshes']['successful']} successful / {diagnostics['refreshes']['skipped']} skipped; "
        f"{diagnostics['refreshes']['newly_fitted_deployed']} newly fitted versions deployed. P5’s earlier fit is inherited, "
        'and P8 is saved only. Forecast quality and allocation movement alone do not establish causal repair value.','',
        '| New work component | Seconds |','|---|---:|']
    for label,key in [('Training','training_s'),('Own-feedback collection','collection_s'),('Teacher preparation','teacher_preparation_s'),
                      ('Matched readouts (including replay)','readout_s'),('Predictor fitting (P6–P8 attempts)','fit_s'),
                      ('Serving phase','serving_phase_wall_s')]:
        lines.append(f"| {label} | {costs[key]:.6f} |")
    lines+=['',f"New campaign: {campaign['elapsed_s']/3600:.4f} elapsed hours / {campaign['occupied_card_s']/3600:.4f} occupied-card hours. "
        f"New matched response reads {accounting['new_readout_responses']}/384; actual forwards {accounting['new_readout_forwards']}. "
        f"Startup recorded {costs['startup_forward']} forwards/{costs['startup_backward']} backwards/{costs['startup_adam']} Adam. "
        'Inherited E4/P5 and historical serving costs are excluded from new work. Training, worker, checkpoint and '
        'persistence timers may nest; the report does not add them into a fabricated total or claim training-inclusive speedup.','',
        'ASSESSMENT.json records the observed practical comparisons and mechanism evidence without adding an automatic '
        'adoption gate; the final recommendation follows review of these fixed results. Source revision, actual commands, '
        'final E7 recovery/export, P5–P8 snapshots and cumulative membership are retained in RUN.json, COMMANDS.json, '
        'ENDPOINTS.json and the predictor artifacts. Compact private feedback/readouts remain in the run directory; '
        'retired teacher tensors are not archived. This completes the fixed candidate pilot; no controls, tuning, '
        'Graduate port or58-event extension follows automatically.']
    return lines


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',required=True);parser.add_argument('--output')
    args=parser.parse_args()
    print(write_report(read(args.plan),args.output))
