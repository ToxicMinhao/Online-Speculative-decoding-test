"""Candidate-only common-score training and fresh paired retained-baseline serving."""
import argparse
import csv
from collections import Counter, defaultdict
import hashlib
import json
import math
import shutil
from pathlib import Path

import numpy as np

from experiments.opencode_native_comparison.analysis import _interval
from experiments.repair_conditional_kl_pilot.analysis import _reduce_requests
from experiments.repair_conditional_kl_pilot.evaluation import COUNT_FIELDS
from experiments.adapt_online_refresh_pilot.report import table, compact, actual_commands, estimate
from experiments.adapt_low_continuation_cpu.analysis import predictive_metrics, _response_losses
from experiments.tail_adapt_confirmation.runtime import read, write_json, work_summary

ARMS = ('CURRENT', 'COMMON_SCORE')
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
    contrast = dict(candidate='COMMON_SCORE', baseline='CURRENT')
    for key in (*TIMES, 'verification_calls'):
        candidate, baseline = arrays['COMMON_SCORE'][key], arrays['CURRENT'][key]
        sign = -1 if key == 'verification_calls' else 1
        name = 'verification_call_reduction_pct' if sign == -1 else key + '_degradation_pct'
        with np.errstate(divide='ignore', invalid='ignore'):
            point = sign*100*(candidate.sum()/baseline.sum()-1)
            samples = sign*100*(candidate[draws].sum(1)/baseline[draws].sum(1)-1)
        contrast[name] = _interval(point, samples)
    delta = arrays['CURRENT']['verification_calls']-arrays['COMMON_SCORE']['verification_calls']
    contrast.update(wins=int((delta > 0).sum()), regressions=int((delta < 0).sum()),
        ties=int((delta == 0).sum()), gross_calls_saved=int(np.maximum(delta, 0).sum()),
        gross_calls_added=int(np.maximum(-delta, 0).sum()), net_calls_saved=int(delta.sum()))
    contrast['time_request_outcomes'] = {key: dict(
        wins=int((arrays['COMMON_SCORE'][key] < arrays['CURRENT'][key]).sum()),
        regressions=int((arrays['COMMON_SCORE'][key] > arrays['CURRENT'][key]).sum()),
        ties=int((arrays['COMMON_SCORE'][key] == arrays['CURRENT'][key]).sum())) for key in TIMES}
    # Native accepted/call is a ratio of sums, with the same paired draws.
    native = {}
    for arm in ARMS:
        with np.errstate(divide='ignore', invalid='ignore'):
            native[arm] = arrays[arm]['native_accepted_draft_tokens'][draws].sum(1) / arrays[arm]['verification_calls'][draws].sum(1)
    point = (totals['COMMON_SCORE']['native_accepted_per_call']-totals['CURRENT']['native_accepted_per_call']
             if all(totals[a]['native_accepted_per_call'] is not None for a in ARMS) else float('nan'))
    contrast['native_accepted_per_call_difference'] = _interval(point, native['COMMON_SCORE']-native['CURRENT'])
    return dict(status='complete', requests=len(paired), paired=paired, totals=totals,
        contrasts={'COMMON_SCORE_vs_CURRENT': contrast}, generation_accounting=accounting,
        bootstrap=dict(seed=SEED, generator='PCG64', draws=10000, unit='paired whole request',
            input_order=[r['request_id'] for r in paired], shared_across_metrics=True,
            draw_sha256=hashlib.sha256(draws.astype('<i8', copy=False).tobytes()).hexdigest(),
            percentiles='linear 2.5/97.5; average all three repeats within each request'),
        timing_scope='Reused development panel; residual=request-native-cache, no clipping; counts use one trajectory')



def quantiles(values):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return dict(count=0, mean=None, quantiles=None)
    return dict(count=len(values), mean=float(values.mean()),
                quantiles=dict(zip(('min','p25','p50','p75','p95','max'),
                                   map(float,np.quantile(values,[0,.25,.5,.75,.95,1])))))


def allocation_summary(observations):
    """Exact pooled distributions of saved FP32 coefficients, not averaged quantiles."""
    views = ('beta','native','joint_gated','joint_soft')
    budget = sum(r['continuation_repair']['continuation_repair_budget'] for r in observations)
    movements = {name:dict(moved_mass=0.,high_mass_change=0.,low_mass_change=0.) for name in views}
    pooled = defaultdict(list)
    pools = Counter()
    for row in observations:
        saved = row['common_allocation']
        arrays = {key:np.asarray(saved[key],dtype=bool if key=='high' else float)
                  for key in ('beta','score','high','common',*views[1:])}
        beta, high, score, common = (arrays[k] for k in ('beta','high','score','common'))
        if (any(value.shape!=beta.shape for value in arrays.values())
                or any(not np.isfinite(value).all() for value in arrays.values())
                or np.any(beta<=0)):
            raise ValueError('Invalid saved original-forward common allocation')
        tolerance=2e-7+5e-6*np.abs(beta)
        if (not np.isclose(common.sum(),beta.sum(),rtol=2e-6,atol=2e-7)
                or np.any(common<.75*beta-tolerance) or np.any(common>1.5*beta+tolerance)
                or np.any((score<0)|(score>1))):
            raise ValueError('Saved common coefficients violate the qualified budget or bounds')
        order=np.argsort(score,kind='stable')
        if np.any(np.diff((common/beta)[order]) < -(2e-7+5e-6*1.5)):
            raise ValueError('Saved common coefficient ratios are not score-monotone')
        pools['empty'] += not len(beta)
        pools['singleton'] += len(beta)==1
        pools['equal_score'] += bool(len(beta)) and bool(np.all(score==score[0]))
        pools['all_high'] += bool(len(beta)) and bool(high.all())
        pools['all_low'] += bool(len(beta)) and not bool(high.any())
        pools['mixed'] += bool(high.any()) and bool((~high).any())
        ratios = common/beta
        if high.any() and (~high).any():
            pools['low_over_high_ratio_crossover'] += bool(ratios[~high].max()>ratios[high].min())
        for name in views:
            delta=common-arrays[name]
            movements[name]['moved_mass'] += float(np.abs(delta).sum()*.5)
            movements[name]['high_mass_change'] += float(delta[high].sum())
            movements[name]['low_mass_change'] += float(delta[~high].sum())
        for role,selected in (('ALL',np.ones(len(beta),dtype=bool)),('HIGH',high),('LOW',~high)):
            pooled[role+'_ratio'].extend(ratios[selected].tolist())
            pooled[role+'_score'].extend(score[selected].tolist())
            pooled[role+'_beta'].extend(beta[selected].tolist())
            pooled[role+'_coefficient'].extend(common[selected].tolist())
    for item in movements.values():
        for key in ('moved_mass','high_mass_change','low_mass_change'):
            item[key.replace('mass','share')] = item[key]/budget if budget else None
    roles={}
    for role in ('ALL','HIGH','LOW'):
        score=np.asarray(pooled[role+'_score']);beta=np.asarray(pooled[role+'_beta'])
        mean=float(np.average(score,weights=beta)) if len(beta) else None
        roles[role]=dict(coefficient_ratio=quantiles(pooled[role+'_ratio']),
            coefficient=quantiles(pooled[role+'_coefficient']),score=quantiles(score),
            zero_score_fraction=float(np.mean(score==0)) if len(score) else None,
            beta_weighted_score_mean=mean,
            beta_weighted_score_std=float(np.sqrt(np.average((score-mean)**2,weights=beta))) if len(beta) else None,
            beta_mass=float(beta.sum()),coefficient_mass=float(np.sum(pooled[role+'_coefficient'])))
    return dict(presentations=len(observations),repair_budget=budget,pools=dict(pools),roles=roles,
                movements=movements,scope='Entire native response repair pools; half-L1 moved mass and signed role changes divided by total repair budget. Role masses are descriptive, not invariants.')


def training_tables(plan):
    root=Path(plan['root']);base=root/'arms/COMMON_SCORE'
    status=read(base/'STATUS.json')
    if (status['status'],status['events_completed'],status['global_step'],status['presentations']) != ('completed',6,768,1536):
        raise ValueError('Candidate must finish exactly E6/768/1536')
    measured={r['event']:r for r in status['event_costs']}
    if set(measured)!={5,6} or len(status['event_costs'])!=2:
        raise ValueError('Candidate costs must cover E5 and E6 only')
    events,activity,observations=[],[],[]
    for event in EVENTS:
        receipt=read(base/'trainer/events'/f'event_{event:03d}'/'RESULT.json')
        if (receipt['status'],receipt['optimizer_steps'],receipt['response_presentations'],receipt['start_step'],receipt['end_step']) != ('completed',128,256,(event-1)*128,event*128):
            raise ValueError('Candidate event differs from the inherited two-pass budget')
        ids={r['record_id']:i for i,r in enumerate(receipt['features'])}
        records=receipt['records']
        if len(ids)!=128 or Counter((r['record_id'],r['pass']) for r in records)!=Counter({(key,p):1 for key in ids for p in (0,1)}):
            raise ValueError('Each candidate feedback response must occur once per pass')
        local=[]
        for ordinal,row in enumerate(records):
            observation=row['response_observation']
            if observation['record_id']!=row['record_id']:
                raise ValueError('Training observation lost its response identity')
            numeric=observation['continuation_repair']
            if any(not math.isfinite(v) for v in numeric.values()):
                raise ValueError('Nonfinite allocation observation')
            local.append(observation)
            activity.append(dict(arm='COMMON_SCORE',event=event,presentation_ordinal=ordinal,
                response_ordinal=(event-1)*128+ids[row['record_id']],pass_index=row['pass'],
                optimizer_step_after=row['optimizer_step_after'],loss=observation['loss'],**numeric))
        observations.extend(local)
        item=measured[event]
        summary=allocation_summary(local)
        events.append(dict(arm='COMMON_SCORE',event=event,predictor_version=item['predictor_version'],
            repair_budget=summary['repair_budget'],presentations=256,
            **{k:v for k,v in item['training'].items() if isinstance(v,(int,float))},
            collection_s=item['collection_s'],teacher_preparation_s=item['teacher_preparation_s'],
            feature_persistence_s=item['feature_persistence_s'],readout_before_s=item['readout_before'],
            readout_after_s=item['readout_after'],fit_s=item['refresh']['fit_wall_s']))
    return activity,events,observations,status


def diagnostic_tables(plan):
    root=Path(plan['root']);prefixes,publications,forecasts,readouts,predictors=[],[],[],[],[]
    for event in EVENTS:
        base=root/'arms/COMMON_SCORE/events'/f'event_{event:03d}'
        bucket=read(base/'TRANSITION.json');publication=read(base/'PREDICTOR_PUBLICATION.json')
        if bucket['status']!='completed' or bucket['predictor_version']!=publication['deployed_version']:
            raise ValueError('Candidate transition differs from its pre-event predictor')
        publications.append(dict(arm='COMMON_SCORE',**publication))
        forecasts.extend(bucket['rows'])
        for role in ('HIGH','LOW','NO_ERROR'):
            blocks=[b for b in bucket['paired_blocks'] if ('HIGH' if b['high'] else 'LOW' if b['has_error'] else 'NO_ERROR')==role]
            prefixes.append(dict(arm='COMMON_SCORE',event=event,role=role,blocks=len(blocks),
                original_prefix_occurrences=sum(b['L'] for b in blocks),repair_opportunities=sum(b['has_error'] for b in blocks),
                lost_prefix_blocks=sum(b['lost_prefix']>0 for b in blocks),
                **{key:sum(b[key] or 0 for b in blocks) for key in PREFIX_METRICS}))
        for phase,receipt in bucket['costs'].items():
            readouts.append(dict(event=event,phase=phase,wall_s=receipt['wall_s'],work=receipt['work'],
                                 parent_scoring_s=receipt.get('parent_scoring_s',0.)))
        history=publication['history'];refresh=publication['refresh']
        expected=['D0','D4']+[f'D{e}' for e in range(5,event+1)]
        if [b['transition'] for b in history['buckets']]!=expected:
            raise ValueError('Common-score history must contain own completed labels cumulatively')
        predictors.append(dict(event=event,used_version=publication['deployed_version'],next_version=publication['next_version'],
            fit_status=refresh['status'],fit_wall_s=refresh['fit_wall_s'],history=' + '.join(expected),
            fitting_rows=sum(b['cohort']['rows'] for b in history['buckets']),
            fitting_blocks=sum(b['cohort']['blocks'] for b in history['buckets']),
            fitting_responses=sum(b['cohort']['responses'] for b in history['buckets']),saved_only=event==6))
    metrics,reliability=predictive_metrics(forecasts)
    for row in metrics:
        row['scope']='Same COMMON_SCORE outcomes; retained CURRENT shadow for HIGH, past-LOW constant for LOW'
    return dict(prefixes=prefixes,publications=publications,forecasts=forecasts,predictive_metrics=metrics,
                reliability=reliability,readouts=readouts,predictors=predictors,
                response_losses=[dict(r,role=role) for role in ('LOW','HIGH') for r in _response_losses(forecasts,role)])


def first_update_probe(plan):
    """Use scheduled candidate step 513; historical comparison is optional."""
    import torch
    from experiments.ok_continuation.resume import differences
    root=Path(plan['root']);reference=Path(plan['reference_root'])
    candidate_path=root/'arms/COMMON_SCORE/trainer/FIRST_UPDATE_PROBE.pt'
    baseline_path=reference/'arms/CURRENT/trainer/FIRST_UPDATE_PROBE.pt'
    candidate=torch.load(candidate_path,map_location='cpu',weights_only=False)
    errors=[]
    if (candidate['parameter'],candidate['observation'])!=('layers.0.self_attn.k_proj.weight','response_mean_pre_clip'):
        errors.append('candidate observation point or named matrix differs')
    if any(not torch.isfinite(candidate[k]).all() for k in ('gradient','before','after')):
        errors.append('nonfinite candidate probe')
    candidate_norm=float(candidate['gradient'].float().norm())
    result=dict(status='failed' if errors else 'unavailable',errors=errors,cumulative_step=513,extra_optimizer_steps=0,
        parameter=candidate['parameter'],observation=candidate['observation'],candidate_path=str(candidate_path),
        reference_path=str(baseline_path),candidate_gradient_norm=candidate_norm if math.isfinite(candidate_norm) else str(candidate_norm),
        candidate_changed_from_parent=int((candidate['after']!=candidate['before']).sum()),
        limitation='One prespecified matrix; unchanged entries do not establish whole-model equality')
    if baseline_path.exists() and not errors:
        baseline=torch.load(baseline_path,map_location='cpu',weights_only=False)
        reasons=[]
        for field in ('parameter','observation'):
            if baseline[field]!=candidate[field]:reasons.append(field)
        inputs=lambda r:[{k:v for k,v in item.items() if k!='record_id'} for item in r['inputs']]
        anchors=lambda r:[item['sampled_anchors'] for item in r['responses']]
        if len(inputs(candidate))!=2 or inputs(candidate)!=inputs(baseline):reasons.append('input identities')
        if len(anchors(candidate))!=2 or anchors(candidate)!=anchors(baseline):reasons.append('anchors')
        reasons.extend(differences(candidate['rng'],baseline['rng'],'rng'))
        if not torch.equal(candidate['before'],baseline['before']):reasons.append('parent matrix')
        if any(not torch.isfinite(baseline[k]).all() for k in ('gradient','before','after')):reasons.append('historical nonfinite probe')
        result['unavailable_reasons']=reasons
        if not reasons:
            delta=candidate['gradient'].float()-baseline['gradient'].float();norm=float(baseline['gradient'].float().norm())
            result.update(status='passed',input_and_anchor_match=True,rng_equal=True,parent_matrix_equal=True,
                gradient_norm={'CURRENT':norm,'COMMON_SCORE':result['candidate_gradient_norm']},
                gradient_difference_norm=float(delta.norm()),gradient_relative_l2=float(delta.norm())/norm if norm else None,
                gradient_max_absolute_difference=float(delta.abs().max()),gradient_changed_elements=int((candidate['gradient']!=baseline['gradient']).sum()),
                bf16_endpoint_changed_elements=int((candidate['after']!=baseline['after']).sum()),matrices_elements=delta.numel())
    elif not baseline_path.exists():
        result['unavailable_reasons']=['retained CURRENT tensor unavailable; no replacement update']
    write_json(root/'FIRST_UPDATE_PROBE.json',result)
    if errors:raise ValueError('Invalid candidate probe: '+repr(errors))
    return result


def outcome(serving):
    contrast=serving['contrasts']['COMMON_SCORE_vs_CURRENT']
    latency=contrast['request_latency_s_degradation_pct']
    value=latency['value'];within=value is not None and value<=.1
    return dict(recommendation='Inconclusive' if value is None else 'Keep provisionally' if within else 'Retain CURRENT',
        observed_within_plus_0_1_pct=within,observed_request_degradation_pct=value,threshold_pct=.1,
        degradation_bound_supported=bool(latency['ci95'] and latency['ci95'][1]<=.1),
        speed_improvement_supported=bool(latency['ci95'] and latency['ci95'][1]<0),
        acceptance_point_favors_candidate=bool(contrast['verification_call_reduction_pct']['value'] is not None and contrast['verification_call_reduction_pct']['value']>0),
        limitation='Point tolerance and interval bound are separate; no equivalence or training-seed claim')



def historical_counts(plan, serving, ordinals):
    """Descriptive deterministic count context; no historical timing mixture."""
    path=Path(plan['reference_root'])/'report/PER_REQUEST.csv'
    if not path.is_file():
        return dict(status='unavailable',path=str(path),reason='Historical per-request table absent',historical_latency_used=False)
    with path.open(newline='') as stream:
        rows=list(csv.DictReader(stream))
    by_ordinal={int(row['request_ordinal']):row for row in rows}
    if set(by_ordinal)!=set(range(128)) or len(rows)!=128:
        raise ValueError('Historical count context does not cover the fixed 128-request panel')
    differences=[]
    candidate_vs_joint=[]
    for paired in serving['paired']:
        ordinal=ordinals[paired['request_id']]
        old=by_ordinal[ordinal]
        fresh=paired['CURRENT']['verification_calls']
        previous=int(float(old['CURRENT_verification_calls']))
        if fresh!=previous:
            differences.append(dict(request_ordinal=ordinal,historical_current=previous,fresh_current=fresh))
        if 'JOINT_SOFT_verification_calls' in old:
            candidate_vs_joint.append(dict(request_ordinal=ordinal,historical_joint=int(float(old['JOINT_SOFT_verification_calls'])),
                                           candidate=paired['COMMON_SCORE']['verification_calls']))
    return dict(status='matched' if not differences else 'differences_preserved',path=str(path),
                current_count_differences=differences,historical_joint_comparison=candidate_vs_joint,
                historical_latency_used=False,scope='Deterministic count context only; primary latency uses fresh CURRENT/COMMON_SCORE')

def write_report(plan, output=None):
    root=Path(plan['root']);reference=Path(plan['reference_root']);output=Path(output or root/'report')
    output.mkdir(parents=True,exist_ok=True)
    required=[root/'evaluation/STATUS.json',root/'arms/COMMON_SCORE/STATUS.json']
    missing=[str(p) for p in required if not p.is_file() or read(p).get('status')!='completed']
    if missing:
        write_json(output/'INCOMPLETE.json',dict(status='incomplete',missing=missing,efficacy=None))
        (output/'REPORT.md').write_text('# Common-score ADAPT pilot\n\n**Inconclusive: execution is incomplete.**\n')
        return dict(status='incomplete',report=str(output/'REPORT.md'))
    activity,events,observations,status=training_tables(plan)
    diagnostics=diagnostic_tables(plan)
    evaluated=read(root/'evaluation/STATUS.json')
    if (evaluated['completed_valid'],evaluated['invalid'],evaluated['unknown'],evaluated['unattempted'])!=(792,0,0,0):
        raise ValueError('Require all fixed serving executions to be valid before interpreting benefit')
    rows=[json.loads(line) for line in (root/'evaluation/MEASUREMENTS.jsonl').read_text().splitlines()]
    serving=summarize_serving(rows);assessment=outcome(serving)
    physical={name:work_summary(path) for name,path in (
        ('COMMON_SCORE',root/'arms/COMMON_SCORE/WORK.jsonl'),('serving',root/'SERVING_WORK.jsonl'))}
    expected=dict(adam=256,presentation=512,response_forward=512,response_backward=512,feedback_generation=256,teacher_preparation=256)
    if physical['COMMON_SCORE']['unresolved'] or any(physical['COMMON_SCORE']['completed'].get('production.'+k,0)!=v for k,v in expected.items()):
        raise ValueError('Candidate physical work differs from the fixed two-event budget')
    if physical['COMMON_SCORE']['completed'].get('startup.adam',0):
        raise ValueError('Disposable startup must add no Adam step')
    expected_serving={'production.scored_generation':768,'production.warmup_generation':24,'production.activation':12}
    if physical['serving']['unresolved'] or physical['serving']['attempted']!=expected_serving or physical['serving']['completed']!=expected_serving:
        raise ValueError('Serving accounting differs from the fixed twelve activations')
    reads=sum(r['work'].get('response_reads_completed',0) for r in diagnostics['readouts'])
    forwards=sum(r['work'].get('draft_forwards_completed',0) for r in diagnostics['readouts'])
    if reads!=256 or forwards>256:
        raise ValueError('Candidate before/after readouts must cover both retained event cohorts')
    old_status=read(reference/'arms/CURRENT/STATUS.json')
    endpoints={}
    for arm,receipt in (('CURRENT',old_status),('COMMON_SCORE',status)):
        if (receipt['status'],receipt['events_completed'],receipt['global_step'],receipt['presentations'])!=('completed',6,768,1536):
            raise ValueError('Only complete event-six endpoints are compared')
        endpoint=plan['endpoints'][arm]
        if any(receipt[k]!=endpoint[k] for k in ('checkpoint','recovery')):
            raise ValueError('Endpoint differs from sealed reference mapping')
        endpoints[arm]=dict(endpoint,global_step=768,presentations=1536,
                           newly_trained=arm=='COMMON_SCORE',source_root=str(root if arm=='COMMON_SCORE' else reference),
                           final_state_check=receipt['final_state_check'])
    clock=read(root/'CLOCK.json')
    if not clock['processes'] or any(r.get('ended_epoch') is None for r in clock['processes']):
        raise ValueError('Close model phases before publishing final costs')
    campaign=dict(elapsed_s=max(r['ended_epoch'] for r in clock['processes'])-clock['first_model_load_epoch'],
        occupied_card_s=sum((r['ended_epoch']-r['started_epoch'])*len(r['physical_gpus']) for r in clock['processes']),
        processes=clock['processes'])
    cost_fields=('training_s','collection_s','teacher_preparation_s','feature_persistence_s','checkpoint_save_s',
                 'export_s','readout_before_s','readout_after_s','fit_s')
    totals={k:sum(r.get(k,0.) for r in events) for k in cost_fields}
    activations=[json.loads(line) for line in (root/'evaluation/ACTIVATIONS.jsonl').read_text().splitlines()]
    if len(activations)!=12:raise ValueError('All activation overhead receipts must remain visible')
    costs=dict(COMMON_SCORE=dict(worker_wall_s=status['worker_wall_s'],backend_loading_s=status['backend_loading_s'],
        trainer_loading_s=status['trainer_loading_s'],startup=compact(status.get('startup',{})),events=status['event_costs']),
        candidate_totals=totals,historical_CURRENT=dict(source_root=str(reference),events=old_status['event_costs'],
        scope='Historical own-feedback training costs; not fresh matched overhead'),campaign=campaign,
        readouts=diagnostics['readouts'],serving_phase_wall_s=evaluated['wall_s'],
        serving_overhead=dict(activations=activations,backend_loading_s=sum(r['loading_s'] for r in activations),
            checkpoint_activation_s=sum(r['publication']['activation_s'] for r in activations),
            native_checkpoint_activation_s=sum(r['publication']['native_activation_s'] for r in activations)),
        scope='Nested timers overlap. New campaign includes candidate only and fresh paired serving; no training-inclusive speedup.')
    accounting=dict(committed_new=dict(adam=256,presentations=512,feedback=256),new_training_arms=['COMMON_SCORE'],
        inherited_common_E4=[512,1024,4],final_candidate=[768,1536,6],baseline_new_adam=0,
        diagnostic_reads=reads,diagnostic_forwards=forwards,serving=serving['generation_accounting'],physical=physical)
    probe=first_update_probe(plan);allocation=allocation_summary(observations)
    replay=read(root/'cpu_replay/REPLAY.json')
    if replay['status']!='completed':raise ValueError('Fixed CPU replay must complete before pilot publication')
    # Copy numeric replay tables only; original response text and tensors stay private.
    replay_dir=output/'cpu_replay';replay_dir.mkdir(exist_ok=True)
    for path in (root/'cpu_replay').iterdir():
        if path.suffix in ('.csv','.json') and path.is_file():shutil.copyfile(path,replay_dir/path.name)
    for name,value in [('SERVING_SUMMARY',compact(serving)),('COSTS',costs),('ENDPOINTS',endpoints),
        ('FIRST_UPDATE_PROBE',probe),('WORK_ACCOUNTING',accounting),('ASSESSMENT',assessment),('ALLOCATION_SUMMARY',allocation)]:
        write_json(output/(name+'.json'),value)
    inputs=read(plan['evaluation_inputs']);ordinals={r['request_id']:i for i,r in enumerate(inputs['evaluation_requests'])}
    warmups={r['request_id']:i for i,r in enumerate(inputs['warmup_requests'])}
    write_json(output/'HISTORICAL_COUNT_CONTEXT.json',historical_counts(plan,serving,ordinals))
    table(output/'PER_REQUEST.csv',[dict(request_ordinal=ordinals[r['request_id']],
        **{a+'_'+k:r[a][k] for a in ARMS for k in (*TIMES,*COUNT_FIELDS,'finish_reason')}) for r in serving['paired']])
    for phase,name,lookup in [('scored','ALL_REPEATS',ordinals),('warmup','WARMUPS',warmups)]:
        table(output/(name+'.csv'),[dict(request_ordinal=lookup[r['request_id']],
            **{k:r[k] for k in ('activation','repeat','group','method',*TIMES[:-1],*COUNT_FIELDS,'finish_reason','valid_measurement')},
            residual_s=r['request_latency_s']-r['native_generate_s']-r['cache_maintenance_s']) for r in rows if r['phase']==phase])
    table(output/'REPEAT_TOTALS.csv',[dict(arm=a,repeat=i,**{k:serving['totals'][a]['repeat_totals'][k][i] for k in TIMES})
                                    for a in ARMS for i in range(3)])
    for name,data in [('EVENT_SUMMARY',events),('ALLOCATION_ACTIVITY',activity),('PREFIX_OUTCOMES',diagnostics['prefixes']),
        ('PREDICTIVE_METRICS',diagnostics['predictive_metrics']),('LOW_RELIABILITY',diagnostics['reliability']),
        ('FORECAST_FOLLOWERS',[compact(r) for r in diagnostics['forecasts']]),
        ('FORECAST_RESPONSES',[compact(r) for r in diagnostics['response_losses']]),('PREDICTOR_EVENTS',diagnostics['predictors'])]:
        table(output/(name+'.csv'),data)
    for publication in diagnostics['publications']:
        event,history=publication['event'],publication['history']
        write_json(output/f'COMMON_SCORE_HISTORY_AFTER_{event:03d}.json',dict(event=event,
            deployed_version=publication['deployed_version'],next_version=publication['next_version'],refresh=publication['refresh'],
            buckets=[dict(transition=b['transition'],cohort=b['cohort']) for b in history['buckets']]))
        for version,model in history['versions'].items():write_json(output/f'COMMON_SCORE_{version}.json',model)
    write_json(output/'RUN.json',dict(status='completed',execution_commit=plan['execution_commit'],root=str(root),
        reference_root=str(reference),shared_root=plan['shared_root'],scientific_reference='c1bfede1ad749388c3da082ad052bc156e585be3',
        endpoints=endpoints,commands=actual_commands(root,plan),serving_configuration=plan['serving'],configs=plan.get('configs'),
        original_training_horizon=7424,new_work=accounting,predictor_policy='Imported J5; own cumulative D5/J6; J7 saved only'))
    write_json(output/'STATISTICAL_SCOPE.json',dict(status='ANALYZED',fallacy_types_checked=11,
        checks={'Simpson':'Eventwise and pooled forecasts retained','ecological':'Only this development panel and fitted trajectory',
            'selection':'Predetermined panel and pre-event cohort','collider':'No outcome-based follower selection',
            'base_rate':'Role-specific prevalence and past-only LOW constant','regression_to_mean':'Descriptive role changes are not causal',
            'survivorship':'Invalid or incomplete work cannot produce a benefit claim','multiple_searching':'All intervals unadjusted',
            'forking_paths':'Fixed coefficients, history, panel and endpoint','causality':'Same-score replay separates allocation; serving changes predictor plus allocation',
            'reverse_causality':'Forecasts saved before labels and fit'},
        interval_scope='Conditional on fixed endpoints and candidate history; no refit or training-seed uncertainty'))
    (output/'REPORT.md').write_text('\n'.join(report_lines(plan,serving,assessment,diagnostics,totals,campaign,accounting,allocation,probe,replay))+'\n')
    return dict(status='completed',report=str(output/'REPORT.md'),assessment=assessment)


def report_lines(plan,serving,assessment,diagnostics,costs,campaign,accounting,allocation,probe,replay):
    contrast=serving['contrasts']['COMMON_SCORE_vs_CURRENT'];totals=serving['totals']
    lines=['# Common-score ADAPT pilot','','**'+assessment['recommendation']+'.**','',
        '## Material Passport','','Experiment-agent run/validate; execution COMPLETED and interpretation ANALYZED. '
        f"Execution `{plan['execution_commit']}`; starting publication `c1bfede`. Stage 1/project None; Graduate unchanged.",'',
        'Only COMMON_SCORE was trained. It restored the authentic shared E4 state at 512 updates / 1,024 presentations, '
        'ran E5/E6 with its own feedback and ended at 768 / 1,536. CURRENT is the retained PR73 E6 endpoint, freshly timed here. '
        'No baseline retraining, E7, tuning or extra serving arm occurred.','',
        '## Fresh paired serving','','| Metric | CURRENT | COMMON_SCORE |','|---|---:|---:|']
    for title,key in [('Verification calls','verification_calls'),('Request seconds','request_latency_s'),
        ('Native generation seconds','native_generate_s'),('Cache seconds','cache_maintenance_s'),('Residual seconds','residual_s'),
        ('Native accepted draft tokens/call','native_accepted_per_call'),('Stop-clipped accepted/call','stop_clipped_accepted_per_call'),
        ('Committed progress/call','committed_per_call')]:
        values=['unavailable' if totals[a][key] is None else f'{totals[a][key]:.6f}' for a in ARMS]
        lines.append(f'| {title} | {values[0]} | {values[1]} |')
    lines.extend(['','Request-latency degradation (%; positive is slower): **'+estimate(contrast['request_latency_s_degradation_pct'])+'**. '
        f"Observed +0.1% tolerance is {'met' if assessment['observed_within_plus_0_1_pct'] else 'not met'}; "
        f"its interval {'supports' if assessment['degradation_bound_supported'] else 'does not establish'} that bound.",'',
        'Verification-call reduction (%; positive favors COMMON_SCORE): **'+estimate(contrast['verification_call_reduction_pct'])+'**. '
        f"Request wins/regressions/ties {contrast['wins']}/{contrast['regressions']}/{contrast['ties']}; "
        f"gross calls saved/added {contrast['gross_calls_saved']}/{contrast['gross_calls_added']}, net {contrast['net_calls_saved']}.",'',
        'All 768 scored generations and 24 warmups passed retained canonical-token/termination and repeat-count checks. '
        'Calls use one deterministic trajectory per request; timings use three-repeat within-request means. '
        'The 10,000 paired whole-request PCG64 seed-20261201 draws are common across metrics. '
        'Historical JOINT_SOFT timing is not a fresh comparison. Native acceptance, stop-clipped acceptance, and committed progress remain separate.','',
        '## Allocation and learning','','COMMON_SCORE uses the unchanged joint continuation scores but replaces the HIGH override and HIGH-only refinement '
        'with one response-wide conserved allocator. HIGH labels do not enter its formula; HIGH coefficients may fall below beta. '
        'Equal-score mixed pools cancel the native binary bonus. Both FKL and PAIR receive the same final coefficient, with C and normalization unchanged.','',
        f"Production repair budget {allocation['repair_budget']:.6f}; {allocation['presentations']} original-forward presentations. "
        'The following movements compare allocations at the candidate’s same scores, not different trained endpoints.','',
        '| Reference | Half-L1 moved mass | Share of repair budget | Signed HIGH mass | Signed LOW mass |',
        '|---|---:|---:|---:|---:|'])
    for name,row in allocation['movements'].items():
        lines.append(f"| {name} | {row['moved_mass']:.6f} | {row['moved_share']} | {row['high_mass_change']:.6f} | {row['low_mass_change']:.6f} |")
    lines.extend(['','ALLOCATION_SUMMARY.json preserves exact pooled coefficient-ratio distributions, score spread/zero fractions, '
        'pool types, and crossovers. ALLOCATION_ACTIVITY.csv contains one original-forward summary per presentation. '
        'Role masses are descriptive, not separately conserved. CPU replay files under cpu_replay/ contain the five fixed views on at-most-64-anchor pools; '
        'they are not production-sized pools or additional trained arms.','',
        f"Native scheduled first-update probe: **{probe['status']}**. "
        'FIRST_UPDATE_PROBE.json records whether historical parent/input/anchor/RNG conditions match before comparing gradients and BF16 entries. '
        'Unavailable historical comparison adds no optimizer step; an unchanged matrix would not prove whole-model equality.','',
        '| Event | Role | Repair opportunities | Useful repairs | Lost prefix occurrences | Net prefix gain |',
        '|---|---|---:|---:|---:|---:|'])
    for row in diagnostics['prefixes']:
        lines.append(f"| {row['event']} | {row['role']} | {row['repair_opportunities']} | {row['useful_repair']} | {row['lost_prefix']} | {row['Y_full']:+} |")
    lines.extend(['','| Event | Role | Metric | Reference loss | Joint loss | Improvement [95% CI] |',
                  '|---|---|---|---:|---:|---|'])
    for row in diagnostics['predictive_metrics']:
        if row['status']=='complete':
            lines.append(f"| {row['transition']} | {row['role']} | {row['metric']} | {row['reference_loss']:.6f} | {row['joint_loss']:.6f} | "
                         f"{row['improvement']:+.6f} [{row['ci95_low']:+.6f}, {row['ci95_high']:+.6f}] |")
    lines.extend(['','HIGH compares retained CURRENT P5/P6 shadows with the candidate’s J5/J6 on **the same COMMON_SCORE features and labels**. '
        'LOW compares J with the past-LOW constant. Forecasts precede labels; labels precede fitting. Hierarchical weighting gives equal eligible responses, '
        'then blocks, then followers; 2,000 whole-response draws are event-stratified when pooled. Intervals condition on this trajectory and are unadjusted. '
        'J5 imports only D_init+D4, J6 adds own D5, and J7 is saved after D6 without deployment.','',
        'Relative to CURRENT this endpoint comparison changes both predictor cohort and allocation. Same-score replay isolates allocator arithmetic. '
        'Relative to PR73 JOINT_SOFT, only allocation changes initially; later feedback, draft weights and fitted predictors may diverge. '
        'Useful forecast or local prefix changes alone do not prove serving benefit.','',
        '## Cost and scope','',
        f"New work: {accounting['committed_new']['adam']} Adam steps, {accounting['committed_new']['presentations']} presentations, "
        f"{accounting['committed_new']['feedback']} own feedback/teacher responses, "
        f"{accounting['diagnostic_reads']}/{accounting['diagnostic_forwards']} diagnostic reads/forwards. "
        f"Campaign {campaign['elapsed_s']/60:.2f} minutes and {campaign['occupied_card_s']/3600:.4f} occupied GPU-card hours.",'',
        '| New candidate cost | Seconds |','|---|---:|'])
    lines.extend(f'| {key} | {value:.6f} |' for key,value in costs.items())
    lines.extend(['','COSTS.json includes initialization, peak memory, persistence, predictor fits, loading, and all 12 activation receipts. '
        'Retained CURRENT training costs are explicitly historical, not freshly matched overhead. Nested timers are not additive. '
        'Serving results do not establish training-inclusive speedup. This is one two-event trajectory on a reused development panel; '
        'it is not full-run, seed-robustness or cross-domain validation. No tuning, extra variant, new event or Graduate port follows.'])
    return lines


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',required=True)
    parser.add_argument('--output')
    arguments=parser.parse_args()
    write_report(read(arguments.plan),arguments.output)
