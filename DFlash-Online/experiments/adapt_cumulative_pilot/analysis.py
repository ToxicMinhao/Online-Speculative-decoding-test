"""Single-arm reduction and request-matched historical comparisons, without refits."""
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

from experiments.adapt_online_refresh_pilot.analysis import (
    prediction_summary as _prediction_summary, mechanism_summary as _mechanism_summary,
    TIMES, COUNT_FIELDS, SEED,
)
from experiments.repair_conditional_kl_pilot.analysis import _reduce_requests
from experiments.opencode_native_comparison.analysis import _interval

ARMS = ('CUMULATIVE',)
REFERENCES = ('ONLINE', 'FROZEN')
HISTORICAL_EXECUTION = '20e0e2451242451f667d819ad47d0a52163476a8'
TIMING_LIMITATION = ('Timing comparisons reuse historical PR70 sessions. Paired-request intervals describe the matched '
    'recorded requests but exclude between-session timing drift, so this single-arm run does not establish the +0.1% latency bound.')


def read(path):
    return json.loads(Path(path).read_text())


def serving_accounting(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['activation']].append(row)
    if len(rows) != 396 or set(grouped) != set(range(6)):
        raise ValueError('Require 384 scored and 12 warmup completions in six single-arm activations')
    groups, warmup_ids = {}, None
    for activation, records in grouped.items():
        repeat, group = divmod(activation, 2)
        if any((r['repeat'],r['group'],r['method']) != (repeat,group,'CUMULATIVE') for r in records):
            raise ValueError('Single-arm schedule changed')
        scored = [r['request_id'] for r in records if r['phase']=='scored']
        warmups = [r['request_id'] for r in records if r['phase']=='warmup']
        if len(scored)!=64 or len(set(scored))!=64 or len(warmups)!=2 or len(set(warmups))!=2:
            raise ValueError('Scheduled request or warmup missing/duplicated')
        if (group in groups and groups[group]!=scored) or (warmup_ids is not None and warmup_ids!=warmups):
            raise ValueError('Inherited group or warmup order changed')
        groups[group],warmup_ids = scored,warmups
    if set(groups[0]) & set(groups[1]) or (set(groups[0])|set(groups[1])) & set(warmup_ids):
        raise ValueError('Groups and warmups must be disjoint')
    return dict(scored=384,warmups=12,activations=6,completed=396,valid=396)


def reduced(rows, methods, *, expected_requests=128):
    result = _reduce_requests(rows,expected_requests=expected_requests,methods=methods)
    for request in result:
        for arm in methods:
            t = request[arm]['repeat_times']
            t['residual_s'] = [t['request_latency_s'][i]-t['native_generate_s'][i]-t['cache_maintenance_s'][i]
                               for i in range(3)]
            request[arm]['residual_s'] = float(np.mean(t['residual_s']))
    return result


def totals(paired, methods):
    result = {}
    for arm in methods:
        values = {key:float(sum(row[arm][key] for row in paired)) for key in (*TIMES,*COUNT_FIELDS)}
        calls = values['verification_calls']
        for name,key in (('native_accepted_per_call','native_accepted_draft_tokens'),
                         ('stop_clipped_accepted_per_call','accepted_draft_tokens'),
                         ('committed_per_call','committed_progress')):
            values[name] = values[key]/calls if calls else None
        values['repeat_totals'] = {key:[sum(r[arm]['repeat_times'][key][i] for r in paired) for i in range(3)]
                                   for key in TIMES}
        values['termination_counts'] = {key:sum(r[arm]['finish_reason']==key for r in paired) for key in ('eos','length')}
        result[arm] = values
    return result


def summarize_candidate(rows, *, expected_requests=128):
    paired = reduced(rows,ARMS,expected_requests=expected_requests)
    accounting = serving_accounting(rows) if expected_requests==128 else None
    return dict(status='complete',requests=len(paired),paired=paired,totals=totals(paired,ARMS),
        generation_accounting=accounting,scope='Only CUMULATIVE is newly measured; no new comparator or canonical generation')


def _same_panel(current, retained):
    keys = ('request_id','source_id','request_index','prompt_ids','stop_token_ids','max_new_tokens')
    for current_key, retained_key, count in (('evaluation_requests','panel',128),('warmup_requests','warmup',2)):
        new,old = current[current_key],retained[retained_key]
        if len(new)!=count or len(old)!=count or any(
                any(a[k]!=b[k] for k in keys) for a,b in zip(new,old,strict=True)):
            raise ValueError('Current requests differ from retained PR70 input identities/order')


def load_historical(plan, inputs):
    """Map published ordinals through retained request identities, never row order."""
    root,report = Path(plan['historical_root']),Path(plan['historical_report'])
    retained = read(root/'evaluation/INPUTS.json')
    _same_panel(inputs,retained)
    protocol,status = read(root/'evaluation/PROTOCOL.json'),read(root/'evaluation/STATUS.json')
    oldplan,run = read(root/'sealed/PLAN.json'),read(report/'RUN.json')
    if (protocol['execution_commit']!=HISTORICAL_EXECUTION or run['execution_commit']!=HISTORICAL_EXECUTION
            or run['status']!='completed' or protocol['gpu']!=plan['devices']['A']
            or protocol['canonical_provenance']!=plan['canonical_provenance']
            or run['serving_configuration']!=plan['serving']
            or any(oldplan[k]!=plan[k] for k in ('target','draft','worker_python','serving'))):
        raise ValueError('Historical serving source, physical card or configuration differs')
    if (status['status'],status['completed_valid'],status['invalid'],status['unknown'],status['unattempted']) != (
            'completed',792,0,0,0):
        raise ValueError('Historical serving did not complete with valid canonical/termination/repeat checks')
    # New and old outputs are checked against the same retained F canonicals.
    from experiments.repair_conditional_kl_pilot.evaluation import frozen_reference
    oldrefs = read(root/'evaluation/REFERENCES.json')
    for name,path in (('panel',plan['canonicals']),('warmup',plan['warmup_canonicals'])):
        current = {k:frozen_reference(v) for k,v in read(path).items()}
        if current != oldrefs[name]:
            raise ValueError('Historical and candidate canonical references differ')
    panel = retained['panel']
    rows=[]
    with (report/'ALL_REPEATS.csv').open(newline='') as stream:
        for raw in csv.DictReader(stream):
            ordinal,repeat,group,activation = (int(raw[k]) for k in ('request_ordinal','repeat','group','activation'))
            if not 0<=ordinal<128 or raw['method'] not in REFERENCES or raw['valid_measurement']!='True':
                raise ValueError('Invalid historical public measurement')
            request = panel[ordinal]
            position = ('FROZEN','ONLINE').index(raw['method']) ^ ((repeat+group)%2)
            if repeat not in range(3) or group!=ordinal//64 or activation!=repeat*4+group*2+position:
                raise ValueError('Historical public measurement differs from its retained balanced schedule')
            row = dict(request_id=request['request_id'],source_id=request['source_id'],
                request_ordinal=request['request_index'],public_ordinal=ordinal,repeat=repeat,group=group,
                activation=activation,method=raw['method'],phase='scored',valid_measurement=True,errors=[],
                checkpoint_id=protocol['checkpoints'][raw['method']],physical_gpu_uuid=protocol['gpu'],
                finish_reason=raw['finish_reason'],measurement_origin='historical_PR70',
                **{k:int(raw[k]) for k in COUNT_FIELDS}, **{k:float(raw[k]) for k in TIMES})
            canonical = oldrefs['panel'][request['request_id']]
            if row['output_tokens']!=len(canonical['response_ids']) or row['finish_reason']!=canonical['finish_reason']:
                raise ValueError('Historical table output length or termination differs from retained canonical')
            rows.append(row)
    if len(rows)!=768:
        raise ValueError('Historical repeat table is incomplete')
    paired = reduced(rows,REFERENCES)
    lookup = {r['request_id']:r for r in paired}
    seen=set()
    with (report/'PER_REQUEST.csv').open(newline='') as stream:
        for raw in csv.DictReader(stream):
            ordinal=int(raw['request_ordinal'])
            if ordinal not in range(128) or ordinal in seen:
                raise ValueError('Duplicate/invalid historical per-request ordinal')
            seen.add(ordinal)
            expected=lookup[panel[ordinal]['request_id']]
            for arm in REFERENCES:
                for key in (*TIMES,*COUNT_FIELDS,'finish_reason'):
                    value=raw[arm+'_'+key]
                    if key=='finish_reason':matches=value==expected[arm][key]
                    else:matches=np.isclose(float(value),expected[arm][key],atol=1e-12,rtol=1e-12)
                    if not matches:raise ValueError('Historical per-request and repeat tables disagree: '+arm+' '+key)
    if seen!=set(range(128)):
        raise ValueError('Historical per-request table is incomplete')
    recorded_summary=read(report/'SERVING_SUMMARY.json')
    combined=totals(paired,REFERENCES)
    for arm in REFERENCES:
        for key in (*TIMES,*COUNT_FIELDS):
            if not np.isclose(combined[arm][key],recorded_summary['totals'][arm][key],atol=1e-11,rtol=1e-12):
                raise ValueError('Historical published summary and retained repeats disagree')
    return dict(status='complete',paired=paired,rows=rows,totals=combined,
        source=dict(root=str(root),report=str(report),execution_commit=HISTORICAL_EXECUTION,
            input_mapping=str(root/'evaluation/INPUTS.json'),public_ordinals='indices in retained INPUTS.panel',
            prior_generations_reused=768,new_historical_generations=0,
            native_validity='Retained completed native-token/termination/repeat validity; no raw re-execution'))


def compare_historical(candidate, historical):
    reference={r['request_id']:r for r in historical['paired']}
    if len(reference)!=len(historical['paired']) or set(reference)!={r['request_id'] for r in candidate['paired']}:
        raise ValueError('New and historical request identities must match exactly')
    paired=[]
    for new in candidate['paired']:
        old=reference[new['request_id']]
        for arm in REFERENCES:
            if any(new['CUMULATIVE'][k]!=old[arm][k] for k in ('output_tokens','finish_reason')):
                raise ValueError('New and historical canonical output/termination differ')
        paired.append(dict(new,**{a:old[a] for a in REFERENCES}))
    arms=(*ARMS,*REFERENCES);combined=totals(paired,arms)
    arrays={a:{k:np.asarray([r[a][k] for r in paired],dtype=float) for k in (*TIMES,*COUNT_FIELDS)} for a in arms}
    draws=np.random.Generator(np.random.PCG64(SEED)).integers(0,len(paired),(10000,len(paired)))
    contrasts={}
    for baseline in REFERENCES:
        result=dict(candidate='CUMULATIVE',baseline=baseline,baseline_origin='historical_PR70')
        for key in (*TIMES,'verification_calls'):
            current,old=arrays['CUMULATIVE'][key],arrays[baseline][key]
            sign=-1 if key=='verification_calls' else 1
            name='verification_call_reduction_pct' if sign==-1 else key+'_degradation_pct'
            with np.errstate(divide='ignore',invalid='ignore'):
                point=sign*100*(current.sum()/old.sum()-1)
                samples=sign*100*(current[draws].sum(1)/old[draws].sum(1)-1)
            result[name]=_interval(point,samples)
        delta=arrays[baseline]['verification_calls']-arrays['CUMULATIVE']['verification_calls']
        result.update(wins=int((delta>0).sum()),regressions=int((delta<0).sum()),ties=int((delta==0).sum()),
            gross_calls_saved=int(np.maximum(delta,0).sum()),gross_calls_added=int(np.maximum(-delta,0).sum()),
            net_calls_saved=int(delta.sum()))
        result['time_request_outcomes']={key:dict(wins=int((arrays['CUMULATIVE'][key]<arrays[baseline][key]).sum()),
            regressions=int((arrays['CUMULATIVE'][key]>arrays[baseline][key]).sum()),
            ties=int((arrays['CUMULATIVE'][key]==arrays[baseline][key]).sum())) for key in TIMES}
        latency=result['request_latency_s_degradation_pct']['value']
        result['observed_within_plus_0_1_pct']=bool(latency is not None and latency<=.1)
        result['latency_bound_established']=False
        with np.errstate(divide='ignore',invalid='ignore'):
            accepted={a:arrays[a]['native_accepted_draft_tokens'][draws].sum(1)/arrays[a]['verification_calls'][draws].sum(1)
                      for a in ('CUMULATIVE',baseline)}
        point=(combined['CUMULATIVE']['native_accepted_per_call']-combined[baseline]['native_accepted_per_call']
            if all(combined[a]['native_accepted_per_call'] is not None for a in ('CUMULATIVE',baseline)) else float('nan'))
        result['native_accepted_per_call_difference']=_interval(point,accepted['CUMULATIVE']-accepted[baseline])
        contrasts['CUMULATIVE_vs_'+baseline]=result
    return dict(status='complete',requests=len(paired),paired=paired,totals=combined,contrasts=contrasts,
        new_generation_accounting=candidate['generation_accounting'],historical_source=historical['source'],
        bootstrap=dict(seed=SEED,generator='PCG64',draws=10000,unit='paired whole request',
            shared_across_metrics_and_contrasts=True,input_order=[r['request_id'] for r in paired],
            draw_sha256=hashlib.sha256(draws.astype('<i8',copy=False).tobytes()).hexdigest(),
            percentiles='linear2.5/97.5; mean three repeats within request; single count trajectory'),
        primary_comparison='CUMULATIVE_vs_ONLINE',timing_limitation=TIMING_LIMITATION,
        automatic_adoption_rule=None)


def display_names(value):
    """Report the native candidate slot explicitly, without changing raw schemas."""
    if isinstance(value,dict):
        return {k.replace('ONLINE','CUMULATIVE'):display_names(v) for k,v in value.items()}
    if isinstance(value,list):return [display_names(v) for v in value]
    if isinstance(value,str):
        return 'D_init' if value=='D0' else value.replace('within ONLINE trajectory','within CUMULATIVE trajectory')
    return value


def summarize_diagnostics(buckets,publications):
    if [b['event'] for b in buckets]!=[5,6,7] or [p['event'] for p in publications]!=[5,6,7]:
        raise ValueError('Only candidate E5-E7 enter the new predictor analysis')
    stages=[]
    for bucket,publication in zip(buckets,publications,strict=True):
        event=bucket['event']
        if bucket['status']!='completed' or bucket['predictor_version']!=publication['deployed_version']:
            raise ValueError('Completed forecast version differs from actual deployed version')
        expected=['D0','D4']+[f'D{i}' for i in range(5,event+1)]
        if [b['transition'] for b in publication['history']['buckets']]!=expected:
            raise ValueError('Cumulative completed history lost or duplicated a bucket')
        stages.append(dict(event=event,predictor_version=bucket['predictor_version'],
            prediction=display_names(_prediction_summary(bucket['rows'])),
            mechanism=display_names(_mechanism_summary(bucket)),refresh=display_names(publication['refresh']),
            costs=bucket['costs'],history_after=display_names(expected)))
    newrefreshes=[p['refresh'] for p in publications]
    return dict(status='complete',stages=stages,
        pooled_prediction=display_names(_prediction_summary([r for b in buckets for r in b['rows']],stratified=True)),
        refreshes=dict(inherited_predictor='P5',inherited_fit_count=1,new_attempts=3,
            successful=sum(r['status']=='fitted' for r in newrefreshes),
            skipped=sum(r['status']=='skipped' for r in newrefreshes),
            newly_fitted_deployed=sum(r['status']=='fitted' for r in newrefreshes[:2]),
            saved_only_fitted=int(newrefreshes[-1]['status']=='fitted'),records=display_names(newrefreshes)),
        allocation_l1=sum(s['mechanism']['totals']['coefficients_l1'] for s in stages),
        scope='P0 and CUMULATIVE scored on identical new candidate rows/outcomes; no paired forecast claim across trajectories')
