#!/usr/bin/env python3
"""Independent CSV arithmetic audit for the fixed PR71 cumulative pilot.

No experiment module imports, model loads, remote access, refits or new comparisons.
PER_REQUEST.csv row order is the retained bootstrap order. request_ordinal is
an identity for joining repeat tables, not a request to re-sort bootstrap inputs.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

SEED = 20261130
ARMS = ('CUMULATIVE', 'ONLINE', 'FROZEN')
TIMES = ('request_latency_s', 'native_generate_s', 'cache_maintenance_s', 'residual_s')
COUNTS = ('output_tokens', 'verification_calls', 'accepted_draft_tokens',
          'native_accepted_draft_tokens', 'committed_progress')


def read_json(path):
    return json.loads(Path(path).read_text())


def read_csv(path):
    with Path(path).open(newline='') as stream:
        return list(csv.DictReader(stream))


class Checks:
    def __init__(self):
        self.rows=[]

    def check(self, label, passed, detail=None):
        row=dict(check=label, passed=bool(passed))
        if not passed and detail is not None:
            row['detail']=detail
        self.rows.append(row)
        return bool(passed)

    def equal(self, label, actual, expected):
        if actual is None or expected is None:
            match=actual is expected
        elif isinstance(actual, (list, tuple, float, int, np.ndarray, np.number)):
            try:
                match=np.allclose(np.asarray(actual,dtype=float),np.asarray(expected,dtype=float),
                                  atol=1e-11,rtol=1e-12,equal_nan=False)
            except (ValueError,TypeError):
                match=False
        else:
            match=actual==expected
        return self.check(label,match,dict(computed=clean(actual),reported=clean(expected)))


def clean(value):
    if isinstance(value,dict):return {str(k):clean(v) for k,v in value.items()}
    if isinstance(value,(list,tuple,np.ndarray)):return [clean(v) for v in value]
    if isinstance(value,np.generic):return clean(value.item())
    if isinstance(value,float) and not math.isfinite(value):return None
    return value


def interval(point,samples):
    if not math.isfinite(float(point)) or not np.isfinite(samples).all():
        return dict(value=None,ci95=None)
    return dict(value=float(point),ci95=np.quantile(samples,[.025,.975],method='linear').tolist())


def check_interval(checks,label,computed,reported):
    checks.equal(label+'.point',computed['value'],reported['value'])
    checks.equal(label+'.ci95',computed['ci95'],reported['ci95'])


def audit_repeats(checks,rows,paired,arms,*,new):
    """Request ordinals join tables; repeat order never changes paired row order."""
    count=384 if new else 768
    checks.equal(('new' if new else 'historical')+'.scored_count',len(rows),count)
    indexed=defaultdict(list)
    for row in rows:
        ordinal,repeat,group,activation=(int(row[k]) for k in ('request_ordinal','repeat','group','activation'))
        arm=row['method']
        if arm not in arms:
            checks.check('unexpected_arm',False,arm)
            continue
        indexed[arm,ordinal].append(row)
        if new:
            expected=2*repeat+group
        else:
            position=('FROZEN','ONLINE').index(arm)^((repeat+group)%2)
            expected=4*repeat+2*group+position
        if not (repeat in range(3) and group==ordinal//64 and activation==expected):
            checks.check('unexpected_activation',False,dict(arm=arm,ordinal=ordinal,activation=activation))
    expected={(arm,int(row['request_ordinal'])) for row in paired for arm in arms}
    checks.equal(('new' if new else 'historical')+'.coverage',set(indexed)==expected,True)
    checks.check(('new' if new else 'historical')+'.three_repeats',all(
        sorted(int(r['repeat']) for r in group)==[0,1,2] for group in indexed.values()))
    by_ordinal={int(row['request_ordinal']):row for row in paired}
    for arm in arms:
        for key in TIMES:
            calculated=[];reported=[]
            for ordinal in by_ordinal:
                group=sorted(indexed[arm,ordinal],key=lambda r:int(r['repeat']))
                if key=='residual_s':
                    values=[float(r['request_latency_s'])-float(r['native_generate_s'])-float(r['cache_maintenance_s']) for r in group]
                else:values=[float(r[key]) for r in group]
                calculated.append(float(np.mean(values)))
                reported.append(float(by_ordinal[ordinal][arm+'_'+key]))
            checks.equal(arm+'.repeat_mean.'+key,calculated,reported)
        for key in COUNTS:
            matches=True
            for ordinal,row in by_ordinal.items():
                values=[int(r[key]) for r in indexed[arm,ordinal]]
                matches=matches and len(values)==3 and len(set(values))==1 and values[0]==int(row[arm+'_'+key])
            checks.check(arm+'.repeat_counts.'+key,matches)
        checks.check(arm+'.repeat_termination',all(
            len({r['finish_reason'] for r in indexed[arm,ordinal]})==1
            and indexed[arm,ordinal][0]['finish_reason']==row[arm+'_finish_reason']
            for ordinal,row in by_ordinal.items()))
    return indexed


def serving_audit(directory,checks):
    paired=read_csv(directory/'PER_REQUEST.csv')
    checks.equal('paired.requests',len(paired),128)
    ordinals=[int(r['request_ordinal']) for r in paired]
    checks.check('paired.unique_complete_ordinals',len(set(ordinals))==128 and set(ordinals)==set(range(128)))
    checks.check('paired.canonical_lengths_and_termination',all(
        len({(r[a+'_output_tokens'],r[a+'_finish_reason']) for a in ARMS})==1 for r in paired))
    # Intentionally preserve file order; sorting these ordinals changes the
    # deterministic bootstrap draw pairing even though it leaves totals intact.
    arrays={a:{k:np.asarray([float(r[a+'_'+k]) for r in paired]) for k in (*TIMES,*COUNTS)} for a in ARMS}
    indexed=audit_repeats(checks,read_csv(directory/'ALL_REPEATS.csv'),paired,('CUMULATIVE',),new=True)
    historical_path=directory/'HISTORICAL_REPEATS.csv'
    if historical_path.exists():
        indexed.update(audit_repeats(checks,read_csv(historical_path),paired,('ONLINE','FROZEN'),new=False))
    else:
        checks.check('historical.repeat_table_present',False,'Cannot independently check historical repeat reduction')
    warmups=read_csv(directory/'WARMUPS.csv')
    checks.equal('new.warmup_count',len(warmups),12)
    checks.check('new.warmup_schedule',Counter((int(r['activation']),int(r['request_ordinal'])) for r in warmups)
        ==Counter({(activation,ordinal):1 for activation in range(6) for ordinal in range(2)})
        and all(r['method']=='CUMULATIVE' and r['valid_measurement']=='True' for r in warmups))
    summary=read_json(directory/'SERVING_SUMMARY.json')
    draw=np.random.Generator(np.random.PCG64(SEED)).integers(0,128,(10000,128))
    draw_hash=hashlib.sha256(draw.astype('<i8',copy=False).tobytes()).hexdigest()
    checks.equal('serving.draw_sha256',draw_hash,summary['bootstrap']['draw_sha256'])
    computed_totals={}
    for arm in ARMS:
        total={k:float(v.sum()) for k,v in arrays[arm].items()}
        for key in (*TIMES,*COUNTS):checks.equal(arm+'.total.'+key,total[key],summary['totals'][arm][key])
        for label,key in (('native_accepted_per_call','native_accepted_draft_tokens'),
                          ('stop_clipped_accepted_per_call','accepted_draft_tokens'),('committed_per_call','committed_progress')):
            value=total[key]/total['verification_calls'] if total['verification_calls'] else None
            total[label]=value;checks.equal(arm+'.'+label,value,summary['totals'][arm][label])
        checks.check(arm+'.native_count_identity',np.array_equal(arrays[arm]['native_accepted_draft_tokens'],
            arrays[arm]['committed_progress']-arrays[arm]['verification_calls'])
            and np.array_equal(arrays[arm]['committed_progress'],arrays[arm]['output_tokens']-1))
        computed_totals[arm]=total
    results={}
    for baseline in ('ONLINE','FROZEN'):
        name='CUMULATIVE_vs_'+baseline;reported=summary['contrasts'][name];result={}
        for key in (*TIMES,'verification_calls'):
            current,old=arrays['CUMULATIVE'][key],arrays[baseline][key]
            direction=-1 if key=='verification_calls' else 1
            metric='verification_call_reduction_pct' if direction==-1 else key+'_degradation_pct'
            with np.errstate(divide='ignore',invalid='ignore'):
                computed=interval(direction*100*(current.sum()/old.sum()-1),
                    direction*100*(current[draw].sum(1)/old[draw].sum(1)-1))
            result[metric]=computed;check_interval(checks,name+'.'+metric,computed,reported[metric])
        difference=arrays[baseline]['verification_calls']-arrays['CUMULATIVE']['verification_calls']
        count_results=dict(wins=int((difference>0).sum()),regressions=int((difference<0).sum()),ties=int((difference==0).sum()),
            gross_calls_saved=int(np.maximum(difference,0).sum()),gross_calls_added=int(np.maximum(-difference,0).sum()),
            net_calls_saved=int(difference.sum()))
        result.update(count_results)
        for key,value in count_results.items():checks.equal(name+'.'+key,value,reported[key])
        for key in TIMES:
            diff=arrays[baseline][key]-arrays['CUMULATIVE'][key]
            calculated=dict(wins=int((diff>0).sum()),regressions=int((diff<0).sum()),ties=int((diff==0).sum()))
            checks.equal(name+'.outcomes.'+key,calculated,reported['time_request_outcomes'][key])
        with np.errstate(divide='ignore',invalid='ignore'):
            accepted={a:arrays[a]['native_accepted_draft_tokens'][draw].sum(1)/arrays[a]['verification_calls'][draw].sum(1)
                      for a in ('CUMULATIVE',baseline)}
        new_value,old_value=(computed_totals[a]['native_accepted_per_call'] for a in ('CUMULATIVE',baseline))
        computed=interval(new_value-old_value if new_value is not None and old_value is not None else float('nan'),
                          accepted['CUMULATIVE']-accepted[baseline])
        check_interval(checks,name+'.native_accepted_per_call_difference',computed,reported['native_accepted_per_call_difference'])
        result['native_accepted_per_call_difference']=computed
        checks.equal(name+'.observed_tolerance',result['request_latency_s_degradation_pct']['value']<=.1,
                     reported['observed_within_plus_0_1_pct'])
        checks.equal(name+'.no_latency_bound_claim',reported['latency_bound_established'],False)
        results[name]=result
    return dict(totals=computed_totals,contrasts=results,draw_sha256=draw_hash,
                bootstrap_request_ordinals_in_file_order=ordinals)


def response_from_followers(rows):
    """Equal followers within a block, then equal blocks within a response."""
    blocks=defaultdict(list)
    for row in rows:blocks[int(row['anchor'])].append(row)
    result=dict(followers=len(rows),blocks=len(blocks))
    block_values=defaultdict(list)
    for followers in blocks.values():
        y=np.asarray([float(r['target']) for r in followers])
        block_values['prevalence'].append(float(y.mean()))
        for model in ('P0','CUMULATIVE'):
            p=np.asarray([float(r['rho_'+model]) for r in followers])
            if not np.isin(y,[0,1]).all() or not np.isfinite(p).all() or ((p<0)|(p>1)).any():
                raise ValueError('Invalid forecast probability or target')
            clipped=np.clip(p,1e-12,1-1e-12)
            block_values[model+'_log_loss'].append(float((-(y*np.log(clipped)+(1-y)*np.log1p(-clipped))).mean()))
            block_values[model+'_brier'].append(float(((p-y)**2).mean()))
            block_values[model+'_mean_probability'].append(float(p.mean()))
    result.update({k:float(np.mean(v)) for k,v in block_values.items()})
    return result


def forecast_reduction(response_rows, *, stratified):
    """Resample already reduced responses with replacement, retaining duplicates."""
    if not response_rows:return dict(status='unavailable',eligible_responses=0)
    rng=np.random.Generator(np.random.PCG64(SEED))
    if stratified:
        groups=[np.asarray([i for i,r in enumerate(response_rows) if r['event']==event])
                for event in sorted({r['event'] for r in response_rows})]
        draw=np.concatenate([group[rng.integers(0,len(group),(2000,len(group)))] for group in groups],axis=1)
    else:draw=rng.integers(0,len(response_rows),(2000,len(response_rows)))
    gain={}
    for metric in ('log_loss','brier'):
        difference=np.asarray([r['P0_'+metric]-r['CUMULATIVE_'+metric] for r in response_rows])
        gain[metric]=interval(difference.mean(),difference[draw].mean(1))
    return dict(status='complete',eligible_responses=len(response_rows),
        eligible_rows=sum(r['followers'] for r in response_rows),eligible_blocks=sum(r['blocks'] for r in response_rows),
        label_prevalence=float(np.mean([r['prevalence'] for r in response_rows])),
        mean_probabilities={m:float(np.mean([r[m+'_mean_probability'] for r in response_rows])) for m in ('P0','CUMULATIVE')},
        metrics={m:{k:float(np.mean([r[m+'_'+k] for r in response_rows])) for k in ('log_loss','brier')} for m in ('P0','CUMULATIVE')},
        CUMULATIVE_over_P0=gain,draw_sha256=hashlib.sha256(draw.astype('<i8',copy=False).tobytes()).hexdigest())


def forecast_audit(directory,checks):
    follower_rows=read_csv(directory/'FORECAST_FOLLOWERS.csv')
    response_rows=read_csv(directory/'FORECAST_RESPONSES.csv')
    checks.check('forecast.events_only_E5_E7',all(int(r['event']) in (5,6,7) for r in follower_rows+response_rows))
    by_response=defaultdict(list)
    seen=set()
    for row in follower_rows:
        key=(int(row['event']),int(row['response_ordinal']),int(row['anchor']),int(row['position']))
        if key in seen:raise ValueError('Duplicate forecast follower occurrence')
        seen.add(key);by_response[key[:2]].append(row)
    response_keys=[(int(r['event']),int(r['response_ordinal'])) for r in response_rows]
    checks.check('forecast.response_coverage',len(set(response_keys))==len(response_keys) and set(response_keys)==set(by_response))
    # Preserve the published response order, which retains the event/record-ID
    # order used by production. Response ordinals are identities, not sort keys.
    calculated=[]
    for raw,key in zip(response_rows,response_keys):
        row=dict(event=key[0],response_ordinal=key[1],**response_from_followers(by_response[key]))
        calculated.append(row)
    for key in ('followers','blocks','prevalence',*[m+'_'+k for m in ('P0','CUMULATIVE')
                 for k in ('log_loss','brier','mean_probability')]):
        checks.equal('forecast.response_reduction.'+key,[r[key] for r in calculated],[float(r[key]) for r in response_rows])
    diagnostics=read_json(directory/'DIAGNOSTICS.json')
    expected={str(s['event']):s['prediction'] for s in diagnostics['stages']}
    expected['pooled']=diagnostics['pooled_prediction']
    results={}
    for label in ('5','6','7','pooled'):
        selected=calculated if label=='pooled' else [r for r in calculated if r['event']==int(label)]
        computed=forecast_reduction(selected,stratified=label=='pooled');reported=expected[label]
        results[label]=computed
        checks.equal('forecast.'+label+'.status',computed['status'],reported['status'])
        if not selected:continue
        for key in ('eligible_responses','eligible_rows','eligible_blocks','label_prevalence'):
            checks.equal('forecast.'+label+'.'+key,computed[key],reported[key])
        checks.equal('forecast.'+label+'.draw_sha256',computed['draw_sha256'],reported['bootstrap']['draw_sha256'])
        for model in ('P0','CUMULATIVE'):
            checks.equal('forecast.'+label+'.mean_probability.'+model,computed['mean_probabilities'][model],reported['mean_probabilities'][model])
            for metric in ('log_loss','brier'):
                checks.equal('forecast.'+label+'.'+model+'.'+metric,computed['metrics'][model][metric],reported['metrics'][model][metric])
        for metric in ('log_loss','brier'):
            check_interval(checks,'forecast.'+label+'.improvement.'+metric,
                           computed['CUMULATIVE_over_P0'][metric],reported['CUMULATIVE_over_P0'][metric])
    return results


def audit(directory):
    directory=Path(directory).resolve();checks=Checks()
    result=dict(schema='adapt_cumulative_independent_arithmetic_audit_v1',report_directory=str(directory),
        status='running',implementation='Standalone NumPy/stdlib arithmetic; no experiment-module imports',
        independence='Shared-context audit by the report implementation agent; independent arithmetic, not independent native replication',
        tolerances=dict(atol=1e-11,rtol=1e-12),
        limits=['No raw-token or model-state revalidation','No independent source-identity authentication beyond public table joins',
                'No between-session timing-drift correction','No new comparison, refit or model work'])
    try:
        result['serving']=serving_audit(directory,checks)
        result['forecast']=forecast_audit(directory,checks)
        result['status']='passed' if all(r['passed'] for r in checks.rows) else 'failed'
    except Exception as error:
        checks.check('audit_exception',False,repr(error));result['status']='failed';result['error']=repr(error)
    result.update(checks=checks.rows,checks_passed=sum(r['passed'] for r in checks.rows),
                  checks_failed=sum(not r['passed'] for r in checks.rows))
    return clean(result)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report_directory',type=Path)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    result=audit(args.report_directory)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:result[k] for k in ('status','checks_passed','checks_failed','report_directory')}))
    raise SystemExit(0 if result['status']=='passed' else 1)


if __name__=='__main__':main()
