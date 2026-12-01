"""Independent compact CSV/receipt arithmetic; no production reducers or models."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import numpy as np

BASE = Path(__file__).resolve().parent
ROOT = Path(sys.argv[1]).resolve() if len(sys.argv)>1 else BASE.parent/'final_received_001'
REPORT = ROOT/'report'
STARTED=time.perf_counter()
CHECKS=[]
RESULT={'scope':'Shared-context scoped CPU evidence review; one inherited adaptive trajectory; not independent native replication',
        'source':str(ROOT),'execution_commit':'20e0e2451242451f667d819ad47d0a52163476a8',
        'implementation':'Python stdlib and NumPy only; no production analysis imports or refits', 'checks':CHECKS}
def js(path): return json.loads(path.read_text())
def rows(name):
    with (REPORT/name).open() as stream: return list(csv.DictReader(stream))
def check(name, condition, detail=None):
    row={'name':name,'passed':bool(condition)}
    if detail is not None: row['detail']=detail
    CHECKS.append(row)
def close(name,a,b,tol=1e-10):
    aa,bb=np.asarray(a,dtype=float),np.asarray(b,dtype=float)
    check(name,aa.shape==bb.shape and np.allclose(aa,bb,atol=tol,rtol=1e-12),
          {'maximum_absolute_difference':float(np.max(np.abs(aa-bb))) if aa.shape==bb.shape else None})
def ci(x):return np.quantile(x,[.025,.975],method='linear').tolist()
def ledger(path):
    raw=[json.loads(s) for s in path.read_text().splitlines()]
    attempted={r['operation']:r for r in raw if r['state']=='attempted'}
    done={r['operation'] for r in raw if r['state']=='completed'}
    failures=[r for r in raw if r['state']=='failed'];total=Counter()
    for op,row in attempted.items():
        if op in done:
            total.update({row['phase']+'.'+key:val for key,val in row['counts'].items()})
    return dict(total),failures,sorted(set(attempted)-done)

# Recompute physical updates from original presentation rows, not reported totals.
activity=rows('ALLOCATION_ACTIVITY.csv'); events=rows('EVENT_SUMMARY.csv')
expected={('BOOTSTRAP',4),*(('FROZEN',e) for e in (5,6,7)),*(('ONLINE',e) for e in (5,6,7))}
groups=defaultdict(list)
for r in activity:groups[(r['arm'],int(r['event']))].append(r)
check('seven_physical_events',set(groups)==expected and {(r['arm'],int(r['event'])) for r in events}==expected and len(events)==7)
updates=presentations=feedback=0
for (arm,e),items in groups.items():
    ordered=sorted(items,key=lambda r:int(r['presentation_ordinal']))
    response_pass=Counter((int(r['response_ordinal']),int(r['pass_index'])) for r in items)
    wanted=Counter({(i,p):1 for i in range((e-1)*128,e*128) for p in (0,1)})
    check(f'{arm}_E{e}_presentation_coverage',len(items)==256 and response_pass==wanted)
    check(f'{arm}_E{e}_step_sequence',[int(r['optimizer_step_after']) for r in ordered]==[(e-1)*128+(i+1)//2 for i in range(256)])
    updates+=int(ordered[-1]['optimizer_step_after'])-(e-1)*128;presentations+=len(items);feedback+=len({r['response_ordinal'] for r in items})
physical={'adam':updates,'presentations':presentations,'feedback':feedback}
accounting=js(REPORT/'WORK_ACCOUNTING.json')
check('physical_totals',physical==accounting['committed_physical']=={'adam':896,'presentations':1792,'feedback':896})
RESULT['physical_work']=physical
allwork=Counter()
for arm in ('BOOTSTRAP','FROZEN','ONLINE','serving'):
    path=ROOT/'SERVING_WORK.jsonl' if arm=='serving' else ROOT/'arms'/arm/'WORK.jsonl'
    counts,failures,pending=ledger(path)
    check(arm+'_raw_ledger',counts==accounting['physical'][arm]['completed'] and not failures and not pending)
    allwork.update(counts)
check('startup_and_diagnostics',allwork['startup.response_forward']==6 and allwork['startup.response_backward']==6 and allwork['startup.adam']==0 and allwork['production.diagnostic_response_forward']==512)
RESULT['all_completed_work']=dict(allwork)
endpoints=js(REPORT/'ENDPOINTS.json');run=js(REPORT/'RUN.json')
check('source_and_horizon',run['execution_commit']==RESULT['execution_commit'] and run['original_training_horizon']==7424)
for arm,e in [('BOOTSTRAP',4),('FROZEN',7),('ONLINE',7)]:
    v=endpoints[arm];valid=v['final_state_check']
    check(arm+'_endpoint',v['event']==e and v['global_step']==e*128 and v['presentations']==e*256 and f'/arms/{arm}/trainer/events/event_{e:03d}/' in v['recovery'] and v['checkpoint'].endswith(f'event_{e:03d}/export') and valid['status']=='passed' and valid['export_exact'] and valid['live_scientific_state_exact'] and valid['parent_history_unchanged'])
    origin=js(ROOT/'arms'/arm/'trainer/RESUME_CHECK.json')
    check(arm+'_warm_restore',origin['status']=='passed' and origin['exact_weights_optimizer_rng_counters_history'] and not origin['optimizer_reset'] and origin['training_rng_restored'] and origin['global_step']==(384 if arm=='BOOTSTRAP' else 512))
    if arm!='BOOTSTRAP':check(arm+'_common_origin',origin['restored_from']==endpoints['BOOTSTRAP']['recovery'])
    startup=js(ROOT/'arms'/arm/'startup_000/RESULT.json');exact=js(ROOT/'arms'/arm/'startup_000/EXACT_RESTORATION.json')
    check(arm+'_startup',startup['status']=='completed' and startup['optimizer_steps']==0 and startup['work']['completed']=={'response_forwards':2,'response_backwards':2,'optimizer_steps':0} and exact['exact_equal'])

# Repeated measurements: preserve one whole request and all three repeats.
scored=rows('ALL_REPEATS.csv');warm=rows('WARMUPS.csv'); paired=rows('PER_REQUEST.csv')
request_order=[int(r['request_ordinal']) for r in paired]  # Saved paired-unit order defines seeded draws.
check('serving_coverage',len(scored)==768 and len(warm)==24 and len(paired)==128 and all(r['valid_measurement']=='True' for r in scored+warm))
index={(r['method'],int(r['repeat']),int(r['request_ordinal'])):r for r in scored}
check('unique_serving_keys',len(index)==768 and set(index)=={(a,t,i) for a in ('FROZEN','ONLINE') for t in range(3) for i in range(128)})
activations=defaultdict(list)
for r in scored:activations[int(r['activation'])].append(r)
check('12_balanced_activations',set(activations)==set(range(12)) and all(len(v)==64 for v in activations.values()))
for a,rs in activations.items():
    first=rs[0];rep,group=int(first['repeat']),int(first['group'])
    order=('FROZEN','ONLINE') if (rep+group)%2==0 else ('ONLINE','FROZEN')
    check(f'activation_{a}_order',a==4*rep+2*group+order.index(first['method']) and {int(r['request_ordinal']) for r in rs}==set(range(group*64,(group+1)*64)))
check('warmup_coverage',Counter(int(r['activation']) for r in warm)==Counter({a:2 for a in range(12)}))
metrics=('request_latency_s','native_generate_s','cache_maintenance_s','residual_s')
counts=('verification_calls','output_tokens','accepted_draft_tokens','native_accepted_draft_tokens','committed_progress')
values={a:{} for a in ('FROZEN','ONLINE')}
summary=js(REPORT/'SERVING_SUMMARY.json');contrast=summary['contrasts']['ONLINE_vs_FROZEN']
for arm in values:
    for name in metrics:
        array=np.array([[float(index[arm,t,i][name]) for t in range(3)] for i in request_order])
        values[arm][name]=array.mean(axis=1)
        close(arm+'_'+name+'_total',array.mean(axis=1).sum(),summary['totals'][arm][name])
        close(arm+'_'+name+'_repeat_totals',array.sum(axis=0),summary['totals'][arm]['repeat_totals'][name])
        close(arm+'_'+name+'_per_request',values[arm][name],[float(r[arm+'_'+name]) for r in paired])
    for name in counts:
        array=np.array([[int(index[arm,t,i][name]) for t in range(3)] for i in request_order])
        check(arm+'_'+name+'_repeat_determinism',np.all(array==array[:,:1]))
        values[arm][name]=array[:,0]
        close(arm+'_'+name+'_one_trajectory_total',array[:,0].sum(),summary['totals'][arm][name])
    check(arm+'_eos',all(index[arm,t,i]['finish_reason']=='eos' for t in range(3) for i in range(128)))
    close(arm+'_native_acceptance',values[arm]['native_accepted_draft_tokens'].sum()/values[arm]['verification_calls'].sum(),summary['totals'][arm]['native_accepted_per_call'])
rng=np.random.Generator(np.random.PCG64(20261130));draws=rng.integers(0,128,size=(10000,128))
check('common_serving_draw_identity',hashlib.sha256(draws.tobytes()).hexdigest()==summary['bootstrap']['draw_sha256'])
serving={}
for metric in (*metrics,'verification_calls'):
    a,b=values['FROZEN'][metric],values['ONLINE'][metric]
    direction=-1 if metric=='verification_calls' else 1
    point=float(direction*100*(b.sum()/a.sum()-1))
    boots=direction*100*(b[draws].sum(axis=1)/a[draws].sum(axis=1)-1)
    key='verification_call_reduction_pct' if metric=='verification_calls' else metric+'_degradation_pct'
    serving[key]={'value':point,'ci95':ci(boots)}
    close(key+'_point',point,contrast[key]['value']);close(key+'_ci',ci(boots),contrast[key]['ci95'])
a,b=values['FROZEN'],values['ONLINE'];n='native_accepted_draft_tokens';c='verification_calls'
point=float(b[n].sum()/b[c].sum()-a[n].sum()/a[c].sum())
boot=b[n][draws].sum(axis=1)/b[c][draws].sum(axis=1)-a[n][draws].sum(axis=1)/a[c][draws].sum(axis=1)
serving['native_accepted_per_call_difference']={'value':point,'ci95':ci(boot)}
close('native_acceptance_difference_point',point,contrast['native_accepted_per_call_difference']['value'])
close('native_acceptance_difference_ci',ci(boot),contrast['native_accepted_per_call_difference']['ci95'])
diff=a[c]-b[c]
for key,val in [('wins',sum(diff>0)),('regressions',sum(diff<0)),('ties',sum(diff==0)),('gross_calls_saved',diff[diff>0].sum()),('gross_calls_added',-diff[diff<0].sum())]:check('call_'+key,int(val)==contrast[key])
RESULT['serving']=serving

# Rebuild equal-block/equal-follower response losses from the compact followers.
followers=rows('FORECAST_FOLLOWERS.csv');responses=rows('FORECAST_RESPONSES.csv')
by_response=defaultdict(list)
for r in followers:by_response[int(r['event']),int(r['response_ordinal'])].append(r)
response_index={(int(r['event']),int(r['response_ordinal'])):r for r in responses}
check('forecast_unique_response_rows',len(response_index)==len(responses)==253)
recomputed={}
for key,items in by_response.items():
    blocks=defaultdict(list)
    for r in items:blocks[int(r['anchor'])].append(r)
    losses={}
    for model in ('P0','ONLINE'):
        block_log=[];block_brier=[]
        for block in blocks.values():
            p=np.array([float(r['rho_'+model]) for r in block]);y=np.array([int(r['target']) for r in block]);p=np.clip(p,1e-15,1-1e-15)
            block_log.append(float(np.mean(-y*np.log(p)-(1-y)*np.log1p(-p))))
            block_brier.append(float(np.mean((p-y)**2)))
        losses[model+'_log_loss']=float(np.mean(block_log));losses[model+'_brier']=float(np.mean(block_brier))
    recomputed[key]=losses
    check('response_weighting_'+str(key),all(math.isclose(v,float(response_index[key][k]),rel_tol=1e-12,abs_tol=1e-12) for k,v in losses.items()))
diag=js(REPORT/'DIAGNOSTICS.json');pooled=diag['pooled_prediction']
prospective=[r for r in responses if int(r['event'])>=5]
check('prospective_cohort',len(prospective)==189 and sum(int(r['followers']) for r in prospective)==3016 and sum(int(r['blocks']) for r in prospective)==1246)
# Preserve CSV response order (the saved order of the original resampling unit).
rng=np.random.Generator(np.random.PCG64(20261130));indices=[]
for event in (5,6,7):
    group=np.array([i for i,r in enumerate(prospective) if int(r['event'])==event])
    indices.append(group[rng.integers(0,len(group),size=(2000,len(group)))])
draws=np.concatenate(indices,axis=1)
check('stratified_forecast_draw_identity',hashlib.sha256(draws.tobytes()).hexdigest()==pooled['bootstrap']['draw_sha256'])
forecast={}
for metric in ('log_loss','brier'):
    x=np.array([recomputed[int(r['event']),int(r['response_ordinal'])]['P0_'+metric]-recomputed[int(r['event']),int(r['response_ordinal'])]['ONLINE_'+metric] for r in prospective])
    forecast[metric]={'value':float(x.mean()),'ci95':ci(x[draws].mean(axis=1))}
    close('pooled_'+metric+'_point',forecast[metric]['value'],pooled['ONLINE_over_P0'][metric]['value'])
    close('pooled_'+metric+'_ci',forecast[metric]['ci95'],pooled['ONLINE_over_P0'][metric]['ci95'])
RESULT['prospective_forecast']=forecast

expected_histories=[['D0','D4'],['D0','D4','D5'],['D4','D5','D6'],['D5','D6','D7']]
p0=js(REPORT/'P0.json')
for e,history in zip(range(4,8),expected_histories):
    receipt=js(REPORT/f'PREDICTOR_HISTORY_AFTER_{e:03d}.json')
    check(f'E{e}_history',receipt['window']==3 and [v['transition'] for v in receipt['history']]==history and receipt['refresh']['fit_history']==history and receipt['refresh']['status']=='fitted' and receipt['next_version']==f'P{e+1}' and receipt['deployed_version']==('P0' if e==4 else f'P{e}'))
    model=js(REPORT/f'P{e+1}.json')
    check(f'P{e+1}_fixed_scaler',all(model[k]==p0[k] for k in ('mean','scale','constant')))
check('deployed_versions',all(r['predictor_version']==('P0' if r['arm']!='ONLINE' else 'P'+r['event']) for r in events))
mechanism=rows('DIAGNOSTIC_RESPONSES.csv')
allocation=sum(float(r['coefficients_l1']) for r in mechanism if int(r['event'])>=5)
close('prospective_allocation_l1',allocation,diag['prospective_allocation_l1'])
request=serving['request_latency_s_degradation_pct'];ready=len(prospective)>0 and diag['refreshes']['successful_deployed']>0
selected='ONLINE' if ready and allocation>0 and forecast['log_loss']['value']>0 and request['value']<=.1 else 'FROZEN'
decision=js(REPORT/'DECISION.json')
check('decision_recomputed',selected==decision['selected'])
check('practical_and_interval_flags',decision['observed_rule_met']==(request['value']<=.1) and decision['degradation_bound_supported']==(request['ci95'][1]<=.1) and decision['speed_improvement_supported']==(request['ci95'][1]<0))
RESULT['decision']={'selected':selected,'request_degradation_pct':request['value'],'threshold_pct':.1,'forecast_log_loss_improvement':forecast['log_loss']['value'],'allocation_l1':allocation,'observations_sufficient':ready}

# Separate cost components and clock accounting, without adding nested timers.
clock=js(ROOT/'CLOCK.json');campaign=js(REPORT/'CAMPAIGN_COSTS.json')
check('all_processes_completed',all(r['ended_epoch'] is not None and r['exit_code']==0 for r in clock['processes']))
close('elapsed_cost',max(r['ended_epoch'] for r in clock['processes'])-clock['first_model_load_epoch'],campaign['elapsed_s'])
close('occupied_card_cost',sum((r['ended_epoch']-r['started_epoch'])*len(r['physical_gpus']) for r in clock['processes']),campaign['occupied_card_s'])
RESULT['status']='passed' if all(r['passed'] for r in CHECKS) else 'failed'
RESULT['counts']={'passed':sum(r['passed'] for r in CHECKS),'failed':sum(not r['passed'] for r in CHECKS)}
RESULT['audit_development_note']='Initial audit assumed numeric request order for serving bootstrap. Saved PER_REQUEST order preserves original paired-unit ordering; the corrected audit uses it. Initial outputs are retained; no production result changed.'
RESULT['limits']=['No new model/optimizer/generation work or A800 access.','Endpoint equality is checked against retained native receipts, not a fresh tensor comparison.','Token/termination validity relies on retained native validation receipts; no independent model replication.','Intervals describe one inherited trajectory and reused development panel.']
RESULT['wall_s']=time.perf_counter()-STARTED
(BASE/'AUDIT.json').write_text(json.dumps(RESULT,indent=2,allow_nan=False)+'\n')
lines=['# Scoped final evidence check','',f"Status: **{RESULT['status'].upper()}** ({RESULT['counts']['passed']} checks passed; {RESULT['counts']['failed']} failed).",'',
       'Shared-context CPU arithmetic review of one inherited trajectory; no production analysis reducers, refits, model replay, or A800 access.','',
       f"Recomputed recommendation: **{selected}**. Request-time change {request['value']:+.9f}% (95% CI {request['ci95']}); the +0.1% observed threshold is not met.",
       f"Prospective E5–E7 log-loss improvement {forecast['log_loss']['value']:+.12f}, CI {forecast['log_loss']['ci95']}; Brier improvement {forecast['brier']['value']:+.12f}, CI {forecast['brier']['ci95']}.",
       f"Physical work: {updates} new updates, {presentations} presentations, {feedback} feedback responses. Shared event 4 is counted once; both final endpoints are event 7 at 896 cumulative updates. Three disposable startups total six forwards/six backwards/zero updates.",'',
       'Serving points and intervals use 10,000 common paired whole-request PCG64 draws; prospective forecast intervals use 2,000 event-stratified whole-response draws, both seed 20261130. Rebuilt response losses preserve equal response/block/follower weighting and draw multiplicity.','',
       'Endpoint, warm-restoration, startup, history rollover, source, work-ledger and original-clock receipts were checked. Native endpoint/token validity is supported by retained receipts, not independently replicated here.']
lines += ['', 'Audit preparation: an initial harness assumed numeric request order for serving resampling. Using the saved paired-unit order reproduces the reported seeded intervals; the initial outputs remain retained. No production result or source was changed.']
if RESULT['counts']['failed']:lines+=['','Failed checks:']+['- '+r['name'] for r in CHECKS if not r['passed']]
(BASE/'REPORT.md').write_text('\n'.join(lines)+'\n')
print(json.dumps({'status':RESULT['status'],'counts':RESULT['counts'],'decision':RESULT['decision'],'failures':[r for r in CHECKS if not r['passed']]}))
