"""Bounded final receipt arithmetic; imports no production analysis or model code."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path

EXECUTION = 'a3b6e3d771c50c5712f3c61adc23a2ab8f58436a'
SCOPE = ('Shared-context review of one inherited trajectory. Native tensor/RNG '
         'equality and full fitting-row preservation are receipt-backed; this '
         'helper does not independently re-open those private tensors/rows.')


def audit(received):
    received = Path(received)
    report = received/'report'
    base = received/'arms/CUMULATIVE'
    checks, notes = [], []

    def check(name, condition, actual=None):
        checks.append(dict(name=name, passed=bool(condition), actual=actual))

    def load(path, *, optional=False):
        if not path.is_file():
            if optional:
                notes.append('Optional receipt unavailable: '+str(path.relative_to(received)))
            else:
                check('Required file: '+str(path.relative_to(received)), False, 'missing')
            return None
        try:
            with path.open() as stream:
                return list(csv.DictReader(stream)) if path.suffix == '.csv' else json.load(stream)
        except Exception as error:
            check('Readable file: '+str(path.relative_to(received)), False, repr(error))
            return None

    def equal(name, actual, expected):
        check(name, actual == expected, dict(actual=actual, expected=expected))

    def close(name, actual, expected):
        check(name, math.isfinite(float(actual)) and math.isclose(float(actual),float(expected),
              rel_tol=1e-10,abs_tol=1e-7), dict(actual=actual, expected=expected))

    run = load(report/'RUN.json')
    if run:
        equal('Execution revision', run['execution_commit'], EXECUTION)
        equal('Run completed', run['status'], 'completed')
        equal('Inherited learning-rate horizon', run['original_training_horizon'], 7424)
    preparation = load(received/'PREPARATION.json')
    if preparation:
        equal('Preparation passed', preparation['status'], 'passed')
        equal('Authentic inherited boundary', preparation['parent_counters'], [512,1024,4])
        equal('Imported P5', preparation['inherited_predictor'], 'P5')
        equal('Original seed cohort receipt', preparation['cohort'], dict(rows=3200,blocks=1350,responses=192))
        for key in ('e4_refits','draft_forwards','teacher_forwards','backwards','optimizer_steps'):
            equal('Preparation zero work: '+key, preparation[key], 0)
        check('Full seed rows/P5 unchanged receipt',preparation['full_rows_unchanged'] and preparation['predictor_unchanged'])
    resumed = load(base/'trainer/RESUME_CHECK.json')
    if resumed:
        equal('Native restoration passed', resumed['status'], 'passed')
        equal('Historical events preserved', resumed['inherited_events'], 4)
        equal('Warm restoration performed no optimizer step', resumed['extra_optimizer_steps'], 0)
        check('Native exact restoration receipt', resumed['exact_weights_optimizer_rng_counters_history']
              and resumed['parent_history_unchanged'] and resumed['training_rng_restored']
              and not resumed['optimizer_reset'])
        equal('E4 snapshot predictor', resumed['inherited_event4_snapshot_predictor'], 'P0')
        equal('Imported next-event predictor', resumed['inherited_publication_predictor'], 'P5')
        if resumed['completed_event'] == 4:
            equal('Initial native restoration counters', [resumed['global_step'],resumed['presentations']], [512,1024])
            equal('Initial deployed predictor', resumed['predictor_version'], 'P5')
        else:
            notes.append('RESUME_CHECK records a later load; inspect preserved original restore receipt separately.')
    status = load(base/'STATUS.json')
    endpoints = load(report/'ENDPOINTS.json')
    if status:
        equal('Only candidate event costs', sorted(r['event'] for r in status['event_costs']), [5,6,7])
        equal('Completed candidate boundary',[status['status'],status['events_completed'],status['global_step'],status['presentations']],
              ['completed',7,896,1792])
        native = status['final_state_check']
        check('Native final-state/export receipt',native['status']=='passed' and native['export_exact']
              and native['live_scientific_state_exact'] and native['inherited_events']==4)
    if endpoints:
        equal('Single new endpoint',sorted(endpoints),['CUMULATIVE'])
        endpoint = endpoints['CUMULATIVE']
        equal('Endpoint counters',[endpoint['event'],endpoint['global_step'],endpoint['presentations']],[7,896,1792])
        for name in ('checkpoint','recovery'):
            check('Final E7 '+name,'/CUMULATIVE/trainer/events/event_007/' in endpoint[name],endpoint[name])
            if status:
                equal('Endpoint/status '+name,endpoint[name],status[name])

    accounting = load(report/'WORK_ACCOUNTING.json')
    if accounting:
        equal('New committed work',accounting['committed_new'],dict(adam=384,presentations=768,feedback=384))
        equal('Inherited boundary accounting',accounting['inherited_E4'],[512,1024,4])
        equal('Final cumulative accounting',accounting['final_cumulative'],[896,1792,7])
        equal('Matched response reads',accounting['new_readout_responses'],384)
        equal('No new comparator generations',accounting['new_comparator_generations'],0)
        equal('No new canonical generations',accounting['new_canonical_generations'],0)
        for key,value in dict(scored=384,warmups=12,activations=6,completed=396,valid=396).items():
            equal('Candidate serving '+key,accounting['new_serving'][key],value)
    ledger_path = base/'WORK.jsonl'
    if ledger_path.is_file():
        rows = [json.loads(line) for line in ledger_path.read_text().splitlines()]
        starts = [r for r in rows if r['state']=='attempted']
        finishes = Counter(r['operation'] for r in rows if r['state']=='completed')
        equal('Unique work attempts',len({r['operation'] for r in starts}),len(starts))
        equal('One completion per attempted operation',set(finishes.values()),{1})
        equal('No unfinished or foreign completion',set(finishes),{r['operation'] for r in starts})
        failures = [r for r in rows if r['state'] in ('failed','reconciled')]
        check('No failed/reconciled work needing review',not failures,failures)
        totals = Counter()
        for row in starts:
            totals.update({row['phase']+'.'+kind:value for kind,value in row['counts'].items()})
        for key,value in dict(adam=384,presentation=768,response_forward=768,response_backward=768,
                              feedback_generation=384,teacher_preparation=384).items():
            equal('Ledger production '+key,totals['production.'+key],value)
        equal('Startup Adam',totals['startup.adam'],0)
        equal('Startup forwards equal backwards',totals['startup.response_forward'],totals['startup.response_backward'])
        if status:
            equal('Two startup forwards per trainer load',totals['startup.response_forward'],2*(status['load_attempt']+1))
        if accounting:
            equal('Raw ledger/report counts',dict(totals),accounting['physical']['CUMULATIVE']['attempted'])
            equal('Raw completed/report counts',dict(totals),accounting['physical']['CUMULATIVE']['completed'])
            equal('Ledger/readout forward accounting',totals['production.diagnostic_response_forward'],accounting['new_readout_forwards'])
    else:
        check('Required compact WORK.jsonl',False,'missing')

    p0 = load(report/'P0.json')
    deployed = 'P5'
    for event in (5,6,7):
        state = load(base/'events'/f'event_{event:03d}'/'STATE.json')
        history = load(report/f'PREDICTOR_HISTORY_AFTER_{event:03d}.json')
        if state:
            equal(f'E{event} committed state',[state['event'],state['arm'],state['phase']],[event,'CUMULATIVE','completed'])
            equal(f'E{event} deployed predictor',state['predictor_version'],deployed)
            boundary = state['boundary']
            equal(f'E{event} boundary counters',[boundary['global_step'],boundary['presentations']],[event*128,event*256])
        if history:
            expected = ['D0']+[f'D{number}' for number in range(4,event+1)]
            equal(f'E{event} cumulative membership',[b['internal_id'] for b in history['history']],expected)
            equal(f'E{event} inherited bucket label',history['history'][0]['label'],'D_init')
            equal(f'E{event} deployed history predictor',history['deployed_version'],deployed)
            refresh = history['refresh']
            equal(f'E{event} fit history',refresh['fit_history'],['D_init',*expected[1:]])
            equal(f'E{event} refresh event',refresh['completed_event'],event)
            equal(f'E{event} forecast next event',refresh['for_event'],event+1)
            check(f'E{event} recorded fit disposition',refresh['status'] in ('fitted','skipped'),refresh['status'])
            next_version = f'P{event+1}' if refresh['status']=='fitted' else deployed
            equal(f'E{event} causal next predictor',history['next_version'],next_version)
            deployed = next_version
    for path in sorted(report.glob('P[0-9].json')):
        model = load(path)
        if model and p0:
            for key in ('mean','scale','constant'):
                equal(path.stem+' fixed '+key,model[key],p0[key])
    check('Inherited P5 snapshot retained',(report/'P5.json').is_file())

    event_rows = load(report/'EVENT_SUMMARY.csv')
    costs = load(report/'COST_TOTALS.json')
    reads = load(report/'READOUT_COSTS.json')
    if event_rows:
        equal('New event cost rows',[(r['arm'],int(r['event'])) for r in event_rows],
              [('CUMULATIVE',5),('CUMULATIVE',6),('CUMULATIVE',7)])
    if costs:
        equal('Inherited P5 fitting excluded',costs['inherited_P5_fit_new_seconds'],0.)
        equal('Inherited E4 Adam excluded',costs['inherited_E4_new_adam'],0)
        equal('Three new fit attempts',costs['new_fit_count'],3)
        equal('Zero costed startup Adam',costs['startup_adam'],0)
        if event_rows:
            for key in ('training_s','collection_s','teacher_preparation_s','feature_persistence_s',
                        'checkpoint_save_s','export_s','readout_before_s','readout_after_s','fit_s'):
                close('New-only cost sum '+key,costs[key],sum(float(row[key]) for row in event_rows))
        if reads:
            close('Matched readout cost sum',costs['readout_s'],sum(row['wall_s'] for row in reads))
            equal('Raw readout response count',sum(row['work']['response_reads_completed'] for row in reads),384)
    clock = load(received/'CLOCK.json')
    campaign = load(report/'CAMPAIGN_COSTS.json')
    if clock:
        processes = clock['processes']
        equal('Only candidate training and evaluation phases',[p['phase'] for p in processes],['training_CUMULATIVE','evaluation'])
        check('All phase processes completed successfully',all(p['exit_code']==0 and p['ended_epoch'] is not None for p in processes))
        if campaign:
            close('New campaign elapsed',campaign['elapsed_s'],max(p['ended_epoch'] for p in processes)-clock['first_model_load_epoch'])
            close('New campaign occupied-card seconds',campaign['occupied_card_s'],
                  sum((p['ended_epoch']-p['started_epoch'])*len(p['physical_gpus']) for p in processes))
    startup = sorted(base.glob('startup_*/EXACT_RESTORATION.json'))
    if not startup:
        notes.append('Detailed startup restoration receipt not received; zero Adam checked from work/cost receipts.')
    else:
        for path in startup:
            exact = load(path)
            receipt = load(path.parent/'RESULT.json')
            label = path.parent.name
            if exact:
                check(label+' native equality receipt',exact['exact_equal'])
                equal(label+' tensor differences',exact['tensor_differences'],[])
                equal(label+' metadata differences',exact['metadata_differences'],[])
                notes.append(label+': native receipt reports exact equality across '
                    +str(exact['compared_tensors'])+' tensors / '+str(exact['compared_coordinates'])
                    +' coordinates; no independent tensor recheck was performed.')
            if receipt:
                equal(label+' completed',receipt['status'],'completed')
                equal(label+' Adam steps',receipt['optimizer_steps'],0)
                equal(label+' completed work',receipt['work']['completed'],
                      dict(response_forwards=2,response_backwards=2,optimizer_steps=0))
                equal(label+' unknown work',receipt['work']['unknown'],
                      dict(response_forwards=0,response_backwards=0,optimizer_steps=0))
    # Convert diagnostic set payloads without altering their checked equality.
    return json.loads(json.dumps(dict(scope=SCOPE,received=str(received),execution=EXECUTION,
        passed=sum(row['passed'] for row in checks),failed=sum(not row['passed'] for row in checks),
        checks=checks,notes=notes),default=lambda value: sorted(value) if isinstance(value,set) else str(value)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--received',required=True,type=Path)
    parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    result = audit(args.received)
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'AUDIT.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    lines = ['# Cumulative training receipt audit','',SCOPE,'',
             f"Passed: {result['passed']}. Failed: {result['failed']}.",'']
    lines += ['- '+row['name']+': '+repr(row['actual']) for row in result['checks'] if not row['passed']]
    lines += ['','Limits and notes:','']+['- '+note for note in result['notes']]
    (args.output/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({key:result[key] for key in ('passed','failed','scope')}))
    raise SystemExit(bool(result['failed']))
