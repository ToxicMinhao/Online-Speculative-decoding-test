"""Independent compact-evidence audit for the fixed CURRENT/JOINT pilot.

This script imports no experiment implementation or report reducer. It checks
saved JSON/JSONL records, recomputes serving statistics, and checks
the two bounded first-update tensor receipts on CPU. No model is instantiated.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np

ARMS = ('CURRENT', 'JOINT_SOFT')
COUNTS = ('output_tokens', 'verification_calls', 'accepted_draft_tokens',
          'native_accepted_draft_tokens', 'committed_progress')
TIMES = ('request_latency_s', 'native_generate_s', 'cache_maintenance_s', 'residual_s')
BUDGET = dict(physical_events=4, new_feedback=512, teacher_preparation=512,
              new_adam=512, new_presentations=1024, readout_response_forwards_max=512,
              scored_generations=768, warmup_generations=24, serving_activations=12,
              qualification_adam=0, startup_response_forwards=4, startup_response_backwards=4)


class Audit:
    def __init__(self, root):
        self.root = Path(root)
        self.checks = 0
        self.failures = []
        self.files = {}
        self.results = {}

    def check(self, condition, description):
        self.checks += 1
        if not condition:
            self.failures.append(description)

    def load(self, path, lines=False):
        path = Path(path)
        if not path.is_absolute():
            path = self.root/path
        data = path.read_bytes()
        self.files[str(path.relative_to(self.root))] = dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
        return [json.loads(line) for line in data.splitlines() if line.strip()] if lines else json.loads(data)

    def local(self, remote_path):
        return self.root/Path(remote_path).relative_to(self.plan['root'])

    def section(self, name, function):
        try:
            self.results[name] = function()
        except Exception as error:
            self.failures.append(name+': '+repr(error))

    def plan_check(self):
        self.plan = self.load('sealed/PLAN.json')
        self.check(self.plan['budgets'] == BUDGET, 'sealed work budget')
        self.check(self.plan['base_commit'] == '6ce55605963aa2ec2dcbf5af41f03fd5c0f39a1e', 'PR72 publication base')
        self.check(len(self.plan['execution_commit']) == 40, 'full execution revision recorded')
        self.check(set(self.plan['parents']) == set(ARMS), 'exact two-arm parent map')
        self.check(self.plan['parents']['CURRENT'] == self.plan['parents']['JOINT_SOFT'], 'same retained E4 state/export')
        self.check(self.plan['devices']['A'] != self.plan['devices']['B'], 'distinct physical training/preparation devices')
        self.check(self.plan['limits']['reserve_bytes'] == 400_000_000_000, '400 GB reserve unchanged')
        prepared = self.load('PREPARATION.json')
        self.check(prepared['status'] == 'passed' and prepared['parent_counters'] == [512,1024,4], 'E4 preparation passed')
        self.check(prepared['e4_refits'] == 0 and prepared['optimizer_steps'] == 0, 'no repeated bootstrap or qualification updates')
        self.check(prepared['cohort'] == dict(rows=3200,blocks=1350,responses=192), 'HIGH seed cohort')
        self.check(prepared['joint_seed_cohort'] == dict(rows=9817,blocks=4043,responses=192), 'expanded joint seed cohort')
        return dict(execution_commit=self.plan['execution_commit'], budget=BUDGET)

    def ledger(self, path):
        rows = self.load(path, lines=True)
        attempts, done, failed, reconciled = {}, set(), [], set()
        for row in rows:
            operation = row.get('operation')
            if row['state'] == 'attempted':
                self.check(operation not in attempts, path+': unique operation')
                attempts[operation] = row
            elif row['state'] == 'completed':
                self.check(operation not in done, path+': no duplicate completion')
                done.add(operation)
            elif row['state'] == 'failed':
                failed.append(row)
            elif row['state'] == 'reconciled':
                reconciled.add(operation)
        self.check(done <= attempts.keys(), path+': no completion without attempt')
        unresolved = set(attempts)-done-reconciled
        self.check(not unresolved, path+': no unresolved work')
        attempted, completed = Counter(), Counter()
        for operation, row in attempts.items():
            fields = {row['phase']+'.'+key:value for key,value in row['counts'].items()}
            attempted.update(fields)
            if operation in done:
                completed.update(fields)
        return dict(attempted=dict(attempted), completed=dict(completed), failures=failed,
                    reconciled=sorted(reconciled), unresolved=sorted(unresolved))

    def training(self):
        totals = Counter()
        arms, allocation = {}, []
        for arm in ARMS:
            base = 'arms/'+arm
            status = self.load(base+'/STATUS.json')
            self.check((status['status'],status['events_completed'],status['global_step'],status['presentations'])
                       == ('completed',6,768,1536), arm+': final event/counters')
            self.check({r['event'] for r in status['event_costs']} == {5,6}
                       and len(status['event_costs']) == 2, arm+': exactly two committed event costs')
            restore = self.load(base+'/trainer/RESUME_CHECK.json')
            self.check(restore['status'] == 'passed' and restore['exact_weights_optimizer_rng_counters_history'], arm+': exact own-state native restoration receipt')
            self.check(restore['extra_optimizer_steps'] == 0 and not restore['optimizer_reset'], arm+': no extra step or optimizer reset')
            self.check(status['final_state_check']['status'] == 'passed'
                       and status['final_state_check']['export_exact']
                       and status['final_state_check']['live_scientific_state_exact'], arm+': final native recovery/export receipt')
            work = self.ledger(base+'/WORK.jsonl')
            for key,value in dict(adam=256,presentation=512,response_forward=512,response_backward=512,
                                  feedback_generation=256,teacher_preparation=256).items():
                self.check(work['completed'].get('production.'+key,0) == value, arm+': completed '+key)
            for kind, count in (('response_forward',2),('response_backward',2),('adam',0)):
                self.check(work['completed'].get('startup.'+kind,0) == count, arm+': bounded startup '+kind)
            self.check(work['completed'].get('production.diagnostic_response_forward',0) <= 256,
                       arm+': bounded readout forwards')
            for event in (5,6):
                label = arm+'/E'+str(event)
                receipt = self.load(base+f'/trainer/events/event_{event:03d}/RESULT.json')
                state = self.load(base+f'/events/event_{event:03d}/STATE.json')
                self.check(state['phase'] == 'completed' and state['event'] == event and state['arm'] == arm, label+': committed phase')
                self.check((receipt['status'],receipt['optimizer_steps'],receipt['response_presentations'],
                            receipt['start_step'],receipt['end_step'])
                           == ('completed',128,256,(event-1)*128,event*128), label+': event budget')
                self.check(receipt['predictor_version'] == state['predictor_version'], label+': actual predictor snapshot')
                rows = receipt['records']; ids = [r['record_id'] for r in receipt['features']]
                self.check(len(ids) == len(set(ids)) == 128 and len(rows) == 256, label+': full feedback and presentations')
                self.check(Counter((r['record_id'],r['pass']) for r in rows)
                           == Counter((key,p) for key in ids for p in (0,1)), label+': every response once per pass')
                event_activity = Counter()
                for index,row in enumerate(rows):
                    stepped = index % 2 == 1
                    self.check(row['optimizer_stepped'] is stepped
                               and row['optimizer_step_after'] == (event-1)*128+(index+1)//2
                               and row['learning_rate'] == (3e-4 if stepped else None), label+': native accumulation/LR '+str(index))
                    obs = row['response_observation']
                    self.check(obs['record_id'] == row['record_id'] and obs['sampled_anchors'] == row['sampled_anchors'], label+': original observation binding '+str(index))
                    draws = row['sampled_anchors']
                    self.check(len(draws) == 1 and len(draws[0]['positions']) == 1
                               and 0 < len(draws[0]['positions'][0]) <= 512
                               and len(draws[0]['positions'][0]) == len(draws[0]['keep_mask'][0]), label+': anchor coverage '+str(index))
                    summary = obs['continuation_repair']
                    self.check(math.isfinite(obs['loss']) and all(math.isfinite(v) for v in summary.values()), label+': finite loss/allocation '+str(index))
                    native_budget = obs['sum_metrics']['kplus_W1']+obs['sum_metrics']['kplus_W2']
                    self.check(math.isclose(summary['continuation_repair_budget'],native_budget,rel_tol=2e-6,abs_tol=2e-7), label+': complete repair budget '+str(index))
                    for key in ('continuation_repair_budget','continuation_moved_weight','graded_coefficient_moved_mass',
                                'graded_low_net_mass','graded_low_increased','graded_low_decreased','graded_low_unchanged'):
                        event_activity[key] += summary.get(key,0.)
                allocation.append(dict(arm=arm,event=event,**event_activity))
                totals.update(adam=receipt['optimizer_steps'],presentations=len(rows),feedback=len(ids))
            arms[arm] = dict(final_counters=[status['global_step'],status['presentations'],status['events_completed']],work=work)
        self.check(dict(totals) == dict(adam=512,presentations=1024,feedback=512), 'total physical committed training')
        return dict(totals=dict(totals),arms=arms,allocation=allocation)

    def predictors(self):
        seed = self.load('sealed/JOINT_INITIAL_HISTORY.json')
        j5 = self.load('sealed/J5.json')
        p0 = self.load('sealed/DISCOUNT_MODEL.json')
        self.check(seed['model'] == j5 and seed['version'] == 'J5', 'exact sealed J5 seed model')
        self.check([b['transition'] for b in seed['buckets']] == ['D0','D4'], 'J5 has no historical future transition')
        self.check(not seed['seed']['deployed_during_E4'], 'J5 not relabeled as historical E4 predictor')
        seed_rows = [r for b in seed['buckets'] for r in b['rows']]
        self.check(Counter(r['role'] for r in seed_rows) == Counter(HIGH=3200,LOW=6617), 'joint seed HIGH/LOW counts')
        summaries = []
        for arm in ARMS:
            previous_history = None
            deployed = 'P5' if arm == 'CURRENT' else 'J5'
            known_versions = {'P0','P5'} if arm == 'CURRENT' else {'J5'}
            for event in (5,6):
                base = f'arms/{arm}/events/event_{event:03d}'
                state = self.load(base+'/STATE.json')
                publication = self.load(base+'/PREDICTOR_PUBLICATION.json')
                transition = self.load(base+'/TRANSITION.json')
                history, refresh = publication['history'], publication['refresh']
                expected = ['D0','D4']+[f'D{n}' for n in range(5,event+1)]
                self.check([b['transition'] for b in history['buckets']] == expected, arm+': cumulative completed history E'+str(event))
                self.check(history['buckets'][-1] == transition, arm+': own exact completed labels E'+str(event))
                self.check(state['predictor_version'] == publication['deployed_version'] == transition['predictor_version'] == deployed,
                           arm+': fixed predictor used throughout E'+str(event))
                self.check(state['predictor_model'] == history['versions'][deployed], arm+': saved model matches used version E'+str(event))
                self.check(refresh['completed_event'] == event and refresh['for_event'] == event+1
                           and refresh['fit_history'] == expected and refresh['previous_version'] == deployed,
                           arm+': causal refresh after E'+str(event))
                requested = ('P' if arm == 'CURRENT' else 'J')+str(event+1)
                expected_version = requested if refresh['status'] == 'fitted' else deployed
                self.check(refresh['status'] in ('fitted','skipped') and refresh['requested_version'] == requested
                           and publication['next_version'] == refresh['version'] == history['version'] == expected_version,
                           arm+': honest fitted/fallback version E'+str(event))
                known_versions.add(expected_version)
                self.check(set(history['versions']) == known_versions and history['model'] == history['versions'][expected_version],
                           arm+': no future or undeployed predictor versions at E'+str(event))
                if previous_history is not None:
                    self.check(history['buckets'][:-1] == previous_history['buckets'], arm+': no eviction/rewrite at E6')
                    for version,model in previous_history['versions'].items():
                        self.check(history['versions'][version] == model, arm+': preserved predictor '+version)
                elif arm == 'JOINT_SOFT':
                    self.check(history['buckets'][:2] == seed['buckets'] and history['versions']['J5'] == j5, 'JOINT exact original seed retained')
                else:
                    self.check(sum(len(b['rows']) for b in history['buckets'][:2]) == 3200, 'CURRENT HIGH-only seed count')
                for version,model in history['versions'].items():
                    self.check(all(model[k] == p0[k] for k in ('mean','scale','constant')), arm+': original fixed scaler '+version)
                for phase in ('before','after'):
                    costs = transition['costs'][phase]
                    self.check(costs['status'] == 'completed' and costs['event'] == event
                               and costs['phase'] == phase and costs['planned_response_reads'] == 64
                               and costs['work']['response_reads_completed'] == 64,
                               arm+': complete 64-response '+phase+' readout E'+str(event))
                    self.check(costs['work'].get('draft_forwards_completed',0) <= 64
                               and costs['unattempted_response_reads'] == costs['unattempted_response_forwards'] == 0,
                               arm+': bounded complete '+phase+' readout E'+str(event))
                rows = transition['rows']
                if arm == 'JOINT_SOFT':
                    self.check(all(r['role'] in ('HIGH','LOW') for r in rows), 'joint cohort contains only specified eligible roles')
                else:
                    self.check(all(r.get('role','HIGH') == 'HIGH' for r in rows), 'CURRENT retains HIGH-only cohort')
                source_ids = {r['source_record_id'] for r in rows}
                own_receipt = self.load(f'arms/{arm}/trainer/events/event_{event:03d}/RESULT.json')
                own_ids = {row['record_id'] for row in own_receipt['features']}
                self.check(source_ids <= own_ids and all((event-1)*128 <= row['source_index'] < event*128 for row in rows),
                           arm+': completed labels bind to own event feedback')
                self.check(len({(r['record_id'],r['anchor'],r['position']) for r in rows}) == len(rows), arm+': unique follower occurrences')
                for role in ('HIGH','LOW'):
                    count = sum(r.get('role','HIGH') == role for r in rows)
                    summaries.append(dict(arm=arm,event=event,role=role,rows=count,deployed=deployed,next=expected_version))
                previous_history, deployed = history, expected_version
        return summaries

    def probe(self):
        saved = self.load('FIRST_UPDATE_PROBE.json')
        self.check(saved['status'] == 'passed' and saved['extra_optimizer_steps'] == 0, 'first actual update probe passed')
        self.check(saved['parameter'] == 'layers.0.self_attn.k_proj.weight'
                   and saved['observation'] == 'response_mean_pre_clip', 'prespecified matrix and observation')
        self.check(saved['input_and_anchor_match'] and saved['rng_equal'] and saved['parent_matrix_equal'], 'first-update matched inputs/RNG/weights')
        # Only small probe tensors are loaded; this is not a model or checkpoint.
        import torch
        records = {arm:torch.load(self.root/f'arms/{arm}/trainer/FIRST_UPDATE_PROBE.pt',map_location='cpu',weights_only=False) for arm in ARMS}
        left,right = (records[a] for a in ARMS)
        def equal(a,b):
            if type(a) is not type(b):
                return False
            if isinstance(a,torch.Tensor):
                return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a,b)
            if isinstance(a,np.ndarray):
                return a.dtype == b.dtype and np.array_equal(a,b)
            if isinstance(a,dict):
                return a.keys() == b.keys() and all(equal(a[k],b[k]) for k in a)
            if isinstance(a,(tuple,list)):
                return len(a) == len(b) and all(equal(x,y) for x,y in zip(a,b))
            return a == b
        self.check(equal(left['rng'],right['rng']), 'recomputed exact first-update RNG equality')
        inputs = [[{k:v for k,v in row.items() if k != 'record_id'} for row in r['inputs']]
                  for r in records.values()]
        anchors = [[row['sampled_anchors'] for row in r['responses']] for r in records.values()]
        self.check(len(inputs[0]) == len(inputs[1]) == 2 and equal(*inputs), 'actual first-update input equality')
        self.check(len(anchors[0]) == len(anchors[1]) == 2 and equal(*anchors), 'actual first-update anchor equality')
        for key in ('gradient','before','after'):
            self.check(all(torch.isfinite(r[key]).all() for r in records.values()), 'finite probe '+key)
        self.check(torch.equal(left['before'],right['before']), 'actual initial probe tensors equal')
        for metric,key in (('gradient_changed_elements','gradient'),('bf16_endpoint_changed_elements','after')):
            self.check(saved[metric] == int((left[key] != right[key]).sum()), 'recomputed '+metric)
        delta = right['gradient'].float()-left['gradient'].float()
        self.check(math.isclose(saved['gradient_difference_norm'],float(delta.norm()),rel_tol=1e-7,abs_tol=1e-9), 'recomputed probe gradient difference')
        return saved

    def serving(self):
        status = self.load('evaluation/STATUS.json')
        self.check((status['status'],status['completed_valid'],status['invalid'],status['unknown'],status['unattempted'])
                   == ('completed',792,0,0,0), 'all 792 serving executions valid and complete')
        rows = self.load('evaluation/MEASUREMENTS.jsonl',lines=True)
        references = self.load('evaluation/REFERENCES.json')
        inputs = self.load('evaluation/INPUTS.json')
        protocol = self.load('evaluation/PROTOCOL.json')
        self.check(len(inputs['panel']) == 128 and len(inputs['warmup']) == 2, 'original panel and warmup counts')
        requests = {r['request_id']:r for r in inputs['panel']+inputs['warmup']}
        self.check(len(requests) == 130, 'panel and warmup identities disjoint')
        self.check(len(rows) == 792, 'exact returned generation count')
        self.check(len({r['physical_gpu_uuid'] for r in rows}) == 1
                   and rows[0]['physical_gpu_uuid'] == self.plan['devices']['A'], 'same prescribed physical serving card')
        groups, activations = defaultdict(list), defaultdict(list)
        for row in rows:
            arm, phase, key = row['method'],row['phase'],row['request_id']
            self.check(arm in ARMS and phase in ('scored','warmup') and row['valid_measurement'] is True and not row['errors'], 'valid allowed serving row')
            activations[row['activation']].append(row)
            groups[phase,arm,key].append(row)
            self.check(row['checkpoint_id'] == protocol['checkpoints'][arm], 'fixed final endpoint '+arm)
            raw = self.load(self.local(row['raw_path']))
            canonical = references['panel' if phase == 'scored' else 'warmup'][key]
            request = requests[key]
            for field in ('prompt_ids','response_ids','finish_reason','stop_token_ids','max_new_tokens'):
                self.check(raw[field] == canonical[field], 'exact canonical '+field)
            self.check(raw['prompt_ids'] == request['prompt_ids'] and raw['purpose'] == 'evaluation', 'correct input and evaluation role')
            trace = raw['metadata']['trace']
            self.check(row['verification_calls'] == len(trace), 'raw trace call count')
            self.check(row['native_accepted_draft_tokens'] == sum(b['native_accepted_draft_tokens'] for b in trace), 'raw native acceptance count')
            self.check(row['output_tokens'] == len(raw['response_ids']), 'raw output length')
            self.check(row['accepted_draft_tokens'] == raw['metadata']['accepted_draft_tokens'], 'raw stop-clipped acceptance')
            self.check(raw['checkpoint_id'] == row['checkpoint_id'] and raw['finish_reason'] == row['finish_reason'],
                       'raw endpoint/termination identity')
            self.check(raw['max_new_tokens'] == 2048 and 1 <= row['output_tokens'] <= 2048
                       and row['finish_reason'] in ('eos','length')
                       and (row['finish_reason'] != 'length' or row['output_tokens'] == 2048), 'fixed cap and termination')
            self.check(row['committed_progress'] == len(raw['response_ids'])-1
                       and row['native_accepted_draft_tokens'] == row['committed_progress']-row['verification_calls'], 'native progress identity')
            self.check(all(type(row[field]) is int and row[field] >= 0 for field in COUNTS), 'finite integer counts')
            self.check(row['accepted_draft_tokens'] <= row['committed_progress'], 'stop-clipped acceptance bound')
            self.check(row['native_generate_s'] <= row['request_latency_s'], 'native time within full-request time')
            self.check(row['request_latency_s'] == raw['metadata']['request_latency_s']
                       and row['native_generate_s'] == raw['metadata']['native_generate_s']
                       and row['cache_maintenance_s'] == raw['metadata']['capture']['cache_maintenance_s'], 'raw timing values')
            self.check(all(math.isfinite(row[field]) and row[field] >= 0 for field in TIMES[:3])
                       and row['request_latency_s'] > 0 and row['native_generate_s'] > 0, 'valid phase timings')
        self.check(set(activations) == set(range(12)), 'exact twelve activations')
        ordered_panel = [r['request_id'] for r in inputs['panel']]
        ordered_warmups = [r['request_id'] for r in inputs['warmup']]
        for activation, executed in activations.items():
            repeat,offset = divmod(activation,4); group,position = divmod(offset,2)
            arm = ARMS[((repeat+group)%2+position)%2]
            self.check(all((r['repeat'],r['group'],r['method']) == (repeat,group,arm) for r in executed), 'balanced activation '+str(activation))
            self.check([r['request_id'] for r in executed if r['phase'] == 'scored'] == ordered_panel[group*64:(group+1)*64], 'fixed panel order '+str(activation))
            self.check([r['request_id'] for r in executed if r['phase'] == 'warmup'] == ordered_warmups, 'exact two warmups '+str(activation))
        ids = sorted(ordered_panel)
        values = {arm:{key:[] for key in (*COUNTS,*TIMES)} for arm in ARMS}
        repeat_totals = {arm:{key:[0.,0.,0.] for key in TIMES} for arm in ARMS}
        for key in ids:
            outputs = []
            for arm in ARMS:
                records = sorted(groups['scored',arm,key],key=lambda r:r['repeat'])
                self.check([r['repeat'] for r in records] == [0,1,2], 'three distinct repeats '+arm+'/'+key)
                first = records[0]
                for name in (*COUNTS,'finish_reason','checkpoint_id','source_id'):
                    self.check(all(r[name] == first[name] for r in records), 'repeat consistency '+name)
                for name in COUNTS:
                    values[arm][name].append(first[name])
                for name in TIMES:
                    numbers = [(r['request_latency_s']-r['native_generate_s']-r['cache_maintenance_s'])
                               if name == 'residual_s' else r[name] for r in records]
                    values[arm][name].append(sum(numbers)/3)
                    repeat_totals[arm][name] = [x+y for x,y in zip(repeat_totals[arm][name],numbers)]
                outputs.append((first['output_tokens'],first['finish_reason'],first['source_id']))
            self.check(outputs[0] == outputs[1], 'paired output identity '+key)
        for arm in ARMS:
            for name in values[arm]:
                values[arm][name] = np.asarray(values[arm][name],dtype=np.float64)
        draws = np.random.Generator(np.random.PCG64(20261201)).integers(0,128,size=(10000,128))
        metrics = {}
        for name in (*TIMES,'verification_calls'):
            current,joint = (values[arm][name] for arm in ARMS)
            sign = -1 if name == 'verification_calls' else 1
            with np.errstate(divide='ignore',invalid='ignore'):
                samples = sign*100*(joint[draws].sum(1)/current[draws].sum(1)-1)
                point = sign*100*(joint.sum()/current.sum()-1)
            metrics[name] = dict(value=float(point) if np.isfinite(point) else None,
                ci95=np.percentile(samples,[2.5,97.5],method='linear').tolist() if np.isfinite(samples).all() else None)
        accepted = {arm:values[arm]['native_accepted_draft_tokens'][draws].sum(1)/values[arm]['verification_calls'][draws].sum(1)
                    for arm in ARMS}
        accepted_point = sum(values['JOINT_SOFT']['native_accepted_draft_tokens'])/sum(values['JOINT_SOFT']['verification_calls']) - sum(values['CURRENT']['native_accepted_draft_tokens'])/sum(values['CURRENT']['verification_calls'])
        acceptance_difference = dict(value=float(accepted_point), ci95=np.percentile(
            accepted['JOINT_SOFT']-accepted['CURRENT'],[2.5,97.5],method='linear').tolist())
        delta = values['CURRENT']['verification_calls']-values['JOINT_SOFT']['verification_calls']
        totals = {arm:{key:float(v.sum()) for key,v in fields.items()} for arm,fields in values.items()}
        for arm in ARMS:
            totals[arm]['native_accepted_per_call'] = totals[arm]['native_accepted_draft_tokens']/totals[arm]['verification_calls']
        result = dict(totals=totals,repeat_totals=repeat_totals,metrics=metrics,acceptance_difference=acceptance_difference,
            wins=int((delta>0).sum()),regressions=int((delta<0).sum()),ties=int((delta==0).sum()),
            gross_calls_saved=int(np.maximum(delta,0).sum()),gross_calls_added=int(np.maximum(-delta,0).sum()),
            net_calls_saved=int(delta.sum()),bootstrap=dict(seed=20261201,draws=10000,unit='whole paired request',
                input_order=ids,draw_sha256=hashlib.sha256(draws.astype('<i8',copy=False).tobytes()).hexdigest()))
        reported = self.load('report/SERVING_SUMMARY.json')
        comparison = reported['contrasts']['JOINT_SOFT_vs_CURRENT']
        self.check(result['bootstrap']['draw_sha256'] == reported['bootstrap']['draw_sha256'], 'independent bootstrap index identity')
        for name, estimate in metrics.items():
            output = 'verification_call_reduction_pct' if name == 'verification_calls' else name+'_degradation_pct'
            for field in ('value','ci95'):
                expected = comparison[output][field]
                self.check((estimate[field] is None and expected is None) or np.allclose(estimate[field],expected,rtol=1e-12,atol=1e-10), 'independent '+output+'/'+field)
        for field in ('value','ci95'):
            self.check(np.allclose(acceptance_difference[field],comparison['native_accepted_per_call_difference'][field],
                                  rtol=1e-12,atol=1e-10), 'independent acceptance difference '+field)
        for key in ('wins','regressions','ties','gross_calls_saved','gross_calls_added','net_calls_saved'):
            self.check(result[key] == comparison[key], 'independent '+key)
        for arm in ARMS:
            for key in TIMES:
                self.check(np.allclose(repeat_totals[arm][key],reported['totals'][arm]['repeat_totals'][key],rtol=1e-12,atol=1e-9),
                           'independent repeat timing '+arm+'/'+key)
            for key,value in totals[arm].items():
                self.check(math.isclose(value,reported['totals'][arm][key],rel_tol=1e-12,abs_tol=1e-9), 'independent total '+arm+'/'+key)
        work = self.ledger('SERVING_WORK.jsonl')
        expected = {'production.scored_generation':768,'production.warmup_generation':24,'production.activation':12}
        self.check(work['attempted'] == expected and work['completed'] == expected, 'serving ledger exact budget')
        result['work'] = work
        return result

    def run(self):
        started = time.perf_counter()
        self.section('plan',self.plan_check)
        for name in ('training','predictors','probe','serving'):
            self.section(name,getattr(self,name))
        return dict(status='passed' if not self.failures else 'failed', assertions=self.checks,
            failures=self.failures, sections=self.results, files=self.files,
            wall_s=time.perf_counter()-started, model_forwards=0, optimizer_steps=0, generations=0,
            scope='Independent compact-record arithmetic and receipts; no experiment reducer imported',
            limitations=['Same retained experiment and prescribed analysis; not an independent scientific replication.',
                        'Full model/optimizer tensors are not replayed; native exact-state claims rely on retained execution receipts.',
                        'The small first-update matrix is checked directly on CPU; unchanged entries do not prove whole-model equality.',
                        'Confidence intervals condition on these checkpoints and requests, not training seeds or feedback trajectories.'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',required=True)
    parser.add_argument('--output',required=True)
    args = parser.parse_args()
    result = Audit(args.root).run()
    Path(args.output).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({key:result[key] for key in ('status','assertions','failures','wall_s')}))
    raise SystemExit(0 if result['status'] == 'passed' else 1)


if __name__ == '__main__':
    main()
