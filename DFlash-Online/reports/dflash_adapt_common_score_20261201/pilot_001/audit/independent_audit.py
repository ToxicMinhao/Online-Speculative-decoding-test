"""Independent compact-evidence audit for the candidate-only common-score pilot.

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

ARMS = ('CURRENT', 'COMMON_SCORE')
COUNTS = ('output_tokens', 'verification_calls', 'accepted_draft_tokens',
          'native_accepted_draft_tokens', 'committed_progress')
TIMES = ('request_latency_s', 'native_generate_s', 'cache_maintenance_s', 'residual_s')
BUDGET = dict(physical_events=2, new_feedback=256, teacher_preparation=256,
              new_adam=256, new_presentations=512, readout_response_forwards_max=256,
              scored_generations=768, warmup_generations=24, serving_activations=12,
              qualification_adam=0, startup_response_forwards=2, startup_response_backwards=2)


class Audit:
    def __init__(self, root, reference_root=None):
        self.root = Path(root)
        self.reference_root = Path(reference_root) if reference_root else None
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
        label = str(path.relative_to(self.root)) if path.is_relative_to(self.root) else 'reference/'+str(path.relative_to(self.reference_root))
        self.files[label] = dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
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
        self.check(self.plan['base_commit'] == 'c1bfede1ad749388c3da082ad052bc156e585be3', 'PR73 publication base')
        if self.reference_root is None:
            self.reference_root = Path(self.plan['reference_root'])
        self.check(len(self.plan['execution_commit']) == 40, 'full execution revision recorded')
        self.check(set(self.plan['parents']) == {'COMMON_SCORE'}, 'one candidate training parent')
        self.check(not (self.root/'arms/CURRENT').exists(), 'no new CURRENT trajectory')
        reference = self.load(self.reference_root/'arms/CURRENT/STATUS.json')
        self.check((reference['status'],reference['events_completed'],reference['global_step'],reference['presentations']) == ('completed',6,768,1536), 'authentic retained CURRENT E6 counters')
        self.check(all(reference[k] == self.plan['endpoints']['CURRENT'][k] for k in ('checkpoint','recovery')), 'sealed retained CURRENT endpoints')
        self.check(self.load('sealed/J5.json') == self.load(self.reference_root/'sealed/J5.json')
                   and self.load('sealed/JOINT_INITIAL_HISTORY.json') == self.load(self.reference_root/'sealed/JOINT_INITIAL_HISTORY.json'), 'exact retained causal joint seed')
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
        for arm in ('COMMON_SCORE',):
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
                    self.allocation(obs,label+'/'+str(index))
                    for key in ('continuation_repair_budget','continuation_moved_weight','common_moved_mass_vs_beta',
                                'common_moved_mass_vs_joint_gated','common_moved_mass_vs_joint_soft'):
                        event_activity[key] += summary.get(key,0.)
                allocation.append(dict(arm=arm,event=event,**event_activity))
                totals.update(adam=receipt['optimizer_steps'],presentations=len(rows),feedback=len(ids))
            arms[arm] = dict(final_counters=[status['global_step'],status['presentations'],status['events_completed']],work=work)
        self.check(dict(totals) == dict(adam=256,presentations=512,feedback=256), 'total physical committed training')
        return dict(totals=dict(totals),arms=arms,allocation=allocation)

    def allocation(self, observation, label):
        """Reconstruct the mathematical coefficients without importing training code."""
        row = observation['common_allocation']
        arrays = {k:np.asarray(v,dtype=bool if k=='high' else np.float64) for k,v in row.items()}
        beta, high, score = (arrays[k] for k in ('beta','high','score'))
        candidate = arrays['common']
        self.check(beta.ndim == 1 and all(v.shape == beta.shape for v in arrays.values()), label+': compact coefficient shapes')
        self.check(all(np.isfinite(v).all() for v in arrays.values()) and np.all(beta>0)
                   and np.all((score>=0)&(score<=1)), label+': finite valid coefficients/scores')
        budget = beta.sum()
        self.check(np.isclose(budget,observation['continuation_repair']['continuation_repair_budget'],rtol=2e-6,atol=2e-7), label+': complete production budget')
        expected = beta*(.5+.5*budget*(1+score)/(budget+beta@score)) if len(beta) else beta
        self.check(np.allclose(candidate,expected,rtol=5e-6,atol=2e-7), label+': independent common formula')
        self.check(np.isclose(candidate.sum(),budget,rtol=2e-6,atol=2e-7)
                   and np.all(candidate>=.75*beta-(2e-7+5e-6*beta))
                   and np.all(candidate<=1.5*beta+(2e-7+5e-6*beta)), label+': conservation and common bounds')
        low_weight, high_weight = beta[~high].sum(), beta[high].sum()
        low_coefficient = 1-.5*high_weight/(low_weight+2*high_weight) if low_weight and high_weight else 1.
        high_coefficient = 1+.5*low_weight/(low_weight+2*high_weight) if low_weight and high_weight else 1.
        native = beta*np.where(high,high_coefficient,low_coefficient)
        gated = native.copy()
        centered = high.sum()>1 and high.sum()<len(beta) and not np.all(score[high]==score[high][0])
        if centered:
            mean = beta[high]@score[high]/high_weight
            c = .5*(1-high_weight/budget)/(1+high_weight/budget)
            gated[high] += min(c,.5-c)*beta[high]*(score[high]-mean)
        low_q, high_q = beta[~high]@score[~high], beta[high]@score[high]
        soft = gated.copy()
        if len(beta) and low_q>0:
            neutral = len(beta)==1 or (not high.any() and np.all(score==score[0]))
            soft = beta.copy()
            if not neutral:
                mean_g = (high_weight+low_q)/budget
                soft = beta*(.5+.5*(1+np.where(high,1.,score))/(1+mean_g))
                if high.sum()>1 and not np.all(score[high]==score[high][0]):
                    high_multiplier = .5+1/(1+mean_g)
                    soft[high] += min(high_multiplier-1,1.5-high_multiplier)*beta[high]*(score[high]-high_q/high_weight)
        for name, expected_view in (('native',native),('joint_gated',gated),('joint_soft',soft)):
            self.check(np.allclose(arrays[name],expected_view,rtol=5e-6,atol=2e-7), label+': independent '+name+' formula')
        for name in ('beta','native','joint_gated','joint_soft'):
            delta = candidate-arrays[name]
            self.check(np.isclose(np.abs(delta).sum()*.5,observation['continuation_repair']['common_moved_mass_vs_'+name],rtol=5e-6,atol=2e-7), label+': actual moved mass vs '+name)
        return arrays

    def predictors(self):
        seed = self.load('sealed/JOINT_INITIAL_HISTORY.json')
        j5 = self.load('sealed/J5.json')
        p0 = self.load('sealed/DISCOUNT_MODEL.json')
        self.check(seed['model'] == j5 and seed['version'] == 'J5', 'exact sealed J5 seed model')
        self.check([b['transition'] for b in seed['buckets']] == ['D0','D4'], 'J5 has no historical future transition')
        self.check(not seed['seed']['deployed_during_E4'], 'J5 not relabeled as historical E4 predictor')
        rows = [r for b in seed['buckets'] for r in b['rows']]
        self.check(Counter(r['role'] for r in rows) == Counter(HIGH=3200,LOW=6617), 'joint seed HIGH/LOW counts')
        summaries, previous_history, deployed, known_versions = [], seed, 'J5', {'J5'}
        for event in (5,6):
            base = f'arms/COMMON_SCORE/events/event_{event:03d}'
            state = self.load(base+'/STATE.json')
            publication = self.load(base+'/PREDICTOR_PUBLICATION.json')
            transition = self.load(base+'/TRANSITION.json')
            history, refresh = publication['history'], publication['refresh']
            expected = ['D0','D4']+[f'D{n}' for n in range(5,event+1)]
            self.check([b['transition'] for b in history['buckets']] == expected, 'cumulative completed history E'+str(event))
            self.check(history['buckets'][-1] == transition, 'own exact completed labels E'+str(event))
            self.check(state['predictor_version'] == publication['deployed_version'] == transition['predictor_version'] == deployed,
                       'fixed predictor used throughout E'+str(event))
            self.check(state['predictor_model'] == history['versions'][deployed], 'saved model matches used version E'+str(event))
            self.check(refresh['completed_event'] == event and refresh['for_event'] == event+1
                       and refresh['fit_history'] == expected and refresh['previous_version'] == deployed,
                       'causal refresh after E'+str(event))
            requested = 'J'+str(event+1)
            expected_version = requested if refresh['status'] == 'fitted' else deployed
            self.check(refresh['status'] in ('fitted','skipped') and refresh['requested_version'] == requested
                       and publication['next_version'] == refresh['version'] == history['version'] == expected_version,
                       'honest fitted/fallback version E'+str(event))
            known_versions.add(expected_version)
            self.check(set(history['versions']) == known_versions and history['model'] == history['versions'][expected_version],
                       'no future or undeployed predictor versions at E'+str(event))
            self.check(history['buckets'][:-1] == previous_history['buckets'], 'no eviction/rewrite at E'+str(event))
            for version,model in previous_history['versions'].items():
                self.check(history['versions'][version] == model, 'preserved predictor '+version)
            for version,model in history['versions'].items():
                self.check(all(model[k] == p0[k] for k in ('mean','scale','constant')), 'original fixed scaler '+version)
            for phase in ('before','after'):
                costs = transition['costs'][phase]
                self.check(costs['status'] == 'completed' and costs['event'] == event
                           and costs['phase'] == phase and costs['planned_response_reads'] == 64
                           and costs['work']['response_reads_completed'] == 64,
                           'complete 64-response '+phase+' readout E'+str(event))
                self.check(costs['work'].get('draft_forwards_completed',0) <= 64
                           and costs['unattempted_response_reads'] == costs['unattempted_response_forwards'] == 0,
                           'bounded complete '+phase+' readout E'+str(event))
            rows = transition['rows']
            self.check(all(r['role'] in ('HIGH','LOW') for r in rows), 'joint cohort contains only specified eligible roles')
            source_ids = {r['source_record_id'] for r in rows}
            own = self.load(f'arms/COMMON_SCORE/trainer/events/event_{event:03d}/RESULT.json')
            self.check(source_ids <= {row['record_id'] for row in own['features']}
                       and all((event-1)*128 <= row['source_index'] < event*128 for row in rows), 'labels bind to own feedback')
            self.check(len({(r['record_id'],r['anchor'],r['position']) for r in rows}) == len(rows), 'unique follower occurrences')
            for role in ('HIGH','LOW'):
                summaries.append(dict(event=event,role=role,rows=sum(r['role']==role for r in rows),deployed=deployed,next=expected_version))
            previous_history, deployed = history, expected_version
        return summaries

    def probe(self):
        import torch
        saved = self.load('FIRST_UPDATE_PROBE.json')
        self.check(saved['status'] in ('passed','unavailable') and saved['extra_optimizer_steps'] == 0, 'bounded first scheduled update')
        candidate = torch.load(self.root/'arms/COMMON_SCORE/trainer/FIRST_UPDATE_PROBE.pt',map_location='cpu',weights_only=False)
        self.check(candidate['parameter'] == 'layers.0.self_attn.k_proj.weight'
                   and candidate['observation'] == 'response_mean_pre_clip', 'candidate matrix and observation point')
        self.check(all(torch.isfinite(candidate[k]).all() for k in ('gradient','before','after')), 'finite candidate probe')
        self.check(len(candidate['inputs']) == len(candidate['responses']) == 2, 'two first-update observations')
        path = self.reference_root/'arms/CURRENT/trainer/FIRST_UPDATE_PROBE.pt'
        if not path.exists():
            self.check(saved['status'] == 'unavailable' and bool(saved['unavailable_reasons']), 'historical absence honestly reported')
            return saved
        baseline = torch.load(path,map_location='cpu',weights_only=False)
        def equal(a,b):
            if type(a) is not type(b): return False
            if isinstance(a,torch.Tensor): return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a,b)
            if isinstance(a,np.ndarray): return a.dtype == b.dtype and np.array_equal(a,b)
            if isinstance(a,dict): return a.keys() == b.keys() and all(equal(a[k],b[k]) for k in a)
            if isinstance(a,(tuple,list)): return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
            return a == b
        inputs=lambda r:[{k:v for k,v in row.items() if k!='record_id'} for row in r['inputs']]
        anchors=lambda r:[row['sampled_anchors'] for row in r['responses']]
        comparable=(candidate['parameter']==baseline['parameter'] and candidate['observation']==baseline['observation']
                    and equal(inputs(candidate),inputs(baseline)) and equal(anchors(candidate),anchors(baseline))
                    and equal(candidate['rng'],baseline['rng']) and torch.equal(candidate['before'],baseline['before'])
                    and all(torch.isfinite(baseline[k]).all() for k in ('gradient','before','after')))
        self.check(saved['status'] == ('passed' if comparable else 'unavailable'), 'historical comparability decision')
        if comparable:
            delta=candidate['gradient'].float()-baseline['gradient'].float()
            self.check(saved['gradient_changed_elements'] == int((candidate['gradient']!=baseline['gradient']).sum()), 'actual changed gradient entries')
            self.check(saved['bf16_endpoint_changed_elements'] == int((candidate['after']!=baseline['after']).sum()), 'actual changed endpoint entries')
            self.check(math.isclose(saved['gradient_difference_norm'],float(delta.norm()),rel_tol=1e-7,abs_tol=1e-9), 'actual gradient difference norm')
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
        accepted_point = sum(values['COMMON_SCORE']['native_accepted_draft_tokens'])/sum(values['COMMON_SCORE']['verification_calls']) - sum(values['CURRENT']['native_accepted_draft_tokens'])/sum(values['CURRENT']['verification_calls'])
        acceptance_difference = dict(value=float(accepted_point), ci95=np.percentile(
            accepted['COMMON_SCORE']-accepted['CURRENT'],[2.5,97.5],method='linear').tolist())
        delta = values['CURRENT']['verification_calls']-values['COMMON_SCORE']['verification_calls']
        totals = {arm:{key:float(v.sum()) for key,v in fields.items()} for arm,fields in values.items()}
        for arm in ARMS:
            totals[arm]['native_accepted_per_call'] = totals[arm]['native_accepted_draft_tokens']/totals[arm]['verification_calls']
        result = dict(totals=totals,repeat_totals=repeat_totals,metrics=metrics,acceptance_difference=acceptance_difference,
            wins=int((delta>0).sum()),regressions=int((delta<0).sum()),ties=int((delta==0).sum()),
            gross_calls_saved=int(np.maximum(delta,0).sum()),gross_calls_added=int(np.maximum(-delta,0).sum()),
            net_calls_saved=int(delta.sum()),bootstrap=dict(seed=20261201,draws=10000,unit='whole paired request',
                input_order=ids,draw_sha256=hashlib.sha256(draws.astype('<i8',copy=False).tobytes()).hexdigest()))
        reported = self.load('report/SERVING_SUMMARY.json')
        comparison = reported['contrasts']['COMMON_SCORE_vs_CURRENT']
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
    parser.add_argument('--reference-root')
    args = parser.parse_args()
    result = Audit(args.root,args.reference_root).run()
    Path(args.output).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({key:result[key] for key in ('status','assertions','failures','wall_s')}))
    raise SystemExit(0 if result['status'] == 'passed' else 1)


if __name__ == '__main__':
    main()
