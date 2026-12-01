"""Candidate-only accounting, external endpoint serving and paired report checks."""
from copy import deepcopy
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from experiments.adapt_low_continuation_pilot.test_report import serving_rows
from experiments.repair_conditional_kl_pilot.test_evaluation import Backend,Ledger,inputs
from experiments.tail_adapt_confirmation.runtime import WorkLedger,write_json
from . import report as R,serving as S


def execute(root,backend):
    panel,warmups,canonicals,warmcanonicals=inputs()
    ledger=Ledger()
    def activate(arm,checkpoint,slot):
        backend.checkpoint=checkpoint
        return backend,{}
    result=S.execute(dict(execution_commit='fixture',devices={'A':'GPUa'},canonical_provenance={'source':'PR56'}),
        root/'evaluation',panel,warmups,canonicals,warmcanonicals,{'CURRENT':'retained-current','COMMON_SCORE':'new-candidate'},
        activate=activate,boundary=lambda slot:{'quiet':True},ledger=ledger)
    return result,ledger


def observation(record='r'):
    return dict(record_id=record,loss=1.,continuation_repair=dict(continuation_repair_budget=2.,
        continuation_moved_weight=.3,continuation_active_response=1.,continuation_high_count=1.,continuation_low_count=1.),
        common_allocation=dict(beta=[1.,1.],score=[0.,.5],high=[True,False],common=[.9,1.1],
                               native=[1.2,.8],joint_gated=[1.1,.9],joint_soft=[1.15,.85]))


def probe_record(arm):
    return dict(arm=arm,parameter='layers.0.self_attn.k_proj.weight',observation='response_mean_pre_clip',
        before=torch.ones(2,2,dtype=torch.bfloat16),after=torch.ones(2,2,dtype=torch.bfloat16),
        gradient=torch.ones(2,2,dtype=torch.bfloat16),rng={'cpu':torch.tensor([1,2],dtype=torch.uint8)},
        inputs=[dict(record_id=arm,input_ids_sha256='same',loss_mask_sha256='same',input_shape=[1,16])]*2,
        responses=[dict(sampled_anchors=[1,2])]*2)


def fixture(root,reference):
    panel,warmups,*_=inputs()
    write_json(root/'inputs.json',dict(evaluation_requests=panel,warmup_requests=warmups))
    execute(root,Backend())
    activation_path=root/'evaluation/ACTIVATIONS.jsonl'
    activations=[json.loads(line) for line in activation_path.read_text().splitlines()]
    for row in activations:
        row.update(loading_s=1.,publication=dict(activation_s=.1,native_activation_s=.08))
    activation_path.write_text(''.join(json.dumps(row)+'\n' for row in activations))
    WorkLedger(root/'SERVING_WORK.jsonl').call(dict(scored_generation=768,warmup_generation=24,activation=12),'fixture',lambda:None)
    base=root/'arms/COMMON_SCORE'
    work=WorkLedger(base/'WORK.jsonl')
    work.call(dict(adam=256,presentation=512,response_forward=512,response_backward=512,
                   feedback_generation=256,teacher_preparation=256),'fixture',lambda:None)
    work.phase='startup';work.call(dict(response_forward=2,response_backward=2),'fixture',lambda:None)
    costs=[]
    for event in (5,6):
        ids=[f'event{event}-r{i}' for i in range(128)]
        rows=[]
        for pass_index in (0,1):
            for index,record in enumerate(ids):
                rows.append(dict(record_id=record,**{'pass':pass_index},
                    optimizer_step_after=(event-1)*128+(pass_index*128+index+1)//2,response_observation=observation(record)))
        write_json(base/'trainer/events'/f'event_{event:03d}'/'RESULT.json',dict(status='completed',optimizer_steps=128,
            response_presentations=256,start_step=(event-1)*128,end_step=event*128,features=[{'record_id':r} for r in ids],records=rows))
        costs.append(dict(event=event,predictor_version=f'J{event}',training=dict(training_s=10.,checkpoint_save_s=.2,
            export_s=.3,peak_memory_bytes=12345),collection_s=2.,teacher_preparation_s=1.,feature_persistence_s=.5,
            readout_before=1.,readout_after=1.,refresh={'fit_wall_s':.1}))
        followers=[dict(role=role,transition=f'D{event}',event=event,record_id=f'{event}-r',source_record_id=f'{event}-r',
            source_index=event*128,anchor=i,position=3,target=1,joint_probability=.8,
            current_probability=.7 if role=='HIGH' else None,constant_probability=.3) for i,role in enumerate(('HIGH','LOW'))]
        block=dict(high=True,has_error=True,L=1,Y_full=2,useful_repair=True,lost_prefix=0,beyond_K=1,crossed_next=True)
        bucket=dict(status='completed',event=event,predictor_version=f'J{event}',paired_blocks=[block],rows=followers,
            costs={phase:dict(wall_s=1.,work=dict(response_reads_completed=64,draft_forwards_completed=64)) for phase in ('before','after')})
        history=dict(buckets=[dict(transition=name,cohort=dict(rows=4,blocks=2,responses=1))
            for name in ['D0','D4']+[f'D{e}' for e in range(5,event+1)]],versions={f'J{event}':{}})
        publication=dict(event=event,deployed_version=f'J{event}',next_version=f'J{event+1}',history=history,
                         refresh=dict(status='fitted',fit_wall_s=.1))
        write_json(base/'events'/f'event_{event:03d}'/'TRANSITION.json',bucket)
        write_json(base/'events'/f'event_{event:03d}'/'PREDICTOR_PUBLICATION.json',publication)
    status=dict(status='completed',events_completed=6,global_step=768,presentations=1536,checkpoint=str(base/'export'),
        recovery=str(base/'state.pt'),final_state_check={'status':'passed'},worker_wall_s=40.,backend_loading_s=3.,
        trainer_loading_s=4.,event_costs=costs,startup=dict(response_forwards=2,backwards=2,adam=0))
    write_json(base/'STATUS.json',status)
    old=deepcopy(status);old.update(checkpoint=str(reference/'retained-export'),recovery=str(reference/'retained-state.pt'))
    write_json(reference/'arms/CURRENT/STATUS.json',old)
    torch.save(probe_record('COMMON_SCORE'),base/'trainer/FIRST_UPDATE_PROBE.pt')
    (reference/'arms/CURRENT/trainer').mkdir(parents=True)
    torch.save(probe_record('CURRENT'),reference/'arms/CURRENT/trainer/FIRST_UPDATE_PROBE.pt')
    write_json(root/'CLOCK.json',dict(first_model_load_epoch=0.,processes=[
        dict(started_epoch=0.,ended_epoch=10.,physical_gpus=['A','B']),dict(started_epoch=10.,ended_epoch=20.,physical_gpus=['A'])]))
    write_json(root/'cpu_replay/REPLAY.json',dict(status='completed'))
    (reference/'report').mkdir(parents=True)
    R.table(reference/'report/PER_REQUEST.csv',[dict(request_ordinal=i,CURRENT_verification_calls=0,JOINT_SOFT_verification_calls=0) for i in range(128)])
    return dict(root=str(root),reference_root=str(reference),shared_root='retained-shared-E4',execution_commit='fixture',
        evaluation_inputs=str(root/'inputs.json'),serving={'block_size':16},
        endpoints={a:dict(event=6,checkpoint=s['checkpoint'],recovery=s['recovery']) for a,s in [('CURRENT',old),('COMMON_SCORE',status)]})


class ServingTests(unittest.TestCase):
    def test_schedule_labels_balance_and_native_failure_evidence(self):
        panel,*_=inputs();entries=S.schedule(panel);summary=S.schedule_summary(entries)
        self.assertEqual((summary['activations'],summary['scored_generations'],summary['warmup_generations']),(12,768,24))
        self.assertEqual([r['method'] for r in entries[:4]],['CURRENT','COMMON_SCORE','COMMON_SCORE','CURRENT'])
        self.assertEqual(summary['first_position_requests_per_repeat'],{a:[64]*3 for a in S.ARMS})
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            result,ledger=execute(root,Backend())
            self.assertEqual(result['completed_valid'],792)
            self.assertEqual(ledger.counts,dict(scored_generation=768,warmup_generation=24))
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            with self.assertRaises(ValueError):execute(root,Backend(malformed=True))
            state=R.read(root/'evaluation/STATUS.json')
            self.assertEqual((state['invalid'],state['unattempted']),(1,791))
            self.assertEqual(len(list((root/'evaluation/raw').glob('*.json'))),1)

    def test_fresh_pair_arithmetic_and_point_decision(self):
        rows=[dict(r,method='COMMON_SCORE' if r['method']=='JOINT_SOFT' else r['method']) for r in serving_rows()]
        result=R.summarize_serving(rows,expected_requests=2)
        self.assertEqual(set(result['totals']),set(S.ARMS))
        comparison=result['contrasts']['COMMON_SCORE_vs_CURRENT']
        self.assertAlmostEqual(comparison['request_latency_s_degradation_pct']['value'],-10.)
        self.assertAlmostEqual(comparison['verification_call_reduction_pct']['value'],10.)
        self.assertEqual(R.outcome(result)['recommendation'],'Keep provisionally')
        comparison['request_latency_s_degradation_pct']=dict(value=.10001,ci95=[-.2,.3])
        self.assertEqual(R.outcome(result)['recommendation'],'Retain CURRENT')
        comparison['request_latency_s_degradation_pct']=dict(value=.09,ci95=[-.2,.3])
        self.assertFalse(R.outcome(result)['degradation_bound_supported'])


class ReportTests(unittest.TestCase):
    def test_true_pooled_ratios_and_signed_role_movement(self):
        result=R.allocation_summary([observation(),observation()])
        self.assertEqual(result['repair_budget'],4.)
        self.assertAlmostEqual(result['movements']['beta']['moved_share'],.05)
        self.assertAlmostEqual(result['movements']['native']['low_mass_change'],.6)
        self.assertAlmostEqual(result['roles']['HIGH']['coefficient_ratio']['mean'],.9)
        self.assertEqual(result['pools']['low_over_high_ratio_crossover'],2)
        bad=observation();bad['common_allocation']['common']=[1.2,1.1]
        with self.assertRaises(ValueError):R.allocation_summary([bad])

    def test_optional_probe_never_runs_replacement_baseline_steps(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)/'new';old=Path(folder)/'old'
            path=root/'arms/COMMON_SCORE/trainer';path.mkdir(parents=True)
            torch.save(probe_record('COMMON_SCORE'),path/'FIRST_UPDATE_PROBE.pt')
            plan=dict(root=str(root),reference_root=str(old))
            self.assertEqual(R.first_update_probe(plan)['status'],'unavailable')
            oldpath=old/'arms/CURRENT/trainer';oldpath.mkdir(parents=True)
            baseline=probe_record('CURRENT');torch.save(baseline,oldpath/'FIRST_UPDATE_PROBE.pt')
            self.assertEqual(R.first_update_probe(plan)['status'],'passed')
            baseline['rng']['cpu'][0]=9;torch.save(baseline,oldpath/'FIRST_UPDATE_PROBE.pt')
            self.assertEqual(R.first_update_probe(plan)['status'],'unavailable')
            self.assertEqual(R.read(root/'FIRST_UPDATE_PROBE.json')['extra_optimizer_steps'],0)
            bad=probe_record('COMMON_SCORE');bad['gradient'][0,0]=float('nan');torch.save(bad,path/'FIRST_UPDATE_PROBE.pt')
            with self.assertRaises(ValueError):R.first_update_probe(plan)
            self.assertEqual(R.read(root/'FIRST_UPDATE_PROBE.json')['status'],'failed')

    def test_candidate_only_full_publication_and_external_reference(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)/'new';old=Path(folder)/'old'
            plan=fixture(root,old)
            result=R.write_report(plan)
            self.assertEqual(result['status'],'completed')
            self.assertFalse((root/'arms/CURRENT').exists())
            out=root/'report'
            accounting=R.read(out/'WORK_ACCOUNTING.json')
            self.assertEqual(accounting['committed_new'],dict(adam=256,presentations=512,feedback=256))
            self.assertEqual(accounting['baseline_new_adam'],0)
            self.assertEqual(accounting['diagnostic_forwards'],256)
            self.assertEqual(R.read(out/'ENDPOINTS.json')['CURRENT']['checkpoint'],str(old/'retained-export'))
            costs=R.read(out/'COSTS.json')
            self.assertEqual(costs['candidate_totals']['training_s'],20.)
            self.assertEqual(costs['COMMON_SCORE']['events'][0]['training']['peak_memory_bytes'],12345)
            self.assertEqual(len(costs['serving_overhead']['activations']),12)
            self.assertEqual(R.read(out/'HISTORICAL_COUNT_CONTEXT.json')['status'],'matched')
            for name in ('REPORT.md','SERVING_SUMMARY.json','PER_REQUEST.csv','ALL_REPEATS.csv','EVENT_SUMMARY.csv',
                'PREDICTIVE_METRICS.csv','ALLOCATION_ACTIVITY.csv','FIRST_UPDATE_PROBE.json','PREDICTOR_EVENTS.csv',
                'COSTS.json','ENDPOINTS.json','RUN.json','cpu_replay/REPLAY.json'):
                self.assertTrue((out/name).is_file(),name)
            self.assertTrue(all(r['arm']=='COMMON_SCORE' for r in R.diagnostic_tables(plan)['prefixes']))
            with (old/'report/PER_REQUEST.csv').open(newline='') as stream:previous=list(csv.DictReader(stream))
            previous[0]['CURRENT_verification_calls']=1
            R.table(old/'report/PER_REQUEST.csv',previous)
            paired=R.summarize_serving([json.loads(s) for s in (root/'evaluation/MEASUREMENTS.jsonl').read_text().splitlines()])
            context=R.historical_counts(plan,paired,{r['request_id']:i for i,r in enumerate(inputs()[0])})
            self.assertEqual(context['status'],'differences_preserved')
            self.assertEqual(context['current_count_differences'][0]['historical_current'],1)


if __name__=='__main__':unittest.main()
