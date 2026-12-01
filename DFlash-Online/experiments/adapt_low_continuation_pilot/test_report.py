"""Fixed serving schedule, paired reductions, and original-forward accounting."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from experiments.repair_conditional_kl_pilot.test_evaluation import Backend, Ledger, inputs
from . import serving
from .report import (allocation_summary, diagnostic_tables, first_update_probe, outcome, predictive_metrics,
                     summarize_serving, write_report)


def serving_rows():
    rows = []
    for ordinal in range(2):
        for repeat in range(3):
            for arm,calls,factor in [('CURRENT',10,1.), ('JOINT_SOFT',9,.9)]:
                duration = (ordinal+1)*(repeat+1)*factor
                rows.append(dict(request_id=f'r{ordinal}',source_id=f'r{ordinal}',method=arm,phase='scored',
                    repeat=repeat,valid_measurement=True,errors=[],checkpoint_id=arm,physical_gpu_uuid='one-card',
                    output_tokens=101,committed_progress=100,verification_calls=calls,
                    native_accepted_draft_tokens=100-calls,accepted_draft_tokens=100-calls,finish_reason='eos',
                    request_latency_s=duration,native_generate_s=duration*.8,cache_maintenance_s=duration*.1))
    return rows


def execute(folder, backend):
    panel,warmups,references,warmrefs = inputs()
    ledger = Ledger()
    def activate(arm,checkpoint,slot):
        backend.checkpoint = checkpoint
        return backend, {}
    status = serving.execute(dict(execution_commit='fixture',devices={'A':'GPUa'},canonical_provenance={'source':'PR56'}),
        folder/'evaluation',panel,warmups,references,warmrefs,{'CURRENT':'current-e6','JOINT_SOFT':'joint-e6'},
        activate=activate,boundary=lambda entry:{'quiet':True},ledger=ledger)
    return status, ledger


class ServingTests(unittest.TestCase):
    def test_exact_schedule_and_budget(self):
        panel,*_ = inputs()
        schedule = serving.schedule(panel)
        summary = serving.schedule_summary(schedule)
        self.assertEqual((summary['activations'],summary['scored_generations'],summary['warmup_generations']), (12,768,24))
        self.assertEqual([r['method'] for r in schedule[:4]], ['CURRENT','JOINT_SOFT','JOINT_SOFT','CURRENT'])
        self.assertEqual(summary['first_position_requests_per_repeat'], {a:[64]*3 for a in serving.ARMS})
        schedule[0]['method']='JOINT_SOFT'
        with self.assertRaises(ValueError):
            serving.schedule_summary(schedule)

    def test_native_adapter_keeps_every_output_and_termination_check(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            status,ledger = execute(root,Backend())
            self.assertEqual(status['completed_valid'],792)
            self.assertEqual(ledger.counts,{'scored_generation':768,'warmup_generation':24})
            rows=[json.loads(line) for line in (root/'evaluation/MEASUREMENTS.jsonl').read_text().splitlines()]
            result=summarize_serving(rows)
            self.assertEqual(result['generation_accounting']['completed'],792)
            self.assertEqual(result['totals']['CURRENT']['output_tokens'],128)
            json.dumps(result,allow_nan=False)

    def test_failed_return_and_unknown_work_remain_separate(self):
        for unknown in (False,True):
            with self.subTest(unknown=unknown), tempfile.TemporaryDirectory() as folder:
                root=Path(folder)
                with self.assertRaises((ValueError,RuntimeError)):
                    execute(root, Backend(malformed=not unknown, transport_failure=unknown))
                status=json.loads((root/'evaluation/STATUS.json').read_text())
                self.assertEqual(status['unattempted'],791)
                self.assertEqual(status['unknown'],int(unknown))
                self.assertEqual(status['invalid'],int(not unknown))
                if not unknown:
                    self.assertEqual(len(list((root/'evaluation/raw').glob('*.json'))),1)

    def test_pair_means_counts_and_common_bootstrap(self):
        summary=summarize_serving(serving_rows(),expected_requests=2)
        current=summary['totals']['CURRENT']
        comparison=summary['contrasts']['JOINT_SOFT_vs_CURRENT']
        self.assertEqual(current['request_latency_s'],6.)
        self.assertEqual(current['repeat_totals']['request_latency_s'],[3.,6.,9.])
        self.assertEqual(current['verification_calls'],20.)
        self.assertAlmostEqual(comparison['request_latency_s_degradation_pct']['value'],-10.)
        self.assertAlmostEqual(comparison['verification_call_reduction_pct']['value'],10.)
        self.assertAlmostEqual(comparison['native_accepted_per_call_difference']['value'],91/9-90/10)
        self.assertEqual(summary['bootstrap']['seed'],20261201)
        self.assertTrue(summary['bootstrap']['shared_across_metrics'])

    def test_invalid_repeat_card_or_counter_cannot_enter_gains(self):
        for mutation in ('invalid','missing','count','card'):
            with self.subTest(mutation=mutation):
                rows=serving_rows()
                if mutation=='invalid':rows[0]['valid_measurement']=False
                elif mutation=='missing':rows.pop()
                elif mutation=='count':rows[0]['verification_calls']+=1
                else:rows[0]['physical_gpu_uuid']='other-card'
                with self.assertRaises(ValueError):summarize_serving(rows,expected_requests=2)

    def test_point_tolerance_is_not_interval_claim(self):
        summary=summarize_serving(serving_rows(),expected_requests=2)
        metric=summary['contrasts']['JOINT_SOFT_vs_CURRENT']['request_latency_s_degradation_pct']
        metric.update(value=.1,ci95=[-.1,.3])
        self.assertTrue(outcome(summary)['observed_within_plus_0_1_pct'])
        self.assertFalse(outcome(summary)['degradation_bound_supported'])
        metric['value']=.10000001
        self.assertFalse(outcome(summary)['observed_within_plus_0_1_pct'])
        self.assertEqual(outcome(summary)['recommendation'],'Keep current cumulative ADAPT')

    def test_incomplete_report_does_not_invent_endpoint(self):
        with tempfile.TemporaryDirectory() as folder:
            result=write_report(dict(root=folder,execution_commit='fixture'))
            self.assertEqual(result['status'],'incomplete')
            self.assertIsNone(json.loads((Path(folder)/'report/INCOMPLETE.json').read_text())['efficacy'])


class MechanismTests(unittest.TestCase):
    def test_training_movement_uses_all_repairs_and_no_recomputation_rows(self):
        base=dict(continuation_repair_budget=10.,continuation_moved_weight=.2,
            continuation_active_response=1.,continuation_high_count=2.,continuation_low_count=3.,loss=1.)
        current=allocation_summary([base,base])
        self.assertEqual(current['presentations'],2)
        self.assertAlmostEqual(current['moved_share'],.02)
        self.assertEqual(current['high_to_low_transfer'],0.)
        self.assertEqual(current['low_unchanged'],6.)
        joint=allocation_summary([dict(base,graded_low_net_mass=.03,graded_coefficient_moved_mass=.05,
            graded_low_increased=1.,graded_low_decreased=2.,graded_low_unchanged=0.,graded_all_low=0.)])
        self.assertAlmostEqual(joint['graded_vs_current_same_predictor_moved_share'],.005)
        self.assertEqual(joint['low_increased'],1.)

    def test_predictions_use_joint_labels_role_reference_and_response_weights(self):
        rows=[]
        for event,n in ((5,2),(6,3)):
            for r in range(n):
                for role in ('HIGH','LOW'):
                    for position in (3,4):
                        rows.append(dict(transition=f'D{event}',record_id=f'{event}-{r}',source_record_id=f'{event}-{r}',
                            source_index=event*100+r,event=event,role=role,anchor=10 if role=='HIGH' else 20,
                            position=position,target=1,joint_probability=.8,current_probability=.6 if role=='HIGH' else None,
                            constant_probability=.3))
        metrics,_=predictive_metrics(rows)
        pooled=[r for r in metrics if r['transition']=='POOLED']
        self.assertEqual(len(pooled),4)
        for item in pooled:
            self.assertEqual(item['eligible_responses'],5)
            self.assertEqual(item['eligible_followers'],10)
            self.assertEqual(item['bootstrap_seed'],20261201)
            self.assertGreater(item['improvement'],0.)
            self.assertEqual(item['reference'],'CURRENT' if item['role']=='HIGH' else 'PAST_LOW_CONSTANT')


    def test_completed_transition_schema_retains_versions_and_shared_outcomes(self):
        from experiments.tail_adapt_confirmation.runtime import write_json
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            for arm in serving.ARMS:
                for event in (5,6):
                    version=('P' if arm=='CURRENT' else 'J')+str(event)
                    follower=dict(role='HIGH',transition=f'D{event}',event=event,record_id=f'{event}-r',
                        source_record_id=f'{event}-r',source_index=event*128,anchor=1,position=3,
                        target=1,joint_probability=.8,current_probability=.7,constant_probability=.3)
                    block=dict(high=True,has_error=True,L=1,Y_full=2,useful_repair=True,
                        lost_prefix=0,beyond_K=1,crossed_next=True)
                    bucket=dict(status='completed',predictor_version=version,paired_blocks=[block],rows=[follower],
                        costs={phase:dict(wall_s=1.,work={'response_reads_completed':64,'draft_forwards_completed':64})
                               for phase in ('before','after')})
                    history=dict(buckets=[dict(transition='D0',cohort={'rows':3,'blocks':2,'responses':1}),
                        dict(transition='D4',cohort={'rows':4,'blocks':2,'responses':1})],versions={version:{}})
                    publication=dict(deployed_version=version,next_version=version[0]+str(event+1),
                        history=history,refresh=dict(status='fitted',fit_wall_s=.1))
                    base=root/'arms'/arm/'events'/f'event_{event:03d}'
                    write_json(base/'TRANSITION.json',bucket)
                    write_json(base/'PREDICTOR_PUBLICATION.json',publication)
            result=diagnostic_tables(root)
            self.assertEqual(len(result['publications']),4)
            self.assertEqual(len(result['predictors']),4)
            self.assertEqual(result['predictors'][0]['fitting_rows'],7)
            self.assertEqual(len(result['forecasts']),2)
            self.assertTrue(all(r['joint_probability']==.8 for r in result['forecasts']))
            self.assertEqual(sum(r['work']['response_reads_completed'] for r in result['readouts']),512)
            self.assertEqual(sum(r['repair_opportunities'] for r in result['prefixes']),4)

    def test_first_update_probe_preserves_differences_without_claiming_whole_model(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            record=dict(parameter='layers.0.self_attn.k_proj.weight',observation='response_mean_pre_clip',
                before=torch.ones(2,2,dtype=torch.bfloat16),after=torch.ones(2,2,dtype=torch.bfloat16),
                gradient=torch.ones(2,2,dtype=torch.bfloat16),rng={'cpu':torch.tensor([1,2],dtype=torch.uint8)},
                inputs=[dict(record_id='a',input_ids_sha256='same',loss_mask_sha256='same',input_shape=[1,16])]*2,
                responses=[dict(sampled_anchors=[1,2])]*2)
            for arm in serving.ARMS:
                directory=root/'arms'/arm/'trainer';directory.mkdir(parents=True)
                value=deepcopy(record)
                if arm=='JOINT_SOFT':
                    value['gradient'][0,0]=2.;value['after'][0,0]=2.
                    value['inputs']=[dict(r,record_id='different-arm-id') for r in value['inputs']]
                torch.save(value,directory/'FIRST_UPDATE_PROBE.pt')
            result=first_update_probe(root)
            self.assertEqual(result['status'],'passed')
            self.assertEqual(result['gradient_changed_elements'],1)
            self.assertEqual(result['bf16_endpoint_changed_elements'],1)
            self.assertTrue(result['rng_equal'])
            value['rng']['cpu'][0]=4
            torch.save(value,root/'arms/JOINT_SOFT/trainer/FIRST_UPDATE_PROBE.pt')
            with self.assertRaises(ValueError):first_update_probe(root)
            saved=json.loads((root/'FIRST_UPDATE_PROBE.json').read_text())
            self.assertEqual(saved['status'],'failed')
            self.assertIn('rng.cpu',saved['errors'])


class CompleteReportTests(unittest.TestCase):
    def test_actual_legacy_reducer_summary_and_complete_publication(self):
        from .test_objective import run_reducer
        from experiments.tail_adapt_confirmation.runtime import WorkLedger, write_json

        beta=torch.tensor([1.,.8,.6]);high=torch.tensor([True,False,True]);scores=torch.tensor([.2,.1,.6])
        summaries={}
        for arm in serving.ARMS:
            result=run_reducer(beta,high,scores,legacy=arm=='CURRENT')
            summaries[arm]={k:float(v) for k,v in result[2].items()}
            # PilotTrainer adds this observation-only denominator to CURRENT;
            # the original reducer and its differentiable path remain intact.
            summaries[arm]['continuation_repair_budget']=float(result[3]['kplus_W1']+result[3]['kplus_W2'])
        legacy=summaries['CURRENT']
        self.assertEqual(legacy['continuation_high_count'],2.)
        self.assertEqual(legacy['continuation_low_count'],1.)
        summary=allocation_summary([dict(legacy,loss=1.)])
        self.assertEqual(summary['low_unchanged'],1.)
        self.assertEqual(summary['high_to_low_transfer'],0.)
        self.assertGreater(summary['repair_budget'],0.)
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            panel,warmups,*_=inputs()
            write_json(root/'inputs.json',dict(evaluation_requests=panel,warmup_requests=warmups))
            execute(root,Backend())
            activation_path=root/'evaluation/ACTIVATIONS.jsonl'
            activations=[json.loads(line) for line in activation_path.read_text().splitlines()]
            for index,row in enumerate(activations):
                row.update(loading_s=2. if index==0 else 0.,
                    publication=dict(activation_s=.1,native_activation_s=.08))
            activation_path.write_text(''.join(json.dumps(r)+'\n' for r in activations))
            serving_work=WorkLedger(root/'SERVING_WORK.jsonl')
            serving_work.call(dict(scored_generation=768,warmup_generation=24,activation=12),'fixture',lambda:None)
            for arm in serving.ARMS:
                base=root/'arms'/arm
                work=WorkLedger(base/'WORK.jsonl')
                work.call(dict(adam=256,presentation=512,response_forward=512,response_backward=512,
                    feedback_generation=256,teacher_preparation=256),'fixture',lambda:None)
                work.phase='startup'
                work.call(dict(response_forward=2,response_backward=2),'fixture',lambda:None)
                costs=[]
                for event in (5,6):
                    version=('P' if arm=='CURRENT' else 'J')+str(event)
                    identifiers=[f'{arm}-{event}-{i}' for i in range(128)]
                    records=[]
                    for pass_index in (0,1):
                        for index,key in enumerate(identifiers):
                            ordinal=pass_index*128+index
                            records.append(dict(record_id=key,pass_index=pass_index,
                                **{'pass':pass_index},optimizer_step_after=(event-1)*128+(ordinal+1)//2,
                                response_observation=dict(record_id=key,loss=1.,continuation_repair=summaries[arm])))
                    write_json(base/'trainer/events'/f'event_{event:03d}'/'RESULT.json',dict(status='completed',
                        optimizer_steps=128,response_presentations=256,start_step=(event-1)*128,end_step=event*128,
                        features=[dict(record_id=key) for key in identifiers],records=records))
                    costs.append(dict(event=event,predictor_version=version,training=dict(training_s=10.,
                        checkpoint_save_s=.2,export_s=.3,peak_memory_bytes=12345),collection_s=2.,teacher_preparation_s=1.,
                        feature_persistence_s=.5,readout_before=1.,readout_after=1.,refresh={'fit_wall_s':.1}))
                    followers=[dict(role=role,transition=f'D{event}',event=event,record_id=f'{event}-r',
                        source_record_id=f'{event}-r',source_index=event*128,anchor=i,position=3,target=1,
                        joint_probability=.8,current_probability=.7 if role=='HIGH' else None,constant_probability=.3)
                        for i,role in enumerate(('HIGH','LOW'))]
                    if arm=='CURRENT':
                        followers=[dict(event=event,record_id=f'{event}-r',source_index=event*128,anchor=1,
                            position=3,target=1,rho_P0=.5,rho_ONLINE=.7)]
                    block=dict(high=True,has_error=True,L=1,Y_full=2,useful_repair=True,
                        lost_prefix=0,beyond_K=1,crossed_next=True)
                    bucket=dict(status='completed',event=event,predictor_version=version,paired_blocks=[block],rows=followers,
                        costs={phase:dict(wall_s=1.,work={'response_reads_completed':64,'draft_forwards_completed':64})
                               for phase in ('before','after')})
                    history=dict(buckets=[dict(transition='D0',cohort={'rows':3,'blocks':2,'responses':1}),
                        dict(transition='D4',cohort={'rows':4,'blocks':2,'responses':1})],versions={version:{}})
                    publication=dict(event=event,deployed_version=version,next_version=version[0]+str(event+1),
                        history=history,refresh=dict(status='fitted',fit_wall_s=.1))
                    event_dir=base/'events'/f'event_{event:03d}'
                    write_json(event_dir/'TRANSITION.json',bucket)
                    write_json(event_dir/'PREDICTOR_PUBLICATION.json',publication)
                write_json(base/'STATUS.json',dict(status='completed',events_completed=6,global_step=768,
                    presentations=1536,checkpoint=str(base/'export'),recovery=str(base/'state.pt'),
                    final_state_check={'status':'passed'},worker_wall_s=40.,backend_loading_s=3.,trainer_loading_s=4.,
                    event_costs=costs,startup={'response_forwards':2,'backwards':2,'adam':0}))
                probe=dict(arm=arm,parameter='layers.0.self_attn.k_proj.weight',observation='response_mean_pre_clip',
                    before=torch.ones(2,2,dtype=torch.bfloat16),after=torch.ones(2,2,dtype=torch.bfloat16),
                    gradient=torch.ones(2,2,dtype=torch.bfloat16),rng={'cpu':torch.tensor([1,2],dtype=torch.uint8)},
                    inputs=[dict(record_id=arm,input_ids_sha256='same',loss_mask_sha256='same',input_shape=[1,16])]*2,
                    responses=[dict(sampled_anchors=[1,2])]*2)
                torch.save(probe,base/'trainer/FIRST_UPDATE_PROBE.pt')
            write_json(root/'CLOCK.json',dict(first_model_load_epoch=0.,processes=[
                dict(started_epoch=0.,ended_epoch=10.,physical_gpus=['A','B']),
                dict(started_epoch=10.,ended_epoch=20.,physical_gpus=['A','B']),
                dict(started_epoch=20.,ended_epoch=30.,physical_gpus=['A'])]))
            result=write_report(dict(root=str(root),execution_commit='cpu-fixture',
                evaluation_inputs=str(root/'inputs.json'),serving={'block_size':16}))
            self.assertEqual(result['status'],'completed')
            report=root/'report'
            for name in ('REPORT.md','SERVING_SUMMARY.json','PER_REQUEST.csv','ALL_REPEATS.csv','EVENT_SUMMARY.csv',
                'PREDICTIVE_METRICS.csv','ALLOCATION_ACTIVITY.csv','FIRST_UPDATE_PROBE.json','PREDICTOR_EVENTS.csv',
                'COSTS.json','ENDPOINTS.json','RUN.json'):
                self.assertTrue((report/name).is_file(),name)
            published=json.loads((report/'COSTS.json').read_text())
            self.assertEqual(published['serving_overhead']['backend_loading_s'],2.)
            self.assertAlmostEqual(published['serving_overhead']['checkpoint_activation_s'],1.2)
            self.assertEqual(published['CURRENT']['events'][0]['training']['peak_memory_bytes'],12345)
            self.assertEqual(published['totals']['JOINT_SOFT']['training_s'],20.)
            self.assertEqual(json.loads((report/'WORK_ACCOUNTING.json').read_text())['committed_new'],
                dict(adam=512,presentations=1024,feedback=512))


if __name__=='__main__':
    unittest.main()
