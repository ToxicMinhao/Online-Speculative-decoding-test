"""Synthetic full-budget receipts exercise report plumbing without model work."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiments.tail_adapt_confirmation.runtime import WorkLedger, write_json
from . import report as R
from .analysis import summarize_serving
from .test_analysis import rows_for


def observation(record, arm):
    result = dict(record_id=record, loss=.2, continuation_repair=dict(continuation_repair_budget=2.,
        continuation_moved_weight=.2, continuation_active_response=1., continuation_high_count=1., continuation_low_count=1.))
    if arm == 'CURRENT':
        result['allocation'] = dict(beta=[1., 1.], scores=[.2, .5], high=[True, False], native=[1.2, .8], candidate=[1.2, .8])
    else:
        result['common_allocation'] = dict(beta=[1., 1.], score=[0., .5], high=[True, False], common=[.9, 1.1],
            native=[1.2, .8], joint_gated=[1.1, .9], joint_soft=[1.15, .85])
    return result


def fixture(root):
    methods = ['CURRENT', 'COMMON_SCORE', 'F']
    rows = rows_for(methods)
    # This test substitutes a two-request serving summary only; all104 event
    # receipts and the prescribed accounting are real synthetic complete inputs.
    summary = summarize_serving(rows, methods, expected_requests=2)
    summary['generation_accounting'] = dict(scored=9216, warmups=72, activations=36, completed=9288, valid=9288)
    panel = [dict(request_id=f'r{i}') for i in range(2)]
    write_json(root/'inputs.json', dict(evaluation_requests=panel, warmup_requests=[]))
    write_json(root/'schedule.json', [{}]*36)
    write_json(root/'evaluation/STATUS.json', dict(status='completed', completed_valid=len(rows), invalid=0, unknown=0, unattempted=0, wall_s=2.))
    for row in rows: row.update(activation=0, group=0)
    (root/'evaluation/MEASUREMENTS.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    (root/'evaluation/ACTIVATIONS.jsonl').write_text(''.join(json.dumps(dict(loading_s=1., publication={'activation_s':.1},activation=i))+'\n' for i in range(36)))
    write_json(root/'evaluation/EXPORTS_UNCHANGED.json', {arm:dict(bytes=1,sha256='fixture') for arm in methods})
    write_json(root/'canonicals/STATUS.json', dict(status='completed', completed=1024, pending=None, invalid=0, unknown=0, unattempted=0))
    WorkLedger(root/'SERVING_WORK.jsonl').call(dict(canonical_generation=1024, scored_generation=9216, warmup_generation=72, activation=36), 'fixture', lambda: None)
    endpoints = {'F': {'checkpoint':'released'}}
    for arm in R.ARMS:
        base = root/'arms'/arm
        ledger=WorkLedger(base/'WORK.jsonl')
        ledger.call(dict(adam=6656, presentation=13312, response_forward=13312,
            response_backward=13312, feedback_generation=6656, teacher_preparation=6656), 'fixture', lambda: None)
        ledger.phase='startup'
        ledger.call(dict(response_forward=2, response_backward=2, adam=0), 'startup', lambda: None)
        costs=[]
        prefix='P' if arm=='CURRENT' else 'J'
        for event in R.EVENTS:
            ids=[f'{event}-r{i}' for i in range(128)]
            records=[dict(record_id=record, **{'pass':p}, optimizer_step_after=(event-1)*128+(p*128+i+1)//2,
                response_observation=observation(record, arm)) for p in (0,1) for i,record in enumerate(ids)]
            write_json(base/'trainer/events'/f'event_{event:03d}'/'RESULT.json', dict(status='completed', optimizer_steps=128,
                response_presentations=256, start_step=(event-1)*128, end_step=event*128,
                features=[dict(record_id=r) for r in ids], records=records))
            costs.append(dict(event=event, predictor_version=f'{prefix}{event}', training=dict(training_s=1.,checkpoint_save_s=.1,export_s=.1),
                collection_s=1., teacher_preparation_s=.1, feature_persistence_s=.1, readout_before=.1, readout_after=.1, refresh={'fit_wall_s':.01}))
            row = dict(transition=f'D{event}',event=event,record_id=f'{event}-r0',source_record_id=f'{event}-r0',source_index=(event-1)*128,
                anchor=3,position=4,target=1,rho_P0=.6,rho_ONLINE=.7,role='HIGH',joint_probability=.8,current_probability=.7,constant_probability=.4)
            if arm=='COMMON_SCORE':
                low=dict(row,role='LOW',anchor=6,current_probability=None)
                followers=[row,low]
            else: followers=[row]
            block=dict(high=True,has_error=True,L=2,Y_full=2,useful_repair=True,lost_prefix=0,beyond_K=1,crossed_next=True)
            bucket=dict(status='completed',predictor_version=f'{prefix}{event}',rows=followers,paired_blocks=[block],
                costs={phase:dict(wall_s=.1,work=dict(response_reads_completed=64,draft_forwards_completed=64)) for phase in ('before','after')})
            history=dict(buckets=[dict(transition=t,cohort=dict(rows=2,blocks=1,responses=1))
                for t in ['D0','D4']+[f'D{e}' for e in range(5,event+1)]],versions={f'{prefix}{event}':{'example':1}})
            publication=dict(event=event,deployed_version=f'{prefix}{event}',next_version=f'{prefix}{event+1}',history=history,
                             refresh=dict(status='fitted',fit_wall_s=.01))
            write_json(base/'events'/f'event_{event:03d}'/'TRANSITION.json',bucket)
            write_json(base/'events'/f'event_{event:03d}'/'PREDICTOR_PUBLICATION.json',publication)
        endpoints[arm]=dict(checkpoint=str(base/'export'),recovery=str(base/'state.pt'))
        write_json(base/'STATUS.json',dict(status='completed',events_completed=58,global_step=7424,presentations=14848,
            **endpoints[arm],final_state_check={'status':'passed'},event_costs=costs,worker_wall_s=100.,backend_loading_s=1.,trainer_loading_s=1.,startup={}))
    write_json(root/'CLOCK.json',dict(first_model_load_epoch=0.,processes=[dict(started_epoch=0.,ended_epoch=200.,physical_gpus=['A','B']),
        dict(started_epoch=200.,ended_epoch=202.,physical_gpus=['A'])]))
    return dict(root=str(root),execution_commit='fixture',evaluation_inputs=str(root/'inputs.json'),serving_schedule=str(root/'schedule.json'),
        serving_methods=methods,endpoints=endpoints,serving={'block_size':16},parents={'CURRENT':'old-current','COMMON_SCORE':'old-common'}),summary


class ReportTests(unittest.TestCase):
    def test_current_coefficient_distribution_uses_actual_coefficients(self):
        result=R.current_allocation_summary([observation('r','CURRENT')])
        self.assertAlmostEqual(result['roles']['HIGH']['coefficient_ratio']['mean'],1.2)
        self.assertAlmostEqual(result['movements']['beta']['moved_share'],.1)
        self.assertEqual(result['movements']['native']['moved_mass'],0.)
        changed=observation('r','CURRENT');changed['allocation']['candidate']=[2.,2.]
        with self.assertRaises(ValueError):R.current_allocation_summary([changed])

    def test_full104_event_schema_report_and_inherited_work_separation(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);plan,summary=fixture(root)
            with patch.object(R,'summarize_serving',return_value=summary):
                result=R.write_report(plan)
            self.assertEqual(result['status'],'completed')
            accounting=R.read(root/'report/WORK_ACCOUNTING.json')
            self.assertEqual(accounting['committed_new']['adam'],13312)
            self.assertEqual(accounting['inherited_per_arm'],[768,1536,6])
            self.assertEqual(accounting['diagnostic_forwards'],13312)
            self.assertTrue((root/'report/HISTORY_COMMON_SCORE_058.json').exists())
            events=(root/'report/PREDICTOR_EVENTS.csv').read_text()
            self.assertIn('J59',events);self.assertIn('P59',events)
            report=(root/'report/REPORT.md').read_text()
            self.assertIn('not COMMON_SCORE training from released initialization',report)
            self.assertIn('not training-inclusive speedup',report)
            run=R.read(root/'report/RUN.json')
            self.assertEqual(run['original_training_horizon'],7424)
            self.assertEqual(len(R.read(root/'report/ALLOCATION_SUMMARY.json')),104)
            # A completed label cannot conceal a missing last event.
            path=root/'arms/CURRENT/STATUS.json';status=R.read(path);status['event_costs'].pop();write_json(path,status)
            with self.assertRaises(ValueError):R.training_tables(plan)

    def test_current_forecast_adapter_keeps_own_p0_reference(self):
        bucket={'rows':[dict(rho_P0=.2,rho_ONLINE=.7,record_id='r',target=1)]}
        result=R.forecast_rows(bucket,'CURRENT')[0]
        self.assertEqual((result['role'],result['current_probability'],result['joint_probability']),('HIGH',.2,.7))
        self.assertNotIn('role',bucket['rows'][0])

    def test_incomplete_report_never_invents_effects(self):
        with tempfile.TemporaryDirectory() as folder:
            result=R.write_report({'root':folder})
            self.assertEqual(result['status'],'incomplete')
            self.assertIsNone(R.read(Path(folder)/'report/INCOMPLETE.json')['efficacy'])
