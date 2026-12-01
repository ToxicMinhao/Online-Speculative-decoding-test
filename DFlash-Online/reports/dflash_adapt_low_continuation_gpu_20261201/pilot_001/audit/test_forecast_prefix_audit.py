"""CPU checks of the standalone audit; no production experiment imports."""
from copy import deepcopy
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from forecast_prefix_audit import (Audit, DRAWS, SEED, draw_responses, low_constant,
    matching_prefix, prediction_metrics, prefix_pair, response_statistics, write_csv)


def block(pattern):
    return dict(labels=[0]*16, proposals=[7]+[0 if p=='C' else 1 for p in pattern]+[0]*(15-len(pattern)),
                valid=[False]+[True]*len(pattern)+[False]*(15-len(pattern)))


def follower(record,anchor,position,target,joint=.75,reference=.5,role='LOW',event=5):
    return dict(transition=f'D{event}',source_record_id=record,source_index=int(record),
                record_id=record,anchor=anchor,position=position,target=target,role=role,
                joint_probability=joint,current_probability=reference if role=='HIGH' else None,
                constant_probability=reference)


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value))


def build_fixture(root):
    """Native-shaped four-event files with closed-form prediction summaries."""
    model=dict(mean=[0.]*12,scale=[1.]*12,coefficients=[0.]*12,intercept=math.log(3.))
    shadow=dict(model,intercept=0.)
    seeds=[dict(transition='D0',rows=[dict(record_id='seed0',anchor=1,role='LOW',target=0)]),
           dict(transition='D4',rows=[dict(record_id='seed4',anchor=1,role='LOW',target=1)])]
    joint_history=deepcopy(seeds)
    report_prefixes=[]
    report_metrics=[]
    for arm in ('CURRENT','JOINT_SOFT'):
        for event in (5,6):
            base=root/'arms'/arm/'events'/f'event_{event:03d}'
            version=('P' if arm=='CURRENT' else 'J')+str(event)
            publication=dict(deployed_version=version,history={'buckets':[]})
            bindings=[]
            paired=[]
            transition_rows=[]
            constant=float(np.float32(.5 if event==5 else 65/66))
            for ordinal in range(64):
                source=(event-1)*128+ordinal
                record=str(source)
                anchors=[1,2,3]
                bindings.append(dict(ordinal=ordinal,source_index=source,record_id=record,anchors=anchors))
                patterns=['XXCC','XCXC','CCCC']
                before=[block(p) for p in patterns]
                after=[block('CCCC' if event==5 else 'XCCC') for p in patterns]
                for phase,blocks in (('before',before),('after',after)):
                    write(base/'diagnostics'/phase/f'{ordinal:03d}.json',dict(status='passed',record_id=record,
                          endpoint=f'event{event:03d}_{phase}',anchors=anchors,blocks=blocks))
                forecasts=[]
                for anchor,parent,child in zip(anchors,before,after):
                    row,eligible=prefix_pair(parent,child)
                    paired.append(dict(row,record_id=record,anchor=anchor))
                    if arm=='JOINT_SOFT':
                        for position,target in eligible.items():
                            saved=dict(record_id=record,anchor=anchor,position=position,role=row['role'],features=[0.]*12,
                                       joint_probability=.75,current_probability=.5 if row['role']=='HIGH' else None,
                                       constant_probability=constant,shadow_version=f'P{event}')
                            forecasts.append(saved)
                            transition_rows.append(dict(saved,target=target,source_record_id=record,source_index=source,
                                                        transition=f'D{event}',record_id=json.dumps([f'D{event}',record])))
                if arm=='JOINT_SOFT':
                    write(base/'diagnostics/before'/f'SCORING_{ordinal:03d}.json',dict(record_id=record,
                          response_ordinal=ordinal,predictor_version=version,shadow_version=f'P{event}',
                          low_constant=constant,followers=forecasts))
            write(base/'diagnostics/BINDINGS.json',dict(features=bindings))
            write(base/'TRANSITION.json',dict(status='completed',predictor_version=version,
                  paired_blocks=paired,rows=transition_rows))
            write(base/'STATE.json',dict(predictor_version=version,predictor_model=model if arm=='JOINT_SOFT' else shadow))
            if arm=='JOINT_SOFT':
                joint_history.append(dict(transition=f'D{event}',rows=transition_rows))
                publication['history']['buckets']=deepcopy(joint_history)
            write(base/'PREDICTOR_PUBLICATION.json',publication)
            for role in ('HIGH','LOW','NO_ERROR'):
                # Every source has prefix length zero for the two error blocks;
                # the no-error block has all four positions initially correct.
                L=4 if role=='NO_ERROR' else 0
                child_L=4 if event==5 else 0
                K=2 if role=='HIGH' else 1 if role=='LOW' else 4
                report_prefixes.append(dict(arm=arm,event=event,role=role,blocks=64,
                    original_prefix_occurrences=64*L,repair_opportunities=0 if role=='NO_ERROR' else 64,
                    lost_prefix_blocks=64 if event==6 and role=='NO_ERROR' else 0,
                    Y_full=64*(child_L-L),useful_repair=64 if event==5 and role!='NO_ERROR' else 0,
                    lost_prefix=64*max(0,L-child_L),beyond_K=64*max(0,child_L-K),
                    crossed_next=64 if event==5 and role!='NO_ERROR' else 0))
    for transition in ('D5','D6','POOLED'):
        events=(5,6) if transition=='POOLED' else (int(transition[1:]),)
        for role in ('LOW','HIGH'):
            for metric in ('log_loss','brier'):
                ref_losses=[]
                new_losses=[]
                for event in events:
                    target=1 if event==5 else 0
                    reference=.5 if event==5 or role=='HIGH' else float(np.float32(65/66))
                    ref_losses.append(-(target*math.log(reference)+(1-target)*math.log1p(-reference))
                                      if metric=='log_loss' else (reference-target)**2)
                    new_losses.append(-(target*math.log(.75)+(1-target)*math.log(.25))
                                      if metric=='log_loss' else (.75-target)**2)
                ref=np.mean(ref_losses)
                candidate=np.mean(new_losses)
                delta=float(ref-candidate)
                report_metrics.append(dict(transition=transition,role=role,metric=metric,
                    reference='CURRENT' if role=='HIGH' else 'PAST_LOW_CONSTANT',status='complete',
                    eligible_responses=64*len(events),independent_requests=64*len(events),repeated_response_occurrences=0,
                    eligible_blocks=64*len(events),eligible_followers=64*len(events)*(2 if role=='LOW' else 1),
                    target_prevalence=np.mean([int(e==5) for e in events]),reference_loss=float(ref),joint_loss=float(candidate),
                    improvement=delta,ci95_low=delta,ci95_high=delta,bootstrap_draws=DRAWS,bootstrap_seed=SEED))
    (root/'report').mkdir()
    write_csv(root/'report/PREFIX_OUTCOMES.csv',report_prefixes)
    write_csv(root/'report/PREDICTIVE_METRICS.csv',report_metrics)


class AuditTests(unittest.TestCase):
    def test_boundaries_and_native_ties(self):
        for pattern,expected in [('XCCC',(0,1,4,'HIGH')),('CCXX',(2,3,3,'LOW')),
                                 ('CCCX',(3,4,4,'LOW')),('CCCC',(4,-1,4,'NO_ERROR')),('',(0,-1,0,'NO_ERROR'))]:
            result,_=prefix_pair(block(pattern),block(pattern))
            self.assertEqual((result['L'],result['e'],result['K'],result['role']),expected)
        tied=block('XC')
        tied['positions']=[dict(margin=0.)]*2
        self.assertEqual(matching_prefix(tied)['L'],0)
        with self.assertRaises(ValueError):
            bad=block('CC')
            bad['valid'][3]=True
            bad['valid'][2]=False
            matching_prefix(bad)

    def test_old_error_alone_is_not_a_verified_repair(self):
        before,after=block('CCXCC'),block('XCCCC')
        result,followers=prefix_pair(before,after)
        self.assertFalse(result['useful_repair'])
        self.assertEqual((result['lost_prefix'],result['Y_full']),(2,-2))
        self.assertEqual(followers,{})
        result,followers=prefix_pair(block('XXCC'),block('CCCC'))
        self.assertEqual(followers,{3:1,4:1})
        self.assertEqual(result['role'],'LOW')
        result,followers=prefix_pair(block('XCXC'),block('CCXC'))
        self.assertEqual(followers,{4:0})
        self.assertTrue(result['useful_repair'])
        self.assertEqual(result['beyond_K'],0)

    def test_hierarchical_weighting_not_follower_average(self):
        rows=[follower('1',1,j,1,joint=.9) for j in range(3,12)]
        rows+=[follower('1',2,5,0,joint=.9),follower('2',1,3,0,joint=.1)]
        values=response_statistics(rows,'LOW')
        self.assertAlmostEqual(values[0]['joint_brier'],(.01+.81)/2)
        self.assertAlmostEqual(values[1]['joint_brier'],.01)
        metric=next(r for r in prediction_metrics(rows) if r['transition']=='D5' and r['role']=='LOW' and r['metric']=='brier')
        self.assertAlmostEqual(metric['joint_loss'],.21)
        self.assertAlmostEqual(metric['target_prevalence'],.25)
        self.assertAlmostEqual(metric['improvement'],.04)
        self.assertAlmostEqual(metric['ci95_low'],-.16)
        self.assertAlmostEqual(metric['ci95_high'],.24)

    def test_whole_response_draws_preserve_multiplicity_and_event_size(self):
        responses=[dict(transition='D5',source_record_id='b',source_index=1),
                   dict(transition='D6',source_record_id='d',source_index=4),
                   dict(transition='D5',source_record_id='a',source_index=2),
                   dict(transition='D6',source_record_id='c',source_index=3),
                   dict(transition='D6',source_record_id='e',source_index=5)]
        draws=draw_responses(responses)
        self.assertEqual(draws.shape,(2000,5))
        self.assertTrue(np.all(np.isin(draws[:,:2],[2,0])))
        self.assertTrue(np.all(np.isin(draws[:,2:],[3,1,4])))
        self.assertTrue(np.any(draws[:,0]==draws[:,1]))
        rng=np.random.Generator(np.random.PCG64(20261201))
        expected=np.column_stack((np.asarray([2,0])[rng.integers(0,2,(2000,2))],
                                  np.asarray([3,1,4])[rng.integers(0,3,(2000,3))]))
        np.testing.assert_array_equal(draws,expected)
        with self.assertRaises(ValueError):
            draw_responses(responses+[dict(responses[0],transition='D6')])

    def test_past_constant_ignores_current_labels(self):
        buckets=[dict(transition='D0',rows=[dict(record_id='0',anchor=1,role='LOW',target=0)]),
                 dict(transition='D4',rows=[dict(record_id='4',anchor=1,role='LOW',target=1)]),
                 dict(transition='D5',rows=[dict(record_id='5',anchor=1,role='LOW',target=1)]*50)]
        self.assertEqual(low_constant({'history':{'buckets':buckets}},5),.5)
        buckets[-1]['rows'][0]['target']=0
        self.assertEqual(low_constant({'history':{'buckets':buckets}},5),.5)

    def test_complete_native_schema_and_report(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            build_fixture(root)
            result=Audit(root,root/'report').run(root/'audit')
            self.assertEqual(result['status'],'passed',result['failures'])
            self.assertEqual(len(result['events']),4)
            self.assertGreater(result['checks'],10000)
            self.assertTrue((root/'audit/RECOMPUTED_PREDICTIVE_METRICS.csv').is_file())

    def test_corrupt_join_is_saved_as_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            build_fixture(root)
            path=root/'arms/JOINT_SOFT/events/event_005/TRANSITION.json'
            data=json.loads(path.read_text())
            data['rows'][0]['target']=0
            write(path,data)
            result=Audit(root,root/'report').run(root/'audit')
            self.assertEqual(result['status'],'failed')
            self.assertTrue(any('reached-prefix label' in s for s in result['failures']))
            self.assertEqual(json.loads((root/'audit/AUDIT.json').read_text())['status'],'failed')


if __name__=='__main__':
    unittest.main()
