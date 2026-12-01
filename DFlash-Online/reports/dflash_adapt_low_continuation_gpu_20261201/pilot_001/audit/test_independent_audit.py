"""Artificial arithmetic fixtures only; no experiment reducer or model work."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from independent_audit import Audit, ARMS, COUNTS, TIMES


def write(path, value, lines=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(('\n'.join(json.dumps(row) for row in value) if lines else json.dumps(value))+'\n')


def serving_fixture(root):
    """Known 25% call/time improvement on every request, independently counted."""
    panel = [dict(request_id=f'r{i:03}', source_id=f's{i}', prompt_ids=[i+10]) for i in range(128)]
    warmups = [dict(request_id=f'w{i}', source_id=f'ws{i}', prompt_ids=[i+1000]) for i in range(2)]
    refs = {name:{r['request_id']:dict(prompt_ids=r['prompt_ids'], response_ids=list(range(101)),
            finish_reason='eos', stop_token_ids=[100], max_new_tokens=2048) for r in requests}
            for name,requests in (('panel',panel),('warmup',warmups))}
    write(root/'evaluation/INPUTS.json',dict(panel=panel,warmup=warmups))
    write(root/'evaluation/REFERENCES.json',refs)
    endpoints = {a:f'/frozen/{a}' for a in ARMS}
    write(root/'evaluation/PROTOCOL.json',dict(checkpoints=endpoints))
    rows, ledger = [], []
    for activation in range(12):
        repeat,offset = divmod(activation,4)
        group,position = divmod(offset,2)
        arm = ARMS[((repeat+group)%2+position)%2]
        ledger.extend([dict(state='attempted',phase='production',operation=f'load{activation}',counts={'activation':1}),
                       dict(state='completed',operation=f'load{activation}')])
        for phase,request in [('warmup',r) for r in warmups]+[('scored',r) for r in panel[group*64:(group+1)*64]]:
            ratio = 1. if arm == 'CURRENT' else .75
            calls = 80 if arm == 'CURRENT' else 60
            key = request['request_id']
            path = root/'evaluation/raw'/f'{activation}_{key}.json'
            record = dict(refs['panel' if phase == 'scored' else 'warmup'][key],
                checkpoint_id=endpoints[arm],purpose='evaluation', metadata=dict(
                    trace=[{'native_accepted_draft_tokens':100-calls}]+[{'native_accepted_draft_tokens':0}]*(calls-1),
                    accepted_draft_tokens=100-calls,request_latency_s=8*ratio,native_generate_s=4*ratio,
                    capture={'cache_maintenance_s':2*ratio}))
            write(path,record)
            row = dict(activation=activation, repeat=repeat, group=group, method=arm, phase=phase,
                request_id=key,source_id=request['source_id'],checkpoint_id=endpoints[arm],
                raw_path=str(path),physical_gpu_uuid='A',valid_measurement=True,errors=[],
                output_tokens=101,verification_calls=calls,accepted_draft_tokens=100-calls,
                native_accepted_draft_tokens=100-calls,committed_progress=100,finish_reason='eos',
                request_latency_s=8*ratio,native_generate_s=4*ratio,cache_maintenance_s=2*ratio)
            rows.append(row)
            operation=f'{activation}_{key}'
            ledger.extend([dict(state='attempted',phase='production',operation=operation,counts={phase+'_generation':1}),
                           dict(state='completed',operation=operation)])
    write(root/'evaluation/MEASUREMENTS.jsonl',rows,lines=True)
    write(root/'SERVING_WORK.jsonl',ledger,lines=True)
    write(root/'evaluation/STATUS.json',dict(status='completed',completed_valid=792,invalid=0,unknown=0,unattempted=0))
    totals={}
    for arm in ARMS:
        ratio=1. if arm == 'CURRENT' else .75
        calls=80 if arm == 'CURRENT' else 60
        totals[arm]=dict(output_tokens=101*128,verification_calls=calls*128,accepted_draft_tokens=(100-calls)*128,
            native_accepted_draft_tokens=(100-calls)*128,committed_progress=100*128,
            request_latency_s=1024*ratio,native_generate_s=512*ratio,cache_maintenance_s=256*ratio,
            residual_s=256*ratio,native_accepted_per_call=(100-calls)/calls,
            repeat_totals={k:[v*ratio]*3 for k,v in zip(TIMES,[1024,512,256,256])})
    contrast={k+'_degradation_pct':dict(value=-25.,ci95=[-25.,-25.]) for k in TIMES}
    difference=40/60-20/80
    contrast.update(verification_call_reduction_pct=dict(value=25.,ci95=[25.,25.]),wins=128,
        regressions=0,ties=0,gross_calls_saved=2560,gross_calls_added=0,net_calls_saved=2560,
        native_accepted_per_call_difference=dict(value=difference,ci95=[difference,difference]))
    draws=np.random.Generator(np.random.PCG64(20261201)).integers(0,128,(10000,128))
    write(root/'report/SERVING_SUMMARY.json',dict(totals=totals,contrasts={'JOINT_SOFT_vs_CURRENT':contrast},
        bootstrap={'draw_sha256':hashlib.sha256(draws.astype('<i8').tobytes()).hexdigest()}))
    audit=Audit(root)
    audit.plan=dict(root=str(root),devices={'A':'A'})
    return audit,rows


class IndependentAuditTests(unittest.TestCase):
    def test_known_constant_ratio_and_whole_request_bootstrap(self):
        with tempfile.TemporaryDirectory() as directory:
            audit,_=serving_fixture(Path(directory))
            result=audit.serving()
            self.assertEqual(audit.failures,[])
            self.assertEqual(result['metrics']['verification_calls'],dict(value=25.,ci95=[25.,25.]))
            self.assertEqual(result['metrics']['request_latency_s'],dict(value=-25.,ci95=[-25.,-25.]))
            self.assertEqual(result['wins'],128)
            self.assertEqual(result['totals']['CURRENT']['verification_calls'],10240)

    def test_raw_output_difference_cannot_hide_behind_valid_summary(self):
        with tempfile.TemporaryDirectory() as directory:
            audit,rows=serving_fixture(Path(directory))
            path=Path(rows[0]['raw_path'])
            raw=json.loads(path.read_text()); raw['response_ids'][5]=100000
            write(path,raw)
            audit.serving()
            self.assertIn('exact canonical response_ids',audit.failures)

    def test_repeat_count_and_report_discrepancies_are_detected(self):
        with tempfile.TemporaryDirectory() as directory:
            audit,rows=serving_fixture(Path(directory))
            row=next(r for r in rows if r['phase']=='scored' and r['repeat']==2 and r['method']=='JOINT_SOFT')
            row['verification_calls']+=1
            write(Path(directory)/'evaluation/MEASUREMENTS.jsonl',rows,lines=True)
            report=Path(directory)/'report/SERVING_SUMMARY.json'
            summary=json.loads(report.read_text())
            summary['contrasts']['JOINT_SOFT_vs_CURRENT']['request_latency_s_degradation_pct']['ci95']=[-40,-30]
            write(report,summary)
            audit.serving()
            self.assertIn('repeat consistency verification_calls',audit.failures)
            self.assertIn('raw trace call count',audit.failures)
            self.assertIn('independent request_latency_s_degradation_pct/ci95',audit.failures)


if __name__=='__main__':
    unittest.main()
