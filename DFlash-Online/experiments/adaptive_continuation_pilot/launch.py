"""Serial model work, parallel read-only shards, then a quiet timing sweep."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time
import traceback

from experiments.continuation_repair_pilot.launch import stop
from experiments.frontier_preservation_pilot.qualify import verify_source
from experiments.frontier_preservation_pilot.point1_prepare import gpu_inventory
from online_feedback.storage import write_json
from .resources import ARMS, read, boundary, admit_training, verify_sealed_inputs


def phase_specs():
    return [('collection','native',['--phase','collection'],'A'),
            ('qualification','native',['--phase','qualification'],'B'),
            ('parent_readout','readout',['--endpoint','parent'],None),
            *[('training_'+arm,'native',['--phase','training','--arm',arm],'B') for arm in ARMS],
            *[('readout_'+arm,'readout',['--endpoint',arm],None) for arm in ARMS],
            ('evaluation','serving',[],'A')]


def execute(plan,plan_path):
    root=Path(plan['root'])
    if (root/'CLOCK.json').exists():
        raise FileExistsError('Existing attempt preserved; no automatic restart')
    verify_source(plan)
    boundary(plan,remaining_write_bytes=plan['resource_admission']['collection_peak_additional_bytes'])
    clock=dict(first_model_load_epoch=time.time(),processes=[],occupied_card_s=0.)
    status=dict(status='running',execution_commit=plan['execution_commit'],phases=[])
    write_json(root/'CLOCK.json',clock)
    write_json(root/'STATUS.json',status)
    try:
        for phase,module,extra,card in phase_specs():
            verify_sealed_inputs(plan)
            if gpu_inventory()['processes']:
                raise RuntimeError('Other GPU work prevents '+phase)
            if phase=='qualification':
                admit_training(plan)
            boundary(plan)
            running=[]
            started=time.time()
            try:
                jobs=[(card,None)] if card else [('A',0),('B',1)]
                for device,shard in jobs:
                    name=phase if shard is None else phase+'_'+str(shard)
                    command=[plan['training_python'],'-u','-m','experiments.adaptive_continuation_pilot.'+module,
                             '--plan',str(plan_path),*extra]
                    if shard is not None:command.extend(['--shard',str(shard)])
                    environment=dict(os.environ,CUDA_VISIBLE_DEVICES=plan['devices'][device],
                                     PYTHONDONTWRITEBYTECODE='1')
                    log=(root/(name+'.log')).open('x')
                    process=subprocess.Popen(command,cwd=plan['source_root'],env=environment,
                                             stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                    record=dict(phase=phase,shard=shard,pid=process.pid,command=command,
                                physical_gpu=plan['devices'][device],started_epoch=time.time(),
                                ended_epoch=None,exit_code=None)
                    clock['processes'].append(record);running.append((process,log,record))
                while any(p.poll() is None for p,_,_ in running):
                    now=time.time()
                    for p,_,r in running:
                        if p.poll() is not None and r['ended_epoch'] is None:
                            r.update(ended_epoch=now,exit_code=p.returncode)
                        if p.poll() not in (None,0):
                            raise RuntimeError(phase+' failed; preserve evidence without automatic retry')
                    clock['occupied_card_s']=sum((r['ended_epoch'] or now)-r['started_epoch'] for r in clock['processes'])
                    clock['elapsed_s']=now-clock['first_model_load_epoch']
                    write_json(root/'CLOCK.json',clock)
                    boundary(plan)
                    if clock['elapsed_s'] >= plan['operational_timeout_s']:
                        raise TimeoutError('Operational 12-hour watchdog expired')
                    time.sleep(5)
            finally:
                for process,log,record in running:
                    stop(process);log.close()
                    record.update(ended_epoch=record['ended_epoch'] or time.time(),exit_code=process.poll())
                clock['occupied_card_s']=sum(r['ended_epoch']-r['started_epoch'] for r in clock['processes'])
                clock['elapsed_s']=time.time()-clock['first_model_load_epoch']
                write_json(root/'CLOCK.json',clock)
            if any(p.returncode!=0 for p,_,_ in running):
                raise RuntimeError(phase+' did not complete')
            if phase=='qualification' and read(plan['qualification_result'])['status']!='passed':
                raise ValueError('Native qualification did not pass')
            status['phases'].append(dict(phase=phase,status='completed',wall_s=time.time()-started))
            write_json(root/'STATUS.json',status)
        status['status']='completed'
    except BaseException as error:
        status.update(status='blocked',error=repr(error),traceback=traceback.format_exc())
        raise
    finally:
        status['clock']=clock
        write_json(root/'STATUS.json',status)
    return status


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',required=True)
    args=parser.parse_args()
    execute(read(args.plan),args.plan)
