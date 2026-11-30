"""TAIL then ADAPT on the qualified trainer/server pair, followed by quiet serving."""
import argparse
import os
from pathlib import Path
import subprocess
import time
import traceback

from experiments.frontier_preservation_pilot.point1_prepare import gpu_inventory
from experiments.continuation_repair_pilot.launch import stop
from .runtime import read, write_json, boundary, clock_status, LIMITS


def execute(plan, plan_path, *, resume=False):
    root = Path(plan['root'])
    if not resume and (root/'CLOCK.json').exists():
        raise FileExistsError('Use explicit resume; preserve the original clock')
    clock = read(root/'CLOCK.json') if resume else dict(first_model_load_epoch=time.time(),processes=[])
    if any(row.get('ended_epoch') is None for row in clock['processes']):
        raise ValueError('Reconcile the previous process before a supervisor resume')
    write_json(root/'CLOCK.json',clock)
    status = read(root/'STATUS.json') if resume else dict(phases=[])
    status.update(status='running',execution_commit=plan['execution_commit'])
    status.pop('error',None)
    status.pop('traceback',None)
    write_json(root/'STATUS.json',status)
    try:
        for phase,module,extra in (
                ('training_TAIL','campaign',['--arm','TAIL']),
                ('training_ADAPT','campaign',['--arm','ADAPT']),
                ('evaluation','serving',[])):
            if phase in [row['phase'] for row in status['phases'] if row['status']=='completed']:
                continue
            if gpu_inventory()['processes']:
                raise RuntimeError('Other GPU work prevents '+phase)
            boundary(plan)
            if module == 'campaign' and (root/'arms'/extra[-1]/'STATUS.json').exists():
                extra = [*extra,'--resume']
            command = [plan['training_python'],'-u','-m','experiments.tail_adapt_confirmation.'+module,
                       '--plan',str(plan_path),*extra]
            environment = dict(os.environ,CUDA_VISIBLE_DEVICES=plan['devices']['B'] if module=='campaign' else '',
                               PYTHONDONTWRITEBYTECODE='1')
            attempt = sum(row['phase']==phase for row in clock['processes'])
            log_path = root/f'{phase}_{attempt:02d}.log'
            with log_path.open('x') as log:
                process = subprocess.Popen(command,cwd=plan['source_root'],env=environment,
                    stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                row = dict(phase=phase,attempt=attempt,pid=process.pid,command=command,
                    execution_commit=plan['execution_commit'],source_root=plan['source_root'],
                    started_epoch=time.time(),ended_epoch=None,exit_code=None,
                    physical_gpus=list(plan['devices'].values()) if module=='campaign' else [plan['devices']['A']])
                clock['processes'].append(row)
                write_json(root/'CLOCK.json',clock)
                try:
                    while process.poll() is None:
                        cost = clock_status(root)
                        if any(cost[key]>=LIMITS[key] for key in ('elapsed_s','occupied_card_s')):
                            raise TimeoutError('Original confirmation resource clock exhausted')
                        write_json(root/'LIVE_COST.json',cost)
                        time.sleep(10)
                finally:
                    stop(process)
                    row.update(ended_epoch=time.time(),exit_code=process.poll())
                    write_json(root/'CLOCK.json',clock)
            if process.returncode:
                raise RuntimeError(phase+' failed; evidence retained for infrastructure/correctness review')
            status['phases'].append(dict(phase=phase,status='completed',wall_s=row['ended_epoch']-row['started_epoch']))
            write_json(root/'STATUS.json',status)
        status['status']='completed'
        write_json(root/'STATUS.json',status)
        from .report import write_report
        write_report(plan)
    except BaseException as error:
        status.update(status='blocked',error=repr(error),traceback=traceback.format_exc())
        raise
    finally:
        status['clock']=clock_status(root)
        write_json(root/'STATUS.json',status)
    return status


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',required=True)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    execute(read(args.plan),args.plan,resume=args.resume)
