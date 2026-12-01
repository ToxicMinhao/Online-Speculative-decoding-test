"""Run the shared bootstrap, two short continuations, and a quiet final sweep."""
import argparse
import os
from pathlib import Path
import subprocess
import signal
import sys
import time
import traceback

from experiments.frontier_preservation_pilot.point1_prepare import gpu_inventory
from .runtime import read, write_json, boundary, clock_status


def stop(process):
    """Allow the phase's finally block to close its separately owned server."""
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=60)
    except ProcessLookupError:
        process.wait()
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def execute(plan, plan_path, *, resume=False, phases=None,
            module_prefix='experiments.adapt_online_refresh_pilot.', report_function=None):
    root = Path(plan['root'])
    if not resume and (root / 'CLOCK.json').exists():
        raise FileExistsError('Use explicit resume without resetting the original clock')
    if read(root / 'QUALIFICATION.json')['status'] != 'passed':
        raise ValueError('The fixed-scaler historical compatibility check must pass')
    clock = read(root / 'CLOCK.json') if resume else dict(first_model_load_epoch=time.time(), processes=[])
    if any(row.get('ended_epoch') is None for row in clock['processes']):
        raise ValueError('Reconcile the prior process before resuming')
    write_json(root / 'CLOCK.json', clock)
    commands = read(root / 'COMMANDS.json')
    commands.setdefault('launches', []).append(dict(command=[sys.executable, *sys.argv], cwd=str(Path.cwd()), resume=resume))
    write_json(root / 'COMMANDS.json', commands)
    status = read(root / 'STATUS.json') if resume else dict(phases=[])
    status.update(status='running', execution_commit=plan['execution_commit'])
    write_json(root / 'STATUS.json', status)
    if phases is None:
        phases = [(f'training_{arm}', 'campaign', ['--arm', arm])
                  for arm in ('BOOTSTRAP', 'FROZEN', 'ONLINE')]
        phases.append(('evaluation', 'serving', []))
    try:
        for phase, module, extra in phases:
            if any(row['phase'] == phase and row['status'] == 'completed' for row in status['phases']):
                continue
            if gpu_inventory()['processes']:
                raise RuntimeError('Other GPU work prevents ' + phase)
            boundary(plan)
            if module == 'campaign' and (root / 'arms' / extra[-1] / 'STATUS.json').exists():
                extra = [*extra, '--resume']
            command = [plan['training_python'], '-u', '-m', module_prefix + module,
                       '--plan', str(plan_path), *extra]
            environment = dict(os.environ, CUDA_VISIBLE_DEVICES=plan['devices']['B'] if module == 'campaign' else '',
                               PYTHONDONTWRITEBYTECODE='1',
                               PYTHONPATH=os.pathsep.join([plan['source_root'],
                                   str(Path(plan['source_root'])/'training'),
                                   str(Path(plan['source_root'])/'inference')]))
            attempt = sum(row['phase'] == phase for row in clock['processes'])
            with (root / f'{phase}_{attempt:02d}.log').open('x') as log:
                process = subprocess.Popen(command, cwd=plan['source_root'], env=environment,
                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                row = dict(phase=phase, attempt=attempt, pid=process.pid, command=command,
                    started_epoch=time.time(), ended_epoch=None, exit_code=None,
                    physical_gpus=list(plan['devices'].values()) if module == 'campaign' else [plan['devices']['A']])
                clock['processes'].append(row)
                write_json(root / 'CLOCK.json', clock)
                try:
                    while process.poll() is None:
                        cost = clock_status(root)
                        if any(cost[key] >= plan['limits'][key] for key in ('elapsed_s', 'occupied_card_s')):
                            raise TimeoutError('Pilot operational clock exhausted')
                        write_json(root / 'LIVE_COST.json', cost)
                        time.sleep(10)
                finally:
                    stop(process)
                    row.update(ended_epoch=time.time(), exit_code=process.poll())
                    write_json(root / 'CLOCK.json', clock)
            if process.returncode:
                raise RuntimeError(phase + ' failed; preserve evidence before any retry')
            status['phases'].append(dict(phase=phase, status='completed', wall_s=row['ended_epoch'] - row['started_epoch']))
            write_json(root / 'STATUS.json', status)
        status['status'] = 'completed'
        write_json(root / 'STATUS.json', status)
        if report_function is None:
            from .report import write_report as report_function
        commands = read(root / 'COMMANDS.json')
        commands['report'] = dict(call=report_function.__module__+'.'+report_function.__name__+'(plan)', invoked_by='launch', epoch=time.time())
        write_json(root / 'COMMANDS.json', commands)
        report_function(plan)
    except BaseException as error:
        status.update(status='blocked', error=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        status['clock'] = clock_status(root)
        write_json(root / 'STATUS.json', status)
    return status


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    execute(read(args.plan), args.plan, resume=args.resume)
