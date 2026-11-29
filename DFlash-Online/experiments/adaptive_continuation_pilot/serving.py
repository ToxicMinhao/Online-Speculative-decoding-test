"""The three prescribed endpoints, two groups and balanced three-repeat order."""
import argparse
from pathlib import Path
import json

from experiments.repair_conditional_kl_pilot.evaluation import _execute_schedule
from experiments.repair_conditional_kl_pilot.campaign import create_backend
from experiments.repair_conditional_kl_pilot.production import quiet_evaluation
from experiments.opencode_native_comparison.contract import validate_requests
from experiments.ok_coding.storage import identity
from online_feedback.storage import write_json
from .resources import ARMS, Ledger, read, boundary


def schedule(requests):
    validate_requests(requests, count=128, role='evaluation')
    slots = []
    for repeat in range(3):
        order = ARMS[repeat:] + ARMS[:repeat]
        for group in range(2):
            methods = order if group == 0 else order[::-1]
            for position, method in enumerate(methods):
                slots.append(dict(activation=len(slots), repeat=repeat, group=group,
                    position=position, method=method, warmups=2,
                    request_ids=[r['request_id'] for r in requests[group*64:(group+1)*64]]))
    return slots


def run(plan):
    root = Path(plan['root'])
    receipts = {arm:read(root/'arms'/arm/'STATUS.json') for arm in ARMS}
    for arm, row in receipts.items():
        if row['status'] != 'completed' or [row['global_step'],row['presentations'],row['completed_event']] != [384,768,3]:
            raise ValueError('Require all complete event-three endpoints: '+arm)
        if identity(Path(row['checkpoint'])/'model.safetensors') != row['checkpoint_identity']:
            raise ValueError('Changed endpoint export: '+arm)
    inputs = read(plan['evaluation_inputs'])
    requests, warmups = inputs['evaluation_requests'], inputs['warmup_requests']
    checkpoints = {arm:receipts[arm]['checkpoint'] for arm in ARMS}
    ledger = Ledger(root/'evaluation_work.json')
    backend = None

    def check(slot):
        return dict(slot=slot, resources=boundary(plan), quiet=quiet_evaluation(plan,backend))

    def activate(arm, checkpoint, slot):
        nonlocal backend
        loading_s = 0.
        if backend is None:
            backend = create_backend(plan, root/'evaluation_native',card='A')
            loading_s = backend.loading_s
        return backend, dict(publication=backend.publish(checkpoint),loading_s=loading_s)

    try:
        result = _execute_schedule(plan, root/'evaluation',requests,warmups,
            read(plan['canonicals']),read(plan['warmup_canonicals']),checkpoints,
            activate=activate,boundary=check,ledger=ledger,methods=ARMS,schedule=schedule(requests),
            balance=dict(activations=18,scored_generations=1152,warmup_generations=36,
                         groups=6,requests=128,repeats=3,group_size=64),
            schema='adaptive_continuation_serving_v1')
        state = read(root/'evaluation_work.json')
        expected = dict(scored_generation=1152,warmup_generation=36)
        if state['pending'] or state['attempted'] != expected or state['completed'] != expected:
            raise ValueError('Serving budget does not reconcile')
    finally:
        if backend is not None:
            try:
                if not backend.failed:
                    write_json(root/'evaluation/PHYSICAL_WORK.json',backend._call('work_receipt'))
            finally:
                backend.close()
    unchanged = {arm:identity(Path(path)/'model.safetensors') for arm,path in checkpoints.items()}
    if any(unchanged[arm] != receipts[arm]['checkpoint_identity'] for arm in ARMS):
        raise ValueError('Serving changed endpoint weights')
    write_json(root/'evaluation/EXPORTS_UNCHANGED.json',unchanged)
    return result


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',required=True)
    run(read(parser.parse_args().plan))
