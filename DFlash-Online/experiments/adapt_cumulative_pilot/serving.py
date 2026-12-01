"""One new cumulative endpoint; retained historical arms are never generated."""
import argparse
import json
import signal
from pathlib import Path

from experiments.repair_conditional_kl_pilot.evaluation import (
    _execute_schedule,
)
from experiments.tail_adapt_confirmation.runtime import WorkLedger, read, work_summary
from online_feedback.storage import write_json

ARMS = ('CUMULATIVE',)


def schedule(requests):
    from experiments.opencode_native_comparison.contract import validate_requests
    validate_requests(requests, count=128, role='evaluation')
    return [dict(activation=repeat*2+group, repeat=repeat, group=group,
                 position=0, method='CUMULATIVE', warmups=2,
                 request_ids=[r['request_id'] for r in requests[group*64:(group+1)*64]])
            for repeat in range(3) for group in range(2)]


def schedule_summary(entries):
    if len(entries) != 6:
        raise ValueError('Require six single-arm activations')
    groups = {}
    for index, row in enumerate(entries):
        repeat, group = divmod(index, 2)
        if (row['activation'],row['repeat'],row['group'],row['position'],row['method'],row['warmups']) != (
                index,repeat,group,0,'CUMULATIVE',2):
            raise ValueError('The fixed single-arm activation order changed')
        ids = row['request_ids']
        if len(ids) != 64 or len(set(ids)) != 64 or (group in groups and groups[group] != ids):
            raise ValueError('Fixed 64-request group changed')
        groups[group] = ids
    if set(groups[0]) & set(groups[1]):
        raise ValueError('Scored groups must be disjoint')
    return dict(activations=6,scored_generations=384,warmup_generations=12,
                groups=6,requests=128,repeats=3,group_size=64)


def execute(plan, root, requests, warmups, canonicals, warmup_canonicals,
            checkpoints, *, activate, boundary, ledger):
    entries = schedule(requests)
    return _execute_schedule(plan, root, requests, warmups, canonicals,
        warmup_canonicals, checkpoints, activate=activate, boundary=boundary,
        ledger=ledger, methods=ARMS, schedule=entries, balance=schedule_summary(entries),
        schema='adapt_cumulative_serving_v1')


def run(plan):
    # Keep native runtime imports out of CPU schedule/analysis checks.
    from experiments.repair_conditional_kl_pilot.campaign import create_backend
    from experiments.repair_conditional_kl_pilot.production import quiet_evaluation
    from .runtime import boundary as resource_boundary
    from .analysis import summarize_candidate, load_historical

    root = Path(plan['root'])
    if (root/'evaluation').exists():
        raise FileExistsError('Existing evaluation is preserved; reconcile before a new serving attempt')
    inputs = read(plan['evaluation_inputs'])
    load_historical(plan, inputs)  # Match retained inputs/configuration before any new native work.
    endpoints = {arm: read(root/'arms'/arm/'STATUS.json') for arm in ARMS}
    for arm, row in endpoints.items():
        if (row['status'], row['events_completed'], row['global_step'], row['presentations']) != (
                'completed', 7, 896, 1792):
            raise ValueError('Serving requires the complete cumulative event-seven endpoint: ' + arm)
        if not (Path(row['checkpoint'])/'model.safetensors').is_file():
            raise FileNotFoundError('Missing final serving export: ' + arm)
    checkpoints = {arm: row['checkpoint'] for arm, row in endpoints.items()}
    ledger = WorkLedger(root/'SERVING_WORK.jsonl')
    backend = None

    def guarded(slot):
        return dict(slot=slot, resources=resource_boundary(plan),
                    quiet=quiet_evaluation(plan, backend))

    def activate(method, checkpoint, slot):
        nonlocal backend
        loading = 0.
        if backend is None:
            backend = create_backend(plan, root/'evaluation_native', card='A')
            loading = backend.loading_s
        publication = ledger.call({'activation': 1}, 'publish_' + method,
                                  backend.publish, checkpoint)
        return backend, dict(publication=publication, loading_s=loading)

    def terminate(signum, frame):
        # The native worker owns a separate session. Raise through the existing
        # execution STATUS/ledger paths, then close it in our owning finally.
        # A repeated termination must not interrupt that cleanup.
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        if backend is not None:
            backend.failed = True  # Do not issue a work-receipt RPC after stop.
        raise KeyboardInterrupt('Serving phase terminated by SIGTERM')

    previous_handler = signal.signal(signal.SIGTERM, terminate)
    try:
        try:
            result = execute(plan, root/'evaluation', inputs['evaluation_requests'],
                inputs['warmup_requests'], read(plan['canonicals']), read(plan['warmup_canonicals']),
                checkpoints, activate=activate, boundary=guarded, ledger=ledger)
        finally:
            if backend is not None:
                try:
                    if not backend.failed:
                        write_json(root/'SERVING_PHYSICAL_WORK.json', backend._call('work_receipt'))
                finally:
                    signal.signal(signal.SIGTERM, signal.SIG_IGN)
                    backend.close()
    finally:
        signal.signal(signal.SIGTERM, previous_handler)
    work = work_summary(root/'SERVING_WORK.jsonl')
    expected = {'production.scored_generation': 384, 'production.warmup_generation': 12,
                'production.activation': 6}
    if work['unresolved'] or work['attempted'] != expected or work['completed'] != expected:
        raise ValueError('Final serving physical work differs from the fixed schedule')
    rows = [json.loads(line) for line in (root/'evaluation/MEASUREMENTS.jsonl').read_text().splitlines()]
    summary = summarize_candidate(rows)
    write_json(root/'evaluation/SUMMARY.json', summary)
    write_json(root/'evaluation/ENDPOINTS.json', dict(checkpoints=checkpoints,
        execution_commit=plan['execution_commit'], loaded_weights_checked=True,
        count_policy='One deterministic trajectory per request; no historical call-count gate'))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True)
    run(read(parser.parse_args().plan))
