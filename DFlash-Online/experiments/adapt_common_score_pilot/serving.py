"""Fresh retained CURRENT versus new COMMON_SCORE E6 serving; no baseline training."""
import argparse
import json
import signal
from pathlib import Path

from experiments.repair_conditional_kl_pilot.evaluation import (
    _execute_schedule, evaluation_schedule, schedule_summary as _schedule_summary,
)
from experiments.tail_adapt_confirmation.runtime import WorkLedger, read, work_summary
from online_feedback.storage import write_json

ARMS = ('CURRENT', 'COMMON_SCORE')


def schedule(requests):
    return evaluation_schedule(requests, methods=ARMS)


def schedule_summary(entries):
    result = _schedule_summary(entries, methods=ARMS)
    for index, row in enumerate(entries):
        repeat, offset = divmod(index, 4)
        group, position = divmod(offset, 2)
        if (row['repeat'], row['group'], row['method']) != (
                repeat, group, ARMS[((repeat + group) % 2 + position) % 2]):
            raise ValueError('The fixed alternate two-arm order changed')
    return result


def execute(plan, root, requests, warmups, canonicals, warmup_canonicals,
            checkpoints, *, activate, boundary, ledger):
    entries = schedule(requests)
    return _execute_schedule(plan, root, requests, warmups, canonicals,
        warmup_canonicals, checkpoints, activate=activate, boundary=boundary,
        ledger=ledger, methods=ARMS, schedule=entries, balance=schedule_summary(entries),
        schema='adapt_common_score_serving_v1')


def run(plan):
    # Keep native runtime imports out of CPU schedule/analysis checks.
    from experiments.repair_conditional_kl_pilot.campaign import create_backend
    from experiments.repair_conditional_kl_pilot.production import quiet_evaluation
    from .runtime import boundary as resource_boundary
    from .report import summarize_serving

    root = Path(plan['root'])
    if (root/'evaluation').exists():
        raise FileExistsError('Existing evaluation is preserved; reconcile before a new serving attempt')
    inputs = read(plan['evaluation_inputs'])
    locations = {'CURRENT': Path(plan['reference_root']), 'COMMON_SCORE': root}
    endpoints = {arm: read(locations[arm]/'arms'/arm/'STATUS.json') for arm in ARMS}
    for arm, row in endpoints.items():
        if (row['status'], row['events_completed'], row['global_step'], row['presentations']) != (
                'completed', 6, 768, 1536):
            raise ValueError('Serving requires both complete event-six endpoints: ' + arm)
        if not (Path(row['checkpoint'])/'model.safetensors').is_file():
            raise FileNotFoundError('Missing final serving export: ' + arm)
    checkpoints = {arm: row['checkpoint'] for arm, row in endpoints.items()}
    for arm, row in endpoints.items():
        if any(row[key] != plan['endpoints'][arm][key] for key in ('checkpoint','recovery')):
            raise ValueError('Serving endpoint differs from the sealed source mapping: ' + arm)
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
    expected = {'production.scored_generation': 768, 'production.warmup_generation': 24,
                'production.activation': 12}
    if work['unresolved'] or work['attempted'] != expected or work['completed'] != expected:
        raise ValueError('Final serving physical work differs from the fixed schedule')
    rows = [json.loads(line) for line in (root/'evaluation/MEASUREMENTS.jsonl').read_text().splitlines()]
    summary = summarize_serving(rows)
    write_json(root/'evaluation/SUMMARY.json', summary)
    write_json(root/'evaluation/ENDPOINTS.json', dict(checkpoints=checkpoints,
        execution_commit=plan['execution_commit'], loaded_weights_checked=True,
        sources={a:str(locations[a]) for a in ARMS}, new_training_arms=['COMMON_SCORE'],
        count_policy='One deterministic trajectory per request; no historical call-count gate'))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True)
    run(read(parser.parse_args().plan))
