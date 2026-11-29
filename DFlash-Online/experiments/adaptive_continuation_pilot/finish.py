"""CPU-only completion checks and final tables for the fixed three-arm pilot."""

import argparse
from collections import Counter
import json
from pathlib import Path
import time
import traceback

from .analysis import METHODS, analyze_readouts, summarize_serving
from .report import public_startup, write_report


def read(path):
    return json.loads(Path(path).read_text())


def lines(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def check_ledger(ledger, expected):
    if ledger['pending'] or ledger['attempted'] != expected or ledger['completed'] != expected:
        raise ValueError('Unknown, missing or excess work in operation ledger')


def check_adam(calls):
    expected = Counter({(phase, arm): (1 if phase == 'qualification' else 128)
                        for phase in ('qualification', 'training') for arm in METHODS})
    actual = Counter((row['phase'], row['arm']) for row in calls)
    if (actual != expected or [row['token'] for row in calls] != list(range(387))
            or any(row['status'] != 'completed' for row in calls)):
        raise ValueError('Require 384 production and 3 separately completed disposable Adam steps')
    return dict(production_adam_steps=384, qualification_adam_steps=3, total_adam_applications=387)


def check_startup(receipt):
    expected = dict(response_forwards=2, response_backwards=2, optimizer_steps=0)
    work = receipt['work']
    if (receipt['status'] != 'completed' or receipt['optimizer_steps'] != 0
            or work['attempts'] != expected or work['completed'] != expected
            or any(work['unknown'].values())):
        raise ValueError('Disposable startup must complete 2 forwards/2 backwards and zero Adam steps')


def completion_evidence(plan):
    """Require complete phase receipts before describing gains or publication."""
    root = Path(plan['root'])
    campaign = read(root / 'STATUS.json')
    if campaign['status'] != 'completed':
        raise ValueError('Campaign is incomplete; retain evidence rather than issue a complete report')
    collection = read(root / 'shared/STATUS.json')
    if collection['status'] != 'completed' or collection['completed'] != 128:
        raise ValueError('The immutable shared pool is incomplete')
    check_ledger(read(root / 'shared/WORK.json'), dict(feedback_generation=128, teacher_preparation=128))
    check_ledger(read(root / 'evaluation_work.json'), dict(scored_generation=1152, warmup_generation=36))
    accounting = check_adam(read(root / 'ADAM_LEDGER.json')['calls'])
    qualification = read(plan['qualification_result'])
    if (qualification['status'] != 'passed' or qualification['binding'] != plan['binding']
            or qualification['temporary_adam_steps'] != 3 or qualification['temporary_presentations'] != 6):
        raise ValueError('All three bounded qualification cases must pass')
    cases = {arm: read(root / 'qualification' / arm / 'RESULT.json') for arm in METHODS}
    training = {arm: read(root / 'arms' / arm / 'STATUS.json') for arm in METHODS}
    for arm in METHODS:
        case, receipt = cases[arm], training[arm]
        if case['status'] != 'completed' or case['counters'] != [257, 514] or not case['restoration_exact']:
            raise ValueError('Disposable qualification did not restore its exact parent')
        if (len(case['rows']) != 2 or len(case['coefficient_checks']) != 2
                or any(row['status'] != 'passed' for row in case['coefficient_checks'])
                or not case['native_parameters_and_adam_finite']
                or any(case['actual_work'][key] != 2 for key in
                    ('response_forwards', 'backwards_attempted', 'backwards_completed'))):
            raise ValueError('Qualification work or numerical checks do not reconcile')
        if (receipt['status'] != 'completed'
                or [receipt['global_step'], receipt['presentations'], receipt['completed_event']] != [384, 768, 3]):
            raise ValueError('A final endpoint lacks its complete event-three state')
        event = receipt['training']
        if ([event['start_step'], event['end_step'], event['optimizer_steps'], event['response_presentations']]
                != [256, 384, 128, 256] or len(event['records']) != 256):
            raise ValueError('Production event budget changed')
        if (receipt['actual_work']['response_forwards'] != 256
                or receipt['actual_work']['backwards_attempted'] != 256
                or receipt['actual_work']['backwards_completed'] != 256):
            raise ValueError('Ordinary training work is incomplete or double-counted')
        for startup in (case['startup'], receipt['startup']):
            check_startup(startup)
    evaluation = read(root / 'evaluation/STATUS.json')
    if (evaluation['status'] != 'completed'
            or any(evaluation[key] != 1188 for key in ('planned', 'attempted', 'returned', 'completed_valid'))
            or any(evaluation[key] != 0 for key in ('invalid', 'unknown', 'unattempted'))
            or evaluation['pending'] is not None):
        raise ValueError('The serving comparison has incomplete or invalid executions')
    bindings = read(plan['diagnostic_bindings'])['features']
    expected_ordinals = {row['ordinal'] for row in bindings}
    readout_status = {}
    for endpoint in ('parent', *METHODS):
        statuses = [read(root / 'readouts' / endpoint / f'STATUS_gpu{shard}.json') for shard in (0, 1)]
        if any(row['status'] != 'completed' or row['unattempted_response_reads'] != 0
               or row['unattempted_response_forwards'] != 0 for row in statuses):
            raise ValueError('An endpoint readout is incomplete')
        if set().union(*(set(row['completed_ordinals']) for row in statuses)) != expected_ordinals:
            raise ValueError('Readout shards lost a response')
        if sum(len(row['completed_ordinals']) for row in statuses) != 128:
            raise ValueError('Readout shards duplicated a response')
        work = Counter()
        for row in statuses:
            work.update(row['work'])
        expected_forwards = sum(bool(row['anchors']) for row in bindings)
        if (work['response_reads_completed'] != 128 or work['draft_forwards_attempted'] != expected_forwards
                or work['draft_forwards_completed'] != expected_forwards
                or any(work[key] != 0 for key in ('backwards', 'optimizer_steps', 'teacher_forwards',
                                                'feedback_generations', 'serving_generations'))):
            raise ValueError('Readout work exceeds the forward-only fixed schedule')
        closures = [read(root / 'readouts' / endpoint / f'ENDPOINT_STATE_gpu{shard}.json') for shard in (0, 1)]
        if any(row['status'] != 'passed' or not row['parameters_unchanged'] or not row['modes_unchanged']
               or row['optimizer_created'] for row in closures):
            raise ValueError('Readout closure did not preserve endpoint state')
        readout_status[endpoint] = dict(work=dict(work), shards=statuses,
            loading=[read(root / 'readouts' / endpoint / f'LOADING_gpu{shard}.json') for shard in (0, 1)],
            closures=closures)
    accounting.update(shared_feedback=128, teacher_preparations=128,
        production_presentations=768, qualification_presentations=6,
        startup_response_forwards=12, startup_backwards=12, startup_adam_steps=0,
        readout_response_reads=512,
        readout_response_forwards=4 * sum(bool(row['anchors']) for row in bindings),
        scored_generations=1152, warmup_generations=36, serving_activations=18)
    return dict(accounting=accounting, training=training, qualification=cases,
        collection=collection, evaluation=evaluation, readouts=readout_status, bindings=bindings,
        clock=read(root / 'CLOCK.json'))


def run(plan, output, *, recommendation=None):
    started = time.perf_counter()
    root, output = Path(plan['root']), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    try:
        evidence = completion_evidence(plan)
        model = read(plan['discount_model'])
        bindings = evidence['bindings']
        receipts = {endpoint: {binding['record_id']: read(root / 'readouts' / endpoint / f"{binding['ordinal']:03d}.json")
                               for binding in bindings} for endpoint in ('parent', *METHODS)}
        scoring = {binding['record_id']: read(root / 'readouts/parent' / f"SCORING_{binding['ordinal']:03d}.json")
                   for binding in bindings}
        mechanism = analyze_readouts(bindings, receipts['parent'],
            {arm: receipts[arm] for arm in METHODS}, model, parent_scoring=scoring)
        measurements = lines(root / 'evaluation/MEASUREMENTS.jsonl')
        serving = summarize_serving(measurements)
        # This helper streams CPU safetensor pairs; it builds no model/optimizer.
        from .native import compare_exports
        export_comparison = compare_exports(plan)
        write_report(output, plan, serving, mechanism['mechanism'], mechanism['prediction'],
            evidence['training'], model, measurement_rows=measurements,
            recommendation=recommendation, parent_scoring=scoring)
        costs = dict(clock=evidence['clock'], collection=evidence['collection'],
            qualification={arm: {key: row.get(key) for key in ('wall_s', 'loading_s', 'startup', 'actual_work')}
                           for arm, row in evidence['qualification'].items()},
            readouts=evidence['readouts'], evaluation=evidence['evaluation'],
            activations=lines(root / 'evaluation/ACTIVATIONS.jsonl'),
            note='Phase wall, startup/loading and nested work costs overlap; do not sum them as disjoint timers')
        write(root / 'ANALYSIS_COSTS.json', costs)
        features = read(plan['feature_manifest'])
        feedback_costs = [read(path) for path in (root / 'shared/loop/serving').glob('*.costs.json')]
        if len(features) != 128 or len(feedback_costs) != 128:
            raise ValueError('Collection costs do not cover all 128 shared responses')
        public_costs = dict(
            campaign={key: evidence['clock'].get(key) for key in ('elapsed_s', 'occupied_card_s')},
            phases=[{key: row.get(key) for key in ('phase', 'shard', 'started_epoch', 'ended_epoch', 'exit_code')}
                    for row in evidence['clock']['processes']],
            collection={**{key: evidence['collection'].get(key) for key in ('wall_s', 'loading_s', 'completed')},
                'teacher_preparation_s': sum(row['preparation']['teacher_preparation_s'] for row in features),
                'feature_persistence_s': sum(row['preparation'].get('feature_persistence_s', 0) for row in features),
                'serving': {key: sum(row[key] for row in feedback_costs) for key in
                    ('serve_call_s', 'buffer_persistence_s', 'generation_validation_and_recording_s',
                     'native_request_latency_s')}},
            qualification={arm: {**row, 'startup': public_startup(row['startup'])}
                           for arm, row in costs['qualification'].items()},
            readouts={endpoint: dict(work=row['work'],
                wall_s_by_shard=[part['elapsed_s'] for part in row['shards']],
                loading_s_by_shard=[part['wall_s'] for part in row['loading']],
                parent_scoring_s=sum(part.get('parent_scoring_s', 0) for part in row['shards']),
                peak_allocated_bytes_by_shard=[part['process_peak_allocated_bytes'] for part in row['closures']],
                peak_reserved_bytes_by_shard=[part['process_peak_reserved_bytes'] for part in row['closures']])
                for endpoint, row in evidence['readouts'].items()},
            evaluation=evidence['evaluation'],
            activations=[dict(activation=row['activation'], method=row['method'],
                loading_s=row['loading_s'], activation_s=row['publication']['activation_s'])
                for row in costs['activations']],
            export_comparison_s=export_comparison['wall_s'],
            note=costs['note'])
        write(output / 'COST_ACCOUNTING.json', public_costs)
        write(output / 'EXPORT_COMPARISON.json', {key: value for key, value in export_comparison.items() if key != 'sources'})
        write(output / 'WORK_ACCOUNTING.json', evidence['accounting'])
        with (output / 'REPORT.md').open('a') as stream:
            stream.write('Qualification wall time was ' + ', '.join(
                f"{arm} {row['wall_s']:.3f} seconds" for arm, row in costs['qualification'].items())
                + '. The eight readout processes occupied '
                + f"{sum(sum(row['wall_s_by_shard']) for row in public_costs['readouts'].values()):.3f} "
                + 'summed process-seconds; parallel shard times are not campaign elapsed time.\n')
        # The full paired inputs remain in the private run; public tables use ordinals.
        write(root / 'FINAL_ANALYSIS.json', dict(serving=serving, **mechanism,
            execution_commit=plan['execution_commit'], accounting=evidence['accounting']))
        result = dict(status='completed', execution_commit=plan['execution_commit'],
            new_model_work=0, cpu_analysis_s=time.perf_counter() - started,
            public_report=str(output / 'REPORT.md'), accounting=evidence['accounting'])
        write(output / 'COMPLETION.json', result)
        return result
    except BaseException as error:
        write(root / f'ANALYSIS_FAILED_{time.time_ns()}.json', dict(status='failed', error=repr(error),
            traceback=traceback.format_exc(), new_model_work=0))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--recommendation', type=Path)
    arguments = parser.parse_args()
    run(read(arguments.plan), arguments.output,
        recommendation=read(arguments.recommendation) if arguments.recommendation else None)


if __name__ == '__main__':
    main()
