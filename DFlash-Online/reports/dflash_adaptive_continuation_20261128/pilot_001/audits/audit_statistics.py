"""Independent CPU arithmetic audit; imports no experimental analysis code.

This reviewer also authored the production analysis. The calculations below are
independently expressed against retained records, but reviewer independence and
blinding are not claimed. This is not a raw-token/model/source provenance audit.
"""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import time
import traceback

import numpy as np


ARMS = ('TAIL', 'CONST', 'ADAPT')
CONTRASTS = (('ADAPT', 'CONST'), ('ADAPT', 'TAIL'), ('CONST', 'TAIL'))
TIMES = ('request_latency_s', 'native_generate_s', 'cache_maintenance_s')
COUNTS = ('verification_calls', 'output_tokens', 'committed_progress',
          'native_accepted_draft_tokens', 'accepted_draft_tokens')
METRICS = ('Y_full', 'beyond_K', 'crossed_next', 'useful_repair', 'lost_prefix')
ROLES = ('HIGH', 'LOW', 'NO_ERROR')
SEED = 20261128


def read(path):
    return json.loads(Path(path).read_text())


class Checks:
    def __init__(self):
        self.count = 0
        self.failures = []

    def equal(self, label, actual, expected):
        self.count += 1
        if isinstance(expected, (float, np.floating)):
            valid = np.isfinite(actual) and np.isclose(actual, expected, rtol=1e-10, atol=1e-10)
        else:
            valid = actual == expected
        if not valid:
            self.failures.append(dict(check=label, actual=actual, expected=expected))

    def require(self, label, condition):
        self.equal(label, bool(condition), True)

    def estimate(self, label, point, samples, reported):
        self.equal(label + '.value', float(point), reported['value'])
        bounds = np.quantile(samples, [.025, .975], method='linear')
        for i in range(2):
            self.equal(label + f'.ci95[{i}]', float(bounds[i]), reported['ci95'][i])


def audit_serving(rows, panel, result, public, checks):
    requests = panel['evaluation_requests']
    sealed = [row['request_id'] for row in requests]
    warmups = {row['request_id'] for row in panel['warmup_requests']}
    checks.equal('sealed.request_count', len(set(sealed)), 128)
    checks.equal('serving.total_rows', len(rows), 1188)
    checks.equal('serving.scored_rows', sum(row['phase'] == 'scored' for row in rows), 1152)
    checks.equal('serving.warmup_rows', sum(row['phase'] == 'warmup' for row in rows), 36)
    checks.equal('serving.physical_cards', len({row['physical_gpu_uuid'] for row in rows}), 1)
    indexed = defaultdict(list)
    activations = defaultdict(list)
    for ordinal, row in enumerate(rows):
        checks.require(f'row{ordinal}.valid', row['valid_measurement'] is True and not row['errors'])
        activations[row['activation']].append(row)
        if row['phase'] == 'scored':
            indexed[row['request_id'], row['method']].append(row)
    checks.equal('serving.activations', sorted(activations), list(range(18)))
    for slot in range(18):
        repeat, within = divmod(slot, 6)
        group, position = divmod(within, 3)
        rotation = ARMS[repeat:] + ARMS[:repeat]
        expected_arm = (rotation if group == 0 else rotation[::-1])[position]
        records = activations[slot]
        checks.require(f'activation{slot}.order', all(
            row['repeat'] == repeat and row['group'] == group and row['method'] == expected_arm
            for row in records))
        checks.equal(f'activation{slot}.scored_order',
            [row['request_id'] for row in records if row['phase'] == 'scored'], sealed[group*64:(group+1)*64])
        checks.equal(f'activation{slot}.warmups',
            {row['request_id'] for row in records if row['phase'] == 'warmup'}, warmups)
    order = sorted(sealed)
    checks.equal('serving.bootstrap_order', order, result['bootstrap']['input_order'])
    checks.equal('serving.request_coverage', set(indexed), {(key, arm) for key in sealed for arm in ARMS})
    arrays = {arm: {key: np.zeros(128) for key in (*TIMES, *COUNTS)} for arm in ARMS}
    repeat_times = {arm: {key: np.zeros((128, 3)) for key in TIMES} for arm in ARMS}
    terminations = {arm: Counter() for arm in ARMS}
    for i, request in enumerate(order):
        endpoints = []
        for arm in ARMS:
            repetitions = sorted(indexed[request, arm], key=lambda row: row['repeat'])
            checks.equal(f'request{i}.{arm}.repeats', [row['repeat'] for row in repetitions], [0, 1, 2])
            first = repetitions[0]
            endpoints.append((first['output_tokens'], first['finish_reason']))
            terminations[arm][first['finish_reason']] += 1
            for key in (*COUNTS, 'finish_reason', 'checkpoint_id', 'source_id'):
                checks.require(f'request{i}.{arm}.{key}.constant', all(row[key] == first[key] for row in repetitions))
            checks.equal(f'request{i}.{arm}.progress', first['committed_progress'], first['output_tokens'] - 1)
            checks.equal(f'request{i}.{arm}.accepted', first['native_accepted_draft_tokens'],
                         first['committed_progress'] - first['verification_calls'])
            for key in COUNTS:
                arrays[arm][key][i] = first[key]
            for key in TIMES:
                value = [row[key] for row in repetitions]
                checks.require(f'request{i}.{arm}.{key}.finite',
                               all(np.isfinite(x) and x >= 0 for x in value))
                repeat_times[arm][key][i] = value
                arrays[arm][key][i] = sum(value) / 3
        checks.require(f'request{i}.paired_termination', len(set(endpoints)) == 1)
    draws = np.random.Generator(np.random.PCG64(SEED)).integers(128, size=(10000, 128))
    checks.equal('serving.bootstrap_draw_identity', hashlib.sha256(draws.astype('<i8').tobytes()).hexdigest(),
                 result['bootstrap']['draw_sha256'])
    for arm in ARMS:
        for key, values in arrays[arm].items():
            checks.equal(f'{arm}.{key}.sum', float(sum(values)), result['totals'][arm][key])
        for key in TIMES:
            for repeat in range(3):
                checks.equal(f'{arm}.{key}.repeat{repeat}', float(repeat_times[arm][key][:, repeat].sum()),
                             result['totals'][arm]['repeat_totals'][key][repeat])
        for reason in ('eos', 'length'):
            checks.equal(f'{arm}.{reason}', terminations[arm][reason], result['totals'][arm]['termination_counts'][reason])
    for candidate, baseline in CONTRASTS:
        name = candidate + '_vs_' + baseline
        reported = result['contrasts'][name]
        for metric in (*TIMES, 'verification_calls'):
            a, b = arrays[candidate][metric], arrays[baseline][metric]
            sign = -1 if metric == 'verification_calls' else 1
            key = 'verification_call_reduction_pct' if sign == -1 else metric + '_degradation_pct'
            estimates = sign * 100 * (a[draws].sum(axis=1) / b[draws].sum(axis=1) - 1)
            checks.estimate(name + '.' + key, sign * 100 * (a.sum() / b.sum() - 1), estimates, reported[key])
        delta = arrays[baseline]['verification_calls'] - arrays[candidate]['verification_calls']
        for key, value in dict(wins=int(sum(delta > 0)), regressions=int(sum(delta < 0)), ties=int(sum(delta == 0)),
            gross_calls_saved=int(sum(delta[delta > 0])), gross_calls_added=int(-sum(delta[delta < 0])),
            net_calls_saved=int(sum(delta))).items():
            checks.equal(name + '.' + key, value, reported[key])
    for arm in ('CONST', 'ADAPT'):
        latency = result['contrasts'][arm + '_vs_TAIL']['request_latency_s_degradation_pct']
        flags = dict(observed_rule_met=latency['value'] <= .1,
            degradation_bound_supported=latency['ci95'][1] <= .1, speed_improvement_supported=latency['ci95'][1] < 0)
        checks.equal(arm + '.practical', flags, result['practical'][arm])
    with (public / 'PER_REQUEST.csv').open() as stream:
        table = list(csv.DictReader(stream))
    checks.equal('public.request_rows', len(table), 128)
    for i, row in enumerate(table):
        checks.equal(f'public.request{i}.ordinal', int(row['request_ordinal']), i)
        for arm in ARMS:
            for key in (*TIMES, *COUNTS):
                checks.equal(f'public.request{i}.{arm}.{key}', float(row[arm + '_' + key]), float(arrays[arm][key][i]))


def prefix(block):
    valid = block['valid']
    m = sum(valid)
    if valid != [False] + [True] * m + [False] * (15 - m):
        raise ValueError('Noncontiguous native validity')
    correct = [block['labels'][j] == block['proposals'][j] for j in range(1, m + 1)]
    first = next((j for j, value in enumerate(correct, 1) if not value), -1)
    length = m if first < 0 else first - 1
    stop = m if first < 0 else next((j - 1 for j in range(first + 1, m + 1) if not correct[j - 1]), m)
    return m, length, first, stop, correct


def audit_readouts(root, bindings, result, prediction, model, checks):
    order = sorted(row['record_id'] for row in bindings)
    checks.equal('readout.responses', len(set(order)), 128)
    response_index = {key: i for i, key in enumerate(order)}
    keys = ('blocks', 'origin_errors', 'next_error_eligible', *METRICS)
    totals = {arm: {role: {key: np.zeros(128) for key in keys} for role in ROLES} for arm in ARMS}
    followers = []
    for binding in bindings:
        ordinal, record_id = binding['ordinal'], binding['record_id']
        i = response_index[record_id]
        receipts = {arm: read(root / 'readouts' / arm / f'{ordinal:03d}.json') for arm in ('parent', *ARMS)}
        scores = read(root / 'readouts/parent' / f'SCORING_{ordinal:03d}.json')
        forecasts = {(row['anchor'], row['position']): row for row in scores['followers']}
        used = set()
        for arm, receipt in receipts.items():
            checks.require(f'readout{ordinal}.{arm}.binding', receipt['status'] == 'passed'
                and receipt['record_id'] == record_id and receipt['anchors'] == binding['anchors']
                and len(receipt['blocks']) == len(binding['anchors']))
        for block_index, anchor in enumerate(binding['anchors']):
            original = receipts['parent']['blocks'][block_index]
            m, length, first, stop, correct = prefix(original)
            role = 'NO_ERROR' if first < 0 else 'HIGH' if stop > first else 'LOW'
            for arm in ARMS:
                after = receipts[arm]['blocks'][block_index]
                checks.require(f'block{ordinal}.{block_index}.{arm}.labels',
                    after['labels'] == original['labels'] and after['valid'] == original['valid'])
                child = prefix(after)[1]
                values = dict(blocks=1, origin_errors=int(first > 0), next_error_eligible=int(stop < m),
                    Y_full=child-length, beyond_K=max(0, child-stop), crossed_next=int(stop < m and child > stop),
                    useful_repair=int(first > 0 and child >= first), lost_prefix=max(0, length-child))
                for key, value in values.items():
                    totals[arm][role][key][i] += value
            if role == 'HIGH':
                child = prefix(receipts['TAIL']['blocks'][block_index])[1]
                for j in range(stop + 1, m + 1):
                    if correct[j - 1]:
                        key = anchor, j
                        forecast = forecasts[key]
                        used.add(key)
                        checks.equal(f'forecast{ordinal}.{block_index}.{j}.constant',
                                     forecast['rho_CONST'], float(np.float32(model['constant'])))
                        followers.append(dict(record_id=record_id, ordinal=ordinal, anchor=anchor, position=j,
                            target=int(child >= j), CONST=forecast['rho_CONST'], ADAPT=forecast['rho_ADAPT']))
        checks.equal(f'forecasts{ordinal}.eligible_keys', used, set(forecasts))
    draws = np.random.Generator(np.random.PCG64(SEED)).integers(128, size=(2000, 128))
    checks.equal('mechanism.responses', len(order), result['responses'])
    for role in ROLES:
        for arm in ARMS:
            expected = result['groups'][role]['totals'][arm]
            for key, values in totals[arm][role].items():
                checks.equal(f'{role}.{arm}.{key}', int(values.sum()), expected[key])
            for key, numerator, denominator in (('useful_repair_rate', 'useful_repair', 'origin_errors'),
                                                ('crossed_next_rate', 'crossed_next', 'next_error_eligible')):
                num, den = totals[arm][role][numerator].sum(), totals[arm][role][denominator].sum()
                checks.equal(f'{role}.{arm}.{key}', float(num / den) if den else None, expected[key])
        for candidate, baseline in CONTRASTS:
            name = candidate + '_vs_' + baseline
            for key in METRICS:
                delta = totals[candidate][role][key] - totals[baseline][role][key]
                expected = result['groups'][role]['contrasts'][name][key]
                checks.equal(f'{role}.{name}.{key}.total', float(delta.sum()), expected['total'])
                checks.estimate(f'{role}.{name}.{key}', delta.mean(), delta[draws].mean(axis=1), expected['mean_per_response'])
    audit_prediction(followers, prediction, checks)
    return dict(diagnostic_responses=len(order), matched_blocks=int(sum(
        totals['TAIL'][role]['blocks'].sum() for role in ROLES)), eligible_followers=len(followers))


def audit_prediction(followers, reported, checks):
    if not followers:
        checks.equal('prediction.empty_status', reported['status'], 'unavailable')
        return
    by_response = defaultdict(lambda: defaultdict(list))
    for row in followers:
        by_response[row['record_id']][row['anchor']].append(row)
    checks.equal('prediction.followers', len(followers), reported['eligible_rows'])
    checks.equal('prediction.responses', len(by_response), reported['eligible_responses'])
    checks.equal('prediction.blocks', sum(len(blocks) for blocks in by_response.values()), reported['eligible_blocks'])
    published = {(row['response_ordinal'], row['anchor'], row['position']): row for row in reported['predictions']}
    response_losses = {arm: {key: [] for key in ('log_loss', 'brier')} for arm in ('CONST', 'ADAPT')}
    for record_id, blocks in sorted(by_response.items()):
        per_response = {arm: {key: [] for key in ('log_loss', 'brier')} for arm in ('CONST', 'ADAPT')}
        for rows in blocks.values():
            for row in rows:
                public = published[row['ordinal'], row['anchor'], row['position']]
                checks.equal('prediction.target', row['target'], public['target'])
                checks.equal('prediction.weight', 1 / (len(by_response)*len(blocks)*len(rows)), public['sample_weight'])
                for arm in ('CONST', 'ADAPT'):
                    checks.equal('prediction.saved_forecast', row[arm], public['rho_' + arm])
                    checks.require('prediction.probability', np.isfinite(row[arm]) and 0 <= row[arm] <= 1)
            y = np.asarray([row['target'] for row in rows], dtype=np.float64)
            for arm in ('CONST', 'ADAPT'):
                p = np.asarray([row[arm] for row in rows], dtype=np.float64)
                clipped = np.clip(p, 1e-12, 1 - 1e-12)
                per_response[arm]['log_loss'].append(float(np.mean(-y*np.log(clipped) - (1-y)*np.log1p(-clipped))))
                per_response[arm]['brier'].append(float(np.mean((p-y)**2)))
        for arm in ('CONST', 'ADAPT'):
            for key in ('log_loss', 'brier'):
                response_losses[arm][key].append(float(np.mean(per_response[arm][key])))
    size = len(by_response)
    draws = np.random.Generator(np.random.PCG64(SEED)).integers(size, size=(2000, size))
    for key in ('log_loss', 'brier'):
        for arm in ('CONST', 'ADAPT'):
            checks.equal(f'prediction.{arm}.{key}', float(np.mean(response_losses[arm][key])), reported['metrics'][arm][key])
        delta = np.asarray(response_losses['CONST'][key]) - response_losses['ADAPT'][key]
        checks.estimate('prediction.improvement.' + key, delta.mean(), delta[draws].mean(axis=1), reported['ADAPT_over_CONST'][key])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', type=Path, required=True)
    parser.add_argument('--report-root', type=Path, required=True)
    parser.add_argument('--evaluation-inputs', type=Path, required=True)
    parser.add_argument('--discount-model', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    started, checks = time.perf_counter(), Checks()
    receipt = dict(status='running', scope='Independent CPU arithmetic; no raw-token or training-state audit',
        independence='Audit author also wrote production analysis; separate calculations, shared handoff/context, no blinding',
        imports_experimental_analysis=False, new_model_work=0,
        numeric_receipt_comparison=dict(relative_tolerance=1e-10, absolute_tolerance=1e-10,
            scope='CPU report serialization/arithmetic only; no scientific numerical gate is changed'))
    try:
        result = read(args.run_root / 'FINAL_ANALYSIS.json')
        rows = [json.loads(line) for line in (args.run_root / 'evaluation/MEASUREMENTS.jsonl').read_text().splitlines()]
        audit_serving(rows, read(args.evaluation_inputs), result['serving'], args.report_root, checks)
        receipt['cohort'] = audit_readouts(args.run_root, read(args.run_root / 'mechanism/BINDINGS.json')['features'],
            result['mechanism'], result['prediction'], read(args.discount_model), checks)
        for filename, key in (('SERVING_SUMMARY.json', 'serving'), ('MECHANISM_SUMMARY.json', 'mechanism'),
                              ('PREDICTION_SUMMARY.json', 'prediction')):
            public = read(args.report_root / filename)
            for name, value in public.items():
                checks.equal(filename + '.' + name, value, result[key][name])
        receipt.update(status='passed' if not checks.failures else 'failed', execution_commit=result['execution_commit'])
    except BaseException as error:
        receipt.update(status='failed', error=repr(error), traceback=traceback.format_exc())
    finally:
        receipt.update(checks=checks.count, failures=checks.failures, cpu_wall_s=time.perf_counter()-started)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x') as stream:
            json.dump(receipt, stream, indent=2, allow_nan=False, default=lambda x: sorted(x) if isinstance(x, set) else x)
            stream.write('\n')
    if receipt['status'] != 'passed':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
