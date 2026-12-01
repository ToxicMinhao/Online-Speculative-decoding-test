"""Fit three causal HIGH/LOW predictors and replay four coefficient views on CPU."""

import argparse
import csv
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

import numpy as np
import torch

from experiments.adapt_online_refresh_pilot.predictor import fixed_scaler_fit
from experiments.continuation_credit_cpu.prediction import _sample_weights
from online_feedback.adaptive_continuation import FEATURE_NAMES, FrozenDiscount
from .records import load_transitions
from .allocation import score_response
from .analysis import predictive_metrics, summarize_allocations


BASE_COMMIT = 'e7ce43359836065af41669fc665eb1872dfc6cd9'
ORDER = ('D0', 'D4', 'D5', 'D6', 'D7')


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def write_csv(path, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=keys, lineterminator='\n')
        writer.writeheader()
        writer.writerows({key: json.dumps(value, separators=(',', ':'))
                         if isinstance(value, (list, dict)) else value
                         for key, value in row.items()} for row in rows)


def cohort_rows(transitions, scored_blocks):
    """Coverage includes empty and no-error blocks, not just fitted followers."""
    output = []
    pools = list(transitions.items())
    pools += [('POOLED_ALL', {'responses': [r for t in transitions.values() for r in t['responses']]})]
    pools += [('POOLED_HELD_OUT', {'responses': [r for name in ORDER[2:]
                                              for r in transitions[name]['responses']]})]
    positive = {(r['record_id'], r['anchor']) for r in scored_blocks
                if r['view'] == 'JOINT_SOFT' and r['score'] > 0}
    for transition, data in pools:
        responses = data['responses']
        for role in ('HIGH', 'LOW', 'NO_ERROR'):
            blocks = [b for response in responses for b in response['blocks'] if b['role'] == role]
            followers = [f for response in responses for f in response['followers'] if f['role'] == role]
            keys = {(r['record_id'], r['anchor']) for r in followers}
            weights = _sample_weights(followers) if followers else np.array([])
            prevalence = float(weights @ np.array([f['target'] for f in followers])) if followers else None
            output.append(dict(transition=transition, role=role, recorded_responses=len(responses),
                blocks=len(blocks), eligible_followers=len(followers), eligible_blocks=len(keys),
                eligible_responses=len({f['record_id'] for f in followers}),
                reached_followers=sum(f['target'] for f in followers), weighted_target_prevalence=prevalence,
                positive_support_blocks=len({(f['record_id'], f['anchor']) for f in followers if f['w'] > 0}),
                positive_joint_score_blocks=sum((b['record_id'], b['anchor']) in positive for b in blocks)
                    if transition in ORDER[2:] or transition == 'POOLED_HELD_OUT' else None,
                useful_repairs=sum(bool(b['useful_repair']) for b in blocks),
                repair_denominator=sum(b['has_error'] for b in blocks),
                crossed_next=sum(b['crossed_next'] for b in blocks),
                crossing_denominator=sum(b['has_error'] and b['K'] < b['m'] for b in blocks),
                lost_prefix_occurrences=sum(b['lost_prefix'] for b in blocks),
                net_prefix_occurrences=sum(b['Y_full'] for b in blocks)))
    return output


def predict_rows(rows, joint, current, constant):
    if not rows:
        return []
    values = torch.tensor([row['features'] for row in rows], dtype=torch.float32)
    joint_probability = FrozenDiscount('ADAPT', joint)(values).tolist()
    current_probability = FrozenDiscount('ADAPT', current)(values).tolist()
    return [dict(row, joint_probability=p, current_probability=q,
                 constant_probability=float(np.float32(constant)))
            for row, p, q in zip(rows, joint_probability, current_probability, strict=True)]


def replay(transitions, p0, current_models, output):
    """The target transition is scored before its labels enter the next fit."""
    history, model, models, predictions, block_rows, response_rows, checks = [], None, [], [], [], [], []
    for transition in ORDER[:2]:
        history.extend(f for r in transitions[transition]['responses'] for f in r['followers'])
    for transition in ORDER[2:]:
        event = int(transition[1:])
        earlier = ORDER[:ORDER.index(transition)]
        missing_history = [name for name in earlier if transitions[name]['missing']]
        rows = [f for r in transitions[transition]['responses'] for f in r['followers']]
        assert all(row['transition'] in earlier for row in history)
        if missing_history:
            candidate, fit = None, dict(status='unavailable', reason='incomplete earlier paired records',
                                       missing_transitions=missing_history)
        else:
            candidate, fit = fixed_scaler_fit(history, p0)
        if candidate is not None:
            model = candidate
            model['scope'] = 'Causal cumulative HIGH+LOW fit; fixed original P0 scaler'
        low = [row for row in history if row['role'] == 'LOW']
        constant = float(_sample_weights(low) @ np.array([row['target'] for row in low])) if low else None
        available = model is not None and constant is not None and not missing_history
        models.append(dict(evaluation_transition=transition, fitting_transitions=list(earlier),
            fit=fit, joint_model=model if available else None, low_constant=constant,
            inherited_last_valid=candidate is None and available,
            status='available' if available else 'unavailable',
            fitting_rows=len(history), current_version=f'P{event}'))
        if available:
            current = current_models[transition]
            predicted = predict_rows(rows, model, current, constant)
            predictions.extend(predicted)
            for response in transitions[transition]['responses']:
                blocks, pools, checked = score_response(response['before'], current, model, constant)
                identity = {key: response[key] for key in (
                    'transition', 'record_id', 'source_record_id', 'source_index', 'response_ordinal')}
                block_rows.extend(dict(row, **identity) for row in blocks)
                response_rows.extend(dict(row, **identity) for row in pools)
                checks.append(dict(identity, **checked))
            # Forecasts and model are durable before appending held-out labels.
            write_csv(output / 'FOLLOWER_PREDICTIONS.csv', predictions)
        write_json(output / 'MODELS.json', dict(feature_names=list(FEATURE_NAMES), stages=models))
        history.extend(rows)
        print(json.dumps(dict(transition=transition, status=models[-1]['status'],
                              followers=len(rows), fitting_rows=models[-1]['fitting_rows'])), flush=True)
    return predictions, block_rows, response_rows, models, checks


def current_forecast_parity(transitions, predictions, blocks, pools):
    checked, max_probability_error = 0, 0.0
    checked_allocations, max_allocation_error, max_score_error = 0, 0.0, 0.0
    by_key = {(row['record_id'], row['anchor'], row['position']): row for row in predictions if row['role'] == 'HIGH'}
    current_blocks = {}
    for row in blocks:
        if row['view'] == 'CURRENT':
            current_blocks.setdefault(row['record_id'], []).append(row)
    current_pools = {row['record_id']: row for row in pools if row['view'] == 'CURRENT'}
    for transition in ORDER[2:]:
        for response in transitions[transition]['responses']:
            saved = response.get('saved_forecast')
            if saved is None:
                continue
            for old in saved['followers']:
                key = (response['record_id'], old['anchor'], old['position'])
                if key not in by_key:
                    continue  # An unavailable causal fit has no new forecast.
                new = by_key[key]
                error = abs(new['current_probability'] - old['rho_ONLINE'])
                np.testing.assert_allclose(new['current_probability'], old['rho_ONLINE'], rtol=2e-6, atol=2e-7)
                max_probability_error = max(max_probability_error, error)
                checked += 1
            if response['record_id'] not in current_pools:
                continue
            actual = sorted(current_blocks.get(response['record_id'], []), key=lambda row: row['block_index'])
            old_allocation = saved['allocations'].get('ONLINE', {})
            for field, old_field in (('coefficient', 'coefficients'), ('effective_coefficient', 'effective_coefficients')):
                actual_values = np.array([row[field] for row in actual])
                old_values = np.array(old_allocation.get(old_field, []))
                np.testing.assert_allclose(actual_values, old_values, rtol=5e-6, atol=2e-7)
                max_allocation_error = max(max_allocation_error, float(np.abs(actual_values-old_values).max(initial=0)))
            old_blocks = {row['anchor']: row for row in saved['blocks']}
            for row in actual:
                expected = old_blocks[row['anchor']]['scores']['ONLINE']
                np.testing.assert_allclose(row['score'], expected, rtol=2e-6, atol=2e-7)
                max_score_error = max(max_score_error, abs(row['score']-expected))
            np.testing.assert_allclose(current_pools[response['record_id']]['D_R'], saved['denominator'],
                                       rtol=2e-6, atol=2e-7)
            checked_allocations += 1
    return dict(checked_followers=checked, max_probability_error=max_probability_error,
                relative_tolerance=2e-6, absolute_tolerance=2e-7,
                checked_saved_response_allocations=checked_allocations,
                max_saved_allocation_error=max_allocation_error, max_saved_score_error=max_score_error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('historical-root', 'refresh-root', 'cumulative-root', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--execution-commit', default=None)
    args = parser.parse_args()
    torch.set_num_threads(2)
    started = time.perf_counter()
    args.output.mkdir(parents=True, exist_ok=False)
    commit = args.execution_commit or subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    run = dict(status='running', scientific_reference=BASE_COMMIT, execution_commit=commit,
        command=[sys.executable, '-m', 'experiments.adapt_low_continuation_cpu.run', *sys.argv[1:]],
        inputs={key: str(getattr(args, key)) for key in ('historical_root', 'refresh_root', 'cumulative_root')},
        cpu_threads=torch.get_num_threads(), cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
        new_model_forwards=0, checkpoint_loads=0, optimizer_steps=0, generations=0,
        bootstrap=dict(draws=2000, generator='PCG64', seed=20261201,
                       unit='whole response, paired; stratified by event for pooled results'))
    write_json(args.output / 'RUN.json', run)
    try:
        transitions, record_checks = load_transitions(args.historical_root, args.refresh_root, args.cumulative_root)
        p0_path = args.cumulative_root / 'sealed/DISCOUNT_MODEL.json'
        p0 = json.loads(p0_path.read_text())
        current_paths = {f'D{event}': args.cumulative_root / f'report/P{event}.json' for event in (5, 6, 7)}
        current = {key: json.loads(path.read_text()) for key, path in current_paths.items()}
        run['predictor_inputs'] = dict(P0=str(p0_path), **{k: str(v) for k, v in current_paths.items()})
        predictions, blocks, pools, models, allocation_checks = replay(transitions, p0, current, args.output)
        parity = current_forecast_parity(transitions, predictions, blocks, pools)
        metrics, reliability = predictive_metrics(predictions)
        allocation = summarize_allocations(blocks, pools)
        tables = dict(COHORTS=cohort_rows(transitions, blocks), PREDICTIVE_METRICS=metrics,
            LOW_RELIABILITY=reliability, FOLLOWER_PREDICTIONS=predictions,
            ALLOCATION_BLOCKS=blocks, ALLOCATION_POOLS=pools)
        tables.update(allocation)
        for name, rows in tables.items():
            write_csv(args.output / (name + '.csv'), rows)
        complete = all(not item['missing'] for item in transitions.values()) and all(
            row['status'] == 'available' for row in models)
        run.update(status='completed' if complete else 'incomplete', record_checks=record_checks,
                   current_forecast_parity=parity, allocation_checks=allocation_checks,
                   coverage={key: dict(responses=len(value['responses']), missing=value['missing'])
                             for key, value in transitions.items()},
                   fit_attempts=len(models), successful_fits=sum(x['fit']['status'] == 'fitted' for x in models),
                   completed_heldout_responses=len(pools) // 4, output_tables={name: len(rows) for name, rows in tables.items()})
    except Exception as error:
        run.update(status='failed', error=repr(error))
        raise
    finally:
        run.update(runtime_s=time.perf_counter() - started,
                   peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
        write_json(args.output / 'RUN.json', run)
    print(json.dumps({k: run[k] for k in ('status', 'runtime_s', 'peak_rss_bytes')}), flush=True)


if __name__ == '__main__':
    main()
