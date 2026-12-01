"""Independent CPU arithmetic audit of COMMON_SCORE forecasts and prefix outcomes.

No production modules, model forwards, checkpoints, or serving records are used.
The author also wrote the production report and shares its context. Independence
here means a separate calculation from raw retained rows, not an independent
researcher or an independent native-model replication.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np

ARMS = ('COMMON_SCORE',)
EVENTS = (5, 6)
SEED = 20261201
DRAWS = 2000
PREFIX_FIELDS = ('L', 'e', 'K', 'm', 'has_error', 'high', 'child_L', 'Y_full',
                 'useful_repair', 'lost_prefix', 'beyond_K', 'crossed_next')
AGGREGATE_FIELDS = ('blocks', 'original_prefix_occurrences', 'repair_opportunities',
                    'lost_prefix_blocks', 'Y_full', 'useful_repair', 'lost_prefix',
                    'beyond_K', 'crossed_next')


def matching_prefix(block):
    """Read native token decisions; the sign of a tied margin is not correctness."""
    labels, proposals, valid = (block[k] for k in ('labels', 'proposals', 'valid'))
    m = sum(valid)
    if len(labels) != 16 or len(proposals) != 16 or valid != [False] + [True]*m + [False]*(15-m):
        raise ValueError('Expected a known seed and contiguous valid proposal positions')
    correct = [proposals[j] == labels[j] for j in range(1, m+1)]
    error_positions = [j for j, matched in enumerate(correct, 1) if not matched]
    e = error_positions[0] if error_positions else -1
    L = e-1 if error_positions else m
    K = error_positions[1]-1 if len(error_positions) > 1 else m
    return dict(L=L, e=e, K=K, m=m, correct=correct,
                high=e > 0 and K > e, has_error=e > 0)


def prefix_pair(before, after):
    if before['labels'] != after['labels'] or before['valid'] != after['valid']:
        raise ValueError('A paired block changed canonical labels or supervised boundary')
    initial, final = matching_prefix(before), matching_prefix(after)
    L, e, K, m, child_L = initial['L'], initial['e'], initial['K'], initial['m'], final['L']
    role = 'HIGH' if initial['high'] else 'LOW' if initial['has_error'] else 'NO_ERROR'
    result = {k: initial[k] for k in ('L', 'e', 'K', 'm', 'has_error', 'high')}
    result.update(role=role, child_L=child_L, Y_full=child_L-L,
                  useful_repair=(child_L >= e if e > 0 else None),
                  lost_prefix=max(0, L-child_L), beyond_K=max(0, child_L-K),
                  crossed_next=K < m and child_L > K)
    followers = {j: int(child_L >= j) for j in range(K+1, m+1)
                 if e > 0 and initial['correct'][j-1]}
    return result, followers


def prefix_totals(rows, arm, event):
    result = []
    for role in ('HIGH', 'LOW', 'NO_ERROR'):
        selected = [r for r in rows if r['role'] == role]
        summary = dict(arm=arm, event=event, role=role, blocks=len(selected),
                       original_prefix_occurrences=sum(r['L'] for r in selected),
                       repair_opportunities=sum(r['has_error'] for r in selected),
                       lost_prefix_blocks=sum(r['lost_prefix'] > 0 for r in selected))
        summary.update({k: sum(r[k] or 0 for r in selected)
                        for k in ('Y_full', 'useful_repair', 'lost_prefix', 'beyond_K', 'crossed_next')})
        result.append(summary)
    return result


def response_statistics(rows, role):
    """Explicit nested means: followers within blocks, blocks within responses."""
    grouped = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if row['role'] == role:
            grouped[row['transition'], row['source_record_id']][row['anchor']].append(row)
    result = []
    reference = 'current_probability' if role == 'HIGH' else 'constant_probability'
    for (transition, source), blocks in sorted(grouped.items()):
        block_means = []
        for anchor, followers in sorted(blocks.items()):
            followers.sort(key=lambda r: r['position'])
            target = np.asarray([r['target'] for r in followers], dtype=float)
            if not np.isin(target, [0, 1]).all():
                raise ValueError('Nonbinary reachability target')
            metrics = {'prevalence': float(target.mean())}
            for name, key in (('joint', 'joint_probability'), ('reference', reference)):
                probability = np.asarray([r[key] for r in followers], dtype=float)
                if not np.isfinite(probability).all() or np.any((probability < 0) | (probability > 1)):
                    raise ValueError('Invalid forecast probability')
                clipped = np.clip(probability, 1e-12, 1-1e-12)
                metrics[name+'_log_loss'] = float(np.mean(-target*np.log(clipped)-(1-target)*np.log1p(-clipped)))
                metrics[name+'_brier'] = float(np.mean((probability-target)**2))
            block_means.append(metrics)
        first = next(iter(blocks.values()))[0]
        result.append(dict(transition=transition, source_record_id=source,
                           source_index=first['source_index'], blocks=len(blocks),
                           followers=sum(len(f) for f in blocks.values()),
                           **{k: float(np.mean([b[k] for b in block_means])) for k in block_means[0]}))
    return result


def draw_responses(responses):
    """Disjoint event panels allow a direct, event-stratified whole-response draw."""
    if len({r['source_record_id'] for r in responses}) != len(responses) or len({r['source_index'] for r in responses}) != len(responses):
        raise ValueError('Expected disjoint event requests; repeated sources require clustered membership strata')
    rng = np.random.Generator(np.random.PCG64(SEED))
    columns = []
    for event in sorted({r['transition'] for r in responses}):
        # The raw source-ID ordering fixes the reproducible index-to-draw map.
        indices = sorted([i for i,r in enumerate(responses) if r['transition'] == event],
                         key=lambda i: responses[i]['source_record_id'])
        local = rng.integers(0, len(indices), size=(DRAWS, len(indices)))
        columns.append(np.asarray(indices)[local])
    return np.concatenate(columns, axis=1)


def prediction_metrics(rows):
    summaries = []
    for transition in ('D5', 'D6', 'POOLED'):
        selected = rows if transition == 'POOLED' else [r for r in rows if r['transition'] == transition]
        for role in ('LOW', 'HIGH'):
            responses = response_statistics(selected, role)
            draws = draw_responses(responses) if responses else None
            for metric in ('log_loss', 'brier'):
                item = dict(transition=transition, role=role,
                            reference='CURRENT' if role == 'HIGH' else 'PAST_LOW_CONSTANT',
                            metric=metric, status='complete' if responses else 'unavailable',
                            eligible_responses=len(responses),
                            eligible_blocks=sum(r['blocks'] for r in responses),
                            eligible_followers=sum(r['followers'] for r in responses))
                if responses:
                    candidate = np.asarray([r['joint_'+metric] for r in responses])
                    reference = np.asarray([r['reference_'+metric] for r in responses])
                    differences = reference-candidate
                    lower, upper = np.quantile(differences[draws].mean(axis=1), [.025, .975])
                    item.update(independent_requests=len(responses), repeated_response_occurrences=0,
                                target_prevalence=float(np.mean([r['prevalence'] for r in responses])),
                                reference_loss=float(reference.mean()), joint_loss=float(candidate.mean()),
                                improvement=float(differences.mean()), ci95_low=float(lower), ci95_high=float(upper),
                                bootstrap_draws=DRAWS, bootstrap_seed=SEED)
                else:
                    item.update(improvement=None, ci95_low=None, ci95_high=None)
                summaries.append(item)
    return summaries


def low_constant(publication, event):
    """Fit-free base rate from past labels only, excluding the event being scored."""
    past = ['D0', 'D4'] + (['D5'] if event == 6 else [])
    buckets = publication['history']['buckets']
    if [b['transition'] for b in buckets] != past + [f'D{event}']:
        raise ValueError('Unexpected cumulative publication membership')
    responses = defaultdict(lambda: defaultdict(list))
    for bucket in buckets:
        if bucket['transition'] not in past:
            continue
        for row in bucket['rows']:
            if row['role'] == 'LOW':
                responses[row['record_id']][row['anchor']].append(row['target'])
    return float(np.float32(np.mean([np.mean([np.mean(f) for f in blocks.values()])
                                    for blocks in responses.values()])))


def predict(model, features):
    x = np.asarray(features, dtype=np.float32)
    standardized = (x-np.asarray(model['mean'], dtype=np.float32))/np.asarray(model['scale'], dtype=np.float32)
    z = np.float32(model['intercept']) + standardized @ np.asarray(model['coefficients'], dtype=np.float32)
    return float(1/(1+np.exp(-z)))


def write_csv(path, rows):
    if not rows:
        return
    columns = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


class Audit:
    def __init__(self, root, report, reference_root):
        self.root, self.report = Path(root), Path(report)
        self.reference_root = Path(reference_root)
        self.checks, self.failures, self.files = 0, [], {}
        self.prefixes, self.forecasts, self.metrics, self.responses = [], [], [], []
        self.event_results = []

    def check(self, condition, label):
        self.checks += 1
        if not condition:
            self.failures.append(label)

    def load(self, path):
        path = Path(path)
        data = path.read_bytes()
        self.files[str(path)] = dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
        return json.loads(data) if path.suffix == '.json' else list(csv.DictReader(data.decode().splitlines()))

    def close(self, observed, expected, label):
        # Arithmetic comparison tolerance, not a replacement GPU/scientific gate.
        if isinstance(expected, float):
            self.check(observed not in (None, '') and math.isclose(float(observed), expected, rel_tol=5e-12, abs_tol=5e-12), label)
        elif expected is None:
            self.check(observed in (None, ''), label)
        else:
            self.check(str(observed) == str(expected), label)

    def section(self, label, function):
        try:
            function()
        except Exception as error:
            self.failures.append(label+': '+repr(error))

    def event(self, arm, event):
        base = self.root/'arms'/arm/'events'/f'event_{event:03d}'
        diagnostics = base/'diagnostics'
        binding_document = self.load(diagnostics/'BINDINGS.json')
        bindings = binding_document['features']
        self.check(len(bindings) == 64 and [r['ordinal'] for r in bindings] == list(range(64)), f'{arm} E{event}: 64 ordered responses')
        self.check(len({r['record_id'] for r in bindings}) == 64 and len({r['source_index'] for r in bindings}) == 64,
                   f'{arm} E{event}: distinct response/source identities')
        self.check(all((event-1)*128 <= r['source_index'] < event*128 for r in bindings), f'{arm} E{event}: event stream bounds')
        transition = self.load(base/'TRANSITION.json')
        publication = self.load(base/'PREDICTOR_PUBLICATION.json')
        self.check(transition['status'] == 'completed' and transition['predictor_version'] == publication['deployed_version'],
                   f'{arm} E{event}: completed pre-event predictor identity')
        paired = {(r['record_id'], r['anchor']): r for r in transition['paired_blocks']}
        self.check(len(paired) == len(transition['paired_blocks']), f'{arm} E{event}: unique paired blocks')
        if arm == 'COMMON_SCORE':
            state = self.load(base/'STATE.json')
            shadow = self.load(self.reference_root/'arms/CURRENT/events'/f'event_{event:03d}'/'STATE.json')
            constant = low_constant(publication, event)
            joined = {(r['source_record_id'], r['anchor'], r['position']): r for r in transition['rows']}
            self.check(len(joined) == len(transition['rows']), f'COMMON_SCORE E{event}: unique joined followers')
        block_results, seen_pairs, seen_followers = [], set(), set()
        for binding in bindings:
            ordinal, record = binding['ordinal'], binding['record_id']
            before = self.load(diagnostics/'before'/f'{ordinal:03d}.json')
            after = self.load(diagnostics/'after'/f'{ordinal:03d}.json')
            for phase, receipt in (('before', before), ('after', after)):
                self.check(receipt['record_id'] == record and receipt['anchors'] == binding['anchors']
                           and receipt['status'] == 'passed' and receipt['endpoint'] == f'event{event:03d}_{phase}'
                           and len(receipt['blocks']) == len(binding['anchors']), f'{arm} E{event}/{record}: {phase} binding')
            if arm == 'COMMON_SCORE':
                forecast = self.load(diagnostics/'before'/f'SCORING_{ordinal:03d}.json')
                self.check(forecast['record_id'] == record and forecast['response_ordinal'] == ordinal
                           and forecast['predictor_version'] == state['predictor_version']
                           and forecast['shadow_version'] == shadow['predictor_version'], f'COMMON_SCORE E{event}/{record}: forecast identities')
                self.check(forecast['low_constant'] == constant, f'COMMON_SCORE E{event}/{record}: past-only LOW constant')
                saved = {(r['anchor'],r['position']):r for r in forecast['followers']}
                self.check(len(saved) == len(forecast['followers']), f'COMMON_SCORE E{event}/{record}: unique forecasts')
                expected = set()
            for anchor, parent, child in zip(binding['anchors'], before['blocks'], after['blocks'], strict=True):
                row, followers = prefix_pair(parent, child)
                key = (record, anchor)
                seen_pairs.add(key)
                for field in PREFIX_FIELDS:
                    self.check(paired[key][field] == row[field], f'{arm} E{event}/{record}/{anchor}: {field}')
                block_results.append(row)
                if arm != 'COMMON_SCORE':
                    continue
                for position, target in followers.items():
                    expected.add((anchor,position))
                    fullkey = (record,anchor,position)
                    seen_followers.add(fullkey)
                    saved_row, completed_row = saved[anchor,position], joined[fullkey]
                    self.check('target' not in saved_row, f'COMMON_SCORE E{event}/{fullkey}: forecast precedes target')
                    self.check(saved_row['role'] == row['role'] and completed_row['role'] == row['role']
                               and completed_row['target'] == target, f'COMMON_SCORE E{event}/{fullkey}: role and reached-prefix label')
                    self.check(completed_row['source_index'] == binding['source_index']
                               and completed_row['transition'] == f'D{event}', f'COMMON_SCORE E{event}/{fullkey}: source/event')
                    for field in ('joint_probability','current_probability','constant_probability','features','shadow_version'):
                        self.check(completed_row[field] == saved_row[field], f'COMMON_SCORE E{event}/{fullkey}: preserved {field}')
                    self.check(saved_row['constant_probability'] == constant, f'COMMON_SCORE E{event}/{fullkey}: constant')
                    for model, field in ((state['predictor_model'],'joint_probability'), (shadow['predictor_model'],'current_probability')):
                        if field == 'current_probability' and row['role'] == 'LOW':
                            self.check(saved_row[field] is None, f'COMMON_SCORE E{event}/{fullkey}: no LOW CURRENT shadow')
                        else:
                            probability = predict(model,saved_row['features'])
                            self.check(math.isclose(saved_row[field], probability, rel_tol=2e-6, abs_tol=2e-7),
                                       f'COMMON_SCORE E{event}/{fullkey}: saved FP32 {field}')
                    self.forecasts.append(dict(saved_row, transition=f'D{event}', source_record_id=record,
                                               source_index=binding['source_index'], target=target))
            if arm == 'COMMON_SCORE':
                self.check(set(saved) == expected, f'COMMON_SCORE E{event}/{record}: every eligible follower exactly once')
        self.check(seen_pairs == set(paired), f'{arm} E{event}: complete paired block cohort')
        if arm == 'COMMON_SCORE':
            self.check(seen_followers == set(joined), f'COMMON_SCORE E{event}: complete joined follower cohort')
        self.prefixes.extend(prefix_totals(block_results,arm,event))
        self.event_results.append(dict(arm=arm,event=event,responses=len(bindings),blocks=len(block_results),
                                       forecast_followers=len(seen_followers)))

    def comparisons(self):
        self.metrics = prediction_metrics(self.forecasts)
        self.responses = [dict(r,role=role) for role in ('LOW','HIGH') for r in response_statistics(self.forecasts,role)]
        for filename, calculated, keys in (
                ('PREFIX_OUTCOMES.csv',self.prefixes,('arm','event','role')),
                ('PREDICTIVE_METRICS.csv',self.metrics,('transition','role','metric'))):
            saved = self.load(self.report/filename)
            index = {tuple(str(r[k]) for k in keys):r for r in saved}
            self.check(len(index)==len(saved)==len(calculated),filename+': unique complete table')
            for row in calculated:
                key = tuple(str(row[k]) for k in keys)
                for field,value in row.items():
                    self.close(index[key][field],value,f'{filename} {key}: {field}')

    def run(self, output):
        started = time.perf_counter()
        for arm in ARMS:
            for event in EVENTS:
                self.section(f'{arm} E{event}',lambda arm=arm,event=event:self.event(arm,event))
        self.section('report comparisons',self.comparisons)
        output = Path(output)
        output.mkdir(parents=True,exist_ok=True)
        write_csv(output/'RECOMPUTED_PREFIX_OUTCOMES.csv',self.prefixes)
        write_csv(output/'RECOMPUTED_PREDICTIVE_METRICS.csv',self.metrics)
        write_csv(output/'RECOMPUTED_FORECAST_RESPONSES.csv',self.responses)
        result = dict(status='passed' if not self.failures else 'failed',checks=self.checks,
                      failures=self.failures,events=self.event_results,elapsed_s=time.perf_counter()-started,
                      bootstrap=dict(draws=DRAWS,seed=SEED,unit='whole response',pooled='stratified by event',
                                     weighting='equal eligible responses; equal blocks within response; equal followers within block'),
                      independence='Separate arithmetic implementation; same author and shared context as production report. No independent model replication.',
                      scope='Raw COMMON_SCORE matched-prefix outcomes and forecast joins/probabilities/losses/intervals only; CURRENT shadow models are read from the explicit retained reference root. Serving and budgets audited separately.',
                      numerical_comparisons=dict(cpu_report_arithmetic=dict(rtol=5e-12,atol=5e-12),
                                                 inherited_fp32_forecast=dict(rtol=2e-6,atol=2e-7)),
                      files=self.files)
        (output/'AUDIT.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',required=True,type=Path)
    parser.add_argument('--report',type=Path)
    parser.add_argument('--reference-root',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    result=Audit(args.root,args.report or args.root/'report',args.reference_root).run(args.output)
    print(json.dumps({k:result[k] for k in ('status','checks','failures','elapsed_s')}))
    return int(result['status']!='passed')


if __name__=='__main__':
    raise SystemExit(main())
