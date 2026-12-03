"""Extend the two authentic E6 cumulative publications without refitting them."""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np

from experiments.adapt_online_refresh_pilot.predictor import (
    _identity, cohort, fixed_scaler_fit, make_bucket as pilot_bucket,
)
from experiments.adapt_cumulative_pilot.predictor import CumulativePredictorHistory
from experiments.adapt_low_continuation_pilot.history import JointPredictorHistory
from experiments.continuation_credit_cpu.prediction import _sample_weights
from online_feedback.adaptive_continuation import FrozenDiscount

PILOT_TYPES = {'CURRENT': CumulativePredictorHistory, 'COMMON_SCORE': JointPredictorHistory}


def make_bucket(transition, rows, **metadata):
    """The original occurrence schema, with explicit continuation event admission."""
    if transition in ('D0', 'D4', 'D5', 'D6', 'D7'):
        return pilot_bucket(transition, rows, **metadata)
    if transition not in {f'D{event}' for event in range(8, 59)}:
        raise ValueError('Unknown completed continuation transition')
    result = []
    for source in rows:
        row = deepcopy(source)
        if row.get('transition', transition) != transition:
            raise ValueError('Row belongs to another transition')
        original = str(row.get('source_record_id', row['record_id']))
        row.update(transition=transition, source_record_id=original,
                   record_id=json.dumps([transition, original], separators=(',', ':')))
        values = np.asarray(row['features'], dtype=np.float64)
        if values.shape != (12,) or not np.isfinite(values).all() or row['target'] not in (0, 1):
            raise ValueError('Completed rows require twelve finite features and binary targets')
        row['features'], row['target'] = values.tolist(), int(row['target'])
        row['anchor'], row['position'] = int(row['anchor']), int(row['position'])
        result.append(row)
    result.sort(key=lambda row: (row['record_id'], row['anchor'], row['position']))
    identities = [(row['record_id'], row['anchor'], row['position']) for row in result]
    if len(identities) != len(set(identities)):
        raise ValueError('Duplicate follower occurrence in completed transition')
    return dict(metadata, transition=transition, status='completed', rows=result, cohort=cohort(result))


def _e6_state(state, arm):
    """Extract the unchanged historical prefix for its original strict validator."""
    initial = deepcopy(state)
    initial['refreshes'] = [row for row in initial['refreshes'] if row['completed_event'] <= 6]
    expected = [4, 5, 6] if arm == 'CURRENT' else [5, 6]
    if [row['completed_event'] for row in initial['refreshes']] != expected:
        raise ValueError('A continuation needs its complete own E6 publication')
    initial['buckets'] = [row for row in initial['buckets'] if row['transition'] in ('D0', 'D4', 'D5', 'D6')]
    versions = {'P0'} if arm == 'CURRENT' else {'J5'}
    versions.update(row['version'] for row in initial['refreshes'])
    initial['versions'] = {key: value for key, value in initial['versions'].items() if key in versions}
    initial['version'] = initial['refreshes'][-1]['version']
    initial['model'] = deepcopy(initial['versions'][initial['version']])
    PILOT_TYPES[arm].from_dict(initial)
    return initial


class ContinuationHistory:
    """Keep the original history schema and fit recipe; admit only E7–E58 next."""
    def __init__(self, state, arm):
        self.arm = arm
        self.state = state

    @property
    def p0_model(self): return self.state['p0_model']
    @property
    def model(self): return self.state['model']
    @property
    def version(self): return self.state['version']
    @property
    def buckets(self): return self.state['buckets']
    @property
    def refreshes(self): return self.state['refreshes']
    @property
    def versions(self): return self.state['versions']

    @classmethod
    def from_dict(cls, state):
        schemas = {kind.SCHEMA: arm for arm, kind in PILOT_TYPES.items()}
        if state.get('schema') not in schemas:
            raise ValueError('Continuation requires the retained CURRENT or COMMON_SCORE history schema')
        arm = schemas[state['schema']]
        initial = _e6_state(state, arm)
        first = 4 if arm == 'CURRENT' else 5
        events = [row['completed_event'] for row in state['refreshes']]
        if events != list(range(first, first + len(events))) or events[-1] > 58:
            raise ValueError('Cumulative continuation has a missing, duplicate or unauthorized event')
        if [row['transition'] for row in state['buckets']] != ['D0'] + [f'D{event}' for event in range(4, events[-1] + 1)]:
            raise ValueError('Cumulative continuation must retain every completed transition')
        previous = initial['version']
        expected_versions = set(initial['versions'])
        prefix = 'P' if arm == 'CURRENT' else 'J'
        added_buckets = state['buckets'][4:]
        added_receipts = [row for row in state['refreshes'] if row['completed_event'] > 6]
        for bucket, receipt in zip(added_buckets, added_receipts, strict=True):
            event = receipt['completed_event']
            checked = make_bucket(f'D{event}', bucket['rows'])
            expected_version = f'{prefix}{event + 1}' if receipt['status'] == 'fitted' else previous
            if (bucket['status'] != 'completed' or checked['rows'] != bucket['rows']
                    or checked['cohort'] != bucket['cohort'] or bucket['predictor_version'] != previous
                    or receipt['status'] not in ('fitted', 'skipped')
                    or receipt['bucket_identity'] != _identity(bucket)
                    or receipt['fit_history'] != ['D0'] + [f'D{number}' for number in range(4, event + 1)]
                    or receipt['previous_version'] != previous or receipt['for_event'] != event + 1
                    or receipt['requested_version'] != f'{prefix}{event + 1}'
                    or receipt['version'] != expected_version or receipt['fit']['status'] != receipt['status']):
                raise ValueError('Continuation predictor publication chain changed')
            if arm == 'COMMON_SCORE' and any(row['role'] not in ('HIGH', 'LOW') for row in bucket['rows']):
                raise ValueError('Joint history contains an unknown follower role')
            expected_versions.add(expected_version)
            previous = expected_version
        if (set(state['versions']) != expected_versions or state['version'] != previous
                or state['versions'][previous] != state['model']):
            raise ValueError('Continuation predictor model/version mismatch')
        for model in state['versions'].values():
            FrozenDiscount('ADAPT', model)
            if any(model[key] != state['p0_model'][key] for key in ('mean', 'scale', 'constant')):
                raise ValueError('Continuation changed the fixed historical scaler or constant')
        return cls(deepcopy(state), arm)

    @classmethod
    def from_publication(cls, publication, arm, *, event):
        if publication.get('summary_only'):
            raise ValueError('Resume requires a full private predictor publication, not its compact summary')
        history = cls.from_dict(publication['history'])
        if (history.arm != arm or publication['event'] != event
                or history.refreshes[-1]['completed_event'] != event
                or publication['refresh'] != history.refreshes[-1]
                or publication['next_version'] != history.version
                or publication['deployed_version'] != history.refreshes[-1]['previous_version']):
            raise ValueError('Predictor publication is not the completed own-arm boundary')
        return history

    def to_dict(self):
        return deepcopy(self.state)

    def low_constant(self):
        rows = [row for bucket in self.buckets for row in bucket['rows'] if row.get('role') == 'LOW']
        if not rows:
            return None
        return float(_sample_weights(rows) @ np.asarray([row['target'] for row in rows], dtype=np.float64))

    def complete_event(self, event, bucket):
        if bucket['transition'] != f'D{event}' or bucket['status'] != 'completed':
            raise ValueError('Only the matching completed transition may enter predictor history')
        identity = _identity(bucket)
        for receipt in self.refreshes:
            if receipt['completed_event'] == event:
                if receipt['bucket_identity'] != identity:
                    raise ValueError('Completed event already inserted with different observations')
                return deepcopy(receipt)
        if type(event) is not int or not 7 <= event <= 58 or event != self.refreshes[-1]['completed_event'] + 1:
            raise ValueError('Only the next E7–E58 transition may refresh the predictor')
        if bucket['predictor_version'] != self.version:
            raise ValueError('Transition names a predictor other than its fixed pre-event model')
        # Input labels are finalized before this call. No scorer or forward runs here.
        buckets = self.buckets + [deepcopy(bucket)]
        rows = [row for item in buckets for row in item['rows']]
        candidate, fit = fixed_scaler_fit(rows, self.p0_model)
        prefix = 'P' if self.arm == 'CURRENT' else 'J'
        requested = f'{prefix}{event + 1}'
        version = requested if candidate is not None else self.version
        receipt = dict(completed_event=event, for_event=event + 1, requested_version=requested,
            previous_version=self.version, version=version, status=fit['status'],
            fit_history=[item['transition'] for item in buckets], bucket_identity=identity,
            fit_wall_s=fit['wall_s'], fit=fit)
        if candidate is not None:
            candidate['source']['fitting_transitions'] = receipt['fit_history']
            candidate['scope'] = ('Completed cumulative HIGH+LOW transitions; P0 historical scaler fixed'
                                  if self.arm == 'COMMON_SCORE' else CumulativePredictorHistory.FIT_SCOPE)
            self.state.update(model=candidate, version=version)
            self.versions[version] = deepcopy(candidate)
        self.state['buckets'] = buckets
        self.refreshes.append(receipt)
        return deepcopy(receipt)


def load_history(plan, arm, previous):
    path = previous.get('history_publication') or plan['parents'][arm]['predictor_publication']
    publication = json.loads(Path(path).read_text())
    event = previous.get('events_completed', 6)
    return ContinuationHistory.from_publication(publication, arm, event=event)
