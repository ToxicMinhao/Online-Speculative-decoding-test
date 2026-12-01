"""Cumulative joint HIGH/LOW history, seeded by PR72's causal D5 fit."""

from collections import Counter
from copy import deepcopy
from pathlib import Path

import numpy as np

from experiments.adapt_low_continuation_cpu.records import _load_transition
from experiments.adapt_online_refresh_pilot.predictor import (
    _identity, cohort, fixed_scaler_fit, make_bucket,
)
from experiments.continuation_credit_cpu.prediction import _sample_weights
from online_feedback.adaptive_continuation import FEATURE_NAMES, FrozenDiscount


SEED_COHORT = dict(rows=9817, blocks=4043, responses=192)
SEED_ROLES = dict(HIGH=3200, LOW=6617)


def load_seed_buckets(historical_root, shared_root):
    """Read only completed D_init and D4; future historical events are excluded."""
    roots = {'D0': Path(historical_root),
             'D4': Path(shared_root) / 'arms/BOOTSTRAP/events/event_004/diagnostics'}
    buckets = []
    for transition, root in roots.items():
        data = _load_transition(root, transition)
        if data['missing']:
            raise ValueError('Incomplete joint seed observations: ' + repr(data['missing']))
        rows = [row for response in data['responses'] for row in response['followers']]
        # The PR72 loader already namespaces IDs and retains the original ID.
        # make_bucket uses that original field, so it namespaces exactly once.
        buckets.append(make_bucket(transition, rows, source_paths=data['source_paths'],
            scope='Expanded historical seed; not a JOINT deployment'))
    return buckets


class JointPredictorHistory:
    """One fixed J model per event, retaining every completed joint transition."""

    SCHEMA = 'adapt_joint_low_cumulative_history_v1'

    @classmethod
    def import_seed(cls, p0_model, models_document, historical_root, shared_root):
        stages = [stage for stage in models_document['stages']
                  if stage['evaluation_transition'] == 'D5']
        if len(stages) != 1:
            raise ValueError('PR72 must contain exactly one causal D5 joint seed')
        stage = stages[0]
        if (stage['status'] != 'available' or stage['fit']['status'] != 'fitted'
                or stage['fitting_transitions'] != ['D0', 'D4']
                or stage['fitting_rows'] != SEED_COHORT['rows']):
            raise ValueError('Joint seed must be the completed D_init+D4 fit')
        state = dict(schema=cls.SCHEMA, window=None, retention='cumulative',
            feature_names=list(FEATURE_NAMES), imported_event=4,
            imported_predictor_version='J5', p0_model=deepcopy(p0_model),
            model=deepcopy(stage['joint_model']), version='J5',
            buckets=load_seed_buckets(historical_root, shared_root), refreshes=[],
            versions={'J5': deepcopy(stage['joint_model'])},
            seed=dict(evaluation_transition='D5', fitting_transitions=['D0', 'D4'],
                      fitting_rows=stage['fitting_rows'], low_constant=stage['low_constant'],
                      source='PR72 MODELS.json D5 joint_model', deployed_during_E4=False))
        result = cls.from_dict(state)
        if not np.isclose(result.low_constant(), stage['low_constant'], rtol=1e-12, atol=1e-15):
            raise ValueError('Expanded seed labels do not reproduce the PR72 past-LOW constant')
        return result

    def low_constant(self):
        """Past LOW prevalence using the unchanged response/block/follower weights."""
        rows = [row for bucket in self.buckets for row in bucket['rows'] if row['role'] == 'LOW']
        if not rows:
            return None
        return float(_sample_weights(rows) @ np.asarray([row['target'] for row in rows], dtype=np.float64))

    def complete_event(self, event, bucket):
        if bucket['transition'] != f'D{event}' or bucket['status'] != 'completed':
            raise ValueError('Only a completed matching joint transition can enter history')
        identity = _identity(bucket)
        for previous in self.refreshes:
            if previous['completed_event'] == event:
                if previous['bucket_identity'] != identity:
                    raise ValueError('Joint event was already inserted with different observations')
                return deepcopy(previous)
        if event != 5 + len(self.refreshes) or event not in (5, 6):
            raise ValueError('This joint pilot refreshes only completed E5 then E6')
        if bucket['predictor_version'] != self.version:
            raise ValueError('Joint labels name a predictor other than the deployed event model')
        buckets = self.buckets + [deepcopy(bucket)]
        rows = [row for item in buckets for row in item['rows']]
        candidate, fit = fixed_scaler_fit(rows, self.p0_model)
        requested = f'J{event + 1}'
        version = requested if candidate is not None else self.version
        receipt = dict(completed_event=event, for_event=event + 1, requested_version=requested,
            previous_version=self.version, version=version, status=fit['status'],
            fit_history=[item['transition'] for item in buckets], bucket_identity=identity,
            fit_wall_s=fit['wall_s'], fit=fit)
        if candidate is not None:
            candidate['source']['fitting_transitions'] = receipt['fit_history']
            candidate['scope'] = 'Completed cumulative HIGH+LOW transitions; P0 historical scaler fixed'
            self.model, self.version = candidate, version
            self.versions[version] = deepcopy(candidate)
        self.buckets = buckets
        self.refreshes.append(receipt)
        return deepcopy(receipt)

    def to_dict(self):
        return deepcopy(dict(schema=self.SCHEMA, window=None, retention='cumulative',
            feature_names=list(FEATURE_NAMES), imported_event=4, imported_predictor_version='J5',
            p0_model=self.p0_model, model=self.model, version=self.version, buckets=self.buckets,
            refreshes=self.refreshes, versions=self.versions, seed=self.seed))

    @classmethod
    def from_dict(cls, state):
        if (state['schema'] != cls.SCHEMA or state['window'] is not None
                or state['retention'] != 'cumulative' or state['imported_event'] != 4
                or state['imported_predictor_version'] != 'J5'
                or tuple(state['feature_names']) != FEATURE_NAMES):
            raise ValueError('Joint recovery changed its cohort, retention or seed contract')
        events = [item['completed_event'] for item in state['refreshes']]
        if events not in ([], [5], [5, 6]):
            raise ValueError('Joint recovery must contain completed E5 and then E6 only')
        if [item['transition'] for item in state['buckets']] != ['D0', 'D4'] + [f'D{e}' for e in events]:
            raise ValueError('Joint cumulative recovery lost or added a transition')
        for bucket in state['buckets']:
            checked = make_bucket(bucket['transition'], bucket['rows'])
            if (bucket['status'] != 'completed' or checked['rows'] != bucket['rows']
                    or checked['cohort'] != bucket['cohort']
                    or any(row['role'] not in ('HIGH', 'LOW') for row in bucket['rows'])):
                raise ValueError('Invalid joint completed follower occurrences')
        seed_rows = [row for bucket in state['buckets'][:2] for row in bucket['rows']]
        if cohort(seed_rows) != SEED_COHORT or dict(Counter(row['role'] for row in seed_rows)) != SEED_ROLES:
            raise ValueError('Joint recovery changed the exact PR72 expanded seed cohort')
        if (state['seed']['fitting_transitions'] != ['D0', 'D4']
                or state['seed']['evaluation_transition'] != 'D5'
                or state['seed']['deployed_during_E4']):
            raise ValueError('J5 is a post-E4 seed, not a historical E4 deployment')
        FrozenDiscount('ADAPT', state['p0_model'])
        previous, expected_versions = 'J5', {'J5'}
        for bucket, receipt in zip(state['buckets'][2:], state['refreshes'], strict=True):
            event = receipt['completed_event']
            fitted = receipt['status'] == 'fitted'
            expected_version = f'J{event + 1}' if fitted else previous
            if (receipt['status'] not in ('fitted', 'skipped')
                    or receipt['fit_history'] != ['D0', 'D4'] + [f'D{e}' for e in range(5, event + 1)]
                    or receipt['bucket_identity'] != _identity(bucket)
                    or receipt['previous_version'] != previous or receipt['for_event'] != event + 1
                    or receipt['requested_version'] != f'J{event + 1}'
                    or receipt['version'] != expected_version
                    or receipt['fit']['status'] != receipt['status']
                    or bucket['predictor_version'] != previous):
                raise ValueError('Joint predictor publication chain changed')
            expected_versions.add(expected_version)
            previous = expected_version
        if (set(state['versions']) != expected_versions or state['version'] != previous
                or state['versions'][previous] != state['model']):
            raise ValueError('Joint model and deployed version disagree')
        for model in state['versions'].values():
            FrozenDiscount('ADAPT', model)
            if any(model[key] != state['p0_model'][key] for key in ('mean', 'scale', 'constant')):
                raise ValueError('Joint recovery changed the fixed P0 scaler or constant')
        instance = cls.__new__(cls)
        for name in ('p0_model', 'model', 'version', 'buckets', 'refreshes', 'versions', 'seed'):
            setattr(instance, name, deepcopy(state[name]))
        return instance
