"""Fixed historical scaler and completed-transition-only predictor refreshes."""

from copy import deepcopy
import hashlib
import json
import time

import numpy as np
from scipy.optimize import minimize

from experiments.adaptive_continuation_pilot.discount import EXPECTED_COHORT
from experiments.continuation_credit_cpu.prediction import (
    PENALTY, _features, _logistic_objective, _sample_weights,
)
from experiments.continuation_credit_cpu.records import load_records
from online_feedback.adaptive_continuation import FEATURE_NAMES, FrozenDiscount


def cohort(rows):
    return dict(rows=len(rows),
                blocks=len({(row['record_id'], row['anchor']) for row in rows}),
                responses=len({row['record_id'] for row in rows}))


def make_bucket(transition, rows, **metadata):
    """Namespace occurrences before inherited response/block/follower weighting.

    New rows carry production feature vectors already transformed by log1p.
    Only the historical loader converts the older untransformed row schema.
    """
    if transition not in ('D0', 'D4', 'D5', 'D6', 'D7'):
        raise ValueError('Unknown completed transition')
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
        row['features'] = values.tolist()
        row['target'] = int(row['target'])
        row['anchor'], row['position'] = int(row['anchor']), int(row['position'])
        result.append(row)
    result.sort(key=lambda row: (row['record_id'], row['anchor'], row['position']))
    identities = [(row['record_id'], row['anchor'], row['position']) for row in result]
    if len(identities) != len(set(identities)):
        raise ValueError('Duplicate follower occurrence in completed transition')
    return dict(metadata, transition=transition, status='completed', rows=result, cohort=cohort(result))


def load_historical_bucket(records_root):
    """Retain the PR64 loader's source assumptions only for the initial D0."""
    _, rows, _, source = load_records(records_root)
    if cohort(rows) != EXPECTED_COHORT:
        raise ValueError('Historical D0 fitting cohort changed: ' + str(cohort(rows)))
    vectors = _features(rows, severity=True)
    return make_bucket('D0', [dict(row, features=vector.tolist())
                             for row, vector in zip(rows, vectors, strict=True)], source=source)


def fixed_scaler_fit(rows, p0_model):
    """Fit CPU FP64 coefficients with P0's unchanged means/scales and constant.

    Returns (new model or None, diagnostics). An unavailable fit never replaces
    the last valid predictor, including empty and one-class rolling histories.
    """
    FrozenDiscount('ADAPT', p0_model)  # Ordinary schema/finite parameter checks.
    started = time.perf_counter()
    info = dict(status='skipped', cohort=cohort(rows))
    if not rows:
        return None, dict(info, reason='empty pooled history', wall_s=time.perf_counter() - started)
    identities = [(r['record_id'], r['anchor'], r['position']) for r in rows]
    if len(set(identities)) != len(rows):
        raise ValueError('Duplicate pooled follower occurrences')
    features = np.asarray([row['features'] for row in rows], dtype=np.float64)
    target = np.asarray([row['target'] for row in rows], dtype=np.float64)
    if features.shape != (len(rows), 12) or not np.isfinite(features).all() or not np.isin(target, [0, 1]).all():
        raise ValueError('Fit requires finite twelve-feature vectors and binary targets')
    if np.unique(target).size < 2:
        return None, dict(info, reason='one target class', wall_s=time.perf_counter() - started)
    weights = _sample_weights(rows)
    weights /= weights.sum()
    mean = np.asarray(p0_model['mean'], dtype=np.float64)
    scale = np.asarray(p0_model['scale'], dtype=np.float64)
    standardized = (features - mean) / scale
    prevalence = float(weights @ target)
    initial = np.zeros(13, dtype=np.float64)
    initial[0] = np.log(prevalence / (1 - prevalence))
    try:
        fit = minimize(_logistic_objective, initial, args=(standardized, target, weights),
                       jac=True, method='L-BFGS-B',
                       options=dict(maxiter=2000, gtol=1e-9, ftol=1e-12))
        info.update(message=str(fit.message), iterations=int(fit.nit), training_prevalence=prevalence)
        finite = np.isfinite(fit.x).all() and np.isfinite(fit.fun) and np.isfinite(fit.jac).all()
        if not finite or not fit.success:
            reason = 'nonfinite optimizer result' if not finite else 'optimizer unsuccessful'
            return None, dict(info, reason=reason, wall_s=time.perf_counter() - started)
    except (ValueError, FloatingPointError, RuntimeError) as error:
        return None, dict(info, reason='optimizer failed', error=repr(error),
                          wall_s=time.perf_counter() - started)
    info.update(status='fitted', objective=float(fit.fun),
                gradient_max_abs=float(np.abs(fit.jac).max()), wall_s=time.perf_counter() - started)
    model = deepcopy(p0_model)
    model.update(status='fitted', intercept=float(fit.x[0]), coefficients=fit.x[1:].tolist(),
                 cohort=cohort(rows), fit_diagnostics=deepcopy(info),
                 source=dict(historical_scaler_source=p0_model.get('source'),
                     fitting_transitions=sorted({row.get('transition', 'unspecified') for row in rows})),
                 scope='Completed rolling transitions; P0 historical scaler fixed')
    model['fit_settings'] = dict(model.get('fit_settings', {}), dtype='float64',
        inference_dtype='float32', standardization='fixed P0 historical mean and scale',
        weights='equal eligible responses, then blocks, then followers', l2_penalty=PENALTY,
        intercept_penalized=False, optimizer='L-BFGS-B', maxiter=2000, gtol=1e-9, ftol=1e-12,
        probability_clipping='none during inference; log-loss reporting only')
    FrozenDiscount('ADAPT', model)
    return model, info


def _identity(bucket):
    return hashlib.sha256(json.dumps(bucket, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


class PredictorHistory:
    """Small serializable W=3 state, with idempotent completed-event insertion."""

    SCHEMA = 'adapt_online_refresh_history_v1'
    WINDOW = 3
    FIT_SCOPE = 'Completed rolling transitions; P0 historical scaler fixed'

    @classmethod
    def _retained_buckets(cls, buckets):
        return buckets[-cls.WINDOW:] if cls.WINDOW is not None else buckets

    def __init__(self, p0_model, d0_bucket):
        FrozenDiscount('ADAPT', p0_model)
        if d0_bucket['transition'] != 'D0' or d0_bucket['status'] != 'completed':
            raise ValueError('Predictor history must start with completed D0')
        self.p0_model = deepcopy(p0_model)
        self.model = deepcopy(p0_model)
        self.version = 'P0'
        self.buckets = [deepcopy(d0_bucket)]
        self.refreshes = []
        self.versions = {'P0': deepcopy(p0_model)}

    def complete_event(self, event, bucket):
        """Assess-before-fit is the caller's job; only completed labels enter here."""
        if bucket['transition'] != f'D{event}' or bucket['status'] != 'completed':
            raise ValueError('Need the named completed event before predictor refresh')
        identity = _identity(bucket)
        for previous in self.refreshes:
            if previous['completed_event'] == event:
                if previous['bucket_identity'] != identity:
                    raise ValueError('Completed event was already inserted with different data')
                return deepcopy(previous)
        if event != 4 + len(self.refreshes) or event > 7:
            raise ValueError('Only the next completed pilot event may enter fitting history')
        if bucket.get('predictor_version', self.version) != self.version:
            raise ValueError('Completed transition did not use the currently deployed predictor')
        # Empty buckets remain completed transitions under either retention rule.
        buckets = self._retained_buckets(self.buckets + [deepcopy(bucket)])
        rows = [row for item in buckets for row in item['rows']]
        next_model, fit = fixed_scaler_fit(rows, self.p0_model)
        version = f'P{event + 1}' if next_model is not None else self.version
        refresh = dict(completed_event=event, for_event=event + 1, requested_version=f'P{event + 1}',
            previous_version=self.version, version=version, status=fit['status'],
            fit_history=[item['transition'] for item in buckets], bucket_identity=identity,
            fit_wall_s=fit['wall_s'], fit=fit)
        if next_model is not None:
            next_model['source']['fitting_transitions'] = refresh['fit_history']
            next_model['scope'] = self.FIT_SCOPE
        self.buckets = buckets
        if next_model is not None:
            self.model, self.version = next_model, version
            self.versions[version] = deepcopy(next_model)
        self.refreshes.append(refresh)
        return deepcopy(refresh)

    def to_dict(self):
        return deepcopy(dict(schema=self.SCHEMA, window=self.WINDOW,
            feature_names=list(FEATURE_NAMES), p0_model=self.p0_model, model=self.model,
            version=self.version, buckets=self.buckets, refreshes=self.refreshes, versions=self.versions))

    @classmethod
    def from_dict(cls, state):
        if (state['schema'] != cls.SCHEMA or state['window'] != cls.WINDOW
                or tuple(state['feature_names']) != FEATURE_NAMES):
            raise ValueError('Predictor recovery schema or rolling contract changed')
        events = [r['completed_event'] for r in state['refreshes']]
        if events != list(range(4, 4 + len(events))) or len(events) > 4:
            raise ValueError('Predictor recovery has duplicated or nonsequential events')
        expected = cls._retained_buckets(['D0'] + [f'D{e}' for e in events])
        if [b['transition'] for b in state['buckets']] != expected:
            raise ValueError('Predictor recovery lost its completed transition window')
        for bucket in state['buckets']:
            checked = make_bucket(bucket['transition'], bucket['rows'])
            if bucket['status'] != 'completed' or checked['rows'] != bucket['rows'] or checked['cohort'] != bucket['cohort']:
                raise ValueError('Invalid retained transition bucket')
            if bucket['transition'] != 'D0':
                receipt = state['refreshes'][int(bucket['transition'][1:]) - 4]
                if receipt['bucket_identity'] != _identity(bucket):
                    raise ValueError('Retained bucket differs from its completed-event identity')
        FrozenDiscount('ADAPT', state['p0_model'])
        if state['versions'].get('P0') != state['p0_model'] or state['versions'].get(state['version']) != state['model']:
            raise ValueError('Predictor recovery version and model disagree')
        expected_version = state['refreshes'][-1]['version'] if events else 'P0'
        if state['version'] != expected_version:
            raise ValueError('Predictor version does not follow completed refreshes')
        for model in state['versions'].values():
            FrozenDiscount('ADAPT', model)
            if any(model[key] != state['p0_model'][key] for key in ('mean', 'scale', 'constant')):
                raise ValueError('Predictor recovery changed fixed historical fields')
        instance = cls.__new__(cls)
        for name in ('p0_model', 'model', 'version', 'buckets', 'refreshes', 'versions'):
            setattr(instance, name, deepcopy(state[name]))
        return instance


def install_predictor(model, predictor):
    """Replace the instance so no stale FP32 device cache survives a refresh."""
    discount = FrozenDiscount('ADAPT', predictor)
    provider = model.continuation_repair.score_provider
    provider.discount = discount
    provider.reset()
    return discount
