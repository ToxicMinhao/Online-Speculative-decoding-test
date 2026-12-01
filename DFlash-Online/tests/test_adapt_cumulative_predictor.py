"""Exact E4 import, cumulative retention, and inherited estimator deployment."""

from copy import deepcopy
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.adapt_cumulative_pilot import predictor
from experiments.adapt_online_refresh_pilot import predictor as rolling
from experiments.continuation_credit_cpu.prediction import _sample_weights
from online_feedback.adaptive_continuation import (
    FEATURE_NAMES, AdaptiveContinuationScore, FrozenDiscount,
)


def bucket(transition, rows=10, blocks=4, responses=2, **metadata):
    values = []
    for block in range(blocks):
        for follower in range(rows // blocks + int(block < rows % blocks)):
            values.append(dict(record_id=f'r{block % responses}', anchor=block // responses,
                position=4 + follower, target=int((block + follower) % 3 == 0),
                features=[1., 1., 8., float(follower + 3), 2., .05, .2 + (block % 5) / 20,
                    float(np.log1p((block % 7) / 10)), 0., 1.,
                    float(np.log1p((follower + 1) / 10)), float(np.log1p((follower + 2) / 8))]))
    return predictor.make_bucket(transition, values, **metadata)


@pytest.fixture(scope='module')
def publication():
    initial = bucket('D0', rows=2234, blocks=914, responses=128)
    p0 = dict(feature_names=list(FEATURE_NAMES), mean=[0.] * 12, scale=[1.] * 12,
              coefficients=[0.] * 12, intercept=0., constant=.5, cohort=initial['cohort'])
    history = rolling.PredictorHistory(p0, initial)
    refresh = history.complete_event(4, bucket('D4', rows=966, blocks=436, responses=64,
                                             predictor_version='P0'))
    assert refresh['status'] == 'fitted'
    return dict(event=4, deployed_version='P0', next_version='P5', refresh=refresh,
                history=history.to_dict())


def test_import_preserves_every_seed_row_and_p5_without_refit_or_duplicate(publication, monkeypatch):
    original = deepcopy(publication)
    monkeypatch.setattr(rolling, 'fixed_scaler_fit', lambda *a: pytest.fail('E4 import refitted'))
    history = predictor.CumulativePredictorHistory.import_event4(publication)
    assert history.version == 'P5'
    for key in ('p0_model', 'model', 'buckets', 'refreshes', 'versions'):
        assert getattr(history, key) == publication['history'][key]
    assert history.complete_event(4, history.buckets[1]) == publication['refresh']
    assert len(history.buckets) == 2 and len(history.refreshes) == 1
    assert publication == original
    state = history.to_dict()
    assert state['schema'] == 'adapt_cumulative_history_v1'
    assert state['window'] is None and state['retention'] == 'cumulative'
    assert state['imported_event'] == 4 and state['imported_predictor_version'] == 'P5'
    with pytest.raises(ValueError, match='different data'):
        history.complete_event(4, bucket('D4'))
    with pytest.raises(ValueError, match='full completed E4'):
        predictor.CumulativePredictorHistory(history.p0_model, history.buckets[0])


def test_import_rejects_summary_wrong_boundary_or_partial_seed(publication):
    summary = deepcopy(publication)
    for item in summary['history']['buckets']:
        item.pop('rows')
    with pytest.raises(ValueError, match='Full private'):
        predictor.CumulativePredictorHistory.import_event4(summary)
    for key, value in (('event', 5), ('deployed_version', 'P5'), ('next_version', 'P0')):
        changed = deepcopy(publication)
        changed[key] = value
        with pytest.raises(ValueError, match='completed E4'):
            predictor.CumulativePredictorHistory.import_event4(changed)
    partial = deepcopy(publication)
    partial['history']['buckets'][0] = predictor.make_bucket('D0',
        partial['history']['buckets'][0]['rows'][1:])
    with pytest.raises(ValueError, match='full original D0'):
        predictor.CumulativePredictorHistory.import_event4(partial)


def test_history_grows_to_five_buckets_and_restores_without_changing_w3(publication):
    history = predictor.CumulativePredictorHistory.import_event4(publication)
    old = rolling.PredictorHistory.from_dict(publication['history'])
    seed = deepcopy(history.buckets)
    for event in range(5, 8):
        completed = bucket(f'D{event}', predictor_version=history.version)
        receipt = history.complete_event(event, completed)
        expected = ['D0'] + [f'D{n}' for n in range(4, event + 1)]
        assert receipt['status'] == 'fitted' and receipt['fit_history'] == expected
        assert history.version == f'P{event + 1}'
        assert history.buckets[:2] == seed
        assert history.model['source']['fitting_transitions'] == expected
        assert all(history.model[key] == history.p0_model[key] for key in ('mean', 'scale', 'constant'))
        assert history.model['fit_settings']['dtype'] == 'float64'
        assert history.model['fit_settings']['inference_dtype'] == 'float32'
        restored = predictor.CumulativePredictorHistory.from_dict(json.loads(json.dumps(history.to_dict())))
        assert restored.to_dict() == history.to_dict()
        assert restored.complete_event(event, completed) == receipt
        history = restored
        old_receipt = old.complete_event(event, completed)
        assert old_receipt['fit_history'] == expected[-3:]
    assert len(history.buckets) == 5
    assert len([r for r in history.refreshes if r['completed_event'] > 4]) == 3
    assert old.to_dict()['schema'] == 'adapt_online_refresh_history_v1'
    assert old.to_dict()['window'] == 3 and 'retention' not in old.to_dict()
    assert [b['transition'] for b in old.buckets] == ['D5', 'D6', 'D7']


def test_accumulated_weights_remain_per_response_block_follower(publication):
    history = predictor.CumulativePredictorHistory.import_event4(publication)
    history.complete_event(5, bucket('D5', rows=7, blocks=3, responses=2))
    rows = [row for item in history.buckets for row in item['rows']]
    weights = _sample_weights(rows)
    assert sum(weights) == pytest.approx(1.)
    response_count = 194  # 128 D0 + 64 D4 + 2 D5, even with repeated source IDs.
    for record_id in {row['record_id'] for row in rows}:
        indices = [i for i, row in enumerate(rows) if row['record_id'] == record_id]
        assert sum(weights[indices]) == pytest.approx(1 / response_count)
        anchors = {rows[i]['anchor'] for i in indices}
        for anchor in anchors:
            block_indices = [i for i in indices if rows[i]['anchor'] == anchor]
            expected = 1 / response_count / len(anchors) / len(block_indices)
            np.testing.assert_allclose(weights[block_indices], expected)
    assert sum(w for row, w in zip(rows, weights) if row['transition'] == 'D0') == pytest.approx(128 / 194)


def test_empty_bucket_is_retained_without_discarding_valid_seed(publication):
    history = predictor.CumulativePredictorHistory.import_event4(publication)
    receipt = history.complete_event(5, predictor.make_bucket('D5', []))
    assert receipt['status'] == 'fitted' and history.version == 'P6'
    assert receipt['fit']['cohort'] == predictor.INITIAL_COHORT
    assert history.buckets[-1]['rows'] == []
    assert [b['transition'] for b in history.buckets] == ['D0', 'D4', 'D5']
    assert predictor.CumulativePredictorHistory.from_dict(history.to_dict()).to_dict() == history.to_dict()


@pytest.mark.parametrize('nonfinite', [False, True])
def test_failed_fit_keeps_previous_predictor_and_completed_history(publication, monkeypatch, nonfinite):
    history = predictor.CumulativePredictorHistory.import_event4(publication)
    inherited = deepcopy(history.model)
    monkeypatch.setattr(rolling, 'minimize', lambda *a, **kw: SimpleNamespace(
        x=np.full(13, np.nan if nonfinite else 0.), fun=1., jac=np.zeros(13),
        success=nonfinite, message='failure fixture', nit=1))
    for event in (5, 6):
        receipt = history.complete_event(event, bucket(f'D{event}', predictor_version='P5'))
        assert receipt['status'] == 'skipped'
        assert receipt['requested_version'] == f'P{event + 1}' and receipt['version'] == 'P5'
        assert receipt['fit_history'] == ['D0'] + [f'D{n}' for n in range(4, event + 1)]
        assert history.model == inherited and history.version == 'P5'
        assert set(history.versions) == {'P0', 'P5'}
        history = predictor.CumulativePredictorHistory.from_dict(history.to_dict())
    assert len(history.buckets) == 4


def test_restore_rejects_eviction_receipt_corruption_and_wrong_scaler(publication):
    history = predictor.CumulativePredictorHistory.import_event4(publication)
    history.complete_event(5, bucket('D5'))
    history.complete_event(6, bucket('D6'))
    changes = [
        lambda s: s.update(window=3),
        lambda s: s.update(buckets=s['buckets'][1:]),
        lambda s: s['refreshes'][-1].update(fit_history=['D4', 'D5', 'D6']),
        lambda s: s['refreshes'][-1].update(previous_version='P0'),
        lambda s: s['refreshes'].append(deepcopy(s['refreshes'][-1])),
        lambda s: s['buckets'][1]['rows'][0].update(target=1-s['buckets'][1]['rows'][0]['target']),
        lambda s: s['versions']['P5']['mean'].__setitem__(0, 9.),
        lambda s: s.update(imported_predictor_version='P0'),
        lambda s: s['versions'].update(P8=deepcopy(s['model'])),
    ]
    for change in changes:
        state = history.to_dict()
        change(state)
        with pytest.raises(ValueError):
            predictor.CumulativePredictorHistory.from_dict(state)


def test_inherited_p5_replaces_actual_populated_p0_device_cache(publication):
    history = predictor.CumulativePredictorHistory.import_event4(publication)
    old = FrozenDiscount('ADAPT', history.p0_model)
    provider = AdaptiveContinuationScore(old)
    model = SimpleNamespace(continuation_repair=SimpleNamespace(score_provider=provider))
    features = torch.tensor([row['features'] for row in history.buckets[1]['rows'][:8]])
    before = old(features)
    assert old._device_parameters
    provider._old_scores.append(torch.ones(1))
    deployed = predictor.install_predictor(model, history.model)
    expected = FrozenDiscount('ADAPT', publication['history']['model'])(features)
    assert predictor.install_predictor is rolling.install_predictor
    assert predictor.fixed_scaler_fit is rolling.fixed_scaler_fit
    assert deployed is provider.discount and deployed is not old
    assert torch.equal(deployed(features), expected) and deployed(features).dtype == torch.float32
    assert not torch.equal(deployed(features), before)
    assert provider._old_scores == [] and provider._discounts == []
    assert torch.equal(old(features), before)
    assert not torch.cuda.is_initialized()
