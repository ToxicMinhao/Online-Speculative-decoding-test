"""Fixed-scaler parity, causal rolling state, and actual cached deployment."""

from copy import deepcopy
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.adapt_online_refresh_pilot import predictor
from experiments.adaptive_continuation_pilot.discount import fit_discount_model, predict_discount
from experiments.continuation_credit_cpu.prediction import _features, _sample_weights
from online_feedback.adaptive_continuation import AdaptiveContinuationScore, FrozenDiscount
from test_adaptive_continuation_discount import historical_rows


def fixture():
    rows = historical_rows()
    model = fit_discount_model(rows)
    features = _features(rows, severity=True)
    bucket = predictor.make_bucket('D0', [dict(row, features=values.tolist())
        for row, values in zip(rows, features, strict=True)])
    return model, bucket


def next_bucket(bucket, event, *, empty=False):
    rows = [] if empty else [{key: value for key, value in row.items() if key != 'transition'}
                            for row in bucket['rows']]
    return predictor.make_bucket(f'D{event}', rows)


def test_fixed_scaler_reproduces_original_fit_and_does_not_transform_again():
    model, bucket = fixture()
    fitted, info = predictor.fixed_scaler_fit(bucket['rows'], model)
    assert info['status'] == 'fitted'
    assert fitted['mean'] == model['mean'] and fitted['scale'] == model['scale']
    assert fitted['constant'] == model['constant']
    features = np.asarray([r['features'] for r in bucket['rows']])
    np.testing.assert_allclose(predict_discount(features, fitted), predict_discount(features, model),
                               atol=1e-6, rtol=1e-6)
    assert fitted['fit_settings']['maxiter'] == 2000


def test_namespaces_preserve_response_block_follower_weights_without_equal_event_weights():
    model, initial = fixture()
    first = predictor.make_bucket('D4', [dict(record_id='same', anchor=0, position=j,
        features=[0.] * 12, target=j % 2) for j in (4, 5)])
    second = predictor.make_bucket('D5', [dict(record_id='same', anchor=0, position=4,
        features=[0.] * 12, target=1), dict(record_id='other', anchor=0, position=4,
        features=[0.] * 12, target=0)])
    rows = first['rows'] + second['rows']
    weights = _sample_weights(rows)
    assert predictor.cohort(rows) == dict(rows=4, blocks=3, responses=3)
    assert sum(weights[:2]) == pytest.approx(1 / 3)
    assert sum(weights[2:]) == pytest.approx(2 / 3)
    assert weights[0] == weights[1] == pytest.approx(1 / 6)
    assert predictor.make_bucket('D4', first['rows']) == first


def test_window_rollover_future_exclusion_empty_bucket_and_serialization():
    model, initial = fixture()
    history = predictor.PredictorHistory(model, initial)
    assert history.version == 'P0'
    with pytest.raises(ValueError, match='next completed'):
        history.complete_event(5, next_bucket(initial, 5))
    expected = [['D0', 'D4'], ['D0', 'D4', 'D5'], ['D4', 'D5', 'D6'], ['D5', 'D6', 'D7']]
    for event, members in zip(range(4, 8), expected, strict=True):
        bucket = next_bucket(initial, event, empty=event == 5)
        receipt = history.complete_event(event, bucket)
        assert receipt['fit_history'] == members
        assert receipt['for_event'] == event + 1
        assert history.version == f'P{event + 1}'
        restored = predictor.PredictorHistory.from_dict(json.loads(json.dumps(history.to_dict())))
        assert restored.to_dict() == history.to_dict()
        assert restored.complete_event(event, bucket) == receipt
        assert len(restored.refreshes) == event - 3
        history = restored
    assert history.buckets[0]['rows'] == []  # D5 still ages and occupies a slot.
    with pytest.raises(ValueError, match='different data'):
        history.complete_event(7, next_bucket(initial, 7, empty=True))


def test_invalid_fit_retains_previous_predictor_and_advances_empty_history(monkeypatch):
    model, _ = fixture()
    history = predictor.PredictorHistory(model, predictor.make_bucket('D0', []))
    receipt = history.complete_event(4, predictor.make_bucket('D4', []))
    assert receipt['status'] == 'skipped' and history.version == 'P0' and history.model == model
    row = dict(record_id='r', anchor=1, position=4, features=[0.] * 12, target=1)
    receipt = history.complete_event(5, predictor.make_bucket('D5', [row]))
    assert receipt['fit']['reason'] == 'one target class'
    assert receipt['fit_history'] == ['D0', 'D4', 'D5']
    rows = predictor.make_bucket('D6', [row, dict(row, position=5, target=0)])
    monkeypatch.setattr(predictor, 'minimize', lambda *a, **kw: SimpleNamespace(
        x=np.full(13, np.nan), fun=np.nan, jac=np.full(13, np.nan), success=True, message='bad', nit=1))
    receipt = history.complete_event(6, rows)
    assert receipt['fit']['reason'] == 'nonfinite optimizer result'
    assert receipt['fit_history'] == ['D4', 'D5', 'D6']
    assert history.version == 'P0' and history.model == model


def test_unsuccessful_optimizer_is_not_a_constant_substitute(monkeypatch):
    model, bucket = fixture()
    monkeypatch.setattr(predictor, 'minimize', lambda *a, **kw: SimpleNamespace(
        x=np.zeros(13), fun=1., jac=np.zeros(13), success=False, message='limit', nit=2000))
    fitted, info = predictor.fixed_scaler_fit(bucket['rows'], model)
    assert fitted is None and info['reason'] == 'optimizer unsuccessful'


def test_deployment_replaces_populated_cache_and_clears_old_diagnostics():
    model, _ = fixture()
    old = FrozenDiscount('ADAPT', model)
    provider = AdaptiveContinuationScore(old)
    live_model = SimpleNamespace(continuation_repair=SimpleNamespace(score_provider=provider))
    values = torch.zeros((2, 12))
    before = old(values)
    assert old._device_parameters
    provider._old_scores.append(torch.ones(1))
    changed = dict(model, coefficients=[0.] * 12, intercept=8.)
    new = predictor.install_predictor(live_model, changed)
    assert provider.discount is new and new is not old
    assert provider._old_scores == [] and provider._discounts == []
    assert not torch.equal(new(values), before)
    assert torch.equal(old(values), before)
    assert not torch.cuda.is_initialized()


def test_restore_rejects_changed_scaler_duplicate_events_or_bucket_rows():
    model, initial = fixture()
    history = predictor.PredictorHistory(model, initial)
    history.complete_event(4, next_bucket(initial, 4))
    state = history.to_dict()
    state['refreshes'].append(deepcopy(state['refreshes'][0]))
    with pytest.raises(ValueError, match='duplicated'):
        predictor.PredictorHistory.from_dict(state)
    state = history.to_dict()
    state['buckets'][-1]['rows'][0]['target'] ^= 1
    with pytest.raises(ValueError, match='completed-event identity'):
        predictor.PredictorHistory.from_dict(state)


def test_historical_loader_keeps_original_cohort_guard(monkeypatch):
    rows = historical_rows()
    monkeypatch.setattr(predictor, 'load_records', lambda root: ([], rows, [], {'root': str(root)}))
    with pytest.raises(ValueError, match='D0 fitting cohort changed'):
        predictor.load_historical_bucket('historical')


def test_cpu_qualification_uses_sealed_rows_and_does_not_replace_p0(tmp_path, monkeypatch):
    from experiments.adapt_online_refresh_pilot import qualify
    model, bucket = fixture()
    monkeypatch.setattr(qualify, 'EXPECTED_COHORT', bucket['cohort'])
    (tmp_path / 'sealed').mkdir()
    (tmp_path / 'sealed/D0.json').write_text(json.dumps(bucket))
    model_path = tmp_path / 'sealed/DISCOUNT_MODEL.json'
    original = json.dumps(model)
    model_path.write_text(original)
    result = qualify.qualify(dict(root=str(tmp_path), discount_model=str(model_path)))
    assert result['status'] == 'passed' and result['out_of_tolerance_rows'] == 0
    assert result['max_probability_abs_difference'] <= 1e-6
    assert not result['p0_replaced'] and not result['cuda_initialized']
    assert model_path.read_text() == original
    with pytest.raises(FileExistsError):
        qualify.qualify(dict(root=str(tmp_path), discount_model=str(model_path)))
