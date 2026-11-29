"""Full historical fit and frozen FP32 inference, without model imports."""

import json

import numpy as np
import pytest
from scipy.special import expit

from experiments.adaptive_continuation_pilot.discount import fit_discount_model, predict_discount
from experiments.continuation_credit_cpu.prediction import (
    SEVERITY_FEATURES, _features, _fit_logistic, _sample_weights,
)


def historical_rows():
    rows = []
    for response in range(8):
        for anchor in range(1 + response % 2):
            for position in range(4, 6 + response % 3):
                rows.append(dict(record_id=f'r{response}', response_ordinal=response,
                    anchor=anchor, position=position, target=int((response + position) % 3 == 0),
                    e=1, r=1, n=8, distance=position - 1, error_count=2 + int(position > 5),
                    u_old=.05, w=.2 + response / 20, first_error_deficit=response / 10,
                    prefix_margin=0., empty_prefix=True, later_mean_deficit=position / 10,
                    later_max_deficit=position / 8))
    return rows


def test_full_fit_exactly_reuses_prior_settings_and_equal_group_weights():
    rows = historical_rows()
    weights = _sample_weights(rows)
    features = _features(rows, severity=True)
    labels = np.asarray([row['target'] for row in rows], dtype=float)
    _, reference = _fit_logistic(features, labels, weights, features)
    model = fit_discount_model(rows)
    assert model['feature_names'] == list(SEVERITY_FEATURES)
    assert model['constant'] == np.average(labels, weights=weights)
    assert model['cohort'] == dict(rows=len(rows), blocks=12, responses=8)
    for key in ('mean', 'scale', 'intercept', 'coefficients'):
        assert model[key] == reference[key]
    assert model['scale'][0] == model['scale'][2] == 1
    assert model['fit_settings']['l2_penalty'] == 1e-3
    assert model['fit_settings']['maxiter'] == 2000
    for response in range(8):
        assert sum(w for w, row in zip(weights, rows) if row['record_id'] == f'r{response}') == pytest.approx(1 / 8)


def test_saved_model_inference_is_fp32_and_unclipped():
    model = json.loads(json.dumps(fit_discount_model(historical_rows())))
    features = _features(historical_rows(), severity=True)
    actual = predict_discount(features, model)
    expected = expit(np.float32(model['intercept']) +
        ((features.astype(np.float32) - np.asarray(model['mean'], np.float32)) /
         np.asarray(model['scale'], np.float32)) @ np.asarray(model['coefficients'], np.float32))
    np.testing.assert_array_equal(actual, expected)
    assert actual.dtype == np.float32
    extreme = dict(model, intercept=-1000., coefficients=[0.] * 12)
    assert predict_discount(features[:1], extreme)[0] == 0
    assert predict_discount(features[:1], dict(extreme, intercept=1000.))[0] == 1


def test_full_fit_is_order_invariant_and_does_not_consume_global_rng():
    rows = historical_rows()
    before = np.random.get_state()
    model = fit_discount_model(rows)
    after = np.random.get_state()
    assert model == fit_discount_model(list(reversed(rows)))
    for first, second in zip(before, after):
        np.testing.assert_equal(first, second)


def test_wrong_cohort_duplicates_and_one_class_do_not_silently_fit():
    rows = historical_rows()
    with pytest.raises(ValueError, match='cohort changed'):
        fit_discount_model(rows, expected_cohort=dict(rows=2234, blocks=914, responses=128))
    with pytest.raises(ValueError, match='unique'):
        fit_discount_model(rows + rows[:1])
    with pytest.raises(ValueError, match='fit failed'):
        fit_discount_model([dict(row, target=1) for row in rows])
