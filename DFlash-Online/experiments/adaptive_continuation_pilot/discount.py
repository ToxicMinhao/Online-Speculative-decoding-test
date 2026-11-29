"""One historical full-data fit; frozen FP32 discounts for the new event."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from experiments.continuation_credit_cpu.prediction import (
    PENALTY, SEVERITY_FEATURES, _features, _fit_logistic, _sample_weights,
)
from experiments.continuation_credit_cpu.records import load_records


EXPECTED_COHORT = dict(rows=2234, blocks=914, responses=128)


def fit_discount_model(follower_rows, *, source=None, expected_cohort=None):
    """Fit all eligible historical rows, never the prospective event's outcomes.

    Reuse PR67's weighting, standardization and optimizer exactly. JSON retains
    the FP64 fit; every inference implementation casts these parameters to FP32.
    """
    rows = sorted(follower_rows, key=lambda row: (row['record_id'], row['anchor'], row['position']))
    identities = [(row['record_id'], row['anchor'], row['position']) for row in rows]
    if not rows or len(set(identities)) != len(rows):
        raise ValueError('Historical fit requires nonempty unique follower occurrences')
    cohort = dict(rows=len(rows), blocks=len({key[:2] for key in identities}),
                  responses=len({key[0] for key in identities}))
    if expected_cohort is not None and cohort != expected_cohort:
        raise ValueError(f'Historical fitting cohort changed: {cohort}')
    features = _features(rows, severity=True)
    target = np.asarray([row['target'] for row in rows], dtype=np.float64)
    if not np.isfinite(features).all() or not np.isin(target, [0, 1]).all():
        raise ValueError('Historical predictor needs finite features and binary labels')
    weights = _sample_weights(rows)
    _, fit = _fit_logistic(features, target, weights, features)
    if fit['status'] != 'fitted':
        raise ValueError('Historical full-data fit failed: ' + str(fit))
    return dict(
        schema='adaptive_continuation_discount_v1', status='fitted',
        feature_names=list(SEVERITY_FEATURES),
        **{key: fit[key] for key in ('mean', 'scale', 'intercept', 'coefficients')},
        constant=float(np.average(target, weights=weights)), cohort=cohort, source=source,
        fit_settings=dict(dtype='float64', inference_dtype='float32',
            weights='equal eligible responses, then blocks, then followers',
            standardization='weighted full-data mean and variance; constant-column scale=1',
            loss='weighted mean BCE + 0.5 * l2_penalty * squared standardized coefficients',
            l2_penalty=PENALTY, intercept_penalized=False, optimizer='L-BFGS-B',
            maxiter=2000, gtol=1e-9, ftol=1e-12,
            probability_clipping='none during inference; log-loss reporting only'),
        fit_diagnostics={key: fit[key] for key in
            ('message', 'iterations', 'objective', 'gradient_max_abs', 'training_prevalence')},
        scope='Full historical native-CONTROL transition fit, frozen before new feedback outcomes; not an OOF ensemble',
    )


def predict_discount(features, model):
    """FP32 numerical reference for the current-forward contextual predictor."""
    features = np.asarray(features, dtype=np.float32)
    mean = np.asarray(model['mean'], dtype=np.float32)
    scale = np.asarray(model['scale'], dtype=np.float32)
    coefficients = np.asarray(model['coefficients'], dtype=np.float32)
    logits = np.float32(model['intercept']) + ((features - mean) / scale) @ coefficients
    return expit(logits).astype(np.float32, copy=False)


def fit_from_records(root):
    _, followers, _, source = load_records(root)
    return fit_discount_model(followers, source=source, expected_cohort=EXPECTED_COHORT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--records', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    arguments = parser.parse_args()
    model = fit_from_records(arguments.records)
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    with arguments.output.open('x') as stream:
        json.dump(model, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(dict(status=model['status'], cohort=model['cohort'], constant=model['constant'])))


if __name__ == '__main__':
    main()
