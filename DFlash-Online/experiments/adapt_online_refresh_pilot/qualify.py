"""CPU-only actual-D0 fixed-scaler parity check before pilot model work."""

import argparse
import json
from pathlib import Path
import time
import traceback

import numpy as np
import torch

from experiments.adaptive_continuation_pilot.discount import EXPECTED_COHORT
from experiments.continuation_credit_cpu.prediction import _losses, _sample_weights
from online_feedback.adaptive_continuation import FrozenDiscount
from online_feedback.storage import write_json
from .predictor import cohort, fixed_scaler_fit, load_historical_bucket, make_bucket


ABSOLUTE_TOLERANCE = 1e-6
RELATIVE_TOLERANCE = 1e-5


def qualify(plan, output=None):
    output = Path(output) if output else Path(plan['root']) / 'QUALIFICATION.json'
    if output.exists():
        raise FileExistsError('Keep the existing fixed-scaler qualification: ' + str(output))
    if torch.cuda.is_initialized():
        raise RuntimeError('This qualification must run before CUDA/model work')
    started = time.perf_counter()
    result = dict(status='running', scope='Actual historical D0 CPU fitting parity only',
        absolute_tolerance=ABSOLUTE_TOLERANCE, relative_tolerance=RELATIVE_TOLERANCE,
        probability_dtype='float32', fitting_dtype='float64',
        draft_forwards=0, teacher_forwards=0, backwards=0, optimizer_steps=0,
        p0_replaced=False, cuda_initialized=False)
    try:
        sealed = Path(plan['root']) / 'sealed/D0.json'
        if sealed.exists():
            bucket = json.loads(sealed.read_text())
            canonical = make_bucket('D0', bucket['rows'])
            if (bucket['transition'] != 'D0' or bucket['status'] != 'completed'
                    or canonical['rows'] != bucket['rows'] or canonical['cohort'] != bucket['cohort']):
                raise ValueError('Sealed historical D0 rows or identities are invalid')
            result['historical_source'] = str(sealed)
        else:
            bucket = load_historical_bucket(plan['historical_records'])
            result['historical_source'] = plan['historical_records']
        rows = bucket['rows']
        if cohort(rows) != EXPECTED_COHORT:
            raise ValueError('Actual historical D0 cohort differs: ' + repr(cohort(rows)))
        p0 = json.loads(Path(plan['discount_model']).read_text())
        fitted, diagnostics = fixed_scaler_fit(rows, p0)
        result.update(cohort=cohort(rows), fit=diagnostics)
        if fitted is None:
            raise ValueError('Historical fixed-scaler qualification fit failed: ' + repr(diagnostics))
        features = torch.tensor([row['features'] for row in rows], dtype=torch.float32, device='cpu')
        p0_probability = FrozenDiscount('ADAPT', p0)(features).numpy()
        fit_probability = FrozenDiscount('ADAPT', fitted)(features).numpy()
        difference = np.abs(fit_probability - p0_probability)
        within = np.isclose(fit_probability, p0_probability,
            atol=ABSOLUTE_TOLERANCE, rtol=RELATIVE_TOLERANCE)
        target = np.asarray([row['target'] for row in rows], dtype=np.float64)
        weights = _sample_weights(rows)
        weights /= weights.sum()
        metrics = {}
        for name, probabilities in (('P0', p0_probability), ('refit', fit_probability)):
            metrics[name] = {key: float(weights @ values)
                for key, values in _losses(probabilities.astype(np.float64), target).items()}
        result.update(max_probability_abs_difference=float(difference.max()),
            mean_probability_abs_difference=float(weights @ difference),
            out_of_tolerance_rows=int((~within).sum()), metrics=metrics,
            log_loss_difference=metrics['refit']['log_loss'] - metrics['P0']['log_loss'],
            fixed_fields_unchanged=all(fitted[key] == p0[key] for key in ('mean', 'scale', 'constant')))
        if not within.all() or not result['fixed_fields_unchanged']:
            raise ValueError('Actual-D0 refit probabilities differ from saved P0 beyond the declared tolerance')
        if torch.cuda.is_initialized():
            raise RuntimeError('CPU qualification unexpectedly initialized CUDA')
        result['status'] = 'passed'
    except BaseException as error:
        result.update(status='failed', error=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        result.update(wall_s=time.perf_counter() - started, cuda_initialized=torch.cuda.is_initialized())
        write_json(output, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = qualify(json.loads(args.plan.read_text()), args.output)
    print(json.dumps({key: result[key] for key in ('status', 'cohort', 'max_probability_abs_difference',
                                                  'out_of_tolerance_rows', 'wall_s')}))


if __name__ == '__main__':
    main()
