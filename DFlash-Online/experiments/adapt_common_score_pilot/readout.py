"""Common-score allocation views on the inherited causal joint readout."""
from functools import partial
import time

import torch

from experiments.adapt_low_continuation_cpu.allocation import _geometry, _chunk_moment
from experiments.adapt_low_continuation_pilot import readout as joint
from online_feedback.common_continuation import common_pool_coefficients
from online_feedback.graded_continuation import generalized_scores_from_margins, graded_pool_coefficients

# Forecast rows and post-event labels retain the qualified expanded joint schema.
complete_transition = joint.complete_transition
prospective_metrics = joint.prospective_metrics


@torch.no_grad()
def score_predictions(receipt, binding, discounts, predictor_version, *, shadow_model,
                      shadow_version, low_constant):
    """Same predictions and causal labels; only the candidate allocation changes."""
    started = time.perf_counter()
    result = joint.score_predictions(receipt, binding, discounts, predictor_version,
        shadow_model=shadow_model, shadow_version=shadow_version, low_constant=low_constant)
    for block in result['blocks']:
        block['scores']['COMMON_SCORE'] = block['scores']['JOINT_SOFT']
    geometry = _geometry(receipt)
    scored = generalized_scores_from_margins(geometry['margins'], geometry['correct'],
                                            geometry['valid'], discounts['ADAPT'])
    repairs, beta = geometry['repair'], geometry['beta']
    high, scores = scored['high'][repairs], scored['score'][repairs]
    high_moment = _chunk_moment(geometry['block_beta'] * scored['high'] * scored['score'])
    low_moment = _chunk_moment(geometry['block_beta'] * scored['low'] * scored['score'])
    graded, native, gated, _ = graded_pool_coefficients(
        beta, high, scores, geometry['native'], high_moment, low_moment)
    budget = geometry['native']['kplus_W1'] + geometry['native']['kplus_W2']
    common = common_pool_coefficients(beta, scores, budget=budget,
                                      weighted_score=high_moment+low_moment)
    denominator = geometry['denominator']
    # These are numerical views on the same pre-event blocks, not trained arms.
    for name, coefficient in (('BETA',beta), ('NATIVE',native), ('JOINT_GATED',gated),
                              ('JOINT_SOFT',graded), ('COMMON_SCORE',common)):
        result['allocations'][name] = dict(coefficients=coefficient.tolist(),
                                          effective_coefficients=(coefficient/denominator).tolist())
    result.update(allocation='COMMON_SCORE', role_labels_used_for_allocation=False,
                  coefficient_bounds=[.75,1.5], wall_s=time.perf_counter()-started,
                  scope='At most64 diagnostic anchors; same joint forecasts and common-score allocation before training')
    return result


def read_boundary(trainer, bindings, output, *, phase, event, p0_model=None,
                  deployed_model=None, predictor_version=None, shadow_model=None,
                  shadow_version=None, low_constant=None):
    scorer = None
    if phase == 'before':
        scorer = partial(score_predictions, shadow_model=shadow_model,
                         shadow_version=shadow_version, low_constant=low_constant)
    return joint.original.read_boundary(trainer, bindings, output, phase=phase, event=event,
        p0_model=p0_model, deployed_model=deployed_model, predictor_version=predictor_version,
        score_fn=scorer)
