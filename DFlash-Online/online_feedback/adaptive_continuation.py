"""Frozen historical discounts for current-forward continuation credit.

Only the detached continuation score changes. The existing response-wide
allocator and its factorized FKL + PAIR gradient remain in ContinuationRepair.
"""

import torch

from .continuation_repair import (
    continuation_scores, high_pool_coefficients, install_continuation_repair,
)
from .first_error import valid_prefix_mask


FEATURE_NAMES = (
    'e', 'r', 'n', 'distance', 'error_count', 'u_old', 'w',
    'log1p_first_error_deficit', 'log1p_prefix_margin', 'empty_prefix',
    'log1p_later_mean_deficit', 'log1p_later_max_deficit',
)


class FrozenDiscount:
    """One immutable CPU fit, cast once per device for FP32 inference."""

    def __init__(self, mode, model):
        if mode not in ('CONST', 'ADAPT') or tuple(model['feature_names']) != FEATURE_NAMES:
            raise ValueError('Discount mode or historical feature order differs from the fixed contract')
        self.mode = mode
        self.constant = float(model['constant'])
        self.mean = torch.tensor(model['mean'], dtype=torch.float32)
        self.scale = torch.tensor(model['scale'], dtype=torch.float32)
        self.coefficients = torch.tensor(model['coefficients'], dtype=torch.float32)
        self.intercept = torch.tensor(model['intercept'], dtype=torch.float32)
        parameters = torch.cat((self.mean, self.scale, self.coefficients, self.intercept.reshape(1)))
        if (self.mean.shape != (12,) or self.scale.shape != (12,) or self.coefficients.shape != (12,)
                or not 0 <= self.constant <= 1 or not bool(torch.isfinite(parameters).all())
                or bool((self.scale <= 0).any())):
            raise ValueError('Frozen discount parameters must be finite with positive scales')
        self._device_parameters = {}

    @torch.no_grad()
    def __call__(self, features):
        features = features.detach().float()
        if self.mode == 'CONST':
            return features.new_full(features.shape[:-1], self.constant)
        key = features.device
        if key not in self._device_parameters:
            self._device_parameters[key] = tuple(value.to(key) for value in
                (self.mean, self.scale, self.coefficients, self.intercept))
        mean, scale, coefficients, intercept = self._device_parameters[key]
        # The probability clipping used by PR67's log-loss report is absent here.
        return torch.sigmoid(intercept + ((features - mean) / scale) @ coefficients)


@torch.no_grad()
def adaptive_scores_from_margins(margins, correct, valid, discount, *, old_scores=None):
    """Score compact [..., 16] blocks; keep native tie correctness separate.

    ``valid`` is the native seed-excluded contiguous mask through EOS. Features
    have shape [..., 16, 12]; only ``eligible`` rows enter the frozen predictor.
    Production passes u_old from the established native scorer. Readouts may
    omit it to evaluate the same formula directly on retained compact margins.
    """
    if margins.shape[-1] != 16 or margins.shape != correct.shape or margins.shape != valid.shape:
        raise ValueError('Adaptive continuation requires matching sixteen-slot compact tensors')
    margins, correct, valid = margins.detach().float(), correct.detach(), valid.detach()
    if not bool(torch.isfinite(margins[valid]).all()):
        raise ValueError('Nonfinite valid continuation margin')
    slots = torch.arange(16, device=margins.device)
    errors = valid & ~correct
    first = torch.where(errors, slots, 16).amin(-1)
    last = torch.where(valid, slots, 0).amax(-1)
    followers = valid & (slots > first.unsqueeze(-1))
    later_errors = followers & ~correct
    next_error = torch.where(later_errors, slots, 16).amin(-1)
    run_end = torch.minimum(next_error - 1, last)
    run_length = (run_end - first).clamp_min(0)
    high = (first < 16) & (run_length > 0)
    low = (first < 16) & ~high
    eligible = high.unsqueeze(-1) & followers & correct & (slots > run_end.unsqueeze(-1))

    support = torch.tanh(margins / 2).clamp_min(0)
    if old_scores is None:
        running = torch.where(followers, support, 1.0).cummin(-1).values
        old_scores = (running * followers).sum(-1) / 14
    old_scores = old_scores.detach().float()
    # Errors increment the divisor, but do not reset the minimum over correct
    # followers. A correctly predicted zero-margin tie makes that minimum zero.
    minimum = torch.where(followers & correct, support, 1.0).cummin(-1).values
    later_count = later_errors.long().cumsum(-1)
    error_count = 1 + later_count
    deficit = (-margins).clamp_min(0)
    later_deficit = torch.where(later_errors, deficit, 0.0)
    later_mean = later_deficit.cumsum(-1) / later_count.clamp_min(1)
    later_max = later_deficit.cummax(-1).values
    prefix = valid & (slots < first.unsqueeze(-1))
    prefix_margin = torch.where(prefix, margins, torch.inf).amin(-1)
    prefix_margin = torch.where(prefix.any(-1), prefix_margin, 0.0)
    first_deficit = deficit.gather(-1, first.clamp_max(15).unsqueeze(-1)).squeeze(-1)

    def across_slots(value):
        return value.unsqueeze(-1).expand_as(margins)

    features = torch.stack((
        across_slots(first), across_slots(run_length), across_slots((last - first).clamp_min(0)),
        slots - first.unsqueeze(-1), error_count, across_slots(old_scores), minimum,
        across_slots(torch.log1p(first_deficit)), across_slots(torch.log1p(prefix_margin)),
        across_slots(first == 1), torch.log1p(later_mean), torch.log1p(later_max),
    ), dim=-1).float()
    discounts = torch.zeros_like(margins)
    discounts[eligible] = discount(features[eligible])
    shared_extra = torch.where(eligible, minimum / error_count, 0.0)
    score = old_scores + (shared_extra * discounts).sum(-1) / 14
    shared = old_scores + shared_extra.sum(-1) / 14
    if (not bool(torch.isfinite(score).all()) or bool((score < old_scores).any())
            or bool((score > shared).any()) or bool((shared > 1).any())):
        raise ValueError('Discounted continuation left its old/shared score bounds')
    return dict(score=score, old_score=old_scores, shared_score=shared,
                high=high, low=low, eligible=eligible, features=features,
                discounts=discounts, support=support)


class AdaptiveContinuationScore:
    """Score-provider adapter; compact diagnostics are original-forward only."""

    def __init__(self, discount):
        self.discount = discount
        self.reset()

    def reset(self):
        self._old_scores = []
        self._discounts = []
        self._old_weighted_score = None

    @torch.no_grad()
    def __call__(self, logits, proposals, labels, weights, selection, eos_token_ids=(), *, collect=False):
        old_score, low, high = continuation_scores(
            logits, proposals, labels, weights, selection, eos_token_ids)
        valid = valid_prefix_mask(labels, weights, eos_token_ids)
        selected, canonical = logits.detach()[valid], labels[valid]
        wrong = selected.clone()
        wrong.scatter_(-1, canonical.unsqueeze(-1), -torch.inf)
        rivals = wrong.argmax(-1)
        margins = torch.zeros_like(weights, dtype=torch.float32)
        margins[valid] = (selected.gather(-1, canonical.unsqueeze(-1)).squeeze(-1).float()
                          - selected.gather(-1, rivals.unsqueeze(-1)).squeeze(-1).float())
        scored = adaptive_scores_from_margins(
            margins, proposals == labels, valid, self.discount, old_scores=old_score)
        if collect:
            errors = low | high
            old = old_score.unsqueeze(-1).expand_as(weights)[errors]
            self._old_scores.append(old)
            self._discounts.append(scored['discounts'][scored['eligible']])
            # Match the established chunk-then-response summation order exactly.
            moment = (weights.detach()[errors].float() * high[errors] * old).sum()
            self._old_weighted_score = (moment if self._old_weighted_score is None
                                        else self._old_weighted_score + moment)
        return scored['score'], low, high

    @torch.no_grad()
    def summarize_response(self, beta, high, scores, native_metrics, candidate):
        old = torch.cat(self._old_scores) if self._old_scores else beta.new_empty(0)
        probabilities = torch.cat(self._discounts) if self._discounts else beta.new_empty(0)
        moment = beta.new_zeros(()) if self._old_weighted_score is None else self._old_weighted_score
        old_tail, native, _ = high_pool_coefficients(beta, high, old, native_metrics, moment)
        moved = (candidate - old_tail).abs().sum() * 0.5
        high_mass = native[high].sum()
        zero = beta.new_zeros(())
        summary = dict(
            adaptive_tail_moved_weight=moved,
            adaptive_tail_high_mass=high_mass,
            adaptive_tail_moved_share=moved / high_mass if bool(high_mass > 0) else zero,
            adaptive_tail_normalized_moved_weight=moved / (native_metrics['kplus_S'] + 1e-6),
            adaptive_tail_changed_high_positions=((candidate != old_tail) & high).sum().float(),
        )
        for name, values in (('score', scores[high]), ('old_score', old[high]),
                             ('score_increase', scores[high] - old[high]), ('discount', probabilities)):
            summary.update({f'adaptive_{name}_count': zero + values.numel(),
                            f'adaptive_{name}_sum': values.sum(),
                            f'adaptive_{name}_square_sum': values.square().sum(),
                            f'adaptive_{name}_min': values.amin() if values.numel() else zero,
                            f'adaptive_{name}_max': values.amax() if values.numel() else zero})
        self.reset()
        return summary


def install_adaptive_continuation(model, mode, discount_model=None):
    """Attach a fixed score substitution after restoring the common parent."""
    if mode == 'TAIL':
        return install_continuation_repair(model)
    discount = FrozenDiscount(mode, discount_model)
    contract = install_continuation_repair(model, score_provider=AdaptiveContinuationScore(discount))
    return dict(contract, name='adaptive_continuation_credit_v1', mode=mode,
                feature_names=list(FEATURE_NAMES), inference_precision='float32',
                score='old + sum_eligible(correct_minimum/error_count * frozen_discount)/14',
                discount_probability_clipping=False)
