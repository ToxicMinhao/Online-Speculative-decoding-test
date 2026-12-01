"""PR72's graded LOW continuation credit in the native C + K+ + PAIR loss.

Scores and allocation coefficients are detached FP32 quantities. Six additive
moments preserve the existing BF16 FKL and FP32 PAIR graphs across head chunks;
the existing objective still applies its denominator once per response.
"""

import torch

from .adaptive_continuation import (
    AdaptiveContinuationScore, FrozenDiscount, adaptive_scores_from_margins,
)
from .continuation_repair import (
    ContinuationRepair, continuation_scores, high_pool_coefficients,
    install_continuation_repair,
)
from .first_error import valid_prefix_mask
from .kplus import MASS_ATOL, MASS_RTOL


@torch.no_grad()
def generalized_scores_from_margins(margins, correct, valid, discount, *, old_scores=None):
    """Keep production HIGH arithmetic; admit correct LOW followers as in PR72."""
    scored = adaptive_scores_from_margins(
        margins, correct, valid, discount, old_scores=old_scores)
    slots = torch.arange(16, device=margins.device)
    low_eligible = (scored['low'].unsqueeze(-1) & valid & correct
                    & (slots > scored['features'][..., 0]))
    discounts = scored['discounts'].clone()
    discounts[low_eligible] = discount(scored['features'][low_eligible])
    shared_credit = scored['features'][..., 6] / scored['features'][..., 4]
    low_credit = torch.where(low_eligible, shared_credit, 0.0)
    score = scored['score'] + (low_credit * discounts).sum(-1) / 14
    shared = scored['shared_score'] + low_credit.sum(-1) / 14
    if (not bool(torch.isfinite(score).all()) or bool((score < scored['old_score']).any())
            or bool((score > shared).any()) or bool((shared > 1).any())):
        raise ValueError('Graded continuation left its old/shared score bounds')
    return dict(scored, score=score, shared_score=shared,
                eligible=scored['eligible'] | low_eligible, discounts=discounts)


class GradedContinuationScore(AdaptiveContinuationScore):
    @torch.no_grad()
    def __call__(self, logits, proposals, labels, weights, selection,
                 eos_token_ids=(), *, collect=False):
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
        scored = generalized_scores_from_margins(
            margins, proposals == labels, valid, self.discount, old_scores=old_score)
        if collect:
            errors = low | high
            old = old_score.unsqueeze(-1).expand_as(weights)[errors]
            self._old_scores.append(old)
            self._discounts.append(scored['discounts'][scored['eligible']])
            moment = (weights.detach()[errors].float() * high[errors] * old).sum()
            self._old_weighted_score = (moment if self._old_weighted_score is None
                                        else self._old_weighted_score + moment)
        return scored['score'], low, high

    @torch.no_grad()
    def summarize_response(self, beta, high, scores, native_metrics, candidate):
        summary = super().summarize_response(beta, high, scores, native_metrics, candidate)
        budget = native_metrics['kplus_W1'] + native_metrics['kplus_W2']
        summary['adaptive_tail_repair_budget'] = budget
        summary['adaptive_tail_moved_share'] = (
            summary['adaptive_tail_moved_weight'] / budget if bool(budget > 0)
            else budget.new_zeros(()))
        return summary


@torch.no_grad()
def graded_pool_coefficients(beta, high, scores, native_metrics, high_moment, low_moment):
    """Literal PR72 coefficients plus factors used by the differentiable reducer."""
    beta, high, scores = beta.detach().float(), high.detach(), scores.detach().float()
    high_moment, low_moment = high_moment.detach(), low_moment.detach()
    legacy, native, old_pool = high_pool_coefficients(
        beta, high, scores, native_metrics, high_moment)
    zero = beta.new_zeros(())
    pool = dict(old_pool, branch='legacy', centered=False, scale=zero,
                low_adjust=zero, high_adjust=zero)
    candidate = legacy
    if len(beta) and bool(low_moment > 0):
        neutral = len(beta) == 1 or (not bool(high.any()) and bool((scores == scores[0]).all()))
        pool.update(branch='neutral' if neutral else 'graded', active=not neutral,
                    kappa=zero, mean=zero)
        candidate = beta.clone()
        if not neutral:
            high_weight = native_metrics['kplus_W2'].detach()
            total_weight = native_metrics['kplus_W1'].detach() + high_weight
            mean_g = (high_weight + low_moment) / total_weight
            scale = 0.5 / (1 + mean_g)
            g = torch.where(high, 1.0, scores)
            candidate = beta * (0.5 + 0.5 * (1 + g) / (1 + mean_g))
            centered = int(high.sum()) > 1 and not bool((scores[high] == scores[high][0]).all())
            mean, kappa = zero, zero
            if centered:
                mean = high_moment / high_weight
                high_multiplier = 0.5 + 1 / (1 + mean_g)
                kappa = torch.minimum(high_multiplier - 1, 1.5 - high_multiplier)
                candidate[high] += kappa * beta[high] * (scores[high] - mean)
            pool.update(centered=centered, kappa=kappa, mean=mean, scale=scale,
                        low_adjust=0.5 + scale - native_metrics['kplus_coefficient1'].detach(),
                        high_adjust=0.5 + 2 * scale - native_metrics['kplus_coefficient2'].detach())
    tolerance = 2e-7 + 5e-6 * beta.abs()
    if (not bool(torch.isfinite(candidate).all())
            or bool((candidate < .75 * beta - tolerance).any())
            or bool((candidate > 1.5 * beta + tolerance).any())
            or bool((candidate[high] < beta[high] - tolerance[high]).any())
            or not bool(torch.isclose(candidate.sum(), beta.sum(), rtol=MASS_RTOL, atol=MASS_ATOL))):
        raise ValueError('Graded continuation violates repair conservation or bounds')
    return candidate, native, legacy, pool


@torch.no_grad()
def allocation_summary(beta, high, candidate, native, legacy):
    """Movement relative to HIGH-only allocation at the same predictor scores."""
    zero = beta.new_zeros(())
    budget = beta.sum()
    difference = candidate - legacy
    moved = difference.abs().sum() * .5
    return dict(
        continuation_repair_budget=budget,
        continuation_moved_weight=(candidate - native).abs().sum() * .5,
        continuation_total_mass_error=candidate.sum() - budget,
        continuation_high_mass_before=native[high].sum(),
        continuation_high_mass_after=candidate[high].sum(),
        continuation_high_mass_error=candidate[high].sum() - native[high].sum(),
        continuation_high_count=zero + int(high.sum()),
        continuation_low_count=zero + int((~high).sum()),
        continuation_changed_high_positions=((candidate != native) & high).sum().float(),
        graded_coefficient_moved_mass=moved,
        graded_coefficient_moved_share=moved / budget if bool(budget > 0) else zero,
        graded_low_net_mass=difference[~high].sum(),
        graded_low_increased=((difference > 0) & ~high).sum().float(),
        graded_low_decreased=((difference < 0) & ~high).sum().float(),
        graded_low_unchanged=((difference == 0) & ~high).sum().float(),
        graded_repair_count=zero + len(beta),
        graded_all_low=zero + float(bool(len(beta)) and not bool(high.any())),
        graded_all_high=zero + float(bool(len(beta)) and bool(high.all())),
        graded_mixed=zero + float(bool(high.any()) and bool((~high).any())),
        graded_empty=zero + float(not len(beta)),
        graded_singleton=zero + float(len(beta) == 1),
    )


class GradedContinuationRepair(ContinuationRepair):
    def chunk_terms(self, logits, token_loss, proposals, labels, weights, selection,
                    pair_rows, eos_token_ids=()):
        scores, low, high = self.score_provider(
            logits, proposals, labels, weights, selection, eos_token_ids,
            collect=self._collecting)
        errors, pair_extra = pair_rows
        beta = weights.detach()[errors].float()
        repair_scores = scores.detach().unsqueeze(-1).expand_as(weights)[errors]
        is_high = high[errors]
        weighted_high = beta * is_high * repair_scores
        weighted_low = beta * ~is_high * repair_scores
        if self._collecting:
            self._rows.append((beta, is_high.detach(), repair_scores))
        return (weighted_high.sum().detach(),
                (weighted_high * token_loss[errors]).sum(),
                (weighted_high * pair_extra).sum(),
                weighted_low.sum().detach(),
                (weighted_low * token_loss[errors]).sum(),
                (weighted_low * pair_extra).sum())

    def reduce_response(self, native_numerator, tail_terms, native_terms, pair_terms,
                        native_metrics, preservation_terms=()):
        high_moment, high_fkl, high_pair, low_moment, low_fkl, low_pair = tail_terms
        if self._rows:
            beta, high, scores = (torch.cat(values) for values in zip(*self._rows))
        else:
            beta = high_moment.new_empty(0)
            high = torch.empty(0, dtype=torch.bool, device=beta.device)
            scores = beta
        candidate, native, legacy, pool = graded_pool_coefficients(
            beta, high, scores, native_metrics, high_moment, low_moment)
        activity = allocation_summary(beta, high, candidate, native, legacy)
        activity['graded_positive_low_scores'] = ((scores > 0) & ~high).sum().float()
        if pool['branch'] == 'legacy':
            # Preserve the established computation graph, including exact no-ops.
            numerator, summary = super().reduce_response(
                native_numerator, tail_terms[:3], native_terms, pair_terms,
                native_metrics, preservation_terms)
            summary.update(activity)
            self.last_summary = summary
            return numerator, summary

        self._rows = []
        zero = high_moment.new_zeros(())
        numerator = native_numerator
        total_correction = correction_fkl = correction_pair = zero
        if pool['active']:
            def correction(low_total, high_total, low_weighted, high_weighted):
                result = (pool['low_adjust'] * low_total + pool['high_adjust'] * high_total
                          + pool['scale'] * low_weighted)
                if pool['centered']:
                    result = result + pool['kappa'] * (high_weighted - pool['mean'] * high_total)
                return result

            total_correction = correction(
                native_terms[7] + pair_terms[0], native_terms[8] + pair_terms[1],
                low_fkl + low_pair, high_fkl + high_pair)
            # Do not omit a zero-valued correction: its derivative can be nonzero.
            numerator = native_numerator + total_correction
            with torch.no_grad():
                correction_fkl = correction(native_terms[7], native_terms[8], low_fkl, high_fkl)
                correction_pair = correction(pair_terms[0], pair_terms[1], low_pair, high_pair)
        summary = dict(activity,
            continuation_active_response=zero + float(pool['active']),
            continuation_kappa=pool['kappa'], continuation_mean=pool['mean'],
            continuation_score_min=scores[high].amin() if bool(high.any()) else zero,
            continuation_score_max=scores[high].amax() if bool(high.any()) else zero,
            continuation_fk_correction=correction_fkl.detach(),
            continuation_pair_correction=correction_pair.detach(),
            continuation_total_correction=total_correction.detach())
        summary.update(self.score_provider.summarize_response(
            beta, high, scores, native_metrics, candidate))
        self.last_summary = summary
        prefix_rows, self._prefix_rows = self._prefix_rows, []
        if self.coefficient_probe is not None:
            preservation, prefix = (torch.cat(values) for values in zip(*prefix_rows))
            self.coefficient_probe(dict(beta=beta, high=high, scores=scores,
                native=native, candidate=candidate, summary=summary,
                preservation_coefficients=preservation, preservation_mask=prefix,
                preservation_terms=tuple(term.detach() for term in preservation_terms),
                native_terms=tuple(term.detach() for term in native_terms),
                pair_terms=tuple(term.detach() for term in pair_terms)))
        return numerator, summary


def install_graded_continuation(model, discount_model):
    """Install after native parent restoration; CURRENT uses its old installer."""
    contract = install_continuation_repair(model)
    model.continuation_repair = GradedContinuationRepair(
        GradedContinuationScore(FrozenDiscount('ADAPT', discount_model)))
    model.prefix_allocation.coefficient_probe = model.continuation_repair.observe_prefix_coefficients
    return dict(contract, name='graded_low_continuation_credit_v1',
                predictor_cohort='HIGH+LOW', inference_precision='float32',
                score='old + sum_eligible(correct_minimum/error_count * joint_discount)/14',
                allocation='PR72 graded LOW eligibility; conserved complete repair budget',
                kappa='min(c_HIGH_new-1,1.5-c_HIGH_new)',
                correction='response-wide LOW/HIGH base change plus centered HIGH term on FKL+PAIR',
                moments=6, additional_forwards=0, additional_head_projections=0)
