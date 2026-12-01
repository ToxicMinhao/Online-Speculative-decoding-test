"""Allocate the complete response repair budget using one joint score.

PR73 supplies unchanged detached scores and six chunk moments. This reducer
replaces the native binary HIGH bonus; it does not add a second role-specific
allocation. FKL and PAIR receive the same final repair coefficient.
"""

import torch

from .adaptive_continuation import FrozenDiscount
from .continuation_repair import install_continuation_repair
from .graded_continuation import (
    GradedContinuationRepair, GradedContinuationScore, graded_pool_coefficients,
)
from .kplus import MASS_ATOL, MASS_RTOL


@torch.no_grad()
def common_pool_coefficients(beta, scores, *, budget=None, weighted_score=None):
    """Literal common-score coefficients, independent of HIGH/LOW labels.

    Native callers pass their response-wide chunk sums B and Q. CPU fixtures
    may omit them to calculate the same quantities directly from the pool.
    """
    beta, scores = beta.detach().float(), scores.detach().float()
    budget = beta.sum() if budget is None else budget.detach().float()
    weighted_score = (beta * scores).sum() if weighted_score is None else weighted_score.detach().float()
    if not bool(budget > 0):
        return beta.clone()
    scale = .5 * budget / (budget + weighted_score)
    candidate = beta * (.5 + scale * (1 + scores))
    tolerance = 2e-7 + 5e-6 * beta.abs()
    if (not bool(torch.isfinite(candidate).all())
            or bool((candidate < .75 * beta - tolerance).any())
            or bool((candidate > 1.5 * beta + tolerance).any())
            or not bool(torch.isclose(candidate.sum(), beta.sum(), rtol=MASS_RTOL, atol=MASS_ATOL))):
        raise ValueError('Common-score allocation violates finite/budget/bound contract')
    return candidate


@torch.no_grad()
def common_allocation_summary(beta, high, scores, candidate, native, gated, soft):
    """All movements use one response's complete repair budget as denominator."""
    zero, budget = beta.new_zeros(()), beta.sum()
    summary = dict(
        continuation_repair_budget=budget,
        continuation_moved_weight=(candidate-native).abs().sum()*.5,
        continuation_total_mass_error=candidate.sum()-budget,
        continuation_high_mass_before=native[high].sum(),
        continuation_high_mass_after=candidate[high].sum(),
        continuation_high_mass_error=(candidate-native)[high].sum(),
        continuation_high_count=high.sum().float(),
        continuation_low_count=(~high).sum().float(),
        continuation_changed_high_positions=((candidate != native) & high).sum().float(),
        common_repair_count=zero+len(beta),
        common_empty=zero+float(not len(beta)),
        common_singleton=zero+float(len(beta)==1),
        common_equal_score=zero+float(bool(len(beta)) and bool((scores==scores[0]).all())),
        common_all_high=zero+float(bool(len(beta)) and bool(high.all())),
        common_all_low=zero+float(bool(len(beta)) and not bool(high.any())),
        common_mixed=zero+float(bool(high.any()) and bool((~high).any())),
        common_score_min=scores.amin() if len(scores) else zero,
        common_score_max=scores.amax() if len(scores) else zero,
        common_score_weighted_mean=(beta*scores).sum()/budget if bool(budget>0) else zero,
    )
    for name, reference in (('beta',beta),('native',native),('joint_gated',gated),('joint_soft',soft)):
        difference = candidate-reference
        moved = difference.abs().sum()*.5
        summary.update({
            'common_moved_mass_vs_'+name:moved,
            'common_moved_share_vs_'+name:moved/budget if bool(budget>0) else zero,
            'common_high_mass_change_vs_'+name:difference[high].sum(),
            'common_low_mass_change_vs_'+name:difference[~high].sum(),
        })
    return summary


class CommonContinuationScore(GradedContinuationScore):
    """The unchanged PR73 joint scorer, named for the installed common allocator."""


class CommonContinuationRepair(GradedContinuationRepair):
    """Inherit chunk scoring; replace only the complete-response reduction."""

    def __init__(self, score_provider):
        super().__init__(score_provider)
        self.last_allocation = None

    def reduce_response(self, native_numerator, tail_terms, native_terms, pair_terms,
                        native_metrics, preservation_terms=()):
        high_q, high_fkl, high_pair, low_q, low_fkl, low_pair = tail_terms
        if self._rows:
            beta, high, scores = (torch.cat(values) for values in zip(*self._rows))
        else:
            beta = high_q.new_empty(0)
            high = torch.empty(0, dtype=torch.bool, device=beta.device)
            scores = beta
        self._rows = []
        budget = (native_metrics['kplus_W1']+native_metrics['kplus_W2']).detach()
        weighted_score = (high_q+low_q).detach()
        candidate = common_pool_coefficients(beta, scores, budget=budget, weighted_score=weighted_score)
        soft, native, gated, _ = graded_pool_coefficients(
            beta, high, scores, native_metrics, high_q, low_q)
        summary = common_allocation_summary(beta, high, scores, candidate, native, gated, soft)
        self.last_allocation = dict(beta=beta.detach(), high=high.detach(), score=scores.detach(),
            common=candidate, native=native, joint_gated=gated, joint_soft=soft)

        zero = high_q.new_zeros(())
        correction = correction_fkl = correction_pair = zero
        numerator = native_numerator
        if bool(budget > 0):
            scale = .5 * budget / (budget + weighted_score)
            common_base = .5 + scale
            low_adjust = common_base-native_metrics['kplus_coefficient1'].detach()
            high_adjust = common_base-native_metrics['kplus_coefficient2'].detach()

            def replacement(low_total, high_total, low_weighted, high_weighted):
                return (low_adjust*low_total + high_adjust*high_total
                        + scale*(low_weighted+high_weighted))

            correction = replacement(native_terms[7]+pair_terms[0], native_terms[8]+pair_terms[1],
                                     low_fkl+low_pair, high_fkl+high_pair)
            # Equal/zero scores still remove a mixed pool's native HIGH bonus.
            # Scalar cancellation never proves that the gradient correction is zero.
            numerator = native_numerator+correction
            with torch.no_grad():
                correction_fkl = replacement(native_terms[7], native_terms[8], low_fkl, high_fkl)
                correction_pair = replacement(pair_terms[0], pair_terms[1], low_pair, high_pair)
        summary.update(
            continuation_active_response=zero+float(bool((candidate != native).any())),
            continuation_kappa=zero,
            continuation_mean=weighted_score/budget if bool(budget>0) else zero,
            continuation_score_min=summary['common_score_min'],
            continuation_score_max=summary['common_score_max'],
            continuation_fk_correction=correction_fkl.detach(),
            continuation_pair_correction=correction_pair.detach(),
            continuation_total_correction=correction.detach(),
        )
        summary.update(self.score_provider.summarize_response(beta, high, scores, native_metrics, candidate))
        self.last_summary = summary
        prefix_rows, self._prefix_rows = self._prefix_rows, []
        if self.coefficient_probe is not None:
            preservation, prefix = (torch.cat(values) for values in zip(*prefix_rows))
            self.coefficient_probe(dict(beta=beta, high=high, scores=scores, native=native,
                candidate=candidate, summary=summary, common_allocation=self.last_allocation,
                preservation_coefficients=preservation, preservation_mask=prefix,
                preservation_terms=tuple(term.detach() for term in preservation_terms),
                native_terms=tuple(term.detach() for term in native_terms),
                pair_terms=tuple(term.detach() for term in pair_terms)))
        return numerator, summary


def install_common_continuation(model, discount_model):
    """Install the sole new allocator after ordinary parent restoration."""
    contract = install_continuation_repair(model)
    model.continuation_repair = CommonContinuationRepair(
        CommonContinuationScore(FrozenDiscount('ADAPT', discount_model)))
    model.prefix_allocation.coefficient_probe = model.continuation_repair.observe_prefix_coefficients
    return dict(contract, name='common_score_continuation_credit_v1', predictor_cohort='HIGH+LOW',
        inference_precision='float32', score='unchanged_PR73_joint_continuation_score',
        allocation='beta*(0.5+0.5*B/(B+Q)*(1+u)); complete response repair budget',
        kappa='none; no HIGH-only refinement',
        correction='replace native LOW/HIGH base coefficients by one common score on FKL+PAIR',
        moments=6, additional_forwards=0, additional_head_projections=0)
