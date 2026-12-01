"""CPU FP32 continuation scores and response-wide graded repair allocation.

The production scorer already constructs all twelve features at every slot.
Reuse it unchanged, then admit LOW followers only in this offline experiment.
"""

import torch

from experiments.adaptive_continuation_pilot.readout import score_parent_receipt
from online_feedback.adaptive_continuation import FrozenDiscount, adaptive_scores_from_margins
from online_feedback.continuation_repair import high_pool_coefficients
from online_feedback.kplus import MASS_ATOL, MASS_RTOL, group_terms, redistribute_response


VIEWS = ('CURRENT', 'JOINT_GATED', 'JOINT_SOFT', 'CONST_LOW_SOFT')


@torch.no_grad()
def generalized_scores_from_margins(margins, correct, valid, discount, *, low_constant=None):
    """Preserve HIGH arithmetic exactly; extend the same features to LOW."""
    scored = adaptive_scores_from_margins(margins, correct, valid, discount)
    slots = torch.arange(16)
    first = scored['features'][..., 0]
    low_eligible = scored['low'].unsqueeze(-1) & valid & correct & (slots > first)
    discounts = scored['discounts'].clone()
    if low_constant is None:
        discounts[low_eligible] = discount(scored['features'][low_eligible])
    else:
        discounts[low_eligible] = low_constant
    # Feature 6 is the carried correct-follower minimum, including earlier
    # islands; feature 4 counts all errors through the current follower.
    shared_credit = scored['features'][..., 6] / scored['features'][..., 4]
    low_extra = (torch.where(low_eligible, shared_credit, 0.0) * discounts).sum(-1) / 14
    return dict(scored, score=scored['score'] + low_extra,
                eligible=scored['eligible'] | low_eligible, discounts=discounts)


def _chunk_moment(values):
    """Keep physical eight-block boundaries, including a final partial chunk."""
    parts = [values[start:start + 8].sum() for start in range(0, len(values), 8)]
    return sum(parts[1:], parts[0]) if parts else values.new_zeros(())


def _geometry(receipt):
    blocks = receipt['blocks']
    labels = torch.tensor([block['labels'] for block in blocks], dtype=torch.long).reshape(-1, 16)
    proposals = torch.tensor([block['proposals'] for block in blocks], dtype=torch.long).reshape(-1, 16)
    valid = torch.tensor([block['valid'] for block in blocks], dtype=torch.bool).reshape(-1, 16)
    margins = torch.zeros_like(labels, dtype=torch.float32)
    for index, block in enumerate(blocks):
        for position in block['positions']:
            margins[index, position['position']] = position['margin']
    slots = torch.arange(16)
    first = torch.where(valid & (proposals != labels), slots, 16).amin(-1)
    selection = valid & (slots <= first.unsqueeze(-1))
    weights = torch.exp(-((slots - 1).clamp_min(0).float()) / 7).expand_as(margins) * valid
    zero = torch.zeros_like(margins)
    pieces = [group_terms(zero[start:start + 8], proposals[start:start + 8], labels[start:start + 8],
                          weights[start:start + 8], selection[start:start + 8])
              for start in range(0, len(blocks), 8)]
    terms = (tuple(sum((part[index] for part in pieces[1:]), pieces[0][index]) for index in range(6))
             if pieces else (margins.new_zeros(()),) * 6)
    selected_weight = _chunk_moment(weights * selection)
    _, native = redistribute_response(margins.new_zeros(()), selected_weight, terms)
    repair = first < 16
    block_beta = weights.gather(-1, first.clamp_max(15).unsqueeze(-1)).squeeze(-1)
    return dict(margins=margins, correct=proposals == labels, valid=valid,
                first=first, repair=repair, block_beta=block_beta,
                beta=block_beta[repair], native=native, denominator=selected_weight + 1e-6)


@torch.no_grad()
def graded_coefficients(beta, high, scores, native, high_score_moment, low_score_moment):
    """Apply the specified graded allocator once across one complete response."""
    old, ordinary, _ = high_pool_coefficients(beta, high, scores, native, high_score_moment)
    if not len(beta) or bool(low_score_moment == 0):
        return old
    if len(beta) == 1 or (not bool(high.any()) and bool((scores == scores[0]).all())):
        return beta.clone()

    high_weight = native['kplus_W2']
    total_weight = native['kplus_W1'] + high_weight
    mean_g = (high_weight + low_score_moment) / total_weight
    g = torch.where(high, 1.0, scores)
    candidate = beta * (0.5 + 0.5 * (1 + g) / (1 + mean_g))
    if int(high.sum()) > 1 and not bool((scores[high] == scores[high][0]).all()):
        high_mean = high_score_moment / high_weight
        base_high_multiplier = 0.5 + 1 / (1 + mean_g)
        kappa = torch.minimum(base_high_multiplier - 1, 1.5 - base_high_multiplier)
        candidate[high] += kappa * beta[high] * (scores[high] - high_mean)
    return candidate


def _check_coefficients(coefficients, beta, high):
    tolerance = 2e-7 + 5e-6 * beta.abs()
    mass_error = coefficients.sum() - beta.sum()
    if (not bool(torch.isfinite(coefficients).all())
            or bool((coefficients < 0.75 * beta - tolerance).any())
            or bool((coefficients > 1.5 * beta + tolerance).any())
            or bool((coefficients[high] < beta[high] - tolerance[high]).any())
            or not bool(torch.isclose(coefficients.sum(), beta.sum(), rtol=MASS_RTOL, atol=MASS_ATOL))):
        raise ValueError('Graded allocation violates coefficient conservation or bounds')
    return float(mass_error.abs())


def _pattern(block, first):
    symbols = ['C' if p['correct'] else 'X' for p in block['positions']]
    followers = symbols[first:]
    if followers and followers[0] == 'C':
        stratum = 'immediate_match'
    elif 'C' not in followers:
        stratum = 'no_correct_follower'
    elif followers.index('C') == 1:
        stratum = 'adjacent_mismatch_later_correct'
    else:
        stratum = 'several_adjacent_errors_later_correct'
    return ''.join(symbols), stratum


@torch.no_grad()
def score_response(before_receipt, current_model, joint_model, low_constant):
    """Return four-view repair rows, response summaries, and parity checks.

    Source/transition metadata is attached by the replay caller. Native token
    identities never leave this function in published allocation tables.
    """
    geometry = _geometry(before_receipt)
    margins, correct, valid = (geometry[key] for key in ('margins', 'correct', 'valid'))
    current = adaptive_scores_from_margins(margins, correct, valid, FrozenDiscount('ADAPT', current_model))
    joint = generalized_scores_from_margins(margins, correct, valid, FrozenDiscount('ADAPT', joint_model))
    constant = generalized_scores_from_margins(margins, correct, valid,
        FrozenDiscount('ADAPT', joint_model), low_constant=low_constant)
    repairs, beta = geometry['repair'], geometry['beta']
    high = current['high'][repairs]
    scores = {'CURRENT': current['score'], 'JOINT_GATED': joint['score'],
              'JOINT_SOFT': joint['score'], 'CONST_LOW_SOFT': constant['score']}
    block_rows, response_rows, coefficients_by_view = [], [], {}
    high_weight = geometry['native']['kplus_W2']
    total_weight = geometry['native']['kplus_W1'] + high_weight
    count, high_count = len(beta), int(high.sum())
    pool_type = ('EMPTY' if not count else 'ALL_HIGH' if high_count == count
                 else 'ALL_LOW' if high_count == 0 else 'MIXED')
    denominator = geometry['denominator']
    max_mass_error = 0.0
    for view in VIEWS:
        block_scores = scores[view]
        repair_scores = block_scores[repairs]
        high_moment = _chunk_moment(geometry['block_beta'] * current['high'] * block_scores)
        low_moment = _chunk_moment(geometry['block_beta'] * current['low'] * block_scores)
        if view in ('CURRENT', 'JOINT_GATED'):
            coefficients, _, _ = high_pool_coefficients(
                beta, high, repair_scores, geometry['native'], high_moment)
        else:
            coefficients = graded_coefficients(beta, high, repair_scores,
                geometry['native'], high_moment, low_moment)
        coefficients_by_view[view] = coefficients
        max_mass_error = max(max_mass_error, _check_coefficients(coefficients, beta, high))
        effective = coefficients / denominator
        response_rows.append(dict(view=view, B=float(total_weight), B_H=float(high_weight),
            D_R=float(denominator), f_R=float(high_weight / total_weight) if count else 0.0,
            s_R=float(low_moment / total_weight) if count else 0.0,
            pool_type=pool_type, repair_count=count, high_count=high_count, low_count=count - high_count,
            coefficient_sum=float(coefficients.sum()), high_coefficient_mass=float(coefficients[high].sum()),
            low_coefficient_mass=float(coefficients[~high].sum()),
            positive_low_scores=int(((repair_scores > 0) & ~high).sum())))
        for repair_index, block_index in enumerate(repairs.nonzero().flatten().tolist()):
            block = before_receipt['blocks'][block_index]
            first = int(geometry['first'][block_index])
            pattern, stratum = _pattern(block, first)
            block_rows.append(dict(view=view, block_index=block_index,
                anchor=before_receipt['anchors'][block_index], role='HIGH' if high[repair_index] else 'LOW',
                pattern=pattern, pattern_stratum=stratum, e=first,
                beta=float(beta[repair_index]), score=float(repair_scores[repair_index]),
                coefficient=float(coefficients[repair_index]),
                effective_coefficient=float(effective[repair_index]),
                multiplier=float(coefficients[repair_index] / beta[repair_index])))

    # The independent entry point retains its original eight-block reductions.
    # It is reused only as a CPU numerical compatibility check, never a model call.
    binding = dict(ordinal=before_receipt.get('response_ordinal', 0), anchors=before_receipt['anchors'])
    oracle = score_parent_receipt(before_receipt, binding,
        {'CONST': FrozenDiscount('CONST', current_model), 'ADAPT': FrozenDiscount('ADAPT', current_model)})
    old_coefficients = torch.tensor(oracle['allocations'].get('ADAPT', {}).get('coefficients', []), dtype=torch.float32)
    torch.testing.assert_close(coefficients_by_view['CURRENT'], old_coefficients, rtol=5e-6, atol=2e-7)
    old_scores = torch.tensor([row['scores']['ADAPT'] for row in oracle['blocks']], dtype=torch.float32)
    torch.testing.assert_close(current['score'], old_scores, rtol=2e-6, atol=2e-7)
    torch.testing.assert_close(denominator, torch.tensor(oracle['denominator']), rtol=2e-6, atol=2e-7)
    torch.testing.assert_close(joint['score'][current['high']], constant['score'][current['high']], rtol=0, atol=0)
    max_feature_error = 0.0
    for follower in oracle['followers']:
        block_index = before_receipt['anchors'].index(follower['anchor'])
        actual = current['features'][block_index, follower['position']]
        expected = torch.tensor(follower['features'])
        torch.testing.assert_close(actual, expected, rtol=2e-6, atol=2e-7)
        max_feature_error = max(max_feature_error, float((actual - expected).abs().max()))
    return block_rows, response_rows, dict(current_parity=True,
        parity_repair_positions=count, parity_high_followers=len(oracle['followers']),
        max_current_feature_error=max_feature_error,
        max_current_score_error=float((current['score'] - old_scores).abs().max()) if len(old_scores) else 0.,
        max_current_coefficient_error=float((coefficients_by_view['CURRENT'] - old_coefficients).abs().max()) if count else 0.,
        max_coefficient_mass_error=max_mass_error, allocation_views_checked=len(VIEWS),
        draft_forwards=0, optimizer_steps=0)
