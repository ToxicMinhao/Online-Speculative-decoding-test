"""Focused numerical fixtures for LOW scoring and response-wide allocation."""

import math

import unittest
import torch

from online_feedback.adaptive_continuation import FEATURE_NAMES, adaptive_scores_from_margins
from online_feedback.continuation_repair import high_pool_coefficients
from online_feedback.kplus import redistribute_response
from .allocation import (_check_coefficients, _geometry, generalized_scores_from_margins,
                         graded_coefficients, score_response)


def block(pattern):
    labels = list(range(16))
    proposals = labels.copy()
    positions = []
    for slot, symbol in enumerate(pattern, 1):
        correct = symbol == 'C'
        proposals[slot] = labels[slot] if correct else 31
        margin = 2 * math.atanh(0.7) if correct else -2.0
        positions.append(dict(position=slot, margin=margin, correct=correct))
    error = next((i for i, symbol in enumerate(pattern, 1) if symbol == 'X'), -1)
    prefix = error - 1 if error > 0 else len(pattern)
    end = (next((i - 1 for i in range(error + 1, len(pattern) + 1) if pattern[i - 1] == 'X'), len(pattern))
           if error > 0 else len(pattern))
    return dict(labels=labels, proposals=proposals,
        valid=[False] + [True] * len(pattern) + [False] * (15 - len(pattern)),
        positions=positions, roles=dict(L=prefix, e=error, K=end, m=len(pattern)))


def receipt(patterns):
    return dict(record_id='fixture', anchors=[32 * i for i in range(len(patterns))],
                blocks=[block(pattern) for pattern in patterns])


def model(probability=.4):
    return dict(feature_names=list(FEATURE_NAMES), mean=[0.] * 12, scale=[1.] * 12,
                coefficients=[0.] * 12, intercept=math.log(probability / (1 - probability)), constant=probability)


def constant(features):
    return torch.full(features.shape[:-1], .4, dtype=torch.float32)


def check_scores_match_hand_calculations_and_high_path():
    inputs = _geometry(receipt(['XXC', 'XXXC', 'XX', 'XCXC']))
    arguments = [inputs[key] for key in ('margins', 'correct', 'valid')]
    actual = generalized_scores_from_margins(*arguments, constant)
    torch.testing.assert_close(actual['score'], torch.tensor([.01, .7 * .4 / (3 * 14), 0., .06]),
                               rtol=2e-6, atol=2e-7)
    original = adaptive_scores_from_margins(*arguments, constant)
    assert torch.equal(actual['score'][actual['high']], original['score'][actual['high']])
    assert actual['eligible'].sum() == 3


def check_correct_tie_keeps_eligibility_but_zeroes_carried_support():
    inputs = _geometry(receipt(['XXCXC']))
    inputs['margins'][0, 3] = 0
    actual = generalized_scores_from_margins(
        inputs['margins'], inputs['correct'], inputs['valid'], constant)
    assert actual['eligible'][0, 3] and actual['eligible'][0, 5]
    assert actual['score'].item() == 0
    assert actual['features'][0, 5, 6].item() == 0


def native_for(beta, high):
    low_weight, high_weight = beta[~high].sum(), beta[high].sum()
    zero = beta.new_zeros(())
    _, native = redistribute_response(zero, beta.sum(),
        (low_weight, high_weight, zero, zero, (~high).sum().float(), high.sum().float()))
    return native


def allocate(beta, high, scores):
    native = native_for(beta, high)
    high_moment = (beta * high * scores).sum()
    low_moment = (beta * ~high * scores).sum()
    values = graded_coefficients(beta, high, scores, native, high_moment, low_moment)
    _check_coefficients(values, beta, high)
    return values, native, high_moment


def check_zero_low_scores(high):
    high = torch.tensor(high, dtype=torch.bool)
    beta = torch.exp(-torch.arange(len(high), dtype=torch.float32) / 7)
    scores = torch.linspace(.1, .8, len(high)) * high if len(high) else beta
    actual, native, high_moment = allocate(beta, high, scores)
    expected, _, _ = high_pool_coefficients(beta, high, scores, native, high_moment)
    assert torch.equal(actual, expected)


def check_singleton(high):
    beta = torch.tensor([.4])
    actual, _, _ = allocate(beta, torch.tensor([high]), torch.tensor([.2]))
    assert torch.equal(actual, beta)


def check_all_low_equal_is_exact_neutral_and_unequal_redistributes():
    beta = torch.tensor([1., .7, .3])
    high = torch.zeros(3, dtype=torch.bool)
    equal, _, _ = allocate(beta, high, torch.tensor([.2, .2, .2]))
    changed, _, _ = allocate(beta, high, torch.tensor([.1, .2, .4]))
    assert torch.equal(equal, beta)
    assert changed[0] < beta[0] and changed[2] > beta[2]


def check_bounds_and_conservation_on_different_pools():
    rng = torch.Generator().manual_seed(20261201)
    for size in (2, 7, 16, 63):
        for fraction in (0., .3, .8, 1.):
            beta = torch.exp(-torch.randint(0, 15, (size,), generator=rng).float() / 7)
            high = torch.rand(size, generator=rng) < fraction
            scores = torch.rand(size, generator=rng) * .5
            allocate(beta, high, scores)


def check_response_matches_old_chunks_and_includes_no_error_denominator():
    patterns = ['XCXC', 'XXC', 'CXCXC', 'XX', 'CCC', 'XCCXC', 'XXXXC', 'CCXC', 'CCCCCC']
    blocks, responses, checks = score_response(receipt(patterns), model(), model(.6), .1)
    assert checks['current_parity'] and checks['max_current_coefficient_error'] == 0
    assert checks['max_current_score_error'] == 0
    assert len(blocks) == 7 * 4
    assert all(row['D_R'] > row['B'] for row in responses)
    soft_high = [(r['anchor'], r['score']) for r in blocks if r['view'] == 'JOINT_SOFT' and r['role'] == 'HIGH']
    constant_high = [(r['anchor'], r['score']) for r in blocks if r['view'] == 'CONST_LOW_SOFT' and r['role'] == 'HIGH']
    assert soft_high == constant_high
    by_view = {row['view']: row for row in responses}
    assert by_view['CURRENT']['s_R'] == 0
    assert by_view['JOINT_SOFT']['s_R'] > 0


def check_empty_and_no_error_responses_remain_visible():
    for patterns in ([], ['CCCC']):
        blocks, responses, checks = score_response(receipt(patterns), model(), model(), .4)
        assert blocks == [] and len(responses) == 4
        assert all(row['pool_type'] == 'EMPTY' for row in responses)
        assert checks['parity_repair_positions'] == 0


class AllocationTests(unittest.TestCase):
    def test_scores_match_hand_calculations_and_high_path(self):
        check_scores_match_hand_calculations_and_high_path()

    def test_correct_tie(self):
        check_correct_tie_keeps_eligibility_but_zeroes_carried_support()

    def test_zero_low_scores_recover_old_allocator(self):
        for high in ([True, True, False], [False, False, False], [True, True, True], []):
            with self.subTest(high=high):
                check_zero_low_scores(high)

    def test_singleton_is_neutral(self):
        for high in (False, True):
            check_singleton(high)

    def test_all_low_equal_and_unequal(self):
        check_all_low_equal_is_exact_neutral_and_unequal_redistributes()

    def test_conservation_and_bounds(self):
        check_bounds_and_conservation_on_different_pools()

    def test_original_chunk_path_and_denominator(self):
        check_response_matches_old_chunks_and_includes_no_error_denominator()

    def test_empty_response(self):
        check_empty_and_no_error_responses_remain_visible()


if __name__ == '__main__':
    unittest.main()
