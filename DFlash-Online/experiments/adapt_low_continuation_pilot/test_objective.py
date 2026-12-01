"""FP32 mathematical oracle and native-layout checks for the graded reducer."""

import unittest

import torch

from experiments.adapt_low_continuation_cpu.allocation import (
    _geometry, generalized_scores_from_margins as cpu_scores, graded_coefficients,
)
from experiments.adapt_low_continuation_cpu.test_allocation import (
    constant, model, native_for, receipt,
)
from online_feedback.adaptive_continuation import FrozenDiscount
from online_feedback.continuation_repair import ContinuationRepair
from online_feedback.graded_continuation import (
    GradedContinuationRepair, GradedContinuationScore, allocation_summary,
    generalized_scores_from_margins, graded_pool_coefficients,
)


class QuietScores:
    def reset(self):
        pass

    def summarize_response(self, *args):
        return {}


def response_fixture(beta, high, scores, *, constant_losses=False):
    beta, scores = beta.float(), scores.float()
    fkl = (torch.ones_like(beta) if constant_losses else torch.linspace(.2, 2., len(beta))).requires_grad_()
    pair = (torch.ones_like(beta) if constant_losses else torch.linspace(.5, 1., len(beta))).requires_grad_()
    native = native_for(beta, high)
    low_fkl, high_fkl = (beta[~high] * fkl[~high]).sum(), (beta[high] * fkl[high]).sum()
    low_pair, high_pair = (beta[~high] * pair[~high]).sum(), (beta[high] * pair[high]).sum()
    # A detached prefix numerator represents unchanged C preservation. It also
    # contributes to the response denominator without entering the repair pool.
    numerator = (fkl.new_tensor(4.)
                 + native['kplus_coefficient1'] * (low_fkl + low_pair)
                 + native['kplus_coefficient2'] * (high_fkl + high_pair))
    native_terms = [fkl.new_zeros(())] * 11
    native_terms[7:9] = [low_fkl, high_fkl]
    pair_terms = (low_pair, high_pair, fkl.new_zeros(()))
    tail_terms = ((beta[high] * scores[high]).sum(),
                  (beta[high] * scores[high] * fkl[high]).sum(),
                  (beta[high] * scores[high] * pair[high]).sum(),
                  (beta[~high] * scores[~high]).sum(),
                  (beta[~high] * scores[~high] * fkl[~high]).sum(),
                  (beta[~high] * scores[~high] * pair[~high]).sum())
    return fkl, pair, native, numerator, native_terms, pair_terms, tail_terms


def run_reducer(beta, high, scores, *, constant_losses=False, legacy=False):
    fkl, pair, native, numerator, nt, pt, tt = response_fixture(
        beta, high, scores, constant_losses=constant_losses)
    reducer = ContinuationRepair(QuietScores()) if legacy else GradedContinuationRepair(QuietScores())
    reducer._rows = [(beta, high, scores)]
    value, summary = reducer.reduce_response(numerator, tt[:3] if legacy else tt, nt, pt, native)
    denominator = beta.sum() + 3 + 1e-6
    gradients = torch.autograd.grad(value / denominator, (fkl, pair))
    return value, gradients, summary, native, tt, numerator


class ObjectiveTests(unittest.TestCase):
    def test_positive_low_derivatives_match_pr72_for_both_losses(self):
        beta = torch.tensor([1., .8, .6, .3])
        high = torch.tensor([True, False, True, False])
        scores = torch.tensor([.2, .1, .6, .4])
        _, grads, _, native, tt, _ = run_reducer(beta, high, scores)
        expected = graded_coefficients(beta, high, scores, native, tt[0], tt[3]) / (beta.sum() + 3 + 1e-6)
        for gradient in grads:
            torch.testing.assert_close(gradient, expected, rtol=5e-6, atol=2e-7)

    def test_random_pool_gradient_oracle_and_bounds(self):
        rng = torch.Generator().manual_seed(20261201)
        for size in (2, 7, 17):
            for high_fraction in (0., .3, .8, 1.):
                beta = torch.exp(-torch.randint(0, 15, (size,), generator=rng).float()/7)
                high = torch.rand(size, generator=rng) < high_fraction
                scores = torch.rand(size, generator=rng)*.5
                _, gradients, _, native, terms, _ = run_reducer(beta, high, scores)
                expected = graded_coefficients(beta, high, scores, native, terms[0], terms[3])
                torch.testing.assert_close(expected.sum(), beta.sum(), rtol=2e-6, atol=2e-7)
                for gradient in gradients:
                    torch.testing.assert_close(gradient, expected/(beta.sum()+3+1e-6),
                                               rtol=5e-6, atol=2e-7)

    def test_single_high_does_not_neutralize_mixed_low_credit(self):
        beta = torch.tensor([1., .8, .6])
        high = torch.tensor([True, False, False])
        scores = torch.tensor([.2, .1, .4])
        _, grads, summary, native, tt, _ = run_reducer(beta, high, scores)
        expected = graded_coefficients(beta, high, scores, native, tt[0], tt[3]) / (beta.sum() + 3 + 1e-6)
        self.assertTrue(summary['continuation_active_response'])
        self.assertGreater(summary['graded_low_net_mass'], 0)
        torch.testing.assert_close(grads[0], expected, rtol=5e-6, atol=2e-7)

    def test_zero_low_credit_recovers_legacy_value_and_gradients_exactly(self):
        beta = torch.tensor([1., .8, .6])
        high = torch.tensor([True, False, True])
        scores = torch.tensor([.2, 0., .6])
        actual = run_reducer(beta, high, scores)
        expected = run_reducer(beta, high, scores, legacy=True)
        self.assertTrue(torch.equal(actual[0], expected[0]))
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(actual[1], expected[1])))
        self.assertEqual(actual[2]['graded_coefficient_moved_mass'], 0)

    def test_zero_scalar_correction_does_not_drop_gradient_graph(self):
        beta = torch.ones(3)
        high = torch.tensor([False, False, False])
        scores = torch.tensor([0., 0., 1.])
        value, gradients, summary, _, _, numerator = run_reducer(
            beta, high, scores, constant_losses=True)
        self.assertTrue(torch.equal(value, numerator))
        self.assertEqual(summary['continuation_total_correction'], 0)
        self.assertFalse(torch.equal(gradients[0], beta / (beta.sum() + 3 + 1e-6)))
        torch.testing.assert_close(gradients[0], torch.tensor([.875, .875, 1.25]) / (6 + 1e-6))

    def test_neutral_pools_keep_the_original_numerator_object(self):
        for high_values, score_values in (([False], [.7]), ([True], [.7]),
                                          ([False, False], [.3, .3]), ([], [])):
            beta = torch.ones(len(high_values))
            high, scores = torch.tensor(high_values, dtype=torch.bool), torch.tensor(score_values)
            _, _, native, numerator, nt, pt, tt = response_fixture(beta, high, scores)
            reducer = GradedContinuationRepair(QuietScores())
            reducer._rows = [(beta, high, scores)]
            actual, _ = reducer.reduce_response(numerator, tt, nt, pt, native)
            self.assertIs(actual, numerator)

    def test_all_high_recovers_legacy_exactly(self):
        beta, high, scores = torch.tensor([1., .7]), torch.ones(2, dtype=torch.bool), torch.tensor([.2, .5])
        actual, expected = run_reducer(beta, high, scores), run_reducer(beta, high, scores, legacy=True)
        self.assertTrue(torch.equal(actual[0], expected[0]))
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(actual[1], expected[1])))

    def test_complete_response_chunks_share_one_allocation(self):
        beta = torch.linspace(.3, 1., 11)
        high = torch.arange(11) % 3 == 0
        scores = torch.linspace(0., .8, 11)
        fkl, pair, native, numerator, nt, pt, full = response_fixture(beta, high, scores)
        chunks = []
        for start in (0, 8):
            sl = slice(start, start + 8)
            hi, lo = beta[sl] * high[sl] * scores[sl], beta[sl] * ~high[sl] * scores[sl]
            chunks.append((hi.sum(), (hi*fkl[sl]).sum(), (hi*pair[sl]).sum(),
                           lo.sum(), (lo*fkl[sl]).sum(), (lo*pair[sl]).sum()))
        moments = tuple(a+b for a, b in zip(*chunks))
        reducer = GradedContinuationRepair(QuietScores())
        reducer._rows = [(beta[:8], high[:8], scores[:8]), (beta[8:], high[8:], scores[8:])]
        value, summary = reducer.reduce_response(numerator, moments, nt, pt, native)
        gradients = torch.autograd.grad(value/(beta.sum()+3+1e-6), (fkl, pair))
        expected = graded_coefficients(beta, high, scores, native, moments[0], moments[3])/(beta.sum()+3+1e-6)
        for gradient in gradients:
            torch.testing.assert_close(gradient, expected, rtol=5e-6, atol=2e-7)
        self.assertEqual(summary['graded_repair_count'], 11)

    def test_score_parity_and_low_shared_bound(self):
        geometry = _geometry(receipt(['XXC', 'XCXC', 'XXXC', 'CCCC']))
        arguments = [geometry[key] for key in ('margins', 'correct', 'valid')]
        expected = cpu_scores(*arguments, constant)
        actual = generalized_scores_from_margins(*arguments, constant)
        for key in ('score', 'old_score', 'features', 'discounts', 'eligible'):
            self.assertTrue(torch.equal(actual[key], expected[key]), key)
        self.assertGreater(actual['shared_score'][0], expected['shared_score'][0])
        self.assertTrue(bool((actual['shared_score'] >= actual['score']).all()))

    def test_native_provider_respects_eos_padding_and_recompute_collection(self):
        labels = torch.arange(16).reshape(1, 16)
        logits = torch.full((1, 16, 32), -4., dtype=torch.bfloat16)
        logits.scatter_(-1, labels.unsqueeze(-1), 2.)
        logits[0, 1:3, 31] = 4.  # LOW; correct followers start at position three.
        proposals = logits.argmax(-1)
        weights = torch.ones((1, 16)); weights[:, 0] = 0
        selection = torch.zeros_like(weights, dtype=torch.bool); selection[:, 1] = True
        provider = GradedContinuationScore(FrozenDiscount('ADAPT', model()))
        reducer = GradedContinuationRepair(provider)
        error = selection
        fkl, pair = torch.ones_like(weights, requires_grad=True), torch.ones(1, requires_grad=True)
        with reducer.collect_response():
            terms = reducer.chunk_terms(logits, fkl, proposals, labels, weights, selection,
                                        (error, pair), eos_token_ids=(4,))
        self.assertEqual(len(reducer._rows), 1)
        self.assertEqual(sum(len(x) for x in provider._discounts), 2)
        recomputed = reducer.chunk_terms(logits, fkl, proposals, labels, weights, selection,
                                        (error, pair), eos_token_ids=(4,))
        self.assertEqual(len(reducer._rows), 1)
        self.assertEqual(sum(len(x) for x in provider._discounts), 2)
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(terms, recomputed)))
        self.assertFalse(terms[0].requires_grad); self.assertFalse(terms[3].requires_grad)
        self.assertTrue(terms[4].requires_grad); self.assertTrue(terms[5].requires_grad)

    def test_summary_uses_all_repairs_and_preserves_neutral_all_low_visibility(self):
        beta = torch.tensor([1., .7, .3]); high = torch.tensor([True, False, False])
        scores = torch.tensor([.2, .1, .4]); native = native_for(beta, high)
        candidate, ordinary, legacy, _ = graded_pool_coefficients(
            beta, high, scores, native, (beta*high*scores).sum(), (beta*~high*scores).sum())
        row = allocation_summary(beta, high, candidate, ordinary, legacy)
        self.assertEqual(row['continuation_repair_budget'], beta.sum())
        self.assertEqual(row['graded_coefficient_moved_share'],
                         row['graded_coefficient_moved_mass'] / beta.sum())
        self.assertEqual(row['graded_mixed'], 1)
        self.assertEqual(row['graded_low_increased'] + row['graded_low_decreased'] + row['graded_low_unchanged'], 2)


if __name__ == '__main__':
    unittest.main()
