"""Synthetic CPU checks of the frozen discount and unchanged response allocator."""

import copy
import math
import unittest
from unittest import mock

import numpy as np
import torch

from experiments.continuation_credit_cpu.prediction import _features
from online_feedback.adaptive_continuation import (
    FEATURE_NAMES, AdaptiveContinuationScore, FrozenDiscount,
    adaptive_scores_from_margins, install_adaptive_continuation,
)
from online_feedback.continuation_repair import (
    ContinuationRepair, high_pool_coefficients,
    install_continuation_repair,
)
from online_feedback.first_error import first_error_mask, valid_prefix_mask
from test_continuation_repair import literal_coefficients, native_pool, reduced_native
from test_kplus_objective import mixed_logits
from test_repair_conditional_kl import make_model


def discount_model(constant=.4):
    return dict(feature_names=list(FEATURE_NAMES), mean=[0.] * 12, scale=[1.] * 12,
                coefficients=[0.] * 12, intercept=0., constant=constant)


def compact_block(values, correctness=None):
    """Proposal-only margin list becomes one native-shaped compact block."""
    margins = torch.zeros(1, 1, 16)
    margins[0, 0, 1:len(values) + 1] = torch.tensor(values)
    valid = torch.zeros_like(margins, dtype=torch.bool)
    valid[0, 0, 1:len(values) + 1] = True
    correct = margins >= 0
    if correctness is not None:
        correct[0, 0, 1:len(values) + 1] = torch.tensor(correctness)
    return margins, correct, valid


def native_fixture():
    """Two distinct HIGH blocks, one LOW block and one wholly correct block."""
    logits = torch.full((1, 4, 16, 5), -3., dtype=torch.bfloat16)
    logits[..., 0] = 2
    logits[..., 1] = 0
    labels = torch.zeros(1, 4, 16, dtype=torch.long)
    weights = torch.ones_like(labels, dtype=torch.float32)
    weights[..., 0] = 0
    weights[..., 7:] = 0
    for block, errors in enumerate(((1, 3), (2, 4), (1, 2, 4), ())):
        for position in errors:
            logits[0, block, position, 0] = -.5
        if block == 1:
            logits[0, block, 5, 0] = .5
    weights *= torch.tensor([.7, .4, .9, .3]).reshape(1, 4, 1)
    return logits, labels, weights


def literal_feature_rows(margins, correct, valid, old_score):
    """Independent scalar traversal, passed through PR67's frozen feature builder."""
    positions = [j for j in range(1, 16) if bool(valid[j])]
    errors = [j for j in positions if not bool(correct[j])]
    if not errors:
        return [], []
    e, m = errors[0], positions[-1]
    k = e
    while k < m and bool(correct[k + 1]):
        k += 1
    if k == e:
        return [], []
    w, error_count, later_deficits = 1., 1, []
    rows, indices = [], []
    for j in range(e + 1, m + 1):
        if not bool(correct[j]):
            error_count += 1
            later_deficits.append(max(0., -float(margins[j])))
            continue
        w = min(w, max(0., math.tanh(float(margins[j]) / 2)))
        if j <= k:
            continue
        indices.append(j)
        rows.append(dict(
            e=e, r=k-e, n=m-e, distance=j-e, error_count=error_count,
            u_old=old_score, w=w,
            first_error_deficit=max(0., -float(margins[e])),
            prefix_margin=min((float(margins[t]) for t in range(1, e)), default=0.),
            empty_prefix=e == 1,
            later_mean_deficit=sum(later_deficits)/len(later_deficits),
            later_max_deficit=max(later_deficits),
        ))
    return rows, indices


class AdaptiveContinuationObjectiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def tearDown(self):
        self.assertFalse(torch.cuda.is_initialized())

    def test_handoff_example_and_zero_one_endpoints(self):
        tensors = compact_block([-1., 2*math.atanh(.8), -2.,
                                 2*math.atanh(.6), 2*math.atanh(.9)])
        for rho in (0., .4, 1.):
            scored = adaptive_scores_from_margins(*tensors, FrozenDiscount('CONST', discount_model(rho)))
            self.assertAlmostEqual(float(scored['score']), (.8 + .6*rho)/14, places=7)
            self.assertAlmostEqual(float(scored['shared_score']), 1.4/14, places=7)
            self.assertEqual(scored['eligible'].nonzero()[:, -1].tolist(), [4, 5])
            if rho == 0:
                self.assertTrue(torch.equal(scored['score'], scored['old_score']))
            if rho == 1:
                self.assertTrue(torch.equal(scored['score'], scored['shared_score']))

    def test_multiple_islands_and_native_ties(self):
        tensors = compact_block([-1., 2., 0., 1., -3., .5, 0., 4.],
                                [False, True, False, True, False, True, True, True])
        result = adaptive_scores_from_margins(*tensors, FrozenDiscount('CONST', discount_model(1.)))
        self.assertEqual(result['features'][0, 0, 4, 4].item(), 2)
        self.assertEqual(result['features'][0, 0, 6, 4].item(), 3)
        self.assertEqual(result['features'][0, 0, 8, 6].item(), 0.)
        expected = (math.tanh(1.) + math.tanh(.5)/2 + math.tanh(.25)/3)/14
        self.assertAlmostEqual(float(result['score']), expected, places=7)
        # Wrong ties count as errors, although their hinge-style deficit is zero.
        self.assertEqual(result['features'][0, 0, 4, 10].item(), 0.)

    def test_current_features_and_predictions_match_pr67_reference(self):
        model = discount_model()
        model.update(mean=np.linspace(-.3, .5, 12).tolist(), scale=np.linspace(.5, 2., 12).tolist(),
                     coefficients=np.linspace(-.6, .4, 12).tolist(), intercept=.7)
        tensors = compact_block([1.5, .25, -2., 3., -1., 2., 0., .4, -4., 1.],
                                [True, True, False, True, False, True, False, True, False, True])
        result = adaptive_scores_from_margins(*tensors, FrozenDiscount('ADAPT', model))
        rows, indices = literal_feature_rows(*(x[0, 0] for x in tensors), float(result['old_score']))
        reference = _features(rows, severity=True).astype(np.float32)
        actual = result['features'][0, 0, indices]
        np.testing.assert_allclose(actual.numpy(), reference, rtol=2e-6, atol=2e-7)
        from experiments.adaptive_continuation_pilot.discount import predict_discount
        probability = predict_discount(reference, model)
        np.testing.assert_allclose(result['discounts'][0, 0, indices].numpy(), probability,
                                   rtol=2e-6, atol=2e-7)
        self.assertEqual(float(actual[0, 2]), 7.)  # Available followers, not errors.
        self.assertEqual(float(actual[0, 4]), 2.)
        self.assertEqual(float(actual[0, 9]), 0.)

    def test_native_bf16_margin_gather_matches_literal_vocabulary_scan(self):
        logits, labels, weights = native_fixture()
        logits[0, 0, 5, 2] = 1.75
        logits[0, 1, 6, 2] = 2.  # Correct tie: canonical index zero wins.
        labels[0, 2, 2] = 3
        logits[0, 2, 2] = torch.tensor([0., -2., -2., 0., -2.])  # Wrong tie.
        proposals = logits.argmax(-1)
        selection = first_error_mask(proposals, labels, weights)
        model = discount_model()
        model['coefficients'] = np.linspace(-.1, .1, 12).tolist()
        provider = AdaptiveContinuationScore(FrozenDiscount('ADAPT', model))
        score, _, _ = provider(logits, proposals, labels, weights, selection)
        valid = valid_prefix_mask(labels, weights)
        margins = torch.zeros_like(weights)
        for block in range(4):
            for position in range(1, 7):
                values = logits[0, block, position].float().tolist()
                canonical = int(labels[0, block, position])
                margins[0, block, position] = values[canonical] - max(
                    value for index, value in enumerate(values) if index != canonical)
        compact = adaptive_scores_from_margins(
            margins, proposals == labels, valid, FrozenDiscount('ADAPT', model))
        torch.testing.assert_close(score, compact['score'], rtol=0, atol=0)
        from experiments.adaptive_continuation_pilot.discount import predict_discount
        for block in range(4):
            rows, _ = literal_feature_rows(margins[0, block], (proposals == labels)[0, block],
                                           valid[0, block], float(compact['old_score'][0, block]))
            if rows:
                probabilities = predict_discount(_features(rows, severity=True), model)
                expected = float(compact['old_score'][0, block]) + sum(
                    row['w']/row['error_count']*float(probability)
                    for row, probability in zip(rows, probabilities))/14
                self.assertAlmostEqual(float(score[0, block]), expected, places=7)

    def test_scorer_detaches_preserves_rng_and_does_not_clip_probability(self):
        tensors = compact_block([-1., 2., -1., 2.])
        tensors[0].requires_grad_()
        model = discount_model()
        model['intercept'] = 100.
        before = torch.get_rng_state().clone()
        result = adaptive_scores_from_margins(*tensors, FrozenDiscount('ADAPT', model))
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertEqual(float(result['discounts'][result['eligible']][0]), 1.)
        for field in ('score', 'features', 'discounts'):
            self.assertFalse(result[field].requires_grad)
        self.assertIsNone(tensors[0].grad)

    def test_eos_seed_eos_gaps_and_no_eligible_follower(self):
        logits, labels, weights = native_fixture()
        # Canonical EOS at the already-correct fourth position includes that
        # position and excludes all later proposals, regardless of raw weights.
        labels[0, 0, 4] = 4
        logits[0, 0, 4] = torch.tensor([-3., -3., -3., -3., 2.])
        labels[0, 1, 0] = 4
        weights[0, 2, 3] = 0
        proposals = logits.argmax(-1)
        selection = first_error_mask(proposals, labels, weights, (4,))
        provider = AdaptiveContinuationScore(FrozenDiscount('CONST', discount_model()))
        score, low, high = provider(logits, proposals, labels, weights, selection, (4,), collect=True)
        self.assertEqual(len(provider._discounts[0]), 1)
        self.assertTrue(bool(high[0, 0, 1]))
        self.assertFalse(bool(high[0, 1].any()))
        self.assertEqual(float(score[0, 1]), 0.)
        self.assertTrue(bool(low[0, 2, 1]))
        self.assertEqual(float(score[0, 3]), 0.)
        for values in ([1., 2.], [-1., 2., 3.], [-1., -2., 3.], [-1.]):
            result = adaptive_scores_from_margins(
                *compact_block(values), FrozenDiscount('CONST', discount_model()))
            self.assertEqual(int(result['eligible'].sum()), 0)
            self.assertTrue(torch.equal(result['score'], result['old_score']))

    def test_complete_response_factorization_both_gradients_and_movement(self):
        logits, labels, weights = native_fixture()
        proposals = logits.argmax(-1)
        selection = first_error_mask(proposals, labels, weights)
        errors = selection & (proposals != labels)
        fkl = torch.arange(labels.numel(), dtype=torch.float32).reshape_as(weights)/100
        fkl.requires_grad_()
        pair = torch.tensor([.2, .5, .7], requires_grad=True)
        provider = AdaptiveContinuationScore(FrozenDiscount('CONST', discount_model()))
        extension = ContinuationRepair(provider)
        with extension.collect_response():
            moments = []
            for first, last in ((0, 1), (1, 4)):
                local_errors = errors[:, first:last]
                local_pair = pair[:1] if first == 0 else pair[1:]
                moments.append(extension.chunk_terms(
                    logits[:, first:last], fkl[:, first:last], proposals[:, first:last],
                    labels[:, first:last], weights[:, first:last], selection[:, first:last],
                    (local_errors, local_pair)))
        beta, high, scores = (torch.cat(values) for values in zip(*extension._rows))
        old = torch.cat(provider._old_scores)
        metrics = native_pool(beta, high)
        metrics['kplus_S'] = (weights * selection).sum()
        native = beta * torch.where(high, metrics['kplus_coefficient2'], metrics['kplus_coefficient1'])
        original = (native * (fkl[errors] + pair)).sum() + .8
        native_terms = [torch.tensor(0.) for _ in range(11)]
        native_terms[8] = (beta[high] * fkl[errors][high]).sum()
        pair_terms = (torch.tensor(0.), (beta[high] * pair[high]).sum(), torch.zeros(1))
        combined = tuple(left + right for left, right in zip(*moments))
        result, summary = extension.reduce_response(original, combined, native_terms, pair_terms, metrics)
        coefficients = literal_coefficients(beta, high, scores)
        expected = .8 + (coefficients * (fkl[errors].detach().double() + pair.detach().double())).sum()
        torch.testing.assert_close(result.double(), expected, rtol=2e-6, atol=2e-7)
        fkl_gradient, pair_gradient = torch.autograd.grad(result, (fkl, pair))
        torch.testing.assert_close(fkl_gradient[errors].double(), coefficients, rtol=2e-6, atol=2e-7)
        torch.testing.assert_close(pair_gradient.double(), coefficients, rtol=2e-6, atol=2e-7)
        self.assertTrue(torch.equal(fkl_gradient[~errors], torch.zeros_like(fkl_gradient[~errors])))
        self.assertEqual(float(pair_gradient[~high][0]), float(native[~high][0]))
        self.assertAlmostEqual(float(pair_gradient[high].sum()), float(native[high].sum()), places=6)
        self.assertTrue(bool((pair_gradient[high] >= beta[high]).all()))
        self.assertTrue(bool((pair_gradient[high] <= 1.5*beta[high]).all()))
        old_moment = ((beta[:1]*high[:1]*old[:1]).sum()
                      + (beta[1:]*high[1:]*old[1:]).sum())
        old_coefficients, _, _ = high_pool_coefficients(beta, high, old, metrics, old_moment)
        self.assertAlmostEqual(float(summary['adaptive_tail_moved_weight']),
                               float((pair_gradient-old_coefficients).abs().sum()/2), places=7)
        self.assertAlmostEqual(float(summary['adaptive_tail_normalized_moved_weight']),
                               float(summary['adaptive_tail_moved_weight']/(metrics['kplus_S']+1e-6)), places=7)
        self.assertEqual(provider._old_scores, [])
        self.assertEqual(provider._discounts, [])

    def test_zero_scalar_correction_keeps_nonzero_fkl_and_pair_gradient_change(self):
        beta = torch.ones(6)
        high = torch.tensor([True, True, False, False, False, False])
        old = torch.tensor([0., 0., 0., 0., 0., 0.])
        scores = torch.tensor([0., 1., 0., 0., 0., 0.])
        provider = AdaptiveContinuationScore(FrozenDiscount('CONST', discount_model()))
        provider._old_scores = [old]
        provider._old_weighted_score = torch.tensor(0.)
        extension = ContinuationRepair(provider)
        extension._rows = [(beta, high, scores)]
        metrics = native_pool(beta, high)
        fkl, pair = torch.ones(6, requires_grad=True), torch.ones(6, requires_grad=True)
        native = beta*torch.where(high, metrics['kplus_coefficient2'], metrics['kplus_coefficient1'])
        original = (native*(fkl+pair)).sum()
        native_terms = [torch.tensor(0.) for _ in range(11)]
        native_terms[8] = fkl[high].sum()
        moments = ((beta*scores).sum(), (beta*scores*fkl).sum(), (beta*scores*pair).sum())
        actual, summary = extension.reduce_response(
            original, moments, native_terms, (torch.tensor(0.), pair[high].sum()), metrics)
        self.assertEqual(float(summary['continuation_total_correction']), 0.)
        expected = literal_coefficients(beta, high, scores).float()
        for gradient in torch.autograd.grad(actual, (fkl, pair)):
            torch.testing.assert_close(gradient, expected, rtol=0, atol=0)
            self.assertFalse(torch.equal(gradient, native))

    def test_empty_all_high_singleton_and_equal_score_pools_stay_native(self):
        source, labels, weights = native_fixture()
        for indices in ((3,), (0, 1), (0, 2), (0, 0, 2)):
            current = source[:, indices].clone()
            canonical, beta = labels[:, indices], weights[:, indices]
            results = []
            for enabled in (False, True):
                model = make_model(True)
                if enabled:
                    install_adaptive_continuation(model, 'ADAPT', discount_model())
                current = current.detach().clone().requires_grad_()
                loss, _ = reduced_native(model, current, torch.zeros_like(current), canonical, beta)
                results.append((loss.detach(), torch.autograd.grad(loss, current)[0]))
                if enabled:
                    summary = model.continuation_repair.last_summary
                    self.assertEqual(float(summary['continuation_active_response']), 0.)
                    self.assertEqual(float(summary['adaptive_tail_moved_weight']), 0.)
            for actual, expected in zip(results[1], results[0]):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_prefix_preservation_coefficients_unchanged_at_same_state(self):
        logits, teacher, labels, weights = mixed_logits()
        labels[0, 8:, 9] = (labels[0, 8:, 9] + 1) % 31
        receipts = []
        for mode in ('TAIL', 'ADAPT'):
            model = make_model(True)
            install_adaptive_continuation(model, mode, discount_model())
            model.continuation_repair.coefficient_probe = receipts.append
            reduced_native(model, logits.clone().requires_grad_(), teacher, labels, weights)
        for key in ('preservation_coefficients', 'preservation_mask', 'beta', 'high', 'native'):
            torch.testing.assert_close(receipts[0][key], receipts[1][key], rtol=0, atol=0)
        self.assertTrue(torch.equal(receipts[0]['candidate'][~receipts[0]['high']],
                                    receipts[1]['candidate'][~receipts[1]['high']]))
        for actual, expected in zip(receipts[0]['preservation_terms'], receipts[1]['preservation_terms']):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_frozen_parameters_recompute_current_severity(self):
        model = discount_model()
        model['coefficients'][7] = -1.
        predictor = FrozenDiscount('ADAPT', model)
        first = compact_block([-1., 2., -1., 2.])
        second = compact_block([-4., 2., -1., 2.])
        before = adaptive_scores_from_margins(*first, predictor)
        after = adaptive_scores_from_margins(*second, predictor)
        self.assertLess(float(after['discounts'][0, 0, 4]), float(before['discounts'][0, 0, 4]))
        self.assertTrue(torch.equal(before['old_score'], after['old_score']))
        self.assertLess(float(after['score']), float(before['score']))

    def test_native_tail_and_rho_zero_exact_loss_full_gradient_neutrality(self):
        logits, teacher, labels, weights = mixed_logits()
        # Give HIGH blocks further mismatches so rho=0 actually traverses the
        # new eligible rows rather than passing only because the set is empty.
        for block in range(8, 16):
            labels[0, block, 9] = (labels[0, block, 9] + 1) % 31
        results = []
        for mode in ('original', 'TAIL', 'CONST'):
            model = make_model(True)
            if mode == 'original':
                install_continuation_repair(model)
            else:
                install_adaptive_continuation(model, mode, discount_model(0.))
            current = logits.clone().requires_grad_()
            loss, _ = reduced_native(model, current, teacher, labels, weights)
            loss.backward()
            results.append((loss.detach(), current.grad))
            if mode == 'CONST':
                self.assertGreater(float(model.continuation_repair.last_summary['adaptive_discount_count']), 0.)
                self.assertEqual(float(model.continuation_repair.last_summary['adaptive_tail_moved_weight']), 0.)
        for loss_gradient in results[1:]:
            for actual, expected in zip(loss_gradient, results[0]):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_checkpoint_recomputation_does_not_duplicate_diagnostics_or_project_more(self):
        logits, teacher, labels, weights = mixed_logits()
        labels[0, 8:, 9] = (labels[0, 8:, 9] + 1) % 31
        projections, results = [], []
        for mode in ('TAIL', 'ADAPT'):
            model = make_model(True)
            install_adaptive_continuation(model, mode, discount_model())
            current = logits.clone().requires_grad_()
            with mock.patch.object(model.lm_head, 'forward', wraps=model.lm_head.forward) as head:
                loss, _ = reduced_native(model, current, teacher, labels, weights)
                summary = copy.deepcopy(model.continuation_repair.last_summary)
                loss.backward()
                projections.append(head.call_count)
            for key, value in summary.items():
                torch.testing.assert_close(value, model.continuation_repair.last_summary[key], rtol=0, atol=0)
            results.append(summary)
            if mode == 'ADAPT':
                self.assertEqual(model.continuation_repair.score_provider._old_scores, [])
                self.assertGreater(float(summary['adaptive_discount_count']), 0.)
        self.assertEqual(projections[0], projections[1])
        for name in ('continuation_high_count', 'continuation_low_count', 'continuation_high_mass_before'):
            torch.testing.assert_close(results[0][name], results[1][name], rtol=0, atol=0)

    def test_failed_response_clears_provider_rows(self):
        extension = ContinuationRepair(AdaptiveContinuationScore(FrozenDiscount('CONST', discount_model())))
        with self.assertRaisesRegex(RuntimeError, 'fixture'):
            with extension.collect_response():
                extension.score_provider._old_scores.append(torch.ones(1))
                raise RuntimeError('fixture')
        self.assertEqual(extension.score_provider._old_scores, [])
        self.assertFalse(extension._collecting)


if __name__ == '__main__':
    unittest.main()
