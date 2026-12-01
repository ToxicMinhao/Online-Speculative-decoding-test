"""CPU tests for retained-input replay and the five coefficient views."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiments.adapt_low_continuation_cpu.test_allocation import model, receipt
from online_feedback.common_continuation import common_pool_coefficients
from . import replay


def scored(patterns):
    blocks, responses = replay.score_response(receipt(patterns), model(.4), model(.6))
    return ([dict(row, record_id='fixture') for row in blocks],
            [dict(row, record_id='fixture') for row in responses])


class ReplayTests(unittest.TestCase):
    def test_common_formula_monotone_conserved_bounds_and_role_free(self):
        beta = torch.tensor([1., .5, .8, .3])
        scores = torch.tensor([0., .8, .2, 1.])
        actual = common_pool_coefficients(beta, scores)
        literal = .5 * beta + .5 * beta.sum() * beta * (1 + scores) / (beta * (1 + scores)).sum()
        torch.testing.assert_close(actual, literal, rtol=replay.RTOL, atol=replay.ATOL)
        torch.testing.assert_close(actual.sum(), beta.sum(), rtol=replay.RTOL, atol=replay.ATOL)
        self.assertTrue(bool((actual >= .75 * beta - replay.ATOL).all()))
        self.assertTrue(bool((actual <= 1.5 * beta + replay.ATOL).all()))
        self.assertTrue(bool(((actual / beta)[scores.argsort()].diff() >= -replay.ATOL).all()))
        # No role is consumed by the formula; roles exist only in reporting.
        with self.assertRaises(TypeError):
            common_pool_coefficients(beta, scores, high=torch.tensor([True, False, True, False]))

    def test_five_views_keep_shared_scores_and_current_parity(self):
        blocks, responses = scored(['XCXC', 'XXC', 'CXCXC', 'XX', 'CCC', 'XCCXC', 'XXXXC', 'CCXC', 'CCCCCC'])
        self.assertEqual({r['view'] for r in responses}, set(replay.VIEWS))
        self.assertEqual(len(blocks), 7 * 5)
        by_view = {view: [r for r in blocks if r['view'] == view] for view in replay.VIEWS}
        for view in ('JOINT_GATED', 'JOINT_SOFT', 'BETA'):
            self.assertEqual([r['score'] for r in by_view[view]], [r['score'] for r in by_view['COMMON_SCORE']])
        self.assertTrue(all(r['D_R'] > r['B'] for r in responses))

    def test_zero_equal_mixed_scores_cancel_native_bonus(self):
        source = receipt(['XC', 'XX'])
        # A correct argmax at a margin tie remains HIGH but carries zero support.
        source['blocks'][0]['positions'][1]['margin'] = 0.
        blocks, responses = replay.score_response(source, model(), model())
        common = [r for r in blocks if r['view'] == 'COMMON_SCORE']
        current = [r for r in blocks if r['view'] == 'CURRENT']
        self.assertTrue(all(r['score'] == 0. for r in common))
        self.assertTrue(all(abs(r['coefficient'] - r['beta']) <= replay.ATOL for r in common))
        self.assertTrue(any(abs(r['coefficient'] - r['beta']) > replay.ATOL for r in current))
        self.assertTrue(next(r for r in responses if r['view'] == 'COMMON_SCORE')['equal_scores'])

    def test_empty_singleton_and_all_role_pools(self):
        for patterns in ([], ['CCC'], ['XC'], ['XXC'], ['XC', 'XCC'], ['XX', 'XXC']):
            with self.subTest(patterns=patterns):
                blocks, responses = scored(patterns)
                self.assertEqual(len(responses), 5)
                common = [r for r in blocks if r['view'] == 'COMMON_SCORE']
                if len(common) <= 1:
                    self.assertTrue(all(abs(r['coefficient'] - r['beta']) <= replay.ATOL for r in common))
                self.assertTrue(all(abs(r['mass_error']) <= 2e-6 for r in responses))

    def test_movement_uses_total_repair_budget_and_signed_roles(self):
        blocks, responses = scored(['XCXC', 'XXC', 'CCXXC', 'CCC'])
        summary = replay.summarize(blocks, responses)
        self.assertEqual(len(summary['MOVEMENT']), 10)
        row = next(r for r in summary['MOVEMENT'] if r['candidate'] == 'COMMON_SCORE' and r['reference'] == 'BETA')
        common = [r for r in blocks if r['view'] == 'COMMON_SCORE']
        beta = sum(r['beta'] for r in common)
        expected = .5 * sum(abs(r['coefficient'] - r['beta']) for r in common)
        self.assertAlmostEqual(row['B'], beta, places=6)
        self.assertAlmostEqual(row['moved_mass'], expected)
        self.assertAlmostEqual(row['moved_share'], expected / row['B'])
        self.assertAlmostEqual(row['HIGH_signed_mass'] + row['LOW_signed_mass'], 0., places=6)

    def test_score_quantiles_beta_weighted_spread_and_crossovers(self):
        blocks, responses = scored(['XC', 'XXCCCCCCCCCCCC', 'XX'])
        summary = replay.summarize(blocks, responses)
        rows = [r for r in blocks if r['view'] == 'COMMON_SCORE' and r['role'] == 'LOW']
        beta, scores = np.array([r['beta'] for r in rows]), np.array([r['score'] for r in rows])
        score = next(r for r in summary['SCORES'] if r['view'] == 'COMMON_SCORE' and r['role'] == 'LOW')
        self.assertAlmostEqual(score['beta_weighted_mean'], beta @ scores / beta.sum())
        self.assertAlmostEqual(score['score_p50'], np.median(scores))
        self.assertEqual(score['zero_scores'], 1)
        self.assertEqual(sum(r['high_low_pairs'] for r in summary['CROSSOVERS']), 10)
        self.assertTrue(all(r['high_low_pairs'] == r['low_above_high'] + r['high_above_low'] + r['tied_within_tolerance']
                            for r in summary['CROSSOVERS']))

    def fake_inputs(self):
        p5, j5 = model(.4), model(.6)
        binding = dict(ordinal=0, source_index=512, record_id='fixture', anchors=[0])
        data = {
            'sealed/J5.json': j5,
            'arms/CURRENT/events/event_005/STATE.json': dict(event=5, predictor_version='P5', predictor_model=p5),
            'arms/JOINT_SOFT/events/event_005/STATE.json': dict(event=5, predictor_version='J5', predictor_model=j5),
        }
        before = receipt(['XXC'])
        before.update(input_shape=[1, 20], target_features_shape=[1, 20, 30], geometry={'block_size': 16})
        for arm in ('CURRENT', 'JOINT_SOFT'):
            prefix = f'arms/{arm}/events/event_005/diagnostics/'
            bindings = [dict(binding, ordinal=i, source_index=512+i, record_id=f'fixture{i}') for i in range(64)]
            data[prefix+'BINDINGS.json'] = dict(status='sealed', event=5,
                input_indices=list(range(512, 576)), features=bindings)
            data[prefix+'before.json'] = dict(status='completed', phase='before', event=5,
                receipts=[f'{i:03d}.json' for i in range(64)])
            for i in range(64):
                data[prefix+f'before/{i:03d}.json'] = dict(deepcopy(before), record_id=f'fixture{i}')
        return data

    def test_loader_reads_only_pre_event_observations_and_saved_predictors(self):
        data, opened = self.fake_inputs(), []
        def read(path):
            name = str(path.relative_to('/reference'))
            opened.append(name)
            return deepcopy(data[name])
        with patch.object(replay, '_read', side_effect=read), patch.object(replay, 'validate_receipt'), \
                patch.object(replay, 'choose_inputs', return_value={'5': list(range(512, 576))}):
            rows, p5, j5 = replay.load_inputs('/reference')
        self.assertEqual(len(rows), 64)
        self.assertEqual(p5, model(.4))
        self.assertEqual(j5, model(.6))
        self.assertTrue(all('after' not in path and 'TRANSITION' not in path and 'event_006' not in path for path in opened))

    def test_loader_rejects_changed_shared_observation(self):
        data = self.fake_inputs()
        data['arms/JOINT_SOFT/events/event_005/diagnostics/before/003.json']['blocks'][0]['proposals'][2] = 99
        with patch.object(replay, '_read', side_effect=lambda p: deepcopy(data[str(p.relative_to('/reference'))])), \
                patch.object(replay, 'validate_receipt'), \
                patch.object(replay, 'choose_inputs', return_value={'5': list(range(512, 576))}):
            with self.assertRaisesRegex(ValueError, 'observations differ'):
                replay.load_inputs('/reference')

    def test_run_writes_tables_without_model_work_or_future_outcomes(self):
        inputs = [(dict(ordinal=0, source_index=512, record_id='fixture'), receipt(['XC', 'XXC']))]
        with tempfile.TemporaryDirectory() as directory, patch.object(replay, 'load_inputs', return_value=(inputs, model(), model(.6))):
            result = replay.run_replay('/reference', Path(directory)/'replay')
            self.assertEqual(result['status'], 'completed')
            self.assertEqual(result['tables']['REPAIR_ALLOCATIONS'], 10)
            self.assertEqual(result['draft_forwards'] + result['optimizer_steps'] + result['predictor_fit_calls'], 0)
            self.assertEqual(json.loads((Path(directory)/'replay/REPLAY.json').read_text()), result)
            self.assertTrue((Path(directory)/'replay/MOVEMENT.csv').is_file())


if __name__ == '__main__':
    unittest.main()
