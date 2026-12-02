"""Independent arithmetic checks of the declared multi-endpoint request analysis."""
from copy import deepcopy
import hashlib
import unittest

import numpy as np

from .analysis import summarize_serving, decision


def rows_for(methods=('CURRENT', 'COMMON_SCORE', 'F')):
    rows = []
    counts = dict(CURRENT=[10, 20], COMMON_SCORE=[8, 21], F=[15, 25], OSD=[12, 22], AREPO=[11, 21])
    factors = dict(CURRENT=[1., 1.], COMMON_SCORE=[.9, 1.05], F=[1.2, 1.1], OSD=[1.1, 1.1], AREPO=[1.05, 1.05])
    for request in range(2):
        for repeat in range(3):
            for arm in methods:
                calls = counts[arm][request]
                duration = (request + 1) * (repeat + 1) * factors[arm][request]
                output = [101, 301][request]
                rows.append(dict(request_id=f'r{request}', source_id=f'r{request}', method=arm, phase='scored',
                    repeat=repeat, valid_measurement=True, errors=[], checkpoint_id=arm, physical_gpu_uuid='same-card',
                    output_tokens=output, committed_progress=output-1, verification_calls=calls,
                    native_accepted_draft_tokens=output-1-calls, accepted_draft_tokens=output-1-calls,
                    finish_reason='eos', request_latency_s=duration, native_generate_s=duration*.8,
                    cache_maintenance_s=duration*.1))
    return rows


class AnalysisTests(unittest.TestCase):
    def test_three_acceptance_definitions_use_their_own_denominators(self):
        result = summarize_serving(rows_for(), ('CURRENT', 'COMMON_SCORE', 'F'), expected_requests=2)
        total = result['totals']['CURRENT']
        self.assertAlmostEqual(total['native_accepted_per_call'], 370/30)
        self.assertAlmostEqual(total['committed_per_call'], 400/30)
        self.assertAlmostEqual(total['adaflash_request_mean'], (101/10 + 301/20)/2)
        self.assertNotEqual(total['adaflash_request_mean'], total['committed_per_call'])
        self.assertNotEqual(total['adaflash_request_mean'], total['native_accepted_per_call']+1)
        self.assertEqual(total['verification_calls'], 30)
        self.assertEqual(total['repeat_totals']['request_latency_s'], [3., 6., 9.])

    def test_independent_shared_bootstrap_and_baseline_contrasts(self):
        methods = ('CURRENT', 'COMMON_SCORE', 'F', 'OSD', 'AREPO')
        result = summarize_serving(rows_for(methods), methods, expected_requests=2)
        self.assertEqual(len(result['contrasts']), 7)
        draws = np.random.Generator(np.random.PCG64(20261202)).integers(0, 2, (10000, 2))
        self.assertEqual(result['bootstrap']['draw_sha256'], hashlib.sha256(draws.astype('<i8').tobytes()).hexdigest())
        current, candidate = np.array([2., 4.]), np.array([1.8, 4.2])
        values = 100*(candidate[draws].sum(1)/current[draws].sum(1)-1)
        expected = np.percentile(values, [2.5, 97.5], method='linear')
        contrast = result['contrasts']['COMMON_SCORE_vs_CURRENT']
        np.testing.assert_array_equal(contrast['request_latency_s_degradation_pct']['ci95'], expected)
        self.assertEqual((contrast['wins'], contrast['regressions'], contrast['ties']), (1, 1, 0))
        self.assertAlmostEqual(contrast['verification_call_reduction_pct']['value'], 100*(1-29/30))

    def test_point_rule_does_not_add_acceptance_or_interval_gate(self):
        for value, expected in [(0.1, 'Retain COMMON_SCORE'), (0.100000001, 'Retain CURRENT'), (-.2, 'Retain COMMON_SCORE')]:
            summary = {'contrasts': {'COMMON_SCORE_vs_CURRENT': {'request_latency_s_degradation_pct':
                dict(value=value, ci95=[-.5, .6])}}}
            self.assertEqual(decision(summary)['recommendation'], expected)
            self.assertFalse(decision(summary)['degradation_bound_supported'])

    def test_invalid_repeat_or_missing_arm_cannot_enter_effects(self):
        rows = rows_for()
        for mutation in ('invalid', 'count', 'endpoint', 'missing'):
            changed = deepcopy(rows)
            if mutation == 'invalid': changed[0]['valid_measurement'] = False
            if mutation == 'count': changed[0]['verification_calls'] += 1
            if mutation == 'endpoint': changed[0]['checkpoint_id'] = 'other'
            if mutation == 'missing': changed = [r for r in changed if r['method'] != 'F']
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                summarize_serving(changed, ('CURRENT', 'COMMON_SCORE', 'F'), expected_requests=2)

    def test_one_token_zero_call_requests_are_disclosed_not_dropped(self):
        rows = rows_for()
        for row in rows:
            if row['request_id'] == 'r0':
                row.update(output_tokens=1, committed_progress=0, verification_calls=0,
                           native_accepted_draft_tokens=0, accepted_draft_tokens=0)
        result = summarize_serving(rows, ('CURRENT', 'COMMON_SCORE', 'F'), expected_requests=2)
        self.assertIsNone(result['totals']['CURRENT']['adaflash_request_mean'])
        self.assertEqual(result['totals']['CURRENT']['zero_call_requests'], 1)
        self.assertIsNone(result['contrasts']['COMMON_SCORE_vs_CURRENT']['adaflash_request_mean_difference']['value'])
