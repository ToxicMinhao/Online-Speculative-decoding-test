"""Small CPU controls for the independent statistical audit's estimands."""

import unittest

import numpy as np

import audit_statistics as audit


class StatisticalAuditControls(unittest.TestCase):
    def setUp(self):
        self.original = audit.REQUESTS, audit.DRAWS
        audit.REQUESTS, audit.DRAWS = 2, 20
        values = {arm: {name: np.array([1., 100.]) if name in audit.TIMES else np.array([10., 20.])
                        for name in (*audit.TIMES, *audit.COUNTS)} for arm in audit.ARMS}
        for arm in audit.ARMS:
            values[arm].update(output_tokens=np.array([101., 201.]), committed_progress=np.array([100., 200.]),
                               native_accepted_draft_tokens=np.array([90., 180.]), accepted_draft_tokens=np.array([90., 180.]))
        values['COMMON_SCORE']['request_latency_s'] = np.array([2., 100.])
        values['COMMON_SCORE']['verification_calls'] = np.array([8., 18.])
        repeats = {arm: {field: [values[arm][field].tolist()] * 3 for field in audit.TIMES} for arm in audit.ARMS}
        terminations = {arm: {'eos': 2, 'length': 0} for arm in audit.ARMS}
        self.result = audit.recompute(values, repeats, terminations, [0, 1], audit.Checks())

    def tearDown(self):
        audit.REQUESTS, audit.DRAWS = self.original

    def test_primary_is_ratio_of_sums_not_mean_percentage(self):
        value = self.result['contrasts']['COMMON_SCORE_vs_CURRENT']['request_latency_s_degradation_pct']['value']
        self.assertAlmostEqual(value, 100 / 101)
        self.assertNotEqual(value, 50.)

    def test_call_reduction_positive_when_candidate_saves_calls(self):
        contrast = self.result['contrasts']['COMMON_SCORE_vs_CURRENT']
        self.assertAlmostEqual(contrast['verification_call_reduction_pct']['value'], 100 * 4 / 30)
        self.assertEqual((contrast['wins'], contrast['regressions'], contrast['ties']), (2, 0, 0))

    def test_request_mean_acceptance_is_not_pooled_ratio(self):
        mean = self.result['totals']['CURRENT']['adaflash_request_mean']
        self.assertEqual(mean, np.mean([101 / 10, 201 / 20]))
        self.assertNotEqual(mean, 302 / 30)

    def test_shared_pairing_gives_exact_zero_for_identical_outputs(self):
        interval = self.result['contrasts']['COMMON_SCORE_vs_CURRENT']['output_tokens_change_pct']
        self.assertEqual(interval, {'value': 0., 'ci95': [0., 0.]})

    def test_schedule_has_balanced_adjacent_pair_and_all_arms(self):
        schedule = audit.expected_schedule()
        self.assertEqual(len(schedule), 60)
        starts = []
        for start in range(0, 60, 5):
            group = schedule[start:start + 5]
            positions = {arm: index for index, (_, _, arm) in enumerate(group)}
            self.assertEqual(set(positions), set(audit.ARMS))
            self.assertEqual(abs(positions['CURRENT'] - positions['COMMON_SCORE']), 1)
            starts.append(positions['CURRENT'] < positions['COMMON_SCORE'])
        self.assertEqual(sum(starts), 6)

    def test_numeric_audit_detects_actual_discrepancy(self):
        checks = audit.Checks()
        checks.number('control/equal', 1., 1.)
        checks.number('control/changed', 1., 1.000001)
        self.assertEqual(len(checks.failures), 1)
        self.assertEqual(checks.failures[0]['check'], 'control/changed')


if __name__ == '__main__':
    unittest.main()
