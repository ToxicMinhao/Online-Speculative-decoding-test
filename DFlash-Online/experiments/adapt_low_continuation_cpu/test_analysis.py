"""Small arithmetic witnesses for role weighting, paired intervals and movement."""

import math
import unittest

from experiments.adapt_low_continuation_cpu.analysis import predictive_metrics, summarize_allocations


def follower(record, anchor, position, target, joint, *, role='LOW', transition='D5', source=None):
    return dict(record_id=f'{transition}/{record}', source_record_id=source or record,
                transition=transition, anchor=anchor, position=position, role=role,
                target=target, joint_probability=joint, current_probability=.5,
                constant_probability=.5)


class PredictionTests(unittest.TestCase):
    def test_response_block_follower_hierarchy(self):
        # A has two blocks. Ten positive followers in one block must have the
        # same within-response mass as the single negative follower in the other.
        rows = [follower('A', 1, j, 1, .8) for j in range(2, 12)]
        rows += [follower('A', 2, 3, 0, .8), follower('B', 1, 3, 0, .8)]
        metrics, reliability = predictive_metrics(rows)
        result = next(r for r in metrics if r['transition'] == 'D5' and r['role'] == 'LOW'
                      and r['metric'] == 'brier')
        self.assertAlmostEqual(result['target_prevalence'], .25)
        self.assertAlmostEqual(result['joint_loss'], .25*.04 + .75*.64)
        self.assertAlmostEqual(result['improvement'], .25-result['joint_loss'])
        occupied = next(r for r in reliability if r['transition'] == 'D5'
                        and r['model'] == 'JOINT' and r['followers'])
        self.assertAlmostEqual(occupied['observed_prevalence'], .25)
        self.assertAlmostEqual(occupied['role_weight_mass'], 1)

    def test_repeated_request_cluster_keeps_occurrences_together(self):
        rows = [follower('A', 1, 2, 1, .8, source='same'),
                follower('B', 1, 2, 0, .8, source='same')]
        metrics, _ = predictive_metrics(rows)
        result = next(r for r in metrics if r['transition'] == 'D5' and r['role'] == 'LOW'
                      and r['metric'] == 'brier')
        self.assertEqual(result['independent_requests'], 1)
        self.assertEqual(result['repeated_response_occurrences'], 1)
        self.assertAlmostEqual(result['ci95_low'], result['improvement'])
        self.assertAlmostEqual(result['ci95_high'], result['improvement'])

    def test_repeated_source_across_events_is_one_cluster(self):
        rows = [follower('A', 1, 2, 1, .8, source='same'),
                follower('B', 1, 2, 0, .8, source='same', transition='D6')]
        metrics, _ = predictive_metrics(rows)
        pooled = next(r for r in metrics if r['transition'] == 'POOLED' and r['role'] == 'LOW'
                      and r['metric'] == 'brier')
        self.assertEqual(pooled['independent_requests'], 1)
        self.assertAlmostEqual(pooled['ci95_low'], pooled['improvement'])
        self.assertAlmostEqual(pooled['ci95_high'], pooled['improvement'])

    def test_pairing_event_strata_and_determinism(self):
        rows = [follower('A', 1, 2, 1, .8), follower('B', 1, 2, 1, .8),
                follower('C', 1, 2, 1, .2, transition='D6')]
        first, _ = predictive_metrics(rows)
        second, _ = predictive_metrics(rows)
        self.assertEqual(first, second)
        pooled = next(r for r in first if r['transition'] == 'POOLED' and r['role'] == 'LOW'
                      and r['metric'] == 'log_loss')
        expected = math.log(2) - (-2*math.log(.8)-math.log(.2))/3
        self.assertAlmostEqual(pooled['improvement'], expected)
        # D5 contains identical losses and D6 is a singleton, so preserving the
        # event counts gives a degenerate interval despite opposite directions.
        self.assertAlmostEqual(pooled['ci95_low'], expected)
        self.assertAlmostEqual(pooled['ci95_high'], expected)

    def test_high_and_low_normalize_separately(self):
        rows = [follower('A', 1, 2, 1, .8, role='HIGH')]
        rows += [follower('A', 2, j, 0, .8) for j in range(2, 14)]
        metrics, _ = predictive_metrics(rows)
        high = next(r for r in metrics if r['transition'] == 'D5' and r['role'] == 'HIGH'
                    and r['metric'] == 'brier')
        self.assertAlmostEqual(high['joint_loss'], .04)
        self.assertEqual(high['reference'], 'CURRENT')


def allocation_fixture(record='A'):
    block_rows, response_rows = [], []
    for view, coefficients in (('CURRENT', (1.25, .75)), ('JOINT_GATED', (1.25, .75)),
                               ('JOINT_SOFT', (1.2, .8)), ('CONST_LOW_SOFT', (1.22, .78))):
        response_rows.append(dict(transition='D5', record_id=record, view=view,
            B=2., B_H=1., D_R=4., f_R=.5, s_R=.01, pool_type='MIXED', repair_count=2))
        for anchor, (role, coefficient) in enumerate(zip(('HIGH', 'LOW'), coefficients)):
            block_rows.append(dict(transition='D5', record_id=record, view=view, anchor=anchor,
                role=role, beta=1., coefficient=coefficient, multiplier=coefficient,
                effective_coefficient=coefficient/4, score=.02, pattern='XXC',
                pattern_stratum='adjacent_mismatch_later_correct'))
    return block_rows, response_rows


class AllocationTests(unittest.TestCase):
    def test_paired_mass_and_effective_coefficients(self):
        blocks, responses = allocation_fixture()
        tables = summarize_allocations(blocks, responses)
        row = next(r for r in tables['ALLOCATION_RESPONSES']
                   if r['contrast'] == 'JOINT_SOFT_vs_CURRENT')
        self.assertAlmostEqual(row['moved_mass'], .05)
        self.assertAlmostEqual(row['moved_share'], .025)
        self.assertAlmostEqual(row['LOW_net_mass'], .05)
        self.assertAlmostEqual(row['HIGH_net_mass'], -.05)
        self.assertEqual(row['effective_exactly_unchanged'], 0)
        self.assertEqual(row['LOW_increased'], 1)
        self.assertEqual(row['HIGH_decreased'], 1)
        self.assertAlmostEqual(row['LOW_within_group_redistribution'], 0)
        no_change = next(r for r in tables['ALLOCATION_RESPONSES']
                         if r['contrast'] == 'JOINT_GATED_vs_CURRENT')
        self.assertEqual(no_change['effective_exactly_unchanged_fraction'], 1)
        self.assertFalse(no_change['active_pool'])

    def test_within_role_redistribution_does_not_cross_response_pools(self):
        blocks, responses = allocation_fixture('A')
        other, more = allocation_fixture('B')
        # Reverse the second response's movement: cross-response gains/losses
        # must not be called redistribution inside either response's LOW pool.
        for row in other:
            if row['view'] == 'JOINT_SOFT':
                value = 1.3 if row['role'] == 'HIGH' else .7
                row.update(coefficient=value, multiplier=value, effective_coefficient=value/4)
        tables = summarize_allocations(blocks+other, responses+more)
        pooled = next(r for r in tables['ALLOCATION_SUMMARY']
                      if r['transition'] == 'POOLED' and r['contrast'] == 'JOINT_SOFT_vs_CURRENT')
        self.assertAlmostEqual(pooled['moved_mass'], .1)
        self.assertAlmostEqual(pooled['LOW_net_mass'], 0)
        self.assertAlmostEqual(pooled['LOW_within_group_redistribution'], 0)

    def test_empty_response_remains_in_accounting(self):
        views = ('CURRENT', 'JOINT_GATED', 'JOINT_SOFT', 'CONST_LOW_SOFT')
        responses = [dict(transition='D5', record_id='empty', view=view, B=0., B_H=0.,
            D_R=5., f_R=0., s_R=0., pool_type='EMPTY', repair_count=0) for view in views]
        tables = summarize_allocations([], responses)
        self.assertEqual(len(tables['ALLOCATION_RESPONSES']), 4)
        self.assertTrue(all(row['repair_positions'] == 0 and row['moved_mass'] == 0
                            for row in tables['ALLOCATION_RESPONSES']))


if __name__ == '__main__':
    unittest.main()
