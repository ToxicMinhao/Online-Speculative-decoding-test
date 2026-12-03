"""Small CPU fixtures for the independent audit; no production imports."""
import copy
import unittest

from audit_serving import Checks, expected_schedule, raw_metrics


class AuditTests(unittest.TestCase):
    def fixture(self):
        request = dict(prompt_ids=[1, 2], stop_token_ids=[12], request_index=0)
        reference = dict(response_ids=[7, 11, 12], finish_reason='eos')
        block = dict(output_start=0, anchor_token=7, positions=[2, 3, 4],
            draft_tokens=[11, 99], target_argmax=[11, 12, 13], verify_size=3,
            committed_progress=2, committed_tokens=[11, 12], accepted_draft_tokens=1,
            native_accepted_draft_tokens=1, raw_accepted_draft_tokens_before_stop=1, stop_clipped=False)
        capture = dict(prompt_ids=[1, 2], response_ids=[7, 11, 12], blocks=[block],
            collect_features=False, feature_bytes=0, native_capture_validated=True, cache_maintenance_s=.1)
        metadata = dict(block_size=16, context_limit=4096, runtime='pinned_SGLang_FA3',
            cache_policy='idle_full_flush_before_every_request_and_publication',
            feedback_capture_in_timed_request=False, capture=capture, trace=[block],
            verification_calls=1, accepted_draft_tokens=1, committed_progress=2,
            request_latency_s=2., native_generate_s=1.8)
        raw = dict(prompt_ids=[1, 2], response_ids=[7, 11, 12], finish_reason='eos',
            stop_token_ids=[12], max_new_tokens=2048, checkpoint_id='frozen',
            record_id='record', request_index=0, purpose='evaluation',session_id='opencode_final58', metadata=metadata)
        return raw, request, reference

    def test_valid_trace_and_invalid_canonical_or_counter(self):
        raw, request, reference = self.fixture()
        checks = Checks()
        result = raw_metrics(raw, request, reference, 'frozen', 'record', checks)
        self.assertFalse(checks.failed)
        self.assertEqual(result['native_accepted_draft_tokens'], 1)
        for change in ('canonical', 'counter'):
            candidate = copy.deepcopy(raw)
            altered_ref = copy.deepcopy(reference)
            if change == 'canonical':
                altered_ref['response_ids'][1] = 55
            else:
                candidate['metadata']['verification_calls'] = 2
            checks = Checks()
            raw_metrics(candidate, request, altered_ref, 'frozen', 'record', checks)
            self.assertTrue(checks.failed)

    def test_stop_clipped_native_and_matched_acceptance_stay_distinct(self):
        raw, request, reference = self.fixture()
        block = raw['metadata']['trace'][0]
        block.update(draft_tokens=[11, 12], raw_accepted_draft_tokens_before_stop=2,
                     accepted_draft_tokens=2, stop_clipped=True)
        raw['metadata']['accepted_draft_tokens'] = 2
        checks = Checks()
        result = raw_metrics(raw, request, reference, 'frozen', 'record', checks)
        self.assertFalse(checks.failed)
        self.assertEqual((result['accepted_draft_tokens'], result['native_accepted_draft_tokens']), (2, 1))

    def test_schedule_has_each_request_three_times_per_arm_and_adjacent_pair(self):
        panel = [dict(request_id=f'r{i}') for i in range(1024)]
        schedule = expected_schedule(panel)
        self.assertEqual(len(schedule), 60)
        for repeat in range(3):
            for group in range(4):
                order = [row['method'] for row in schedule if row['repeat']==repeat and row['group']==group]
                self.assertEqual(abs(order.index('CURRENT')-order.index('COMMON_SCORE')), 1)
                self.assertEqual(order.index('CURRENT') < order.index('COMMON_SCORE'), (repeat+group)%2==0)
        from collections import Counter
        coverage = Counter((row['method'], identifier) for row in schedule for identifier in row['request_ids'])
        self.assertEqual(len(coverage), 5120)
        self.assertEqual(set(coverage.values()), {3})


if __name__ == '__main__':
    unittest.main()
