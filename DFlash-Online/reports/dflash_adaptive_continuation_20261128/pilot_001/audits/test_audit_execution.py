"""Small independent trace-corruption and fixed-budget audit fixtures."""
from collections import Counter
from copy import deepcopy
import unittest

from audit_execution import Checks, schedule, trace_counts


def record(*, eos=True):
    prompt = [5, 6]
    draft = [11, 99 if eos else 12, *range(20, 33)]
    target = [*draft, 88]
    if eos:
        target[2] = 101
    response = [10, *draft[:2]]
    block = dict(output_start=0, anchor_token=10, draft_tokens=draft, target_argmax=target,
        verify_size=16, accepted_draft_tokens=2, native_accepted_draft_tokens=1,
        raw_accepted_draft_tokens_before_stop=2 if eos else 15,
        committed_progress=2, committed_tokens=response[1:], positions=list(range(2, 18)),
        stop_clipped=True, finished=True)
    capture = dict(status="passed", prompt_ids=prompt, response_ids=response,
        target_argmax_ids=response, blocks=[block], covered_token_ids=prompt + response[:-1],
        covered_rows=4)
    return dict(prompt_ids=prompt, response_ids=response, stop_token_ids=[99],
        max_new_tokens=2048 if eos else 3, finish_reason="eos" if eos else "length",
        metadata=dict(trace=[block], verification_calls=1, accepted_draft_tokens=2,
                      committed_progress=2, capture=capture))


class TraceAuditTests(unittest.TestCase):
    def test_eos_match_is_accepted_but_native_count_excludes_last_commit(self):
        checks = Checks()
        counts = trace_counts(record(), checks, "eos")
        self.assertEqual(checks.failures, [])
        self.assertEqual(counts["accepted_draft_tokens"], 2)
        self.assertEqual(counts["native_accepted_draft_tokens"], 1)
        self.assertEqual(counts["committed_progress"], 2)

    def test_cap_clipping_preserves_fully_matching_unobserved_tail(self):
        checks = Checks()
        trace_counts(record(eos=False), checks, "cap")
        self.assertEqual(checks.failures, [])

    def test_claimed_counts_cannot_hide_wrong_trace(self):
        value = record()
        value["metadata"]["trace"][0]["native_accepted_draft_tokens"] = 2
        checks = Checks()
        trace_counts(value, checks, "corrupt")
        self.assertTrue(any("native acceptance" in error for error in checks.failures))

    def test_canonical_tokens_cannot_hide_different_verifier(self):
        value = deepcopy(record())
        value["metadata"]["trace"][0]["target_argmax"][0] = 1234
        checks = Checks()
        trace_counts(value, checks, "corrupt")
        self.assertTrue(any("independently clipped verifier commit" in error for error in checks.failures))

    def test_order_contains_exactly_prescribed_generations(self):
        panel = [dict(request_id=f"p{i}", request_index=i) for i in range(128)]
        warmups = [dict(request_id=f"w{i}", request_index=1000 + i) for i in range(2)]
        rows = schedule(panel, warmups)
        self.assertEqual(Counter(row["phase"] for row in rows), {"scored": 1152, "warmup": 36})
        orders = [[rows[(repeat * 6 + group * 3 + position) * 66]["method"]
                   for position in range(3)] for repeat in range(3) for group in range(2)]
        self.assertEqual(orders, [["TAIL", "CONST", "ADAPT"], ["ADAPT", "CONST", "TAIL"],
                                  ["CONST", "ADAPT", "TAIL"], ["TAIL", "ADAPT", "CONST"],
                                  ["ADAPT", "TAIL", "CONST"], ["CONST", "TAIL", "ADAPT"]])
        coverage = Counter((r["request_id"], r["method"]) for r in rows if r["phase"] == "scored")
        self.assertEqual(len(coverage), 384)
        self.assertEqual(set(coverage.values()), {3})


if __name__ == "__main__":
    unittest.main()
