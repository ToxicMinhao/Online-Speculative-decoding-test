"""Focused checks for expanded cohort identities, boundaries and labels."""

import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments.continuation_credit_cpu.prediction import _features
from experiments.continuation_credit_cpu.records import block_roles, paired_block
from experiments.adapt_low_continuation_cpu.records import expanded_block, load_transitions


def block(pattern, margins=None):
    m = len(pattern)
    labels = list(range(100, 116))
    valid = [False] + [True] * m + [False] * (15 - m)
    proposals = labels.copy()
    for j, flag in enumerate(pattern, 1):
        if flag == "X":
            proposals[j] += 1000
    result = dict(labels=labels, proposals=proposals, valid=valid, m=m)
    roles = block_roles(result)
    L, e, K = (roles[key] for key in ("L", "e", "K"))
    result["roles"] = dict(L=L, e=e, K=K, m=m, H=K - L if e > 0 else 0,
        prefix=[0 < j <= L for j in range(16)], repair=[j == e for j in range(16)],
        labels=labels, valid=valid)
    result["positions"] = []
    for j, flag in enumerate(pattern, 1):
        margin = (1.25 if flag == "C" else -2.5) if margins is None else margins[j - 1]
        result["positions"].append(dict(position=j, canonical=labels[j], prediction=proposals[j],
            rival=labels[j] + 1000, correct=flag == "C", margin=margin,
            support_fp32=float(np.float32(max(0.0, math.tanh(margin / 2)))), margin_tie=margin == 0))
    return result


def reconstruct(parent, child):
    return expanded_block(parent, child, response_ordinal=0, record_id="r", anchor=20)


class ExpandedCohortTests(unittest.TestCase):
    def test_low_follower_beyond_adjacent_errors(self):
        row, followers = reconstruct(block("XXCXC"), block("CCCXC"))
        self.assertEqual((row["role"], row["e"], row["K"], row["r"]), ("LOW", 1, 1, 0))
        self.assertEqual([f["position"] for f in followers], [3, 5])
        self.assertEqual([f["error_count"] for f in followers], [2, 3])
        self.assertEqual([f["target"] for f in followers], [1, 0])
        self.assertEqual(row["pattern_stratum"], "ADJACENT_MISMATCH_LATER_CORRECT")

    def test_high_cohort_unchanged_and_transform_once(self):
        parent, child = block("CXCXC"), block("CCCCC")
        _, old = paired_block(parent, child, response_ordinal=0, record_id="r", anchor=20)
        row, new = reconstruct(parent, child)
        self.assertEqual(row["role"], "HIGH")
        self.assertEqual([f["position"] for f in new], [5])
        np.testing.assert_array_equal(np.asarray([f["features"] for f in new]), _features(old, severity=True))
        self.assertAlmostEqual(new[0]["features"][7], math.log1p(2.5))
        self.assertAlmostEqual(new[0]["features"][10], math.log1p(2.5))

    def test_correct_tie_is_eligible_but_has_zero_support(self):
        row, followers = reconstruct(block("XXCC", [-1, -1, 0, 2]), block("CCCC"))
        self.assertEqual([f["w"] for f in followers], [0.0, 0.0])
        self.assertEqual([f["target"] for f in followers], [1, 1])
        self.assertEqual(row["eligible_followers"], 2)

    def test_child_prefix_regression_stays_zero_label(self):
        row, followers = reconstruct(block("CXXCC"), block("XCCCC"))
        self.assertEqual(row["lost_prefix"], 1)
        self.assertEqual([f["target"] for f in followers], [0, 0])
        self.assertFalse(row["useful_repair"])

    def test_native_ties_and_final_valid_eos_are_not_dropped(self):
        row, followers = reconstruct(block("XXC", [0, -1, 2]), block("CCC"))
        self.assertTrue(row["error_tie"])
        self.assertEqual(followers[0]["position"], 3)
        self.assertEqual(row["m"], 3)
        self.assertEqual(row["pattern"], "XXC")

    def test_no_error_and_no_follower_remain_blocks(self):
        row, followers = reconstruct(block("CCC"), block("CCC"))
        self.assertEqual((row["role"], row["pattern_stratum"], followers), ("NO_ERROR", "NO_ERROR", []))
        row, followers = reconstruct(block("CXXX"), block("CCCC"))
        self.assertEqual(row["pattern_stratum"], "NO_CORRECT_FOLLOWER")
        self.assertEqual(followers, [])
        row, _ = reconstruct(block("XXXC"), block("CCCC"))
        self.assertEqual(row["pattern_stratum"], "SEVERAL_ADJACENT_ERRORS_LATER_CORRECT")

    def test_labels_cannot_change_between_endpoints(self):
        parent, child = block("XXC"), block("CCC")
        child["labels"][1] += 1
        with self.assertRaises(ValueError):
            reconstruct(parent, child)

    def test_missing_transitions_are_explicit(self):
        with tempfile.TemporaryDirectory() as temp:
            transitions, checks = load_transitions(temp, temp, temp)
        self.assertEqual(list(transitions), ["D0", "D4", "D5", "D6", "D7"])
        self.assertTrue(all(len(value["missing"]) == 1 for value in transitions.values()))
        self.assertEqual(checks["original_HIGH_rows_checked"], 0)

    def test_event_zero_anchor_responses_and_missing_pair(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            directory = root / "arms/BOOTSTRAP/events/event_004/diagnostics"
            (directory / "before").mkdir(parents=True)
            (directory / "after").mkdir()
            bindings = [dict(ordinal=i, source_index=384 + i, record_id=f"r{i}", anchors=[],
                             feature_identity=dict(record_id=f"r{i}", bytes=1, mtime_ns=1)) for i in range(64)]
            (directory / "BINDINGS.json").write_text(json.dumps(dict(status="sealed", event=4,
                input_indices=[b["source_index"] for b in bindings], features=bindings)))
            for binding in bindings:
                for phase in ("before", "after"):
                    if binding["ordinal"] == 63 and phase == "after":
                        continue
                    receipt = dict(status="passed", endpoint=f"event004_{phase}",
                        record_id=binding["record_id"], feature_identity=binding["feature_identity"], anchors=[], blocks=[])
                    (directory / phase / f'{binding["ordinal"]:03d}.json').write_text(json.dumps(receipt))
            transitions, checks = load_transitions(root / "historical", root, root / "cumulative")
        data = transitions["D4"]
        self.assertEqual(len(data["responses"]), 63)
        self.assertEqual(len(data["missing"]), 1)
        self.assertEqual(data["responses"][0]["record_id"], '["D4","r0"]')
        self.assertEqual(data["responses"][0]["source_index"], 384)
        self.assertEqual(data["responses"][0]["followers"], [])
        self.assertEqual(checks["coverage"]["D4"]["blocks"], 0)


if __name__ == "__main__":
    unittest.main()
