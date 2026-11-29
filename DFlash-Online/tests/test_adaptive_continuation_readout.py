"""Fixed native geometry, RNG isolation, readout accounting and compact scores."""

from collections import Counter
from copy import deepcopy
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiments.adaptive_continuation_pilot.readout import (
    endpoint_export, run_readout, score_parent_receipt, seal_diagnostic_bindings,
    selected_bindings, validate_receipt,
)
from experiments.continuation_value_diagnostic.metrics import compact_blocks
from experiments.ok_coding.storage import identity
from online_feedback.adaptive_continuation import FEATURE_NAMES, FrozenDiscount
from online_feedback.rng import capture_rng
from online_feedback.storage import write_json


def compact_fixture():
    labels = torch.arange(16).repeat(3, 1)
    weights = torch.zeros((3, 16), dtype=torch.float32)
    weights[:, 1:6] = 1
    proposals = labels.clone()
    proposals[0, [1, 3]] = 20  # HIGH with a later correct island.
    proposals[1, [2, 4]] = 20  # HIGH with a different first-error depth.
    proposals[2, [1, 2, 4]] = 20  # LOW stays unchanged.
    logits = torch.full((3, 16, 32), -2., dtype=torch.bfloat16)
    logits.scatter_(-1, proposals.unsqueeze(-1), 2.)
    blocks = compact_blocks(logits.unsqueeze(0), labels.unsqueeze(0), weights.unsqueeze(0), ())
    return dict(record_id="r0", blocks=blocks), dict(ordinal=0, anchors=[0, 16, 32])


def discount_model():
    return dict(feature_names=list(FEATURE_NAMES), mean=[0.] * 12, scale=[1.] * 12,
                coefficients=[0.] * 12, intercept=0., constant=.5)


def fake_receipt(binding, endpoint):
    n = len(binding["anchors"])
    work = dict(response_reads_attempted=1, response_reads_completed=1,
        draft_forwards_attempted=int(n > 0), draft_forwards_completed=int(n > 0),
        head_calls_attempted=(n + 7) // 8, head_calls_completed=(n + 7) // 8,
        blocks_completed=n, backwards=0, optimizer_steps=0, teacher_forwards=0,
        feedback_generations=0, serving_generations=0)
    return dict(status="passed", endpoint=endpoint, record_id=binding["record_id"],
        feature_identity=binding["feature_identity"], anchors=binding["anchors"], blocks=[{}] * n,
        work=work, rng_before="preserved", rng_after="preserved", parameters_unchanged=True,
        gradients_unchanged=True, runtime_restored=True, rng_preserved=True)


class Adapter:
    def __init__(self, endpoint="TAIL", fail_at=None, fail_close=False):
        self.endpoint, self.fail_at, self.fail_close = endpoint, fail_at, fail_close
        self.loading = dict(optimizer_created=False, startup_forwards=0)
        self.work, self.ordinals = Counter(), []

    def read_response(self, binding, path):
        self.ordinals.append(binding["ordinal"])
        result = fake_receipt(binding, self.endpoint)
        if len(self.ordinals) == self.fail_at:
            result.update(status="failed", error="fixture forward failure")
            result["work"].update(response_reads_completed=0, draft_forwards_completed=0,
                                  head_calls_attempted=0, head_calls_completed=0, blocks_completed=0)
        self.work.update(result["work"])
        write_json(path, result)
        if result["status"] == "failed":
            raise ValueError(result["error"])
        return result

    def close(self):
        if self.fail_close:
            raise ValueError("fixture close state failure")
        return dict(status="passed", work=dict(self.work), parameters_unchanged=True)


def run_plan(root):
    feature = root / "features.pt"
    feature.write_bytes(b"identity fixture")
    bindings = [dict(ordinal=i, record_id=f"r{i}", anchors=[1],
                     physical_shard=i % 2, feature_path=str(feature), feature_identity=identity(feature))
                for i in range(128)]
    schedule = root / "BINDINGS.json"
    write_json(schedule, dict(status="sealed", seed=20261128, features=bindings))
    write_json(root / "arms/TAIL/STATUS.json", dict(status="completed", global_step=384,
        presentations=768, completed_event=3, checkpoint="final-tail", checkpoint_identity={"id": "tail"}))
    return dict(root=str(root), diagnostic_bindings=str(schedule), devices={"A": "gpuA", "B": "gpuB"},
        configs={"TAIL": "qualified-config"}, execution_commit="source", parent_export="parent",
        parent_export_identity={"id": "parent"})


class AdaptiveReadoutTests(unittest.TestCase):
    def test_native_sampler_schedule_is_fixed_and_preserves_all_rng(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            features = []
            for ordinal in range(128):
                path = root / f"{ordinal}.pt"
                mask = torch.zeros((1, 100)) if ordinal == 0 else torch.ones((1, 100))
                torch.save(dict(record_id=f"r{ordinal}", input_ids=torch.arange(100).reshape(1, -1),
                                loss_mask=mask), path)
                features.append(dict(record_id=f"r{ordinal}", path=str(path), identity=identity(path)))
            calls = []
            def sampler(seq_len, loss_mask, device, max_valid_anchors):
                calls.append((seq_len, str(device), max_valid_anchors))
                values = torch.rand((1, seq_len - 1), device=device)
                anchors = values.argsort(-1)[:, :max_valid_anchors].sort(-1).values
                return anchors, torch.ones_like(anchors, dtype=torch.bool)
            trainer = SimpleNamespace(bundle=SimpleNamespace(draft_model=torch.nn.Linear(1, 1)),
                _batch=lambda raw: SimpleNamespace(tensors=raw), _original_sampler=sampler)
            before = capture_rng()
            first = seal_diagnostic_bindings(trainer, features, root / "first.json")
            after = capture_rng()
            second = seal_diagnostic_bindings(trainer, features, root / "second.json")
            self.assertEqual(before["python"], after["python"])
            self.assertTrue(np.array_equal(before["numpy"][1], after["numpy"][1]))
            self.assertTrue(torch.equal(before["torch"], after["torch"]))
            self.assertEqual(first["features"], second["features"])
            self.assertEqual(first["features"][0]["anchors"], [])
            self.assertEqual(first["maximum_response_forwards"], 127 * 4)
            self.assertEqual(first["draft_forwards"], 0)
            self.assertEqual(calls, [(100, "cpu", 64)] * 254)
            with self.assertRaises(FileExistsError):
                seal_diagnostic_bindings(trainer, features, root / "first.json")

    def test_parent_scores_reuse_margins_and_keep_low_coefficient(self):
        receipt, binding = compact_fixture()
        model = discount_model()
        discounts = {mode: FrozenDiscount(mode, model) for mode in ("CONST", "ADAPT")}
        result = score_parent_receipt(receipt, binding, discounts)
        self.assertEqual((result["draft_forwards"], result["head_projections"]), (0, 0))
        self.assertEqual(len(result["followers"]), 3)
        self.assertTrue(all(row["rho_CONST"] == row["rho_ADAPT"] == .5 for row in result["followers"]))
        allocations = result["allocations"]
        self.assertEqual(allocations["CONST"]["coefficients"], allocations["ADAPT"]["coefficients"])
        self.assertEqual(allocations["TAIL"]["coefficients"][-1], allocations["ADAPT"]["coefficients"][-1])
        self.assertAlmostEqual(sum(allocations["TAIL"]["coefficients"]),
                               sum(allocations["ADAPT"]["coefficients"]), places=6)
        self.assertTrue(all(row["scores"]["TAIL"] <= row["scores"]["ADAPT"] <= row["shared_score"]
                            for row in result["blocks"]))

    def test_full_shard_runs_exact64_without_qualification_or_optimizer(self):
        with TemporaryDirectory() as directory:
            plan = run_plan(Path(directory))
            adapter = Adapter()
            with patch.dict(os.environ, CUDA_VISIBLE_DEVICES="gpuB"), patch(
                    "experiments.adaptive_continuation_pilot.readout.ReadOnlyEndpoint.load", return_value=adapter) as load:
                result = run_readout(plan, "TAIL", 1)
            self.assertEqual(result["status"], "completed")
            self.assertEqual(adapter.ordinals, list(range(1, 128, 2)))
            self.assertEqual(result["work"]["draft_forwards_completed"], 64)
            self.assertEqual(result["work"]["optimizer_steps"], 0)
            self.assertEqual(result["additional_qualification_forwards"], 0)
            self.assertEqual(result["unattempted_response_forwards"], 0)
            self.assertEqual(load.call_args.args, ("qualified-config", "final-tail", {"id": "tail"}))

    def test_failure_retains_failed_response_and_remaining_work(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            plan = run_plan(root)
            adapter = Adapter(fail_at=2)
            with patch.dict(os.environ, CUDA_VISIBLE_DEVICES="gpuA"), patch(
                    "experiments.adaptive_continuation_pilot.readout.ReadOnlyEndpoint.load", return_value=adapter):
                with self.assertRaisesRegex(ValueError, "forward failure"):
                    run_readout(plan, "TAIL", 0)
            status = json.loads((root / "readouts/TAIL/STATUS_gpu0.json").read_text())
            self.assertEqual(status["status"], "failed")
            self.assertEqual(status["completed_ordinals"], [0])
            self.assertEqual(status["unattempted_response_forwards"], 62)
            self.assertEqual(json.loads((root / "readouts/TAIL/002.json").read_text())["status"], "failed")
            self.assertTrue((root / "readouts/TAIL/ENDPOINT_STATE_gpu0.json").exists())

    def test_close_failure_is_durable_and_cannot_be_reported_completed(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            plan = run_plan(root)
            with patch.dict(os.environ, CUDA_VISIBLE_DEVICES="gpuA"), patch(
                    "experiments.adaptive_continuation_pilot.readout.ReadOnlyEndpoint.load",
                    return_value=Adapter(fail_close=True)):
                with self.assertRaisesRegex(ValueError, "close state"):
                    run_readout(plan, "TAIL", 0)
            status = json.loads((root / "readouts/TAIL/STATUS_gpu0.json").read_text())
            self.assertEqual(status["status"], "failed")
            self.assertEqual(status["completed_response_reads"], 64)
            self.assertEqual(status["unattempted_response_forwards"], 0)

    def test_empty_anchor_receipt_and_endpoint_identity(self):
        binding = dict(record_id="r", anchors=[], feature_identity={"id": "feature"})
        receipt = fake_receipt(binding, "ADAPT")
        validate_receipt(receipt, binding, "ADAPT")
        changed = deepcopy(receipt)
        changed["feature_identity"] = {"id": "different"}
        with self.assertRaisesRegex(ValueError, "bindings"):
            validate_receipt(changed, binding, "ADAPT")

    def test_schedule_and_endpoint_do_not_allow_silent_replacement(self):
        with TemporaryDirectory() as directory:
            plan = run_plan(Path(directory))
            self.assertEqual(len(selected_bindings(plan, 0)), 64)
            self.assertEqual(endpoint_export(plan, "parent"), ("parent", {"id": "parent"}))
            schedule = json.loads(Path(plan["diagnostic_bindings"]).read_text())
            schedule["features"][1]["physical_shard"] = 0
            write_json(plan["diagnostic_bindings"], schedule)
            with self.assertRaisesRegex(ValueError, "sealed cohort"):
                selected_bindings(plan, 0)

    def test_changed_feature_stops_before_forward_and_preserves_attempt(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            plan = run_plan(root)
            (root / "features.pt").write_bytes(b"changed feature")
            adapter = Adapter()
            with patch.dict(os.environ, CUDA_VISIBLE_DEVICES="gpuA"), patch(
                    "experiments.adaptive_continuation_pilot.readout.ReadOnlyEndpoint.load", return_value=adapter):
                with self.assertRaisesRegex(ValueError, "input feature changed"):
                    run_readout(plan, "TAIL", 0)
                path = root / "readouts/TAIL/STATUS_gpu0.json"
                previous = path.read_bytes()
                status = json.loads(previous)
                self.assertEqual(adapter.ordinals, [])
                self.assertEqual(status["unattempted_response_forwards"], 64)
                with self.assertRaisesRegex(FileExistsError, "previous diagnostic"):
                    run_readout(plan, "TAIL", 0)
                self.assertEqual(path.read_bytes(), previous)

    def test_close_failure_does_not_hide_original_forward_failure(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            plan = run_plan(root)
            with patch.dict(os.environ, CUDA_VISIBLE_DEVICES="gpuA"), patch(
                    "experiments.adaptive_continuation_pilot.readout.ReadOnlyEndpoint.load",
                    return_value=Adapter(fail_at=1, fail_close=True)):
                with self.assertRaisesRegex(ValueError, "forward failure"):
                    run_readout(plan, "TAIL", 0)
            status = json.loads((root / "readouts/TAIL/STATUS_gpu0.json").read_text())
            self.assertIn("forward failure", status["error"])
            self.assertIn("close state", status["closure_error"])
            self.assertEqual(status["unattempted_response_forwards"], 63)

    def tearDown(self):
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == "__main__":
    unittest.main()
