"""Independent CPU-only completion audit for the fixed PR68 pilot.

Reads compact receipts and native traces without importing experiment code,
loading model tensors or opening a GPU. Model byte identities are compared with
execution postflight receipts; model files are not rehashed here.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import time


ARMS = ("TAIL", "CONST", "ADAPT")
COUNT_FIELDS = ("output_tokens", "verification_calls", "accepted_draft_tokens",
                "native_accepted_draft_tokens", "committed_progress")


def read(path):
    return json.loads(Path(path).read_text())


def jsonlines(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line]


def identity(path):
    path = Path(path)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return dict(bytes=path.stat().st_size, sha256=digest)


class Checks:
    def __init__(self):
        self.count = 0
        self.failures = []

    def check(self, condition, message):
        self.count += 1
        if not condition:
            self.failures.append(message)

    def equal(self, actual, expected, message):
        self.check(actual == expected, message)


def trace_counts(record, checks, label):
    """Reconstruct the accepted prefix and each committed verifier transition."""
    response, prompt = record["response_ids"], record["prompt_ids"]
    stops, cap = set(record["stop_token_ids"]), record["max_new_tokens"]
    meta, trace = record["metadata"], record["metadata"]["trace"]
    checks.check(bool(response) and len(response) <= cap, label + ": response length")
    checks.check(all(type(token) is int and token >= 0 for token in response), label + ": token types")
    checks.check(not any(token in stops for token in response[:-1]), label + ": no continuation after EOS")
    finish = "eos" if response and response[-1] in stops else "length"
    checks.equal(record["finish_reason"], finish, label + ": termination")
    checks.check(finish == "eos" or len(response) == cap, label + ": complete capped output")
    offset = accepted = native = 0
    for index, block in enumerate(trace):
        where = f"{label}: block{index}"
        draft, target = block["draft_tokens"], block["target_argmax"]
        width, progress = block["verify_size"], block["committed_progress"]
        checks.equal(width, 16, where + ": verifier width")
        checks.check(len(draft) == 15 and len(target) == 16, where + ": proposal geometry")
        matched = 0
        for proposed, verified in zip(draft, target):
            if proposed != verified:
                break
            matched += 1
        proposed_commit = draft[:matched] + [target[matched]]
        expected_commit = proposed_commit[:cap - 1 - offset]
        for stop_index, token in enumerate(expected_commit):
            if token in stops:
                expected_commit = expected_commit[:stop_index + 1]
                break
        checks.equal(block["output_start"], offset, where + ": contiguous output start")
        checks.check(offset < len(response), where + ": anchor inside response")
        if offset < len(response):
            checks.equal(block["anchor_token"], response[offset], where + ": canonical seed")
        checks.equal(block["positions"], list(range(len(prompt) + offset, len(prompt) + offset + width)), where + ": positions")
        checks.check(type(progress) is int and 1 <= progress <= width, where + ": progress range")
        checks.equal(block["committed_tokens"], expected_commit, where + ": independently clipped verifier commit")
        checks.equal(progress, len(expected_commit), where + ": commit count")
        checks.equal(expected_commit, target[:progress], where + ": verifier argmax explains commit")
        checks.equal(expected_commit, response[offset + 1:offset + 1 + progress], where + ": canonical response slice")
        checks.equal(block["raw_accepted_draft_tokens_before_stop"], matched, where + ": raw acceptance")
        checks.equal(block["accepted_draft_tokens"], min(matched, progress), where + ": stop-clipped acceptance")
        checks.equal(block["native_accepted_draft_tokens"], progress - 1, where + ": native acceptance")
        checks.equal(block["stop_clipped"], progress < matched + 1, where + ": stop clipping flag")
        checks.equal(block["finished"], index == len(trace) - 1, where + ": finished flag")
        accepted += min(matched, progress)
        native += progress - 1
        offset += progress
    checks.equal(offset, len(response) - 1, label + ": complete response reconstructed")
    counts = dict(output_tokens=len(response), verification_calls=len(trace),
        accepted_draft_tokens=accepted, native_accepted_draft_tokens=native,
        committed_progress=offset)
    for key in ("verification_calls", "accepted_draft_tokens", "committed_progress"):
        checks.equal(meta[key], counts[key], label + ": metadata " + key)
    capture = meta["capture"]
    checks.equal(capture["status"], "passed", label + ": capture status")
    for key, expected in (("prompt_ids", prompt), ("response_ids", response),
                          ("target_argmax_ids", response), ("blocks", trace)):
        checks.equal(capture[key], expected, label + ": capture " + key)
    checks.equal(capture["covered_token_ids"], prompt + response[:-1], label + ": captured context coverage")
    checks.equal(capture["covered_rows"], len(prompt) + len(response) - 1, label + ": captured row count")
    return counts


def schedule(panel, warmups):
    """Construct the prescribed order independently of the production runner."""
    rows = []
    activation = 0
    for repeat in range(3):
        first_order = ARMS[repeat:] + ARMS[:repeat]
        for group in range(2):
            for position, arm in enumerate(first_order if group == 0 else first_order[::-1]):
                requests = [("warmup", r) for r in warmups]
                requests += [("scored", r) for r in panel[group * 64:(group + 1) * 64]]
                for phase, request in requests:
                    rows.append(dict(activation=activation, repeat=repeat, group=group,
                        position=position, method=arm, phase=phase,
                        request_ordinal=request["request_index"], request_id=request["request_id"]))
                activation += 1
    return rows


class Audit:
    def __init__(self, root):
        self.root = Path(root)
        self.plan = read(self.root / "sealed/PLAN.json")
        self.checks = Checks()
        self.sections = {}
        self.notes = ["Model/checkpoint tensors are not loaded or rehashed. Export identities are compared against execution postflight receipts.",
                      "State/RNG restoration and actual physical work rely on retained native receipts; this CPU audit does not rerun model operations."]

    def mapped(self, path):
        path = Path(path)
        try:
            return self.root / path.relative_to(self.plan["root"])
        except ValueError:
            return path

    def section(self, name, function):
        start, previous = self.checks.count, len(self.checks.failures)
        try:
            details = function()
        except (OSError, KeyError, ValueError, TypeError, IndexError) as error:
            self.checks.check(False, name + ": incomplete or malformed evidence: " + repr(error))
            details = {}
        self.sections[name] = dict(status="passed" if len(self.checks.failures) == previous else "failed",
            checks=self.checks.count - start, **details)

    def ledger(self, path, expected):
        value = read(self.root / path)
        self.checks.equal(value["attempted"], expected, path + ": attempted budget")
        self.checks.equal(value["completed"], expected, path + ": completed budget")
        self.checks.equal(value["pending"], {}, path + ": no unknown work")
        return value

    def source(self):
        check, plan = self.checks, self.plan
        binding = hashlib.sha256(json.dumps({k: v for k, v in plan.items() if k != "binding"},
            sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        check.equal(plan["binding"], binding, "source: sealed plan content binding")
        check.equal(read(self.root / "RUN.json")["execution_commit"], plan["execution_commit"], "source: actual RUN commit")
        check.equal(read(self.root / "RUN.json")["binding"], binding, "source: RUN binding")
        sealed, unavailable, tensor_pins = 0, [], {}
        for original, expected in plan["sealed_files"].items():
            path = self.mapped(original)
            if path.suffix in (".pt", ".pth", ".safetensors"):
                tensor_pins[original] = expected
                continue
            if path.exists():
                check.equal(identity(path), expected, "source: sealed bytes " + str(path))
                sealed += 1
            else:
                unavailable.append(str(original))
        manifest_path = self.mapped(plan["source_manifest"])
        source_files = 0
        if manifest_path.exists() and Path(plan["source_root"]).exists():
            check.equal(identity(manifest_path), plan["source_identity"], "source: manifest identity")
            manifest = read(manifest_path)
            check.equal(manifest["commit"], plan["execution_commit"], "source: manifest commit")
            for relative, expected in manifest["files"].items():
                check.check(not Path(relative).is_absolute() and ".." not in Path(relative).parts, "source: safe relative member")
                path = Path(plan["source_root"]) / relative
                if expected.get("kind") == "symlink":
                    check.check(path.is_symlink() and os.readlink(path) == expected["target"], "source: symlink " + relative)
                else:
                    check.check(not path.is_symlink() and identity(path) == expected, "source: bytes " + relative)
                source_files += 1
        else:
            self.notes.append("Actual source checkout was unavailable: source postflight byte authentication was not performed by this audit.")
        if unavailable:
            self.notes.append("Some external sealed files were not included in this local evidence copy; available snapshot records were checked separately.")
        return dict(execution_commit=plan["execution_commit"], binding=binding,
                    sealed_files_checked=sealed, external_files_unavailable=unavailable,
                    source_files_checked=source_files, historical_tensor_pins_not_rehashed=tensor_pins)

    def feedback(self):
        check = self.checks
        features = read(self.mapped(self.plan["feature_manifest"]))
        requests = read(self.mapped(self.plan["feedback_inputs"]))
        if isinstance(requests, dict):
            requests = requests["requests"]
        status = read(self.root / "shared/STATUS.json")
        check.equal(status["status"], "completed", "feedback: status")
        check.equal(status["completed"], 128, "feedback: completed")
        check.equal(len(features), 128, "feedback: feature count")
        check.equal(len({r["record_id"] for r in features}), 128, "feedback: distinct records")
        check.equal([r["source_index"] for r in features], list(range(256, 384)), "feedback: source chronology")
        check.equal([r["request_index"] for r in requests], list(range(256, 384)), "feedback: sealed chronology")
        self.ledger("shared/WORK.json", dict(feedback_generation=128, teacher_preparation=128))
        totals = Counter()
        for ordinal, (feature, request) in enumerate(zip(features, requests)):
            label = f"feedback{ordinal}"
            record = read(self.root / "shared/loop/serving" / (feature["record_id"] + ".json"))
            check.equal(feature["local_ordinal"], ordinal, label + ": ordinal")
            check.equal(feature["source_request_id"], request["request_id"], label + ": source request")
            for key in ("prompt_ids", "request_index", "max_new_tokens", "stop_token_ids"):
                check.equal(record[key], request[key], label + ": " + key)
            check.equal(record["checkpoint_id"], self.plan["parent_export"], label + ": common parent")
            check.equal(record["purpose"], "serving", label + ": actual feedback")
            check.equal(record["record_id"], feature["record_id"], label + ": record identity")
            check.equal(record["metadata"]["capture"]["collect_features"], True, label + ": live feature collection")
            totals.update(trace_counts(record, check, label))
        check.equal(len(list((self.root / "shared/loop/serving").glob("*.json"))), 256, "feedback:128 response records plus128 cost receipts")
        return dict(responses=len(features), totals=dict(totals))

    def training(self):
        check = self.checks
        qualification = read(self.root / "qualification/RESULT.json")
        check.equal(qualification["status"], "passed", "qualification: passed")
        check.equal(qualification["binding"], self.plan["binding"], "qualification: binding")
        check.equal(qualification["temporary_adam_steps"], 3, "qualification: three disposable Adam updates")
        check.equal(qualification["temporary_presentations"], 6, "qualification: six presentations")
        calls = read(self.root / "ADAM_LEDGER.json")["calls"]
        check.equal([r["token"] for r in calls], list(range(387)), "Adam:387 unique consecutive applications")
        check.check(all(r["status"] == "completed" for r in calls), "Adam: every application completed")
        check.equal(Counter((r["phase"], r["arm"]) for r in calls),
                    Counter({(phase, arm): 1 if phase == "qualification" else 128
                             for phase in ("qualification", "training") for arm in ARMS}), "Adam: exact per-arm phase budgets")
        features = read(self.mapped(self.plan["feature_manifest"]))
        feature_ids = {row["record_id"] for row in features}
        reference_schedule = reference_qualification = None
        self.endpoints = {}
        details = {}
        for arm in ARMS:
            case = read(self.root / "qualification" / arm / "RESULT.json")
            check.equal(case["status"], "completed", arm + ": qualification complete")
            check.equal(case["counters"], [257, 514], arm + ": disposable counters")
            check.equal(case["restoration_exact"], True, arm + ": own complete-state restoration")
            self.startup(case["startup"], self.root / "qualification" / arm / "startup", arm + ": qualifier startup")
            for name in ("response_forwards", "backwards_attempted", "backwards_completed"):
                check.equal(case["actual_work"][name], 2, arm + ": qualification " + name)
            check.check(all(r["status"] == "passed" for r in case["coefficient_checks"]),
                        arm + ": same-state coefficient gates")
            check.equal([r["record_id"] for r in case["rows"]], [r["record_id"] for r in features[:2]], arm + ": first chronological two qualifier responses")
            qualifier_inputs = [(r["record_id"], r["sampled_anchors"]) for r in case["rows"]]
            if reference_qualification is None:
                reference_qualification = (case["initial_state"], qualifier_inputs)
            check.equal((case["initial_state"], qualifier_inputs), reference_qualification, arm + ": common qualifier state and natural anchors")
            status = read(self.root / "arms" / arm / "STATUS.json")
            self.endpoints[arm] = status
            check.equal(status["status"], "completed", arm + ": trained endpoint complete")
            check.equal(status["execution_commit"], self.plan["execution_commit"], arm + ": actual training commit")
            check.equal([status[k] for k in ("global_step", "presentations", "completed_event")], [384, 768, 3], arm + ": cumulative endpoint counters")
            check.equal(status["boundary"]["export_exact"], True, arm + ": native recovery/export equality")
            self.startup(status["startup"], self.root / "arms" / arm / "startup", arm + ": main startup")
            for name in ("response_forwards", "backwards_attempted", "backwards_completed"):
                check.equal(status["actual_work"][name], 256, arm + ": production " + name)
            restoration = read(self.root / "arms" / arm / "trainer/PARENT_RESTORATION.json")
            check.equal(restoration["counters"], [256, 512, 2], arm + ": warm parent counters")
            check.equal(restoration["parent_identity"], self.plan["parent_recovery_identity"], arm + ": warm parent identity")
            check.equal(restoration["exact_weights_optimizer_rng_counters_history"], True, arm + ": exact warm restoration")
            event = read(self.root / "arms" / arm / "trainer/events/event_003/RESULT.json")
            check.equal(status["training"], event, arm + ": status/event receipt equality")
            check.equal([event[k] for k in ("passes", "response_presentations", "start_step", "end_step", "optimizer_steps")], [2, 256, 256, 384, 128], arm + ": event accounting")
            check.equal(event["objective"], "osd_first_error", arm + ": underlying K objective")
            check.equal(event["reduction"], "response_mean", arm + ": response normalization")
            rows = event["records"]
            check.equal(len(rows), 256, arm + ": presentation count")
            actual_schedule = [(r["pass"], r["record_id"], r["sampled_anchors"]) for r in rows]
            if reference_schedule is None:
                reference_schedule = actual_schedule
            check.equal(actual_schedule, reference_schedule, arm + ": matched natural response/anchor trajectory")
            for pass_index in range(2):
                selected = rows[pass_index * 128:(pass_index + 1) * 128]
                check.equal({r["record_id"] for r in selected}, feature_ids, arm + f": pass{pass_index} complete pool")
                check.check(all(r["pass"] == pass_index for r in selected), arm + f": pass{pass_index} index")
            for index, row in enumerate(rows):
                prefix = f"{arm}: presentation{index}"
                stepped = index % 2 == 1
                check.equal(row["optimizer_stepped"], stepped, prefix + ": accumulation boundary")
                check.equal(row["optimizer_step_after"], 256 + (index + 1) // 2, prefix + ": Adam counter")
                check.equal(row["learning_rate"], 3e-4 if stepped else None, prefix + ": constant LR")
                check.check(all(math.isfinite(float(v)) for v in row["metrics"].values()), prefix + ": finite metrics")
                observation = row["response_observation"]
                check.equal((observation["record_id"], observation["sampled_anchors"]), (row["record_id"], row["sampled_anchors"]), prefix + ": own-forward observations")
            details[arm] = dict(presentations=len(rows), adam_steps=sum(r["optimizer_stepped"] for r in rows),
                startup=status["startup"], actual_work=status["actual_work"], checkpoint_identity=status["checkpoint_identity"])
        return dict(qualification_adam=3, production_adam=384, arms=details)

    def startup(self, receipt, root, label):
        check = self.checks
        check.equal(receipt["status"], "completed", label + ": completed")
        check.equal(receipt["optimizer_steps"], 0, label + ": no Adam updates")
        expected = dict(response_forwards=2, response_backwards=2, optimizer_steps=0)
        check.equal(receipt["work"]["attempts"], expected, label + ": exact attempted work")
        check.equal(receipt["work"]["completed"], expected, label + ": exact completed work")
        check.check(all(n == 0 for n in receipt["work"]["unknown"].values()), label + ": no unknown work")
        restoration = read(root / "EXACT_RESTORATION.json")
        check.equal(restoration["exact_equal"], True, label + ": full scientific-state restoration")
        check.equal(restoration["tensor_differences"], [], label + ": no tensor differences")
        check.equal(restoration["metadata_differences"], [], label + ": no metadata differences")

    def readouts(self):
        check = self.checks
        binding = read(self.mapped(self.plan["diagnostic_bindings"]))
        rows = binding["features"]
        check.equal(binding["status"], "sealed", "readouts: sealed schedule")
        check.equal(binding["seed"], 20261128, "readouts: separate seed")
        check.equal([r["ordinal"] for r in rows], list(range(128)), "readouts:128 ordered identities")
        check.equal(binding["training_rng_preserved"], True, "readouts: training RNG preserved")
        check.equal(binding["draft_forwards"], 0, "readouts: sampling adds no forward")
        parent_blocks, totals = {}, Counter()
        for endpoint in ("parent", *ARMS):
            root = self.root / "readouts" / endpoint
            for shard in (0, 1):
                status = read(root / f"STATUS_gpu{shard}.json")
                closed = read(root / f"ENDPOINT_STATE_gpu{shard}.json")
                check.equal(status["status"], "completed", endpoint + ": shard complete")
                check.equal(status["completed_ordinals"], list(range(shard, 128, 2)), endpoint + ": disjoint shard coverage")
                check.equal(status["execution_commit"], self.plan["execution_commit"], endpoint + ": readout commit")
                check.equal(status["physical_gpu"], self.plan["devices"][("A", "B")[shard]], endpoint + ": physical GPU")
                check.equal(closed["status"], "passed", endpoint + ": close state passed")
                check.equal(closed["optimizer_created"], False, endpoint + ": no diagnostic optimizer")
                check.equal(closed["parameters_unchanged"], True, endpoint + ": endpoint unchanged")
                check.equal(closed["modes_unchanged"], True, endpoint + ": modes restored")
            for row in rows:
                ordinal, anchors = row["ordinal"], row["anchors"]
                receipt = read(root / f"{ordinal:03d}.json")
                label = f"{endpoint}: diagnostic{ordinal}"
                check.equal(receipt["status"], "passed", label + ": status")
                check.equal(receipt["record_id"], row["record_id"], label + ": response identity")
                check.equal(receipt["anchors"], anchors, label + ": fixed anchors")
                check.equal(receipt["feature_identity"], row["feature_identity"], label + ": fixed feature identity")
                check.equal(receipt["rng_before"], receipt["rng_after"], label + ": RNG restored")
                check.check(all(receipt[k] for k in ("parameters_unchanged", "gradients_unchanged", "runtime_restored", "rng_preserved")), label + ": state preserved")
                n = len(anchors)
                expected = dict(response_reads_attempted=1, response_reads_completed=1,
                    draft_forwards_attempted=int(n > 0), draft_forwards_completed=int(n > 0),
                    head_calls_attempted=(n + 7) // 8, head_calls_completed=(n + 7) // 8,
                    blocks_completed=n, backwards=0, optimizer_steps=0, teacher_forwards=0,
                    feedback_generations=0, serving_generations=0)
                check.equal(receipt["work"], expected, label + ": bounded physical work")
                check.equal(len(receipt["blocks"]), n, label + ": block count")
                signature = [(b["labels"], b["valid"]) for b in receipt["blocks"]]
                if endpoint == "parent":
                    parent_blocks[ordinal] = signature
                check.equal(signature, parent_blocks[ordinal], label + ": labels and validity aligned")
                totals.update(receipt["work"])
        check.check(totals["draft_forwards_completed"] <= 512, "readouts:512-forward cap")
        return dict(work=dict(totals))

    def serving(self):
        check, root = self.checks, self.root / "evaluation"
        inputs, refs = read(root / "INPUTS.json"), read(root / "REFERENCES.json")
        panel, warmups = inputs["panel"], inputs["warmup"]
        check.equal(len(panel), 128, "serving: panel size")
        check.equal(len(warmups), 2, "serving: warmup size")
        check.equal(len({r["request_id"] for r in panel + warmups}), 130, "serving: distinct inputs")
        sealed = read(self.mapped(self.plan["evaluation_inputs"]))
        check.equal(panel, sealed["evaluation_requests"], "serving: exact sealed evaluation inputs")
        check.equal(warmups, sealed["warmup_requests"], "serving: exact sealed warmup inputs")
        protocol = read(root / "PROTOCOL.json")
        check.equal(protocol["execution_commit"], self.plan["execution_commit"], "serving: actual commit")
        check.equal(protocol["feedback_capture"], False, "serving: feedback disabled")
        for field, role in (("canonicals", "panel"), ("warmup_canonicals", "warmup")):
            path = self.mapped(self.plan[field])
            if path.exists():
                original = read(path)
                frozen = {key: value["F"] if set(value) == {"AR", "F"} else value
                          for key, value in original.items()}
                check.equal(refs[role], frozen, "serving: retained frozen-F " + role + " snapshot")
            else:
                self.notes.append("External retained " + role + " canonicals unavailable; output agreement uses the execution's frozen-F snapshot.")
        expected = schedule(panel, warmups)
        measurements = jsonlines(root / "MEASUREMENTS.jsonl")
        check.equal(len(measurements), 1188, "serving:1188 measurement records")
        check.equal(len(list((root / "raw").glob("*.json"))), 1188, "serving:1188 saved raw records")
        self.ledger("evaluation_work.json", dict(scored_generation=1152, warmup_generation=36))
        by_id = {r["request_id"]: r for r in panel + warmups}
        endpoints = {arm: read(self.root / "arms" / arm / "STATUS.json") for arm in ARMS}
        repeats, totals = defaultdict(list), defaultdict(Counter)
        for row, slot in zip(measurements, expected):
            label = f"a{slot['activation']:03d}_{slot['phase']}_{slot['request_ordinal']:04d}_{slot['method']}"
            record = read(root / "raw" / (label + ".json"))
            request, arm = by_id[slot["request_id"]], slot["method"]
            canonical = refs["warmup" if slot["phase"] == "warmup" else "panel"][request["request_id"]]
            for key in ("activation", "repeat", "group", "method", "phase", "request_ordinal", "request_id"):
                check.equal(row[key], slot[key], label + ": ordered slot " + key)
            check.equal(row["valid_measurement"], True, label + ": recorded execution validity")
            check.equal(row["errors"], [], label + ": recorded validation errors")
            check.equal(Path(row["raw_path"]).name, label + ".json", label + ": raw filename")
            for key in ("prompt_ids", "response_ids", "finish_reason", "stop_token_ids", "max_new_tokens"):
                check.equal(record[key], canonical[key], label + ": frozen-F canonical " + key)
            for key in ("prompt_ids", "stop_token_ids", "max_new_tokens", "request_index"):
                check.equal(record[key], request[key], label + ": request " + key)
            checkpoint = endpoints[arm]["checkpoint"]
            check.equal(record["checkpoint_id"], checkpoint, label + ": actual endpoint")
            check.equal(row["checkpoint_id"], checkpoint, label + ": measured endpoint")
            check.equal(record["record_id"], label, label + ": native record identity")
            check.equal(record["session_id"], protocol["native_record_session"], label + ": native session")
            check.equal(record["purpose"], "evaluation", label + ": evaluation-only purpose")
            meta = record["metadata"]
            for key, value in (("block_size", 16), ("context_limit", 4096),
                ("runtime", "pinned_SGLang_FA3"), ("feedback_capture_in_timed_request", False),
                ("cache_policy", "idle_full_flush_before_every_request_and_publication")):
                check.equal(meta[key], value, label + ": serving " + key)
            check.equal(meta["capture"]["collect_features"], False, label + ": no feedback tensor capture")
            counts = trace_counts(record, check, label)
            for key, value in counts.items():
                check.equal(row[key], value, label + ": independently reconstructed " + key)
            check.equal(row["prompt_tokens"], len(record["prompt_ids"]), label + ": prompt count")
            check.equal(row["finish_reason"], record["finish_reason"], label + ": measured termination")
            check.equal(row["physical_gpu_uuid"], self.plan["devices"]["A"], label + ": designated serving GPU")
            for key, value in (("request_latency_s", meta["request_latency_s"]),
                               ("native_generate_s", meta["native_generate_s"]),
                               ("cache_maintenance_s", meta["capture"]["cache_maintenance_s"])):
                check.check(math.isfinite(value) and value >= 0, label + ": finite " + key)
                check.equal(row[key], value, label + ": raw measurement " + key)
            check.check(row["request_latency_s"] >= row["native_generate_s"], label + ": latency scope")
            repeats[slot["phase"], arm, slot["request_id"]].append(tuple(counts[k] for k in COUNT_FIELDS) + (record["finish_reason"], checkpoint))
            totals[slot["phase"] + ":" + arm].update(counts)
        for (phase, arm, request_id), values in repeats.items():
            check.equal(len(values), 3 if phase == "scored" else 6, arm + ": repeat coverage " + request_id)
            check.equal(len(set(values)), 1, arm + ": repeat-consistent counts " + request_id)
        activations = jsonlines(root / "ACTIVATIONS.jsonl")
        check.equal(len(activations), 18, "serving:18 real activations")
        for index, activation in enumerate(activations):
            slots = expected[index * 66:(index + 1) * 66]
            for key in ("activation", "repeat", "group", "position", "method"):
                check.equal(activation[key], slots[0][key], f"activation{index}: balanced " + key)
            check.equal(activation["warmups"], 2, f"activation{index}: two included warmups")
            check.equal(activation["request_ids"], [r["request_id"] for r in slots if r["phase"] == "scored"], f"activation{index}:64 fixed requests")
        status = read(root / "STATUS.json")
        check.equal([status[k] for k in ("status", "planned", "attempted", "returned", "completed_valid", "invalid", "pending", "unattempted", "unknown")],
                    ["completed", 1188, 1188, 1188, 1188, 0, None, 0, 0], "serving: complete no-retry accounting")
        unchanged = read(root / "EXPORTS_UNCHANGED.json")
        for arm in ARMS:
            check.equal(unchanged[arm], endpoints[arm]["checkpoint_identity"], arm + ": postflight export bytes unchanged")
            weights = read(root / f"WEIGHTS_{arm}.json")
            check.equal(weights["errors"], [], arm + ": native loaded-weight check")
        boundaries = jsonlines(root / "BOUNDARIES.jsonl")
        check.equal(len(boundaries), 19, "serving:18 quiet boundaries plus final check")
        for index, boundary in enumerate(boundaries):
            quiet = boundary["quiet"]
            check.equal(quiet["status"], "passed", f"serving boundary{index}: quiet status")
            for kind in ("transfers", "training", "foreign_gpu_processes"):
                check.equal(quiet[kind], [], f"serving boundary{index}: no " + kind)
            check.check(boundary["resources"]["free_bytes"] >= 400_000_000_000,
                        f"serving boundary{index}:400 GB reserve")
        return dict(measurements=len(measurements), totals_all_repeats={k: dict(v) for k, v in totals.items()},
                    repeat_groups=len(repeats), export_postflight_pins=unchanged)

    def completion(self):
        check = self.checks
        status, clock = read(self.root / "STATUS.json"), read(self.root / "CLOCK.json")
        check.equal(status["status"], "completed", "campaign: complete")
        check.equal(status["execution_commit"], self.plan["execution_commit"], "campaign: actual commit")
        phases = ["collection", "qualification", "parent_readout", *["training_" + a for a in ARMS],
                  *["readout_" + a for a in ARMS], "evaluation"]
        check.equal([p["phase"] for p in status["phases"]], phases, "campaign: exact phase progression")
        processes = clock["processes"]
        check.equal(len(processes), 14, "campaign:14 bounded processes")
        check.check(all(p["exit_code"] == 0 and p["ended_epoch"] >= p["started_epoch"] for p in processes), "campaign: successful completed processes")
        charged = sum(p["ended_epoch"] - p["started_epoch"] for p in processes)
        check.check(abs(charged - clock["occupied_card_s"]) <= 1e-5, "campaign: occupied card-seconds reconcile")
        evaluation = [p for p in processes if p["phase"] == "evaluation"]
        if evaluation:
            serving_start = evaluation[0]["started_epoch"]
            check.check(all(p["ended_epoch"] <= serving_start for p in processes if p["phase"] != "evaluation"), "campaign: no own training/readout overlaps timed serving")
        return dict(occupied_card_s=charged, elapsed_s=clock["elapsed_s"], processes=len(processes))

    def run(self):
        started = time.perf_counter()
        for name in ("source", "feedback", "training", "readouts", "serving", "completion"):
            self.section(name, getattr(self, name))
        return dict(schema="independent_adaptive_continuation_execution_audit_v1",
            status="passed" if not self.checks.failures else "failed", run=str(self.root),
            execution_commit=self.plan["execution_commit"], audit_source=identity(__file__),
            checks=self.checks.count, failure_count=len(self.checks.failures), failures=self.checks.failures,
            sections=self.sections, notes=self.notes, cpu_wall_s=time.perf_counter() - started,
            model_loads=0, optimizer_steps=0, generations=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = Audit(args.run).run()
    rendered = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered)
    print(json.dumps({k: result[k] for k in ("status", "checks", "failure_count", "cpu_wall_s")}) if args.output else rendered)
    raise SystemExit(result["status"] != "passed")


if __name__ == "__main__":
    main()
