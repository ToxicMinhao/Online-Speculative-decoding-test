"""Reconstruct HIGH and LOW followers from paired compact native observations.

Only JSON records are opened. Features use the parent's native predictions and
margins; the child's matching-prefix length supplies the binary label only.
"""

from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from experiments.continuation_credit_cpu.prediction import _features
from experiments.continuation_credit_cpu.records import (
    EXPECTED_COHORT, continuation_scores, paired_block,
)


TRANSITIONS = ("D0", "D4", "D5", "D6", "D7")
FEATURE_RTOL = 2e-6
FEATURE_ATOL = 2e-7


def expanded_block(parent, child, *, response_ordinal, record_id, anchor):
    """Keep the old HIGH cohort and admit correct LOW followers after K=e."""
    block, original_high = paired_block(
        parent, child, response_ordinal=response_ordinal,
        record_id=record_id, anchor=anchor)
    block["role"] = "HIGH" if block["high"] else "LOW" if block["has_error"] else "NO_ERROR"
    positions = {p["position"]: p for p in parent["positions"]}
    block["pattern"] = "".join("C" if p["correct"] else "X" for p in parent["positions"])
    block["child_pattern"] = "".join("C" if p["correct"] else "X" for p in child["positions"])
    block["prefix_damaged"] = block["lost_prefix"] > 0
    if not block["has_error"]:
        block.update(pattern_stratum="NO_ERROR", eligible_followers=0)
        return block, []

    e, K = block["e"], block["K"]
    _, _, correct_followers = continuation_scores(parent["positions"], e)
    followers = []
    for follower in correct_followers:
        j = follower["position"]
        if j <= K:
            continue
        later_deficits = [max(0.0, -positions[k]["margin"])
                          for k in range(e + 1, j + 1) if not positions[k]["correct"]]
        followers.append(dict(
            response_ordinal=response_ordinal, record_id=record_id, anchor=anchor,
            **follower, target=int(block["child_L"] >= j),
            e=e, r=block["r"], n=block["n"], distance=j - e,
            u_old=block["u_old"], first_error_deficit=block["d"],
            prefix_margin=block["minimum_original_prefix_margin"],
            empty_prefix=block["empty_prefix"],
            later_mean_deficit=sum(later_deficits) / len(later_deficits) if later_deficits else 0.0,
            later_max_deficit=max(later_deficits, default=0.0)))
    if block["high"] and followers != original_high:
        raise ValueError("Expanded reconstruction changed the original HIGH cohort")
    if block["high"]:
        stratum = "IMMEDIATE_MATCH"
    elif not correct_followers:
        stratum = "NO_CORRECT_FOLLOWER"
    elif correct_followers[0]["position"] == e + 2:
        stratum = "ADJACENT_MISMATCH_LATER_CORRECT"
    else:
        stratum = "SEVERAL_ADJACENT_ERRORS_LATER_CORRECT"
    block.update(pattern_stratum=stratum, eligible_followers=len(followers))
    for row, vector in zip(followers, _features(followers, severity=True), strict=True):
        row.update(role=block["role"], features=vector.tolist())
    return block, followers


def _read(path):
    return json.loads(Path(path).read_text())


def _validate_receipt(receipt, binding, endpoint):
    if (receipt["status"] != "passed" or receipt["endpoint"] != endpoint
            or str(receipt["record_id"]) != str(binding["record_id"])
            or receipt["anchors"] != binding["anchors"]
            or len(receipt["blocks"]) != len(binding["anchors"])
            or receipt["feature_identity"] != binding["feature_identity"]):
        raise ValueError("Paired native receipt does not match its sealed identity")


def _load_transition(directory, transition):
    historical = transition == "D0"
    path = directory / ("CONTRACT.json" if historical else "BINDINGS.json")
    result = dict(responses=[], missing=[], source_paths=[str(path)])
    if not path.exists():
        result["missing"].append(dict(transition=transition, path=str(path), reason="bindings unavailable"))
        return result
    contract = _read(path)
    bindings = sorted(contract["features"], key=lambda row: row["ordinal"])
    expected_count = 128 if historical else 64
    event = 0 if historical else int(transition[1:])
    lower = 128 if historical else (event - 1) * 128
    source_indices = [binding["source_index"] for binding in bindings]
    if (len(bindings) != expected_count
            or [b["ordinal"] for b in bindings] != list(range(expected_count))
            or len({b["record_id"] for b in bindings}) != expected_count
            or len(set(source_indices)) != expected_count
            or any(not lower <= index < lower + 128 for index in source_indices)
            or (historical and source_indices != list(range(128, 256)))):
        raise ValueError("Transition bindings changed response/source membership")
    if not historical and (contract["status"] != "sealed" or contract["event"] != event
                           or contract["input_indices"] != source_indices):
        raise ValueError("Event bindings disagree with their retained source selection")
    for binding in bindings:
        ordinal = binding["ordinal"]
        anchors = binding["anchors"]
        if anchors != sorted(set(anchors)) or len(anchors) > 64 or (historical and len(anchors) != 64):
            raise ValueError("Transition has duplicated or unexpected anchors")
        root = directory / "primary" / f'gpu{binding["physical_shard"]}' if historical else directory
        before_path = root / ("parent" if historical else "before") / f"{ordinal:03d}.json"
        after_path = root / ("child" if historical else "after") / f"{ordinal:03d}.json"
        result["source_paths"].extend((str(before_path), str(after_path)))
        missing = [str(p) for p in (before_path, after_path) if not p.exists()]
        if missing:
            result["missing"].append(dict(transition=transition, response_ordinal=ordinal,
                source_record_id=str(binding["record_id"]), source_index=binding["source_index"],
                paths=missing, reason="paired observations unavailable"))
            continue
        before, after = _read(before_path), _read(after_path)
        _validate_receipt(before, binding, "parent" if historical else f"event{event:03d}_before")
        _validate_receipt(after, binding, "child" if historical else f"event{event:03d}_after")
        original_id = str(binding["record_id"])
        identity = dict(transition=transition,
            record_id=json.dumps([transition, original_id], separators=(",", ":")),
            source_record_id=original_id, source_index=binding["source_index"], response_ordinal=ordinal)
        response = dict(identity, binding=binding, before=before, after=after, blocks=[], followers=[])
        for anchor, parent, child in zip(anchors, before["blocks"], after["blocks"], strict=True):
            block, followers = expanded_block(parent, child, response_ordinal=ordinal,
                record_id=identity["record_id"], anchor=anchor)
            response["blocks"].append(dict(block, **identity))
            response["followers"].extend(dict(row, **identity) for row in followers)
        forecast_path = directory / "before" / f"SCORING_{ordinal:03d}.json"
        if not historical and forecast_path.exists():
            response["saved_forecast"] = _read(forecast_path)
            result["source_paths"].append(str(forecast_path))
        result["responses"].append(response)
    return result


def load_transitions(historical_root, refresh_root, cumulative_root):
    """Read D_init, shared D4 and this cumulative trajectory's D5–D7 only.

    Missing observations remain visible; a caller decides which chronological
    comparisons remain supported. No model or checkpoint is opened.
    """
    roots = {"D0": Path(historical_root),
        "D4": Path(refresh_root) / "arms/BOOTSTRAP/events/event_004/diagnostics"}
    roots.update({f"D{event}": Path(cumulative_root) / f"arms/CUMULATIVE/events/event_{event:03d}/diagnostics"
                  for event in (5, 6, 7)})
    transitions = {name: _load_transition(roots[name], name) for name in TRANSITIONS}
    high_rows = 0
    saved_features_checked = 0
    max_feature_error = 0.0
    source_occurrences, index_occurrences = defaultdict(list), defaultdict(list)
    coverage = {}
    for name, data in transitions.items():
        blocks = [block for response in data["responses"] for block in response["blocks"]]
        followers = [row for response in data["responses"] for row in response["followers"]]
        coverage[name] = dict(responses=len(data["responses"]), blocks=len(blocks),
            roles=dict(Counter(row["role"] for row in blocks)), followers=len(followers),
            missing_pairs=len(data["missing"]))
        if name == "D0" and not data["missing"] and coverage[name]["roles"] != EXPECTED_COHORT:
            raise ValueError("Historical role coverage differs from the retained whole cohort")
        if name == "D0" and not data["missing"] and sum(row["role"] == "HIGH" for row in followers) != 2234:
            raise ValueError("Historical HIGH fitting cohort differs from its retained 2,234 rows")
        for response in data["responses"]:
            source_occurrences[response["source_record_id"]].append(name)
            index_occurrences[response["source_index"]].append(name)
            high = {(row["anchor"], row["position"]): row for row in response["followers"]
                    if row["role"] == "HIGH"}
            high_rows += len(high)
            if "saved_forecast" not in response:
                continue
            saved = response["saved_forecast"]
            if (saved["record_id"] != response["source_record_id"]
                    or saved["response_ordinal"] != response["response_ordinal"]):
                raise ValueError("Saved HIGH forecast belongs to another response")
            forecasts = {(row["anchor"], row["position"]): row for row in saved["followers"]}
            if len(forecasts) != len(saved["followers"]) or set(forecasts) != set(high):
                raise ValueError("Expanded reconstruction changed saved HIGH follower identities")
            for key, row in high.items():
                new, old = np.asarray(row["features"]), np.asarray(forecasts[key]["features"])
                error = float(np.abs(new - old).max())
                max_feature_error = max(max_feature_error, error)
                if not np.allclose(new, old, rtol=FEATURE_RTOL, atol=FEATURE_ATOL):
                    raise ValueError("Reconstructed HIGH features disagree with saved production features")
                saved_features_checked += 1
    checks = dict(status="passed", coverage=coverage,
        original_HIGH_rows_checked=high_rows, saved_HIGH_vectors_checked=saved_features_checked,
        maximum_saved_HIGH_feature_error=max_feature_error,
        feature_tolerance=dict(rtol=FEATURE_RTOL, atol=FEATURE_ATOL),
        source_index_ranges={name: [128, 255] if name == "D0" else
            [(int(name[1:]) - 1) * 128, int(name[1:]) * 128 - 1] for name in TRANSITIONS},
        repeated_sources={key: value for key, value in source_occurrences.items() if len(value) > 1},
        repeated_source_indices={str(key): value for key, value in index_occurrences.items() if len(value) > 1},
        feature_arithmetic="Original raw scalar definitions; prediction._features applies log1p once. "
            "Saved FP32 support values reduce in FP64 for scalar features; serving-style scores are replayed separately in FP32.")
    return transitions, checks
