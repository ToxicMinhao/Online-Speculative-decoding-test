"""Independent CPU reconstruction of PR75's prespecified endpoint statistics.

Only standard-library and NumPy code is used. No production reduction, summary,
bootstrap, model, or serving function is imported. Read all-repeat measurements,
validate their per-request reduction, then recompute paired whole-request CIs.
"""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import time

import numpy as np


ARMS = ("CURRENT", "COMMON_SCORE", "F", "OSD", "AREPO")
TIMES = ("request_latency_s", "native_generate_s", "cache_maintenance_s", "residual_s")
COUNTS = ("output_tokens", "verification_calls", "accepted_draft_tokens",
          "native_accepted_draft_tokens", "committed_progress")
ACCEPTANCE = {
    "native_accepted_per_call": "native_accepted_draft_tokens",
    "committed_per_call": "committed_progress",
    "stop_clipped_accepted_per_call": "accepted_draft_tokens",
}
SEED, DRAWS, REQUESTS = 20261202, 10000, 1024


def load_json(path):
    return json.loads(Path(path).read_text())


def load_csv(path):
    with Path(path).open(newline="") as stream:
        return list(csv.DictReader(stream))


def identity(path):
    path = Path(path)
    digest = sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(1 << 20), b""):
            digest.update(part)
    return {"path": str(path.resolve()), "bytes": path.stat().st_size, "sha256": digest.hexdigest()}


class Checks:
    def __init__(self):
        self.count = 0
        self.groups = Counter()
        self.failures = []
        self.maximum_absolute_numeric_error = 0.0

    def check(self, name, condition, detail=None):
        self.count += 1
        self.groups[name.split("/")[0]] += 1
        if not condition:
            self.failures.append({"check": name, "detail": detail})

    def number(self, name, actual, expected):
        if actual is None or expected is None:
            self.check(name, actual is expected, {"recomputed": actual, "reported": expected})
            return
        a, b = float(actual), float(expected)
        difference = abs(a - b)
        self.maximum_absolute_numeric_error = max(self.maximum_absolute_numeric_error, difference)
        # Serialization/reduction-rounding audit allowance, not an experiment
        # correctness tolerance or a statistical decision threshold.
        self.check(name, math.isfinite(a) and math.isfinite(b)
                   and math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-10),
                   {"recomputed": a, "reported": b, "absolute_difference": difference})


def sealed_order(inputs_path, per_request, checks):
    inputs = load_json(inputs_path)
    requests = inputs["evaluation_requests"]
    ids = [row["request_id"] for row in requests]
    checks.check("binding/panel_size_unique", len(ids) == len(set(ids)) == REQUESTS)
    ordinal_order = sorted(range(len(ids)), key=lambda index: ids[index])
    checks.check("binding/per_request_lexical_id_order", ordinal_order == [int(row["request_ordinal"]) for row in per_request])
    return ordinal_order


def expected_schedule():
    schedule = []
    for repeat in range(3):
        baselines = list(ARMS[2:])
        offset = repeat % len(baselines)
        baselines = baselines[offset:] + baselines[:offset]
        for group in range(4):
            pair = list(ARMS[:2]) if (repeat + group) % 2 == 0 else list(reversed(ARMS[:2]))
            units = [pair] + [[method] for method in baselines]
            rotation = (4 * repeat + group) % len(units)
            for unit in units[rotation:] + units[:rotation]:
                schedule.extend((repeat, group, method) for method in unit)
    return schedule


def reconstruct(report_dir, inputs_path, checks):
    all_rows = load_csv(report_dir / "ALL_REPEATS.csv")
    request_rows = load_csv(report_dir / "PER_REQUEST.csv")
    checks.check("accounting/scored_count", len(all_rows) == REQUESTS * 5 * 3)
    checks.check("accounting/per_request_rows", len(request_rows) == REQUESTS)
    order = sealed_order(inputs_path, request_rows, checks)
    by_request = defaultdict(dict)
    activations = defaultdict(list)
    for row in all_rows:
        ordinal, repeat, method = int(row["request_ordinal"]), int(row["repeat"]), row["method"]
        key = (ordinal, method)
        checks.check("rows/unique_repeat", repeat not in by_request[key])
        checks.check("rows/declared_identity", 0 <= ordinal < REQUESTS and repeat in (0, 1, 2) and method in ARMS)
        checks.check("rows/valid", row["valid_measurement"] == "True")
        converted = {key: float(row[key]) for key in TIMES}
        converted.update({key: int(row[key]) for key in COUNTS})
        converted["finish_reason"] = row["finish_reason"]
        checks.check("rows/time_finite", all(math.isfinite(converted[name]) for name in TIMES))
        checks.check("rows/time_nonnegative", all(converted[name] >= 0 for name in TIMES[:3])
                     and converted["request_latency_s"] > 0 and converted["native_generate_s"] > 0)
        checks.check("rows/generate_contained", converted["native_generate_s"] <= converted["request_latency_s"])
        residual = converted["request_latency_s"] - converted["native_generate_s"] - converted["cache_maintenance_s"]
        checks.number("rows/residual", residual, converted["residual_s"])
        checks.check("rows/count_nonnegative", all(converted[name] >= 0 for name in COUNTS))
        checks.check("rows/count_identity", converted["committed_progress"] == converted["output_tokens"] - 1
                     and converted["native_accepted_draft_tokens"] == converted["committed_progress"] - converted["verification_calls"]
                     and converted["accepted_draft_tokens"] <= converted["committed_progress"])
        checks.check("rows/termination", converted["finish_reason"] in ("eos", "length")
                     and 1 <= converted["output_tokens"] <= 2048
                     and (converted["finish_reason"] != "length" or converted["output_tokens"] == 2048))
        by_request[key][repeat] = converted
        activations[int(row["activation"])].append((repeat, int(row["group"]), method, ordinal))
    checks.check("accounting/all_request_arm_keys", set(by_request) == {(i, arm) for i in range(REQUESTS) for arm in ARMS})
    schedule = expected_schedule()
    checks.check("accounting/activations", set(activations) == set(range(60)))
    for index, slot in enumerate(schedule):
        actual = activations[index]
        checks.check("schedule/slot", all(row[:3] == slot for row in actual))
        checks.check("schedule/request_order", [row[3] for row in actual] == list(range(slot[1] * 256, (slot[1] + 1) * 256)))

    values = {arm: {field: [] for field in (*TIMES, *COUNTS)} for arm in ARMS}
    repeats = {arm: {field: [[], [], []] for field in TIMES} for arm in ARMS}
    terminations = {arm: Counter() for arm in ARMS}
    for output_row, ordinal in zip(request_rows, order, strict=True):
        output_outcomes = []
        for arm in ARMS:
            observations = by_request[ordinal, arm]
            checks.check("paired/three_distinct_repeats", set(observations) == {0, 1, 2})
            first = observations[0]
            for field in (*COUNTS, "finish_reason"):
                checks.check("paired/repeat_count_termination", all(observations[r][field] == first[field] for r in range(3)))
                expected = output_row[f"{arm}_{field}"]
                if field == "finish_reason":
                    checks.check("per_request/termination", first[field] == expected)
                else:
                    values[arm][field].append(float(first[field]))
                    checks.number("per_request/count", first[field], expected)
            terminations[arm][first["finish_reason"]] += 1
            output_outcomes.append((first["output_tokens"], first["finish_reason"]))
            for field in TIMES:
                three = [observations[r][field] for r in range(3)]
                mean = float(np.asarray(three, dtype=np.float64).mean())
                values[arm][field].append(mean)
                checks.number("per_request/mean", mean, output_row[f"{arm}_{field}"])
                for repeat, value in enumerate(three):
                    repeats[arm][field][repeat].append(value)
        checks.check("paired/arm_output_length_termination", len(set(output_outcomes)) == 1)
    return ({arm: {field: np.asarray(column, dtype=np.float64) for field, column in columns.items()}
             for arm, columns in values.items()}, repeats, terminations, order)


def interval(point, samples):
    if not math.isfinite(float(point)) or not np.isfinite(samples).all():
        return {"value": None, "ci95": None}
    return {"value": float(point), "ci95": np.quantile(samples, [.025, .975], method="linear").tolist()}


def recompute(values, repeats, terminations, order, checks):
    generator = np.random.Generator(np.random.PCG64(SEED))
    draws = generator.integers(0, REQUESTS, size=(DRAWS, REQUESTS))
    totals, sampled = {}, {}
    for arm in ARMS:
        arrays = values[arm]
        total = {field: float(column.sum()) for field, column in arrays.items()}
        samples = {field: np.empty(DRAWS, dtype=np.float64) for field in arrays}
        # Bound CPU peak memory; each row still sums the same resampled requests.
        for start in range(0, DRAWS, 200):
            indices = draws[start:start + 200]
            for field, column in arrays.items():
                samples[field][start:start + len(indices)] = column[indices].sum(axis=1)
        total["zero_call_requests"] = int(np.count_nonzero(arrays["verification_calls"] == 0))
        checks.check("acceptance/nonzero_calls", total["zero_call_requests"] == 0)
        for metric, field in ACCEPTANCE.items():
            total[metric] = total[field] / total["verification_calls"]
            samples[metric] = samples[field] / samples["verification_calls"]
        ratios = arrays["output_tokens"] / arrays["verification_calls"]
        total["adaflash_request_mean"] = float(ratios.mean())
        samples["adaflash_request_mean"] = np.empty(DRAWS)
        for start in range(0, DRAWS, 200):
            indices = draws[start:start + 200]
            samples["adaflash_request_mean"][start:start + len(indices)] = ratios[indices].mean(axis=1)
        total["repeat_totals"] = {field: [sum(row) for row in repeats[arm][field]] for field in TIMES}
        total["termination_counts"] = {name: terminations[arm][name] for name in ("eos", "length")}
        total["output_length"] = {"min": int(arrays["output_tokens"].min()), "max": int(arrays["output_tokens"].max()),
                                  "mean": float(arrays["output_tokens"].mean())}
        totals[arm], sampled[arm] = total, samples
    contrasts = {}
    pairs = [("COMMON_SCORE", "CURRENT")] + [(arm, baseline) for arm in ARMS[:2] for baseline in ARMS[2:]]
    for candidate, baseline in pairs:
        contrast = {"candidate": candidate, "baseline": baseline}
        for field in (*TIMES, "verification_calls", "output_tokens"):
            name = ("verification_call_reduction_pct" if field == "verification_calls" else
                    "output_tokens_change_pct" if field == "output_tokens" else field + "_degradation_pct")
            sign = -1 if field == "verification_calls" else 1
            point = sign * 100 * (totals[candidate][field] / totals[baseline][field] - 1)
            sample = sign * 100 * (sampled[candidate][field] / sampled[baseline][field] - 1)
            contrast[name] = interval(point, sample)
        for field in (*ACCEPTANCE, "adaflash_request_mean"):
            contrast[field + "_difference"] = interval(totals[candidate][field] - totals[baseline][field],
                                                       sampled[candidate][field] - sampled[baseline][field])
        calls_saved = values[baseline]["verification_calls"] - values[candidate]["verification_calls"]
        contrast.update(wins=int((calls_saved > 0).sum()), regressions=int((calls_saved < 0).sum()),
                        ties=int((calls_saved == 0).sum()), gross_calls_saved=int(calls_saved[calls_saved > 0].sum()),
                        gross_calls_added=int(-calls_saved[calls_saved < 0].sum()), net_calls_saved=int(calls_saved.sum()))
        contrast["time_request_outcomes"] = {field: {
            "wins": int((values[candidate][field] < values[baseline][field]).sum()),
            "regressions": int((values[candidate][field] > values[baseline][field]).sum()),
            "ties": int((values[candidate][field] == values[baseline][field]).sum())} for field in TIMES}
        contrasts[candidate + "_vs_" + baseline] = contrast
    return {"totals": totals, "contrasts": contrasts,
            "bootstrap": {"seed": SEED, "draws": DRAWS, "generator": "PCG64", "unit": "paired whole request",
                          "request_ordinal_order": order, "shared_across_metrics": True,
                          "draw_sha256": sha256(draws.astype("<i8", copy=False).tobytes()).hexdigest(),
                          "percentiles": "linear 2.5/97.5; repeats averaged within request"}}


def compare_tree(checks, name, actual, reported):
    if isinstance(actual, dict):
        for key, value in actual.items():
            checks.check(name + "/key", key in reported, key)
            if key in reported:
                compare_tree(checks, name + "/" + key, value, reported[key])
    elif isinstance(actual, list):
        checks.check(name + "/length", len(actual) == len(reported))
        for index, (a, b) in enumerate(zip(actual, reported)):
            compare_tree(checks, name + f"/{index}", a, b)
    elif isinstance(actual, (int, float)) and not isinstance(actual, bool):
        checks.number(name, actual, reported)
    else:
        checks.check(name, actual == reported, {"recomputed": actual, "reported": reported})


def audit(report_dir, inputs_path, authentication):
    started = time.perf_counter()
    checks = Checks()
    authentication = Path(authentication)
    authenticated = load_json(authentication)
    manifest_path = authentication.parent / authenticated["remote_manifest"]
    manifest = load_json(manifest_path)
    checks.check("authentication/passed_receipt", authenticated["status"] == "passed" and not authenticated["failures"])
    checks.check("authentication/manifest_hash", identity(manifest_path)["sha256"] == authenticated["source_manifest_sha256"])
    expected_files = {row["path"]: row for row in manifest["files"]}
    source_summary_path = report_dir.parent / "evaluation/SUMMARY.json"
    files = [report_dir / name for name in ("ALL_REPEATS.csv", "PER_REQUEST.csv", "CONTRASTS.csv", "ENDPOINT_SUMMARY.csv",
        "REPEAT_TOTALS.csv", "SERVING_SUMMARY.json", "ASSESSMENT.json")]
    files.extend((Path(inputs_path), source_summary_path))
    for path in files:
        relative = str(path.relative_to(report_dir.parent))
        actual, expected = identity(path), expected_files[relative]
        checks.check("authentication/file", actual["sha256"] == expected["sha256"] and actual["bytes"] == expected["bytes"], relative)
    if checks.failures:
        raise ValueError("Statistical source authentication failed: " + json.dumps(checks.failures))
    values, repeats, terminations, order = reconstruct(report_dir, inputs_path, checks)
    result = recompute(values, repeats, terminations, order, checks)
    summary = load_json(report_dir / "SERVING_SUMMARY.json")
    source_summary = load_json(source_summary_path)
    request_ids = [row["request_id"] for row in load_json(inputs_path)["evaluation_requests"]]
    checks.check("binding/raw_bootstrap_input_order", source_summary["bootstrap"]["input_order"] == [request_ids[i] for i in order])
    compare_tree(checks, "summary/totals", result["totals"], summary["totals"])
    compare_tree(checks, "summary/contrasts", result["contrasts"], summary["contrasts"])
    for key in ("seed", "draws", "generator", "unit", "shared_across_metrics", "draw_sha256"):
        checks.check("bootstrap/" + key, result["bootstrap"][key] == summary["bootstrap"][key])
    contrast_rows = load_csv(report_dir / "CONTRASTS.csv")
    checks.check("tables/70_contrast_intervals", len(contrast_rows) == 70)
    seen = set()
    for row in contrast_rows:
        key = row["contrast"], row["metric"]
        checks.check("tables/contrast_unique", key not in seen)
        seen.add(key)
        expected = result["contrasts"][key[0]][key[1]]
        checks.number("tables/contrast_point", expected["value"], row["value"])
        for name, value in zip(("ci95_low", "ci95_high"), expected["ci95"], strict=True):
            checks.number("tables/contrast_interval", value, row[name])
    for row in load_csv(report_dir / "ENDPOINT_SUMMARY.csv"):
        for name, value in row.items():
            if name != "arm":
                checks.number("tables/endpoint", result["totals"][row["arm"]][name], value)
    for row in load_csv(report_dir / "REPEAT_TOTALS.csv"):
        for field in TIMES:
            checks.number("tables/repeat_totals", result["totals"][row["arm"]]["repeat_totals"][field][int(row["repeat"])], row[field])
    primary = result["contrasts"]["COMMON_SCORE_vs_CURRENT"]["request_latency_s_degradation_pct"]
    result["decision"] = {
        "recommendation": "Retain COMMON_SCORE" if primary["value"] <= .1 else "Retain CURRENT",
        "observed_degradation_pct": primary["value"], "threshold_pct": .1,
        "observed_within_tolerance": primary["value"] <= .1,
        "degradation_bound_supported": primary["ci95"][1] <= .1,
        "faster_serving_supported": primary["ci95"][1] < 0,
    }
    compare_tree(checks, "decision", result["decision"], summary["assessment"])
    compare_tree(checks, "assessment_file", result["decision"], load_json(report_dir / "ASSESSMENT.json"))
    # These are descriptions of the already prespecified groups, not additional
    # tests, subgroup selection, or a replacement for the primary pooled result.
    result["primary_group_and_repeat_points"] = []
    indices = np.asarray(order)
    for group in range(4):
        chosen = indices // 256 == group
        left, right = values["COMMON_SCORE"], values["CURRENT"]
        result["primary_group_and_repeat_points"].append({"group": group,
            "request_latency_degradation_pct": 100 * (left["request_latency_s"][chosen].sum() / right["request_latency_s"][chosen].sum() - 1),
            "verification_call_reduction_pct": 100 * (1 - left["verification_calls"][chosen].sum() / right["verification_calls"][chosen].sum())})
    result["primary_repeat_degradation_pct"] = [100 * (result["totals"]["COMMON_SCORE"]["repeat_totals"]["request_latency_s"][i]
        / result["totals"]["CURRENT"]["repeat_totals"]["request_latency_s"][i] - 1) for i in range(3)]
    files.extend((authentication, manifest_path))
    result.update(status="passed" if not checks.failures else "failed", verification="independently recomputed from authenticated retained tables",
                  checks=checks.count, check_groups=dict(checks.groups), failures=checks.failures,
                  maximum_absolute_numeric_difference=checks.maximum_absolute_numeric_error,
                  numeric_comparison_allowance={"relative": 1e-12, "absolute": 1e-10, "scope": "CPU arithmetic/serialization audit only"},
                  input_files=[identity(path) for path in files], code=identity(__file__), seconds=time.perf_counter() - started,
                  limits=["Intervals resample requests for these fixed endpoints, not training seeds or online trajectories.",
                          "Two trained arms used own feedback; comparison combines predictor cohort, allocation and their subsequent trajectories.",
                          "70 reported intervals are descriptive and unadjusted; the primary latency contrast and point rule were prespecified.",
                          "No model execution, native-output revalidation, or independent server timing was performed by this statistics audit.",
                          "A point pass at +0.1% is neither equivalence nor demonstrated faster serving."])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--authentication", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result = audit(args.report, args.inputs, args.authentication)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: result[key] for key in ("status", "checks", "failures", "decision", "seconds")}, indent=2))
    return int(bool(result["failures"]))


if __name__ == "__main__":
    raise SystemExit(main())
