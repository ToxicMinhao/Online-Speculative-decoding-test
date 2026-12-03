"""Independently reproduce all PR75 prospective response-level intervals.

Input response losses already contain the declared equal-block/equal-follower
within-response reduction. This audit reconstructs equal-response means and
whole-source-response event-stratified bootstraps, without production helpers.
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

import numpy as np

from audit_statistics import Checks, identity, load_csv, load_json


SEED, DRAWS = 20261201, 2000
COHORTS = (("CURRENT", "HIGH"), ("COMMON_SCORE", "HIGH"), ("COMMON_SCORE", "LOW"))
NUMERIC_FIELDS = ("prevalence", "joint_log_loss", "joint_brier", "reference_log_loss", "reference_brier")


def summarize(rows, arm, role, transition, checks):
    indices = [row["source_index"] for row in rows]
    # This retained campaign contains disjoint sources within every arm/role.
    # No repeated-source cluster is silently treated as independent.
    checks.check("source_clusters/unique", len(indices) == len(set(indices)), [arm, role, transition])
    grouped = defaultdict(list)
    for ordinal, row in enumerate(rows):
        grouped[row["transition"]].append(ordinal)
    generator = np.random.Generator(np.random.PCG64(SEED))
    bootstrap = {metric: np.zeros(DRAWS, dtype=np.float64) for metric in ("log_loss", "brier")}
    deltas = {metric: np.asarray([row["reference_" + metric] - row["joint_" + metric] for row in rows])
              for metric in bootstrap}
    # Lexical D-event ordering is the source helper's tuple-membership ordering.
    # Within each event preserve the authenticated table's lexical-record order.
    for event in sorted(grouped):
        positions = grouped[event]
        sampled = generator.integers(0, len(positions), size=(DRAWS, len(positions)))
        for metric in bootstrap:
            bootstrap[metric] += deltas[metric][positions][sampled].sum(axis=1)
    reference = "FROZEN_P0" if arm == "CURRENT" else "CURRENT" if role == "HIGH" else "PAST_LOW_CONSTANT"
    results = []
    for metric in bootstrap:
        lower, upper = np.quantile(bootstrap[metric] / len(rows), [.025, .975], method="linear")
        results.append({"arm": arm, "role": role, "transition": transition, "reference": reference,
            "metric": metric, "status": "complete", "eligible_responses": len(rows),
            "independent_requests": len(set(indices)), "repeated_response_occurrences": len(rows) - len(set(indices)),
            "eligible_blocks": sum(row["blocks"] for row in rows), "eligible_followers": sum(row["followers"] for row in rows),
            "target_prevalence": float(np.asarray([row["prevalence"] for row in rows]).mean()),
            "reference_loss": float(np.asarray([row["reference_" + metric] for row in rows]).mean()),
            "joint_loss": float(np.asarray([row["joint_" + metric] for row in rows]).mean()),
            "improvement": float(deltas[metric].mean()), "ci95_low": float(lower), "ci95_high": float(upper),
            "bootstrap_draws": DRAWS, "bootstrap_seed": SEED,
            "bootstrap_unit": "whole source request; event-membership strata",
            "weighting": "equal eligible response, then block, then follower",
            "interval_scope": "conditional on retained trajectory and fitted models; no refits"})
    return results


def audit(report, authentication):
    started = time.perf_counter()
    checks = Checks()
    receipt = load_json(authentication)
    manifest_path = authentication.parent / receipt["remote_manifest"]
    manifest = load_json(manifest_path)
    checks.check("authentication/receipt", receipt["status"] == "passed" and not receipt["failures"])
    checks.check("authentication/manifest", identity(manifest_path)["sha256"] == receipt["source_manifest_sha256"])
    expected = {row["path"]: row for row in manifest["files"]}
    files = [report / name for name in ("FORECAST_RESPONSES.csv", "PREDICTIVE_METRICS.csv")]
    for path in files:
        actual, source = identity(path), expected["report/" + path.name]
        checks.check("authentication/file", actual["sha256"] == source["sha256"] and actual["bytes"] == source["bytes"], path.name)
    if checks.failures:
        raise ValueError("Forecast tables failed authentication.")
    response_rows = load_csv(files[0])
    published_rows = load_csv(files[1])
    checks.check("budget/forecast_rows", len(response_rows) == 9821)
    checks.check("budget/predictive_metrics", len(published_rows) == 318)
    groups = defaultdict(list)
    prevalence_rounding = []
    for raw in response_rows:
        row = {**raw, **{key: float(raw[key]) for key in NUMERIC_FIELDS},
               **{key: int(raw[key]) for key in ("source_index", "followers", "blocks")}}
        event = int(row["transition"][1:])
        checks.check("rows/known_cohort", (row["arm"], row["role"]) in COHORTS)
        checks.check("rows/source_in_event", 7 <= event <= 58 and (event - 1) * 128 <= row["source_index"] < event * 128)
        # Normalized FP64 weighted means can exceed one by up to two ULPs.
        # Preserve these input values; do not clip them or alter any estimator.
        checks.check("rows/valid_loss", all(np.isfinite(row[key]) and row[key] >= 0 for key in NUMERIC_FIELDS)
                     and row["prevalence"] <= 1 + 2 * np.finfo(np.float64).eps
                     and row["blocks"] > 0 and row["followers"] >= row["blocks"])
        if row["prevalence"] > 1:
            prevalence_rounding.append({key: row[key] for key in ("arm", "role", "transition", "source_index", "prevalence")})
        groups[row["arm"], row["role"]].append(row)
    results = []
    for (arm, role), rows in groups.items():
        events = {row["transition"] for row in rows}
        checks.check("events/all_52", events == {f"D{event}" for event in range(7, 59)})
        for transition in sorted(events) + ["POOLED"]:
            selected = rows if transition == "POOLED" else [row for row in rows if row["transition"] == transition]
            results.extend(summarize(selected, arm, role, transition, checks))
    key = lambda row: (row["arm"], row["role"], row["transition"], row["metric"])
    actual = {key(row): row for row in results}
    checks.check("metrics/unique_recomputed", len(actual) == len(results) == 318)
    checks.check("metrics/unique_published", len({key(row) for row in published_rows}) == len(published_rows))
    for row in published_rows:
        recomputed = actual[key(row)]
        for field, value in recomputed.items():
            if isinstance(value, (int, float)):
                checks.number("metrics/" + field, value, row[field])
            else:
                checks.check("metrics/" + field, value == row[field])
    return {"status": "passed" if not checks.failures else "failed", "checks": checks.count,
            "check_groups": dict(checks.groups), "failures": checks.failures,
            "maximum_absolute_numeric_difference": checks.maximum_absolute_numeric_error,
            "intervals_checked": len(results), "pooled_intervals_checked": 6,
            "response_occurrences": len(response_rows), "pooled": [row for row in results if row["transition"] == "POOLED"],
            "prevalence_rounding": {"count": len(prevalence_rounding), "boundary_allowance": float(2 * np.finfo(np.float64).eps),
                                    "maximum_excess": max((row["prevalence"] - 1 for row in prevalence_rounding), default=0),
                                    "values_changed": False, "rows": prevalence_rounding},
            "metrics": results, "input_files": [identity(path) for path in (*files, authentication, manifest_path)],
            "code": identity(__file__), "seconds": time.perf_counter() - started,
            "scope": "Recomputed every event and pooled point/CI from authenticated per-response losses, without importing production summary/bootstrap code.",
            "limitations": ["Within-response block/follower weighting is already embodied in the input loss rows; it is not reconstructed from raw follower predictions in this audit.",
                            "Source indices are unique per arm/role, so event-membership strata reduce to disjoint events. Rows preserve the exported lexical-record order within each event.",
                            "Positive forecast improvement is conditional on each arm's own realized trajectory and the specified reference forecasts; it does not demonstrate COMMON_SCORE endpoint improvement over CURRENT.",
                            "These 318 intervals are descriptive and unadjusted, with no predictor refitting or training-seed uncertainty in bootstrap draws."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--authentication", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result = audit(args.report, args.authentication)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: result[key] for key in ("status", "checks", "intervals_checked", "maximum_absolute_numeric_difference", "failures", "seconds")}, indent=2))
    return int(bool(result["failures"]))


if __name__ == "__main__":
    raise SystemExit(main())
