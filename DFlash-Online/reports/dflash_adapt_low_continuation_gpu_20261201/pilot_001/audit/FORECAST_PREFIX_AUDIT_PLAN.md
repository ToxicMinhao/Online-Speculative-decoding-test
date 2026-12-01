# Forecast and prefix audit

The separate CPU checker is `forecast_prefix_audit.py`. It imports only the Python standard library and NumPy. It does not import the experiment implementation, run a model, open a checkpoint, or touch A800. Serving confidence intervals, work budgets, and native-state receipts belong to the separate root audit.

This is an independent arithmetic implementation **with shared context and the same author as the production report**. It is not an independent researcher review, an independent native-model replication, or a new experiment.

The checker reconstructs matched prefix lengths, HIGH/LOW roles, repair identities, prefix losses, and follower-reachability labels directly from retained before/after token IDs. It compares those values with `TRANSITION.json` and the published prefix table. It separately checks the saved pre-event forecasts, verifies that targets were not present in them, recomputes JOINT and CURRENT-shadow probabilities from the event-deployed models, and checks the past-only LOW constant from cumulative history. HIGH comparisons use only JOINT outcomes; CURRENT's own outcome trajectory is descriptive.

Prediction losses use explicit follower means within a block, block means within a response, and equal eligible-response means. Intervals use 2,000 PCG64 seed-20261201 whole-response draws, stratified by event for the pooled comparison. Bootstrap multiplicity is retained. The event source IDs and indices must be disjoint; a violation is reported rather than silently applying this simplified disjoint-event calculation.

Integer identities, cohorts, labels and prefix counts are exact comparisons. CPU report reductions use 5e-12 relative/absolute arithmetic comparison tolerance; this does not replace a GPU qualification gate. Recalculated FP32 predictor probabilities use the inherited PR72 2e-6 relative / 2e-7 absolute comparison. Every failure and the hashes of read evidence are written to `AUDIT.json` before a nonzero exit.

## Retrieval

From the final run, preserve directory structure and retrieve the following for both arms (`CURRENT`, `JOINT_SOFT`) and both event directories (`event_005`, `event_006`):

- `STATE.json`
- `TRANSITION.json`
- `PREDICTOR_PUBLICATION.json`
- `diagnostics/BINDINGS.json`
- `diagnostics/before/000.json` through `063.json`
- `diagnostics/after/000.json` through `063.json`

For JOINT_SOFT only, also retrieve `diagnostics/before/SCORING_000.json` through `SCORING_063.json` for each event. Retrieve `report/PREDICTIVE_METRICS.csv` and `report/PREFIX_OUTCOMES.csv`. These are 658 unique compact JSON/CSV files. No model/optimizer tensors or teacher features are needed.

## Run

```bash
/home/minhao2/.venvs/dflash-specforge/bin/python \
  /home/minhao2/EAGLE_SPEC/research/dflash_adapt_low_continuation_gpu_20261201/forecast_prefix_audit.py \
  --root /absolute/path/to/retrieved/pilot_001 \
  --output /absolute/path/to/forecast_prefix_audit_001
```

If the report files were copied elsewhere, pass `--report /absolute/path/to/report`.

Outputs are `AUDIT.json`, `RECOMPUTED_PREFIX_OUTCOMES.csv`, `RECOMPUTED_PREDICTIVE_METRICS.csv`, and `RECOMPUTED_FORECAST_RESPONSES.csv`. Interpret confidence intervals as conditional on the two retained trajectories and fitted predictors. Descriptive role outcomes do not establish allocation causality. The checker makes no serving or training-inclusive speedup claim.

Seven focused CPU tests pass, including a four-event native-shaped fixture with closed-form expected prediction losses/intervals, unequal follower/block weights, whole-response bootstrap multiplicity, pre-event-only constants, prefix boundaries, native argmax tie semantics, and durable failure records. The first test run had one test-only assertion requiring more than 20,000 checks; the fixture actually generated 14,854 checks. That arbitrary threshold was corrected to 10,000. No experiment or GPU work was involved.
