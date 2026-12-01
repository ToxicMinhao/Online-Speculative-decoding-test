# COMMON_SCORE forecast and matched-prefix audit

`forecast_prefix_audit.py` is a separate CPU calculation from retained compact JSON/CSV rows. It imports no production experiment code and performs no model work. It reuses the previous standalone audit's independently written arithmetic with an explicit candidate-only loop and an external CURRENT shadow-model root.

Independence is limited: the checker and production report have the same author and shared context. This is separate arithmetic verification, not independent researcher review or native-model replication. Serving statistics, work budgets and coefficient factorization are checked by the other audit.

The checker reconstructs native matching-prefix lengths, original HIGH/LOW roles, useful repairs, lost prefixes and reachability targets from token IDs. It verifies that forecast rows preceded labels, probabilities/features were preserved during the join, the LOW constant uses past labels only, and retained CURRENT P5/P6 shadows are evaluated on the candidate's same features/outcomes. Forecast losses use equal eligible-response, then block, then follower means; intervals use 2,000 PCG64 seed-20261201 whole-response draws, event-stratified when pooled. D5/D6 source identities must be disjoint.

Retrieve 396 unique compact files, preserving their paths:

- New-root `arms/COMMON_SCORE/events/event_005/` and `event_006/`: `STATE.json`, `TRANSITION.json`, `PREDICTOR_PUBLICATION.json`, and `diagnostics/BINDINGS.json`.
- Under each event: all 64 `diagnostics/before/NNN.json`, 64 `diagnostics/after/NNN.json`, and 64 `diagnostics/before/SCORING_NNN.json` files.
- Reference-root `arms/CURRENT/events/event_005/STATE.json` and `event_006/STATE.json`.
- New-root `report/PREDICTIVE_METRICS.csv` and `report/PREFIX_OUTCOMES.csv`.

No weights, optimizer states, teacher tensors or response text are required. Run:

```bash
/home/minhao2/.venvs/dflash-specforge/bin/python \
  /home/minhao2/EAGLE_SPEC/research/dflash_adapt_common_score_20261201/forecast_prefix_audit.py \
  --root /absolute/path/to/new/pilot_001 \
  --reference-root /absolute/path/to/retained/pr73/pilot_001 \
  --output /absolute/path/to/forecast_prefix_audit_001
```

`--report` optionally overrides the new-root report directory. Outputs are `AUDIT.json`, `RECOMPUTED_PREFIX_OUTCOMES.csv`, `RECOMPUTED_PREDICTIVE_METRICS.csv`, and `RECOMPUTED_FORECAST_RESPONSES.csv`. Failures and source file hashes are saved before nonzero exit. Count/identity comparisons are exact; CPU report arithmetic uses 5e-12 relative/absolute tolerance and predictor reconstruction retains PR72's 2e-6 relative / 2e-7 absolute tolerance. These are CPU arithmetic checks, not new GPU qualification tolerances.

Two new CPU integration tests pass, including a complete candidate-only fixture with closed-form forecast results and a deliberately altered external CURRENT shadow. The seven earlier arithmetic/boundary tests remain in the prior audit's test module. No scientific result is asserted before checking actual artifacts.
