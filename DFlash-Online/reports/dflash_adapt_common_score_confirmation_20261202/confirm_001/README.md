# PR75 final continuation evidence

## Material Passport

- Mode: ARS experiment-agent validation/publication of completed native execution.
- Scientific execution commit: `d5f30ef8397ce4a05c03a8c9001977a665ccbde5`.
- Starting publication: PR74 `7e607c6b232ea729bdf46f544de4760ae3c70579`.
- Experiment: two own E6-to-E58 continuations; one fixed fresh 1,024-request OpenCode endpoint comparison.
- Verification scope: retained-evidence audit and CPU statistical reproduction, not a new training replication.
- Completion does not authorize E59, tuning, new arms, or changes to Graduate.

Start with [REPORT.md](REPORT.md), [CONFIDENCE_INTERVALS.md](CONFIDENCE_INTERVALS.md), and [AUDIT.md](AUDIT.md).

## Records

[EXECUTION_CONFIG.yaml](EXECUTION_CONFIG.yaml) preserves the actual sealed learning settings. [RUN.json](RUN.json) binds the exact source, actual commands, both E6 parents, immutable configuration and original training manifest, sealed input-only evaluation selection, baseline provenance and endpoint identities. [ENDPOINTS.json](ENDPOINTS.json) locates CURRENT58/COMMON_SCORE58 recoveries and serving exports plus the retained F/OSD/AREPO checkpoints. The complete private histories remain alongside each final `PREDICTOR_PUBLICATION.json`; public `HISTORY_*` files are cohort summaries, not substitutes for those histories.

[EVENT_SUMMARY.csv](EVENT_SUMMARY.csv), [PREDICTOR_EVENTS.csv](PREDICTOR_EVENTS.csv), [PREDICTIVE_METRICS.csv](PREDICTIVE_METRICS.csv), [FORECAST_RESPONSES.csv](FORECAST_RESPONSES.csv), [PREFIX_OUTCOMES.csv](PREFIX_OUTCOMES.csv) and [ALLOCATION_ACTIVITY.csv](ALLOCATION_ACTIVITY.csv) expose event/predictor/response-level accounting. `predictors/` contains the actual compact published coefficient/scaler models.

[WORK_ACCOUNTING.json](WORK_ACCOUNTING.json) separates the new work from inherited events and compiler startup. [COSTS.json](COSTS.json) contains nested event and activation timing; do not sum overlapping timers. The final audit separately records the finalized supervisor clock and post-completion transfer/audit work.

## Execution locations and commands

The immutable A800 source is `/data/sources/minhao/adapt_common_score_confirmation_source_20261202_001/DFlash-Online`. The native run is `/data/sources/minhao/runs/dflash_adapt_common_score_confirmation_20261202/confirm_001`. Its sealed `PLAN.json`, `ADAPT.yaml`, `EVALUATION_INPUTS.json`, `SERVING_SCHEDULE.json` and original training-input locator remain retained. No private prompt/output corpus, model weights or optimizer tensors are copied into this report directory.

The actual supervisor, arm, serving and report command records are preserved in RUN.json. From the pinned source with the approved A800 environment loaded, the completed-run report command is:

```bash
/data/conda_envs/minhao/dflash_specforge_20261022/bin/python -m experiments.adapt_common_score_confirmation.report --plan /data/sources/minhao/runs/dflash_adapt_common_score_confirmation_20261202/confirm_001/sealed/PLAN.json
```

That regenerates the native report, not the separate independent final-audit additions. Audits under `audit/` use only retained evidence and CPU arithmetic. Their source files and input identities are included for review. Native raw traces remain in the run's `evaluation/raw` and `canonicals/raw`; authenticated report and compact audit receipts are retained on Fenrir. The raw trace audit ran directly against retained A800 files on CPU, with per-file identities; no bulk raw-copy claim is made.

## Interpretation boundary

One seed, one warm continuation pair, one domain, and fixed endpoints. COMMON_SCORE changes both predictor cohort and allocation relative to CURRENT; own-feedback trajectories differ. Baseline gains measure the complete method, not an isolated COMMON_SCORE contribution. AREPO is the AdaFlash loss implementation under the same serving framework. Predictor fitting is outside serving. The point-estimate retention rule is separate from demonstrating superiority, equivalence, or the +0.1% uncertainty bound.
