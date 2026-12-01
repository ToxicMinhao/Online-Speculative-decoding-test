# Common-score pilot: final compliance review checklist

Execution under review: `c6f86a65f59f103a7dfa948de6b6c59cbcca24af`.
Review scope: local, read-only source inspection against `HANDOFF.md`, while the parent reports E5 running. No remote operation, model call, source modification or new optimizer update occurred in this review.

Provenance: a separate shared-context agent reviewed the root lifecycle, objective and reporting integration. This agent authored the CPU replay and inherited joint-history implementation, so those portions are self-review. This is not an independent native-model replication. Final execution claims remain pending raw-record audits.

## Source checks

| Requirement | Review finding | Final evidence to check |
|---|---|---|
| One common score, no HIGH override/floor/refinement | `common_pool_coefficients` uses only beta/u/B/Q. The reducer subtracts native LOW/HIGH coefficients for every B>0. Equal/zero mixed pools and Q_L=0 do not invoke the old fallback. | Original-forward allocation arrays satisfy budget/bounds/score monotonicity; native derivative evidence retained. |
| Correct actual-loss integration | Six inherited moments; Q/masks/scores detached, four loss-weighted moments differentiable; same coefficient on BF16 FKL and FP32 PAIR. C remains unchanged and response denominator is applied once. Scalar-zero corrections retain the graph. | No nonfinite or validity failures; 512 response observations and 256 Adam applications. |
| Preserved historical arms | Only COMMON_SCORE appears in training phases. CURRENT E6 is resolved from retained PR73 root; serving checks the sealed explicit endpoint map. No CURRENT/JOINT retraining. | CURRENT export identity and fresh deterministic call context; old artifacts and new E6 recovery/export preserved. |
| Authentic E4 warm origin | Original PR70 state/export/config/contract checked before adding candidate metadata; weights, Adam, counters and RNG restored at512/1024. Horizon7424 is retained. | RESUME_CHECK, startup cleanup, final own-state/export validation, no pending accumulation. |
| Causal J5/J6/J7 provenance | Exact retained PR73 J5 plus D_init+D4 seed. Only candidate D5/D6 labels append. Fresh predictor object installed at boundary. E6 checkpoint metadata stores deployed model, later publication is recovery-only. | J5 seed9817/4043/192; PREDICTOR_EVENTS, history cohorts/identities, deployed and next versions; J7 never used for training. |
| Same-feature predictor shadows | CURRENT P5/P6 are read from retained PR73 STATE files, not dummy new CURRENT runs. Forecasts precede postlabels; LOW constant uses completed past LOW history. | Saved features/probabilities joined exactly to candidate outcomes, original64 selections and native anchors. |
| Scheduled native first-update observation | Selected k_proj matrix at response_mean_pre_clip; evidence saved before comparison. Missing/mismatched historical conditions produce disclosed unavailable comparison, no baseline update. | FIRST_UPDATE_PROBE plus private matrix tensors; identities/anchors/RNG/before-state agreement before interpreting differences. |
| Five-view CPU replay | Before-E5 observations only; BETA/CURRENT/JOINT_GATED/JOINT_SOFT/COMMON_SCORE, no fitting/checkpoint load/model work. | REPLAY.json, CURRENT parity, exact shared observations, all eight tables, actual CPU cost. |
| Two-event execution budget | Single candidate E5/E6,256feedback/teacher,512presentations,256Adam,at most256diagnostic response forwards. Disposable startup separately2F/2B/0Adam. | WORK_ACCOUNTING, phase ledgers, failed/unknown work if any, final768/1536. |
| Fresh paired serving |128requests,3repeats,12activations,768scores+24warmups; retainedCURRENT/newCOMMON only; quiet second card and inherited canonical verification. | Raw validity, exact tokens/termination, repeat counts, loading/activation records, quiet-window receipts. |

## Required publication coverage

- CPU replay: rolewise score zero fractions, quantiles and beta-weighted spread; ratio quantiles; complete budgets; all pairwise half-L1 movements and signed HIGH/LOW changes; singleton/equal-score prevalence; LOW/HIGH crossovers. Present in `cpu_replay/*.csv`.
- Production mechanism: full-pool observations, movement against beta/native K+/JOINT_GATED/JOINT_SOFT, role coefficient distributions, score spread/zero fractions and pooled budget. Present in `ALLOCATION_SUMMARY.json`, `ALLOCATION_ACTIVITY.csv` and original-forward private rows. Chunk recomputation is not counted as another presentation.
- Learning and predictors: eventwise HIGH/LOW/NO_ERROR prefix gains, useful repairs, lost prefixes, forecasts, cohorts, fitted versions and fit costs. Present in PREFIX_OUTCOMES, PREDICTIVE_METRICS, FORECAST_FOLLOWERS/RESPONSES, LOW_RELIABILITY, PREDICTOR_EVENTS and history/model publications.
- Serving: request means and all repeats; calls, wins/regressions/ties, gross/net calls; request/native/cache/residual time; native versus stop-clipped acceptance and committed progress. Shared10000paired draws/PCG64seed20261201; point+0.1% tolerance reported separately from uncertainty. Present in serving JSON/CSV tables and assessment.
- Forecast intervals: hierarchical response/block/follower weighting,2000whole-response draws and pooled event strata, past-LOW constant and same-candidate-outcome HIGH shadows. No forecast success treated as serving proof.
- Costs/provenance: collection, teacher preparation, training, diagnostics, CPU fit, persistence, startup/loading/activation and memory; historical CURRENT costs labelled historical; execution commit, source roots, sealed endpoint mapping, panel/settings and work counts. Present in COSTS, RUN, ENDPOINTS and accounting files.
- Interpretation: one two-event reused development trajectory. CURRENT comparison changes predictor cohort and allocation; same-score replay isolates arithmetic. No historical-vs-fresh latency claim, equivalence claim, full-run/cross-domain generalization, tuning or automatic promotion.

## Finalization cautions

1. The current Markdown template names J6/J7 unconditionally, although inherited history supports skipped fits. Check actual refresh receipts; if a fit skips, update only the report narrative to name the retained deployed version. The version/cohort tables already preserve the actual status.
2. Production `low_over_high_ratio_crossover` uses strict saved-FP32 `>`; CPU CROSSOVERS uses the inherited coefficient tolerance. Disclose that distinction, or add a separate tolerance-qualified count from retained arrays during final CPU reporting. This does not change training or the allocator.
3. Close the native evidence rows above only after retrieval/audit. The current source review identifies no blocker and does not certify uncompleted GPU work.
