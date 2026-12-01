# Graded LOW-continuation GPU pilot

**Keep current cumulative ADAPT.**

For this comparison, JOINT_SOFT did not demonstrate a serving improvement. Its request-time point estimate exceeds the prespecified +0.1% tolerance, and it requires 14 additional verification calls. Both intervals include zero: this is a decision to keep CURRENT under the pilot rule, not proof that JOINT_SOFT is reliably slower or that the two methods are equivalent. No recommendation about cumulative ADAPT versus the earlier frozen predictor follows from this two-arm comparison.

## Material Passport

Experiment-agent run/validate; execution COMPLETED and interpretation ANALYZED. Execution commit `74cf551b1616176d0339dd0a223875fde9abf49b`; source PR72 `6ce5560`. Stage 1/project None and Graduate unchanged.

Both arms restored the same complete E4 state (512 updates / 1,024 presentations), then ran their own E5 and E6 feedback trajectories. CURRENT retained HIGH-only cumulative ADAPT; JOINT_SOFT used the fixed PR72 joint predictor and graded LOW allocation. The final E6 states each have 768 updates / 1,536 presentations. No E7 training or hyperparameter tuning occurred.

## Fresh paired serving

| Metric | CURRENT | JOINT_SOFT |
|---|---:|---:|
| Verification calls | 7394.000000 | 7408.000000 |
| Request seconds | 130.881125 | 131.154066 |
| Native generation seconds | 127.186906 | 127.477622 |
| Cache-maintenance seconds | 0.055577 | 0.055766 |
| Residual request seconds | 3.638642 | 3.620679 |
| Native accepted draft tokens/call | 5.775494 | 5.762689 |
| Stop-clipped accepted draft tokens/call | 5.791723 | 5.779023 |
| Committed progress/call | 6.775494 | 6.762689 |

JOINT_SOFT request-latency degradation (%; positive is slower): **+0.208541 [-0.258637, +0.660898]**. The unrounded observed +0.1% tolerance is not met; the 95% upper bound does not establish that limit.

Verification-call reduction (%; positive favors JOINT_SOFT): **-0.189343 [-0.660631, +0.298978]**. Request wins/regressions/ties: 40/49/39; gross saved/added calls: 67/81, net -14.

All 768 scored and 24 warmup executions match retained canonical tokens and termination, with repeat-consistent counts. Counts use one validated trajectory per request; timings use each request’s three-repeat mean. The 10,000 PCG64 seed-20261201 paired whole-request draws are shared across metrics. See SERVING_SUMMARY.json, PER_REQUEST.csv, ALL_REPEATS.csv and REPEAT_TOTALS.csv.

Both checkpoints produced the same 50,226 output tokens across the 128 requests; all 128 ended at EOS. The three complete-request repeat totals were CURRENT 130.724561 / 130.903504 / 131.015311 seconds and JOINT_SOFT 131.163262 / 131.151136 / 131.147801 seconds. Activation, loading and warmup costs are separate.

The native accepted counter is `committed_rows - 1` per verification; directly matched, stop-clipped draft acceptance is `min(raw_matches, committed_rows)`. The latter can therefore be higher when EOS stops a block before its bonus token. Committed progress excludes the initial prefill output token. These definitions and raw counts are preserved rather than interchanged.

## Learning and prediction evidence

ALLOCATION_ACTIVITY.csv records complete native training pools, one row per original-forward presentation. Movement uses the complete repair budget and is distinct from the PR72 at-most-64-anchor CPU replay. ALLOCATION_SUMMARY.json includes HIGH-to-LOW transfer, LOW gains/losses and all-LOW behavior. FIRST_UPDATE_PROBE.json compares the prespecified first-layer projection gradient and BF16 post-step values. A changed probe establishes execution differences; an unchanged probe cannot establish whole-model equality.

First update: 2,892,894/4,194,304 gradient elements differ; gradient relative L2 difference 0.006440757046035855; 5,444 BF16 endpoint elements differ. Input/anchor/RNG/parent checks: passed.

| Arm | Repair budget | Movement vs native | Additional graded movement | HIGH-to-LOW transfer | All-LOW pools/active |
|---|---:|---:|---:|---:|---:|
| CURRENT | 67591.072962 | 272.538172 | 0.000000 | 0.000000 | 0/0 |
| JOINT_SOFT | 67541.747473 | 334.911327 | 74.624721 | 42.811406 | 0/0 |

Additional graded movement compares JOINT_SOFT against HIGH-only continuation with the same joint predictor scores. It is not a direct cross-arm coefficient comparison after trajectories diverge. CURRENT has no LOW redistribution.

| Arm | Original role | Blocks | Repair opportunities | Useful repairs | Lost prefix occurrences | Net prefix gain |
|---|---|---:|---:|---:|---:|---:|
| CURRENT | HIGH | 1996 | 1996 | 1677 | 204 | +9749 |
| CURRENT | LOW | 4058 | 4058 | 2964 | 504 | +10504 |
| CURRENT | NO_ERROR | 2138 | 0 | 0 | 419 | -419 |
| JOINT_SOFT | HIGH | 2016 | 2016 | 1684 | 206 | +9815 |
| JOINT_SOFT | LOW | 4027 | 4027 | 2944 | 458 | +10546 |
| JOINT_SOFT | NO_ERROR | 2149 | 0 | 0 | 444 | -444 |

| Event | Role | Metric | Reference loss | JOINT loss | Improvement [95% CI] |
|---|---|---|---:|---:|---|
| D5 | LOW | log_loss | 0.647561 | 0.525418 | +0.122144 [+0.079447, +0.160724] |
| D5 | LOW | brier | 0.227555 | 0.174362 | +0.053193 [+0.037530, +0.068062] |
| D5 | HIGH | log_loss | 0.561886 | 0.562416 | -0.000530 [-0.009451, +0.009107] |
| D5 | HIGH | brier | 0.189832 | 0.190216 | -0.000384 [-0.003945, +0.003557] |
| D6 | LOW | log_loss | 0.639961 | 0.508080 | +0.131881 [+0.096408, +0.166566] |
| D6 | LOW | brier | 0.223875 | 0.166500 | +0.057375 [+0.042958, +0.071516] |
| D6 | HIGH | log_loss | 0.557426 | 0.562879 | -0.005452 [-0.011696, +0.000332] |
| D6 | HIGH | brier | 0.191083 | 0.192427 | -0.001344 [-0.004044, +0.001238] |
| POOLED | LOW | log_loss | 0.643761 | 0.516749 | +0.127012 [+0.098869, +0.153076] |
| POOLED | LOW | brier | 0.225715 | 0.170431 | +0.055284 [+0.044520, +0.066005] |
| POOLED | HIGH | log_loss | 0.559638 | 0.562649 | -0.003011 [-0.008588, +0.002535] |
| POOLED | HIGH | brier | 0.190462 | 0.191330 | -0.000868 [-0.003144, +0.001387] |

LOW compares JOINT with its past-LOW constant; HIGH compares J5/J6 with CURRENT P5/P6 shadow predictions on the **same JOINT features and outcomes**. Shadow predictions affect neither learning nor fitting. Intervals use 2,000 whole-response draws, event-stratified when pooled, and the inherited response/block/follower weights. They condition on these fitted trajectories; all intervals are unadjusted.

PREFIX_OUTCOMES.csv reports matched pre/post progress, useful repairs and losses by original HIGH/LOW/no-error role. Direct arm outcome differences follow different generated-feedback trajectories; they do not isolate a causal repair effect. PREDICTOR_EVENTS.csv and snapshots retain causal versions/cohort sizes; only shared D_init+D4 initialized E5, each arm’s own completed D5 initialized E6, and the after-E6 P7/J7 models were saved without use.

The added graded allocation moves **0.110487%** of the complete training repair budget relative to HIGH-only allocation at the same joint predictor scores; 18,790 LOW coefficients increase and 70,333 decrease. No all-LOW response pool occurred in actual training, so that branch has CPU-fixture coverage only. LOW prediction improves clearly against the past-LOW constant, and the first-update probe proves that the combined candidate changes BF16 weights. Neither fact establishes serving benefit. Local prefix totals come from different arm trajectories and do not identify why the final endpoint failed to improve.

## Cost and limits

Campaign elapsed 87.54 minutes; occupied-card time 2.6617 hours. New committed work: 512 feedback responses, 512 Adam updates and 1024 training presentations. Matched diagnostic reads/forwards: 512/512.

| Cost, seconds | CURRENT | JOINT_SOFT |
|---|---:|---:|
| collection_s | 434.569 | 434.752 |
| teacher_preparation_s | 17.842 | 17.833 |
| training_s | 1323.887 | 1358.619 |
| readout_before_s | 24.434 | 25.978 |
| readout_after_s | 20.954 | 21.049 |
| fit_s | 0.036 | 0.105 |
| checkpoint_save_s | 37.436 | 38.007 |
| export_s | 28.402 | 30.766 |

COSTS.json separates initialization/publication, preparation, training, diagnostics, fitting and serving; nested timers are not added into campaign time. Serving gains are not training-inclusive speedup. This is one fixed two-event screen on a reused development panel, not training-seed robustness, a 58-event result, or proof that predictor accuracy alone yields causal repair benefits. A wide interval or valid negative result remains a completed test. No additional arm, automatic tuning, new event or Graduate port follows. The 11-item ARS interpretation check is recorded in STATISTICAL_SCOPE.json.


JOINT_SOFT adds **34.732190 seconds (+2.623501%)** of measured training time across the two events. Worker wall time was 2,127.576934 seconds for CURRENT and 2,179.041922 seconds for JOINT_SOFT (+51.464988 seconds). These are observed costs of the own-feedback trajectories, not a separate matched-workload microbenchmark. Disposable startup used two forwards/two backwards/zero Adam steps per arm (37.220401 and 39.619016 seconds), counted separately.

## Audit, execution issues and retention

The code and numerical settings remained unchanged throughout execution at `74cf551b1616176d0339dd0a223875fde9abf49b`. All 1,960 staged source entries still match after completion. The new 41 CPU tests pass on both hosts; all 132 selected inherited A800 cases pass. Six inherited cases initially lacked the unchanged `configs/osd.yaml` staging fixture; only those six were rerun after adding it. Initial failure logs and the supplemental source manifest remain preserved. The local unittest package-root invocation issue is also preserved. Neither preparation issue performed GPU work or changed the scientific code.

The independent CPU receipt/serving audit passes **28,352 checks**, and the separate forecast/prefix arithmetic audit passes **269,236 checks**, with no failed checks. They use the retained raw records and separately recompute the confidence intervals. Both audits share task context; the forecast checker is authored by the production-report author. They are not independent native-model replications. See [AUDIT.md](AUDIT.md), [native/serving audit](audit/NATIVE_AND_SERVING.json) and [forecast/prefix audit](audit/forecast/AUDIT.json).

All prescribed GPU work completed without retries, invalid outputs, unknown work or omitted cases. Both A800 GPUs were idle afterward. Postflight free space was **432.041873 GB**, above the 400 GB reserve; the run occupied 18.326811 GB. Pre-run retirement freed 18.894463 GB from three completed older optimizer recoveries while preserving their exports and compact evidence. Those old optimizer/RNG continuations are no longer available; the deleted tensors were not archived. Exact paths are in [the retirement receipt](checks/STORAGE_RETIREMENT.json). Both new E6 recovery states/exports, P7/J7 publications and compact private observations remain on A800. This closes the authorized pilot without tuning, further events or a Graduate/OnlineSpec change.
