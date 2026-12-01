# Common-score ADAPT pilot

**Keep provisionally under the prespecified point-estimate tolerance. This test does not establish that COMMON_SCORE improves serving or is equivalent to CURRENT.**

It saved four verification calls overall, while request time was 0.0132% higher. Both 95% intervals include benefit and harm, and the +0.1% degradation bound remains unresolved.

## Material Passport

Experiment-agent run/validate; execution COMPLETED and interpretation ANALYZED. Execution `c6f86a65f59f103a7dfa948de6b6c59cbcca24af`; starting publication `c1bfede`. Stage 1/project None; Graduate unchanged.

Only COMMON_SCORE was trained. It restored the authentic shared E4 state at 512 updates / 1,024 presentations, ran E5/E6 with its own feedback and ended at 768 / 1,536. CURRENT is the retained PR73 E6 endpoint, freshly timed here. No baseline retraining, E7, tuning or extra serving arm occurred.

## Fresh paired serving

| Metric | CURRENT | COMMON_SCORE |
|---|---:|---:|
| Verification calls | 7394.000000 | 7390.000000 |
| Request seconds | 131.605829 | 131.623206 |
| Native generation seconds | 127.878043 | 127.939451 |
| Cache seconds | 0.058922 | 0.058335 |
| Residual seconds | 3.668864 | 3.625419 |
| Native accepted draft tokens/call | 5.775494 | 5.779161 |
| Stop-clipped accepted/call | 5.791723 | 5.795805 |
| Committed progress/call | 6.775494 | 6.779161 |

Request-latency degradation (%; positive is slower): **+0.013204 [-0.478128, +0.519347]**. Observed +0.1% tolerance is met; its interval does not establish that bound.

Verification-call reduction (%; positive favors COMMON_SCORE): **+0.054098 [-0.447975, +0.550676]**. Request wins/regressions/ties 47/47/34; gross calls saved/added 82/78, net 4.

All 768 scored generations and 24 warmups passed retained canonical-token/termination and repeat-count checks. Calls use one deterministic trajectory per request; timings use three-repeat within-request means. The 10,000 paired whole-request PCG64 seed-20261201 draws are common across metrics. Historical JOINT_SOFT timing is not a fresh comparison. Native acceptance, stop-clipped acceptance, and committed progress remain separate.

## Allocation and learning

COMMON_SCORE uses the unchanged joint continuation scores but replaces the HIGH override and HIGH-only refinement with one response-wide conserved allocator. HIGH labels do not enter its formula; HIGH coefficients may fall below beta. Equal-score mixed pools cancel the native binary bonus. Both FKL and PAIR receive the same final coefficient, with C and normalization unchanged.

Production repair budget 67717.898634; 512 original-forward presentations. The following movements compare allocations at the candidate’s same scores, not different trained endpoints.

| Reference | Half-L1 moved mass | Share of repair budget | Signed HIGH mass | Signed LOW mass |
|---|---:|---:|---:|---:|
| beta | 1076.893280 | 0.015902638769594538 | 939.911193 | -939.911239 |
| native | 4647.192121 | 0.06862575796343176 | -4571.626648 | 4571.626623 |
| joint_gated | 4579.436417 | 0.06762519968479634 | -4571.626643 | 4571.626623 |
| joint_soft | 4537.237588 | 0.06700204347424057 | -4528.855517 | 4528.855348 |

ALLOCATION_SUMMARY.json preserves exact pooled coefficient-ratio distributions, score spread/zero fractions, pool types, and crossovers. ALLOCATION_ACTIVITY.csv contains one original-forward summary per presentation. Role masses are descriptive, not separately conserved. CPU replay files under cpu_replay/ contain the five fixed views on at-most-64-anchor pools; they are not production-sized pools or additional trained arms.

Native scheduled first-update probe: **passed**. FIRST_UPDATE_PROBE.json records whether historical parent/input/anchor/RNG conditions match before comparing gradients and BF16 entries. Unavailable historical comparison adds no optimizer step; an unchanged matrix would not prove whole-model equality.

| Event | Role | Repair opportunities | Useful repairs | Lost prefix occurrences | Net prefix gain |
|---|---|---:|---:|---:|---:|
| 5 | HIGH | 993 | 809 | 116 | +4755 |
| 5 | LOW | 1998 | 1518 | 267 | +5434 |
| 5 | NO_ERROR | 0 | 0 | 211 | -211 |
| 6 | HIGH | 1019 | 846 | 97 | +4870 |
| 6 | LOW | 2037 | 1522 | 199 | +5334 |
| 6 | NO_ERROR | 0 | 0 | 180 | -180 |

| Event | Role | Metric | Reference loss | Joint loss | Improvement [95% CI] |
|---|---|---|---:|---:|---|
| D5 | LOW | log_loss | 0.648467 | 0.528102 | +0.120365 [+0.076653, +0.160185] |
| D5 | LOW | brier | 0.227993 | 0.175439 | +0.052555 [+0.036447, +0.067628] |
| D5 | HIGH | log_loss | 0.556747 | 0.557094 | -0.000348 [-0.008815, +0.008364] |
| D5 | HIGH | brier | 0.186834 | 0.187502 | -0.000668 [-0.004179, +0.003043] |
| D6 | LOW | log_loss | 0.645449 | 0.511579 | +0.133870 [+0.100683, +0.165422] |
| D6 | LOW | brier | 0.226532 | 0.169873 | +0.056659 [+0.042734, +0.069598] |
| D6 | HIGH | log_loss | 0.540609 | 0.542876 | -0.002267 [-0.008719, +0.004258] |
| D6 | HIGH | brier | 0.184077 | 0.184196 | -0.000119 [-0.002924, +0.002775] |
| POOLED | LOW | log_loss | 0.646958 | 0.519840 | +0.127118 [+0.099337, +0.153446] |
| POOLED | LOW | brier | 0.227263 | 0.172656 | +0.054607 [+0.043704, +0.064904] |
| POOLED | HIGH | log_loss | 0.548614 | 0.549929 | -0.001315 [-0.006760, +0.003702] |
| POOLED | HIGH | brier | 0.185445 | 0.185836 | -0.000391 [-0.002686, +0.001819] |

HIGH compares retained CURRENT P5/P6 shadows with the candidate’s event-deployed joint predictor on **the same COMMON_SCORE features and labels**. LOW compares J with the past-LOW constant. Forecasts precede labels; labels precede fitting. Hierarchical weighting gives equal eligible responses, then blocks, then followers; 2,000 whole-response draws are event-stratified when pooled. Intervals condition on this trajectory and are unadjusted. J5 imports only D_init+D4 for E5. E6 used J6; after E6, J7 was saved for future use, with no E7 training. Fit statuses and possible final in-memory installation are clarified below.

Relative to CURRENT this endpoint comparison changes both predictor cohort and allocation. Same-score replay isolates allocator arithmetic. Relative to PR73 JOINT_SOFT, only allocation changes initially; later feedback, draft weights and fitted predictors may diverge. Useful forecast or local prefix changes alone do not prove serving benefit.

## Cost and scope

New work: 256 Adam steps, 512 presentations, 256 own feedback/teacher responses, 256/256 diagnostic reads/forwards. Campaign 52.23 minutes and 1.4850 occupied GPU-card hours.

| New candidate cost | Seconds |
|---|---:|
| training_s | 1364.066500 |
| collection_s | 431.977053 |
| teacher_preparation_s | 17.756439 |
| feature_persistence_s | 21.600972 |
| checkpoint_save_s | 40.409232 |
| export_s | 31.944190 |
| readout_before_s | 26.873165 |
| readout_after_s | 21.076213 |
| fit_s | 0.107772 |

COSTS.json includes initialization, peak memory, persistence, predictor fits, loading, and all 12 activation receipts. Retained CURRENT training costs are explicitly historical, not freshly matched overhead. Nested timers are not additive. Serving results do not establish training-inclusive speedup. This is one two-event trajectory on a reused development panel; it is not full-run, seed-robustness or cross-domain validation. No tuning, extra variant, new event or Graduate port follows.

## Receipt-based audit and reporting clarifications

Scientific execution commit: `c6f86a65f59f103a7dfa948de6b6c59cbcca24af`. Postflight verified 1,980 staged source entries; changed entries: 0. Source identity is taken from the actual run and postflight receipts.

The candidate used **J5** during E5 and **J6** during E6. After E5, fit status was `fitted` and the saved next version was `J6`. After E6, fit status was `fitted` and the saved future version was `J7`. The inherited loop may install that final publication in its live Python object. It receives no later training or serving inference; there is no E7 training. E6 recovery metadata records the version actually used during E6.

Production crossover counts use strict ordering of the realized FP32 coefficient ratios. The CPU replay CROSSOVERS table applies the inherited FP32 tolerance. These describe different numerical counting rules; their counts should not be treated as an identity requirement. Neither rule changes the allocator.

The separate receipt/coefficient/serving audit reports **30,318 checks**, 0 failures, in 6.097079 CPU seconds. The forecast/prefix audit reports **170,614 checks**, 0 failures, in 3.672299 CPU seconds. Both inspect retained evidence with separate arithmetic code. They share task context; the forecast checker and production reporting share an author. They are not independent researcher reviews or native-model replications. Full model/optimizer equality relies on the native receipts; the bounded first-update matrix is checked directly on CPU.

New candidate training time is 1364.066500 seconds; retained CURRENT training time is 1323.886957 seconds. The observed difference is +40.179543 seconds (+3.034968%). CURRENT’s training measurement is historical and each trajectory collects its own feedback. This is cost context, not fresh matched overhead or a training-inclusive speedup. Primary serving latency is freshly paired between the retained CURRENT export and new COMMON_SCORE export.

New committed work from WORK_ACCOUNTING.json: 256 Adam steps, 512 presentations and 256 feedback responses. New baseline Adam steps: 0. Matched diagnostic reads/forwards: 256/256. Historical CURRENT per-request count check: `matched`; differences remain in HISTORICAL_COUNT_CONTEXT.json.

Postflight free space was 428.827558 GB; this run occupied 9.474646 allocated GB. See checks/POSTFLIGHT.json for observed GPU processes and endpoints. These are the recorded postflight values, not a promise about later server state.

Raw prompt/canonical/proposal token arrays, full runtime captures, model/optimizer tensors and first-update probe tensors remain outside Git. Numeric response-level outcomes, forecasts, coefficient views, source identities and audit outputs are included. Deleted historical recoveries are not described as archived; any documented retirement receipt is copied separately.

| Recorded CPU log | Last reported tests | Status |
|---|---:|---|
| a800/CPU_NEW_TESTS.log | 39 | passed |
| a800/CPU_INHERITED_TESTS.log | 155 | passed |
| fenrir/CPU_FINAL.log | 39 | passed |
| fenrir/CPU_ALL.log | 30 | passed |
| fenrir/CPU_TRAINING.log | 6 | passed |
| fenrir/REPORT_CPU_FINAL.log | 9 | passed |
| fenrir/REPORT_CPU_INITIAL_FAILURES.log | None | summary_unavailable |
| fenrir/REPORT_CPU_SECOND_ATTEMPT.log | 9 | failed |
| fenrir/FORECAST_AUDIT_CPU_TESTS.log | 2 | passed |

These are per-log summaries; overlapping test runs are not summed as unique cases. Earlier fixture/serialization failures remain visible in their original logs and do not count as GPU attempts.
