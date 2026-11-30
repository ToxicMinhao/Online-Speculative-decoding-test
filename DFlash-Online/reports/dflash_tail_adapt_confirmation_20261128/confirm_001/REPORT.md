# TAIL versus ADAPT: long confirmation

Execution `39c2ece73227d30b6f3d3b639ee31db1da1f34d2`. **Recommendation: retain ADAPT.** Observed complete-request degradation is -0.11428040%; the decision uses its unrounded value and the predeclared +0.1% threshold.

Request-time degradation, paired 95% CI: **-0.11428 [-0.31129, +0.08246]%**. The +0.1% bound is supported: True; faster serving is supported: False. These uncertainty statements do not add another selection gate; an unresolved interval is not equivalence.

Both trajectories restored their own complete PR68 event-three weights, Adam state, training RNG and history. Each then completed 55 own-feedback events, 7,040 new responses and updates, and 14,080 presentations. Final counters are 7,424 Adam steps and 14,848 presentations per arm. The frozen predictor, C/K+/PAIR objectives, BF16 recipe and native serving configuration were unchanged. Two disposable loader updates were restored before production; their startup work is separate.

The new input-only OpenCode panel contains 1,024 requests excluded from recorded project exposure and reservations. Fresh native-F references are output controls, not an independent target-only AR run. All 6,144 scored and 48 warmup generations passed native-F token/termination and repeat-count checks. Three repeats are averaged within request; ratios use summed measurements. Calls use one trajectory per request.

| Arm | Calls | Request seconds | Native accepted/call | Stop-clipped accepted/call | Progress/call |
|---|---:|---:|---:|---:|---:|
| TAIL | 57214 | 1019.903 | 6.27013 | 6.28739 | 7.27013 |
| ADAPT | 57156 | 1018.738 | 6.27750 | 6.29461 | 7.27750 |

ADAPT call reduction: **+0.10137 [-0.10323, +0.30583]%**; call-count request wins/regressions/ties 410/383/231; gross calls saved/added 745/687.

Serving intervals use 10,000 paired whole-request PCG64 draws, seed 20261128, shared across metrics. Native-generation, cache-maintenance, residual time, every repeat, token totals and termination counts remain in the tables and JSON. Timing repeats are not independent training replications.

Diagnostics read events 4, 16, 32 and 58 immediately before/after their own 128 updates, with 16 fixed inputs and at most 32 anchors per response. TAIL supplies forecast outcomes; new labels never refit the model. HIGH/LOW/no-error origins and zero-anchor responses remain explicit. Mechanism tables describe each arm’s own feedback and origin, not a common-parent causal contrast.

Pooled forecast cohort: 482 followers / 202 blocks / 56 responses. ADAPT over constant log-loss improvement +0.12970 [+0.06692, +0.18832]; Brier improvement +0.05311 [+0.02524, +0.07933]. These descriptive 2,000 whole-response intervals measure prediction, not the causal value of extra weight.
TAIL: 2048 block occurrences; signed prefix change +3952; useful repairs 985/1424 original errors; lost-prefix occurrences 217; progress beyond old cutoff 2008.
ADAPT: 2048 block occurrences; signed prefix change +4011; useful repairs 977/1433 original errors; lost-prefix occurrences 133; progress beyond old cutoff 1986.

ADAPT allocated positive extra credit in 14049/14080 response presentations. Same-forward movement relative to TAIL is 500.63173 coefficient mass over 715701.28 native HIGH mass (ratio 0.0006994981636054876). Discount counts, means, second moments and extrema are retained per event and pooled. Activity is measured once on original forwards; it is not evidence that the changed allocation helped.

| Arm | Training s | Teacher preparation s | Checkpoint save s | Export s |
|---|---:|---:|---:|---:|
| TAIL | 34250.554 | 494.483 | 1387.830 | 1020.264 |
| ADAPT | 37488.909 | 481.914 | 1387.671 | 1019.425 |

Observed training time increased by **9.45490%**, or **3,238.35 seconds (53.97 minutes)**. The arms used their own evolving feedback, so this is the measured trajectory cost difference, not a same-batch predictor-kernel benchmark. This run does not demonstrate a training-inclusive speedup.

Original-clock campaign 31.547 hours; conservative occupied-card time 60.524 hours. Training reserves both cards, including waits. Diagnostic response forwards: 256 of at most 256. Event, activation, diagnostic, startup and persistence costs remain separate; nested timers are not additive. Physical attempts/replays and temporary work are reported separately from committed training.

This closes the specified two-arm confirmation without refitting or another mechanism variant. One inherited training origin and one domain do not establish seed/domain robustness. Better forecasting or lower local loss does not establish beneficial intervention. A serving-only result does not establish training-inclusive speedup; selection under the observed rule does not claim equivalence or superiority. Broader evaluation requires its own authorization. Raw responses, tokens, traces, compact stage observations and failure evidence remain private; final event-57/58 recoveries and event-58 exports are located in ENDPOINTS.json.

Statistical status: ANALYZED. This report reuses execution validity checks and independently reduces retained receipts once; it is not a new model replication or a separate large audit campaign.

Final compact audit: 26 CPU arithmetic/receipt checks passed. All five point estimates and paired confidence intervals reproduce exactly from the retained request table and prescribed shared draws. Live final status confirms both complete endpoints, zero invalid/unknown/unattempted serving slots, exit 0, idle GPUs and 455.68 GB free. This audit does not rerun models or independently revalidate raw tokens. See `COMPACT_ARITHMETIC_AUDIT.json` and `FINAL_STATUS.json`.

The detailed 28,160-presentation `ALLOCATION_ACTIVITY.csv` and raw/private runtime evidence remain in the original run and the verified Fenrir copy; Git contains the pooled and per-event summaries. Original received reports are preserved byte-for-byte outside this publication checkout; the published report clarifies cost and call-count terminology.
