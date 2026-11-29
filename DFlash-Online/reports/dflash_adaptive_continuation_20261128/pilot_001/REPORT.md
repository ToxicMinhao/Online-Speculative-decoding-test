# Adaptive continuation credit: completed one-event pilot

**Recommendation: ADAPT is a candidate for separately authorized confirmation; TAIL remains the established method.** ADAPT meets the handoff's observed 0.1% latency-degradation rule, changes actual BF16 updates, and improves prospective forecasting. It does **not** demonstrate better drafting, serving, or prefix preservation. Its training section costs 8.64% more than TAIL. The decision permits a candidate recommendation despite unresolved superiority; it neither establishes equivalence nor authorizes another run. [Decision](RECOMMENDATION.json)

## Material passport and execution

ARS experiment-agent, run/validate; 2026-11-28; final evidence version 1.

Experiment status: **completed**. Verification: retained execution and arithmetic **verified by CPU audits**, without repeating model work. Scientific execution is `fa7f4da5bb70c4f6a7b5f732f0d447214255bfee`; publication adds only a report-table ordinal fix, its regression tests, and evidence. No training arithmetic, settings, outputs, or raw records changed. [Provenance](RUN_PROVENANCE.json), [endpoint identities](ENDPOINT_IDENTITIES.json), [publication correction](REPORT_ONLY_CORRECTION.json)

The question is whether correct followers beyond another error deserve partial continuation credit, especially when a contextual discount reflects intervening errors. TAIL retains its existing score. CONST adds shared credit discounted by the historical success rate; ADAPT substitutes a frozen twelve-feature logistic probability. Both redistribute the existing HIGH repair budget. Neither directly supervises suffix positions or changes native LOW/preservation coefficients at the same state.

Each arm restored the same CONTROL event-2 weights, warm Adam state, configuration and RNG. One common pool contains 128 parent-generated responses from training entries 256–383. Every arm completed two passes, 256 presentations and 128 updates, ending at 384 cumulative updates/768 presentations/event 3. Natural order and anchors matched. K+, C, PAIR, normalization, BF16 training, block-16 geometry, optimizer and constant `3e-4` learning rate stayed fixed. These are prospective inputs relative to the parent, not globally unused project data.

The historical fit used 2,234 followers in 914 HIGH blocks across 128 responses, with equal response/block/follower mass. CONST is 0.4260378072. ADAPT uses one FP64 logistic fit and frozen FP32 inference. New outcomes supplied no fitting labels. The historical labels describe native CONTROL; prospective labels below describe a TAIL update. [Frozen model](DISCOUNT_MODEL.json)

## Serving comparison

All 128 reused development requests completed three balanced repeats per arm: 1,152 scored generations, 18 activations and 36 warmups. Other model work on both GPUs was paused during timing. Greedy BF16/FA3 serving retained block 16, 2,048-token/EOS cap, context 4,096 and concurrency 1. Every execution matched retained native-F tokens/termination; counts repeated consistently. There are zero invalid, unknown or unattempted executions. F is a retained native reference, not a new target-only generation.

| Contrast | Request-time degradation %, 95% CI | Call reduction %, 95% CI | Call wins/regressions/ties |
|---|---:|---:|---:|
| ADAPT / CONST | −0.63367 [−1.43884, +0.18578] | −0.05299 [−0.43066, +0.30745] | 38 / 32 / 58 |
| ADAPT / TAIL | −0.30774 [−1.23463, +0.63483] | −0.02649 [−0.39330, +0.32363] | 37 / 42 / 49 |
| CONST / TAIL | +0.32801 [−0.51726, +1.20401] | +0.02649 [−0.37975, +0.43273] | 34 / 41 / 53 |

Positive time degradation means slower; positive call reduction means fewer calls. ADAPT/CONST is primary. TAIL/CONST/ADAPT used 7,550/7,548/7,552 calls respectively. ADAPT saved 51 and added 55 calls versus CONST, and saved 52/added 54 versus TAIL. CONST saved 60/added 58 versus TAIL. All produced 50,226 tokens, ending at EOS on all 128 requests. Native accepted draft tokens per call were 5.63550/5.63725/5.63374; committed progress per call was 6.63550/6.63725/6.63374.

ADAPT passes the **observed** ≤+0.1% practical rule; CONST fails. Neither upper confidence bound supports that limit, and no contrast demonstrates faster serving or fewer calls. Timing averages three repeats within each request before aggregation; calls use one validated trajectory. Intervals use 10,000 shared whole-request paired bootstrap draws, seed 20261128. Every request/repeat remains included. Native-generation and cache times, repeat totals and request outcomes are separate in the [serving evidence](SERVING_SUMMARY.json); statistical significance is not an added adoption gate.

## Prediction and learning behavior

The frozen forecasts were evaluated on 2,212 eligible followers, 884 blocks and 127 responses. Relative to CONST, ADAPT improves weighted log-loss by 0.10289 (95% CI 0.06594–0.13548) and Brier score by 0.04624 (0.03125–0.05969). Features come from the common parent, labels from the TAIL endpoint, with no refit. The 2,000 whole-response bootstrap draws condition on the historical fitted model. Better reachability prediction does not establish that assigning additional weight causes useful learning. [Prediction](PREDICTION_SUMMARY.json)

Fixed diagnostics cover 8,192 blocks/128 responses, including 2,123 HIGH, 3,883 LOW and 2,186 no-error origins. No-error blocks contribute progress/losses but not repair denominators. Overlapping positions count as occurrences clustered within responses.

| Outcome | TAIL | CONST | ADAPT |
|---|---:|---:|---:|
| Net matching-prefix gain | 20,074 | 19,898 | 19,980 |
| Useful repairs | 4,629 | 4,612 | 4,593 |
| Lost old-prefix occurrences | 1,427 | 1,429 | 1,442 |

ADAPT's HIGH progress exceeds CONST by 67 occurrences: mean +0.5234 per response, CI [−0.5238, +1.5393]. Against TAIL it loses 45 HIGH occurrences, CI crossing zero. Its overall point estimates show fewer repairs and more lost prefixes than TAIL. Unadjusted secondary intervals also show fewer LOW repairs for ADAPT versus TAIL and fewer HIGH next-error crossings for CONST versus TAIL. These findings remain visible, not additional decision gates. No useful intervention benefit is demonstrated. [All mechanism outcomes](MECHANISM_SUMMARY.json)

Both candidates moved coefficients on every training presentation. Same-forward movement totals were 0.04942%/0.07031% of native HIGH mass for CONST/ADAPT. Final BF16 exports differ from TAIL in 42/43 of 58 tensors, so the change reaches model weights. Small allocation movement alone does not explain the uncertain benefit. [Activity](ACTIVITY_SUMMARY.json), [tensor comparisons](EXPORT_COMPARISON.json)

## Cost, verification and limits

Training sections took 583.856s TAIL, 633.817s CONST and 634.321s ADAPT: +8.56% and +8.64%. Each reserved 26.59GB peak GPU memory. Campaign elapsed time was 79.66 minutes, occupied-card time 83.31 minutes; evaluation took 1,462.50s. Loading, startup, publication, collection, readouts and CPU analysis are separately recorded, with overlapping timers identified. No training-inclusive speedup is established. [Costs](COST_ACCOUNTING.json), [training](TRAINING_COSTS.json)

All 103 prelaunch CPU tests and three disposable native updates passed. Production used 384 updates/768 presentations; startup added twelve forward/backward pairs and zero updates. The four-endpoint diagnostic used 512 response forwards. Execution reconstruction passed 1,348,712 checks; separate statistical arithmetic passed 51,073. Audits disclose shared authorship/context and rely on native restoration receipts rather than rerunning model states. The publication-only ordinal fix passes all twelve analysis/report tests. [Audit scope](audits/README.md)

This is one common-feedback transition and a reused development panel. Timing repeats are not training seeds; full contextual prediction does not isolate severity causally. ADAPT's active predictive distinction justifies the conditional candidate recommendation under the specified rule, while serving superiority and learning benefit remain unresolved. PR66's full-run evidence continues to apply only to old TAIL. Stop here; no tuning or confirmation was run.
