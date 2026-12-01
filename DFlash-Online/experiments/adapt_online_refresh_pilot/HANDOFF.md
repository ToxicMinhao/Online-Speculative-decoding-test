# Codex handoff: ADAPT online predictor refresh — short pilot

**Project:** Online Speculative Decoding / ACL 2027  
**Date:** 2026-11-30  
**Action:** Implement the predictor refresh, execute the pilot below on A800, evaluate the final endpoints, and return the results. Proceed through these steps without another routine approval request. Stop after the pilot report.

## 1. Question and scope

Does updating ADAPT's existing reachability predictor from completed adaptation events improve its future forecasts while keeping serving performance within our observed +0.1% degradation tolerance?

Run two variants of the existing ADAPT mechanism:

| Arm | Predictor |
| --- | --- |
| `FROZEN` | Original PR68/PR69 predictor throughout |
| `ONLINE` | Same predictor model, refitted after each completed event using a three-transition rolling history |

Keep C, K+, PAIR, direct-loss support, HIGH eligibility, continuation-credit formula, allocation budgets, drafter optimizer, and decoding unchanged. The experiment changes predictor fitting frequency and retained fitting data. Both arms use ADAPT scoring. Do not add a TAIL arm, change features, tune score strength, or launch a full 58-event run.

## 2. Starting implementation and state

Use PR69 publication `45ea401b7ebe65c0e80b0de1634be4cdb280ba5b` as the scientific implementation reference. Reuse the current code if an equivalent integration is already present; record the actual execution revision once.

Restore the retained **PR68 ADAPT event-3 complete recovery**:

```text
/data/sources/minhao/runs/dflash_adaptive_continuation_20261128/pilot_001/
  arms/ADAPT/trainer/training_state.pt
  arms/ADAPT/trainer/events/event_003/export
  sealed/PLAN.json
  sealed/ADAPT.yaml
  sealed/DISCOUNT_MODEL.json
```

The parent has **384 optimizer updates / 768 presentations / 3 completed events**. Restore its weights, warm Adam state, scheduler/configuration, training RNG, and counters. Keep the original 7,424-update learning-rate horizon. Use the original training manifest resolved through the retained plan. A serving export alone is not a training recovery.

Documented A800 environment:

```text
Python: /data/conda_envs/minhao/dflash_specforge_20261022/bin/python
Setup:  /data/sources/minhao/EAGLE_SPEC/setup/a800/a800_env.sh
```

Check the parent and current server availability once. These paths are documented retained artifacts, not a new live availability check. If the complete parent is unavailable, report the missing artifact; do not replace this pilot with a cold full run or extend the exhausted event-58 schedule.

Suggested locations:

```text
branch: codex/adapt-online-refresh-pilot-20261130
code:   DFlash-Online/experiments/adapt_online_refresh_pilot/
report: DFlash-Online/reports/dflash_adapt_online_refresh_20261130/pilot_001/
run:    /data/sources/minhao/runs/dflash_adapt_online_refresh_20261130/pilot_001/
```

## 3. Execute one shared event, then three comparison events

1. Run **event 4 once** from the ADAPT parent using the original frozen predictor `P0`. Collect the predictor's before/after observations described below.
2. Save the complete event-4 state and branch that same state into `FROZEN` and `ONLINE`.
3. Fit the first refreshed predictor using only already completed transitions. Install it in `ONLINE` before event 5. `FROZEN` retains `P0`.
4. Run **events 5, 6, and 7** in both arms. Use PR69's own-feedback event loop: each arm generates its feedback with its current drafter on the common input sequence, then trains on that feedback. Preserve the existing native shuffle and anchor sampling behavior.
5. Evaluate the two final event-7 exports and report. Do not select an intermediate endpoint or expand the run based on preliminary efficacy.

| Event | Zero-based original input indices | Executions |
| --- | --- | --- |
| 4 | 384–511 | One shared bootstrap |
| 5 | 512–639 | FROZEN and ONLINE |
| 6 | 640–767 | FROZEN and ONLINE |
| 7 | 768–895 | FROZEN and ONLINE |

Every event uses 128 responses, two passes, microbatch 1, accumulation 2, and **128 optimizer updates / 256 response presentations**. Preserve the current BF16 training and the existing FP32 predictor, scoring, and PAIR arithmetic.

**Work accounting:** seven physical event executions = **896 new optimizer updates and 1,792 presentations**. Each logical arm advances four events, including the shared bootstrap, and finishes at **896 cumulative updates / 1,792 cumulative presentations / event 7**. Do not count the shared event twice as physical work.

## 4. Predictor records and rolling history

### Collect causal, matched observations

Before model work, select **64 of the 128 input indices per event** with an independent PCG64 RNG seeded `20261130`. After that event's responses/features exist and before its drafter updates, select at most **64 valid native diagnostic anchors per selected response**, using a separate deterministic diagnostic RNG. Record the selected inputs and anchors. Sampling must not depend on errors, eventual labels, or measured performance.

Collect predictor readouts only for the **shared event 4 and ONLINE events 5–7**. No duplicate FROZEN readout is needed for the predictor comparison. Maximum cost is **512 response readouts**: four transitions × 64 responses × before/after. Empty-anchor responses remain recorded.

For each event:

1. After collecting that event's target-verified responses and teacher features, read the selected blocks with the pre-update drafter.
2. Save the existing production 12-dimensional feature vectors and FP32 probabilities from both `P0` and the currently deployed predictor. Derive roles and follower eligibility from this pre-event state.
3. Keep predictor parameters fixed throughout the following 128 drafter updates. Scores may still vary with changing current-forward features.
4. Read the same responses and anchors with the post-event drafter. For each originally eligible follower at position `j`, set `label = int(post_event_matching_prefix_length >= j)`.
5. Score the saved probabilities, then add these labeled rows to the fitting history and construct the predictor for the next event.

Preserve the existing HIGH gate and later-follower eligibility, including correctly predicted zero-margin ties in the fitting cohort. A later token being individually correct is not the target: the complete matching prefix must reach it. Use the same completed response and anchor on both sides. Do not pair intermediate-training features with event-end outcomes; that would change the 128-update prediction horizon. Readouts must preserve training RNG and model mode.

### Retain three completed transition buckets

`D0` is the original historical PR64 PAIR1-to-native-CONTROL fitting transition, recovered with the existing historical loader: 2,234 eligible followers / 914 blocks / 128 responses. Do not add PR68/PR69 evaluation outcomes to the initial fitting history.

| Predictor used | Fitting history |
| --- | --- |
| Event 4: `P0` | Original saved model |
| Event 5: `P5` | `D0 + D4` |
| Event 6: `P6` | `D0 + D4 + D5` |
| Event 7: `P7` | `D4 + D5 + D6` |
| Saved after event 7: `P8` | `D5 + D6 + D7`; not used in this pilot's scored training |

Thus event 7 exercises an actual history rollover. **W=3 is a fixed pilot choice, not an optimized window.** Empty completed-event buckets still advance the window. Namespace response/block identities by transition so pooling cannot merge unrelated rows.

Keep the existing equal eligible response → equal block within response → equal follower within block weighting over the pooled history. Normalize weights to sum to one for each fit. Do not add equal-event weighting, exponential decay, extra mixing with `P0`, or another tuning parameter. Unequal eligible response counts across buckets therefore have their ordinary effect under the inherited weighting.

## 5. Refit the existing estimator and publish it correctly

Keep the original historical means `mean0` and scales `scale0` fixed. For pooled feature matrix `X`, fit on `(X - mean0) / scale0` with the existing objective:

```text
weighted_mean_binary_cross_entropy + 0.5 * 0.001 * sum(coefficients**2)
```

The intercept remains unpenalized. Preserve CPU FP64 fitting, original zero-coefficient initialization with weighted-prevalence intercept, and L-BFGS-B settings `maxiter=2000`, `gtol=1e-9`, `ftol=1e-12`. Deployment remains FP32 sigmoid without new inference clipping. Keep the original constant field for schema compatibility; ADAPT uses its contextual probabilities.

Use the production feature order exactly:

```text
e, r, n, distance, error_count, u_old, w,
log1p_first_error_deficit, log1p_prefix_margin, empty_prefix,
log1p_later_mean_deficit, log1p_later_max_deficit
```

Concrete code changes:

- Add a small fixed-scaler fitting entry point using the existing `_logistic_objective`. The current `_fit_logistic()` recomputes means/scales and cannot be reused unchanged for this contract.
- Saved scorer feature vectors already contain their `log1p` transforms. Do not transform them twice. Reuse the production feature construction and existing matched-block outcome semantics.
- Keep the historical loader for `D0`; its fixed PR64 response/count assumptions do not apply to the new 64-response cohorts.
- Install a **new `FrozenDiscount("ADAPT", next_model)` instance** at every refresh. The class caches FP32 parameters per device, so editing JSON or CPU coefficients does not update a populated GPU cache. Replace the scorer's discount reference and reset its event diagnostics; do not repeatedly reinstall the entire loss mechanism.
- Save predictor versions, fixed scaler, buffer membership, and completed-event status alongside the drafter recovery. Resume must distinguish finished drafter training, completed label collection, and published next predictor, so an event is neither retrained nor inserted twice.
- If the pooled history is empty, has only one label class, or the optimizer fails/returns nonfinite parameters, retain the last valid predictor for the next event and record the skipped refresh. Continue the fixed pilot without changing regularization or adding a constant-model substitute.

Useful modules under `DFlash-Online/`:

```text
online_feedback/adaptive_continuation.py
experiments/adaptive_continuation_pilot/{discount,readout,native}.py
experiments/continuation_credit_cpu/{prediction,records}.py
experiments/tail_adapt_confirmation/{training,campaign,readout,serving,analysis}.py
```

Use a short-run wrapper. The existing confirmation wrapper hard-codes its arms, diagnostic stages, unchanged predictor, and event-58 endpoint. Preserve its repaired live-trainer readout path, including `trainer.max_length`. Both new experimental arms originate from actual ADAPT history; keep historical metadata intact and store FROZEN/ONLINE as experiment-arm labels.

## 6. Focused validation, then run

Reuse relevant existing method tests. Add only checks that address the new behavior:

1. Fixed-scaler fitting reproduces the original-cohort model's probabilities within ordinary numerical tolerance.
2. A short synthetic sequence verifies next-event-only label use, W=3 eviction, and event-namespaced weighting.
3. Replacing a predictor after its device cache was populated changes actual deployed predictions; the existing allocator support and budget invariants remain satisfied.
4. A completed-boundary save/restore preserves predictor version and buffer without duplicate insertion.

Once these pass, execute the specified events. Use the established A800 training layout; do not assume two independent jobs fit merely because two GPUs exist. Keep complete-request timing free of concurrent training. Record the actual prepare/run/resume/report commands in the report.

Retain the shared event-4 recovery, final event-7 recoveries/exports, predictor versions, and compact observations. Release this pilot's transient teacher features after their post-event labels are saved. Use ordinary loading and finite-value checks; no new hash campaign, broad numerical qualification, or large independent audit is needed.

## 7. Fast final evaluation

### Serving comparison

Reuse the existing **PR68/PR65 128-request OpenCode development panel, two warmup requests, and canonical references**. Resolve them from the retained pilot plan. Measure both new event-7 exports afresh. Describe this explicitly as a reused development panel.

Use the same designated A800 and existing greedy BF16/FA3, block-16, concurrency-1, graph/cache policy, 2,048-token/EOS limit and context settings. Predictor fitting and readouts remain outside serving timing; the predictor is not invoked by the decoder.

Run three timing repeats. Split the panel into two fixed 64-request groups and alternate arm order by `(repeat + group) % 2`. This gives **768 scored generations, 12 activations and 24 warmups**. Retain every valid scheduled measurement. Use existing token/termination agreement checks.

Primary degradation, with negative values meaning faster:

```text
D_request = 100 * (sum_request(mean_repeat(time_ONLINE)) /
                   sum_request(mean_repeat(time_FROZEN)) - 1)
```

Report complete-request and native-generation time, cache/other time, verification calls, native accepted tokens per call, and per-request wins/losses/ties. Use one deterministic trajectory per request for call totals. Compute paired whole-request 95% intervals with 10,000 PCG64 bootstrap draws, seed `20261130`, preserving repeat grouping and using common draws across metrics.

### Predictor and mechanism readouts

Compare current ONLINE forecasts with `P0` on **the same pre-event rows and the same ONLINE outcomes**. Event 4 is a common bootstrap; report E5–E7 separately and pooled as the prospective update comparison. Use the inherited weighting, log-loss, and Brier definitions. Report positive improvement as `loss_P0 - loss_ONLINE`.

Use 2,000 whole-response bootstrap draws, seed `20261130`, stratified by event for the pooled comparison. Preserve repeated draw multiplicity by bootstrapping the precomputed response-level losses, or by giving each sampled response occurrence a distinct resample identity before recomputing response/block/follower weights. Do not merge repeated draws under their original record ID. These intervals describe this pilot's recorded trajectory, not independent replications of the entire adaptive training process.

Report eligible responses/blocks/followers, label prevalence, mean probabilities, successful/skipped refreshes, and the predictor version actually deployed in each event. Reuse pre/post blocks for signed prefix change and lost-prefix counts. Show same-forward score and repair-coefficient movement from `P0` to the current predictor using the existing allocation replay on these diagnostic responses; label the diagnostic-anchor scope. Report training, readout, fitting, and serving costs separately. Preserve the existing full-training allocation activity summaries.

## 8. Decision and delivery

Return one recommendation after the fixed pilot:

- **Retain ONLINE for the mechanism freeze** if deployed refreshes produce nonzero allocation changes, prospective pooled E5–E7 log-loss improves over `P0`, and observed complete-request degradation is at most **+0.1%**. Show per-event consistency, Brier, calls, and intervals alongside that recommendation.
- **Retain frozen ADAPT** if the refresh adds no measurable predictive value or misses the practical serving rule. Close this extension instead of launching another window/feature/optimizer search.
- If eligible observations or successful refreshes are insufficient, report the limitation and prefer the already established frozen method for the immediate mechanism decision.

Use unrounded values. Statistical significance is not an additional pilot selection gate. A point estimate within +0.1% is a practical selection result; it establishes the bound only if its confidence interval also supports it. Better prediction alone does not establish causal repair value or serving improvement.

Deliver the implementation and a concise report in a new draft PR, following the project's established publication workflow. Include:

1. One decision table: request-time change/CI, calls, acceptance, forecast log-loss/Brier, refresh count, added cost.
2. Per-request/repeat serving table and per-event predictor/mechanism table.
3. Predictor snapshots, history membership, actual commands, source revision and endpoint locations; retain private raw feedback in the run directory.
4. A short explanation of what the result supports and the recommended frozen mechanism version.

Proceed through implementation, the short training run, evaluation and reporting. Do not stop after coding, and do not start the large experiment automatically.

## Source references

- [PR69 final confirmation](https://github.com/ToxicMinhao/Online-Speculative-decoding-test/pull/69)
- [Retained PR68 parent metadata](https://github.com/ToxicMinhao/Online-Speculative-decoding-test/blob/45ea401b7ebe65c0e80b0de1634be4cdb280ba5b/DFlash-Online/reports/dflash_adaptive_continuation_20261128/pilot_001/ENDPOINT_IDENTITIES.json)
- [ADAPT features, scoring and predictor cache](https://github.com/ToxicMinhao/Online-Speculative-decoding-test/blob/45ea401b7ebe65c0e80b0de1634be4cdb280ba5b/DFlash-Online/online_feedback/adaptive_continuation.py)
- [Original weighted logistic fitting](https://github.com/ToxicMinhao/Online-Speculative-decoding-test/blob/45ea401b7ebe65c0e80b0de1634be4cdb280ba5b/DFlash-Online/experiments/continuation_credit_cpu/prediction.py)
- [Existing delayed-label readout](https://github.com/ToxicMinhao/Online-Speculative-decoding-test/blob/45ea401b7ebe65c0e80b0de1634be4cdb280ba5b/DFlash-Online/experiments/tail_adapt_confirmation/readout.py)

