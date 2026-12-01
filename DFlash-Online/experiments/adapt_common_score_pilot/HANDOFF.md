# Codex handoff: common-score ADAPT pilot

**Project:** Online speculative decoding / ACL 2027  
**Date:** 2026-12-01  
**Action:** Implement the common-score repair allocator below, run its CPU replay and E5–E6 GPU continuation, freshly evaluate the new endpoint against retained CURRENT, and publish the result. Proceed through these stages without another routine confirmation.

## 1. Question, scope and work budget

**Question:** Can the existing joint continuation predictor allocate repair effort across all repair patterns through one continuous score, while retaining the serving performance of current cumulative ADAPT?

Train exactly one new arm, **COMMON_SCORE**. Reuse the completed PR73 CURRENT E6 checkpoint as the serving reference. CURRENT, JOINT_SOFT, TAIL and frozen-predictor baselines require no new training.

Start COMMON_SCORE from the same shared E4 parent used by PR73. Run E5 and E6 only:

| Event | Original zero-based stream indices | New optimizer updates | New presentations | Final cumulative updates |
| --- | --- | ---: | ---: | ---: |
| E5 | 512–639 | 128 | 256 | 640 |
| E6 | 640–767 | 128 | 256 | 768 |

**New training: 256 optimizer updates / 512 presentations / 256 feedback responses.** Final state: E6 / 768 cumulative updates / 1,536 cumulative presentations. Preserve the original 7,424-update scheduler horizon.

CPU replay characterizes this same candidate before training. Final serving evaluates two retained/new endpoints; it adds no baseline training. Finish with the two-event report. Additional variants, parameter searches, E7, a full 58-event run and promotion into Graduate are outside this assignment.

## 2. Starting code and retained artifacts

Repository: `ToxicMinhao/Online-Speculative-decoding-test`. Start from PR73 publication **c1bfede1ad749388c3da082ad052bc156e585be3**, which contains the implemented joint predictor and graded repair path.

Suggested locations:

```text
branch: codex/adapt-common-score-20261201
code:   DFlash-Online/experiments/adapt_common_score_pilot/
report: DFlash-Online/reports/dflash_adapt_common_score_20261201/pilot_001/
run:    /data/sources/minhao/runs/dflash_adapt_common_score_20261201/pilot_001/
```

Use the established A800 environment:

```text
/data/conda_envs/minhao/dflash_specforge_20261022/bin/python
/data/sources/minhao/EAGLE_SPEC/setup/a800/a800_env.sh
```

The inherited two-card layout uses devices.A for feedback/teacher preparation and devices.B for drafter training. Final paired serving uses devices.A with devices.B quiet.

### Shared E4 parent

Root:

```text
/data/sources/minhao/runs/dflash_adapt_online_refresh_20261130/pilot_001/
```

Reuse these paths relative to that root:

```text
arms/BOOTSTRAP/trainer/events/event_004/training_state.pt
arms/BOOTSTRAP/trainer/events/event_004/export
arms/BOOTSTRAP/events/event_004/PREDICTOR_PUBLICATION.json
sealed/PLAN.json
sealed/ADAPT.yaml
sealed/DIAGNOSTIC_INPUTS.json
```

Restore draft parameters, warm Adam state, scheduler and RNG at 512 updates / 1,024 presentations. E4 correctly records P0 as its deployed predictor; install the candidate's J5 separately for E5.

### PR73 reference and joint seed

Reference root:

```text
/data/sources/minhao/runs/dflash_adapt_low_continuation_gpu_20261201/pilot_001/
```

Reuse:

```text
arms/CURRENT/trainer/events/event_006/export
arms/CURRENT/trainer/events/event_006/training_state.pt
sealed/JOINT_INITIAL_HISTORY.json
sealed/J5.json
```

PR73's published `ENDPOINTS.json` records the CURRENT E6 export and recovery state. Use that export directly for fresh serving. Resolve these existing artifacts before launching the candidate; an unavailable reference should be reported, rather than silently replaced by another training run.

Reuse the saved joint seed history and J5 exactly. J5 was fitted on completed **D_init + D4**, with **9,817 follower rows / 4,043 blocks / 192 responses**: 3,200 HIGH and 6,617 LOW rows. D_init, internally called D0, is one historical calibration transition; it does not contain events 0–3.

The equivalent published seed is PR72 `MODELS.json`, selecting `evaluation_transition == "D5"` and its `joint_model`. Later historical J6/J7 models do not belong to this candidate's subsequent history.

## 3. Exact scientific change

Keep PR73's `generalized_scores_from_margins` and `GradedContinuationScore` scoring definitions. For every repair, obtain the existing joint continuation score (u_i\in[0,1]): the existing TAIL contribution plus predictor-discounted eligible later correct followers. This is the complete continuation score, not the raw logistic probability. Preserve its current support, error-count discount, capacity normalization and features.

For each completed response's entire repair pool, set

\[
\beta_i=\exp(-(e_i-1)/7),\qquad B=\sum_i\beta_i,
\qquad v_i=\beta_i(1+u_i),
\]
\[
d_i=B\frac{v_i}{\sum_kv_k},\qquad
a_i=\tfrac12\beta_i+\tfrac12d_i.
\]

The existing repair interpolation is **eta = 0.5**. In implementation,

```text
Q = sum_i beta_i * u_i
scale = 0.5 * B / (B + Q)
a_i = beta_i * (0.5 + scale * (1 + u_i))
```

This replaces both PR73's HIGH override `g_i = 1` and its extra HIGH-only centered refinement. HIGH/LOW labels remain available to score and describe the observations, but they do not enter this allocation formula. At fixed beta and u, relabeling a repair HIGH or LOW must leave its coefficient unchanged.

Consequences to implement and explain:

- The total repair budget remains `sum(a) = B`.
- The derived bounds are `0.75*beta_i <= a_i <= 1.5*beta_i`; these introduce no extra settings.
- A HIGH repair can fall below beta. Neither HIGH nor LOW has a separately conserved budget or coefficient floor.
- All-HIGH and all-LOW pools can redistribute weight when their scores differ.
- An empty repair pool needs no correction. A singleton or any equal-score repair pool returns the reference coefficients beta.
- **For mixed HIGH/LOW pools, equal or zero scores must cancel the native binary HIGH bonus. They must not return the old K+ allocation.** `Q_L == 0` is not a reason to use the old HIGH-only fallback.

The same score can have a small range in real data. Record its effect without amplifying, recentering or rescaling it. Removing the binary HIGH bonus can move coefficients substantially toward beta even when u itself is small.

### Frozen surrounding method

Keep the target, architecture, decoding, native BF16 full-vocabulary FKL, existing FP32 PAIR and score/allocation arithmetic, C preservation, positional decay and response normalization. Direct loss remains on the preservation prefix plus current first error. Continuation positions provide allocation evidence and receive no direct token loss.

Keep block size 16, follower capacity 14, the original twelve predictor features and P0 scaler, cumulative history, and fixed predictor within each event. Preserve equal eligible-response -> block -> follower fitting weights over the joint cohort; weighted BCE plus `0.5 * 0.001 * ||coef||^2`; unpenalized intercept; CPU FP64 L-BFGS-B with existing initialization, maxiter 2000, gtol 1e-9 and ftol 1e-12; FP32 predictor inference. Preserve all other inherited training settings. Introduce no new tunable scalar, feature, role-balancing factor or predictor architecture.

## 4. Integrate the coefficients into the actual loss

Reuse the response reducer in `online_feedback/objective.py` and the six additive moments from `online_feedback/graded_continuation.py`.

```text
native_terms       = terms[:11]
preservation_terms = terms[11:15]
pair_terms         = terms[15:18]
continuation_terms = terms[18:]

continuation moments:
Q_H, U_H_FKL, U_H_PAIR, Q_L, U_L_FKL, U_L_PAIR

Q_H = sum_HIGH beta*u
Q_L = sum_LOW  beta*u
U_H_FKL  = sum_HIGH beta*u*FKL
U_H_PAIR = sum_HIGH beta*u*PAIR
U_L_FKL  = sum_LOW  beta*u*FKL
U_L_PAIR = sum_LOW  beta*u*PAIR
```

Detach beta, masks, scores and Q moments. Keep all four loss-weighted moments differentiable. Reuse native BF16 FKL rows and FP32 PAIR rows without recomputing vocabulary losses in another precision.

At the continuation hook, `N0` is the existing **C + native K+ + PAIR numerator, before any continuation correction or response normalization**. For nonempty repair pools, replace the continuation correction with:

```python
T_L = native_terms[7] + pair_terms[0]  # sum_LOW beta*(FKL + PAIR)
T_H = native_terms[8] + pair_terms[1]  # sum_HIGH beta*(FKL + PAIR)
U_L = U_L_FKL + U_L_PAIR
U_H = U_H_FKL + U_H_PAIR

B = native_metrics["kplus_W1"] + native_metrics["kplus_W2"]
Q = Q_L + Q_H
scale = 0.5 * B / (B + Q)
common_base = 0.5 + scale

c_L = native_metrics["kplus_coefficient1"]
c_H = native_metrics["kplus_coefficient2"]

correction = (
    (common_base - c_L) * T_L
    + (common_base - c_H) * T_H
    + scale * (U_L + U_H)
)
numerator = N0 + correction
```

For B = 0, return N0. For other neutral cases, preserve the semantics in Section 3; bypassing the correction is valid only when native coefficients already equal the required beta coefficients. The same final coefficient multiplies FKL and PAIR.

Let the existing objective apply its denominator once:

```text
D_R = selected prefix-plus-repair reference-weight sum + 1e-6
loss = numerator / D_R
```

Accumulate moments across all head chunks before response-wide allocation. Gradient accumulation over two responses does not merge their pools. A correction whose scalar value is zero may still have nonzero per-position derivatives; retain its graph. Checkpoint recomputation must rebuild differentiable moments, while diagnostic rows are collected only on the original forward.

### Focused implementation checks

Use small FP32 scalar FKL/PAIR leaves to check:

1. The factorized reducer equals the literal sum of the proposed coefficients times losses, and both sets of leaf gradients equal `a_i / D_R`.
2. Empty, singleton, equal-score mixed-role, all-HIGH, all-LOW and `Q_L == 0` cases behave as specified. Include zero-valued correction with nonzero per-position changes.
3. Holding beta/u fixed while changing role labels preserves the final result, after rebuilding the corresponding native baseline terms.
4. Whole-response and split-head-chunk reduction agree; EOS repairs without followers retain repair supervision with score zero.

Use existing FP32 tolerances. Native BF16 gradients are assessed through actual execution, not required to satisfy exact FP32 coefficient identities.

## 5. CPU replay before the GPU continuation

Reuse the shared-parent pre-E5 diagnostic observations retained by PR73, the saved J5 and corresponding CURRENT P5. No fitting or GPU work is needed for this replay.

On identical blocks, compute these allocation views:

| View | Purpose |
| --- | --- |
| Reference beta | Measure how much adaptive redistribution remains. |
| CURRENT | Retained P5 and original HIGH-only scoring/allocation. |
| JOINT_GATED | Joint J5 scores passed to the original HIGH-only allocator. |
| JOINT_SOFT | Joint J5 scores with PR73's tested graded LOW allocator. |
| COMMON_SCORE | The same joint scores with Section 3's formula. |

These are CPU coefficient views, not additional training arms. JOINT_GATED/JOINT_SOFT/COMMON_SCORE isolate allocation differences at fixed scores.

Report score zero fractions, quantiles and beta-weighted spread by role; coefficient-ratio quantiles; total budget; and moved mass `0.5*sum(abs(a-reference))/B` against beta and the other allocations. Report signed HIGH/LOW mass changes, singleton/equal-score prevalence and any LOW-versus-HIGH coefficient-ratio crossovers. Within each response, coefficient ratios must be nondecreasing in u, up to the existing FP32 tolerance; absolute coefficients also depend on beta.

These diagnostic pools contain at most 64 anchors per response. Production can sample more anchors, so replay coefficients are not exact production coefficients. Record production movement separately. Compression or large changes are findings to report, not reasons to tune the formula or add an outcome-dependent launch gate. Once implementation checks pass, proceed with the fixed two-event pilot.

## 6. Candidate-only lifecycle

Reuse PR73's `JointPredictorHistory`, collection and label-joining paths. Collect COMMON_SCORE's own verified feedback at each event, using the original OpenCode stream, two passes, microbatch 1 and accumulation 2.

| Event | Predictor deployed | Completed history used to fit it |
| --- | --- | --- |
| E5 | Saved J5 | Shared joint D_init + D4 |
| E6 | Newly fitted J6 | Shared joint seed + COMMON_SCORE's own D5 |

For each event, save eligible features and forecasts before training, run its 128 updates, then obtain post-event labels on the same diagnostic blocks. Preserve `label = int(post_event_prefix_length >= original_follower_position)`. Score the saved forecasts before appending labels and refitting. Install a fresh predictor object after E5 so cached device parameters use J6.

Reuse the original 64 diagnostic response selections and anchor procedure from `DIAGNOSTIC_INPUTS.json`. Do not regenerate selections by shortening the original stage list. Do not train on old arms' saved responses or import their D5/D6 labels. After E6, publish the own-history J7 for recovery only; E6 checkpoint metadata records J6 as actually deployed.

### Existing harness assumptions to adapt

- `campaign.before_kwargs` currently reads CURRENT E5/E6 `STATE.json` under the new run root. Read those files from the retained PR73 reference root for optional P5/P6 shadow predictions instead. No dummy CURRENT run is needed.
- Supply an explicit serving endpoint map: retained CURRENT E6 export and new COMMON_SCORE E6 export. Remove the assumption that both training status files live under the new root.
- Route `readout.score_predictions` through the new allocator. Replace the old `_check_coefficients` HIGH-floor assertion with total-budget conservation and the common 0.75/1.5 bounds.
- Update arm names, coefficient summaries and history metadata consistently. Keep original predictors as diagnostic shadows only; they do not affect candidate training or fitting.

### Native first-update observation

During scheduled update **513**, reuse the existing probe for `layers.0.self_attn.k_proj.weight` at `response_mean_pre_clip`. Save its gradient, before/after parameter values and input/anchor metadata.

Compare to retained `arms/CURRENT/trainer/FIRST_UPDATE_PROBE.pt` when its parent state, first two responses, anchors and observation point match. If the historical tensor is unavailable, report that comparison as unavailable and continue. No baseline optimizer updates are added for this probe. An unchanged single matrix does not establish that the whole model was unchanged.

## 7. Fresh paired serving, using the retained baseline

Measure only the final E6 exports. Reuse the existing evaluator with:

- Original 128 development requests and two disjoint warmup requests.
- Three repeats, each split into two ordered groups of 64 requests.
- Both endpoints per group; alternate first position by `(repeat + group) % 2`.
- Two warmups after each activation.
- **12 activations / 768 scored generations / 24 warmups**, on the same physical devices.A, with devices.B quiet.

Keep BF16, FA3, greedy decoding, block size 16, max_new_tokens 2048, logical context 4096 / physical context 4112, concurrency 1, feedback capture disabled, and the inherited CUDA-graph/cache policy. The predictor is not invoked during serving. Retain ordinary canonical token/EOS agreement checks.

Historical CURRENT/JOINT_SOFT results remain useful for context and matched deterministic call-count comparisons. The primary latency comparison uses fresh CURRENT and COMMON_SCORE timing together. Do not treat historical JOINT_SOFT latency and new candidate latency as a contemporaneous paired measurement. A third serving arm is unnecessary for this pilot.

## 8. Report and decision

### Serving outcome

Average repeats within each request, then calculate:

```text
latency_degradation_percent =
  100 * (sum(mean_request_time_COMMON_SCORE) /
         sum(mean_request_time_CURRENT) - 1)
```

Use the inherited 10,000 paired whole-request bootstrap draws, PCG64 seed 20261201, and 95% intervals, with common draws across metrics. Report request latency, native generation/cache/residual time, verification calls, net calls saved, request wins/losses/ties, native acceptance per call and repeat totals. Distinguish native acceptance, stop-clipped acceptance and committed progress. Count one validated deterministic trajectory per request; repeats are timing observations.

Apply the user's **+0.1% observed request-latency degradation tolerance** to the point estimate. Report uncertainty separately. An interval extending above +0.1% leaves that bound unresolved even when the observed result passes.

### Mechanism outcome

Report actual production-pool movement against beta, native K+, and JOINT_GATED/JOINT_SOFT allocations computed on the same candidate scores. Give HIGH/LOW coefficient distributions and signed mass changes using total repair budget as denominator. These group masses are descriptive, not invariants.

Retain before/after prefix gain, useful repair and lost-prefix readouts; the first-update BF16 probe; predictor versions/cohort sizes; LOW forecast losses against the past-LOW constant; and joint HIGH forecasts versus retained P5/P6 shadows on the candidate's same features/outcomes. Reuse existing hierarchical weighting and 2,000 whole-response draws for forecast intervals, stratified by event when pooled.

Explain comparison scope: COMMON_SCORE versus CURRENT changes both the predictor cohort and allocation relative to that baseline. The same-score CPU/replay views isolate the allocator. Relative to PR73 JOINT_SOFT, the initial predictor recipe is the same and only allocation changes; subsequent feedback and fitted models can naturally diverge.

Record feedback, teacher preparation, training, diagnostic, predictor-fit and serving costs separately. This is one two-event development trajectory on a reused panel, not full-run or across-domain validation.

### Decision and completion

- **Keep provisionally:** correct implementation and observed request-latency degradation at or below +0.1%; explain whether calls and learning diagnostics support the result and what remains uncertain.
- **Retain CURRENT:** the candidate exceeds the observed tolerance; report its useful findings without adjusting the formula within this run.
- **Inconclusive:** an unresolved implementation or measurement problem prevents comparison. Fix ordinary integration errors and resume the specified experiment when feasible.

Publish the code and compact report in a draft PR. Include CPU replay tables, actual allocation activity, event/predictor summaries, first-update observations, per-request and per-repeat serving tables, confidence intervals, costs and endpoint/run metadata. Retain the candidate E6 export/recovery state, cumulative history, J7 publication and compact diagnostic records. Reuse normal event-local teacher-feature cleanup once labels and recovery are saved.

Provide one runnable entry point with shared-root, reference-root and output-root arguments. Record revision and input paths once, reuse existing checks and reporting utilities, and concentrate work on the scientific intervention and matched evaluation. Stop after publishing this result.

## Source references

- [PR73 final report](https://github.com/ToxicMinhao/Online-Speculative-decoding-test/blob/c1bfede1ad749388c3da082ad052bc156e585be3/DFlash-Online/reports/dflash_adapt_low_continuation_gpu_20261201/pilot_001/REPORT.md)
- [PR73 retained endpoints](https://github.com/ToxicMinhao/Online-Speculative-decoding-test/blob/c1bfede1ad749388c3da082ad052bc156e585be3/DFlash-Online/reports/dflash_adapt_low_continuation_gpu_20261201/pilot_001/ENDPOINTS.json)
- [PR73 run protocol](https://github.com/ToxicMinhao/Online-Speculative-decoding-test/blob/c1bfede1ad749388c3da082ad052bc156e585be3/DFlash-Online/reports/dflash_adapt_low_continuation_gpu_20261201/pilot_001/RUN.json)
- [Implemented score and reducer](https://github.com/ToxicMinhao/Online-Speculative-decoding-test/blob/c1bfede1ad749388c3da082ad052bc156e585be3/DFlash-Online/online_feedback/graded_continuation.py)
- [Native objective](https://github.com/ToxicMinhao/Online-Speculative-decoding-test/blob/c1bfede1ad749388c3da082ad052bc156e585be3/DFlash-Online/online_feedback/objective.py)
- [PR72 joint model artifacts](https://github.com/ToxicMinhao/Online-Speculative-decoding-test/blob/6ce55605963aa2ec2dcbf5af41f03fd5c0f39a1e/DFlash-Online/reports/dflash_adapt_low_continuation_cpu_20261201/cpu_001/MODELS.json)
