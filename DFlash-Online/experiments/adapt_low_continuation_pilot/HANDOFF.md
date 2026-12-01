# Codex handoff: graded LOW-continuation GPU pilot

**Project:** Online speculative decoding / ACL 2027  
**Date:** 2026-12-01  
**Action:** Implement the PR72 extension in the native training objective, run the two-arm/two-event pilot below on A800, evaluate both final checkpoints, and publish the results. Proceed through implementation, execution and reporting without another routine confirmation.

## 1. Experiment and stopping point

Compare exactly two arms:

| Arm | Predictor and repair allocation |
| --- | --- |
| CURRENT | Current cumulative ADAPT: HIGH-only predictor cohort and existing HIGH-only continuation allocation. |
| JOINT_SOFT | PR72 joint HIGH+LOW predictor and the exact graded LOW eligibility/repair allocation tested in that CPU experiment. |

Start both from the same retained shared E4 checkpoint. Run E5 and E6, each with 128 optimizer updates per arm. E5 tests the new allocation; E6 also tests one predictor refresh using that arm's own completed feedback.

**New work: 256 updates / 512 presentations per arm; 512 updates / 1,024 presentations across both arms.** Final counters are E6 / 768 cumulative updates / 1,536 cumulative presentations per arm. Preserve the original 7,424-update learning-rate horizon.

Measure only the final E6 endpoints on the existing development panel. Finish with the report and a retain/reject/inconclusive recommendation. The full 58-event campaign and additional algorithm variants are outside this pilot.

PR72 established useful LOW prediction and a 0.11639% repair-budget redistribution, alongside slightly worse HIGH forecasts. This pilot asks whether that trade-off helps actual BF16 training and serving. Freeze the formula and fitting recipe now; introduce no new model hyperparameter.

## 2. Code, locations and hardware

Repository: ToxicMinhao/Online-Speculative-decoding-test  
Start from PR72 publication **6ce55605963aa2ec2dcbf5af41f03fd5c0f39a1e**. PR72's execution was 1a2da7d; the publication contains its final model/table artifacts.

Suggested locations:

~~~text
branch: codex/adapt-low-continuation-gpu-20261201
code:   DFlash-Online/experiments/adapt_low_continuation_pilot/
report: DFlash-Online/reports/dflash_adapt_low_continuation_gpu_20261201/pilot_001/
run:    /data/sources/minhao/runs/dflash_adapt_low_continuation_gpu_20261201/pilot_001/
~~~

Reuse the lifecycle in adapt_cumulative_pilot and adapt_online_refresh_pilot, PR72's adapt_low_continuation_cpu scorer/records, and the existing two-arm serving evaluator.

Use the established A800 environment:

~~~text
/data/conda_envs/minhao/dflash_specforge_20261022/bin/python
/data/sources/minhao/EAGLE_SPEC/setup/a800/a800_env.sh
~~~

Each training arm uses the existing two-card layout: devices.A for feedback/teacher preparation and devices.B for drafter training. Execute CURRENT E5–E6, then JOINT_SOFT E5–E6. Run final paired serving on devices.A with devices.B quiet. This is the inherited layout, not one concurrently trained arm per GPU.

Keep preparation lightweight: record the execution revision and input paths once, reuse existing runtime/resource handling, and focus verification on the new loss, predictor lifecycle and matched comparison.

## 3. Restore the common E4 state

Shared root:

~~~text
/data/sources/minhao/runs/dflash_adapt_online_refresh_20261130/pilot_001/
~~~

Use:

~~~text
arms/BOOTSTRAP/trainer/events/event_004/training_state.pt
arms/BOOTSTRAP/trainer/events/event_004/export
arms/BOOTSTRAP/events/event_004/PREDICTOR_PUBLICATION.json
sealed/PLAN.json
sealed/ADAPT.yaml
sealed/DIAGNOSTIC_INPUTS.json
~~~

Restore the same draft weights, warm Adam state, scheduler, RNG and event history for both arms: **512 updates / 1,024 presentations / completed E4**. Reuse the original OpenCodeInstruct stream, optimizer, native shuffle/anchors, two passes, microbatch 1 and accumulation 2.

The E4 snapshot correctly records P0, which was used during E4. Preserve that historical record; initialize each arm's E5 predictor separately as below. The shared bootstrap is already complete and is not rerun.

### CURRENT initialization

Import the full private E4 PREDICTOR_PUBLICATION.json through the existing cumulative-history import. Install its actual **P5** before E5.

Initial history is D_init + D4, HIGH-only: **3,200 follower rows** (2,234 + 966). D_init is one historical calibration transition; it is not events 0–3 combined.

### JOINT_SOFT initialization

Load:

~~~text
DFlash-Online/reports/dflash_adapt_low_continuation_cpu_20261201/cpu_001/MODELS.json
~~~

Select only the entry with evaluation_transition == D5 and use its joint_model exactly. Call this candidate seed J5 in experiment metadata.

It was fitted on completed D_init + D4 only: **9,817 rows / 4,043 blocks / 192 responses**, consisting of 3,200 HIGH and 6,617 LOW rows.

Reconstruct those expanded seed rows using PR72's records._load_transition / expanded_block from:

~~~text
D_init:
 /data/sources/minhao/runs/dflash_continuation_value_diagnostic_20261126/diagnostic_001/

D4:
 /data/sources/minhao/runs/dflash_adapt_online_refresh_20261130/pilot_001/
 arms/BOOTSTRAP/events/event_004/diagnostics/
~~~

Load only D_init and D4. PR72's all-transition loader also loads historical D5–D7, which are not part of this new pilot's initial history. Likewise, PR72's D6/D7 fitted models are not candidate continuation models for this run.

Use a joint-history schema that records the expanded seed rows, original P0 scaler, J5 and cumulative retention. The existing HIGH-only history class hardcodes its old cohort counts. Preserve occurrence/source identities without double namespacing. No record should imply that J5 was deployed during the historical E4 event.

## 4. Freeze the scientific choices

Retain:

- Fixed target and the existing DFlash architecture/decoder.
- Native BF16 drafter, full-vocabulary FKL and warm optimizer path.
- Existing FP32 PAIR and continuation-score/allocation arithmetic.
- C preservation, K+ reference structure, PAIR objective and direct supervision on prefix plus first error.
- Gamma 7 positional decay, eta 0.5 repair interpolation, block size 16 and follower capacity 14.
- Original twelve predictor features and P0's fixed means/scales.
- Equal eligible-response -> block -> follower fitting weights over each arm's cohort.
- Weighted BCE + 0.5 * 0.001 * squared coefficient norm, unpenalized intercept.
- CPU FP64 L-BFGS-B with inherited initialization, maxiter=2000, gtol=1e-9 and ftol=1e-12; FP32 predictor inference.
- Cumulative completed-event history, fixed predictor within an event, fresh predictor object at the next event boundary.

For JOINT, use the inherited weighting hierarchy across the combined HIGH+LOW cohort. Add no role-balancing coefficient, new feature, extra clipping, temperature, forgetting factor or score amplification.

## 5. Port the exact PR72 candidate into training

### 5.1 Score and coefficient reference

Use native correctness, including ties. The added eligible positions are currently correct followers beyond the initial correct run in LOW blocks. Keep the original HIGH/LOW classification for reporting and allocation.

~~~text
u = old_TAIL_score
    + sum_eligible(carried_correct_support / error_count * predictor_probability) / 14

error_count includes the original first error.
carried_correct_support is the minimum over correct followers through the position.
Errors increment the count but do not reset that minimum.
~~~

PR72's generalized_scores_from_margins is the reference. Port its position tensors to the input device. Preserve the existing production old_scores arithmetic and feature definitions. Extend the returned shared_score bound to include LOW undiscounted credit; the CPU helper inherits the old HIGH-only diagnostic value.

For each response's repair pool:

~~~text
beta_i = exp(-(e_i-1)/7)
B = sum beta_i
W_H = sum_HIGH beta_i
Q_H = sum_HIGH beta_i*u_i
Q_L = sum_LOW beta_i*u_i
g_i = 1 for HIGH, u_i for LOW
mean_g = (W_H + Q_L) / B

a_base_i = beta_i * (0.5 + 0.5*(1+g_i)/(1+mean_g))

c_H_new = 0.5 + 1/(1+mean_g)
kappa = min(c_H_new - 1, 1.5 - c_H_new)
mean_u_H = Q_H / W_H

a_HIGH_i = a_base_i + kappa*beta_i*(u_i-mean_u_H)
a_LOW_i = a_base_i
~~~

Omit the centered term for empty, singleton or equal-score HIGH pools. Empty repair pools have no correction. Singleton repair pools and all-LOW/equal-score pools return reference coefficients. When Q_L is zero, take the existing HIGH-only continuation path at the same HIGH scores; all-HIGH responses thereby retain current behavior.

Required coefficient identities remain:

~~~text
sum a_i = B
0.75*beta_i <= a_i <= 1.5*beta_i
beta_i <= a_i <= 1.5*beta_i on HIGH
~~~

LOW/HIGH may exchange mass inside the repair pool. Preservation pools and the total repair budget remain unchanged.

### 5.2 Apply the allocation to the differentiable objective

Positive LOW scores alone do not implement the intervention. JOINT_SOFT must replace the current continuation correction in the native response-level loss.

At the continuation hook in online_feedback/objective.py, the existing numerator already contains C + K+ + PAIR, before response normalization. The term layout is:

~~~text
native_terms       = terms[:11]
preservation_terms = terms[11:15]
pair_terms         = terms[15:18]
continuation_terms = terms[18:]
~~~

CURRENT keeps its existing three continuation moments. JOINT can supply six additive moments per chunk:

~~~text
(Q_H, U_H_FKL, U_H_PAIR, Q_L, U_L_FKL, U_L_PAIR)

Q_H = sum_HIGH beta*u
Q_L = sum_LOW  beta*u
U_H_FKL  = sum_HIGH beta*u*FKL
U_H_PAIR = sum_HIGH beta*u*PAIR
U_L_FKL  = sum_LOW  beta*u*FKL
U_L_PAIR = sum_LOW  beta*u*PAIR
~~~

Detach scores, reference weights, masks and Q moments. Keep all four loss-weighted moments differentiable. Reuse the existing BF16 FKL rows and FP32 PAIR rows; do not recompute full-vocabulary FKL in another precision.

After accumulating the complete response, form:

~~~python
T_L = native_terms[7] + pair_terms[0]   # sum_LOW beta*(FKL+PAIR)
T_H = native_terms[8] + pair_terms[1]   # sum_HIGH beta*(FKL+PAIR)
U_L = U_L_FKL + U_L_PAIR
U_H = U_H_FKL + U_H_PAIR

c_L_old = native_metrics["kplus_coefficient1"]
c_H_old = native_metrics["kplus_coefficient2"]
W_L = native_metrics["kplus_W1"]
W_H = native_metrics["kplus_W2"]

mean_g = (W_H + Q_L) / (W_L + W_H)
scale = 0.5 / (1 + mean_g)             # derived; not a new parameter
c_L_new = 0.5 + scale
c_H_new = 0.5 + 2*scale

correction = (
    (c_L_new - c_L_old)*T_L
    + (c_H_new - c_H_old)*T_H
    + scale*U_L
)
# Add only when the HIGH centered term is non-neutral:
correction += kappa*(U_H - mean_u_H*T_H)

numerator = native_C_Kplus_PAIR_numerator + correction
~~~

Take the neutral paths described above before this general formula. A singleton HIGH does not neutralize a mixed response with positive LOW credit; it only removes the centered HIGH term.

This correction replaces the old continuation correction; it is not added on top of it. Let objective.py apply its original single denominator:

~~~text
D_R = selected prefix-plus-first-error reference-weight sum + 1e-6
loss = numerator / D_R
~~~

The same final coefficient must act on FKL and PAIR. Preserve C's numerator and budgets. Form moments over the existing chunks, then reduce over the whole response, rather than allocating chunk by chunk. A scalar correction equal to zero is not a reason to omit its gradient graph.

Keep compact diagnostic collection restricted to the original forward, as the current _collecting mechanism does. Checkpoint recomputation still reconstructs differentiable moments, without duplicating diagnostic rows. Update HIGH-only summary assumptions so movement is reported against the complete repair budget.

## 6. Native execution checks with minimal extra work

Before the campaign, check the new reducer on small FP32 scalar FKL/PAIR leaves as a mathematical reference: its derivatives with respect to both losses must match the PR72 coefficient divided by D_R within FP32 tolerance. Include positive LOW credit and a neutral path. Reuse PR72's existing score/coefficient fixtures. Native BF16 execution is assessed separately below; quantized BF16 leaf gradients need not exactly equal FP32 coefficients.

During the **first scheduled optimizer update of each arm**, record:

- The actual input/anchor identities and repair coefficient movement.
- The gradient for one named trainable projection matrix in the first transformer block, selected before inspecting outcomes.
- That matrix's values after the optimizer step.

Use the same observation point relative to native clipping in both arms. Compare matching first-update data/RNG, gradient differences and changed BF16 parameter elements. This uses the scheduled updates and adds no extra optimizer step.

This probe provides direct execution evidence when differences are observed. An unchanged probe matrix alone does not establish that the entire model is unchanged; report it and complete the fixed two-event pilot. Keep native precision and the specified coefficient scale.

Routine integration errors should be fixed and execution resumed. A nonfinite objective or invalid decoding output is an experiment failure to diagnose, not a reason to silently change the scientific formula.

## 7. Run two events with each arm's own feedback

| Event | Original zero-based stream indices | New updates per arm | New presentations per arm | Final cumulative updates |
| --- | --- | ---: | ---: | ---: |
| E5 | 512–639 | 128 | 256 | 640 |
| E6 | 640–767 | 128 | 256 | 768 |

For each arm and event:

1. Generate that arm's verified responses using its current draft; prepare teacher features through the native path.
2. Reuse the original 64 diagnostic input selections for the event from PR70's DIAGNOSTIC_INPUTS.json. Preserve the existing diagnostic anchor seed/procedure and RNG isolation.
3. Before training, save compact all-position predictions/margins, the eligible feature vectors and their predictor probabilities.
4. Train the original 128 updates / 256 presentations using native shuffle and sampled anchors.
5. Read the same diagnostic response/anchor blocks afterward and attach target = int(post_event_prefix_length >= original_follower_position).
6. Score the saved forecasts before appending those labels.
7. Add the arm's own completed transition to its cumulative history and fit the next predictor.

CURRENT's fitting cohort remains HIGH-only; JOINT uses HIGH+LOW. The predictor version schedule is:

| Arm/event | Model used during training | History used to fit it |
| --- | --- | --- |
| CURRENT E5 | actual P5 | shared HIGH D_init + D4 |
| JOINT E5 | saved J5 from PR72's D5 stage | shared expanded D_init + D4 |
| CURRENT E6 | freshly fitted P6 | shared HIGH seed + own CURRENT D5 |
| JOINT E6 | freshly fitted J6 | shared expanded seed + own JOINT D5 |

Install a new predictor object after E5 so cached device parameters are refreshed. Never use another arm's new labels or PR71/PR72's historical future D5/D6 fits in this continuation.

Use the J prefix consistently in the joint history's requested_version, version and versions map; the inherited history formatter hardcodes P. This distinguishes arm metadata without changing the estimator.

After E6, save the completed history and inexpensive next-event P7/J7 publication for recovery. E6 checkpoints record P6/J6, which were actually used. No E7 training occurs.

### Required lifecycle adaptations

Create a focused experiment wrapper for CURRENT and JOINT_SOFT, events (5,6), final counters (768,1536,6).

Reuse the cumulative restoration pattern, but give JOINT its own initial model/history schema. Existing wrappers hardcode CUMULATIVE or ONLINE/FROZEN, HIGH cohort sizes, published P5 equality and final E7; adapt these assumptions explicitly for this pilot. Both arms perform cumulative updates.

The candidate's pre-event readout and post-event label join must be expanded too. Existing score_predictions/complete_transition use HIGH-only keys. Reuse PR72 feature/eligibility definitions to save JOINT forecasts before training, then join child labels to those saved rows. Do not regenerate diagnostic response selections by shortening choose_inputs()'s original stage list.

The complete work budget is 512 feedback generations, 512 teacher-preparation responses, 512 Adam updates and 1,024 training presentations. Before/after diagnostics require at most 512 response forwards across both arms and events.

## 8. Final serving comparison

Freshly measure both E6 endpoints together. Reuse the two-arm evaluator from adapt_online_refresh_pilot/serving.py and repair_conditional_kl_pilot/evaluation.py; PR71's single-arm historical timing comparison is not the primary evaluator here.

Schedule:

- Original 128 development requests and two original disjoint warmup requests.
- Three repeats; two ordered groups of 64 requests per repeat.
- For each group, run both checkpoints, alternating first position by (repeat + group) % 2.
- Two warmups after each activation, then the group's 64 scored requests.
- Total: **12 activations, 768 scored generations and 24 warmups**.
- Both checkpoints run on the same physical devices.A with devices.B quiet.

Keep the inherited context limit 4096, block size 16, maximum generation 2048, greedy runtime, EOS handling, prompts and canonical target references. Retain normal output/termination agreement checks. The predictor is not part of serving.

Evaluate only the final E6 exports. E5 supplies training/predictor diagnostics; a separate E5 serving sweep is unnecessary.

## 9. Measurements and interpretation

### Serving: primary decision

Average three repeats within each request before aggregation. Use:

~~~text
latency_degradation_percent =
  100 * (sum(mean_request_time_JOINT_SOFT) /
         sum(mean_request_time_CURRENT) - 1)
~~~

Positive means slower. Use 10,000 paired whole-request bootstrap draws, PCG64 seed 20261201, for 95% intervals, with the same draws across metrics. Reuse the current request-reduction definitions.

Report:

- Complete request time and the paired degradation/improvement.
- Native generation time, cache maintenance and residual request time.
- Verification calls and net calls saved; request-wise wins/regressions/ties.
- Native accepted draft tokens per call; keep stop-clipped acceptance and committed progress distinct.
- Repeat-total timing and exact output/termination agreement.

Use one deterministic trajectory per request for call totals. Repeated timings are not independent acceptance samples.

Apply the user's **+0.1% observed request-latency tolerance** to the point estimate. Separately show what the interval permits. A point estimate within tolerance can support provisional retention; if its upper interval exceeds +0.1%, the bound remains statistically unresolved.

### Mechanism: explain the result

Per arm/event, report:

- Actual training-pool coefficient movement and HIGH-to-LOW transfer, with repair budget as denominator.
- LOW increased/decreased coefficients; all-LOW pool frequency and behavior if encountered.
- Native BF16 first-update probe results.
- Matched pre/post prefix progress, useful repair and prefix losses, split descriptively by the original HIGH/LOW role.
- LOW reachability log loss/Brier against that arm's past-LOW constant for JOINT.
- Predictor versions, fitting cohort sizes, cumulative membership and fit status.

To assess the HIGH forecasting trade-off without mixing outcomes from different trajectories, evaluate the corresponding CURRENT P5/P6 as a cheap shadow predictor on JOINT's saved pre-event HIGH features, alongside J5/J6. Use JOINT's same post-event labels for both. Neither shadow prediction affects allocation or fitting. Report paired HIGH losses on these shared rows; label direct arm-to-arm outcome summaries as trajectory comparisons.

Use the existing hierarchical weighting and 2,000 whole-response draws for forecast intervals, stratified by event when pooled. Keep intervals conditional on this pilot and these fitted trajectories.

The CPU report's 64-anchor diagnostic pools are not the same as full training pools. Distinguish diagnostic replay statistics from coefficients recorded during actual training.

Record feedback, teacher preparation, training, readout, predictor-fit and final serving costs separately. Serving performance is the primary decision; do not turn it into a training-inclusive speedup claim.

## 10. Execution, publication and retained artifacts

Provide one command that prepares the small run, executes CURRENT then JOINT_SOFT, measures both endpoints, and writes the report. A suitable interface is:

~~~bash
/data/conda_envs/minhao/dflash_specforge_20261022/bin/python \
-m experiments.adapt_low_continuation_pilot.run \
--shared-root /data/sources/minhao/runs/dflash_adapt_online_refresh_20261130/pilot_001 \
--cpu-root /data/sources/minhao/runs/dflash_adapt_low_continuation_cpu_20261201/cpu_001 \
--root /data/sources/minhao/runs/dflash_adapt_low_continuation_gpu_20261201/pilot_001
~~~

Implement these arguments or document the exact equivalent using existing launch stages. Use the existing environment/device setup rather than imposing one global CUDA mask on both training and feedback.

Publish a draft PR with the implementation and:

~~~text
REPORT.md
SERVING_SUMMARY.json
PER_REQUEST.csv
ALL_REPEATS.csv
EVENT_SUMMARY.csv
PREDICTIVE_METRICS.csv
ALLOCATION_ACTIVITY.csv
FIRST_UPDATE_PROBE.json
PREDICTOR_EVENTS.csv
COSTS.json
ENDPOINTS.json
RUN.json
~~~

Include predictor snapshots and numeric forecast tables needed to understand the metrics. Retain both final E6 recovery states/exports, their predictor histories/next-event publications and compact before/after observations. Reuse event-local teacher-feature cleanup after labels and recovery are saved.

The report should lead with one of:

- **Keep provisionally:** the serving point estimate meets the user's tolerance and the supporting acceptance/repair evidence makes the trade-off reasonable.
- **Keep current cumulative ADAPT:** the candidate exceeds the practical tolerance or shows an adverse net intervention.
- **Inconclusive:** timing, implementation or coverage prevents a useful comparison.

State uncertainty and any disagreement between latency, calls and learning diagnostics. Do not add variants, tune the method or extend the run to obtain a preferred outcome. Stop after publishing this two-event result.

## Source references

- PR72 report and model artifacts: https://github.com/ToxicMinhao/Online-Speculative-decoding-test/blob/6ce55605963aa2ec2dcbf5af41f03fd5c0f39a1e/DFlash-Online/reports/dflash_adapt_low_continuation_cpu_20261201/cpu_001/REPORT.md
- PR72 coefficient reference: https://github.com/ToxicMinhao/Online-Speculative-decoding-test/blob/6ce55605963aa2ec2dcbf5af41f03fd5c0f39a1e/DFlash-Online/experiments/adapt_low_continuation_cpu/allocation.py
- Native objective integration: https://github.com/ToxicMinhao/Online-Speculative-decoding-test/blob/6ce55605963aa2ec2dcbf5af41f03fd5c0f39a1e/DFlash-Online/online_feedback/objective.py
- Existing response correction: https://github.com/ToxicMinhao/Online-Speculative-decoding-test/blob/6ce55605963aa2ec2dcbf5af41f03fd5c0f39a1e/DFlash-Online/online_feedback/continuation_repair.py
- Existing two-arm serving: https://github.com/ToxicMinhao/Online-Speculative-decoding-test/blob/6ce55605963aa2ec2dcbf5af41f03fd5c0f39a1e/DFlash-Online/experiments/adapt_online_refresh_pilot/serving.py

