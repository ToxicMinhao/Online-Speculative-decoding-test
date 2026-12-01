# Codex handoff: ADAPT LOW-continuation CPU experiment

**Project:** Online speculative decoding / ACL 2027  
**Date:** 2026-12-01  
**Action:** Implement and run the CPU experiment below, publish the analysis code, tables and a concise report, then return the result. Proceed through these steps without another routine confirmation.  
**Scope:** One proposed extension, evaluated on retained observations. This handoff ends at the CPU report; GPU training is the subsequent decision.

## 1. Question and proposed change

Current cumulative ADAPT values later correct predictions only when the immediate successor of the first error is correct (HIGH). We want LOW blocks such as X -> X -> correct to earn graded continuation credit, while retaining the existing preference for immediate agreement.

Answer three questions:

1. Can the same predictor design distinguish LOW continuation reachability better than a constant estimate?
2. Does adding LOW fitting examples damage prediction on the existing HIGH cohort?
3. Does graded LOW eligibility produce useful, restrained changes to actual repair coefficients, including responses containing only LOW repairs?

Use the existing twelve features, fixed original scaler, fitting settings, cumulative history, score construction and allocation strength. The experiment introduces no additional model hyperparameter. Keep C, PAIR, direct-loss support, positional decay and decoding unchanged.

Run on A800 CPU with compact JSON records only. Two CPU threads are sufficient. No model forwards, checkpoint loading, optimizer steps or serving generations are needed. Keep implementation work in the new experiment directory. Record the code revision and input locations once; concentrate the report on findings.

Suggested locations:

~~~text
branch: codex/adapt-low-continuation-cpu-20261201
code:   DFlash-Online/experiments/adapt_low_continuation_cpu/
report: DFlash-Online/reports/dflash_adapt_low_continuation_cpu_20261201/cpu_001/
run:    /data/sources/minhao/runs/dflash_adapt_low_continuation_cpu_20261201/cpu_001/
~~~

## 2. Starting implementation and retained data

Repository: ToxicMinhao/Online-Speculative-decoding-test  
Scientific reference: PR71 publication **e7ce43359836065af41669fc665eb1872dfc6cd9**.

Reuse these modules under DFlash-Online:

~~~text
experiments/continuation_credit_cpu/records.py
experiments/continuation_credit_cpu/prediction.py
experiments/adapt_online_refresh_pilot/predictor.py
experiments/adapt_online_refresh_pilot/readout.py
experiments/adaptive_continuation_pilot/readout.py
experiments/adaptive_continuation_pilot/discount.py
online_feedback/adaptive_continuation.py
online_feedback/continuation_repair.py
online_feedback/kplus.py
~~~

### Historical initialization: D_init, internally D0

~~~text
/data/sources/minhao/runs/dflash_continuation_value_diagnostic_20261126/diagnostic_001/
~~~

Read CONTRACT.json and its features list. Each binding identifies the original anchors, response ordinal and physical shard. Paired records are:

~~~text
primary/gpu{physical_shard}/parent/{ordinal:03d}.json
primary/gpu{physical_shard}/child/{ordinal:03d}.json
~~~

This is one historical transition, not a union of events 0–3. It has 128 responses and 8,192 blocks: 2,114 HIGH, 4,215 LOW and 1,863 no-error. The existing HIGH follower cohort has 2,234 rows; the new LOW cohort must be reconstructed from the compact positions.

### Shared completed D4

~~~text
/data/sources/minhao/runs/dflash_adapt_online_refresh_20261130/pilot_001/arms/BOOTSTRAP/events/event_004/diagnostics/
~~~

### CUMULATIVE D5, D6 and D7

~~~text
/data/sources/minhao/runs/dflash_adapt_cumulative_20261130/pilot_001/arms/CUMULATIVE/events/event_005/diagnostics/
/data/sources/minhao/runs/dflash_adapt_cumulative_20261130/pilot_001/arms/CUMULATIVE/events/event_006/diagnostics/
/data/sources/minhao/runs/dflash_adapt_cumulative_20261130/pilot_001/arms/CUMULATIVE/events/event_007/diagnostics/
~~~

Each event directory contains:

~~~text
BINDINGS.json
before/{ordinal:03d}.json
after/{ordinal:03d}.json
~~~

Use every recorded response and anchor. Each event has 64 selected responses and at most 64 anchors per response. Use shared D4 once and CUMULATIVE D5–D7 only.

These compact records retain all valid positions, including LOW. Public FORECAST_FOLLOWERS.csv files contain only old HIGH-eligible rows and cannot supply the missing LOW examples.

### Predictor references

Original P0/scaler:

~~~text
/data/sources/minhao/runs/dflash_adapt_cumulative_20261130/pilot_001/sealed/DISCOUNT_MODEL.json
~~~

Published P0, P5, P6 and P7 are also available at the scientific reference under:

~~~text
DFlash-Online/reports/dflash_adapt_cumulative_20261130/pilot_001/
~~~

P5, P6 and P7 are the actual HIGH-only cumulative predictors used for events 5, 6 and 7. Use them for the CURRENT comparison.

A small loader for bindings and paired compact records is sufficient. Existing readout.load_stage is reusable, but also loads old HIGH forecast files. Existing complete_transition enforces HIGH-only follower identities, and load_historical_bucket enforces the old HIGH-only cohort size. Build the expanded cohort in this experiment rather than changing those campaign-specific assumptions.

If a directory has moved, resolve it from retained plans/publications. If paired records are unavailable, finish the supported portions and state the missing chronological coverage. Reconstructing absent observations with GPU readouts is outside this CPU experiment.

## 3. Reconstruct examples from pre-event positions

Pair each before/after block by its recorded response identity and anchor. Use the parent's canonical labels, validity, predictions and margins for every feature; use the child's matching-prefix length only for the target.

Slot 0 is the anchor. Valid prediction slots are 1..m, including canonical EOS and excluding padding and post-EOS positions. Correctness comes from the saved native argmax identity, including tied predictions.

For a parent block with an error:

~~~text
e = first mismatch
L = e - 1
r = number of consecutive correct followers immediately after e
K = e + r
n = m - e
HIGH = (r > 0)
LOW = (r == 0)
child_L = child's full matching-prefix length
~~~

The new predictor cohort consists of every parent-correct follower j > K in either HIGH or LOW. For HIGH, this preserves existing eligibility. For LOW, K=e, so it admits all currently correct followers after the initial adjacent errors.

Label each follower:

~~~python
target = int(child_L >= j)
~~~

Retain zero labels and prefix regressions. A block with no eligible follower contributes to allocation/coverage reporting, but not to predictor fitting. A no-error block contributes to preservation/normalization statistics, but has no repair coefficient.

Reuse the current scalar feature definitions and ordering:

~~~text
e
r
n
distance = j - e
error_count through j, including the original first error
u_old
w = carried minimum support over correct followers through j
log1p_first_error_deficit
log1p_prefix_margin
empty_prefix
log1p_later_mean_deficit
log1p_later_max_deficit
~~~

An error deficit is max(0, -margin). Later-error statistics cover wrong followers in (e,j]. Prefix margin is the minimum nonnegative margin over the original matching prefix, or zero for an empty prefix.

Use prediction._features(rows, severity=True) on raw scalar rows, or construct the identical production feature vector directly. Apply log1p once. HIGH/LOW is reporting metadata; it is not an extra predictor feature.

Preserve source_record_id and source_index. Namespace fitting occurrences by transition and original response, as make_bucket does. D_init uses source indices 128–255, D4 selects from 384–511, and D5–D7 select from 512–895 in consecutive 128-request windows. Keep the original request identity for grouped evaluation.

## 4. Frozen estimator and chronological replay

Use fixed_scaler_fit with P0's original means/scales:

- Same twelve inputs plus intercept.
- Same equal eligible-response, then equal-block, then equal-follower weighting; normalize fitting weights to sum to one.
- Fit HIGH and LOW together using the inherited hierarchy across the combined cohort. Add no separate role-balancing coefficient.
- Weighted mean BCE + 0.5 * 0.001 * squared coefficient norm; intercept unpenalized.
- CPU FP64 L-BFGS-B, maxiter=2000, gtol=1e-9, ftol=1e-12.
- Same zero coefficient initialization and intercept from weighted training prevalence.
- Existing FP32 inference through FrozenDiscount or the matching predict_discount reference.

The replay is:

| Evaluation transition | Joint predictor fitting data | CURRENT reference |
| --- | --- | --- |
| D5 | D_init + D4 | Published P5 |
| D6 | D_init + D4 + D5 | Published P6 |
| D7 | D_init + D4 + D5 + D6 | Published P7 |

At each stage, fit using earlier completed transitions, score the held-out transition, save its predictions and metrics, then append its labels for the next stage. Fit three joint models. D7 is the final evaluation; fitting a new post-D7 model is unnecessary for this task.

Use a lightweight replay loop around fixed_scaler_fit. The existing CumulativePredictorHistory class enforces the old cohort counts and is not the right container for this expanded offline experiment.

For the constant LOW reference, calculate the weighted LOW target prevalence from the same earlier fitting transitions, using the inherited hierarchy after restricting to LOW. Recompute this constant at each stage. It is a data estimate, not a tuning parameter.

If a fitting history cannot support the inherited estimator, retain the last valid joint estimate and record the skipped fit. If no joint estimate exists yet, report that split as unavailable rather than substituting in-sample forecasts.

## 5. One continuation score extension

Retain the current TAIL and shared-credit arithmetic. At every valid follower j>e:

~~~python
error_count = 1
correct_min = 1.0
tail_min = 1.0
tail_area = 0.0
extra_area = 0.0

for j in valid_followers:
    support = max(0.0, tanh(margin[j] / 2.0))
    tail_min = min(tail_min, support if correct[j] else 0.0)
    tail_area += tail_min

    if not correct[j]:
        error_count += 1
        continue

    correct_min = min(correct_min, support)
    if j > K:
        extra_area += correct_min / error_count * rho(features[j])

u = (tail_area + extra_area) / 14.0
~~~

Carry correct_min across intervening errors; do not restart it at a new correct island. A correct zero-margin tie retains its native correctness and zero support.

For LOW, tail_area is zero, and credited followers have error_count at least two. For HIGH, the formula is the current ADAPT score with identical eligibility. A wrong follower changes error count and severity but earns no correct-follower credit itself.

Compute scoring and deployment-style allocation in CPU FP32, matching the existing torch path. FP64 reference calculations may check algebra and aggregate reporting; they do not replace the FP32 replay. There is no drafter precision change.

## 6. Four CPU comparisons, not four training arms

For each held-out response, compute:

| Name | HIGH scores | LOW scores/action |
| --- | --- | --- |
| CURRENT | Published causal P5/P6/P7 | Existing HIGH-only allocator; LOW unchanged |
| JOINT_GATED | New joint predictor | Existing HIGH-only allocator; LOW unchanged |
| JOINT_SOFT | Same joint predictor | Joint LOW predictions and new graded allocation |
| CONST_LOW_SOFT | Identical HIGH scores to JOINT_SOFT | Same LOW structure/confidence, but rho is the past-LOW constant |

These comparisons separate:

- JOINT_GATED minus CURRENT: expanded predictor fitting.
- JOINT_SOFT minus JOINT_GATED: allowing LOW evidence to affect allocation at identical predictor parameters.
- JOINT_SOFT minus CONST_LOW_SOFT: learned LOW differentiation beyond constant discounting.
- JOINT_SOFT minus CURRENT: total proposed change.

The JOINT_GATED view may compute LOW scores for diagnostics, but must ignore them when allocating. The constant view changes only LOW reachability probabilities; retain the same HIGH scores, LOW features, error-count divisor and support.

## 7. Exact graded allocation

Pool all repair positions from all sampled blocks of one response. Each repair has beta_i=exp(-(e_i-1)/7), using the inherited positional decay. Let H_i be its original HIGH indicator and u_i its score from the relevant view.

~~~text
B = sum_i beta_i
g_i = 1                         if H_i
      u_i                       otherwise
mean_g = sum_i beta_i*g_i / B
eta = 0.5

a_base_i = beta_i * (0.5 + 0.5*(1+g_i)/(1+mean_g))
~~~

Retain the existing HIGH-centered refinement, with its bound derived from the new base multiplier:

~~~text
B_H = sum_HIGH beta_i
mean_u_H = sum_HIGH beta_i*u_i / B_H
c_H = 0.5 + 1/(1+mean_g)
kappa = min(c_H - 1, 1.5 - c_H)

a_i = a_base_i + kappa*beta_i*(u_i-mean_u_H)  for HIGH
a_i = a_base_i                              for LOW
~~~

Handle an empty repair pool directly. For a singleton repair pool, return its reference coefficient. With no HIGH, omit the HIGH mean/refinement; if all LOW scores are equal, return the reference coefficients directly. A singleton or equal-score HIGH pool has zero centered correction. All-LOW responses with unequal scores can now redistribute.

When sum_LOW(beta_i*u_i)==0, call the existing high_pool_coefficients path with the same HIGH scores and response moments. This preserves its established FP32 neutral behavior and exactly recovers the old allocator at fixed scores. All-HIGH responses therefore remain neutral.

Use the eight-block moment accumulation and complete-response reduction from score_parent_receipt for comparison with the current path. Form response-wide moments before allocation; do not allocate separately per chunk.

Required identities:

~~~text
sum_i a_i = B
0.75*beta_i <= a_i <= 1.5*beta_i       for all repairs
beta_i <= a_i <= 1.5*beta_i            for HIGH
~~~

These are coefficient constraints. The extension deliberately permits transfer between HIGH and LOW within the repair pool. The repair budget and every preservation budget remain unchanged.

For effective loss coefficients, reuse the native denominator:

~~~text
D_R = sum beta over all selected prefix-plus-first-error positions + 1e-6
effective_i = a_i / D_R
~~~

Include no-error blocks' valid prefix positions in D_R. C conserves prefix budgets, so no preservation probability reconstruction is required. The final repair coefficient would multiply the complete FKL+PAIR objective if this candidate later enters training.

## 8. Measurements that decide whether a GPU pilot is worthwhile

### A. Coverage and prediction

Report, per transition and pooled:

- HIGH/LOW/no-error blocks; eligible followers, blocks and responses.
- LOW blocks with at least one eligible correct follower; positive score coverage separately, since ties can give zero support.
- LOW target prevalence and observed crossing/repair outcomes.
- LOW log loss and Brier: joint predictor versus past-LOW constant.
- HIGH log loss and Brier: joint predictor versus the actual CURRENT predictor.
- A compact LOW reliability table using five fixed predicted-probability bins. Bins are reporting only.

Use equal eligible-response -> block -> follower weighting within each reported role. Define improvement as reference loss minus candidate loss.

Report each event's direction as well as the pooled difference. Compute 95% intervals using 2,000 paired whole-response bootstrap draws, PCG64 seed 20261201, resampling within event for the pooled result. Aggregate follower losses to response losses first. Keep paired predictions together.

The selected source windows are disjoint; check source/request identifiers once. If a repeated source appears, group its occurrences together instead of treating them as new independent requests. These intervals are conditional on the retained trajectory and fitted models; no bootstrap refits are needed.

### B. Actual allocation movement

For all four views and their specified contrasts, report:

- Changed repair positions and active response pools.
- Coefficient multiplier changes a_i/beta_i: signed mean, median, 95th percentile absolute change and maximum.
- Raw coefficient movement M_R=0.5*sum_i(abs(a_candidate-a_reference)).
- Pooled moved share sum_R M_R / sum_R B_R, with the denominator stated.
- Net coefficient mass entering LOW from HIGH, LOW coefficients increasing/decreasing, and redistribution within each group.
- Effective coefficient changes a_i/D_R, including the fraction exactly unchanged in FP32.
- Separate mixed HIGH/LOW, all-HIGH, all-LOW and singleton-repair pools.
- Pattern strata: immediate match; adjacent mismatch with a later correct follower; several adjacent errors before a correct follower; no correct follower.
- The ten responses with largest moved shares, represented by numeric summaries and token-pattern strings.

Also report f_R=B_H/B and s_R=sum_LOW(beta_i*u_i)/B. They explain why some responses move more than others. A small overall mean must not hide a large tail of changes.

These are at-most-64-anchor diagnostic pools, not the original up-to-512-anchor training pools. Describe effective coefficients as FP32 arithmetic; CPU replay does not establish the eventual BF16 gradient or Adam update.

### C. Keep prediction and intervention separate

All child outcomes were generated under the historical deployed policy. They can test whether LOW information predicts recovery and whether the proposed allocator acts on it. They cannot measure serving improvement from JOINT_SOFT.

Use the saved outcomes descriptively. Do not convert outcome-weighted sums under new coefficients into claimed counterfactual speedup.

## 9. Focused checks

A small set of checks is enough:

1. Original HIGH features, follower labels, scores and CURRENT allocations reproduce the existing diagnostic path within its normal FP32 tolerances.
2. With fixed rho=0.4 and correct support=0.7:
   - X X correct gives u=0.01;
   - X X X correct gives u=0.7*0.4/(3*14);
   - X X without a correct follower gives u=0;
   - X correct X correct preserves the original HIGH ADAPT score.
3. Zero LOW scores recover the old allocator at identical HIGH scores; empty, singleton, all-HIGH and all-LOW pools have the specified behavior.
4. Coefficient conservation and bounds hold on every replayed response. Use the existing coefficient tolerances.
5. Every held-out prediction uses only earlier transition labels, and raw feature transforms are applied once.

Keep this verification alongside the experiment. Repository-wide testing and extra audit bundles are unnecessary.

## 10. Execute and publish

Provide one analysis entry point, for example:

~~~bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
/data/conda_envs/minhao/dflash_specforge_20261022/bin/python \
-m experiments.adapt_low_continuation_cpu.run \
--historical-root /data/sources/minhao/runs/dflash_continuation_value_diagnostic_20261126/diagnostic_001 \
--refresh-root /data/sources/minhao/runs/dflash_adapt_online_refresh_20261130/pilot_001 \
--cumulative-root /data/sources/minhao/runs/dflash_adapt_cumulative_20261130/pilot_001 \
--output /data/sources/minhao/runs/dflash_adapt_low_continuation_cpu_20261201/cpu_001
~~~

Implement those arguments or provide the exact equivalent command. Run from DFlash-Online. Reuse the existing CPU dependencies.

Save:

~~~text
REPORT.md                  # concise findings and decision
COHORTS.csv                 # transition/role coverage and labels
PREDICTIVE_METRICS.csv      # per-event/pooled paired losses and intervals
FOLLOWER_PREDICTIONS.csv    # held-out numeric features/targets/probabilities
ALLOCATION_RESPONSES.csv    # paired per-response allocation effects
ALLOCATION_BLOCKS.csv      # compact repair-level scores/coefficients/patterns
MODELS.json                # three joint fits, constant estimates, fixed settings
RUN.json                   # source/input paths, command, coverage, runtime, checks
~~~

Publish the experiment code, report and numeric tables in a draft PR. Keep the report focused on the three questions, the largest meaningful effects and limitations.

End with one recommendation:

- **Proceed to a short GPU comparison:** LOW prediction provides useful differentiation, HIGH forecasting remains acceptable, and the allocation replay shows a measurable, interpretable change.
- **Hold this extension:** LOW information does not improve over a constant, joint fitting weakens HIGH enough to undermine the case, or redistribution is effectively absent/unhelpfully concentrated.
- **Incomplete evidence:** required retained observations were unavailable.

Use the sizes, eventwise directions and uncertainty to explain the recommendation. An interval crossing zero does not automatically rule out a small exploratory pilot; do not invent a new acceptance threshold or tune the formula after seeing results.

Return a short summary of LOW prediction, HIGH impact, moved coefficient mass, all-LOW behavior, runtime and the next-step recommendation. Stop after this CPU report. A favorable outcome motivates a short matched training experiment against cumulative ADAPT; it does not yet adopt the extension or launch a full campaign.

## Reference publications

- PR67 continuation-credit CPU report: https://github.com/ToxicMinhao/Online-Speculative-decoding-test/blob/e7ce43359836065af41669fc665eb1872dfc6cd9/DFlash-Online/reports/dflash_continuation_credit_cpu_20261127/cpu_001/REPORT.md
- PR71 cumulative report: https://github.com/ToxicMinhao/Online-Speculative-decoding-test/blob/e7ce43359836065af41669fc665eb1872dfc6cd9/DFlash-Online/reports/dflash_adapt_cumulative_20261130/pilot_001/REPORT.md

