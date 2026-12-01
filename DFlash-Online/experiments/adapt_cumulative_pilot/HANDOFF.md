# Codex handoff: ADAPT cumulative-history pilot

**Project:** Online Speculative Decoding / ACL 2027  
**Date:** 2026-11-30  
**Action:** Implement cumulative predictor history, run only the CUMULATIVE candidate through events 5–7, measure its final endpoint, and publish the results. Proceed through execution and reporting without another routine approval request.

## 1. Exact scope

Repeat PR70's short candidate trajectory from the **same saved shared event-4 state**, changing only predictor-data retention from a three-transition sliding window to cumulative history.

**Train and measure only `CUMULATIVE`.** Do not launch new FROZEN, fixed/constant, TAIL, or sliding-window arms. Reuse PR70's published FROZEN and ONLINE results as historical references. Do not repeat the shared bootstrap or launch a full 58-event campaign.

Keep the predictor features, fitting procedure, scaler, scoring formula, C/K+/PAIR losses, budgets, drafter optimizer, precision, training schedule, and decoding settings unchanged. The candidate still refreshes its predictor after each completed event; it now retains every dataset already in its predictor history.

Scientific code reference: PR70 publication `b15b4a3cecd1c5bde7e1d2c9cfc2461709b327e2`, executed at `20e0e2451242451f667d819ad47d0a52163476a8`. Start from that implementation and record the new execution revision once.

Suggested locations:

```text
branch: codex/adapt-cumulative-pilot-20261130
code:   DFlash-Online/experiments/adapt_cumulative_pilot/
report: DFlash-Online/reports/dflash_adapt_cumulative_20261130/pilot_001/
run:    /data/sources/minhao/runs/dflash_adapt_cumulative_20261130/pilot_001/
```

## 2. Restore the exact shared state

PR70 root:

```text
/data/sources/minhao/runs/dflash_adapt_online_refresh_20261130/pilot_001/
```

Use these retained artifacts relative to that root:

```text
arms/BOOTSTRAP/trainer/events/event_004/training_state.pt
arms/BOOTSTRAP/trainer/events/event_004/export
arms/BOOTSTRAP/events/event_004/PREDICTOR_PUBLICATION.json
sealed/PLAN.json
sealed/ADAPT.yaml
sealed/DIAGNOSTIC_INPUTS.json
```

Starting state: **512 optimizer updates / 1,024 presentations / event 4**. Restore the complete drafter weights, warm Adam state, training RNG, scheduler/configuration, counters, and historical events. Keep the original **7,424-update learning-rate horizon**.

Load the private `PREDICTOR_PUBLICATION.json` object's **`history`** field. It contains the actual fitting rows, `D0 + D4`, original P0, and next-event predictor **P5**. Its seed cohort is 3,200 followers / 1,350 blocks / 192 eligible responses. The public `PREDICTOR_HISTORY_AFTER_004.json` is only a summary and cannot replace this full state.

**The E4 trainer snapshot contains P0, which was used during E4. Install the publication's P5 before training E5.** Import the already completed E4 history once; do not refit E4 or append D4 again.

Validate the inherited boundary against its original PR70 source plan, then record the new experiment metadata. Preserve the source artifacts and historical arm labels. Do not make the old run masquerade as the new run.

In the report, call the original bucket `D_init`; retain its existing internal ID `D0` for compatibility. It is one historical calibration transition, not a union of events 0–3. This warm-start experiment does not add new early-event datasets.

## 3. Make the retention change

Reuse the existing predictor implementation in `experiments/adapt_online_refresh_pilot/predictor.py`. Change:

```python
buckets = (self.buckets + [new_completed_bucket])[-3:]
```

to:

```python
buckets = self.buckets + [new_completed_bucket]
```

Update serialization and recovery validation to represent cumulative retention. The old `from_dict()` enforces `window == 3` and also slices expected membership; changing the insertion line alone is insufficient. Import the original E4 state explicitly, then save subsequent states under cumulative metadata.

| Predictor used | Fitting history | Action |
| --- | --- | --- |
| E5: P5 | D_init + D4 | Load from the shared E4 publication |
| E6: P6 | D_init + D4 + candidate D5 | Fit after E5 |
| E7: P7 | D_init + D4 + candidate D5 + candidate D6 | Fit after E6 |
| Saved P8 | D_init + D4 + candidate D5 + candidate D6 + candidate D7 | Fit after E7; not deployed in this pilot |

The first retention difference from PR70 occurs in P7: D_init remains present. Use **this candidate's own newly collected D5–D7**, not PR70's later labels or a model from the retrospective CPU diagnosis.

Keep the exact inherited estimator:

- Same 12 transformed features plus intercept; original P0 means/scales remain fixed.
- Same normalized equal-response → equal-block → equal-follower weighting across the entire accumulated history. No event weighting, fading factor, mixing coefficient, or window parameter.
- Weighted mean BCE plus `0.5 * 0.001 * sum(coefficients**2)`; unpenalized intercept.
- Original initialization and L-BFGS-B settings: `maxiter=2000`, `gtol=1e-9`, `ftol=1e-12`.
- CPU FP64 fit and FP32 sigmoid deployment, with the same existing reporting conventions.
- Existing event-boundary replacement with a new `FrozenDiscount` instance, preserving correct device-cache refresh.
- Existing empty/one-class/failed-fit behavior: retain the last valid predictor and record the skipped refresh.

Ensure the new `CUMULATIVE` arm enters the predictor replacement hook. PR70 currently installs the next predictor under an `arm == 'ONLINE'` condition. Reuse the native ADAPT objective and add the new experiment-arm metadata without reinstalling loss hooks every event.

## 4. Run only three new events

| Event | Original zero-based input indices | New updates | New presentations |
| --- | --- | ---: | ---: |
| E5 | 512–639 | 128 | 256 |
| E6 | 640–767 | 128 | 256 |
| E7 | 768–895 | 128 | 256 |

Total new work: **384 optimizer updates / 768 presentations / 384 own-feedback responses**. Final state: **896 cumulative updates / 1,792 presentations / event 7**.

Use PR70's own-feedback loop: activate the current candidate drafter, generate the event's verified responses, prepare teacher features, and run the same two passes with microbatch 1 and accumulation 2. Preserve native training RNG and anchor sampling. Old teacher tensors were retired; regenerate the candidate's feedback/features normally.

For each event's predictor records:

1. Reuse the exact selected input indices from PR70's `sealed/DIAGNOSTIC_INPUTS.json`. Keep the original anchor seed `20261130 + event`. Do not regenerate a new selection over only E5–E7, which would shift the original RNG sequence.
2. Bind those input indices to this candidate's prepared responses and sample at most 64 valid anchors per selected response, using the existing RNG-preserving procedure.
3. Before the 128 updates, save the same 12-feature vectors and probabilities from the current predictor and P0. P0 is only a cheap shadow forecast, not another drafter-training or serving arm.
4. After the event, read the same blocks and assign `target = int(post_event_prefix_length >= follower_position)` using the original pre-event HIGH/later-follower eligibility.
5. Score saved predictions before incorporating these labels into the next fit. Keep predictor parameters fixed within the event.

There are 64 selected responses per event and at most **384 new response readouts** across E5–E7. Reuse the existing matched-label code; do not double-transform features, change the prediction horizon, or duplicate completed buckets. Save drafter boundary, predictor publication, and cumulative membership so resume does not repeat an event.

## 5. Measure only CUMULATIVE

Use the exact PR70/PR68 128-request development panel, two warmup inputs, and retained canonical references. Measure the new E7 CUMULATIVE export on the same designated A800 with the inherited greedy BF16/FA3, block 16, concurrency 1, CUDA graphs/cache behavior, 2,048-token/EOS limit, logical context 4,096 and physical context 4,112.

Keep three timing repeats and the two original 64-request groups. Only CUMULATIVE is activated: **384 scored generations / 6 activations / 12 warmups**. Keep training off during timing. No fresh frozen or sliding-window endpoint measurements and no new canonical generations are required.

Compare with the retained PR70 tables:

```text
DFlash-Online/reports/dflash_adapt_online_refresh_20261130/pilot_001/
  PER_REQUEST.csv
  ALL_REPEATS.csv
  SERVING_SUMMARY.json
  PREDICTOR_EVENTS.csv
```

Primary retention comparison: **new CUMULATIVE versus historical ONLINE/W3**. Also show historical FROZEN/P0 as the established reference. Align the same request IDs, configuration, output/termination checks, and metric definitions.

Report verification calls, accepted tokens per call, request-wise call wins/regressions/ties, complete-request time, native generation time, and cache/other time. Average repeats within request before computing the ratio of summed times. Use one deterministic trajectory per request for call totals.

**These are historical cross-run timing comparisons.** Show point estimates against the user's +0.1% practical tolerance, but do not claim that this single-arm run establishes the latency bound. Paired-request bootstrap intervals can describe the matched recorded requests; they do not account for between-session timing drift. Keep that limitation to one clear statement in the report. Do not start extra comparator runs automatically.

For prediction, compare the candidate's deployed model and P0 on the same new candidate features/outcomes, by event and pooled. Report log-loss, Brier, eligible counts, mean probabilities, refresh status, retained history, and allocation activity. Keep PR70's weighting and bootstrap definitions: 2,000 event-stratified whole-response draws for pooled forecasts, preserving repeated-response multiplicity; 10,000 whole-request draws for serving metrics, seed `20261130`.

Use the existing diagnostic allocation replay and pre/post prefix summaries. Do not directly interpret forecast-loss differences between different trajectories as paired model comparisons. Record new training, readout, fit, and evaluation costs separately from inherited work.

## 6. Focused checks and completion

Reuse PR70's existing fitter, scoring, readout, and metric tests. Limit new checks to:

1. E4 import preserves P5 and every D_init/D4 row, without duplicate insertion.
2. Adding D5/D6/D7 retains all prior buckets and the original weighting/scaler.
3. CUMULATIVE actually installs the next predictor, and completed-boundary resume restores matching predictor/history/drafter state.
4. Single-arm scheduling produces exactly 384 scored measurements and 12 warmups.

Then execute the three events and evaluation. Use the existing A800 environment and training layout. Reuse routine resource handling; no broad new qualification, hash campaign, or general code refactor is part of this task.

Publish code and a concise report in a new draft PR, following the established workflow. Include:

- One comparison table for CUMULATIVE and the two historical references, clearly marking which measurements are new.
- Per-request/repeat measurements; per-event forecast, history, activity, and cost tables.
- Predictor snapshots P5/P6/P7/P8, cumulative membership, actual commands, execution revision, and final recovery/export locations.
- A recommendation on whether cumulative retention merits keeping, with the historical-timing limitation stated clearly.

Keep compact feedback and predictor records; release this run's transient teacher features after labels are saved. Retain the final E7 recovery/export and its next-event predictor publication. Keep PR70's existing endpoints and reports available.

**Stop after the report. Do not train controls, add variants, tune parameters, or extend to 58 events.**

## References

- [PR70](https://github.com/ToxicMinhao/Online-Speculative-decoding-test/pull/70)
- [Shared E4 and final E7 endpoint metadata](https://github.com/ToxicMinhao/Online-Speculative-decoding-test/blob/b15b4a3cecd1c5bde7e1d2c9cfc2461709b327e2/DFlash-Online/reports/dflash_adapt_online_refresh_20261130/pilot_001/ENDPOINTS.json)
- [E4 predictor-history summary](https://github.com/ToxicMinhao/Online-Speculative-decoding-test/blob/b15b4a3cecd1c5bde7e1d2c9cfc2461709b327e2/DFlash-Online/reports/dflash_adapt_online_refresh_20261130/pilot_001/PREDICTOR_HISTORY_AFTER_004.json)
- [Existing fitting and history implementation](https://github.com/ToxicMinhao/Online-Speculative-decoding-test/blob/b15b4a3cecd1c5bde7e1d2c9cfc2461709b327e2/DFlash-Online/experiments/adapt_online_refresh_pilot/predictor.py)
- [Existing campaign and history publication](https://github.com/ToxicMinhao/Online-Speculative-decoding-test/blob/b15b4a3cecd1c5bde7e1d2c9cfc2461709b327e2/DFlash-Online/experiments/adapt_online_refresh_pilot/campaign.py)

