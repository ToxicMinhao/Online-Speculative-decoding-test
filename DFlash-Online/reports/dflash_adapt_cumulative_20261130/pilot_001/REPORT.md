# ADAPT cumulative-history pilot: final report

## Material Passport

Mode: experiment-agent run/validate. Status: ANALYZED. Execution `a3b6e3d771c50c5712f3c61adc23a2ab8f58436a`. Scientific base: PR70 publication `b15b4a3`. Research stage remains unchanged.

**CUMULATIVE was numerically best, but this pilot does not establish an improvement over the frozen predictor.** Keep cumulative retention as a candidate refresh option for review, but do not replace the established frozen P0 predictor on this pilot alone. CUMULATIVE saved 26 calls versus W3 and seven versus P0; both call-reduction intervals include zero, and pooled forecast improvement is unresolved. This is a favorable point estimate, not demonstrated superiority. No adoption, port, tuning or additional run is authorized by this recommendation.

Only CUMULATIVE was newly trained and measured. FROZEN/P0 and ONLINE/W3 are historical PR70 references; “FROZEN” means a fixed predictor, not an untrained drafter. All three endpoints have completed event 7. This is the same retained 128-request OpenCode development panel. Serving kept BF16/FA3, greedy block-16 decoding, 2,048 tokens or EOS, logical/physical context 4,096/4,112, concurrency one, capture disabled, CUDA graphs and the qualified cache policy.

| Endpoint | Evidence | Verification calls | Native accepted tokens/call | Request time (s) | Native generation (s) | Cache (s) | Other (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| CUMULATIVE | New | 7,344 | 5.821623 | 130.486858 | 126.756659 | 0.056484 | 3.673714 |
| ONLINE | Historical PR70 | 7,370 | 5.797558 | 131.044704 | 127.366764 | 0.057182 | 3.620758 |
| FROZEN | Historical PR70 | 7,351 | 5.815127 | 130.786577 | 126.978737 | 0.057282 | 3.750557 |

Times are summed per-request means across three repeats; calls use one validated trajectory per request. All endpoints produced the same 50,226 output tokens, with EOS termination for all 128 requests.

- **Primary, versus ONLINE/W3:** 0.3528% fewer calls, 95% CI [−0.0410%, +0.7364%]. Request wins/regressions/ties: 47/30/51; 69 calls saved and 43 added, net 26. Recorded request time was 0.4257% lower, CI [−0.7982%, −0.0288%] in degradation units.
- **Versus FROZEN/P0:** 0.0952% fewer calls, CI [−0.5435%, +0.7244%]. Wins/regressions/ties: 41/46/41; 94 calls saved and 87 added, net seven. Recorded request time was 0.2292% lower, degradation CI [−0.8332%, +0.3923%].

Both observed latency points satisfy the +0.1% practical tolerance. **Historical cross-run timing intervals exclude between-session drift, so this single-arm measurement does not establish the latency bound or a serving-speed advantage.** Serving intervals use the prespecified 10,000 paired whole-request PCG64 draws, seed 20261130; full repeat totals and all time components are retained.

## Execution and predictor history

The complete shared E4 state restored exactly at 512 updates/1,024 presentations, retaining weights, Adam, RNG and history. Its published P5—not the P0 stored in the E4 training snapshot—was imported without refitting. The only scientific change was cumulative predictor-data retention. The fixed scaler, 12 features, fitter, weighting, ADAPT objective, BF16 path, native sampling, optimizer, 7,424-update horizon and serving configuration were unchanged.

New work completed exactly: 384 own-feedback responses, 768 training presentations, 384 Adam updates, 384 matched diagnostic response reads, and 384 scored generations plus 12 warmups across six activations. Final state: 896 cumulative updates/1,792 presentations/E7. All outputs, termination and repeat counts passed; invalid, unknown and unattempted work are zero. Startup used two forwards/two backwards and zero Adam steps. There was no experimental retry.

P5 used D_init + D4; P6 added this candidate’s D5; P7 retained D_init + D4 + D5 + D6. P8 adds D7 and is saved for recovery only, with no subsequent model computation. D_init is internal D0, one historical calibration transition. All three new fits succeeded; P6 and P7 were deployed. Historical labels from PR70 E5–E7 were not used.

## Prospective prediction and activity

The candidate and shadow P0 were scored on the same new pre-event features and post-event outcomes, before refitting. Eligible cohorts were 63/64/62 responses, 429/407/410 blocks and 1,116/951/949 followers for E5/E6/E7. Zero-eligibility cases were retained without resampling.

Pooled log-loss improvement over P0 was **0.001966**, CI [−0.002077, +0.006229]; Brier improvement was **0.001043**, CI [−0.000763, +0.002925]. Neither pooled interval establishes better prediction. E7 log-loss change was nearly zero (+0.000026), and its Brier change was slightly negative (−0.000059). E5/E6 log-loss point changes were +0.000731/+0.005059.

These intervals use 2,000 whole-response draws, event-stratified when pooled, seed 20261130, retaining response multiplicity and the original weighting. Allocation movement was nonzero: diagnostic coefficient L1 totals 0.066198/0.049113/0.092365 across E5–E7. Per-role prefix gains/losses, mean probabilities, prevalence and allocation rows are in the companion tables. Forecast accuracy and allocation movement do not establish causal repair value; forecast differences across separate trajectories are not paired comparisons.

## Costs, validity and retained evidence

New model campaign: **59.44 minutes**, **1.8502 occupied GPU-card-hours**. Training took 32.73 minutes; own-feedback collection 10.72 minutes; teacher preparation 26.22 seconds; matched readouts 68.02 seconds; all three predictor fits 0.0574 seconds; final serving phase 7.76 minutes. Loading, persistence, export and startup costs are separate in the cost tables. Component timers may overlap; no training-inclusive speedup is claimed.

Validation: 137 CPU checks passed on Fenrir and A800. The final shared-context arithmetic audit passed 204 checks and the compact training-receipt audit passed 133 checks, with no failures or checker corrections. These recompute table arithmetic and inspect native receipts; they are not independent model replication or a second tensor-level restoration test. The native startup receipt reports exact restoration of 239 tensors.

Pre-run cleanup freed 13.17 GB by retiring two obsolete PR69 E57 recovery files, preserving final E58 and all PR70 endpoints/results. The lowest retained retirement-receipt free-space observation was 419.43 GB; final free space was about 431.60 GB, above the 400 GB reserve. This pilot’s transient teacher features and superseded E5/E6 checkpoints were retired only after labels and successor states were durable. Deleted tensors are not archived; compact responses/observations, final E7 recovery/export and the full next-event predictor publication remain on A800.

`PER_REQUEST.csv`, `ALL_REPEATS.csv`, `HISTORICAL_REPEATS.csv` and `REPEAT_TOTALS.csv` preserve measurements. `PREDICTOR_EVENTS.csv`, forecast/activity tables and P5–P8 snapshots preserve predictor evidence. `RUN.json`, `COMMANDS.json`, `WORK_ACCOUNTING.json`, `ENDPOINTS.json` and both audit receipts bind execution and costs. Private prompts, tokens and full fitting histories stay outside Git. The two pre-execution shell errors consumed no model work and are recorded in `PREPARATION_NOTES.md`.

The prescribed pilot is complete. No controls, tuning, Graduate/OnlineSpec port or longer run was started.
