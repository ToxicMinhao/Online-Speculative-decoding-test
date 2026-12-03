# Final PR75 audit

## Material Passport

- **Verification Status: ANALYZED.** Retained native evidence audited; CPU arithmetic reproduced independently. No native experiment was rerun.
- Mode: ARS experiment-agent validation and authorized report publication, 2026-12-03.
- Scientific execution: `d5f30ef8397ce4a05c03a8c9001977a665ccbde5`; both E58 endpoints, fixed OpenCode panel and original limits/settings retained.
- Independent scripts do not import the production validators or statistical reducers. Reviews share project context and assistant authorship; they are not blinded external replications.

## Result

**The completed evidence supports lower serving time and fewer verification calls than retained OSD and AREPO on this panel. It does not demonstrate an incremental COMMON_SCORE improvement over CURRENT.** The prespecified point-estimate rule retains COMMON_SCORE, but the confidence interval does not establish its +0.1% degradation bound or equivalence.

| Audit | Passed checks | Failures | Evidence |
|---|---:|---:|---|
| Training, source, lineage, work and cost | 5,205 | 0 | [Training audit](audit/training/AUDIT.md) |
| Raw serving, traces, schedule and report mapping | 3,715,513 | 0 | [Serving audit](audit/serving/REPORT.md) |
| Endpoint statistics: all 70 effects/intervals | 243,370 | 0 | [Statistical audit](audit/statistics/STATISTICAL_AUDIT.md) |
| Forecast statistics: all 318 effects/intervals | 36,629 | 0 | [Forecast audit](audit/statistics/FORECAST_AUDIT.md) |

All 70 serving and 318 forecast point estimates and confidence intervals reproduce with zero numerical discrepancy. The resampling unit, ordering, shared random draws, ratio-of-sums, request means and sign conventions are checked independently. All eleven ARS statistical interpretation risks are addressed in the statistical audit. Secondary intervals remain unadjusted and conditional on the retained trajectories/checkpoints; timing repeats are not independent training trials.

## Native completion and correctness

Both arms resume their own complete E6 state and use the corresponding P7/J7 publication. Each completes 52 new events, 6,656 Adam updates, 13,312 response presentations, and 6,656 own-feedback responses, ending at E58 / 7,424 updates / 14,848 presentations. The original training order, each event's 128-request window, response supervision, event counts and predictor chronology pass. All 104 new fits complete; P59/J59 are saved but never used for E59.

The audit independently verifies all 2,003 staged source-file identities and protected parent/endpoint file identities. Native restoration and final weight/optimizer/RNG equality are supported by authenticated execution receipts; this CPU audit does not reload or rerun those models.

All 1,024 frozen-F canonical generations, 15,360 scored generations and 120 warmups are present. Raw analysis reconstructs 952,049 verification blocks, validates complete outputs and termination against the declared references, and reconciles counts/acceptance/timing with the tables. Counts are consistent across repeats. Invalid, unknown and unattempted executions are zero. The 60 activations follow the sealed balanced order, with two warmups each and checkpoint/cache refresh checks.

There are 61 quiet/resource boundary snapshots showing no competing training or transfer activity during sampled timing boundaries. These are not continuous hardware monitoring. Frozen F provides a native speculative reference, not an independent target-only oracle. The output comparison retains all four capped requests and all 1,020 EOS requests; no unfavorable request was removed.

Ordinary response-level operations, diagnostic forwards, disposable startup and occupied-card costs are separated. Native new work includes 26,624 ordinary forward/backward presentations, 13,312 diagnostic response forwards and four startup forward/backwards with zero startup Adam steps. These response counts are not a claim to enumerate every head projection or checkpoint recomputation.

## Transfer, preservation and checker corrections

The original automatic SCP report transfer timed out after 180 seconds, before any publication. Its failure receipt and partial local copy remain preserved. The complete report bundle is now authenticated to A800. An additional optional multi-gigabyte raw-copy stream was stopped to avoid unnecessary transfer; the full raw files remain on A800 and were audited there using CPU-only code. No experiment was interrupted or repeated.

- The authenticated compact evidence bundle contains **809 files / 144,348,580 bytes**, including all 232 native report files. [Manifest and verification](audit/transfer/TRANSFER_VERIFIED.json).
- The serving audit binds **16,527 consumed files / 3,179,558,551 bytes** by SHA256 and size; raw traces are retained at their recorded A800 paths. Compact audit outputs and the exact helper were independently authenticated after retrieval.
- The first training audit incorrectly assumed request IDs contained the arm session ID. It reported 104 checker failures. The corrected checker compares the exact sealed request IDs and ordered input windows; all 5,205 final checks pass. Both helper versions and results remain under `audit/training/`.
- The first forecast audit required weighted prevalences to lie strictly within [0,1] and flagged 34 values at most two FP64 ULPs above one. Its failure receipt is preserved. The checker now explicitly recognizes that roundoff bound; input values, loss effects, intervals and scientific criteria remain unchanged.

No model parameters, algorithms, panels, settings, data selection, tolerances or native results changed during this final audit. The original generated report remains [NATIVE_REPORT.md](NATIVE_REPORT.md). Only this report/publication layer is amended.

## Resources and limits

The final supervisor clock is **35.23594 elapsed hours** and **65.52652 occupied GPU-card-hours**, within the original 72/120-hour limits. The native report's 35.21410-hour snapshot ends before 78.621 seconds of final report work; both measurements are retained. Publication transfer and CPU audits occur afterward and are separate from native experiment costs.

At 167 recorded training/serving admission points, minimum free space was 433.688 GB and maximum charged study storage was 58.567 GB, within the 400 GB reserve and 90 GB study cap. The post-audit snapshot has 433.640 GB free and both GPUs idle. These are recorded boundaries, not a continuous disk-usage guarantee. No scientific artifact retirement occurred for publication.

COMMON_SCORE's training timer is 3.62% longer than CURRENT's; predictor fitting adds 14.527 seconds across the continuation. Own-feedback trajectories differ, so this is not a matched-batch overhead estimate. Serving improvements do not establish a training-inclusive speedup.

The experiment remains one warm continuation pair, one domain and one training seed. COMMON_SCORE changes both cohort and allocator; prediction-quality/local-prefix observations cannot isolate their causal contribution or replace the serving comparison. No tuning, E59, extra arm or new mechanism follows this report.
