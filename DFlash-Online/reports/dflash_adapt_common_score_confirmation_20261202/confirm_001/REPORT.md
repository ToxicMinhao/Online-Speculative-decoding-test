# Cumulative CURRENT and COMMON_SCORE: E6–E58 continuation

**COMMON_SCORE improves over the retained OSD and AREPO endpoints on this fresh OpenCode panel, but has no demonstrated improvement over CURRENT.**

The prespecified point-estimate rule retains COMMON_SCORE because its measured request-latency degradation is +0.089278%, below +0.1%. Its confidence interval does not establish that tolerance bound, equivalence, or an incremental serving benefit over CURRENT.

## Material Passport

Executed `d5f30ef8397ce4a05c03a8c9001977a665ccbde5`; starting publication `7e607c6`. Completed native run, analyzed fixed-endpoint uncertainty.

Both arms resumed their own complete E6 weights, warm optimizer, RNG and cumulative history. The P7/J7 publications initialized E7. Each completed 52 new own-feedback events, 6,656 Adam updates and 13,312 presentations, finishing E58 / 7,424 / 14,848. COMMON_SCORE was introduced after shared E4; this is not COMMON_SCORE training from released initialization.

## Fresh paired serving

All 15,360 scored generations and 120 warmups match their declared canonical outputs and termination; repeat counts are consistent, with zero invalid/unknown/unattempted work. The 1,024 new frozen-F canonical generations are accounted separately.

COMMON_SCORE request-latency degradation (%; positive means slower): **+0.089278 [-0.118955, +0.297742]**. The unrounded +0.1% point rule is met. The 95% interval does not establish that degradation bound; faster serving is not established.

Verification-call reduction: **-0.087094 [-0.301368, +0.126157]**. Request wins/regressions/ties: 384/395/245; gross calls saved/added: 699/748.

| Endpoint | Calls | Request seconds | Native accepted/call | Committed progress/call | Mean(output/calls) |
|---|---:|---:|---:|---:|---:|
| CURRENT | 56261.000000 | 999.146159 | 6.386858 | 7.386858 | 7.892299 |
| COMMON_SCORE | 56310.000000 | 1000.038181 | 6.380430 | 7.380430 | 7.894275 |
| F | 65156.000000 | 1151.177059 | 5.378415 | 6.378415 | 6.634885 |
| OSD | 57903.000000 | 1027.257027 | 6.177383 | 7.177383 | 7.676971 |
| AREPO | 56869.000000 | 1009.293931 | 6.307883 | 7.307883 | 7.824320 |

| Candidate versus baseline | Request degradation% [95% CI] | Call reduction% [95% CI] |
|---|---|---|
| COMMON_SCORE_vs_CURRENT | +0.089278 [-0.118955, +0.297742] | -0.087094 [-0.301368, +0.126157] |
| CURRENT_vs_F | -13.206561 [-13.839534, -12.597471] | +13.651851 [+13.029057, +14.302571] |
| CURRENT_vs_OSD | -2.736498 [-3.045813, -2.435309] | +2.835777 [+2.526589, +3.151296] |
| CURRENT_vs_AREPO | -1.005433 [-1.316777, -0.688548] | +1.069124 [+0.740809, +1.388751] |
| COMMON_SCORE_vs_F | -13.129073 [-13.756446, -12.512040] | +13.576647 [+12.951528, +14.219901] |
| COMMON_SCORE_vs_OSD | -2.649663 [-2.957047, -2.341827] | +2.751153 [+2.431682, +3.067323] |
| COMMON_SCORE_vs_AREPO | -0.917052 [-1.230413, -0.598704] | +0.982961 [+0.655323, +1.306992] |

The primary contrast is COMMON_SCORE versus CURRENT; full-method baseline gains are secondary and distinct. AREPO is the released AdaFlash loss in this common framework, not its complete adaptive-serving system. All arms use this same fresh input-only 1,024-request OpenCode panel. Frozen F canonical outputs are generated separately. Timing uses three-repeat request means; deterministic counts use one validated trajectory. 10,000 paired whole-request PCG64 seed 20261202 draws and linear percentiles are shared across metrics/contrasts. Native generation, cache and residual time remain separate in the tables. Mean(output/calls) includes the initial target token; it is neither pooled acceptance nor pooled acceptance plus one.

## Training, prediction and allocation

COMMON_SCORE changes both the predictor cohort and the allocator relative to CURRENT. Predictor versions are fixed within each event; only completed own transitions are appended before the next fit. E58 uses its actual recorded version; P59/J59 may be published for future use, with no E59 training. Fallback versions remain explicit in PREDICTOR_EVENTS.csv.

Prospective COMMON_SCORE LOW forecasts compare with the past-LOW constant; HIGH forecasts compare with contemporaneous CURRENT shadow predictions on the same COMMON_SCORE outcomes. CURRENT forecasts compare with frozen P0 on its own outcomes. Forecast intervals retain the existing 2,000 whole-source-response event-membership bootstrap; these conditional trajectory diagnostics do not establish serving benefit or a causal intervention effect. Prefix outcomes retain original HIGH/LOW/no-error roles. Allocation tables describe actual original-forward training pools and per-event coefficient-ratio distributions, not 64-anchor diagnostic replay.

| Arm | New training seconds | Collection seconds | Diagnostic seconds | Fit seconds |
|---|---:|---:|---:|---:|
| CURRENT | 34661.230 | 10772.685 | 1149.635 | 5.645 |
| COMMON_SCORE | 35916.038 | 10777.961 | 1198.618 | 20.171 |

The native report snapshot records 35.214 elapsed hours; final supervisor completion records 35.236 hours, including the remaining report work. Occupied-card time is 65.527 hours. Evidence transfer and this CPU-only final audit occur after native completion and are separate. New continuation costs exclude inherited pilot training. Own-feedback trajectories differ, so cost differences are not matched-batch kernel benchmarks. Nested timers overlap; serving benefit is not training-inclusive speedup.

This is one warm continuation, domain and seed. The practical decision does not prove equivalence or general superiority; all intervals are conditional and unadjusted. Invalid/incomplete evidence cannot support an efficacy claim. No additional training arm, predictor variant, tuning or E59 event is included. Graduate remains unchanged.


## Final validation and reviewer files

See [AUDIT.md](AUDIT.md) for the completed source/receipt, training-history, raw-serving and independently recalculated statistical checks, including their limits. [CONTRASTS.csv](CONTRASTS.csv) contains all 70 reported effects and paired confidence intervals; [CONFIDENCE_INTERVALS.md](CONFIDENCE_INTERVALS.md) summarizes the requested comparisons with a consistent positive-is-better sign. [PER_REQUEST.csv](PER_REQUEST.csv), [ALL_REPEATS.csv](ALL_REPEATS.csv) and [REPEAT_TOTALS.csv](REPEAT_TOTALS.csv) preserve the paired measurements. The original generated report is preserved as [NATIVE_REPORT.md](NATIVE_REPORT.md).

Execution remains `d5f30ef8397ce4a05c03a8c9001977a665ccbde5`; this publication changes reports/audit evidence only. The first automatic SCP transfer timed out before publication. Its partial files and failure receipt are retained, and a new hash-verified transfer completes delivery. No training, generation, fitting, qualification or scientific retry was performed for publication.

All 104 new predictor fits completed. CURRENT used P7 through P58 and saved P59; COMMON_SCORE used J7 through J58 and saved J59. Final cumulative eligible fitting rows are 51,795 and 159,819 respectively. Next-event publications are retained; there is no E59 execution.

COMMON_SCORE's pooled prospective HIGH log-loss improvement over CURRENT's shadow forecasts is 0.004192 (conditional 95% CI 0.002832–0.005475), and its LOW improvement over the past-LOW constant is 0.114704 (0.109669–0.120181). These are prediction diagnostics on the training trajectory, not evidence of additional serving improvement. Own-feedback inputs/outcomes differ between trained trajectories; aggregate local repairs or prefix gains cannot isolate the allocator's causal effect.

COMMON_SCORE's ordinary training timer totals 35,916.038 seconds versus CURRENT's 34,661.230 seconds: +1,254.807 seconds (+3.62%). Predictor fitting totals 20.171 versus 5.645 seconds. These are measured continuation costs on different own-feedback trajectories, not a matched-batch optimization benchmark or a training-inclusive speedup claim. See [COSTS.json](COSTS.json) for separately recorded collection, teacher preparation, readout, persistence, loading and activation costs.
