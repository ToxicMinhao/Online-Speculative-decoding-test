# Cumulative CURRENT and COMMON_SCORE: E6–E58 continuation

**Retain COMMON_SCORE.**

## Material Passport

Executed `d5f30ef8397ce4a05c03a8c9001977a665ccbde5`; starting publication `7e607c6`. Completed native run, analyzed fixed-endpoint uncertainty.

Both arms resumed their own complete E6 weights, warm optimizer, RNG and cumulative history. The P7/J7 publications initialized E7. Each completed 52 new own-feedback events, 6,656 Adam updates and 13,312 presentations, finishing E58 / 7,424 / 14,848. COMMON_SCORE was introduced after shared E4; this is not COMMON_SCORE training from released initialization.

## Fresh paired serving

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

Campaign elapsed 35.214h; occupied-card 65.527h. New continuation costs exclude inherited pilot training. Own-feedback trajectories differ, so cost differences are not matched-batch kernel benchmarks. Nested timers overlap; serving benefit is not training-inclusive speedup.

This is one warm continuation, domain and seed. The practical decision does not prove equivalence or general superiority; all intervals are conditional and unadjusted. Invalid/incomplete evidence cannot support an efficacy claim. No additional training arm, predictor variant, tuning or E59 event is included. Graduate remains unchanged.
