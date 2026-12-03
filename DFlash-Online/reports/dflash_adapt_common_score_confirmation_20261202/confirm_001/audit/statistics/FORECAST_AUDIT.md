# PR75 prospective forecast interval audit

[audit_forecasts.py](audit_forecasts.py) independently reconstructs **all 318**
published event-level and pooled forecast points/95% intervals from authenticated
`FORECAST_RESPONSES.csv`, checking them against `PREDICTIVE_METRICS.csv`. It
imports no production summary or bootstrap helper. The final
[FORECAST_AUDIT.json](FORECAST_AUDIT.json) records **36,629 passed checks, zero
failures and maximum numerical discrepancy 0.0**. This is CPU analysis of
existing results: no refits, training, generation or native measurement.

The response-loss inputs already embody equal-block/equal-follower weighting
inside each eligible response. This audit independently checks their
equal-response means and confidence intervals; it does **not** reconstruct each
response loss from raw follower predictions. Hashes bind both input tables to
the authenticated final transfer manifest.

## Method

There are 9,821 response occurrences: CURRENT/HIGH 3,251, COMMON_SCORE/HIGH 3,248,
and COMMON_SCORE/LOW 3,322. Each cohort includes D7 through D58. Source indices
are unique within each arm/role over these events, so whole-source-request
clusters each contain one response and event-membership strata reduce to the
disjoint events. The auditor checks that uniqueness rather than assuming repeat
occurrences are independent.

Each of the 53 summaries per cohort (52 events plus pooled) uses 2,000 paired
draws from NumPy PCG64 seed `20261201`, resampling whole source responses within
event-membership strata, preserving the authenticated table's lexical-record
ordering within each event. Log loss and Brier score share the draws. Improvement
is reference loss minus joint loss; positive values favor the joint predictor.
Intervals use linear 2.5/97.5 percentiles. The published intervals are conditional
on the retained trajectory and fitted models, without predictor refits or
training-seed uncertainty. All 318 intervals are descriptive and unadjusted.

## Six pooled results

| Cohort and forecast reference | Metric | Improvement | Paired 95% CI |
|---|---|---:|---:|
| CURRENT HIGH vs FROZEN_P0 | Log loss | 0.011412534 | [0.009482916, 0.013312395] |
| CURRENT HIGH vs FROZEN_P0 | Brier | 0.004989124 | [0.004165245, 0.005814674] |
| COMMON_SCORE HIGH vs CURRENT forecast | Log loss | 0.004191613 | [0.002831640, 0.005474614] |
| COMMON_SCORE HIGH vs CURRENT forecast | Brier | 0.002111459 | [0.001528728, 0.002652219] |
| COMMON_SCORE LOW vs PAST_LOW_CONSTANT | Log loss | 0.114704159 | [0.109669235, 0.120180718] |
| COMMON_SCORE LOW vs PAST_LOW_CONSTANT | Brier | 0.044496418 | [0.042325246, 0.046781802] |

Pooled target prevalence is 0.378442186 for CURRENT/HIGH, 0.355655172 for
COMMON_SCORE/HIGH, and 0.296680769 for COMMON_SCORE/LOW. These are distinct
arm/role populations, not interchangeable pooled treatment groups.
In particular, the COMMON_SCORE HIGH comparison evaluates its joint predictor
against the specified CURRENT forecast on COMMON_SCORE's own realized outcomes.
It is **not** a fresh native serving comparison against CURRENT.

## Preserved checker issue

The first CPU audit reproduced all 318 metrics and intervals exactly but failed
an additional literal `prevalence <= 1` validity check: 34 normalized FP64
weighted means were 1.0000000000000002 or 1.0000000000000004. The original
checker, output and log remain in [failed-checker-001](failed-checker-001).

The final check allows the explicitly recorded two-FP64-ULP boundary excess
(`4.440892098500626e-16`). No stored value was clipped or edited; no point,
interval, resampling choice or scientific criterion changed. The final JSON
records all affected source indices and original values. This was a CPU audit
boundary issue, not a rerun or failure of the native experiment.

## Interpretation

The positive pooled intervals support better conditional forecast accuracy
against these specified probability references. They do not establish that
COMMON_SCORE improves the final draft over CURRENT, isolate a causal mechanism,
or prove robustness across training seeds. The separate serving audit finds the
COMMON_SCORE-versus-CURRENT endpoint difference statistically unresolved.
