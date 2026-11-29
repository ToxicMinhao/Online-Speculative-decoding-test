# PR68 final evidence package

Read [REPORT.md](REPORT.md) first. The experiment completed unchanged at scientific
revision `fa7f4da5bb70c4f6a7b5f732f0d447214255bfee`. The recommendation selects ADAPT
only as a candidate for a separately authorized confirmation; TAIL retains the
established full-run evidence. No new confirmation is authorized or executed.

| Evidence | Files |
|---|---|
| Design, code and commands | [Runnable experiment](../../../experiments/adaptive_continuation_pilot/README.md), [implementation review](IMPLEMENTATION_REVIEW.md) |
| Scientific provenance | [RUN_PROVENANCE.json](RUN_PROVENANCE.json), [ENDPOINT_IDENTITIES.json](ENDPOINT_IDENTITIES.json) |
| Qualification and work | [QUALIFICATION_REPORT.md](QUALIFICATION_REPORT.md), [QUALIFICATION.json](QUALIFICATION.json), [WORK_ACCOUNTING.json](WORK_ACCOUNTING.json), [COMPLETION.json](COMPLETION.json) |
| Three serving contrasts and intervals | [SERVING_SUMMARY.json](SERVING_SUMMARY.json), [BOOTSTRAP.json](BOOTSTRAP.json) |
| All serving observations | [PER_REQUEST.csv](PER_REQUEST.csv), [ALL_REPEATS.csv](ALL_REPEATS.csv), [WARMUPS.csv](WARMUPS.csv) |
| Fixed-block mechanism evidence | [MECHANISM_SUMMARY.json](MECHANISM_SUMMARY.json), [PER_RESPONSE_MECHANISM.csv](PER_RESPONSE_MECHANISM.csv) |
| Frozen predictor and prospective outcomes | [DISCOUNT_MODEL.json](DISCOUNT_MODEL.json), [PREDICTION_SUMMARY.json](PREDICTION_SUMMARY.json), [PREDICTION_FOLLOWERS.csv](PREDICTION_FOLLOWERS.csv), [PREDICTION_RESPONSES.csv](PREDICTION_RESPONSES.csv) |
| Parent decisions and training activity | [PARENT_SCORES.csv](PARENT_SCORES.csv), [PARENT_ALLOCATIONS.csv](PARENT_ALLOCATIONS.csv), [PARENT_FORECASTS.csv](PARENT_FORECASTS.csv), [POOL_ACTIVITY.csv](POOL_ACTIVITY.csv), [ACTIVITY_SUMMARY.json](ACTIVITY_SUMMARY.json) |
| Complete costs and actual final changes | [TRAINING_COSTS.json](TRAINING_COSTS.json), [COST_ACCOUNTING.json](COST_ACCOUNTING.json), [EXPORT_COMPARISON.json](EXPORT_COMPARISON.json) |
| Audits and publication change | [Audit scope and scripts](audits/README.md), [REPORT_ONLY_CORRECTION.json](REPORT_ONLY_CORRECTION.json), [PUBLICATION_READINESS.json](PUBLICATION_READINESS.json) |

`response_ordinal` identifies the same sealed training response across activity,
parent and diagnostic tables. `request_ordinal` in serving tables identifies a
different, held-out development-panel request. Ordinals do not expose private
record IDs. All private prompts, generated token IDs, feature tensors, raw
diagnostic records, checkpoints and recoveries remain in the retained run.
Operational artifact locators and identities are intentionally published.

Only the public activity ordinal was corrected after execution. The original
generator assigned lexicographic record-ID ordinals while diagnostic tables used
sealed ordinals. The report helper now receives that sealed mapping explicitly.
All 768 activity rows are relabelled; their measurements, ordering and every other
cell are unchanged. Original reports and native raw records remain intact.

The report/decision text supersedes the generated pending-review placeholder;
it does not alter the measured outcomes or their statistical calculations.
`PUBLICATION_FILES.json` lists file sizes and SHA-256 values for this delivery,
excluding itself. The Git revision containing this package is a publication
revision, distinct from the scientific execution above.
