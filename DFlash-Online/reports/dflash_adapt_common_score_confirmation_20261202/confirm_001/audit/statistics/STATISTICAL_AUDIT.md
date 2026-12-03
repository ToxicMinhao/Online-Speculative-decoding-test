# PR75 independent statistical audit

The serving tables and their confidence intervals reproduce exactly. COMMON_SCORE
does **not demonstrate an improvement over CURRENT** on this panel. It does show
lower serving time and fewer verification calls than the retained OSD, AREPO and
frozen endpoints under the reported paired intervals.

This is a local CPU audit of retained data, performed on 2026-12-03. It adds no
training, generations, predictor fits or runtime measurements. The scientific
execution commit is `d5f30ef8397ce4a05c03a8c9001977a665ccbde5`. The reviewer had
the same project context as the executor; this is an independent implementation
of the arithmetic, not a blinded external replication.

## Evidence and checks

- Authenticated source: `final_received_002/report`, the sealed
  `EVALUATION_INPUTS.json` and `evaluation/SUMMARY.json`. The audit verifies their
  hashes against `final_audit/transfer/priority_manifest.json` and its passed
  `PRIORITY_VERIFIED.json` receipt. Both receipt and input hashes are embedded in
  the machine-readable audit.
- [audit_statistics.py](audit_statistics.py) imports no production analysis,
  summary or bootstrap functions. It independently reconstructs request means,
  one-trajectory counts, all seven reported contrasts and 70 intervals from
  `ALL_REPEATS.csv` and `PER_REQUEST.csv`.
- [STATISTICAL_AUDIT.json](STATISTICAL_AUDIT.json): **243,370 checks passed;
  zero failures; maximum numerical discrepancy 0.0**. The six small CPU controls
  passed, including ratio-of-sums, comparison sign, paired identical outputs,
  schedule balancing and deliberate discrepancy detection.
- All 15,360 scored rows cover 1,024 requests, five arms and three repeats. The
  audit checks validity flags, finite timing/count identities, the prescribed
  60-activation rotation, complete per-request/repeat coverage and all exported
  per-request means. It checks all endpoint/repeat/contrast totals against the
  recomputed values.
- The separate raw-serving audit owns independent authentication of every output
  token, termination, verification trace and model-loading/quiet-window receipt.
  Table validity flags alone are not a replacement for that audit.

The comparison allowance in the arithmetic checker is `rtol=1e-12,
atol=1e-10`; the actual discrepancy is zero. This allowance is not a changed
scientific decision criterion.

## Resampling and estimands

The primary quantity is
`100 × (sum(mean_request_time_COMMON) / sum(mean_request_time_CURRENT) − 1)`.
Each mean is over that request's three repeats. Positive values mean COMMON_SCORE
is slower. The verification-call reduction is
`100 × (1 − sum(COMMON_calls) / sum(reference_calls))`, so positive values mean
COMMON_SCORE saves calls. Counts use one validated trajectory per request after
repeat consistency; the three repeats are not counted as three independent
requests or training runs.

The independent implementation uses 10,000 paired whole-request bootstrap draws,
NumPy PCG64 seed `20261202`, the same sampled requests for all metrics, and linear
2.5/97.5 percentiles. It derives the exact request ordering from sealed source
IDs: lexical request-ID order, not numerical request ordinal. The draw matrix
SHA-256 is
`e952a1bf19b67b67124cc130063a55ff76134b48f3c90578f10db4b8d98cddc2`.
This ordering and draw matrix reproduce all reported intervals exactly.

These are conditional request-resampling intervals for the fixed trained
checkpoints and retained timing measurements. They do not include uncertainty
over training seed, feedback trajectory, predictor refits, hardware population
or repeated complete experiments. No p-values or equivalence tests were added.

## Primary and baseline findings

| COMMON_SCORE compared with | Request-time change, % (95% CI; negative faster) | Call reduction, % (95% CI; positive fewer) | Request call wins / regressions / ties |
|---|---:|---:|---:|
| CURRENT | +0.089278 [−0.118955, +0.297742] | −0.087094 [−0.301368, +0.126157] | 384 / 395 / 245 |
| OSD | −2.649663 [−2.957047, −2.341827] | +2.751153 [+2.431682, +3.067323] | 629 / 234 / 161 |
| AREPO | −0.917052 [−1.230413, −0.598704] | +0.982961 [+0.655323, +1.306992] | 508 / 359 / 157 |
| F | −13.129073 [−13.756446, −12.512040] | +13.576647 [+12.951528, +14.219901] | 961 / 46 / 17 |

COMMON_SCORE uses 56,310 calls versus CURRENT's 56,261: 699 calls saved on
improving requests and 748 added on regressing requests, a net **49 extra calls**.
The sum of per-request mean times is 1,000.038181 seconds for COMMON_SCORE versus
999.146159 seconds for CURRENT. All arms produce the same total 416,616 output
tokens; each has 1,020 EOS terminations and four retained length-capped outputs.

The prespecified point rule retains COMMON_SCORE because +0.089278% is below
+0.1%. Its CI upper endpoint is +0.297742%, however. Thus the result does not
demonstrate the +0.1% bound, a speed improvement, or equivalence to CURRENT.
Calling this "confirmed faster" or "statistically the same" would be unsupported.

The baseline comparisons support conditional endpoint serving improvements on
this OpenCode panel. AREPO is the repository-aligned AdaFlash loss implemented in
the shared framework; this is not a comparison against the full AdaFlash serving
system. These serving results also do not establish training-inclusive speedup.

For CURRENT, COMMON_SCORE, F, OSD and AREPO respectively, native accepted draft
tokens per verification are 6.386858, 6.380430, 5.378415, 6.177383 and 6.307883;
committed output progress per verification is one higher under this retained
count convention. The separate AdaFlash-style mean of request-level
`output_tokens / calls` is 7.892299, 7.894275, 6.634885, 7.676971 and 7.824320.
The slight COMMON_SCORE advantage in that last metric coexists with more pooled
calls because the estimands weight requests differently; it is not evidence that
the primary pooled result improved.

## Prospective predictor audit

The separately documented [FORECAST_AUDIT.md](FORECAST_AUDIT.md) and
[FORECAST_AUDIT.json](FORECAST_AUDIT.json) reproduce all 318 event/pooled forecast
effects and intervals from 9,821 exported response-loss rows. All 36,629 checks
pass and the maximum numerical discrepancy is zero. These positive forecast
comparisons do not override the unresolved COMMON_SCORE-versus-CURRENT native
endpoint comparison. They measure conditional predictive accuracy on each
arm's own realized outcomes, with the explicitly named forecast reference.

## Statistical interpretation checklist

The ARS statistical guide's eleven checks were applied to the final interpretation:

| Risk | Check and conclusion |
|---|---|
| Simpson's paradox | The four prespecified request groups have COMMON request-time changes +0.112178%, +0.252273%, +0.081054%, and −0.074769%. There is no universal subgroup improvement hidden by the pooled result. Group heterogeneity is descriptive. The request-mean acceptance versus pooled-acceptance discrepancy is a different-weighting issue, not grounds to replace the primary metric. |
| Ecological fallacy | Pooled gains over baselines do not mean every request improves. Wins/regressions/ties and gross calls saved/added are retained. Three timing repeats are not three independently trained models. |
| Berkson/selection bias | The panel was selected by the sealed input-only eligibility pipeline; its held-out and length-filtered population limits external generalization. No selection using generated length or observed performance is introduced by this audit. |
| Collider bias | No outcome-defined subset is used for the primary result. Correctness validation is a prespecified completeness requirement, not favorable-request filtering; all scheduled scored requests are retained. |
| Base-rate neglect | Forecast tables retain role-specific eligible responses, blocks, followers and target prevalence. An improvement relative to a specified probability baseline is not an endpoint serving gain. |
| Regression to the mean | This fixed candidate followed earlier exploratory work. The fresh panel helps assess fixed-checkpoint generalization, but one warm continuation and one training seed do not establish reproducibility over new training trajectories. |
| Survivorship bias | All 15,360 scored executions are represented. The four capped requests are retained, with no exclusion for unfavorable results. Raw validity and aborted-work accounting remain separate evidence checks. |
| Look-elsewhere effect | Seventy serving intervals and 318 forecast intervals are reported descriptively without multiplicity correction. The primary comparison and decision rule were prespecified. Individual 95% intervals are not a simultaneous family-wise guarantee. |
| Garden of forking paths | The audit retains the fixed panel, seeds, ordering, estimator and +0.1% rule; it does not tune analysis after observing the endpoint. The broader project contains many earlier probes, which limits confirmatory claims about the overall discovery process. |
| Correlation versus causation | CURRENT and COMMON_SCORE differ as complete learning trajectories, including allocation, predictor cohorts and their own feedback. This comparison does not isolate one component's causal contribution, nor show that improved forecasts caused better serving. |
| Reverse causality | Prospective forecasts must precede the outcomes they predict. This arithmetic audit does not infer chronology from accuracy: the separate lifecycle audit checks saved publication/transition ordering. Passing chronology still does not convert forecast accuracy into a causal learning benefit. |

The three repeat-level primary latency changes are +0.078547%, +0.131867% and
+0.057439%. These are descriptive repeated timings on the same requests and
checkpoints; they do not replace the paired whole-request interval or eliminate
its uncertainty.

## Conclusion and scope

Arithmetic verification status: **VERIFIED** for the authenticated tables,
estimands and intervals within this audit. Interpretation remains cautious:
COMMON_SCORE passes the specified point decision, but has no demonstrated
incremental serving benefit over CURRENT. It improves over the retained OSD,
AREPO and F endpoints on this fixed panel with the reported conditional
intervals. The own-feedback, one-seed continuation and selection history remain
material limits. No further experiment or algorithm change is authorized by
this audit.

Material passport: ARS `experiment-agent`, statistical interpretation and
reproducibility-validation scope; inputs are the sealed handoff and authenticated
retained tables; outputs are independent CPU audit scripts, machine-readable
receipts and this bounded interpretation. Native validity, training continuity,
resource accounting and publication are audited separately by the coordinating
executor.
