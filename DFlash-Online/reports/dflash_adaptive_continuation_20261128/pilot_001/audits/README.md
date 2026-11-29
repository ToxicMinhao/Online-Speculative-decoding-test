# Completed CPU audits

The run and its CPU analysis exited successfully. These audits replay arithmetic
and inspect retained evidence; they do not repeat model execution, optimizer
updates or generation.

| Audit | Checks | Failures | CPU seconds | Coverage |
|---|---:|---:|---:|---|
| [Execution](EXECUTION_AUDIT.json) | 1,348,712 | 0 | 5.220 | Source/input identities, feedback and teacher accounting, matched native schedules, final counters, all readouts and serving records |
| [Statistics](STATISTICS_AUDIT.json) | 51,073 | 0 | 1.833 | Independent serving ratios/bootstrap, response-cluster mechanism outcomes, prospective forecast weighting/losses/bootstrap |

Execution audit independently reconstructs accepted-prefix and committed-progress
counts from compact verification traces, including EOS/cap handling, and checks
every scored/warmup execution against its retained canonical output. It checks
all 5,542 staged source entries once and 14 sealed compact inputs. All 1,188
serving executions are valid; no invalid, unknown or unattempted work remains.

The audit does not reload/re-hash model tensors. Source authentication is fresh;
checkpoint identities, exact native restoration, RNG and physical-operation
counts are checked against retained native receipts. Final export pins match
the post-serving identity check. Full-vocabulary rival optimality and numerical
gradients are covered by prior native qualification, not independently
reconstructed from compact diagnostic records.

Statistical code imports no experimental analysis module and recalculates the
numbers independently. Its author also wrote the production analysis; execution
auditing and reporting share project context and partial implementation
authorship. This is separate arithmetic and evidence review, not blinded
independent-author reproduction. The `1e-10` receipt comparison tolerance concerns
CPU serialization/arithmetic and changes no scientific acceptance threshold.

The public activity CSV received a report-only ordinal correction after these
audits. Publication validation checks that all non-ordinal cells and all other
numeric tables remain identical to their audited originals. New regression
tests cover the actual mapping distinction. No prior failure was reclassified.

## Reproduce on retained private evidence

The scripts require the original private run root and its existing source/input
locators; public CSVs do not contain complete private token traces. Source the
server's established environment helper before Python, hide GPUs and restrict
CPU threads. From this directory:

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python audit_execution.py \
  --run RUN --output RUN/audits/EXECUTION_AUDIT.json
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python audit_statistics.py \
  --run-root RUN --report-root RUN/report \
  --evaluation-inputs RUN/sealed/EVALUATION_INPUTS.json \
  --discount-model RUN/sealed/DISCOUNT_MODEL.json \
  --output RUN/audits/STATISTICS_AUDIT.json
python -m unittest test_audit_execution.py
```

The scripts and audit-tool fixtures are published unchanged. Fixture token arrays
are invented tiny examples, not private generated responses. The execution
audit script identity matches its completed receipt.

## Interpretation checks: 11/11 reviewed

| Concern | Application to this report |
|---|---|
| Simpson's paradox | Report pooled serving and separate HIGH/LOW/no-error outcomes; no universal per-request benefit claimed. |
| Ecological inference | Blocks/followers are occurrences clustered by response, not independent replication. |
| Selection bias | Reused development panel and parent-HIGH eligible cohort are explicit; no global generalization claimed. |
| Collider bias | Parent-defined roles precede all child outcomes; no post-result filtering or new adjustment added. |
| Base-rate neglect | Report eligible follower/block/response counts, fixed CONST rate and full outcome denominators. |
| Regression to the mean | All endpoints share the parent and fixed complete cohort; historical prediction success is not intervention success. |
| Survivorship | Include all scheduled requests/repeats and all three completed arms; zero missing outcomes. |
| Look-elsewhere effect | Three planned contrasts and all mechanism intervals retained; secondary intervals are unadjusted and descriptive. |
| Forking paths | Frozen predictor, settings, panel and bootstrap rules; only report identifiers changed after execution. |
| Correlation/causation | Better forecasts do not establish benefit from additional weight or isolated severity causality. |
| Reverse causality | Historical fitting preceded the new transition; forecasts use parent features, and child labels never train the predictor. |

The observed 0.1% rule, confidence-bound support and demonstrated faster serving
are separate. Neither a zero-crossing interval nor a small point estimate proves
equivalence. Timing repetitions do not replicate the training seed or feedback
window. These limitations are retained in the final recommendation.
