# PR71 completed-result arithmetic audit

**Status: ANALYZED — 204 checks passed, 0 failed, first attempt.** No checker correction, experiment rerun, new generation, model load, fit, remote operation, or production-source change was made. The receipt is [FINAL_AUDIT.json](FINAL_AUDIT.json); the standalone implementation is [audit_report.py](audit_report.py).

Source report: `../final_received_001/report`, execution `a3b6e3d771c50c5712f3c61adc23a2ab8f58436a`.

The helper independently reconstructed repeat means and deterministic counts from the tables, then reproduced both prespecified historical serving contrasts with 10,000 common paired-request PCG64 draws (seed 20261130). It also reconstructed equal-block/equal-follower response log-loss and Brier values from saved probabilities/labels and reproduced E5–E7 and pooled 2,000-response intervals. Pooled draws were event-stratified and retained repeated-response multiplicity. All bootstrap draw identities matched; numeric agreement used absolute tolerance 1e-11 and relative tolerance 1e-12.

| Comparison | Complete-request degradation, % [95% CI] | Calls saved | Call reduction, % [95% CI] | Call wins/regressions/ties |
|---|---:|---:|---:|---:|
| CUMULATIVE vs historical ONLINE/W3 | −0.4256921 [−0.7981603, −0.0288147] | 26 | +0.3527815 [−0.0410266, +0.7363657] | 47/30/51 |
| CUMULATIVE vs historical FROZEN/P0 | −0.2291666 [−0.8331834, +0.3923279] | 7 | +0.0952251 [−0.5434962, +0.7243504] | 41/46/41 |

CUMULATIVE used 7,344 calls and 5.8216231 native accepted tokens/call; historical ONLINE used 7,370 and 5.7975577, and historical FROZEN used 7,351 and 5.8151272. Negative time degradation means faster in the recorded measurements. Both observed point comparisons are within +0.1%; the historical sessions prevent this run from establishing that latency bound or a reliable serving speedup, including where a paired-request interval excludes zero.

The prospective pooled candidate cohort contains 189 eligible responses, 1,246 blocks and 3,016 followers. P0-minus-CUMULATIVE log-loss improvement is **+0.0019655115 [−0.0020772942, +0.0062287519]**; Brier improvement is **+0.0010430267 [−0.0007634011, +0.0029250410]**. E5/E6 log-loss point improvements are positive. E7 improvement is nearly zero (+0.0000261474), with slightly worse Brier (−0.0000585838). These intervals do not establish a reliable pooled predictive gain, and forecasts across separate trajectories are not paired model comparisons.

A limited interpretation is that cumulative retention is a more promising retained refresh option than W3 on this fixed pilot: observed serving and calls favor it. This is judgment, not a newly added automatic adoption gate. The evidence does not demonstrate superiority over the established P0 method, causal value of changed repair weights, or training-inclusive speedup. The root report review owns the final recommendation; no further comparison is triggered by this audit.

Scope and independence: this is standalone arithmetic within a shared-context task, performed by the agent who also implemented the report. It is not independent native replication, raw-token validation, model-state validation, source authentication, or correction for session drift. The audit adds no new comparison. Stage 1/project None remain unchanged.
