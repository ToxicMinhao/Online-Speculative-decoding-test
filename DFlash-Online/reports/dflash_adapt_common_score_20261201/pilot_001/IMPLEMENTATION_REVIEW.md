# Common-score implementation review

## Material Passport

ARS experiment-agent run/validate. Scientific execution c6f86a65f59f103a7dfa948de6b6c59cbcca24af, parent PR73 c1bfede1ad749388c3da082ad052bc156e585be3. Scoped review shared task context; it is not independent native-model replication.

The intervention is in `online_feedback/common_continuation.py`: unchanged PR73 detached continuation scores and six additive moments feed the one response-wide B/Q reducer. The correction replaces native HIGH/LOW coefficients on both FKL and PAIR while retaining C and the existing denominator once. HIGH/LOW labels are descriptive; relabeling fixed beta/u leaves the new coefficients unchanged. The zero-valued correction keeps its graph. Empty pools remain untouched; equal-score mixed pools remove the native binary bonus.

The candidate adapter restores original E4 metadata and exact scientific state before adding its new contract. It imports PR73 J5 and only D_init+D4; then own D5 fits J6, own D6 fits J7, with no E7 training. The retained CURRENT export is an external serving endpoint and supplies only diagnostic shadow predictors. No dummy CURRENT training tree or replacement update is created. Original stream indices, full diagnostic stage selections, two-pass scheduling, native sampling/RNG, 7424-step horizon and original loss/optimizer/serving settings remain fixed.

Thirty-nine focused CPU tests pass on Fenrir and A800, covering literal loss/leaf-gradient identities, neutral cases, role independence, split chunks, EOS and detached masks, causal readouts, exact restoration metadata, first scheduled probe and failure durability, retained endpoint serving, complete report generation and historical count discrepancies. An additional155 inherited A800 tests pass. The CPU replay uses64 original pre-E5 responses/4096 blocks/2991 repairs with zero model work or fitting. CURRENT parity and shared before-observation equality pass.

Preparation failures are preserved: two report-fixture schema problems were corrected, and nonfinite first-probe metadata now saves an explicit NaN string before raising instead of failing JSON serialization. These CPU changes occurred before publication or GPU work. Two post-publication unused-import removals in tests were reverted to the published source, whose1980 staged entries were verified. A local manifest-verification command initially used a relative parent path; the corrected absolute-path check verified all entries before GPU launch. No algorithm or tolerance was altered.

Native execution starts with the included first scheduled update and separately counted disposable2F/2B/0Adam startup. The warm restoration and first-update identity checks passed. Final serving and arithmetic audits are required before the result is interpreted; their completion is recorded in REPORT.md/AUDIT.md.

Storage includes two recovery inodes/two exports, transient features and a5GB source/cache/compact allowance. The existing CURRENT and E4 artifacts remain in place. Peak36.666660GB was admitted with438.281GB free and400GB reserve. Exactly one obsolete completed ABT optimizer recovery was retired after preserving its serving export, results and provenance; see RETIREMENT.json for the lost continuation capability.


## Completed execution follow-up

Execution `c6f86a65f59f103a7dfa948de6b6c59cbcca24af` completed the fixed candidate-only pilot. The two retained-evidence CPU audits passed. This follow-up supersedes any pending execution status above; it does not change historical review findings. See REPORT.md and AUDIT.md for actual observations and limitations.
