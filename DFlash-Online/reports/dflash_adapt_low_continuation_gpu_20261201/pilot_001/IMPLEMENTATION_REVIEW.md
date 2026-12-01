# Implementation and execution review

ARS experiment-agent run/validate. Scientific base: PR72 publication
`6ce55605963aa2ec2dcbf5af41f03fd5c0f39a1e`. This review precedes GPU results.

The new native extension replaces the continuation correction with six additive
moments, preserving existing BF16 FKL rows, FP32 PAIR rows, C preservation and the
single complete-response denominator. CURRENT continues through its old scorer
and reducer. LOW-zero uses the original correction graph exactly. Empty and
neutral pools preserve native coefficients; a zero-valued active correction keeps
its gradient graph. One centered HIGH term is used only when non-neutral.

CPU scalar-leaf tests compare both FKL and PAIR derivatives to literal PR72
coefficients divided by the response denominator. A separate shared-context
review checked 96 randomized pools / 192 derivative comparisons at the original
FP32 tolerance; maximum absolute difference was 1.49e-8. These checks do not
claim exact FP32/BF16 leaf-gradient equivalence or native training benefit.

History tests cover causal J5 import, exact seed cohort, one-time namespacing,
fixed scaler, J6/J7 refresh, fit fallback, readout isolation and post-label joins.
Only D_init+D4 are imported; PR72's historical D5/D6/D7 fits never initialize later
pilot events. CURRENT shadow HIGH predictions are evaluated on JOINT's same
features and outcomes. No shadow result affects training or fitting.

The original campaign/readout gain optional callbacks; their default behavior
is unchanged. The new wrapper declares E5/E6 and final768/1536/6 counters.
Both arms use their own feedback and continuous warm Adam/RNG state. The matrix
probe is fixed before outcomes to `layers.0.self_attn.k_proj.weight`, measured
following response averaging and before clipping. It uses the real scheduled
first update; no extra optimizer call is introduced.

Serving tests execute the complete 792-record mock schedule, exercise output
failure preservation and check paired bootstraps. A full CPU report fixture
covers original CURRENT summaries, expanded JOINT schemas, required artifact
names, work counts and first-update comparisons. Shared-context delegated source
reviews are scoped implementation checks, not independent model replication.

Storage admission accounts for an already-finished CURRENT endpoint plus JOINT's
previous and pending recovery/export, one worst-case event feature pool and a
5GB source/compact/compiler allowance. Standing retention retired three older
completed optimizer files, freeing18.894GB while keeping their exports/results;
exact records remain in study storage/RETIREMENT.json. Current E4 and all active
ancestral states remain intact. Reserve stays400GB.

The handoff explicitly permits routine integration repair and resume. Preserve
failed attempts and clock/costs; do not change the formula, tolerance, inputs or
endpoint to obtain a favorable result. GPU validation occurs through exact
own-state restoration, discarded startup, scheduled first-update checks and
native serving output checks. It is not established by these CPU tests alone.

All41 new CPU checks passed in6.234s on Fenrir. The earlier discovery invocation
without the package root failed to resolve one relative test import; the corrected
`-t .` invocation passed. This was a test invocation issue, with zero model work.
Additional inherited numerical fixtures passed; A800 checks precede launch.

## Completed execution follow-up

Execution `74cf551b1616176d0339dd0a223875fde9abf49b` completed both E5/E6 arms and all792 serving executions. Native restoration/startup/final-state/output checks passed. The two separate CPU evidence audits passed without altering results. The scientific outcome is keep CURRENT for this pilot; see REPORT.md and AUDIT.md. This follow-up supersedes the pre-execution status above without replacing its historical review.
