# Implementation review

Scientific execution revision: `fa7f4da5bb70c4f6a7b5f732f0d447214255bfee`.
Base: PR67 `e8bd6a434f25d3e5464891903972fd720f1947c9`.

The executor used the ARS experiment workflow for implementation and bounded execution.
Four collaborators reviewed objective, native state/readout, analysis/reporting and
orchestration scopes, with shared project context. Authors reviewed different components
where possible; this is not blinded review or independent author-code reproduction.

The production change is one optional detached score provider in the established
`ContinuationRepair` calculation. The default TAIL path is unchanged. New score and
features are recomputed from current native logits; the historical fit remains fixed.
No additional model or vocabulary projection is used for training scores.

CPU coverage includes the supplied multi-island example, rho endpoints, ties/EOS,
PR67 feature agreement, complete-response mass conservation, native LOW/preservation
invariance, factorized FKL/PAIR gradients, and a zero scalar correction with nonzero
gradient. Exact rho=0 BF16 loss and logit-gradient compatibility is checked. Native
wrapper fixtures cover complete CONTROL restoration, actual low-level BF16 Adam/state
validation, event-three accounting, natural anchor comparison, first-two-response
qualification and streamed final tensor differences. Analysis fixtures cover paired
request ratios, shared bootstrap draws, whole-response cohorts, empty supervision,
frozen forecasts and rejection of incomplete accounting.

Two integration defects were caught before GPU execution: integer diagnostic shard IDs
were initially used against named GPU keys, and frozen compact input/predictor identities
were not initially rechecked between phases. Both were repaired with regression tests.
Parent allocation scoring was also aligned to sequential eight-block reduction. These
repairs change neither the handoff formulas nor its tolerances.

Local tests used existing environments. An initial combined invocation failed at import
because one environment lacked Transformers; another lacked pytest. These are preserved
as CPU environment/setup failures, not numerical qualification attempts. No scientific
package was installed or changed. A800 repeats the complete focused suite with its
qualified environment and a separate pure-Python pytest support archive used only for
CPU testing. Native qualification, actual work and final numerical evidence are reported
separately after execution.
