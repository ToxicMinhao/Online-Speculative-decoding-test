# Implementation and pre-execution review

Scope: the adopted online-refresh pilot only. The scientific reference is
`45ea401b7ebe65c0e80b0de1634be4cdb280ba5b`; the actual execution commit is recorded
by preparation in the sealed plan and generated reports. Native results pending.

The original scientific modules are unchanged. New wrappers implement shared
E4 and two independent own-feedback E5–7 trajectories, next-event-only predictor
refresh, fixed historical scaling, three completed transition buckets, cached
predictor replacement, and complete-state resume. Delayed labels use the same
response/anchor before and after 128 updates; ordinary intermediate training
features are not used as event-start observations.

Three delegated scoped implementation/review tasks covered predictor/readouts,
training/resume, and serving/statistical reporting. These are shared-context code
reviews, not independent native replications. Final root review found no remaining
blocking issue after fixing timeout cleanup for separately owned serving workers,
setting child import paths explicitly, and copying sealed inputs to fixed names.

CPU validation covers fitting/weighting, zero-margin eligibility, empty history
rollover, cached predictor replacement, delayed publication, exact CPU state
restoration, interrupted-boundary resume without repeated training/insertion,
balanced serving and canonical validation, whole-request confidence intervals,
duplicate-safe stratified response bootstrap, decision thresholds and complete
report accounting. Real SIGTERM lifecycle tests verify owned-worker cleanup and
preserved failure evidence. The final test log is retained beside this review.

One earlier CPU test fixture called PyTorch's CPU Adam step, whose accelerator
capture probe initialized CUDA. That fixture was replaced with direct CPU moment
mutation for its alias-isolation check. Production optimizer behavior was not
changed, and this was not a native qualification attempt. No model or Adam work
has yet run for this pilot.

Before launch, A800 will repeat the CPU suite, validate retained parent metadata
and storage, and refit actual historical D0 to check P0 probability compatibility.
Native loading must then restore complete scientific state exactly. Disposable
compiler startup is two backwards and zero Adam per newly constructed trainer.
There are no extra qualification optimizer steps.

Resource forecast: about 3 hours raw, 4.5 hours planning allowance; the precise
remaining estimate will follow actual progress. Peak storage includes recovery
and export overlap plus one feedback-feature window, with the 400 GB reserve.
Graduate, OnlineSpec, prior experiment artifacts and settings remain unchanged.

## Final execution addendum

The pre-execution pending statements above are historical. The unchanged source `20e0e2451242451f667d819ad47d0a52163476a8` completed the full fixed pilot with exit0. Both final event-7 states and all 792 serving executions passed the required checks. See [final report](REPORT.md), [native receipt review](NATIVE_RECEIPT_REVIEW.json), and [final arithmetic audit](FINAL_AUDIT.md). The fixed pilot rule retains original-P0 frozen ADAPT; no larger run or Graduate integration followed.
