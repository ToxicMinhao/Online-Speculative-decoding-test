# Scoped final evidence check

Status: **PASSED** (390 checks passed; 0 failed).

Shared-context CPU arithmetic review of one inherited trajectory; no production analysis reducers, refits, model replay, or A800 access.

Recomputed recommendation: **FROZEN**. Request-time change +0.197365660% (95% CI [-0.38275952617646103, 0.7834303765234933]); the +0.1% observed threshold is not met.
Prospective E5–E7 log-loss improvement +0.000931446416, CI [-0.004448475087017681, 0.00653421675138083]; Brier improvement +0.000348107967, CI [-0.002038844922075317, 0.002787658899410152].
Physical work: 896 new updates, 1792 presentations, 896 feedback responses. Shared event 4 is counted once; both final endpoints are event 7 at 896 cumulative updates. Three disposable startups total six forwards/six backwards/zero updates.

Serving points and intervals use 10,000 common paired whole-request PCG64 draws; prospective forecast intervals use 2,000 event-stratified whole-response draws, both seed 20261130. Rebuilt response losses preserve equal response/block/follower weighting and draw multiplicity.

Endpoint, warm-restoration, startup, history rollover, source, work-ledger and original-clock receipts were checked. Native endpoint/token validity is supported by retained receipts, not independently replicated here.

Audit preparation: an initial harness assumed numeric request order for serving resampling. Using the saved paired-unit order reproduces the reported seeded intervals; the initial outputs remain retained. No production result or source was changed.

The first audit script assumed numeric request order for bootstrap draws; it was corrected to use the retained paired-unit order. Initial audit outputs remain alongside this report. No production measurement, statistic, source, or tolerance was changed. The script can be rerun with the private compact-evidence directory as its first argument.

Execution revision: `20e0e2451242451f667d819ad47d0a52163476a8`.
