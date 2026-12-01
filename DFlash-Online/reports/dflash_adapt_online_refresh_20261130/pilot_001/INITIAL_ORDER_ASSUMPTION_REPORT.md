# Scoped final evidence check

Status: **FAILED** (376 checks passed; 14 failed).

Shared-context CPU arithmetic review of one inherited trajectory; no production analysis reducers, refits, model replay, or A800 access.

Recomputed recommendation: **FROZEN**. Request-time change +0.197365660% (95% CI [-0.38572022127779493, 0.79408969467768]); the +0.1% observed threshold is not met.
Prospective E5–E7 log-loss improvement +0.000931446416, CI [-0.004448475087017681, 0.00653421675138083]; Brier improvement +0.000348107967, CI [-0.002038844922075317, 0.002787658899410152].
Physical work: 896 new updates, 1792 presentations, 896 feedback responses. Shared event 4 is counted once; both final endpoints are event 7 at 896 cumulative updates. Three disposable startups total six forwards/six backwards/zero updates.

Serving points and intervals use 10,000 common paired whole-request PCG64 draws; prospective forecast intervals use 2,000 event-stratified whole-response draws, both seed 20261130. Rebuilt response losses preserve equal response/block/follower weighting and draw multiplicity.

Endpoint, warm-restoration, startup, history rollover, source, work-ledger and original-clock receipts were checked. Native endpoint/token validity is supported by retained receipts, not independently replicated here.

Failed checks:
- FROZEN_request_latency_s_per_request
- FROZEN_native_generate_s_per_request
- FROZEN_cache_maintenance_s_per_request
- FROZEN_residual_s_per_request
- ONLINE_request_latency_s_per_request
- ONLINE_native_generate_s_per_request
- ONLINE_cache_maintenance_s_per_request
- ONLINE_residual_s_per_request
- request_latency_s_degradation_pct_ci
- native_generate_s_degradation_pct_ci
- cache_maintenance_s_degradation_pct_ci
- residual_s_degradation_pct_ci
- verification_call_reduction_pct_ci
- native_acceptance_difference_ci
