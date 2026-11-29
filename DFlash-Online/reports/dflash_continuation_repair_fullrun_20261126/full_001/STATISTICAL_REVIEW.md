# Statistical interpretation review

Execution commit: `ef792694a52395a6c13ea5dabcf7ae64dd1d04ff`.

Coverage: 11/11 ARS statistical fallacy categories checked at report assembly. These are scoped interpretation checks, not a proof that all structural biases are absent. Numerical reconstruction is covered by the separate statistics audit; raw native-F correctness is covered by the serving-validity audit.

| Check | Finding and scope |
|---|---|
| Simpson’s paradox | The primary ratio pools paired request costs. Per-request values and the four balanced serving groups remain available. No claim that all groups or requests improve, and no claim that aggregation reversal is universally absent. |
| Ecological fallacy | Pooled latency and call savings describe this fixed panel; individual wins/regressions/ties are reported separately. |
| Berkson’s paradox | Eligibility and exposure exclusions are fixed before outputs. Selection limits the population; unmeasured selection effects are not proved absent. |
| Collider bias | No output-dependent filtering or post-treatment covariate adjustment enters the primary estimate. The mechanism observations do not establish causal identification; structural collider effects remain unresolved. |
| Base-rate neglect | Report all 1,024 request outcomes, including ties, and all scored/invalid/unknown/unattempted counts. Acceptance and repair observations retain their denominators. |
| Regression to the mean | Use fixed final endpoints and a panel chosen without scores. PR65’s earlier outcome is retained and is not reclassified by this new run. |
| Survivorship bias | A completed report requires every declared request/repeat and both full trajectories. Failed attempts and consumed costs are not removed. |
| Look-elsewhere effect | TAIL versus BASE is the single primary contrast. All four secondary contrasts are descriptive with unadjusted intervals, not independent confirmatory discoveries. |
| Garden of forking paths | The plan fixes the panel, endpoints, bootstrap and unrounded 0.1% rule. This builder does not alter fits, remove unfavorable requests or choose checkpoints. |
| Correlation versus causation | The two complete algorithms are compared, but their own evolving responses can differ. Witness/activity associations do not isolate which component caused an endpoint difference, and serving gains do not establish online training-inclusive speedup. |
| Reverse causality | Training precedes serving evaluation. Within-training activity and witness changes are descriptive; their association with serving performance does not identify a causal direction. |
