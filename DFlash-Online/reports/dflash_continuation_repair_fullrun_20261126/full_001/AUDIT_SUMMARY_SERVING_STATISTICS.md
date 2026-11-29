# PR66 independent serving and statistics audit

## Material Passport

- Artifact: validation report; PR66 BASE58/TAIL58, fixed OpenCodeInstruct confirmation panel.
- Status: **VERIFIED for the serving-record and statistical-reduction scopes below**. This is a CPU reanalysis of retained evidence, not a rerun of model execution.
- Date: November 28, 2026.
- Evidence: [serving receipt](audit_details/SERVING_VALIDITY_AUDIT.json) and [statistics receipt](audit_details/STATISTICS_AUDIT.json), with their private input-identity inventories retained outside Git.
- Sealed plan: `0997159a261799b3ba99b31cda0f7f699aa7daaca307c1b503b64cf7deab94c4`.
- Original scientific execution binding: `ef792694a52395a6c13ea5dabcf7ae64dd1d04ff`. The later packaging/resume source amendment is covered by the separate source/resume audit; these receipts do not erase that distinction.
- New model work: zero forwards, generations, backwards or optimizer steps.

## Serving validity

The independently implemented native-record audit passed **9,639,199 checks**. It covers all **1,024 fresh frozen-F canonicals, 12,288 scored executions and 96 warmups**. There were 48 scoring activations and one canonical activation, with no additional resume warmups. No invalid, unknown or unattempted execution remains.

For every execution, the auditor independently reconstructed accepted prefixes, committed tokens, EOS/cap clipping, verification calls and both accepted-token counters from the native trace. Exact final token IDs and termination match the corresponding frozen-F canonical. All three repeats have consistent per-checkpoint counts. The check also verifies sealed input identities, balanced order, disabled feature capture, endpoint publication/weight receipts, unchanged export identities and the recorded quiet timing boundaries. Scored executions and warmups contain **744,165 verification blocks** in total.

The private input inventory contains **26,841 freshly recorded file identities**, including 1,024 canonical raw records, 12,384 scored/warmup raw records and their 13,408 separately stored native capture records. Its content digest matches the receipt. The historical source/sealed-input pins and plan binding also match. This file count includes supporting receipts; it is not an additional generation count. Fresh raw-file hashes identify the evidence consumed and are not a claim that every raw file had a separately retained historical hash.

Agreement is with native frozen DFlash under the qualified verifier, not an independently regenerated target-only autoregressive reference. The auditor checks retained quiet-boundary observations rather than continuously monitoring the server. Actual endpoint tensor bytes, work/resource totals, source amendments and optimizer restoration require their separate companion audits. Tokenizer execution was not repeated.

## Statistics and decision

The independent statistics audit passed **128 comparisons**, reconstructing all five prespecified contrasts, their pooled totals, request wins/regressions/ties, all confidence intervals and the retention decision directly from the measurement rows. It averages three timings within each request and counts one validated trajectory per request for call totals. The 10,000 paired whole-request bootstrap draws use the fixed PCG64 seed and identical draws across endpoints and metrics. The draw-stream digest and the four-file input-inventory digest both match their retained receipts.

| TAIL versus BASE | Estimate | Paired 95% interval |
|---|---:|---:|
| Verification-call reduction | +0.033863% | −0.215414% to +0.282059% |
| Complete-request time degradation | −0.186797% | −0.466050% to +0.089231% |
| Native-generation time degradation | −0.020278% | −0.279506% to +0.242691% |
| Cache-maintenance time degradation | −27.478043% | −40.586352% to −12.082362% |

Positive time degradation means slower. BASE used **59,061 calls**, and TAIL used **59,041**. TAIL has **372 request wins, 388 regressions and 264 ties**, saving 763 calls and adding 743. All endpoints emit the same 433,642 output tokens on this panel.

The unrounded TAIL request-time estimate is below the prespecified **+0.1%** retention threshold, and its upper 95% bound is also below +0.1%. Therefore **TAIL meets the stated retention rule and the degradation bound is supported**. The interval crosses zero, so **a serving-speed improvement over BASE is not demonstrated**. The call-count interval also crosses zero; the 20-call reduction does not establish better drafting.

The aggregate complete-request saving is about **1.97955 seconds** across summed per-request means. Recorded cache-maintenance difference contributes about **1.87499 seconds**, versus **0.20779 seconds** from native generation, with the remaining timing components offsetting about 0.10323 seconds. Thus about 94.7% of the observed request-time saving corresponds to the recorded cache component. This is a descriptive accounting decomposition, not proof of a mechanism or kernel-level cause. The large cache difference occurs mainly in the second repeat; all repeats remain in the primary analysis.

Both new endpoints substantially reduce calls and request time relative to frozen F. Their call reductions versus retained AREPO are about 0.6911% for BASE and 0.7247% for TAIL. Those secondary intervals are descriptive; they do not establish that the full asynchronous AdaFlash system was reproduced or that complete-request latency is lower than AREPO. This audit makes no training-inclusive speedup claim.

## Statistical interpretation review: 11/11 categories checked

| Category | Scoped assessment |
|---|---|
| Simpson's paradox | The declared estimand is a pooled request ratio. Request wins and regressions are reported alongside it; aggregate benefit is not asserted for every request or subgroup. |
| Ecological fallacy | Resampling and inference use whole paired requests. No individual-token or universal-request benefit is inferred from the pooled ratio. |
| Berkson/selection bias | The fixed sealed panel and exclusions are checked; no unfavorable result is removed. Findings remain conditional on this eligible coding panel. |
| Collider bias | No post-outcome covariate adjustment or performance-based subset is used. Cache breakdown remains descriptive. |
| Base-rate neglect | All 1,024 requests, gross savings/additions and wins/regressions/ties are retained. No rare-case rate is substituted for the primary total. |
| Regression to the mean | This is a fixed-checkpoint paired comparison on a sealed panel, not selection of requests because they previously performed badly. No learning-curve claim is inferred. |
| Survivorship bias | Complete scored/canonical/warmup coverage is independently verified; zero invalid, unknown or unattempted slots remain. The earlier packaging failure still belongs in campaign accounting. |
| Look-elsewhere effect | TAIL versus BASE and its decision rule were prespecified. All five contrasts are retained; secondary intervals are descriptive without a familywise confirmatory claim. |
| Forking paths | Bootstrap seed, draw count, request pairing, reduction order and retention threshold remain fixed. No outlier/repeat exclusion or post-result tuning was added. |
| Correlation versus causation | The comparison concerns these realized trajectories and endpoints. Cache variation does not identify a causal TAIL mechanism; a single training seed does not establish robustness. |
| Reverse causality | Endpoint training precedes the sealed serving measurements. No causal direction is inferred from correlations within the timing components. |

These checks support the bounded statements above. They do not establish equivalence, superiority over BASE, training-seed robustness, performance on another dataset, or training-inclusive efficiency.

## Independence and remaining audit boundary

The serving auditor uses only the standard library, and the statistics auditor uses the standard library and NumPy. Neither imports the production validators, analysis reducers or model code. Their retained source identities match the previously tested readiness artifacts (11 serving tests and five statistics tests); this review did not change those tools or any experiment setting.

This is an internal independent-implementation audit with shared project context and earlier serving-implementation authorship disclosed, not an external reproduction. A separate local compact-table calculation also reproduced the totals and intervals. Full publication still requires the companion source/resume, training/work and live resource/storage audits; the two passed receipts alone do not certify those scopes.
