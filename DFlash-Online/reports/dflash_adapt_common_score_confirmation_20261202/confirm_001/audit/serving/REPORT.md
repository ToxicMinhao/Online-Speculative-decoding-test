# PR75 serving and raw-validity audit

## Material Passport

- Mode: ARS experiment validation; status **ANALYZED**.
- Date: December 3, 2026. Experiment execution commit: `d5f30ef8397ce4a05c03a8c9001977a665ccbde5`.
- Scope: independently implemented retained-record audit, executed on A800 CPU. No experiment rerun, model loading, new generation, optimizer work or scientific retry.
- Inputs: completed `confirm_001` raw canonical/serving records, sealed inputs and schedule, measurement/report tables, publication receipts and resource boundaries.
- Audit source: [audit_serving.py](audit_serving.py), SHA256 `7e4be6c3a77f99d0ddc03e47bfde6ca5e5f3c76a097c7315f0b8914b94da206b`. It imports only Python's standard library and does not invoke production validators.

## Result

**Passed: 3,715,513 checks; zero failures.** The audit took 30.073 seconds. Three focused CPU fixtures also passed, covering malformed canonical/count evidence, stop-clipped versus native acceptance, and the balanced schedule.

| Retained work | Complete generations | Verification forwards |
|---|---:|---:|
| Untimed frozen-F canonical collection | 1,024 | 65,156 |
| Scored five-arm comparison | 15,360 | 877,497 |
| Declared activation warmups | 120 | 9,396 |
| Total audited raw records | **16,504** | **952,049** |

All 60 activations follow the sealed three-repeat/four-group schedule, including the alternating adjacent CURRENT/COMMON_SCORE pair and rotated baselines. Each activation has its two declared warmups and 256 scored requests. There are no missing, additional, invalid, unknown or unattempted serving slots, and no resume warmups or automatic retries.

Every scored and warmup output matches its declared frozen-F canonical token IDs and termination. All 952,049 verification blocks independently reconstruct the returned outputs and obey proposal geometry, first-mismatch acceptance, EOS/cap clipping and native-versus-stop-clipped count conventions. Each endpoint/request has consistent counts across its three scored repeats. The 1,024 newly generated canonical records bind to the sealed panel and released frozen endpoint; warmups retain their declared inherited references.

The auditor independently maps raw counters/times to every measurement, then to `ALL_REPEATS.csv`, `WARMUPS.csv`, `PER_REQUEST.csv` and endpoint/repeat totals. Raw-to-measurement comparisons are exact. Independently ordered report reductions use only a numerical comparison allowance of `1e-12` relative / `1e-10` absolute; this changes no experiment gate or scientific tolerance.

## Recomputed endpoint counts and acceptance

These totals use one validated trajectory per request, after repeat consistency checks. Each endpoint returns 416,616 tokens over 1,024 requests: 1,020 EOS terminations and four length-capped responses. Committed progress is 415,592, excluding the initial target token per request.

| Endpoint | Calls | Native accepted draft tokens | Native accepted / call | Committed progress / call | Mean request output tokens / call |
|---|---:|---:|---:|---:|---:|
| CURRENT | 56,261 | 359,331 | 6.386858 | 7.386858 | 7.892299 |
| COMMON_SCORE | 56,310 | 359,282 | 6.380430 | 7.380430 | 7.894275 |
| F | 65,156 | 350,436 | 5.378415 | 6.378415 | 6.634885 |
| OSD | 57,903 | 357,689 | 6.177383 | 7.177383 | 7.676971 |
| AREPO | 56,869 | 358,723 | 6.307883 | 7.307883 | 7.824320 |

The final column is the mean of each request's token/call ratio. It is not a pooled ratio or native acceptance plus one. Stop-clipped matched-token counts are retained separately and were also checked against every block.

## Runtime and evidence limits

All raw runtime records preserve block 16, context 4,096, capture-disabled serving and the established native SGLang/FA3/cache contract. The sealed plan additionally preserves greedy BF16, physical context 4,112, concurrency one and CUDA graphs. All 60 publication receipts report valid checkpoint refresh, empty caches and matching fused helpers; each of the five initial loaded-weight receipts reports exact equality. Export-unchanged receipts cover all five endpoints. This audit inspects those retained receipts; it does not reload checkpoint tensors.

All **61 retained boundary snapshots** report no foreign GPU work, training or artifact transfer; only the allowed serving worker runs on the designated physical A800. These are bounded snapshots, not continuous hardware/process monitoring, so they cannot exclude every transient event between checks. The smallest recorded free space was 433.688 GB; largest charged allocation was 58.567 GB. Each retained boundary satisfies the original clock/resource limits and the 400 GB reserve. Post-audit evidence records both cards idle and 433.640 GB free.

Frozen-F agreement is a native-verifier correctness check, **not a newly generated independent target-only oracle**. Timing/statistical interpretation belongs to the separate final statistical audit. This serving audit does not establish training-seed robustness, end-to-end training-inclusive speedup or equivalence between methods.

Raw traces remain on A800. They were not copied to Fenrir for this audit. [INPUT_IDENTITIES.json](received/INPUT_IDENTITIES.json) binds every consumed file by SHA256 and byte length: 16,527 files, 3,179,558,551 bytes. Authenticated local copies contain the audit output, identities and exact staged helper. [TRANSFER_VERIFIED.json](received/TRANSFER_VERIFIED.json) records successful verification of those three artifacts; their hashes and local/staged source equality were rechecked locally.

Detailed machine-readable evidence: [RESULT.json](received/RESULT.json), [POSTFLIGHT.json](received/POSTFLIGHT.json), [transfer manifest](received/SERVING_TRANSFER.json). This is a separate implementation of the checks within the same shared-context review team, not an external replication of the experiment.
