# PR66 work, source, retention and resource audit

## Material Passport

- Artifact: completed-evidence validation report for PR66 BASE58/TAIL58.
- Date: November 28, 2026.
- Status: **PASSED for the receipt, source-identity, retention and resource scopes below**. This is CPU inspection of retained execution evidence, not a new model experiment.
- Evidence: `AUDIT_WORK.json`, `AUDIT_WORK_PUBLIC.json`, `AUDIT_RESOURCES_PUBLIC.json` and `POSTFLIGHT.json`. Private input inventories, tensor locators and detailed process records remain outside Git.
- Plan binding: `0997159a261799b3ba99b31cda0f7f699aa7daaca307c1b503b64cf7deab94c4`.
- New model work during these audits: **zero generations, forwards, backwards or Adam steps**.

## Source identity and preserved recovery

The work auditor passed **806,876 checks**, with no failed or missing sections. Its private input inventory contains 877 consumed file identities and no errors. All 116 event archives were independently hashed and streamed; archive-member identities and retirement receipts were checked without extracting the original training artifacts.

The original scientific execution binding remains `ef792694a52395a6c13ea5dabcf7ae64dd1d04ff`. The actual continuation used infrastructure repair commit `6bfc2820bcdaeace26d4370a803dc8d3eaa9a77b`. The source amendment changes only `compact.py`, `entry.py`, `launch.py` and `source_amendment.py` under `experiments/continuation_repair_fullrun/`, together with identified tests and documentary artifacts. The five frozen objective/formula files match their independently pinned PR65 origin, `ab7d8231a70387c7e02f0d9d1feeedd1e80dd258`; scientific Python files outside the approved infrastructure changes remain unchanged.

The live postflight streamed both source inventories and 177 protected historical or sealed files, confirming their recorded byte identities. It also verified the original plan, source amendment, preserved resume snapshot and 13 phase/process provenance records. The local receipt review independently matched the retrieved plan and source-amendment bytes to the work auditor's consumed-input identities, matched the retrieved tensor inventory and private postflight details to the hashes recorded in `POSTFLIGHT.json`, and checked the work/postflight evidence files against the retained remote retrieval identities.

BASE's event-1 packaging failure remains part of the history. The retained failed archive-retirement receipt records 1,045 completed removals; the recovery records the remaining three and **zero new model work**. The original failure, recovery receipts, elapsed clock and consumed card intervals were preserved. The continuation did not repeat the completed event-1 Adam work. There are three production training initialization records because BASE resumed once and TAIL initialized once. A zero failure count in the model-work ledger does **not** mean no process failed: the packaging failure occurred outside the counted model-operation slots.

## Training, qualification and evaluation accounting

Both arms have 58 verified events, 7,424 distinct feedback identities, 14,848 response presentations and 7,424 committed Adam steps. Within each event, the audit checks both shuffled passes, response identity/anchor bindings, accumulation, counters, learning rate, BASE/TAIL flags, allocation invariants and response-wide effective FKL/PAIR numerator and denominator logging. These checks verify the retained execution contract; they do not recompute model gradients.

| Recorded work | Completed count | Scope |
|---|---:|---|
| Training events | 116 | 58 BASE + 58 TAIL |
| Online feedback generations | 14,848 | Both own trajectories |
| Terminal teacher preparation forwards | 14,848 | Separate from draft training |
| Ordinary response forwards / backwards | 29,696 / 29,696 | Response-level training work |
| Committed production Adam steps | 14,848 | 7,424 per arm |
| Included production correctness generations | 8 | Four per arm |
| Shared witness reads / physical forwards | 72 / 72 | Eight responses at nine endpoints |
| Frozen canonical generations | 1,024 | Separate from scored executions |
| Scored evaluation generations | 12,288 | All planned executions |
| Evaluation warmups | 96 | Separately counted |
| Production checkpoint activations | 49 | 48 scoring + one canonical activation |

The shared witness uses fixed released-origin bindings on eight BASE event-1 **training** responses. All nine endpoint receipts preserve conditioning and training state. Here every witness input has valid anchors, so 72 logical reads also mean 72 physical forwards. These are training diagnostics, not independent held-out evidence.

Four disposable qualification cases completed eight response forwards, eight backwards and four Adam steps. Serving qualification completed eight generations. The two qualification processes succeeded without a failed qualification attempt; consumption remains below the sealed caps of eight qualification Adam steps and 16 qualification generations. Seven separately counted startup attempts performed 14 forwards and 14 backwards with **zero Adam steps**. The audit reconciles startup, disposable work and committed training rather than combining them into the main event totals. No unresolved or unknown work remains in the local or global ledgers.

The forward/backward totals above are **response-level operations**. Event receipts additionally retain draft-model, layer, vocabulary-head and objective-chunk invocation counters, including calls made during checkpoint recomputation. The completed-work auditor checks that draft/head observations are present and plausible; it does not independently reconstruct every such call or separately identify recomputation. These counters are not compiler-invocation or GPU-kernel counts. Startup response counts are fully reconciled, but an independently measured compiler/recomputation count must not be inferred from them.

A separate bounded CPU extraction of the same 116 event receipts produces `RECORDED_PHYSICAL_WORK.json`, including per-event rows. Its 350 input identities match the completed-work audit, its extractor identity matches the retained source, and local summation reproduces every arm total:

| Recorded invocation counter | BASE | TAIL |
|---|---:|---:|
| Draft-model forwards | 14,848 | 14,848 |
| Draft-layer forwards | 74,240 | 74,240 |
| Objective-chunk calls | 1,385,356 | 1,385,356 |
| Vocabulary-head calls | 2,770,712 | 2,770,712 |
| Response forwards | 14,848 | 14,848 |
| Backwards attempted / completed | 14,848 / 14,848 | 14,848 / 14,848 |

These counters have nested scopes and **must not be added together**. The extraction adds no model work. Equal observed invocation totals do not imply equal runtime, equal arithmetic cost within a call, or independently counted compiler/GPU-kernel operations; no recomputation-only subtotal is inferred.

## Retention and resource limits

The live inventory verifies four complete recovery states: events 57 and 58 for each arm. Both final event-58 serving exports and the eight shared witness feature packets remain. Earlier recovery states were retired only after the required successor evidence; each retired duplicate export has its retained exact-export proof.

The inventory explicitly verifies absence of 14,848 prepared feature files, 14,848 native capture files, 14,848 terminal feature files, 112 older recovery states and 114 redundant predecessor exports. These are **deleted artifacts, not archived tensors or directly resumable checkpoints**. Compact event evidence, selected complete recoveries, final exports and provenance remain. Disposable qualification serving weights were also retired after their passed numerical/serving receipts; their historical evidence is retained.

| Resource | Audited value | Sealed limit or requirement |
|---|---:|---:|
| Campaign elapsed time, original clock | 37.6984 hours | 72 hours |
| Occupied GPU-card time | 70.5431 card-hours | 120 card-hours |
| Measured remote study allocation | 37.3369 GB | Included in all-location charge |
| Measured peer allocation | 0.5391 GB | Charged conservatively at 2.0000 GB |
| All-location charged allocation | 39.3369 GB | 90 GB |
| Declared projected peak | 73.7575 GB | 90 GB |
| A800 free storage at postflight | 439.8849 GB | 400 GB reserve |

GB denotes decimal bytes. Compiler caches were measured against the sealed baseline, with zero positive growth charged. Peer allocation was conservatively charged at 2 GB total; the retained receipt separately declared a 2 GB remaining-write allowance. Postflight also reserves 64 MiB for its own receipts. The remaining-write admission and free-space checks pass. These figures concern the declared study roots and cache growth, not all historical project data or other server users.

The work audit reconciles 242 recorded resource receipts; the postflight separately checks 119 historical storage/forecast snapshots. They support compliance at the recorded checkpoints and admissions. They are **not continuous measurements of physical peak usage**. At postflight, all six recorded process IDs had terminated, both A800 cards had no compute processes, nine card leases were closed and no model operation remained unresolved. The campaign clock ends at campaign completion; subsequent CPU audit time is separate.

The postflight streamed **98.0935 GB** through hashing in **137.725 seconds**, without tensor deserialization, model initialization or GPU computation. Streamed bytes measure audit reads, which may revisit evidence; they are neither newly allocated disk space nor a tensor-memory footprint.

## Auditor validation and limits

The completed-work reducer has 14 passing synthetic CPU tests. The separate postflight tool has 19 passing tests. Before live postflight execution, its limit-schema check was corrected to include the already sealed forecast multiplier **1.25** and fixed allowance **3,600 seconds**. This corrected the audit's expected schema; it changed no experiment setting, tolerance, work count or resource cap. The executed postflight auditor's identity matches the reviewed local source.

Both tools are separate CPU implementations without production validator/model imports. The work reducer verifies metadata and archive content identities; the live postflight additionally streams source and retained tensor bytes. Hash equality binds retained artifacts to recorded identities. It does not independently establish numerical correctness of optimizer contents, rerun restoration, or recompute the objective. Earlier native qualification and exact-boundary receipts provide that execution evidence.

This is an **internal independent-implementation audit with shared implementation authorship and task context disclosed**, not a blind external review or GPU reproduction. Serving token validity and statistical re-reduction are covered by the companion audit. Passing the present checks supports complete, attributable and resource-accounted execution; it does not by itself demonstrate TAIL efficacy, superiority, equivalence or training-inclusive speedup.
