# PR75 training, lineage and cost audit

The independent CPU audit passed: **5,205 checks, zero unresolved failures, and all 104 new arm-events examined**. It read the retained training and predictor records directly on A800 using only Python's standard library. It did not import production validators, fit a predictor, load tensors, construct an optimizer, generate responses, or run GPU work. The authenticated compact results are in [RESULT.json](received/training_cpu_002/RESULT.json); [INPUT_IDENTITIES.json](received/training_cpu_002/INPUT_IDENTITIES.json) identifies its raw inputs. [TRANSFER_VERIFIED.json](received/TRANSFER_VERIFIED.json) authenticates the four retrieved audit files against their remote copies.

## Completion and lineage

| Quantity | CURRENT | COMMON_SCORE |
|---|---:|---:|
| Own starting boundary | E6 / 768 Adam steps | E6 / 768 Adam steps |
| New events | E7–E58: 52 | E7–E58: 52 |
| New own-feedback responses | 6,656 | 6,656 |
| New ordinary Adam steps | 6,656 | 6,656 |
| New response presentations | 13,312 | 13,312 |
| Final cumulative Adam steps | 7,424 | 7,424 |
| Final cumulative presentations | 14,848 | 14,848 |
| First deployed predictor | P7 | J7 |
| Last deployed predictor | P58 | J58 |
| Final published, unused next predictor | P59 | J59 |
| Successful new predictor fits | 52 | 52 |
| Final cumulative predictor rows | 51,795 | 159,819 |

Each event's 128 prepared response IDs and input ordinals match the corresponding original sealed training window exactly. Each response appears once in each of two passes; the 256 presentation records have the expected alternating accumulation boundaries, constant `3e-4` learning rate at optimizer updates, and cumulative counters. Saved training observations retain the same response IDs and sampled anchors as their presentation records, and the audited numeric metrics are finite.

The complete E6 predictor publications and final E58 private histories retain the inherited D0/D4/D5/D6 buckets, models, historical scaler and refreshes unchanged. Each new transition is present exactly once. The event's fixed predictor is the preceding completed publication; only after the new transition is complete is its next predictor published. All new labels are binary outcomes determined by the retained paired block's post-event matching-prefix length at the saved follower position. The paired blocks cover the diagnostic bindings exactly. COMMON_SCORE's LOW constant is independently reproduced from earlier completed LOW rows with the original response/block/follower balancing; its HIGH comparison references the same-event CURRENT predictor without inserting CURRENT outcomes into COMMON_SCORE's history.

These checks support the intended own-history continuation. They do **not** describe COMMON_SCORE as active from released initialization: both arms inherit the shared E4 ancestry and their distinct completed E5/E6 trajectories.

## Work and source identity

The raw work ledgers have unique, closed operations with no unaccounted failures or unresolved attempts. Across both arms they record 13,312 new feedback generations, 13,312 teacher preparations, 26,624 ordinary training presentations/response forwards/backwards, 13,312 Adam steps, and 13,312 diagnostic response forwards. The separately counted disposable startup is four response forwards and four backwards, with **zero Adam steps**. These are response-level operation counts; they are not counts of every kernel, head-projection chunk or checkpoint recomputation.

The root `QUALIFICATION.json` is explicitly **CPU preparation and own-E6 metadata/history admission**, with zero model forwards or optimizer steps. Exact tensor restoration and final recovery/export agreement are retained native execution checks, which passed for both arms. This audit verified those receipts; it did not independently replay tensor restoration.

The execution commit is `d5f30ef8397ce4a05c03a8c9001977a665ccbde5`. Fresh postflight byte/SHA checks match all **2,003** sealed source files, each protected E6 recovery/export/publication/plan, the pinned original training manifest, and all five serving exports against their retained identities. The sealed plan's canonical binding also matches. Six additional input/configuration files receive current identities only because the audit lacks historical content hashes for them; this is not claimed as independent proof of their historical byte equality.

The serving work ledger separately closes the declared 1,024 canonical generations, 15,360 scored generations, 120 warmups, 60 scored checkpoint activations and one canonical activation. Exact serving-output validation and statistical inference belong to the separate serving audit.

## Cost comparison

The per-event costs reconstructed from raw `RESULT`, `PREPARED`, transition and refresh records agree with the report's event tables and totals.

| Measured component, E7–E58 | CURRENT | COMMON_SCORE | COMMON_SCORE minus CURRENT |
|---|---:|---:|---:|
| Ordinary training timer | 34,661.230 s | 35,916.038 s | +1,254.807 s (+3.6202%) |
| Feedback collection | 10,772.685 s | 10,777.961 s | +5.277 s (+0.0490%) |
| Before/after diagnostic readouts | 1,149.635 s | 1,198.618 s | +48.983 s (+4.2608%) |
| Predictor fitting | 5.645 s | 20.171 s | +14.527 s |
| Entire arm worker | 53,267.957 s | 55,827.157 s | +2,559.200 s (+4.8044%) |

COMMON_SCORE therefore incurred a modestly larger ordinary-training timer and a larger overall continuation cost. The large percentage increase in the tiny CPU-fit timer should not obscure its **14.5-second absolute addition**. These arms collect their own feedback and run sequentially, so these are observed trajectory costs, not a controlled matched-batch kernel-overhead measurement. The component timers overlap in places; they must not be added blindly or used to claim training-inclusive speedup.

All three native processes closed successfully. The report's **35.21410-hour** campaign value ends at completion of the last model process. The final supervisor value is **35.23594 hours**, including **78.621 seconds** of subsequent report work. Occupied GPU time remains **65.52652 card-hours**. Both are inside the declared 72-hour elapsed and 120-card-hour limits.

At 167 recorded storage admissions, minimum free space was **433.688 GB** and maximum charged study storage was **58.567 GB**. Every recorded admission preserved the 400 GB reserve plus its remaining write allowance, and stayed inside the 90 GB study limit. This verifies recorded boundaries, not continuous filesystem monitoring.

## Preserved audit-checker correction

The first CPU audit is retained in [training_cpu_001](received/training_cpu_001/RESULT.json). Its only failures were 104 incorrect checker assumptions that a response ID should contain the arm's session name. The native schema uses the sealed request ID for `record_id`, and stores session identity separately. The corrected checker compares response IDs directly against the sealed input order; all 104 windows pass. The second audit also distinguishes the supervisor clock from the model-process clock and verifies the original input manifest and plan binding. **No training, fitting, generation, scientific setting or retained experimental record was changed or repeated.**

The independent raw-record audit found no unresolved training, predictor-lineage, accounting or protected-identity issue within its stated scope. It does not replace raw serving validation, prove bitwise equality through a fresh native replay, or establish that COMMON_SCORE improves serving performance.
