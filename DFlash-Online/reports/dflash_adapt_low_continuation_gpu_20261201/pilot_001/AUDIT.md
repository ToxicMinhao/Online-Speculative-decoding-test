# Final audit

## Material Passport

ARS experiment-agent validate; interpretation status ANALYZED. Scientific execution: `74cf551b1616176d0339dd0a223875fde9abf49b`; all GPU work is from that checkout. These are CPU reanalyses of retained evidence, not a new training experiment or independent model replication.

| Check | Result |
|---|---:|
| New CPU cases, Fenrir / A800 | 41 / 41 pass |
| Inherited A800 cases | 132 pass after the disclosed missing-fixture staging repair |
| Separate randomized FP32 coefficient/gradient comparisons | 192 pass across 96 pools |
| CPU native-receipt and serving audit | 28,352 checks, zero failures |
| CPU forecast and prefix audit | 269,236 checks, zero failures |
| Staged scientific source entries after execution | 1,960 unchanged |
| Exact native E4 restoration and final E6 state/export | Both arms pass |
| First scheduled update: response identities, anchors, RNG and initial matrix | Match |
| Final scored / warmup generations | 768 / 24 valid |
| Invalid / unknown / unattempted executions | 0 / 0 / 0 |
| New Adam / presentations / feedback / readout forwards | 512 / 1,024 / 512 / 512 |
| Disposable startup | 4 forwards, 4 backwards, zero Adam total |

The first audit imports no production report reducer. It checks exact work accounting, chronological predictor history, the two small matrix/RNG receipts directly on CPU, raw output/termination and native trace counts, balanced order, repeat consistency, and independently recomputes all serving intervals from 10,000 paired request draws. It took 6.237490 seconds. Full model/optimizer equality relies on native execution receipts; no model tensor replay is claimed.

The forecast/prefix checker independently reconstructs roles, useful repairs, lost prefixes, reachability labels and saved predictor probabilities; it recomputes hierarchical prediction losses and 2,000 event-stratified whole-response bootstrap draws. It took 4.563602 seconds. It shares context and its author with the production reporting code, so this is an independent arithmetic implementation, not a blinded researcher review. Seven audit-fixture tests pass. One initial fixture assertion demanded more than 20,000 checks although the fixture produced 14,854; that arbitrary test-only threshold was corrected to 10,000, as recorded in FORECAST_PREFIX_AUDIT_PLAN.md. No experimental threshold changed.

The separate native/serving audit's three fixture tests pass, including deliberate raw-output, repeat-count and reported-interval corruption. Original preparation/test-invocation failure logs remain under checks/. None of these CPU repairs repeated training, feedback or serving.

The observed request-time degradation is +0.2085413558% (95% interval −0.2586365903% to +0.6608979545%), exceeding the +0.1% point tolerance. Verification-call reduction is −0.1893427103% (−0.6606308945% to +0.2989781967%). Both recomputations match the report. Keep CURRENT for this pilot; neither statistical equivalence nor reliable inferiority is established.

Audit sources, numeric outputs and source identities are included here. Private prompts, canonical token arrays, full model tensors and raw runtime captures remain outside Git.

Publication preserves the generated CSV CRLF endings and raw pytest-log whitespace byte-for-byte. A generic Git whitespace check flagged those formats; the documentation/source/JSON/YAML check passes. No numeric result or failure log was reformatted, and no experiment was repeated.
