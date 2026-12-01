# Cumulative-history implementation review

## Material Passport

Mode: experiment-agent run. Status: CPU review complete; native execution pending. Scientific source: PR70 publication b15b4a3cecd1c5bde7e1d2c9cfc2461709b327e2 (executed20e0e2451242451f667d819ad47d0a52163476a8). The new execution revision will be sealed before launch.

The sole scientific change is predictor-data retention. The inherited fitter, fixed scaler, feature transforms, BF16 draft training and native serving remain unchanged. Explicit CUMULATIVE metadata preserves historical PR70 labels. Shared E4 is authenticated against its original contract before new metadata is attached; its published P5 is installed, although the drafter snapshot recorded the P0 used in E4. There is no E4 refit or repeat.

The three scoped coding agents used shared context. A separate read-only review of the trainer/campaign and preparation found no blocking issue; this is source review, not independent native replication. Focused tests cover cumulative import and idempotence, warm CPU BF16/Adam/RNG restoration, phase resumes, three-event accounting, one-arm serving and historical ID mapping, and report arithmetic. Fenrir validation:132 relevant tests passed in128.56s, plus5 preparation/launch checks passed in3.12s (137 total). The CPU environment emitted its existing FlashAttention-availability and TorchScript-deprecation warnings; no model/GPU work was performed. Native full-state restoration remains a required check in the actual trajectory.

Storage admission retired only two obsolete PR69 E57 recovery files:13.1656GB reclaimed,441.1200GB free. Final58 and all PR70 endpoints/results are preserved. The36.6716GB conservative new peak fits above the400GB reserve. Exact retirement paths and capabilities lost are retained in RETIREMENT.json.

Estimated new runtime is65–75minutes after preparation, with about two hours reserved for planning, using PR70’s measured E5–7 worker and single-checkpoint evaluation. No efficacy conclusion is available yet. Final historical timing comparisons cannot establish the+0.1% latency bound because their intervals omit between-session drift.
