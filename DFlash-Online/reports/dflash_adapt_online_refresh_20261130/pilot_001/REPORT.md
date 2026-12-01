# ADAPT online predictor refresh: short pilot

## Material Passport

Mode: experiment-agent run/validate. Status: ANALYZED. Sources: retained execution receipts; this CPU reduction is not an independent model replication. Stage 1/project None unchanged.

Execution `20e0e2451242451f667d819ad47d0a52163476a8`. **Recommendation: retain FROZEN ADAPT (the original P0 predictor) for the mechanism freeze.** Both draft models trained; “FROZEN” refers only to the predictor. This applies the fixed unrounded pilot rule; no window/feature/optimizer search or large experiment follows.

| Decision measure | Observed result (paired 95% CI where applicable) |
|---|---|
| Complete-request change, ONLINE vs FROZEN | +0.197366 [-0.382760, +0.783430]% |
| Verification calls | 7351 → 7370; reduction -0.258468 [-0.845425, +0.317592]% |
| Native accepted tokens/call | 5.815127193579105 → 5.797557666214383 |
| Prospective E5–E7 log-loss improvement, P0−ONLINE | +0.000931 [-0.004448, +0.006534] |
| Prospective E5–E7 Brier improvement, P0−ONLINE | +0.000348 [-0.002039, +0.002788] |
| Refreshes | 4 fitted / 0 skipped; 3 newly fitted versions deployed before E5–E7 |
| Diagnostic repair-coefficient movement, E5–E7 | L1 0.261831507 |
| Added measurement/fitting cost | Readouts 91.518s; fits 0.055s |
| ONLINE−FROZEN E5–E7 training time | +24.788s |

Observed +0.1% serving rule met: False. The interval supports the +0.1% bound: False; faster serving supported: False. Statistical significance is not an additional selection gate, and an interval crossing zero is not equivalence. One trajectory on a reused development panel; intervals are descriptive, not extra selection gates or causal repair evidence.

Both variants restored the retained PR68 ADAPT event-3 complete recovery: 384 Adam updates/768 presentations. One shared P0 event4 (128 new updates) produced the common branch point. FROZEN and ONLINE each completed events5–7 with their own target-verified feedback. Each logical endpoint is event7 at 896 updates/1,792 presentations; physical work is seven events/896 new updates/1792 presentations, counting the shared event once. The original 7,424-update horizon, training objective, FP32 score/PAIR arithmetic, BF16 drafter and decoding remain fixed.

Serving reused the PR68/PR65 128-request OpenCode development panel, two warmups and retained native-F references. Both new event7 exports were measured on designated GPU0, with no concurrent training. All 768 scored generations and24 warmups across12 activations passed canonical-token/termination and repeated-count checks. Three repeats are averaged within request, then complete-request sums define degradation; negative means faster. Calls use one deterministic trajectory, with no historical-state call gate.

Call wins/regressions/ties: 44/57/27; gross calls saved/added: 84/103. Complete-request wins/regressions/ties: {'wins': 52, 'regressions': 76, 'ties': 0}. The serving intervals use 10,000 paired whole-request PCG64 draws, seed20261130, common across metrics. Native generation, cache, other/residual time, acceptance, repeats and terminations are in the accompanying tables.

| Event | Deployed | Eligible responses / blocks / followers | Log-loss improvement [95% CI] | Brier improvement [95% CI] | Coefficient L1 |
|---|---|---|---|---|---:|
| E4 (bootstrap context) | P0 | 64 / 436 / 966 | +0.000000 [+0.000000, +0.000000] | +0.000000 [+0.000000, +0.000000] | 0 |
| E5 | P5 | 63 / 429 / 1116 | +0.000731 [-0.004164, +0.006297] | +0.000585 [-0.001586, +0.003126] | 0.066197634 |
| E6 | P6 | 64 / 407 / 951 | +0.005059 [-0.000153, +0.010793] | +0.002561 [+0.000274, +0.005129] | 0.049113482 |
| E7 | P7 | 62 / 410 / 949 | -0.003126 [-0.017366, +0.011782] | -0.002177 [-0.008423, +0.004340] | 0.14652039 |

Forecasts compare P0 and the deployed predictor on the same pre-event features and same ONLINE outcomes, after 128 updates on exactly the same response/anchor. Eligibility uses the pre-event HIGH/later-follower rules, including correctly predicted zero-margin ties; the target is complete-prefix reachability. E4 is shared bootstrap context; only E5–E7 enter prospective pooled results. The 2,000 whole-response PCG64 draws (seed20261130) are stratified by event when pooled. Precomputed equal-block/equal-follower response losses preserve sampled-response multiplicity and equal eligible-response weighting; events do not receive equal mass.

Same-forward score and repair-coefficient movement use the saved diagnostic anchors (at most 64 per selected response), not the full native training anchor pool. Signed prefix change, lost-prefix token/block counts, prevalence, mean probabilities and history membership appear per event in PREDICTOR_EVENTS.csv/DIAGNOSTICS.json. Full-training allocation activity is preserved separately. Better forecasts and allocation movement alone do not establish the causal value of additional repair weight.

| Physical branch | Training s | Collection s | Teacher preparation s | Readout s | Fitting s |
|---|---:|---:|---:|---:|---:|
| BOOTSTRAP | 670.674 | 222.078 | 8.924 | 23.413 | 0.013 |
| FROZEN | 1969.268 | 645.819 | 26.251 | 0.000 | 0.000 |
| ONLINE | 1994.057 | 646.564 | 26.275 | 68.105 | 0.042 |

Serving phase wall time 910.601s; diagnostic response readouts 512/512, actual forwards 512. Readout wall time includes allocation replay; fit times are separate. Worker, training, checkpoint, publication and persistence timers can nest and must not be summed blindly. Shared/bootstrap work, startup work and any failed physical attempts remain separate in WORK_ACCOUNTING.json and TRAINING_COSTS.json. No training-inclusive speedup is claimed.

Campaign elapsed/occupied-card hours: 2.2925/4.3285.

Actual prepare/run/resume/report command receipts are in COMMANDS.json; endpoint/recovery locations in ENDPOINTS.json; execution revision and configuration references in RUN.json. Predictor snapshots and three-bucket history membership are retained; P8 is saved after E7 and was not deployed in scored training. Private feedback/tokens and compact observations stay in the run directory. Transient teacher tensors may have been retired after labels were preserved; they are not described as archived.

This is one inherited training origin and one reused development panel. Timing repeats and response bootstrap samples are not independent adaptive-training replications. The eleven statistical interpretation checks and scope limits are recorded in STATISTICAL_SCOPE.json. The pilot closes this extension choice; it does not authorize a 58-event continuation, Graduate integration or another search.

## Qualification, review, and resource receipts

The focused CPU suite passed on both Fenrir and A800: **110 tests each**. The actual historical D0 refit reproduced P0’s FP32 probabilities exactly (maximum absolute difference zero). Three native trainer startups used six response forwards/backwards and **zero Adam steps** in total; weights, optimizer, RNG, counters, and history were restored exactly. No scientific module from the pinned base was changed. Execution stayed at `20e0e2451242451f667d819ad47d0a52163476a8`; later commits only publish evidence.

[Native receipt review](NATIVE_RECEIPT_REVIEW.json) records 18 passed checks, including quiet timing boundaries and exact checkpoint publication. [CPU arithmetic review](FINAL_AUDIT.md) independently recalculates the reported quantities from saved tables within this shared-context task; it is not a separate model replication. [Qualification](QUALIFICATION.json), [preparation](PREPARATION.json), and [operation notes](OPERATIONS_NOTES.md) preserve the successful checks and nonexperimental preparation/transfer errors. There were no experimental retries.

[Storage receipts](STORAGE_RETIREMENT.json) record 2,696 retired paths inside this pilot: transient capture/prepared features and superseded event-5/6 states/exports. Their cumulative payload was 89.312 GB; that is retired volume, not net free-space gain. The minimum free space recorded in those retirement receipts was 415.907 GB. Postflight free space was 427.976 GB, with both cards idle and the run occupying 27.202 GB. Shared event 4, final event 7, original parents, source, private responses, and compact observations remain. Deleted teacher tensors and intermediate endpoints are not archived.

The shared bootstrap’s readouts cost 23.413 s; ONLINE events 5–7 added 68.105 s of readouts and 0.042 s of fitting. Across all four measured transitions, readouts and fitting cost 91.518 s and 0.055 s, including the saved-but-unused P8 fit. ONLINE’s E5–7 training was 24.788 s longer (+1.259%); its whole worker was 87.916 s longer. These are measurements on two own-feedback trajectories, not an isolated timing estimate of predictor fitting. No training-inclusive speedup is established.
