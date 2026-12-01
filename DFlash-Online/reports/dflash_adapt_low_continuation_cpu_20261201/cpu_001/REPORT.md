# LOW-continuation CPU replay

## Material Passport

Experiment-agent run/validate; **CPU execution completed, interpretation ANALYZED**. Execution commit `1a2da7d4732a22568c94fcb90557cce7341f519a`; scientific reference PR71 `e7ce43359836065af41669fc665eb1872dfc6cd9`. Input locations and exact command are in [RUN.json](RUN.json). No change to the project stage, production training or serving code, Graduate, or OnlineSpec.

**Recommendation: proceed to a short GPU comparison, subject to the user's next decision.** The existing predictor design distinguishes LOW reachability well beyond a constant, and graded eligibility produces a measurable, restrained allocation change. Joint fitting has a small adverse HIGH forecasting signal that must remain a risk, not be described as harmless. This CPU result does not establish training or serving benefit, authorize that follow-up, or adopt the extension.

## What the replay establishes

All retained observations were available: **384 responses and 24,576 blocks** across D_init, shared D4 and CUMULATIVE D5–D7. D_init is one historical transition, not events 0–3 pooled. The three fits used D_init+D4, then added D5, then D6; D7 labels never entered a fitted model. The original twelve features, P0 scaler, response/block/follower weighting and fitting settings stayed fixed. All three fits succeeded, with no fallback or retry.

Held-out D5–D7 contains **192 responses / 12,288 blocks**: 3,016 HIGH, 6,098 LOW and 3,174 no-error. The prediction cohort has 6,205 LOW followers in 2,480 blocks across all 192 responses, and 3,016 HIGH followers in 1,246 blocks across 189 responses. Native correctness, including ties, defines eligibility. Of the LOW blocks, 2,359 receive a positive JOINT score; 121 eligible blocks have no positive support. Zero labels, regressions, no-error blocks and zero-eligibility responses remain in the appropriate coverage/normalization accounting. [Coverage and historical outcomes](COHORTS.csv).

## LOW prediction is useful; HIGH impact is slightly adverse

Loss improvement is reference loss minus joint loss; positive favors JOINT. LOW uses the past-LOW prevalence constant, while HIGH uses the actual causal P5/P6/P7 predictors.

| Held-out transition | LOW log-loss improvement [95% CI] | HIGH log-loss improvement [95% CI] |
|---|---:|---:|
| D5 | +0.12831 [0.08725, 0.16542] | −0.00149 [−0.01026, 0.00757] |
| D6 | +0.12806 [0.09244, 0.16289] | −0.00760 [−0.01403, −0.00109] |
| D7 | +0.14664 [0.11112, 0.18254] | −0.00216 [−0.01015, 0.00671] |
| **Pooled** | **+0.13434 [0.11213, 0.15562]** | **−0.00378 [−0.00815, 0.00092]** |

LOW pooled log loss falls **0.642155 → 0.507819**, a 20.92% relative reduction. Brier falls **0.224937 → 0.168602**; improvement 0.05634 [0.04763, 0.06499]. Both metrics improve in every transition. This supports useful LOW differentiation under the retained trajectory.

HIGH pooled log loss rises **0.547460 → 0.551239** (about 0.69%). Brier rises 0.1859999 → 0.1869146; improvement −0.000915 [−0.002703, 0.001003]. All three HIGH log-loss point differences are adverse; D6's unadjusted interval excludes zero. The pooled interval does not establish harm, equivalence, or preservation of HIGH quality. The observed size is small enough to justify an exploratory matched pilot alongside the much larger LOW forecasting improvement; that is a judgment, not a new numerical acceptance rule. [All eventwise/pooled metrics](PREDICTIVE_METRICS.csv).

The LOW weighted target prevalence is 34.15%. The prior-data constants are 0.34751, 0.34815 and 0.34830. Joint predictions separate low- and high-reachability followers:

| Fixed probability bin | Mean prediction | Observed prevalence |
|---|---:|---:|
| [0, 0.2) | 0.0979 | 0.1015 |
| [0.2, 0.4) | 0.2914 | 0.2769 |
| [0.4, 0.6) | 0.4979 | 0.5127 |
| [0.6, 0.8) | 0.6909 | 0.6993 |
| [0.8, 1] | 0.8301 | 0.7864 |

The top bin has only 1.98% of weighted LOW mass. This is a descriptive reliability table, not a claim of perfect calibration. [Reliability](LOW_RELIABILITY.csv), [numeric predictions](FOLLOWER_PREDICTIONS.csv), [models and fit settings](MODELS.json).

## Actual allocation movement is small but observable

These are four CPU views, not four trained arms. The repair-budget denominator is **Σ B_R = 4,941.124658**, over 192 response pools and 9,114 repair occurrences. Moved share is **Σ[0.5 Σ |a_candidate−a_reference|] / Σ B_R**; it is not a percentage of total model gradients or Adam displacement.

| Contrast | Meaning | Raw moved mass | Moved share |
|---|---|---:|---:|
| JOINT_GATED vs CURRENT | Expanded fitting only | 0.063204 | 0.001279% |
| JOINT_SOFT vs JOINT_GATED | Enable graded LOW eligibility | 5.748418 | 0.116338% |
| JOINT_SOFT vs CONST_LOW_SOFT | Learned vs constant LOW probabilities | 2.423427 | 0.049046% |
| **JOINT_SOFT vs CURRENT** | **Full proposed change** | **5.750996** | **0.116390%** |

The total-change moved shares are 0.12496%, 0.11450% and 0.11001% for D5/D6/D7. Every response is active and all 9,114 repair coefficients change in FP32, though most changes are tiny. The fraction of exactly unchanged effective coefficients is zero. The signed multiplier-change mean/median is −0.000172/−0.000779; its absolute 95th percentile is 0.007073 and maximum 0.109376. These are changes in **a/beta**, not relative percentage changes from the old multiplier. The effective coefficient absolute 95th percentile/max is 0.00001420/0.00033307. [Summary](ALLOCATION_SUMMARY.csv), [per-response contrasts](ALLOCATION_RESPONSES.csv), [all views](ALLOCATION_VIEWS.csv).

Net raw coefficient mass entering LOW from HIGH is **3.300869** (0.06680% of the pooled repair budget). Within LOW, 1,390 coefficients increase and 4,708 decrease; within-response LOW redistribution is 2.447551. This is not a uniform LOW boost. The adjacent-mismatch/later-correct stratum gains net 4.539548; several-adjacent-error/later-correct blocks gain 0.533180; blocks without a correct follower lose 1.771859. HIGH loses net 3.300868 but retains its required coefficient lower bound. Counts and full strata are in [ALLOCATION_STRATA.csv](ALLOCATION_STRATA.csv).

The largest response moved share is **0.49994%**, versus 0.11639% pooled. Its f_R is 0.10282 and s_R is 0.01314. The ten largest shares span 0.34526–0.49994%; they are spread across D5, D6 and D7. [Top ten per contrast, numeric summaries and C/X patterns](TOP_RESPONSES.csv). The small aggregate therefore does not hide a large response-wide transfer, although individual multipliers can move more.

**All 192 observed pools are mixed HIGH/LOW.** There are no observed all-HIGH, all-LOW, empty or singleton response pools in this replay. Fixtures verify that unequal all-LOW scores redistribute, equal scores return reference coefficients exactly, singleton/empty handling is neutral, and zero LOW scores recover the old allocator. These are implementation checks; empirical all-LOW usefulness remains unmeasured. [Repair-level scores and coefficients](ALLOCATION_BLOCKS.csv), [response-wide moments](ALLOCATION_POOLS.csv).

## Verification, cost and limits

All **28 focused CPU tests** pass on A800; the local checks cover the same 28 cases. Saved HIGH labels/identities were preserved; 3,982 recorded feature vectors pass their existing tolerance. For 3,016 held-out HIGH followers and 192 saved response allocations, CURRENT matches historical forecasts/allocations within existing FP32 tolerances: maximum probability/coefficient difference 1.19e−7, score difference zero. All 768 allocation views conserve the repair budget and satisfy their bounds at inherited tolerances; maximum absolute response mass residual is 7.63e−6. No tolerance was widened. C preservation budgets and the denominator including no-error prefixes remain unchanged.

Feature reconstruction uses the handoff-permitted raw scalar route with log1p applied once, checked against production features (maximum difference 1.34e−7). Predictor inference and deployment-style allocation use FP32; fitting and aggregate reporting use their inherited FP64 arithmetic. The score and normalization retain physical eight-block reductions and complete-response pooling. Existing modules were reused, not modified.

A800 CPU execution took **13.307 seconds**, two threads, peak process RSS **1.265 GB**. Three fits took 0.147 seconds total. Model/checkpoint loads, model forwards, drafter Adam steps, feedback collection and serving generations were all **zero**. No GPU pilot started. Final observed A800 free space was 431.546 GB, above the 400 GB reserve; no historical artifact cleanup was needed. [Execution checks/costs](RUN.json), [CPU tests](CPU_TESTS.log).

Intervals use the fixed 2,000 paired whole-response draws, PCG64 seed 20261201, event-stratified for pooled results. Sources and indices are disjoint across all retained transitions. These conditional intervals do not include predictor refitting or trajectory uncertainty. All 16 event/role/metric intervals are reported without multiplicity adjustment; the strong consistent LOW effect and the smaller HIGH trade-off are not separate confirmatory discoveries.

The ARS 11-item interpretation check covered aggregation reversals, ecological/selection/collider bias, base rates, regression to the mean, survivorship, multiple searching/forking, causality and reverse causality. Eventwise directions are shown, all prescribed observations and outcomes are retained, transformations/contrasts stayed fixed, and prospective labels enter only later fits. Parent-correct follower eligibility and the historical policy limit generalization. No outcome-weighted coefficient sum is interpreted as counterfactual benefit.

The analysis uses at-most-64-anchor diagnostic pools, not up-to-512-anchor training pools. Child outcomes came from historical cumulative ADAPT. **Useful LOW prediction and nonzero coefficient movement do not show that the new coefficients cause repair, survive BF16/Adam execution, or improve serving.** A short matched training comparison against cumulative ADAPT is the justified next test; it has not been launched.
