# CURRENT / COMMON_SCORE full continuation

This adapter starts from PR74 publication `7e607c6b232ea729bdf46f544de4760ae3c70579`.
It resumes each own E6 recovery and **next** P7/J7 publication, then runs E7–E58.
The objective, predictor fit and native training/serving operations remain shared
with the executed pilots. Graduate is a separate worktree and is not involved.

The first six historical events remain immutable. Each new event collects 128
own responses, trains two passes/128 Adam updates, reads 64 matched responses
before/after training, then appends that completed event once and fits the next
predictor. The predictors stay fixed during each event. No optimizer reset or
seed reset occurs; final cumulative counters are 7,424 updates/14,848 presentations.

## Entry points

First use `python -m experiments.adapt_common_score_confirmation.prepare --help`.
Preparation requires the source manifest/commit, both retained roots, original
input-only projection and source receipt, exposure inventory and all subsequent
reserved input manifests, baseline locators/identities and duration forecast.
It seals a fresh 1,024-request panel and the final serving schedule before model
work. Its passed receipt covers CPU admission only; exact native own-state
restoration and disposable startup are checked during the actual trajectory.

After preparation, run:

```bash
python -m experiments.adapt_common_score_confirmation.run \
  --current-root /data/sources/minhao/runs/dflash_adapt_low_continuation_gpu_20261201/pilot_001 \
  --common-root /data/sources/minhao/runs/dflash_adapt_common_score_20261201/pilot_001 \
  --output-root /data/sources/minhao/runs/dflash_adapt_common_score_confirmation_20261202/confirm_001
```

Add `--resume` only after inspecting/reconciling the preserved failure. It keeps
the original clock and completed phases. Completed event boundaries and
post-training readout/publication phases resume without repeating Adam updates;
unknown generation outcomes and partial optimizer events require reconciliation.
No automatic scientific retry or replacement request is performed.

Separate endpoints:

```bash
python -m experiments.adapt_common_score_confirmation.serving --plan RUN/sealed/PLAN.json
python -m experiments.adapt_common_score_confirmation.report --plan RUN/sealed/PLAN.json
```

All endpoint timing uses the same physical A800 after training closes on both
cards. For five available endpoints the schedule contains 15,360 scores, 120
warmups and 1,024 separate frozen-F canonical generations. AREPO denotes the
released AdaFlash loss in this framework, not its complete adaptive serving system.

## Work and retention

New work is 13,312 own responses, 26,624 presentations and 13,312 Adam updates
across the two arms, with at most 13,312 diagnostic response forwards. Startup
and any interrupted work remain separately counted. P59/J59 are saved, not used.

Original E6 parents stay in place. A durable local successor replaces its
superseded recovery/export. The latest two full predictor publications retain
all accumulated fitting rows; older publications become summaries only after
their bucket contents are verified equal to the newer cumulative prefix.
Per-event raw responses, compact before/after observations, validity and costs
remain. Feature packets are retired only after the completed event is recorded.

Operational ceilings are 72 elapsed hours, 120 occupied GPU-card-hours, 90 GB
new allocation and a 400 GB free reserve. They do not change the learning
settings. The preflight budgets actual state/export/feature overlap and history
growth, rather than treating these ceilings as an estimate.

The primary practical decision uses unrounded complete-request degradation:
at most +0.1% retains COMMON_SCORE. The 95% interval is reported separately;
a point pass alone does not establish equivalence, improvement or a degradation
bound. Whole-request bootstrap uses 10,000 shared PCG64 draws, seed 20261202.
