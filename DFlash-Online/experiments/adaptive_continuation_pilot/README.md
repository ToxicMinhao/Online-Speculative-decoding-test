# Adaptive continuation: one warm event

This experiment compares existing TAIL with CONST and ADAPT. Both new arms add
discounted credit for correct followers beyond another error; only ADAPT uses
the frozen historical contextual predictor. The existing C/K+/PAIR objective,
response-wide repair allocation, selected-support denominator and native
training/serving path are reused.

The branch starts from PR67 publication
`e8bd6a434f25d3e5464891903972fd720f1947c9`. The private sealed plan records the
actual execution commit and exact artifact identities. Historical sources and
Graduate are unchanged.

## Data and state

All arms restore the complete PR60 CONTROL event-two state: 256 Adam steps,
512 presentations and two completed events. One common buffer is collected from
original stream entries 256–383. Each arm then completes 128 steps and 256
presentations, ending at 384/768/three events. TAIL runs first; CONST and ADAPT
verify its natural order and anchor trajectory without forcing the sampler.

CONST and ADAPT are fitted once on the retained PR64 PAIR1→CONTROL transition,
before any new feedback is generated. The full-data fit preserves PR67's equal
response/block/follower weighting, twelve features, FP64 fitting procedure and
fixed regularizer. New labels never enter fitting. Parameters are frozen, but
training features and detached discounts are recomputed from current logits.

Native BF16 model, FKL, Adam and logits remain unchanged; margin, prediction,
PAIR and allocation arithmetic remain FP32. The original block16, 512-anchor,
eight-block projection, two-pass, microbatch1/accumulation2 settings remain.
No suffix position receives direct loss.

## Execution

Use the established A800 environment helper, explicit training environment,
compiler paths and model locations. The plan inherits the qualified runtime
and designated GPUs. Source staging must contain exactly the published source.

```bash
python -m experiments.adaptive_continuation_pilot.prepare \
  --root RUN --parent-plan CONTROL_PLAN --pilot-plan PR65_PLAN \
  --historical-records PR64_RECORDS --source-manifest SOURCE_JSON --commit COMMIT
python -m experiments.adaptive_continuation_pilot.launch --plan RUN/sealed/PLAN.json
python -m experiments.adaptive_continuation_pilot.finish \
  --plan RUN/sealed/PLAN.json --output RUN/report
```

The launch collects the common pool, runs three disposable one-step native
checks on its first two responses, records parent readouts, trains all three
arms, reads their endpoints and evaluates them. No disposable state becomes a
serving checkpoint. Source, numerical, state or output failures preserve the
attempt and stop execution; this command never silently retries it.

The maximum feature pool and collection overlap are admitted first. Once its
actual size is known, all three final recovery/export pairs and remaining
work are admitted together, preserving the 400 GB reserve. No historical
artifact retirement is assumed. The operational watchdog is twelve hours;
the initial execution estimate is one to two hours, excluding implementation.

## Measurements and limits

There are 384 production and three disposable Adam steps. Fixed draft-only
readouts use up to 64 anchors per response, seed 20261128, at the common parent
and all three children: at most 512 response forwards. Two read-only shards
may run on separate A800s; no other model work overlaps timed serving.

Fresh serving uses the existing 128-request OpenCode development panel, frozen-F
canonical outputs and two warmups. The prescribed group/repeat rotation gives
1,152 scored generations, 18 activations and 36 warmups. Calls use one validated
trajectory per request; latency uses three-repeat request means. All contrasts
share 10,000 paired request bootstrap draws. Mechanism and prospective prediction
intervals use 2,000 whole-response draws; both use PCG64 seed 20261128.

ADAPT versus CONST is primary. The practical rule is observed request-time
degradation at most +0.1% versus TAIL; the confidence bound and speed superiority
are reported separately. Prediction is tested using parent features and TAIL's
new endpoint labels. Predictive value is distinct from the effect of allocating
weight. These are reused development requests and one training transition;
timing repeats do not establish training-seed robustness.

The final report includes anonymous per-request/repeat tables, source and work
accounting, fitted parameters, fixed-block outcomes, prediction transfer,
allocation activity and endpoint tensor differences. Private prompts, tokens,
features and recovery tensors remain outside Git. The experiment stops at its
report without automatic confirmation, tuning or another event.
