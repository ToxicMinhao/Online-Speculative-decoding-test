# TAIL/ADAPT long confirmation

Continue each PR68 arm from its own complete event-3 state through event 58.
Only `TAIL` and `ADAPT` train. The objective implementations and frozen discount
model are reused unchanged; own feedback, shuffling and anchor draws advance
naturally. The original training manifest is read in place.

The new wrapper handles complete-state restoration, bounded own-feedback
collection, two disposable loader updates, rolling retention, four one-event
diagnostic transitions and the final two-arm serving comparison. It does not
refit the predictor or change the learning recipe. Review `training.py` for the
state boundary, `campaign.py` for the event loop, `readout.py` for diagnostics,
and `analysis.py` for the prespecified decision. `report.py` uses CPU receipts
only and never loads a model or starts generation.

## Run locations and commands

The actual clean execution commit is sealed in `PLAN.json` and copied into every
report; the starting publication is `c70620a438a52c86a539022b4bbc54eec4ea7eac`.
Run the approved prepare script only once after storage and source admission.
Its full input paths and invocation are retained alongside the sealed plan.

```bash
source /data/sources/minhao/EAGLE_SPEC/setup/a800/a800_env.sh || exit 1
cd /data/sources/minhao/tail_adapt_confirmation_source_20261128_001/DFlash-Online || exit 1
CONFIRM_RUN=/data/sources/minhao/runs/dflash_tail_adapt_confirmation_20261128/confirm_001
CONFIRM_PYTHON=/data/conda_envs/minhao/dflash_specforge_20261022/bin/python
export PYTHONPATH="$PWD:$PWD/training:$PWD/inference"

# CPU preparation: the script retains all exact input/receipt arguments.
bash /data/sources/minhao/runs/dflash_tail_adapt_confirmation_20261128/preparation/prepare_remote.sh \
  "$(git rev-parse HEAD)"

# Start once; both arms and final evaluation follow the sealed plan.
$CONFIRM_PYTHON -u -m experiments.tail_adapt_confirmation.launch \
  --plan "$CONFIRM_RUN/sealed/PLAN.json"

# Resume from an explicitly reconciled complete boundary, preserving the clock.
$CONFIRM_PYTHON -u -m experiments.tail_adapt_confirmation.launch \
  --plan "$CONFIRM_RUN/sealed/PLAN.json" --resume

# CPU-only reduction after successful completion; automatically run by launch.
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  $CONFIRM_PYTHON -m experiments.tail_adapt_confirmation.report \
  --plan "$CONFIRM_RUN/sealed/PLAN.json"
```

An interrupted in-flight update is not an implicitly valid recovery. Preserve
its evidence and reconcile the latest complete boundary before using `--resume`.
Repeated work remains in physical ledgers; committed counters do not count it
twice. The launch uses TAIL then ADAPT with the two-card trainer/server placement,
followed by quiet timing on physical A. No competing training or transfers belong
inside timed serving.

## Fixed scope

Each arm adds 55 events, 7,040 own-feedback responses, 14,080 presentations and
7,040 Adam steps. Both finish at 7,424 steps / 14,848 presentations. Two disposable
loader updates and their compile startup are separately recorded and discarded.
Events 4/16/32/58 use at most 256 diagnostic response forwards altogether. The
final fresh panel adds 1,024 native-F canonical generations, 6,144 scored
generations and 48 warmups across 24 balanced activations. F is not a scored
competitor or a separately executed target-only AR reference.

The resource limits remain 72 elapsed hours, 120 occupied card-hours, 90 GB of
new peak allocation and 400 GB free reserve. Each arm retains complete events
57/58 and its event-58 export; earlier completed transient tensors are retired
only after compact evidence and a newer boundary persist. Historical parents
are never retirement candidates in this runner.

The final rule is the unrounded observed complete-request degradation:
`100 * (sum(mean_time_ADAPT) / sum(mean_time_TAIL) - 1) <= 0.1` selects ADAPT;
otherwise select TAIL. The paired 95% interval is reported separately and is
not another selection gate. No tuning or further campaign follows automatically.

`report/` contains the recommendation, copied run provenance, endpoint locators,
per-request/repeat tables, event allocation/cost tables, stage and pooled
diagnostics, qualification and physical-work accounting. Public tables use
sealed ordinals. Private prompts, token arrays, raw traces and detailed bindings
remain under the run root. Lossless compressed event receipts may be read after
their feature tensors have been retired; retired tensors are not archives.
