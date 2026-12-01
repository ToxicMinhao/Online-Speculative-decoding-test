# Graded LOW-continuation pilot

This pilot starts CURRENT and JOINT_SOFT independently from the retained shared
PR70 event-four state, then runs their own feedback events five and six. The
scientific formula and counts are fixed in [HANDOFF.md](HANDOFF.md).

- `online_feedback/graded_continuation.py` replaces only the response continuation
  correction with PR72's six additive moments. Existing CURRENT code is unchanged.
- `history.py` imports exactly J5 and D_init+D4, then fits on completed own events.
- `readout.py` supplies expanded forecasts to the existing native read-only loop.
- `training.py` preserves native warm restoration, sampling and Adam, and captures
  one predeclared first-update matrix without an extra update.
- `campaign.py` reuses the original event lifecycle with explicit two-event hooks.
- `serving.py` measures both final E6 checkpoints; `report.py` performs CPU reduction.

Source the established A800 helper and use `run_remote.sh`, or run:

```bash
python -m experiments.adapt_low_continuation_pilot.run \
  --shared-root /data/sources/minhao/runs/dflash_adapt_online_refresh_20261130/pilot_001 \
  --cpu-root /data/sources/minhao/runs/dflash_adapt_low_continuation_cpu_20261201/cpu_001 \
  --root /data/sources/minhao/runs/dflash_adapt_low_continuation_gpu_20261201/pilot_001
```

`--prepare-only` validates retained identities and peak resources without model
work. `--resume` preserves the clock and completed phases; partial optimizer work
must be reconciled, never silently replayed. The handoff permits routine
implementation repair/resume while retaining every failed attempt.

CURRENT runs before JOINT_SOFT, with feedback on devices.A and training on devices.B.
Final paired serving uses devices.A while B is quiet. No extra qualification
optimizer steps are added. Two disposable startup forwards/backwards per arm are
counted separately. Final states/exports and full histories stay private on A800;
public outputs omit responses, token arrays and model tensors.

CPU checks:

```bash
python -m unittest discover -s experiments/adapt_low_continuation_pilot -t . -p 'test_*.py'
```
