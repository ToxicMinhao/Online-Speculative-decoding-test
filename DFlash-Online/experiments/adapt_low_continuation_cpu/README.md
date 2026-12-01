# LOW continuation: retained-observation CPU replay

This experiment extends eligibility to parent-correct LOW followers after adjacent
errors. It leaves all production training and serving modules unchanged. Three
joint HIGH/LOW estimators use P0's fixed scaler and completed transitions only;
four allocation views are offline comparisons, not trained arms.

Read `records.py` for cohort construction, `allocation.py` for FP32 scoring and
response-wide coefficients, `analysis.py` for paired summaries, and `run.py` for
the chronological D5/D6/D7 replay. Original HIGH features, forecasts and
allocations are checked against the existing path and saved diagnostic records.
The report recommendation is interpreted after inspecting effect sizes and
uncertainty; there is no new automatic acceptance threshold.

Run the exact `python -m experiments.adapt_low_continuation_cpu.run` command from
HANDOFF.md with CUDA hidden and two BLAS/OMP threads. This opens compact JSON
observations and predictor parameters only. No model checkpoint, teacher feature,
model forward, optimizer step or serving generation is required.

Focused checks:

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
python -m unittest discover -s experiments/adapt_low_continuation_cpu -t .
```

Main tables are written by the analysis entry point. `REPORT.md` is the reviewed
interpretation of those fixed outputs. Token strings, prompts and full native
receipts stay outside Git; numeric predictors, features, outcomes and C/X patterns
are sufficient to review the reported measurements.
