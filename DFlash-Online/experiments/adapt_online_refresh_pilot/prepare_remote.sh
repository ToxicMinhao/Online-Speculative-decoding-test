#!/usr/bin/env bash
set -euo pipefail
source /data/sources/minhao/EAGLE_SPEC/setup/a800/a800_env.sh
source /opt/conda/etc/profile.d/conda.sh
conda activate /data/conda_envs/minhao/dflash_specforge_20261022
source /data/sources/minhao/EAGLE_SPEC/setup/a800/a800_env.sh
study_source=/data/sources/minhao/adapt_online_refresh_source_20261130_001/DFlash-Online
study_run=/data/sources/minhao/runs/dflash_adapt_online_refresh_20261130/pilot_001
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$study_source:$study_source/training:$study_source/inference:$study_source/tests:/data/sources/minhao/tmp/adaptive_continuation_cpu_test_support_20261128.zip"
cd "$study_source"
python -m pytest -p no:cacheprovider -q tests/test_adapt_online_refresh*.py tests/test_adaptive_continuation_discount.py tests/test_adaptive_continuation_readout.py tests/test_tail_adapt_readout.py tests/test_continuation_repair.py tests/test_repair_conditional_kl.py tests/test_kplus_objective.py tests/test_prefix_allocation.py
python -m experiments.adapt_online_refresh_pilot.prepare \
  --root "$study_run" \
  --parent-plan /data/sources/minhao/runs/dflash_adaptive_continuation_20261128/pilot_001/sealed/PLAN.json \
  --source-manifest /data/sources/minhao/adapt_online_refresh_source_20261130_001/SOURCE.json \
  --commit "$1"
python -m experiments.adapt_online_refresh_pilot.qualify --plan "$study_run/sealed/PLAN.json"
