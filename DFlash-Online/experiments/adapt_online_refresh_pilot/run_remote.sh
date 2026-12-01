#!/usr/bin/env bash
set -u
source /data/sources/minhao/EAGLE_SPEC/setup/a800/a800_env.sh || exit 1
source /opt/conda/etc/profile.d/conda.sh || exit 1
conda activate /data/conda_envs/minhao/dflash_specforge_20261022 || exit 1
source /data/sources/minhao/EAGLE_SPEC/setup/a800/a800_env.sh || exit 1
study_source=/data/sources/minhao/adapt_online_refresh_source_20261130_001/DFlash-Online
study_run=/data/sources/minhao/runs/dflash_adapt_online_refresh_20261130/pilot_001
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CC=/data/conda_envs/minhao/dflash_tree_qualification_v2/bin/x86_64-conda-linux-gnu-gcc
export CXX=/data/conda_envs/minhao/dflash_tree_qualification_v2/bin/x86_64-conda-linux-gnu-g++
export PYTHONPATH="$study_source:$study_source/training:$study_source/inference:$study_source/tests"
cd "$study_source" || exit 1
python -u -m experiments.adapt_online_refresh_pilot.launch --plan "$study_run/sealed/PLAN.json" "$@"
execution_status=$?
printf '%s\n' "$execution_status" > "$study_run/EXIT_CODE"
exit "$execution_status"
