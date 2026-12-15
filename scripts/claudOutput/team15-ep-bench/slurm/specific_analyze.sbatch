#!/bin/bash
#SBATCH -J ep-analyze
#SBATCH -A m4999
#SBATCH -C cpu
#SBATCH -q regular
#SBATCH -N 1
#SBATCH -t 02:00:00
#SBATCH -o analyze-%j.out

set -euo pipefail

cd "${SLURM_SUBMIT_DIR}"
source ./activate_env.sh

RESULTS_ROOT="/pscratch/sd/t/tog4/ep-bench/results_full"
RUN_DIR="${RESULTS_ROOT}/gpu-ep8-alltoall/20261206-213620-j62786854"

echo "[analyze] target=${RUN_DIR} start=$(date)"
python bench/analyze.py "${RUN_DIR}" --all-runs --trace-metrics
echo "[analyze] done=$(date)"