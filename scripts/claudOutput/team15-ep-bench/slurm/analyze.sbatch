#!/bin/bash
#SBATCH -J ep-analyze
#SBATCH -C cpu
#SBATCH -q shared
#SBATCH -t 02:00:00
#SBATCH -n 1
#SBATCH -c 16
#SBATCH -o slurm-%x-%j.out

set -eo pipefail
cd "${SLURM_SUBMIT_DIR}"
source ./activate_env.sh
python bench/analyze.py "$@"
