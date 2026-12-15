#!/bin/bash
#SBATCH -J ep-analyze
#SBATCH -A m4999
#SBATCH -C cpu
#SBATCH -q regular
#SBATCH -N 1
#SBATCH -t 02:00:00
#SBATCH -o analyze-%j.out

set -eo pipefail
cd /pscratch/sd/t/tog4/ccl-bench/scripts/claudOutput/team15-ep-bench
source ./activate_env.sh
python bench/analyze.py /pscratch/sd/t/tog4/ep-bench/results_full --trace-metrics
ls -l /pscratch/sd/t/tog4/ep-bench/results_full/analysis
