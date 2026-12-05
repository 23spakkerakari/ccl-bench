#!/bin/bash
# usage: bash scripts/submit_ep8.sh [gpu-ep8-allgather] [gpu-ep8-alltoall]
set -eo pipefail
cd /pscratch/sd/t/tog4/ccl-bench/scripts/claudOutput/team15-ep-bench
source ./activate_env.sh >/dev/null
export EPB_RESULTS_OVERRIDE=/pscratch/sd/t/tog4/ep-bench/results_full
export VLLM_ENGINE_READY_TIMEOUT_S=900
export EPB_NCCL_DEBUG=0
mkdir -p "$EPB_RESULTS_OVERRIDE"

CONC="4 8 16 32 64 128 256"     # no c=1, c=2
ACCT=m4999_g
WALL=${WALL:-04:00:00}          # override: WALL=05:00:00 bash scripts/submit_ep8.sh ...
SETTINGS=("$@")
[ ${#SETTINGS[@]} -eq 0 ] && SETTINGS=(gpu-ep8-allgather gpu-ep8-alltoall)

for S in "${SETTINGS[@]}"; do
  sbatch -A $ACCT -N 2 -C "gpu&hbm80g" -t $WALL \
    slurm/perlmutter_ep_full.sbatch $S --concurrency $CONC
done
