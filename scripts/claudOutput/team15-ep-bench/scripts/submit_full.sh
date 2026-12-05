#!/bin/bash
set -eo pipefail
cd /pscratch/sd/t/tog4/ccl-bench/scripts/claudOutput/team15-ep-bench
source ./activate_env.sh >/dev/null
export EPB_RESULTS_OVERRIDE=/pscratch/sd/t/tog4/ep-bench/results_full
export VLLM_ENGINE_READY_TIMEOUT_S=900
export EPB_NCCL_DEBUG=0
mkdir -p "$EPB_RESULTS_OVERRIDE"
CONC="1 2 4 8 16 32 64 128 256"
A=m4999
sub() { local N=$1 T=$2 S=$3
  sbatch -A $A -N $N -C "gpu&hbm80g" -t $T slurm/perlmutter_ep_full.sbatch $S --concurrency $CONC; }
sub 1 06:00:00 gpu-ep4-allgather
sub 1 06:00:00 gpu-ep4-alltoall
sub 2 10:00:00 gpu-ep8-allgather
sub 2 12:00:00 gpu-ep8-alltoall
