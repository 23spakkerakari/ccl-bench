#!/bin/bash
# EP8 all-to-all: smoke test -> ONE sweep in which the chosen points are also profiled.
# Same as perlmutter_ep8_a2a.sbatch, except the sweep stage is no longer run with
# profiling off. Benchmark numbers and traces therefore come from the same run id,
# so summary.csv and trace_metrics.csv line up. (Per the harness, the profile pass is
# separate from the measured run, so profiling does not affect the measured numbers.)
#
#   sbatch -A m4999_g -N 2 -C "gpu&hbm80g" -t 05:30:00 slurm/perlmutter_ep8_a2a_traced.sbatch
#   fewer traced points (saves hours) - separate the concurrencies with COLONS, because
#   sbatch --export splits on commas:
#       sbatch ... --export=ALL,PROFILE_POINTS=1:16:64:256 slurm/perlmutter_ep8_a2a_traced.sbatch
#   smoke only: add  --export=ALL,STAGES=smoke  and  -t 01:15:00
#SBATCH -J ep8-a2a
#SBATCH -q regular
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH -c 128
#SBATCH -o slurm-%x-%j.out

set -o pipefail
SETTING=gpu-ep8-alltoall
STAGES="${STAGES:-smoke sweep}"
PROFILE_POINTS="${PROFILE_POINTS:-all}"       # all | first | none | 1:16:64:256
if [[ "$PROFILE_POINTS" =~ ^[0-9]+(:[0-9]+)*$ ]]; then
  PROFILE_POINTS="[${PROFILE_POINTS//:/, }]"       # 1:16:64 -> [1, 16, 64]
fi
SWEEP_TIMEOUT="${SWEEP_TIMEOUT:-300m}"        # must fit inside the sbatch -t
cd "${SLURM_SUBMIT_DIR}"
source ./activate_env.sh
export EPB_RESULTS_DIR="${EPB_RESULTS_OVERRIDE:-${EPB_RESULTS_DIR}}"
export VLLM_ENGINE_READY_TIMEOUT_S=900
export EPB_NCCL_DEBUG=0

if ! python bench/run_benchmark.py --help 2>&1 | grep -q -- "--config"; then
  echo "[a2a] run_benchmark.py has no --config flag; aborting before any servers start"; exit 1
fi

RUN_ID="$(date +%Y%m%d-%H%M%S)-j${SLURM_JOB_ID}"
RUN_DIR="${EPB_RESULTS_DIR}/${SETTING}/${RUN_ID}"
TMP="$(mktemp -d)"
mapfile -t NODES < <(scontrol show hostnames "${SLURM_JOB_NODELIST}")
HEAD="${NODES[0]}"
HEAD_IP="$(getent ahostsv4 "${HEAD}" | awk 'NR==1{print $1}')"
echo "[a2a] run_id=${RUN_ID} stages=${STAGES} profile_points=${PROFILE_POINTS} nodes=${NODES[*]} dir=${RUN_DIR}"

export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-hsn}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-hsn0}"

NOPROF='s/^\(  profile_points:\) .*/\1 none/'

# Build and validate every config BEFORE any server starts, so a typo costs seconds.
make_cfg() {   # name sed-expr...
  local out="${TMP}/exp_$1.yaml"; shift
  cp configs/experiments.yaml "$out"
  for e in "$@"; do sed -i "$e" "$out"; done
  echo "$out"
}
validate_cfg() {   # fail fast if a generated config is not valid YAML
  python -c "import sys, yaml; yaml.safe_load(open(sys.argv[1]))" "$1" \
    || { echo "[a2a] generated config $1 is not valid YAML (PROFILE_POINTS=${PROFILE_POINTS})"; return 1; }
}
CFG_SMOKE=$(make_cfg smoke "$NOPROF" 's/^\(  min_prompts:\) .*/\1 20/')
CFG_SWEEP=$(make_cfg sweep "s/^\(  profile_points:\) .*/\1 ${PROFILE_POINTS}/")
CFG_TRACE=$(make_cfg trace 's/^\(  profile_points:\) .*/\1 [16]/')
for c in "$CFG_SMOKE" "$CFG_SWEEP" "$CFG_TRACE"; do validate_cfg "$c" || exit 1; done
echo "[a2a] configs ok: $(grep -h '^  profile_points:' "$CFG_SMOKE" "$CFG_SWEEP" "$CFG_TRACE" | tr -s ' ' | paste -sd'|')"

SERVER_PIDS=()
for i in "${!NODES[@]}"; do
  srun --overlap -N1 -n1 -w "${NODES[$i]}" -c 120 --cpu-bind=none \
    python bench/launch_server.py --setting "${SETTING}" --run-id "${RUN_ID}" \
      --node-rank "${i}" --head-addr "${HEAD_IP}" &
  SERVER_PIDS+=($!)
done
cleanup() {
  for p in "${SERVER_PIDS[@]}"; do kill -INT "$p" 2>/dev/null || true; done
  sleep 20; scancel "${SLURM_JOB_ID}"
}
trap cleanup EXIT

run_stage() {  # name cfg timeout concurrencies...
  local name=$1 cfg=$2 to=$3; shift 3
  echo "[stage:$name] start $(date)"
  timeout "$to" srun --overlap -N1 -n1 -w "${HEAD}" -c 8 --cpu-bind=none \
    python bench/run_benchmark.py --setting "${SETTING}" --run-id "${RUN_ID}" \
      --host localhost --config "$cfg" --concurrency "$@"
  local rc=$?
  echo "[stage:$name] rc=$rc $(date)"
  return $rc
}
check_ok() {   # bench json
python - "$1" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
ok, bad = d.get("completed", 0), d.get("failed", 0)
print(f"[gate] completed={ok} failed={bad}")
sys.exit(0 if ok > 0 and bad == 0 else 1)
PY
}

if [[ " $STAGES " == *" smoke "* ]]; then
  run_stage smoke "$CFG_SMOKE" 40m 4
  if ! check_ok "${RUN_DIR}/bench/c4.json"; then
    echo "[a2a] SMOKE TEST FAILED -- stopping to save node-hours"; exit 1
  fi
  echo "[a2a] smoke test passed"
fi

if [[ " $STAGES " == *" sweep "* ]]; then
  run_stage sweep "$CFG_SWEEP" "${SWEEP_TIMEOUT}" 1 2 4 8 16 32 64 128 256
fi

# Optional extra stage, only if you ask for it with STAGES="smoke sweep trace":
if [[ " $STAGES " == *" trace "* ]]; then
  run_stage trace "$CFG_TRACE" 30m 16
fi
echo "[a2a] finished $(date)"
