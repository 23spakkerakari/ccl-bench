#!/bin/bash
# EP8 all-to-all, staged: smoke -> unprofiled sweep -> traced points.
#   1. smoke : c4, gate on failures (stops early if the server is broken)
#   2. sweep : every concurrency with profiling OFF (the robust path; its results are
#              safe on disk before any profiler runs)
#   3. trace : only the chosen concurrencies, with profiling ON, in the same run id.
#              Each traced point re-measures that concurrency, so its bench/c<N>.json
#              and its kineto traces come from the same pass.
# If the profiler kills the server, stage 2 results are already saved.
#
#   sbatch -A m4999_g -N 2 -C gpu -t 05:00:00 slurm/perlmutter_ep8_a2a_staged.sbatch
#   other traced points / sweep points (COLON-separated; sbatch --export splits on commas):
#       sbatch ... --export=ALL,TRACE_POINTS=16:64 slurm/perlmutter_ep8_a2a_staged.sbatch
#   The sweep starts at c4: in the Dec 12 run the EP8 all-to-all server died while moving
#   from c1 to c2 (a data-parallel rank timed out in execute_dummy_batch), and earlier
#   EP8 runs also start at c4. To retry c1/c2 anyway: SWEEP_POINTS=1:2:4:8:16:32:64:128:256
#   single pass, every sweep point traced (each point measured once, traces from the
#   same pass; fewer GPU hours than staged, but a crash loses the later points):
#       sbatch -A m4999_g -N 2 -C gpu -t 04:30:00 --export=ALL,SWEEP_PROFILE=all slurm/perlmutter_ep8_a2a_staged.sbatch
#   cheap experiment, traced points only (no sweep), light profiler settings:
#       sbatch -A m4999_g -N 2 -C gpu -t 02:00:00 --export=ALL,STAGES=smoke:trace,TRACE_POINTS=16:64 slurm/perlmutter_ep8_a2a_staged.sbatch
#   TRACE_LIGHT=0 restores the full profiler settings (5 steps, tensor shapes).
#   smoke only: --export=ALL,STAGES=smoke  with  -t 01:15:00
#   results go to results_full unless EPB_RESULTS_OVERRIDE is set
#SBATCH -J ep8-a2a
#SBATCH -q regular
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH -c 128
#SBATCH -o slurm-%x-%j.out

set -o pipefail
SETTING=gpu-ep8-alltoall
# SWEEP_PROFILE: which sweep points are profiled DURING the sweep (none | all | first |
# colon list like 4:16:64). Default none = unprofiled sweep followed by a separate trace
# stage. With anything else, tracing happens inside the sweep (single pass, each point
# measured once) and the separate trace stage is skipped by default.
SWEEP_PROFILE="${SWEEP_PROFILE:-none}"
if [[ "$SWEEP_PROFILE" =~ ^[0-9]+(:[0-9]+)*$ ]]; then
  SWEEP_PROFILE_YAML="[${SWEEP_PROFILE//:/, }]"
elif [[ "$SWEEP_PROFILE" =~ ^(all|first|none)$ ]]; then
  SWEEP_PROFILE_YAML="$SWEEP_PROFILE"
else
  echo "[a2a] SWEEP_PROFILE must be none, all, first or like 4:16:64 (got '$SWEEP_PROFILE')"; exit 1
fi
if [[ "$SWEEP_PROFILE" == none ]]; then DEFAULT_STAGES="smoke sweep trace"; else DEFAULT_STAGES="smoke sweep"; fi
STAGES="${STAGES:-$DEFAULT_STAGES}"
STAGES="${STAGES//:/ }"      # allow STAGES=smoke:trace (sbatch --export cannot carry spaces safely)
# TRACE_LIGHT=1 (default): lighter profiler settings for traced points (3 steps, no tensor
# shapes) so the per-rank trace export is shorter. Set TRACE_LIGHT=0 for 5 steps + shapes.
TRACE_LIGHT="${TRACE_LIGHT:-1}"
LIGHT=()
if [[ "$TRACE_LIGHT" == 1 ]]; then
  LIGHT=('s/^\(  fine_grained_steps:\) .*/\1 3/' 's/^\(  record_shapes:\) .*/\1 false/')
fi
TRACE_POINTS="${TRACE_POINTS:-16:64:256}"     # concurrencies to profile, colon separated
SWEEP_POINTS="${SWEEP_POINTS:-4:8:16:32:64:128:256}"
for v in TRACE_POINTS SWEEP_POINTS; do
  if [[ ! "${!v}" =~ ^[0-9]+(:[0-9]+)*$ ]]; then
    echo "[a2a] $v must look like 4:16:64 (got '${!v}')"; exit 1
  fi
done
SWEEP_ARGS="${SWEEP_POINTS//:/ }"
TRACE_YAML="[${TRACE_POINTS//:/, }]"          # 1:16:64 -> [1, 16, 64]
TRACE_ARGS="${TRACE_POINTS//:/ }"             # 1:16:64 -> 1 16 64
SWEEP_TIMEOUT="${SWEEP_TIMEOUT:-190m}"        # smoke + sweep + trace must fit inside -t
TRACE_TIMEOUT="${TRACE_TIMEOUT:-80m}"
cd "${SLURM_SUBMIT_DIR}"
source ./activate_env.sh
export EPB_RESULTS_DIR="${EPB_RESULTS_OVERRIDE:-/pscratch/sd/t/tog4/ep-bench/results_full}"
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
echo "[a2a] run_id=${RUN_ID} stages=${STAGES} sweep=${SWEEP_ARGS} sweep_profile=${SWEEP_PROFILE_YAML} trace_points=${TRACE_YAML} light=${TRACE_LIGHT} nodes=${NODES[*]} dir=${RUN_DIR}"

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
    || { echo "[a2a] generated config $1 is not valid YAML (TRACE_POINTS=${TRACE_POINTS})"; return 1; }
}
CFG_SMOKE=$(make_cfg smoke "$NOPROF" 's/^\(  min_prompts:\) .*/\1 20/')
CFG_SWEEP=$(make_cfg sweep "s/^\(  profile_points:\) .*/\1 ${SWEEP_PROFILE_YAML}/" "${LIGHT[@]}")
CFG_TRACE=$(make_cfg trace "s/^\(  profile_points:\) .*/\1 ${TRACE_YAML}/" "${LIGHT[@]}")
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
  # SWEEP_ARGS is deliberately unquoted so it splits into separate concurrencies
  run_stage sweep "$CFG_SWEEP" "${SWEEP_TIMEOUT}" $SWEEP_ARGS
fi

if [[ " $STAGES " == *" trace "* ]]; then
  # TRACE_ARGS is deliberately unquoted so it splits into separate concurrencies
  run_stage trace "$CFG_TRACE" "${TRACE_TIMEOUT}" $TRACE_ARGS
fi
echo "[a2a] finished $(date)"
