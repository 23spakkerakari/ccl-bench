#!/bin/bash
# Build summary_final.csv and trace_metrics_final.csv where gpu-ep8-alltoall comes from
# TWO different runs on purpose:
#   benchmark numbers (Pareto, latency, throughput)  <- OLD_RUN (full c4..c256 sweep)
#   trace metrics (kernel breakdown)                 <- NEW_RUN (traced c16 and c64)
# All other settings are copied unchanged from the existing summary.csv / trace_metrics.csv.
# Nothing is overwritten: the originals stay as they are.
#
# Run it either way:
#   sbatch -A <cpu_account> slurm/splice_a2a.sbatch        (CPU job, survives logout)
#   bash slurm/splice_a2a.sbatch                           (login node, run inside tmux)
#SBATCH -J ep-splice
#SBATCH -C cpu
#SBATCH -q regular
#SBATCH -N 1
#SBATCH -t 01:00:00
#SBATCH -o splice-%j.out

set -eo pipefail
REPO="${REPO:-/pscratch/sd/t/tog4/ccl-bench/scripts/claudOutput/team15-ep-bench}"
ROOT="${ROOT:-/pscratch/sd/t/tog4/ep-bench/results_full}"
ATTIC="${ATTIC:-/pscratch/sd/t/tog4/ep-bench/results_attic/gpu-ep8-alltoall}"
OLD_RUN="${OLD_RUN:-20261206-213620-j62786854}"     # benchmark numbers
NEW_RUN="${NEW_RUN:-20261213-011009-j63100791}"     # traces
SET=gpu-ep8-alltoall
TMP="${TMP:-/pscratch/sd/t/tog4/ep-bench/tmp_splice}"
A="$ROOT/analysis"

cd "$REPO"
source ./activate_env.sh

find_run() {   # look in results_full, then in the attic
  for base in "$ROOT/$SET" "$ATTIC"; do
    [[ -d "$base/$1" ]] && { echo "$base/$1"; return 0; }
  done
  return 1
}
OLD_DIR=$(find_run "$OLD_RUN") || { echo "run $OLD_RUN not found in $ROOT/$SET or $ATTIC"; exit 1; }
NEW_DIR=$(find_run "$NEW_RUN") || { echo "run $NEW_RUN not found in $ROOT/$SET or $ATTIC"; exit 1; }
echo "[splice] benchmark numbers from $OLD_DIR"
echo "[splice] traces           from $NEW_DIR"
ls "$OLD_DIR/bench" | tr '\n' ' '; echo

rm -rf "$TMP"
mkdir -p "$TMP/sum/$SET" "$TMP/trc/$SET"

# 1. old run: benchmark results only (fast, no traces needed)
rsync -a --exclude profiler_raw --exclude 'ccl/' "$OLD_DIR/" "$TMP/sum/$SET/$OLD_RUN/"

# 2. new run: only workload folders that really have kineto traces
rsync -a --exclude profiler_raw --exclude 'ccl/' "$NEW_DIR/" "$TMP/trc/$SET/$NEW_RUN/"
mkdir -p "$TMP/trc/$SET/$NEW_RUN/ccl"
for d in "$NEW_DIR"/ccl/*/; do
  n=$(find "$d" -maxdepth 1 -name 'kineto_trace_*.json' | wc -l)   # find exits 0 with no match (ls would not)
  if [[ "$n" -ge 1 ]]; then
    rsync -a "$d" "$TMP/trc/$SET/$NEW_RUN/ccl/$(basename "$d")/"
    echo "[splice] trace folder: $(basename "$d") ($n kineto files)"
  fi
done
[[ -n "$(ls "$TMP/trc/$SET/$NEW_RUN/ccl")" ]] || { echo "no traced folders found in $NEW_DIR"; exit 1; }

# 3. analyze each (the trace-metrics step covers 2 folders, a few minutes)
python bench/analyze.py "$TMP/sum" > "$TMP/sum.log" 2>&1 || { tail -n 30 "$TMP/sum.log"; exit 1; }
python bench/analyze.py "$TMP/trc" --trace-metrics --metric-timeout 1800 > "$TMP/trc.log" 2>&1 \
  || { tail -n 30 "$TMP/trc.log"; exit 1; }

# 4. splice
export A TMP SET
python - <<'PY'
import os, sys
import pandas as pd
A, T, SET = os.environ["A"] + "/", os.environ["TMP"] + "/", os.environ["SET"]
s_cur = pd.read_csv(A + "summary.csv")
t_cur = pd.read_csv(A + "trace_metrics.csv")
s_old = pd.read_csv(T + "sum/analysis/summary.csv")
t_new = pd.read_csv(T + "trc/analysis/trace_metrics.csv")
s_old, t_new = s_old[s_old.setting == SET], t_new[t_new.setting == SET]
if s_old.empty or t_new.empty:
    sys.exit(f"no {SET} rows came out of the temporary analyses (summary {len(s_old)}, trace {len(t_new)})")
s = pd.concat([s_cur[s_cur.setting != SET], s_old]).sort_values(["setting", "concurrency"])
t = pd.concat([t_cur[t_cur.setting != SET], t_new]).sort_values(["setting", "concurrency"])
s.to_csv(A + "summary_final.csv", index=False)
t.to_csv(A + "trace_metrics_final.csv", index=False)
print("\n== summary_final.csv: run per setting, points")
print(s.groupby(["setting", "run"]).concurrency.apply(lambda x: sorted(x)).to_string())
print("\n== trace_metrics_final.csv: run per setting, points")
print(t.groupby(["setting", "run"]).concurrency.apply(lambda x: sorted(x)).to_string())
print("\nwrote", A + "summary_final.csv", "and", A + "trace_metrics_final.csv")
PY
