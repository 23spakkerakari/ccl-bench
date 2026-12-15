#!/usr/bin/env python3
"""Run analyze.py's CCL-Bench GPU metrics separately for each Kineto rank.

Usage:
    python bench/trace_diag.py <trace_dir | trace.json> [more paths ...]
        [--csv out.csv] [--ccl-bench-dir /path/to/ccl-bench]

Each rank trace is placed in a temporary directory with the original workload
YAML and passed to tools/main.py. This preserves the metric implementations
and their definitions while making rank-specific values visible. The one
cross-rank metric, load_imbalance_ratio, is computed once for the full trace
directory and repeated/labeled in the per-GPU rows. Top kernel names are also
printed per rank as a quick diagnostic.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path


GPU_TRACE_METRICS = [
    "avg_step_time", "communication_fraction", "moe_fraction", "total_communication_time",
    "total_kernel_time", "compute_comm_overlap", "load_imbalance_ratio", "dominant_kernel_concentration",
    "bandwidth_utilization_allgather_group_6", "bandwidth_utilization_alltoall_group_6",
    "collective_vol_total_gb", "ttft", "tpot",
]

METRIC_UNITS = {
    "avg_step_time": "seconds/step",
    "communication_fraction": "%",
    "moe_fraction": "%",
    "total_communication_time": "seconds",
    "total_kernel_time": "seconds",
    "compute_comm_overlap": "%",
    "load_imbalance_ratio": "ratio (trace-wide)",
    "dominant_kernel_concentration": "%",
    "bandwidth_utilization_allgather_group_6": "GB/s",
    "bandwidth_utilization_alltoall_group_6": "GB/s",
    "collective_vol_total_gb": "GB",
    "ttft": "seconds",
    "tpot": "seconds/token",
}

METRIC_MEANINGS = {
    "avg_step_time": "Mean profiled step/engine-iteration duration.",
    "communication_fraction": "Communication kernel time / total kernel time for this rank; % of kernel time spent communicating.",
    "moe_fraction": "MoE-matched kernel time / total kernel time for this rank; % of kernel time in expert/routing work.",
    "total_communication_time": "Communication kernel duration for this rank (per step when step annotations are available).",
    "total_kernel_time": "Sum of kernel durations on this rank; returned in seconds despite the tool's module text saying ms.",
    "compute_comm_overlap": "% of this rank's measured communication time that overlaps compute.",
    "load_imbalance_ratio": "Slowest / fastest rank active-kernel time; 1 is balanced. This is inherently trace-wide, not GPU-specific.",
    "dominant_kernel_concentration": "Most common kernel name's time / total kernel time for this rank.",
    "bandwidth_utilization_allgather_group_6": "Median effective AllGather bandwidth, not a peak-bandwidth percentage.",
    "bandwidth_utilization_alltoall_group_6": "Median effective AllToAll bandwidth, not a peak-bandwidth percentage.",
    "collective_vol_total_gb": "Collective bytes attributed to this rank, converted to decimal GB.",
    "ttft": "First profiled forward/engine-step duration for this rank.",
    "tpot": "Mean profiled decode-step duration per output token for this rank.",
}

RANK_RE = re.compile(r"(?:kineto_trace_(\d+)|rank(\d+)(?:_trace)?)(?=\.json$)")


def default_ccl_bench_dir() -> Path:
    configured = os.environ.get("EPB_CCL_BENCH_DIR")
    if configured:
        return Path(configured)
    repo_root = Path(__file__).resolve().parents[4]
    return repo_root if (repo_root / "tools" / "main.py").is_file() else Path("third_party/ccl-bench")


def trace_files(paths: list[Path]) -> list[Path]:
    found: list[Path] = []
    for path in paths:
        path = path.expanduser().resolve()
        if path.is_dir():
            hits = sorted(path.glob("kineto_trace_*.json"))
            if not hits:
                hits = sorted(path.glob("rank*_trace.json"))
            if not hits:
                hits = sorted(p for p in path.glob("*.json") if p.is_file())
            found.extend(hits)
        elif path.is_file():
            found.append(path)
        else:
            raise FileNotFoundError(path)
    # Preserve input order while avoiding accidental duplicate files.
    return list(dict.fromkeys(p.resolve() for p in found))


def rank_id(path: Path, fallback: int) -> int:
    match = RANK_RE.search(path.name)
    return int(next(group for group in match.groups() if group is not None)) if match else fallback


def load_events(path: Path) -> list[dict]:
    try:
        with path.open(encoding="utf-8", errors="replace") as handle:
            data = json.load(handle)
    except (json.JSONDecodeError, OSError):
        # Kineto traces can be truncated if collection ended abruptly; salvage
        # the traceEvents array when its closing wrapper is the only missing part.
        try:
            content = path.read_text(encoding="utf-8", errors="replace")
            start = content.find('"traceEvents"')
            bracket = content.find("[", start)
            if start < 0 or bracket < 0:
                return []
            for suffix in ("]}", "]}}}"):
                try:
                    data = json.loads(content[bracket:] + suffix)
                    break
                except json.JSONDecodeError:
                    data = None
            if data is None:
                return []
        except OSError:
            return []
    events = data.get("traceEvents", []) if isinstance(data, dict) else data
    return [event for event in events if isinstance(event, dict)] if isinstance(events, list) else []


def top_kernels(path: Path, count: int) -> list[tuple[str, float, int]]:
    totals: Counter[str] = Counter()
    calls: Counter[str] = Counter()
    for event in load_events(path):
        if event.get("ph") == "X" and event.get("cat") == "kernel" and event.get("dur") is not None:
            name = str(event.get("name", "unknown"))
            totals[name] += float(event["dur"])
            calls[name] += 1
    # Kineto durations are microseconds; display as milliseconds.
    return [(name, duration / 1e3, calls[name]) for name, duration in totals.most_common(count)]


def run_tool(main_py: Path, trace_dir: Path, metric: str, timeout_s: int) -> tuple[str, str | None]:
    try:
        result = subprocess.run(
            [sys.executable, str(main_py), "--trace", str(trace_dir), "--metric", metric],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return "ERR: timeout", "metric exceeded timeout"

    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    value = lines[-1] if result.returncode == 0 and lines else f"ERR: {result.stderr.strip()[-240:]}"
    return value, None if result.returncode == 0 else result.stderr.strip()[-240:]


def run_rank_metrics(
    path: Path, rank: int, yaml_files: list[Path], main_py: Path, timeout_s: int
) -> dict:
    row: dict[str, str | int] = {"gpu_rank": rank, "trace_file": str(path)}
    with tempfile.TemporaryDirectory(prefix=f"ccl_rank_{rank}_") as temp_name:
        temp_dir = Path(temp_name)
        # tools/* dispatch on workload YAML trace type and may need network/model
        # metadata, so expose the original card next to the isolated trace.
        for yaml_path in yaml_files:
            (temp_dir / yaml_path.name).symlink_to(yaml_path.resolve())
        (temp_dir / "kineto_trace_0.json").symlink_to(path.resolve())

        for metric in GPU_TRACE_METRICS:
            if metric == "load_imbalance_ratio":
                continue  # computed once on the complete multi-rank directory
            value, error = run_tool(main_py, temp_dir, metric, timeout_s)
            row[metric] = value
            if error:
                print(f"    {metric}: {error}", file=sys.stderr)
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+", type=Path, help="Kineto trace directories or JSON files")
    parser.add_argument("--top", type=int, default=6, help="Top kernel names to print per rank")
    parser.add_argument("--csv", type=Path, help="Write per-GPU metric values to this CSV")
    parser.add_argument(
        "--ccl-bench-dir",
        type=Path,
        default=default_ccl_bench_dir(),
        help="CCL-Bench checkout containing tools/main.py (default: EPB_CCL_BENCH_DIR, repository checkout, or third_party/ccl-bench)",
    )
    parser.add_argument("--metric-timeout", type=int, default=900, help="Timeout per metric, in seconds")
    args = parser.parse_args()

    files = trace_files(args.paths)
    if not files:
        parser.error("no Kineto JSON traces found")
    main_py = args.ccl_bench_dir.expanduser().resolve() / "tools" / "main.py"
    if not main_py.is_file():
        parser.error(f"CCL-Bench tools not found at {main_py}; set --ccl-bench-dir or EPB_CCL_BENCH_DIR")

    # Each trace directory may have a workload card required by metric dispatch.
    dirs = {path.parent for path in files}
    if len(dirs) != 1:
        parser.error("all rank traces must be in the same directory so one workload YAML applies")
    source_dir = next(iter(dirs))
    yaml_files = sorted(source_dir.glob("*.yaml"))
    if not yaml_files:
        parser.error(f"no workload YAML found beside the traces in {source_dir}")

    rows = []
    for index, path in enumerate(files):
        rank = rank_id(path, index)
        print(f"\n=== GPU rank {rank}: {path.name} ===")
        row = run_rank_metrics(path, rank, yaml_files, main_py, args.metric_timeout)
        rows.append(row)
        for metric in GPU_TRACE_METRICS:
            if metric == "load_imbalance_ratio":
                continue
            print(f"  {metric} [{METRIC_UNITS[metric]}] — {METRIC_MEANINGS[metric]} Value: {row.get(metric, 'n/a')}")
        print("  Top kernels [ms total, count]:")
        for name, duration_ms, calls in top_kernels(path, max(args.top, 0)):
            print(f"    {duration_ms:10.2f} ms  n={calls:7d}  {name}")

    global_value, global_error = run_tool(main_py, source_dir, "load_imbalance_ratio", args.metric_timeout)
    print(f"\n=== Trace-wide metric ===\n  load_imbalance_ratio [{METRIC_UNITS['load_imbalance_ratio']}] — {METRIC_MEANINGS['load_imbalance_ratio']} Value: {global_value}")
    if global_error:
        print(f"  Error: {global_error}", file=sys.stderr)
    for row in rows:
        row["load_imbalance_ratio"] = global_value

    if args.csv:
        output = args.csv.expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        fields = ["gpu_rank", "trace_file", *GPU_TRACE_METRICS]
        with output.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nWrote per-GPU metrics to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
