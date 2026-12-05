#!/usr/bin/env python3
"""CCL-Bench trace metrics for vLLM-TPU (JAX / XProf) traces, defined like the GPU tools.

The stock CCL-Bench TPU paths don't fit these traces:
  * step-based metrics (avg_step_time, ttft, tpot, compute_comm_overlap) look for a host event
    named exactly "$core.py:331 step" (a line number from another vLLM version) and otherwise
    divide the whole profile window by the iteration count;
  * communication_fraction / dominant_kernel_concentration sum every row of a TPU device
    process, but the XLA Modules, Steps, name-scope and XLA Ops rows nest, so device time is
    counted 2-3x;
  * moe_fraction, total_kernel_time and load_imbalance_ratio have no TPU path at all.

Here every op comes from the "XLA Ops" row of each /device:TPU:N process. Engine steps come
from the host's EngineCore.step events ("$core.py:<any line> step") when the trace has them,
otherwise from consecutive executions of the dominant XLA module (the model forward) on each
device. Async collectives are paired (-start with its -done) and count as communication for
their whole in-flight window, the analogue of an NCCL kernel running beside compute.

Communication done inside Pallas kernels (e.g. the fused EP kernel) is not visible as an XLA
collective and is counted as compute; moe_fraction does see those kernels.

    python bench/tpu_trace_metrics.py <results root> [--out trace_metrics.csv]
    python bench/tpu_trace_metrics.py <single trace dir | .trace.json>

Units match the GPU tools: seconds for times, percent for fractions, GB (1e9) for volume,
GB/s (median effective bandwidth) for the bandwidth_utilization_* metrics.
"""

from __future__ import annotations

import argparse
import csv
import bisect
import gzip
import json
import math
import re
import statistics
import sys
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path

METRICS = [
    "avg_step_time", "communication_fraction", "moe_fraction", "total_communication_time",
    "total_kernel_time", "compute_comm_overlap", "load_imbalance_ratio", "dominant_kernel_concentration",
    "bandwidth_utilization_allgather_group_6", "bandwidth_utilization_alltoall_group_6",
    "collective_vol_total_gb", "ttft", "tpot",
]

HOST_STEP_RE = re.compile(r"^\$core\.py:\d+ step$")          # EngineCore.step via the Python tracer
DEVICE_RE = re.compile(r"/device:TPU:(\d+)")
COLL_RE = re.compile(r"^(ragged-all-to-all|all-to-all|all-gather|all-reduce|reduce-scatter|"
                     r"collective-permute|collective-broadcast|send|recv)(?:-(start|done))?(?=$|\.)")
ASYNC_RE = re.compile(r"^async-(start|done)(?=$|\.)")
DONE_OPERAND_RE = re.compile(r"%([\w.\-]+-start(?:\.\d+)?)")
SHAPE_RE = re.compile(r"\b(pred|[a-z]+\d+[a-z0-9]*)\[([\d,]*)\]")
MOE_RE = re.compile(r"moe|expert|gmm|megablox|ragged.dot|fused_ep|router|routing|gating", re.IGNORECASE)
ALLTOALL_KINDS = ("all-to-all", "ragged-all-to-all")


@dataclass
class Op:
    name: str
    ts: float      # µs
    dur: float     # µs
    args: dict

    @property
    def end(self) -> float:
        return self.ts + self.dur


@dataclass
class Device:
    index: int
    ops: list[Op] = field(default_factory=list)        # "XLA Ops" row
    modules: list[Op] = field(default_factory=list)    # "XLA Modules" row
    scopes: list[Op] = field(default_factory=list)     # "Framework Name Scope" row


@dataclass
class Collective:
    kind: str      # all-gather, all-to-all, ...
    ts: float
    end: float
    op: Op         # the -start (or synchronous) op: carries shapes and replica groups
    is_async: bool


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------
def trace_files(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    files = set(path.glob("*.trace.json"))
    files.update(path.glob("*.trace.json.gz"))
    files.update(path.glob("xplane/*.trace.json"))
    files.update(path.glob("xplane/*.trace.json.gz"))
    return sorted(files)


def _load_events(path: Path) -> list:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", errors="replace") as f:
        data = json.load(f)
    return data.get("traceEvents", []) if isinstance(data, dict) else data


def load_trace(paths: list[Path]) -> tuple[list[Device], list[Op]]:
    devices: dict[tuple, Device] = {}
    host_steps: list[Op] = []
    for i, path in enumerate(paths):
        events = _load_events(path)
        procs, threads = {}, {}
        for e in events:
            if e.get("ph") == "M" and e.get("name") == "process_name":
                procs[e.get("pid")] = (e.get("args") or {}).get("name", "")
            elif e.get("ph") == "M" and e.get("name") == "thread_name":
                threads[(e.get("pid"), e.get("tid"))] = (e.get("args") or {}).get("name", "")
        dev_of = {}
        for pid, name in procs.items():
            m = DEVICE_RE.search(name)
            if m and "sparsecore" not in name.lower():
                dev_of[pid] = devices.setdefault((i, pid), Device(int(m.group(1))))
        for e in events:
            if e.get("ph") != "X" or e.get("ts") is None:
                continue
            op = Op(e.get("name", ""), float(e["ts"]), float(e.get("dur") or 0), e.get("args") or {})
            dev = dev_of.get(e.get("pid"))
            if dev is None:
                if HOST_STEP_RE.match(op.name):
                    host_steps.append(op)
                continue
            row = threads.get((e.get("pid"), e.get("tid")), "")
            if row.startswith("XLA Ops"):
                dev.ops.append(op)
            elif row.startswith("XLA Modules"):
                dev.modules.append(op)
            elif row.startswith("Framework Name Scope"):
                dev.scopes.append(op)
    for d in devices.values():
        for rows in (d.ops, d.modules, d.scopes):
            rows.sort(key=lambda o: o.ts)
    host_steps.sort(key=lambda o: o.ts)
    return sorted(devices.values(), key=lambda d: d.index), host_steps


# ----------------------------------------------------------------------------
# Intervals
# ----------------------------------------------------------------------------
def _merge(iv: list[tuple[float, float]]) -> list[tuple[float, float]]:
    out: list[list[float]] = []
    for s, e in sorted(iv):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(s, e) for s, e in out]


def _clip(iv, a: float, b: float) -> list[tuple[float, float]]:
    return [(max(s, a), min(e, b)) for s, e in iv if min(e, b) > max(s, a)]


def _length(iv) -> float:
    return sum(e - s for s, e in iv)


def _intersect_length(x: list, y: list) -> float:
    """Overlap of two merged, sorted interval lists."""
    i = j = 0
    total = 0.0
    while i < len(x) and j < len(y):
        total += max(0.0, min(x[i][1], y[j][1]) - max(x[i][0], y[j][0]))
        if x[i][1] < y[j][1]:
            i += 1
        else:
            j += 1
    return total


# ----------------------------------------------------------------------------
# Collectives
# ----------------------------------------------------------------------------
def _coll_kind(op: Op) -> tuple[str | None, str | None]:
    m = COLL_RE.match(op.name.lower())
    if m:
        return m.group(1), m.group(2)
    cm = COLL_RE.match(str(op.args.get("hlo_category", "")).lower())
    if cm:
        a = ASYNC_RE.match(op.name.lower())
        return cm.group(1), (a.group(1) if a else None)
    return None, None


def collectives(dev: Device) -> tuple[list[Collective], set[int]]:
    """Pair each async -done with its -start; returns the collectives and the ids of comm ops."""
    out, comm_ids = [], set()
    pending: dict[str, Op] = {}
    order: dict[str, deque] = defaultdict(deque)
    for op in dev.ops:
        kind, phase = _coll_kind(op)
        if kind is None:
            continue
        comm_ids.add(id(op))
        if phase == "start":
            pending[op.name] = op
            order[kind].append(op.name)
        elif phase == "done":
            m = DONE_OPERAND_RE.search(str(op.args.get("long_name", "")))
            key = m.group(1) if m and m.group(1) in pending else None
            if key is None:                      # fall back to the oldest open start of this kind
                q = order[kind]
                while q and q[0] not in pending:
                    q.popleft()
                key = q.popleft() if q else None
            start = pending.pop(key, None) if key else None
            out.append(Collective(kind, start.ts, op.end, start, True) if start
                       else Collective(kind, op.ts, op.end, op, False))
        else:
            out.append(Collective(kind, op.ts, op.end, op, False))
    for start in pending.values():
        out.append(Collective(_coll_kind(start)[0], start.ts, start.end, start, True))
    return out, comm_ids


def _group_size(op: Op, default: int) -> int:
    ln = str(op.args.get("long_name", ""))
    m = re.search(r"replica_groups=\[(\d+),(\d+)\]<=", ln)      # iota form: [groups,size]<=[n]
    if m:
        return int(m.group(2))
    m = re.search(r"replica_groups=\{\{([^}]*)\}", ln)
    if m:
        return len([x for x in m.group(1).split(",") if x.strip()])
    return default


def _shape_bytes(dtype: str, dims: str) -> float:
    bits = 8 if dtype == "pred" else int(re.search(r"\d+", dtype).group())
    return math.prod(int(d) for d in dims.split(",") if d) * bits / 8


def _input_bytes(c: Collective, n: int) -> float:
    """Per-device input message size, as the GPU tools use ("In msg nelems" x dtype)."""
    shapes = [_shape_bytes(d, s) for d, s in SHAPE_RE.findall(str(c.op.args.get("shape_with_layout", "")))]
    if c.is_async and len(shapes) >= 2:
        return shapes[0]                         # -start result is (operand, result, ...)
    if not shapes:
        try:
            ba = float(c.op.args.get("bytes_accessed") or 0)   # operand + result
        except (TypeError, ValueError):
            ba = 0.0
        if ba <= 0:
            return float("nan")
        return {"all-gather": ba / (1 + n), "reduce-scatter": ba * n / (n + 1)}.get(c.kind, ba / 2)
    out = shapes[0]
    return {"all-gather": out / n, "reduce-scatter": out * n}.get(c.kind, out)


# ----------------------------------------------------------------------------
# Steps
# ----------------------------------------------------------------------------
def _norm(name: str) -> str:
    return re.sub(r"(\(\d+\)|\.\d+)$", "", name).strip()


def step_starts(dev: Device) -> tuple[str | None, list[float]]:
    """Start times of the dominant XLA module (the model forward): one per engine step."""
    total: dict[str, float] = defaultdict(float)
    for m in dev.modules:
        total[_norm(m.name)] += m.dur
    if not total:
        return None, []
    main = max(total, key=total.get)
    return main, [m.ts for m in dev.modules if _norm(m.name) == main]


def _inner(xs: list) -> list:
    """Drop the first and last step (warmup / cut-off), like the GPU tools."""
    return xs[1:-1] if len(xs) > 2 else xs


def _decode(xs: list) -> list:
    return xs[1:-1] if len(xs) > 2 else xs[1:]


def _mean_or(vals: list, default: float = -1.0) -> float:
    return float(statistics.mean(vals)) if vals else default


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------
def tpu_metrics(trace: str | Path) -> tuple[dict, dict]:
    """Returns ({metric: value}, diagnostics) for a TPU trace directory or .trace.json file."""
    paths = trace_files(Path(trace))
    if not paths:
        raise FileNotFoundError(f"no *.trace.json under {trace}")
    devices, host_steps = load_trace(paths)
    devices = [d for d in devices if d.ops]
    if not devices:
        raise ValueError(f"no 'XLA Ops' rows on any /device:TPU:N process in {[p.name for p in paths]}")

    step_seqs, fracs, comm_per_step, overlaps, busy = [], [], [], [], []
    moe_us = op_us = 0.0
    by_cat: Counter = Counter()
    bw: dict[str, list[float]] = defaultdict(list)
    vol_bytes = 0.0
    diag = {"trace_files": [p.name for p in paths], "devices": len(devices), "modules": {},
            "steps_per_device": [], "collectives_dev0": {}, "moe_ops_dev0": Counter()}

    for k, d in enumerate(devices):
        colls, comm_ids = collectives(d)
        comp = [o for o in d.ops if id(o) not in comm_ids]
        comm_raw = [(c.ts, c.end) for c in colls]
        comp_raw = [(o.ts, o.end) for o in comp]
        comm_iv, comp_iv = _merge(comm_raw), _merge(comp_raw)
        busy.append(_length(_merge([(o.ts, o.end) for o in d.ops])))

        module, starts = step_starts(d)
        diag["modules"][module] = diag["modules"].get(module, 0) + 1
        diag["steps_per_device"].append(len(starts))
        durs = [b - a for a, b in zip(starts, starts[1:])]
        if durs:
            step_seqs.append(durs)
        wins = (_inner(list(zip(starts, starts[1:]))) if len(starts) > 1
                else [(d.ops[0].ts, max(o.end for o in d.ops))])

        # communication_fraction: per step, comm time / (comm + compute) summed like GPU kernels
        step_fracs = []
        for a, b in wins:
            cm, cp = _length(_clip(comm_raw, a, b)), _length(_clip(comp_raw, a, b))
            if cm + cp > 0:
                step_fracs.append(100.0 * cm / (cm + cp))
        if step_fracs:
            fracs.append(statistics.mean(step_fracs))

        lo, hi = wins[0][0], wins[-1][1]
        comm_in = _clip(comm_iv, lo, hi)
        comm_per_step.append(_length(comm_in) / len(wins) / 1e6)
        if _length(comm_in) > 0:
            overlaps.append(100.0 * _intersect_length(comm_in, _clip(comp_iv, lo, hi)) / _length(comm_in))

        # moe_fraction: op text / framework op, or the op sits inside an MoE name scope
        moe_scopes = _merge([(s.ts, s.end) for s in d.scopes if MOE_RE.search(s.name)])
        scope_starts = [s for s, _ in moe_scopes]
        for o in d.ops:
            op_us += o.dur
            by_cat[str(o.args.get("hlo_category") or _norm(o.name))] += o.dur
            text = " ".join([o.name] + [str(o.args.get(key, "")) for key in ("tf_op", "source")])
            mid = o.ts + o.dur / 2
            j = bisect.bisect_right(scope_starts, mid) - 1
            if MOE_RE.search(text) or (j >= 0 and moe_scopes[j][1] >= mid):
                moe_us += o.dur
                if k == 0:
                    diag["moe_ops_dev0"][_norm(o.name)] += 1

        for c in colls:
            n = _group_size(c.op, len(devices))
            nbytes = _input_bytes(c, n)
            if k == 0:
                diag["collectives_dev0"][c.kind] = diag["collectives_dev0"].get(c.kind, 0) + 1
                if not math.isnan(nbytes):
                    vol_bytes += nbytes
            dur_s = (c.end - c.ts) / 1e6
            if n > 1 and dur_s > 0 and nbytes > 0:
                bw[c.kind].append(nbytes / 2**30 * (n - 1) / n / dur_s)

    if len(host_steps) >= 2:
        step_seqs = [[h.dur for h in host_steps]]
        diag["step_source"] = f"host '{host_steps[0].name}' events ({len(host_steps)})"
    else:
        diag["step_source"] = "device: executions of dominant XLA module"
    diag["moe_ops_dev0"] = dict(diag["moe_ops_dev0"].most_common(10))
    diag["top_categories"] = {c: round(100 * t / op_us, 1) for c, t in by_cat.most_common(6)} if op_us else {}

    def median_bw(kinds) -> float:
        vals = [v for kd in kinds for v in bw.get(kd, [])]
        return float(statistics.median(vals)) if vals else float("nan")

    metrics = {
        "avg_step_time": _mean_or([statistics.mean(_inner(s)) / 1e6 for s in step_seqs]),
        "communication_fraction": _mean_or(fracs),
        "moe_fraction": 100.0 * moe_us / op_us if op_us else -1.0,
        "total_communication_time": _mean_or(comm_per_step),
        "total_kernel_time": op_us / 1e6,
        "compute_comm_overlap": _mean_or(overlaps),
        "load_imbalance_ratio": max(busy) / min(busy) if len(busy) > 1 and min(busy) > 0 else -1.0,
        "dominant_kernel_concentration": 100.0 * max(by_cat.values()) / op_us if op_us else -1.0,
        "bandwidth_utilization_allgather_group_6": median_bw(("all-gather",)),
        "bandwidth_utilization_alltoall_group_6": median_bw(ALLTOALL_KINDS),
        "collective_vol_total_gb": vol_bytes / 1e9,
        "ttft": _mean_or([s[0] / 1e6 for s in step_seqs]),
        "tpot": _mean_or([statistics.mean(_decode(s)) / 1e6 for s in step_seqs if _decode(s)]),
    }
    return metrics, diag


def discover_trace_dirs(root: Path) -> list[Path]:
    """Find every directory containing TPU trace files, including nested xplane/ layouts.

    Files directly inside a directory and files inside its xplane/ child are treated as
    one trace, matching the layout produced by CCL-Bench.
    """
    if root.is_file():
        return [root]
    if not root.is_dir():
        raise FileNotFoundError(f"trace root does not exist: {root}")

    dirs: set[Path] = set()
    for pattern in ("*.trace.json", "*.trace.json.gz"):
        for path in root.rglob(pattern):
            parent = path.parent.parent if path.parent.name == "xplane" else path.parent
            dirs.add(parent)
    return sorted(dirs)


def _trace_row(trace: Path, root: Path) -> dict:
    """Analyze one trace and return a flat CSV-ready row."""
    if root.is_file():
        rel = Path(root.name)
        trace_label = str(root)
        parent_parts = []
    else:
        rel = trace.relative_to(root)
        trace_label = str(rel)
        parent_parts = list(rel.parts[:-1])

    row = {
        "trace": trace_label,
        "setting": parent_parts[0] if len(parent_parts) >= 2 else "",
        "run": parent_parts[1] if len(parent_parts) >= 2 else (parent_parts[0] if parent_parts else ""),
        "trace_dir": trace.name if trace.is_dir() else trace.name,
        "concurrency": None,
    }
    m = re.search(r"-c(\d+)-", trace.name)
    if m:
        row["concurrency"] = int(m.group(1))

    try:
        metrics, diag = tpu_metrics(trace)
        row.update(metrics)
        row["tpu_step_source"] = diag.get("step_source", "")
        row["devices"] = diag.get("devices")
        row["trace_files"] = ";".join(diag.get("trace_files", []))
        row["steps_per_device"] = ";".join(map(str, diag.get("steps_per_device", [])))
        row["collectives_dev0"] = json.dumps(diag.get("collectives_dev0", {}), sort_keys=True)
        row["top_categories"] = json.dumps(diag.get("top_categories", {}), sort_keys=True)
        row["error"] = ""
    except Exception as exc:  # keep processing the remaining traces
        row.update({metric: f"ERR: {exc}" for metric in METRICS})
        row.update({"tpu_step_source": "", "devices": None, "trace_files": "",
                    "steps_per_device": "", "collectives_dev0": "", "top_categories": "",
                    "error": str(exc)})
    return row


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trace_root", nargs="?", default=".",
                    help="root directory to scan recursively, or one .trace.json[.gz] file")
    ap.add_argument("--filename", "--out", dest="filename", default="trace_metrics.csv",
                    help="output CSV path (default: trace_metrics.csv)")
    ap.add_argument("--json", action="store_true", help="also print all rows as JSON")
    args = ap.parse_args()

    root = Path(args.trace_root).expanduser().resolve()
    traces = discover_trace_dirs(root)
    if not traces:
        print(f"No *.trace.json or *.trace.json.gz files found under {root}", file=sys.stderr)
        return 1

    rows = []
    for i, trace in enumerate(traces, 1):
        label = str(trace if root.is_file() else trace.relative_to(root))
        print(f"[{i}/{len(traces)}] Analyzing {label}...", flush=True)
        row = _trace_row(trace, root)
        rows.append(row)
        if row.get("error"):
            print(f"  ERROR: {row['error']}", flush=True)
        else:
            print(f"  devices={row.get('devices')} step_source={row.get('tpu_step_source')}", flush=True)

    # Stable columns: identifiers/diagnostics first, then the same metric order for every row.
    metadata = ["trace", "setting", "run", "trace_dir", "concurrency"]
    diagnostics = ["devices", "trace_files", "tpu_step_source", "steps_per_device",
                   "collectives_dev0", "top_categories", "error"]
    fields = metadata + METRICS + diagnostics
    out = Path(args.filename).expanduser()
    if not out.is_absolute():
        out = Path.cwd() / out
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nWrote {len(rows)} trace rows to {out}")
    if args.json:
        print(json.dumps(rows, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
