#!/usr/bin/env python3
"""
trace_diag.py - per-rank kernel diagnostics for PyTorch/Kineto traces.

Usage:
    python trace_diag.py <trace_dir | trace.json> [more paths ...] [--top N] [--csv out.csv]

A trace dir is searched for kineto_trace_*.json (falls back to *.json).

What it reports (per rank file, then across ranks):
  * kernel time split into MoE / comm / both / other, using the SAME regexes as
    CCL-Bench's moe_fraction and communication_fraction so numbers are comparable
  * "moe_ambiguous": MoE-matched kernels whose name only hit a generic token
    (topk, dispatch, combine, gate_) - these may be sampler kernels, not MoE
  * GPU busy time (union of kernel intervals) vs trace span -> utilization (util%)
  * act_util%: the same, but ignoring idle gaps longer than --gap-ms (default 20 ms), so
    time spent waiting for requests before/after the steps does not count as idleness
  * avg_us: average kernel duration (many tiny kernels + low act_util% = launch-bound)
  * ProfilerStep annotation count (0 means CCL-Bench falls back to whole-file)
  * per collective kernel: avg duration on each rank. The fastest rank's average
    approximates pure transfer time; excess on other ranks ~ waiting for peers
  * non-comm kernel time per rank (compute imbalance proxy)
  * top kernels in each bucket

Heuristics (wait estimate, imbalance) are diagnostics, not CCL-Bench definitions.
"""
import argparse
import collections
import csv
import glob
import json
import os
import re
import sys

MOE_RE = re.compile(
    r"moe|expert|routing|gating|gate_|topk|fused_expert|"
    r"expert_kernel|dispatchkernel|combinekernel|"
    r"grouped_gemm|dispatch|combine", re.I)
# tokens that are strong evidence of MoE; a match on only the others is ambiguous
MOE_STRONG_RE = re.compile(r"moe|expert|routing|gating|grouped_gemm", re.I)
COMM_RE = re.compile(
    r"nccl|allreduce|allgather|reducescatter|broadcast|"
    r"cross[_\-]?device|all_reduce|all_gather|reduce_scatter|"
    r"sendrecv|send|recv|p2p|communicate", re.I)
STEP_RE = re.compile(r"ProfilerStep#(\d+)$")


def load_events(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError):
        # truncated trace: try to salvage traceEvents
        try:
            txt = open(path, encoding="utf-8", errors="replace").read()
            i = txt.find('"traceEvents"')
            j = txt.find("[", i)
            for suffix in ("]}", "]}}}"):
                try:
                    return json.loads(txt[j:] + suffix)
                except json.JSONDecodeError:
                    pass
        except Exception:
            pass
        return []
    return data.get("traceEvents", []) if isinstance(data, dict) else data


def find_files(paths):
    out = []
    for p in paths:
        if os.path.isdir(p):
            f = sorted(glob.glob(os.path.join(p, "kineto_trace_*.json")))
            out += f or sorted(glob.glob(os.path.join(p, "*.json")))
        else:
            out.append(p)
    return out


def rank_of(path, idx):
    m = re.search(r"(\d+)(?=\.json$)", os.path.basename(path))
    return int(m.group(1)) if m else idx


def union_ms(intervals):
    """Total time (ms) covered by (start, end) intervals in microseconds."""
    if not intervals:
        return 0.0
    intervals.sort()
    total, cs, ce = 0.0, intervals[0][0], intervals[0][1]
    for s, e in intervals[1:]:
        if s > ce:
            total += ce - cs
            cs, ce = s, e
        else:
            ce = max(ce, e)
    total += ce - cs
    return total / 1e3


def merge_intervals(intervals):
    """Merge overlapping (start, end) intervals (microseconds)."""
    if not intervals:
        return []
    intervals = sorted(intervals)
    out = [list(intervals[0])]
    for st, en in intervals[1:]:
        if st > out[-1][1]:
            out.append([st, en])
        else:
            out[-1][1] = max(out[-1][1], en)
    return out


def active_span_ms(merged, gap_us):
    """Span of the trace excluding idle gaps longer than gap_us (e.g. waiting for requests)."""
    if not merged:
        return 0.0
    total, cs, ce = 0.0, merged[0][0], merged[0][1]
    for st, en in merged[1:]:
        if st - ce > gap_us:
            total += ce - cs
            cs = st
        ce = max(ce, en)
    total += ce - cs
    return total / 1e3


def analyze(path, idx, gap_us=20000.0):
    ev = load_events(path)
    n_steps = sum(1 for e in ev if isinstance(e, dict)
                  and e.get("cat") == "user_annotation"
                  and STEP_RE.match(e.get("name", "")))
    tot = collections.Counter()
    cnt = collections.Counter()
    intervals = []
    for e in ev:
        if (isinstance(e, dict) and e.get("ph") == "X" and e.get("cat") == "kernel"
                and e.get("dur") is not None and e.get("ts") is not None):
            d, ts = float(e["dur"]), float(e["ts"])
            name = e.get("name", "")
            tot[name] += d
            cnt[name] += 1
            intervals.append((ts, ts + d))
    total = sum(tot.values())
    buckets = collections.defaultdict(dict)
    for n, t in tot.items():
        m, c = bool(MOE_RE.search(n)), bool(COMM_RE.search(n))
        if m and c:
            key = "both"
        elif m:
            key = "moe" if MOE_STRONG_RE.search(n) else "moe_ambiguous"
        elif c:
            key = "comm"
        else:
            key = "other"
        buckets[key][n] = t
    bsum = {k: sum(v.values()) for k, v in buckets.items()}
    span = ((max(e for _, e in intervals) - min(s for s, _ in intervals)) / 1e3
            if intervals else 0.0)
    merged = merge_intervals(intervals)
    busy = sum(e - st for st, e in merged) / 1e3
    act_span = active_span_ms(merged, gap_us)
    comm_names = {n: (tot[n], cnt[n]) for n in tot if COMM_RE.search(n)}
    return dict(rank=rank_of(path, idx), path=path, n_steps=n_steps,
                n_kernels=sum(cnt.values()), total_ms=total / 1e3, span_ms=span,
                busy_ms=busy, act_span_ms=act_span, bsum=bsum, buckets=buckets, tot=tot, cnt=cnt,
                comm_names=comm_names)


def pct(x, tot):
    return 100.0 * x / tot if tot else 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--top", type=int, default=6, help="top kernels per bucket")
    ap.add_argument("--csv", help="write the per-rank table to this CSV")
    ap.add_argument("--gap-ms", type=float, default=20.0,
                    help="idle gaps longer than this are excluded from the 'active' span "
                         "(default 20 ms)")
    ap.add_argument("--rank", type=int, default=None,
                    help="rank to list top kernels for (default: lowest rank)")
    a = ap.parse_args()

    files = find_files(a.paths)
    if not files:
        sys.exit("no trace files found")
    res = [analyze(p, i, a.gap_ms * 1e3) for i, p in enumerate(files)]
    res.sort(key=lambda r: r["rank"])

    # ---- per-rank table
    hdr = ["rank", "steps", "kernels", "avg_us", "kern_ms", "busy_ms", "span_ms", "util%",
           "act_span_ms", "act_util%",
           "moe%", "moe_amb%", "comm%", "both%", "other%", "compute_ms"]
    rows = []
    for r in res:
        t = r["total_ms"] * 1e3
        b = r["bsum"]
        comm_us = b.get("comm", 0) + b.get("both", 0)
        rows.append([r["rank"], r["n_steps"], r["n_kernels"],
                     round(r["total_ms"] * 1e3 / max(r["n_kernels"], 1), 1),
                     round(r["total_ms"], 1), round(r["busy_ms"], 1),
                     round(r["span_ms"], 1), round(pct(r["busy_ms"], r["span_ms"]), 1),
                     round(r["act_span_ms"], 1),
                     round(pct(r["busy_ms"], r["act_span_ms"]), 1),
                     round(pct(b.get("moe", 0), t), 1),
                     round(pct(b.get("moe_ambiguous", 0), t), 1),
                     round(pct(b.get("comm", 0), t), 1),
                     round(pct(b.get("both", 0), t), 1),
                     round(pct(b.get("other", 0), t), 1),
                     round((t - comm_us) / 1e3, 1)])
    print("\n=== Per-rank kernel summary (ms; % of that rank's summed kernel time) ===")
    print("  ".join(f"{h:>10}" for h in hdr))
    for row in rows:
        print("  ".join(f"{v:>10}" for v in row))
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(hdr)
            w.writerows(rows)

    # ---- pooled numbers, comparable to CCL-Bench moe_fraction
    T = sum(r["total_ms"] for r in res) * 1e3
    pooled_moe = sum(r["bsum"].get(k, 0) for r in res
                     for k in ("moe", "moe_ambiguous", "both"))
    pooled_strict = sum(r["bsum"].get("moe", 0) for r in res)
    pooled_comm = sum(r["bsum"].get(k, 0) for r in res for k in ("comm", "both"))
    print("\n=== Pooled across ranks ===")
    print(f"moe_fraction as CCL-Bench computes it : {pct(pooled_moe, T):.1f}%")
    print(f"  strict MoE only (no topk/dispatch)  : {pct(pooled_strict, T):.1f}%")
    print(f"comm share of summed kernel time      : {pct(pooled_comm, T):.1f}%")
    if any(r["n_steps"] == 0 for r in res):
        print("NOTE: some ranks have no ProfilerStep annotations, so CCL-Bench's "
              "communication_fraction uses the whole-file fallback for them.")

    # ---- compute imbalance
    comp = [float(row[-1]) for row in rows]
    if len(comp) > 1 and min(comp) > 0:
        print(f"non-comm kernel time max/min across ranks: {max(comp)/min(comp):.2f}x "
              "(compute imbalance proxy; CCL-Bench's definition may differ)")

    # ---- per-collective duration across ranks (wait estimate)
    names = collections.Counter()
    for r in res:
        for n, (t, c) in r["comm_names"].items():
            names[n] += t
    if names and len(res) > 1:
        print("\n=== Collective kernels: avg duration (us) on each rank ===")
        print("Lowest-avg rank ~ pure transfer time; excess elsewhere ~ waiting.")
        est_wait = collections.Counter()
        for n, _ in names.most_common(a.top):
            avgs = {}
            for r in res:
                if n in r["comm_names"]:
                    t, c = r["comm_names"][n]
                    avgs[r["rank"]] = (t / c, c)
            if not avgs:
                continue
            base = min(v[0] for v in avgs.values())
            print(f"\n{n[:90]}")
            print("  " + "  ".join(f"r{k}:{v[0]:.0f}us(n={v[1]})" for k, v in avgs.items()))
        for n in names:
            avgs = {r["rank"]: (r["comm_names"][n][0] / r["comm_names"][n][1],
                                r["comm_names"][n][1])
                    for r in res if n in r["comm_names"]}
            base = min(v[0] for v in avgs.values())
            for k, (avg, c) in avgs.items():
                est_wait[k] += (avg - base) * c
        print("\nEstimated wait inside collectives per rank (ms) and share of its comm time:")
        for r in res:
            comm_us = r["bsum"].get("comm", 0) + r["bsum"].get("both", 0)
            w = est_wait.get(r["rank"], 0.0)
            print(f"  rank {r['rank']}: wait~{w/1e3:.1f} ms of {comm_us/1e3:.1f} ms comm "
                  f"({pct(w, comm_us):.0f}%)")
        print("(heuristic: assumes same-named collectives move the same data on each rank)")

    # ---- top kernels per bucket
    pick = [r for r in res if r["rank"] == a.rank] if a.rank is not None else []
    busiest = pick[0] if pick else res[0]
    print(f"\n=== Top kernels per bucket (rank {busiest['rank']}) ===")
    for key in ("moe", "moe_ambiguous", "comm", "both", "other"):
        items = sorted(busiest["buckets"].get(key, {}).items(), key=lambda x: -x[1])
        if not items:
            continue
        print(f"\n-- {key}: {pct(busiest['bsum'][key], busiest['total_ms']*1e3):.1f}%")
        for n, t in items[:a.top]:
            c = busiest["cnt"][n]
            print(f"  {t/1e3:9.2f} ms  n={c:6d}  avg={t/c:9.1f} us  {n[:80]}")


if __name__ == "__main__":
    main()