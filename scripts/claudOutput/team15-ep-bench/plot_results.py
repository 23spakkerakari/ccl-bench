#!/usr/bi#!/usr/bin/env python3
"""
plot_results.py - poster-ready figures from summary.csv and trace_metrics.csv.
 
Usage:
    python plot_results.py --summary summary.csv --trace trace_metrics.csv --out figs
    python plot_results.py --summary summary.csv --formats png,pdf --baseline gpu-ep4-allgather
 
Figures written to --out:
    1_pareto.(png|pdf)            user TPS vs system TPS (hero figure)
    2_throughput.(png|pdf)        system TPS and per-chip TPS vs concurrency
    3_latency.(png|pdf)           TPOT, TTFT, ITL (p50 solid, p99 dotted) + ITL p99/p50 ratio
    3a-3d: tpot/ttft p50 and p99 single-panel figures (use --log-y for log axis)
    4_kernel_breakdown.(png|pdf)  comm / MoE / remainder share of kernel time
    4b_kernel_breakdown_<setting> single-panel version (--breakdown-setting)
    4c_kernel_breakdown_at_<c...> one bar per setting at fixed concurrencies (--breakdown-at)
    5_load_imbalance.(png|pdf)    load_imbalance_ratio vs concurrency
    diag_trace_vs_bench.(png|pdf) trace step time vs benchmark TPOT (sanity check)
    comparison.csv                ratios of every setting vs the baseline
 
If a setting has several runs in the CSVs, only the latest run (by run id) is
plotted unless --all-runs is given.
 
Notes on the trace metrics (see the CCL-Bench scripts): communication_fraction
counts NCCL kernel time, including time spent waiting for peers inside NCCL
kernels; the trace covers only a few engine steps. Metrics that are all 0 or NaN
(bandwidth, collective volume, compute/comm overlap) are not plotted.
"""
import argparse
import os
import sys
 
import numpy as np
import pandas as pd
import matplotlib
 
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
 
PALETTE = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728",
           "#9467bd", "#8c564b", "#e377c2", "#7f7f7f"]
MARKERS = {"gpu": "o", "tpu": "s"}
LINESTYLES = {"allgather": "-", "alltoall": "--"}
C_COMM, C_MOE, C_OTHER = "#d62728", "#1f77b4", "#c7c7c7"
 
plt.rcParams.update({
    "font.size": 14, "axes.titlesize": 16, "axes.labelsize": 14,
    "legend.fontsize": 12, "xtick.labelsize": 12, "ytick.labelsize": 12,
    "axes.grid": True, "grid.alpha": 0.3,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 100, "savefig.bbox": "tight",
})
 
plain = FuncFormatter(lambda v, _: f"{v:g}")
 
 
# ----------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------
def latest_run(df, all_runs):
    if all_runs or "run" not in df.columns:
        return df
    keep = df.groupby("setting")["run"].transform("max")
    return df[df["run"] == keep]
 
 
def load(args):
    s = pd.read_csv(args.summary)
    s = latest_run(s, args.all_runs).sort_values(["setting", "concurrency"])
    t = None
    if args.trace and not os.path.exists(args.trace):
        print(f"WARNING: trace file not found: {args.trace} - skipping the kernel "
              "breakdown, load imbalance and trace-vs-bench figures", file=sys.stderr)
    if args.trace and os.path.exists(args.trace):
        t = pd.read_csv(args.trace)
        t = latest_run(t, args.all_runs).sort_values(["setting", "concurrency"])
        # trace dirs come from a run; warn if it differs from the summary's run
        for st in s["setting"].unique():
            rs = set(s.loc[s.setting == st, "run"])
            rt = set(t.loc[t.setting == st, "run"])
            if rt and rs and rs != rt:
                print(f"WARNING: {st}: summary run {rs} != trace run {rt}",
                      file=sys.stderr)
    return s, t
 
 
# Fixed colors so a setting looks the same in every figure, whatever else is plotted.
FIXED_COLORS = {
    ("gpu", 4, "allgather"): "#1f77b4",   # blue
    ("gpu", 8, "allgather"): "#ff7f0e",   # orange
    ("gpu", 4, "alltoall"): "#2ca02c",    # green
    ("gpu", 8, "alltoall"): "#d62728",    # red
    ("tpu", 4, "allgather"): "#9467bd",
    ("tpu", 8, "allgather"): "#8c564b",
    ("tpu", 4, "alltoall"): "#e377c2",
    ("tpu", 8, "alltoall"): "#7f7f7f",
}
 
 
def setting_info(s):
    """Return {setting: dict(label, color, marker, ls)} in a stable order."""
    info = {}
    rows = s.drop_duplicates("setting").sort_values(["platform", "chips", "ep_impl"])
    for i, (_, r) in enumerate(rows.iterrows()):
        key = (r["platform"], int(r["chips"]), r["ep_impl"])
        info[r["setting"]] = dict(
            platform=r["platform"],
            chips=int(r["chips"]),
            ep=r["ep_impl"],
            label=f"{r['platform'].upper()} · {int(r['chips'])} chips · {r['ep_impl']}",
            color=FIXED_COLORS.get(key, PALETTE[i % len(PALETTE)]),
            marker=MARKERS.get(r["platform"], "o"),
            ls=LINESTYLES.get(r["ep_impl"], "-"),
        )
    return info
 
 
def concurrency_axis(ax, values):
    ax.set_xscale("log", base=2)
    ax.set_xticks(sorted(set(values)))
    ax.xaxis.set_major_formatter(plain)
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xlabel("Concurrency (closed-loop clients)")
 
 
def add_legend(fig, ax, n, multi=False, loc="best"):
    """Legend inside the axes for few settings; outside/below for many."""
    if n <= 4:
        ax.legend(loc=loc)
        if multi:
            fig.tight_layout()
    elif multi:
        h, l = ax.get_legend_handles_labels()
        fig.tight_layout(rect=(0, 0.12, 1, 1))
        fig.legend(h, l, loc="lower center", ncol=4, frameon=False)
    else:
        ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
 
 
def save(fig, out, name, formats):
    for fmt in formats:
        path = os.path.join(out, f"{name}.{fmt}")
        fig.savefig(path, dpi=200)
    plt.close(fig)
    print("wrote", os.path.join(out, name + "." + "|".join(formats)))
 
 
# ----------------------------------------------------------------------------
# figures
# ----------------------------------------------------------------------------
def fig_pareto(s, info, out, formats):
    fig, ax = plt.subplots(figsize=(8, 6))
    annotate = {1, 4, 16, 64, 256}
    for k, (st, g) in enumerate(s.groupby("setting")):
        i = info[st]
        ax.plot(g.system_tps, g.user_tps, marker=i["marker"], ls=i["ls"],
                color=i["color"], lw=2.5, ms=8, label=i["label"])
        dy = 6 if k % 2 == 0 else -16     # alternate so nearby curves don't collide
        for _, r in g.iterrows():
            if int(r.concurrency) in annotate:
                ax.annotate(f"c{int(r.concurrency)}", (r.system_tps, r.user_tps),
                            textcoords="offset points", xytext=(6, dy),
                            fontsize=11, color=i["color"])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.xaxis.set_major_formatter(plain)
    ax.yaxis.set_major_formatter(plain)
    ax.set_xlabel("System throughput (output tokens/s, all users)")
    ax.set_ylabel("Per-user speed (tokens/s = 1000 / median TPOT)")
    ax.set_title("Latency vs throughput trade-off (up and right is better)")
    add_legend(fig, ax, len(info), False, "lower left")
    save(fig, out, "1_pareto", formats)
 
 
def fig_throughput(s, info, out, formats):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    for st, g in s.groupby("setting"):
        i = info[st]
        for ax, col in zip(axes, ["system_tps", "system_tps_per_chip"]):
            ax.plot(g.concurrency, g[col], marker=i["marker"], ls=i["ls"],
                    color=i["color"], lw=2.5, ms=8, label=i["label"])
    axes[0].set_ylabel("System output tokens/s")
    axes[0].set_title("Total throughput")
    axes[1].set_ylabel("Output tokens/s per chip")
    axes[1].set_title("Per-chip throughput")
    for ax in axes:
        concurrency_axis(ax, s.concurrency)
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(plain)
    add_legend(fig, axes[0], len(info), True)
    save(fig, out, "2_throughput", formats)
 
 
def fig_latency(s, info, out, formats):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    ax_tpot, ax_ttft, ax_itl, ax_ratio = axes.flat
    for st, g in s.groupby("setting"):
        i = info[st]
        kw = dict(color=i["color"], marker=i["marker"], ms=7, lw=2.5)
        kw99 = {**kw, "lw": 2}
        for ax, p50, p99 in [(ax_tpot, "median_tpot_ms", "p99_tpot_ms"),
                             (ax_ttft, "median_ttft_ms", "p99_ttft_ms"),
                             (ax_itl, "median_itl_ms", "p99_itl_ms")]:
            ax.plot(g.concurrency, g[p50], ls="-", label=i["label"], **kw)
            ax.plot(g.concurrency, g[p99], ls=":", alpha=0.8, **kw99)
        ax_ratio.plot(g.concurrency, g.p99_itl_ms / g.median_itl_ms,
                      ls=i["ls"], label=i["label"], **kw)
    ax_tpot.set_title("Time per output token (solid p50, dotted p99)")
    ax_ttft.set_title("Time to first token (solid p50, dotted p99)")
    ax_itl.set_title("Inter-token latency (solid p50, dotted p99)")
    ax_ratio.set_title("Inter-token latency tail (p99 / p50)")
    for ax in (ax_tpot, ax_ttft, ax_itl):
        ax.set_ylabel("ms")
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(plain)
    ax_ratio.set_ylabel("ratio")
    ax_ratio.axhline(1, color="k", lw=1, alpha=0.4)
    for ax in axes.flat:
        concurrency_axis(ax, s.concurrency)
    add_legend(fig, ax_tpot, len(info), True)
    save(fig, out, "3_latency", formats)
 
 
def fig_single_latency(s, info, out, formats, col, title, name, log_y=False):
    """One poster-sized panel for a single latency column (e.g. median_tpot_ms)."""
    fig, ax = plt.subplots(figsize=(8, 6))
    for st, g in s.groupby("setting"):
        i = info[st]
        ax.plot(g.concurrency, g[col], marker=i["marker"], ls=i["ls"],
                color=i["color"], lw=3, ms=9, label=i["label"])
        last = g.sort_values("concurrency").iloc[-1]
        ax.annotate(f"{last[col]:.0f} ms", (last.concurrency, last[col]),
                    textcoords="offset points", xytext=(-8, 10), ha="right",
                    fontsize=12, color=i["color"])
    concurrency_axis(ax, s.concurrency)
    ax.set_ylabel("ms")
    ax.set_title(title)
    if log_y:
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(plain)
    else:
        ax.set_ylim(bottom=0)
    add_legend(fig, ax, len(info), False, "upper left")
    save(fig, out, name, formats)
 
 
def fig_breakdown(t, info, out, formats, only=None, name="4_kernel_breakdown"):
    settings = [k for k in info if k in set(t.setting) and (only is None or k == only)]
    if not settings:
        print(f"no trace rows for {only}", file=sys.stderr)
        return
    n = len(settings)
    plats = {info[st]["platform"] for st in settings}
    comm_label = {"gpu": "Communication (NCCL, incl. waiting)",
                  "tpu": "Communication (XLA collectives)"}.get(
                      next(iter(plats)) if len(plats) == 1 else "", "Communication (collectives)")
    dev = {"gpu": "GPU", "tpu": "TPU"}.get(next(iter(plats)) if len(plats) == 1 else "", "device")
    # one row up to 3 panels; 2 columns beyond that
    ncols = n if n <= 3 else 2
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.5 * ncols + (1.5 if n == 1 else 0),
                                                    4.8 * nrows + 1.4),
                             squeeze=False)
    for ax in axes.flat[n:]:
        ax.axis("off")
    for ax, st in zip(axes.flat, settings):
        g = t[t.setting == st].sort_values("concurrency")
        comm = np.nan_to_num(g.communication_fraction.values.astype(float))
        moe_raw = g.moe_fraction.values.astype(float)
        if np.isnan(moe_raw).any():
            print(f"WARNING: {st}: moe_fraction missing (NaN) for some points; "
                  "drawn as 0, so the remainder bar overstates 'other'", file=sys.stderr)
        moe = np.nan_to_num(moe_raw)
        other = np.clip(100 - comm - moe, 0, None)
        x = np.arange(len(g))
        ax.bar(x, comm, color=C_COMM, label=comm_label)
        ax.bar(x, moe, bottom=comm, color=C_MOE, label="MoE kernels")
        ax.bar(x, other, bottom=comm + moe, color=C_OTHER, label="Remainder (approx.)")
        ax.set_xticks(x)
        ax.set_xticklabels([f"c{int(c)}" for c in g.concurrency])
        ax.set_ylim(0, 100)
        ax.set_title(info[st]["label"])
        ax.set_ylabel(f"% of {dev} kernel time")
        ax.grid(axis="x", visible=False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.suptitle("Where the kernel time goes (profiled window of a few engine steps)",
                 fontsize=16)
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    save(fig, out, name, formats)
 
 
def fig_breakdown_at(t, info, out, formats, concs):
    """Kernel breakdown at fixed concurrencies: one bar per setting, one panel per concurrency."""
    settings = [k for k in info if k in set(t.setting)]
    if not settings:
        return
    plats = {info[st]["platform"] for st in settings}
    comm_label = {"gpu": "Communication (NCCL, incl. waiting)",
                  "tpu": "Communication (XLA collectives)"}.get(
                      next(iter(plats)) if len(plats) == 1 else "", "Communication (collectives)")
    dev = {"gpu": "GPU", "tpu": "TPU"}.get(next(iter(plats)) if len(plats) == 1 else "", "device")
    fig, axes = plt.subplots(1, len(concs), figsize=(max(5.0, 1.5 * len(settings) + 2) * len(concs), 5.6),
                             squeeze=False, sharey=True)
    for ax, c in zip(axes.flat, concs):
        k = 0
        names = []
        for st in settings:
            g = t[(t.setting == st) & (t.concurrency == c)]
            if g.empty:
                continue
            r = g.iloc[0]
            comm = float(np.nan_to_num(float(r.communication_fraction)))
            moe = float(np.nan_to_num(float(r.moe_fraction)))
            other = max(100 - comm - moe, 0)
            ax.bar(k, comm, color=C_COMM, label=comm_label)
            ax.bar(k, moe, bottom=comm, color=C_MOE, label="MoE kernels")
            ax.bar(k, other, bottom=comm + moe, color=C_OTHER, label="Remainder (approx.)")
            i = info[st]
            pre = f"{i['platform'].upper()} " if len(plats) > 1 else ""
            names.append(f"{pre}{i['chips']} chips\n{i['ep']}")
            k += 1
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, fontsize=11)
        ax.set_ylim(0, 100)
        ax.set_title(f"Concurrency {c}" if names else f"Concurrency {c}: no traces")
        ax.set_ylabel(f"% of {dev} kernel time")
        ax.grid(axis="x", visible=False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    uniq = dict(zip(labels, handles))
    fig.suptitle("Where the kernel time goes, by setting (profiled window of a few engine steps)",
                 fontsize=16)
    fig.legend(list(uniq.values()), list(uniq.keys()), loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    save(fig, out, "4c_kernel_breakdown_at_" + "_".join(str(c) for c in concs), formats)
 
 
def fig_imbalance(t, info, out, formats):
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for st, g in t.groupby("setting"):
        i = info[st]
        ax.plot(g.concurrency, g.load_imbalance_ratio, marker=i["marker"], ls=i["ls"],
                color=i["color"], lw=2.5, ms=8, label=i["label"])
    ax.axhline(1, color="k", lw=1, alpha=0.4)
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(plain)
    ax.set_ylabel("load_imbalance_ratio (1 = balanced)")
    ax.set_title("Cross-rank load imbalance (idle ranks at low concurrency)")
    concurrency_axis(ax, t.concurrency)
    add_legend(fig, ax, len(info), False)
    save(fig, out, "5_load_imbalance", formats)
 
 
def fig_diag(s, t, info, out, formats):
    m = t.merge(s[["setting", "run", "concurrency", "median_tpot_ms"]],
                on=["setting", "run", "concurrency"])
    if m.empty:
        return
    fig, ax = plt.subplots(figsize=(7, 6))
    for st, g in m.groupby("setting"):
        i = info[st]
        ax.scatter(g.median_tpot_ms, g.avg_step_time * 1e3, color=i["color"],
                   marker=i["marker"], s=70, label=i["label"])
        for _, r in g.iterrows():
            ax.annotate(f"c{int(r.concurrency)}", (r.median_tpot_ms, r.avg_step_time * 1e3),
                        textcoords="offset points", xytext=(5, 4), fontsize=9,
                        color=i["color"])
    lo = min(m.median_tpot_ms.min(), (m.avg_step_time * 1e3).min()) * 0.7
    hi = max(m.median_tpot_ms.max(), (m.avg_step_time * 1e3).max()) * 1.3
    ax.plot([lo, hi], [lo, hi], "k--", lw=1, alpha=0.5, label="y = x")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.xaxis.set_major_formatter(plain)
    ax.yaxis.set_major_formatter(plain)
    ax.set_xlabel("Benchmark median TPOT (ms)")
    ax.set_ylabel("Trace avg_step_time (ms)")
    ax.set_title("Sanity check: trace step time vs benchmark TPOT")
    ax.legend()
    save(fig, out, "diag_trace_vs_bench", formats)
 
 
# ----------------------------------------------------------------------------
# comparison table
# ----------------------------------------------------------------------------
def comparison(s, baseline, out):
    if not baseline or baseline not in set(s.setting):
        baseline = sorted(s.setting.unique())[0]
    cols = ["system_tps", "system_tps_per_chip", "median_tpot_ms",
            "median_ttft_ms", "p99_ttft_ms"]
    base = s[s.setting == baseline].set_index("concurrency")[cols]
    rows = []
    for st, g in s.groupby("setting"):
        if st == baseline:
            continue
        g = g.set_index("concurrency")[cols]
        ratio = (g / base).add_suffix(f"_vs_{baseline}")
        ratio.insert(0, "setting", st)
        rows.append(ratio.reset_index())
    if not rows:
        return
    df = pd.concat(rows)
    path = os.path.join(out, "comparison.csv")
    df.to_csv(path, index=False)
    print(f"\nRatios vs baseline {baseline} (wrote {path}):")
    print(df.round(2).to_string(index=False))
 
 
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--summary", default="summary.csv")
    ap.add_argument("--trace", default="trace_metrics.csv")
    ap.add_argument("--out", default="figs")
    ap.add_argument("--formats", default="png,pdf")
    ap.add_argument("--platform", choices=["gpu", "tpu", "all"], default="all",
                    help="plot only this platform (default: all settings in the CSV)")
    ap.add_argument("--baseline", default=None,
                    help="setting the comparison ratios are relative to "
                         "(default: first setting alphabetically, e.g. gpu-ep4-allgather)")
    ap.add_argument("--breakdown-setting", default=None,
                    help="also write a single-panel kernel breakdown for this setting, "
                         "e.g. gpu-ep4-allgather")
    ap.add_argument("--log-y", action="store_true",
                    help="log y-axis for the single TPOT/TTFT figures (default linear)")
    ap.add_argument("--breakdown-at", type=int, nargs="+", default=None, metavar="C",
                    help="also write a kernel breakdown with one bar per setting at these "
                         "concurrencies, e.g. --breakdown-at 16 64")
    ap.add_argument("--all-runs", action="store_true",
                    help="plot every run instead of only the latest per setting")
    a = ap.parse_args()
 
    os.makedirs(a.out, exist_ok=True)
    formats = [f.strip() for f in a.formats.split(",") if f.strip()]
    s, t = load(a)
    if a.platform != "all":
        s = s[s["platform"] == a.platform]
        if s.empty:
            sys.exit(f"no rows with platform == {a.platform} in {a.summary}")
        if t is not None:
            t = t[t["setting"].isin(set(s["setting"]))]
    info = setting_info(s)
    if t is not None and t.empty:
        print("WARNING: the trace file has no rows for the plotted settings - skipping "
              "trace figures. Settings in summary: "
              f"{sorted(s.setting.unique())}", file=sys.stderr)
 
    fig_pareto(s, info, a.out, formats)
    fig_throughput(s, info, a.out, formats)
    fig_latency(s, info, a.out, formats)
    fig_single_latency(s, info, a.out, formats, "median_tpot_ms",
                       "Median time per output token (TPOT p50)", "3a_tpot_p50", a.log_y)
    fig_single_latency(s, info, a.out, formats, "median_ttft_ms",
                       "Median time to first token (TTFT p50)", "3b_ttft_p50", a.log_y)
    fig_single_latency(s, info, a.out, formats, "p99_tpot_ms",
                       "99th-percentile time per output token (TPOT p99)", "3c_tpot_p99", a.log_y)
    fig_single_latency(s, info, a.out, formats, "p99_ttft_ms",
                       "99th-percentile time to first token (TTFT p99)", "3d_ttft_p99", a.log_y)
    if t is not None and not t.empty:
        info_t = {**info}
        fig_breakdown(t, info_t, a.out, formats)
        if a.breakdown_at:
            fig_breakdown_at(t, info_t, a.out, formats, a.breakdown_at)
        if a.breakdown_setting:
            fig_breakdown(t, info_t, a.out, formats, only=a.breakdown_setting,
                          name=f"4b_kernel_breakdown_{a.breakdown_setting}")
        fig_imbalance(t, info_t, a.out, formats)
        fig_diag(s, t, info_t, a.out, formats)
    comparison(s, a.baseline, a.out)
 
 
if __name__ == "__main__":
    main()
 