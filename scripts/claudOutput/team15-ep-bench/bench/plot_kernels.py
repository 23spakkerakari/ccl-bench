import glob, gzip, json, os, re, sys
from collections import defaultdict
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = sys.argv[1]                       # e.g. .../results_full
out = sys.argv[2] if len(sys.argv) > 2 else "plots"
os.makedirs(out, exist_ok=True)

CATS = [("communication", ("nccl", "allgather", "reducescatter", "sendrecv", "alltoall")),
        ("moe/experts",   ("moe", "expert", "grouped", "topk", "fused_moe", "scatter", "gather", "index_add")),
        ("attention",     ("attn", "attention", "flash", "fmha", "paged")),
        ("gemm",          ("gemm", "cutlass", "cublas", "sm80", "sm90", "nvjet")),]
def cat(name):
    n = name.lower()
    for c, keys in CATS:
        if any(k in n for k in keys):
            return c
    return "other"

def load(p):
    op = gzip.open if p.endswith(".gz") else open
    with op(p, "rt") as f:
        return json.load(f)

rows = []   # (setting, conc, {cat: ms}, [per-rank busy ms])
for d in sorted(glob.glob(f"{root}/*/*/ccl/*/")):
    m = re.search(r"/([^/]+)/[^/]+/ccl/[^/]*-c(\d+)-", d)
    if not m: continue
    setting, conc = m.group(1), int(m.group(2))
    files = glob.glob(d + "kineto_trace_*.json*")
    if not files: continue
    tot, ranks = defaultdict(float), []
    for fp in files:
        busy = 0.0
        for e in load(fp).get("traceEvents", []):
            if e.get("cat") == "kernel" and "dur" in e:
                ms = e["dur"] / 1000.0
                tot[cat(e.get("name", ""))] += ms
                busy += ms
        ranks.append(busy)
    rows.append((setting, conc, dict(tot), ranks))
    print(setting, conc, {k: round(v) for k, v in tot.items()})

cats = [c for c, _ in CATS] + ["other"]
settings = sorted({r[0] for r in rows})
for s in settings:
    rs = sorted([r for r in rows if r[0] == s], key=lambda r: r[1])
    fig, ax = plt.subplots(figsize=(8, 4))
    bottom = [0] * len(rs)
    for c in cats:
        vals = [r[2].get(c, 0) / max(sum(r[2].values()), 1e-9) for r in rs]
        ax.bar([str(r[1]) for r in rs], vals, bottom=bottom, label=c)
        bottom = [b + v for b, v in zip(bottom, vals)]
    ax.set_xlabel("max concurrency"); ax.set_ylabel("fraction of kernel time")
    ax.set_title(f"Kernel breakdown: {s}"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(f"{out}/kernel_breakdown_{s}.png", dpi=150); plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 4))
for s in settings:
    rs = sorted([r for r in rows if r[0] == s and r[3]], key=lambda r: r[1])
    ax.plot([r[1] for r in rs], [max(r[3]) / (sum(r[3]) / len(r[3])) for r in rs], marker="o", label=s)
ax.set_xscale("log", base=2); ax.set_xlabel("max concurrency")
ax.set_ylabel("max / mean rank kernel time"); ax.axhline(1, color="gray", lw=0.5)
ax.set_title("Load imbalance (per-rank GPU busy time)"); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig(f"{out}/load_imbalance.png", dpi=150)
print("wrote plots to", out)
