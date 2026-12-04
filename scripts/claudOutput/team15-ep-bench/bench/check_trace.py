import json, collections
ev = json.load(open("/Users/kpeng/ccl-bench/scripts/claudOutput/team15-ep-bench/results/cs5470-fa26-team15-data-ep8/results/tpu-ep8-alltoall/20261203-152746/ccl/qwen3-30b-a3b-vllm-dp_1_tp_8_ep_8-fused_ep_kernel-c1-tpu_v6e-group_15/kcp52-v6e-europe-west4-a.trace.json"))["traceEvents"]
threads = {(e["pid"], e["tid"]): e["args"]["name"] for e in ev
           if e.get("ph") == "M" and e.get("name") == "thread_name"}
ops = {k for k, n in threads.items() if n == "XLA Ops"}
tot, ex = collections.Counter(), {}
for e in ev:
    if e.get("ph") == "X" and (e["pid"], e["tid"]) in ops:
        tot[e["name"]] += e.get("dur", 0)
        ex.setdefault(e["name"], str(e.get("args"))[:150])
total = sum(tot.values())
for n, d in tot.most_common(30):
    print(f"{100*d/total:5.1f}%  {n}  {ex[n]}")

scope = {k for k, n in threads.items() if n == "Framework Name Scope"}
names = collections.Counter(e["name"] for e in ev
                            if e.get("ph") == "X" and (e["pid"], e["tid"]) in scope)
print(names.most_common(30))