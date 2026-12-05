import os, time, torch, torch.distributed as dist

def dispatch(h, w, ids, E):
    ws = dist.get_world_size(); n, k = ids.shape; epr = E // ws
    dest = (ids // epr).reshape(-1)
    order = torch.argsort(dest, stable=True)
    sc = torch.bincount(dest, minlength=ws)
    rc = torch.empty_like(sc)
    dist.all_to_all_single(rc, sc)
    in_s, out_s = sc.tolist(), rc.tolist()          # host sync
    send_h = h.repeat_interleave(k, 0)[order]
    send_e = ids.reshape(-1)[order]
    recv_h = h.new_empty(sum(out_s), h.shape[1])
    recv_e = send_e.new_empty(sum(out_s))
    dist.all_to_all_single(recv_h, send_h, out_s, in_s)
    dist.all_to_all_single(recv_e, send_e, out_s, in_s)
    return recv_h, recv_e, (order, in_s, out_s, n, k, w)

def combine(y, ctx):
    order, in_s, out_s, n, k, w = ctx
    back = y.new_empty(sum(in_s), y.shape[1])
    dist.all_to_all_single(back, y, in_s, out_s)
    out = torch.empty_like(back); out[order] = back  # undo the sort
    return (out.view(n, k, y.shape[1]) * w[..., None]).sum(1)

rank, ws = int(os.environ["SLURM_PROCID"]), int(os.environ["SLURM_NTASKS"])
local = int(os.environ["SLURM_LOCALID"])
torch.cuda.set_device(local)
dist.init_process_group("nccl", rank=rank, world_size=ws,
    init_method=f"tcp://{os.environ['MASTER_ADDR']}:29500",
    device_id=torch.device("cuda", local))
E, K, H = 128, 8, 2048
torch.manual_seed(rank)

def run(n):
    h = torch.randn(n, H, device="cuda")
    ids = torch.rand(n, E, device="cuda").topk(K).indices
    w = torch.softmax(torch.randn(n, K, device="cuda"), -1)
    recv_h, recv_e, ctx = dispatch(h, w, ids, E)
    y = recv_h * (recv_e + 1).unsqueeze(1).float()   # fake "expert"
    out = combine(y, ctx)
    ref = (w[..., None] * h[:, None, :] * (ids + 1)[..., None]).sum(1)
    return out, ref, (h, w, ids)

for n in (0, 1, 7, 64):                              # correctness, incl. empty
    out, ref, _ = run(n)
    assert torch.allclose(out, ref, atol=1e-3, rtol=1e-4), f"rank {rank} n={n} mismatch"
if rank == 0: print("correctness OK")

for n in (1, 32, 256, 2048):                         # latency per dispatch+combine
    _, _, (h, w, ids) = run(n)
    for _ in range(3): c = dispatch(h, w, ids, E); combine(c[0], c[2])
    torch.cuda.synchronize(); dist.barrier(); t = time.time()
    for _ in range(20): c = dispatch(h, w, ids, E); combine(c[0], c[2])
    torch.cuda.synchronize()
    if rank == 0: print(f"tokens/rank={n:5d}  {(time.time()-t)/20*1e6:8.1f} us per dispatch+combine")

def bench(fn, iters=20):
    for _ in range(3): fn()
    torch.cuda.synchronize(); dist.barrier(); t = time.time()
    for _ in range(iters): fn()
    torch.cuda.synchronize()
    return (time.time() - t) / iters * 1e6

for n in (1, 32, 256, 2048):
    h = torch.randn(n, H, device="cuda", dtype=torch.bfloat16)
    ids = torch.rand(n, E, device="cuda").topk(K).indices
    w = torch.softmax(torch.randn(n, K, device="cuda"), -1)
    g = torch.empty(n * ws, H, device="cuda", dtype=torch.bfloat16)
    o = torch.empty(n, H, device="cuda", dtype=torch.bfloat16)
    def a2a():
        r, e, ctx = dispatch(h, w, ids, E); combine(r, ctx)
    def agrs():
        dist.all_gather_into_tensor(g, h); dist.reduce_scatter_tensor(o, g)
    ta, tg = bench(a2a), bench(agrs)
    if rank == 0:
        print(f"bf16 n={n:5d}  a2a={ta:8.1f} us  ag+rs={tg:8.1f} us")
dist.destroy_process_group()
