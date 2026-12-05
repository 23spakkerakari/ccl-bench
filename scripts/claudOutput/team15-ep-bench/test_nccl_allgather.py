#!/usr/bin/env python3
"""
test_nccl_allgather.py - check which NCCL transport a multi-node job uses and how fast
all-gather runs. Launch with srun, one task per GPU (see the commands in the chat).

Reads SLURM_PROCID / SLURM_NTASKS / SLURM_LOCALID, and MASTER_ADDR / MASTER_PORT from
the environment. Run it with NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET to see the
transport lines (NET/OFI = libfabric plugin, NET/Socket = TCP fallback).

Prints, on rank 0, the time and bus bandwidth for all-gathers of several sizes. Compare
the numbers between runs (default env vs. with the plugin configured).
"""
import os
import time

import torch
import torch.distributed as dist

rank = int(os.environ["SLURM_PROCID"])
world = int(os.environ["SLURM_NTASKS"])
local = int(os.environ["SLURM_LOCALID"])

torch.cuda.set_device(local)
dist.init_process_group("nccl", rank=rank, world_size=world,
                        init_method=f"tcp://{os.environ['MASTER_ADDR']}:"
                                    f"{os.environ.get('MASTER_PORT', '29500')}")

dev = torch.device("cuda", local)
if rank == 0:
    print(f"world={world}  torch={torch.__version__}  nccl={torch.cuda.nccl.version()}",
          flush=True)
    print(f"{'size/rank':>12} {'time_ms':>10} {'busbw_GB/s':>12}", flush=True)

for mb in (1, 4, 16, 64, 128):
    n = mb * 1024 * 1024 // 2                      # fp16 elements per rank
    x = torch.randn(n, dtype=torch.float16, device=dev)
    out = [torch.empty_like(x) for _ in range(world)]
    for _ in range(3):                             # warmup
        dist.all_gather(out, x)
    torch.cuda.synchronize()
    dist.barrier()
    iters = 10
    t0 = time.perf_counter()
    for _ in range(iters):
        dist.all_gather(out, x)
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / iters
    # all-gather bus bandwidth: each rank receives (world-1) * size
    busbw = (world - 1) * mb / 1024 / dt           # GB/s
    if rank == 0:
        print(f"{mb:>9} MB {dt * 1e3:>10.2f} {busbw:>12.1f}", flush=True)

dist.destroy_process_group()
