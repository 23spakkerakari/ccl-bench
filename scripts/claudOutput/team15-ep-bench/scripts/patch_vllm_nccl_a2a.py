#!/usr/bin/env python
"""Add --all2all-backend nccl_alltoall to the installed vLLM. Idempotent."""
import os, shutil, vllm

V = os.path.dirname(vllm.__file__)
NAME = "nccl_alltoall"

MANAGER = '''

class NcclAll2AllManager(AgRsAll2AllManager):
    """Token-level all2all over torch.distributed (NCCL send/recv).

    Same contract as AgRs: dispatch returns rows carrying GLOBAL topk ids and
    weights (the experts kernel masks non-local experts via expert_map), and
    combine returns per-row partial sums to the source rank. Each token is
    sent once per destination rank that owns at least one of its experts.
    """

    def __init__(self, cpu_group, tcp_store_group=None):
        super().__init__(cpu_group, tcp_store_group)
        mc = get_current_vllm_config().model_config
        n = mc.get_num_experts() if hasattr(mc, "get_num_experts") else None
        if not n:
            n = getattr(mc.hf_text_config, "num_experts", None)
        assert n, "nccl_alltoall: cannot determine number of experts"
        self._num_experts = int(n)
        self._ctx = []

    def dispatch_router_logits(self, *args, **kwargs):
        raise NotImplementedError(
            "nccl_alltoall needs routing before dispatch; the runner used the "
            "router-logits path. Refusing to fall back to all-gather silently."
        )

    def dispatch(self, hidden_states, topk_weights, topk_ids,
                 is_sequence_parallel=False, extra_tensors=None):
        group = self._get_comm_group(is_sequence_parallel)
        W, pg = group.world_size, group.device_group
        n = topk_ids.shape[0]
        epr = self._num_experts // W          # assumes linear expert placement
        valid = topk_ids >= 0
        dest_rank = (topk_ids.clamp(min=0) // epr).clamp(max=W - 1).long()
        dest = torch.zeros(n, W, dtype=torch.int32, device=topk_ids.device)
        dest.scatter_add_(1, dest_rank, valid.to(torch.int32))
        dest = dest > 0                        # [n, W]: token goes to rank?
        tok = dest.t().nonzero(as_tuple=True)[1]   # send rows, grouped by rank
        send_counts = dest.sum(0)
        recv_counts = torch.empty_like(send_counts)
        dist.all_to_all_single(recv_counts, send_counts, group=pg)
        in_s, out_s = send_counts.tolist(), recv_counts.tolist()  # host sync

        def a2a(x):
            rows = x[tok].contiguous()
            out = rows.new_empty((sum(out_s),) + tuple(rows.shape[1:]))
            dist.all_to_all_single(out, rows, out_s, in_s, group=pg)
            return out

        h, w, ids = a2a(hidden_states), a2a(topk_weights), a2a(topk_ids)
        extras = [a2a(t) for t in extra_tensors] if extra_tensors is not None else None
        self._ctx.append((tok, in_s, out_s, n, group))
        logger.info_once("nccl_alltoall: token-level dispatch active (EP=%d)", W)
        if extras is None:
            return h, w, ids
        return h, w, ids, extras

    def combine(self, hidden_states, is_sequence_parallel=False):
        tok, in_s, out_s, n, group = self._ctx.pop()
        assert hidden_states.shape[0] == sum(out_s), (
            f"nccl_alltoall combine: got {hidden_states.shape[0]} rows, "
            f"expected {sum(out_s)}")
        H = hidden_states.shape[1]
        back = hidden_states.new_empty((sum(in_s), H))
        dist.all_to_all_single(back, hidden_states.contiguous(), in_s, out_s,
                               group=group.device_group)
        out = torch.zeros((n, H), dtype=hidden_states.dtype,
                          device=hidden_states.device)
        out.index_add_(0, tok, back)
        return out
'''


def edit(path, old, new):
    s = open(path).read()
    if f'"{NAME}"' in s:
        print("already patched:", path); return
    assert s.count(old) == 1, f"anchor not found exactly once in {path}"
    if not os.path.exists(path + ".orig"):
        shutil.copy(path, path + ".orig")
    open(path, "w").write(s.replace(old, new))
    print("patched:", path)


D = f"{V}/distributed/device_communicators"

edit(f"{V}/config/parallel.py",
     '    "allgather_reducescatter",\n    "flashinfer_all2allv",',
     f'    "allgather_reducescatter",\n    "{NAME}",\n    "flashinfer_all2allv",')

edit(f"{D}/cuda_communicator.py",
     '            elif self.all2all_backend == "deepep_high_throughput":',
     f'''            elif self.all2all_backend == "{NAME}":
                from .all2all import NcclAll2AllManager

                self.all2all_manager = NcclAll2AllManager(
                    self.cpu_group, tcp_store_group
                )
            elif self.all2all_backend == "deepep_high_throughput":''')

edit(f"{V}/model_executor/layers/fused_moe/config.py",
     'and self.all2all_backend == "allgather_reducescatter"',
     f'and self.all2all_backend in ("allgather_reducescatter", "{NAME}")')

p = f"{D}/all2all.py"
s = open(p).read()
if "class NcclAll2AllManager" in s:
    print("already patched:", p)
else:
    shutil.copy(p, p + ".orig")
    open(p, "w").write(s.rstrip("\n") + "\n" + MANAGER)
    print("patched:", p)


# --- combine_into_output: finalize() in naive_dp_ep.py calls this, not combine() ---
p = f"{D}/all2all.py"
s = open(p).read()
if "_nccl_combine_into_output" in s:
    print("already patched (combine_into_output):", p)
else:
    open(p, "a").write('''

def _nccl_combine_into_output(self, hidden_states, output, is_sequence_parallel=False):
    out = self.combine(hidden_states, is_sequence_parallel)
    assert out.shape == output.shape, (
        f"nccl_alltoall combine_into_output: got {tuple(out.shape)}, "
        f"output buffer is {tuple(output.shape)}")
    output.copy_(out)
    return output


NcclAll2AllManager.combine_into_output = _nccl_combine_into_output
''')
    print("patched (combine_into_output):", p)
