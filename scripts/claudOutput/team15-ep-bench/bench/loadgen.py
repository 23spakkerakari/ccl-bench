"""Closed-loop load generator whose concurrency follows a schedule of phases.

`vllm bench serve` holds one max-concurrency for a whole run. This models N "virtual
users" instead: each sends a request, waits for the full answer, then sends the next.
Raising concurrency starts more users; lowering it lets the surplus ones retire after
their current request (nothing is cancelled, so in-flight load lags on the way down).
"""
from __future__ import annotations

import asyncio
import itertools
import json
import random
import time
from pathlib import Path

import aiohttp


def load_prompts(dataset_path: str, model_id: str, seed: int, limit: int = 2000) -> list[tuple[str, int]]:
    """[(prompt, reference_output_tokens)] from the first two turns of each ShareGPT conversation."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id)
    convs = json.loads(Path(dataset_path).read_text())
    random.Random(seed).shuffle(convs)
    out = []
    for conv in convs:
        prompt, answer = conv["conversations"][0]["value"], conv["conversations"][1]["value"]
        p_len, o_len = len(tok(prompt).input_ids), len(tok(answer).input_ids)
        if p_len < 4 or o_len < 4 or p_len > 1024 or p_len + o_len > 2048:
            continue                                  # same length filter as `vllm bench serve`
        out.append((prompt, o_len))
        if len(out) >= limit:
            break
    return out


async def send_one(session: aiohttp.ClientSession, url: str, model: str, prompt: str,
                   max_tokens: int, ignore_eos: bool) -> dict:
    """Send one streaming completion and time it."""
    payload = {"model": model, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0.0,
               "stream": True, "stream_options": {"include_usage": True}, "ignore_eos": ignore_eos}
    rec = {"t_send": time.time(), "ok": False, "ttft_s": None, "e2e_s": None,
           "in_tokens": 0, "out_tokens": 0}
    t0 = time.perf_counter()
    try:
        async with session.post(f"{url}/v1/completions", json=payload) as resp:
            resp.raise_for_status()
            async for raw in resp.content:
                line = raw.decode().strip()
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                chunk = json.loads(line[len("data: "):])
                if chunk.get("usage"):
                    rec["in_tokens"] = chunk["usage"].get("prompt_tokens", 0)
                    rec["out_tokens"] = chunk["usage"]["completion_tokens"]
                if rec["ttft_s"] is None and chunk.get("choices") and chunk["choices"][0].get("text"):
                    rec["ttft_s"] = time.perf_counter() - t0
        rec["e2e_s"] = time.perf_counter() - t0
        rec["ok"] = rec["ttft_s"] is not None
    except (aiohttp.ClientError, asyncio.TimeoutError) as e:
        rec["error"] = repr(e)
    return rec


async def run_schedule(url: str, model: str, prompts: list[tuple[str, int]], phases, out_path: Path,
                       ignore_eos: bool = True, on_phase=None) -> None:
    """Drive the server through `phases`, writing one JSON line per finished request."""
    state = {"phase": -1, "target": 0, "t_phase": 0.0}
    next_prompt = itertools.cycle(prompts)
    users: dict[int, asyncio.Task] = {}

    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0),
                                     timeout=aiohttp.ClientTimeout(total=None)) as session:
        with open(out_path, "w") as out:

            async def user(uid: int) -> None:
                while uid < state["target"]:          # users numbered >= target retire
                    phase, target, t_phase = state["phase"], state["target"], state["t_phase"]
                    prompt, n_out = next(next_prompt)
                    rec = await send_one(session, url, model, prompt, n_out, ignore_eos)
                    rec.update(user=uid, phase=phase, concurrency=target,
                               t_in_phase=rec["t_send"] - t_phase)
                    out.write(json.dumps(rec) + "\n")
                    if not rec["ok"]:
                        await asyncio.sleep(0.5)      # don't hammer a failing server

            for i, ph in enumerate(phases):
                state.update(phase=i, target=ph.concurrency, t_phase=time.time())
                if on_phase:
                    on_phase(i, ph)
                for uid in range(ph.concurrency):
                    if uid not in users or users[uid].done():
                        users[uid] = asyncio.create_task(user(uid))
                await asyncio.sleep(ph.duration_s)

            state["target"] = 0                       # everyone finishes their request and leaves
            await asyncio.gather(*users.values())
