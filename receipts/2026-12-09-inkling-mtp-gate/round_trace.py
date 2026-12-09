#!/usr/bin/env python3
"""wFK: per-round trace of main's Inkling MTP (gate off): drafted k, tokens emitted, wall ms per round.

A round runs from one _call_draft to the next; its tokens are the yields in between. One JSON line per prompt with
the round list and plain ms/token (generate_step, same prompt) for replaying gate rules offline."""
import argparse
import json
import time

import mlx.core as mx
import mlx_lm.models.inkling2.mtp as mtpmod
from mlx_lm.generate import generate_step
from mlx_lm.utils import load

from provenance_gate import provenance

print(provenance(), flush=True)
PROMPTS = {
    "code": "Write a Python function that merges two sorted lists into one sorted list, with type hints, a docstring, "
            "and three doctest examples. Return only the code.",
    "chat": "Explain in clear technical detail how Apple Silicon unified memory, SIMD group reductions, and "
            "speculative decoding with multi-token prediction work together to speed up local LLM inference.",
    "sql": "Write a SQL query that returns the ten customers with the highest total order value in 2025, with their "
           "email and order count, from tables customers(id, email) and orders(id, customer_id, total, created_at).",
}
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--tokens", type=int, default=256)
a = ap.parse_args()
model, tok = load(a.model)
assert mtpmod.load_mtp(model, a.model) is not None
marks = []
_draft = mtpmod._call_draft


def spy(*args, **kwargs):
    out = _draft(*args, **kwargs)
    marks.append((time.perf_counter(), int(out.size)))
    return out


mtpmod._call_draft = spy
for name, text in PROMPTS.items():
    ids = mx.array(tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True),
                   dtype=mx.uint32)
    for _ in range(2):  # warm, then traced
        marks.clear()
        yields = []
        for y, _lp, _fd in mtpmod.mtp_generate_step(ids, model, max_tokens=a.tokens):
            yields.append(time.perf_counter())
            int(y.item()) if hasattr(y, "item") else int(y)
    end = time.perf_counter()
    rounds = []
    for i, (t0, k) in enumerate(marks):
        t1 = marks[i + 1][0] if i + 1 < len(marks) else end
        rounds.append([k, sum(1 for t in yields if t0 <= t < t1), round((t1 - t0) * 1e3, 3)])
    toks, t0 = 0, None
    for (y, _), _ in zip(generate_step(ids, model, max_tokens=a.tokens), range(a.tokens)):
        if t0 is None:
            t0 = time.perf_counter()
        toks += 1
    plain_ms = (time.perf_counter() - t0) / (toks - 1) * 1e3
    print(json.dumps({"prompt": name, "plain_ms": round(plain_ms, 3), "rounds": rounds}), flush=True)
    mx.clear_cache()
