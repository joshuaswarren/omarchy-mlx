#!/usr/bin/env python3
"""Inkling-2-Mini greedy tokens of one arm, synchronous and pipelined, for the three decode_steady.py prompts.

usage: cs_dbg.py ARM [N]

The arm's environment is set by the caller. For each prompt: a synchronous loop (prefill, then N decode steps, each
evaluated before the next is built) and mlx-lm's generate_step (the next step is built and queued before the current
token is read), N tokens each. Prints one JSON line per prompt with both token lists and the pipelined run's median
ms per token after 8 warm tokens. Writes MARK lines to stderr around each run, so a caller can split the
MLX_OMARCHY_KV_TRACE lines by run.
"""
import itertools
import json
import statistics
import sys
import time

import mlx.core as mx
import mlx_lm.utils
from mlx_lm import load
from mlx_lm.generate import generate_step
from mlx_lm.models.cache import make_prompt_cache

sys.path.insert(0, ".")
from decode_steady import PROMPTS, REPO, prompt_ids


def mark(text):
    print(f"MARK {text}", file=sys.stderr, flush=True)


def sync_run(model, ids, n):
    cache = make_prompt_cache(model)
    y = mx.argmax(model(mx.array(ids)[None], cache=cache)[:, -1, :], axis=-1)
    mx.eval(y)
    toks = []
    for _ in range(n):
        toks.append(int(y.item()))
        y = mx.argmax(model(y[None], cache=cache)[:, -1, :], axis=-1)
        mx.eval(y)
    return toks


def async_run(model, ids, n):
    toks, stamps = [], []
    for token, _ in generate_step(mx.array(ids), model, max_tokens=n):
        stamps.append(time.perf_counter())
        toks.append(int(token))
    gaps = [b - a for a, b in itertools.pairwise(stamps)][8:]
    return toks, statistics.median(gaps) * 1e3


def main():
    arm = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 64
    mlx_lm.utils.MODEL_REMAPPING.setdefault("inkling2_loop", "inkling2")
    model, tok = load(REPO)
    for prompt, text in PROMPTS.items():
        ids = prompt_ids(tok, text)
        mark(f"{arm} {prompt} sync")
        s = sync_run(model, ids, n)
        mark(f"{arm} {prompt} async")
        a, ms = async_run(model, ids, n)
        mark(f"{arm} {prompt} end")
        print(json.dumps({"arm": arm, "prompt": prompt, "prompt_len": len(ids), "sync": s, "async": a,
                          "async_ms": round(ms, 3)}), flush=True)


if __name__ == "__main__":
    main()
