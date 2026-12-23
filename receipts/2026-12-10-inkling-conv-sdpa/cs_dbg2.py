#!/usr/bin/env python3
"""Which part of mlx-lm's pipelined greedy decode makes the #2114 default arm emit other chat tokens.

usage: cs_dbg2.py REF_JSONL

REF_JSONL is cs_dbg.py's output for the MLX_OMARCHY_INKLING_CONV_SDPA=0 arm; its synchronous chat tokens are the
reference. Runs the chat prompt for 64 tokens in this process's arm, as:
  sync-whole    prefill the whole prompt, then each step evaluated before the next is built
  sync-split    prefill all but the last prompt token, the last one as a one-token step, then as sync-whole
  pipe-argmax   prefill the whole prompt, the next step built and queued before the current token is read,
                tokens from mx.argmax of the full logits (no mlx-lm)
  gen           mlx-lm generate_step as decode_steady.py calls it
  gen-noprune   generate_step with MLX_OMARCHY_NO_GREEDY_PRUNE=1 (full logits, no greedy head)
  gen-noearly   generate_step with MLX_OMARCHY_NO_TTFT_EARLY_SUBMIT=1 (one submission per step from the start)
Prints, per variant, the first token index that differs from the reference (null when all 64 match).
"""
import json
import os
import sys

import mlx.core as mx
import mlx_lm.utils
from mlx_lm import load
from mlx_lm.generate import generate_step
from mlx_lm.models.cache import make_prompt_cache

sys.path.insert(0, ".")
from decode_steady import PROMPTS, REPO, prompt_ids

N = 64


def step(model, cache, x):
    return mx.argmax(model(x[None], cache=cache)[:, -1, :], axis=-1)


def sync_run(model, ids, split):
    cache = make_prompt_cache(model)
    x = mx.array(ids)
    if split:
        model(x[:-1][None], cache=cache)
        mx.eval([c.state for c in cache])
        x = x[-1:]
    y = step(model, cache, x)
    mx.eval(y)
    toks = []
    for _ in range(N):
        toks.append(int(y.item()))
        y = step(model, cache, y)
        mx.eval(y)
    return toks


def pipe_run(model, ids):
    cache = make_prompt_cache(model)
    y = step(model, cache, mx.array(ids))
    mx.async_eval(y)
    toks = []
    for _ in range(N):
        ny = step(model, cache, y)
        mx.async_eval(ny)
        toks.append(int(y.item()))
        y = ny
    return toks


def gen_run(model, ids, env):
    old = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        return [int(t) for t, _ in generate_step(mx.array(ids), model, max_tokens=N)]
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def main():
    with open(sys.argv[1]) as f:
        ref = next(r["sync"] for r in map(json.loads, f) if r["prompt"] == "chat")
    mlx_lm.utils.MODEL_REMAPPING.setdefault("inkling2_loop", "inkling2")
    model, tok = load(REPO)
    ids = prompt_ids(tok, PROMPTS["chat"])
    runs = {
        "sync-whole": lambda: sync_run(model, ids, False),
        "sync-split": lambda: sync_run(model, ids, True),
        "pipe-argmax": lambda: pipe_run(model, ids),
        "gen": lambda: gen_run(model, ids, {}),
        "gen-noprune": lambda: gen_run(model, ids, {"MLX_OMARCHY_NO_GREEDY_PRUNE": "1"}),
        "gen-noearly": lambda: gen_run(model, ids, {"MLX_OMARCHY_NO_TTFT_EARLY_SUBMIT": "1"}),
    }
    for name, fn in runs.items():
        toks = fn()
        first = next((i for i, (a, b) in enumerate(zip(ref, toks)) if a != b), None)
        print(json.dumps({"variant": name, "first_diff": first, "tokens": toks}), flush=True)


if __name__ == "__main__":
    main()
