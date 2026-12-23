#!/usr/bin/env python3
"""Inkling-2-Mini past the log-scaling floor with an environment variable unset and set, in one process.

usage: probe_long.py NAME[=VALUE] [TOKENS] [STEPS]

Repeats decode_steady.py's eng prompt to TOKENS tokens (default 12289). For each arm, with a fresh cache: prefill all
prompt tokens but the last in 128-token chunks, then the last prompt token as a one-token step and STEPS (default
16) greedy decode steps, each evaluated before the next is built. A chunk that ends past the model's
log_scaling_n_floor gets a tau array; every decode step past it gets a scalar tau above 1. Prints the tau of each
chunk kind, whether every cache state after the prefill is bit-equal across the arms, and the decode steps whose
logits bits differ. Around the second decode step of each arm it writes MARK-K-START and MARK-K-END to stderr, so a
MLX_OMARCHY_TRACE_DISPATCH=1 run shows that step's dispatches. Exits 0 when the cache states and every logit are
bit-equal, 3 when bits differ but all tokens match, 4 when a token differs.
"""
import hashlib
import json
import math
import os
import sys

import mlx.core as mx
import mlx_lm.utils
import numpy as np
from mlx.utils import tree_flatten
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

sys.path.insert(0, ".")
from decode_steady import PROMPTS, REPO, prompt_ids

CHUNK = 128


def bits(a):
    return np.array(a.view(mx.uint16) if a.dtype == mx.bfloat16 else a)


def state_digest(cache):
    h = hashlib.sha256()
    for c in cache:
        for _, a in tree_flatten(c.state):
            if isinstance(a, mx.array):
                h.update(bits(a).tobytes())
    return h.hexdigest()


def run(model, ids, steps, arm):
    cache = make_prompt_cache(model)
    for i in range(0, len(ids) - 1, CHUNK):
        model(mx.array(ids[i:min(i + CHUNK, len(ids) - 1)])[None], cache=cache)
        mx.eval([c.state for c in cache])
    digest = state_digest(cache)
    y = mx.array(ids[-1:])
    out, toks = [], []
    for step in range(steps + 1):
        if step == 2:
            print(f"MARK-K-START {arm}", file=sys.stderr, flush=True)
        logits = model(y[None], cache=cache)[:, -1, :]
        mx.eval(logits)
        if step == 2:
            print(f"MARK-K-END {arm}", file=sys.stderr, flush=True)
        out.append(bits(logits))
        y = mx.argmax(logits, axis=-1)
        toks.append(int(y.item()))
    return digest, out, toks


def main():
    if len(sys.argv) not in (2, 3, 4):
        print(__doc__)
        return 2
    flag, _, value = sys.argv[1].partition("=")
    value = value or "1"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 12289
    steps = int(sys.argv[3]) if len(sys.argv) > 3 else 16
    mlx_lm.utils.MODEL_REMAPPING.setdefault("inkling2_loop", "inkling2")
    model, tok = load(REPO)
    floor, alpha = next((m.log_scaling_n_floor, m.log_scaling_alpha) for m in model.modules()
                        if hasattr(m, "log_scaling_n_floor"))
    base = prompt_ids(tok, PROMPTS["eng"])
    ids = (base * (n // len(base) + 1))[:n]
    cross = [i for i in range(0, n - 1, CHUNK) if min(i + CHUNK, n - 1) > floor]
    print(json.dumps({"tokens": n, "chunk": CHUNK, "n_floor": floor, "alpha": alpha,
                      "tau_array_chunks_at": cross,
                      "first_decode_tau": 1.0 + alpha * math.log(max(n / floor, 1.0))}), flush=True)
    os.environ.pop(flag, None)
    off = run(model, ids, steps, "unset")
    os.environ[flag] = value
    on = run(model, ids, steps, "set")
    differ = [i for i, (a, b) in enumerate(zip(off[1], on[1])) if not np.array_equal(a, b)]
    out = {"flag": f"{flag}={value}", "steps": steps + 1, "cache_states_equal": off[0] == on[0],
           "steps_differ": len(differ), "first": differ[0] if differ else None, "tokens_equal": off[2] == on[2]}
    print(json.dumps(out), flush=True)
    if off[2] != on[2]:
        return 4
    return 3 if differ or off[0] != on[0] else 0


if __name__ == "__main__":
    sys.exit(main())
