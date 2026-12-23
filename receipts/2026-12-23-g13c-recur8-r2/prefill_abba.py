#!/usr/bin/env python3
"""Prefill speed of the three bit-identical GDN prefill kernels, interleaved in one process.

Each round runs every arm forwards then backwards, so steady drift cancels. Each leg prefills T tokens
into a fresh cache, runs the last prompt token, and hashes the final logits plus every cache array:
one changed bit anywhere fails the run (exit 1).

    prefill_abba.py MODEL --tokens 512 2048 --rounds 6
"""

import argparse
import hashlib
import json
import os
import statistics
import time

import mlx.core as mx
from mlx.utils import tree_flatten
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

# Both flags are always set: the default differs between wheels (PR #2625 turned staged off on every part).
FLAGS = ("MLX_OMARCHY_GDN_RECUR8_STAGED", "MLX_OMARCHY_GDN_RECUR8_R2")
ARMS = {"recur8": ("0", "0"), "staged": ("1", "0"), "two_row": ("0", "1")}


def digest(arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(f"{a.dtype}{a.shape}".encode())
        # numpy has no bfloat16; the raw bytes are what must match.
        h.update(bytes(memoryview(mx.contiguous(a).view(mx.uint8))))
    return h.hexdigest()[:16]


def leg(model, ids, arm):
    os.environ.update(zip(FLAGS, ARMS[arm]))
    cache = make_prompt_cache(model)
    mx.synchronize()
    start = time.perf_counter()
    # As mlx_lm does it: the prompt body only fills the cache, then the last token gives logits.
    model(ids[None, :-1], cache=cache)
    mx.eval([c.state for c in cache])
    logits = model(ids[None, -1:], cache=cache)[:, -1]
    mx.eval(logits, [c.state for c in cache])
    seconds = time.perf_counter() - start
    # Some caches keep None or an integer offset beside their arrays.
    state = [a for _, a in tree_flatten([c.state for c in cache]) if isinstance(a, mx.array)]
    return ids.size / seconds, digest([logits, *state])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--tokens", type=int, nargs="+", default=[512, 2048])
    ap.add_argument("--rounds", type=int, default=6)
    args = ap.parse_args()

    model, _ = load(args.model)
    print(json.dumps({"device": str(mx.device_info().get("device_name")), "mlx": mx.__version__, "model": args.model}), flush=True)
    mx.random.seed(0)
    ok = True
    for t in args.tokens:
        # +1: the body that reaches the GDN prefill kernel is exactly t tokens.
        ids = mx.random.randint(100, 20000, (t + 1,))
        for arm in ARMS:  # discarded: first-use pipeline compiles
            leg(model, ids, arm)
        means, shas = {arm: [] for arm in ARMS}, set()
        for r in range(args.rounds):
            got = [(arm, *leg(model, ids, arm)) for arm in [*ARMS, *reversed(ARMS)]]
            shas |= {g[2] for g in got}
            for arm in ARMS:
                means[arm].append(statistics.mean(g[1] for g in got if g[0] == arm))
            print(json.dumps({"T": t, "round": r, "tps": [(g[0], round(g[1], 2)) for g in got]}), flush=True)
        ok &= len(shas) == 1
        base = means["recur8"]
        print(json.dumps({"T": t, "median_tps": {a: round(statistics.median(m), 2) for a, m in means.items()},
                          "vs_recur8_pct": {a: round(100 * (statistics.median(m) / statistics.median(base) - 1), 2)
                                            for a, m in means.items() if a != "recur8"},
                          "rounds_won": {a: sum(x > y for x, y in zip(m, base)) for a, m in means.items() if a != "recur8"},
                          "rounds": args.rounds, "bit_exact": len(shas) == 1}), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
