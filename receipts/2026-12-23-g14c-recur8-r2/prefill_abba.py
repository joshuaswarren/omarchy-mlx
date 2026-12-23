#!/usr/bin/env python3
"""Prefill ABBA for one live-read MLX_OMARCHY_* flag, both arms in one process.

A = flag 0, B = flag 1. Each leg prefills T tokens into a fresh cache, runs the
last prompt token, and hashes the final logits plus every cache array, so a
single changed bit anywhere in the state fails the run (exit 1).

    prefill_abba.py MODEL --tokens 512 2048 --pairs 6
    prefill_abba.py MODEL --tokens 512 --arm B     # one leg, for a GPU profile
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


def digest(arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(f"{a.dtype}{a.shape}".encode())
        # numpy has no bfloat16; the raw bytes are what must match.
        h.update(bytes(memoryview(mx.contiguous(a).view(mx.uint8))))
    return h.hexdigest()[:16]


def leg(model, ids, flag, arm):
    os.environ[flag] = "1" if arm == "B" else "0"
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
    ap.add_argument("--flag", default="MLX_OMARCHY_GDN_RECUR8_R2")
    ap.add_argument("--tokens", type=int, nargs="+", default=[512, 2048])
    ap.add_argument("--pairs", type=int, default=6)
    ap.add_argument("--arm", choices=("A", "B"))
    args = ap.parse_args()

    model, _ = load(args.model)
    mx.eval(model.parameters())
    print(json.dumps({"device": str(mx.device_info().get("device_name")), "mlx": mx.__version__,
                      "model": args.model, "flag": args.flag}), flush=True)
    mx.random.seed(0)
    ok = True
    for t in args.tokens:
        # +1: the body that reaches the GDN prefill kernel is exactly t tokens.
        ids = mx.random.randint(100, 20000, (t + 1,))
        mx.eval(ids)
        if args.arm:
            tps, sha = leg(model, ids, args.flag, args.arm)
            print(json.dumps({"T": t, "arm": args.arm, "tps": round(tps, 2), "sha": sha}), flush=True)
            continue
        for arm in "AB":  # discarded: first-use pipeline compiles
            leg(model, ids, args.flag, arm)
        a_means, b_means, shas = [], [], set()
        for pair in range(args.pairs):
            got = [(arm, *leg(model, ids, args.flag, arm)) for arm in "ABBA"]
            shas |= {g[2] for g in got}
            a_means.append(statistics.mean(g[1] for g in got if g[0] == "A"))
            b_means.append(statistics.mean(g[1] for g in got if g[0] == "B"))
            print(json.dumps({"T": t, "pair": pair, "legs": [(g[0], round(g[1], 2)) for g in got]}), flush=True)
        a, b = statistics.median(a_means), statistics.median(b_means)
        exact = len(shas) == 1
        ok &= exact
        print(json.dumps({"T": t, "A": round(a, 2), "B": round(b, 2), "delta_pct": round(100 * (b / a - 1), 2),
                          "B_wins": sum(y > x for x, y in zip(a_means, b_means)), "pairs": args.pairs,
                          "bit_exact": exact, "sha": sorted(shas)}), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
