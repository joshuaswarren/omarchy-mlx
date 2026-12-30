#!/usr/bin/env python3
"""Matched greedy-decode A/B of two MLX_OMARCHY_GDN_CONV_BURST modes in one process.

Same wheel, same loaded weights. The flag is read again at every eval, so an
A B B A block switches the kernel between generations and nothing else. Null
blocks (A A' A' A with A' = A) measure the noise the same way. Greedy ids must
be identical in every leg or the run fails.
"""
import argparse
import hashlib
import json
import os
import statistics as st
import sys
import time

FLAGS = ("MLX_OMARCHY_GDN_CONV_BURST",)
ARMS = {}


def set_arm(name):
    for flag in FLAGS:
        os.environ.pop(flag, None)
    os.environ.update(ARMS[name])


def pct(v, p):
    v = sorted(v)
    return v[int(round(p * (len(v) - 1)))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokens", type=int, default=144)
    ap.add_argument("--skip", type=int, default=16)
    ap.add_argument("--blocks", type=int, default=20)
    ap.add_argument("--null-blocks", type=int, default=8)
    ap.add_argument("--prompt", default="Explain how a lighthouse works.")
    ap.add_argument("--json")
    ap.add_argument("--a", choices=("0", "1", "2"), default="0")
    ap.add_argument("--b", choices=("0", "1", "2"), default="1")
    ap.add_argument("--trace-mode", choices=("0", "1", "2", "default"),
                    help="generate once with this mode and exit (route trace)")
    args = ap.parse_args()

    ARMS.update({k: {"MLX_OMARCHY_GDN_CONV_BURST": v} for k, v in
                 (("A", args.a), ("B", args.b), ("0", "0"), ("1", "1"), ("2", "2"))})
    ARMS["default"] = {}
    set_arm(args.trace_mode or "A")
    import mlx.core as mx
    import mlx_lm
    from mlx_lm.generate import generate_step

    model, tok = mlx_lm.load(args.model)
    ids = mx.array(tok.encode(args.prompt))

    def leg(arm, n):
        set_arm(arm)
        out, stamps = [], []
        # No sampler: mlx-lm's default is argmax over the log-probabilities.
        for token, _ in generate_step(ids, model, max_tokens=n):
            stamps.append(time.perf_counter_ns())
            out.append(int(token))
        steps = [(b - a) / 1e6 for a, b in zip(stamps, stamps[1:])]
        mx.synchronize()
        return out, steps

    if args.trace_mode:
        out, _ = leg(args.trace_mode, args.tokens)
        print("ids", hashlib.sha256(json.dumps(out).encode()).hexdigest()[:16])
        return 0

    print("mlx", mx.__version__, mx.__file__)
    print("mlx_lm", mlx_lm.__version__, "device", mx.device_info().get("device_name"))
    ref, _ = leg("A", args.tokens)
    leg("B", args.tokens)
    result = {"mlx": mx.__version__, "model": args.model, "tokens": args.tokens,
              "skip": args.skip, "a": args.a, "b": args.b, "legs": [], "ids": hashlib.sha256(json.dumps(ref).encode()).hexdigest()}
    bad = 0

    def block(kind, order):
        nonlocal bad
        ms = []
        for label, arm in order:
            out, steps = leg(arm, args.tokens)
            bad += out != ref
            tail = steps[args.skip:]
            ms.append(st.fmean(tail))
            result["legs"].append({"kind": kind, "label": label, "arm": arm,
                                   "mean_ms": ms[-1], "median_ms": st.median(tail),
                                   "ids_ok": out == ref})
        return ms

    # Null and test blocks alternate, so both see the same host conditions.
    gains = {"null": [], "test": []}
    base = []
    for i in range(max(args.blocks, args.null_blocks)):
        if i < args.blocks:
            a1, b1, b2, a2 = block("test", [("A", "A"), ("B", "B"), ("B", "B"), ("A", "A")])
            gains["test"] += [a1 / b1 - 1, a2 / b2 - 1]
            base += [a1, a2]
        if i < args.null_blocks:
            a1, b1, b2, a2 = block("null", [("A", "A"), ("A'", "A"), ("A'", "A"), ("A", "A")])
            gains["null"] += [a1 / b1 - 1, a2 / b2 - 1]
    result["gains"] = gains
    print(f"BASE median {st.median(base):.4f} ms/token = {1000 / st.median(base):.2f} tok/s")
    for kind, g in gains.items():
        if g:
            print(f"{kind.upper():4s} pairs {len(g)} median gain {100 * st.median(g):+.3f}% "
                  f"p10 {100 * pct(g, .1):+.3f}% p90 {100 * pct(g, .9):+.3f}% "
                  f"faster {sum(x > 0 for x in g)}/{len(g)}")
    print(f"IDS {'identical in every leg' if not bad else f'MISMATCH in {bad} legs'} {result['ids'][:16]}")
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(result, fh)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
