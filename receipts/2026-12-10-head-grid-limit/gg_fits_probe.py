#!/usr/bin/env python3
"""The greedy head's word route on a vocabulary whose logits GEMV fits the X grid.

usage: gg_fits_probe.py

mx.fast.greedy_quantized_argmax at N 32768 and 151936, K 2560 (the word route: K != 2048), random 4-bit codes,
scales and biases, fixed seed. Prints the token, the stats and the composed head's token
(quantized_matmul, logsumexp, argmax). Exit 1 when the op composed (stats[2] == 0) or the tokens differ.
"""
import json
import sys

import mlx.core as mx
import numpy as np


def case(n, k, seed):
    rng = np.random.default_rng(seed)
    codes = rng.integers(0, 16, size=(n, k), dtype=np.uint8)
    packed = codes.reshape(n, k // 8, 8)
    words = np.zeros((n, k // 8), dtype=np.uint32)
    for nib in range(8):
        words |= packed[:, :, nib].astype(np.uint32) << np.uint32(4 * nib)
    w = mx.array(words)
    s = mx.array(rng.uniform(0.01, 0.05, size=(n, k // 64)).astype(np.float32)).astype(mx.bfloat16)
    b = mx.array(rng.uniform(-0.15, 0.15, size=(n, k // 64)).astype(np.float32)).astype(mx.bfloat16)
    x = mx.array(rng.uniform(-2.0, 2.0, size=k).astype(np.float32)).astype(mx.bfloat16)
    plane = mx.zeros((n, k * 3 // 32), dtype=mx.uint32)
    token, stats = mx.fast.greedy_quantized_argmax(x, w, s, b, plane, group_size=64, bits=4)
    logits = mx.quantized_matmul(x, w, s, b, True, group_size=64, bits=4)
    ref = mx.argmax(logits - mx.logsumexp(logits, -1, True), -1)
    mx.eval(token, stats, ref)
    return {"n": n, "k": k, "token": int(token.item()), "stats": stats.tolist(), "ref": int(ref.item())}


def main():
    bad = 0
    for n, k, seed in ((32768, 2560, 2086), (151936, 2560, 2087)):
        out = case(n, k, seed)
        ok = out["stats"][2] != 0 and out["token"] == out["ref"]
        bad += not ok
        print(("PASS " if ok else "FAIL ") + json.dumps(out), flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
