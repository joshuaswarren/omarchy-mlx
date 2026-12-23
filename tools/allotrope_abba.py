# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Matched ABBA for the Allotrope unified mixed-precision KV slab.

Three arms on a Qwen3-class cache shape (GQA KV heads, head_dim 128) at long
context, interleaved A,B,C,C,B,A so position effects cancel:

    fp16      every page dense — the storage the fused SDPA path assumes
    q8        anchor first/last layers + sink block dense, middle Q8
    q4        same policy, middle Q4

Per arm: slab bytes used, update wall time, dense-view readout wall time, and
an SDPA pass over the readout. Parity: the mixed arms' views are byte-compared
against LayeredCaches at the same policy (SHA-256 of the raw bytes).

Usage: python3 tools/allotrope_abba.py [--tokens 32768] [--layers 36] [--heads 8] [--out receipt.json]
"""

import argparse
import hashlib
import json
import time

import mlx.core as mx

from omarchy_mlx.allotrope import AllotropeCache, LayeredCaches, Policy, Precision

BLOCK = 64


def _sha(a: mx.array) -> str:
    mx.eval(a)
    return hashlib.sha256(bytes(mx.reshape(mx.view(mx.contiguous(a), mx.uint8), (-1,)).tolist())).hexdigest()


def _bytes_of(a: mx.array) -> bytes:
    return bytes(mx.reshape(mx.view(mx.contiguous(a), mx.uint8), (-1,)).tolist())


def _fill(cache, n_layers: int, n_tokens: int, h: int, d: int):
    """Identical logical stream into whatever cache object is passed."""
    t = 0
    seed = 0
    while t < n_tokens:
        n = min(1024, n_tokens - t)
        for layer in range(n_layers):
            seed += 1
            k = mx.random.normal((1, h, n, d), dtype=mx.bfloat16, key=mx.random.key(seed))
            v = mx.random.normal((1, h, n, d), dtype=mx.bfloat16, key=mx.random.key(seed + 10_000))
            cache.update(layer, k, v)
        t += n


def _run_arm(name: str, cache, n_layers: int, n_tokens: int, h: int, d: int, shas: bool):
    if hasattr(mx, "reset_peak_memory"):
        mx.reset_peak_memory()
    t0 = time.perf_counter()
    _fill(cache, n_layers, n_tokens, h, d)
    mx.eval(*(cache.slab.chunks if hasattr(cache, "slab") else [mx.array(0)]))
    t_fill = time.perf_counter() - t0

    views_t0 = time.perf_counter()
    views = []
    for layer in range(n_layers):
        k, v = cache.dense_view(layer)
        mx.eval(k, v)
        views.append((k, v))
    t_views = time.perf_counter() - views_t0

    q = mx.random.normal((1, h, 1, d), dtype=mx.bfloat16, key=mx.random.key(1))
    sdpa_t0 = time.perf_counter()
    for k, v in views:
        mx.eval(mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0))
    t_sdpa = time.perf_counter() - sdpa_t0

    used = cache.slab.used_bytes if hasattr(cache, "slab") else cache.used_bytes
    out = {
        "arm": name,
        "kv_bytes": used,
        "fill_s": round(t_fill, 3),
        "readout_s": round(t_views, 3),
        "sdpa_s": round(t_sdpa, 3),
        "peak_mem_bytes": int(mx.get_peak_memory()) if hasattr(mx, "get_peak_memory") else None,
    }
    if shas:
        out["view_shas"] = {str(l): _sha(k) + "/" + _sha(v) for l, (k, v) in enumerate(views[:3])}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=32768)
    ap.add_argument("--layers", type=int, default=36)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    # Slab capacity sized for the dense arm with 25% headroom.
    dense_bytes = args.layers * args.heads * args.dim * args.tokens * 2 * 2
    cap = int(dense_bytes * 1.25)

    def make(name):
        if name == "fp16":
            return AllotropeCache(args.layers, cap, Policy(anchor_layers=0, mid_bits=Precision.FP16, sink_blocks=0))
        if name == "q8":
            return AllotropeCache(args.layers, cap, Policy(anchor_layers=2, mid_bits=Precision.Q8, sink_blocks=1))
        if name == "q4":
            return AllotropeCache(args.layers, cap, Policy(anchor_layers=2, mid_bits=Precision.Q4, sink_blocks=1))
        raise ValueError(name)

    order = ["fp16", "q8", "q4", "q4", "q8", "fp16"]
    runs = []
    for arm in order:
        mx.clear_cache()
        runs.append(_run_arm(arm, make(arm), args.layers, args.tokens, args.heads, args.dim, shas=arm == "fp16"))

    # Bit-exact parity: every mixed-policy layer view vs the naive reference.
    parity = {}
    for mid in ("q8", "q4"):
        bits = Precision.Q8 if mid == "q8" else Precision.Q4
        pol = Policy(anchor_layers=2, mid_bits=bits, sink_blocks=1)
        a = AllotropeCache(args.layers, cap, pol)
        r = LayeredCaches(args.layers, pol)
        _fill(a, args.layers, min(args.tokens, 8192), args.heads, args.dim)
        _fill(r, args.layers, min(args.tokens, 8192), args.heads, args.dim)
        mismatches = []
        for layer in range(args.layers):
            ak, av = a.dense_view(layer)
            rk, rv = r.dense_view(layer)
            if _sha(ak) != _sha(rk) or _sha(av) != _sha(rv):
                mismatches.append(layer)
        parity[mid] = {"layers_checked": args.layers, "mismatched": mismatches, "bit_exact": not mismatches}

    receipt = {
        "bench": "allotrope_kv_slab_abba",
        "shape": {"layers": args.layers, "kv_heads": args.heads, "head_dim": args.dim,
                  "tokens": args.tokens, "dtype": "bfloat16", "block": BLOCK},
        "order": order,
        "arms": runs,
        "parity": parity,
        "device": str(mx.default_device()),
    }
    print(json.dumps(receipt, indent=2))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(receipt, f, indent=2)


if __name__ == "__main__":
    main()
