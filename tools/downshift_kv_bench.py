# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Micro-benchmark: INT8 warm slab vs direct Q4 vs INT8 + downshift (#14407).

Usage: python3 tools/downshift_kv_bench.py [--out receipts/2026-12-19-downshift-kv-prototype/bench.json]
"""

from __future__ import annotations

import argparse
import json
import time

import mlx.core as mx

from omarchy_mlx.allotrope import AllotropeCache, LayeredCaches, Policy, Precision
from omarchy_mlx.downshift_kv import DownshiftCache, DownshiftPolicy, kv_tier_footprint

BLOCK = 64


def _fill_uniform(cache, n_layers: int, n_tokens: int, h: int, d: int, seed: int = 0):
    t = 0
    while t < n_tokens:
        n = min(BLOCK, n_tokens - t)
        for layer in range(n_layers):
            seed += 1
            k = mx.random.normal((1, h, n, d), dtype=mx.bfloat16, key=mx.random.key(seed))
            v = mx.random.normal((1, h, n, d), dtype=mx.bfloat16, key=mx.random.key(seed + 50_000))
            cache.update(layer, k, v)
        t += n


def _bench_view(cache, n_layers: int) -> float:
    t0 = time.perf_counter()
    for layer in range(n_layers):
        k, v = cache.dense_view(layer)
        mx.eval(k, v)
    return time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--tokens", type=int, default=2048)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--head-dim", type=int, default=128)
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()
    cap = 1 << 26
    pol_anch = dict(anchor_layers=1, sink_blocks=0)
    t0 = time.perf_counter()
    q8 = AllotropeCache(args.layers, cap, Policy(**pol_anch, mid_bits=Precision.Q8))
    _fill_uniform(q8, args.layers, args.tokens, args.heads, args.head_dim)
    mx.eval(*q8.slab.chunks)
    q8_bytes = q8.slab.used_bytes
    q8_view_s = _bench_view(q8, args.layers)

    q4 = LayeredCaches(args.layers, Policy(**pol_anch, mid_bits=Precision.Q4))
    _fill_uniform(q4, args.layers, args.tokens, args.heads, args.head_dim)
    q4_bytes = q4.used_bytes
    q4_view_s = _bench_view(q4, args.layers)

    ds = DownshiftCache(args.layers, cap, DownshiftPolicy(**pol_anch))
    _fill_uniform(ds, args.layers, args.tokens, args.heads, args.head_dim)
    mx.eval(*ds.slab.chunks)
    pre = ds.slab.used_bytes
    ds.downshift_cold_blocks(keep_warm_blocks=2)
    ds_bytes = ds.slab.used_bytes
    ds_view_s = _bench_view(ds, args.layers)
    stats = ds.tier_stats()

    foot = kv_tier_footprint(
        args.layers, args.tokens, args.heads, args.head_dim, fine_block_fraction=0.75
    )

    out = {
        "bench": "downshift_kv_nested_int8_int4",
        "issue": "14407",
        "shape": {
            "layers": args.layers,
            "tokens": args.tokens,
            "kv_heads": args.heads,
            "head_dim": args.head_dim,
        },
        "arms": {
            "q8_allotrope_slab": {"kv_bytes": q8_bytes, "dense_view_s": round(q8_view_s, 4)},
            "q4_layered_reference": {"kv_bytes": q4_bytes, "dense_view_s": round(q4_view_s, 4)},
            "q8_downshift_q4": {
                "kv_bytes_slab": ds_bytes,
                "tier_stats": stats,
                "dense_view_s": round(ds_view_s, 4),
                "page_payload_saved_reported": pre - ds_bytes,
            },
        },
        "conductor_footprint_model": foot,
        "wall_s": round(time.perf_counter() - t0, 3),
    }
    text = json.dumps(out, indent=2)
    print(text)
    if args.out:
        from pathlib import Path

        p = Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
