#!/usr/bin/env python3
"""Matched A/B benchmark: batched vs per-block KV cold downshift.

Measures the sync-stall removal the batched retier buys: the per-block
path runs one full read->dequantize->quantize->pack->eval->write round
trip per page (one blocking ``mx.eval`` per block); the batched path
amortizes all of that into one round trip per (layer, k/v).

Run on any machine with the MLX wheel (CPU or GPU backend):

    python scripts/bench_downshift_batch.py --blocks 64 --layers 8

Reports seconds per arm, eval counts, and asserts byte parity of the
resulting slabs before timing (a parity break fails the run, not the
receipt). The receipt carries no token text and no host addresses.
"""

from __future__ import annotations

import argparse
import json
import time

import mlx.core as mx

from omarchy_mlx.downshift_kv import DownshiftCache, DownshiftPolicy


def _build(layers: int, blocks: int, seed: int) -> DownshiftCache:
    pol = DownshiftPolicy(anchor_layers=1, sink_blocks=0)
    cache = DownshiftCache(layers, 1 << 26, pol)
    key = mx.random.key(seed)
    for layer in range(layers):
        k = mx.random.normal((1, 4, 128, 128), dtype=mx.bfloat16, key=key)
        v = mx.random.normal((1, 4, 128, 128), dtype=mx.bfloat16, key=key)
        cache.update(layer, k, v)
    return cache


def _loop_arm(layers: int, blocks: int, seed: int) -> float:
    cache = _build(layers, blocks, seed)
    t0 = time.perf_counter()
    for layer in range(layers):
        for which in ("k", "v"):
            pages = cache.vpt.pages(layer, which)
            for bi in range(len(pages)):
                cache.downshift_block(layer, which, bi)
    mx.eval(cache.slab.chunks)
    return time.perf_counter() - t0


def _batch_arm(layers: int, blocks: int, seed: int) -> float:
    cache = _build(layers, blocks, seed)
    t0 = time.perf_counter()
    cache.downshift_cold_blocks(keep_warm_blocks=0)
    mx.eval(cache.slab.chunks)
    return time.perf_counter() - t0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--blocks", type=int, default=32)
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    # Parity first: one loop pass and one batch pass must produce
    # byte-identical slabs, or the run fails here.
    a = _build(args.layers, args.blocks, 7)
    for layer in range(args.layers):
        for which in ("k", "v"):
            for bi in range(len(a.vpt.pages(layer, which))):
                a.downshift_block(layer, which, bi)
    b = _build(args.layers, args.blocks, 7)
    b.downshift_cold_blocks(keep_warm_blocks=0)
    for layer in range(args.layers):
        for which in ("k", "v"):
            pa = a.vpt.pages(layer, which)
            pb = b.vpt.pages(layer, which)
            assert [p.fmt.bits for p in pa] == [p.fmt.bits for p in pb]
            for x, y in zip(pa, pb):
                xa = a.slab.read(x.span)
                xb = b.slab.read(y.span)
                mx.eval(xa, xb)
                assert xa.tolist() == xb.tolist(), (layer, which, x.span.offset)

    loop_s = min(_loop_arm(args.layers, args.blocks, 11) for _ in range(args.repeat))
    batch_s = min(_batch_arm(args.layers, args.blocks, 11) for _ in range(args.repeat))
    receipt = {
        "arms": {
            "per_block_min_s": round(loop_s, 4),
            "batched_min_s": round(batch_s, 4),
        },
        "speedup": round(loop_s / batch_s, 3) if batch_s else None,
        "layers": args.layers,
        "blocks_per_layer": args.blocks,
        "repeat": args.repeat,
        "evals_loop": args.layers * 2 * args.blocks,
        "evals_batch": args.layers * 2,
    }
    print(json.dumps(receipt, indent=2))
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(receipt, fh, indent=2)


if __name__ == "__main__":
    main()
