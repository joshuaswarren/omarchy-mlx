#!/usr/bin/env python3
"""Matched ABBA benchmark: batched vs per-block KV cold downshift.

Builds exactly --blocks full coarse pages per layer for each K and V. Ingest
and its materialization are outside the timer. The timed arm includes the
retier and evaluation of the resulting slab writes. Parity is checked on both
arms before timing (and serves as a warmup).

    python -m scripts.bench_downshift_batch --blocks 64 --layers 8

The receipt includes arm medians, median paired ABBA speedup, and all legs.
Eval counts describe the blocking evals inside the retier, not fixture ingest
or the shared final eval of writes. Anchor/sink pages are disabled so every
page in this synthetic workload exercises the same cold retier.
"""

from __future__ import annotations

import argparse
import json
import time
from statistics import median

import mlx.core as mx

from omarchy_mlx.allotrope import TOKENS_PER_BLOCK, Slab
from omarchy_mlx.downshift_kv import (
    DownshiftCache, DownshiftPolicy, _pages_per_batch, packed_span_nbytes,
)

BATCH_DENSE_BYTES = 8 << 20


def _build(layers: int, blocks: int, seed: int) -> DownshiftCache:
    policy = DownshiftPolicy(anchor_layers=0, sink_blocks=0)
    block_shape = (1, 4, TOKENS_PER_BLOCK, 128)
    page_bytes = max(
        packed_span_nbytes(block_shape, mx.bfloat16, bits)
        for bits in (policy.coarse_bits, policy.fine_bits)
    )
    # The slab does not let pages cross chunk boundaries.
    chunks, rest = divmod(layers * 2 * blocks, Slab.CHUNK // page_bytes)
    cache = DownshiftCache(layers, chunks * Slab.CHUNK + rest * page_bytes, policy)
    shape = (1, 4, blocks * cache.tokens_per_block, 128)
    for layer in range(layers):
        k = mx.random.normal(shape, dtype=mx.bfloat16, key=mx.random.key(seed + 2 * layer))
        v = mx.random.normal(shape, dtype=mx.bfloat16, key=mx.random.key(seed + 2 * layer + 1))
        cache.update(layer, k, v)
    mx.eval(cache.slab.chunks)
    return cache


def _loop(cache: DownshiftCache) -> int:
    return sum(
        cache.downshift_block(layer, which, bi)
        for (layer, which), pages in cache.vpt.all_pages()
        for bi in range(len(pages))
    )


def _batch(cache: DownshiftCache) -> int:
    return cache.downshift_cold_blocks(keep_warm_blocks=0, batch_dense_bytes=BATCH_DENSE_BYTES)


def _check_parity(layers: int, blocks: int) -> tuple[int, int]:
    a = _build(layers, blocks, 7)
    b = _build(layers, blocks, 7)
    per_table = [len(pages) for _, pages in a.vpt.all_pages()]
    if per_table != [blocks] * (layers * 2):
        raise RuntimeError(f"expected {blocks} stored blocks per K/V; got {per_table}")
    if _loop(a) != _batch(b):
        raise RuntimeError("downshift saved-byte counts differ")
    mx.eval(a.slab.chunks, b.slab.chunks)
    for (key, ap), (other_key, bp) in zip(a.vpt.all_pages(), b.vpt.all_pages(), strict=True):
        if key != other_key or ap != bp:
            raise RuntimeError(f"downshift page metadata differs at {key}")
        for page in ap:
            if not mx.array_equal(a.slab.read(page.span), b.slab.read(page.span)).item():
                raise RuntimeError(f"downshift bytes differ at {key}, offset {page.span.offset}")
    size = _pages_per_batch(a.vpt.pages(0, "k")[0], BATCH_DENSE_BYTES)
    return sum(per_table), len(per_table) * ((blocks + size - 1) // size)


def _time_arm(arm, layers: int, blocks: int, seed: int) -> float:
    cache = _build(layers, blocks, seed)
    start = time.perf_counter()
    arm(cache)
    mx.eval(cache.slab.chunks)
    return time.perf_counter() - start


def _measure_abba(layers: int, blocks: int, repeat: int) -> list[dict]:
    rows = []
    order = (_loop, _batch, _batch, _loop)
    for cycle in range(repeat):
        seed = 11 + cycle
        a1, b1, b2, a2 = (_time_arm(arm, layers, blocks, seed) for arm in order)
        rows.append({"seed": seed, "per_block_s": [a1, a2], "batched_s": [b1, b2]})
    return rows


def _summarize(rows: list[dict]) -> dict:
    return {
        "arms": {
            "per_block_median_s": median(v for row in rows for v in row["per_block_s"]),
            "batched_median_s": median(v for row in rows for v in row["batched_s"]),
        },
        "speedup": median(sum(row["per_block_s"]) / sum(row["batched_s"]) for row in rows),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--blocks", type=int, default=32)
    ap.add_argument("--repeat", type=int, default=5, help="number of matched ABBA cycles")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if min(args.layers, args.blocks, args.repeat) < 1:
        ap.error("--layers, --blocks and --repeat must all be positive")

    evals_loop, evals_batch = _check_parity(args.layers, args.blocks)
    rows = _measure_abba(args.layers, args.blocks, args.repeat)
    receipt = {
        **_summarize(rows),
        "device": str(mx.default_device()),
        "mlx_version": mx.__version__,
        "layers": args.layers,
        "blocks_per_layer": args.blocks,
        "tokens_per_block": TOKENS_PER_BLOCK,
        "batch_dense_bytes": BATCH_DENSE_BYTES,
        "repeat": args.repeat,
        "evals_loop": evals_loop,
        "evals_batch": evals_batch,
        "byte_parity": True,
        "abba": rows,
    }
    print(json.dumps(receipt, indent=2))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(receipt, fh, indent=2)
            fh.write("\n")


if __name__ == "__main__":
    main()
