#!/usr/bin/env python3
"""Bench: window ring-buffer eviction vs append-all on a sliding-window layer.

Simulates decode on one sliding-window layer: a fixed stream of token
payloads is appended in realistic per-step chunks, and every step performs
one ``dense_view`` (what the attention read costs). The naive baseline is
``omarchy_mlx.allotrope`` behavior - append-all, O(n) retained memory,
O(n) flatten per read. The ring keeps O(W) spans and O(W) per read.

Reports retained bytes (quantized-span model), span alloc/free churn,
ns per update, ns per read, and asserts view parity on a sampled cadence.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from omarchy_mlx.window_ring_kv import (
    HybridWindowCache,
    NaiveWindowCache,
    WindowRingCache,
    kv_block_nbytes,
)

WINDOW = 4096          # Gemma-4 local layer window
N_TOKENS = 65536       # 16 windows of decode
STEP = 4               # tokens per update call (chunked decode)
KV_HEADS, HEAD_DIM, BITS, GROUP = 4, 128, 4, 64


def _tok(i: int) -> bytes:
    return i.to_bytes(8, "little") * (512 // 8)  # ~quantized k+v bytes/token/layer


def run(cache, n_tokens: int):
    upd_ns = read_ns = 0
    reads = 0
    for i in range(0, n_tokens, STEP):
        t0 = time.perf_counter_ns()
        cache.extend(_tok(i + j) for j in range(STEP))
        upd_ns += time.perf_counter_ns() - t0
        t0 = time.perf_counter_ns()
        cache.dense_view()
        read_ns += time.perf_counter_ns() - t0
        reads += 1
    return {
        "upd_ns": upd_ns / (n_tokens // STEP),
        "read_ns": read_ns / reads,
        "retained": cache.retained_tokens,
        "bytes": cache.footprint_bytes(KV_HEADS, HEAD_DIM, bits=BITS, group_size=GROUP),
        "allocs": cache.span_allocs,
        "frees": cache.span_frees,
        "overwrites": cache.overwrites,
    }


def main() -> None:
    print(f"sliding-window layer: W={WINDOW}, stream={N_TOKENS} tokens, "
          f"block payload={kv_block_nbytes(64, KV_HEADS, HEAD_DIM, bits=BITS, group_size=GROUP)} B x2 (K+V)")
    # parity pass: fresh caches fed the same stream, views must agree
    ref_a, ref_b = NaiveWindowCache(WINDOW), WindowRingCache(WINDOW)
    for i in range(0, N_TOKENS, STEP * 64):
        chunk = [_tok(i + j) for j in range(STEP * 64)]
        ref_a.extend(chunk)
        ref_b.extend(chunk)
        assert ref_a.dense_view() == ref_b.dense_view(), f"PARITY FAIL at {i}"
    print("parity: naive vs ring identical on sampled cadence + final view")

    naive = NaiveWindowCache(WINDOW)
    ring = WindowRingCache(WINDOW)
    naive_stats = run(naive, N_TOKENS)
    ring_stats = run(ring, N_TOKENS)
    assert ring.dense_view() == naive.dense_view(), "PARITY FAIL (final)"

    # scaling probe: naive read cost tracks stream length; ring stays O(W)
    n_short = NaiveWindowCache(WINDOW)
    r_short = WindowRingCache(WINDOW)
    s_naive = run(n_short, N_TOKENS // 4)
    s_ring = run(r_short, N_TOKENS // 4)

    print(f"\n{'impl':<10}{'ns/update':>12}{'ns/read':>12}{'tokens held':>13}{'bytes held':>14}"
          f"{'allocs':>8}{'frees':>7}{'ovrwts':>8}")
    for name, s in (("naive", naive_stats), ("ring", ring_stats)):
        print(f"{name:<10}{s['upd_ns']:>12,.0f}{s['read_ns']:>12,.0f}{s['retained']:>13,}"
              f"{s['bytes']:>14,}{s['allocs']:>8,}{s['frees']:>7,}{s['overwrites']:>8,}")
    print(f"\nread speedup      : {naive_stats['read_ns'] / ring_stats['read_ns']:,.1f}x")
    print(f"memory reduction  : {naive_stats['bytes'] / max(ring_stats['bytes'], 1):,.1f}x "
          f"({naive_stats['bytes']:,} -> {ring_stats['bytes']:,} bytes)")
    print(f"span churn        : {naive_stats['allocs']:,} allocs -> {ring_stats['allocs']} allocs, "
          f"{ring_stats['frees']} frees")
    print(f"read scaling      : 16k tokens naive {s_naive['read_ns']:,.0f} ns vs 64k {naive_stats['read_ns']:,.0f} ns "
          f"({naive_stats['read_ns'] / s_naive['read_ns']:.1f}x growth); "
          f"ring {s_ring['read_ns']:,.0f} -> {ring_stats['read_ns']:,.0f} ns (flat, O(W))")

    # hybrid footprint: 30 layers, 24 sliding-window (Gemma-4-ish 4:1)
    hyb = HybridWindowCache(30, sw_layers=[l for l in range(30) if l % 5 != 4], window_tokens=WINDOW)
    for i in range(0, N_TOKENS, STEP):
        for l in range(30):
            hyb.update(l, [_tok(i + j) for j in range(STEP)])
    naive_total = naive_stats["bytes"] * 24
    hyb_stats = hyb.span_stats()
    print(f"\nhybrid 30L (24 SW): {hyb.footprint_bytes(KV_HEADS, HEAD_DIM, bits=BITS, group_size=GROUP):,} bytes "
          f"vs naive 24xSW {naive_total:,} bytes "
          f"({naive_total / max(hyb.footprint_bytes(KV_HEADS, HEAD_DIM, bits=BITS, group_size=GROUP), 1):,.1f}x), "
          f"stats={hyb_stats}")


if __name__ == "__main__":
    main()
