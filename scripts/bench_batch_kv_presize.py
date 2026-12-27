#!/usr/bin/env python3
# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Matched Python ABBA benchmark for nested CacheList & BatchKVCache KV reserve.

Benchmarks the real patched mlx_lm.models.cache (KVCache, BatchKVCache, CacheList)
under Qwen4-35B-A3B full-attention KV geometry:
  - 10 full-attention layers, each CacheList(main KV [Hkv=2, D=256], QSA indexer KV [Hkv=1, D=128]), bf16
  - Prefill chunk size = 256 tokens (matching M5 Max / G17C batch prefill chunking)

Compares:
  A (baseline / MLX_OMARCHY_KV_PRESIZE=0): reserve = 0 (upstream step-by-step concat growth)
  B (patched  / MLX_OMARCHY_KV_PRESIZE=1): pre-sized KVCache / BatchKVCache + pre-sized merge

Asserts bit-exact K/V/offset parity before timing, prints binary provenance, and runs
warmed-up matched ABBA blocks reporting median wall ms, paired speedup, realloc count,
and peak MLX memory.
"""

from __future__ import annotations

import argparse
import gc
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def _print_provenance(mlx_lm_site: str | None) -> dict:
    sys.path.insert(0, str(REPO / "scripts"))
    import mlx.core as mx
    from mlx_provenance import native_provenance, provenance_line

    prov = native_provenance(upstream_cpu=True)
    try:
        line = provenance_line(prov)
    except subprocess.TimeoutExpired:
        files = " ".join(
            f"{Path(f['path']).name}={f['sha256'][:12]}" for f in prov.get("files", [])
        )
        line = f"provenance: verified={prov.get('verified')} dist={prov.get('dist_version')} mx={prov.get('mx_version')} {files}"
    git_rev = subprocess.run(
        ["git", "-C", str(REPO), "rev-parse", "--short=9", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip() or "unknown"
    info = {
        "provenance": line,
        "verified": prov.get("verified"),
        "mlx_version": mx.__version__,
        "device": str(mx.default_device()),
        "repo_commit": git_rev,
        "mlx_lm_site": mlx_lm_site or "ambient",
    }
    print(f"PROVENANCE: {line}")
    print(
        f"ENV: mlx={mx.__version__} device={mx.default_device()} "
        f"commit={git_rev} mlx_lm_site={info['mlx_lm_site']}"
    )
    return info


def _load_cache_classes(mlx_lm_site: str | None):
    if mlx_lm_site:
        sys.path.insert(0, str(Path(mlx_lm_site).resolve()))
    from mlx_lm.models.cache import BatchKVCache, CacheList, KVCache

    return KVCache, BatchKVCache, CacheList


def _count_allocs(prev_caps, caches):
    allocs = 0
    for idx, c in enumerate(caches):
        cap = 0 if c.keys is None else c.keys.shape[2]
        if cap != prev_caps[idx]:
            allocs += 1
            prev_caps[idx] = cap
    return allocs


def _bench_cold_batch(BatchKVCache, CacheList, *, layers: int, batch: int, prompt_len: int, chunk: int, decode: int, reserve: bool):
    import mlx.core as mx

    # Pre-build chunk templates outside the timed region so we time cache ops only.
    k_main_c = mx.full((batch, 2, chunk, 256), 1.25, dtype=mx.bfloat16)
    v_main_c = mx.full((batch, 2, chunk, 256), -0.75, dtype=mx.bfloat16)
    k_idx_c = mx.full((batch, 1, chunk, 128), 0.5, dtype=mx.bfloat16)
    v_idx_c = mx.full((batch, 1, chunk, 128), -0.5, dtype=mx.bfloat16)
    k_main_d = mx.full((batch, 2, 1, 256), 2.0, dtype=mx.bfloat16)
    v_main_d = mx.full((batch, 2, 1, 256), -2.0, dtype=mx.bfloat16)
    k_idx_d = mx.full((batch, 1, 1, 128), 1.0, dtype=mx.bfloat16)
    v_idx_d = mx.full((batch, 1, 1, 128), -1.0, dtype=mx.bfloat16)
    mx.eval(k_main_c, v_main_c, k_idx_c, v_idx_c, k_main_d, v_main_d, k_idx_d, v_idx_d)

    gc.collect()
    mx.clear_cache()
    mx.reset_peak_memory()

    layer_caches = [
        CacheList(BatchKVCache([0] * batch), BatchKVCache([0] * batch))
        for _ in range(layers)
    ]
    leaves = [leaf for cl in layer_caches for leaf in cl.caches]
    if reserve:
        for leaf in leaves:
            leaf.reserve = prompt_len + decode
    prev_caps = [0] * len(leaves)
    allocs = 0

    t0 = time.perf_counter()
    n_chunks = prompt_len // chunk
    for _ in range(n_chunks):
        outs = []
        for cl in layer_caches:
            outs.extend(cl[0].update_and_fetch(k_main_c, v_main_c))
            outs.extend(cl[1].update_and_fetch(k_idx_c, v_idx_c))
        mx.eval(*outs)
        allocs += _count_allocs(prev_caps, leaves)
    t_prefill = time.perf_counter()

    for _ in range(decode):
        outs = []
        for cl in layer_caches:
            outs.extend(cl[0].update_and_fetch(k_main_d, v_main_d))
            outs.extend(cl[1].update_and_fetch(k_idx_d, v_idx_d))
        mx.eval(*outs)
        allocs += _count_allocs(prev_caps, leaves)
    t_end = time.perf_counter()

    peak_mib = mx.get_peak_memory() / (1024 * 1024)
    # Grab first-layer tensors for optional parity check, then drop caches.
    sample = (
        layer_caches[0][0].keys[..., : layer_caches[0][0]._idx, :],
        layer_caches[0][0].values[..., : layer_caches[0][0]._idx, :],
        layer_caches[0][1].keys[..., : layer_caches[0][1]._idx, :],
        layer_caches[0][0].offset.tolist(),
    )
    del layer_caches, leaves
    gc.collect()
    mx.clear_cache()
    return {
        "total_ms": (t_end - t0) * 1000.0,
        "prefill_ms": (t_prefill - t0) * 1000.0,
        "decode_ms": (t_end - t_prefill) * 1000.0,
        "allocs": allocs,
        "peak_mib": peak_mib,
        "sample": sample,
    }


def _build_prefix_sources(KVCache, CacheList, *, layers: int, batch: int, prefix_len: int):
    import mlx.core as mx

    pk_m = mx.full((1, 2, prefix_len, 256), 0.75, dtype=mx.bfloat16)
    pv_m = mx.full((1, 2, prefix_len, 256), -0.25, dtype=mx.bfloat16)
    pk_i = mx.full((1, 1, prefix_len, 128), 0.25, dtype=mx.bfloat16)
    pv_i = mx.full((1, 1, prefix_len, 128), -0.125, dtype=mx.bfloat16)
    mx.eval(pk_m, pv_m, pk_i, pv_i)
    per_layer_sources = []
    for _ in range(layers):
        row = []
        for _ in range(batch):
            cm, ci = KVCache(), KVCache()
            cm.keys, cm.values, cm.offset = pk_m, pv_m, prefix_len
            ci.keys, ci.values, ci.offset = pk_i, pv_i, prefix_len
            row.append(CacheList(cm, ci))
        per_layer_sources.append(row)
    return per_layer_sources


def _bench_prefix_reuse_batch(KVCache, BatchKVCache, CacheList, *, layers: int, batch: int, prefix_len: int, suffix_len: int, chunk: int, decode: int, reserve: bool):
    import mlx.core as mx

    sources = _build_prefix_sources(KVCache, CacheList, layers=layers, batch=batch, prefix_len=prefix_len)
    k_main_c = mx.full((batch, 2, chunk, 256), 1.5, dtype=mx.bfloat16)
    v_main_c = mx.full((batch, 2, chunk, 256), -1.5, dtype=mx.bfloat16)
    k_idx_c = mx.full((batch, 1, chunk, 128), 0.5, dtype=mx.bfloat16)
    v_idx_c = mx.full((batch, 1, chunk, 128), -0.5, dtype=mx.bfloat16)
    k_main_d = mx.full((batch, 2, 1, 256), 2.5, dtype=mx.bfloat16)
    v_main_d = mx.full((batch, 2, 1, 256), -2.5, dtype=mx.bfloat16)
    k_idx_d = mx.full((batch, 1, 1, 128), 1.25, dtype=mx.bfloat16)
    v_idx_d = mx.full((batch, 1, 1, 128), -1.25, dtype=mx.bfloat16)
    mx.eval(k_main_c, v_main_c, k_idx_c, v_idx_c, k_main_d, v_main_d, k_idx_d, v_idx_d)

    for row in sources:
        for cl in row:
            for leaf in cl.caches:
                leaf.reserve = (prefix_len + suffix_len + decode) if reserve else 0

    gc.collect()
    mx.clear_cache()
    mx.reset_peak_memory()

    t0 = time.perf_counter()
    merged = [CacheList.merge(row) for row in sources]
    mx.eval(*[arr for cl in merged for leaf in cl.caches for arr in (leaf.keys, leaf.values)])
    t_merge = time.perf_counter()

    leaves = [leaf for cl in merged for leaf in cl.caches]
    prev_caps = [leaf.keys.shape[2] for leaf in leaves]
    allocs = len(leaves)  # initial merge allocation per leaf

    for _ in range(suffix_len // chunk):
        outs = []
        for cl in merged:
            outs.extend(cl[0].update_and_fetch(k_main_c, v_main_c))
            outs.extend(cl[1].update_and_fetch(k_idx_c, v_idx_c))
        mx.eval(*outs)
        allocs += _count_allocs(prev_caps, leaves)
    t_suffix = time.perf_counter()

    for _ in range(decode):
        outs = []
        for cl in merged:
            outs.extend(cl[0].update_and_fetch(k_main_d, v_main_d))
            outs.extend(cl[1].update_and_fetch(k_idx_d, v_idx_d))
        mx.eval(*outs)
        allocs += _count_allocs(prev_caps, leaves)
    t_end = time.perf_counter()

    peak_mib = mx.get_peak_memory() / (1024 * 1024)
    sample = (
        merged[0][0].keys[..., : merged[0][0]._idx, :],
        merged[0][0].values[..., : merged[0][0]._idx, :],
        merged[0][1].keys[..., : merged[0][1]._idx, :],
        merged[0][0].offset.tolist(),
    )
    del merged, leaves, sources
    gc.collect()
    mx.clear_cache()
    return {
        "total_ms": (t_end - t0) * 1000.0,
        "merge_ms": (t_merge - t0) * 1000.0,
        "suffix_ms": (t_suffix - t_merge) * 1000.0,
        "decode_ms": (t_end - t_suffix) * 1000.0,
        "allocs": allocs,
        "peak_mib": peak_mib,
        "sample": sample,
    }


def _bench_single_cachelist(KVCache, CacheList, *, layers: int, prompt_len: int, chunk: int, decode: int, reserve: bool):
    import mlx.core as mx

    k_main_c = mx.full((1, 2, chunk, 256), 1.25, dtype=mx.bfloat16)
    v_main_c = mx.full((1, 2, chunk, 256), -0.75, dtype=mx.bfloat16)
    k_idx_c = mx.full((1, 1, chunk, 128), 0.5, dtype=mx.bfloat16)
    v_idx_c = mx.full((1, 1, chunk, 128), -0.5, dtype=mx.bfloat16)
    k_main_d = mx.full((1, 2, 1, 256), 2.0, dtype=mx.bfloat16)
    v_main_d = mx.full((1, 2, 1, 256), -2.0, dtype=mx.bfloat16)
    k_idx_d = mx.full((1, 1, 1, 128), 1.0, dtype=mx.bfloat16)
    v_idx_d = mx.full((1, 1, 1, 128), -1.0, dtype=mx.bfloat16)
    mx.eval(k_main_c, v_main_c, k_idx_c, v_idx_c, k_main_d, v_main_d, k_idx_d, v_idx_d)

    gc.collect()
    mx.clear_cache()
    mx.reset_peak_memory()

    layer_caches = [CacheList(KVCache(), KVCache()) for _ in range(layers)]
    leaves = [leaf for cl in layer_caches for leaf in cl.caches]
    if reserve:
        for leaf in leaves:
            leaf.reserve = prompt_len + decode
    prev_caps = [0] * len(leaves)
    allocs = 0

    t0 = time.perf_counter()
    for _ in range(prompt_len // chunk):
        outs = []
        for cl in layer_caches:
            outs.extend(cl[0].update_and_fetch(k_main_c, v_main_c))
            outs.extend(cl[1].update_and_fetch(k_idx_c, v_idx_c))
        mx.eval(*outs)
        allocs += _count_allocs(prev_caps, leaves)
    t_prefill = time.perf_counter()

    for _ in range(decode):
        outs = []
        for cl in layer_caches:
            outs.extend(cl[0].update_and_fetch(k_main_d, v_main_d))
            outs.extend(cl[1].update_and_fetch(k_idx_d, v_idx_d))
        mx.eval(*outs)
        allocs += _count_allocs(prev_caps, leaves)
    t_end = time.perf_counter()

    peak_mib = mx.get_peak_memory() / (1024 * 1024)
    sample = (
        layer_caches[0][0].keys[..., : layer_caches[0][0].offset, :],
        layer_caches[0][0].values[..., : layer_caches[0][0].offset, :],
        layer_caches[0][1].keys[..., : layer_caches[0][1].offset, :],
        layer_caches[0][0].offset,
    )
    del layer_caches, leaves
    gc.collect()
    mx.clear_cache()
    return {
        "total_ms": (t_end - t0) * 1000.0,
        "prefill_ms": (t_prefill - t0) * 1000.0,
        "decode_ms": (t_end - t_prefill) * 1000.0,
        "allocs": allocs,
        "peak_mib": peak_mib,
        "sample": sample,
    }


def _check_parity(name: str, res_a: dict, res_b: dict):
    import mlx.core as mx

    ka, va, ia, off_a = res_a["sample"]
    kb, vb, ib, off_b = res_b["sample"]
    assert off_a == off_b, f"{name}: offset mismatch {off_a} != {off_b}"
    assert mx.array_equal(ka, kb).item(), f"{name}: main K mismatch"
    assert mx.array_equal(va, vb).item(), f"{name}: main V mismatch"
    assert mx.array_equal(ia, ib).item(), f"{name}: indexer K mismatch"


def _run_abba(name: str, fn, blocks: int) -> dict:
    # Parity check + warmup
    wa = fn(False)
    wb = fn(True)
    _check_parity(name, wa, wb)

    a_runs, b_runs = [], []
    for _ in range(blocks):
        a1 = fn(False)
        b1 = fn(True)
        b2 = fn(True)
        a2 = fn(False)
        a_runs.extend([a1, a2])
        b_runs.extend([b1, b2])

    a_med = statistics.median(r["total_ms"] for r in a_runs)
    b_med = statistics.median(r["total_ms"] for r in b_runs)
    a_peak = statistics.median(r["peak_mib"] for r in a_runs)
    b_peak = statistics.median(r["peak_mib"] for r in b_runs)
    a_allocs = a_runs[0]["allocs"]
    b_allocs = b_runs[0]["allocs"]
    speedup = a_med / b_med if b_med > 0 else float("inf")
    peak_delta_pct = ((b_peak - a_peak) / a_peak * 100.0) if a_peak > 0 else 0.0

    summary = {
        "scenario": name,
        "parity": "bit-exact",
        "blocks": blocks,
        "samples_per_side": len(a_runs),
        "a_median_ms": round(a_med, 2),
        "b_median_ms": round(b_med, 2),
        "speedup_x": round(speedup, 2),
        "a_allocs": a_allocs,
        "b_allocs": b_allocs,
        "a_peak_mib": round(a_peak, 1),
        "b_peak_mib": round(b_peak, 1),
        "peak_delta_pct": round(peak_delta_pct, 1),
    }
    if "merge_ms" in a_runs[0]:
        summary["a_merge_ms"] = round(statistics.median(r["merge_ms"] for r in a_runs), 2)
        summary["b_merge_ms"] = round(statistics.median(r["merge_ms"] for r in b_runs), 2)
        summary["a_suffix_ms"] = round(statistics.median(r["suffix_ms"] for r in a_runs), 2)
        summary["b_suffix_ms"] = round(statistics.median(r["suffix_ms"] for r in b_runs), 2)
        summary["a_decode_ms"] = round(statistics.median(r["decode_ms"] for r in a_runs), 2)
        summary["b_decode_ms"] = round(statistics.median(r["decode_ms"] for r in b_runs), 2)
    else:
        summary["a_prefill_ms"] = round(statistics.median(r["prefill_ms"] for r in a_runs), 2)
        summary["b_prefill_ms"] = round(statistics.median(r["prefill_ms"] for r in b_runs), 2)
        summary["a_decode_ms"] = round(statistics.median(r["decode_ms"] for r in a_runs), 2)
        summary["b_decode_ms"] = round(statistics.median(r["decode_ms"] for r in b_runs), 2)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mlx-lm-site", default=None, help="Path to patched site-packages containing mlx_lm")
    parser.add_argument("--blocks", type=int, default=3, help="Number of ABBA blocks per scenario (default: 3)")
    parser.add_argument("--json-out", default=None, help="Optional path to write JSON results")
    args = parser.parse_args()

    import mlx.core as mx

    mx.set_default_device(mx.cpu)
    env_info = _print_provenance(args.mlx_lm_site)
    KVCache, BatchKVCache, CacheList = _load_cache_classes(args.mlx_lm_site)

    scenarios = [
        (
            "cold_4chat_8k_10layers",
            lambda res: _bench_cold_batch(
                BatchKVCache, CacheList, layers=10, batch=4, prompt_len=8192, chunk=256, decode=64, reserve=res
            ),
        ),
        (
            "prefix_reuse_4chat_6k_plus_2k_10layers",
            lambda res: _bench_prefix_reuse_batch(
                KVCache, BatchKVCache, CacheList, layers=10, batch=4, prefix_len=6144, suffix_len=2048, chunk=256, decode=64, reserve=res
            ),
        ),
        (
            "cold_4chat_32k_1layer",
            lambda res: _bench_cold_batch(
                BatchKVCache, CacheList, layers=1, batch=4, prompt_len=32768, chunk=256, decode=64, reserve=res
            ),
        ),
        (
            "single_stream_cachelist_8k_10layers",
            lambda res: _bench_single_cachelist(
                KVCache, CacheList, layers=10, prompt_len=8192, chunk=256, decode=64, reserve=res
            ),
        ),
    ]

    results = []
    print("\nMatched Python ABBA (CPU KV-cache isolation; Qwen4-35B-A3B CacheList geometry, bf16, chunk=256):")
    print(f"{'Scenario':42s} {'A(ms)':>9s} {'B(ms)':>9s} {'Speedup':>8s} {'Allocs A->B':>13s} {'Peak MiB A->B':>18s} {'Peak %':>8s}")
    print("-" * 112)
    for name, fn in scenarios:
        s = _run_abba(name, fn, args.blocks)
        results.append(s)
        print(
            f"{s['scenario']:42s} "
            f"{s['a_median_ms']:9.2f} {s['b_median_ms']:9.2f} "
            f"{s['speedup_x']:7.2f}x "
            f"{s['a_allocs']:5d}->{s['b_allocs']:<5d} "
            f"{s['a_peak_mib']:7.1f}->{s['b_peak_mib']:<7.1f} "
            f"{s['peak_delta_pct']:+7.1f}%"
        )

    if args.json_out:
        Path(args.json_out).write_text(json.dumps({"env": env_info, "results": results}, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
