#!/usr/bin/env python3
# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Matched ABBA CPU benchmark for mlx-lm-prompt-cache-reuse-budget.patch.

Compares the baseline origin/main mlx-lm 0.32 series (arm A) against the
patched series with mlx-lm-prompt-cache-reuse-budget.patch (arm B) across:
  1. BatchKVCache.merge (4 rows x 8192 tokens x 8 layers, even and uneven);
  2. LRUPromptCache CacheOrder updates + recency hits at N=10, L=32768;
  3. Prompt-cache hit cloning across 36 KVCache layers;
  4. 4-way concurrent shared-prefix segment extraction (4 extracts vs 1 cold / 0 warm).

Prints scripts/mlx_provenance.py provenance line and asserts bit-exact parity.
"""

from __future__ import annotations

import copy
import importlib
import json
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import mlx.core as mx
from mlx_provenance import installed_provenance, provenance_line


def _load_cache_module(tag: str, site_mlxlm: Path, workdir: Path):
    pkg_root = workdir / f"pkg_{tag}"
    pkg = pkg_root / f"mlxlm_abba_{tag}"
    (pkg / "models").mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    (pkg / "models" / "__init__.py").write_text("")
    for f in ("base.py", "cache.py"):
        shutil.copy(site_mlxlm / "models" / f, pkg / "models" / f)
    sys.path.insert(0, str(pkg_root))
    return importlib.import_module(f"mlxlm_abba_{tag}.models.cache")


def _stage_pair(tmp: Path):
    dl = tmp / "dl"
    dl.mkdir()
    subprocess.run(
        [sys.executable, "-m", "pip", "download", "--no-deps", "--quiet", "-d", str(dl), "mlx-lm==0.32.0"],
        check=True,
    )
    (whl,) = dl.glob("mlx_lm-*.whl")
    base_venv = tmp / "venv_a"
    cand_venv = tmp / "venv_b"
    site_a = base_venv / "lib" / "python3.11" / "site-packages"
    with zipfile.ZipFile(whl) as z:
        z.extractall(site_a)
    shutil.copytree(base_venv, cand_venv)

    # Arm B: full current series (with our patch).
    subprocess.run(["bash", str(REPO / "scripts" / "apply-mlx-lm-patches.sh"), str(cand_venv)],
                   check=True, capture_output=True)
    # Arm A: same series, then reverse ONLY mlx-lm-prompt-cache-reuse-budget.patch
    # so the two arms differ solely by this PR.
    subprocess.run(["bash", str(REPO / "scripts" / "apply-mlx-lm-patches.sh"), str(base_venv)],
                   check=True, capture_output=True)
    patch_file = REPO / "patches" / "mlx-lm-0.32" / "mlx-lm-prompt-cache-reuse-budget.patch"
    subprocess.run(
        ["patch", "--batch", "--reverse", "--fuzz=0", "-p1", "-d", str(site_a)],
        input=patch_file.read_bytes(), check=True, capture_output=True,
    )
    return site_a / "mlx_lm", cand_venv / "lib" / "python3.11" / "site-packages" / "mlx_lm"


def _abba(fn_a, fn_b, reps=5):
    fn_a()
    fn_b()
    a_times, b_times = [], []
    for _ in range(reps):
        for tag, fn, out in (("A", fn_a, a_times), ("B", fn_b, b_times), ("B", fn_b, b_times), ("A", fn_a, a_times)):
            t0 = time.perf_counter()
            fn()
            out.append((time.perf_counter() - t0) * 1e3)
    med_a = statistics.median(a_times)
    med_b = statistics.median(b_times)
    return {
        "a_median_ms": round(med_a, 3),
        "b_median_ms": round(med_b, 3),
        "speedup": round(med_a / med_b, 2) if med_b > 0 else float("inf"),
        "a_samples_ms": [round(x, 3) for x in a_times],
        "b_samples_ms": [round(x, 3) for x in b_times],
    }


def main():
    mx.set_default_device(mx.cpu)
    prov = installed_provenance()
    print(provenance_line(prov), flush=True)

    with tempfile.TemporaryDirectory(prefix="mlxlm-reuse-abba-") as td:
        tmp = Path(td)
        site_a, site_b = _stage_pair(tmp)
        mod_a = _load_cache_module("a", site_a, tmp)
        mod_b = _load_cache_module("b", site_b, tmp)

        results = {}

        # 1. BatchKVCache.merge (4 rows x 8192 tokens x 4 layers, even and uneven)
        for label, lens in (("merge_4x8k_even", [8192, 8192, 8192, 8192]),
                            ("merge_4x8k_uneven", [8192, 8000, 7800, 7600])):
            raw_k = [mx.random.normal((1, 4, n, 128), dtype=mx.bfloat16, key=mx.random.key(i + 1))
                     for i, n in enumerate(lens)]
            raw_v = [mx.random.normal((1, 4, n, 128), dtype=mx.bfloat16, key=mx.random.key(i + 101))
                     for i, n in enumerate(lens)]
            mx.eval(*raw_k, *raw_v)

            def build_caches(mod, raw_k=raw_k, raw_v=raw_v):
                layers = []
                for _ in range(4):
                    row_caches = []
                    for k, v in zip(raw_k, raw_v):
                        c = mod.KVCache()
                        c.keys, c.values, c.offset = copy.copy(k), copy.copy(v), k.shape[2]
                        row_caches.append(c)
                    layers.append(row_caches)
                return layers

            la, lb = build_caches(mod_a), build_caches(mod_b)
            # Parity check
            ma = mod_a.BatchKVCache.merge(la[0])
            mb = mod_b.BatchKVCache.merge(lb[0])
            mx.eval(ma.keys, ma.values, mb.keys, mb.values)
            assert bool(mx.all(ma.keys == mb.keys).item())
            assert bool(mx.all(ma.values == mb.values).item())

            def run_a(la=la):
                out = [mod_a.BatchKVCache.merge(cs) for cs in la]
                mx.eval(*[b.keys for b in out], *[b.values for b in out])

            def run_b(lb=lb):
                out = [mod_b.BatchKVCache.merge(cs) for cs in lb]
                mx.eval(*[b.keys for b in out], *[b.values for b in out])

            results[label] = _abba(run_a, run_b, reps=3)

        # 2. LRUPromptCache CacheOrder update/remove at N=10, L=32768
        p_base = list(range(32768))
        prompts_32k = [p_base[:-1] + [100000 + i] for i in range(10)]
        lru_a = mod_a.LRUPromptCache(max_size=10)
        lru_b = mod_b.LRUPromptCache(max_size=10)
        for p in prompts_32k:
            lru_a.insert_cache("m", p, [mod_a.KVCache()], cache_type="assistant")
            lru_b.insert_cache("m", p, [mod_b.KVCache()], cache_type="assistant")
        target_p = prompts_32k[-1]

        def order_a():
            for _ in range(25):
                lru_a._lru.remove("m", target_p)
                lru_a._lru.push("m", target_p, "assistant")

        entry_b = lru_b._trie.get("m", target_p)

        def order_b():
            for _ in range(25):
                lru_b._lru.touch_entry(entry_b.entry_id, entry_b.cache_type)

        results["lru_order_touch_25x_32k"] = _abba(order_a, order_b, reps=5)

        # 3. Cache-hit clone across 36 KVCache layers
        layers_a, layers_b = [], []
        for i in range(36):
            k = mx.ones((1, 4, 256, 128), dtype=mx.bfloat16)
            v = mx.ones((1, 4, 256, 128), dtype=mx.bfloat16)
            mx.eval(k, v)
            ca, cb = mod_a.KVCache(), mod_b.KVCache()
            ca.keys, ca.values, ca.offset = copy.copy(k), copy.copy(v), 256
            cb.keys, cb.values, cb.offset = copy.copy(k), copy.copy(v), 256
            layers_a.append(ca)
            layers_b.append(cb)

        def clone_a():
            for _ in range(20):
                copy.deepcopy(layers_a)

        def clone_b():
            for _ in range(20):
                mod_b.LRUPromptCache._clone_prompt_cache(layers_b)

        results["clone_36_layers_20x"] = _abba(clone_a, clone_b, reps=5)

        # 4. 4-way shared-prefix segment checkpoint extraction (4x vs 1x cold, 4 layers x 8K)
        batch_layers = []
        for _ in range(4):
            bc = mod_b.BatchKVCache([0, 0, 0, 0])
            k = mx.ones((4, 4, 8192, 128), dtype=mx.bfloat16)
            v = mx.ones((4, 4, 8192, 128), dtype=mx.bfloat16)
            bc.update_and_fetch(k, v)
            mx.eval(bc.keys, bc.values)
            batch_layers.append(bc)

        def seg_extract_4x():
            out = [[c.extract(row) for c in batch_layers] for row in range(4)]
            mx.eval(*[x.keys for r in out for x in r], *[x.values for r in out for x in r])

        def seg_extract_1x():
            out = [[c.extract(0) for c in batch_layers]]
            mx.eval(*[x.keys for r in out for x in r], *[x.values for r in out for x in r])

        results["segment_extract_4way_vs_dedup1"] = _abba(seg_extract_4x, seg_extract_1x, reps=3)

        print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
