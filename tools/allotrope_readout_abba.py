#!/usr/bin/env python3
# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Compare page-at-a-time staging with direct paged dequantization plus SDPA.

Run from the candidate checkout with its wheel and a distinct baseline wheel
installed in separate environments. ALLOTROPE_BEFORE_TREE names the clean
baseline checkout so each leg imports the cache code matching its wheel.
The shared Vulkan driver locks and interleaves both arms, requires raw-bit
output parity, and profiles dispatches outside the timed passes.

    ALLOTROPE_BEFORE_TREE=../baseline python3 tools/allotrope_readout_abba.py ab \
      --before-python BEFORE_PYTHON --before-stamp BEFORE_SHA \
      --after-python AFTER_PYTHON --after-stamp AFTER_SHA --profile --out readout.ndjson
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import bench_vulkan_speedup as suite


def _cache_source(mx):
    stamp = suite.commit_stamp(mx.__version__)
    if not stamp:
        raise RuntimeError("the loaded MLX wheel has no source stamp")
    before = os.environ.get("ALLOTROPE_BEFORE_TREE")
    trees = (ROOT, Path(before).resolve()) if before else (ROOT,)
    for tree in trees:
        head = subprocess.check_output(["git", "-C", str(tree), "rev-parse", "HEAD"], text=True).strip()
        if not head.startswith(stamp):
            continue
        subprocess.run(["git", "-C", str(tree), "diff", "--quiet", "HEAD", "--", "omarchy_mlx/allotrope.py"], check=True)
        sys.path.insert(0, str(tree))
        from omarchy_mlx import allotrope

        if Path(allotrope.__file__).resolve().parent.parent != tree:
            raise RuntimeError("the Allotrope cache import does not match the stamped source tree")
        return allotrope, tree == ROOT
    raise RuntimeError(f"no matching cache source checkout for wheel stamp {stamp}")


def _workload(bits):
    def make(mx, dims):
        mod, candidate = _cache_source(mx)
        tokens, heads = dims["tokens"], dims["kv_heads"]
        dim = 128
        policy = mod.Policy(anchor_layers=0, sink_blocks=1, mid_bits=bits)
        cache = mod.AllotropeCache(1, 2 * heads * tokens * dim * 2, policy)
        k = mx.random.normal((1, heads, tokens, dim), dtype=mx.bfloat16, key=mx.random.key(1))
        v = mx.random.normal(k.shape, dtype=mx.bfloat16, key=mx.random.key(2))
        q = mx.random.normal((1, 2 * heads, 1, dim), dtype=mx.bfloat16, key=mx.random.key(3))
        cache.update(0, k, v)
        suite.evaluate(mx, (*cache.slab.chunks, k, v, q))

        def run():
            keys, values = cache.dense_view(0, coalesce=True) if candidate else cache.dense_view(0)
            output = mx.fast.scaled_dot_product_attention(q, keys, values, scale=dim ** -0.5)
            # Include the two dense views in the raw-bit gate as well as SDPA.
            return tuple(mx.view(a, mx.uint16) for a in (keys, values, output))

        return run

    return {"id": f"allotrope-readout-q{bits}", "op": "paged-readout+scaled_dot_product_attention", "make": make,
            "dims": ("tokens", "kv_heads"), "fixed": {"bits": bits, "group": 64, "head_dim": 128,
                                                       "dtype": "bfloat16", "sink_blocks": 1, "page": 64}}


def main():
    os.environ["MLX_OMARCHY_KV_PAGE_DEQUANT"] = "1"
    suite.TOOL = "tools/allotrope_readout_abba.py"
    suite.ENTRY_SCRIPT = Path(__file__).resolve()
    suite.WORKLOADS = tuple(_workload(bits) for bits in (4, 8))
    suite.FULL = {"tokens": 8195, "kv_heads": 8}
    suite.QUICK = {"tokens": 1027, "kv_heads": 2}
    return suite.main()


if __name__ == "__main__":
    raise SystemExit(main())
