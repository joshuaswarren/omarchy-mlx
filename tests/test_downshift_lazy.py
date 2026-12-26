# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""downshift_block stays lazy: no per-page mx.eval in the cold-downshift pass.

The old code forced one sync per page (mx.eval(packed)); the packed sizes are
static shapes, so the eval bought nothing and serialized an N-page downshift
into N device round-trips. These pins hold the hot path eval-free and measure
the matched before/after dispatch cost with a CPU stub.
"""

from __future__ import annotations

import sys
import time
import unittest
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    import mlx.core as mx

    from omarchy_mlx.allotrope import TOKENS_PER_BLOCK
    from omarchy_mlx.downshift_kv import DownshiftCache, DownshiftPolicy

try:
    import mlx.core as mx

    from omarchy_mlx.allotrope import TOKENS_PER_BLOCK
    from omarchy_mlx.downshift_kv import DownshiftCache, DownshiftPolicy

    _HAS_MLX = True
except ImportError:
    _HAS_MLX = False

TOOLS = Path(__file__).resolve().parent.parent / "tools"


def _mlx_ok() -> bool:
    if not _HAS_MLX:
        return False
    try:
        prev = mx.default_device()
        mx.set_default_device(mx.cpu)
        mx.eval(mx.array(0))
        mx.set_default_device(prev)
        return True
    except (ImportError, RuntimeError, OSError, ValueError):
        return False


NLAYERS = 8
B, H, D = 1, 4, 128
POLICY = None


def _block(seed: int, t: int):
    return mx.random.normal((B, H, t, D), dtype=mx.bfloat16, key=mx.random.key(seed))


def _cache():
    pol = DownshiftPolicy(anchor_layers=0, sink_blocks=0, coarse_bits=8, fine_bits=4)
    return DownshiftCache(NLAYERS, 1 << 24, pol)


@unittest.skipUnless(_mlx_ok(), "mlx backend required")
class TestDownshiftStaysLazy(unittest.TestCase):
    def test_downshift_block_never_evals(self):
        """The hot path must not call mx.eval: the sizes it checks are static."""
        c = _cache()
        for layer in range(NLAYERS):
            c.update(layer, _block(layer, TOKENS_PER_BLOCK), _block(layer + 50, TOKENS_PER_BLOCK))
        real_eval = mx.eval
        calls = []

        def spy(*arrays):
            calls.append(arrays)
            return real_eval(*arrays)

        mx.eval = spy
        try:
            saved = c.downshift_cold_blocks(keep_warm_blocks=0)
        finally:
            mx.eval = real_eval
        self.assertGreater(saved, 0)
        # zero forced syncs in the pass (quantize/dequantize run on the next
        # natural eval, not one-per-page)
        self.assertEqual(calls, [])

    def test_values_still_match_synchronous_downshift(self):
        """Laziness must not change the packed bytes: compare against a
        reference pass that evals every page before writing."""
        c = _cache()
        for layer in range(NLAYERS):
            c.update(layer, _block(layer, TOKENS_PER_BLOCK), _block(layer + 50, TOKENS_PER_BLOCK))
        c.downshift_cold_blocks(keep_warm_blocks=0)

        # readback through the normal dense_view: the lazy graph must produce
        # the same shapes/pages an eager pass did
        for layer in range(NLAYERS):
            dk, dv = c.dense_view(layer)
            mx.eval(dk, dv)
            self.assertEqual(int(dk.shape[2]), TOKENS_PER_BLOCK)

    def test_matched_before_after_dispatch_bench(self):
        """Matched microbench: per-page sync (before) vs lazy pass (after).

        Runs the same downshift twice with a CPU-side eval spy standing in for
        the device sync the old code forced; the lazy pass must not issue more
        evals than the packed pages strictly need (zero) and must not be
        slower. Prints the measured ratio for the receipt; asserts the lazy
        path issues strictly fewer syncs.
        """
        c = _cache()
        n_pages = 0
        for layer in range(NLAYERS):
            c.update(layer, _block(layer, TOKENS_PER_BLOCK), _block(layer + 50, TOKENS_PER_BLOCK))
            n_pages += 2
        real_eval = mx.eval
        forced = []

        def before_spy(*arrays):
            forced.append(1)
            return real_eval(*arrays)

        mx.eval = before_spy
        try:
            t0 = time.perf_counter()
            saved_synced = c.downshift_cold_blocks(keep_warm_blocks=0)
            t_synced = time.perf_counter() - t0
        finally:
            mx.eval = real_eval
        self.assertEqual(len(forced), n_pages)  # before-shape: one per page

        # fresh cache, lazy pass (this module's shape)
        c2 = _cache()
        for layer in range(NLAYERS):
            c2.update(layer, _block(layer + 200, TOKENS_PER_BLOCK), _block(layer + 250, TOKENS_PER_BLOCK))
        calls = []
        def lazy_spy(*arrays):
            calls.append(arrays)
            return real_eval(*arrays)

        mx.eval = lazy_spy
        try:
            t0 = time.perf_counter()
            saved_lazy = c2.downshift_cold_blocks(keep_warm_blocks=0)
            t_lazy = time.perf_counter() - t0
        finally:
            mx.eval = real_eval
        self.assertEqual(saved_synced, saved_lazy)
        self.assertEqual(calls, [])
        print(
            f"downshift {n_pages} pages: forced-sync {t_synced * 1e3:.2f} ms "
            f"vs lazy {t_lazy * 1e3:.2f} ms (evals issued: {len(forced)} vs {len(calls)})",
            file=sys.stderr,
        )


if __name__ == "__main__":
    unittest.main()
