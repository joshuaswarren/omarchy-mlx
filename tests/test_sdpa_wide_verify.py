"""Wide verify planner/trace contracts and opt-in Vulkan BF16 word parity."""

import os
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import mlx_provenance
from bench_quantized_sdpa_verify import Cell, checked_trace, expected_grids, fixture, prove_parity, tree_mask

RANGE = 1 << 30


class VerifyPlan(unittest.TestCase):
    def test_short_decode_unchanged_and_wide_verify_dispatch_budget(self):
        short = Cell(4, 1, 257)
        self.assertEqual(expected_grids(short, False, RANGE), expected_grids(short, True, RANGE))
        cell = Cell(8, 64, 2048)
        a, b = (expected_grids(cell, wide, RANGE) for wide in (False, True))
        self.assertEqual(len(a), 16)
        self.assertEqual([entry[1:] for entry in b], [(16, 8, 64), (32, 64, 1)])

    def test_capacity_creates_tail_in_both_passes(self):
        cell = Cell(4, 19, 8193, dim=256)
        grids = expected_grids(cell, True, RANGE)
        self.assertEqual([entry[1:] for entry in grids], [(65, 8, 10), (32, 10, 1), (65, 8, 9), (32, 9, 1)])
        trace = [(ids[0], *xyz) for ids, *xyz in grids]
        self.assertEqual(checked_trace(trace, grids), trace)
        with self.assertRaisesRegex(AssertionError, "unexpected P1/P2"):
            checked_trace(trace[:-1], grids)
        with self.assertRaisesRegex(AssertionError, "unexpected P1/P2"):
            checked_trace([*trace[:-1], (trace[-1][0], 32, 8, 1)], grids)
        with self.assertRaisesRegex(AssertionError, "unexpected P1/P2"):
            checked_trace([trace[1], trace[0], *trace[2:]], grids)

    def test_capacity_growth_without_dispatch_reduction_is_unused(self):
        cell = Cell(8, 15, 8193, dim=256)
        self.assertEqual(expected_grids(cell, False, 30 << 20), expected_grids(cell, True, 30 << 20))

    def test_tree_mask_blocks_sibling_paths(self):
        cell = Cell(4, 9, 129, heads=8, kv_heads=2, mask="heads")
        mask = tree_mask(cell, np.random.default_rng(999))
        prefix = cell.keys - cell.rows
        self.assertTrue(np.isfinite(mask[0, :, 3, :prefix]).all())
        np.testing.assert_array_equal(np.flatnonzero(np.isfinite(mask[0, 0, 3, prefix:])), [0, 1, 3])
        self.assertTrue(np.isneginf(mask[0, -1, 8]).all())
        self.assertTrue(np.isfinite(mask[0, 0, 8, :prefix]).all())


@unittest.skipUnless(os.getenv("MLX_OMARCHY_TEST_WIDE_VERIFY_GPU") == "1", "requires an exact Omarchy Vulkan wheel")
class VulkanBitParity(unittest.TestCase):
    def test_bit_exact_with_verified_grid(self):
        import mlx.core as mx

        prov = mlx_provenance.installed_provenance()
        print(mlx_provenance.provenance_line(prov), flush=True)
        self.assertEqual(prov["verified"], "match")
        mx.set_default_device(mx.gpu)
        limit = int(mx.device_info(mx.gpu)["max_storage_buffer_range"])
        cases = (
            Cell(4, 1, 257, heads=8, kv_heads=2, mask="none", sinks="none"),
            Cell(4, 9, 129, heads=8, kv_heads=2, group=32, mask="heads", sinks="heads"),
            Cell(8, 17, 513, heads=24, kv_heads=8),
            Cell(4, 64, 1025, heads=8, kv_heads=2, dim=256, mask="heads", sinks="none"),
            Cell(8, 23, 1025, heads=16, kv_heads=2, dim=256),
            Cell(4, 19, 8193, dim=256, mask="heads"),
        )
        for cell in cases:
            with self.subTest(cell=cell):
                digest, grids = prove_parity(mx, cell, fixture(mx, cell), limit)
                print(f"wide-verify {cell}: bf16_sha256={digest} grids={grids}", flush=True)


if __name__ == "__main__":
    unittest.main()
