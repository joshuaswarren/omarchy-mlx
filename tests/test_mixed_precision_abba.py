# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Offline contracts for the mixed-precision ABBA harness."""

import importlib.util
import json
import unittest
from pathlib import Path

import numpy as np

SOURCE = Path(__file__).resolve().parents[1] / "scripts/mixed_precision_abba.py"
spec = importlib.util.spec_from_file_location("mixed_precision_abba", SOURCE)
if spec is None or spec.loader is None:
    raise ImportError(f"cannot load {SOURCE}")
mpa = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mpa)


class TestStatistics(unittest.TestCase):
    def test_abba_order_and_bootstrap(self):
        self.assertEqual(
            mpa.leg_plan(2), ["A", "B", "B", "A", "A", "B", "B", "A"])
        ci = mpa.bootstrap_mean_ci([10.0, 11.0, 12.0, 13.0], iterations=500, seed=11)
        self.assertEqual(ci["mean"], 11.5)
        self.assertLessEqual(ci["low"], 11.5)
        self.assertGreaterEqual(ci["high"], 11.5)
        ratio = mpa.bootstrap_ratio_ci([10.0, 10.0], [20.0, 20.0], iterations=100, seed=11)
        self.assertEqual(ratio, {"mean": 2.0, "low": 2.0, "high": 2.0})

    def test_bootstrap_rejects_empty_input(self):
        with self.assertRaises(ValueError):
            mpa.bootstrap_mean_ci([], iterations=100)
        with self.assertRaises(ValueError):
            mpa.bootstrap_ratio_ci([], [1.0], iterations=100)

    def test_bootstrap_rejects_nonpositive_or_nonfinite_rates(self):
        with self.assertRaises(ValueError):
            mpa.bootstrap_mean_ci([0.0, 1.0], iterations=100)
        with self.assertRaises(ValueError):
            mpa.bootstrap_ratio_ci([0.0], [1.0], iterations=100)
        with self.assertRaises(ValueError):
            mpa.bootstrap_ratio_ci([1.0], [float("nan")], iterations=100)


class TestByteLayout(unittest.TestCase):
    def test_expert_plane_and_vector_ranges(self):
        shape = (4, 6, 7, 2)
        start, length = mpa.plane_range(shape, 2, expert=1, row0=2, row1=4)
        self.assertEqual(start, (1 * 6 + 2) * 7 * 2 * 2)
        self.assertEqual(length, 2 * 7 * 2 * 2)
        self.assertEqual(mpa.vector_range((3, 5), 2, 2), (20, 10))
        with self.assertRaises(ValueError):
            mpa.plane_range(shape, 2, expert=4)
        with self.assertRaises(ValueError):
            mpa.vector_range((3, 5), 2, 3)

    def test_affine_layout_is_inferred_from_packed_shapes(self):
        self.assertEqual(
            mpa.infer_affine_layout((256, 512, 192), (256, 512, 32), 2048),
            (3, 64),
        )
        self.assertEqual(
            mpa.infer_affine_layout((256, 2048, 48), (256, 2048, 8), 512),
            (3, 64),
        )
        with self.assertRaises(ValueError):
            mpa.infer_affine_layout((256, 512, 191), (256, 512, 32), 2048)

    def test_array_decoder_preserves_bit_patterns(self):
        arr = mpa.array_from_bytes(bytes([0x80, 0x3F, 0x00, 0xC0]), "BF16", (2,))
        self.assertEqual(arr.dtype, np.uint16)
        self.assertEqual(arr.tolist(), [0x3F80, 0xC000])
        with self.assertRaises(ValueError):
            mpa.array_from_bytes(b"\0", "U16", (2,))


class TestQualityAndFixtureMetadata(unittest.TestCase):
    def test_quality_metrics(self):
        exact = mpa.quality_metrics(np.array([1.0, 2.0]), np.array([1.0, 2.0]))
        self.assertTrue(np.isclose(exact["cosine"], 1.0))
        self.assertEqual(exact["rmse"], 0.0)
        self.assertTrue(exact["argmax_equal"])
        orthogonal = mpa.quality_metrics(np.array([1.0, 0.0]), np.array([0.0, 1.0]))
        self.assertTrue(np.isclose(orthogonal["cosine"], 0.0))
        self.assertFalse(orthogonal["argmax_equal"])
        with self.assertRaises(ValueError):
            mpa.quality_metrics(np.array([np.nan]), np.array([1.0]))
        with self.assertRaises(ValueError):
            mpa.quality_metrics(np.zeros(2), np.zeros(2))

    def test_fixture_array_keys_match_projection_contract(self):
        keys = mpa.fixture_array_keys(["gate_proj"])
        self.assertIn("x_gate_proj", keys)
        self.assertIn("bf16_gate_proj", keys)
        self.assertIn("stq_trellis_gate_proj", keys)
        self.assertEqual(len(keys), 10)

    def test_fixture_metadata_is_pinned_and_json_round_trips(self):
        meta = mpa.fixture_metadata(0, 0, ["gate_proj"], 0)
        encoded = json.loads(json.dumps(meta, sort_keys=True))
        self.assertEqual(encoded, meta)
        self.assertEqual(encoded["bf16"]["revision"], mpa.BF16_REV)
        self.assertEqual(encoded["oq3e"]["revision"], mpa.OQ_REV)
        self.assertEqual(encoded["stq4"]["revision"], mpa.STQ_REV)
        self.assertEqual(encoded["projections"], ["gate_proj"])


if __name__ == "__main__":
    unittest.main()
