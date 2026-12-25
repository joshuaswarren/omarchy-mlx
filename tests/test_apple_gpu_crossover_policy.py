# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Offline coverage for the narrow-vs-wide Apple GPU crossover policy."""

import importlib.util
import pathlib
import sys
import unittest

REPO = pathlib.Path(__file__).resolve().parent.parent
_SPEC = (REPO / "overlay" / "python" / "mlx"
         / "_omarchy_apple_gpu_policy.py")
_spec_loader = importlib.util.spec_from_file_location(
    "_omarchy_apple_gpu_policy_under_test", _SPEC)
policy_mod = importlib.util.module_from_spec(_spec_loader)
# Register before exec: dataclass resolution looks the module up in
# sys.modules by name while the class body is still running.
sys.modules[_spec_loader.name] = policy_mod
_spec_loader.loader.exec_module(policy_mod)

G = policy_mod.GpuSpec
classify = policy_mod.classify_gpu
hint = policy_mod.select_dispatch_hint
wired = policy_mod.allow_persistent_wired_residency


class TestRegimeClassification(unittest.TestCase):
    """All four regimes, anchored on real shipped parts."""

    def _regime(self, spec):
        return classify(spec).regime

    def test_apple7_m1_is_static_cliff(self):
        self.assertEqual(policy_mod.REGIME_STATIC_CLIFF,
                         self._regime(G(arch=7, cores=8, memory_gb=16)))
        self.assertEqual(policy_mod.REGIME_STATIC_CLIFF,
                         self._regime(G(arch=7, cores=64, memory_gb=128)))

    def test_apple8_m2_is_static_cliff(self):
        self.assertEqual(policy_mod.REGIME_STATIC_CLIFF,
                         self._regime(G(arch=8, cores=10, memory_gb=24)))

    def test_apple9_m3_is_dynamic_caching(self):
        self.assertEqual(policy_mod.REGIME_DYNAMIC_CACHING,
                         self._regime(G(arch=9, cores=10, memory_gb=24)))

    def test_apple10_narrow_is_nax_narrow(self):
        self.assertEqual(policy_mod.REGIME_NAX_NARROW,
                         self._regime(G(arch=10, cores=10, memory_gb=16)))
        self.assertEqual(policy_mod.REGIME_NAX_NARROW,
                         self._regime(G(arch=10, cores=12, memory_gb=24)))

    def test_apple10_wide_is_nax_wide(self):
        self.assertEqual(policy_mod.REGIME_NAX_WIDE,
                         self._regime(G(arch=10, cores=40, memory_gb=64)))
        self.assertEqual(policy_mod.REGIME_NAX_WIDE,
                         self._regime(G(arch=10, cores=80, memory_gb=256)))

    def test_flags(self):
        p = classify(G(arch=10, cores=40, memory_gb=64))
        self.assertTrue(p.is_wide_gpu)
        self.assertTrue(p.has_dynamic_caching)
        self.assertTrue(p.has_nax)
        p = classify(G(arch=7, cores=8, memory_gb=8))
        self.assertFalse(p.is_wide_gpu)
        self.assertFalse(p.has_dynamic_caching)
        self.assertFalse(p.has_nax)
        p = classify(G(arch=9, cores=10, memory_gb=16))
        self.assertFalse(p.has_nax)
        self.assertTrue(p.has_dynamic_caching)


class TestSignFlipHintSelection(unittest.TestCase):
    """mhc1_mask=6: +2% on M6 12c vs -2.8% on M5 Max 40c."""

    def test_narrow_gets_mask(self):
        p = classify(G(arch=10, cores=12, memory_gb=24))
        self.assertEqual(6, hint(p))

    def test_wide_never_gets_mask(self):
        for cores in (40, 80):
            p = classify(G(arch=10, cores=cores, memory_gb=64))
            self.assertIsNone(hint(p))

    def test_pre_nax_never_gets_mask(self):
        for arch in (7, 8, 9):
            p = classify(G(arch=arch, cores=10, memory_gb=16))
            self.assertIsNone(hint(p))

    def test_unknown_hint_is_none(self):
        p = classify(G(arch=10, cores=12, memory_gb=24))
        self.assertIsNone(hint(p, hint="q4h_wide_spread", value=1))

    def test_custom_mask_value_passes_through(self):
        p = classify(G(arch=11, cores=12, memory_gb=64))
        self.assertEqual(10, hint(p, value=10))


class TestEdgeCoreCounts(unittest.TestCase):
    """Core counts around the wide/narrow crossover."""

    def test_crossover_boundary_is_wide(self):
        self.assertFalse(
            classify(G(arch=10, cores=23, memory_gb=64)).is_wide_gpu)
        self.assertTrue(
            classify(G(arch=10, cores=24, memory_gb=64)).is_wide_gpu)

    def test_regime_tracks_boundary(self):
        self.assertEqual(
            policy_mod.REGIME_NAX_NARROW,
            classify(G(arch=10, cores=23, memory_gb=64)).regime)
        self.assertEqual(
            policy_mod.REGIME_NAX_WIDE,
            classify(G(arch=10, cores=24, memory_gb=64)).regime)

    def test_small_cores_stay_narrow(self):
        for cores in (1, 8, 10, 12, 16, 20):
            p = classify(G(arch=10, cores=cores, memory_gb=16))
            self.assertFalse(p.is_wide_gpu)
            self.assertEqual(policy_mod.REGIME_NAX_NARROW, p.regime)

    def test_huge_ultra_core_counts_are_wide(self):
        self.assertTrue(
            classify(G(arch=10, cores=160, memory_gb=512)).is_wide_gpu)

    def test_wide_is_register_loose_narrow_is_tight(self):
        wide = classify(G(arch=10, cores=40, memory_gb=64))
        narrow = classify(G(arch=10, cores=12, memory_gb=24))
        self.assertFalse(wide.tight_register_budget)
        self.assertTrue(narrow.tight_register_budget)


class TestWiredResidencyGate(unittest.TestCase):
    """>= 36 GB gate against the M4 24 GB cliff."""

    def test_gate_at_36(self):
        self.assertTrue(wired(36.0))

    def test_below_gate(self):
        for gb in (8, 16, 24, 32, 35.9):
            self.assertFalse(wired(gb))

    def test_above_gate(self):
        for gb in (36.1, 48, 64, 96, 256):
            self.assertTrue(wired(gb))

    def test_policy_carries_gate(self):
        self.assertFalse(
            classify(G(arch=10, cores=12, memory_gb=24))
            .wired_residency_allowed)
        self.assertTrue(
            classify(G(arch=10, cores=80, memory_gb=256))
            .wired_residency_allowed)

    def test_gate_is_arch_independent(self):
        self.assertFalse(wired(24.0))
        self.assertTrue(wired(64.0))
        # The gate keys on memory only, not the GPU generation.
        self.assertFalse(
            classify(G(arch=7, cores=8, memory_gb=24))
            .wired_residency_allowed)


class TestInputValidation(unittest.TestCase):
    def test_rejects_bad_inputs(self):
        with self.assertRaises(ValueError):
            classify(G(arch=0, cores=8, memory_gb=16))
        with self.assertRaises(ValueError):
            classify(G(arch=10, cores=0, memory_gb=16))
        with self.assertRaises(ValueError):
            classify(G(arch=10, cores=8, memory_gb=-1))


class TestDetectFallback(unittest.TestCase):
    """detect() without env overrides stays conservative offline."""

    def test_default_is_conservative(self):
        import os
        saved = {k: os.environ.pop(k) for k in (
            "MLX_OMARCHY_GPU_ARCH", "MLX_OMARCHY_GPU_CORES",
            "MLX_OMARCHY_GPU_MEMORY_GB") if k in os.environ}
        try:
            p = policy_mod.detect()
            self.assertEqual(policy_mod.REGIME_STATIC_CLIFF, p.regime)
            self.assertFalse(p.has_nax)
            self.assertIsNone(hint(p))
        finally:
            os.environ.update(saved)

    def test_env_overrides(self):
        import os
        env = {
            "MLX_OMARCHY_GPU_ARCH": "10",
            "MLX_OMARCHY_GPU_CORES": "12",
            "MLX_OMARCHY_GPU_MEMORY_GB": "24",
        }
        saved = {k: os.environ.pop(k) for k in env if k in os.environ}
        os.environ.update(env)
        try:
            p = policy_mod.detect()
            self.assertEqual(policy_mod.REGIME_NAX_NARROW, p.regime)
            self.assertEqual(6, hint(p))
        finally:
            for k in env:
                os.environ.pop(k, None)
            os.environ.update(saved)


if __name__ == "__main__":
    unittest.main()
