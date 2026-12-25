# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Offline coverage for the narrow-vs-wide Apple GPU crossover policy.

Family vocabulary matches ``_omarchy_tile_block_policy``: Apple7..Apple10
for M1..M4, NAX parts (M5/M6) report arch=10 with nax=True.
"""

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

# Real shipped parts in the shared family vocabulary.
M1 = G(arch=7, cores=8, memory_gb=16)
M2 = G(arch=8, cores=10, memory_gb=24)
M3 = G(arch=9, cores=10, memory_gb=24)
M4 = G(arch=10, cores=10, memory_gb=24)          # arch 10 without nax
M5 = G(arch=10, nax=True, cores=10, memory_gb=16)
M6_12C = G(arch=10, nax=True, cores=12, memory_gb=24)
M5_MAX_40C = G(arch=10, nax=True, cores=40, memory_gb=64)
M5_ULTRA_80C = G(arch=10, nax=True, cores=80, memory_gb=256)


class TestRegimeClassification(unittest.TestCase):
    """All four regimes, anchored on real shipped parts."""

    def _regime(self, spec):
        return classify(spec).regime

    def test_apple7_m1_is_static_cliff(self):
        self.assertEqual(policy_mod.REGIME_STATIC_CLIFF, self._regime(M1))
        self.assertEqual(
            policy_mod.REGIME_STATIC_CLIFF,
            self._regime(G(arch=7, cores=64, memory_gb=128)))

    def test_apple8_m2_is_static_cliff(self):
        self.assertEqual(policy_mod.REGIME_STATIC_CLIFF, self._regime(M2))

    def test_apple9_m3_is_dynamic_caching(self):
        self.assertEqual(
            policy_mod.REGIME_DYNAMIC_CACHING, self._regime(M3))

    def test_arch10_without_nax_is_m4_dynamic_caching(self):
        """The #2806 trap: arch 10 alone must never look like NAX."""
        p = classify(M4)
        self.assertEqual(policy_mod.REGIME_DYNAMIC_CACHING, p.regime)
        self.assertFalse(p.has_nax)
        self.assertFalse(p.is_wide_gpu)

    def test_nax_parts_are_narrow_or_wide(self):
        self.assertEqual(policy_mod.REGIME_NAX_NARROW, self._regime(M5))
        self.assertEqual(policy_mod.REGIME_NAX_NARROW, self._regime(M6_12C))
        self.assertEqual(policy_mod.REGIME_NAX_WIDE, self._regime(M5_MAX_40C))
        self.assertEqual(policy_mod.REGIME_NAX_WIDE,
                         self._regime(M5_ULTRA_80C))

    def test_flags(self):
        p = classify(M5_MAX_40C)
        self.assertTrue(p.is_wide_gpu)
        self.assertTrue(p.has_dynamic_caching)
        self.assertTrue(p.has_nax)
        p = classify(M1)
        self.assertFalse(p.is_wide_gpu)
        self.assertFalse(p.has_dynamic_caching)
        self.assertFalse(p.has_nax)
        p = classify(M3)
        self.assertFalse(p.has_nax)
        self.assertTrue(p.has_dynamic_caching)
        # The policy carries the inputs the hint gate needs.
        self.assertEqual(10, classify(M6_12C).arch)
        self.assertEqual(12, classify(M6_12C).cores)


class TestFamilyVocabularyValidation(unittest.TestCase):
    """NAX is an explicit input; the vocabulary bounds are enforced."""

    def test_nax_required_to_explicit(self):
        # GpuSpec defaults nax=False, matching _omarchy_tile_block_policy.
        self.assertFalse(G(arch=10, cores=10, memory_gb=24).nax)

    def test_nax_below_apple10_rejected(self):
        for arch in (7, 8, 9):
            with self.assertRaises(ValueError):
                classify(G(arch=arch, nax=True, cores=10, memory_gb=16))

    def test_beyond_family_requires_nax(self):
        with self.assertRaises(ValueError):
            classify(G(arch=11, cores=10, memory_gb=16))
        p = classify(G(arch=11, nax=True, cores=12, memory_gb=64))
        self.assertEqual(policy_mod.REGIME_NAX_NARROW, p.regime)

    def test_rejects_sub_m1_arch(self):
        with self.assertRaises(ValueError):
            classify(G(arch=3, cores=8, memory_gb=16))
        with self.assertRaises(ValueError):
            classify(G(arch=0, cores=8, memory_gb=16))

    def test_rejects_non_integer_arch_and_cores(self):
        with self.assertRaises(ValueError):
            classify(G(arch=10.5, cores=8, memory_gb=16))
        with self.assertRaises(ValueError):
            classify(G(arch=10, cores=2.5, memory_gb=16))
        with self.assertRaises(ValueError):
            classify(G(arch=10, cores=0, memory_gb=16))

    def test_rejects_bad_memory_and_nax(self):
        with self.assertRaises(ValueError):
            classify(G(arch=10, cores=8, memory_gb=-1))
        with self.assertRaises(ValueError):
            classify(G(arch=10, cores=8, memory_gb="48GB"))
        with self.assertRaises(ValueError):
            classify(G(arch=10, nax="yes", cores=8, memory_gb=16))

    def test_rejects_bool_inputs(self):
        with self.assertRaises(ValueError):
            classify(G(arch=True, cores=8, memory_gb=16))
        with self.assertRaises(ValueError):
            classify(G(arch=10, cores=True, memory_gb=16))
        with self.assertRaises(ValueError):
            classify(G(arch=10, cores=8, memory_gb=True))


class TestSignFlipHintSelection(unittest.TestCase):
    """mhc1_mask=6: measured at +2% (M6 12c) and -2.8% (M5 Max 40c).

    Only the measured narrow point selects the mask; everything else is
    unmeasured and returns None.
    """

    def test_measured_point_gets_mask(self):
        self.assertEqual(6, hint(classify(M6_12C)))

    def test_other_narrow_core_counts_are_unmeasured(self):
        for cores in (8, 10, 16, 20, 23):
            spec = G(arch=10, nax=True, cores=cores, memory_gb=24)
            self.assertIsNone(hint(classify(spec)), cores)

    def test_wide_never_gets_mask(self):
        self.assertIsNone(hint(classify(M5_MAX_40C)))
        self.assertIsNone(hint(classify(M5_ULTRA_80C)))

    def test_m4_and_pre_nax_never_gets_mask(self):
        self.assertIsNone(hint(classify(M4)))
        for spec in (M1, M2, M3):
            self.assertIsNone(hint(classify(spec)))

    def test_successor_generation_is_unmeasured(self):
        spec = G(arch=11, nax=True, cores=12, memory_gb=64)
        self.assertIsNone(hint(classify(spec)))

    def test_custom_mask_value_passes_through_at_measured_point(self):
        self.assertEqual(10, hint(classify(M6_12C), value=10))
        self.assertIsNone(hint(classify(M5_MAX_40C), value=10))

    def test_unknown_hint_is_none(self):
        self.assertIsNone(hint(classify(M6_12C), hint="q4h_wide_spread",
                               value=1))


class TestEdgeCoreCounts(unittest.TestCase):
    """Core counts around the wide/narrow crossover."""

    def test_crossover_boundary_is_wide(self):
        self.assertFalse(
            classify(G(arch=10, nax=True, cores=23, memory_gb=64))
            .is_wide_gpu)
        self.assertTrue(
            classify(G(arch=10, nax=True, cores=24, memory_gb=64))
            .is_wide_gpu)

    def test_regime_tracks_boundary(self):
        self.assertEqual(
            policy_mod.REGIME_NAX_NARROW,
            classify(G(arch=10, nax=True, cores=23, memory_gb=64)).regime)
        self.assertEqual(
            policy_mod.REGIME_NAX_WIDE,
            classify(G(arch=10, nax=True, cores=24, memory_gb=64)).regime)

    def test_small_cores_stay_narrow(self):
        for cores in (1, 8, 10, 12, 16, 20):
            spec = G(arch=10, nax=True, cores=cores, memory_gb=16)
            p = classify(spec)
            self.assertFalse(p.is_wide_gpu)
            self.assertEqual(policy_mod.REGIME_NAX_NARROW, p.regime)

    def test_huge_ultra_core_counts_are_wide(self):
        self.assertTrue(
            classify(G(arch=10, nax=True, cores=160, memory_gb=512))
            .is_wide_gpu)

    def test_wide_is_register_loose_narrow_is_tight(self):
        self.assertFalse(classify(M5_MAX_40C).tight_register_budget)
        self.assertTrue(classify(M6_12C).tight_register_budget)


class TestWiredResidencyGate(unittest.TestCase):
    """>= 36 GB installed-capacity gate against the M4 24 GB cliff."""

    def test_gate_at_36(self):
        self.assertTrue(wired(36.0))

    def test_below_gate(self):
        for gb in (8, 16, 24, 32, 35.9):
            self.assertFalse(wired(gb))

    def test_above_gate(self):
        for gb in (36.1, 48, 64, 96, 256):
            self.assertTrue(wired(gb))

    def test_policy_carries_gate(self):
        self.assertFalse(classify(M6_12C).wired_residency_allowed)
        self.assertTrue(classify(M5_ULTRA_80C).wired_residency_allowed)

    def test_gate_is_arch_independent(self):
        # The gate keys on installed capacity only, not the generation.
        self.assertFalse(classify(M4).wired_residency_allowed)
        self.assertTrue(classify(M5_MAX_40C).wired_residency_allowed)


class TestDetect(unittest.TestCase):
    """detect() never fabricates hardware and refuses partial overrides."""

    ENV = {
        "MLX_OMARCHY_GPU_ARCH": "10",
        "MLX_OMARCHY_GPU_NAX": "1",
        "MLX_OMARCHY_GPU_CORES": "12",
        "MLX_OMARCHY_GPU_MEMORY_GB": "24GB",
    }

    def setUp(self):
        import os
        self._saved = {k: os.environ.pop(k) for k in self.ENV
                       if k in os.environ}
        self._orig_query = policy_mod._query_device

    def tearDown(self):
        import os
        for k in self.ENV:
            os.environ.pop(k, None)
        os.environ.update(self._saved)
        policy_mod._query_device = self._orig_query

    def _swap_query(self, spec):
        policy_mod._query_device = lambda: spec

    def test_all_env_vars_resolve(self):
        import os
        os.environ.update(self.ENV)
        p = policy_mod.detect()
        self.assertEqual(policy_mod.REGIME_NAX_NARROW, p.regime)
        self.assertEqual(6, policy_mod.select_dispatch_hint(p))

    def test_memory_suffix_variants(self):
        import os
        os.environ.update(self.ENV | {"MLX_OMARCHY_GPU_MEMORY_GB": "48"})
        self.assertEqual(policy_mod.REGIME_NAX_NARROW,
                         policy_mod.detect().regime)
        os.environ["MLX_OMARCHY_GPU_MEMORY_GB"] = "24 GB"
        self.assertEqual(policy_mod.REGIME_NAX_NARROW,
                         policy_mod.detect().regime)

    def test_partial_env_is_an_error(self):
        import os
        os.environ.update({"MLX_OMARCHY_GPU_ARCH": "10",
                           "MLX_OMARCHY_GPU_CORES": "40"})
        with self.assertRaises(policy_mod.UnknownHardwareError):
            policy_mod.detect()

    def test_no_env_no_device_is_an_error(self):
        self._swap_query(None)
        with self.assertRaises(policy_mod.UnknownHardwareError):
            policy_mod.detect()

    def test_device_query_used_when_env_unset(self):
        self._swap_query(G(arch=10, nax=True, cores=40, memory_gb=64))
        p = policy_mod.detect()
        self.assertEqual(policy_mod.REGIME_NAX_WIDE, p.regime)
        self.assertFalse(p.tight_register_budget)
        self.assertIsNone(policy_mod.select_dispatch_hint(p))

    def test_query_failure_does_not_mask_device_result(self):
        # A query returning None must never fabricate an M1 fallback.
        self._swap_query(None)
        with self.assertRaises(policy_mod.UnknownHardwareError) as ctx:
            policy_mod.detect()
        self.assertNotIn("static-cliff", str(ctx.exception))

    def test_env_bad_values_name_the_variable(self):
        import os
        os.environ.update(self.ENV | {"MLX_OMARCHY_GPU_ARCH": "g18"})
        with self.assertRaises(ValueError) as ctx:
            policy_mod.detect()
        self.assertIn("MLX_OMARCHY_GPU_ARCH", str(ctx.exception))
        os.environ["MLX_OMARCHY_GPU_ARCH"] = "10"
        os.environ["MLX_OMARCHY_GPU_NAX"] = "maybe"
        with self.assertRaises(ValueError) as ctx:
            policy_mod.detect()
        self.assertIn("MLX_OMARCHY_GPU_NAX", str(ctx.exception))

    def test_query_maps_device_info(self):
        """device_info's g-generation token maps onto the family vocab."""
        import types
        info = {
            "architecture": "g18g",
            "gpu_core_count": 12,
            "max_recommended_working_set_size": 24 * 1024 ** 3,
        }
        fake_mlx = types.ModuleType("mlx")
        fake_mlx.__path__ = []  # namespace package so `import mlx.core` resolves
        fake_core = types.ModuleType("mlx.core")
        fake_core.metal = types.SimpleNamespace(device_info=lambda: info)
        fake_mlx.core = fake_core
        sys.modules["mlx"] = fake_mlx
        sys.modules["mlx.core"] = fake_core
        try:
            spec = policy_mod._query_device()
            self.assertEqual(
                G(arch=10, nax=True, cores=12, memory_gb=24), spec)
            self.assertTrue(policy_mod.detect().has_nax)
        finally:
            del sys.modules["mlx"]
            del sys.modules["mlx.core"]

    def test_query_refuses_incomplete_device_info(self):
        import types
        info = {"architecture": "g16", "gpu_core_count": 10}
        fake_mlx = types.ModuleType("mlx")
        fake_mlx.__path__ = []
        fake_core = types.ModuleType("mlx.core")
        fake_core.metal = types.SimpleNamespace(device_info=lambda: info)
        fake_mlx.core = fake_core
        sys.modules["mlx"] = fake_mlx
        sys.modules["mlx.core"] = fake_core
        try:
            self.assertIsNone(policy_mod._query_device())
        finally:
            del sys.modules["mlx"]
            del sys.modules["mlx.core"]

    def test_query_refuses_unknown_generation(self):
        import types
        info = {
            "architecture": "g19x",
            "gpu_core_count": 12,
            "max_recommended_working_set_size": 24 * 1024 ** 3,
        }
        fake_mlx = types.ModuleType("mlx")
        fake_mlx.__path__ = []
        fake_core = types.ModuleType("mlx.core")
        fake_core.metal = types.SimpleNamespace(device_info=lambda: info)
        fake_mlx.core = fake_core
        sys.modules["mlx"] = fake_mlx
        sys.modules["mlx.core"] = fake_core
        try:
            self.assertIsNone(policy_mod._query_device())
        finally:
            del sys.modules["mlx"]
            del sys.modules["mlx.core"]


if __name__ == "__main__":
    unittest.main()
