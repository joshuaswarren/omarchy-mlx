# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Offline coverage for the zero-spill 8x8 fallback block policy
(WB #359 port; policy decisions only — no GPU dispatch here)."""

import importlib.util
import pathlib
import sys
import unittest

REPO = pathlib.Path(__file__).resolve().parent.parent
_SPEC = (REPO / "overlay" / "python" / "mlx"
         / "_omarchy_tile_block_policy.py")
_spec_loader = importlib.util.spec_from_file_location(
    "_omarchy_tile_block_policy_under_test", _SPEC)
pol = importlib.util.module_from_spec(_spec_loader)
sys.modules[_spec_loader.name] = pol
_spec_loader.loader.exec_module(pol)

# Shorthand chips (family vocabulary matches _omarchy_apple_gpu_policy:
# Apple7-Apple10 = M1-M4 non-NAX; NAX parts are M5/M6).
M1 = pol.ChipSpec(arch=7, cores=8, memory_gb=16)
M1_MAX = pol.ChipSpec(arch=7, cores=32, memory_gb=64, name="m1-max")
M2 = pol.ChipSpec(arch=8, cores=10, memory_gb=24)
M3 = pol.ChipSpec(arch=9, cores=10, memory_gb=24)
M4 = pol.ChipSpec(arch=10, cores=10, memory_gb=16)
M5_MAX = pol.ChipSpec(arch=10, cores=40, memory_gb=48, nax=True)
M6_NARROW = pol.ChipSpec(arch=10, cores=12, memory_gb=24, nax=True)


class TestReceiptConstants(unittest.TestCase):
    """The cliff numbers the policy exists around, pinned exactly."""

    def test_emulated_16x32_cliff(self):
        self.assertEqual(pol.EMULATED_16X32_CODE_BYTES, 217_636)
        self.assertEqual(pol.EMULATED_16X32_REGS, 128)
        self.assertEqual(pol.EMULATED_16X32_SPILL_BYTES, 2_928)

    def test_direct_8x8_envelope(self):
        self.assertEqual(pol.BLOCK_8X8_CODE_BYTES, 6_638)
        self.assertEqual(pol.BLOCK_8X8_REGS, 100)
        self.assertEqual(pol.BLOCK_8X8_SPILL_BYTES, 0)
        self.assertEqual((pol.BLOCK_ROWS, pol.BLOCK_COLS), (8, 8))


class TestFallbackFamily(unittest.TestCase):
    def test_m1_through_m4_are_family(self):
        for chip in (M1, M1_MAX, M2, M3, M4):
            self.assertTrue(pol.is_fallback_family(chip), chip)

    def test_nax_parts_are_native_first(self):
        for chip in (M5_MAX, M6_NARROW):
            self.assertFalse(pol.is_fallback_family(chip), chip)

    def test_arch_bounds(self):
        self.assertFalse(pol.is_fallback_family(
            pol.ChipSpec(arch=6, cores=8, memory_gb=8)))
        self.assertFalse(pol.is_fallback_family(
            pol.ChipSpec(arch=11, cores=8, memory_gb=8)))


class TestSelectBlockDispatch(unittest.TestCase):
    def test_m1_spilling_path_falls_back_to_8x8(self):
        d = pol.select_block_dispatch(M1_MAX, pol.TIER_PORTABLE,
                                      block_passed=True)
        self.assertEqual(d.selected_tier, pol.TIER_BLOCK_8X8)
        self.assertEqual((d.block_rows, d.block_cols), (8, 8))
        self.assertTrue(d.zero_spill)
        self.assertIn("2928", d.reason)
        self.assertIn("6638", d.reason)

    def test_m1_through_m4_all_fall_back_on_breach(self):
        for chip in (M1, M2, M3, M4):
            d = pol.select_block_dispatch(chip, pol.TIER_PORTABLE,
                                          block_passed=True)
            self.assertEqual(d.selected_tier, pol.TIER_BLOCK_8X8, chip)

    def test_portable_qualification_is_never_resurrected(self):
        """Regression (w17): qualification said portable — the policy
        used to flip the group to the block-8x8 tier qualification
        demoted. Without an explicit block-8x8 pass verdict, the
        portable verdict stands even on a spilling active path."""
        d = pol.select_block_dispatch(M1_MAX, pol.TIER_PORTABLE)
        self.assertEqual(d.selected_tier, pol.TIER_PORTABLE)
        self.assertIn("did not pass qualification", d.reason)
        d = pol.select_block_dispatch(M1_MAX, pol.TIER_PORTABLE,
                                      block_passed=False)
        self.assertEqual(d.selected_tier, pol.TIER_PORTABLE)

    def test_unqualified_group_cannot_get_the_fallback(self):
        """Regression (w17): unqualified used to select block-8x8."""
        d = pol.select_block_dispatch(M1_MAX, "unqualified")
        self.assertEqual(d.selected_tier, "unqualified")
        d = pol.select_block_dispatch(M1_MAX, "unqualified",
                                      block_passed=True)
        self.assertEqual(d.selected_tier, "unqualified")

    def test_block_qualified_group_can_be_rescued_on_spill(self):
        """Block passed but lost the timing race to portable: when the
        active path spills, the policy may still pick block-8x8."""
        d = pol.select_block_dispatch(M1_MAX, pol.TIER_PORTABLE,
                                      block_passed=True)
        self.assertEqual(d.selected_tier, pol.TIER_BLOCK_8X8)

    def test_zero_spill_active_path_is_never_displaced(self):
        """Regression (w17): a 0-spill active path at 7,000 B of code
        used to be displaced by the code-size clause. Spill is the
        only active-path trigger; code size guards the candidate."""
        d = pol.select_block_dispatch(
            M1_MAX, pol.TIER_PORTABLE, block_passed=True,
            spill_bytes_per_thread=0, code_bytes=7_000,
            regs=128)
        self.assertEqual(d.selected_tier, pol.TIER_PORTABLE)
        self.assertIn("no spill on the active path", d.reason)

    def test_passing_native_tier_keeps_priority(self):
        d = pol.select_block_dispatch(M1_MAX, pol.TIER_NATIVE)
        self.assertEqual(d.selected_tier, pol.TIER_NATIVE)
        self.assertIsNone(d.block_rows)
        self.assertFalse(d.zero_spill)  # active path still spills
        self.assertIn("native", d.reason)

    def test_qualified_block_tier_is_kept_without_breach(self):
        d = pol.select_block_dispatch(
            M1_MAX, pol.TIER_BLOCK_8X8,
            spill_bytes_per_thread=0, code_bytes=pol.BLOCK_8X8_CODE_BYTES,
            regs=pol.BLOCK_8X8_REGS)
        self.assertEqual(d.selected_tier, pol.TIER_BLOCK_8X8)
        self.assertIn("no spill on the active path", d.reason)

    def test_inside_envelope_no_breach_keeps_qualification(self):
        d = pol.select_block_dispatch(
            M1_MAX, pol.TIER_PORTABLE, block_passed=True,
            spill_bytes_per_thread=0, code_bytes=pol.BLOCK_8X8_CODE_BYTES,
            regs=pol.BLOCK_8X8_REGS)
        self.assertEqual(d.selected_tier, pol.TIER_PORTABLE)
        self.assertFalse(d.zero_spill)
        self.assertIn("no spill on the active path", d.reason)

    def test_spill_is_the_active_path_trigger(self):
        """Code size or registers on the ACTIVE path do not displace a
        0-spill kernel; spill does (the measured 2,928 B cliff)."""
        base = dict(code_bytes=pol.BLOCK_8X8_CODE_BYTES,
                    regs=pol.BLOCK_8X8_REGS)
        kept = pol.select_block_dispatch(
            M1, pol.TIER_PORTABLE, block_passed=True,
            spill_bytes_per_thread=0, code_bytes=1_000_000, regs=400)
        self.assertEqual(kept.selected_tier, pol.TIER_PORTABLE)
        flipped = pol.select_block_dispatch(
            M1, pol.TIER_PORTABLE, block_passed=True,
            spill_bytes_per_thread=1, **base)
        self.assertEqual(flipped.selected_tier, pol.TIER_BLOCK_8X8)

    def test_spilling_candidate_is_rejected_to_portable(self):
        d = pol.select_block_dispatch(
            M1_MAX, pol.TIER_PORTABLE, block_passed=True,
            candidate_spill_bytes=16)
        self.assertEqual(d.selected_tier, pol.TIER_PORTABLE)
        self.assertFalse(d.zero_spill)
        self.assertIn("zero-spill envelope", d.reason)
        self.assertIn("16", d.reason)

    def test_oversized_candidate_code_is_rejected(self):
        d = pol.select_block_dispatch(
            M1_MAX, pol.TIER_PORTABLE, block_passed=True,
            candidate_code_bytes=100_000)
        self.assertEqual(d.selected_tier, pol.TIER_PORTABLE)

    def test_m5_and_m6_stay_native_first(self):
        for chip, tier in ((M5_MAX, pol.TIER_NATIVE),
                           (M6_NARROW, pol.TIER_PORTABLE)):
            d = pol.select_block_dispatch(chip, tier)
            self.assertEqual(d.selected_tier, tier, chip)
            self.assertIn("fallback family", d.reason)
            self.assertIsNone(d.block_rows)

    def test_kill_switch_disables_fallback(self):
        env = {"MLX_OMARCHY_NO_BLOCK_8X8": "1"}
        d = pol.select_block_dispatch(M1_MAX, pol.TIER_PORTABLE,
                                      environ=env)
        self.assertEqual(d.selected_tier, pol.TIER_PORTABLE)
        self.assertIn("kill switch", d.reason)
        d = pol.select_block_dispatch(M1_MAX, pol.TIER_NATIVE,
                                      environ=env)
        self.assertEqual(d.selected_tier, pol.TIER_NATIVE)

    def test_kill_switch_downgrades_block_qualified_groups(self):
        """Regression (w17): the kill switch returned the qualified
        block-8x8 tier itself. It must never select the 8x8 tier."""
        env = {"MLX_OMARCHY_NO_BLOCK_8X8": "1"}
        d = pol.select_block_dispatch(M1_MAX, pol.TIER_BLOCK_8X8,
                                      environ=env)
        self.assertEqual(d.selected_tier, pol.TIER_PORTABLE)
        self.assertNotEqual(d.selected_tier, pol.TIER_BLOCK_8X8)
        self.assertIn("kill switch", d.reason)

    def test_force_flag_converts_non_native_tiers(self):
        env = {"MLX_OMARCHY_FORCE_BLOCK_8X8": "1"}
        d = pol.select_block_dispatch(
            M1, pol.TIER_PORTABLE, block_passed=True,
            spill_bytes_per_thread=0, code_bytes=pol.BLOCK_8X8_CODE_BYTES,
            regs=pol.BLOCK_8X8_REGS, environ=env)
        self.assertEqual(d.selected_tier, pol.TIER_BLOCK_8X8)

    def test_force_flag_never_overrides_passing_native(self):
        env = {"MLX_OMARCHY_FORCE_BLOCK_8X8": "1"}
        d = pol.select_block_dispatch(M1_MAX, pol.TIER_NATIVE,
                                      environ=env)
        self.assertEqual(d.selected_tier, pol.TIER_NATIVE)
        self.assertIn("cannot override", d.reason)

    def test_force_flag_cannot_resurrect_failed_qualification(self):
        """Regression (w17): the forced flag used to select block-8x8
        even when qualification rejected or demoted it."""
        env = {"MLX_OMARCHY_FORCE_BLOCK_8X8": "1"}
        d = pol.select_block_dispatch(M1, pol.TIER_PORTABLE,
                                      block_passed=False, environ=env)
        self.assertEqual(d.selected_tier, pol.TIER_PORTABLE)
        d = pol.select_block_dispatch(M1, "unqualified",
                                      block_passed=False, environ=env)
        self.assertEqual(d.selected_tier, "unqualified")

    def test_unqualified_without_breach_stays_unqualified(self):
        d = pol.select_block_dispatch(
            M1, "unqualified",
            spill_bytes_per_thread=0, code_bytes=pol.BLOCK_8X8_CODE_BYTES,
            regs=pol.BLOCK_8X8_REGS)
        self.assertEqual(d.selected_tier, "unqualified")


class TestSwitchHelpers(unittest.TestCase):
    def test_switches_default_off(self):
        self.assertFalse(pol.block_8x8_kill_switch({}))
        self.assertFalse(pol.block_8x8_force_flag({}))

    def test_switches_read_one(self):
        self.assertTrue(pol.block_8x8_kill_switch(
            {"MLX_OMARCHY_NO_BLOCK_8X8": "1"}))
        self.assertTrue(pol.block_8x8_force_flag(
            {"MLX_OMARCHY_FORCE_BLOCK_8X8": "1"}))

    def test_other_values_do_not_trigger(self):
        self.assertFalse(pol.block_8x8_kill_switch(
            {"MLX_OMARCHY_NO_BLOCK_8X8": "on"}))
        self.assertFalse(pol.block_8x8_force_flag(
            {"MLX_OMARCHY_FORCE_BLOCK_8X8": "true"}))


if __name__ == "__main__":
    unittest.main()
