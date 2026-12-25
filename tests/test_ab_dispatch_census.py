# SPDX-License-Identifier: MIT
# Copyright 2026 Joshua Warren
"""The K-slab and sandwich A/B benches fail when an arm ran the wrong kernel.

Both benches flip an environment switch inside one process and compare the
arms by bits and by time. If the switch does not take effect, both arms run
the same kernel: zero differing bits and a delta that is noise. These tests
pin the dispatch-count rules in scripts/ab_dispatch_census.py and run each
bench's measure() against a fake backend that honours the switch, ignores it,
or takes a third path.

No MLX build is needed. The bench tests need numpy and skip without it.
"""

import ctypes
import importlib.util
import os
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"

try:
    import numpy as np
except ImportError:  # pragma: no cover - the census tests still run
    np = None


def _load(name, modules=None):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, modules or {}), patch.object(
        sys, "path", [str(SCRIPTS), *sys.path]
    ):
        spec.loader.exec_module(module)
    return module


census = _load("ab_dispatch_census")
MIB = 1 << 20


class KslabRuleTests(unittest.TestCase):
    def test_switch_values_read_like_the_backend(self):
        # The same accept and reject cases as the planner doctest in
        # overlay/tests/omarchy/test_exl3_decode.cpp.
        self.assertEqual(census.kslab_trigger_mib("auto"), 600)
        self.assertEqual(census.kslab_trigger_mib("303"), 303)
        self.assertEqual(census.kslab_trigger_mib("1048576"), 1 << 20)
        # "\u0663" is a digit to str.isdigit() and not to strtoul.
        for off in ("0", "", "abc", "-5", "12x", " 1", "autox", "01", "+5", "1048577", "\u0663", "9" * 5000):
            self.assertIsNone(census.kslab_trigger_mib(off), off)

    def test_auto_slabs_only_strictly_above_600_mib(self):
        # Shapes and expected slab counts from the same doctest.
        rows = (
            (2560, 248320, 4, 1),
            (2560, 248320, 7, 1),
            (4096, 151936, 8, 1),
            (2560, 245760, 8, 1),  # exactly 600 MiB
            (2560, 248320, 8, 2),
            (4096, 248320, 6, 2),
            (4096, 248320, 8, 2),
            (8192, 248320, 8, 4),
        )
        for k_in, n_out, bits, slabs in rows:
            nbytes = k_in * n_out * bits // 8
            self.assertEqual(
                census.kslab_expected_dispatches(nbytes, k_in // 128, "auto"),
                slabs,
                (k_in, n_out, bits),
            )

    def test_a_size_is_trigger_and_one_block_is_never_slabbed(self):
        big = 2560 * 248320  # just over 606 MiB at 8 bits
        self.assertEqual(census.kslab_expected_dispatches(big, 20, "303"), 3)
        self.assertEqual(census.kslab_expected_dispatches(big, 20, "304"), 2)
        self.assertEqual(census.kslab_expected_dispatches(big, 20, "1"), 20)  # one oversized block per slab
        self.assertEqual(census.kslab_expected_dispatches(big, 20, "607"), 1)
        self.assertEqual(census.kslab_expected_dispatches(big, 20, "0"), 1)
        self.assertEqual(census.kslab_expected_dispatches(big, 1, "auto"), 1)
        self.assertEqual(census.kslab_expected_dispatches(600 * MIB, 20, "auto"), 1)
        self.assertEqual(census.kslab_expected_dispatches(600 * MIB + 1, 20, "auto"), 2)

    def test_single_pass_arm_is_exactly_one_dispatch(self):
        self.assertEqual(census.check_kslab_arm("A", 1, 1, "s"), 1)
        self.assertEqual(census.check_kslab_arm("A", 1.0, 1, "s"), 1)
        for bad in (0, 2, 1.5):
            with self.assertRaises(census.ArmNotEngaged):
                census.check_kslab_arm("A", bad, 1, "s")

    def test_slab_arm_matches_the_planned_count(self):
        self.assertEqual(census.check_kslab_arm("B", 2, 2, "s"), 2)
        self.assertEqual(census.check_kslab_arm("B", 8.0, 8, "s"), 8)
        # 1: the switch did not apply. 2.5: some calls of a block ran another path.
        for bad in (0, 1, 2.5, 3):
            with self.assertRaises(census.ArmNotEngaged) as raised:
                census.check_kslab_arm("B", bad, 2, "2560x248320x8")
            self.assertIn("2560x248320x8 arm B", str(raised.exception))

    def test_failure_exits_non_zero(self):
        self.assertTrue(issubclass(census.ArmNotEngaged, SystemExit))


class SandwichRuleTests(unittest.TestCase):
    def test_fused_arm_is_one_dispatch_per_boundary(self):
        self.assertEqual(census.check_sandwich_arm("B", 16, 16, "r"), 16)
        for bad in (0, 15, 17, 144, 16.5):
            with self.assertRaises(census.ArmNotEngaged):
                census.check_sandwich_arm("B", bad, 16, "r")

    def test_composed_arm_requires_two_norms_and_a_residual_add(self):
        self.assertEqual(census.check_sandwich_arm("A", 144, 16, "r"), 144)
        self.assertEqual(census.check_sandwich_arm("A", 48, 16, "r"), 48)
        for bad in (0, 16, 32, 47):
            with self.assertRaises(census.ArmNotEngaged):
                census.check_sandwich_arm("A", bad, 16, "r")


class FakeLibmlx:
    """Stands in for ctypes.CDLL(libmlx.so): a snapshot of `fields` uint64."""

    def __init__(self, fields):
        self.fields = fields
        self.dispatches = 0
        self.seen_lengths = []
        self.mlx_omarchy_trace_snapshot_abi_size = lambda: fields * 8
        # ctypes functions take attributes (argtypes, restype); a bound method does not.
        self.mlx_omarchy_trace_snapshot = lambda buffer: self._snapshot(buffer)

    def _snapshot(self, buffer):
        self.seen_lengths.append(len(buffer))
        for index in range(len(buffer)):
            buffer[index] = 1000 + index
        buffer[4] = self.dispatches


class DispatchReaderTests(unittest.TestCase):
    def _reader(self, library):
        core = types.ModuleType("mlx.core")
        core.__file__ = "/nonexistent/mlx/core.so"
        package = types.ModuleType("mlx")
        package.core = core
        with patch.dict(sys.modules, {"mlx": package, "mlx.core": core}), patch.object(
            ctypes, "CDLL", return_value=library
        ) as cdll, patch.dict(os.environ, {}, clear=False):
            os.environ.pop("MLX_OMARCHY_LIBMLX", None)
            reader = census.make_dispatch_reader()
        cdll.assert_called_once_with("/nonexistent/mlx/lib/libmlx.so")
        return reader

    def test_reads_the_compute_dispatch_field(self):
        library = FakeLibmlx(fields=11)
        read = self._reader(library)
        library.dispatches = 7
        self.assertEqual(read(), 7)
        library.dispatches = 12
        self.assertEqual(read(), 12)

    def test_buffer_grows_with_the_library(self):
        # The library writes every field it knows. A buffer sized from an old
        # field list would be overrun when a field is appended.
        for fields in (10, 11, 14):
            library = FakeLibmlx(fields)
            self._reader(library)()
            self.assertEqual(library.seen_lengths, [fields])

    def test_refuses_a_library_without_the_field(self):
        with self.assertRaises(SystemExit):
            self._reader(FakeLibmlx(fields=4))


class FakeBackend:
    """mlx.core for the benches: numpy arrays, and a dispatch counter.

    `kslab` and `sandwich` map the switch value to the compute dispatches one
    call makes, so a test can model a backend that honours the switch, ignores
    it, or takes another path.
    """

    def __init__(self, kslab=None, sandwich=None):
        self.count = 0
        self.kslab = kslab or (lambda value: 1 if value in (None, "0") else 2)
        self.sandwich = sandwich or (lambda value: 1 if value == "1" else 9)
        core = types.ModuleType("mlx.core")
        core.bfloat16 = np.float16
        core.uint16 = np.uint16
        core.array = lambda value, dtype=None: np.asarray(value, dtype=dtype)
        core.eval = lambda *arrays: None
        core.fast = types.SimpleNamespace(
            exl3_gemv_mr=self._gemv, rms_norm_sandwich=self._sandwich
        )
        self.core = core
        self.package = types.ModuleType("mlx")
        self.package.core = core

    def load(self, name):
        return _load(name, {"mlx": self.package, "mlx.core": self.core})

    def dispatches(self):
        return self.count

    def _gemv(self, x, trellis, suh, svh, k_in, n_out, bits):
        self.count += self.kslab(os.environ.get("MLX_OMARCHY_EXL3_KSLAB_MB"))
        return np.arange(n_out, dtype=np.float32)

    def _sandwich(self, h, residual, post_w, post_eps, pre_w, pre_eps, **offsets):
        self.count += self.sandwich(os.environ.get("MLX_OMARCHY_SANDWICH_NORM"))
        return residual + np.float16(1), h


@unittest.skipIf(np is None, "numpy is not installed")
class KslabBenchTests(unittest.TestCase):
    SHAPE = "512x4096x8"  # 2 MiB, four input blocks

    def setUp(self):
        patcher = patch.dict(os.environ, {}, clear=False)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _measure(self, backend, slab_mb, shape=SHAPE):
        bench = backend.load("exl3_kslab_ab_bench")
        return bench.measure(
            shape, slab_mb, 2, 3, np.random.default_rng(1), backend.dispatches
        )

    def test_records_the_dispatches_of_both_arms(self):
        row = self._measure(FakeBackend(), "1")
        self.assertEqual(row["single_dispatches"], 1)
        self.assertEqual(row["slab_dispatches"], 2)
        self.assertEqual(row["bit_diffs"], 0)
        self.assertEqual(len(row["samples_us"]["A"]), 2 * 2 * 3)
        self.assertNotIn("MLX_OMARCHY_EXL3_KSLAB_MB", os.environ)

    def test_control_shape_runs_the_single_pass_in_both_arms(self):
        row = self._measure(FakeBackend(kslab=lambda value: 1), "auto")
        self.assertEqual(row["slab_dispatches"], 1)

    def test_fails_when_the_switch_is_ignored(self):
        with self.assertRaises(SystemExit) as raised:
            self._measure(FakeBackend(kslab=lambda value: 1), "1")
        self.assertIn(f"{self.SHAPE} arm B made 1 compute dispatches", str(raised.exception))

    def test_fails_when_an_engaged_arm_dispatches_the_wrong_number_of_slabs(self):
        # This shape has four input blocks and the 1 MiB slab fits two at a time.
        backend = FakeBackend(kslab=lambda value: 3 if value == "1" else 1)
        with self.assertRaises(SystemExit) as raised:
            self._measure(backend, "1")
        self.assertIn(f"{self.SHAPE} arm B made 3 compute dispatches", str(raised.exception))
        self.assertIn("expected exactly 2", str(raised.exception))

    def test_fails_when_a_control_is_slabbed(self):
        with self.assertRaises(SystemExit) as raised:
            self._measure(FakeBackend(), "auto")
        self.assertIn("arm B made 2", str(raised.exception))

    def test_fails_when_both_arms_take_the_k_split_path(self):
        with self.assertRaises(SystemExit) as raised:
            self._measure(FakeBackend(kslab=lambda value: 2), "1")
        self.assertIn("arm A made 2", str(raised.exception))

    def test_fails_when_the_switch_lapses_in_a_timed_block(self):
        # Honoured for the bit comparison (4 calls per arm), ignored afterwards.
        calls = {"n": 0}

        def lapsing(value):
            calls["n"] += 1
            return 2 if value == "1" and calls["n"] <= 8 else 1

        with self.assertRaises(SystemExit) as raised:
            self._measure(FakeBackend(kslab=lapsing), "1")
        self.assertIn("arm B made 1", str(raised.exception))

    def test_fails_when_timed_slab_counts_average_to_the_expected_value(self):
        calls = 0

        def mixed(value):
            nonlocal calls
            if value != "1":
                return 1
            calls += 1
            # Four valid proof calls, then each block warms at 2 and times 1, 3, 2.
            return 2 if calls <= 4 else (2, 1, 3, 2)[(calls - 5) % 4]

        with self.assertRaisesRegex(SystemExit, "arm B made 1 .*expected exactly 2"):
            self._measure(FakeBackend(kslab=mixed), "1")


@unittest.skipIf(np is None, "numpy is not installed")
class SandwichBenchTests(unittest.TestCase):
    def setUp(self):
        patcher = patch.dict(os.environ, {}, clear=False)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _measure(self, backend, chain=3):
        bench = backend.load("rms_norm_sandwich_ab_bench")
        return bench.measure(
            2, 256, chain, 2, 3, np.random.default_rng(1), backend.dispatches
        )

    def test_records_the_dispatches_of_both_arms(self):
        row = self._measure(FakeBackend())
        self.assertEqual(row["fused_dispatches"], 3)
        self.assertEqual(row["composed_dispatches"], 27)
        self.assertEqual(row["bit_diffs"], 0)

    def test_fails_when_the_fused_arm_falls_back(self):
        with self.assertRaises(SystemExit) as raised:
            self._measure(FakeBackend(sandwich=lambda value: 9))
        self.assertIn("rows 2 D 256 arm B made 27", str(raised.exception))

    def test_fails_when_the_composed_arm_runs_the_fused_kernel(self):
        with self.assertRaises(SystemExit) as raised:
            self._measure(FakeBackend(sandwich=lambda value: 1))
        self.assertIn("arm A made 3", str(raised.exception))

    def test_fails_when_the_fused_arm_copies_an_input(self):
        # One extra dispatch per boundary: a strided input staged first.
        with self.assertRaises(SystemExit) as raised:
            self._measure(FakeBackend(sandwich=lambda value: 2 if value == "1" else 9))
        self.assertIn("arm B made 6", str(raised.exception))

    def test_fails_when_the_fused_arm_lapses_in_a_timed_block(self):
        # Fused for the bit comparison (2 graphs of 3 boundaries per arm),
        # the separate ops afterwards.
        calls = {"n": 0}

        def lapsing(value):
            calls["n"] += 1
            return 1 if value == "1" and calls["n"] <= 12 else 9

        with self.assertRaises(SystemExit) as raised:
            self._measure(FakeBackend(sandwich=lapsing))
        self.assertIn("arm B made 27", str(raised.exception))

    def test_fails_when_timed_fused_counts_average_to_the_expected_value(self):
        calls = 0

        def mixed(value):
            nonlocal calls
            if value != "1":
                return 9
            calls += 1
            # Two valid proof graphs (3 boundaries each); then each block
            # warms at 3 and times graphs with 0, 6, 3 total dispatches.
            return 1 if calls <= 6 else (1, 0, 2, 1)[((calls - 7) // 3) % 4]

        with self.assertRaisesRegex(SystemExit, "arm B made 0 .*expected exactly 3"):
            self._measure(FakeBackend(sandwich=mixed))


if __name__ == "__main__":
    unittest.main()
