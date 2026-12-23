# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Host tests for bench_ane_overlap's counter math (no hardware)."""

import sys
import tempfile
import unittest
from pathlib import Path

try:
    from _bootstrap import _TOOLS  # plain-script execution
except ImportError:  # package discovery (omarchy.coreml.*)
    from ._bootstrap import _TOOLS  # noqa: F401

_TOOLS_DIR = Path(_TOOLS).resolve()
for _entry in (str(_TOOLS_DIR), str(_TOOLS_DIR / "coreml")):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

from coreml.bench_ane_overlap import (  # noqa: E402
    EngineSampler,
    _island_counters,
    _read_kv,
)


class ReadKvTest(unittest.TestCase):
    def test_parses_busy_ns_and_ignores_non_counters(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "stats"
            path.write_text("busy_ns 12345\njobs 7\nname not_a_number\n")
            self.assertEqual(_read_kv(str(path)), {"busy_ns": 12345, "jobs": 7})

    def test_missing_file_is_empty(self):
        self.assertEqual(_read_kv("/nonexistent/ane_stats"), {})
        self.assertEqual(_read_kv(None), {})


class EngineSamplerMathTest(unittest.TestCase):
    def _sampler(self, samples):
        sampler = EngineSampler(None, None)
        sampler.samples = samples
        return sampler

    def test_engine_busy_sums_counter_deltas(self):
        # Cumulative busy_ns deltas over a 4 s window: GPU busy 2 s,
        # ANE busy 1 s.
        samples = [
            (0, 0, 0),
            (2_000_000_000, 1_000_000_000, 500_000_000),
            (4_000_000_000, 2_000_000_000, 1_000_000_000),
        ]
        busy = self._sampler(samples).engine_busy(0, 4_000_000_000)
        self.assertAlmostEqual(busy["gpu_busy_s"], 2.0)
        self.assertAlmostEqual(busy["ane_busy_s"], 1.0)
        self.assertAlmostEqual(busy["span_s"], 4.0)

    def test_overlap_frac_is_min_of_busy_fractions(self):
        # GPU busy the whole window, ANE busy half -> overlap 0.5.
        samples = [
            (0, 0, 0),
            (1_000_000_000, 1_000_000_000, 0),
            (2_000_000_000, 2_000_000_000, 1_000_000_000),
        ]
        frac = self._sampler(samples).overlap_frac(0, 2_000_000_000)
        self.assertAlmostEqual(frac, 0.5)

    def test_overlap_frac_none_without_counters(self):
        samples = [(0, None, None), (1_000_000_000, None, None)]
        self.assertIsNone(self._sampler(samples).overlap_frac(0, 1_000_000_000))


class IslandCountersTest(unittest.TestCase):
    def test_none_island_reports_zeros(self):
        counters = _island_counters(None)
        self.assertEqual(counters["rounds"], 0)
        self.assertEqual(counters["exec_ns"], 0)


if __name__ == "__main__":
    unittest.main()
