"""Tests for scripts/inkling2_mtp_abba.py: ABBA order, leg parsing,
and the greedy-exact divergence gate. Runs without mlx or a GPU.
"""

import importlib.util
import json
import subprocess
import sys
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "inkling2_mtp_abba.py"
spec = importlib.util.spec_from_file_location("inkling2_mtp_abba", SCRIPT)
abba = importlib.util.module_from_spec(spec)
spec.loader.exec_module(abba)

BENCH_SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "bench_decode.py"
_bspec = importlib.util.spec_from_file_location("bench_decode", BENCH_SCRIPT)
bench = importlib.util.module_from_spec(_bspec)
_bspec.loader.exec_module(bench)


class TestLegPlan(unittest.TestCase):
    def test_single_cycle_is_abba(self):
        self.assertEqual(abba.leg_plan(1), ["greedy", "mtp", "mtp", "greedy"])

    def test_cycles_repeat_and_balance(self):
        plan = abba.leg_plan(3)
        self.assertEqual(len(plan), 12)
        self.assertEqual(plan.count("greedy"), plan.count("mtp"), 6)

    def test_drift_lands_on_both_arms(self):
        # Position i and len-i-1 of a cycle cover both arms symmetrically
        plan = abba.leg_plan(1)
        self.assertEqual(plan[0], plan[-1])
        self.assertEqual(plan[1], plan[2])


class TestParseLeg(unittest.TestCase):
    def _line(self, tps=5.0, drafts=None, n=64):
        # Build the fixture with the producer itself so format drift (e.g.
        # sort_keys key order) is caught here, not masked by hand-shaped JSON.
        return bench.result_line(tps, list(range(n)), 1_000_000_000,
                                 mtp_from_draft=drafts)

    def test_result_line_parsed_from_full_output(self):
        out = ("provenance wheel x\n"
               "decode 5.22 tok/s over 63 tokens\n"
               "mtp from_draft 31\n"
               + self._line(5.22, drafts=31) + "\n")
        row = abba.parse_leg(out)
        self.assertEqual(row["decode_tps"], 5.22)
        self.assertEqual(row["mtp_from_draft"], 31)
        self.assertEqual(row["generated"], 64)

    def test_missing_result_line_raises(self):
        with self.assertRaises(ValueError):
            abba.parse_leg("warmup\nno numbers\n")

    def test_greedy_row_has_null_from_draft(self):
        row = abba.parse_leg(self._line(3.3) + "\n")
        self.assertIsNone(row["mtp_from_draft"])


class TestSummarize(unittest.TestCase):
    def test_identical_digests_and_speedup(self):
        legs = [("greedy", abba._fake_row(3.30)),
                ("mtp", abba._fake_row(5.20, drafts=31)),
                ("mtp", abba._fake_row(5.24, drafts=30)),
                ("greedy", abba._fake_row(3.34))]
        s = abba.summarize(legs)
        self.assertTrue(s["identical"])
        self.assertEqual(s["arms"]["greedy"]["median_decode_tps"], 3.32)
        self.assertEqual(s["arms"]["mtp"]["median_from_draft"], 30.5)
        self.assertAlmostEqual(s["speedup"], 5.22 / 3.32, places=2)

    def test_divergence_detected_not_hidden(self):
        legs = [("greedy", abba._fake_row(3.3)),
                ("mtp", abba._fake_row(5.2, digest="d2", drafts=30))]
        s = abba.summarize(legs)
        self.assertFalse(s["identical"])
        self.assertEqual(s["digests"], ["d1", "d2"])


class TestSelfTestAndCli(unittest.TestCase):
    def test_self_test_flag_runs(self):
        proc = subprocess.run(
            [sys.executable, str(SCRIPT), "--self-test"],
            capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("self-test: OK", proc.stdout)

    def test_missing_model_fails_loudly(self):
        proc = subprocess.run(
            [sys.executable, str(SCRIPT), "--prompt", "x"],
            capture_output=True, text=True)
        self.assertEqual(proc.returncode, 2)
        self.assertIn("--model and --prompt are required", proc.stderr)


if __name__ == "__main__":
    unittest.main()
