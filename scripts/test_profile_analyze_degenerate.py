#!/usr/bin/env python3
"""A capture whose every kernel duration clamps to zero (zero-length tick
spans, or a period coarser than the kernels) used to crash the analyzer's
top-kernels block with a ZeroDivisionError on share=total/busy. It must
instead report 0.0 shares plus an explicit degenerate-capture warning, and a
normal capture must keep printing real shares."""
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
SCRIPT = HERE / "profile_analyze.py"


def write_profile(tmp, d0_t0, d0_t1, d1_t0, d1_t1):
    lines = [
        {"k": "meta", "device": "Apple M2", "period_ns": 24, "valid_bits": 64},
        {"k": "kn", "names": ["sdpa_decode", "gdn_prefill"]},
        {"k": "s", "s": 1, "t": 1000},
        {"k": "d", "s": 1, "e": 0, "t0": d0_t0, "t1": d0_t1},
        {"k": "j", "s": 1, "t": 1100, "wait": 40},
        {"k": "q", "s": 1, "close": 1},
        {"k": "s", "s": 2, "t": 2000},
        {"k": "d", "s": 2, "e": 1, "t0": d1_t0, "t1": d1_t1},
        {"k": "j", "s": 2, "t": 2100, "wait": 60},
        {"k": "q", "s": 2, "close": 1},
    ]
    path = tmp / "profile.jsonl"
    path.write_text("".join(json.dumps(rec) + "\n" for rec in lines))
    return path


class DegenerateZeroBusy(unittest.TestCase):
    def run_script(self, profile):
        return subprocess.run(
            [sys.executable, str(SCRIPT), str(profile)],
            capture_output=True, text=True, timeout=60, check=False)

    def test_zero_busy_profile_reports_warning_not_traceback(self):
        with tempfile.TemporaryDirectory(prefix="pa-degen-") as td:
            tmp = pathlib.Path(td)
            # dt1 chains both dispatches to prev_u1; identical tick spans
            # clamp every duration to 0, so busy is 0.0 with rows present.
            p = write_profile(tmp, 500, 500, 501, 501)
            r = self.run_script(p)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertNotIn("Traceback", r.stderr)
        self.assertNotIn("ZeroDivisionError", r.stderr)
        self.assertIn("WARNING: busy time clamped to zero", r.stdout)
        self.assertIn("share=", r.stdout)

    def test_normal_profile_keeps_real_shares(self):
        with tempfile.TemporaryDirectory(prefix="pa-ctrl-") as td:
            tmp = pathlib.Path(td)
            p = write_profile(tmp, 500, 600, 700, 830)
            r = self.run_script(p)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertNotIn("Traceback", r.stderr)
        self.assertNotIn("WARNING: busy time clamped", r.stdout)
        self.assertRegex(r.stdout, r"share= *[0-9]+\.[0-9]%")


if __name__ == "__main__":
    unittest.main()
