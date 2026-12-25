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



def write_profile_markers(tmp, waits):
    """Join records whose 'wait' key follows `waits` (None = uninstrumented
    join), plus a markers file that brackets a decode phase."""
    lines = [
        {"k": "meta", "device": "Apple M2", "period_ns": 24, "valid_bits": 64},
        {"k": "kn", "names": ["sdpa_decode"]},
        {"k": "s", "s": 1, "t": 1000},
        {"k": "d", "s": 1, "e": 0, "t0": 500, "t1": 600},
        {"k": "j", "s": 1, "t": 1100,
         **({} if waits[0] is None else {"wait": waits[0]})},
        {"k": "q", "s": 1, "close": 1},
        {"k": "s", "s": 2, "t": 2000},
        {"k": "d", "s": 2, "e": 0, "t0": 700, "t1": 830},
        {"k": "j", "s": 2, "t": 2100,
         **({} if waits[1] is None else {"wait": waits[1]})},
        {"k": "q", "s": 2, "close": 1},
    ]
    profile = tmp / "profile.jsonl"
    profile.write_text("".join(json.dumps(r) + "\n" for r in lines))
    markers = tmp / "markers.jsonl"
    markers.write_text("".join(json.dumps(m) + "\n" for m in [
        {"p": "decode_start", "t": 900},
        {"p": "tok", "t": 1500},
        {"p": "tok", "t": 2500},
    ]))
    return profile, markers


class UninstrumentedJoinWaits(unittest.TestCase):
    """A shim that never measured join waits must not print 0ns for them."""

    def run_script(self, profile, markers):
        return subprocess.run(
            [sys.executable, str(SCRIPT), str(profile),
             "--markers", str(markers)],
            capture_output=True, text=True, timeout=60, check=False)

    def test_joins_without_wait_say_not_measured_not_zero(self):
        with tempfile.TemporaryDirectory(prefix="pa-nowait-") as td:
            tmp = pathlib.Path(td)
            p, m = write_profile_markers(tmp, [None, None])
            r = self.run_script(p, m)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("join_wait_total=not measured", r.stdout)
        self.assertIn("join wait per decode-interval: not measured",
                      r.stdout)
        self.assertNotIn("join_wait_total=0ns", r.stdout)
        self.assertNotIn("per decode-interval: 0ns", r.stdout)

    def test_measured_join_waits_still_total(self):
        with tempfile.TemporaryDirectory(prefix="pa-waits-") as td:
            tmp = pathlib.Path(td)
            p, m = write_profile_markers(tmp, [40, 60])
            r = self.run_script(p, m)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("join_wait_total=100ns", r.stdout)

if __name__ == "__main__":
    unittest.main()
