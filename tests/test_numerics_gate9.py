"""numerics_gate9: refuse mismatched-length and malformed receipt pairs.

The gate compared ctl/on token id lists with zip(), which silently
truncates to the shorter side: a fused arm that stopped early reported a
confident identical%/first_divergence over a prefix instead of flagging
that the arms did not decode the same token count (fail-open). An empty
on-side list printed first_divergence=None — indistinguishable from
"identical all the way". A receipt without per_prompt crashed with a raw
KeyError traceback.
"""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TOOL = Path(__file__).resolve().parent.parent / "tools/dfuse/numerics_gate9.py"


def run_dir(tmp, ctl_ids, on_ids, raw_ctl=None, raw_on=None):
    with open(os.path.join(tmp, "a-ctl.json"), "w") as f:
        if raw_ctl is not None:
            f.write(raw_ctl)
        else:
            json.dump({"per_prompt": [{"output_ids": ctl_ids}]}, f)
    with open(os.path.join(tmp, "b-on.json"), "w") as f:
        if raw_on is not None:
            f.write(raw_on)
        else:
            json.dump({"per_prompt": [{"output_ids": on_ids}]}, f)
    return subprocess.run(
        [sys.executable, str(TOOL), tmp], capture_output=True, text=True, check=False)


class NumericsGate9PairShape(unittest.TestCase):
    def test_equal_lengths_still_report(self):
        with tempfile.TemporaryDirectory() as td:
            r = run_dir(td, [1, 2, 3, 4, 5], [1, 2, 9, 4, 5])
        self.assertEqual(r.returncode, 0)
        self.assertIn("len=5 identical=4 (80.00%)", r.stdout)
        self.assertIn("first_divergence=2", r.stdout)

    def test_a_length_mismatch_refuses_instead_of_truncating(self):
        with tempfile.TemporaryDirectory() as td:
            r = run_dir(td, [1, 2, 3, 4, 5], [1, 2, 9])
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("output length mismatch ctl=5 on=3", r.stderr)
        self.assertNotIn("identical=", r.stdout)

    def test_an_empty_on_side_refuses_not_reports_identical_forever(self):
        with tempfile.TemporaryDirectory() as td:
            r = run_dir(td, [1, 2, 3, 4, 5], [])
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("output length mismatch ctl=5 on=0", r.stderr)
        self.assertNotIn("first_divergence=None", r.stdout)

    def test_a_receipt_without_per_prompt_refuses_with_a_message(self):
        with tempfile.TemporaryDirectory() as td:
            r = run_dir(td, [1, 2, 3], None, raw_on='{"status": "timeout"}')
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("unreadable receipt pair", r.stderr)
        self.assertIn("KeyError", r.stderr)
        self.assertNotIn("Traceback", r.stderr)

    def test_a_truncated_json_receipt_refuses_with_a_message(self):
        with tempfile.TemporaryDirectory() as td:
            r = run_dir(td, [1, 2, 3], None, raw_on='{"per_prompt": [{"output_ids":')
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("unreadable receipt pair", r.stderr)
        self.assertNotIn("Traceback", r.stderr)

    def test_both_sides_empty_refuses_not_zerodivision(self):
        with tempfile.TemporaryDirectory() as td:
            r = run_dir(td, [], [])
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("empty output_ids pair", r.stderr)
        self.assertNotIn("Traceback", r.stderr)
        self.assertNotIn("identical=", r.stdout)

    def test_non_list_output_ids_refuses_with_a_message(self):
        for raw in ('{"per_prompt": [{"output_ids": null}]}',
                    '{"per_prompt": [{"output_ids": 5}]}',
                    '{"per_prompt": [5]}',
                    '["not", "an", "object"]'):
            with self.subTest(raw=raw), tempfile.TemporaryDirectory() as td:
                r = run_dir(td, [1, 2, 3], None, raw_on=raw)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("unreadable receipt pair", r.stderr)
            self.assertNotIn("Traceback", r.stderr)

    def test_non_utf8_receipt_refuses_with_a_message(self):
        with tempfile.TemporaryDirectory() as td:
            with open(os.path.join(td, "a-ctl.json"), "w") as f:
                json.dump({"per_prompt": [{"output_ids": [1, 2, 3]}]}, f)
            with open(os.path.join(td, "b-on.json"), "wb") as f:
                f.write(b'\xff\xfe{"per_prompt"')
            r = subprocess.run(
                [sys.executable, str(TOOL), td],
                capture_output=True, text=True, check=False)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("unreadable receipt pair", r.stderr)
        self.assertNotIn("Traceback", r.stderr)

    def test_a_bad_dir_does_not_hide_the_dirs_after_it(self):
        with tempfile.TemporaryDirectory() as bad, \
                tempfile.TemporaryDirectory() as good:
            run_dir(bad, [1, 2, 3], [1, 2])
            run_dir(good, [1, 2, 3], [1, 2, 3])
            r = subprocess.run(
                [sys.executable, str(TOOL), bad, good],
                capture_output=True, text=True, check=False)
        self.assertEqual(r.returncode, 1)
        self.assertIn("output length mismatch", r.stderr)
        self.assertIn("len=3 identical=3", r.stdout)

    def test_missing_directory_is_still_a_silent_skip(self):
        with tempfile.TemporaryDirectory() as td:
            r = subprocess.run(
                [sys.executable, str(TOOL), os.path.join(td, "nope")],
                capture_output=True, text=True, check=False)
        self.assertEqual(r.returncode, 0)
        self.assertEqual(r.stdout, "")


if __name__ == "__main__":
    unittest.main()
