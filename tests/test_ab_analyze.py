#!/usr/bin/env python3
"""Tests for tools/dfuse/ab_analyze.py: rounds pair by number, not file position,
partial cells and one-sided rounds are skipped loudly, and the numerics gate lines
print what the pair actually compared. Pure CPU over synthetic results dirs."""

import contextlib
import importlib.util
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPT = HERE.parent / "tools" / "dfuse" / "ab_analyze.py"
_spec = importlib.util.spec_from_file_location("ab_analyze", SCRIPT)
assert _spec is not None and _spec.loader is not None
ab_analyze = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ab_analyze)


def cell(rate: float | None = 100.0, dig="d", toks=None):
    body = {}
    if rate is not None:
        body["decode_tok_rate"] = {"median": rate}
    body["ordered_records_sha256"] = dig
    body["per_prompt"] = [{"output_ids": t} for t in (toks if toks is not None else [])]
    return json.dumps(body)


class LabelTests(unittest.TestCase):
    def test_depth_round_kind_model_names(self):
        m = ab_analyze.LABEL.match("d512-r1-ctl0")
        self.assertEqual(m.groups(), ("512", "1", "ctl", "0"))
        self.assertEqual(
            ab_analyze.LABEL.match("d128-r10-on4b").groups(), ("128", "10", "on", "4b")
        )
        # three-char model suffixes are real (13b); the old \d\w? silently dropped them
        self.assertEqual(
            ab_analyze.LABEL.match("d64-r2-neu13b").groups(), ("64", "2", "neu", "13b")
        )
        self.assertIsNone(ab_analyze.LABEL.match("d512-r1-ctl"))
        self.assertIsNone(ab_analyze.LABEL.match("notes"))


class AbAnalyzeTests(unittest.TestCase):
    def run_analyze(self, dirs):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            ab_analyze.main([str(d) for d in dirs])
        return buf.getvalue()

    def test_rounds_pair_by_number_even_when_the_globs_sort_differently(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            a, b = root / "a", root / "b"
            a.mkdir()
            b.mkdir()
            # control rounds land in sorted order; the on rounds in the other dir
            # are written so r2 sorts before r1, and the old positional pairing
            # would have paired ctl r1 with on r2 (+90/-90 deltas)
            (a / "d512-r1-ctl0.json").write_text(cell(100.0, "d1", [[1, 2, 3]]))
            (a / "d512-r2-ctl0.json").write_text(cell(200.0, "d2", [[4, 5, 6]]))
            (b / "d512-r2-on0.json").write_text(cell(190.0, "d2", [[4, 5, 9]]))
            (b / "d512-r1-on0.json").write_text(cell(110.0, "d1", [[1, 2, 3]]))
            out = self.run_analyze([a, b])
            self.assertIn("pair r1: on=110.00 ctl=100.00 delta=+10.00%", out)
            self.assertIn("pair r2: on=190.00 ctl=200.00 delta=-5.00%", out)

    def test_duplicate_round_arm_refuses_ambiguous_comparison(self):
        for arm in ("ctl", "on", "neu"):
            with self.subTest(arm=arm), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                a, b = root / "a", root / "b"
                a.mkdir()
                b.mkdir()
                (a / "d512-r1-ctl0.json").write_text(cell(100.0, "baseline", [[1]]))
                (a / "d512-r1-on0.json").write_text(cell(110.0, "baseline", [[1]]))
                name = f"d512-r1-{arm}0.json"
                if arm == "neu":
                    (a / name).write_text(cell(105.0))
                (b / name).write_text(cell(900.0, "other-run", [[9]]))

                result = subprocess.run([sys.executable, str(SCRIPT), str(a), str(b)],
                                        capture_output=True, text=True, timeout=10)
                self.assertEqual(result.returncode, 1)
                self.assertEqual(result.stdout, "")
                self.assertIn("ambiguous receipt", result.stderr)
                self.assertIn(str(a / name), result.stderr)
                self.assertIn(str(b / name), result.stderr)
                self.assertNotIn("Traceback", result.stderr)

    def test_duplicate_round_from_prefixed_filenames_in_same_directory_refuses(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "d512-r1-ctl0.json").write_text(cell(100.0))
            (root / "retry-d512-r1-ctl0.json").write_text(cell(99.0))
            (root / "d512-r1-on0.json").write_text(cell(110.0))
            result = subprocess.run([sys.executable, str(SCRIPT), str(root)],
                                    capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 1)
            self.assertEqual(result.stdout, "")
            self.assertIn("retry-d512-r1-ctl0.json", result.stderr)

    def test_same_directory_supplied_twice_does_not_reweight_rounds(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "d512-r1-ctl0.json").write_text(cell(100.0))
            (root / "d512-r1-on0.json").write_text(cell(110.0))
            self.assertEqual(self.run_analyze([root]), self.run_analyze([root, root / "."]))

    def test_partial_duplicate_does_not_hide_the_completed_cell(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "d512-r1-ctl0.json").write_text(cell(100.0))
            (root / "d512-r1-on0.json").write_text(cell(110.0))
            (root / "retry-d512-r1-on0.json").write_text(cell(rate=None))
            self.assertIn("pair r1: on=110.00 ctl=100.00 delta=+10.00%", self.run_analyze([root]))

    def test_round_numbers_can_repeat_across_models_and_depths(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for model, depth in (("0", 512), ("0", 128), ("4b", 512)):
                (root / f"d{depth}-r1-ctl{model}.json").write_text(cell(100.0))
                (root / f"d{depth}-r1-on{model}.json").write_text(cell(110.0))
            out = self.run_analyze([root])
            self.assertEqual(out.count("pair r1: on=110.00 ctl=100.00 delta=+10.00%"), 3)


    def test_a_round_on_one_side_only_is_skipped_loudly(self):
        with tempfile.TemporaryDirectory() as td:
            a = Path(td) / "a"
            a.mkdir()
            (a / "d512-r1-ctl0.json").write_text(cell(100.0))
            (a / "d512-r2-ctl0.json").write_text(cell(200.0))
            (a / "d512-r3-on0.json").write_text(cell(300.0))
            out = self.run_analyze([a])
            self.assertIn("round r3: exists only on the on side", out)
            self.assertNotIn("pair r3", out)

    def test_a_partial_cell_never_kills_the_run(self):
        with tempfile.TemporaryDirectory() as td:
            a = Path(td) / "a"
            a.mkdir()
            (a / "d512-r1-on0.json").write_text(cell(rate=None, toks=[[1]]))
            (a / "d512-r1-ctl0.json").write_text(cell(100.0))
            out = self.run_analyze([a])
            self.assertIn("n_ctl=1 n_on=0", out)
            self.assertIn("round r1: exists only on the ctl side", out)

    def test_a_zero_ctl_rate_is_skipped_without_dividing(self):
        with tempfile.TemporaryDirectory() as td:
            a = Path(td) / "a"
            a.mkdir()
            (a / "d512-r1-ctl0.json").write_text(cell(0.0))
            (a / "d512-r1-on0.json").write_text(cell(5.0))
            out = self.run_analyze([a])
            self.assertIn("ctl rate is 0 - no delta, skipped", out)

    def test_digest_flags_and_overlap_percentages(self):
        with tempfile.TemporaryDirectory() as td:
            a = Path(td) / "a"
            a.mkdir()
            (a / "d512-r1-ctl0.json").write_text(cell(100.0, "x", [[1, 2, 3, 4]]))
            (a / "d512-r1-on0.json").write_text(cell(110.0, "x", [[1, 2, 3, 4]]))
            (a / "d512-r2-ctl0.json").write_text(cell(100.0, "y", [[1, 2, 3]]))
            (a / "d512-r2-on0.json").write_text(cell(110.0, "z", [[9, 2, 3]]))
            out = self.run_analyze([a])
            self.assertIn("digests_SAME", out)
            self.assertIn("digests_DIFF", out)
            self.assertIn("greedy_ident=100.00%", out)
            self.assertIn("greedy_ident=66.67%", out)
            self.assertIn("all_digests_same=False", out)

    def test_empty_tokens_print_as_zero_overlap_not_a_crash(self):
        with tempfile.TemporaryDirectory() as td:
            a = Path(td) / "a"
            a.mkdir()
            (a / "d512-r1-ctl0.json").write_text(cell(100.0, "x", []))
            (a / "d512-r1-on0.json").write_text(cell(110.0, "x", [[1]]))
            out = self.run_analyze([a])
            self.assertIn("greedy_ident=0.00%", out)

    def test_missing_or_shortened_outputs_do_not_claim_identity(self):
        with tempfile.TemporaryDirectory() as td:
            a = Path(td)
            (a / "d512-r1-ctl0.json").write_text(cell(100.0, "", [[]]))
            (a / "d512-r1-on0.json").write_text(cell(110.0, "", [[]]))
            (a / "d512-r2-ctl0.json").write_text(cell(100.0, "a", [[1, 2, 3, 4]]))
            (a / "d512-r2-on0.json").write_text(cell(110.0, "b", [[1, 2, 3]]))
            for rnd, (ctl, on) in enumerate((("", "b"), ("a", "")), 3):
                (a / f"d512-r{rnd}-ctl0.json").write_text(cell(100.0, ctl, [[1]]))
                (a / f"d512-r{rnd}-on0.json").write_text(cell(110.0, on, [[1]]))
            out = self.run_analyze([a])
            self.assertEqual(out.count("digests_MISSING"), 3)
            self.assertIn("greedy_ident=0.00% digests_MISSING", out)
            self.assertIn("greedy_ident=75.00% digests_DIFF", out)
            self.assertIn("greedy_min_ident=0.00% all_digests_same=False", out)

    def test_disjoint_ranges_and_neu_median_lines(self):
        with tempfile.TemporaryDirectory() as td:
            a = Path(td) / "a"
            a.mkdir()
            (a / "d512-r1-ctl0.json").write_text(cell(100.0))
            (a / "d512-r2-ctl0.json").write_text(cell(110.0))
            (a / "d512-r1-on0.json").write_text(cell(150.0))
            (a / "d512-r2-on0.json").write_text(cell(160.0))
            (a / "d512-r1-neu0.json").write_text(cell(120.0))
            out = self.run_analyze([a])
            self.assertIn("ranges_disjoint=True", out)
            self.assertIn("NEU med=120.00 n=1", out)

    def test_main_without_argv_reads_sys_argv(self):
        with tempfile.TemporaryDirectory() as td:
            a = Path(td) / "a"
            a.mkdir()
            (a / "d512-r1-ctl0.json").write_text(cell(100.0))
            (a / "d512-r1-on0.json").write_text(cell(110.0))
            old = sys.argv
            sys.argv = ["ab_analyze.py", str(a)]
            try:
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    ab_analyze.main()
            finally:
                sys.argv = old
            self.assertIn("pair r1", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
