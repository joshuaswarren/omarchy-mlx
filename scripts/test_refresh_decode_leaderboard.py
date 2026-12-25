"""The leaderboard tok/s fields: "~" is legal on either column per the TSV
header, and a zero, non-numeric or non-finite value must be reported as a
problem, not crash the refresh or silently rank a row by a meaningless ratio.
"""
import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent))

import refresh_decode_leaderboard as lb  # noqa: E402

DOC_TEXT = ("intro <!-- LEADERBOARD:BEGIN -->\n| stale |\n"
            "<!-- LEADERBOARD:END --> outro\n")


class TokValueTest(unittest.TestCase):
    def test_tilde_prefix_is_legal_on_either_column(self):
        # the TSV header marks "~" approximate on both fields; only the macOS
        # column tolerated it before, so a "~"-linux row crashed float()
        self.assertEqual(lb.tok_value("~3.38"), 3.38)
        self.assertEqual(lb.tok_value("3.38"), 3.38)

    def test_non_finite_or_non_positive_or_junk_is_none(self):
        for text in ("0", "~0", "-2", "nan", "inf", "-inf", "abc", "", "~", "1e999"):
            self.assertIsNone(lb.tok_value(text), text)


class CheckModeTest(unittest.TestCase):
    def _run_check(self, rows):
        """main() --check against a synthetic TSV+doc; -> (exit, stdout)."""
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            receipt = tmp / "r.md"
            receipt.write_text("a receipt")
            (tmp / "doc.md").write_text(DOC_TEXT)
            tsv = tmp / "rows.tsv"
            tsv.write_text("\n".join(
                "\t".join([mac, linux, macos, "2B", "-", str(receipt), "n", verify])
                for mac, linux, macos, verify in rows) + "\n")
            out = io.StringIO()
            with patch.object(lb, "TSV", tsv), \
                 patch.object(lb, "DOC", tmp / "doc.md"), \
                 patch.object(lb, "PRIVATE", tmp), \
                 patch.object(sys, "argv", ["x", "--check"]), \
                 contextlib.redirect_stdout(out):
                code = lb.main()
            return code, out.getvalue()

    def test_tilde_linux_row_ranks_instead_of_crashing(self):
        code, out = self._run_check([("M9", "~1.0", "2.0", "0")])
        self.assertEqual(code, 1)  # the doc table still differs, that is fine
        self.assertNotIn("tok/s", out)
        self.assertIn("1 rows checked", out)

    def test_zero_nan_and_junk_toks_are_problems_not_crashes(self):
        code, out = self._run_check([
            ("M9a", "1.0", "0", "0"),     # was ZeroDivisionError
            ("M9b", "nan", "2.0", "0"),   # was a silently nan-ranked row
            ("M9c", "abc", "2.0", "0"),   # was ValueError
            ("M9d", "1.0", "-", "0"),     # no pair: unranked, not a problem
        ])
        self.assertEqual(code, 1)
        for mac in ("M9a", "M9b", "M9c"):
            self.assertIn(f"{mac} (2B): tok/s fields must be finite positive", out)
        self.assertNotIn("M9d (2B): tok/s", out)


if __name__ == "__main__":
    unittest.main()
