"""patch_recount: hunk-body markers must not truncate a hunk's counts.

The body scanner stopped at any line starting with '--- ', so a REMOVED
line whose content begins with dashes ('--- a/removed.txt' inside a
hunk body) ended the hunk early: its header count came out short, the
remaining body lines were preserved under a now-wrong header, and every
following hunk's new_start desynced through the wrong cumulative added
count. The '\\ No newline at end of file' marker was counted as content
on both sides, inflating both counts by one per marker.
"""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TOOL = Path(__file__).resolve().parent.parent / "tools/patch_recount.py"


def run(patch_text):
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "p.diff")
        with open(p, "w") as f:
            f.write(patch_text)
        r = subprocess.run([sys.executable, str(TOOL), p],
                           capture_output=True, text=True, check=False)
        with open(p) as f:
            out = f.read()
        return r, out


class PatchRecountBodyMarkers(unittest.TestCase):
    def test_removed_line_starting_with_dashes_stays_in_the_hunk(self):
        _, out = run(
            "--- a/x.txt\n"
            "+++ b/x.txt\n"
            "@@ -1,4 +1,4 @@\n"
            " alpha\n"
            "--- a/removed.txt\n"
            "+beta\n"
            " gamma\n")
        self.assertIn("@@ -1,3 +1,3 @@", out)
        self.assertIn("--- a/removed.txt\n", out)
        self.assertNotIn("@@ -1,1 +1,1 @@", out)
        self.assertNotIn("@@ -10,3 +10,3 @@", out)

    def test_second_hunk_new_start_survives_dash_content(self):
        # hunk 1: alpha ctx, removed-line ctx, +beta added, gamma ctx
        # -> oc=3, nc=3, net 0 -> the next hunk's new start stays 10.
        # (On the broken tool this read -1,1 and the marker line ended the
        # hunk, desyncing everything after.)
        _, out = run(
            "--- a/x.txt\n"
            "+++ b/x.txt\n"
            "@@ -1,4 +1,4 @@\n"
            " alpha\n"
            "--- a/removed.txt\n"
            "+beta\n"
            " gamma\n"
            "@@ -10,3 +10,3 @@\n"
            " one\n"
            " two\n"
            " three\n")
        self.assertIn("@@ -1,3 +1,3 @@", out)
        self.assertIn("@@ -10,3 +10,3 @@", out)

    def test_no_newline_marker_counts_as_neither_side(self):
        _, out = run(
            "--- a/x.txt\n"
            "+++ b/x.txt\n"
            "@@ -1,3 +1,4 @@\n"
            " one\n"
            "+two\n"
            "\\ No newline at end of file\n"
            " three\n")
        self.assertIn("@@ -1,2 +1,3 @@", out)
        self.assertIn("\\ No newline at end of file\n", out)

    def test_real_file_header_pair_still_resets_and_recounts(self):
        _, out = run(
            "--- a/x.txt\n"
            "+++ b/x.txt\n"
            "@@ -1,2 +1,2 @@\n"
            " one\n"
            "-old\n"
            "+new\n"
            "--- a/y.txt\n"
            "+++ b/y.txt\n"
            "@@ -5,2 +5,2 @@\n"
            " body\n"
            " lines\n")
        self.assertIn("@@ -1,2 +1,2 @@", out)
        self.assertIn("--- a/y.txt\n", out)
        self.assertIn("@@ -5,2 +5,2 @@", out)

    def test_plain_patch_counts_match_house_semantics(self):
        # The tool's own contract: counts are recomputed from the body, so the
        # authored '@@ -3,2 +3,2 @@' is corrected to the true '-3,3 +3,3'
        # (a ctx, -b, +c, d ctx = 3 old / 3 new). Bodies are untouched.
        patch = ("--- a/x.txt\n"
                 "+++ b/x.txt\n"
                 "@@ -3,2 +3,2 @@\n"
                 " a\n"
                 "-b\n"
                 "+c\n"
                 " d\n")
        _, out = run(patch)
        self.assertIn("@@ -3,3 +3,3 @@", out)
        self.assertIn(" a\n-b\n+c\n d\n", out)


if __name__ == "__main__":
    unittest.main()
