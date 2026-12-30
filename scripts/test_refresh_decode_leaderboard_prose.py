#!/usr/bin/env python3
"""The prose receipt-existence check, per the review ask: a document that
names one receipt that exists, one that does not, and the `receipts/...`
template text, with --check failing exactly on the missing one."""
import contextlib
import importlib.util
import io
import pathlib
import shutil
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "refresh_decode_leaderboard", HERE / "refresh_decode_leaderboard.py")
rdl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rdl)

# Equal linux/macos so the rendered ratio is 1.0 regardless of which side
# the ratio divides; verify=0 keeps the number spot-check out of the way.
ROW = "Box\t1.0\t1.0\t2B\t512\treceipts/2026-01-01-real.md\ttest row\t0"
TABLE = (
    "| Rank | Mac | Linux dec tok/s | macOS dec tok/s | ratio | "
    "2B or 4B | ctx | Receipt path |",
    "|---|---|---|---|---|---|---|---|",
    "| 1 | Box | 1.0 | 1.0 | **1.000** | 2B | 512 | "
    "receipts/2026-01-01-real.md (test row) |",
)


def render_doc(prose_before):
    return (prose_before + rdl.BEGIN + "\n" + "\n".join(TABLE) + "\n"
            + rdl.END + "\n")


class ProseReceiptCites(unittest.TestCase):
    def setUp(self):
        self._saved = (rdl.ROOT, rdl.DOC, rdl.TSV, rdl.PRIVATE, list(sys.argv))
        self.root = pathlib.Path(tempfile.mkdtemp(prefix="rdl-prose-"))
        (self.root / "receipts").mkdir()
        (self.root / "receipts" / "2026-01-01-real.md").write_text(
            "a real receipt\n")
        (self.root / "scripts").mkdir()
        rdl.ROOT = self.root
        rdl.PRIVATE = self.root / "no-private"
        rdl.TSV = self.root / "scripts" / "leaderboard_rows.tsv"
        rdl.TSV.write_text(ROW + "\n")
        rdl.DOC = self.root / "docs" / "decode-leaderboard.md"
        rdl.DOC.parent.mkdir()
        sys.argv = ["refresh_decode_leaderboard.py", "--check"]

    def tearDown(self):
        (rdl.ROOT, rdl.DOC, rdl.TSV, rdl.PRIVATE, _) = self._saved
        sys.argv = self._saved[4]
        shutil.rmtree(self.root, ignore_errors=True)

    def run_check(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = rdl.main()
        return code, out.getvalue()

    def test_missing_receipt_is_reported_and_fails_check(self):
        rdl.DOC.write_text(render_doc(
            "# decode leaderboard\n\n"
            "Cites receipts/2026-01-01-real.md, the receipts/... template "
            "placeholder, and receipts/2026-01-02-phantom.md.\n\n"))
        code, out = self.run_check()
        self.assertEqual(code, 1, out)
        self.assertIn("prose cites missing receipt: "
                      "receipts/2026-01-02-phantom.md", out)

    def test_real_receipt_and_template_text_pass(self):
        rdl.DOC.write_text(render_doc(
            "# decode leaderboard\n\n"
            "Cites receipts/2026-01-01-real.md and the receipts/... "
            "template placeholder only.\n\n"))
        code, out = self.run_check()
        self.assertEqual(code, 0, out)
        self.assertNotIn("missing receipt", out)


if __name__ == "__main__":
    unittest.main()
