"""Unit tests for tools.kernel_recheck.check_doc_table — the CI guard over the
GPU status table in docs/custom-kernel-inventory.md. The guard itself had no
test: a vacuous check there (say, a counts line compared to itself) would
silently re-open the 2026-10-08 drift class — overlapping buckets, duplicate
kernels, a counts line that no longer sums — that the guard exists to prevent.
Each case feeds a synthetic doc to main() and asserts the verdict and message."""
import sys

from tools.kernel_recheck import check_doc_table

ORDER = ("PASS", "WRONG", "COMPILE-FAIL", "REFUSED")


def _doc(statuses, counts_line=None, names=None):
    names = names or [f"kern_{i:02d}" for i in range(len(statuses))]
    rows = "".join(f"| `{n}` | {s} | note |\n" for n, s in zip(names, statuses))
    if counts_line is None:
        c = {s: statuses.count(s) for s in ORDER}
        counts_line = (f"**Counts: {c['PASS']} PASS / {c['WRONG']} WRONG / "
                       f"{c['COMPILE-FAIL']} COMPILE-FAIL / {c['REFUSED']} "
                       f"REFUSED = {len(statuses)}**")
    return rows + "\n" + counts_line + "\n" if counts_line else rows


def _run(tmp_path, monkeypatch, capsys, text):
    path = tmp_path / "inventory.md"
    path.write_text(text)
    monkeypatch.setattr(sys, "argv", ["check_doc_table.py", str(path)])
    return check_doc_table.main(), capsys.readouterr().out


def test_a_consistent_table_passes(tmp_path, monkeypatch, capsys):
    code, out = _run(tmp_path, monkeypatch, capsys,
                     _doc(["PASS"] * 24 + ["WRONG", "REFUSED"]))
    assert code == 0
    assert "OK: 26 rows, 24 PASS, 1 WRONG, 0 COMPILE-FAIL, 1 REFUSED" in out


def test_a_short_table_fails(tmp_path, monkeypatch, capsys):
    code, out = _run(tmp_path, monkeypatch, capsys, _doc(["PASS"] * 25))
    assert code == 1
    assert "expected 26 rows, got 25" in out


def test_a_duplicated_kernel_fails(tmp_path, monkeypatch, capsys):
    names = [f"kern_{i:02d}" for i in range(26)]
    names[25] = names[0]
    code, out = _run(tmp_path, monkeypatch, capsys, _doc(["PASS"] * 26, names=names))
    assert code == 1
    assert "duplicate kernel names: kern_00" in out


def test_a_counts_line_that_ignores_the_rows_fails(tmp_path, monkeypatch, capsys):
    code, out = _run(tmp_path, monkeypatch, capsys, _doc(
        ["PASS"] * 25 + ["WRONG"],
        counts_line="**Counts: 26 PASS / 0 WRONG / 0 COMPILE-FAIL / 0 REFUSED = 26**"))
    assert code == 1
    assert "counts line [26, 0, 0, 0] != row tallies [25, 1, 0, 0]" in out


def test_a_counts_line_with_a_drifted_total_fails(tmp_path, monkeypatch, capsys):
    # the four numbers match the rows; only the "= N" tail drifted. This passed
    # before the fix: the tail was captured by the regex but never compared.
    code, out = _run(tmp_path, monkeypatch, capsys, _doc(
        ["PASS"] * 26,
        counts_line="**Counts: 26 PASS / 0 WRONG / 0 COMPILE-FAIL / 0 REFUSED = 25**"))
    assert code == 1
    assert "counts line reads = 25, expected = 26" in out
    assert "counts line [26, 0, 0, 0] != row tallies" not in out
    assert "counts line sums to" not in out


def test_a_missing_counts_line_fails(tmp_path, monkeypatch, capsys):
    code, out = _run(tmp_path, monkeypatch, capsys, _doc(["PASS"] * 26, counts_line=""))
    assert code == 1
    assert "counts line '**Counts: ... = 26**' not found" in out
