"""tools/gen-receipt-index.py: the preserved-description baseline fails closed.

existing_descriptions reads main's index with `git show`. A failed read used
to return {} silently, so main() then wrote every heading-less directory's
description as its dirname - the degradation the tool exists to prevent.
"""
import importlib.util
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location(
    "gen_receipt_index", REPO / "tools" / "gen-receipt-index.py")
gri = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gri)


def test_baseline_fetch_failure_is_refused(monkeypatch):
    def fail(*a, **_k):
        return subprocess.CompletedProcess(a[0] if a else [], 128, "", "fatal: bad revision")
    monkeypatch.setattr(subprocess, "run", fail)
    with pytest.raises(SystemExit):
        gri.existing_descriptions()


def test_baseline_fetch_oserror_is_refused(monkeypatch):
    def fail(*_a, **_k):
        raise FileNotFoundError("git")
    monkeypatch.setattr(subprocess, "run", fail)
    with pytest.raises(SystemExit):
        gri.existing_descriptions()


def test_baseline_parses_curated_descriptions(monkeypatch):
    readme = ("# Receipt index\n\n"
              "- [2026-12-09-a](2026-12-09-a/) — a real description\n"
              "- [2026-12-08-b](2026-12-08-b/) — | fragment row skipped\n")
    def ok(*_a, **_k):
        return subprocess.CompletedProcess([], 0, readme, "")
    monkeypatch.setattr(subprocess, "run", ok)
    assert gri.existing_descriptions() == {"2026-12-09-a": "a real description"}
