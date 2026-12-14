"""Unit tests for tools.kernel_recheck.run.gpu's exit contract on an empty run.
gpu(only=...) filters defs.SPECS by exact name; a typo'd --kernel filter matched
nothing, ran zero kernels, printed SUMMARY total=0 — and returned 0, the same
exit code as a clean recheck, so a scripted or CI gate read "nothing verified"
as "all verified". An empty run must fail closed like single()'s "anything
else" (exit 1)."""
import pytest

from tools.kernel_recheck.run import gpu


@pytest.fixture(autouse=True)
def _stderr_to_tmp(tmp_path, monkeypatch):
    monkeypatch.setenv("KERNEL_RECHECK_STDERR", str(tmp_path / "stderr"))


def test_a_filter_matching_nothing_fails_closed(capsys):
    assert gpu(only="no_such_kernel_zzz") == 1
    assert "no kernels matched" in capsys.readouterr().out


def test_a_filter_matching_nothing_prints_total_zero(capsys):
    gpu(only="no_such_kernel_zzz")
    assert "total=0" in capsys.readouterr().out
