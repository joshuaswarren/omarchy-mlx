"""bench_linalg must refuse a CPU-only runtime (wBM CHANGES negative control).

On a host whose mlx has no Vulkan device, main() must exit 2 with an
explanation instead of emitting gpu_ms/speedup rows measured on the CPU arm.
"""
import importlib.util
import pathlib
import sys
import types

import pytest

SCRIPT = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "bench_linalg.py"


def _load_bench():
    spec = importlib.util.spec_from_file_location("bench_linalg_under_test", SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_refuses_cpu_only_device(monkeypatch, capsys):
    mod = _load_bench()
    fake_mx = types.SimpleNamespace(default_device=lambda: "Device(cpu, 0)",
                                    __version__="0.0-test")
    monkeypatch.setitem(sys.modules, "mlx.core", fake_mx)
    rc = mod.main(["--select", "cholesky:64x64", "--repeats", "1"])
    assert rc == 2
    err = capsys.readouterr().err
    assert "CPU-only" in err and "Device(cpu, 0)" in err


def test_passes_gpu_device(monkeypatch):
    mod = _load_bench()
    fake_mx = types.SimpleNamespace(default_device=lambda: "Device(gpu, 0)",
                                    __version__="0.0-test")
    monkeypatch.setitem(sys.modules, "mlx.core", fake_mx)
    # Reach past the guard: provenance import will fail in this bare env, and
    # that is fine — the contract under test is only that the guard did NOT
    # fire. ImportError proves we got past the CPU refusal.
    with pytest.raises(Exception) as exc:
        mod.main(["--select", "cholesky:64x64", "--repeats", "1"])
    assert not (isinstance(exc.value, SystemExit) and exc.value.code == 2)
