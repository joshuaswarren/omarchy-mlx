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


def _stub_mlx(monkeypatch, device):
    """Stub both `mlx` and `mlx.core` so the test runs with no real mlx.

    `import mlx.core as mx` needs the parent package to exist and carry the
    `core` attribute, or the import system falls back to searching for a real
    submodule (ModuleNotFoundError on hosts without mlx).
    """
    fake_mx = types.ModuleType("mlx.core")
    fake_mx.default_device = lambda: device
    fake_mx.__version__ = "0.0-test"
    fake_pkg = types.ModuleType("mlx")
    fake_pkg.core = fake_mx
    fake_pkg.__version__ = "0.0-test"
    monkeypatch.setitem(sys.modules, "mlx", fake_pkg)
    monkeypatch.setitem(sys.modules, "mlx.core", fake_mx)
    return fake_mx


def _load_bench():
    spec = importlib.util.spec_from_file_location("bench_linalg_under_test", SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_refuses_cpu_only_device(monkeypatch, capsys):
    mod = _load_bench()
    _stub_mlx(monkeypatch, "Device(cpu, 0)")
    rc = mod.main(["--select", "cholesky:64x64", "--repeats", "1"])
    assert rc == 2
    err = capsys.readouterr().err
    assert "CPU-only" in err and "Device(cpu, 0)" in err


def test_passes_gpu_device(monkeypatch):
    mod = _load_bench()
    mx = _stub_mlx(monkeypatch, "Device(gpu, 0)")
    # Keep the guard chain deterministic on hosts without mlx_provenance:
    # stub the import and the resolver so the only thing that can raise is
    # the sentinel below.
    fake_prov = types.ModuleType("mlx_provenance")
    monkeypatch.setitem(sys.modules, "mlx_provenance", fake_prov)
    monkeypatch.setattr(mod, "provenance_resolver",
                        lambda mlxp, system: (lambda: {"verified": "match",
                                                       "mismatch": None}))
    # Sentinel: main() must get PAST the guard. The first line after the
    # guard chain that needs more than the stub is `cpu_stream = mx.cpu`;
    # the stub deliberately omits it, so AttributeError is the marker that
    # the refusal did not fire. (No Exception-shaped shortcut: only this
    # exact error counts.)
    with pytest.raises(AttributeError):
        mod.main(["--select", "cholesky:64x64", "--repeats", "1"])
    assert not hasattr(mx, "cpu")
