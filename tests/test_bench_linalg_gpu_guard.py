"""bench_linalg must not time the CPU arm as the GPU (wBM, #2697).

On a CPU-only MLX (upstream mlx with mlx-cpu) the default device is the
CPU, so both arms would run the same CPU kernels and the "speedup" would
be noise around 1. main() must report every leg as gpu-refused, write no
gpu_ms or speedup, and exit 3.

main() imports mlx.core and mlx_provenance. Every test replaces both in
sys.modules, with the same core module on the parent package, so the
outcome is the same whether MLX is absent, installed, or already imported
by something else. The GPU test asserts a specific call after the guard:
measure_leg runs once per selected leg.
"""
import importlib.util
import json
import pathlib
import sys
import types

import pytest

SCRIPT = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "bench_linalg.py"
ARGV = ["--select", "cholesky:64x64", "--select", "svd:3x3", "--repeats", "1"]
SELECTED = [("cholesky", (64, 64)), ("svd", (3, 3))]
TIMING_FIELDS = ("gpu_ms", "cpu_ms", "speedup")


def _mlx_modules(device, metal_available=None, gpu=None):
    """A fake mlx package pair: `mlx` carrying `mlx.core` as its attribute."""
    core = types.ModuleType("mlx.core")
    core.__version__ = "0.0-test"
    core.default_device = lambda: device
    core.cpu = "cpu-stream"
    if gpu is not None:
        core.gpu = gpu
    if metal_available is not None:
        core.metal = types.SimpleNamespace(is_available=lambda: metal_available)
    package = types.ModuleType("mlx")
    package.__version__ = "0.0-test"
    package.core = core
    return package, core


def _load_bench():
    spec = importlib.util.spec_from_file_location("bench_linalg_under_test", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run(monkeypatch, device, preloaded=None, metal_available=None, system="Linux",
         argv=None, gpu=None, verified="match"):
    """Run main() on the fake mlx; return (rc, timed_legs, stdout records)."""
    monkeypatch.setattr("platform.system", lambda: system)
    if preloaded is not None:
        # An MLX some earlier import left in sys.modules, with the opposite
        # device from the one under test.
        package, core = _mlx_modules(*preloaded)
        monkeypatch.setitem(sys.modules, "mlx", package)
        monkeypatch.setitem(sys.modules, "mlx.core", core)
        assert sys.modules["mlx"].core is sys.modules["mlx.core"]
    package, core = _mlx_modules(device, metal_available, gpu)
    monkeypatch.setitem(sys.modules, "mlx", package)
    monkeypatch.setitem(sys.modules, "mlx.core", core)
    provenance = types.ModuleType("mlx_provenance")
    provenance.resolver_calls = []
    provenance.native_provenance = provenance.installed_provenance = (
        lambda: provenance.resolver_calls.append("resolved")
        or {"verified": verified, "mismatch": None if verified == "match" else "stale build"})
    monkeypatch.setitem(sys.modules, "mlx_provenance", provenance)
    bench = _load_bench()
    timed = []

    def measure_leg(mx, op, shape, repeats, cpu_stream):
        timed.append((op, shape, cpu_stream))
        record = bench.leg_record(op, shape)
        record["status"] = "measured"
        return record

    monkeypatch.setattr(bench, "measure_leg", measure_leg)
    rc = bench.main(list(argv if argv is not None else ARGV))
    return rc, timed, provenance.resolver_calls


def _records(captured):
    return [json.loads(line) for line in captured.out.splitlines()]


def test_cpu_only_runtime_is_refused(monkeypatch, capsys):
    rc, timed, _ = _run(monkeypatch, "Device(cpu, 0)")
    captured = capsys.readouterr()
    assert rc == 3
    assert timed == [], "no leg may be timed without a GPU"
    records = _records(captured)
    assert records[0]["kind"] == "provenance"
    assert [(r["op"], tuple(r["shape"])) for r in records[1:]] == SELECTED
    for record in records[1:]:
        assert record["status"] == "gpu-refused"
        assert "no GPU device" in record["gpu_error"]
        assert "Device(cpu, 0)" in record["gpu_error"]
        assert all(record[field] is None for field in TIMING_FIELDS), record
    assert "no GPU device" in captured.err and "Device(cpu, 0)" in captured.err


def test_cpu_refusal_overwrites_stale_out_file(monkeypatch, capsys, tmp_path):
    # wBM: --out must be rewritten on the refusal path; a file left by an
    # earlier successful run must not survive as if it were this run's data.
    out = tmp_path / "stale.jsonl"
    out.write_text('{"status": "measured", "gpu_ms": 1.0}\n', encoding="utf-8")
    rc, timed, _ = _run(monkeypatch, "Device(cpu, 0)",
                        argv=ARGV + ["--out", str(out)])
    assert rc == 3 and timed == []
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert rows[0]["kind"] == "provenance"
    assert [(r["op"], tuple(r["shape"])) for r in rows[1:]] == SELECTED
    assert all(r["status"] == "gpu-refused" for r in rows[1:])
    assert not any('"measured"' in line for line in out.read_text().splitlines())


def test_unavailable_metal_is_refused(monkeypatch, capsys):
    rc, timed, _ = _run(monkeypatch, "Device(gpu, 0)", metal_available=False,
                        system="Darwin")
    captured = capsys.readouterr()
    assert rc == 3
    assert timed == []
    records = _records(captured)[1:]
    assert len(records) == len(SELECTED)
    assert all(r["status"] == "gpu-refused" for r in records)
    assert all("Metal" in r["gpu_error"] for r in records)
    assert all(r["gpu_ms"] is None and r["speedup"] is None for r in records)


def test_gpu_runtime_times_every_selected_leg(monkeypatch, capsys):
    rc, timed, resolver_calls = _run(monkeypatch, "Device(gpu, 0)")
    records = _records(capsys.readouterr())
    assert rc == 0
    assert timed == [(op, shape, "cpu-stream") for op, shape in SELECTED]
    assert resolver_calls == ["resolved"]
    assert [r["status"] for r in records[1:]] == ["measured"] * len(SELECTED)
    assert records[0]["kind"] == "provenance"


def test_available_metal_is_not_a_refusal(monkeypatch):
    rc, timed, _ = _run(monkeypatch, "Device(gpu, 0)", metal_available=True,
                        system="Darwin")
    assert rc == 0 and len(timed) == len(SELECTED)


def test_linux_metal_false_is_not_a_refusal(monkeypatch):
    # wBM regression: on Linux builds mx.metal exists and reports False even
    # when the default Vulkan GPU works. The Metal probe is Darwin-only, so
    # this must reach the timed legs.
    rc, timed, _ = _run(monkeypatch, "Device(gpu, 0)", metal_available=False,
                        system="Linux")
    assert rc == 0 and len(timed) == len(SELECTED)


@pytest.mark.parametrize(
    "preloaded, device, refused",
    [
        (("Device(cpu, 0)", False), "Device(gpu, 0)", False),
        (("Device(gpu, 0)", True), "Device(cpu, 0)", True),
    ],
    ids=["preloaded-cpu-run-gpu", "preloaded-gpu-run-cpu"],
)
def test_the_verdict_follows_the_device_under_test_not_a_preloaded_mlx(
        monkeypatch, preloaded, device, refused):
    rc, timed, _ = _run(monkeypatch, device, preloaded=preloaded)
    assert (rc == 3 and timed == []) if refused else (rc == 0 and len(timed) == 2)


def test_a_refusal_record_is_never_a_timing():
    bench = _load_bench()
    records = bench.refusal_records(SELECTED, "no GPU device: the default device is Device(cpu, 0)")
    assert [(r["op"], tuple(r["shape"])) for r in records] == SELECTED
    for record in records:
        assert record["status"] == "gpu-refused"
        assert all(record[field] is None for field in TIMING_FIELDS)


class _OpaqueDevice:
    """A device whose printed form does not name its type."""

    def __init__(self, type_name):
        self.type = type_name

    def __repr__(self):
        return "<device>"


def test_device_type_decides_when_the_attributes_exist(monkeypatch):
    # mx.default_device().type == mx.gpu's type is the comparison the
    # printed device only stands in for.
    gpu = types.SimpleNamespace(type="DeviceType.gpu")
    rc, timed, _ = _run(monkeypatch, _OpaqueDevice("DeviceType.gpu"), gpu=gpu)
    assert rc == 0 and len(timed) == len(SELECTED)
    rc, timed, _ = _run(monkeypatch, _OpaqueDevice("DeviceType.cpu"), gpu=gpu)
    assert rc == 3 and timed == []


def test_provenance_mismatch_rewrites_a_stale_out_file(monkeypatch, tmp_path):
    out = tmp_path / "stale.jsonl"
    out.write_text('{"status": "measured", "gpu_ms": 1.0}\n', encoding="utf-8")
    rc, timed, _ = _run(monkeypatch, "Device(gpu, 0)", verified="mismatch",
                        argv=ARGV + ["--require-provenance", "--out", str(out)])
    assert rc == 4 and timed == []
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [row["kind"] for row in rows] == ["provenance"]
    assert rows[0]["binaries"]["verified"] == "mismatch"
