# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""bench_vulkan_speedup: the matched-numbers contract of a speedup PR.

A leg measures the Vulkan GPU and logs, per workload, everything a reader
needs to judge the number: the build stamp beside its pin, the provenance
verdict, the command, the environment pins, the host placeholder, chip,
kernel, governor and boot, the Vulkan device, the procedure, the output
digest, memory and temperature. `compare` turns the legs of two sides into
a verdict, or refuses naming both sides.

No test here needs a GPU. run_leg() imports mlx.core and mlx_provenance;
each test replaces both in sys.modules with a fake whose ops advance a fake
clock, so the outcome is the same whether MLX is absent, installed, or
already imported by something else.
"""
import copy
import hashlib
import importlib.util
import json
import os
import pathlib
import random
import re
import shlex
import subprocess
import sys
import types

import pytest

SCRIPT = (pathlib.Path(__file__).resolve().parents[1] / "scripts"
          / "bench_vulkan_speedup.py")
BEFORE, AFTER = "0535e62", "1e7cb4b"
VERSION = "0.32.2.dev202609040917+" + BEFORE
WORKLOAD_IDS = ["gemv-dense", "gemm-prefill", "qgemv-4bit", "sdpa-decode"]
QUIET = {"loadavg": 0.0, "cpu_psi_avg10": 0.0}
DEFAULT_DEVICE_INFO = {
    "device_name": "Apple M1 Max", "driver": "Honeykrisp", "driver_version": "0.1",
    "driver_sha": "d" * 64, "api_version": "1.3", "vendor_id": 0x106b,
    "device_id": 0, "architecture": "honeykrisp", "stock_driver_warning": 0,
    "icd_path": "/private/path/icd.json",
}

LEG = ["--side", "before", "--expect-stamp", BEFORE, "--quick",
       "--repeats", "3", "--warmup", "1"]

# privacy_check.py blocks these in anything committed; a record is meant to
# be committed as evidence, so none may carry an account's home directory.
HOME_NAME = re.compile(r"/(?:home|Users)/[A-Za-z0-9_.-]+/")


def _home(*parts, root="home"):
    """A home-directory path for a fixture, built here so that the tree
    carries none: the rule privacy_check.py enforces on committed content."""
    return "/" + "/".join((root,) + parts)

MATCHED = {
    "schema": "vulkan-speedup/1",
    "tool": {"script": "scripts/bench_vulkan_speedup.py", "sha256": "h" * 64},
    "env_pins": {"MLX_OMARCHY_CAPS_SIM": ""},
    "host_key": "k" * 16,
    "machine": {"chip": "j314c", "compatible": ["apple,j314c", "apple,t6001"],
                "os": "Linux", "kernel": "7.1.12-lab", "governor": "performance",
                "power_source": "ac", "boot_id": "boot-1"},
    "vulkan": {"available": True, "source": "mx.device_info()",
               "device_name": "Apple M1 Max", "driver": "Honeykrisp",
               "driver_sha": "d" * 64, "architecture": "honeykrisp"},
    "procedure": {"warmup": 3, "repeats": 20, "quick": False, "profile": False},
    "build": "release",
}


# ---------------------------------------------------------------------------
# fakes
# ---------------------------------------------------------------------------

class Clock:
    def __init__(self, start=100.0):
        self.t = start

    def __call__(self):
        return self.t


class Arr:
    """A lazy array: `pending` is device work not yet submitted."""

    def __init__(self, shape, payload, pending=0.0):
        self.shape = tuple(shape)
        self.payload = payload
        self.pending = pending

    def astype(self, dtype):
        return self

    def tobytes(self):
        return self.payload


class FakeMlx:
    """mlx.core with lazy GPU-shaped ops, evaluated the way MLX evaluates.

    An op costs `dispatch` of host time when it is called and only builds
    a result that carries its device time, `costs[name]` (the first call
    of an op `first_extra` more: shader and pipeline work), plus whatever
    its inputs still carry. mx.eval moves that device time to the device
    at a host cost of `enqueue` per call; mx.synchronize waits for the
    device and nothing else. A sample that never calls mx.eval therefore
    measures graph construction alone, as it would with the real MLX."""

    def __init__(self, clock, version=VERSION, device="gpu", costs=None,
                 dispatch=0.002, enqueue=0.0, first_extra=0.0, fail=None,
                 device_info="default"):
        """device_info: "default" for the Omarchy driver's report, a dict to
        replace it, None for a build without mx.device_info(). The ops take
        the keyword-only signatures the real MLX ops take, so a call with the
        wrong keywords fails here as it would on the device."""
        costs = {} if costs is None else costs
        if device_info == "default":
            device_info = DEFAULT_DEVICE_INFO
        self.calls = []
        self.seeds = []
        self.inflight = 0.0
        seen = set()
        core = types.ModuleType("mlx.core")
        core.__version__ = version
        core.float16 = "float16"
        gpu = types.SimpleNamespace(type=lambda: "gpu")
        core.gpu = gpu
        core.default_device = lambda: (
            gpu if device == "gpu" else types.SimpleNamespace(type=lambda: "cpu"))

        def op(name, shape, deps=()):
            self.calls.append(name)
            if name == fail:
                raise RuntimeError(f"no kernel for {name}")
            clock.t += dispatch
            pending = costs.get(name, 0.010)
            if name not in seen:
                seen.add(name)
                pending += first_extra
            for dep in deps:
                pending += dep.pending  # the graph now owns the inputs' work
                dep.pending = 0.0
            return Arr(shape, name.encode(), pending)

        def normal(shape, *, loc=None, scale=None, stream=None):
            return op("normal", shape)

        def quantize(w, *, group_size=64, bits=4, mode="affine"):
            return (op("quantize", w.shape, (w,)), op("quantize", w.shape[:1]),
                    op("quantize", w.shape[:1]))

        def quantized_matmul(x, w, scales, biases, *, transpose=True,
                             group_size=64, bits=4, mode="affine", stream=None):
            return op("quantized_matmul", (x.shape[0], w.shape[0]), (x, w))

        def sdpa(q, k, v, *, scale=None, mask=None, stream=None):
            return op("sdpa", (q.shape[0], q.shape[1], q.shape[2], v.shape[3]), (q, k, v))

        def eval_(*arrays):
            self.calls.append("eval")
            clock.t += enqueue
            for array in arrays:
                self.inflight += array.pending
                array.pending = 0.0

        def synchronize(stream=None):
            self.calls.append("synchronize")
            clock.t += self.inflight  # waits for submitted work; submits none
            self.inflight = 0.0

        core.random = types.SimpleNamespace(
            seed=lambda seed: self.seeds.append(seed), normal=normal)
        core.matmul = lambda a, b, stream=None: op(
            "matmul", (a.shape[0], b.shape[1]), (a, b))
        core.quantize = quantize
        core.quantized_matmul = quantized_matmul
        core.fast = types.SimpleNamespace(scaled_dot_product_attention=sdpa)
        core.eval = eval_
        core.synchronize = synchronize
        core.get_peak_memory = lambda: 1 << 20
        core.get_active_memory = lambda: 1 << 10
        core.get_cache_memory = lambda: 0
        if device_info is not None:
            core.device_info = lambda: device_info
        package = types.ModuleType("mlx")
        package.core = core
        self.core = core
        self.package = package


def provenance_module(version=VERSION, verified="match"):
    module = types.ModuleType("mlx_provenance")
    module.installed_provenance = module.native_provenance = lambda: {
        "verified": verified,
        "mismatch": None if verified == "match" else "stale build",
        "dist": "mlx-omarchy", "dist_version": version, "mx_version": version,
        "files": []}
    module.provenance_line = lambda prov: (
        f"provenance: mlx-omarchy {version} mx={version} "
        f"verified={prov['verified']} harness=0000000 files=unresolved")
    return module


def _load():
    spec = importlib.util.spec_from_file_location("bench_vulkan_speedup_under_test", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _install(monkeypatch, fake, verified="match", env=None):
    package, core = fake.package, fake.core
    # Replace the pair together, so an MLX some earlier import left in
    # sys.modules cannot be the module under test.
    monkeypatch.setitem(sys.modules, "mlx", package)
    monkeypatch.setitem(sys.modules, "mlx.core", core)
    assert sys.modules["mlx"].core is sys.modules["mlx.core"]
    monkeypatch.setitem(sys.modules, "mlx_provenance",
                        provenance_module(core.__version__, verified))
    monkeypatch.setattr("platform.system", lambda: "Linux")
    monkeypatch.delenv("MLX_OMARCHY_CAPS_SIM", raising=False)
    for key, value in (env or {}).items():
        monkeypatch.setenv(key, value)


def _bench(monkeypatch, fake, verified="match", env=None):
    _install(monkeypatch, fake, verified, env)
    bench = _load()
    monkeypatch.setattr(bench, "wait_quiescent", lambda **kw: dict(QUIET))
    return bench


def _run_leg(monkeypatch, capsys, tmp_path, argv, env=None, verified="match", **fake_kw):
    clock = Clock()
    fake = FakeMlx(clock, **fake_kw)
    bench = _bench(monkeypatch, fake, verified=verified, env=env)
    monkeypatch.setattr(bench, "now", clock)
    out = tmp_path / "legs.ndjson"
    rc = bench.run_leg(list(argv) + ["--lock", str(tmp_path / "gpu.lock"),
                                     "--lock-wait", "0", "--out", str(out)])
    captured = capsys.readouterr()
    records = [json.loads(line) for line in captured.out.splitlines()]
    written = ([json.loads(line) for line in out.read_text().splitlines()]
               if out.exists() else [])
    return rc, records, captured, written, fake


# ---------------------------------------------------------------------------
# leg: measure and log
# ---------------------------------------------------------------------------

def test_measured_leg_logs_the_matched_number_fields(monkeypatch, capsys, tmp_path):
    rc, records, _, written, _ = _run_leg(monkeypatch, capsys, tmp_path, LEG)
    assert rc == 0
    assert records[0]["kind"] == "provenance"
    assert records[0]["verified"] == "match"
    assert "verified=match" in records[0]["line"]
    legs = records[1:]
    assert [leg["workload"]["id"] for leg in legs] == WORKLOAD_IDS
    for leg in legs:
        assert leg["kind"] == "vulkan-speedup-leg"
        assert leg["schema"] == "vulkan-speedup/1"
        assert leg["status"] == "measured" and leg["side"] == "before"
        # The build beside its pin.
        assert leg["stamp"] == BEFORE == leg["expect_stamp"]
        assert leg["build"] == "release" and leg["mlx_version"] == VERSION
        assert leg["provenance"]["verified"] == "match"
        # The logged command and the environment pins. The script is named
        # by its repository path; no checkout path rides along.
        assert ("scripts/bench_vulkan_speedup.py leg --side before --expect-stamp "
                + BEFORE) in leg["command"]
        assert str(SCRIPT) not in leg["command"]
        # The interpreter is named from the repository root, or by name
        # only: no local path, home directory included, rides along.
        bench = _load()
        named = bench.logged_interpreter()
        assert leg["command"].startswith(named + " scripts/bench_vulkan_speedup.py")
        assert str(SCRIPT.parents[1]) not in leg["command"]
        # A bare name, or a path from the repository root: never absolute,
        # never out of the checkout.
        assert not pathlib.PurePosixPath(named).is_absolute()
        assert ".." not in pathlib.PurePosixPath(named).parts
        assert "MLX_OMARCHY_CAPS_SIM" in leg["env_pins"]
        # Same machine, kernel, driver, governor, boot: what compare checks.
        assert {"chip", "compatible", "os", "kernel", "governor",
                "power_source", "boot_id"} <= set(leg["machine"])
        assert leg["vulkan"]["available"] is True
        assert leg["vulkan"]["driver_sha"] == "d" * 64
        # The procedure.
        assert leg["procedure"]["repeats"] == 3 and leg["procedure"]["warmup"] == 1
        assert leg["procedure"]["quick"] is True and leg["procedure"]["profile"] is False
        # Each sample is the lazy graph, its submission, and the wait for the device.
        assert leg["graph_ms"]["samples"] == [2.0, 2.0, 2.0]
        assert leg["host_submit_ms"]["samples"] == [0.0, 0.0, 0.0]
        assert leg["warm_ms"]["samples"] == [12.0, 12.0, 12.0]
        # Output, memory, temperature.
        assert len(leg["output_sha256"]) == 64
        assert leg["memory"] == {"peak_bytes": 1 << 20, "active_bytes": 1 << 10,
                                 "cache_bytes": 0}
        assert set(leg["thermal"]) == {"before_c", "after_c", "sensor"}
        assert leg["load"] == QUIET
    # A standalone leg carries no keyed host; the A/B driver issues the salt.
    assert all(leg["host_key"] is None for leg in legs)
    # --out carries exactly what stdout carried.
    assert written == records


def test_a_sample_evaluates_the_lazy_result_and_waits_for_the_device(
        monkeypatch, capsys, tmp_path):
    # MLX is lazy. Building the matmul costs 2 ms of host time; the device
    # needs 50 ms for the kernel once the result is evaluated. A sample that
    # stopped at graph construction would read 2.
    rc, records, _, _, fake = _run_leg(
        monkeypatch, capsys, tmp_path, LEG + ["--workload", "gemv-dense"],
        costs={"matmul": 0.050})
    assert rc == 0
    leg = records[1]
    assert leg["warm_ms"]["samples"] == [52.0, 52.0, 52.0]
    assert leg["warm_ms"]["median"] == 52.0 and leg["warm_ms"]["mad"] == 0.0
    assert leg["graph_ms"]["samples"] == [2.0, 2.0, 2.0]
    assert leg["host_submit_ms"]["samples"] == [0.0, 0.0, 0.0]
    # Inputs are realized (evaluated and waited for) before the first clock;
    # every sample is the op, mx.eval, then synchronize.
    assert fake.calls == ["normal", "normal", "eval", "synchronize"] + [
        "matmul", "eval", "synchronize"] * 5


def test_a_sample_without_mx_eval_measures_no_kernel_work(monkeypatch, tmp_path):
    # The proof that the fake is lazy: with the submission dropped from a
    # sample, the same workload reads 2 ms of graph construction instead
    # of 12 ms, so the numbers the other tests pin need the submission.
    clock = Clock()
    fake = FakeMlx(clock)
    bench = _bench(monkeypatch, fake)
    monkeypatch.setattr(bench, "now", clock)
    monkeypatch.setattr(bench, "submit", lambda mx, output: None)
    record = bench.measure_workload(fake.core, bench.WORKLOADS[0], bench.QUICK, 1, 3)
    assert record["warm_ms"]["median"] == 2.0
    assert record["cold_ms"] == 2.0


def test_the_host_enqueue_cost_is_its_own_sample(monkeypatch, capsys, tmp_path):
    rc, records, _, _, _ = _run_leg(
        monkeypatch, capsys, tmp_path, LEG + ["--workload", "gemv-dense"],
        enqueue=0.001)
    assert rc == 0
    leg = records[1]
    assert leg["graph_ms"]["median"] == 2.0
    assert leg["host_submit_ms"]["median"] == 1.0
    assert leg["warm_ms"]["median"] == 13.0


def test_cold_start_is_logged_apart_from_warm_steady_state(
        monkeypatch, capsys, tmp_path):
    # The first eval pays 500 ms of shader and pipeline work. cold_ms is
    # that eval alone; the warm samples never include it, and the making of
    # the inputs never enters any clock.
    rc, records, _, _, fake = _run_leg(
        monkeypatch, capsys, tmp_path, LEG + ["--workload", "gemv-dense"],
        first_extra=0.5)
    assert rc == 0
    leg = records[1]
    assert leg["cold_ms"] == 512.0
    assert leg["warm_ms"]["samples"] == [12.0, 12.0, 12.0]
    assert fake.calls[:4] == ["normal", "normal", "eval", "synchronize"]
    assert fake.calls.count("matmul") == 1 + 1 + 3  # cold, warmup, samples
    # The inputs' 1 s of first-call work stayed outside every timed window.
    assert fake.calls.index("matmul") == 4


@pytest.mark.parametrize("workload_id,op,samples,spec", [
    ("gemv-dense", "matmul", 12.0, {"k": 256, "n": 256}),
    ("qgemv-4bit", "quantized_matmul", 13.0,
     {"k": 256, "n": 256, "group": 64, "bits": 4, "mode": "affine",
      "weight_layout": "(n, k), transpose=True"}),
    ("sdpa-decode", "scaled_dot_product_attention", 11.0,
     {"heads": 2, "kv": 32, "dim": 32}),
])
def test_each_workload_times_its_own_kernel(monkeypatch, capsys, tmp_path,
                                            workload_id, op, samples, spec):
    # Device time per op; the 2 ms of graph construction is added to each.
    costs = {"matmul": 0.010, "quantized_matmul": 0.011, "sdpa": 0.009}
    rc, records, _, _, _ = _run_leg(
        monkeypatch, capsys, tmp_path, LEG + ["--workload", workload_id],
        costs=costs)
    assert rc == 0
    leg = records[1]
    assert leg["warm_ms"]["median"] == samples
    assert leg["workload"] == {"id": workload_id, "op": op, "dtype": "float16",
                               "seed": 0, **spec}


def test_workload_specs_distinguish_the_work(monkeypatch, capsys, tmp_path):
    rc, records, _, _, _ = _run_leg(monkeypatch, capsys, tmp_path, LEG)
    assert rc == 0
    digests = {leg["output_sha256"] for leg in records[1:]}
    assert len(digests) == len(WORKLOAD_IDS)


def test_output_digest_follows_the_values_the_device_produced():
    bench = _load()
    assert bench.array_digest([Arr((2, 2), b"ab")]) != bench.array_digest(
        [Arr((2, 2), b"ba")])
    # An mlx array has no tobytes(); its bytes come through the buffer protocol.
    class Raw(bytearray):
        shape = (1,)

        def __init__(self):
            super().__init__(b"\x00\x00\x80?")  # float32 1.0

    assert bench.array_digest([Raw()]) == hashlib.sha256(
        b"[1]" + b"\x00\x00\x80?").hexdigest()
    assert bench.array_digest([Arr((4,), b"ab")]) != bench.array_digest(
        [Arr((2, 2), b"ab")])
    assert bench.array_digest([Arr((2, 2), b"ab")]) == bench.array_digest(
        [Arr((2, 2), b"ab")])


def test_the_vulkan_device_is_what_the_process_opened(monkeypatch, capsys, tmp_path):
    info = {"device_name": "Apple M1 Max", "driver": "Honeykrisp",
            "driver_sha": "d" * 64, "architecture": "honeykrisp",
            "stock_driver_warning": 0, "icd_path": "/private/path/icd.json"}
    rc, records, _, _, _ = _run_leg(monkeypatch, capsys, tmp_path, LEG,
                                    device_info=info)
    assert rc == 0
    vulkan = records[1]["vulkan"]
    assert vulkan["available"] is True and vulkan["source"] == "mx.device_info()"
    assert vulkan["device_name"] == "Apple M1 Max" and vulkan["driver_sha"] == "d" * 64
    assert "icd_path" not in vulkan  # a local path is not an identity fact


# ---------------------------------------------------------------------------
# leg: refusals
# ---------------------------------------------------------------------------

def test_capability_simulation_refuses_before_any_number(monkeypatch, capsys, tmp_path):
    rc, records, captured, written, _ = _run_leg(
        monkeypatch, capsys, tmp_path, LEG,
        env={"MLX_OMARCHY_CAPS_SIM": "m1-honeykrisp-fork"})
    assert rc == 3
    assert records == []
    assert [r["kind"] for r in written] == ["vulkan-speedup-refusal"]
    assert written[0]["status"] == "caps-sim-refused"
    assert not any(key in written[0] for key in ("warm_ms", "cold_ms", "output_sha256"))
    assert "MLX_OMARCHY_CAPS_SIM='m1-honeykrisp-fork'" in captured.err
    assert "Capability simulation never produces" in captured.err


def test_a_profiled_process_is_refused(monkeypatch, capsys, tmp_path):
    # The profiler's per-dispatch barrier changes what is being timed;
    # --profile profiles a child process instead.
    rc, records, captured, written, _ = _run_leg(
        monkeypatch, capsys, tmp_path, LEG,
        env={"MLX_OMARCHY_GPU_PROFILE": "/tmp/x.ndjson"})
    assert rc == 3 and records == []
    assert written[0]["status"] == "profiled-refused"
    assert "MLX_OMARCHY_GPU_PROFILE='/tmp/x.ndjson'" in captured.err


def test_no_vulkan_identity_is_refused(monkeypatch, capsys, tmp_path):
    rc, records, captured, _, _ = _run_leg(monkeypatch, capsys, tmp_path, LEG,
                                           device_info=None)
    assert rc == 3
    assert records[1]["status"] == "gpu-refused"
    assert "no Vulkan device identity" in captured.err
    assert all(leg["warm_ms"] is None for leg in records[1:])


def test_capability_simulation_refusal_on_the_command_line():
    env = dict(os.environ)
    env["MLX_OMARCHY_CAPS_SIM"] = "no-such-profile"
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "leg", "--side", "before",
         "--expect-stamp", BEFORE],
        env=env, capture_output=True, text=True, timeout=60, check=False)
    assert proc.returncode == 3
    assert "no-such-profile" in proc.stderr
    assert "Capability simulation never produces" in proc.stderr
    assert proc.stdout == ""


def test_cpu_device_is_refused_and_no_metric_is_written(monkeypatch, capsys, tmp_path):
    rc, records, captured, _, _ = _run_leg(monkeypatch, capsys, tmp_path, LEG,
                                           device="cpu")
    assert rc == 3
    assert len(records) == 1 + len(WORKLOAD_IDS)
    for leg in records[1:]:
        assert leg["status"] == "gpu-refused"
        assert "no GPU device" in leg["error"]
        assert all(leg[field] is None for field in (
            "cold_ms", "warm_ms", "graph_ms", "host_submit_ms", "output_sha256",
            "memory", "thermal", "profile", "load")), leg
    assert "refusing to emit speedup metrics" in captured.err


def test_stock_driver_is_refused(monkeypatch, capsys, tmp_path):
    info = {"device_name": "Apple M1", "driver": "stock Mesa",
            "stock_driver_warning": 1}
    rc, records, captured, _, _ = _run_leg(monkeypatch, capsys, tmp_path, LEG,
                                           device_info=info)
    assert rc == 3
    assert records[1]["status"] == "gpu-refused"
    assert "stock Vulkan driver" in captured.err


def test_provenance_mismatch_refuses_and_rewrites_a_stale_out(
        monkeypatch, capsys, tmp_path):
    out = tmp_path / "legs.ndjson"
    out.write_text('{"status": "measured"}\n', encoding="utf-8")
    rc, records, captured, written, _ = _run_leg(monkeypatch, capsys, tmp_path,
                                                 LEG, verified="mismatch")
    assert rc == 3
    assert all(leg["status"] == "provenance-refused" for leg in records[1:])
    assert "provenance mismatch: stale build" in captured.err
    assert written[0]["kind"] == "provenance"
    assert written[0]["verified"] == "mismatch"
    assert [leg["status"] for leg in written[1:]] == ["provenance-refused"] * len(WORKLOAD_IDS)


def test_build_off_its_pin_is_refused_with_both_stamps(monkeypatch, capsys, tmp_path):
    # The interpreter holds the before build but was asked for the after pin.
    rc, records, captured, _, _ = _run_leg(
        monkeypatch, capsys, tmp_path,
        ["--side", "after", "--expect-stamp", AFTER, "--quick"])
    assert rc == 4
    assert records[1]["status"] == "stamp-refused"
    assert BEFORE in captured.err and AFTER in captured.err
    assert all(leg["warm_ms"] is None for leg in records[1:])


def test_an_unstamped_build_is_refused(monkeypatch, capsys, tmp_path):
    rc, records, captured, _, _ = _run_leg(monkeypatch, capsys, tmp_path, LEG,
                                           version="0.32.2")
    assert rc == 4 and records[1]["status"] == "stamp-refused"
    assert "is not the pinned commit" in captured.err


def test_a_workload_the_device_refuses_is_a_named_failure(monkeypatch, capsys, tmp_path):
    rc, records, _, _, _ = _run_leg(monkeypatch, capsys, tmp_path,
                                    LEG + ["--workload", "sdpa-decode"],
                                    fail="sdpa")
    assert rc == 1
    leg = records[1]
    assert leg["status"] == "workload-failed"
    assert leg["error"] == "no kernel for sdpa"
    assert leg["warm_ms"] is None and leg["cold_ms"] is None


def test_missing_mlx_is_a_named_refusal(monkeypatch, capsys, tmp_path):
    bench = _load()
    monkeypatch.setitem(sys.modules, "mlx", None)
    monkeypatch.setattr(bench, "wait_quiescent", lambda **kw: dict(QUIET))
    rc = bench.run_leg(["--side", "before", "--expect-stamp", BEFORE, "--quick",
                        "--lock", str(tmp_path / "gpu.lock"), "--lock-wait", "0"])
    captured = capsys.readouterr()
    assert rc == 3 and captured.out == ""
    assert "mlx is not importable" in captured.err


def test_a_busy_host_is_refused_and_replaces_a_stale_out(monkeypatch, capsys, tmp_path):
    clock = Clock()
    bench = _bench(monkeypatch, FakeMlx(clock))
    monkeypatch.setattr(bench, "wait_quiescent", lambda **kw: None)
    out = tmp_path / "legs.ndjson"
    out.write_text('{"status": "measured", "warm_ms": 1.0}\n', encoding="utf-8")
    rc = bench.run_leg(LEG + ["--lock", str(tmp_path / "gpu.lock"),
                              "--lock-wait", "0", "--out", str(out)])
    captured = capsys.readouterr()
    assert rc == 2
    assert [json.loads(line)["kind"] for line in captured.out.splitlines()] == ["provenance"]
    assert "never went quiescent" in captured.err
    written = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["kind"] for r in written] == ["vulkan-speedup-refusal"]
    assert written[0]["status"] == "busy-refused"
    assert "measured" not in out.read_text()


def test_a_gpu_lock_never_granted_is_refused_and_replaces_a_stale_out(
        monkeypatch, capsys, tmp_path):
    clock = Clock()
    bench = _bench(monkeypatch, FakeMlx(clock))
    lock_path = tmp_path / "gpu.lock"
    holder = bench.GpuLock(str(lock_path), wait=0.0)
    assert holder.acquire() is True
    out = tmp_path / "legs.ndjson"
    out.write_text('{"status": "measured"}\n', encoding="utf-8")
    try:
        rc = bench.run_leg(LEG + ["--lock", str(lock_path), "--lock-wait", "0",
                                  "--out", str(out)])
    finally:
        holder.release()
    captured = capsys.readouterr()
    assert rc == 2 and "was not granted" in captured.err
    written = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["kind"] for r in written] == ["vulkan-speedup-refusal"]
    assert written[0]["status"] == "lock-refused"


# ---------------------------------------------------------------------------
# GPU lock
# ---------------------------------------------------------------------------

def test_gpu_lock_is_exclusive_and_released(tmp_path):
    bench = _load()
    path = str(tmp_path / "gpu.lock")
    first, second = bench.GpuLock(path, wait=0.0), bench.GpuLock(path, wait=0.0)
    assert first.acquire() is True
    assert second.acquire() is False  # another GPU job cannot start
    first.release()
    assert second.acquire() is True



def test_a_lock_path_that_cannot_be_opened_is_refused_not_a_traceback(
        monkeypatch, capsys, tmp_path):
    lock = _load().GpuLock(str(tmp_path), wait=0.0)  # a directory
    assert lock.acquire() is False and "cannot open" in lock.error
    lock = _load().GpuLock(str(tmp_path / "no-such-dir" / "gpu.lock"), wait=0.0)
    assert lock.acquire() is False and "No such file or directory" in lock.error
    missing = str(tmp_path / "no-such-dir" / "gpu.lock")
    clock = Clock()
    bench = _bench(monkeypatch, FakeMlx(clock))
    monkeypatch.setattr(bench, "now", clock)
    out = tmp_path / "legs.ndjson"
    out.write_text('{"status": "measured"}\n', encoding="utf-8")
    rc = bench.run_leg(LEG + ["--lock", missing, "--lock-wait", "0", "--out", str(out)])
    captured = capsys.readouterr()
    assert rc == 2 and "lock-refused" in captured.err and "cannot open" in captured.err
    written = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["kind"] for r in written] == ["vulkan-speedup-refusal"]
    _stale_verdict(tmp_path, _ab_argv(tmp_path, lock=str(tmp_path)))
    argv = _ab_argv(tmp_path, lock=str(tmp_path))
    assert bench.run_ab(argv) == 2
    assert "lock-refused" in capsys.readouterr().err
    assert [r["kind"] for r in _out_records(argv)] == ["vulkan-speedup-refusal"]
def test_a_leg_run_under_the_callers_lock_never_opens_the_lock(monkeypatch, capsys, tmp_path):
    missing = str(tmp_path / "no-such-dir" / "gpu.lock")
    clock = Clock()
    bench = _bench(monkeypatch, FakeMlx(clock))
    monkeypatch.setattr(bench, "now", clock)
    rc = bench.run_leg(LEG + ["--lock", missing, "--lock-held"])
    assert rc == 0
    assert len(capsys.readouterr().out.splitlines()) == 1 + len(WORKLOAD_IDS)


# ---------------------------------------------------------------------------
# pins, placeholders and machine facts
# ---------------------------------------------------------------------------

def test_self_test_passes():
    assert _load().self_test() == 0


def test_commit_stamp_reads_both_wheel_kinds():
    bench = _load()
    assert bench.commit_stamp("0.32.2.dev202609040917+0535e62") == "0535e62"
    assert bench.commit_stamp("0.32.2.dev202609040917+diag.0535e62") == "0535e62"
    assert bench.commit_stamp("0.32.2") is None
    assert bench.commit_stamp(None) is None
    assert bench.commit_stamp("0.32.2.dev1+not-a-sha") is None
    assert bench.build_kind("0.32.2.dev1+diag.0535e62") == "diagnostics"
    assert bench.build_kind("0.32.2.dev1+0535e62") == "release"
    assert bench.build_kind("0.32.2") == "unknown"


def test_host_key_is_a_keyed_placeholder():
    bench = _load()
    same = bench.host_key("salt", node="lab-a")
    assert same == bench.host_key("salt", node="lab-a")
    assert same != bench.host_key("salt", node="lab-b")   # another machine
    assert same != bench.host_key("other", node="lab-a")  # another run
    assert bench.host_key("", node="lab-a") is None
    assert "lab-a" not in same and len(same) == 16


def test_chip_names_the_most_specific_device_tree_token():
    bench = _load()
    assert bench.chip_id(["apple,j314c", "apple,t6001"], machine="aarch64") == "j314c"
    assert bench.chip_id(["apple,j293", "apple,t8103"], machine="aarch64") == "j293"
    assert bench.chip_id([], machine="x86_64") == "x86_64"


def test_env_pins_record_flags_and_the_simulation_switch():
    bench = _load()
    pins = bench.env_pins({"MLX_OMARCHY_DEFER_COMMIT": "0", "PATH": "/bin"})
    assert pins == {"MLX_OMARCHY_DEFER_COMMIT": "0", "MLX_OMARCHY_CAPS_SIM": ""}
    assert bench.env_pins({"MLX_OMARCHY_CAPS_SIM": "m1"})["MLX_OMARCHY_CAPS_SIM"] == "m1"


def test_temperature_prefers_the_soc_sensor(tmp_path):
    bench = _load()
    for name, label, value in (("hwmon0", "coretemp", "45000"),
                               ("hwmon1", "soc_thermal", "52000")):
        (tmp_path / name).mkdir()
        (tmp_path / name / "name").write_text(label + "\n", encoding="utf-8")
        (tmp_path / name / "temp1_input").write_text(value + "\n", encoding="utf-8")
    assert bench.read_temperature(str(tmp_path)) == (52.0, "hwmon:soc_thermal")
    assert bench.read_temperature(str(tmp_path / "no-such-dir")) == (
        None, "no hwmon directory")


def test_power_source(tmp_path):
    bench = _load()
    assert bench.power_source(str(tmp_path / "none")) is None
    battery = tmp_path / "BAT0"
    battery.mkdir()
    (battery / "type").write_text("Battery\n", encoding="utf-8")
    assert bench.power_source(str(tmp_path)) == "battery"
    mains = tmp_path / "AC"
    mains.mkdir()
    (mains / "type").write_text("Mains\n", encoding="utf-8")
    (mains / "online").write_text("1\n", encoding="utf-8")
    assert bench.power_source(str(tmp_path)) == "ac"


def test_wait_quiescent_polls_until_quiet_and_times_out(monkeypatch):
    bench = _load()
    facts = {"loadavg": 1.5, "cpu_psi_avg10": 0.0}
    clock, polls = [0.0], []
    monkeypatch.setattr(bench, "load_facts", lambda: dict(facts))

    def sleep(seconds):
        polls.append(seconds)
        clock[0] += seconds
        if len(polls) >= 2:
            facts["loadavg"] = 0.1

    def tick():
        clock[0] += 0.001
        return clock[0]

    quiet = bench.wait_quiescent(timeout=60.0, clock=tick, sleep=sleep)
    assert quiet == {"loadavg": 0.1, "cpu_psi_avg10": 0.0}
    assert polls == [5.0, 5.0]
    facts["loadavg"] = 1.5
    assert bench.wait_quiescent(timeout=0.0, clock=lambda: 0.0, sleep=sleep) is None
    assert len(polls) == 2
    # A host that reports no load is never shown quiet; one without
    # pressure-stall info is judged on the load average alone.
    monkeypatch.setattr(bench, "load_facts",
                        lambda: {"loadavg": None, "cpu_psi_avg10": None})
    assert bench.wait_quiescent(timeout=60.0, clock=tick, sleep=sleep) is None
    monkeypatch.setattr(bench, "load_facts",
                        lambda: {"loadavg": 0.2, "cpu_psi_avg10": None})
    assert bench.wait_quiescent(timeout=60.0, clock=tick, sleep=sleep) == {
        "loadavg": 0.2, "cpu_psi_avg10": None}
    assert len(polls) == 2


# ---------------------------------------------------------------------------
# GPU profile pass
# ---------------------------------------------------------------------------

PROFILE_EVENTS = [
    {"k": "meta", "device": "Apple M1 Max (Honeykrisp)", "period_ns": 1000.0,
     "valid_bits": 64},
    {"k": "kn", "names": ["Matmul", "Qmm"]},
    {"k": "s", "s": 1, "t": 100},
    {"k": "d", "s": 1, "e": 0, "op": "matmul", "t0": 5, "t1": 25},
    {"k": "d", "s": 1, "e": 1, "op": "qmm", "t0": 30, "t1": 60},
    {"k": "j", "t": 150},
    {"k": "s", "s": 2, "t": 1100},
    {"k": "d", "s": 2, "e": 0, "op": "matmul", "t0": 500, "t1": 520},
    {"k": "end"},
]
WINDOWS = [[90, 200], [1090, 1200], [2000, 2100]]


def test_profile_metrics_counts_each_repetition_and_shares_gpu_time():
    bench = _load()
    out = bench.profile_metrics(PROFILE_EVENTS, WINDOWS)
    assert out["available"] is True and out["reps"] == 3
    assert out["timing_mode"] == "dt1" and out["relative"] is True
    assert out["dispatches_per_rep"] == 1 and out["submits_per_rep"] == 1
    assert out["joins_per_rep"] == 0 and out["gpu_ms_per_rep"] == 0.02
    # dt1: the second dispatch is the gap between the two ends, 35 ticks.
    assert out["top_kernels_by_gpu_ms"] == [
        ["Matmul|op=matmul", 0.04], ["Qmm|op=qmm", 0.035]]


def test_profile_metrics_outside_apple_uses_each_dispatch_own_span():
    bench = _load()
    events = [dict(e) for e in PROFILE_EVENTS]
    events[0]["device"] = "llvmpipe"
    out = bench.profile_metrics(events, WINDOWS)
    assert out["timing_mode"] == "t1-t0"
    assert out["top_kernels_by_gpu_ms"] == [
        ["Matmul|op=matmul", 0.04], ["Qmm|op=qmm", 0.03]]


def test_profile_metrics_unwrap_a_wrapped_timestamp_counter():
    bench = _load()
    out = bench.profile_metrics(
        [{"k": "meta", "device": "Apple M1", "period_ns": 1000.0, "valid_bits": 8},
         {"k": "s", "s": 1, "t": 5}, {"k": "d", "s": 1, "e": 0, "op": "x",
                                      "t0": 250, "t1": 3}],
        [[0, 10]])
    assert out["gpu_ms_per_rep"] == 0.009  # 250 -> 3 is 9 ticks at 8 bits
    wrapped = [{"k": "s", "s": 1, "t": 5},
               {"k": "d", "s": 1, "e": 0, "op": "x", "t0": 250, "t1": 3}]
    outside_apple = [{"k": "meta", "device": "llvmpipe", "period_ns": 1000.0,
                      "valid_bits": 8}] + wrapped
    assert bench.profile_metrics(outside_apple, [[0, 10]])["gpu_ms_per_rep"] == 0.009


def test_profile_without_the_profiler_is_explicitly_unavailable():
    bench = _load()
    out = bench.profile_metrics([{"k": "s", "s": 1, "t": 1}], [[0, 2]])
    assert out["available"] is False
    assert "no GPU profiling" in out["reason"]

def test_profile_without_a_window_is_explicitly_unavailable():
    bench = _load()
    out = bench.profile_metrics(PROFILE_EVENTS, [])
    assert out["available"] is False and "no repetition was windowed" in out["reason"]


def test_profile_stream_may_write_dispatches_before_their_submit_record():
    # A submission's host time is its submit record's, whatever order the
    # stream put the two in.
    bench = _load()
    reordered = [PROFILE_EVENTS[0], PROFILE_EVENTS[1], PROFILE_EVENTS[3],
                 PROFILE_EVENTS[4], PROFILE_EVENTS[2]] + PROFILE_EVENTS[5:]
    out = bench.profile_metrics(reordered, WINDOWS)
    assert out["available"] is True and out["dispatches_per_rep"] == 1
    assert out["submits_per_rep"] == 1
    assert out["top_kernels_by_gpu_ms"] == [
        ["Matmul|op=matmul", 0.04], ["Qmm|op=qmm", 0.035]]


def _profile_runner(events, returncode=0):
    def run(cmd, env=None, capture_output=True, text=True, timeout=None):
        with open(env["MLX_OMARCHY_GPU_PROFILE"], "w", encoding="utf-8") as handle:
            for event in events:
                handle.write(json.dumps(event) + "\n")
        with open(cmd[cmd.index("--out") + 1], "w", encoding="utf-8") as handle:
            json.dump({"windows": WINDOWS}, handle)
        return subprocess.CompletedProcess(cmd, returncode, stdout="", stderr="boom\n")

    return run


def test_profile_pass_runs_a_child_and_parses_its_stream(monkeypatch):
    bench = _load()
    calls = []
    runner = _profile_runner(PROFILE_EVENTS)

    def recording(cmd, **kwargs):
        calls.append(cmd)
        return runner(cmd, **kwargs)

    out = bench.profile_pass(bench.WORKLOADS[0], bench.QUICK, 1, 3,
                             runner=recording, environ={})
    assert out["available"] is True and out["dispatches_per_rep"] == 1
    assert calls[0][2] == "_profile-child" and "--profile" not in calls[0]


def test_profile_pass_reports_a_failed_child():
    bench = _load()
    out = bench.profile_pass(bench.WORKLOADS[0], bench.QUICK, 1, 3,
                             runner=_profile_runner([], returncode=2), environ={})
    assert out["available"] is False
    assert "profile child exited 2: boom" in out["reason"]


def test_profile_child_writes_one_window_per_repetition(monkeypatch, tmp_path):
    clock = Clock()
    bench = _bench(monkeypatch, FakeMlx(clock))
    monkeypatch.setattr(bench, "now", clock)
    marks = tmp_path / "windows.json"
    rc = bench.main(["_profile-child", "--workload", "gemv-dense", "--repeats", "2",
                     "--out", str(marks), "--dims", json.dumps(bench.QUICK)])
    assert rc == 0
    windows = json.loads(marks.read_text())["windows"]
    assert len(windows) == 2 and all(t1 > t0 for t0, t1 in windows)


# ---------------------------------------------------------------------------
# compare: the matched pair
# ---------------------------------------------------------------------------

def leg(side, seq, pair, warm, stamp=None, workload="gemv-dense", **over):
    stamp = stamp or (BEFORE if side == "before" else AFTER)
    record = {
        "kind": "vulkan-speedup-leg", "side": side, "seq": seq, "pair": pair,
        "status": "measured", "error": None,
        "stamp": stamp, "expect_stamp": stamp,
        "provenance": {"verified": "match"},
        "workload": {"id": workload, "op": "matmul", "dtype": "float16",
                     "seed": 0, "k": 4096, "n": 4096},
        "cold_ms": warm * 40.0,
        "warm_ms": {"median": warm, "mad": 0.0, "n": 20, "samples": [warm] * 20},
        "graph_ms": {"median": 2.0, "mad": 0.0, "n": 20, "samples": [2.0] * 20},
        "host_submit_ms": {"median": 0.5, "mad": 0.0, "n": 20, "samples": [0.5] * 20},
        "output_sha256": "digest-" + workload,
        "thermal": {"before_c": 40.0, "after_c": 45.0, "sensor": "hwmon:soc"},
        "load": {"loadavg": 0.1, "cpu_psi_avg10": 0.0},
        "memory": {"peak_bytes": 1 << 20, "active_bytes": 1 << 10, "cache_bytes": 0},
        "profile": None,
    }
    record.update(copy.deepcopy(MATCHED))
    record.update(over)
    return record


def matched_pair(before=10.0, after=8.0, pairs=3, workloads=("gemv-dense",)):
    """Legs in the order the A/B driver runs them: the order flips every
    pair. One leg process is one seq; its workload records share it."""
    legs, seq = [], 0
    for pair in range(pairs):
        order = (("before", before), ("after", after)) if pair % 2 == 0 \
            else (("after", after), ("before", before))
        for side, warm in order:
            for workload in workloads:
                legs.append(leg(side, seq, pair, warm, workload=workload))
            seq += 1
    return legs


def row_of(document, workload_id, metric):
    workload = next(w for w in document["workloads"] if w["id"] == workload_id)
    return next(r for r in workload["rows"] if r["metric"] == metric)


def test_a_matched_pair_is_a_speedup_verdict():
    bench = _load()
    legs = matched_pair()
    assert bench.check_match(legs) == []
    document = bench.compare_document(legs, 0.0, 1.0)
    warm = row_of(document, "gemv-dense", "warm_ms")
    assert warm["before"]["median"] == 10.0 and warm["after"]["median"] == 8.0
    assert warm["speedup_ratio"] == 1.25 and warm["gain_pct"] == 25.0
    assert warm["verdict"] == "speedup" and warm["role"] == "time"
    # The host costs and the cold start carry a ratio and no verdict: a
    # hundredth of a millisecond of graph construction is mostly noise.
    for metric in ("host_submit_ms", "graph_ms", "cold_ms"):
        assert row_of(document, "gemv-dense", metric)["verdict"] == "reported"
    assert row_of(document, "gemv-dense", "host_submit_ms")["role"] == "reported"
    assert row_of(document, "gemv-dense", "cold_ms")["gain_pct"] == 25.0
    assert document["overall"] == "speedup"
    assert document["counts_overall"] is None
    assert document["stamps"] == {"before": [BEFORE], "after": [AFTER]}
    assert document["legs"] == {"before": 3, "after": 3}
    assert "overall: speedup (warm_ms)" in bench.format_table(document)


def test_change_inside_the_noise_band_is_no_change():
    bench = _load()
    document = bench.compare_document(matched_pair(after=9.95), 0.0, 1.0)
    warm = row_of(document, "gemv-dense", "warm_ms")
    assert warm["gain_pct"] > 0.5 and warm["noise_pct"] == 2.0
    assert warm["verdict"] == "no-change"
    assert document["overall"] == "no-change"


def test_a_real_slowdown_is_a_regression_and_a_split_is_mixed():
    bench = _load()
    document = bench.compare_document(matched_pair(after=12.0), 0.0, 1.0)
    assert document["overall"] == "regression"
    legs = matched_pair(workloads=("gemv-dense", "qgemv-4bit"))
    assert bench.check_match(legs) == []
    for one in legs:
        if one["workload"]["id"] == "qgemv-4bit" and one["side"] == "after":
            one["warm_ms"]["median"] = 12.0
    document = bench.compare_document(legs, 0.0, 1.0)
    assert document["overall"] == "mixed"
    assert row_of(document, "gemv-dense", "warm_ms")["verdict"] == "speedup"
    assert row_of(document, "qgemv-4bit", "warm_ms")["verdict"] == "regression"


def test_a_gain_below_the_bar_is_named():
    bench = _load()
    legs = matched_pair(after=9.8)
    assert bench.compare_document(legs, 0.0, 1.0)["overall"] == "speedup"
    document = bench.compare_document(legs, 3.0, 1.0)
    assert row_of(document, "gemv-dense", "warm_ms")["verdict"] == "below-min-gain"
    assert document["overall"] == "no-change"


def test_profile_counts_are_judged_as_costs():
    bench = _load()
    legs = matched_pair()
    for one in legs:
        one["profile"] = {
            "available": True,
            "dispatches_per_rep": 38.0 if one["side"] == "before" else 30.0,
            "submits_per_rep": 12.0, "joins_per_rep": 4.0,
            "gpu_ms_per_rep": 9.0 if one["side"] == "before" else 7.5,
            "top_kernels_by_gpu_ms": [], "timing_mode": "dt1", "relative": True}
    document = bench.compare_document(legs, 0.0, 1.0)
    dispatches = row_of(document, "gemv-dense", "dispatches_per_rep")
    assert dispatches["verdict"] == "speedup" and dispatches["speedup_ratio"] == 1.26667
    assert dispatches["role"] == "counts"
    # The profiler's GPU ms are relative shares: a ratio, no verdict.
    assert row_of(document, "gemv-dense", "gpu_ms_per_rep")["verdict"] == "reported"
    assert row_of(document, "gemv-dense", "submits_per_rep")["verdict"] == "no-change"
    assert document["counts_overall"] == "speedup"
    assert document["overall"] == "speedup"
    assert "counts: speedup" in bench.format_table(document)


def test_the_noise_band_is_each_sides_full_range():
    # Before moves 6 percent run to run. A 3 percent gain is inside that,
    # where a median deviation of three values would have called it real.
    bench = _load()
    row = bench.gain_row("warm_ms", False, [10.0, 10.0, 10.6], [9.7, 9.7, 9.7], 0.0, 1.0)
    assert row["before"]["range"] == 0.6 and row["before"]["mad"] == 0.0
    assert row["gain_pct"] == 3.093 and row["noise_pct"] == 7.0
    assert row["verdict"] == "no-change"


def test_both_sides_drawn_from_one_spread_read_no_change():
    bench = _load()
    legs = matched_pair()
    spreads = {"before": [9.95, 10.0, 10.05], "after": [9.96, 10.01, 10.04]}
    for one in legs:
        one["warm_ms"]["median"] = spreads[one["side"]][one["pair"]]
    assert bench.check_match(legs) == []
    document = bench.compare_document(legs, 0.0, 1.0)
    assert row_of(document, "gemv-dense", "warm_ms")["verdict"] == "no-change"
    assert document["overall"] == "no-change"


def test_unchanged_code_reads_no_change_and_a_real_gain_is_seen():
    # The false-alarm and power figures the record states, pinned with a
    # seeded draw: five legs a side, 2 percent spread, four workloads.
    bench = _load()
    rng = random.Random(7)
    draw = lambda: 1.0 + rng.uniform(-0.01, 0.01)

    def verdict_of(after_scale):
        overall = []
        for _ in range(4):
            before = [draw() for _ in range(5)]
            after = [draw() * after_scale for _ in range(5)]
            overall.append(bench.gain_row("warm_ms", False, before, after, 0.0, 1.0)["verdict"])
        return sum(verdict != "no-change" for verdict in overall), bench.overall_of(overall)

    trials = 1500
    wrong_metrics = wrong_overall = 0
    for _ in range(trials):
        wrong, overall = verdict_of(1.0)
        wrong_metrics += wrong
        wrong_overall += overall != "no-change"
    assert wrong_metrics <= trials * 4 * 0.01, wrong_metrics
    assert wrong_overall <= trials * 0.02, wrong_overall
    seen = sum(verdict_of(1.0 - 0.05)[1] == "speedup" for _ in range(400))
    assert seen >= 400 * 0.97, seen


def test_only_warm_ms_decides_the_overall_verdict():
    bench = _load()
    legs = matched_pair(after=10.0)
    for one in legs:
        if one["side"] == "after":
            one["graph_ms"]["median"] = 1.0          # halved
            one["host_submit_ms"]["median"] = 1.0    # doubled
            one["profile"] = {"available": True, "dispatches_per_rep": 30.0,
                              "submits_per_rep": 12.0, "joins_per_rep": 4.0,
                              "gpu_ms_per_rep": 7.5}
        else:
            one["profile"] = {"available": True, "dispatches_per_rep": 38.0,
                              "submits_per_rep": 12.0, "joins_per_rep": 4.0,
                              "gpu_ms_per_rep": 9.0}
    document = bench.compare_document(legs, 0.0, 1.0)
    assert row_of(document, "gemv-dense", "warm_ms")["verdict"] == "no-change"
    assert row_of(document, "gemv-dense", "graph_ms")["speedup_ratio"] == 2.0
    assert row_of(document, "gemv-dense", "host_submit_ms")["speedup_ratio"] == 0.5
    # Fewer dispatches with the same time is a count change, not a speedup.
    assert document["counts_overall"] == "speedup"
    assert document["overall"] == "no-change"


def test_gain_row_orients_rates_and_costs_and_reports_zero():
    bench = _load()
    rate = bench.gain_row("tok_s", True, [10.0, 10.0], [12.0, 12.0], 0.0, 1.0)
    assert rate["speedup_ratio"] == 1.2 and rate["verdict"] == "speedup"
    cost = bench.gain_row("ms", False, [10.0, 10.0], [12.0, 12.0], 0.0, 1.0)
    assert cost["speedup_ratio"] == 0.83333 and cost["verdict"] == "regression"
    zero = bench.gain_row("count", False, [0.0, 0.0], [0.0, 0.0], 0.0, 1.0)
    assert zero["verdict"] == "reported" and zero["speedup_ratio"] is None


def test_interleaving_refuses_each_side_in_its_own_half():
    bench = _load()
    assert bench.interleaved(["before", "after"])
    assert bench.interleaved(["before", "after", "after", "before"])
    assert bench.interleaved(["before", "after", "after", "before", "before", "after"])
    assert not bench.interleaved(["before", "before", "after", "after"])


# ---------------------------------------------------------------------------
# compare: refusals
# ---------------------------------------------------------------------------

def refusal_text(legs, min_legs=1):
    return "\n".join(_load().check_match(legs, min_legs))


def test_a_pair_needs_three_legs_a_side_for_a_verdict():
    assert "need at least 3 legs per side" in refusal_text(matched_pair(pairs=2), min_legs=3)
    assert refusal_text(matched_pair(pairs=2), min_legs=2) == ""
    assert refusal_text(matched_pair(pairs=3), min_legs=3) == ""


def test_both_sides_the_same_build_is_refused_with_both_stamps():
    assert refusal_text(matched_pair(pairs=1, after=10.0)) == ""
    legs = matched_pair(pairs=1)
    for one in legs:
        if one["side"] == "after":
            one["stamp"] = one["expect_stamp"] = BEFORE
    text = refusal_text(legs)
    assert "both sides are the same build" in text
    assert f"before stamp ['{BEFORE}'] after stamp ['{BEFORE}']" in text


def test_a_build_off_its_pin_is_refused():
    legs = matched_pair()
    legs[0]["expect_stamp"] = "0000000"
    text = refusal_text(legs)
    assert "do not all carry their pinned commit" in text
    assert "0000000" in text and BEFORE in text


def test_unmeasured_or_unprovenanced_legs_are_refused():
    legs = matched_pair()
    legs[0]["status"] = "workload-failed"
    legs[0]["error"] = "no kernel"
    legs[1]["provenance"]["verified"] = "mismatch"
    text = refusal_text(legs)
    assert "before seq=0 gemv-dense is workload-failed: no kernel" in text
    assert "after seq=1 gemv-dense provenance is mismatch" in text


def test_a_schedule_that_is_not_interleaved_is_refused():
    legs = [leg("before", 0, 0, 10.0), leg("before", 1, 1, 10.0),
            leg("after", 2, 0, 8.0), leg("after", 3, 1, 8.0)]
    assert "not interleaved (schedule BBAA, B=before A=after)" in refusal_text(legs)


def test_two_sides_in_one_position_or_no_position_are_refused():
    legs = matched_pair()
    legs[1]["seq"] = legs[0]["seq"]
    assert "two sides share seq 0" in refusal_text(legs)
    legs = matched_pair()
    legs[1]["seq"] = None
    assert "a leg has no seq" in refusal_text(legs)

def test_the_same_work_twice_in_one_position_is_refused():
    # Two leg processes of one side cannot both be seq 0 for one workload;
    # one leg process with several workloads at one seq is the normal shape.
    legs = matched_pair(pairs=1, workloads=("gemv-dense", "qgemv-4bit"))
    assert refusal_text(legs) == ""
    legs.append(copy.deepcopy(legs[0]))
    assert "two legs share seq 0 for workload gemv-dense" in refusal_text(legs)


def test_a_measured_leg_without_a_digest_or_a_median_is_refused():
    legs = matched_pair()
    for one in legs:
        one["output_sha256"] = None
    assert "is measured but carries no output digest" in refusal_text(legs)
    legs = matched_pair()
    legs[1]["warm_ms"] = {"median": None, "mad": None, "n": 0, "samples": []}
    legs[1]["host_submit_ms"] = None
    text = refusal_text(legs)
    assert "carries no warm_ms median" in text and "carries no host_submit_ms median" in text


@pytest.mark.parametrize("key,value,name", [
    ("machine", {"kernel": "7.1.13-lab"}, "machine"),
    ("machine", {"boot_id": "boot-2"}, "boots differ"),
    ("vulkan", {"driver_sha": "e" * 64}, "vulkan"),
    ("env_pins", {"MLX_OMARCHY_DEFER_COMMIT": "0"}, "env_pins"),
    ("procedure", {"repeats": 10}, "procedure"),
    ("tool", {"sha256": "f" * 64}, "tool"),
    ("build", "diagnostics", "build"),
])
def test_a_side_with_another_machine_kernel_driver_flag_or_tool_is_refused(
        key, value, name):
    legs = matched_pair()
    for one in legs:
        if one["side"] == "after":
            one[key] = ({**one[key], **value}
                        if isinstance(value, dict) and isinstance(one[key], dict)
                        else value)
    text = refusal_text(legs)
    if name == "boots differ":
        assert "same-boot control is mandatory" in text
        assert "boot-1" in text and "boot-2" in text
    else:
        assert f"{name} differs between sides" in text


def test_legs_of_one_side_that_disagree_are_refused():
    legs = matched_pair()
    legs[0]["machine"] = {**legs[0]["machine"], "governor": "schedutil"}
    assert "before legs disagree on machine" in refusal_text(legs)


def test_unverifiable_host_driver_or_boot_is_refused():
    legs = matched_pair()
    for one in legs:
        one["host_key"] = None
    assert "host identity unverifiable" in refusal_text(legs)
    legs = matched_pair()
    for one in legs:
        one["vulkan"] = {"available": False, "reason": "none"}
    assert "Vulkan driver identity unavailable" in refusal_text(legs)
    legs = matched_pair()
    for one in legs:
        one["machine"] = {**one["machine"], "boot_id": None}
    assert "boot identity unverifiable" in refusal_text(legs)


def test_another_machine_is_refused():
    legs = matched_pair()
    legs[1]["host_key"] = "0" * 16
    assert "host_key differs between sides" in refusal_text(legs)


def test_output_divergence_is_refused_with_both_digests():
    legs = matched_pair(pairs=1)
    legs[1]["output_sha256"] = "digest-changed"
    text = refusal_text(legs)
    assert "gemv-dense output differs" in text
    assert "before=['digest-gemv-dense'] after=['digest-changed']" in text


def test_work_that_differs_between_legs_is_refused():
    legs = matched_pair()
    legs[1]["workload"] = {**legs[1]["workload"], "k": 2048}
    assert "is not the same work on every leg" in refusal_text(legs)


def test_one_side_alone_is_refused():
    assert refusal_text(matched_pair(pairs=1)[1:]) == "need legs on both sides: before=0 after=1"


def test_compare_cli_writes_the_verdict(tmp_path, capsys):
    bench = _load()
    legs = matched_pair()
    path, out = tmp_path / "legs.ndjson", tmp_path / "verdict.ndjson"
    path.write_text("".join(json.dumps(one) + "\n" for one in legs), encoding="utf-8")
    rc = bench.run_compare(["--legs", str(path), "--out", str(out)])
    assert rc == 0
    last = json.loads(out.read_text().splitlines()[-1])
    assert last["kind"] == "vulkan-speedup-verdict" and last["overall"] == "speedup"
    assert "overall: speedup" in capsys.readouterr().out


def test_compare_cli_refuses_an_unmatched_pair(tmp_path, capsys):
    bench = _load()
    legs = matched_pair()
    legs[1]["output_sha256"] = "digest-changed"
    path, out = tmp_path / "legs.ndjson", tmp_path / "verdict.ndjson"
    path.write_text("".join(json.dumps(one) + "\n" for one in legs), encoding="utf-8")
    rc = bench.run_compare(["--legs", str(path), "--out", str(out)])
    captured = capsys.readouterr()
    assert rc == 5 and captured.out == ""
    assert "REFUSED" in captured.err and "output differs" in captured.err
    last = json.loads(out.read_text().splitlines()[-1])
    assert last["overall"] == "refused" and last["refusals"]


def test_compare_without_legs_is_refused(tmp_path):
    bench = _load()
    path = tmp_path / "empty.ndjson"
    path.write_text('{"kind": "provenance"}\n', encoding="utf-8")
    assert bench.run_compare(["--legs", str(path)]) == 2


# ---------------------------------------------------------------------------
# ab: the interleaved driver
# ---------------------------------------------------------------------------

def _ab_argv(tmp_path, **over):
    options = {
        "before-python": "python-before", "before-stamp": BEFORE,
        "after-python": "python-after", "after-stamp": AFTER,
        "lock": str(tmp_path / "gpu.lock"), "out": str(tmp_path / "matched.ndjson"),
    }
    options.update(over)
    argv = []
    for key, value in options.items():
        flag = "--" + key.replace("_", "-")
        argv += [flag] if value is True else [flag, str(value)]
    return argv + ["--lock-wait", "0"]


def _fake_leg_process(monkeypatch, bench, before=10.0, after=8.0, probe=None,
                      fail_at=None, host_keys=None):
    calls = []

    def run(cmd, env=None, timeout=3600.0):
        calls.append(cmd)
        if probe is not None:
            probe()
        if fail_at is not None and len(calls) == fail_at:
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="leg blew up\n")
        side = cmd[cmd.index("--side") + 1]
        stamp = cmd[cmd.index("--expect-stamp") + 1]
        record = leg(side, int(cmd[cmd.index("--seq") + 1]),
                     int(cmd[cmd.index("--pair") + 1]),
                     before if side == "before" else after, stamp=stamp)
        if host_keys is None:
            record["host_key"] = bench.host_key(cmd[cmd.index("--host-salt") + 1],
                                                node="lab-a")
        else:
            record["host_key"] = host_keys[side]
        text = json.dumps({"kind": "provenance"}) + "\n" + json.dumps(record) + "\n"
        return subprocess.CompletedProcess(cmd, 0, stdout=text, stderr="")

    monkeypatch.setattr(bench, "run_leg_process", run)
    return calls


def _out_records(argv):
    text = pathlib.Path(argv[argv.index("--out") + 1]).read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines()]


def test_ab_alternates_the_sides_and_logs_every_command(monkeypatch, tmp_path, capsys):
    bench = _load()
    calls = _fake_leg_process(monkeypatch, bench)
    argv = _ab_argv(tmp_path)
    assert bench.run_ab(argv) == 0
    # Five pairs by default: about 1 verdict in 500 on unchanged code is
    # not no-change, where three pairs put it near 1 in 10.
    assert [c[c.index("--side") + 1] for c in calls] == [
        "before", "after", "after", "before"] * 2 + ["before", "after"]
    assert [c[c.index("--pair") + 1] for c in calls] == [str(p) for p in range(5) for _ in (0, 1)]
    assert [c[c.index("--seq") + 1] for c in calls] == [str(s) for s in range(10)]
    # The driver holds the GPU lock; a leg never waits for it again.
    assert all("--lock-held" in c for c in calls)
    # One salt per run keys every leg's host placeholder.
    assert len({c[c.index("--host-salt") + 1] for c in calls}) == 1
    records = _out_records(argv)
    assert records[0]["kind"] == "vulkan-speedup-run"
    assert records[0]["outcome"] == "complete"
    assert records[0]["stamps"] == {"before": BEFORE, "after": AFTER}
    # Every command is logged as it ran, except that the salt is withheld
    # and the script is named as the repository names it, not by its path.
    assert [c["command"] for c in records[0]["commands"]] == [
        shlex.join([c[0], "scripts/bench_vulkan_speedup.py"]
                   + c[2:c.index("--host-salt")] + ["--host-salt", "<redacted>"]
                   + c[c.index("--host-salt") + 2:]) for c in calls]
    assert [r["kind"] for r in records[1:-1]] == ["vulkan-speedup-leg"] * 10
    assert records[-1]["kind"] == "vulkan-speedup-verdict"
    assert records[-1]["overall"] == "speedup"
    assert records[-1]["legs"] == {"before": 5, "after": 5}
    assert "overall: speedup" in capsys.readouterr().out


def test_ab_holds_the_gpu_lock_while_legs_run(monkeypatch, tmp_path):
    bench = _load()
    lock = str(tmp_path / "gpu.lock")
    seen = []
    _fake_leg_process(monkeypatch, bench,
                      probe=lambda: seen.append(bench.GpuLock(lock, wait=0.0).acquire()))
    assert bench.run_ab(_ab_argv(tmp_path, lock=lock)) == 0
    assert seen == [False] * 10


def _stale_verdict(tmp_path, argv):
    out = pathlib.Path(argv[argv.index("--out") + 1])
    out.write_text('{"kind": "vulkan-speedup-verdict", "overall": "speedup"}\n',
                   encoding="utf-8")
    return out


def test_ab_refuses_equal_pins_before_any_leg_runs(monkeypatch, tmp_path, capsys):
    bench = _load()
    calls = _fake_leg_process(monkeypatch, bench)
    argv = _ab_argv(tmp_path, after_stamp=BEFORE)
    out = _stale_verdict(tmp_path, argv)
    rc = bench.run_ab(argv)
    captured = capsys.readouterr()
    assert rc == 5 and calls == []
    assert "stamps-equal" in captured.err and "FAIL: stamps equal" in captured.err
    assert f"before stamp {BEFORE} after stamp {BEFORE}" in captured.err
    # An earlier run's verdict does not survive the refusal.
    written = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["kind"] for r in written] == ["vulkan-speedup-refusal"]
    assert written[0]["status"] == "stamps-equal"


def test_ab_without_the_gpu_lock_refuses_and_replaces_a_stale_out(monkeypatch, tmp_path, capsys):
    bench = _load()
    calls = _fake_leg_process(monkeypatch, bench)
    argv = _ab_argv(tmp_path)
    out = _stale_verdict(tmp_path, argv)
    lock = bench.GpuLock(argv[argv.index("--lock") + 1], wait=0.0)
    assert lock.acquire() is True
    try:
        rc = bench.run_ab(argv)
    finally:
        lock.release()
    captured = capsys.readouterr()
    assert rc == 2 and calls == [] and "lock-refused" in captured.err
    written = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["kind"] for r in written] == ["vulkan-speedup-refusal"]
    assert written[0]["status"] == "lock-refused"


def test_ab_fails_when_a_leg_fails_and_leaves_no_verdict(monkeypatch, tmp_path, capsys):
    bench = _load()
    _fake_leg_process(monkeypatch, bench, fail_at=3)
    argv = _ab_argv(tmp_path)
    _stale_verdict(tmp_path, argv)
    assert bench.run_ab(argv) == 1
    captured = capsys.readouterr()
    assert "leg-failed" in captured.err and "exited 1" in captured.err
    assert "leg blew up" in captured.err
    records = _out_records(argv)
    assert [r["kind"] for r in records] == [
        "vulkan-speedup-run", "vulkan-speedup-leg", "vulkan-speedup-leg",
        "vulkan-speedup-refusal"]
    assert records[0]["outcome"] == "leg-failed" and len(records[0]["commands"]) == 3
    assert records[-1]["status"] == "leg-failed"
    assert not any(r.get("overall") == "speedup" for r in records)


def test_ab_refuses_a_pair_that_is_not_matched(monkeypatch, tmp_path, capsys):
    bench = _load()
    _fake_leg_process(monkeypatch, bench,
                      host_keys={"before": "a" * 16, "after": "b" * 16})
    argv = _ab_argv(tmp_path)
    rc = bench.run_ab(argv)
    captured = capsys.readouterr()
    assert rc == 5 and captured.out == ""
    assert "REFUSED" in captured.err and "host_key differs between sides" in captured.err
    last = _out_records(argv)[-1]
    assert last["overall"] == "refused" and last["refusals"]


def test_ab_refuses_fewer_pairs_than_the_minimum_before_any_leg_runs(monkeypatch, tmp_path, capsys):
    bench = _load()
    calls = _fake_leg_process(monkeypatch, bench)
    argv = _ab_argv(tmp_path, pairs=2)
    out = _stale_verdict(tmp_path, argv)
    assert bench.run_ab(argv) == 5
    captured = capsys.readouterr()
    assert calls == [] and "too-few-pairs" in captured.err
    assert "below --min-legs 3" in captured.err
    written = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["kind"] for r in written] == ["vulkan-speedup-refusal"]
    assert written[0]["status"] == "too-few-pairs"


def test_ab_leg_past_its_timeout_refuses_and_replaces_a_stale_out(monkeypatch, tmp_path, capsys):
    bench = _load()
    argv = _ab_argv(tmp_path)
    _stale_verdict(tmp_path, argv)

    def run(cmd, env=None, timeout=3600.0):
        raise subprocess.TimeoutExpired(cmd, timeout)

    monkeypatch.setattr(bench, "run_leg_process", run)
    assert bench.run_ab(argv) == 1
    captured = capsys.readouterr()
    assert "leg-failed" in captured.err and "TimeoutExpired" in captured.err
    # str() of a TimeoutExpired repeats the whole command, salt included.
    assert "timed out after" in captured.err and "--host-salt" not in captured.err
    records = _out_records(argv)
    assert [r["kind"] for r in records] == ["vulkan-speedup-run", "vulkan-speedup-refusal"]
    assert records[0]["outcome"] == "leg-failed"
    assert records[-1]["status"] == "leg-failed"
    assert "--host-salt '<redacted>'" in records[0]["commands"][0]["command"]


def test_ab_with_a_missing_interpreter_refuses_and_replaces_a_stale_out(tmp_path, capsys):
    # Real subprocesses: no interpreter exists at that path.
    bench = _load()
    argv = _ab_argv(tmp_path, before_python=str(tmp_path / "no-such-python"))
    out = _stale_verdict(tmp_path, argv)
    assert bench.run_ab(argv) == 1
    captured = capsys.readouterr()
    assert "leg-failed" in captured.err and "FileNotFoundError" in captured.err
    records = _out_records(argv)
    assert [r["kind"] for r in records] == ["vulkan-speedup-run", "vulkan-speedup-refusal"]
    assert records[-1]["status"] == "leg-failed"
    assert "measured" not in out.read_text().split("vulkan-speedup-refusal")[0]


def test_ab_refuses_its_own_bad_arguments_and_replaces_a_stale_out(monkeypatch, tmp_path, capsys):
    # These used to exit through argparse or a bare SystemExit before any
    # refusal was written, so an earlier verdict survived in --out.
    bench = _load()
    monkeypatch.setattr(bench, "run_leg_process",
                        lambda *a, **k: pytest.fail("no leg may run"))
    bad = {
        "workload": "no-such-workload",
        "pairs": 0,
    }
    for key, value in bad.items():
        argv = _ab_argv(tmp_path, **{key: value})
        _stale_verdict(tmp_path, argv)
        assert bench.run_ab(argv) == bench.EXIT_ENVIRONMENT
        capsys.readouterr()
        records = _out_records(argv)
        assert [r["kind"] for r in records] == ["vulkan-speedup-refusal"]
        assert records[0]["status"] == "usage-refused"
    argv = [a for a in _ab_argv(tmp_path) if a not in ("--after-stamp", AFTER)]
    out = _stale_verdict(tmp_path, argv)
    assert bench.run_ab(argv) == bench.EXIT_ENVIRONMENT
    capsys.readouterr()
    assert [r["status"] for r in _out_records(argv)] == ["usage-refused"]
    assert "measured" not in out.read_text().split("vulkan-speedup-refusal")[0]
    with pytest.raises(SystemExit) as caught:
        bench.run_ab(["--help"])
    assert caught.value.code == 0


def test_ab_leg_failed_records_carry_no_account_path(monkeypatch, tmp_path, capsys):
    # A child's traceback names its source files; a missing interpreter's
    # error names the interpreter. Both used to reach the record as they
    # were, under /home/<account>/.
    bench = _load()
    traceback = ('Traceback (most recent call last):\n  File "'
                 + _home("josh", "venvs", "x", "lib", "python3.11", "site-packages",
                         "mlx", "core.py")
                 + '", line 3, in <module>\nValueError: boom\n')
    monkeypatch.setattr(
        bench, "run_leg_process",
        lambda cmd, env=None, timeout=3600.0: subprocess.CompletedProcess(cmd, 1, "", traceback))
    argv = _ab_argv(tmp_path)
    assert bench.run_ab(argv) == bench.EXIT_WORKLOAD
    capsys.readouterr()
    text = pathlib.Path(argv[argv.index("--out") + 1]).read_text(encoding="utf-8")
    error = _out_records(argv)[-1]["error"]
    assert "/home/<user>/venvs/x/lib" in error and _home("josh") + "/" not in error
    assert not HOME_NAME.search(text)
    # The real subprocess, with no interpreter at that path. The path is
    # named here and not built from tmp_path: on a CI runner the temp
    # directory is not under anyone's home, and nothing would be withheld.
    missing = _home("nobody-xyz", "venvs", "b", "bin", "python")
    monkeypatch.setattr(bench, "run_leg_process", _load().run_leg_process)
    argv = _ab_argv(tmp_path, before_python=missing)
    assert bench.run_ab(argv) == bench.EXIT_WORKLOAD
    captured = capsys.readouterr()
    text = pathlib.Path(argv[argv.index("--out") + 1]).read_text(encoding="utf-8")
    error = _out_records(argv)[-1]["error"]
    assert "FileNotFoundError" in error and "/home/<user>/" in error
    assert not HOME_NAME.search(text) and not HOME_NAME.search(captured.err)


def test_ab_logs_the_script_as_the_repository_names_it(monkeypatch, tmp_path, capsys):
    # The real command needs the script's path on disk; the log names the
    # script as the repository does, so no local path rides along.
    bench = _load()
    calls = _fake_leg_process(monkeypatch, bench)
    argv = _ab_argv(tmp_path)
    assert bench.run_ab(argv) == 0
    capsys.readouterr()
    logged = [c["command"] for c in _out_records(argv)[0]["commands"]]
    assert len(logged) == 10
    assert all(" scripts/bench_vulkan_speedup.py leg --side " in c for c in logged)
    assert not any(HOME_NAME.search(c) for c in logged)
    assert calls[0][1] == str(SCRIPT)


def test_hide_salt_withholds_only_the_salt():
    bench = _load()
    salt = "ab" * 16
    assert bench.hide_salt(["leg", "--host-salt", salt, "--seq", salt]) == [
        "leg", "--host-salt", "<redacted>", "--seq", salt]
    assert bench.hide_salt(["leg", f"--host-salt={salt}"]) == [
        "leg", "--host-salt=<redacted>"]
    assert bench.hide_salt(["leg", "--seq", "3"]) == ["leg", "--seq", "3"]
    # The salt never follows a bare --host-salt twice.
    assert bench.hide_salt(["--host-salt", "--host-salt", salt]) == [
        "--host-salt", "<redacted>", salt]


def test_no_leg_record_carries_the_host_salt(monkeypatch, capsys, tmp_path):
    # host_key is sha256(salt + "\0" + node). Salt and key in one file would
    # let a reader confirm a guessed host name, so the salt stays out.
    salt = "5a" * 16
    rc, records, _, written, _ = _run_leg(
        monkeypatch, capsys, tmp_path, LEG + ["--host-salt", salt])
    assert rc == 0 and len(written) > 1
    logged = " ".join(r["command"] for r in records if "command" in r)
    assert "--host-salt '<redacted>'" in logged
    assert salt not in json.dumps(records) and salt not in json.dumps(written)
    # Withholding the salt does not change the key.
    assert {r["host_key"] for r in written[1:]} == {_load().host_key(salt)}
    # The --host-salt=value form, and a refusal record, withhold it too.
    rc, records, _, written, _ = _run_leg(
        monkeypatch, capsys, tmp_path, LEG + ["--host-salt=" + salt])
    assert rc == 0 and "--host-salt=<redacted>" in records[1]["command"]
    assert salt not in json.dumps(records)
    rc, records, _, written, _ = _run_leg(
        monkeypatch, capsys, tmp_path, LEG + ["--host-salt", salt],
        env={"MLX_OMARCHY_CAPS_SIM": "j314c"})
    # --out already holds the legs measured above, so the refusal is the
    # file's newest record, after them.
    assert rc != 0 and written[-1]["kind"] == "vulkan-speedup-refusal"
    assert written[1]["kind"] == "vulkan-speedup-leg"
    assert "--host-salt '<redacted>'" in written[-1]["command"]
    assert salt not in json.dumps(written) and salt not in json.dumps(records)
    # A shortened flag is not bound (allow_abbrev=False). The command line
    # is refused as a record, and neither the record nor stderr has the
    # salt: argparse's own error text repeats the unrecognized arguments.
    for shape in (["--host-s", salt], ["--ho=" + salt]):
        rc, records, captured, written, _ = _run_leg(
            monkeypatch, capsys, tmp_path, LEG + shape)
        assert rc == _load().EXIT_ENVIRONMENT
        assert written[-1]["kind"] == "vulkan-speedup-refusal"
        assert written[-1]["status"] == "usage-refused"
        assert "<redacted>" in written[-1]["command"]
        assert shape[0].split("=")[0] in written[-1]["command"]
        assert "unrecognized arguments" in written[-1]["error"]
        assert salt not in json.dumps(records) + json.dumps(written)
        assert salt not in captured.out + captured.err


def test_an_unknown_workload_is_refused_before_any_device_is_looked_at(monkeypatch, capsys, tmp_path):
    # find_workload used to run after the header was emitted; an unknown id
    # then exited without a record. It is named with the command line now.
    rc, records, _, written, _ = _run_leg(
        monkeypatch, capsys, tmp_path, LEG + ["--workload", "no-such-workload"])
    assert rc == _load().EXIT_ENVIRONMENT
    assert records == []
    assert written[0]["kind"] == "vulkan-speedup-refusal"
    assert written[0]["status"] == "usage-refused"
    assert "no workload 'no-such-workload'" in written[0]["error"]


def test_no_record_line_leaves_with_an_account_path():
    bench = _load()
    assert bench.record_line({"a": _home("alice", "x", "y"),
                              "b": _home("bob", "x", root="Users")}) == (
        '{"a": "/home/<user>/x/y", "b": "/Users/<user>/x"}\n')
    assert not HOME_NAME.search(bench.record_line({"a": _home("alice", "x", "y")}))
    assert bench.withhold_local_paths("x " + _home("Bob.Mc-1", "z", root="Users")) == (
        "x /Users/<user>/z")


def test_logged_interpreter_without_an_executable_is_a_name():
    bench = _load()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(bench.sys, "executable", None)
        assert bench.logged_interpreter() == "python"


def test_compare_refuses_a_leg_log_it_cannot_read_and_replaces_a_stale_out(tmp_path, capsys):
    bench = _load()
    out = tmp_path / "matched.ndjson"
    argv = ["--legs", str(tmp_path / "no-such-legs.ndjson"), "--out", str(out)]
    out.write_text('{"kind": "vulkan-speedup-verdict", "overall": "speedup"}\n', encoding="utf-8")
    assert bench.run_compare(argv) == bench.EXIT_ENVIRONMENT
    capsys.readouterr()
    assert [r["status"] for r in _out_records(argv)] == ["legs-unreadable"]
    legs = tmp_path / "legs.ndjson"
    legs.write_text('{"kind": "provenance"}\n', encoding="utf-8")
    assert bench.run_compare(["--legs", str(legs), "--out", str(out)]) == bench.EXIT_ENVIRONMENT
    capsys.readouterr()
    assert [r["status"] for r in _out_records(argv)] == ["no-leg-records"]
    # A command line the parser refuses is a refusal record as well.
    out.write_text('{"kind": "vulkan-speedup-verdict", "overall": "speedup"}\n', encoding="utf-8")
    assert bench.run_compare(["--out", str(out)]) == bench.EXIT_ENVIRONMENT
    capsys.readouterr()
    assert [r["status"] for r in _out_records(argv)] == ["usage-refused"]


def _legs_file(folder, name="run.jsonl"):
    path = folder / name
    legs = matched_pair()
    path.write_text("".join(json.dumps(one) + "\n" for one in legs), encoding="utf-8")
    return path, path.read_text(encoding="utf-8")


def _kinds(text):
    return [json.loads(line)["kind"] for line in text.splitlines()]


def test_a_typo_in_compare_never_costs_the_legs_when_out_is_the_legs_log(tmp_path, capsys, monkeypatch):
    # `compare --legs run.jsonl --out run.jsonl` is a sensible call, because a
    # verdict file keeps every leg. A refusal knows only its own record, so
    # written over that file it would leave the legs gone. It is appended.
    bench = _load()
    typo = ["--min-legz", "5"]
    path, text = _legs_file(tmp_path)
    legs = [line for line in text.splitlines()]
    shapes = [(["--legs", str(path)], ["--out", str(path)]),
              (["--legs", str(path)], ["--out=" + str(path)]),
              (["--legs=" + str(path)], ["--out", str(path)])]
    for legs_arg, out_args in shapes:
        path.write_text(text, encoding="utf-8")
        assert bench.run_compare(legs_arg + out_args + typo) == bench.EXIT_ENVIRONMENT
        captured = capsys.readouterr()
        assert "usage-refused" in captured.err and "--min-legz" in captured.err
        lines = path.read_text(encoding="utf-8").splitlines()
        assert lines[:len(legs)] == legs
        assert _kinds(path.read_text(encoding="utf-8"))[-1] == "vulkan-speedup-refusal"
        assert json.loads(lines[-1])["status"] == "usage-refused"
    # However the one file is named twice: a relative name, and a symlink.
    monkeypatch.chdir(tmp_path)
    link = tmp_path / "link.jsonl"
    link.symlink_to(path)
    for legs_name, out_name in (("run.jsonl", "./run.jsonl"), ("run.jsonl", "link.jsonl")):
        path.write_text(text, encoding="utf-8")
        assert bench.run_compare(["--legs", legs_name, "--out", out_name] + typo) == bench.EXIT_ENVIRONMENT
        capsys.readouterr()
        assert path.read_text(encoding="utf-8").splitlines()[:len(legs)] == legs
        assert _kinds(path.read_text(encoding="utf-8"))[-1] == "vulkan-speedup-refusal"
    assert link.is_symlink()
    # The verdict path into the same file is unchanged: every leg, then the verdict.
    path.write_text(text, encoding="utf-8")
    assert bench.run_compare(["--legs", "run.jsonl", "--out", "run.jsonl"]) == 0
    # (that path rewrites each leg through record_line, so compare them parsed)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert ([json.loads(one) for one in lines[:len(legs)]] == [json.loads(one) for one in legs]
            and _kinds(path.read_text(encoding="utf-8"))[-1] == "vulkan-speedup-verdict")


def test_every_compare_refusal_into_the_legs_log_is_appended(tmp_path, capsys):
    bench = _load()
    path = tmp_path / "run.jsonl"
    # No legs in the log: what is there stays, the refusal follows it.
    path.write_text('{"kind": "provenance"}\n', encoding="utf-8")
    argv = ["--legs", str(path), "--out", str(path)]
    assert bench.run_compare(argv) == bench.EXIT_ENVIRONMENT
    capsys.readouterr()
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == '{"kind": "provenance"}'
    assert json.loads(lines[-1])["status"] == "no-leg-records"
    # A separate --out is still replaced, verdict and all.
    out = tmp_path / "verdict.ndjson"
    out.write_text('{"kind": "vulkan-speedup-verdict", "overall": "speedup"}\n', encoding="utf-8")
    assert bench.run_compare(["--legs", str(path), "--out", str(out)]) == bench.EXIT_ENVIRONMENT
    capsys.readouterr()
    assert _kinds(out.read_text(encoding="utf-8")) == ["vulkan-speedup-refusal"]


def test_a_compare_refusal_that_cannot_be_appended_leaves_the_file_alone(tmp_path, capsys):
    if os.geteuid() == 0:
        pytest.skip("root reads and writes past the permissions this test sets")
    bench = _load()
    path = tmp_path / "run.jsonl"
    path.write_text('{"kind": "provenance"}\n', encoding="utf-8")
    path.chmod(0)
    try:
        argv = ["--legs", str(path), "--out", str(path)]
        assert bench.run_compare(argv) == bench.EXIT_ENVIRONMENT
    finally:
        path.chmod(0o644)
    captured = capsys.readouterr()
    assert "legs-unreadable" in captured.err
    written = [json.loads(line) for line in captured.out.splitlines()]
    assert [one["status"] for one in written] == ["legs-unreadable"]
    assert path.read_text(encoding="utf-8") == '{"kind": "provenance"}\n'


def _legs_intact(path, legs):
    lines = path.read_text(encoding="utf-8").splitlines()
    return lines[:len(legs)] == legs


def test_a_typo_in_legs_itself_never_costs_the_legs(tmp_path, capsys):
    # The protection looks at the file, not at the flags. A command line
    # that names --legs wrongly, or not at all, or twice with the log last,
    # gives the flags nothing or the wrong file to compare --out with.
    bench = _load()
    path, text = _legs_file(tmp_path)
    legs = text.splitlines()
    other = tmp_path / "other.ndjson"
    other.write_text(text, encoding="utf-8")
    for argv in (["--leg", str(path), "--out", str(path)],
                 ["--out", str(path)],
                 ["--out=" + str(path)],
                 ["--legs", str(other), "--legs", str(path), "--out", str(path), "--min-legz", "5"]):
        path.write_text(text, encoding="utf-8")
        assert bench.run_compare(argv) == bench.EXIT_ENVIRONMENT
        assert "usage-refused" in capsys.readouterr().err
        assert _legs_intact(path, legs)
        last = json.loads(path.read_text(encoding="utf-8").splitlines()[-1])
        assert last["status"] == "usage-refused" and last["appended"] is True


def test_an_appended_refusal_starts_on_its_own_line(tmp_path, capsys):
    # A log with no line break at its end: a refusal written straight after
    # it would land on the last leg's line, and that leg could not be read.
    bench = _load()
    path, text = _legs_file(tmp_path)
    count = text.count("\n")
    path.write_text(text.rstrip("\n"), encoding="utf-8")
    argv = ["--legs", str(path), "--out", str(path), "--min-legz", "5"]
    assert bench.run_compare(argv) == bench.EXIT_ENVIRONMENT
    capsys.readouterr()
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == count + 1
    assert [json.loads(one)["kind"] for one in lines] == (
        ["vulkan-speedup-leg"] * count + ["vulkan-speedup-refusal"])


def test_ab_and_leg_refusals_keep_legs_already_in_out(monkeypatch, tmp_path, capsys):
    # The same rule for the other two entry points: a refusal that carries no
    # leg of its own never replaces legs already in --out.
    bench = _load()
    path, text = _legs_file(tmp_path)
    legs = text.splitlines()
    for extra in ({"pairs": 0}, {"workload": "bogus"}):
        calls = _fake_leg_process(monkeypatch, bench)
        argv = _ab_argv(tmp_path, out=str(path), **extra)
        path.write_text(text, encoding="utf-8")
        assert bench.run_ab(argv) == bench.EXIT_ENVIRONMENT
        assert "usage-refused" in capsys.readouterr().err
        assert _legs_intact(path, legs) and calls == []
        assert json.loads(path.read_text(encoding="utf-8").splitlines()[-1])["appended"] is True
    # A refusal after a leg of this run's ran writes that leg, as before:
    # the run's own legs, then the refusal, in place of what the file held.
    _fake_leg_process(monkeypatch, bench, fail_at=2)
    argv = _ab_argv(tmp_path, out=str(path))
    path.write_text(text, encoding="utf-8")
    assert bench.run_ab(argv) == 1
    capsys.readouterr()
    lines = path.read_text(encoding="utf-8").splitlines()
    kinds = [json.loads(one)["kind"] for one in lines]
    assert "vulkan-speedup-run" in kinds and kinds[-1] == "vulkan-speedup-refusal"
    assert sum(one == "vulkan-speedup-leg" for one in kinds) == 1
    # leg: its own --out is a summary, so the rule is the same there.
    bench = _bench(monkeypatch, FakeMlx(Clock()))
    path.write_text(text, encoding="utf-8")
    argv = LEG + ["--host-salt", "ab" * 16, "--lock", str(tmp_path / "gpu.lock"),
                  "--lock-wait", "0", "--out", str(path), "--repeats", "0"]
    assert bench.run_leg(argv) == bench.EXIT_ENVIRONMENT
    assert "usage-refused" in capsys.readouterr().err
    assert _legs_intact(path, legs)
    assert json.loads(path.read_text(encoding="utf-8").splitlines()[-1])["status"] == "usage-refused"


def test_a_refused_command_line_replaces_a_stale_out(monkeypatch, capsys, tmp_path):
    # The parser refuses before anything is parsed, so the stale file is
    # found from the command line itself, in either --out shape.
    salt = "3c" * 16
    bench = _bench(monkeypatch, FakeMlx(Clock()))
    for out_shape in ("--out=", "--out "):
        out = tmp_path / ("legs-" + out_shape.strip("=").strip() + ".ndjson")
        out.write_text('{"kind": "vulkan-speedup-verdict", "overall": "speedup"}\n',
                       encoding="utf-8")
        argv = LEG + ["--host-sa=" + salt, "--lock", str(tmp_path / "gpu.lock"),
                      "--lock-wait", "0"] + ([out_shape + str(out)] if out_shape.endswith("=")
                                              else ["--out", str(out)])
        assert bench.run_leg(argv) == bench.EXIT_ENVIRONMENT
        captured = capsys.readouterr()
        written = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
        assert [r["kind"] for r in written] == ["vulkan-speedup-refusal"]
        assert written[0]["status"] == "usage-refused"
        assert "--host-sa=<redacted>" in written[0]["command"]
        assert salt not in json.dumps(written) + captured.out + captured.err
    # Help is help.
    with pytest.raises(SystemExit) as caught:
        bench.run_leg(["--help"])
    assert caught.value.code == 0
    capsys.readouterr()
    # The repeats check is the same kind of refusal, not a traceback.
    rc, _, _, written, _ = _run_leg(monkeypatch, capsys, tmp_path, LEG + ["--repeats", "0"])
    assert rc == bench.EXIT_ENVIRONMENT and written[0]["status"] == "usage-refused"
    assert "--repeats must be at least 1" in written[0]["error"]


# An interpreter that answers `bench_vulkan_speedup.py leg ...` the way a
# measured leg does, without mlx: the driver's real subprocess, lock and
# file paths run end to end.
STUB_INTERPRETER = r'''#!/usr/bin/env python3
import hashlib, json, platform, sys
script = sys.argv[0]
argv = sys.argv[sys.argv.index("leg") + 1:]
def arg(name):
    return argv[argv.index(name) + 1]
side, seq, pair = arg("--side"), int(arg("--seq")), int(arg("--pair"))
stamp, salt = arg("--expect-stamp"), arg("--host-salt")
warm = {"before": 10.0, "after": 8.0}[side]
machine = {"chip": "x86_64", "compatible": None, "os": "Linux",
           "kernel": platform.release(), "governor": None, "power_source": None,
           "boot_id": open("/proc/sys/kernel/random/boot_id").read().strip()}
record = {
    "schema": "vulkan-speedup/1", "kind": "vulkan-speedup-leg", "side": side,
    "seq": seq, "pair": pair, "status": "measured", "error": None,
    "stamp": stamp, "expect_stamp": stamp, "mlx_version": "0.0+" + stamp,
    "build": "release", "provenance": {"verified": "match"},
    "command": " ".join("<redacted>" if a == salt else a for a in sys.argv),
    "tool": {"script": "scripts/bench_vulkan_speedup.py",
             "sha256": hashlib.sha256(open(script, "rb").read()).hexdigest()},
    "env_pins": {"MLX_OMARCHY_CAPS_SIM": ""},
    "host_key": hashlib.sha256((salt + "\0" + platform.node()).encode()).hexdigest()[:16],
    "machine": machine,
    "vulkan": {"available": True, "device_name": "Stub GPU", "driver": "Stub",
               "driver_sha": "d" * 64},
    "procedure": {"warmup": 1, "repeats": 3, "quick": True, "profile": False},
    "workload": {"id": "gemv-dense", "op": "matmul", "dtype": "float16", "seed": 0},
    "cold_ms": warm * 2, "warm_ms": {"median": warm, "mad": 0.0, "n": 3, "samples": [warm] * 3},
    "graph_ms": {"median": 2.0, "mad": 0.0, "n": 3, "samples": [2.0] * 3},
    "host_submit_ms": {"median": 1.0, "mad": 0.0, "n": 3, "samples": [1.0] * 3},
    "output_sha256": "a" * 64, "thermal": None, "load": None, "memory": None,
    "profile": None,
}
print(json.dumps({"kind": "provenance", "verified": "match"}))
print(json.dumps(record))
'''


def test_ab_runs_real_leg_processes_end_to_end(monkeypatch, tmp_path, capsys):
    # A known salt, so the test can look for it in everything written.
    SALT = "0f" * 16
    bench = _load()
    monkeypatch.setattr(bench.secrets, "token_hex", lambda n: SALT)
    stub = tmp_path / "python-stub"
    stub.write_text(STUB_INTERPRETER, encoding="utf-8")
    stub.chmod(0o755)
    argv = _ab_argv(tmp_path, before_python=str(stub), after_python=str(stub),
                    repeats=3, warmup=1, quick=True)
    assert bench.main(["ab"] + argv) == 0
    records = _out_records(argv)
    run = records[0]
    assert run["kind"] == "vulkan-speedup-run" and len(run["commands"]) == 10
    # The interpreter's path is logged with the account name withheld.
    assert run["commands"][0]["command"].startswith(
        bench.withhold_local_paths(str(stub)) + " scripts/bench_vulkan_speedup.py")
    assert " leg --side before --expect-stamp " + BEFORE in run["commands"][0]["command"]
    legs = records[1:-1]
    assert [(leg["side"], leg["seq"]) for leg in legs] == [
        (side, seq) for seq, side in enumerate(
            ["before", "after", "after", "before"] * 2 + ["before", "after"])]
    assert all("--lock-held" in leg["command"] for leg in legs)
    assert records[-1]["overall"] == "speedup"
    # The run's salt is in none of the files the driver wrote or printed.
    out_text = pathlib.Path(argv[argv.index("--out") + 1]).read_text(encoding="utf-8")
    printed = capsys.readouterr()
    assert SALT not in out_text + printed.out + printed.err
    assert "--host-salt '<redacted>'" in run["commands"][0]["command"]


# ---------------------------------------------------------------------------
# on a Vulkan GPU host
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not os.environ.get("MLX_OMARCHY_BENCH_HARDWARE"),
                    reason="set MLX_OMARCHY_BENCH_HARDWARE=1 on a Vulkan GPU host "
                           "with the wheel under test installed")
def test_vulkan_leg_measures_and_logs_on_hardware(tmp_path):
    mx = pytest.importorskip("mlx.core")
    bench = _load()
    stamp = bench.commit_stamp(getattr(mx, "__version__", None))
    out = tmp_path / "leg.ndjson"
    rc = bench.run_leg([
        "--side", "before", "--expect-stamp", stamp or "none", "--quick",
        "--repeats", "5", "--warmup", "2", "--profile",
        "--lock", str(tmp_path / "gpu.lock"), "--lock-wait", "60",
        "--quiesce-timeout", "60", "--out", str(out)])
    records = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    legs = records[1:]
    assert rc == 0 and [leg["status"] for leg in legs] == ["measured"] * len(bench.WORKLOADS)
    for leg in legs:
        assert leg["vulkan"]["available"] is True
        assert leg["warm_ms"]["n"] == 5 and leg["output_sha256"]
        assert leg["stamp"] == stamp == leg["expect_stamp"]
        assert leg["host_key"] is None or len(leg["host_key"]) == 16
