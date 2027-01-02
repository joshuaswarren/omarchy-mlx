"""Pool and receipt contracts. All inputs here are fixtures, never hardware results."""

import json
import multiprocessing
import os
import subprocess
import sys
from concurrent.futures import Future
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from scripts import bench_egpu_pool as bench
from scripts.ci import egpu_pool_receipt as gate


def inventory():
    rows = [
        {
            "inventory_index": i,
            "vulkan_index": i,
            "name": "Test GPU",
            "device_type": "discrete",
            "external": True,
            "vulkan_available": True,
            "vendor_id": 0x1002,
            "device_id": 42,
            "pci_bus": f"0000:0{i}:00.0",
        }
        for i in range(4)
    ]
    rows[0]["external"] = False
    infos = [
        {
            "device_name": r["name"],
            "pci_bus": r["pci_bus"],
            "vendor_id": r["vendor_id"],
            "device_id": r["device_id"],
            "driver": "test",
            "driver_info": "test",
            "driver_version": 1,
            "architecture": "vulkan",
            "unified_memory": 1,
        }
        for r in rows
    ]  # A discrete card with a host-visible BAR.
    mx = SimpleNamespace(
        gpu="gpu", device_count=lambda _: len(infos), device_info=infos.__getitem__, Device=lambda _, i: i
    )
    return mx, {"devices": rows}


@pytest.mark.parametrize(
    "change",
    [
        {"external": None},
        {"external": False},
        {"device_type": "cpu"},
        {"vulkan_available": False},
        {"pci_bus": "0000:01:00.0"},
        {"device_id": 123},
        {"pci_bus": None},
    ],
)
def test_requires_three_distinct_external_vulkan_cards(change):
    mx, data = inventory()
    assert [c.device.index for c in bench.select_cards(mx, data)] == [1, 2, 3]
    data["devices"][3].update(change)
    with pytest.raises(RuntimeError):
        bench.select_cards(mx, data)


def test_sysfs_only_row_does_not_shift_pins_or_thermal_sensors():
    mx, data = inventory()
    rows = data["devices"]
    rows.insert(0, {**rows[1], "vulkan_available": False, "vulkan_index": None, "pci_bus": "0000:04:00.0"})
    for i, row in enumerate(rows):
        row["inventory_index"] = i
        row["vulkan_index"] = len(rows) - i if row["vulkan_available"] else None
    rows.reverse()
    cards = bench.select_cards(mx, data)
    assert [(c.device.index, c.bus) for c in cards] == [(i, f"0000:0{i}:00.0") for i in (1, 2, 3)]


def test_pool_card_without_a_vulkan_device_is_named_in_the_failure():
    # The shape of #3201: a two-eGPU pool with one card exposing no Vulkan device.
    mx, data = inventory()
    rows = data["devices"][1:3]  # the two external discrete cards, 0000:01 and 0000:02
    infos = [mx.device_info(i) for i in (1, 2)]
    two = SimpleNamespace(
        gpu="gpu", device_count=lambda _: 2, device_info=infos.__getitem__, Device=lambda _, i: i
    )
    rows[1].update({"name": "RTX 5060 Ti", "vulkan_available": False, "vulkan_index": None})
    data["devices"] = rows
    with pytest.raises(RuntimeError, match=r"RTX 5060 Ti \(0000:02:00\.0\) exposes no Vulkan device"):
        bench.select_cards(two, data, count=2)


def test_two_egpu_pool_with_single_vulkan_device_names_missing_card():
    # Exact #3201 host shape: only one external card enumerates in Vulkan (device_count == 1),
    # while the second pool card appears only in sysfs with vulkan_available=False.
    mx, data = inventory()
    rows = data["devices"][1:3]
    rows[0].update({"name": "Intel(R) Arc(tm) Pro B60 Graphics (BMG G21)", "pci_bus": "0001:05:00.0"})
    rows[1].update(
        {
            "name": "NVIDIA GeForce RTX 5060 Ti",
            "pci_bus": "0001:09:00.0",
            "vulkan_available": False,
            "vulkan_index": None,
        }
    )
    b60_info = {**mx.device_info(1), "device_name": rows[0]["name"], "pci_bus": rows[0]["pci_bus"]}
    one_vk = SimpleNamespace(
        gpu="gpu", device_count=lambda _: 1, device_info=lambda i: [b60_info][i], Device=lambda _, i: i
    )
    data["devices"] = rows
    with pytest.raises(
        RuntimeError, match=r"NVIDIA GeForce RTX 5060 Ti \(0001:09:00\.0\) exposes no Vulkan device"
    ):
        bench.select_cards(one_vk, data, count=2)


def test_default_width_names_every_missing_vulkan_pool_card():
    mx, data = inventory()
    data["devices"][3].update(
        {"name": "RTX 5060 Ti", "vulkan_available": False, "vulkan_index": None, "pci_bus": "0000:03:00.0"}
    )
    with pytest.raises(RuntimeError, match=r"RTX 5060 Ti \(0000:03:00\.0\) exposes no Vulkan device"):
        bench.select_cards(mx, data)


def test_identical_cards_require_a_pci_identity_from_the_backend():
    mx, data = inventory()
    mx.device_info(2).pop("pci_bus")
    with pytest.raises(RuntimeError, match="distinct external"):
        bench.select_cards(mx, data)


def test_card_specific_temperature(tmp_path, monkeypatch):
    a, b, c = bench.select_cards(*inventory())
    monkeypatch.setattr(bench.Card, "sysfs", property(lambda card: tmp_path / card.bus))
    for card, values in ((a, [41000, 42500]), (b, [51000])):
        d = card.sysfs / "hwmon/hwmon0"
        d.mkdir(parents=True)
        for n, val in enumerate(values, 1):
            (d / f"temp{n}_input").write_text(str(val))
    assert a.temperature() == 42.5
    assert b.temperature() == 51
    with pytest.raises(RuntimeError, match="no GPU temperature"):
        c.temperature()
    c.info["vendor_id"] = 0x10DE
    with patch.object(bench, "command", return_value="00000000:01:00.0, 40\n00000000:03:00.0, 65") as cmd:
        assert c.temperature() == 65
        assert "--query-gpu=pci.bus_id,temperature.gpu" in cmd.call_args.args
        cmd.return_value = "00000000:01:00.0, 40"
        with pytest.raises(RuntimeError, match="missing NVIDIA"):
            c.temperature()
        cmd.return_value = "00000000:03:00.0, NaN"
        with pytest.raises(ValueError, match="temperature"):
            c.temperature()


def test_card_fan_rpm_reads_the_fastest_tach_or_none(tmp_path, monkeypatch):
    a, b, c = bench.select_cards(*inventory())
    monkeypatch.setattr(bench.Card, "sysfs", property(lambda card: tmp_path / card.bus))
    d = a.sysfs / "hwmon/hwmon0"
    d.mkdir(parents=True)
    (d / "fan1_input").write_text("762")
    (d / "fan2_input").write_text("1104")
    (d / "temp1_input").write_text("50000")
    assert a.fan_rpm() == 1104
    e = b.sysfs / "hwmon/hwmon0"
    e.mkdir(parents=True)
    (e / "temp1_input").write_text("50000")
    assert b.fan_rpm() is None  # a card without a tach records none
    c.info["vendor_id"] = 0x10DE
    assert c.fan_rpm() is None  # nvidia-smi exposes a duty percentage, not an RPM


def test_snapshot_tracks_quantization_and_weights_without_local_paths(tmp_path):
    def config(bits):
        (tmp_path / "config.json").write_text(
            json.dumps({"model_type": "test", "quantization": {"bits": bits}})
        )

    config(4)
    with pytest.raises(ValueError):
        bench.snapshot(tmp_path)
    weights = tmp_path / "model.safetensors"
    weights.write_bytes(b"first")
    first = bench.snapshot(tmp_path)
    weights.write_bytes(b"second")
    assert first["model_sha256"] != bench.snapshot(tmp_path)["model_sha256"]
    config(8)
    assert first["quantization_sha256"] != bench.snapshot(tmp_path)["quantization_sha256"]
    assert str(tmp_path) not in json.dumps(first)


def worker_fixture(device, barrier):
    """Drive the real handler, pinning and generation loop inside a spawned worker."""
    mx, _ = inventory()
    mx.random = SimpleNamespace(seed=lambda _: None)
    mx.default_device = lambda: mx.gpu
    mx.synchronize = lambda: None
    mx.array = list
    tokenizer = SimpleNamespace(encode=lambda _: [1, 2, 3])

    def stream(model, tok, prompt, *, max_tokens, sampler):
        assert not tok.eos_token_ids and sampler is None
        for i in range(max_tokens):
            yield SimpleNamespace(token=i, prompt_tokens=len(prompt))
            if not i:
                barrier.wait(15)  # a serialized wave cannot pass

    lm = SimpleNamespace(load=lambda _: (None, tokenizer), stream_generate=stream)
    modules = {"mlx": SimpleNamespace(core=mx), "mlx.core": mx, "mlx_lm": lm}
    with (
        patch.dict(sys.modules, modules),
        patch.object(bench, "verified_runtime", return_value={}),
        patch.object(bench, "make_dispatch_reader", return_value=iter(range(20)).__next__),
    ):
        return bench.model_target(device, model_path="test", provenance={})


def test_real_pool_concurrent_slots_and_dispatch_counts(monkeypatch, tmp_path, receipt):
    # Run the entire orchestrator, substituting hardware and model only. The barrier
    # inside each generator requires all the workers to be executing concurrently.
    mx, data = inventory()
    reopened = []

    def command(*args):
        if args[0] == "git":
            return "1" * 40
        if "--list-devices" in args:
            return json.dumps(data)
        assert args[1] == "--device" and args[3] == "--trace-smoke"
        reopened.append(int(args[2]))
        return "buffer round trip: OK (test bytes, device Test GPU)"

    measure = bench.measure_level

    def run(cards, target):
        barrier = multiprocessing.get_context("spawn").Barrier(len(cards))
        return measure(cards, partial(worker_fixture, barrier=barrier))

    (tmp_path / "lib").mkdir()
    (tmp_path / "lib/libmlx.so").write_bytes(bench.DEVICE_INDEX_ENV.encode())
    monkeypatch.setattr(bench, "distribution", lambda _: SimpleNamespace(locate_file=lambda _: tmp_path))
    monkeypatch.setattr(bench, "version", lambda _: "0.32.0")
    monkeypatch.setattr(bench, "verified_runtime", lambda: receipt["runtime"])
    monkeypatch.setattr(bench.mlx_provenance, "provenance_line", lambda _: "fixture")
    monkeypatch.setattr(bench, "snapshot", lambda _: receipt["workload"])
    monkeypatch.setattr(bench, "command", command)
    monkeypatch.setattr(bench, "measure_level", run)
    monkeypatch.setattr(bench.Card, "temperature", lambda c: 40 + c.device.index)
    for i in (1, 2, 3):
        monkeypatch.setenv(f"EGPU_FIRMWARE_{i}", "test")
    with patch.dict(os.environ), patch.dict(sys.modules, {"mlx": SimpleNamespace(core=mx), "mlx.core": mx}):
        result = bench.benchmark(tmp_path)

    assert reopened == [1, 2, 3]
    assert [row["agent_slots"] for row in result["summary"]] == [1, 2, 3]
    assert str(tmp_path) not in json.dumps(result)
    assert "Wall tok/s" in gate.report(json.loads(json.dumps(result)))
    for row in result["levels"][-1]["rounds"]:
        assert [s["after_c"] for s in row["slots"]] == [41, 42, 43]
        assert all(s["vk_compute_dispatches"] == 1 for s in row["slots"])


def test_eviction_and_timeout_are_not_results():
    card = bench.select_cards(*inventory())[0]
    future = Future()
    pool = SimpleNamespace(submit=lambda _: future, evicted=[card.device])
    with pytest.raises(TimeoutError):
        bench.wave(pool, [card.device], timeout=0)
    future.set_result({"index": card.device.index})
    with pytest.raises(RuntimeError, match="device loss"):
        bench.wave(pool, [card.device])


@pytest.fixture
def receipt():
    def wave(n, seconds, warmup=False):
        slots = [
            {
                "index": i,
                "prompt_tokens": 3,
                "completion_tokens": 64,
                "ids_digest": "a" * 16,
                "first_ns": 100_000_000,
                "last_ns": 730_000_000,
                "vk_compute_dispatches": 1,
                **({} if warmup else {"before_c": 40 + i, "after_c": 45 + i}),
            }
            for i in range(n)
        ]
        return {"wall_ns": int(seconds * 1e9), "slots": slots}

    levels = [
        {"width": n, "warmup": wave(n, 30, True), "rounds": [wave(n, s) for s in (8, wall, 1)]}
        for n, wall in enumerate((2, 2.5, 4), 1)
    ]
    devices = [
        {
            "index": i,
            "external": True,
            "reopen": True,
            "device_name": "fixture",
            "driver": "test",
            "firmware": "test",
            "sensor": "test",
            "before_c": 40,
            "after_c": 50,
        }
        for i in range(3)
    ]
    hashes = {k + "_sha256": "1" * 64 for k in ("model", "quantization", "prompt")}
    runtime = {
        "dist": "mlx-omarchy",
        "verified": "match",
        "version_match": True,
        "files": [{"match": True, "sha256": "2" * 64, "record_sha256": "2" * 64} for _ in range(2)],
    }
    data = {
        "schema": "egpu-pool-v1",
        "kernel": "test",
        "command": "test",
        "started_utc": "2026-01-01T00:00:00+00:00",
        "mlx_lm": "0.32.0",
        "provenance": "fixture",
        "source_commit": "1" * 40,
        "devices": devices,
        "runtime": runtime,
        "workload": hashes,
        "levels": levels,
    }
    data["summary"] = gate.summarize(data)
    return data


def test_median_of_shared_wall_rates_not_sum_of_decodes(receipt):
    rows = receipt["summary"]
    assert [r["aggregate_tok_s"] for r in rows] == [32, 51.2, 48]
    assert [r["scaling_factor"] for r in rows] == [1, 1.6, 1.5]
    assert rows[2]["devices"][2]["decode_tok_s"] == 100
    assert rows[2]["devices"][2]["max_sample_c"] == 47
    assert "1.500×" in gate.report(receipt)


@pytest.mark.parametrize(
    "fault",
    [
        "short",
        "nan",
        "missing",
        "serial",
        "duplicate",
        "output",
        "timing",
        "trace",
        "reopen",
        "external",
        "wheel",
        "factor",
        "width",
        "round",
    ],
)
def test_receipt_rejects_invalid_measurements(receipt, fault):
    level = receipt["levels"][2]
    slot = level["rounds"][0]["slots"][0]
    faults = {
        "short": lambda: slot.update(completion_tokens=63),
        "nan": lambda: slot.update(after_c=float("nan")),
        "missing": lambda: slot.pop("before_c"),
        "serial": lambda: slot.update(first_ns=800_000_000, last_ns=900_000_000),
        "duplicate": lambda: slot.update(index=1),
        "output": lambda: slot.update(ids_digest="b" * 16),
        "timing": lambda: slot.update(last_ns=10**12),
        "trace": lambda: slot.update(vk_compute_dispatches=0),
        "reopen": lambda: receipt["devices"][1].update(reopen=False),
        "external": lambda: receipt["devices"][2].update(external=False),
        "wheel": lambda: receipt["runtime"].update(verified="mismatch"),
        "factor": lambda: receipt["summary"][1].update(scaling_factor=2),
        "width": lambda: receipt["levels"].pop(),
        "round": lambda: level["rounds"].pop(),
    }
    faults[fault]()
    with pytest.raises((ValueError, KeyError)):
        gate.report(receipt)


def test_gate_cli_requires_valid_file(receipt, tmp_path):
    path = tmp_path / "test.json"

    def run():
        return subprocess.run(
            [sys.executable, gate.__file__, str(path)],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )

    assert run().returncode != 0
    path.write_text("{")
    assert run().returncode != 0
    path.write_text(json.dumps(receipt))
    assert run().stdout.strip() == gate.report(receipt)


def test_no_simulation_receipt(tmp_path):
    out = tmp_path / "receipt.json"
    result = subprocess.run(
        [sys.executable, bench.__file__, "--model", str(tmp_path), "--output", str(out)],
        env={**os.environ, "MLX_OMARCHY_CAPS_SIM": "fixture"},
        timeout=10,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 3 and not out.exists()


def test_forced_glvnd_vendor_is_refused(tmp_path):
    # jw16's /etc/environment pins the Mesa EGL vendor; under it the NVIDIA ICD refuses vkCreateInstance.
    out = tmp_path / "receipt.json"
    env = {k: v for k, v in os.environ.items() if k != "MLX_OMARCHY_CAPS_SIM"}
    result = subprocess.run(
        [sys.executable, bench.__file__, "--model", str(tmp_path), "--output", str(out)],
        env={**env, "__EGL_VENDOR_LIBRARY_FILENAMES": "/usr/share/glvnd/egl_vendor.d/50_mesa.json"},
        timeout=10,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0 and "unset __EGL_VENDOR_LIBRARY_FILENAMES" in result.stderr
    assert not out.exists()
