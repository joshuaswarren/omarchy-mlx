"""eGPU pool soak contracts. Every card, server and reading here is a fixture, never a hardware result."""

import json
import sys
import time
from types import SimpleNamespace

import pytest

from scripts import bench_egpu_pool_soak as bench
from tests.test_bench_egpu_slots import FakeServer

# The module objects the driver itself uses (it imports them without the `scripts.` prefix).
gate, slots_bench = bench.gate, bench.slots_bench


class FakeCard:
    """Reads `cool` until `hot_after` seconds have passed, then `hot` once, then drops off the bus."""

    def __init__(self, cool=60.0, hot=None, hot_after=0.0):
        self.cool, self.hot, self.hot_after = cool, hot, hot_after
        self.born = time.monotonic()
        self.lost = False

    def temperature(self):
        if self.lost:
            raise RuntimeError("card dropped off the bus")
        if self.hot is not None and time.monotonic() - self.born >= self.hot_after:
            self.lost = True
            return self.hot
        return self.cool

    def fan_rpm(self):
        return None


@pytest.fixture
def pool(monkeypatch):
    """Two fake servers, four slots each, and a soak short enough for a test."""
    monkeypatch.setattr(gate, "SOAK_SECONDS", 2)
    # Fixture waves last ~0.3 s, so the reads between them weigh far more than on hardware.
    monkeypatch.setattr(gate, "MIN_BUSY_FRACTION", 0.2)
    monkeypatch.setattr(slots_bench, "SAMPLE_INTERVAL_S", 0.05)
    servers = [FakeServer(chunk_sleep=0.002, barrier_quiet_s=0.1).start() for _ in range(2)]
    stopped = []

    def stop():
        stopped.append(time.monotonic())
        for server in servers:
            server.stop()
            server.httpd = None

    yield SimpleNamespace(ports=[s.port for s in servers], stop=stop, stopped=stopped)
    for server in servers:
        server.stop()


def receipt_from(records):
    receipt = gate.synthetic(cards=len(records))
    receipt["workload"]["soak_s"] = gate.SOAK_SECONDS
    for device, record in zip(receipt["devices"], records, strict=True):
        device["temperature"]["samples"] = record["samples"]
        device.update(cold=record["cold"], soak=record["soak"])
    receipt["summary"] = gate.summarize(receipt)
    return receipt


# --- Driver ------------------------------------------------------------------------


def test_cool_pool_soaks_the_full_time_and_reports_each_peak(pool):
    records = bench.soak(pool.ports, [FakeCard(61.0), FakeCard(72.5)], gate.CEILING_C, pool.stop)
    receipt = receipt_from(records)
    summary = receipt["summary"]
    assert summary["verdict"] == "pass" and not pool.stopped
    assert [d["peak_c"] for d in summary["devices"]] == [61.0, 72.5]
    assert [d["slots"] for d in summary["devices"]] == [4, 4]
    assert all(d["load"]["soak_s"] >= 2 and d["load"]["waves"] >= 2 for d in summary["devices"])
    assert "**PASS**" in gate.report(receipt)


@pytest.mark.parametrize("hot", [gate.CEILING_C, gate.CEILING_C + 4])
def test_one_hot_card_stops_every_server_and_still_yields_both_peaks(pool, monkeypatch, hot):
    monkeypatch.setattr(gate, "SOAK_SECONDS", 60)
    begin = time.monotonic()
    records = bench.soak(pool.ports, [FakeCard(61.0), FakeCard(72.5, hot, 0.8)], gate.CEILING_C, pool.stop)
    assert len(pool.stopped) == 1 and time.monotonic() - begin < 30
    receipt = receipt_from(records)
    assert receipt["summary"]["verdict"] == "over_ceiling"
    assert [(d["peak_c"], d["over_ceiling"]) for d in receipt["summary"]["devices"]] == [(61.0, False), (hot, True)]
    text = gate.report(receipt)
    assert "**FAIL**" in text and "| 61.0 |" in text and f"| {hot:.1f} |" in text


def test_card_hot_during_the_cold_wave_trips_before_the_soak(pool):
    records = bench.soak(pool.ports, [FakeCard(95.0), FakeCard()], gate.CEILING_C, pool.stop)
    assert pool.stopped and all(not r["soak"]["waves"] for r in records)
    assert receipt_from(records)["summary"]["verdict"] == "over_ceiling"


@pytest.mark.parametrize("error", [RuntimeError, AttributeError])
def test_lost_sensor_ends_the_run_instead_of_passing(pool, error):
    card = FakeCard()

    def temperature():
        if time.monotonic() - card.born > 0.5:
            raise error("sensor vanished")
        return 60.0

    card.temperature = temperature
    with pytest.raises(RuntimeError, match="temperature sampler stopped: sensor vanished"):
        bench.soak(pool.ports, [FakeCard(), card], gate.CEILING_C, pool.stop)
    assert pool.stopped


def test_dead_server_ends_the_run_instead_of_passing(pool):
    with pytest.raises(RuntimeError, match="slot load failed"):
        bench.soak([pool.ports[0], 1], [FakeCard(), FakeCard()], gate.CEILING_C, pool.stop)
    assert pool.stopped


def test_each_server_is_pinned_to_its_own_card(monkeypatch, tmp_path):
    started = []

    class Process:
        def __init__(self, argv, *, env, **_):
            started.append(env[bench.DEVICE_INDEX_ENV])
            self.running = True

        def poll(self):
            return None if self.running else 0

        def terminate(self):
            self.running = False

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr(bench.subprocess, "Popen", Process)
    monkeypatch.setattr(slots_bench, "wait_healthy", lambda log, process: 9000)
    cards = [SimpleNamespace(device=SimpleNamespace(index=i)) for i in (1, 3)]
    logs = [tmp_path / f"{i}.log" for i in (1, 3)]
    with bench.pinned_servers(cards, tmp_path, logs) as (ports, _stop):
        assert ports == [9000, 9000]
    assert started == ["1", "3"]


def test_discovery_pools_every_vulkan_egpu_and_names_the_rest(monkeypatch):
    def row(name, bus, **changes):
        return {"name": name, "pci_bus": bus, "external": True, "device_type": "discrete", "vulkan_available": True, **changes}

    rows = [
        row("inside", "0000:01:00.0", external=False),
        row("a", "0000:02:00.0"),
        row("no-driver", "0000:03:00.0", vulkan_available=False),
        row("b", "0000:04:00.0"),
    ]
    monkeypatch.setitem(sys.modules, "mlx", SimpleNamespace(core=None))
    monkeypatch.setitem(sys.modules, "mlx.core", SimpleNamespace())
    monkeypatch.setattr(bench, "command", lambda *_: json.dumps({"devices": rows}))
    asked = []

    def select(_mx, _inventory, count):
        asked.append(count)
        return [SimpleNamespace(bus=r["pci_bus"]) for r in (rows[1], rows[3])]

    monkeypatch.setattr(bench, "select_cards", select)
    cards, uncovered = bench.discover("info")
    assert asked == [2] and [c.bus for c in cards] == ["0000:02:00.0", "0000:04:00.0"]
    assert uncovered == [{"name": "no-driver", "pci_bus": "0000:03:00.0"}]


# --- Exit status and receipt file ----------------------------------------------------

FAKE_SERVER = """
import sys, time
sys.path.insert(0, {root!r})
from tests.test_bench_egpu_slots import FakeServer
FakeServer(chunk_sleep=0.002, barrier_quiet_s=0.1).start()
time.sleep(120)
"""


@pytest.mark.parametrize("hot, code", [(None, 0), (93.0, 1)])
def test_whole_command_on_two_fake_cards(monkeypatch, tmp_path, capsys, hot, code):
    """main() to receipt with real server processes; only the wheel, model and GPU reads are fake."""
    base = gate.synthetic()
    package = tmp_path / "mlx"
    (package / "lib").mkdir(parents=True)
    (package / "lib" / "libmlx.so").write_bytes(bench.DEVICE_INDEX_ENV.encode())
    script = tmp_path / "server.py"
    script.write_text(FAKE_SERVER.format(root=str(bench.ROOT)))
    identity = {k: v for k, v in base["devices"][0].items() if k in (
        "external", "device_type", "device_name", "driver", "firmware", "sensor")}

    def card(index, *temperatures):
        fake = FakeCard(*temperatures)
        fake.device, fake.bus = SimpleNamespace(index=index, name="synthetic"), f"0000:0{index}:00.0"
        fake.identity = lambda: {"index": index, **identity}
        return fake

    cards = [card(1), card(2, 70.0, hot, 2.0)]
    pins = []
    for key in slots_bench.FORBIDDEN_ENV:
        monkeypatch.delenv(key, raising=False)
    for key in ("HF_HUB_OFFLINE", "MLX_OMARCHY_DEFER_TOKENS", "MLX_DISABLE_COMPILE"):
        monkeypatch.setenv(key, "1")  # check_environment overwrites these; monkeypatch restores them
    monkeypatch.setenv("MLX_OMARCHY_ALLOW_NON_APPLE", "1")
    monkeypatch.setenv("MLX_OMARCHY_FOREIGN_ICD", "1")
    monkeypatch.setenv("VK_DRIVER_FILES", "/fake/icd.json")
    monkeypatch.setattr(gate, "SOAK_SECONDS", 3)
    monkeypatch.setattr(gate, "MIN_BUSY_FRACTION", 0.2)
    monkeypatch.setattr(slots_bench, "SERVER", script)
    monkeypatch.setattr(slots_bench, "reopen_smoke", lambda c: pins.append(bench.os.environ[bench.DEVICE_INDEX_ENV]))
    monkeypatch.setattr(bench, "verified_runtime", lambda: base["runtime"])
    monkeypatch.setattr(bench.mlx_provenance, "provenance_line", lambda _: "fake provenance")
    monkeypatch.setattr(bench, "distribution", lambda _: SimpleNamespace(locate_file=lambda name: tmp_path / name))
    monkeypatch.setattr(bench, "version", lambda _: base["mlx_lm"])
    monkeypatch.setattr(bench, "snapshot", lambda *_, **__: {k: base["workload"][k] for k in (
        "model_type", "model_sha256", "quantization_sha256")})
    monkeypatch.setattr(bench, "discover", lambda _: (cards, []))
    output = tmp_path / "soak.json"
    monkeypatch.setattr(sys, "argv", ["prog", "--model", str(tmp_path), "--output", str(output)])
    if code:
        with pytest.raises(SystemExit) as stopped:
            bench.main()
        assert stopped.value.code == code
    else:
        bench.main()
    receipt = json.loads(output.read_text())
    assert [d["peak_c"] for d in receipt["summary"]["devices"]] == [60.0, hot or 70.0]
    assert receipt["summary"]["verdict"] == ("over_ceiling" if code else "pass")
    assert pins == ["1", "2"] and bench.DEVICE_INDEX_ENV not in bench.os.environ
    assert sorted(p.name for p in tmp_path.glob("*.log")) == ["soak.server1.log", "soak.server2.log"]
    assert gate.report(receipt) in capsys.readouterr().out


@pytest.mark.parametrize("peak, code", [(89.9, 0), (90.0, 1), (97.0, 1)])
def test_driver_and_gate_exit_by_the_ceiling_and_always_leave_a_receipt(monkeypatch, tmp_path, capsys, peak, code):
    def status(module, *argv):
        monkeypatch.setattr(sys, "argv", ["prog", *map(str, argv)])
        try:
            module.main()
        except SystemExit as exc:
            return exc.code or 0
        return 0

    output = tmp_path / "soak.json"
    monkeypatch.setattr(bench, "benchmark", lambda *_: gate.synthetic(peak=peak))
    assert status(bench, "--model", tmp_path, "--output", output) == code
    assert [d["peak_c"] for d in json.loads(output.read_text())["summary"]["devices"]] == [peak, peak]
    capsys.readouterr()
    assert status(gate, output) == code
    assert capsys.readouterr().out.count(f"| {peak:.1f} |") == 2


@pytest.mark.parametrize("value", ["90.5", "0", "nan"])
def test_ceiling_can_be_lowered_but_not_raised(value):
    assert bench.ceiling("75") == 75.0
    with pytest.raises(bench.argparse.ArgumentTypeError):
        bench.ceiling(value)


# --- Gate ----------------------------------------------------------------------------


def test_negative_controls_reject_every_planted_defect():
    assert gate.negative_controls() == []


@pytest.mark.parametrize("cards, shares", [(1, [8]), (2, [4, 4]), (3, [3, 3, 2]), (8, [1] * 8)])
def test_eight_slots_are_split_over_the_pool(cards, shares):
    assert gate.split(cards) == shares
    receipt = gate.synthetic(cards=cards)
    assert [d["slots"] for d in receipt["summary"]["devices"]] == shares


def test_report_names_an_egpu_the_pool_did_not_cover():
    receipt = gate.synthetic()
    receipt["uncovered"] = [{"name": "Card X", "pci_bus": "0000:09:00.0"}]
    assert "not measured (no usable Vulkan driver): Card X (0000:09:00.0)" in gate.report(receipt)
