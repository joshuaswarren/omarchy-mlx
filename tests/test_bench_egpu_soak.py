"""Thermal soak loop, telemetry readers and receipt. Every input here is a fixture, never a hardware result."""

import re
from types import SimpleNamespace

import pytest

from scripts import bench_egpu_slots as bench
from scripts import egpu_thermals as thermals
from tests.test_bench_egpu_slots import FakeServer

# The driver's own module objects: `scripts.ci...` would be a second copy, and patching it would do nothing.
gate = bench.soak_gate
SLOTS = 4


def reading(**changes):
    row = {
        "c": 70.0, "cpu_c": 65.0, "gpu_mhz": 2800, "gpu_fan_rpm": 1600, "host_fan_rpm": 1500,
        "active": [], "counters_us": {"gpu:hw_thermal_slowdown": 100},
    }
    return {**row, **changes}


class FakeSensors:
    """Cool, then three throttled readings, then cool again."""

    def __init__(self):
        self.calls = 0

    def describe(self):
        return {"gpu_throttle_source": "fixture", "cpu_throttle_channels": []}

    def read(self):
        self.calls += 1
        if 3 <= self.calls < 6:
            return reading(c=88.0, gpu_fan_rpm=2400, active=["gpu:sw_thermal_slowdown"])
        return reading()


@pytest.fixture
def server():
    fake = FakeServer().start()
    try:
        yield fake
    finally:
        fake.stop()


def samples(*rows):
    return [{"t_ns": i * 500_000_000, **row} for i, row in enumerate(rows)]


CLOCK = {"monotonic_ns": 0, "utc": "2026-12-30T00:00:00+00:00"}


# --- The loop ------------------------------------------------------------------------


def test_soak_runs_back_to_back_and_logs_the_throttle_with_its_time(server, monkeypatch, capsys):
    monkeypatch.setattr(gate, "SOAK_SECONDS", 3)
    monkeypatch.setattr(bench, "SAMPLE_INTERVAL_S", 0.1)
    sampler = bench.SoakSampler(FakeSensors())
    cold, warmup, soak = bench.soak(server.port, sampler, SLOTS)
    sampler.stop.set()
    sampler.join()

    assert soak["end_ns"] - soak["start_ns"] >= 3 * 10**9 and len(soak["waves"]) > 3
    receipt = gate.synthetic()
    del receipt["summary"]
    receipt["workload"].update(slots=SLOTS, soak_s=3)
    receipt.update(cold=cold, warmup=warmup, soak=soak)
    receipt["telemetry"].update(sampler.sensors.describe(), clock=sampler.clock, samples=sampler.samples)
    summary = receipt["summary"] = gate.summarize(receipt)
    gate.report(receipt)

    assert summary["max_gpu_c"]["value"] == 88.0 and summary["max_gpu_fan_rpm"]["value"] == 2400
    [event] = summary["throttle_events"]
    assert event["reason"] == "gpu:sw_thermal_slowdown" and event["end_utc"] is not None
    out = capsys.readouterr().out
    started = re.search(r"^(\S+) .*throttle start: thermal gpu:sw_thermal_slowdown$", out, re.MULTILINE)
    assert started.group(1) == event["start_utc"]
    assert len(re.findall("throttle end", out)) == 1


def test_soak_stops_when_telemetry_stops(server, monkeypatch):
    class Dies(FakeSensors):
        def read(self):
            if self.calls >= 2:
                raise OSError("sensor vanished")
            return super().read()

    monkeypatch.setattr(gate, "SOAK_SECONDS", 30)
    monkeypatch.setattr(bench, "SAMPLE_INTERVAL_S", 0.05)
    with pytest.raises(RuntimeError, match="telemetry stopped: sensor vanished"):
        bench.soak(server.port, bench.SoakSampler(Dies()), SLOTS)


# --- Throttle events -----------------------------------------------------------------


def test_a_throttle_between_two_samples_is_caught_by_its_counter():
    rows = samples(reading(), reading(counters_us={"gpu:hw_thermal_slowdown": 5100}), reading(counters_us={"gpu:hw_thermal_slowdown": 5100}))
    [event] = gate.throttle_events(rows, CLOCK)
    assert event["throttled_us"] == 5000 and event["kind"] == "thermal"
    assert (event["start_utc"], event["duration_s"]) == ("2026-12-30T00:00:00.500+00:00", 0.5)


def test_events_split_on_a_clear_sample_and_stay_open_at_the_end():
    hot = reading(active=["gpu:gt0:thermal"], c=95.0)
    events = gate.throttle_events(samples(hot, reading(), hot, hot), CLOCK)
    assert [e["active_at_start"] for e in events] == [True, False]
    assert events[0]["end_utc"] is not None and events[1]["end_utc"] is None
    assert events[1]["peak_gpu_c"] == 95.0 and events[1]["throttled_us"] is None


@pytest.mark.parametrize(
    "reason, kind",
    [
        ("gpu:reliability", "voltage"), ("gpu:gt1:pl2", "power"), ("cpu:cpu2:cpufreq_cap", "thermal"),
        ("gpu:hw_slowdown", "hardware"), ("gpu:gt0:from_a_newer_driver", "other"),
    ],
)
def test_reasons_are_classified(reason, kind):
    assert gate.kind_of(reason) == kind


def test_a_changed_output_is_counted_not_rejected():
    receipt = gate.synthetic()
    receipt["soak"]["waves"][3]["slots"][1]["text_sha256"] = "f" * 64
    assert gate.summarize(receipt)["changed_outputs"] == 1


def test_negative_controls_reject_every_planted_defect():
    assert gate.negative_controls() == []


# --- Readers -------------------------------------------------------------------------


def write(root, files):
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"{text}\n")


def host_tree(root):
    write(root, {
        "class/hwmon/hwmon0/name": "macsmc_hwmon",
        "class/hwmon/hwmon0/temp1_input": 99000, "class/hwmon/hwmon0/temp1_label": "NAND Flash Temperature",
        "class/hwmon/hwmon0/temp2_input": 73822, "class/hwmon/hwmon0/temp2_label": "P0-cluster Tp06",
        "class/hwmon/hwmon0/temp3_input": 50986, "class/hwmon/hwmon0/temp3_label": "E-cluster Te00",
        "class/hwmon/hwmon0/fan1_input": 1519, "class/hwmon/hwmon0/fan2_input": 1641,
        "class/hwmon/hwmon1/name": "xe", "class/hwmon/hwmon1/device/class": "0x030000",
        "class/hwmon/hwmon1/fan1_input": 9999,
        "class/thermal/cooling_device0/type": "cpufreq-cpu0", "class/thermal/cooling_device0/cur_state": 0,
        "class/thermal/cooling_device1/type": "cpufreq-cpu2", "class/thermal/cooling_device1/cur_state": 3,
    })


def test_host_reads_cpu_clusters_and_chassis_fans_only(tmp_path):
    host_tree(tmp_path)
    host = thermals.HostSensors(tmp_path)
    assert host.read() == {"cpu_c": 73.822, "host_fan_rpm": 1641, "active": ["cpu:cpu2:cpufreq_cap"]}
    (tmp_path / "class/hwmon/hwmon0/temp2_input").unlink()
    with pytest.raises(OSError):
        host.read()


def test_host_without_a_cpu_sensor_is_refused(tmp_path):
    with pytest.raises(RuntimeError, match="no CPU temperature sensor"):
        thermals.HostSensors(tmp_path)


def nvidia(mask):
    # Field order and formatting as driver 620.73.04 prints them.
    card = SimpleNamespace(bus="0001:09:00.0", nvidia=lambda fields: f"73.21, 2880, {mask}, 283467, 25886, 1392764, 0")
    return thermals.NvidiaSensors(card, fans=SimpleNamespace(rpm=lambda: 1640))


def test_nvidia_reading_names_the_active_limits():
    sample = nvidia("0x0000000000000400").read()
    assert (sample["c"], sample["gpu_mhz"], sample["gpu_fan_rpm"]) == (73.21, 2880, 1640)
    assert sample["active"] == ["gpu:reliability"]
    assert sample["counters_us"]["gpu:hw_thermal_slowdown"] == 1392764
    assert nvidia("0x48").read()["active"] == ["gpu:hw_thermal_slowdown"]  # the umbrella bit adds nothing
    assert nvidia("0x8").read()["active"] == ["gpu:hw_slowdown"]
    assert nvidia("0x113").read()["active"] == []  # idle, clock settings, sync boost


def test_xe_reads_throttle_reasons_per_gt_and_refuses_a_card_without_them(tmp_path):
    card = SimpleNamespace(sysfs=tmp_path, device=SimpleNamespace(index=0), temperature=lambda: 62.0)
    with pytest.raises(RuntimeError, match="reports no throttle state"):
        thermals.XeSensors(card)
    write(tmp_path, {
        "tile0/gt0/freq0/act_freq": 2400, "tile0/gt1/freq0/act_freq": 1500,
        "tile0/gt0/freq0/throttle/reason_thermal": 1, "tile0/gt0/freq0/throttle/reason_pl1": 0,
        "tile0/gt1/freq0/throttle/reason_pl2": 0, "tile0/gt0/freq0/throttle/status": 1,
        "hwmon/hwmon14/fan1_input": 1190,
    })
    assert thermals.XeSensors(card).read() == {
        "c": 62.0, "gpu_mhz": 2400, "gpu_fan_rpm": 1190, "active": ["gpu:gt0:thermal"], "counters_us": {},
    }
