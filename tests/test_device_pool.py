"""eGPU device pool: enumeration, balanced dispatch, failover.

The pool runs one spawned worker process per device, each pinned with
MLX_OMARCHY_DEVICE_INDEX, so these tests exercise real processes and the
real environment seam. No GPU is needed: the worker target echoes the
index it was pinned to instead of evaluating a tensor.
"""

import json
import os
import subprocess
import sys
import time
import types
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "serve"))

from mlx_omarchy_serve import device_pool  # noqa: E402

# Bounded: a pool that deadlocks fails the test instead of hanging CI.
T = 60

EGPU_A = device_pool.PoolDevice(0, "AMD Radeon RX 9070", "egpu")
EGPU_B = device_pool.PoolDevice(1, "Intel Arc Pro B60", "egpu")
INTERNAL = device_pool.PoolDevice(2, "Apple M1 Max", "internal")


def echo_device_target(device):
    """Worker entry: answer with the index this process is pinned to."""
    pinned = os.environ[device_pool.DEVICE_INDEX_ENV]
    assert pinned == str(device.index), (pinned, device.index)

    def handle(request):
        # The card at index 0 is the one that disconnects in these tests.
        if request == "exit" and device.index == 0:
            os._exit(1)  # device loss that takes the worker down with it
        if request == "lost" and device.index == 0:
            raise RuntimeError(
                "[omarchy] vkQueueSubmit(...) failed with VK_ERROR_DEVICE_LOST")
        if request == "lost-everywhere":
            raise RuntimeError(  # a bad submit, not a disconnect (issue #526)
                "[omarchy] vkQueueSubmit(...) failed with VK_ERROR_DEVICE_LOST")
        if request == "slow-exit":
            time.sleep(0.3)
            os._exit(1)
        if request == "boom":
            raise ValueError("discrete-GPU allocation refused: working set")
        if request == "boom-oserror":
            raise FileNotFoundError("model path missing")  # OSError family, from the handler
        if request == "boom-eof":
            raise EOFError("handler EOF")               # same family as a worker exit
        if request == "boom-pipe":
            raise BrokenPipeError("handler pipe")       # same family as a worker exit
        return {"pinned": int(pinned), "request": request, "pid": os.getpid()}

    return handle


def vanished_egpu_target(device):
    """Worker entry: the eGPU disappeared before its worker could start."""
    if device.kind == "egpu":
        raise ValueError(f"[omarchy] device index {device.index} is out of range;"
                         " the backend enumerated fewer devices than the pool")
    return echo_device_target(device)


def fake_mx(infos):
    """mlx.core surface the pool reads: Device, device_count, device_info."""
    mx = types.SimpleNamespace(gpu="gpu")

    def device_info(d):
        return dict(infos[d.index])

    mx.Device = lambda device_type, index: types.SimpleNamespace(
        device_type=device_type, index=index)
    mx.device_count = lambda device_type: len(infos) if device_type == "gpu" else 0
    mx.device_info = device_info
    return mx


def test_enumerate_devices_classifies_egpus_and_internal():
    mx = fake_mx([
        {"device_name": "AMD Radeon RX 9070", "architecture": "vulkan"},
        {"device_name": "Intel Arc Pro B60", "architecture": "vulkan"},
        {"device_name": "Apple M1 Max (G0G)", "architecture": "borealis"},
    ])
    devices = device_pool.enumerate_devices(mx)
    assert [(d.index, d.name, d.kind) for d in devices] == [
        (0, "AMD Radeon RX 9070", "egpu"),
        (1, "Intel Arc Pro B60", "egpu"),
        (2, "Apple M1 Max (G0G)", "internal"),
    ]


def test_honeykrisp_driver_name_is_the_internal_gpu():
    mx = fake_mx([{"device_name": "Apple M1", "architecture": "honeykrisp"}])
    assert [d.kind for d in device_pool.enumerate_devices(mx)] == ["internal"]


@pytest.mark.parametrize("exc, expected", [
    (RuntimeError("[omarchy] vkQueueSubmit(...) failed with VK_ERROR_DEVICE_LOST"), True),
    (RuntimeError("discrete-GPU allocation refused: working set exceeds VRAM"), False),
    (ValueError("VK_ERROR_DEVICE_LOST"), False),  # only the backend's RuntimeError
    (OSError("VK_ERROR_DEVICE_LOST"), False),
])
def test_is_device_lost_matches_only_the_backend_marker(exc, expected):
    assert device_pool.is_device_lost(exc) is expected


def test_requests_are_balanced_across_egpus():
    with device_pool.DevicePool(echo_device_target,
                                devices=[EGPU_A, EGPU_B, INTERNAL]) as pool:
        results = [pool.submit(i).result(timeout=T) for i in range(8)]
    assert sorted(r["pinned"] for r in results) == [0, 0, 0, 0, 1, 1, 1, 1]


def gpu_row(device, total_gib, used_gib, busy):
    return {
        "name": device.name,
        "pci_bus": device.pci_bus,
        "device_type": "discrete",
        "vulkan_available": True,
        "external": True,
        "vram_capacity_bytes": total_gib << 30,
        "vram_used_bytes": used_gib << 30,
        "gpu_busy_percent": busy,
    }


def mock_inventory(monkeypatch, rows):
    def run(cmd, *, check, capture_output, timeout):
        assert cmd == ["mlx-omarchy-info", "--list-devices", "--json"]
        assert check and capture_output and 0 < timeout <= 5
        return subprocess.CompletedProcess(cmd, 0, json.dumps({"devices": rows}))

    monkeypatch.setattr(subprocess, "run", run)


def test_high_priority_routes_to_egpu_with_most_free_vram_and_lowest_load(monkeypatch):
    # Same name, opposite inventory and backend order. The larger heap
    # has only 2 GiB free; backend index 1 has 12 GiB free and is less busy.
    devices = device_pool.enumerate_devices(fake_mx([
        {"device_name": "Twin", "pci_bus": "0000:05:00.0"},
        {"device_name": "Twin", "pci_bus": "0000:09:00.0"},
        {"device_name": INTERNAL.name, "architecture": "borealis"},
    ]))
    a, b, internal = devices
    rows = [
        dict(gpu_row(b, 16, 4, 8.5), inventory_index=0),
        dict(gpu_row(a, 24, 22, 90), inventory_index=1),
        dict(gpu_row(internal, 64, 0, 0), external=False),
    ]
    mock_inventory(monkeypatch, rows)
    with device_pool.DevicePool(echo_device_target, devices=devices) as pool:
        reply = pool.submit("urgent", priority=1).result(timeout=T)
        assert (reply["pinned"], reply["request"]) == (1, "urgent")
        assert pool.running_devices == (b,)


def test_priority_refreshes_load_and_breaks_free_vram_ties(monkeypatch):
    rows = [gpu_row(EGPU_A, 16, 4, 75), gpu_row(EGPU_B, 24, 12, 5)]
    mock_inventory(monkeypatch, rows)
    with device_pool.DevicePool(echo_device_target, devices=[EGPU_A, EGPU_B]) as pool:
        assert pool.submit(1, priority=1).result(timeout=T)["pinned"] == 1
        rows[0]["gpu_busy_percent"] = 0
        assert pool.submit(2, priority=1).result(timeout=T)["pinned"] == 0


def test_only_priority_prefers_free_bytes_over_heap_size_and_busy_percent(monkeypatch):
    rows = [gpu_row(EGPU_A, 24, 23, 0), gpu_row(EGPU_B, 16, 4, 25)]
    mock_inventory(monkeypatch, rows)
    with device_pool.DevicePool(echo_device_target, devices=[EGPU_A, EGPU_B]) as pool:
        assert [pool.submit(i).result(timeout=T)["pinned"] for i in range(2)] == [0, 1]
        assert pool.submit(2, priority=1).result(timeout=T)["pinned"] == 1


def test_unknown_load_is_not_idle_and_evicted_cards_cannot_win(monkeypatch):
    rows = [gpu_row(EGPU_A, 24, 0, None), gpu_row(EGPU_B, 16, 4, 25)]
    mock_inventory(monkeypatch, rows)
    with device_pool.DevicePool(echo_device_target, devices=[EGPU_A, EGPU_B, INTERNAL]) as pool:
        assert pool.submit(1, priority=1).result(timeout=T)["pinned"] == 1
        rows[0]["gpu_busy_percent"] = 0
        assert pool.submit("lost", priority=1).result(timeout=T)["pinned"] == 1
        assert pool.evicted == (EGPU_A,)
        assert pool.submit(2, priority=1).result(timeout=T)["pinned"] == 1


def test_inventory_timeout_keeps_normal_balancing(monkeypatch):
    def timeout(cmd, **kwargs):
        raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])

    monkeypatch.setattr(subprocess, "run", timeout)
    with device_pool.DevicePool(echo_device_target, devices=[EGPU_A, EGPU_B]) as pool:
        assert [pool.submit(i, priority=1).result(timeout=T)["pinned"]
                for i in range(2)] == [0, 1]


# Thermal routing of slot admissions (G29). Two eGPUs with PCI addresses so
# the telemetry has a stable ID. A has the larger free VRAM and is the less
# busy card, so free VRAM and load alone pick it every time.
HOT_A = device_pool.PoolDevice(0, "AMD Radeon RX 9070", "egpu", "0000:05:00.0")
COOL_B = device_pool.PoolDevice(1, "AMD Radeon RX 9070", "egpu", "0000:09:00.0")
# A over B by free VRAM and load: 22 GiB free at 5% busy against 4 GiB at 60%.
A_WINS_ROWS = [gpu_row(HOT_A, 24, 2, 5), gpu_row(COOL_B, 16, 12, 60)]


def lost_on_index_1_target(device):
    """Worker entry: the card at index 1 loses its device on "lost"."""
    def handle(request):
        if request == "lost" and device.index == 1:
            raise RuntimeError(
                "[omarchy] vkQueueSubmit(...) failed with VK_ERROR_DEVICE_LOST")
        return {"pinned": device.index}
    return handle


def test_slot_admission_goes_to_the_coolest_egpu_and_reports_both_levels(monkeypatch):
    rows = [gpu_row(HOT_A, 24, 2, 5), gpu_row(COOL_B, 16, 12, 60)]
    rows[0]["thermal_throttle_level"] = 2  # eGPU-A
    rows[1]["thermal_throttle_level"] = 0  # eGPU-B
    mock_inventory(monkeypatch, rows)
    with device_pool.DevicePool(echo_device_target, devices=[HOT_A, COOL_B]) as pool:
        reply = pool.submit("slot", priority=1).result(timeout=T)
        assert (reply["pinned"], reply["request"]) == (1, "slot")
        assert pool.running_devices == (COOL_B,)
        admission = pool.admissions[-1]
        assert admission["event"] == "slot_admission"
        assert admission["device_id"] == "0000:09:00.0"  # eGPU-B, not the roomier card
        assert admission["device_index"] == 1
        assert admission["throttle_levels"] == {"0000:05:00.0": 2, "0000:09:00.0": 0}
        assert admission["safe_throttle_level"] == 0
        assert admission["thermal_routing"] is True
        assert admission["attempt"] == 0


def test_without_a_reported_throttle_free_vram_still_decides(monkeypatch):
    mock_inventory(monkeypatch, A_WINS_ROWS)
    with device_pool.DevicePool(echo_device_target, devices=[HOT_A, COOL_B]) as pool:
        assert pool.submit(1, priority=1).result(timeout=T)["pinned"] == 0
        admission = pool.admissions[-1]
        assert admission["device_id"] == "0000:05:00.0"
        # No row carried the key: both levels are unreported, not 0.
        assert admission["throttle_levels"] == {"0000:05:00.0": None, "0000:09:00.0": None}
        assert admission["thermal_routing"] is False


def test_equal_throttle_levels_fall_back_to_free_vram(monkeypatch):
    rows = [gpu_row(HOT_A, 24, 2, 5), gpu_row(COOL_B, 16, 12, 60)]
    rows[0]["thermal_throttle_level"] = rows[1]["thermal_throttle_level"] = 2
    mock_inventory(monkeypatch, rows)
    with device_pool.DevicePool(echo_device_target, devices=[HOT_A, COOL_B]) as pool:
        assert pool.submit(1, priority=1).result(timeout=T)["pinned"] == 0
        assert pool.admissions[-1]["thermal_routing"] is True


def test_a_cool_card_without_a_complete_reading_still_cannot_win(monkeypatch):
    # Unknown load is not idle: the throttle level orders the cards that
    # compete, it does not let an unread card into the race.
    rows = [gpu_row(HOT_A, 24, 2, 5), gpu_row(COOL_B, 16, 12, 60)]
    rows[0]["thermal_throttle_level"] = 2
    rows[1]["thermal_throttle_level"] = 0
    rows[1]["vram_used_bytes"] = None
    mock_inventory(monkeypatch, rows)
    with device_pool.DevicePool(echo_device_target, devices=[HOT_A, COOL_B]) as pool:
        assert pool.submit(1, priority=1).result(timeout=T)["pinned"] == 0
        # The levels are still reported, so the placement can be questioned.
        assert pool.admissions[-1]["throttle_levels"] == {"0000:05:00.0": 2, "0000:09:00.0": 0}


def test_a_reported_throttle_loses_to_a_card_that_reports_none(monkeypatch):
    rows = [gpu_row(HOT_A, 24, 2, 5), gpu_row(COOL_B, 16, 12, 60)]
    rows[0]["thermal_throttle_level"] = 2
    mock_inventory(monkeypatch, rows)
    with device_pool.DevicePool(echo_device_target, devices=[HOT_A, COOL_B]) as pool:
        assert pool.submit(1, priority=1).result(timeout=T)["pinned"] == 1
        assert pool.admissions[-1]["throttle_levels"] == {"0000:05:00.0": 2, "0000:09:00.0": None}


def test_ordinary_submissions_neither_scan_nor_record(monkeypatch):
    def run(cmd, **kwargs):
        raise AssertionError(f"an ordinary submission scanned the inventory: {cmd}")

    monkeypatch.setattr(subprocess, "run", run)
    with device_pool.DevicePool(echo_device_target, devices=[HOT_A, COOL_B]) as pool:
        assert pool.submit(1).result(timeout=T)["pinned"] == 0
        assert pool.admissions == ()


def test_on_admission_receives_each_payload_and_survives_a_raising_callback(monkeypatch):
    rows = [gpu_row(HOT_A, 24, 2, 5), gpu_row(COOL_B, 16, 12, 60)]
    rows[0]["thermal_throttle_level"] = 2
    mock_inventory(monkeypatch, rows)
    seen = []
    with device_pool.DevicePool(echo_device_target, devices=[HOT_A, COOL_B],
                                on_admission=seen.append) as pool:
        assert pool.submit(1, priority=1).result(timeout=T)["pinned"] == 1
    assert seen == list(pool.admissions)
    assert [p["device_id"] for p in seen] == ["0000:09:00.0"]

    def sink_down(payload):
        raise RuntimeError("telemetry sink down")

    with device_pool.DevicePool(echo_device_target, devices=[HOT_A, COOL_B],
                                on_admission=sink_down) as pool:
        assert pool.submit(1, priority=1).result(timeout=T)["pinned"] == 1
        assert pool.admissions[-1]["device_id"] == "0000:09:00.0"


def test_the_failover_hop_is_a_second_payload(monkeypatch):
    rows = [gpu_row(HOT_A, 24, 2, 5), gpu_row(COOL_B, 16, 12, 60)]
    rows[0]["thermal_throttle_level"] = 2
    rows[1]["thermal_throttle_level"] = 0
    mock_inventory(monkeypatch, rows)
    with device_pool.DevicePool(lost_on_index_1_target, devices=[HOT_A, COOL_B]) as pool:
        assert pool.submit("lost", priority=1).result(timeout=T)["pinned"] == 0
        assert pool.evicted == (COOL_B,)
        assert [(a["device_id"], a["attempt"]) for a in pool.admissions] == [
            ("0000:09:00.0", 0),  # the cool card, which then lost its device
            ("0000:05:00.0", 1)]  # the one failover hop
        assert pool.admissions[-1]["throttle_levels"] == {"0000:05:00.0": 2, "0000:09:00.0": 0}


@pytest.mark.parametrize("value, expected", [
    (0, 0), (3, 3), (None, None), (1.0, None), (True, None), ("2", None), (-1, None),
])
def test_throttle_level_is_a_non_negative_integer_or_unreported(value, expected):
    assert device_pool._throttle_level({"thermal_throttle_level": value}) == expected
    assert device_pool._throttle_level({}) is None


def test_reading_rank_is_coolest_then_most_free_vram_then_least_busy():
    cool = device_pool.InventoryReading(4 << 30, 60.0, 0)
    hot = device_pool.InventoryReading(22 << 30, 5.0, 2)
    assert cool.rank < hot.rank
    assert device_pool.InventoryReading(None, 60.0, 0).rank is None
    assert device_pool.InventoryReading(4 << 30, None, 0).rank is None
    assert device_pool.PoolDevice(0, "Twin", "egpu").device_id == "Twin"
    assert COOL_B.device_id == "0000:09:00.0"


# Thermal-aware slot admission pause/queue/resume (G29).


def _wait_until(predicate, timeout=5.0, step=0.01):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(step)
    return predicate()


def test_thermal_admission_gate_hysteresis_and_fail_safe_unreported():
    gate = device_pool.ThermalAdmissionGate(threshold_c=80.0, safe_temp_c=75.0)
    assert gate.paused is False
    assert gate.evaluate(None) is True
    assert gate.evaluate(80.0) is True  # at threshold is still safe
    assert gate.paused is False

    # Exceeding threshold pauses admission.
    assert gate.evaluate(80.1) is False
    assert gate.paused is True
    assert gate.last_temp_c == 80.1

    # Unreported/malformed reading while paused stays fail-safe paused.
    assert gate.evaluate(None) is False
    assert gate.evaluate(float("nan")) is False
    assert gate.paused is True

    # Cooling into the hysteresis band (75.0..80.0) stays paused.
    assert gate.evaluate(79.0) is False
    assert gate.evaluate(75.0) is False
    assert gate.paused is True

    # Cooling strictly below the safe level resumes admission.
    assert gate.evaluate(74.9) is True
    assert gate.paused is False
    assert gate.last_temp_c == 74.9

    # Warming back into the band does not re-pause until threshold is exceeded.
    assert gate.evaluate(79.5) is True
    assert gate.paused is False


@pytest.mark.parametrize("kwargs", [
    {"threshold_c": 0.0},
    {"threshold_c": -5.0},
    {"threshold_c": float("nan")},
    {"threshold_c": True},
    {"threshold_c": 80.0, "safe_temp_c": 85.0},
    {"threshold_c": 80.0, "safe_temp_c": float("inf")},
    {"threshold_c": 80.0, "safe_temp_c": False},
])
def test_thermal_admission_gate_rejects_invalid_thresholds(kwargs):
    with pytest.raises(ValueError):
        device_pool.ThermalAdmissionGate(**kwargs)


@pytest.mark.parametrize("value, expected", [
    (72, 72.0), (85.5, 85.5), (0, 0.0), (None, None),
    (True, None), ("85", None), (float("nan"), None), (float("inf"), None),
])
def test_temperature_c_parses_finite_numbers_only(value, expected):
    assert device_pool._temperature_c({"temperature_c": value}) == expected
    assert device_pool._temperature_c({}) is None


def test_slot_creation_rejected_and_queued_above_threshold_then_resumes_after_cooling():
    """Integration: real spawned workers, simulated pool temperature."""
    sim_temp = {"c": 70.0}
    events = []

    with device_pool.DevicePool(
        echo_device_target,
        devices=[HOT_A, COOL_B],
        on_admission=events.append,
        temp_threshold_c=80.0,
        safe_temp_c=75.0,
        temp_reader=lambda: sim_temp["c"],
        thermal_poll_s=0.02,
    ) as pool:
        # Cool pool admits immediately.
        first = pool.submit("cool-slot", priority=1).result(timeout=T)
        assert first["request"] == "cool-slot"
        assert pool.thermal_paused is False
        assert pool.queued_slots == 0
        assert pool.pool_temp_c == 70.0
        assert events[-1]["admitted"] is True

        # Exceed threshold: slot creation is rejected and queued; no new worker runs it.
        sim_temp["c"] = 85.0
        f1 = pool.submit("hot-slot-1", priority=1)
        f2 = pool.submit("hot-slot-2", priority=1)
        assert pool.thermal_paused is True
        assert pool.queued_slots == 2
        assert not f1.done() and not f2.done()

        rejected = [e for e in events if e.get("admitted") is False]
        assert len(rejected) == 2
        assert rejected[0]["event"] == device_pool.SLOT_ADMISSION_EVENT
        assert rejected[0]["queued"] is True
        assert rejected[0]["reason"] == "thermal_threshold_exceeded"
        assert rejected[0]["pool_temp_c"] == 85.0
        assert rejected[0]["threshold_c"] == 80.0
        assert rejected[0]["safe_temp_c"] == 75.0
        assert [r["queued_slots"] for r in rejected] == [1, 2]

        # Cooling to hysteresis band (below 80 C, still >= 75 C) keeps slots paused.
        sim_temp["c"] = 77.0
        time.sleep(0.08)
        assert pool.thermal_paused is True
        assert pool.queued_slots == 2
        assert not f1.done() and not f2.done()

        # Sensor error while paused stays fail-safe paused.
        sim_temp["c"] = None
        time.sleep(0.06)
        assert pool.thermal_paused is True
        assert pool.queued_slots == 2

        # Cooling below safe level (75 C) resumes queued slots in FIFO order.
        sim_temp["c"] = 72.0
        r1 = f1.result(timeout=T)
        r2 = f2.result(timeout=T)
        assert (r1["request"], r2["request"]) == ("hot-slot-1", "hot-slot-2")
        assert _wait_until(lambda: not pool.thermal_paused and pool.queued_slots == 0)
        assert pool.pool_temp_c == 72.0

        # Subsequent slot is admitted immediately after cooldown.
        after = pool.submit("after-cool", priority=1).result(timeout=T)
        assert after["request"] == "after-cool"
        admitted = [e for e in pool.admissions if e.get("admitted") is True]
        assert len(admitted) == 4


def test_inventory_temperature_pauses_and_resumes_slot_admission(monkeypatch):
    """Integration: pool temperature read from mlx-omarchy-info inventory rows."""
    rows = [gpu_row(HOT_A, 24, 2, 5), gpu_row(COOL_B, 16, 12, 60)]
    rows[0]["temperature_c"] = 88.0  # hottest card exceeds 82 C threshold
    rows[1]["temperature_c"] = 64.0
    rows[0]["thermal_throttle_level"] = 2
    rows[1]["thermal_throttle_level"] = 0
    mock_inventory(monkeypatch, rows)

    with device_pool.DevicePool(
        echo_device_target,
        devices=[HOT_A, COOL_B],
        temp_threshold_c=82.0,
        safe_temp_c=76.0,
        thermal_poll_s=0.02,
    ) as pool:
        future = pool.submit("inv-slot", priority=1)
        assert pool.thermal_paused is True
        assert pool.queued_slots == 1
        assert pool.running_devices == ()  # no worker spun up while paused
        assert not future.done()
        assert pool.admissions[-1]["admitted"] is False
        assert pool.admissions[-1]["pool_temp_c"] == 88.0

        # Cool below safe level: resumes and routes to the cooler card (COOL_B).
        rows[0]["temperature_c"] = 74.0
        reply = future.result(timeout=T)
        assert (reply["pinned"], reply["request"]) == (1, "inv-slot")
        assert _wait_until(lambda: not pool.thermal_paused and pool.queued_slots == 0)
        assert pool.admissions[-1]["admitted"] is True
        assert pool.admissions[-1]["device_id"] == "0000:09:00.0"


def test_close_while_slots_are_thermally_queued_fails_them_cleanly():
    pool = device_pool.DevicePool(
        echo_device_target,
        devices=[HOT_A],
        temp_threshold_c=80.0,
        safe_temp_c=75.0,
        temp_reader=lambda: 90.0,
        thermal_poll_s=0.02,
    )
    f1 = pool.submit("stuck-1", priority=1)
    f2 = pool.submit("stuck-2", priority=1)
    assert pool.queued_slots == 2
    pool.close()
    assert pool.queued_slots == 0
    for f in (f1, f2):
        with pytest.raises(RuntimeError, match="closed"):
            f.result(timeout=T)


def test_temp_reader_exception_stays_fail_safe_paused():
    state = {"temp": 90.0, "fail": False}

    def reader():
        if state["fail"]:
            raise OSError("sensor bus offline")
        return state["temp"]

    with device_pool.DevicePool(
        echo_device_target,
        devices=[HOT_A],
        temp_threshold_c=80.0,
        safe_temp_c=75.0,
        temp_reader=reader,
        thermal_poll_s=0.02,
    ) as pool:
        future = pool.submit("guarded", priority=1)
        assert pool.thermal_paused is True
        state["fail"] = True
        time.sleep(0.06)
        assert pool.thermal_paused is True
        assert not future.done()
        state["fail"] = False
        state["temp"] = 70.0
        assert future.result(timeout=T)["request"] == "guarded"


def test_cooled_arrival_drains_queued_slots_fifo_without_waiting_for_poll():
    sim_temp = {"c": 90.0}
    with device_pool.DevicePool(
        echo_device_target,
        devices=[HOT_A, COOL_B],
        temp_threshold_c=80.0,
        safe_temp_c=75.0,
        temp_reader=lambda: sim_temp["c"],
        thermal_poll_s=10.0,  # long poll interval proves arrival triggers drain
    ) as pool:
        queued = pool.submit("first-queued", priority=1)
        assert pool.queued_slots == 1
        sim_temp["c"] = 70.0
        arrived = pool.submit("second-cool", priority=1)
        assert queued.result(timeout=T)["request"] == "first-queued"
        assert arrived.result(timeout=T)["request"] == "second-cool"
        assert pool.thermal_paused is False
        assert pool.queued_slots == 0
        # Only the first slot was rejected/queued; both were admitted on cool.
        assert [a["admitted"] for a in pool.admissions] == [False, True, True]


@pytest.mark.parametrize("bad_poll", [0.0, -1.0, float("nan"), True])
def test_device_pool_rejects_invalid_thermal_poll_interval(bad_poll):
    with pytest.raises(ValueError):
        device_pool.DevicePool(
            echo_device_target, devices=[HOT_A], thermal_poll_s=bad_poll
        )


def test_concurrent_requests_are_balanced_by_in_flight_load():
    with device_pool.DevicePool(echo_device_target,
                                devices=[EGPU_A, EGPU_B, INTERNAL]) as pool:
        futures = [pool.submit(i) for i in range(8)]
        results = [f.result(timeout=T) for f in futures]
    assert sorted(r["pinned"] for r in results) == [0, 0, 0, 0, 1, 1, 1, 1]


def test_internal_gpu_is_not_started_while_an_egpu_serves():
    with device_pool.DevicePool(echo_device_target,
                                devices=[EGPU_A, INTERNAL]) as pool:
        assert pool.submit(1).result(timeout=T)["pinned"] == 0
        assert [d.index for d in pool.live_devices] == [0, 2]
        assert [d.index for d in pool.running_devices] == [0]


@pytest.mark.parametrize("fault", ["lost", "exit"])
def test_fails_over_to_internal_gpu_when_the_egpu_disconnects(fault):
    with device_pool.DevicePool(echo_device_target,
                                devices=[EGPU_A, INTERNAL]) as pool:
        assert pool.submit("warm").result(timeout=T)["pinned"] == 0
        # The request in flight when the link drops is answered elsewhere.
        recovered = pool.submit(fault).result(timeout=T)
        assert (recovered["pinned"], recovered["request"]) == (2, fault)
        assert [d.index for d in pool.evicted] == [0]
        # Nothing else is sent to the disconnected card.
        later = [pool.submit(i).result(timeout=T)["pinned"] for i in range(3)]
        assert later == [2, 2, 2]


def test_surviving_egpu_takes_over_before_the_internal_gpu():
    with device_pool.DevicePool(echo_device_target,
                                devices=[EGPU_A, EGPU_B, INTERNAL]) as pool:
        assert pool.submit("lost").result(timeout=T)["pinned"] == 1
        assert [d.index for d in pool.evicted] == [0]
        later = [pool.submit(i).result(timeout=T)["pinned"] for i in range(4)]
        assert later == [1, 1, 1, 1]
        assert [d.index for d in pool.running_devices] == [1]


def test_ordinary_error_does_not_evict_the_device():
    with device_pool.DevicePool(echo_device_target,
                                devices=[EGPU_A, INTERNAL]) as pool:
        with pytest.raises(ValueError, match="refused"):
            pool.submit("boom").result(timeout=T)
        assert pool.evicted == ()
        assert pool.submit("after").result(timeout=T)["pinned"] == 0


@pytest.mark.parametrize("fault, exc_type", [
    ("boom-oserror", FileNotFoundError),
    ("boom-eof", EOFError),
    ("boom-pipe", BrokenPipeError),
])
def test_handler_oserror_is_an_error_not_a_worker_exit(fault, exc_type):
    with device_pool.DevicePool(echo_device_target,
                                devices=[EGPU_A, INTERNAL]) as pool:
        with pytest.raises(exc_type):
            pool.submit(fault).result(timeout=T)
        # The OSError family is also a worker-exit signal; the handler's is not.
        assert pool.evicted == ()
        assert [d.index for d in pool.running_devices] == [0]
        assert pool.submit("after").result(timeout=T)["pinned"] == 0


def test_worker_that_cannot_start_fails_over():
    with device_pool.DevicePool(vanished_egpu_target,
                                devices=[EGPU_A, INTERNAL]) as pool:
        assert pool.submit(1).result(timeout=T)["pinned"] == 2
        assert [d.index for d in pool.evicted] == [0]


def test_internal_gpu_serves_when_no_egpu_is_present():
    with device_pool.DevicePool(echo_device_target, devices=[INTERNAL]) as pool:
        assert pool.submit(1).result(timeout=T)["pinned"] == 2


def test_one_request_cannot_evict_the_whole_pool():
    with device_pool.DevicePool(echo_device_target,
                                devices=[EGPU_A, EGPU_B, INTERNAL]) as pool:
        with pytest.raises(device_pool.DeviceLost):
            pool.submit("lost-everywhere").result(timeout=T)
        # One failover hop per request; the internal GPU is never pulled in.
        assert [d.index for d in pool.evicted] == [0, 1]
        assert [d.index for d in pool.live_devices] == [2]


def test_raises_when_no_device_is_left():
    with device_pool.DevicePool(echo_device_target, devices=[EGPU_A]) as pool:
        with pytest.raises(device_pool.DeviceLost) as info:
            pool.submit("lost").result(timeout=T)
        assert info.value.device == EGPU_A
        assert [d.index for d in pool.evicted] == [0]


def test_pool_requires_a_gpu():
    with pytest.raises(RuntimeError, match="no supported"):
        device_pool.DevicePool(echo_device_target, devices=[])


def test_worker_lost_after_close_reports_closed_not_an_index_error():
    with device_pool.DevicePool(echo_device_target, devices=[EGPU_A]) as pool:
        future = pool.submit("slow-exit")
        time.sleep(0.1)
        pool.close()
        with pytest.raises(RuntimeError, match="closed"):
            future.result(timeout=T)


def test_close_during_a_slow_start_still_stops_the_worker(monkeypatch):
    import multiprocessing.process
    import threading
    monkeypatch.setattr(device_pool, "_JOIN_TIMEOUT_S", 0.2)
    real_start = multiprocessing.process.BaseProcess.start
    in_start, closed = threading.Event(), threading.Event()

    def held_start(process):
        # Past _start's closed check; the spawn outlasts the wait close() gives
        # the worker lock, so _stop sees nothing to stop.
        in_start.set()
        assert closed.wait(timeout=T)
        return real_start(process)

    monkeypatch.setattr(multiprocessing.process.BaseProcess, "start", held_start)
    pool = device_pool.DevicePool(echo_device_target, devices=[EGPU_A])
    future = pool.submit(1)
    assert in_start.wait(timeout=T)
    pool.close()
    closed.set()
    with pytest.raises(RuntimeError, match="closed"):
        future.result(timeout=T)
    assert pool.running_devices == ()  # the late-started worker is not left behind


def test_close_stops_every_worker_and_refuses_new_requests():
    pool = device_pool.DevicePool(echo_device_target, devices=[EGPU_A])
    try:
        worker_pid = pool.submit(1).result(timeout=T)["pid"]
    finally:
        pool.close()
    with pytest.raises(ProcessLookupError):
        os.kill(worker_pid, 0)  # the worker process is gone, not just forgotten
    assert pool.running_devices == ()
    with pytest.raises(RuntimeError, match="closed"):
        pool.submit(2)
    pool.close()  # idempotent
