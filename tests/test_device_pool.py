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
