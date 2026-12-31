"""eGPU device pool: one pinned worker process per device.

In-process multi-device is not a foundation here: most backend call sites
resolve the default device, so ``mx.Device(mx.gpu, n)`` would scatter one
request's graph across cards. A process pinned with MLX_OMARCHY_DEVICE_INDEX
routes every one of those calls to one card
(overlay/mlx/backend/omarchy/device.cpp, ``device()``). The pool therefore
gives each device its own worker process and distributes requests.

Requests go to the eGPUs. The internal Apple GPU is started only when an
eGPU is lost and no other eGPU is left, and is the sole member on a machine
without eGPUs.

ANE: the host's ANE runtime has one owner (ane/runtime_ownership.h). A
target whose model runs ANE regions must keep them off eGPU workers; the
second worker to submit fails with "another ANE runtime owns the host
device". The pool does not enforce this.

A positive-priority submission (an agent-slot admission) reads the live
inventory and ranks the eGPUs: coolest card first once any card's thermal
throttle level is past ``THERMAL_SAFE_LEVEL``, then most free VRAM, then
least busy. Each ranked placement is recorded as a ``slot_admission``
payload on ``pool.admissions``: the card chosen and every scanned card's
throttle level.

Workers are started with multiprocessing's "spawn" context, so the process
that builds the pool must be an importable ``__main__`` guarded by
``if __name__ == "__main__":``.
"""

from __future__ import annotations

import json
import logging
import math
import multiprocessing.connection
import multiprocessing.process
import os
import subprocess
import threading
from collections import Counter, deque
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass

DEVICE_INDEX_ENV = "MLX_OMARCHY_DEVICE_INDEX"
# VKX_CHECK (overlay/mlx/backend/omarchy/vulkan.h) reports a lost device as
# "[omarchy] <call> failed with VK_ERROR_DEVICE_LOST", a std::runtime_error.
_DEVICE_LOST_MARKER = "VK_ERROR_DEVICE_LOST"
_INTERNAL_ARCHITECTURES = frozenset({"honeykrisp", "borealis"})
_JOIN_TIMEOUT_S = 10.0
# A card's thermal throttle level as its driver reports it in the inventory
# row (``thermal_throttle_level``): 0 is no throttle, higher is deeper. A
# slot admission ranks cards by how far they sit above the safe level, so a
# card past it loses to every card that is not, whatever its free VRAM. 0
# says any reported throttle is past the safe envelope; it is a policy
# choice, not a reading from a card.
THERMAL_SAFE_LEVEL = 0
# The inventory key the level rides on. mlx-omarchy-info does not emit it
# today; the pool honors it the moment a driver's row carries it, and treats
# a missing or malformed value as unreported (not as level 0).
THERMAL_THROTTLE_KEY = "thermal_throttle_level"
# One payload per inventory-ranked placement, never per request that skipped
# the scan: a reader counting them sees the decisions, not the traffic.
SLOT_ADMISSION_EVENT = "slot_admission"
_ADMISSION_HISTORY = 64
# How a card without a complete reading sorts in _pick: after every card
# with one, whatever its throttle level.
_UNRANKED = (math.inf, math.inf, math.inf)

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class PoolDevice:
    """A supported device, by the backend index that pins a worker to it."""

    index: int
    name: str
    kind: str  # "egpu" or "internal"
    pci_bus: str | None = None

    @property
    def device_id(self) -> str:
        """The identity telemetry reports this card by: its PCI address, or
        its name on a driver without one (the join _inventory_readings uses)."""
        return self.pci_bus or self.name


class DeviceLost(RuntimeError):
    """The request lost its device and was not served: nothing was left to
    fail over to, or the request's one failover hop was already spent."""

    def __init__(self, device: PoolDevice):
        super().__init__(
            f"[device-pool] device {device.index} ({device.name}) was lost and"
            " the request was not served: no device was left to fail over to,"
            " or its one failover hop was spent")
        self.device = device


def _device_kind(info: dict) -> str:
    """Classify one mx.device_info() map: the Apple driver family is internal."""
    return "internal" if info.get("architecture") in _INTERNAL_ARCHITECTURES else "egpu"


def enumerate_devices(mx=None) -> list[PoolDevice]:
    """Supported devices by backend index. ``mx`` defaults to ``mlx.core``."""
    if mx is None:
        import mlx.core as mx
    devices = []
    for index in range(mx.device_count(mx.gpu)):
        info = mx.device_info(mx.Device(mx.gpu, index))
        devices.append(PoolDevice(
            index, str(info.get("device_name", f"device {index}")), _device_kind(info),
            info.get("pci_bus")))
    return devices


@dataclass(frozen=True)
class InventoryReading:
    """One card's inventory row, as the pool ranks and reports it.

    ``throttle_level`` is None when the row does not report a valid level.
    ``free_bytes`` and ``busy_percent`` are None when the row does not report
    them: unknown load is not evidence of an idle card, so such a reading
    cannot rank, though its level is still reported in the admission telemetry.
    """

    free_bytes: int | None
    busy_percent: float | None
    throttle_level: int | None

    @property
    def heat(self) -> int:
        """How far past ``THERMAL_SAFE_LEVEL`` this card sits: 0 for a cool
        card and for one that reports no level, so neither is penalized."""
        if self.throttle_level is None:
            return 0
        return max(0, self.throttle_level - THERMAL_SAFE_LEVEL)

    @property
    def rank(self) -> tuple[int, int, float] | None:
        """Sort key, lowest wins: coolest, then most free VRAM, then least
        busy. None when this card cannot compete."""
        if self.free_bytes is None or self.busy_percent is None:
            return None
        return (self.heat, -self.free_bytes, self.busy_percent)


def _throttle_level(row: dict) -> int | None:
    """The row's thermal throttle level, or None when it reports none. Only a
    non-negative integer counts: null, a float, a bool or a string is a
    driver that does not report the level, not a card at level 0."""
    level = row.get(THERMAL_THROTTLE_KEY)
    if type(level) is int and level >= 0:
        return level
    return None


def _inventory_readings(egpus: list[PoolDevice]) -> dict[PoolDevice, InventoryReading]:
    """Read the live inventory for the supported eGPUs.

    Inventory positions and raw Vulkan indices are not MLX device indices.
    Join by PCI address, or by an unambiguous name on drivers without it. A
    card the inventory does not match unambiguously, or that is not a live
    external discrete card, has no reading. VRAM and busy percentage are
    None when the row does not report them; ``InventoryReading.rank`` decides
    what competes.
    """
    try:
        result = subprocess.run(
            ["mlx-omarchy-info", "--list-devices", "--json"],
            check=True, capture_output=True, timeout=3)
        inventory = json.loads(result.stdout)
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        log.debug("[device-pool] inventory unavailable: %s", exc)
        return {}

    if not isinstance(inventory, dict) or not isinstance(inventory.get("devices"), list):
        return {}
    rows = [r for r in inventory["devices"] if isinstance(r, dict)]
    names = Counter(d.name for d in egpus)
    readings = {}
    for device in egpus:
        if device.pci_bus:
            matches = [r for r in rows if r.get("pci_bus") == device.pci_bus]
        elif names[device.name] == 1:
            matches = [r for r in rows if r.get("name") == device.name]
        else:
            continue
        if len(matches) != 1:
            continue
        row = matches[0]
        if (row.get("external") is False or row.get("vulkan_available") is False
                or row.get("device_type") == "integrated"):
            continue
        total = row.get("vram_capacity_bytes")
        used = row.get("vram_used_bytes")
        busy = row.get("gpu_busy_percent")
        # Unreported system-wide counters are null, not evidence of an idle GPU.
        if type(total) is int and type(used) is int and total and 0 <= used <= total:
            free = total - used
        else:
            free = None
        percent = float(busy) if type(busy) in (int, float) and 0 <= busy <= 100 else None
        readings[device] = InventoryReading(free, percent, _throttle_level(row))
    return readings


def _throttle_levels(egpus: list[PoolDevice],
                     readings: dict[PoolDevice, InventoryReading]) -> dict[str, int | None]:
    """Every scanned eGPU's throttle level by device ID: None for a card the
    inventory reported none for, including one it did not match."""
    levels = {d.device_id: None for d in egpus}
    levels.update({d.device_id: r.throttle_level for d, r in readings.items()})
    return levels


def is_device_lost(exc: BaseException) -> bool:
    """True only for the backend's device-lost error, not for refusals
    before a submit (the discrete-GPU VRAM fail-fast) or other failures."""
    return isinstance(exc, RuntimeError) and _DEVICE_LOST_MARKER in str(exc)


def _reply(conn, status: str, payload) -> None:
    try:
        conn.send((status, payload))
    except Exception as exc:  # noqa: BLE001 - any failure here must still answer
        # An unpicklable payload must not leave the parent waiting.
        conn.send(("error", RuntimeError(
            f"[device-pool] worker reply could not be pickled ({exc!r});"
            f" status {status}, payload type {type(payload).__name__}")))


def _serve(conn, device: PoolDevice, target, env: dict) -> None:
    """Worker process body: pin the device, then answer requests in order."""
    os.environ.update(env)
    try:
        handler = target(device)
    except Exception as exc:  # noqa: BLE001 - relayed to the parent, which evicts
        _reply(conn, "start-failed", exc)
        return
    while True:
        try:
            request = conn.recv()
        except EOFError:
            return
        try:
            _reply(conn, "ok", handler(request))
        except Exception as exc:  # noqa: BLE001 - relayed to the request's future
            _reply(conn, "lost" if is_device_lost(exc) else "error", exc)


class _WorkerExit(Exception):
    """Internal: the worker exited or could not start; the message is the
    eviction reason."""


class _Worker:
    def __init__(self, device: PoolDevice, role: str):
        self.device = device
        self.role = role  # "serve" or "failover"
        self.alive = True
        self.inflight = 0
        self.process: multiprocessing.process.BaseProcess | None = None
        self.conn: multiprocessing.connection.Connection | None = None
        # One request on the device at a time; queued requests wait here.
        self.lock = threading.Lock()


class DevicePool:
    """Distribute requests over worker processes, one per device.

    ``target(device)`` runs inside each worker and returns a handler that
    turns one picklable request into one picklable response. A worker that
    reports a lost device, exits, or cannot start is evicted and its request
    is retried on a surviving device.
    """

    def __init__(self, target, devices=None,
                 on_admission: Callable[[dict], None] | None = None):
        """``on_admission(payload)`` is called, outside the pool lock, with
        the ``slot_admission`` telemetry of every inventory-ranked placement;
        a callback that raises is logged and the placement stands."""
        devices = list(enumerate_devices() if devices is None else devices)
        if not devices:
            raise RuntimeError("[device-pool] no supported GPU device found.")
        egpus = [d for d in devices if d.kind == "egpu"]
        members = [(d, "serve") for d in egpus or devices]
        members += [(d, "failover") for d in devices if d.kind == "internal"] if egpus else []
        self._target = target
        self._mp = multiprocessing.get_context("spawn")
        # shortcut: an evicted device stays out for this pool's lifetime;
        # recreate the pool to re-enumerate (mx caches the device list per process).
        self._workers = [_Worker(d, role) for d, role in members]
        self._mu = threading.Lock()
        self._rr = 0
        self._evicted: list[PoolDevice] = []
        self._closed = False
        self._on_admission = on_admission
        self._admissions: deque[dict] = deque(maxlen=_ADMISSION_HISTORY)

    @property
    def live_devices(self) -> tuple[PoolDevice, ...]:
        with self._mu:
            return tuple(w.device for w in self._workers if w.alive)

    @property
    def evicted(self) -> tuple[PoolDevice, ...]:
        with self._mu:
            return tuple(self._evicted)

    @property
    def admissions(self) -> tuple[dict, ...]:
        """``slot_admission`` telemetry for the inventory-ranked placements so
        far, oldest first (the most recent are kept). Each payload names the
        card the slot went to (``device_id``, ``device_index``) and carries
        every scanned eGPU's ``throttle_levels`` by device ID."""
        with self._mu:
            return tuple(self._admissions)

    @property
    def running_devices(self) -> tuple[PoolDevice, ...]:
        """Devices with a live worker process right now (workers start lazily)."""
        with self._mu:
            return tuple(w.device for w in self._workers
                         if w.process is not None and w.process.is_alive())

    def submit(self, request, *, priority: int = 0) -> Future:
        """Positive priority admits the slot on the coolest eGPU once any
        card's thermal throttle level is past ``THERMAL_SAFE_LEVEL``, then on
        the one with most free VRAM and lowest GPU load. Priority affects
        placement only, not worker queue order; a placement that read the
        inventory is recorded in ``admissions``."""
        # shortcut: one thread per request, no backpressure; move to a bounded
        # executor if submit() is ever driven from a hot loop.
        with self._mu:
            if self._closed:
                raise RuntimeError("[device-pool] the pool is closed.")
        future = Future()
        threading.Thread(target=self._run, args=(request, priority, future), daemon=True).start()
        return future

    def close(self) -> None:
        with self._mu:
            if self._closed:
                return
            self._closed = True
            for worker in self._workers:
                worker.alive = False
        for worker in self._workers:
            self._stop(worker)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def _run(self, request, priority: int, future: Future) -> None:
        try:
            future.set_result(self._dispatch(request, priority))
        except Exception as exc:  # noqa: BLE001 - the future carries whatever happened
            future.set_exception(exc)

    def _dispatch(self, request, priority: int):
        # Run the bounded inventory scan outside the pool lock. _pick rechecks
        # liveness under the lock, including on the one failover attempt.
        ranks: dict[PoolDevice, tuple[int, int, float]] = {}
        levels = None
        if priority > 0:
            egpus = [d for d in self.live_devices if d.kind == "egpu"]
            if len(egpus) > 1:
                readings = _inventory_readings(egpus)
                ranks = {d: r.rank for d, r in readings.items() if r.rank is not None}
                levels = _throttle_levels(egpus, readings)
        # Two attempts: the chosen device, then one failover. A request that
        # loses devices wherever it runs (a bad submit also reports
        # VK_ERROR_DEVICE_LOST, issue #526) must not take the whole pool down.
        for attempt in range(2):
            worker = self._pick(ranks)
            if levels is not None:
                self._record_admission(worker, levels, attempt)
            try:
                return self._attempt(worker, request)
            except _WorkerExit as exc:
                self._evict(worker, str(exc))
                if attempt == 1:
                    raise DeviceLost(worker.device) from exc

    def _attempt(self, worker: _Worker, request):
        """Run one request on one worker: returns the response, raises the
        worker's own exception unchanged, or _WorkerExit with the eviction
        reason when the worker exited or could not start."""
        try:
            try:
                status, payload = self._call(worker, request)
            except (EOFError, BrokenPipeError, OSError) as exc:
                raise _WorkerExit(f"worker exited ({type(exc).__name__})") from exc
            if status == "ok":
                return payload
            if status == "error":
                # Outside the transport except above: a handler's OSError (a
                # missing model path) is not a worker exit and evicts nothing.
                raise payload
            raise _WorkerExit("device lost" if status == "lost"
                              else f"worker failed to start: {payload!r}")
        finally:
            self._release(worker)

    def _call(self, worker: _Worker, request):
        """Send one request and wait for its reply, starting the worker first."""
        with worker.lock:
            if not worker.alive:
                raise BrokenPipeError("evicted while queued")
            if worker.conn is None:
                worker.conn = self._start(worker)
                if not worker.alive:  # closed or evicted while starting: _stop saw nothing
                    self._teardown(worker)
                    raise BrokenPipeError("closed while starting")
            worker.conn.send(request)
            return worker.conn.recv()

    def _record_admission(self, worker: _Worker, levels: dict[str, int | None],
                          attempt: int) -> None:
        """Telemetry for one inventory-ranked placement: the card the slot
        went to, and every scanned card's throttle level. ``thermal_routing``
        says whether any card was past the safe level, i.e. whether the
        coolest-card rule took part in the placement. ``attempt`` is 0 for
        the placement and 1 for the one failover hop."""
        payload = {
            "event": SLOT_ADMISSION_EVENT,
            "device_id": worker.device.device_id,
            "device_index": worker.device.index,
            "throttle_levels": dict(levels),
            "safe_throttle_level": THERMAL_SAFE_LEVEL,
            "thermal_routing": any(level is not None and level > THERMAL_SAFE_LEVEL
                                   for level in levels.values()),
            "attempt": attempt,
        }
        with self._mu:
            self._admissions.append(payload)
            callback = self._on_admission
        if callback is not None:
            try:
                callback(dict(payload))
            except Exception:  # telemetry must not fail the placement
                log.exception("[device-pool] on_admission callback failed")

    def _pick(self, ranks: dict[PoolDevice, tuple[int, int, float]]) -> _Worker:
        """Break inventory ties (or no readings) by in-flight count, then
        round-robin. The internal GPU remains a last resort."""
        with self._mu:
            if self._closed:
                raise RuntimeError("[device-pool] the pool is closed.")
            alive = [w for w in self._workers if w.alive]
            candidates = [w for w in alive if w.role == "serve"] or alive
            if not candidates:  # only evictions clear alive, and each one is recorded
                raise DeviceLost(self._evicted[-1])
            start = self._rr % len(candidates)
            worker = min(
                candidates[start:] + candidates[:start],
                key=lambda w: (ranks.get(w.device, _UNRANKED), w.inflight))
            worker.inflight += 1
            self._rr += 1
            return worker

    def _release(self, worker: _Worker) -> None:
        with self._mu:
            worker.inflight -= 1

    def _start(self, worker: _Worker) -> multiprocessing.connection.Connection:
        """Spawn the worker pinned to its device; return the parent's end."""
        if self._closed:
            raise RuntimeError("[device-pool] the pool is closed.")
        parent, child = self._mp.Pipe(duplex=True)
        env = {DEVICE_INDEX_ENV: str(worker.device.index)}
        process = self._mp.Process(
            target=_serve, args=(child, worker.device, self._target, env), daemon=True)
        process.start()
        child.close()  # so a worker exit reaches recv() as EOF
        worker.process = process
        return parent

    def _evict(self, worker: _Worker, reason: str) -> None:
        with self._mu:
            if not worker.alive:
                return
            worker.alive = False
            self._evicted.append(worker.device)
        log.warning("[device-pool] evicted device %d (%s): %s",
                    worker.device.index, worker.device.name, reason)
        self._stop(worker)

    def _stop(self, worker: _Worker) -> None:
        # Let an in-flight request finish first; a stuck one must not block shutdown.
        held = worker.lock.acquire(timeout=_JOIN_TIMEOUT_S)
        try:
            self._teardown(worker)
        finally:
            if held:
                worker.lock.release()

    def _teardown(self, worker: _Worker) -> None:
        """End the worker's process. The caller holds worker.lock or has given
        up waiting for it; safe to run twice."""
        if worker.conn is not None:
            worker.conn.close()
        if worker.process is not None:
            worker.process.join(_JOIN_TIMEOUT_S)
            if worker.process.is_alive():
                worker.process.terminate()
                worker.process.join(_JOIN_TIMEOUT_S)
