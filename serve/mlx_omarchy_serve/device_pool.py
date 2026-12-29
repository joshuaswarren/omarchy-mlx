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

Workers are started with multiprocessing's "spawn" context, so the process
that builds the pool must be an importable ``__main__`` guarded by
``if __name__ == "__main__":``.
"""

from __future__ import annotations

import logging
import multiprocessing.connection
import multiprocessing.process
import os
import threading
from concurrent.futures import Future
from dataclasses import dataclass

DEVICE_INDEX_ENV = "MLX_OMARCHY_DEVICE_INDEX"
# VKX_CHECK (overlay/mlx/backend/omarchy/vulkan.h) reports a lost device as
# "[omarchy] <call> failed with VK_ERROR_DEVICE_LOST", a std::runtime_error.
_DEVICE_LOST_MARKER = "VK_ERROR_DEVICE_LOST"
_INTERNAL_ARCHITECTURES = frozenset({"honeykrisp", "borealis"})
_JOIN_TIMEOUT_S = 10.0

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class PoolDevice:
    """A supported device, by the backend index that pins a worker to it."""

    index: int
    name: str
    kind: str  # "egpu" or "internal"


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
            index, str(info.get("device_name", f"device {index}")), _device_kind(info)))
    return devices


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

    def __init__(self, target, devices=None):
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

    @property
    def live_devices(self) -> tuple[PoolDevice, ...]:
        with self._mu:
            return tuple(w.device for w in self._workers if w.alive)

    @property
    def evicted(self) -> tuple[PoolDevice, ...]:
        with self._mu:
            return tuple(self._evicted)

    @property
    def running_devices(self) -> tuple[PoolDevice, ...]:
        """Devices with a live worker process right now (workers start lazily)."""
        with self._mu:
            return tuple(w.device for w in self._workers
                         if w.process is not None and w.process.is_alive())

    def submit(self, request) -> Future:
        """Send one request to the least-loaded device; the future resolves
        with the worker's response or the worker's exception."""
        # shortcut: one thread per request, no backpressure; move to a bounded
        # executor if submit() is ever driven from a hot loop.
        with self._mu:
            if self._closed:
                raise RuntimeError("[device-pool] the pool is closed.")
        future = Future()
        threading.Thread(target=self._run, args=(request, future), daemon=True).start()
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

    def _run(self, request, future: Future) -> None:
        try:
            future.set_result(self._dispatch(request))
        except Exception as exc:  # noqa: BLE001 - the future carries whatever happened
            future.set_exception(exc)

    def _dispatch(self, request):
        # Two attempts: the chosen device, then one failover. A request that
        # loses devices wherever it runs (a bad submit also reports
        # VK_ERROR_DEVICE_LOST, issue #526) must not take the whole pool down.
        for attempt in range(2):
            worker = self._pick()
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

    def _pick(self) -> _Worker:
        """Least in-flight first; round-robin among equals. Falls back to the
        internal GPU only when no serving worker is alive."""
        with self._mu:
            if self._closed:
                raise RuntimeError("[device-pool] the pool is closed.")
            alive = [w for w in self._workers if w.alive]
            candidates = [w for w in alive if w.role == "serve"] or alive
            if not candidates:  # only evictions clear alive, and each one is recorded
                raise DeviceLost(self._evicted[-1])
            start = self._rr % len(candidates)
            worker = min(candidates[start:] + candidates[:start], key=lambda w: w.inflight)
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
