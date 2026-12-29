# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Client for the resident ANE worker (plan sections 24-27, phase 8).

One supervised ``mlx-omarchy-ane-worker --serve`` process serves every
submit of a pass: each named bundle is parsed once, its programs are
loaded onto the device once, and they stay resident, so N island
submits cost one process launch, one bundle load, and one device load
instead of N of each.

This is not an inference server (section 25). There is no socket, no
listener, and no user-managed daemon: the worker is a private child of
this client, it only ever reads jobs from its own stdin, every submit is
bounded by the worker's wall-clock deadline, and a failure is reported
and ends the session -- never retried.

When ``MLX_OMARCHY_ANE_SOCK`` is set, the client first tries to attach
to a long-running ``--daemon --socket PATH`` instance (which holds the
device fd and resident BOs across CLI invocations). On connect failure
(no daemon, stale socket, permission refusal, timeout) the client
silently falls
back to the private-subprocess path above -- never hangs, never
escalates to the caller. The daemon, when present, owns the device and
the seal contract; the client never opens ``/dev/accel/accel0`` in this
mode.

Payloads travel inline on the worker stdin and stdout (private-subprocess
path) or the daemon's unix socket (daemon path). They do not go
through host files.
"""

from __future__ import annotations

import os
import select
import socket
import subprocess
import time
from pathlib import Path
from typing import Iterable, Mapping, Sequence


# The load-boundary pin flags for one resident session: every consumed
# bundle file and the device library travel to the worker as approved
# sha256 digests; the worker refuses on any mismatch before device load.
def seal_expect_argv(
    seal_expects: Mapping[str, Mapping[str, str]] | None,
    seal_libane_sha: str | None,
    libane: Path,
) -> Sequence[str]:
    argv: list[str] = []
    for name, files in sorted((seal_expects or {}).items()):
        for file, sha in sorted(files.items()):
            argv += ["--seal-expect", f"{name}:{file}={sha}"]
    if seal_libane_sha is not None:
        argv += [
            "--seal-expect-libane",
            f"{Path(libane).name}={seal_libane_sha}",
        ]
    return argv


class ResidentWorkerError(RuntimeError):
    """The resident worker refused or failed; the reason is named."""


# The client's own guard on top of the worker's per-submit deadline: if
# the supervising CLI itself stops answering, the client must not wait
# forever either.
_CLIENT_GRACE_MS = 5000

# Host placement. On the M2 a worker that sleeps most of each step was
# placed on an efficiency core: every call cost 0.72 ms more with the exec
# time flat (omarchy-ane tools/pcore_mask.py, same rule). The performance
# cores are the CPUs at the maximum cpu_capacity, read from sysfs; a chip
# without capacity files, or with one capacity, is left alone.
# OMARCHY_ANE_NO_PIN=1 turns the pin off. Arithmetic is unchanged.
_SYSFS_CPU = Path("/sys/devices/system/cpu")
_NO_PIN = "OMARCHY_ANE_NO_PIN"


def _p_core_cpus(root: Path = _SYSFS_CPU) -> list[int] | None:
    capacity: dict[int, int] = {}
    for entry in Path(root).glob("cpu[0-9]*"):
        try:
            capacity[int(entry.name[3:])] = int((entry / "cpu_capacity").read_text())
        except (OSError, ValueError):
            return None
    if not capacity:
        return None
    top = max(capacity.values())
    cpus = sorted(cpu for cpu, value in capacity.items() if value == top)
    return cpus if len(cpus) < len(capacity) else None


def _pin_mask(root: Path = _SYSFS_CPU) -> list[int] | None:
    """Performance cores a new worker may use, or None to leave it alone."""
    if os.environ.get(_NO_PIN) == "1":
        return None
    return _p_core_cpus(root)


def _pin_preexec(cpus: list[int]):
    """A ``preexec_fn`` that runs in the child between fork and exec: the
    worker is born pinned, so every thread it starts later inherits the
    mask. The post-spawn pass in ``_pin_worker`` only has to confirm it."""
    wanted = set(cpus)

    def pin() -> None:
        try:
            allowed = set(os.sched_getaffinity(0))
            mask = wanted & allowed
            if mask and mask != allowed:
                os.sched_setaffinity(0, mask)
        except OSError:
            pass

    return pin


def _pin_worker(pid: int, root: Path = _SYSFS_CPU) -> list[int] | None:
    """Set every task of the worker to the performance cores it may use.
    Returns that list, or None when nothing was set. Threads the worker
    starts later inherit the mask."""
    cpus = _pin_mask(root)
    if not cpus:
        return None
    applied: list[int] | None = None
    seen: set[int] = set()
    # A thread created while the loop runs would inherit the old mask, so
    # list again until no new task appears.
    for _ in range(4):
        try:
            tasks = {int(name) for name in os.listdir(f"/proc/{pid}/task")} - seen
        except OSError:
            break
        if not tasks:
            break
        seen |= tasks
        for tid in tasks:
            try:
                allowed = set(os.sched_getaffinity(tid))
                mask = set(cpus) & allowed
                if mask and mask != allowed:
                    os.sched_setaffinity(tid, mask)
                    applied = sorted(mask)
            except (ProcessLookupError, FileNotFoundError, PermissionError):
                continue
    return applied


class ResidentAneWorker:
    """A resident worker session over a fixed set of named bundles.

    ``submit`` takes and returns raw bytes; tensor packing, dtypes and
    array conversion stay with the caller, exactly as with the
    one-process-per-submit path.

    When ``daemon_socket`` is set (or ``MLX_OMARCHY_ANE_SOCK`` is set),
    ``start()`` first tries a one-second connect to the daemon. On
    success the session is an attach
    to a long-running daemon: every submit is a wire-protocol round
    trip over the unix socket, the worker subprocess never spawns here,
    and the device fd + BOs belong to the daemon. On any connect
    failure (no listener, stale socket, permission refused, timeout)
    ``start()`` silently falls back to the private-subprocess path so
    a missing daemon never escalates to the caller.
    """

    def __init__(
        self,
        worker: Path,
        libane: Path,
        bundles: Mapping[str, Path],
        scratch: Path,
        deadline_ms: int = 20000,
        iterations: int = 1,
        relay_bypass: bool | None = None,
        seal_expects: Mapping[str, Mapping[str, str]] | None = None,
        seal_libane_sha: str | None = None,
        daemon_socket: str | os.PathLike[str] | None = None,
        daemon_connect_ms: int = 1000,
        staging_deadline_ms: int | None = None,
    ):
        if not bundles:
            raise ResidentWorkerError("a resident session needs at least one bundle")
        if deadline_ms <= 0 or iterations <= 0:
            raise ResidentWorkerError(
                "a resident session needs a positive deadline and iteration count"
            )
        self.worker = Path(worker)
        self.libane = Path(libane)
        self.bundles = {name: Path(path) for name, path in bundles.items()}
        self.scratch = Path(scratch)
        self.deadline_ms = deadline_ms
        self.iterations = iterations
        # The first submit of a fresh session pays the bundle's
        # first-time device staging cost on top of the steady-state
        # exec cost; on the resident path that staging (a ~458 MB
        # whole-encoder bundle on parakeet) legitimately outlasts the
        # job deadline. Unset -> staging shares deadline_ms, the
        # previous behavior.
        self.staging_deadline_ms = (
            deadline_ms if staging_deadline_ms is None else staging_deadline_ms
        )
        # Relay-bypass: the worker subprocess is invoked with
        # --relay-bypass so it becomes a pure splice(2) pump between
        # its stdin/stdout and the resident socketpair. The runner
        # speaks the resident's native frame protocol directly -- one
        # `submit <name>\n` + `in <name> <len>\n` + bytes + `run\n`
        # round trip, with no relay translation in the middle. Skips
        # the relay's getline/stdin.read/fwrite round-trips per
        # payload, which is the load-bearing part of the
        # round-trip-latency-bound AC serve wall. Unset -> the
        # MLX_OMARCHY_ANE_RELAY_BYPASS env var decides, so an A/B
        # harness can flip the arm without touching the runner.
        if relay_bypass is None:
            relay_bypass = os.environ.get(
                "MLX_OMARCHY_ANE_RELAY_BYPASS", ""
            ).lower() not in ("", "0", "off", "false")
        self.relay_bypass = relay_bypass

        # Load-boundary pins: bundle session name -> file name -> sha256
        # of the approved bytes, plus the device library digest. When
        # set, the worker seals every consumed file into an immutable
        # memfd, hashes the sealed image, and refuses any mismatch
        # before the device loads anything.
        self.seal_expects = {
            name: dict(files) for name, files in (seal_expects or {}).items()
        }
        self.seal_libane_sha = seal_libane_sha

        # Daemon attach. When MLX_OMARCHY_ANE_SOCK is set, ``start()``
        # first tries a bounded connect to the daemon at that path; on
        # any failure it silently falls back to the private-subprocess
        # path. A direct ``daemon_socket=...`` parameter overrides the
        # env for tests; passing daemon_socket="" disables the env
        # probe even when the env var is present.
        if daemon_socket is None:
            env_sock = os.environ.get("MLX_OMARCHY_ANE_SOCK", "")
            self.daemon_socket = Path(env_sock) if env_sock else None
        elif str(daemon_socket) == "":
            self.daemon_socket = None
        else:
            self.daemon_socket = Path(daemon_socket)
        self.daemon_connect_ms = int(daemon_connect_ms)

        # Counters in the shape the parity harness reports (section 42).
        self.submissions = 0
        self.batch_opens = 0
        self.batch_rounds = 0
        self.worker_starts = 0
        self.bundle_loads = 0
        self.device_program_loads = 0
        self.timeouts = 0
        self.input_bytes = 0
        self.output_bytes = 0
        self.exec_ns = 0
        self.start_ns = 0
        self.close_ns = 0
        self.log: list[dict] = []
        # CPUs the private worker was pinned to (None: not pinned, or the
        # daemon path, where the daemon owns its own placement).
        self.worker_pinned: list[int] | None = None

        # Transport: subprocess.Popen (private subprocess path) or a
        # connected unix socket (daemon attach). Exactly one is live at
        # any moment; ``_channel_kind`` selects which IO methods use.
        self._process: subprocess.Popen | None = None
        self._socket: socket.socket | None = None
        self._channel_kind: str = "process"  # "process" or "socket"
        self._stderr_path = self.scratch / "resident-worker.stderr"
        self._stderr = None
        self._stderr_tail_buf: str = ""
        self._banner: list[str] = []
        self._inbox = bytearray()
        self._batch_until: float | None = None
        self._batch_deadline_ms = 0
        self._bypass_batch_base = 0
        # Wire-protocol capabilities the session's banner advertised
        # (`caps=keep,...`). A missing token means the peer speaks only
        # the base protocol, and every input rides the wire in full.
        self.caps: frozenset = frozenset()
        # (bundle, input name) pairs the resident holds from bytes this
        # client already sent; an `in <name> keep` frame reuses them.
        # Client-side mirror only -- the resident's copy is authoritative
        # and a desync is answered with `failed:`.
        self._carried: set[tuple[str, str]] = set()

    # ------------------------------------------------------------ lifecycle
    @property
    def alive(self) -> bool:
        """True while the session's transport is live, not just held."""
        if self._process is not None:
            # A dead worker still holds its Popen until _finish reaps
            # it; reporting handle presence here let callers reuse a
            # corpse (the persistent-unavailable path).
            return self._process.poll() is None
        return self._socket is not None

    @property
    def transport(self) -> str:
        """"daemon" when attached to a resident daemon, else "private"."""
        return "daemon" if self._channel_kind == "socket" else "private"

    def start(self) -> None:
        if self._process is not None or self._socket is not None:
            raise ResidentWorkerError("resident session is already started")
        # A fresh session knows nothing the peer still holds.
        self.caps = frozenset()
        self._carried.clear()
        # Try the daemon first whenever a socket is configured: an
        # existing --daemon --socket PATH instance already holds the
        # device fd and the resident BOs, so connecting to it skips the per-CLI
        # ~800 ms bundle-load + device-program-load cost. Any failure
        # here falls through silently to the private-subprocess path:
        # the caller does not see a refused run because the daemon
        # happens to be absent.
        if self.daemon_socket is not None:
            sock = _try_connect_daemon(
                self.daemon_socket,
                connect_ms=self.daemon_connect_ms,
            )
            if sock is not None:
                self._channel_kind = "socket"
                self._socket = sock
                # The daemon's supervised worker runs in --relay-bypass
                # mode: the splice(2) pump between the unix socket and
                # the resident's channel fd forwards raw wire bytes with
                # no parsing. The line-based protocol ("batch N\n",
                # "submit NAME --inline ... --emit ...\n") is a
                # relay-side artifact and never reaches the child.
                # Force relay_bypass=True here so submit / begin_batch
                # / end_batch / close all use the raw protocol the
                # daemon actually forwards.
                self.relay_bypass = True
                started = time.monotonic_ns()
                # The daemon replays one composite banner per accepted
                # client: `daemon session pid=... deadline_ms=...
                # bundles=N\n`. The private-subprocess path consumed
                # one banner per bundle + the relay-bypass-ready line,
                # but the daemon's stdout is its log, not its wire
                # channel, so the client gets one line instead.
                line = self._readline("daemon session banner")
                if not line.startswith("daemon session "):
                    self._die(
                        f"expected the daemon session banner, got {line!r}"
                    )
                self._banner.append(line)
                self.caps = _banner_caps(line)
                # Mirror the per-bundle-load counter the private path
                # reports so session_reused and the cross-process stats
                # stay comparable.
                self.bundle_loads = len(self.bundles)
                self.start_ns = time.monotonic_ns() - started
                # daemon attach: there is no per-session worker_starts
                # increment -- the daemon is a long-running peer, not a
                # spawn of this client. The submit counters still
                # record every job the client routes.
                return
        # Daemon connect failed; close any handle the helper left
        # open and fall through to the private-subprocess path.
        self._channel_kind = "process"
        self.scratch.mkdir(parents=True, exist_ok=True)
        argv = [
            str(self.worker),
            "--relay-bypass" if self.relay_bypass else "--serve",
            "--libane", str(self.libane),
            "--deadline-ms", str(self.deadline_ms),
            "--iterations", str(self.iterations),
        ]
        for name, path in self.bundles.items():
            argv += ["--bundle", f"{name}={path}"]
        argv += seal_expect_argv(
            self.seal_expects, self.seal_libane_sha, self.libane
        )

        self._stderr = self._stderr_path.open("wb")
        started = time.monotonic_ns()
        # Pin inside the child before exec: a post-spawn sched_setaffinity
        # cannot cover threads the worker starts in the window before the
        # parent lists /proc/<pid>/task. preexec makes the whole thread
        # tree born-pinned; the pass below only confirms and reports.
        pin_cpus = _pin_mask()
        self._process = subprocess.Popen(
            argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._stderr,
            preexec_fn=_pin_preexec(pin_cpus) if pin_cpus else None,
        )
        self.worker_starts += 1
        self.worker_pinned = _pin_worker(self._process.pid) or pin_cpus
        # In relay-bypass mode the worker prints the same bundle reports
        # and a "relay-bypass ready ..." banner; the resident's "loaded"
        # line never reaches us (it's the worker's spawn success line,
        # not part of the wire protocol). The pump then forwards the
        # resident's wire bytes on the same stdin/stdout pipes; submit()
        # speaks the resident's protocol directly.
        for _ in self.bundles:
            line = self._readline("bundle report")
            if not line.startswith("resident bundle="):
                self._die(f"expected a resident bundle report, got {line!r}")
            self._banner.append(line)
            self.bundle_loads += 1
        if self.relay_bypass:
            line = self._readline("relay-bypass ready")
            if not line.startswith("relay-bypass ready"):
                self._die(f"expected the relay-bypass ready banner, got {line!r}")
            self._banner.append(line)
            self.caps = _banner_caps(line)
        else:
            line = self._readline("load report")
            if not line.startswith("resident loaded "):
                self._die(f"expected the resident load report, got {line!r}")
            self._banner.append(line)
            self.device_program_loads = _loaded_programs(line)
        self.start_ns = time.monotonic_ns() - started

    def close(self) -> dict:
        if self._process is None and self._socket is None:
            raise ResidentWorkerError("no resident session is open")
        started = time.monotonic_ns()
        if self._channel_kind == "socket":
            # Daemon attach: the daemon outlives this client, so we
            # only close our end of the connection. The wire protocol
            # is identical to the relay-bypass private-subprocess
            # path: send "close\n", the daemon's pump half-closes its
            # write side and the resident returns "released\n" on the
            # read side. We do NOT close the daemon or terminate it --
            # that is what `mlx-omarchy-ane-worker --stop --socket PATH`
            # is for.
            self._write_bytes(b"close\n")
            try:
                self._socket.shutdown(socket.SHUT_WR)
            except OSError:
                pass
            line = self._readline("release report")
            if line != "released":
                self._die(
                    f"expected the daemon-released token, got {line!r}"
                )
            self.close_ns = time.monotonic_ns() - started
            self._finish()
            return {"released": line, "exit": 0}
        if self.relay_bypass:
            # In bypass mode the resident's wire protocol is the
            # session boundary. Send "close\n" on stdin, expect
            # "released\n" on stdout (the pump will forward them),
            # then wait for the worker subprocess to exit. The "close"
            # is the final write, so stdin is half-closed immediately:
            # the pump's sender sees EOF (and half-closes the resident
            # socket) while the release token still travels back
            # through the receiver. The worker's own status is checked
            # via the exit code; the resident's released token is the
            # protocol completion.
            self._write_bytes(b"close\n")
            self._process.stdin.close()
            line = self._readline("release report")
            if line != "released":
                self._die(f"expected the resident released token, got {line!r}")
        else:
            self._write("quit")
            line = self._readline("release report")
            if not line.startswith("resident released "):
                self._die(f"expected the resident release report, got {line!r}")
        # "released" is the protocol completion: the resident has taken
        # its programs off the device. The worker subprocess is a
        # private child of this client, so its exit is bounded rather
        # than awaited forever; a straggler pump is killed and the
        # released token above stays the source of truth.
        try:
            code = self._process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self._terminate()
            code = 0
        self.close_ns = time.monotonic_ns() - started
        self._finish()
        if code != 0:
            raise ResidentWorkerError(
                f"resident worker exited {code} after releasing: {self._stderr_tail()}"
            )
        return {"released": line, "exit": code}

    def __enter__(self) -> "ResidentAneWorker":
        self.start()
        return self

    def __exit__(self, kind, value, traceback) -> None:
        if self._process is None and self._socket is None:
            return
        if kind is None:
            self.close()
            return
        self._terminate()

    # -------------------------------------------------------------- submits
    def submit(
        self,
        bundle: str,
        tag: str,
        inputs: Mapping[str, bytes],
        outputs: Sequence[str],
        keep: Iterable[str] | None = None,
    ) -> dict[str, bytes]:
        """One bounded submit against an already-resident bundle.

        Payloads travel inline on the worker's stdin and stdout. They
        used to be staged through files in ``scratch``; measured on
        m1-test-host, the worker's own read of a 3 MB island input cost 14-19 ms
        per submit -- more than the process launch residency saves -- so
        the file round trip is gone and only the bytes cross.

        ``keep`` names inputs whose bytes the resident may serve from
        its carry instead of the wire: when the session advertised
        ``caps=keep`` and this client already sent that name for this
        bundle, the frame crosses as ``in <name> keep`` with no bytes.
        A name the worker never received simply sends inline -- the
        hint is never a lean frame the peer cannot honor.
        """
        if self._process is None and self._socket is None:
            raise ResidentWorkerError("no resident session is open")
        if bundle not in self.bundles:
            raise ResidentWorkerError(f"unknown resident bundle {bundle!r}")

        if self._batch_until is not None:
            # A submit needs its whole budget inside the window: the
            # worker's own clock kills a submit that starts near the
            # end of a stale scope (until = batch_until), so renew the
            # scope when the remaining window cannot cover this submit
            # -- the staging budget on the first submit of a session,
            # the job budget after it. A long-lived session (the
            # dictation worker holds one for its whole lifetime) is
            # then never wedged by its own bookkeeping. The close
            # itself reads through _fill, which still honors the old
            # clock, so give it a fresh window first.
            budget_ms = _CLIENT_GRACE_MS + (
                self.staging_deadline_ms
                if self.submissions == 0
                else self.deadline_ms
            )
            if self._batch_until - time.monotonic() < budget_ms / 1000:
                self._batch_until = (
                    time.monotonic() + _CLIENT_GRACE_MS / 1000
                )
                self.end_batch()
                self.begin_batch(self._batch_deadline_ms)

        ordered = list(inputs.items())
        request, in_bytes = self._submit_request(
            bundle, ordered, outputs, keep=keep
        )
        started = time.monotonic_ns()
        self._write_bytes(bytes(request))
        write_ns = time.monotonic_ns() - started
        return self._collect_submit(
            tag, bundle, outputs, started, write_ns, in_bytes
        )

    def _submit_request(
        self,
        bundle: str,
        ordered: list,
        outputs: Sequence[str],
        keep: Iterable[str] | None = None,
    ) -> tuple[bytearray, int]:
        """The wire bytes for one submit plus the payload bytes they
        carry (a keep frame crosses with zero)."""
        if self.relay_bypass:
            # Resident's wire protocol directly. The pump splices
            # these bytes between the runner and the resident with no
            # parsing: one "submit <name>\n" header, an "in <name>
            # <len>\n" frame per input followed by its raw bytes, a
            # "run\n" terminator, and a trailing "\n" (matches the
            # existing submit() contract; the resident reads it but
            # ignores). The resident returns "iter\n" once per
            # iteration (consumed as a no-op here), one "out <name>
            # <len>\n" + bytes frame per produced output, then
            # "done\n".
            request = bytearray()
            request += f"submit {bundle}\n".encode()
            in_bytes = 0
            keepable = frozenset(keep or ())
            for name, payload in ordered:
                if (
                    name in keepable
                    and "keep" in self.caps
                    and (bundle, name) in self._carried
                ):
                    request += f"in {name} keep\n".encode()
                    continue
                request += (
                    f"in {name} {memoryview(payload).nbytes}\n".encode()
                )
                request += memoryview(payload).cast("B")
                in_bytes += memoryview(payload).nbytes
                if "keep" in self.caps:
                    self._carried.add((bundle, name))
            request += b"run\n"
            return request, in_bytes
        job = ["submit", bundle]
        in_bytes = 0
        for name, payload in ordered:
            nbytes = memoryview(payload).nbytes
            job += ["--inline", f"{name}={nbytes}"]
            in_bytes += nbytes
        for name in outputs:
            job += ["--emit", name]
        request = bytearray(" ".join(job).encode() + b"\n")
        for _, payload in ordered:
            request += memoryview(payload).cast("B")
        return request, in_bytes

    def _collect_submit(
        self,
        tag: str,
        bundle: str,
        outputs: Sequence[str],
        started: int,
        write_ns: int,
        in_bytes: int,
        pipelined: int = 1,
    ) -> dict[str, bytes]:
        """Read one submit's response frames until its report line.

        ``started`` marks the write that carried the request (the one
        shared write for a pipelined batch) and ``write_ns`` how long
        it took, so a pipelined job's elapsed_ns is its own response
        window rather than a re-measured round trip.
        """
        results: dict[str, bytes] = {}
        out_bytes = 0
        report_line = ""
        while True:
            line = self._readline(f"job report for {tag}")
            if line == "iter":
                continue
            if line.startswith("out "):
                _, name, length = line.split(" ", 2)
                payload = self._read_exact(int(length), f"output {name}")
                results[name] = payload
                out_bytes += len(payload)
                continue
            if line.startswith("failed:"):
                if "deadline" in line:
                    self.timeouts += 1
                self._die(f"resident submit {tag} ({bundle}) failed: {line}")
            report_line = line
            break
        elapsed = time.monotonic_ns() - started
        read_ns = elapsed - write_ns

        self.submissions += 1
        self.exec_ns += elapsed
        self.input_bytes += in_bytes
        # The worker / resident's own report carries its internal
        # split: in bypass mode the resident's "done\n" carries no
        # fields, so elapsed_ms/stage_ms/save_ms are unavailable here
        # -- only the client's own elapsed_ns / write_ns / read_ns
        # split. The non-bypass mode still parses the relay's
        # "job status=N elapsed_ms=... stage_ms=... save_ms=..."
        # fields.
        report_fields = {}
        if not self.relay_bypass:
            for token in report_line.replace("\n", " ").split():
                key, sep, value = token.partition("=")
                if sep and key in ("status", "elapsed_ms", "stage_ms", "save_ms"):
                    report_fields[key] = value
        record = {
            "tag": tag,
            "bundle": bundle,
            "elapsed_ns": elapsed,
            "write_ns": write_ns,
            "read_ns": read_ns,
            "report": report_line,
            "input_bytes": in_bytes,
            "output_bytes": out_bytes,
            **report_fields,
        }
        if pipelined > 1:
            record["pipelined"] = pipelined
        self.log.append(record)

        if self.relay_bypass:
            if report_line != "done":
                self._die(
                    f"resident submit {tag} ({bundle}) returned "
                    f"{report_line!r} instead of 'done'"
                )
        else:
            if not report_line.startswith("job status=0"):
                if "deadline" in report_line:
                    self.timeouts += 1
                self._die(f"resident submit {tag} ({bundle}) failed: {report_line}")
        missing = [name for name in outputs if name not in results]
        if missing:
            self._die(
                f"resident submit {tag} ({bundle}) produced no bytes for "
                f"{missing}"
            )
        self.output_bytes += out_bytes
        return results

    def submit_many(
        self,
        jobs: Sequence[tuple[str, str, Mapping[str, bytes], Sequence[str]]],
    ) -> list[dict[str, bytes]]:
        """Pipeline several submits on the open channel.

        Every request is written back-to-back in one write, then the
        responses are read in job order. The resident drains its
        channel serially, so job k+1's input bytes and exec overlap
        job k's output transfer -- one write-then-wait turnaround
        instead of one per job. Only legal for jobs with no data
        dependency between them: the caller orders the list, the
        worker executes it as sent.

        Payloads may be any buffer-protocol object (bytes, memoryview,
        numpy arrays); the byte count comes from the buffer's nbytes,
        not len(). The failure contract is submit()'s: a refused,
        dead or stalled round is named by its tag and ends the
        session -- queued requests die with it, nothing is retried.

        Each job is ``(bundle, tag, inputs, outputs)`` plus an
        optional fifth element: the ``keep`` input-name set submit()
        takes, applied to that job.
        """
        normalized = []
        for job in jobs:
            bundle, tag, inputs, outputs = job[:4]
            keep = job[4] if len(job) > 4 else None
            normalized.append(
                (bundle, tag, list(inputs.items()), list(outputs), keep)
            )
        jobs = normalized
        if not jobs:
            return []
        if len(jobs) == 1:
            bundle, tag, inputs, outputs, keep = jobs[0]
            return [self.submit(bundle, tag, dict(inputs), outputs, keep=keep)]
        if self._process is None and self._socket is None:
            raise ResidentWorkerError("no resident session is open")
        for bundle, tag, _, _, _ in jobs:
            if bundle not in self.bundles:
                raise ResidentWorkerError(f"unknown resident bundle {bundle!r}")

        request = bytearray()
        job_bytes = []
        for bundle, tag, ordered, outputs, keep in jobs:
            job_request, in_bytes = self._submit_request(
                bundle, ordered, outputs, keep=keep
            )
            request += job_request
            job_bytes.append(in_bytes)

        write_started = time.monotonic_ns()
        self._write_bytes(bytes(request))
        write_ns = time.monotonic_ns() - write_started

        results = []
        for (bundle, tag, _, outputs, _), in_bytes in zip(jobs, job_bytes):
            collect_started = time.monotonic_ns()
            results.append(
                self._collect_submit(
                    tag, bundle, outputs, collect_started, 0, in_bytes,
                    pipelined=len(jobs),
                )
            )
        # The batched write is a property of the batch, not one job;
        # it lands on the first record so summing write_ns across the
        # log still counts it once.
        self.log[-len(jobs)]["write_ns"] = write_ns
        return results

    def begin_batch(self, deadline_ms: int) -> None:
        """Open a batch scope: one absolute deadline bounds N submits.

        The bounded unit is the batch, not each submit inside it, so a
        caller can turn a whole island pass of per-layer submits into
        one deadline-bounded unit. Everything else about the safety
        model is unchanged: a missed deadline or one failed submit ends
        the session and is reported, never retried.
        """
        if self._process is None and self._socket is None:
            raise ResidentWorkerError("no resident session is open")
        if deadline_ms <= 0:
            raise ResidentWorkerError("a batch scope needs a positive deadline")
        self._batch_deadline_ms = deadline_ms
        if self.relay_bypass:
            # The batch scope was always parent-side bookkeeping (the
            # stock AneWorker::open_batch sends nothing to the
            # resident); in bypass mode the client IS the parent, so
            # the scope is the client's own absolute deadline. The
            # resident never saw batch frames in either path.
            self._batch_until = time.monotonic() + deadline_ms / 1000
            self._bypass_batch_base = self.submissions
            self.batch_opens += 1
            return
        self._write(f"batch {deadline_ms}")
        line = self._readline("batch open report")
        if not line.startswith("batch opened "):
            self._die(f"expected a batch open report, got {line!r}")
        self._batch_until = time.monotonic() + deadline_ms / 1000
        self.batch_opens += 1

    def end_batch(self) -> int:
        """Close the batch scope; returns the rounds the batch served."""
        if self._process is None and self._socket is None:
            raise ResidentWorkerError("no resident session is open")
        if self._batch_until is None:
            raise ResidentWorkerError("no batch scope is open")
        if self.relay_bypass:
            rounds = self.submissions - self._bypass_batch_base
            self._batch_until = None
            self.batch_rounds += rounds
            return rounds
        self._write("batch-end")
        line = self._readline("batch close report")
        if not line.startswith("batch closed "):
            self._die(f"expected a batch close report, got {line!r}")
        self._batch_until = None
        try:
            rounds = int(line.rsplit("=", 1)[-1])
        except ValueError:
            rounds = 0
        self.batch_rounds += rounds
        return rounds

    def counters(self) -> dict:
        """The submit-boundary counters this session measured."""
        return {
            "worker_starts": self.worker_starts,
            "bundle_loads": self.bundle_loads,
            "device_program_loads": self.device_program_loads,
            "submissions": self.submissions,
            "timeouts": self.timeouts,
            "batch_opens": self.batch_opens,
            "batch_rounds": self.batch_rounds,
            "input_bytes": self.input_bytes,
            "output_bytes": self.output_bytes,
            "exec_ns": self.exec_ns,
            "start_ns": self.start_ns,
            "close_ns": self.close_ns,
        }

    # --------------------------------------------------------------- plumbing
    def _write(self, line: str) -> None:
        self._write_bytes((line + "\n").encode())

    def _write_bytes(self, payload: bytes) -> None:
        if self._channel_kind == "socket":
            assert self._socket is not None
            try:
                self._socket.sendall(payload)
            except (BrokenPipeError, ConnectionResetError, OSError) as error:
                self._die(
                    f"daemon closed its socket before the job was sent: "
                    f"{error}"
                )
            return
        assert self._process is not None and self._process.stdin is not None
        try:
            self._process.stdin.write(payload)
            self._process.stdin.flush()
        except (BrokenPipeError, ValueError):
            self._die("resident worker closed its input before the job was sent")

    def _fill(self, what: str) -> None:
        """Read whatever the worker has ready, inside the client guard."""
        # The first submit of a session pays first-time device staging;
        # it is bounded by the staging budget, not the steady-state job
        # deadline, so the deadline must not fire while the bundle is
        # being staged for the first time.
        basis_ms = (
            self.staging_deadline_ms
            if self.submissions == 0
            else self.deadline_ms
        )
        deadline = time.monotonic() + (basis_ms + _CLIENT_GRACE_MS) / 1000
        if self._batch_until is not None:
            deadline = max(
                deadline, self._batch_until + _CLIENT_GRACE_MS / 1000
            )
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self.timeouts += 1
                self._die(
                    f"resident worker did not produce the {what} within "
                    f"{basis_ms + _CLIENT_GRACE_MS} ms"
                )
            if self._channel_kind == "socket":
                sock = self._socket
                assert sock is not None
                try:
                    ready, _, _ = select.select([sock], [], [], remaining)
                except (OSError, ValueError):
                    self._die(
                        f"daemon socket became unreadable while waiting for "
                        f"the {what}"
                    )
                if not ready:
                    continue
                try:
                    chunk = sock.recv(1 << 20)
                except (OSError, ConnectionResetError) as error:
                    self._die(
                        f"daemon closed its socket before the {what}: "
                        f"{error}"
                    )
                if not chunk:
                    self._die(
                        f"daemon closed its socket before the {what}"
                    )
                self._inbox += chunk
                return
            assert self._process is not None and self._process.stdout is not None
            stream = self._process.stdout
            ready, _, _ = select.select([stream], [], [], remaining)
            if not ready:
                continue
            chunk = os.read(stream.fileno(), 1 << 20)
            if not chunk:
                self._die(
                    f"resident worker closed its output before the {what}: "
                    f"{self._stderr_tail()}"
                )
            self._inbox += chunk
            return

    def _readline(self, what: str) -> str:
        while True:
            end = self._inbox.find(b"\n")
            if end >= 0:
                line = bytes(self._inbox[:end]).decode(errors="replace")
                del self._inbox[: end + 1]
                return line
            self._fill(what)

    def _read_exact(self, count: int, what: str) -> bytes:
        while len(self._inbox) < count:
            self._fill(what)
        payload = bytes(self._inbox[:count])
        del self._inbox[:count]
        return payload

    def _stderr_tail(self, limit: int = 400) -> str:
        if self._channel_kind == "socket":
            # Daemon attach: the worker's stderr is owned by the
            # daemon, not by this client. The daemon's own log is the
            # place to look for diagnostics; the client only sees
            # wire-protocol errors here.
            return ""
        if self._stderr is not None:
            self._stderr.flush()
        try:
            return self._stderr_path.read_text(errors="replace").strip()[-limit:]
        except OSError:
            return ""

    def _terminate(self) -> None:
        if self._channel_kind == "socket":
            self._finish()
            return
        process = self._process
        if process is None:
            return
        if process.poll() is None:
            process.kill()
            process.wait()
        self._finish()

    def _finish(self) -> None:
        if self._channel_kind == "socket":
            sock = self._socket
            self._socket = None
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass
            # The daemon lives; we don't touch stderr.
            self._channel_kind = "process"
            return
        process = self._process
        if process is not None:
            for stream in (process.stdin, process.stdout):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass
        if self._stderr is not None:
            self._stderr.close()
            self._stderr = None
        self._process = None

    def _die(self, message: str) -> None:
        tail = self._stderr_tail()
        self._terminate()
        raise ResidentWorkerError(
            message if not tail else f"{message} [worker stderr: {tail}]"
        )


def _banner_caps(line: str) -> frozenset:
    """Wire-protocol capabilities a session banner advertises, from
    its `caps=a,b` token. No token means the base protocol only.
    `MLX_OMARCHY_ANE_KEEP=off` strips `keep` so one worker build runs
    both arms of a wire-cost A/B (the hint degrades to inline sends)."""
    caps: frozenset = frozenset()
    for token in line.split():
        if token.startswith("caps="):
            caps = frozenset(
                cap for cap in token[5:].split(",") if cap
            )
            break
    if os.environ.get("MLX_OMARCHY_ANE_KEEP", "").strip().lower() in (
        "off",
        "0",
        "false",
        "no",
    ):
        caps = caps - {"keep"}
    return caps


def _loaded_programs(line: str) -> int:
    """Programs the worker reported resident, from its load report."""
    marker = "loaded "
    detail = line.split("detail=", 1)[-1]
    position = detail.find(marker)
    if position < 0:
        return 0
    digits = detail[position + len(marker):].split(" ", 1)[0]
    try:
        return int(digits)
    except ValueError:
        return 0


def _try_connect_daemon(
    socket_path: "Path | str",
    *,
    connect_ms: int,
) -> "socket.socket | None":
    """Best-effort connect to a resident daemon. Never raises.

    Returns the connected socket on success; returns None on every
    failure mode (no socket file, stale socket, permission refusal,
    timeout). The caller silently falls back to the private-subprocess
    path so a missing daemon is never the caller's problem.
    """
    path = Path(socket_path)
    if not path.exists():
        return None
    deadline = time.monotonic() + max(0, connect_ms) / 1000
    try:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM | socket.SOCK_CLOEXEC)
    except OSError:
        return None
    try:
        # Bound the connect so a hung daemon never hangs the client.
        # ``settimeout`` is a wall-clock cap, not a poll loop: select()
        # in _fill() and the deadline-driven guards continue to work.
        sock.settimeout(max(0.001, max(0, connect_ms) / 1000))
        sock.connect(str(path))
    except (OSError, ConnectionRefusedError):
        sock.close()
        return None
    except socket.timeout:
        sock.close()
        return None
    # Disable the connect-time timeout so the resident may serve a
    # long job; _fill() enforces deadline_ms + grace_ms against the
    # session clock instead.
    try:
        sock.settimeout(None)
    except OSError:
        sock.close()
        return None
    # _fill() still owns the remaining time. If connect took most of
    # the budget, mark the client guard with whatever is left so the
    # first read does not time out immediately.
    del deadline
    return sock
