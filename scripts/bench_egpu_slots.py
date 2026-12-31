#!/usr/bin/env python3
"""Measure 4, 8 and 16 concurrent agent slots sharing one prefix on one external Vulkan GPU.

One pinned MLX-LM server process owns the card. Every slot sends the same system
prompt plus a private tail; the server's prompt cache serves the shared prefix
from the second wave on, and the private tails decode in one batch. A cold wave
with an empty cache is recorded first so the shared-prefix hits in the timed
waves have a visible opposite. The card temperature is sampled continuously.

`--soak` runs the same waves back to back for ten minutes at one slot count and records
CPU and GPU temperature, fan RPM and every automatic throttle event with its UTC time.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime
from importlib.metadata import distribution, version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "serve"), str(ROOT / "scripts")]

# No mlx import here: the server must see its pin before the first import.
import caps_sim_guard
import egpu_slots_server as launcher
import mlx_provenance
from bench_egpu_pool import command, select_cards, snapshot, verified_runtime
from ci import egpu_slots_receipt as gate
from ci import egpu_soak_receipt as soak_gate
from ci.egpu_slots_receipt import LEVELS, PREFIX, REPEATS, SAMPLE_INTERVAL_S, suffix
from egpu_thermals import SoakSensors
from mlx_omarchy_serve.device_pool import DEVICE_INDEX_ENV

SERVER = ROOT / "scripts" / "egpu_slots_server.py"
REQUIRED_ENV = ("MLX_OMARCHY_ALLOW_NON_APPLE", "MLX_OMARCHY_FOREIGN_ICD", "VK_DRIVER_FILES")
RECORDED_ENV = REQUIRED_ENV + ("MLX_OMARCHY_DEVICE_INDEX", "MLX_DISABLE_COMPILE", "MLX_OMARCHY_SDPA_SHARED_PREFIX")
# A forced glvnd EGL vendor breaks the card's Vulkan ICD before the harness runs: jw16's
# /etc/environment pins __EGL_VENDOR_LIBRARY_FILENAMES to the Mesa vendor, and under it
# libGLX_nvidia loads but answers NULL for vkCreateInstance, which the loader reports as
# VK_ERROR_INCOMPATIBLE_DRIVER (bisected 2026-12-30: the one session variable that does it).
FORBIDDEN_ENV = (
    DEVICE_INDEX_ENV,
    "MLX_OMARCHY_TRACE_DISPATCH",
    "MLX_OMARCHY_LIBMLX",
    "__EGL_VENDOR_LIBRARY_FILENAMES",
)
REQUEST_TIMEOUT_S = 600
HEALTH_TIMEOUT_S = 180
FAILURES = (OSError, ValueError, RuntimeError, TimeoutError, subprocess.SubprocessError)


# --- Server -----------------------------------------------------------------------


def http_json(port, path, *, timeout=5):
    """One GET; an error status is raised with the server's own message in the body."""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=timeout) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"GET {path}: HTTP {exc.code}: {exc.read(4000).decode('utf-8', 'replace')}") from exc


def bound_port(log_text):
    """The port the server reported on stderr, or None until it has."""
    found = re.findall(rf"^{re.escape(launcher.BOUND_PORT_PREFIX)}(\d+)$", log_text, flags=re.MULTILINE)
    return int(found[-1]) if found else None


def wait_healthy(log_path, process):
    """Learn the bound port from the server log, then wait for /health."""
    deadline = time.monotonic() + HEALTH_TIMEOUT_S
    port = None
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError("server exited before /health answered")
        if port is None:
            port = bound_port(server_log_tail(log_path, lines=100_000))
        if port is not None:
            try:
                if http_json(port, "/health", timeout=2).get("status") == "ok":
                    return port
            except (urllib.error.URLError, OSError, ValueError, RuntimeError):
                pass
        time.sleep(0.25)
    raise TimeoutError("server did not become healthy")


def stop_server(process, *, grace_s=20):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(grace_s)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def server_log_tail(path, lines=40):
    """The last lines of the server's output, for the error message when a run fails."""
    try:
        return "".join(path.read_text(errors="replace").splitlines(keepends=True)[-lines:])
    except OSError:
        return "(no server log)\n"


# --- Slots ------------------------------------------------------------------------


def read_stream(response):
    first = last = None
    pieces = []
    usage = None
    for raw in response:
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            break
        event = json.loads(payload)
        if event.get("error"):
            raise RuntimeError(f"server returned error: {event['error']}")
        for choice in event.get("choices", []):
            piece = (choice.get("delta") or {}).get("content")
            if piece:
                now = time.monotonic_ns()
                first = now if first is None else first
                last = now
                pieces.append(piece)
        if event.get("usage") is not None:
            usage = event["usage"]
    if first is None or usage is None:
        raise RuntimeError("stream omitted text or usage")
    return first, last, "".join(pieces), usage


def slot_request(port, slot, *, timeout=REQUEST_TIMEOUT_S):
    body = {
        # The pinned server resolves `model` through its registry ("default_model" is the
        # model it loaded); any other name is a path or repo to load, which fails offline.
        "model": "default_model",
        "messages": [
            {"role": "system", "content": PREFIX},
            {"role": "user", "content": suffix(slot)},
        ],
        "max_tokens": gate.TOKENS,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            first, last, text, usage = read_stream(response)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"HTTP {exc.code}: {exc.read(4000).decode('utf-8', 'replace')}") from exc
    details = usage.get("prompt_tokens_details") or {}
    return {
        "slot": slot,
        "prompt_tokens": int(usage["prompt_tokens"]),
        # -1 when the server reports no cache detail; the gate rejects it.
        "cached_tokens": int(details["cached_tokens"]) if "cached_tokens" in details else -1,
        "completion_tokens": int(usage["completion_tokens"]),
        "first_ns": first,
        "last_ns": last,
        "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
    }


def wave(port, slots, *, timeout=REQUEST_TIMEOUT_S):
    """Submit every slot before waiting on any; one deadline for the whole wave.

    The slots run on daemon threads so a hung slot cannot hold the driver
    past the deadline: the wave fails, and the run ends, at the deadline.
    """
    trace_before = http_json(port, "/g29/trace")
    start = time.monotonic_ns()
    results, errors = [None] * slots, []

    def run(slot):
        try:
            results[slot] = slot_request(port, slot, timeout=timeout)
        except FAILURES as exc:
            errors.append(exc)

    threads = [threading.Thread(target=run, args=(slot,), daemon=True) for slot in range(slots)]
    for thread in threads:
        thread.start()
    deadline = time.monotonic() + timeout
    for thread in threads:
        thread.join(max(0.0, deadline - time.monotonic()))
    wall = time.monotonic_ns() - start
    if any(thread.is_alive() for thread in threads):
        raise TimeoutError("wave timed out")
    if errors:
        raise errors[0]
    rows = sorted(results, key=lambda r: r["slot"])
    for row in rows:
        row["first_ns"] -= start
        row["last_ns"] -= start
    return {
        "start_ns": start,
        "wall_ns": wall,
        "trace_before": trace_before,
        "trace_after": http_json(port, "/g29/trace"),
        "cache_after": http_json(port, "/g29/cache"),
        "slots": rows,
    }


# --- Temperature ------------------------------------------------------------------


class Sampler(threading.Thread):
    """Poll the card on a fixed cadence; `take()` adds a sample on the caller's thread."""

    def __init__(self, card):
        super().__init__(daemon=True)
        self.card = card
        self.samples = []
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.error = None

    def take(self):
        sample = {"t_ns": time.monotonic_ns(), "c": self.card.temperature()}
        with self.lock:
            self.samples.append(sample)
        return sample

    def run(self):
        while not self.stop.is_set():
            try:
                self.take()
            except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
                self.error = exc
                return
            self.stop.wait(SAMPLE_INTERVAL_S)


class SoakSampler(Sampler):
    """Card and host telemetry; prints each throttle transition as it is seen."""

    def __init__(self, sensors):
        super().__init__(card=None)
        self.sensors = sensors
        self.clock = {"monotonic_ns": time.monotonic_ns(), "utc": datetime.now(UTC).isoformat()}
        self.throttled = set()

    def take(self):
        with self.lock:  # both threads sample; the lock keeps them in time order
            sample = {"t_ns": time.monotonic_ns(), **self.sensors.read()}
            now = soak_gate.throttled(self.samples[-1] if self.samples else None, sample)
            self.samples.append(sample)
            changes = [("start", r) for r in sorted(now - self.throttled)]
            changes += [("end", r) for r in sorted(self.throttled - now)]
            self.throttled = now
        for edge, reason in changes:
            print(f"{self.describe(sample)} throttle {edge}: {soak_gate.kind_of(reason)} {reason}", flush=True)
        return sample

    def describe(self, sample):
        return (
            f"{soak_gate.utc(self.clock, sample['t_ns'])} gpu={sample['c']:.1f}C cpu={sample['cpu_c']:.1f}C "
            f"gpu_fan={sample['gpu_fan_rpm']}rpm host_fan={sample['host_fan_rpm']}rpm gpu_clock={sample['gpu_mhz']}MHz"
        )


# --- Benchmark --------------------------------------------------------------------


def check_environment():
    caps_sim_guard.refuse_if_simulated("bench_egpu_slots")
    for key in FORBIDDEN_ENV:
        if key in os.environ:
            raise RuntimeError(f"unset {key} before running the slot benchmark")
    for key in REQUIRED_ENV:
        if not os.environ.get(key):
            raise RuntimeError(f"set {key} before running the slot benchmark")
    if os.environ["MLX_OMARCHY_ALLOW_NON_APPLE"] != "1" or os.environ["MLX_OMARCHY_FOREIGN_ICD"] != "1":
        raise RuntimeError("the slot benchmark needs MLX_OMARCHY_ALLOW_NON_APPLE=1 and MLX_OMARCHY_FOREIGN_ICD=1")
    os.environ.update(HF_HUB_OFFLINE="1", MLX_OMARCHY_DEFER_TOKENS="0", MLX_DISABLE_COMPILE="1")


def discover(info):
    import mlx.core as mx

    inventory = json.loads(command(info, "--list-devices", "--json"))
    return select_cards(mx, inventory, count=1)[0]


# Fresh process, same pin: reopen the card through the public MLX API and compare a 64 KiB
# pattern after a copy, then confirm the device identity. `mlx-omarchy-info --trace-smoke` does
# the same copy but reads the host shadow of a device-local buffer without a download, so on
# discrete cards it reports the zero-filled shadow (65274 of 65536 bytes "mismatching" on both
# jw16 cards, 2026-12-30) while this round trip is exact on the same card in the same minute.
REOPEN_PROBE = """
import sys
import numpy as np
import mlx.core as mx
mx.set_default_device(mx.gpu)
info = mx.device_info(mx.default_device())
pattern = (np.arange(1 << 16) % 251).astype(np.uint8)
dst = mx.array(mx.array(pattern))
mx.eval(dst)
exact = np.array_equal(np.array(dst), pattern)
same = info.get("device_name") == sys.argv[1] and info.get("pci_bus") == sys.argv[2]
print("buffer round trip:", "OK" if exact and same else "MISMATCH", info.get("device_name"), info.get("pci_bus"))
sys.exit(0 if exact and same else 1)
"""


def reopen_smoke(card):
    """Fresh process, same pin: reopen the card and check a byte-exact buffer round trip."""
    probe = command(sys.executable, "-c", REOPEN_PROBE, card.device.name, card.bus, timeout=180)
    if "buffer round trip: OK" not in probe or card.device.name not in probe:
        raise RuntimeError("GPU reopen failed")
    return probe


def pin_device(card):
    """Export the selected card's backend index for the server process.

    `Card` carries the index on its PoolDevice (`card.device.index`); the first hardware run
    of this harness read `card.index` here and stopped before the server started.
    """
    os.environ[DEVICE_INDEX_ENV] = str(card.device.index)
    return card.device.index


def measure(port, sampler):
    """Cold wave, then warm-up plus timed rounds per level; bracket every level with a sample."""
    sampler.take()
    cold = wave(port, LEVELS[0])
    levels = []
    for slots in LEVELS:
        start_ns = time.monotonic_ns()
        sampler.take()
        warmup = wave(port, slots)
        rounds = [wave(port, slots) for _ in range(REPEATS)]
        sampler.take()
        end_ns = time.monotonic_ns()
        levels.append({"slots": slots, "start_ns": start_ns, "end_ns": end_ns, "warmup": warmup, "rounds": rounds})
    return cold, levels


def soak(port, sampler, slots):
    """Cold and warm-up waves, then back-to-back waves until the soak time has passed."""
    cold, warmup = wave(port, slots), wave(port, slots)
    start_ns = time.monotonic_ns()
    sampler.take()
    sampler.start()
    waves, next_log = [], start_ns
    while time.monotonic_ns() - start_ns < soak_gate.SOAK_SECONDS * 10**9:
        if sampler.error:
            raise RuntimeError(f"telemetry stopped: {sampler.error}")
        if time.monotonic_ns() >= next_log:
            print(f"{sampler.describe(sampler.samples[-1])} waves={len(waves)}", flush=True)
            next_log += 60 * 10**9
        waves.append(wave(port, slots))
    end_ns = time.monotonic_ns()
    sampler.take()
    return cold, warmup, {"start_ns": start_ns, "end_ns": end_ns, "waves": waves}


def benchmark(model, output, soak_slots=None):
    """The slot matrix, or with `soak_slots` the ten-minute soak at that slot count."""
    check_environment()
    prov = verified_runtime()
    line = mlx_provenance.provenance_line(prov)
    print(line, flush=True)
    package = Path(distribution("mlx-omarchy").locate_file("mlx"))
    info = package / "bin" / "mlx-omarchy-info"
    if DEVICE_INDEX_ENV.encode() not in (package / "lib" / "libmlx.so").read_bytes():
        raise RuntimeError("wheel lacks the device-index pin")

    card = discover(info)
    pin_device(card)
    server_log = output.with_suffix(".server.log")
    slots = soak_slots or max(LEVELS)
    # Built before the server starts: a card without a throttle source stops here.
    sampler = SoakSampler(SoakSensors(card)) if soak_slots else Sampler(card)
    mode = f" --soak --slots {soak_slots}" if soak_slots else ""
    argv = [
        sys.executable,
        str(SERVER),
        "--model",
        str(model),
        "--host",
        "127.0.0.1",
        "--port",
        "0",
        "--prompt-cache-size",
        "1",
        "--decode-concurrency",
        str(slots),
        "--prompt-concurrency",
        str(slots),
    ]
    device = dict(card.identity(), before_c=card.temperature())
    receipt = {
        "schema": soak_gate.SCHEMA if soak_slots else gate.SCHEMA,
        "source_commit": command("git", "-C", str(ROOT), "rev-parse", "HEAD"),
        "started_utc": datetime.now(UTC).isoformat(),
        "kernel": platform.release(),
        "provenance": line,
        "runtime": prov,
        "mlx_lm": version("mlx-lm"),
        "server_argv": ["mlx_lm.server", "--model", "$EGPU_POOL_MODEL", *argv[4:]],
        "env": {key: os.environ.get(key, "") for key in RECORDED_ENV},
        "command": f'python3 scripts/bench_egpu_slots.py{mode} --model "$EGPU_POOL_MODEL" --output "$EGPU_SLOTS_RECEIPT"',
        "workload": {
            **snapshot(model, prompt=PREFIX),
            "workload_sha256": gate.workload_digest(),
            "max_tokens": gate.TOKENS,
            **({"slots": slots, "soak_s": soak_gate.SOAK_SECONDS} if soak_slots else {"levels": list(LEVELS)}),
        },
        "device": device,
    }
    sampler_error = failure = None
    with server_log.open("wb") as log:
        process = subprocess.Popen(argv, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        try:
            port = wait_healthy(server_log, process)
            try:
                if soak_slots:
                    receipt["cold"], receipt["warmup"], receipt["soak"] = soak(port, sampler, slots)
                else:
                    sampler.start()
                    receipt["cold"], receipt["levels"] = measure(port, sampler)
            finally:
                sampler.stop.set()
                if sampler.ident is not None:  # a failed warm-up ends the soak before it samples
                    sampler.join()
                sampler_error = sampler.error
        except FAILURES as exc:  # re-raised below with the server's own account
            failure = exc
        finally:
            stop_server(process)
    if failure is not None:
        raise RuntimeError(f"{failure}\n--- server log tail ---\n{server_log_tail(server_log)}") from failure
    if sampler_error:
        raise RuntimeError(f"temperature sampler stopped: {sampler_error}")
    receipt["server_log_sha256"] = mlx_provenance.sha256_file(server_log)
    samples = {"sample_interval_s": SAMPLE_INTERVAL_S, "samples": sorted(sampler.samples, key=lambda s: s["t_ns"])}
    if soak_slots:
        receipt["telemetry"] = {**sampler.sensors.describe(), "clock": sampler.clock, **samples}
    else:
        receipt["temperature"] = {"sensor": device["sensor"], **samples}
    if discover(info) != card:
        raise RuntimeError("GPU inventory changed during the run")
    device["after_c"] = card.temperature()
    reopen_smoke(card)
    device["reopen"] = True
    receipt["summary"] = (soak_gate if soak_slots else gate).summarize(receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="local quantized MLX-LM snapshot")
    parser.add_argument("--output", type=Path, required=True, help="new receipt path")
    parser.add_argument("--soak", action="store_true", help="ten-minute thermal soak instead of the slot matrix")
    parser.add_argument("--slots", type=int, choices=LEVELS, help="concurrent slots during --soak (default 8)")
    args = parser.parse_args()
    if args.slots and not args.soak:
        parser.error("--slots applies to --soak; the slot matrix always runs every level")
    try:
        if args.output.exists():
            raise FileExistsError("receipt already exists; choose a new path")
        receipt = benchmark(args.model.resolve(strict=True), args.output.resolve(), (args.slots or 8) if args.soak else None)
        args.output.write_text(json.dumps(receipt, indent=None if args.soak else 2, allow_nan=False) + "\n")
        print((soak_gate if args.soak else gate).report(json.loads(args.output.read_text())))
    except (OSError, ValueError, RuntimeError, TimeoutError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"eGPU slot benchmark failed: {exc}\n")


if __name__ == "__main__":
    main()
