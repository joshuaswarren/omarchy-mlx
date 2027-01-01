#!/usr/bin/env python3
"""Measure 4, 8 and 16 concurrent agent slots sharing one prefix on one external Vulkan GPU.

One pinned MLX-LM server process owns the card. Every slot sends the same system
prompt plus a private tail; the server's prompt cache serves the shared prefix
from the second wave on, and the private tails decode in one batch. A cold wave
with an empty cache is recorded first so the shared-prefix hits in the timed
waves have a visible opposite. The card temperature is sampled continuously.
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
import acoustic_capture
import caps_sim_guard
import egpu_slots_server as launcher
import mlx_provenance
from bench_egpu_pool import command, select_cards, snapshot, verified_runtime
from ci import egpu_slots_receipt as gate
from ci.egpu_slots_receipt import LEVELS, PREFIX, REPEATS, SAMPLE_INTERVAL_S, suffix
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
# The idle window brackets the acoustic baseline and the card's fan floor: long
# enough for complete 1 Hz acoustic frames (the gate demands 15 s), short enough
# to keep the leg inside its budget.
IDLE_WINDOW_S = float(os.environ.get("G29_IDLE_WINDOW_S", "20"))
# /health keys the sampler copies into every admission sample; the gate checks
# the governor's state and ceiling against them.
ADMISSION_KEYS = (
    "state", "max_agent_slots", "batch_size", "prefill_batch_size",
    "batch_size_multiplier", "queueing", "queued",
)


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


def admission(port):
    """The governor state the pinned server publishes, or None on a missed poll."""
    try:
        health = http_json(port, "/health", timeout=2)
    except FAILURES:
        return None
    block = {key: health[key] for key in ADMISSION_KEYS if key in health}
    return block or None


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
        "wall_ns": wall,
        "trace_before": trace_before,
        "trace_after": http_json(port, "/g29/trace"),
        "cache_after": http_json(port, "/g29/cache"),
        "slots": rows,
    }


# --- Temperature ------------------------------------------------------------------


class Sampler(threading.Thread):
    """Poll the card, its fan and the governor on a fixed cadence.

    A missed /health poll records `None` for that sample rather than killing
    the sampler: the gate demands admission coverage per window, so misses
    surface as failures there instead of aborting the run mid-wave.
    """

    def __init__(self, card, port=None):
        super().__init__(daemon=True)
        self.card = card
        self.port = port
        self.samples = []
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.error = None

    def take(self):
        sample = {"t_ns": time.monotonic_ns(), "c": self.card.temperature()}
        fan = self.card.fan_rpm()
        if fan is not None:
            sample["fan_rpm"] = fan
        if self.port is not None:
            sample["admission"] = admission(self.port)
        with self.lock:
            self.samples.append(sample)
        return sample

    def run(self):
        while not self.stop.is_set():
            try:
                self.take()
            except Exception as exc:  # a silent death would leave the card under load unwatched
                self.error = exc
                return
            self.stop.wait(SAMPLE_INTERVAL_S)


# --- Benchmark --------------------------------------------------------------------


def thermal_events(log_path):
    """Every `[thermal]` line the server emitted: sustained transitions only.

    An empty list is the "throttle never engaged" evidence the thermal-ceiling
    receipt rests on; a line here means the die held over the threshold for
    SUSTAINED_SECONDS and the governor cut the batch.
    """
    events = []
    for line in log_path.read_text(errors="replace").splitlines():
        if "[thermal]" not in line:
            continue
        payload = line.split("[thermal]", 1)[1].strip()
        try:
            events.append(json.loads(payload))
        except json.JSONDecodeError:
            events.append({"unparsed": payload})
    return events


def check_environment():
    caps_sim_guard.refuse_if_simulated("bench_egpu_slots")
    if not 15 <= IDLE_WINDOW_S <= 60:
        raise RuntimeError("G29_IDLE_WINDOW_S must be 15..60 s")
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


def idle_window(sampler):
    """The card at rest with the recorder already running: the acoustic and fan baseline."""
    start_ns = time.monotonic_ns()
    sampler.take()
    time.sleep(IDLE_WINDOW_S)
    end_ns = time.monotonic_ns()
    sampler.take()
    return {"start_ns": int(start_ns), "end_ns": int(end_ns)}


def trim_windows_at_engagement(cold, levels, engagement_ns):
    """Keep only the sustained load BEFORE the first throttle engagement.

    A window that ends after the engagement instant is dropped; the window the
    engagement landed inside is truncated to the instant and keeps only its
    fully-completed rounds, recomputed from the sequential wave walls. This is
    the ceiling-not-held outcome the receipt records and the gate validates."""
    def trim(window, is_cold=False):
        if window["end_ns"] <= engagement_ns:
            return window
        if window["start_ns"] >= engagement_ns:
            return None
        trimmed = dict(window)
        trimmed["end_ns"] = engagement_ns
        if not is_cold:
            cursor, rounds = window["start_ns"], []
            for round_data in window["rounds"]:
                cursor += round_data["wall_ns"]
                if cursor <= engagement_ns:
                    rounds.append(round_data)
            trimmed["rounds"] = rounds
        trimmed["truncated_at_engagement"] = True
        return trimmed

    trimmed_cold = trim(cold, is_cold=True)
    kept = []
    for level in levels:
        trimmed = trim(level)
        if trimmed is not None:
            kept.append(trimmed)
    return trimmed_cold, kept


# nvidia-smi lists CUDA compute clients per card; a graphics or Vulkan client shows only in the
# card's memory total. The headroom sits well above what an idle card holds for a compositor.
IDLE_MAX_MIB = 512


def require_quiescent(card):
    """Refuse to measure a card that another process is already using.

    The GPU lock only orders the harnesses that take it: a foreign job has held a card at
    100 % utilisation for hours without ever taking the lock, and measured through that, its
    load would be reported as this card's slot throughput and peak temperature. The compute-apps
    query lists CUDA clients for this card only; a graphics or Vulkan client shows only in the
    card's memory total, so both legs are checked. A card without a per-process view is not
    checked and the receipt says so.
    """
    checked = card.info["vendor_id"] == 0x10DE
    if not checked:
        return None
    # NVML commonly prints an eight-digit PCI domain, Vulkan a four-digit one (Card.nvidia()).
    output = command("nvidia-smi", "--query-compute-apps=gpu_bus_id,pid,process_name", "--format=csv,noheader", timeout=5)
    holders = [
        line.strip()
        for line in output.splitlines()
        if line.strip()
        and line.split(",")[0].strip().lower() in (card.bus, "0000" + card.bus)
        and int(line.split(",")[1]) != os.getpid()
    ]
    if holders:
        raise RuntimeError(f"another process holds {card.device.name} (not the GPU lock): {'; '.join(holders)}")
    held_mib = card.nvidia("memory.used")
    if held_mib is None:
        raise RuntimeError(f"could not read the memory in use on {card.device.name}; refusing to certify it idle")
    if float(held_mib) > IDLE_MAX_MIB:
        raise RuntimeError(
            f"{card.device.name} holds {float(held_mib):.0f} MiB outside any listed process "
            "(a graphics or Vulkan client); refusing to measure it"
        )
    return []


def measure(port, sampler):
    """Cold wave, then warm-up plus timed rounds per level; bracket every level with a sample."""
    sampler.take()
    cold_start_ns = time.monotonic_ns()
    cold = wave(port, LEVELS[0])
    cold["start_ns"] = int(cold_start_ns)
    cold["end_ns"] = int(time.monotonic_ns())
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


def benchmark(model, output):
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
    quiescent = require_quiescent(card)
    server_log = output.with_suffix(".server.log")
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
        str(max(LEVELS)),
        "--prompt-concurrency",
        str(max(LEVELS)),
    ]
    # True only when both holder legs ran clean; the gate reads the identity fields.
    device = dict(card.identity(), before_c=card.temperature(), quiescent=quiescent is not None)
    receipt = {
        "schema": gate.SCHEMA,
        "source_commit": command("git", "-C", str(ROOT), "rev-parse", "HEAD"),
        "started_utc": datetime.now(UTC).isoformat(),
        "kernel": platform.release(),
        "provenance": line,
        "runtime": prov,
        "mlx_lm": version("mlx-lm"),
        "server_argv": ["mlx_lm.server", "--model", "$EGPU_POOL_MODEL", *argv[4:]],
        "env": {key: os.environ.get(key, "") for key in RECORDED_ENV},
        "command": 'python3 scripts/bench_egpu_slots.py --model "$EGPU_POOL_MODEL" --output "$EGPU_SLOTS_RECEIPT"',
        "workload": {
            **snapshot(model, prompt=PREFIX),
            "workload_sha256": gate.workload_digest(),
            "max_tokens": gate.TOKENS,
            "levels": list(LEVELS),
        },
        "device": device,
    }
    sampler_error = failure = None
    recorder = None
    with server_log.open("wb") as log:
        process = subprocess.Popen(argv, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        try:
            port = wait_healthy(server_log, process)
            # The recorder starts before the idle window so the baseline sits
            # inside the wav, and stops after the last wave so every window is
            # covered; a device failure fails the leg loudly, never silently.
            recorder = acoustic_capture.Recorder(output.with_suffix(".acoustic.wav"))
            sampler = Sampler(card, port)
            sampler.start()
            try:
                idle = idle_window(sampler)
                cold, levels = measure(port, sampler)
            finally:
                sampler.stop.set()
                sampler.join()
                sampler_error = sampler.error
                recorder.stop()
        except FAILURES as exc:  # re-raised below with the server's own account
            failure = exc
        finally:
            stop_server(process)
    if failure is not None:
        raise RuntimeError(f"{failure}\n--- server log tail ---\n{server_log_tail(server_log)}") from failure
    if sampler_error:
        raise RuntimeError(f"temperature sampler stopped: {sampler_error}")
    receipt["server_log_sha256"] = mlx_provenance.sha256_file(server_log)
    receipt["temperature"] = {
        "sensor": device["sensor"],
        "sample_interval_s": SAMPLE_INTERVAL_S,
        "samples": sorted(sampler.samples, key=lambda s: s["t_ns"]),
    }
    receipt["fan_rpm_sensor"] = device["fan_sensor"]
    receipt["idle_window"] = idle
    receipt["thermal_events"] = thermal_events(server_log)
    engagement_ns = gate.first_engagement_ns(receipt["temperature"]["samples"])
    if engagement_ns is not None:
        cold, levels = trim_windows_at_engagement(cold, levels, engagement_ns)
        if not levels:
            raise RuntimeError("ceiling not held before any slot level completed; no receipt possible")
        receipt["ceiling"] = {
            "throttle_engaged": True,
            "engagement_ns": engagement_ns,
            "note": "ceiling not held: the governor's sustained cut landed mid-run; only windows that ended before the engagement are reported",
        }
    # Assigned after the trim so the receipt always carries exactly the
    # windows the gate validates: trimmed at the engagement instant, or the
    # full windows when the ceiling held.
    receipt["cold"] = cold
    receipt["levels"] = levels
    windows = {
        "idle": (idle["start_ns"], idle["end_ns"]),
        "cold": (cold["start_ns"], cold["end_ns"]),
    }
    for level in levels:
        windows[str(level["slots"])] = (level["start_ns"], level["end_ns"])
    receipt["acoustic"] = acoustic_capture.analyze(
        recorder.out_wav,
        windows,
        wav_start_ns=recorder.start_ns,
        device=recorder.device,
        band_window=str(levels[-1]["slots"]),
    )
    if discover(info) != card:
        raise RuntimeError("GPU inventory changed during the run")
    device["after_c"] = card.temperature()
    reopen_smoke(card)
    device["reopen"] = True
    receipt["summary"] = gate.summarize(receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="local quantized MLX-LM snapshot")
    parser.add_argument("--output", type=Path, required=True, help="new receipt path")
    args = parser.parse_args()
    try:
        if args.output.exists():
            raise FileExistsError("receipt already exists; choose a new path")
        receipt = benchmark(args.model.resolve(strict=True), args.output.resolve())
        args.output.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
        print(gate.report(json.loads(args.output.read_text())))
    except (OSError, ValueError, RuntimeError, TimeoutError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"eGPU slot benchmark failed: {exc}\n")


if __name__ == "__main__":
    main()
