#!/usr/bin/env python3
"""Measure 4, 8 and 16 agent slots on two pooled eGPUs against each card alone.

Three arms share one process, model, wheel and boot: card 0 alone, card 1 alone, both.
Each card is owned by its own pinned MLX-LM server. In the pooled arm the slots split in
proportion to the rates the two cards just reached alone at the same slot count, because
an even split makes the wave wait for the slower card.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import time
from contextlib import contextmanager
from datetime import UTC, datetime
from importlib.metadata import distribution, version
from pathlib import Path

# bench_egpu_slots puts serve/ and scripts/ on sys.path and imports no mlx.
try:
    import bench_egpu_slots as slots_bench
except ImportError:  # imported as scripts.bench_egpu_pair from the repo root
    from scripts import bench_egpu_slots as slots_bench

import mlx_provenance
from bench_egpu_pool import command, select_cards, snapshot, verified_runtime
from ci import egpu_pair_receipt as gate
from ci import egpu_slots_receipt as one
from mlx_omarchy_serve.device_pool import DEVICE_INDEX_ENV

COOLDOWN_TIMEOUT_S = 900
# A display compositor keeps a small allocation on every render node; a model does not fit in this.
FOREIGN_VRAM_KIB = 256 * 1024
MIB = 1024


# --- Exclusive cards --------------------------------------------------------------


def vram_kib(fdinfo, bus):
    """Device-local KiB one DRM client holds on `bus` (kernel drm-usage-stats format)."""
    fields = dict(line.split(":", 1) for line in fdinfo.splitlines() if ":" in line)
    if fields.get("drm-pdev", "").strip().lower() != bus:
        return 0
    total = 0
    for key, value in fields.items():
        if key.startswith("drm-total-vram"):
            number, _, unit = value.strip().partition(" ")
            total += int(number) * {"": 1 / 1024, "KiB": 1, "MiB": 1024}[unit.strip()]
    return total


def drm_clients(card, proc=Path("/proc")):
    """{pid: KiB held on the card} for every other process with an open DRM client."""
    held = {}
    for path in proc.glob("[0-9]*/fdinfo/*"):
        pid = int(path.parts[-3])
        try:
            # Two descriptors of one client report the same total, so keep the largest.
            held[pid] = max(held.get(pid, 0), vram_kib(path.read_text(), card.bus))
        except OSError:  # the process exited, or belongs to another user
            continue
    held.pop(os.getpid(), None)
    return held


def resident_mib(card, proc=Path("/proc")):
    """Device memory in use on the card."""
    if card.info["vendor_id"] == 0x10DE:
        return float(card.nvidia("memory.used"))
    return sum(drm_clients(card, proc).values()) / MIB


def foreign_clients(card, proc=Path("/proc")):
    """Pids other than this process that hold a workload on the card."""
    if card.info["vendor_id"] == 0x10DE:
        output = command("nvidia-smi", "--query-compute-apps=gpu_bus_id,pid", "--format=csv,noheader", timeout=10)
        rows = [line.split(",") for line in output.splitlines() if "," in line]
        pids = {int(pid) for bus, pid in rows if bus.strip().lower() in (card.bus, "0000" + card.bus)}
        return sorted(pids - {os.getpid()})
    return sorted(pid for pid, held in drm_clients(card, proc).items() if held >= FOREIGN_VRAM_KIB)


def require_exclusive(cards):
    for number, card in enumerate(cards):
        pids = foreign_clients(card)
        if pids:
            raise RuntimeError(f"card {number} ({card.device.name}) is in use by {len(pids)} other process(es): {pids}")
        # nvidia-smi lists CUDA processes; a graphics or Vulkan client shows only in the total.
        held = resident_mib(card)
        if held > gate.IDLE_MAX_MIB:
            raise RuntimeError(f"card {number} ({card.device.name}) has {held:.0f} MiB in use by an unlisted process")


def cool_down(cards, *, timeout=COOLDOWN_TIMEOUT_S, interval=5.0):
    """Wait until both cards are at or below the start temperature every arm shares."""
    deadline = time.monotonic() + timeout
    while True:
        readings = [card.temperature() for card in cards]
        if max(readings) <= gate.START_MAX_C:
            return readings
        if time.monotonic() >= deadline:
            raise TimeoutError(f"cards did not cool to {gate.START_MAX_C} C: {readings}")
        time.sleep(interval)


# --- Waves ------------------------------------------------------------------------


def pool_wave(ports, cards, shares):
    """One wave over `cards`; ports[i] is the server that owns cards[i]."""
    ids = gate.slot_ids(shares)
    before = [slots_bench.http_json(port, "/g29/trace") for port in ports]
    wall, rows = slots_bench.fire([port for port, share in zip(ports, shares, strict=True) for _ in range(share)])
    return {
        "wall_ns": wall,
        "parts": [
            {
                "card": card,
                "trace_before": trace,
                "trace_after": slots_bench.http_json(port, "/g29/trace"),
                "cache_after": slots_bench.http_json(port, "/g29/cache"),
                "slots": [rows[i] for i in own],
            }
            for port, card, trace, own in zip(ports, cards, before, ids, strict=True)
        ],
    }


def measure_arm(ports, cards, shares_at, samplers, residency):
    """Cold wave, then warm-up plus timed rounds per level, bracketed by samples of both cards.

    Residency is read once the cold wave has loaded the model: it shows which cards hold it.
    """
    cold = pool_wave(ports, cards, shares_at(gate.LEVELS[0]))
    resident = residency()
    levels = []
    for slots in gate.LEVELS:
        shares = shares_at(slots)
        start_ns = time.monotonic_ns()
        for sampler in samplers:
            sampler.take()
        warmup = pool_wave(ports, cards, shares)
        rounds = [pool_wave(ports, cards, shares) for _ in range(gate.REPEATS)]
        for sampler in samplers:
            sampler.take()
        levels.append(
            {
                "slots": slots,
                "shares": shares,
                "start_ns": start_ns,
                "end_ns": time.monotonic_ns(),
                "warmup": warmup,
                "rounds": rounds,
            }
        )
    return {"cards": list(cards), "resident_mib": resident, "cold": cold, "levels": levels}


def single_rates(arms):
    """{slots: [card 0 tok/s, card 1 tok/s]} from the two single-card arms' raw rounds."""
    rates = {}
    for level, slots in enumerate(gate.LEVELS):
        rates[slots] = [
            one.median(slots * gate.TOKENS * 1e9 / r["wall_ns"] for r in arm["levels"][level]["rounds"])
            for arm in arms
        ]
    return rates


def measure(arm_servers, cards, samplers):
    """All arms in order. `arm_servers(members)` yields one port per member card."""
    arms = []
    for members in gate.ARMS:
        require_exclusive(cards)
        start_c = cool_down(cards)
        if len(members) == 1:
            shares_at = lambda slots: [slots]
        else:
            rates = single_rates(arms)
            shares_at = lambda slots, rates=rates: gate.split(slots, rates[slots])
        with arm_servers(members) as ports:
            arm = measure_arm(ports, members, shares_at, samplers, lambda: [resident_mib(c) for c in cards])
        arms.append({**arm, "start_c": start_c})
    return arms


# --- Servers ----------------------------------------------------------------------


@contextmanager
def pinned_servers(members, *, cards, model, log_dir):
    """One server per member card, each pinned before its first mlx import."""
    processes, logs = [], []
    name = "-".join(map(str, members))
    try:
        for member in members:
            log_path = log_dir / f"arm-{name}.card-{member}.server.log"
            env = {**os.environ, DEVICE_INDEX_ENV: str(cards[member].device.index)}
            with log_path.open("wb") as log:
                processes.append(
                    subprocess.Popen(
                        slots_bench.server_command(model),
                        cwd=slots_bench.ROOT,
                        env=env,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    )
                )
            logs.append(log_path)
        yield [slots_bench.wait_healthy(log, process) for log, process in zip(logs, processes, strict=True)]
    except slots_bench.FAILURES as exc:
        tails = "".join(f"\n--- {p.name} ---\n{slots_bench.server_log_tail(p)}" for p in logs)
        raise RuntimeError(f"arm {name}: {exc}{tails}") from exc
    finally:
        for process in processes:
            slots_bench.stop_server(process)


def reopen(card):
    """Reopen one card in a fresh process pinned to it."""
    slots_bench.pin_device(card)
    try:
        slots_bench.reopen_smoke(card)
    finally:
        del os.environ[DEVICE_INDEX_ENV]


def discover(info):
    import mlx.core as mx

    return select_cards(mx, json.loads(command(info, "--list-devices", "--json")), count=2)


# --- Benchmark --------------------------------------------------------------------


def benchmark(model, output):
    slots_bench.check_environment()
    prov = verified_runtime()
    line = mlx_provenance.provenance_line(prov)
    print(line, flush=True)
    package = Path(distribution("mlx-omarchy").locate_file("mlx"))
    info = package / "bin" / "mlx-omarchy-info"
    if DEVICE_INDEX_ENV.encode() not in (package / "lib" / "libmlx.so").read_bytes():
        raise RuntimeError("wheel lacks the device-index pin")
    cards = discover(info)
    require_exclusive(cards)
    log_dir = output.with_suffix(".logs")
    log_dir.mkdir()
    receipt = {
        "schema": gate.SCHEMA,
        "source_commit": command("git", "-C", str(slots_bench.ROOT), "rev-parse", "HEAD"),
        "started_utc": datetime.now(UTC).isoformat(),
        "kernel": platform.release(),
        "provenance": line,
        "runtime": prov,
        "mlx_lm": version("mlx-lm"),
        "server_argv": ["mlx_lm.server", "--model", "$EGPU_POOL_MODEL", *slots_bench.server_command(model)[4:]],
        "env": {k: os.environ.get(k, "") for k in slots_bench.RECORDED_ENV if k != DEVICE_INDEX_ENV},
        "command": 'python3 scripts/bench_egpu_pair.py --model "$EGPU_POOL_MODEL" --output "$EGPU_PAIR_RECEIPT"',
        "workload": {
            **snapshot(model, prompt=one.PREFIX),
            "workload_sha256": one.workload_digest(),
            "max_tokens": gate.TOKENS,
            "levels": list(gate.LEVELS),
        },
        "devices": [dict(card.identity(), pci_bus=card.bus, before_c=card.temperature()) for card in cards],
    }
    samplers = [slots_bench.Sampler(card) for card in cards]
    for sampler in samplers:
        sampler.start()
    try:
        receipt["arms"] = measure(
            lambda members: pinned_servers(members, cards=cards, model=model, log_dir=log_dir), cards, samplers
        )
    finally:
        for sampler in samplers:
            sampler.stop.set()
        for sampler in samplers:
            sampler.join()
    for sampler in samplers:
        if sampler.error:
            raise RuntimeError(f"temperature sampler stopped: {sampler.error}")
    if discover(info) != cards:
        raise RuntimeError("GPU inventory changed during the run")
    receipt["temperature"] = {
        "sample_interval_s": gate.SAMPLE_INTERVAL_S,
        "samples": [sorted(s.samples, key=lambda row: row["t_ns"]) for s in samplers],
    }
    receipt["server_log_sha256"] = {p.name: mlx_provenance.sha256_file(p) for p in sorted(log_dir.iterdir())}
    for card, device in zip(cards, receipt["devices"], strict=True):
        device["after_c"] = card.temperature()
        reopen(card)
        device["reopen"] = True
    require_exclusive(cards)
    for device in receipt["devices"]:
        device["exclusive"] = True
    # Keep the measurement if the gate rejects it: the waves cannot be recovered otherwise.
    output.with_suffix(".raw.json").write_text(json.dumps(receipt, indent=2) + "\n")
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
        parser.exit(1, f"eGPU pair benchmark failed: {exc}\n")


if __name__ == "__main__":
    main()
