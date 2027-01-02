#!/usr/bin/env python3
"""Measure one concurrent agent slot per external Vulkan GPU, at widths 1, 2, 3."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import time
from concurrent.futures import wait
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from importlib.metadata import distribution, version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "serve"), str(ROOT / "scripts")]

# No mlx import here: spawned workers must see their pin before the first import.
import caps_sim_guard
import mlx_provenance
from ab_dispatch_census import make_dispatch_reader
from bench_decode import ids_digest, run_generation
from ci.egpu_pool_receipt import REPEATS, TOKENS, WIDTHS, summarize
from mlx_omarchy_serve.device_pool import (
    DEVICE_INDEX_ENV,
    DevicePool,
    PoolDevice,
    enumerate_devices,
)

PROMPT = "List the integers from 1 to 200 in order, separated by commas.\n1, 2, 3,"


def command(*args, timeout=30):
    return subprocess.check_output(args, text=True, timeout=timeout, stderr=subprocess.PIPE).strip()


def snapshot(path, prompt=PROMPT):
    """Bind the local weights, tokenizer, and quantization settings, not a mutable hub ID."""
    config = json.loads((path / "config.json").read_text())
    quant = config.get("quantization") or config.get("quantization_config")
    weights = sorted(path.glob("*.safetensors"))
    if not weights or not quant or not config.get("model_type"):
        raise ValueError("expected a local quantized MLX-LM safetensors snapshot")
    files = weights + sorted(path.glob("*.json"))
    hashes = {f.name: mlx_provenance.sha256_file(f) for f in files}

    def digest(obj):
        return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()

    return {
        "model_type": config["model_type"],
        "model_sha256": digest(hashes),
        "quantization_sha256": digest(quant),
        "prompt_sha256": digest(prompt),
    }


@dataclass(frozen=True)
class Card:
    device: PoolDevice
    bus: str
    info: dict

    def nvidia(self, field):
        output = command(
            "nvidia-smi", "--query-gpu=pci.bus_id," + field, "--format=csv,noheader,nounits", timeout=5
        )
        # NVML commonly prints an eight-digit domain, Vulkan a four-digit one.
        readings = []
        for line in output.splitlines():
            bus, value = line.split(",", 1)
            if bus.strip().lower() in (self.bus, "0000" + self.bus):
                readings.append(value.strip())
        if len(readings) != 1:
            raise RuntimeError(f"ambiguous or missing NVIDIA reading for device {self.device.index}")
        return readings[0]

    @property
    def sysfs(self):
        return Path("/sys/bus/pci/devices") / self.bus

    def temperature(self):
        if self.info["vendor_id"] == 0x10DE:
            value = float(self.nvidia("temperature.gpu"))
        else:
            channels = list(self.sysfs.glob("hwmon/hwmon*/temp*_input"))
            if not channels:
                raise RuntimeError(f"no GPU temperature for device {self.device.index}")
            value = max(int(p.read_text()) for p in channels) / 1000
        if not 0 < value < 130:
            raise ValueError(f"invalid GPU temperature for device {self.device.index}")
        return value

    def fan_rpm(self):
        """Fastest tach on the card, or None when the card exposes none.

        The xe and amdgpu hwmon devices publish fan*_input in RPM. NVIDIA
        cards report a duty percentage through nvidia-smi, which is not an
        RPM, so an NVIDIA card records no fan_rpm rather than a converted
        guess.
        """
        if self.info["vendor_id"] == 0x10DE:
            return None
        values = []
        for channel in self.sysfs.glob("hwmon/hwmon*/fan*_input"):
            raw = channel.read_text().strip()
            if raw.isdigit():
                values.append(int(raw))
        return max(values) if values else None

    def identity(self):
        if self.info["vendor_id"] == 0x10DE:
            firmware = self.nvidia("vbios_version")
        elif (self.sysfs / "vbios_version").is_file():
            firmware = (self.sysfs / "vbios_version").read_text().strip()
        else:
            firmware = os.environ.get(f"EGPU_FIRMWARE_{self.device.index}", "")
        if not firmware or firmware == "N/A":
            raise RuntimeError(f"set EGPU_FIRMWARE_{self.device.index} to the GPU firmware version")
        return {
            "index": self.device.index,
            "external": True,
            # select_cards only admits inventory rows whose device_type is
            # "discrete", so every card this harness can record is discrete.
            # The slots gate's check_header requires the field on the recorded
            # device block (KeyError: 'device_type' without it, G29 hardware
            # run 2026-12-31).
            "device_type": "discrete",
            **self.info,
            "firmware": firmware,
            "sensor": "nvidia-smi:temperature.gpu" if self.info["vendor_id"] == 0x10DE else "pci:hwmon:max",
            "fan_sensor": "nvidia-smi:fan.speed" if self.info["vendor_id"] == 0x10DE else "pci:hwmon:fan",
        }


def select_cards(mx, inventory, count=None):
    """Join on the PCI address, not the inventory position or a possibly shared name."""
    count = max(WIDTHS) if count is None else count
    cards = []
    for device in enumerate_devices(mx):
        bus = device.pci_bus
        if device.kind != "egpu" or not bus:
            continue
        matches = [r for r in inventory["devices"] if r["pci_bus"] == bus]
        if len(matches) != 1:
            raise RuntimeError(f"missing or ambiguous inventory for device {device.index}")
        row = matches[0]
        # A host-visible BAR sets mx's unified_memory even on discrete cards.
        if (
            row["external"] is not True
            or row["device_type"] != "discrete"
            or row["vulkan_available"] is not True
        ):
            continue
        info = mx.device_info(mx.Device(mx.gpu, device.index))
        if (
            not re.fullmatch(r"[\da-f]{4}:[\da-f]{2}:[\da-f]{2}\.[0-7]", bus)
            or info.get("simulated")
            or info.get("architecture") != "vulkan"
            or row["name"] != device.name
            or any(not info.get(k) or info[k] != row[k] for k in ("vendor_id", "device_id"))
        ):
            raise RuntimeError(f"backend and inventory disagree at index {device.index}")
        fields = ("device_name", "vendor_id", "device_id", "driver", "driver_info", "driver_version")
        cards.append(Card(device, bus, {**{k: info[k] for k in fields}, "device_type": row["device_type"]}))
    cards = cards[:count]
    if len({c.bus for c in cards}) != count:
        # A pool card (external, discrete) whose row reports no Vulkan device (e.g. the RTX 5060 Ti
        # with no initialisable ICD) is named, so a blocked pool leg says which card is missing.
        chosen = {c.bus for c in cards}
        missing = [
            r
            for r in inventory["devices"]
            if r.get("external") is True
            and r.get("device_type") == "discrete"
            and r.get("vulkan_available") is not True
            and r.get("pci_bus")
            and r["pci_bus"] not in chosen
        ]
        if missing:
            named = ", ".join(f"{r.get('name', 'GPU')} ({r['pci_bus']})" for r in missing)
            raise RuntimeError(
                f"pool card {named} exposes no Vulkan device; "
                f"{count} distinct external Vulkan GPU(s) are required"
            )
        raise RuntimeError(f"{count} distinct external Vulkan GPU(s) are required")
    return cards


def verified_runtime():
    prov = mlx_provenance.installed_provenance()
    if prov["verified"] != "match" or not all(f["match"] for f in prov["files"]):
        raise RuntimeError("an installed, RECORD-verified mlx-omarchy wheel is required")
    return prov


def model_target(device, *, model_path, provenance):
    if os.environ.get(DEVICE_INDEX_ENV) != str(device.index) or verified_runtime() != provenance:
        raise RuntimeError("worker pin or wheel changed")
    import mlx.core as mx
    from mlx_lm import load, stream_generate

    info = mx.device_info(mx.Device(mx.gpu, device.index))
    if (
        mx.default_device() != mx.gpu
        or info.get("device_name") != device.name
        or info.get("pci_bus") != device.pci_bus
    ):
        raise RuntimeError("worker GPU mismatch")
    mx.random.seed(0)
    model, tokenizer = load(str(model_path))
    tokenizer.eos_token_ids = set()
    prompt = mx.array(tokenizer.encode(PROMPT))

    dispatch_count = make_dispatch_reader()

    def generate(_request):
        before = dispatch_count()
        ids = []
        stats = {}
        stream = stream_generate(model, tokenizer, prompt, max_tokens=TOKENS, sampler=None)
        times, count = run_generation(stream, ids=ids, stats=stats)
        mx.synchronize()
        if count != TOKENS:
            raise RuntimeError("short completion")
        dispatches = dispatch_count() - before
        if dispatches <= 0:
            raise RuntimeError("generation produced no Vulkan compute dispatches")
        return {
            "index": device.index,
            "prompt_tokens": stats["prompt_tokens"],
            "vk_compute_dispatches": dispatches,
            "completion_tokens": count,
            "ids_digest": ids_digest(ids),
            "first_ns": times[0],
            "last_ns": times[-1],
        }

    return generate


def wave(pool, devices, *, timeout=180):
    # Submit the whole wave before waiting. Use one deadline, not N times the timeout.
    start = time.monotonic_ns()
    futures = [pool.submit(None) for _ in devices]
    _, pending = wait(futures, timeout=timeout)
    wall = time.monotonic_ns() - start
    if pending:
        raise TimeoutError("pool wave timed out")
    slots = sorted((f.result() for f in futures), key=lambda s: s["index"])
    if pool.evicted or [s["index"] for s in slots] != [d.index for d in devices]:
        raise RuntimeError("device loss or incomplete pool coverage")
    for slot in slots:
        slot["first_ns"] -= start
        slot["last_ns"] -= start
    return {"wall_ns": wall, "slots": slots}


def measure_level(cards, target):
    devices = [c.device for c in cards]
    with DevicePool(target, devices=devices) as pool:
        warmup = wave(pool, devices)
        rounds = []
        for _ in range(REPEATS):
            before = [c.temperature() for c in cards]
            row = wave(pool, devices)
            for slot, temp, card in zip(row["slots"], before, cards):
                slot.update(before_c=temp, after_c=card.temperature())
            rounds.append(row)
    return {"width": len(devices), "warmup": warmup, "rounds": rounds}


def benchmark(model):
    caps_sim_guard.refuse_if_simulated("bench_egpu_pool")
    # __EGL_VENDOR_LIBRARY_FILENAMES: a forced glvnd vendor makes the NVIDIA ICD refuse
    # vkCreateInstance (see bench_egpu_slots.FORBIDDEN_ENV).
    for key in (DEVICE_INDEX_ENV, "MLX_OMARCHY_TRACE_DISPATCH", "MLX_OMARCHY_LIBMLX", "__EGL_VENDOR_LIBRARY_FILENAMES"):
        if key in os.environ:
            raise RuntimeError(f"unset {key} before running the pool benchmark")
    os.environ.update(HF_HUB_OFFLINE="1", MLX_OMARCHY_DEFER_TOKENS="0", MLX_DISABLE_COMPILE="1")
    prov = verified_runtime()
    line = mlx_provenance.provenance_line(prov)
    print(line, flush=True)
    import mlx.core as mx

    package = Path(distribution("mlx-omarchy").locate_file("mlx"))
    info = package / "bin" / "mlx-omarchy-info"
    if DEVICE_INDEX_ENV.encode() not in (package / "lib" / "libmlx.so").read_bytes():
        raise RuntimeError("wheel lacks the device-index pin")

    def discover():
        inventory = json.loads(command(info, "--list-devices", "--json"))
        return select_cards(mx, inventory)

    cards = discover()
    devices = [dict(c.identity(), before_c=c.temperature()) for c in cards]
    result = {
        "schema": "egpu-pool-v1",
        "source_commit": command("git", "-C", str(ROOT), "rev-parse", "HEAD"),
        "started_utc": datetime.now(UTC).isoformat(),
        "kernel": platform.release(),
        "provenance": line,
        "runtime": prov,
        "mlx_lm": version("mlx-lm"),
        "command": 'python3 scripts/bench_egpu_pool.py --model "$EGPU_POOL_MODEL" --output "$EGPU_POOL_RECEIPT"',
        "workload": snapshot(model),
        "devices": devices,
    }
    target = partial(model_target, model_path=model, provenance=prov)
    result["levels"] = [measure_level(cards[:width], target) for width in WIDTHS]
    if discover() != cards:
        raise RuntimeError("GPU inventory changed during the run")
    for card, record in zip(cards, devices):
        # Fresh process, same pin: reopen the actual device and check the buffer round trip.
        smoke = command(info, "--device", str(card.device.index), "--trace-smoke")
        if "buffer round trip: OK" not in smoke or card.device.name not in smoke:
            raise RuntimeError("GPU reopen failed")
        record.update(reopen=True, after_c=card.temperature())
    result["summary"] = summarize(result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path, help="local quantized snapshot directory")
    parser.add_argument("--output", required=True, type=Path, help="new receipt file")
    args = parser.parse_args()
    try:
        if args.output.exists():
            raise FileExistsError("receipt already exists; choose a new path")
        receipt = benchmark(args.model.resolve(strict=True))
        args.output.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
        print(json.dumps(receipt["summary"]))
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"eGPU pool benchmark failed: {exc}\n")


if __name__ == "__main__":
    main()
