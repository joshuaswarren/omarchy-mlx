#!/usr/bin/env python3
"""Hold eight agent slots on the eGPU pool for ten minutes and fail if any card gets too hot.

Every external Vulkan card gets its own pinned MLX-LM server and an even share of the eight
slots. Each card runs its waves back to back while its temperature is sampled every 0.5 s. The
first sample at or over the ceiling stops every server at once; the receipt is still written,
with each card's peak, and the command exits non-zero.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import platform
import subprocess
import sys
import threading
import time
from datetime import UTC, datetime
from importlib.metadata import distribution, version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "serve"), str(ROOT / "scripts")]

# No mlx import here: every server must see its pin before the first import.
import bench_egpu_slots as slots_bench
import mlx_provenance
from bench_egpu_pool import command, select_cards, snapshot, verified_runtime
from ci import egpu_pool_soak_receipt as gate
from ci import egpu_slots_receipt as slots_gate
from mlx_omarchy_serve.device_pool import DEVICE_INDEX_ENV

WATCH_INTERVAL_S = 0.1


def discover(info):
    """Every eGPU the pool can use, plus the external cards it cannot (no Vulkan driver)."""
    import mlx.core as mx

    inventory = json.loads(command(info, "--list-devices", "--json"))
    external = [r for r in inventory["devices"] if r["external"] is True and r["device_type"] != "integrated"]
    usable = [r for r in external if r["device_type"] == "discrete" and r["vulkan_available"] is True]
    # select_cards raises when the backend sees fewer cards than the inventory: none is dropped silently.
    cards = select_cards(mx, inventory, count=max(1, len(usable)))
    pooled = {card.bus for card in cards}
    return cards, [{"name": r["name"], "pci_bus": r["pci_bus"]} for r in external if r["pci_bus"] not in pooled]


def server_command(model):
    return [
        sys.executable,
        str(slots_bench.SERVER),
        "--model",
        str(model),
        "--host",
        "127.0.0.1",
        "--port",
        "0",
        "--prompt-cache-size",
        "1",
        "--decode-concurrency",
        str(gate.SLOTS),
        "--prompt-concurrency",
        str(gate.SLOTS),
    ]


@contextlib.contextmanager
def pinned_servers(cards, model, logs):
    """One server per card. Yields the ports and a callable that stops every server."""
    processes = []

    def stop():
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            slots_bench.stop_server(process)

    try:
        for card, log in zip(cards, logs, strict=True):
            env = {**os.environ, DEVICE_INDEX_ENV: str(card.device.index)}
            with log.open("wb") as out:
                processes.append(
                    subprocess.Popen(server_command(model), cwd=ROOT, env=env, stdout=out, stderr=subprocess.STDOUT)
                )
        yield [slots_bench.wait_healthy(log, process) for log, process in zip(logs, processes, strict=True)], stop
    except slots_bench.FAILURES as exc:
        tails = "\n".join(f"--- {log.name} ---\n{slots_bench.server_log_tail(log)}" for log in logs)
        raise RuntimeError(f"{exc}\n{tails}") from exc
    finally:
        stop()


def soak(ports, cards, ceiling_c, stop_servers):
    """Load every card until the soak time has passed or one card reaches the ceiling.

    Returns one {"samples", "cold", "soak"} record per card; after a trip, the waves that were
    in flight are missing.
    """
    samplers = [slots_bench.Sampler(card) for card in cards]
    records = [{"cold": None, "soak": {"start_ns": None, "end_ns": None, "waves": []}} for _ in cards]
    primed = threading.Barrier(len(cards))
    halt = threading.Event()
    errors = []

    def drive(port, share, record):
        try:
            record["cold"] = slots_bench.wave(port, share)
            # All cards start the soak together, so they heat the enclosure at the same time.
            primed.wait(slots_bench.REQUEST_TIMEOUT_S)
            window = record["soak"]
            window["start_ns"] = time.monotonic_ns()
            while not halt.is_set() and time.monotonic_ns() - window["start_ns"] < gate.SOAK_SECONDS * 1e9:
                start_ns = time.monotonic_ns()
                window["waves"].append({"start_ns": start_ns, **slots_bench.wave(port, share)})
            window["end_ns"] = time.monotonic_ns()
        except Exception as exc:  # raised on the main thread, unless the trip caused it
            errors.append(exc)
            primed.abort()

    drivers = [
        threading.Thread(target=drive, args=args, daemon=True)
        for args in zip(ports, gate.split(len(cards)), records, strict=True)
    ]

    def hottest():
        return max((s["c"] for sampler in samplers for s in list(sampler.samples)), default=0.0)

    tripped = False
    for thread in [*samplers, *drivers]:
        thread.start()
    try:
        while any(thread.is_alive() for thread in drivers):
            if hottest() >= ceiling_c:
                tripped = True
                print(f"thermal ceiling {ceiling_c} C reached; stopping the load", file=sys.stderr, flush=True)
                break
            broken = [sampler.error for sampler in samplers if sampler.error]
            if broken or errors:
                break
            time.sleep(WATCH_INTERVAL_S)
    finally:
        halt.set()
        if any(thread.is_alive() for thread in drivers):
            stop_servers()
            primed.abort()
            for thread in drivers:
                thread.join(slots_bench.REQUEST_TIMEOUT_S)
        for sampler in samplers:
            sampler.stop.set()
        for sampler in samplers:
            sampler.join()
    # The last sample can land after the last look at the samples.
    tripped = tripped or hottest() >= ceiling_c
    if not tripped:
        for sampler in samplers:
            if sampler.error:
                raise RuntimeError(f"temperature sampler stopped: {sampler.error}")
        if errors:
            raise RuntimeError(f"slot load failed: {errors[0]}") from errors[0]
    return [{**record, "samples": sampler.samples} for record, sampler in zip(records, samplers, strict=True)]


def reopened(card):
    """Fresh process, pinned to this card: does it still open and copy a buffer exactly?"""
    slots_bench.pin_device(card)
    try:
        slots_bench.reopen_smoke(card)
        return True
    except slots_bench.FAILURES as exc:
        print(f"reopen of card {card.device.index} failed: {exc}", file=sys.stderr, flush=True)
        return False
    finally:
        del os.environ[DEVICE_INDEX_ENV]


def benchmark(model, output, ceiling_c):
    slots_bench.check_environment()
    prov = verified_runtime()
    line = mlx_provenance.provenance_line(prov)
    print(line, flush=True)
    package = Path(distribution("mlx-omarchy").locate_file("mlx"))
    info = package / "bin" / "mlx-omarchy-info"
    if DEVICE_INDEX_ENV.encode() not in (package / "lib" / "libmlx.so").read_bytes():
        raise RuntimeError("wheel lacks the device-index pin")

    cards, uncovered = discover(info)
    shares = gate.split(len(cards))
    logs = [output.with_suffix(f".server{card.device.index}.log") for card in cards]
    devices = [
        dict(card.identity(), pci_bus=card.bus, slots=share, before_c=card.temperature())
        for card, share in zip(cards, shares, strict=True)
    ]
    receipt = {
        "schema": gate.SCHEMA,
        "source_commit": command("git", "-C", str(ROOT), "rev-parse", "HEAD"),
        "started_utc": datetime.now(UTC).isoformat(),
        "kernel": platform.release(),
        "provenance": line,
        "runtime": prov,
        "mlx_lm": version("mlx-lm"),
        "server_argv": ["mlx_lm.server", "--model", "$EGPU_POOL_MODEL", *server_command(model)[4:]],
        "env": {k: os.environ.get(k, "") for k in slots_bench.RECORDED_ENV if k != DEVICE_INDEX_ENV},
        "command": (
            'python3 scripts/bench_egpu_pool_soak.py --model "$EGPU_POOL_MODEL" '
            f'--output "$EGPU_SOAK_RECEIPT" --ceiling-c {ceiling_c}'
        ),
        "workload": {
            **snapshot(model, prompt=slots_gate.PREFIX),
            "workload_sha256": slots_gate.workload_digest(),
            "max_tokens": slots_gate.TOKENS,
            "slots": gate.SLOTS,
            "soak_s": gate.SOAK_SECONDS,
        },
        "ceiling_c": ceiling_c,
        "uncovered": uncovered,
        "devices": devices,
    }
    with pinned_servers(cards, model, logs) as (ports, stop_servers):
        records = soak(ports, cards, ceiling_c, stop_servers)
    for card, device, record, log in zip(cards, devices, records, logs, strict=True):
        device.update(
            cold=record["cold"],
            soak=record["soak"],
            temperature={
                "sensor": device["sensor"],
                "sample_interval_s": slots_gate.SAMPLE_INTERVAL_S,
                "samples": record["samples"],
            },
            server_log_sha256=mlx_provenance.sha256_file(log),
            reopen=reopened(card),
            # Not a new reading: a card that overheated may have dropped off the bus.
            after_c=record["samples"][-1]["c"],
        )
    receipt["summary"] = gate.summarize(receipt)
    if receipt["summary"]["verdict"] == "pass" and discover(info) != (cards, uncovered):
        raise RuntimeError("GPU inventory changed during the run")
    return receipt


def ceiling(text):
    value = float(text)
    if not 0 < value <= gate.CEILING_C:
        raise argparse.ArgumentTypeError(f"must be above 0 and at most {gate.CEILING_C}")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="local quantized MLX-LM snapshot")
    parser.add_argument("--output", type=Path, required=True, help="new receipt path")
    parser.add_argument(
        "--ceiling-c", type=ceiling, default=gate.CEILING_C, help="stop and fail at this temperature (default and maximum: %(default)s)"
    )
    args = parser.parse_args()
    try:
        if args.output.exists():
            raise FileExistsError("receipt already exists; choose a new path")
        receipt = benchmark(args.model.resolve(strict=True), args.output.resolve(), args.ceiling_c)
        args.output.write_text(json.dumps(receipt, allow_nan=False) + "\n")
        print(gate.report(receipt))
    except (OSError, ValueError, RuntimeError, TimeoutError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"eGPU pool soak failed: {exc}\n")
    if receipt["summary"]["verdict"] != "pass":
        parser.exit(1, "eGPU pool soak failed: a card reached the thermal ceiling\n")


if __name__ == "__main__":
    main()
