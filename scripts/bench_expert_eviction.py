#!/usr/bin/env python3
"""G25: continuous greedy decode on a local, packed Amazon Ergo checkpoint.

    timeout -k 60s 28h python3 scripts/bench_expert_eviction.py MODEL_DIR > soak.jsonl

Use --seconds 60 for a non-qualifying smoke test. Set --ram-reserve-gb or
--gpu-reserve-gb to exercise the watermark *before* the slot caps kick in.
No downloads. Only a final qualified=true record and exit 0 pass the gate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import resource
import sys
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "serve"), str(ROOT / "scripts")]

from ab_dispatch_census import make_dispatch_reader
from bench_decode import is_memory_error
from mlx_provenance import require_match, sha256_file

from omarchy_mlx.expert_pressure import ExpertPressure, memory_cgroups

DAY = 24 * 3600
MIN_PARAMS = 95_000_000_000
GIB = 1 << 30
CONTEXT = 1024
MAX_TOKEN_GAP = 300
MAX_EVICTION_GAP = 3600


def oom_monitor():
    """Track kernel OOMs as well as exceptions. Never assume a missing counter is zero."""
    groups = memory_cgroups()
    events = groups[0] / "memory.events" if groups else Path("/proc/vmstat")

    def read():
        counters = dict(line.split() for line in events.read_text().splitlines())
        return {key: int(counters[key]) for key in ("oom", "oom_kill") if groups or key == "oom_kill"}

    initial = read()
    return lambda: {key: value - initial[key] for key, value in read().items()}


def model_identity(model, store, path, *, hash_weights):
    """Count logical routed weights from the loaded projections, not a name or file size."""
    rows = store.cache.source.bindings
    layers = {layer for layer, _ in rows}
    routed = 0
    modes = set()
    for layer in layers:
        switch = model.model.layers[layer].mlp.switch_mlp.switch
        for fc in (switch.fc1, switch.fc2):
            modes.add(fc.mode)
            routed += model.args.num_experts * fc.input_dims * fc.output_dims
    if not layers or len(rows) != len(layers) * model.args.num_experts or model.args.num_experts <= 1:
        raise ValueError("incomplete MoE checkpoint")
    config = path / "config.json"
    index = path / "model.safetensors.index.json"
    identity = {
        "model_type": model.args.model_type,
        "quantization": sorted(modes),
        "routed_parameters": routed,
        "moe_layers": len(layers),
        "config_sha256": sha256_file(config),
        "index_sha256": sha256_file(index) if index.exists() else None,
    }
    if hash_weights:
        digest = hashlib.sha256()
        for shard in sorted(path.glob("*.safetensors")):
            digest.update(bytes.fromhex(sha256_file(shard)))
        identity["sorted_shard_hashes_sha256"] = digest.hexdigest()
    return identity


def decode(mx, model, store, seed, seconds, oom_delta, progress, dispatch_count, clock=time.monotonic):
    """Time synchronized single-token steps. Bound KV history, never reset the expert cache."""

    def step(token, kv):
        logits = model(mx.array([[token]], dtype=mx.uint32), cache=kv)
        return int(mx.argmax(logits[0, -1]).item())

    kv = model.make_cache()
    token = step(seed, kv)  # first-token compilation / warmup is outside the timed run
    baseline = asdict(store.stats)
    first_dispatch = last_dispatch = dispatch_count()
    last_report_tokens = 0
    digest = hashlib.sha256()
    elapsed = longest_gap = longest_pressure_gap = 0.0
    tokens = resets = 0
    evictions = baseline["pressure_gpu_evictions"] + baseline["pressure_host_evictions"]
    last = last_eviction = report = start = clock()
    while elapsed < seconds:
        if (tokens + 1) % CONTEXT == 0:
            kv = model.make_cache()
            resets += 1
        before = clock()
        token = step(token, kv)
        now = clock()
        elapsed += now - before
        longest_gap = max(longest_gap, now - last)
        if longest_gap > MAX_TOKEN_GAP:
            raise RuntimeError("no decode progress for more than five minutes")
        last = now
        # A single eviction near startup cannot qualify a whole day.
        longest_pressure_gap = max(longest_pressure_gap, now - last_eviction)
        if seconds >= DAY and longest_pressure_gap > MAX_EVICTION_GAP:
            raise RuntimeError("no pressure eviction for over an hour; check the reserve and cache sizes")
        current = store.stats.pressure_gpu_evictions + store.stats.pressure_host_evictions
        if current > evictions:
            last_eviction = now
            evictions = current
        tokens += 1
        digest.update(token.to_bytes(4, "little"))
        if now - report >= 60 or elapsed >= seconds:
            store.cache.assert_invariants()
            events = oom_delta()
            dispatches = dispatch_count()
            if dispatches - last_dispatch < tokens - last_report_tokens:
                raise RuntimeError("insufficient Vulkan compute dispatches for the decoded tokens")
            last_dispatch, last_report_tokens = dispatches, tokens
            stats = {k: v - baseline[k] for k, v in asdict(store.stats).items()}
            result = {
                "decode_seconds": elapsed,
                "wall_seconds": now - start,
                "decode_tokens": tokens,
                "vk_compute_dispatches": dispatches - first_dispatch,
                "tok_s": tokens / elapsed,
                "max_gap_seconds": longest_gap,
                "max_pressure_eviction_gap_seconds": longest_pressure_gap,
                "kv_resets": resets,
                "token_ids_le32_sha256": digest.hexdigest(),
                "oom_delta": events,
                "stats": stats,
                "gpu_held_bytes": store.gpu_held,
                "host_held_bytes": store.host_held,
                "peak_mlx_bytes": mx.get_peak_memory(),
                "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                "free_bytes": asdict(store.cache.pressure.probe()),
            }
            progress(result)
            if any(events.values()):
                raise MemoryError(f"kernel OOM counters changed: {events}")
            report = now
    return result


def qualifies(identity, result):
    stats = result["stats"]
    return (
        identity["routed_parameters"] >= MIN_PARAMS
        and result["decode_seconds"] >= DAY
        and result["max_gap_seconds"] <= MAX_TOKEN_GAP
        and result["max_pressure_eviction_gap_seconds"] <= MAX_EVICTION_GAP
        and result["vk_compute_dispatches"] >= result["decode_tokens"] > 0
        and stats["pressure_checks"] >= result["decode_tokens"] * identity["moe_layers"]
        and stats["pressure_gpu_evictions"] + stats["pressure_host_evictions"] > 0
        and result["oom_delta"].get("oom_kill") == 0
        and not any(result["oom_delta"].values())
    )


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("model", type=Path)
    parser.add_argument("--seconds", type=int, default=DAY)
    parser.add_argument("--stream-gb", type=float, default=8)
    parser.add_argument("--host-cache-gb", type=float, default=8)
    parser.add_argument("--gpu-reserve-gb", type=float, default=1)
    parser.add_argument("--ram-reserve-gb", type=float, default=2)
    parser.add_argument("--wave-size", type=int, default=8)
    args = parser.parse_args(argv)
    if args.seconds <= 0 or args.wave_size <= 0:
        parser.error("seconds and wave size must be positive")
    if any(
        not math.isfinite(x) or x <= 0
        for x in (args.stream_gb, args.host_cache_gb, args.gpu_reserve_gb, args.ram_reserve_gb)
    ):
        parser.error("cache and reserve sizes must be finite and positive")

    if os.environ.get("MLX_OMARCHY_CAPS_SIM"):
        parser.error("capability simulation cannot qualify GPU decode")
    provenance = require_match()

    def emit(event, **data):
        print(json.dumps(dict(event=event, provenance=provenance, **data), sort_keys=True), flush=True)

    import mlx.core as mx
    from mlx_omarchy_ergo import run

    if mx.default_device() != mx.gpu:
        parser.error("the soak requires the MLX GPU backend")
    info = mx.device_info()
    driver = f"{info.get('device_name', '')} {info.get('driver', '')}".lower()
    if info.get("simulated") or any(name in driver for name in ("llvmpipe", "lavapipe", "swiftshader")):
        parser.error("the soak requires a physical GPU, not simulated or software Vulkan")
    dispatch_count = make_dispatch_reader()
    policy = ExpertPressure.from_mlx(
        mx, gpu_reserve=int(args.gpu_reserve_gb * GIB), ram_reserve=int(args.ram_reserve_gb * GIB)
    )
    oom_delta = oom_monitor()
    emit(
        "start",
        kernel=platform.release(),
        settings={k: v for k, v in vars(args).items() if k != "model"},
        device={
            k: info.get(k)
            for k in (
                "device_name",
                "driver",
                "driver_info",
                "unified_memory",
                "device_local_memory",
                "total_memory",
            )
        },
    )
    soak = args.seconds >= DAY
    model, tokenizer, store = run.load(
        args.model,
        cache_gb=args.stream_gb,
        host_cache_gb=args.host_cache_gb,
        pressure=policy,
        wave_size=args.wave_size,
    )
    try:
        identity = model_identity(model, store, args.model, hash_weights=soak)
        emit(
            "loaded",
            **identity,
            row_bytes=store.row_bytes,
            gpu_slots=store.cache.gpu_slots,
            host_slots=store.cache.host_slots,
        )
        if soak and identity["routed_parameters"] < MIN_PARAMS:
            raise ValueError("the soak requires at least 95B routed parameters")
        result = decode(
            mx,
            model,
            store,
            tokenizer.encode("The")[-1],
            args.seconds,
            oom_delta,
            lambda row: emit("progress", **row),
            dispatch_count,
        )
    finally:
        store.close()
    passed = soak and qualifies(identity, result)
    emit("final", qualified=passed, **identity, **result)
    return 0 if passed or not soak else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (MemoryError, RuntimeError, ValueError, OSError) as exc:
        oom = isinstance(exc, MemoryError) or is_memory_error(exc)
        print(
            json.dumps({"event": "failure", "qualified": False, "oom": oom, "error": type(exc).__name__}),
            flush=True,
        )
        print(exc, file=sys.stderr)
        sys.exit(4 if oom else 1)
