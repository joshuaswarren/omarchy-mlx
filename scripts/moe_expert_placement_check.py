#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Load a banked expert checkpoint under its plan and verify the placement
from the backend's own weight log (G25).

    MLX_OMARCHY_VRAM_WEIGHTS=<banked dir> MLX_OMARCHY_HYBRID_OFFLOAD=1 \\
    MLX_OMARCHY_HYBRID_KV_RESERVE_BYTES=<plan> MLX_OMARCHY_VRAM_WEIGHTS_LOG=1 \\
    python3 scripts/moe_expert_placement_check.py <banked dir> --weights-log weights.log \\
        --out result.json --decode 32 --prefill 512

Run it with the stderr of this very process redirected to ``--weights-log``:
the backend prints one ``[omarchy-weights] placement=device-local heap=N
bytes=B`` line per tensor it places in a device-local heap (staging lines
carry ``mapped=1`` and are ignored) and a single ``placement=mapped`` line.
The backend's loads are lazy and the fill runs at evaluation, so the patched
loader evaluates the dense weights and every ``banks.vram`` tensor first, in
sorted-shard header order; those tensors produce the first device-local
lines, in that order. The lines are matched, in order, against that
sequence: a tensor whose aligned size equals the next device-local line's
bytes took that heap, anything else was mapped, and a ``banks.ram`` tensor
that produced a device-local line is a placement failure. The verdict is
PASS when every ``banks.vram`` tensor sits in heap 0,
every ``banks.ram`` tensor stayed out of it, the dense weights are in heap
0, and decode and prefill ran without an allocation error. ``--control``
expects the opposite: no device-local weight at all (the env unset), which
proves the two arms differ.

Memory is reported from ``mx.get_peak_memory()`` (MLX-managed buffers, both
heaps), ``ru_maxrss`` (the process), ``/proc/meminfo`` before and after, and
``device_info()["device_local_weight_memory"]`` (the heap-0 share). On Apple
Silicon all of them draw from one unified pool; the receipt lists them side
by side and never adds them.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import resource
import struct
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from omarchy_mlx.moe_expert_placement import RAM_BANK, VRAM_BANK, checkpoint_tensors  # noqa: E402

_LINE = re.compile(
    r"\[omarchy-weights\] placement=(device-local|mapped|staging)(?: heap=(\d+) bytes=(\d+) mapped=(\d))?"
)


def load_sequence(directory: Path) -> list[tuple[str, int]]:
    """(tensor name, aligned bytes) in the order the patched loader reads them."""
    tensors = checkpoint_tensors(directory)
    sequence = []
    for shard in sorted({t.file for t in tensors.values()}):
        with open(directory / shard, "rb") as handle:
            (header_bytes,) = struct.unpack("<Q", handle.read(8))
            header = json.loads(handle.read(header_bytes))
        for name in header:
            if name != "__metadata__":
                sequence.append((name, (tensors[name].nbytes + 3) & ~3))
    return sequence


def classify(sequence: list[tuple[str, int]], log_text: str) -> dict[str, str]:
    """Map tensor name -> 'heap N' or 'mapped' from the weight log."""
    local: list[tuple[int, int]] = []
    saw_mapped = False
    for line in log_text.splitlines():
        match = _LINE.search(line)
        if not match:
            continue
        kind, heap, nbytes, mapped = match.groups()
        if kind == "device-local" and mapped == "0":
            local.append((int(heap), int(nbytes)))
        elif kind == "mapped":
            saw_mapped = True
    placed: dict[str, str] = {}
    used = 0
    for name, size in sequence:
        if used < len(local) and local[used][1] == size:
            placed[name] = f"heap {local[used][0]}"
            used += 1
        else:
            placed[name] = "mapped"
    return {"tensors": placed, "device_local_lines": len(local), "device_local_lines_matched": used,
            "saw_mapped_line": saw_mapped}


def _meminfo() -> dict[str, int]:
    out = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, _, value = line.partition(":")
        if key in ("MemTotal", "MemAvailable", "MemFree", "Cached", "SwapTotal", "SwapFree"):
            out[key] = int(value.split()[0]) * 1024
    return out


def _vulkan_heaps() -> list[dict[str, int]]:
    import subprocess

    try:
        text = subprocess.run(["vulkaninfo"], capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    heaps = []
    for block in re.findall(r"memoryHeaps\[(\d+)\]:\s*\n\s*size\s*=\s*(\d+).*?\n\s*budget\s*=\s*(\d+).*?\n\s*usage\s*=\s*(\d+)", text):
        heaps.append({"heap": int(block[0]), "size": int(block[1]), "budget": int(block[2]), "usage": int(block[3])})
    return heaps[:3]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint")
    parser.add_argument("--weights-log", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--decode", type=int, default=32)
    parser.add_argument("--prefill", type=int, default=512)
    parser.add_argument("--control", action="store_true", help="expect no device-local weight (env unset)")
    parser.add_argument("--max-peak-bytes", type=int, default=0, help="FAIL when peak exceeds this (0: no limit)")
    args = parser.parse_args(argv)

    checkpoint = Path(args.checkpoint).resolve()
    result: dict = {"checkpoint": str(checkpoint), "control": args.control, "env": {
        k: os.environ.get(k) for k in ("MLX_OMARCHY_VRAM_WEIGHTS", "MLX_OMARCHY_HYBRID_OFFLOAD",
                                       "MLX_OMARCHY_HYBRID_KV_RESERVE_BYTES", "MLX_OMARCHY_VRAM_WEIGHTS_LOG")}}
    plan_path = checkpoint / "plan.json"
    if plan_path.exists():
        plan = json.loads(plan_path.read_text())
        result["plan"] = {k: plan[k] for k in ("vram_bytes", "ram_bytes", "dense_bytes", "kv_reserve_bytes",
                                                "device_local_heap_bytes", "activation_reserve_bytes")}
        result["plan"]["layers"] = len(plan["layers"])
    sequence = load_sequence(checkpoint)
    result["meminfo_start"] = _meminfo()
    result["vulkan_heaps_start"] = _vulkan_heaps()

    import mlx.core as mx
    from mlx_lm.utils import load_model

    result["mlx"] = mx.__version__
    if not args.control and os.environ.get("MLX_OMARCHY_VRAM_WEIGHTS") != str(checkpoint):
        result["verdict"] = "FAIL"
        result["fail_reason"] = ("MLX_OMARCHY_VRAM_WEIGHTS does not name the resolved checkpoint directory: "
                                 f"{os.environ.get('MLX_OMARCHY_VRAM_WEIGHTS')!r} vs {str(checkpoint)!r}")
        Path(args.out).write_text(json.dumps(result, indent=1) + "\n")
        return 1
    result["device_info"] = {k: v for k, v in mx.device_info().items()
                             if k in ("device_name", "driver", "driver_info", "total_memory", "device_local_memory",
                                      "unified_memory", "max_recommended_working_set_size")}
    import mlx_lm
    result["mlx_lm"] = getattr(mlx_lm, "__version__", "")

    t0 = time.perf_counter()
    try:
        model, _ = load_model(checkpoint, lazy=False)
    except RuntimeError as exc:
        result["load_error"] = str(exc)[:2000]
        result["verdict"] = "FAIL"
        result["fail_reason"] = "load raised (allocation failure)"
        Path(args.out).write_text(json.dumps(result, indent=1) + "\n")
        return 1
    result["load_seconds"] = round(time.perf_counter() - t0, 3)
    info = mx.device_info()
    result["after_load"] = {
        "device_local_weight_memory": info.get("device_local_weight_memory"),
        "mx_peak_memory": mx.get_peak_memory(),
        "mx_active_memory": mx.get_active_memory(),
        "ru_maxrss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        "meminfo": _meminfo(),
    }
    from mlx_lm.models.switch_layers import BankedQuantizedSwitchLinear

    banked = [m for m in (item[1] if isinstance(item, tuple) else item for item in model.modules())
              if isinstance(m, BankedQuantizedSwitchLinear)]
    result["banked_modules"] = len(banked)
    if not banked and not args.control:
        result["verdict"] = "FAIL"
        result["fail_reason"] = "the loader built no BankedQuantizedSwitchLinear"
        Path(args.out).write_text(json.dumps(result, indent=1) + "\n")
        return 1

    import numpy as np
    from mlx_lm.generate import generate_step

    vocab = int(model.model.embed_tokens.weight.shape[0])
    rng = np.random.default_rng(0)
    prompt = rng.integers(0, vocab, size=16).tolist()
    try:
        # Decode: prefill 16 tokens then generate --decode tokens one at a time.
        t0 = time.perf_counter()
        tokens = []
        for step in generate_step(mx.array(prompt), model, max_tokens=args.decode):
            # The patched 0.31.3 yields an int or (token, logprobs); 0.32
            # yields the token array.
            token = step[0] if isinstance(step, tuple) else step
            tokens.append(int(token.item()) if hasattr(token, "item") else int(token))
        decode_seconds = time.perf_counter() - t0
        result["decode"] = {"tokens": len(tokens), "seconds": round(decode_seconds, 3),
                            "tok_s": round(len(tokens) / decode_seconds, 3) if decode_seconds else None,
                            "first_ids": tokens[:8]}
        result["after_decode"] = {
            "mx_peak_memory": mx.get_peak_memory(),
            "ru_maxrss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            "meminfo": _meminfo(),
        }
        # Prefill: one forward over --prefill tokens.
        mx.clear_cache()
        big = rng.integers(0, vocab, size=args.prefill).tolist()
        t0 = time.perf_counter()
        logits = model(mx.array([big]))
        mx.eval(logits)
        prefill_seconds = time.perf_counter() - t0
        finite = bool(mx.all(mx.isfinite(logits)).item())
        result["prefill"] = {"tokens": args.prefill, "seconds": round(prefill_seconds, 3),
                             "tok_s": round(args.prefill / prefill_seconds, 3) if prefill_seconds else None,
                             "finite": finite}
        result["after_prefill"] = {
            "mx_peak_memory": mx.get_peak_memory(),
            "ru_maxrss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            "meminfo": _meminfo(),
            "device_local_weight_memory": mx.device_info().get("device_local_weight_memory"),
        }
        if not finite:
            result["verdict"] = "FAIL"
            result["fail_reason"] = "prefill logits are not finite"
    except Exception as exc:  # noqa: BLE001 - the placement evidence outlives a failed step
        result["run_error"] = f"{type(exc).__name__}: {str(exc)[:1500]}"
        result["verdict"] = "FAIL"
        result["fail_reason"] = "decode or prefill raised"
    result["vulkan_heaps_end"] = _vulkan_heaps()
    result["meminfo_end"] = _meminfo()

    # Placement verdict from the backend's weight log (written by this process).
    sys.stderr.flush()
    log_text = Path(args.weights_log).read_text(errors="replace")
    placement = classify(sequence, log_text)
    result["placement"] = {"device_local_lines": placement["device_local_lines"],
                           "device_local_lines_matched": placement["device_local_lines_matched"],
                           "saw_mapped_line": placement["saw_mapped_line"]}
    placed = placement["tensors"]
    vram = {n: h for n, h in placed.items() if f".banks.{VRAM_BANK}." in n}
    ram = {n: h for n, h in placed.items() if f".banks.{RAM_BANK}." in n}
    dense = {n: h for n, h in placed.items() if f".banks.{VRAM_BANK}." not in n and f".banks.{RAM_BANK}." not in n}
    result["placement"]["counts"] = {
        "vram_tensors": len(vram), "vram_in_heap0": sum(h == "heap 0" for h in vram.values()),
        "ram_tensors": len(ram), "ram_out_of_heap0": sum(h != "heap 0" for h in ram.values()),
        "dense_tensors": len(dense), "dense_in_heap0": sum(h == "heap 0" for h in dense.values()),
        "ram_mapped": sum(h == "mapped" for h in ram.values()),
        "ram_by_kind": {k: sum(h == k for h in ram.values()) for k in sorted(set(ram.values()))},
    }
    result["placement"]["vram_not_in_heap0"] = sorted(n for n, h in vram.items() if h != "heap 0")[:8]
    result["placement"]["ram_in_heap0"] = sorted(n for n, h in ram.items() if h == "heap 0")[:8]
    bytes_by = dict(sequence)
    result["placement"]["vram_bytes_in_heap0"] = sum(bytes_by[n] for n, h in vram.items() if h == "heap 0")
    result["placement"]["ram_bytes_by_kind"] = {k: sum(bytes_by[n] for n, h in ram.items() if h == k)
                                                 for k in sorted(set(ram.values()))}
    peak = max(result.get("after_decode", {}).get("mx_peak_memory", 0), result.get("after_prefill", {}).get("mx_peak_memory", 0))
    rss = result.get("after_prefill", {}).get("ru_maxrss", 0)
    available = [result["meminfo_start"]["MemAvailable"]] + [
        result[stage]["meminfo"]["MemAvailable"] for stage in ("after_load", "after_decode", "after_prefill") if stage in result
    ]
    result["peak"] = {"mx_peak_memory": peak, "ru_maxrss": rss, "meminfo_min_available": min(available)}
    if args.control:
        ok = placement["device_local_lines"] == 0 and placement["saw_mapped_line"] and result.get("verdict") != "FAIL"
        result["verdict"] = "PASS" if ok else "FAIL"
        if not ok:
            result["fail_reason"] = "control arm placed weight in a device-local heap"
    else:
        counts = result["placement"]["counts"]
        ok = (result.get("verdict") != "FAIL" and counts["vram_tensors"] > 0
              and counts["vram_in_heap0"] == counts["vram_tensors"]
              and counts["ram_out_of_heap0"] == counts["ram_tensors"]
              and counts["dense_in_heap0"] == counts["dense_tensors"]
              and placement["device_local_lines"] == placement["device_local_lines_matched"])
        if ok and args.max_peak_bytes and rss > args.max_peak_bytes:
            ok = False
            result["fail_reason"] = f"ru_maxrss {rss} exceeds {args.max_peak_bytes}"
        result["verdict"] = "PASS" if ok else "FAIL"
        if not ok and "fail_reason" not in result:
            result["fail_reason"] = "placement counts differ from the plan"
    Path(args.out).write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({"verdict": result["verdict"], "placement": result["placement"]["counts"],
                      "load_seconds": result.get("load_seconds"), "decode": result.get("decode", {}).get("tok_s"),
                      "prefill_tok_s": result.get("prefill", {}).get("tok_s"), "peak": result["peak"]}))
    return 0 if result["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
