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

--smoke-95b uses a materialized checkpoint's placement_plan.json, with
activations and mapped weights in host RAM. Only the logged device-local
weight allocations consume MLX VRAM on this route. The smoke requires both
banks, a sparse model of at least 95B parameters larger than VRAM, 128 new
tokens, and peak RSS plus those VRAM allocations strictly below MemTotal.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import resource
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from omarchy_mlx.moe_expert_placement import RAM_BANK, VRAM_BANK, checkpoint_tensors, placement_env  # noqa: E402

_SMOKE_TOKENS = 128

_LINE = re.compile(
    r"\[omarchy-weights\] placement=(device-local|mapped|staging)(?: heap=(\d+) bytes=(\d+) mapped=(\d))?"
)


def load_sequence(directory: Path) -> list[tuple[str, int]]:
    """(tensor name, aligned bytes) in the order the patched loader reads them."""
    return [(name, (tensor.nbytes + 3) & ~3)
            for name, tensor in checkpoint_tensors(directory).items() if tensor.nbytes]


def classify(sequence: list[tuple[str, int]], log_text: str) -> dict:
    """Map tensor name -> 'heap N' or 'mapped' from the weight log."""
    local: list[tuple[int, int]] = []
    saw_mapped = False
    local_after_mapped = False
    for line in log_text.splitlines():
        match = _LINE.search(line)
        if not match:
            continue
        kind, heap, nbytes, mapped = match.groups()
        if kind == "device-local" and mapped == "0":
            local_after_mapped |= saw_mapped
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
            "saw_mapped_line": saw_mapped, "local_after_mapped": local_after_mapped,
            "device_local_bytes": sum(size for _, size in local)}


def _model_failure(result: dict) -> str | None:
    if result["device_info"].get("simulated"):
        return "a simulated device cannot qualify"
    if result["parameters"] < 95_000_000_000:
        return "the loaded model has fewer than 95B parameters"
    if not 0 < result["experts_per_token"] < result["experts"]:
        return "the model must route to a sparse subset of experts"
    heap = result["device_info"]["device_local_memory"]
    if not 0 < heap < result["checkpoint_bytes"]:
        return "the checkpoint must exceed device-local memory"
    if result["device_info"]["total_memory"] <= heap:
        return "mapped allocations need a larger, separate host-visible heap"
    return None


def _smoke_failure(result: dict) -> str | None:
    placement = result["placement"]
    counts = placement["counts"]
    if not placement["saw_mapped_line"] or placement["local_after_mapped"]:
        return "expected device-local allocations followed by mapped allocations"
    if not counts["ram_tensors"] or counts["ram_mapped"] != counts["ram_tensors"]:
        return "cold experts must occupy mapped RAM"
    if "after_decode" not in result or "after_prefill" not in result:
        return "incomplete decode or prefill"
    if result["decode"]["tokens"] != _SMOKE_TOKENS:
        return "decode did not produce 128 tokens"
    if result["decode"]["vk_compute_dispatches"] < _SMOKE_TOKENS:
        return "insufficient Vulkan dispatches during decode"
    peak = result["peak"]
    if not 0 < peak["vram_bytes"] <= result["device_info"]["device_local_memory"] or peak["ru_maxrss"] <= 0:
        return "invalid peak RSS or VRAM allocation total"
    if peak["rss_plus_vram_bytes"] >= result["meminfo_start"]["MemTotal"]:
        return "peak RSS plus VRAM must be strictly below host MemTotal"
    return None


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


def _decode_ids(model, prompt, count: int) -> list[int]:
    import mlx.core as mx
    from mlx_lm.generate import generate_step

    tokens = []
    for step in generate_step(mx.array(prompt), model, max_tokens=count):
        token = step[0] if isinstance(step, tuple) else step
        tokens.append(int(token.item()) if hasattr(token, "item") else int(token))
    mx.synchronize()
    return tokens


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint")
    parser.add_argument("--weights-log", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--decode", type=int)
    parser.add_argument("--smoke-95b", action="store_true", help="require a 95B sparse checkpoint and 128 tokens")
    parser.add_argument("--prefill", type=int, default=512)
    parser.add_argument("--control", action="store_true", help="expect no device-local weight (env unset)")
    parser.add_argument("--max-peak-bytes", type=int, default=0, help="FAIL when peak exceeds this (0: no limit)")
    args = parser.parse_args(argv)

    if args.decode is None:
        args.decode = _SMOKE_TOKENS if args.smoke_95b else 32
    checkpoint = Path(args.checkpoint).resolve()
    plan_path = checkpoint / "placement_plan.json"
    if not plan_path.exists():
        plan_path = checkpoint / "plan.json"
    plan = json.loads(plan_path.read_text()) if plan_path.exists() else None
    if args.smoke_95b:
        if args.control or args.decode != _SMOKE_TOKENS:
            parser.error("--smoke-95b requires the placement arm and exactly 128 tokens")
        if not plan or plan_path.name != "placement_plan.json" or (checkpoint / "planted_hot_experts.json").exists():
            parser.error("--smoke-95b requires a materialized checkpoint, not a generated fixture")
        if not Path(args.weights_log).is_file() or not os.path.samefile(args.weights_log, 2) or os.fstat(2).st_size:
            parser.error("redirect stderr to a fresh --weights-log file")
        os.environ.update(placement_env(checkpoint, plan["kv_reserve_bytes"]), MLX_OMARCHY_VRAM_WEIGHTS_LOG="1")
    result: dict = {"checkpoint": str(checkpoint), "control": args.control, "smoke_95b": args.smoke_95b, "env": {
        k: os.environ.get(k) for k in ("MLX_OMARCHY_VRAM_WEIGHTS", "MLX_OMARCHY_HYBRID_OFFLOAD",
                                       "MLX_OMARCHY_HYBRID_KV_RESERVE_BYTES", "MLX_OMARCHY_VRAM_WEIGHTS_LOG",
                                       "MLX_OMARCHY_VRAM_ACTIVATIONS")}}
    if plan:
        result["plan"] = {k: plan[k] for k in ("vram_bytes", "ram_bytes", "dense_bytes", "kv_reserve_bytes",
                                                "device_local_heap_bytes", "activation_reserve_bytes")}
        result["plan"]["layers"] = len(plan["layers"])
    sequence = load_sequence(checkpoint)
    result["checkpoint_bytes"] = sum(size for _, size in sequence)
    result["meminfo_start"] = _meminfo()
    result["vulkan_heaps_start"] = _vulkan_heaps()

    if args.smoke_95b:
        from scripts.ab_dispatch_census import make_dispatch_reader
        from scripts.mlx_provenance import require_match

        result["provenance"] = require_match()
        print(result["provenance"], flush=True)
        dispatches = make_dispatch_reader()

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
                                      "unified_memory", "simulated", "max_recommended_working_set_size")}
    if args.smoke_95b:
        mx.set_default_device(mx.gpu)
    import mlx_lm
    result["mlx_lm"] = getattr(mlx_lm, "__version__", "")

    t0 = time.perf_counter()
    try:
        model, config = load_model(checkpoint, lazy=False)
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

    if args.smoke_95b:
        from mlx_lm.utils import get_total_parameters

        result["parameters"] = get_total_parameters(model)
        result["experts"] = banked[0].num_experts
        result["experts_per_token"] = config.get("text_config", config).get("num_experts_per_tok", 0)
        if failure := _model_failure(result):
            result.update(verdict="FAIL", fail_reason=failure)
            Path(args.out).write_text(json.dumps(result, indent=1) + "\n")
            return 1

    import numpy as np

    vocab = int(model.model.embed_tokens.weight.shape[0])
    rng = np.random.default_rng(0)
    prompt = rng.integers(0, vocab, size=16).tolist()
    try:
        # Decode: prefill 16 tokens then generate --decode tokens one at a time.
        if args.smoke_95b:
            before = dispatches()
        t0 = time.perf_counter()
        tokens = _decode_ids(model, prompt, args.decode)
        decode_seconds = time.perf_counter() - t0
        result["decode"] = {"tokens": len(tokens), "seconds": round(decode_seconds, 3),
                            "tok_s": round(len(tokens) / decode_seconds, 3) if decode_seconds else None,
                            "first_ids": tokens[:8]}
        if args.smoke_95b:
            result["decode"]["vk_compute_dispatches"] = dispatches() - before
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

    sys.stderr.flush()
    log_text = Path(args.weights_log).read_text(errors="replace")
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    _finish(result, sequence, log_text, rss, args.max_peak_bytes)
    Path(args.out).write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({"verdict": result["verdict"], "placement": result["placement"]["counts"],
                      "load_seconds": result.get("load_seconds"), "decode": result.get("decode", {}).get("tok_s"),
                      "prefill_tok_s": result.get("prefill", {}).get("tok_s"), "peak": result["peak"]}))
    return 0 if result["verdict"] == "PASS" else 1


def _finish(result: dict, sequence: list[tuple[str, int]], log_text: str, rss: int, max_peak_bytes: int) -> None:
    placement = classify(sequence, log_text)
    placed = placement.pop("tensors")
    result["placement"] = placement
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
    peak = max(result[stage]["mx_peak_memory"] for stage in ("after_load", "after_decode", "after_prefill")
               if stage in result)
    available = [result["meminfo_start"]["MemAvailable"]] + [
        result[stage]["meminfo"]["MemAvailable"] for stage in ("after_load", "after_decode", "after_prefill") if stage in result
    ]
    result["peak"] = {"mx_peak_memory": peak, "ru_maxrss": rss, "meminfo_min_available": min(available)}
    if result["smoke_95b"]:
        vram_bytes = placement["device_local_bytes"]
        result["peak"].update(vram_bytes=vram_bytes, rss_plus_vram_bytes=rss + vram_bytes)
    if result["control"]:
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
        if ok and result["smoke_95b"]:
            failure = _smoke_failure(result)
            if failure:
                ok = False
                result["fail_reason"] = failure
        if ok and max_peak_bytes and rss > max_peak_bytes:
            ok = False
            result["fail_reason"] = f"ru_maxrss {rss} exceeds {max_peak_bytes}"
        result["verdict"] = "PASS" if ok else "FAIL"
        if not ok and "fail_reason" not in result:
            result["fail_reason"] = "placement counts differ from the plan"


if __name__ == "__main__":
    raise SystemExit(main())
