#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Profile mixed-precision draft decode on a quiescent Linux M1 Max.

A = FP16 retrieval draft and Q4 verification on Vulkan. B = same decoder,
with the measured crossover enabled. Also time unassisted greedy decode on
both wheels. Input: local Qwen3-1.7B-4bit snapshot and a >=2048-token text
file. Use the pinned H13 compiler, a verified digest and two release wheels
with the same mlx_lm package and Vulkan driver (set VK_DRIVER_FILES).
Run under the fleet GPU and ANE locks, with the host excluded from serving.

python scripts/vulkan_ane_crossover.py --model DIR --prompt FILE \
  --gpu-python PYTHON_A --gpu-commit SHA_A --hybrid-python PYTHON_B \
  --hybrid-commit SHA_B --compiler MIL_HWXC --compiler-sha256 SHA256
"""

import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from statistics import median
from time import monotonic_ns

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "overlay/tools"
sys.path[:0] = [str(ROOT / "scripts"), str(TOOLS / "coreml"), str(TOOLS / "ane-export")]


def check_stamps(actual, expected):
    if (
        len(set(actual)) != 2
        or len(set(expected)) != 2
        or any(
            not re.fullmatch("[0-9a-f]{7,40}", stamp)
            or not re.fullmatch("[0-9a-f]{40}", commit)
            or not commit.startswith(stamp)
            for stamp, commit in zip(actual, expected, strict=True)
        )
    ):
        raise ValueError(f"expected distinct release builds {expected}, got {actual}")


def summarize(legs, commits, tokens):
    if (
        not legs
        or len(legs) % 4
        or "".join(row["arm"] for row in legs) != "ABBA" * (len(legs) // 4)
    ):
        raise ValueError("incomplete or out-of-order paired ABBA")
    stamps = [row["stamp"] for row in legs[:2]]
    check_stamps(stamps, commits)
    reference = legs[0]["greedy_ids"]
    quality = True
    shares, waits, rates, greedy_rates = [], [], [], []
    for row in legs:
        arm = row["arm"]
        if row["identity"] != legs[0]["identity"] or row["stamp"] != stamps[arm == "B"]:
            raise ValueError("ABBA workload, device, boot or build changed")
        if len(row["ids"]) != tokens + 1 or len(row["greedy_ids"]) != tokens + 1:
            raise ValueError("truncated decode")
        quality &= row["ids"] == row["greedy_ids"] == reference
        trace = row["draft_trace"]
        if (
            not trace
            or any(t["device"] not in ("vulkan", "ane") for t in trace)
            or min(
                row["vk_dispatches"],
                row["agx_jobs"],
                row["decode_ns"],
                row["greedy_ns"],
            )
            <= 0
        ):
            raise ValueError("missing draft or Vulkan measurements")
        ane = [t for t in trace if t["device"] == "ane"]
        if (
            len(ane) != row["ane_submits"]
            or row["ane_jobs"] != len(ane)
            or (arm == "A" and ane)
        ):
            raise ValueError("unexpected ANE activity or missing completion")
        if arm == "B":
            shares.append(len(ane) / len(trace))
            for t in ane:
                if (
                    min(
                        t["input_bytes"],
                        t["output_bytes"],
                        t["worker_ns"],
                        t["verify_ns"],
                    )
                    <= 0
                    or t["join_wait_ns"] < 0
                ):
                    raise ValueError("incomplete ANE profile")
                waits.append(t["join_wait_ns"])
        rates.append(tokens * 1e9 / row["decode_ns"])
        greedy_rates.append(tokens * 1e9 / row["greedy_ns"])
    pairs = [(i, i + 1) if i % 4 == 0 else (i + 1, i) for i in range(0, len(legs), 2)]
    speedup = median(rates[b] / rates[a] for a, b in pairs)
    vs_greedy = median(rates[b] / greedy_rates[a] for a, b in pairs)
    stalls = sum(t > 0 for t in waits) if waits else None
    return {
        "benchmark": "vulkan_ane_crossover",
        "decode_tps": rates,
        "greedy_tps": greedy_rates,
        "paired_speedup": speedup,
        "vs_plain_greedy": vs_greedy,
        "exact_ids": quality,
        "ane_draft_fractions": shares,
        "gpu_waits_for_ane": stalls,
        "join_wait_ns": sum(waits) if waits else None,
        "passed": quality
        and min(shares) >= 0.60
        and stalls == 0
        and min(speedup, vs_greedy) >= 1.2,
    }


def provenance():
    import mlx_provenance

    prov = mlx_provenance.installed_provenance()
    line = mlx_provenance.provenance_line(prov)
    print(line, file=sys.stderr, flush=True)
    if prov["verified"] != "match" or not prov["version_match"]:
        raise ValueError("unverified MLX wheel")
    return prov["dist_version"].partition("+")[2], line


def run_leg(args, arm):
    import mlx.core as mx
    from ab_dispatch_census import make_dispatch_reader
    from ane_resident import ResidentAneWorker
    from bench_ane_overlap import _engine_stat_paths, _read_kv
    from draft_crossover import Overlap, RetrievalDraft, decode
    from draft_projection import WIDTH, compile_projection, sha256
    from mlx_lm import load
    from mlx_lm.models import cache as cache_module
    from mlx_lm.models import qwen3
    from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache

    stamp, line = provenance()
    info = mx.device_info()
    if (
        platform.system() != "Linux"
        or mx.default_device() != mx.gpu
        or not info["device_name"].startswith("Apple M1 Max")
        or info["driver"] not in ("Borealis", "Honeykrisp")
    ):
        raise ValueError("requires M1 Max Vulkan and the H13 worker")
    config = json.loads((args.model / "config.json").read_text())
    if config["model_type"] != "qwen3" or config["quantization"]["bits"] != 4:
        raise ValueError("expected a 4-bit Qwen3 snapshot")
    model, tokenizer = load(str(args.model))
    prompt = tokenizer.encode(args.prompt.read_text())[:WIDTH]
    draft = RetrievalDraft(mx, model, prompt)
    dispatch = make_dispatch_reader()
    agx, ane = _engine_stat_paths()
    identity = {
        "boot": hashlib.sha256(
            Path("/proc/sys/kernel/random/boot_id").read_bytes()
        ).hexdigest(),
        "kernel": platform.release(),
        "device": info["device_name"],
        "driver": info["driver_info"],
        "model": {p.name: sha256(p) for p in sorted(args.model.glob("*.safetensors"))},
        "config": sha256(args.model / "config.json"),
        "quantization": config["quantization"],
        "target_code": sha256(Path(qwen3.__file__)),
        "cache_code": sha256(Path(cache_module.__file__)),
        "sdpa_tile": os.environ["MLX_OMARCHY_SDPA_G13C_BLK"],
        "prompt_ids": hashlib.sha256(json.dumps(prompt).encode()).hexdigest(),
        "projection": hashlib.sha256(draft.raw).hexdigest(),
    }
    if not identity["model"]:
        raise ValueError("no model weights")
    row = {"arm": arm, "provenance": line, "stamp": stamp, "identity": identity}

    def prefill():
        cache = make_prompt_cache(model)
        first = int(mx.argmax(model(mx.array([prompt]), cache=cache)[0, -1]).item())
        return cache, first

    def run(count, head=None, lane=None):
        start = monotonic_ns()
        cache, first = prefill()
        prefill_ns = monotonic_ns() - start
        before_gpu, before_ane = _read_kv(agx), _read_kv(ane)
        submits = worker.submissions if lane else 0
        before = dispatch()
        result = decode(
            mx, model, cache, trim_prompt_cache, prompt, first, count, head, lane
        )
        result["vk_dispatches"] = dispatch() - before
        after_gpu, after_ane = _read_kv(agx), _read_kv(ane)
        result.update(
            prefill_ns=prefill_ns,
            ane_submits=worker.submissions - submits if lane else 0,
            agx_jobs=after_gpu["jobs"] - before_gpu["jobs"],
            ane_jobs=after_ane["jobs"] - before_ane["jobs"],
            agx_busy_ns=after_gpu["busy_ns"] - before_gpu["busy_ns"],
            ane_busy_ns=after_ane["busy_ns"] - before_ane["busy_ns"],
            temperature_raw=[
                before_gpu["temperature_raw"],
                after_gpu["temperature_raw"],
            ],
        )
        return result

    with ExitStack() as stack:
        lane = None
        if arm == "B":
            scratch = Path(stack.enter_context(tempfile.TemporaryDirectory()))
            pin = next(
                s.split("=")[1]
                for s in (ROOT / "ane-compiler.lock").read_text().splitlines()
                if s.startswith("ANE_COMPILER_COMMIT=")
            )
            start = monotonic_ns()
            bundle, pins = compile_projection(
                scratch,
                draft.raw,
                args.compiler,
                args.compiler_sha256,
                pin,
                args.source_commit,
            )
            row["compile_bundle_ns"] = monotonic_ns() - start
            mlx = Path(mx.__file__).resolve().parent
            libane = mlx / "share/mlx-omarchy/parakeet-1/libane/libane-strict.so"
            binary = mlx / "bin/mlx-omarchy-ane-worker"
            row.update(
                bundle=pins,
                worker=sha256(binary),
                libane=sha256(libane),
                compiler=pin,
                compiler_sha256=args.compiler_sha256,
            )
            worker = stack.enter_context(
                ResidentAneWorker(
                    binary,
                    libane,
                    {"head": bundle},
                    scratch,
                    daemon_socket="",
                    relay_bypass=False,
                    seal_expects={"head": pins},
                    seal_libane_sha=row["libane"],
                )
            )
            lane = Overlap(
                draft, worker, stack.enter_context(ThreadPoolExecutor(max_workers=1))
            )
            cache, first = prefill()

            def verify_gpu():
                mx.eval(mx.argmax(model(mx.array([[first]]), cache=cache), axis=-1))
                if trim_prompt_cache(cache, 1) != 1:
                    raise RuntimeError("calibration KV rollback incomplete")

            row["calibration"] = lane.calibrate(draft.query(prompt), verify_gpu)
            if not row["calibration"]["use_ane"]:
                lane = None
        if args.smoke:
            return row
        run(8)
        greedy = run(args.tokens)
        run(8, draft, lane)
        row.update(run(args.tokens, draft, lane))
        row.update(greedy_ids=greedy["ids"], greedy_ns=greedy["decode_ns"])
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--prompt", required=True, type=Path)
    for side in ("gpu", "hybrid"):
        parser.add_argument(f"--{side}-python", required=True)
        parser.add_argument(f"--{side}-commit", required=True)
    parser.add_argument("--compiler", required=True, type=Path)
    parser.add_argument("--compiler-sha256", required=True)
    parser.add_argument(
        "--source-commit", help="harness SHA for staged runs outside git"
    )
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--cycles", type=int, default=1)
    parser.add_argument(
        "--smoke", action="store_true", help="projection parity and calibration only"
    )
    parser.add_argument("--child", choices=("A", "B", "stamp"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.tokens < 32 or args.cycles < 1:
        parser.error("need at least 32 tokens and one complete ABBA cycle")
    if args.child:
        print(
            json.dumps(
                provenance()[0] if args.child == "stamp" else run_leg(args, args.child)
            )
        )
        return 0
    if not args.source_commit:
        args.source_commit = subprocess.check_output(
            ["git", "-C", ROOT, "rev-parse", "HEAD"], text=True
        ).strip()
    commands = {"A": args.gpu_python, "B": args.hybrid_python}

    def child(arm, stamp=False):
        cmd = [
            commands[arm],
            __file__,
            *sys.argv[1:],
            "--source-commit",
            args.source_commit,
            "--child",
            "stamp" if stamp else arm,
        ]
        # Cached Qwen3 needs all logits for block verification. G13C changed
        # the long-context tile in f398c44c4; match reduction order on both
        # builds or even their GPU-only greedy reference IDs can diverge.
        output = subprocess.check_output(
            cmd,
            timeout=180,
            text=True,
            env=dict(
                os.environ,
                HF_HUB_OFFLINE="1",
                MLX_OMARCHY_FULL_LOGITS="1",
                MLX_OMARCHY_SDPA_G13C_BLK="4",
                MLX_DISABLE_COMPILE="1",
            ),
        )
        return json.loads(output.splitlines()[-1])

    commits = [args.gpu_commit, args.hybrid_commit]
    check_stamps([child(arm, True) for arm in "AB"], commits)
    if args.smoke:
        print(json.dumps(child("B")))
        return 0
    legs = []
    for arm in "ABBA" * args.cycles:
        legs.append(child(arm))
        if legs[-1]["identity"] != legs[0]["identity"]:
            changed = [
                k
                for k, v in legs[0]["identity"].items()
                if legs[-1]["identity"].get(k) != v
            ]
            raise ValueError(f"ABBA identity mismatch: {changed}")
    summary = summarize(legs, commits, args.tokens)
    for leg in legs:
        print(json.dumps(leg))
    print(json.dumps(dict(summary, source_commit=args.source_commit)))
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
