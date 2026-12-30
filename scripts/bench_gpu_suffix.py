#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Matched batch-one ABBA benchmark for plain, Maya, and GPU suffix decoding.

Run from the transfer checkout, using two prepared GPU environments:

  python scripts/bench_gpu_suffix.py --model /models/snapshot --prompts prompts.jsonl \
    --a-python /base/bin/python --a-commit BASE_SHA --a-mode copy \
    --b-python /candidate/bin/python --b-commit HEAD_SHA --b-mode suffix-adaptive

Each JSONL record is {"prompt": "..."}. Put the same warmup/seed workload first;
remaining prompts are timed. Use repeat-heavy and nonrepeating manifests as
separate runs. Each arm has a fresh model and corpus per leg, verifies every
output against plain greedy on the same wheel, and the driver also compares
across arms. No token text or host addresses are included in the receipt.
"""

import argparse
import hashlib
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

MODES = ("plain", "copy", "suffix-fixed", "suffix-adaptive")


def _digest(value):
    return hashlib.sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()


def _model_digest(root):
    names = sorted(p for p in root.iterdir() if p.is_file() and (
        p.suffix in {".json", ".safetensors", ".model", ".jinja", ".tiktoken"}
    ))
    if not any(p.suffix == ".safetensors" for p in names):
        raise SystemExit("--model must name a local safetensors snapshot")
    files = []
    for file in names:
        with file.open("rb") as fin:
            files.append((file.name, hashlib.file_digest(fin, "sha256").hexdigest()))
    return _digest(files)


def _worker(a):
    import mlx.core as mx
    from mlx_lm import load, stream_generate
    from mlx_provenance import installed_provenance, provenance_line

    prov = installed_provenance()
    line = provenance_line(prov)
    print(line, file=sys.stderr, flush=True)
    stamp = (prov["dist_version"] or "").rsplit("+", 1)[-1]
    if prov["verified"] != "match" or stamp != a.expect[:7]:
        raise SystemExit(f"Expected wheel +{a.expect[:7]}, got {stamp!r}; {prov['mismatch']}")
    if not mx.is_available(mx.gpu):
        raise SystemExit("The benchmark requires a GPU; CPU is for CI parity only")
    mx.set_default_device(mx.gpu)
    model, tokenizer = load(str(a.model))
    mx.eval(model.parameters())
    records = [json.loads(line) for line in a.prompts.read_text().splitlines() if line.strip()]
    token_lists = [tokenizer.encode(r["prompt"]) for r in records]
    if len(token_lists) <= a.warmup or any(not p for p in token_lists):
        raise SystemExit("Need nonempty prompts and at least one timed request after warmup")
    inputs = [mx.array(ids, mx.uint32) for ids in token_lists]
    mx.eval(inputs)

    kwargs = {}
    if a.mode == "copy":
        kwargs["prompt_copy"] = True
    if a.mode.startswith("suffix-"):
        from mlx_lm.omarchy_suffix import SuffixCorpus

        kwargs["suffix_corpus"] = SuffixCorpus(adaptive=a.mode == "suffix-adaptive")
    samples, answers = [], []
    for i, prompt in enumerate(inputs):
        begin = time.perf_counter()
        first = None
        ids, drafted = [], 0
        for response in stream_generate(model, tokenizer, prompt, max_tokens=a.tokens, **kwargs):
            if first is None:
                first = time.perf_counter()
            ids.append(int(response.token))
            drafted += bool(response.from_draft)
        mx.synchronize()
        end = time.perf_counter()
        if i < a.warmup:
            continue
        if first is None or len(ids) < 2:
            raise SystemExit(f"Prompt {i} didn't produce a measurable decode interval")
        samples.append({
            "output_tokens": len(ids), "accepted_tokens": drafted,
            "ttft_s": first - begin, "decode_s": end - first, "request_s": end - begin,
        })
        answers.append(ids)
    # Compare after the timed leg, never warming the measured corpus with oracle data.
    if a.mode != "plain":
        for i, (prompt, expected) in enumerate(zip(inputs[a.warmup:], answers), a.warmup):
            plain = [int(r.token) for r in stream_generate(model, tokenizer, prompt, max_tokens=a.tokens)]
            if expected != plain:
                mismatch = next((j for j, (x, y) in enumerate(zip(expected, plain)) if x != y),
                                min(len(expected), len(plain)))
                raise SystemExit(f"Greedy parity failed at prompt {i}, token {mismatch}")

    out = sum(s["output_tokens"] for s in samples)
    info = mx.device_info()
    return {"provenance": line, "stamp": stamp, "mode": a.mode, "device": info.get("device_name"),
            "prompt_sha256": _digest(token_lists), "output_sha256": _digest(answers),
            "decode_tps": (out - len(samples)) / sum(s["decode_s"] for s in samples),
            "request_tps": out / sum(s["request_s"] for s in samples),
            "peak_bytes": mx.get_peak_memory(), "samples": samples}


def _run(a):
    arms = {"A": (a.a_python, a.a_commit, a.a_mode), "B": (a.b_python, a.b_commit, a.b_mode)}
    if any(not re.fullmatch(r"[0-9a-f]{40}", arm[1] or "") or not arm[0] for arm in arms.values()):
        raise SystemExit("Both interpreters and full lowercase 40-character source commits are required")
    if a.a_commit[:7] == a.b_commit[:7]:
        raise SystemExit("A and B must use distinct stamped builds")
    model_digest = _model_digest(a.model)
    manifest_digest = hashlib.sha256(a.prompts.read_bytes()).hexdigest()
    env = dict(os.environ, MLX_OMARCHY_SDPA_SPLIT_ROWS="1")
    env.pop("MLX_OMARCHY_PROMPT_LOOKUP", None)
    # Don't let an inherited path shadow the two installed distributions.
    env.pop("PYTHONPATH", None)
    legs = []
    for tag in "ABBA" * a.reps:
        py, commit, mode = arms[tag]
        result = subprocess.run(
            [str(py), str(Path(__file__).resolve()), "--worker", "--expect", commit,
             "--mode", mode, "--model", str(a.model), "--prompts", str(a.prompts),
             "--tokens", str(a.tokens), "--warmup", str(a.warmup)],
            env=env, capture_output=True, text=True, timeout=a.leg_timeout, check=False,
        )
        if result.returncode:
            raise SystemExit(f"Arm {tag} failed:\n{result.stderr[-2000:]}")
        leg = json.loads(result.stdout.splitlines()[-1])
        if leg["stamp"] != commit[:7]:
            raise SystemExit(f"Arm {tag} did not report the requested source stamp")
        if legs and any(leg[key] != legs[0][key] for key in ("device", "prompt_sha256", "output_sha256")):
            raise SystemExit("Cross-leg device, tokenized inputs, or greedy outputs changed")
        print(f"{tag}: {leg['provenance']}", file=sys.stderr, flush=True)
        legs.append(dict(leg, arm=tag))
    if model_digest != _model_digest(a.model) or manifest_digest != hashlib.sha256(a.prompts.read_bytes()).hexdigest():
        raise SystemExit("Model or prompt manifest changed during measurement")

    def paired(key):
        ratios = []
        for first, second in zip(legs[::2], legs[1::2]):
            base, candidate = (first, second) if first["arm"] == "A" else (second, first)
            ratios.append(candidate[key] / base[key])
        return ratios

    decode, request = paired("decode_tps"), paired("request_tps")
    return {"model_sha256": model_digest, "manifest_sha256": manifest_digest,
            "a_commit": a.a_commit, "b_commit": a.b_commit, "concurrency": 1,
            "warmup_requests": a.warmup, "max_new_tokens": a.tokens,
            "paired_decode_speedups": decode, "median_decode_speedup": statistics.median(decode),
            "paired_request_speedups": request, "median_request_speedup": statistics.median(request),
            "legs": legs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--reps", type=int, default=2)
    parser.add_argument("--leg-timeout", type=int, default=1800)
    for arm in ("a", "b"):
        parser.add_argument(f"--{arm}-python", type=Path)
        parser.add_argument(f"--{arm}-commit")
        parser.add_argument(f"--{arm}-mode", choices=MODES, default="copy" if arm == "a" else "suffix-adaptive")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--expect", help=argparse.SUPPRESS)
    parser.add_argument("--mode", choices=MODES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.tokens < 2 or args.warmup < 1 or not 1 <= args.reps <= 20 or args.leg_timeout < 1:
        parser.error("require tokens >= 2, warmup >= 1, 1 <= reps <= 20 and positive leg timeout")
    print(json.dumps(_worker(args) if args.worker else _run(args), allow_nan=False))


if __name__ == "__main__":
    main()
