#!/usr/bin/env python3
"""Matched ABBA timing of the MLX-LM server's top-one decode response fields.

Both arms are applied to the same pristine mlx-lm 0.32.0 wheel source and call
its packaged formatter with already-evaluated rows and a token lookup stub.
This measures logprob response metadata, not a GPU kernel or end-to-end decode.
Run with ``python -m scripts.bench_server_top_logprob --base <ref> --output ...``.
"""

import argparse
import ast
import base64
import hashlib
import json
import platform
import statistics
import subprocess
import tempfile
import time
from importlib.metadata import distribution
from pathlib import Path

from scripts.mlx_provenance import native_provenance, provenance_line

ROOT = Path(__file__).resolve().parents[1]
SERVER = "mlx_lm/server.py"
VERSION = "0.32.0"
PATCH = "patches/mlx-lm-0.32/mlx-lm-server-skip-logprob-read.patch"


def wheel_source():
    wheel = distribution("mlx-lm")
    if wheel.version != VERSION:
        raise RuntimeError(f"expected mlx-lm {VERSION}, got {wheel.version}")
    file = next(f for f in wheel.files if str(f) == SERVER)
    source = file.locate().read_bytes()
    file_hash = base64.urlsafe_b64encode(hashlib.sha256(source).digest()).decode().rstrip("=")
    if file.hash is None or file.hash.mode != "sha256" or file_hash != file.hash.value:
        raise RuntimeError("expected the pristine server.py from the installed wheel")
    return source


def apply_patch(source, patch):
    with tempfile.TemporaryDirectory(prefix="top-logprob-abba-") as tmp:
        path = Path(tmp) / SERVER
        path.parent.mkdir()
        path.write_bytes(source)
        subprocess.run(["patch", "--batch", "--fuzz=0", "-p1"], input=patch,
                       cwd=tmp, check=True, capture_output=True)
        return path.read_bytes()


def load_formatter(source, mx, np):
    tree = ast.parse(source, filename=SERVER)
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                and n.name == "_format_top_logprobs")
    ns = {"mx": mx, "np": np, "Tuple": tuple, "Dict": dict, "Any": object}
    # Run the committed function without importing the network server.
    exec(compile(ast.Module(body=[node], type_ignores=[]), SERVER, "exec"), ns)  # noqa: S102
    return ns[node.name]


class Tokens:
    def __init__(self, vocab):
        self.labels = tuple(f"token{i}" for i in range(vocab))

    def convert_ids_to_tokens(self, ids):
        return [self.labels[i] for i in ids]


def bench_case(mx, old, new, vocab, dtype, tied, cycles, reps):
    mx.random.seed(2917)
    inputs = []
    ids = mx.arange(vocab)
    for i in range(8):
        # The sampled id need not be the most likely id. Give each row a
        # unique peak (or a controlled tie), including near the vocab tail.
        row = -mx.random.uniform(2.0, 16.0, (vocab,)).astype(dtype)
        row = mx.where(ids == vocab - 3 - i, -0.75, row)
        if tied:
            row = mx.where(ids == 7 + i, -0.75, row)
        inputs.append((row, 67 + i))
    mx.eval([row for row, _ in inputs])
    tokenizer = Tokens(vocab)

    def emit(formatter, case):
        row, sample = case
        return row[sample].item(), formatter(row, 1, tokenizer)

    expected = [emit(old, case) for case in inputs]
    if [emit(new, case) for case in inputs] != expected:
        raise RuntimeError("server logprob fields differ")

    def leg(arm):
        start = time.perf_counter_ns()
        for i in range(reps):
            emit(arm, inputs[i % len(inputs)])
        return (time.perf_counter_ns() - start) / (1000 * reps)

    order = (old, new, new, old)
    for arm in order:
        leg(arm)
    abba = []
    for _ in range(cycles):
        a1, b1, b2, a2 = (leg(arm) for arm in order)
        abba.append({"baseline_us": [a1, a2], "candidate_us": [b1, b2]})
    if [emit(new, case) for case in inputs] != expected:
        raise RuntimeError("server logprob fields differ after timing")
    return {
        "vocab": vocab, "dtype": str(dtype), "tied_control": tied, "response_parity": True,
        "baseline_median_us": statistics.median(v for r in abba for v in r["baseline_us"]),
        "candidate_median_us": statistics.median(v for r in abba for v in r["candidate_us"]),
        "paired_median_speedup": statistics.median(
            sum(r["baseline_us"]) / sum(r["candidate_us"]) for r in abba
        ),
        "abba": abba,
    }


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cycles", type=int, default=7)
    parser.add_argument("--reps", type=int, default=48)
    args = parser.parse_args()
    if min(args.cycles, args.reps) < 1:
        parser.error("cycles and reps must be positive")

    import mlx.core as mx
    import numpy as np

    mx.set_default_device(mx.cpu)
    runtime = native_provenance(upstream_cpu=True)
    print(provenance_line(runtime), flush=True)
    if runtime["verified"] != "match":
        raise RuntimeError("expected verified upstream MLX Linux CPU wheels")
    baseline = git("rev-parse", f"{args.base}^{{commit}}").decode().strip()
    candidate = git("rev-parse", "HEAD").decode().strip()
    source = wheel_source()
    a, b = [apply_patch(source, git("show", f"{ref}:{PATCH}")) for ref in (baseline, candidate)]
    if a == b:
        raise RuntimeError("the committed baseline and candidate are identical")
    old, new = (load_formatter(text, mx, np) for text in (a, b))
    cpu = next((s.split(":", 1)[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
                if s.startswith("model name")), platform.machine())
    result = {
        "benchmark": "mlxlm-server-top-one-logprob",
        "scope": "sampled token logprob plus top-one metadata for a ready decode row",
        "mlx_lm": VERSION, "numpy": np.__version__, "device": "CPU", "cpu": cpu,
        "baseline_commit": baseline, "candidate_commit": candidate,
        "wheel_server_sha256": hashlib.sha256(source).hexdigest(),
        "baseline_applied_sha256": hashlib.sha256(a).hexdigest(),
        "candidate_applied_sha256": hashlib.sha256(b).hexdigest(),
        "runtime": runtime, "cycles": args.cycles, "iterations_per_leg": args.reps,
        "cases": [],
    }
    for vocab, dtype, tied in (
        (32_768, mx.float32, False), (131_072, mx.bfloat16, False),
        (151_936, mx.float16, False), (248_320, mx.float32, False),
        (131_072, mx.float32, True),
    ):
        row = bench_case(mx, old, new, vocab, dtype, tied, args.cycles, args.reps)
        result["cases"].append(row)
        print(f"{vocab} {dtype} tied={tied}: {row['baseline_median_us']:.1f} -> "
              f"{row['candidate_median_us']:.1f} us; {row['paired_median_speedup']:.2f}x ABBA",
              flush=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
