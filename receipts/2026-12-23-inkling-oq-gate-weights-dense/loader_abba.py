"""Greedy decode benchmark: bench.py MODEL TOKENS RUNS. Prints one JSON line per run.

Decode time is the time between tokens after the first one. The ids digest shows that two runs
gave the same tokens; the wheel version and libmlx.so hash show which build ran.
"""
import hashlib
import importlib.metadata
import json
import os
import statistics
import sys
import time
from pathlib import Path

import mlx.core as mx
from mlx_lm import load
from mlx_lm.generate import stream_generate
from mlx_lm.sample_utils import make_sampler

path, tokens, runs = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
lib = next(Path(mx.__file__).parent.rglob("libmlx.so"))
model, tok = load(path)
prompt = tok.encode("the quick brown fox jumps over the lazy dog near the riverbank "
                    "while the morning sun rises over the hills and the birds sing " * 20)
sampler = make_sampler(temp=0.0)


def run(n):
    ids, times = [], []
    start = time.perf_counter()
    for r in stream_generate(model, tok, prompt, max_tokens=n, sampler=sampler):
        times.append(time.perf_counter())
        ids.append(int(r.token))
    gaps = [b - a for a, b in zip(times, times[1:])]
    return {"prefill_s": round(times[0] - start, 4), "tokens": len(ids), "ids": hashlib.sha256(repr(ids).encode()).hexdigest()[:16],
            "tok_s": round(len(gaps) / sum(gaps), 3), "median_ms": round(1000 * statistics.median(gaps), 3)}


run(8)
for i in range(runs):
    print(json.dumps({"run": i, "budget": os.environ.get("MLX_OMARCHY_BATCH_WORK", "table"), **run(tokens),
                      "prompt": len(prompt), "wheel": importlib.metadata.version("mlx-omarchy"),
                      "lib": hashlib.sha256(lib.read_bytes()).hexdigest()[:12]}), flush=True)
