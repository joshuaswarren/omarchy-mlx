"""One prefill measurement of a cached model on the G18G: tok/s at a pinned prompt length and prefill step, the first
generated ids, and (when MLX_OMARCHY_TRACE_DISPATCH is set) sentinels around the timed prefill so the dispatch trace on
stderr can be cut to exactly that prefill. Greedy, one worker process per call, offline (never downloads)."""
import argparse
import hashlib
import json
import os
import sys
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import mlx.core as mx  # noqa: E402
from mlx_lm.generate import stream_generate  # noqa: E402
from mlx_lm.sample_utils import make_sampler  # noqa: E402
from mlx_lm.utils import load  # noqa: E402

TEXT = ("A hash table maps keys to buckets. When two keys land in the same bucket the table must resolve the "
        "collision, either by chaining entries in a list or by probing for the next free slot. ")


def prompt_ids(tok, n):
    ids = []
    while len(ids) < n:
        ids += tok.encode(TEXT)
    return ids[:n]


def prefill(model, tok, ids, step, new_tokens):
    last, got = None, []
    for r in stream_generate(model, tok, ids, max_tokens=new_tokens, sampler=make_sampler(temp=0.0),
                             prefill_step_size=step):
        last = r
        got.append(int(r.token))
    return last, got


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompt-tokens", type=int, required=True)
    ap.add_argument("--step", type=int, required=True)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--new-tokens", type=int, default=8)
    a = ap.parse_args()
    model, tok = load(a.model)
    ids = prompt_ids(tok, a.prompt_tokens)
    prefill(model, tok, ids, a.step, 1)  # warm-up: kernel compilation and cache fills
    rows = []
    for rep in range(a.reps):
        print(f"PREFILL-BEGIN model={a.model} step={a.step} n={a.prompt_tokens} rep={rep}", file=sys.stderr, flush=True)
        t0 = time.perf_counter()
        last, got = prefill(model, tok, ids, a.step, a.new_tokens)
        wall = time.perf_counter() - t0
        print(f"PREFILL-END rep={rep}", file=sys.stderr, flush=True)
        rows.append({"rep": rep, "prompt_tps": round(last.prompt_tps, 3), "wall_s": round(wall, 4),
                     "ids_sha16": hashlib.sha256(json.dumps(got).encode()).hexdigest()[:16]})
    print(json.dumps({"model": a.model, "step": a.step, "prompt_tokens": a.prompt_tokens,
                      "mlx": mx.__version__, "rows": rows}), flush=True)


main()
