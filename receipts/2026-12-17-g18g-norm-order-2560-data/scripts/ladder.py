"""One rung of the G18G prefill-step ladder: prefill a pinned prompt at a pinned step (or the patched default when
--step default), report prompt tok/s over reps, the allocator peak, the first token's logprobs (sha256 and a saved .npy for
a bitwise diff across rungs) and the first greedy ids. Offline (never downloads); one process per rung."""
import argparse
import hashlib
import json
import os
import sys
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import mlx.core as mx
import numpy as np
from mlx_lm.generate import stream_generate
from mlx_lm.sample_utils import make_sampler
from mlx_lm.utils import load

TEXT = ("A hash table maps keys to buckets. When two keys land in the same bucket the table must resolve the "
        "collision, either by chaining entries in a list or by probing for the next free slot. ")


def run(model, tok, ids, step, new_tokens):
    kw = {} if step is None else {"prefill_step_size": step}
    first, got, last = None, [], None
    for r in stream_generate(model, tok, ids, max_tokens=new_tokens, sampler=make_sampler(temp=0.0), **kw):
        if first is None:
            first = np.array(r.logprobs.astype(mx.float32))
        got.append(int(r.token))
        last = r
    return first, got, last


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompt-tokens", type=int, default=2048)
    ap.add_argument("--step", required=True, help="an integer, or 'default' for the patched default")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--new-tokens", type=int, default=16)
    ap.add_argument("--npy", required=True)
    a = ap.parse_args()
    step = None if a.step == "default" else int(a.step)
    g = sys.modules["mlx_lm.generate"]  # not `import mlx_lm.generate as g`: the package re-exports a function of that name
    resolved, orig = [], getattr(g, "_omarchy_prefill_step", None)  # the step generate_step actually uses; absent on unpatched mlx-lm

    def spy(*args, **kw):
        out = orig(*args, **kw)
        resolved.append(out)
        return out
    if orig is not None:
        g._omarchy_prefill_step = spy
    model, tok = load(a.model)
    ids = []
    while len(ids) < a.prompt_tokens:
        ids += tok.encode(TEXT)
    ids = ids[:a.prompt_tokens]
    run(model, tok, ids, step, 1)  # warm-up: kernel compilation and cache fills
    mx.reset_peak_memory()
    rows = []
    for rep in range(a.reps):
        t0 = time.perf_counter()
        first, got, last = run(model, tok, ids, step, a.new_tokens)
        wall = time.perf_counter() - t0
        rows.append({"rep": rep, "prompt_tps": round(last.prompt_tps, 3), "wall_s": round(wall, 3),
                     "first_logprobs_sha16": hashlib.sha256(first.tobytes()).hexdigest()[:16],
                     "ids_sha16": hashlib.sha256(json.dumps(got).encode()).hexdigest()[:16]})
    np.save(a.npy, first)
    peak = mx.get_peak_memory()
    print(json.dumps({"model": a.model, "step": a.step, "prompt_tokens": a.prompt_tokens, "mlx": mx.__version__,
                      "peak_gb": round(peak / 1e9, 3), "peak_gib": round(peak / 2**30, 3),
                      "resolved_steps": sorted(set(resolved)), "mlx_lm_path": os.path.dirname(g.__file__),
                      "rows": rows}), flush=True)


main()
