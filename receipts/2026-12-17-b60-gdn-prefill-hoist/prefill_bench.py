#!/usr/bin/env python3
"""Prefill benchmark at an exact prompt length and an explicit chunk size.

One process = one leg. The prompt is one seed sentence repeated and cut to
exactly --n token ids (no text round trip). --step is passed to stream_generate
as prefill_step_size; --step 0 leaves it unset so the table in the mlx-lm
fence-cap patch decides (the default path). 16 greedy tokens are generated with
EOS suppressed, and their ids are hashed so chunk-size numerics are visible.

Prints one JSON line: prefill_tps (n / time to first token), ids_sha256_16,
device, step, n.

Run from a directory that has defer_tokens_guard.py importable (scripts/).
"""
import argparse
import os
import hashlib
import json
import sys
import time

SEED = ("The quick brown fox jumps over the lazy dog while a patient engineer "
        "watches the profiler trace and counts every submission. ")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--step", type=int, default=0)
    ap.add_argument("--tokens", type=int, default=16)
    ap.add_argument("--warm", type=int, default=1, help="in-process warm prefills")
    args = ap.parse_args()

    sys.path.insert(0, os.getcwd())
    import defer_tokens_guard
    defer_tokens_guard.pin_defer_tokens()
    import mlx.core as mx
    from mlx_lm.generate import stream_generate
    from mlx_lm.utils import load

    model, tokenizer = load(args.model)
    seed = tokenizer.encode(SEED, add_special_tokens=False)
    ids = (seed * (args.n // len(seed) + 1))[: args.n]
    prompt = mx.array(ids)
    tokenizer.eos_token_ids = set()
    detok = tokenizer.detokenizer
    tokenizer._detokenizer_class = lambda _: detok
    mx.random.seed(0)

    kw = {"max_tokens": args.tokens, "sampler": None}
    if args.step:
        kw["prefill_step_size"] = args.step

    def run(n_tok):
        detok.reset()
        k = dict(kw, max_tokens=n_tok)
        out, t_first = [], None
        t0 = time.monotonic_ns()
        for r in stream_generate(model, tokenizer, prompt, **k):
            if t_first is None:
                t_first = time.monotonic_ns() - t0
            out.append(int(r.token))
        return t_first, out

    for _ in range(args.warm):
        run(2)
    t_first, out = run(args.tokens)
    di = mx.metal.device_info()
    dev = str(di.get("device_name", di)) if hasattr(di, "get") else str(di)
    print(json.dumps({
        "n": args.n, "step": args.step,
        "prefill_tps": round(args.n / (t_first / 1e9), 3),
        "prefill_s": round(t_first / 1e9, 4),
        "ids_sha256_16": hashlib.sha256(json.dumps(out).encode()).hexdigest()[:16],
        "device": dev}), flush=True)
    sys.exit(0)


if __name__ == "__main__":
    main()
