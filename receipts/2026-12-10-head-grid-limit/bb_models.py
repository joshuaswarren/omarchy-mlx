#!/usr/bin/env python3
"""Prefill and decode smoke runs on the GPU: an 8192-token prefill and 16 greedy tokens per model.

usage: bb_models.py REPO...

Each model loads from the local Hugging Face cache, takes 8192 prompt token ids (a fixed ramp below the vocabulary
size) and runs mlx_lm's generate_step for 16 tokens. Prints the tokens and the wall time per model. Exit 1 when a
model run raises.
"""
import sys
import time

import mlx.core as mx
from mlx_lm import load
from mlx_lm.generate import generate_step


def run(repo):
    model, tokenizer = load(repo)
    vocab = tokenizer.vocab_size
    ids = mx.array([(1000 + 7 * i) % (vocab - 1000) + 500 for i in range(8192)], dtype=mx.uint32)
    t0 = time.perf_counter()
    tokens = [int(tok) for (tok, _), _ in zip(generate_step(ids, model), range(16))]
    mx.synchronize()
    return tokens, time.perf_counter() - t0


def main():
    bad = 0
    for repo in sys.argv[1:]:
        try:
            tokens, wall = run(repo)
            print(f"PASS {repo}: 8192-token prefill + {len(tokens)} tokens in {wall:.1f} s: {tokens}", flush=True)
        except Exception as error:  # the run report names any refusal
            bad += 1
            print(f"FAIL {repo}: {type(error).__name__}: {error}", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
