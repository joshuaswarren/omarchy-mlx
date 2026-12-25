#!/usr/bin/env python3
"""One leg: load the model, prefill an N-token prompt, greedy-decode, print one JSON line.

Fields: arm (MLX_OMARCHY_BATCH_WORK as set, or "unset"), prefill_tok_s, decode_tok_s, ids_sha256_16, wheel.
"""
import argparse
import hashlib
import json
import os

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--n", type=int, default=512)
ap.add_argument("--tokens", type=int, default=64)
args = ap.parse_args()

import mlx.core as mx  # noqa: E402
from mlx_lm import load  # noqa: E402
from mlx_lm.generate import stream_generate  # noqa: E402
from mlx_lm.sample_utils import make_sampler  # noqa: E402

model, tok = load(args.model)
text = "The history of the printing press spans centuries of invention, trade and politics. " * 200
ids = tok.encode(text)
prompt = ids[: args.n]
sampler = make_sampler(temp=0.0)


def run(p, n):
    out, last = [], None
    for resp in stream_generate(model, tok, prompt=p, max_tokens=n, sampler=sampler):
        out.append(int(resp.token))
        last = resp
    return out, last


run(prompt[:64], 4)  # warm kernels, untimed
out, last = run(prompt, args.tokens)
mx.eval()
print(json.dumps({
    "arm": os.environ.get("MLX_OMARCHY_BATCH_WORK", "unset"),
    "n_prompt": args.n,
    "prefill_tok_s": round(last.prompt_tps, 3),
    "decode_tok_s": round(last.generation_tps, 3),
    "ids_sha256_16": hashlib.sha256(",".join(map(str, out)).encode()).hexdigest()[:16],
}))
