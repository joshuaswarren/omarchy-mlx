#!/usr/bin/env python3
"""One leg: load the model, prefill an N-token prompt with an explicit prefill_step_size, greedy-decode a few tokens.

Prints one JSON line: step, n_prompt, prefill_s, prefill_tok_s, decode_tok_s, ids_sha256_16, device.
Explicit prefill_step_size wins over the mlx-lm fence cap. In the December 17 measurement G18G was
unlisted, so step 0 resolved to 64; main at the 2026-12-31 correction lists G18G at 256.
"""
import argparse
import hashlib
import json
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--n", type=int, required=True)
ap.add_argument("--step", type=int, required=True)
ap.add_argument("--tokens", type=int, default=16)
ap.add_argument("--warm", action="store_true", help="run one untimed short prefill first")
args = ap.parse_args()

import mlx.core as mx  # noqa: E402
from mlx_lm import load  # noqa: E402
from mlx_lm.generate import stream_generate  # noqa: E402
from mlx_lm.sample_utils import make_sampler  # noqa: E402

model, tok = load(args.model)
text = ("The history of the printing press spans centuries of invention, trade and politics. " * 200)
ids = tok.encode(text)
if len(ids) < args.n:
    ids = (ids * (args.n // len(ids) + 1))
prompt = ids[: args.n]
sampler = make_sampler(temp=0.0)


def run(prompt_ids, step, max_tokens):
    out = []
    last = None
    kw = {} if step == 0 else {"prefill_step_size": step}   # step 0 = the patched default for this device
    for resp in stream_generate(model, tok, prompt=prompt_ids, max_tokens=max_tokens, sampler=sampler, **kw):
        out.append(int(resp.token))
        last = resp
    return out, last


if args.warm:
    run(prompt[:64], 64, 2)
t0 = time.perf_counter()
out, last = run(prompt, args.step, args.tokens)
wall = time.perf_counter() - t0
mx.eval()
info = {}
try:
    info = dict(mx.device_info())
except Exception:  # noqa: BLE001
    pass
print(json.dumps({
    "step": args.step, "n_prompt": args.n,
    "prefill_tok_s": round(last.prompt_tps, 3), "prefill_s": round(args.n / last.prompt_tps, 4),
    "decode_tok_s": round(last.generation_tps, 3),
    "ids_sha256_16": hashlib.sha256(json.dumps(out).encode()).hexdigest()[:16],
    "n_out": len(out), "wall_s": round(wall, 3), "device": str(info.get("device_name", "?")),
}))
sys.stdout.flush()
