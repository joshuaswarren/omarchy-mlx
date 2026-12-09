#!/usr/bin/env python3
"""wFK: does greedy MTP emit plain greedy decode's tokens? Inkling-2-Mini, one venv per wheel.

Per prompt: plain = mlx_lm generate_step, mtp = mtp_generate_step, N greedy tokens each. Prints one JSON line per
prompt: the first token where the ids differ (null = identical), the largest |delta logprob| over tokens plain gives
logprob > -10 up to that point (5 decimals; generate_step's bf16 logprobs and MTP's f32 logprobs are both renormalized
in f32, which leaves differences below 1e-5 on identical logits), the tokens drafted and accepted, and the per-round
draft length histogram.
"""
import argparse
import json

import mlx.core as mx
import mlx_lm.models.inkling2.mtp as mtpmod
from mlx_lm.generate import generate_step
from mlx_lm.utils import load

from provenance_gate import provenance

print(provenance(), flush=True)
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--tokens", type=int, default=240)
ap.add_argument("--prompt", action="append", required=True)
a = ap.parse_args()

model, tok = load(a.model)
assert mtpmod.load_mtp(model, a.model) is not None
N = a.tokens
sizes = []
_draft = mtpmod._call_draft


def spy(*args, **kwargs):
    out = _draft(*args, **kwargs)
    sizes.append(int(out.size))
    return out


mtpmod._call_draft = spy


def norm(row):
    row = row.reshape(-1).astype(mx.float32)
    return row - mx.logsumexp(row, -1, keepdims=True)


for text in a.prompt:
    ids = mx.array(tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True),
                   dtype=mx.uint32)
    plain, plain_lp = [], []
    for (y, lp), _ in zip(generate_step(ids, model, max_tokens=N), range(N)):
        plain.append(int(y))
        plain_lp.append(norm(lp))
    sizes.clear()
    mtp, mtp_lp, accepted = [], [], 0
    for y, lp, from_draft in mtpmod.mtp_generate_step(ids, model, max_tokens=N):
        mtp.append(int(y[0]))
        mtp_lp.append(norm(lp))
        accepted += int(from_draft)
    div = next((i for i, (x, y) in enumerate(zip(plain, mtp)) if x != y), None)
    worst = 0.0
    for i in range((div if div is not None else min(len(plain), len(mtp)) - 1) + 1):
        keep = plain_lp[i] > -10.0
        worst = max(worst, float(mx.max(mx.where(keep, mx.abs(plain_lp[i] - mtp_lp[i]), 0.0)).item()))
    print(json.dumps({"prompt": text[:40], "prompt_len": int(ids.size), "tokens": [len(plain), len(mtp)],
                      "first_divergence": div, "max_drift": round(worst, 5), "drafted": sum(sizes),
                      "accepted": accepted, "k_hist": {str(k): sizes.count(k) for k in sorted(set(sizes))}}),
          flush=True)
    mx.clear_cache()
