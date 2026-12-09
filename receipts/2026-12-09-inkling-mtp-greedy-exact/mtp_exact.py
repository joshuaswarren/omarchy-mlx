#!/usr/bin/env python3
"""wFK: where Inkling-2-Mini MTP greedy output leaves plain greedy decode, and why.

Per prompt, four greedy runs of N tokens keep every emitted token's logprob vector:
  plain   mlx_lm generate_step (prefill prompt[:-1], then L = 1 steps)
  plain1  the same split by hand with model() calls (control: must equal plain bit for bit)
  plainP  the whole prompt in one forward (the MTP prefill split), then L = 1 steps
  mtp     mtp_generate_step (whole-prompt prefill, then draft + verify rounds)
For each pair it prints the first token where the ids differ, both top-2 gaps there, and the per-position drift:
max |delta logprob| over the tokens the reference gives logprob > -10, up to the divergence. A drift that grows
smoothly is rounding; a step is a discrete event (an expert-routing flip, a rewind fault). Prints JSON lines.
"""
import argparse
import json

import mlx.core as mx
import mlx_lm.models.inkling2.mtp as mtpmod
from mlx_lm.generate import generate_step
from mlx_lm.utils import load

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--tokens", type=int, default=128)
ap.add_argument("--prompt", action="append", required=True)
a = ap.parse_args()

model, tok = load(a.model)
assert mtpmod.load_mtp(model, a.model) is not None
N = a.tokens


def norm(row):
    row = row.astype(mx.float32)
    return row - mx.logsumexp(row, -1, keepdims=True)


def plain(ids):
    toks, lps = [], []
    for (y, lp), _ in zip(generate_step(ids, model), range(N)):
        toks.append(int(y))
        lps.append(norm(lp.reshape(-1)))
    mx.eval(lps)
    return toks, lps, None


def stepwise(ids, split_last):
    cache = model.make_cache()
    head = ids[:-1] if split_last else ids
    logits = model(head[None], cache=cache)
    if split_last:
        mx.eval(logits)
        logits = model(ids[-1:][None], cache=cache)
    toks, lps = [], []
    for _ in range(N):
        lp = norm(logits[0, -1])
        y = int(mx.argmax(lp).item())
        toks.append(y)
        lps.append(lp)
        logits = model(mx.array([[y]], mx.uint32), cache=cache)
    mx.eval(lps)
    return toks, lps, None


def mtp_run(ids):
    toks, lps, src = [], [], []
    for y, lp, from_draft in mtpmod.mtp_generate_step(ids, model, max_tokens=N):
        toks.append(int(y[0]))
        lps.append(norm(lp.reshape(-1)))
        src.append(1 if from_draft else 0)
    mx.eval(lps)
    return toks, lps, src


def gap(lp):
    t = mx.topk(lp, 2)
    return round(abs(float(t[0].item()) - float(t[1].item())), 5)


def compare(ref, run):
    rt, rl, _ = ref
    tt, tl, src = run
    div = next((i for i, (x, y) in enumerate(zip(rt, tt)) if x != y), None)
    last = (div if div is not None else min(len(rt), len(tt)) - 1) + 1
    drift = []
    for i in range(last):
        keep = rl[i] > -10.0
        d = mx.max(mx.where(keep, mx.abs(rl[i] - tl[i]), 0.0))
        drift.append(round(float(d.item()), 5))
    out = {"first_divergence": div, "drift": drift}
    if div is not None:
        out["at_div"] = {"ref_tok": rt[div], "run_tok": tt[div], "ref_gap": gap(rl[div]), "run_gap": gap(tl[div]),
                         "ref_lp_of_run_tok": round(float(rl[div][tt[div]].item()), 5),
                         "run_lp_of_ref_tok": round(float(tl[div][rt[div]].item()), 5)}
    if src is not None:
        out["from_draft"] = "".join(str(s) for s in src[:last])
    return out


for text in a.prompt:
    ids = mx.array(tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True),
                   dtype=mx.uint32)
    runs = {"plain": plain(ids), "plain1": stepwise(ids, True), "plainP": stepwise(ids, False),
            "mtp": mtp_run(ids)}
    res = {"prompt": text[:40], "prompt_len": int(ids.size)}
    for ref, run in (("plain", "plain1"), ("plain", "plainP"), ("plain", "mtp"), ("plainP", "mtp")):
        res[f"{ref}_vs_{run}"] = compare(runs[ref], runs[run])
    print(json.dumps(res), flush=True)
    del runs
    mx.clear_cache()
