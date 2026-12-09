#!/usr/bin/env python3
"""wFK: test the two causes of Inkling-2-Mini MTP greedy drift found by mtp_exact.py.

(A) prefill split: mtp_generate_step prefills the whole prompt in one forward; generate_step prefills prompt[:-1]
    and runs the last prompt token as an L = 1 step. mtpS below is mtp_generate_step with generate_step's split.
(B) verify SDPA kernel: a verify round with L >= 3 rows and k_len > 128 is outside the single-dispatch decode SDPA
    gate (k_len <= 128 or q_len <= 2 and k_len <= 256), so it runs split-ms while L = 1 decode runs single-ms.
    Run this script once with the default environment and once with MLX_OMARCHY_SDPA_SINGLE_MS=0.
Per prompt: plain (generate_step), plainP (whole-prompt prefill, L = 1 steps), mtp, mtpS. Prints one JSON line per
prompt with the first divergence and first nonzero logprob drift for plainP vs mtp and plain vs mtpS.
"""
import argparse
import json
import os

import mlx.core as mx
import mlx_lm.models.inkling2.mtp as mtpmod
from mlx_lm.generate import generate_step
from mlx_lm.utils import load

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--tokens", type=int, default=240)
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
    return toks, lps


def plain_whole(ids):
    cache = model.make_cache()
    logits = model(ids[None], cache=cache)
    toks, lps = [], []
    for _ in range(N):
        lp = norm(logits[0, -1])
        y = int(mx.argmax(lp).item())
        toks.append(y)
        lps.append(lp)
        logits = model(mx.array([[y]], mx.uint32), cache=cache)
    mx.eval(lps)
    return toks, lps


def mtp_stock(ids):
    toks, lps = [], []
    for y, lp, _ in mtpmod.mtp_generate_step(ids, model, max_tokens=N):
        toks.append(int(y[0]))
        lps.append(norm(lp.reshape(-1)))
    mx.eval(lps)
    return toks, lps


def mtp_split(ids):
    """mtp_generate_step (greedy, adaptive draft length) with generate_step's prefill split."""
    mtp = model.mtp
    tap_visits = set(mtp.args.target_layer_ids[:-1])
    draft_len = mtpmod._DraftLength(mtp.gamma)
    y = ids.astype(mx.uint32)
    model_cache = model.make_cache()
    mtp.reset()
    capture = {"tap_visits": tap_visits}

    def _run(tokens):
        capture["taps"] = []
        logits = model(tokens[None], cache=model_cache, capture=capture)
        taps = mx.concatenate([t[:, :, None, :] for t in capture["taps"] + [capture["out"]]], axis=2)[0]
        return logits, taps

    n0 = int(y.size) - 1
    _, taps = _run(y[:n0])
    mtp.observe(taps, mx.arange(n0, dtype=mx.int32), start_pos=0)
    mx.eval([c.state for c in model_cache], mtp._ctx_k, mtp._ctx_v)
    logits, taps = _run(y[n0:])
    mtp.observe(taps, n0 + mx.arange(1, dtype=mx.int32), start_pos=n0)
    toks, lps = [int(mx.argmax(logits[0, -1], axis=-1).item())], [norm(logits[0, -1])]
    anchor, anchor_pos = toks[0], int(y.size)
    mtp.stage_f_rnn(taps[-1])
    os.environ["MLX_OMARCHY_BATCH_FIRST"] = "64"
    try:
        while len(toks) < N:
            num_draft = draft_len.choose(min(N - len(toks), mtp.gamma))
            draft_arr = mtpmod._call_draft(mtp, anchor, anchor_pos, num_draft, None)
            num_draft = draft_arr.size
            mx.async_eval(draft_arr)
            verify = mx.concatenate([mx.array([anchor], mx.uint32), draft_arr])
            mtpmod._set_conv_capture(model_cache, True)
            logits, taps = _run(verify)
            mtpmod._set_conv_capture(model_cache, False)
            rows = num_draft + 1
            toks_arr = mx.argmax(logits[0, :rows], axis=-1)
            mx.eval(toks_arr, draft_arr)
            got, drafts = toks_arr.tolist(), draft_arr.tolist()
            n = 0
            while n < num_draft and got[n] == drafts[n] and len(toks) < N:
                toks.append(got[n])
                lps.append(norm(logits[0, n]))
                n += 1
            if len(toks) < N:
                toks.append(got[n])
                lps.append(norm(logits[0, n]))
            keep = n + 1
            draft_len.update(num_draft, n)
            mtpmod._rewind_kv_cache(model_cache, num_draft - n)
            mtpmod._rewind_conv_states(model_cache, keep)
            mtp.observe(taps[:keep], anchor_pos + mx.arange(keep, dtype=mx.int32), start_pos=anchor_pos)
            mtp.stage_f_rnn(taps[keep - 1])
            anchor, anchor_pos = got[n], anchor_pos + keep
            mx.eval(lps[-keep:])
    finally:
        os.environ.pop("MLX_OMARCHY_BATCH_FIRST", None)
        mtpmod._set_conv_capture(model_cache, False)
    return toks, lps


def compare(ref, run):
    rt, rl = ref
    tt, tl = run
    div = next((i for i, (x, y) in enumerate(zip(rt, tt)) if x != y), None)
    last = (div if div is not None else min(len(rt), len(tt)) - 1) + 1
    first_nz, worst = None, 0.0
    for i in range(last):
        keep = rl[i] > -10.0
        d = float(mx.max(mx.where(keep, mx.abs(rl[i] - tl[i]), 0.0)).item())
        if d > 0 and first_nz is None:
            first_nz = i
        worst = max(worst, d)
    return {"first_divergence": div, "first_nonzero_drift": first_nz, "max_drift": round(worst, 5), "compared": last}


env = {k: v for k, v in os.environ.items() if k.startswith("MLX_OMARCHY_SDPA")}
for text in a.prompt:
    ids = mx.array(tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True),
                   dtype=mx.uint32)
    p, pw, m, ms = plain(ids), plain_whole(ids), mtp_stock(ids), mtp_split(ids)
    print(json.dumps({"env": env, "prompt": text[:40], "prompt_len": int(ids.size), "tokens": N,
                      "plain_vs_plainP": compare(p, pw), "plainP_vs_mtp": compare(pw, m),
                      "plain_vs_mtp": compare(p, m), "plain_vs_mtpS": compare(p, ms)}), flush=True)
    del p, pw, m, ms
    mx.clear_cache()
