#!/usr/bin/env python3
"""wFK: why plain steps inside the gated MTP generator ran ~32 ms/token while generate_step runs ~22 ms.

Same prompt, greedy, 96 tokens after the prompt, each variant twice (A B ... order interleaved):
  gen      generate_step
  loop     the gated generator's plain loop: head.body + greedy head, async_eval of the next token, item()
  loop+cap the same with the tap capture dict passed to the body (taps list + concat kept lazy)
  loop+st  the loop under mlx_lm.generate's generation_stream instead of the default stream
  mtp-plain  mtp_generate_step (gate overlay) with every round forced to a 64-token plain stretch
ms/token is measured from the first token to the last (steady state).
"""
import sys
import time

import mlx.core as mx
import mlx_lm.models.inkling2.mtp as mtpmod
from mlx_lm.utils import load

from provenance_gate import provenance

import importlib

generate = importlib.import_module("mlx_lm.generate")
print(provenance(), flush=True)
print("mtp module", mtpmod.__file__, flush=True)
model, tok = load(sys.argv[1])
assert mtpmod.load_mtp(model, sys.argv[1]) is not None
ids = mx.array(tok.apply_chat_template([{"role": "user", "content": "Translate into French: The meeting is moved to "
                                         "Thursday at ten. Please bring the quarterly report."}],
                                       add_generation_prompt=True), dtype=mx.uint32)
N = 96
head = generate._greedy_head(model)
print("greedy head:", head is not None, flush=True)
tap_visits = set(model.mtp.args.target_layer_ids[:-1])


def gen():
    out, t0 = [], None
    for (y, _), _ in zip(generate.generate_step(ids, model, max_tokens=N), range(N)):
        if t0 is None:
            t0 = time.perf_counter()
        out.append(int(y))
    return out, (time.perf_counter() - t0) / (len(out) - 1) * 1e3


def loop(capture_on, stream, index=False):
    cache = model.make_cache()
    with mx.stream(stream):
        logits = model(ids[None], cache=cache)
        first = int(mx.argmax(logits[0, -1]).item())
        capture = {"tap_visits": tap_visits}

        def step(t):
            if capture_on:
                capture["taps"] = []
                hidden = head.body(t[None], cache=cache, capture=capture)
            else:
                hidden = head.body(t[None], cache=cache)
            tk, lp = head(hidden[:, -1, :])
            taps = None
            if capture_on:
                taps = mx.concatenate([x[:, :, None, :] for x in capture["taps"] + [capture["out"]]], axis=2)[0]
            return tk.reshape(1).astype(mx.uint32), lp, taps

        out, fed = [first], []
        cur = step(mx.array([first], mx.uint32))
        mx.async_eval(cur[0])
        t0 = None
        for i in range(N - 1):
            nxt = step(cur[0]) if i + 1 < N - 1 else None
            if nxt is not None:
                mx.async_eval(nxt[0])
            t = int(cur[0].item())
            out.append(int(mx.array([t], mx.uint32)[0]) if index else t)
            if t0 is None:
                t0 = time.perf_counter()
            fed.append(cur[2])
            if nxt is not None:
                cur = nxt
    return out, (time.perf_counter() - t0) / (len(out) - 2) * 1e3


def mtp_plain(item=False):
    real_choose, real_stretch = mtpmod._DraftLength.choose, mtpmod._DraftLength.stretch
    mtpmod._DraftLength.choose = lambda self, limit: 0
    mtpmod._DraftLength.stretch = lambda self: 64
    try:
        out, t0 = [], None
        for y, _lp, _fd in mtpmod.mtp_generate_step(ids, model, max_tokens=N):
            if t0 is None:
                t0 = time.perf_counter()
            out.append(int(y.item()) if item else int(y[0]))
        return out, (time.perf_counter() - t0) / (len(out) - 1) * 1e3
    finally:
        mtpmod._DraftLength.choose, mtpmod._DraftLength.stretch = real_choose, real_stretch


variants = {
    "gen": gen,
    "loop": lambda: loop(False, mx.default_stream(mx.default_device())),
    "loop+cap": lambda: loop(True, mx.default_stream(mx.default_device())),
    "loop+st": lambda: loop(False, generate.generation_stream),
    "loop+idx": lambda: loop(False, mx.default_stream(mx.default_device()), index=True),
    "mtp-plain": mtp_plain,
    "mtp-item": lambda: mtp_plain(item=True),
}
ref = None
for rep in range(2):
    for name, fn in (variants.items() if rep == 0 else reversed(list(variants.items()))):
        toks, ms = fn()
        if ref is None:
            ref = toks
        print(f"rep {rep} {name:10s} {ms:7.3f} ms/token  ids {'same' if toks[:len(ref)] == ref[:len(toks)] else 'DIFFER'}",
              flush=True)
        mx.clear_cache()
