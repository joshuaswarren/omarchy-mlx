#!/usr/bin/env python3
"""Where the #2108 build's Inkling-2-Mini logits leave main's: per decode step, every sliding-attention call
computes the mask both ways (inkling_rel_logits_mask_norm on the raw r, inkling_rel_logits_mask on the
inkling_qkvr_conv_norm r the call also receives) and compares the bits. Prints one JSON line per step with the
calls, the mismatching calls and, for the first mismatch, its shape, keys, rotation and differing elements.
Prompt and steps as probe_sbits.py (chat prompt, prefill + 24 greedy steps); run with the #2108 build.
"""
import json
import sys

import mlx.core as mx
import mlx_lm.utils
import numpy as np
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.models.inkling2 import layers

mlx_lm.utils.MODEL_REMAPPING.setdefault("inkling2_loop", "inkling2")
REPO = "mlx-community/Inkling-2-Mini-4bit"
CHAT = "Explain why a looped transformer can reuse its core layers on every pass."
state = {"step": 0, "calls": 0, "bad": 0, "first": None}
orig = layers.Attention._attention


def checked(self, query, key, value, position_bias, sinks, cache, relative_states=None, rel_raw=None):
    if rel_raw is not None and relative_states is not None:
        L = query.shape[2]
        S = key.shape[2]
        end = cache.offset if cache is not None else L
        is_rot = (L == 1) and isinstance(cache, (layers.RotatingKVCache, layers.BatchRotatingKVCache))
        rot_idx = int(cache._idx) if is_rot else 0
        args = (int(end) - L, int(end), rot_idx, S, self.sliding_window, is_rot)
        got = mx.fast.inkling_rel_logits_mask_norm(rel_raw.squeeze(0), self.rel_l2_clip.scale,
                                                   self.rel_logits_proj.proj, self.rel_l2_clip.threshold, 1.0, *args)
        ref = mx.fast.inkling_rel_logits_mask(relative_states.squeeze(0), self.rel_logits_proj.proj, *args)
        mx.eval(got, ref)
        a, b = np.array(got.view(mx.uint16)), np.array(ref.view(mx.uint16))
        state["calls"] += 1
        if not np.array_equal(a, b):
            state["bad"] += 1
            if state["first"] is None:
                idx = np.argwhere(a != b)
                state["first"] = {"step": state["step"], "L": L, "S": S, "end": int(end), "is_rot": is_rot,
                                  "rot_idx": rot_idx, "window": self.sliding_window, "differ": int(len(idx)),
                                  "first_idx": idx[:6].tolist(),
                                  "got": a[tuple(idx[:6].T)].tolist(), "ref": b[tuple(idx[:6].T)].tolist()}
                np.savez(sys.argv[1], got=a, ref=b,
                         rel_raw=np.array(rel_raw.squeeze(0).view(mx.uint16)),
                         rel_norm=np.array(relative_states.squeeze(0).view(mx.uint16)),
                         scale=np.array(self.rel_l2_clip.scale.view(mx.uint16)),
                         proj=np.array(self.rel_logits_proj.proj.view(mx.uint16)),
                         args=np.array(args, dtype=np.int64), threshold=np.float32(self.rel_l2_clip.threshold))
    return orig(self, query, key, value, position_bias, sinks, cache, relative_states=relative_states, rel_raw=rel_raw)


layers.Attention._attention = checked
m, tok = load(REPO)
ids = tok.apply_chat_template([{"role": "user", "content": CHAT}], add_generation_prompt=True)
ids = ids["input_ids"] if hasattr(ids, "keys") else ids
cache = make_prompt_cache(m)
logits = m(mx.array(ids)[None], cache=cache)[:, -1, :]
mx.eval(logits)
y = mx.argmax(logits, axis=-1)
for step in range(1, 25):
    state.update(step=step, calls=0, bad=0)
    logits = m(y[None], cache=cache)[:, -1, :]
    mx.eval(logits)
    y = mx.argmax(logits, axis=-1)
    print(json.dumps({"step": step, "token": int(y.item()), "calls": state["calls"], "bad": state["bad"]}), flush=True)
print("FIRST " + json.dumps(state["first"]))
sys.exit(0)
