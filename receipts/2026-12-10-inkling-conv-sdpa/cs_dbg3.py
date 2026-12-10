#!/usr/bin/env python3
"""Per-call check of mx.fast.inkling_conv_sdpa_decode inside Inkling-2-Mini decode after a split prefill.

usage: cs_dbg3.py REF_JSONL

The chat prompt is prefilled without its last token, that token runs as a one-token step, then 45 greedy steps
follow (the path mlx-lm's generate_step takes). REF_JSONL holds the MLX_OMARCHY_INKLING_CONV_SDPA=0 arm's
synchronous chat tokens (cs_dbg.py). Three runs of the default arm:
  plain  the model as shipped
  hold   every fused call's k_state, v_state and past cache views stay referenced for two more steps
  check  every fused call is also computed as the unfused chain from the same inputs (the test's reference),
         evaluated after the step, and the bits compared
Prints per run the first token index that differs from the reference; check also prints the first calls whose
output bits differ, with the step, the call index in the step, the cache offset and the input strides.
"""
import json
import math
import sys

import mlx.core as mx
import mlx_lm.utils
import numpy as np
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.models.inkling2 import layers

sys.path.insert(0, ".")
from decode_steady import PROMPTS, REPO, prompt_ids

STEPS = 45
ORIG = layers.SlidingAttention._conv_sdpa_decode


def reference(self, q4, k4, v4, r4, k_state, k_weight, v_state, v_weight, cache, K, kwargs):
    gate, sinks = kwargs["gate"], kwargs["sinks"]
    off = cache.offset
    qn, kn, vn, rn, _, _ = mx.fast.inkling_qkvr_conv_norm(
        q4, self.q_l2_clip.scale, k4, v4, r4, self.rel_l2_clip.scale, k_state, k_weight, v_state, v_weight,
        self.q_l2_clip.threshold, self.rel_l2_clip.threshold, 1.0 / math.sqrt(K + 1), 1.0, self.eps)
    keys = mx.concatenate([cache.keys[..., :off, :], kn.transpose(0, 2, 1, 3)], axis=2)
    values = mx.concatenate([cache.values[..., :off, :], vn.transpose(0, 2, 1, 3)], axis=2)
    s = off + 1
    mask = mx.fast.inkling_rel_logits_mask(
        rn.squeeze(0), self.rel_logits_proj.proj, s - 1, s, s, s, self.sliding_window, True)
    o = mx.fast.scaled_dot_product_attention(
        qn.transpose(0, 2, 1, 3), keys, values, scale=self.scaling, mask=mask, sinks=sinks.reshape(-1))
    o = o.transpose(0, 2, 1, 3)
    return mx.fast.inkling_gated_mul(o, gate.reshape(o.shape)).reshape(1, 1, -1)


def run(model, ids, ref_tokens, mode):
    state = {"step": 0, "calls": [], "held": [], "bad": []}

    def patched(self, q4, k4, v4, r4, k_state, k_weight, v_state, v_weight, cache, K, kwargs):
        out = ORIG(self, q4, k4, v4, r4, k_state, k_weight, v_state, v_weight, cache, K, kwargs)
        if out is None or mode == "plain":
            return out
        off = cache.offset
        views = (cache.keys[..., :off, :], cache.values[..., :off, :])
        if mode == "hold":
            state["held"].append((state["step"], k_state, v_state) + views)
        else:
            ref = reference(self, q4, k4, v4, r4, k_state, k_weight, v_state, v_weight, cache, K, kwargs)
            info = {"step": state["step"], "call": len(state["calls"]), "offset": off,
                    "k_state": [list(k_state.shape), list(k_state.strides) if hasattr(k_state, "strides") else None],
                    "keys": [list(cache.keys.shape)]}
            state["calls"].append((info, out, ref))
        return out

    layers.SlidingAttention._conv_sdpa_decode = patched
    try:
        cache = make_prompt_cache(model)
        x = mx.array(ids)
        model(x[:-1][None], cache=cache)
        mx.eval([c.state for c in cache])
        toks = []
        y = mx.argmax(model(x[-1:][None], cache=cache)[:, -1, :], axis=-1)
        for step in range(STEPS):
            mx.eval(y)
            toks.append(int(y.item()))
            for info, out, ref in state["calls"]:
                a, b = np.array(out.view(mx.uint16)), np.array(ref.view(mx.uint16))
                if not np.array_equal(a, b) and len(state["bad"]) < 6:
                    state["bad"].append(dict(info, differ=int((a != b).sum())))
            state["calls"] = []
            state["held"] = [h for h in state["held"] if h[0] >= step - 1]
            state["step"] = step + 1
            y = mx.argmax(model(y[None], cache=cache)[:, -1, :], axis=-1)
        first = next((i for i, (u, v) in enumerate(zip(ref_tokens, toks)) if u != v), None)
        print(json.dumps({"mode": mode, "first_diff": first, "bad_calls": state["bad"]}), flush=True)
    finally:
        layers.SlidingAttention._conv_sdpa_decode = ORIG


def main():
    with open(sys.argv[1]) as f:
        ref = next(r["sync"] for r in map(json.loads, f) if r["prompt"] == "chat")
    mlx_lm.utils.MODEL_REMAPPING.setdefault("inkling2_loop", "inkling2")
    model, tok = load(REPO)
    ids = prompt_ids(tok, PROMPTS["chat"])
    for mode in ("plain", "hold", "check"):
        run(model, ids, ref, mode)


if __name__ == "__main__":
    main()
