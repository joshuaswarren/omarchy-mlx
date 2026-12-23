#!/usr/bin/env python3
"""Find which part of the fused decode attention rounds differently in the one call cs_dbg3.py flagged.

usage: cs_dbg4.py OUT_NPZ

Replays cs_dbg3.py's check run (chat prompt, split prefill) until the first call whose
mx.fast.inkling_conv_sdpa_decode output differs from the unfused chain, saves that call's inputs and both outputs
to OUT_NPZ, and prints the heads that differ. Then it searches single-element changes of one bf16 ulp in the
unfused chain's intermediates (normed q, k, v and rel rows, and the rel-logits mask) for the one whose attention
output equals the fused output on every head, and prints each match.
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

ORIG = layers.SlidingAttention._conv_sdpa_decode
U16 = mx.uint16


def bits(a):
    return np.array(a.view(U16)).astype(np.uint16)


def from_bits(b):
    return mx.array(b.astype(np.uint16)).view(mx.bfloat16)


class Found(Exception):
    pass


def capture(model, ids, steps):
    """Run the split decode with the per-call check; return the first differing call's inputs and outputs."""
    pending = []

    def patched(self, q4, k4, v4, r4, k_state, k_weight, v_state, v_weight, cache, K, kwargs):
        out = ORIG(self, q4, k4, v4, r4, k_state, k_weight, v_state, v_weight, cache, K, kwargs)
        if out is None:
            return out
        off = cache.offset
        call = {
            "q4": q4, "q_scale": self.q_l2_clip.scale, "k4": k4, "v4": v4, "r4": r4,
            "r_scale": self.rel_l2_clip.scale, "k_state": k_state, "k_weight": k_weight, "v_state": v_state,
            "v_weight": v_weight, "past_k": cache.keys[..., :off, :], "past_v": cache.values[..., :off, :],
            "proj": self.rel_logits_proj.proj, "sinks": kwargs["sinks"].reshape(-1), "gate": kwargs["gate"],
            "out": out,
        }
        scal = {"qk_t": float(self.q_l2_clip.threshold), "rel_t": float(self.rel_l2_clip.threshold),
                "conv": 1.0 / math.sqrt(K + 1), "eps": float(self.eps), "scale": float(self.scaling),
                "window": int(self.sliding_window), "offset": int(off)}
        pending.append((call, scal))
        return out

    layers.SlidingAttention._conv_sdpa_decode = patched
    try:
        cache = make_prompt_cache(model)
        x = mx.array(ids)
        model(x[:-1][None], cache=cache)
        mx.eval([c.state for c in cache])
        y = mx.argmax(model(x[-1:][None], cache=cache)[:, -1, :], axis=-1)
        for step in range(steps):
            mx.eval(y)
            for idx, (call, scal) in enumerate(pending):
                ref = reference(call, scal)
                if not np.array_equal(bits(call["out"]), bits(ref)):
                    arrays = {k: bits(v) if v.dtype == mx.bfloat16 else np.array(v) for k, v in call.items()}
                    arrays["ref"] = bits(ref)
                    return arrays, dict(scal, step=step, call=idx)
            pending.clear()
            y = mx.argmax(model(y[None], cache=cache)[:, -1, :], axis=-1)
    finally:
        layers.SlidingAttention._conv_sdpa_decode = ORIG
    return None, None


def norm(c, s):
    return mx.fast.inkling_qkvr_conv_norm(
        c["q4"], c["q_scale"], c["k4"], c["v4"], c["r4"], c["r_scale"], c["k_state"], c["k_weight"],
        c["v_state"], c["v_weight"], s["qk_t"], s["rel_t"], s["conv"], 1.0, s["eps"])


def mask_of(rn, c, s):
    n = s["offset"] + 1
    return mx.fast.inkling_rel_logits_mask(rn.squeeze(0), c["proj"], n - 1, n, n, n, s["window"], True)


def attend(qn, kn, vn, mask, c, s):
    keys = mx.concatenate([c["past_k"], kn.transpose(0, 2, 1, 3)], axis=2)
    values = mx.concatenate([c["past_v"], vn.transpose(0, 2, 1, 3)], axis=2)
    o = mx.fast.scaled_dot_product_attention(
        qn.transpose(0, 2, 1, 3), keys, values, scale=s["scale"], mask=mask, sinks=c["sinks"])
    o = o.transpose(0, 2, 1, 3)
    return mx.fast.inkling_gated_mul(o, c["gate"].reshape(o.shape)).reshape(1, 1, -1)


def reference(c, s):
    qn, kn, vn, rn, _, _ = norm(c, s)
    return attend(qn, kn, vn, mask_of(rn, c, s), c, s)


def bump(b, i, d):
    b = b.copy()
    flat = b.reshape(-1)
    flat[i] = np.uint16(int(flat[i]) + d)
    return b


def search(arrays, s):
    c = {k: (from_bits(v) if v.dtype == np.uint16 else mx.array(v)) for k, v in arrays.items()}
    got = arrays["out"]
    qn, kn, vn, rn, _, _ = norm(c, s)
    mask = mask_of(rn, c, s)
    base = {"qn": bits(qn), "kn": bits(kn), "vn": bits(vn), "rn": bits(rn), "mask": bits(mask)}
    print("intermediate shapes", {k: list(v.shape) for k, v in base.items()}, flush=True)
    hits = []
    for name in ("mask", "rn", "qn", "kn", "vn"):
        for i in range(base[name].size):
            for d in (1, -1):
                trial = dict(base)
                trial[name] = bump(base[name], i, d)
                q, k, v = from_bits(trial["qn"]), from_bits(trial["kn"]), from_bits(trial["vn"])
                if name == "rn":
                    m = mask_of(from_bits(trial["rn"]), c, s)
                else:
                    m = from_bits(trial["mask"])
                if np.array_equal(bits(attend(q, k, v, m, c, s)), got):
                    hits.append({"part": name, "index": int(i), "ulp": d,
                                 "unravel": [int(x) for x in np.unravel_index(i, base[name].shape)]})
                    print("MATCH", json.dumps(hits[-1]), flush=True)
    return hits


def main():
    mlx_lm.utils.MODEL_REMAPPING.setdefault("inkling2_loop", "inkling2")
    model, tok = load(REPO)
    ids = prompt_ids(tok, PROMPTS["chat"])
    arrays, s = capture(model, ids, 45)
    if arrays is None:
        print("no call differs", flush=True)
        return 1
    np.savez(sys.argv[1], **arrays, scal=json.dumps(s))
    diff = (arrays["out"] != arrays["ref"]).reshape(24, 128)
    print("call", json.dumps(s), "differing elements per head", {int(h): int(n) for h, n in enumerate(diff.sum(1)) if n},
          flush=True)
    hits = search(arrays, s)
    print("hits", len(hits), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
