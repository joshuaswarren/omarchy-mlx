#!/usr/bin/env python3
"""LoopD P1 prep: row-invariance census of one Inkling-2-Mini forward, L <= 8.

Prefill one prompt, then decode 8 greedy tokens one at a time (path S, the
M = 1 decode path). For each L in 2..8, prefill again into a fresh cache and
feed the first L of those tokens as one L-row forward (path B, what a
speculative verifier runs). Every hooked module output and the final logits
of B's row i are compared bit for bit with S's step i. The first differing
output, in execution order, names the first op that is not row-invariant.
"""
import json
import sys
from pathlib import Path

import mlx.core as mx
import mlx_lm.utils
import numpy as np
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.models.inkling2 import layers as ink

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from mlx_provenance import installed_provenance, provenance_line

mlx_lm.utils.MODEL_REMAPPING.setdefault("inkling2_loop", "inkling2")

REPO = "mlx-community/Inkling-2-Mini-4bit"
PROMPT = ("Describe how a grouped quantized matrix-vector kernel for a 128-expert MoE model "
          "should lay out its scales and biases for coalesced loads on a unified-memory GPU.")
STEPS = 8

REC = None
STATE = {"visit": 0, "occ": {}}


def first_array(out):
    if isinstance(out, (tuple, list)):
        return next((o for o in out if isinstance(o, mx.array)), None)
    return out if isinstance(out, mx.array) else None


def record(name, arr):
    if REC is not None and isinstance(arr, mx.array):
        occ = STATE["occ"].get(name, 0)
        STATE["occ"][name] = occ + 1
        REC.append(((STATE["visit"], name, occ), arr))


def hook(cls_name, meth, name, visit=False, arg_names=()):
    cls = getattr(ink, cls_name, None)
    if cls is None or not hasattr(cls, meth):
        print(f"hook skipped: {cls_name}.{meth}", flush=True)
        return
    orig = getattr(cls, meth)

    def wrapped(self, *args, **kwargs):
        if visit and REC is not None:
            STATE["visit"] += 1
            STATE["occ"] = {}
        for i, arg_name in enumerate(arg_names):
            if i < len(args):
                record(f"{name}.{arg_name}", args[i])
        out = orig(self, *args, **kwargs)
        record(name, first_array(out))
        return out

    setattr(cls, meth, wrapped)


def hook_fast(fn_name):
    orig = getattr(mx.fast, fn_name, None)
    if orig is None:
        print(f"hook skipped: mx.fast.{fn_name}", flush=True)
        return

    def wrapped(*args, **kwargs):
        out = orig(*args, **kwargs)
        record(f"fast.{fn_name}", first_array(out))
        return out

    setattr(mx.fast, fn_name, wrapped)


for spec in (("DecoderLayer", "__call__", "layer", True, ("in_h",)),
             ("SlidingDecoderLayer", "_self_attention", "attn_sliding"),
             ("FullDecoderLayer", "_self_attention", "attn_full"),
             ("BlockAttentionResidual", "__call__", "depth_attn"),
             ("MessageInput", "__call__", "message_input"),
             ("MessageGate", "__call__", "message_gate", False, ("in_h", "in_m")),
             ("MessageGate", "forward_norm", "message_gate_norm", False, ("in_h", "in_m")),
             ("TopKRouter", "__call__", "router"),
             ("SparseMoeBlock", "__call__", "moe")):
    hook(*spec)
for fn in ("inkling_message_gate_pre_down", "inkling_message_gate_post",
           "inkling_message_gate_post_norm"):
    hook_fast(fn)


def forward(model, tokens, cache, record=True):
    global REC
    REC = [] if record else None
    STATE["visit"] = 0
    logits = model(mx.array(tokens)[None], cache=cache)
    rec = REC or []
    REC = None
    mx.eval(logits, *[a for _, a in rec])
    return logits, rec


def bits(arr):
    if arr.dtype == mx.bfloat16:
        return np.array(arr.view(mx.uint16))
    host = np.array(arr)
    return host.view(np.uint32) if host.dtype == np.float32 else host


def row_axis(b_shape, s_shape, rows):
    if len(b_shape) != len(s_shape):
        return None
    diff = [i for i, (b, s) in enumerate(zip(b_shape, s_shape)) if b != s]
    if len(diff) == 1 and b_shape[diff[0]] == rows and s_shape[diff[0]] == 1:
        return diff[0]
    return None


def main():
    prov = installed_provenance()
    print(provenance_line(prov), flush=True)
    if prov["verified"] != "match":
        sys.exit(f"provenance refusal: {prov.get('mismatch')}")
    model, tok = load(REPO)
    ids = tok.apply_chat_template([{"role": "user", "content": PROMPT}], add_generation_prompt=True)
    cache = make_prompt_cache(model)
    pre_logits, _ = forward(model, ids, cache, record=False)
    ref_last = bits(pre_logits[0, -1])
    tokens, s_logits, s_recs = [int(mx.argmax(pre_logits[0, -1]))], [], []
    for _ in range(STEPS):
        logits, rec = forward(model, [tokens[-1]], cache)
        s_logits.append(bits(logits[0, 0]))
        s_recs.append(dict(rec))
        tokens.append(int(mx.argmax(logits[0, 0])))
    print(f"mlx {mx.__version__} prompt {len(ids)} greedy {tokens}", flush=True)
    for rows in range(2, STEPS + 1):
        cache = make_prompt_cache(model)
        pre_b, _ = forward(model, ids, cache, record=False)
        deterministic = np.array_equal(bits(pre_b[0, -1]), ref_last)
        logits, rec = forward(model, tokens[:rows], cache)
        logit_rows = [np.array_equal(bits(logits[0, i]), s_logits[i]) for i in range(rows)]
        argmax_rows = [int(mx.argmax(logits[0, i])) == tokens[i + 1] for i in range(rows)]
        first, n_diff, n_cmp, skipped = None, 0, 0, 0
        at_first, by_module, skipped_keys = [], {}, []
        for key, arr in rec:
            ax = None
            for i in range(rows):
                s_arr = s_recs[i].get(key)
                if s_arr is None:
                    skipped += 1
                    skipped_keys.append(f"{key[0]}:{key[1]}:{key[2]}")
                    break
                ax = row_axis(arr.shape, s_arr.shape, rows) if ax is None else ax
                if ax is None:
                    skipped += 1
                    skipped_keys.append(f"{key[0]}:{key[1]}:{key[2]}:{arr.shape}/{s_arr.shape}")
                    break
                n_cmp += 1
                if not np.array_equal(bits(mx.take(arr, mx.array([i]), axis=ax)), bits(s_arr)):
                    n_diff += 1
                    by_module[key[1]] = by_module.get(key[1], 0) + 1
                    if first is None:
                        first = {"visit": key[0], "module": key[1], "occurrence": key[2], "row": i}
                    if key[0] == first["visit"]:
                        at_first.append(f"{key[1]}:{key[2]}:row{i}")
        print("ROWINV " + json.dumps({
            "L": rows, "prefill_deterministic": deterministic,
            "logit_rows_bitexact": logit_rows, "argmax_rows_match": argmax_rows,
            "outputs_compared": n_cmp, "outputs_differing": n_diff, "skipped": skipped,
            "first_difference": first, "differing_at_first_visit": at_first,
            "differing_by_module": by_module, "skipped_keys": skipped_keys[:12]}), flush=True)


if __name__ == "__main__":
    sys.exit(main())
