#!/usr/bin/env python3
"""Find where MLX_OMARCHY_INKLING_DEPTH_HOIST=1 changes bits.

Part 1 (ops): depth_attention and depth_attention_norm over N in {1, 5, 33}, Q in {1, 3, 4}, K in 1..12, and norm
weights (D,) bf16, (Q, D) bf16 and (D,) f32; prints only the cases whose output bits differ, then a count.
Part 2 (model): Inkling-2-Mini on the chat prompt, prefill logits and 24 greedy decode steps with the variable unset
and set (fresh caches each), prints the first step whose logits bits differ.
"""
import json
import os
import sys

import mlx.core as mx
import numpy as np

D = 2304
FLAG = "MLX_OMARCHY_INKLING_DEPTH_HOIST"
REPO = "mlx-community/Inkling-2-Mini-4bit"
CHAT = "Explain why a looped transformer can reuse its core layers on every pass."


def setflag(on):
    if on:
        os.environ[FLAG] = "1"
    else:
        os.environ.pop(FLAG, None)


def bits(a):
    view = mx.uint16 if a.dtype == mx.bfloat16 else mx.int32
    return np.array(a.view(view)).astype(np.int64).ravel()


def ops():
    rng = np.random.default_rng(11)
    bad = 0
    total = 0
    for N in (1, 5, 33):
        for Q in (1, 3, 4):
            for K in range(1, 13):
                blocks = mx.array(rng.standard_normal((K, N, D)).astype(np.float32) * 3.0)
                partial = mx.array(rng.standard_normal((N, D)).astype(np.float32) * 3.0)
                queries = mx.array(rng.standard_normal((Q, D)).astype(np.float32) * 0.02)
                weights = {
                    "bf16(D)": mx.array(rng.standard_normal((D,)).astype(np.float32)).astype(mx.bfloat16),
                    "bf16(Q,D)": mx.array(rng.standard_normal((Q, D)).astype(np.float32)).astype(mx.bfloat16),
                    "f32(D)": mx.array(rng.standard_normal((D,)).astype(np.float32)),
                }
                cases = [("depth_attention", None)] + [("depth_attention_norm", w) for w in weights]
                for name, wkey in cases:
                    outs = []
                    for on in (False, True):
                        setflag(on)
                        if wkey is None:
                            o = mx.fast.depth_attention(blocks, partial, queries, 0.5)
                        else:
                            o = mx.fast.depth_attention_norm(blocks, partial, queries, weights[wkey], 0.5, 1e-6)
                        mx.eval(o)
                        outs.append(bits(o))
                    setflag(False)
                    total += 1
                    diff = np.abs(outs[0] - outs[1])
                    if diff.any():
                        bad += 1
                        print(f"DIFF {name} {wkey or ''} N={N} Q={Q} K={K}: {np.count_nonzero(diff)} elements, "
                              f"max {int(diff.max())} ulp", flush=True)
    print(f"ops: {bad} of {total} cases differ", flush=True)


def model():
    import mlx_lm.utils
    from mlx_lm import load
    from mlx_lm.models.cache import make_prompt_cache

    mlx_lm.utils.MODEL_REMAPPING.setdefault("inkling2_loop", "inkling2")
    m, tok = load(REPO)
    ids = tok.apply_chat_template([{"role": "user", "content": CHAT}], add_generation_prompt=True)
    runs = []
    for on in (False, True):
        setflag(on)
        cache = make_prompt_cache(m)
        logits = m(mx.array(ids)[None], cache=cache)[:, -1, :]
        mx.eval(logits)
        steps = [bits(logits)]
        toks = []
        y = mx.argmax(logits, axis=-1)
        for _ in range(24):
            toks.append(int(y.item()))
            logits = m(y[None], cache=cache)[:, -1, :]
            mx.eval(logits)
            steps.append(bits(logits))
            y = mx.argmax(logits, axis=-1)
        runs.append((steps, toks))
    setflag(False)
    (sa, ta), (sb, tb) = runs
    print(json.dumps({"tokens_off": ta, "tokens_on": tb}), flush=True)
    for i, (a, b) in enumerate(zip(sa, sb)):
        n = int(np.count_nonzero(a != b))
        label = "prefill" if i == 0 else f"decode step {i}"
        print(f"model {label}: {n} logits differ", flush=True)
        if n:
            break


if __name__ == "__main__":
    ops()
    if "--ops-only" not in sys.argv:
        model()
