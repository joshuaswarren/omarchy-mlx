#!/usr/bin/env python3
"""Inkling-2-Mini logits bits with an environment variable unset and set, in one process.

Chat prompt: the prefill logits and 24 greedy decode steps per arm, each arm with a fresh cache. Prints the tokens of
both arms and the number of differing logits per step, up to the first step that differs; exits 1 if any differ.
"""
import json
import os
import sys

import mlx.core as mx
import mlx_lm.utils
import numpy as np
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

REPO = "mlx-community/Inkling-2-Mini-4bit"
CHAT = "Explain why a looped transformer can reuse its core layers on every pass."


def bits(a):
    view = mx.uint16 if a.dtype == mx.bfloat16 else mx.int32
    return np.array(a.view(view)).astype(np.int64).ravel()


def main():
    flag, _, value = sys.argv[1].partition("=")
    value = value or "1"
    mlx_lm.utils.MODEL_REMAPPING.setdefault("inkling2_loop", "inkling2")
    m, tok = load(REPO)
    ids = tok.apply_chat_template([{"role": "user", "content": CHAT}], add_generation_prompt=True)
    runs = []
    for on in (False, True):
        if on:
            os.environ[flag] = value
        else:
            os.environ.pop(flag, None)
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
    os.environ.pop(flag, None)
    (sa, ta), (sb, tb) = runs
    print(json.dumps({"tokens_off": ta, "tokens_on": tb}), flush=True)
    bad = 0
    for i, (a, b) in enumerate(zip(sa, sb)):
        n = int(np.count_nonzero(a != b))
        print(f"model {'prefill' if i == 0 else f'decode step {i}'}: {n} logits differ", flush=True)
        if n:
            bad += 1
            break
    return 1 if bad or ta != tb else 0


if __name__ == "__main__":
    sys.exit(main())
