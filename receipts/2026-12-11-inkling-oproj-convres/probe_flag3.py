#!/usr/bin/env python3
"""Inkling-2-Mini logits with an environment variable unset and set, in one process, along mlx-lm's prefill split.

usage: probe_flag3.py NAME[=VALUE] [STEPS]

For each decode_steady.py prompt and each arm, with a fresh cache: prefill all prompt tokens but the last, as
mlx-lm's generate_step does, then the last prompt token as a one-token step and STEPS (default 64) greedy decode
steps, each evaluated before the next is built. Every arm feeds its own greedy tokens. For every prompt prints the
number of steps whose logits bits differ and the first such step with its argmax pair. Exits 0 when every logit is
bit-equal, 3 when the bits differ but all tokens match, 4 when a token differs.
"""
import json
import os
import sys

import mlx.core as mx
import mlx_lm.utils
import numpy as np
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

sys.path.insert(0, ".")
from decode_steady import PROMPTS, REPO, prompt_ids


def bits(a):
    return np.array(a.view(mx.uint16 if a.dtype == mx.bfloat16 else mx.int32))


def run(model, ids, steps):
    cache = make_prompt_cache(model)
    model(mx.array(ids[:-1])[None], cache=cache)
    mx.eval([c.state for c in cache])
    y = mx.array(ids[-1:])
    out, toks = [], []
    for _ in range(steps + 1):
        logits = model(y[None], cache=cache)[:, -1, :]
        mx.eval(logits)
        out.append(bits(logits))
        y = mx.argmax(logits, axis=-1)
        toks.append(int(y.item()))
    return out, toks


def main():
    if len(sys.argv) not in (2, 3):
        print(__doc__)
        return 2
    flag, _, value = sys.argv[1].partition("=")
    value = value or "1"
    steps = int(sys.argv[2]) if len(sys.argv) == 3 else 64
    mlx_lm.utils.MODEL_REMAPPING.setdefault("inkling2_loop", "inkling2")
    model, tok = load(REPO)
    rc = 0
    for name, prompt in PROMPTS.items():
        ids = prompt_ids(tok, prompt)
        os.environ.pop(flag, None)
        off = run(model, ids, steps)
        os.environ[flag] = value
        on = run(model, ids, steps)
        os.environ.pop(flag, None)
        bad = [i for i, (a, b) in enumerate(zip(off[0], on[0])) if not np.array_equal(a, b)]
        first = None
        if bad:
            i = bad[0]
            first = {"step": i, "logits_differ": int(np.count_nonzero(off[0][i] != on[0][i])),
                     "argmax_off": off[1][i], "argmax_on": on[1][i]}
        print(json.dumps({"prompt": name, "flag": f"{flag}={value}", "prompt_tokens": len(ids),
                          "steps": len(off[0]), "steps_differ": len(bad), "first": first,
                          "tokens_equal": off[1] == on[1]}), flush=True)
        if off[1] != on[1]:
            rc = 4
        elif bad and rc == 0:
            rc = 3
    return rc


if __name__ == "__main__":
    sys.exit(main())
