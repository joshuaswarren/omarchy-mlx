#!/usr/bin/env python3
"""Inkling-2-Mini greedy decode after a long single-chunk prefill.

usage: sg_e2e.py PROMPT_TOKENS PREFILL_STEP

Builds a deterministic prompt of PROMPT_TOKENS ids (a repeated chat text), prefills it in chunks of PREFILL_STEP
tokens and decodes 8 greedy tokens. Prints the provenance, then one JSON line: the token ids, or the exception the
prefill raised.
"""
import json
import sys
import time

import mlx.core as mx
import mlx_lm.utils
from mlx_lm import load
from mlx_lm.generate import generate_step

from provenance_gate import provenance

REPO = "mlx-community/Inkling-2-Mini-4bit"
TEXT = "Explain why a looped transformer can reuse its core layers on every pass, and what that costs. "


def main():
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    n, step = int(sys.argv[1]), int(sys.argv[2])
    print(provenance(), flush=True)
    mlx_lm.utils.MODEL_REMAPPING.setdefault("inkling2_loop", "inkling2")
    model, tok = load(REPO)
    unit = tok.encode(TEXT)
    ids = (unit * (n // len(unit) + 1))[:n]
    t0 = time.perf_counter()
    try:
        out = [int(t) for t, _ in generate_step(mx.array(ids), model, max_tokens=8, prefill_step_size=step)]
        result = {"prompt_tokens": n, "prefill_step": step, "tokens": out, "error": None}
    except Exception as error:
        result = {"prompt_tokens": n, "prefill_step": step, "tokens": None, "error": f"{type(error).__name__}: {error}"}
    result["seconds"] = round(time.perf_counter() - t0, 2)
    print("JSON:" + json.dumps(result), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
