#!/usr/bin/env python3
"""wFK: plain vs MTP greedy decode speed of Inkling-2-Mini over a prompt set, one venv (or mlx_lm overlay) per run.

Per prompt: plain = generate_step (greedy) and mtp = mtp_generate_step, N tokens each, after one untimed warm pass
of each. Prints one JSON line per prompt: ms/token of each, MTP rounds (draft calls), the tokens that came from
rounds and from plain steps (a round's tokens are its accepted drafts plus the next non-draft yield), the
draft-length histogram, and the first token where the ids differ. Refuses to measure unless the imported mtp.py has
the sha256 the caller expects for this leg.
"""
import argparse
import hashlib
import json
import time

import mlx.core as mx
import mlx_lm.models.inkling2.mtp as mtpmod
from mlx_lm.generate import generate_step
from mlx_lm.utils import load

from provenance_gate import provenance

print(provenance(), flush=True)

PROMPTS = {
    "code": "Write a Python function that merges two sorted lists into one sorted list, with type hints, a docstring, "
            "and three doctest examples. Return only the code.",
    "chat": "Explain in clear technical detail how Apple Silicon unified memory, SIMD group reductions, and "
            "speculative decoding with multi-token prediction work together to speed up local LLM inference.",
    "sql": "Write a SQL query that returns the ten customers with the highest total order value in 2025, with their "
           "email and order count, from tables customers(id, email) and orders(id, customer_id, total, created_at).",
    "story": "Write a short story of about 300 words about a lighthouse keeper who finds a message in a bottle.",
    "facts": "List twelve facts about the planet Mars, one per line, with a number for each.",
    "steps": "Give step-by-step instructions to replace a bicycle inner tube, for someone who has never done it.",
    "french": "Translate into French: The meeting is moved to Thursday at ten. Please bring the quarterly report and "
              "the updated budget. Lunch will be served after the presentation.",
    "compare": "Compare TCP and UDP in a table with rows for reliability, ordering, speed, header size, and typical "
               "uses, then add two sentences on when to choose each.",
}

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--tokens", type=int, default=256)
ap.add_argument("--expect-mtp-sha256", required=True, help="sha256 of the mtp.py this leg must import")
a = ap.parse_args()
N = a.tokens
got = hashlib.sha256(open(mtpmod.__file__, "rb").read()).hexdigest()
print(f"mtp module {mtpmod.__file__} sha256 {got}", flush=True)
if got != a.expect_mtp_sha256:
    raise SystemExit(f"refuse: imported mtp.py sha256 {got}, expected {a.expect_mtp_sha256}")

model, tok = load(a.model)
assert mtpmod.load_mtp(model, a.model) is not None
sizes = []
state = {"round": False}
_draft = mtpmod._call_draft


def spy(*args, **kwargs):
    out = _draft(*args, **kwargs)
    sizes.append(int(out.size))
    state["round"] = True
    return out


mtpmod._call_draft = spy


def plain(ids):
    toks = []
    t0 = None
    for (y, _), _ in zip(generate_step(ids, model, max_tokens=N), range(N)):
        if t0 is None:
            t0 = time.perf_counter()
        toks.append(int(y))
    return toks, (time.perf_counter() - t0) / (len(toks) - 1) * 1e3


def mtp(ids):
    sizes.clear()
    state["round"] = False
    toks, round_toks, plain_toks = [], 0, 0
    t0 = None
    for y, _lp, from_draft in mtpmod.mtp_generate_step(ids, model, max_tokens=N):
        if t0 is None:
            t0 = time.perf_counter()
        if from_draft:
            round_toks += 1
        elif state["round"]:
            round_toks += 1
            state["round"] = False
        else:
            plain_toks += 1
        toks.append(int(y))
    return toks, (time.perf_counter() - t0) / (len(toks) - 1) * 1e3, round_toks, plain_toks, list(sizes)


for name, text in PROMPTS.items():
    ids = mx.array(tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True),
                   dtype=mx.uint32)
    plain(ids)
    mtp(ids)
    p_toks, p_ms = plain(ids)
    m_toks, m_ms, round_toks, plain_toks, ks = mtp(ids)
    div = next((i for i, (x, y) in enumerate(zip(p_toks, m_toks)) if x != y), None)
    print(json.dumps({"prompt": name, "prompt_len": int(ids.size), "tokens": [len(p_toks), len(m_toks)],
                      "plain_ms_per_tok": round(p_ms, 3), "mtp_ms_per_tok": round(m_ms, 3),
                      "mtp_over_plain": round(m_ms / p_ms, 4), "rounds": len(ks), "round_tokens": round_toks,
                      "plain_tokens": plain_toks, "tokens_per_round": round(round_toks / max(len(ks), 1), 3),
                      "k_hist": {str(k): ks.count(k) for k in sorted(set(ks))}, "first_divergence": div}),
          flush=True)
    mx.clear_cache()
