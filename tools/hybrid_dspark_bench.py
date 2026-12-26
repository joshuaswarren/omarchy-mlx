# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Hybrid DSpark decode: parity, acceptance and speed against plain greedy decode.

Every prompt runs plain, DSpark, DSpark, plain. Parity means both arms emit the same token ids.
The acceptance length is tokens per verification round, the target's own token included, over all
rounds (the figure DSpark model cards publish). Acceptance also comes per drafted token and per
block position. Times cover decode only, after the prompt. Exits 1 when any prompt loses parity.

Usage:
    python3 tools/hybrid_dspark_bench.py --model Qwen/Qwen3.5-0.8B --drafter path/to/drafter \
        --prompt "Write a binary search in Python." --max-new 128 --out receipt.json
"""

import argparse
import json
import sys
import time
from pathlib import Path

import mlx.core as mx

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import mlx_provenance  # noqa: E402

from omarchy_mlx.hybrid_dspark import (  # noqa: E402
    FULL_ATTENTION_TAPS,
    MAX_DRAFT,
    decode,
    full_attention_layers,
    load_drafter,
)
from omarchy_mlx.solospec import _split, stop_ids  # noqa: E402


def plain(model, prompt, max_new, stops, prefill_step=512):
    """(token ids, decode seconds) of one-token greedy decode."""
    from mlx_lm.models.cache import make_prompt_cache

    cache = make_prompt_cache(model)
    for start in range(0, len(prompt) - 1, prefill_step):
        model(mx.array([prompt[start : min(start + prefill_step, len(prompt) - 1)]]), cache=cache)
        mx.eval([c.state for c in cache])
    token = mx.argmax(model(mx.array([prompt[-1:]]), cache=cache)[0, -1]).item()
    tokens, began = [], time.perf_counter()
    while len(tokens) < max_new and token not in stops:
        tokens.append(token)
        token = mx.argmax(model(mx.array([[token]]), cache=cache)[0, -1]).item()
    return tokens, time.perf_counter() - began


def acceptance(rounds):
    """Acceptance over verification rounds, each a (drafted, accepted) pair."""
    drafted = sum(d for d, _ in rounds)
    by_position = []
    for i in range(max((d for d, _ in rounds), default=0)):
        reached = [a > i for d, a in rounds if d > i]
        by_position.append(round(sum(reached) / len(reached), 3))
    return {
        "rounds": len(rounds),
        "acceptance_length": round(sum(a + 1 for _, a in rounds) / max(1, len(rounds)), 3),
        "accepted_per_drafted": round(sum(a for _, a in rounds) / max(1, drafted), 3),
        "accepted_by_position": by_position,
        "rounds_rolled_back": sum(a < d for d, a in rounds),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--drafter", required=True, help="directory with config.json and model.safetensors")
    p.add_argument("--prompt", action="append", required=True)
    p.add_argument("--max-new", type=int, default=128)
    p.add_argument("--max-draft", type=int, default=MAX_DRAFT)
    p.add_argument("--confidence", type=float, default=0.0,
                   help="end a block before the first token predicted to be accepted less often than this")
    p.add_argument("--no-think", action="store_true", help="render the chat template with thinking off")
    p.add_argument("--float32", action="store_true", help="run the target in float32")
    p.add_argument("--out")
    args = p.parse_args()

    from mlx_lm import load

    model, tokenizer = load(args.model)
    if args.float32:
        model.set_dtype(mx.float32)
    drafter = load_drafter(args.drafter, model)
    stops = stop_ids(model, tokenizer)
    taps = drafter.args.target_layer_ids
    full = full_attention_layers(_split(model)[1])
    build = mlx_provenance.installed_provenance()
    if build["verified"] == "no-metadata":  # stock MLX, not the mlx-omarchy wheel
        build = mlx_provenance.native_provenance(upstream_cpu=sys.platform == "linux")
    provenance = mlx_provenance.provenance_line(build)
    print(provenance)
    report = {
        "provenance": provenance, "device": str(mx.default_device()), "model": args.model,
        "drafter": args.drafter, "target_layer_ids": taps, "full_attention_layers": full,
        "taps_last_full_attention_layers": taps == full[-FULL_ATTENTION_TAPS:],
        "max_draft": args.max_draft, "confidence": args.confidence, "float32": args.float32, "runs": [],
    }

    every_round = []
    template = {"enable_thinking": False} if args.no_think else {}
    for prompt in args.prompt:
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, **template
        )
        ids = tokenizer.encode(text, add_special_tokens=False)
        seconds, outputs = {"plain": 0.0, "dspark": 0.0}, []
        for arm in ("plain", "dspark", "dspark", "plain"):
            if arm == "plain":
                tokens, took = plain(model, ids, args.max_new, stops)
            else:
                got = decode(model, ids, drafter, args.max_new, stops, confidence=args.confidence,
                             max_draft=args.max_draft)
                tokens, took = got.tokens, got.decode_s
            seconds[arm] += took
            outputs.append(tokens)
        rounds = [(len(r.proposal) - 1, r.accepted) for r in got.rounds]
        every_round += rounds
        want = outputs[0]
        differs = [next((i for i, (a, b) in enumerate(zip(want, o)) if a != b), min(len(want), len(o)))
                   for o in outputs[1:] if o != want]
        run = {
            "prompt": prompt[:64], "prompt_tokens": len(ids), "tokens": len(want), "parity": not differs,
            "first_difference": min(differs, default=None),
            "plain_tok_s": round(2 * len(want) / seconds["plain"], 2),
            "dspark_tok_s": round(2 * len(got.tokens) / seconds["dspark"], 2),
            **acceptance(rounds),
        }
        report["runs"].append(run)
        print(json.dumps(run, indent=2), flush=True)
    report["all_prompts"] = acceptance(every_round)
    report["parity"] = all(r["parity"] for r in report["runs"])
    print(json.dumps({k: v for k, v in report.items() if k != "runs"}, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
    return 0 if report["parity"] else 1


if __name__ == "__main__":
    sys.exit(main())
