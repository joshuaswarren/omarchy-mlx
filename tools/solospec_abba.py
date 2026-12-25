# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""SoloSpec / FuseSpec decode: matched ABBA against unsteered decode on one model.

Arm A is the unsteered path (the stock model call, one committed token per forward). Arm B is
`omarchy_mlx.solospec.decode` with a NVIDIA SoloSpec PEFT adapter attached: the LoRA drafts a
masked block and the frozen base verifies it causally with the LoRA off. `--schedule` picks the
single-pass fused schedule, the two-pass sequential one, or `auto` (fused where the trunk allows
it); the receipt records the one that ran.
Parity is the SHA-256 of each arm's emitted token ids, which must match exactly.

Usage:
    python3 tools/solospec_abba.py --model /Volumes/Turbo/models/Qwen3.8-27B-MLX-4bit \
        --adapter ~/.cache/solospec/qwen38 --prompt "Write a Python function for Fibonacci." \
        --width 32 --max-new 128 --temp 0 --out receipt.json
"""

import argparse
import hashlib
import json
import time

import mlx.core as mx


def _sha_tokens(tokens):
    return hashlib.sha256(b"".join(t.to_bytes(4, "little") for t in tokens)).hexdigest()


def _encode(tokenizer, prompt):
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
    )
    return tokenizer.encode(text, add_special_tokens=False)


def _unsteered(model, prefix, max_new, sampler, stops):
    from mlx_lm.models.cache import make_prompt_cache

    cache = make_prompt_cache(model)
    logits = model(mx.array(prefix)[None], cache)[0, -1]
    out = []
    t0 = time.perf_counter()
    while len(out) < max_new:
        pending = sampler(logits)
        if pending in stops:
            return out, pending, time.perf_counter() - t0
        out.append(pending)
        logits = model(mx.array([[pending]]), cache)[0, -1]
    return out, None, time.perf_counter() - t0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--adapter", required=True)
    p.add_argument("--prompt", action="append", required=True)
    p.add_argument("--width", type=int, default=32)
    p.add_argument("--max-new", type=int, default=128)
    p.add_argument("--temp", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=41)
    p.add_argument("--mask-token", default="<|fim_pad|>")
    p.add_argument("--schedule", choices=("auto", "fused", "sequential"), default="auto")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    from mlx_lm import load

    from omarchy_mlx.solospec import SoloSpecAdapter, decode, stop_ids

    model, tokenizer = load(args.model)
    adapter = SoloSpecAdapter.load(args.adapter, mask_token=args.mask_token).attach(model)
    stops = stop_ids(model, tokenizer)

    def sampler(seed):
        if args.temp <= 0:
            return lambda row: int(mx.argmax(row))
        mx.random.seed(seed)
        return lambda row: int(mx.random.categorical(row[None] / args.temp)[0])

    report = {"model": args.model, "adapter": args.adapter, "width": args.width,
              "temp": args.temp, "runs": []}
    for i, prompt in enumerate(args.prompt):
        prefix = _encode(tokenizer, prompt)
        order = ("unsteered", "solospec") if i % 2 == 0 else ("solospec", "unsteered")
        arms = {}
        for arm in order:
            if arm == "unsteered":
                t0 = time.perf_counter()
                tokens, terminal, wall = _unsteered(model, prefix, args.max_new, sampler(args.seed), stops)
                wall = time.perf_counter() - t0
                arms[arm] = {"tokens": tokens, "terminal": terminal, "wall_s": round(wall, 3),
                             "n": len(tokens)}
            else:
                t0 = time.perf_counter()
                res = decode(model, tokenizer, mx.array(prefix, dtype=mx.int32), adapter,
                             width=args.width, max_new_tokens=args.max_new,
                             mask_token=args.mask_token, sampler=sampler(args.seed) if args.temp > 0 else None,
                             fused={"auto": None, "fused": True, "sequential": False}[args.schedule])
                wall = time.perf_counter() - t0
                arms[arm] = {"tokens": res.tokens, "terminal": res.terminal,
                             "wall_s": round(wall, 3), "n": len(res.tokens),
                             "schedule": res.schedule, "rounds": len(res.rounds),
                             "accepted_mean": round(sum(r.accepted for r in res.rounds) / max(1, len(res.rounds)), 2),
                             "tokens_per_round": round(len(res.tokens) / max(1, len(res.rounds)), 2)}
        run = {"prompt": prompt[:64], "order": order,
               "sha": {k: _sha_tokens(v["tokens"]) for k, v in arms.items()},
               "arms": {k: {kk: vv for kk, vv in v.items() if kk != "tokens"} for k, v in arms.items()}}
        run["bit_exact"] = run["sha"]["unsteered"] == run["sha"]["solospec"]
        report["runs"].append(run)
        print(json.dumps(run, indent=2))
    report["all_bit_exact"] = all(r["bit_exact"] for r in report["runs"])
    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=2)
        print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
