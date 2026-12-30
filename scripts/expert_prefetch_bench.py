#!/usr/bin/env python3
"""Decode tok/s of a streamed MoE checkpoint with next-layer expert prefetch off (A) and on (B), in ABBA order.

    python scripts/expert_prefetch_bench.py MODEL_DIR --pool-gb 24 --out receipt.json

Both arms run in one process on one loaded model with the same pool, prompt and greedy decode. Every arm starts with
empty pools and decodes `--warmup` tokens before the clock starts. The run fails if any arm's token ids differ.
Use --require-g25 to also require a 95B+ model, storage reads and faster decode in every pair and overall.
"""

import argparse
import json
import platform
import statistics
import sys
import time
from contextlib import closing
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mlx.core as mx
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.utils import get_total_parameters, load_model, load_tokenizer

from omarchy_mlx.expert_prefetch import StreamedSwitchGLU, stream_moe
from scripts.mlx_provenance import prepare_probe, provenance_line

PROMPTS = [
    "Explain how a suspension bridge carries load, step by step, for a curious teenager.",
    "Write a Python function that merges overlapping intervals, then explain its complexity.",
    "Summarize the causes of the 1929 stock market crash in plain language.",
]


def provenance():
    """The provenance line of the omarchy wheel, or of stock mlx where that is what runs. Exits 3 on a mismatch."""
    found = prepare_probe(mx)
    if found["verified"] != "match" or mx.default_device() != mx.gpu:
        print(f"REFUSING TO MEASURE: {found['mismatch'] or 'verified GPU runtime required'}", file=sys.stderr)
        sys.exit(3)
    return provenance_line(found)


def storage_bytes():
    """Linux accounts storage reads separately from reads served by the page cache."""
    if sys.platform == "linux":
        try:
            for line in Path("/proc/self/io").read_text().splitlines():
                if line.startswith("read_bytes:"):
                    return int(line.split()[1])
        except OSError:
            pass
    return None


def g25_passes(result):
    """A warm cache, a no-op predictor or faster but different tokens cannot qualify."""
    return (
        result["parameters"] >= 95_000_000_000
        and result["tokens_identical"]
        and result["gain"] > 0
        and min(result["pair_gains"]) > 0
        and all(
            row["read_bytes"] > 0
            and (result["direct"] or (row["storage_bytes"] or 0) >= row["read_bytes"])
            and (not row["prefetch"] or row["prefetch_reads"] > 0)
            for row in result["rows"]
        )
    )


def run_arm(model, stream, ids, prefetch, warmup, tokens):
    for layer in model.layers:
        block = getattr(getattr(layer, "mlp", None), "switch_mlp", None)
        if isinstance(block, StreamedSwitchGLU):
            block.prefetch = prefetch and block._successor is not None
    stream.clear()
    cache = make_prompt_cache(model)
    y = mx.argmax(model(mx.array([ids]), cache=cache)[:, -1], axis=-1)
    out = [y.item()]

    def step(y):
        y = mx.argmax(model(y[None], cache=cache)[:, -1], axis=-1)
        out.append(y.item())
        return y

    for _ in range(warmup):
        y = step(y)
    stream.drain()
    stream.reset_stats()
    before = storage_bytes()
    start = time.perf_counter()
    for _ in range(tokens):
        y = step(y)
    stream.drain()
    seconds = time.perf_counter() - start
    after = storage_bytes()
    physical = None if before is None or after is None else after - before
    return out, {"prefetch": prefetch, "tok_s": tokens / seconds, "seconds": seconds,
                 "storage_bytes": physical, **asdict(stream.stats)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model")
    p.add_argument("--pool-gb", type=float, required=True)
    p.add_argument("--tokens", type=int, default=64)
    p.add_argument("--warmup", type=int, default=32)
    p.add_argument("--rounds", type=int, default=1, help="ABBA rounds per prompt")
    p.add_argument("--min-share", type=float, default=0.0)
    p.add_argument("--readers", type=int, default=8)
    p.add_argument("--prefetch-readers", type=int, default=8)
    p.add_argument("--buffered", action="store_true", help="read through the page cache (always so on Linux)")
    p.add_argument("--out", type=Path)
    p.add_argument("--require-g25", action="store_true", help="exit nonzero unless the G25 criteria pass")
    args = p.parse_args()
    if min(args.tokens, args.rounds, args.readers, args.prefetch_readers) < 1 or args.warmup < 0:
        p.error("tokens, rounds and reader counts must be positive; warmup must be nonnegative")

    identity = provenance()
    direct = sys.platform == "darwin" and not args.buffered
    model, _ = load_model(Path(args.model), lazy=True)
    parameters = get_total_parameters(model)  # count the full checkpoint, before replacing expert banks
    tokenizer = load_tokenizer(Path(args.model))
    stream = stream_moe(model, args.model, int(args.pool_gb * 2**30), min_share=args.min_share, readers=args.readers,
                        prefetch_readers=args.prefetch_readers, direct=direct)
    with closing(stream):
        mx.eval(model.parameters())
        pool = next(iter(stream.pools.values()))
        print(f"{len(stream.pools)} streamed layers, {pool.slots} of {pool.experts} experts per layer in the pool", flush=True)

        rows, identical = [], True
        for n, prompt in enumerate(PROMPTS):
            ids = tokenizer.encode(prompt)
            reference = None
            for prefetch in [False, True, True, False] * args.rounds:
                out, row = run_arm(model, stream, ids, prefetch, args.warmup, args.tokens)
                reference = reference or out
                identical &= out == reference
                rows.append({"prompt": n, **row})
                print(json.dumps(rows[-1]), flush=True)
            print(repr(tokenizer.decode(reference)[:160]), flush=True)

    pairs = []
    for i in range(0, len(rows), 2):
        a, b = sorted(rows[i : i + 2], key=lambda r: r["prefetch"])
        pairs.append(b["tok_s"] / a["tok_s"] - 1)
    off, on = (statistics.median(r["tok_s"] for r in rows if r["prefetch"] is arm) for arm in (False, True))
    result = {
        "model": Path(args.model).name, "platform": platform.platform(), "provenance": identity,
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != "model"},
        "parameters": parameters,
        "direct": direct, "slots": pool.slots, "experts": pool.experts, "peak_bytes": mx.get_peak_memory(),
        "median_tok_s_off": off, "median_tok_s_on": on, "gain": on / off - 1, "pair_gains": pairs,
        "tokens_identical": identical, "rows": rows,
    }
    result["g25_pass"] = g25_passes(result)
    print(f"decode {off:.3f} -> {on:.3f} tok/s ({on / off - 1:+.1%}); pairs {[f'{g:+.1%}' for g in pairs]}; "
          f"tokens identical: {identical}; peak {result['peak_bytes'] / 2**30:.1f} GiB; "
          f"parameters: {parameters}; G25: {result['g25_pass']}")
    if args.out:
        args.out.write_text(json.dumps(result, indent=2) + "\n")
    return 0 if identical and (not args.require_g25 or result["g25_pass"]) else 1


if __name__ == "__main__":
    sys.exit(main())
