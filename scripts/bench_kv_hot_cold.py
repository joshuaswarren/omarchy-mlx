#!/usr/bin/env python3
"""ABBA: identical agent turns, hot budgets and storage, changing only policy."""

import argparse
import json
import platform
import random
import subprocess
import sys
from pathlib import Path
from statistics import median
from time import perf_counter_ns

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from omarchy_mlx.kv_hot_cold import MLXBlockCodec, TieredKV


class BytesCodec:
    nbytes = len

    def dump(self, file, block):
        file.write(block)

    def load(self, file):
        return file.read()


class TimedKV(TieredKV):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.evictions = []

    def _spill(self, key):
        start = perf_counter_ns()
        super()._spill(key)
        self.evictions.append(perf_counter_ns() - start)


def stats(samples):
    if not samples:
        return {"count": 0, "p50_us": None, "p95_us": None}
    samples = sorted(samples)
    return {
        "count": len(samples),
        "p50_us": median(samples) / 1000,
        "p95_us": samples[(95 * len(samples) - 1) // 100] / 1000,
    }


def replay(policy, turns, codec, value, cold_dir):
    prefixes = tuple(range(4))
    agents = set(turns)
    totals = {"hot": 0, "cold": 0, "miss": 0}
    times = {name: [] for name in ["lookup", "hot", "cold", "pause", "put"]}
    seen = set()
    with TimedKV(
        8 * codec.nbytes(value), codec, cold_dir=cold_dir, policy=policy
    ) as cache:
        cache.open_session("prefix", "model")
        for key in prefixes:
            cache.put("prefix", key, value)
        for _ in range(8):
            for key in prefixes:
                cache.get("prefix", key)
        for agent in sorted(agents):
            cache.open_session(agent, "model")
            cache.pause(agent)

        def get(agent, key):
            tier = cache.tier(agent, key) or "miss"
            start = perf_counter_ns()
            result = cache.get(agent, key)
            elapsed = perf_counter_ns() - start
            assert (result is None) == (tier == "miss")
            times["lookup"].append(elapsed)
            if tier != "miss":
                times[tier].append(elapsed)
            totals[tier] += 1

        for i, agent in enumerate(turns):
            cache.resume(agent)
            for key in prefixes:
                get(agent, key)
            for j in range(2):
                key = (agent, j)
                if agent in seen:
                    get(agent, key)
                else:
                    start = perf_counter_ns()
                    cache.put(agent, key, value)
                    times["put"].append(perf_counter_ns() - start)
            seen.add(agent)
            for j in range(7):
                key = (agent, i, j)
                start = perf_counter_ns()
                cache.put(agent, key, value)
                times["put"].append(perf_counter_ns() - start)
            for key in prefixes:
                get(agent, key)
            start = perf_counter_ns()
            cache.pause(agent)
            times["pause"].append(perf_counter_ns() - start)
        hits = totals["hot"] / sum(totals.values())
        return {
            "policy": policy,
            "lookups": totals,
            "hot_hit_rate": hits,
            **{name: stats(samples) for name, samples in times.items()},
            "eviction": stats(cache.evictions),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--turns", type=int, default=192)
    parser.add_argument("--seed", type=int, default=18222)
    parser.add_argument("--block-bytes", type=int, default=65536)
    parser.add_argument(
        "--cold-dir", type=Path, help="backing directory on the filesystem under test"
    )
    parser.add_argument(
        "--mlx", action="store_true", help="use two MLX f16 tensors and SafeTensors I/O"
    )
    args = parser.parse_args()
    if args.turns < 1 or args.block_bytes < 4 or args.block_bytes % 4 != 0:
        parser.error(
            "turns must be positive; block-bytes must be a positive multiple of 4"
        )
    if args.mlx:
        import mlx.core as mx

        codec = MLXBlockCodec()
        value = {
            "k": mx.ones((args.block_bytes // 4,), dtype=mx.float16),
            "v": mx.zeros((args.block_bytes // 4,), dtype=mx.float16),
        }
        mx.eval(*value.values())
        payload = {
            "codec": "safetensors",
            "mlx": mx.__version__,
            "device": str(mx.default_device()),
        }
    else:
        codec, value = BytesCodec(), bytes(args.block_bytes)
        payload = {"codec": "synthetic bytes"}
    rng = random.Random(args.seed)
    turns = [rng.randrange(8) for _ in range(args.turns)]
    print(
        json.dumps(
            {
                "source_commit": subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
                ).strip(),
                "platform": f"{platform.system()} {platform.machine()}",
                "python": platform.python_version(),
                "cold_tier": "files" if args.cold_dir else "RAM",
                "payload": payload,
                "seed": args.seed,
                "turns": args.turns,
                "block_bytes": args.block_bytes,
                "hot_bytes": 8 * args.block_bytes,
                "abba": [
                    replay(policy, turns, codec, value, args.cold_dir)
                    for policy in ("lru", "frequency", "frequency", "lru")
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
