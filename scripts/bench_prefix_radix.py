#!/usr/bin/env python3
"""Standalone prefix lookup benchmark against MLX-LM's PromptTrie.

Workload mirrors multi-tenant serve: each tenant shares a long system
prompt header; every stored prompt is header + unique user tail. Lookups
are mostly hits extended by fresh suffix tokens (the multi-turn case) plus
cross-tenant-shaped misses.

Each arm returns the deepest stored prefix length and its blocks. PromptTrie
also computes a longer candidate, which the radix index does not provide.
This measures neither full server reuse nor inference throughput.

Usage: python3 scripts/bench_prefix_radix.py [--tenants N] [--prompts N]
       [--lookups N] [--reps N]
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from omarchy_mlx.dory2 import kv_key
from omarchy_mlx.prefix_radix import PrefixRadixIndex


def build_workload(seed: int, n_tenants: int, n_prompts: int):
    rng = random.Random(seed)
    tenants = [("model-x", 0, f"salt-{i}") for i in range(n_tenants)]
    headers = {t: [rng.randrange(50257) for _ in range(256)] for t in tenants}
    prompts = []   # (tenant, tokens)
    for i in range(n_prompts):
        t = tenants[i % n_tenants]
        tail = [rng.randrange(50257) for _ in range(64)]
        prompts.append((t, headers[t] + tail))
    return headers, prompts


def make_queries(seed: int, headers, prompts, n_lookups: int):
    rng = random.Random(seed + 1)
    queries = []
    for i in range(n_lookups):
        t, toks = prompts[rng.randrange(len(prompts))]
        if rng.random() < 0.8:   # hit: stored prefix + fresh suffix
            q = toks + [rng.randrange(50257)
                        for _ in range(rng.randrange(1, 64))]
        else:                    # miss: header + unseen tail
            q = headers[t] + [rng.randrange(50257) for _ in range(48)]
        queries.append((t, q))
    return queries


def trie_lookup(trie, tenant, tokens):
    namespace = kv_key(*tenant)
    result = trie.search(namespace, tokens)
    prefix = result.exact if result.exact is not None else result.shorter
    if prefix is None:
        return 0, None
    return len(prefix), trie.get(namespace, prefix)


def time_index(lookup, queries, reps):
    for t, q in queries[:64]:
        lookup(t, q)
    best = float("inf")
    for _ in range(reps):
        t0 = time.perf_counter_ns()
        for t, q in queries:
            lookup(t, q)
        best = min(best, (time.perf_counter_ns() - t0) / len(queries))
    return best


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tenants", type=int, default=16)
    ap.add_argument("--prompts", type=int, default=20480)
    ap.add_argument("--lookups", type=int, default=2000)
    ap.add_argument("--reps", type=int, default=3)
    args = ap.parse_args()

    headers, workload = build_workload(0, args.tenants, args.prompts)
    queries = make_queries(0, headers, workload, args.lookups)

    from importlib.metadata import version
    from mlx_lm.models.cache import PromptTrie

    trie, radix = PromptTrie(), PrefixRadixIndex()
    for i, (tenant, tokens) in enumerate(workload):
        blocks = (f"blk:{i}",)
        trie.add(kv_key(*tenant), tokens, blocks)
        radix.store(*tenant, tokens, blocks=blocks)

    def baseline(t, q):
        return trie_lookup(trie, t, q)

    def candidate(t, q):
        result = radix.longest_match(*t, q)
        return result.reusable_tokens, result.blocks

    disagree = sum(baseline(t, q) != candidate(t, q) for t, q in queries)
    ns_trie = time_index(baseline, queries, args.reps)
    ns_radix = time_index(candidate, queries, args.reps)

    out = {
        "entries": len(radix), "tenants": args.tenants,
        "lookups": args.lookups, "reps": args.reps,
        "mlx_lm": version("mlx-lm"),
        "prompt_trie_ns_per_lookup": round(ns_trie, 1),
        "radix_ns_per_lookup": round(ns_radix, 1),
        "prompt_trie_over_radix": round(ns_trie / ns_radix, 2),
        "parity_disagreements": disagree,
    }
    print(json.dumps(out, indent=1))
    return 0 if disagree == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
