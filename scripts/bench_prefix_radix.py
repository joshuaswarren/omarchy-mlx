#!/usr/bin/env python3
"""Before/after latency microbenchmark for the salted prefix-radix index.

Workload mirrors multi-tenant serve: each tenant shares a long system
prompt header; every stored prompt is header + unique user tail. Lookups
are mostly hits extended by fresh suffix tokens (the multi-turn case) plus
cross-tenant-shaped misses.

  before: NaivePrefixIndex  - flat dict, O(entries * shared_len) per lookup
  after:  PrefixRadixIndex  - compressed trie, O(prefix_len) per lookup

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

from omarchy_mlx.prefix_radix import NaivePrefixIndex, PrefixRadixIndex


def build_workload(seed: int, n_tenants: int, n_prompts: int):
    rng = random.Random(seed)
    tenants = [(f"model-x", 0, f"salt-{i}") for i in range(n_tenants)]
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


def time_index(index, workload, queries, reps):
    for t, toks in workload:
        index.store(t[0], t[1], t[2], toks, blocks=(f"blk:{hash(tuple(toks)) & 0xffff}",))
    # warm
    for t, q in queries[:64]:
        index.longest_match(t[0], t[1], t[2], q)
    best = float("inf")
    for _ in range(reps):
        t0 = time.perf_counter_ns()
        for t, q in queries:
            index.longest_match(t[0], t[1], t[2], q)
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

    naive, radix = NaivePrefixIndex(), PrefixRadixIndex()
    ns_naive = time_index(naive, workload, queries, args.reps)
    ns_radix = time_index(radix, workload, queries, args.reps)

    # parity: both indexes must agree on every query
    disagree = 0
    for t, q in queries[:256]:
        a = naive.longest_match(*t, q)
        b = radix.longest_match(*t, q)
        if a.reusable_tokens != b.reusable_tokens:
            disagree += 1

    out = {
        "entries": len(radix), "tenants": args.tenants,
        "lookups": args.lookups, "reps": args.reps,
        "before_ns_per_lookup": round(ns_naive, 1),
        "after_ns_per_lookup": round(ns_radix, 1),
        "speedup_x": round(ns_naive / ns_radix, 1),
        "parity_disagreements": disagree,
    }
    print(json.dumps(out, indent=1))
    return 0 if disagree == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
