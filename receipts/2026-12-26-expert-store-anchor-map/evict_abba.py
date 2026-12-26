#!/usr/bin/env python3
"""ABBA microbench: ExpertStore.get_many eviction bursts, live anchor map vs per-eviction rescan.

A = rescan: _evict_one ignores the caller's map and rebuilds the per-group anchor
    set over the whole cache on every eviction — the algorithm this replaces.
B = live:   get_many computes the anchor map once per call and maintains it
    across its insert burst (O(1) per insert).

Both arms run the identical deterministic traffic on freshly-primed stores each
rep; cache contents, counters and outputs must be identical or the run fails.
Only pure-Python eviction bookkeeping is timed — reads are tiny fixed arrays, so
the delta is the anchor scan itself.
"""

import argparse
import random
import statistics as st
import sys
import tempfile
import types
from collections import OrderedDict
from pathlib import Path

import numpy as np

SERVE = Path(__file__).resolve().parents[2] / "serve"
sys.path.insert(0, str(SERVE))

mlx = types.ModuleType("mlx")
core = types.ModuleType("mlx.core")
core.array = np.asarray
nn = types.ModuleType("mlx.nn")
nn.Module = object
mlx.core, mlx.nn = core, nn
sys.modules["mlx"], sys.modules["mlx.core"], sys.modules["mlx.nn"] = mlx, core, nn

from mlx_omarchy_ergo.stream import ExpertStore

EXPERTS = 64
GROUPS = [(layer, fc) for layer in range(4) for fc in ("fc1", "fc2")]


def make_store(cache_pairs):
    s = ExpertStore.__new__(ExpertStore)
    s.path = Path(tempfile.mkdtemp())
    s.weight_map = {}
    s.cache = OrderedDict()
    s.held = 0
    s.hits = s.misses = s.read_bytes = 0
    s._files = {}
    s._pool = None
    s._io = None
    s._tensor = lambda name: (None, 0, (0, 0))
    s._read = lambda layer, fc, expert: (
        np.zeros((8, 4), np.uint32),
        np.zeros((4,), np.uint8),
    )
    pair_bytes = s._read(0, "fc1", 0)[0].nbytes + s._read(0, "fc1", 0)[1].nbytes
    s.cache_bytes = cache_pairs * pair_bytes
    s._freq = {}
    s._recency = {}
    s._recency_seq = 0
    s.anchor_per_layer = 1
    s.anchor_protections = 0
    return s


def traffic(rng, calls, per_call, drift):
    """Skewed expert picks with a slowly rotating hot window — steady-state misses."""
    hot = list(range(per_call * 2))
    script = []
    for _ in range(calls):
        layer, fc = rng.choice(GROUPS)
        if rng.random() < drift:
            hot.pop(0)
            hot.append(rng.randrange(EXPERTS))
        wanted = []
        while len(wanted) < per_call:
            e = rng.choice(hot) if rng.random() < 0.7 else rng.randrange(EXPERTS)
            wanted.append((fc, e))
        script.append((layer, wanted))
    return script


def run(store, script):
    for layer, wanted in script:
        store.get_many(layer, wanted)


def fingerprint(store, outs):
    return (
        list(store.cache),
        store.held,
        store.hits,
        store.misses,
        store.anchor_protections,
        len(outs),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-pairs", type=int, default=128)
    ap.add_argument("--warmup", type=int, default=60)
    ap.add_argument("--calls", type=int, default=120)
    ap.add_argument("--per-call", type=int, default=24)
    ap.add_argument("--drift", type=float, default=0.15)
    ap.add_argument("--reps", type=int, default=8)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    warmup = traffic(rng, args.warmup, args.per_call, args.drift)
    script = traffic(rng, args.calls, args.per_call, args.drift)

    import time

    def leg(arm):
        store = make_store(args.cache_pairs)
        if arm == "rescan":
            store._evict_one = lambda anchors=None: ExpertStore._evict_one(store)
        run(store, warmup)
        t0 = time.perf_counter()
        outs = [store.get_many(layer, wanted) for layer, wanted in script]
        dt = time.perf_counter() - t0
        return dt, fingerprint(store, outs)

    times = {"rescan": [], "live": []}
    fp = {}
    for rep in range(args.reps):
        order = ("rescan", "live") if rep % 2 == 0 else ("live", "rescan")
        for arm in order:
            dt, f = leg(arm)
            times[arm].append(dt)
            fp.setdefault(arm, f)
            assert fp[arm] == f, f"{arm} fingerprint drifted between reps"
    assert fp["rescan"] == fp["live"], "arm outputs diverged"

    a, b = st.median(times["rescan"]), st.median(times["live"])
    print(
        f"cache={args.cache_pairs} pairs, {args.calls} calls x {args.per_call} wanted"
    )
    for arm in ("rescan", "live"):
        print(
            f"  {arm:6s} median {st.median(times[arm]) * 1e3:8.2f} ms  "
            f"min {min(times[arm]) * 1e3:8.2f} ms"
        )
    print(f"speedup {a / b:.2f}x")


if __name__ == "__main__":
    main()
