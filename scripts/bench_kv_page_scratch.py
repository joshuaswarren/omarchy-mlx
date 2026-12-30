#!/usr/bin/env python3
"""Matched ABBA benchmark for omarchy_mlx.kv_page_scratch (Joshua #17938, Track 3).

Per-step page-index materialization for a batched paged-KV decode loop:
NaivePageIndex rebuilds one fresh list per sequence plus a fresh flat batch
array on every step; ScratchPool writes a page id into a resident slot row
only on a page crossing and materialize() returns the same objects every call.
Both timings cover the whole per-step sequence: batch appends plus the batch
index materialization the kernel binding consumes.

    python3 scripts/bench_kv_page_scratch.py [--batch 32] [--page 16] [--steps 512] [--rounds 7]
"""
import argparse
import gc
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omarchy_mlx.kv_page_scratch import NaivePageIndex, ScratchPool


class CountingAlloc:
    """A page allocator that mints unique ids and counts them."""

    def __init__(self):
        self.mints = 0

    def __call__(self):
        self.mints += 1
        return self.mints


def naive_fullstep(batch, page, steps, rounds):
    a = CountingAlloc()
    idx = NaivePageIndex(page, a)
    for s in range(batch):
        idx.begin(s)
    per, mat = [], []
    for _ in range(steps):
        t0 = time.perf_counter_ns()
        for s in range(batch):
            idx.append(s)
        m0 = time.perf_counter_ns()
        idx.materialize()
        per.append(time.perf_counter_ns() - t0)
        mat.append(time.perf_counter_ns() - m0)
    return statistics.median(per), statistics.median(mat), a.mints


def scratch_fullstep(batch, page, steps, max_pages):
    a = CountingAlloc()
    pool = ScratchPool(batch, page, max_pages, a)
    for s in range(batch):
        pool.begin(s)
    per, mat = [], []
    for _ in range(steps):
        t0 = time.perf_counter_ns()
        for s in range(batch):
            pool.append(s)
        m0 = time.perf_counter_ns()
        pool.materialize()
        per.append(time.perf_counter_ns() - t0)
        mat.append(time.perf_counter_ns() - m0)
    return statistics.median(per), statistics.median(mat), a.mints


def parity(batch, page, steps, max_pages):
    an, asn = CountingAlloc(), CountingAlloc()
    idx = NaivePageIndex(page, an)
    pool = ScratchPool(batch, page, max_pages, asn)
    seqs = list(range(batch))
    for s in seqs:
        idx.begin(s)
        pool.begin(s)
    for step in range(steps):
        for s in seqs:
            idx.append(s)
            pool.append(s)
        if step % 97 == 0 or step == steps - 1:
            for s in seqs:
                assert pool.page_ids(s) == idx.pages(s), f"page index diverged at step {step} slot {s}"
            flat, stride, lengths = pool.materialize()
            nfl, noff, nlen = idx.materialize()
            got = [flat[s * stride + i] for s in seqs for i in range(lengths[s])]
            assert got == nfl, "flat index diverged"
            assert lengths == nlen and stride == max_pages
    # slot reuse after release
    idx.release(1)
    pool.release(1)
    idx.begin(1)
    pool.begin(1)
    for _ in range(2 * page + 3):
        idx.append(1)
        pool.append(1)
    assert pool.page_ids(1) == idx.pages(1)
    print("parity: page ids and flat materialization identical on every "
          f"sampled step across {batch} slots x {steps} tokens, incl. slot reuse")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--page", type=int, default=16)
    p.add_argument("--steps", type=int, default=512)
    p.add_argument("--rounds", type=int, default=7)
    a = p.parse_args()
    max_pages = (a.steps + a.page - 1) // a.page + 8
    gc.disable()
    try:
        parity(a.batch, a.page, a.steps, max_pages)
        # warmup (also pins mint parity across implementations)
        _, _, mints_n = naive_fullstep(a.batch, a.page, a.steps, a.rounds)
        _, _, mints_s = scratch_fullstep(a.batch, a.page, a.steps, max_pages)
        assert mints_n == mints_s, "page mint parity broke"
        old, new, oldmat, newmat, savings = [], [], [], [], []
        for _ in range(a.rounds):
            a1, m1, _ = naive_fullstep(a.batch, a.page, a.steps, a.rounds)
            b1, n1, _ = scratch_fullstep(a.batch, a.page, a.steps, max_pages)
            b2, n2, _ = scratch_fullstep(a.batch, a.page, a.steps, max_pages)
            a2, m2, _ = naive_fullstep(a.batch, a.page, a.steps, a.rounds)
            old += [a1, a2]
            new += [b1, b2]
            oldmat += [m1, m2]
            newmat += [n1, n2]
            savings.append(100 * (1 - (b1 + b2) / (a1 + a2)))
        naive, scratch = statistics.median(old), statistics.median(new)
        nmat, smat = statistics.median(oldmat), statistics.median(newmat)
        print(f"batch={a.batch} page={a.page} steps={a.steps} "
              f"({a.steps * a.batch} appends over {mints_n} minted pages)")
        print(f"  naive   full step (append+materialize): {naive:>10.0f} ns")
        print(f"  scratch full step (append+materialize): {scratch:>10.0f} ns")
        print(f"  naive   materialize only:               {nmat:>10.0f} ns")
        print(f"  scratch materialize only:               {smat:>10.0f} ns")
        print(f"  matched median full-step reduction: {statistics.median(savings):.1f}% "
              f"({a.rounds} ABBA blocks, warmup in place)")
        print(f"  full-step speedup: {naive / scratch:.1f}x; "
              f"materialize speedup: {nmat / max(smat, 1):.0f}x")
    finally:
        gc.enable()


if __name__ == "__main__":
    main()
