#!/usr/bin/env python3
"""ABBA: mixed-kind verify batch, per-row dispatch vs grouped fast paths.

Pass --baseline /path/to/spec_verify_batch.py (the PR base's file). Both
modules verify the same seeded mixed batch; every packet must have the same
shape, row order, echoed drafts and per-row exact flags.
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import mlx.core as mx

from omarchy_mlx import spec_verify_batch as sv


def load_baseline(path: Path):
    spec = importlib.util.spec_from_file_location("sv_before", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class Sampler:
    def __init__(self, temp=1.0, top_p=0.0, top_k=0, min_p=0.0,
                 sampling_logits=None):
        self.temp = temp
        self.top_p = top_p
        self.top_k = top_k
        self.min_p = min_p
        self.xtc_probability = 0.0
        self._mtp_sampling_logits = sampling_logits

    def __call__(self, logits):
        return mx.random.categorical(logits / float(self.temp or 1.0))


def build(batch, k, vocab, seed):
    mx.random.seed(seed)
    logits = mx.random.normal((batch, k + 1, vocab)).astype(mx.bfloat16)
    drafts = mx.random.categorical(
        mx.random.normal((batch, k, vocab)).astype(mx.float32)
    )[:, :, None].reshape(batch, k).astype(mx.int32)
    draft_ids = mx.random.randint(0, vocab, (batch, k, 8)).astype(mx.int32)
    draft_lps = mx.random.uniform(0, 1, (batch, k, 8)).astype(mx.float32)
    hook = lambda lp: lp * 1.01  # noqa: E731
    samplers = []
    for i in range(batch):
        kind = i % 4
        if kind == 0:
            samplers.append(Sampler(temp=0.8, top_k=16))
        elif kind == 1:
            samplers.append(Sampler(temp=1.0, top_k=8, top_p=0.9))
        elif kind == 2 and vocab > 1024:
            samplers.append(Sampler(temp=1.0, top_p=0.9,
                                    sampling_logits=hook))
        else:
            samplers.append(Sampler(temp=0.7, min_p=0.02))
    return samplers, logits, drafts, draft_ids, draft_lps


def check_same(name, a, b):
    pa, la = a
    pb, lb = b
    assert pa.shape == pb.shape, f"{name}: packet shape {pa.shape} vs {pb.shape}"
    assert (la is None) == (lb is None), f"{name}: lp presence differs"
    assert mx.array_equal(pa[:, -1], pb[:, -1]).item(), f"{name}: exact flags differ"
    assert mx.array_equal(pa[:, 1 : 1 + (pa.shape[1] - 3) // 2],
                          pb[:, 1 : 1 + (pb.shape[1] - 3) // 2]).item(), \
        f"{name}: echoed drafts differ"
    assert mx.all((pa[:, 0] >= 0) & (pa[:, 0] <= (pa.shape[1] - 3) // 2)).item()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", type=Path, required=True)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--vocab", type=int, default=32000)
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--rounds", type=int, default=5)
    args = ap.parse_args(argv)

    base = load_baseline(args.baseline)
    samplers, logits, drafts, draft_ids, draft_lps = build(
        args.batch, args.k, args.vocab, 7)
    # Each arm gets qs built from its own module's SparseDraftQ — the
    # isinstance check inside verify_stochastic_batch must hit, or the arm
    # silently falls back to dense materialization instead of its real path.
    qs = {
        base: [base.SparseDraftQ(draft_ids[i], draft_lps[i] - 4.0, args.vocab)
               for i in range(args.batch)],
        sv: [sv.SparseDraftQ(draft_ids[i], draft_lps[i] - 4.0, args.vocab)
             for i in range(args.batch)],
    }

    def run(mod):
        return mod.verify_stochastic_batch(samplers, logits, drafts, qs[mod])

    mx.random.seed(11)
    want = run(base)
    mx.random.seed(11)
    got = run(sv)
    check_same("warm", want, got)

    elapsed = ([], [])
    for _ in range(args.rounds):
        for arm in (0, 1, 1, 0):
            start = time.perf_counter()
            for _ in range(args.iters):
                mx.random.seed(11)
                out = run(base if arm == 0 else sv)
                mx.eval(out[0])  # eval every iter — lazy graphs don't run otherwise
            elapsed[arm].append(time.perf_counter() - start)
            check_same(f"arm{arm}", want, out)
    before, after = (statistics := median)(elapsed[0]), median(elapsed[1])
    print(f"{args.batch} mixed rows (top-k + nucleus + dense) x {args.iters} iters; "
          f"{args.rounds} ABBA blocks; packet shape/row order/flags identical.\n")
    print("| Path | Median s | vs baseline |")
    print("| --- | ---: | ---: |")
    print(f"| baseline per-row | {before:.3f} | 1.00x |")
    print(f"| candidate grouped | {after:.3f} | {before / after:.2f}x |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
