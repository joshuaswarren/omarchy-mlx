#!/usr/bin/env python3
"""Matched ABBA microbenchmark: pre-allocated step-grown KV buffer + scratch-tail
attention vs legacy concat-per-round DSparkAttention.

Runs on real MLX when installed (`mlx.core`) so GPU/unified-memory timings are
measured directly on Apple Silicon or CPU MLX.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "serve"))

import mlx.core as mx  # noqa: E402
from mlx_omarchy_ergo.mtp import DSparkArgs, DSparkAttention  # noqa: E402


class _LegacyConcatAttention:
    """Reference pre-optimization DSparkAttention path using mx.concatenate on
    every observe() and block() call, sharing the identical layer weights."""

    def __init__(self, attn: DSparkAttention):
        self.attn = attn
        self._ck = None
        self._cv = None

    def reset(self):
        self._ck = None
        self._cv = None

    def observe(self, ctx: mx.array, pos0: int):
        a = self.attn
        rows = ctx.shape[0]
        k = a.k_norm(a.k_proj(ctx).reshape(rows, a.n_kv, a.head_dim)).transpose(1, 0, 2)[None]
        v = a.v_proj(ctx).reshape(rows, a.n_kv, a.head_dim).transpose(1, 0, 2)[None]
        k = a.rope(k.astype(mx.float32), offset=pos0).astype(v.dtype)
        if self._ck is None:
            self._ck, self._cv = k, v
        else:
            self._ck = mx.concatenate([self._ck, k], axis=2)
            self._cv = mx.concatenate([self._cv, v], axis=2)

    def block(self, x: mx.array, pos0: int) -> mx.array:
        a = self.attn
        B = x.shape[1]
        q = a.q_norm(a.q_proj(x).reshape(1, B, a.n_heads, a.head_dim)).transpose(0, 2, 1, 3)
        k = a.k_norm(a.k_proj(x).reshape(1, B, a.n_kv, a.head_dim)).transpose(0, 2, 1, 3)
        v = a.v_proj(x).reshape(1, B, a.n_kv, a.head_dim).transpose(0, 2, 1, 3)
        q = a.rope(q.astype(mx.float32), offset=pos0).astype(x.dtype)
        k = a.rope(k.astype(mx.float32), offset=pos0).astype(x.dtype)
        if self._ck is not None:
            k = mx.concatenate([self._ck, k], axis=2)
            v = mx.concatenate([self._cv, v], axis=2)
        o = mx.fast.scaled_dot_product_attention(q, k, v, scale=a.scale)
        return a.o_proj(o.transpose(0, 2, 1, 3).reshape(1, B, -1))


def _run_arm(impl, prefill_ctx, step_ctxs, block_x, prefill_len, step_rows):
    impl.reset()
    t0 = time.perf_counter()
    impl.observe(prefill_ctx, 0)
    pos = prefill_len
    out = None
    for ctx in step_ctxs:
        impl.observe(ctx, pos)
        pos += step_rows
        out = impl.block(block_x, pos)
        mx.eval(out)
    return time.perf_counter() - t0, out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prefill", type=int, default=2048)
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--step-rows", type=int, default=4)
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--hidden", type=int, default=2048)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--kv-heads", type=int, default=4)
    ap.add_argument("--head-dim", type=int, default=128)
    args = ap.parse_args(argv)

    cfg = DSparkArgs(
        hidden_size=args.hidden,
        num_hidden_layers=1,
        num_attention_heads=args.heads,
        num_key_value_heads=args.kv_heads,
        head_dim=args.head_dim,
        intermediate_size=args.hidden * 2,
        block_size=8,
        markov_rank=0,
        target_layer_ids=[1],
        vocab_size=128,
    )
    pooled = DSparkAttention(cfg)
    mx.eval(pooled.parameters())
    legacy = _LegacyConcatAttention(pooled)

    mx.random.seed(0)
    prefill_ctx = mx.random.normal((args.prefill, args.hidden)).astype(mx.bfloat16)
    step_ctxs = [mx.random.normal((args.step_rows, args.hidden)).astype(mx.bfloat16) for _ in range(args.steps)]
    block_x = mx.random.normal((1, cfg.block_size, args.hidden)).astype(mx.bfloat16)
    mx.eval(prefill_ctx, block_x, *step_ctxs)

    # Warm up + parity check
    _, out_leg = _run_arm(legacy, prefill_ctx, step_ctxs, block_x, args.prefill, args.step_rows)
    _, out_pool = _run_arm(pooled, prefill_ctx, step_ctxs, block_x, args.prefill, args.step_rows)
    max_diff = float(mx.max(mx.abs(out_leg - out_pool)))
    assert max_diff == 0.0, f"expected bit-exact parity, max_diff={max_diff}"

    leg_ms, pool_ms = [], []
    for r in range(args.rounds):
        order = ("legacy", "pooled") if r % 2 == 0 else ("pooled", "legacy")
        for arm in order:
            dt, _ = _run_arm(
                legacy if arm == "legacy" else pooled,
                prefill_ctx,
                step_ctxs,
                block_x,
                args.prefill,
                args.step_rows,
            )
            (leg_ms if arm == "legacy" else pool_ms).append(dt * 1e3)

    med_leg = statistics.median(leg_ms)
    med_pool = statistics.median(pool_ms)
    print(
        f"prefill={args.prefill} steps={args.steps}x{args.step_rows} rounds={args.rounds} max_diff={max_diff}\n"
        f"  legacy concat: median={med_leg:.2f} ms\n"
        f"  pooled KV:     median={med_pool:.2f} ms\n"
        f"  speedup={med_leg / med_pool:.2f}x"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
