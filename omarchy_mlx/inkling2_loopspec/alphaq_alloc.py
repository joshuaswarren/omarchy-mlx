#!/usr/bin/env python3
# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""AlphaQ-style calibration-free expert bit allocation (arXiv:2606.04980).

Heavy-Tailed Self-Regularization (HT-SR): the empirical spectral density of a
well-trained layer's weight matrix follows a power law with tail exponent
alpha_hat; smaller alpha = heavier tail = better-conditioned, more
quantization-robust layer. AlphaQ spends MORE bits on layers with WEAKER
heavy-tailed structure (larger alpha) and fewer bits on robust ones, with no
calibration data -- the weight spectra are the whole signal.

This prototype walks an Inkling-2 MoE checkpoint (affine q4 packed MLX
safetensors), dequantizes each expert's gate/up and down projections, fits
alpha_hat per expert projection by an OLS log-log fit of the singular-value
tail, and allocates bits from the grid {2, 3, 4, 6, 8} to hit a target
average. Output: a JSON allocation table (layer -> expert -> bits per
projection) plus the measured alpha table -- the input a requantization pass
consumes.

Usage:
  python alphaq_alloc.py <model_dir> [--budget 3.5] [--limit N]
"""

import argparse
import glob
import json
import math
import os
import sys

import re

import mlx.core as mx


def load_state(model_dir: str) -> dict:
    out = {}
    for f in sorted(glob.glob(os.path.join(model_dir, "*.safetensors"))):
        out.update(mx.load(f, format="safetensors"))
    return out


def dequant_expert(w, scales, biases, gscale):
    """One expert projection: packed nvfp4/affine [*, in] -> float."""
    kwargs = {}
    if gscale is not None:
        kwargs["global_scale"] = gscale
    nvfp4 = gscale is not None
    if nvfp4:
        # packed uint32 nibbles + E4M3 per-group scales; no biases
        return mx.dequantize(w, scales, bits=4, group_size=16, mode="nvfp4", **kwargs)
    for gs in (64, 32):
        try:
            return mx.dequantize(
                w, scales, biases if biases is not None else mx.zeros_like(scales),
                group_size=gs, bits=4, mode="affine",
            )
        except Exception:
            continue
    return None


def alpha_hat(sigma: mx.array, tail: float = 0.25) -> float:
    """OLS slope of log(sigma_i) vs log(i) over the kept tail of the ESD."""
    s = mx.sort(mx.abs(sigma).flatten())[::-1]
    s = mx.maximum(s, 1e-12)
    n = int(s.shape[0])
    if n < 8:
        return float("nan")
    # fit the informative head: the flat quantization-noise tail flattens the
    # log-log slope and destroys the per-expert discrimination
    keep = max(8, int(n * tail))
    s = s[:keep]
    ls = mx.log(s)
    li = mx.log(mx.arange(1, keep + 1, dtype=mx.float32))
    lm = ls.mean()
    lim = li.mean()
    denom = ((li - lim) ** 2).sum()
    if float(denom) == 0.0:
        return float("nan")
    alpha = -((li - lim) * (ls - lm)).sum() / denom
    return float(alpha)


GRID = [2, 3, 4, 6, 8]


def allocate(entries, budget: float):
    """Snap a continuous alpha-driven target to the grid, then trim to budget."""
    if not entries:
        return []
    alphas = [e["alpha"] for e in entries]
    lo, hi = min(alphas), max(alphas)
    span = (hi - lo) or 1.0
    # robust layers (small alpha) -> fewer bits; fragile (large alpha) -> more
    for e in entries:
        frac = (e["alpha"] - lo) / span
        target = (budget - 1.0) + 2.0 * frac  # span the grid around the budget
        e["bits"] = min(GRID, key=lambda g: abs(g - target))
    # trim: adjust the smallest-distance entries until the average fits
    def avg():
        return sum(e["bits"] for e in entries) / len(entries)

    guard = 0
    while avg() > budget + 0.02 and guard < len(entries) * 4:
        guard += 1
        # downshift the entry whose downshift moves the average most per error
        best = None
        for e in entries:
            i = GRID.index(e["bits"])
            if i > 0:
                err = abs(e["bits"] - ((budget - 1.0) + 2.0 * (e["alpha"] - lo) / span))
                gain = (e["bits"] - GRID[i - 1]) / max(err, 1e-9)
                if best is None or gain > best[0]:
                    best = (gain, e)
        if best is None:
            break
        best[1]["bits"] = GRID[GRID.index(best[1]["bits"]) - 1]
    return entries


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--budget", type=float, default=3.5, help="target average bits/expert projection")
    ap.add_argument("--limit", type=int, default=0, help="only the first N layers (0 = all)")
    ap.add_argument("--out", default="alphaq-allocation.json")
    args = ap.parse_args()

    state = load_state(args.model_dir)
    # stacked expert projections: model.layers.{N}.mlp.experts.{w13,w2}.{weight,scales,biases,global_scale}
    experts = {}
    for k in state:
        m = re.match(r"^(model\.layers\.\d+\.mlp\.experts\.(w13|w2))\.weight$", k)
        if m:
            experts[m.group(1)] = k
    entries = []
    seen_layers = set()
    for base in sorted(experts):
        layer = re.search(r"layers\.(\d+)\.", base).group(1)
        if args.limit and len(seen_layers) >= args.limit and layer not in seen_layers:
            continue
        seen_layers.add(layer)
        w_all = state[base + ".weight"]
        s_all = state.get(base + ".scales")
        b_all = state.get(base + ".biases")
        g_all = state.get(base + ".global_scale")
        n_exp = w_all.shape[0]
        for ei in range(n_exp):
            w = w_all[ei]
            s = s_all[ei] if s_all is not None else None
            b = b_all[ei] if b_all is not None else None
            g = g_all[ei] if g_all is not None else None
            W = dequant_expert(w, s, b, g)
            if W is None:
                continue
            Wf = W.astype(mx.float32)
            # randomized sketch: the tail spectrum survives a random range
            # projection, and the Vulkan backend has no GPU SVD kernel
            rng_cols = Wf.shape[1]
            sketch = mx.random.normal((rng_cols, min(192, rng_cols)))
            Q, _ = mx.linalg.qr(sketch, stream=mx.cpu)
            proj = Wf @ Q
            U, S, Vt = mx.linalg.svd(proj, stream=mx.cpu)
            a = alpha_hat(S)
            if math.isnan(a):
                continue
            entries.append(
                {
                    "layer": int(layer),
                    "expert": ei,
                    "proj": base.split("experts.")[-1],
                    "key": base,
                    "alpha": round(a, 4),
                }
            )
        if len(entries) % 256 == 0 and entries:
            print(f"  scored {len(entries)} projections...", file=sys.stderr)

    entries = allocate(entries, args.budget)
    table = {}
    for e in entries:
        table.setdefault(str(e["layer"]), []).append(
            {"proj": e["proj"], "alpha": e["alpha"], "bits": e["bits"]}
        )
    avg = sum(e["bits"] for e in entries) / len(entries)
    out = {
        "model_dir": args.model_dir,
        "budget": args.budget,
        "achieved_avg_bits": round(avg, 3),
        "projections": len(entries),
        "grid": GRID,
        "allocation": table,
    }
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"{len(entries)} projections; achieved avg {avg:.3f} bits (budget {args.budget}); wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
