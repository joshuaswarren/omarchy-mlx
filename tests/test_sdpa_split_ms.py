#!/usr/bin/env python3
"""Parity, determinism, and long-context benchmark for Wave 5D Split-K decode SDPA
with additive bf16 mask and/or attention sinks (head_dim=128, rep in {1,2,3,4,8})."""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _print_provenance(require_verified: bool = False) -> None:
    scripts_dir = str(ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from mlx_provenance import installed_provenance, provenance_line  # type: ignore

    prov = installed_provenance()
    print(provenance_line(prov), flush=True)
    if require_verified and prov.get("verified") != "match":
        raise RuntimeError(f"provenance not verified ({prov.get('verified')}): {prov.get('mismatch')}")


def run_contract_checks() -> None:
    for rel in (
        "overlay/mlx/backend/omarchy/shaders/sdpa_decode_split_ms_p1.comp",
        "overlay/mlx/backend/omarchy/shaders/sdpa_decode_split_ms_p2.comp",
    ):
        assert (ROOT / rel).is_file(), f"missing {rel}"
    prim = (ROOT / "overlay/mlx/backend/omarchy/primitives.cpp").read_text()
    assert "SdpaDecodeSplitMsP1R3BF16Hd128" in prim
    assert "SdpaDecodeSplitMsP2BF16Hd128" in prim
    print("SDPA_SPLIT_MS_CONTRACT_OK", flush=True)


def run_runtime_parity(bench: bool = False, require_verified: bool = False) -> int:
    import mlx.core as mx
    import numpy as np

    _print_provenance(require_verified=require_verified)
    scale = 1.0 / (128.0 ** 0.5)

    def np_sdpa_ref(q_arr, k_arr, v_arr, mask_arr, sinks_arr):
        # Independent float64 reference (does not share any Omarchy backend code).
        q64 = np.asarray(q_arr.astype(mx.float32), dtype=np.float64)
        k64 = np.asarray(k_arr.astype(mx.float32), dtype=np.float64)
        v64 = np.asarray(v_arr.astype(mx.float32), dtype=np.float64)
        hq_n, hkv_n = q64.shape[1], k64.shape[1]
        rep = hq_n // hkv_n
        k64 = np.repeat(k64, rep, axis=1)
        v64 = np.repeat(v64, rep, axis=1)
        scores = np.einsum("bhqd,bhkd->bhqk", q64, k64) * scale
        if mask_arr is not None:
            scores = scores + np.asarray(mask_arr.astype(mx.float32), dtype=np.float64)
        if sinks_arr is not None:
            s64 = np.asarray(sinks_arr.astype(mx.float32), dtype=np.float64).reshape(1, hq_n, 1, 1)
            m = np.maximum(np.max(scores, axis=-1, keepdims=True), s64)
            ex = np.where(np.isneginf(scores), 0.0, np.exp(scores - m))
            denom = np.sum(ex, axis=-1, keepdims=True) + np.exp(s64 - m)
        else:
            m = np.max(scores, axis=-1, keepdims=True)
            ex = np.where(np.isneginf(scores), 0.0, np.exp(scores - m))
            denom = np.sum(ex, axis=-1, keepdims=True)
        w = np.where(denom > 0.0, ex / np.where(denom > 0.0, denom, 1.0), 0.0)
        return np.einsum("bhqk,bhkd->bhqd", w, v64)

    def check_case(
        hq: int,
        hkv: int,
        k_len: int,
        use_mask: bool,
        use_sinks: bool,
        mask_broadcast_h: bool = False,
        all_masked_blocks: bool = False,
        seed: int = 1,
    ) -> None:
        mx.random.seed(seed)
        q = (mx.random.normal((1, hq, 1, 128), dtype=mx.float32) * 0.4).astype(mx.bfloat16)
        k = (mx.random.normal((1, hkv, k_len, 128), dtype=mx.float32) * 0.4).astype(mx.bfloat16)
        v = (mx.random.normal((1, hkv, k_len, 128), dtype=mx.float32) * 0.6).astype(mx.bfloat16)
        mask = None
        if use_mask:
            mh = 1 if mask_broadcast_h else hq
            m_f = mx.random.normal((1, mh, 1, k_len), dtype=mx.float32) * 0.5
            if all_masked_blocks and k_len >= 256:
                # Force an entire 128-key chunk [0..127] to -inf to verify zero-NaN guard.
                m_np = np.asarray(m_f, dtype=np.float32).copy()
                m_np[:, :, :, :128] = -np.inf
                m_f = mx.array(m_np)
            mask = m_f.astype(mx.bfloat16)
        sinks = (mx.random.normal((hq,), dtype=mx.float32) * 1.5).astype(mx.bfloat16) if use_sinks else None
        mx.eval(q, k, v)
        if mask is not None:
            mx.eval(mask)
        if sinks is not None:
            mx.eval(sinks)

        os.environ["MLX_OMARCHY_SDPA_SPLIT_MS"] = "0"
        ref = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask, sinks=sinks)
        mx.eval(ref)

        os.environ["MLX_OMARCHY_SDPA_SPLIT_MS"] = "1"
        out1 = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask, sinks=sinks)
        out2 = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask, sinks=sinks)
        mx.eval(out1, out2)
        os.environ.pop("MLX_OMARCHY_SDPA_SPLIT_MS", None)

        # Determinism check: identical bits across repeats
        det_diff = float(mx.max(mx.abs(out1.astype(mx.float32) - out2.astype(mx.float32))).item())
        assert det_diff == 0.0, f"non-deterministic output diff={det_diff}"
        assert not bool(mx.any(mx.isnan(out1)).item()), "NaN detected in split-ms output!"

        diff_online = float(mx.max(mx.abs(out1.astype(mx.float32) - ref.astype(mx.float32))).item())
        ref64 = np_sdpa_ref(q, k, v, mask, sinks)
        out64 = np.asarray(out1.astype(mx.float32), dtype=np.float64)
        diff_f64 = float(np.max(np.abs(out64 - ref64)))
        print(
            f"sdpa_split_ms Hq={hq} Hkv={hkv} K={k_len} mask={use_mask}(bcast={mask_broadcast_h},inf={all_masked_blocks}) "
            f"sinks={use_sinks}: vs_online={diff_online:.6g}, vs_f64={diff_f64:.6g}",
            flush=True,
        )
        assert diff_online <= 1e-4, f"vs_online diff {diff_online} > 1e-4"
        assert diff_f64 <= 1e-2, f"vs_f64 diff {diff_f64} > 1e-2"

    # Inkling-2-Mini shape (Hq=24, Hkv=8, rep=3) + rep=1,2,4,8 + ragged K + -inf chunk
    check_case(24, 8, 129, True, True, seed=10)
    check_case(24, 8, 512, True, True, seed=11)
    check_case(24, 8, 513, True, True, all_masked_blocks=True, seed=12)
    check_case(24, 8, 2048, True, True, mask_broadcast_h=True, seed=13)
    check_case(24, 8, 8192, True, True, seed=14)
    check_case(24, 8, 512, False, True, seed=15)
    check_case(24, 8, 512, True, False, seed=16)
    check_case(8, 8, 512, True, True, seed=17)    # rep=1
    check_case(16, 8, 512, True, True, seed=18)   # rep=2
    check_case(32, 8, 512, True, True, seed=19)   # rep=4
    check_case(64, 8, 512, True, True, seed=20)   # rep=8 (GPT-OSS / Ergo)

    if bench:
        hq, hkv = 24, 8
        for k_len in (512, 2048, 8192, 32768):
            mx.random.seed(100 + k_len)
            q = (mx.random.normal((1, hq, 1, 128), dtype=mx.float32) * 0.4).astype(mx.bfloat16)
            k = (mx.random.normal((1, hkv, k_len, 128), dtype=mx.float32) * 0.4).astype(mx.bfloat16)
            v = (mx.random.normal((1, hkv, k_len, 128), dtype=mx.float32) * 0.6).astype(mx.bfloat16)
            mask = (mx.random.normal((1, hq, 1, k_len), dtype=mx.float32) * 0.5).astype(mx.bfloat16)
            sinks = (mx.random.normal((hq,), dtype=mx.float32) * 1.5).astype(mx.bfloat16)
            mx.eval(q, k, v, mask, sinks)

            def measure(mode: str, iters: int = 12) -> float:
                os.environ["MLX_OMARCHY_SDPA_SPLIT_MS"] = mode
                for _ in range(3):
                    o = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask, sinks=sinks)
                    mx.eval(o)
                ts = []
                for _ in range(iters):
                    t0 = time.perf_counter()
                    o = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask, sinks=sinks)
                    mx.eval(o)
                    ts.append((time.perf_counter() - t0) * 1e3)
                return float(np.median(ts))

            ms_old = measure("0")
            ms_new = measure("1")
            os.environ.pop("MLX_OMARCHY_SDPA_SPLIT_MS", None)
            print(
                f"BENCH Inkling Hq=24 Hkv=8 K={k_len:5d}: old={ms_old:.3f} ms -> new={ms_new:.3f} ms ({ms_old / ms_new:.2f}x)",
                flush=True,
            )

    print("ALL_SDPA_SPLIT_MS_RUNTIME_PARITY_PASS", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--require-runtime", action="store_true")
    ap.add_argument("--bench", action="store_true")
    args = ap.parse_args()
    run_contract_checks()
    try:
        import mlx.core as mx  # noqa: F401
    except Exception as exc:
        if args.require_runtime:
            print(f"RUNTIME_REQUIRED_BUT_UNAVAILABLE: {exc}", file=sys.stderr)
            return 2
        print(f"RUNTIME_SKIPPED (contract-only): {exc}", flush=True)
        return 0
    return run_runtime_parity(bench=args.bench, require_verified=args.require_runtime)


if __name__ == "__main__":
    raise SystemExit(main())
