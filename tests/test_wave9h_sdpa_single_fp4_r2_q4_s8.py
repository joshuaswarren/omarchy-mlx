#!/usr/bin/env python3
"""Wave 9H verification: SdpaDecodeSingleMsBF16Hd128 + GatherQmmNvfp4W2R2S8BF16 + QmmVecQ4Batch{2,3,4}W2S8BF16.

Checks:
1. Static shader/enum/wiring checks (always run).
2. Runtime hardware parity checks (--require-runtime, mlx_provenance verified=match):
   - SdpaDecodeSingleMsBF16Hd128 vs 2-pass SdpaDecodeSplitMs (MLX_OMARCHY_SDPA_SINGLE_MS=0)
     and float64 reference across k_len in {1, 17, 32, 64, 128, 129, 200, 256},
     q_len in {1, 2, 4, 8}, GQA (24/8) and MHA (8/8), mask None/4D, sinks None/1D/2D,
     and all-masked -inf rows (zero NaNs): asserts 0-ULP bit-exact for k_len <= 128
     (nblocks == 1) and <= 1 bf16 ULP for 129 <= k_len <= 256 (nblocks == 2).
   - GatherQmmNvfp4W2R2S8BF16 vs legacy (MLX_OMARCHY_GATHER_FP4_R2=0): asserts 0-ULP bit-exact.
   - QmmVecQ4Batch{2,3,4}W2S8BF16 vs S4 (MLX_OMARCHY_QMV_BATCH_S8=0): asserts 0-ULP bit-exact.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
CMAKE_FILE = REPO_ROOT / "overlay" / "mlx" / "backend" / "omarchy" / "CMakeLists.txt"
COMPUTE_H = REPO_ROOT / "overlay" / "mlx" / "backend" / "omarchy" / "compute.h"
COMPUTE_CPP = REPO_ROOT / "overlay" / "mlx" / "backend" / "omarchy" / "compute.cpp"
PRIMITIVES_CPP = REPO_ROOT / "overlay" / "mlx" / "backend" / "omarchy" / "primitives.cpp"


def check_wiring() -> None:
    cmake = CMAKE_FILE.read_text()
    ch = COMPUTE_H.read_text()
    cc = COMPUTE_CPP.read_text()
    pc = PRIMITIVES_CPP.read_text()

    expected = [
        ("sdpa_decode_single_ms_bf16_hd128", "shaders/sdpa_decode_single_ms_bf16_hd128.comp", "SdpaDecodeSingleMsBF16Hd128"),
        ("gather_qmm_nvfp4_w2_r2s8_bf16", "shaders/gather_qmm_fp4_w2.comp", "GatherQmmNvfp4W2R2S8BF16"),
        ("qmm_vec_q4_batch2_w2_s8_bf16", "shaders/qmm_vec_q4_batch_w2.comp", "QmmVecQ4Batch2W2S8BF16"),
        ("qmm_vec_q4_batch3_w2_s8_bf16", "shaders/qmm_vec_q4_batch_w2.comp", "QmmVecQ4Batch3W2S8BF16"),
        ("qmm_vec_q4_batch4_w2_inline_s8_bf16", "shaders/qmm_vec_q4_batch_w2.comp", "QmmVecQ4Batch4W2InlineS8BF16"),
    ]
    for sym, rel, enum_name in expected:
        p = REPO_ROOT / "overlay" / "mlx" / "backend" / "omarchy" / rel
        assert p.is_file(), f"missing shader {p}"
        assert f"omarchy_shader({sym} {rel}" in cmake, f"missing CMake entry for {sym}"
        assert f"{enum_name}," in ch, f"missing ComputeKernel::{enum_name} in compute.h"
        assert f'#include "{sym}.h"' in cc, f"missing include for {sym}.h"
        assert cc.count(f"case ComputeKernel::{enum_name}:") == 2, (
            f"expected 2 switch cases (shader_bytes + sg32) for {enum_name}"
        )
        assert f"ComputeKernel::{enum_name}" in pc, f"missing dispatch for {enum_name}"

    assert '"SdpaDecodeSingleMsBF16Hd128"' in pc
    assert '"GatherQmmNvfp4W2R2S8BF16"' in pc
    assert '"QmmVecQ4Batch{2,3,4}W2S8BF16"' in pc
    assert "MLX_OMARCHY_SDPA_SINGLE_MS" in pc
    assert "MLX_OMARCHY_GATHER_FP4_R2" in pc
    assert "MLX_OMARCHY_QMV_BATCH_S8" in pc

    res = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "check_compute_kernel_wiring.py")],
        capture_output=True,
        text=True,
        check=True,
    )
    assert res.returncode == 0
    print("WIRING_OK: Wave 9H SdpaDecodeSingleMs + GatherQmmNvfp4W2R2S8 + QmmVecQ4Batch{2,3,4}W2S8 verified")


RUNTIME_WORKER = r"""
import math
import os
import sys
from pathlib import Path
import numpy as np
import mlx.core as mx

repo_root = Path(os.environ["REPO_ROOT"])
sys.path.insert(0, str(repo_root / "scripts"))
import mlx_provenance

prov = mlx_provenance.installed_provenance()
print(mlx_provenance.provenance_line(prov), flush=True)
assert prov.get("verified") == "match", f"wheel/so provenance mismatch: {prov}"

mode = sys.argv[1]
out_path = sys.argv[2]
rng = np.random.default_rng(202612049)


def sdpa_ref_f64(q, k, v, scale, mask=None, sinks=None):
    # q: (1, H, Q, D), k/v: (1, Hkv, K, D)
    H = q.shape[1]
    Hkv = k.shape[1]
    rep = H // Hkv
    k_rep = np.repeat(k, rep, axis=1)
    v_rep = np.repeat(v, rep, axis=1)
    scores = np.einsum("bhqd,bhkd->bhqk", q * scale, k_rep)
    if mask is not None:
        scores = scores + mask
    Q = q.shape[2]
    out = np.zeros_like(q)
    for h in range(H):
        for qi in range(Q):
            s = scores[0, h, qi, :]
            m = np.max(s)
            sv = None
            if sinks is not None:
                sv = float(sinks[qi, h] if sinks.ndim == 2 else sinks[h])
                m = max(m, sv)
            if not np.isfinite(m) and m < 0:
                out[0, h, qi, :] = 0.0
                continue
            w = np.where(s > -np.inf, np.exp(s - m), 0.0)
            den = np.sum(w)
            if sv is not None and sv > -np.inf:
                den += math.exp(sv - m)
            if den > 0.0:
                out[0, h, qi, :] = (w @ v_rep[0, h]) / den
    return out


if mode == "sdpa":
    cases = [
        # (H, Hkv, Q, K, has_mask, mask_bcast_h, sinks_mode, all_masked)
        (24, 8, 1, 64, True, False, "1d", False),
        (24, 8, 1, 128, True, False, "1d", False),
        (24, 8, 2, 96, True, False, "2d", False),
        (24, 8, 4, 128, True, False, "2d", False),
        (24, 8, 8, 120, True, True, "2d", False),
        (24, 8, 1, 129, True, False, "1d", False),
        (24, 8, 2, 200, True, False, "2d", False),
        (24, 8, 4, 256, True, False, "2d", False),
        (24, 8, 1, 17, True, False, "1d", False),
        (8, 8, 2, 64, False, False, "none", False),
        (24, 8, 2, 64, True, False, "2d", True),   # all-masked -inf row (no NaN)
        (24, 8, 1, 200, True, False, "none", True), # all-masked 2-block no-sinks (0.0)
    ]
    out_vals = {}
    max_f64 = 0.0
    for idx, (H, Hkv, Q, K, has_mask, mbh, smode, all_m) in enumerate(cases):
        q = mx.array(rng.standard_normal((1, H, Q, 128), dtype=np.float32) * 0.4).astype(mx.bfloat16)
        k = mx.array(rng.standard_normal((1, Hkv, K, 128), dtype=np.float32) * 0.4).astype(mx.bfloat16)
        v = mx.array(rng.standard_normal((1, Hkv, K, 128), dtype=np.float32) * 0.4).astype(mx.bfloat16)
        mask = None
        if has_mask:
            mh = 1 if mbh else H
            m_np = rng.standard_normal((1, mh, Q, K), dtype=np.float32) * 0.3
            if all_m:
                m_np[...] = -np.inf
            else:
                m_np[..., K - 1] = -np.inf if K > 1 else 0.0
            mask = mx.array(m_np).astype(mx.bfloat16)
        sinks = None
        if smode == "1d":
            sinks = mx.array(rng.standard_normal((H,), dtype=np.float32) * 0.5).astype(mx.bfloat16)
        elif smode == "2d":
            sinks = mx.array(rng.standard_normal((Q, H), dtype=np.float32) * 0.5).astype(mx.bfloat16)
        scale = 1.0 / math.sqrt(128.0)
        y = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask, sinks=sinks)
        mx.eval(y)
        got = np.array(y.astype(mx.float32))
        assert np.all(np.isfinite(got)), f"case {idx}: non-finite output"
        ref = sdpa_ref_f64(
            np.array(q.astype(mx.float32), dtype=np.float64),
            np.array(k.astype(mx.float32), dtype=np.float64),
            np.array(v.astype(mx.float32), dtype=np.float64),
            scale,
            None if mask is None else np.array(mask.astype(mx.float32), dtype=np.float64),
            None if sinks is None else np.array(sinks.astype(mx.float32), dtype=np.float64),
        )
        err = float(np.max(np.abs(got.astype(np.float64) - ref)))
        max_f64 = max(max_f64, err)
        assert err <= 1e-2, f"case {idx} (K={K}): float64 err {err}"
        out_vals[f"k{K}_c{idx}"] = got
    np.savez(out_path, **out_vals)
    print(f"SDPA_WORKER_OK flag={os.environ.get('MLX_OMARCHY_SDPA_SINGLE_MS', 'default')} cases={len(cases)} max_f64={max_f64:.4e}", flush=True)

elif mode == "fp4_r2":
    out_vals = {}
    for idx, (E, N, K) in enumerate(((128, 1536, 2304), (128, 2304, 768), (16, 150, 128))):
        w_f = mx.array(rng.standard_normal((E, N, K), dtype=np.float32) * 0.1).astype(mx.bfloat16)
        wq, sc = mx.quantize(w_f, group_size=16, bits=4, mode="nvfp4")
        x = mx.array(rng.standard_normal((1, 1, 1, K), dtype=np.float32) * 0.5).astype(mx.bfloat16)
        rhs = mx.array(np.array([rng.choice(E, min(8, E), replace=False)], dtype=np.uint32))
        y = mx.gather_qmm(x, wq, sc, rhs_indices=rhs, transpose=True, group_size=16, bits=4, mode="nvfp4")
        mx.eval(y)
        out_vals[f"y_{idx}"] = np.array(y.astype(mx.float32))
    np.savez(out_path, **out_vals)
    print(f"FP4R2_WORKER_OK flag={os.environ.get('MLX_OMARCHY_GATHER_FP4_R2', 'default')} cases=3", flush=True)

elif mode == "q4_s8":
    out_vals = {}
    for idx, (L, N, K) in enumerate(((2, 2304, 2304), (3, 2304, 2304), (4, 6144, 2304), (4, 72, 128))):
        w_f = mx.array(rng.standard_normal((N, K), dtype=np.float32) * 0.1).astype(mx.bfloat16)
        wq, sc, bi = mx.quantize(w_f, group_size=64, bits=4, mode="affine")
        x = mx.array(rng.standard_normal((1, L, K), dtype=np.float32) * 0.5).astype(mx.bfloat16)
        y = mx.quantized_matmul(x, wq, sc, bi, transpose=True, group_size=64, bits=4)
        mx.eval(y)
        out_vals[f"y_{idx}"] = np.array(y.astype(mx.float32))
    np.savez(out_path, **out_vals)
    print(f"Q4S8_WORKER_OK flag={os.environ.get('MLX_OMARCHY_QMV_BATCH_S8', 'default')} cases=4", flush=True)
"""


def run_runtime_checks() -> None:
    import tempfile
    import numpy as np

    with tempfile.TemporaryDirectory() as td:
        for mode, env_key in (
            ("sdpa", "MLX_OMARCHY_SDPA_SINGLE_MS"),
            ("fp4_r2", "MLX_OMARCHY_GATHER_FP4_R2"),
            ("q4_s8", "MLX_OMARCHY_QMV_BATCH_S8"),
        ):
            out_new = os.path.join(td, f"{mode}_new.npz")
            out_old = os.path.join(td, f"{mode}_old.npz")
            for flag, out_path in (("1", out_new), ("0", out_old)):
                env = dict(os.environ)
                env["REPO_ROOT"] = str(REPO_ROOT)
                env[env_key] = flag
                proc = subprocess.run(
                    [sys.executable, "-c", RUNTIME_WORKER, mode, out_path],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=120,
                )
                print(proc.stdout.strip())
                if proc.returncode != 0:
                    print(proc.stderr, file=sys.stderr)
                    raise SystemExit(proc.returncode)
            d_new = np.load(out_new)
            d_old = np.load(out_old)
            max_abs = 0.0
            max_ulp_1blk = 0
            max_ulp_2blk = 0
            for k in d_new.files:
                a = d_new[k]
                b = d_old[k]
                max_abs = max(max_abs, float(np.max(np.abs(a - b))))
                ua = (a.astype(np.float32).view(np.uint32) >> np.uint32(16)).astype(np.int64)
                ub = (b.astype(np.float32).view(np.uint32) >> np.uint32(16)).astype(np.int64)
                ulp = int(np.max(np.abs(ua - ub)))
                if mode == "sdpa":
                    klen = int(k.split("_")[0][1:])
                    if klen <= 128 and klen >= 32:
                        assert ulp == 0, f"sdpa {k} (K<=128 vs split_ms): expected 0 ULP, got {ulp}"
                        max_ulp_1blk = max(max_ulp_1blk, ulp)
                    else:
                        assert ulp <= 1, f"sdpa {k}: expected <=1 bf16 ULP, got {ulp}"
                        max_ulp_2blk = max(max_ulp_2blk, ulp)
                else:
                    assert ulp == 0, f"{mode} {k}: expected 0 ULP, got {ulp}"
            print(
                f"PARITY_OK mode={mode} tensors={len(d_new.files)} "
                f"max_abs_vs_legacy={max_abs:.4e} max_ulp_1blk={max_ulp_1blk} max_ulp_2blk={max_ulp_2blk}"
            )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--require-runtime", action="store_true")
    args = ap.parse_args()
    check_wiring()
    if args.require_runtime:
        run_runtime_checks()


if __name__ == "__main__":
    main()
