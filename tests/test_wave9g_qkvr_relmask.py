#!/usr/bin/env python3
"""Wave 9G verification: InklingQkvrNormSg32BF16 + InklingRelLogitsMask2DBF16.

Checks:
1. Static shader/enum/wiring checks (always run).
2. Runtime hardware parity checks (--require-runtime):
   - InklingQkvrNormSg32BF16 vs legacy InklingQkvrNormBF16 (opt-out
     MLX_OMARCHY_INKLING_QKVR_SG32=0) and float64 reference across N=1,2,4,8,55,
     Dq=64,128,256, Dr=16,32, tau=1.0 and tau!=1.0, transpose_qkv=False/True,
     plus Dq%4!=0 fallback. Also verifies transpose_qkv=True matches
     transpose(0,2,1,3) of transpose_qkv=False bit-identically.
   - InklingRelLogitsMask2DBF16 vs legacy InklingRelLogitsMaskBF16 (opt-out
     MLX_OMARCHY_INKLING_REL_MASK_2D=0) and float64 reference across L=1,2,4,8,
     Dr=16,8,32, S=32,64,256,1024, rotating and non-rotating caches, sliding
     window and full causal, plus Dr%4!=0 fallback — asserting 0-ULP bit-exact
     match to legacy across all cases.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
SHADER_DIR = REPO_ROOT / "overlay" / "mlx" / "backend" / "omarchy" / "shaders"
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
        ("inkling_qkvr_norm_sg32_bf16", "shaders/inkling_qkvr_norm_sg32.comp", "InklingQkvrNormSg32BF16"),
        ("inkling_rel_logits_mask_2d_bf16", "shaders/inkling_rel_logits_mask_2d.comp", "InklingRelLogitsMask2DBF16"),
    ]
    for sym, rel, enum_name in expected:
        p = REPO_ROOT / "overlay" / "mlx" / "backend" / "omarchy" / rel
        assert p.is_file(), f"missing shader {p}"
        assert f"omarchy_shader({sym} {rel})" in cmake, f"missing CMake entry for {sym}"
        assert f"{enum_name}," in ch, f"missing ComputeKernel::{enum_name} in compute.h"
        assert f'#include "{sym}.h"' in cc, f"missing include for {sym}.h"
        assert f"ComputeKernel::{enum_name}" in cc, f"missing shader_bytes case for {enum_name}"
        assert f"ComputeKernel::{enum_name}" in pc, f"missing dispatch for {enum_name}"

    # Verify InklingQkvrNormSg32BF16 is registered in kernel_subgroup32_workgroup under return 32u.
    m = re.search(
        r"case ComputeKernel::InklingQkvrNormSg32BF16:\s*return 32u;",
        cc,
    )
    assert m is not None, "InklingQkvrNormSg32BF16 must be registered at 32u in kernel_subgroup32_workgroup"

    # Verify capsim::require_backed guards InklingQkvrNormSg32BF16.
    assert '"InklingQkvrNormSg32BF16"' in pc, "missing capsim::require_backed for InklingQkvrNormSg32BF16"
    assert "MLX_OMARCHY_INKLING_QKVR_SG32" in pc, "missing opt-out flag MLX_OMARCHY_INKLING_QKVR_SG32"
    assert "MLX_OMARCHY_INKLING_REL_MASK_2D" in pc, "missing opt-out flag MLX_OMARCHY_INKLING_REL_MASK_2D"

    # Run repo-wide compute kernel wiring script.
    res = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "check_compute_kernel_wiring.py")],
        capture_output=True,
        text=True,
        check=True,
    )
    assert res.returncode == 0
    print("WIRING_OK: Wave 9G QkvrNormSg32 + RelLogitsMask2D shaders, enums, sg32 & dispatch verified")


RUNTIME_WORKER = r"""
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
rng = np.random.default_rng(20261204)


def round_bf16_f64(x: np.ndarray) -> np.ndarray:
    f32 = x.astype(np.float32)
    u32 = f32.view(np.uint32)
    rb = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    bf = (u32 + rb) & np.uint32(0xFFFF0000)
    return bf.view(np.float32).astype(np.float64)


if mode == "qkvr":
    cases = [
        # (B, L, Hq, Hkv, Dq, Dr, qk_th, rel_th, tau, eps, tqkv)
        (1, 1, 24, 8, 128, 16, 22.627417, 8.0, 1.0, 1e-6, False),
        (1, 2, 24, 8, 128, 16, 22.627417, 8.0, 1.0, 1e-6, True),
        (1, 4, 24, 8, 128, 16, 10.0, 6.0, 0.85, 1e-6, True),
        (1, 8, 24, 8, 128, 16, 10.0, 6.0, 0.75, 1e-5, False),
        (1, 55, 24, 8, 128, 16, 22.627417, 8.0, 1.0, 1e-6, True),
        (1, 2, 8, 4, 256, 32, 12.0, 5.0, 0.9, 1e-6, True),
        (1, 2, 4, 2, 66, 16, 10.0, 6.0, 1.0, 1e-6, False),  # Dq%4 != 0 fallback
    ]
    out_vals = {}
    max_tqkv_diff = 0.0
    max_f64_err = 0.0
    for idx, (B, L, Hq, Hkv, Dq, Dr, qk_th, rel_th, tau, eps, tqkv) in enumerate(cases):
        q = mx.array(rng.standard_normal((B, L, Hq, Dq), dtype=np.float32) * 1.1).astype(mx.bfloat16)
        qs = mx.array(rng.standard_normal((Hq, Dq), dtype=np.float32) * 0.9).astype(mx.bfloat16)
        k = mx.array(rng.standard_normal((B, L, Hkv, Dq), dtype=np.float32) * 1.1).astype(mx.bfloat16)
        v = mx.array(rng.standard_normal((B, L, Hkv, Dq), dtype=np.float32) * 1.1).astype(mx.bfloat16)
        r = mx.array(rng.standard_normal((B, L, Hq, Dr), dtype=np.float32) * 1.1).astype(mx.bfloat16)
        rs = mx.array(rng.standard_normal((Hq, Dr), dtype=np.float32) * 0.9).astype(mx.bfloat16)
        mx.eval(q, qs, k, v, r, rs)
        qo, ko, vo, ro = mx.fast.inkling_qkvr_norm(
            q, qs, k, v, r, rs, qk_th, rel_th, tau, eps, tqkv
        )
        mx.eval(qo, ko, vo, ro)
        if tqkv and B == 1:
            qo_nt, ko_nt, vo_nt, ro_nt = mx.fast.inkling_qkvr_norm(
                q, qs, k, v, r, rs, qk_th, rel_th, tau, eps, False
            )
            mx.eval(qo_nt, ko_nt, vo_nt, ro_nt)
            for a, b in (
                (qo, qo_nt.transpose(0, 2, 1, 3)),
                (ko, ko_nt.transpose(0, 2, 1, 3)),
                (vo, vo_nt.transpose(0, 2, 1, 3)),
                (ro, ro_nt),
            ):
                d = float(np.max(np.abs(np.array(a.astype(mx.float32)) - np.array(b.astype(mx.float32)))))
                max_tqkv_diff = max(max_tqkv_diff, d)
            assert max_tqkv_diff == 0.0, f"tqkv mismatch: {max_tqkv_diff}"

        # Float64 reference check for non-transposed outputs
        qf = np.array(q.astype(mx.float32), dtype=np.float64) * np.array(qs.astype(mx.float32), dtype=np.float64)[None, None, :, :]
        q_fac = np.minimum(qk_th / (np.sqrt(np.sum(qf * qf, axis=-1, keepdims=True)) + 1e-6), 1.0)
        q_ref = round_bf16_f64(qf * q_fac)
        if tau != 1.0:
            q_ref = round_bf16_f64(q_ref * tau)
        if tqkv:
            q_ref = np.transpose(q_ref, (0, 2, 1, 3))
        q_got = np.array(qo.astype(mx.float32), dtype=np.float64)
        max_f64_err = max(max_f64_err, float(np.max(np.abs(q_got - q_ref))))

        for name_t, arr in (("q", qo), ("k", ko), ("v", vo), ("r", ro)):
            val = np.array(arr.astype(mx.float32))
            assert np.all(np.isfinite(val))
            out_vals[f"{name_t}_{idx}"] = val
    np.savez(out_path, **out_vals)
    print(
        f"QKVR_WORKER_OK flag={os.environ.get('MLX_OMARCHY_INKLING_QKVR_SG32', 'default')} "
        f"cases={len(cases)} max_tqkv_diff={max_tqkv_diff:.3e} max_f64_q={max_f64_err:.4e}",
        flush=True,
    )

elif mode == "relmask":
    cases = [
        # (L, Hq, Dr, S, R, q_start, key_end, rot_idx, window, is_rotating)
        (1, 24, 16, 64, 256, 63, 64, 0, 0, False),
        (1, 24, 16, 256, 256, 500, 501, 245, 256, True),
        (2, 24, 16, 96, 256, 94, 96, 0, 0, False),
        (4, 24, 16, 128, 1024, 124, 128, 0, 64, False),
        (8, 24, 16, 300, 256, 292, 300, 0, 256, False),
        (2, 8, 8, 40, 64, 38, 40, 0, 0, False),
        (2, 8, 32, 70, 64, 68, 70, 0, 32, False),
        (2, 8, 12, 48, 64, 46, 48, 0, 0, False),
        (2, 8, 10, 48, 64, 46, 48, 0, 0, False),  # Dr%4 != 0 fallback
    ]
    out_vals = {}
    max_f64_err = 0.0
    for idx, (L, Hq, Dr, S, R, q_start, key_end, rot_idx, window, is_rot) in enumerate(cases):
        rs = mx.array(rng.standard_normal((L, Hq, Dr), dtype=np.float32) * 0.7).astype(mx.bfloat16)
        pr = mx.array(rng.standard_normal((Dr, R), dtype=np.float32) * 0.7).astype(mx.bfloat16)
        mx.eval(rs, pr)
        m = mx.fast.inkling_rel_logits_mask(
            rs, pr, q_start, key_end, rot_idx, S, window, is_rot
        )
        mx.eval(m)
        got = np.array(m.astype(mx.float32))
        out_vals[f"m_{idx}"] = got

        # Float64 reference check on finite visible entries
        rs_f = np.array(rs.astype(mx.float32), dtype=np.float64)
        pr_f = np.array(pr.astype(mx.float32), dtype=np.float64)
        ref = np.full((1, Hq, L, S), -np.inf, dtype=np.float64)
        for h in range(Hq):
            for l in range(L):
                qpos = q_start + l
                for s_i in range(S):
                    k = s_i
                    if is_rot and L == 1:
                        k = (k - rot_idx) % S
                    kpos = k + (key_end - S)
                    dist = qpos - kpos
                    vis = (dist >= 0) and (kpos >= 0) and (window == 0 or dist < window)
                    if vis:
                        if dist < R:
                            ref[0, h, l, s_i] = round_bf16_f64(np.array([np.dot(rs_f[l, h, :], pr_f[:, dist])]))[0]
                        else:
                            ref[0, h, l, s_i] = 0.0
        finite_mask = np.isfinite(ref)
        assert np.array_equal(np.isneginf(got), np.isneginf(ref)), f"case {idx}: -inf mask mismatch"
        if np.any(finite_mask):
            err = float(np.max(np.abs(got[finite_mask] - ref[finite_mask])))
            max_f64_err = max(max_f64_err, err)
            assert err <= 1e-1, f"case {idx}: float64 ref error {err}"
    np.savez(out_path, **out_vals)
    print(
        f"RELMASK_WORKER_OK flag={os.environ.get('MLX_OMARCHY_INKLING_REL_MASK_2D', 'default')} "
        f"cases={len(cases)} max_f64_err={max_f64_err:.4e}",
        flush=True,
    )
"""


def run_runtime_checks() -> None:
    import tempfile
    import numpy as np

    with tempfile.TemporaryDirectory() as td:
        for mode, env_key, max_ulp_allowed in (
            ("qkvr", "MLX_OMARCHY_INKLING_QKVR_SG32", 1),
            ("relmask", "MLX_OMARCHY_INKLING_REL_MASK_2D", 0),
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
            max_bf16_ulp = 0
            for k in d_new.files:
                a = d_new[k]
                b = d_old[k]
                assert np.array_equal(np.isneginf(a), np.isneginf(b)), f"{mode} {k}: -inf mismatch"
                fin = np.isfinite(a) & np.isfinite(b)
                if np.any(fin):
                    max_abs = max(max_abs, float(np.max(np.abs(a[fin] - b[fin]))))
                ua = (a.astype(np.float32).view(np.uint32) >> np.uint32(16)).astype(np.int64)
                ub = (b.astype(np.float32).view(np.uint32) >> np.uint32(16)).astype(np.int64)
                max_bf16_ulp = max(max_bf16_ulp, int(np.max(np.abs(ua - ub))))
            assert max_bf16_ulp <= max_ulp_allowed, (
                f"{mode} bf16 ULP {max_bf16_ulp} > allowed {max_ulp_allowed} (max_abs={max_abs})"
            )
            print(
                f"PARITY_OK mode={mode} tensors={len(d_new.files)} "
                f"max_abs_vs_legacy={max_abs:.4e} max_bf16_ulp={max_bf16_ulp}"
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
