#!/usr/bin/env python3
"""Wave 9F tests: vectorized uvec2/vec4 subgroup-32 Inkling-2 MoE router scores
(64-lane 2-SG, 0 shmem, 0 barriers, exact BATCH_MAX=1/4/8 with 0.0
multi-vs-single float32 diff) and 0-ULP vec4 multi-WG InklingNormApplyVec4F32.

Unit/wiring tests run without mlx installed; pass --require-runtime on Apple
Silicon Linux GPU hardware to execute float64-referenced accuracy, 0.0
multi-vs-single bit-identity, and 0-ULP legacy parity checks inside
timeout-bounded subprocesses.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
OMARCHY_DIR = REPO_ROOT / "overlay" / "mlx" / "backend" / "omarchy"
SHADERS_DIR = OMARCHY_DIR / "shaders"


def run_wiring_checks() -> None:
    rt_shader = SHADERS_DIR / "inkling_moe_router_scores_vec4_sg32.comp"
    na_shader = SHADERS_DIR / "inkling_norm_apply_vec4_f32.comp"
    assert rt_shader.is_file(), f"missing {rt_shader}"
    assert na_shader.is_file(), f"missing {na_shader}"

    rt_src = rt_shader.read_text()
    assert "layout(local_size_x = 64" in rt_src
    assert "GL_KHR_shader_subgroup_arithmetic" in rt_src
    assert "uvec2 values[];" in rt_src
    assert "vec4 values[];" in rt_src

    na_src = na_shader.read_text()
    assert "layout(local_size_x = 256" in na_src
    assert "vec4 values[];" in na_src
    assert "gl_WorkGroupID.y" in na_src

    cmake = (OMARCHY_DIR / "CMakeLists.txt").read_text()
    for target in (
        "inkling_moe_router_scores_vec4_sg32_f32 shaders/inkling_moe_router_scores_vec4_sg32.comp -DBATCH_MAX=1",
        "inkling_moe_router_scores_batch4_vec4_sg32_f32 shaders/inkling_moe_router_scores_vec4_sg32.comp -DBATCH_MAX=4",
        "inkling_moe_router_scores_batch8_vec4_sg32_f32 shaders/inkling_moe_router_scores_vec4_sg32.comp -DBATCH_MAX=8",
        "inkling_norm_apply_vec4_f32 shaders/inkling_norm_apply_vec4_f32.comp",
    ):
        assert target in cmake, f"missing CMake target: {target}"

    compute_h = (OMARCHY_DIR / "compute.h").read_text()
    count_pos = compute_h.rfind("Count,")
    assert count_pos > 0
    enums = (
        "InklingMoeRouterScoresVec4Sg32F32",
        "InklingMoeRouterScoresBatch4Vec4Sg32F32",
        "InklingMoeRouterScoresBatch8Vec4Sg32F32",
        "InklingNormApplyVec4F32",
    )
    for e in enums:
        pos = compute_h.find(e)
        assert 0 <= pos < count_pos, f"{e} must be declared before Count"

    compute_cpp = (OMARCHY_DIR / "compute.cpp").read_text()
    for e in enums[:3]:
        assert compute_cpp.count(f"ComputeKernel::{e}") >= 2, f"missing sg32 registration for {e}"
    assert "ComputeKernel::InklingNormApplyVec4F32" in compute_cpp

    prims = (OMARCHY_DIR / "primitives.cpp").read_text()
    for needle in (
        "MLX_OMARCHY_INKLING_ROUTER_VEC4",
        "MLX_OMARCHY_INKLING_NORM_APPLY_VEC4",
        *enums,
    ):
        assert needle in prims, f"missing in primitives.cpp: {needle}"
    print("WIRING_OK: Wave 9F Router + NormApply vec4 shaders, enums, sg32 & dispatch verified")


RUNTIME_WORKER = r"""
import math, os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.environ["REPO_ROOT"], "scripts"))
import mlx_provenance
prov = mlx_provenance.installed_provenance()
print(mlx_provenance.provenance_line(prov), flush=True)
assert prov["verified"] == "match", f"provenance mismatch: {prov}"

import mlx.core as mx

def ref_router_f64(x_np, w_np, bias_np, top_k, route_scale, eps):
    x64 = x_np.astype(np.float64)
    w64 = w_np.astype(np.float64)
    scores = 1.0 / (1.0 + np.exp(-(x64 @ w64.T)))
    biased = scores + bias_np.astype(np.float64)[None, :]
    N, E = scores.shape
    idx = np.zeros((N, top_k), dtype=np.int32)
    wts = np.zeros((N, top_k), dtype=np.float32)
    for t in range(N):
        order = np.argsort(-biased[t], kind="stable")[:top_k]
        idx[t] = order
        s = scores[t, order]
        wts[t] = (s / (np.sum(s) + eps) * route_scale).astype(np.float32)
    return idx, wts

mode = sys.argv[1]
rng = np.random.default_rng(20261207)

if mode == "router":
    cases = [
        (1, 128, 2304, 8),
        (2, 128, 2304, 8),
        (3, 128, 2304, 8),
        (4, 128, 2304, 8),
        (5, 128, 2304, 8),
        (6, 128, 2304, 8),
        (8, 128, 2304, 8),
        (9, 128, 512, 8),   # >8 uses N=1 grid.y
        (4, 129, 512, 8),   # odd E
        (2, 128, 258, 8),   # D%4 != 0 fallback
    ]
    out_vals = {}
    max_f64 = 0.0
    max_multi_vs_single = 0.0
    for idx, (N, E, D, top_k) in enumerate(cases):
        x_mx = mx.array(rng.standard_normal((1, N, D), dtype=np.float32) * 0.4).astype(mx.bfloat16)
        w_mx = mx.array(rng.standard_normal((E, D), dtype=np.float32) * 0.05)
        b_mx = mx.array(rng.standard_normal((E,), dtype=np.float32) * 0.1)
        mx.eval(x_mx, w_mx, b_mx)
        ti, tw = mx.fast.inkling_moe_router(x_mx, w_mx, b_mx, top_k, 8.0, 1e-20)
        mx.eval(ti, tw)
        ti_np = np.array(ti).reshape(N, top_k)
        tw_np = np.array(tw).reshape(N, top_k)
        assert np.all(np.isfinite(tw_np))

        if 2 <= N <= 8:
            si_list, sw_list = [], []
            for t in range(N):
                st_i, st_w = mx.fast.inkling_moe_router(x_mx[:, t:t+1, :], w_mx, b_mx, top_k, 8.0, 1e-20)
                mx.eval(st_i, st_w)
                si_list.append(np.array(st_i).reshape(1, top_k))
                sw_list.append(np.array(st_w).reshape(1, top_k))
            si_ref = np.concatenate(si_list, axis=0)
            sw_ref = np.concatenate(sw_list, axis=0)
            assert np.array_equal(ti_np, si_ref), f"router idx multi!=single in case {idx}"
            d_ms = float(np.max(np.abs(tw_np - sw_ref)))
            max_multi_vs_single = max(max_multi_vs_single, d_ms)
            assert d_ms == 0.0, f"router wt multi!=single diff {d_ms} in case {idx}"

        ref_i, ref_w = ref_router_f64(
            np.array(x_mx.astype(mx.float32)).reshape(N, D),
            np.array(w_mx),
            np.array(b_mx),
            top_k,
            8.0,
            1e-20,
        )
        d64 = float(np.max(np.abs(tw_np - ref_w)))
        max_f64 = max(max_f64, d64)
        assert np.array_equal(ti_np, ref_i), f"router topk mismatch vs f64 in case {idx}"
        assert d64 < 5e-6, f"router wt f64 diff {d64} in case {idx}"
        out_vals[f"i_{idx}"] = ti_np
        out_vals[f"w_{idx}"] = tw_np
    np.savez(sys.argv[2], **out_vals)
    print(
        f"ROUTER_WORKER_OK flag={os.environ.get('MLX_OMARCHY_INKLING_ROUTER_VEC4', 'default')} "
        f"cases={len(cases)} max_f64={max_f64:.3e} multi_vs_single={max_multi_vs_single:.3e}",
        flush=True,
    )

elif mode == "normapply":
    cases = [
        (1, 2304),
        (2, 2304),
        (4, 2304),
        (8, 2304),
        (2, 2048),
        (2, 258),   # D%4 != 0 fallback
    ]
    out_vals = {}
    inv_s = 1.0 / math.sqrt(5.0)
    for idx, (L, C) in enumerate(cases):
        st = mx.array(rng.standard_normal((1, 3, C), dtype=np.float32) * 0.5).astype(mx.bfloat16)
        xb = mx.array(rng.standard_normal((1, L, C), dtype=np.float32) * 0.5).astype(mx.bfloat16)
        cw = mx.array(rng.standard_normal((C, 4, 1), dtype=np.float32) * 0.25).astype(mx.bfloat16)
        br = mx.array(rng.standard_normal((1, L, C), dtype=np.float32) * 0.5).astype(mx.bfloat16)
        rf = mx.array(rng.standard_normal((1, L, C), dtype=np.float32) * 0.5)
        mx.eval(st, xb, cw, br, rf)
        pa_res, pa_norm, pa_st = mx.fast.inkling_post_attn_conv_norm(st, xb, cw, br, inv_s, 1e-6, True)
        pm_nh, pm_nn, pm_st = mx.fast.inkling_post_mlp_conv_res(st, xb, cw, rf, inv_s, 1e-6)
        mx.eval(pa_res, pa_norm, pa_st, pm_nh, pm_nn, pm_st)
        out_vals[f"pa_norm_{idx}"] = np.array(pa_norm.astype(mx.float32))
        out_vals[f"pm_nn_{idx}"] = np.array(pm_nn.astype(mx.float32))
        assert np.all(np.isfinite(out_vals[f"pa_norm_{idx}"]))
        assert np.all(np.isfinite(out_vals[f"pm_nn_{idx}"]))
    np.savez(sys.argv[2], **out_vals)
    print(
        f"NORMAPPLY_WORKER_OK flag={os.environ.get('MLX_OMARCHY_INKLING_NORM_APPLY_VEC4', 'default')} "
        f"cases={len(cases)}",
        flush=True,
    )
"""


def run_runtime_checks() -> None:
    import tempfile
    import numpy as np

    with tempfile.TemporaryDirectory() as td:
        for mode, env_key, expect_exact in (
            ("router", "MLX_OMARCHY_INKLING_ROUTER_VEC4", False),
            ("normapply", "MLX_OMARCHY_INKLING_NORM_APPLY_VEC4", True),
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
            for k in sorted(d_new.files):
                a, b = d_new[k], d_old[k]
                if np.issubdtype(a.dtype, np.integer):
                    assert np.array_equal(a, b), f"{mode} int mismatch on {k}"
                else:
                    max_abs = max(max_abs, float(np.max(np.abs(a - b))))
            print(f"PARITY_OK mode={mode} max_abs_vs_legacy={max_abs:.3e}")
            if expect_exact:
                assert max_abs == 0.0, f"{mode}: expected 0-ULP bit-exact, got {max_abs}"
            else:
                assert max_abs < 5e-6, f"{mode}: max_abs_vs_legacy={max_abs}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--require-runtime", action="store_true")
    args = ap.parse_args()
    run_wiring_checks()
    if args.require_runtime:
        run_runtime_checks()


if __name__ == "__main__":
    main()
