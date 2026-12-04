#!/usr/bin/env python3
"""Wave 9E tests: vectorized vec4/uvec2 subgroup-32 Inkling-2 RMSNorm+cast and
MessageGate pre-norm + down_proj (N=1 register-cached, N=2..4 streaming).

Unit/wiring tests run without mlx installed; pass --require-runtime on Apple
Silicon Linux GPU hardware to execute float64-referenced accuracy + legacy
parity checks inside timeout-bounded subprocesses.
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
    rms_shader = SHADERS_DIR / "inkling_rms_norm_cast_vec4.comp"
    mg_shader = SHADERS_DIR / "inkling_message_gate_pre_down_vec4_sg32.comp"
    assert rms_shader.is_file(), f"missing {rms_shader}"
    assert mg_shader.is_file(), f"missing {mg_shader}"

    rms_src = rms_shader.read_text()
    assert "GL_KHR_shader_subgroup_arithmetic" in rms_src
    assert "shared float s_sg[8];" in rms_src

    mg_src = mg_shader.read_text()
    assert "GL_KHR_shader_subgroup_arithmetic" in mg_src
    assert "#if BATCH_MODE == 0" in mg_src
    assert "shared float s_red[2][8];" in mg_src
    assert "shared float s_red[8][8];" in mg_src
    assert "uvec2 values[];" in mg_src

    cmake = (OMARCHY_DIR / "CMakeLists.txt").read_text()
    for target in (
        "inkling_rms_norm_cast_vec4_sg32_bf16 shaders/inkling_rms_norm_cast_vec4.comp",
        "inkling_message_gate_pre_down_vec4_sg32_bf16 shaders/inkling_message_gate_pre_down_vec4_sg32.comp -DBATCH_MODE=0",
        "inkling_message_gate_pre_down_batch4_vec4_sg32_bf16 shaders/inkling_message_gate_pre_down_vec4_sg32.comp -DBATCH_MODE=1",
    ):
        assert target in cmake, f"missing CMake target: {target}"

    compute_h = (OMARCHY_DIR / "compute.h").read_text()
    count_pos = compute_h.rfind("Count,")
    assert count_pos > 0
    for enum_name in (
        "InklingRmsNormCastVec4Sg32BF16",
        "InklingMessageGatePreDownVec4Sg32BF16",
        "InklingMessageGatePreDownBatch4Vec4Sg32BF16",
    ):
        pos = compute_h.find(enum_name)
        assert 0 <= pos < count_pos, f"{enum_name} must be declared before Count"

    compute_cpp = (OMARCHY_DIR / "compute.cpp").read_text()
    for sym in (
        "inkling_rms_norm_cast_vec4_sg32_bf16.h",
        "inkling_message_gate_pre_down_vec4_sg32_bf16.h",
        "inkling_message_gate_pre_down_batch4_vec4_sg32_bf16.h",
        "case ComputeKernel::InklingRmsNormCastVec4Sg32BF16:",
        "case ComputeKernel::InklingMessageGatePreDownVec4Sg32BF16:",
        "case ComputeKernel::InklingMessageGatePreDownBatch4Vec4Sg32BF16:",
    ):
        assert sym in compute_cpp, f"missing in compute.cpp: {sym}"
    # Each enum must appear at least twice (shader_code + kernel_subgroup32_workgroup).
    for enum_name in (
        "ComputeKernel::InklingRmsNormCastVec4Sg32BF16",
        "ComputeKernel::InklingMessageGatePreDownVec4Sg32BF16",
        "ComputeKernel::InklingMessageGatePreDownBatch4Vec4Sg32BF16",
    ):
        assert compute_cpp.count(enum_name) >= 2, f"missing sg32 registration for {enum_name}"

    prims = (OMARCHY_DIR / "primitives.cpp").read_text()
    for needle in (
        "MLX_OMARCHY_INKLING_RMSNORM_VEC4",
        "InklingRmsNormCastVec4Sg32BF16",
        "MLX_OMARCHY_INKLING_MG_PREDOWN_VEC4",
        'sel == "vec4"',
        'sel == "batch4_vec4"',
        "InklingMessageGatePreDownVec4Sg32BF16",
        "InklingMessageGatePreDownBatch4Vec4Sg32BF16",
    ):
        assert needle in prims, f"missing in primitives.cpp: {needle}"

    capsim = (
        REPO_ROOT / "overlay" / "tests" / "omarchy" / "test_capability_simulation.cpp"
    ).read_text()
    assert "InklingMessageGatePreDownVec4Sg32BF16" in capsim
    assert "InklingMessageGatePreDownBatch4Vec4Sg32BF16" in capsim
    print("WIRING_OK: Wave 9E shaders, enums, sg32 registration, dispatch & capsim verified")


RUNTIME_WORKER = r"""
import os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.environ["REPO_ROOT"], "scripts"))
import mlx_provenance
prov = mlx_provenance.installed_provenance()
print(mlx_provenance.provenance_line(prov), flush=True)
assert prov["verified"] == "match", f"provenance mismatch: {prov}"

import mlx.core as mx

def bf16_round_np(x_f64):
    x32 = x_f64.astype(np.float32)
    u = x32.view(np.uint32)
    rb = np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    return ((u + rb) & np.uint32(0xFFFF0000)).view(np.float32).astype(np.float64)

def ref_rms_norm_cast_f64(x_np, w_np, eps):
    x64 = x_np.astype(np.float64)
    inv = 1.0 / np.sqrt(np.mean(x64 * x64, axis=-1, keepdims=True) + eps)
    y = x64 * inv
    if w_np is not None:
        y = y * w_np.astype(np.float64)
    return bf16_round_np(y).astype(np.float32)

def ref_mg_predown_f64(h_np, m_np, w_np, eps):
    h64 = h_np.astype(np.float64)
    m64 = m_np.astype(np.float64)
    inv_h = 1.0 / np.sqrt(np.mean(h64 * h64, axis=-1, keepdims=True) + eps)
    inv_m = 1.0 / np.sqrt(np.mean(m64 * m64, axis=-1, keepdims=True) + eps)
    nh = bf16_round_np(h64 * inv_h)
    nm = bf16_round_np(m64 * inv_m)
    cat = np.concatenate([nh, nm], axis=-1)
    out = cat @ w_np.astype(np.float64).T
    return bf16_round_np(out).astype(np.float32)

def to_f32_np(a):
    mx.eval(a)
    return np.array(a.astype(mx.float32))

mode = sys.argv[1]
rng = np.random.default_rng(20261204)
eps = 1e-6

if mode == "rms":
    cases = [
        (1, 256, True, 0),
        (1, 2304, True, 0),
        (2, 2304, True, 0),
        (3, 2304, True, 0),
        (4, 2304, True, 0),
        (8, 2304, True, 0),
        (2, 2048, False, 0),
        (4, 3072, True, 0),
        (2, 3076, True, 0),  # > 3072 fallback
        (2, 2304, True, 1),  # unaligned slice offset fallback
    ]
    out_vals = {}
    max_f64 = 0.0
    for idx, (N, D, has_w, slice_off) in enumerate(cases):
        x_full = rng.standard_normal((N, D + slice_off), dtype=np.float32) * 0.75
        x_np = np.ascontiguousarray(x_full[:, slice_off:])
        x_mx = mx.array(x_full)[:, slice_off:] if slice_off else mx.array(x_np)
        w_np = None
        w_mx = None
        if has_w:
            w_f = (rng.standard_normal((D,), dtype=np.float32) * 0.25 + 1.0)
            w_mx = mx.array(w_f).astype(mx.bfloat16)
            w_np = to_f32_np(w_mx)
        y = mx.fast.inkling_rms_norm_cast(x_mx, w_mx, eps)
        y_np = to_f32_np(y)
        ref = ref_rms_norm_cast_f64(x_np, w_np, eps)
        d64 = float(np.max(np.abs(y_np - ref)))
        max_f64 = max(max_f64, d64)
        assert np.all(np.isfinite(y_np)), f"non-finite in rms case {idx}"
        assert d64 <= 0.03, f"rms case {idx} f64 diff {d64}"
        out_vals[idx] = y_np
    np.savez(sys.argv[2], **{str(k): v for k, v in out_vals.items()})
    print(f"RMS_WORKER_OK mode={os.environ.get('MLX_OMARCHY_INKLING_RMSNORM_VEC4', 'default')} cases={len(cases)} max_f64={max_f64:.4e}", flush=True)

elif mode == "mg":
    cases = [
        (1, 256, 32, 0),
        (1, 2048, 64, 0),
        (1, 2304, 64, 0),
        (2, 2304, 64, 0),
        (3, 2304, 64, 0),
        (4, 2304, 64, 0),
        (2, 2304, 64, 8),    # 4-elem aligned row stride
        (4, 2304, 64, 4),    # 4-elem aligned row stride
        (2, 2304, 64, 2),    # unaligned row stride -> fallback
        (1, 3076, 32, 0),    # N=1 D>3072 -> fallback
        (2, 4096, 32, 0),    # N=2 D=4096 streaming vec4
        (5, 2304, 64, 0),    # N=5 -> batch_sg32
        (8, 2304, 64, 0),    # N=8 -> batch_sg32
    ]
    out_vals = {}
    max_f64 = 0.0
    for idx, (N, D, R, pad) in enumerate(cases):
        h_full = rng.standard_normal((N, D + pad), dtype=np.float32) * 0.5
        m_full = rng.standard_normal((N, D + pad), dtype=np.float32) * 0.5
        h_np = np.ascontiguousarray(h_full[:, :D])
        m_np = np.ascontiguousarray(m_full[:, :D])
        h_mx = mx.array(h_full)[:, :D] if pad else mx.array(h_np)
        m_mx = mx.array(m_full)[:, :D] if pad else mx.array(m_np)
        w_f = rng.standard_normal((R, 2 * D), dtype=np.float32) * (1.0 / np.sqrt(2.0 * D))
        w_mx = mx.array(w_f).astype(mx.bfloat16)
        w_np = to_f32_np(w_mx)
        y = mx.fast.inkling_message_gate_pre_down(h_mx, m_mx, w_mx, eps)
        y_np = to_f32_np(y)
        ref = ref_mg_predown_f64(h_np, m_np, w_np, eps)
        d64 = float(np.max(np.abs(y_np - ref)))
        max_f64 = max(max_f64, d64)
        assert np.all(np.isfinite(y_np)), f"non-finite in mg case {idx}"
        assert d64 <= 0.03, f"mg case {idx} (N={N},D={D},R={R},pad={pad}) f64 diff {d64}"
        out_vals[idx] = y_np
    np.savez(sys.argv[2], **{str(k): v for k, v in out_vals.items()})
    print(f"MG_WORKER_OK mode={os.environ.get('MLX_OMARCHY_INKLING_MG_PREDOWN_VEC4', 'default')} cases={len(cases)} max_f64={max_f64:.4e}", flush=True)
"""


def run_runtime_checks() -> None:
    import tempfile
    import numpy as np

    with tempfile.TemporaryDirectory() as td:
        for mode, env_key in (
            ("rms", "MLX_OMARCHY_INKLING_RMSNORM_VEC4"),
            ("mg", "MLX_OMARCHY_INKLING_MG_PREDOWN_VEC4"),
        ):
            out_new = os.path.join(td, f"{mode}_new.npz")
            out_old = os.path.join(td, f"{mode}_old.npz")
            for label, flag, out_path in (("vec4", "1", out_new), ("legacy", "0", out_old)):
                env = dict(os.environ)
                env["REPO_ROOT"] = str(REPO_ROOT)
                env[env_key] = flag
                env.pop("MLX_OMARCHY_MG_PREDOWN", None)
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
            max_ulp = 0
            for k in sorted(d_new.files, key=int):
                a = d_new[k]
                b = d_old[k]
                diff = float(np.max(np.abs(a - b)))
                max_abs = max(max_abs, diff)
                # BF16 ULP distance on top 16 bits of float32
                ua = a.view(np.uint32) >> np.uint32(16)
                ub = b.view(np.uint32) >> np.uint32(16)
                # Map sign-magnitude to ordered int32 for exact ULP diff
                ia = np.where((ua & 0x8000) != 0, 0x8000 - ua.astype(np.int32), ua.astype(np.int32))
                ib = np.where((ub & 0x8000) != 0, 0x8000 - ub.astype(np.int32), ub.astype(np.int32))
                ulp = int(np.max(np.abs(ia - ib)))
                max_ulp = max(max_ulp, ulp)
            print(
                f"PARITY_OK mode={mode} cases={len(d_new.files)} "
                f"max_abs_vs_legacy={max_abs:.4e} max_bf16_ulp={max_ulp}"
            )
            assert max_ulp <= 1, f"{mode}: max_bf16_ulp={max_ulp} > 1 (max_abs={max_abs})"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--require-runtime", action="store_true")
    args = ap.parse_args()
    run_wiring_checks()
    if args.require_runtime:
        run_runtime_checks()


if __name__ == "__main__":
    main()
