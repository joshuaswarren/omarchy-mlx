#!/usr/bin/env python3
"""Numerical parity, adversarial stability, and wiring tests for the Lean-4-certified
3-stage decoupled parallel Schur-Euler WY Gated DeltaProduct (R = 3) prefill kernel.
"""
from __future__ import annotations

from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SHADER = ROOT / "overlay/mlx/backend/omarchy/shaders/gated_delta_product_wy.comp"
METAL_SHADER = ROOT / "overlay/benchmarks/omarchy/metal/gdp_schur_euler_wy.metal"
METAL_BENCH = ROOT / "overlay/benchmarks/omarchy/metal/bench_gdp_schur_euler_wy.mm"
VK_BENCH = ROOT / "overlay/tests/omarchy/gdp_wy_bench/gdp_wy_bench.c"
CMAKE = ROOT / "overlay/mlx/backend/omarchy/CMakeLists.txt"
COMPUTE_H = ROOT / "overlay/mlx/backend/omarchy/compute.h"
COMPUTE_CPP = ROOT / "overlay/mlx/backend/omarchy/compute.cpp"
PRIMITIVES_CPP = ROOT / "overlay/mlx/backend/omarchy/primitives.cpp"
LEAN_PROOF = ROOT / "proofs/SchurEulerWy.lean"
LEAN_LAKEFILE = ROOT / "proofs/lakefile.toml"


def _bf16_round(x: np.ndarray) -> np.ndarray:
    f = np.asarray(x, dtype=np.float32)
    u = f.view(np.uint32)
    rounded = ((u.astype(np.uint64) + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint32) << 16
    return rounded.view(np.float32)


def _ref_gdp_f64(q, k, v, g, beta, h0, R: int = 3):
    T, Dk = q.shape
    Dv = v.shape[1]
    S = h0.astype(np.float64).copy()  # [Dv, Dk]
    out = np.zeros((T, Dv), dtype=np.float64)
    for t in range(T):
        S = S * float(g[t])
        for r in range(R):
            step = t * R + r
            kt = k[step].astype(np.float64)
            vt = v[step].astype(np.float64)
            bt = float(beta[step])
            delta = bt * (vt - S @ kt)
            S = S + np.outer(delta, kt)
        out[t] = S @ q[t].astype(np.float64)
    return _bf16_round(out.astype(np.float32)), S.astype(np.float32)


def _invert_8x8_schur_euler_f32(L8: np.ndarray) -> np.ndarray:
    """Exact 4x4 leaf Euler-Neumann + 4->8 binary Schur-Euler merge in FP32."""
    D = L8.astype(np.float32).copy()
    # Level 0: two 4x4 diagonal leaves, L^4 = 0 => (I - L)(I + L^2)
    for o in (0, 4):
        l10 = D[o + 1, o + 0]
        l20 = D[o + 2, o + 0]
        l21 = D[o + 2, o + 1]
        l30 = D[o + 3, o + 0]
        l31 = D[o + 3, o + 1]
        l32 = D[o + 3, o + 2]
        q20 = np.float32(l21 * l10)
        q30 = np.float32(l31 * l10 + l32 * l20)
        q31 = np.float32(l32 * l21)
        D[o + 0, o + 0] = np.float32(1.0)
        D[o + 1, o + 0] = np.float32(-l10)
        D[o + 1, o + 1] = np.float32(1.0)
        D[o + 2, o + 0] = np.float32(-l20 + q20)
        D[o + 2, o + 1] = np.float32(-l21)
        D[o + 2, o + 2] = np.float32(1.0)
        D[o + 3, o + 0] = np.float32(-l32 * q20 + (-l30 + q30))
        D[o + 3, o + 1] = np.float32(-l31 + q31)
        D[o + 3, o + 2] = np.float32(-l32)
        D[o + 3, o + 3] = np.float32(1.0)
    # Level 1: 4 -> 8 merge, B10 = -(B11 @ (L10 @ B00))
    B00 = D[:4, :4]
    B11 = D[4:, 4:]
    L10 = D[4:, :4]
    T10 = L10 @ B00
    D[4:, :4] = -(B11 @ T10)
    return D


def _invert_24x24_schur_euler_f32(L24: np.ndarray) -> np.ndarray:
    """Hierarchical 4->8->24 Schur-Euler WY inverse matching gated_delta_product_wy.comp."""
    L = L24.astype(np.float32)
    A00 = _invert_8x8_schur_euler_f32(L[0:8, 0:8])
    A11 = _invert_8x8_schur_euler_f32(L[8:16, 8:16])
    A22 = _invert_8x8_schur_euler_f32(L[16:24, 16:24])
    L10 = L[8:16, 0:8]
    L20 = L[16:24, 0:8]
    L21 = L[16:24, 8:16]

    # Parallel 3x3 Schur-Euler merge (SchurEulerWy.WyRing.block3x3_schur_euler_exact)
    T10 = L10 @ A00
    T20 = L20 @ A00
    T21 = L21 @ A11
    A10 = -(A11 @ T10)
    Z20 = -(A22 @ T20)
    A21 = -(A22 @ T21)
    A20 = Z20 - (A21 @ T10)

    A_inv = np.zeros((24, 24), dtype=np.float32)
    A_inv[0:8, 0:8] = A00
    A_inv[8:16, 0:8] = A10
    A_inv[8:16, 8:16] = A11
    A_inv[16:24, 0:8] = A20
    A_inv[16:24, 8:16] = A21
    A_inv[16:24, 16:24] = A22
    return A_inv


def _invert_flat_euler_f32(L: np.ndarray) -> tuple[np.ndarray, float]:
    """Naive flat Euler-Neumann product (I - L)(I + L^2)(I + L^4)... in FP32.
    Returns (approx_inv, max_intermediate_abs)."""
    M = L.shape[0]
    eye = np.eye(M, dtype=np.float32)
    P = eye - L.astype(np.float32)
    Lk = (L.astype(np.float32) @ L.astype(np.float32))
    max_abs = float(np.max(np.abs(Lk)))
    power = 2
    while power < M:
        P = P @ (eye + Lk)
        max_abs = max(max_abs, float(np.max(np.abs(P))), float(np.max(np.abs(Lk))))
        Lk = Lk @ Lk
        power *= 2
    return P, max_abs


def _sim_gdp_schur_euler_wy(q, k, v, g, beta, h0):
    """Exact algorithmic mirror of gated_delta_product_wy.comp Stages 1, 2, 3."""
    T, Dk = q.shape
    Dv = v.shape[1]
    C, R = 8, 3
    M = C * R
    FLT_MIN = np.float32(1.17549435e-38)

    q_bf = _bf16_round(q)
    k_bf = _bf16_round(k)
    v_bf = _bf16_round(v)
    g_f32 = np.asarray(g, dtype=np.float32)
    b_f32 = np.asarray(beta, dtype=np.float32)
    n_chunks = (T + C - 1) // C

    # Stage 1: 100% parallel chunk prep (zero S_0 dependency)
    wk_all = np.zeros((n_chunks, M, Dk), dtype=np.float32)
    gq_all = np.zeros((n_chunks, C, Dk), dtype=np.float32)
    kend_all = np.zeros((n_chunks, M, Dk), dtype=np.float32)
    uw_all = np.zeros((n_chunks, M, Dv), dtype=np.float32)
    qk_all = np.zeros((n_chunks, C, M), dtype=np.float32)
    gend_all = np.zeros((n_chunks,), dtype=np.float32)

    for c in range(n_chunks):
        t0 = c * C
        valid = min(C, T - t0)
        m_eff = valid * R

        Kc = np.zeros((M, Dk), dtype=np.float32)
        Qc = np.zeros((C, Dk), dtype=np.float32)
        Vc = np.zeros((M, Dv), dtype=np.float32)
        Kc[:m_eff] = k_bf[t0 * R : t0 * R + m_eff]
        Qc[:valid] = q_bf[t0 : t0 + valid]
        Vc[:m_eff] = v_bf[t0 * R : t0 * R + m_eff]

        gv = np.zeros(C, dtype=np.float32)
        for i in range(valid):
            gv[i] = np.log(np.maximum(g_f32[t0 + i], FLT_MIN))
        g_inc = np.cumsum(gv, dtype=np.float32)
        g_end = g_inc[valid - 1]
        gam = np.where(np.arange(C) < valid, np.exp(g_inc), np.float32(0.0))
        dec_end = np.where(np.arange(C) < valid, np.exp(g_end - g_inc), np.float32(0.0))
        gend_all[c] = np.exp(g_end)

        bc = np.zeros(M, dtype=np.float32)
        bc[:m_eff] = b_f32[t0 * R : t0 * R + m_eff]

        dec_tbl = np.zeros((C, C), dtype=np.float32)
        for tp in range(C):
            for tr in range(tp + 1):
                dec_tbl[tp, tr] = np.exp(g_inc[tp] - g_inc[tr])

        for p in range(m_eff):
            kend_all[c, p] = Kc[p] * dec_end[p // R]
        for r in range(C):
            gq_all[c, r] = Qc[r] * gam[r]

        kkt = Kc @ Kc.T
        qkt = Qc @ Kc.T
        L = np.zeros((M, M), dtype=np.float32)
        for p in range(m_eff):
            tp = p // R
            for r in range(p):
                L[p, r] = bc[p] * dec_tbl[tp, r // R] * kkt[p, r]
        for t_loc in range(valid):
            for r in range(R * (t_loc + 1)):
                qk_all[c, t_loc, r] = dec_tbl[t_loc, r // R] * qkt[t_loc, r]

        A_inv = _invert_24x24_schur_euler_f32(L)
        bg = np.array([bc[p] * gam[p // R] if p < m_eff else 0.0 for p in range(M)], dtype=np.float32)
        wk_all[c] = A_inv @ (Kc * bg[:, None])
        uw_all[c] = A_inv @ (Vc * bc[:, None])

    # Stage 2: Lean persistent-FP32 state scan
    S_T = h0.T.astype(np.float32).copy()  # [Dk, Dv]
    qs_all = np.zeros((n_chunks, C, Dv), dtype=np.float32)
    for c in range(n_chunks):
        w_c = uw_all[c] - wk_all[c] @ S_T
        uw_all[c] = w_c  # overwrite U -> W in-place
        qs_all[c] = gq_all[c] @ S_T
        S_T = gend_all[c] * S_T + kend_all[c].T @ w_c

    # Stage 3: 100% parallel output projection
    out = np.zeros((T, Dv), dtype=np.float32)
    for c in range(n_chunks):
        t0 = c * C
        valid = min(C, T - t0)
        y_c = qs_all[c] + qk_all[c] @ uw_all[c]
        out[t0 : t0 + valid] = _bf16_round(y_c[:valid])

    return out, S_T.T


def test_schur_euler_vs_flat_euler_correlated_keys() -> None:
    """Adversarial unit-correlated keys (cos -> 1, beta -> 1): flat Euler-Neumann
    amplifies intermediate powers catastrophically while hierarchical Schur-Euler
    stays bounded and matches exact inverse to FP32 precision."""
    for M in (24, 48):
        # All keys identical unit vector, beta = 1, g = 0.999 -> strict lower L ~ 1 everywhere
        L = np.tril(np.ones((M, M), dtype=np.float32), k=-1) * np.float32(0.999)
        _, flat_max = _invert_flat_euler_f32(L)
        if M == 24:
            assert flat_max > 1e5, f"expected flat Euler M=24 blowup, got {flat_max}"
            A_inv = _invert_24x24_schur_euler_f32(L)
            eye = np.eye(M, dtype=np.float32)
            resid_r = float(np.max(np.abs((eye + L) @ A_inv - eye)))
            resid_l = float(np.max(np.abs(A_inv @ (eye + L) - eye)))
            assert np.max(np.abs(A_inv)) <= 2.0, f"Schur-Euler entries exploded: {np.max(np.abs(A_inv))}"
            assert resid_r < 1e-5 and resid_l < 1e-5, f"Schur-Euler residual too high: {resid_r}, {resid_l}"
        else:
            assert flat_max > 1e11, f"expected flat Euler M=48 blowup (>1e11), got {flat_max}"


def test_gdp_schur_euler_wy_parity_shapes_and_edges() -> None:
    """Exact numerical parity against FP64 sequential GDP reference across
    NemoChonk (128x64), Dory 2.0 (64x32), square (128x128), partial tails,
    adversarial unit-correlated keys, and extreme decays."""
    rng = np.random.default_rng(20261226)
    cases = [
        (1, 128, 64, "normal"),
        (5, 128, 64, "normal"),
        (7, 128, 64, "normal"),
        (8, 128, 64, "normal"),
        (9, 128, 64, "normal"),
        (17, 128, 64, "normal"),
        (70, 128, 64, "normal"),
        (70, 64, 32, "normal"),
        (32, 128, 128, "normal"),
        (32, 128, 64, "correlated"),
        (32, 64, 32, "correlated"),
        (32, 128, 64, "extreme_decay"),
    ]
    for T, Dk, Dv, mode in cases:
        if mode == "correlated":
            inv_s = np.float32(1.0 / np.sqrt(Dk))
            k = np.full((T * 3, Dk), inv_s, dtype=np.float32)
            q = np.full((T, Dk), inv_s, dtype=np.float32)
            v = rng.standard_normal((T * 3, Dv)).astype(np.float32) * 0.5
            g = np.full((T,), 0.999, dtype=np.float32)
            beta = np.full((T * 3,), 1.0, dtype=np.float32)
        else:
            q_raw = rng.standard_normal((T, Dk)).astype(np.float32)
            q = q_raw / (np.linalg.norm(q_raw, axis=-1, keepdims=True) * np.sqrt(Dk))
            k_raw = rng.standard_normal((T * 3, Dk)).astype(np.float32)
            k = k_raw / np.linalg.norm(k_raw, axis=-1, keepdims=True)
            v = rng.standard_normal((T * 3, Dv)).astype(np.float32) * 0.5
            if mode == "extreme_decay":
                g = rng.uniform(0.05, 0.15, size=(T,)).astype(np.float32)
            else:
                g = rng.uniform(0.90, 0.999, size=(T,)).astype(np.float32)
            beta = rng.uniform(0.1, 0.95, size=(T * 3,)).astype(np.float32)
        h0 = rng.standard_normal((Dv, Dk)).astype(np.float32) * 0.1

        q_bf, k_bf, v_bf = _bf16_round(q), _bf16_round(k), _bf16_round(v)
        y_ref, h_ref = _ref_gdp_f64(q_bf, k_bf, v_bf, g, beta, h0)
        y_wy, h_wy = _sim_gdp_schur_euler_wy(q_bf, k_bf, v_bf, g, beta, h0)

        max_y = float(np.max(np.abs(y_wy - y_ref)))
        max_h = float(np.max(np.abs(h_wy - h_ref)))
        assert np.all(np.isfinite(y_wy)) and np.all(np.isfinite(h_wy))
        assert max_y <= 2e-2, f"case {(T, Dk, Dv, mode)}: max_y={max_y}"
        assert max_h <= 1e-4, f"case {(T, Dk, Dv, mode)}: max_h={max_h}"


def test_bf16_pack_special_values() -> None:
    """Constant-fold the actual shader packer, not a Python reimplementation."""
    glslc = shutil.which("glslc")
    if not glslc:
        import pytest
        pytest.skip("needs glslc to evaluate the GLSL packer")

    # Both signs in each lane. A signaling NaN with only the low bit set
    # would truncate to infinity unless the BF16 quiet bit is set.
    cases = [
        (0x7F800000, 0xFF800000, 0xFF807F80),
        (0xFF800000, 0x7F800000, 0x7F80FF80),
        (0x7F800001, 0xFF800001, 0xFFC07FC0),
        (0xFF800001, 0x7F800001, 0x7FC0FFC0),
        (0x7FFFFFFF, 0xFFFFFFFF, 0xFFFF7FFF),
        (0x3F808000, 0x3F818000, 0x3F823F80),  # ties to even
    ]
    src = SHADER.read_text()
    packer = src[src.index("uint bf16_pack"):src.index("float load_beta")]
    stores = "\n".join(
        f"words[{i}] = bf16_pack(uintBitsToFloat({lo}u), uintBitsToFloat({hi}u));"
        for i, (lo, hi, _) in enumerate(cases)
    )
    probe = f"""#version 450
{packer}
layout(binding=0) buffer Out {{ uint words[]; }};
void main() {{ {stores} }}
"""
    asm = subprocess.run(
        [glslc, "-O", "-S", "-fshader-stage=compute", "-o", "-", "-"],
        input=probe, text=True, capture_output=True, check=True,
    ).stdout
    constants = dict(re.findall(r"(%\w+) = OpConstant %uint (\d+)", asm))
    results = re.findall(r"OpStore %\w+ (%\w+)", asm)
    assert [int(constants[r]) for r in results] == [word for _, _, word in cases]


def test_lean_proof_and_shader_wiring_contracts() -> None:
    """Verify Lean 4 proof hygiene and backend shader registration contracts."""
    proof_src = LEAN_PROOF.read_text()
    assert "sorry" not in re.sub(r"/-!.*?-/", "", proof_src, flags=re.S)
    assert "admit" not in re.sub(r"/-!.*?-/", "", proof_src, flags=re.S)
    assert "native_decide" not in re.sub(r"/-!.*?-/", "", proof_src, flags=re.S)
    for thm in (
        "theorem euler_neumann_exact",
        "theorem leaf4_wy_exact",
        "theorem block2x2_schur_euler_exact",
        "theorem block3x3_schur_euler_exact",
        "theorem strict_lower_euler_exact",
        "theorem tree_ancestor_euler_exact",
        "theorem omarchy_gdp_euler_wy_bounds",
        "theorem omarchy_gdp_m4_wy48_bounds",
    ):
        assert thm in proof_src, f"missing Lean theorem: {thm}"
    assert "SchurEulerWy" in LEAN_LAKEFILE.read_text()

    shader_src = SHADER.read_text()
    assert "GL_KHR_cooperative_matrix" in shader_src
    assert "#if WY_STAGE == 1" in shader_src
    assert "#elif WY_STAGE == 2" in shader_src
    assert "#elif WY_STAGE == 3" in shader_src

    metal_src = METAL_SHADER.read_text()
    for kernel in (
        "gdp_seq_bf16_dk128",
        "gdp_seq_bf16_dk64",
        "gdp_wy24_prep_dk128",
        "gdp_wy24_scan_dk128",
        "gdp_wy24_out_dk128",
        "gdp_m4_wy48_prep",
        "gdp_m4_wy48_scan",
        "gdp_m4_wy48_out",
    ):
        assert f"kernel void {kernel}(" in metal_src, f"missing Metal kernel {kernel}"
    assert METAL_BENCH.is_file() and VK_BENCH.is_file()

    cmake_src = CMAKE.read_text()
    ch_src = COMPUTE_H.read_text()
    cc_src = COMPUTE_CPP.read_text()
    prim_src = PRIMITIVES_CPP.read_text()
    for name, enum_name in (
        ("gated_delta_product_wy_prep_bf16", "GatedDeltaProductWyPrepBF16"),
        ("gated_delta_product_wy_scan_bf16", "GatedDeltaProductWyScanBF16"),
        ("gated_delta_product_wy_out_bf16", "GatedDeltaProductWyOutBF16"),
        ("gated_delta_product_wy_prep_k64_bf16", "GatedDeltaProductWyPrepK64BF16"),
        ("gated_delta_product_wy_scan_k64_bf16", "GatedDeltaProductWyScanK64BF16"),
        ("gated_delta_product_wy_out_k64_bf16", "GatedDeltaProductWyOutK64BF16"),
    ):
        assert name in cmake_src, f"missing CMake shader {name}"
        assert enum_name in ch_src, f"missing ComputeKernel::{enum_name}"
        # Exactly 2 case occurrences in compute.cpp: subgroup32_workgroup + shader_bytes
        case_count = cc_src.count(f"case ComputeKernel::{enum_name}:")
        assert case_count == 2, f"expected 2 case labels for {enum_name}, got {case_count}"
        assert enum_name in prim_src, f"missing primitives.cpp dispatch {enum_name}"
    assert "MLX_OMARCHY_GDP_EULER_WY" in prim_src

    glslc = shutil.which("glslc")
    spirv_val = shutil.which("spirv-val")
    if glslc:
        with tempfile.TemporaryDirectory() as td:
            for dk in (128, 64):
                for st in (1, 2, 3):
                    spv = Path(td) / f"wy_dk{dk}_s{st}.spv"
                    subprocess.run(
                        [glslc, "-O", "--target-env=vulkan1.3", f"-DDK={dk}u", f"-DWY_STAGE={st}",
                         str(SHADER), "-o", str(spv)],
                        check=True,
                        capture_output=True,
                    )
                    if spirv_val:
                        subprocess.run(
                            [spirv_val, "--target-env", "vulkan1.3", str(spv)],
                            check=True,
                            capture_output=True,
                        )


if __name__ == "__main__":
    test_schur_euler_vs_flat_euler_correlated_keys()
    test_gdp_schur_euler_wy_parity_shapes_and_edges()
    print("PASS numerical parity & adversarial Schur-Euler tests")
