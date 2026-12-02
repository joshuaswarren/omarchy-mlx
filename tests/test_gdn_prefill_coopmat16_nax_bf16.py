#!/usr/bin/env python3
"""Off-M5 contract and numerical parity tests for GatedDeltaPrefillCoopmat16NaxBF16."""
from pathlib import Path
import re
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SHADER = ROOT / "overlay/mlx/backend/omarchy/shaders/gated_delta_prefill_coopmat16_nax.comp"
CMAKE = ROOT / "overlay/mlx/backend/omarchy/CMakeLists.txt"
COMPUTE_H = ROOT / "overlay/mlx/backend/omarchy/compute.h"
COMPUTE_CPP = ROOT / "overlay/mlx/backend/omarchy/compute.cpp"
DEVICE_H = ROOT / "overlay/mlx/backend/omarchy/device.h"
PRIMITIVES_CPP = ROOT / "overlay/mlx/backend/omarchy/primitives.cpp"


def _bf16_round(x: np.ndarray) -> np.ndarray:
    f = np.asarray(x, dtype=np.float32)
    u = f.view(np.uint32)
    rounded = ((u.astype(np.uint64) + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint32) << 16
    return rounded.view(np.float32)


def _bf16_split(x: np.ndarray):
    hi = _bf16_round(x)
    lo = _bf16_round(x.astype(np.float32) - hi)
    return hi, lo


def _ref_gdn_f64(q, k, v, g, beta, h0):
    T, Dk = q.shape
    Dv = v.shape[1]
    S = h0.astype(np.float64).copy()  # [Dv, Dk]
    out = np.zeros((T, Dv), dtype=np.float64)
    for t in range(T):
        S = S * float(g[t])
        kt = k[t].astype(np.float64)
        qt = q[t].astype(np.float64)
        vt = v[t].astype(np.float64)
        bt = float(beta[t])
        pred = S @ kt
        delta = bt * (vt - pred)
        S = S + np.outer(delta, kt)
        out[t] = S @ qt
    return out, S


def _sim_gdn_nax_c16(q, k, v, g, beta, h0):
    T, Dk = q.shape
    Dv = v.shape[1]
    assert Dk == 128 and Dv == 16
    q_bf = _bf16_round(q)
    k_bf = _bf16_round(k)
    v_bf = _bf16_round(v)
    b_bf = _bf16_round(beta)
    S = h0.T.astype(np.float32).copy()  # [128, 16]
    out = np.zeros((T, Dv), dtype=np.float32)
    C = 16
    FLT_MIN = np.float32(1.17549435e-38)

    for t0 in range(0, T, C):
        valid = min(C, T - t0)
        gv = np.zeros(C, dtype=np.float32)
        bv = np.zeros(C, dtype=np.float32)
        for i in range(valid):
            gv[i] = np.log(np.maximum(np.float32(g[t0 + i]), FLT_MIN))
            bv[i] = b_bf[t0 + i]
        gamma_s = np.cumsum(gv, dtype=np.float32)
        gamC = np.exp(gamma_s[C - 1])
        gam_r = np.exp(gamma_s)
        bg_r = bv * gam_r
        dec_r = np.where(np.arange(C) < valid, np.exp(gamma_s[C - 1] - gamma_s), np.float32(0.0))

        Kc = np.zeros((C, Dk), dtype=np.float32)
        Qc = np.zeros((C, Dk), dtype=np.float32)
        Vc = np.zeros((C, Dv), dtype=np.float32)
        Kc[:valid] = k_bf[t0:t0 + valid]
        Qc[:valid] = q_bf[t0:t0 + valid]
        Vc[:valid] = v_bf[t0:t0 + valid]

        kkt = np.zeros((C, C), dtype=np.float32)
        qkt = np.zeros((C, C), dtype=np.float32)
        ks = np.zeros((C, Dv), dtype=np.float32)
        qs = np.zeros((C, Dv), dtype=np.float32)
        for kk in range(8):
            Ka = Kc[:, kk * 16:(kk + 1) * 16]
            Qa = Qc[:, kk * 16:(kk + 1) * 16]
            kkt += Ka @ Ka.T
            qkt += Qa @ Ka.T
            Shi, Slo = _bf16_split(S[kk * 16:(kk + 1) * 16, :])
            ks += Ka @ Shi + Ka @ Slo
            qs += Qa @ Shi + Qa @ Slo

        N = np.zeros((C, C), dtype=np.float32)
        for r in range(C):
            for c in range(r):
                N[r, c] = kkt[r, c] * bv[r] * np.exp(gamma_s[r] - gamma_s[c])

        Tinv = np.eye(C, dtype=np.float32)
        for col in range(C):
            for rr in range(col + 1, C):
                acc_v = np.float32(0.0)
                for jj in range(col, rr):
                    acc_v = np.float32(acc_v - N[rr, jj] * Tinv[jj, col])
                Tinv[rr, col] = acc_v

        rhs = Vc * bv[:, None] - ks * bg_r[:, None]
        Thi, Tlo = _bf16_split(Tinv)
        Rhi, Rlo = _bf16_split(rhs)
        delta = Thi @ Rhi + Thi @ Rlo + Tlo @ Rhi

        Qtri = np.zeros((C, C), dtype=np.float32)
        for r in range(C):
            for c in range(r + 1):
                Qtri[r, c] = qkt[r, c] * np.exp(gamma_s[r] - gamma_s[c])
        Qhi, Qlo = _bf16_split(Qtri)
        Dhi, Dlo = _bf16_split(delta)
        y_chunk = Qhi @ Dhi + Qhi @ Dlo + Qlo @ Dhi + qs * gam_r[:, None]
        out[t0:t0 + valid] = _bf16_round(y_chunk[:valid])

        delta_dec = delta * dec_r[:, None]
        DDhi, DDlo = _bf16_split(delta_dec)
        for kk in range(8):
            Ka = Kc[:, kk * 16:(kk + 1) * 16]
            kd = Ka.T @ DDhi + Ka.T @ DDlo
            S[kk * 16:(kk + 1) * 16, :] = S[kk * 16:(kk + 1) * 16, :] * gamC + kd
    return out, S.T


def test_wiring_and_contract() -> None:
    src = SHADER.read_text()
    assert "layout(local_size_x = 32) in;" in src
    assert "coopmat<bfloat16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>" in src
    assert "coopmat<bfloat16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>" in src
    assert "coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>" in src
    assert "gl_MatrixUseAccumulator" in src
    # Never rely on bf16 accumulator cooperative matrix support on Borealis/G17C.
    assert "coopmat<bfloat16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>" not in src
    # Shared memory budget: 8192 + 1024 + 1024 + 4*512 + 128 = 12,416 B.
    shmem = 8 * 256 * 4 + 256 * 4 + 256 * 4 + 4 * 256 * 2 + 2 * 16 * 4
    assert shmem == 12416 <= 32768

    assert "gated_delta_prefill_coopmat16_nax_bf16" in CMAKE.read_text()
    assert "gdn_prefill_coopmat16_nax_default_part" in DEVICE_H.read_text()
    assert 'device_name.find("G17C")' in DEVICE_H.read_text()
    assert "GatedDeltaPrefillCoopmat16NaxBF16" in COMPUTE_CPP.read_text()
    assert "GatedDeltaPrefillCoopmat16NaxBF16" in PRIMITIVES_CPP.read_text()

    ch = COMPUTE_H.read_text()
    m = re.search(r"enum class ComputeKernel[^{]*\{(.*?)\};", ch, re.S)
    assert m is not None
    entries = [
        line.split("//")[0].strip().rstrip(",")
        for line in m.group(1).splitlines()
        if line.split("//")[0].strip()
    ]
    assert entries[-1] == "Count"
    assert entries.index("GatherMmTileCoopmat16BF16") < entries.index("GatedDeltaPrefillCoopmat16NaxBF16") < entries.index("Count")


def test_numerical_parity_c16_nax() -> None:
    rng = np.random.default_rng(20261202)
    cases = [
        ("aligned_64_f32g", 64, False, True, True),
        ("ragged_73_bf16g", 73, False, False, True),
        ("ragged_257_zero_h0", 257, False, True, False),
        ("long_512_f32g", 512, False, True, True),
        ("extreme_decay_128", 128, True, True, True),
    ]
    for name, T, extreme_g, g_f32, nonzero_h0 in cases:
        q = rng.normal(0, 0.25, (T, 128)).astype(np.float32)
        k = rng.normal(0, 0.25, (T, 128)).astype(np.float32)
        q /= np.linalg.norm(q, axis=-1, keepdims=True) + 1e-6
        k /= np.linalg.norm(k, axis=-1, keepdims=True) + 1e-6
        v = rng.normal(0, 0.5, (T, 16)).astype(np.float32)
        if extreme_g:
            g = np.exp(rng.uniform(-22.0, -0.01, T)).astype(np.float32)
            g[T // 3] = 0.0  # softplus underflow edge case
        else:
            g = np.exp(rng.uniform(-1.5, -0.01, T)).astype(np.float32)
        if not g_f32:
            g = _bf16_round(g)
        beta = rng.uniform(0.05, 0.95, T).astype(np.float32)
        h0 = rng.normal(0, 0.2, (16, 128)).astype(np.float32) if nonzero_h0 else np.zeros((16, 128), dtype=np.float32)

        ref_y, ref_s = _ref_gdn_f64(_bf16_round(q), _bf16_round(k), _bf16_round(v), g, _bf16_round(beta), h0)
        ref_y_bf = _bf16_round(ref_y)
        got_y, got_s = _sim_gdn_nax_c16(q, k, v, g, beta, h0)

        assert np.all(np.isfinite(got_y)) and np.all(np.isfinite(got_s)), f"non-finite in {name}"
        y_l2 = float(np.linalg.norm(got_y - ref_y_bf) / max(np.linalg.norm(ref_y_bf), 1e-12))
        s_l2 = float(np.linalg.norm(got_s - ref_s) / max(np.linalg.norm(ref_s), 1e-12))
        assert y_l2 <= 0.002, f"{name}: y_l2={y_l2}"
        assert s_l2 <= 0.001, f"{name}: s_l2={s_l2}"


if __name__ == "__main__":
    test_wiring_and_contract()
    test_numerical_parity_c16_nax()
    print("ALL_GDN_PREFILL_COOPMAT16_NAX_BF16_TESTS_PASS")
