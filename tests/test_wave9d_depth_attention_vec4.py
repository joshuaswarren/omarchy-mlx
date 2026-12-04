# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Contract and GPU parity tests for Wave 9D single-dispatch 4-state-pipelined
vec4 subgroup-32 DepthAttentionVec4Sg32F32 and DepthAttentionNormVec4Sg32BF16.

Offline tests validate shader/enum/CMake/dispatch contracts and wiring with
zero MLX runtime dependency.

Run with --require-runtime on a Vulkan GPU host to verify parity against the
legacy split route (MLX_OMARCHY_INKLING_DEPTH_VEC4=0) and an independent
float64 NumPy reference across K=1..11, Q=1..3, N=1..8, D=256..3328 (including
unaligned fallback D=257 and over-cap fallback D=3328), bf16 and f32 norm
weights, and per-query vs shared norm weights (all GPU work runs in
timeout-bounded subprocesses).
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
OMARCHY_DIR = ROOT / "overlay" / "mlx" / "backend" / "omarchy"
SHADERS_DIR = OMARCHY_DIR / "shaders"


class Wave9DDepthAttentionVec4ContractTests(unittest.TestCase):
    def test_shaders_and_wiring_present(self):
        da = (SHADERS_DIR / "depth_attention_vec4.comp").read_text(encoding="utf-8")
        dan = (SHADERS_DIR / "depth_attention_norm_vec4.comp").read_text(
            encoding="utf-8"
        )
        for src in (da, dan):
            self.assertIn(
                "layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;",
                src,
            )
            self.assertIn("vec4 values[];", src)
            self.assertIn("shared float s_sg[32][8];", src)
            self.assertIn("subgroupMax(", src)
            self.assertIn("subgroupAdd(", src)
        self.assertIn("pack_bf16_vec4(", dan)
        self.assertIn("load_nw4(", dan)
        self.assertNotIn("shared float s_acc[", dan)

        cmake = (OMARCHY_DIR / "CMakeLists.txt").read_text(encoding="utf-8")
        self.assertIn("omarchy_shader(depth_attention_vec4_sg32_f32 ", cmake)
        self.assertIn("omarchy_shader(depth_attention_norm_vec4_sg32_bf16 ", cmake)

        compute_h = (OMARCHY_DIR / "compute.h").read_text(encoding="utf-8")
        compute_cpp = (OMARCHY_DIR / "compute.cpp").read_text(encoding="utf-8")
        prims = (OMARCHY_DIR / "primitives.cpp").read_text(encoding="utf-8")
        for sym in ("DepthAttentionVec4Sg32F32", "DepthAttentionNormVec4Sg32BF16"):
            self.assertIn(f"{sym},", compute_h)
            self.assertGreaterEqual(compute_cpp.count(f"case ComputeKernel::{sym}:"), 2)
            self.assertIn(sym, prims)
        self.assertIn("MLX_OMARCHY_INKLING_DEPTH_VEC4", prims)

    def test_wiring_script_passes(self):
        proc = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "check_compute_kernel_wiring.py")],
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(proc.returncode, 0, f"{proc.stdout}\n{proc.stderr}")


def _run_gpu_child(
    env_extra: dict[str, str], script: str, timeout_s: int = 120
) -> dict:
    env = os.environ.copy()
    env.update(env_extra)
    try:
        proc = subprocess.run(
            [sys.executable, "-c", script],
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired as exc:
        raise AssertionError(
            f"GPU child timed out after {timeout_s}s with env={env_extra}"
        ) from exc
    if proc.returncode != 0:
        raise AssertionError(
            f"GPU child failed rc={proc.returncode} env={env_extra}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    for line in proc.stdout.splitlines():
        if line.startswith("JSON:"):
            return json.loads(line[5:])
    raise AssertionError(
        f"Missing JSON line from GPU child:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )


def _np_depth_attention_f64(
    blocks: np.ndarray, partial: np.ndarray, queries: np.ndarray, scale: float
) -> np.ndarray:
    s = np.concatenate([blocks, partial[None, :, :]], axis=0).astype(np.float64)
    q = queries.astype(np.float64)
    scores = np.einsum("mnd,qd->nqm", s, q) * float(scale)
    scores -= np.max(scores, axis=-1, keepdims=True)
    w = np.exp(scores)
    w /= np.sum(w, axis=-1, keepdims=True)
    return np.einsum("nqm,mnd->nqd", w, s)


def run_runtime_checks(require_runtime: bool = False) -> None:
    try:
        import mlx.core  # noqa: F401
    except ImportError:
        if require_runtime:
            raise
        print("SKIP runtime checks: mlx unavailable")
        return

    sys.path.insert(0, str(ROOT / "scripts"))
    from mlx_provenance import installed_provenance, provenance_line

    prov = installed_provenance()
    print(provenance_line(prov))
    if require_runtime and prov.get("verified") != "match":
        raise AssertionError(f"Provenance mismatch: {prov}")

    parity_script = r"""
import json, math, numpy as np, mlx.core as mx
cases = [
    ("inkling_K1_N1_Q1_D2304",  1, 1, 1, 2304, "bf16", False),
    ("inkling_K6_N1_Q2_D2304",  6, 1, 2, 2304, "bf16", True),
    ("inkling_K11_N4_Q1_D2304", 11, 4, 1, 2304, "bf16", False),
    ("inkling_K11_N8_Q2_D2304", 11, 8, 2, 2304, "f32",  True),
    ("odd_fb_K3_N2_Q1_D257",    3, 2, 1, 257,  "bf16", False),
    ("mid_K7_N3_Q3_D1024",      7, 3, 3, 1024, "f32",  True),
    ("cap_K5_N2_Q1_D3072",      5, 2, 1, 3072, "bf16", False),
    ("over_fb_K4_N1_Q1_D3328",  4, 1, 1, 3328, "bf16", False),
]
out = {}
for name, K, N, Q, D, nw_dt, per_q in cases:
    rng = np.random.default_rng(700 + K * 13 + N * 7 + Q * 3 + D)
    b = mx.array(rng.standard_normal((K, 1, N, D)).astype(np.float32))
    p = mx.array(rng.standard_normal((1, N, D)).astype(np.float32))
    q = mx.array(rng.standard_normal((Q, D)).astype(np.float32))
    nw_shape = (Q, D) if per_q else (D,)
    nw_np = rng.uniform(0.5, 1.5, size=nw_shape).astype(np.float32)
    nw = mx.array(nw_np).astype(mx.bfloat16 if nw_dt == "bf16" else mx.float32)
    scale = 1.0 / math.sqrt(float(D))
    mx.eval(b, p, q, nw)
    y_da = mx.fast.depth_attention(b, p, q, scale)
    y_dan = mx.fast.depth_attention_norm(b, p, q, nw, scale, 1e-6)
    mx.eval(y_da, y_dan)
    out[name] = {
        "da": np.array(y_da, dtype=np.float32).ravel()[:64].tolist(),
        "dan": np.array(y_dan.astype(mx.float32)).ravel()[:64].tolist(),
    }

# Full float64 reference case (K=7 exercises 4-state loop + tail)
rng = np.random.default_rng(2026)
K, N, Q, D = 7, 2, 2, 2304
b_np = rng.standard_normal((K, N, D)).astype(np.float32)
p_np = rng.standard_normal((N, D)).astype(np.float32)
q_np = rng.standard_normal((Q, D)).astype(np.float32)
nw_np = rng.uniform(0.5, 1.5, size=(Q, D)).astype(np.float32)
scale = 1.0 / math.sqrt(float(D))
b = mx.array(b_np[:, None, :, :])
p = mx.array(p_np[None, :, :])
q = mx.array(q_np)
nw = mx.array(nw_np).astype(mx.bfloat16)
y_da = mx.fast.depth_attention(b, p, q, scale)
y_dan = mx.fast.depth_attention_norm(b, p, q, nw, scale, 1e-6)
mx.eval(y_da, y_dan)
out["_f64"] = {
    "b": b_np.tolist(),
    "p": p_np.tolist(),
    "q": q_np.tolist(),
    "nw": np.array(nw.astype(mx.float32)).tolist(),
    "scale": scale,
    "y_da": np.array(y_da, dtype=np.float32).reshape(N, Q, D).tolist(),
    "y_dan": np.array(y_dan.astype(mx.float32)).reshape(N, Q, D).tolist(),
}
print("JSON:" + json.dumps(out))
"""
    res_v4 = _run_gpu_child({}, parity_script)
    res_base = _run_gpu_child({"MLX_OMARCHY_INKLING_DEPTH_VEC4": "0"}, parity_script)

    checked = 0
    max_da_diff = 0.0
    max_dan_diff = 0.0
    for k, info in res_v4.items():
        if k.startswith("_"):
            continue
        da_d = float(
            np.max(np.abs(np.asarray(info["da"]) - np.asarray(res_base[k]["da"])))
        )
        dan_d = float(
            np.max(np.abs(np.asarray(info["dan"]) - np.asarray(res_base[k]["dan"])))
        )
        max_da_diff = max(max_da_diff, da_d)
        max_dan_diff = max(max_dan_diff, dan_d)
        if da_d >= 1e-5:
            raise AssertionError(f"depth_attention mismatch on {k}: max_abs={da_d}")
        if dan_d >= 2e-2:
            raise AssertionError(
                f"depth_attention_norm mismatch on {k}: max_abs={dan_d}"
            )
        checked += 1
    print(
        f"PASS DepthAttentionVec4Sg32F32 & NormVec4Sg32BF16: {checked}/{checked} cases "
        f"(max_da_diff={max_da_diff:.2e}, max_dan_diff={max_dan_diff:.2e})"
    )

    d = res_v4["_f64"]
    ref_da = _np_depth_attention_f64(
        np.asarray(d["b"]), np.asarray(d["p"]), np.asarray(d["q"]), d["scale"]
    )
    got_da = np.asarray(d["y_da"], dtype=np.float64)
    f64_da_err = float(np.max(np.abs(got_da - ref_da)))
    if f64_da_err >= 1e-5:
        raise AssertionError(
            f"float64 ref depth_attention mismatch: max_abs={f64_da_err}"
        )

    nw64 = np.asarray(d["nw"], dtype=np.float64)
    rms = np.sqrt(np.mean(ref_da * ref_da, axis=-1, keepdims=True) + 1e-6)
    ref_dan = (ref_da / rms) * nw64[None, :, :]
    got_dan = np.asarray(d["y_dan"], dtype=np.float64)
    f64_dan_err = float(np.max(np.abs(got_dan - ref_dan)))
    if f64_dan_err >= 2e-2:
        raise AssertionError(
            f"float64 ref depth_attention_norm mismatch: max_abs={f64_dan_err}"
        )
    print(
        f"PASS float64 NumPy reference (da_max_abs={f64_da_err:.2e}, dan_max_abs={f64_dan_err:.4f})"
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--require-runtime", action="store_true")
    args = ap.parse_args()

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(
        Wave9DDepthAttentionVec4ContractTests
    )
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    if not res.wasSuccessful():
        return 1
    run_runtime_checks(require_runtime=args.require_runtime)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
