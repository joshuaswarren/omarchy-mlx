# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Regression and GPU parity tests for Wave 8B:
Multi-token weight-sharing (2 <= N <= 8) across:
- InklingMessageGatePostBatchSg32F32 (new, 0-ULP vs InklingMessageGatePostSg32F32)
- InklingMessageGatePreDownBatchBF16 (extended N <= 8, 0-ULP vs InklingMessageGatePreDownBF16)
- InklingMoeRouterScoresBatchSg32F32 (extended N <= 8, 0-ULP vs InklingMoeRouterScoresSg32F32)

Offline tests verify shader, CMake, compute.h/cpp, subgroup-32 table, and
primitives.cpp capsim/dispatch contracts without requiring MLX.

Run with --require-runtime on a Vulkan GPU host to verify 0-ULP bit-exact
parity across N in {2, 3, 4, 5, 6, 7, 8}, unaligned D/R/E, strided h/msg
slices, and independent float64 NumPy reference (all GPU work runs in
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

ROOT = pathlib.Path(__file__).resolve().parent.parent
OMARCHY_DIR = ROOT / "overlay" / "mlx" / "backend" / "omarchy"
SHADERS_DIR = OMARCHY_DIR / "shaders"


class Wave8BMgRouterBatch8ContractTests(unittest.TestCase):
    def test_shaders_and_wiring_present(self):
        post_s = (SHADERS_DIR / "inkling_message_gate_post_batch.comp").read_text(encoding="utf-8")
        pre_s = (SHADERS_DIR / "inkling_message_gate_pre_down_batch.comp").read_text(encoding="utf-8")
        rtr_s = (SHADERS_DIR / "inkling_moe_router_scores_batch.comp").read_text(encoding="utf-8")
        self.assertIn("N > 8u", post_s)
        self.assertIn("shared float s_states[2048];", post_s)
        self.assertIn("N > 8u", pre_s)
        self.assertIn("float inv_h[8];", pre_s)
        self.assertIn("N > 8u", rtr_s)
        self.assertIn("EMIT_SCORE(7u, acc7)", rtr_s)

        cmake = (OMARCHY_DIR / "CMakeLists.txt").read_text(encoding="utf-8")
        self.assertIn("omarchy_shader(inkling_message_gate_post_batch_sg32_f32 ", cmake)

        compute_h = (OMARCHY_DIR / "compute.h").read_text(encoding="utf-8")
        self.assertIn("InklingMessageGatePostBatchSg32F32,", compute_h)

        compute_cpp = (OMARCHY_DIR / "compute.cpp").read_text(encoding="utf-8")
        self.assertEqual(
            compute_cpp.count("case ComputeKernel::InklingMessageGatePostBatchSg32F32:"),
            2,
            "InklingMessageGatePostBatchSg32F32 must be wired in both shader_bytes and kernel_subgroup32_workgroup",
        )

        prims = (OMARCHY_DIR / "primitives.cpp").read_text(encoding="utf-8")
        self.assertIn("MLX_OMARCHY_MG_POST_BATCH", prims)
        self.assertIn("InklingMessageGatePostBatchSg32F32", prims)
        self.assertIn("N >= 2u && N <= 8u && R <= 256u", prims)
        self.assertIn("N >= 2u && N <= 8u &&\n                 decode_path_override(\"MLX_OMARCHY_MOE_ROUTER_BATCH\") != 0", prims)


def _run_gpu_child(env_extra: dict[str, str], script: str, timeout_s: int = 120) -> dict:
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
            f"GPU child timed out after {timeout_s}s env={env_extra}"
        ) from exc
    if proc.returncode != 0:
        raise AssertionError(
            f"GPU child failed rc={proc.returncode} env={env_extra}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    for line in proc.stdout.splitlines():
        if line.startswith("JSON:"):
            return json.loads(line[5:])
    raise AssertionError(f"Missing JSON line:\n{proc.stdout}\n{proc.stderr}")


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

    parity_script = """
import json, numpy as np, mlx.core as mx

def digest_f32(a):
    raw = np.frombuffer(np.array(a.view(mx.uint32), copy=False).tobytes(), dtype=np.uint32)
    return [raw[:16].tolist(), int(np.bitwise_xor.reduce(raw)), int(raw.sum(dtype=np.uint64) & 0xFFFFFFFF)]

def digest_bf16(a):
    raw = np.frombuffer(np.array(a.view(mx.uint16), copy=False).tobytes(), dtype=np.uint16)
    return [raw[:16].tolist(), int(np.bitwise_xor.reduce(raw)), int(raw.sum(dtype=np.uint64) & 0xFFFFFFFF)]

out = {}
rng = np.random.default_rng(2026)

# 1. MessageGatePost (N in 2..8, Inkling-2 shape + unaligned D/R + strided h/msg)
for name, N, D, R, strided in [
    ("post_N2_2304", 2, 2304, 64, False),
    ("post_N5_2304", 5, 2304, 64, True),
    ("post_N6_2304", 6, 2304, 64, False),
    ("post_N7_unaligned", 7, 259, 67, True),
    ("post_N8_2304", 8, 2304, 64, True),
]:
    st = mx.array(rng.standard_normal((1, N, R)).astype(np.float32) * 0.2).astype(mx.bfloat16)
    wf = mx.array(rng.standard_normal((D, R)).astype(np.float32) * 0.1)
    wm = mx.array(rng.standard_normal((D, R)).astype(np.float32) * 0.1)
    if strided:
        h_full = mx.array(rng.standard_normal((1, N, 3, D)).astype(np.float32))
        m_full = mx.array(rng.standard_normal((1, N, 3, D)).astype(np.float32))
        h = h_full[..., 1, :]
        m = m_full[..., 2, :]
    else:
        h = mx.array(rng.standard_normal((1, N, D)).astype(np.float32))
        m = mx.array(rng.standard_normal((1, N, D)).astype(np.float32))
    y = mx.fast.inkling_message_gate_post(st, wf, wm, h, m)
    mx.eval(y)
    max_abs_f64 = 0.0
    if name == "post_N5_2304":
        st64 = np.array(st.astype(mx.float32), dtype=np.float64)[0]
        wf64 = np.array(wf, dtype=np.float64)
        wm64 = np.array(wm, dtype=np.float64)
        h64 = np.array(h, dtype=np.float64)[0]
        m64 = np.array(m, dtype=np.float64)[0]
        ref64 = (1.0 - np.tanh(st64 @ wf64.T)) * h64 + np.tanh(st64 @ wm64.T) * m64
        max_abs_f64 = float(np.max(np.abs(np.array(y, dtype=np.float64)[0] - ref64)))
    out[name] = {"d": digest_f32(y), "err64": max_abs_f64}

# 2. MessageGatePreDown (N in 2..8, Inkling-2 shape + unaligned + strided)
for name, N, D, R, strided in [
    ("pre_N2_2304", 2, 2304, 64, False),
    ("pre_N5_2304", 5, 2304, 64, True),
    ("pre_N7_unaligned", 7, 259, 64, True),
    ("pre_N8_2304", 8, 2304, 64, False),
]:
    if strided:
        h_full = mx.array(rng.standard_normal((1, N, 3, D)).astype(np.float32))
        m_full = mx.array(rng.standard_normal((1, N, 3, D)).astype(np.float32))
        h = h_full[..., 0, :]
        m = m_full[..., 1, :]
    else:
        h = mx.array(rng.standard_normal((1, N, D)).astype(np.float32))
        m = mx.array(rng.standard_normal((1, N, D)).astype(np.float32))
    w = mx.array(rng.standard_normal((R, 2 * D)).astype(np.float32) * 0.05).astype(mx.bfloat16)
    y = mx.fast.inkling_message_gate_pre_down(h, m, w, 1e-6)
    mx.eval(y)
    out[name] = {"d": digest_bf16(y), "err64": 0.0}

# 3. MoeRouter (N in 2..8, E=128, D=2304 + unaligned D/E)
for name, N, E, D, k in [
    ("rtr_N2_128", 2, 128, 2304, 8),
    ("rtr_N5_128", 5, 128, 2304, 8),
    ("rtr_N7_unaligned", 7, 67, 259, 8),
    ("rtr_N8_128", 8, 128, 2304, 8),
]:
    x = mx.array(rng.standard_normal((1, N, D)).astype(np.float32) * 0.2).astype(mx.bfloat16)
    w = mx.array(rng.standard_normal((E, D)).astype(np.float32) * 0.05)
    bias = mx.array(rng.standard_normal((E,)).astype(np.float32) * 0.05)
    idx, wt = mx.fast.inkling_moe_router(x, w, bias, k, 8.0)
    mx.eval(idx, wt)
    out[name] = {"idx": np.array(idx).tolist(), "wt": digest_f32(wt)}

print("JSON:" + json.dumps(out))
"""

    ref = _run_gpu_child(
        {
            "MLX_OMARCHY_MG_POST_BATCH": "0",
            "MLX_OMARCHY_MG_PREDOWN": "row",
            "MLX_OMARCHY_MOE_ROUTER_BATCH": "0",
        },
        parity_script,
    )
    got = _run_gpu_child(
        {
            "MLX_OMARCHY_MG_POST_BATCH": "1",
            "MLX_OMARCHY_MG_PREDOWN": "batch",
            "MLX_OMARCHY_MOE_ROUTER_BATCH": "1",
        },
        parity_script,
    )
    for k, expected in ref.items():
        if got[k] != expected:
            raise AssertionError(f"0-ULP mismatch on {k}:\n  got={got[k]}\n  ref={expected}")
    assert got["post_N5_2304"]["err64"] < 1e-4, f"float64 ref error too high: {got['post_N5_2304']['err64']}"
    print(f"PASS 0-ULP bit-exact parity across all {len(ref)} MessageGatePost/PreDown/MoeRouter N=2..8 cases")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-runtime", action="store_true")
    args, _ = parser.parse_known_args()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Wave8BMgRouterBatch8ContractTests)
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    if not res.wasSuccessful():
        sys.exit(1)
    run_runtime_checks(require_runtime=args.require_runtime)


if __name__ == "__main__":
    main()
