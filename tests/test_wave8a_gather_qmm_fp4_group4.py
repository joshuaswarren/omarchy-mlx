# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Regression and GPU parity tests for Wave 8A grouped duplicate-expert FP4
GatherQmm (GatherQmmExpertGroup4 + GatherQmmNvfp4W2Group4BF16 /
GatherQmmMxfp4W2Group4BF16).

Offline tests validate shader/enum/CMake/dispatch/capsim contracts and the
grouping invariant with zero MLX runtime dependency.

Run with --require-runtime on a Vulkan GPU host to verify 0-ULP bit-exact
parity against GatherQmmFpWordBF16 and GatherQmmNvfp4W2R4S8BF16 across
NVFP4/MXFP4, unique/duplicate/cnt>4-split patterns, unaligned N, per-expert
and null global_scale, and extreme +-2^127 cancellation (all GPU work runs in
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


def _reference_group4(lhs: list[int], rhs: list[int]) -> list[tuple[int, int, list[int], list[int]]]:
    """Reference implementation of gather_qmm_expert_group4.comp grouping."""
    m = len(lhs)
    assert len(rhs) == m and 1 <= m <= 128
    used = [False] * m
    groups: list[tuple[int, int, list[int], list[int]]] = []
    for i in range(m):
        if used[i]:
            continue
        expert = rhs[i]
        g_lhs = [lhs[i]]
        g_out = [i]
        used[i] = True
        for j in range(i + 1, m):
            if len(g_lhs) >= 4:
                break
            if not used[j] and rhs[j] == expert:
                g_lhs.append(lhs[j])
                g_out.append(j)
                used[j] = True
        groups.append((expert, len(g_lhs), g_lhs, g_out))
    return groups


class Wave8AGroup4ContractTests(unittest.TestCase):
    def test_shaders_and_wiring_present(self):
        p1 = (SHADERS_DIR / "gather_qmm_expert_group4.comp").read_text(encoding="utf-8")
        p2 = (SHADERS_DIR / "gather_qmm_fp4_w2_group4.comp").read_text(encoding="utf-8")
        self.assertIn("layout(local_size_x = 128) in;", p1)
        self.assertIn("shared uint s_lhs[128];", p1)
        self.assertIn("RUN_SINGLE_LOOP()", p2)
        self.assertIn("RUN_GROUPED_LOOP(4u)", p2)
        self.assertIn("fp8_decode_scaled", p2)
        self.assertIn("e8m0_decode", p2)

        cmake = (OMARCHY_DIR / "CMakeLists.txt").read_text(encoding="utf-8")
        self.assertIn("omarchy_shader(gather_qmm_expert_group4 ", cmake)
        self.assertIn("omarchy_shader(gather_qmm_nvfp4_w2_group4_bf16 ", cmake)
        self.assertIn("omarchy_shader(gather_qmm_mxfp4_w2_group4_bf16 ", cmake)

        compute_h = (OMARCHY_DIR / "compute.h").read_text(encoding="utf-8")
        self.assertIn("GatherQmmExpertGroup4,", compute_h)
        self.assertIn("GatherQmmNvfp4W2Group4BF16,", compute_h)
        self.assertIn("GatherQmmMxfp4W2Group4BF16,", compute_h)

        compute_cpp = (OMARCHY_DIR / "compute.cpp").read_text(encoding="utf-8")
        self.assertIn("case ComputeKernel::GatherQmmExpertGroup4:", compute_cpp)
        self.assertIn("case ComputeKernel::GatherQmmNvfp4W2Group4BF16:", compute_cpp)
        self.assertIn("case ComputeKernel::GatherQmmMxfp4W2Group4BF16:", compute_cpp)

        prims = (OMARCHY_DIR / "primitives.cpp").read_text(encoding="utf-8")
        self.assertIn("MLX_OMARCHY_GATHER_QMM_FP4_GROUP4", prims)
        self.assertIn("MLX_OMARCHY_GATHER_NVFP4_GROUP4_LANES", prims)
        self.assertIn('fp_caps.device_name.find("G13C")', prims)
        self.assertIn("kGatherQmmExpertGroup4SharedBytes", prims)
        self.assertIn("index_count >= 16 && index_count <= 128", prims)
        self.assertIn("GatherQmmExpertGroup4", prims)
        self.assertIn("GatherQmmNvfp4W2Group4BF16", prims)
        self.assertIn("GatherQmmMxfp4W2Group4BF16", prims)

    def test_reference_group4_partition_bijection(self):
        rng = np.random.default_rng(123)
        for m, e in [(16, 64), (32, 8), (40, 12), (64, 1), (128, 16)]:
            lhs = [i // 8 for i in range(m)]
            rhs = rng.integers(0, e, size=m).tolist()
            groups = _reference_group4(lhs, rhs)
            seen: dict[int, tuple[int, int]] = {}
            for expert, cnt, g_lhs, g_out in groups:
                self.assertGreaterEqual(cnt, 1)
                self.assertLessEqual(cnt, 4)
                self.assertEqual(len(g_lhs), cnt)
                self.assertEqual(len(g_out), cnt)
                for l_idx, o_idx in zip(g_lhs, g_out):
                    self.assertNotIn(o_idx, seen)
                    seen[o_idx] = (l_idx, expert)
            self.assertEqual(len(seen), m)
            for i in range(m):
                self.assertEqual(seen[i], (lhs[i], rhs[i]))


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
    raise AssertionError(f"Missing JSON line from GPU child:\n{proc.stdout}\n{proc.stderr}")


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

    cases = [
        ("nv_L2_uniq", 32, 256, 128, 2, 8, "unique", "nvfp4", "per_expert"),
        ("nv_L4_dup2", 32, 255, 256, 4, 8, "dup2", "nvfp4", "per_expert"),
        ("nv_L5_dup4", 32, 129, 192, 5, 8, "dup4", "nvfp4", "per_expert"),
        ("nv_L5_allsame", 16, 130, 128, 5, 8, "allsame", "nvfp4", "none"),
        ("nv_L8_real60", 64, 512, 512, 8, 8, "real60", "nvfp4", "per_expert"),
        ("nv_L16_dup4", 64, 256, 128, 16, 8, "dup4", "nvfp4", "per_expert"),
        ("nv_E1_allsame", 1, 131, 128, 4, 4, "allsame", "nvfp4", "per_expert"),
        ("mx_L4_dup4", 32, 255, 256, 4, 8, "dup4", "mxfp4", "none"),
        ("mx_L8_allsame", 16, 129, 256, 8, 8, "allsame", "mxfp4", "none"),
    ]

    parity_script = f"""
import json, numpy as np, mlx.core as mx
cases = {cases!r}
out = {{}}
for name, E, N, K, L, k_top, dup_mode, qmode, gs_kind in cases:
    M = L * k_top
    rng = np.random.default_rng(100 + sum(ord(c) for c in name))
    w_f = mx.array(rng.standard_normal((E, N, K)).astype(np.float32)).astype(mx.bfloat16)
    gsz = 16 if qmode == "nvfp4" else 32
    wq, sc = mx.quantize(w_f, group_size=gsz, bits=4, mode=qmode)
    x = mx.array(rng.standard_normal((L, 1, 1, K)).astype(np.float32)).astype(mx.bfloat16)
    lhs = mx.array(np.repeat(np.arange(L, dtype=np.uint32), k_top).reshape(L, k_top))
    if dup_mode == "unique":
        rhs_np = (np.arange(M, dtype=np.uint32) % E).reshape(L, k_top)
    elif dup_mode == "dup2":
        base = np.arange(k_top, dtype=np.uint32)
        rhs_np = np.stack([(base + (t // 2) * k_top) % E for t in range(L)]).astype(np.uint32)
    elif dup_mode == "dup4":
        base = np.arange(k_top, dtype=np.uint32)
        rhs_np = np.stack([(base + (t // 4) * k_top) % E for t in range(L)]).astype(np.uint32)
    elif dup_mode == "allsame":
        rhs_np = np.full((L, k_top), 3 % E, dtype=np.uint32)
    else:
        hot = np.array([1, 4, 7, 12, 15, 22, 29, 35, 41, 50, 58, 63], dtype=np.uint32) % E
        rhs_np = np.stack([rng.choice(hot, size=k_top, replace=False).astype(np.uint32) for _ in range(L)])
    rhs = mx.array(rhs_np)
    kw = dict(transpose=True, group_size=gsz, bits=4, mode=qmode)
    if qmode == "nvfp4" and gs_kind == "per_expert":
        gs_np = rng.uniform(0.5, 2.5, size=(E,)).astype(np.float32)
        kw["global_scale"] = mx.array(gs_np)
    else:
        gs_np = None
    y = mx.gather_qmm(x, wq, sc, lhs_indices=lhs, rhs_indices=rhs, **kw)
    mx.eval(y)
    raw = np.frombuffer(np.array(y.view(mx.uint16), copy=False).tobytes(), dtype=np.uint16)
    # Also compute independent float64 reference on first case of each qmode
    max_rel_f64 = 0.0
    if name in ("nv_L2_uniq", "mx_L4_dup4"):
        w_deq = mx.dequantize(wq, sc, group_size=gsz, bits=4, mode=qmode, dtype=mx.float32)
        mx.eval(w_deq)
        w_np = np.array(w_deq, dtype=np.float64)
        x_np = np.array(x.astype(mx.float32), dtype=np.float64).reshape(L, K)
        y_np = np.array(y.astype(mx.float32), dtype=np.float64).reshape(L, k_top, N)
        ref_np = np.empty_like(y_np)
        for ti in range(L):
            for ki in range(k_top):
                e_id = int(rhs_np[ti, ki])
                v = x_np[ti] @ w_np[e_id].T
                if gs_np is not None:
                    v = v * (float(gs_np[e_id]) / 2688.0)
                ref_np[ti, ki] = v
        denom = np.maximum(np.abs(ref_np), 1.0)
        max_rel_f64 = float(np.max(np.abs(y_np - ref_np) / denom))
    out[name] = {{
        "head": raw[:32].tolist(),
        "xor": int(np.bitwise_xor.reduce(raw)),
        "sum": int(raw.sum(dtype=np.uint64) & 0xFFFFFFFF),
        "max_rel_f64": max_rel_f64,
    }}
print("JSON:" + json.dumps(out))
"""

    ref_fpword = _run_gpu_child(
        {"MLX_OMARCHY_GATHER_QMM_FP4_LUT": "0", "MLX_OMARCHY_GATHER_QMM_FP4_GROUP4": "0"},
        parity_script,
    )
    ref_w2 = _run_gpu_child(
        {"MLX_OMARCHY_GATHER_QMM_FP4_GROUP4": "0"},
        parity_script,
    )
    got_g4 = _run_gpu_child(
        {"MLX_OMARCHY_GATHER_QMM_FP4_GROUP4": "1"},
        parity_script,
    )

    for name, *_ in cases:
        for ref_label, ref_map in (("FpWord", ref_fpword), ("W2R4S8", ref_w2)):
            for key in ("head", "xor", "sum"):
                if got_g4[name][key] != ref_map[name][key]:
                    raise AssertionError(
                        f"0-ULP mismatch on {name} vs {ref_label} ({key}): "
                        f"got={got_g4[name][key]} ref={ref_map[name][key]}"
                    )
        if name in ("nv_L2_uniq", "mx_L4_dup4"):
            assert got_g4[name]["max_rel_f64"] < 2e-2, (
                f"float64 ref error too high on {name}: {got_g4[name]['max_rel_f64']}"
            )
    print(f"PASS 0-ULP parity across {len(cases)} NVFP4/MXFP4 cases vs FpWord and W2R4S8")

    # Extreme +-2^127 cancellation check inside timeout-bounded subprocesses
    extreme_script = """
import json, numpy as np, mlx.core as mx
E, N, K, L, k_top = 8, 64, 128, 4, 8
w_f = mx.ones((E, N, K), dtype=mx.bfloat16)
wq, sc = mx.quantize(w_f, group_size=16, bits=4, mode="nvfp4")
x_np = np.zeros((L, 1, 1, K), dtype=np.float32)
x_np[..., 0::2] = np.float32(2.0**127)
x_np[..., 1::2] = np.float32(-(2.0**127))
x = mx.array(x_np).astype(mx.bfloat16)
lhs = mx.array(np.repeat(np.arange(L, dtype=np.uint32), k_top).reshape(L, k_top))
rhs = mx.array(np.tile(np.arange(k_top, dtype=np.uint32), (L, 1)))
y = mx.gather_qmm(x, wq, sc, lhs_indices=lhs, rhs_indices=rhs, transpose=True, group_size=16, bits=4, mode="nvfp4")
mx.eval(y)
raw = np.frombuffer(np.array(y.view(mx.uint16), copy=False).tobytes(), dtype=np.uint16)
print("JSON:" + json.dumps({"head": raw[:32].tolist(), "xor": int(np.bitwise_xor.reduce(raw)), "all_finite": bool(np.all(np.isfinite(np.array(y.astype(mx.float32)))))}))
"""
    ext_ref = _run_gpu_child(
        {"MLX_OMARCHY_GATHER_QMM_FP4_LUT": "0", "MLX_OMARCHY_GATHER_QMM_FP4_GROUP4": "0"},
        extreme_script,
    )
    ext_g4 = _run_gpu_child({"MLX_OMARCHY_GATHER_QMM_FP4_GROUP4": "1"}, extreme_script)
    assert ext_g4 == ext_ref and ext_g4["all_finite"], f"Extreme cancellation mismatch: {ext_g4} vs {ext_ref}"
    print("PASS extreme +-2^127 cancellation 0-ULP parity")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-runtime", action="store_true")
    args, remaining = parser.parse_known_args()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Wave8AGroup4ContractTests)
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    if not res.wasSuccessful():
        sys.exit(1)
    run_runtime_checks(require_runtime=args.require_runtime)


if __name__ == "__main__":
    main()
