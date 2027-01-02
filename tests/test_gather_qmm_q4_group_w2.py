"""Contract, shader-compile, and live parity/dispatch tests for Q4 g32/g128 GatherQmmQ4W2R4S8{BF16,F16}."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SHADER = ROOT / "overlay/mlx/backend/omarchy/shaders/gather_qmm_q4_w2.comp"
SHADER_DIR = SHADER.parent
COMPUTE_H = ROOT / "overlay/mlx/backend/omarchy/compute.h"
PRIMITIVES_CPP = ROOT / "overlay/mlx/backend/omarchy/primitives.cpp"


def _kernel_ids() -> dict[str, int]:
    text = COMPUTE_H.read_text(encoding="utf-8")
    m = re.search(r"enum\s+class\s+ComputeKernel\s*:\s*uint16_t\s*\{(.*?)\};", text, re.DOTALL)
    assert m is not None
    ids: dict[str, int] = {}
    idx = 0
    for raw in m.group(1).splitlines():
        tok = raw.split("//", 1)[0].strip().rstrip(",").strip()
        if not tok:
            continue
        if "=" in tok:
            k, v = tok.split("=", 1)
            idx = int(v.strip(), 0)
            ids[k.strip()] = idx
        else:
            ids[tok] = idx
        idx += 1
    return ids


def _gpu_available() -> bool:
    try:
        import mlx.core as mx

        return bool(mx.metal.is_available() or mx.default_device().type == mx.DeviceType.gpu)
    except (ImportError, RuntimeError):
        return False


class TestGatherQmmQ4GroupW2(unittest.TestCase):
    def test_contract_wiring(self) -> None:
        ids = _kernel_ids()
        for name in (
            "GatherQmmBF16",
            "GatherQmmF16",
            "GatherQmmQ4W2R4S8BF16",
            "GatherQmmQ4W2R4S8F16",
        ):
            self.assertIn(name, ids)
        sh = SHADER.read_text(encoding="utf-8")
        self.assertIn("params.reduce_size == 32u", sh)
        self.assertIn("params.reduce_size == 128u", sh)
        self.assertIn("uint g_step = 32u >> group_shift;", sh)
        pr = PRIMITIVES_CPP.read_text(encoding="utf-8")
        self.assertIn("MLX_OMARCHY_GATHER_QMM_Q4_GROUP_W2", pr)
        self.assertIn("GatherQmmQ4W2R4S8F16(g32/g128)", pr)
        self.assertIn("GatherQmmQ4W2R4S8BF16(g32/g128)", pr)

    def test_shader_compiles_all_variants(self) -> None:
        glslc = shutil.which("glslc")
        if glslc is None:
            self.skipTest("glslc not installed")
        ver = subprocess.run([glslc, "--version"], capture_output=True, text=True, timeout=15, check=False)
        is_glslang_cli = "Glslang Version:" in (ver.stdout + ver.stderr)
        spirv_val = shutil.which("spirv-val")
        spirv_dis = shutil.which("spirv-dis")

        variants = (
            ("r4s8_bf16", ["-DROWS_PER_SG=4", "-DSUBGROUPS=8"]),
            ("r4s8_f16", ["-DROWS_PER_SG=4", "-DSUBGROUPS=8", "-DUSE_FP16=1"]),
            ("wsum_bf16", ["-DROWS_PER_SG=2", "-DSUBGROUPS=8", "-DGATHER_Q4_WSUM_ONLY=1"]),
            ("wsum_f16", ["-DROWS_PER_SG=2", "-DSUBGROUPS=8", "-DUSE_FP16=1", "-DGATHER_Q4_WSUM_ONLY=1"]),
        )
        with tempfile.TemporaryDirectory() as td:
            for tag, defs in variants:
                out = Path(td) / f"q4_w2_{tag}.spv"
                if is_glslang_cli:
                    cmd = [glslc, "-V", "--target-env", "vulkan1.3", "-S", "comp", f"-I{SHADER_DIR}", *defs, str(SHADER), "-o", str(out)]
                else:
                    cmd = [glslc, "-fshader-stage=compute", "--target-env=vulkan1.3", "-O", f"-I{SHADER_DIR}", *defs, str(SHADER), "-o", str(out)]
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
                self.assertEqual(r.returncode, 0, f"{tag}: {r.stdout}\n{r.stderr}")
                self.assertTrue(out.exists() and out.stat().st_size > 0)
                if spirv_val is not None:
                    rv = subprocess.run(
                        [spirv_val, "--target-env", "vulkan1.3", str(out)],
                        capture_output=True, text=True, timeout=30, check=False,
                    )
                    self.assertEqual(rv.returncode, 0, f"spirv-val {tag}: {rv.stderr}")
                if spirv_dis is not None:
                    asm = subprocess.check_output([spirv_dis, str(out)], text=True, timeout=30)
                    bindings = {int(b) for b in re.findall(r"OpDecorate \S+ Binding (\d+)", asm)}
                    self.assertEqual(bindings, set(range(8 if tag.startswith("wsum") else 7)), tag)

    def test_exact_affine_gather_across_pair_and_subgroup_tails(self) -> None:
        if not _gpu_available():
            self.skipTest("no GPU available")
        import mlx.core as mx
        import numpy as np

        rng = np.random.default_rng(173)
        lhs = np.array([1, 0, 1, 0], dtype=np.uint32)
        rhs = np.array([2, 1, 0, 2], dtype=np.uint32)
        for group, k, n in ((32, 544, 35), (64, 1088, 40), (128, 1152, 33)):
            codes = rng.integers(0, 16, (3, n, k), dtype=np.uint32)
            shifts = np.arange(8, dtype=np.uint32) * 4
            words = np.bitwise_or.reduce(codes.reshape(3, n, -1, 8) << shifts, axis=-1)
            scales = rng.integers(1, 3, (3, n, k // group), dtype=np.int32)
            biases = rng.integers(-15, 0, scales.shape, dtype=np.int32)
            x = np.zeros((2, 1, k), dtype=np.int32)
            x[0, 0, [0, 15, 511, 512, k - 1]] = [1, -1, 1, 1, -1]
            x[1, 0, [7, 8, group - 1, group, k - 16]] = [-1, 1, -1, 1, 1]

            # Five signed terms of magnitude <= 29 keep every sum exact even in BF16.
            weights = codes.astype(np.int32) * scales.repeat(group, axis=-1) + biases.repeat(group, axis=-1)
            expected = x[lhs] @ weights[rhs].swapaxes(1, 2)
            for dtype in (mx.bfloat16, mx.float16):
                with self.subTest(group=group, dtype=dtype):
                    result = mx.gather_qmm(
                        mx.array(x, dtype), mx.array(words), mx.array(scales, dtype), mx.array(biases, dtype),
                        lhs_indices=mx.array(lhs), rhs_indices=mx.array(rhs), transpose=True,
                        group_size=group, bits=4, mode="affine",
                    )
                    np.testing.assert_array_equal(
                        np.array(result.view(mx.uint16)), np.array(mx.array(expected, dtype).view(mx.uint16))
                    )

    def test_runtime_dispatch_and_parity(self) -> None:
        if not _gpu_available():
            self.skipTest("no GPU available")
        ids = _kernel_ids()

        probe = r"""
import json, sys
import numpy as np
import mlx.core as mx

def run_case(dt_name, E, M, tk, K, N, gs, seed, misalign_w=False):
    dt = mx.float16 if dt_name == "f16" else mx.bfloat16
    mx.random.seed(seed)
    w_f = (mx.random.normal((E, N, K)) * 0.05).astype(dt)
    wq, ws, wb = mx.quantize(w_f, group_size=gs, bits=4, mode="affine")
    if misalign_w:
        wq_pad = mx.concatenate([mx.zeros((1,), dtype=mx.uint32), wq.reshape(-1)], axis=0)
        mx.eval(wq_pad)
        wq = wq_pad[1:].reshape(wq.shape)
    x = (mx.random.normal((M, 1, 1, K)) * 0.5).astype(dt)
    rhs = mx.array(np.random.default_rng(seed).integers(0, E, size=(M, tk), dtype=np.uint32))
    mx.eval(wq, ws, wb, x, rhs); mx.synchronize()
    y = mx.gather_qmm(x, wq, ws, wb, rhs_indices=rhs, transpose=True, group_size=gs, bits=4, mode="affine")
    mx.eval(y); mx.synchronize()
    w_deq = np.array(mx.dequantize(wq, ws, wb, group_size=gs, bits=4, mode="affine").astype(mx.float32), dtype=np.float64)
    x_np = np.array(x.astype(mx.float32), dtype=np.float64)
    r_np = np.array(rhs)
    got = np.array(y.astype(mx.float32), dtype=np.float64)
    ref = np.zeros_like(got)
    for mi in range(M):
        for ti in range(tk):
            ref[mi, ti, 0, :] = x_np[mi, 0, 0, :] @ w_deq[r_np[mi, ti]].T
    max_abs = float(np.max(np.abs(got - ref)))
    nonfinite = int(np.sum(~np.isfinite(got)))
    return {
        "max_abs": max_abs,
        "nonfinite": nonfinite,
        "f32": got.reshape(-1).tolist(),
        "u16": np.array(y.view(mx.uint16)).reshape(-1).tolist(),
    }

mode = sys.argv[1]
cases = [
    ("bf16_g32_m1_k2048_n512",   "bf16", 16, 1, 8, 2048,  512,  32, 401, False),
    ("bf16_g128_m1_k2048_n512",  "bf16", 16, 1, 8, 2048,  512, 128, 402, False),
    ("bf16_g32_m1_k1408_n19",    "bf16",  8, 1, 4, 1408,   19,  32, 403, False),
    ("bf16_g128_m4_k256_n100",   "bf16",  8, 4, 4,  256,  100, 128, 404, False),
    ("f16_g32_m1_k2048_n1408",   "f16",  16, 1, 4, 2048, 1408,  32, 405, False),
    ("f16_g128_m1_k2048_n1408",  "f16",  16, 1, 4, 2048, 1408, 128, 406, False),
    ("f16_g32_m1_k128_n37",      "f16",   8, 1, 4,  128,   37,  32, 407, False),
    ("f16_g128_m4_k1408_n130",   "f16",   8, 4, 4, 1408,  130, 128, 408, False),
    ("bf16_g32_misalign_w",      "bf16",  8, 1, 4,  256,  128,  32, 409, True),
    ("f16_g128_misalign_w",      "f16",   8, 1, 4,  256,  128, 128, 410, True),
    ("bf16_g64_nonreg",          "bf16",  8, 1, 4, 2048,  256,  64, 411, False),
]
out = {}
for name, *args in cases:
    if mode == "trace":
        print(f"CASE {name}", file=sys.stderr, flush=True)
    res = run_case(*args)
    if mode == "parity":
        out[name] = res
if mode == "parity":
    print(json.dumps(out))
"""

        def run_child(mode: str, env_extra: dict[str, str]) -> subprocess.CompletedProcess[str]:
            env = os.environ.copy()
            env.pop("MLX_OMARCHY_GATHER_QMM_Q4_GROUP_W2", None)
            env.pop("MLX_OMARCHY_TRACE_DISPATCH", None)
            env.update(env_extra)
            return subprocess.run(
                [sys.executable, "-c", probe, mode],
                env=env, capture_output=True, text=True, timeout=180, check=False,
            )

        tr_on = run_child("trace", {"MLX_OMARCHY_TRACE_DISPATCH": "1"})
        self.assertEqual(tr_on.returncode, 0, tr_on.stderr)
        tr_off = run_child("trace", {"MLX_OMARCHY_TRACE_DISPATCH": "1", "MLX_OMARCHY_GATHER_QMM_Q4_GROUP_W2": "0"})
        self.assertEqual(tr_off.returncode, 0, tr_off.stderr)

        def parse_by_case(stderr: str) -> dict[str, list[int]]:
            by_case: dict[str, list[int]] = {}
            cur = None
            for line in stderr.splitlines():
                if line.startswith("CASE "):
                    cur = line.split()[1]
                    by_case[cur] = []
                elif cur is not None:
                    m = re.search(r"DISPATCH kernel=(\d+)", line)
                    if m:
                        by_case[cur].append(int(m.group(1)))
            return by_case

        on_map = parse_by_case(tr_on.stderr)
        off_map = parse_by_case(tr_off.stderr)
        bf_w2 = ids["GatherQmmQ4W2R4S8BF16"]
        f16_w2 = ids["GatherQmmQ4W2R4S8F16"]
        bf_sc = ids["GatherQmmBF16"]
        f16_sc = ids["GatherQmmF16"]

        # Verify exact default dispatch for g32 & g128 (BF16 + F16) and g64 non-regression
        for cname in ("bf16_g32_m1_k2048_n512", "bf16_g128_m1_k2048_n512", "bf16_g32_m1_k1408_n19", "bf16_g128_m4_k256_n100", "bf16_g64_nonreg"):
            self.assertIn(bf_w2, on_map[cname], cname)
        for cname in ("f16_g32_m1_k2048_n1408", "f16_g128_m1_k2048_n1408", "f16_g32_m1_k128_n37", "f16_g128_m4_k1408_n130"):
            self.assertIn(f16_w2, on_map[cname], cname)

        # Misaligned w (rhs_offset=1) must fall back to scalar kernel cleanly
        self.assertIn(bf_sc, on_map["bf16_g32_misalign_w"])
        self.assertNotIn(bf_w2, on_map["bf16_g32_misalign_w"])
        self.assertIn(f16_sc, on_map["f16_g128_misalign_w"])
        self.assertNotIn(f16_w2, on_map["f16_g128_misalign_w"])

        # Kill switch MLX_OMARCHY_GATHER_QMM_Q4_GROUP_W2=0 restores scalar for g32/g128, keeps g64 untouched
        self.assertIn(bf_sc, off_map["bf16_g32_m1_k2048_n512"])
        self.assertNotIn(bf_w2, off_map["bf16_g32_m1_k2048_n512"])
        self.assertIn(f16_sc, off_map["f16_g128_m1_k2048_n1408"])
        self.assertNotIn(f16_w2, off_map["f16_g128_m1_k2048_n1408"])
        self.assertIn(bf_w2, off_map["bf16_g64_nonreg"])

        # Parity vs independent float64 reference and vs scalar fallback
        p_on = run_child("parity", {})
        self.assertEqual(p_on.returncode, 0, p_on.stderr)
        p_off = run_child("parity", {"MLX_OMARCHY_GATHER_QMM_Q4_GROUP_W2": "0"})
        self.assertEqual(p_off.returncode, 0, p_off.stderr)
        d_on = json.loads(p_on.stdout)
        d_off = json.loads(p_off.stdout)

        def _ord(u: int) -> int:
            return 0x8000 if (u & 0x7FFF) == 0 else ((0x8000 - (u & 0x7FFF)) if (u & 0x8000) else (0x8000 + u))

        for name, r_on in d_on.items():
            r_off = d_off[name]
            self.assertEqual(r_on["nonfinite"], 0, name)
            self.assertLess(r_on["max_abs"], 0.04 if name.startswith("bf16_") else 0.01, f"{name}: max_abs={r_on['max_abs']}")
            max_abs_scalar = max(abs(x - y) for x, y in zip(r_on["f32"], r_off["f32"]))
            self.assertLess(max_abs_scalar, 0.02 if name.startswith("bf16_") else 0.004, f"{name}: max_abs vs scalar={max_abs_scalar}")
            sig_ulps = [
                abs(_ord(x) - _ord(y))
                for x, y, fx, fy in zip(r_on["u16"], r_off["u16"], r_on["f32"], r_off["f32"])
                if max(abs(fx), abs(fy)) >= 1e-3
            ]
            if sig_ulps:
                self.assertLessEqual(max(sig_ulps), 1, f"{name}: max_ulp(|v|>=1e-3)={max(sig_ulps)}")


if __name__ == "__main__":
    unittest.main()
