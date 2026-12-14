import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHADER_SCALAR = ROOT / "overlay/mlx/backend/omarchy/shaders/gather_qmm.comp"
SHADER_WORD = ROOT / "overlay/mlx/backend/omarchy/shaders/gather_qmm_word.comp"
PRIMITIVES = ROOT / "overlay/mlx/backend/omarchy/primitives.cpp"
COMPUTE_H = ROOT / "overlay/mlx/backend/omarchy/compute.h"
COMPUTE_CPP = ROOT / "overlay/mlx/backend/omarchy/compute.cpp"
CMAKELISTS = ROOT / "overlay/mlx/backend/omarchy/CMakeLists.txt"


def _parse_compute_kernel_ids() -> dict[str, int]:
    text = COMPUTE_H.read_text()
    m = re.search(r"enum class ComputeKernel\s*:\s*uint16_t\s*\{(.*?)\};", text, re.DOTALL)
    assert m is not None, "ComputeKernel enum not found"
    ids: dict[str, int] = {}
    idx = 0
    for raw in m.group(1).splitlines():
        line = re.sub(r"//.*", "", raw).strip()
        if not line:
            continue
        for tok in line.split(","):
            tok = tok.strip()
            if not tok:
                continue
            if "=" in tok:
                name, val = [x.strip() for x in tok.split("=", 1)]
                idx = int(val, 0)
            else:
                name = tok
            ids[name] = idx
            idx += 1
    return ids


class TestGatherQmmQ6(unittest.TestCase):
    def test_contract(self) -> None:
        scalar = SHADER_SCALAR.read_text()
        self.assertIn(
            "bool bit_stream = bits == 3u || bits == 5u || bits == 6u;",
            scalar,
        )
        cmake = CMAKELISTS.read_text()
        self.assertIn(
            "omarchy_shader(gather_qmm_word_q6_bf16 shaders/gather_qmm_word.comp -DSTREAM_BITS=6)",
            cmake,
        )
        self.assertIn(
            "omarchy_shader(gather_qmm_word_q6_f16 shaders/gather_qmm_word.comp -DSTREAM_BITS=6 -DUSE_FP16=1)",
            cmake,
        )
        ids = _parse_compute_kernel_ids()
        self.assertIn("GatherQmmWordQ6BF16", ids)
        self.assertIn("GatherQmmWordQ6F16", ids)
        self.assertLess(ids["GatherQmmWordQ6BF16"], ids["Count"])
        self.assertLess(ids["GatherQmmWordQ6F16"], ids["Count"])
        cc = COMPUTE_CPP.read_text()
        for sym in (
            '#include "gather_qmm_word_q6_bf16.h"',
            '#include "gather_qmm_word_q6_f16.h"',
            "case ComputeKernel::GatherQmmWordQ6BF16:",
            "case ComputeKernel::GatherQmmWordQ6F16:",
            "{gather_qmm_word_q6_bf16, gather_qmm_word_q6_bf16_size}",
            "{gather_qmm_word_q6_f16, gather_qmm_word_q6_f16_size}",
        ):
            self.assertIn(sym, cc)
        prim = PRIMITIVES.read_text()
        self.assertIn(
            "(bits == 2 || bits == 3 || bits == 5 || bits == 6)",
            prim,
        )
        self.assertIn(
            "const bool word_stream = (bits == 3 || bits == 5 || bits == 6) &&",
            prim,
        )
        self.assertIn("ComputeKernel::GatherQmmWordQ6BF16", prim)
        self.assertIn("ComputeKernel::GatherQmmWordQ6F16", prim)

    def test_shaders_compile_and_validate(self) -> None:
        glslc = shutil.which("glslc")
        glslang = shutil.which("glslangValidator")
        spirv_val = shutil.which("spirv-val")
        if glslc is None and glslang is None:
            self.skipTest("glslc/glslangValidator not installed")
        variants = [
            (SHADER_SCALAR, []),
            (SHADER_SCALAR, ["-DUSE_FP16=1"]),
            (SHADER_SCALAR, ["-DUSE_BF16=1"]),
            (SHADER_WORD, ["-DSTREAM_BITS=6"]),
            (SHADER_WORD, ["-DSTREAM_BITS=6", "-DUSE_FP16=1"]),
        ]
        with tempfile.TemporaryDirectory() as td:
            for idx, (shader, defs) in enumerate(variants):
                if glslc is not None:
                    out = Path(td) / f"glslc_{idx}.spv"
                    cmd = [glslc, "-O", "--target-env=vulkan1.3", *defs, str(shader), "-o", str(out)]
                    r = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
                    self.assertEqual(r.returncode, 0, msg=f"glslc {shader.name} {defs} failed:\n{r.stderr}")
                    if spirv_val is not None:
                        rv = subprocess.run(
                            [spirv_val, "--target-env", "vulkan1.3", str(out)],
                            capture_output=True,
                            text=True,
                            timeout=30,
                            check=False,
                        )
                        self.assertEqual(rv.returncode, 0, msg=f"spirv-val {defs} failed:\n{rv.stderr}")
                if glslang is not None:
                    out = Path(td) / f"glslang_{idx}.spv"
                    cmd = [glslang, "-V", "--target-env", "vulkan1.3", *defs, str(shader), "-o", str(out)]
                    r = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
                    self.assertEqual(r.returncode, 0, msg=f"glslangValidator {shader.name} {defs} failed:\n{r.stderr}")
                    if spirv_val is not None:
                        rv = subprocess.run(
                            [spirv_val, "--target-env", "vulkan1.3", str(out)],
                            capture_output=True,
                            text=True,
                            timeout=30,
                            check=False,
                        )
                        self.assertEqual(rv.returncode, 0, msg=f"spirv-val {defs} failed:\n{rv.stderr}")

    def test_runtime_q6_word_stream_and_scalar_parity(self) -> None:
        try:
            import mlx.core as mx

            info = mx.device_info()
            dev_name = str(info.get("device_name", ""))
        except (ImportError, RuntimeError):
            self.skipTest("no hardware GPU available")
        if not dev_name or "llvmpipe" in dev_name.lower() or "cpu" in dev_name.lower():
            self.skipTest("no hardware GPU available")

        ids = _parse_compute_kernel_ids()
        probe = """
import numpy as np, mlx.core as mx

def tensor_ulp_tol(ref_f64, mantissa_bits):
    # Matches overlay/tests/omarchy/test_matmul_family.cpp:11417:
    # 1.5 output-dtype steps at the tensor's max_abs scale.
    max_abs = float(np.max(np.abs(ref_f64)))
    exp = int(np.floor(np.log2(max(max_abs, 2.0 ** -14))))
    return 1.5 * float(np.ldexp(1.0, exp - mantissa_bits))

mx.random.seed(2026)

# 1. Decode m == 1 (word_stream fast path when default-on, scalar when WORD_STREAM=0):
#    Covers group_size in (32, 64, 128), BF16 + F16, ragged N=131 / N=21, K=2304, batch=1/4/8.
decode_cases = [
    (8, 2048, 2048, 32, 1, 4, "bfloat16", 7),
    (8, 2048, 2048, 32, 1, 4, "float16", 10),
    (8, 131, 2304, 64, 1, 4, "bfloat16", 7),
    (8, 131, 2304, 64, 1, 4, "float16", 10),
    (6, 512, 256, 128, 4, 2, "bfloat16", 7),
    (6, 512, 256, 128, 4, 2, "float16", 10),
    (6, 21, 1024, 32, 8, 3, "bfloat16", 7),
    (6, 21, 1024, 32, 8, 3, "float16", 10),
]

for e, n, k, gs, b, top_k, dt_name, mantissa in decode_cases:
    dt = getattr(mx, dt_name)
    x = (mx.random.normal((b, 1, 1, k)) * 0.25).astype(dt)
    w = (mx.random.normal((e, n, k)) * 0.25).astype(dt)
    wq, sc, bi = mx.quantize(w, group_size=gs, bits=6, mode="affine")
    rhs_idx = mx.random.randint(0, e, (b, top_k)).astype(mx.uint32)
    mx.eval(x, wq, sc, bi, rhs_idx)
    y = mx.gather_qmm(
        x, wq, sc, bi, rhs_indices=rhs_idx,
        transpose=True, group_size=gs, bits=6, sorted_indices=False,
    )
    mx.eval(y)
    y_np = np.array(y.astype(mx.float32))
    assert np.all(np.isfinite(y_np)), f"non-finite decode output {(e,n,k,gs,b,dt_name)}"
    wd = np.array(mx.dequantize(wq, sc, bi, group_size=gs, bits=6, mode="affine").astype(mx.float32), dtype=np.float64)
    x_np = np.array(x.astype(mx.float32), dtype=np.float64)
    idx_np = np.array(rhs_idx)
    ref = np.zeros((b, top_k, 1, n), dtype=np.float64)
    for bi_i in range(b):
        for tk_i in range(top_k):
            ref[bi_i, tk_i, 0, :] = x_np[bi_i, 0, 0, :] @ wd[idx_np[bi_i, tk_i]].T
    diff = np.abs(y_np.astype(np.float64) - ref)
    tol = tensor_ulp_tol(ref, mantissa)
    max_diff = float(np.max(diff))
    assert max_diff <= tol, (
        f"decode parity fail {(e,n,k,gs,b,dt_name)} max_diff={max_diff:.6f} tol={tol:.6f}"
    )

# 2. Multi-row m > 1 (scalar bit_stream path in gather_qmm.comp): BF16, F16, F32 across g=32/64/128.
scalar_cases = [
    (4, 64, 256, 32, 4, "bfloat16", 7),
    (4, 64, 256, 64, 4, "float16", 10),
    (4, 37, 256, 128, 3, "float32", 23),
]
for e, n, k, gs, m_rows, dt_name, mantissa in scalar_cases:
    dt = getattr(mx, dt_name)
    x = (mx.random.normal((2, m_rows, k)) * 0.25).astype(dt)
    w = (mx.random.normal((e, n, k)) * 0.25).astype(dt)
    wq, sc, bi = mx.quantize(w, group_size=gs, bits=6, mode="affine")
    rhs_idx = mx.array([1, 3], dtype=mx.uint32)
    mx.eval(x, wq, sc, bi, rhs_idx)
    y = mx.gather_qmm(
        x, wq, sc, bi, rhs_indices=rhs_idx,
        transpose=True, group_size=gs, bits=6, sorted_indices=False,
    )
    mx.eval(y)
    y_np = np.array(y.astype(mx.float32))
    assert np.all(np.isfinite(y_np)), f"non-finite scalar output {(e,n,k,gs,m_rows,dt_name)}"
    wd = np.array(mx.dequantize(wq, sc, bi, group_size=gs, bits=6, mode="affine").astype(mx.float32), dtype=np.float64)
    x_np = np.array(x.astype(mx.float32), dtype=np.float64)
    idx_np = np.array(rhs_idx)
    ref = np.zeros((2, m_rows, n), dtype=np.float64)
    for bi_i in range(2):
        ref[bi_i] = x_np[bi_i] @ wd[idx_np[bi_i]].T
    diff = np.abs(y_np.astype(np.float64) - ref)
    tol = tensor_ulp_tol(ref, mantissa) if mantissa < 23 else max(1e-4, 1e-4 * float(np.max(np.abs(ref))))
    max_diff = float(np.max(diff))
    assert max_diff <= tol, (
        f"scalar parity fail {(e,n,k,gs,m_rows,dt_name)} max_diff={max_diff:.6f} tol={tol:.6f}"
    )
print("Q6_PARITY_OK")
"""

        # Run 1: default-ON word_stream (expects GatherQmmWordQ6BF16 & GatherQmmWordQ6F16, NEVER Q5!)
        env_on = os.environ.copy()
        env_on.pop("MLX_OMARCHY_GATHER_QMM_WORD_STREAM", None)
        env_on["MLX_OMARCHY_TRACE_DISPATCH"] = "1"
        p_on = subprocess.run(
            [sys.executable, "-c", probe],
            env=env_on,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        self.assertEqual(p_on.returncode, 0, msg=f"word_stream=ON failed:\n{p_on.stderr}\n{p_on.stdout}")
        self.assertIn("Q6_PARITY_OK", p_on.stdout)
        k_on = {int(x) for x in re.findall(r"kernel=(\d+)", p_on.stderr)}
        self.assertIn(ids["GatherQmmWordQ6BF16"], k_on, msg=f"expected GatherQmmWordQ6BF16 in {k_on}")
        self.assertIn(ids["GatherQmmWordQ6F16"], k_on, msg=f"expected GatherQmmWordQ6F16 in {k_on}")
        self.assertNotIn(ids["GatherQmmWordQ5BF16"], k_on, msg="Q6 must NEVER dispatch GatherQmmWordQ5BF16")
        self.assertNotIn(ids["GatherQmmWordQ5F16"], k_on, msg="Q6 must NEVER dispatch GatherQmmWordQ5F16")

        # Run 2: kill-switch MLX_OMARCHY_GATHER_QMM_WORD_STREAM=0 (expects scalar GatherQmm*, NO WordQ6/Q5!)
        env_off = os.environ.copy()
        env_off["MLX_OMARCHY_GATHER_QMM_WORD_STREAM"] = "0"
        env_off["MLX_OMARCHY_TRACE_DISPATCH"] = "1"
        p_off = subprocess.run(
            [sys.executable, "-c", probe],
            env=env_off,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        self.assertEqual(p_off.returncode, 0, msg=f"word_stream=0 failed:\n{p_off.stderr}\n{p_off.stdout}")
        self.assertIn("Q6_PARITY_OK", p_off.stdout)
        k_off = {int(x) for x in re.findall(r"kernel=(\d+)", p_off.stderr)}
        self.assertNotIn(ids["GatherQmmWordQ6BF16"], k_off)
        self.assertNotIn(ids["GatherQmmWordQ6F16"], k_off)
        self.assertNotIn(ids["GatherQmmWordQ5BF16"], k_off)
        self.assertNotIn(ids["GatherQmmWordQ5F16"], k_off)
        self.assertIn(ids["GatherQmmBF16"], k_off)
        self.assertIn(ids["GatherQmmF16"], k_off)


if __name__ == "__main__":
    unittest.main()
