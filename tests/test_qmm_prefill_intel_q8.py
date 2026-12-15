"""Q8 prefill on BMG's 8x16x16 bf16 cooperative-matrix shape (QmmPrefillIntelQ8BF16).

Contract:
- wiring: the QBITS == 8 build of shaders/qmm_intel_q236_bf16.comp is registered,
  declared before Count, and dispatched behind the MLX_OMARCHY_NO_QMM_INTEL_Q8 kill
  switch;
- the shader compiles at QBITS 2, 3, 6 and 8;
- runtime (a device that advertises the 8x16x16 bf16 shape, e.g. Arc Pro B60): the
  default arm dispatches QmmPrefillIntelQ8BF16, the kill-switch arm does not, and
  both arms stay within the same bound of a float64 reference. The route is not
  0-ULP against the tile path (it rounds each dequantized weight to bf16), so the
  check is accuracy against the true product, not bytes against the tile.

Runtime cases skip on other devices, unless --require-runtime (or
MLX_REQUIRE_RUNTIME=1) is given, which turns the skip into a failure. On a host
that also has another GPU, pin the B60 first (VK_DRIVER_FILES=.../intel_icd.json).
"""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "overlay/mlx/backend/omarchy"
SHADER = BACKEND / "shaders/qmm_intel_q236_bf16.comp"
REQUIRE_RUNTIME = "--require-runtime" in sys.argv or os.environ.get("MLX_REQUIRE_RUNTIME") == "1"
if "--require-runtime" in sys.argv:
    sys.argv.remove("--require-runtime")

KERNEL = "QmmPrefillIntelQ8BF16"
KILL = "MLX_OMARCHY_NO_QMM_INTEL_Q8"

# (label, M, N, K, group_size): M > 1 and not a multiple of 16, N not a multiple of
# 32 (column guard), every group size the gate admits.
CASES = [
    ("m33_n96_k256_g64", 33, 96, 256, 64),
    ("m64_n128_k512_g32", 64, 128, 512, 32),
    ("m17_n200_k1024_g128", 17, 200, 1024, 128),
]

CHILD = r"""
import json, sys
import numpy as np
import mlx.core as mx
out = {"dev": mx.device_info().get("device_name", ""), "cases": {}}
for label, m, n, k, gs in json.loads(sys.argv[1]):
    mx.random.seed(m * 131 + n + k)
    x = (mx.random.normal((m, k)) * 0.5).astype(mx.bfloat16)
    w = (mx.random.normal((n, k)) * 0.25).astype(mx.bfloat16)
    wq, sc, bi = mx.quantize(w, group_size=gs, bits=8, mode="affine")
    sys.stderr.write(f"#CASE {label}\n"); sys.stderr.flush()
    y = mx.quantized_matmul(x, wq, sc, bi, transpose=True, group_size=gs, bits=8, mode="affine")
    wd = mx.dequantize(wq, sc, bi, group_size=gs, bits=8, mode="affine")
    mx.eval(y, wd)
    sys.stderr.write("#END\n"); sys.stderr.flush()
    ref = np.array(x.astype(mx.float32)).astype(np.float64) @ np.array(wd.astype(mx.float32)).astype(np.float64).T
    err = np.abs(np.array(y.astype(mx.float32)).astype(np.float64) - ref)
    out["cases"][label] = {"max_abs": float(err.max()), "ref_max": float(np.abs(ref).max()),
                           "finite": bool(np.isfinite(err).all())}
print("RESULT " + json.dumps(out))
"""


def _kernel_ids():
    src = (BACKEND / "compute.h").read_text()
    body = src[src.index("enum class ComputeKernel"):]
    body = body[body.index("{") + 1: body.index("};")]
    names = [t.strip() for line in body.splitlines() for t in line.split("//")[0].split(",")
             if re.match(r"^[A-Za-z_]\w*$", t.strip())]
    return {name: i for i, name in enumerate(names)}


def _run_arm(kill):
    env = dict(os.environ)
    env.pop(KILL, None)
    if kill:
        env[KILL] = "1"
    env["MLX_OMARCHY_TRACE_DISPATCH"] = "1"
    proc = subprocess.run([sys.executable, "-c", CHILD, json.dumps(CASES)],
                          capture_output=True, text=True, timeout=600, env=env, check=False)
    if proc.returncode != 0:
        raise AssertionError(f"arm kill={kill} failed:\n{proc.stdout}\n{proc.stderr[-4000:]}")
    match = re.search(r"^RESULT (.*)$", proc.stdout, re.MULTILINE)
    if match is None:
        raise AssertionError(f"arm kill={kill}: no RESULT line:\n{proc.stdout}")
    kernels, cur = {}, None
    for line in proc.stderr.splitlines():
        if line.startswith("#CASE "):
            cur = line.split()[1]
            kernels[cur] = set()
        elif line.startswith("#END"):
            cur = None
        elif cur is not None:
            k = re.search(r"DISPATCH kernel=(\d+)", line)
            if k:
                kernels[cur].add(int(k.group(1)))
    return json.loads(match.group(1)), kernels


class TestQmmPrefillIntelQ8Contract(unittest.TestCase):
    def test_wiring(self):
        ids = _kernel_ids()
        self.assertIn(KERNEL, ids)
        self.assertLess(ids[KERNEL], ids["Count"])
        self.assertIn(f"case ComputeKernel::{KERNEL}:", (BACKEND / "compute.cpp").read_text())
        self.assertIn("omarchy_shader(qmm_intel_q8_bf16 shaders/qmm_intel_q236_bf16.comp -DQBITS=8)",
                      (BACKEND / "CMakeLists.txt").read_text())
        prim = (BACKEND / "primitives.cpp").read_text()
        self.assertIn(f"omarchy::ComputeKernel::{KERNEL}", prim)
        self.assertIn(f'env_flag("{KILL}")', prim)
        shader = SHADER.read_text()
        self.assertIn("#elif QBITS == 8", shader)
        self.assertIn("QBITS != 8", shader)

    def test_shader_compiles_all_bit_widths(self):
        glslc = shutil.which("glslc")
        glslang = shutil.which("glslangValidator")
        if glslc is None and glslang is None:
            self.skipTest("glslc/glslangValidator not installed")
        spirv_val = shutil.which("spirv-val")
        with tempfile.TemporaryDirectory() as tmp:
            for bits in (2, 3, 6, 8):
                out = os.path.join(tmp, f"q{bits}.spv")
                if glslc:
                    cmd = [glslc, "-O", "--target-env=vulkan1.3", f"-DQBITS={bits}", str(SHADER), "-o", out]
                else:
                    cmd = [glslang, "-V", "--target-env", "vulkan1.3", "-S", "comp", f"-DQBITS={bits}",
                           str(SHADER), "-o", out]
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=False)
                if proc.returncode != 0 and "bfloat16" in proc.stderr:
                    self.skipTest("this glslang lacks GL_EXT_bfloat16")
                self.assertEqual(proc.returncode, 0, f"QBITS={bits}: {proc.stderr}")
                if spirv_val:
                    proc = subprocess.run([spirv_val, "--target-env", "vulkan1.3", out],
                                          capture_output=True, text=True, timeout=120, check=False)
                    self.assertEqual(proc.returncode, 0, f"QBITS={bits}: {proc.stderr}")


class TestQmmPrefillIntelQ8Runtime(unittest.TestCase):
    def setUp(self):
        try:
            import mlx.core as mx

            mx.device_info()
        except (ImportError, RuntimeError) as exc:  # no mlx, or no usable GPU backend here
            if REQUIRE_RUNTIME:
                self.fail(f"--require-runtime: GPU runtime unavailable ({exc})")
            self.skipTest(f"GPU runtime unavailable: {exc}")

    def test_default_dispatches_q8_and_matches_reference_like_tile(self):
        kid = _kernel_ids()[KERNEL]
        on, k_on = _run_arm(kill=False)
        off, k_off = _run_arm(kill=True)
        if not any(kid in k_on.get(c[0], set()) for c in CASES):
            if REQUIRE_RUNTIME:
                self.fail(f"{KERNEL} not dispatched on {on['dev']}")
            self.skipTest(f"{on['dev']} does not take the Q8 BMG route")
        for label, *_ in CASES:
            with self.subTest(case=label):
                self.assertIn(kid, k_on[label], "default arm did not dispatch the Q8 route")
                self.assertNotIn(kid, k_off[label], "kill switch did not restore the tile path")
                a, b = on["cases"][label], off["cases"][label]
                self.assertTrue(a["finite"] and b["finite"])
                # bf16 output rounding (2^-9 relative) plus bf16-rounded weights over K:
                # both arms sit well inside 2^-6 of the output scale.
                bound = a["ref_max"] * 2.0 ** -6
                self.assertLessEqual(b["max_abs"], bound, f"tile arm off the reference: {b}")
                self.assertLessEqual(a["max_abs"], bound, f"Q8 arm off the reference: {a}")


if __name__ == "__main__":
    unittest.main()
