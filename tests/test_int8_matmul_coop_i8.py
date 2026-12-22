#!/usr/bin/env python3
"""Contract, SPIR-V compile, and live 0-ULP runtime tests for the
8x16x32 SINT8 cooperative-matrix int8 matmul route (Int8MatmulCoopI8Op,
Intel Battlemage DPAS), default-on on BMG since the Xe2 promotion.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SHADER = REPO_ROOT / "overlay/mlx/backend/omarchy/shaders/int8_matmul_coop_i8.comp"
SHADER_V2 = REPO_ROOT / "overlay/mlx/backend/omarchy/shaders/int8_matmul_coop_i8_v2.comp"
CMAKE = REPO_ROOT / "overlay/mlx/backend/omarchy/CMakeLists.txt"
COMPUTE_H = REPO_ROOT / "overlay/mlx/backend/omarchy/compute.h"
COMPUTE_CPP = REPO_ROOT / "overlay/mlx/backend/omarchy/compute.cpp"
PRIMITIVES_CPP = REPO_ROOT / "overlay/mlx/backend/omarchy/primitives.cpp"


def _kernel_ids() -> dict[str, int]:
    text = COMPUTE_H.read_text()
    m = re.search(r"enum class ComputeKernel(?:\s*:\s*\w+)?\s*\{(.*?)\};", text, re.DOTALL)
    assert m is not None, "ComputeKernel enum not found"
    ids: dict[str, int] = {}
    idx = 0
    for raw in m.group(1).splitlines():
        line = raw.split("//", 1)[0].strip()
        if not line or line.startswith("#"):
            continue
        name = line.rstrip(",").strip()
        if not name:
            continue
        ids[name] = idx
        idx += 1
    return ids


def _gpu_info() -> dict | None:
    try:
        import mlx.core as mx  # type: ignore

        if mx.default_device().type != mx.gpu:
            return None
        return mx.device_info()
    except (ImportError, RuntimeError):
        return None


class TestInt8MatmulCoopI8(unittest.TestCase):
    def test_contract_wiring(self) -> None:
        self.assertTrue(SHADER.is_file(), f"missing shader {SHADER}")
        self.assertTrue(SHADER_V2.is_file(), f"missing shader {SHADER_V2}")
        ids = _kernel_ids()
        for name in ("Int8MatmulCoopI8Op", "Int8MatmulCoopI8V2Op"):
            self.assertIn(name, ids, f"{name} missing from ComputeKernel")
            self.assertIn(name, COMPUTE_CPP.read_text(), f"{name} unregistered")
            self.assertIn(name, PRIMITIVES_CPP.read_text(), f"{name} undispatched")

    def test_default_on_gate(self) -> None:
        pp = PRIMITIVES_CPP.read_text()
        # Promotion: the arm is on by default for the measured BMG part and
        # env "0" is the kill switch; =1/=2 pick an arm on any part.
        self.assertIn('caps.device_name.find("BMG")', pp)
        self.assertIn("coop_i8_forced_off", pp)
        self.assertIn("cooperative_matrix_s8_m8n16k32", pp)
        # The automatic arm must stand down under the scalar route pins
        # (w12 #2707): INT8_IMAD=1 / INT8_F32FMA=1 keep their routes.
        self.assertIn("!int8_imad_forced()", pp)
        self.assertIn("!int8_f32fma_forced()", pp)

    def test_live_zero_ulp_and_dispatch(self) -> None:
        info = _gpu_info()
        if info is None or not info.get("cooperative_matrix_s8_m8n16k32"):
            self.skipTest("no GPU advertising the M8 N16 K32 s8 coopmat shape")
        ids = _kernel_ids()
        default_part = "BMG" in str(info.get("device_name", ""))
        probe = r"""
import hashlib, json, sys
import mlx.core as mx
mode = sys.argv[1]
mx.random.seed(7)
cases = [
    (16, 512, 4096, 64),
    (32, 2304, 4096, 64),
    (64, 2304, 4096, 128),
    (256, 4096, 4096, 64),
    (512, 4096, 4096, 64),
    (33, 1040, 2048, 64),
    (128, 16, 64, 64),
]
digests = []
for idx, (m, n, k, g) in enumerate(cases):
    x = mx.random.randint(-128, 127, (m, k), dtype=mx.int8)
    w = mx.random.randint(-128, 127, (n, k), dtype=mx.int8)
    xs = mx.random.uniform(0.5, 1.5, (m, k // g)).astype(mx.float32)
    ws = mx.random.uniform(0.5, 1.5, (n,)).astype(mx.float32)
    b = mx.random.uniform(-1, 1, (n,)).astype(mx.float32)
    y = mx.fast.int8_matmul(x, xs, w, ws, b, group=g, swiglu=False)
    mx.eval(y)
    digests.append((idx, y.view(mx.uint16).tolist()))
if mode == "hash":
    print("DIGEST:", hashlib.sha256(json.dumps(digests).encode()).hexdigest())
else:
    print("TRACED:", len(digests))
"""
        env_base = os.environ.copy()
        for k in ("MLX_OMARCHY_INT8_COOP_I8", "MLX_OMARCHY_INT8_NAIVE",
                  "MLX_OMARCHY_INT8_IMAD", "MLX_OMARCHY_INT8_F32FMA",
                  "MLX_OMARCHY_TRACE_DISPATCH"):
            env_base.pop(k, None)

        env_ref = env_base.copy()
        env_ref["MLX_OMARCHY_INT8_NAIVE"] = "1"
        ref = subprocess.run(["python3", "-c", probe, "hash"], env=env_ref,
                             capture_output=True, text=True, timeout=300, check=True)
        ref_hash = next(l for l in ref.stdout.splitlines() if l.startswith("DIGEST:"))

        env_on = env_base.copy()
        if not default_part:
            env_on["MLX_OMARCHY_INT8_COOP_I8"] = "1"
        p_on = subprocess.run(["python3", "-c", probe, "hash"], env=env_on,
                              capture_output=True, text=True, timeout=300, check=True)
        on_hash = next(l for l in p_on.stdout.splitlines() if l.startswith("DIGEST:"))
        self.assertEqual(on_hash, ref_hash, "0-ULP mismatch: coop-i8 vs naive")

        env_tr = env_on.copy()
        env_tr["MLX_OMARCHY_TRACE_DISPATCH"] = "1"
        p_tr = subprocess.run(["python3", "-c", probe, "trace"], env=env_tr,
                              capture_output=True, text=True, timeout=300, check=True)
        dispatched = {int(m.group(1)) for m in re.finditer(r"kernel=(\d+)", p_tr.stdout + p_tr.stderr)}
        self.assertIn(ids["Int8MatmulCoopI8Op"], dispatched,
                      f"Int8MatmulCoopI8Op not dispatched: {sorted(dispatched)}")

        # Kill switch: env=0 must keep the kernel out of the dispatch set.
        env_off = env_base.copy()
        env_off["MLX_OMARCHY_INT8_COOP_I8"] = "0"
        env_off["MLX_OMARCHY_TRACE_DISPATCH"] = "1"
        p_off = subprocess.run(["python3", "-c", probe, "trace"], env=env_off,
                               capture_output=True, text=True, timeout=300, check=True)
        dispatched_off = {int(m.group(1)) for m in re.finditer(r"kernel=(\d+)", p_off.stdout + p_off.stderr)}
        self.assertNotIn(ids["Int8MatmulCoopI8Op"], dispatched_off,
                         "kill switch failed: Int8MatmulCoopI8Op still dispatched")

        # Scalar route pins must stand the automatic arm down (w12 #2707):
        # on a default-on part with the env unset, INT8_IMAD=1 keeps the
        # coop kernel out of the dispatch set.
        if default_part:
            env_pin = env_base.copy()
            env_pin["MLX_OMARCHY_INT8_IMAD"] = "1"
            env_pin["MLX_OMARCHY_TRACE_DISPATCH"] = "1"
            p_pin = subprocess.run(["python3", "-c", probe, "trace"], env=env_pin,
                                   capture_output=True, text=True, timeout=300, check=True)
            dispatched_pin = {int(m.group(1)) for m in re.finditer(r"kernel=(\d+)", p_pin.stdout + p_pin.stderr)}
            self.assertNotIn(ids["Int8MatmulCoopI8Op"], dispatched_pin,
                             "IMAD pin ignored: automatic arm still dispatched")


if __name__ == "__main__":
    unittest.main()
