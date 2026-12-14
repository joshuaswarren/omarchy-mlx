#!/usr/bin/env python3
"""Contract, SPIR-V compile, and live 0-ULP runtime tests for TurboNAX-adapted
QuantizeInt8ActSg{F32,F16,BF16}Op (zero-shmem register-only subgroup WHT +
single-pass symmetric-int8 activation quantization).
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
SHADER = REPO_ROOT / "overlay/mlx/backend/omarchy/shaders/quantize_int8_act_sg.comp"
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


def _has_gpu() -> bool:
    try:
        import mlx.core as mx  # type: ignore

        return mx.default_device().type == mx.gpu
    except (ImportError, RuntimeError):
        return False


class TestQuantizeInt8ActSg(unittest.TestCase):
    def test_contract_wiring(self) -> None:
        self.assertTrue(SHADER.is_file(), f"missing shader {SHADER}")
        cmake_t = CMAKE.read_text()
        ch_t = COMPUTE_H.read_text()
        cc_t = COMPUTE_CPP.read_text()
        pp_t = PRIMITIVES_CPP.read_text()

        self.assertEqual(ch_t.count("  Count,\n};"), 1)
        ids = _kernel_ids()
        for suf, tag, extra in [
            ("F32", "f32", ""),
            ("F16", "f16", " -DUSE_FP16=1"),
            ("BF16", "bf16", " -DUSE_BF16=1"),
        ]:
            kname = f"QuantizeInt8ActSg{suf}Op"
            self.assertIn(kname, ids)
            self.assertLess(ids[kname], ids["Count"])
            self.assertIn(
                f"omarchy_shader(quantize_int8_act_sg_{tag} shaders/quantize_int8_act_sg.comp{extra})",
                cmake_t,
            )
            self.assertIn(f'#include "quantize_int8_act_sg_{tag}.h"', cc_t)
            self.assertIn(f"case ComputeKernel::{kname}:", cc_t)
            self.assertIn(f"quantize_int8_act_sg_{tag}_size", cc_t)
            self.assertIn(f"omarchy::ComputeKernel::{kname}", pp_t)

        self.assertIn("MLX_OMARCHY_QUANT_INT8_SG", pp_t)
        self.assertIn('"QuantizeInt8ActSgOp"', pp_t)
        self.assertIn("davidtai/turbonax", SHADER.read_text())

    def test_shader_compiles_all_dtypes_and_validates(self) -> None:
        glslc = shutil.which("glslc")
        glslang = shutil.which("glslangValidator")
        spirv_val = shutil.which("spirv-val")
        if glslc is None and glslang is None:
            self.skipTest("glslc/glslangValidator not installed")

        variants = [
            ("f32", []),
            ("f16", ["-DUSE_FP16=1"]),
            ("bf16", ["-DUSE_BF16=1"]),
        ]
        with tempfile.TemporaryDirectory() as td:
            for tag, defs in variants:
                if glslc is not None:
                    spv = Path(td) / f"qsg_{tag}.spv"
                    p = subprocess.run(
                        [glslc, "-O", "--target-env=vulkan1.3", *defs, str(SHADER), "-o", str(spv)],
                        capture_output=True,
                        text=True,
                        timeout=60,
                        check=False,
                    )
                    self.assertEqual(p.returncode, 0, f"glslc {tag} failed: {p.stderr}")
                    if spirv_val is not None:
                        v = subprocess.run(
                            [spirv_val, "--target-env", "vulkan1.3", str(spv)],
                            capture_output=True,
                            text=True,
                            timeout=60,
                            check=False,
                        )
                        self.assertEqual(v.returncode, 0, f"spirv-val glslc {tag} failed: {v.stderr}")
                if glslang is not None:
                    spv_g = Path(td) / f"qsg_{tag}_g.spv"
                    p = subprocess.run(
                        [glslang, "-V", "--target-env", "vulkan1.3", *defs, str(SHADER), "-o", str(spv_g)],
                        capture_output=True,
                        text=True,
                        timeout=60,
                        check=False,
                    )
                    self.assertEqual(p.returncode, 0, f"glslangValidator {tag} failed: {p.stderr}")
                    if spirv_val is not None:
                        v = subprocess.run(
                            [spirv_val, "--target-env", "vulkan1.3", str(spv_g)],
                            capture_output=True,
                            text=True,
                            timeout=60,
                            check=False,
                        )
                        self.assertEqual(v.returncode, 0, f"spirv-val glslang {tag} failed: {v.stderr}")

    def test_runtime_dispatch_and_0ulp_parity(self) -> None:
        if not _has_gpu():
            self.skipTest("no GPU available")
        import mlx.core as mx  # type: ignore

        dev_name = str(mx.device_info().get("device_name", ""))
        default_part = ("RADV GFX1201" in dev_name) or ("G14C" in dev_name)
        ids = _kernel_ids()

        probe = """
import hashlib, json, sys, mlx.core as mx
mx.random.seed(2026)

dtypes = {"f32": mx.float32, "f16": mx.float16, "bf16": mx.bfloat16}
cases = [
    # (dtype, rows, K, group, hb, signs_mode)  signs_mode: none|builtin|explicit
    ("bf16", 9, 512, 64, 64, "none"),
    ("bf16", 9, 512, 64, 64, "builtin"),
    ("bf16", 9, 512, 64, 64, "explicit"),
    ("bf16", 7, 512, 128, 128, "builtin"),
    ("bf16", 7, 512, 64, 128, "builtin"),
    ("bf16", 5, 2304, 256, 256, "builtin"),
    ("bf16", 5, 2304, 64, 256, "explicit"),
    ("bf16", 5, 512, 32, 64, "none"),
    ("f16",  7, 512, 64, 64, "builtin"),
    ("f16",  7, 512, 128, 128, "explicit"),
    ("f16",  5, 512, 256, 256, "none"),
    ("f32",  7, 512, 64, 64, "builtin"),
    ("f32",  7, 512, 128, 128, "none"),
    ("f32",  5, 512, 256, 256, "explicit"),
    # Plain (hb=0) across all 3 dtypes and all 3 group sizes
    ("bf16", 9, 512, 64, 0, "none"),
    ("bf16", 9, 512, 128, 0, "none"),
    ("bf16", 9, 2304, 256, 0, "none"),
    ("f16",  7, 512, 64, 0, "none"),
    ("f32",  7, 512, 128, 0, "none"),
]

mode = sys.argv[1]
digests = []
for idx, (dt_s, rows, k, grp, hb, smode) in enumerate(cases):
    dt = dtypes[dt_s]
    x = mx.random.normal((rows, k)).astype(dt)
    # Include an all-zero row to exercise the 1e-12 scale floor
    x = mx.concatenate([x, mx.zeros((1, k), dtype=dt)], axis=0)
    mx.eval(x)
    kwargs = {"group": grp}
    if hb > 0:
        kwargs["hadamard_block"] = hb
        if smode == "builtin":
            kwargs["hadamard_signs"] = True
        elif smode == "explicit":
            s = mx.where(mx.random.uniform(0.0, 1.0, (k,)) > 0.5, 1.0, -1.0).astype(mx.float32)
            mx.eval(s)
            kwargs["signs"] = s
    q, sc = mx.fast.quantize_int8_act(x, **kwargs)
    mx.eval(q, sc)
    digests.append((idx, q.tolist(), sc.view(mx.uint32).tolist()))

if mode == "hash":
    print("DIGEST:", hashlib.sha256(json.dumps(digests).encode()).hexdigest())
else:
    print("TRACED:", len(digests))
"""
        env_base = os.environ.copy()
        for k in ("MLX_OMARCHY_QUANT_INT8_SG", "MLX_OMARCHY_TRACE_DISPATCH"):
            env_base.pop(k, None)

        env_old = env_base.copy()
        env_old["MLX_OMARCHY_QUANT_INT8_SG"] = "0"
        p_old = subprocess.run(
            ["python3", "-c", probe, "hash"],
            env=env_old,
            capture_output=True,
            text=True,
            timeout=180,
            check=True,
        )
        old_hash = next(l for l in p_old.stdout.splitlines() if l.startswith("DIGEST:"))

        env_new = env_base.copy()
        if not default_part:
            env_new["MLX_OMARCHY_QUANT_INT8_SG"] = "1"
        p_new = subprocess.run(
            ["python3", "-c", probe, "hash"],
            env=env_new,
            capture_output=True,
            text=True,
            timeout=180,
            check=True,
        )
        new_hash = next(l for l in p_new.stdout.splitlines() if l.startswith("DIGEST:"))
        self.assertEqual(new_hash, old_hash, f"0-ULP mismatch on {dev_name}: new={new_hash} vs old={old_hash}")

        # Verify all 3 dtype kernels dispatched
        env_tr = env_new.copy()
        env_tr["MLX_OMARCHY_TRACE_DISPATCH"] = "1"
        p_tr = subprocess.run(
            ["python3", "-c", probe, "trace"],
            env=env_tr,
            capture_output=True,
            text=True,
            timeout=180,
            check=True,
        )
        dispatched = {int(m.group(1)) for m in re.finditer(r"kernel=(\d+)", p_tr.stdout + "\n" + p_tr.stderr)}
        for suf in ("F32", "F16", "BF16"):
            self.assertIn(ids[f"QuantizeInt8ActSg{suf}Op"], dispatched)

        # Verify kill switch disables all 3 kernels
        env_off = env_old.copy()
        env_off["MLX_OMARCHY_TRACE_DISPATCH"] = "1"
        p_off = subprocess.run(
            ["python3", "-c", probe, "trace"],
            env=env_off,
            capture_output=True,
            text=True,
            timeout=180,
            check=True,
        )
        dispatched_off = {int(m.group(1)) for m in re.finditer(r"kernel=(\d+)", p_off.stdout + "\n" + p_off.stderr)}
        for suf in ("F32", "F16", "BF16"):
            self.assertNotIn(ids[f"QuantizeInt8ActSg{suf}Op"], dispatched_off)


if __name__ == "__main__":
    unittest.main()
