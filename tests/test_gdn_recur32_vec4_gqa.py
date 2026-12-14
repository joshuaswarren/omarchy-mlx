import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHADER = ROOT / "overlay/mlx/backend/omarchy/shaders/gated_delta_prefill_recur32.comp"
CMAKELISTS = ROOT / "overlay/mlx/backend/omarchy/CMakeLists.txt"
COMPUTE_H = ROOT / "overlay/mlx/backend/omarchy/compute.h"
COMPUTE_CPP = ROOT / "overlay/mlx/backend/omarchy/compute.cpp"
DEVICE_H = ROOT / "overlay/mlx/backend/omarchy/device.h"
PRIMITIVES = ROOT / "overlay/mlx/backend/omarchy/primitives.cpp"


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


class TestGdnRecur32Vec4Gqa(unittest.TestCase):
    def test_contract_wiring(self) -> None:
        shader = SHADER.read_text()
        self.assertIn("#ifdef VEC4_GQA", shader)
        self.assertIn("s_in_v.v[(params.shape[1] + state_base) >> 2u]", shader)
        self.assertIn("s_out_v.v[(params.shape[2] + state_base) >> 2u]", shader)
        self.assertIn("params.in_strides[3]", shader)

        cmake = CMAKELISTS.read_text()
        self.assertIn(
            "omarchy_shader(gated_delta_prefill_recur32_vec4_bf16 shaders/gated_delta_prefill_recur32.comp -DVEC4_GQA=1)",
            cmake,
        )

        ids = _parse_compute_kernel_ids()
        self.assertIn("GatedDeltaPrefillRecur32Vec4BF16", ids)
        self.assertLess(ids["GatedDeltaPrefillRecur32Vec4BF16"], ids["Count"])

        cc = COMPUTE_CPP.read_text()
        for sym in (
            '#include "gated_delta_prefill_recur32_vec4_bf16.h"',
            "case ComputeKernel::GatedDeltaPrefillRecur32Vec4BF16:",
            "gated_delta_prefill_recur32_vec4_bf16_size",
        ):
            self.assertIn(sym, cc)

        prim = PRIMITIVES.read_text()
        for sym in (
            "MLX_OMARCHY_GDN_RECUR32_VEC4",
            "ComputeKernel::GatedDeltaPrefillRecur32Vec4BF16",
            "!use_recur32_vec4",
            '"GatedDeltaPrefillRecur32Vec4BF16"',
            "(checked_item_offset(hf, hf.size(), tag, out) % 4u) == 0u",
            "vec4_radv || (vec4_g14c && T <= 16)",
        ):
            self.assertIn(sym, prim)

        dev = DEVICE_H.read_text()
        self.assertIn('device_name.find("RADV GFX1201") != std::string::npos', dev)
        self.assertIn('device_name.find("G14C") != std::string::npos', dev)

    def test_shader_compiles_and_validates(self) -> None:
        glslc = shutil.which("glslc")
        glslang = shutil.which("glslangValidator")
        spirv_val = shutil.which("spirv-val")
        if glslc is None and glslang is None:
            self.skipTest("glslc/glslangValidator not installed")

        variants = [
            ("scalar", []),
            ("masked", ["-DMASKED=1"]),
            ("vec4_gqa", ["-DVEC4_GQA=1"]),
        ]
        with tempfile.TemporaryDirectory() as td:
            for tag, defs in variants:
                if glslc is not None:
                    spv = Path(td) / f"glslc_{tag}.spv"
                    p = subprocess.run(
                        [glslc, "-O", "--target-env=vulkan1.3", *defs, str(SHADER), "-o", str(spv)],
                        capture_output=True,
                        text=True,
                        timeout=60,
                        check=False,
                    )
                    self.assertEqual(p.returncode, 0, msg=f"glslc {tag} failed:\n{p.stderr}")
                    if spirv_val is not None:
                        rv = subprocess.run(
                            [spirv_val, "--target-env", "vulkan1.3", str(spv)],
                            capture_output=True,
                            text=True,
                            timeout=30,
                            check=False,
                        )
                        self.assertEqual(rv.returncode, 0, msg=f"spirv-val glslc {tag} failed:\n{rv.stderr}")
                if glslang is not None:
                    spv = Path(td) / f"glslang_{tag}.spv"
                    p = subprocess.run(
                        [glslang, "-V", "--target-env", "vulkan1.3", *defs, str(SHADER), "-o", str(spv)],
                        capture_output=True,
                        text=True,
                        timeout=60,
                        check=False,
                    )
                    self.assertEqual(p.returncode, 0, msg=f"glslangValidator {tag} failed:\n{p.stderr}")
                    if spirv_val is not None:
                        rv = subprocess.run(
                            [spirv_val, "--target-env", "vulkan1.3", str(spv)],
                            capture_output=True,
                            text=True,
                            timeout=30,
                            check=False,
                        )
                        self.assertEqual(rv.returncode, 0, msg=f"spirv-val glslang {tag} failed:\n{rv.stderr}")

    def test_runtime_bit_exact_parity_and_dispatch(self) -> None:
        try:
            import mlx.core as mx

            dev_name = str(mx.device_info().get("device_name", ""))
        except (ImportError, RuntimeError):
            self.skipTest("no hardware GPU available")
        if not dev_name or "llvmpipe" in dev_name.lower() or "cpu" in dev_name.lower():
            self.skipTest("no hardware GPU available")

        ids = _parse_compute_kernel_ids()
        probe = """
import hashlib, json, os, sys
import numpy as np
import mlx.core as mx

mx.random.seed(2026)
cases = [
    # (T, Hk, Hv, g_dtype, nonzero_h0)
    (2, 16, 32, "float32", True),
    (4, 16, 32, "float32", True),
    (8, 16, 32, "bfloat16", True),
    (16, 16, 16, "float32", False),
    (32, 16, 32, "float32", True),
    (64, 16, 32, "bfloat16", True),
]
digests = {}
for T, Hk, Hv, g_dt, nz in cases:
    q = (mx.random.normal((1, T, Hk, 128)) * 0.1).astype(mx.bfloat16)
    k = (mx.random.normal((1, T, Hk, 128)) * 0.1).astype(mx.bfloat16)
    v = (mx.random.normal((1, T, Hv, 128)) * 0.1).astype(mx.bfloat16)
    g = mx.random.uniform(0.8, 0.99, (1, T, Hv)).astype(getattr(mx, g_dt))
    beta = mx.random.uniform(0.05, 0.5, (1, T, Hv)).astype(mx.bfloat16)
    h0 = (mx.random.normal((1, Hv, 128, 128)) * 0.05).astype(mx.float32) if nz else mx.zeros((1, Hv, 128, 128), dtype=mx.float32)
    mx.eval(q, k, v, g, beta, h0)
    mx.synchronize()
    print(f"CASE_BEGIN:{T}_{Hk}_{Hv}_{g_dt}", file=sys.stderr, flush=True)
    y, hf = mx.fast.gated_delta_update(q, k, v, g, beta, h0)
    mx.eval(y, hf)
    mx.synchronize()
    print(f"CASE_END:{T}_{Hk}_{Hv}_{g_dt}", file=sys.stderr, flush=True)
    y_bytes = np.array(y.view(mx.uint16)).tobytes()
    hf_bytes = np.array(hf.view(mx.uint32)).tobytes()
    y_f32 = np.array(y.astype(mx.float32))
    hf_f32 = np.array(hf)
    assert np.all(np.isfinite(y_f32)), f"non-finite y {(T, Hk, Hv, g_dt)}"
    assert np.all(np.isfinite(hf_f32)), f"non-finite hf {(T, Hk, Hv, g_dt)}"
    digests[f"{T}_{Hk}_{Hv}_{g_dt}"] = [
        hashlib.sha256(y_bytes).hexdigest(),
        hashlib.sha256(hf_bytes).hexdigest(),
    ]
print("DIGESTS:" + json.dumps(digests))
"""
        # Run 1: default-ON (expects GatedDeltaPrefillRecur32Vec4BF16 + ZERO CopyGeneral expansion on Hk!=Hv)
        env_on = os.environ.copy()
        env_on["MLX_OMARCHY_GDN_RECUR32"] = "2"
        env_on.pop("MLX_OMARCHY_GDN_RECUR32_VEC4", None)
        env_on["MLX_OMARCHY_TRACE_DISPATCH"] = "1"
        p_on = subprocess.run(
            [sys.executable, "-c", probe],
            env=env_on,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        self.assertEqual(p_on.returncode, 0, msg=f"vec4=ON failed:\n{p_on.stderr}\n{p_on.stdout}")
        d_on_line = [l for l in p_on.stdout.splitlines() if l.startswith("DIGESTS:")][-1]
        d_on = __import__("json").loads(d_on_line.split("DIGESTS:", 1)[1])

        # Verify EXACT single-dispatch GatedDeltaPrefillRecur32Vec4BF16 on every case (zero CopyGeneral expansion!)
        vec4_id = ids["GatedDeltaPrefillRecur32Vec4BF16"]
        scalar_id = ids["GatedDeltaPrefillRecur32BF16"]
        is_radv = "RADV GFX1201" in dev_name
        is_g14c = "G14C" in dev_name
        for m in re.finditer(r"CASE_BEGIN:([^\n]+)\n(.*?)CASE_END:\1", p_on.stderr, re.DOTALL):
            cname = m.group(1)
            parts = cname.split("_")
            t_c, hk_c, hv_c = int(parts[0]), int(parts[1]), int(parts[2])
            ks = [int(x) for x in re.findall(r"DISPATCH kernel=(\d+)", m.group(2))]
            want_vec4 = (hk_c != hv_c) and (is_radv or (is_g14c and t_c <= 16))
            if want_vec4:
                self.assertEqual(ks, [vec4_id], msg=f"case {cname} expected single dispatch [{vec4_id}], got {ks}")
            else:
                self.assertIn(scalar_id, ks, msg=f"case {cname} expected scalar recur32 {scalar_id} in {ks}")
                self.assertNotIn(vec4_id, ks, msg=f"case {cname} should not dispatch vec4 {vec4_id}")

        # Run 2: kill-switch MLX_OMARCHY_GDN_RECUR32_VEC4=0 (expects scalar Recur32 + 2 expansion copies on Hk!=Hv)
        env_off = os.environ.copy()
        env_off["MLX_OMARCHY_GDN_RECUR32"] = "2"
        env_off["MLX_OMARCHY_GDN_RECUR32_VEC4"] = "0"
        env_off["MLX_OMARCHY_TRACE_DISPATCH"] = "1"
        p_off = subprocess.run(
            [sys.executable, "-c", probe],
            env=env_off,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        self.assertEqual(p_off.returncode, 0, msg=f"vec4=0 failed:\n{p_off.stderr}\n{p_off.stdout}")
        d_off_line = [l for l in p_off.stdout.splitlines() if l.startswith("DIGESTS:")][-1]
        d_off = __import__("json").loads(d_off_line.split("DIGESTS:", 1)[1])
        k_off_all = {int(x) for x in re.findall(r"DISPATCH kernel=(\d+)", p_off.stderr)}
        self.assertIn(scalar_id, k_off_all)
        self.assertNotIn(vec4_id, k_off_all)

        # Strict 0-ULP bit-exact SHA256 match on EVERY y and hf tensor across all 6 cases!
        self.assertEqual(d_on, d_off, msg=f"0-ULP digest mismatch:\non={d_on}\noff={d_off}")


if __name__ == "__main__":
    unittest.main()
