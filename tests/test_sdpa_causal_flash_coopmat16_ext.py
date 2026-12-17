#!/usr/bin/env python3
"""Contract, dual-compiler, and independent float64 NumPy parity tests for
wave64 16x16x16 causal flash prefill SDPA extensions:
  - SdpaCausalFlashCoopmat16BF16Hd256 (BF16 head_dim=256)
  - SdpaCausalFlashCoopmat16F16Hd64 / Hd128 / Hd256 (FP16 head_dim=64/128/256)
"""

from __future__ import annotations

import argparse
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))


def _compute_kernel_ids() -> dict[str, int]:
    text = (REPO / "overlay/mlx/backend/omarchy/compute.h").read_text()
    m = re.search(
        r"enum\s+class\s+ComputeKernel\s*:\s*uint16_t\s*\{(.*?)\};", text, re.DOTALL
    )
    assert m, "ComputeKernel enum not found"
    ids: dict[str, int] = {}
    idx = 0
    for raw in m.group(1).splitlines():
        s = raw.split("//")[0].strip()
        if not s:
            continue
        for tok in s.split(","):
            tok = tok.strip()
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


def run_contract_checks() -> None:
    shader = (
        REPO / "overlay/mlx/backend/omarchy/shaders/sdpa_prefill_flash_causal_coopmat16.comp"
    )
    assert shader.exists(), f"missing shader {shader}"
    src = shader.read_text()
    assert "HEAD_DIM" in src
    assert "USE_FP16" in src

    cmake = (REPO / "overlay/mlx/backend/omarchy/CMakeLists.txt").read_text()
    compute_h = (REPO / "overlay/mlx/backend/omarchy/compute.h").read_text()
    compute_cpp = (REPO / "overlay/mlx/backend/omarchy/compute.cpp").read_text()
    prims = (REPO / "overlay/mlx/backend/omarchy/primitives.cpp").read_text()

    for target, enum_name in (
        ("sdpa_prefill_flash_causal_coopmat16_bf16_hd256", "SdpaCausalFlashCoopmat16BF16Hd256"),
        ("sdpa_prefill_flash_causal_coopmat16_r32_bf16", "SdpaCausalFlashCoopmat16R32BF16"),
        ("sdpa_prefill_flash_causal_coopmat16_r32_bf16_hd256", "SdpaCausalFlashCoopmat16R32BF16Hd256"),
        ("sdpa_prefill_flash_causal_coopmat16_f16_hd64", "SdpaCausalFlashCoopmat16F16Hd64"),
        ("sdpa_prefill_flash_causal_coopmat16_f16", "SdpaCausalFlashCoopmat16F16"),
        ("sdpa_prefill_flash_causal_coopmat16_f16_hd256", "SdpaCausalFlashCoopmat16F16Hd256"),
    ):
        assert target in cmake, f"missing CMake target {target}"
        assert enum_name in compute_h, f"missing enum {enum_name}"
        assert compute_cpp.count(f"ComputeKernel::{enum_name}") >= 2, (
            f"{enum_name} must be wired in shader_bytes and wave64 pin in compute.cpp"
        )
        assert enum_name in prims, f"missing primitives.cpp dispatch {enum_name}"


def np_causal_sdpa_f64(
    q_f32: np.ndarray, k_f32: np.ndarray, v_f32: np.ndarray, scale: float
) -> np.ndarray:
    """Independent float64 NumPy reference for causal GQA SDPA."""
    q = q_f32.astype(np.float64)
    k = k_f32.astype(np.float64)
    v = v_f32.astype(np.float64)
    b, hq, lq, _ = q.shape
    hkv = k.shape[1]
    lk = k.shape[2]
    rep = hq // hkv
    koff = lk - lq
    i = np.arange(lq)[:, None]
    j = np.arange(lk)[None, :]
    mask = np.where(j <= i + koff, 0.0, -np.inf)
    out = np.zeros_like(q, dtype=np.float64)
    for bi in range(b):
        for h in range(hq):
            kvh = h // rep
            scores = (q[bi, h] @ k[bi, kvh].T) * float(scale) + mask
            m = np.max(scores, axis=-1, keepdims=True)
            w = np.exp(scores - m)
            w = w / np.sum(w, axis=-1, keepdims=True)
            out[bi, h] = w @ v[bi, kvh]
    return out.astype(np.float32)


def run_runtime_parity(require_runtime: bool, expected_rev: str | None) -> int:
    try:
        import mlx.core as mx
        import mlx_provenance
    except Exception as exc:
        if require_runtime:
            raise
        print(f"SKIP: runtime unavailable ({exc})", flush=True)
        return 0

    prov = mlx_provenance.installed_provenance()
    print(mlx_provenance.provenance_line(prov), flush=True)
    if require_runtime and prov.get("verified") != "match":
        raise RuntimeError(f"PROVENANCE_MISMATCH: {prov}")
    if expected_rev and expected_rev not in str(getattr(mx, "__version__", "")):
        raise RuntimeError(
            f"EXPECTED_REV_MISMATCH: want {expected_rev!r} in mx.__version__={mx.__version__!r}"
        )

    rng = np.random.default_rng(20261213)
    ids = _compute_kernel_ids()

    cases = [
        # (dtype_name, hq, hkv, lq, lk, hd)
        ("bfloat16", 16, 4, 64, 64, 256),
        ("bfloat16", 16, 4, 128, 256, 256),   # KV cache prefix (lk > lq)
        ("bfloat16", 8, 4, 73, 137, 256),     # ragged q_len & k_len (padded route)
        ("float16", 16, 16, 64, 64, 128),
        ("float16", 16, 8, 128, 256, 128),    # GQA + KV cache prefix
        ("float16", 16, 16, 77, 133, 128),    # ragged q_len & k_len (padded route)
        ("float16", 12, 4, 96, 96, 64),       # hd=64 aligned
        ("float16", 8, 4, 53, 89, 64),        # hd=64 ragged
        ("float16", 8, 4, 64, 128, 256),      # hd=256 F16 aligned
        ("float16", 8, 4, 51, 99, 256),       # hd=256 F16 ragged
    ]

    for dt_name, hq, hkv, lq, lk, hd in cases:
        dt = getattr(mx, dt_name)
        scale = 1.0 / np.sqrt(float(hd))
        q = mx.array(rng.normal(0.0, 0.5, (1, hq, lq, hd)).astype(np.float32)).astype(dt)
        k = mx.array(rng.normal(0.0, 0.5, (1, hkv, lk, hd)).astype(np.float32)).astype(dt)
        v = mx.array(rng.normal(0.0, 0.5, (1, hkv, lk, hd)).astype(np.float32)).astype(dt)
        mx.eval(q, k, v)

        ref = np_causal_sdpa_f64(
            np.array(q.astype(mx.float32)),
            np.array(k.astype(mx.float32)),
            np.array(v.astype(mx.float32)),
            scale=scale,
        )

        os.environ.pop("MLX_OMARCHY_SDPA_CAUSAL_FLASH", None)
        y_on = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask="causal")
        mx.eval(y_on)
        y_on2 = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask="causal")
        mx.eval(y_on2)
        os.environ["MLX_OMARCHY_SDPA_CAUSAL_FLASH"] = "0"
        y_off = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask="causal")
        mx.eval(y_off)
        os.environ.pop("MLX_OMARCHY_SDPA_CAUSAL_FLASH", None)

        u1 = np.array(y_on.view(mx.uint16))
        u2 = np.array(y_on2.view(mx.uint16))
        assert np.array_equal(u1, u2), f"non-deterministic output on {(dt_name, hq, hkv, lq, lk, hd)}"

        a_on = np.array(y_on.astype(mx.float32))
        a_off = np.array(y_off.astype(mx.float32))
        assert np.all(np.isfinite(a_on)), f"non-finite output on {(dt_name, hq, hkv, lq, lk, hd)}"
        err_on = float(np.max(np.abs(a_on - ref)))
        err_off = float(np.max(np.abs(a_off - ref)))
        mant_exp = -8 if dt_name == "bfloat16" else -11
        rounding = float(np.max(np.abs(ref))) * (2.0 ** mant_exp)
        tol = max(err_off + 2.0 * rounding + 1e-5, 3.0 * rounding + 1e-5)
        assert err_on <= tol, (
            f"parity failure {(dt_name, hq, hkv, lq, lk, hd)}: "
            f"err_on={err_on:.6g} err_off={err_off:.6g} tol={tol:.6g}"
        )
        print(
            f"  PASS {dt_name:8s} hq={hq:2d} hkv={hkv:2d} lq={lq:3d} lk={lk:3d} hd={hd:3d} "
            f"err_on={err_on:.5g} err_off={err_off:.5g}",
            flush=True,
        )

    # Exact kernel-ID dispatch traces for all 4 new kernels + kill switch
    for label, dt_name, hq, hkv, lq, hd, flag_val, expect_name in (
        ("bf16_hd256_aligned", "bfloat16", 16, 4, 128, 256, None, "SdpaCausalFlashCoopmat16BF16Hd256"),
        ("bf16_hd256_ragged", "bfloat16", 8, 4, 73, 256, None, "SdpaCausalFlashCoopmat16BF16Hd256"),
        ("f16_hd128_aligned", "float16", 16, 16, 128, 128, None, "SdpaCausalFlashCoopmat16F16"),
        ("f16_hd128_ragged", "float16", 16, 16, 77, 128, None, "SdpaCausalFlashCoopmat16F16"),
        ("f16_hd64_aligned", "float16", 12, 4, 96, 64, None, "SdpaCausalFlashCoopmat16F16Hd64"),
        ("f16_hd256_aligned", "float16", 8, 4, 64, 256, None, "SdpaCausalFlashCoopmat16F16Hd256"),
        ("bf16_hd256_kill", "bfloat16", 16, 4, 128, 256, "0", None),
        ("f16_hd128_kill", "float16", 16, 16, 128, 128, "0", None),
    ):
        tcode = (
            "import os, mlx.core as mx\n"
            f"dt = getattr(mx, '{dt_name}')\n"
            f"q = mx.random.normal((1, {hq}, {lq}, {hd}), dtype=dt)\n"
            f"k = mx.random.normal((1, {hkv}, {lq}, {hd}), dtype=dt)\n"
            f"v = mx.random.normal((1, {hkv}, {lq}, {hd}), dtype=dt)\n"
            "mx.eval(q, k, v); mx.synchronize()\n"
            "os.environ['MLX_OMARCHY_TRACE_DISPATCH'] = '1'\n"
            f"y = mx.fast.scaled_dot_product_attention(q, k, v, scale={hd}**-0.5, mask='causal')\n"
            "mx.eval(y); mx.synchronize()\n"
        )
        env = dict(os.environ)
        env.pop("MLX_OMARCHY_TRACE_DISPATCH", None)
        if flag_val is None:
            env.pop("MLX_OMARCHY_SDPA_CAUSAL_FLASH", None)
        else:
            env["MLX_OMARCHY_SDPA_CAUSAL_FLASH"] = flag_val
        tr = subprocess.run(
            [sys.executable, "-c", tcode],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
            check=True,
        )
        disps = [
            int(x) for x in re.findall(r"\[rtmod\] DISPATCH kernel=(\d+)", tr.stderr)
        ]
        if expect_name is not None:
            eid = ids[expect_name]
            assert eid in disps, f"{label}: expected {expect_name} ({eid}) in {disps}"
        else:
            forbid = {
                ids["SdpaCausalFlashCoopmat16BF16Hd256"],
                ids["SdpaCausalFlashCoopmat16F16"],
                ids["SdpaCausalFlashCoopmat16F16Hd64"],
                ids["SdpaCausalFlashCoopmat16F16Hd256"],
            }
            assert not (forbid & set(disps)), f"{label}: kill switch still dispatched {disps}"
        print(f"TRACE_PASS {label}: disps={disps}", flush=True)
    return 0


class TestSdpaCausalFlashCoopmat16Ext(unittest.TestCase):
    def test_contract(self) -> None:
        run_contract_checks()

    def test_shader_compiles_f16_and_bf16(self) -> None:
        glslc = shutil.which("glslc")
        if not glslc:
            self.skipTest("glslc not installed")
        shader = (
            REPO / "overlay/mlx/backend/omarchy/shaders/sdpa_prefill_flash_causal_coopmat16.comp"
        )
        with tempfile.TemporaryDirectory() as td:
            for name, extra in (
                ("f16_hd64", ["-DUSE_FP16=1", "-DHEAD_DIM=64u"]),
                ("f16_hd128", ["-DUSE_FP16=1", "-DHEAD_DIM=128u"]),
                ("f16_hd256", ["-DUSE_FP16=1", "-DHEAD_DIM=256u"]),
            ):
                out = pathlib.Path(td) / f"{name}.spv"
                proc = subprocess.run(
                    [glslc, "--target-env=vulkan1.3", "-O", *extra, str(shader), "-o", str(out)],
                    check=False, capture_output=True, text=True, timeout=60,
                )
                if proc.returncode != 0 and "GL_KHR_cooperative_matrix" in (proc.stderr or ""):
                    self.skipTest("glslc lacks GL_KHR_cooperative_matrix")
                self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            for name, extra in (
                ("bf16_hd128", []),
                ("bf16_hd256", ["-DHEAD_DIM=256u"]),
            ):
                out = pathlib.Path(td) / f"{name}.spv"
                proc = subprocess.run(
                    [glslc, "--target-env=vulkan1.3", "-O", *extra, str(shader), "-o", str(out)],
                    check=False, capture_output=True, text=True, timeout=60,
                )
                if proc.returncode != 0 and "GL_EXT_bfloat16" in (proc.stderr or ""):
                    self.skipTest("glslc lacks GL_EXT_bfloat16")
                self.assertEqual(proc.returncode, 0, msg=proc.stderr)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--require-runtime", action="store_true")
    ap.add_argument("--expected-rev", default=None)
    args = ap.parse_args()
    run_contract_checks()
    return run_runtime_parity(
        require_runtime=args.require_runtime,
        expected_rev=args.expected_rev,
    )


if __name__ == "__main__":
    raise SystemExit(main())
