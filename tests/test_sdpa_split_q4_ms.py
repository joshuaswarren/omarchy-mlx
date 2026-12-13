#!/usr/bin/env python3
"""Contract, shader-compile, and independent float64 NumPy parity tests for
SdpaDecodeSplitQ4Ms (Split-K affine-q4 KV decode/verify SDPA with GQA K/V
sharing, optional additive bf16 mask, and 1D/2D per-head bf16 attention sinks).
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
    shader = REPO / "overlay/mlx/backend/omarchy/shaders/sdpa_decode_split_q8_ms_p1.comp"
    assert shader.exists(), f"missing shader {shader}"
    src = shader.read_text()
    assert "layout(local_size_x = 128" in src
    assert "SPLIT_R" in src
    assert "SPLIT_BITS" in src
    # Verify zero dynamic shifts in the SPLIT_BITS == 4 path.
    assert "kw >> kshift" not in src and "vw >> vshift" not in src

    cmake = (REPO / "overlay/mlx/backend/omarchy/CMakeLists.txt").read_text()
    compute_h = (REPO / "overlay/mlx/backend/omarchy/compute.h").read_text()
    compute_cpp = (REPO / "overlay/mlx/backend/omarchy/compute.cpp").read_text()
    prims = (REPO / "overlay/mlx/backend/omarchy/primitives.cpp").read_text()
    patch = (REPO / "patches/mlx-fast-quantized-sdpa-decode.patch").read_text()

    for r in (1, 2, 3, 4, 8):
        target = f"sdpa_decode_split_q4_ms_p1_r{r}_bf16_hd128"
        enum_name = f"SdpaDecodeSplitQ4MsP1R{r}BF16Hd128"
        assert target in cmake, f"missing CMake target {target}"
        assert f"-DSPLIT_R={r} -DSPLIT_BITS=4" in cmake, f"missing SPLIT_BITS=4 for R={r}"
        assert enum_name in compute_h, f"missing enum {enum_name}"
        assert enum_name in compute_cpp, f"missing compute.cpp case {enum_name}"
        assert enum_name in prims, f"missing primitives.cpp dispatch {enum_name}"
        assert compute_cpp.count(f"ComputeKernel::{enum_name}") >= 2, (
            f"{enum_name} must be wired in both shader_bytes and kernel_subgroup32_workgroup"
        )

    assert "MLX_OMARCHY_SDPA_SPLIT_Q4" in prims
    assert "MLX_OMARCHY_SDPA_SPLIT_Q4" in patch


def np_dequant_q4_f64(
    q_u32: np.ndarray,
    scales_f32: np.ndarray,
    biases_f32: np.ndarray,
    group_size: int,
) -> np.ndarray:
    """Independent float64 affine-q4 dequantization matching MLX packed uint32 layout."""
    b, h, s, words = q_u32.shape
    d = words * 8
    raw = np.ascontiguousarray(q_u32, dtype=np.uint32)
    nibbles = np.empty((b, h, s, words, 8), dtype=np.float64)
    for shift_i in range(8):
        nibbles[..., shift_i] = (raw >> (shift_i * 4)) & 0xF
    codes = nibbles.reshape(b, h, s, d)
    sc = np.repeat(scales_f32.astype(np.float64), group_size, axis=-1)
    bi = np.repeat(biases_f32.astype(np.float64), group_size, axis=-1)
    return codes * sc + bi


def np_sdpa_q4_ref(
    q_f32: np.ndarray,
    kq_u32: np.ndarray,
    ks_f32: np.ndarray,
    kb_f32: np.ndarray,
    vq_u32: np.ndarray,
    vs_f32: np.ndarray,
    vb_f32: np.ndarray,
    scale: float,
    group_size: int,
    mask_f32: np.ndarray | None = None,
    sinks_f32: np.ndarray | None = None,
) -> np.ndarray:
    """Pure float64 NumPy reference for 1..8-query affine-q4 decode/verify SDPA."""
    q = q_f32.astype(np.float64)  # (1, Hq, L, D)
    k = np_dequant_q4_f64(kq_u32, ks_f32, kb_f32, group_size)  # (1, Hkv, S, D)
    v = np_dequant_q4_f64(vq_u32, vs_f32, vb_f32, group_size)  # (1, Hkv, S, D)
    hq = q.shape[1]
    q_len = q.shape[2]
    hkv = k.shape[1]
    rep = hq // hkv
    out = np.zeros_like(q, dtype=np.float64)
    for h in range(hq):
        kvh = h // rep
        for qi in range(q_len):
            scores = (k[0, kvh] @ q[0, h, qi]) * float(scale)
            if mask_f32 is not None:
                mh = 0 if mask_f32.shape[1] == 1 else h
                mq = 0 if mask_f32.shape[2] == 1 else qi
                scores = scores + mask_f32[0, mh, mq].astype(np.float64)
            m = float(np.max(scores))
            sink_v = -np.inf
            if sinks_f32 is not None:
                sink_v = float(sinks_f32[h] if sinks_f32.ndim == 1 else sinks_f32[qi, h])
                m = max(m, sink_v)
            if not np.isfinite(m):
                out[0, h, qi] = 0.0
                continue
            w = np.where(np.isneginf(scores), 0.0, np.exp(scores - m))
            sw = 0.0 if np.isneginf(sink_v) else float(np.exp(sink_v - m))
            denom = float(np.sum(w)) + sw
            out[0, h, qi] = (w @ v[0, kvh]) / denom if denom > 0.0 else 0.0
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
    if not mx.metal.is_available() and str(mx.default_device()) == "Device(cpu, 0)":
        if require_runtime:
            raise RuntimeError("GPU device unavailable under --require-runtime")
        print("SKIP: no GPU device available", flush=True)
        return 0

    rng = np.random.default_rng(20261213)
    scale = 1.0 / np.sqrt(128.0)
    ids = _compute_kernel_ids()

    # Parity cases covering every SPLIT_R in {1, 2, 3, 4, 8}, q_len in {1, 2, 4, 8},
    # sliced preallocated cache, broadcast/per-head/all-masked masks, 1D/2D sinks.
    cases = [
        # (hq, hkv, q_len, s, cap, mask_mode, sinks_mode)
        (8, 8, 1, 130, 0, None, None),
        (16, 8, 1, 257, 320, "bcast", "1d"),
        (24, 8, 1, 1024, 1088, "per_head", "1d"),
        (32, 8, 1, 1050, 0, None, None),
        (32, 4, 1, 300, 0, "per_head", None),
        (8, 8, 1, 128, 0, "all_masked", "1d"),
        (32, 8, 2, 513, 0, "per_head", "2d"),
        (24, 8, 4, 1024, 1152, "bcast", "2d"),
        (16, 8, 8, 260, 0, None, "1d"),
        (32, 4, 3, 131, 0, "per_head", None),
    ]

    for hq, hkv, q_len, s, cap, mask_mode, sinks_mode in cases:
        alloc_s = max(s, cap)
        q_mx = mx.array(rng.normal(0.0, 0.6, (1, hq, q_len, 128)).astype(np.float32)).astype(mx.bfloat16)
        k_full = mx.array(rng.normal(0.0, 0.6, (1, hkv, alloc_s, 128)).astype(np.float32)).astype(mx.bfloat16)
        v_full = mx.array(rng.normal(0.0, 0.6, (1, hkv, alloc_s, 128)).astype(np.float32)).astype(mx.bfloat16)
        kq_f, ks_f, kb_f = mx.quantize(k_full, group_size=64, bits=4)
        vq_f, vs_f, vb_f = mx.quantize(v_full, group_size=64, bits=4)
        kq, ks, kb = kq_f[:, :, :s, :], ks_f[:, :, :s, :], kb_f[:, :, :s, :]
        vq, vs, vb = vq_f[:, :, :s, :], vs_f[:, :, :s, :], vb_f[:, :, :s, :]

        mask_mx = None
        mask_np = None
        if mask_mode is not None:
            mh = 1 if mask_mode == "bcast" else hq
            mv = rng.normal(0.0, 1.0, (1, mh, q_len, s)).astype(np.float32)
            if mask_mode == "all_masked":
                mv.fill(-np.inf)
            else:
                mv[:, :, :, ::7] = -np.inf
            mask_mx = mx.array(mv).astype(mx.bfloat16)
            mask_np = np.array(mask_mx.astype(mx.float32))

        sinks_mx = None
        sinks_np = None
        if sinks_mode == "1d":
            sinks_mx = mx.array(rng.normal(0.0, 1.5, (hq,)).astype(np.float32)).astype(mx.bfloat16)
            sinks_np = np.array(sinks_mx.astype(mx.float32))
        elif sinks_mode == "2d":
            sinks_mx = mx.array(rng.normal(0.0, 1.5, (q_len, hq)).astype(np.float32)).astype(mx.bfloat16)
            sinks_np = np.array(sinks_mx.astype(mx.float32))

        mx.eval(q_mx, kq, ks, kb, vq, vs, vb)
        if mask_mx is not None:
            mx.eval(mask_mx)
        if sinks_mx is not None:
            mx.eval(sinks_mx)

        ref = np_sdpa_q4_ref(
            np.array(q_mx.astype(mx.float32)),
            np.array(kq),
            np.array(ks.astype(mx.float32)),
            np.array(kb.astype(mx.float32)),
            np.array(vq),
            np.array(vs.astype(mx.float32)),
            np.array(vb.astype(mx.float32)),
            scale=scale,
            group_size=64,
            mask_f32=mask_np,
            sinks_f32=sinks_np,
        )

        os.environ["MLX_OMARCHY_SDPA_SPLIT_Q4"] = "1"
        y_split = mx.fast.quantized_sdpa_decode(
            q_mx, kq, ks, kb, vq, vs, vb,
            scale=scale, group_size=64, bits=4,
            mask=mask_mx, sinks=sinks_mx,
        )
        mx.eval(y_split)
        os.environ["MLX_OMARCHY_SDPA_SPLIT_Q4"] = "0"
        y_base = mx.fast.quantized_sdpa_decode(
            q_mx, kq, ks, kb, vq, vs, vb,
            scale=scale, group_size=64, bits=4,
            mask=mask_mx, sinks=sinks_mx,
        )
        mx.eval(y_base)
        os.environ.pop("MLX_OMARCHY_SDPA_SPLIT_Q4", None)

        ys = np.array(y_split.astype(mx.float32))
        yb = np.array(y_base.astype(mx.float32))
        assert np.all(np.isfinite(ys)), f"non-finite output on case {(hq, hkv, q_len, s)}"
        err_s = float(np.max(np.abs(ys - ref)))
        err_b = float(np.max(np.abs(yb - ref)))
        rounding = float(np.max(np.abs(ref))) * (2.0 ** -8)
        tol = max(err_b + 2.0 * rounding + 1e-6, 3.0 * rounding + 1e-5)
        assert err_s <= tol, (
            f"parity failure {(hq, hkv, q_len, s, mask_mode, sinks_mode)}: "
            f"err_split={err_s:.6g} err_base={err_b:.6g} tol={tol:.6g}"
        )
        print(
            f"  PASS hq={hq:2d} hkv={hkv} L={q_len} S={s:4d} mask={mask_mode!s:10s} "
            f"sinks={sinks_mode!s:4s} err_split={err_s:.5g} err_base={err_b:.5g}",
            flush=True,
        )

    # Verify exact P1 + P2 kernel IDs via subprocess dispatch trace for
    # default unset L=1 S=1024, kill-switch =0 L=1 S=1024, and default unset L=4 S=1024.
    p1_r4 = ids["SdpaDecodeSplitQ4MsP1R4BF16Hd128"]
    p2_id = ids["SdpaDecodeSplitMsP2BF16Hd128"]
    online_q4 = ids["SdpaDecodeOnlineQ4MaskSinksSg32BF16Hd128"]
    for label, q_len, flag, expect_ids in (
        ("default_L1_S1024", 1, None, (p1_r4, p2_id)),
        ("kill_L1_S1024", 1, "0", (online_q4,)),
        ("default_L4_S1024", 4, None, (p1_r4, p2_id)),
    ):
        trace_code = (
            "import os, mlx.core as mx\n"
            "mx.random.seed(7)\n"
            f"q = mx.random.normal((1, 32, {q_len}, 128), dtype=mx.bfloat16)\n"
            "k = mx.random.normal((1, 8, 1024, 128), dtype=mx.bfloat16)\n"
            "v = mx.random.normal((1, 8, 1024, 128), dtype=mx.bfloat16)\n"
            "qk = mx.quantize(k, group_size=64, bits=4)\n"
            "qv = mx.quantize(v, group_size=64, bits=4)\n"
            "mx.eval(q, *qk, *qv); mx.synchronize()\n"
            "os.environ['MLX_OMARCHY_TRACE_DISPATCH'] = '1'\n"
            "y = mx.fast.quantized_sdpa_decode(q, *qk, *qv, scale=128**-0.5, group_size=64, bits=4)\n"
            "mx.eval(y); mx.synchronize()\n"
        )
        env = dict(os.environ)
        env.pop("MLX_OMARCHY_TRACE_DISPATCH", None)
        if flag is None:
            env.pop("MLX_OMARCHY_SDPA_SPLIT_Q4", None)
        else:
            env["MLX_OMARCHY_SDPA_SPLIT_Q4"] = flag
        tr = subprocess.run(
            [sys.executable, "-c", trace_code],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
            check=True,
        )
        disps = [
            int(x) for x in re.findall(r"\[rtmod\] DISPATCH kernel=(\d+)", tr.stderr)
        ]
        for eid in expect_ids:
            assert eid in disps, (
                f"{label}: expected kernel {eid} in trace {disps}"
            )
        print(f"TRACE_PASS {label}: disps={disps}", flush=True)
    return 0


class TestSdpaSplitQ4Ms(unittest.TestCase):
    def test_contract(self) -> None:
        run_contract_checks()

    def test_shader_compiles_all_r_q4_and_q8(self) -> None:
        glslc = shutil.which("glslc")
        glslang = shutil.which("glslangValidator")
        if not glslc and not glslang:
            self.skipTest("glslc/glslangValidator not installed")
        shader = REPO / "overlay/mlx/backend/omarchy/shaders/sdpa_decode_split_q8_ms_p1.comp"
        with tempfile.TemporaryDirectory() as td:
            for bits in (4, 8):
                for r in (1, 2, 3, 4, 8):
                    out = pathlib.Path(td) / f"q{bits}_r{r}.spv"
                    if glslc:
                        subprocess.run(
                            [
                                glslc,
                                "--target-env=vulkan1.1",
                                "-O",
                                f"-DSPLIT_R={r}",
                                f"-DSPLIT_BITS={bits}",
                                str(shader),
                                "-o",
                                str(out),
                            ],
                            check=True,
                            capture_output=True,
                            text=True,
                            timeout=60,
                        )
                    if glslang:
                        subprocess.run(
                            [
                                glslang,
                                "-V",
                                "--target-env",
                                "vulkan1.1",
                                f"-DSPLIT_R={r}",
                                f"-DSPLIT_BITS={bits}",
                                str(shader),
                                "-o",
                                str(out),
                            ],
                            check=True,
                            capture_output=True,
                            text=True,
                            timeout=60,
                        )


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
