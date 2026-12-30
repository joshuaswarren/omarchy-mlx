#!/usr/bin/env python3
"""Contract, dual-compiler, and independent float64 NumPy parity tests for
Split-K affine-Q4 & affine-Q8 KV decode/verify SDPA at head_dim=256
(SdpaDecodeSplitQ{4,8}MsP1R{1,2,4,8}BF16Hd256 + SdpaDecodeSplitMsP2BF16Hd256).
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
    assert "HEAD_DIM" in src
    assert "HEAD_DIM == 256" in src
    assert "kw >> kshift" not in src and "vw >> vshift" not in src

    cmake = (REPO / "overlay/mlx/backend/omarchy/CMakeLists.txt").read_text()
    compute_h = (REPO / "overlay/mlx/backend/omarchy/compute.h").read_text()
    compute_cpp = (REPO / "overlay/mlx/backend/omarchy/compute.cpp").read_text()
    prims = (REPO / "overlay/mlx/backend/omarchy/primitives.cpp").read_text()
    patch = (REPO / "patches/mlx-fast-quantized-sdpa-decode.patch").read_text()

    for bits in (4, 8):
        for r in (1, 2, 4, 8):
            target = f"sdpa_decode_split_q{bits}_ms_p1_r{r}_bf16_hd256"
            enum_name = f"SdpaDecodeSplitQ{bits}MsP1R{r}BF16Hd256"
            assert target in cmake, f"missing CMake target {target}"
            assert f"-DSPLIT_R={r} -DSPLIT_BITS={bits} -DHEAD_DIM=256" in cmake
            assert enum_name in compute_h, f"missing enum {enum_name}"
            assert enum_name in compute_cpp, f"missing compute.cpp case {enum_name}"
            assert enum_name in prims, f"missing primitives.cpp dispatch {enum_name}"
            assert compute_cpp.count(f"ComputeKernel::{enum_name}") >= 2, (
                f"{enum_name} must be wired in both shader_bytes and kernel_subgroup32_workgroup"
            )

    assert "SdpaDecodeSplitMsP2BF16Hd256" in prims
    assert "head_dim == 256" in patch
    assert "q_len >= 1 && q_len <= 64" in prims, (
        "primitives.cpp must admit chunked q_len in [1, 64]"
    )
    assert "for (int64_t row0 = 0; row0 < q_len; row0 += 8)" in prims, (
        "primitives.cpp must row-chunk Split-K dispatch in 8-row tiles"
    )
    assert "q_len <= 64" in patch, (
        "fast.cpp patch must admit chunked q_len up to 64"
    )


def np_dequant_f64(
    q_u32: np.ndarray,
    scales_f32: np.ndarray,
    biases_f32: np.ndarray,
    group_size: int,
    bits: int,
) -> np.ndarray:
    """Independent float64 affine-q4/q8 dequantization matching MLX packed uint32 layout."""
    b, h, s, words = q_u32.shape
    raw = np.ascontiguousarray(q_u32, dtype=np.uint32)
    per_word = 32 // bits
    mask = (1 << bits) - 1
    codes = np.empty((b, h, s, words, per_word), dtype=np.float64)
    for i in range(per_word):
        codes[..., i] = (raw >> (i * bits)) & mask
    codes = codes.reshape(b, h, s, words * per_word)
    sc = np.repeat(scales_f32.astype(np.float64), group_size, axis=-1)
    bi = np.repeat(biases_f32.astype(np.float64), group_size, axis=-1)
    return codes * sc + bi


def np_sdpa_ref(
    q_f32: np.ndarray,
    kq_u32: np.ndarray,
    ks_f32: np.ndarray,
    kb_f32: np.ndarray,
    vq_u32: np.ndarray,
    vs_f32: np.ndarray,
    vb_f32: np.ndarray,
    scale: float,
    group_size: int,
    bits: int,
    mask_f32: np.ndarray | None = None,
    sinks_f32: np.ndarray | None = None,
) -> np.ndarray:
    """Pure float64 NumPy reference for 1..8-query affine-q4/q8 hd=256 SDPA."""
    q = q_f32.astype(np.float64)
    k = np_dequant_f64(kq_u32, ks_f32, kb_f32, group_size, bits)
    v = np_dequant_f64(vq_u32, vs_f32, vb_f32, group_size, bits)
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
    if mx.default_device() == mx.cpu:
        if require_runtime:
            raise RuntimeError("GPU device unavailable under --require-runtime")
        print("SKIP: no GPU device available", flush=True)
        return 0

    rng = np.random.default_rng(20261213)
    scale = 1.0 / np.sqrt(256.0)
    ids = _compute_kernel_ids()

    cases = [
        # (bits, hq, hkv, q_len, s, cap, mask_mode, sinks_mode)
        (4, 4, 4, 1, 130, 0, None, None),
        (8, 4, 4, 1, 130, 0, None, None),
        (4, 8, 4, 1, 257, 320, "bcast", "1d"),
        (8, 8, 4, 1, 257, 320, "bcast", "1d"),
        (4, 16, 4, 1, 1025, 1152, "per_head", "1d"),
        (8, 16, 4, 1, 1025, 1152, "per_head", "1d"),
        (4, 16, 2, 1, 300, 0, "per_head", None),
        (8, 16, 2, 1, 300, 0, "per_head", None),
        (4, 4, 4, 1, 128, 0, "all_masked", "1d"),
        (8, 4, 4, 1, 128, 0, "all_masked", "1d"),
        (4, 16, 4, 4, 513, 0, "per_head", "2d"),
        (8, 16, 4, 4, 513, 0, "bcast", "2d"),
        (4, 8, 4, 8, 260, 0, None, "1d"),
        (8, 16, 2, 2, 131, 0, "per_head", None),
        # q_len > 8: row-chunked Split-K dispatch (2x P1/P2 per call)
        (8, 16, 4, 9, 513, 0, "per_head", "2d"),
        (4, 16, 4, 12, 260, 0, "bcast", "1d"),
        (8, 16, 2, 17, 131, 0, "per_head", None),
        (8, 16, 2, 1, 63, 96, "bcast", None),
        (8, 16, 2, 1, 64, 96, None, None),
        (8, 16, 2, 2, 65, 96, "bcast", "2d"),
        (8, 16, 2, 4, 128, 160, "all_masked", None),
        (8, 16, 2, 8, 257, 320, "qsa", "2d"),
        (8, 8, 1, 1, 32768, 0, "stride8", None),
    ]

    for bits, hq, hkv, q_len, s, cap, mask_mode, sinks_mode in cases:
        alloc_s = max(s, cap)
        q_mx = mx.array(rng.normal(0.0, 0.5, (1, hq, q_len, 256)).astype(np.float32)).astype(mx.bfloat16)
        k_full = mx.array(rng.normal(0.0, 0.5, (1, hkv, alloc_s, 256)).astype(np.float32)).astype(mx.bfloat16)
        v_full = mx.array(rng.normal(0.0, 0.5, (1, hkv, alloc_s, 256)).astype(np.float32)).astype(mx.bfloat16)
        kq_f, ks_f, kb_f = mx.quantize(k_full, group_size=64, bits=bits)
        vq_f, vs_f, vb_f = mx.quantize(v_full, group_size=64, bits=bits)
        kq, ks, kb = kq_f[:, :, :s, :], ks_f[:, :, :s, :], kb_f[:, :, :s, :]
        vq, vs, vb = vq_f[:, :, :s, :], vs_f[:, :, :s, :], vb_f[:, :, :s, :]

        mask_mx = None
        mask_np = None
        if mask_mode is not None:
            mh = hq if mask_mode == "per_head" else 1
            mv = rng.normal(0.0, 1.0, (1, mh, q_len, s)).astype(np.float32)
            if mask_mode == "all_masked":
                mv.fill(-np.inf)
            elif mask_mode == "qsa":
                mv.fill(-np.inf)
                mv[:, :, :, [0, 31, 32, 63, 64, 127, 256]] = 0.0
            elif mask_mode == "stride8":
                # Every block is live, so the empty-block fast path cannot help.
                mv.fill(-np.inf)
                mv[..., ::8] = 0.0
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

        ref = np_sdpa_ref(
            np.array(q_mx.astype(mx.float32)),
            np.array(kq),
            np.array(ks.astype(mx.float32)),
            np.array(kb.astype(mx.float32)),
            np.array(vq),
            np.array(vs.astype(mx.float32)),
            np.array(vb.astype(mx.float32)),
            scale=scale,
            group_size=64,
            bits=bits,
            mask_f32=mask_np,
            sinks_f32=sinks_np,
        )

        flag = f"MLX_OMARCHY_SDPA_SPLIT_Q{bits}"
        os.environ.pop(flag, None)
        y_split = mx.fast.quantized_sdpa_decode(
            q_mx, kq, ks, kb, vq, vs, vb,
            scale=scale, group_size=64, bits=bits,
            mask=mask_mx, sinks=sinks_mx,
        )
        mx.eval(y_split)
        if bits == 8 and hq == 8 * hkv:
            stage = "MLX_OMARCHY_SDPA_KV8_STAGE64"
            os.environ[stage] = "0"
            try:
                direct = mx.fast.quantized_sdpa_decode(
                    q_mx, kq, ks, kb, vq, vs, vb, scale=scale, group_size=64,
                    bits=bits, mask=mask_mx, sinks=sinks_mx,
                )
                mx.eval(direct)
                np.testing.assert_array_equal(
                    np.asarray(y_split.view(mx.uint16)), np.asarray(direct.view(mx.uint16)),
                    err_msg=f"KV8 stage64 differs from direct: {q_len=} {s=} {mask_mode=}",
                )
            finally:
                os.environ.pop(stage, None)
        os.environ[flag] = "0"
        y_base = mx.fast.quantized_sdpa_decode(
            q_mx, kq, ks, kb, vq, vs, vb,
            scale=scale, group_size=64, bits=bits,
            mask=mask_mx, sinks=sinks_mx,
        )
        mx.eval(y_base)
        os.environ.pop(flag, None)

        ys = np.array(y_split.astype(mx.float32))
        yb = np.array(y_base.astype(mx.float32))
        assert np.all(np.isfinite(ys)), f"non-finite output on case {(bits, hq, hkv, q_len, s)}"
        err_s = float(np.max(np.abs(ys - ref)))
        err_b = float(np.max(np.abs(yb - ref)))
        rounding = float(np.max(np.abs(ref))) * (2.0 ** -8)
        if mask_mode == "all_masked" and not np.isfinite(err_b):
            # The unsplit base kernel emits NaN on a fully -inf-masked input
            # (pre-existing; this path is not touched here). The reference
            # defines the degenerate output as zeros, so keep the split-vs-
            # reference check at the same floor the tolerance already allows.
            tol = 3.0 * rounding + 1e-5
        else:
            tol = max(err_b + 2.0 * rounding + 1e-6, 3.0 * rounding + 1e-5)
        assert err_s <= tol, (
            f"parity failure {(bits, hq, hkv, q_len, s, mask_mode, sinks_mode)}: "
            f"err_split={err_s:.6g} err_base={err_b:.6g} tol={tol:.6g}"
        )
        print(
            f"  PASS q{bits} hq={hq:2d} hkv={hkv} L={q_len} S={s:4d} mask={mask_mode!s:10s} "
            f"sinks={sinks_mode!s:4s} err_split={err_s:.5g} err_base={err_b:.5g}",
            flush=True,
        )

    # Verify exact P1 + P2 kernel IDs via subprocess dispatch trace (Q4 & Q8 default + =0 fallback).
    p1_q4_r4 = ids["SdpaDecodeSplitQ4MsP1R4BF16Hd256"]
    p1_q8_r4 = ids["SdpaDecodeSplitQ8MsP1R4BF16Hd256"]
    p2_hd256 = ids["SdpaDecodeSplitMsP2BF16Hd256"]
    stage64 = ids["SdpaDecodeSplitQ8MsP1R8Stage64BF16Hd256"]
    direct = ids["SdpaDecodeSplitQ8MsP1R8BF16Hd256"]
    cases = [
        ("q4_default_L1_S1024", 4, 1, None, (p1_q4_r4, p2_hd256), ()),
        ("q8_default_L1_S1024", 8, 1, None, (p1_q8_r4, p2_hd256), ()),
        ("q4_default_L4_S1024", 4, 4, None, (p1_q4_r4, p2_hd256), ()),
        ("q8_default_L9_S1024", 8, 9, None, (p1_q8_r4, p2_hd256), ()),
        ("q4_default_L12_S1024", 4, 12, None, (p1_q4_r4, p2_hd256), ()),
        ("q4_kill_L1_S1024", 4, 1, "0", (), (p1_q4_r4, p2_hd256)),
        ("q8_kill_L1_S1024", 8, 1, "0", (), (p1_q8_r4, p2_hd256)),
    ]
    name = mx.device_info().get("device_name", "")
    if "Apple" in name or "RADV" in name:
        cases.extend([
            ("stage64_default", 8, 1, None, (stage64, p2_hd256), (direct,)),
            ("stage64_kill", 8, 1, "0", (direct, p2_hd256), (stage64,)),
        ])
    for label, bits, q_len, flag_val, expect_ids, forbid_ids in cases:
        kv_heads = 2 if label.startswith("stage64") else 4
        trace_code = (
            "import os, mlx.core as mx\n"
            "mx.random.seed(7)\n"
            f"q = mx.random.normal((1, 16, {q_len}, 256), dtype=mx.bfloat16)\n"
            f"k = mx.random.normal((1, {kv_heads}, 1024, 256), dtype=mx.bfloat16)\n"
            f"v = mx.random.normal((1, {kv_heads}, 1024, 256), dtype=mx.bfloat16)\n"
            f"qk = mx.quantize(k, group_size=64, bits={bits})\n"
            f"qv = mx.quantize(v, group_size=64, bits={bits})\n"
            "mx.eval(q, *qk, *qv); mx.synchronize()\n"
            "os.environ['MLX_OMARCHY_TRACE_DISPATCH'] = '1'\n"
            f"y = mx.fast.quantized_sdpa_decode(q, *qk, *qv, scale=256**-0.5, group_size=64, bits={bits})\n"
            "mx.eval(y); mx.synchronize()\n"
        )
        env = dict(os.environ)
        env.pop("MLX_OMARCHY_TRACE_DISPATCH", None)
        flag = "MLX_OMARCHY_SDPA_KV8_STAGE64" if kv_heads == 2 else f"MLX_OMARCHY_SDPA_SPLIT_Q{bits}"
        if flag_val is None:
            env.pop(flag, None)
        else:
            env[flag] = flag_val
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
            assert eid in disps, f"{label}: expected kernel {eid} in trace {disps}"
        for fid in forbid_ids:
            assert fid not in disps, f"{label}: forbidden kernel {fid} in trace {disps}"
        print(f"TRACE_PASS {label}: disps={disps}", flush=True)
    return 0


class TestSdpaSplitQkvHd256(unittest.TestCase):
    def test_contract(self) -> None:
        run_contract_checks()

    def test_stage64_skips_masked_rows_before_value_reads(self) -> None:
        shader = REPO / "overlay/mlx/backend/omarchy/shaders/sdpa_decode_split_q8_ms_p1.comp"
        value_phase = shader.read_text().split("// Phase 3:", 1)[1]
        before_load = re.split(r"val_(?:q|scales|biases)\.values", value_phase, 1)[0]
        self.assertRegex(
            before_load,
            r"if\s*\(bcast_mask\s*&&\s*s_bias\[kk\]\s*==\s*NEGINF\)\s*\{\s*continue;",
        )

    def test_shader_compiles_all_hd256_q4_and_q8(self) -> None:
        glslc = shutil.which("glslc")
        glslang = shutil.which("glslangValidator")
        if not glslc and not glslang:
            self.skipTest("glslc/glslangValidator not installed")
        shader = REPO / "overlay/mlx/backend/omarchy/shaders/sdpa_decode_split_q8_ms_p1.comp"
        with tempfile.TemporaryDirectory() as td:
            variants = [(bits, r, []) for bits in (4, 8) for r in (1, 2, 4, 8)]
            variants.append((8, 8, ["-DSTAGE_K64=1"]))
            for bits, r, extra in variants:
                with self.subTest(bits=bits, repeats=r, flags=extra):
                    out = pathlib.Path(td) / f"hd256_q{bits}_r{r}.spv"
                    if glslc:
                        subprocess.run(
                            [
                                glslc,
                                "--target-env=vulkan1.1",
                                "-O",
                                f"-DSPLIT_R={r}",
                                f"-DSPLIT_BITS={bits}",
                                "-DHEAD_DIM=256",
                                *extra,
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
                                "-DHEAD_DIM=256",
                                *extra,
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
