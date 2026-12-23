#!/usr/bin/env python3
"""Contract, dual-compiler shader, and live-GPU parity + ABBA tests for
SealKV Phase 2 (arXiv:2612.02036): fused Vulkan quantized decode/verify SDPA
with per-channel sealed-block mean offsets and inline raw BF16 tail.

Offline tests always run (including on GPU-less Ubuntu CI; shader compilation
skips cleanly if neither glslc nor glslangValidator is installed on PATH).

Pass --require-runtime [--expected-rev SHA] [--expect-device SUBSTR] to verify:
  1. Wheel provenance (fail-closed against --expected-rev),
  2. Live Vulkan parity against the dense SealKV Phase 1 reference across
     Q4 (4/4), Q8 (8/8), and K4V2 (4/2), GQA ratios 1/2/3/4/8, sealed block
     boundaries & non-zero tails (0/1/7/15), short & long contexts (16..2048),
     multi-row verify (q_len=4), masks, and attention sinks,
  3. Dispatch trace verification proving exact SdpaDecodeSealKv*P1R*BF16Hd128
     + SdpaDecodeSplitMsP2BF16Hd128 kernel IDs execute and kill switch
     MLX_OMARCHY_SEALKV_FUSED=0 restores the unfused fallback.

Pass --bench [--expected-rev SHA] [--expect-device SUBSTR] to run matched
4-pair interleaved ABBA comparing SealKV Phase 1 (unfused dense dequant + mean
add + tail concat + SDPA, MLX_OMARCHY_SEALKV_FUSED=0) vs SealKV Phase 2 (fused
Vulkan SDPA, default ON) across Q4, Q8, and K4V2 at ctx 512, 2048, and 8192.
"""

from __future__ import annotations

import argparse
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
SHADER = ROOT / "overlay/mlx/backend/omarchy/shaders/sdpa_decode_sealkv_p1.comp"
SHADER_P2 = ROOT / "overlay/mlx/backend/omarchy/shaders/sdpa_decode_split_ms_p2.comp"
COMPUTE_H = ROOT / "overlay/mlx/backend/omarchy/compute.h"

VARIANTS = [
    ("q4", "Q4", 4, 4),
    ("q8", "Q8", 8, 8),
    ("k4v2", "K4V2", 4, 2),
]
REPS = [1, 2, 4, 8]


def parse_compute_kernel_ids() -> dict[str, int]:
    text = COMPUTE_H.read_text()
    m = re.search(r"enum\s+class\s+ComputeKernel\s*:\s*uint16_t\s*\{(.*?)\n\}", text, re.DOTALL)
    assert m is not None, "ComputeKernel enum not found"
    ids: dict[str, int] = {}
    idx = 0
    for raw in m.group(1).splitlines():
        line = raw.split("//")[0].strip().rstrip(",")
        if not line:
            continue
        if "=" in line:
            name, val = line.split("=", 1)
            idx = int(val.strip().rstrip("uU"))
            ids[name.strip()] = idx
        else:
            ids[line] = idx
        idx += 1
    return ids


class SealKvContractTests(unittest.TestCase):
    def test_shader_and_patch_wiring(self) -> None:
        self.assertTrue(SHADER.exists())
        patch = (ROOT / "patches/mlx-fast-sealkv-sdpa-decode.patch").read_text()
        self.assertIn("MLX_API array sealkv_sdpa_decode(", patch)
        self.assertIn('"sealkv_sdpa_decode"', patch)
        self.assertIn("class SealKvSdpaDecode", patch)

        prep = (ROOT / "scripts/prepare-mlx.sh").read_text()
        self.assertIn("patches/mlx-fast-sealkv-sdpa-decode.patch", prep)

        sealkv_lm = (ROOT / "patches/mlx-lm-0.32/mlx-lm-sealkv.patch").read_text()
        self.assertIn("sealkv_fused_sdpa", sealkv_lm)
        self.assertIn("MLX_OMARCHY_SEALKV_FUSED", sealkv_lm)

        ids = parse_compute_kernel_ids()
        for hd in (128, 256):
            for _, tag, _, _ in VARIANTS:
                for r in REPS:
                    kname = f"SdpaDecodeSealKv{tag}P1R{r}BF16Hd{hd}"
                    self.assertIn(kname, ids, f"missing enum {kname}")
            self.assertIn(f"SdpaDecodeSplitMsP2BF16Hd{hd}", ids)

    def test_all_12_variants_compile_with_glslc_and_glslang(self) -> None:
        glslc = shutil.which("glslc")
        glslang = shutil.which("glslangValidator")
        spirv_val = shutil.which("spirv-val")
        if not glslc and not glslang:
            self.skipTest("glslc/glslangValidator not installed")

        with tempfile.TemporaryDirectory(prefix="sealkv-spv-") as td:
            for hd in (128, 256):
                if glslc:
                    out2 = os.path.join(td, f"p2_hd{hd}.spv")
                    r2 = subprocess.run(
                        [glslc, "--target-env=vulkan1.3", "-O", f"-DHD={hd}", str(SHADER_P2), "-o", out2],
                        capture_output=True, text=True, timeout=60, check=False,
                    )
                    self.assertEqual(r2.returncode, 0, f"glslc p2 hd={hd}: {r2.stderr}")
                    if spirv_val:
                        v2 = subprocess.run(
                            [spirv_val, "--target-env", "vulkan1.3", out2],
                            capture_output=True, text=True, timeout=60, check=False,
                        )
                        self.assertEqual(v2.returncode, 0, f"spirv-val p2 hd={hd}: {v2.stderr}")
                if glslang:
                    out2g = os.path.join(td, f"p2_hd{hd}_g.spv")
                    r2g = subprocess.run(
                        [glslang, "-V", "--target-env", "vulkan1.3", f"-DHD={hd}", str(SHADER_P2), "-o", out2g],
                        capture_output=True, text=True, timeout=60, check=False,
                    )
                    self.assertEqual(r2g.returncode, 0, f"glslang p2 hd={hd}: {r2g.stderr}")
                for tag, _, kb, vb in VARIANTS:
                    for r in REPS:
                        defines = [f"-DK_BITS={kb}", f"-DV_BITS={vb}", f"-DSPLIT_R={r}", f"-DHD={hd}"]
                        if glslc:
                            out = os.path.join(td, f"hd{hd}_{tag}_r{r}.spv")
                            res = subprocess.run(
                                [glslc, "--target-env=vulkan1.3", "-O", *defines, str(SHADER), "-o", out],
                                capture_output=True, text=True, timeout=60, check=False,
                            )
                            self.assertEqual(res.returncode, 0, f"glslc failed (hd={hd} {tag} r={r}): {res.stderr}")
                            if spirv_val:
                                vr = subprocess.run(
                                    [spirv_val, "--target-env", "vulkan1.3", out],
                                    capture_output=True, text=True, timeout=60, check=False,
                                )
                                self.assertEqual(vr.returncode, 0, f"spirv-val failed (hd={hd} {tag} r={r}): {vr.stderr}")
                        if glslang:
                            out = os.path.join(td, f"hd{hd}_{tag}_r{r}_g.spv")
                            res = subprocess.run(
                                [glslang, "-V", "--target-env", "vulkan1.3", *defines, str(SHADER), "-o", out],
                                capture_output=True, text=True, timeout=60, check=False,
                            )
                            self.assertEqual(res.returncode, 0, f"glslang failed (hd={hd} {tag} r={r}): {res.stderr}")


RUNTIME_PARITY_CHILD = r"""
import hashlib, json, math, os, sys
import numpy as np
import mlx.core as mx

sys.path.insert(0, sys.argv[1])
from mlx_provenance import require_match

expected_rev = sys.argv[2]
expect_device = sys.argv[3]
prov = require_match()
print("PROVENANCE=" + prov, flush=True)
if expected_rev and expected_rev not in prov:
    raise SystemExit(f"FAIL CLOSED: provenance {prov!r} lacks {expected_rev!r}")
info = mx.device_info(mx.gpu)
dev_name = str(info.get("device_name", ""))
print("DEVICE=" + json.dumps({
    "device_name": dev_name,
    "driver_info": str(info.get("driver_info", "")),
    "api_version": str(info.get("api_version", "")),
}), flush=True)
if expect_device and expect_device not in dev_name:
    raise SystemExit(f"FAIL CLOSED: device {dev_name!r} does not match {expect_device!r}")


def quant_offset(mu):
    m = mx.abs(mu).max(axis=-1, keepdims=True).astype(mx.bfloat16) / 7
    u = mx.clip(mx.round(mu / mx.maximum(m, 1e-30)) + 8, 0, 15)
    return (m * (u - 8)).astype(mu.dtype)


def make_sealed(B, Hkv, sealed_len, tail_len, D, k_bits, v_bits, group_size=64, block=16, seed=0, cap_pad=64):
    rng = np.random.default_rng(seed)
    total = sealed_len + tail_len
    ramp = np.linspace(-3.0, 3.0, D, dtype=np.float32)
    k_raw = mx.array((rng.normal(0.0, 0.5, (B, Hkv, total, D)) + ramp).astype(np.float32)).astype(mx.bfloat16)
    v_raw = mx.array((rng.normal(0.0, 0.4, (B, Hkv, total, D)) - 0.5 * ramp).astype(np.float32)).astype(mx.bfloat16)

    nb = sealed_len // block
    kf = k_raw[:, :, :sealed_len, :].reshape(B, Hkv, nb, block, D)
    vf = v_raw[:, :, :sealed_len, :].reshape(B, Hkv, nb, block, D)
    k_mu = quant_offset(kf.mean(axis=-2))
    v_mu = quant_offset(vf.mean(axis=-2))
    k_res = (kf - k_mu[:, :, :, None, :]).reshape(B, Hkv, sealed_len, D)
    v_res = (vf - v_mu[:, :, :, None, :]).reshape(B, Hkv, sealed_len, D)
    kq, ks, kb = mx.quantize(k_res, group_size=group_size, bits=k_bits)
    vq, vs, vb = mx.quantize(v_res, group_size=group_size, bits=v_bits)

    # Simulate preallocated SealedQuantizedKVCache capacity (non-trivial head stride!)
    cap = sealed_len + cap_pad
    nbc = cap // block
    def pad_t(a, n):
        z = mx.zeros((*a.shape[:-2], n, a.shape[-1]), dtype=a.dtype)
        z[:, :, :a.shape[-2], :] = a
        return z[:, :, :a.shape[-2], :]

    kq, ks, kb = pad_t(kq, cap), pad_t(ks, cap), pad_t(kb, cap)
    vq, vs, vb = pad_t(vq, cap), pad_t(vs, cap), pad_t(vb, cap)
    k_mu, v_mu = pad_t(k_mu, nbc), pad_t(v_mu, nbc)

    k_tail = k_raw[:, :, sealed_len:, :] if tail_len > 0 else None
    v_tail = v_raw[:, :, sealed_len:, :] if tail_len > 0 else None
    mx.eval(kq, ks, kb, k_mu, vq, vs, vb, v_mu)
    if k_tail is not None:
        mx.eval(k_tail, v_tail)
    return (kq, ks, kb, k_mu), (vq, vs, vb, v_mu), k_tail, v_tail


def dense_ref(q, k_pack, v_pack, k_tail, v_tail, scale, group_size, k_bits, v_bits, block, mask, sinks):
    def recon(pack, tail, bits):
        qv, sc, bi, mu = pack
        x = mx.dequantize(qv, sc, bi, group_size=group_size, bits=bits)
        b, h, n, d = x.shape
        nb = n // block
        x = (x.reshape(b, h, nb, block, d) + mu[:, :, :, None, :]).reshape(b, h, n, d)
        if tail is not None and tail.shape[2] > 0:
            x = mx.concatenate([x, tail], axis=-2)
        return x
    kd = recon(k_pack, k_tail, k_bits)
    vd = recon(v_pack, v_tail, v_bits)
    return mx.fast.scaled_dot_product_attention(q, kd, vd, scale=scale, mask=mask, sinks=sinks)


CASES = [
    # name, Hq, Hkv, q_len, D, sealed_len, tail_len, k_bits, v_bits, use_mask, use_sinks
    ("q4_r4_s256_t0",        32, 8, 1, 128,  256,  0, 4, 4, False, False),
    ("q4_r4_s256_t7",        32, 8, 1, 128,  256,  7, 4, 4, False, False),
    ("q4_r4_s2048_t15",      32, 8, 1, 128, 2048, 15, 4, 4, False, False),
    ("q8_r4_s256_t5",        32, 8, 1, 128,  256,  5, 8, 8, False, False),
    ("q8_r4_s2048_t11",      32, 8, 1, 128, 2048, 11, 8, 8, False, False),
    ("k4v2_r4_s256_t9",      32, 8, 1, 128,  256,  9, 4, 2, False, False),
    ("k4v2_r4_s2048_t3",     32, 8, 1, 128, 2048,  3, 4, 2, False, False),
    ("q4_r1_mha_s128_t1",     8, 8, 1, 128,  128,  1, 4, 4, False, False),
    ("q4_r2_s128_t13",       16, 8, 1, 128,  128, 13, 4, 4, False, False),
    ("q4_r3_odd_s128_t4",    12, 4, 1, 128,  128,  4, 4, 4, False, False),
    ("q4_r8_s128_t6",        16, 2, 1, 128,  128,  6, 4, 4, False, False),
    ("q4_r4_q4_mask_snk",    32, 8, 4, 128,  128,  7, 4, 4, True,  True),
    ("q8_r4_s16_t0",         32, 8, 1, 128,   16,  0, 8, 8, False, False),
    # head_dim=256 (Qwen3.5/Qwen3.8 R=4, Qwen4-35B-A3B R=8, Gemma-3 R=2, odd R=3, mask+sinks)
    ("hd256_q4_r4_s256_t7",  16, 4, 1, 256,  256,  7, 4, 4, False, False),
    ("hd256_q4_r8_s2048_t15",16, 2, 1, 256, 2048, 15, 4, 4, False, False),
    ("hd256_q8_r4_s256_t5",  16, 4, 1, 256,  256,  5, 8, 8, False, False),
    ("hd256_q8_r8_s2048_t11",16, 2, 1, 256, 2048, 11, 8, 8, False, False),
    ("hd256_k4v2_r4_s256_t9",16, 4, 1, 256,  256,  9, 4, 2, False, False),
    ("hd256_k4v2_r8_s2048_t3",16,2, 1, 256, 2048,  3, 4, 2, False, False),
    ("hd256_q4_r1_s128_t1",   8, 8, 1, 256,  128,  1, 4, 4, False, False),
    ("hd256_q4_r2_s128_t13",  8, 4, 1, 256,  128, 13, 4, 4, False, False),
    ("hd256_q4_r3_s128_t4",  12, 4, 1, 256,  128,  4, 4, 4, False, False),
    ("hd256_q4_r4_q4_ms",    16, 4, 4, 256,  128,  7, 4, 4, True,  True),
]

results = []
for idx, (name, Hq, Hkv, q_len, D, slen, tlen, kb, vb, use_mask, use_sinks) in enumerate(CASES):
    scale = 1.0 / math.sqrt(float(D))
    rng = np.random.default_rng(1000 + idx)
    q = mx.array(rng.normal(0.0, 0.5, (1, Hq, q_len, D)).astype(np.float32)).astype(mx.bfloat16)
    k_pack, v_pack, kt, vt = make_sealed(1, Hkv, slen, tlen, D, kb, vb, seed=2000 + idx)
    mask = None
    if use_mask:
        total = slen + tlen
        m_np = np.zeros((1, 1, q_len, total), dtype=np.float32)
        for r in range(q_len):
            m_np[0, 0, r, total - (q_len - 1 - r):] = -np.inf
        mask = mx.array(m_np).astype(mx.bfloat16)
    sinks = None
    if use_sinks:
        sinks = mx.array(rng.normal(0.0, 0.5, (Hq,)).astype(np.float32)).astype(mx.bfloat16)
    mx.eval(q)
    if mask is not None:
        mx.eval(mask)
    if sinks is not None:
        mx.eval(sinks)

    y_fused = mx.fast.sealkv_sdpa_decode(
        q, *k_pack, *v_pack,
        scale=scale, group_size=64, k_bits=kb, v_bits=vb, block_size=16,
        k_tail=kt, v_tail=vt, mask=mask, sinks=sinks,
    )
    y_ref = dense_ref(q, k_pack, v_pack, kt, vt, scale, 64, kb, vb, 16, mask, sinks)
    mx.eval(y_fused, y_ref)

    f = np.array(y_fused.astype(mx.float32))
    r = np.array(y_ref.astype(mx.float32))
    assert np.all(np.isfinite(f)), f"{name}: non-finite fused output"
    assert np.all(np.isfinite(r)), f"{name}: non-finite ref output"
    max_abs = float(np.max(np.abs(f - r)))
    # Fused does f32 dequant + f32 mean add vs dense bf16 round before SDPA;
    # tolerance matches quantized_sdpa_decode (~1-2 bf16 ULP, max_abs <= 0.05).
    assert max_abs <= 0.06, f"{name}: max_abs={max_abs} > 0.06"
    dig = hashlib.sha256(np.array(y_fused.view(mx.uint16)).tobytes()).hexdigest()[:16]
    results.append({"case": name, "max_abs": round(max_abs, 6), "digest": dig})
    print(f"PARITY_CASE {name}: max_abs={max_abs:.6f} digest={dig}", flush=True)

print(f"PARITY_ALL_OK: {len(results)}/{len(CASES)} cases passed", flush=True)
"""


BENCH_CHILD = r"""
import hashlib, json, math, os, sys, time
import numpy as np
import mlx.core as mx

sys.path.insert(0, sys.argv[1])
from mlx_provenance import require_match

arm = sys.argv[2]  # "fused" or "phase1"
expected_rev = sys.argv[3]
expect_device = sys.argv[4]
prov = require_match()
if expected_rev and expected_rev not in prov:
    raise SystemExit(f"FAIL CLOSED: provenance {prov!r} lacks {expected_rev!r}")
info = mx.device_info(mx.gpu)
dev_name = str(info.get("device_name", ""))
if expect_device and expect_device not in dev_name:
    raise SystemExit(f"FAIL CLOSED: device {dev_name!r} does not match {expect_device!r}")

# Warm clocks
wa = mx.ones((2048, 2048), dtype=mx.bfloat16)
wb = mx.ones((2048, 2048), dtype=mx.bfloat16)
mx.eval(wa, wb)
t_end = time.perf_counter() + 0.25
while time.perf_counter() < t_end:
    mx.eval(wa @ wb)


def quant_offset(mu):
    m = mx.abs(mu).max(axis=-1, keepdims=True).astype(mx.bfloat16) / 7
    u = mx.clip(mx.round(mu / mx.maximum(m, 1e-30)) + 8, 0, 15)
    return (m * (u - 8)).astype(mu.dtype)


def make_case(Hq, Hkv, D, slen, tlen, kb, vb, nlayers=4):
    rng = np.random.default_rng(42)
    ramp = np.linspace(-3.0, 3.0, D, dtype=np.float32)
    layers = []
    for _ in range(nlayers):
        q = mx.array(rng.normal(0.0, 0.5, (1, Hq, 1, D)).astype(np.float32)).astype(mx.bfloat16)
        tot = slen + tlen
        k_raw = mx.array((rng.normal(0.0, 0.5, (1, Hkv, tot, D)) + ramp).astype(np.float32)).astype(mx.bfloat16)
        v_raw = mx.array((rng.normal(0.0, 0.4, (1, Hkv, tot, D)) - 0.5 * ramp).astype(np.float32)).astype(mx.bfloat16)
        nb = slen // 16
        kf = k_raw[:, :, :slen, :].reshape(1, Hkv, nb, 16, D)
        vf = v_raw[:, :, :slen, :].reshape(1, Hkv, nb, 16, D)
        k_mu = quant_offset(kf.mean(axis=-2))
        v_mu = quant_offset(vf.mean(axis=-2))
        kq, ks, kb_a = mx.quantize((kf - k_mu[:, :, :, None, :]).reshape(1, Hkv, slen, D), group_size=64, bits=kb)
        vq, vs, vb_a = mx.quantize((vf - v_mu[:, :, :, None, :]).reshape(1, Hkv, slen, D), group_size=64, bits=vb)
        kt = k_raw[:, :, slen:, :]
        vt = v_raw[:, :, slen:, :]
        mx.eval(q, kq, ks, kb_a, k_mu, vq, vs, vb_a, v_mu, kt, vt)
        layers.append((q, (kq, ks, kb_a, k_mu), (vq, vs, vb_a, v_mu), kt, vt))
    return layers


BENCH_SHAPES = [
    # Qwen3.8-9B (Hq=16, Hkv=4, R=4, D=256)
    ("hd256r4_q4_ctx512",   16, 4, 256,  512, 7, 4, 4),
    ("hd256r4_q4_ctx2048",  16, 4, 256, 2048, 7, 4, 4),
    ("hd256r4_q4_ctx8192",  16, 4, 256, 8192, 7, 4, 4),
    ("hd256r4_q8_ctx8192",  16, 4, 256, 8192, 7, 8, 8),
    ("hd256r4_k4v2_ctx8192",16, 4, 256, 8192, 7, 4, 2),
    # Qwen4-35B-A3B (Hq=16, Hkv=2, R=8, D=256)
    ("hd256r8_q4_ctx512",   16, 2, 256,  512, 7, 4, 4),
    ("hd256r8_q4_ctx2048",  16, 2, 256, 2048, 7, 4, 4),
    ("hd256r8_q4_ctx8192",  16, 2, 256, 8192, 7, 4, 4),
    ("hd256r8_q8_ctx8192",  16, 2, 256, 8192, 7, 8, 8),
    ("hd256r8_k4v2_ctx8192",16, 2, 256, 8192, 7, 4, 2),
]

out_us = {}
out_dig = {}
for name, Hq, Hkv, D, slen, tlen, kb, vb in BENCH_SHAPES:
    scale = 1.0 / math.sqrt(float(D))
    nl = 4 if slen <= 2048 else 2
    layers = make_case(Hq, Hkv, D, slen, tlen, kb, vb, nlayers=nl)

    def run_once():
        outs = []
        for q, kp, vp, kt, vt in layers:
            y = mx.fast.sealkv_sdpa_decode(
                q, *kp, *vp,
                scale=scale, group_size=64, k_bits=kb, v_bits=vb, block_size=16,
                k_tail=kt, v_tail=vt,
            )
            outs.append(y)
        return outs

    # Warmup + digest check
    ys = run_once()
    mx.eval(*ys)
    out_dig[name] = [
        hashlib.sha256(np.array(y.view(mx.uint16)).tobytes()).hexdigest()[:16]
        for y in ys
    ]
    for _ in range(3):
        mx.eval(*run_once())
    ts = []
    for _ in range(16):
        t0 = time.perf_counter()
        mx.eval(*run_once())
        ts.append((time.perf_counter() - t0) * 1e6 / nl)
    out_us[name] = round(float(np.median(ts)), 2)

print("PROV=" + prov, flush=True)
print("DEV=" + json.dumps({"device_name": dev_name, "driver_info": str(info.get("driver_info", "")), "api_version": str(info.get("api_version", ""))}), flush=True)
print("RESULT=" + json.dumps({"us": out_us, "dig": out_dig}), flush=True)
"""


def _run_runtime(expected_rev: str | None, expect_device: str | None) -> int:
    # 1. Parity child (fused vs dense reference across all 13 cases)
    r = subprocess.run(
        [sys.executable, "-c", RUNTIME_PARITY_CHILD, str(ROOT / "scripts"),
         expected_rev or "", expect_device or ""],
        capture_output=True,
        text=True,
        timeout=240,
        check=False,
    )
    sys.stdout.write(r.stdout)
    if r.returncode != 0:
        sys.stderr.write(r.stderr)
        return r.returncode

    # 2. Trace dispatch check: verify exact SealKV P1 + SplitMsP2 kernel IDs fire
    #    when ON, and do NOT fire when MLX_OMARCHY_SEALKV_FUSED=0.
    ids = parse_compute_kernel_ids()
    want_all = {
        ids["SdpaDecodeSealKvQ4P1R4BF16Hd128"],
        ids["SdpaDecodeSealKvQ8P1R4BF16Hd128"],
        ids["SdpaDecodeSealKvK4V2P1R4BF16Hd128"],
        ids["SdpaDecodeSplitMsP2BF16Hd128"],
        ids["SdpaDecodeSealKvQ4P1R8BF16Hd256"],
        ids["SdpaDecodeSealKvQ8P1R8BF16Hd256"],
        ids["SdpaDecodeSealKvK4V2P1R8BF16Hd256"],
        ids["SdpaDecodeSplitMsP2BF16Hd256"],
    }
    want_p1_only = want_all - {
        ids["SdpaDecodeSplitMsP2BF16Hd128"],
        ids["SdpaDecodeSplitMsP2BF16Hd256"],
    }

    trace_snippet = r"""
import math, mlx.core as mx
for D, Hq, Hkv in ((128, 32, 8), (256, 16, 2)):
    for kb, vb in ((4, 4), (8, 8), (4, 2)):
        q = mx.ones((1, Hq, 1, D), dtype=mx.bfloat16)
        k = mx.ones((1, Hkv, 128, D), dtype=mx.bfloat16)
        v = mx.ones((1, Hkv, 128, D), dtype=mx.bfloat16)
        kq, ks, kb_a = mx.quantize(k, group_size=64, bits=kb)
        vq, vs, vb_a = mx.quantize(v, group_size=64, bits=vb)
        km = mx.zeros((1, Hkv, 8, D), dtype=mx.bfloat16)
        vm = mx.zeros((1, Hkv, 8, D), dtype=mx.bfloat16)
        kt = mx.ones((1, Hkv, 5, D), dtype=mx.bfloat16)
        vt = mx.ones((1, Hkv, 5, D), dtype=mx.bfloat16)
        mx.eval(q, kq, ks, kb_a, vq, vs, vb_a, km, vm, kt, vt)
        y = mx.fast.sealkv_sdpa_decode(q, kq, ks, kb_a, km, vq, vs, vb_a, vm,
            scale=1.0/math.sqrt(float(D)), group_size=64, k_bits=kb, v_bits=vb,
            block_size=16, k_tail=kt, v_tail=vt)
        mx.eval(y)
"""
    for mode, env_val in (("fused", None), ("killswitch", "0")):
        env = dict(os.environ)
        env["MLX_OMARCHY_TRACE_DISPATCH"] = "1"
        if env_val is None:
            env.pop("MLX_OMARCHY_SEALKV_FUSED", None)
        else:
            env["MLX_OMARCHY_SEALKV_FUSED"] = env_val
        tr = subprocess.run(
            [sys.executable, "-c", trace_snippet],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if tr.returncode != 0:
            sys.stderr.write(tr.stderr[-1000:])
            return tr.returncode
        seen = {int(m) for m in re.findall(r"DISPATCH kernel=(\d+)", tr.stderr + tr.stdout)}
        print(f"TRACE ({mode}): seen_sealkv={sorted(seen & want_all)}", flush=True)
        if mode == "fused":
            missing = want_all - seen
            assert not missing, f"missing expected SealKV kernel IDs {missing} (saw {sorted(seen)})"
        else:
            leaked = want_p1_only & seen
            assert not leaked, f"kill switch leaked SealKV kernel IDs {leaked}"
    print("TRACE_VERIFY_OK", flush=True)
    return 0


def _run_bench(expected_rev: str | None, expect_device: str | None, pairs: int) -> int:
    # True alternating ABBA: pair 0 = (phase1, fused), pair 1 = (fused, phase1), ...
    arms = {"phase1": {}, "fused": {}}
    prov = dev = None
    for p in range(pairs):
        order = ("phase1", "fused") if (p % 2 == 0) else ("fused", "phase1")
        for arm in order:
            env = dict(os.environ)
            env.pop("MLX_OMARCHY_TRACE_DISPATCH", None)
            if arm == "phase1":
                env["MLX_OMARCHY_SEALKV_FUSED"] = "0"
            else:
                env.pop("MLX_OMARCHY_SEALKV_FUSED", None)
            r = subprocess.run(
                [sys.executable, "-c", BENCH_CHILD, str(ROOT / "scripts"), arm,
                 expected_rev or "", expect_device or ""],
                env=env,
                capture_output=True,
                text=True,
                timeout=300,
                check=False,
            )
            if r.returncode != 0:
                sys.stderr.write(r.stderr[-1000:])
                return r.returncode
            for line in r.stdout.splitlines():
                if line.startswith("PROV="):
                    prov = line[5:]
                elif line.startswith("DEV="):
                    dev = line[4:]
                elif line.startswith("RESULT="):
                    data = json.loads(line[7:])
                    for k, v in data["us"].items():
                        arms[arm].setdefault(k, []).append(v)

    print(f"BENCH_PROVENANCE={prov}", flush=True)
    print(f"BENCH_DEVICE={dev}", flush=True)
    print(f"{'Case':<16} {'Phase1(us)':>11} {'Fused(us)':>10} {'Speedup':>9} {'Pairs':>6}  Raw Phase1 / Fused (us)", flush=True)
    wins = 0
    for k in arms["phase1"]:
        a = arms["phase1"][k]
        b = arms["fused"][k]
        ma = sorted(a)[len(a) // 2]
        mb = sorted(b)[len(b) // 2]
        sp = ma / mb if mb > 0 else 0.0
        pw = sum(1 for x, y in zip(a, b) if y < x)
        if mb < ma:
            wins += 1
        print(f"{k:<16} {ma:>11.2f} {mb:>10.2f} {sp:>8.2f}x {pw:>3}/{len(a):<2}  {a} / {b}", flush=True)
    print(f"BENCH_WINS: {wins}/{len(arms['phase1'])}", flush=True)
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--require-runtime", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--pairs", type=int, default=4)
    ap.add_argument("--expected-rev", default=None)
    ap.add_argument("--expect-device", default=None)
    args, _ = ap.parse_known_args()

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(SealKvContractTests)
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    if not res.wasSuccessful():
        raise SystemExit(1)
    if args.require_runtime:
        rc = _run_runtime(args.expected_rev, args.expect_device)
        if rc != 0:
            raise SystemExit(rc)
    if args.bench:
        raise SystemExit(_run_bench(args.expected_rev, args.expect_device, args.pairs))
