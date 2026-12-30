#!/usr/bin/env python3
"""Bitwise parity and drift guards for the Qwen GDN fused route
(Workbook #214/#219).

The Qwen gated-delta-net layers must never silently diverge between prefill
and decode. Three silent-divergence classes this file pins:

  1. Single-block scan (block_size=528 / num_splits=1). A T=528 scalar-g
     prefill is one logical scan block: exactly one GatedDeltaPrefill*
     dispatch unit. The multi-chunk two-pass scan is opt-in only
     (MLX_OMARCHY_GDN_PREFILL_CHUNKED=1); the default computes
     kGdnChunk = T so chunks == 1 and pass 0 is skipped. A future change
     that splits the block by default reorders the recurrence and must
     not ship silently.
  2. fp32 g & beta drift guards. Upstream MLX v0.33.0 emits float32 gates
     and float32 beta; the fused route admits both via flag bits 4u/16u.
     receipt 2026-12-19-rx9070-r2-gdn-beta-f32-lm-r2s32 documents the
     regression this guards: a dispatch that only checked bf16 let f32
     beta drift onto the composed fallback, a 24-30x slowdown with no
     error. Every prefill kernel family's params.flags site must carry
     both bits, and the runtime legs must observe a GDN kernel dispatch
     for both dtypes.
  3. Bitwise parity inside claimed-0-ULP pairs. The chunked two-pass scan
     is documented bit-identical to the single-block scan
     ("Chunk-parallel arithmetic is identical token-by-token"): the
     runtime leg compares digests of default vs
     MLX_OMARCHY_GDN_PREFILL_CHUNKED=1 outputs bit for bit.

Offline contract legs always run; pass --require-runtime
[--expected-rev SHA] [--expect-device SUBSTR] on a Vulkan host for the
live legs: dispatch-trace counts, chunked-vs-single-block bit equality,
fp32 g/beta drift, raw A_log fp32 decode, and a float64-reference drift
check over a prefill state followed by decode steps.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PRIMITIVES_CPP = ROOT / "overlay/mlx/backend/omarchy/primitives.cpp"
COMPUTE_H = ROOT / "overlay/mlx/backend/omarchy/compute.h"

PREFILL_KERNELS = [
    "GatedDeltaPrefillBF16",
    "GatedDeltaPrefillLegacyBF16",
    "GatedDeltaPrefillCoopmatBF16",
    "GatedDeltaPrefillCoopmatBatchBF16",
    "GatedDeltaPrefillKktqkt",
    "GatedDeltaPrefillCoopmatHoistBF16",
    "GatedDeltaPrefillCoopmatSplitPrepBF16",
    "GatedDeltaPrefillCoopmatSplitWalkBF16",
    "GatedDeltaPrefillCoopmat16NaxBF16",
    "GatedDeltaPrefillRecur32BF16",
    "GatedDeltaPrefillRecur32MaskedBF16",
    "GatedDeltaPrefillRecur32Vec4BF16",
    "GatedDeltaPrefillRecur8BF16",
    "GatedDeltaPrefillRecur8R2BF16",
    "GatedDeltaPrefillRecur8StagedBF16",
]

# Kernel pairs that together form ONE logical prefill unit (each is one
# dispatch of a two-dispatch fused sequence, bit-identical to the single
# kernel it splits). A partner missing its mate means a half-written
# state — that is a divergence.
PREFILL_PAIRS = [
    {"GatedDeltaPrefillCoopmatSplitPrepBF16",
     "GatedDeltaPrefillCoopmatSplitWalkBF16"},
    {"GatedDeltaPrefillKktqkt",
     "GatedDeltaPrefillCoopmatHoistBF16"},
]

DECODE_KERNELS = [
    "GatedDeltaDecodeBF16",
    "GatedDeltaDecodeBF16Untiled",
    "GatedDeltaDecodeBF16Pf",
    "GatedDeltaDecodeBF16Composed",
    "GatedDeltaDecodeBF16UntiledComposed",
    "GatedDeltaDecodeBF16PfComposed",
    "GatedDeltaDecodeBF16Gqa",
    "GatedDeltaDecodeBF16PfComposedGqa",
    "GatedDeltaDecodeBF16PfWide",
    "GatedDeltaDecodeBF16Sg32",
    "GatedDeltaDecodeConvBF16Pf",
    "GatedDeltaDecodeConvBF16PfWide",
    "GatedDeltaDecodeConvNormBF16Pf",
    "GatedDeltaDecodeConvNormBF16PfWide",
    "GatedDeltaDecodeConvNormBF16Sg32",
    "GatedDeltaDecodeConvNormBF16Sg32Fast",
    "GatedDeltaDecodeConvNormBaBF16Sg32",
    "GatedDeltaDecodeConvBF16PfGqa",
    "GatedDeltaDecodeConvNormBF16PfGqa",
    "GatedDeltaDecodeConvNormBF16PfGqaBurst",
    "GatedDeltaDecodeConvNormBF16PfGqaBurstWide",
    "GatedDeltaDecodeConvNormSplit4BF16Sg32Fast",
]


def parse_compute_kernel_ids() -> dict[str, int]:
    text = COMPUTE_H.read_text()
    m = re.search(
        r"enum\s+class\s+ComputeKernel\s*:\s*uint16_t\s*\{(.*?)\n\}",
        text, re.DOTALL)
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


class GdnParityContractTests(unittest.TestCase):
    """Static guards on the dispatch contract in primitives.cpp."""

    def test_flag_bits_cover_every_prefill_flags_site(self) -> None:
        """Every params.flags/g_flags site in the GDN region must set the
        f32-g (4u) and f32-beta (16u) bits. A site that drops either bit
        silently reads f32 words as bf16 or routes them to the fallback."""
        src = PRIMITIVES_CPP.read_text()
        # Locate the GatedDeltaUpdate::eval_gpu region: from the dtype
        # admission comment through the end of the chunked-scan dispatch.
        start = src.index("void GatedDeltaUpdate::eval_gpu")
        end = src.index("bool Int8Matmul::use_fallback")
        region = src[start:end]
        flag_sites = re.findall(
            r"(?:params\.flags|g_flags)\s*=\s*\((.*?)\);", region, re.S)
        g_bits = [
            s for s in flag_sites if "g.dtype() == float32 ? 4u : 0u" in s]
        beta_bits = [
            s for s in flag_sites if "beta.dtype() == float32 ? 16u : 0u" in s]
        # The prefill region carries several flags sites (recur32, coopmat
        # nax, coopmat batch/split/hoist, generic scan). Every site that
        # forwards dtypes must carry BOTH drift bits.
        self.assertGreaterEqual(
            len(flag_sites), 4,
            f"expected >=4 GDN flags sites, found {len(flag_sites)}")
        for i, site in enumerate(flag_sites):
            self.assertIn(
                "g.dtype() == float32 ? 4u : 0u", site,
                f"flags site {i} lost the f32-g bit:\n{site}")
            self.assertIn(
                "beta.dtype() == float32 ? 16u : 0u", site,
                f"flags site {i} lost the f32-beta bit:\n{site}")
        self.assertEqual(len(g_bits), len(flag_sites))
        self.assertEqual(len(beta_bits), len(flag_sites))

    def test_f32_dtype_admission(self) -> None:
        """The fused_ready admission must keep accepting f32 beta (and the
        raw route f32 A_log) or f32 inputs fall to the composed path."""
        src = PRIMITIVES_CPP.read_text()
        self.assertIn(
            "(beta.dtype() == bfloat16 || beta.dtype() == float32)", src,
            "fused_ready no longer admits f32 beta")
        self.assertIn(
            "(A_log.dtype() == bfloat16 || A_log.dtype() == float32)", src,
            "raw route no longer admits f32 A_log")
        self.assertIn(
            "g.dtype() == bfloat16 || g.dtype() == float32", src,
            "fused_ready no longer admits f32 g")

    def test_single_block_default(self) -> None:
        """num_splits=1: the default chunk is the whole sequence; chunked
        mode stays opt-in behind MLX_OMARCHY_GDN_PREFILL_CHUNKED."""
        src = PRIMITIVES_CPP.read_text()
        self.assertIn('env_flag("MLX_OMARCHY_GDN_PREFILL_CHUNKED")', src)
        self.assertIn(
            "std::max<uint32_t>(static_cast<uint32_t>(T), 1u)", src,
            "kGdnChunk no longer defaults to the whole sequence")
        self.assertIn(
            "(static_cast<uint32_t>(T) + kGdnChunk - 1) / kGdnChunk", src,
            "chunks computation changed")

    def test_kernel_enums_present(self) -> None:
        ids = parse_compute_kernel_ids()
        for name in PREFILL_KERNELS + DECODE_KERNELS:
            self.assertIn(name, ids, f"missing ComputeKernel::{name}")


# ---------------------------------------------------------------------------
# Runtime children (require a Vulkan GPU + the fused wheel)
# ---------------------------------------------------------------------------

# Shared preamble: shapes mirror the Qwen3.5/3.8 GDN layers (Hk=16 value
# heads expand to Hv=32, Dk=Dv=128, scalar per-head g).
_CHILD_PREAMBLE = r"""
import hashlib, json, os, sys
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

T = 528
B, Hk, Hv, Dk, Dv = 1, 16, 32, 128, 128
rng = np.random.default_rng(20261221)

q_np = rng.normal(0, 0.25, (B, T, Hk, Dk))
q_np /= np.linalg.norm(q_np, axis=-1, keepdims=True) + 1e-6
k_np = rng.normal(0, 0.25, (B, T, Hk, Dk))
k_np /= np.linalg.norm(k_np, axis=-1, keepdims=True) + 1e-6
v_np = rng.normal(0, 0.5, (B, T, Hv, Dv))
g_np = np.exp(rng.uniform(-1.5, -0.01, (B, T, Hv)))
beta_np = rng.uniform(0.05, 0.95, (B, T, Hv))
h0_np = rng.normal(0, 0.2, (B, Hv, Dv, Dk))

q = mx.array(q_np.astype(np.float32)).astype(mx.bfloat16)
k = mx.array(k_np.astype(np.float32)).astype(mx.bfloat16)
v = mx.array(v_np.astype(np.float32)).astype(mx.bfloat16)
h0 = mx.array(h0_np.astype(np.float32))
g_bf = mx.array(g_np.astype(np.float32)).astype(mx.bfloat16)
b_bf = mx.array(beta_np.astype(np.float32)).astype(mx.bfloat16)
g_f32 = mx.array(g_np.astype(np.float32))
b_f32 = mx.array(beta_np.astype(np.float32))
mx.eval(q, k, v, h0, g_bf, b_bf, g_f32, b_f32)

def dig(arr):
    return hashlib.sha256(
        np.array(arr.view(mx.uint16)).tobytes()).hexdigest()[:16]
"""


# Leg 1: single-block dispatch. Emits the kernel ids seen and the output
# digests for the default call.
_CHILD_DISPATCH = _CHILD_PREAMBLE + r"""
y, s = mx.fast.gated_delta_update(q, k, v, g_bf, b_bf, h0, None)
mx.eval(y, s)
print("YDIG=" + dig(y) + " SDIG=" + dig(s), flush=True)
"""


# Leg 2/3: fp32 drift. Same call with f32 g and/or f32 beta; the child
# asserts a GDN prefill kernel dispatched by printing digests — the
# parent inspects the dispatch trace.
_CHILD_DRIFT = _CHILD_PREAMBLE + r"""
which = os.environ.get("GDN_DRIFT", "g")
if which == "g":
    y, s = mx.fast.gated_delta_update(q, k, v, g_f32, b_bf, h0, None)
elif which == "beta":
    y, s = mx.fast.gated_delta_update(q, k, v, g_bf, b_f32, h0, None)
else:
    y, s = mx.fast.gated_delta_update(q, k, v, g_f32, b_f32, h0, None)
mx.eval(y, s)
y32 = np.array(y.astype(mx.float32))
assert np.isfinite(y32).all(), "non-finite prefill output under f32 drift"
print("YDIG=" + dig(y) + " SDIG=" + dig(s), flush=True)
"""


# Leg 4: chunked vs single-block bit equality. The env toggle is a
# process-static in C++, so each arm gets its own child.
_CHILD_CHUNKED = _CHILD_PREAMBLE + r"""
y, s = mx.fast.gated_delta_update(q, k, v, g_bf, b_bf, h0, None)
mx.eval(y, s)
print("YDIG=" + dig(y) + " SDIG=" + dig(s), flush=True)
"""


# Leg 5: MLX promotes precomputed gates to f32. Only the raw route
# uses a GatedDeltaDecode* kernel; the precomputed route uses the scan.
_CHILD_DECODE = _CHILD_PREAMBLE + r"""
q1 = q[:, -1:, :, :]
k1 = k[:, -1:, :, :]
v1 = v[:, -1:, :, :]
g1 = g_bf[:, -1:, :]
b1 = b_bf[:, -1:, :]
y, s = mx.fast.gated_delta_update(q1, k1, v1, g1, b1, h0, None)
mx.eval(y, s)
print("DECODE_YDIG=" + dig(y) + " DECODE_SDIG=" + dig(s), flush=True)

# Raw route (Qwen3.5/3.8 callers): a/b/dt_bias bf16, A_log f32 — the
# checkpoint stores it f32 and the fused path must keep dispatching.
if hasattr(mx.fast, "gated_delta_update_raw"):
    Hv_ = Hv
    a = mx.array(rng.uniform(-3.0, -1.0, (B, 1, Hv_)).astype(np.float32)).astype(mx.bfloat16)
    b = mx.array(rng.uniform(0.05, 0.95, (B, 1, Hv_)).astype(np.float32)).astype(mx.bfloat16)
    al = mx.array(rng.uniform(-3.0, -0.5, (Hv_,)).astype(np.float32))  # f32
    dt = mx.array(rng.uniform(0.1, 2.0, (Hv_,)).astype(np.float32)).astype(mx.bfloat16)
    mx.eval(a, b, al, dt)
    yr, sr = mx.fast.gated_delta_update_raw(q1, k1, v1, a, b, al, dt, h0, None)
    mx.eval(yr, sr)
    print("RAW_YDIG=" + dig(yr) + " RAW_SDIG=" + dig(sr), flush=True)
"""


# Leg 6: fp64 drift reference. Sequential delta rule per head; value head
# j reads key head j // (Hv / Hk) (mx.repeat order on the head axis).
_REF = r"""
def ref_f64(q, k, v, g, beta, h0):
    B, T, Hk, Dk = q.shape
    Hv, Dv = v.shape[2], v.shape[3]
    rep = Hv // Hk
    S = h0.astype(np.float64).copy()
    out = np.zeros((B, T, Hv, Dv), dtype=np.float64)
    for h in range(Hv):
        kh = h // rep
        for t in range(T):
            for b in range(B):
                S[b, h] = S[b, h] * float(g[b, t, h])
                kt = k[b, t, kh].astype(np.float64)
                pred = S[b, h] @ kt
                delta = float(beta[b, t, h]) * (v[b, t, h].astype(np.float64) - pred)
                S[b, h] = S[b, h] + np.outer(delta, kt)
                out[b, t, h] = S[b, h] @ q[b, t, kh].astype(np.float64)
    return out, S
"""

_CHILD_DRIFT_REF = _CHILD_PREAMBLE + _REF + r"""
y, s = mx.fast.gated_delta_update(q, k, v, g_bf, b_bf, h0, None)
mx.eval(y, s)
q64 = q_np.astype(np.float64)
k64 = k_np.astype(np.float64)
v64 = v_np.astype(np.float64)
g64 = np.array(g_bf.astype(mx.float32)).astype(np.float64)
b64 = np.array(b_bf.astype(mx.float32)).astype(np.float64)
h64 = h0_np.astype(np.float64)
ref_y, ref_s = ref_f64(q64, k64, v64, g64, b64, h64)
y_np = np.array(y.astype(mx.float32)).astype(np.float64)
s_np = np.array(s.astype(mx.float32))
y_l2 = float(np.linalg.norm(y_np - ref_y) / max(np.linalg.norm(ref_y), 1e-12))
s_l2 = float(np.linalg.norm(s_np - ref_s) / max(np.linalg.norm(ref_s), 1e-12))
print(json.dumps({"y_l2": y_l2, "s_l2": s_l2}), flush=True)
# bf16 input rounding accumulates over the 528-token recurrence; on the
# RX 9070 (RADV GFX1201, single-block scan) measured y_l2=3.3e-3,
# s_l2=2.4e-3. Bounds give ~2x headroom — a structural divergence (wrong
# head map, dropped decay, fallback kernel) produces relative L2 ~1e-1+.
assert y_l2 <= 6e-3, f"prefill output drifted: y_l2={y_l2}"
assert s_l2 <= 6e-3, f"prefill state drifted: s_l2={s_l2}"

# Prefill -> decode continuity: step the kernel state T=1 three more
# tokens and compare against the f64 reference continued the same way.
qs = np.array(q.astype(mx.float32)).astype(np.float64)
ks = np.array(k.astype(mx.float32)).astype(np.float64)
for i in range(3):
    t = T - 3 + i
    q1 = mx.array(qs[:, t:t+1].astype(np.float32)).astype(mx.bfloat16)
    k1 = mx.array(ks[:, t:t+1].astype(np.float32)).astype(mx.bfloat16)
    v1 = mx.array(v_np[:, t:t+1].astype(np.float32)).astype(mx.bfloat16)
    g1 = mx.array(g_np[:, t:t+1].astype(np.float32)).astype(mx.bfloat16)
    b1 = mx.array(beta_np[:, t:t+1].astype(np.float32)).astype(mx.bfloat16)
    y1, s = mx.fast.gated_delta_update(q1, k1, v1, g1, b1, s, None)
    mx.eval(y1, s)
    S = s_np.astype(np.float64)
    for h in range(Hv):
        kh = h // (Hv // Hk)
        S[0, h] = S[0, h] * float(g64[0, t, h])
        kt = k64[0, t, kh]
        pred = S[0, h] @ kt
        delta = float(b64[0, t, h]) * (v64[0, t, h] - pred)
        S[0, h] = S[0, h] + np.outer(delta, kt)
    s_np = np.array(s.astype(mx.float32))
d_l2 = float(np.linalg.norm(s_np - S) / max(np.linalg.norm(S), 1e-12))
print(json.dumps({"decode_cont_s_l2": d_l2}), flush=True)
assert d_l2 <= 1e-2, f"decode continuation diverged: s_l2={d_l2}"
"""


def _run_child(src: str, extra_env: dict[str, str] | None = None,
               trace: bool = True) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env.pop("MLX_OMARCHY_GDN_PREFILL_CHUNKED", None)
    if trace:
        env["MLX_OMARCHY_TRACE_DISPATCH"] = "1"
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        [sys.executable, "-c", src, str(ROOT / "scripts"),
         _EXPECTED_REV or "", _EXPECT_DEVICE or ""],
        env=env, capture_output=True, text=True, timeout=600, check=False)


def _seen_ids(r: subprocess.CompletedProcess) -> set[int]:
    return {int(m) for m in re.findall(
        r"DISPATCH kernel=(\d+)", r.stderr + r.stdout)}


def _require_ok(r: subprocess.CompletedProcess) -> None:
    if r.returncode != 0:
        sys.stdout.write(r.stdout)
        sys.stderr.write(r.stderr[-3000:])
    assert r.returncode == 0, "runtime child failed"


_EXPECTED_REV: str | None = None
_EXPECT_DEVICE: str | None = None


def _runtime() -> int:
    ids = parse_compute_kernel_ids()
    prefill_ids = {ids[n] for n in PREFILL_KERNELS}
    decode_ids = {ids[n] for n in DECODE_KERNELS}
    pair_ids = [{ids[n] for n in pair} for pair in PREFILL_PAIRS]
    scan_ids = {ids["GatedDeltaPrefillBF16"],
                ids["GatedDeltaPrefillLegacyBF16"]}

    # -- Leg 1: block_size=528 / num_splits=1 dispatch pin --------------
    r = _run_child(_CHILD_DISPATCH)
    _require_ok(r)
    seen = _seen_ids(r)
    pf = seen & prefill_ids
    assert pf, f"no GDN prefill kernel dispatched (saw {sorted(seen)})"
    # No orphan pair member: SplitPrep without Walk (or Kktqkt without
    # Hoist) leaves the state half-written.
    for pair in pair_ids:
        hit = seen & pair
        assert len(hit) != 1, (
            f"half a fused pair dispatched: {sorted(hit)} of {sorted(pair)}")
    # num_splits=1: the generic two-pass scan may fire at most once
    # (chunks==1 skips pass 0). Each dispatch prints one DISPATCH line,
    # so count occurrences — a second scan dispatch means the sequence
    # was silently split into blocks.
    dispatches = [int(m) for m in re.findall(
        r"DISPATCH kernel=(\d+)", r.stderr + r.stdout)]
    n_scan = sum(1 for d in dispatches if d in scan_ids)
    assert n_scan <= 1, (
        f"generic scan dispatched {n_scan} times — sequence split into "
        "blocks; num_splits must stay 1 by default")
    # Every prefill kernel seen is one logical unit: total count is 1,
    # or exactly a declared pair.
    if len(pf) > 1:
        assert any(pf <= pair for pair in pair_ids), (
            f"unexpected prefill kernel mix {sorted(pf)}")
    sys.stdout.write(r.stdout)
    print("LEG1 single-block dispatch OK", flush=True)

    # -- Legs 2/3: fp32 g and fp32 beta drift guards --------------------
    for which in ("g", "beta", "both"):
        r = _run_child(_CHILD_DRIFT, {"GDN_DRIFT": which})
        _require_ok(r)
        seen = _seen_ids(r)
        pf = seen & prefill_ids
        assert pf, (
            f"f32 {which} drifted off the fused route — no GDN kernel "
            f"dispatched (saw {sorted(seen)})")
        sys.stdout.write(r.stdout)
        print(f"LEG2/3 f32-{which} drift guard OK", flush=True)

    # -- Leg 4: chunked (num_splits>1) vs single-block bit equality -----
    # Force the generic scan on both arms (recur32/coopmat/nax off) so the
    # chunked toggle actually exercises the two-pass path. The chunked
    # scan is documented bit-identical to the single-block scan
    # ("Chunk-parallel arithmetic is identical token-by-token").
    scan_env = {"MLX_OMARCHY_GDN_RECUR32": "0",
                "MLX_OMARCHY_NO_COOPMAT_GDN": "1"}
    r_a = _run_child(_CHILD_CHUNKED, scan_env, trace=False)
    _require_ok(r_a)
    r_b = _run_child(_CHILD_CHUNKED,
                     {**scan_env, "MLX_OMARCHY_GDN_PREFILL_CHUNKED": "1"},
                     trace=False)
    _require_ok(r_b)
    dig_a = dict(re.findall(r"(\w+)=([0-9a-f]{16})", r_a.stdout))
    dig_b = dict(re.findall(r"(\w+)=([0-9a-f]{16})", r_b.stdout))
    assert dig_a.get("YDIG") and dig_b.get("YDIG"), (
        f"missing digests: {r_a.stdout} / {r_b.stdout}")
    assert (dig_a["YDIG"] == dig_b["YDIG"]
            and dig_a["SDIG"] == dig_b["SDIG"]), (
        "chunked two-pass scan diverged from the single-block scan: "
        f"{dig_a} vs {dig_b}")
    # Confirm the chunked arm really took the two-pass route (2 scan
    # dispatches) — otherwise the bit-equality is vacuous.
    r_t = _run_child(_CHILD_CHUNKED,
                     {**scan_env, "MLX_OMARCHY_GDN_PREFILL_CHUNKED": "1"})
    _require_ok(r_t)
    disp_t = [int(m) for m in re.findall(
        r"DISPATCH kernel=(\d+)", r_t.stderr + r_t.stdout)]
    n_scan_t = sum(1 for d in disp_t if d in scan_ids)
    assert n_scan_t == 2, (
        f"expected pass-0 + pass-1 scan dispatches under CHUNKED=1, saw "
        f"{n_scan_t} (kernels {sorted(set(disp_t) & scan_ids)})")
    print("LEG4 chunked-vs-single-block 0-ULP OK (2-pass confirmed)",
          flush=True)

    # -- Leg 5: decode drift (bf16 + raw f32 A_log) ----------------------
    r = _run_child(_CHILD_DECODE)
    _require_ok(r)
    seen = _seen_ids(r)
    assert seen & scan_ids, (
        f"T=1 precomputed gates missed the scan (saw {sorted(seen)})")
    assert seen & decode_ids, (
        f"T=1 raw gates missed the decode kernel (saw {sorted(seen)})")
    sys.stdout.write(r.stdout)
    print("LEG5 decode drift guard OK", flush=True)

    # -- Leg 6: fp64 drift + prefill->decode continuity ------------------
    r = _run_child(_CHILD_DRIFT_REF, trace=False)
    _require_ok(r)
    sys.stdout.write(r.stdout)
    print("LEG6 fp64 drift + decode continuity OK", flush=True)

    print("ALL_GDN_BITWISE_PARITY_RUNTIME_LEGS_PASS", flush=True)
    return 0


def main() -> int:
    global _EXPECTED_REV, _EXPECT_DEVICE
    ap = argparse.ArgumentParser()
    ap.add_argument("--require-runtime", action="store_true")
    ap.add_argument("--expected-rev", default=None)
    ap.add_argument("--expect-device", default=None)
    args = ap.parse_args()
    _EXPECTED_REV = args.expected_rev
    _EXPECT_DEVICE = args.expect_device

    suite = unittest.TestLoader().loadTestsFromTestCase(
        GdnParityContractTests)
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    if not res.wasSuccessful():
        return 1
    if args.require_runtime:
        return _runtime()
    print("ALL_GDN_BITWISE_PARITY_CONTRACT_TESTS_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
