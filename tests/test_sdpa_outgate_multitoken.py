#!/usr/bin/env python3
# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Contract, dual-compiler SPIR-V, and live GPU parity tests for multi-token
(1 <= q_len <= 8) SDPA + InklingGatedMul outgate fold across both
SdpaDecodeSingleMsOutgateBF16Hd128 and SdpaDecodeSplitMsP2BF16Hd128 (with
strided 3D Slice gate bypass).

Eliminates up to 48 InklingGatedMulBF16 + 48 CopyGeneralBF16 (strided gate
reshape) dispatches, barriers, and intermediate buffers per Inkling-2-Mini MTP
verify step at 0 ULP with zero new shaders or ComputeKernel enum changes.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parent.parent
OMARCHY_DIR = ROOT / "overlay" / "mlx" / "backend" / "omarchy"
SINGLE_MS_SHADER = OMARCHY_DIR / "shaders" / "sdpa_decode_single_ms_bf16_hd128.comp"
SPLIT_P2_SHADER = OMARCHY_DIR / "shaders" / "sdpa_decode_split_ms_p2.comp"
COMPUTE_H = OMARCHY_DIR / "compute.h"
FUSED_CHAIN_H = OMARCHY_DIR / "fused_chain.h"
FUSED_CHAIN_CPP = OMARCHY_DIR / "fused_chain.cpp"
PRIMITIVES_CPP = OMARCHY_DIR / "primitives.cpp"
TEST_SDPA_SPLIT = ROOT / "overlay" / "tests" / "omarchy" / "test_sdpa_split.cpp"
WIRING_SCRIPT = ROOT / "scripts" / "check_compute_kernel_wiring.py"
PARITY_GATE = ROOT / "scripts" / "ci" / "fused_parity_gate.py"


def _preprocess(src: str, defines: dict[str, int]) -> str:
    """Minimal GLSL preprocessor: evaluates flat `#if NAME` / `#if !NAME` /
    `#else` / `#endif` blocks. The omarchy shaders use no `#elif` and no
    nested expressions."""
    out: list[str] = []
    stack: list[bool] = []  # True while the current branch emits
    for line in src.splitlines():
        m = re.match(r"\s*#if\s+(!)?(\w+)\s*$", line)
        if m:
            val = bool(defines.get(m.group(2), 0))
            stack.append((not val) if m.group(1) else val)
            continue
        m = re.match(r"\s*#(ifdef|ifndef)\s+(\w+)\s*$", line)
        if m:
            val = m.group(2) in defines
            stack.append(val if m.group(1) == "ifdef" else not val)
            continue
        if re.match(r"\s*#else\s*$", line):
            stack[-1] = not stack[-1]
            continue
        if re.match(r"\s*#endif\s*$", line):
            stack.pop()
            continue
        if not stack or all(stack):
            out.append(line)
    return "\n".join(out)


def _squash(src: str) -> str:
    return re.sub(r"\s+", "", src)


def _contiguous_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    strides = [1] * len(shape)
    for ax in range(len(shape) - 2, -1, -1):
        strides[ax] = strides[ax + 1] * shape[ax + 1]
    return tuple(strides)


def _classify_sdpa_tail_layout(
    sdpa_shape: tuple[int, int, int, int],
    ops_chain: list[tuple[str, tuple[int, ...]]],
    tail_shape: tuple[int, int, int, int],
) -> bool | None:
    """Exact mirror of the InklingGatedMul SDPA outgate layout classifier.

    Returns:
      True  -> token-major (1, L, H, D)
      False -> head-major  (1, H, L, D)
      None  -> rejected (mismatch or same-numel reshape changing H/L/D)
    """
    _, heads, q_len, head_dim = sdpa_shape
    if tail_shape[0] != 1 or tail_shape[3] != head_dim:
        return None
    map_shape: tuple[int, ...] = sdpa_shape
    map_strides = _contiguous_strides(map_shape)
    for kind, arg in ops_chain:
        if kind == "transpose":
            if len(arg) != len(map_shape):
                return None
            map_shape = tuple(map_shape[a] for a in arg)
            map_strides = tuple(map_strides[a] for a in arg)
        else:
            if map_strides != _contiguous_strides(map_shape):
                return None
            map_shape = arg
            map_strides = _contiguous_strides(map_shape)
    if map_shape != tail_shape or map_strides[3] != 1:
        return None
    tok_major = (
        tail_shape[1] == q_len
        and tail_shape[2] == heads
        and (q_len == 1 or map_strides[1] == head_dim)
        and (heads == 1 or map_strides[2] == q_len * head_dim)
    )
    if tok_major:
        return True
    head_major = (
        tail_shape[1] == heads
        and tail_shape[2] == q_len
        and (heads == 1 or map_strides[1] == q_len * head_dim)
        and (q_len == 1 or map_strides[2] == head_dim)
    )
    if head_major:
        return False
    return None


class SdpaOutgateMultiTokenContractTests(unittest.TestCase):
    def test_shaders_compile_with_glslc_and_glslang(self):
        glslc = shutil.which("glslc")
        glslang = shutil.which("glslangValidator")
        spirv_val = shutil.which("spirv-val")
        if not glslc and not glslang:
            self.skipTest("glslc/glslangValidator not installed")

        variants = [
            ("single_ms", SINGLE_MS_SHADER, []),
            ("single_ms_outgate", SINGLE_MS_SHADER, ["-DSDPA_OUTGATE=1"]),
            ("split_ms_p2", SPLIT_P2_SHADER, []),
        ]
        with tempfile.TemporaryDirectory() as td:
            for name, shader, defs in variants:
                if glslc:
                    spv = pathlib.Path(td) / f"{name}_glslc.spv"
                    res = subprocess.run(
                        [glslc, "--target-env=vulkan1.3", *defs, str(shader), "-o", str(spv)],
                        capture_output=True,
                        text=True,
                        timeout=60,
                        check=False,
                    )
                    self.assertEqual(res.returncode, 0, f"glslc failed for {name}:\n{res.stderr}")
                    if spirv_val:
                        val = subprocess.run(
                            [spirv_val, "--target-env", "vulkan1.3", str(spv)],
                            capture_output=True,
                            text=True,
                            timeout=60,
                            check=False,
                        )
                        self.assertEqual(val.returncode, 0, f"spirv-val failed for {name}:\n{val.stderr}")
                if glslang:
                    spv = pathlib.Path(td) / f"{name}_glslang.spv"
                    res = subprocess.run(
                        [glslang, "-V", "--target-env", "vulkan1.3", *defs, str(shader), "-o", str(spv)],
                        capture_output=True,
                        text=True,
                        timeout=60,
                        check=False,
                    )
                    self.assertEqual(
                        res.returncode, 0, f"glslangValidator failed for {name}:\n{res.stderr}\n{res.stdout}"
                    )

    def test_shaders_and_host_support_multitoken_outgate_with_strided_gate(self):
        s_single = SINGLE_MS_SHADER.read_text(encoding="utf-8")
        # The gate offset expression is split by `#if SDPA_ROWS` in the
        # source; check the two preprocessed layouts instead: the legacy
        # q_row-stride form and the batched per-row gate stride form.
        legacy = _squash(_preprocess(s_single, {"SDPA_OUTGATE": 1, "SDPA_ROWS": 0}))
        self.assertIn(
            _squash("params.rhs_size + head * params.output_size + q_row * params.operation + t"),
            legacy,
        )
        rows = _squash(
            _preprocess(s_single, {"SDPA_OUTGATE": 1, "SDPA_ROWS": 1})
        )
        self.assertIn(
            _squash(
                "params.rhs_size + row * params.batch_strides[5] +"
                "head * params.output_size + q_row * params.operation + t"
            ),
            rows,
        )

        s_p2 = SPLIT_P2_SHADER.read_text(encoding="utf-8")
        self.assertIn("params.rhs_size + head * params.output_size + q_row * params.operation + t * 4u", s_p2)

        fch = FUSED_CHAIN_H.read_text(encoding="utf-8")
        self.assertIn("bool tail_token_major{false};", fch)

        fcc = FUSED_CHAIN_CPP.read_text(encoding="utf-8")
        self.assertIn("sdpa_node->shape(2) < 1 || sdpa_node->shape(2) > 8", fcc)
        self.assertIn("tail_token_major", fcc)

        prims = PRIMITIVES_CPP.read_text(encoding="utf-8")
        self.assertIn("uint32_t gate_q_stride{0u};", prims)
        self.assertIn("uint32_t out_head_stride{0u};", prims)
        self.assertIn("uint32_t out_q_stride{0u};", prims)
        self.assertIn("resolve_sdpa_outgate(true)", prims)

        tsdpa = TEST_SDPA_SPLIT.read_text(encoding="utf-8")
        self.assertIn("multi-token sdpa + inkling_gated_mul outgate fold", tsdpa)

    def test_composed_softmax_keeps_per_row_sinks_batch_major(self):
        # Batched decode (q_len == 1, batch > 1) admits (batch, heads)
        # per-row sinks via patches/mlx-fast-inkling-wave3.patch. On the
        # composed softmax fallback (Rows off or k_len beyond its limit)
        # those rows are ordered (batch, heads), so the contiguous table
        # must index directly - never the per-query (q_len, heads) transpose.
        prims = PRIMITIVES_CPP.read_text(encoding="utf-8")
        self.assertIn("q_len == 1 && sq > 1", prims)
        self.assertIn("Per-row sinks of shape (batch, heads)", prims)
        self.assertIn("sinks = &s2d;", prims)
        self.assertLess(
            prims.index("q_len == 1 && sq > 1"),
            prims.index("Per-query sinks have shape (q_len, heads)"),
        )
        wave3 = (ROOT / "patches" / "mlx-fast-inkling-wave3.patch").read_text(
            encoding="utf-8"
        )
        self.assertIn("valid_rows_sinks", wave3)

    def test_layout_classifier_and_h_eq_l_discrimination(self):
        # Inkling-2-Mini token-major (1, H=24, L=5, D=128) -> transpose(0,2,1,3) -> (1, 5, 24, 128)
        self.assertIs(
            _classify_sdpa_tail_layout((1, 24, 5, 128), [("transpose", (0, 2, 1, 3))], (1, 5, 24, 128)),
            True,
        )
        # Head-major direct (1, H=8, L=8, D=128) vs transposed (1, L=8, H=8, D=128) when H == L == 8
        self.assertIs(
            _classify_sdpa_tail_layout((1, 8, 8, 128), [], (1, 8, 8, 128)),
            False,
        )
        self.assertIs(
            _classify_sdpa_tail_layout((1, 8, 8, 128), [("transpose", (0, 2, 1, 3))], (1, 8, 8, 128)),
            True,
        )
        # Same-numel reshape altering (H, L) MUST be rejected.
        self.assertIsNone(
            _classify_sdpa_tail_layout((1, 8, 4, 128), [("reshape", (1, 4, 8, 128))], (1, 4, 8, 128))
        )
        # Swapping head and feature dim MUST be rejected.
        self.assertIsNone(
            _classify_sdpa_tail_layout((1, 128, 1, 128), [("transpose", (0, 3, 2, 1))], (1, 128, 1, 128))
        )

    def test_wiring_parity_gate_and_trace_parser(self):
        for cmd in (
            [sys.executable, str(WIRING_SCRIPT)],
            [sys.executable, str(PARITY_GATE), "check"],
        ):
            res = subprocess.run(
                cmd,
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            self.assertEqual(res.returncode, 0, f"{cmd[1]} failed:\n{res.stdout}\n{res.stderr}")

        sys.path.insert(0, str(ROOT / "scripts"))
        try:
            import mlx_provenance as mp
        finally:
            sys.path.pop(0)
        self.assertTrue(callable(getattr(mp, "installed_provenance", None)))
        self.assertTrue(callable(getattr(mp, "provenance_line", None)))

        ids = _parse_kernel_enum_ids()
        sm_og = ids["SdpaDecodeSingleMsOutgateBF16Hd128"]
        p2_id = ids["SdpaDecodeSplitMsP2BF16Hd128"]
        sample = (
            f"CASE_BEGIN:single_5\n"
            f"[rtmod] DISPATCH kernel={sm_og} gx=24 gy=5 gz=1\n"
            f"CASE_END:single_5\n"
            f"CASE_BEGIN:split_8\n"
            f"[rtmod] DISPATCH kernel={p2_id} gx=24 gy=8 gz=1\n"
            f"CASE_END:split_8\n"
        )
        parsed = _parse_case_kernels(sample)
        self.assertEqual(parsed["single_5"], [sm_og])
        with (
            mock.patch.dict(os.environ, {"MLX_EXPECTED_REV": ""}, clear=False),
            self.assertRaises(RuntimeError),
        ):
            _resolve_expected_rev("", require=True, repo_root=pathlib.Path("/nonexistent"))

def _parse_kernel_enum_ids() -> dict[str, int]:
    text = COMPUTE_H.read_text(encoding="utf-8")
    start = text.index("enum class ComputeKernel")
    body = text[text.index("{", start) + 1 : text.index("};", start)]
    ids: dict[str, int] = {}
    val = 0
    for raw in body.splitlines():
        line = raw.split("//", 1)[0].strip()
        if not line:
            continue
        for tok in line.split(","):
            tok = tok.strip()
            if not tok:
                continue
            if "=" in tok:
                name, rhs = [p.strip() for p in tok.split("=", 1)]
                val = int(rhs, 0)
            else:
                name = tok
            ids[name] = val
            val += 1
    return ids


def _parse_case_kernels(stderr_text: str) -> dict[str, list[int]]:
    per_case: dict[str, list[int]] = {}
    current: str | None = None
    for line in stderr_text.splitlines():
        if line.startswith("CASE_BEGIN:"):
            current = line.split(":", 1)[1].strip()
            per_case[current] = []
        elif line.startswith("CASE_END:"):
            current = None
        elif current is not None and "[rtmod] DISPATCH" in line:
            m = re.search(r"\bkernel=(\d+)\b", line)
            if m:
                per_case[current].append(int(m.group(1)))
    return per_case


def _resolve_expected_rev(
    explicit: str,
    *,
    require: bool = False,
    repo_root: pathlib.Path = ROOT,
) -> str:
    rev = explicit.strip() or os.environ.get("MLX_EXPECTED_REV", "").strip()
    if rev:
        return rev.lower()[:7]
    resolved = ""
    try:
        res = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "--short=7", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if res.returncode == 0:
            resolved = res.stdout.strip().lower()[:7]
    except (OSError, subprocess.SubprocessError):
        resolved = ""
    if require and not resolved:
        raise RuntimeError(
            "Could not resolve expected git revision; pass --expected-rev or MLX_EXPECTED_REV"
        )
    return resolved


_RUNTIME_CHILD = r"""
import hashlib, json, math, os, re, sys
import numpy as np
import mlx.core as mx

expected_rev = os.environ.get("MLX_EXPECTED_REV", "").strip().lower()[:7]
scripts_dir = os.environ.get("MLX_SCRIPTS_DIR", "")
if scripts_dir:
    sys.path.insert(0, scripts_dir)
    import mlx_provenance as mp
    prov = mp.installed_provenance()
    print("PROVENANCE=" + mp.provenance_line(prov), flush=True)
    if prov.get("verified") != "match":
        raise RuntimeError(f"provenance mismatch: {prov}")
    if expected_rev:
        dist_ver = str(prov.get("dist_version") or "")
        m = re.search(r"\+(?:diag\.)?([0-9a-fA-F]{7,})", dist_ver)
        got = m.group(1).lower()[:7] if m else "<missing>"
        if got != expected_rev:
            raise RuntimeError(
                f"wheel source stamp mismatch: installed={dist_ver!r} (got={got}) != expected={expected_rev}"
            )

rng = np.random.default_rng(20261210)
out = {}
# Cover SingleMs (k_len=96, L=2,5,8) AND SplitMsP2 (k_len=256, L=4,5,8),
# including Inkling-2-Mini (H=24, KVH=8), H==L==8 (head-major & token-major),
# and strided 3D Slice gate from packed [1, L, H*D + 512].
cases = [
    ("single_ink_L2", 24, 8, 2, 96, True, True),
    ("single_ink_L5", 24, 8, 5, 96, True, True),
    ("single_ink_L8", 24, 8, 8, 96, True, True),
    ("split_ink_L4",  24, 8, 4, 256, True, True),
    ("split_ink_L5",  24, 8, 5, 256, True, True),
    ("split_ink_L8",  24, 8, 8, 256, True, True),
    ("heql_tok_L8",   8,  2, 8, 256, True, True),
    ("heql_head_L8",  8,  2, 8, 256, False, False),
]
for name, h, kvh, seq_len, k_len, tok_major, strided_gate in cases:
    d = 128
    scale = 1.0 / math.sqrt(d)
    q = mx.array(rng.normal(0.0, 0.5, (1, h, seq_len, d)).astype(np.float32)).astype(mx.bfloat16)
    k = mx.array(rng.normal(0.0, 0.5, (1, kvh, k_len, d)).astype(np.float32)).astype(mx.bfloat16)
    v = mx.array(rng.normal(0.0, 0.5, (1, kvh, k_len, d)).astype(np.float32)).astype(mx.bfloat16)
    mask = mx.array(rng.normal(0.0, 0.25, (1, h, seq_len, k_len)).astype(np.float32)).astype(mx.bfloat16)
    sinks = mx.array(rng.normal(0.0, 0.3, (seq_len, h)).astype(np.float32)).astype(mx.bfloat16)
    if strided_gate:
        packed = mx.array(rng.normal(0.0, 0.6, (1, seq_len, h * d + 512)).astype(np.float32)).astype(mx.bfloat16)
        mx.eval(q, k, v, mask, sinks, packed)
    else:
        g_raw = mx.array(rng.normal(0.0, 0.6, (1, h, seq_len, d)).astype(np.float32)).astype(mx.bfloat16)
        mx.eval(q, k, v, mask, sinks, g_raw)

    print(f"CASE_BEGIN:{name}", file=sys.stderr, flush=True)
    att = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask, sinks=sinks)
    if tok_major:
        att_view = att.transpose(0, 2, 1, 3)
        gate_view = packed[:, :, 256 : 256 + h * d].reshape(1, seq_len, h, d)
    else:
        att_view = att
        gate_view = g_raw
    y = mx.fast.inkling_gated_mul(att_view, gate_view)
    mx.eval(y)
    print(f"CASE_END:{name}", file=sys.stderr, flush=True)
    arr = np.asarray(y.astype(mx.float32))
    if not np.all(np.isfinite(arr)):
        raise RuntimeError(f"Non-finite output for {name}")
    out[name] = hashlib.sha256(arr.tobytes()).hexdigest()

# Per-row (batch, heads) sinks on the composed softmax fallback: k_len=257
# is beyond the Rows/single-ms limits, so this exercises dispatch_softmax
# directly. The batched call must match running each batch row on its own.
rows_required = os.environ.get("MLX_SDPA_ROWS_SINKS_REQUIRED") == "1"


def rows_sinks_maxdiff(rq, rk, rv, rs):
    rscale = 1.0 / math.sqrt(rq.shape[-1])
    ratt = mx.fast.scaled_dot_product_attention(
        rq, rk, rv, scale=rscale, sinks=rs
    )
    rows = [
        mx.fast.scaled_dot_product_attention(
            rq[b : b + 1],
            rk[b : b + 1],
            rv[b : b + 1],
            scale=rscale,
            sinks=rs[b : b + 1],
        )
        for b in range(rq.shape[0])
    ]
    mx.eval(ratt, *rows)
    rbat = np.asarray(ratt.astype(mx.float32))
    rref = np.concatenate(
        [np.asarray(r.astype(mx.float32)) for r in rows], axis=0
    )
    if not np.all(np.isfinite(rbat)) or not np.all(np.isfinite(rref)):
        raise RuntimeError("non-finite per-row sinks output")
    return float(np.max(np.abs(rbat - rref)))


try:
    rb, rh, rk_len, rd = 2, 4, 257, 128
    rq = mx.array(
        rng.normal(0.0, 0.5, (rb, rh, 1, rd)).astype(np.float32)
    ).astype(mx.bfloat16)
    rk = mx.array(
        rng.normal(0.0, 0.5, (rb, rh, rk_len, rd)).astype(np.float32)
    ).astype(mx.bfloat16)
    rv = mx.array(
        rng.normal(0.0, 0.5, (rb, rh, rk_len, rd)).astype(np.float32)
    ).astype(mx.bfloat16)
    rs = mx.array(rng.normal(0.0, 0.3, (rb, rh)).astype(np.float32)).astype(
        mx.bfloat16
    )
    mx.eval(rq, rk, rv, rs)
    rdiff = rows_sinks_maxdiff(rq, rk, rv, rs)
    # Adversarial fixture: zero logits and V=1 collapse each (b, h) output
    # to K/(K+exp(sink)), so a batch/head sink transpose moves the result by
    # ~0.92 — far above the 0.02 gate — where random draws only reach ~4e-5.
    aq = mx.zeros((rb, rh, 1, rd), dtype=mx.bfloat16)
    ak = mx.zeros((rb, rh, rk_len, rd), dtype=mx.bfloat16)
    av = mx.ones((rb, rh, rk_len, rd), dtype=mx.bfloat16)
    asink = mx.array(
        np.array([[0.0] * rh, [8.0] * rh], dtype=np.float32)
    ).astype(mx.bfloat16)
    mx.eval(aq, ak, av, asink)
    rdiff = max(rdiff, rows_sinks_maxdiff(aq, ak, av, asink))
except Exception as exc:
    if rows_required:
        raise
    print(f"ROWS_SINKS_SKIP {exc}", flush=True)
else:
    if rdiff > 0.02:
        raise RuntimeError(
            f"per-row sinks mismatch on composed path: max|diff|={rdiff}"
        )
    print(f"ROWS_SINKS_OK max|diff|={rdiff}", flush=True)
print("JSON:" + json.dumps(out), flush=True)
"""


def run_runtime_checks(require_runtime: bool = False, expected_rev: str = "") -> None:
    try:
        import mlx.core  # noqa: F401
    except ImportError:
        if require_runtime:
            raise
        print("SKIP runtime checks: mlx unavailable")
        return

    ids = _parse_kernel_enum_ids()
    sm_og_id = ids["SdpaDecodeSingleMsOutgateBF16Hd128"]
    p2_id = ids["SdpaDecodeSplitMsP2BF16Hd128"]
    gmul_id = ids["InklingGatedMulBF16"]
    copy_gen_id = ids["CopyGeneralBF16"]
    exp_rev = _resolve_expected_rev(expected_rev, require=require_runtime)

    def _run(extra: dict[str, str]):
        env = os.environ.copy()
        env.update(extra)
        env["MLX_SDPA_ROWS_SINKS_REQUIRED"] = "1" if require_runtime else "0"
        if exp_rev:
            env["MLX_EXPECTED_REV"] = exp_rev
        env["MLX_SCRIPTS_DIR"] = str(ROOT / "scripts")
        proc = subprocess.run(
            [sys.executable, "-c", _RUNTIME_CHILD],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if proc.returncode != 0:
            raise AssertionError(
                f"GPU child failed rc={proc.returncode} env={extra}\n"
                f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        payload = None
        for line in proc.stdout.splitlines():
            if line.startswith("PROVENANCE="):
                print(line, flush=True)
            elif line.startswith("JSON:"):
                payload = json.loads(line[5:])
        if payload is None:
            raise AssertionError(f"Missing JSON:\n{proc.stdout}\n{proc.stderr}")
        return payload, _parse_case_kernels(proc.stderr), proc.stderr

    fused, fused_k, fused_err = _run(
        {"MLX_OMARCHY_SDPA_OUTGATE": "1", "MLX_OMARCHY_TRACE_DISPATCH": "1"}
    )
    unfused, unfused_k, unfused_err = _run(
        {"MLX_OMARCHY_SDPA_OUTGATE": "0", "MLX_OMARCHY_TRACE_DISPATCH": "1"}
    )
    assert fused == unfused, f"Fused vs unfused SDPA outgate mismatch:\n{fused}\nvs\n{unfused}"
    for name in fused:
        fk = fused_k.get(name, [])
        uk = unfused_k.get(name, [])
        assert gmul_id not in fk, f"{name}: unexpected InklingGatedMul in fused trace: {fk}\n{fused_err}"
        assert copy_gen_id not in fk, f"{name}: unexpected CopyGeneralBF16 in fused trace: {fk}\n{fused_err}"
        assert gmul_id in uk, f"{name}: missing InklingGatedMul in unfused trace: {uk}\n{unfused_err}"
        if name.startswith("single_"):
            assert fk == [sm_og_id], f"{name}: expected [{sm_og_id}], got {fk}\n{fused_err}"
        else:
            assert p2_id in fk and len(fk) == 2, f"{name}: expected 2-disp SplitMs P1+P2({p2_id}), got {fk}\n{fused_err}"
    print(
        f"PASS 0-ULP multi-token SDPA outgate parity ({len(fused)} cases, "
        f"SingleMsOutgate={sm_og_id}, SplitMsP2={p2_id}, eliminated GatedMul={gmul_id} & CopyGeneral={copy_gen_id})"
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-runtime", action="store_true")
    parser.add_argument("--expected-rev", default="")
    args, _ = parser.parse_known_args()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(
        SdpaOutgateMultiTokenContractTests
    )
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        return 1
    if args.require_runtime:
        run_runtime_checks(require_runtime=True, expected_rev=args.expected_rev)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
