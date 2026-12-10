# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Regression and GPU parity tests for Wave 8D 2-pass zero-logits-write
4-bit/group-64 affine quantized GEMV + top-1 argmax (mx.fast.qmm_q4_top1).

Offline tests validate shader/enum/CMake/dispatch/capsim contracts, mlx-lm
untied lm_head routing (Inkling-2-Mini softcap + unpadded_vocab_size), and
compute-kernel wiring with zero MLX runtime dependency.

Run with --require-runtime on a Vulkan GPU host to verify exact token identity
against full quantized_matmul + softcap + unpadded slice + argmax across the
GEMV route (the composed head GEMV, then a top-1 pass over its logits), the
S16 (512-lane) and S8 (256-lane) paths, tie-breaking, unpadded cutoff, softcap
saturation, fallback toggle, and an independent float64 NumPy reference (all
GPU work runs in timeout-bounded subprocesses).
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import pathlib
import subprocess
import sys
import types
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
OMARCHY_DIR = ROOT / "overlay" / "mlx" / "backend" / "omarchy"
SHADERS_DIR = OMARCHY_DIR / "shaders"
PATCH_PATHS = (
    ROOT / "patches" / "mlx-lm-greedy-prune.patch",
    ROOT / "patches" / "mlx-lm-0.32" / "mlx-lm-greedy-prune.patch",
)


def _extract_greedy_head_source(patch_path: pathlib.Path) -> str:
    lines = patch_path.read_text(encoding="utf-8").splitlines()
    start = lines.index("+def _greedy_head(model):")
    collected = []
    for line in lines[start:]:
        if not line.startswith("+"):
            break
        collected.append(line[1:])
    src = "\n".join(collected).rstrip() + "\n"
    ast.parse(src)
    return src


class Wave8DQmmQ4Top1ContractTests(unittest.TestCase):
    def test_shaders_and_wiring_present(self):
        p1 = (SHADERS_DIR / "qmm_vec_q4_top1.comp").read_text(encoding="utf-8")
        p2 = (SHADERS_DIR / "qmm_vec_q4_top1_merge.comp").read_text(encoding="utf-8")
        self.assertIn("SLOTS_PER_GROUP", p1)
        self.assertIn("challenger_wins", p1)
        self.assertIn("bf16_store", p1)
        self.assertIn("tanh(", p1)
        self.assertIn("(params.matrix_m & 7u) == 0u", p1)
        self.assertIn("for (uint w = lane_in_slot; w < words_per_row; w += LANES)", p1)
        self.assertIn("challenger_wins", p2)
        self.assertNotIn("subgroup", p2)

        cmake = (OMARCHY_DIR / "CMakeLists.txt").read_text(encoding="utf-8")
        self.assertIn("omarchy_shader(qmm_vec_q4_top1_s8_bf16 ", cmake)
        self.assertIn("omarchy_shader(qmm_vec_q4_top1_s16_bf16 ", cmake)
        self.assertIn("omarchy_shader(qmm_vec_q4_top1_merge ", cmake)

        compute_h = (OMARCHY_DIR / "compute.h").read_text(encoding="utf-8")
        self.assertIn("QmmVecQ4Top1S8BF16,", compute_h)
        self.assertIn("QmmVecQ4Top1S16BF16,", compute_h)
        self.assertIn("QmmVecQ4Top1Merge,", compute_h)

        compute_cpp = (OMARCHY_DIR / "compute.cpp").read_text(encoding="utf-8")
        self.assertGreaterEqual(
            compute_cpp.count("case ComputeKernel::QmmVecQ4Top1S8BF16:"), 2
        )
        self.assertGreaterEqual(
            compute_cpp.count("case ComputeKernel::QmmVecQ4Top1S16BF16:"), 2
        )
        # Merge does not use subgroup ops, so only shader_bytes should reference it.
        self.assertEqual(
            compute_cpp.count("case ComputeKernel::QmmVecQ4Top1Merge:"), 1
        )

        prims = (OMARCHY_DIR / "primitives.cpp").read_text(encoding="utf-8")
        self.assertIn("bool QmmQ4Top1::use_fallback(", prims)
        self.assertIn("void QmmQ4Top1::eval_gpu(", prims)
        self.assertIn("(x_in.offset() & 15u) != 0u", prims)
        self.assertIn("(w_in.offset() & 7u) != 0u", prims)
        self.assertIn("MLX_OMARCHY_Q4_TOP1", prims)
        self.assertIn("QmmVecQ4Top1S16BF16", prims)
        self.assertIn("QmmVecQ4Top1S8BF16", prims)
        self.assertIn("QmmVecQ4Top1Merge", prims)

        prep = (ROOT / "scripts" / "prepare-mlx.sh").read_text(encoding="utf-8")
        self.assertIn("mlx-fast-qmm-q4-top1.patch", prep)

        bench = (ROOT / "scripts" / "bench_decode.py").read_text(encoding="utf-8")
        self.assertIn("sampler = None if args.temp == 0.0", bench)

    def test_wiring_script_passes(self):
        proc = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "check_compute_kernel_wiring.py")],
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(proc.returncode, 0, f"{proc.stdout}\n{proc.stderr}")

    def test_untied_inkling_greedy_head_routing(self):
        class FakeQLinear:
            def __init__(self, has_bias=False):
                self.bits = 4
                self.group_size = 64
                self.mode = "affine"
                self.weight = types.SimpleNamespace(shape=(201024, 288))
                self.scales = object()
                self.biases = object()
                self._keys = {"weight", "scales", "biases"}
                if has_bias:
                    self._keys.add("bias")

            def __contains__(self, key):
                return key in self._keys

            def __call__(self, x):
                return x

        calls = []

        class FakeFast:
            @staticmethod
            def qmm_q4_top1(x, w, sc, bi, *, group_size, bits, unpadded_n, softcap):
                calls.append((group_size, bits, unpadded_n, softcap))
                return "tok"

            @staticmethod
            def greedy_quantized_argmax(*_a, **_kw):
                raise AssertionError("tied path must not run for untied lm_head")

        class FakeMx:
            fast = FakeFast()
            float32 = "f32"

            @staticmethod
            def device_info():
                return {"device_name": "Apple M1 (G13G B1)"}

            @staticmethod
            def tanh(x):
                return x

            @staticmethod
            def logsumexp(x, keepdims=True):
                return x

        class FakeInklingModel:
            def __init__(self, sharding_group=None, has_bias=False, softcap=30.0):
                self.lm_head = FakeQLinear(has_bias=has_bias)
                self.sharding_group = sharding_group
                self.model = types.SimpleNamespace(language_model="lm_body")
                self.args = types.SimpleNamespace(
                    text=types.SimpleNamespace(
                        final_logit_softcapping=softcap,
                        unpadded_vocab_size=200058,
                    )
                )

        prev = os.environ.get("MLX_OMARCHY_NO_GREEDY_PRUNE")
        try:
            for patch_path in PATCH_PATHS:
                src = _extract_greedy_head_source(patch_path)
                ns = {
                    "mx": FakeMx(),
                    "nn": types.SimpleNamespace(
                        QuantizedEmbedding=type("E", (), {}),
                        QuantizedLinear=FakeQLinear,
                    ),
                }
                exec(src, ns)
                os.environ.pop("MLX_OMARCHY_NO_GREEDY_PRUNE", None)
                head = ns["_greedy_head"](FakeInklingModel())
                self.assertIsNotNone(head, f"{patch_path.name} skipped untied head")
                self.assertEqual(head.body, "lm_body")
                self.assertTrue(callable(head.token))
                self.assertTrue(callable(head.logits))
                calls.clear()
                self.assertEqual(head.token("h"), "tok")
                self.assertEqual(calls, [(64, 4, 200058, 30.0)])
                calls.clear()
                # Exercise call into mx.fast.qmm_q4_top1 (ignore fake logits tail)
                try:
                    head(types.SimpleNamespace(astype=lambda _dt: types.SimpleNamespace()))
                except Exception:
                    pass
                self.assertEqual(calls, [(64, 4, 200058, 30.0)])

                # Guard rails: sharded, biased, non-softcapped bf16, or opt-out must return None
                self.assertIsNone(ns["_greedy_head"](FakeInklingModel(sharding_group="g")))
                self.assertIsNone(ns["_greedy_head"](FakeInklingModel(has_bias=True)))
                self.assertIsNone(ns["_greedy_head"](FakeInklingModel(softcap=0.0)))
                os.environ["MLX_OMARCHY_NO_GREEDY_PRUNE"] = "1"
                self.assertIsNone(ns["_greedy_head"](FakeInklingModel()))
        finally:
            if prev is None:
                os.environ.pop("MLX_OMARCHY_NO_GREEDY_PRUNE", None)
            else:
                os.environ["MLX_OMARCHY_NO_GREEDY_PRUNE"] = prev


def _run_gpu_child(
    env_extra: dict[str, str], script: str, timeout_s: int = 120
) -> dict:
    env = os.environ.copy()
    env.update(env_extra)
    try:
        proc = subprocess.run(
            [sys.executable, "-c", script],
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired as exc:
        raise AssertionError(
            f"GPU child timed out after {timeout_s}s with env={env_extra}"
        ) from exc
    if proc.returncode != 0:
        raise AssertionError(
            f"GPU child failed rc={proc.returncode} env={env_extra}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    for line in proc.stdout.splitlines():
        if line.startswith("JSON:"):
            return json.loads(line[5:])
    raise AssertionError(
        f"Missing JSON line from GPU child:\n{proc.stdout}\n{proc.stderr}"
    )


def run_runtime_checks(require_runtime: bool = False) -> None:
    try:
        import mlx.core  # noqa: F401
    except ImportError:
        if require_runtime:
            raise
        print("SKIP runtime checks: mlx unavailable")
        return

    sys.path.insert(0, str(ROOT / "scripts"))
    from mlx_provenance import installed_provenance, provenance_line

    prov = installed_provenance()
    print(provenance_line(prov))
    if require_runtime and prov.get("verified") != "match":
        raise AssertionError(f"Provenance mismatch: {prov}")

    cases = [
        ("inkling_full_sc30", 1, 201024, 2304, 200058, 30.0),
        ("inkling_full_raw", 1, 201024, 2304, 200058, 0.0),
        ("unaligned_129", 1, 129, 2304, 0, 0.0),
        ("unaligned_4097_cut", 1, 4097, 2048, 4050, 30.0),
        ("wide_8193_k4096", 1, 8193, 4096, 8000, 30.0),
        ("batch4_sc30", 4, 5000, 2304, 4900, 30.0),
        ("batch2_raw", 2, 1024, 512, 0, 0.0),
    ]

    parity_script = f"""
import json, numpy as np, mlx.core as mx
cases = {cases!r}
out = {{}}
for name, B, N, K, unpadded_n, softcap in cases:
    rng = np.random.default_rng(300 + sum(ord(c) for c in name))
    # Use packed uint32 + bf16 scales/biases for fast large-N setup
    wq = mx.array(rng.integers(0, 2**32, size=(N, K // 8), dtype=np.uint32))
    sc = mx.array(rng.uniform(0.01, 0.08, size=(N, K // 64)).astype(np.float32)).astype(mx.bfloat16)
    bi = mx.array(rng.uniform(-0.2, 0.2, size=(N, K // 64)).astype(np.float32)).astype(mx.bfloat16)
    x = mx.array(rng.standard_normal((B, K)).astype(np.float32)).astype(mx.bfloat16)
    mx.eval(wq, sc, bi, x)

    tok_fast = mx.fast.qmm_q4_top1(
        x, wq, sc, bi, group_size=64, bits=4, unpadded_n=unpadded_n, softcap=softcap
    )
    logits = mx.quantized_matmul(x, wq, sc, bi, transpose=True, group_size=64, bits=4, mode="affine")
    if softcap > 0.0:
        logits = mx.tanh(logits.astype(mx.float32) / softcap) * softcap
    if 0 < unpadded_n < N:
        logits = logits[..., :unpadded_n]
    ref_in = (logits - mx.logsumexp(logits, keepdims=True)) if softcap > 0.0 else logits
    tok_ref = mx.argmax(ref_in, axis=-1)
    mx.eval(tok_fast, tok_ref)
    out[name] = {{
        "fast": np.array(tok_fast).tolist(),
        "ref": np.array(tok_ref).tolist(),
    }}

# Edge cases: tie-breaking (lowest index wins), unpadded cutoff, softcap saturation
K_e = 128
N_e = 512
w_np = np.zeros((N_e, K_e), dtype=np.float32)
w_np[7, :] = 1.0
w_np[300, :] = 1.0  # exact tie with 7 -> must pick 7
w_np[505, :] = 5.0  # past unpadded_n=500 -> must be ignored
wq_e, sc_e, bi_e = mx.quantize(mx.array(w_np).astype(mx.bfloat16), group_size=64, bits=4, mode="affine")
x_e = mx.ones((1, K_e), dtype=mx.bfloat16)
mx.eval(wq_e, sc_e, bi_e, x_e)
tok_tie = mx.fast.qmm_q4_top1(x_e, wq_e, sc_e, bi_e, group_size=64, bits=4, unpadded_n=500, softcap=30.0)
tok_full = mx.fast.qmm_q4_top1(x_e, wq_e, sc_e, bi_e, group_size=64, bits=4, unpadded_n=0, softcap=30.0)
# Saturation tie: rows 19 and 400 both produce logit >> 270 -> tanh saturates to 30.0 -> lowest idx 19 wins
w_sat = np.zeros((N_e, K_e), dtype=np.float32)
w_sat[19, :] = 4.0
w_sat[400, :] = 6.0
wq_s, sc_s, bi_s = mx.quantize(mx.array(w_sat).astype(mx.bfloat16), group_size=64, bits=4, mode="affine")
x_s = mx.full((1, K_e), 2.0, dtype=mx.bfloat16)
mx.eval(wq_s, sc_s, bi_s, x_s)
tok_sat = mx.fast.qmm_q4_top1(x_s, wq_s, sc_s, bi_s, group_size=64, bits=4, unpadded_n=0, softcap=30.0)
logits_s = mx.tanh(mx.quantized_matmul(x_s, wq_s, sc_s, bi_s, transpose=True, group_size=64, bits=4, mode="affine").astype(mx.float32) / 30.0) * 30.0
tok_sat_ref = mx.argmax(logits_s, axis=-1)
mx.eval(tok_tie, tok_full, tok_sat, tok_sat_ref)
out["_edges"] = {{
    "tie_cut": int(tok_tie[0]),
    "full_505": int(tok_full[0]),
    "sat": int(tok_sat[0]),
    "sat_ref": int(tok_sat_ref[0]),
}}
print("JSON:" + json.dumps(out))
"""

    arms = [
        ("default", {}),
        ("GEMV-forced", {"MLX_OMARCHY_Q4_TOP1_GEMV": "1"}),
        ("S16-forced", {"MLX_OMARCHY_Q4_TOP1_GEMV": "0"}),
        ("S8-forced", {"MLX_OMARCHY_Q4_TOP1_GEMV": "0", "MLX_OMARCHY_Q4_TOP1_S8": "1"}),
        ("fallback", {"MLX_OMARCHY_Q4_TOP1": "0"}),
    ]
    for label, env_extra in arms:
        res = _run_gpu_child(env_extra, parity_script)
        for name, *_ in cases:
            if res[name]["fast"] != res[name]["ref"]:
                raise AssertionError(
                    f"{label} {name}: fast={res[name]['fast']} != ref={res[name]['ref']}"
                )
        edges = res["_edges"]
        if edges["tie_cut"] != 7 or edges["full_505"] != 505:
            raise AssertionError(f"{label} edge tie/cut mismatch: {edges}")
        if edges["sat"] != edges["sat_ref"]:
            raise AssertionError(f"{label} saturation tie mismatch: {edges}")
        print(f"PASS {label}: {len(cases)}/{len(cases)} shapes + tie/cut/saturation bit-exact")

    # 0-ULP exact logit bracket probe across K % 512 != 0 (K=2304, K=128) and
    # both N % 8 == 0 (2-word pair loop) and N % 8 != 0 (single-word else loop),
    # with N >= 4096 shapes for the S16 build.
    # For each random row, we read baseline quantized_matmul's exact bf16 logit L0
    # and run two tie-bracket probes against an exact zero-weight probe row whose
    # logit is bit-exact L0 (x[0]=1, x[1:64]=0, bias_probe[0]=L0):
    #   Probe A (random at idx 0, probe at idx 1) must pick 0 -> top1 >= L0
    #   Probe B (probe at idx 0, random at idx 1) must pick 0 -> top1 <= L0
    # Passing both proves 0-ULP bit-for-bit bf16 logit identity vs QuantizedMatmul.
    bracket_script = r"""
import json, numpy as np, mlx.core as mx
shapes = [
    ("k2304_n256_mod8_0", 256, 2304),
    ("k2304_n77_mod8_5", 77, 2304),
    ("k128_n128_mod8_0", 128, 128),
    ("k128_n13_mod8_5", 13, 128),
    ("k2304_n4096_mod8_0", 4096, 2304),
    ("k2304_n4101_mod8_5", 4101, 2304),
]
results = {}
for name, N, K in shapes:
    g = K // 64
    checked = 0
    for seed in range(8):
        rng = np.random.default_rng(1000 + seed * 31 + N * 7 + K)
        wq_np = rng.integers(0, 2**32, size=(N, K // 8), dtype=np.uint32)
        sc_np = rng.uniform(0.01, 0.05, size=(N, g)).astype(np.float32)
        bi_np = rng.uniform(-0.15, 0.15, size=(N, g)).astype(np.float32)
        x_np = rng.standard_normal((1, K)).astype(np.float32)
        x_np[0, 0] = 1.0
        x_np[0, 1:64] = 0.0

        # Push rows 2..N-1 far negative so only rows 0 and 1 compete.
        wq_np[2:, :] = 0
        sc_np[2:, :] = 0.0
        bi_np[2:, :] = 0.0
        bi_np[2:, 0] = -1000.0

        # Compute exact baseline QuantizedMatmul bf16 logit for row 0.
        wq_ref = mx.array(wq_np)
        sc_ref = mx.array(sc_np).astype(mx.bfloat16)
        bi_ref = mx.array(bi_np).astype(mx.bfloat16)
        x = mx.array(x_np).astype(mx.bfloat16)
        y_ref = mx.quantized_matmul(
            x, wq_ref, sc_ref, bi_ref, transpose=True, group_size=64, bits=4, mode="affine"
        )
        mx.eval(y_ref)
        L0 = float(y_ref[0, 0].astype(mx.float32).item())

        # Probe A: row 0 = random, row 1 = exact-L0 probe -> tie breaks to 0 iff top1 >= L0
        wq_a = wq_np.copy(); sc_a = sc_np.copy(); bi_a = bi_np.copy()
        wq_a[1, :] = 0; sc_a[1, :] = 0.0; bi_a[1, :] = 0.0; bi_a[1, 0] = L0
        # Probe B: row 0 = exact-L0 probe, row 1 = random -> tie breaks to 0 iff top1 <= L0
        wq_b = wq_np.copy(); sc_b = sc_np.copy(); bi_b = bi_np.copy()
        wq_b[1, :] = wq_np[0, :]; sc_b[1, :] = sc_np[0, :]; bi_b[1, :] = bi_np[0, :]
        wq_b[0, :] = 0; sc_b[0, :] = 0.0; bi_b[0, :] = 0.0; bi_b[0, 0] = L0

        for softcap in (0.0, 30.0):
            ta = mx.fast.qmm_q4_top1(
                x, mx.array(wq_a), mx.array(sc_a).astype(mx.bfloat16), mx.array(bi_a).astype(mx.bfloat16),
                group_size=64, bits=4, unpadded_n=0, softcap=softcap,
            )
            tb = mx.fast.qmm_q4_top1(
                x, mx.array(wq_b), mx.array(sc_b).astype(mx.bfloat16), mx.array(bi_b).astype(mx.bfloat16),
                group_size=64, bits=4, unpadded_n=0, softcap=softcap,
            )
            mx.eval(ta, tb)
            if int(ta[0]) != 0 or int(tb[0]) != 0:
                raise AssertionError(
                    f"0-ULP bracket mismatch on {name} seed={seed} softcap={softcap} L0={L0}: "
                    f"probeA={int(ta[0])} probeB={int(tb[0])}"
                )
        checked += 1
    results[name] = checked
print("JSON:" + json.dumps(results))
"""
    for label, env_extra in arms:
        br = _run_gpu_child(env_extra, bracket_script)
        print(f"PASS {label} 0-ULP exact logit bracket: {br}")

    # Independent float64 NumPy reference
    f64_script = r"""
import json, numpy as np, mlx.core as mx
rng = np.random.default_rng(777)
N, K = 256, 256
w_f = rng.standard_normal((N, K)).astype(np.float32)
wq, sc, bi = mx.quantize(mx.array(w_f).astype(mx.bfloat16), group_size=64, bits=4, mode="affine")
x = mx.array(rng.standard_normal((1, K)).astype(np.float32)).astype(mx.bfloat16)
mx.eval(wq, sc, bi, x)
tok = mx.fast.qmm_q4_top1(x, wq, sc, bi, group_size=64, bits=4, unpadded_n=240, softcap=30.0)
mx.eval(tok)
print("JSON:" + json.dumps({
    "wq": np.array(wq).tolist(),
    "sc": np.array(sc.astype(mx.float32)).tolist(),
    "bi": np.array(bi.astype(mx.float32)).tolist(),
    "x": np.array(x.astype(mx.float32)).tolist(),
    "tok": int(tok[0]),
}))
"""
    d = _run_gpu_child({}, f64_script)
    wq_u = np.asarray(d["wq"], dtype=np.uint32)
    nibs = np.stack([(wq_u >> (4 * i)) & 0xF for i in range(8)], axis=-1).reshape(256, 4, 64).astype(np.float64)
    sc_f64 = np.asarray(d["sc"], dtype=np.float64)[..., None]
    bi_f64 = np.asarray(d["bi"], dtype=np.float64)[..., None]
    w_deq = (nibs * sc_f64 + bi_f64).reshape(256, 256)
    x_f64 = np.asarray(d["x"], dtype=np.float64)[0]
    logits_f64 = np.tanh((w_deq[:240] @ x_f64) / 30.0) * 30.0
    ref_tok = int(np.argmax(logits_f64))
    if d["tok"] != ref_tok:
        raise AssertionError(f"float64 ref mismatch: gpu={d['tok']} != ref={ref_tok}")
    print(f"PASS float64 NumPy reference token match (tok={d['tok']})")

    # 2x4 geometry with R2S32 and R2S16 off picks an 8-column head GEMV, so
    # N = 600000 would need 75000 workgroups along X. The call must keep the
    # fused route; the answer is row 599000, past the 524280 rows that 65535
    # such workgroups cover.
    grid_script = r"""
import json, numpy as np, mlx.core as mx
N, K = 600000, 64
rng = np.random.default_rng(2083)
wq_np = rng.integers(0, 2**32, size=(N, K // 8), dtype=np.uint32)
sc_np = rng.uniform(0.01, 0.05, size=(N, 1)).astype(np.float32)
bi_np = rng.uniform(-0.15, 0.15, size=(N, 1)).astype(np.float32)
wq_np[599000, :] = 0xFFFFFFFF
sc_np[599000, 0] = 1.0
bi_np[599000, 0] = 0.0
x = mx.ones((1, K), dtype=mx.bfloat16)
wq = mx.array(wq_np)
sc = mx.array(sc_np).astype(mx.bfloat16)
bi = mx.array(bi_np).astype(mx.bfloat16)
mx.eval(wq, sc, bi, x)
out = {}
for softcap in (0.0, 30.0):
    tok = mx.fast.qmm_q4_top1(x, wq, sc, bi, group_size=64, bits=4, unpadded_n=0, softcap=softcap)
    mx.eval(tok)
    out[str(softcap)] = int(tok[0])
print("JSON:" + json.dumps(out))
"""
    g = _run_gpu_child(
        {
            "MLX_OMARCHY_Q4_TOP1_GEMV": "1",
            "MLX_OMARCHY_QMM_GEOM": "2x4",
            "MLX_OMARCHY_LM_R2S32": "0",
            "MLX_OMARCHY_LM_R2S16": "0",
        },
        grid_script,
    )
    if g != {"0.0": 599000, "30.0": 599000}:
        raise AssertionError(f"GEMV grid past the X limit: tokens {g} != 599000")
    print(f"PASS GEMV grid past the X limit keeps the fused route: {g}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--require-runtime", action="store_true")
    args = ap.parse_args()

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(
        Wave8DQmmQ4Top1ContractTests
    )
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    if not res.wasSuccessful():
        return 1
    run_runtime_checks(require_runtime=args.require_runtime)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
