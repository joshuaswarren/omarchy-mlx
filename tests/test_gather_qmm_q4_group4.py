# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Regression and GPU parity tests for grouped duplicate-expert affine Q4
GatherQmm (GatherQmmExpertGroup4 + GatherQmmQ4W2Group4{BF16,F16}).

Offline tests validate shader/enum/CMake/dispatch/capsim contracts with zero
MLX runtime dependency.

Run with --require-runtime on a Vulkan GPU host to verify 0-ULP bit-exact
parity: opt-in GatherQmmQ4W2Group4{BF16,F16} (GROUP4=1) vs GatherQmmQ4W2R4S8{BF16,F16} (GROUP4=0)
across bf16/f16, group sizes 32/64/128, overlapping/unique/all-same/cnt>4-split
patterns, unaligned N, and the >128-row index_count fallback boundary.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import subprocess
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
OMARCHY_DIR = ROOT / "overlay" / "mlx" / "backend" / "omarchy"
SHADERS_DIR = OMARCHY_DIR / "shaders"


def _kernel_ids() -> dict[str, int]:
    text = (OMARCHY_DIR / "compute.h").read_text(encoding="utf-8")
    m = re.search(
        r"enum\s+class\s+ComputeKernel\s*:\s*uint16_t\s*\{(.*?)\};", text, re.DOTALL
    )
    assert m is not None
    ids: dict[str, int] = {}
    idx = 0
    for raw in m.group(1).splitlines():
        tok = raw.split("//", 1)[0].strip().rstrip(",").strip()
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


class Q4Group4ContractTests(unittest.TestCase):
    def test_shaders_and_wiring_present(self):
        p2 = (SHADERS_DIR / "gather_qmm_q4_w2_group4.comp").read_text(encoding="utf-8")
        self.assertIn("RUN_Q4_SINGLE()", p2)
        self.assertIn("RUN_Q4_GROUPED(4u)", p2)
        self.assertIn("Q4_QUAD_ACC", p2)
        self.assertIn("USE_FP16", p2)

        cmake = (OMARCHY_DIR / "CMakeLists.txt").read_text(encoding="utf-8")
        self.assertIn("omarchy_shader(gather_qmm_q4_w2_group4_bf16 ", cmake)
        self.assertIn("omarchy_shader(gather_qmm_q4_w2_group4_f16 ", cmake)

        compute_h = (OMARCHY_DIR / "compute.h").read_text(encoding="utf-8")
        self.assertIn("GatherQmmQ4W2Group4BF16,", compute_h)
        self.assertIn("GatherQmmQ4W2Group4F16,", compute_h)

        compute_cpp = (OMARCHY_DIR / "compute.cpp").read_text(encoding="utf-8")
        self.assertIn('#include "gather_qmm_q4_w2_group4_bf16.h"', compute_cpp)
        self.assertIn('#include "gather_qmm_q4_w2_group4_f16.h"', compute_cpp)
        self.assertIn("case ComputeKernel::GatherQmmQ4W2Group4BF16:", compute_cpp)
        self.assertIn("case ComputeKernel::GatherQmmQ4W2Group4F16:", compute_cpp)

        prims = (OMARCHY_DIR / "primitives.cpp").read_text(encoding="utf-8")
        self.assertIn("MLX_OMARCHY_GATHER_QMM_Q4_GROUP4", prims)
        self.assertIn("GatherQmmQ4W2Group4BF16", prims)
        self.assertIn("GatherQmmQ4W2Group4F16", prims)
        self.assertIn("kQ4Group4SharedBytes", prims)


def _run_gpu_child(env_extra: dict[str, str], script: str, timeout_s: int = 120) -> dict:
    env = os.environ.copy()
    env.update(env_extra)
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"GPU child failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return json.loads(proc.stdout.strip().splitlines()[-1])


_GPU_PARITY_SCRIPT = r"""
import hashlib, json, sys, numpy as np, mlx.core as mx

def make_rhs(pattern, idx_n, experts):
    if pattern == "allsame":
        return mx.zeros((idx_n,), dtype=mx.uint32)
    if pattern == "unique":
        return mx.arange(idx_n, dtype=mx.uint32) % experts
    if pattern == "cnt_mix":
        # Explicit mix of cnt=1, cnt=2, cnt=3, cnt=4, cnt=5 (4+1 split), cnt=7 (4+3 split)
        seq = ([0] * 1 + [1] * 2 + [2] * 3 + [3] * 4 + [4] * 5 + [5] * 7)
        while len(seq) < idx_n:
            seq.append((len(seq) * 7) % min(experts, 16))
        return mx.array(seq[:idx_n], dtype=mx.uint32)
    pool = min(experts, 12)
    return mx.random.randint(0, pool, (idx_n,)).astype(mx.uint32)

def run_cases():
    results = {}
    cases = [
        # (name, dtype, gs, idx_n, topk, experts, k, n, pattern, expect_group4)
        ("bf16_g64_m64_k2048_cnt_mix", mx.bfloat16, 64, 64, 8, 256, 2048, 512, "cnt_mix", True),
        ("bf16_g64_m128_k2048_overlap", mx.bfloat16, 64, 128, 8, 256, 2048, 512, "overlap", True),
        ("bf16_g64_m64_k1024_allsame", mx.bfloat16, 64, 64, 4, 32, 1024, 512, "allsame", True),
        ("bf16_g64_m96_k1024_unique", mx.bfloat16, 64, 96, 4, 128, 1024, 256, "unique", True),
        ("f16_g64_m128_k2048_overlap", mx.float16, 64, 128, 8, 64, 2048, 512, "overlap", True),
        ("bf16_g32_m64_k1024_unaligned_n", mx.bfloat16, 32, 64, 4, 32, 1024, 333, "cnt_mix", True),
        ("f16_g32_m64_k1024_overlap", mx.float16, 32, 64, 4, 32, 1024, 256, "overlap", True),
        ("bf16_g128_m96_k1024_cnt_mix", mx.bfloat16, 128, 96, 4, 32, 1024, 256, "cnt_mix", True),
        ("f16_g128_m96_k1024_overlap", mx.float16, 128, 96, 4, 32, 1024, 256, "overlap", True),
        # Fallback boundaries: idx < 64, idx > 128, k < 1024, and g64 unaligned N (n % 8 != 0)
        ("bf16_g64_m32_k2048_fallback", mx.bfloat16, 64, 32, 8, 64, 2048, 512, "overlap", False),
        ("bf16_g64_m160_k1024_fallback", mx.bfloat16, 64, 160, 8, 64, 1024, 512, "overlap", False),
        ("bf16_g64_m64_k512_fallback", mx.bfloat16, 64, 64, 8, 64, 512, 2048, "overlap", False),
        ("bf16_g64_m64_k1024_n333_fallback", mx.bfloat16, 64, 64, 4, 32, 1024, 333, "overlap", False),
    ]
    for name, dtype, gs, idx_n, topk, experts, k, n, pattern, expect_g4 in cases:
        mx.random.seed(1000 + len(results))
        m_tok = max(1, idx_n // topk)
        x = (mx.random.normal((m_tok, 1, 1, k)) * 0.5).astype(dtype)
        w_f = (mx.random.normal((experts, n, k)) * 0.05).astype(dtype)
        qw, qs, qb = mx.quantize(w_f, group_size=gs, bits=4)
        lhs = mx.array([i // topk for i in range(idx_n)], dtype=mx.uint32)
        rhs = make_rhs(pattern, idx_n, experts)
        mx.eval(x, qw, qs, qb, lhs, rhs)
        sys.stderr.write(f"CASE_BEGIN {name}\n")
        sys.stderr.flush()
        out = mx.gather_qmm(
            x, qw, qs, qb, lhs_indices=lhs, rhs_indices=rhs,
            transpose=True, group_size=gs, bits=4,
        )
        mx.eval(out)
        sys.stderr.write(f"CASE_END {name}\n")
        sys.stderr.flush()
        raw = np.array(out.view(mx.uint16), copy=False).tobytes().hex()
        results[name] = {
            "shape": list(out.shape),
            "dtype": "f16" if dtype == mx.float16 else "bf16",
            "expect_group4": expect_g4,
            "sha256": hashlib.sha256(raw.encode()).hexdigest(),
        }
    print(json.dumps(results))

run_cases()
"""


def _run_gpu_child_with_trace(
    env_extra: dict[str, str | None], script: str, timeout_s: int = 120
) -> tuple[dict, dict[str, str]]:
    env = os.environ.copy()
    for key, val in env_extra.items():
        if val is None:
            env.pop(key, None)
        else:
            env[key] = val
    env["MLX_OMARCHY_TRACE_DISPATCH"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"GPU child failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    data = json.loads(proc.stdout.strip().splitlines()[-1])
    traces: dict[str, str] = {}
    cur = None
    buf: list[str] = []
    for line in proc.stderr.splitlines():
        if line.startswith("CASE_BEGIN "):
            cur = line.split(" ", 1)[1].strip()
            buf = []
        elif line.startswith("CASE_END ") and cur is not None:
            traces[cur] = "\n".join(buf)
            cur = None
        elif cur is not None:
            buf.append(line)
    return data, traces


class Q4Group4GpuParityTests(unittest.TestCase):
    require_runtime = False

    def test_gpu_bit_exact_parity_and_per_case_dispatch(self):
        if not self.require_runtime:
            self.skipTest("pass --require-runtime on a Vulkan GPU host")
        ids = _kernel_ids()
        base, base_traces = _run_gpu_child_with_trace(
            {"MLX_OMARCHY_GATHER_QMM_Q4_GROUP4": "0"}, _GPU_PARITY_SCRIPT
        )
        cand, cand_traces = _run_gpu_child_with_trace(
            {"MLX_OMARCHY_GATHER_QMM_Q4_GROUP4": "1"}, _GPU_PARITY_SCRIPT
        )
        self.assertEqual(set(base.keys()), set(cand.keys()))
        g4_pass1 = f"DISPATCH kernel={ids['GatherQmmExpertGroup4']} "
        g4_bf16 = f"DISPATCH kernel={ids['GatherQmmQ4W2Group4BF16']} "
        g4_f16 = f"DISPATCH kernel={ids['GatherQmmQ4W2Group4F16']} "
        for name, info in cand.items():
            self.assertEqual(base[name]["shape"], info["shape"], msg=name)
            self.assertEqual(
                base[name]["sha256"],
                info["sha256"],
                msg=f"{name}: 0-ULP mismatch base={base[name]} cand={info}",
            )
            # Baseline (GROUP4=0) must never dispatch Group4 kernels.
            self.assertNotIn(g4_bf16, base_traces[name], msg=f"{name} base unexpectedly ran Group4 BF16")
            self.assertNotIn(g4_f16, base_traces[name], msg=f"{name} base unexpectedly ran Group4 F16")
            want_k = g4_f16 if info["dtype"] == "f16" else g4_bf16
            if info["expect_group4"]:
                self.assertIn(g4_pass1, cand_traces[name], msg=f"{name} missed GatherQmmExpertGroup4")
                self.assertIn(want_k, cand_traces[name], msg=f"{name} missed {want_k}")
            else:
                self.assertNotIn(g4_bf16, cand_traces[name], msg=f"{name} fallback unexpectedly ran Group4 BF16")
                self.assertNotIn(g4_f16, cand_traces[name], msg=f"{name} fallback unexpectedly ran Group4 F16")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-runtime", action="store_true")
    args, remaining = parser.parse_known_args()
    Q4Group4GpuParityTests.require_runtime = args.require_runtime
    unittest.main(argv=[sys.argv[0]] + remaining)
