"""MLX_OMARCHY_QMM_NAX_V2_K64=1 must only select the TILE_K=64 kernel for a K it can walk to the end.

The shader steps `for (k0 = 0; k0 < K; k0 += TK)` with no K tail, and `use_qmm_v2` only guarantees K % 32 == 0. A K
with K % 64 == 32 (96, 160, 224, ...) would stage 32 elements of X and one uvec4 of W past the row on its last step,
so selection has to fall back to the K32 build. The contract tests run anywhere; the live test needs a GPU."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BACKEND = ROOT / "overlay/mlx/backend/omarchy"
PRIMITIVES_CPP = BACKEND / "primitives.cpp"
PIPE_SHADER = BACKEND / "shaders/qmm_prefill_coopmat16_nax_v2_pipe_bf16.comp"
CMAKE = BACKEND / "CMakeLists.txt"
COMPUTE_H = BACKEND / "compute.h"
K64_SHADER = "qmm_prefill_q4_coopmat16_nax_v2_m128k64_bf16"


def _expr(name: str) -> str:
    text = PRIMITIVES_CPP.read_text(encoding="utf-8")
    m = re.search(rf"const bool {re.escape(name)} =(.*?);", text, re.DOTALL)
    assert m is not None, name
    return re.sub(r"\s+", " ", m.group(1))


def _tile_k(shader: str) -> int:
    m = re.search(rf"omarchy_shader\({re.escape(shader)} .*?-DTILE_K=(\d+)", CMAKE.read_text(encoding="utf-8"))
    assert m is not None, shader
    return int(m.group(1))


def _kernel_ids() -> dict[str, int]:
    text = COMPUTE_H.read_text(encoding="utf-8")
    m = re.search(r"enum\s+class\s+ComputeKernel\s*:\s*uint16_t\s*\{(.*?)\};", text, re.DOTALL)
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


def _trace_by_case(stderr: str) -> dict[str, list[int]]:
    by_case: dict[str, list[int]] = {}
    cur = None
    for line in stderr.splitlines():
        if line.startswith("CASE "):
            cur = line.split()[1]
            by_case[cur] = []
        elif cur is not None:
            m = re.search(r"DISPATCH kernel=(\d+)", line)
            if m:
                by_case[cur].append(int(m.group(1)))
    return by_case


def _gpu_available() -> bool:
    try:
        import mlx.core as mx

        return bool(mx.metal.is_available() or mx.default_device().type == mx.DeviceType.gpu)
    except (ImportError, RuntimeError):
        return False


class TestNaxV2K64Guard(unittest.TestCase):
    def test_k64_selection_requires_k_to_be_a_multiple_of_the_k64_tile(self) -> None:
        tile = _tile_k(K64_SHADER)
        self.assertEqual(tile, 64)
        self.assertRegex(_expr("nax_v2_k64"), rf"\(?\bk % {tile} == 0\)?")

    def test_the_k32_fallback_can_take_every_k_the_k64_guard_refuses(self) -> None:
        """K % 64 == 32 falls back to the K32 build, which only needs K % 32 == 0 (the use_qmm_v2 gate)."""
        k32 = _tile_k("qmm_prefill_q4_coopmat16_nax_v2_m128k32_f16")
        self.assertEqual(k32, 32)
        self.assertRegex(_expr("use_qmm_v2"), rf"\(?\bk % {k32} == 0\)?")

    def test_the_k64_flag_is_still_opt_in_q4_and_shared_memory_gated(self) -> None:
        e = _expr("nax_v2_k64")
        for part in ("nax_v2_k64_env != nullptr", '"1"', "bits_ == 4", "40960"):
            self.assertIn(part, e)

    def test_pipe_kernel_has_no_k_tail_or_prefetch_past_the_row(self) -> None:
        """The PIPE build steps by TK=16 and stages step s+1 only while it exists, so every K the use_qmm_v2 gate
        admits (K % 32 == 0, a multiple of TK) is walked exactly; no K-modulus guard is needed for it."""
        src = PIPE_SHADER.read_text(encoding="utf-8")
        tk = re.search(r"const uint TK = (\d+)u;", src)
        self.assertIsNotNone(tk)
        self.assertEqual(32 % int(tk.group(1)), 0)
        self.assertIn("uint steps = K >> 4u;", src)
        self.assertIn("if (s + 1u < steps)", src)
        e = _expr("nax_v2_pipe")
        for part in ("nax_v2_pipe_env != nullptr", "bits_ == 4", "!nax_v2_k64", "28672"):
            self.assertIn(part, e)

    @unittest.skipUnless(_gpu_available(), "no GPU available")
    def test_runtime_k_not_a_multiple_of_64_falls_back_to_k32_and_keeps_the_bits(self) -> None:
        ids = _kernel_ids()
        k64_id = ids["QmmPrefillQ4Coopmat16NaxV2M128K64BF16"]
        k32_ids = {
            ids["QmmPrefillQ4Coopmat16NaxV2M128K32BF16"],
            ids["QmmPrefillQ4Coopmat16NaxV2M128K32RadvBF16"],
        }
        pipe_id = ids["QmmPrefillQ4Coopmat16NaxV2M128K32PipeBF16"]
        probe = r"""
import json, sys
import numpy as np
import mlx.core as mx

mode = sys.argv[1]
out = {}
for K in (64, 128, 96, 160, 224):
    if mode == "trace":
        print(f"CASE K{K}", file=sys.stderr, flush=True)
    mx.random.seed(K)
    w = (mx.random.normal((192, K)) * 0.05).astype(mx.bfloat16)
    wq, ws, wb = mx.quantize(w, group_size=32, bits=4, mode="affine")
    x = (mx.random.normal((257, K)) * 0.5).astype(mx.bfloat16)
    mx.eval(wq, ws, wb, x); mx.synchronize()
    y = mx.quantized_matmul(x, wq, ws, wb, transpose=True, group_size=32, bits=4, mode="affine")
    mx.eval(y); mx.synchronize()
    f = np.array(y.astype(mx.float32))
    out[f"K{K}"] = {"raw": np.array(y.view(mx.uint16)).tolist(), "finite": bool(np.isfinite(f).all())}
if mode == "parity":
    print(json.dumps(out))
"""

        def child(mode: str, env_extra: dict[str, str]) -> subprocess.CompletedProcess[str]:
            env = os.environ.copy()
            for k in (
                "MLX_OMARCHY_QMM_NAX_V2_K64",
                "MLX_OMARCHY_QMM_NAX_V2_PIPE",
                "MLX_OMARCHY_TRACE_DISPATCH",
                "MLX_OMARCHY_NAX_V2",
            ):
                env.pop(k, None)
            env.update(env_extra)
            return subprocess.run(
                [sys.executable, "-c", probe, mode], env=env, capture_output=True, text=True, timeout=180, check=False
            )

        tr = child("trace", {"MLX_OMARCHY_TRACE_DISPATCH": "1", "MLX_OMARCHY_QMM_NAX_V2_K64": "1"})
        self.assertEqual(tr.returncode, 0, tr.stderr)
        by_case = _trace_by_case(tr.stderr)
        if k64_id not in by_case["K64"] + by_case["K128"]:
            self.skipTest("device does not reach the NAX V2 K64 kernel")
        for k in ("K96", "K160", "K224"):  # K % 64 == 32: never the K64 build
            self.assertNotIn(k64_id, by_case[k], k)
            self.assertTrue(any(kid in k32_ids for kid in by_case[k]), (k, by_case[k]))

        # Both flags set: K % 64 == 32 must take PIPE (nax_v2_pipe only yields to a K64 that was actually selected).
        both = child("trace", {
            "MLX_OMARCHY_TRACE_DISPATCH": "1",
            "MLX_OMARCHY_QMM_NAX_V2_K64": "1",
            "MLX_OMARCHY_QMM_NAX_V2_PIPE": "1",
        })
        self.assertEqual(both.returncode, 0, both.stderr)
        both_map = _trace_by_case(both.stderr)
        for k in ("K96", "K160", "K224"):
            self.assertNotIn(k64_id, both_map[k], k)
            self.assertIn(pipe_id, both_map[k], k)

        off = child("parity", {})
        self.assertEqual(off.returncode, 0, off.stderr)
        d_off = json.loads(off.stdout)
        for label, env_extra in (
            ("K64", {"MLX_OMARCHY_QMM_NAX_V2_K64": "1"}),
            ("PIPE", {"MLX_OMARCHY_QMM_NAX_V2_PIPE": "1"}),
            ("K64+PIPE", {"MLX_OMARCHY_QMM_NAX_V2_K64": "1", "MLX_OMARCHY_QMM_NAX_V2_PIPE": "1"}),
        ):
            on = child("parity", env_extra)
            self.assertEqual(on.returncode, 0, on.stderr)
            d_on = json.loads(on.stdout)
            for name in d_on:
                self.assertTrue(d_on[name]["finite"], f"{label} {name}")
                self.assertEqual(d_on[name]["raw"], d_off[name]["raw"], f"{label} {name}: changed the output bits")


if __name__ == "__main__":
    unittest.main()
