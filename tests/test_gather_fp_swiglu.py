# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT

import os
import subprocess
import sys
import unittest

try:
    import mlx.core as mx
    import numpy as np

    HAS_MLX = True
except Exception:
    HAS_MLX = False


def _run_sub(code: str, extra_env: dict[str, str]) -> str:
    env = os.environ.copy()
    env.update(extra_env)
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout + proc.stderr


@unittest.skipUnless(HAS_MLX, "mlx and numpy are required")
class TestGatherFpSwiglu(unittest.TestCase):
    def _verify_0ulp(self, mode: str, bits: int, group_size: int, with_gs: bool, extra_env: dict[str, str]):
        code = f"""
import mlx.core as mx
import numpy as np

mx.random.seed(17)
E, K, H, topk = 16, 256, 128, 8
w_f = (mx.random.normal((E, 2 * H, K)) * 0.5).astype(mx.bfloat16)
w_q, scales = mx.quantize(w_f, group_size={group_size}, bits={bits}, mode="{mode}")
x = (mx.random.normal((1, 1, 1, K)) * 0.5).astype(mx.bfloat16)
lhs = mx.zeros((1, 1, topk), dtype=mx.uint32)
rhs = mx.array([[[0, 3, 5, 7, 9, 11, 13, 15]]], dtype=mx.uint32)
gs = mx.random.uniform(0.5, 2.0, shape=(E,), dtype=mx.float32) if {with_gs} else None
mx.eval(w_q, scales, x, lhs, rhs)
if gs is not None:
    mx.eval(gs)

gu = mx.gather_qmm(
    x, w_q, scales, None,
    lhs_indices=lhs, rhs_indices=rhs,
    transpose=True, group_size={group_size}, bits={bits},
    mode="{mode}", global_scale=gs,
)
y = mx.fast.inkling_swiglu_interleaved(gu, 4.0, 25.0)
del gu
import sys
sys.stderr.write("===EVAL_START===\\n"); sys.stderr.flush()
mx.eval(y)
sys.stderr.write("===EVAL_END===\\n"); sys.stderr.flush()
bits_u16 = np.array(y.view(mx.uint16))
print("SHA=" + str(bits_u16.tobytes().hex()[:32]) + " SUM=" + str(int(bits_u16.sum())))
"""
        out_off = _run_sub(code, {**extra_env, "MLX_OMARCHY_GATHER_FP_SWIGLU": "0"})
        out_on = _run_sub(
            code,
            {
                **extra_env,
                "MLX_OMARCHY_GATHER_FP_SWIGLU": "1",
                "MLX_OMARCHY_TRACE_DISPATCH": "1",
            },
        )
        line_off = [l for l in out_off.splitlines() if l.startswith("SHA=")][-1]
        line_on = [l for l in out_on.splitlines() if l.startswith("SHA=")][-1]
        self.assertEqual(line_off, line_on, f"0-ULP mismatch for {mode} {extra_env}")
        # Verify InklingSwigluInterleavedBF16 did NOT fire when fused
        in_eval = False
        dispatches = []
        for l in out_on.splitlines():
            if "===EVAL_START===" in l:
                in_eval = True
                continue
            if "===EVAL_END===" in l:
                in_eval = False
                continue
            if in_eval and "DISPATCH kernel=" in l:
                dispatches.append(l)
        self.assertEqual(
            len(dispatches),
            1,
            f"Expected 1 fused dispatch for {mode} {extra_env}, got {len(dispatches)}: {dispatches}",
        )

    def test_nvfp4_w2r2s8_0ulp(self):
        self._verify_0ulp(
            "nvfp4", 4, 16, True,
            {"MLX_OMARCHY_GATHER_NVFP4_LANES": "0", "MLX_OMARCHY_GATHER_FP4_R2": "1"},
        )

    def test_nvfp4_w2r4s8_0ulp(self):
        self._verify_0ulp(
            "nvfp4", 4, 16, True,
            {
                "MLX_OMARCHY_GATHER_NVFP4_LANES": "0",
                "MLX_OMARCHY_GATHER_FP4_R2": "0",
                "MLX_OMARCHY_GATHER_QMM_FP4_W2": "1",
            },
        )

    def test_nvfp4_l8s8_0ulp(self):
        self._verify_0ulp(
            "nvfp4", 4, 16, True,
            {"MLX_OMARCHY_GATHER_NVFP4_LANES": "8"},
        )

    def test_nvfp4_l16s8_0ulp(self):
        self._verify_0ulp(
            "nvfp4", 4, 16, False,
            {"MLX_OMARCHY_GATHER_NVFP4_LANES": "16"},
        )

    def test_mxfp4_w2r4s8_and_l8s8_0ulp(self):
        self._verify_0ulp(
            "mxfp4", 4, 32, False,
            {"MLX_OMARCHY_GATHER_MXFP4_LANES": "0", "MLX_OMARCHY_GATHER_QMM_FP4_W2": "1"},
        )
        self._verify_0ulp(
            "mxfp4", 4, 32, False,
            {"MLX_OMARCHY_GATHER_MXFP4_LANES": "8"},
        )

    def test_mxfp8_w4r4s8_0ulp(self):
        self._verify_0ulp("mxfp8", 8, 32, False, {})

    def test_multi_consumer_not_skipped(self):
        mx.random.seed(23)
        w_f = (mx.random.normal((8, 128, 128)) * 0.5).astype(mx.bfloat16)
        w_q, scales = mx.quantize(w_f, group_size=16, bits=4, mode="nvfp4")
        x = (mx.random.normal((1, 1, 1, 128)) * 0.5).astype(mx.bfloat16)
        lhs = mx.zeros((1, 1, 4), dtype=mx.uint32)
        rhs = mx.array([[[0, 2, 4, 6]]], dtype=mx.uint32)
        mx.eval(w_q, scales, x, lhs, rhs)
        gu = mx.gather_qmm(
            x, w_q, scales, None,
            lhs_indices=lhs, rhs_indices=rhs,
            transpose=True, group_size=16, bits=4, mode="nvfp4",
        )
        y = mx.fast.inkling_swiglu_interleaved(gu, 4.0, 25.0)
        mx.eval(gu, y)
        y_ref = mx.fast.inkling_swiglu_interleaved(gu, 4.0, 25.0)
        mx.eval(y_ref)
        self.assertTrue(
            np.array_equal(
                np.array(y.view(mx.uint16)),
                np.array(y_ref.view(mx.uint16)),
            )
        )


if __name__ == "__main__":
    unittest.main()
