#!/usr/bin/env python3
"""Contract, reference-math, and GPU parity tests for ConvTranspose1dOla."""
from pathlib import Path
import re
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SHADER = ROOT / "overlay/mlx/backend/omarchy/shaders/conv_transpose1d_ola.comp"
CMAKE = ROOT / "overlay/mlx/backend/omarchy/CMakeLists.txt"
COMPUTE_H = ROOT / "overlay/mlx/backend/omarchy/compute.h"
COMPUTE_CPP = ROOT / "overlay/mlx/backend/omarchy/compute.cpp"
PRIMITIVES_CPP = ROOT / "overlay/mlx/backend/omarchy/primitives.cpp"


def _ref_conv_transpose1d_direct(
    x: np.ndarray,
    w: np.ndarray,
    stride: int,
    pad: int,
    out_pad: int = 0,
    dilation: int = 1,
    groups: int = 1,
) -> np.ndarray:
    """Exact direct conv.comp (flip=1, ks=1, kd=dilation, id=stride, groups) reference."""
    B, L_in, C_in = x.shape
    C_out, K, C_in_g = w.shape
    assert C_in == groups * C_in_g and C_out % groups == 0
    C_out_g = C_out // groups
    L_out = (L_in - 1) * stride - 2 * pad + dilation * (K - 1) + 1 + out_pad
    in_ext_dilated = (L_in - 1) * stride + 1
    out = np.zeros((B, L_out, C_out), dtype=np.float32)
    for b in range(B):
        for p in range(L_out):
            for o in range(C_out):
                g = o // C_out_g
                c0 = g * C_in_g
                acc = np.float32(0.0)
                for j in range(K):
                    k_window = K - 1 - j
                    in_0 = p - pad + k_window * dilation
                    if 0 <= in_0 < in_ext_dilated and (in_0 % stride) == 0:
                        t = in_0 // stride
                        acc = np.float32(
                            acc
                            + np.dot(
                                x[b, t, c0 : c0 + C_in_g].astype(np.float32),
                                w[o, j].astype(np.float32),
                            )
                        )
                out[b, p, o] = acc
    return out


def _sim_single_gemm_ola(
    x: np.ndarray,
    w: np.ndarray,
    stride: int,
    pad: int,
    out_pad: int = 0,
    dilation: int = 1,
    groups: int = 1,
) -> np.ndarray:
    """Exact simulation of the batched-by-group GEMM + ConvTranspose1dOla shader."""
    B, L_in, C_in = x.shape
    C_out, K, C_in_g = w.shape
    C_out_g = C_out // groups
    L_out = (L_in - 1) * stride - 2 * pad + dilation * (K - 1) + 1 + out_pad
    # Step 1: batched GEMM [G, B * L_in, C_in_g] @ [G, C_in_g, C_out_g * K]
    x_3d = x.astype(np.float32).reshape(B * L_in, groups, C_in_g).transpose(1, 0, 2)
    w_3d_t = (
        w.astype(np.float32)
        .reshape(groups, C_out_g * K, C_in_g)
        .transpose(0, 2, 1)
    )
    y = np.matmul(x_3d, w_3d_t).reshape(groups, B, L_in, C_out_g, K)
    # Step 2: overlap-add gather matching conv_transpose1d_ola.comp
    out = np.zeros((B, L_out, C_out), dtype=np.float32)
    for b in range(B):
        for p in range(L_out):
            u = p + (K - 1) * dilation - pad
            if u < 0:
                continue
            if dilation == 1:
                num = u - K + 1
                t_min = (num + stride - 1) // stride if num > 0 else 0
                t_max = min(L_in - 1, u // stride)
                for t in range(t_max, t_min - 1, -1):
                    j = u - t * stride
                    assert 0 <= j < K
                    for g in range(groups):
                        out[b, p, g * C_out_g : (g + 1) * C_out_g] += y[g, b, t, :, j]
            else:
                max_t_span = (L_in - 1) * stride
                j_min_num = u - max_t_span
                j_min = (j_min_num + dilation - 1) // dilation if j_min_num > 0 else 0
                j_max = min(K - 1, u // dilation)
                for j in range(j_min, j_max + 1):
                    rem = u - j * dilation
                    if rem % stride == 0:
                        t = rem // stride
                        assert 0 <= t < L_in
                        for g in range(groups):
                            out[b, p, g * C_out_g : (g + 1) * C_out_g] += y[g, b, t, :, j]
    return out


class ConvTranspose1dGemmOlaTests(unittest.TestCase):
    def test_wiring_and_append_only_enum(self):
        self.assertTrue(SHADER.is_file(), f"missing {SHADER}")
        shader_src = SHADER.read_text()
        self.assertIn("layout(local_size_x = 256) in;", shader_src)
        self.assertIn("USE_FP16", shader_src)
        self.assertIn("USE_BF16", shader_src)
        self.assertRegex(
            shader_src,
            r"readonly\s+buffer\s+InputY\s*\{\s*float\s+values\[\];\s*\}",
        )

        cmake = CMAKE.read_text()
        for target in (
            "conv_transpose1d_ola_f32",
            "conv_transpose1d_ola_f16",
            "conv_transpose1d_ola_bf16",
        ):
            self.assertIn(target, cmake)

        ch = COMPUTE_H.read_text()
        m = re.search(r"enum class ComputeKernel[^{]*\{(.*?)\};", ch, re.S)
        self.assertIsNotNone(m)
        entries = [
            line.split("//")[0].strip().rstrip(",")
            for line in m.group(1).splitlines()
            if line.split("//")[0].strip()
        ]
        self.assertEqual(entries[-1], "Count")
        for sym in (
            "ConvTranspose1dOlaF32",
            "ConvTranspose1dOlaF16",
            "ConvTranspose1dOlaBF16",
        ):
            self.assertIn(sym, entries)
            self.assertLess(
                entries.index("InklingQkvrNormSg32KvConvBF16"),
                entries.index(sym),
            )
            self.assertLess(entries.index(sym), entries.index("Count"))

        cc = COMPUTE_CPP.read_text()
        for sym in (
            "ConvTranspose1dOlaF32",
            "ConvTranspose1dOlaF16",
            "ConvTranspose1dOlaBF16",
        ):
            self.assertIn(f"case ComputeKernel::{sym}:", cc)

        prim = PRIMITIVES_CPP.read_text()
        self.assertIn("ConvTranspose1dOlaF32", prim)
        self.assertIn("ConvTranspose1dOlaF16", prim)
        self.assertIn("ConvTranspose1dOlaBF16", prim)
        self.assertIn("MLX_OMARCHY_CONV_GEMM_MAX_SCRATCH_BYTES", prim)

    def test_reference_index_math_edge_cases(self):
        rng = np.random.default_rng(20261208)
        cases = [
            (1, 8, 6, 4, 16, 8, 4, 0),   # k = 2*s
            (2, 9, 5, 7, 7, 3, 2, 0),    # odd dims, batch=2
            (2, 7, 4, 3, 4, 8, 0, 0),    # s > k holes
            (2, 6, 3, 5, 2, 5, 1, 0),    # s > k with pad
            (2, 7, 4, 4, 3, 3, 4, 0),    # pad > k
            (2, 7, 4, 4, 6, 4, 1, 3),    # output_padding > 0
            (2, 8, 1, 5, 5, 3, 2, 0),    # ci = 1
            (2, 8, 5, 1, 5, 3, 2, 0),    # co = 1
            (2, 1, 4, 3, 4, 2, 1, 0),    # L_in = 1
            (1, 6, 4, 3, 11, 3, 4, 0),   # k > 3*s
        ]
        for B, L_in, C_in, C_out, K, stride, pad, out_pad in cases:
            x = rng.standard_normal((B, L_in, C_in)).astype(np.float32) * 0.25
            w = rng.standard_normal((C_out, K, C_in)).astype(np.float32) * 0.25
            got = _sim_single_gemm_ola(x, w, stride, pad, out_pad)
            want = _ref_conv_transpose1d_direct(x, w, stride, pad, out_pad)
            np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5)

        dil_grp_cases = [
            (2, 8, 6, 4, 4, 2, 1, 0, 2, 1),    # dilated, gcd(s,kd)=2
            (2, 7, 5, 6, 5, 3, 2, 1, 2, 1),    # dilated, gcd(s,kd)=1
            (2, 1, 4, 3, 3, 2, 0, 0, 2, 1),    # L_in=1 + dilated
            (2, 8, 8, 12, 6, 4, 2, 0, 1, 4),   # grouped s>1
            (2, 7, 8, 8, 4, 1, 1, 0, 1, 4),    # grouped s=1
            (2, 8, 6, 6, 5, 3, 2, 0, 1, 6),    # depthwise
            (2, 7, 12, 9, 4, 3, 2, 1, 2, 3),   # grouped + dilated + out_pad
            (2, 6, 6, 6, 3, 2, 1, 0, 3, 6),    # depthwise + dilated
        ]
        for B, L_in, C_in, C_out, K, stride, pad, out_pad, dil, groups in dil_grp_cases:
            x = rng.standard_normal((B, L_in, C_in)).astype(np.float32) * 0.25
            w = rng.standard_normal((C_out, K, C_in // groups)).astype(np.float32) * 0.25
            got = _sim_single_gemm_ola(x, w, stride, pad, out_pad, dil, groups)
            want = _ref_conv_transpose1d_direct(x, w, stride, pad, out_pad, dil, groups)
            np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5)

        # FP16 tap cancellation case: individual taps (+/-90000) exceed fp16
        # max (65504), so intermediate storage must remain float32 until OLA
        # finishes and cancels them to 0.0.
        x_cancel = np.array([[[300.0], [300.0]]], dtype=np.float16)
        w_cancel = np.array([[[300.0], [0.0], [-300.0]]], dtype=np.float16)
        got_c = _sim_single_gemm_ola(x_cancel, w_cancel, stride=2, pad=1).astype(np.float16)
        want_c = _ref_conv_transpose1d_direct(x_cancel, w_cancel, stride=2, pad=1).astype(np.float16)
        self.assertTrue(np.isfinite(got_c[0, 1, 0]))
        self.assertEqual(float(got_c[0, 1, 0]), 0.0)
        self.assertEqual(float(want_c[0, 1, 0]), 0.0)

    def test_gpu_runtime_parity(self):
        try:
            import mlx.core as mx
        except ImportError as exc:
            self.skipTest(f"mlx.core unavailable: {exc}")
        if not mx.is_available(mx.gpu):
            self.skipTest("no GPU device available")

        cases = [
            (1, 32, 64, 32, 16, 8, 4, 0),
            (2, 32, 64, 32, 16, 8, 4, 0),
            (3, 19, 17, 13, 7, 3, 2, 0),
            (2, 11, 9, 7, 4, 8, 0, 0),
            (2, 13, 16, 12, 3, 3, 4, 0),
            (2, 13, 16, 12, 6, 4, 1, 3),
            (2, 15, 1, 11, 5, 3, 2, 0),
            (2, 1, 8, 4, 4, 2, 1, 0),
        ]
        for dtype, rtol, atol in (
            (mx.float32, 1e-4, 1e-4),
            (mx.float16, 2e-2, 2e-2),
            (mx.bfloat16, 6e-2, 6e-2),
        ):
            for B, L_in, C_in, C_out, K, stride, pad, out_pad in cases:
                mx.random.seed(123)
                scale = 1.0 / (C_in ** 0.5)
                x = (mx.random.normal((B, L_in, C_in)) * scale).astype(dtype)
                w = (mx.random.normal((C_out, K, C_in)) * scale).astype(dtype)
                mx.eval(x, w)
                y_gpu = mx.conv_transpose1d(
                    x, w, stride=stride, padding=pad, output_padding=out_pad, stream=mx.gpu
                )
                y_cpu = mx.conv_transpose1d(
                    x, w, stride=stride, padding=pad, output_padding=out_pad, stream=mx.cpu
                )
                mx.eval(y_gpu, y_cpu)
                self.assertEqual(y_gpu.shape, y_cpu.shape)
                self.assertEqual(y_gpu.dtype, y_cpu.dtype)
                self.assertTrue(
                    bool(
                        mx.allclose(
                            y_gpu.astype(mx.float32),
                            y_cpu.astype(mx.float32),
                            rtol=rtol,
                            atol=atol,
                        ).item()
                    )
                )

        # FP16 tap overflow cancellation parity gate: taps +/-90000 cancel to
        # 0.0 at output row 1 only when Y stays in float32 through overlap-add.
        x_f16 = mx.array([[[300.0], [300.0]]], dtype=mx.float16)
        w_f16 = mx.array([[[300.0], [0.0], [-300.0]]], dtype=mx.float16)
        mx.eval(x_f16, w_f16)
        y_gpu = mx.conv_transpose1d(x_f16, w_f16, stride=2, padding=1, stream=mx.gpu)
        y_cpu = mx.conv_transpose1d(x_f16, w_f16, stride=2, padding=1, stream=mx.cpu)
        mx.eval(y_gpu, y_cpu)
        self.assertTrue(np.isfinite(float(y_gpu[0, 1, 0].item())))
        self.assertEqual(float(y_gpu[0, 1, 0].item()), 0.0)
        self.assertEqual(float(y_cpu[0, 1, 0].item()), 0.0)

        # BF16 cancellation precision parity gate: taps 1024.5 and -1023.5
        # cancel to 1.0 only when Y stays in float32 through overlap-add.
        x_bf16 = mx.array([[[1024.0, 1.0], [1024.0, 1.0]]], dtype=mx.bfloat16)
        w_bf16 = mx.array(
            [[[1.0, 0.5], [0.0, 0.0], [-1.0, 0.5]]], dtype=mx.bfloat16
        )
        mx.eval(x_bf16, w_bf16)
        yb_gpu = mx.conv_transpose1d(x_bf16, w_bf16, stride=2, padding=1, stream=mx.gpu)
        yb_cpu = mx.conv_transpose1d(x_bf16, w_bf16, stride=2, padding=1, stream=mx.cpu)
        mx.eval(yb_gpu, yb_cpu)
        self.assertEqual(float(yb_gpu[0, 1, 0].item()), 1.0)
        self.assertEqual(float(yb_cpu[0, 1, 0].item()), 1.0)

        # Dilated and grouped runtime parity across float32/float16/bfloat16.
        dil_grp_runtime = [
            (2, 20, 16, 12, 5, 2, 2, 0, 2, 1),
            (2, 17, 12, 8, 4, 3, 1, 1, 2, 1),
            (2, 24, 16, 24, 8, 4, 2, 0, 1, 4),
            (2, 19, 16, 16, 4, 1, 1, 0, 1, 4),
            (2, 20, 16, 16, 7, 4, 3, 0, 1, 16),
            (2, 18, 24, 18, 4, 3, 2, 1, 2, 6),
        ]
        for dtype, rtol, atol in (
            (mx.float32, 1e-4, 1e-4),
            (mx.float16, 2e-2, 2e-2),
            (mx.bfloat16, 6e-2, 6e-2),
        ):
            for B, L_in, C_in, C_out, K, stride, pad, out_pad, dil, groups in dil_grp_runtime:
                mx.random.seed(456)
                ci_g = C_in // groups
                scale = 1.0 / (ci_g ** 0.5)
                x = (mx.random.normal((B, L_in, C_in)) * scale).astype(dtype)
                w = (mx.random.normal((C_out, K, ci_g)) * scale).astype(dtype)
                mx.eval(x, w)
                y_gpu = mx.conv_transpose1d(
                    x,
                    w,
                    stride=stride,
                    padding=pad,
                    dilation=dil,
                    output_padding=out_pad,
                    groups=groups,
                    stream=mx.gpu,
                )
                y_cpu = mx.conv_transpose1d(
                    x,
                    w,
                    stride=stride,
                    padding=pad,
                    dilation=dil,
                    output_padding=out_pad,
                    groups=groups,
                    stream=mx.cpu,
                )
                mx.eval(y_gpu, y_cpu)
                self.assertEqual(y_gpu.shape, y_cpu.shape)
                self.assertEqual(y_gpu.dtype, y_cpu.dtype)
                self.assertTrue(
                    bool(
                        mx.allclose(
                            y_gpu.astype(mx.float32),
                            y_cpu.astype(mx.float32),
                            rtol=rtol,
                            atol=atol,
                        ).item()
                    )
                )


if __name__ == "__main__":
    unittest.main()
