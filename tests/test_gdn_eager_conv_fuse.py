# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT

import os
import subprocess
import sys
import unittest

try:
    import mlx.core as mx
    import mlx.nn as nn
    import numpy as np

    HAS_MLX = True
except Exception:
    HAS_MLX = False


def _bf16_ulp_diff(a_np, b_np):
    au = np.frombuffer(a_np.tobytes(), dtype=np.uint16).astype(np.int32)
    bu = np.frombuffer(b_np.tobytes(), dtype=np.uint16).astype(np.int32)
    return int(np.max(np.abs(au - bu)))


def _run_gdn_step(
    conv_state,
    mixed_qkv,
    conv_w,
    a,
    b,
    A_log,
    dt_bias,
    state,
    z,
    norm_w,
    hk,
    hv,
    gate_mode="sigmoid_f32",
    keep_conv_state=True,
    contiguous_conv_state=True,
):
    key_dim = hk * 128
    conv_input = mx.concatenate([conv_state, mixed_qkv], axis=1)
    if keep_conv_state:
        cso = conv_input[:, -3:]
        if contiguous_conv_state:
            cso = mx.contiguous(cso)
    else:
        cso = None
    conv_out = mx.conv1d(conv_input, conv_w, stride=1, padding=0, dilation=1, groups=conv_w.shape[0])
    conv_out = conv_out * mx.sigmoid(conv_out)
    q, k, v = mx.split(conv_out, [key_dim, 2 * key_dim], axis=-1)
    q = q.reshape(1, 1, hk, 128)
    k = k.reshape(1, 1, hk, 128)
    v = v.reshape(1, 1, hv, 128)
    inv_scale = 128.0 ** -0.5
    rms_eps = 1e-6 * (inv_scale ** 2)
    q = (inv_scale ** 2) * mx.fast.rms_norm(q, None, rms_eps)
    k = inv_scale * mx.fast.rms_norm(k, None, rms_eps)
    out, new_state = mx.fast.gated_delta_update_raw(
        q, k, v, a, b, A_log, dt_bias, state, None
    )
    normed = mx.fast.rms_norm(out, norm_w, eps=1e-6)
    if gate_mode == "sigmoid_f32":
        y = (normed * mx.sigmoid(z.astype(mx.float32))).astype(mx.bfloat16)
    elif gate_mode == "silu_f32":
        zf = z.astype(mx.float32)
        y = (normed * (zf * mx.sigmoid(zf))).astype(mx.bfloat16)
    elif gate_mode == "sigmoid_bf16":
        y = normed * mx.sigmoid(z)
    elif gate_mode == "silu_bf16":
        y = normed * (z * mx.sigmoid(z))
    else:
        raise ValueError(gate_mode)
    return y, new_state, cso


@unittest.skipUnless(HAS_MLX, "mlx and numpy are required")
class TestGdnEagerConvFuse(unittest.TestCase):
    def _check_case(
        self,
        hk,
        hv,
        a_log_dtype,
        gate_mode,
        keep_conv_state=True,
        contiguous_conv_state=True,
        steps=3,
    ):
        mx.random.seed(42)
        conv_dim = (2 * hk + hv) * 128
        conv_w = (mx.random.normal((conv_dim, 4, 1)) * 0.2).astype(mx.bfloat16)
        A_log = (mx.random.normal((hv,)) * 0.3).astype(a_log_dtype)
        dt_bias = (mx.random.normal((hv,)) * 0.3).astype(mx.bfloat16)
        norm_w = (1.0 + mx.random.normal((128,)) * 0.1).astype(mx.bfloat16)
        cs0 = (mx.random.normal((1, 3, conv_dim)) * 0.2).astype(mx.bfloat16)
        st0 = (mx.random.normal((1, hv, 128, 128)) * 0.1).astype(mx.float32)
        step_inputs = []
        for _ in range(steps):
            qkv = (mx.random.normal((1, 1, conv_dim)) * 0.2).astype(mx.bfloat16)
            a = (mx.random.normal((1, 1, hv)) * 0.2).astype(mx.bfloat16)
            b = (mx.random.normal((1, 1, hv)) * 0.2).astype(mx.bfloat16)
            z = (mx.random.normal((1, 1, hv, 128)) * 0.5).astype(mx.bfloat16)
            step_inputs.append((qkv, a, b, z))
        mx.eval(conv_w, A_log, dt_bias, norm_w, cs0, st0, step_inputs)

        def run_all(flag):
            os.environ["MLX_OMARCHY_GDN_EAGER_CONV_FUSE"] = flag
            cs = cs0
            st = st0
            ys = []
            for qkv, a, b, z in step_inputs:
                y, st, cso = _run_gdn_step(
                    cs,
                    qkv,
                    conv_w,
                    a,
                    b,
                    A_log,
                    dt_bias,
                    st,
                    z,
                    norm_w,
                    hk,
                    hv,
                    gate_mode=gate_mode,
                    keep_conv_state=keep_conv_state,
                    contiguous_conv_state=contiguous_conv_state,
                )
                if cso is not None:
                    mx.eval(y, st, cso)
                    cs = cso
                else:
                    mx.eval(y, st)
                ys.append(np.array(y.astype(mx.float32)))
            return ys, np.array(st), np.array(cs.astype(mx.float32))

        prev = os.environ.get("MLX_OMARCHY_GDN_EAGER_CONV_FUSE")
        try:
            ref_ys, ref_st, ref_cs = run_all("0")
            fus_ys, fus_st, fus_cs = run_all("1")
        finally:
            if prev is None:
                os.environ.pop("MLX_OMARCHY_GDN_EAGER_CONV_FUSE", None)
            else:
                os.environ["MLX_OMARCHY_GDN_EAGER_CONV_FUSE"] = prev

        for idx, (ry, fy) in enumerate(zip(ref_ys, fus_ys)):
            max_abs = float(np.max(np.abs(ry - fy)))
            self.assertLessEqual(
                max_abs,
                1e-2,
                f"step {idx} output mismatch (max_abs={max_abs})",
            )
            # Check bf16 ULP distance
            rb = np.array(mx.array(ry).astype(mx.bfloat16).view(mx.uint16))
            fb = np.array(mx.array(fy).astype(mx.bfloat16).view(mx.uint16))
            ulp = _bf16_ulp_diff(rb, fb)
            self.assertLessEqual(
                ulp,
                1,
                f"step {idx} bf16 ulp mismatch={ulp} (hk={hk}, hv={hv}, mode={gate_mode})",
            )
        self.assertLessEqual(float(np.max(np.abs(ref_st - fus_st))), 1e-4)
        np.testing.assert_array_equal(ref_cs, fus_cs)

    def test_qwen4_gqa_bf16_sigmoid(self):
        self._check_case(16, 32, mx.bfloat16, "sigmoid_f32")

    def test_gqa_f32_alog_sigmoid(self):
        self._check_case(16, 32, mx.float32, "sigmoid_f32")

    def test_equal_heads_silu_f32(self):
        self._check_case(16, 16, mx.bfloat16, "silu_f32")

    def test_equal_heads_bf16_gates(self):
        self._check_case(8, 8, mx.bfloat16, "sigmoid_bf16", steps=2)

    def test_conv_state_variants(self):
        self._check_case(
            16, 32, mx.bfloat16, "sigmoid_f32", keep_conv_state=False, steps=1
        )
        self._check_case(
            16,
            32,
            mx.bfloat16,
            "sigmoid_f32",
            keep_conv_state=True,
            contiguous_conv_state=False,
            steps=2,
        )

    def test_non_pow2_heads_gqa(self):
        self._check_case(16, 48, mx.bfloat16, "sigmoid_f32", steps=2)

    def test_dispatch_reduction(self):
        code = (
            "import mlx.core as mx\n"
            "from tests.test_gdn_eager_conv_fuse import _run_gdn_step\n"
            "hk, hv = 16, 32\n"
            "C = (2 * hk + hv) * 128\n"
            "cs = mx.random.normal((1, 3, C)).astype(mx.bfloat16)\n"
            "qkv = mx.random.normal((1, 1, C)).astype(mx.bfloat16)\n"
            "cw = mx.random.normal((C, 4, 1)).astype(mx.bfloat16)\n"
            "a = mx.random.normal((1, 1, hv)).astype(mx.bfloat16)\n"
            "b = mx.random.normal((1, 1, hv)).astype(mx.bfloat16)\n"
            "al = mx.random.normal((hv,)).astype(mx.bfloat16)\n"
            "dt = mx.random.normal((hv,)).astype(mx.bfloat16)\n"
            "st = mx.random.normal((1, hv, 128, 128)).astype(mx.float32)\n"
            "z = mx.random.normal((1, 1, hv, 128)).astype(mx.bfloat16)\n"
            "nw = mx.ones((128,), dtype=mx.bfloat16)\n"
            "mx.eval(cs, qkv, cw, a, b, al, dt, st, z, nw)\n"
            "y, nst, cso = _run_gdn_step(cs, qkv, cw, a, b, al, dt, st, z, nw, hk, hv)\n"
            "mx.eval(y, nst, cso)\n"
        )
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        env = dict(os.environ)
        env["PYTHONPATH"] = repo_root + os.pathsep + env.get("PYTHONPATH", "")
        env["MLX_OMARCHY_TRACE_DISPATCH"] = "1"
        env["MLX_OMARCHY_GDN_EAGER_CONV_FUSE"] = "0"
        r0 = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        env["MLX_OMARCHY_GDN_EAGER_CONV_FUSE"] = "1"
        r1 = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        d0 = [l for l in r0.stderr.splitlines() if "DISPATCH kernel=" in l]
        d1 = [l for l in r1.stderr.splitlines() if "DISPATCH kernel=" in l]
        if not d0 and not d1:
            self.skipTest("no omarchy GPU dispatch trace available")
        self.assertGreater(len(d0), len(d1) + 5, f"expected >=6 fewer dispatches: off={len(d0)} on={len(d1)}")


if __name__ == "__main__":
    unittest.main()
