#!/usr/bin/env python3
# PT-AL-a: aten.elu / aten.selu / aten.celu lowering — fp32/fp16 parity vs
# torch across default and custom alpha/scale/input_scale parameters, shapes,
# negatives-only / positives-only splits, and NaN propagation.
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import torch.nn.functional as F
import mlx_vulkan


def _check(x, key, **params):
    xt = torch.as_tensor(np.asarray(x))
    got = np.asarray(mlx_vulkan._FUNC_SPECS[key](mlx_vulkan._mx(xt), **params))
    want = getattr(F, key)(xt, **params).numpy()
    assert got.shape == want.shape, (key, x.shape, got.shape, want.shape)
    assert got.dtype == want.dtype, (key, got.dtype, want.dtype)
    got_f = np.asarray(got, dtype=np.float32)
    want_f = np.asarray(want, dtype=np.float32)
    # Cross-implementation exp differs by 1-2 ulp between the Vulkan math
    # library and glibc; compare with a tolerance at each dtype's rounding.
    atol = 1e-7 if x.dtype == np.float32 else 5e-2
    rtol = 2e-6 if x.dtype == np.float32 else 8e-3
    both_nan = np.isnan(got_f) & np.isnan(want_f)
    got_f = got_f[~both_nan]
    want_f = want_f[~both_nan]
    assert np.allclose(got_f, want_f, rtol=rtol, atol=atol), (
        key, params, x.shape, got_f[:8], want_f[:8])


def test_elu_family():
    rng = np.random.RandomState(11)
    for dtype in (np.float32, np.float16):
        # Mixed signs, positives-only, negatives-only, zero.
        _check(rng.randn(4, 7).astype(dtype), "elu")
        _check(rng.randn(4, 7).astype(dtype), "selu")
        _check(rng.randn(4, 7).astype(dtype), "celu")
        _check((np.abs(rng.randn(3, 5)) + 0.5).astype(dtype), "elu")
        _check((-np.abs(rng.randn(3, 5)) - 0.5).astype(dtype), "elu")
        _check(np.zeros((2, 3), dtype=dtype), "elu")
        _check(np.zeros((2, 3), dtype=dtype), "selu")
        # Custom parameters per the aten signatures. F.elu does not expose
        # scale/input_scale (aten-only), so the custom elu row checks against
        # the aten formula written in torch ops.
        xe = rng.randn(3, 5).astype(dtype)
        xt_e = torch.as_tensor(np.asarray(xe))
        want_e = 2.0 * (torch.clamp(xt_e, min=0) +
                        torch.clamp(1.5 * (torch.exp(xt_e) - 1), max=0)).numpy()
        got_e = np.asarray(mlx_vulkan._FUNC_SPECS["elu"](
            mlx_vulkan._mx(xt_e), alpha=1.5, scale=2.0))
        atol_c = 1e-7 if dtype == np.float32 else 5e-2
        rtol_c = 2e-6 if dtype == np.float32 else 8e-3
        assert np.allclose(np.asarray(got_e, dtype=np.float32),
                           np.asarray(want_e, dtype=np.float32),
                           rtol=rtol_c, atol=atol_c), "elu custom alpha/scale"
        got_e2 = np.asarray(mlx_vulkan._FUNC_SPECS["elu"](
            mlx_vulkan._mx(xt_e), alpha=0.5, scale=0.75, input_scale=1.7))
        want_e2 = (0.75 * (torch.clamp(xt_e, min=0) +
                    torch.clamp(0.5 * (torch.exp(1.7 * xt_e) - 1),
                                max=0))).numpy()
        assert np.allclose(np.asarray(got_e2, dtype=np.float32),
                           np.asarray(want_e2, dtype=np.float32),
                           rtol=rtol_c, atol=atol_c), "elu custom input_scale=1.7"
        # F.selu/F.celu do not expose scale/alpha either; formula references.
        xs = rng.randn(3, 5).astype(dtype)
        xt_s = torch.as_tensor(np.asarray(xs))
        want_s = 1.2 * (torch.clamp(xt_s, min=0) +
                        torch.clamp(1.8 * (torch.exp(xt_s) - 1), max=0)).numpy()
        got_s = np.asarray(mlx_vulkan._FUNC_SPECS["selu"](
            mlx_vulkan._mx(xt_s), alpha=1.8, scale=1.2))
        assert np.allclose(np.asarray(got_s, dtype=np.float32),
                           np.asarray(want_s, dtype=np.float32),
                           rtol=rtol_c, atol=atol_c), "selu custom alpha/scale"
        for ca in (0.7, 2.0):
            xc = rng.randn(3, 5).astype(dtype)
            xt_c = torch.as_tensor(np.asarray(xc))
            want_c = (torch.clamp(xt_c, min=0) +
                      torch.clamp(ca * (torch.exp(xt_c / ca) - 1),
                                  max=0)).numpy()
            got_c = np.asarray(mlx_vulkan._FUNC_SPECS["celu"](
                mlx_vulkan._mx(xt_c), alpha=ca))
            atol = atol_c * max(1.0, ca)
            assert np.allclose(np.asarray(got_c, dtype=np.float32),
                               np.asarray(want_c, dtype=np.float32),
                               rtol=rtol_c, atol=atol), f"celu alpha={ca}"
        # NaN propagates the same way on both sides.
        _check(np.array([[np.nan, 1.0, -2.0]], dtype=dtype), "elu")
        _check(np.array([[np.nan, 1.0, -2.0]], dtype=dtype), "selu")
        _check(np.array([[np.nan, 1.0, -2.0]], dtype=dtype), "celu")
    print("PT-AL-a elu family parity: PASS")


def test_elu_family_bf16():
    """bf16 leg: the specs run at bfloat16 end to end (out dtype stays bf16)
    and match the torch bf16 reference at the half-precision tolerance."""
    import mlx.core as mx

    rng = np.random.RandomState(12)
    for key, ref_fn in (("elu", F.elu), ("selu", F.selu), ("celu", F.celu)):
        xb = torch.from_numpy(rng.randn(4, 7)).bfloat16()
        low = mlx_vulkan._FUNC_SPECS[key](mlx_vulkan._mx(xb))
        assert low.dtype == mx.bfloat16, (key, low.dtype)
        want = ref_fn(xb).float().numpy()
        got = np.array(low.astype(mx.float32))
        assert np.allclose(got, want, rtol=8e-3, atol=2e-2), (key, got, want)
    # Custom params in bf16 against the aten formulas written in torch ops.
    xe = torch.from_numpy(rng.randn(3, 5)).bfloat16()
    got_e = mlx_vulkan._FUNC_SPECS["elu"](mlx_vulkan._mx(xe),
                                          alpha=1.5, scale=2.0)
    assert got_e.dtype == mx.bfloat16
    want_e = 2.0 * (torch.clamp(xe, min=0) +
                    torch.clamp(1.5 * (torch.exp(xe) - 1), max=0))
    assert np.allclose(np.array(got_e.astype(mx.float32)),
                       want_e.float().numpy(), rtol=8e-3, atol=2e-2), "elu bf16"
    xc = torch.from_numpy(rng.randn(3, 5)).bfloat16()
    got_c = mlx_vulkan._FUNC_SPECS["celu"](mlx_vulkan._mx(xc), alpha=2.0)
    assert got_c.dtype == mx.bfloat16
    want_c = torch.clamp(xc, min=0) + torch.clamp(
        2.0 * (torch.exp(xc / 2.0) - 1), max=0)
    assert np.allclose(np.array(got_c.astype(mx.float32)),
                       want_c.float().numpy(), rtol=8e-3, atol=2e-2), "celu bf16"
    print("PT-AL-a elu family bf16 parity: PASS")


if __name__ == "__main__":
    test_elu_family()
    test_elu_family_bf16()
