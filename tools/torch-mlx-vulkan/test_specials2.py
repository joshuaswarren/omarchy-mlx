#!/usr/bin/env python3
"""bessel j/y + erfcx/ndtri/log_ndtr lowering parity vs CPU aten."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import mlx.core as mx
import mlx_vulkan


def _tm(a):
    return torch.from_numpy(np.array(a))


def _cmp(tag, mine, ref):
    m, r = _tm(mine).double(), ref.double()
    d = float((m - r).abs().max() / r.abs().max().clamp(min=1e-30))
    assert torch.allclose(m, r, atol=3e-5, rtol=1e-4,
                          equal_nan=True), f"{tag}: reldiff={d:.3e}\n{m}\n{r}"
    print(f"PASS {tag} reldiff={d:.3e}")


def test_bessel_jy():
    pos = torch.tensor([0.05, 0.3, 1.0, 3.0, 5.0, 8.0, 8.5, 10.0, 20.0, 50.0])
    signed = torch.cat([pos, -pos])
    a = torch.ops.aten
    for name, xs in (("special_bessel_j0", signed),
                     ("special_bessel_j1", signed),
                     ("special_bessel_y0", pos),
                     ("special_bessel_y1", pos)):
        ref = getattr(a, name)(xs)
        mine = mlx_vulkan.ATEN_TABLE[name](mx.array(xs.numpy()))
        _cmp(name, mine, ref)


def test_gauss_family():
    a = torch.ops.aten
    x = torch.linspace(-6, 6, 25)
    p = torch.tensor([1e-6, 1e-4, 0.001, 0.05, 0.3, 0.5, 0.7, 0.9, 0.99,
                      0.999, 1 - 1e-4, 1 - 1e-6])
    for name, xs in (("special_erfcx", x),
                     ("special_ndtri", p),
                     ("special_log_ndtr", torch.linspace(-12, 6, 25))):
        ref = getattr(a, name)(xs)
        mine = mlx_vulkan.ATEN_TABLE[name](mx.array(xs.numpy()))
        _cmp(name, mine, ref)


if __name__ == "__main__":
    test_bessel_jy()
    test_gauss_family()
    print("ALL PASS")
