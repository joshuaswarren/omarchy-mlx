#!/usr/bin/env python3
"""orthogonal-poly + scalar special lowerings parity vs CPU aten (1e-5)."""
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
    d = float((m - r).abs().max() / r.abs().max().clamp(min=1e-12))
    assert torch.allclose(m, r, atol=1e-5, rtol=1e-5,
                          equal_nan=True), f"{tag}: reldiff={d:.3e}\n{m}\n{r}"
    print(f"PASS {tag} reldiff={d:.3e}")


def test_orthopoly():
    torch.manual_seed(0)
    a = torch.ops.aten
    x = torch.linspace(-2, 2, 11)
    n = torch.tensor([0, 1, 2, 3, 4, 5, 0, 2, 3, 1, 6.0])
    for name in ("special_chebyshev_polynomial_t",
                 "special_chebyshev_polynomial_u",
                 "special_hermite_polynomial_h",
                 "special_laguerre_polynomial_l",
                 "special_legendre_polynomial_p",
                 "special_shifted_chebyshev_polynomial_t"):
        ref = getattr(a, name)(x, n)
        mine = mlx_vulkan.ATEN_TABLE[name](mx.array(x.numpy()),
                                         mx.array(n.numpy()))
        _cmp(name, mine, ref)


def test_scalar_specials():
    torch.manual_seed(0)
    a = torch.ops.aten
    pos = torch.tensor([0.01, 0.1, 0.3, 0.5, 0.9, 0.99])
    signed = torch.linspace(-4, 4, 9)
    gam = torch.tensor([0.5, 1.0, 1.5, 2.7, 5.0, 8.0, 12.3, 30.0])
    cases = [
        ("special_spherical_bessel_j0", signed, ()),
        ("special_logit", pos, ()),
        ("special_entr", torch.cat([pos, -pos[:3], torch.zeros(1)]), ()),
        ("special_ndtr", signed, ()),
        ("special_exp2", signed, ()),
        ("special_expm1", signed, ()),
        ("special_gammaln", gam, ()),
        ("special_digamma", torch.cat([pos, gam, -pos[:2]]), ()),
    ]
    for name, xs, kw in cases:
        ref = getattr(a, name)(xs, *kw)
        mine = mlx_vulkan.ATEN_TABLE[name](mx.array(xs.numpy()))
        _cmp(name, mine, ref)
    # logit eps + xlogy
    ref = a.special_logit(pos, 0.05)
    mine = mlx_vulkan.ATEN_TABLE["special_logit"](mx.array(pos.numpy()), 0.05)
    _cmp("special_logit.eps", mine, ref)
    xs = torch.tensor([0.0, 1.0, 2.0]); ys = torch.tensor([1.0, 0.5, 3.0])
    ref = a.special_xlogy(xs, ys)
    mine = mlx_vulkan.ATEN_TABLE["special_xlogy"](mx.array(xs.numpy()),
                                                mx.array(ys.numpy()))
    _cmp("special_xlogy", mine, ref)


if __name__ == "__main__":
    test_orthopoly()
    test_scalar_specials()
    print("ALL PASS")
