#!/usr/bin/env python3
"""chebv/w + hermite_he + shifted polys + exact/aa upsample parity vs aten."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import mlx.core as mx
import mlx_vulkan


def _cmp(tag, mine, ref):
    m = torch.from_numpy(np.array(mine)).double()
    r = ref.double()
    d = (m - r).abs().max().item()
    assert torch.allclose(m, r, atol=1e-4, rtol=1e-4, equal_nan=True), \
        f"{tag}: maxdiff={d:.3e}\n{m}\n{r}"
    print(f"PASS {tag} maxdiff={d:.3e}")


def test_poly_completions():
    a = torch.ops.aten
    x = torch.linspace(-1.2, 1.2, 7)
    n = torch.tensor([0, 1, 2, 3, 4, 5, 6])
    for name in ("special_chebyshev_polynomial_v",
                 "special_chebyshev_polynomial_w",
                 "special_hermite_polynomial_he",
                 "special_shifted_chebyshev_polynomial_u",
                 "special_shifted_chebyshev_polynomial_v",
                 "special_shifted_chebyshev_polynomial_w"):
        _cmp(name, mlx_vulkan.ATEN_TABLE[name](
            mx.array(x.numpy()), mx.array(n.numpy())), getattr(a, name)(x, n))


def test_nearest_exact():
    a = torch.ops.aten
    x1, x2, x3 = (torch.randn(1, 2, 7), torch.randn(1, 2, 6, 7),
                  torch.randn(1, 2, 5, 6, 7))
    for name, x, os_ in (("_upsample_nearest_exact1d", x1, [4]),
                         ("_upsample_nearest_exact2d", x2, [3, 4]),
                         ("_upsample_nearest_exact3d", x3, [3, 4, 5])):
        kw = {"output_size": os_}
        ref = getattr(a, name)(x, os_, *([None] * len(os_)))
        _cmp(name, mlx_vulkan.ATEN_TABLE[name](mx.array(x.numpy()), **kw), ref)


def test_aa_upsample():
    a = torch.ops.aten
    x2 = torch.randn(1, 2, 6, 7)
    for os_ in ([3, 4], [10, 12], [2, 3], [1, 1], [8, 9]):
        for name in ("_upsample_bilinear2d_aa", "_upsample_bicubic2d_aa"):
            ref = getattr(a, name)(x2, os_, False, None, None)
            _cmp(f"{name} {os_}",
                 mlx_vulkan.ATEN_TABLE[name](mx.array(x2.numpy()), os_,
                                           False, None, None), ref)


if __name__ == "__main__":
    test_poly_completions()
    test_nearest_exact()
    test_aa_upsample()
    print("ALL PASS")
