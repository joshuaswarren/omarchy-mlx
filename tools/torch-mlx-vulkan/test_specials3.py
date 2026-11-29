#!/usr/bin/env python3
"""zeta/polygamma/multigammaln/gammainc(c) lowering parity vs CPU aten."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import mlx.core as mx
import mlx_vulkan


def _cmp(tag, mine, ref):
    m = torch.from_numpy(np.array(mine)).double()
    r = ref.double()
    ok = torch.allclose(m, r, atol=5e-5, rtol=1e-4, equal_nan=True)
    d = (m - r).abs().max()
    assert ok, f"{tag}: maxdiff={d}\n{m}\n{r}"
    print(f"PASS {tag} maxdiff={d:.3e}")


def test_zeta():
    x = torch.tensor([1.2, 1.5, 2.0, 3.0, 5.0, 10.0])
    q = torch.tensor([0.5, 1.0, 1.5, 2.0, 3.0, 0.1])
    _cmp("zeta", mlx_vulkan.ATEN_TABLE["special_zeta"](
        mx.array(x.numpy()), mx.array(q.numpy())), torch.ops.aten.special_zeta(x, q))


def test_polygamma():
    for n in (0, 1, 2, 3, 5):
        x = torch.linspace(0.5, 5, 8)
        _cmp(f"polygamma({n})", mlx_vulkan.ATEN_TABLE["special_polygamma"](
            n, mx.array(x.numpy())), torch.ops.aten.special_polygamma(n, x))


def test_multigammaln():
    a = torch.tensor([1.0, 2.0, 3.0, 5.0, 10.0])
    for p in (1, 2, 3):
        _cmp(f"multigammaln p={p}",
             mlx_vulkan.ATEN_TABLE["special_multigammaln"](mx.array(a.numpy()), p),
             torch.ops.aten.special_multigammaln(a, p))


def test_gammainc():
    xv = torch.tensor([0.01, 0.5, 1.0, 2.0, 4.0, 8.0, 20.0])
    for av in (0.5, 1.0, 2.0, 5.0, 8.0):
        a = torch.full_like(xv, av)
        _cmp(f"gammainc a={av}", mlx_vulkan.ATEN_TABLE["special_gammainc"](
            mx.array(a.numpy()), mx.array(xv.numpy())),
            torch.ops.aten.special_gammainc(a, xv))
        _cmp(f"gammaincc a={av}", mlx_vulkan.ATEN_TABLE["special_gammaincc"](
            mx.array(a.numpy()), mx.array(xv.numpy())),
            torch.ops.aten.special_gammaincc(a, xv))


if __name__ == "__main__":
    test_zeta(); test_polygamma(); test_multigammaln(); test_gammainc()
    print("ALL PASS")
