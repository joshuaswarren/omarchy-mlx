#!/usr/bin/env python3
"""Bessel special lowerings parity vs CPU aten (rtol 1e-5)."""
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
    d = float((m - r).abs().max() / r.abs().max())
    assert torch.allclose(m, r, atol=1e-5, rtol=1e-5,
                          equal_nan=True), f"{tag}: reldiff={d:.3e} {m} vs {r}"
    print(f"PASS {tag} reldiff={d:.3e}")


def test_bessel_family():
    torch.manual_seed(0)
    a = torch.ops.aten
    pos = torch.tensor([0.05, 0.5, 1.0, 2.0, 3.7, 3.75, 4.0, 10.0, 30.0, 100.0])
    signed = torch.cat([pos, -pos])
    for name, xs in (("special_i0", signed), ("special_i1", signed),
                     ("special_i0e", signed), ("special_i1e", signed),
                     ("special_modified_bessel_i0", signed),
                     ("special_modified_bessel_i1", signed),
                     ("special_modified_bessel_k0", pos),
                     ("special_modified_bessel_k1", pos),
                     ("special_scaled_modified_bessel_k0", pos),
                     ("special_scaled_modified_bessel_k1", pos)):
        ref = getattr(a, name)(xs)
        mine = mlx_vulkan.ATEN_TABLE[name](mx.array(xs.numpy()))
        _cmp(name, mine, ref)


if __name__ == "__main__":
    test_bessel_family()
    print("ALL PASS")
