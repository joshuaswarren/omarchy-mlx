#!/usr/bin/env python3
"""linalg_ldl_* lowering parity vs CPU aten (rtol 1e-5)."""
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
    assert torch.allclose(m, r, atol=1e-5, rtol=1e-5), f"{tag}: reldiff={d:.3e}"
    print(f"PASS {tag} reldiff={d:.3e}")


def test_ldl():
    torch.manual_seed(0)
    a = torch.ops.aten
    for shape in ((3, 3), (4, 4), (2, 3, 3)):
        A = torch.randn(*shape)
        A = A @ A.transpose(-1, -2) + torch.eye(shape[-1])
        LD, piv = a.linalg_ldl_factor(A)
        mLD, mpiv = mlx_vulkan.ATEN_TABLE["linalg_ldl_factor"](
            mx.array(A.numpy()))
        _cmp(f"ldl_factor{shape}.LD", mLD, LD)
        assert np.array_equal(np.array(mpiv), piv.numpy())
        LD2, piv2, info = a.linalg_ldl_factor_ex(A)
        r = mlx_vulkan.ATEN_TABLE["linalg_ldl_factor_ex"](mx.array(A.numpy()))
        _cmp(f"ldl_ex{shape}.LD", r[0], LD2)
        assert np.array_equal(np.array(r[2]), info.numpy())
        B = torch.randn(*shape[:-2], shape[-1], 2)
        ref = a.linalg_ldl_solve(LD, piv, B)
        mine = mlx_vulkan.ATEN_TABLE["linalg_ldl_solve"](
            mx.array(LD.numpy()), mx.array(piv.numpy()), mx.array(B.numpy()))
        _cmp(f"ldl_solve{shape}", mine, ref)
    LDz, _, infoz = a.linalg_ldl_factor_ex(torch.zeros(3, 3))
    rz = mlx_vulkan.ATEN_TABLE["linalg_ldl_factor_ex"](mx.zeros((3, 3)))
    assert np.array_equal(np.array(rz[2]), infoz.numpy()), (np.array(rz[2]), infoz)
    print("PASS ldl singular info")


if __name__ == "__main__":
    test_ldl()
    print("ALL PASS")
