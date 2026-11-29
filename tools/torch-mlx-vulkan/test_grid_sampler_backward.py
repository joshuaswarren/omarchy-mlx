#!/usr/bin/env python3
"""grid_sampler_{2d,3d}_backward lowering parity vs CPU aten (1e-5)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import mlx.core as mx
import mlx_vulkan

TOL = 1e-5


def _tm(a):
    return torch.from_numpy(np.array(a))


def _cmp(tag, mine, ref):
    d = float((_tm(mine) - ref).abs().max())
    assert torch.allclose(_tm(mine), ref, atol=TOL, rtol=TOL), f"{tag}: {d:.3e}"
    print(f"PASS {tag} maxdiff={d:.3e}")


def test_grid_sampler_2d_backward():
    torch.manual_seed(0)
    a = torch.ops.aten
    x = torch.randn(2, 3, 5, 6)
    for interp in (0, 1):
        for pad in (0, 1, 2):
            for ac in (True, False):
                gr = torch.rand(2, 4, 3, 2) * 3 - 1.5
                go = torch.randn(2, 3, 4, 3)
                rg, rr = a.grid_sampler_2d_backward(
                    go, x, gr, interp, pad, ac, [True, True])
                mg, mr = mlx_vulkan.ATEN_TABLE["grid_sampler_2d_backward"](
                    mx.array(go.numpy()), mx.array(x.numpy()),
                    mx.array(gr.numpy()), interp, pad, ac, [True, True])
                t = f"gs2.i{interp}.p{pad}.ac{int(ac)}"
                _cmp(t + ".gi", mg, rg)
                _cmp(t + ".gg", mr, rr)


def test_grid_sampler_3d_backward():
    torch.manual_seed(0)
    a = torch.ops.aten
    x = torch.randn(1, 2, 4, 5, 6)
    for interp in (0, 1):
        for pad in (0, 1):
            for ac in (True, False):
                gr = torch.rand(1, 3, 4, 3, 3) * 3 - 1.5
                go = torch.randn(1, 2, 3, 4, 3)
                rg, rr = a.grid_sampler_3d_backward(
                    go, x, gr, interp, pad, ac, [True, True])
                mg, mr = mlx_vulkan.ATEN_TABLE["grid_sampler_3d_backward"](
                    mx.array(go.numpy()), mx.array(x.numpy()),
                    mx.array(gr.numpy()), interp, pad, ac, [True, True])
                t = f"gs3.i{interp}.p{pad}.ac{int(ac)}"
                _cmp(t + ".gi", mg, rg)
                _cmp(t + ".gg", mr, rr)


if __name__ == "__main__":
    test_grid_sampler_2d_backward()
    test_grid_sampler_3d_backward()
    print("ALL PASS")
