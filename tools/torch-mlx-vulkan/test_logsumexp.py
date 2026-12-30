#!/usr/bin/env python3
# PT-AL-g: aten.logsumexp lowering — fp32/bf16 parity vs torch CPU across
# the dim parameter (the stable form; ord is fixed at 2 for logsumexp).
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import mlx.core as mx
import mlx_vulkan


def test_logsumexp():
    rng = np.random.RandomState(11)
    x = rng.randn(3, 5, 4).astype(np.float32) * 3
    for dim in (0, 1, 2, -1, (0, 2)):
        for keepdim in (False, True):
            got = mlx_vulkan._FUNC_SPECS["logsumexp"](mlx_vulkan._mx(x), dim=dim, keepdim=keepdim)
            want = torch.logsumexp(torch.tensor(x), dim=dim, keepdim=keepdim)
            g = np.array(got, dtype=np.float32)
            w = want.numpy()
            assert g.shape == w.shape, (dim, keepdim, g.shape, w.shape)
            assert np.allclose(g, w, rtol=1e-4, atol=1e-4), (dim, keepdim)
    # bf16 leg: same dims x keepdim sweep. torch CPU logsumexp runs the
    # reduction in fp32 opmath and rounds once to bf16; the mlx path does
    # the same, so the comparison is fp32-vs-fp32 underneath two bf16
    # roundings plus opmath drift — rtol=5e-2 covers ~8 bf16 ulps at the
    # |out| ~ 5-15 this input produces while still catching a wrong axis.
    xb = mx.array(x).astype(mx.bfloat16)
    for dim in (0, 1, 2, -1, (0, 2)):
        for keepdim in (False, True):
            got = mlx_vulkan._FUNC_SPECS["logsumexp"](xb, dim=dim, keepdim=keepdim)
            want = torch.logsumexp(torch.tensor(x).bfloat16(), dim=dim, keepdim=keepdim)
            g = np.array(got, dtype=np.float32)
            w = want.float().numpy()
            assert g.shape == w.shape, ("bf16", dim, keepdim, g.shape, w.shape)
            assert np.allclose(g, w, rtol=5e-2, atol=1e-1), ("bf16", dim, keepdim)
    print("test_logsumexp PASS: fp32 + bf16 x dims x keepdim")


if __name__ == "__main__":
    test_logsumexp()
