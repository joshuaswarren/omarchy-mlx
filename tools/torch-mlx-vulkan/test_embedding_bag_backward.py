#!/usr/bin/env python3
"""_embedding_bag* backward lowering parity vs CPU aten (allclose 1e-5)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import mlx.core as mx
import mlx_vulkan

TOL = 1e-5


def _tm(a):
    return torch.from_numpy(np.array(a))


def _am(t):
    return mx.array(t.numpy())


def _cmp(tag, mine, ref):
    d = float((_tm(mine) - ref).abs().max())
    assert torch.allclose(_tm(mine), ref, atol=TOL, rtol=TOL), f"{tag}: {d:.3e}"
    print(f"PASS {tag} maxdiff={d:.3e}")


def test_dense_backward():
    torch.manual_seed(0)
    a = torch.ops.aten
    w = torch.randn(8, 4)
    idx = torch.tensor([1, 2, 3, 4, 1])
    off = torch.tensor([0, 2, 5])
    go = torch.randn(2, 4)
    for mode in (0, 1):
        for sgf in (False, True):
            out, o2b, bs, mi = a._embedding_bag(
                w, idx, off, False, mode=mode, include_last_offset=True,
                padding_idx=0)
            ref = a._embedding_bag_dense_backward(
                go, idx, o2b, bs, mi, 8, sgf, mode, None, 0)
            mine = mlx_vulkan.ATEN_TABLE["_embedding_bag_dense_backward"](
                _am(go), _am(idx), _am(o2b), _am(bs), _am(mi), 8, sgf, mode,
                None, 0)
            _cmp(f"dense.m{mode}.sgf{int(sgf)}", mine, ref)


def test_dense_backward_mode_max():
    torch.manual_seed(0)
    a = torch.ops.aten
    w = torch.randn(8, 4)
    idx = torch.tensor([1, 2, 3, 4, 1])
    off = torch.tensor([0, 2, 5])
    go = torch.randn(2, 4)
    out, o2b, bs, mi = a._embedding_bag(w, idx, off, False, mode=2,
                                        include_last_offset=True)
    ref = a._embedding_bag_dense_backward(go, idx, o2b, bs, mi, 8, False, 2,
                                          None, -1)
    mine = mlx_vulkan.ATEN_TABLE["_embedding_bag_dense_backward"](
        _am(go), _am(idx), _am(o2b), _am(bs), _am(mi), 8, False, 2, None, -1)
    _cmp("dense.max", mine, ref)


def test_dense_backward_per_sample_weights():
    torch.manual_seed(0)
    a = torch.ops.aten
    w = torch.randn(8, 4)
    idx = torch.tensor([1, 2, 3, 4, 1])
    off = torch.tensor([0, 2, 5])
    go = torch.randn(2, 4)
    psw = torch.rand(5)
    o2b = torch.tensor([0, 0, 1, 1, 1])
    bs = torch.tensor([2, 3])
    mi = torch.zeros(2, dtype=torch.long)
    ref = a._embedding_bag_dense_backward(go, idx, o2b, bs, mi, 8, False, 0,
                                          psw, -1)
    mine = mlx_vulkan.ATEN_TABLE["_embedding_bag_dense_backward"](
        _am(go), _am(idx), _am(o2b), _am(bs), _am(mi), 8, False, 0, _am(psw),
        -1)
    _cmp("dense.psw", mine, ref)


def test_bag_backward_empty_o2b():
    torch.manual_seed(0)
    a = torch.ops.aten
    w = torch.randn(8, 4)
    idx = torch.tensor([1, 2, 3, 4, 1])
    off = torch.tensor([0, 2])
    go = torch.randn(2, 4)
    # offsets without include_last_offset: bag 1 runs to len(idx).
    o2b = torch.tensor([0, 0, 1, 1, 1])
    bs = torch.tensor([2, 3])
    mi = torch.zeros(2, dtype=torch.long)
    empty = torch.empty(0, dtype=torch.long)
    ref = a._embedding_bag_dense_backward(go, idx, o2b, bs, mi, 8, False, 0,
                                          None, -1)
    mine = mlx_vulkan.ATEN_TABLE["_embedding_bag_backward"](
        _am(go), _am(idx), _am(off), _am(empty), _am(bs), _am(mi), 8, False,
        0, False, None, -1)
    _cmp("bag_bwd.recomputed_o2b", mine, ref)


def test_per_sample_weights_backward():
    torch.manual_seed(0)
    a = torch.ops.aten
    w = torch.randn(8, 4)
    idx = torch.tensor([1, 2, 3, 4, 1])
    off = torch.tensor([0, 2, 5])
    go = torch.randn(2, 4)
    o2b = torch.tensor([0, 0, 1, 1, 1])
    ref = a._embedding_bag_per_sample_weights_backward(
        go, w, idx, off, o2b, 0, -1)
    mine = mlx_vulkan.ATEN_TABLE[
        "_embedding_bag_per_sample_weights_backward"](
        _am(go), _am(w), _am(idx), _am(off), _am(o2b), 0, -1)
    _cmp("psw_bwd", mine, ref)


if __name__ == "__main__":
    test_dense_backward()
    test_dense_backward_mode_max()
    test_dense_backward_per_sample_weights()
    test_bag_backward_empty_o2b()
    test_per_sample_weights_backward()
    print("ALL PASS")
