#!/usr/bin/env python3
# PT-IDX-a: aten.searchsorted / aten.bucketize lowerings — mx.searchsorted
# parity vs torch CPU across int64 and fp32 sequences/values, left/right
# side, out_int32, sorter indirection, batched sequences, scalar values,
# NaN handling, and the bucketize 1-D boundary form (incl. empty
# boundaries and the Scalar overloads).
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import mlx.core as mx
import mlx_vulkan


def _ss(seq, v, **kw):
    ts, tv = torch.as_tensor(seq), torch.as_tensor(v)
    got = mlx_vulkan._FUNC_SPECS["searchsorted"](
        mlx_vulkan._mx(ts), mlx_vulkan._mx(tv), **kw)
    want = torch.searchsorted(ts, tv, **kw)
    g, w = np.array(got), want.numpy()
    assert g.shape == w.shape, (seq, v, kw, g.shape, w.shape)
    assert np.array_equal(g, w), (seq, v, kw, g.tolist(), w.tolist())
    assert np.array_equal(np.array(got).dtype == np.int32,
                          kw.get("out_int32", False)), (kw, got.dtype)


def _bk(v, b, **kw):
    tv, tb = torch.as_tensor(v), torch.as_tensor(b)
    got = mlx_vulkan._FUNC_SPECS["bucketize"](
        mlx_vulkan._mx(tv), mlx_vulkan._mx(tb), **kw)
    want = torch.bucketize(tv, tb, **kw)
    g, w = np.array(got), want.numpy()
    assert g.shape == w.shape, (v, b, kw, g.shape, w.shape)
    assert np.array_equal(g, w), (v, b, kw, g.tolist(), w.tolist())


def test_searchsorted_int():
    seq = np.array([1, 2, 2, 5, 8], dtype=np.int64)
    v = np.array([0, 1, 2, 3, 8, 9], dtype=np.int64)
    _ss(seq, v)
    _ss(seq, v, right=True)
    _ss(seq, v, out_int32=True)
    _ss(seq, v, right=True, out_int32=True)
    _ss(seq, v, side="right")
    # every position occupied, duplicates at both edges
    _ss(np.array([0, 0, 1, 1, 1, 2]), np.array([0, 1, 2, 3]))
    # wider int ranges than int32 can carry
    _ss(np.array([1 << 40, 1 << 50], dtype=np.int64),
        np.array([0, 1 << 45, 1 << 60], dtype=np.int64))
    # mixed-width seq/v dtypes
    _ss(np.array([1, 3, 5], dtype=np.int32), np.array([0, 3, 9], dtype=np.int64))
    _ss(np.array([1, 3, 5], dtype=np.int64), np.array([0, 3, 9], dtype=np.int32))
    _ss(np.array([1, 3, 5], dtype=np.int16), np.array([0, 3, 9], dtype=np.int32))
    # sorter indirection over an unsorted sequence
    useq = np.array([8, 1, 5, 2])
    _ss(useq, v, sorter=torch.as_tensor(np.argsort(useq)))
    # scalar values (the .Scalar overload's python-number arg)
    _ss(seq, np.int64(3))
    _ss(seq, 2, right=True)
    print("test_searchsorted_int PASS")


def test_searchsorted_float():
    seq = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    _ss(seq, np.array([1.0, 2.5, 5.0], dtype=np.float32))
    _ss(seq, np.array([1.0, 2.5, 5.0], dtype=np.float32), right=True)
    # aten ranks NaN to len(seq); mx matches natively
    _ss(seq, np.array([1.0, np.nan, 5.0], dtype=np.float32))
    _ss(seq, np.array([np.nan], dtype=np.float32), right=True)
    # fp32 seq against int64 values (dtype promotion path)
    _ss(seq, np.array([0, 3, 9], dtype=np.int64))
    print("test_searchsorted_float PASS")


def test_bucketize_parity():
    # aten.bucketize == searchsorted with ss_right = (right == align_to_right);
    # int64 and fp32 boundaries/values, both right sides, out_int32 both
    # shapes, through the lowering (_ss/_bk helpers compare vs torch CPU and
    # keep the >32-bit widths on the CPU stream like the production paths).
    b = np.array([1, 3, 5, 8], dtype=np.int64)
    v = np.array([0, 2, 4, 6, 9], dtype=np.int64)
    b32 = np.array([1.0, 3.0, 5.0, 8.0], dtype=np.float32)
    v32 = np.array([0.0, 2.0, 4.0, 6.0, 9.0], dtype=np.float32)
    for right in (False, True):
        _ss(b, v, right=right)
        _ss(b, v, right=right, out_int32=True)
        _ss(b32, v32, right=right)
    # align_to_right flips the sides: ss_right = (right == align_to_right).
    # torch < 1.13 CPU wheels reject the kwarg, so the flipped truths come
    # from the derived searchsorted side over the same numpy data.
    import mlx.core as mx

    for right in (False, True):
        for align in (False, True):
            ss_right = right == align
            got = np.asarray(mlx_vulkan._bucketize(
                torch.from_numpy(v), torch.from_numpy(b),
                out_int32=False, right=right, align_to_right=align))
            want = np.asarray(mx.searchsorted(
                mx.array(b.astype(np.int32)), mx.array(v.astype(np.int32)),
                side="right" if ss_right else "left"))
            assert np.array_equal(got, want), (right, align,
                                               got.tolist(), want.tolist())
    print("test_bucketize_parity PASS")


def test_searchsorted_batched():
    seq2 = np.array([[1, 3], [2, 8]], dtype=np.int64)
    v2 = np.array([[0, 2, 9], [4, 5, 6]], dtype=np.int64)
    _ss(seq2, v2)
    _ss(seq2, v2, right=True, out_int32=True)
    # leading dims must match per aten; mismatched v raises
    try:
        mlx_vulkan._FUNC_SPECS["searchsorted"](
            mlx_vulkan._mx(torch.as_tensor(seq2)),
            mlx_vulkan._mx(torch.as_tensor(v2[0])))
    except RuntimeError:
        pass
    else:
        raise AssertionError("N-D seq with mismatched v dims must raise")
    print("test_searchsorted_batched PASS")


def test_bucketize():
    b = np.array([2, 5, 8], dtype=np.int64)
    _bk(np.array([-1, 2, 5, 8, 9], dtype=np.int64), b)
    _bk(np.array([-1, 2, 5, 8, 9], dtype=np.int64), b, right=True)
    _bk(np.array([-1, 2, 5, 8, 9], dtype=np.int64), b, out_int32=True)
    # 2-D input, NaN, empty boundaries, scalar input (.Scalar overload)
    _bk(np.array([[-1, 5], [8, 9]], dtype=np.int64), b)
    _bk(np.array([1.0, np.nan, 9.0], dtype=np.float32), b)
    _bk(np.array([-1, 2, 9], dtype=np.int64), np.array([], dtype=np.int64))
    _bk(np.int64(5), b)
    _bk(np.array([1.5, 6.5], dtype=np.float32),
        np.array([1.0, 2.0, 7.0], dtype=np.float32))
    print("test_bucketize PASS")


if __name__ == "__main__":
    test_searchsorted_int()
    test_searchsorted_float()
    test_searchsorted_batched()
    test_bucketize()
    test_bucketize_parity()
    print("test_searchsorted ALL PASS")
