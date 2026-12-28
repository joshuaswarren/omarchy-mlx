#!/usr/bin/env python3
"""Q-72 index-dtype audit: every mx.take / mx.take_along_axis / argsort-fed
gather site in mlx_vulkan.py feeds an int32 index. The omarchy index
kernels are i32; mx.argsort/mx.argmax emit uint32 and numpy-built index
arrays arrive int64, so each site casts or provably produces int32.

The take/take_along_axis wrappers record the index dtype of every gather
each lowering performs and assert int32. Sites that gather through
array.__getitem__ (masked_select, masked_scatter_backward, the
embedding_bag mode-2 argmax index) bypass the wrappers, so they get a
parity check against the aten reference instead.

Runs under plain python3 (no pytest needed) or pytest.
Requires torch + mlx on the path; run from this directory or set
PYTHONPATH to it.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import mlx.core as mx
import mlx_vulkan


def _np(a):
    return np.array(a)


class _TakeDtypeProbe:
    """Wrap mx.take/mx.take_along_axis and record the index dtype of
    every gather that runs while the probe is active."""

    def __init__(self):
        self.dtypes = []
        self.calls = 0
        self._take = mx.take
        self._taa = mx.take_along_axis

    def __enter__(self):
        probe = self

        def take(a, indices, *ar, **kw):
            probe.calls += 1
            if isinstance(indices, mx.array):
                probe.dtypes.append(indices.dtype)
            return probe._take(a, indices, *ar, **kw)

        def take_along_axis(a, indices, *ar, **kw):
            probe.calls += 1
            if isinstance(indices, mx.array):
                probe.dtypes.append(indices.dtype)
            return probe._taa(a, indices, *ar, **kw)

        mx.take = take
        mx.take_along_axis = take_along_axis
        return self

    def __exit__(self, *exc):
        mx.take = self._take
        mx.take_along_axis = self._taa
        return False

    def assert_int32(self, name):
        assert self.calls > 0, f"{name}: no gathers observed"
        bad = [str(d) for d in self.dtypes if d != mx.int32]
        assert not bad, f"{name}: non-int32 gather index dtypes {bad}"


def _run_probed(name, fn, *args, **kw):
    with _TakeDtypeProbe() as probe:
        out = fn(*args, **kw)
        mx.eval(out if isinstance(out, (list, tuple)) else (out,))
    probe.assert_int32(name)
    return out


def test_q72_gather_index_dtypes():
    T = mlx_vulkan.ATEN_TABLE
    rng = np.random.RandomState(0)

    # _sort / _argsort / _msort: argsort uint32 -> cast inside _sort_idx
    x = mx.array(rng.randn(4, 6).astype(np.float32))
    _run_probed("sort", T["sort"], x, -1, False)
    _run_probed("msort", T["msort"], x)

    # _median / _median_dim: argsort uint32 mid index
    _run_probed("median dim", T["median.dim"], x, 1, False)

    # _nanmedian: lexsort chain + dim branch argsorts
    xn = mx.array(np.array([[1.0, np.nan, 2.0], [0.5, -2.0, 0.5]],
                           dtype=np.float32))
    _run_probed("nanmedian flat", T["nanmedian"], xn)
    _run_probed("nanmedian dim", T["nanmedian.dim"], xn, 1, False)

    # _nanquantile: argsort compress order
    _run_probed("nanquantile", T["nanquantile"], xn,
                torch.tensor([0.25, 0.5, 0.75]), "linear")

    # _unique_dim: lexsort argsort + bpos/rev argsort chains
    xi = mx.array(np.array([[3, 1, 3], [1, 3, 1], [3, 1, 3]],
                          dtype=np.int64))
    _run_probed("unique_dim", T["unique_dim"], xi, 0, True, True, True)

    # _unique_consecutive: order argsort -> kept index
    _run_probed("unique_consecutive", T["unique_consecutive"],
                xi.reshape(-1), True, True, 0)

    # _max_unpool: order/epos argsort indices
    vals = torch.tensor([1.0, 2.0, 3.0, 4.0])
    idx = torch.tensor([0, 2, 5, 7], dtype=torch.int64)
    _run_probed("max_unpool2d", T["max_unpool2d"], vals, idx, [8])

    # _pool_gather: numpy-built window index arrays (int64 provenance)
    x4 = mx.array(rng.randn(2, 3, 6, 6).astype(np.float32))
    _run_probed("max_pool2d", T["max_pool2d"], x4, 2)
    _run_probed("avg_pool2d", T["avg_pool2d"], x4, 2)
    _run_probed("adaptive_max_pool2d", T["adaptive_max_pool2d"], x4, [3, 3])
    _run_probed("fractional_max_pool2d", T["fractional_max_pool2d"],
                x4, 2, [3, 3], mx.array(rng.rand(2).astype(np.float32)))

    # _grid_sampler: _gs_idx keeps the int64 probe dtype -> lin cast
    grid = mx.array(rng.uniform(-1, 1, (2, 4, 5, 2)).astype(np.float32))
    _run_probed("grid_sampler_2d", T["grid_sampler_2d"],
                x4[:, :, :4, :5], grid, 0, 0, False)
    _run_probed("grid_sampler_2d cubic", T["grid_sampler_2d"],
                x4[:, :, :4, :5], grid, 2, 1, True)

    # _lu_perm_rows: numpy int64 permutation -> mx index
    lu = torch.tensor([[2.0, 1.0], [0.5, 1.5]])
    piv = torch.tensor([2, 2], dtype=torch.int32)
    b = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    _run_probed("linalg_lu_solve", T["linalg_lu_solve"], lu, piv, b)

    # _repeat_interleave / _take / _index_select: always-int32 sanity
    _run_probed("take", T["take"], x, torch.tensor([0, 5, 11]))
    _run_probed("index_select", T["index_select"], x, 1,
                torch.tensor([0, 2]))
    _run_probed("gather", T["gather"], x, 1,
                torch.tensor([[0, 1, 2, 3, 4, 5]] * 4))
    print("test_q72_gather_index_dtypes PASS")


def test_q72_getitem_gather_parity():
    """The __getitem__ gather sites (argsort/argmax results used as
    subscripts) bypass the mx.take wrappers; cover them by parity."""
    T = mlx_vulkan.ATEN_TABLE

    # _masked_select: sel = argsort(key)[:k] -> x.reshape(-1)[sel]
    x = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    m = torch.tensor([[True, False, True], [False, True, False]])
    got = T["masked_select"](x, m)
    assert np.array_equal(_np(got), torch.masked_select(x, m).numpy())

    # _masked_scatter_backward: pos = argsort(...)[:cnt] -> g[pos]
    g = torch.tensor([1.0, 2.0])
    ref = torch.ops.aten.masked_scatter_backward(
        g, m.reshape(-1), list(x.shape))
    got = T["masked_scatter_backward"](g, m.reshape(-1), list(x.shape))
    assert np.array_equal(_np(got), ref.numpy()), (_np(got), ref.numpy())

    # _embedding_bag mode=2: argp argmax -> idx.astype(int32)[argp]
    w = torch.tensor(np.arange(40, dtype=np.float32).reshape(10, 4))
    ind = torch.tensor([0, 1, 3, 3, 7, 2], dtype=torch.int64)
    off = torch.tensor([0, 3], dtype=torch.int64)
    got = T["_embedding_bag"](w, ind, off, False, 2, False, None, False, -1)
    ref = torch.ops.aten._embedding_bag(w, ind, off, False, 2, False,
                                        None, False, -1)
    for g_, r_ in zip(got, ref):
        assert np.allclose(_np(g_), r_.numpy()), (_np(g_), r_.numpy())
    print("test_q72_getitem_gather_parity PASS")


def test_q72_index_boundary_ops():
    """The aten-boundary index ops route through _int_index, which has
    always cast to int32; keep the contract honest."""
    T = mlx_vulkan.ATEN_TABLE
    x = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    # a torch int64 index (the aten default) must lower and match
    i64 = torch.tensor([1, 0], dtype=torch.int64)
    got = T["index_select"](x, 0, i64)
    assert np.array_equal(_np(got), torch.index_select(x, 0, i64).numpy())
    got = T["take"](x, i64)
    assert np.array_equal(_np(got), torch.take(x, i64).numpy())
    got = T["gather"](x, 0, torch.tensor([[1, 0], [0, 1]],
                                          dtype=torch.int64))
    assert np.array_equal(
        _np(got), torch.gather(x, 0, torch.tensor([[1, 0], [0, 1]])).numpy())
    print("test_q72_index_boundary_ops PASS")


if __name__ == "__main__":
    for name, fn in sorted(
            (k, v) for k, v in globals().items()
            if k.startswith("test_") and callable(v)):
        fn()
    print("ALL PASS")
