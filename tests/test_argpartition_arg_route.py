"""R64: ArgPartition's negative-kth route - the index permutation legs.

The omarchy arg-partition selection kernel (partition_smallk_arg) answers
mx.argpartition with a negative kth in one dispatch where the sort path
spent about ten. The partition contract it must satisfy: the last k
positions of the index permutation hold exactly the k largest values' row
indices (the set, order-insensitive - the MoE router consumes the set
through an order-independent weighted sum), the leading positions hold the
remaining indices exactly once (the full permutation), and the values at
the selected indices match numpy's selection.
"""
import numpy as np


def _check(row, k):
    try:
        import mlx.core as mx
    except ImportError:
        import pytest

        pytest.skip("mlx unavailable")
    ref = np.argpartition(row, -k)
    got = np.array(mx.argpartition(mx.array(row), -k))
    # the permutation property: every row index exactly once
    assert sorted(got.tolist()) == list(range(len(row))), (got, row)
    # the partition property: nothing left of the boundary larger than the
    # value at the boundary, and the boundary holds the k-th largest value
    vals = row[got]
    boundary = len(row) - k
    assert vals[:boundary].max(initial=-np.inf) <= vals[boundary:].min(), vals
    assert vals[boundary] == np.sort(row)[-k], (vals[boundary], np.sort(row)[-k])
    # the tail set equals numpy's tail set (order-insensitive), and the
    # selected values match numpy's selection
    assert sorted(row[np.sort(ref[-k:])].tolist()) == sorted(
        row[np.sort(got[-k:])].tolist()), (got, ref)
    assert sorted(row[got[-k:]].tolist()) == sorted(
        row[ref[-k:]].tolist()), (got, ref, row)


def test_argpartition_negative_kth_router_row():
    """The router's own shape: 256 experts, top-8, fp32, ties included."""
    rng = np.random.default_rng(7)
    row = rng.standard_normal(256).astype(np.float32)
    _check(row, 8)
    # a row with heavy ties (quantized-style repeated scores)
    row_t = np.round(rng.standard_normal(256) * 2).astype(np.float32) / 2
    _check(row_t, 8)
    # wEK's tie repro: the threshold-tied values must sit at the boundary,
    # so a[n-k] is the k-th largest (the backfill lands before candidates)
    row_w = np.array([3.0, 1.0, 2.0, 2.0, 0.0], dtype=np.float32)
    _check(row_w, 2)


def test_argpartition_negative_kth_shapes_and_dtypes():
    """Rows across the gate's envelope plus bf16, all top-k sets correct."""
    try:
        import mlx.core as mx
    except ImportError:
        import pytest

        pytest.skip("mlx unavailable")
    rng = np.random.default_rng(3)
    for n in (17, 64, 256, 2048):
        for k in (1, 4, 8, 40):
            if k >= n:
                continue
            row = rng.standard_normal(n).astype(np.float32)
            _check(row, k)
    row = rng.standard_normal(512).astype(np.float32)
    bf = mx.array(row).astype(mx.bfloat16)
    got = np.array(mx.argpartition(bf, -8))
    assert sorted(got.tolist()) == list(range(512))
    bf_f32 = np.array(bf.astype(mx.float32))
    vals = bf_f32[got[-8:]]
    assert vals.min() >= bf_f32[got[:-8]].max() - 0.02


def test_wide_argpartition_small_k_and_argsort_correctness():
    """Wide rows (> 1024): ArgPartition hits PartitionSmallKArg and ArgSort sorts fully."""
    try:
        import mlx.core as mx
    except ImportError:
        import pytest

        pytest.skip("mlx unavailable")
    rng = np.random.default_rng(19)
    # Wide ArgPartition across f32, f16, bf16 (with ties)
    for n in (2048, 4096):
        row = rng.standard_normal(n).astype(np.float32)
        for k in (1, 8, 64, 256):
            _check(row, k)
        row_ties = np.round(rng.standard_normal(n) * 4).astype(np.float32) / 4
        _check(row_ties, 8)
        for dt in (mx.float16, mx.bfloat16):
            a = mx.array(row).astype(dt)
            a_f32 = np.array(a.astype(mx.float32))
            got = np.array(mx.argpartition(a, -8))
            assert sorted(got.tolist()) == list(range(n))
            vals = a_f32[got]
            assert vals[:-8].max() <= vals[-8:].min()
            assert vals[-8] == np.sort(a_f32)[-8]
    # Wide ArgSort (kth = -1 in eval_gpu) must run the full sort, not PartitionSmallKArg
    for dt in (mx.float32, mx.float16, mx.bfloat16):
        a = mx.array(rng.standard_normal((2, 2048)).astype(np.float32)).astype(dt)
        idx = np.array(mx.argsort(a, axis=-1))
        a_f32 = np.array(a.astype(mx.float32))
        for r in range(2):
            assert sorted(idx[r].tolist()) == list(range(2048))
            sorted_vals = a_f32[r][idx[r]]
            assert np.all(sorted_vals[:-1] <= sorted_vals[1:])
