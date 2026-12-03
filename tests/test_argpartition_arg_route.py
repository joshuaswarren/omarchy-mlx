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
            row = rng.standard_normal(n).astype(np.float32)
            _check(row, k)
    row = rng.standard_normal(512).astype(np.float32)
    bf = mx.array(row).astype(mx.bfloat16)
    got = np.array(mx.argpartition(bf, -8))
    assert sorted(got.tolist()) == list(range(512))
    vals = np.array(bf[got[-8:]].astype(mx.float32))
    assert vals.min() >= np.array(bf[got[:-8]].astype(mx.float32)).max() - 0.02
