# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
import importlib
import sys
from types import ModuleType

import pytest

from tests.test_apply_mlxlm_series import _patched_mlx_lm


@pytest.fixture(scope="module")
def cache_module(tmp_path_factory):
    package = _patched_mlx_lm(tmp_path_factory.mktemp("batch-kv-filter"), "0.32.0")
    root = ModuleType("batch_kv_filter_pkg")
    root.__path__ = [str(package)]
    sys.modules[root.__name__] = root
    yield importlib.import_module(root.__name__ + ".models.cache")
    for name in list(sys.modules):
        if name == root.__name__ or name.startswith(root.__name__ + "."):
            del sys.modules[name]


def populated(cache_module, padding):
    mx = cache_module.mx
    cache = cache_module.BatchKVCache(padding)
    keys = mx.arange(len(padding) * 8, dtype=mx.float32).reshape(len(padding), 1, 4, 2)
    cache.update_and_fetch(keys, keys + 100)
    return cache


def test_identity_handoff_keeps_storage(cache_module):
    cache = populated(cache_module, [0, 2])
    state = cache.state
    cache.filter([0, 1])
    assert all(before is after for before, after in zip(state, cache.state))
    assert cache.offset_list == [4, 2]
    assert cache.left_padding_list == [0, 2]


@pytest.mark.parametrize("rows,padding,trim", [([1, 0], [1, 2], 1),
                                                ([0, 1], [1, 2], 1),
                                                ([1], [0, 2], 2)])
def test_host_rows_preserve_order_and_remove_common_padding(cache_module, rows, padding, trim):
    cache = populated(cache_module, padding)
    mx = cache_module.mx
    keys, values = cache.keys, cache.values
    cache.filter(rows)
    assert cache.size() == 4 - trim
    assert cache.offset_list == [4 - padding[row] for row in rows]
    assert cache.left_padding_list == [padding[row] - trim for row in rows]
    assert cache.left_padding.tolist() == cache.left_padding_list
    assert mx.array_equal(cache.keys, keys[rows][..., trim:, :]).item()
    assert mx.array_equal(cache.values, values[rows][..., trim:, :]).item()


def test_device_rows_and_invalidated_host_padding(cache_module):
    cache = populated(cache_module, [0, 0])
    mx = cache_module.mx
    cache.left_padding = mx.array([2, 1])
    assert cache.left_padding_list is None
    cache.filter(mx.array([1, 0]))
    assert cache.left_padding.tolist() == [0, 1]
    assert cache.left_padding_list == [0, 1]
    assert cache.offset.tolist() == [4, 4]
    assert cache.size() == 3
