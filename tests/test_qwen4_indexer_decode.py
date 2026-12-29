"""Decode checks for the vendored Qwen4 sparse-attention indexer."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

mx = pytest.importorskip("mlx.core")
models = pytest.importorskip("mlx_lm.models")
from mlx_lm.models.cache import BatchKVCache, KVCache


@pytest.fixture
def indexer(monkeypatch):
    vendor = Path(__file__).resolve().parents[1] / "scripts/vendor/mlx_lm_qwen4_exp/models"
    monkeypatch.setattr(models, "__path__", [str(vendor), *models.__path__])
    from mlx_lm.models.qwen4_exp.layers import QSAIndexer

    mx.random.seed(19)
    return QSAIndexer(SimpleNamespace(
        hidden_size=32, indexer_n_heads=4, indexer_kv_heads=1, indexer_head_dim=8,
        indexer_budget=8, indexer_compress_ratio=4, rms_norm_eps=1e-6, head_dim=8,
        partial_rotary_factor=0.5, rope_theta=10000,
    ))


def test_decode_only_normalizes_completed_blocks(indexer):
    cache = KVCache()
    ref = KVCache()
    # Zero padding takes the general path with identical block positions.
    ref.left_padding = mx.zeros((1,), dtype=mx.int32)
    norm = indexer.k_layernorm
    for step in range(16):
        x = mx.random.normal((1, 1, 32))
        expected = indexer(x, ref)
        indexer.k_layernorm = counted = Mock(wraps=norm)
        actual = indexer(x, cache)
        indexer.k_layernorm = norm
        assert counted.call_count == int((step + 1) % 4 == 0)
        if expected is None:
            assert actual is None
        else:
            for a, b in zip(actual, expected):
                assert mx.array_equal(a, b).item()
        assert mx.array_equal(cache.keys[..., :step + 1, :], ref.keys[..., :step + 1, :]).item()
        assert mx.array_equal(cache.values[..., 3:step + 1:4, :], ref.values[..., 3:step + 1:4, :]).item()

    # Replacing the token at a previous boundary must refresh its summary.
    cache.trim(1)
    ref.trim(1)
    x = mx.random.normal((1, 1, 32))
    for a, b in zip(indexer(x, cache), indexer(x, ref)):
        assert mx.array_equal(a, b).item()
    assert mx.array_equal(cache.values[..., 15, :], ref.values[..., 15, :]).item()


def test_padded_decode_and_chunk_still_write_summaries(indexer):
    cache = BatchKVCache([0, 1])
    norm = Mock(wraps=indexer.k_layernorm)
    indexer.k_layernorm = norm
    indexer(mx.random.normal((2, 5, 32)), cache)
    indexer(mx.random.normal((2, 1, 32)), cache)
    assert [call.args[0].shape[1] for call in norm.call_args_list] == [5, 1]



def test_sparse_decode_uses_partition_positions(indexer, monkeypatch):
    cache = KVCache()
    indexer(mx.random.normal((1, 12, 32)), cache)
    tokens, valid = indexer(mx.random.normal((1, 1, 32)), cache)
    assert tokens.dtype == mx.int32
    assert tokens.shape == valid.shape == (1, 1, 12)
    assert tokens[0, 0, 8].item() == 12
    assert valid[0, 0, 8:].tolist() == [True, False, False, False]
