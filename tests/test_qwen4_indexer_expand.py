"""Exercise the vendored Qwen4 indexer with and without the Vulkan binding."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def indexer(monkeypatch):
    models = pytest.importorskip("mlx_lm.models")
    mx = pytest.importorskip("mlx.core")
    vendor = (
        Path(__file__).resolve().parents[1] / "scripts/vendor/mlx_lm_qwen4_exp/models"
    )
    monkeypatch.setattr(models, "__path__", [str(vendor), *models.__path__])
    spec = importlib.util.spec_from_file_location(
        "vendor_layers", vendor / "qwen4_exp/layers.py"
    )
    layers = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(layers)
    mx.random.seed(0)
    model = layers.QSAIndexer(
        SimpleNamespace(
            indexer_n_heads=1,
            indexer_head_dim=4,
            indexer_budget=8,
            indexer_compress_ratio=4,
            hidden_size=8,
            indexer_kv_heads=1,
            rms_norm_eps=1e-6,
            head_dim=4,
            partial_rotary_factor=1.0,
            rope_theta=10000,
        )
    )
    model.eval()
    return mx, model


@pytest.mark.parametrize(
    "size,mode",
    [
        (9, "decode"),
        (12, "decode"),
        (13, "decode"),
        (13, "prefill"),
        (13, "padded"),
        (13, "batched"),
        (13, "training"),
        (8, "within_budget"),
    ],
)
def test_indexer_expand_matches_composition(indexer, monkeypatch, size, mode):
    mx, model = indexer
    np = pytest.importorskip("numpy")
    query_len = 2 if mode == "prefill" else 1
    batch = 2 if mode == "batched" else 1
    x = mx.ones((batch, query_len, 8))
    # Equal block keys exercise ties; the fallback fixes the expected partition order.
    cache = SimpleNamespace(
        offset=size - query_len, values=mx.ones((batch, 1, size, 4))
    )
    if mode == "padded":
        cache.offset = mx.array([size - 2])
        cache.left_padding = mx.array([1])
    if mode == "training":
        model.train()
    monkeypatch.setattr(model, "_update_cache", lambda *args: cache.values[:, 0])
    monkeypatch.delattr(mx.fast, "indexer_expand", raising=False)
    expected = model(x, cache)
    calls = []

    def expand(scores, top, offset, kv_len, ratio):
        calls.append((offset, kv_len, ratio))
        scores, top = np.array(scores), np.array(top)
        picked = np.take_along_axis(scores, top, axis=-1) > -np.inf
        blocks = np.concatenate([top, np.array([[[(offset + 1) // ratio]]])], axis=-1)
        rows = (blocks[..., None] * ratio + np.arange(ratio)).reshape(1, 1, -1)
        picked = np.concatenate([picked, np.ones((1, 1, 1), dtype=bool)], axis=-1)
        return [
            mx.array(np.minimum(rows, kv_len - 1), dtype=mx.int32),
            mx.array(np.repeat(picked, ratio, axis=-1) & (rows < kv_len)),
        ]

    monkeypatch.setattr(mx.fast, "indexer_expand", expand, raising=False)
    actual = model(x, cache)
    assert calls == ([(size - 1, size, 4)] if mode == "decode" else [])
    if expected is None:
        assert actual is None
    else:
        assert isinstance(actual, tuple)
        for got, want in zip(actual, expected, strict=True):
            assert got.dtype == want.dtype
            assert mx.array_equal(got, want).item()
