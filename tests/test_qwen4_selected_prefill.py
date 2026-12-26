# SPDX-License-Identifier: MIT
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")
models = pytest.importorskip("mlx_lm.models")


@pytest.fixture
def layers(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    vendor = root / "scripts/vendor/mlx_lm_qwen4_exp/models"
    monkeypatch.setattr(models, "__path__", [str(vendor), *models.__path__])
    spec = spec_from_file_location("qwen4_prefill_test_layers", vendor / "qwen4_exp/layers.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("bits", [None, 4, 8])
def test_batched_selected_prefill_tiles_mask_and_scores(layers, monkeypatch, bits):
    b, heads, kv_heads, rows, kv_len, d = 4, 16, 2, 7, 97, 64
    mx.random.seed(57)
    q = mx.random.normal((b, heads, rows, d))
    k = mx.random.normal((b, kv_heads, kv_len, d))
    v = mx.random.normal(k.shape)
    tok = mx.random.randint(0, kv_len, (b, rows, 19))
    valid = (tok % 3 != 0) | (mx.arange(tok.shape[-1]) == 0)
    cache = SimpleNamespace()
    if bits is not None:
        k, v = (mx.quantize(x, group_size=64, bits=bits) for x in (k, v))
        cache = SimpleNamespace(bits=bits, group_size=64)
    scale = d**-0.5
    reference = layers.scaled_dot_product_attention(
        mx.array(q), k, v, cache=cache, scale=scale,
        mask=layers._key_mask(tok, valid, kv_len),
    )
    mx.eval(reference)

    calls = []
    key_mask = layers._key_mask

    def record_mask(tile_tok, tile_valid, length):
        calls.append(tile_tok.shape[1])
        return key_mask(tile_tok, tile_valid, length)

    monkeypatch.setattr(layers, "_key_mask", record_mask)
    monkeypatch.setattr(layers, "_QSA_SCORE_BYTES", 4 * b * heads * kv_len * 3)
    actual = layers._selected_prefill(
        q, k, v, tok, valid, kv_len=kv_len, cache=cache, scale=scale
    )
    assert calls == [3, 3, 1]
    assert actual.shape == q.shape and actual.dtype == q.dtype
    assert mx.allclose(actual, reference, atol=3e-5, rtol=3e-5).item()
