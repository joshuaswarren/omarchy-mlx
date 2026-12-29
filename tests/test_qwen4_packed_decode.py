# SPDX-License-Identifier: MIT
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest

mx = pytest.importorskip("mlx.core")
base = pytest.importorskip("mlx_lm.models.base")


@pytest.mark.parametrize("bits,batch", [(4, 1), (4, 4), (8, 4)])
def test_qsa_selected_packed_rows_match_dense_mask(bits, batch):
    root = Path(__file__).resolve().parents[1]
    helper = root / "scripts/vendor/mlx_lm_qwen4_exp/models/qwen4_exp/_packed_attention.py"
    spec = spec_from_file_location("packed_attention_test", helper)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)

    dim, kv_heads, q_heads, length, selected = 256, 2, 16, 271, 30
    mx.random.seed(37)
    q = mx.random.normal((batch, q_heads, 1, dim)).astype(mx.bfloat16)
    k, v = (
        mx.quantize(
            mx.random.normal((batch, kv_heads, length + 7, dim)).astype(mx.bfloat16),
            group_size=64, bits=bits,
        )
        for _ in range(2)
    )
    # The logical cache length is shorter than its backing allocation.
    k, v = (tuple(a[:, :, :length] for a in t) for t in (k, v))
    tok = (mx.arange(selected)[None, None] * 17 + mx.arange(batch)[:, None, None]) % length
    valid = tok % 5 != 2
    mask = mx.put_along_axis(
        mx.zeros((batch, 1, length + 1), dtype=mx.bool_),
        mx.where(valid, tok, length), mx.array(True), axis=-1,
    )[:, None, :, :length]
    scale = dim**-0.5
    expected = base.quantized_scaled_dot_product_attention(
        mx.array(q), k, v, scale=scale, mask=mask, group_size=64, bits=bits
    )
    actual = module.selected_quantized_decode(
        q, k, v, tok, valid, scale=scale, group_size=64, bits=bits
    )
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert mx.allclose(actual, expected, atol=2e-3, rtol=8e-3).item()
