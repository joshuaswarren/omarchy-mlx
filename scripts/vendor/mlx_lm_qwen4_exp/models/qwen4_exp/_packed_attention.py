# SPDX-License-Identifier: MIT
import mlx.core as mx
from mlx_lm.models.base import quantized_scaled_dot_product_attention


def selected_quantized_decode(q, k, v, tok, valid, *, scale, group_size, bits):
    """Run QSA on just the selected packed rows from each sequence and KV head."""
    # Match the dense mask's key order for BF16 accumulation.
    order = mx.argsort(tok, axis=-1)
    idx = mx.take_along_axis(tok, order, axis=-1)[:, 0, None, :, None]
    valid = mx.take_along_axis(valid, order, axis=-1)
    gathered_k = tuple(mx.take_along_axis(x, idx, axis=2) for x in k)
    gathered_v = tuple(mx.take_along_axis(x, idx, axis=2) for x in v)
    return quantized_scaled_dot_product_attention(
        q, gathered_k, gathered_v, scale=scale, mask=valid[:, None],
        group_size=group_size, bits=bits,
    )
