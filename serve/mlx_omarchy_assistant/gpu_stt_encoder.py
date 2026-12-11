# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Fewer-dispatch Conformer encoder for the GPU speech-recognition worker.

The mlx-audio Conformer issues ~30-35 eager primitives per block. On the
Honeykrisp/Asahi path every primitive pays a ~150us submit turnaround, so
the 24-layer Parakeet encoder spends most of its ~116ms request wall in
submit overhead for a few milliseconds of real compute (R42 probe, jwm2:
151.7us/dispatch; encoder wall 97.4ms at T=500, 139.5ms at T=1250).

This module produces the same encoder output with fewer dispatches per
block:

- q/k/v come from one fused ``matmul + add`` whose output is
  ``[q | q | k | v]`` for the first two blocks of columns; each element is
  the same dot product plus the same bias the reference computes in three
  linears. Exact. (``mx.addmm`` is avoided: it is ~6x slower than
  ``matmul + add`` on these bf16 shapes on M2.)
- ``rel_shift`` for the worker shape (pos length ``2*T-1``, crop to ``T``)
  is one ``take_along_axis``: ``out[t, j] = in[t, j-t+(T-1)]``. The pad
  chain stays for any other shape. Exact.
- eval-mode BatchNorm is folded into the depthwise conv weights and bias
  (``w' = w*s``, ``b' = (b - mean)*s + beta``), evaluated once. Equivalent
  up to bf16 rounding order.
- the ``0.5 *`` feed-forward residual scale is folded into the second
  linear's weight and bias (same equivalence class as the BN fold).

``tests/test_serve_assistant_gpu_stt_encoder.py`` asserts the output
matches the reference Conformer on a real tiny model, and the A/B receipt
on jwm2 pins token equality on the production checkpoint.
"""

from __future__ import annotations

# In "auto" mode the fast encoder is used only for mel inputs at or below
# this many frames. The jwm2 A/B sweep (R42, head d6d1c3928) measured the
# fast path faster through T=1500 (-9.0% at T=352 to -2.2% at T=1500) and
# slower from T=2000 (+0.3%), so the gate sits a little above the last
# winning point and well below the first losing one.
AUTO_MAX_MEL_FRAMES = 1536


def supports(model: object) -> bool:
    """True only for a rel_pos dw_striding Conformer we can rewrite exactly."""
    encoder = getattr(model, "encoder", None)
    layers = getattr(encoder, "layers", None)
    if not layers:
        return False
    block = layers[0]
    conv = getattr(block, "conv", None)
    attn = getattr(block, "self_attn", None)
    return (
        getattr(encoder, "pos_enc", None) is not None
        and hasattr(getattr(encoder, "pre_encode", None), "out")
        and attn is not None
        and hasattr(attn, "linear_pos")
        and hasattr(attn, "pos_bias_u")
        and conv is not None
        and hasattr(conv, "depthwise_conv")
        and hasattr(conv, "batch_norm")
    )


def _prep(encoder):
    """Compute the fused/folded constants once; cached on the encoder."""
    import mlx.core as mx

    prep = getattr(encoder, "_w70_fast", None)
    if prep is not None:
        return prep

    def _bias(linear, dim):
        # use_bias=False configs (e.g. parakeet-tdt-0.6b-v3) have no .bias;
        # an explicit zeros bias is exact under the fused matmul + add.
        b = getattr(linear, "bias", None)
        if b is None:
            return mx.zeros((dim,), dtype=linear.weight.dtype)
        return b

    prep = {"layers": []}
    for block in encoder.layers:
        attn = block.self_attn
        n_feat = attn.n_head * attn.head_dim

        w_cat = mx.concatenate(
            [attn.linear_q.weight, attn.linear_q.weight,
             attn.linear_k.weight, attn.linear_v.weight],
            axis=0,
        )
        b_cat = mx.concatenate(
            [_bias(attn.linear_q, n_feat), _bias(attn.linear_q, n_feat),
             _bias(attn.linear_k, n_feat), _bias(attn.linear_v, n_feat)],
            axis=0,
        )

        conv = block.conv
        bn = conv.batch_norm
        scale = bn.weight * mx.rsqrt(bn.running_var + bn.eps)
        dw = conv.depthwise_conv
        dw_w = dw.weight * scale.reshape(-1, 1, 1)
        dw_b = (_bias(dw, n_feat) - bn.running_mean) * scale + bn.bias

        # pos_bias_u/v are per-head constants broadcast over (batch, t_q);
        # after the [q|q|k|v] split that is a pure per-column constant, so
        # fold them into the fused q-segment biases: two fewer dispatches
        # per block, exact by the same rounding class as the bias concat.
        q_cols = n_feat  # one q segment width; qukv = [q|q|k|v]
        pos_u = attn.pos_bias_u.reshape(-1).astype(b_cat.dtype)
        pos_v = attn.pos_bias_v.reshape(-1).astype(b_cat.dtype)
        b_cat = mx.concatenate([
            b_cat[:q_cols] + pos_u,
            b_cat[q_cols:2 * q_cols] + pos_v,
            b_cat[2 * q_cols:],
        ])

        prep["layers"].append(
            {
                "w_cat": w_cat.astype(attn.linear_q.weight.dtype),
                "b_cat": b_cat.astype(attn.linear_q.weight.dtype),
                "dw_w": dw_w.astype(dw.weight.dtype),
                "dw_b": dw_b.astype(dw.weight.dtype),
                "ff1_w2": block.feed_forward1.linear2.weight * 0.5,
                "ff1_b2": _bias(block.feed_forward1.linear2, n_feat) * 0.5,
                "ff2_w2": block.feed_forward2.linear2.weight * 0.5,
                "ff2_b2": _bias(block.feed_forward2.linear2, n_feat) * 0.5,
            }
        )
    mx.eval(prep["layers"])
    encoder._w70_fast = prep
    return prep


def fast_conformer_encode(encoder, mel, lengths=None):
    """Conformer output equivalent to ``encoder(mel, lengths)``.

    ``mel`` is ``[B, T, feat_in]``; no attention mask and no cache, which
    is the worker's request shape.
    """
    import mlx.core as mx

    prep = _prep(encoder)
    x = mel
    if lengths is None:
        lengths = mx.full((x.shape[0],), x.shape[-2], dtype=mx.int64)

    x, out_lengths = encoder.pre_encode(x, lengths)

    pe = encoder.pos_enc
    input_len = x.shape[1]
    if input_len > pe.max_len:
        pe.max_len = input_len + 1
        pe.calculate_pe()
    buffer_len = pe._pe.shape[1]
    start = buffer_len // 2 - (input_len - 1)
    end = buffer_len // 2 + (input_len - 1) + 1
    pos_emb = pe._pe[:, start:end].astype(x.dtype)
    x = x * pe.scale

    pos_len = pos_emb.shape[1]
    t_q = x.shape[1]
    shift_idx = None
    if pos_len == 2 * t_q - 1:
        cols = mx.arange(t_q)
        shift_idx = cols.reshape(1, t_q) - cols.reshape(t_q, 1) + (t_q - 1)
    for block, lp in zip(encoder.layers, prep["layers"]):
        attn = block.self_attn
        n_head, head_dim = attn.n_head, attn.head_dim
        n_feat = n_head * head_dim
        batch = x.shape[0]

        h = block.feed_forward1.activation(
            block.feed_forward1.linear1(block.norm_feed_forward1(x))
        )
        x = x + (h @ lp["ff1_w2"].T + lp["ff1_b2"])

        qukv = block.norm_self_att(x) @ lp["w_cat"].T + lp["b_cat"]
        q1, q2, k, v = mx.split(qukv, 4, axis=-1)
        q_u = q1.reshape(batch, t_q, n_head, head_dim).transpose(0, 2, 1, 3)
        q_v = q2.reshape(batch, t_q, n_head, head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(batch, t_q, n_head, head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(batch, t_q, n_head, head_dim).transpose(0, 2, 1, 3)

        p = attn.linear_pos(pos_emb).reshape(
            1, pos_len, n_head, head_dim
        ).transpose(0, 2, 1, 3)

        bd = mx.matmul(q_v, p.swapaxes(-2, -1))
        k_len = k.shape[-2]
        if shift_idx is not None and k_len == t_q and bd.shape[-1] == pos_len:
            idx = mx.broadcast_to(
                shift_idx.reshape(1, 1, t_q, t_q),
                (batch, n_head, t_q, t_q),
            )
            bd = mx.take_along_axis(bd, idx, axis=-1) * attn.scale
        else:
            bd = mx.pad(bd, [(0, 0)] * (bd.ndim - 1) + [(1, 0)])
            bd = bd.reshape(batch, n_head, pos_len + 1, t_q)
            bd = bd[:, :, 1:, :].reshape(batch, n_head, t_q, pos_len)
            bd = bd[:, :, :, :k_len] * attn.scale

        o = mx.fast.scaled_dot_product_attention(
            q_u, k, v, scale=attn.scale, mask=bd
        )
        o = o.transpose(0, 2, 1, 3).reshape(batch, t_q, n_feat)
        x = x + attn.linear_out(o)

        h = block.conv.pointwise_conv1(block.norm_conv(x))
        h = _glu(h)
        h = mx.conv1d(
            h, lp["dw_w"], stride=1,
            padding=lp["dw_w"].shape[1] // 2, groups=n_feat,
        )
        h = h + lp["dw_b"]
        h = h * mx.sigmoid(h)
        h = block.conv.pointwise_conv2(h)
        x = x + h

        h = block.feed_forward2.activation(
            block.feed_forward2.linear1(block.norm_feed_forward2(x))
        )
        x = x + (h @ lp["ff2_w2"].T + lp["ff2_b2"])

        x = block.norm_out(x)

    return x, out_lengths


def _glu(x):
    """glu(x, axis=-1): first half times sigmoid of the second half."""
    import mlx.core as mx

    a, b = mx.split(x, 2, axis=-1)
    return a * mx.sigmoid(b)
