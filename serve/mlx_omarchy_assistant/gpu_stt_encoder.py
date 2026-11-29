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

- q/k/v come from one fused ``addmm`` whose output is ``[q | q | k | v]``
  for the first two blocks of columns; each element is the same dot
  product plus the same bias the reference computes in three linears.
  Exact.
- ``rel_shift`` plus its trailing ``[:, :, :, :k]`` crop is one ``mx.take``
  on the flattened (t, l) plane with a precomputed index table per shape.
  The reference pad/reshape/slice/reshape chain is a fixed permutation.
  Exact.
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
        # an explicit zeros bias is exact under addmm.
        b = getattr(linear, "bias", None)
        if b is None:
            return mx.zeros((dim,), dtype=linear.weight.dtype)
        return b

    prep = {"layers": [], "shift": {}}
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


def _rel_shift_index(t_q, pos_len, k_seq):
    """Flat (t', l') gather indices fusing pad/reshape/slice/reshape + crop.

    The reference pads the last dim by one zero column, reshapes (T, L+1)
    to (L+1, T), drops the first row, reshapes to (T, L) and crops to
    ``:k_seq``. Reshapes relayout row-major, so the output flat index is
    ``fo = i * pos_len + j``, which reads padded row
    ``r = fo // t_q + 1``, column ``c = fo % t_q`` of the (L+1, T) plane --
    i.e. padded flat index ``fp = r * t_q + c``. Against the unpadded
    input ``out[i, j] = x[fp // (L + 1), fp % (L + 1) - 1]`` with zeros
    where ``fp % (L + 1) == 0``.
    """
    import numpy as np

    fo = np.arange(t_q)[:, None] * pos_len + np.arange(k_seq)[None, :]
    fp = (fo // t_q + 1) * t_q + fo % t_q
    t_idx = fp // (pos_len + 1)
    l_idx = fp % (pos_len + 1)
    keep = (t_idx < t_q) & (l_idx > 0)
    idx = (t_idx * pos_len + (l_idx - 1)).clip(min=0)
    return idx.astype(np.int64), keep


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
    key = (t_q, pos_len)
    shift = prep["shift"].get(key)
    if shift is None:
        shift = _rel_shift_index(t_q, pos_len, t_q)
        prep["shift"][key] = shift
    idx, keep = shift
    idx = mx.array(idx)
    keep = mx.array(keep)

    for block, lp in zip(encoder.layers, prep["layers"]):
        attn = block.self_attn
        n_head, head_dim = attn.n_head, attn.head_dim
        n_feat = n_head * head_dim
        batch = x.shape[0]

        h = block.feed_forward1.activation(
            block.feed_forward1.linear1(block.norm_feed_forward1(x))
        )
        x = x + mx.addmm(lp["ff1_b2"], h, lp["ff1_w2"].T)

        qukv = mx.addmm(lp["b_cat"], block.norm_self_att(x), lp["w_cat"].T)
        q1, q2, k, v = mx.split(qukv, 4, axis=-1)
        q1 = q1.reshape(batch, t_q, n_head, head_dim) + attn.pos_bias_u
        q2 = q2.reshape(batch, t_q, n_head, head_dim) + attn.pos_bias_v
        q_u = q1.transpose(0, 2, 1, 3)
        q_v = q2.transpose(0, 2, 1, 3)
        k = k.reshape(batch, t_q, n_head, head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(batch, t_q, n_head, head_dim).transpose(0, 2, 1, 3)

        p = attn.linear_pos(pos_emb).reshape(
            1, pos_len, n_head, head_dim
        ).transpose(0, 2, 1, 3)

        bd = mx.matmul(q_v, p.swapaxes(-2, -1))
        bd = mx.take(bd.reshape(batch, n_head, -1), idx, axis=-1)
        bd = mx.where(keep[None, None], bd, 0) * attn.scale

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
        x = x + mx.addmm(lp["ff2_b2"], h, lp["ff2_w2"].T)

        x = block.norm_out(x)

    return x, out_lengths


def _glu(x):
    """glu(x, axis=-1): first half times sigmoid of the second half."""
    import mlx.core as mx

    a, b = mx.split(x, 2, axis=-1)
    return a * mx.sigmoid(b)
