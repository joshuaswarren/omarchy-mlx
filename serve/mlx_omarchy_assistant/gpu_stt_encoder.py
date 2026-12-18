# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Fewer-dispatch Conformer encoder for the GPU speech-recognition worker.

The mlx-audio Conformer issues ~30-35 eager primitives per block. On the
Honeykrisp/Asahi path every primitive pays a ~150us submit turnaround, so
the 24-layer Parakeet encoder spends most of its ~116ms request wall in
submit overhead for a few milliseconds of real compute (R42 probe, jwm2:
151.7us/dispatch; encoder wall 97.4ms at T=500, 139.5ms at T=1250).

This module produces the same encoder output with fewer dispatches per
block and faster per-dispatch math:

- q/k/v come from one fused ``matmul + add`` whose output is
  ``[q | q | k | v]``; each element is the same dot product plus the same
  bias the reference computes in three linears. Exact. (``mx.addmm`` is
  avoided: it is ~6x slower than ``matmul + add`` on these bf16 shapes on
  M2.)
- ``rel_shift`` for the worker shape (pos length ``2*T-1``, crop to ``T``)
  is one ``take_along_axis``: ``out[t, j] = in[t, j-t+(T-1)]``. The pad
  chain stays for any other shape. Exact.
- ``linear_pos`` runs once per request on the stacked weights of all
  blocks instead of once per block. Exact.
- ``attn.scale`` is folded into the q_v segment of the fused weights
  (``(s*W, s*b) -> s*(x@W.T + b)``), so the bd term comes out of the
  matmul already scaled. Exact.
- eval-mode BatchNorm is folded into the depthwise conv weights and bias
  (``w' = w*s``, ``b' = (b - mean)*s + beta``), evaluated once. Equivalent
  up to bf16 rounding order.
- the ``0.5 *`` feed-forward residual scale is folded into the second
  linear's weight and bias (same equivalence class as the BN fold).
- ``compute_dtype`` runs the GEMM-heavy sections (pre_encode, both
  feed-forwards, the conv section) in a lower precision. The worker
  passes ``mx.float16``: on the M2 Vulkan backend an fp16 GEMM moves half
  the bytes of fp32 at the same ~2.9 TFLOPS, while a bf16 GEMM runs at
  ~1.5 (R42, jwm2). The attention chain is not cast: the fp16 residual
  promotes it to fp32, which measured the same rate. A full-fp16 encoder
  and an fp16 sdpa each flipped one token in the 40-clip gate; this split
  flipped none. The default keeps the weight dtype and is unchanged.

``tests/test_serve_assistant_gpu_stt_encoder.py`` asserts the output
matches the reference Conformer on a real tiny model, and the A/B receipt
on jwm2 pins token equality on the production checkpoint.
"""

from __future__ import annotations

import math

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


def _bias(linear, dim):
    # use_bias=False configs (e.g. parakeet-tdt-0.6b-v3) have no .bias;
    # an explicit zeros bias is exact under the fused matmul + add.
    import mlx.core as mx

    b = getattr(linear, "bias", None)
    if b is None:
        return mx.zeros((dim,), dtype=linear.weight.dtype)
    return b


def _bias_as(module, w):
    import mlx.core as mx

    b = getattr(module, "bias", None)
    if b is None:
        return mx.zeros((w.shape[0],), dtype=w.dtype)
    return b.astype(w.dtype)


def _prep(encoder, compute_dtype):
    """Compute the fused/folded constants once; cached on the encoder
    per compute dtype."""
    import mlx.core as mx
    import mlx.nn as nn

    attn0 = encoder.layers[0].self_attn
    n_feat = attn0.n_head * attn0.head_dim
    cdt = compute_dtype or attn0.linear_q.weight.dtype

    cache = getattr(encoder, "_w70_fast_v2", None)
    if cache is None:
        cache = {}
        encoder._w70_fast_v2 = cache
    prep = cache.get(cdt)
    if prep is not None:
        return prep

    # one linear_pos GEMM for all blocks
    w_pos_all = mx.concatenate(
        [b.self_attn.linear_pos.weight for b in encoder.layers], axis=0
    )
    b_pos_all = mx.concatenate(
        [_bias(b.self_attn.linear_pos, n_feat) for b in encoder.layers],
        axis=0,
    )

    prep = {
        "layers": [],
        "w_pos_all": w_pos_all,
        "b_pos_all": b_pos_all,
        "cdt": cdt,
    }
    for block in encoder.layers:
        attn = block.self_attn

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

        # fold attn.scale into the q_v segment so bd needs no extra mul
        s = attn.scale
        w_cat = mx.concatenate(
            [w_cat[:q_cols], w_cat[q_cols:2 * q_cols] * s,
             w_cat[2 * q_cols:]],
            axis=0,
        )
        b_cat = mx.concatenate(
            [b_cat[:q_cols], b_cat[q_cols:2 * q_cols] * s,
             b_cat[2 * q_cols:]],
            axis=0,
        )

        ff1_w2 = block.feed_forward1.linear2.weight * 0.5
        ff1_b2 = _bias(block.feed_forward1.linear2, n_feat) * 0.5
        ff2_w2 = block.feed_forward2.linear2.weight * 0.5
        ff2_b2 = _bias(block.feed_forward2.linear2, n_feat) * 0.5

        ln_ff1 = block.norm_feed_forward1
        ln_conv = block.norm_conv
        ln_ff2 = block.norm_feed_forward2
        pw1_w = conv.pointwise_conv1.weight.astype(cdt)
        pw2_w = conv.pointwise_conv2.weight.astype(cdt)
        ff1_w1 = block.feed_forward1.linear1.weight.astype(cdt)
        ff2_w1 = block.feed_forward2.linear1.weight.astype(cdt)

        prep["layers"].append(
            {
                "w_cat": w_cat.astype(attn.linear_q.weight.dtype),
                "b_cat": b_cat.astype(attn.linear_q.weight.dtype),
                # compute-dtype constants for the fp16 sections
                "ln_ff1_w": ln_ff1.weight.astype(cdt),
                "ln_ff1_b": ln_ff1.bias.astype(cdt),
                "ff1_w1": ff1_w1,
                "ff1_b1": _bias_as(block.feed_forward1.linear1, ff1_w1),
                "ff1_w2": ff1_w2.astype(cdt),
                "ff1_b2": ff1_b2.astype(cdt),
                "ln_conv_w": ln_conv.weight.astype(cdt),
                "ln_conv_b": ln_conv.bias.astype(cdt),
                "pw1_w": pw1_w,
                "pw1_b": _bias_as(conv.pointwise_conv1, pw1_w),
                "dw_w": dw_w.astype(cdt),
                "dw_b": dw_b.astype(cdt),
                "pw2_w": pw2_w,
                "pw2_b": _bias_as(conv.pointwise_conv2, pw2_w),
                "ln_ff2_w": ln_ff2.weight.astype(cdt),
                "ln_ff2_b": ln_ff2.bias.astype(cdt),
                "ff2_w1": ff2_w1,
                "ff2_b1": _bias_as(block.feed_forward2.linear1, ff2_w1),
                "ff2_w2": ff2_w2.astype(cdt),
                "ff2_b2": ff2_b2.astype(cdt),
            }
        )

    # compute-dtype copies of the pre_encode sub-sampling convs and the
    # out projection; the module is never mutated, so the reference path
    # is untouched. Conv2d entries are (w, b, stride, padding, groups);
    # every other list member is the module itself (ReLU).
    pe_mod = encoder.pre_encode
    prep["pre_conv"] = [
        (
            layer.weight.astype(cdt),
            (
                layer.bias.astype(cdt)
                if getattr(layer, "bias", None) is not None
                else None
            ),
            layer.stride,
            layer.padding,
            layer.groups,
        )
        if isinstance(layer, nn.Conv2d)
        else layer
        for layer in getattr(pe_mod, "conv", [])
    ]
    prep["pre_out_w"] = pe_mod.out.weight.astype(cdt)
    prep["pre_out_b"] = (
        pe_mod.out.bias.astype(cdt)
        if getattr(pe_mod.out, "bias", None) is not None
        else None
    )
    mx.eval(
        prep["layers"], prep["w_pos_all"], prep["b_pos_all"],
        prep["pre_conv"], prep["pre_out_w"], prep["pre_out_b"],
    )
    cache[cdt] = prep
    return prep


def _pre_encode_fast(encoder, prep, x, lengths):
    """DwStridingSubsampling output in the compute dtype.

    Same math as ``encoder.pre_encode(x, lengths)`` for the non-masked
    path; mask_padding models keep the module call.
    """
    import mlx.core as mx

    pe_mod = encoder.pre_encode
    if getattr(pe_mod, "_mask_padding", False):
        return pe_mod(x, lengths)

    for _ in range(pe_mod._sampling_num):
        lengths = (
            mx.floor(
                (lengths + 2 * pe_mod._padding - pe_mod._kernel_size)
                / pe_mod._stride
            )
            + 1.0
        )
    lengths = lengths.astype(mx.int32)

    def conv_forward(t):
        t = t.transpose((0, 2, 3, 1))
        for layer in prep["pre_conv"]:
            if isinstance(layer, tuple):
                w, b, stride, padding, groups = layer
                t = mx.conv2d(
                    t, w, stride=stride, padding=padding, groups=groups
                )
                if b is not None:
                    t = t + b
            else:
                t = layer(t)
        return t.transpose((0, 3, 1, 2))

    x = mx.expand_dims(x.astype(prep["cdt"]), axis=1)

    cf = pe_mod.subsampling_conv_chunking_factor
    x_ceil = (
        2**31 / pe_mod._conv_channels * pe_mod._stride * pe_mod._stride
    )
    if cf != -1:
        need_to_split = x.size > x_ceil if cf == 1 else True
        if need_to_split:
            b = x.shape[0]
            cf_ = cf if cf > 1 else 2 ** math.ceil(math.log(x.size / x_ceil, 2))
            nbs = b // cf_
            if nbs > 0:
                x = mx.concat(
                    [conv_forward(c) for c in mx.split(x, nbs, 0)]
                )
            else:
                x = conv_forward(x)
        else:
            x = conv_forward(x)
    else:
        x = conv_forward(x)

    x = x.swapaxes(1, 2).reshape(x.shape[0], x.shape[2], -1)
    x = x @ prep["pre_out_w"].T
    if prep["pre_out_b"] is not None:
        x = x + prep["pre_out_b"]
    return x, lengths


def fast_conformer_encode(encoder, mel, lengths=None, compute_dtype=None):
    """Conformer output equivalent to ``encoder(mel, lengths)``.

    ``mel`` is ``[B, T, feat_in]``; no attention mask and no cache, which
    is the worker's request shape. ``compute_dtype`` overrides the dtype
    of the pre_encode, feed-forward and conv GEMM chains; the attention
    chain and residual stream keep their promoted dtype. The worker
    passes ``mx.float16`` (see module docstring for the receipt).
    """
    import mlx.core as mx

    prep = _prep(encoder, compute_dtype)
    cdt = prep["cdt"]
    x = mel
    if lengths is None:
        lengths = mx.full((x.shape[0],), x.shape[-2], dtype=mx.int64)

    x, out_lengths = _pre_encode_fast(encoder, prep, x, lengths)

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
    n_head = encoder.layers[0].self_attn.n_head
    head_dim = encoder.layers[0].self_attn.head_dim
    n_layers = len(encoder.layers)

    shift_idx = None
    if pos_len == 2 * t_q - 1:
        cols = mx.arange(t_q)
        shift_idx = cols.reshape(1, t_q) - cols.reshape(t_q, 1) + (t_q - 1)

    # one GEMM produces every block's pos projection: [1, pos, L*h*d]
    p_all = (pos_emb @ prep["w_pos_all"].T + prep["b_pos_all"]).reshape(
        1, pos_len, n_layers, n_head, head_dim
    ).transpose(0, 2, 3, 1, 4)

    for i, (block, lp) in enumerate(zip(encoder.layers, prep["layers"])):
        attn = block.self_attn
        n_feat = attn.n_head * attn.head_dim
        batch = x.shape[0]

        xn = mx.fast.layer_norm(
            x.astype(cdt), lp["ln_ff1_w"], lp["ln_ff1_b"],
            block.norm_feed_forward1.eps,
        )
        h = xn @ lp["ff1_w1"].T + lp["ff1_b1"]
        h = h * mx.sigmoid(h)
        x = x + (h @ lp["ff1_w2"].T + lp["ff1_b2"]).astype(x.dtype)

        qukv = block.norm_self_att(x) @ lp["w_cat"].T + lp["b_cat"]
        q1, q2, k, v = mx.split(qukv, 4, axis=-1)
        q_u = q1.reshape(batch, t_q, n_head, head_dim).transpose(0, 2, 1, 3)
        q_v = q2.reshape(batch, t_q, n_head, head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(batch, t_q, n_head, head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(batch, t_q, n_head, head_dim).transpose(0, 2, 1, 3)

        p = p_all[:, i]
        bd = mx.matmul(q_v, p.swapaxes(-2, -1))
        k_len = k.shape[-2]
        if shift_idx is not None and k_len == t_q and bd.shape[-1] == pos_len:
            idx = mx.broadcast_to(
                shift_idx.reshape(1, 1, t_q, t_q),
                (batch, n_head, t_q, t_q),
            )
            bd = mx.take_along_axis(bd, idx, axis=-1)
        else:
            bd = mx.pad(bd, [(0, 0)] * (bd.ndim - 1) + [(1, 0)])
            bd = bd.reshape(batch, n_head, pos_len + 1, t_q)
            bd = bd[:, :, 1:, :].reshape(batch, n_head, t_q, pos_len)
            bd = bd[:, :, :, :k_len]

        o = mx.fast.scaled_dot_product_attention(
            q_u, k, v, scale=attn.scale, mask=bd
        )
        o = o.transpose(0, 2, 1, 3).reshape(batch, t_q, n_feat)
        x = x + attn.linear_out(o)

        xc = mx.fast.layer_norm(
            x.astype(cdt), lp["ln_conv_w"], lp["ln_conv_b"],
            block.norm_conv.eps,
        )
        h = mx.conv1d(xc, lp["pw1_w"], stride=1, padding=0)
        h = h + lp["pw1_b"]
        a, b = mx.split(h, 2, axis=-1)
        h = a * mx.sigmoid(b)
        h = mx.conv1d(
            h, lp["dw_w"], stride=1,
            padding=lp["dw_w"].shape[1] // 2, groups=n_feat,
        )
        h = h + lp["dw_b"]
        h = h * mx.sigmoid(h)
        h = mx.conv1d(h, lp["pw2_w"], stride=1, padding=0)
        h = h + lp["pw2_b"]
        x = x + h.astype(x.dtype)

        xn = mx.fast.layer_norm(
            x.astype(cdt), lp["ln_ff2_w"], lp["ln_ff2_b"],
            block.norm_feed_forward2.eps,
        )
        h = xn @ lp["ff2_w1"].T + lp["ff2_b1"]
        h = h * mx.sigmoid(h)
        x = x + (h @ lp["ff2_w2"].T + lp["ff2_b2"]).astype(x.dtype)

        x = block.norm_out(x)

    return x, out_lengths
