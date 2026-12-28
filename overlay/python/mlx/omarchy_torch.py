"""torch.compile backend 'mlx_vulkan': lowers dynamo FX graphs to mlx (omarchy-mlx, Vulkan/Apple GPU).

dynamo hands us torch-level graphs: call_function targets are torch.* /
torch.nn.functional.* builtins (and, for AOT-style graphs, aten.* OpOverloads),
call_method targets are Tensor method names. Three dispatch outcomes:

  LOWERED   -> executed through mlx.core on the GPU
  GLUE      -> python/shape bookkeeping, no kernel on either side
  FALLBACK  -> executed through torch on CPU (mx<->torch boundary conversion)

Every decision is logged to the 'mlx_vulkan' logger; that log is the
op-coverage evidence for the milestone.
"""
from __future__ import annotations

import functools
import itertools
import logging
import math
import operator
import os
import re

import numpy as np
import torch
import torch.nn.functional as F
import mlx.core as mx
import torch._dynamo

log = logging.getLogger("mlx_vulkan")

# ---------------- conversions ----------------

def _mx(v):
    if isinstance(v, mx.array):
        return v
    if isinstance(v, torch.Tensor):
        if v.dtype == torch.bfloat16:
            return mx.view(mx.array(v.detach().cpu().view(torch.uint16).numpy()), mx.bfloat16)
        return mx.array(v.detach().cpu().numpy())
    return v

def _torch(v):
    if isinstance(v, mx.array):
        if v.dtype == mx.bfloat16:
            # numpy has no bf16 buffer descriptor: round the bits through uint16
            return torch.from_numpy(np.array(mx.view(v, mx.uint16))).view(torch.bfloat16)
        return torch.from_numpy(np.array(v, copy=True))
    if isinstance(v, (tuple, list)):
        return type(v)(_torch(x) for x in v)
    return v

def _opname(node):
    """aten.mm.default -> mm ; aten::mm -> mm ; else the raw target string."""
    t = str(node.target)
    if t.startswith("aten."):
        return t[5:].split(".")[0]
    if t.startswith("aten::"):
        return t[6:]
    return t

# ---------------- helpers ----------------

def _perm_swap(a, d0, d1):
    n = a.ndim
    d0, d1 = d0 % n, d1 % n
    p = list(range(n))
    p[d0], p[d1] = p[d1], p[d0]
    return tuple(p)

def _wt(w):
    return mx.transpose(w, axes=_perm_swap(w, -2, -1))

def _reshape(a, *s):
    if len(s) == 1 and isinstance(s[0], (list, tuple)):
        s = tuple(s[0])
    if len(s) == 1 and isinstance(s[0], torch.Size):
        s = tuple(s[0])
    return mx.reshape(a, tuple(s))

def _slice(a, dim, start, end, step):
    dim = dim % a.ndim
    idx = [slice(None)] * a.ndim
    idx[dim] = slice(start, end, step)
    return a[tuple(idx)]

def _split_sizes(a, sizes, dim):
    idx = list(np.cumsum(sizes))[:-1]
    return tuple(mx.split(a, idx, axis=dim))

def _split_even(a, split_size, dim):
    # torch.split gives a short last part when split_size does not
    # divide the axis; mx.split(nsec) requires equal parts.
    n = a.shape[dim]
    sizes = [min(split_size, n - i) for i in range(0, n, split_size)]
    return _split_sizes(a, sizes, dim)

def _chunk(a, chunks, dim):
    sz = a.shape[dim]
    step = -(-sz // chunks)
    return _split_sizes(a, [min(step, sz - i * step) for i in range(chunks) if i * step < sz], dim)

def _unbind(a, dim):
    dim = dim % a.ndim
    idx = [slice(None)] * a.ndim
    out = []
    for j in range(a.shape[dim]):
        idx[dim] = j
        out.append(a[tuple(idx)])
    return tuple(out)

def _ln_native(a, normalized_shape, weight, bias, eps):
    """native_layer_norm with real mean/rstd.

    aot_autograd saves the returned mean and rstd and feeds them to
    aten.native_layer_norm_backward; dummies (the old lowering) make that
    backward divide by rstd = 0 and every gradient upstream of the norm
    turns NaN at the first training step (PT-T1 bisect). The stats reduce
    over the trailing len(normalized_shape) axes and keep them singleton,
    matching aten's saved shapes for any normalized_shape.
    """
    w = _mx(weight) if weight is not None else None
    b = _mx(bias) if bias is not None else None
    axes = tuple(range(a.ndim - len(tuple(normalized_shape)), a.ndim))
    mu = mx.mean(a, axis=axes, keepdims=True)
    xc = a - mu
    rstd = 1.0 / mx.sqrt(mx.mean(xc * xc, axis=axes, keepdims=True) + eps)
    out = xc * rstd
    if w is not None:
        out = out * w
    if b is not None:
        out = out + b
    return (out, mu, rstd)


def _ln_backward(gout, x, normalized_shape, mean, rstd, weight, bias, output_mask):
    gout, x = _mx(gout), _mx(x)
    mean, rstd = _mx(mean), _mx(rstd)
    w = _mx(weight) if weight is not None else None
    ndim = len(tuple(normalized_shape))
    axes = tuple(range(x.ndim - ndim, x.ndim))
    xhat = (x - mean) * rstd
    g = gout * w if w is not None else gout
    dx = rstd * (g - mx.mean(g, axis=axes, keepdims=True)
                 - xhat * mx.mean(g * xhat, axis=axes, keepdims=True))
    sum_axes = tuple(range(x.ndim - ndim))
    dw = (mx.sum(gout * xhat, axis=sum_axes) if sum_axes else gout * xhat)
    db = (mx.sum(gout, axis=sum_axes) if sum_axes else gout)
    mask = tuple(output_mask) if output_mask is not None else (True, True, True)
    z = mx.zeros((1,), mx.float32)
    return (dx if mask[0] else z,
            dw if (weight is not None and mask[1]) else z,
            db if (bias is not None and mask[2]) else z)


def _bn(x, weight, bias, rm, rv, training, momentum, eps, name,
        functional=False):
    # aten batch-norm core. Training normalizes with the batch's biased
    # var and returns save_mean/save_invstd; eval normalizes with the
    # running stats and saves EMPTY tensors. Running-stat updates
    # (rm=(1-m)*rm+m*mu, rv=(1-m)*rv+m*unbiased_var) mutate the args on
    # the non-functional overloads, which a value-only lowering cannot
    # express — those defer when training touches running stats. The
    # *_functional overloads return the updated stats and lower fully.
    x = _mx(x)
    if x.ndim < 2:
        return _raise(f"{name}: input must have a channel dim")
    C = x.shape[1]
    sh = (1, C) + (1,) * (x.ndim - 2)
    axes = (0,) + tuple(range(2, x.ndim))
    w = _mx(weight) if weight is not None else None
    b = _mx(bias) if bias is not None else None
    empty = mx.zeros((0,), x.dtype)

    def norm(mu, istd):
        out = (x - mu) * istd
        if w is not None:
            out = out * w.reshape(sh)
        if b is not None:
            out = out + b.reshape(sh)
        return out

    if training:
        n = x.size // C
        # aten itself does not raise on one value per channel — the
        # "Expected more than 1 value per channel" check lives in the
        # python F.batch_norm wrapper, upstream of aten. A size-1 batch
        # normalizes to bias-scale and the unbiased var is NaN (0/0 on
        # device, so the n/(n-1) correction divides in mx, not Python).
        mu = mx.mean(x, axis=axes, keepdims=True)
        var = mx.mean((x - mu) ** 2, axis=axes, keepdims=True)
        istd = 1.0 / mx.sqrt(var + eps)
        out = norm(mu, istd)
        save_mean, save_istd = mu.reshape((C,)), istd.reshape((C,))
        if functional or rm is not None or rv is not None:
            var_u = var.reshape((C,)) * n / (n - 1.0)
            if not functional:
                # the update is an arg mutation we cannot express
                return _raise(f"{name}: training updates running stats")
            rm0, rv0 = _mx(rm), _mx(rv)
            return (out, save_mean, save_istd,
                    (1 - momentum) * rm0 + momentum * save_mean,
                    (1 - momentum) * rv0 + momentum * var_u)
        return (out, save_mean, save_istd)
    if rm is None or rv is None:
        return _raise(f"{name}: running stats required in eval mode")
    rm0, rv0 = _mx(rm), _mx(rv)
    istd = 1.0 / mx.sqrt(rv0.reshape(sh) + eps)
    out = norm(rm0.reshape(sh), istd)
    if functional:
        return (out, empty, empty, rm0, rv0)
    return (out, empty, empty)


def _bn_update_functional(x, weight, bias, rm, rv, momentum, eps):
    # aten._batch_norm_with_update_functional: always trains, returns
    # (out, save_mean, save_invstd, reserve, running_mean_out,
    # running_var_out) — reserve is an empty tensor.
    out, sm, si, rm_o, rv_o = _bn(x, weight, bias, rm, rv, True,
                                  momentum, eps,
                                  "aten._batch_norm_with_update_functional",
                                  functional=True)
    return (out, sm, si, mx.zeros((0,), mx.uint8), rm_o, rv_o)


def _bn_out_only(x, weight, bias, rm, rv, training, momentum, eps,
                 cudnn_enabled=True):
    # aten.batch_norm: same contract as native_batch_norm but returns
    # only the normalized tensor.
    return _bn(x, weight, bias, rm, rv, training, momentum, eps,
               "aten.batch_norm")[0]


def _bn_legit_no_stats(x, weight, bias, training, momentum, eps):
    # aten._native_batch_norm_legit.no_stats: no running-stat args.
    return _bn(x, weight, bias, None, None, training, momentum, eps,
               "aten._native_batch_norm_legit.no_stats")


def _opmath(g):
    # backward grads compute in fp32 opmath like aten: upcast 16-bit
    # floats, leave f32/f64 as they are, and round back to the grad dtype.
    return g, g.astype(mx.float32) if g.dtype in (mx.bfloat16, mx.float16) else g


def _elu_backward(g, alpha, scale, input_scale, is_result, sor):
    # aten.elu_backward(g, alpha, scale, input_scale, is_result, self_or_result)
    go, f = _opmath(_mx(g))
    s = _mx(sor).astype(f.dtype)
    if is_result:
        out = mx.where(s <= 0.0, f * input_scale * (s + alpha * scale), f * scale)
    else:
        out = mx.where(s <= 0.0, f * input_scale * alpha * scale * mx.exp(s * input_scale), f * scale)
    return out.astype(go.dtype)


def _hardswish_backward(g, a):
    # aten.hardswish_backward(g, x), torch 2.15 boundaries: 0 for x <= -3, g*(x/3 + 0.5) in the band, g for x >= 3
    go, f = _opmath(_mx(g))
    x = _mx(a).astype(f.dtype)
    out = mx.where(
        x <= -3.0,
        mx.zeros_like(f),
        mx.where(x < 3.0, f * (x / 3.0 + 0.5), f),
    )
    return out.astype(go.dtype)


def _sigmoid_backward(g, out):
    # aten.sigmoid_backward(g, output): g * output * (1 - output)
    go, f = _opmath(_mx(g))
    o = _mx(out).astype(f.dtype)
    return (f * o * (1.0 - o)).astype(go.dtype)


def _hardsigmoid_backward(g, a):
    # aten.hardsigmoid_backward(g, x): g/6 for -3 < x < 3, else 0
    go, f = _opmath(_mx(g))
    x = _mx(a).astype(f.dtype)
    out = mx.where((x > -3.0) & (x < 3.0), f / 6.0, mx.zeros_like(f))
    return out.astype(go.dtype)


def _silu_backward(g, x):
    # aten.silu_backward: g * sigmoid(x) * (1 + x*(1 - sigmoid(x))) in fp32 opmath
    go, f = _opmath(_mx(g))
    xf = _mx(x).astype(f.dtype)
    sig = mx.sigmoid(xf)
    return (f * sig * (1.0 + xf * (1.0 - sig))).astype(go.dtype)


def _tanh_backward(g, out):
    # aten.tanh_backward(g, output): grad * (1 - output^2) in fp32 opmath
    go, f = _opmath(_mx(g))
    o = _mx(out).astype(f.dtype)
    return (f * (1.0 - o * o)).astype(go.dtype)


def _gelu_backward(g, a, approximate="none"):
    # aten runs this backward in fp32 opmath and rounds to the input dtype
    go, f = _opmath(_mx(g))
    a32 = _mx(a).astype(f.dtype)
    if approximate == "tanh":
        u = math.sqrt(2.0 / math.pi) * (a32 + 0.044715 * a32 * a32 * a32)
        t = mx.tanh(u)
        out = f * (0.5 * (1.0 + t) + 0.5 * a32 * (1.0 - t * t) * math.sqrt(2.0 / math.pi) * (1.0 + 3.0 * 0.044715 * a32 * a32))
    else:
        out = f * (0.5 * (1.0 + mx.erf(a32 / math.sqrt(2.0))) + a32 * mx.exp(-0.5 * a32 * a32) / math.sqrt(2.0 * math.pi))
    return out.astype(go.dtype)


def _hardtanh_backward(g, x, min_val, max_val):
    # aten.hardtanh_backward: g where min_val < x < max_val, else 0
    g, x = _mx(g), _mx(x)
    return mx.where((x > min_val) & (x < max_val), g, mx.zeros_like(g))


def _leaky_relu_backward(g, x, negative_slope, self_is_result):
    # aten.leaky_relu_backward: g for x > 0, g * negative_slope otherwise
    g, x = _mx(g), _mx(x)
    return mx.where(x > 0, g, g * negative_slope)


def _softplus_backward(g, a, beta=1, threshold=20):
    # aten.softplus_backward(g, x, beta, threshold): g when x*beta > threshold, else g * sigmoid(x*beta)
    go, f = _opmath(_mx(g))
    z = _mx(a).astype(f.dtype) * beta
    out = mx.where(z > threshold, f, f * mx.sigmoid(z))
    return out.astype(go.dtype)


def _mish_backward(g, x):
    # d/dx x*tanh(softplus(x)) = tanh(sp) + x*sigmoid(x)*(1 - tanh(sp)^2)
    go, f = _opmath(_mx(g))
    xf = _mx(x).astype(f.dtype)
    sp = mx.logaddexp(xf, mx.zeros_like(xf))
    tsp = mx.tanh(sp)
    sx = mx.sigmoid(xf)
    return (f * (tsp + xf * sx * (1.0 - tsp * tsp))).astype(go.dtype)


def _select_backward(g, sizes, dim, index):
    # aten.select_backward: grad scattered into zeros shaped like the input
    g = _mx(g)
    sizes = [int(s) for s in sizes]
    dim = int(dim) % len(sizes)
    index = int(index) % sizes[dim]
    shape = [1] * len(sizes)
    shape[dim] = sizes[dim]
    mask = (mx.arange(sizes[dim]) == index).reshape(shape)
    return mx.where(mask, mx.expand_dims(g, dim), mx.zeros((), dtype=g.dtype))


def _slice_backward(g, input_shape, dim, start, end, step=1):
    # aten.slice_backward: pad the grad back into the input shape along dim
    g = _mx(g)
    shape = tuple(input_shape)
    dim = dim % len(shape)
    N = shape[dim]
    lo = min(max(start + N if start < 0 else start, 0), N)
    hi = min(max(end + N if end < 0 else end, 0), N)
    if step != 1 or lo >= hi:
        _raise(f"slice_backward step={step} range={lo}:{hi}")
    parts = []
    if lo:
        parts.append(mx.zeros(shape[:dim] + (lo,) + shape[dim + 1:], g.dtype))
    parts.append(g)
    if shape[dim] - hi:
        parts.append(mx.zeros(shape[:dim] + (shape[dim] - hi,) + shape[dim + 1:], g.dtype))
    return parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=dim)


def _pool_windows(x, k, s, p, d, ceil_mode, name, pad_val=0.0,
                  out_override=None):
    """Shared windowing for aten pools. Returns a strided view of shape
    batch_dims + out_dims + k. x is padded left by `p` with pad_val and
    right by `p` plus enough room for ceil-mode windows to read inside
    the padded array (the extra cells are torch's clipped pad cells).
    out_override forces the output count — a denominator pool must use
    the value pool's count, not its own clip rule."""
    def dimv(v, default):
        if v is None or (not isinstance(v, int) and tuple(v) == ()):
            v = default
        if isinstance(v, int):
            v = (v,)
        v = tuple(v)
        if len(v) != n:
            return _raise(f"{name}: pool params must have {n} dims")
        return v
    k = tuple(k) if not isinstance(k, int) else (k,)
    n = len(k)
    s, p, d = dimv(s, k), dimv(p, (0,) * n), dimv(d, (1,) * n)
    x = _mx(x)
    if x.ndim != n + 2 and x.ndim != n + 1:
        return _raise(f"{name}: expected {n}-D spatial input")
    for i in range(n):
        if k[i] <= 0 or s[i] <= 0 or d[i] <= 0 or p[i] < 0:
            return _raise(f"{name}: invalid pool params")
        if 2 * p[i] > k[i]:
            return _raise(f"{name}: padding must be at most half of kernel")
    nb = x.ndim - n
    out, extra = [], []
    for i in range(n):
        ins, ext = x.shape[nb + i], d[i] * (k[i] - 1) + 1
        raw = (ins + 2 * p[i] - ext) / s[i] + 1
        o = int(np.ceil(raw)) if ceil_mode else int(np.floor(raw))
        if o <= 0 or (ceil_mode and (o - 1) * s[i] >= ins + p[i]):
            if o <= 0:
                return _raise(f"{name}: output size too small")
            o -= 1
        out.append(o)
        extra.append(max(0, (o - 1) * s[i] + ext - (ins + 2 * p[i])))
    if out_override is not None:
        out = list(out_override)
        extra = [max(0, (o - 1) * s[i] + d[i] * (k[i] - 1) + 1
                     - (x.shape[nb + i] + 2 * p[i]))
                 for i, o in enumerate(out)]
    ps = list(x.shape[:nb]) + [x.shape[nb + i] + 2 * p[i] + extra[i]
                               for i in range(n)]
    xp = mx.pad(x, [(0, 0)] * nb +
                [(p[i], p[i] + extra[i]) for i in range(n)],
                constant_values=pad_val).reshape(-1)
    cst = [1] * len(ps)
    for i in range(len(ps) - 2, -1, -1):
        cst[i] = cst[i + 1] * ps[i + 1]
    shape = list(x.shape[:nb]) + out + list(k)
    strides = ([cst[i] for i in range(nb)] +
               [s[i] * cst[nb + i] for i in range(n)] +
               [d[i] * cst[nb + i] for i in range(n)])
    return mx.as_strided(xp, shape, strides, 0)


def _avg_pool(x, k, s, p, ceil_mode, count_include_pad, divisor_override,
              name):
    x = _mx(x)
    n = len(tuple(k))
    p = tuple(p) if not isinstance(p, int) else (p,)
    w = _pool_windows(x, k, s, p, (1,) * n, ceil_mode, name)
    axes = tuple(range(w.ndim - n, w.ndim))
    sums = mx.sum(w, axis=axes)
    if divisor_override is not None:
        return sums / float(divisor_override)
    if count_include_pad:
        # divisor = window cells inside the PADDED array: pool an array
        # that is 1 across the whole padded extent (pad cells are
        # in-bounds); the right-extra clip cells stay 0. The window
        # count is the value pool's — its ceil clip rule differs from a
        # p=0 pool's ((o-1)*s >= ins+p vs >= ins+2p).
        nb = x.ndim - n
        o = mx.ones(list(x.shape[:nb]) +
                    [x.shape[nb + i] + 2 * p[i] for i in range(n)],
                    x.dtype)
        ow = _pool_windows(o, k, s, (0,) * n, (1,) * n, ceil_mode, name,
                           out_override=w.shape[w.ndim - 2 * n:w.ndim - n])
    else:
        o = mx.ones(x.shape, x.dtype)
        ow = _pool_windows(o, k, s, p, (1,) * n, ceil_mode, name)
    return sums / mx.sum(ow, axis=axes)


def _max_pool_idx(x, k, s, p, d, ceil_mode, name):
    """max_pool with torch's flat input index. The values view is padded
    with -inf so pad cells never win; the index view is padded with -1
    and gathers the flat input position at the argmax offset."""
    x = _mx(x)
    n = len(tuple(k))
    w = _pool_windows(x, k, s, p, d, ceil_mode, name,
                      pad_val=float("-inf"))
    n_sp = x.shape[x.ndim - n:]
    iw = _pool_windows(
        mx.broadcast_to(
            mx.arange(int(np.prod(n_sp))).reshape(n_sp), x.shape),
        k, s, p, d, ceil_mode, name, pad_val=-1)
    flat_w = w.reshape(w.shape[:-n] + (-1,))
    flat_i = iw.reshape(iw.shape[:-n] + (-1,))
    am = mx.argmax(flat_w, axis=-1)
    vals = mx.take_along_axis(flat_w, mx.expand_dims(am, -1), axis=-1)
    inds = mx.take_along_axis(flat_i, mx.expand_dims(am, -1), axis=-1)
    return vals[..., 0], inds[..., 0]

def _unfold(x, dim, size, step):
    """aten.unfold: gather size-window slices along dim at `step` intervals;
    the aten view replaces dim d with n_windows and appends size last:
    (s0..s_{d-1}, n_windows, s_{d+1}.., size)."""
    d = dim if dim >= 0 else dim + x.ndim
    length = x.shape[d]
    if length < size:
        raise RuntimeError(
            f"unfold: requested size {size} exceeds dimension {d} length {length}")
    if step <= 0:
        raise RuntimeError(
            f"unfold: step must be positive, got {step}")
    n_windows = (length - size) // step + 1
    idx = (mx.arange(n_windows) * step)[:, None] + mx.arange(size)[None, :]
    idx = mx.asarray(idx, mx.int32)
    gathered = mx.take(x, mx.reshape(idx, (-1,)), axis=d)
    shape = list(x.shape)
    gathered = mx.reshape(
        gathered, shape[:d] + [n_windows, size] + shape[d + 1:])
    # the aten view replaces dim d with n_windows and appends size last
    nd = gathered.ndim
    axes = [k for k in range(nd) if k != d + 1] + [d + 1]
    return mx.transpose(gathered, axes)


def _fold(x, output_size, kernel_size, dilation=(1, 1), padding=(0, 0), stride=(1, 1)):
    """aten.fold (col2im): sum overlapping window elements back into the
    output. Per kernel offset, zero-stuff the block to the strided layout
    (concatenate/reshape, dense ops only) and dense read-modify-write the
    clipped shifted window — exact for any stride/dilation/padding,
    overlaps sum across kernel offsets."""
    kh, kw = (kernel_size if isinstance(kernel_size, (list, tuple))
              else (kernel_size, kernel_size))
    dh, dw = (dilation if isinstance(dilation, (list, tuple))
              else (dilation, dilation))
    ph, pw = (padding if isinstance(padding, (list, tuple))
              else (padding, padding))
    sh, sw = (stride if isinstance(stride, (list, tuple))
              else (stride, stride))
    oh, ow = (output_size if isinstance(output_size, (list, tuple))
              else (output_size, output_size))
    n = x.shape[0]
    c = x.shape[1] // (kh * kw)
    irows = (oh + 2 * ph - dh * (kh - 1) - 1) // sh + 1
    icols = (ow + 2 * pw - dw * (kw - 1) - 1) // sw + 1
    x = mx.reshape(x, (n, c, kh, kw, irows, icols))
    canvas = mx.zeros((n, c, oh, ow), x.dtype)
    for i in range(kh):
        for j in range(kw):
            grid = x[:, :, i, j]
            r = i * dh - ph
            cl = j * dw - pw
            # zero-stuff the grid to the strided layout: grid dims are
            # (irows, icols); the stuffed slice window is in canvas coords
            gc = mx.reshape(grid, (n, c, irows, icols, 1))
            if sw > 1:
                gc = mx.concatenate(
                    [gc, mx.zeros((n, c, irows, icols, sw - 1), dtype=gc.dtype)],
                    axis=4)
            gc = mx.reshape(gc, (n, c, irows, icols * sw))
            gr = mx.reshape(gc, (n, c, irows, 1, icols * sw))
            if sh > 1:
                gr = mx.concatenate(
                    [gr, mx.zeros((n, c, irows, sh - 1, icols * sw), dtype=gr.dtype)],
                    axis=3)
            dense = mx.reshape(gr, (n, c, irows * sh, icols * sw))
            r0, c0 = max(r, 0), max(cl, 0)
            r1, c1 = min(r + irows * sh, oh), min(cl + icols * sw, ow)
            if r1 <= r0 or c1 <= c0:
                continue
            cur = canvas[:, :, r0:r1, c0:c1]
            vals = dense[:, :, r0 - r:r1 - r, c0 - cl:c1 - cl]
            canvas = mx.slice_update(canvas, cur + vals,
                                     mx.array((0, 0, r0, c0)),
                                     mx.array((0, 1, 2, 3)))
    return canvas


def _expand(a, *s, **k):
    if len(s) == 1 and isinstance(s[0], (list, tuple)):
        s = tuple(s[0])
    shape = tuple(a.shape[i] if x == -1 else x for i, x in enumerate(s))
    return mx.broadcast_to(a, shape)

def _pad_width(a, p):
    pairs = [(0, 0)] * a.ndim
    dims = len(p) // 2
    for i in range(dims):
        pairs[a.ndim - 1 - i] = (int(p[2 * i]), int(p[2 * i + 1]))
    return tuple(pairs)


def _pad_nonconst_rank_ok(a, npairs):
    # torch's non-constant pads (generic aten.pad and the
    # reflection_padNd/replication_padNd ops alike) accept an input of
    # rank exactly npairs+1 or npairs+2 — the extra rank is a
    # batch/channel prefix, nothing more.
    return npairs + 1 <= a.ndim <= npairs + 2


def _pad_torch(a, p, mode="constant", value=None):
    # aten.pad(input, pad, mode, value): pad is last-dim-first (l, r,
    # t, b, ...). mx modes: constant -> mx.pad constant, reflect ->
    # mx.pad reflect (same border-excluded convention), replicate ->
    # mx.pad edge, circular -> composed index wrap (mx has no wrap mode).
    # Divergences deferred: reflect requires each pad < dim size (mx
    # would reflect repeatedly where torch errors), and non-constant
    # pads honor torch's rank/pair limits.
    a = _mx(a)
    pairs = _pad_width(a, p)
    if mode == "constant":
        return mx.pad(a, pairs, mode="constant",
                      constant_values=0 if value is None else value)
    if mode in ("reflect", "replicate", "circular"):
        npairs = len(p) // 2
        if not _pad_nonconst_rank_ok(a, npairs):
            return _raise(f"aten.pad {mode} rank {a.ndim} pairs {npairs}")
        if mode == "reflect":
            for i in range(npairs):
                d = a.ndim - 1 - i
                if pairs[d][0] >= a.shape[d] or pairs[d][1] >= a.shape[d]:
                    return _raise("aten.pad reflect pad >= dim")
            return mx.pad(a, pairs, mode="reflect")
        if mode == "replicate":
            return mx.pad(a, pairs, mode="edge")
        out = a
        for d in range(a.ndim):
            lo, hi = pairs[d]
            # torch errors when a circular pad exceeds its dim ("wraps
            # around more than once"); defer rather than keep wrapping.
            if lo > a.shape[d] or hi > a.shape[d]:
                return _raise("aten.pad circular pad > dim")
            if lo or hi:
                idx = mx.arange(-lo, a.shape[d] + hi) % a.shape[d]
                out = mx.take(out, idx, axis=d)
        return out
    return _raise(f"aten.pad mode {mode}")


def _reflection_pad_nd(a, p):
    # aten.reflection_padNd: N fixed trailing dims; same rank/pair and
    # pad<dim rules as the generic reflect path.
    a = _mx(a)
    pairs = _pad_width(a, p)
    npairs = len(p) // 2
    if not _pad_nonconst_rank_ok(a, npairs):
        return _raise(f"aten.reflection_pad{npairs}d rank {a.ndim}")
    for d in range(a.ndim):
        if pairs[d][0] >= a.shape[d] or pairs[d][1] >= a.shape[d]:
            return _raise("aten.reflection_pad pad >= dim")
    return mx.pad(a, pairs, mode="reflect")


def _replication_pad_nd(a, p):
    a = _mx(a)
    npairs = len(p) // 2
    if not _pad_nonconst_rank_ok(a, npairs):
        return _raise(f"aten.replication_pad{npairs}d rank {a.ndim}")
    return mx.pad(a, _pad_width(a, p), mode="edge")

def _shape_of(a, k):
    if len(a) == 1:
        return tuple(a[0]) if isinstance(a[0], (list, tuple)) else (a[0],)
    return tuple(a) if a else tuple(k.get("size", ()))

def _cat_impl(t, dim=0):
    xs = [_mx(x) for x in t]
    nd = max(x.ndim for x in xs)
    keep = [x for x in xs if x.size != 0 or x.ndim == nd]
    if not keep:
        keep = xs
    if len(keep) == 1:
        return keep[0]
    return mx.concatenate(keep, axis=dim % nd)

def _mean(a, dim=None, keepdim=False, dtype=None, **k):
    out = mx.mean(a, axis=tuple(dim) if isinstance(dim, (list, tuple)) else dim, keepdims=keepdim)
    return _maybe_cast(out, "mean dtype", dtype)

def _sum(a, dim=None, keepdim=False, dtype=None, **k):
    out = mx.sum(a, axis=tuple(dim) if isinstance(dim, (list, tuple)) else dim, keepdims=keepdim)
    return _maybe_cast(out, "sum dtype", dtype)

def _amin(a, dim=(), keepdim=False, *a_, **k_):
    # aten.amin(self, int[] dim=[], keepdim) — multi-dim tuple min; an
    # empty dim list reduces every dim, and torch tolerates dim 0/-1 on a
    # 0-d tensor and reduces nothing (same pattern as _sum).
    a = _mx(a)
    if a.ndim == 0:
        return a
    if dim is None:
        return mx.min(a, keepdims=keepdim)
    axis = tuple(dim) if isinstance(dim, (list, tuple)) else dim
    return mx.min(a, axis=None if axis == () else axis, keepdims=keepdim)

def _amax(a, dim=(), keepdim=False, *a_, **k_):
    a = _mx(a)
    if a.ndim == 0:
        return a
    if dim is None:
        return mx.max(a, keepdims=keepdim)
    axis = tuple(dim) if isinstance(dim, (list, tuple)) else dim
    return mx.max(a, axis=None if axis == () else axis, keepdims=keepdim)

def _aminmax(a, dim=None, keepdim=False):
    # aten.aminmax(self, *, int? dim=None, keepdim) — a single optional
    # dim: None reduces every dim to two scalars, an int reduces that
    # axis; a 0-d tensor with a dim returns itself twice.
    a = _mx(a)
    if a.ndim == 0 and dim is not None:
        return (a, a)
    return (mx.min(a, axis=dim, keepdims=keepdim),
            mx.max(a, axis=dim, keepdims=keepdim))

def _prod(a, dim=None, keepdim=False, dtype=None, **k):
    # aten.prod(self, dtype) and aten.prod.dim_int(self, dim, keepdim,
    # dtype) share the opname: dim arrives positionally as an int or is
    # absent. aten casts the INPUT before reducing, and promotes
    # integral/bool inputs to int64 when dtype is unset (without it the
    # product also wraps at 2**31).
    a = _mx(a)
    if dtype is not None:
        a = a.astype(_mx_dtype("prod", dtype))
    elif mx.issubdtype(a.dtype, mx.integer) or a.dtype == mx.bool_:
        a = a.astype(mx.int64)
    if a.ndim == 0:
        return a
    axis = tuple(dim) if isinstance(dim, (list, tuple)) else dim
    out = mx.prod(a, axis=None if axis == () else axis, keepdims=keepdim)
    # mlx promotes narrow integer products; aten keeps the requested
    # dtype, so an explicit dtype wraps the result too ([100,2]->-56).
    return out.astype(a.dtype) if dtype is not None else out

def _sdpa(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):
    kw = {}
    # mlx 0.32's fast binding requires scale explicitly (no default).
    if scale is None:
        scale = 1.0 / math.sqrt(q.shape[-1])
    kw["scale"] = scale
    if attn_mask is not None:
        kw["mask"] = _mx(attn_mask)
    elif is_causal:
        kw["mask"] = "causal"
    return mx.fast.scaled_dot_product_attention(q, k, v, **kw)

def _conv2d(a, w, b=None, stride=1, padding=0, dilation=1, groups=1):
    # torch: a NCHW, w OIHW ; mlx.conv2d: x NHWC, w (H, W, I/groups, O)
    if groups != 1:
        return _raise("grouped conv2d")
    x = _mx(a).transpose(0, 2, 3, 1)
    wt = _mx(w).transpose(0, 2, 3, 1)  # OIHW -> O,H,W,I (mlx conv2d weight layout)
    p = tuple(padding) if isinstance(padding, (list, tuple)) else (padding, padding)
    st = tuple(stride) if isinstance(stride, (list, tuple)) else (stride, stride)
    dl = tuple(dilation) if isinstance(dilation, (list, tuple)) else (dilation, dilation)
    y = mx.conv2d(x, wt, stride=st, padding=p, dilation=dl)
    if b is not None:
        y = y + _mx(b).reshape(1, 1, 1, -1)
    return y.transpose(0, 3, 1, 2)


def _conv_nd(a, w, b, stride, padding, dilation, groups, nd,
             transposed=False, output_padding=0):
    # torch conv{1,3}d / conv_transpose{1,2,3}d: input NC* -> mx N*C;
    # torch conv weight (O,I,*K) and conv_transpose weight (I,O,*K) both
    # map to the mx layout (O,*K,I). mx transposed convs are groups=1 only.
    if groups != 1:
        return _raise("grouped conv")
    x = _mx(a).transpose(0, *range(2, 2 + nd), 1)
    wt = _mx(w)
    if transposed:
        wt = wt.transpose(1, *range(2, 2 + nd), 0)
    else:
        wt = wt.transpose(0, *range(2, 2 + nd), 1)

    def tup(v):
        if isinstance(v, (list, tuple)):
            return tuple(v) if nd > 1 else int(v[0])
        return (v,) * nd if nd > 1 else int(v)

    kw = dict(stride=tup(stride), padding=tup(padding),
              dilation=tup(dilation))
    fn = getattr(mx, "conv%dd" % nd) if not transposed else \
        getattr(mx, "conv_transpose%dd" % nd)
    if transposed:
        kw["output_padding"] = tup(output_padding)
    y = fn(x, wt, **kw)
    if b is not None:
        y = y + _mx(b).reshape((1,) * (nd + 1) + (-1,))
    return y.transpose(0, nd + 1, *range(1, nd + 1))

def _householder_q(g, tau):
    # LAPACK reflector form: g's column i below the diagonal holds v_i's
    # tail (v_i[i]=1 implicit), Q = H_1 H_2 ... H_k, H_i = I - tau_i v_i
    # v_i^T. Returns the full m x m Q built by applying H_k ... H_1 to I.
    g, tau = _mx(g), _mx(tau)
    if g.ndim > 2:
        flat = g.reshape(-1, *g.shape[-2:])
        tf = tau.reshape(-1, tau.shape[-1])
        out = [_householder_q(flat[i], tf[i]) for i in range(flat.shape[0])]
        return mx.stack(out).reshape(*g.shape[:-2], *out[0].shape)
    m, n = g.shape
    Q = mx.eye(m, dtype=g.dtype)
    for i in range(min(int(tau.shape[0]), n) - 1, -1, -1):
        v = mx.concatenate(
            [mx.zeros((i,), g.dtype), mx.array([1.0], g.dtype),
             g[i + 1:, i]])
        Q = Q - tau[i] * mx.expand_dims(v, 1) @ mx.expand_dims(v @ Q, 0)
    return Q


def _orgqr(a, tau):
    # aten.orgqr / linalg_householder_product: first min(m,n) cols of Q.
    g = _mx(a)
    m, n = g.shape[-2], g.shape[-1]
    if m < n:
        return _raise("orgqr m<n")
    Q = _householder_q(g, tau)
    return Q[..., :min(m, n)]


def _ormqr(a, tau, other, left=True, transpose=False):
    # aten.ormqr: apply the full m x m Householder Q (or Q^T) to `other`.
    g, B = _mx(a), _mx(other)
    if g.ndim > 2 or B.ndim > 2:
        # batch-flatten: each (n,c) plane pairs g[b] with B[b]
        fb = B.reshape(-1, *B.shape[-2:]) if B.ndim > 2 else B[None]
        fg = g.reshape(-1, *g.shape[-2:]) if g.ndim > 2 else g[None]
        ft = _mx(tau).reshape(-1, _mx(tau).shape[-1]) \
            if _mx(tau).ndim > 1 else _mx(tau)[None]
        out = [_ormqr(fg[i], ft[i], fb[i], left, transpose)
               for i in range(fb.shape[0])]
        return mx.stack(out).reshape(B.shape)
    Q = _householder_q(g, tau)
    if transpose:
        Q = Q.mT
    return (Q @ B) if left else (B @ Q)


def _lu_unpack(LU, pivots):
    # aten.lu_unpack: packed (unit-L below diag, U on/above) + 1-based
    # sequential LAPACK pivots -> (P, L, U) with P L U = A.
    LU = _mx(LU)
    m, n = LU.shape[-2], LU.shape[-1]
    k = min(m, n)
    piv = np.asarray(_mx(pivots)).reshape(-1, k)
    L = mx.tril(LU[..., :k], k=-1) + mx.eye(m, k, dtype=LU.dtype)
    U = mx.triu(LU[..., :k, :])
    Ps = []
    for q in range(piv.shape[0]):
        P = np.eye(m)
        for i in range(k - 1, -1, -1):
            pi = int(piv[q, i]) - 1
            P[[i, pi]] = P[[pi, i]]
        Ps.append(P)
    P = np.stack(Ps).reshape(LU.shape[:-2] + (m, m))
    return mx.array(P, dtype=LU.dtype), L, U


def _pivot_perm(pn, m, reverse=False):
    # Compose sequential 1-based LAPACK row swaps into a gather index:
    # perm[i] is the source row landing at position i. reverse composes
    # the swaps back-to-front (the inverse permutation).
    perm = np.arange(m)
    rng = range(len(pn) - 1, -1, -1) if reverse else range(len(pn))
    for i in rng:
        pi = int(pn[i]) - 1
        perm[i], perm[pi] = perm[pi], perm[i]
    return perm


def _lu_solve_impl(LU, piv, B, adjoint=False):
    # A = P L U (pivots 1-based, sequential swaps); solves A X = B, or
    # A^T X = B when adjoint. The pivot application is a device gather —
    # the RHS never leaves the device. Batch dims of LU/pivots and B
    # broadcast to a common shape like aten's lu_solve.
    LU, B, piv = _mx(LU), _mx(B), _mx(piv)
    m = LU.shape[-2]
    lu_lead = tuple(LU.shape[:-2])
    b_lead = tuple(B.shape[:-2])
    common = np.broadcast_shapes(lu_lead, b_lead)
    P = int(np.prod(common)) if common else 1

    def lin_index(shape):
        idx = np.arange(int(np.prod(shape)) if shape else 1).reshape(
            (1,) * (len(common) - len(shape)) + tuple(shape))
        return np.broadcast_to(idx, common).reshape(-1)

    lu_lin = lin_index(lu_lead)
    L = mx.broadcast_to(mx.tril(LU, k=-1) + mx.eye(m, dtype=LU.dtype),
                        common + (m, m)).reshape(P, m, m)
    U = mx.broadcast_to(mx.triu(LU), common + (m, m)).reshape(P, m, m)
    Bb = mx.broadcast_to(B, common + tuple(B.shape[-2:])).reshape(
        P, m, B.shape[-1])
    pn = np.asarray(piv).reshape(-1, piv.shape[-1])
    perm = np.stack([_pivot_perm(pn[lu_lin[i]], m, reverse=adjoint)
                     for i in range(P)])
    permx = mx.array(perm.reshape(P, m))
    tail = common + tuple(B.shape[-2:])

    def apply_perm(b):
        idx = mx.broadcast_to(permx[..., None], b.shape)
        return mx.take_along_axis(b, idx, axis=1)

    if adjoint:
        # A^T = U^T L^T P^T -> y = U^-T B, z = L^-T y, X = P z
        y = mx.linalg.solve_triangular(U.mT, Bb, upper=False)
        z = mx.linalg.solve_triangular(L.mT, y, upper=True)
        return apply_perm(z).reshape(tail)
    # P L U X = B -> b' = P^-1 B (forward swaps), y = L^-1 b', X = U^-1 y
    Bp = apply_perm(Bb)
    y = mx.linalg.solve_triangular(L, Bp, upper=False)
    return mx.linalg.solve_triangular(U, y, upper=True).reshape(tail)


def _lu_factor_ex(a, pivot=True, check_errors=False):
    # aten _lu_with_info / linalg_lu_factor_ex: packed LU + 1-based pivots
    # + info (index+1 of the first zero U diagonal, else 0).
    if not pivot:
        return _raise("lu pivot=False")
    a = _mx(a)
    lu_, piv = mx.linalg.lu_factor(a)
    piv = piv.astype(mx.int32) + 1
    diag = mx.abs(mx.diagonal(lu_, axis1=-2, axis2=-1))
    has = (diag == 0).astype(mx.int32)
    # argmax gives the first True; anyz gates so a clean row reports 0
    info = (mx.argmax(has, axis=-1) + 1).astype(mx.int32) *         mx.max(has, axis=-1)
    try:
        mx.eval(lu_, piv, info)
    except RuntimeError:
        # the backend LU refuses singular inputs outright; defer so the
        # caller gets a compat error instead of a raw backend crash —
        # covers check_errors=False, where aten still returns
        # LU/pivots/info rather than raising
        return _raise("lu_factor_ex backend refusal (singular)")
    if check_errors and int(mx.max(info).item()) > 0:
        # aten raises "U is singular"; defer so upstream produces it
        return _raise("lu_factor_ex singular")
    return lu_, piv, info


def _triangular_solve(b, A, upper=True, transpose=False,
                      unitriangular=False):
    # aten.triangular_solve -> (solution, cloned A); unitriangular forces
    # a unit diagonal. upper refers to A itself, before any transpose.
    b, A0 = _mx(b), _mx(A)
    A = A0
    if unitriangular:
        eye = mx.eye(A.shape[-2], dtype=A.dtype)
        A = A * (1 - eye) + eye
    if transpose:
        A, upper = A.mT, not upper
    sol = mx.linalg.solve_triangular(A, b, upper=upper)
    return sol, A0


def _cholesky_inverse(u, upper=False):
    # aten.cholesky_inverse takes the FACTOR u (A = u u^T upper, L L^T
    # lower), returns A^-1 — the mx cholesky_inv takes A itself, so build
    # from tri_inv: lower -> inv(L)^T inv(L); upper -> inv(U) inv(U)^T.
    u = _mx(u)
    ui = mx.linalg.tri_inv(u, upper=upper)
    return ui.mT @ ui if not upper else ui @ ui.mT


def _cholesky_solve(b, u, upper=False):
    # aten.cholesky_solve: solve A X = B using the factor — lower: L L^T
    # X = B; upper: U^T U X = B.
    b, u = _mx(b), _mx(u)
    if upper:
        y = mx.linalg.solve_triangular(u.mT, b, upper=False)
        return mx.linalg.solve_triangular(u, y, upper=True)
    y = mx.linalg.solve_triangular(u, b, upper=False)
    return mx.linalg.solve_triangular(u.mT, y, upper=True)


def _linalg_lstsq(a, b, rcond=None, driver=None):
    # aten.linalg_lstsq: SVD min-norm solution. Driver controls which of
    # the four outputs are populated: gelsd/gelss -> residuals(m>n), rank,
    # sv; gels -> residuals only; gelsy/None -> rank scalar only.
    a, b = _mx(a), _mx(b)
    if driver not in (None, "gelsd", "gels", "gelss", "gelsy"):
        return _raise("lstsq driver")
    m, n = a.shape[-2], a.shape[-1]
    U, S, Vt = mx.linalg.svd(a)
    if rcond is None:
        rcond = float(np.finfo(np.float32).eps) * max(m, n)
    smax = mx.max(S, axis=-1, keepdims=True)
    rank_mask = S > rcond * smax
    rank = mx.sum(rank_mask.astype(mx.int32), axis=-1).astype(mx.int64)
    Sinv = mx.where(rank_mask, 1.0 / mx.maximum(S, 1e-30), 0.0)
    k = min(m, n)
    vec_rhs = b.ndim == a.ndim - 1
    b_mat = mx.expand_dims(b, -1) if vec_rhs else b
    Utb = U.mT[..., :k, :] @ b_mat
    sol_mat = Vt.mT[..., :, :k] @ (Utb * Sinv.reshape(
        Sinv.shape + (1,) * (Utb.ndim - Sinv.ndim)))
    sol = sol_mat[..., 0] if vec_rhs else sol_mat
    # aten emits residuals only when every batch matrix has full column
    # rank under gelsd/gelss; gels (QR) computes them whenever m > n.
    full_rank = bool(mx.min(rank).item() == n)
    want_res = driver in ("gelsd", "gels", "gelss") and m > n \
        and (driver == "gels" or full_rank)
    residuals = mx.sum((b_mat - a @ sol_mat) ** 2, axis=-2) if want_res \
        else mx.zeros((0,), dtype=b.dtype)
    if driver == "gels":
        rank = mx.zeros((0,), dtype=mx.int64)
    sv = S if driver in ("gelsd", "gelss") \
        else mx.zeros((0,), dtype=b.dtype)
    return sol, residuals, rank, sv


def _matrix_norm_ord(x, p, dims=(-2, -1)):
    # Shared by linalg_cond and linalg_matrix_norm: ord in {fro,nuc,±1,±2,
    # ±inf} applied across the dim pair.
    x = _mx(x)
    nd = x.ndim
    d0, d1 = dims[0] % nd, dims[1] % nd
    perm = [i for i in range(nd) if i not in (d0, d1)] + [d0, d1]
    x = x.transpose(perm)
    a = mx.abs(x)
    if p in (None, 2):
        return mx.max(mx.linalg.svd(x, compute_uv=False), axis=-1)
    if p == -2:
        return mx.min(mx.linalg.svd(x, compute_uv=False), axis=-1)
    if p == "fro":
        return mx.sqrt(mx.sum(a * a, axis=(-2, -1)))
    if p == "nuc":
        return mx.sum(mx.linalg.svd(x, compute_uv=False), axis=-1)
    if p == 1:
        return mx.max(mx.sum(a, axis=-2), axis=-1)
    if p == -1:
        return mx.min(mx.sum(a, axis=-2), axis=-1)
    if p == float("inf"):
        return mx.max(mx.sum(a, axis=-1), axis=-1)
    if p == float("-inf"):
        return mx.min(mx.sum(a, axis=-1), axis=-1)
    return _raise("matrix norm ord")


def _linalg_cond(a, p=None):
    # aten.linalg_cond: ||A||_p * ||A^-1||_p per ord; ±2 are the
    # largest/smallest singular-value ratio of A (equivalent form).
    a = _mx(a)
    if p in (None, 2, -2):
        sv = mx.linalg.svd(a, compute_uv=False)
        mxv, mnv = mx.max(sv, axis=-1), mx.min(sv, axis=-1)
        return mxv / mnv if p != -2 else mnv / mxv
    ai = mx.linalg.inv(a)
    return _matrix_norm_ord(a, p) * _matrix_norm_ord(ai, p)


def _norm_keepdim(v, dim, keepdim, nd):
    # Re-insert size-1 axes at the reduced positions (torch keepdim form).
    if keepdim:
        ds = dim if isinstance(dim, (list, tuple)) else (dim,)
        for d in sorted(set(d % nd for d in ds)):
            v = mx.expand_dims(v, d)
    return v


def _matrix_power(a, n):
    # aten matrix_power/linalg_matrix_power: n=0 -> I, n<0 -> inv powers.
    a = _mx(a)
    n = int(n)
    if n == 0:
        return mx.broadcast_to(mx.eye(a.shape[-1], dtype=a.dtype), a.shape)
    base = a if n > 0 else mx.linalg.inv(a)
    out = mx.broadcast_to(mx.eye(a.shape[-1], dtype=a.dtype), a.shape)
    for _ in range(abs(n)):
        out = out @ base
    return out


def _info_from_err(e):
    # mx linalg failures carry the LAPACK info as "error code N".
    mm = re.search(r"error code (\d+)", str(e))
    return int(mm.group(1)) if mm else 1


def _linalg_inv_ex(a, check_errors=False):
    # aten.linalg_inv_ex -> (inv, info); info is the LAPACK pivot index of
    # the first failed column — mx surfaces the same code at eval.
    a = _mx(a)
    try:
        ai = mx.linalg.inv(a)
        mx.eval(ai)
        info = mx.zeros(a.shape[:-2], dtype=mx.int32)
    except Exception as e:
        ai = mx.full(a.shape, float("nan"), dtype=a.dtype)
        info = mx.array(_info_from_err(e), dtype=mx.int32)
    return ai, info


def _linalg_cholesky_ex(a, upper=False, check_errors=False):
    # aten.linalg_cholesky_ex -> (L, info). mx's cholesky does not fail on
    # non-PSD input but leaves a non-positive diagonal where LAPACK potrf
    # stops — info is that index + 1.
    a = _mx(a)
    L = mx.linalg.cholesky(a, upper=upper)
    diag = np.array(mx.diagonal(L, axis1=-2, axis2=-1))
    info = np.zeros(a.shape[:-2], dtype=np.int32)
    for bidx in np.ndindex(diag.shape[:-1] or (1,)):
        row = diag if a.ndim == 2 else diag[bidx]
        z = np.flatnonzero(~np.isfinite(row) | (row <= 0))
        if z.size:
            info[bidx if a.ndim > 2 else ()] = int(z[0]) + 1
    info = mx.array(info)
    return L, info


def _linalg_solve_ex_pair(a, b, left=True, check_errors=False):
    # aten.linalg_solve_ex -> (solve(A,B), info); left=False solves X A=B.
    res, _, _, info = _linalg_solve_ex(a, b, left, check_errors)
    return res, info

def _sort(a, dim=-1, descending=False, stable=False, **k):
    """aten.sort: values + indices along dim. stable=True is DEFERRED: mx
    gives no stability guarantee we can check, so we refuse rather than
    guess (the card's defer rule)."""
    if stable:
        return _raise("stable sort: mx gives no stability guarantee")
    x = _mx(a)
    order = mx.argsort(x, axis=dim)
    if descending:
        shape = order.shape
        rev = [slice(None)] * order.ndim
        rev[dim if dim >= 0 else dim + order.ndim] = slice(None, None, -1)
        order = order[tuple(rev)]
    vals = mx.take_along_axis(x, order, axis=dim)
    return vals, order


def _argsort(a, dim=-1, descending=False, stable=False, **k):
    """aten.argsort: the index tensor only; same defer on stable."""
    vals, order = _sort(a, dim, descending, stable)
    return order


def _msort(a, **k):
    """aten.msort: sort along dim 0."""
    vals, _ = _sort(a, 0)
    return vals


def _roll(a, shifts, dims=None, **k):
    """aten.roll: wrap-around shift, no wrap in the flat view - per-dim
    numpy-style slicing on a doubled axis pair."""
    x = _mx(a)
    n = x.ndim
    if dims is None:
        # torch flattens when dims is None and takes a scalar or a
        # one-element shifts tuple; a longer tuple is refused ("shifts
        # and dimensions must align") - match that refusal
        if isinstance(shifts, (list, tuple)):
            if len(shifts) != 1:
                raise ValueError("roll: shifts and dimensions must align "
                                 "(scalar shifts required when dims is None)")
            shifts = shifts[0]
        shape = x.shape
        x = _roll(x.reshape(1, -1), shifts, 1).reshape(shape)
        return x
    dims = [dims] if isinstance(dims, int) else list(dims)
    scalar = not isinstance(shifts, (list, tuple))
    shifts = [shifts] if scalar else list(shifts)
    # torch requires len(shifts) == len(dims) (a scalar counts as one) and
    # refuses otherwise; match it instead of broadcasting
    if len(shifts) != len(dims):
        raise ValueError("roll: shifts and dimensions must align")
    if scalar and len(dims) > 1:
        raise ValueError("roll: shifts and dimensions must align")
    for d, sh in zip(dims, shifts):
        size = x.shape[d]
        if size == 0:
            continue
        sh = sh % size
        if sh == 0:
            continue
        # explicit per-axis slices: ... would hit the trailing axes instead
        head_sl = [slice(None)] * n
        tail_sl = [slice(None)] * n
        head_sl[d] = slice(0, size - sh)
        tail_sl[d] = slice(size - sh, size)
        x = mx.concatenate([x[tuple(tail_sl)], x[tuple(head_sl)]], axis=d)
    return x


def _nan_to_num(a, nan=0.0, posinf=None, neginf=None, **k):
    """aten.nan_to_num: mx.nan_to_num carries the same nan/posinf/neginf
    keyword contract (posinf/neginf default to the dtype's finfo bounds on
    floats) and is a no-op on integer input, like torch; the hand-rolled
    finfo form used to raise on integer dtypes."""
    return mx.nan_to_num(_mx(a), nan=nan, posinf=posinf, neginf=neginf)


def _nansum(a, dim=None, keepdim=False, dtype=None, **k):
    """aten.nansum: NaN cells count as 0 in the reduction (mx.sum over the
    nan_to_num result), then optional dim/keepdim like torch; dtype is an
    output cast (unknown torch dtypes raise for the CPU fallback)."""
    x = _mx(a)
    x = mx.where(mx.isnan(x), mx.array(0.0, dtype=x.dtype), x)
    out = x.sum() if dim is None else x.sum(axis=dim, keepdims=bool(keepdim))
    return _maybe_cast(out, "nansum dtype", dtype)


def _nanmean(a, dim=None, keepdim=False, dtype=None, **k):
    """aten.nanmean: mean over the non-NaN cells only - the nansum divided
    by the per-slice NaN count, so all-NaN slices give NaN like torch;
    dtype is an output cast (unknown torch dtypes raise for the CPU
    fallback)."""
    x = _mx(a)
    mask = mx.isnan(x)
    zeroed = mx.where(mask, mx.array(0.0, dtype=x.dtype), x)
    good = (~mask).sum() if dim is None else (~mask).sum(axis=dim, keepdims=bool(keepdim))
    total = zeroed.sum() if dim is None else zeroed.sum(axis=dim, keepdims=bool(keepdim))
    out = total / good
    return _maybe_cast(out, "nanmean dtype", dtype)


def _softmax(a, dim=-1, dtype=None, **k):
    out = mx.softmax(_mx(a), axis=dim)
    return _maybe_cast(out, "softmax dtype", dtype)

def _group_norm(a, num_groups, w=None, b=None, eps=1e-5):
    # torch NCHW; mlx 0.32 has no fast.group_norm - normalize per group.
    x = _mx(a)
    n, c = x.shape[0], x.shape[1]
    xg = x.reshape(n, num_groups, -1)
    mean = xg.mean(axis=-1, keepdims=True)
    var = ((xg - mean) ** 2).mean(axis=-1, keepdims=True)
    xn = ((xg - mean) / mx.sqrt(var + eps)).reshape(x.shape)
    if w is not None:
        xn = xn * _mx(w).reshape(1, -1, 1, 1)
    if b is not None:
        xn = xn + _mx(b).reshape(1, -1, 1, 1)
    return xn

def _interpolate(a, size=None, scale_factor=None, mode="nearest",
                 align_corners=None, recompute_scale_factor=None, **k):
    # torch NCHW; nearest-neighbor upsample (the SD UNet upsampler mode).
    if mode != "nearest":
        return _raise("interpolate mode " + str(mode))
    x = _mx(a).transpose(0, 2, 3, 1)  # NHWC
    n, h, w, c = x.shape
    if size is not None:
        th, tw = (size if isinstance(size, (list, tuple)) else (size, size))
    else:
        sf = scale_factor if isinstance(scale_factor, (list, tuple)) else (scale_factor, scale_factor)
        th, tw = int(h * sf[0]), int(w * sf[1])
    yi = (mx.arange(th) * (h / th)).astype(mx.int32)
    xi = (mx.arange(tw) * (w / tw)).astype(mx.int32)
    return x[:, yi][:, :, xi].transpose(0, 3, 1, 2)


def _bitwise_or_logical(a, b, bitop, logop):
    a, b = _mx(a), _mx(b)
    _float_dts = (mx.float32, mx.float16, mx.bfloat16)
    if a.dtype in _float_dts or b.dtype in _float_dts:
        _b = getattr(mx, "bool_", None) or mx.uint8
        return logop(a.astype(_b), b.astype(_b))
    return bitop(a, b)

_SHIFT_BITS = None
def _shift_bits(dt):
    global _SHIFT_BITS
    if _SHIFT_BITS is None:
        _SHIFT_BITS = {getattr(mx, n): w for n, w in (
            ("int8", 8), ("uint8", 8), ("int16", 16), ("uint16", 16),
            ("int32", 32), ("uint32", 32), ("int64", 64), ("uint64", 64))
            if hasattr(mx, n)}
    return _SHIFT_BITS.get(dt, 64)



def _searchsorted(sorted_seq, values, out_int32=False, right=False,
                  side=None, out=None, sorter=None, **k):
    # torch's right/side select the insertion edge; `out` has no mx
    # equivalent -> raise so the node falls back to torch CPU.
    if out is not None:
        _raise("searchsorted out")
    s = "right" if right else (side if side in ("left", "right") else "left")
    seq = _mx(sorted_seq)
    v = values if isinstance(values, mx.array) else mx.array(values)
    sr = _mx(sorter) if sorter is not None else None
    # the omarchy SearchSorted kernel ships f32/f16/bf16/i32/u32 (i64
    # additionally wants shader_int64, which e.g. lavapipe lacks); any
    # other input dtype — small ints included — refuses at eval with no
    # torch fallback, so the whole op body — sorter take included —
    # runs on an explicit CPU stream, the same call _mode and _kthvalue
    # make. The sorter only ever feeds an int32 take, so it needs the
    # CPU stream only when its own cast input is >32-bit.
    shipped = (mx.float32, mx.float16, mx.bfloat16, mx.int32, mx.uint32)
    wide = (seq.dtype not in shipped or v.dtype not in shipped or
            (sr is not None and sr.dtype.size > 4))

    def _rows():
        s_ = seq if sr is None else mx.take(
            seq, sr.astype(mx.int32), axis=-1)
        n = s_.shape[-1] if s_.ndim else 0
        # mx.searchsorted is 1-D only, so a batched sequence ranks per
        # leading row; aten requires values scalar or same-rank with
        # matching leading dims there.
        if s_.ndim == 1:
            return mx.searchsorted(s_, v, side=s)
        if v.ndim > 0 and (v.ndim != s_.ndim or v.shape[:-1] != s_.shape[:-1]):
            return _raise("searchsorted input shape")
        rows = s_.reshape(-1, n)
        if v.ndim == 0:
            return mx.stack(
                [mx.searchsorted(rows[i], v, side=s)
                 for i in range(rows.shape[0])]).reshape(s_.shape[:-1])
        vrows = v.reshape(-1, v.shape[-1])
        return mx.stack(
            [mx.searchsorted(rows[i], vrows[i], side=s)
             for i in range(rows.shape[0])]).reshape(v.shape)

    if wide:
        with mx.stream(mx.cpu):
            r = _rows()
    else:
        r = _rows()
    return r.astype(mx.int32 if out_int32 else mx.int64)

def _bucketize(input, boundaries, out_int32=False, right=False, **k):
    # aten.bucketize(v, boundaries): searchsorted against a 1-D boundary
    # tensor — the same lowering with boundaries as the sequence.
    return _searchsorted(boundaries, input, out_int32=out_int32, right=right)

def _bincount(input, weights=None, minlength=0, **k):
    # aten.bincount: 1-D non-negative ints -> counts of length
    # max(minlength, input.max()+1); empty input -> zeros(minlength).
    # No weights -> int64; weights -> the weights dtype.
    idx = _mx(input)
    if idx.ndim != 1:
        _raise("bincount ndim")
    if idx.dtype not in (mx.int8, mx.int16, mx.int32, mx.int64,
                         mx.uint8, mx.uint16, mx.uint32, mx.uint64):
        _raise("bincount dtype")
    n = int(minlength)
    if idx.size:
        lo = int(mx.min(idx).item())
        if lo < 0:
            _raise("bincount negative")
        n = max(n, int(mx.max(idx).item()) + 1)
    w = _mx(weights) if weights is not None else None
    out = mx.zeros((n,), dtype=w.dtype if w is not None else mx.int64)
    if idx.size:
        out = out.at[idx].add(w if w is not None else mx.ones(idx.shape, dtype=out.dtype))
    return out

# ---------------- lowering tables ----------------

# torch-level function objects -> lowering. Built lazily below so missing
# attributes on any given torch build can't break the import.
def _coerce_index(v):
    # fx graphs under dynamic shapes carry torch.SymInt/SymBool indices;
    # mx slicing needs concrete python scalars. Coerce recursively through
    # slices and tuples; tensors/arrays pass through for advanced indexing.
    if isinstance(v, torch.SymInt):
        return int(v)
    if isinstance(v, torch.SymBool):
        return bool(v)
    if isinstance(v, torch.SymFloat):
        return float(v)
    if isinstance(v, slice):
        return slice(_coerce_index(v.start), _coerce_index(v.stop),
                     _coerce_index(v.step))
    if isinstance(v, (tuple, list)):
        return type(v)(_coerce_index(x) for x in v)
    return v


def _has_bool_index(idx):
    # aten reads a bool index tensor as a mask (masked positions), never as
    # 0/1 integers - and the backend's gather path treats a bool array as
    # 0/1 silently, so every index-family site defers on bool rather than
    # read or write wrong positions.
    if isinstance(idx, (tuple, list)):
        return any(_has_bool_index(v) for v in idx)
    if isinstance(idx, mx.array):
        return mx.issubdtype(idx.dtype, mx.bool_)
    if isinstance(idx, torch.Tensor):
        return idx.dtype == torch.bool
    return False


def _int_index(i, name):
    # an int-typed index for take/gather/index_select-family ops: defer a
    # bool tensor instead of casting a mask to 0/1.
    if _has_bool_index(i):
        return _raise(f"{name}: a bool index tensor is a mask in aten, not an int index")
    return _mx(i).astype(mx.int32)


def _bool_mask(m, name):
    # masked_fill's mask is bool by contract; a non-bool arg defers to the
    # fallback rather than silently astype (aten raises on non-bool masks).
    mm = _mx(m)
    if not mx.issubdtype(mm.dtype, mx.bool_):
        return _raise(f"{name}: mask must be a bool tensor")
    return mm


def _aten_index(a, idx):
    # aten.index(self, indices): a bool entry is a mask; the backend's tuple
    # gather would read it as 0/1 positions, so defer.
    if _has_bool_index(idx):
        return _raise("aten.index: a bool index tensor is a mask in aten, not an int index")
    return a[tuple(_mx(i) if isinstance(i, (torch.Tensor, list)) else i
                   for i in (idx if isinstance(idx, (list, tuple)) else (idx,)))]

def _elu(a, alpha=1.0, scale=1.0, input_scale=1.0):
    # aten.elu(input, alpha=1, scale=1, input_scale=1):
    #   scale*x when x > 0, else alpha*scale*(exp(input_scale*x) - 1);
    # fp16/bf16 inputs compute in fp32 opmath and round once.
    a = _mx(a)
    f = a.astype(mx.float32) if a.dtype in (mx.bfloat16, mx.float16) else a
    out = mx.where(mx.greater(f, 0.0), scale * f,
                   scale * alpha * (mx.exp(input_scale * f) - 1.0))
    return out.astype(a.dtype)


def _selu(a):
    # aten.selu is elu at the published constants (scale
    # 1.0507009873554805, alpha 1.6732632423543772, input_scale 1).
    return _elu(a, alpha=1.6732632423543772, scale=1.0507009873554805)


def _celu(a, alpha=1.0):
    # aten.celu(input, alpha=1): max(0,x) + min(0, alpha*(exp(x/alpha)-1)).
    a = _mx(a)
    f = a.astype(mx.float32) if a.dtype in (mx.bfloat16, mx.float16) else a
    out = mx.maximum(f, 0.0) + mx.minimum(alpha * (mx.exp(f / alpha) - 1.0), 0.0)
    return out.astype(a.dtype)


def _hardsigmoid(a, inplace=False):
    # aten.hardsigmoid(input): 0 for x <= -3, 1 for x >= 3, x/6 + 0.5 in
    # the band — clamp(x + 3, 0, 6) / 6. The inplace flag is an aten
    # alias detail, not an extra computation.
    a = _mx(a)
    f = a.astype(mx.float32) if a.dtype in (mx.bfloat16, mx.float16) else a
    return (mx.minimum(mx.maximum(f + 3.0, 0.0), 6.0) / 6.0).astype(a.dtype)


def _hardswish(a, inplace=False):
    # aten.hardswish(input): x * hardsigmoid(x) — the MobileNetV3
    # activation, same +-3 thresholds as hardsigmoid.
    a = _mx(a)
    f = a.astype(mx.float32) if a.dtype in (mx.bfloat16, mx.float16) else a
    return (f * (mx.minimum(mx.maximum(f + 3.0, 0.0), 6.0) / 6.0)).astype(a.dtype)


def _hardshrink(a, lambd=0.5):
    # aten.hardshrink(input, lambd=0.5): x where |x| > lambd, else 0.
    # No f32 opmath: torch quantizes the lambd scalar into the input
    # dtype before comparing, so a bf16 0.6 thresholds at 0.6015625.
    a = _mx(a)
    return mx.where(mx.greater(mx.abs(a), lambd), a, mx.zeros_like(a))


def _softshrink(a, lambd=0.5):
    # aten.softshrink(input, lambd=0.5): x - lambd where x > lambd,
    # x + lambd where x < -lambd, else 0. Compares and subtracts in the
    # input dtype like torch — lambd quantizes there first.
    a = _mx(a)
    return mx.where(mx.greater(a, lambd), a - lambd,
                    mx.where(mx.less(a, -lambd), a + lambd, mx.zeros_like(a)))


def _tanhshrink(a):
    # F.tanhshrink(input): x - tanh(x). No aten op — reaches the table
    # through FUNC_TABLE's functional mapping. No params.
    a = _mx(a)
    f = a.astype(mx.float32) if a.dtype in (mx.bfloat16, mx.float16) else a
    return (f - mx.tanh(f)).astype(a.dtype)


def _softsign(a):
    # F.softsign(input): x / (1 + |x|). No aten op — FUNC_TABLE
    # functional mapping. No params.
    a = _mx(a)
    f = a.astype(mx.float32) if a.dtype in (mx.bfloat16, mx.float16) else a
    return (f / (1.0 + mx.abs(f))).astype(a.dtype)


def _log1p(a, inplace=False):
    # aten.log1p(input): log(1 + x) with the small-x accuracy the naive
    # log(1+x) form loses — -1 -> -inf, below -1 -> NaN. The inplace
    # flag is an aten alias detail, not an extra computation.
    a = _mx(a)
    f = a.astype(mx.float32) if a.dtype in (mx.bfloat16, mx.float16) else a
    return mx.log1p(f).astype(a.dtype)


def _expm1(a, inplace=False):
    # aten.expm1(input): exp(x) - 1 with the small-x accuracy the
    # exp(x)-1 form cancels away. Same alias detail as log1p_.
    a = _mx(a)
    f = a.astype(mx.float32) if a.dtype in (mx.bfloat16, mx.float16) else a
    return mx.expm1(f).astype(a.dtype)


def _logaddexp(a, b):
    # aten.logaddexp(input, other): log(exp(a) + exp(b)), computed as
    # max + log1p(exp(-|a-b|)). A pair of -inf gives -inf; one +inf
    # side gives +inf. No params.
    a, b = _mx(a), _mx(b)
    if a.dtype in (mx.bfloat16, mx.float16) or b.dtype in (mx.bfloat16, mx.float16):
        return mx.logaddexp(a.astype(mx.float32), b.astype(mx.float32)).astype(
            mx.result_type(a.dtype, b.dtype))
    return mx.logaddexp(a, b)


def _softplus(a, beta=1, threshold=20):
    # aten.softplus(input, beta=1, threshold=20):
    #   log1p(exp(beta*x)) / beta, and the linear x when beta*x > threshold
    #   (strictly greater — the equality point keeps the log branch). The
    #   linear tail also keeps exp(beta*x) finite for large inputs.
    a = _mx(a)
    f = a.astype(mx.float32) if a.dtype in (mx.bfloat16, mx.float16) else a
    bx = f * beta
    out = mx.where(bx > threshold, f, mx.log1p(mx.exp(bx)) / beta)
    return out.astype(a.dtype)


def _mish(a, inplace=False):
    # aten.mish(input): x * tanh(softplus(x)) under softplus' defaults
    # (beta=1, threshold=20).
    a = _mx(a)
    f = a.astype(mx.float32) if a.dtype in (mx.bfloat16, mx.float16) else a
    sp = mx.where(f > 20, f, mx.log1p(mx.exp(f)))
    return (f * mx.tanh(sp)).astype(a.dtype)



def _diag_extract(a, diagonal=0):
    # aten.diag 2-D extract: elements (r0+i, c0+i), r0 = max(0,-k),
    # c0 = max(0,k); flat index i*(m+1) + r0*m + c0.
    a = _mx(a)
    n, m = a.shape
    k = int(diagonal)
    r0, c0 = max(0, -k), max(0, k)
    cnt = min(n - r0, m - c0)
    if cnt <= 0:
        return mx.zeros((0,), dtype=a.dtype)
    idx = mx.arange(cnt, dtype=mx.int32) * (m + 1) + (r0 * m + c0)
    return mx.take(mx.reshape(a, (-1,)), idx, axis=0)


def _diag_embed(a, offset=0, dim1=-2, dim2=-1):
    # aten.diag_embed: input (..., n) -> (..., N, N), N = n+|offset|, with
    # the matrix at dims (dim1, dim2) and the value x[..., k] at position
    # (i, j) where j - i == offset, i.e. x-index = i + min(0, offset).
    a = _mx(a)
    if a.ndim == 0:
        return _raise("diag_embed scalar")
    n = a.shape[-1]
    k = int(offset)
    N = n + abs(k)
    xp = mx.pad(a, [(0, 0)] * (a.ndim - 1) + [(0, N - n)])
    ii = mx.clip(mx.arange(N, dtype=mx.int32) + min(0, k), 0, N - 1)
    xr = mx.take(xp, ii, axis=-1)
    mask = (mx.arange(N)[None, :] - mx.arange(N)[:, None]) == k
    out = xr[..., :, None] * mask.astype(xr.dtype)
    nd = out.ndim
    d1, d2 = sorted(d % nd for d in (dim1, dim2))
    if d1 == d2:
        return _raise("diag_embed dims")
    if (d1, d2) != (nd - 2, nd - 1):
        out = mx.moveaxis(out, (-2, -1), (d1, d2))
    return out


def _diag(a, diagonal=0):
    a = _mx(a)
    if a.ndim == 1:
        return _diag_embed(a, offset=diagonal, dim1=-2, dim2=-1)
    if a.ndim == 2:
        return _diag_extract(a, diagonal)
    return _raise("diag dims")


def _trace(a):
    a = _mx(a)
    if a.ndim != 2:
        return _raise("trace dims")
    return mx.sum(_diag_extract(a, 0))


def _fliplr(a):
    # aten fliplr = self.flip({1}), requires ndim >= 2.
    a = _mx(a)
    if a.ndim < 2:
        return _raise("fliplr dims")
    return mx.flip(a, axis=1)


def _flipud(a):
    # aten flipud = self.flip({0}), requires ndim >= 1.
    a = _mx(a)
    if a.ndim < 1:
        return _raise("flipud dims")
    return mx.flip(a, axis=0)


def _tri_indices(row, col, offset, upper):
    # tril_indices/triu_indices: the (2, K) coordinate tensor. K is closed
    # form (data-independent shape); the qualifying flat indices surface
    # by sorting masked entries to a sentinel.
    row, col, off = int(row), int(col), int(offset)
    flat = mx.arange(row * col, dtype=mx.int32)
    r = flat // col
    c = flat % col
    mask = c - r <= off if not upper else c - r >= off
    key = mx.where(mask, flat, mx.full(flat.shape, row * col, dtype=mx.int32))
    if upper:
        K = sum(max(0, col - max(0, i + off)) for i in range(row))
    else:
        K = sum(max(0, min(col, i + off + 1)) for i in range(row))
    fi = mx.sort(key)[:K]
    return mx.stack([fi // col, fi % col]).astype(mx.int64)


def _fmod(a, b):
    # torch.fmod is the C trunc remainder (sign follows the dividend),
    # not Python floor-mod. An infinite divisor yields the dividend in
    # torch (a/b = +-0, so the correction term vanishes); the naive
    # a - b*trunc(a/b) computes b*0 = NaN on the GPU float path, so gate it -
    # but only for finite dividends: an infinite dividend is NaN in torch.
    a, b = _mx(a), _mx(b)
    r = a - mx.trunc(a / b) * b
    gate = mx.where(mx.isfinite(a), a, r)
    return mx.where(mx.isinf(b), gate, r)

def _remainder(a, b):
    # torch.remainder is the floor remainder (sign follows the divisor,
    # rounding the quotient toward -inf); MLX's remainder matches. Infinite
    # divisors follow x - y*floor(x/y) with the true floor of the subnormal
    # quotient: the quotient's sign matches a*b, so floor(+tiny) = 0 -> x,
    # floor(-tiny) = -1 -> x + y (the divisor's signed infinity); a zero
    # dividend stays 0 and a NaN or infinite dividend stays NaN. The GPU
    # float_modulo NaNs on all of these (inf*0), so gate them.
    a, b = _mx(a), _mx(b)
    r = mx.remainder(a, b)
    ifinf = mx.where(a == 0, a, mx.where(a * b > 0, a, b))
    ifinf = mx.where(mx.isnan(a), a, ifinf)
    ifinf = mx.where(mx.isfinite(a), ifinf, r)
    return mx.where(mx.isinf(b), ifinf, r)

def _glu(a, dim=-1):
    # aten.glu(input, dim=-1): halves along dim, a * sigmoid(b). A scalar
    # or an odd-sized dim is an error in aten too.
    a = _mx(a)
    if a.ndim == 0 or a.shape[dim % a.ndim] % 2:
        return _raise("glu")
    f = a.astype(mx.float32) if a.dtype in (mx.bfloat16, mx.float16) else a
    lo, hi = mx.split(f, 2, axis=dim % a.ndim)
    return (lo * mx.sigmoid(hi)).astype(a.dtype)

def _leaky_relu(a, negative_slope=0.01, inplace=False):
    # aten.leaky_relu(input, negative_slope=0.01): x when x >= 0, else
    # negative_slope * x. >= 0 keeps the zero point on the x branch.
    a = _mx(a)
    f = a.astype(mx.float32) if a.dtype in (mx.bfloat16, mx.float16) else a
    out = mx.where(mx.greater_equal(f, 0.0), f, f * negative_slope)
    return out.astype(a.dtype)


def _hardtanh(a, min_val=-1.0, max_val=1.0, inplace=False):
    # aten.hardtanh(input, min_val=-1, max_val=1): elementwise clamp.
    return mx.clip(_mx(a), min_val, max_val)


def _threshold(a, threshold, value, inplace=False):
    # aten.threshold(input, threshold, value): x when x > threshold, else
    # the constant value (strictly greater — x == threshold yields value).
    a = _mx(a)
    f = a.astype(mx.float32) if a.dtype in (mx.bfloat16, mx.float16) else a
    out = mx.where(mx.greater(f, threshold), f, value)
    return out.astype(a.dtype)


def _prelu(a, weight):
    # aten.prelu(input, weight): x when x >= 0, else x * weight. weight is a
    # scalar tensor or one element per channel on dim 1.
    a = _mx(a)
    f = a.astype(mx.float32) if a.dtype in (mx.bfloat16, mx.float16) else a
    w = _mx(weight)
    if w.ndim == 1 and f.ndim >= 2 and w.shape[0] == f.shape[1]:
        w = mx.reshape(w, [1, w.shape[0]] + [1] * (f.ndim - 2))
    elif w.ndim == 1 and w.shape[0] != 1:
        return _raise("prelu weight")
    return mx.where(mx.greater_equal(f, 0.0), f, f * w).astype(a.dtype)


def _rrelu(a, lower=0.125, upper=1.0 / 3.0, training=False, generator=None):
    # aten.rrelu in eval mode is leaky_relu at the mean of [lower, upper].
    # training samples a per-element slope from a generator, which has no
    # deterministic lowering here.
    if training:
        return _raise("rrelu training")
    return _leaky_relu(a, (lower + upper) / 2.0)


def _rrelu_with_noise(a, noise=None, lower=1.0 / 8.0, upper=1.0 / 3.0,
                      training=False, generator=None):
    # aten.rrelu_with_noise_functional returns (out, noise). In eval the
    # supplied noise passes through untouched; in training aten samples
    # fresh noise itself, so we do the same on device.
    a = _mx(a)
    if not training:
        n = _mx(noise) if noise is not None else mx.zeros(
            a.shape, dtype=a.dtype)
        return _leaky_relu(a, (lower + upper) / 2.0), n
    n = mx.random.uniform(float(lower), float(upper), a.shape,
                          dtype=a.dtype)
    return mx.where(mx.greater_equal(a, 0.0), a, a * n), n
def _dir_stack(t, kind):
    # aten.hstack/vstack/dstack/column_stack/row_stack take Tensor[] and
    # concatenate on a fixed axis with promotion: vstack pads 1-D inputs to
    # (1,N), dstack pads 1-D to (1,N,1) and 2-D to (M,N,1), column_stack
    # pads 1-D to (N,1), and hstack concatenates on axis 0 for all-1-D
    # input, else axis 1. row_stack is vstack under a second name.
    xs = [_mx(x) for x in t]
    if kind == "hstack":
        axis = 0 if all(x.ndim <= 1 for x in xs) else 1
    elif kind == "vstack":
        xs = [mx.reshape(x, (1, -1)) if x.ndim == 1 else x for x in xs]
        axis = 0
    elif kind == "dstack":
        xs = [mx.reshape(x, (1, x.shape[0], 1)) if x.ndim == 1 else
              mx.reshape(x, (x.shape[0], x.shape[1], 1)) if x.ndim == 2 else x
              for x in xs]
        axis = 2
    else:  # column_stack
        xs = [mx.reshape(x, (-1, 1)) if x.ndim == 1 else x for x in xs]
        axis = 1
    return _cat_impl(xs, axis)


def _dir_split(a, indices_or_sections, kind):
    # aten.hsplit/vsplit/dsplit split on a fixed axis (hsplit axis 1 for
    # ndim >= 2, else axis 0; vsplit axis 0 with ndim >= 2; dsplit axis 2
    # with ndim >= 3) by a section count or a list of split indices — an
    # int is a section count, a list is split points, not sizes.
    a = _mx(a)
    if kind == "hsplit":
        axis = 1 if a.ndim >= 2 else 0
    elif kind == "vsplit":
        if a.ndim < 2:
            return _raise("vsplit")
        axis = 0
    else:
        if a.ndim < 3:
            return _raise("dsplit")
        axis = 2
    return tuple(mx.split(a, indices_or_sections, axis=axis))


def _unflatten(a, dim, sizes):
    # aten.unflatten(input, dim, sizes): reshape one dim to `sizes`; at most
    # one -1 entry is allowed and infers from the dim size.
    a = _mx(a)
    dim = dim % a.ndim
    sizes = list(sizes)
    if sizes.count(-1) > 1:
        return _raise("unflatten -1")
    if -1 in sizes:
        known = 1
        for s in sizes:
            if s != -1:
                known *= s
        if a.shape[dim] % known:
            return _raise("unflatten size")
        sizes[sizes.index(-1)] = a.shape[dim] // known
    shape = list(a.shape[:dim]) + sizes + list(a.shape[dim + 1:])
    return mx.reshape(a, shape)
def _pixel_shuffle(a, upscale_factor):
    # aten.pixel_shuffle(input, r): (N, C*r*r, H, W) -> (N, C, H*r, W*r)
    # by moving the r*r channel blocks into the spatial dims.
    a = _mx(a)
    if a.ndim < 3 or upscale_factor <= 0:
        return _raise("pixel_shuffle")
    r = upscale_factor
    n = a.shape[-3] // (r * r)
    if a.shape[-3] != n * r * r:
        return _raise("pixel_shuffle channels")
    lead = a.shape[:-3]
    h, w = a.shape[-2:]
    x = mx.reshape(a, lead + (n, r, r, h, w))
    # permute to (..., n, h, r, w, r) — move the two r dims out in order.
    d = x.ndim
    order = list(range(d - 5)) + [d - 5, d - 2, d - 4, d - 1, d - 3]
    x = mx.transpose(x, axes=order)
    return mx.reshape(x, lead + (n, h * r, w * r))


def _pixel_unshuffle(a, downscale_factor):
    # aten.pixel_unshuffle(input, r): (N, C, H, W) -> (N, C*r*r, H/r, W/r)
    if a.ndim < 3 or downscale_factor <= 0:
        return _raise("pixel_unshuffle")
    r = downscale_factor
    h, w = a.shape[-2:]
    if h % r or w % r:
        return _raise("pixel_unshuffle size")
    lead = a.shape[:-3]
    c = a.shape[-3]
    x = mx.reshape(a, lead + (c, h // r, r, w // r, r))
    d = x.ndim
    order = list(range(d - 5)) + [d - 5, d - 3, d - 1, d - 4, d - 2]
    x = mx.transpose(x, axes=order)
    return mx.reshape(x, lead + (c * r * r, h // r, w // r))


def _one_hot(a, num_classes=-1):
    # aten.one_hot(self, num_classes=-1): int64 input -> one-hot rows of
    # num_classes (or max+1 when -1); out-of-range classes stay all-zero.
    a = _mx(a)
    if num_classes == -1:
        if a.size == 0:
            return _raise("one_hot empty")
        num_classes = int(np.array(mx.max(a)).item()) + 1
    if num_classes <= 0:
        return _raise("one_hot num_classes")
    return (mx.equal(a[..., None],
                     mx.arange(num_classes))).astype(mx.int64)
def _scatter(a, dim, index, src, add=False):
    # aten.scatter(input, dim, index, src) writes src into input at the
    # indexed positions along dim; scatter_add accumulates instead. The
    # .value overloads pass a Scalar in place of src.
    #
    # torch walks the index positions in row-major order: a later write to
    # an already-written position wins (scatter) and scatter_add adds onto
    # the value the earlier writes left. put_along_axis leaves that order
    # undefined, so under duplicate indices it diverges from torch — the
    # writes go one position at a time here, in torch's order. 2-D only;
    # higher ranks defer to CPU rather than guess.
    a = _mx(a)
    if a.ndim != 2:
        return _raise(f"scatter rank {a.ndim}")
    idx = _mx(index).astype(mx.int32)
    idx_np = np.array(idx)
    dim = dim % a.ndim
    scalar_src = not hasattr(src, "shape")
    if scalar_src:
        src_mx = mx.full(idx.shape, src, dtype=a.dtype)
    else:
        src_mx = _mx(src)
    rows, cols = a.shape
    row_grid = mx.arange(rows)[:, None]
    col_grid = mx.arange(cols)[None, :]
    cur = a
    for pos in np.ndindex(idx_np.shape):
        i, j = int(pos[0]), int(pos[1])
        trow = int(idx_np[i, j]) if dim == 0 else i
        tcol = j if dim == 0 else int(idx_np[i, j])
        val = src_mx[i, j]
        mask = (row_grid == trow) & (col_grid == tcol)
        if add:
            held = mx.take(mx.flatten(cur), mx.array(trow * cols + tcol))
            cur = mx.where(mask, held + val.astype(cur.dtype), cur)
        else:
            cur = mx.where(mask, val.astype(cur.dtype), cur)
    return cur.astype(a.dtype)


def _axis_key(nd, dim, index):
    key = [slice(None)] * nd
    key[dim % nd] = index
    return tuple(key)


def _slice_index_for_dim(a, dim, index):
    # index_copy/fill take a 1-D index for one dim; put_along_axis wants
    # the index grid broadcast over the slice it writes.
    idx = _mx(index).astype(mx.int32)
    shape = [1] * a.ndim
    shape[int(dim) % a.ndim] = idx.shape[0]
    slice_shape = list(a.shape)
    slice_shape[int(dim) % a.ndim] = idx.shape[0]
    return mx.broadcast_to(idx.reshape(shape), tuple(slice_shape))


def _masked_scatter(a, mask, source):
    # aten.masked_scatter(self, mask, source): source's flat elements fill
    # the True positions in row-major order. torch errors when source has
    # fewer elements than Trues — deferred, not wrapped. cumsum gives each
    # True position its ordinal into source.
    a = _mx(a)
    m = _bool_mask(mask, "aten.masked_scatter").reshape(-1)
    src = _mx(source).reshape(-1)
    n_src = src.shape[0]
    n_true = int(np.asarray(m).sum())
    if n_src < n_true:
        return _raise("aten.masked_scatter short source")
    flat = a.reshape(-1)
    order = mx.cumsum(m.astype(mx.int32)) - 1
    got = src[mx.maximum(order, 0)]
    return mx.where(m, got, flat).reshape(a.shape)
def _index_copy(a, dim, index, src):
    # aten.index_copy: 1-D index along dim, src same shape as a except at
    # dim where it is len(index). put_along_axis (last-wins) matches
    # torch's row-major write order for duplicate indices.
    a, src = _mx(a), _mx(src)
    dim = dim % a.ndim
    idx = _mx(index).astype(mx.int32)
    # aten gates: index is 0/1-D, values in [0, n), src shape is a's
    # shape except at dim where it equals index.numel().
    if idx.ndim > 1:
        return _raise("aten.index_copy index ndim")
    n = a.shape[dim]
    if idx.size and (int(mx.min(idx)) < 0 or int(mx.max(idx)) >= n):
        return _raise("aten.index_copy index out of bounds")
    if src.ndim != a.ndim or src.shape[dim] != idx.shape[0] or \
            src.shape[:dim] + src.shape[dim + 1:] != \
            a.shape[:dim] + a.shape[dim + 1:]:
        return _raise("aten.index_copy source shape")
    shape = [1] * dim + [idx.shape[0]] + [1] * (a.ndim - dim - 1)
    full = mx.broadcast_to(idx.reshape(shape), src.shape)
    return mx.put_along_axis(a, full, src.astype(a.dtype), axis=dim)


def _index_fill(a, dim, index, value):
    # aten.index_fill: positions along dim listed in index get `value`
    # (a Scalar on the int_Scalar overload, a 0-d Tensor on int_Tensor).
    a = _mx(a)
    dim = dim % a.ndim
    n = a.shape[dim]
    idx = _mx(index).astype(mx.int32)
    if idx.ndim > 1:
        return _raise("aten.index_fill index ndim")
    # aten accepts i in [-n, n): negatives wrap, the rest raise.
    if idx.size and (int(mx.min(idx)) < -n or int(mx.max(idx)) >= n):
        return _raise("aten.index_fill index out of bounds")
    coord = mx.arange(n).reshape(
        [1] * dim + [n] + [1] * (a.ndim - dim - 1))
    idxn = (idx.reshape(-1) % n + n) % n
    hit = mx.any(mx.equal(
        mx.expand_dims(coord, -1),
        idxn.reshape([1] * a.ndim + [idxn.shape[0]])), axis=-1)
    v = value.item() if hasattr(value, "shape") else value
    return mx.where(hit, mx.array(v, a.dtype), a)


def _index_add(a, dim, index, src, alpha=1):
    # aten.index_add: accumulate src rows into indexed rows; .at's add is
    # order-independent so duplicate indices accumulate in one op.
    a, src = _mx(a), _mx(src)
    dim = int(dim) % a.ndim
    idx = _mx(index).astype(mx.int32)
    n = a.shape[dim]
    # aten requires indices in [0, n) — defer so aten raises itself.
    if idx.size and (int(mx.min(idx)) < 0 or int(mx.max(idx)) >= n):
        return _raise("aten.index_add index out of bounds")
    key = _axis_key(a.ndim, dim, idx)
    return a.at[key].add(src * alpha).astype(a.dtype)


def _index_put(a, indices, values, accumulate=False):
    # aten.index_put: indices is a tuple of index tensors (advanced
    # indexing). Flat assignment in numpy keeps the last-wins order for
    # duplicates; accumulate=True is np.add.at.
    an = np.asarray(_mx(a)).copy()
    idx = tuple(np.asarray(_mx(i)) for i in indices)
    vals = np.asarray(_mx(values))
    if accumulate:
        np.add.at(an, idx, vals.astype(an.dtype, copy=False))
    else:
        an[idx] = vals.astype(an.dtype, copy=False)
    return mx.array(an)


def _reduce_rows(vals, op):
    # vals (k, rest...) reduced over axis 0 by the named reduce.
    if op == "amax":
        return vals.max(0)
    if op == "amin":
        return vals.min(0)
    if op == "mean":
        return vals.mean(0)
    if op == "sum":
        return vals.sum(0)
    if op == "prod":
        return vals.prod(0)
    return _raise(f"index_reduce {op}")


def _index_reduce(a, dim, index, src, reduce, include_self=True):
    if reduce == "sum":
        return _raise("aten.index_reduce reduce='sum' is not supported")
    # aten.index_reduce: per output position along dim, reduce the src
    # rows whose index lands there; include_self folds a's own row into
    # the reduce, otherwise untouched positions keep self. .at reduces
    # are order-independent, so duplicates accumulate in one op.
    a, src = _mx(a), _mx(src)
    dim = int(dim) % a.ndim
    idx = _mx(index).astype(mx.int32)
    n = a.shape[dim]
    # aten requires indices in [0, n); defer for its own range error.
    if idx.size and (int(mx.min(idx)) < 0 or int(mx.max(idx)) >= n):
        return _raise("aten.index_reduce index out of bounds")
    key = _axis_key(a.ndim, dim, idx)
    # mx's .at reduces are fmax/fmin-style and skip NaN; aten propagates
    # NaN — count the NaN hits and restore them after the reduce.
    nhits = None
    if reduce in ("amax", "amin"):
        nanmask = mx.isnan(src)
        ident = float("-inf") if reduce == "amax" else float("inf")
        nhits = mx.zeros_like(a, dtype=mx.int32).at[key].add(
            nanmask.astype(mx.int32)) > 0
        src = mx.where(nanmask, mx.full_like(src, ident), src)
    nanv = mx.full_like(a, float("nan"))
    if include_self:
        if reduce == "prod":
            return a.at[key].multiply(src)
        if reduce == "amin":
            acc = a.at[key].minimum(src)
            return mx.where(nhits | mx.isnan(a), nanv, acc)
        if reduce == "amax":
            acc = a.at[key].maximum(src)
            return mx.where(nhits | mx.isnan(a), nanv, acc)
        if reduce == "mean":
            num = a.at[key].add(src)
            cnt = mx.ones_like(a).at[key].add(mx.ones_like(src))
            return num / cnt
        return _raise(f"aten.index_reduce reduce {reduce}")
    cnt = mx.zeros_like(a, dtype=mx.int32).at[key].add(
        mx.ones_like(src, dtype=mx.int32))
    hit = cnt > 0
    if reduce == "prod":
        acc = mx.ones_like(a).at[key].multiply(src)
    elif reduce == "amin":
        acc = mx.full_like(a, float("inf")).at[key].minimum(src)
    elif reduce == "amax":
        acc = mx.full_like(a, float("-inf")).at[key].maximum(src)
    elif reduce == "mean":
        acc = mx.zeros_like(a).at[key].add(src) / \
            mx.maximum(cnt, 1).astype(a.dtype)
    else:
        return _raise(f"aten.index_reduce reduce {reduce}")
    out = mx.where(hit, acc.astype(a.dtype), a)
    return out if nhits is None else mx.where(nhits, nanv, out)


def _scatter_reduce(a, dim, index, src, reduce, include_self=True):
    # aten.scatter_reduce: index has src's shape; each destination cell
    # along dim groups the src cells whose index equals it. .at reduces
    # are order-independent — one scatter per reduce, no host loop.
    a, index, src = _mx(a), _mx(index), _mx(src)
    dim = int(dim) % a.ndim
    n = a.shape[dim]
    idx = index.astype(mx.int32)
    # aten requires index values in [0, n) on the reduce dim.
    if idx.size and (int(mx.min(idx)) < 0 or int(mx.max(idx)) >= n):
        return _raise("aten.scatter_reduce index out of bounds")
    key = []
    for d in range(a.ndim):
        if d == dim:
            key.append(idx)
        else:
            shape = [1] * a.ndim
            shape[d] = idx.shape[d]
            key.append(mx.broadcast_to(
                mx.arange(idx.shape[d]).reshape(shape), idx.shape))
    key = tuple(key)
    # mx's .at reduces are fmax/fmin-style and skip NaN; aten propagates
    # NaN — strip src NaNs to the reduce identity, count the NaN hits,
    # and restore NaN into every cell that received one.
    nhits = None
    if reduce in ("amax", "amin"):
        nanmask = mx.isnan(src)
        ident = float("-inf") if reduce == "amax" else float("inf")
        nhits = mx.zeros_like(a, dtype=mx.int32).at[key].add(
            nanmask.astype(mx.int32)) > 0
        src = mx.where(nanmask, mx.full_like(src, ident), src)
    nanv = mx.full_like(a, float("nan"))
    if include_self:
        if reduce == "sum":
            return a.at[key].add(src)
        if reduce == "prod":
            return a.at[key].multiply(src)
        if reduce == "amin":
            acc = a.at[key].minimum(src)
            return mx.where(nhits | mx.isnan(a), nanv, acc)
        if reduce == "amax":
            acc = a.at[key].maximum(src)
            return mx.where(nhits | mx.isnan(a), nanv, acc)
        if reduce == "mean":
            num = a.at[key].add(src)
            cnt = mx.ones_like(a).at[key].add(mx.ones_like(src))
            return num / cnt
        return _raise(f"aten.scatter_reduce reduce {reduce}")
    cnt = mx.zeros_like(a, dtype=mx.int32).at[key].add(
        mx.ones_like(src, dtype=mx.int32))
    hit = cnt > 0
    if reduce == "sum":
        acc = mx.zeros_like(a).at[key].add(src)
    elif reduce == "prod":
        acc = mx.ones_like(a).at[key].multiply(src)
    elif reduce == "amin":
        acc = mx.full_like(a, float("inf")).at[key].minimum(src)
    elif reduce == "amax":
        acc = mx.full_like(a, float("-inf")).at[key].maximum(src)
    elif reduce == "mean":
        acc = mx.zeros_like(a).at[key].add(src) / \
            mx.maximum(cnt, 1).astype(a.dtype)
    else:
        return _raise(f"aten.scatter_reduce reduce {reduce}")
    out = mx.where(hit, acc.astype(a.dtype), a)
    return out if nhits is None else mx.where(nhits, nanv, out)


def _diagonal_scatter(a, src, offset=0, dim1=0, dim2=1):
    # aten.diagonal_scatter: write src into the (offset) diagonal of the
    # (dim1, dim2) planes. A true set (a NaN cell becomes the src value),
    # so scatter src + a hit mask and select — not multiply-then-add.
    a, s = _mx(a), _mx(src)
    nd = a.ndim
    d1, d2 = dim1 % nd, dim2 % nd
    n1, n2 = a.shape[d1], a.shape[d2]
    if offset >= 0:
        c1 = np.arange(min(n1, n2 - offset))
        c2 = c1 + offset
    else:
        c2 = np.arange(min(n2, n1 + offset))
        c1 = c2 - offset
    # src layout: a's dims minus (dim1, dim2) plus the diagonal last
    other = [d for d in range(nd) if d not in (d1, d2)]
    key = []
    for d in range(nd):
        shape = [1] * (nd - 1)
        if d == d1:
            ar, shape[-1] = c1, len(c1)
        elif d == d2:
            ar, shape[-1] = c2, len(c1)
        else:
            ar, shape[other.index(d)] = np.arange(a.shape[d]), a.shape[d]
        key.append(mx.array(np.broadcast_to(ar.reshape(shape),
            [a.shape[o] for o in other] + [len(c1)]).astype(np.int32)))
    key = tuple(key)
    zero = mx.zeros_like(a)
    sv = zero.at[key].add(s.astype(a.dtype))
    mask = zero.at[key].add(mx.ones_like(s)) > 0
    return mx.where(mask, sv, a)


def _select_scatter(a, src, dim, index):
    # aten.select_scatter: write src (a's shape minus dim) into the slice
    # at index along dim.
    an = np.asarray(_mx(a)).copy()
    sl = [slice(None)] * an.ndim
    sl[dim % an.ndim] = int(index)
    an[tuple(sl)] = np.asarray(_mx(src)).astype(an.dtype, copy=False)
    return mx.array(an)


def _slice_scatter(a, src, dim=0, start=None, end=None, step=1):
    # aten.slice_scatter: write src into the dim-slice [start:end:step].
    an = np.asarray(_mx(a)).copy()
    d = dim % an.ndim
    st = 0 if start is None else int(start)
    en = an.shape[d] if end is None else int(end)
    sl = [slice(None)] * an.ndim
    sl[d] = slice(st, en, int(step))
    an[tuple(sl)] = np.asarray(_mx(src)).astype(an.dtype, copy=False)
    return mx.array(an)


def _segment_reduce(data, reduce, lengths=None, offsets=None, axis=0,
                    initial=None, unsafe=False):
    # aten.segment_reduce: per-segment reduction along axis; segments are
    # given as lengths or (start, end) offset pairs; empty segments take
    # `initial`.
    d = np.asarray(mx.moveaxis(_mx(data), axis, 0))
    if lengths is not None:
        lens = np.asarray(_mx(lengths)).reshape(-1).astype(int)
        bounds = np.concatenate([[0], np.cumsum(lens)])
        offs = np.stack([bounds[:-1], bounds[1:]], 1)
    else:
        o = np.asarray(_mx(offsets)).reshape(-1).astype(int)
        offs = np.stack([o[:-1], o[1:]], 1)
    op = {"max": "amax", "min": "amin"}.get(reduce, reduce)
    default_init = {"sum": 0.0, "prod": 1.0, "amax": -np.inf,
                    "amin": np.inf, "mean": np.nan}[op]
    init = float(initial) if initial is not None else default_init
    fold = initial is not None  # explicit initial folds into every segment
    outs = []
    for s_, e_ in offs:
        seg = d[s_:e_]
        if seg.shape[0] == 0:
            outs.append(np.full(d.shape[1:], init))
        elif op == "mean" and fold:
            # initial is an accumulator seed: (init + sum) / k
            outs.append((seg.sum(0) + init) / seg.shape[0])
        elif fold:
            outs.append(_reduce_rows(
                np.concatenate([seg, np.full((1,) + d.shape[1:], init)]),
                op))
        else:
            outs.append(_reduce_rows(seg, op))
    return mx.array(np.stack(outs)).astype(_mx(data).dtype)


def _take(a, index):
    # aten.take(input, index): flatten first, then gather.
    return mx.take(mx.flatten(_mx(a)), _mx(index).astype(mx.int32))

def _histc(a, bins=100, min=0, max=0):
    # aten.histc(self, bins=100, min=0, max=0): equal-width bins over
    # [min, max]; values outside the range and NaN never reach a bin
    # (NaN fails both range comparisons). min == max means "use the
    # input's own extremes". torch returns float counts. Bin membership
    # needs no scatter (mx has no bincount and put_along_axis replaces
    # instead of accumulating): one sort plus searchsorted turns the
    # edge list into bin boundary positions; out-of-range entries are
    # masked to +inf so they sort past the last edge and are excluded by
    # replacing the top-edge boundary with the valid count.
    a = mx.flatten(_mx(a)).astype(mx.float32)
    n = int(bins)
    if n <= 0:
        return _raise("histc bins")
    lo = float(min) if float(min) != float(max) else float(mx.min(a))
    hi = float(max) if float(min) != float(max) else float(mx.max(a))
    if not (math.isfinite(lo) and math.isfinite(hi)):
        # aten: "range of [inf, inf] is not finite" — an infinite bound
        # errors instead of reaching the degenerate expansion
        return _raise("histc range not finite")
    if hi < lo:
        return _raise("histc range")
    if lo == hi:
        # aten expands a degenerate range to (v - 0.5, v + 0.5)
        lo -= 0.5
        hi += 0.5
    valid = (a >= lo) & (a <= hi)
    data = mx.where(valid, a, mx.array(np.inf, dtype=mx.float32))
    step = (float(hi) - float(lo)) / n
    edges = float(lo) + mx.arange(n + 1).astype(mx.float32) * step
    pos = mx.searchsorted(mx.sort(data), edges)
    pos = mx.concatenate([pos[:-1], mx.array([int(mx.sum(valid.astype(mx.int32)))])])
    return (pos[1:] - pos[:-1]).astype(mx.float32)

def _histogram(a, bins=10, range=None, weight=None, density=False):
    # aten.histogram(input, bins, range, weight, density): bin edges from
    # an int count plus range (the input's own finite extremes when the
    # range is None), or directly from a 1-D ascending edge tensor.
    # weight (same shape) turns counts into per-bin weight sums, computed
    # as cumsum differences at the same searchsorted boundaries. density
    # divides by (bin sum total * width), matching the aten CPU kernel.
    # torch returns (hist, bin_edges), both float32 for a float input; an
    # int64 input is compared through the same float path (torch CPU has
    # no integer histogram kernel).
    a = mx.flatten(_mx(a)).astype(mx.float32)
    if hasattr(bins, "shape") or isinstance(bins, (list, tuple)):
        edges = _mx(bins).astype(mx.float32)
        if edges.ndim != 1 or edges.shape[0] < 2:
            return _raise("histogram edges")
    else:
        n = int(bins)
        if n <= 0:
            return _raise("histogram bins")
        if range is not None:
            lo, hi = float(range[0]), float(range[1])
        else:
            lo = float(mx.min(mx.where(mx.isfinite(a), a, mx.array(np.inf, dtype=mx.float32))))
            hi = float(mx.max(mx.where(mx.isfinite(a), a, mx.array(-np.inf, dtype=mx.float32))))
        if not (math.isfinite(lo) and math.isfinite(hi)):
            # aten: "range of [inf, inf] is not finite" (the auto path
            # already filtered non-finite values, so only an all-non-finite
            # input or an explicit infinite range lands here)
            return _raise("histogram range not finite")
        if hi < lo:
            return _raise("histogram range")
        if lo == hi:
            # aten expands a degenerate range to (v - 0.5, v + 0.5)
            lo -= 0.5
            hi += 0.5
        # torch builds the edges through linspace; construct them in double
        # and cast so the boundary values land in the same bins.
        edges = mx.array(np.linspace(float(lo), float(hi), n + 1).astype(np.float32))
    if mx.any(edges[1:] < edges[:-1]):
        return _raise("histogram edge order")
    valid = (a >= edges[0]) & (a <= edges[-1])
    data = mx.where(valid, a, mx.array(np.inf, dtype=mx.float32))
    s = mx.sort(data)
    pos = mx.searchsorted(s, edges)
    pos = mx.concatenate([pos[:-1], mx.array([int(mx.sum(valid.astype(mx.int32)))])])
    if weight is not None:
        w = mx.flatten(_mx(weight)).astype(mx.float32)
        if w.shape[0] != a.shape[0]:
            return _raise("histogram weight shape")
        ws = mx.concatenate([mx.zeros(1), mx.cumsum(w[mx.argsort(data)])])
        hist = (ws[pos[1:]] - ws[pos[:-1]]).astype(mx.float32)
    else:
        hist = (pos[1:] - pos[:-1]).astype(mx.float32)
    if density:
        hist = hist.astype(mx.float32) / (mx.sum(hist.astype(mx.float32)) * (edges[1:] - edges[:-1]))
    return (hist, edges)

def _xlogy(a, b):
    # aten.xlogy(self, other): NaN in either operand -> NaN first (the aten
    # kernel checks isnan before the zero rule), then self == 0 -> 0, which
    # also masks the NaN that self * log(other) produces for other <= 0.
    a, b = _mx(a), _mx(b)
    r = a * mx.log(b)
    nan = mx.array(float("nan"), dtype=r.dtype)
    return mx.where(mx.equal(a, 0), mx.where(mx.isnan(b), nan, mx.zeros_like(r)), r)


def _xlog1py(a, b):
    # aten.xlog1py(self, other): self * log1p(other) with the same NaN-first,
    # then self==0 mask (KL-divergence / custom-loss graphs use both forms).
    a, b = _mx(a), _mx(b)
    r = a * mx.log1p(b)
    nan = mx.array(float("nan"), dtype=r.dtype)
    return mx.where(mx.equal(a, 0), mx.where(mx.isnan(b), nan, mx.zeros_like(r)), r)


def _frac(a):
    # aten.frac(input): x - trunc(x); the sign keeps with x (-2.3 -> -0.3,
    # NOT x - floor(x) which would give +0.7).
    a = _mx(a)
    return a - mx.trunc(a)


def _l2_clamped(a, dim, eps):
    # aten.cosine_similarity clamps each l2 norm at eps separately, not
    # their product (device-checked against torch 2.15 CPU).
    return mx.maximum(mx.sqrt(mx.sum(mx.square(_mx(a)), axis=dim)), eps)


def _linalg_norm(a, ord=None, dim=None, keepdim=False, dtype=None):
    # aten.linalg_norm: mx.linalg.norm shares the vector/matrix
    # ord/axis/keepdims contract (ord=None + axis=None flattens, a
    # 2-axis dim is a matrix norm); dtype is an output cast.
    a = _mx(a)
    out = mx.linalg.norm(a, ord=ord, axis=dim, keepdims=keepdim)
    return _maybe_cast(out, "linalg_norm dtype", dtype)


def _linalg_vector_norm(a, ord=2, dim=None, keepdim=False, dtype=None):
    # aten.linalg_vector_norm always means a VECTOR norm — flattening
    # when dim is None and reducing every listed dim. mx.linalg.norm
    # reads ord+axis=None or a 2-axis dim as a MATRIX norm, so compose
    # from power/sum instead.
    a = _mx(a)
    ax = tuple(dim) if isinstance(dim, (list, tuple)) else dim
    if ax is None:
        ax = tuple(range(a.ndim))
    o = float(ord)
    if o == float("inf"):
        out = mx.max(mx.abs(a), axis=ax, keepdims=keepdim)
    elif o == float("-inf"):
        out = mx.min(mx.abs(a), axis=ax, keepdims=keepdim)
    elif o == 0:
        out = mx.sum((a != 0).astype(mx.int32), axis=ax,
                     keepdims=keepdim).astype(a.dtype)
    else:
        out = mx.power(
            mx.sum(mx.power(mx.abs(a), o), axis=ax, keepdims=keepdim),
            1.0 / o)
    return _maybe_cast(out, "linalg_vector_norm dtype", dtype)


def _linalg_qr(a, mode="reduced"):
    # mx.linalg.qr always returns the reduced (thin) factorization;
    # complete/R-only modes defer rather than fabricate extra columns.
    if mode != "reduced":
        return _raise(f"aten.linalg_qr mode {mode}")
    return mx.linalg.qr(_mx(a))


def _native_group_norm(a, weight, bias, N, C, HxW, group, eps):
    # aten.native_group_norm: (Y, mean, rstd); var is biased over the
    # (C/group)*HxW group block, weight/bias are per-channel.
    x = _mx(a)
    xg = x.reshape(int(N), int(group), -1)
    mean = xg.mean(axis=-1)
    var = ((xg - mx.expand_dims(mean, -1)) ** 2).mean(axis=-1)
    rstd = 1.0 / mx.sqrt(var + float(eps))
    xn = ((xg - mx.expand_dims(mean, -1)) *
          mx.expand_dims(rstd, -1)).reshape(x.shape)
    if weight is not None:
        xn = xn * _mx(weight).reshape([1, -1] + [1] * (x.ndim - 2))
    if bias is not None:
        xn = xn + _mx(bias).reshape([1, -1] + [1] * (x.ndim - 2))
    return xn, mean, rstd


def _var_mean(a, dim=None, correction=1, keepdim=False):
    # aten.var_mean / var.correction / std_mean.correction: dim=None is the
    # flat reduce, correction is the ddof (0 = biased, 1 = Bessel).
    a = _mx(a)
    ax = tuple(dim) if isinstance(dim, (list, tuple)) else dim
    ddof = 1 if correction is None else correction
    mu = mx.mean(a, axis=ax, keepdims=True)
    c = a - mu
    n = np.prod([a.shape[i] for i in (
        range(a.ndim) if ax is None else
        ([ax + a.ndim if ax < 0 else ax] if not isinstance(ax, tuple) else
         [d + a.ndim if d < 0 else d for d in ax]))])
    denom = float(n) - float(ddof)
    v = mx.sum(c * c, axis=ax, keepdims=True) / denom
    if not keepdim:
        axs = (range(a.ndim) if ax is None else
               ([ax + a.ndim if ax < 0 else ax] if not isinstance(ax, tuple)
                else [d + a.ndim if d < 0 else d for d in ax]))
        for d in sorted(axs, reverse=True):
            v = mx.squeeze(v, axis=d)
            mu = mx.squeeze(mu, axis=d)
    return v, mu


def _var_corr(a, dim=None, correction=None, keepdim=False, unbiased=None):
    if unbiased is not None:
        ddof = 1 if unbiased else 0
    else:
        ddof = 1 if correction is None else correction
    return _var_mean(a, dim, ddof, keepdim)[0]


def _std_corr(a, dim=None, correction=None, keepdim=False, unbiased=None):
    if unbiased is not None:
        ddof = 1 if unbiased else 0
    else:
        ddof = 1 if correction is None else correction
    return mx.sqrt(_var_mean(a, dim, ddof, keepdim)[0])


def _topk(a, k, dim=-1, largest=True, sorted=True):
    # aten.topk: (values, indices) along dim. mx.topk is values-only —
    # full argsort on the dim gives the indices, sliced to k; sorted=False
    # still returns aten's sorted order (torch always sorts in practice).
    a = _mx(a)
    ax = dim % a.ndim
    k = int(k)
    n = a.shape[ax]
    if k > n or k < 0:
        return _raise("aten.topk k")
    idx = mx.argsort(a if not largest else -a, axis=ax)
    take = mx.arange(k)
    top_idx = mx.take_along_axis(idx, take.reshape(
        [1] * ax + [k] + [1] * (a.ndim - ax - 1)), axis=ax)
    vals = mx.take_along_axis(a, top_idx, axis=ax)
    return vals, top_idx.astype(mx.int64)


def _mT(a):
    a = _mx(a)
    if a.ndim < 2:
        return _raise("aten.mT rank")
    return mx.swapaxes(a, -1, -2)


def _mH(a):
    a = _mx(a)
    if a.ndim < 2:
        return _raise("aten.mH rank")
    t = mx.swapaxes(a, -1, -2)
    return mx.conj(t) if a.dtype == mx.complex64 else t


def _linalg_matrix_sqrth(a):
    # principal matrix square root via eigh: A = V L V' -> V sqrt(L) V'.
    # Complex Hermitian input goes through eigh too (UPLO=L); non-Hermitian
    # input defers (aten routes it to a different solver anyway).
    a = _mx(a)
    # aten errors on non-Hermitian input (eigh only reads the lower
    # triangle silently) — check symmetry and defer instead.
    d = a - mx.conj(mx.swapaxes(a, -1, -2))
    scale = max(float(mx.max(mx.abs(a))), 1.0)
    if float(mx.max(mx.abs(d))) > 1e-5 * scale:
        return _raise("aten.linalg_matrix_sqrth non-Hermitian")
    w = a if a.dtype == mx.float64 else a.astype(mx.float32)
    l, v = mx.linalg.eigh(w)
    s = mx.sqrt(mx.maximum(l, mx.zeros_like(l)))
    return (v * s[..., None, :]) @ mx.swapaxes(v, -1, -2)


def _linalg_polar(a):
    # aten.linalg_polar: A = U H with U unitary, H Hermitian positive
    # semi-definite — U = Us Vh, H = Vh' diag(S) Vh from the SVD.
    a = _mx(a)
    u, s, vh = mx.linalg.svd(a)
    umat = u @ vh
    h = mx.swapaxes(vh, -1, -2) @ (s[..., None] * vh)
    return umat, h


def _svd_some(a, some=True):
    # aten.svd(some): returns (U, S, V) — V is the transpose of the
    # Vh mx.linalg.svd produces. some=True slices V to k = min(m, n)
    # columns (the thin factorization); some=False keeps the full one.
    a = _mx(a)
    u, s, vh = mx.linalg.svd(a)
    v = mx.swapaxes(vh, -1, -2)
    if some:
        k = min(a.shape[-2], a.shape[-1])
        u = u[..., :k]
        s = s[..., :k]
        v = v[..., :k]
    return u, s, v


def _ldl_factor(a):
    # Unblocked LDL^T: compact lower-tri LD (unit diagonal implicit) +
    # trivial pivots + info. SPD inputs never pivot, which is the regime
    # this path serves; a non-positive pivot reports info = row + 1 the
    # way LAPACK's sytrf flags an exact zero. The column recurrence is
    # sequential but every update is an mx op — the data stays on device.
    a = _mx(a)
    n = a.shape[-1]
    batch = a.shape[:-2]
    zero = mx.zeros(batch, a.dtype)
    info = mx.zeros(batch, mx.int32)
    dcols, lcols = [], []
    for j in range(n):
        lj = mx.stack(lcols, axis=-1) if j else None   # (..., n, j)
        dp = mx.stack(dcols, axis=-1) if j else None   # (..., j)
        dj = a[..., j, j] if j == 0 else a[..., j, j] - mx.sum(
            mx.square(lj[..., j, :]) * dp, axis=-1)
        dcols.append(dj)
        info = mx.where((info == 0) & (dj <= 0),
                        mx.full(batch, j + 1, mx.int32), info)
        col = []
        for i in range(n):
            if i < j:
                col.append(zero)
            elif i == j:
                col.append(dj)
            else:
                num = a[..., i, j] if j == 0 else a[..., i, j] - mx.sum(
                    lj[..., i, :] * lj[..., j, :]
                    * mx.stack(dcols[:-1], axis=-1), axis=-1)
                col.append(num / dj)
        lcols.append(mx.stack(col, axis=-1))
    ld = mx.stack(lcols, axis=-1)
    pivots = mx.broadcast_to(
        mx.arange(1, n + 1, dtype=mx.int32), batch + (n,))
    return ld, pivots, info


def _ldl_solve(ld, pivots, b, hermitian=False):
    # Solve A X = B from the compact LDL^T factor: L x = P B, D y = x,
    # L^T z = y. pivots are the identity on this path (unblocked factor).
    ld, b = _mx(ld), _mx(b)
    n = ld.shape[-1]
    l = mx.tril(ld, -1) + mx.eye(n, dtype=ld.dtype)
    d = mx.diagonal(ld, axis1=-2, axis2=-1)
    x = mx.linalg.solve_triangular(l, b, upper=False)
    y = x / mx.expand_dims(d, -1)
    return mx.linalg.solve_triangular(mx.swapaxes(l, -1, -2), y, upper=True)


def _linalg_svd(a, full_matrices=True):
    # mx.linalg.svd always returns the full-matrices factorization
    # (torch's default); the thin mode defers.
    if not full_matrices:
        return _raise("aten.linalg_svd full_matrices=False")
    return mx.linalg.svd(_mx(a))


def _linalg_lu(a, pivot=True):
    # torch.linalg.lu returns (P, L, U) matrices; mx.linalg.lu returns
    # (p_vec, L, U) where p_vec is a row-permutation index vector and
    # A = P L U with P = I[p_vec]. pivot=False defers.
    if not pivot:
        return _raise("aten.linalg_lu pivot=False")
    a = _mx(a)
    p, l, u = mx.linalg.lu(a)
    eye = mx.eye(a.shape[-1], dtype=a.dtype)
    perm = eye[p]
    return perm, l, u


def _linalg_pinv(a, atol=None, rtol=None, hermitian=False):
    # mx.linalg.pinv takes no tolerance/hermitian args; defer non-defaults.
    if atol is not None or rtol is not None or hermitian:
        return _raise("aten.linalg_pinv atol/rtol/hermitian")
    return mx.linalg.pinv(_mx(a))


def _linalg_matrix_rank(a, atol=None, rtol=None, hermitian=False):
    # aten.linalg_matrix_rank: count of singular values above a
    # tolerance — defaults atol=0, rtol=max(m,n)*eps*s_max. Composed
    # from the singular-value spectrum; the hermitian shortcut defers.
    if hermitian:
        return _raise("aten.linalg_matrix_rank hermitian")
    a = _mx(a)
    s = mx.linalg.svd(a, compute_uv=False)
    m, n = a.shape[-2], a.shape[-1]
    smax = s[..., 0:1]
    eps = float(np.finfo(np.float32).eps)
    tol = mx.maximum(
        mx.full(smax.shape, 0.0 if atol is None else float(atol)),
        smax * (float(rtol) if rtol is not None else max(m, n) * eps))
    return mx.sum(s > tol, axis=-1)


def _pnorm(a, p=2, dim=None, keepdim=False):
    # aten.norm: sum(|x|^p)^(1/p); inf/-inf take the max/min magnitude,
    # not the 2-norm.
    a = _mx(a)
    ax = tuple(dim) if isinstance(dim, (list, tuple)) else dim
    if str(p) in ("inf", "-inf"):
        m = mx.max if str(p) == "inf" else mx.min
        return m(mx.abs(a), axis=ax, keepdims=keepdim)
    return mx.power(mx.sum(mx.power(mx.abs(a), float(p)), axis=ax,
                                  keepdims=keepdim), 1.0 / float(p))


def _flip(a, dims):
    # aten.flip(self, int[] dims): reverse along each listed dim — a
    # negative-step slice is the same view torch returns (PT-Q11).
    m = _mx(a)
    for d in dims:
        m = _slice(m, int(d) % m.ndim, None, None, -1)
    return m


def _rot90(a, k=1, dims=(0, 1)):
    # aten.rot90(self, int k=1, int[] dims=[0,1]): k quarter-turns in the
    # dims plane — the ATen decompositions flip(dims[1])+transpose / flip
    # both / flip(dims[0])+transpose (PT-Q11).
    m = _mx(a)
    d0, d1 = int(dims[0]) % m.ndim, int(dims[1]) % m.ndim
    kk = int(k) % 4
    if kk == 0:
        return m
    if kk == 1:
        return mx.swapaxes(_flip(m, (d1,)), d0, d1)
    if kk == 2:
        return _flip(m, (d0, d1))
    return mx.swapaxes(_flip(m, (d0,)), d0, d1)
def _mode(a, dim=-1, keepdim=False):
    """torch.mode parity: (values, indices) of the row-wise most frequent
    value, ties resolving to the smallest such value (torch CPU behavior),
    indices first-occurrence. Sort + per-row equality count: the count of
    each sorted position's value, argmax picks the first maximum, which in
    an ascending sort is the smallest modal value."""
    a = _mx(a)
    dim = (dim if dim is not None else -1) % a.ndim
    perm = [i for i in range(a.ndim) if i != dim] + [dim]
    at = mx.transpose(a, axes=perm)
    # the omarchy backend has no int64/integral argsort kernel: integral
    # sorts run on an explicit CPU stream (small ranking widths, correctness
    # first); float sorts dispatch on the device stream as usual
    if mx.issubdtype(at.dtype, mx.integer):
        with mx.stream(mx.cpu):
            idx = mx.argsort(at, axis=-1)
            v = mx.take_along_axis(at, idx, axis=-1)
    else:
        idx = mx.argsort(at, axis=-1)
        v = mx.take_along_axis(at, idx, axis=-1)
    eq = mx.expand_dims(v, -1) == mx.expand_dims(v, -2)
    counts = mx.sum(eq, axis=-1)
    # torch.mode picks the smallest modal value and its index is that
    # value's last (rightmost) occurrence. Deterministic tie handling without
    # relying on argmax tie order: maximize count, break ties toward the
    # larger sorted slot (key = count * (n+1) - slot).
    fm = mx.argmax(counts, axis=-1)
    maxc = mx.max(counts, axis=-1)
    pos = fm + maxc - 1
    pos_ax = mx.expand_dims(pos, -1) if pos.ndim < v.ndim else pos
    vals = mx.take_along_axis(v, pos_ax, axis=-1)
    index = mx.take_along_axis(idx, pos_ax, axis=-1)
    inv = [perm.index(i) for i in range(a.ndim)]
    vals = mx.transpose(vals, axes=inv)
    index = mx.transpose(index, axes=inv)
    # keepdim is the natural shape: the size-1 axis already sits at dim
    if not keepdim:
        vals = mx.squeeze(vals, dim)
        index = mx.squeeze(index, dim)
    return (vals.astype(a.dtype), index.astype(mx.int64))


def _fft_axes(a, dim, s=None):
    # mx.fft requires explicit axes whenever s is set. torch.fft.fftn
    # semantics: dim=None + s=None transforms every dim; dim=None with s
    # given transforms the LAST len(s) dims (torch docs); dim given wins.
    if dim is None:
        if s is None:
            return None
        return list(range(a.ndim - len(s), a.ndim))
    return dim if isinstance(dim, list) else list(dim)


def _fft_roll(a, dim, direction):
    # torch.fft.fftshift rolls each listed dim by +n//2, ifftshift by
    # -(n//2); the pair composes back at every length (PT-Q61). dim=None
    # rolls every dim, like torch.
    dims = range(a.ndim) if dim is None else [d % a.ndim for d in (dim if isinstance(dim, (list, tuple)) else [dim])]
    for d in dims:
        a = mx.roll(a, direction * (a.shape[d] // 2), axis=d)
    return a


def _kthvalue(a, k, dim=-1, keepdim=False):
    """torch.kthvalue parity: the k-th smallest value along dim plus its
    index. Sort + index: the ascending sort's k-1 slot. torch CPU's own
    kthvalue index is a quickselect artifact that need not point at the
    returned value (verified: value -2.136 at index 2, torch's index 7 holds
    -1.24); this lowering guarantees the index points at a position holding
    the returned value."""
    a = _mx(a)
    dim = (dim if dim is not None else -1) % a.ndim
    perm = [i for i in range(a.ndim) if i != dim] + [dim]
    at = mx.transpose(a, axes=perm)
    # integral sorts run on an explicit CPU stream (no int64 argsort kernel
    # in the omarchy backend); see _mode
    if mx.issubdtype(at.dtype, mx.integer):
        with mx.stream(mx.cpu):
            idx = mx.argsort(at, axis=-1)
    else:
        idx = mx.argsort(at, axis=-1)
    # sel is itself the original position of the k-th smallest (a slot value
    # of the argsort output); taking idx at sel would double-indirect
    sel = idx[..., k - 1: k]
    vals = mx.take_along_axis(at, sel, axis=-1)
    sel_idx = sel
    inv = [perm.index(i) for i in range(a.ndim)]
    vals = mx.transpose(vals, axes=inv)
    sel_idx = mx.transpose(sel_idx, axes=inv)
    # keepdim is the natural shape: the size-1 axis already sits at dim
    if not keepdim:
        vals = mx.squeeze(vals, dim)
        sel_idx = mx.squeeze(sel_idx, dim)
    return (vals.astype(a.dtype), sel_idx.astype(mx.int64))

def _im_hw(v):
    t = tuple(v) if isinstance(v, (list, tuple)) else (v, v)
    return (int(t[0]), int(t[1]))


def _im_fold_out(in_sz, k, s, p, dil):
    # torch unfold/fold output-size formula (plain floor)
    return max((in_sz + 2 * p - dil * (k - 1) - 1) // s + 1, 0)


def _im_windows(xp, oh, ow, kh, kw, sh, sw, dh, dw):
    # (N,C,Hp,Wp) -> (N,C,oh,ow,kh*kw) row-major window offsets
    cols = [xp[:, :, i * dh: i * dh + (oh - 1) * sh + 1: sh,
               j * dw: j * dw + (ow - 1) * sw + 1: sw]
            for i in range(kh) for j in range(kw)]
    return mx.stack(cols, axis=-1)


def _im_unstride(g, oh, ow, sh, sw):
    # (N,C,oh,ow) -> (N,C,(oh-1)*sh+1,(ow-1)*sw+1): values at strided spots
    n, c = g.shape[0], g.shape[1]
    g = mx.pad(mx.reshape(g, (n, c, oh, ow, 1)),
               ((0, 0), (0, 0), (0, 0), (0, 0), (0, sw - 1)))
    g = mx.reshape(g, (n, c, oh, ow * sw))
    g = mx.pad(mx.reshape(g, (n, c, oh, 1, ow * sw)),
               ((0, 0), (0, 0), (0, 0), (0, sh - 1), (0, 0)))
    g = mx.reshape(g, (n, c, oh * sh, ow * sw))
    return g[:, :, : (oh - 1) * sh + 1, : (ow - 1) * sw + 1]


def _im2col(a, kernel_size, dilation, padding, stride):
    x = _mx(a)
    if x.ndim != 4:
        _raise("im2col non-4D input")
    kh, kw = _im_hw(kernel_size)
    dh, dw = _im_hw(dilation)
    ph, pw = _im_hw(padding)
    sh, sw = _im_hw(stride)
    n, c, h, w = x.shape
    oh = _im_fold_out(h, kh, sh, ph, dh)
    ow = _im_fold_out(w, kw, sw, pw, dw)
    xp = mx.pad(x, ((0, 0), (0, 0), (ph, ph), (pw, pw)))
    win = _im_windows(xp, oh, ow, kh, kw, sh, sw, dh, dw)
    return mx.reshape(mx.transpose(win, (0, 1, 4, 2, 3)),
                      (n, c * kh * kw, oh * ow))


def _col2im(a, output_size, kernel_size, dilation, padding, stride):
    x = _mx(a)
    if x.ndim != 3:
        _raise("col2im non-3D input")
    h, w = _im_hw(output_size)
    kh, kw = _im_hw(kernel_size)
    dh, dw = _im_hw(dilation)
    ph, pw = _im_hw(padding)
    sh, sw = _im_hw(stride)
    oh = _im_fold_out(h, kh, sh, ph, dh)
    ow = _im_fold_out(w, kw, sw, pw, dw)
    n, ck, l = x.shape
    if ck % (kh * kw) != 0 or l != oh * ow:
        _raise("col2im column/length mismatch")
    c = ck // (kh * kw)
    win = mx.transpose(mx.reshape(x, (n, c, kh * kw, oh, ow)), (0, 1, 3, 4, 2))
    hp, wp = h + 2 * ph, w + 2 * pw
    acc = mx.zeros((n, c, hp, wp), dtype=x.dtype)
    for i in range(kh):
        for j in range(kw):
            g = _im_unstride(win[..., i * kw + j], oh, ow, sh, sw)
            g = mx.pad(g, ((0, 0), (0, 0), (i * dh, hp), (j * dw, wp)))
            acc = acc + g[:, :, :hp, :wp]
    return acc[:, :, ph:ph + h, pw:pw + w]




def _ger(a, vec2):
    a, v = _mx(a), _mx(vec2)
    return a.reshape((-1, 1)) * v.reshape((1, -1))


def _cumextreme(a, dim, lo):
    # torch.cummax/cummin: running extreme plus the index of the LAST
    # position that attained it (torch reports the later index on ties).
    a = _mx(a)
    vals = mx.cummax(a, axis=dim) if lo == "max" else mx.cummin(a, axis=dim)
    n = a.shape[dim]
    a_moved = mx.moveaxis(a, dim, -1).reshape(-1, n)
    better = (lambda x, y: x > y) if lo == "max" else (lambda x, y: x < y)
    idx_rows = []
    for row in np.array(a_moved):
        last, run = 0, row[0]
        out = np.zeros(n, dtype=np.int64)
        for i in range(n):
            if row[i] == run or better(row[i], run):
                last, run = i, row[i] if better(row[i], run) else run
            out[i] = last
        idx_rows.append(mx.array(out))
    idx = mx.stack(idx_rows).reshape(
        mx.moveaxis(a, dim, -1).shape[:-1] + (n,))
    idx = mx.moveaxis(idx, -1, dim)
    return vals, idx


def _order_stats(a, dim, nan_keep):
    """Shared sort/mask for median + quantile: returns the sorted slice
    axis and per-slice count of live (non-NaN) elements."""
    a = _mx(a)
    d = dim % a.ndim
    x = mx.nan_to_num(a, nan=float("inf")) if nan_keep else a
    s = mx.sort(x, axis=d)
    k = mx.sum(~mx.isnan(a), axis=d) if nan_keep else mx.full(
        [q for j, q in enumerate(a.shape) if j != d], a.shape[d], dtype=mx.int32)
    return s, d, k


def _median(a, dim=None, keepdim=False, nan_keep=False):
    # torch.median takes the LOWER middle element (mx.median averages it).
    a = _mx(a)
    if dim is None:
        flat = a.reshape(-1)
        s = mx.sort(mx.nan_to_num(flat, nan=float("inf")) if nan_keep else flat)
        k = int(mx.sum(~mx.isnan(flat)).item()) if nan_keep else flat.shape[0]
        if k == 0 or (not nan_keep and bool(mx.isnan(flat).any().item())):
            return mx.array(float("nan"), a.dtype)
        return s[(k - 1) // 2]
    s, d, k = _order_stats(a, dim, nan_keep)
    n = a.shape[d]
    lo = (np.array(k) - 1) // 2
    lo = mx.array(np.asarray(lo, dtype=np.int32))
    # gather s[..., lo[i], ...] along d
    moved = mx.moveaxis(s, d, -1)
    got = mx.take_along_axis(moved, mx.expand_dims(
        mx.maximum(lo, 0), -1), axis=-1)[..., 0]
    if nan_keep:
        got = mx.where(k > 0, got, float("nan"))
    else:
        got = mx.where(mx.isnan(a).any(axis=d), float("nan"), got)
    if keepdim:
        got = mx.expand_dims(got, d)
    return got


def _median_dim(a, dim, keepdim=False):
    # returns (values, indices) like aten.median.dim; the index is the
    # first position along dim equal to the lower median.
    a = _mx(a)
    d = dim % a.ndim
    vals = _median(a, d, keepdim=True)
    moved = mx.moveaxis(a, d, -1)
    tgt = mx.moveaxis(vals, d, -1)
    eq = moved == tgt
    # a NaN median reports the first NaN position (eq is all-False there).
    # ArgReduce refuses a bool input; cast the masks to int32 (first-max
    # order is preserved).
    idx = mx.where(mx.isnan(tgt[..., 0]), mx.argmax(
        mx.isnan(moved).astype(mx.int32), axis=-1),
                   mx.argmax(eq.astype(mx.int32), axis=-1)).astype(mx.int64)
    if keepdim:
        idx = mx.expand_dims(idx, d)
        vals = vals
    else:
        vals = _median(a, d, keepdim=False)
    return vals, idx


def _nanmedian_dim(a, dim, keepdim=False):
    a = _mx(a)
    d = dim % a.ndim
    vals = _median(a, d, keepdim=True, nan_keep=True)
    moved = mx.moveaxis(a, d, -1)
    tgt = mx.moveaxis(vals, d, -1)
    eq = moved == tgt
    # ArgReduce refuses a bool input; cast the masks to int32 (first-max
    # order is preserved).
    idx = mx.where(mx.isnan(tgt[..., 0]), mx.argmax(
        mx.isnan(moved).astype(mx.int32), axis=-1),
                   mx.argmax(eq.astype(mx.int32), axis=-1)).astype(mx.int64)
    if keepdim:
        idx = mx.expand_dims(idx, d)
    else:
        vals = _median(a, d, keepdim=False, nan_keep=True)
    return vals, idx


def _quantile(a, q, dim=None, keepdim=False, interpolation="linear",
              nan_keep=False):
    # sort-based quantile; nan_keep sorts NaN to +inf and uses each
    # slice's live count k (nanquantile semantics).
    a = _mx(a)
    qt = _mx(q)
    if interpolation not in ("linear", "lower", "higher", "nearest",
                             "midpoint"):
        return _raise(f"aten.quantile interpolation {interpolation}")
    if qt.ndim > 1:
        return _raise("aten.quantile: q must be scalar or 1-D")
    qs = np.array(qt, dtype=np.float64).reshape(-1)
    if dim is None:
        flat = a.reshape(-1)
        s = mx.sort(mx.nan_to_num(flat, nan=float("inf"))
                    if nan_keep else flat)
        k = float(mx.sum(~mx.isnan(flat)).item()) if nan_keep else float(
            flat.shape[0])
        vals = _interp_sorted(s.reshape(-1), k, qs, interpolation)
        out = mx.array(np.asarray(vals, dtype=np.float32))
        return out.reshape(qt.shape) if qt.ndim else out[0]
    s, d, k = _order_stats(a, dim, nan_keep)
    n = a.shape[d]
    s_np = np.moveaxis(np.array(s), d, -1)
    k_np = np.array(k, dtype=np.float64)
    res = np.stack([_interp_sorted(
        np.asarray(sl).reshape(-1), float(kk), qs, interpolation)
        for sl, kk in zip(s_np.reshape(-1, n), k_np.reshape(-1))], axis=0)
    res = res.reshape(s_np.shape[:-1] + qs.shape)
    out = mx.array(res.astype(np.float32))
    if keepdim:
        out = mx.expand_dims(out, d)
    # aten prepends q's dims to the (possibly kept) reduced shape.
    out = mx.moveaxis(out, -1, 0) if qt.ndim else out[..., 0]
    return out


def _interp_sorted(sorted_1d, k, qs, interpolation):
    """Sorted 1-D slice, live count k, query points qs -> values."""
    sorted_1d = np.asarray(sorted_1d)
    n = int(k)
    if n == 0:
        return np.full(qs.shape, np.nan, dtype=np.float64)
    pos = qs * (n - 1)
    lo = np.floor(pos).astype(np.int64)
    hi = np.ceil(pos).astype(np.int64)
    if interpolation == "lower":
        return sorted_1d[lo]
    if interpolation == "higher":
        return sorted_1d[hi]
    if interpolation == "nearest":
        return sorted_1d[np.round(pos).astype(np.int64)]
    if interpolation == "midpoint":
        return (sorted_1d[lo] + sorted_1d[hi]) / 2
    frac = pos - lo
    return sorted_1d[lo] * (1 - frac) + sorted_1d[hi] * frac
def _blas_beta(b, beta):
    # aten beta=0 ignores `input` entirely, NaN/inf included; a bare
    # `beta * input` would propagate that payload into the result.
    b = _mx(b)
    if beta == 0:
        return mx.zeros(b.shape, b.dtype)
    return beta * b


def _blas_bias(bias, out_shape, name):
    # aten addmm/addmv/baddbmm/addr expand `input` to the exact output
    # shape and error otherwise — even for beta=0, and even when the
    # bias carries more dims than the result (mx would broadcast them
    # into a larger output). Defer instead of silently enlarging.
    b = _mx(bias)
    try:
        ok = tuple(mx.broadcast_shapes(tuple(b.shape), tuple(out_shape))) == tuple(out_shape)
    except ValueError:
        ok = False
    if not ok:
        return _raise(f"{name}: input not broadcastable to output")
    return b


def _mm(a, b):
    # aten.mm is strict 2-D x 2-D; mx.matmul would broadcast extra
    # leading dims where torch raises.
    a, b = _mx(a), _mx(b)
    if a.ndim != 2 or b.ndim != 2:
        return _raise("aten.mm: both operands must be matrices")
    return mx.matmul(a, b)


def _bmm(a, b):
    # aten.bmm is strict 3-D x 3-D with an equal batch dim; mx.matmul
    # broadcasts batch dims where torch raises.
    a, b = _mx(a), _mx(b)
    if a.ndim != 3 or b.ndim != 3 or a.shape[0] != b.shape[0]:
        return _raise("aten.bmm: 3-D operands with an equal batch dim")
    return mx.matmul(a, b)


def _mv(a, v):
    a, v = _mx(a), _mx(v)
    if a.ndim != 2 or v.ndim != 1:
        return _raise("aten.mv: matrix x vector")
    return mx.matmul(a, v)


def _dot(a, b):
    # aten.dot: strict 1-D x 1-D, no conjugation (that is vdot).
    a, b = _mx(a), _mx(b)
    if a.ndim != 1 or b.ndim != 1:
        return _raise("aten.dot: 1-D tensors expected")
    return mx.sum(a * b)


def _vdot(a, b):
    # aten.vdot: strict 1-D x 1-D like dot, but conjugates the first operand.
    a, b = _mx(a), _mx(b)
    if a.ndim != 1 or b.ndim != 1:
        return _raise("aten.vdot: 1-D tensors expected")
    return mx.sum(mx.conjugate(a) * b)


def _addmm(bias, m1, m2, beta=1, alpha=1):
    # aten.addmm shares aten.mm's strict 2-D operand rule.
    m1, m2 = _mx(m1), _mx(m2)
    if m1.ndim != 2 or m2.ndim != 2:
        return _raise("aten.addmm: both mat operands must be matrices")
    bias = _blas_bias(bias, (m1.shape[0], m2.shape[1]), "aten.addmm")
    return _blas_beta(bias, beta) + alpha * mx.matmul(m1, m2)


def _addmv(bias, mat, vec, beta=1, alpha=1):
    mat, vec = _mx(mat), _mx(vec)
    if mat.ndim != 2 or vec.ndim != 1:
        return _raise("aten.addmv: matrix x vector")
    bias = _blas_bias(bias, (mat.shape[0],), "aten.addmv")
    return _blas_beta(bias, beta) + alpha * mx.matmul(mat, vec)


def _baddbmm(bias, m1, m2, beta=1, alpha=1):
    m1, m2 = _mx(m1), _mx(m2)
    if m1.ndim != 3 or m2.ndim != 3 or m1.shape[0] != m2.shape[0]:
        return _raise("aten.baddbmm: 3-D operands with an equal batch dim")
    bias = _blas_bias(bias, (m1.shape[0], m1.shape[1], m2.shape[2]), "aten.baddbmm")
    return _blas_beta(bias, beta) + alpha * mx.matmul(m1, m2)


def _addr(bias, vec1, vec2, beta=1, alpha=1):
    vec1, vec2 = _mx(vec1), _mx(vec2)
    if vec1.ndim != 1 or vec2.ndim != 1:
        return _raise("aten.addr: vector operands")
    bias = _blas_bias(bias, (vec1.shape[0], vec2.shape[0]), "aten.addr")
    return _blas_beta(bias, beta) + alpha * _ger(vec1, vec2)


def _inner(a, b):
    # aten.inner: contract the last dim of each; out shape is
    # a.shape[:-1] + b.shape[:-1].
    a, b = _mx(a), _mx(b)
    m, n = a.shape[-1], b.shape[-1]
    a2 = a.reshape((-1, m))
    b2 = b.reshape((-1, n))
    r = a2 @ mx.transpose(b2)
    return r.reshape(a.shape[:-1] + b.shape[:-1])


def _vander(x, N=None, increasing=False):
    x = _mx(x)
    n = x.shape[-1] if N is None else int(N)
    p = mx.arange(n)
    if not increasing:
        p = n - 1 - p
    return mx.power(x.reshape((-1, 1)), p.reshape((1, -1)))


def _kron(a, b):
    # Kronecker product: pad the smaller operand with leading 1-dims,
    # interleave, broadcast-multiply, merge each dim pair.
    a, b = _mx(a), _mx(b)
    if a.ndim < b.ndim:
        a = a.reshape((1,) * (b.ndim - a.ndim) + a.shape)
    elif b.ndim < a.ndim:
        b = b.reshape((1,) * (a.ndim - b.ndim) + b.shape)
    ra, rb, out = [], [], []
    for i, (sa, sb) in enumerate(zip(a.shape, b.shape)):
        ra += [sa, 1]
        rb += [1, sb]
        out.append(sa * sb)
    return (a.reshape(ra) * b.reshape(rb)).reshape(out)


def _cartesian_prod(tensors):
    ts = [_mx(t) for t in tensors]
    sizes = [t.shape[0] for t in ts]
    cols = []
    for i, t in enumerate(ts):
        bshape = [1] * len(ts)
        bshape[i] = sizes[i]
        cols.append(mx.broadcast_to(t.reshape(bshape), sizes).reshape(-1))
    return mx.stack(cols, axis=1)


def _renorm(a, p, dim, maxnorm):
    a = _mx(a)
    d = int(dim) % a.ndim
    others = tuple(i for i in range(a.ndim) if i != d)
    if float(p) == float("inf"):
        n = mx.max(mx.abs(a), axis=others, keepdims=True)
    else:
        n = mx.power(mx.sum(mx.power(mx.abs(a), float(p)),
                            axis=others, keepdims=True), 1.0 / float(p))
    mn = float(maxnorm)
    factor = mx.where(n > mn, mn / n, 1.0)
    return a * factor


def _trap_segs(y, x, dx, dim, cumulative):
    # shared trapezoid machinery: segment means scaled by segment widths.
    y = _mx(y)
    d = int(dim) % y.ndim
    n = y.shape[d]
    if n < 2:
        if cumulative:
            return mx.zeros(y.shape[:d] + (0,) + y.shape[d + 1:],
                            dtype=y.dtype)
        return mx.array(0.0)
    lo = mx.take(y, mx.arange(n - 1), axis=d)
    hi = mx.take(y, mx.arange(1, n), axis=d)
    if x is not None:
        xt = _mx(x)
        if xt.ndim == 1:
            # 1-D x is coordinates along dim; widths broadcast over the rest.
            w = mx.take(xt, mx.arange(1, n), axis=0) - mx.take(
                xt, mx.arange(n - 1), axis=0)
            shp = [1] * y.ndim
            shp[d] = n - 1
            w = w.reshape(shp)
        else:
            w = (mx.take(xt, mx.arange(1, n), axis=d)
                 - mx.take(xt, mx.arange(n - 1), axis=d))
    else:
        w = dx
    seg = (lo + hi) * 0.5 * w
    if cumulative:
        # torch.cumulative_trapezoid returns n-1 along dim (no leading 0).
        return mx.cumsum(seg, axis=d)
    return mx.sum(seg, axis=d)


def _trapz(y, x=None, dx=1, dim=-1):
    return _trap_segs(y, x, dx, dim, False)


def _cumulative_trapezoid(y, x=None, dx=1, dim=-1):
    return _trap_segs(y, x, dx, dim, True)


def _tensordot(a, b, dims_self, dims_other):
    a, b = _mx(a), _mx(b)
    if isinstance(dims_self, int):
        # torch.tensordot(a, b, dims=n): contract a's last n axes with
        # b's first n. Direct ATEN_TABLE callers can pass the int form;
        # the aten schema always carries the two int lists.
        ds = list(range(a.ndim - dims_self, a.ndim))
        do = list(range(dims_self))
    else:
        ds = [int(i) % a.ndim for i in dims_self]
        do = [int(i) % b.ndim for i in dims_other]
    ka = [i for i in range(a.ndim) if i not in ds]
    kb = [i for i in range(b.ndim) if i not in do]
    ap = mx.transpose(a, ka + ds)
    bp = mx.transpose(b, do + kb)
    ca = math.prod(ap.shape[len(ka):])
    a2 = ap.reshape((math.prod(ap.shape[:len(ka)]), ca))
    cb = math.prod(bp.shape[:len(do)])
    b2 = bp.reshape((cb, math.prod(bp.shape[len(do):])))
    return (a2 @ b2).reshape(ap.shape[:len(ka)] + bp.shape[len(do):])


def _nextafter(a, b):
    # ordered-int trick on the float32 bit pattern: a's bits are mapped
    # monotonically (negatives invert), stepped one ulp toward b, unmapped.
    a, b = _mx(a), _mx(b)
    if a.dtype not in (mx.float32,):
        return _raise("nextafter dtype")
    if isinstance(b, mx.array) and b.dtype != a.dtype:
        b = b.astype(a.dtype)
    u = a.view(mx.uint32)
    top = mx.array(0x80000000, dtype=mx.uint32)
    full = mx.array(0xFFFFFFFF, dtype=mx.uint32)
    key = mx.where(u >= top, full - u, u + top)
    d = mx.where(b > a, 1, mx.where(b < a, -1, 0))
    k2 = (key.astype(mx.int64) + d).astype(mx.uint32)
    u2 = mx.where(k2 >= top, k2 - top, full - k2)
    return u2.view(mx.float32)


def _frexp(a):
    # aten.frexp(input) -> (mantissa, exponent): mantissa in (-1,-0.5] U
    # [0.5,1) U {0} and input = mantissa * 2^exponent; inf/nan pass through
    # with exponent 0. float32 takes the bit path (exact, subnormal-safe);
    # other dtypes take the float path, exact modulo the prescale.
    a = _mx(a)
    if a.dtype == mx.float32:
        u = a.view(mx.uint32)
        sign = u // 2147483648
        ebits = (u // 8388608) % 256
        mant = u % 8388608
        sub = (ebits == 0) & (mant != 0)
        # top set bit of the 23-bit field: mant < 2^23 so the f32 cast is
        # exact and its biased exponent is p + 127
        p = ((mant.astype(mx.float32).view(mx.uint32) // 8388608) % 256
             ).astype(mx.int32) - 127
        two_p = ((p + 127) * 8388608).astype(mx.uint32).view(mx.float32)
        mant_low = mant - two_p.astype(mx.uint32)
        two_sh = ((150 - p) * 8388608).astype(mx.uint32).view(mx.float32)
        mant_n = (mant_low * two_sh.astype(mx.uint32)) % 8388608
        mb = (sign * 2147483648 + 1056964608
              + mx.where(sub, mant_n, mant)).astype(mx.uint32)
        normal = (ebits > 0) & (ebits < 255)
        keep = normal | sub
        e = mx.where(normal, ebits.astype(mx.int32) - 126, p - 148)
        m = mx.where(keep, mb.view(mx.float32), a)
        return m, mx.where(keep, e, 0).astype(mx.int32)
    # float path: compute in f32 (f64 keeps its own width); subnormals
    # normalize through an exact 2^25 prescale whose 25 comes back out
    # of the exponent
    w = a if a.dtype == mx.float64 else a.astype(mx.float32)
    ax = mx.abs(w)
    min_normal = (2.2250738585072014e-308 if w.dtype == mx.float64
                  else 1.1754943508222875e-38)
    tiny = (ax < min_normal) & (ax > 0)
    fs = mx.where(tiny, w * 33554432.0, w)
    e2 = mx.floor(mx.log2(mx.abs(fs))) + 1
    m = fs / mx.power(2.0, e2)
    e = e2 - mx.where(tiny, 25.0, 0.0)
    keep = (ax < float("inf")) & (w != 0)
    return (mx.where(keep, m, w).astype(a.dtype),
            mx.where(keep, e, 0).astype(mx.int32))


def _matrix_exp(a):
    # aten.matrix_exp: scaling & squaring on the Taylor series — scale to
    # ||A||_inf < ~0.4, 18 terms, then s squarings back up. Batch dims
    # broadcast; the scale uses the batch max like the per-matrix bound
    # (uniform scaling keeps every batch element stable).
    a = _mx(a)
    n = a.shape[-1]
    w = a if a.dtype == mx.float64 else a.astype(mx.float32)
    infn = float(np.array(mx.max(mx.sum(mx.abs(w), axis=-1))))
    s = max(0, int(np.ceil(np.log2(infn / 0.4))) if infn > 0.4 else 0)
    x = w / float(2 ** s)
    e = mx.eye(n, dtype=w.dtype)
    term = mx.eye(n, dtype=w.dtype)
    for k in range(1, 18):
        term = term @ x / k
        e = e + term
    for _ in range(s):
        e = e @ e
    return e.astype(a.dtype)


def _cross(a, b, dim=None):
    # aten.cross(input, other, dim=None): the 3-element cross product.
    # dim=None picks the first broadcast dimension of size 3.
    a, b = _mx(a), _mx(b)
    a, b = mx.broadcast_arrays(a, b)
    if dim is None:
        cand = [i for i, s in enumerate(a.shape) if s == 3]
        if not cand:
            return _raise("cross: no dimension of size 3")
        dim = cand[0]
    dim = dim % a.ndim
    if a.shape[dim] != 3:
        return _raise("cross: dimension size is not 3")
    am = mx.moveaxis(a, dim, -1)
    bm = mx.moveaxis(b, dim, -1)
    out = mx.stack([
        am[..., 1] * bm[..., 2] - am[..., 2] * bm[..., 1],
        am[..., 2] * bm[..., 0] - am[..., 0] * bm[..., 2],
        am[..., 0] * bm[..., 1] - am[..., 1] * bm[..., 0],
    ], axis=-1)
    return mx.moveaxis(out, -1, dim)

def _as_strided_overlaps(size, stride):
    # True when two index tuples of this (size, stride) can name one
    # storage offset. Size-1 dims are skipped (their index is always 0);
    # a stride below 1 (0 = broadcast, negative = reversed) overlaps or
    # escapes by definition; otherwise, sorting by stride descending,
    # each stride must be at least the full span of the smaller-strided
    # dims after it.
    dims = [(int(s), int(st)) for s, st in zip(size, stride) if int(s) > 1]
    for s, st in dims:
        if st < 1:
            return True
    order = sorted(dims, key=lambda t: -t[1])
    for (s0, st0), (s1, st1) in zip(order, order[1:]):
        if st0 < s1 * st1:
            return True
    return False


def _as_strided(a, size, stride, offset=0):
    # The safe non-overlapping subset of aten.as_strided /
    # aten.as_strided_copy: materialize the addressed elements with a
    # gather (a copy either way, which is all as_strided_copy promises).
    # Overlapping strides defer — the values would not be a copy.
    if _as_strided_overlaps(size, stride):
        return _raise("as_strided: overlapping strides")
    flat = mx.reshape(_mx(a), (-1,))
    offsets = mx.full(tuple(int(s) for s in size), int(offset))
    for i, (s, st) in enumerate(zip(size, stride)):
        shape = [1] * len(size)
        shape[i] = int(s)
        offsets = offsets + mx.arange(int(s)).reshape(shape) * int(st)
    return mx.reshape(mx.take(flat, mx.reshape(offsets, (-1,))),
                      tuple(int(s) for s in size))


def _sum_to_size(a, *size):
    # aten.sum_to_size(input, size): sum-reduce to the target shape.
    # Dims beyond len(size) collapse outright; a target dim of 1 where
    # the input is larger sums with keepdim; any other mismatch defers.
    a = _mx(a)
    size = tuple(size[0]) if len(size) == 1 and isinstance(
        size[0], (list, tuple)) else tuple(int(s) for s in size)
    if a.ndim < len(size):
        return _raise("sum_to_size: target rank above input")
    while a.ndim > len(size):
        a = a.sum(axis=0)
    dims = []
    for i, s in enumerate(size):
        s = int(s)
        if a.shape[i] == s:
            continue
        if s == 1:
            dims.append(i)
        else:
            return _raise("sum_to_size: incompatible dim")
    if dims:
        a = a.sum(axis=tuple(dims), keepdims=True)
    return a


def _equal(a, b):
    # aten.equal: whole-tensor equality -> python bool.
    a, b = _mx(a), _mx(b)
    return bool(np.array(mx.array_equal(a, b)))

def _erfinv(a):
    # Winitzki seed (a=0.147) + 4 Newton steps on erf(x)-y. Newton uses
    # exp(+x^2); the exponent is clamped so an overshoot near |a|->1
    # cannot produce inf*0.
    a = _mx(a)
    k = 2.0 / (math.pi * 0.147)
    l = mx.log(1.0 - a * a)
    c = k + 0.5 * l
    x = mx.sign(a) * mx.sqrt(mx.sqrt(c * c - l / 0.147) - c)
    for _ in range(4):
        x = x - (mx.erf(x) - a) * 0.8862269254527580 * mx.exp(
            mx.minimum(x * x, 80.0))
    return x


def _ndtri(a):
    return math.sqrt(2.0) * _erfinv(2.0 * _mx(a) - 1.0)


def _i0(a):
    # I0(x) = sum (x^2/4)^k / (k!)^2 ; |x|>15 uses the asymptotic
    # e^|x|/sqrt(2*pi*|x|) * (1 + 1/(8|x|) + 9/(128|x|^2)).
    a = _mx(a)
    x2 = (a * 0.5) * (a * 0.5)
    t = mx.ones_like(a)
    s = mx.ones_like(a)
    for k in range(1, 31):
        t = t * x2 / (k * k)
        s = s + t
    ax = mx.abs(a)
    asym = (mx.exp(ax) / mx.sqrt(2.0 * math.pi * ax)
            * (1.0 + 1.0 / (8.0 * ax) + 9.0 / (128.0 * ax * ax)))
    return mx.where(ax > 15.0, asym, s)


def _i1(a):
    # I1(x) = sum (x/2)^(2k+1) / (k!(k+1)!) ; same asymptotic form with
    # correction signs flipped and the input's sign preserved.
    a = _mx(a)
    xh = a * 0.5
    x2 = xh * xh
    t = xh
    s = xh
    for k in range(1, 31):
        t = t * x2 / (k * (k + 1))
        s = s + t
    ax = mx.abs(a)
    asym = (mx.sign(a) * mx.exp(ax) / mx.sqrt(2.0 * math.pi * ax)
            * (1.0 - 3.0 / (8.0 * ax) - 15.0 / (128.0 * ax * ax)))
    return mx.where(ax > 15.0, asym, s)


def _i0e(a):
    a = _mx(a)
    ax = mx.abs(a)
    direct = _i0(a) * mx.exp(-ax)
    asym = (1.0 / mx.sqrt(2.0 * math.pi * ax)
            * (1.0 + 1.0 / (8.0 * ax) + 9.0 / (128.0 * ax * ax)))
    return mx.where(ax > 40.0, asym, direct)


def _i1e(a):
    a = _mx(a)
    ax = mx.abs(a)
    direct = _i1(a) * mx.exp(-ax)
    asym = (mx.sign(a) / mx.sqrt(2.0 * math.pi * ax)
            * (1.0 - 3.0 / (8.0 * ax) - 15.0 / (128.0 * ax * ax)))
    return mx.where(ax > 40.0, asym, direct)


def _digamma_pos(x):
    # recurrence psi(x+1)=psi(x)+1/x shifts x to >=8, then Stirling.
    r = mx.zeros_like(x)
    for _ in range(9):
        up = x < 8.0
        r = mx.where(up, r - 1.0 / x, r)
        x = mx.where(up, x + 1.0, x)
    x2 = x * x
    return (mx.log(x) - 0.5 / x - 1.0 / (12.0 * x2)
            + 1.0 / (120.0 * x2 * x2) - 1.0 / (252.0 * x2 * x2 * x2)) + r


def _digamma(a):
    a = _mx(a)
    res = _digamma_pos(mx.where(a < 0, 1.0 - a, a))
    # reflection: psi(x) = psi(1-x) - pi*cot(pi*x)
    return mx.where(a < 0, res - math.pi * mx.cos(math.pi * a) / mx.sin(math.pi * a), res)


def _lgamma_pos(x):
    # recurrence lg(x+1)=lg(x)+ln(x) shifts x to >=10, then Stirling.
    r = mx.zeros_like(x)
    for _ in range(10):
        up = x < 10.0
        r = mx.where(up, r - mx.log(x), r)
        x = mx.where(up, x + 1.0, x)
    x2 = x * x
    return ((x - 0.5) * mx.log(x) - x + 0.9189385332046727
            + 1.0 / (12.0 * x) - 1.0 / (360.0 * x2 * x)
            + 1.0 / (1260.0 * x2 * x2 * x)) + r


def _lgamma(a):
    a = _mx(a)
    res = _lgamma_pos(mx.where(a < 0, 1.0 - a, a))
    # reflection: lg(x) = ln(pi) - ln|sin(pi*x)| - lg(1-x); poles of the
    # gamma fall out as +inf where sin(pi*x)=0.
    return mx.where(
        a < 0,
        math.log(math.pi) - mx.log(mx.abs(mx.sin(math.pi * a))) - res,
        res)


def _mvlgamma(a, p):
    a = _mx(a)
    p = int(p)
    r = mx.zeros_like(a)
    for j in range(p):
        r = r + _lgamma(a - j * 0.5)
    return r + (p * (p - 1) / 4.0) * math.log(math.pi)


def _em_tail(z, m, nr=8):
    # Euler-Maclaurin tail for sum_{k>=0} (z+k)^{-m-1}: z^{-m}/m +
    # z^{-m-1}/2 + sum_r B_{2r} (m+1)_{2r-1}/(2r)! z^{-m-2r}.
    b2r = [1 / 6, -1 / 30, 1 / 42, -1 / 30, 5 / 66, -691 / 2730,
           7 / 6, -3617 / 510]
    out = z ** (-m) / m + z ** (-m - 1) / 2
    rise = m + 1.0
    for r in range(1, nr + 1):
        coef = b2r[r - 1] * rise / math.factorial(2 * r)
        out = out + coef * z ** (-m - 2 * r)
        rise = rise * (m + 2 * r) * (m + 2 * r + 1)
    return out



def _polygamma(n, a):
    # (-1)^{n+1} n! [ sum_{k<N} (x+k)^{-n-1} + EM tail at x+N ].
    # n == 0 is digamma: psi(x) = ln z - 1/(2z) - sum_r B_{2r}/(2r z^{2r}).
    d = _mx(a).dtype
    x = _mx(a).astype(mx.float32)
    n = int(n)
    if n == 0:
        nsh = 24
        ks = mx.arange(nsh, dtype=mx.float32)
        s = (x[..., None] + ks) ** (-1.0)
        z = x + nsh
        out = mx.log(z) - 1 / (2 * z) - s.sum(-1)
        for r, b in ((1, 1 / 6), (2, -1 / 30), (3, 1 / 42), (4, -1 / 30),
                     (5, 5 / 66), (6, -691 / 2730)):
            out = out - b / (2 * r) * z ** (-2 * r)
        return out.astype(d)
    nsh = 24
    ks = mx.arange(nsh, dtype=mx.float32)
    s = (x[..., None] + ks) ** (-n - 1.0)
    out = s.sum(-1) + _em_tail(x + nsh, float(n))
    out = out * ((-1) ** (n + 1)) * math.factorial(n)
    return out.astype(d)




def _igamma_core(a, x):
    # regularized lower/upper incomplete gamma, NR scheme: series for
    # x<a+1, Lentz continued fraction for x>=a+1 (both fixed unrolls).
    a, x = _mx(a), _mx(x)
    t = 1.0 / a
    s = t
    for k in range(1, 100):
        t = t * x / (a + k)
        s = s + t
    P = s * mx.exp(-x + a * mx.log(x) - _lgamma(a))
    b = x + 1.0 - a
    c = mx.full(a.shape, 1e30)
    d = 1.0 / mx.where(mx.abs(b) < 1e-30, 1e-30, b)
    h = d
    for i in range(1, 100):
        an = -i * (i - a)
        b = b + 2.0
        d = 1.0 / mx.where(mx.abs(an * d + b) < 1e-30, 1e-30, an * d + b)
        c = mx.where(mx.abs(b + an / c) < 1e-30, 1e-30, b + an / c)
        h = h * d * c
    Q = h * mx.exp(-x + a * mx.log(x) - _lgamma(a))
    small = x < a + 1.0
    return (mx.where(small, P, 1.0 - Q),
            mx.where(small, 1.0 - P, Q))


def _igamma(a, x):
    return _igamma_core(a, x)[0]


def _igammac(a, x):
    return _igamma_core(a, x)[1]
def _zeta(s, x):
    # Hurwitz zeta via Euler-Maclaurin: sum the first 50 terms, then the
    # tail integral plus three Bernoulli corrections. Valid for all
    # s != 1 with x > 0; the s->1 pole falls out as +-inf through the
    # 1/(s-1) term. Below s = -7 the Bernoulli corrections are too
    # few for the deep negative strip, so refuse to the CPU fallback
    # which computes zeta(-n, x) exactly.
    s = _mx(s) if not isinstance(s, mx.array) else s
    x = _mx(x) if not isinstance(x, mx.array) else x
    smin = float(s) if isinstance(s, (int, float)) else float(mx.min(s))
    if smin < -7.0:
        _raise("special_zeta s<-7")
    z = s + x * 0.0 if not isinstance(s, (int, float)) else x
    xb = x + z * 0.0
    sb = (s + z * 0.0) if not isinstance(s, (int, float)) else s
    ks = mx.arange(0, 50)
    total = mx.sum(
        mx.power(xb[..., None] + ks, -mx.array(sb)[..., None]), axis=-1)
    N = xb + 50.0
    out = (total
           + mx.power(N, 1.0 - sb) / (sb - 1.0)
           + 0.5 * mx.power(N, -sb)
           + sb / 12.0 * mx.power(N, -sb - 1.0)
           - sb * (sb + 1.0) * (sb + 2.0) / 720.0 * mx.power(N, -sb - 3.0)
           + sb * (sb + 1.0) * (sb + 2.0) * (sb + 3.0) * (sb + 4.0)
           / 30240.0 * mx.power(N, -sb - 5.0))
    # torch's CPU zeta only covers s > 1 with x > 0: s < 1 -> nan,
    # x <= 0 -> inf (the s == 1 pole already falls out of 1/(s-1) as inf)
    out = mx.where(mx.array(sb) < 1, mx.array(float("nan")), out)
    return mx.where(xb <= 0, mx.array(float("inf")), out)
def _erfc(a):
    return 1.0 - mx.erf(_mx(a))


def _erfcx(a):
    # scaled erfc: exp(x^2) * erfc(x). The direct product overflows for
    # x > ~9 in fp32, so the right tail switches to the two-term
    # asymptotic series 1/(x*sqrt(pi)) * (1 - 1/(2x^2)).
    a = _mx(a)
    direct = _erfc(a) * mx.exp(a * a)
    x2 = a * a
    asym = (1.0 / (a * math.sqrt(math.pi))) * (1.0 - 0.5 / x2)
    return mx.where(a > 8.0, asym, direct)


def _ndtr(a):
    return 0.5 * (1.0 + mx.erf(_mx(a) / math.sqrt(2.0)))


def _log_ndtr(a):
    # far-left tail: Phi(x) underflows fp32, so log(Phi) needs the
    # asymptotic form -x^2/2 - log(-x*sqrt(2*pi)).
    a = _mx(a)
    direct = mx.log(_ndtr(a))
    asym = -0.5 * a * a - mx.log(-a * math.sqrt(2.0 * math.pi))
    return mx.where(a < -10.0, asym, direct)


def _entr(a):
    a = _mx(a)
    return mx.where(a > 0, -a * mx.log(a),
                    mx.where(a == 0, 0.0, float("-inf")))


def _sinc_pi(a):
    a = _mx(a)
    px = a * math.pi
    return mx.where(a == 0, mx.ones_like(a), mx.sin(px) / px)


def _chain_matmul(mats):
    ms = [_mx(m) for m in mats]
    r = ms[0]
    for m in ms[1:]:
        r = r @ m
    return r


def _cov(a, correction=1, fweights=None, aweights=None):
    # aten.cov(input, correction, fweights, aweights): the row-variables
    # covariance with the ATen normalization: w = fweights * aweights,
    # denom = sum(w) - correction, except aweights raise it to
    # sum(w) - correction * sum(w * aweights) / sum(w) (sum(aweights)
    # when fweights is absent). 1-D input is one variable.
    m0 = _mx(a)
    if m0.ndim > 2:
        return _raise("cov ndim")
    one_d = m0.ndim == 1
    m = mx.reshape(m0, (1, -1)) if one_d else m0
    w = None
    aw = None
    if fweights is not None:
        w = mx.reshape(_mx(fweights), (-1,)).astype(m.dtype)
    if aweights is not None:
        aw = mx.reshape(_mx(aweights), (-1,)).astype(m.dtype)
        w = aw if w is None else w * aw
    if w is None:
        fact = m.shape[1] - correction
        avg = mx.sum(m, axis=1) / m.shape[1]
        m_c = m - mx.reshape(avg, (-1, 1))
        c = m_c @ mx.transpose(m_c, (1, 0))
    else:
        w_sum = mx.sum(w)
        avg = mx.sum(m * mx.reshape(w, (1, -1)), axis=1) / w_sum
        m_c = m - mx.reshape(avg, (-1, 1))
        if correction == 0:
            fact = w_sum
        elif aweights is not None:
            ww = w * aw if fweights is not None else w * w
            fact = w_sum - correction * mx.sum(ww) / w_sum
        else:
            fact = w_sum - correction
        c = m_c @ mx.transpose(m_c * mx.reshape(w, (1, -1)), (1, 0))
    c = c / fact
    return c[0, 0] if one_d else c


def _corrcoef(a):
    # aten.corrcoef(input): the covariance normalized by the outer product
    # of the diagonal's sqrt (torch leaves constant rows at nan, so the
    # division is unclamped). 1-D input is the scalar self-correlation.
    m0 = _mx(a)
    one_d = m0.ndim == 1
    m = mx.reshape(m0, (1, -1)) if one_d else m0
    c = _cov(m, 1)
    d = mx.sqrt(mx.abs(mx.diagonal(c)))
    out = c / (mx.reshape(d, (-1, 1)) * mx.reshape(d, (1, -1)))
    return out[0, 0] if one_d else out


def _vander_like(x, N=None):
    x = _mx(x)
    n = x.shape[-1] if N is None else int(N)
    # aten.linalg_vander always emits ascending powers (the increasing flag
    # exists only on aten.vander): [x^0, x^1, ..., x^(n-1)].
    return mx.power(x.reshape((-1, 1)), mx.arange(n).reshape((1, -1)))

def _gradient_dim(a, d, h, edge_order):
    # Uniform-spacing gradient along dim d: central differences in the
    # interior, first-order one-sided ends at edge_order 1, second-order
    # three-point ends at edge_order 2 (aten.gradient semantics).
    n = a.shape[d]
    if n <= edge_order:
        return _raise("gradient dim size")
    interior = (mx.take(a, mx.arange(2, n), axis=d)
                - mx.take(a, mx.arange(0, n - 2), axis=d)) / (2.0 * h)
    if edge_order == 1:
        lo = (mx.take(a, mx.array([1]), axis=d)
              - mx.take(a, mx.array([0]), axis=d)) / h
        hi = (mx.take(a, mx.array([n - 1]), axis=d)
              - mx.take(a, mx.array([n - 2]), axis=d)) / h
    else:
        f0 = mx.take(a, mx.array([0]), axis=d)
        f1 = mx.take(a, mx.array([1]), axis=d)
        f2 = mx.take(a, mx.array([2]), axis=d)
        lo = (-3.0 * f0 + 4.0 * f1 - f2) / (2.0 * h)
        f0 = mx.take(a, mx.array([n - 3]), axis=d)
        f1 = mx.take(a, mx.array([n - 2]), axis=d)
        f2 = mx.take(a, mx.array([n - 1]), axis=d)
        hi = (3.0 * f2 - 4.0 * f1 + f0) / (2.0 * h)
    return mx.concatenate([lo, interior, hi], axis=d)


def _gradient(a, spacing=None, dim=None, edge_order=1):
    # Covers gradient.array/.scalarint/.scalararray/.scalarrayint:
    # spacing may be a single Scalar (all dims), a per-dim Scalar list,
    # or None (=1); dim is an int, int list, or None (=all dims).
    a = _mx(a)
    edge_order = int(edge_order)
    if edge_order not in (1, 2):
        return _raise("gradient edge_order")
    nd = a.ndim
    if nd == 0:
        return _raise("gradient scalar input")
    if dim is None:
        dims = list(range(nd))
    elif isinstance(dim, int):
        dims = [dim]
    else:
        dims = [int(d) for d in dim]
    normed = []
    for d in dims:
        if not (-nd <= d < nd):
            # aten raises IndexError out of range; defer so torch's
            # error semantics survive instead of silently wrapping.
            return _raise("gradient dim range")
        dn = d % nd
        if dn in normed:
            return _raise("gradient dim duplicate")
        normed.append(dn)
    dims = normed
    if spacing is None:
        hs = [1.0] * len(dims)
    elif isinstance(spacing, (list, tuple)):
        hs = [float(h) for h in spacing]
    else:
        hs = [float(spacing)] * len(dims)
    if len(hs) != len(dims):
        return _raise("gradient spacing/dim length")
    return tuple(
        _gradient_dim(a, d, h, edge_order) for d, h in zip(dims, hs))
def _heaviside(a, values):
    # aten.heaviside: 0 where a<0, 1 where a>0, values where a==0.
    a, v = _mx(a), _mx(values)
    return mx.where(a > 0, mx.ones_like(a),
                    mx.where(a < 0, mx.zeros_like(a), v))


def _signbit(a):
    # no mx.signbit in the wheel: negative, or zero with 1/x == -inf.
    a = _mx(a)
    if not mx.issubdtype(a.dtype, mx.floating):
        return a < 0
    return (a < 0) | ((a == 0) & (1.0 / a < 0))


def _copysign(a, b):
    # aten.copysign: |a| with the sign bit of b (so -0.0 flips too).
    a = _mx(a)
    b = _mx(b)
    b = b if isinstance(b, mx.array) else mx.array(b)
    return mx.where(_signbit(b), -mx.abs(a), mx.abs(a))


def _isreal(a):
    # no complex dtypes reach the backend, so every element is real.
    a = _mx(a)
    return mx.ones(a.shape, dtype=mx.bool_)


def _isin(elements, test_elements, assume_unique=False, invert=False):
    # mask shape is data-independent; assume_unique only affects internals.
    e, t = _mx(elements), _mx(test_elements)
    if not isinstance(t, mx.array) or t.ndim == 0:
        mask = e == t
    else:
        mask = mx.any(
            e.reshape((-1, 1)) == t.reshape((1, -1)), axis=1).reshape(e.shape)
    return mx.logical_not(mask) if invert else mask


def _isclose(a, b, rtol=1e-05, atol=1e-08, equal_nan=False):
    a, b = _mx(a), _mx(b)
    res = mx.abs(a - b) <= atol + rtol * mx.abs(b)
    if equal_nan:
        res = res | (mx.isnan(a) & mx.isnan(b))
    return res


def _allclose(a, b, rtol=1e-05, atol=1e-08, equal_nan=False):
    return mx.all(_isclose(a, b, rtol, atol, equal_nan))


_FINF_MAX = {mx.float16: 65504.0, mx.bfloat16: 3.3895313892515355e38,
             mx.float32: 3.4028234663852886e38, mx.float64: 1.7976931348623157e308}


def _nan_to_num(a, nan=None, posinf=None, neginf=None):
    # aten defaults: nan=0, posinf/neginf=+-largest finite of the dtype.
    a = _mx(a)
    if not mx.issubdtype(a.dtype, mx.floating):
        return a
    fmax = _FINF_MAX[a.dtype]
    r = mx.where(mx.isnan(a), 0.0 if nan is None else float(nan), a)
    r = mx.where(r == float("inf"),
                 fmax if posinf is None else float(posinf), r)
    r = mx.where(r == float("-inf"),
                 -fmax if neginf is None else float(neginf), r)
    return r


def _masked_select(a, mask):
    x = _mx(a)
    # aten refuses non-bool masks; _bool_mask defers rather than astype.
    m = mx.broadcast_to(_bool_mask(mask, "aten.masked_select").astype(mx.int32), x.shape)
    flat = mx.arange(x.size)
    key = (1 - m.reshape(-1)) * x.size + flat
    k = int(mx.sum(m.reshape(-1)).item())
    sel = mx.argsort(key)[:k]
    return x.reshape(-1)[sel]


def _nonzero(a, as_tuple=False):
    x = _mx(a)
    flat = mx.arange(x.size)
    keep = (x.reshape(-1) != 0).astype(mx.int32)
    key = (1 - keep) * x.size + flat
    k = int(mx.sum(keep).item())
    sel = mx.argsort(key)[:k].astype(mx.int64)
    if x.ndim == 0:
        return mx.zeros((k, 0), dtype=mx.int64)
    rem = sel
    acc = x.size
    cols = []
    for d in x.shape:
        acc //= d
        cols.append(rem // acc)
        rem = rem % acc
    if as_tuple:
        return cols
    return sel.reshape(-1, 1) if x.ndim == 1 else mx.stack(cols, axis=1)


def _nonzero_numpy(a):
    x = _mx(a)
    flat = mx.arange(x.size)
    keep = (x.reshape(-1) != 0).astype(mx.int32)
    key = (1 - keep) * x.size + flat
    k = int(mx.sum(keep).item())
    sel = mx.argsort(key)[:k].astype(mx.int64)
    rem = sel
    acc = x.size
    cols = []
    for d in x.shape:
        acc //= d
        cols.append(rem // acc)
        rem = rem % acc
    return cols


def _nonzero_static(a, size, fill_value=-1):
    # aten.nonzero_static: (size, ndim) coords of nonzero elements,
    # fill_value-padded; truncates when size < count. mx has no
    # data-dependent shape, but the capped size makes it static: sort
    # flat nonzero positions to the front, decompose into coords.
    a = _mx(a)
    n = int(np.prod(a.shape)) if a.shape else 1
    flat = mx.reshape(a, (n,))
    pos = mx.where(flat != 0, mx.arange(n, dtype=mx.int64),
                   mx.full((n,), n, dtype=mx.int64))
    # sorted pos values ARE the flat nonzero indices (ascending), the
    # n-sentinel entries land at the tail and become fill rows.
    idx = mx.sort(pos)[:int(size)]
    cols = []
    for d in range(a.ndim):
        stride = int(np.prod(a.shape[d + 1:])) if d + 1 < a.ndim else 1
        c = (idx // stride) % a.shape[d]
        cols.append(mx.where(idx >= n, fill_value, c))
    return mx.stack(cols, axis=-1) if cols else mx.zeros((int(size), 0),
                                                        dtype=mx.int64)


def _lexsort_cols(flat):
    order = mx.arange(flat.shape[0])
    for k in range(flat.shape[1] - 1, -1, -1):
        order = mx.take(order, mx.argsort(mx.take(flat[:, k], order)))
    return order


def _unique_dim(self, dim, sorted=True, return_inverse=False, return_counts=False):
    t = _mx(self)
    if t.ndim == 0:
        return _raise("unique_dim 0-dim")
    ax = dim % t.ndim
    tm = mx.moveaxis(t, ax, 0)
    n = tm.shape[0]
    if n == 0:
        return _raise("unique_dim empty")
    R = int(np.prod(tm.shape[1:])) if tm.ndim > 1 else 1
    flat = tm.reshape(n, R)
    # aten ignores `sorted`: values come back lex-ordered either way.
    order = _lexsort_cols(flat)
    srt = mx.take(flat, order, axis=0)
    same = mx.all(srt[1:] == srt[:-1], axis=-1)
    change = mx.concatenate([mx.array([True]), ~same])
    nuniq = int(np.array(mx.sum(change.astype(mx.int32))))
    bpos = mx.take(mx.argsort(~change), mx.arange(nuniq))
    uniq = mx.take(srt, bpos, axis=0)
    uniq = mx.moveaxis(uniq.reshape((nuniq,) + tm.shape[1:]), 0, ax)
    sinv = mx.cumsum(change.astype(mx.int32), axis=0) - 1
    rev = mx.argsort(order)
    inv = mx.take(sinv, rev).astype(mx.int64)
    ext = mx.concatenate([bpos, mx.array([n])])
    cnt = (ext[1:] - ext[:-1]).astype(mx.int64)
    return uniq, inv, cnt


def _unique2(a, sorted=True, return_inverse=False, return_counts=False):
    # aten._unique2: sorted unique over the flattened input. aten ignores
    # `sorted` (ordered values either way, checked on torch 2.15), and
    # unrequested extras come back as empty int64 tensors. mx.unique pads
    # its fixed-size output at the tail with count 0, so the true unique
    # count is the number of positive counts.
    t = _mx(a)
    bool_dt = getattr(mx, "bool_", mx.uint8)
    back = t.dtype == bool_dt
    if back:
        t = t.astype(mx.uint8)  # mx.sort runs bool only on the CPU stream
    flat = t.reshape(-1)
    v, inv, cnt = mx.unique(flat, flat.shape[0],
                            return_inverse=True, return_counts=True)
    n = int(np.array(mx.sum((cnt > 0).astype(mx.int32))))
    out = v[:n].astype(bool_dt) if back else v[:n]
    e = mx.zeros((0,), dtype=mx.int64)
    return (out,
            inv.astype(mx.int64) if return_inverse else e,
            cnt[:n].astype(mx.int64) if return_counts else e)


def _unique(a, sorted=True, return_inverse=False):
    # aten._unique: the (values, inverse) pair of _unique2.
    v, inv, _ = _unique2(a, sorted, return_inverse, False)
    return v, inv


def _unique_torch(a, sorted=True, return_inverse=False, return_counts=False, dim=None):
    # torch.unique: python API drops unrequested extras and dispatches
    # to unique_dim semantics when `dim` is given.
    if dim is not None:
        v, inv, cnt = _unique_dim(a, dim, sorted, True, True)
    else:
        v, inv, cnt = _unique2(a, sorted, True, True)
    out = (v,)
    if return_inverse:
        out += (inv,)
    if return_counts:
        out += (cnt,)
    return out[0] if len(out) == 1 else out


def _unique_consecutive(a, return_inverse=False, return_counts=False, dim=None):
    a = _mx(a)
    if a.ndim == 0:
        return _raise("unique_consecutive 0-dim")
    if dim is None:
        a = a.reshape(-1)
        ax = 0
    else:
        ax = dim % a.ndim
        # aten fills all three extras whenever dim is given (unique_dim
        # semantics); only the flattened form empties unrequested extras.
        return_inverse = return_counts = True
    am = mx.moveaxis(a, ax, 0)
    n = am.shape[0]
    keep = mx.concatenate([
        mx.ones((1,), dtype=getattr(mx, "bool_", mx.uint8)),
        mx.any(am[1:] != am[:-1], axis=tuple(range(1, am.ndim))),
    ])
    cnt_arr = mx.sum(keep.astype(mx.int32))
    order = mx.argsort((~keep).astype(mx.int32))
    kept = order[:int(np.array(cnt_arr))]
    out = mx.take(am, kept, axis=0)
    out = mx.moveaxis(out, 0, ax)
    # flattened form: unrequested extras come back as empty int64 tensors.
    e = mx.zeros((0,), dtype=mx.int64)
    inv = (mx.cumsum(keep.astype(mx.int32), axis=0) - 1).astype(mx.int64) if return_inverse else e
    ends = mx.concatenate([kept[1:], mx.array([n], dtype=kept.dtype)])
    counts = (ends - kept).astype(mx.int64) if return_counts else e
    return (out, inv, counts)


def _unique_consecutive_torch(a, return_inverse=False, return_counts=False, dim=None):
    # torch.unique_consecutive: python API drops unrequested extras.
    v, inv, cnt = _unique_consecutive(a, True, True, dim)
    out = (v,)
    if return_inverse:
        out += (inv,)
    if return_counts:
        out += (cnt,)
    return out[0] if len(out) == 1 else out


# --- Distance functions and meshgrid (PT-AL-s) ---------------------------------


def _pnorm_last(d, p):
    """p-norm over the last axis of |d| with torch's p={0,inf} specials."""
    d = mx.abs(d)
    if p == 0:
        return mx.sum((d != 0).astype(mx.float32), axis=-1)
    if p < 0:
        # dist/pdist/cdist reject negative p (incl. -inf); pairwise_
        # distance is the lone -inf-tolerant member and has its own path.
        return _raise("aten p-norm: p must be non-negative")
    if p == float("inf"):
        return mx.max(d, axis=-1)
    return mx.power(mx.sum(mx.power(d, p), axis=-1), 1.0 / p)


def _dist(a, b, p=2):
    # aten.dist is a scalar p-norm over the whole element difference.
    d = _mx(a) - _mx(b)
    return _pnorm_last(d.reshape(-1), float(p))


def _pairwise_distance(x1, x2, p=2.0, eps=1e-6, keepdim=False):
    # aten.pairwise_distance reduces the LAST dim with eps inside the
    # norm (for 2-D input that is dim 1).
    a, b = _mx(x1), _mx(x2)
    if a.ndim < 2 or a.shape != b.shape:
        _raise("aten.pairwise_distance shape")
    d = mx.abs(a - b + eps)
    if p == 0:
        out = mx.sum((d != 0).astype(mx.float32), axis=-1)
    elif p == float("inf"):
        out = mx.max(d, axis=-1)
    elif p == float("-inf"):
        out = mx.min(d, axis=-1)
    else:
        out = mx.power(mx.sum(mx.power(d, p), axis=-1), 1.0 / p)
    if keepdim:
        out = mx.expand_dims(out, -1)
    return out


@functools.lru_cache(maxsize=64)
def _tri_pairs(n):
    # torch's condensed i<j pair order for pdist/triplet; host index math
    # only (no tensor data), cached so decode-rate calls do not rebuild it.
    return np.triu_indices(int(n), 1)


def _pdist(a, p=2.0):
    a = _mx(a)
    if a.ndim != 2:
        _raise("aten.pdist shape")
    # gather the m=n(n-1)/2 row pairs straight into the norm instead of
    # materializing an N×N matrix and masking it on the host;
    # triu_indices is exactly torch's condensed order.
    ii, jj = _tri_pairs(a.shape[0])
    rows_i = mx.take(a, mx.array(ii), axis=0)
    rows_j = mx.take(a, mx.array(jj), axis=0)
    return _pnorm_last(rows_i - rows_j, float(p))


def _cdist(x1, x2, p=2.0, compute_mode=None):
    a, b = _mx(x1), _mx(x2)
    if compute_mode is not None and compute_mode not in (0, 1, 2):
        _raise("aten.cdist compute_mode")
    if a.ndim < 2 or b.ndim < 2 or a.shape[-1] != b.shape[-1]:
        _raise("aten.cdist shape")
    try:
        bsh = mx.broadcast_shapes(a.shape[:-2], b.shape[:-2])
    except ValueError:
        return _raise("aten.cdist shape")
    a = mx.broadcast_to(a, bsh + a.shape[-2:])
    b = mx.broadcast_to(b, bsh + b.shape[-2:])
    diff = mx.expand_dims(a, -2) - mx.expand_dims(b, -3)
    return _pnorm_last(diff, float(p))


def _meshgrid(tensors, indexing="ij"):
    # torch's aten.meshgrid default is ij; mx defaults to xy.
    if indexing not in ("ij", "xy"):
        _raise("aten.meshgrid indexing")
    return tuple(mx.meshgrid(*[_mx(t) for t in tensors], indexing=indexing))
def _real(a):
    # torch.real is identity on non-complex input; only complex64 exists
    # in this build.
    a = _mx(a)
    return mx.real(a) if a.dtype == mx.complex64 else a


def _imag(a):
    # torch.imag errors on non-complex dtypes — defer, don't invent zeros.
    a = _mx(a)
    if a.dtype != mx.complex64:
        return _raise("aten.imag on non-complex input")
    return mx.imag(a)


def _conj(a):
    a = _mx(a)
    return mx.conj(a) if a.dtype == mx.complex64 else a


def _angle(a):
    # torch.angle on real input is elementwise atan2(0, x): 0 for x >= 0,
    # pi for x < 0.
    a = _mx(a)
    if a.dtype == mx.complex64:
        # atan2_impl diverges from IEEE-754 on non-finite inputs
        # (atan2(inf,inf) -> NaN vs torch pi/4), on y=-0.0 with x<0
        # (sign of pi flips), and on the -0.0 origin (atan2(+0,-0)=pi).
        re, im = np.asarray(mx.real(a)), np.asarray(mx.imag(a))
        if (~np.isfinite(re) | ~np.isfinite(im) |
                ((re < 0) & (im == 0) & np.signbit(im)) |
                ((re == 0) & (im == 0) & np.signbit(re))).any():
            _raise("aten.angle non-finite or signed-zero edge input")
        return mx.atan2(mx.imag(a), mx.real(a))
    # atan2(+0, -0.) is pi in torch; mx's x==0&&y==0 branch returns +0.
    an = np.asarray(a)
    if ((an == 0) & np.signbit(an)).any():
        _raise("aten.angle -0.0 input")
    return mx.atan2(mx.zeros_like(a), a)


def _polar(abs_, angle):
    # torch.polar: abs*(cos(angle) + i*sin(angle)); f64 -> complex128 is
    # unavailable in this build, so only float16/bfloat16/float32 lower.
    a_, g_ = _mx(abs_), _mx(angle)
    if a_.dtype not in (mx.float32, mx.float16, mx.bfloat16):
        return _raise(f"polar dtype {a_.dtype}")
    re = (a_ * mx.cos(g_)).astype(mx.float32)
    im = (a_ * mx.sin(g_)).astype(mx.float32)
    c = mx.view(mx.stack([re, im], axis=-1), mx.complex64)
    return c.reshape(re.shape)


def _view_as_real(a):
    a = _mx(a)
    if a.dtype != mx.complex64:
        return _raise("view_as_real on non-complex input")
    return mx.view(a, mx.float32).reshape(a.shape + (2,))


def _view_as_complex(a):
    # torch.view_as_complex requires a float tensor whose last dim is 2;
    # f64 -> complex128 is unavailable in this build.
    a = _mx(a)
    if a.dtype != mx.float32 or a.ndim < 1 or a.shape[-1] != 2:
        return _raise("view_as_complex: needs float32 with last dim 2")
    # mx.view shrinks the last axis by the byte ratio (leaving a unit
    # axis); torch removes it.
    return mx.view(a, mx.complex64).reshape(a.shape[:-1])



def _geqrf_2d(a):
    # LAPACK dgeqrf on one matrix: upper triangle holds R, subdiagonal
    # holds the Householder reflector tails (v[0]=1 implicit), tau the
    # reflector scales. A column already on e1 (norm(x[1:])==0) gets
    # tau=0 and stays untouched — that also makes the trailing
    # length-1 column of a square/wide input the identity.
    m, n = a.shape
    k = min(m, n)
    tau = np.zeros(k)
    for j in range(k):
        x = a[j:, j].copy()
        if np.linalg.norm(x[1:]) == 0.0:
            continue
        x0 = x[0]
        nrm = np.linalg.norm(x)
        alpha = -nrm if x0 >= 0 else nrm
        tau[j] = (alpha - x0) / alpha
        v = x / (x0 - alpha)
        v[0] = 1.0
        a[j:, j] = np.concatenate([[alpha], v[1:]])
        if j + 1 < n:
            a[j:, j + 1:] -= tau[j] * np.outer(v, v @ a[j:, j + 1:])
    return a, tau


def _geqrf(a):
    # aten.geqrf(self) -> (a, tau), batched over leading dims.
    x = _mx(a)
    if x.ndim < 2:
        return _raise("aten.geqrf: input must be at least 2-D")
    if x.dtype not in (mx.float32, mx.float64):
        return _raise("aten.geqrf dtype")
    xa = np.array(x)
    flat = xa.reshape(-1, xa.shape[-2], xa.shape[-1])
    outs = [_geqrf_2d(np.ascontiguousarray(m)) for m in flat]
    r = np.stack([o[0] for o in outs]).reshape(xa.shape)
    t = np.stack([o[1] for o in outs]).reshape(
        xa.shape[:-2] + (min(xa.shape[-2], xa.shape[-1]),))
    return mx.array(r, x.dtype), mx.array(t, x.dtype)


def _combinations(a, r=2, with_replacement=False):
    # aten.combinations(self, r=2, with_replacement): 1-D input only;
    # output rows are the itertools r-combinations (i<j, or i<=j with
    # replacement). Index matrix built once on host, then one gather.
    x = _mx(a)
    if x.ndim != 1:
        return _raise("aten.combinations: expects a 1-D vector")
    if r < 0:
        return _raise("aten.combinations: r must be non-negative")
    n = x.shape[0]
    comb = itertools.combinations_with_replacement if with_replacement \
        else itertools.combinations
    idx = np.array(list(comb(range(n), r)), dtype=np.int64)
    if idx.size == 0:
        # r=0 produces a flat empty; r>n (no replacement) an (0, r) grid.
        return mx.zeros((0,) if r == 0 else (0, r), x.dtype)
    return x[mx.array(idx)]


def _complex(re, im):
    # aten.complex(real, imag): f32 -> complex64 is the only pair mx
    # can express; f16 would need complex32 and f64 complex128.
    a, b = _mx(re), _mx(im)
    if a.dtype != mx.float32 or b.dtype != mx.float32:
        return _raise("aten.complex dtype: mx supports float32 only")
    # pack the lanes directly: building the imaginary part as
    # b*1j computes 0*inf = NaN into the real lane on inf/NaN im.
    z = np.empty(np.broadcast_shapes(np.asarray(a).shape,
                                     np.asarray(b).shape),
                 dtype=np.complex64)
    z.real = np.broadcast_to(np.asarray(a), z.shape)
    z.imag = np.broadcast_to(np.asarray(b), z.shape)
    return mx.array(z)

_LN2 = 0.6931471805599453


def _logit(a, eps=None):
    # aten.logit(self, eps): eps clamps the input into [eps, 1-eps] first,
    # then returns log(x / (1-x)); None leaves the raw domain (poles -> +-inf).
    a = _mx(a)
    if eps is not None:
        a = mx.clip(a, eps, 1.0 - eps)
    return mx.log(a) - mx.log1p(mx.negative(a))


def _logaddexp2(a, b):
    # aten.logaddexp2 = log2(2^a + 2^b); logaddexp absorbs the base-2 scaling.
    return mx.logaddexp(_mx(a) * _LN2, _mx(b) * _LN2) / _LN2


def _logspace(start, end, steps, base=10.0, dtype=None, **_k):
    # aten.logspace honors an explicit dtype kwarg (int dtypes truncate
    # the powered values, matching the f32->int cast).
    r = mx.power(float(base),
                 mx.linspace(float(start), float(end), int(steps)))
    if dtype is not None:
        r = mx.astype(r, _mx_dtype("logspace", dtype, mx.float32))
    return r


def _cmp_ip(f):
    # in-place comparisons write the boolean result into the
    # destination, keeping self's dtype: float32.eq_ -> float32 0/1.
    return lambda a, b: mx.astype(f(_mx(a), _mx(b)), _mx(a).dtype)


def _hann_window(window_length, periodic=True, dtype=None, **_k):
    # aten.hann_window: 0.5 - 0.5*cos(2*pi*i/D) with D = N (periodic) or
    # N-1 (symmetric); N <= 1 returns ones on either form.
    n = int(window_length)
    dt = _mx_dtype("hann_window", dtype, mx.float32)
    if n <= 1:
        return mx.ones((max(n, 0),), dtype=dt)
    denom = float(n if periodic else n - 1)
    w = 0.5 - 0.5 * mx.cos(
        mx.arange(n, dtype=mx.float32) * (2.0 * math.pi / denom))
    return _maybe_cast(w, "hann_window dtype", dtype)


def _clamp_min(a, min):
    return mx.clip(_mx(a), _mx(min) if isinstance(min, mx.array) else min, None)


def _clamp_max(a, max):
    return mx.clip(_mx(a), None, _mx(max) if isinstance(max, mx.array) else max)


def _copy_(a, src, non_blocking=False):
    # aten.copy_(self, src): src broadcasts into self's shape and casts to
    # self's dtype; the value result is the broadcasted src.
    dst, s = _mx(a), _mx(src)
    return mx.broadcast_to(s.astype(dst.dtype), dst.shape)


def _pad_sequence(sequences, batch_first=False, padding_value=0.0):
    # aten.pad_sequence: a list of (L, *) tensors padded to max L and stacked;
    # batch_first picks (N, Lmax, *) over (Lmax, N, *).
    seqs = [_mx(s) for s in sequences]
    maxlen = max(s.shape[0] for s in seqs)
    padded = [mx.pad(s, [(0, maxlen - s.shape[0])] + [(0, 0)] * (s.ndim - 1),
                     constant_values=padding_value) for s in seqs]
    return mx.stack(padded, axis=0 if batch_first else 1)


def _empty_strided(size, stride, dtype=None, **_k):
    # A value-semantics bridge cannot observe strides; empty -> zeros like
    # the existing "empty" binding.
    return mx.zeros(tuple(size), dtype=_mx_dtype("empty_strided", dtype))


def _empty_permuted(size, physical_layout, dtype=None, **_k):
    return mx.zeros(tuple(size), dtype=_mx_dtype("empty_permuted", dtype))


def _new_empty_strided(a, size, stride, dtype=None, **_k):
    # aten.new_empty_strided keeps self's dtype unless dtype is passed.
    dt = _mx_dtype("new_empty_strided", dtype, _mx(a).dtype)
    return mx.zeros(tuple(size), dtype=dt)


def _broadcast_tensors(tensors):
    return tuple(mx.broadcast_arrays(*[_mx(t) for t in tensors]))



# --- FFT r/i/h variants (PT-AL-t) ----------------------------------------------

_FFT_NORM_SWAP = {"backward": "forward", "forward": "backward",
                  "ortho": "ortho"}


def _fft_swap_norm(norm, name):
    norm = norm or "backward"
    if norm not in _FFT_NORM_SWAP:
        return _raise(f"{name} norm")
    return _FFT_NORM_SWAP[norm]


def _hfft(a, n=None, dim=-1, norm=None):
    # torch.fft.hfft: numpy defines it as irfft(conj(a)) with the norm
    # direction swapped; default n is 2*(m-1).
    a = _mx(a)
    d = dim % a.ndim
    nn = n if n is not None else 2 * (a.shape[d] - 1)
    return mx.fft.irfft(mx.conj(a), nn, axis=d,
                        norm=_fft_swap_norm(norm, "aten.fft_hfft"))


def _ihfft(a, n=None, dim=-1, norm=None):
    a = _mx(a)
    d = dim % a.ndim
    return mx.conj(mx.fft.rfft(
        a, n if n is not None else a.shape[d], axis=d,
        norm=_fft_swap_norm(norm, "aten.fft_ihfft")))


def _hfftn(a, s=None, dim=None, norm=None):
    # torch hfftn/hfft2 = irfftn(conj(a), s) with the norm direction
    # swapped; s defaults to the input shape with the last transformed
    # axis 2*(m-1). No extra factor: irfftn already divides by prod(s),
    # so prod(s) * irfftn under backward == unswapped forward.
    a = _mx(a)
    axes = _fft_axes(a, dim, s)
    ax = axes if axes is not None else list(range(a.ndim))
    if s is None:
        s = [a.shape[x] for x in ax[:-1]] + [2 * (a.shape[ax[-1]] - 1)]
    return mx.fft.irfftn(
        mx.conj(a), list(s), axes=ax,
        norm=_fft_swap_norm(norm, "aten.fft_hfftn"))


def _ihfftn(a, s=None, dim=None, norm=None):
    # torch ihfftn/ihfft2 = conj(rfftn(a, s)) with the norm swap; s defaults
    # to the input shape on the transformed axes.
    a = _mx(a)
    axes = _fft_axes(a, dim, s)
    ax = axes if axes is not None else list(range(a.ndim))
    if s is None:
        s = [a.shape[x] for x in ax]
    return mx.conj(mx.fft.rfftn(
        a, list(s), axes=ax,
        norm=_fft_swap_norm(norm, "aten.fft_ihfftn")))
# --- Pad ops (PT-AL-ah) ------------------------------------------------------


def _pad_pairs(a, pad, npairs):
    # aten pad args are pairs applied to the trailing dims in reverse
    # order: [Wl,Wr,Ht,Hb,...]. Returns mx.pad's list-of-pairs across all
    # axes of a.
    pad = [int(p) for p in pad]
    if len(pad) != 2 * npairs:
        _raise("aten pad length")
    pairs = [(pad[2 * i], pad[2 * i + 1]) for i in range(npairs)]
    pairs.reverse()  # last-dim-first → axis order H then W
    return [(0, 0)] * (a.ndim - npairs) + pairs


def _pad_fwd(a, pad, npairs, mode, value=0.0):
    a = _mx(a)
    pairs = _pad_pairs(a, pad, npairs)
    if mode == "reflect":
        for ax, (pl, pr) in enumerate(pairs):
            if pl >= a.shape[ax] or pr >= a.shape[ax]:
                _raise("aten reflection_pad: pad >= dim")
    if mode == "constant":
        return mx.pad(a, pairs, mode="constant", constant_values=value)
    return mx.pad(a, pairs, mode=mode)


def _pad_bwd(go, inp, pad, npairs, mode):
    # Folds grad_output's pad regions back onto the input coordinates:
    # replication maps pad positions to the clamped edge index, reflection
    # mirrors without the edge. Separable — fold one axis at a time.
    g = np.array(go)
    n_in = inp.shape
    pairs = _pad_pairs(inp, pad, npairs)
    for ax in range(-npairs, 0):
        pl, _ = pairs[ax]
        n = n_in[ax]
        if pl == 0 and pairs[ax][1] == 0:
            continue
        if mode == "edge":
            idx = np.clip(np.arange(g.shape[ax]) - pl, 0, n - 1)
        else:
            j = np.arange(g.shape[ax])
            idx = np.where(j < pl, pl - j,
                           np.where(j >= pl + n, 2 * (n - 1) + pl - j,
                                    j - pl))
        gm = np.moveaxis(g, ax, 0)
        acc = np.zeros((n,) + gm.shape[1:], dtype=gm.dtype)
        np.add.at(acc, idx, gm)
        g = np.moveaxis(acc, 0, ax)
    return mx.array(g)
def _adaptive_bounds(ins, outs):
    # aten adaptive pooling: start_i = floor(i*in/out),
    # end_i = ceil((i+1)*in/out) — overlapping windows allowed.
    return [(i * ins // outs, -(-(i + 1) * ins // outs))
            for i in range(outs)]


def _pool_gather(flat, bounds_list, kind, spatial):
    # flat: (P, plane_elems); bounds_list[p][d][o] = (start, end) — one
    # bounds set per plane (fractional) or one shared set (adaptive).
    # The per-cell gather indices and validity mask are static ints,
    # built on the host; the device work is one take + masked reduce.
    P, ps = flat.shape
    nd = len(bounds_list[0])
    outs = [len(b) for b in bounds_list[0]]
    ncells = int(np.prod(outs))
    start = np.zeros((P, ncells, nd), dtype=np.int64)
    wid = np.zeros((P, ncells, nd), dtype=np.int64)
    shared = all(b is bounds_list[0] or b == bounds_list[0]
                 for b in bounds_list)
    for p in range(1 if shared else P):
        for d in range(nd):
            b = bounds_list[p][d]
            st = np.fromiter((s for s, e in b), dtype=np.int64,
                             count=outs[d])
            en = np.fromiter((e for s, e in b), dtype=np.int64,
                             count=outs[d])
            pos = (np.arange(ncells)
                   // int(np.prod(outs[d + 1:] or [1]))) % outs[d]
            start[p, :, d] = st[pos]
            wid[p, :, d] = en[pos] - st[pos]
    if shared:
        start = np.broadcast_to(start[:1], (P, ncells, nd))
        wid = np.broadcast_to(wid[:1], (P, ncells, nd))
    wd_max = wid.max(axis=(0, 1))
    wmax = int(np.prod(wd_max))
    offs = np.unravel_index(np.arange(wmax), tuple(int(v) for v in wd_max))
    strides = np.array([int(np.prod(spatial[d + 1:]))
                        for d in range(nd)], dtype=np.int64)
    src = np.zeros((P, ncells, wmax), dtype=np.int64)
    valid = np.ones((P, ncells, wmax), dtype=bool)
    for d in range(nd):
        o = offs[d][None, None, :]
        src = src + (start[:, :, d:d + 1] + o) * strides[d]
        valid = valid & (o < wid[:, :, d:d + 1])
    # masked slots must stay in-bounds for the take; their values are
    # discarded by the mask anyway
    src = np.clip(src, 0, ps - 1)
    idx = mx.array(src)
    vm = mx.array(valid)
    g = mx.take_along_axis(
        flat, idx.reshape(P, -1), axis=1).reshape(P, ncells, wmax)
    if kind == "avg":
        cnt = mx.sum(vm.astype(flat.dtype), axis=-1)
        return mx.sum(mx.where(vm, g, mx.zeros_like(g)),
                      axis=-1) / cnt, None
    # offsets in row-major order visit cells in window layout order, so
    # argmax's first-tie rule keeps torch's first-max-wins index
    g = mx.where(vm, g, mx.full_like(g, float("-inf")))
    v = mx.max(g, axis=-1)
    j = mx.argmax(g, axis=-1, keepdims=True)
    gi = mx.take_along_axis(idx, j, axis=-1)[..., 0]
    return v, gi.astype(mx.int64)


def _adaptive_pool(a, output_size, kind):
    # aten adaptive_{avg,max}_pool{1,2,3}d (and _adaptive_avg_pool{2,3}d):
    # floor/ceil window boundaries, mean or (max, i64 flat idx).
    x = _mx(a)
    outs = (list(output_size) if isinstance(output_size, (list, tuple))
            else [output_size])
    nd = len(outs)
    if x.ndim == nd + 1:
        x, squeeze = mx.reshape(x, (1,) + tuple(x.shape)), True
    elif x.ndim == nd + 2:
        squeeze = False
    else:
        return _raise("adaptive_pool ndim")
    bounds = [_adaptive_bounds(x.shape[2 + d], outs[d]) for d in range(nd)]
    flat = mx.reshape(x, (x.shape[0] * x.shape[1], -1))
    v, i = _pool_gather(flat, [bounds] * flat.shape[0], kind,
                        x.shape[2:])
    shp = (x.shape[0], x.shape[1]) + tuple(outs)
    if kind == "avg":
        out = mx.reshape(v, shp)
        return out[0] if squeeze else out
    v, i = mx.reshape(v, shp), mx.reshape(i, shp)
    return (v[0], i[0]) if squeeze else (v, i)


def _frac_seq(ins, outs, k, s, f64=False):
    # aten generate_intervals: seq[i] = floor((i+s)*a) - floor(s*a) with
    # a = (in-k)/(out-1); seq[out-1] = in-k. Verified against torch 2.15
    # (the floor applies to the whole difference, not per term). aten
    # computes in the input's scalar_t — emulate float32 for non-double
    # inputs (differs from f64 at in=129, out=108, k=2).
    if outs <= 1:
        return [ins - k]
    if f64:
        a = (ins - k) / (outs - 1)
        return [int(math.floor((i + s) * a) - math.floor(s * a))
                for i in range(outs - 1)] + [ins - k]
    a = np.float32(ins - k) / np.float32(outs - 1)
    sf = np.float32(s)
    return [int((np.float32(i) + sf) * a) - int(sf * a)
            for i in range(outs - 1)] + [ins - k]


def _fractional_max_pool(a, kernel_size, output_size, random_samples):
    # aten fractional_max_pool{2,3}d -> (vals, i64 flat idx). Sample order
    # differs by rank (verified on torch 2.15): 2-D consumes
    # random_samples[..., 0]=W, [..., 1]=H; 3-D consumes [0]=D, [1]=H,
    # [2]=W in spatial order.
    x = _mx(a)
    nd = len(output_size)
    ks = list(kernel_size) if isinstance(kernel_size, (list, tuple)) \
        else [kernel_size] * nd
    outs = list(output_size)
    rs = np.asarray(_mx(random_samples)).reshape(-1, nd)
    order = ([nd - 1 - d for d in range(nd)] if nd == 2
             else list(range(nd)))
    squeeze = False
    if x.ndim == nd + 1:
        x, squeeze = mx.reshape(x, (1,) + tuple(x.shape)), True
    elif x.ndim != nd + 2:
        return _raise("fractional_max_pool ndim")
    n, c = x.shape[0], x.shape[1]
    # aten requires _random_samples as (N, C, nd) — one row per plane;
    # anything else raises rather than reusing the last row.
    if rs.shape[0] != n * c:
        return _raise("fractional_max_pool random_samples shape")
    spatial = x.shape[2:]
    bounds_list = []
    for p in range(n * c):
        bounds = []
        for d in range(nd):
            s = float(rs[p, order[d]])
            seq = _frac_seq(spatial[d], outs[d], ks[d], s,
                            x.dtype == mx.float64)
            bounds.append([(st, st + ks[d]) for st in seq])
        bounds_list.append(bounds)
    flat = mx.reshape(x, (n * c, -1))
    v, i = _pool_gather(flat, bounds_list, "max", spatial)
    shp = (n, c) + tuple(outs)
    v, i = mx.reshape(v, shp), mx.reshape(i, shp)
    return (v[0], i[0]) if squeeze else (v, i)


def _max_unpool(a, indices, output_size, stride=None, padding=None):
    # aten max_unpool{2,3}d: scatter the pooled values into a zero output
    # at the flat per-(N,C) indices; overlapping writes are last-wins.
    # stride/padding are the pooling's geometry inputs — the flat indices
    # already encode the output volume, so aten ignores both.
    x, idx = _mx(a), _mx(indices)
    outs = list(output_size)
    squeeze = False
    if x.ndim == len(outs) + 1:
        # unbatched (C, *spatial) is a valid aten input — batch it.
        x, idx = mx.expand_dims(x, 0), mx.expand_dims(idx, 0)
        squeeze = True
    hw = 1
    for d in outs:
        hw *= int(d)
    n, c = x.shape[0], x.shape[1]
    fx = mx.reshape(x, (n * c, -1))
    fi = mx.reshape(idx, (n * c, -1)).astype(mx.int32)
    if fi.size and (int(mx.max(fi)) >= hw or int(mx.min(fi)) < 0):
        # torch raises on an index outside the output volume -> defer to
        # reproduce aten's exact error rather than clamping.
        return _raise("max_unpool index")
    # last-wins scatter as one device op: each (N,C) row writes its
    # targets in source-column order, so the largest column index wins
    # each cell. Score col+1 only — folding fi in would overflow int32
    # once the output volume times pooled size passes 2**31.
    P, K = fx.shape
    score = mx.broadcast_to(
        mx.arange(K, dtype=mx.int32) + 1, (P, K))
    rows = mx.arange(P, dtype=mx.int32)[:, None] * hw
    best = mx.zeros((P * hw,), dtype=mx.int32)
    best = best.at[(fi + rows).reshape(-1)].maximum(score.reshape(-1))
    best = best.reshape(P, hw)
    j = best - 1
    out = mx.take_along_axis(fx, mx.clip(j, 0, K - 1), axis=1)
    out = mx.where(best > 0, out, mx.zeros_like(out))
    out = mx.reshape(out, (n, c) + tuple(outs))
    return out[0] if squeeze else out


def _block_diag(tensors):
    # aten.block_diag: 1-D tensors lift to a single (1, n) row; the result
    # is every argument on the diagonal of a zeros canvas.
    parts = [_mx(t) for t in tensors]
    parts = [mx.reshape(t, (1, 1)) if t.ndim == 0
             else mx.expand_dims(t, 0) if t.ndim == 1 else t for t in parts]
    if any(t.ndim > 2 for t in parts):
        _raise("block_diag dims")
    dt = parts[0].dtype
    for t in parts[1:]:
        dt = mx.result_type(dt, t.dtype)
    parts = [t.astype(dt) for t in parts]
    total = sum(t.shape[1] for t in parts)
    rows, off = [], 0
    for t in parts:
        rows.append(mx.concatenate(
            [mx.zeros((t.shape[0], off), dtype=dt), t,
             mx.zeros((t.shape[0], total - off - t.shape[1]), dtype=dt)],
            axis=1))
        off += t.shape[1]
    return mx.concatenate(rows, axis=0)
def _loss_elem_bwd(go, g, reduction, name):
    # elementwise loss backward: mean divides by numel; go broadcasts
    if reduction not in (0, 1, 2):
        _raise("aten." + name + " reduction")
    if reduction == 1:
        return g * _mx(go) / g.size
    return g * mx.broadcast_to(_mx(go), g.shape)


def _mse_bwd(go, x, y, reduction):
    return _loss_elem_bwd(go, 2.0 * (_mx(x) - _mx(y)), reduction, "mse_loss_backward")


def _huber_bwd(go, x, y, reduction, delta):
    return _loss_elem_bwd(go, mx.clip(_mx(x) - _mx(y), -delta, delta),
                          reduction, "huber_loss_backward")


def _smooth_l1_bwd(go, x, y, reduction, beta):
    d = _mx(x) - _mx(y)
    g = mx.where(mx.abs(d) < beta, d / beta, mx.sign(d))
    return _loss_elem_bwd(go, g, reduction, "smooth_l1_loss_backward")


def _soft_margin_bwd(go, x, y, reduction):
    x, y = _mx(x), _mx(y)
    return _loss_elem_bwd(go, -y * mx.sigmoid(-y * x),
                          reduction, "soft_margin_loss_backward")


def _bce_bwd(go, x, y, weight, reduction):
    x, y = _mx(x), _mx(y)
    g = (x - y) / mx.maximum(x * (1.0 - x), 1e-12)
    if weight is not None:
        g = g * _mx(weight)
    return _loss_elem_bwd(go, g, reduction, "binary_cross_entropy_backward")


def _nll_masks(self, target, weight, ignore_index):
    # shared nll forward/backward pieces: flat (N*S, C) view, target flat.
    # aten also accepts unbatched (C,) input with a scalar target —
    # normalize it to (1, C, 1) internally, but return the ORIGINAL
    # shape so callers emit aten's output shapes.
    a = _mx(self)
    oshape = a.shape
    if a.ndim == 1:
        a = mx.reshape(a, (1, a.shape[0], 1))
    elif a.ndim < 2:
        _raise("aten.nll_loss dims")
    n, c = a.shape[0], a.shape[1]
    s = int(np.prod(a.shape[2:]))
    af = mx.reshape(a, (n, c, s))
    af = mx.transpose(af, axes=(0, 2, 1))
    af = mx.reshape(af, (n * s, c))
    t = mx.reshape(_mx(target), (n * s,))
    return af, t, (n, c, s), oshape


def _nll_loss_nd(self, target, weight, reduction, ignore_index):
    af, t, (n, c, s), shape = _nll_masks(self, target, weight, ignore_index)
    ti = _mx(t).astype(mx.int32)
    keep = ti != ignore_index
    tic = mx.where(keep, ti, mx.zeros_like(ti))
    w_t = mx.take(_mx(weight), tic, axis=0) if weight is not None \
        else mx.ones((n * s,), dtype=af.dtype)
    v = mx.take_along_axis(af, mx.expand_dims(tic, -1), axis=1)
    per = mx.reshape(v, (n * s,)) * w_t
    per = mx.where(keep, per, mx.zeros_like(per))
    if reduction == 0:
        # aten's 'none' loss carries the TARGET's shape: (N,*S) batched,
        # () for an unbatched (C,) input.
        return mx.reshape(-per, _mx(target).shape)
    tot = -mx.sum(per)
    if reduction == 2:
        return tot
    if reduction == 1:
        tw = mx.sum(mx.where(keep, w_t, mx.zeros_like(w_t)))
        return tot / tw
    _raise("aten.nll_loss_nd reduction")


def _nll_bwd(go, self, target, weight, reduction, ignore_index, total_weight, name):
    af, t, (n, c, s), shape = _nll_masks(self, target, weight, ignore_index)
    ti = _mx(t).astype(mx.int32)
    keep = ti != ignore_index
    tic = mx.where(keep, ti, mx.zeros_like(ti))
    w_t = mx.take(_mx(weight), tic, axis=0) if weight is not None \
        else mx.ones((n * s,), dtype=af.dtype)
    if reduction == 1:
        g = mx.broadcast_to(_mx(go) / _mx(total_weight), (n * s,))
    elif reduction in (0, 2):
        g = mx.broadcast_to(mx.reshape(_mx(go), (-1,)), (n * s,))
    else:
        _raise("aten." + name + " reduction")
    g = -w_t * g
    g = mx.where(keep, g, mx.zeros_like(g))
    onehot = mx.arange(c) == mx.expand_dims(tic, -1)
    gf = mx.reshape(onehot.astype(af.dtype) * mx.expand_dims(g, -1), (n, s, c))
    gf = mx.transpose(gf, axes=(0, 2, 1))
    return mx.reshape(gf, shape)


def _multilabel_margin_fwd(self, target, reduction):
    a = _mx(self)
    squeeze = a.ndim == 1
    if a.ndim == 1:
        a = mx.expand_dims(a, 0)
        tgt = mx.expand_dims(_mx(target), 0)
    elif a.ndim == 2:
        tgt = _mx(target)
    else:
        _raise("aten.multilabel_margin_loss dims")
    n, c = a.shape
    ti = tgt.astype(mx.int32)
    # aten reads each row's target list only up to the FIRST -1 — entries
    # after it are padding even when they hold a valid class index.
    ncol = ti.shape[1]
    negpos = mx.where(ti == -1, mx.arange(ncol),
                      mx.full((ncol,), ncol))
    first_neg = mx.min(negpos, axis=1)          # (n,) index of first -1
    listed = (ti != -1) & (mx.arange(ncol) < mx.expand_dims(first_neg, -1))
    # is_target[c] = 1 iff class c appears in the row's target list
    onehot = (mx.expand_dims(mx.arange(c), 0) == mx.expand_dims(ti, -1)) &         mx.expand_dims(listed, -1)
    is_target = mx.max(onehot.astype(mx.int32), axis=1).astype(a.dtype)
    # loss row: sum over listed j, non-target i of max(0, 1 - x_j + x_i) / C
    xj = mx.expand_dims(a, -1)  # (n, c, 1)
    xi = mx.expand_dims(a, 1)   # (n, 1, c)
    hinge = mx.maximum(1.0 - xj + xi, 0.0)
    jmask = mx.expand_dims(is_target, -1)
    imask = mx.expand_dims(1.0 - is_target, 1)
    rows = mx.sum(hinge * jmask * imask, axis=(1, 2)) / c
    if reduction == 0:
        out = mx.reshape(rows, ()) if squeeze else rows
    elif reduction == 1:
        out = mx.mean(rows)
    elif reduction == 2:
        out = mx.sum(rows)
    else:
        _raise("aten.multilabel_margin_loss reduction")
    return out, is_target


def _embedding_dense_bwd(grad_output, indices, num_weights, padding_idx,
                         scale_grad_by_freq):
    go, idx = _mx(grad_output), _mx(indices)
    d = go.shape[-1]
    fi = mx.reshape(idx, (-1,)).astype(mx.int32)
    g = mx.reshape(go, (fi.shape[0], d))
    oh = mx.expand_dims(fi, -1) == mx.expand_dims(
        mx.arange(int(num_weights)), 0)
    if scale_grad_by_freq:
        cnt = mx.maximum(mx.sum(oh.astype(g.dtype), axis=0), 1.0)
        g = g / mx.reshape(mx.take(cnt, fi, axis=0), (-1, 1))
    w = mx.matmul(mx.transpose(oh.astype(g.dtype)), g)
    if padding_idx >= 0 and padding_idx < int(num_weights):
        row = mx.zeros((1, d), dtype=w.dtype)
        w = mx.concatenate(
            [w[:padding_idx], row, w[padding_idx + 1:]], axis=0)
    return w


def _ctc_loss(log_probs, targets, input_lengths, target_lengths, blank=0,
              reduction=1, zero_infinity=False):
    lp = _mx(log_probs)
    if lp.ndim != 3:
        _raise("aten.ctc_loss dims")
    t_max, nb, _ = lp.shape
    if not isinstance(targets, mx.array):
        targets = _mx(targets)
    tg = _mx(targets).astype(mx.int32)
    if not isinstance(input_lengths, mx.array):
        input_lengths = mx.array(
            input_lengths.tolist() if hasattr(input_lengths, "tolist")
            else list(input_lengths))
    if not isinstance(target_lengths, mx.array):
        target_lengths = mx.array(
            target_lengths.tolist() if hasattr(target_lengths, "tolist")
            else list(target_lengths))
    il = [int(v) for v in input_lengths.tolist()]
    tl = [int(v) for v in target_lengths.tolist()]
    if tg.ndim == 2:
        rows = [[int(v) for v in tg[i].tolist()[:tl[i]]] for i in range(nb)]
    else:
        flat = [int(v) for v in tg.tolist()]
        rows, off = [], 0
        for l in tl:
            rows.append(flat[off:off + l]); off += l
    neg_inf = float("-inf")
    losses = []
    for b in range(nb):
        if il[b] == 0:
            # no timesteps -> no alignment path: aten returns +inf
            # (zeroed by zero_infinity below).
            losses.append(mx.array(float("inf")))
            continue
        seq = [blank]
        for v in rows[b]:
            seq.extend((v, blank))
        ns = len(seq)
        lpb = lp[:, b, :]
        if ns > 1:
            prev = mx.concatenate(
                [lpb[0, seq[0:1]], lpb[0, seq[1:2]],
                 mx.full((ns - 2,), neg_inf)])
        else:
            prev = mx.reshape(lpb[0, seq[0]], (1,))
        for t in range(1, il[b]):
            emit = mx.take(lpb[t], mx.array(seq), axis=0)
            a1 = mx.concatenate([mx.array([neg_inf]), prev[:-1]])
            a2 = mx.concatenate(
                [mx.full((2,), neg_inf, lpb.dtype), prev[:-2]])[:ns]
            ok = [s >= 2 and seq[s] != blank and seq[s] != seq[s - 2]
                  for s in range(ns)]
            a2 = mx.where(mx.array(ok), a2, mx.full((ns,), neg_inf))
            prev = emit + mx.logaddexp(mx.logaddexp(prev, a1), a2)
        nll = (-prev[0] if ns == 1
               else -mx.logaddexp(prev[ns - 1], prev[ns - 2]))
        losses.append(mx.reshape(nll, ()))
    losses = mx.stack(losses)
    if zero_infinity:
        losses = mx.where(mx.isinf(losses), mx.zeros_like(losses), losses)
    if reduction == 0:
        return losses
    if reduction == 2:
        return mx.sum(losses)
    if reduction == 1:
        # aten divides each loss by its target length but guards the
        # empty-target case at 1 — tl[b]==0 must not produce 0/0 = NaN.
        denom = mx.maximum(mx.array(tl, dtype=losses.dtype),
                           mx.ones((len(tl),), losses.dtype))
        return mx.mean(losses / denom)
    _raise("aten.ctc_loss reduction")


def _linear(x, w, b=None):
    # aten.linear: x @ w.T (+bias), weight is (out,in); batched x is fine.
    # A 1-D weight is the (n,) dot-projection — transpose only for 2-D.
    w = _mx(w)
    if w.ndim == 1:
        y = mx.matmul(_mx(x), w)
    elif w.ndim == 2:
        y = mx.matmul(_mx(x), _wt(w))
    else:
        return _raise("aten.linear weight must be 1-D or 2-D")
    if b is not None:
        b = _blas_bias(b, tuple(y.shape), "aten.linear")
    return y + b if b is not None else y


def _blas_inplace(b, prod, beta, alpha):
    # aten's in-place BLAS ops ("Bad in-place call") reject a self whose
    # shape differs from the product — broadcasting is functional-only.
    # Checks before scaling so a mismatched b defers instead of failing
    # the broadcast first.
    bb = _mx(b)
    if tuple(bb.shape) != tuple(prod.shape):
        _raise("aten BLAS_: self shape != out")
    # beta=0 makes aten ignore b entirely; multiplying would still
    # propagate NaN/Inf out of it.
    if beta == 0:
        return alpha * prod
    return beta * bb + alpha * prod


def _channel_shuffle(x, groups):
    # aten.channel_shuffle: split C into (groups, C/groups), transpose the
    # two axes, flatten back — errors when groups does not divide C.
    x = _mx(x)
    g = int(groups)
    b, c = x.shape[0], x.shape[1]
    if g <= 0 or c % g:
        _raise("channel_shuffle groups")
    v = mx.swapaxes(mx.reshape(x, (b, g, c // g) + tuple(x.shape[2:])), 1, 2)
    return mx.reshape(v, x.shape)


def _repeat_interleave(a, repeats, dim=None, output_size=None):
    # aten.repeat_interleave: dim=None flattens first; negative repeats
    # error; output_size is only a layout hint on the aten side.
    a = _mx(a)
    if dim is None:
        a = mx.reshape(a, (-1,))
        dim = 0
    n = a.shape[dim]
    if isinstance(repeats, mx.array):
        r = np.asarray(repeats, dtype=np.int64).ravel()
        if (r < 0).any():
            _raise("repeat_interleave negative")
        idx = np.repeat(np.arange(n), r)
    else:
        if int(repeats) < 0:
            _raise("repeat_interleave negative")
        idx = np.repeat(np.arange(n), int(repeats))
    return mx.take(a, mx.array(idx), axis=dim)


def _select_copy(a, dim, idx):
    # int indexing drops the axis, matching torch.select's rank.
    a = _mx(a)
    sl = [slice(None)] * a.ndim
    sl[dim % a.ndim] = int(idx)
    return a[tuple(sl)]
def _up_scales(p, k, nd):
    # aten vec overloads name it scale_factors; default overloads name it
    # scales (1-D) or scales_d/scales_h/scales_w, positional or by name.
    sf = k.get("scale_factors")
    if sf is not None:
        vals = list(sf) if isinstance(sf, (list, tuple)) else [sf] * nd
        return [float(v) for v in vals]
    # A single list/tuple positional is the vec overload's per-axis vector
    # (F.interpolate dispatches aten.upsample_*.vec(x, None, [sx, sy])).
    if len(p) == 1 and isinstance(p[0], (list, tuple)):
        return [float(v) for v in p[0]]
    if nd == 1:
        return [p[-1] if p else k.get("scales")]
    names = ("scales_h", "scales_w") if nd == 2 else (
        "scales_d", "scales_h", "scales_w")
    vals = list(p) + [None] * (nd - len(p))
    return [v if v is not None else k.get(n) for v, n in zip(vals, names)]
def _squeeze_copy(a, dim=None):
    # torch.squeeze(a, dim) is a no-op on axes whose size is not 1;
    # mx.squeeze errors there, so drop non-1 axes before the call.
    a = _mx(a)
    if dim is None:
        axes = [d for d in range(a.ndim) if a.shape[d] == 1]
    else:
        dims = list(dim) if isinstance(dim, (list, tuple)) else [dim]
        axes = [d % a.ndim for d in dims if a.shape[d % a.ndim] == 1]
    return mx.squeeze(a, axis=tuple(axes)) if axes else a


def _tensor_split(a, indices_or_sections, dim=0):
    # aten.tensor_split: an int n gives n near-equal parts (the first
    # len % n get one extra element); an index list cuts at each index —
    # negatives wrap like Python indexing, out-of-range clamps, and a
    # decreasing pair yields the empty slice (torch keeps cut order).
    a = _mx(a)
    dim = dim % a.ndim
    n = a.shape[dim]
    if isinstance(indices_or_sections, mx.array):
        indices_or_sections = indices_or_sections.tolist()
    if isinstance(indices_or_sections, int):
        q, r = divmod(n, indices_or_sections)
        return _split_sizes(a, [q + 1] * r + [q] * (indices_or_sections - r),
                            dim)
    cuts = [0]
    for i in indices_or_sections:
        i = int(i)
        cuts.append(max(0, min(n, n + i if i < 0 else i)))
    cuts.append(n)
    parts = []
    for i in range(len(cuts) - 1):
        sl = [slice(None)] * a.ndim
        sl[dim] = slice(cuts[i], cuts[i + 1])
        parts.append(a[tuple(sl)])
    return tuple(parts)


def _interp_axis(x, axis, out, mode, align, scale=None):
    # torch's source position for one spatial axis: align_corners maps the
    # endpoints, otherwise half-pixel centers; positions clamp to bounds.
    # An explicit scale_factor sets the source stride to 1/scale
    # (aten area_pixel_compute_scale); out_size uses n/out instead.
    n = x.shape[axis]
    if align and out > 1:
        pos = mx.arange(out, dtype=mx.float32) * (n - 1) / (out - 1)
    elif align:
        pos = mx.zeros((out,), dtype=mx.float32)
    else:
        step = 1.0 / scale if scale and scale > 0 else n / out
        pos = (mx.arange(out, dtype=mx.float32) + 0.5) * step - 0.5
        if mode != "bicubic":
            # linear/nearest clip the position; bicubic computes t from
            # the unclipped position and only clamps the tap indices.
            pos = mx.clip(pos, 0.0, float(n - 1))
    shp = [1] * x.ndim
    shp[axis] = out
    if mode == "bicubic":
        # Keys cubic convolution, a = -0.75 — torch's bicubic kernel;
        # taps at floor(pos)-1 .. floor(pos)+2, indices clamped.
        a, t = -0.75, pos - mx.floor(pos)
        acc = None
        for j in range(4):
            d = mx.abs(t - (j - 1))
            d2, d3 = d * d, d * d * d
            w = mx.where(d <= 1.0,
                         (a + 2) * d3 - (a + 3) * d2 + 1,
                         a * d3 - 5 * a * d2 + 8 * a * d - 4 * a)
            w = mx.where(d < 2.0, w, mx.zeros_like(w))
            idx = mx.clip((mx.floor(pos) + (j - 1)).astype(mx.int32), 0, n - 1)
            acc = mx.take(x, idx, axis=axis) * mx.reshape(w, shp) if acc is None \
                else acc + mx.take(x, idx, axis=axis) * mx.reshape(w, shp)
        return acc
    lo = mx.floor(pos).astype(mx.int32)
    hi = mx.clip(lo + 1, 0, n - 1)
    w = mx.reshape((pos - mx.floor(pos)).astype(x.dtype), shp)
    return mx.take(x, lo, axis=axis) * (1 - w) + \
        mx.take(x, hi, axis=axis) * w


def _upsample(a, out_size, scales, mode, align):
    # aten.upsample_*: output_size wins; otherwise out = floor(in*scale).
    x = _mx(a)
    scales = [float(np.ravel(s)[0]) if s is not None else None
              for s in scales]
    if out_size is not None:
        sizes = [int(s) for s in out_size]
    elif all(s is not None for s in scales):
        sizes = [int(np.floor(x.shape[2 + i] * s))
                 for i, s in enumerate(scales)]
    else:
        return _raise("upsample size")
    # aten's default overload passes output_size AND scales; a present
    # scale still sets the source stride (area_pixel_compute_scale).
    if mode == "nearest":
        for i, o in enumerate(sizes):
            n = x.shape[2 + i]
            s = scales[i]
            step = 1.0 / s if s and s > 0 else n / o
            idx = mx.clip(mx.floor(mx.arange(o, dtype=mx.float32) * step)
                          .astype(mx.int32), 0, n - 1)
            x = mx.take(x, idx, axis=2 + i)
        return x
    if x.dtype not in (mx.float32, mx.float16, mx.bfloat16):
        _raise("upsample " + mode + " dtype")
    for i, o in enumerate(sizes):
        x = _interp_axis(x, 2 + i, o,
                         "bicubic" if mode == "bicubic" else "linear",
                         bool(align),
                         scale=scales[i])
    return x



# --- Loss functions (PT-AL-r) --------------------------------------------------


def _reduce_loss(x, name, reduction):
    # aten passes the reduction enum as an int: 0 none, 1 mean, 2 sum.
    if reduction == 0:
        return x
    if reduction == 2:
        return mx.sum(x)
    if reduction == 1:
        return mx.mean(x)
    return _raise(f"{name} reduction")


def _mse_loss(a, b, reduction=1):
    d = _mx(a) - _mx(b)
    return _reduce_loss(d * d, "aten.mse_loss", reduction)


def _l1_loss(a, b, reduction=1):
    return _reduce_loss(mx.abs(_mx(a) - _mx(b)), "aten.l1_loss", reduction)


def _smooth_l1_loss(a, b, reduction=1, beta=1.0):
    if beta <= 0:
        _raise("aten.smooth_l1_loss beta")
    d = mx.abs(_mx(a) - _mx(b))
    loss = mx.where(d < beta, 0.5 * d * d / beta, d - 0.5 * beta)
    return _reduce_loss(loss, "aten.smooth_l1_loss", reduction)


def _huber_loss(a, b, reduction=1, delta=1.0):
    if delta <= 0:
        _raise("aten.huber_loss delta")
    d = mx.abs(_mx(a) - _mx(b))
    loss = mx.where(d <= delta, 0.5 * d * d, delta * (d - 0.5 * delta))
    return _reduce_loss(loss, "aten.huber_loss", reduction)


def _nll_loss_fwd(a, target, weight=None, reduction=1, ignore_index=-100):
    # aten.nll_loss(self log-probs (N,C,...), target (N,...), weight (C,)?,
    # reduction, ignore_index). Mean reduction divides by the total weight
    # of the kept classes, not the element count.
    a = _mx(a)
    t = _mx(target).astype(mx.int32)
    if a.ndim < 2 or t.shape != (a.shape[0],) + a.shape[2:]:
        _raise("aten.nll_loss target shape")
    C = a.shape[1]
    valid = (t >= 0) & (t < C) & (t != ignore_index)
    tc = mx.where(valid, t, mx.zeros_like(t))
    idx = mx.expand_dims(tc, 1)
    lp = mx.squeeze(mx.take_along_axis(a, idx, axis=1), 1)
    if weight is None:
        w = valid.astype(lp.dtype)
    else:
        w = mx.take(_mx(weight), tc) * valid
    loss = -w * lp
    tw = mx.sum(w)
    if reduction == 0:
        out = loss
    elif reduction == 2:
        out = mx.sum(loss)
    elif reduction == 1:
        out = mx.sum(loss) / tw
    else:
        return _raise("aten.nll_loss reduction")
    return out, tw


def _cross_entropy(a, target, weight=None, reduction=1,
                   ignore_index=-100, label_smoothing=0.0):
    # aten.cross_entropy(self, target, weight?, reduction, ignore_index,
    # label_smoothing). Class dim is 1 for ndim>1, else 0; float targets of
    # self's shape are soft label distributions.
    if not (0.0 <= label_smoothing < 1.0):
        _raise("aten.cross_entropy label_smoothing")
    a = _mx(a)
    t = _mx(target)
    cd = 1 if a.ndim > 1 else 0
    if t.shape == a.shape and t.dtype in (mx.float16, mx.float32, mx.bfloat16):
        lp = mx.log(mx.clip(mx.softmax(a, axis=cd), 1e-20, None))
        # aten smooths probability targets too: t' = (1-eps)*t + eps/C.
        C = a.shape[cd]
        ts = t * (1.0 - label_smoothing) + label_smoothing / C
        if weight is None:
            per = -mx.sum(ts * lp, axis=cd)
        else:
            wc = _mx(weight)
            wv = mx.reshape(wc, (1,) * cd + (C,)
                            + (1,) * (a.ndim - cd - 1))
            per = -mx.sum(ts * lp * wv, axis=cd)
        return _reduce_loss(per, "aten.cross_entropy", reduction)
    lp = mx.log(mx.clip(mx.softmax(a, axis=cd), 1e-20, None))
    if cd == 0:
        a2 = mx.expand_dims(lp, 0)
        t2 = mx.reshape(t.astype(mx.int32), (1,))
    else:
        a2 = lp
        t2 = t.astype(mx.int32)
    C = a2.shape[1]
    valid = (t2 >= 0) & (t2 < C) & (t2 != ignore_index)
    tc = mx.where(valid, t2, mx.zeros_like(t2))
    lp_t = mx.squeeze(mx.take_along_axis(
        a2, mx.expand_dims(tc, 1), axis=1), 1)
    if weight is None:
        w = valid.astype(lp_t.dtype)
        sm = -mx.mean(a2, axis=1)
    else:
        wc = _mx(weight)
        w = mx.take(wc, tc) * valid
        # torch's weighted smooth term is -sum_j(w_j * lp_j)/C (verified
        # against aten 2.15; the divisor is the class count, not w.sum())
        sm = -mx.sum(a2 * mx.reshape(wc, (1, C) + (1,) * (a2.ndim - 2)),
                     axis=1) / C
    per = (1.0 - label_smoothing) * w * (-lp_t) + \
        label_smoothing * sm * valid
    if reduction == 0:
        return per
    if reduction == 2:
        return mx.sum(per)
    if reduction == 1:
        return mx.sum(per) / mx.sum(w)
    return _raise("aten.cross_entropy reduction")


def _bce(a, b, weight=None, reduction=1):
    p, t = _mx(a), _mx(b)
    # aten clamps each log term at -100: saturated probs (p in {0,1})
    # return 0, not 0 * -inf = NaN.
    lp = mx.maximum(mx.log(p), -100.0)
    l1p = mx.maximum(mx.log1p(-p), -100.0)
    loss = -(t * lp + (1 - t) * l1p)
    if weight is not None:
        loss = loss * _mx(weight)
    return _reduce_loss(loss, "aten.binary_cross_entropy", reduction)


def _bce_logits(a, b, weight=None, pos_weight=None, reduction=1):
    x, t = _mx(a), _mx(b)
    z = mx.log1p(mx.exp(-mx.abs(x))) + mx.maximum(-x, mx.zeros_like(x))
    if pos_weight is None:
        loss = (1 - t) * x + z
    else:
        loss = (1 - t) * x + (1 + (_mx(pos_weight) - 1) * t) * z
    if weight is not None:
        loss = loss * _mx(weight)
    return _reduce_loss(loss, "aten.binary_cross_entropy_with_logits",
                        reduction)


def _kl_div(a, b, reduction=1, log_target=False):
    # torch's aten 'mean' divides by numel (batchmean is a different op).
    x, t = _mx(a), _mx(b)
    if x.shape != t.shape:
        _raise("aten.kl_div target shape")
    if log_target:
        pt = mx.exp(t) * (t - x)
    else:
        pt = mx.where(t != 0, t * (mx.log(t) - x), mx.zeros_like(t))
    if reduction == 0:
        return pt
    if reduction == 2:
        return mx.sum(pt)
    if reduction == 1:
        return mx.mean(pt)
    return _raise("aten.kl_div reduction")


def _hinge_embedding(a, t, margin=1.0, reduction=1):
    x, y = _mx(a), _mx(t)
    loss = mx.where(y == 1, x, mx.maximum(margin - x, mx.zeros_like(x)))
    return _reduce_loss(loss, "aten.hinge_embedding_loss", reduction)


def _margin_ranking(x1, x2, t, margin=0.0, reduction=1):
    loss = mx.maximum(-_mx(t) * (_mx(x1) - _mx(x2)) + margin,
                      mx.zeros_like(_mx(t)))
    return _reduce_loss(loss, "aten.margin_ranking_loss", reduction)


def _multi_margin(a, t, p=1, margin=1.0, weight=None, reduction=1):
    if p not in (1, 2):
        _raise("aten.multi_margin_loss p")
    a = _mx(a)
    t = _mx(t).astype(mx.int32)
    if a.ndim != 2 or t.shape != (a.shape[0],):
        _raise("aten.multi_margin_loss shape")
    N, C = a.shape
    xy = mx.take_along_axis(a, mx.reshape(t, (N, 1)), axis=1)
    hinge = mx.maximum(margin - xy + a, mx.zeros_like(a))
    mask = mx.arange(C) != mx.reshape(t, (N, 1))
    hinge = mx.where(mask, hinge, mx.zeros_like(hinge))
    if p == 2:
        hinge = hinge * hinge
    per = mx.sum(hinge, axis=1) / C
    if weight is not None:
        per = per * mx.take(_mx(weight), t)
    return _reduce_loss(per, "aten.multi_margin_loss", reduction)


def _soft_margin(a, t, reduction=1):
    loss = mx.log1p(mx.exp(-_mx(t) * _mx(a)))
    return _reduce_loss(loss, "aten.soft_margin_loss", reduction)


def _cosine_embedding(x1, x2, t, margin=0.0, reduction=1):
    a, b = _mx(x1), _mx(x2)
    if a.ndim != 2 or a.shape != b.shape:
        _raise("aten.cosine_embedding_loss shape")
    num = mx.sum(a * b, axis=1)
    den = mx.sqrt(mx.sum(a * a, axis=1)) * mx.sqrt(mx.sum(b * b, axis=1))
    cos = num / mx.clip(den, 1e-8, None)
    y = _mx(t)
    loss = mx.where(y == 1, 1 - cos, mx.maximum(
        cos - margin, mx.zeros_like(cos)))
    return _reduce_loss(loss, "aten.cosine_embedding_loss", reduction)


def _pdist_rows(x, y, p, eps):
    # F.pairwise_distance adds eps inside the norm.
    d = mx.abs(_mx(x) - _mx(y) + eps)
    return mx.power(mx.sum(mx.power(d, p), axis=1), 1.0 / p)


def _triplet_margin(anchor, pos, neg, margin=1.0, p=2.0, eps=1e-6,
                    swap=False, reduction=1):
    dp = _pdist_rows(anchor, pos, p, eps)
    if swap:
        dn = mx.minimum(_pdist_rows(anchor, neg, p, eps),
                        _pdist_rows(pos, neg, p, eps))
    else:
        dn = _pdist_rows(anchor, neg, p, eps)
    loss = mx.maximum(dp - dn + margin, mx.zeros_like(dp))
    return _reduce_loss(loss, "aten.triplet_margin_loss", reduction)


def _poisson_nll(a, t, log_input=True, full=False, eps=1e-8, reduction=1):
    x, y = _mx(a), _mx(t)
    if log_input:
        loss = mx.exp(x) - y * x
    else:
        loss = x - y * mx.log(x + eps)
    if full:
        stir = mx.where(y > 1, y * mx.log(y) - y +
                        0.5 * mx.log(2 * mx.pi * y), mx.zeros_like(y))
        loss = loss + stir
    return _reduce_loss(loss, "aten.poisson_nll_loss", reduction)


def _gaussian_nll(a, t, var, full=False, eps=1e-6, reduction=1):
    v = mx.clip(_mx(var), eps, None)
    d = _mx(a) - _mx(t)
    loss = 0.5 * (mx.log(v) + d * d / v)
    if full:
        loss = loss + 0.5 * float(np.log(2 * np.pi))
    return _reduce_loss(loss, "aten.gaussian_nll_loss", reduction)

def _stft_window(n_fft, win_length, window, x):
    # aten centers a win_length window inside the n_fft frame; a missing
    # window is rectangular.
    wl = n_fft if win_length is None else int(win_length)
    if wl > n_fft:
        _raise("stft: win_length > n_fft")
    wtype = mx.float32 if x.dtype == mx.complex64 else x.dtype
    w = mx.ones((wl,), wtype) if window is None else _mx(window)
    left = (n_fft - wl) // 2
    if left or wl != n_fft:
        w = mx.pad(w, [(left, n_fft - wl - left)])
    return w

def _blas_term(b, prod, beta, alpha):
    # functional form: beta=0 ignores b (NaN/Inf must not propagate).
    return alpha * prod if beta == 0 else beta * _mx(b) + alpha * prod

# --- Random / distribution ops (PT-AL-ak) -------------------------------------
# Random streams never match torch's MT19937, so these lowerings match the
# contract (shape, dtype, support) rather than values; the parity test checks
# distributions statistically.


def _rshape(size):
    return tuple(int(s) for s in (size.tolist() if isinstance(size, mx.array) else size))


def _poisson(rate):
    rate = _mx(rate).astype(mx.float32)
    # Knuth counts uniform products > e^-lam; e^-lam underflows float32
    # near lam=87, so cap the Knuth branch at lam<=64 and use a normal
    # approximation (correct mean/variance) for larger rates. Clamping
    # the branch input, not the rate, keeps the column count bounded.
    kk = 64 * 4 + 64
    u = mx.random.uniform(shape=(*rate.shape, kk))
    lam_k = mx.minimum(rate, 64.0)
    tail = mx.cumprod(u, axis=-1) > mx.exp(-lam_k[..., None])
    knuth = mx.sum(tail.astype(mx.int32), axis=-1).astype(rate.dtype)
    z = mx.random.normal(rate.shape, dtype=rate.dtype)
    normal = mx.maximum(mx.round(rate + mx.sqrt(rate) * z), 0.0)
    return mx.where(rate <= 64.0, knuth, normal).astype(rate.dtype)


def _uniform_(a, frm=0.0, to=1.0):
    a = _mx(a)
    return mx.random.uniform(frm, to, a.shape, a.dtype)


def _cauchy(a, median=0.0, sigma=1.0):
    a = _mx(a)
    u = mx.random.uniform(shape=a.shape, dtype=a.dtype)
    return median + sigma * mx.tan(math.pi * (u - 0.5))


def _exponential(a, lambd=1.0):
    a = _mx(a)
    u = mx.random.uniform(shape=a.shape, dtype=a.dtype)
    return -mx.log1p(-u) / lambd


def _geometric(a, p):
    a = _mx(a)
    u = mx.random.uniform(shape=a.shape, dtype=a.dtype)
    return (mx.floor(mx.log(u) / mx.log1p(-p)) + 1).astype(a.dtype)


def _log_normal(a, mean=1.0, std=2.0):
    a = _mx(a)
    return mx.exp(mx.random.normal(a.shape, a.dtype) * std + mean)


def _rrelu_with_noise(a, noise, lower=0.125, upper=1/3, training=False, **k):
    # aten overwrites the caller's noise buffer each training call; a
    # stateless lowering samples fresh — same distribution either way.
    a = _mx(a)
    if training:
        slope = mx.random.uniform(float(lower), float(upper), a.shape)
        return mx.where(a > 0, a, a * slope)
    slope = (float(lower) + float(upper)) / 2
    return mx.where(a > 0, a, a * slope)


def _multinomial(a, num_samples, replacement=False, **k):
    a = _mx(a).astype(mx.float32)
    # aten: 1-D -> (n,) int64; batched (B,p) -> (B,n). mx.categorical samples
    # along the last axis from logits.
    logits = mx.log(a)
    if replacement:
        return mx.random.categorical(
            logits, num_samples=int(num_samples)).astype(mx.int64)
    # categorical always draws WITH replacement; the no-replacement case
    # needs distinct indices, which the Gumbel-top-k trick gives exactly:
    # logits + gumbel noise, take the top-k positions (descending key is
    # also torch's draw order).
    # aten only refuses num_samples > the category count itself;
    # zero-prob entries sort last under the same rule (key = -inf).
    if int(num_samples) > a.shape[-1]:
        return _raise("aten.multinomial: num_samples > categories")
    u = mx.random.uniform(0, 1, logits.shape)
    keys = logits - mx.log(-mx.log(u))
    return mx.argsort(-keys, axis=-1)[..., :int(num_samples)].astype(
        mx.int64)


def _gcd_lcm(a, b, kind, name):
    # aten.gcd/lcm: elementwise integer gcd/lcm. torch has no float
    # kernel — refuse the same dtypes instead of truncating. Euclid's
    # loop runs on-device; Fibonacci inputs bound it to ~92 steps for
    # int64, so a fixed 96 keeps the worst case exact.
    x, y = _mx(a), _mx(b)
    if (mx.issubdtype(x.dtype, mx.floating)
            or mx.issubdtype(y.dtype, mx.floating)):
        _raise(name + " dtype")
    dt = mx.result_type(x.dtype, y.dtype)
    xa = mx.abs(x.astype(mx.int64))
    xb = mx.abs(y.astype(mx.int64))
    for _ in range(96):
        live = xb != 0
        xa, xb = mx.where(live, xb, xa), mx.where(
            live, xa % mx.where(live, xb, 1), 0)
    if kind == "gcd":
        return xa.astype(dt)
    # aten lcm = |a/g*b| — divide by the gcd first or the promoted-dtype
    # product overflows (int32 lcm(65536,65536) -> 0); g==0 -> 0.
    g = mx.where(xa == 0, xa + 1, xa).astype(dt)
    prod = mx.abs(x.astype(dt) // g * y.astype(dt))
    return mx.where(xa == 0, xa, prod).astype(dt)


def _fill(a, v):
    # aten.fill(.Scalar/.Tensor): every cell takes the scalar value,
    # cast to self's dtype.
    x = _mx(a)
    if isinstance(v, mx.array):
        if v.ndim != 0:
            _raise("fill.Tensor")
        v = np.asarray(v).item()
    return mx.full(x.shape, v, dtype=x.dtype)


def _copy_out(a, src, non_blocking=False):
    # aten.copy: broadcast src into self's shape and cast to self's
    # dtype (the copy_ write modeled functionally).
    x, s = _mx(a), _mx(src)
    return mx.broadcast_to(s, x.shape).astype(x.dtype)


def _as_strided_scatter(a, src, size, stride, storage_offset=None):
    # aten.as_strided_scatter: src's row-major elements land at the
    # strided-view cells of self; src must match the view shape exactly.
    x = _mx(a)
    s = np.asarray(_mx(src))
    size = tuple(int(v) for v in size)
    stride = tuple(int(v) for v in stride)
    off = int(storage_offset or 0)
    if tuple(s.shape) != size:
        _raise("aten.as_strided_scatter: src must match the view size")
    flat = np.asarray(x).reshape(-1).copy()
    idx = off + np.indices(size).reshape(len(size), -1).T.dot(
        np.array(stride, dtype=np.int64))
    flat[idx] = s.reshape(-1)
    return mx.array(flat.reshape(x.shape), x.dtype)


def _bitwise_shift(a, b, op, name, arithmetic_fill):
    # aten.bitwise_left/right_shift are integer-only — a floating input
    # is NotImplemented in aten too. torch clamps a count >= bitwidth of
    # the *promoted* dtype: left -> 0; right -> 0, or -1 arithmetic fill
    # on signed negatives. mx wraps the count (x86 shl/sar semantics)
    # — mask it to torch's.
    a_arr = isinstance(a, mx.array)
    b_arr = isinstance(b, mx.array)
    a, b = _mx(a), _mx(b)
    if not isinstance(a, mx.array):
        a = mx.array(a)
    if not isinstance(b, mx.array):
        b = mx.array(b)
    if a.dtype in (mx.float32, mx.float16, mx.bfloat16) or \
            b.dtype in (mx.float32, mx.float16, mx.bfloat16):
        _raise(f"{name} on floating input")
    # torch weak typing: a Python scalar operand takes the tensor
    # operand's dtype instead of promoting the whole op to int32.
    if a_arr and not b_arr:
        b = b.astype(a.dtype)
    elif b_arr and not a_arr:
        a = a.astype(b.dtype)
    res = op(a, b)
    over = b >= _shift_bits(res.dtype)
    fill = mx.where(a < 0, -1, 0) if arithmetic_fill else mx.array(0, dtype=res.dtype)
    return mx.where(over, fill.astype(res.dtype), res)

def _float_power_inplace(a, b):
    # aten float_power always produces float64; the backend cannot
    # represent the in-place float64 result — defer unconditionally.
    return _raise("aten.float_power_ unsupported")


def _gelu_tanh(a):
    # aten gelu approximate="tanh": 0.5x(1 + tanh(sqrt(2/pi)(x + 0.044715x^3)))
    return 0.5 * a * (1.0 + mx.tanh(
        math.sqrt(2.0 / math.pi) * (a + 0.044715 * a * a * a)))


def _spec_poly(a, n, p1, rec):
    # aten.special_<polynomial>(x, n): n is a per-element degree tensor
    # broadcasting against x (floats truncate, negatives -> 0). Every
    # orthopoly here has p_0 = 1; the recurrence runs k=1..max(n) and
    # each element keeps the degree its own n selects.
    x = _mx(a)
    nn = np.asarray(_mx(n)).astype(np.int64)
    shape = np.broadcast_shapes(np.asarray(x).shape, nn.shape)
    x = mx.broadcast_to(x, shape)
    nn = np.broadcast_to(nn, shape)
    r = mx.where(mx.array(nn == 0), mx.ones_like(x), mx.zeros_like(x))
    pk, pkm1 = p1(x), mx.ones_like(x)
    for k in range(1, int(nn.max(initial=0)) + 1):
        r = mx.where(mx.array(nn == k), pk, r)
        pk, pkm1 = rec(k, x, pk, pkm1), pk
    return r


def _poly_seed(a, kind):
    # (p1(x), rec(k, x, pk, pkm1)) for each family. T/U/V/W share the
    # 2x*pk - pkm1 recurrence and differ only in p_1.
    two_x = lambda x: 2.0 * x
    rec_std = lambda k, x, pk, q: 2.0 * x * pk - q
    if kind == "t":
        return (lambda x: x), rec_std
    if kind == "u":
        return (lambda x: 2.0 * x), rec_std
    if kind == "v":
        return (lambda x: 2.0 * x - 1.0), rec_std
    if kind == "w":
        return (lambda x: 2.0 * x + 1.0), rec_std
    if kind == "h":  # physicists' Hermite
        return (lambda x: 2.0 * x), \
            lambda k, x, pk, q: 2.0 * x * pk - 2.0 * k * q
    if kind == "he":  # probabilists' Hermite
        return (lambda x: x), lambda k, x, pk, q: x * pk - k * q
    if kind == "l":  # Laguerre
        return (lambda x: 1.0 - x), \
            lambda k, x, pk, q: ((2 * k + 1 - x) * pk - k * q) / (k + 1)
    if kind == "p":  # Legendre
        return (lambda x: x), \
            lambda k, x, pk, q: ((2 * k + 1) * x * pk - k * q) / (k + 1)
    return _raise(f"special polynomial {kind}")


def _shifted_poly(a, n, kind):
    # shifted Chebyshev = the unshifted polynomial at 2x - 1.
    p1, rec = _poly_seed(a, kind)
    return _spec_poly(_mx(a) * 2.0 - 1.0, n, p1, rec)


def _bessel_series(a, nu):
    # J_nu(x) = sum (-1)^k (x/2)^(2k+nu) / (k! Gamma(k+nu+1)); nu in {0,1}.
    a = _mx(a).astype(mx.float32)
    xh = a * 0.5
    t = mx.power(xh, nu) if nu else mx.ones_like(a)
    s = t
    for k in range(1, 40):
        t = -t * xh * xh / (k * (k + nu))
        s = s + t
    return s, a


def _bessel_asym(a, nu, is_y):
    # DLMF 10.17: (2/pi x)^.5 [f(omega) P - g(omega) Q], omega = x -
    # (nu/2 + 1/4) pi; a_k = a_{k-1} (4 nu^2 - (2k-1)^2) / (8k). J uses
    # cos/sin, Y swaps to sin/-cos. Valid x >~ 8.
    x = mx.abs(a)
    w = x - (nu * 0.5 + 0.25) * math.pi
    po = mx.ones_like(x)
    qo = mx.zeros_like(x)
    ak = 1.0
    for k in range(1, 13):
        ak = ak * (4.0 * nu * nu - (2 * k - 1) ** 2) / (8.0 * k)
        if k % 2 == 0:
            po = po + ak * mx.power(x, -k)
        else:
            qo = qo + ak * mx.power(x, -k)
    if is_y:
        return mx.sqrt(2.0 / (math.pi * x)) * (mx.sin(w) * po
                                               + mx.cos(w) * qo)
    return mx.sqrt(2.0 / (math.pi * x)) * (mx.cos(w) * po
                                           - mx.sin(w) * qo)


def _bessel_j0(a):
    s, a = _bessel_series(a, 0)
    return mx.where(mx.abs(a) > 15.0, _bessel_asym(a, 0, False), s)


def _bessel_j1(a):
    s, a = _bessel_series(a, 1)
    return mx.where(mx.abs(a) > 15.0, _bessel_asym(a, 1, False), s)


def _bessel_y0(a):
    # Y0 = (2/pi)(ln(x/2) + gamma) J0 + (2/pi) sum (-1)^(k-1) H_k
    # (x^2/4)^k / (k!)^2 ; NaN for x <= 0, asymptotic past 15.
    a = _mx(a).astype(mx.float32)
    j0, _ = _bessel_series(a, 0)
    x2 = a * a * 0.25
    t, s, h = mx.ones_like(a), mx.zeros_like(a), 0.0
    for k in range(1, 40):
        h += 1.0 / k
        t = -t * x2 / (k * k)
        s = s + h * t
    lo = (2.0 / math.pi) * ((mx.log(a * 0.5) + 0.5772156649) * j0 - s)
    r = mx.where(a > 15.0, _bessel_asym(a, 0, True), lo)
    # x==0 -> -inf, x<0 -> NaN
    return mx.where(a == 0.0, mx.array(float("-inf"), mx.float32),
                    mx.where(a < 0.0,
                             mx.array(float("nan"), mx.float32), r))


def _bessel_y1(a):
    # DLMF 10.8.2: Y1 = -2/(pi x) + (2/pi)(ln(x/2) + gamma) J1
    #   - (x/pi) sum (psi(k+1) + psi(k+2)) (x^2/4)^k / (k! (k+1)!)
    # with psi(k+1) = H_k - gamma. NaN for x <= 0.
    a = _mx(a).astype(mx.float32)
    j1, _ = _bessel_series(a, 1)
    x2 = a * a * 0.25
    t, s, h = mx.ones_like(a), mx.zeros_like(a), 0.0
    for k in range(40):
        if k:
            t = -t * x2 / (k * (k + 1))
            h += 1.0 / k
        s = s + (2.0 * h + 1.0 / (k + 1) - 2.0 * 0.5772156649) * t
    lo = (-2.0 / (math.pi * a)
          + (2.0 / math.pi) * mx.log(a * 0.5) * j1
          - (a * 0.5 / math.pi) * s)
    r = mx.where(a > 15.0, _bessel_asym(a, 1, True), lo)
    return mx.where(a == 0.0, mx.array(float("-inf"), mx.float32),
                    mx.where(a < 0.0,
                             mx.array(float("nan"), mx.float32), r))


def _k_asym(a, n):
    # K_nu ~ e^-x sqrt(pi/2x) sum a_k/x^k with
    # a_k = a_{k-1} (4nu^2 - (2k-1)^2)/(8k) (DLMF 10.40).
    x = _mx(a)
    s = mx.ones_like(x)
    ak = 1.0
    for k in range(1, 13):
        ak = ak * (4.0 * n * n - (2 * k - 1) ** 2) / (8.0 * k)
        s = s + ak * mx.power(x, -k)
    return s * mx.sqrt(math.pi / (2.0 * x))


def _bessel_k(a, n, scaled):
    # DLMF 10.31: K_0 = -ln(z/2) I_0 + sum psi(k+1) (z^2/4)^k/(k!)^2;
    # K_1 = 1/z + ln(z/2) I_1 - (z/4) sum (psi(k+1)+psi(k+2))
    # (z^2/4)^k/(k!(k+1)!). Series to |x|<=4, asymptotic past; x<=0 NaN.
    # Scaled multiplies the whole result by e^x (asymptotic drops e^-x).
    a = _mx(a).astype(mx.float32)
    x2 = a * a * 0.25
    t, s, h = mx.ones_like(a), mx.zeros_like(a), 0.0
    if n == 0:
        i0 = _i0(a)
        s = -0.5772156649 * i0
        for k in range(1, 40):
            t = t * x2 / (k * k)
            h += 1.0 / k
            s = s + h * t
        lo = -mx.log(a * 0.5) * i0 + s
    else:
        for k in range(40):
            if k:
                t = t * x2 / (k * (k + 1))
                h += 1.0 / k
            s = s + (2.0 * h + 1.0 / (k + 1) - 2.0 * 0.5772156649) * t
        lo = 1.0 / a + mx.log(a * 0.5) * _i1(a) - a * 0.25 * s
    hi = _k_asym(a, n)
    if scaled:
        r = mx.where(a > 4.0, hi, mx.exp(a) * lo)
    else:
        r = mx.where(a > 4.0, hi * mx.exp(-a), lo)
    return mx.where(a == 0.0, mx.array(float("inf"), mx.float32),
                    mx.where(a < 0.0,
                             mx.array(float("nan"), mx.float32), r))


def _bessel_k0(a):
    return _bessel_k(a, 0, False)


def _bessel_k1(a):
    return _bessel_k(a, 1, False)


def _bessel_k0e(a):
    return _bessel_k(a, 0, True)


def _bessel_k1e(a):
    return _bessel_k(a, 1, True)


def _spherical_j0(a):
    # j_0(x) = sin(x)/x, j_0(0) = 1.
    a = _mx(a).astype(mx.float32)
    return mx.where(a == 0.0, mx.ones_like(a), mx.sin(a) / a)


def _airy_ai(a):
    # Ai(x) = c1 f - c2 g (series, |x|<~3): f_k = prod(3j+1) x^{3k}/(3k)!,
    # g_k = prod(3j+2) x^{3k+1}/(3k+1)!. Past that the DLMF 9.7
    # asymptotics: decaying for x>0, sin/cos modulated for x<0.
    a = _mx(a).astype(mx.float32)
    x3 = a * a * a
    # ratio-form terms (k-th = prev * x^3/((3k)(3k-1)) for f, /((3k+1)
    # (3k)) for g) converge for all x without a large-power overflow.
    f, tf = mx.ones_like(a), mx.ones_like(a)
    for k in range(1, 60):
        tf = tf * x3 / (3 * k * (3 * k - 1))
        f = f + tf
    g, tg = a, a
    for k in range(1, 60):
        tg = tg * x3 / (3 * k * (3 * k + 1))
        g = g + tg
    lo = 0.3550280539 * f - 0.2588194038 * g
    # x -> +inf: Ai ~ exp(-z)/(2 sqrt(pi) x^.25) sum (-1)^k u_k z^-k,
    # z = (2/3) x^1.5, u_k = u_{k-1} (6k-5)(6k-3)(6k-1)/(216k(2k-1))
    z = (2.0 / 3.0) * mx.power(a, 1.5)
    s, uk = mx.ones_like(a), 1.0
    for k in range(1, 5):
        uk = uk * (6.0 * k - 5.0) * (6.0 * k - 3.0) * (6.0 * k - 1.0) \
            / (216.0 * k * (2.0 * k - 1.0))
        s = s + ((-1.0) ** k) * uk * mx.power(z, -k)
    hi = mx.exp(-z) / (2.0 * math.sqrt(math.pi) * mx.power(a, 0.25)) * s
    # x -> -inf: Ai ~ (sin(z) P - cos(z) Q) / (sqrt(pi) (-x)^.25),
    # z = (2/3)(-x)^1.5 + pi/4, same u_k split even/odd powers.
    xm = -a
    zeta = (2.0 / 3.0) * mx.power(xm, 1.5)
    zn = zeta + math.pi / 4.0
    pe, qe, uk = mx.ones_like(a), mx.zeros_like(a), 1.0
    for k in range(1, 9):
        uk = uk * (6.0 * k - 5.0) * (6.0 * k - 3.0) * (6.0 * k - 1.0) \
            / (216.0 * k * (2.0 * k - 1.0))
        if k % 2 == 0:
            pe = pe + ((-1.0) ** (k // 2)) * uk * mx.power(zeta, -k)
        else:
            qe = qe + ((-1.0) ** ((k - 1) // 2)) * uk \
                * mx.power(zeta, -k)
    ngi = (mx.sin(zn) * pe - mx.cos(zn) * qe) \
        / (math.sqrt(math.pi) * mx.power(xm, 0.25))
    # the f/g power series is f32-safe in |x| <~ 4.5 (positive-x
    # cancellation) and x >~ -7.5 (peak-term growth); the asymptotic
    # tails take over past those bounds at their optimal ~4 terms.
    r = mx.where(a >= 4.5, hi, mx.where(a <= -7.5, ngi, lo))
    return r
# PT-AL-ap: forward loss family + softmax internals
# ---------------------------------------------------------------------------



def _log_softmax(x, dim, half_to_float=False):
    x = _mx(x)
    if half_to_float and x.dtype in (mx.float16, mx.bfloat16):
        x = x.astype(mx.float32)
    m = mx.max(x, axis=dim, keepdims=True)
    z = x - m
    return z - mx.log(mx.sum(mx.exp(z), axis=dim, keepdims=True))


def _softmax_int(x, dim, half_to_float=False):
    x = _mx(x)
    if half_to_float and x.dtype in (mx.float16, mx.bfloat16):
        x = x.astype(mx.float32)
    m = mx.max(x, axis=dim, keepdims=True)
    e = mx.exp(x - m)
    return e / mx.sum(e, axis=dim, keepdims=True)


def _safe_softmax(x, dim, dtype=None):
    x = _mx(x)
    if dtype is not None:
        x = x.astype(_mx_dtype("_safe_softmax", dtype))
    m = mx.max(x, axis=dim, keepdims=True)
    e = mx.exp(x - m)
    s = mx.sum(e, axis=dim, keepdims=True)
    return mx.where(mx.isinf(m), mx.zeros_like(e), e / s)


def _softmax_backward_data(g, out, dim, input_dtype=None):
    g, out = _mx(g), _mx(out)
    r = out * (g - mx.sum(g * out, axis=dim, keepdims=True))
    return _maybe_cast(r, "aten._softmax_backward_data", input_dtype)


def _log_softmax_backward_data(g, out, dim, input_dtype=None):
    g, out = _mx(g), _mx(out)
    r = g - mx.exp(out) * mx.sum(g, axis=dim, keepdims=True)
    return _maybe_cast(r, "aten._log_softmax_backward_data", input_dtype)


def _log_sigmoid_forward(x):
    x = _mx(x)
    return (mx.minimum(x, mx.zeros_like(x)) - mx.log1p(mx.exp(-mx.abs(x))),
            mx.exp(-mx.abs(x)))
def _avg_pool_backward(gout, self, k, s, p, ceil_mode, count_include_pad,
                       divisor_override, name):
    # aten.avg_pool{2,3}d_backward: dx[c] = sum over output windows o that
    # contain real cell c of gout[o] / divisor(o). Rebuilds the forward
    # window geometry, then scatter-adds the broadcast quotient into the
    # flat input volume.
    x = _mx(self)
    n = len(tuple(k))
    g = _mx(gout)
    if g.ndim != n + 2 and g.ndim != n + 1:
        return _raise(f"{name}: expected {n}-D spatial grad")
    s = tuple(s) if isinstance(s, (list, tuple)) else (s,) * n
    p = tuple(p) if isinstance(p, (list, tuple)) else (p,) * n
    k = tuple(k)
    if not s:
        s = k
    if not p:
        p = (0,) * n
    nb = x.ndim - n
    ins = list(x.shape[nb:])
    out = list(g.shape[nb:])
    nc = int(np.prod(x.shape[:nb]))
    coords = [np.arange(out[i])[:, None] * s[i]
              + np.arange(k[i])[None, :] - p[i] for i in range(n)]
    valid = [(c >= 0) & (c < ins[i]) for i, c in enumerate(coords)]
    # divisor per output cell — mirrors the forward's ones-pool rule:
    # count_include_pad counts cells inside the PADDED extent, else
    # inside the real extent.
    lim = ((lambda i, v: -p[i] <= v < ins[i] + p[i]) if count_include_pad
           else (lambda i, v: 0 <= v < ins[i]))
    div = np.zeros(out)
    for oidx in np.ndindex(*out):
        c = 1
        for i in range(n):
            c *= sum(1 for dd in range(k[i])
                     if lim(i, oidx[i] * s[i] + dd - p[i]))
        div[oidx] = c
    if divisor_override is not None:
        div[:] = float(divisor_override)
    real_idx = np.zeros(tuple(out) + tuple(k), np.int64)
    inb = np.ones(tuple(out) + tuple(k), bool)
    for i in range(n):
        sh = [1] * (2 * n); sh[i] = out[i]; sh[n + i] = k[i]
        real_idx += coords[i].reshape(sh) * int(np.prod(ins[i + 1:]))
        inb &= valid[i].reshape(sh)
    flat = (np.arange(nc) * int(np.prod(ins))).reshape((nc,) + (1,) * 2 * n) \
        + real_idx[None]
    divb = mx.array(div.astype(np.float32)).reshape(
        (1,) * nb + tuple(out) + (1,) * n)
    gv = g.reshape(g.shape[:nb] + tuple(out) + (1,) * n) / divb
    mask = np.broadcast_to(inb[None], flat.shape)
    vals = mx.broadcast_to(
        gv, g.shape[:nb] + tuple(out) + tuple(k)).reshape(-1)
    vals = mx.where(mx.array(mask.reshape(-1)), vals,
                    mx.zeros(vals.shape, vals.dtype))
    flat_m = mx.array(np.where(mask, flat, 0).reshape(-1))
    dx = mx.zeros((int(x.size),), dtype=g.dtype).at[flat_m].add(vals)
    return dx.reshape(x.shape)


def _max_pool_idx_backward(gout, self, indices, name):
    # aten.max_pool{2,3}d_with_indices_backward and adaptive_max_pool*d_
    # backward: scatter grad into flat per-(N,C)-plane positions named by
    # indices; positions are unique so scatter-add never collides.
    x = _mx(self)
    nsp = 3 if "3d" in name else 2
    nb = x.ndim - nsp
    hw = int(np.prod(x.shape[-nsp:]))
    nc = int(np.prod(x.shape[:nb]))
    g = _mx(gout).reshape(-1)
    idx = _mx(indices).reshape(-1)
    if idx.size % nc:
        return _raise(f"{name}: index count mismatch")
    per = idx.size // nc
    planes = mx.reshape(mx.broadcast_to(
        (mx.arange(nc) * hw).reshape(nc, 1), (nc, per)), (-1,))
    dx = mx.zeros((int(x.size),), dtype=g.dtype).at[idx + planes].add(g)
    return dx.reshape(x.shape)


def _batch_norm_backward(gout, self, weight, running_mean, running_var,
                         save_mean, save_invstd, train, eps, output_mask):
    # aten.native_batch_norm_backward -> (dx, dgamma, dbeta) under
    # output_mask; reduce over every non-channel axis.
    g, x = _mx(gout), _mx(self)
    axes = tuple(i for i in range(x.ndim) if i != 1)
    sh = [1] * x.ndim; sh[1] = x.shape[1]
    mean = (save_mean if save_mean is not None
            else (running_mean if running_mean is not None
                  else mx.mean(x, axis=axes))).reshape(sh)
    iv = (save_invstd if save_invstd is not None
          else (1.0 / mx.sqrt((running_var if running_var is not None
                               else mx.var(x, axis=axes,
                                           correction=0)) + eps))).reshape(sh)
    w = (weight if weight is not None
         else mx.ones((x.shape[1],), dtype=x.dtype)).reshape(sh)
    m = float(np.prod([x.shape[i] for i in axes]))
    xhat = (x - mean) * iv
    sg = mx.sum(g, axis=axes).reshape(sh)
    sgx = mx.sum(g * xhat, axis=axes).reshape(sh)
    # eval mode (train=False): the forward is a fixed affine, so dx has no
    # batch-statistic correction terms — just g scaled by w*iv.
    dx = (w * iv * g if not train
          else w * iv * (g - sg / m - xhat * sgx / m)) if output_mask[0] \
        else mx.zeros_like(x)
    dg = sgx.reshape(-1) if output_mask[1] \
        else mx.zeros((x.shape[1],), dtype=x.dtype)
    db = sg.reshape(-1) if output_mask[2] \
        else mx.zeros((x.shape[1],), dtype=x.dtype)
    return dx, dg, db


def _linear_backward(self, gout, weight, output_mask):
    # aten.linear_backward -> (dinput, dweight, dbias), each gated by
    # output_mask; contracts over all leading dims of self/grad.
    x, g, w = _mx(self), _mx(gout), _mx(weight)
    n_vec = int(np.prod(g.shape[:-1])) if g.ndim > 1 else 1
    g2 = g.reshape(n_vec, g.shape[-1])
    x2 = x.reshape(n_vec, x.shape[-1])
    din = (g2 @ w).reshape(g.shape[:-1] + (w.shape[-1],)) \
        if output_mask[0] else mx.zeros_like(x)
    dw = (g2.T @ x2).reshape(w.shape) if output_mask[1] \
        else mx.zeros_like(w)
    db = mx.sum(g2, axis=0) if output_mask[2] \
        else mx.zeros((w.shape[0],), dtype=g.dtype)
    return din, dw, db


def _log_sigmoid_backward(gout, self, buffer):
    # aten stores exp(-|x|) in the forward's buffer; 1-sigmoid(x) is
    # buffer/(1+buffer) for x >= 0 and 1/(1+buffer) for x < 0.
    g, x, b = _mx(gout), _mx(self), _mx(buffer)
    return g * mx.where(x >= 0, b / (1 + b), 1 / (1 + b))


def _logit_backward(gout, self, eps=None):
    # logit'(x) = 1/(x(1-x)); with eps clamping the forward is constant
    # outside [eps, 1-eps] so the derivative there is 0.
    g, x = _mx(gout), _mx(self)
    d = x * (1 - x)
    if eps is not None:
        e = float(eps)
        return g * mx.where((x >= e) & (x <= 1 - e), 1.0 / d,
                            mx.zeros_like(d))
    return g / d


def _threshold_backward(gout, self, threshold):
    return _mx(gout) * (_mx(self) > float(threshold))


def _glu_backward(gout, self, dim=-1):
    x, g = _mx(self), _mx(gout)
    d = dim if dim >= 0 else dim + x.ndim
    if x.shape[d] % 2:
        return _raise("glu dim parity")
    half = x.shape[d] // 2
    a = mx.take(x, mx.arange(half), axis=d)
    b = mx.take(x, mx.arange(half, 2 * half), axis=d)
    sig = mx.sigmoid(b)
    ga = g * sig
    gb = g * a * sig * (1 - sig)
    return mx.concatenate([ga, gb], axis=d)


def _scatter_dst(sizes, terms):
    # Broadcast flat-destination index grid over `shp` = [len(t) for each
    # term list]; term k contributes its vector at axis k * stride_k.
    di = mx.zeros([len(t[0]) for t in terms], mx.int64)
    for k, (v, st) in enumerate(terms):
        di = di + mx.reshape(
            v, [1] * k + [len(v)] + [1] * (len(terms) - k - 1)) * st
    return di


def _diagonal_backward(gout, input_sizes, offset, dim1, dim2):
    # zeros(input_sizes) with gout written onto the same diagonal the
    # forward sliced out (other dims keep their position; the diagonal
    # index runs over min(n1 - max(0,-offset), n2 - max(0,offset))).
    g = _mx(gout)
    sizes = [int(s) for s in input_sizes]
    nd = len(sizes)
    dim1 %= nd; dim2 %= nd
    n1, n2 = sizes[dim1], sizes[dim2]
    i0, j0 = max(0, -offset), max(0, offset)
    ln = min(n1 - i0, n2 - j0)
    other = [i for i in range(nd) if i not in (dim1, dim2)]
    strides = [1] * nd
    for i in range(nd - 2, -1, -1):
        strides[i] = strides[i + 1] * sizes[i + 1]
    terms = [(mx.arange(sizes[ax], dtype=mx.int64), strides[ax])
             for ax in other]
    terms.append((mx.arange(ln, dtype=mx.int64),
                  strides[dim1] + strides[dim2]))
    di = _scatter_dst(sizes, terms) + i0 * strides[dim1] + j0 * strides[dim2]
    out = mx.zeros(int(np.prod(sizes)) if sizes else 1, g.dtype)
    return out.at[di.reshape(-1)].add(g.reshape(-1)).reshape(sizes)


def _masked_scatter_backward(gout, mask, sizes):
    # aten fills the first count_true flat slots of the result with the
    # grad at the mask-true flat positions (order = flat mask order).
    # cumsum gives each true slot its compacted position; masked slots
    # dump into one junk lane that is sliced off.
    g0 = _mx(gout)
    g = g0.reshape(-1)
    n = g.shape[0]
    m = mx.broadcast_to(_mx(mask), g0.shape).reshape(-1)
    pos = mx.cumsum(m.astype(mx.int64)) - 1
    dst = mx.where(m, pos, mx.full((n,), n, mx.int64))
    scratch = mx.zeros(n + 1, g.dtype).at[dst].add(g)
    return scratch[:int(np.prod(sizes))].reshape(sizes)


def _unfold_backward(gin, input_sizes, dim, size, step):
    # aten.unfold_backward: scatter-add each step-window of grad_in back
    # into the unfolded dimension. grad_in layout is the aten.unfold view:
    # dims with dim->n_windows in place, size appended last.
    g = _mx(gin)
    sizes = [int(s) for s in input_sizes]
    d = dim if dim >= 0 else dim + len(sizes)
    nw = g.shape[d]
    strides = [1] * len(sizes)
    for i in range(len(sizes) - 2, -1, -1):
        strides[i] = strides[i + 1] * sizes[i + 1]
    terms = []
    for ax in range(len(sizes)):
        if ax == d:
            terms.append((mx.arange(nw, dtype=mx.int64) * step,
                          strides[d]))
        else:
            terms.append((mx.arange(sizes[ax], dtype=mx.int64),
                          strides[ax]))
    terms.append((mx.arange(size, dtype=mx.int64), strides[d]))
    di = _scatter_dst(sizes, terms)
    out = mx.zeros(int(np.prod(sizes)), g.dtype)
    return out.at[di.reshape(-1)].add(g.reshape(-1)).reshape(sizes)


def _upsample_nearest2d_backward(gout, output_size, input_size, scales_h=None,
                                 scales_w=None):
    # aten.upsample_nearest2d_backward: each output cell maps to input
    # floor(o * in/out); scatter-add.
    g = _mx(gout)
    n, c, ih, iw = [int(v) for v in input_size]
    if output_size:
        oh, ow = [int(v) for v in output_size]
    else:
        oh = int(np.floor(ih * float(scales_h)))
        ow = int(np.floor(iw * float(scales_w)))
    hi = mx.minimum((mx.arange(oh, dtype=mx.float32)
                     * (1.0 / float(scales_h))).astype(mx.int64), ih - 1) \
        if scales_h is not None else mx.minimum(
            mx.arange(oh, dtype=mx.int64) * ih // oh, ih - 1)
    wi = mx.minimum((mx.arange(ow, dtype=mx.float32)
                     * (1.0 / float(scales_w))).astype(mx.int64), iw - 1) \
        if scales_w is not None else mx.minimum(
            mx.arange(ow, dtype=mx.int64) * iw // ow, iw - 1)
    cell = (hi[:, None] * iw + wi[None, :]).reshape(1, 1, oh, ow)
    dst = (mx.arange(n * c, dtype=mx.int64) * (ih * iw)).reshape(
        n, c, 1, 1) + mx.broadcast_to(cell, (n, c, oh, ow))
    out = mx.zeros(n * c * ih * iw, g.dtype)
    return out.at[dst.reshape(-1)].add(g.reshape(-1)).reshape(n, c, ih, iw)


def _rrelu_with_noise_backward(gout, self, noise, lower, upper, training,
                               self_is_result):
    # Training mode is grad*noise outright — the forward wrote the
    # sampled slopes (1 at positive positions) into noise. Eval mode has
    # no noise: the slope is the (lower+upper)/2 mean for x < 0.
    g = _mx(gout)
    if training:
        return g * _mx(noise)
    slope = (float(lower) + float(upper)) / 2
    return g * mx.where(_mx(self) >= 0, mx.ones((), g.dtype),
                        mx.full((), slope, g.dtype))


def _native_dropout(a, p=0.5, train=None):
    x = _mx(a)
    tr = True if train is None else bool(train)
    if not tr or float(p) == 0.0:
        return x, mx.ones(x.shape, dtype=mx.bool_)
    if float(p) == 1.0:
        # aten fast path: nothing kept — zeros output, all-false mask.
        return mx.zeros_like(x), mx.zeros(x.shape, dtype=mx.bool_)
    keep = 1.0 - float(p)
    mask = mx.random.uniform(shape=x.shape) < keep
    return x * mask.astype(x.dtype) / keep, mask


def _alpha_dropout(a, p=0.5, train=False):
    x = _mx(a)
    if not train or float(p) == 0.0:
        return x
    alpha_p = -1.7580993408473766
    aa = ((alpha_p * alpha_p * float(p) + 1.0) * (1.0 - float(p))) ** -0.5
    b = -aa * alpha_p * float(p)
    mask = (mx.random.uniform(shape=x.shape) < 1.0 - float(p)).astype(
        x.dtype)
    return aa * (x * mask + alpha_p * (1 - mask)) + b


def _convolution(a, w, b=None, stride=None, padding=None, dilation=None,
                 transposed=False, output_padding=None, groups=1):
    nd = _mx(a).ndim - 2
    if nd < 1 or nd > 3:
        return _raise("aten.convolution rank")
    return _conv_nd(a, w, b, stride or 1, padding or 0, dilation or 1,
                    groups, nd, transposed, output_padding or 0)
# ---------------------------------------------------------------------------
# PT-AL-aq: pool/gather remainder — adaptive-avg backwards, cdist/pdist
# backwards, weight_norm, affine_grid_generator, embedding_bag forwards
# ---------------------------------------------------------------------------

def _adaptive_windows(ins, outs):
    return [(int(math.floor(k * ins / outs)),
             int(math.ceil((k + 1) * ins / outs))) for k in range(outs)]


def _adaptive_avg_pool2d_backward(g, x):
    g, x = _mx(g), _mx(x)
    H, W = x.shape[-2], x.shape[-1]
    OH, OW = g.shape[-2], g.shape[-1]
    out = mx.zeros(x.shape, dtype=g.dtype)
    for i, (r0, r1) in enumerate(_adaptive_windows(H, OH)):
        for j, (c0, c1) in enumerate(_adaptive_windows(W, OW)):
            share = g[..., i, j] / ((r1 - r0) * (c1 - c0))
            out = out.at[..., r0:r1, c0:c1].add(
                mx.broadcast_to(share[..., None, None],
                                share.shape + (r1 - r0, c1 - c0)))
    return out


def _adaptive_avg_pool3d_backward(g, x):
    g, x = _mx(g), _mx(x)
    D, H, W = x.shape[-3], x.shape[-2], x.shape[-1]
    OD, OH, OW = g.shape[-3], g.shape[-2], g.shape[-1]
    out = mx.zeros(x.shape, dtype=g.dtype)
    for k, (d0, d1) in enumerate(_adaptive_windows(D, OD)):
        for i, (r0, r1) in enumerate(_adaptive_windows(H, OH)):
            for j, (c0, c1) in enumerate(_adaptive_windows(W, OW)):
                share = g[..., k, i, j] / ((d1 - d0) * (r1 - r0) * (c1 - c0))
                out = out.at[..., d0:d1, r0:r1, c0:c1].add(
                    mx.broadcast_to(share[..., None, None, None],
                                    share.shape + (d1 - d0, r1 - r0,
                                                   c1 - c0)))
    return out


def _cdist_backward(g, x1, x2, p, cdist=None):
    g, x1, x2 = _mx(g), _mx(x1), _mx(x2)
    d = x1[..., :, None, :] - x2[..., None, :, :]   # (..., P, M, D)
    p = float(p)
    if p == 1.0:
        coef = mx.sign(d)
    elif p == 0.0:
        coef = mx.zeros_like(d)
    elif p == float("inf"):
        dist = mx.max(mx.abs(d), axis=-1)
        coef = mx.sign(d) * (mx.abs(d) == dist[..., None])
    else:
        dist = mx.sqrt(mx.sum(mx.square(d), axis=-1)) if p == 2.0 \
            else mx.power(mx.sum(mx.power(mx.abs(d), p), axis=-1), 1.0 / p)
        dist = mx.maximum(dist, mx.array(1e-8, dist.dtype))
        if p == 2.0:
            coef = d / dist[..., None]
        else:
            coef = (mx.power(mx.abs(d), p - 1) * mx.sign(d)
                    / mx.power(dist, p - 1)[..., None])
    return mx.sum(g[..., None] * coef, axis=-2)


def _pdist_backward(g, x, p, pdist=None):
    g, x = _mx(g), _mx(x)
    n = x.shape[0]
    iu = mx.triu_indices(n, 1) if hasattr(mx, 'triu_indices') else None
    if iu is None:
        ii, jj = np.triu_indices(n, 1)
        iu = (mx.array(ii), mx.array(jj))
    i, j = iu
    d = x[i] - x[j]
    if float(p) == 1.0:
        coef = mx.sign(d)
    elif float(p) == 0.0:
        coef = mx.zeros_like(d)
    elif float(p) == float("inf"):
        dist = mx.max(mx.abs(d), axis=-1)
        coef = mx.sign(d) * (mx.abs(d) == dist[:, None])
    else:
        dist = mx.sqrt(mx.sum(mx.square(d), axis=-1)) if float(p) == 2.0 \
            else mx.power(mx.sum(mx.power(mx.abs(d), p), axis=-1), 1.0 / p)
        dist = mx.maximum(dist, mx.array(1e-8, dist.dtype))
        if float(p) == 2.0:
            coef = d / dist[:, None]
        else:
            coef = (mx.power(mx.abs(d), p - 1) * mx.sign(d)
                    / mx.power(dist, p - 1)[:, None])
    step = g[:, None] * coef
    out = mx.zeros(x.shape, dtype=x.dtype)
    out = out.at[i].add(step)
    out = out.at[j].add(-step)
    return out


def _wn_axes(ndim, dim):
    dim = dim % ndim
    return tuple(i for i in range(ndim) if i != dim)


def _wn_expand(a, ndim, dim):
    dim = dim % ndim
    return a.reshape([a.shape[0] if i == dim else 1 for i in range(ndim)])


def _weight_norm_interface(v, g, dim=0):
    v, g = _mx(v), _mx(g)
    # aten's fused kernel only runs first or last dim; elsewhere it raises
    if dim not in (0, v.ndim - 1):
        raise NotImplementedError("_weight_norm_interface dim")
    n = mx.sqrt(mx.sum(mx.square(v), axis=_wn_axes(v.ndim, dim)))
    return (_wn_expand(g, v.ndim, dim) * v
            / _wn_expand(n, v.ndim, dim)), n


def _weight_norm_interface_backward(gw, v, g, norms, dim):
    gw, v, g, n = _mx(gw), _mx(v), _mx(g), _mx(norms)
    if dim not in (0, v.ndim - 1):
        raise NotImplementedError("_weight_norm_interface_backward dim")
    axes = _wn_axes(v.ndim, dim)
    ge, ne = _wn_expand(g, v.ndim, dim), _wn_expand(n, v.ndim, dim)
    # w = g*v/n, d_v = g/n * (gw - v * <gw, v>/n^2), d_g = <gw, v>/n
    grad_v = ge / ne * (gw - v * mx.sum(gw * v, axis=axes, keepdims=True)
                        / (ne * ne))
    grad_g = mx.sum(gw * v, axis=axes) / n
    return grad_v, grad_g


def _affine_grid_generator(theta, size, align_corners=False):
    theta = _mx(theta)
    N = theta.shape[0]
    H, W = int(size[-2]), int(size[-1])
    if align_corners:
        # a size-1 axis degenerates to 0.0 (aten emits 0, not -1).
        ys = mx.zeros(H, mx.float32) if H == 1 else (
            mx.arange(H, dtype=mx.float32) / (H - 1)) * 2 - 1
        xs = mx.zeros(W, mx.float32) if W == 1 else (
            mx.arange(W, dtype=mx.float32) / (W - 1)) * 2 - 1
    else:
        ys = (mx.arange(H, dtype=mx.float32) * 2 + 1) / H - 1
        xs = (mx.arange(W, dtype=mx.float32) * 2 + 1) / W - 1
    gy, gx = mx.meshgrid(ys, xs, indexing="ij")
    base = mx.stack([gx, gy, mx.ones_like(gx)], axis=-1)  # (H,W,3)
    out = mx.matmul(base.reshape(-1, 3),
                    theta[:, :, :3].transpose(0, 2, 1).astype(base.dtype))
    return out.reshape(N, H, W, 2)


def _embedding_bag_fwd(weight, indices, offsets, scale_grad_by_freq=False,
                       mode=0, sparse=False, per_sample_weights=None,
                       include_last_offset=False, padding_idx=-1):
    w, idx, off = _mx(weight), _mx(indices), _mx(offsets)
    mode = int(mode)
    # aten: per_sample_weights only supported with mode='sum'
    if per_sample_weights is not None and mode != 0:
        raise NotImplementedError("_embedding_bag per_sample_weights mode")
    nb = off.shape[0] - 1 if include_last_offset else off.shape[0]
    if padding_idx is None:
        padding_idx = -1
    psw = None if per_sample_weights is None else _mx(per_sample_weights)
    npos = idx.shape[0]
    # bag of each flat index position: for include_last_offset the bags
    # are off[b]..off[b+1]; otherwise bag b starts at off[b] and runs to
    # the next offset (or the end). Positions outside every bag and the
    # padding_idx slot scatter into a junk lane that is sliced off.
    if include_last_offset:
        o2b = mx.searchsorted(off[1:], mx.arange(npos, dtype=off.dtype),
                              side="right")
    else:
        o2b = mx.searchsorted(off, mx.arange(npos, dtype=off.dtype),
                              side="right") - 1
    o2b = o2b.astype(mx.int64)
    inbag = (o2b >= 0) & (o2b < nb)
    kept = inbag & (idx != int(padding_idx))
    rows = mx.take(w, idx, axis=0)
    if psw is not None:
        rows = rows * psw[:, None]
    if mode == 0:
        # sum includes padding positions as zeroed rows (mask them to
        # zero but keep them in-bag, matching the old loop's where()).
        rows = mx.where(kept[:, None], rows, mx.zeros_like(rows))
        dst = mx.where(inbag, o2b, mx.full((npos,), nb, mx.int64))
        out = mx.zeros((nb + 1, w.shape[1]), dtype=rows.dtype).at[
            dst].add(rows)[:nb]
        o2b_aux = mx.zeros((0,), dtype=mx.int32)
        bsz = mx.zeros((nb,), dtype=mx.int32)
        midx = mx.zeros((nb,), dtype=mx.int32)
        return out, o2b_aux, bsz, midx
    dst = mx.where(kept, o2b, mx.full((npos,), nb, mx.int64))
    cnt = mx.zeros((nb + 1,), dtype=mx.int64).at[dst].add(
        mx.ones((npos,), dtype=mx.int64))[:nb]
    # aten aux: offset2bag lists every covered position (padding too),
    # bag_size counts kept positions.
    o2b_aux = mx.where(inbag, o2b, mx.zeros_like(o2b)).astype(mx.int32)
    bsz = cnt.astype(mx.int32)
    if mode == 1:
        sums = mx.zeros((nb + 1, w.shape[1]), dtype=rows.dtype).at[
            dst].add(rows)[:nb]
        out = sums / mx.maximum(
            cnt.astype(sums.dtype)[:, None], mx.ones((nb, 1), sums.dtype))
        return out, o2b_aux, bsz, bsz
    # mode == 2 (max): scatter-max for the values, then scatter-min of
    # the weight-row index among positions equal to the max (first tie).
    maxv = mx.full((nb + 1, w.shape[1]), float("-inf"),
                   dtype=rows.dtype).at[dst].maximum(rows)
    vals = maxv[:nb]
    empty = cnt == 0
    vals = mx.where(empty[:, None], mx.zeros_like(vals), vals)
    ismax = (rows == mx.take(maxv, mx.clip(dst, 0, nb), axis=0)) & kept[:, None]
    BIG = npos + 1
    cand = mx.where(ismax, mx.broadcast_to(
        mx.arange(npos, dtype=mx.int64)[:, None], rows.shape),
        mx.full(rows.shape, BIG, mx.int64))
    cols = mx.broadcast_to(
        mx.arange(w.shape[1], dtype=mx.int64)[None, :], rows.shape)
    mi = mx.full((nb + 1, w.shape[1]), BIG, dtype=mx.int64).at[
        (dst[:, None], cols)].minimum(cand)[:nb]
    midx = mx.where(empty[:, None] | (mi == BIG),
                    mx.zeros_like(mi), idx[mx.clip(mi, 0, npos - 1)])
    return vals, o2b_aux, bsz, midx.astype(mx.int32)

# ---------------------------------------------------------------------------
# PT-AL-ar: internal aliases, metadata, asserts and internal compute spellings
# ---------------------------------------------------------------------------

def _contig_strides(shape):
    out = [0] * len(shape)
    acc = 1
    for i in range(len(shape) - 1, -1, -1):
        out[i] = acc
        acc *= shape[i]
    return out


def _sym_constrain(size, min=None, max=None):
    v = int(size)
    if (min is not None and v < min) or (max is not None and v > max):
        raise AssertionError(
            f"Invalid value range for {v} between [{min}, {max}].")


def _func_sym_constrain(size, min, max, dep_token):
    _sym_constrain(size, min, max)
    return dep_token


def _assert_scalar(self, assert_msg):
    if not self:
        raise AssertionError(assert_msg)
    return None


def _assert_tensor_metadata(a, size=None, stride=None, dtype=None, *,
                            device=None, layout=None):
    a = _mx(a)
    if size is not None and list(a.shape) != list(size):
        raise AssertionError(
            f"Tensor sizes mismatch! Expected: {list(size)}, Got: {list(a.shape)}")
    if stride is not None and _contig_strides(a.shape) != list(stride):
        raise AssertionError(
            f"Tensor strides mismatch! Expected: {list(stride)}, "
            f"Got: {_contig_strides(a.shape)}")
    if dtype is not None:
        dt = _mx_dtype("_assert_tensor_metadata", dtype)
        if a.dtype != dt:
            raise AssertionError(
                f"Tensor dtype mismatch! Expected: {dt}, Got: {a.dtype}")
    return None


def _assert_async(a):
    if not bool(np.asarray(_mx(a), dtype=bool).all()):
        raise RuntimeError("Assertion `_assert_async` failed!")
    return None


def _functional_assert_async(a, assert_msg, dep_token):
    if not bool(np.asarray(_mx(a), dtype=bool).all()):
        raise RuntimeError(assert_msg)
    return dep_token


def _local_scalar_dense(a):
    a = _mx(a)
    if a.size != 1:
        return _raise("aten._local_scalar_dense: single-element tensor expected")
    return a.item()


def _unsafe_masked_index(a, mask, indices, fill):
    # out[p] = a[i0[p], i1[p], ...] where mask[p], else fill — index tensors
    # broadcast together per aten advanced-indexing rules.
    a = _mx(a)
    m = _mx(mask)
    key = tuple(slice(None) if i is None else _mx(i) for i in indices)
    g = a[key]
    return mx.where(m, g, mx.array(fill, dtype=g.dtype))


def _unsafe_masked_index_put_accumulate(a, mask, indices, values):
    # scatter-add values into a[key] at masked positions only.
    a = _mx(a)
    m = _mx(mask)
    key = tuple(slice(None) if i is None else _mx(i) for i in indices)
    v = _mx(values)
    add = mx.where(m, v, mx.zeros_like(v))
    return a.at[key].add(add)


def _lu_factor_safe(A):
    # aten's LU aux is LAPACK getrf: combined L+U plus 1-based pivot
    # rows, and a singular A still gets its factorization (zero pivot
    # recorded in place). The backend's lu_factor refuses the zero
    # pivot outright, so on a refusal replay getrf on the host with the
    # same layout.
    try:
        lu, piv = mx.linalg.lu_factor(A)
        mx.eval(lu, piv)
        return lu, piv.astype(mx.int32) + 1
    except Exception:
        pass
    a = np.asarray(A, dtype=np.float64)
    batch = a.shape[:-2]
    m_, n_ = a.shape[-2:]
    k = min(m_, n_)
    lu = a.copy()
    piv = np.empty(batch + (k,), dtype=np.int64)
    for idx in (np.ndindex(*batch) if batch else [()]):
        L = lu[idx]
        for i in range(k):
            j = i + int(np.argmax(np.abs(L[i:, i])))
            piv[idx][i] = j + 1
            if j != i:
                L[[i, j]] = L[[j, i]]
            if L[i, i] != 0:
                L[i + 1:, i] /= L[i, i]
                L[i + 1:, i + 1:] -= np.outer(L[i + 1:, i], L[i, i + 1:])
    return (mx.array(lu).astype(A.dtype),
            mx.array(piv).astype(mx.int32))


def _lu_diag_info(lu, piv):
    # det/slogdet and the solve_ex info word all read the same getrf
    # output: |det| = prod|U|, sign flips once per real row swap, and
    # info is the 1-based index of the first exact-zero pivot (0 when
    # none, matching aten).
    diag = mx.diagonal(lu, axis1=-2, axis2=-1)
    k = diag.shape[-1]
    piv0 = piv.astype(mx.int32) - 1
    swaps = mx.sum((piv0 != mx.arange(k, dtype=mx.int32)).astype(
        mx.int32), axis=-1)
    parity = 1 - 2 * (swaps % 2).astype(lu.dtype)
    zeroed = diag == 0
    first = mx.argmax(zeroed.astype(mx.int32), axis=-1) + 1
    info = mx.where(mx.any(zeroed, axis=-1), first,
                    mx.zeros_like(first)).astype(mx.int32)
    return diag, parity, info


def _linalg_det(A):
    A = _mx(A)
    # aten's aux LU/pivots factor A^T (LAPACK column-major view) and the
    # pivots are 1-based LAPACK indices; mx's are 0-based. det comes off
    # the LU diagonal so a singular A returns 0 instead of raising.
    lu, piv = _lu_factor_safe(mx.swapaxes(A, -2, -1))
    diag, parity, _ = _lu_diag_info(lu, piv)
    return mx.prod(diag, axis=-1) * parity, lu, piv


def _linalg_eigh(A, UPLO="L", compute_v=True):
    A = _mx(A)
    if compute_v:
        w, v = mx.linalg.eigh(A, UPLO=UPLO)
        return w, v
    w = mx.linalg.eigvalsh(A, UPLO=UPLO)
    return w, mx.zeros(A.shape[:-1] + (0,), dtype=A.dtype)


def _linalg_eigvals(a):
    return mx.linalg.eigvals(_mx(a))


def _linalg_slogdet(A):
    A = _mx(A)
    # Same singular-tolerant LU as det: sign/logabs read the diagonal
    # (a zero pivot gives (0, -inf) like aten instead of a refusal).
    lu, piv = _lu_factor_safe(mx.swapaxes(A, -2, -1))
    diag, parity, _ = _lu_diag_info(lu, piv)
    sign = mx.prod(mx.sign(diag), axis=-1) * parity
    logabs = mx.sum(mx.log(mx.abs(diag)), axis=-1)
    return sign.astype(A.dtype), logabs.astype(A.dtype), lu, piv


def _host_lu_solve(A, B):
    # Last-resort x = A^{-1} B through a host getrf; a singular U still
    # produces LAPACK's inf/nan rows instead of raising.
    a = np.asarray(A, dtype=np.float64)
    b = np.asarray(B, dtype=np.float64)
    batch = a.shape[:-2]
    m_, n_ = a.shape[-2:]
    k = min(m_, n_)
    with np.errstate(all="ignore"):
        for idx in (np.ndindex(*batch) if batch else [()]):
            L = a[idx].copy()
            pv = np.empty(k, dtype=np.int64)
            for i in range(k):
                j = i + int(np.argmax(np.abs(L[i:, i])))
                pv[i] = j
                if j != i:
                    L[[i, j]] = L[[j, i]]
                if L[i, i] != 0:
                    L[i + 1:, i] /= L[i, i]
                    L[i + 1:, i + 1:] -= np.outer(L[i + 1:, i],
                                                  L[i, i + 1:])
            x = b[idx].copy()
            for i in range(k):
                if pv[i] != i:
                    x[[i, pv[i]]] = x[[pv[i], i]]
            for i in range(k):
                x[i + 1:] -= L[i + 1:, i, None] * x[i] \
                    if x.ndim == 2 else L[i + 1:, i] * x[i]
            for i in range(k - 1, -1, -1):
                x[i] /= L[i, i]
                x[:i] -= L[:i, i, None] * x[i] \
                    if x.ndim == 2 else L[:i, i] * x[i]
            b[idx] = x
    return mx.array(b).astype(B.dtype)


def _linalg_solve_ex(A, B, left=True, check_errors=False):
    A, B = _mx(A), _mx(B)
    # solve_ex's aux LU/pivots factor A row-major (LAPACK 1-based pivots)
    lu, piv = _lu_factor_safe(A)
    _, _, info = _lu_diag_info(lu, piv)
    lhs, rhs = (A, B) if left else (
        mx.swapaxes(A, -2, -1), mx.swapaxes(B, -2, -1))
    try:
        res = mx.linalg.solve(lhs, rhs)
        mx.eval(res)
    except Exception:
        res = _host_lu_solve(lhs, rhs)
    if not left:
        res = mx.swapaxes(res, -2, -1)
    return res, lu, piv, info


def _linalg_svd_internal(A, full_matrices=False, compute_uv=True,
                         driver=None):
    A = _mx(A)
    U, S, Vh = mx.linalg.svd(A)
    if not compute_uv:
        return mx.zeros((0,) * 2, dtype=A.dtype), S, \
            mx.zeros((0,) * 2, dtype=A.dtype)
    if not full_matrices:
        # mx always returns full factors; aten slices to k = min(m, n)
        k = min(A.shape[-2], A.shape[-1])
        return U[..., :, :k], S, Vh[..., :k, :]
    return U, S, Vh


_FFT_NORM = {0: "backward", 1: "ortho", 2: "forward"}


def _fft_c2c(a, dim, normalization, forward):
    a = _mx(a)
    norm = _FFT_NORM[int(normalization)]
    if not forward:
        # aten by_n on the inverse is mx's default backward normalization
        norm = {0: "forward", 1: "ortho", 2: "backward"}[int(normalization)]
        return mx.fft.ifftn(a, axes=list(dim), norm=norm)
    return mx.fft.fftn(a, axes=list(dim), norm=norm)


def _fft_c2r(a, dim, normalization, last_dim_size):
    a = _mx(a)
    norm = {0: "forward", 1: "ortho", 2: "backward"}[int(normalization)]
    s = [a.shape[d] for d in dim]
    s[-1] = int(last_dim_size)
    return mx.fft.irfftn(a, s=s, axes=list(dim), norm=norm)


def _fft_r2c(a, dim, normalization, onesided):
    a = _mx(a)
    norm = _FFT_NORM[int(normalization)]
    if onesided:
        return mx.fft.rfftn(a, axes=list(dim), norm=norm)
    return mx.fft.fftn(a.astype(mx.complex64), axes=list(dim), norm=norm)


def _addmm_activation(s, m1, m2, beta=1, alpha=1, use_gelu=False):
    r = _mx(s) * float(beta) + mx.matmul(_mx(m1), _mx(m2)) * float(alpha)
    if use_gelu:
        return 0.5 * r * (1.0 + mx.erf(r / math.sqrt(2.0)))
    return mx.maximum(r, mx.array(0, r.dtype))


def _prelu_kernel(x, w):
    x, w = _mx(x), _mx(w)
    return mx.where(x > 0, x, w * x)


def _prelu_kernel_backward(g, x, w):
    # aten returns dw unreduced at input shape — the caller collapses the
    # broadcast dims itself.
    g, x, w = _mx(g), _mx(x), _mx(w)
    dx = mx.where(x > 0, g, w * g)
    return dx, mx.where(x <= 0, g * x, mx.zeros_like(g))


def _int_mm(a, b):
    # aten requires int8 inputs and accumulates in integer arithmetic.
    # float32 keeps every int8 product and every partial sum exact while
    # the block stays under 2^24 (1024 * 127^2 < 2^24), so accumulate
    # 1024-column blocks in int32.
    a = _mx(a).astype(mx.float32)
    b = _mx(b).astype(mx.float32)
    out = None
    for i in range(0, a.shape[-1], 1024):
        blk = mx.matmul(a[..., i:i + 1024], b[..., i:i + 1024, :])
        blk = blk.astype(mx.int32)
        out = blk if out is None else out + blk
    return out


def _foreach_mm(As, Bs):
    return [mx.matmul(_mx(a), _mx(b)) for a, b in zip(As, Bs)]


def _fused_rms_norm(x, normalized_shape, weight=None, eps=None):
    x = _mx(x)
    nd = len(normalized_shape)
    if list(x.shape[-nd:]) != list(normalized_shape):
        return _raise("aten._fused_rms_norm: normalized_shape mismatch")
    e = 1e-6 if eps is None else float(eps)
    axs = tuple(range(x.ndim - nd, x.ndim))
    rstd = mx.rsqrt(mx.mean(x * x, axis=axs, keepdims=True) + e)
    y = x * rstd
    if weight is not None:
        y = y * _mx(weight)
    return y, rstd


def _fused_rms_norm_backward(g, x, normalized_shape, rstd, weight,
                             output_mask):
    g, x, rstd = _mx(g), _mx(x), _mx(rstd)
    nd = len(normalized_shape)
    axs = tuple(range(x.ndim - nd, x.ndim))
    w = mx.ones(tuple(normalized_shape), dtype=x.dtype) \
        if weight is None else _mx(weight)
    t = g * w
    dx = rstd * t - x * mx.mean(t * x, axis=axs, keepdims=True) * rstd ** 3
    baxs = tuple(range(x.ndim - nd))
    dw = (g * x * rstd).sum(axis=baxs) if baxs else g * x * rstd
    if not output_mask[0]:
        dx = mx.zeros_like(x)
    if not output_mask[1]:
        dw = mx.zeros_like(dw)
    return dx, dw


def _standard_gamma(a, generator=None):
    # Marsaglia-Tsang: alpha >= 1 via squeeze rejection; alpha < 1 via the
    # gamma(a+1)*u^(1/a) power boost.
    al = _mx(a).astype(mx.float32)
    if not bool(np.asarray(al > 0).all()):
        return _raise("aten._standard_gamma: alpha must be > 0")

    def _ge1(x):
        d = x - 1.0 / 3.0
        c = mx.rsqrt(9.0 * d)
        out = mx.zeros_like(x)
        pending = mx.ones(x.shape, dtype=getattr(mx, "bool_", mx.uint8))
        for _ in range(64):
            z = mx.random.normal(x.shape)
            v = (1 + c * z) ** 3
            v = mx.where(v <= 0, mx.array(1e-30, x.dtype), v)
            u = mx.random.uniform(shape=x.shape) + 1e-30
            ok = (mx.log(u) < 0.5 * z * z + d - d * v + d * mx.log(v))
            out = mx.where(pending & ok, d * v, out)
            pending = pending & ~ok
            if not bool(np.asarray(pending).any()):
                break
        return out

    base = _ge1(mx.where(al < 1.0, al + 1.0, al))
    boost = mx.random.uniform(shape=al.shape) + 1e-30
    return mx.where(al < 1.0, base * boost ** (1.0 / al), base)


def _histogramdd_bin_edges(a, bins, range=None, weight=None, density=False,
                           _range=range):
    a = _mx(a)
    nd = a.shape[-1]
    edges = []
    for d in _range(nd):
        if range is not None:
            lo, hi = float(range[2 * d]), float(range[2 * d + 1])
        else:
            col = a[..., d]
            mn, mv = float(mx.min(col)), float(mx.max(col))
            if mn == mv:
                mn, mv = mn - 0.5, mv + 0.5
            lo, hi = mn, mv
        edges.append(mx.array(
            np.linspace(lo, hi, int(bins[d]) + 1), dtype=a.dtype))
    return edges


def _histogramdd_cts(a, edges, weight=None, density=False):
    a = _mx(a)
    nd = len(edges)
    nbins = [len(e) - 1 for e in edges]
    idxs = []
    for d in range(nd):
        e = _mx(edges[d])
        v = a[..., d]
        # torch drops out-of-range samples: digitize against the inner
        # edges on-device, then mask.
        bi = mx.clip(mx.searchsorted(e[1:-1], v, side="right"), 0,
                     nbins[d] - 1)
        inr = (v >= e[0]) & (v <= e[-1])
        idxs.append((bi.astype(mx.int64), inr))
    flat = mx.zeros(idxs[0][0].shape, dtype=mx.int64)
    keep = mx.ones(idxs[0][0].shape, dtype=getattr(mx, "bool_", mx.uint8))
    for d, (bi, inr) in enumerate(idxs):
        flat = flat * nbins[d] + bi
        keep = keep & inr
    total = nbins[0]
    for n in nbins[1:]:
        total *= n
    vals = _mx(weight) if weight is not None \
        else mx.ones(flat.shape, dtype=mx.float32)
    h = mx.zeros((total,), dtype=mx.float32).at[flat.reshape(-1)].add(
        mx.where(keep.reshape(-1), vals.reshape(-1), mx.array(0, mx.float32)))
    h = h.reshape(nbins)
    if density:
        widths = [np.diff(np.asarray(e, dtype=np.float64)) for e in edges]
        vol = widths[0]
        for wd in widths[1:]:
            vol = np.multiply.outer(vol, wd)
        den = mx.sum(h) * mx.array(vol.astype(np.float32))
        h = mx.where(den > 0,
                     h / mx.where(den > 0, den, mx.ones_like(den)),
                     mx.zeros_like(h))
    return h


def _histogramdd_from_bin_cts(a, bins, range=None, weight=None, density=False):
    edges = _histogramdd_bin_edges(a, bins, range=range)
    return _histogramdd_cts(a, edges, weight=weight, density=density)


def _histogramdd_from_bin_tensors(a, bins, weight=None, density=False):
    return _histogramdd_cts(a, [ _mx(b) for b in bins ],
                            weight=weight, density=density)


def _segment_reduce_backward(g, output, data, reduce, lengths=None,
                             offsets=None, axis=0, initial=None):
    g, output, data = _mx(g), _mx(output), _mx(data)
    axis = axis % data.ndim
    n = data.shape[axis]
    if lengths is not None:
        ln = np.asarray(_mx(lengths), dtype=np.int64)
        seg = np.repeat(np.arange(len(ln)), ln)
    else:
        off = np.asarray(_mx(offsets), dtype=np.int64)
        seg = np.zeros(n, dtype=np.int64)
        for s in range(len(off) - 1):
            seg[off[s]:off[s + 1]] = s
    seg = mx.array(seg)
    nseg = (len(ln) if lengths is not None else len(off) - 1)
    shape_g = list(g.shape)
    gseg = mx.take(g, seg, axis=axis)
    oseg = mx.take(output, seg, axis=axis)
    if reduce in ("sum",):
        return gseg
    if reduce == "mean":
        cnt = np.zeros(nseg)
        np.add.at(cnt, np.asarray(seg), 1)
        cshape = [1] * gseg.ndim
        cshape[axis] = n
        c = mx.array(np.maximum(cnt[np.asarray(seg)], 1),
                     dtype=mx.float32).reshape(cshape)
        return gseg / c
    rest = int(np.prod([data.shape[i] for i in range(data.ndim)
                        if i != axis]))
    segm = mx.array(np.asarray(seg))

    def seg_reduce(t):
        # scatter-add the (n, rest) flattened rows into nseg buckets.
        tm = mx.moveaxis(t, axis, 0).reshape(n, rest)
        return mx.zeros((nseg, rest), dtype=mx.float32).at[segm].add(
            tm.astype(mx.float32))

    def seg_gather(t):
        # broadcast the (nseg, rest) per-segment values back per element.
        return mx.moveaxis(
            mx.take(t, segm, axis=0).reshape(
                [n] + [data.shape[i] for i in range(data.ndim)
                       if i != axis]),
            0, axis)

    if reduce in ("min", "max"):
        # aten splits the gradient among elements tied for the extremum.
        ties = seg_gather(seg_reduce((data == oseg).astype(mx.float32)))
        return mx.where(data == oseg,
                        gseg / mx.maximum(ties, mx.ones_like(ties)),
                        mx.zeros_like(gseg))
    if reduce == "prod":
        # grad_i = g * prod_{j != i} x_j. With zeros: one zero leaves
        # g * prod(nonzero) at the zero position, 2+ zeros give all 0.
        z = seg_gather(seg_reduce((data == 0).astype(mx.float32)))
        dm = mx.moveaxis(data, axis, 0).reshape(n, rest)
        ls = mx.zeros((nseg, rest), dtype=mx.float32).at[segm].add(
            mx.log(mx.where(dm == 0, mx.ones_like(dm), mx.abs(dm))))
        ng = mx.zeros((nseg, rest), dtype=mx.float32).at[segm].add(
            (dm < 0).astype(mx.float32))
        pnz = seg_gather(mx.exp(ls) * (1.0 - 2.0 * (ng % 2)))
        main = gseg * oseg / mx.where(data == 0, mx.ones_like(data), data)
        return mx.where(
            z == 0, main,
            mx.where((z == 1) & (data == 0), gseg * pnz,
                     mx.zeros_like(gseg)))
    return _raise(f"aten._segment_reduce_backward {reduce}")


def _stft(a, n_fft, hop_length=None, win_length=None, window=None,
          normalized=False, onesided=None, return_complex=None,
          align_to_window=None):
    # aten::stft never pads: the python wrapper's center=True lands here
    # as a separate pad node, so center=False is the right mapping.
    if align_to_window is not None:
        return _raise("aten.stft align_to_window")
    x = _mx(a)
    n_fft = int(n_fft)
    T = x.shape[-1]
    if T < n_fft:
        return _raise("aten.stft: signal shorter than n_fft")
    complex_in = x.dtype == mx.complex64
    if onesided is None:
        onesided = not complex_in
    if onesided and complex_in:
        return _raise("aten.stft: onesided complex input")
    hop = n_fft // 4 if hop_length is None else int(hop_length)
    w = _stft_window(n_fft, win_length, window, x)
    n_frames = 1 + (T - n_fft) // hop
    starts = mx.arange(n_frames)[:, None] * hop + mx.arange(n_fft)[None, :]
    frames = mx.take(x.reshape((-1, T)), starts.reshape(-1), axis=1)
    frames = frames.reshape(x.shape[:-1] + (n_frames, n_fft))
    frames = frames * w
    if onesided:
        spec = mx.fft.rfft(frames, n=n_fft, axis=-1)
    else:
        spec = mx.fft.fft(frames, n=n_fft, axis=-1)
    # aten emits (..., n_freq, n_frame)
    spec = mx.moveaxis(spec, -1, -2)
    if normalized:
        spec = spec * (n_fft ** -0.5)
    if return_complex is False or return_complex is None:
        spec = mx.stack([mx.real(spec), mx.imag(spec)], axis=-1)
    return spec


def _istft(a, n_fft, hop_length=None, win_length=None, window=None,
           center=True, normalized=False, onesided=None, length=None,
           return_complex=False):
    spec = _mx(a)
    n_fft = int(n_fft)
    if spec.dtype != mx.complex64:
        return _raise("aten.istft: input must be complex")
    n_freq = spec.shape[-2]
    if onesided is None:
        onesided = n_freq == n_fft // 2 + 1
    if onesided and n_freq != n_fft // 2 + 1:
        return _raise("aten.istft: onesided freq count")
    if onesided and return_complex:
        # aten: "Cannot have onesided output if window or input is complex"
        return _raise("aten.istft: onesided complex output")
    hop = n_fft // 4 if hop_length is None else int(hop_length)
    w = _stft_window(n_fft, win_length, window, spec)
    # frames back to (..., n_frame, n_fft)
    frames = mx.moveaxis(spec, -2, -1)
    if onesided:
        tdom = mx.fft.irfft(frames, n=n_fft, axis=-1)
    elif return_complex:
        tdom = mx.fft.ifft(frames, n=n_fft, axis=-1)
    else:
        tdom = mx.real(mx.fft.ifft(frames, n=n_fft, axis=-1))
    tdom = tdom * w
    n_frames = spec.shape[-1]
    expected = n_fft + hop * (n_frames - 1)
    lead = spec.shape[:-2]
    flat = tdom.reshape((-1, n_frames, n_fft))
    B = flat.shape[0]
    pos = mx.arange(n_frames)[:, None] * hop + mx.arange(n_fft)[None, :]
    fidx = mx.arange(B)[:, None, None] * expected + pos[None, :, :]
    y = mx.zeros((B * expected,), tdom.dtype)
    y = y.at[fidx.reshape(-1)].add(flat.reshape(-1))
    env = mx.zeros((expected,), w.dtype)
    env = env.at[pos.reshape(-1)].add(
        mx.broadcast_to((w * w).reshape((1, n_fft)),
                        (n_frames, n_fft)).reshape(-1))
    # aten emits buffer[start, start+length) — center drops only the
    # leading n_fft//2 pad samples, so an explicit length can pull real
    # overlap-added samples from the tail. NOLA (threshold 1e-11) is
    # checked over exactly the emitted slice of the envelope.
    start = n_fft // 2 if center else 0
    if length is None:
        emit_end = expected - start if center else expected
    else:
        emit_end = min(start + int(length), expected)
    if emit_end > start and             float(mx.min(env[start:emit_end]).item()) <= 1e-11:
        return _raise("aten.istft: window overlap add min")
    y = y.reshape(lead + (expected,)) / env
    if length is None:
        y = y[..., start:expected - start] if center else y
    else:
        ln = int(length)
        y = y[..., start:emit_end]
        if emit_end - start < ln:
            y = mx.pad(y, [(0, 0)] * (y.ndim - 1)
                       + [(0, ln - (emit_end - start))])
    if normalized:
        y = y * (n_fft ** 0.5)
    return y if return_complex else mx.real(y)



_FUNC_SPECS = {
    # random / distributions, PT-AL-ak
    "rand": lambda size, **k: mx.random.uniform(
        0, 1, _rshape(size), _mx_dtype("aten.rand dtype", k.get("dtype"))),
    "randn": lambda size, **k: mx.random.normal(
        _rshape(size), _mx_dtype("aten.randn dtype", k.get("dtype"))),
    "randint": lambda high, size, **k: mx.random.randint(
        0, int(high), _rshape(size),
        _mx_dtype("aten.randint dtype", k.get("dtype"), mx.int64)),
    "randint.low": lambda low, high, size, **k: mx.random.randint(
        int(low), int(high), _rshape(size),
        _mx_dtype("aten.randint dtype", k.get("dtype"), mx.int64)),
    "randperm": lambda n, **k: mx.random.permutation(int(n)).astype(
        _mx_dtype("aten.randperm dtype", k.get("dtype"), mx.int64)),
    "rand_like": lambda a, **k: mx.random.uniform(
        0, 1, _mx(a).shape, _mx_dtype("aten.rand_like dtype", k.get("dtype"), _mx(a).dtype)),
    "randn_like": lambda a, **k: mx.random.normal(
        _mx(a).shape, _mx_dtype("aten.randn_like dtype", k.get("dtype"), _mx(a).dtype)),
    "randint_like": lambda a, high, **k: mx.random.randint(
        0, int(high), _mx(a).shape, mx.int64).astype(
        _mx_dtype("aten.randint_like dtype", k.get("dtype"), _mx(a).dtype)),
    "randint_like.low_dtype": lambda a, low, high, **k: mx.random.randint(
        int(low), int(high), _mx(a).shape, mx.int64).astype(
        _mx_dtype("aten.randint_like dtype", k.get("dtype"), _mx(a).dtype)),
    "bernoulli": lambda a, **k: mx.random.bernoulli(
        p=_mx(a).astype(mx.float32)).astype(_mx(a).dtype),
    "bernoulli_": lambda a, p=0.5, **k: mx.random.bernoulli(
        p=float(p), shape=_mx(a).shape).astype(_mx(a).dtype),
    "bernoulli.p": lambda a, p, **k: mx.random.bernoulli(
        p=float(p), shape=_mx(a).shape).astype(_mx(a).dtype),
    "bernoulli.Tensor": lambda a, p, **k: mx.random.bernoulli(
        p=mx.broadcast_to(_mx(p).astype(mx.float32), _mx(a).shape)).astype(_mx(a).dtype),
    "cauchy": lambda a, median=0.0, sigma=1.0, **k: _cauchy(a, median, sigma),
    "cauchy_": lambda a, median=0.0, sigma=1.0, **k: _cauchy(a, median, sigma),
    "exponential": lambda a, lambd=1.0, **k: _exponential(a, lambd),
    "exponential_": lambda a, lambd=1.0, **k: _exponential(a, lambd),
    "geometric": lambda a, p, **k: _geometric(a, p),
    "geometric_": lambda a, p, **k: _geometric(a, p),
    "log_normal": lambda a, mean=1.0, std=2.0, **k: _log_normal(a, mean, std),
    "log_normal_": lambda a, mean=1.0, std=2.0, **k: _log_normal(a, mean, std),
    "normal": lambda a, std=1.0, **k: _mx(a) + mx.random.normal(
        _mx(a).shape, _mx(a).dtype) * std,
    "normal_": lambda a, mean=0.0, std=1.0, **k: mx.random.normal(
        _mx(a).shape, _mx(a).dtype) * std + mean,
    "normal.Tensor_float": lambda mean, std=1.0, **k: _mx(mean) + mx.random.normal(
        _mx(mean).shape, _mx(mean).dtype) * std,
    "normal.float_Tensor": lambda mean, std, **k: mean + mx.random.normal(
        _mx(std).shape, _mx(std).dtype) * _mx(std),
    "normal.Tensor_Tensor": lambda mean, std, **k: _mx(mean) + mx.random.normal(
        _mx(mean).shape, _mx(mean).dtype) * _mx(std),
    "normal.float_float": lambda mean, std, size, **k: mx.random.normal(
        _rshape(size), _mx_dtype("aten.normal dtype", k.get("dtype"))) * std + mean,
    "normal_functional": lambda a, mean=0.0, std=1.0, **k: mx.random.normal(
        _mx(a).shape, _mx(a).dtype) * std + mean,
    "uniform": lambda a, frm=0.0, to=1.0, **k: _uniform_(a, frm, to),
    "uniform_": lambda a, frm=0.0, to=1.0, **k: _uniform_(a, frm, to),
    "poisson": lambda a, **k: _poisson(a),
    "multinomial": lambda a, num_samples, replacement=False, **k: _multinomial(
        a, num_samples, replacement),
    "rrelu_with_noise": lambda a, noise, lower=0.125, upper=1/3,
        training=False, **k: _rrelu_with_noise(a, noise, lower, upper, training),
    # softmax internals, PT-AL-ap (the forward loss family itself is
    # owned by PT-AL-r — one copy, no shadow entries here)
    "_log_softmax": _log_softmax,
    "_safe_softmax": _safe_softmax,
    "_softmax_backward_data": _softmax_backward_data,
    "_log_softmax_backward_data": _log_softmax_backward_data,
    "log_sigmoid_forward": _log_sigmoid_forward,
    # pool/gather remainder, PT-AL-aq
    "_adaptive_avg_pool2d_backward": _adaptive_avg_pool2d_backward,
    "_adaptive_avg_pool3d_backward": _adaptive_avg_pool3d_backward,
    "_cdist_backward": _cdist_backward,
    "_pdist_backward": _pdist_backward,
    "_weight_norm_interface": _weight_norm_interface,
    "_weight_norm_interface_backward": _weight_norm_interface_backward,
    "affine_grid_generator": _affine_grid_generator,
    "_embedding_bag": _embedding_bag_fwd,
    "_embedding_bag_forward_only": _embedding_bag_fwd,

    # distance functions + meshgrid, PT-AL-s
    "dist": _dist,
    "pairwise_distance": _pairwise_distance,
    "pdist": _pdist, "_pdist_forward": _pdist,
    "cdist": _cdist, "_cdist_forward": _cdist,
    "_euclidean_dist": lambda x1, x2: _cdist(x1, x2, 2.0, None),
    "meshgrid": _meshgrid,
    # FFT r/i/h variants + freq helpers, PT-AL-t
    "fft_rfft2": lambda a, s=None, dim=(-2, -1), norm=None: mx.fft.rfft2(
        _mx(a), s, axes=list(dim) if dim is not None else [-2, -1],
        norm=norm or "backward"),
    "fft_irfft2": lambda a, s=None, dim=(-2, -1), norm=None: mx.fft.irfft2(
        _mx(a), s, axes=list(dim) if dim is not None else [-2, -1],
        norm=norm or "backward"),
    "fft_rfftn": lambda a, s=None, dim=None, norm=None: mx.fft.rfftn(
        _mx(a), s, axes=_fft_axes(_mx(a), dim, s), norm=norm or "backward"),
    "fft_irfftn": lambda a, s=None, dim=None, norm=None: mx.fft.irfftn(
        _mx(a), s, axes=_fft_axes(_mx(a), dim, s), norm=norm or "backward"),
    "fft_hfft": _hfft, "fft_ihfft": _ihfft,
    "fft_hfft2": lambda a, s=None, dim=(-2, -1), norm=None: _hfftn(
        a, s, list(dim) if dim is not None else [-2, -1], norm),
    "fft_hfftn": _hfftn,
    "fft_ihfft2": lambda a, s=None, dim=(-2, -1), norm=None: _ihfftn(
        a, s, list(dim) if dim is not None else [-2, -1], norm),
    "fft_ihfftn": _ihfftn,
    "fft_fftfreq": lambda n, d=1.0: mx.fft.fftfreq(n, d),
    "fft_rfftfreq": lambda n, d=1.0: mx.fft.rfftfreq(n, d),
    # loss functions, PT-AL-r
    "mse_loss": _mse_loss, "l1_loss": _l1_loss,
    "smooth_l1_loss": _smooth_l1_loss, "huber_loss": _huber_loss,
    "nll_loss": lambda a, t, w=None, r=1, ig=-100: _nll_loss_fwd(
        a, t, w, r, ig)[0],
    "nll_loss_forward": _nll_loss_fwd,
    "nll_loss2d_forward": _nll_loss_fwd,
    "cross_entropy": _cross_entropy,
    "binary_cross_entropy": _bce,
    "binary_cross_entropy_with_logits": _bce_logits,
    "kl_div": _kl_div,
    "hinge_embedding_loss": _hinge_embedding,
    "margin_ranking_loss": _margin_ranking,
    "multi_margin_loss": _multi_margin,
    "soft_margin_loss": _soft_margin,
    "cosine_embedding_loss": _cosine_embedding,
    "triplet_margin_loss": _triplet_margin,
    "poisson_nll_loss": _poisson_nll,
    "gaussian_nll_loss": _gaussian_nll,
    # BLAS extras, PT-AL-ai
    "addmm_": lambda b, m1, m2, beta=1, alpha=1: _blas_inplace(b, mx.matmul(_mx(m1), _mx(m2)), beta, alpha),
    "baddbmm_": lambda b, m1, m2, beta=1, alpha=1: _blas_inplace(b, mx.matmul(_mx(m1), _mx(m2)), beta, alpha),
    "addbmm": lambda b, m1, m2, beta=1, alpha=1: _blas_term(b, mx.sum(mx.matmul(_mx(m1), _mx(m2)), axis=0), beta, alpha),
    "addbmm_": lambda b, m1, m2, beta=1, alpha=1: _blas_inplace(b, mx.sum(mx.matmul(_mx(m1), _mx(m2)), axis=0), beta, alpha),
    "addcmul": lambda b, t1, t2, value=1: _mx(b) + value * (_mx(t1) * _mx(t2)),
    "addmv_": lambda b, m, v, beta=1, alpha=1: _blas_inplace(b, mx.matmul(_mx(m), _mx(v)), beta, alpha),
    "addcmul_": lambda b, t1, t2, value=1: _blas_inplace(b, _mx(t1) * _mx(t2), 1, value),
    "addcdiv": lambda b, t1, t2, value=1: _mx(b) + value * (_mx(t1) / _mx(t2)),
    "addcdiv_": lambda b, t1, t2, value=1: _blas_inplace(b, _mx(t1) / _mx(t2), 1, value),
    "linear": _linear,
    "matmul": mx.matmul, "bmm": _bmm, "mm": _mm, "mv": _mv,
    "dot": _dot, "vdot": _vdot,
    # the BLAS beta/alpha family: beta=0 ignores `input`, NaN included,
    # so every binding goes through _blas_beta (PT-AL-l)
    "addmm": _addmm,
    "baddbmm": _baddbmm,
    "addmv": _addmv,
    "addr": _addr,
    "add": lambda a, b, *k: _mx(a) + _mx(b),
    "sub": lambda a, b, *k: _mx(a) - _mx(b),
    "mul": lambda a, b, *k: _mx(a) * _mx(b),
    "div": lambda a, b, *k: _mx(a) / _mx(b),
    "truediv": lambda a, b, *k: _mx(a) / _mx(b),
    "neg": lambda a: -a,
    "pow": lambda a, b: mx.power(_mx(a), _mx(b)),
    "sqrt": mx.sqrt, "rsqrt": mx.rsqrt, "exp": mx.exp, "log": mx.log,
    # basic math ops used in normalization chains, PT-AL-e
    "reciprocal": mx.reciprocal, "frac": _frac,
    "reciprocal_": mx.reciprocal, "frac_": _frac, "rsqrt_": mx.rsqrt,
    "sigmoid": mx.sigmoid, "tanh": mx.tanh, "erf": mx.erf,
    "transpose": lambda a, d0, d1: mx.transpose(a, axes=_perm_swap(a, d0, d1)),
    "t": lambda a: mx.transpose(a), "permute": lambda a, *d: mx.transpose(a, axes=tuple(d[0]) if len(d) == 1 else tuple(d)),
    "reshape": _reshape, "view": _reshape, "_unsafe_view": _reshape,
    "flatten": lambda a, start=0, end=-1: mx.reshape(a, (*a.shape[:start], int(np.prod(a.shape[start:end + 1])), *a.shape[end + 1:]) if end != -1 else (*a.shape[:start], int(np.prod(a.shape[start:])))),
    "unsqueeze": lambda a, d: mx.expand_dims(a, axis=d),
    "squeeze": _squeeze_copy,
    "expand": _expand, "expand_as": lambda a, o: mx.broadcast_to(a, o.shape),
    # PT-AL-j: view/copy + equality helpers — broadcast_to (expand's
    # alias at the aten level), sum_to_size (autograd's shape-restore
    # reduction), as_strided_copy (gather-materialized, overlapping
    # strides defer), equal (whole-tensor predicate -> bool)
    "broadcast_to": lambda a, *s: mx.broadcast_to(
        _mx(a),
        tuple(s[0]) if len(s) == 1 and isinstance(s[0], (list, tuple))
        else tuple(int(x) for x in s)),
    "sum_to_size": _sum_to_size,
    "as_strided_copy": _as_strided,
    "equal": _equal,
    "cat": _cat_impl,
    "concat": _cat_impl,
    "stack": lambda t, dim=0: mx.stack([_mx(x) for x in t], axis=dim),
    "split": lambda a, ss, dim=0: _split_even(a, ss, dim) if isinstance(ss, int) else _split_sizes(a, ss, dim),
    "split_with_sizes": lambda a, ss, dim=0: _split_sizes(a, ss, dim),
    "chunk": _chunk, "unbind": lambda a, dim=0: _unbind(a, dim),
    "complex": _complex,
    # PT-AL-ab: shape-op extras — block-diagonal concat, group channel
    # interleave, per-index gather repeats, and the copy spellings that
    # collapse under value semantics.
    "block_diag": _block_diag,
    "channel_shuffle": _channel_shuffle,
    "repeat_interleave": _repeat_interleave,
    "select_copy": _select_copy,
    "slice_copy": _slice,
    "masked_scatter": _masked_scatter,
    # PT-AL-aa: materialized-view ops — under value semantics each *copy
    # collapses to its base op; tensor_split keeps torch's cut order.
    "view_copy": lambda a, size, dtype=None: mx.reshape(_mx(a), tuple(size)),
    "permute_copy": lambda a, dims: mx.transpose(_mx(a), tuple(dims)),
    "transpose_copy": lambda a, d0, d1: mx.swapaxes(_mx(a), d0, d1),
    "t_copy": lambda a: mx.transpose(_mx(a)),
    "squeeze_copy": _squeeze_copy,
    "unsqueeze_copy": lambda a, d: mx.expand_dims(_mx(a), axis=d),
    "expand_copy": lambda a, size, implicit=False: _expand(_mx(a), size),
    "narrow_copy": lambda a, dim, s, n: _slice(
        a, dim, s if s >= 0 else s + a.shape[dim % a.ndim],
        (s if s >= 0 else s + a.shape[dim % a.ndim]) + n, 1),
    "diagonal": lambda a, offset=0, dim1=0, dim2=1: mx.diagonal(_mx(a), offset, dim1, dim2),
    "diagonal_copy": lambda a, offset=0, dim1=0, dim2=1: mx.diagonal(_mx(a), offset, dim1, dim2),
    "unbind_copy": lambda a, dim=0: _unbind(a, dim),
    "unfold_copy": _unfold,
    "tensor_split": _tensor_split,
    "unsafe_split": lambda a, ss, dim=0: _split_even(a, ss, dim),
    "unsafe_split_with_sizes": lambda a, ss, dim=0: _split_sizes(a, ss, dim),
    "split_with_sizes_copy": lambda a, ss, dim=0: _split_sizes(a, ss, dim),
    "unsafe_chunk": _chunk,
    # torch's norm=None means "backward", same as mx's default (PT-AU-a)
    "fft_fft": lambda a, n=None, dim=-1, norm=None: mx.fft.fft(_mx(a), n, axis=dim, norm=norm or "backward"),
    "fft_ifft": lambda a, n=None, dim=-1, norm=None: mx.fft.ifft(_mx(a), n, axis=dim, norm=norm or "backward"),
    # PT-AU-b: real<->complex transforms (Parakeet mel-spectrogram)
    "fft_rfft": lambda a, n=None, dim=-1, norm=None: mx.fft.rfft(_mx(a), n, axis=dim, norm=norm or "backward"),
    "fft_irfft": lambda a, n=None, dim=-1, norm=None: mx.fft.irfft(_mx(a), n, axis=dim, norm=norm or "backward"),
    # PT-AU-c: 2-D transforms (vision, spectrogram models)
    "fft_fft2": lambda a, s=None, dim=(-2, -1), norm=None: mx.fft.fft2(_mx(a), s, axes=dim, norm=norm or "backward"),
    "fft_ifft2": lambda a, s=None, dim=(-2, -1), norm=None: mx.fft.ifft2(_mx(a), s, axes=dim, norm=norm or "backward"),
    # complex elementwise family (PT-AL-n): torch.real is identity on
    # non-complex input, torch.imag errors, torch.angle is atan2 with a
    # 0/pi form on reals, view_as_complex needs last-dim-2 float32
    # (f64->complex128 is unavailable in this build and defers).
    "real": _real,
    "imag": _imag,
    "conj": _conj,
    "conj_physical": _conj,
    "angle": _angle,
    "polar": _polar,
    "view_as_real": _view_as_real,
    "view_as_complex": _view_as_complex,
    "select": lambda a, dim, i: _slice(a, dim, i % a.shape[dim % a.ndim], i % a.shape[dim % a.ndim] + 1, 1)[tuple(0 if d == dim % a.ndim else slice(None) for d in range(a.ndim))],
    "slice": _slice, "narrow": lambda a, dim, s, n: _slice(a, dim, s, s + n, 1),
    "mean": _mean, "sum": _sum,
    # the dim list becomes the axis tuple; mx.logsumexp is the same
    # stable reduction (PT-AL-g)
    "logsumexp": lambda a, dim, keepdim=False: mx.logsumexp(_mx(a), axis=tuple(dim) if isinstance(dim, (list, tuple)) else dim, keepdims=keepdim),
    "max": lambda a, d=None, keepdim=False, *k: (mx.max(a, axis=d, keepdims=keepdim), mx.argmax(a, axis=d, keepdims=keepdim)) if d is not None else mx.max(a),
    "min": lambda a, d=None, keepdim=False, *k: (mx.min(a, axis=d, keepdims=keepdim), mx.argmin(a, axis=d, keepdims=keepdim)) if d is not None else mx.min(a),
    "where": lambda c, a, b: mx.where(_mx(c), _mx(a), _mx(b)),
    "ger": _ger,
    "inner": _inner,
    "vander": _vander,
    "kron": _kron,
    "deg2rad": lambda a: _mx(a) * (math.pi / 180.0),
    "deg2rad_": lambda a: _mx(a) * (math.pi / 180.0),
    "rad2deg": lambda a: _mx(a) * (180.0 / math.pi),
    "rad2deg_": lambda a: _mx(a) * (180.0 / math.pi),
    "ldexp": lambda a, b: (_mx(a) * mx.power(2.0, _mx(b))).astype(_mx(a).dtype),
    "ldexp_": lambda a, b: (_mx(a) * mx.power(2.0, _mx(b))).astype(_mx(a).dtype),
    # PT-AL-i: frexp (ldexp's inverse), matrix_exp (Taylor scaling &
    # squaring), cross/linalg_cross (3-element cross product)
    "frexp": _frexp,
    "matrix_exp": _matrix_exp,
    "cross": _cross,
    "linalg_cross": _cross,
    "cartesian_prod": _cartesian_prod,
    # PT-AL-w: geqrf (LAPACK QR raw form), combinations (itertools
    # row gather), complex (f32 -> complex64 construction)
    "geqrf": _geqrf,
    "combinations": _combinations,
    "complex": _complex,
    "renorm": _renorm,
    "renorm_": _renorm,
    "trapz": _trapz,
    "cumulative_trapezoid": _cumulative_trapezoid,
    "tensordot": _tensordot,
    "nextafter": _nextafter,
    "nextafter_": _nextafter,
    "erfinv": _erfinv,
    "erfinv_": _erfinv,
    # aten.xlogy + aten.xlog1py (KL divergence, custom losses), PT-AL-h;
    # special_* aliases ride the same lowering, xlogy_ is the inplace name
    "xlogy": _xlogy, "xlogy_": _xlogy,
    "special_xlogy": _xlogy,
    "xlog1py": _xlog1py,
    "special_xlog1py": _xlog1py,
    "special_erfinv": _erfinv,
    "special_ndtri": _ndtri,
    "i0": _i0,
    "i0_": _i0,
    "i1": _i1,
    "i1_": _i1,
    "special_i0": _i0,
    "special_i0e": _i0e,
    "special_i1": _i1,
    "special_i1e": _i1e,
    "digamma": _digamma,
    "digamma_": _digamma,
    "special_psi": _digamma,
    "special_digamma": _digamma,
    "lgamma": _lgamma,
    "lgamma_": _lgamma,
    "special_gammaln": _lgamma,
    "mvlgamma": _mvlgamma,
    "mvlgamma_": _mvlgamma,
    "polygamma": _polygamma,
    "polygamma_": lambda a, n: _polygamma(n, a),
    "igamma": _igamma,
    "igamma_": _igamma,
    "igammac": _igammac,
    "igammac_": _igammac,
    "special_expm1": _expm1,
    "special_exp2": lambda a: mx.power(2.0, _mx(a)),
    "special_zeta": _zeta,
    "erfc": _erfc,
    "erfc_": _erfc,
    "special_erf": lambda a: mx.erf(_mx(a)),
    "special_erfc": _erfc,
    "special_erfcx": _erfcx,
    "special_ndtr": _ndtr,
    "special_log_ndtr": _log_ndtr,
    "special_expit": lambda a: mx.sigmoid(_mx(a)),
    "entr": _entr,
    "special_entr": _entr,
    "special_log1p": _log1p,
    "special_round": lambda a: mx.round(_mx(a)),
    "special_sinc": _sinc_pi,
    # PT-AL-am: special polynomial/Bessel family
    "special_airy_ai": _airy_ai,
    "special_bessel_j0": _bessel_j0,
    "special_bessel_j1": _bessel_j1,
    "special_bessel_y0": _bessel_y0,
    "special_bessel_y1": _bessel_y1,
    "special_chebyshev_polynomial_t":
        lambda a, n: _spec_poly(a, n, *_poly_seed(a, "t")),
    "special_chebyshev_polynomial_u":
        lambda a, n: _spec_poly(a, n, *_poly_seed(a, "u")),
    "special_chebyshev_polynomial_v":
        lambda a, n: _spec_poly(a, n, *_poly_seed(a, "v")),
    "special_chebyshev_polynomial_w":
        lambda a, n: _spec_poly(a, n, *_poly_seed(a, "w")),
    "special_shifted_chebyshev_polynomial_t":
        lambda a, n: _shifted_poly(a, n, "t"),
    "special_shifted_chebyshev_polynomial_u":
        lambda a, n: _shifted_poly(a, n, "u"),
    "special_shifted_chebyshev_polynomial_v":
        lambda a, n: _shifted_poly(a, n, "v"),
    "special_shifted_chebyshev_polynomial_w":
        lambda a, n: _shifted_poly(a, n, "w"),
    "special_hermite_polynomial_h":
        lambda a, n: _spec_poly(a, n, *_poly_seed(a, "h")),
    "special_hermite_polynomial_he":
        lambda a, n: _spec_poly(a, n, *_poly_seed(a, "he")),
    "special_laguerre_polynomial_l":
        lambda a, n: _spec_poly(a, n, *_poly_seed(a, "l")),
    "special_legendre_polynomial_p":
        lambda a, n: _spec_poly(a, n, *_poly_seed(a, "p")),
    "special_modified_bessel_i0": _i0,
    "special_modified_bessel_i1": _i1,
    "special_modified_bessel_k0": _bessel_k0,
    "special_modified_bessel_k1": _bessel_k1,
    "special_scaled_modified_bessel_k0": _bessel_k0e,
    "special_scaled_modified_bessel_k1": _bessel_k1e,
    "special_spherical_bessel_j0": _spherical_j0,
    "chain_matmul": _chain_matmul,
    "ravel": lambda a: _mx(a).reshape(-1),
    "linalg_vander": lambda a, N=None: _vander_like(a, N),
    "cov": _cov,
    "corrcoef": _corrcoef,
    "gradient": _gradient,
    "heaviside": _heaviside,
    "heaviside_": _heaviside,
    "copysign": _copysign,
    "copysign_": _copysign,
    "signbit": _signbit,
    "isreal": _isreal,
    "isin": _isin,
    "isclose": _isclose,
    "allclose": _allclose,
    "nan_to_num": _nan_to_num,
    "nan_to_num_": _nan_to_num,
    "zeros": lambda *a, **k: mx.zeros(_shape_of(a, k), dtype=_mx_dtype("zeros", k.get("dtype"))),
    "zeros_like": lambda a, **k: mx.zeros(a.shape, dtype=_mx_dtype("zeros_like", k.get("dtype"), _mx(a).dtype)),
    "ones": lambda *a, **k: mx.ones(_shape_of(a, k), dtype=_mx_dtype("ones", k.get("dtype"))),
    "ones_like": lambda a, **k: mx.ones(a.shape, dtype=_mx_dtype("ones_like", k.get("dtype"), _mx(a).dtype)),
    "full": lambda s, v, **k: mx.full(tuple(s), v, dtype=_mx_dtype("full", k.get("dtype"))),
    "full_like": lambda a, v, **k: mx.full(a.shape, v, dtype=_mx_dtype("full_like", k.get("dtype"), _mx(a).dtype)),
    "tril": lambda a, d=0: mx.tril(a, d) if hasattr(mx, "tril") else _raise("tril"),
    "getitem": lambda t, i: _raise("aten.getitem: a bool index tensor is a mask in aten, not an int index") if _has_bool_index(i) else t[_coerce_index(i)],
    "detach": lambda a: a, "clone": lambda a: a, "contiguous": lambda a: a,
    "alias": lambda a: a, "lift_fresh": lambda a: a, "lift_fresh_copy": lambda a: a, "to": lambda a, *a_, **k_: a,
    "_to_copy": lambda a, **k_: a, "size": lambda a, d=None: a.shape[d] if d is not None else a.shape,
    "native_layer_norm": _ln_native,
    "native_layer_norm_backward": _ln_backward,
    # PT-AL-v: pool family — strided windows over a padded input.
    "avg_pool1d": lambda a, k, s=None, p=None, ceil_mode=False,
        count_include_pad=True: _avg_pool(
            a, k, s, p, ceil_mode, count_include_pad, None,
            "aten.avg_pool1d"),
    "avg_pool2d": lambda a, k, s=None, p=None, ceil_mode=False,
        count_include_pad=True, divisor_override=None: _avg_pool(
            a, k, s, p, ceil_mode, count_include_pad, divisor_override,
            "aten.avg_pool2d"),
    "avg_pool3d": lambda a, k, s=None, p=None, ceil_mode=False,
        count_include_pad=True, divisor_override=None: _avg_pool(
            a, k, s, p, ceil_mode, count_include_pad, divisor_override,
            "aten.avg_pool3d"),
    "max_pool1d": lambda a, k, s=None, p=None, d=None, ceil_mode=False:
        _max_pool_idx(a, k, s, p, d, ceil_mode, "aten.max_pool1d")[0],
    "max_pool2d": lambda a, k, s=None, p=None, d=None, ceil_mode=False:
        _max_pool_idx(a, k, s, p, d, ceil_mode, "aten.max_pool2d")[0],
    "max_pool3d": lambda a, k, s=None, p=None, d=None, ceil_mode=False:
        _max_pool_idx(a, k, s, p, d, ceil_mode, "aten.max_pool3d")[0],
    "max_pool2d_with_indices": lambda a, k, s=None, p=None, d=None,
        ceil_mode=False: _max_pool_idx(a, k, s, p, d, ceil_mode,
                                       "aten.max_pool2d_with_indices"),
    "max_pool3d_with_indices": lambda a, k, s=None, p=None, d=None,
        ceil_mode=False: _max_pool_idx(a, k, s, p, d, ceil_mode,
                                       "aten.max_pool3d_with_indices"),

    # PT-AL-u: batch-norm family. The functional overloads lower fully;
    # the mutating ones defer when training would update running stats.
    "native_batch_norm": lambda a, w, b, rm, rv, training, momentum, eps:
        _bn(a, w, b, rm, rv, training, momentum, eps,
            "aten.native_batch_norm"),
    # dynamo emits aten._native_batch_norm_legit.no_stats with the
    # running-stat args dropped; _opname strips the overload suffix, so
    # the 6-arg form dispatches here by arity.
    "_native_batch_norm_legit": lambda *a: (
        _bn_legit_no_stats(*a) if len(a) == 6 else
        _bn(*a[:8], "aten._native_batch_norm_legit")),
    "_native_batch_norm_legit_functional":
        lambda a, w, b, rm, rv, training, momentum, eps:
            _bn(a, w, b, rm, rv, training, momentum, eps,
                "aten._native_batch_norm_legit_functional",
                functional=True),
    "_native_batch_norm_legit.no_stats": _bn_legit_no_stats,
    "_batch_norm_with_update_functional": _bn_update_functional,
    "batch_norm": _bn_out_only,
    # Q-63: the backward nodes aot_autograd emits for the covered activation
    # and view-position forwards; reduction backwards resolve through
    # expand/broadcast_to/sum_to_size already in the table.
    "elu_backward": _elu_backward,
    "hardswish_backward": _hardswish_backward,
    "sigmoid_backward": _sigmoid_backward,
    "hardsigmoid_backward": _hardsigmoid_backward,
    "silu_backward": _silu_backward,
    "tanh_backward": _tanh_backward,
    "gelu_backward": _gelu_backward,
    "hardtanh_backward": _hardtanh_backward,
    "leaky_relu_backward": _leaky_relu_backward,
    "softplus_backward": _softplus_backward,
    "mish_backward": _mish_backward,
    "select_backward": _select_backward,
    "slice_backward": _slice_backward,
    "unfold": _unfold,
    "fold": _fold,
    # adaptive/fractional/unpool family, PT-AL-ad
    "adaptive_avg_pool1d": lambda a, os: _adaptive_pool(a, os, "avg"),
    "adaptive_avg_pool2d": lambda a, os: _adaptive_pool(a, os, "avg"),
    "adaptive_avg_pool3d": lambda a, os: _adaptive_pool(a, os, "avg"),
    "_adaptive_avg_pool2d": lambda a, os: _adaptive_pool(a, os, "avg"),
    "_adaptive_avg_pool3d": lambda a, os: _adaptive_pool(a, os, "avg"),
    "adaptive_max_pool1d": lambda a, os: _adaptive_pool(a, os, "max"),
    "adaptive_max_pool2d": lambda a, os: _adaptive_pool(a, os, "max"),
    "adaptive_max_pool3d": lambda a, os: _adaptive_pool(a, os, "max"),
    "fractional_max_pool2d": _fractional_max_pool,
    "fractional_max_pool3d": _fractional_max_pool,
    "max_unpool2d": _max_unpool,
    "max_unpool3d": _max_unpool,
    "dropout": lambda a, p=0.5, training=False, *k: a,
    "im2col": _im2col,
    "col2im": _col2im,
    "conv2d": _conv2d,
    "convolution": _convolution,
    # PT-AL-ao: backward family remainder — pools, batchnorm, linear and
    # misc backward ops plus the dropout trio.
    "avg_pool2d_backward": lambda g, x, k, s, p, cm, cip, dv: \
        _avg_pool_backward(g, x, k, s, p, cm, cip, dv,
                           "avg_pool2d_backward"),
    "avg_pool3d_backward": lambda g, x, k, s, p, cm, cip, dv: \
        _avg_pool_backward(g, x, k, s, p, cm, cip, dv,
                           "avg_pool3d_backward"),
    "adaptive_max_pool2d_backward": lambda g, x, i: \
        _max_pool_idx_backward(g, x, i, "adaptive_max_pool2d_backward"),
    "adaptive_max_pool3d_backward": lambda g, x, i: \
        _max_pool_idx_backward(g, x, i, "adaptive_max_pool3d_backward"),
    "max_pool2d_with_indices_backward": \
        lambda g, x, k, s, p, d, cm, i: _max_pool_idx_backward(
            g, x, i, "max_pool2d_with_indices_backward"),
    "max_pool3d_with_indices_backward": \
        lambda g, x, k, s, p, d, cm, i: _max_pool_idx_backward(
            g, x, i, "max_pool3d_with_indices_backward"),
    "native_batch_norm_backward": _batch_norm_backward,
    "linear_backward": _linear_backward,
    "log_sigmoid_backward": _log_sigmoid_backward,
    "logit_backward": _logit_backward,
    "threshold_backward": _threshold_backward,
    "glu_backward": _glu_backward,
    "diagonal_backward": _diagonal_backward,
    "masked_scatter_backward": _masked_scatter_backward,
    "unfold_backward": _unfold_backward,
    "upsample_nearest2d_backward": _upsample_nearest2d_backward,
    "rrelu_with_noise_backward": _rrelu_with_noise_backward,
    "alpha_dropout": _alpha_dropout,
    "native_dropout": _native_dropout,
    "native_dropout_backward": lambda g, m, s: _mx(g) * _mx(m).astype(
        _mx(g).dtype) * s,

    # conv extras, PT-AL-ae — groups!=1 defers (mx transposed convs are
    # groups=1 only, and the existing conv2d keeps the same gate)
    "conv1d": lambda a, w, b=None, s=1, p=0, d=1, g=1:
        _conv_nd(a, w, b, s, p, d, g, 1),
    "conv3d": lambda a, w, b=None, s=1, p=0, d=1, g=1:
        _conv_nd(a, w, b, s, p, d, g, 3),
    "conv_transpose1d":
        lambda a, w, b=None, s=1, p=0, op=0, g=1, d=1:
            _conv_nd(a, w, b, s, p, d, g, 1, True, op),
    "conv_transpose2d":
        lambda a, w, b=None, s=1, p=0, op=0, g=1, d=1:
            _conv_nd(a, w, b, s, p, d, g, 2, True, op),
    "conv_transpose3d":
        lambda a, w, b=None, s=1, p=0, op=0, g=1, d=1:
            _conv_nd(a, w, b, s, p, d, g, 3, True, op),
    "sort": _sort,
    "argsort": _argsort,
    "msort": _msort,
"nan_to_num": _nan_to_num,
    "nansum": _nansum,
    "nanmean": _nanmean,
    "group_norm": _group_norm,
    "interpolate": _interpolate,
    # pad ops, PT-AL-ah — pad pairs are last-dim-first; mx 'edge' is
    # torch's replication, mx 'reflect' is torch's reflection
    "constant_pad_nd": lambda a, pad, value=0.0: _pad_fwd(a, pad, len(pad) // 2, "constant", value),
    "reflection_pad1d": lambda a, pad: _pad_fwd(a, pad, 1, "reflect"),
    "reflection_pad2d": lambda a, pad: _pad_fwd(a, pad, 2, "reflect"),
    "reflection_pad3d": lambda a, pad: _pad_fwd(a, pad, 3, "reflect"),
    "replication_pad1d": lambda a, pad: _pad_fwd(a, pad, 1, "edge"),
    "replication_pad2d": lambda a, pad: _pad_fwd(a, pad, 2, "edge"),
    "replication_pad3d": lambda a, pad: _pad_fwd(a, pad, 3, "edge"),
    "reflection_pad1d_backward": lambda go, a, pad: _pad_bwd(go, a, pad, 1, "reflect"),
    "reflection_pad2d_backward": lambda go, a, pad: _pad_bwd(go, a, pad, 2, "reflect"),
    "reflection_pad3d_backward": lambda go, a, pad: _pad_bwd(go, a, pad, 3, "reflect"),
    "replication_pad1d_backward": lambda go, a, pad: _pad_bwd(go, a, pad, 1, "edge"),
    "replication_pad2d_backward": lambda go, a, pad: _pad_bwd(go, a, pad, 2, "edge"),
    "replication_pad3d_backward": lambda go, a, pad: _pad_bwd(go, a, pad, 3, "edge"),
    # PT-AL-ac: aten upsample family — separable gather+lerp over each
    # spatial axis; bicubic is the Keys a=-0.75 kernel torch uses.
    "upsample_nearest1d": lambda a, os=None, *p, output_size=None, **k: _upsample(
        a, os if os is not None else output_size, _up_scales(p, k, 1), "nearest", None),
    "upsample_nearest2d": lambda a, os=None, *p, output_size=None, **k: _upsample(
        a, os if os is not None else output_size, _up_scales(p, k, 2), "nearest", None),
    "upsample_nearest3d": lambda a, os=None, *p, output_size=None, **k: _upsample(
        a, os if os is not None else output_size, _up_scales(p, k, 3), "nearest", None),
    "upsample_linear1d": lambda a, os=None, ac=False, *p, output_size=None, **k: _upsample(
        a, os if os is not None else output_size, _up_scales(p, k, 1), "linear", k.get("align_corners", ac)),
    "upsample_bilinear2d": lambda a, os=None, ac=False, *p, output_size=None, **k: _upsample(
        a, os if os is not None else output_size, _up_scales(p, k, 2), "bilinear", k.get("align_corners", ac)),
    "upsample_bicubic2d": lambda a, os=None, ac=False, *p, output_size=None, **k: _upsample(
        a, os if os is not None else output_size, _up_scales(p, k, 2), "bicubic", k.get("align_corners", ac)),
    "upsample_trilinear3d": lambda a, os=None, ac=False, *p, output_size=None, **k: _upsample(
        a, os if os is not None else output_size, _up_scales(p, k, 3), "trilinear", k.get("align_corners", ac)),
    # loss backwards + extras (PT-AL-aj)
    "nll_loss_nd": _nll_loss_nd,
    "nll_loss_backward": lambda go, s, t, w, red, ign, tw: _nll_bwd(
        go, s, t, w, red, ign, tw, "nll_loss_backward"),
    "nll_loss2d_backward": lambda go, s, t, w, red, ign, tw: _nll_bwd(
        go, s, t, w, red, ign, tw, "nll_loss2d_backward"),
    "mse_loss_backward": _mse_bwd,
    "huber_loss_backward": _huber_bwd,
    "smooth_l1_loss_backward": _smooth_l1_bwd,
    "soft_margin_loss_backward": _soft_margin_bwd,
    "binary_cross_entropy_backward": _bce_bwd,
    "multilabel_margin_loss_forward": _multilabel_margin_fwd,
    "embedding_dense_backward": _embedding_dense_bwd,
    "ctc_loss": _ctc_loss,

    "softmax": _softmax,
    "_softmax": _softmax_int,
    "gelu": lambda a, approximate="none": _gelu_tanh(a) if approximate == "tanh" else 0.5 * a * (1.0 + mx.erf(a / math.sqrt(2.0))),
    "silu": lambda a, inplace=False: a * mx.sigmoid(a),
    "relu": lambda a, inplace=False: mx.maximum(a, 0.0),
    # softplus (T5, GDN gate) and mish (EfficientNet), PT-AL-c
    "softplus": _softplus,
    "mish": _mish,
    # the elu family (ViT, Conformer, speech models), PT-AL-a
    "elu": _elu,
    "elu_": _elu,
    "selu": _selu,
    "selu_": _selu,
    "celu": _celu,
    "celu_": _celu,
    # aten.glu (GDN gate, Conformer), PT-AL-d
    "glu": _glu,
    # the piecewise activation family (MobileNetV3 et al.), PT-AL-b
    "hardsigmoid": _hardsigmoid,
    "hardswish": _hardswish,
    "hardsigmoid_": _hardsigmoid,
    "hardswish_": _hardswish,
    "hardshrink": _hardshrink,
    "softshrink": _softshrink,
    "tanhshrink": _tanhshrink,
    "softsign": _softsign,
    # the parameterized activation family.
    "leaky_relu": _leaky_relu,
    "leaky_relu_": _leaky_relu,
    "hardtanh": _hardtanh,
    "hardtanh_": _hardtanh,
    "threshold": _threshold,
    "threshold_": _threshold,
    "prelu": _prelu,
    "rrelu": _rrelu,
    "rrelu_": _rrelu,
    # the directional stack/split helpers.
    "hstack": lambda t: _dir_stack(t, "hstack"),
    "vstack": lambda t: _dir_stack(t, "vstack"),
    "row_stack": lambda t: _dir_stack(t, "vstack"),
    "dstack": lambda t: _dir_stack(t, "dstack"),
    "column_stack": lambda t: _dir_stack(t, "column_stack"),
    "hsplit": lambda a, ios: _dir_split(a, ios, "hsplit"),
    "vsplit": lambda a, ios: _dir_split(a, ios, "vsplit"),
    "dsplit": lambda a, ios: _dir_split(a, ios, "dsplit"),
    "unflatten": _unflatten,
    # the shape/index extras (Q-64).
    "pixel_shuffle": _pixel_shuffle,
    "pixel_unshuffle": _pixel_unshuffle,
    "one_hot": _one_hot,
    # the scatter family (Q-62).
    "scatter": lambda a, dim, i, src: _scatter(a, dim, i, src),
    "scatter_": lambda a, dim, i, src: _scatter(a, dim, i, src),
    "scatter_add": lambda a, dim, i, src: _scatter(a, dim, i, src, add=True),
    "scatter_add_": lambda a, dim, i, src: _scatter(a, dim, i, src, add=True),
    # indexed writes/accumulations (PT-AL-q): .at covers any rank for the
    # order-independent reduce modes; puts dedupe last-write-wins.
    "index_add": _index_add,
    "index_add_": _index_add,
    "index_copy": _index_copy,
    "index_copy_": _index_copy,
    "index_fill": _index_fill,
    "index_fill_": _index_fill,
    "index_put": _index_put,
    "index_put_": _index_put,
    "index_reduce": _index_reduce,
    "index_reduce_": _index_reduce,
    "scatter_reduce": _scatter_reduce,
    "scatter_reduce_": _scatter_reduce,
    "masked_scatter": _masked_scatter,
    "masked_scatter_": _masked_scatter,
    "take": _take,
    # the histogram family (calibration), PT-HIST-a: mx has no bincount,
    # so both lower through sort + searchsorted bin boundaries.
    "histc": _histc,
    "histogram": _histogram,
    # the diag/trace index family + elementwise residue (Q-65 slot).
    "diag": _diag,
    "diag_embed": _diag_embed,
    "trace": _trace,
    "lerp": lambda a, b, weight=1.0: _mx(a) + _mx(weight) * (_mx(b) - _mx(a)),
    "hypot": lambda a, b: mx.sqrt(mx.square(_mx(a)) + mx.square(_mx(b))),
    "sinc": lambda a: mx.where(mx.equal(_mx(a), 0), mx.ones_like(_mx(a)), mx.sin(_mx(a) * math.pi) / (_mx(a) * math.pi)),
    "fmod": _fmod,
    "remainder": _remainder,
    "trunc": mx.trunc,
    "fliplr": _fliplr,
    "flipud": _flipud,
    "tril_indices": lambda row, col, offset=0, dtype=None, **k: _maybe_cast(_tri_indices(row, col, offset, False), "tril_indices dtype", dtype),
    "triu_indices": lambda row, col, offset=0, dtype=None, **k: _maybe_cast(_tri_indices(row, col, offset, True), "triu_indices dtype", dtype),
    "scaled_dot_product_attention": _sdpa,
    "eq": lambda a, b: mx.equal(_mx(a), _mx(b)),
    "ne": lambda a, b: mx.not_equal(_mx(a), _mx(b)),
    "gt": lambda a, b: mx.greater(_mx(a), _mx(b)),
    "lt": lambda a, b: mx.less(_mx(a), _mx(b)),
    # PT-AL-f: log/exp stability family as named specs (log1p/expm1 keep
    # small-x accuracy, logaddexp is max + log1p(exp(-|a-b|))).
    "cos": mx.cos, "sin": mx.sin, "log": mx.log, "log1p": _log1p,
    "log1p_": _log1p,
    "tan": mx.tan, "tan_": mx.tan,
    "acos": mx.acos, "asin": mx.asin, "atan": mx.atan,
    "acos_": mx.acos, "asin_": mx.asin, "atan_": mx.atan,
    "acosh": mx.acosh, "asinh": mx.asinh, "atanh": mx.atanh,
    "acosh_": mx.acosh, "asinh_": mx.asinh, "atanh_": mx.atanh,
    "atan2": lambda a, b: mx.atan2(_mx(a), _mx(b)),
    "atan2_": lambda a, b: mx.atan2(_mx(a), _mx(b)),
    "arccos": mx.acos, "arcsin": mx.asin, "arctan": mx.atan,
    "arccos_": mx.acos, "arcsin_": mx.asin, "arctan_": mx.atan,
    "arccosh": mx.acosh, "arcsinh": mx.asinh, "arctanh": mx.atanh,
    "arccosh_": mx.acosh, "arcsinh_": mx.asinh, "arctanh_": mx.atanh,
    "arctan2": lambda a, b: mx.atan2(_mx(a), _mx(b)),
    "arctan2_": lambda a, b: mx.atan2(_mx(a), _mx(b)),
    "hypot_": lambda a, b: mx.sqrt(mx.square(_mx(a)) + mx.square(_mx(b))),
    "sinc_": lambda a: mx.where(mx.equal(_mx(a), 0), mx.ones_like(_mx(a)), mx.sin(_mx(a) * math.pi) / (_mx(a) * math.pi)),
    # Elementwise completeness: name aliases, *_ in-place spellings of
    # bound ops, and the remaining composable pure ops.
    "divide": lambda a, b, *k: _mx(a) / _mx(b),
    "divide_": lambda a, b, *k: _mx(a) / _mx(b),
    "true_divide": lambda a, b, *k: _mx(a) / _mx(b),
    "true_divide_": lambda a, b, *k: _mx(a) / _mx(b),
    "multiply": lambda a, b, *k: _mx(a) * _mx(b),
    "multiply_": lambda a, b, *k: _mx(a) * _mx(b),
    "subtract": lambda a, b, *k: _mx(a) - _mx(b),
    "subtract_": lambda a, b, *k: _mx(a) - _mx(b),
    "mul_": lambda a, b, *k: _mx(a) * _mx(b),
    "div_": lambda a, b, *k: _mx(a) / _mx(b),
    "sub_": lambda a, b, *k: _mx(a) - _mx(b),
    "pow_": lambda a, b: mx.power(_mx(a), _mx(b)),
    "ne_": _cmp_ip(mx.not_equal),
    "eq_": _cmp_ip(mx.equal),
    "ge_": _cmp_ip(mx.greater_equal),
    "gt_": _cmp_ip(mx.greater),
    "le_": _cmp_ip(mx.less_equal),
    "lt_": _cmp_ip(mx.less),
    "greater_": _cmp_ip(mx.greater),
    "less_": _cmp_ip(mx.less),
    "not_equal_": _cmp_ip(mx.not_equal),
    "greater_equal": lambda a, b: mx.greater_equal(_mx(a), _mx(b)),
    "greater_equal_": _cmp_ip(mx.greater_equal),
    "less_equal": lambda a, b: mx.less_equal(_mx(a), _mx(b)),
    "less_equal_": _cmp_ip(mx.less_equal),
    "logical_xor": lambda a, b: mx.logical_xor(_mx(a), _mx(b)),
    "logical_xor_": _cmp_ip(mx.logical_xor),
    "isneginf": mx.isneginf, "isposinf": mx.isposinf,
    "bitwise_not": mx.bitwise_invert, "bitwise_not_": mx.bitwise_invert,
    "sqrt_": mx.sqrt, "exp_": mx.exp, "log_": mx.log,
    "log2": mx.log2, "log2_": mx.log2,
    "log10": mx.log10, "log10_": mx.log10,
    "exp2": lambda a: mx.power(2.0, _mx(a)),
    "exp2_": lambda a: mx.power(2.0, _mx(a)),
    "square": mx.square, "square_": mx.square,
    "sin_": mx.sin, "cos_": mx.cos, "sinh_": mx.sinh, "cosh_": mx.cosh,
    "erf_": mx.erf, "neg_": mx.negative, "abs_": mx.abs,
    "floor_": mx.floor, "ceil_": mx.ceil, "round_": mx.round,
    "sign_": mx.sign, "sgn": mx.sign, "sgn_": mx.sign,
    "sigmoid_": mx.sigmoid, "tanh_": mx.tanh,
    "relu_": lambda a, inplace=False: mx.maximum(a, 0.0),
    "relu6": lambda a: mx.clip(_mx(a), 0.0, 6.0),
    "relu6_": lambda a: mx.clip(_mx(a), 0.0, 6.0),
    "absolute": mx.abs, "absolute_": mx.abs,
    "positive": mx.positive,
    "fix": mx.trunc, "fix_": mx.trunc,
    "remainder_": _remainder, "fmod_": _fmod,
    "trunc_": mx.trunc,
    "lerp_": lambda a, b, weight=1.0: _mx(a) + _mx(weight) * (_mx(b) - _mx(a)),
    "cumprod_": lambda a, dim, dtype=None: _maybe_cast(mx.cumprod(a, axis=dim), "cumprod dtype", dtype),
    "clip_": lambda a, min=None, max=None: mx.clip(a, min if min is not None else -float("inf"), max if max is not None else float("inf")),
    "clamp_min": _clamp_min, "clamp_min_": _clamp_min,
    "clamp_max": _clamp_max, "clamp_max_": _clamp_max,
    "logit": _logit, "logit_": _logit,
    "logaddexp2": _logaddexp2,
    "logspace": _logspace,
    "hann_window": _hann_window,
    "pad_sequence": _pad_sequence,
    "to_dense": lambda a: _mx(a),
    "alias_copy": lambda a: _mx(a),
    "copy_": _copy_,
    "empty_strided": _empty_strided,
    "empty_permuted": _empty_permuted,
    "new_empty_strided": _new_empty_strided,
    "broadcast_tensors": _broadcast_tensors,
    "expm1": _expm1, "expm1_": _expm1,
    "logaddexp": _logaddexp,
    "outer": mx.outer, "einsum": lambda *a: mx.einsum(*a),
    "argmax": lambda a, dim=None, keepdim=False: mx.argmax(a, axis=dim, keepdims=keepdim),
    "argmin": lambda a, dim=None, keepdim=False: mx.argmin(a, axis=dim, keepdims=keepdim),
    "take": lambda a, i, dim=None: mx.take(a, _int_index(i, "aten.take"), axis=dim),
    "index_select": lambda a, dim, i: mx.take(a, _int_index(i, "aten.index_select"), axis=dim),
    # index/scatter extras (PT-AL-ag)
    "index_copy": _index_copy, "index_copy_": _index_copy,
    "index_fill": _index_fill, "index_fill_": _index_fill,
    "index_add": _index_add, "index_add_": _index_add,
    "index_put": _index_put, "index_put_": _index_put,
    "index_reduce": _index_reduce, "index_reduce_": _index_reduce,
    "scatter_reduce": _scatter_reduce, "scatter_reduce_": _scatter_reduce,
    "diagonal_scatter": _diagonal_scatter,
    "select_scatter": _select_scatter,
    "slice_scatter": _slice_scatter,
    "segment_reduce": _segment_reduce,
    "gather": lambda a, dim, i: mx.take_along_axis(a, _int_index(i, "aten.gather"), axis=dim),
    "take_along_dim": lambda a, i, dim: mx.take_along_axis(a, _int_index(i, "aten.take_along_dim"), axis=dim),
    "index": _aten_index,
    "tril": lambda a, k=0: mx.tril(a, k), "triu": lambda a, k=0: mx.triu(a, k),
    # padding family (PT-AL-p): mode routing + reflect/replicate/circular
    # contracts; the generic op defers outside torch's rank/pad limits.
    "pad": _pad_torch,
    "constant_pad_nd": lambda a, p, value=0.0: mx.pad(
        _mx(a), _pad_width(a, p), mode="constant", constant_values=value),
    "reflection_pad1d": _reflection_pad_nd,
    "reflection_pad2d": _reflection_pad_nd,
    "reflection_pad3d": _reflection_pad_nd,
    "replication_pad1d": _replication_pad_nd,
    "replication_pad2d": _replication_pad_nd,
    "replication_pad3d": _replication_pad_nd,
    "tile": lambda a, d: mx.tile(a, tuple(d)),
    "repeat": lambda a, *d: mx.tile(a, tuple(d[0]) if len(d) == 1 and isinstance(d[0], (list, tuple)) else tuple(d)),
    "movedim": lambda a, src, dst: mx.moveaxis(a, src, dst),
    "moveaxis": lambda a, src, dst: mx.moveaxis(a, src, dst),
    "swapaxes": lambda a, d0, d1: mx.swapaxes(a, d0, d1),
    "flip": _flip, "rot90": _rot90,
    "abs": mx.abs, "sign": mx.sign,
    # aten.sign/sgn: sign(0)=0 and sign(NaN)=0.0 — sign-bit extraction, not
    # copysign of the value; mx.sign matches both.
    "sgn": mx.sign,
    "maximum": mx.maximum, "minimum": mx.minimum, "fmax": mx.maximum, "fmin": mx.minimum,
    "floor": mx.floor, "ceil": mx.ceil, "round": mx.round, "floor_divide": mx.floor_divide,
    "negative": mx.negative, "isnan": mx.isnan, "isinf": mx.isinf,
    "isposinf": mx.isposinf, "isneginf": mx.isneginf,
    "isfinite": lambda a: mx.logical_not(mx.isinf(a)),
    "linspace": lambda s, e, n, **k: mx.linspace(s, e, n),
    "arange": lambda *a, **k: mx.arange(*a),
    "eye": lambda n, m=None, **k: mx.eye(n, m) if m else mx.eye(n),
    "ge": lambda a, b: mx.greater_equal(_mx(a), _mx(b)),
    "le": lambda a, b: mx.less_equal(_mx(a), _mx(b)),
    "greater": lambda a, b: mx.greater(_mx(a), _mx(b)),
    "less": lambda a, b: mx.less(_mx(a), _mx(b)),
    "logical_and": lambda a, b: mx.logical_and(_mx(a), _mx(b)),
    "bitwise_and": lambda a, b: _bitwise_or_logical(a, b, mx.bitwise_and, mx.logical_and),
    "bitwise_or": lambda a, b: _bitwise_or_logical(a, b, mx.bitwise_or, mx.logical_or),
    "bitwise_xor": lambda a, b: _bitwise_or_logical(a, b, mx.bitwise_xor, mx.bitwise_xor),
    "and_": lambda a, b: _bitwise_or_logical(a, b, mx.bitwise_and, mx.logical_and),
    "or_": lambda a, b: _bitwise_or_logical(a, b, mx.bitwise_or, mx.logical_or),
    "xor": lambda a, b: _bitwise_or_logical(a, b, mx.bitwise_xor, mx.bitwise_xor),
    "bitwise_left_shift": lambda a, b: _bitwise_shift(
        a, b, mx.left_shift, "bitwise_left_shift", False),
    "bitwise_right_shift": lambda a, b: _bitwise_shift(
        a, b, mx.right_shift, "bitwise_right_shift", True),
    "logical_or": lambda a, b: mx.logical_or(_mx(a), _mx(b)),
    "logical_not": lambda a: mx.logical_not(a),
    "invert": lambda a: mx.logical_not(a),
    "clamp": lambda a, min=None, max=None: mx.clip(a, min if min is not None else -float("inf"), max if max is not None else float("inf")),
    "clip": lambda a, min=None, max=None: mx.clip(a, min if min is not None else -float("inf"), max if max is not None else float("inf")),
    "rsub": lambda a, b: _mx(b) - _mx(a),
    "masked_fill": lambda a, m, v: mx.where(_bool_mask(m, "aten.masked_fill"), v, a),
    "masked_fill_": lambda a, m, v: mx.where(_bool_mask(m, "aten.masked_fill_"), v, a),
    "masked_select": _masked_select,
    "nonzero": _nonzero, "nonzero_numpy": _nonzero_numpy,
    "nonzero_static": _nonzero_static,
    "_unique": _unique, "_unique2": _unique2, "unique": _unique_torch,
    "unique_consecutive": _unique_consecutive, "unique_dim": _unique_dim,
    # PT-IDX-b: aten.bincount (embedding-gradient accumulation) — scatter-add
    # into a zeros(minlength..max+1) buffer via array.at[].add.
    "bincount": _bincount,
    "searchsorted": _searchsorted,
    "bucketize": _bucketize,
    "cumsum": lambda a, dim, dtype=None: _maybe_cast(mx.cumsum(a, axis=dim), "cumsum dtype", dtype),
    # scans and order statistics (PT-AL-m); torch.median takes the lower
    # middle element, torch.cummax reports the later tie index, and
    # quantile/nanquantile interpolate on the sorted slice.
    "cumprod": lambda a, dim, dtype=None: _maybe_cast(mx.cumprod(a, axis=dim), "cumprod dtype", dtype),
    "cummax": lambda a, dim: _cumextreme(a, dim, "max"),
    "cummin": lambda a, dim: _cumextreme(a, dim, "min"),
    "logcumsumexp": lambda a, dim: mx.logcumsumexp(a, axis=dim),
    "prod": _prod,
    "amax": _amax,
    "amin": _amin,
    "aminmax": _aminmax,
    "median": lambda a, dim=None, keepdim=False: (
        _median_dim(a, dim, keepdim) if dim is not None else _median(a)),
    "median.dim": lambda a, dim, keepdim=False: _median_dim(a, dim, keepdim),
    "nanmedian": lambda a, dim=None, keepdim=False: (
        _nanmedian_dim(a, dim, keepdim) if dim is not None else
        _median(a, nan_keep=True)),
    "nanmedian.dim": lambda a, dim, keepdim=False: _nanmedian_dim(
        a, dim, keepdim),
    "quantile": lambda a, q, dim=None, keepdim=False,
    interpolation="linear": _quantile(a, q, dim, keepdim, interpolation),
    "nanquantile": lambda a, q, dim=None, keepdim=False,
    interpolation="linear": _quantile(a, q, dim, keepdim, interpolation,
                                      nan_keep=True),
    "std": lambda a, dim=None, correction=None, keepdim=False, dtype=None, **k: _maybe_cast(
        mx.std(a, axis=tuple(dim) if isinstance(dim, (list, tuple)) else dim, keepdims=keepdim),
        "std dtype", dtype),
    # stats + linalg remainder (PT-AL-an): correction-aware moments, topk,
    # svd/some, matrix property ops, and the linalg stragglers.
    "var": lambda a, dim=None, correction=None, keepdim=False, unbiased=None: _var_corr(
        a, dim, correction, keepdim, unbiased),
    "var.correction": lambda a, dim=None, correction=None, keepdim=False: _var_corr(
        a, dim, correction, keepdim),
    "var.dim": lambda a, dim, unbiased=True, keepdim=False: _var_corr(
        a, dim, None, keepdim, unbiased),
    "var_mean": lambda a, dim=None, correction=None, keepdim=False, unbiased=None: (
        _var_mean(a, dim, 1 if unbiased else (0 if unbiased is not None else
                  (1 if correction is None else correction)), keepdim)),
    "var_mean.correction": lambda a, dim=None, correction=None, keepdim=False: _var_mean(
        a, dim, 1 if correction is None else correction, keepdim),
    "var_mean.dim": lambda a, dim, unbiased=True, keepdim=False: _var_mean(
        a, dim, 1 if unbiased else 0, keepdim),
    "std_mean": lambda a, dim=None, correction=None, keepdim=False, unbiased=None: (
        lambda v_m: (mx.sqrt(v_m[0]), v_m[1]))(_var_mean(
            a, dim, 1 if unbiased else (0 if unbiased is not None else
                (1 if correction is None else correction)), keepdim)),
    "std_mean.correction": lambda a, dim=None, correction=None, keepdim=False: (
        lambda v_m: (mx.sqrt(v_m[0]), v_m[1]))(_var_mean(
            a, dim, 1 if correction is None else correction, keepdim)),
    "std.correction": lambda a, dim=None, correction=None, keepdim=False: _std_corr(
        a, dim, correction, keepdim),
    "topk": _topk,
    "svd": lambda a, some=True, compute_uv=True: (
        _svd_some(a, some) if compute_uv else _raise("aten.svd compute_uv=False")),
    "mT": _mT, "mH": _mH, "matrix_H": _mH,
    "numpy_T": lambda a: mx.transpose(_mx(a), list(range(_mx(a).ndim))[::-1]),
    "linalg_matrix_exp": _matrix_exp,
    "linalg_matrix_sqrth": _linalg_matrix_sqrth,
    "linalg_polar": _linalg_polar,
    "linalg_ldl_factor_ex": _ldl_factor,
    "linalg_ldl_solve": _ldl_solve,
    "linalg__powsum": lambda a, p: mx.sum(mx.power(mx.abs(_mx(a)), float(p))),
    "float_power": lambda a, b: mx.power(
        _mx(a), _mx(b) if not isinstance(b, (int, float)) else b).astype(mx.float32),
    "float_power.Tensor_Tensor": lambda a, b: mx.power(_mx(a), _mx(b)).astype(mx.float32),
    "float_power.Tensor_Scalar": lambda a, b: mx.power(_mx(a), b).astype(mx.float32),
    "squeeze_": lambda a, dim=None: mx.squeeze(_mx(a), axis=dim)
        if dim is not None else mx.squeeze(_mx(a)),
    "detach_": lambda a: a,
    "rrelu_with_noise_": lambda a, noise=None, lower=1.0/8.0,
        upper=1.0/3.0, training=False, generator=None: _rrelu(
            a, lower, upper, training),
    "rrelu_with_noise_functional":
        lambda a, noise=None, lower=1.0/8.0, upper=1.0/3.0,
        training=False, generator=None: _rrelu_with_noise(
            a, noise, lower, upper, training),
    "native_group_norm": _native_group_norm,
    "roll": _roll,
    "log_softmax": lambda a, dim=-1, **k: a - mx.log(mx.sum(mx.exp(a), axis=dim, keepdims=True)),
    "normalize": lambda x, p=2, dim=1, eps=1e-12: x / mx.maximum(mx.sum(mx.power(mx.abs(x), p), axis=dim, keepdims=True), eps),
    "norm": _pnorm,
    # the linalg norm family (normalization, grad clipping), PT-NORM-b
    "linalg_vector_norm": lambda a, ord=2, dim=None, keepdim=False, *, dtype=None: _linalg_vector_norm(a, ord, dim, keepdim, dtype),
    "linalg_norm": lambda a, ord=None, dim=None, keepdim=False, *, dtype=None: _linalg_norm(a, ord, dim, keepdim, dtype),
    # solver/decomposition family (PT-AL-o). mx.linalg covers the whole
    # default-contract surface; mode/tolerance variants defer.
    "det": lambda a: mx.linalg.det(_mx(a)),
    "linalg_det": lambda a: mx.linalg.det(_mx(a)),
    "slogdet": lambda a: mx.linalg.slogdet(_mx(a)),
    "linalg_slogdet": lambda a: mx.linalg.slogdet(_mx(a)),
    "inverse": lambda a: mx.linalg.inv(_mx(a)),
    "linalg_inv": lambda a: mx.linalg.inv(_mx(a)),
    "solve": lambda b, a: mx.linalg.solve(_mx(a), _mx(b)),
    "linalg_solve": lambda a, b: mx.linalg.solve(_mx(a), _mx(b)),
    "linalg_solve_triangular": lambda a, b, *, upper, left=True, unitriangular=False: (
        mx.linalg.solve_triangular(_mx(a), _mx(b), upper=upper)
        if left and not unitriangular else
        _raise("aten.linalg_solve_triangular left/unitriangular")),
    "cholesky": lambda a, upper=False: mx.linalg.cholesky(_mx(a), upper=upper),
    "linalg_cholesky": lambda a, upper=False: mx.linalg.cholesky(_mx(a), upper=upper),
    "linalg_qr": _linalg_qr,
    "linalg_svd": _linalg_svd,
    "linalg_lu": _linalg_lu,
    "linalg_pinv": _linalg_pinv,
    "pinverse": lambda a, rcond=1e-15: (
        _linalg_pinv(a) if rcond == 1e-15
        else _raise("aten.pinverse rcond")),
    "linalg_matrix_rank": _linalg_matrix_rank,
    "linalg_eigh": lambda a, UPLO="L": mx.linalg.eigh(_mx(a), UPLO=UPLO),
    "linalg_eigvalsh": lambda a, UPLO="L": mx.linalg.eigvalsh(_mx(a), UPLO=UPLO),
    "linalg_eig": lambda a: mx.linalg.eig(_mx(a)),
    "linalg_eigvals": lambda a: mx.linalg.eigvals(_mx(a)),
    # decomposition extras (PT-AL-af): Householder, LU, solves, ex-variants
    "orgqr": _orgqr,
    "ormqr": _ormqr,
    "linalg_householder_product": _orgqr,
    "_lu_with_info": _lu_factor_ex,
    "lu_unpack": _lu_unpack,
    "lu_solve": lambda b, LU, pivots: _lu_solve_impl(LU, pivots, b),
    "linalg_lu_factor": lambda a, pivot=True:
        _lu_factor_ex(a, pivot, True)[:2],
    "linalg_lu_factor_ex": _lu_factor_ex,
    "linalg_lu_solve": lambda LU, pivots, B, left=True, adjoint=False:
        _lu_solve_impl(LU, pivots, B, adjoint) if left else
        _lu_solve_impl(LU, pivots, _mx(B).mT, not adjoint).mT,
    "triangular_solve": _triangular_solve,
    "cholesky_inverse": _cholesky_inverse,
    "cholesky_solve": _cholesky_solve,
    "linalg_lstsq": _linalg_lstsq,
    "linalg_inv_ex": _linalg_inv_ex,
    "linalg_cholesky_ex": _linalg_cholesky_ex,
    "linalg_solve_ex": _linalg_solve_ex_pair,
    "linalg_svdvals": lambda a: mx.linalg.svd(_mx(a), compute_uv=False),
    "linalg_cond": _linalg_cond,
    "linalg_matrix_norm": lambda a, ord="fro", dim=(-2, -1), keepdim=False:
        _norm_keepdim(_matrix_norm_ord(a, ord, dim), dim, keepdim, _mx(a).ndim),
    "frobenius_norm": lambda a, dim=(-2, -1), keepdim=False:
        mx.sqrt(mx.sum(_mx(a) ** 2, axis=tuple(dim), keepdims=keepdim)),
    "nuclear_norm": lambda a, dim=(-2, -1), keepdim=False:
        _norm_keepdim(_matrix_norm_ord(a, "nuc", dim), dim, keepdim, _mx(a).ndim),
    "logdet": lambda a: mx.where(
        mx.linalg.slogdet(_mx(a))[0] < 0,
        mx.array(float("nan")), mx.linalg.slogdet(_mx(a))[1]),
    "matrix_power": _matrix_power,
    "linalg_matrix_power": _matrix_power,
    "linalg_matmul": lambda a, b: mx.matmul(_mx(a), _mx(b)),
    "linalg_multi_dot": lambda ts: __import__("functools").reduce(
        mx.matmul, [_mx(t) for t in ts]),
    # pairwise distances used in metric learning (PT-PAIR-a)
    "cdist": lambda a, b, p=2.0, compute_mode=None: _cdist(a, b, p, compute_mode),
    "pdist": lambda a, p=2.0: _pdist(a, p),
    # order statistics used in quantile and ranking (PT-PAIR-b)
    "mode": _mode,
    "kthvalue": _kthvalue,
    "cosine_similarity": lambda x1, x2, dim=1, eps=1e-8: mx.sum(_mx(x1) * _mx(x2), axis=dim) / (_l2_clamped(x1, dim, eps) * _l2_clamped(x2, dim, eps)),
    "rms_norm": lambda a, ns, w=None, eps=None: mx.fast.rms_norm(a, _mx(w) if w is not None else None, eps if eps is not None else 1e-6),
    "embedding": lambda w, idx, *a_, **k_: _mx(w)[_int_index(idx, "aten.embedding")],
    "all": lambda a, dim=None, keepdim=False: mx.all(a, axis=tuple(dim) if isinstance(dim, (list, tuple)) else dim, keepdims=keepdim),
    "any": lambda a, dim=None, keepdim=False: mx.any(a, axis=tuple(dim) if isinstance(dim, (list, tuple)) else dim, keepdims=keepdim),
    "count_nonzero": lambda a, dim=None: mx.sum((a != 0).astype(mx.int32), axis=dim),
    "empty": lambda *a, **k: mx.zeros(_shape_of(a, k), dtype=_mx_dtype("empty", k.get("dtype"))),
    "empty_like": lambda a, **k: mx.zeros(a.shape, dtype=_mx_dtype("empty_like", k.get("dtype"), _mx(a).dtype)),
    "new_zeros": lambda a, s, **k: mx.zeros(tuple(s), dtype=_mx_dtype("new_zeros", k.get("dtype"), _mx(a).dtype)),
    "new_ones": lambda a, s, **k: mx.ones(tuple(s), dtype=_mx_dtype("new_ones", k.get("dtype"), _mx(a).dtype)),
    "new_empty": lambda a, s, **k: mx.zeros(tuple(s), dtype=_mx_dtype("new_empty", k.get("dtype"), _mx(a).dtype)),
    "new_full": lambda a, s, v, **k: mx.full(tuple(s), v, dtype=_mx_dtype("new_full", k.get("dtype"), _mx(a).dtype)),
    "scalar_tensor": lambda v, **k: mx.array(v, _mx_dtype("scalar_tensor", k.get("dtype"), mx.int64 if type(v) is int else None)),
    "tensor": lambda d, **k: _mx(d) if isinstance(d, torch.Tensor) else mx.array(np.array(_torch(d)) if isinstance(d, (list, tuple)) else d),
    "as_tensor": lambda d, **k: _mx(d),
    "einsum_fn": mx.einsum,
    # PT-Q61: N-D transforms — torch's axes tuple + norm modes map straight
    # onto mx.fft (norm=None means "backward" in both); s is the shared
    # numpy-style pad/crop. Shifts are axis rolls, no CPU fallback.
    "fft_fftn": lambda a, s=None, dim=None, norm=None: mx.fft.fftn(_mx(a), s, axes=_fft_axes(_mx(a), dim, s), norm=norm or "backward"),
    "fft_ifftn": lambda a, s=None, dim=None, norm=None: mx.fft.ifftn(_mx(a), s, axes=_fft_axes(_mx(a), dim, s), norm=norm or "backward"),
    # PT-AL-x: spectral transforms — aten::stft/istft onto mx.fft
    "stft": _stft,
    "istft": _istft,
    "fft_fftshift": lambda a, dim=None: _fft_roll(_mx(a), dim, +1),
    "fft_ifftshift": lambda a, dim=None: _fft_roll(_mx(a), dim, -1),
    # PT-AL-at: batch/group-norm backward + internal spellings. Eval paths and
    # the two stat-selection rules verified against aten; cudnn/miopen are
    # CUDA/ROCm-only upstream so they follow the documented contract.
    "_native_batch_norm_legit_no_training": lambda x, w, b, rm, rv, mo, e: _bn_legit_no_training(x, w, b, rm, rv, e),
    "_batch_norm_no_update": lambda x, w, b, rm, rv, mo, e: _bn_no_update(x, w, b, rm, rv, e),
    "cudnn_batch_norm": lambda x, w, b, rm, rv, tr, eaf, e: _vendor_batch_norm(x, w, b, rm, rv, tr, e, n_out=4),
    "miopen_batch_norm": lambda x, w, b, rm, rv, tr, eaf, e: _vendor_batch_norm(x, w, b, rm, rv, tr, e, n_out=3),
    "cudnn_batch_norm_backward": lambda x, g, w, rm, rv, sm, sv, e, res: _vendor_bn_bwd(x, g, w, rm, rv, sm, sv, e),
    "miopen_batch_norm_backward": lambda x, g, w, rm, rv, sm, sv, e: _vendor_bn_bwd(x, g, w, rm, rv, sm, sv, e),
    "batch_norm_backward": lambda g, x, w, rm, rv, sm, sv, u, e, m, res: _batch_norm_backward(g, x, w, rm, rv, sm, sv, u, e, m),
    "native_group_norm_backward": lambda g, x, mu, rs, w, N, C, HW, grp, m: _native_group_norm_backward(g, x, mu, rs, w, N, C, HW, grp, m),
    # PT-AL-au: grid sampler family — generic-D helper; mask[1] is ignored
    # upstream (grad_grid is always returned).
    "grid_sampler_2d": lambda x, g, m, p, a: _grid_sampler(x, g, m, p, a),
    "grid_sampler_3d": lambda x, g, m, p, a: _grid_sampler(x, g, m, p, a),
    "grid_sampler_2d_backward": lambda g, x, gr, m, p, a, om: _grid_sampler(
        x, gr, m, p, a, g=g, mask=(om[0], True)),
    "grid_sampler_3d_backward": lambda g, x, gr, m, p, a, om: _grid_sampler(
        x, gr, m, p, a, g=g, mask=(om[0], True)),
    "_add_relu": lambda a, b, alpha=1: mx.maximum(_mx(a) + alpha * _mx(b), 0),
    "_add_relu_": lambda a, b, alpha=1: mx.maximum(_mx(a) + alpha * _mx(b), 0),
    "_chunk_cat": lambda ts, dim, nc: _chunk_cat(ts, dim, nc),
    # mutation/write spellings + arithmetic stragglers (PT-AL-al). The
    # bridge models in-place writes functionally; each `*_` spelling
    # shares its functional twin's lowering.
    "add_": lambda a, b, alpha=1: _mx(a) + _mx(b) * alpha,
    "fill": _fill, "fill_": _fill,
    "zero": lambda a: mx.zeros_like(_mx(a)),
    "zero_": lambda a: mx.zeros_like(_mx(a)),
    "copy": _copy_out,
    "float_power_": _float_power_inplace,
    "floor_divide_": lambda a, b: mx.floor_divide(_mx(a), _mx(b)),
    "gcd": lambda a, b: _gcd_lcm(a, b, "gcd", "gcd"),
    "gcd_": lambda a, b: _gcd_lcm(a, b, "gcd", "gcd"),
    "lcm": lambda a, b: _gcd_lcm(a, b, "lcm", "lcm"),
    "lcm_": lambda a, b: _gcd_lcm(a, b, "lcm", "lcm"),
    "cosh": mx.cosh, "sinh": mx.sinh,
    "not_equal": lambda a, b: mx.not_equal(_mx(a), _mx(b)),
    "bitwise_and_": lambda a, b: _bitwise_or_logical(
        a, b, mx.bitwise_and, mx.logical_and),
    "bitwise_or_": lambda a, b: _bitwise_or_logical(
        a, b, mx.bitwise_or, mx.logical_or),
    "bitwise_xor_": lambda a, b: _bitwise_or_logical(
        a, b, mx.bitwise_xor, mx.logical_xor),
    "bitwise_left_shift_": lambda a, b: _bitwise_shift(
        a, b, mx.left_shift, "bitwise_left_shift", False),
    "bitwise_right_shift_": lambda a, b: _bitwise_shift(
        a, b, mx.right_shift, "bitwise_right_shift", True),
    # in-place logical ops cast the bool result back to self dtype
    # (aten writes 1.0/0.0 into a float dst, not a bool tensor).
    "logical_and_": lambda a, b: mx.logical_and(_mx(a), _mx(b)).astype(
        _mx(a).dtype),
    "logical_or_": lambda a, b: mx.logical_or(_mx(a), _mx(b)).astype(
        _mx(a).dtype),
    "logical_not_": lambda a: mx.logical_not(_mx(a)).astype(
        _mx(a).dtype),
    "clamp_": lambda a, min=None, max=None: mx.clip(
        _mx(a), min if min is not None else -float("inf"),
        max if max is not None else float("inf")),
    "conj_physical_": _conj,
    "cumsum_": lambda a, dim, dtype=None: _maybe_cast(
        mx.cumsum(_mx(a), axis=dim), "cumsum dtype", dtype),
    "gelu_": lambda a, approximate="none":
        _gelu_tanh(_mx(a)) if approximate == "tanh" else
        0.5 * _mx(a) * (1.0 + mx.erf(_mx(a) / math.sqrt(2.0))),
    "silu_": lambda a, **k: _mx(a) * mx.sigmoid(_mx(a)),
    "mish_": _mish,
    "negative_": mx.negative,
    "t_": lambda a: mx.transpose(_mx(a)) if _mx(a).ndim <= 2
        else _raise("t_ on >2-D input"),
    "transpose_": lambda a, d0, d1: mx.transpose(
        _mx(a), axes=_perm_swap(_mx(a), d0, d1)),
    "tril_": lambda a, k=0: mx.tril(_mx(a), k),
    "triu_": lambda a, k=0: mx.triu(_mx(a), k),
    "unsqueeze_": lambda a, d: mx.expand_dims(_mx(a), axis=d),
    "as_strided": lambda a, size, stride, storage_offset=None:
        mx.as_strided(_mx(a), tuple(size), tuple(stride),
                      int(storage_offset or 0)),
    "as_strided_": lambda a, size, stride, storage_offset=None:
        mx.as_strided(_mx(a), tuple(size), tuple(stride),
                      int(storage_offset or 0)),
    "as_strided_scatter": _as_strided_scatter,
    # PT-AL-as: upsample internals, embedding-bag backwards, foreach/fused.
    # .vec overloads arrive with a scale_factors list in the first scale slot.
    "_upsample_nearest_exact1d": lambda a, os=None, s=None: _nx_upsample(
        a, 1, list(os) if os is not None else None,
        list(s) if isinstance(s, (list, tuple)) else [s]),
    "_upsample_nearest_exact2d": lambda a, os=None, s1=None, s2=None: _nx_upsample(
        a, 2, list(os) if os is not None else None,
        list(s1) if isinstance(s1, (list, tuple)) else [s1, s2]),
    "_upsample_nearest_exact3d": lambda a, os=None, s1=None, s2=None, s3=None: _nx_upsample(
        a, 3, list(os) if os is not None else None,
        list(s1) if isinstance(s1, (list, tuple)) else [s1, s2, s3]),
    "_upsample_nearest_exact1d_backward": lambda g, os, ins, s=None: _nx_backward(
        g, 1, list(os), list(ins), list(s) if isinstance(s, (list, tuple)) else [s]),
    "_upsample_nearest_exact2d_backward": lambda g, os, ins, s1=None, s2=None: _nx_backward(
        g, 2, list(os), list(ins), list(s1) if isinstance(s1, (list, tuple)) else [s1, s2]),
    "_upsample_nearest_exact3d_backward": lambda g, os, ins, s1=None, s2=None, s3=None: _nx_backward(
        g, 3, list(os), list(ins), list(s1) if isinstance(s1, (list, tuple)) else [s1, s2, s3]),
    "_upsample_bilinear2d_aa": lambda a, os=None, align=False, s1=None, s2=None: _aa_upsample(
        a, list(os) if os is not None else None, align,
        list(s1) if isinstance(s1, (list, tuple)) else [s1, s2], "bilinear"),
    "_upsample_bicubic2d_aa": lambda a, os=None, align=False, s1=None, s2=None: _aa_upsample(
        a, list(os) if os is not None else None, align,
        list(s1) if isinstance(s1, (list, tuple)) else [s1, s2], "bicubic"),
    "_upsample_lanczos2d_aa": lambda a, os=None, align=False, s1=None, s2=None: _aa_upsample(
        a, list(os) if os is not None else None, align,
        list(s1) if isinstance(s1, (list, tuple)) else [s1, s2], "lanczos"),
    "_upsample_bilinear2d_aa_backward": lambda g, os, ins, align, s1=None, s2=None: _aa_backward(
        g, list(os), list(ins), align,
        list(s1) if isinstance(s1, (list, tuple)) else [s1, s2], "bilinear"),
    "_upsample_bicubic2d_aa_backward": lambda g, os, ins, align, s1=None, s2=None: _aa_backward(
        g, list(os), list(ins), align,
        list(s1) if isinstance(s1, (list, tuple)) else [s1, s2], "bicubic"),
    "_upsample_lanczos2d_aa_backward": lambda g, os, ins, align, s1=None, s2=None: _aa_backward(
        g, list(os), list(ins), align,
        list(s1) if isinstance(s1, (list, tuple)) else [s1, s2], "lanczos"),
    "_embedding_bag_backward": lambda g, idx, off, o2b, bs, mi, nw, sgf, mode, sparse, psw=None, pidx=-1: (
        _raise("sparse embedding_bag_backward") if sparse else
        _ebag_dense_bwd(g, idx, o2b, bs, mi, nw, sgf, mode, psw, pidx)),
    "_embedding_bag_dense_backward": lambda *a: _ebag_dense_bwd(*a),
    "_embedding_bag_per_sample_weights_backward": lambda *a: _ebag_psw_bwd(*a),
    "_foreach_addcdiv": lambda s, t1, t2, v=1: _foreach_term(s, t1, t2, v, "div"),
    "_foreach_addcdiv_": lambda s, t1, t2, v=1: _foreach_term(s, t1, t2, v, "div"),
    "_foreach_addcmul": lambda s, t1, t2, v=1: _foreach_term(s, t1, t2, v, "mul"),
    "_foreach_addcmul_": lambda s, t1, t2, v=1: _foreach_term(s, t1, t2, v, "mul"),
    "_foreach_norm": lambda *a, **k: _fe_norm(*a, **k),
    "_fused_adam_": lambda s, g, m, v, mv, st, **k: _fused_adam_common(
        s, g, m, v, mv, st, k["lr"], k["beta1"], k["beta2"],
        k["weight_decay"], k["eps"], k["amsgrad"], k["maximize"],
        k.get("grad_scale"), k.get("found_inf")),
    "_fused_adamw_": lambda s, g, m, v, mv, st, **k: _fused_adam_common(
        s, g, m, v, mv, st, k["lr"], k["beta1"], k["beta2"],
        k["weight_decay"], k["eps"], k["amsgrad"], k["maximize"],
        k.get("grad_scale"), k.get("found_inf"), adamw=True),
    "_fused_dropout": lambda *a, **k: _fused_dropout(*a, **k),
    "_amp_foreach_non_finite_check_and_unscale_": lambda *a: _amp_unscale(*a),

    # ------------------------------------------------------------------
    # PT-AL-ar: metadata, asserts, aliases and internal compute spellings
    # ------------------------------------------------------------------
    "dim": lambda a: _mx(a).ndim,
    "stride": lambda a, dim=None: (_contig_strides(_mx(a).shape)
                                   if dim is None else
                                   _contig_strides(_mx(a).shape)[dim]),
    "storage_offset": lambda a: 0,
    "is_contiguous": lambda a, memory_format=0: True,
    "is_complex": lambda a: _mx(a).dtype == getattr(mx, "complex64", None),
    "is_same_size": lambda a, b: tuple(_mx(a).shape) == tuple(_mx(b).shape),
    "is_non_overlapping_and_dense": lambda a: True,
    "is_pinned": lambda a, device=None: False,
    "pin_memory": lambda a, device=None: _mx(a),
    "_pin_memory": lambda a, device=None: _mx(a),
    "dense_dim": lambda a: _mx(a).ndim,
    "sparse_dim": lambda a: 0,
    "is_strides_like_format": lambda a, memory_format: False,
    "sym_numel": lambda a: _mx(a).size,
    "sym_size": lambda a, dim=None: (list(_mx(a).shape) if dim is None
                                     else _mx(a).shape[dim]),
    "sym_stride": lambda a, dim=None: (_contig_strides(_mx(a).shape)
                                       if dim is None else
                                       _contig_strides(_mx(a).shape)[dim]),
    "sym_storage_offset": lambda a: 0,
    "sym_constrain_range": lambda size, min=None, max=None: _sym_constrain(
        size, min, max),
    "sym_constrain_range_for_size": lambda size, min=None, max=None:
        _sym_constrain(size, min, max),
    "_functional_sym_constrain_range": _func_sym_constrain,
    "_functional_sym_constrain_range_for_size": _func_sym_constrain,
    "_assert_scalar": _assert_scalar,
    "_assert_tensor_metadata": _assert_tensor_metadata,
    "_assert_async": _assert_async,
    "_functional_assert_async": _functional_assert_async,
    "lift": lambda a: _mx(a),
    "_local_scalar_dense": _local_scalar_dense,
    "_list_to_tensor": lambda a: mx.array(list(a), mx.int64),
    "_reshape_alias": lambda a, size, stride=None: mx.reshape(
        _mx(a), tuple(int(s) for s in size)),
    "_reshape_copy": lambda a, size: mx.reshape(
        _mx(a), tuple(int(s) for s in size)),
    "_unsafe_index": _aten_index,
    "_unsafe_index_put": _index_put,
    "_unsafe_masked_index": _unsafe_masked_index,
    "_unsafe_masked_index_put_accumulate": _unsafe_masked_index_put_accumulate,
    "__and__": lambda a, b: _bitwise_or_logical(
        a, b, mx.bitwise_and, mx.logical_and),
    "__or__": lambda a, b: _bitwise_or_logical(
        a, b, mx.bitwise_or, mx.logical_or),
    "__xor__": lambda a, b: _bitwise_or_logical(
        a, b, mx.bitwise_xor, mx.bitwise_xor),
    "__iand__": lambda a, b: _bitwise_or_logical(
        a, b, mx.bitwise_and, mx.logical_and),
    "__ior__": lambda a, b: _bitwise_or_logical(
        a, b, mx.bitwise_or, mx.logical_or),
    "__ixor__": lambda a, b: _bitwise_or_logical(
        a, b, mx.bitwise_xor, mx.bitwise_xor),
    "__lshift__": lambda a, b: _bitwise_shift(
        a, b, mx.left_shift, "__lshift__", False),
    "__rshift__": lambda a, b: _bitwise_shift(
        a, b, mx.right_shift, "__rshift__", True),
    "__ilshift__": lambda a, b: _bitwise_shift(
        a, b, mx.left_shift, "__ilshift__", False),
    "__irshift__": lambda a, b: _bitwise_shift(
        a, b, mx.right_shift, "__irshift__", True),
    "_print": lambda s: print(s),
    "_linalg_det": _linalg_det,
    "_linalg_eigh": _linalg_eigh,
    "_linalg_eigvals": _linalg_eigvals,
    "_linalg_slogdet": _linalg_slogdet,
    "_linalg_solve_ex": _linalg_solve_ex,
    "_linalg_svd": _linalg_svd_internal,
    "_fft_c2c": _fft_c2c,
    "_fft_c2r": _fft_c2r,
    "_fft_r2c": _fft_r2c,
    "_addmm_activation": _addmm_activation,
    "_masked_scale": lambda a, mask, scale: mx.where(
        _mx(mask) != 0, _mx(a) * float(scale),
        mx.array(0, _mx(a).dtype)),
    "_prelu_kernel": _prelu_kernel,
    "_prelu_kernel_backward": _prelu_kernel_backward,
    "_int_mm": _int_mm,
    "_foreach_mm": _foreach_mm,
    "_fused_rms_norm": _fused_rms_norm,
    "_fused_rms_norm_backward": _fused_rms_norm_backward,
    "_standard_gamma": _standard_gamma,
    "_histogramdd_bin_edges": _histogramdd_bin_edges,
    "_histogramdd_from_bin_cts": _histogramdd_from_bin_cts,
    "_histogramdd_from_bin_tensors": _histogramdd_from_bin_tensors,
    "_segment_reduce_backward": _segment_reduce_backward,
}

def _bn_channel_view(v, ndim):
    # (C,) running/affine stats -> (1, C, 1, ...) broadcast shape
    return mx.reshape(_mx(v), [1, -1] + [1] * (ndim - 2))


def _bn_eval_out(x, w, b, rm, rv, eps):
    # out = (x - running_mean) * rsqrt(running_var + eps) * w + b
    x = _mx(x)
    y = (x - _bn_channel_view(rm, x.ndim)) * mx.rsqrt(_bn_channel_view(rv, x.ndim) + eps)
    if w is not None:
        y = y * _bn_channel_view(w, x.ndim)
    if b is not None:
        y = y + _bn_channel_view(b, x.ndim)
    return y


def _bn_legit_no_training(x, w, b, rm, rv, eps):
    x = _mx(x)
    z = mx.zeros((0,), x.dtype)
    return (_bn_eval_out(x, w, b, rm, rv, eps), z, z)


def _bn_no_update(x, w, b, rm, rv, eps):
    # aten: eval-only spelling; empty saves + an empty uint8 reserve
    if rm is None or rv is None:
        raise RuntimeError("running_mean must be defined in evaluation mode")
    x = _mx(x)
    z = mx.zeros((0,), x.dtype)
    return (_bn_eval_out(x, w, b, rm, rv, eps), z, z, mx.zeros((0,), mx.uint8))


def _vendor_batch_norm(x, w, b, rm, rv, training, eps, n_out):
    # cudnn_batch_norm returns a 4-tuple (reserve last); miopen returns 3.
    x = _mx(x)
    if not training:
        if rm is None or rv is None:
            raise RuntimeError("running_mean must be defined in evaluation mode")
        z = mx.zeros((0,), x.dtype)
        res = _bn_eval_out(x, w, b, rm, rv, eps)
        return (res, z, z, mx.zeros((0,), mx.uint8)) if n_out == 4 else (res, z, z)
    if rm is not None or rv is not None:
        # training updates the running stats in place upstream — an a! arg
        # mutation this table cannot model, so it defers.
        _raise("cudnn/miopen_batch_norm training running-stat update")
    red = tuple(d for d in range(x.ndim) if d != 1)
    mean = mx.mean(x, axis=red)
    istd = mx.rsqrt(mx.var(x, axis=red) + eps)
    y = (x - _bn_channel_view(mean, x.ndim)) * _bn_channel_view(istd, x.ndim)
    if w is not None:
        y = y * _bn_channel_view(w, x.ndim)
    if b is not None:
        y = y + _bn_channel_view(b, x.ndim)
    return (y, mean, istd, mx.zeros((0,), mx.uint8)) if n_out == 4 else (y, mean, istd)


def _bn_bwd_core(gout, x, w, mean, istd, training):
    # dw/db reduce over every dim but the channel dim 1; dx follows the
    # training (batch-stat) or eval (running-stat) formula.
    x, g = _mx(x), _mx(gout)
    cv = lambda v: _bn_channel_view(v, x.ndim)
    xhat = (x - cv(mean)) * cv(istd)
    ww = cv(w) if w is not None else 1.0
    red = tuple(d for d in range(x.ndim) if d != 1)
    if training:
        mg = mx.mean(g, axis=red, keepdims=True)
        mgx = mx.mean(g * xhat, axis=red, keepdims=True)
        dx = ww * cv(istd) * (g - mg - xhat * mgx)
    else:
        dx = g * ww * cv(istd)
    return dx, mx.sum(g * xhat, axis=red), mx.sum(g, axis=red)


def _batch_norm_backward(gout, x, w, rm, rv, sm, sv, update, eps, output_mask):
    # aten: update selects save stats (training formula), otherwise the
    # running stats (eval formula) — save stats are ignored when update=0.
    if update:
        mean, istd = sm, sv
    else:
        mean = rm
        istd = mx.rsqrt(_mx(rv) + eps)
    dx, dw, db = _bn_bwd_core(gout, x, w, mean, istd, update)
    mask = tuple(output_mask) if output_mask is not None else (True, True, True)
    return (dx if mask[0] else None, dw if mask[1] else None, db if mask[2] else None)


def _vendor_bn_bwd(x, gout, w, rm, rv, sm, sv, eps):
    # cudnn/miopen take save stats when the forward ran in training.
    if sm is not None and sv is not None:
        return _bn_bwd_core(gout, x, w, sm, sv, True)
    return _bn_bwd_core(gout, x, w, rm, mx.rsqrt(_mx(rv) + eps), False)


def _native_group_norm_backward(gout, x, mean, rstd, w, N, C, HxW, group, output_mask):
    # per-(N, group) stats over C/group * HxW; same LN-style dx formula.
    g, x = _mx(gout), _mx(x)
    N, C, HxW, group = int(N), int(C), int(HxW), int(group)
    Cg = C // group
    xr = mx.reshape(x, (N, group, Cg, HxW))
    gr = mx.reshape(g, (N, group, Cg, HxW))
    mu = mx.reshape(_mx(mean), (N, group, 1, 1))
    rs = mx.reshape(_mx(rstd), (N, group, 1, 1))
    xhat = (xr - mu) * rs
    gw = gr if w is None else gr * mx.reshape(_mx(w), (1, group, Cg, 1))
    dx = rs * (gw - mx.mean(gw, axis=(2, 3), keepdims=True)
               - xhat * mx.mean(gw * xhat, axis=(2, 3), keepdims=True))
    dx = mx.reshape(dx, x.shape)
    xhat_f = mx.reshape(xhat, (N, C, HxW))
    gf = mx.reshape(g, (N, C, HxW))
    dw = mx.sum(gf * xhat_f, axis=(0, 2))
    db = mx.sum(gf, axis=(0, 2))
    mask = tuple(output_mask) if output_mask is not None else (True, True, True)
    return (dx if mask[0] else None, dw if mask[1] else None, db if mask[2] else None)

# --- grid sampler + fused add/relu + chunk cat (PT-AL-au) ----------------------

def _gs_reflect_pos(pos, lo, hi):
    # aten reflect_coordinates on the CONTINUOUS position: triangle-wave
    # fold about [lo, hi]. Aligned bounds are (0, s-1); unaligned (-0.5,
    # s-0.5). Returns (reflected pos, segment sign for the grad).
    span = hi - lo
    if span <= 0:
        return mx.zeros_like(pos), mx.zeros_like(pos)
    d = mx.abs(pos - lo)
    extra = mx.remainder(d, span)
    flips = mx.floor(d / span)
    odd = mx.remainder(flips, 2) == 1
    out = mx.where(odd, hi - extra, lo + extra)
    return out, mx.where(odd, -1.0, 1.0)


def _gs_corners(pos, size, mode):
    # per-axis taps: list of (int offset array, weight array, dweight/dpos)
    if mode == 0:  # bilinear
        lo = mx.floor(pos)
        fr = pos - lo
        one = mx.ones_like(fr)
        return [(lo, 1.0 - fr, -one), (lo + 1, fr, one)]
    if mode == 1:  # nearest: round half to even (aten lrint)
        z = mx.zeros_like(pos)
        o = mx.ones_like(pos)
        return [(mx.round(pos), o, z)]
    # bicubic: Keys convolution kernel, a = -0.75 (aten's cubic_interp1d)
    A = -0.75
    base = mx.floor(pos)
    t = pos - base
    out = []
    for k in (-1, 0, 1, 2):
        d = t - k
        ad = mx.abs(d)
        ad2, ad3 = ad * ad, ad * ad * ad
        w = mx.where(ad <= 1, (A + 2) * ad3 - (A + 3) * ad2 + 1,
                     A * ad3 - 5 * A * ad2 + 8 * A * ad - 4 * A)
        w = mx.where(ad >= 2, mx.zeros_like(w), w)
        dw = mx.where(ad <= 1, 3 * (A + 2) * ad2 - 2 * (A + 3) * ad,
                      3 * A * ad2 - 10 * A * ad + 8 * A)
        dw = mx.where(ad >= 2, mx.zeros_like(dw), dw) * mx.sign(d)
        out.append((base + k, w, dw))
    return out


def _grid_sampler(x, grid, mode, pad, align, g=None, mask=(True, True)):
    x, grid = _mx(x), _mx(grid)
    nd = x.ndim - 2
    if mode == 2 and nd != 2:
        _raise("grid_sampler bicubic 3d")
    N, C = x.shape[0], x.shape[1]
    S = [x.shape[2 + d] for d in range(nd)]
    out_sp = tuple(grid.shape[1:1 + nd])
    pos = []
    for d in range(nd):
        gc = grid[..., nd - 1 - d]  # aten: grid[...,0] is the last spatial axis
        s = S[d]
        pos.append((gc + 1.0) * (s - 1) * 0.5 if align
                   else ((gc + 1.0) * s - 1.0) * 0.5)
    # bicubic leaves the coordinate raw: resolve_cubic_taps folds each tap
    # index instead, and its grid grad is the unnormalize scale alone.
    rsign = None
    if pad != 0 and mode != 2:
        rsign = []
        for d in range(nd):
            s = S[d]
            sg = mx.ones_like(pos[d])
            if pad == 2:
                lo, hi = (0.0, s - 1.0) if align else (-0.5, s - 0.5)
                sg = mx.where(pos[d] - lo < 0.0, -1.0, 1.0)
                pos[d], pr = _gs_reflect_pos(pos[d], lo, hi)
                sg = sg * pr
            pos[d] = mx.clip(pos[d], 0.0, s - 1.0)
            # clip_coordinates_set_grad counts the borders as out of bounds:
            # a coordinate on the rim reports zero grid grad.
            edge = (pos[d] > 0.0) & (pos[d] < s - 1.0)
            rsign.append(sg * mx.astype(edge, x.dtype))
    taps = [_gs_corners(pos[d], S[d], mode) for d in range(nd)]
    stot = 1
    for s in S:
        stot *= s
    strides = []
    acc = 1
    for s in reversed(S):
        strides.append(acc)
        acc *= s
    strides = list(reversed(strides))
    xflat = x.reshape(N * C * stot)
    base = mx.arange(N * C, dtype=mx.int64) * stot
    base = base.reshape((N, C) + (1,) * nd)
    g_m = _mx(g) if g is not None else None
    combos = [[(d, k, off, w, dw)
               for k, (off, w, dw) in enumerate(taps[d])]
              for d in range(nd)]
    out = None
    g_in = None
    g_grid = [None] * nd if (g is not None and mask[1]) else None
    for combo in itertools.product(*combos):
        flat = mx.zeros((N,) + out_sp, dtype=mx.int64)
        w = mx.ones((N,) + out_sp, dtype=x.dtype)
        dw_term = [mx.ones((N,) + out_sp, dtype=x.dtype) for _ in range(nd)]
        combo_valid = None
        for d, k, off, wt, dwt in combo:
            ii = mx.astype(off, mx.int64)
            if pad == 0:
                valid = (ii >= 0) & (ii < S[d])
                mi = mx.clip(ii, 0, S[d] - 1)
            elif pad == 2 and mode == 2:
                # bicubic resolves each tap through compute_coordinates too:
                # the same triangle fold + clip, in index space.
                lo, hi = (0.0, S[d] - 1.0) if align else (-0.5, S[d] - 0.5)
                mi = mx.astype(_gs_reflect_pos(
                    mx.astype(ii, x.dtype), lo, hi)[0], mx.int64)
                mi = mx.clip(mi, 0, S[d] - 1)
                valid = None
            else:
                valid = None
                mi = mx.clip(ii, 0, S[d] - 1)
            flat = flat + mi * strides[d]
            wtd = mx.astype(wt, x.dtype)
            dwd = mx.astype(dwt, x.dtype)
            if valid is not None:
                vm = mx.astype(valid, x.dtype)
                wtd = wtd * vm
                dwd = dwd * vm
                combo_valid = valid if combo_valid is None else (
                    combo_valid & valid)
            w = w * wtd
            for e in range(nd):
                dw_term[e] = dw_term[e] * (dwd if e == d else wtd)
        fidx = base + flat.reshape((N, 1) + out_sp)
        vals = mx.take(xflat, fidx.reshape(-1)).reshape((N, C) + out_sp)
        # zero-pad: an out-of-bounds tap gathers the clamped edge value and
        # multiplies by a zero weight -> NaN*0. Select the contribution out
        # instead, matching aten's skipped tap.
        if combo_valid is not None:
            vals = mx.where(
                combo_valid.reshape((N, 1) + out_sp), vals,
                mx.zeros_like(vals))
        wc = w.reshape((N, 1) + out_sp)
        if g is None:
            part = vals * wc
            out = part if out is None else out + part
        else:
            if mask[0]:
                gi_flat = mx.zeros((N * C * stot,), dtype=x.dtype)
                gi_flat = gi_flat.at[fidx.reshape(-1)].add(
                    (g_m * wc).reshape(-1))
                g_in = gi_flat if g_in is None else g_in + gi_flat
            if g_grid is not None:
                for d in range(nd):
                    term = (g_m * vals * dw_term[d].reshape(
                        (N, 1) + out_sp)).sum(axis=1)
                    g_grid[d] = term if g_grid[d] is None else g_grid[d] + term
    if g is None:
        return out
    if g_grid is not None:
        for d in range(nd):
            s = S[d]
            scale = (s - 1) * 0.5 if align else s * 0.5
            fct = scale * rsign[d] if rsign is not None else scale
            g_grid[d] = g_grid[d] * fct
        gg = mx.stack(g_grid[::-1], axis=-1)
    else:
        gg = None
    gi = g_in.reshape(x.shape) if (g_in is not None and mask[0]) else None
    return (gi, gg)


def _chunk_cat(tensors, dim, num_chunks):
    # aten._chunk_cat: pad each tensor along `dim` to a multiple of
    # num_chunks, split into num_chunks, then for chunk j concatenate the
    # (flattened) j-th chunk of every tensor along a single trailing axis.
    ts = [_mx(t) for t in tensors]
    dim = dim % ts[0].ndim
    nc = int(num_chunks)
    parts = []
    for t in ts:
        s = t.shape
        cs = -(-s[dim] // nc)
        pad = nc * cs - s[dim]
        post = 1
        for d in s[dim + 1:]:
            post *= d
        if pad:
            t = mx.pad(t, [(0, 0)] * dim + [(0, pad)] + [(0, 0)] * (t.ndim - dim - 1))
        t = t.reshape(s[:dim] + (nc, cs) + s[dim + 1:])
        parts.append(t.reshape(s[:dim] + (nc, cs * post)))
    return mx.concatenate(parts, axis=-1)

def _aa_axis_w(n, out, mode, align, scale=None):
    # torch's anti-aliased resample for one spatial axis: filter stretched by
    # max(1, step) on downscale, taps weighted by filter((j-pos)*min(1,1/step))
    # over in-range positions only, then row-normalized (torch's aa kernel).
    # Returns idx (out, T) int32 and w (out, T) f32.
    if align:
        step = (n - 1) / (out - 1) if out > 1 else 0.0
    else:
        step = 1.0 / scale if scale and scale > 0 else n / out
    # aten's aa kernel keeps half-pixel centers even under align_corners;
    # align only changes the step.
    pos = (np.arange(out) + 0.5) * step - 0.5
    rad = {"bilinear": 1.0, "bicubic": 2.0, "lanczos": 3.0}[mode]
    sup = rad * max(step, 1.0)
    iscale = min(1.0, 1.0 / step) if step > 0 else 1.0
    lo = np.floor(pos - sup).astype(np.int64)
    hi = np.ceil(pos + sup).astype(np.int64)
    j = np.arange(lo.min(), hi.max())              # shared tap window
    idx = np.clip(j[None, :], 0, n - 1)
    d = (j[None, :] - pos[:, None]) * iscale
    inb = (j[None, :] >= 0) & (j[None, :] < n)
    if mode == "bilinear":
        w = np.maximum(0.0, 1.0 - np.abs(d))
    elif mode == "bicubic":
        # the aa path uses the a=-0.5 cubic (verified vs aten), not the
        # a=-0.75 Keys kernel of plain upsample_bicubic2d.
        a, ad = -0.5, np.abs(d)
        d2, d3 = ad * ad, ad * ad * ad
        w = np.where(ad <= 1.0, (a + 2) * d3 - (a + 3) * d2 + 1,
                     a * d3 - 5 * a * d2 + 8 * a * ad - 4 * a)
        w = np.where(ad < 2.0, w, 0.0)
    else:
        sd, sa = np.sinc(d), np.sinc(d / 3.0)
        w = np.where(np.abs(d) < 3.0, sd * sa, 0.0)
    w = np.where(inb, w, 0.0)
    wsum = w.sum(axis=1, keepdims=True)
    w = np.where(wsum > 0, w / np.maximum(wsum, 1e-30), 0.0)
    return idx.astype(np.int32), w.astype(np.float32)


def _aa_axis(x, axis, out, mode, align, scale=None):
    idx, w = _aa_axis_w(x.shape[axis], out, mode, align, scale)
    idx = mx.array(idx); w = mx.array(w)
    shp = [1] * x.ndim
    shp[axis] = out
    acc = None
    for t in range(idx.shape[1]):
        tk = mx.take(x, mx.take(idx, t, axis=1), axis=axis)
        wt = mx.reshape(mx.take(w, t, axis=1), shp)
        acc = tk * wt if acc is None else acc + tk * wt
    return acc


def _aa_axis_bwd(g, axis, n, mode, align, scale=None):
    # Transpose of the aa gather: idx is the shared (T,) window, so every
    # (row, tap) pair scatters w[i,t]*g[i] to position idx[t].
    out = g.shape[axis]
    idx, w = _aa_axis_w(n, out, mode, align, scale)
    gm = mx.moveaxis(g, axis, 0)
    rest = gm.shape[1:]
    rp = int(np.prod(rest))
    acc = mx.zeros((n, rp), dtype=mx.float32)
    gf = mx.reshape(gm, (out, rp)).astype(mx.float32)
    v = mx.reshape(mx.array(w)[:, :, None] * gf[:, None, :], (-1, rp))
    acc = acc.at[mx.array(np.tile(idx[0], out))].add(v)
    return mx.moveaxis(mx.reshape(acc.astype(g.dtype), (n,) + rest), 0, axis)


def _nx_idx(n, out, scale=None):
    # nearest_exact picks the half-pixel center floor((i+.5)*in/out), unlike
    # legacy nearest's floor(i*in/out).
    step = 1.0 / scale if scale and scale > 0 else n / out
    return mx.clip(mx.floor((mx.arange(out, dtype=mx.float32) + 0.5) * step)
                   .astype(mx.int32), 0, n - 1)


def _nx_sizes(x, nd, out_size, scales):
    if out_size is not None:
        return [int(s) for s in out_size]
    if all(s is not None for s in scales):
        return [int(np.floor(x.shape[2 + i] * scales[i])) for i in range(nd)]
    return _raise("nearest_exact size")


def _nx_upsample(a, nd, out_size, scales):
    x = _mx(a)
    scales = [float(np.ravel(s)[0]) if s is not None else None for s in scales]
    sizes = _nx_sizes(x, nd, out_size, scales)
    for i, o in enumerate(sizes):
        x = mx.take(x, _nx_idx(x.shape[2 + i], o, scales[i]), axis=2 + i)
    return x


def _nx_backward(g, nd, out_size, input_size, scales):
    x = _mx(g)
    scales = [float(np.ravel(s)[0]) if s is not None else None for s in scales]
    sizes = _nx_sizes(x, nd, out_size, scales)
    spatial = [int(s) for s in input_size[-nd:]]
    for i in range(nd):
        ax = 2 + i
        n, o = spatial[i], sizes[i]
        idx = _nx_idx(n, o, scales[i])
        gm = mx.moveaxis(x, ax, 0)
        rest = gm.shape[1:]
        acc = mx.zeros((n, int(np.prod(rest))), dtype=mx.float32)
        acc = acc.at[idx].add(mx.reshape(gm, (o, int(np.prod(rest))))
                              .astype(mx.float32))
        x = mx.moveaxis(mx.reshape(acc.astype(gm.dtype), (n,) + rest), 0, ax)
    return x


def _aa_upsample(a, out_size, align, scales, mode):
    x = _mx(a)
    scales = [float(np.ravel(s)[0]) if s is not None else None for s in scales]
    if out_size is not None:
        sizes = [int(s) for s in out_size]
    elif all(s is not None for s in scales):
        sizes = [int(np.floor(x.shape[2 + i] * s)) for i, s in enumerate(scales)]
    else:
        return _raise("aa upsample size")
    if x.dtype not in (mx.float32, mx.float16, mx.bfloat16):
        _raise("aa upsample dtype")
    for i, o in enumerate(sizes):
        x = _aa_axis(x, 2 + i, o, mode, align, scales[i])
    return x


def _aa_backward(g, out_size, input_size, align, scales, mode):
    x = _mx(g)
    scales = [float(np.ravel(s)[0]) if s is not None else None for s in scales]
    if out_size is not None:
        sizes = [int(s) for s in out_size]
    elif all(s is not None for s in scales):
        sizes = [int(np.floor(int(input_size[2 + i]) * s))
                 for i, s in enumerate(scales)]
    else:
        return _raise("aa upsample bwd size")
    spatial = [int(s) for s in input_size[-2:]]
    for i in range(2):
        x = _aa_axis_bwd(x, 2 + i, spatial[i], mode, align, scales[i])
    return x


def _ebag_dense_bwd(grad, indices, offset2bag, bag_size, maximum_indices,
                    num_weights, scale_grad_by_freq, mode,
                    per_sample_weights=None, padding_idx=-1):
    # Dense weight grad: sum scatters g[offset2bag] to each indexed row;
    # mean divides by bag size; max routes g[b,d] to the per-dim argmax
    # row. scale_grad_by_freq divides by index frequency. padding_idx's
    # row is zeroed for sum/mean; max mode ignores padding_idx.
    g = _mx(grad)
    idx = np.array(_mx(indices)).reshape(-1).astype(np.int64)
    o2b = np.array(_mx(offset2bag)).reshape(-1).astype(np.int64)
    D = g.shape[1] if g.ndim > 1 else 1
    gw = mx.zeros((int(num_weights), D), dtype=g.dtype)
    if mode == 2:
        mi = np.array(_mx(maximum_indices)).reshape(-1).astype(np.int64)
        gf = mx.reshape(g, (-1,))
        # an empty bag reports max_indices 0 but owns no row — aten
        # sends it no grad.
        nbag = _mx(bag_size).reshape(-1).shape[0]
        bs_flat = mx.repeat(
            _mx(bag_size).reshape(-1).astype(mx.int64), D)
        keep = mx.reshape(bs_flat != 0, (-1,)).astype(g.dtype)
        acc = mx.zeros((int(num_weights) * D,), dtype=g.dtype)
        cols = np.tile(np.arange(D), mi.shape[0] // D)
        acc = acc.at[mx.array(mi * D + cols)].add(gf * keep)
        gw = mx.reshape(acc, (int(num_weights), D))
    else:
        contrib = mx.take(g, mx.array(o2b), axis=0)
        if mode == 1:
            bs = mx.take(_mx(bag_size).astype(g.dtype), mx.array(o2b), axis=0)
            contrib = contrib / bs[:, None]
        if per_sample_weights is not None:
            contrib = contrib * _mx(per_sample_weights)[:, None]
        if scale_grad_by_freq:
            cnt = mx.zeros((int(num_weights),), dtype=mx.int64).at[
                mx.array(idx)].add(mx.ones((idx.size,), dtype=mx.int64))
            freq = mx.take(cnt, mx.array(idx), axis=0)
            contrib = contrib / freq.astype(contrib.dtype)[:, None]
        gw = gw.at[mx.array(idx)].add(contrib)
    if mode != 2 and 0 <= int(padding_idx) < int(num_weights):
        keep = mx.arange(int(num_weights)) != int(padding_idx)
        gw = gw * keep[:, None].astype(g.dtype)
    return gw


def _ebag_psw_bwd(grad, weight, indices, offsets, offset2bag, mode,
                  padding_idx=-1):
    # Per-sample-weight grad: g[offset2bag_t] · weight[indices_t] per
    # sample, zeroed at padding_idx positions.
    g = _mx(grad)
    i_np = np.array(_mx(indices)).reshape(-1)
    idx = mx.array(i_np)
    o2b = mx.array(np.array(_mx(offset2bag)).reshape(-1))
    contrib = mx.sum(mx.take(g, o2b, axis=0) * mx.take(_mx(weight), idx, axis=0),
                     axis=1)
    return contrib * mx.array(i_np != int(padding_idx)).astype(contrib.dtype)


def _foreach_term(self, t1, t2, value, op):
    # _foreach_addcdiv/addcmul: value is a Scalar, Scalar[] or per-element
    # Tensor — zip it against the lists in each form.
    s, a, b = [_mx(t) for t in self], [_mx(t) for t in t1], [_mx(t) for t in t2]
    term = [x / y if op == "div" else x * y for x, y in zip(a, b)]
    if isinstance(value, (list, tuple)):
        return [si + float(v) * ti for si, ti, v in zip(s, term, value)]
    if isinstance(value, (mx.array, torch.Tensor)):
        v = _mx(value)
        if v.ndim == 0 or v.size == 1:
            return [si + v * ti for si, ti in zip(s, term)]
        return [si + v[i] * ti for i, (si, ti) in enumerate(zip(s, term))]
    return [si + float(value) * ti for si, ti in zip(s, term)]


def _fused_adam_common(params, grads, exp_avgs, exp_avg_sqs, max_exp_avg_sqs,
                       state_steps, lr, beta1, beta2, weight_decay, eps,
                       amsgrad, maximize, grad_scale=None, found_inf=None,
                       adamw=False):
    # aten._fused_adam(w)_: state_steps is read as-is (caller increments);
    # adam folds weight_decay into the grad, adamw decouples it; maximize
    # negates the grad first. found_inf>0 skips all updates; grad_scale is
    # accepted but does not enter the update (verified vs aten). Returns
    # the updated (params, exp_avgs, exp_avg_sqs, max_exp_avg_sqs) lists.
    if not amsgrad and max_exp_avg_sqs:
        raise RuntimeError("fused_adam: max_exp_avg_sqs requires amsgrad")
    if found_inf is not None and bool(np.array(_mx(found_inf)).item()):
        return list(params), list(exp_avgs), list(exp_avg_sqs), \
            list(max_exp_avg_sqs)
    lr = float(np.array(_mx(lr)).item()) if isinstance(
        lr, (mx.array, torch.Tensor)) else float(lr)
    out_p, out_m, out_v, out_mv = [], [], [], []
    for p, g0, m0, v0, k in zip(params, grads, exp_avgs, exp_avg_sqs,
                                range(len(params))):
        p, m, v = _mx(p), _mx(m0), _mx(v0)
        g = _mx(g0)
        if grad_scale is not None:
            gs = _mx(grad_scale) if isinstance(
                grad_scale, (mx.array, torch.Tensor)) else grad_scale
            g = g / gs
        if maximize:
            g = -g
        if not adamw and weight_decay:
            g = g + weight_decay * p
        t = float(np.array(_mx(state_steps[k])).item())
        bc1, bc2 = 1.0 - beta1 ** t, 1.0 - beta2 ** t
        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * g * g
        if amsgrad:
            mv = mx.maximum(_mx(max_exp_avg_sqs[k]), v)
            out_mv.append(mv)
            denom = mx.sqrt(mv / bc2) + eps
        else:
            denom = mx.sqrt(v / bc2) + eps
        q = p - lr * (m / bc1) / denom
        if adamw and weight_decay:
            q = q - lr * weight_decay * p
        out_p.append(q); out_m.append(m); out_v.append(v)
    return out_p, out_m, out_v, out_mv


def _fused_dropout(a, p=0.5, gen=None):
    # (result, uint8 keep-mask); CUDA-only in aten so the meta contract is
    # the reference: mask ~ Bernoulli(1-p), out = self*mask/(1-p).
    x = _mx(a)
    if p == 1.0:
        return mx.zeros_like(x), mx.zeros(x.shape, dtype=mx.uint8)
    mask = (mx.random.uniform(shape=x.shape) < (1.0 - p)).astype(mx.uint8)
    return x * mask.astype(x.dtype) / (1.0 - p), mask


def _fe_norm(self, ord=2, dtype=None):
    # Per-tensor vector norm over the flattened tensor (0/±inf included);
    # the optional dtype casts each scalar result.
    p = float(ord)
    outs = []
    for t in self:
        f = mx.abs(_mx(t)).reshape(-1).astype(mx.float32)
        if p == 0:
            v = mx.sum((f != 0).astype(mx.float32))
        elif p == float("inf"):
            v = mx.max(f)
        elif p == float("-inf"):
            v = mx.min(f)
        else:
            v = mx.power(mx.sum(mx.power(f, p)), 1.0 / p)
        outs.append(_maybe_cast(v, "foreach_norm", dtype))
    return outs


def _amp_unscale(grads, found_inf, inv_scale):
    # found_inf |= any(~isfinite(g)); all grads scaled by inv_scale.
    gs = [_mx(g) for g in grads]
    bad = mx.array(np.array(_mx(found_inf)).item() != 0)
    for g in gs:
        bad = bad | mx.any(~mx.isfinite(g))
    return [g * _mx(inv_scale) for g in gs], bad.astype(mx.float32)


def _raise(name):
    raise NotImplementedError(name)


def _mx_dtype(name, dtype, default=None):
    """The _MX_DT entry for an optional torch `dtype` argument: None keeps
    the torch default, an unknown dtype raises like the nansum guard."""
    if dtype is None:
        return default
    if dtype not in _MX_DT:
        return _raise(f"{name} dtype")
    return _MX_DT[dtype]


def _maybe_cast(out, name, dtype):
    """An optional torch output-cast dtype: None returns `out` unchanged."""
    if dtype is None:
        return out
    return out.astype(_mx_dtype(name, dtype))

FUNC_TABLE = {}
_FN_SOURCES = [torch, F, torch.special, operator]

def _resolve(dotted):
    parts = dotted.split(".")
    obj = globals()[parts[0]]
    for part in parts[1:]:
        obj = getattr(obj, part)
    return obj

def _build_func_table():
    candidates = []
    for fn_name, lowering in _FUNC_SPECS.items():
        if fn_name in ("embedding", "batch_norm"):
            continue  # spec is aten-order; python-order names map explicitly below
        for src in (torch, F, torch.special):
            fn = getattr(src, fn_name, None)
            if fn is not None:
                candidates.append((fn, lowering))
    # explicit functional mappings
    explicit = [
        ("torch.nn.functional.linear", _linear),
        ("torch.nn.functional.layer_norm", lambda a, ns, w=None, b=None, eps=1e-5: mx.fast.layer_norm(a, _mx(w) if w is not None else None, _mx(b) if b is not None else None, eps)),
        ("torch.nn.functional.gelu", _FUNC_SPECS["gelu"]),
        ("torch.nn.functional.silu", _FUNC_SPECS["silu"]),
        ("torch.nn.functional.relu", _FUNC_SPECS["relu"]),
        ("torch.nn.functional.softmax", _FUNC_SPECS["softmax"]),
        ("torch.nn.functional.scaled_dot_product_attention", _sdpa),
        ("torch.nn.functional.dropout", _FUNC_SPECS["dropout"]),
        ("torch.nn.functional.embedding", lambda idx, w, *a_, **k_: _mx(w)[_int_index(idx, "torch.nn.functional.embedding")]),
        # F.batch_norm takes (input, running_mean, running_var, weight,
        # bias, training, momentum, eps) — the aten-order spec would bind
        # running_mean to weight.
        ("torch.nn.functional.batch_norm",
         lambda x, rm, rv, w=None, b=None, training=False, momentum=0.1,
                eps=1e-5, *a_, **k_: _bn_out_only(
                    x, w, b, rm, rv, training, momentum, eps)),
        # torch.batch_norm is the raw aten binding (aten arg order).
        ("torch.batch_norm", _bn_out_only),
        ("torch.embedding", lambda idx, w, *a_, **k_: _mx(w)[_int_index(idx, "torch.embedding")]),
        ("operator.getitem", lambda t, i: _raise("operator.getitem: a bool index tensor is a mask in aten, not an int index") if _has_bool_index(i) else t[i]),
        ("operator.matmul", mx.matmul),
        # spec entries hold the aten shape; the python API drops
        # unrequested extras, so the call-fn binding needs the selector.
        ("torch.unique_consecutive", _unique_consecutive_torch),
        ("operator.add", _FUNC_SPECS["add"]),
        ("operator.sub", _FUNC_SPECS["sub"]),
        ("operator.mul", _FUNC_SPECS["mul"]),
        ("operator.truediv", _FUNC_SPECS["div"]),
        ("operator.floordiv", _FUNC_SPECS["div"]),
        ("operator.neg", _FUNC_SPECS["neg"]),
        ("operator.and_", _FUNC_SPECS["and_"]),
        ("operator.or_", _FUNC_SPECS["or_"]),
        ("operator.xor", _FUNC_SPECS["xor"]),
        ("operator.invert", _FUNC_SPECS["invert"]),
    ]
    for dotted, lowering in explicit:
        try:
            candidates.append((_resolve(dotted), lowering))
        except AttributeError:
            pass
    for fn, lowering in candidates:
        FUNC_TABLE[fn] = lowering

_build_func_table()

# name-keyed fallback: dynamo may reference e.g. torch._C._VariableFunctions.matmul
# which is a different object than torch.matmul
FUNC_TABLE_BY_NAME = {}
for _fn, _low in FUNC_TABLE.items():
    FUNC_TABLE_BY_NAME.setdefault(getattr(_fn, "__name__", ""), _low)

# ops that produce arrays from scalars/shapes — lower even with no mx inputs
_PRODUCERS = {"arange", "zeros", "ones", "full", "empty", "eye", "linspace",
              "tensor", "zeros_like", "ones_like", "full_like", "empty_like",
              "rand", "randn", "randint", "randperm", "new_zeros", "new_ones"}

# aten.* OpOverload name table (same lowerings, keyed by opname)
ATEN_TABLE = {name: f for name, f in _FUNC_SPECS.items()}

# zero-kernel bookkeeping targets: run on python values, logged GLUE
GLUE_FNS = {len, tuple, list, dict, int, float, str, bool, slice, range, zip, torch.finfo, torch.iinfo,
            enumerate, getattr, sorted, max, min, sum, abs, round,
            torch._C._set_grad_enabled, torch._C._log_api_usage_once,
            operator.index, operator.length_hint, operator.not_, operator.truth,
            math.sqrt, math.ceil, math.floor, math.log, math.log2, math.prod}
try:
    GLUE_FNS.add(torch.sym_int)
except AttributeError:
    pass
# symbolic-int bookkeeping over dynamic shapes (e.g. HF DynamicCache
# seq-length sums): concrete ints at call time - pure glue, no kernel.
for _sf in ("sym_sum",):
    _f = getattr(torch, _sf, None)
    if _f is not None:
        GLUE_FNS.add(_f)

_METHOD_DT = {"float": mx.float32, "double": mx.float32, "half": mx.float16,
              "bfloat16": mx.bfloat16, "int": mx.int32, "long": mx.int64,
              "short": mx.int16, "byte": mx.uint8, "char": mx.int8,
              "bool": getattr(mx, "bool_", mx.uint8)}
_MX_DT = {torch.float32: mx.float32, torch.float64: mx.float32, torch.float16: mx.float16,
          torch.bfloat16: mx.bfloat16, torch.int32: mx.int32, torch.int64: mx.int64,
          torch.int16: mx.int16, torch.uint8: mx.uint8, torch.int8: mx.int8,
          torch.bool: getattr(mx, "bool_", mx.uint8)}

_METHODS_ON_MX = set(_FUNC_SPECS) | {"size", "dim", "ndim", "shape", "dtype",
                                   "cpu", "to", "cuda", "numpy", "numel",
                                   "type", "item", "tolist"}

def _run_method(obj, name, args, kwargs):
    """Returns (value, on_mlx). Raises NotImplementedError for unknown methods on mx arrays."""
    if isinstance(obj, mx.array):
        if name in ("size",):
            return tuple(obj.shape)[args[0]] if args else tuple(obj.shape), True
        if name in ("dim", "ndim"):
            return obj.ndim, True
        if name in ("shape",):
            return tuple(obj.shape), True
        if name == "dtype":
            return obj.dtype, True
        if name == "numel":
            return int(np.prod(obj.shape)), True
        if name in ("new_empty", "new_zeros", "new_ones", "new_full"):
            dt = _mx_dtype(name, kwargs.get("dtype"), obj.dtype)
            shape = tuple(args[0])
            if name == "new_ones":
                return mx.ones(shape, dtype=dt), True
            if name == "new_full":
                return mx.full(shape, args[1], dtype=dt), True
            return mx.zeros(shape, dtype=dt), True
        if name in ("cpu", "detach", "type", "cuda"):
            return obj, True
        if name == "to":
            dt = next((a for a in args if isinstance(a, torch.dtype)), kwargs.get("dtype"))
            if dt is None:
                return obj, True
            return obj.astype(_mx_dtype("to dtype", dt)), True
        if name in ("float", "half", "bfloat16", "int", "long", "double", "bool", "short", "byte", "char"):
            return obj.astype(_METHOD_DT[name]), True
        if name == "item":
            return float(np.array(obj).item()), True
        if name == "tolist":
            return np.array(obj).tolist(), True
        if name == "numpy":
            return np.array(obj), True
        key = name if name in _FUNC_SPECS else None
        if key is None:
            raise NotImplementedError(f"mx method {name}")
        return _FUNC_SPECS[key](obj, *args, **kwargs), True
    return getattr(obj, name)(*args, **kwargs), False

# ---------------- executor ----------------

def make_executor(gm):
    stats = {"mlx": [], "cpu": [], "glue": [], "crossings": 0}

    def resolve(a, env):
        if isinstance(a, torch.fx.Node):
            return env[a]
        if isinstance(a, (tuple, list, torch.fx.immutable_collections.immutable_list)):
            return type(a)(resolve(x, env) for x in a)
        return a

    def _deep_mx(v):
        if isinstance(v, torch.Tensor):
            return mx.array(v.detach().cpu().numpy())
        if isinstance(v, (tuple, list)):
            return type(v)(_deep_mx(x) for x in v)
        return v

    def has_mx(v):
        if isinstance(v, mx.array):
            return True
        return isinstance(v, (tuple, list)) and any(has_mx(x) for x in v)

    def _deep_bind(v):
        # A placeholder can be bound to a list of tensors (cartesian_prod's
        # operand list): convert the leaves so has_mx sees them and the
        # lowering can run. _mx keeps the bf16 view trick per leaf.
        if isinstance(v, (tuple, list)):
            return type(v)(_deep_bind(x) for x in v)
        return _mx(v)

    def run(*runtime_inputs):
        env = {}
        it = iter(runtime_inputs)
        for node in gm.graph.nodes:
            if node.op == "placeholder":
                env[node] = _deep_bind(next(it))
                continue
            args = tuple(resolve(a, env) for a in node.args)
            kwargs = {k: resolve(v, env) for k, v in node.kwargs.items()}
            name = _opname(node)

            if node.op == "output":
                out = args[0]
                return type(out)(_torch(x) for x in out) if isinstance(out, (tuple, list)) else _torch(out)
            if node.op == "get_attr":
                t = gm
                for part in str(node.target).split("."):
                    t = getattr(t, part)
                env[node] = _mx(t)
                continue
            if node.target is operator.getitem or name == "getitem":
                if isinstance(args[0], mx.array) and _has_bool_index(args[1]):
                    # the gather path reads a bool mask as 0/1 positions;
                    # leave env unset so the torch fallback below handles it
                    log.info("LOWER-FAIL\tgetitem\tbool mask index defers to torch")
                else:
                    env[node] = args[0][_coerce_index(args[1])]
                    stats["glue"].append("getitem")
                    continue

            val = None
            on_mlx = False
            if node.op == "call_function":
                lowering = (FUNC_TABLE.get(node.target)
                            or FUNC_TABLE_BY_NAME.get(getattr(node.target, "__name__", ""))
                            or ATEN_TABLE.get(name))
                is_producer = (getattr(node.target, "__name__", "") in _PRODUCERS
                               or name in _PRODUCERS)
                if lowering is not None and (has_mx(args) or is_producer):
                    try:
                        val = lowering(*_deep_mx(args), **{k: _deep_mx(v) for k, v in kwargs.items()})
                        on_mlx = True
                    except Exception as e:
                        def _sh(v):
                            if isinstance(v, (mx.array, torch.Tensor)):
                                return f"{type(v).__name__}{tuple(v.shape)}"
                            if isinstance(v, (tuple, list)):
                                return "(" + ",".join(_sh(x) for x in v) + ")"
                            return repr(v)[:24]
                        log.info("LOWER-FAIL\t%s\t%s\targs=%s", name, e, [_sh(a) for a in args])
                if not on_mlx and node.target in GLUE_FNS:
                    val = node.target(*args, **kwargs)
                    stats["glue"].append(getattr(node.target, "__name__", str(node.target)))
                    env[node] = val
                    continue
            elif node.op == "call_method":
                try:
                    val, on_mlx = _run_method(args[0], str(node.target), args[1:], kwargs)
                except NotImplementedError:
                    val, on_mlx = None, False
                except Exception as e:
                    log.info("LOWER-FAIL\t%s\t%s", node.target, e)
                    val, on_mlx = None, False

            if not on_mlx:
                if has_mx(args) or has_mx(kwargs.values()):
                    stats["crossings"] += 1
                targs = type(args)(_torch(a) for a in args)
                tkwargs = {k: _torch(v) for k, v in kwargs.items()}
                if node.op == "call_function":
                    val = node.target(*targs, **tkwargs)
                elif node.op == "call_method":
                    val = getattr(targs[0], str(node.target))(*targs[1:], **tkwargs)
                elif node.op == "call_module":
                    val = gm.get_submodule(str(node.target))(*targs, **tkwargs)
                else:
                    raise RuntimeError(f"unhandled {node.op} {node.target}")
                stats["cpu"].append(name)
                log.info("FALLBACK\t%s\t%s", name, node.target)
            else:
                stats["mlx"].append(name)
                log.info("LOWERED\t%s\t%s", name, node.target)
            env[node] = val
        return None

    return run, stats


def _eager_run(gm):
    run, stats = make_executor(gm)
    run._mlx_stats = stats
    return run


@torch._dynamo.register_backend(name="mlx_vulkan")
def mlx_vulkan_backend(gm: torch.fx.GraphModule, example_inputs):
    try:
        run_c = make_compiled_executor(gm)
    except Exception as e:
        log.warning("compiled executor setup failed: %s", e)
        return _eager_run(gm)
    holder = {"run": None}

    def guarded(*args):
        if holder["run"] is None:
            try:
                out = run_c(*args)
            except Exception as e:
                log.warning("compiled executor failed (%s); falling back to eager", e)
                holder["run"] = _eager_run(gm)
            else:
                holder["run"] = run_c
                return out
        return holder["run"](*args)

    guarded._mlx_stats = run_c._mlx_stats
    return guarded


# ================= compiled executor (v2) =================
# Whole-graph lazy lowering wrapped in mx.compile. Cache mutations
# (index_copy_/add_ on StaticCache buffers) are modeled functionally: updated
# tensors become extra outputs fed back as inputs next call, so HF's buffers
# only seed state once. RMSNorm chains fuse to mx.fast.rms_norm; the sdpa FX
# node maps to mx.fast.scaled_dot_product_attention; GEMM/sdpa inputs run bf16
# while the residual/elementwise spine stays fp32 -> ids match CPU fp32.
#
# fp32 is the safe default on every vendor except Apple/Honeykrisp, where
# bf16 decode measured ~2x on Qwen3-0.6B. Everywhere else the bf16
# activation casts measurably lose correctness: PT-D5 bisect on B60
# (Intel ANV) - a 0.024-margin top-2 tie at decode step 5 resolved to the
# wrong index under bf16, 32/32 greedy ids match under fp32 - and
# CloudRift Wave-1 on RTX 5090, where the bf16 default produced
# max_abs_err 1.42 vs the fp64 oracle on an fp32 gemv (err 0.0005 under
# MV_DT=fp32). MV_DT=bf16|fp32 forces either arm.

def _default_dt():
    v = os.environ.get("MV_DT")
    if v:
        return {"bf16": mx.bfloat16, "fp32": mx.float32}[v]
    try:
        info = mx.device_info()
        drv = str(info.get("driver", "")).lower()
        if "honeykrisp" in drv or "borealis" in drv or info.get("vendor_id") == 0x106B:
            return mx.bfloat16
    except Exception:
        pass
    return mx.float32

_DT = _default_dt()

# Optional weight quantization (MV_QUANT=4): static params whose every
# consumer chain ends at a matmul-family op are stored packed via mx.quantize
# and matmul lowerings emit mx.quantized_matmul. Transparent ops propagate a
# transpose flag; any other consumer dequantizes on the fly.
_Q_BITS = int(os.environ.get("MV_QUANT", "0") or 0)
_Q_GS = int(os.environ.get("MV_QUANT_GS", "64"))
_Q_MM = {"linear", "matmul", "mm", "bmm", "addmm"}
_Q_TR = {"t", "transpose", "permute"}
_Q_PASS = {"to", "detach", "clone", "contiguous", "float", "half", "type"}


class _QW:
    __slots__ = ("w", "s", "b", "tr")

    def __init__(self, w, s, b, tr=False):
        self.w, self.s, self.b, self.tr = w, s, b, tr

    def dequant(self):
        return mx.dequantize(self.w, self.s, self.b, group_size=_Q_GS, bits=_Q_BITS)


def _dqall(v):
    if isinstance(v, _QW):
        return v.dequant()
    if isinstance(v, (tuple, list)):
        return type(v)(_dqall(x) for x in v)
    return v


def _node_name(n):
    if n.op == "call_method":
        return str(n.target)
    return (getattr(n.target, "__name__", None) or _opname(n)).split(".")[0]


def _quantizable_phs(phs):
    """Static 2-D params used only by matmul-family ops (through transparent ops)."""
    ok = set()
    for p in phs:
        if not str(p.target).startswith("G_"):
            continue
        good, seen, stack = True, set(), list(p.users)
        while stack and good:
            u = stack.pop()
            if u in seen:
                continue
            seen.add(u)
            nm = _node_name(u)
            if nm in _Q_MM:
                continue
            if nm in _Q_TR or nm in _Q_PASS:
                stack.extend(u.users)
                continue
            good = False
        if good:
            ok.add(str(p.target))
    return ok


def _fuse_rmsnorm(nodes):
    """x -> [to] -> pow(2) -> mean -> add(eps) -> rsqrt -> mul(x, r) -> [to] -> mul(w)"""
    fused = {}
    skip = set()
    consumers = {}
    nm = {}
    for n in nodes:
        nm[n] = (getattr(n.target, "__name__", None) or _opname(n)).split(".")[0]
        for a in n.args:
            if isinstance(a, torch.fx.Node):
                consumers.setdefault(a, []).append(n)
    for r in nodes:
        if nm[r] != "rsqrt":
            continue
        a = r.args[0]
        if not (isinstance(a, torch.fx.Node) and nm[a] == "add" and len(a.args) == 2):
            continue
        eps = a.args[1]
        if not isinstance(eps, (int, float)):
            continue
        m, p = a.args[0], None
        if not (isinstance(m, torch.fx.Node) and nm[m] == "mean"):
            continue
        p = m.args[0]
        if not (isinstance(p, torch.fx.Node) and nm[p] == "pow"):
            continue
        x_c = p.args[0]
        mm = next((c for c in consumers.get(r, [])
                   if nm[c] == "mul" and c.args[0] is x_c), None)
        if mm is None:
            continue
        tail = mm
        cand = consumers.get(tail, [])
        if len(cand) == 1 and nm[cand[0]] == "to":
            tail = cand[0]
            cand = consumers.get(tail, [])
        out = next((c for c in cand if nm[c] == "mul"), None)
        if out is None:
            continue
        w_node = out.args[1] if out.args[0] is tail else out.args[0]
        fused[out] = (x_c, w_node, float(eps), {r, a, m, p, mm, tail})
    inputs_used = set()
    for x_c, w_node, _, _c in fused.values():
        inputs_used.update({x_c, w_node})
    final = {}
    for out, (x_c, w_node, eps, chain) in fused.items():
        # skip a member only if every consumer stays inside the fused set and
        # it is not an input to another fused chain
        ok = all(c in chain or c in fused
                 for x in chain - inputs_used
                 for c in consumers.get(x, []))
        if ok:
            final[out] = (x_c, w_node, eps)
            skip.update(chain - inputs_used)
    return skip, final


def make_compiled_executor(gm):
    nodes = list(gm.graph.nodes)
    phs = [n for n in nodes if n.op == "placeholder"]
    skip, fused = _fuse_rmsnorm(nodes)
    fp32_params = {str(w.target) for _, w, _ in fused.values()}
    state_names = {str(n.target) for n in phs if "_cache_layers_" in str(n.target)}
    static_names = {str(n.target) for n in phs if str(n.target).startswith("G_")}
    mutated = [n for n in phs if str(n.target) in state_names]
    quant_names = _quantizable_phs(phs) if _Q_BITS else set()
    conv_static = {}
    state = {}
    holder = {"ar": None}

    def _cast(x, dt=_DT):
        return x.astype(dt) if isinstance(x, mx.array) and x.dtype != dt else x

    def build(*flat):
        env = {}
        for n, v in zip(phs, flat):
            env[n] = _QW(*v) if str(n.target) in quant_names and isinstance(v, (tuple, list)) else v

        def res(a):
            if isinstance(a, torch.fx.Node):
                return env[a]
            if isinstance(a, (tuple, list)):
                return type(a)(res(x) for x in a)
            return a

        for n in nodes:
            if n.op == "placeholder" or n in skip:
                continue
            name = (getattr(n.target, "__name__", None)
                    or _opname(n)).split(".")[0]
            if n.op == "output":
                out = res(n.args[0])
                holder["n_out"] = len(out) if isinstance(out, (tuple, list)) else 0
                tail = [env[m] for m in mutated]
                return (*out, *tail) if isinstance(out, (tuple, list)) else (out, *tail)
            if n.op == "get_attr":
                t = gm
                for part in str(n.target).split("."):
                    t = getattr(t, part)
                env[n] = _mx(t)
                continue
            if n in fused:
                xn, wn, eps = fused[n]
                env[n] = mx.fast.rms_norm(env[xn], env[wn], eps)
                continue
            args = tuple(res(a) for a in n.args)
            kwargs = {k: res(v) for k, v in n.kwargs.items()}
            if any(isinstance(a, _QW) for a in args) or any(
                    isinstance(v, _QW) for v in kwargs.values()):
                done = False
                if isinstance(args[0], _QW):
                    if name in ("t", "transpose"):
                        env[n] = _QW(args[0].w, args[0].s, args[0].b, not args[0].tr)
                        done = True
                    elif name == "permute":
                        dims = args[1] if len(args) > 1 else tuple(args[1:])
                        if tuple(dims) == (1, 0):
                            env[n] = _QW(args[0].w, args[0].s, args[0].b, not args[0].tr)
                            done = True
                        elif tuple(dims) == (0, 1):
                            env[n] = args[0]
                            done = True
                    elif name in _Q_PASS:
                        env[n] = args[0]
                        done = True
                if not done and len(args) > 1 and isinstance(args[1], _QW):
                    q = args[1]
                    if name == "linear":
                        y = mx.quantized_matmul(_cast(args[0]), q.w, q.s, q.b,
                                                transpose=not q.tr,
                                                group_size=_Q_GS, bits=_Q_BITS)
                        if len(args) > 2 and args[2] is not None:
                            y = y + _cast(args[2])
                        env[n] = y.astype(mx.float32)
                        done = True
                    elif name in ("matmul", "mm", "bmm"):
                        env[n] = mx.quantized_matmul(_cast(args[0]), q.w, q.s, q.b,
                                                     transpose=q.tr,
                                                     group_size=_Q_GS, bits=_Q_BITS).astype(mx.float32)
                        done = True
                if done:
                    continue
                args = _dqall(args)
                kwargs = {k: _dqall(v) for k, v in kwargs.items()}
            if name == "index_copy_":
                t, dim, idx, src = args[0], args[1], args[2], args[3]
                if _has_bool_index(idx):
                    raise RuntimeError(
                        "aten.index_copy_: a bool index tensor is a mask in "
                        "aten; refused to the per-node path for torch semantics")
                smax = t.shape[dim]
                if holder["ar"] is None or holder["ar"].shape[0] != smax:
                    holder["ar"] = mx.arange(smax)
                ar = holder["ar"]
                inrange = ((ar >= idx.min()) & (ar <= idx.max())).reshape(
                    [1] * dim + [smax] + [1] * (t.ndim - dim - 1))
                shift = mx.clip(ar - idx.min(), 0, max(0, int(src.shape[dim]) - 1))
                upd = mx.where(inrange, mx.take(_cast(src), shift, axis=dim), t)
                env[n.args[0]] = upd      # model in-place mutation
                env[n] = upd
                continue
            if name == "add_":
                env[n.args[0]] = env[n.args[0]] + args[1]
                env[n] = env[n.args[0]]
                continue
            if name in ("addmm_", "baddbmm_", "addbmm_", "addmv_",
                        "addcmul_", "addcdiv_"):
                # in-place BLAS: rebind the operand like add_/index_copy_
                env[n.args[0]] = ATEN_TABLE[name](
                    env[n.args[0]], *args[1:], **kwargs)
                env[n] = env[n.args[0]]
                continue
            if name == "_add_relu_":
                alpha = args[2] if len(args) > 2 else kwargs.get("alpha", 1)
                env[n.args[0]] = mx.maximum(
                    env[n.args[0]] + alpha * args[1], 0)
                env[n] = env[n.args[0]]
                continue
            if name == "scaled_dot_product_attention":
                # GQA: HF expands KV to q-heads via expand+reshape before sdpa;
                # mx.fast sdpa broadcasts fewer kv heads natively -> look through.
                def _unexpand(narg):
                    if getattr(narg, "op", None) == "call_method" and _opname(narg) in ("reshape", "view"):
                        narg = narg.args[0]
                    if getattr(narg, "op", None) == "call_method" and _opname(narg) == "expand":
                        return env.get(narg.args[0])
                    return None
                uk, uv = _unexpand(n.args[1]), _unexpand(n.args[2])
                if uk is not None and uk.ndim == 5 and uk.shape[2] == 1:
                    uk = uk[:, :, 0]
                if uv is not None and uv.ndim == 5 and uv.shape[2] == 1:
                    uv = uv[:, :, 0]
                q = _cast(args[0])
                k = _cast(uk) if uk is not None else _cast(args[1])
                v = _cast(uv) if uv is not None else _cast(args[2])
                mask = kwargs.get("attn_mask")
                if mask is None and kwargs.get("is_causal"):
                    mask = "causal"
                scale = kwargs.get("scale")
                if scale is None:
                    scale = 1.0 / math.sqrt(q.shape[-1])
                if isinstance(mask, mx.array) and mask.dtype != getattr(mx, "bool_", mx.uint8):
                    mask = _cast(mask)
                env[n] = mx.fast.scaled_dot_product_attention(
                    q, k, v, scale=scale, mask=mask).astype(mx.float32)
                continue
            if name in ("matmul", "mm", "bmm") and n.op == "call_function":
                env[n] = mx.matmul(_cast(args[0]), _cast(args[1])).astype(mx.float32)
                continue
            if name == "linear" and n.op == "call_function":
                y = mx.matmul(_cast(args[0]), mx.transpose(_cast(args[1]), axes=(-1, -2)))
                if len(args) > 2 and args[2] is not None:
                    y = y + _cast(args[2])
                env[n] = y.astype(mx.float32)
                continue
            if n.op == "call_method":
                val, on_mx = _run_method(args[0], name, args[1:], kwargs)
                if on_mx:
                    env[n] = val
                    continue
                env[n] = getattr(args[0], name)(*args[1:], **kwargs)
                continue
            if n.target is operator.getitem:
                if isinstance(args[0], mx.array) and _has_bool_index(args[1]):
                    raise RuntimeError(
                        "getitem with a bool mask index: the gather path reads "
                        "bool as 0/1; refused to the per-node path")
                env[n] = args[0][_coerce_index(args[1])]
                continue
            if n.op == "call_function":
                low = (FUNC_TABLE.get(n.target)
                       or FUNC_TABLE_BY_NAME.get(getattr(n.target, "__name__", ""))
                       or ATEN_TABLE.get(name))
                if low is not None:
                    kw2 = {k: v for k, v in kwargs.items() if k != "device"}
                    env[n] = low(*args, **kw2)
                    continue
                if n.target in GLUE_FNS:
                    env[n] = n.target(*args, **kwargs)
                    continue
            raise RuntimeError(f"unlowerable node {name} {n.target}")
        raise RuntimeError("no output node")

    cfn = mx.compile(build)
    stats = {"fused_rms": len(fused), "state": len(state_names), "quant": len(quant_names)}
    log.warning("compiled executor: fused_rms=%d state=%d quant=%d",
                stats["fused_rms"], stats["state"], stats["quant"])

    import time as _t
    _profile = os.environ.get("MV_PROF")
    _acc = {"prep": 0.0, "cfn": 0.0, "conv": 0.0, "n": 0}

    def run(*runtime_inputs):
        t0 = _t.perf_counter()
        flat = []
        for n, v in zip(phs, runtime_inputs):
            name = str(n.target)
            if name in state:
                flat.append(state[name])
            elif name in conv_static:
                flat.append(conv_static[name])
            elif name in state_names:
                arr = _mx(v)
                if arr.ndim >= 2:
                    arr = _cast(arr)
                state[name] = arr
                flat.append(arr)
            else:
                arr = _mx(v)
                if name in static_names:
                    if name in quant_names:
                        try:
                            arr = mx.quantize(arr, group_size=_Q_GS, bits=_Q_BITS)
                            mx.eval(*arr)  # force now: lazy graphs would hold every bf16 source
                        except Exception:
                            quant_names.discard(name)
                            arr = _cast(arr)
                    elif name not in fp32_params:
                        arr = _cast(arr)
                    conv_static[name] = arr
                flat.append(arr)
        t1 = _t.perf_counter()
        outs = cfn(*flat)
        outs = outs if isinstance(outs, (tuple, list)) else (outs,)
        mx.eval(*outs)
        t2 = _t.perf_counter()
        n_out = holder.get("n_out", 1)
        logits = tuple(outs[:n_out]) if n_out > 1 else outs[0]
        extra = outs[n_out:] if n_out else outs[1:]
        for m, arr in zip(mutated, extra):
            state[str(m.target)] = arr
        # return as a tuple over outs[:n_out]: dynamo's unflatten indexes
        # [0] on the bare tensor run() returns and collapses the batch dim
        # (w7R's trace); n_out guards the state tail from nesting
        out = tuple(_torch(o) for o in outs[:n_out])
        t3 = _t.perf_counter()
        if _profile:
            _acc["prep"] += t1 - t0; _acc["cfn"] += t2 - t1; _acc["conv"] += t3 - t2; _acc["n"] += 1
            if _acc["n"] % 10 == 0:
                print(f"MV_PROF n={_acc['n']} prep={_acc['prep']/_acc['n']*1e3:.1f}ms cfn={_acc['cfn']/_acc['n']*1e3:.1f}ms conv={_acc['conv']/_acc['n']*1e3:.1f}ms", flush=True)
        return out

    run._mlx_stats = stats
    return run
