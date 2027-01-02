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

import dataclasses
import importlib
import inspect
import itertools
import logging
import math
import operator
import os
import sys
import types

import numpy as np
import torch
import torch.nn.functional as F
import mlx.core as mx
import mlx.nn as _mxnn
import torch._dynamo

log = logging.getLogger("mlx_vulkan")
_DBG_ENV = None

# Cross-process cache: when the user opts in (MLX_VK_DISK_CACHE=1 -> dynamo
# caching_precompile + save_cache_artifacts at exit), dynamo stores each frame's
# CompilePackage under <inductor-cache>/dynamo keyed on the wrapped fn. A package
# is only loadable if every __compiled_fn_<id> it references has a registered
# BackendCacheArtifact - we serialize the traced GraphModule (all our executors
# need) and rebuild the backend callable in after_deserialization, so a warm
# process skips the whole dynamo trace AND our lowering walk before first call.
try:
    from torch._dynamo.precompile_context import (
        BackendCacheArtifact as _BCA,
        PrecompileContext as _PCtx,
    )
except Exception:  # older torch without the precompile API
    _BCA = None
    _PCtx = None

if _BCA is not None:

    @dataclasses.dataclass
    class _MlxVkArtifact(_BCA):
        def __getstate__(self):
            # torch re-binds this artifact's backend as
            # module.__dict__[backend_id] for the frame's recorded
            # python_module - which comes from fn.__module__ and is spoofed by
            # @functools.wraps wrappers (HF deprecate_kwarg): the compiled code
            # then runs under the *wrapper* module's globals and LOAD_GLOBAL
            # misses. At save time the name is bound in the real dicts, so
            # snapshot those module names and restore them at load.
            mods = [
                m.__name__
                for m in list(sys.modules.values())
                if isinstance(getattr(m, "__dict__", None), dict)
                and self.key in m.__dict__
            ]
            # The same spoofed __module__ makes torch install() plant the
            # entry's other dynamo globals in the wrong dict; snapshot the
            # module-valued ones (__import_* aliases, ___module_* handles)
            # from the dicts that really ran the code.
            imports = {}
            for m in list(sys.modules.values()):
                d = getattr(m, "__dict__", None)
                if isinstance(d, dict) and self.key in d:
                    for k, v in d.items():
                        if isinstance(v, types.ModuleType) and (
                                k.startswith("__import_")
                                or k.startswith("___module_")):
                            imports[k] = v.__name__
            return {"key": self.key, "content": self.content, "mods": mods,
                    "imports": imports}

        def __setstate__(self, state):
            self.key = state["key"]
            self.content = state["content"]
            self._mods = state.get("mods", [])
            self._imports = state.get("imports", {})

        def after_deserialization(self):
            backend = _restore_backend(self.content)
            for name in getattr(self, "_mods", ()):
                mod = sys.modules.get(name)
                if mod is not None:
                    mod.__dict__[self.key] = backend
                    for alias, modname in self._imports.items():
                        if alias not in mod.__dict__:
                            mod.__dict__[alias] = importlib.import_module(modname)
            return backend

def _restore_backend(gm):
    return mlx_vulkan_backend(gm, [])

def _record_artifact(gm):
    if _PCtx is None:
        return
    bid = getattr(gm, "meta", {}).get("backend_id")
    if not bid:
        return
    try:
        _PCtx.record_artifact(_MlxVkArtifact(key=str(bid), content=gm))
    except Exception as e:
        log.debug("precompile artifact record failed: %s", e)

if os.environ.get("MLX_VK_DISK_CACHE") and _PCtx is not None:
    torch._dynamo.config.caching_precompile = True

    import atexit

    def _save_artifacts():
        try:
            torch.compiler.save_cache_artifacts()
        except Exception as e:
            log.debug("cache artifact save failed: %s", e)

    atexit.register(_save_artifacts)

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
            # numpy has no bf16 buffer descriptor and mx.view needs the last
            # axis contiguous (transposed arrays are not): widen to f32 in mlx.
            return torch.from_numpy(np.array(mx.astype(v, mx.float32)))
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

def _linear(x, w, bias=None):
    y = mx.matmul(x, _wt(w))
    return y + _mx(bias) if bias is not None else y

def _squeeze(a, dim=None):
    if isinstance(dim, (list, tuple)):
        dim = tuple(dim)
    return mx.squeeze(a, axis=dim) if dim is not None else mx.squeeze(a)

def _reshape(a, *s):
    if len(s) == 1 and isinstance(s[0], (list, tuple)):
        s = tuple(s[0])
    if len(s) == 1 and isinstance(s[0], torch.Size):
        s = tuple(s[0])
    return mx.reshape(a, tuple(s))

# view/reshape: mx arrays carry no strides, so layout is tracked
# structurally. aten.view must alias its input storage; mx.reshape silently
# copies a strided input instead, so a view whose input may be
# non-contiguous is refused to the CPU path where torch computes the real
# strides (or the real error). reshape never refuses: torch's own
# copy-if-needed semantics already match mx.reshape.
_VIEW_OPS = {"view", "_unsafe_view", "unsafe_view"}

# ops whose output may be non-contiguous regardless of input layout
_STRIDED_OPS = {
    "t", "mT", "transpose", "permute", "movedim", "moveaxis", "swapaxes",
    "swapdims", "expand", "expand_as", "broadcast_to", "unbind", "split",
    "split_with_sizes", "unsafe_split", "chunk", "tensor_split", "hsplit",
    "vsplit", "dsplit", "diagonal", "unfold", "as_strided", "flip",
    "rot90",
}

# layout-transparent ops: the result shares storage with the input, so the
# stridedness flag passes through
_LAYOUT_PASS = {
    "detach", "detach_", "clone", "alias", "lift_fresh", "lift_fresh_copy",
    "to", "_to_copy", "type", "cpu", "cuda", "requires_grad",
    "requires_grad_", "float", "half", "bfloat16", "double", "int", "long",
    "bool", "short", "byte", "char", "type_as",
}

def _narg(n, i, key, default=None):
    if key in n.kwargs:
        return n.kwargs[key]
    return n.args[i] if len(n.args) > i else default

def _aint(v, default=None):
    try:
        return int(v)
    except (TypeError, ValueError):
        return default

def _dim0_index(idx):
    """True when a getitem index provably keeps contiguity: a prefix of
    integer indices (each removing its dim), then at most one unit-step
    partial slice on the next dim, then only non-restricting decorations
    (None, full slices, one Ellipsis). An int or partial slice after a dim
    survives, a step!=1 slice, or any restriction after an Ellipsis (it may
    touch a trailing dim while earlier dims survive) can all produce a
    non-contiguous result."""
    if isinstance(idx, torch.fx.Node):
        return False
    if not isinstance(idx, (tuple, list)):
        idx = (idx,)
    pre, post, ell = [], [], False
    for i in idx:
        if i is Ellipsis:
            ell = True
            continue
        (post if ell else pre).append(i)
    for i in post:
        if i is None:
            continue
        if (isinstance(i, slice) and i.start is None and i.stop is None
                and _aint(i.step) in (None, 1)):
            continue
        return False
    restricted = False
    for i in pre:
        if i is None:
            continue
        if isinstance(i, torch.fx.Node):
            return False
        if isinstance(i, (int, torch.SymInt)):
            if restricted:
                return False
            continue
        if isinstance(i, slice):
            if _aint(i.step) not in (None, 1):
                return False
            if i.start is not None or i.stop is not None:
                if restricted:
                    return False
            restricted = True
            continue
        return False
    return True

def _strided_nodes(nodes):
    """Graph pass: nodes whose output may be non-contiguous under torch
    stride semantics. A view on a member is refused rather than silently
    copied by mx.reshape."""
    strided = set()
    for n in nodes:
        name = _opname(n)
        a0 = n.args[0] if (n.args and isinstance(n.args[0], torch.fx.Node)) else None
        if name == "as_strided":
            # the safe subset lowers: static non-overlapping (size, stride)
            # on an unflagged input; overlapping or dynamic shapes defer.
            a0_strided = a0 in strided
            size = _narg(n, 1, None)
            stride = _narg(n, 2, None)
            seq = (list, tuple, torch.fx.immutable_collections.immutable_list)
            if (a0_strided
                    or not isinstance(size, seq)
                    or not isinstance(stride, seq)
                    or len(size) != len(stride)
                    or _as_strided_overlaps(size, stride)):
                strided.add(n)
        elif name in _STRIDED_OPS:
            strided.add(n)
        elif name in ("select", "narrow"):
            if a0 in strided or _aint(_narg(n, 1, "dim"), -1) != 0:
                strided.add(n)
        elif name == "slice":
            if (a0 in strided or _aint(_narg(n, 1, "dim"), -1) != 0
                    or _aint(_narg(n, 4, "step"), 1) != 1):
                strided.add(n)
        elif n.target is operator.getitem or name == "getitem":
            if a0 in strided or not _dim0_index(n.args[1] if len(n.args) > 1 else None):
                strided.add(n)
        elif name in _LAYOUT_PASS:
            if a0 in strided:
                strided.add(n)
    return strided

def _view_refused(name, n, strided):
    return (name in _VIEW_OPS and n.args
            and isinstance(n.args[0], torch.fx.Node)
            and n.args[0] in strided)

def _node_args(a):
    if isinstance(a, torch.fx.Node):
        yield a
    elif isinstance(a, (tuple, list)):
        for x in a:
            yield from _node_args(x)
    elif isinstance(a, dict):
        for x in a.values():
            yield from _node_args(x)

def _refused_nodes(nodes, strided):
    """Nodes refused to the CPU path for view/stride semantics: every view
    on a flagged input, plus the flagged producers behind it. Refusing the
    view alone is not enough -- an mx-lowered producer hands the torch
    fallback a materialized contiguous tensor, so the view then returns
    strides (or succeeds) where eager would raise. Refusing the strided
    cone keeps every producer under torch, where real strides are kept."""
    refused = set()
    stack = []
    for n in nodes:
        if _view_refused(_opname(n), n, strided):
            refused.add(n)
            stack.append(n)
    while stack:
        n = stack.pop()
        for a in _node_args(n.args):
            if a in strided and a not in refused:
                refused.add(a)
                stack.append(a)
        for a in _node_args(n.kwargs):
            if a in strided and a not in refused:
                refused.add(a)
                stack.append(a)
    return refused

def _slice(a, dim=0, start=None, end=None, step=1):
    dim = dim % a.ndim
    n = a.shape[dim]
    # aten clamps out-of-range bounds; mlx requires int32. None = open bound.
    if start is not None:
        start = max(min(start, n), -n)
    if end is not None:
        end = max(min(end, n), -n)
    idx = [slice(None)] * a.ndim
    idx[dim] = slice(start, end, step)
    return a[tuple(idx)]

def _split_sizes(a, sizes, dim):
    idx = list(np.cumsum(sizes))[:-1]
    return tuple(mx.split(a, idx, axis=dim))

def _split_even(a, split_size, dim):
    # torch split(x, ss): pieces of length ss, last piece shorter when
    # sz % ss — explicit sizes, not mx.split's equal-only sections.
    sz = a.shape[dim]
    return _split_sizes(a, [split_size] * (sz // split_size)
                        + ([sz % split_size] if sz % split_size else []), dim)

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


def _as_strided_overlaps(size, stride):
    """True when two index tuples of this (size, stride) can name one
    storage offset. Size-1 dimensions are skipped (their index is always
    0); a stride below 1 (0 = broadcast, negative = reversed) overlaps or
    escapes by definition; otherwise, sorting the remaining dimensions by
    stride descending, each stride must be at least the full span of the
    smaller-strided dimensions after it."""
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
    """The safe non-overlapping subset of aten.as_strided: materialize the
    addressed elements with a gather. The values match torch's view
    exactly; the result is a copy, which read-only consumers cannot tell.
    Overlapping inputs raise: the plan-time pass defers them to the CPU
    path before this ever runs."""
    if _as_strided_overlaps(size, stride):
        raise ValueError("as_strided: overlapping strides are deferred")
    flat = mx.reshape(a, (-1,))
    offsets = mx.full(size, int(offset))
    for i, (s, st) in enumerate(zip(size, stride)):
        shape = [1] * len(size)
        shape[i] = int(s)
        offsets = offsets + mx.arange(int(s)).reshape(shape) * int(st)
    return mx.reshape(mx.take(flat, mx.reshape(offsets, (-1,))), tuple(int(s) for s in size))

def _meshgrid(*tensors, indexing="ij"):
    # torch.meshgrid(*tensors, indexing=) splats the tensor args; the
    # aten signature is Tensor[] so a single list arg can arrive too
    if len(tensors) == 1 and isinstance(tensors[0], (list, tuple)):
        tensors = tuple(tensors[0])
    ts = [_mx(t) for t in tensors]
    # aten requires all inputs same dtype and 0D/1D rank; mx accepts
    # mixed dtypes and silently flattens >1-D input — defer so the CPU
    # fallback raises torch's own error
    if any(t.dtype != ts[0].dtype for t in ts) or any(t.ndim > 1 for t in ts):
        return _raise("meshgrid mixed dtypes or >1-D input")
    return tuple(mx.meshgrid(*ts, indexing=indexing))

def _red(reduction, size_average, reduce):
    # torch legacy kwargs: reduce=False -> "none"; else size_average picks mean/sum.
    if isinstance(reduction, int):
        reduction = {0: "none", 1: "mean", 2: "sum"}[reduction]
    if reduce is not None and not reduce:
        return "none"
    if size_average is not None:
        return "mean" if size_average else "sum"
    return reduction

def _class_last(logits):
    # torch puts the class dim at axis 1 for N>2 shapes; gather needs it last.
    return mx.moveaxis(logits, 1, -1) if _mx(logits).ndim > 2 else logits

def _gather_logp(logp, t):
    return mx.take_along_axis(_mx(logp), t[..., None].astype(mx.int32), axis=-1)[..., 0]

def _reduce_loss(l_i, eff, keep, reduction):
    l_i = l_i * keep
    if reduction == "none":
        return l_i
    if reduction == "sum":
        return mx.sum(l_i)
    return mx.sum(l_i) / mx.maximum(mx.sum(eff * keep), 1e-12)

def _ce(logits, target, weight=None, ignore_index=-100, label_smoothing=0.0, reduction="mean"):
    logits, target = _mx(logits), _mx(target).astype(mx.int32)
    logits = _class_last(logits)
    C = logits.shape[-1]
    lse = mx.logsumexp(logits, axis=-1)
    keep = (target != ignore_index).astype(logits.dtype)
    t = mx.where(target != ignore_index, target, mx.zeros_like(target))
    nll = lse - _gather_logp(logits, t)
    eps = float(label_smoothing or 0.0)
    if weight is not None:
        w = _mx(weight)
        wt, wsum = w[t], mx.sum(w)
    else:
        w, wt, wsum = 1.0, mx.ones_like(nll), C
    l_i = wt * nll
    if eps:
        smooth = (lse * wsum - mx.sum(logits * w, axis=-1)) / C
        l_i = (1 - eps) * l_i + eps * smooth
    # torch mean denom = sum(w[t]) over non-ignored; smoothing adds nothing
    return _reduce_loss(l_i, wt, keep, reduction)

def _nll(logp, target, weight=None, ignore_index=-100, reduction="mean"):
    logp, target = _mx(logp), _mx(target).astype(mx.int32)
    logp = _class_last(logp)
    keep = (target != ignore_index).astype(logp.dtype)
    t = mx.where(target != ignore_index, target, mx.zeros_like(target))
    l = -_gather_logp(logp, t)
    wt = _mx(weight)[t] if weight is not None else mx.ones_like(l)
    return _reduce_loss(wt * l, wt, keep, reduction)

def _ln_backward(gout, x, normalized_shape, mean, rstd, weight, bias, output_mask):
    gout, x = _mx(gout), _mx(x)
    mean, rstd = _mx(mean), _mx(rstd)
    w = _mx(weight) if weight is not None else None
    ndim = len(tuple(normalized_shape))
    axes = tuple(range(x.ndim - ndim, x.ndim))
    # aten returns mean/rstd with keepdims, but callers through aot_autograd
    # and the OpInfo graph can hand them squeezed (shape x.shape[:-ndim]);
    # restore the trailing singletons so they broadcast over normalized dims.
    if mean.ndim < x.ndim:
        shp = mean.shape + (1,) * (x.ndim - mean.ndim)
        mean, rstd = mx.reshape(mean, shp), mx.reshape(rstd, shp)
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

def _gqa_expand(a, hq):
    hk = a.shape[-3]
    if hk == hq:
        return a
    rep = hq // hk
    a = mx.broadcast_to(mx.expand_dims(a, axis=-3),
                        a.shape[:-3] + (hk, rep) + a.shape[-2:])
    return mx.reshape(a, a.shape[:-4] + (hq,) + a.shape[-2:])

def _gqa_reduce(d, hk):
    hq = d.shape[-3]
    if hq == hk:
        return d
    rep = hq // hk
    d = mx.reshape(d, d.shape[:-3] + (hk, rep) + d.shape[-2:])
    return mx.sum(d, axis=-3)

def _slice_backward(g, input_shape, dim, start, end, step=1):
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

def _silu_backward(g, x):
    g, x = _mx(g), _mx(x)
    sig = mx.sigmoid(x)
    return g * sig * (1.0 + x * (1.0 - sig))

def _embedding_dense_backward(go, idx, num_weights, padding_idx,
                              scale_grad_by_freq):
    # aten: grad_output, indices, num_weights, padding_idx, scale_grad_by_freq
    g = _mx(go)
    g = g.reshape(-1, g.shape[-1])
    i = _int_index(idx, "aten.embedding_dense_backward").reshape(-1)
    out = mx.zeros((num_weights, g.shape[-1]), dtype=g.dtype)
    out = out.at[i].add(g)
    if scale_grad_by_freq:
        # counts in int32 keep exactness past 256 (bf16) / 65504 (fp16);
        # the division itself runs in float32 like torch's.
        c = mx.zeros((num_weights,), dtype=mx.int32).at[i].add(
            mx.ones(i.shape, dtype=mx.int32))
        out = (out.astype(mx.float32)
               / mx.maximum(c.astype(mx.float32), 1.0)[:, None]).astype(g.dtype)
    if padding_idx >= 0:
        out = mx.where((mx.arange(num_weights) != padding_idx)[:, None],
                       out, 0.0)
    return out

def _ebag_dense_backward(go, idx, o2b, bs, mi, num_weights,
                         scale_grad_by_freq, mode, psw, pidx):
    # aten._embedding_bag_dense_backward: scatter grad rows back to weight
    # rows. sum/mean: each index position j adds its bag's row of go
    # (scaled by 1/bag_size for mean, by per_sample_weights when given);
    # max: mi is (bags, dim) argmax weight rows, go[b,c] -> grad[mi[b,c], c].
    g = _mx(go).astype(mx.float32)
    nw, dim = int(num_weights), g.shape[-1]
    if mode == 2:
        m = _mx(mi).astype(mx.int32)
        cols = mx.arange(dim, dtype=mx.int32).reshape(1, -1)
        flat = mx.zeros((nw * dim,), dtype=mx.float32).at[
            (m * dim + cols).reshape(-1)].add(g.reshape(-1))
        out = flat.reshape(nw, dim)
    else:
        ii = _mx(idx).astype(mx.int32).reshape(-1)
        b = _mx(o2b).astype(mx.int32).reshape(-1)
        contrib = g[b]
        if mode == 1:
            contrib = contrib / mx.maximum(
                _mx(bs).astype(mx.float32)[b], 1.0)[:, None]
        if psw is not None:
            contrib = contrib * _mx(psw).astype(mx.float32).reshape(-1)[:, None]
        out = mx.zeros((nw, dim), dtype=mx.float32).at[ii].add(contrib)
        if scale_grad_by_freq:
            c = mx.zeros((nw,), dtype=mx.int32).at[ii].add(
                mx.ones(ii.shape, dtype=mx.int32))
            out = out / mx.maximum(c.astype(mx.float32), 1.0)[:, None]
    if pidx >= 0:
        out = mx.where((mx.arange(nw) != pidx)[:, None], out, 0.0)
    return out.astype(_mx(go).dtype)

def _embedding_bag_dense_backward(go, idx, o2b, bs, mi, num_weights,
                                  scale_grad_by_freq, mode, psw,
                                  padding_idx=-1):
    return _ebag_dense_backward(go, idx, o2b, bs, mi, num_weights,
                                scale_grad_by_freq, mode, psw,
                                padding_idx)

def _embedding_bag_backward(go, idx, off, o2b, bs, mi, num_weights,
                            scale_grad_by_freq, mode, sparse, psw,
                            padding_idx=-1):
    if sparse:
        return _raise("sparse embedding_bag backward")
    o = _mx(o2b)
    if o.size != _mx(idx).size and mode != 2:
        # forward returned no offset2bag (mode sum without padding_idx):
        # recompute bag ids from offsets. Positions past the last offset
        # boundary were dropped by the forward — send them to a sink bag
        # appended as an extra all-zero row of go so they contribute nothing.
        j = mx.arange(_mx(idx).size)
        b = mx.sum((j[None, :] >= _mx(off).astype(mx.int32)[:, None]).astype(
            mx.int32), axis=0) - 1
        g = _mx(go)
        sink = g.shape[0]
        o2b = mx.where(b < sink, b, sink)
        go = mx.concatenate(
            [g, mx.zeros((1, g.shape[-1]), dtype=g.dtype)], axis=0)
    return _ebag_dense_backward(go, idx, o2b, bs, mi, num_weights,
                                scale_grad_by_freq, mode, psw,
                                padding_idx)

def _embedding_bag_psw_backward(go, w, idx, off, o2b, mode, padding_idx=-1):
    # grad wrt per_sample_weights[j] = <go[o2b[j]], w[idx[j]]>.
    if mode != 0:
        return _raise("per_sample_weights backward only in sum mode")
    g, wd = _mx(go).astype(mx.float32), _mx(w).astype(mx.float32)
    b = _mx(o2b).astype(mx.int32).reshape(-1)
    ii = _mx(idx).astype(mx.int32).reshape(-1)
    out = mx.sum(g[b] * wd[ii], axis=-1)
    if padding_idx >= 0:
        out = mx.where(ii == padding_idx, 0.0, out)
    return out.astype(_mx(w).dtype)

def _sdpa_bias(q, k, is_causal=False, attn_mask=None, causal_off=0):
    # additive scores bias shared by the flash-cpu/efficient lowerings: an
    # explicit attn_mask wins over is_causal; bool masks mean keep/drop.
    if attn_mask is not None:
        m = _mx(attn_mask)
        return mx.where(m, 0.0, -mx.inf) if m.dtype == mx.bool_ else m
    if not is_causal:
        return None
    sq, sk = q.shape[-2], k.shape[-2]
    keep = mx.less_equal(mx.arange(sk).reshape(1, sk),
                         mx.arange(sq).reshape(sq, 1) + causal_off)
    return mx.where(keep, 0.0, -mx.inf)

def _sdpa_flash_cpu(q, k, v, dropout_p=0.0, is_causal=False, attn_mask=None, scale=None):
    if dropout_p:
        _raise("flash_cpu dropout_p")
    q, k, v = _mx(q), _mx(k), _mx(v)
    k = _gqa_expand(k, q.shape[-3])
    v = _gqa_expand(v, q.shape[-3])
    s = scale if scale is not None else 1.0 / math.sqrt(q.shape[-1])
    bias = _sdpa_bias(q, k, is_causal, attn_mask)
    out = mx.fast.scaled_dot_product_attention(q, k, v, scale=s,
                                                  mask=None if bias is None else bias.astype(q.dtype))
    scores = s * mx.matmul(q.astype(mx.float32),
                           mx.swapaxes(k.astype(mx.float32), -2, -1))
    if bias is not None:
        scores = scores + _mx(bias).astype(mx.float32)
    lse = mx.logsumexp(scores, axis=-1)
    return (out, lse)

def _sdpa_flash_cpu_bwd(gout, q, k, v, out, lse, dropout_p, is_causal,
                        attn_mask=None, scale=None):
    if dropout_p:
        _raise("flash_cpu_bwd dropout_p")
    gout, q, k, v, out = _mx(gout), _mx(q), _mx(k), _mx(v), _mx(out)
    lse = _mx(lse)
    dq_t, dk_t, dv_t = q.dtype, k.dtype, v.dtype
    hk = k.shape[-3]
    k = _gqa_expand(k, q.shape[-3])
    v = _gqa_expand(v, q.shape[-3])
    s = scale if scale is not None else 1.0 / math.sqrt(q.shape[-1])
    bias = _sdpa_bias(q, k, is_causal, attn_mask)
    scores = s * mx.matmul(q.astype(mx.float32),
                           mx.swapaxes(k.astype(mx.float32), -2, -1))
    if bias is not None:
        scores = scores + _mx(bias).astype(mx.float32)
    if lse.ndim == scores.ndim:
        lse = lse[..., 0]
    # backward in fp32: inputs can be bf16/fp16, so gout/out/v/k/q are
    # promoted before the products and dq/dk/dv cast back at the end.
    gout, out = gout.astype(mx.float32), out.astype(mx.float32)
    p = mx.exp(scores - lse[..., None])
    dv = mx.matmul(mx.swapaxes(p, -2, -1), gout)
    dP = mx.matmul(gout, mx.swapaxes(v.astype(mx.float32), -2, -1))
    dsum = mx.sum(gout * out, axis=-1, keepdims=True)
    dS = p * (dP - dsum)
    dq = s * mx.matmul(dS, k.astype(mx.float32))
    dk = s * mx.matmul(mx.swapaxes(dS, -2, -1), q.astype(mx.float32))
    return (dq.astype(dq_t), _gqa_reduce(dk, hk).astype(dk_t),
            _gqa_reduce(dv, hk).astype(dv_t))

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

def _expand(a, *s, **k):
    if len(s) == 1 and isinstance(s[0], (list, tuple)):
        s = tuple(s[0])
    off = len(s) - a.ndim
    if off < 0:
        raise ValueError(f"expand: {len(s)} sizes < {a.ndim} dims")
    def _d(i, x):
        if x != -1:
            return x
        j = i - off  # -1 sentinel: keep input dim, right-aligned
        if j < 0:
            raise ValueError(f"expand: -1 in leading dim {i} has no input dim")
        return a.shape[j]
    return mx.broadcast_to(a, tuple(_d(i, x) for i, x in enumerate(s)))

def _pad_width(a, p):
    pairs = [(0, 0)] * a.ndim
    dims = len(p) // 2
    for i in range(dims):
        pairs[a.ndim - 1 - i] = (int(p[2 * i]), int(p[2 * i + 1]))
    return tuple(pairs)

def _shape_of(a, k):
    if len(a) == 1:
        return tuple(a[0]) if isinstance(a[0], (list, tuple)) else (a[0],)
    return tuple(a) if a else tuple(k.get("size", ()))

def _cat_impl(t, dim=0):
    xs = [_mx(x) for x in t]
    nd = max(x.ndim for x in xs)
    if not -nd <= dim < nd:
        raise IndexError(
            f"Dimension out of range (expected to be in range of [{-nd}, {nd - 1}], but got {dim})")
    keep = [x for x in xs if x.size != 0 or x.ndim == nd]
    if not keep:
        keep = xs
    if len(keep) == 1:
        return keep[0]
    return mx.concatenate(keep, axis=dim % nd)

def _mean(a, dim=None, keepdim=False, dtype=None, **k):
    a = _mx(a)
    # aten casts the INPUT to dtype before the reduction
    if dtype is not None:
        if dtype not in _MX_DT:
            return _raise(f"mean dtype {dtype}")
        a = a.astype(_MX_DT[dtype])
    # torch tolerates dim 0/-1 on a 0-d tensor and reduces nothing
    if a.ndim == 0:
        return a
    axis = tuple(dim) if isinstance(dim, (list, tuple)) else dim
    # an empty dim list reduces all dims in aten
    return mx.mean(a, axis=None if axis == () else axis, keepdims=keepdim)

def _red_axis(a, dim):
    axis = tuple(dim) if isinstance(dim, (list, tuple)) else dim
    return None if axis == () else axis

def _var_impl(a, axis, keepdims, c):
    ax = (axis,) if isinstance(axis, int) else (axis if axis is not None else tuple(range(a.ndim)))
    n = 1
    for d in ax:
        n *= a.shape[d % a.ndim]
    dof = n - float(c)
    if dof <= 0:
        # torch: positive ssq / nonpositive dof -> +inf, zero ssq -> nan
        m0 = mx.mean(a, axis=axis, keepdims=True)
        ssq = mx.sum(mx.square(a - m0), axis=axis, keepdims=keepdims)
        return mx.where(ssq > 0, mx.array(float("inf"), dtype=ssq.dtype),
                        mx.array(float("nan"), dtype=ssq.dtype))
    if float(c).is_integer() and float(c) >= 0:
        return mx.var(a, axis=axis, keepdims=keepdims, ddof=int(c))
    # fractional or negative correction: ssq / (n - c)
    m = mx.mean(a, axis=axis, keepdims=True)
    return mx.sum(mx.square(a - m), axis=axis, keepdims=keepdims) / dof

def _unbias(dim, correction, unbiased):
    # the var/std overloads spell the ddof three ways: .default binds a bool
    # `unbiased` as arg 2 where .dim/.correction bind dim; .dim also takes an
    # `unbiased` kwarg; .correction takes `correction` — normalize to (dim, c)
    if isinstance(dim, bool):
        return None, 1 if dim else 0
    if unbiased is not None and correction is None:
        correction = 1 if unbiased else 0
    return dim, correction

def _var(a, dim=None, correction=None, keepdim=False, unbiased=None, **k):
    a = _mx(a)
    dim, correction = _unbias(dim, correction, unbiased)
    axis = _red_axis(a, dim)
    if a.ndim == 0 or _red_n(a, axis) == 0:
        # scalar/empty inputs: inf/nan scalar and empty-reduce semantics are
        # subtle enough to leave to the CPU fallback (w74 review)
        return _raise(f"var scalar/empty input")
    return _var_impl(a, axis, keepdim, 1 if correction is None else correction)

def _red_n(a, axis):
    if a.ndim == 0:
        return 1
    ax = (axis,) if isinstance(axis, int) else (axis if axis is not None else tuple(range(a.ndim)))
    n = 1
    for d in ax:
        n *= a.shape[d % a.ndim]
    return n

def _std(a, dim=None, correction=None, keepdim=False, unbiased=None, **k):
    a = _mx(a)
    dim, correction = _unbias(dim, correction, unbiased)
    axis = _red_axis(a, dim)
    if a.ndim == 0 or _red_n(a, axis) == 0:
        return _raise(f"std scalar/empty input")
    c = 1 if correction is None else correction
    if float(c).is_integer() and float(c) >= 0 and _red_n(a, axis) - float(c) > 0:
        return mx.std(a, axis=axis, keepdims=keepdim, correction=int(c))
    return mx.sqrt(_var_impl(a, axis, keepdim, c))

def _var_mean(a, dim=None, correction=None, keepdim=False, unbiased=None, **k):
    dim, correction = _unbias(dim, correction, unbiased)
    v = _var(a, dim, correction, keepdim)
    m = _mean(a, dim, keepdim)
    return v, m

def _std_mean(a, dim=None, correction=None, keepdim=False, unbiased=None, **k):
    dim, correction = _unbias(dim, correction, unbiased)
    s = _std(a, dim, correction, keepdim)
    m = _mean(a, dim, keepdim)
    return s, m

def _sum(a, dim=None, keepdim=False, dtype=None, **k):
    a = _mx(a)
    # aten casts the INPUT to dtype before the reduction
    if dtype is not None:
        if dtype not in _MX_DT:
            return _raise(f"sum dtype {dtype}")
        a = a.astype(_MX_DT[dtype])
    # torch tolerates dim 0/-1 on a 0-d tensor and reduces nothing
    if a.ndim == 0:
        return a
    axis = tuple(dim) if isinstance(dim, (list, tuple)) else dim
    # an empty dim list reduces all dims in aten
    return mx.sum(a, axis=None if axis == () else axis, keepdims=keepdim)

_INT_DT = (mx.int8, mx.int16, mx.int32, mx.int64,
           mx.uint8, mx.uint16, mx.uint32, mx.uint64)

def _embedding(a, b, *a_, **k_):
    # F.embedding emits (indices, weight); aten.embedding emits (weight,
    # indices). Indices are integer dtype, weight is float.
    if _has_bool_index((a, b)):
        return _raise("aten.embedding: a bool index tensor is a mask in aten, not an int index")
    am, bm = _mx(a), _mx(b)
    idx, w = (am, bm) if am.dtype in _INT_DT else (bm, am)
    return w[idx.astype(mx.int32)]

def _softmax_fwd(a, dim=-1, half_to_float=False, dtype=None, *, log=False):
    a = _mx(a)
    if dtype is not None:
        if dtype not in _MX_DT:
            return _raise(f"softmax dtype {dtype}")
        a = a.astype(_MX_DT[dtype])
    if not mx.issubdtype(a.dtype, mx.floating):
        return _raise(f"softmax dtype {a.dtype}")

    use_fp32 = a.dtype in (mx.float16, mx.bfloat16)
    out_dtype = mx.float32 if half_to_float and use_fp32 else a.dtype
    if a.size == 0 and -a.ndim <= dim < a.ndim:
        return a.astype(out_dtype)
    if use_fp32:
        a = a.astype(mx.float32)
    shifted = a - mx.max(a, axis=dim, keepdims=True)
    numer = mx.exp(shifted)
    denom = mx.sum(numer, axis=dim, keepdims=True)
    result = shifted - mx.log(denom) if log else numer / denom
    return result.astype(out_dtype)

def _log_softmax_fwd(a, dim, half_to_float=False, dtype=None):
    return _softmax_fwd(a, dim, half_to_float, dtype=dtype, log=True)

def _log_softmax_bwd(g, out, dim, input_dtype=None):
    # d/dx log_softmax: g - softmax(x) * sum(g, dim)  with softmax(x)=exp(out)
    g, out = _mx(g), _mx(out)
    r = g - mx.exp(out) * mx.sum(g, axis=dim, keepdims=True)
    if input_dtype is not None:
        if input_dtype not in _MX_DT:
            return _raise(f"_log_softmax_backward_data input_dtype {input_dtype}")
        r = r.astype(_MX_DT[input_dtype])
    return r

def _sdpa(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):
    kw = {}
    # mlx 0.32's fast binding requires scale explicitly (no default).
    if scale is None:
        scale = 1.0 / math.sqrt(q.shape[-1])
    kw["scale"] = scale
    if attn_mask is not None:
        kw["mask"] = _mx(attn_mask)
    elif is_causal:
        T, S = q.shape[-2], k.shape[-2]
        if T == S:
            kw["mask"] = "causal"
        else:
            kw["mask"] = mx.arange(S)[None, :] <= mx.arange(T)[:, None]
    return mx.fast.scaled_dot_product_attention(q, k, v, **kw)

def _sdpa_eff(q, k, v, attn_bias, compute_log_sumexp, dropout_p=0.0,
              is_causal=False, scale=None):
    # aten._scaled_dot_product_efficient_attention ->
    # (output, logsumexp, philox_seed, philox_offset). is_causal maps to
    # CausalFromTopLeft (causal_off=0).
    if dropout_p not in (0, 0.0):
        return _raise("efficient_attention dropout")
    q, k, v = _mx(q), _mx(k), _mx(v)
    k = _gqa_expand(k, q.shape[-3])
    v = _gqa_expand(v, q.shape[-3])
    s = scale if scale is not None else 1.0 / math.sqrt(q.shape[-1])
    bias = _sdpa_bias(q, k, is_causal, attn_bias)
    out = mx.fast.scaled_dot_product_attention(q, k, v, scale=s,
                                                  mask=None if bias is None else bias.astype(q.dtype))
    scores = s * mx.matmul(q.astype(mx.float32),
                           mx.swapaxes(k.astype(mx.float32), -2, -1))
    if bias is not None:
        scores = scores + _mx(bias).astype(mx.float32)
    lse = mx.logsumexp(scores, axis=-1)
    z = mx.zeros((1,), mx.int64)
    if not compute_log_sumexp:
        lse = mx.zeros(q.shape[:-1] + (0,), mx.float32)
    return (out, lse, z, z)

def _sdpa_eff_fwd(q, k, v, bias, cu_seqlens_q, cu_seqlens_k,
                  max_seqlen_q, max_seqlen_k, dropout_p, custom_mask_type,
                  compute_log_sumexp=False, scale=None, seqlen_k=None,
                  window_size=None):
    # aten._efficient_attention_forward -> 6-tuple
    # (output[BSHD], logsumexp[BHS], philox_seed, philox_offset,
    #  max_seqlen_batch_q:int, max_seqlen_batch_k:int).
    # Unlike _scaled_dot_product_efficient_attention (BHSD), this op's
    # q/k/v are BSHD (attention.cu transposes 1<->2 in and out; lse stays
    # in BHS layout).
    if cu_seqlens_q is not None or cu_seqlens_k is not None:
        return _raise("efficient_attention_forward cu_seqlens")
    if seqlen_k is not None or window_size is not None:
        return _raise("efficient_attention_forward seqlen_k/window_size")
    if dropout_p not in (0, 0.0):
        return _raise("efficient_attention_forward dropout")
    if bias is not None and custom_mask_type != 0:
        return _raise("efficient_attention_forward bias+mask_type")
    if custom_mask_type not in (0, 1, 2):
        return _raise(f"efficient_attention_forward mask_type={custom_mask_type}")
    q, k, v = _mx(q), _mx(k), _mx(v)
    sq, sk = q.shape[1], k.shape[1]
    # BSHD -> BHSD for the mx sdpa / scores below.
    q, k, v = (mx.swapaxes(t, 1, 2) for t in (q, k, v))
    k = _gqa_expand(k, q.shape[-3])
    v = _gqa_expand(v, q.shape[-3])
    # bias is already (B, H, Sq, Sk) per attention.cu; only q/k/v/out are BSHD.
    bias = _mx(bias)
    is_causal = custom_mask_type in (1, 2)
    off = 0 if custom_mask_type == 1 else (sk - sq if custom_mask_type == 2 else 0)
    s = scale if scale is not None else 1.0 / math.sqrt(q.shape[-1])
    b = _sdpa_bias(q, k, is_causal, bias, causal_off=off)
    out = mx.fast.scaled_dot_product_attention(q, k, v, scale=s,
                                                  mask=None if b is None else b.astype(q.dtype))
    out = mx.swapaxes(out, 1, 2)  # BHSD -> BSHD
    scores = s * mx.matmul(q.astype(mx.float32),
                           mx.swapaxes(k.astype(mx.float32), -2, -1))
    if b is not None:
        scores = scores + b.astype(mx.float32)
    lse = mx.logsumexp(scores, axis=-1)
    if not compute_log_sumexp:
        lse = mx.zeros(q.shape[:-1] + (0,), mx.float32)
    z = mx.zeros((1,), mx.int64)
    msq = int(max_seqlen_q) if max_seqlen_q is not None else sq
    msk = int(max_seqlen_k) if max_seqlen_k is not None else sk
    return (out, lse, z, z, msq, msk)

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

def _tup(v, n):
    return tuple(v) if isinstance(v, (list, tuple)) else (v,) * n

def _nhwc(a):
    return _mx(a).transpose(0, *range(2, a.ndim), 1)

def _nchw(a):
    return a.transpose(0, a.ndim - 1, *range(1, a.ndim - 1))

_LANCZOS = (0.99999999999980993, 676.5203681218851, -1259.1392167224028,
            771.32342877765313, -176.61502916214059, 12.507343278686905,
            -0.13857109526572012, 9.9843695780195716e-6,
            1.5056327351493116e-7)

def _lgamma_pos(z):
    # log-gamma for z >= 0.5 via the g=7 Lanczos approximation.
    z = z - 1.0
    s = mx.array(_LANCZOS[0])
    for i, ci in enumerate(_LANCZOS[1:], 1):
        s = s + ci / (z + i)
    t = z + 7.5
    return 0.5 * math.log(2 * math.pi) + (z + 0.5) * mx.log(t) - t + mx.log(s)

def _lgamma(a):
    a = _mx(a).astype(mx.float32)
    lg = mx.where(a < 0.5,
                  math.log(math.pi)
                  - mx.log(mx.abs(mx.sin(math.pi * a)))
                  - _lgamma_pos(1.0 - a),
                  _lgamma_pos(a))
    return mx.where((a <= 0) & (a == mx.floor(a)),
                    mx.array(math.inf), lg)

def _mvlgamma(a, p):
    # log multivariate gamma: p(p-1)/4*log(pi) + sum_j lgamma(a - j/2).
    a = _mx(a)
    out = p * (p - 1) * 0.25 * math.log(math.pi)
    for j in range(p):
        out = out + _lgamma(a - j * 0.5)
    return out

def _digamma(a):
    a = _mx(a).astype(mx.float32)
    # psi(x) = psi(1-x) - pi*cot(pi*x) for x < 0; recur to w >= 6 and use
    # the asymptotic expansion log(w) - 1/(2w) - 1/(12w^2) + ...
    refl = mx.where(a < 0, -math.pi / mx.tan(math.pi * a), 0.0)
    w = mx.where(a < 0, 1.0 - a, a)
    r = mx.zeros_like(w)
    for _ in range(8):
        m = w < 6
        r = r + mx.where(m, 1.0 / w, 0.0)
        w = mx.where(m, w + 1.0, w)
    i2 = 1.0 / (w * w)
    out = (mx.log(w) - 0.5 / w
           - i2 * (1.0 / 12 - i2 * (1.0 / 120 - i2 * (1.0 / 252)))
           - r + refl)
    out = mx.where(a == 0, mx.array(-math.inf), out)
    return mx.where((a < 0) & (a == mx.floor(a)), mx.array(math.nan), out)


def _entr(a):
    a = _mx(a)
    return mx.where(a > 0, -a * mx.log(a),
                    mx.where(a == 0, mx.zeros_like(a), mx.array(-math.inf)))

def _nll_loss_forward(a, target, weight=None, reduction=1, ignore_index=-100):
    if weight is not None:
        return _raise("nll_loss weight")
    a, t = _mx(a), _mx(target).astype(mx.int32)
    # gather class scores along dim 1; covers both nll_loss (N,C) and
    # nll_loss2d (N,C,...) since the target keeps the non-class dims
    lp = mx.take_along_axis(a, mx.expand_dims(t, 1), axis=1).squeeze(1)
    m = t != ignore_index
    tw = mx.sum(m.astype(mx.float32))
    if reduction == 0:
        return (mx.where(m, -lp, 0.0), tw * 0.0)
    return (-mx.sum(mx.where(m, lp, 0.0)) / (tw if reduction == 1 else 1.0), tw)

def _log_sigmoid_forward(a):
    # aten returns (log_sigmoid(x), exp(-|x|)); the buffer feeds backward.
    a = _mx(a)
    out = mx.minimum(a, 0.0) - mx.log1p(mx.exp(-mx.abs(a)))
    return out, mx.exp(-mx.abs(a))

def _mlm_forward(a, target, reduction):
    # aten.multilabel_margin_loss_forward: loss[n] = (1/C) * sum over
    # target slots t and non-target classes i of relu(1-(x[t]-x[i]));
    # second output is the per-class target indicator.
    a, t = _mx(a), _mx(target).astype(mx.int32)
    C = a.shape[-1]
    cls = mx.arange(C)
    is_tgt = mx.any(t[..., None] == cls, axis=-2).astype(a.dtype)
    tk = mx.where(t < 0, mx.zeros_like(t), t)
    xt = mx.take_along_axis(a, tk, axis=-1)          # (..., S)
    diff = mx.maximum(0.0, 1.0 - (xt[..., None] - a[..., None, :]))
    mask = (t >= 0)[..., None] * (1.0 - is_tgt)[..., None, :]
    per = mx.sum(diff * mask, axis=(-2, -1)) / C
    if reduction == 0:
        out = per
    elif reduction == 2:
        out = mx.sum(per)
    else:
        out = mx.mean(per)
    return out, is_tgt

def _gelu_backward(g, a, approximate="none"):
    # aten runs this backward in fp32 opmath and rounds to the input dtype.
    d = a.dtype
    g, a = _mx(g).astype(mx.float32), _mx(a).astype(mx.float32)
    if approximate == "tanh":
        u = math.sqrt(2.0 / math.pi) * (a + 0.044715 * a * a * a)
        t = mx.tanh(u)
        out = _mx(g) * (0.5 * (1.0 + t) + 0.5 * a * (1.0 - t * t) * math.sqrt(2.0 / math.pi) * (1.0 + 3.0 * 0.044715 * a * a))
    else:
        out = _mx(g) * (0.5 * (1.0 + mx.erf(a / math.sqrt(2.0))) + a * mx.exp(-0.5 * a * a) / math.sqrt(2.0 * math.pi))
    return out.astype(d)

def _tanh_backward(g, out):
    # aten tanh_backward: grad * (1 - output^2) in fp32 opmath.
    d = _mx(g).dtype
    g32, o32 = _mx(g).astype(mx.float32), _mx(out).astype(mx.float32)
    return (g32 * (1.0 - o32 * o32)).astype(d)



def _gn_backward(go, x, mean, rstd, w, N, C, HxW, group, mask):
    """aten.native_group_norm_backward: per-(N,group) norm grads."""
    if mask != [True, True, True]:
        return _raise("native_group_norm_backward mask")
    go, x = _mx(go), _mx(x)
    G = int(group)
    cp = C // G
    xhat = (_mx(x).reshape(N, G, cp * HxW) - _mx(mean).reshape(N, G, 1)) \
        * _mx(rstd).reshape(N, G, 1)
    gam = mx.ones((G, cp, 1)) if w is None else \
        mx.broadcast_to(_mx(w).reshape(G, cp, 1), (G, cp, HxW))
    gg = go.reshape(N, G, cp * HxW) * gam.reshape(1, G, cp * HxW)
    m1 = mx.mean(gg, axis=2, keepdims=True)
    m2 = mx.mean(gg * xhat, axis=2, keepdims=True)
    dx = ((gg - m1 - xhat * m2) * _mx(rstd).reshape(N, G, 1)).reshape(x.shape)
    dg = mx.sum(go.reshape(N, G, cp, HxW) * xhat.reshape(N, G, cp, HxW),
                axis=(0, 3)).reshape(C)
    db = mx.sum(go, axis=(0,) + tuple(range(2, go.ndim)))
    return dx, dg, db


def _rrelu_noise(a, noise, lower, upper, training):
    if training:
        return _raise("rrelu_with_noise training (random)")
    x = _mx(a)
    slope = (float(lower) + float(upper)) / 2.0
    return mx.where(x > 0, x, x * slope)


def _rrelu_noise_bw(go, a, noise, lower, upper, training):
    # training: noise already holds 1 at positive positions (written by the
    # forward), so the backward is just go * noise. eval: fixed slope.
    x = _mx(a)
    if training:
        return _mx(go) * _mx(noise).astype(x.dtype)
    slope = mx.array((float(lower) + float(upper)) / 2.0, dtype=x.dtype)
    return _mx(go) * mx.where(x > 0, mx.ones_like(x), slope)


def _cdist_backward(go, x1, x2, p, cdist):
    if p < 0:
        return _raise("_cdist_backward p")
    g, diff = _mx(go)[..., None], _mx(x1)[..., :, None, :] - _mx(x2)[..., None, :, :]
    if p == 0:
        return mx.zeros_like(_mx(x1))
    ad = mx.abs(diff)
    if p == float("inf"):
        m = ad.max(axis=-1, keepdims=True)
        tie = (ad == m).astype(ad.dtype)
        tie = tie / tie.sum(axis=-1, keepdims=True)
        num = mx.sign(diff) * tie
    else:
        num = mx.sign(diff) * mx.power(ad, p - 1) / \
            mx.power(_mx(cdist)[..., None], p - 1)
    return mx.sum(g * num, axis=-2)


def _pdist_pairs(n):
    ij = [(i, j) for i in range(n) for j in range(i + 1, n)]
    return (mx.array([i for i, _ in ij], dtype=mx.int32),
            mx.array([j for _, j in ij], dtype=mx.int32))


def _pdist_backward(go, x, p, pdist):
    x = _mx(x)
    if x.ndim != 2 or p < 0:
        return _raise("_pdist_backward")
    g, dist = _mx(go), _mx(pdist)
    ii, jj = _pdist_pairs(x.shape[0])
    diff = x[ii] - x[jj]
    if p == 0:
        return mx.zeros_like(x)
    ad = mx.abs(diff)
    if p == float("inf"):
        m = ad.max(axis=-1, keepdims=True)
        tie = (ad == m).astype(ad.dtype)
        tie = tie / tie.sum(axis=-1, keepdims=True)
        u = mx.sign(diff) * tie
    else:
        u = mx.sign(diff) * mx.power(ad, p - 1) / \
            mx.power(dist[:, None], p - 1)
    gg = g[:, None] * u
    oh_i = mx.eye(x.shape[0])[ii]
    oh_j = mx.eye(x.shape[0])[jj]
    return mx.sum(oh_i[..., None] * gg[:, None, :], axis=0) - \
        mx.sum(oh_j[..., None] * gg[:, None, :], axis=0)
def _embedding_bag_fwd(w, indices, offsets, scale_grad_by_freq, mode,
                       sparse, per_sample_weights, include_last_offset,
                       padding_idx, forward_only):
    w, idx = _mx(w), _mx(indices)
    offs = [int(o) for o in _mx(offsets).tolist()] if hasattr(
        _mx(offsets), "tolist") else [int(o) for o in offsets]
    nb = len(offs) - 1 if include_last_offset else len(offs)
    nnz = idx.shape[0]
    emb = w[idx.astype(mx.int32)]                       # (nnz, D)
    if per_sample_weights is not None:
        emb = emb * _mx(per_sample_weights).astype(emb.dtype)[:, None]
    drop = (idx.astype(mx.int32) == int(padding_idx)) if padding_idx >= 0 \
        else mx.zeros((nnz,), dtype=mx.bool_)
    # bag id per sample position j: number of end boundaries <= j
    pos = mx.arange(nnz)
    bounds = offs[1:] if include_last_offset else offs[1:] + [idx.shape[0]]
    bag = mx.sum((pos[None, :] >= mx.array(bounds)[:, None]).astype(mx.int32),
                 axis=0)
    valid = bag < nb
    bag = mx.minimum(bag, nb - 1)
    drop = mx.logical_or(drop, mx.logical_not(valid))
    emb = mx.where(drop[:, None], mx.zeros_like(emb), emb)
    oh = mx.equal(bag[:, None], mx.arange(nb)[None, :]).astype(emb.dtype)
    cnt = mx.sum(oh * mx.logical_not(drop)[:, None].astype(emb.dtype), axis=0)
    if mode == 0:
        out = oh.T @ emb
        out = mx.where(cnt[:, None] > 0, out, mx.zeros_like(out))
        o2b = bag if padding_idx >= 0 else mx.zeros((0,), dtype=mx.int32)
        return out, o2b, \
            mx.zeros((nb,), dtype=mx.int32), mx.zeros((nb,), dtype=mx.int32)
    if mode == 1:
        out = (oh.T @ emb) / mx.maximum(cnt[:, None], 1.0)
        out = mx.where(cnt[:, None] > 0, out, mx.zeros_like(out))
        return out, bag, cnt.astype(mx.int32), cnt.astype(mx.int32)
    # mode 2: per-dim max over bag, -inf outside / dropped
    big = mx.array(-3.0e38, dtype=emb.dtype)
    masked = mx.where((oh * mx.logical_not(drop)[:, None])[:, :, None]
                      .astype(mx.bool_), emb[:, None, :], big)
    out = mx.max(masked, axis=0)
    out = mx.where(cnt[:, None] > 0, out, mx.zeros_like(out))
    argp = mx.argmax(masked, axis=0)                    # (nb, D) positions
    mi = idx.astype(mx.int32)[argp.astype(mx.int32)]
    mi = mx.where(cnt[:, None] > 0, mi, mx.zeros_like(mi))
    return out, bag, cnt.astype(mx.int32), mi

def _prelu_kernel_bw(go, a, w):
    x = _mx(a)
    return (_mx(go) * mx.where(x > 0, mx.ones_like(x),
                               _mx(w).astype(x.dtype)),
            _mx(go) * x * (x < 0).astype(x.dtype))
def _fft_scale(norm, n, forward):
    # aten normalization: 0 none (inverse unscaled), 1 ortho (1/sqrt(n)
    # both ways), 2 by-N (inverse 1/n). mx ifftn already applies 1/n, so
    # start from the UNNORMALIZED inverse and multiply.
    if forward:
        return {0: 1.0, 1: 1.0 / math.sqrt(n), 2: 1.0 / n}[norm]
    return {0: float(n), 1: math.sqrt(n), 2: 1.0}[norm]

def _fft_c2c(x, dim, normalization, forward):
    x = _mx(x)
    axes = tuple(int(d) % x.ndim for d in dim)
    n = int(np.prod([x.shape[d] for d in axes]))
    r = mx.fft.fftn(x, axes=axes) if forward else mx.fft.ifftn(x, axes=axes)
    return r * _fft_scale(int(normalization), n, bool(forward))

def _fft_r2c(x, dim, normalization, onesided):
    x = _mx(x)
    axes = tuple(int(d) % x.ndim for d in dim)
    n = int(np.prod([x.shape[d] for d in axes]))
    r = mx.fft.rfftn(x, axes=axes) if onesided else mx.fft.fftn(x, axes=axes)
    return r * _fft_scale(int(normalization), n, True)

def _fft_c2r(x, dim, normalization, last_dim_size):
    x = _mx(x)
    axes = tuple(int(d) % x.ndim for d in dim)
    if axes[-1] != x.ndim - 1:
        return _raise("_fft_c2r non-trailing dim")
    n = int(np.prod([x.shape[d] for d in axes[:-1]])) * int(last_dim_size)
    r = mx.fft.irfftn(x, s=[int(last_dim_size)], axes=axes)
    return r * _fft_scale(int(normalization), n, False)

def _linalg_det(a):
    x = _mx(a)
    lu, piv = mx.linalg.lu_factor(mx.swapaxes(x, -1, -2))
    return mx.linalg.det(x), lu, (piv + 1).astype(mx.int32)

def _linalg_slogdet(a):
    x = _mx(a)
    sign, logabs = mx.linalg.slogdet(x)
    lu, piv = mx.linalg.lu_factor(mx.swapaxes(x, -1, -2))
    return sign, logabs, lu, (piv + 1).astype(mx.int32)

def _linalg_solve_ex_internal(a, b, left=True, check_errors=False):
    # aten._linalg_solve_ex contract: (result, LU, pivots, info).
    x, y = _mx(a), _mx(b)
    r = mx.linalg.solve(x, y) if left else \
        mx.swapaxes(mx.linalg.solve(mx.swapaxes(x, -1, -2),
                                    mx.swapaxes(y, -1, -2)), -1, -2)
    lu, piv = mx.linalg.lu_factor(x)
    info = _first_bad_info(mx.diagonal(lu, axis1=-2, axis2=-1) == 0)
    if check_errors and bool(np.array(mx.any(info != 0)).item()):
        return _raise("_linalg_solve_ex singular")
    return r, lu, (piv + 1).astype(mx.int32), info

def _linalg_eigh(a, UPLO="L", compute_v=True):
    w, v = mx.linalg.eigh(_mx(a), UPLO=UPLO)
    if not compute_v:
        v = mx.zeros((0,), dtype=v.dtype)
    return w, v

def _linalg_svd(a, full_matrices=False, compute_uv=True, driver=None):
    x = _mx(a)
    if full_matrices:
        return _raise("_linalg_svd full_matrices")
    u, sv, vh = mx.linalg.svd(x, compute_uv=compute_uv)
    if not compute_uv:
        e = mx.zeros((0,), dtype=u.dtype)
        return e, sv, e
    k = sv.shape[-1]
    return u[..., :k], sv, vh

def _fused_rms_norm(x, normalized_shape, w, eps):
    x = _mx(x)
    nd = len(normalized_shape)
    rstd = mx.rsqrt(mx.mean(x * x, axis=tuple(range(-nd, 0)))[..., None]
                    + (float(eps) if eps is not None else 0.0))
    out = x * rstd
    if w is not None:
        out = out * _mx(w)
    return out, rstd
def _unfold_impl(a, dim, size, step):
    a = _mx(a)
    dim = dim % a.ndim
    n = a.shape[dim]
    nwin = (n - size) // step + 1
    if nwin <= 0:
        return _raise("unfold range")
    y = mx.moveaxis(a, dim, -1)
    idx = (mx.arange(nwin)[:, None] * step + mx.arange(size)[None, :])
    g = mx.take(y, idx.reshape(-1), axis=-1).reshape(*y.shape[:-1], nwin, size)
    # window count axis belongs at the unfolded dim position, size last
    g = mx.moveaxis(g, -2, dim if dim < g.ndim - 2 else -2)
    return g

def _masked_select(a, mask):
    x = _mx(a)
    # aten refuses non-bool masks; _bool_mask defers rather than astype.
    m = mx.broadcast_to(_bool_mask(mask, "aten.masked_select").astype(mx.int32), x.shape)
    flat = mx.arange(x.size)
    key = (1 - m.reshape(-1)) * x.size + flat
    k = int(mx.sum(m.reshape(-1)).item())
    sel = mx.argsort(key)[:k].astype(mx.int32)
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

def _nll_loss_backward(gout, a, target, weight, reduction, ignore_index, tw):
    # nll_loss_backward / nll_loss2d_backward: x (N,C,*), target (N,*).
    # Per-position grad = -gout*w[target] (/ total_weight for mean),
    # scattered into the target channel; ignore_index positions are 0.
    a, t = _mx(a), _mx(target).astype(mx.int32)
    C = a.shape[1]
    m = t != ignore_index
    # aten device-asserts on targets outside [0, C) that are not
    # ignore_index; a silent all-false mask would zero that gradient row.
    bad = m & ((t < 0) | (t >= C))
    if bool(np.array(mx.any(bad)).item()):
        return _raise("nll_loss_backward target out of range")
    tc = mx.where(m, t, mx.zeros_like(t))
    if weight is not None:
        wsel = _mx(weight)[tc]
    else:
        wsel = mx.ones_like(tc).astype(a.dtype)
    g = -_mx(gout) * wsel
    g = mx.where(m, g, mx.zeros_like(g))
    if reduction == 1:
        g = g / mx.maximum(_mx(tw).astype(a.dtype), 1e-12)
    if g.ndim < a.ndim:
        g = mx.expand_dims(g, 1)
    shp = (1, C) + (1,) * (a.ndim - 2)
    onehot = mx.equal(mx.expand_dims(tc, 1),
                      mx.arange(C).reshape(shp))
    return mx.where(onehot & mx.expand_dims(m, 1), g, mx.zeros_like(a))


def _glu_backward(g, a, dim):
    # GLU splits a into (x, y) halves along dim: da = g*σ(y),
    # db = g*x*σ(y)*(1-σ(y)).
    g, a = _mx(g), _mx(a)
    n = a.shape[dim] // 2
    x = mx.take(a, mx.arange(n), axis=dim)
    y = mx.take(a, n + mx.arange(n), axis=dim)
    sy = mx.sigmoid(y)
    return mx.concatenate([g * sy, g * x * sy * (1 - sy)], axis=dim)


def _hardtanh_backward(g, x, min_val, max_val):
    g, x = _mx(g), _mx(x)
    ok = (x > min_val) & (x < max_val)
    return mx.where(ok, g, mx.zeros_like(g))


def _leaky_relu_backward(g, x, negative_slope, self_is_result):
    g, x = _mx(g), _mx(x)
    return mx.where(x > 0, g, g * negative_slope)


def _logit_backward(g, x, eps):
    xo, x = _opmath_f32(x)
    d = _mx(g) / (x * (1.0 - x))
    if eps is not None:
        lo, hi = eps, 1.0 - eps
        d = mx.where((x >= lo) & (x <= hi), d, mx.zeros_like(d))
    return d.astype(xo.dtype)


def _log_sigmoid_backward(g, x, buffer):
    # grad = g * σ(-x); buffer is e^{-|x|} from the forward.
    g, x, b = _mx(g), _mx(x), _mx(buffer)
    sig = mx.where(x >= 0, b / (1 + b), 1 / (1 + b))
    return g * sig


def _mish_backward(g, x):
    # d/dx x*tanh(softplus(x)) = tanh(sp) + x*σ(x)*(1-tanh(sp)^2).
    xo, xf = _opmath_f32(x)
    sp = mx.logaddexp(xf, mx.zeros_like(xf))
    tsp = mx.tanh(sp)
    sx = mx.sigmoid(xf)
    return (_mx(g) * (tsp + xf * sx * (1 - tsp * tsp))).astype(xo.dtype)


def _red_scale(g, a, reduction):
    # elementwise loss backward: mean divides g by numel(a).
    if reduction == 1:
        return _mx(g) / float(a.size)
    return _mx(g)


def _mse_loss_backward(g, a, t, reduction):
    a, t = _mx(a), _mx(t)
    return _red_scale(g, a, reduction) * 2.0 * (a - t)


def _smooth_l1_loss_backward(g, a, t, reduction, beta):
    a, t = _mx(a), _mx(t)
    d = a - t
    ad = mx.abs(d)
    dl = mx.where(ad < beta, d / beta, mx.sign(d))
    return _red_scale(g, a, reduction) * dl


def _soft_margin_loss_backward(g, a, t, reduction):
    a, t = _mx(a), _mx(t)
    dl = -t / (1.0 + mx.exp(t * a))
    return _red_scale(g, a, reduction) * dl


def _huber_loss_backward(g, a, t, reduction, delta):
    a, t = _mx(a), _mx(t)
    d = a - t
    dl = mx.clip(d, -delta, delta)
    return _red_scale(g, a, reduction) * dl


def _bce_backward(g, a, t, weight, reduction):
    ao, a = _opmath_f32(a)
    t = _opmath_f32(t)[1]
    d = (a - t) / (a * (1.0 - a))
    if weight is not None:
        d = d * _mx(weight)
    return (_red_scale(g, a, reduction) * d).astype(ao.dtype)


def _bn_no_update(x, w, b, rm, rv, momentum, eps):
    """aten._batch_norm_no_update: eval-mode normalize; aux outs empty."""
    x = _mx(x)
    sh = (1, -1) + (1,) * (x.ndim - 2)
    out = (x - _mx(rm).reshape(sh)) * mx.rsqrt(_mx(rv) + eps).reshape(sh)
    if w is not None:
        out = out * _mx(w).reshape(sh)
    if b is not None:
        out = out + _mx(b).reshape(sh)
    e = mx.zeros((0,), dtype=x.dtype)
    return out, e, e, e


def _bn_with_update_functional(x, w, b, rm, rv, momentum, eps):
    """aten._batch_norm_with_update_functional: train normalize + batch
    saves + momentum-updated running stats (unbiased var)."""
    x = _mx(x)
    sh = (1, -1) + (1,) * (x.ndim - 2)
    rd = tuple(d for d in range(x.ndim) if d != 1)
    cnt = x.shape[0] * int(np.prod([x.shape[d] for d in range(2, x.ndim)]))
    bm = mx.mean(x, axis=rd)
    bc = mx.mean((x - bm.reshape(sh)) ** 2, axis=rd)
    iv = mx.rsqrt(bc + eps)
    out = (x - bm.reshape(sh)) * iv.reshape(sh)
    if w is not None:
        out = out * _mx(w).reshape(sh)
    if b is not None:
        out = out + _mx(b).reshape(sh)
    m = float(momentum)
    rm_out = (1 - m) * _mx(rm) + m * bm
    rv_out = (1 - m) * _mx(rv) + m * bc * cnt / (cnt - 1)
    return (out, bm, iv, mx.zeros((0,), dtype=x.dtype), rm_out, rv_out)
def _flat_scatter_back(g0, idx, n):
    # g0 (J, ...), idx (J,) -> out (n, ...) with out[k] = sum of g0 rows
    # whose idx is k.
    oh = mx.equal(mx.arange(n).reshape(n, 1),
                  _mx(idx).astype(mx.int32).reshape(1, -1)).astype(g0.dtype)
    return mx.sum(mx.expand_dims(g0, 0) *
                  oh.reshape(n, -1, *([1] * (g0.ndim - 1))), axis=1)


def _idx_pool_backward(g, indices, spatial):
    # max-pool backward with flat per-(N,C) spatial indices from the
    # forward: grad_x[nc, idx[j]] += g[nc, j].
    g, idx = _mx(g), _mx(indices)
    N, C = g.shape[0], g.shape[1]
    nsp = 1
    for v in spatial:
        nsp *= int(v)
    g3 = g.reshape(N * C, -1)
    i3 = idx.reshape(N * C, -1).astype(mx.int32)
    flat = (i3 + (mx.arange(N * C) * nsp).reshape(-1, 1)).reshape(-1)
    out = _flat_scatter_back(g3.reshape(-1), flat, N * C * nsp)
    return out.reshape(N, C, *[int(v) for v in spatial])


def _avg_pool3d_backward(g, a, kernel_size, stride, padding, ceil_mode,
                         count_include_pad, divisor_override):
    # every output position j scatters g_j / d_j onto its window;
    # d_j is the valid-overlap count (count_include_pad=False), the
    # kernel volume (True), or the override.
    import numpy as np
    a, g = _mx(a), _mx(g)
    k, st, pd = (_tup(v, 3) for v in (kernel_size, stride, padding))
    D, H, W = a.shape[2], a.shape[3], a.shape[4]
    N, C = a.shape[0], a.shape[1]
    nsp, kvol = D * H * W, k[0] * k[1] * k[2]
    outs = []
    for n, ki, si, pi in zip((D, H, W), k, st, pd):
        f = (n + 2 * pi - ki) / si + 1
        outs.append(math.ceil(f) if ceil_mode else math.floor(f))
    od, oh, ow = outs
    idx = np.zeros((od * oh * ow, kvol), dtype=np.int64)
    valid = np.zeros((od * oh * ow, kvol), dtype=bool)
    j = 0
    for z in range(od):
        for y in range(oh):
            for x in range(ow):
                t = 0
                for dz in range(k[0]):
                    zz = z * st[0] - pd[0] + dz
                    for dy in range(k[1]):
                        yy = y * st[1] - pd[1] + dy
                        for dx in range(k[2]):
                            xx = x * st[2] - pd[2] + dx
                            ok = 0 <= zz < D and 0 <= yy < H and 0 <= xx < W
                            valid[j, t] = ok
                            idx[j, t] = (min(max(zz, 0), D - 1) * H +
                                         min(max(yy, 0), H - 1)) * W +                                 min(max(xx, 0), W - 1) if ok else 0
                            t += 1
                j += 1
    nout = od * oh * ow
    if divisor_override is not None:
        d = mx.full((nout,), float(divisor_override))
    elif count_include_pad:
        d = mx.full((nout,), float(kvol))
    else:
        d = mx.maximum(mx.array(valid.sum(1)), 1)
    v = mx.array(valid.reshape(1, nout, kvol))
    pos = mx.array(idx.reshape(1, nout * kvol))
    g3 = g.reshape(N * C, nout)
    vals = mx.where(v, (g3 / d).reshape(N * C, nout, 1),
                    mx.zeros((N * C, nout, kvol))).reshape(N * C, -1)
    flat = (pos + (mx.arange(N * C) * nsp).reshape(-1, 1)).reshape(-1)
    out = _flat_scatter_back(vals.reshape(-1), flat, N * C * nsp)
    return out.reshape(N, C, D, H, W)
def _axis_scatter_back(g, idx, n, ax):
    # scatter-add along axis ax: out[...,k,...] += g[...,j,...] where
    # idx[j] == k.
    g = _mx(g)
    g0 = mx.moveaxis(g, ax, 0)
    out = _flat_scatter_back(g0, idx, n)
    return mx.moveaxis(out, 0, ax)

def _edge_pad_backward(g, a, pad, kind):
    # backward of _edge_pad: every padded position holds a copy of one
    # input element, so grads scatter-add through the same index map.
    a, g = _mx(a), _mx(g)
    npad = len(pad) // 2
    for i in range(npad):
        ax = a.ndim - 1 - i
        l, r = int(pad[2 * i]), int(pad[2 * i + 1])
        n = a.shape[ax]
        out = n + l + r
        if kind == "reflect":
            if l >= n or r >= n:
                return _raise("reflect pad >= dim")
            if n <= 1:
                if l or r:
                    return _raise("reflect pad len-1 dim")
                continue
            p = 2 * (n - 1)
            jm = (mx.arange(out) - l) % p
            idx = mx.where(jm < n, jm, p - jm)
        else:  # edge
            idx = mx.clip(mx.arange(out) - l, 0, n - 1)
        g = _axis_scatter_back(g, idx, n, ax)
    return g

def _upsample_nearest2d_backward(g, output_size, input_size,
                                 scales_h=None, scales_w=None):
    # forward maps out index j to in floor(j*mscale); backward scatters.
    g = _mx(g)
    N, C, H, W = (int(v) for v in input_size)
    oh, ow = (int(v) for v in output_size)
    # upstream quirk: the h axis always maps in/out; the w axis maps
    # floor(j / scale_w) when scale_w is given, else in/out. scale_h is
    # never read.
    for n_in, n_out, ax, sc in ((W, ow, 3, scales_w), (H, oh, 2, None)):
        idx = mx.clip(
            mx.floor(mx.arange(n_out) *
                     (1.0 / sc if sc is not None else n_in / n_out))
            .astype(mx.int32), 0, n_in - 1)
        g = _axis_scatter_back(g, idx, n_in, ax)
    return g

def _unfold_backward(g, input_sizes, dim, size, step):
    # forward view: x.unfold(dim,size,step) -> dims (...nwin...,size);
    # backward sums every window element into slot w*step+k.
    g = _mx(g)
    sizes = [int(v) for v in input_sizes]
    ndim = len(sizes)
    ax = dim % ndim
    n = sizes[ax]
    nwin = (n - size) // step + 1
    w = mx.arange(nwin).reshape(-1, 1) * step
    k = mx.arange(size).reshape(1, -1)
    idx = (w + k).reshape(-1)                       # (nwin*size,)
    rest = [i for i in range(ndim) if i != ax]
    perm = rest + [ax] + [ndim]                     # (rest..., nwin, size)
    gp = mx.transpose(g, perm)
    rshape = gp.shape[:-2]
    gp = gp.reshape(-1, nwin * size)                # (R, nwin*size)
    out = _flat_scatter_back(mx.moveaxis(gp, 1, 0), idx, n)  # (n, R)
    out = mx.moveaxis(out, 1, 0).reshape(*rshape, n)
    perm = perm[:-1]  # the appended size axis is consumed by the scatter
    inv = [perm.index(d) for d in range(ndim)]
    return mx.transpose(out, inv)

def _diagonal_backward(g, input_sizes, offset, dim1, dim2):
    # scatter g[i] into (i + max(0,-off), i + max(0,off)) on the
    # (dim1, dim2) plane of a zeros tensor.
    g = _mx(g)
    sizes = [int(v) for v in input_sizes]
    ndim = len(sizes)
    d1, d2 = dim1 % ndim, dim2 % ndim
    n1, n2 = sizes[d1], sizes[d2]
    L = g.shape[-1]
    i = mx.arange(L)
    flat = (i + max(0, -offset)) * n2 + (i + max(0, offset))
    perm = [d for d in range(ndim) if d not in (d1, d2)] + [d1, d2]
    rest = [sizes[d] for d in perm[:-2]]
    gf = g.reshape(-1, L)                           # (R, L)
    of = _flat_scatter_back(mx.moveaxis(gf, 1, 0), flat, n1 * n2)  # (n1n2, R)
    out = mx.moveaxis(of, 1, 0).reshape(*rest, n1, n2)
    inv = [perm.index(d) for d in range(ndim)]
    return mx.transpose(out, inv)

def _masked_scatter_backward(g, mask, sizes):
    # gather grad_output at the mask's true positions (flat order),
    # zero-padded back out to `sizes`. The count is data-dependent,
    # so it is read eagerly.
    m = _bool_mask(mask, "aten.masked_scatter_backward").reshape(-1)
    g = _mx(g).reshape(-1)
    cnt = int(mx.sum(m.astype(mx.int32)).item())
    pos = mx.argsort(1 - m.astype(mx.int32))[:cnt].astype(mx.int32)
    n = 1
    for v in sizes:
        n *= int(v)
    return mx.pad(g[pos], [[0, n - cnt]]).reshape(tuple(int(v) for v in sizes))

def _native_dropout_backward(g, mask, scale):
    return _mx(g) * _mx(mask).astype(_mx(g).dtype) * scale

def _convolution(x, w, b=None, stride=1, padding=0, dilation=1,
                 transposed=False, output_padding=0, groups=1):
    # aten.convolution: torch layouts NCHW / OIHW; mx weight (O,H,W,I), x NHWC.
    if transposed:
        return _raise("transposed convolution")
    if isinstance(output_padding, (list, tuple)) and any(output_padding):
        return _raise("convolution output_padding")
    nd = x.ndim - 2
    y = mx.conv_general(_nhwc(x), _nhwc(w), stride=_tup(stride, nd),
                        padding=_tup(padding, nd),
                        kernel_dilation=_tup(dilation, nd), groups=groups)
    if b is not None:
        y = y + _mx(b).reshape((1,) * (y.ndim - 1) + (-1,))
    return _nchw(y)

def _convolution_backward(gout, x, w, bias_sizes, stride, padding, dilation,
                          transposed, output_padding, groups, output_mask):
    # grad_input: transposed conv = conv_general(input_dilation=stride, flip=True)
    # with padding d(k-1)-p, plus output_padding folded into the hi pad.
    # grad_weight: batch->groups trick - conv(x^T [batch=Ci, ch=N],
    # gout^T [out=Co, in=N, kernel=(Ho,Wo)], stride=d, kernel_dilation=s),
    # then slice to (kh,kw). Verified vs torch to ~1e-6 (stride 2, pad 1).
    if transposed or groups != 1:
        return _raise("convolution_backward transposed/groups")
    if isinstance(output_padding, (list, tuple)) and any(output_padding):
        return _raise("convolution_backward output_padding")
    nd = x.ndim - 2
    st, pd, dl = _tup(stride, nd), _tup(padding, nd), _tup(dilation, nd)
    gm = _nhwc(gout)
    mask = output_mask if output_mask is not None else (True, True, True)
    gi = gw = gb = None
    if mask[0]:
        wt_t = _mx(w).transpose(1, *range(2, w.ndim), 0)     # (Ci,K...,Co)
        pe = [dl[i] * (w.shape[2 + i] - 1) - pd[i] for i in range(nd)]
        if min(pe) < 0:
            return _raise("convolution_backward neg pad")
        op = [x.shape[2 + i] - ((gout.shape[2 + i] - 1) * st[i]
                                + dl[i] * (w.shape[2 + i] - 1) - 2 * pd[i] + 1)
              for i in range(nd)]
        if min(op) < 0:
            return _raise("convolution_backward neg op")
        gi = _nchw(mx.conv_general(gm, wt_t, input_dilation=st,
                                   kernel_dilation=dl,
                                   padding=(pe, [pe[i] + op[i] for i in range(nd)]),
                                   flip=True))
    if mask[1]:
        xt = _mx(x).transpose(1, *range(2, x.ndim), 0)       # (Ci,S...,N)
        gt = _mx(gout).transpose(1, *range(2, gout.ndim), 0)  # (Co,S'...,N)
        c = mx.conv_general(xt, gt, stride=dl, kernel_dilation=st, padding=pd)
        c = c[tuple([slice(None)] + [slice(0, w.shape[2 + i]) for i in range(nd)]
                    + [slice(None)])]
        gw = c.transpose(c.ndim - 1, 0, *range(1, c.ndim - 1))  # (Co,Ci,K...)
    if mask[2] and bias_sizes:
        gb = mx.sum(gm, axis=(0,) + tuple(range(1, gm.ndim - 1)))
    return (gi, gw, gb)

def _conv1d(a, w, b=None, stride=1, padding=0, dilation=1, groups=1):
    # torch: a NCL or CL (unbatched), w (O, I/groups, K) ; mlx.conv1d: x NLC, w (O, K, I/groups)
    x = _mx(a)
    unbatched = x.ndim == 2
    if unbatched:
        x = x[None]
    x = x.transpose(0, 2, 1)
    wt = _mx(w).transpose(0, 2, 1)  # torch O,I/groups,K -> mlx O,K,I/groups
    st = stride[0] if isinstance(stride, (list, tuple)) else stride
    p = padding[0] if isinstance(padding, (list, tuple)) else padding
    dl = dilation[0] if isinstance(dilation, (list, tuple)) else dilation
    y = mx.conv1d(x, wt, stride=st, padding=p, dilation=dl, groups=groups)
    if b is not None:
        y = y + _mx(b).reshape(1, 1, -1)
    y = y.transpose(0, 2, 1)
    return y[0] if unbatched else y

def _diff(a, n=1, dim=-1, prepend=None, append=None):
    x = _mx(a)
    d = dim % x.ndim
    if prepend is not None:
        x = mx.concatenate([_mx(prepend), x], axis=d)
    if append is not None:
        x = mx.concatenate([x, _mx(append)], axis=d)

    def _s(t, lo, hi):
        idx = [slice(None)] * t.ndim
        idx[d] = slice(lo, hi)
        return t[tuple(idx)]

    for _ in range(n):
        x = _s(x, 1, x.shape[d]) - _s(x, 0, x.shape[d] - 1)
    return x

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

def _diagonal(a, offset: int = 0, dim1: int = 0, dim2: int = 1):
    """aten.diagonal parity: mx.diagonal with torch's axis order kept.

    torch.diagonal reads dim1/dim2 directly (no transposition), returns the
    diagonal as the LAST axis with the leading axes in the original order.
    Negative offsets index below the main diagonal, matching torch.
    """
    x = _mx(a)
    nd = x.ndim
    if nd == 0:
        raise ValueError("diagonal() requires a tensor with at least 1 dimension")
    d1, d2 = dim1 % nd, dim2 % nd
    if d1 == d2:
        raise ValueError("diagonal(): dim1 and dim2 cannot be equal")
    # mx.diagonal follows numpy's contract, which is also torch's: the
    # remaining axes keep their order and the diagonal is appended last.
    return mx.diagonal(x, offset=offset, axis1=d1, axis2=d2)

def _quantile(a, q, interpolation: str = "linear"):
    """aten.quantile parity on a small 1-D input: sort + gather + lerp.

    q is a scalar or 1-D sequence of quantiles in [0, 1]; the result is a
    1-D float tensor with one entry per q (keep_size=False, the default).
    """
    x = _mx(a)
    if x.ndim != 1:
        raise ValueError("quantile() input tensor must be 1-D")
    if not mx.issubdtype(x.dtype, mx.floating):
        # torch raises "input tensor must be either float or double
        # dtype"; defer so the CPU op raises the real error.
        return _raise("quantile() input tensor must be either float or double dtype")
    if bool(mx.isnan(x).any().item()):
        raise ValueError("quantile() input tensor must not contain NaN")
    if interpolation != "linear":
        raise ValueError("quantile() only supports the linear interpolation")
    xs = mx.sort(mx.astype(x, mx.float32))
    n = xs.shape[0]
    if n == 0:
        raise ValueError("quantile() input tensor must contain at least one element")
    qarr = mx.array(q)
    qs = mx.reshape(qarr, (-1,)).astype(mx.float32)
    if bool(mx.any((qs < 0) | (qs > 1)).item()):
        raise ValueError("quantiles must be in the range [0, 1]")
    pos = qs * float(n - 1)
    lo = mx.floor(pos).astype(mx.int32)
    hi = mx.minimum(lo + 1, mx.full(lo.shape, n - 1, mx.int32))
    frac = pos - lo.astype(mx.float32)
    lo_v = mx.take_along_axis(xs, lo, axis=0)
    hi_v = mx.take_along_axis(xs, hi, axis=0)
    return mx.reshape(lo_v + (hi_v - lo_v) * frac, qarr.shape)

def _nanquantile(a, q, interpolation: str = "linear"):
    """aten.nanquantile parity: aten.quantile over the non-NaN entries."""
    x = _mx(a)
    keep = ~mx.isnan(x)
    n_keep = int(mx.sum(keep.astype(mx.int32)).item())
    if n_keep == 0:
        raise ValueError("nanquantile() input tensor must contain at least one non-NaN element")
    # stable compress: sort positions by (dropped-first, position) so the
    # kept entries come out in original order in the first n_keep slots
    order = mx.argsort((1 - keep.astype(mx.int32)) * x.shape[0] + mx.arange(x.shape[0])).astype(mx.int32)
    compressed = mx.take_along_axis(x, order[:n_keep], axis=0)
    return _quantile(compressed, q, interpolation=interpolation)


def _cum_scan_extremum(a, dim, scan, is_max):
    """Shared core for aten.cummax/cummin: torch returns (values, indices)
    where indices give the position where the running extremum was last
    achieved - ties adopt the LATEST position and each NaN adopts once,
    then blocks every later finite value (mx's scans carry the same
    sticky-NaN values)."""
    a = _mx(a)
    dim = (dim if dim is not None else -1) % a.ndim
    vals = scan(a, dim)
    excl = scan(a, dim, inclusive=False)
    better = (a >= excl) if is_max else (a <= excl)
    if mx.issubdtype(a.dtype, mx.floating):
        better = better | mx.isnan(a)
    shape = [1] * a.ndim
    shape[dim] = a.shape[dim]
    pos = mx.broadcast_to(
        mx.arange(a.shape[dim], dtype=mx.int32).reshape(shape), a.shape)
    marked = mx.where(better | (pos == 0), pos,
                      mx.full(a.shape, -1, mx.int32))
    idx = mx.cummax(marked, dim)
    return (vals, idx.astype(mx.int64))


def _cummax(a, dim, **k):
    """aten.cummax: (running max, position where it was last achieved)."""
    return _cum_scan_extremum(a, dim, mx.cummax, True)


def _cummin(a, dim, **k):
    """aten.cummin: (running min, position where it was last achieved)."""
    return _cum_scan_extremum(a, dim, mx.cummin, False)



def _topk(a, k, dim=-1, largest=True, sorted=True):
    """torch.topk parity: returns (values, indices) sorted along dim."""
    a = _mx(a)
    dim = (dim if dim is not None else -1) % a.ndim
    perm = [i for i in range(a.ndim) if i != dim] + [dim]
    at = mx.transpose(a, axes=perm)
    if at.dtype.size > 4:
        # inputs wider than 32 bits have no argsort kernel in the
        # omarchy backend; same CPU-stream guard _searchsorted makes
        with mx.stream(mx.cpu):
            idx = mx.argsort(-at if largest else at, axis=-1)[..., :k].astype(mx.int32)
    else:
        idx = mx.argsort(-at if largest else at, axis=-1)[..., :k].astype(mx.int32)
    vals = mx.take_along_axis(at, idx, axis=-1)
    inv = [perm.index(i) for i in range(a.ndim)]
    return (mx.transpose(vals, axes=inv), mx.transpose(idx, axes=inv).astype(mx.int64))

def _median(a, dim=None, keepdim=False):
    """torch.median parity: the lower middle value along dim (torch takes
    the lower of the two middle slots at even n) and its index in the
    original tensor. Sort + argsort, then the (n-1)//2 slot."""
    a = _mx(a)
    if dim is None:
        s = mx.sort(mx.reshape(a, (-1,)))
        return s[(s.shape[0] - 1) // 2]
    dim %= a.ndim
    # integral sorts run on an explicit CPU stream (no int64 argsort
    # kernel in the omarchy backend); see _mode
    if mx.issubdtype(a.dtype, mx.integer):
        with mx.stream(mx.cpu):
            idx = mx.argsort(a, axis=dim).astype(mx.int32)
    else:
        idx = mx.argsort(a, axis=dim).astype(mx.int32)
    m = (a.shape[dim] - 1) // 2
    sel = mx.take(idx, mx.array([m]), axis=dim)
    vals = mx.take_along_axis(a, sel, axis=dim)
    if not keepdim:
        vals = mx.squeeze(vals, axis=dim)
        sel = mx.squeeze(sel, axis=dim)
    return (vals.astype(a.dtype), sel.astype(mx.int64))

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
            idx = mx.argsort(at, axis=-1).astype(mx.int32)
            v = mx.take_along_axis(at, idx, axis=-1)
    else:
        idx = mx.argsort(at, axis=-1).astype(mx.int32)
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
    pos_ax = (mx.expand_dims(pos, -1) if pos.ndim < v.ndim else pos).astype(mx.int32)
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
            idx = mx.argsort(at, axis=-1).astype(mx.int32)
    else:
        idx = mx.argsort(at, axis=-1).astype(mx.int32)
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


def _amin(a, dim=(), keepdim=False, *a_, **k_):
    # aten.amin(self, int[] dim=[], keepdim) — multi-dim tuple min; an empty
    # dim list reduces every dim, and torch tolerates dim 0/-1 on a 0-d
    # tensor and reduces nothing (same pattern as _sum).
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
    # aten.aminmax(self, *, int? dim=None, keepdim) — a single optional dim:
    # None reduces every dim to two scalars, an int reduces that axis.
    a = _mx(a)
    if a.ndim == 0 and dim is not None:
        return (a, a)
    return (mx.min(a, axis=dim, keepdims=keepdim),
            mx.max(a, axis=dim, keepdims=keepdim))


def _prod(a, dim=None, keepdim=False, dtype=None, **k):
    # aten.prod(self, dtype) and aten.prod.dim_int(self, dim, keepdim, dtype)
    # share the opname: dim arrives positionally as an int or is absent.
    a = _mx(a)
    if dtype is not None:
        if dtype not in _MX_DT:
            return _raise(f"prod dtype {dtype}")
        a = a.astype(_MX_DT[dtype])  # aten casts the INPUT before reducing
    elif _is_integral_dtype(a.dtype):
        # torch.prod promotes integral/bool inputs to int64 when dtype is
        # unset; without it the product also wraps at 2**31.
        a = a.astype(mx.int64)
    if a.ndim == 0:
        return a
    axis = tuple(dim) if isinstance(dim, (list, tuple)) else dim
    return mx.prod(a, axis=None if axis == () else axis, keepdims=keepdim)


def _nanmedian(a, dim=None, keepdim=False):
    """aten.nanmedian parity: the lower middle of the non-NaN elements.
    NaNs sort to the end of an ascending order by replacing them with +inf
    before the argsort (the sorted values still carry the original NaN).
    dim variant returns (values, indices); the index points at a position
    holding the returned value. keepdim needs no extra axis: the gathered
    size-1 axis already sits at dim (the 40149b27e5 rule)."""
    a = _mx(a)
    isnan = (mx.isnan(a) if mx.issubdtype(a.dtype, mx.floating)
             else mx.zeros(a.shape, mx.bool_))
    af = mx.where(isnan, mx.array(float("inf"), a.dtype), a)
    if dim is None:
        # scalar reduce over the whole tensor
        flat = af.reshape(-1)
        flat_nan = isnan.reshape(-1)
        if mx.issubdtype(flat.dtype, mx.integer):
            with mx.stream(mx.cpu):
                idx = mx.argsort(flat, axis=-1).astype(mx.int32)
        else:
            # (isnan, value) lexsort: a masked NaN and a real +inf tie on
            # the sort key, and a plain argsort can put the NaN first.
            # argsort is stable, so ordering by isnan first keeps real
            # +inf ahead of the masked tail inside the tie block.
            i1 = mx.argsort(flat_nan.astype(mx.int32), axis=-1).astype(mx.int32)
            i2 = mx.argsort(mx.take_along_axis(flat, i1, axis=-1), axis=-1).astype(mx.int32)
            idx = mx.take_along_axis(i1, i2, axis=-1)
        v = mx.take_along_axis(a.reshape(-1), idx, axis=-1)
        m = mx.sum(mx.logical_not(flat_nan).astype(mx.int32))
        # all-NaN input: sel clamps to 0 and every position holds NaN anyway
        sel = mx.maximum((m - 1) // 2, 0)
        return mx.take(v, sel).astype(a.dtype)
    dim = dim % a.ndim
    perm = [i for i in range(a.ndim) if i != dim] + [dim]
    at = mx.transpose(a, axes=perm)
    aft = mx.transpose(af, axes=perm)
    # integral sorts run on an explicit CPU stream (no int64 argsort kernel
    # in the omarchy backend); see _mode
    if mx.issubdtype(at.dtype, mx.integer):
        with mx.stream(mx.cpu):
            idx = mx.argsort(aft, axis=-1).astype(mx.int32)
    else:
        isnant0 = mx.transpose(isnan, axes=perm)
        i1 = mx.argsort(isnant0.astype(mx.int32), axis=-1).astype(mx.int32)
        i2 = mx.argsort(mx.take_along_axis(aft, i1, axis=-1), axis=-1).astype(mx.int32)
        idx = mx.take_along_axis(i1, i2, axis=-1)
    v = mx.take_along_axis(at, idx, axis=-1)
    isnant = mx.transpose(isnan, axes=perm)
    m = mx.sum(mx.logical_not(isnant).astype(mx.int32), axis=-1, keepdims=True)
    # all-NaN rows clamp to slot 0 (still a NaN position -> NaN, like torch)
    sel = mx.maximum((m - 1) // 2, 0)
    vals = mx.take_along_axis(v, sel, axis=-1)
    index = mx.take_along_axis(idx, sel, axis=-1)
    inv = [perm.index(i) for i in range(a.ndim)]
    vals = mx.transpose(vals, axes=inv)
    index = mx.transpose(index, axes=inv)
    if not keepdim:
        vals = mx.squeeze(vals, dim)
        index = mx.squeeze(index, dim)
    return (vals.astype(a.dtype), index.astype(mx.int64))


def _is_integral_dtype(dt):
    return mx.issubdtype(dt, mx.integer) or mx.issubdtype(dt, mx.bool_)

def _is_floatish_dtype(dt):
    return (mx.issubdtype(dt, mx.floating)
            or mx.issubdtype(dt, mx.complexfloating))

def _dtype_of(v):
    # dtype of a resolved operand: mx arrays carry theirs; torch Scalar
    # arguments arrive as python numbers and promote like wrapped scalars
    # (float scalar -> default float, int scalar stays integral).
    if isinstance(v, mx.array):
        return v.dtype
    if isinstance(v, bool):
        return mx.bool_
    if isinstance(v, int):
        return mx.int64
    if isinstance(v, float):
        return mx.float32
    return getattr(v, "dtype", mx.float32)

def _torch_comp_dtype(dd, dr, md, mr):
    # torch type promotion (docs "type promotion dtypes"): keep the highest
    # category (float over int; bool is rejected before this runs), then
    # promote among the DIMENSIONED participants of that category when any
    # exist, falling back to the 0-dim ones only when none do. A rank-zero
    # fp32 rhs therefore does not lift a dimensioned fp16 dest (torch
    # computes fp16 and can produce -inf), while a shape-[1] fp32 rhs
    # promotes to fp32.
    pair = ((dd, dr), (md, mr))
    if _is_floatish_dtype(dd) or _is_floatish_dtype(md):
        use = [(t, r) for t, r in pair if _is_floatish_dtype(t)]
        dim = [(t, r) for t, r in use if r > 0]
        use = dim or use
    else:
        dim = [(t, r) for t, r in pair if r > 0]
        use = dim or list(pair)
    dts = [t for t, _ in use]
    return dts[0] if len(dts) == 1 else mx.result_type(*dts)

def _sub_inplace(a, b, alpha=1, **k):
    # aten.sub_.Tensor(self, other, alpha) eager contract: torch promotes,
    # computes, then requires the result to fit the destination shape and
    # cast back to the destination dtype (_inplace_writeback raises the
    # torch-shaped errors for growth / float->int, which surface as a CPU
    # fallback running torch's own check). Reject bool operands first, as
    # the compiled path does. Scale in the destination width for integral
    # operands: (d - k*rhs) mod 2^n equals torch's promote-then-wrap for
    # integral alpha, so a narrow rhs times a wide alpha cannot wrap early;
    # a float alpha promotes the computation to float and the writeback
    # rejects the float->int cast-back, matching torch.
    if isinstance(alpha, bool):
        # torch: boolean alpha is only valid for boolean results, and
        # boolean subtraction is rejected below
        raise RuntimeError("Boolean alpha only supported for Boolean results.")
    d = _mx(a)
    mb = _mx(b)
    # Checks run on the converted mlx dtypes (torch-side _dtype_of maps to
    # torch dtypes, so the earlier torch-dtype comparisons never matched):
    # bool operands are rejected like the compiled path does, and complex
    # operands stay on the torch path - torch rejects a complex result cast
    # into a real in-place destination, and the lowering does not implement
    # torch's real/complex promotion widths; this build has no complex128.
    if d.dtype == mx.bool_ or mb.dtype == mx.bool_:
        raise RuntimeError(
            "Subtraction, the `-` operator, with a bool tensor is "
            "not supported. If you are trying to invert a mask, "
            "use the `~` or `logical_not()` operator instead.")
    if d.dtype == mx.complex64 or mb.dtype == mx.complex64:
        raise RuntimeError("Complex operands are not lowered for in-place subtract.")
    # Compute in the torch operation dtype: both operands promoted, a
    # python float alpha lifting an integral pair to the default float
    # (a python int alpha is weak and changes nothing). Cast both sides
    # there BEFORE scaling so a narrow operand (int8, float16) cannot
    # wrap or overflow early - fp16 rhs 70000 * 0.5 stays finite in the
    # fp32 computation, int8 100 * 2 stays 200 instead of wrapping. The
    # destination only rules the final writeback: shape check, then the
    # comp->dest cast with float->int rejected (torch's in-place error).
    comp = _torch_comp_dtype(d.dtype, d.ndim, mb.dtype, mb.ndim)
    if (not _is_floatish_dtype(d.dtype) and not _is_floatish_dtype(mb.dtype)
            and isinstance(alpha, float)):
        comp = mx.float32
    dc = d.astype(comp) if comp != d.dtype else d
    mb = mb.astype(comp) if comp != mb.dtype else mb
    return _inplace_writeback(d, dc - mb * alpha)

def _rsub(a, b, alpha=1, **k):
    # aten.rsub.Scalar(self, other, alpha): other - alpha * self. Torch
    # rejects subtraction on bool operands, and a floating alpha only when
    # the promoted operand type is integral (int64 self + float other is
    # legal and returns float).
    da, db = _dtype_of(a), _dtype_of(b)
    if da == mx.bool_ or db == mx.bool_:
        raise RuntimeError(
            "Subtraction, the `-` operator, with a bool tensor is not "
            "supported. If you are trying to invert a mask, use the `~` or "
            "`logical_not()` operator instead.")
    if isinstance(alpha, float) and _is_integral_dtype(mx.result_type(da, db)):
        raise RuntimeError(
            "For integral input tensors, the argument alpha must not be a "
            "floating point number")
    return _mx(b) - _mx(a) * alpha

def _index_put(self, indices, values, accumulate=False):
    """aten.index_put(self, indices, values, accumulate=False): advanced-
    indexing assignment on a copy, for the standard case where the index
    tensors enumerate the leading len(indices) dimensions. values
    broadcast to bshape + a.shape[len(indices):], duplicate indices keep
    the last write, and negative indices wrap - all like torch.
    accumulate=True defers: the backend has no atomic scatter primitive
    (the executor falls back to torch CPU, which is torch's own
    accumulate semantics)."""
    if accumulate:
        return _raise("aten.index_put accumulate=True: no atomic scatter primitive")
    a = _mx(self)
    if not isinstance(indices, (tuple, list)):
        indices = (indices,)
    n_adv = len(indices)
    if a.ndim < n_adv:
        return _raise("aten.index_put: more index tensors than dims")
    if any(t is None for t in indices):
        return _raise("aten.index_put: None index entries")
    # aten reads bool index tensors as masks (masked positions), not as
    # 0/1 integers - defer rather than write the wrong positions.
    if any(mx.issubdtype(_mx(t).dtype, mx.bool_) for t in indices):
        return _raise("aten.index_put: bool mask indices")
    idx_ts = []
    for i, t in enumerate(indices):
        tt = _mx(t).astype(mx.int32)
        dim_sz = a.shape[i]
        tt = tt + dim_sz * (tt < 0)  # negative indices wrap, like torch
        if bool(((tt < 0) | (tt >= dim_sz)).any().item()):
            return _raise("aten.index_put: index out of range")
        idx_ts.append(tt)
    # torch advanced-index rules: broadcast the index tensors to one shape
    bshape = np.broadcast_shapes(*[tuple(t.shape) for t in idx_ts])
    idx_ts = [mx.broadcast_to(t, bshape) for t in idx_ts]
    trailing = int(np.prod(a.shape[n_adv:])) if a.ndim > n_adv else 1
    # group-linear position inside the leading n_adv dims (row-major)
    lin = mx.zeros(bshape, mx.int32)
    stride = 1
    for i in range(n_adv - 1, -1, -1):
        lin = lin + idx_ts[i] * stride
        stride *= a.shape[i]
    lin_flat = lin.reshape(-1)
    nb = int(lin_flat.shape[0])
    flat = a.reshape(-1)
    pos = mx.arange(int(flat.shape[0]), dtype=mx.int32)
    grp, tail = pos // trailing, pos % trailing
    # last write wins: the largest matching index slot per output element
    # (one numel x bshape compare - fine at lowering-graph scale, O(n*B)
    # memory if both are large)
    sel = mx.max((grp[:, None] == lin_flat[None, :]).astype(mx.int32)
                 * (mx.arange(nb, dtype=mx.int32) + 1)[None, :], axis=1)
    vshape = tuple(bshape) + tuple(a.shape[n_adv:])
    vals_b = mx.broadcast_to(_mx(values), vshape).astype(a.dtype).reshape(-1)
    upd = mx.take(vals_b, mx.maximum((sel - 1) * trailing + tail, 0))
    out_flat = mx.where(sel > 0, upd, flat)
    return out_flat.reshape(a.shape).astype(a.dtype)

def _index_dim_ctx(self, dim, index, source=None, wrap_neg=False):
    """Shared contract for the dim-scoped index siblings (index_add /
    index_copy / index_fill): one 1-D index tensor along a resolved dim,
    out-of-range refuses, source rank/shape/dtype match self with dim
    sized to index.numel(). wrap_neg marks the ops whose torch contract
    wraps negatives (index_fill); index_add/index_copy refuse them.
    Returns (a, dim, idx, n, outer, inner). Raises via _raise (the
    executor's torch fallback)."""
    a = _mx(self)
    if a.ndim == 0:
        return _raise("aten.index op: 0-dim self")
    if not isinstance(index, (tuple, list)):
        index = (index,)
    if len(index) != 1 or getattr(index[0], "ndim", 1) > 1:
        return _raise("aten.index op: index must be one 1-D tensor")
    if dim is None:
        return _raise("aten.index op: dim required")
    if isinstance(dim, (tuple, list)) or hasattr(dim, "ndim"):
        if getattr(dim, "numel", lambda: 1)() != 1 and getattr(
                dim, "size", lambda: [1])()[0] != 1:
            return _raise("aten.index op: dim tensor must be 0-dim/1-elem")
        dim = int(_mx(dim).reshape(-1)[0].item())
    if dim < 0:
        dim += a.ndim
    if not 0 <= dim < a.ndim:
        return _raise("aten.index op: dim out of range")
    idx = _mx(index[0]).reshape(-1)
    if not mx.issubdtype(idx.dtype, mx.integer):
        # float indices would truncate silently in the int32 cast; torch
        # requires int32/int64 index dtypes
        return _raise("aten.index op: non-integral index dtype")
    idx = idx.astype(mx.int32)
    n = int(idx.shape[0])
    if source is not None:
        src = _mx(source)
        if isinstance(src, mx.array) and src.dtype != a.dtype:
            return _raise("aten.index op: source dtype must match self")
        if src.ndim != a.ndim:
            return _raise("aten.index op: source rank must match self")
        want = tuple(a.shape[:dim]) + (n,) + tuple(a.shape[dim + 1:])
        if tuple(src.shape) != want:
            return _raise(
                f"aten.index op: source shape {tuple(src.shape)} != {want}")
    if wrap_neg:
        idx = idx + a.shape[dim] * (idx < 0)  # index_fill wraps, like torch
    if bool(((idx < 0) | (idx >= a.shape[dim])).any().item()):
        return _raise("aten.index op: index out of range")
    outer = int(np.prod(a.shape[:dim])) if dim else 1
    inner = int(np.prod(a.shape[dim + 1:])) if dim < a.ndim - 1 else 1
    return a, dim, idx, n, outer, inner

def _index_add(self, dim, index, source, alpha=1):
    """aten.index_add(self, dim, index, source, alpha=1): source values
    accumulate-add at the indexed dim slots - duplicates SUM (torch's
    accumulate semantics), unlike index_put's last-write-wins. Same
    compare-matrix composition as index_put at lowering-graph scale,
    folded through a matmul so every matching slot contributes exactly
    once per output element."""
    a, dim, idx, n, outer, inner = _index_dim_ctx(self, dim, index, source)
    if bool((idx < 0).any().item()):
        # torch's index_add does not wrap negatives (index out of range)
        return _raise("aten.index_add: negative indices (torch refuses)")
    src = _mx(source)
    rt = mx.result_type(a.dtype, src.dtype)
    if isinstance(alpha, float) and _is_integral_dtype(rt):
        return _raise(
            "aten.index_add: a floating alpha with integral operands")
    vals = src.reshape(outer, n, inner).astype(rt)
    if alpha != 1:
        vals = vals * alpha
    if _is_integral_dtype(rt):
        # exact integer accumulation: scatter-add in the value dtype
        # (the f32 matmul drops low bits above 2**24)
        flat = a.astype(rt).reshape(-1)
        lin = (mx.arange(outer)[:, None, None] * (a.shape[dim] * inner)
               + idx[None, :, None] * inner
               + mx.arange(inner)[None, None, :]).reshape(-1)
        out = flat.at[lin].add(vals.reshape(-1))
        return out.reshape(a.shape).astype(a.dtype)
    # slots x n mask @ n x inner = the per-slot accumulated contribution
    # (each match contributes exactly once; the sum is order-free up to
    # the matmul's own reduction order)
    mask = (idx[None, :] == mx.arange(a.shape[dim], dtype=mx.int32)[:, None])
    contrib = (mask.astype(mx.float32)[None, :, :]
               @ vals.astype(mx.float32)).astype(vals.dtype)
    return (a.astype(rt) + contrib.reshape(a.shape)).astype(a.dtype)

def _index_copy(self, dim, index, source):
    """aten.index_copy(self, dim, index, source): assign source rows at
    the indexed dim slots. Torch leaves duplicate indices undefined; the
    same last-write-wins slot rule as index_put picks the largest
    matching slot per position deterministically."""
    a, dim, idx, n, outer, inner = _index_dim_ctx(self, dim, index, source)
    vals = _mx(source).reshape(outer, n, inner).astype(a.dtype)
    slots = mx.arange(a.shape[dim], dtype=mx.int32)
    sel = mx.max((idx[None, :] == slots[:, None]).astype(mx.int32)
                 * (mx.arange(n, dtype=mx.int32) + 1)[None, :], axis=1)
    chosen = mx.take(vals, mx.maximum(sel - 1, 0), axis=1)
    base = a.reshape(outer, a.shape[dim], inner)
    upd = mx.where((sel > 0)[None, :, None], chosen, base)
    return upd.reshape(a.shape).astype(a.dtype)

def _index_fill(self, dim, index, value):
    """aten.index_fill(self, dim, index, value): broadcast a scalar (or
    0-dim tensor) into the indexed dim slots, everything else unchanged."""
    a, dim, idx, _n, outer, inner = _index_dim_ctx(self, dim, index,
                                                   wrap_neg=True)
    if isinstance(value, (tuple, list)) or (
            hasattr(value, "ndim") and getattr(_mx(value), "size", 1) != 1):
        return _raise("aten.index_fill: value must be a scalar")
    slots = mx.arange(a.shape[dim], dtype=mx.int32)
    hit = (idx[None, :] == slots[:, None]).any(axis=1)
    base = a.reshape(outer, a.shape[dim], inner)
    v = mx.array(value if not hasattr(value, "ndim") else _mx(value).item(),
                 dtype=a.dtype)
    upd = mx.where(hit[None, :, None], v, base)
    return upd.reshape(a.shape).astype(a.dtype)


def _index_put(self, indices, values, accumulate=False):
    """aten.index_put(self, indices, values, accumulate=False): advanced-
    indexing assignment on a copy, for the standard case where the index
    tensors enumerate the leading len(indices) dimensions. values
    broadcast to bshape + a.shape[len(indices):], duplicate indices keep
    the last write, and negative indices wrap - all like torch.
    accumulate=True defers: the backend has no atomic scatter primitive
    (the executor falls back to torch CPU, which is torch's own
    accumulate semantics)."""
    if accumulate:
        return _raise("aten.index_put accumulate=True: no atomic scatter primitive")
    a = _mx(self)
    if not isinstance(indices, (tuple, list)):
        indices = (indices,)
    n_adv = len(indices)
    if a.ndim < n_adv:
        return _raise("aten.index_put: more index tensors than dims")
    if any(t is None for t in indices):
        return _raise("aten.index_put: None index entries")
    # aten reads bool index tensors as masks (masked positions), not as
    # 0/1 integers - defer rather than write the wrong positions.
    if any(mx.issubdtype(_mx(t).dtype, mx.bool_) for t in indices):
        return _raise("aten.index_put: bool mask indices")
    # torch accepts long/int/byte indices only; a float index would
    # truncate silently in the int32 cast below, so defer.
    if any(not mx.issubdtype(_mx(t).dtype, mx.integer) for t in indices):
        return _raise("aten.index_put: non-integral index dtype")
    idx_ts = []
    for i, t in enumerate(indices):
        tt = _mx(t).astype(mx.int32)
        dim_sz = a.shape[i]
        tt = tt + dim_sz * (tt < 0)  # negative indices wrap, like torch
        if bool(((tt < 0) | (tt >= dim_sz)).any().item()):
            return _raise("aten.index_put: index out of range")
        idx_ts.append(tt)
    # torch advanced-index rules: broadcast the index tensors to one shape
    bshape = np.broadcast_shapes(*[tuple(t.shape) for t in idx_ts])
    idx_ts = [mx.broadcast_to(t, bshape) for t in idx_ts]
    trailing = int(np.prod(a.shape[n_adv:])) if a.ndim > n_adv else 1
    # group-linear position inside the leading n_adv dims (row-major)
    lin = mx.zeros(bshape, mx.int32)
    stride = 1
    for i in range(n_adv - 1, -1, -1):
        lin = lin + idx_ts[i] * stride
        stride *= a.shape[i]
    lin_flat = lin.reshape(-1)
    nb = int(lin_flat.shape[0])
    flat = a.reshape(-1)
    pos = mx.arange(int(flat.shape[0]), dtype=mx.int32)
    grp, tail = pos // trailing, pos % trailing
    # last write wins: the largest matching index slot per output element
    # (one numel x bshape compare - fine at lowering-graph scale, O(n*B)
    # memory if both are large)
    sel = mx.max((grp[:, None] == lin_flat[None, :]).astype(mx.int32)
                 * (mx.arange(nb, dtype=mx.int32) + 1)[None, :], axis=1)
    vshape = tuple(bshape) + tuple(a.shape[n_adv:])
    vv = _mx(values)
    if isinstance(vv, mx.array) and vv.dtype != a.dtype:
        return _raise("aten.index_put: values dtype must match self dtype")
    vals_b = mx.broadcast_to(vv, vshape).astype(a.dtype).reshape(-1)
    upd = mx.take(vals_b, mx.maximum((sel - 1) * trailing + tail, 0))
    out_flat = mx.where(sel > 0, upd, flat)
    return out_flat.reshape(a.shape).astype(a.dtype)
def _alpha_arith(a, b, alpha, sign):
    # aten.add/sub (self, other, *, alpha=1): self +/- alpha*other. Torch
    # rejects sub on bool operands and a floating alpha when the promoted
    # operand type is integral (int64 self + float other is legal and
    # returns float).
    da, db = _dtype_of(a), _dtype_of(b)
    if sign < 0 and (da == mx.bool_ or db == mx.bool_):
        raise RuntimeError(
            "Subtraction, the `-` operator, with a bool tensor is not "
            "supported. If you are trying to invert a mask, use the `~` or "
            "`logical_not()` operator instead.")
    rt = mx.result_type(da, db)
    if isinstance(alpha, float) and _is_integral_dtype(rt):
        raise RuntimeError(
            "For integral input tensors, the argument alpha must not be a "
            "floating point number")
    # Compute in the promoted dtype: alpha*other in other's own dtype can
    # overflow before promotion (f16 40000 * 2 = inf vs f32 80000).
    ma, mb = _mx(a), _mx(b)
    ma = ma.astype(rt) if isinstance(ma, mx.array) else mx.array(ma, dtype=rt)
    mb = mb.astype(rt) if isinstance(mb, mx.array) else mx.array(mb, dtype=rt)
    return _ar(ma + sign * (alpha * mb))

def _ar(v):
    # Scalar-only calls (aten.mul.default(2, 3)) reach the specs with no mx
    # operand; a bare Python number would leave the graph output unboxed.
    # Box with torch's scalar dtypes (int64 for ints) — assert_close checks.
    if isinstance(v, mx.array):
        return v
    if isinstance(v, int) and not isinstance(v, bool):
        return mx.array(v, dtype=mx.int64)
    return mx.array(v)

def _atan2(y, x):
    # IEEE signed-zero quadrants: atan2(+0, -0) = +pi, atan2(-0, -0) = -pi.
    # The Vulkan atan2 kernel drops the sign of a zero x; 1/+-0 = +-inf
    # recovers it (no mx.signbit in the wheel). Only the (+/-0, -0) pairs
    # are wrong: nonzero and NaN y stay on mx.atan2.
    y, x = _mx(y), _mx(x)
    r = mx.atan2(y, x)
    x_neg0 = (x == 0) & (1.0 / x < 0)
    fix = mx.where(1.0 / y < 0, -math.pi, math.pi).astype(r.dtype)
    return mx.where(x_neg0 & (y == 0), fix, r)

def _hypot(a, b):
    # Scaled form: hi * sqrt(1 + (lo/hi)^2) never squares a large input,
    # so 1e200-scale values do not overflow (aten.hypot contract). The
    # where keeps hypot(0, 0) = 0 instead of 0/0 NaN; the isinf mask
    # keeps hypot(inf, inf) = inf instead of the inf/inf NaN.
    a, b = mx.abs(_mx(a)), mx.abs(_mx(b))
    hi, lo = mx.maximum(a, b), mx.minimum(a, b)
    scaled = mx.where(hi == 0, hi, hi * mx.sqrt(1.0 + (lo / hi) ** 2))
    return mx.where(mx.isinf(hi), hi, scaled)

def _logaddexp2(a, b):
    # Base-2 logaddexp: max + log2(1 + 2^-|a-b|). Asymmetric infinities
    # fall out exactly (logaddexp2(inf, -inf) = inf), and any infinite
    # max is already the answer - equal +infs would otherwise NaN on
    # |inf - inf|, equal -infs are -inf either way.
    a, b = _mx(a), _mx(b)
    ln2 = math.log(2.0)
    # Fold the base change into the stable natural-log form
    # (log(e^{a·ln2} + e^{b·ln2}) / ln2); mx.exp2 does not exist in
    # this mlx build.
    return mx.logaddexp(a * ln2, b * ln2) / ln2

def _logcumsumexp(a, dim=-1):
    # Stable cumulative logsumexp: shift by the row max over the finite
    # prefix, then map the all--inf row (max = -inf makes x - m NaN)
    # back to -inf. aten ends the prefix at the first non-finite entry:
    # +inf gives +inf from there on, NaN gives NaN - neither poisons
    # the positions before it.
    x = _mx(a)
    if mx.issubdtype(x.dtype, mx.floating):
        pos = mx.isposinf(x)
        nan = mx.isnan(x)
    else:
        pos = nan = mx.zeros(x.shape, mx.bool_)
    xf = mx.where(pos | nan, mx.array(float("-inf"), x.dtype), x)
    m = mx.stop_gradient(mx.max(xf, axis=dim, keepdims=True))
    c = mx.log(mx.cumsum(mx.exp(xf - m), axis=dim)) + m
    c = mx.where(mx.isnan(c), m, c)
    seen_pos = mx.cummax(pos.astype(mx.int32), dim) > 0
    seen_nan = mx.cummax(nan.astype(mx.int32), dim) > 0
    c = mx.where(seen_pos, mx.array(float("inf"), c.dtype), c)
    return mx.where(seen_nan, mx.array(float("nan"), c.dtype), c)

def _astype(v, dt):
    v = _mx(v)
    return v.astype(dt) if isinstance(v, mx.array) else v

def _has_0d_mixed(*vs):
    # torch promotes 0-dim tensors weakly — they cannot raise the result
    # above a non-0-dim operand's dtype. Mixed-dtype inputs with a 0-dim
    # operand follow rules subtle enough to leave to the torch fallback.
    ts = [v for v in vs if isinstance(v, (mx.array, torch.Tensor))]
    if not any(v.ndim == 0 for v in ts):
        return False
    return len({_dtype_of(v) for v in ts}) > 1

def _addcmul(a, t1, t2, value=1, **k):
    # aten.addcmul(input, t1, t2, *, value=1): input + value*t1*t2. Bool
    # has no kernel; on integral operands the wrapped value scalar takes
    # the tensor dtype (fractional value truncates). Operands evaluate at
    # the common dtype — fp32 opmath for the low-precision floats — so
    # neither narrow ints nor fp16 intermediates overflow before
    # promotion; value applies to t1 first like torch.
    if _has_0d_mixed(a, t1, t2):
        return _raise("addcmul 0-dim mixed-dtype operand")
    dt = mx.result_type(mx.result_type(_dtype_of(a), _dtype_of(t1)),
                        _dtype_of(t2))
    if dt == mx.bool_:
        raise NotImplementedError(
            '"addcmul" not implemented for \'Bool\'')
    if isinstance(value, float) and _is_integral_dtype(dt):
        value = int(value)
    cd = mx.float32 if (dt == mx.float16 or dt == mx.bfloat16) else dt
    return (_astype(a, cd) + (value * _astype(t1, cd))
            * _astype(t2, cd)).astype(dt)

def _addcdiv(a, t1, t2, value=1, **k):
    # aten.addcdiv(input, t1, t2, *, value=1): input + value*t1/t2. Torch
    # rejects integral division operands regardless of self's dtype
    # (integer division unsupported); same common-dtype eval as addcmul.
    if _has_0d_mixed(a, t1, t2):
        return _raise("addcdiv 0-dim mixed-dtype operand")
    if _is_integral_dtype(
            mx.result_type(_dtype_of(t1), _dtype_of(t2))):
        raise RuntimeError(
            "Integer division with addcdiv is no longer supported, and in "
            "a future release addcdiv will perform a true division like "
            "tensor1.true_divide(tensor2)")
    dt = mx.result_type(mx.result_type(_dtype_of(a), _dtype_of(t1)),
                        _dtype_of(t2))
    cd = mx.float32 if (dt == mx.float16 or dt == mx.bfloat16) else dt
    return (_astype(a, cd) + (value * _astype(t1, cd))
            / _astype(t2, cd)).astype(dt)

def _cumsum(a, dim, dtype=None):
    # aten.cumsum(x, dim, dtype=): per the torch docs the input is cast
    # to dtype BEFORE the operation (same contract as the reductions).
    a = _mx(a)
    if dtype is not None:
        if dtype not in _MX_DT:
            return _raise(f"cumsum dtype {dtype}")
        a = a.astype(_MX_DT[dtype])
    return mx.cumsum(a, axis=dim)

def _cumprod(a, dim, dtype=None):
    # aten.cumprod(x, dim, dtype=): same cast-before-op contract as cumsum.
    a = _mx(a)
    if dtype is not None:
        if dtype not in _MX_DT:
            return _raise(f"cumprod dtype {dtype}")
        a = a.astype(_MX_DT[dtype])
    return mx.cumprod(a, axis=dim)

def _arange(*a, **k):
    # torch.arange(end) | (start, end[, step]); dynamo may pass everything
    # as kwargs (start/end/step/dtype/device) — fold them into positional.
    args = list(a)
    if not args and "start" in k:
        args.append(k["start"])
    if "end" in k and len(args) < 2:
        args.append(k["end"])
    if "step" in k and len(args) < 3:
        if len(args) == 1:
            args.insert(0, 0)
        args.append(k["step"])
    dtype = _q71_dt(k)
    if dtype is None and all(type(v) is int for v in args):
        dtype = mx.int64   # torch.arange defaults to int64 for integral args
    return mx.arange(*args, dtype=dtype)

def _histc(a, bins=100, min=None, max=None, **kw):
    """torch.histc parity: equal-width bins over [min, max], out-of-range dropped,
    the right edge inclusive. min==0 and max==0 (or both None) = the input min/max."""
    x = mx.flatten(_mx(a).astype(mx.float32))
    nb = int(bins)
    if nb <= 0:
        raise ValueError("histc needs bins >= 1")
    auto = (min is None or min == 0) and (max is None or max == 0)
    lo = float(mx.min(x).item()) if auto else float(min)
    hi = float(mx.max(x).item()) if auto else float(max)
    if hi < lo:
        raise ValueError("histc needs max >= min")
    if hi == lo:
        # torch widens a collapsed range to [v-0.5, v+0.5]; without this the
        # width is 0 and (x - lo) / width puts the whole mass in bin 0
        lo, hi = lo - 0.5, hi + 0.5
    width = (hi - lo) / nb
    idx = mx.clip(mx.floor((x - lo) / width).astype(mx.int32), 0, nb - 1)
    keep = ((x >= lo) & (x <= hi)).astype(mx.float32)
    return (mx.eye(nb, nb)[idx].astype(mx.float32) * keep[:, None]).sum(axis=0)

def _histogram(a, bins=10, range=None, weight=None, density=False, **kw):
    """torch.histogram parity: returns (hist, bin_edges). An int bin count builds
    equal-width edges over the (lo, hi) range (default = the input min/max); a list
    of edges is used as-is. Per-sample weights replace counts; density=True
    normalizes so mass * width integrates to 1. Out-of-range samples drop."""
    x = mx.flatten(_mx(a).astype(mx.float32))
    if isinstance(bins, (list, tuple)):
        edges = mx.array([float(e) for e in bins])
        nb = len(bins) - 1
    else:
        nb = int(bins)
        if range is not None:
            lo, hi = float(range[0]), float(range[1])
        else:
            lo = float(mx.min(x).item())
            hi = float(mx.max(x).item())
        edges = lo + (hi - lo) * (mx.arange(nb + 1, dtype=mx.float32) / nb)
    if nb <= 0:
        raise ValueError("histogram needs bins >= 1")
    lo = float(edges[0].item())
    hi = float(edges[-1].item())
    if hi < lo:
        raise ValueError("histogram needs a rising edge sequence")
    width = (hi - lo) / nb
    keep = ((x >= lo) & (x <= hi)).astype(mx.float32)
    interior = edges[1:-1]
    if interior.shape[0] > 0:
        idx = (x[:, None] >= interior[None, :]).astype(mx.int32).sum(axis=1)
    else:
        idx = mx.zeros_like(x).astype(mx.int32)
    onehot = mx.eye(nb, nb)[idx].astype(mx.float32) * keep[:, None]
    if weight is not None:
        w = _mx(weight).astype(mx.float32) * keep
        hist = (onehot * w[:, None]).sum(axis=0)
    else:
        hist = onehot.sum(axis=0)
    if density:
        # torch normalizes by the PER-BIN widths, not one uniform width —
        # a non-uniform (list) edge sequence has unequal bin widths
        widths = edges[1:] - edges[:-1]
        hist = hist / (hist.sum() * widths)
    return hist.astype(_mx(a).dtype), edges

def _multinomial(probs, num_samples, replacement=False, **kw):
    """torch.multinomial parity: draws from probability rows along the last dim.
    replacement=False is top-k of Gumbel-perturbed log-probs (exact);
    replacement=True is independent categorical draws on the logits."""
    p = _mx(probs)
    lp = mx.log(p)
    if replacement:
        return mx.random.categorical(lp, num_samples=num_samples).astype(mx.int64)
    return mx.argsort(-(lp + mx.random.gumbel(p.shape)), axis=-1)[..., :num_samples].astype(mx.int64)

def _ntuple(v, nd):
    """int-or-sequence aten spatial param -> per-dim tuple."""
    if isinstance(v, (list, tuple)):
        return tuple(int(t) for t in v)
    return (int(v),) * nd

def _sliding(x, axis, size, step, win_step=1):
    """Split `axis` into (n_windows, size) where window w takes elements
    w*step + j*win_step. Returns (n_windows, reshaped) — the shared gather
    behind aten.unfold and aten.im2col."""
    span = (size - 1) * win_step + 1
    n = (x.shape[axis] - span) // step + 1 if x.shape[axis] >= span else 0
    idx = (mx.arange(n)[:, None] * step
           + mx.arange(size)[None, :] * win_step).reshape(-1)
    x = mx.take(x, idx, axis=axis)
    return n, x.reshape(x.shape[:axis] + (n, size) + x.shape[axis + 1:])

def _unfold(a, dimension, size, step):
    """aten.unfold / Tensor.unfold: the windowed dim shrinks to
    floor((L - size) / step) + 1 windows and a trailing `size` axis is
    appended (torch parity: test_fold_unfold)."""
    a = _mx(a)
    d = int(dimension) % a.ndim
    _n, out = _sliding(a, d, int(size), int(step))
    return mx.moveaxis(out, d + 1, -1)

def _bincount(a, weights=None, minlength=0):
    """aten.bincount: out[i] = count (or sum of weights) of positions where
    a == i. Output length = max(minlength, max(a) + 1); int64 out unless
    weights is given, then the weights dtype.
    The backend's Scatter::Sum has no 64-bit accumulator, so counts
    accumulate in int32 (exact: counts are bounded by the input length)
    and cast to the torch output dtype."""
    a = _mx(a)
    if a.ndim != 1:
        return _raise("bincount ndim>1")
    n = int(minlength)
    if a.size:
        if int(np.array(mx.min(a)).item()) < 0:
            raise ValueError("bincount only supports 1-d non-negative integral inputs")
        n = max(n, int(np.array(mx.max(a)).item()) + 1)
    if weights is None:
        w, dt = mx.ones(a.shape, dtype=mx.int32), mx.int64
    else:
        w, dt = _mx(weights), _mx(weights).dtype
        if w.dtype == mx.float64:
            # the GPU wheel has no float64: mx silently casts an f64 array
            # to float32, so the only torch-exact route is the fallback
            # (torch accumulates in true f64 and returns f64)
            return _raise("bincount float64 weights fall back to torch for exact f64 sums")
        elif w.dtype not in (mx.float32, mx.float16, mx.bfloat16):
            # every integer weight dtype accumulates through the int32
            # Scatter::Sum: refuse when the SUM can leave int32
            # (max|w| * a.size >= 2**31) — the old catch-all cast truncated
            # uint64 to 0 and wrapped int8 sums, and the int64-only guard
            # missed the same overflow on int32/uint32 weights. _raise
            # falls back to torch, which returns exact sums for any width.
            if w.size:
                lo = int(np.array(mx.min(w)).item())
                hi = int(np.array(mx.max(w)).item())
                if max(abs(lo), abs(hi)) * a.size >= 2 ** 31:
                    return _raise("bincount integral weights exceed the int32 scatter sum range")
            w = w.astype(mx.int32)
    out = mx.zeros((n,), dtype=w.dtype)
    if a.size:
        out = out.at[a.astype(mx.int32)].add(w)
    return out.astype(dt)

def _bitwise_or_logical(a, b, bitop, logop):
    a, b = _mx(a), _mx(b)
    _float_dts = (mx.float32, mx.float16, mx.bfloat16)
    if a.dtype in _float_dts or b.dtype in _float_dts:
        _b = getattr(mx, "bool_", None) or mx.uint8
        return logop(a.astype(_b), b.astype(_b))
    return bitop(a, b)


def _bitwise_not(a):
    # aten.bitwise_not: ~x on ints, logical_not on bools; a floating
    # input is NotImplemented in aten too — refuse to the fallback so
    # the same error surfaces.
    a = _mx(a)
    _b = getattr(mx, "bool_", None) or mx.uint8
    if a.dtype == _b:
        return mx.logical_not(a)
    if a.dtype in (mx.float32, mx.float16, mx.bfloat16):
        _raise("bitwise_not on floating input")
    return ~a


def _bitwise_shift(a, b, op, name):
    # aten.bitwise_left/right_shift are integer-only — a floating input
    # is NotImplemented in aten too.
    a, b = _mx(a), _mx(b)
    if a.dtype in (mx.float32, mx.float16, mx.bfloat16) or \
            b.dtype in (mx.float32, mx.float16, mx.bfloat16):
        _raise(f"{name} on floating input")
    return op(a, b)


def _cmp_inplace(upd, dst):
    # comparison/logical _ ops: the bool result writes back into the
    # destination's dtype — aten casts bool into any numeric dest
    # (ge_ on a float tensor writes 1.0/0.0 floats). Broadcast shape
    # growth still refuses like aten.
    dst = _mx(dst)
    if tuple(upd.shape) != tuple(dst.shape):
        _raise(f"in-place result shape {tuple(upd.shape)} vs dest {tuple(dst.shape)}")
    return upd.astype(dst.dtype)


_KIND_GROUPS = None
def _dtype_kind(dt):
    global _KIND_GROUPS
    if _KIND_GROUPS is None:
        g = {"bool": ("bool_",),
             "int": tuple(p + str(w) for p in ("int", "uint") for w in (8, 16, 32, 64)),
             "float": ("float16", "bfloat16", "float32", "float64"),
             "complex": ("complex64", "complex128")}
        _KIND_GROUPS = {k: frozenset(getattr(mx, n) for n in names if hasattr(mx, n))
                        for k, names in g.items()}
    return next((k for k, dts in _KIND_GROUPS.items() if dt in dts), str(dt))

def _inplace_result(upd, dst):
    # Torch in-place contract: the broadcast result may not grow the
    # destination shape, and its dtype must cast back to the destination's
    # kind (int64->int8 stays, int64->bool raises). Refusals leave the op to
    # the torch fallback, which raises the same error.
    dst = _mx(dst)
    if tuple(upd.shape) != tuple(dst.shape):
        _raise(f"in-place result shape {tuple(upd.shape)} vs dest {tuple(dst.shape)}")
    if upd.dtype != dst.dtype:
        if _dtype_kind(upd.dtype) != _dtype_kind(dst.dtype):
            _raise(f"in-place result {upd.dtype} cannot cast to dest {dst.dtype}")
        upd = upd.astype(dst.dtype)
    return upd

# ---------------- pooling (PT-P) ----------------
# Pure-mx lowerings: fwd via strided window-stack, bwd via zero-insert
# (fractional stride) + per-offset shift/accumulate. Static shapes only.

def _pool_hw(v, default=None):
    if v is None or (isinstance(v, (list, tuple)) and len(v) == 0):
        return default
    t = tuple(v) if isinstance(v, (list, tuple)) else (v, v)
    return (int(t[0]), int(t[1]))

def _pool_out(in_sz, k, s, p, dil, ceil_mode):
    o = (in_sz + 2 * p - dil * (k - 1) - 1 + (s - 1 if ceil_mode else 0)) // s + 1
    if (o - 1) * s >= in_sz + p:
        o -= 1
    return max(int(o), 0)

def _pool_windows(xp, oh, ow, kh, kw, sh, sw, dh, dw, pad_value=0.0):
    # (N,C,Hp,Wp) -> (N,C,oh,ow,K), K = kh*kw row-major window offsets.
    # ceil_mode lets the last window start inside the pad and overrun the
    # padded extent; grow the array on the bottom/right so those positions
    # read pad_value instead of slicing ragged.
    need_h = (oh - 1) * sh + (kh - 1) * dh + 1
    need_w = (ow - 1) * sw + (kw - 1) * dw + 1
    if need_h > xp.shape[2] or need_w > xp.shape[3]:
        xp = mx.pad(xp, ((0, 0), (0, 0),
                         (0, max(need_h - xp.shape[2], 0)),
                         (0, max(need_w - xp.shape[3], 0))),
                    constant_values=pad_value)
    cols = [xp[:, :, i * dh: i * dh + (oh - 1) * sh + 1: sh,
               j * dw: j * dw + (ow - 1) * sw + 1: sw]
            for i in range(kh) for j in range(kw)]
    return mx.stack(cols, axis=-1)

def _unstride(g, oh, ow, sh, sw):
    # (N,C,oh,ow) -> (N,C,(oh-1)*sh+1,(ow-1)*sw+1): values at strided spots,
    # zeros between (insert s-1 zeros after each element along each axis)
    n, c = g.shape[0], g.shape[1]
    g = mx.pad(mx.reshape(g, (n, c, oh, ow, 1)),
               ((0, 0), (0, 0), (0, 0), (0, 0), (0, sw - 1)))
    g = mx.reshape(g, (n, c, oh, ow * sw))
    g = mx.pad(mx.reshape(g, (n, c, oh, 1, ow * sw)),
               ((0, 0), (0, 0), (0, 0), (0, sh - 1), (0, 0)))
    g = mx.reshape(g, (n, c, oh * sh, ow * sw))
    return g[:, :, : (oh - 1) * sh + 1, : (ow - 1) * sw + 1]

def _pool_scatter(contrib, hp, wp, kh, kw, sh, sw, dh, dw):
    # contrib (N,C,oh,ow,K) -> (N,C,hp,wp): each offset's field shifted into
    # its window position and summed (handles overlap stride < kernel)
    n, c, oh, ow = contrib.shape[0], contrib.shape[1], contrib.shape[2], contrib.shape[3]
    acc = mx.zeros((n, c, hp, wp), dtype=contrib.dtype)
    for i in range(kh):
        for j in range(kw):
            g = _unstride(contrib[..., i * kw + j], oh, ow, sh, sw)
            g = mx.pad(g, ((0, 0), (0, 0), (i * dh, hp), (j * dw, wp)))
            acc = acc + g[:, :, :hp, :wp]
    return acc

def _pool_shape(a, kernel_size, stride, padding, dilation, ceil_mode):
    kh, kw = _pool_hw(kernel_size)
    sh, sw = _pool_hw(stride, (kh, kw))
    ph, pw = _pool_hw(padding, (0, 0))
    dh, dw = _pool_hw(dilation, (1, 1))
    n, c, h, w = a.shape
    oh = _pool_out(h, kh, sh, ph, dh, ceil_mode)
    ow = _pool_out(w, kw, sw, pw, dw, ceil_mode)
    return (n, c, h, w, oh, ow), (kh, kw, sh, sw, ph, pw, dh, dw)

def _max_pool2d(a, kernel_size, stride=None, padding=0, dilation=1,
                ceil_mode=False, return_indices=False):
    x = _mx(a)
    (n, c, h, w, oh, ow), (kh, kw, sh, sw, ph, pw, dh, dw) = \
        _pool_shape(x, kernel_size, stride, padding, dilation, ceil_mode)
    xp = mx.pad(x, ((0, 0), (0, 0), (ph, ph), (pw, pw)), constant_values=-mx.inf)
    win = _pool_windows(xp, oh, ow, kh, kw, sh, sw, dh, dw,
                        pad_value=-mx.inf)
    out = win.max(axis=-1)
    if not return_indices:
        return out
    idx = win.argmax(axis=-1)
    ii, jj = idx // kw, idx % kw
    hi = mx.arange(oh).reshape(1, 1, oh, 1) * sh + ii * dh - ph
    wi = mx.arange(ow).reshape(1, 1, 1, ow) * sw + jj * dw - pw
    return out, (hi * w + wi).astype(mx.int64)

def _max_pool2d_bwd(grad_output, a, kernel_size, stride=None, padding=0,
                    dilation=1, ceil_mode=False, indices=None):
    g, x = _mx(grad_output), _mx(a)
    (n, c, h, w, oh, ow), (kh, kw, sh, sw, ph, pw, dh, dw) = \
        _pool_shape(x, kernel_size, stride, padding, dilation, ceil_mode)
    xp = mx.pad(x, ((0, 0), (0, 0), (ph, ph), (pw, pw)), constant_values=-mx.inf)
    win = _pool_windows(xp, oh, ow, kh, kw, sh, sw, dh, dw,
                        pad_value=-mx.inf)
    idx = win.argmax(axis=-1)
    mask = mx.equal(idx[..., None], mx.arange(kh * kw)).astype(g.dtype)
    contrib = g[..., None] * mask
    acc = _pool_scatter(contrib, h + 2 * ph, w + 2 * pw, kh, kw, sh, sw, dh, dw)
    return acc[:, :, ph:ph + h, pw:pw + w]

def _avg_pool2d(a, kernel_size, stride=None, padding=0, ceil_mode=False,
                count_include_pad=True, divisor_override=None):
    x = _mx(a)
    (n, c, h, w, oh, ow), (kh, kw, sh, sw, ph, pw, dh, dw) = \
        _pool_shape(x, kernel_size, stride, padding, (1, 1), ceil_mode)
    xp = mx.pad(x, ((0, 0), (0, 0), (ph, ph), (pw, pw)))
    s = _pool_windows(xp, oh, ow, kh, kw, sh, sw, 1, 1).sum(axis=-1)
    if divisor_override is not None:
        return s / float(divisor_override)
    # Divisor = window positions inside the padded input; ceil overrun
    # never counts. include_pad counts the p-pad region itself.
    ones = mx.ones((n, c, h, w), dtype=x.dtype)
    cnt = _pool_windows(
        mx.pad(ones, ((0, 0), (0, 0), (ph, ph), (pw, pw)),
               constant_values=1.0 if count_include_pad else 0.0),
        oh, ow, kh, kw, sh, sw, 1, 1).sum(axis=-1)
    return s / cnt

def _avg_pool2d_backward(grad_output, a, kernel_size, stride=None, padding=0,
                         ceil_mode=False, count_include_pad=True,
                         divisor_override=None):
    g, x = _mx(grad_output), _mx(a)
    (n, c, h, w, oh, ow), (kh, kw, sh, sw, ph, pw, _, _) = \
        _pool_shape(x, kernel_size, stride, padding, (1, 1), ceil_mode)
    if divisor_override is not None:
        div = float(divisor_override)
    else:
        ones = mx.ones((n, c, h, w), dtype=x.dtype)
        div = _pool_windows(
            mx.pad(ones, ((0, 0), (0, 0), (ph, ph), (pw, pw)),
                   constant_values=1.0 if count_include_pad else 0.0),
            oh, ow, kh, kw, sh, sw, 1, 1).sum(axis=-1)
    contrib = mx.broadcast_to((g / div)[..., None],
                              (n, c, oh, ow, kh * kw))
    acc = _pool_scatter(contrib, h + 2 * ph, w + 2 * pw, kh, kw, sh, sw, 1, 1)
    return acc[:, :, ph:ph + h, pw:pw + w]

def _fold_out(in_sz, k, s, p, dil):
    # torch unfold/fold output-size formula (plain floor; no ceil_mode or
    # drop-start rule - a window beginning inside the pad still counts)
    return max((in_sz + 2 * p - dil * (k - 1) - 1) // s + 1, 0)

def _im2col(a, kernel_size, dilation=1, padding=0, stride=1):
    # aten.im2col (F.unfold): (N,C,H,W) -> (N, C*kh*kw, oh*ow); each column is
    # the (c, i, j)-row-major flattened window at its strided position.
    # Rank-3 (C,H,W) input is accepted (aten.im2col's schema allows it; F.unfold
    # does not): promote to a batched 4-D form for the gather, demote the result.
    x = _mx(a)
    unbatched = x.ndim == 3
    if unbatched:
        x = x[None]
    if x.ndim != 4:
        return _raise("im2col non-3D/4D input")
    kh, kw = _pool_hw(kernel_size)
    dh, dw = _pool_hw(dilation)
    ph, pw = _pool_hw(padding)
    sh, sw = _pool_hw(stride)
    n, c, h, w = x.shape
    oh = _fold_out(h, kh, sh, ph, dh)
    ow = _fold_out(w, kw, sw, pw, dw)
    xp = mx.pad(x, ((0, 0), (0, 0), (ph, ph), (pw, pw)))
    win = _pool_windows(xp, oh, ow, kh, kw, sh, sw, dh, dw)
    cols = mx.reshape(mx.transpose(win, (0, 1, 4, 2, 3)),
                      (n, c * kh * kw, oh * ow))
    return cols[0] if unbatched else cols

def _col2im(a, output_size, kernel_size, dilation=1, padding=0, stride=1):
    # aten.col2im (F.fold): (N, C*kh*kw, L) -> (N,C,H,W); overlapping window
    # contributions sum. L must equal the oh*ow implied by output_size.
    # Rank-2 cols are the unbatched form. output_size stays (H,W), as aten
    # requires. Promote the cols and demote the result.
    x = _mx(a)
    unbatched = x.ndim == 2
    if unbatched:
        x = x[None]
    if x.ndim != 3:
        return _raise("col2im non-2D/3D input")
    h, w = _pool_hw(output_size)
    kh, kw = _pool_hw(kernel_size)
    dh, dw = _pool_hw(dilation)
    ph, pw = _pool_hw(padding)
    sh, sw = _pool_hw(stride)
    oh = _fold_out(h, kh, sh, ph, dh)
    ow = _fold_out(w, kw, sw, pw, dw)
    n, ck, l = x.shape
    if ck % (kh * kw) != 0 or l != oh * ow:
        return _raise("col2im column/length mismatch")
    c = ck // (kh * kw)
    # (N, C*K, oh*ow) -> (N,C,K,oh,ow) -> (N,C,oh,ow,K)
    win = mx.transpose(mx.reshape(x, (n, c, kh * kw, oh, ow)), (0, 1, 3, 4, 2))
    acc = _pool_scatter(win, h + 2 * ph, w + 2 * pw, kh, kw, sh, sw, dh, dw)
    out = acc[:, :, ph:ph + h, pw:pw + w]
    return out[0] if unbatched else out

def _adaptive_avg_pool2d(a, output_size):
    x = _mx(a)
    n, c, h, w = x.shape
    if output_size is None:
        output_size = (h, w)
    elif isinstance(output_size, (list, tuple)):
        output_size = tuple(h if s is None else s for s in output_size[:1]) + \
            tuple(w if s is None else s for s in output_size[1:2])
    oh, ow = _pool_hw(output_size)
    if oh == h and ow == w:
        return x
    rows = []
    for i in range(oh):
        hs = i * h // oh
        he = (i + 1) * h // oh + (1 if (i + 1) * h % oh else 0)  # ceil
        cols = []
        for j in range(ow):
            ws = j * w // ow
            we = (j + 1) * w // ow + (1 if (j + 1) * w % ow else 0)
            cols.append(x[:, :, hs:he, ws:we].mean(axis=(-2, -1)))
        rows.append(mx.stack(cols, axis=-1))
    return mx.stack(rows, axis=-2)

def _adaptive_avg_pool2d_backward(grad_output, a):
    g, x = _mx(grad_output), _mx(a)
    n, c, h, w = x.shape
    oh, ow = g.shape[2], g.shape[3]
    if oh == h and ow == w:
        return g
    acc = mx.zeros((n, c, h, w), dtype=g.dtype)
    for i in range(oh):
        hs = i * h // oh
        he = (i + 1) * h // oh + (1 if (i + 1) * h % oh else 0)
        for j in range(ow):
            ws = j * w // ow
            we = (j + 1) * w // ow + (1 if (j + 1) * w % ow else 0)
            cnt = float((he - hs) * (we - ws))
            mask = mx.pad(mx.ones((1, 1, he - hs, we - ws), dtype=g.dtype),
                          ((0, 0), (0, 0), (hs, h - he), (ws, w - we)))
            acc = acc + g[:, :, i, j][:, :, None, None] * (mask / cnt)
    return acc


# N-d pooling machinery: per-axis window index + valid-mask arrays, one
# gather per axis, then a reduction over the interleaved window axes.

def _pool_gather(x, idx_axes, mask_axes):
    # x (N,C,*sp); idx_axes[ax] (o,k) -> (N,C,o0,k0,o1,k1,...) + mask
    y = x
    nd = len(idx_axes)
    for a, idx in enumerate(idx_axes):
        y = mx.take(y, idx.reshape(-1).astype(mx.int32), axis=2 + 2 * a)
        y = y.reshape(y.shape[:2 + 2 * a] + idx.shape + y.shape[3 + 2 * a:])
    mask = None
    for a, m in enumerate(mask_axes):
        shp = [1] * y.ndim
        shp[2 + 2 * a], shp[3 + 2 * a] = m.shape
        mm = m.reshape(tuple(shp))
        mask = mm if mask is None else mask & mm
    return y, mask


def _pool_out_nd(in_sz, k, s, p, ceil_mode):
    o = (in_sz + 2 * p - k + (s - 1 if ceil_mode else 0)) // s + 1
    if (o - 1) * s >= in_sz + p:
        o -= 1
    return max(int(o), 0)


def _pool_window_axes(sp, kernel, stride, padding, dilation, ceil_mode):
    # fixed-kernel windows: per-axis (o,k) index + valid mask (into the
    # padded coordinate frame, offset back to input coords)
    idxs, masks = [], []
    for n_, k_, s_, p_, d_ in zip(sp, kernel, stride, padding, dilation):
        o_ = _pool_out_nd(n_, (k_ - 1) * d_ + 1, s_, p_, ceil_mode)
        pos = np.arange(o_)[:, None] * s_ + np.arange(k_)[None, :] * d_ - p_
        idxs.append(mx.array(np.clip(pos, 0, n_ - 1)))
        masks.append(mx.array((pos >= 0) & (pos < n_)))
    return idxs, masks


def _max_pool_nd(a, kernel_size, stride=None, padding=0, dilation=1,
                 ceil_mode=False, return_indices=False):
    x = _mx(a)
    sp = x.shape[2:]
    nd = len(sp)
    kernel = tuple(kernel_size) if isinstance(kernel_size, (list, tuple)) else (kernel_size,) * nd
    stride = tuple(stride) if isinstance(stride, (list, tuple)) and stride else (stride,) * nd if stride else kernel
    padding = tuple(padding) if isinstance(padding, (list, tuple)) else (padding,) * nd
    dilation = tuple(dilation) if isinstance(dilation, (list, tuple)) else (dilation,) * nd
    if nd != len(kernel):
        return _raise(f"max_pool nd={nd} kernel={kernel_size}")
    idxs, masks = _pool_window_axes(sp, kernel, stride, padding, dilation, ceil_mode)
    win, mask = _pool_gather(x, idxs, masks)
    kax = tuple(3 + 2 * ax for ax in range(nd))
    wv = mx.where(mask, win, mx.array(-mx.inf, dtype=x.dtype))
    out = wv.max(axis=kax)
    if not return_indices:
        return out
    kf = [m.shape[1] for m in masks]
    K = int(np.prod(kf))
    perm = [0, 1] + [2 + 2 * a for a in range(nd)] + [3 + 2 * a for a in range(nd)]
    flat_idx = mx.transpose(wv, perm).reshape(wv.shape[0], wv.shape[1],
                                            -1, K)
    am = flat_idx.argmax(axis=-1).reshape((wv.shape[0], wv.shape[1]) +
                                          tuple(m.shape[0] for m in masks))
    # window start per axis: pos = o*s - p + k*d
    out_idx = None
    rem = am
    for a in range(nd - 1, -1, -1):
        ka = rem % kf[a]
        rem = rem // kf[a]
        oa = mx.arange(masks[a].shape[0])
        shp = [1] * (am.ndim - 2)
        shp[a] = -1
        p_a = oa.reshape(tuple(shp)) * stride[a] - padding[a] + ka * dilation[a]
        stride_f = int(np.prod(sp[a + 1:]))
        out_idx = p_a * stride_f if out_idx is None else out_idx + p_a * stride_f
    return out, out_idx.astype(mx.int64)


def _avg_pool_nd(a, kernel_size, stride=None, padding=0, ceil_mode=False,
                 count_include_pad=True, divisor_override=None):
    x = _mx(a)
    sp = x.shape[2:]
    nd = len(sp)
    kernel = tuple(kernel_size) if isinstance(kernel_size, (list, tuple)) else (kernel_size,) * nd
    stride = tuple(stride) if isinstance(stride, (list, tuple)) and stride else (stride,) * nd if stride else kernel
    padding = tuple(padding) if isinstance(padding, (list, tuple)) else (padding,) * nd
    idxs, masks = _pool_window_axes(sp, kernel, stride, padding, (1,) * nd, ceil_mode)
    win, mask = _pool_gather(x, idxs, masks)
    kax = tuple(3 + 2 * ax for ax in range(nd))
    s = mx.where(mask, win, mx.array(0.0, dtype=x.dtype)).sum(axis=kax)
    if divisor_override is not None:
        return s / float(divisor_override)
    denom = float(np.prod(kernel)) if count_include_pad else mask.sum(axis=kax).astype(x.dtype)
    if count_include_pad:
        # windows fully outside still divide by K — but torch also excludes
        # positions that fall wholly past the end; matches its divisor
        return s / denom
    return s / mx.maximum(denom, 1)


def _adaptive_bounds(n_, o_):
    st = np.arange(o_) * n_ // o_
    en = -(-((np.arange(o_) + 1) * n_) // o_)
    return st, en


def _adaptive_max_pool(a, output_size):
    x = _mx(a)
    sp = x.shape[2:]
    o_sz = tuple(output_size) if isinstance(output_size, (list, tuple)) else (output_size,) * len(sp)
    if len(o_sz) != len(sp):
        return _raise("adaptive_max_pool output_size")
    idxs, masks, starts = [], [], []
    for n_, o_ in zip(sp, o_sz):
        st, en = _adaptive_bounds(n_, o_)
        kmax = max(int((en - st).max()), 1)
        k = np.arange(kmax)[None, :]
        idxs.append(mx.array(np.clip(st[:, None] + k, 0, n_ - 1)))
        masks.append(mx.array(st[:, None] + k < en[:, None]))
        starts.append(mx.array(st))
    win, mask = _pool_gather(x, idxs, masks)
    nd = len(sp)
    kax = tuple(3 + 2 * ax for ax in range(nd))
    wv = mx.where(mask, win, mx.array(-mx.inf, dtype=x.dtype))
    out = wv.max(axis=kax)
    kf = [m.shape[1] for m in masks]
    K = int(np.prod(kf))
    perm = [0, 1] + [2 + 2 * a for a in range(nd)] + [3 + 2 * a for a in range(nd)]
    am = mx.transpose(wv, perm).reshape(wv.shape[0], wv.shape[1], -1, K).argmax(axis=-1)
    am = am.reshape((wv.shape[0], wv.shape[1]) + tuple(m.shape[0] for m in masks))
    out_idx = None
    rem = am
    for ax in range(nd - 1, -1, -1):
        ka = rem % kf[ax]
        rem = rem // kf[ax]
        oa = mx.arange(masks[ax].shape[0])
        shp = [1] * (am.ndim - 2)
        shp[ax] = -1
        pos = starts[ax].reshape(tuple(shp)) + ka
        stride_f = int(np.prod(sp[ax + 1:]))
        out_idx = pos * stride_f if out_idx is None else out_idx + pos * stride_f
    return out, out_idx.astype(mx.int64)


def _fractional_starts(n_, o_, k_, u):
    if o_ == 1:
        return np.zeros(1, dtype=np.int64)
    alpha = (n_ - k_) / (o_ - 1)
    off = (alpha * float(u)) % 1.0
    return np.minimum(np.floor(np.arange(o_) * alpha + off).astype(np.int64), n_ - k_)


def _fractional_max_pool2d(a, kernel_size, output_size, random_samples):
    x = _mx(a)
    rs = _mx(random_samples)
    sp = x.shape[2:]
    if len(sp) != 2:
        return _raise("fractional_max_pool2d ndim")
    kh, kw = _pool_hw(kernel_size)
    oh, ow = _pool_hw(output_size)
    u_h = float(np.array(rs[..., 0].reshape(-1)[0]))
    u_w = float(np.array(rs[..., 1].reshape(-1)[0]))
    st_h = _fractional_starts(sp[0], oh, kh, u_h)
    st_w = _fractional_starts(sp[1], ow, kw, u_w)
    idxs, masks = [], []
    for n_, st, k_ in ((sp[0], st_h, kh), (sp[1], st_w, kw)):
        I = np.clip(st[:, None] + np.arange(k_)[None, :], 0, n_ - 1)
        M = st[:, None] + np.arange(k_)[None, :] < n_
        idxs.append(mx.array(I))
        masks.append(mx.array(M))
    win, mask = _pool_gather(x, idxs, masks)
    wv = mx.where(mask, win, mx.array(-mx.inf, dtype=x.dtype))
    kax = (3, 5)
    out = wv.max(axis=kax)
    K = kh * kw
    am = mx.transpose(wv, (0, 1, 2, 4, 3, 5)).reshape(
        x.shape[0], x.shape[1], oh * ow, K).argmax(axis=-1).reshape(
        x.shape[0], x.shape[1], oh, ow)
    hi = mx.array(st_h).reshape(1, 1, oh, 1) + (am // kw)
    wi = mx.array(st_w).reshape(1, 1, 1, ow) + (am % kw)
    return out, (hi * sp[1] + wi).astype(mx.int64)


def _max_unpool(a, indices, output_size, stride=None, padding=None):
    v, idx = _mx(a), _mx(indices).astype(mx.int32)
    n, c = v.shape[0], v.shape[1]
    osz = tuple(int(s) for s in output_size)
    if len(osz) == v.ndim:
        osz = osz[2:]
    S = int(np.prod(osz))
    lin = ((mx.arange(n)[:, None, None] * c + mx.arange(c)[None, :, None]) * S +
           idx.reshape(n, c, -1)).reshape(-1)
    vals = v.reshape(-1)
    # torch's sequential scatter is last-write-wins on duplicate indices;
    # stable-sort by index and take each group's last write.
    order = mx.argsort(lin).astype(mx.int32)
    slin = mx.take(lin, order)
    ends = mx.concatenate([slin[1:] != slin[:-1], mx.array([True])])
    nend = int(np.array(mx.sum(ends.astype(mx.int32))))
    epos = mx.take(mx.argsort(~ends).astype(mx.int32), mx.arange(nend))
    lin_u = mx.take(slin, epos)
    val_u = mx.take(mx.take(vals, order), epos)
    out = mx.zeros((n * c * S,), dtype=v.dtype)
    out = out.at[lin_u].add(val_u)
    return out.reshape((n, c) + osz)


def _bn3(x, w, b, rm, rv, training, momentum, eps):
    """batch-norm forward, channel dim 1 (N,C,... layout). Training
    normalizes with the biased batch variance (torch semantics); eval
    reads the running stats. Returns (out, save_mean, save_invstd).

    The normalize runs in an (N*H*W, C) layout: multi-axis mean/var over
    a 4-D tensor produced wrong values on the Vulkan backend (PAR-41),
    while the 2-D column reductions are exact."""
    x = _mx(x)
    C = x.shape[1]
    N = x.shape[0]
    x2 = mx.moveaxis(x, 1, -1).reshape(-1, C)
    if training:
        mean = mx.mean(x2, axis=0)
        var = mx.var(x2, axis=0)
    else:
        mean = mx.reshape(_mx(rm), (-1,))
        var = mx.reshape(_mx(rv), (-1,))
    invstd = mx.rsqrt(var + eps)
    y = (x2 - mean) * invstd
    if w is not None:
        y = y * mx.reshape(_mx(w), (1, C))
    if b is not None:
        y = y + mx.reshape(_mx(b), (1, C))
    y = mx.moveaxis(y.reshape(N, *x.shape[2:], C), -1, 1)
    return y, mean, invstd

def _bn_legit_functional(x, w, b, rm, rv, training, momentum, eps):
    """aten._native_batch_norm_legit_functional (aot train path): same core as
    _bn3 but returns updated running stats: (out, save_mean, save_invstd,
    new_running_mean, new_running_var). Torch updates running_var with the
    UNBIASED batch var while normalizing with the biased one. Uses the same
    (N*H*W, C) layout as _bn3 (PAR-41)."""
    x = _mx(x)
    out, sm, si = _bn3(x, w, b, rm, rv, training, momentum, eps)
    rmx, rvx = _mx(rm), _mx(rv)
    if training:
        C = x.shape[1]
        x2 = mx.moveaxis(x, 1, -1).reshape(-1, C)
        n = x2.shape[0]
        var_b = mx.var(x2, axis=0)
        unbias = var_b * (n / (n - 1)) if n > 1 else var_b
        new_rm = (1.0 - momentum) * rmx + momentum * sm
        new_rv = (1.0 - momentum) * rvx + momentum * unbias
    else:
        new_rm, new_rv = rmx, rvx
    return out, sm, si, new_rm, new_rv

def _select_backward(g, sizes, dim, index):
    """aten.select_backward: grad scattered into zeros shaped like the input."""
    g = _mx(g)
    sizes = [int(s) for s in sizes]
    dim = int(dim) % len(sizes)
    index = int(index) % sizes[dim]
    shape = [1] * len(sizes)
    shape[dim] = sizes[dim]
    mask = (mx.arange(sizes[dim]) == index).reshape(shape)
    return mx.where(mask, mx.expand_dims(g, dim), mx.zeros((), dtype=g.dtype))

def _bn_backward(dy, x, w, rm, rv, save_mean, save_invstd, training, eps, out_mask):
    """aten.native_batch_norm_backward: (dx, dw, db) honoring output_mask.
    Same (N*H*W, C) layout as _bn3 (PAR-41). ATen accumulates in the
    stats dtype (fp32 for 16-bit inputs), so compute there and cast
    outputs back; dw/db are output whenever the mask asks, weight or not."""
    dy, x = _mx(dy), _mx(x)
    C = x.shape[1]
    N = x.shape[0]
    acc = mx.float32 if x.dtype in (mx.float16, mx.bfloat16) else x.dtype
    pdt = _mx(w).dtype if w is not None else x.dtype
    dy2 = mx.moveaxis(dy, 1, -1).reshape(-1, C).astype(acc)
    x2 = mx.moveaxis(x, 1, -1).reshape(-1, C).astype(acc)
    if training:
        mean = _mx(save_mean).astype(acc)
        invstd = _mx(save_invstd).astype(acc)
    else:
        mean = mx.reshape(_mx(rm), (-1,)).astype(acc)
        invstd = mx.rsqrt(mx.reshape(_mx(rv), (-1,)).astype(acc) + eps)
    wb = mx.reshape(_mx(w), (1, C)).astype(acc) if w is not None else 1.0
    xh = (x2 - mean) * invstd
    if training:
        dx2 = (dy2 - mx.mean(dy2, axis=0)
               - xh * mx.mean(dy2 * xh, axis=0)) * invstd * wb
    else:
        dx2 = dy2 * invstd * wb
    dw = mx.sum(dy2 * xh, axis=0).astype(pdt) if out_mask[1] else None
    db = mx.sum(dy2, axis=0).astype(pdt) if out_mask[2] else None
    dx = (mx.moveaxis(dx2.reshape(N, *x.shape[2:], C), -1, 1).astype(x.dtype)
          if out_mask[0] else None)
    return dx, dw, db

# ---------------- lowering tables ----------------

# torch-level function objects -> lowering. Built lazily below so missing
# attributes on any given torch build can't break the import.
def _embedding_any(a, b, *a_, **k_):
    """Order-agnostic embedding: the weight is the float 2-D tensor, the
    indices are the integer tensor - F.embedding and aten.embedding name
    them in opposite orders, so take them by dtype."""
    wa, wb = _mx(a), _mx(b)
    if _has_bool_index((wa, wb)):
        return _raise("aten.embedding: a bool index tensor is a mask in aten, not an int index")
    idx_is_a = wa.dtype in (mx.int32, mx.int64, mx.uint32)
    w = wb if idx_is_a else wa
    idx = wa if idx_is_a else wb
    return w[idx.astype(mx.int32)]

def _embedding(weight, idx):
    """aten.embedding(weight, indices) order."""
    return _mx(weight)[_int_index(idx, "aten.embedding")]

def _embedding_f(input, weight, *a_, **k_):
    """F.embedding(input, weight) order."""
    return _embedding(weight, input)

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


def _local_scalar_dense(a):
    """aten._local_scalar_dense: the .item() graph op (the whisper
    getitem-adjacent family) - hand back the Python scalar a 0-dim tensor
    carries so scalar branches stay Python without a torch round-trip."""
    a = _mx(a)
    if a.ndim != 0 and a.size != 1:
        _raise(f"_local_scalar_dense on shape {tuple(a.shape)}")
    return a.item()

def _float_scalar(t, *a, **k):
    """aten.Float (the Scalar and Tensor overloads share the opname): torch
    .float() semantics - a Python number becomes a 0-dim fp32 tensor, any
    tensor (0-dim or not, any dtype) is cast to fp32. Casting unconditionally
    matters: int64 tensors previously slipped through uncast."""
    if isinstance(t, (int, float)):
        return mx.array(float(t))
    return _mx(t).astype(mx.float32)

def _odd_passthrough(f, a):
    # odd unary f on a backend that drops edge cases: pass the input through
    # at zeros (keeps -0's sign) and infinities (keeps the signed inf).
    a = _mx(a)
    return mx.where((a == 0) | mx.isinf(a), a, f(a))

def _sinh(a):
    return _odd_passthrough(mx.sinh, a)

def _asinh(a):
    return _odd_passthrough(mx.asinh, a)

def _cosh(a):
    # even function: cosh(+/-inf) = +inf; zeros need no sign guard.
    a = _mx(a)
    return mx.where(mx.isinf(a), mx.abs(a), mx.cosh(a))

def _acosh(a):
    # acosh(+inf) = +inf; x < 1 stays NaN like torch.
    a = _mx(a)
    return mx.where(a == float("inf"), a, mx.acosh(a))

# aten sampling family (uniform/cauchy/exponential/geometric/
# log_normal/normal.*) deliberately stays on torch: mx.random cannot
# reproduce torch's generator-state consumption, exclusive-bound
# semantics, or weak promotion — the CPU fallback keeps the RNG
# contract exact. test_random_family pins the deferral.

def _blas_beta(b, beta):
    # aten beta=0 ignores `input` entirely, NaN/inf included; a bare
    # `beta * input` would propagate that payload into the result.
    b = _mx(b)
    if beta == 0:
        return mx.zeros(b.shape, b.dtype)
    return beta * b

def _gn_native(a, w, b, N, C, HxW, group, eps):
    """aten.native_group_norm: normalize over (C/group * HxW) per
    (N, group); returns (out shaped like a, mean(N,group),
    rstd(N,group)) like aten."""
    x = _mx(a).reshape(N, group, (C // group) * HxW)
    mu = mx.mean(x, axis=2, keepdims=True)
    xc = x - mu
    rstd = 1.0 / mx.sqrt(mx.mean(xc * xc, axis=2, keepdims=True) + eps)
    out = (xc * rstd).reshape(a.shape)
    if w is not None:
        out = out * _mx(w).reshape(1, C, *(1,) * (a.ndim - 2))
    if b is not None:
        out = out + _mx(b).reshape(1, C, *(1,) * (a.ndim - 2))
    return out, mu.reshape(N, group), rstd.reshape(N, group)

def _xlogy(a, b):
    # aten.xlogy(self, other): NaN in either operand -> NaN first (the aten
    # kernel checks isnan before the zero rule), then self == 0 -> 0, which
    # also masks the NaN that self * log(other) produces for other <= 0.
    # The wheel has no fused xlogy; build the mask with where.
    a, b = _mx(a), _mx(b)
    r = a * mx.log(b)
    nan = mx.array(float("nan"), dtype=r.dtype)
    return _ar(mx.where(mx.equal(a, 0), mx.where(mx.isnan(b), nan, mx.zeros_like(r)), r))

def _xlog1py(a, b):
    # aten.xlog1py(self, other): self * log1p(other) with the same NaN-first,
    # then self==0 mask (KL-divergence / custom-loss graphs use both forms).
    a, b = _mx(a), _mx(b)
    r = a * mx.log1p(b)
    nan = mx.array(float("nan"), dtype=r.dtype)
    return _ar(mx.where(mx.equal(a, 0), mx.where(mx.isnan(b), nan, mx.zeros_like(r)), r))

def _opmath_f32(a):
    """aten elementwise ops on fp16/bf16 inputs compute in fp32 opmath and
    round once at the end; the lowering does the same or the narrow-dtype
    tail values drift. Returns (original, fp32-view)."""
    a = _mx(a)
    return a, (a.astype(mx.float32) if a.dtype in (mx.bfloat16, mx.float16) else a)

def _softplus(a, beta=1, threshold=20):
    # aten.softplus(input, beta=1, threshold=20):
    #   log1p(exp(beta*x)) / beta, and the linear x when beta*x > threshold
    #   (strictly greater — the equality point keeps the log branch). The
    #   linear tail also keeps exp(beta*x) finite for large inputs.
    a, f = _opmath_f32(a)
    bx = f * beta
    return mx.where(bx > threshold, f,
                    mx.log1p(mx.exp(bx)) / beta).astype(a.dtype)

def _elu(a, alpha=1.0, scale=1.0, input_scale=1.0):
    # aten.elu(input, alpha=1, scale=1, input_scale=1):
    #   scale*x when x > 0, else alpha*scale*(exp(input_scale*x) - 1)
    a, f = _opmath_f32(a)
    out = mx.where(mx.greater(f, 0.0), scale * f,
                   scale * alpha * (mx.exp(input_scale * f) - 1.0))
    return out.astype(a.dtype)

def _selu(a):
    # aten.selu is elu with the published constants folded in:
    #   scale=1.0507009873554805, alpha=1.6732632423543772, input_scale=1
    return _elu(a, alpha=1.6732632423543772, scale=1.0507009873554805)

def _celu(a, alpha=1.0):
    # aten.celu(input, alpha=1): max(0, x) + min(0, alpha*(exp(x/alpha) - 1))
    a, f = _opmath_f32(a)
    out = mx.maximum(f, 0.0) + mx.minimum(alpha * (mx.exp(f / alpha) - 1.0), 0.0)
    return out.astype(a.dtype)

def _hardsigmoid(a, inplace=False):
    # aten.hardsigmoid(input): 0 for x <= -3, 1 for x >= 3, x/6 + 0.5 in
    # the band — clamp(x + 3, 0, 6) / 6. The inplace flag is an aten
    # alias detail, not an extra computation.
    a, f = _opmath_f32(a)
    return (mx.minimum(mx.maximum(f + 3.0, 0.0), 6.0) / 6.0).astype(a.dtype)

def _hardswish(a, inplace=False):
    # aten.hardswish(input): x * hardsigmoid(x) — the MobileNetV3
    # activation, same +-3 thresholds as hardsigmoid.
    a, f = _opmath_f32(a)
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
    a, f = _opmath_f32(a)
    return (f - mx.tanh(f)).astype(a.dtype)

def _softsign(a):
    # F.softsign(input): x / (1 + |x|). No aten op — FUNC_TABLE
    # functional mapping. No params.
    a, f = _opmath_f32(a)
    return (f / (1.0 + mx.abs(f))).astype(a.dtype)

def _log1p(a, inplace=False):
    # aten.log1p(input): log(1 + x) with the small-x accuracy the naive
    # log(1+x) form loses — -1 -> -inf, below -1 -> NaN. The inplace
    # flag is an aten alias detail, not an extra computation.
    a, f = _opmath_f32(a)
    out = mx.log1p(f)
    return out.astype(a.dtype) if f.dtype != a.dtype else out

def _expm1(a, inplace=False):
    # aten.expm1(input): exp(x) - 1 with the small-x accuracy the
    # exp(x)-1 form cancels away. Same alias detail as log1p_.
    a, f = _opmath_f32(a)
    out = mx.expm1(f)
    return out.astype(a.dtype) if f.dtype != a.dtype else out

def _logaddexp(a, b):
    # aten.logaddexp(input, other): log(exp(a) + exp(b)), computed as
    # max + log1p(exp(-|a-b|)). A pair of -inf gives -inf; one +inf
    # side gives +inf. No params.
    a, b = _mx(a), _mx(b)
    dtype = mx.result_type(a.dtype, b.dtype)
    if dtype in (mx.bfloat16, mx.float16):
        return mx.logaddexp(a.astype(mx.float32), b.astype(mx.float32)).astype(dtype)
    return mx.logaddexp(a, b)

def _elu_backward(g, alpha, scale, input_scale, is_result, sor):
    # aten.elu_backward(g, alpha, scale, input_scale, is_result, self_or_result)
    a, f = _opmath_f32(g)
    s = _mx(sor).astype(f.dtype)
    if is_result:
        out = mx.where(s <= 0.0, f * input_scale * (s + alpha * scale), f * scale)
    else:
        out = mx.where(s <= 0.0, f * input_scale * alpha * scale * mx.exp(s * input_scale), f * scale)
    return out.astype(a.dtype)

def _hardswish_backward(g, a):
    # aten.hardswish_backward(g, x): 0 for x < -3, g*(x/3 + 0.5) for -3 <= x <= 3, g for x > 3
    g_o, g_f = _opmath_f32(g)
    x = _mx(a).astype(g_f.dtype)
    out = mx.where(
        x < -3.0,
        mx.zeros_like(g_f),
        mx.where(x <= 3.0, g_f * (x / 3.0 + 0.5), g_f),
    )
    return out.astype(g_o.dtype)

def _sigmoid_backward(g, out):
    # aten.sigmoid_backward(g, output): g * output * (1 - output)
    g_o, g_f = _opmath_f32(g)
    o = _mx(out).astype(g_f.dtype)
    return (g_f * o * (1.0 - o)).astype(g_o.dtype)

def _hardsigmoid_backward(g, a):
    # aten.hardsigmoid_backward(g, x): g/6 for -3 < x < 3, else 0
    g_o, g_f = _opmath_f32(g)
    x = _mx(a).astype(g_f.dtype)
    out = mx.where((x > -3.0) & (x < 3.0), g_f / 6.0, mx.zeros_like(g_f))
    return out.astype(g_o.dtype)

def _softplus_backward(g, a, beta=1, threshold=20):
    # aten.softplus_backward(g, x, beta, threshold):
    # g when x*beta > threshold, else g * sigmoid(x*beta)
    g_o, g_f = _opmath_f32(g)
    z = _mx(a).astype(g_f.dtype) * beta
    out = mx.where(z > threshold, g_f, g_f * mx.sigmoid(z))
    return out.astype(g_o.dtype)

def _mish(a, inplace=False):
    # aten.mish(input): x * tanh(softplus(x)) under softplus' defaults
    # (beta=1, threshold=20).
    a, f = _opmath_f32(a)
    sp = mx.where(f > 20, f, mx.log1p(mx.exp(f)))
    return (f * mx.tanh(sp)).astype(a.dtype)

def _glu(a, dim=-1):
    # aten.glu(input, dim=-1): halves along dim, a * sigmoid(b). A scalar
    # or an odd-sized dim is an error in aten too.
    a, f = _opmath_f32(a)
    if a.ndim == 0 or a.shape[dim % a.ndim] % 2:
        return _raise("glu")
    lo, hi = mx.split(f, 2, axis=dim % a.ndim)
    return (lo * mx.sigmoid(hi)).astype(a.dtype)

def _rrelu(a, lower=0.125, upper=1.0 / 3.0, training=False, generator=None):
    # aten.rrelu in eval mode is leaky_relu at the mean of [lower, upper].
    # training samples a per-element slope from a generator, which has no
    # deterministic lowering here.
    if training:
        return _raise("rrelu training")
    return _lrelu(a, (lower + upper) / 2.0)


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
def _scatter_ordered(a, dim, index, src, add=False):
    # aten.scatter/scatter_add under duplicate index positions: torch walks
    # the index in row-major order, so a later write to an already-written
    # position wins (scatter) and scatter_add adds onto the value the
    # earlier writes left. put_along_axis leaves that order undefined, so
    # the writes go one position at a time here, in torch's order. 2-D
    # only; the Q-57 impls call this only on the duplicate path.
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

def _take(a, index):
    # aten.take(input, index): flatten first, then gather.
    return mx.take(mx.flatten(_mx(a)), _mx(index).astype(mx.int32))

def _frac(a):
    # aten.frac(input): x - trunc(x); the sign keeps with x (-2.3 -> -0.3,
    # NOT x - floor(x) which would give +0.7).
    a = _mx(a)
    return a - mx.trunc(a)

def _scatter_dup_count(idx, dim, self_shape):
    # The omarchy Vulkan backend has no atomic scatter: duplicate OUTPUT
    # positions (two index elements hitting one output element) need
    # read-modify-write accumulation that put_along_axis cannot express.
    # Raw index values legitimately repeat across the other dims, so the
    # check runs on the flat output coordinate each element writes: every
    # non-scattered axis keeps its own coordinate, the scattered axis takes
    # the index value. The happy path is duplicate-free; duplicates are
    # the deferred atomic path (Q-57) and refuse with a clear message
    # instead of silently last-write-wins.
    idx = _mx(idx)
    if idx.size <= 1:
        return
    d = idx.ndim
    out_strides = [int(np.prod(self_shape[i + 1:])) for i in range(d)]
    out_flat = mx.reshape(idx, (-1,)).astype(mx.int32) * out_strides[dim]
    positions = mx.arange(idx.size)
    for i in range(d):
        if i == dim:
            continue
        per = int(np.prod(idx.shape[i + 1:]))
        c_i = (positions // per) % idx.shape[i]
        out_flat = out_flat + c_i.astype(mx.int32) * out_strides[i]
    srt = mx.sort(out_flat)
    return int(mx.sum((srt[1:] == srt[:-1]).astype(mx.int32)))

def _deg2rad(a):
    a, f = _opmath_f32(a)
    return mx.radians(f).astype(a.dtype)


def _rad2deg(a):
    a, f = _opmath_f32(a)
    return mx.degrees(f).astype(a.dtype)


def _sinc(a):
    # aten.sinc(input): sin(πx)/(πx) with sinc(0)=1.
    a, f = _opmath_f32(a)
    px = f * mx.pi
    return mx.where(f == 0, mx.ones_like(f), mx.sin(px) / px).astype(a.dtype)




def _logspace(s, e, n=100, base=10.0, dtype=None, **k):
    # aten.logspace(start, end, steps, base, dtype): float points base**x.
    # An integral dtype truncates toward zero like any float -> int cast.
    out = mx.power(float(base), mx.linspace(float(s), float(e), int(n)))
    if dtype is None:
        return out
    if dtype not in _MX_DT:
        return _raise(f"logspace dtype {dtype}")
    return out.astype(_MX_DT[dtype])


def _exp2(a):
    # aten.exp2(input): 2^x elementwise.
    a, f = _opmath_f32(a)
    return mx.power(2.0, f).astype(a.dtype)
def _lrelu(a, negative_slope=0.01):
    # aten.leaky_relu(input, negative_slope=0.01): max(0,x)+ns*min(0,x);
    # at x == 0 both arms give 0 so the where edge matches aten.
    a, f = _opmath_f32(a)
    return mx.where(mx.greater(f, 0.0), f, negative_slope * f).astype(a.dtype)


def _threshold(a, threshold, value):
    # aten.threshold(input, threshold, value): x > t ? x : value.
    a, f = _opmath_f32(a)
    return mx.where(mx.greater(f, float(threshold)),
                    f, float(value)).astype(a.dtype)


def _hardtanh(a, min_val=-1.0, max_val=1.0):
    # aten.hardtanh(input, min_val=-1, max_val=1): clamp to [min, max];
    # min > max is an error in aten too. relu6 is the (0, 6) instance.
    a, f = _opmath_f32(a)
    if min_val > max_val:
        return _raise("hardtanh")
    return mx.minimum(mx.maximum(f, min_val), max_val).astype(a.dtype)


def _prelu(a, weight):
    # aten.prelu(input, weight): x>0 ? x : w*x. A 1-element weight is the
    # scalar slope; a C-element weight broadcasts over the channel dim
    # (dim 1; a 1-D input's channel count is 1, so it takes scalar only).
    # Anything else is an aten error too.
    a, f = _opmath_f32(a)
    w = _mx(weight)
    if w.ndim == 0 or w.size == 1:
        wb = w.reshape(())
    elif a.ndim >= 2 and w.size == a.shape[1]:
        wb = w.reshape([1, w.size] + [1] * (a.ndim - 2))
    else:
        return _raise("prelu")
    return mx.where(mx.greater(f, 0.0), f, wb * f).astype(a.dtype)

def _gs_base(n, align):
    if align:
        return mx.linspace(-1.0, 1.0, n) if n > 1 else mx.zeros((n,))
    return mx.arange(n, dtype=mx.float32) * (2.0 / n) - 1.0 + 1.0 / n


def _affine_grid(theta, size, align_corners=False):
    th = _mx(theta)
    dims = [int(d) for d in size[2:]]
    grids = mx.meshgrid(*[_gs_base(d, align_corners) for d in dims], indexing="ij")
    nd = len(dims)
    # coordinate k of the base grid varies along spatial axis nd-1-k
    base = mx.stack([grids[nd - 1 - k] for k in range(nd)] +
                    [mx.ones(tuple(dims), dtype=th.dtype)], axis=-1)
    return mx.einsum("...k,ndk->n...d", base, th)


def _gs_unnorm(u, n, align):
    return (u + 1) * ((n - 1) / 2) if align else ((u + 1) * n - 1) / 2


def _gs_idx(i, n, pad, align):
    # -> (gather index, keep mask); pad: 0 zeros, 1 border, 2 reflection
    if pad == 0:
        return mx.clip(i, 0, n - 1), (i >= 0) & (i < n)
    if pad == 2:
        # align_corners reflects about edge pixel centers (period 2n-2);
        # otherwise about the image edges (period 2n)
        period = 2 * n - 2 if align else 2 * n
        m = i - (i // period) * period
        return mx.where(m >= n, period - m - (0 if align else 1), m), None
    return mx.clip(i, 0, n - 1), None


def _gs_cubic_w(d, a=-0.75):
    d = mx.abs(d)
    d2, d3 = d * d, d * d * d
    w1 = (a + 2) * d3 - (a + 3) * d2 + 1
    w2 = a * d3 - 5 * a * d2 + 8 * a * d - 4 * a
    return mx.where(d <= 1, w1, mx.where(d < 2, w2, 0))


def _grid_sampler(input, grid, interpolation_mode, padding_mode, align_corners):
    t, g = _mx(input), _mx(grid)
    sp = t.shape[2:]
    nd = len(sp)
    if nd not in (2, 3) or interpolation_mode not in (0, 1, 2):
        return _raise(f"grid_sampler nd={nd} mode={interpolation_mode}")
    if nd == 3 and interpolation_mode == 2:
        return _raise("grid_sampler_3d bicubic")
    n, c = t.shape[0], t.shape[1]
    outs = g.shape[1:-1]
    # unnormalized pixel coords per spatial axis (grid last dim is x[,y,z])
    pxs = [_gs_unnorm(g[..., k], sp[nd - 1 - k], align_corners) for k in range(nd)]
    flat = t.reshape(n * c * int(np.prod(sp)))
    nb = mx.arange(n).reshape((n,) + (1,) * (nd + 1))
    cb = mx.arange(c).reshape((1, c) + (1,) * nd)
    base = nb * c + cb  # (n, c, 1...)
    out = mx.zeros((n, c) + outs, dtype=t.dtype)
    ncorner = 1 if interpolation_mode == 1 else (4 ** nd if interpolation_mode == 2 else 2 ** nd)
    for corner in range(ncorner):
        w = mx.ones((n,) + outs, dtype=t.dtype)
        lin = base * int(np.prod(sp))
        ok = mx.ones((n, 1) + outs, dtype=mx.bool_) if padding_mode == 0 else None
        for k in range(nd):
            n_k = sp[nd - 1 - k]
            p = pxs[k]
            if interpolation_mode == 1:
                ii = mx.floor(p + 0.5).astype(mx.int64)
                idx, keep = _gs_idx(ii, n_k, padding_mode, align_corners)
            else:
                taps = 4 if interpolation_mode == 2 else 2
                t0 = (mx.floor(p) - (1 if interpolation_mode == 2 else 0)).astype(mx.int64)
                tk = t0 + (corner >> (k * 2 if interpolation_mode == 2 else k)) % taps
                frac = p - mx.floor(p)
                idx, keep = _gs_idx(tk, n_k, padding_mode, align_corners)
                if interpolation_mode == 2:
                    w = w * _gs_cubic_w(p - tk)
                else:
                    w = w * mx.where((corner >> k) % 2 == 0, 1 - (p - t0), p - t0)
            stride_k = int(np.prod(sp[nd - k:]))
            lin = lin + mx.expand_dims(idx, 1) * stride_k
            if keep is not None:
                ok = ok & mx.expand_dims(keep, 1)
        vals = mx.take(flat, lin.reshape(n, c, -1).astype(mx.int32)).reshape((n, c) + outs)
        out = out + vals * mx.expand_dims(w, 1) * (ok if ok is not None else 1)
    return out


def _segment_reduce(data, reduce, lengths=None, indices=None, offsets=None,
                    axis=0, unsafe=False, initial=None):
    d = _mx(data)
    if indices is not None:
        return _raise("segment_reduce indices")
    seg_src = lengths if lengths is not None else offsets
    if seg_src is None:
        return _raise("segment_reduce needs lengths or offsets")
    seg_src = _mx(seg_src).astype(mx.int64)
    if seg_src.ndim != 1:
        return _raise("segment_reduce batched lengths")
    ax = axis % d.ndim
    if ax != seg_src.ndim - 1:
        return _raise("segment_reduce axis != lengths.ndim-1")
    tm = mx.moveaxis(d, ax, 0)
    n = tm.shape[0]
    R = int(np.prod(tm.shape[1:])) if tm.ndim > 1 else 1
    df = tm.reshape(n, R)
    i = mx.arange(n)[:, None]
    if lengths is not None:
        bounds = mx.cumsum(seg_src, axis=0)[:-1]
        nseg = seg_src.shape[0]
    else:
        bounds = seg_src[1:]
        nseg = seg_src.shape[0] - 1
    seg = mx.sum((i >= bounds[None, :]).astype(mx.int32), axis=1)
    lin = (seg[:, None] * R + mx.arange(R)[None, :]).reshape(-1)
    vals = df.reshape(-1)
    has_init = initial is not None
    init = float(initial) if has_init else {"sum": 0.0, "mean": 0.0, "prod": 1.0,
                                            "amax": -float("inf"), "max": -float("inf"),
                                            "amin": float("inf"), "min": float("inf")}.get(reduce, 0.0)
    out = mx.full((nseg * R,), init, dtype=df.dtype)
    if reduce == "sum":
        out = out.at[lin].add(vals)
    elif reduce == "prod":
        out = out.at[lin].multiply(vals)
    elif reduce in ("max", "amax"):
        out = out.at[lin].maximum(vals)
    elif reduce in ("min", "amin"):
        out = out.at[lin].minimum(vals)
    elif reduce == "mean":
        cnt = mx.zeros(out.shape, dtype=out.dtype).at[lin].add(mx.ones(lin.shape[0]))
        out = out.at[lin].add(vals)
        out = mx.where(cnt > 0, out / mx.maximum(cnt, 1),
                       mx.full_like(out, init if has_init else float("nan")))
    else:
        return _raise(f"segment_reduce {reduce}")
    return mx.moveaxis(out.reshape(nseg, R).reshape((nseg,) + tm.shape[1:]), 0, ax)


def _lexsort_cols(flat):
    order = mx.arange(flat.shape[0])
    if flat.dtype.size > 4:
        with mx.stream(mx.cpu):
            for k in range(flat.shape[1] - 1, -1, -1):
                order = mx.take(order, mx.argsort(mx.take(flat[:, k], order)).astype(mx.int32))
    else:
        for k in range(flat.shape[1] - 1, -1, -1):
            order = mx.take(order, mx.argsort(mx.take(flat[:, k], order)).astype(mx.int32))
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
    bpos = mx.take(mx.argsort(~change).astype(mx.int32), mx.arange(nuniq))
    uniq = mx.take(srt, bpos, axis=0)
    uniq = mx.moveaxis(uniq.reshape((nuniq,) + tm.shape[1:]), 0, ax)
    sinv = mx.cumsum(change.astype(mx.int32), axis=0) - 1
    rev = mx.argsort(order).astype(mx.int32)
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

def _unique_consecutive_torch(a, return_inverse=False, return_counts=False, dim=None):
    # torch.unique_consecutive: python API drops unrequested extras.
    v, inv, cnt = _unique_consecutive(a, True, True, dim)
    out = (v,)
    if return_inverse:
        out += (inv,)
    if return_counts:
        out += (cnt,)
    return out[0] if len(out) == 1 else out

def _complex_polar(mag, ang):
    # abs * (cos + i sin); mx builds complex via real+imag parts.
    m, ph = _mx(mag).astype(mx.complex64), _mx(ang).astype(mx.complex64)
    return m * mx.exp(mx.array(1j, dtype=mx.complex64) * ph)
def _select_scatter(self, src, dim, index):
    s, t = _mx(src), _mx(self)
    d = dim % t.ndim
    # torch select() wraps a negative index once, then IndexErrors when it is
    # still out of range: -95 on size 4 errors, never wraps to a position.
    ix = int(index)
    if ix < 0:
        ix += t.shape[d]
    if not 0 <= ix < t.shape[d]:
        raise IndexError(
            f"select(): index {index} out of range for tensor of size "
            f"{list(t.shape)} at dimension {dim}")
    mask = (mx.arange(t.shape[d]) == ix)
    mask = mx.reshape(mask, [1] * d + [-1] + [1] * (t.ndim - d - 1))
    return mx.where(mask, mx.broadcast_to(mx.expand_dims(s, d), t.shape), t)


def _slice_scatter(self, src, dim=0, start=None, end=None, step=1):
    s, t = _mx(src), _mx(self)
    d = dim % t.ndim
    n = t.shape[d]
    # torch slice() wraps a negative bound once, then clamps to [0, n]
    st = 0 if start is None else max(n + int(start), 0) if int(start) < 0 else min(int(start), n)
    en = n if end is None else max(n + int(end), 0) if int(end) < 0 else min(int(end), n)
    step = int(step)
    if en <= st:
        return t  # empty slice: nothing to write
    pos = mx.arange(n)
    mask = (pos >= st) & (pos < en) & ((pos - st) % step == 0)
    # src index at masked position i is (i - st)//step
    src_idx = mx.clip((pos - st) // step, 0, s.shape[d] - 1)
    gathered = mx.take(s, src_idx, axis=d)
    mask = mx.reshape(mask, [1] * d + [-1] + [1] * (t.ndim - d - 1))
    return mx.where(mask, gathered, t)


def _diagonal_scatter(self, src, offset=0, dim1=0, dim2=1):
    # src's last axis enumerates the diagonal; positions (i, i+offset)
    s, t = _mx(src), _mx(self)
    d1, d2 = dim1 % t.ndim, dim2 % t.ndim
    perm = [i for i in range(t.ndim) if i not in (d1, d2)] + [d1, d2]
    tm = mx.transpose(t, perm)
    m, n = tm.shape[-2], tm.shape[-1]
    ii = mx.arange(m)[:, None]
    jj = mx.arange(n)[None, :]
    if offset >= 0:
        cond, lin = jj - ii == offset, ii
    else:
        cond, lin = ii - jj == -offset, jj
    gathered = mx.take(s, mx.where(cond, lin, 0), axis=-1)
    cond = mx.broadcast_to(mx.expand_dims(cond, tuple(range(tm.ndim - 2))), tm.shape)
    out = mx.where(cond, gathered, tm)
    out = mx.transpose(out, [perm.index(i) for i in range(t.ndim)])
    return out


def _masked_scatter(self, mask, source):
    t = _mx(self)
    # aten.masked_scatter's mask is bool by contract; defer a non-bool arg
    # rather than astype (an int tensor is positions-ish, not a mask).
    fm = mx.broadcast_to(_bool_mask(mask, "aten.masked_scatter"), t.shape).reshape(-1)
    src = _mx(source).reshape(-1)
    cnt = int(np.array(mx.sum(fm.astype(mx.int32))))
    rank = mx.cumsum(fm.astype(mx.int32), axis=0) - 1
    vals = mx.take(src, mx.clip(rank, 0, max(cnt - 1, 0)))
    return mx.where(fm, vals, t.reshape(-1)).reshape(t.shape)


def _as_strided_scatter(self, src, size, stride, storage_offset=None):
    s, t = _mx(src), _mx(self)
    off = int(storage_offset or 0)
    idx = mx.full(tuple(size), off, dtype=mx.int32)
    for i, (sz, st) in enumerate(zip(size, stride)):
        sh = [1] * len(size)
        sh[i] = sz
        idx = idx + mx.reshape(mx.arange(sz, dtype=mx.int32) * int(st), sh)
    flat_idx = idx.reshape(-1)
    flat_src = s.reshape(-1)
    # aten refuses writes where two elements share one storage location;
    # the multiply+add composition below would silently sum them.
    srt = mx.sort(flat_idx)
    if int(mx.sum((srt[1:] == srt[:-1]).astype(mx.int32))):
        return _raise("aten.as_strided_scatter: duplicate write positions "
                      "(aten refuses overlapping scatter)")
    out = t.reshape(-1)
    out = out.at[flat_idx].multiply(mx.zeros(flat_idx.shape[0], dtype=out.dtype))
    return out.at[flat_idx].add(flat_src).reshape(t.shape)



def _scatter(self, dim, index, src):
    # aten.scatter(input, dim, index, src): out[index[...]] = src[...]
    # along dim; index and src share a shape (src may be a scalar).
    # Overwrite mode needs no accumulation, so put_along_axis is exact -
    # mlx sizes the axis extent from indices/values and broadcasts the
    # rest against the input.
    t = _mx(self)
    if dim < 0:
        dim += t.ndim
    idx = _mx(index)
    if mx.issubdtype(idx.dtype, mx.bool_):
        # a bool index is a mask in aten, never 0/1 positions - defer
        # rather than write the wrong slots.
        return _raise("aten.scatter: a bool index tensor is a mask, not an int index")
    if _scatter_dup_count(idx, dim, t.shape):
        if t.ndim == 2:
            return _scatter_ordered(t, dim, idx, src)
        return _raise("scatter along a dim with duplicate indices (the "
                      "atomic scatter path) is deferred: the omarchy "
                      "Vulkan backend has no atomics; reduce the indices "
                      "to be unique")
    s = mx.array(_mx(src)).astype(t.dtype)
    if s.ndim == 0:
        s = mx.broadcast_to(s, idx.shape)
    ib = mx.broadcast_to(idx.astype(mx.int32), s.shape)
    return mx.put_along_axis(t, ib, s, axis=dim)


def _scatter_reduce(self, dim, index, src, reduce, include_self=True):
    # aten.scatter_reduce: out[index[...]] = reduce(out[index[...]], src[...])
    # with include_self picking whether the original input element joins the
    # reduction. With unique indices each output element is touched once, so
    # the reduction is a gather-apply-put - no atomics, deterministic, and
    # bit-identical to the single-contributor torch result. Duplicate
    # indices are the deferred atomic path (Q-57) and refuse.
    t = _mx(self)
    if dim < 0:
        dim += t.ndim
    idx = _mx(index)
    if mx.issubdtype(idx.dtype, mx.bool_):
        return _raise("aten.scatter_reduce: a bool index tensor is a mask, not an int index")
    if _scatter_dup_count(idx, dim, t.shape):
        if reduce == "sum" and include_self and t.ndim == 2:
            return _scatter_ordered(t, dim, idx, src, add=True)
        return _raise("scatter_reduce under duplicate indices (the "
                      "atomic path) is deferred: the omarchy Vulkan "
                      "backend has no atomics; reduce the indices to be "
                      "unique")
    s = mx.array(_mx(src)).astype(t.dtype)
    if s.ndim == 0:
        s = mx.broadcast_to(s, idx.shape)
    ib = mx.broadcast_to(idx.astype(mx.int32), s.shape)
    old = mx.take_along_axis(t, ib, axis=dim)
    if reduce == "sum":
        base = old if include_self else mx.zeros_like(old)
        vals = base + s
    elif reduce == "prod":
        base = old if include_self else mx.ones_like(old)
        vals = base * s
    elif reduce == "mean":
        # unique indices give every output element exactly one contributor:
        # include_self means {old, s}, else just {s}.
        vals = (old + s) / 2 if include_self else s
    elif reduce == "amax":
        vals = mx.maximum(old, s) if include_self else s
    elif reduce == "amin":
        vals = mx.minimum(old, s) if include_self else s
    else:
        _raise("scatter_reduce reduce=%s is deferred (Q-57)" % reduce)
    return mx.put_along_axis(t, ib, vals.astype(t.dtype), axis=dim)


def _fft_norm_scale(norm, n):
    return {"forward": 1.0, "ortho": np.sqrt(n)}.get(norm, float(n))


def _hfft(a, n=None, dim=-1, norm=None):
    # hfft(a) = irfft(conj(a)) * scale; aten's backward norm scales by n.
    a = _mx(a)
    m = int(n) if n is not None else 2 * (a.shape[dim] - 1)
    r = mx.fft.irfft(mx.conj(a), m, axis=dim)
    return r * _fft_norm_scale(norm, m)


def _ihfft(a, n=None, dim=-1, norm=None):
    # ihfft(a) = conj(rfft(a)) / scale.
    a = _mx(a)
    m = int(n) if n is not None else a.shape[dim]
    r = mx.conj(mx.fft.rfft(a, m, axis=dim))
    return r / _fft_norm_scale(norm, m)


def _hann(L, periodic, dtype):
    den = L if periodic else L - 1
    w = 0.5 - 0.5 * mx.cos(2 * np.pi * mx.arange(L) / max(den, 1))
    if dtype is not None and dtype not in _MX_DT:
        return _raise(f"hann_window dtype {dtype}")
    mdt = _MX_DT[dtype] if dtype is not None else mx.float32
    return w.astype(mdt)


def _stft(a, n_fft, hop_length, win_length, window, normalized, onesided,
          return_complex, align_to_window):
    # aten::stft never pads: the python wrapper's center=True lands here
    # as a separate pad node, so center=False is the right mx mapping.
    if align_to_window is not None:
        return _raise("stft align_to_window")
    w = _mx(window) if window is not None else None
    r = mx.fft.stft(_mx(a), int(n_fft), hop_length, win_length, w,
                    center=False, norm="ortho" if normalized else "backward",
                    onesided=onesided)
    if return_complex is False:
        r = mx.stack([mx.real(r), mx.imag(r)], axis=-1)
    return r
def _sort_idx(a, dim, descending):
    """The index order shared by sort/argsort/msort. mx.argsort is documented
    stable ("equal elements preserve their relative order"), so torch's
    stable=True is honored without a defer; a stable result also satisfies
    torch's unstable contract. Descending negates the key: integers on ~a
    (an order-reversing bijection with no INT_MIN wraparound); floats on
    -(NaN-pinned-to-+inf) because aten treats NaN as greater than every
    value - descending puts NaN first, while plain -a would put it last.
    Ascending mx.argsort already ends NaN, matching aten. Integral sorts
    run on an explicit CPU stream (no integral argsort kernel in the
    omarchy backend); see _mode."""
    if descending:
        if mx.issubdtype(a.dtype, mx.floating):
            key = -mx.where(mx.isnan(a), mx.inf, a)
        else:
            key = ~a
    else:
        key = a
    if mx.issubdtype(a.dtype, mx.integer):
        with mx.stream(mx.cpu):
            return mx.argsort(key, axis=dim).astype(mx.int32)
    return mx.argsort(key, axis=dim).astype(mx.int32)


def _sort(a, dim=-1, descending=False, stable=None):
    a = _mx(a)
    idx = _sort_idx(a, dim if dim is not None else -1, descending)
    v = mx.take_along_axis(a, idx, axis=dim)
    return (v, idx.astype(mx.int64))


def _argsort(a, dim=-1, descending=False, stable=None):
    a = _mx(a)
    return _sort_idx(a, dim if dim is not None else -1, descending).astype(mx.int64)


def _msort(a):
    # torch.msort is torch.sort along dim 0 with no index output
    return _sort(a, dim=0)[0]

def _median_dim(a, dim, keepdim=False):
    # torch takes the LOWER middle element and reports its source index
    a = _mx(a)
    n = a.shape[dim]
    if a.dtype.size > 4:
        with mx.stream(mx.cpu):
            idx = mx.argsort(a, axis=dim).astype(mx.int32)
    else:
        idx = mx.argsort(a, axis=dim).astype(mx.int32)
    k = (n - 1) // 2
    sl = [slice(None)] * a.ndim
    sl[dim] = slice(k, k + 1)
    mid_idx = idx[tuple(sl)]
    mid_val = mx.take_along_axis(a, mid_idx, axis=dim)
    if not keepdim:
        mid_idx = mx.squeeze(mid_idx, axis=dim)
        mid_val = mx.squeeze(mid_val, axis=dim)
    return (mid_val, mid_idx.astype(mx.int64))

def _median_flat(a):
    a = _mx(a).reshape(-1)
    s = mx.sort(a)
    return s[(a.size - 1) // 2]

def _median(a, dim=None, keepdim=False):
    if dim is None:
        return _median_flat(a)
    return _median_dim(a, dim, keepdim)

def _nanmedian(a, dim=None, keepdim=False):
    # NaN excluded: sort with NaN pinned to +inf, pick (cnt-1)//2 per slice
    a = _mx(a)
    if dim is None:
        flat = a.reshape(-1)
        fin = mx.where(mx.isnan(flat), mx.array(float("inf"), flat.dtype), flat)
        cnt = int(np.array(mx.sum(~mx.isnan(flat))))
        if cnt == 0:
            return mx.array(float("nan"), flat.dtype)
        s = mx.sort(fin)
        return s[(cnt - 1) // 2]
    n = a.shape[dim]
    fin = mx.where(mx.isnan(a), mx.array(float("inf"), a.dtype), a)
    if fin.dtype.size > 4:
        with mx.stream(mx.cpu):
            idx = mx.argsort(fin, axis=dim).astype(mx.int32)
    else:
        idx = mx.argsort(fin, axis=dim).astype(mx.int32)
    vals = mx.take_along_axis(fin, idx, axis=dim)
    cnt = mx.sum(~mx.isnan(a), axis=dim, keepdims=True)
    k = mx.maximum((cnt - 1) // 2, 0)
    mid_val = mx.take_along_axis(vals, k, axis=dim)
    mid_val = mx.where(cnt == 0, mx.array(float("nan"), a.dtype), mid_val)
    mid_idx = mx.take_along_axis(idx, k, axis=dim)
    if not keepdim:
        mid_val = mx.squeeze(mid_val, axis=dim)
        mid_idx = mx.squeeze(mid_idx, axis=dim)
    return (mid_val, mid_idx.astype(mx.int64))

def _aminmax(a, dim=None, keepdim=False):
    a = _mx(a)
    if dim is None:
        return (mx.min(a), mx.max(a))
    return (mx.min(a, axis=dim, keepdims=keepdim),
            mx.max(a, axis=dim, keepdims=keepdim))


def _searchsorted(s, v, out_int32=False, right=False, side=None, out=None, sorter=None):
    # aten.searchsorted(seq, v): the insertion rank into a sorted sequence —
    # mx.searchsorted computes it directly ('left' counts elements < v,
    # 'right' counts <= v, matching right=False/True) and already ranks NaN
    # to len(seq) like aten. mx.searchsorted is 1-D only, so a batched seq
    # ranks per leading row; aten requires v scalar or same-rank with
    # matching leading dims there. Inputs wider than 32 bits (int64 seq or
    # values, float64) have no kernel in the omarchy backend and run on an
    # explicit CPU stream, the same call the integral sorts make in _mode.
    s = _mx(s)
    if sorter is not None:
        s = mx.take(s, _mx(sorter).astype(mx.int32), axis=-1)
    vv = _mx(v)
    if not isinstance(vv, mx.array):
        vv = mx.array(vv)
    n = s.shape[-1]
    sd = "right" if (side == "right" or (side is None and right)) else "left"

    def _rows():
        if s.ndim == 1:
            return mx.searchsorted(s, vv, side=sd)
        if vv.ndim > 0 and (vv.ndim != s.ndim or vv.shape[:-1] != s.shape[:-1]):
            raise RuntimeError(
                "aten.searchsorted: N-D sorted_sequence requires input with "
                "the same rank and matching leading dims")
        rows = s.reshape(-1, n)
        if vv.ndim == 0:
            return mx.stack(
                [mx.searchsorted(rows[i], vv, side=sd)
                 for i in range(rows.shape[0])]).reshape(s.shape[:-1])
        vrows = vv.reshape(-1, vv.shape[-1])
        return mx.stack(
            [mx.searchsorted(rows[i], vrows[i], side=sd)
             for i in range(rows.shape[0])]).reshape(vv.shape)

    if s.dtype.size > 4 or vv.dtype.size > 4:
        with mx.stream(mx.cpu):
            idx = _rows()
    else:
        idx = _rows()
    return idx.astype(mx.int32 if out_int32 else mx.int64)


def _bucketize(v, b, out_int32=False, right=False):
    # aten.bucketize(v, boundaries): searchsorted against a 1-D boundary
    # tensor — the same lowering with boundaries as the sequence.
    return _searchsorted(b, v, out_int32=out_int32, right=right)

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
        mx.ones((1,), dtype=mx.bool_),
        mx.any(am[1:] != am[:-1], axis=tuple(range(1, am.ndim))),
    ])
    cnt_arr = mx.sum(keep.astype(mx.int32))
    # kept positions, in order: stable argsort of ~keep puts kept first
    order = mx.argsort((~keep).astype(mx.int32)).astype(mx.int32)
    kept = order[:int(np.array(cnt_arr))]
    out = mx.take(am, kept, axis=0)
    out = mx.moveaxis(out, 0, ax)
    # flattened form: unrequested extras come back as empty int64 tensors.
    e = mx.zeros((0,), dtype=mx.int64)
    inv = (mx.cumsum(keep.astype(mx.int32), axis=0) - 1).astype(mx.int64) if return_inverse else e
    ends = mx.concatenate([kept[1:], mx.array([n], dtype=kept.dtype)])
    counts = (ends - kept).astype(mx.int64) if return_counts else e
    return (out, inv, counts)
def _linalg_qr(a, mode="reduced"):
    a = _mx(a)
    q, r = mx.linalg.qr(a)
    if mode == "r":
        return (mx.zeros((0,), dtype=a.dtype), r)
    if mode == "complete" and a.shape[-2] > a.shape[-1]:
        return _raise("qr complete")  # mx.qr is reduced-only
    return (q, r)

def _linalg_lu(a, pivot=True):
    # mx.lu returns a permutation vector with LU = A[p]; aten wants the
    # P matrix with PA = LU -> P = I[p].
    if not pivot:
        return _raise("lu pivot=False")  # mx always pivots; CPU aten raises too
    a = _mx(a)
    p, l, u = mx.linalg.lu(a)
    return (mx.eye(a.shape[-2], dtype=a.dtype)[p], l, u)

def _linalg_lu_factor_ex(a, pivot=True, check_errors=False):
    if not pivot:
        return _raise("lu_factor pivot=False")
    lu, piv = mx.linalg.lu_factor(_mx(a))
    info = mx.zeros(piv.shape[:-1], dtype=mx.int32)
    return (lu, piv + 1, info)  # aten pivots are 1-based

def _first_bad_info(bad):
    # aten info contract: 1-based index of the first failing pivot per
    # matrix, 0 when the whole batch decomposed cleanly.
    idx = mx.argmax(bad.astype(mx.int32), axis=-1) + 1
    return mx.where(mx.any(bad, axis=-1), idx, mx.zeros_like(idx)).astype(mx.int32)

def _lu_sing_mask(a):
    # an exact-zero U pivot marks a singular input, per batch element.
    lu, _piv = mx.linalg.lu_factor(_mx(a))
    return mx.diagonal(lu, axis1=-2, axis2=-1) == 0

def _linalg_inv(a):
    a = _mx(a)
    if bool(np.array(mx.any(_lu_sing_mask(a))).item()):
        return _raise("linalg_inv singular")  # torch raises _LinAlgError
    return mx.linalg.inv(a)

def _linalg_inv_ex(a, check_errors=False):
    a = _mx(a)
    return (mx.linalg.inv(a), _first_bad_info(_lu_sing_mask(a)))

def _linalg_solve_tri(a, b, upper, left=True, unitriangular=False):
    a, b = _mx(a), _mx(b)
    if unitriangular:
        # diagonal forced to 1: A' = A + (1 - diag(A)) * I
        a = a + (1 - mx.diagonal(a, axis1=-2, axis2=-1))[..., None] * mx.eye(a.shape[-1], dtype=a.dtype)
    if not left:
        # X A = B  <=>  A^T X^T = B^T
        return mx.swapaxes(mx.linalg.solve_triangular(
            mx.swapaxes(a, -1, -2), mx.swapaxes(b, -1, -2),
            upper=not upper), -1, -2)
    return mx.linalg.solve_triangular(a, b, upper=upper)

def _matrix_exp(a):
    # scaling & squaring on the Taylor series: scale to ||A||_inf < ~0.5
    a = _mx(a)
    n = a.shape[-1]
    infn = float(np.array(mx.max(mx.sum(mx.abs(a), axis=-1))))
    s = max(0, int(np.ceil(np.log2(infn / 0.4))) if infn > 0.4 else 0)
    x = a / float(2 ** s)
    e = mx.eye(n, dtype=a.dtype)
    term = mx.eye(n, dtype=a.dtype)
    for k in range(1, 18):
        term = term @ x / k
        e = e + term
    for _ in range(s):
        e = e @ e
    return e

def _chol_bad(l):
    # a non-positive or NaN factor diagonal marks a non-PD input; the
    # first bad position is aten's info (1-based, via _first_bad_info).
    return ~(mx.diagonal(l, axis1=-2, axis2=-1) > 0)

def _linalg_cholesky(a, upper=False):
    l = mx.linalg.cholesky(_mx(a), upper=upper)
    if bool(np.array(mx.any(_chol_bad(l))).item()):
        return _raise("linalg_cholesky not positive-definite")
    return l

def _linalg_cholesky_ex(a, upper=False, check_errors=False):
    l = mx.linalg.cholesky(_mx(a), upper=upper)
    return (l, _first_bad_info(_chol_bad(l)))

def _linalg_solve(A, B, left=True):
    A = _mx(A)
    if bool(np.array(mx.any(_lu_sing_mask(A))).item()):
        return _raise("linalg_solve singular")
    if left:
        return mx.linalg.solve(A, _mx(B))
    return mx.swapaxes(mx.linalg.solve(
        mx.swapaxes(A, -1, -2), mx.swapaxes(_mx(B), -1, -2)), -1, -2)

def _linalg_solve_ex(A, B, left=True, check_errors=False):
    A = _mx(A)
    if left:
        x = mx.linalg.solve(A, _mx(B))
    else:
        x = mx.swapaxes(mx.linalg.solve(
            mx.swapaxes(A, -1, -2), mx.swapaxes(_mx(B), -1, -2)), -1, -2)
    return (x, _first_bad_info(_lu_sing_mask(A)))

def _svd(a, some=True, compute_uv=True):
    a = _mx(a)
    u, s, vh = mx.linalg.svd(a, compute_uv=compute_uv)
    if not compute_uv:
        return (u, s, vh)
    m, n = a.shape[-2], a.shape[-1]
    if some:
        u = u[..., :min(m, n)]
        vh = vh[..., :min(m, n), :]
    return (u, s, vh)

def _lu_unpack(lu_data, lu_piv, unpack_data=True, unpack_pivots=True):
    lu, piv = _mx(lu_data), _mx(lu_piv).astype(mx.int32)
    if lu.ndim > 2 or piv.ndim > 1:
        return _raise("lu_unpack batched")  # pivot replay is unbatched only
    m, n = lu.shape[-2], lu.shape[-1]
    k = min(m, n)
    l = mx.eye(m, k, dtype=lu.dtype) + mx.tril(lu[..., :m, :k], -1)
    u = mx.triu(lu[..., :k, :n])
    pmat = mx.eye(m, dtype=lu.dtype)
    if unpack_pivots:
        perm = mx.arange(m)
        for i in range(piv.shape[-1]):
            pi = piv[i] - 1
            at_i = mx.take(perm, pi)
            at_pi = perm[i]
            perm = mx.where(mx.arange(m) == i, at_i,
                            mx.where(mx.arange(m) == pi, at_pi, perm))
        # torch's P is the inverse of the applied-swaps matrix (A = P L U)
        pmat = mx.swapaxes(mx.eye(m, dtype=lu.dtype)[perm], -1, -2)
    return (pmat, l, u)

def _triangular_solve(b, a, upper=True, transpose=False, unitriangular=False):
    a = _mx(a)
    aa = mx.swapaxes(a, -1, -2) if transpose else a
    return (_linalg_solve_tri(aa, _mx(b), upper if not transpose else not upper,
                              True, unitriangular), a)

def _cholesky_solve(b, c, upper=False):
    # A = LL^T (or U^T U): two triangular solves.
    c = _mx(c)
    if upper:
        y = mx.linalg.solve_triangular(mx.swapaxes(c, -1, -2), _mx(b), upper=False)
        return mx.linalg.solve_triangular(c, y, upper=True)
    y = mx.linalg.solve_triangular(c, _mx(b), upper=False)
    return mx.linalg.solve_triangular(mx.swapaxes(c, -1, -2), y, upper=True)


def _renorm(a, p, dim, maxnorm):
    # aten norm is over all axes EXCEPT dim (each index of dim bounds a slice)
    a = _mx(a)
    axes = tuple(i for i in range(a.ndim) if i != dim % a.ndim)
    d = mx.sum(mx.abs(a) ** float(p), axis=axes, keepdims=True) ** (1.0 / float(p))
    scale = mx.minimum(mx.array(1.0, dtype=a.dtype), float(maxnorm) / (d + 1e-7))
    return a * scale

def _pinv(a, rcond, hermitian=False):
    a = _mx(a)
    m, n = a.shape[-2], a.shape[-1]
    if hermitian:
        w, v = mx.linalg.eigh(a)
        tol = float(rcond) * mx.max(mx.abs(w), axis=-1, keepdims=True)
        iw = mx.where(mx.abs(w) > tol, 1.0 / w, mx.zeros_like(w))
        return (v * iw[..., None, :]) @ mx.swapaxes(v, -1, -2)
    u, s, vh = mx.linalg.svd(a)
    k = min(m, n)
    tol = float(rcond) * mx.max(s, axis=-1, keepdims=True)
    is_ = mx.where(s > tol, 1.0 / s, mx.zeros_like(s))
    # pinv = V S+ U^T with the thin k-slices of the full factors
    vk = mx.swapaxes(vh[..., :k, :], -1, -2)
    uk = u[..., :k]
    return (vk * is_[..., None, :]) @ mx.swapaxes(uk, -1, -2)

def _matrix_power(a, n):
    a = _mx(a)
    if n == 0:
        return mx.broadcast_to(mx.eye(a.shape[-1], dtype=a.dtype), a.shape)
    if n < 0:
        a, n = _linalg_inv(a), -n
    out = mx.broadcast_to(mx.eye(a.shape[-1], dtype=a.dtype), a.shape)
    while n:
        if n & 1:
            out = out @ a
        a = a @ a
        n >>= 1
    return out

def _hh_full(r, t):
    # Q = H_1 ... H_k, H_i = I - tau_i v_i v_i^T with v_i = e_i + R[i+1:, i]
    m, n = r.shape[-2], r.shape[-1]
    q = mx.eye(m, dtype=r.dtype)
    for i in range(min(m, n)):
        v = mx.concatenate([mx.zeros((i,), dtype=r.dtype),
                            mx.ones((1,), dtype=r.dtype),
                            r[i + 1:, i]])
        q = q - t[i] * (q @ v)[:, None] * v[None, :]
    return q

def _householder(input_, tau):
    r = _mx(input_)
    if r.ndim != 2:
        return _raise("householder_product batched")
    return _hh_full(r, _mx(tau))[:, :r.shape[-1]]  # aten returns the thin Q

def _ormqr(input_, input2, input3, left=True, transpose=False):
    # aten arg order: (reflectors, tau, other) — out is op(Q) @ other.
    r, t = _mx(input_), _mx(input2)
    if r.ndim != 2:
        return _raise("ormqr batched")
    q = _hh_full(r, t)
    if transpose:
        q = mx.swapaxes(q, -1, -2)
    return (q @ _mx(input3)) if left else (_mx(input3) @ q)

def _lu_solve(b, lu_data, lu_piv):
    lu, piv = _mx(lu_data), _mx(lu_piv).astype(mx.int32)
    if lu.ndim > 2 or piv.ndim > 1 or lu.shape[-2] != lu.shape[-1]:
        return _raise("lu_solve non-square/batched")
    m = lu.shape[-2]
    perm = mx.arange(m)
    for i in range(piv.shape[-1]):
        pi = piv[i] - 1
        at_i = mx.take(perm, pi)
        at_pi = perm[i]
        perm = mx.where(mx.arange(m) == i, at_i,
                        mx.where(mx.arange(m) == pi, at_pi, perm))
    y = mx.take(_mx(b), perm, axis=-2)  # P b
    z = mx.linalg.solve_triangular(
        mx.tril(lu[..., :m, :], -1) + mx.eye(m, dtype=lu.dtype), y, upper=False)
    return mx.linalg.solve_triangular(mx.triu(lu), z, upper=True)

def _matrix_rank(a, tol, hermitian=False):
    a = _mx(a)
    s = mx.linalg.eigvalsh(a) if hermitian else mx.linalg.svd(a)[1]
    s = mx.abs(s)
    return mx.sum(s > _mx(tol), axis=-1).astype(mx.int64)

def _eigh_uplo(a, UPLO="L"):
    a = _mx(a)
    if UPLO != "L":
        a = mx.swapaxes(a, -1, -2)
    return mx.linalg.eigh(a)

def _eigvalsh_uplo(a, UPLO="L"):
    return _eigh_uplo(a, UPLO)[0]
def _loss_reduce(l, reduction):
    # plain element losses: mean divides by numel even when weighted.
    if reduction == "none":
        return l
    if reduction == "sum":
        return mx.sum(l)
    return mx.mean(l)

def _bce(x, t, weight=None, reduction="mean"):
    x, t = _mx(x), _mx(t)
    l = -(t * mx.log(x) + (1 - t) * mx.log(1 - x))
    if weight is not None:
        l = l * _mx(weight)
    return _loss_reduce(l, _red(reduction, None, None))

def _bce_logits(x, t, weight=None, pos_weight=None, reduction="mean"):
    # -t*pw*logσ(x) - (1-t)*logσ(-x); logσ(v) = -log1p(e^{-v})
    x, t = _mx(x), _mx(t)
    lsg = lambda v: -mx.log1p(mx.exp(-v))
    pw = _mx(pos_weight) if pos_weight is not None else 1.0
    l = -(pw * t * lsg(x) + (1 - t) * lsg(-x))
    if weight is not None:
        l = l * _mx(weight)
    return _loss_reduce(l, _red(reduction, None, None))

def _huber(x, t, delta, reduction):
    d = mx.abs(_mx(x) - _mx(t))
    l = mx.where(d < delta, 0.5 * d * d, delta * (d - 0.5 * delta))
    return _loss_reduce(l, _red(reduction, None, None))

def _smooth_l1(x, t, beta, reduction):
    d = mx.abs(_mx(x) - _mx(t))
    l = mx.where(d < beta, 0.5 * d * d / beta, d - 0.5 * beta)
    return _loss_reduce(l, _red(reduction, None, None))

def _hinge_emb(x, t, margin, reduction):
    x, t = _mx(x), _mx(t)
    l = mx.where(t == 1, x, mx.maximum(margin - x, 0.0))
    return _loss_reduce(l, _red(reduction, None, None))

def _margin_rank(x1, x2, t, margin, reduction):
    l = mx.maximum(margin - _mx(t) * (_mx(x1) - _mx(x2)), 0.0)
    return _loss_reduce(l, _red(reduction, None, None))

def _multi_margin(x, t, p, margin, weight, reduction):
    # row-wise: sum_{j != t} relu(margin - x_t + x_j)^p / C, times w[t].
    x, t = _mx(x), _mx(t).astype(mx.int32)
    C = x.shape[-1]
    xt = mx.take_along_axis(x, t[..., None], axis=-1)
    l = mx.maximum(margin - xt + x, 0.0) ** float(p)
    l = l * (t[..., None] != mx.arange(C)).astype(l.dtype)
    l = mx.sum(l, axis=-1) / C
    if weight is not None:
        l = l * _mx(weight)[t]
    return _loss_reduce(l, _red(reduction, None, None))

def _pairwise_dist(x1, x2, p, eps, keepdim):
    d = mx.abs(_mx(x1) - _mx(x2))
    l = mx.sum(d ** float(p), axis=1, keepdims=keepdim) ** (1.0 / float(p))
    return mx.maximum(l, eps)

def _dist(x, y, p):
    d = mx.abs(_mx(x) - _mx(y))
    p = float(p)
    if p == 0:
        return mx.sum((d != 0).astype(mx.int64))
    if p == float("inf"):
        return mx.max(d)
    if p == float("-inf"):
        return mx.min(d)
    return mx.sum(d ** p) ** (1.0 / p)

def _cos_emb_loss(x1, x2, t, margin, reduction):
    x1, x2, t = _mx(x1), _mx(x2), _mx(t)
    cos = mx.sum(x1 * x2, axis=1) / (
        _l2_clamped(x1, 1, 1e-12) * _l2_clamped(x2, 1, 1e-12))
    l = mx.where(t == 1, 1 - cos, mx.maximum(cos - margin, 0.0))
    return _loss_reduce(l, _red(reduction, None, None))
def _diag_embed(a, offset=0, dim1=-2, dim2=-1):
    # aten: the last dim walks the diagonal; dim1/dim2 name the two new
    # axes in the output's (ndim+1)-space; input's remaining dims fill
    # the leftover positions in order.
    a = _mx(a)
    nd = a.ndim + 1
    d1, d2 = dim1 % nd, dim2 % nd
    if d1 == d2:
        return _raise("diag_embed same dims")
    n = a.shape[-1] + abs(offset)
    e = ((mx.arange(n)[None, :] - mx.arange(n)[:, None]) == offset).astype(a.dtype)
    # entry (i,j) on the offset diagonal reads a[..., i + min(0,offset)]
    ki = mx.clip(mx.arange(n) + min(0, offset), 0, a.shape[-1] - 1)
    res = mx.take(a, ki, axis=-1)[..., :, None] * e
    perm = []
    ri = iter(range(nd - 2))
    for p in range(nd):
        perm.append(nd - 2 if p == d1 else nd - 1 if p == d2 else next(ri))
    return mx.transpose(res, perm)

def _block_diag(ts):
    # aten: 0-d -> 1x1 cell, 1-d -> a single 1xn row (NOT a diagonal),
    # 2-d -> the block as-is. Compose as padded blocks summed.
    mats = []
    for t in ts:
        t = _mx(t)
        if t.ndim == 0:
            t = mx.reshape(t, (1, 1))
        elif t.ndim == 1:
            t = t[None, :]
        elif t.ndim > 2:
            return _raise("block_diag ndim>2")
        mats.append(t)
    dt = mats[0].dtype
    mats = [m.astype(dt) for m in mats]
    R = sum(m.shape[0] for m in mats)
    C = sum(m.shape[1] for m in mats)
    acc = mx.zeros((R, C), dtype=dt)
    ro = co = 0
    for m in mats:
        acc = acc + mx.pad(m, [(ro, R - ro - m.shape[0]),
                               (co, C - co - m.shape[1])])
        ro += m.shape[0]
        co += m.shape[1]
    return acc

def _trace(a):
    """aten.trace parity: sum of the main-diagonal via the batched diagonal."""
    x = _mx(a)
    if x.ndim < 2:
        raise ValueError("trace() requires a tensor with at least 2 dimensions")
    if x.ndim > 2:
        # torch.trace is not batched: only the last two dims form the matrix
        raise ValueError("trace(): expected a matrix")
    return mx.sum(mx.diagonal(x, offset=0, axis1=0, axis2=1), axis=-1)

def _tri_indices(row, col, offset, dtype, lower):
    # static-shape producer: row/col are python ints at lower time, so
    # the index grid is computed eagerly.
    r, c = np.meshgrid(np.arange(row), np.arange(col), indexing="ij")
    m = (c - r <= offset) if lower else (c - r >= offset)
    idx = np.stack([r[m], c[m]])
    if dtype is not None and dtype not in _MX_DT:
        return _raise(f"tril_indices dtype {dtype}")
    mdt = _MX_DT[dtype] if dtype is not None else mx.int64
    return mx.array(idx).astype(mdt)

def _pixel_shuffle_nchw(a, upscale_factor):
    # (N, C*r^2, H, W) -> (N, C, H*r, W*r); channels decompose (c, rh, rw).
    a = _mx(a)
    r = int(upscale_factor)
    n, c, h, w = a.shape
    a = mx.reshape(a, (n, c // (r * r), r, r, h, w))
    a = mx.transpose(a, (0, 1, 4, 2, 5, 3))
    return mx.reshape(a, (n, c // (r * r), h * r, w * r))

def _pixel_unshuffle_nchw(a, downscale_factor):
    a = _mx(a)
    r = int(downscale_factor)
    n, c, h, w = a.shape
    a = mx.reshape(a, (n, c, h // r, r, w // r, r))
    a = mx.transpose(a, (0, 1, 3, 5, 2, 4))
    return mx.reshape(a, (n, c * r * r, h // r, w // r))

def _channel_shuffle(a, groups):
    a = _mx(a)
    g = int(groups)
    n, c = a.shape[0], a.shape[1]
    sh = [n, g, c // g] + list(a.shape[2:])
    a = mx.reshape(a, sh)
    a = mx.transpose(a, [0, 2, 1] + list(range(3, a.ndim)))
    return mx.reshape(a, [n, c] + list(a.shape[3:]))
def _bcast_axis(v, axis, ndim):
    sh = [1] * ndim
    sh[axis] = v.shape[0]
    return mx.reshape(v, sh)

def _area_positions(mscale, out, align, n):
    # aten area_pixel_compute_source_index: align_corners maps corners,
    # else half-pixel centers. mscale is the in/out ratio — 1/scale_factor
    # when the caller supplied scales. Positions are unclamped floats.
    i = mx.arange(out)
    if align:
        return i * ((n - 1) / (out - 1)) if out > 1 else mx.zeros((out,), dtype=mx.float32)
    return (i + 0.5) * mscale - 0.5

def _cubic_w(d):
    # Keys cubic convolution kernel, a = -0.75 (aten's bicubic).
    a = -0.75
    d = mx.abs(d)
    w1 = (a + 2) * d ** 3 - (a + 3) * d ** 2 + 1
    w2 = a * d ** 3 - 5 * a * d ** 2 + 8 * a * d - 4 * a
    return mx.where(d <= 1, w1, w2)

def _interp_axis(a, axis, out, mode, align, mscale):
    n = a.shape[axis]
    if mode == "nearest":
        idx = mx.floor(mx.arange(out) * mscale).astype(mx.int32)
        return mx.take(a, mx.clip(idx, 0, n - 1), axis=axis)
    raw = _area_positions(mscale, out, align, n)
    # aten clamps the position for linear modes but not for cubic —
    # cubic keeps an out-of-range fraction and clamps only its taps.
    pos = raw if mode == "bicubic" else mx.clip(raw, 0.0, float(n - 1))
    i0 = mx.floor(pos)
    t = pos - i0
    i0i = i0.astype(mx.int32)
    if mode == "bicubic":
        ws = [_cubic_w(t + 1), _cubic_w(t), _cubic_w(1 - t), _cubic_w(2 - t)]
        acc = None
        for k in range(4):
            ik = mx.clip(i0i + (k - 1), 0, n - 1)
            term = mx.take(a, ik, axis=axis) * _bcast_axis(ws[k], axis, a.ndim)
            acc = term if acc is None else acc + term
        return acc
    i1i = mx.clip(i0i + 1, 0, n - 1)
    i0i = mx.clip(i0i, 0, n - 1)
    w = _bcast_axis(t, axis, a.ndim)
    return mx.take(a, i0i, axis=axis) * (1 - w) + mx.take(a, i1i, axis=axis) * w

_SCALE_KEYS = {1: ("scales",), 2: ("scales_h", "scales_w"),
               3: ("scales_d", "scales_h", "scales_w")}

def _up(a, k, mode, align, output_size, args, kw):
    # shared resolver: .default overloads carry per-axis scales_<dhw>
    # (or `scales` for 1d); .vec carries scale_factors. Positional extras
    # disambiguate by type: lists are scale_factors, scalars per-axis.
    a = _mx(a)
    keys = _SCALE_KEYS[k]
    named = [kw.get(key) for key in keys]
    sf = list(kw["scale_factors"]) if kw.get("scale_factors") is not None else None
    extra = list(args)
    for v in extra:
        if isinstance(v, (list, tuple)) or isinstance(v, mx.array) and v.ndim:
            sf = list(v)
        else:
            for j in range(k):
                if named[j] is None:
                    named[j] = v
                    break
    if sf is None:
        sf = [s for s in named if s is not None] if any(
            s is not None for s in named) else None
        sf = sf if sf is not None and len(sf) == k else None
    # aten: output_size fixes the shape; a given scale_factor (per axis,
    # scalar, or list) instead drives the source-index mapping as 1/sf.
    if output_size is not None:
        out = [int(s) for s in output_size]
        if len(out) != k:
            return _raise("upsample output_size")
    elif sf is not None:
        out = [max(int(np.floor(a.shape[a.ndim - k + j] * float(sf[j]))), 1)
               for j in range(k)]
    else:
        return _raise("upsample size/scales")
    msc = [1.0 / float(sf[j]) if sf is not None else
           a.shape[a.ndim - k + j] / out[j] for j in range(k)]
    a, f = _opmath_f32(a)
    for j in range(k):
        f = _interp_axis(f, a.ndim - k + j, out[j], mode, align, msc[j])
    return f.astype(a.dtype)
def _split_spec(args, kw):
    # the split family's overloads name their spec arg differently:
    # sections / indices / tensor_indices_or_sections / split_size /
    # split_sizes; positional works for all.
    if args:
        return args[0]
    for k in ("sections", "indices", "tensor_indices_or_sections",
              "split_size", "split_sizes"):
        if kw.get(k) is not None:
            return kw[k]
    return None

def _tensor_split(a, *args, dim=0, **kw):
    # aten.tensor_split: int -> nearly equal sections (first r get one
    # extra); index list -> split at those boundaries; a tensor arg is
    # sections when 0-dim, indices when 1-dim.
    a = _mx(a)
    spec = _split_spec(args, kw)
    if len(args) > 1:
        dim = args[1]
    if isinstance(spec, mx.array):
        spec = int(spec) if spec.ndim == 0 else np.array(spec).tolist()
    if isinstance(spec, torch.Tensor):
        spec = int(spec) if spec.ndim == 0 else spec.tolist()
    dim %= a.ndim
    n = a.shape[dim]
    if isinstance(spec, int):
        if spec <= 0:
            return _raise("tensor_split sections <= 0")
        q, r = divmod(n, spec)
        return _split_sizes(a, [q + 1] * r + [q] * (spec - r), dim)
    return _split_sizes(a, [j - i for i, j in
                            zip([0] + list(spec), list(spec) + [n])], dim)

def _axis_split(a, spec, dim):
    # hsplit/vsplit/dsplit: int sections must divide evenly (unlike
    # tensor_split); index list splits at boundaries.
    a = _mx(a)
    if isinstance(spec, mx.array):
        spec = np.array(spec).tolist()
    if isinstance(spec, torch.Tensor):
        spec = spec.tolist()
    dim %= a.ndim
    n = a.shape[dim]
    if isinstance(spec, int):
        if spec <= 0 or n % spec:
            return _raise("axis_split uneven")
        return _split_even(a, n // spec, dim)
    return _split_sizes(a, [j - i for i, j in
                            zip([0] + list(spec), list(spec) + [n])], dim)

def _hsplit(a, *args, **kw):
    return _axis_split(a, _split_spec(args, kw), 0 if a.ndim == 1 else 1)

def _vsplit(a, *args, **kw):
    return _axis_split(a, _split_spec(args, kw), 0)

def _dsplit(a, *args, **kw):
    return _axis_split(a, _split_spec(args, kw), 2)

def _unsafe_split(a, *args, **kw):
    # unsafe_split / unsafe_split_with_sizes / split_with_sizes_copy:
    # int -> even run-length split; list -> explicit boundaries.
    dim = kw.get("dim", args[1] if len(args) > 1 else 0)
    spec = _split_spec(args, kw)
    a = _mx(a)
    return (_split_even(a, spec, dim) if isinstance(spec, int)
            else _split_sizes(a, spec, dim))

def _view_copy(a, size=None, dtype=None):
    # aten.view_copy(.dtype): the .dtype overload is Tensor.view(dtype) —
    # a bitcast that rescales the last dim by the element-size ratio,
    # which mx.view implements directly. f64 has no mx storage dtype.
    a = _mx(a)
    dt = dtype if isinstance(dtype, torch.dtype) else size
    if isinstance(dt, torch.dtype):
        mdt = _MX_DT.get(dt)
        if mdt is None or dt == torch.float64:
            return _raise("view_copy dtype")
        return mx.view(a, mdt)
    if size is None:
        return _raise("view_copy")
    return _reshape(a, size)

def _copy_(a, src=None, non_blocking=False, other=None):
    # aten.copy_: src broadcast into self's shape, cast to self's dtype;
    # the .Tensor overload names it `other`.
    a = _mx(a)
    s = _mx(src if src is not None else other)
    if not isinstance(s, mx.array):
        s = mx.array(s)
    return mx.broadcast_to(s, a.shape).astype(a.dtype)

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

def _empty_strided(size, stride=None, dtype=None, **kw):
    # strides are a torch storage concept; mx arrays are always
    # contiguous, so the stride arg is honored trivially by the layout.
    if dtype is not None and dtype not in _MX_DT:
        return _raise(f"empty_strided dtype {dtype}")
    return mx.empty(tuple(size),
                    dtype=_MX_DT[dtype] if dtype is not None else mx.float32)


def _new_empty_strided(a, size, dtype=None):
    a = _mx(a)
    if dtype is not None and dtype not in _MX_DT:
        return _raise(f"new_empty_strided dtype {dtype}")
    return mx.empty(tuple(size), dtype=_MX_DT[dtype] if dtype is not None else a.dtype)


def _tensor(d, **k):
    r = _mx(d) if isinstance(d, torch.Tensor) else \
        mx.array(np.array(_torch(d)) if isinstance(d, (list, tuple)) else d)
    dt = _q71_dt(k)
    return r if dt is None else r.astype(dt)


def _to_dense(a, dtype=None):
    if dtype is None:
        return _mx(a)
    if dtype not in _MX_DT:
        return _raise(f"to_dense dtype {dtype}")
    return _mx(a).astype(_MX_DT[dtype])

def _const_pad(a, pad, value=0.0):
    # aten.constant_pad_nd: pad is (l, r) pairs ordered last-dim-first.
    # A negative amount crops that edge before the fill — aten allows it.
    a = _mx(a)
    if len(pad) % 2 or len(pad) > 2 * a.ndim:
        return _raise("constant_pad_nd pad length")
    pairs = list(_pad_width(a, pad))
    for ax in range(a.ndim):
        l, r = pairs[ax]
        if l < 0 or r < 0:
            lo, hi = max(-l, 0), a.shape[ax] + min(r, 0)
            if hi <= lo:
                return _raise("constant_pad_nd empty")
            a = a[tuple(slice(lo, hi) if i == ax else slice(None)
                        for i in range(a.ndim))]
            pairs[ax] = (max(l, 0), max(r, 0))
    return mx.pad(a, tuple(pairs), mode="constant",
                  constant_values=mx.array(value).astype(a.dtype))

def _edge_pad(a, pad, kind):
    # reflection (mirror, edge excluded), replication (edge clamp) and
    # circular (mod wrap) pads as index maps — unlike a plain mx.pad this
    # keeps aten's negative-pad arms, and reflect's multi-mirror fold is
    # exact. aten bounds: last npad dims padded, ndim - npad in {1, 2},
    # reflect side < dim.
    a = _mx(a)
    npad = len(pad) // 2
    if len(pad) % 2 or a.ndim - npad not in (1, 2):
        return _raise(f"{kind}_pad dims")
    for i in range(npad):
        ax = a.ndim - 1 - i
        l, r = int(pad[2 * i]), int(pad[2 * i + 1])
        n = a.shape[ax]
        out = n + l + r
        if n <= 0 or out <= 0:
            return _raise(f"{kind}_pad size")
        if kind == "reflect":
            if l >= n or r >= n:
                return _raise("reflect pad >= dim")
            if n <= 1:
                if l or r:
                    return _raise("reflect pad len-1 dim")
                continue
            p = 2 * (n - 1)
            jm = (mx.arange(out) - l) % p
            idx = mx.where(jm < n, jm, p - jm)
        elif kind == "edge":
            idx = mx.clip(mx.arange(out) - l, 0, n - 1)
        else:  # circular
            idx = (mx.arange(out) - l) % n
        a = mx.take(a, idx.astype(mx.int32), axis=ax)
    return a

def _pad(a, pad, mode="constant", value=None):
    if mode == "constant":
        return _const_pad(a, pad, 0.0 if value is None else value)
    kind = {"reflect": "reflect", "replicate": "edge",
            "circular": "circular"}.get(mode)
    if kind is None:
        return _raise(f"pad mode {mode}")
    return _edge_pad(a, pad, kind)

def _pad_sequence(seqs, batch_first=False, padding_value=0.0):
    # aten.pad_sequence: every seq cast into seqs[0]'s dtype (no promotion),
    # stacked to (B, T_max, ...) then transposed unless batch_first.
    xs = [_mx(x) for x in seqs]
    if not xs:
        return _raise("pad_sequence empty")
    rest = xs[0].shape[1:]
    if xs[0].ndim == 0 or any(x.ndim != xs[0].ndim or x.shape[1:] != rest
                              for x in xs):
        return _raise("pad_sequence shape")
    tmax = max(x.shape[0] for x in xs)
    v = mx.array(padding_value).astype(xs[0].dtype)
    out = mx.stack([mx.pad(x.astype(xs[0].dtype),
                           [(0, tmax - x.shape[0])] + [(0, 0)] * (x.ndim - 1),
                           constant_values=v) for x in xs])
    return out if batch_first else mx.swapaxes(out, 0, 1)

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

def _fmod(a, b):
    # torch.fmod is the C trunc remainder (sign follows the dividend),
    # not Python floor-mod.
    a, b = _mx(a), _mx(b)
    return a - mx.trunc(a / b) * b
def _l2_clamped(a, dim, eps):
    return mx.maximum(mx.sqrt(mx.sum(mx.square(_mx(a)), axis=dim)), eps)


def _hypot(a, b):
    # aten.hypot: sqrt(a²+b²) without intermediate overflow — the scaled
    # form max*sqrt((a/max)²+(b/max)²); the max==0 and isinf arms keep
    # 0/0 and inf*nan away (aten: hypot(0,0)=0, hypot(inf,x)=inf).
    a, b = _mx(a), _mx(b)
    _fdts = (mx.float32, mx.float16, mx.bfloat16)
    if a.dtype not in _fdts or b.dtype not in _fdts:
        _raise("hypot on non-floating input")
    f1, f2 = _opmath_f32(a)[1], _opmath_f32(b)[1]
    m = mx.maximum(mx.abs(f1), mx.abs(f2))
    r = m * mx.sqrt(mx.square(f1 / m) + mx.square(f2 / m))
    out = mx.where(m == 0, m, mx.where(mx.isinf(m), m, r))
    return out.astype(_promote_dtype(a.dtype, b.dtype))


def _promote_dtype(dt1, dt2):
    # Rough torch-style promotion for the composed helpers: float64 >
    # float32 > bf16/f16 > ints; the table's callers mix same-dtype pairs
    # almost always, so this only guards the mixed case.
    order = (mx.bool_, mx.uint8, mx.int8, mx.int16, mx.int32, mx.int64,
             mx.uint16, mx.uint32, mx.uint64, mx.float16, mx.bfloat16,
             mx.float32, mx.float64)
    try:
        return dt1 if order.index(dt1) >= order.index(dt2) else dt2
    except ValueError:
        return dt1


def _gcd(a, b):
    # aten.gcd: euclid on the magnitudes, unrolled — 93 steps covers the
    # int64 Fibonacci bound; converged lanes freeze at (g, 0).
    a, b = mx.abs(_mx(a)), mx.abs(_mx(b))
    for _ in range(93):
        hi = mx.maximum(a, b)
        lo = mx.minimum(a, b)
        safe = mx.where(lo == 0, mx.ones_like(lo), lo)
        # converged lanes (lo == 0) freeze at g; the rest take a Euclid step
        a = mx.where(lo == 0, hi, lo)
        b = mx.where(lo == 0, mx.zeros_like(lo), mx.remainder(hi, safe))
    return mx.maximum(a, b)


def _lcm(a, b):
    # aten.lcm: |a*b|/gcd, and 0 when either side is 0.
    a, b = _mx(a), _mx(b)
    g = _gcd(a, b)
    out = mx.floor_divide(mx.abs(a) * mx.abs(b), g)
    return mx.where(g == 0, mx.zeros_like(g), out)


def _i0(a):
    # aten.i0: modified Bessel I0 — mx has no special-fn Bessel; the
    # power series sum_{k>=0} (x²/4)^k/(k!)² unrolled 30 terms converges
    # inside f32 tolerance through the finite range.
    a, f = _opmath_f32(a)
    u = mx.square(f * 0.5)
    term = mx.ones_like(f)
    s = mx.ones_like(f)
    for k in range(1, 31):
        term = term * u / (k * k)
        s = s + term
    return s.astype(a.dtype)
# sign-magnitude int views for the IEEE families: (int view dtype,
# magnitude mask, sign mask)
_SIGNED = {mx.float32: (mx.int32, 0x7fffffff, -0x80000000),
           mx.float64: (mx.int64, 0x7fffffffffffffff, -0x8000000000000000),
           mx.float16: (mx.int16, 0x7fff, -0x8000),
           mx.bfloat16: (mx.int16, 0x7fff, -0x8000)}

def _signbit(a):
    # aten.signbit: the literal sign bit — -0.0 and negative NaN are True.
    a = _mx(a)
    if a.dtype in _SIGNED:
        return mx.less(a.view(_SIGNED[a.dtype][0]), 0)
    return mx.less(a, 0)

def _copysign(a, b):
    # aten.copysign: |a| with b's sign bit — b=-0.0 and -NaN flip it.
    a, b = _mx(a), _mx(b)
    if not isinstance(b, mx.array):
        b = mx.array(b)
    dt = a.dtype if a.dtype in _SIGNED else mx.float32
    idt, mag, sgn = _SIGNED[dt]
    a = a.astype(dt)
    bs = b.astype(dt) if b.dtype in _SIGNED else b.astype(mx.float32).astype(dt)
    ai, bi = a.view(idt), bs.view(idt)
    out = mx.bitwise_or(mx.bitwise_and(ai, mx.array(mag, idt)),
                        mx.bitwise_and(bi, mx.array(sgn, idt)))
    return out.view(dt)

def _heaviside(a, values):
    # aten.heaviside(input, values): 0 for x<0, values for x==0, 1 for x>0.
    a, f = _opmath_f32(a)
    v = _opmath_f32(_mx(values))[1]
    out = mx.where(mx.greater(f, 0), mx.ones_like(f),
                   mx.where(f == 0, v, mx.zeros_like(f)))
    return out.astype(a.dtype)


def _frexp_f64(a, f):
    # Non-f32 fallback: float math stays exact (no f32 subnormal flush).
    ax = mx.abs(f)
    tiny = mx.logical_and(mx.less(ax, 1.1754943508222875e-38),
                          mx.greater(ax, 0))
    fs = mx.where(tiny, f * 33554432.0, f)          # 2^25
    e2 = mx.floor(mx.log2(mx.abs(fs))) + 1
    m = fs / mx.power(2.0, e2)
    e = e2 - mx.where(tiny, 25.0, 0.0)
    zero = f == 0
    return (mx.where(zero, f, m).astype(a.dtype),
            mx.where(zero, mx.zeros_like(e), e).astype(mx.int32))

def _ldexp(a, i):
    # aten.ldexp(x, exp): x * 2^exp.
    a, f = _opmath_f32(a)
    return (f * mx.power(2.0, _mx(i).astype(mx.float32))).astype(a.dtype)

def _nextafter(a, b):
    # aten.nextafter: the next representable value toward b, via the
    # sign-magnitude int view. Moving toward +inf increments the magnitude
    # of a nonnegative value and decrements a negative one (and mirror);
    # a zero seeds the smallest subnormal of b's sign; a==b keeps a.
    a, b = _mx(a), _mx(b)
    dt = a.dtype if a.dtype in _SIGNED else mx.float32
    a = a.astype(dt)
    bs = b.astype(dt)
    idt, mag, sgn = _SIGNED[dt]
    ai, bi = a.view(idt), bs.view(idt)
    magn = mx.bitwise_and(ai, mx.array(mag, idt))
    neg = mx.less(ai, 0)
    toward_up = mx.greater(bs, a)
    step = mx.where(toward_up,
                    mx.where(neg, -1, 1),
                    mx.where(neg, 1, -1))
    walked = mx.bitwise_or(mx.bitwise_and(ai, mx.array(sgn, idt)),
                           magn + step)
    seed = mx.where(mx.less(bi, 0), mx.array(sgn + 1, idt),
                    mx.array(1, idt))
    out = mx.where(magn == 0, seed, walked)
    nan = mx.logical_or(mx.isnan(a), mx.isnan(bs))
    out = mx.where(mx.logical_or(a == bs, nan), ai, out)
    return out.view(dt)

def _linalg_norm(a, ord=None, dim=None, keepdim=False, dtype=None):
    # aten.linalg_norm: mx.linalg.norm shares the vector/matrix
    # ord/axis/keepdims contract (ord=None + axis=None flattens, a
    # 2-axis dim is a matrix norm); dtype is an output cast.
    a = _mx(a)
    out = mx.linalg.norm(a, ord=ord, axis=dim, keepdims=keepdim)
    if dtype is not None:
        if dtype not in _MX_DT:
            return _raise("linalg_norm dtype")
        out = out.astype(_MX_DT[dtype])
    return out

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
    if dtype is not None:
        if dtype not in _MX_DT:
            return _raise("linalg_vector_norm dtype")
        out = out.astype(_MX_DT[dtype])
    return out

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

def _cdist(a, b, p=2.0, compute_mode=None):
    # aten.cdist(x1, x2, p, compute_mode): pairwise p-norm distances
    # between the rows of [.., N, D] and [.., M, D]. Broadcast-
    # difference covers every p; compute_mode only picks a numerics
    # strategy in aten, the values are unchanged.
    a, b = _mx(a), _mx(b)
    d = a[..., :, None, :] - b[..., None, :, :]
    fp = float(p)
    if fp == float("inf"):
        return mx.max(mx.abs(d), axis=-1)
    if fp == 0:
        return mx.sum((d != 0).astype(mx.int32), axis=-1).astype(a.dtype)
    return mx.power(mx.sum(mx.power(mx.abs(d), fp), axis=-1), 1.0 / fp)

def _pdist(a, p=2.0):
    # aten.pdist(self, p): condensed i<j pairwise distances of the N
    # row vectors. mx has no compress/nonzero, so the condense order is
    # built arithmetically: flat positions with jj>ii key below n*n and
    # sort first; the keys are unique so the order is exact.
    a = _mx(a)
    n = a.shape[-2]
    d = _cdist(a, a, p)
    flat = mx.arange(n * n)
    sel = flat % n > flat // n
    key = mx.logical_not(sel).astype(mx.int32) * (n * n) + flat
    m = n * (n - 1) // 2
    return mx.flatten(d)[mx.argsort(key)[:m].astype(mx.int32)]

def _repeat_interleave(*args, dim=None, output_size=None):
    # aten.repeat_interleave comes in three overloads: .Tensor (repeats
    # only — returns arange indices repeated), .self_int (scalar repeats)
    # and .self_Tensor (per-element repeats). The overloads share the
    # opname, so arg count picks the form; output_size is kwarg-only in
    # every schema. mx has no repeat_interleave, so the gather indices
    # are built arithmetically: out[j] = a[i] for the i whose inclusive
    # cumsum is first greater than j.
    if len(args) == 1:
        repeats = _mx(args[0]).reshape(-1)
        a, dim = mx.arange(repeats.shape[0]), 0
    else:
        a = _mx(args[0])
        repeats = args[1]
        if len(args) > 2:
            dim = args[2]
        if dim is None:
            a = a.reshape(-1)
            dim = 0
        elif dim < 0:
            dim += a.ndim
        if isinstance(repeats, int):
            repeats = mx.full((a.shape[dim],), repeats, dtype=mx.int32)
        else:
            repeats = _mx(repeats).reshape(-1)
    total = int(output_size) if output_size is not None else int(mx.sum(repeats))
    cums = mx.cumsum(repeats)
    idx = mx.sum(mx.arange(total)[None, :] >= cums[:, None], axis=0)
    return mx.take(a, idx.astype(mx.int32), axis=dim)

def _roll(a, shifts, dims=None):
    # aten.roll spells the flatten form dims=[] (its schema default);
    # torch.roll spells it dims=None. mx.roll flattens on axis=None, so
    # both collapse to that; list/shift pairs go through as tuples.
    if dims is None or (isinstance(dims, (list, tuple)) and len(dims) == 0):
        dims = None
    if isinstance(shifts, (list, tuple)) and len(shifts) == 1:
        shifts = shifts[0]
    if isinstance(dims, (list, tuple)) and len(dims) == 1:
        dims = dims[0]
    return mx.roll(_mx(a), shifts, axis=dims)
def _flip(a, dims):
    """aten.flip(self, int[] dims): reverse along each listed dim. A
    negative-step slice is the same view torch returns (PT-Q11)."""
    m = _mx(a)
    for d in dims:
        m = _slice(m, int(d) % m.ndim, None, None, -1)
    return m

def _rot90(a, k=1, dims=(0, 1)):
    """aten.rot90(self, int k=1, int[] dims=[0,1]): k quarter-turns in the
    dims plane — the ATen decompositions flip(dims[1])+transpose / flip
    both / flip(dims[0])+transpose (PT-Q11)."""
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
def _isin(elements, test_elements, assume_unique=False, invert=False):
    """aten.isin(elements, test_elements, *, assume_unique, invert): membership
    by broadcast compare — elements[..., None] vs the flattened test set,
    any() over the last axis. assume_unique is a perf hint only; membership
    is the same set either way. bool out, same shape as elements."""
    e = _mx(elements)
    if not isinstance(e, mx.array):  # the Scalar_Tensor overload's scalar
        e = mx.array(e)
    hit = mx.any(mx.equal(mx.expand_dims(e, -1),
                          mx.flatten(mx.array(_mx(test_elements)))), axis=-1)
    return mx.logical_not(hit) if invert else hit

def _is_float_dtype(dt):
    return dt in (mx.float16, mx.bfloat16, mx.float32, mx.float64)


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
    """torch.fft.fftshift rolls each listed dim by +n//2, ifftshift by
    -(n//2); the pair composes back to the input at every length, even
    and odd. dim=None rolls every dim, like torch."""
    dims = range(a.ndim) if dim is None else [d % a.ndim for d in (dim if isinstance(dim, (list, tuple)) else [dim])]
    for d in dims:
        a = mx.roll(a, direction * (a.shape[d] // 2), axis=d)
    return a


def _lu_perm_rows(b, piv, inverse=False):
    # torch LU pivots are 1-based and applied in order: row i swaps with
    # piv[i]-1. Composing the swaps into one row-gather permutation; the
    # composed gather applies P^T, so solving for P z needs the inverse.
    piv_np = np.array(piv)
    n = b.shape[-2]
    k = piv_np.shape[-1]
    perm = np.broadcast_to(np.arange(n), piv_np.shape[:-1] + (n,)).reshape(-1, n).copy()
    for r, rp in enumerate(piv_np.reshape(-1, k)):
        for i in range(k):
            j = int(rp[i]) - 1
            perm[r, i], perm[r, j] = perm[r, j], perm[r, i]
    if inverse:
        inv = np.empty_like(perm)
        np.put_along_axis(inv, perm,
                          np.broadcast_to(np.arange(n), perm.shape), axis=-1)
        perm = inv
    perm = perm.reshape(piv_np.shape[:-1] + (n,))
    idx = mx.broadcast_to(mx.array(perm).astype(mx.int32)[..., None], perm.shape + (b.shape[-1],))
    return mx.take_along_axis(b, idx, axis=-2)


def _lu_solve_ex(lu, pivots, b, left=True, adjoint=False):
    # aten.linalg_lu_solve: A = P L U. left solves A X = B (or A^H X = B
    # with adjoint); left=False solves X A = B (or X A^H = B).
    lu, b, piv = _mx(lu), _mx(b), _mx(pivots)
    L = mx.tril(lu, -1) + mx.eye(lu.shape[-1], dtype=lu.dtype)
    U = mx.triu(lu)
    cj = mx.conj if mx.issubdtype(lu.dtype, mx.complexfloating) else (lambda v: v)
    if left and not adjoint:
        return mx.linalg.solve_triangular(
            U, mx.linalg.solve_triangular(L, _lu_perm_rows(b, piv), upper=False),
            upper=True)
    if left and adjoint:
        uh = mx.swapaxes(cj(U), -1, -2)   # lower
        lh = mx.swapaxes(cj(L), -1, -2)   # upper
        return _lu_perm_rows(
            mx.linalg.solve_triangular(
                lh, mx.linalg.solve_triangular(uh, b, upper=False),
                upper=True), piv, inverse=True)
    if not left and not adjoint:
        # X A = B -> A^T X^T = B^T and A^T = U^T L^T P^T
        ut = mx.swapaxes(U, -1, -2)
        lt = mx.swapaxes(L, -1, -2)
        y = _lu_perm_rows(
            mx.linalg.solve_triangular(
                lt, mx.linalg.solve_triangular(ut, mx.swapaxes(b, -1, -2),
                                               upper=False),
                upper=True), piv, inverse=True)
        return mx.swapaxes(y, -1, -2)
    # X A^H = B -> A X^H = B^H: normal LU solve, conjugate-transpose back
    pb = _lu_perm_rows(mx.swapaxes(cj(b), -1, -2), piv)
    y = mx.linalg.solve_triangular(
        U, mx.linalg.solve_triangular(L, pb, upper=False), upper=True)
    return mx.swapaxes(cj(y), -1, -2)


def _polar(a):
    # aten.linalg_polar requires m >= n: A = U H with thin-SVD
    # U = Us Vh, H = V S V^H.
    a = _mx(a)
    if a.shape[-2] < a.shape[-1]:
        return _raise("linalg_polar needs m >= n")
    u, s, vh = mx.linalg.svd(a)
    u = u[..., : vh.shape[-2]]          # mx returns the full U; polar needs thin
    return u @ vh, mx.swapaxes(vh, -1, -2) @ (s[..., None] * vh)


def _matrix_sqrth(a):
    # aten.linalg_matrix_sqrth reads the lower triangle only (LAPACK
    # convention): eigh -> Q sqrt(w) Q^H. Negative eigenvalues give nan
    # through mx.sqrt, matching torch.
    a = _mx(a)
    w, q = mx.linalg.eigh(a)
    cj = mx.conj if mx.issubdtype(a.dtype, mx.complexfloating) else (lambda v: v)
    return (q * mx.sqrt(w)[..., None, :]) @ mx.swapaxes(cj(q), -1, -2)

def _hfft_norm_scale(s, norm):
    prod = math.prod(s) if s else 1
    return {"forward": 1.0 / prod, "ortho": prod ** -0.5}.get(norm or "backward", 1.0)


def _hfftn(a, s=None, dim=None, norm=None):
    # hfft over the axes in dim: irfft of conj(input), unnormalized raw
    # sum, then the aten norm scale over the product of output sizes.
    a = _mx(a)
    if dim is None:
        dim = tuple(range(a.ndim)) if s is None else tuple(range(a.ndim - len(s), a.ndim))
    dim = tuple(d % a.ndim for d in dim)
    if s is None:
        # only the last transformed dim carries the half spectrum
        s = tuple(a.shape[d] for d in dim[:-1]) + (2 * (a.shape[dim[-1]] - 1),)
    s = tuple(int(v) for v in s)
    return mx.fft.irfftn(mx.conj(a), s=s, axes=dim, norm="forward") * _hfft_norm_scale(s, norm)


def _ihfftn(a, s=None, dim=None, norm=None):
    # ihfft: conj of the raw-sum rfft of conj(input); backward norm
    # divides by the product of the (full) fft sizes.
    a = _mx(a)
    if dim is None:
        dim = tuple(range(a.ndim)) if s is None else tuple(range(a.ndim - len(s), a.ndim))
    dim = tuple(d % a.ndim for d in dim)
    if s is None:
        s = tuple(a.shape[d] for d in dim)
    s = tuple(int(v) for v in s)
    raw = mx.conj(mx.fft.rfftn(mx.conj(a), s=s, axes=dim, norm="backward"))
    fac = {"backward": 1.0 / math.prod(s), "ortho": math.prod(s) ** -0.5}.get(norm or "backward", 1.0)
    return raw * fac


def _istft(a, n_fft, hop_length=None, win_length=None, window=None,
           center=True, normalized=False, onesided=None, length=None,
           return_complex=False):
    out = mx.fft.istft(_mx(a), n_fft=int(n_fft), hop_length=hop_length,
                       win_length=win_length,
                       window=None if window is None else _mx(window),
                       center=center,
                       norm="ortho" if normalized else "backward",
                       onesided=onesided, length=length)
    return out if return_complex else mx.real(out)
def _poly(t, cs):
    # Horner over a python coefficient list (ascending powers).
    out = mx.zeros_like(t) + cs[-1]
    for c in reversed(cs[:-1]):
        out = out * t + c
    return out


def _harmonic(k):
    # H_k partial sum as a python float (small k in series loops).
    return sum(1.0 / j for j in range(1, k + 1))


def _bessel_series(x, nu, nterms=32):
    # J_nu(x) power series, converges fast for |x| <= ~12 in fp32.
    t = -(x * x) / 4.0
    term = (x / 2.0) ** nu / math.gamma(nu + 1)
    out = term
    for k in range(1, nterms):
        term = term * t / (k * (k + nu))
        out = out + term
    return out


def _y_series(x, nu, nterms=32):
    # Y_nu for small x: (2/pi)(ln(x/2)+gamma) J_nu - (1/pi) Sigma_k ...
    j = _bessel_series(x, nu, nterms)
    l = mx.log(x / 2) + 0.5772156649015329
    if nu == 0:
        s = mx.zeros_like(x)
        t = -(x * x) / 4.0
        term = mx.ones_like(x)
        for k in range(1, nterms):
            term = term * t / (k * k)
            s = s - term * _harmonic(k)
        return (2 / math.pi) * (l * j + s)
    return _raise('y series order')


def _bessel_j_asym(x, nu):
    # |x| > 8: J_nu ~ sqrt(2/pi x) [P cos chi - Q sin chi],
    # chi = x - (nu/2 + 1/4) pi.
    chi = x - (nu / 2 + 0.25) * math.pi
    mu = 4 * nu * nu
    t2 = 1.0 / (x * x)
    p = 1 - (mu - 1) * (mu - 9) / (2 * (8 * x) ** 2) \
        + (mu - 1) * (mu - 9) * (mu - 17) * (mu - 25) / (24 * (8 * x) ** 4) \
        - (mu - 1) * (mu - 9) * (mu - 17) * (mu - 25) * (mu - 33) \
        * (mu - 41) / (720 * (8 * x) ** 6)
    q = (mu - 1) / (8 * x) \
        - (mu - 1) * (mu - 9) * (mu - 17) / (6 * (8 * x) ** 3) \
        + (mu - 1) * (mu - 9) * (mu - 17) * (mu - 25) * (mu - 33) \
        / (120 * (8 * x) ** 5) \
        - (mu - 1) * (mu - 9) * (mu - 17) * (mu - 25) * (mu - 33) \
        * (mu - 41) * (mu - 49) / (5040 * (8 * x) ** 7)
    return mx.sqrt(2 / (math.pi * x)) * (p * mx.cos(chi) - q * mx.sin(chi))


def _bessel_y_asym(x, nu):
    chi = x - (nu / 2 + 0.25) * math.pi
    mu = 4 * nu * nu
    p = 1 - (mu - 1) * (mu - 9) / (2 * (8 * x) ** 2) \
        + (mu - 1) * (mu - 9) * (mu - 17) * (mu - 25) / (24 * (8 * x) ** 4) \
        - (mu - 1) * (mu - 9) * (mu - 17) * (mu - 25) * (mu - 33) \
        * (mu - 41) / (720 * (8 * x) ** 6)
    q = (mu - 1) / (8 * x) \
        - (mu - 1) * (mu - 9) * (mu - 17) / (6 * (8 * x) ** 3) \
        + (mu - 1) * (mu - 9) * (mu - 17) * (mu - 25) * (mu - 33) \
        / (120 * (8 * x) ** 5) \
        - (mu - 1) * (mu - 9) * (mu - 17) * (mu - 25) * (mu - 33) \
        * (mu - 41) * (mu - 49) / (5040 * (8 * x) ** 7)
    return mx.sqrt(2 / (math.pi * x)) * (p * mx.sin(chi) + q * mx.cos(chi))


def _bessel_j0(a):
    d = _mx(a).dtype
    x = mx.abs(_mx(a).astype(mx.float32))
    return mx.where(x <= 8, _bessel_series(x, 0), _bessel_j_asym(x, 0)).astype(d)


def _bessel_j1(a):
    d = _mx(a).dtype
    f = _mx(a).astype(mx.float32)
    x = mx.abs(f)
    v = mx.where(x <= 9, _bessel_series(f, 1),
                 mx.sign(f) * _bessel_j_asym(x, 1))
    return v.astype(d)


def _bessel_y0(a):
    d = _mx(a).dtype
    x = _mx(a).astype(mx.float32)
    lo = _y_series(x, 0)
    hi = _bessel_y_asym(x, 0)
    out = mx.where(x <= 8, lo, hi)
    return mx.where(x == 0, mx.full_like(out, float("-inf")),
                    mx.where(x > 0, out, mx.full_like(out, float("nan")))).astype(d)


def _bessel_y1(a):
    d = _mx(a).dtype
    x = _mx(a).astype(mx.float32)
    j1 = _bessel_series(x, 1)
    gam = 0.5772156649015329
    s = mx.zeros_like(x)
    t = -(x * x) / 4.0
    term = x / 2.0  # (x/2)^{2k+1}/(k!(k+1)!) at k=0
    for k in range(32):
        psi = _harmonic(k) + _harmonic(k + 1) - 2 * gam
        s = s + psi * term
        term = term * t / ((k + 1) * (k + 2))
    lo = -2 / (math.pi * x) + (2 / math.pi) * mx.log(x / 2) * j1 \
        - s / math.pi
    hi = _bessel_y_asym(x, 1)
    out = mx.where(x <= 9, lo, hi)
    return mx.where(x == 0, mx.full_like(out, float("-inf")),
                    mx.where(x > 0, out, mx.full_like(out, float("nan")))).astype(d)


def _erfcx_cf(x, nterms=40):
    # Laplace continued fraction for erfcx(x), valid x > ~1:
    # erfcx(x) = (1/sqrt(pi)) / (x + (1/2)/(x + (2/2)/(x + ...)))
    tiny = 1e-30
    f = mx.full_like(x, tiny)
    for k in reversed(range(1, nterms)):
        f = (k / 2.0) / (x + f)
    return (1 / math.sqrt(math.pi)) / (x + f)


def _erfcx(a):
    d = _mx(a).dtype
    x = _mx(a).astype(mx.float32)
    lo = mx.exp(x * x) * (1 - mx.erf(x))
    hi = _erfcx_cf(x)
    return mx.where(x <= 2, lo, hi).astype(d)


def _log_ndtr(a):
    # log Phi(x): direct where erfc is safe; for deep-left tail use
    # -x^2/2 - ln 2 + ln erfcx(-x/sqrt(2)) via the continued fraction.
    d = _mx(a).dtype
    x = _mx(a).astype(mx.float32)
    z = -x / math.sqrt(2)
    direct = mx.log(0.5 * (1 - mx.erf(z)))
    tail = -x * x / 2 - math.log(2.0) + mx.log(_erfcx_cf(z))
    return mx.where(x > -2, direct, tail).astype(d)


_NDTRI_A = [3.3871328727963665e0, 1.3314166399178851e2, 1.9715909503065513e3,
            1.3731693765509460e4, 4.5921953931549872e4, 6.7265770927008707e4,
            3.3430575583588121e4, 2.5090809287301227e3]
_NDTRI_B = [1.0, 4.2313310701600231e1, 6.8718700749205792e2,
            5.3941960214247517e3, 2.1213794301586597e4, 3.9307895800092710e4,
            2.8729085735721943e4, 5.2264952788528546e3]
_NDTRI_C = [1.4234371107496835e0, 4.6303378461565460e0, 5.7694972214606914e0,
            3.6478483247632045e0, 1.2704582524523684e0, 2.4178072517745061e-1,
            2.2723844989269185e-2, 7.7454501427834141e-4]
_NDTRI_D = [1.0, 2.0531916266377588e0, 1.6763848301838038e0,
            6.8976733498510001e-1, 1.4810397642748007e-1, 1.5198666563616457e-2,
            5.4759380849953449e-4, 1.0507500716444168e-9]
_NDTRI_E = [6.6579046435011038e0, 5.4637849111641144e1, 1.7848715393856860e2,
            2.9656057182850489e2, 2.6532189526576123e2, 1.2426609473880784e2,
            2.7115555687434876e1, 2.0103343992922881e0]
_NDTRI_F = [1.0, 5.9983220655588796e0, 1.3692988092273580e1, 1.4875361290850615e1,
            7.8686913114561326e0, 1.8463183175100548e0, 1.4215117583164459e-1,
            2.0442631033899398e-15]


def _ndtri(a):
    # Wichura AS241 inverse-normal CDF: central rational + two tail
    # rationals in r = sqrt(-ln(p_edge)).
    d = _mx(a).dtype
    p = _mx(a).astype(mx.float32)
    q = p - 0.5
    r1 = 0.180625 - q * q
    mid = q * _poly(r1, _NDTRI_A) / _poly(r1, _NDTRI_B)
    r = mx.sqrt(-mx.log(mx.minimum(p, 1 - p)))
    lo = _poly(r - 1.6, _NDTRI_C) / _poly(r - 1.6, _NDTRI_D)
    hi = _poly(r - 5.0, _NDTRI_E) / _poly(r - 5.0, _NDTRI_F)
    sgn = mx.where(q < 0, -1.0, 1.0)
    tail = sgn * mx.where(r <= 5, lo, hi)
    out = mx.where(mx.abs(q) <= 0.425, mid, tail)
    out = mx.where(p == 0, mx.full_like(out, float("-inf")),
                   mx.where(p == 1, mx.full_like(out, float("inf")), out))
    return out.astype(d)
_I0_LO = [1.0, 3.5156229, 3.0899424, 1.2067492, 0.2659732, 0.0360768,
          0.0045813]
_I0_HI = [0.39894228, 0.01328592, 0.00225319, -0.00157565, 0.00916281,
          -0.02057706, 0.02635537, -0.01647633, 0.00392377]
_I1_LO = [0.5, 0.87890594, 0.51498869, 0.15084934, 0.02658733,
          0.00301532, 0.00032411]
_I1_HI = [0.39894228, -0.03988024, -0.00362018, 0.00163801, -0.01031555,
          0.02282967, -0.02895312, 0.01787654, -0.00420059]
_K0_LO = [-0.57721566, 0.42278420, 0.23069756, 0.03488590, 0.00262698,
          0.00010750, 0.00000740]
_K0_HI = [1.25331414, -0.07832358, 0.02189568, -0.01062446, 0.00587872,
          -0.00251540, 0.00053208]
_K1_LO = [1.0, 0.15443144, -0.67278579, -0.18156897, -0.01919402,
          -0.00110404, -0.00004686]
_K1_HI = [1.25331414, 0.23498619, -0.03655620, 0.01504268, -0.00780353,
          0.00325614, -0.00068245]


def _i0(a):
    # Cephes i0: |x|<3.75 even polynomial in (x/3.75)^2; else the
    # e^|x|/sqrt|x| asymptotic in 3.75/|x|.
    x = mx.abs(_mx(a).astype(mx.float32))
    lo = _poly((x / 3.75) ** 2, _I0_LO)
    hi = mx.exp(x) * _poly(3.75 / x, _I0_HI) / mx.sqrt(x)
    return mx.where(x < 3.75, lo, hi).astype(_mx(a).dtype)


def _i1(a):
    # Cephes i1: odd function — |x|<3.75 x*poly((x/3.75)^2); else
    # sign(x)*e^|x|/sqrt|x| poly(3.75/|x|).
    d = _mx(a).dtype
    x = mx.abs(_mx(a).astype(mx.float32))
    sgn = mx.sign(_mx(a).astype(mx.float32))
    lo = _mx(a).astype(mx.float32) * _poly((x / 3.75) ** 2, _I1_LO)
    hi = sgn * mx.exp(x) * _poly(3.75 / x, _I1_HI) / mx.sqrt(x)
    return mx.where(x < 3.75, lo, hi).astype(d)


def _i0e(a):
    # exponentially-scaled i0 — compute the asymptotic directly so large
    # |x| never overflows exp.
    d = _mx(a).dtype
    x = mx.abs(_mx(a).astype(mx.float32))
    lo = _poly((x / 3.75) ** 2, _I0_LO) * mx.exp(-x)
    hi = _poly(3.75 / x, _I0_HI) / mx.sqrt(x)
    return mx.where(x < 3.75, lo, hi).astype(d)


def _i1e(a):
    d = _mx(a).dtype
    f = _mx(a).astype(mx.float32)
    x = mx.abs(f)
    lo = f * _poly((x / 3.75) ** 2, _I1_LO) * mx.exp(-x)
    hi = mx.sign(f) * _poly(3.75 / x, _I1_HI) / mx.sqrt(x)
    return mx.where(x < 3.75, lo, hi).astype(d)


def _k0(a):
    # Cephes k0: x<=2 -ln(x/2)*i0 + poly(x^2/4); else e^-x/sqrt(x) poly.
    d = _mx(a).dtype
    x = _mx(a).astype(mx.float32)
    lo = -mx.log(x / 2) * _i0(x) + _poly(x * x / 4, _K0_LO)
    hi = mx.exp(-x) * _poly(2 / x, _K0_HI) / mx.sqrt(x)
    out = mx.where(x <= 2, lo, hi)
    return mx.where(x == 0, mx.full_like(out, float("inf")),
                    mx.where(x > 0, out, mx.full_like(out, float("nan")))).astype(d)


def _k1(a):
    d = _mx(a).dtype
    x = _mx(a).astype(mx.float32)
    lo = mx.log(x / 2) * _i1(x) + _poly(x * x / 4, _K1_LO) / x
    hi = mx.exp(-x) * _poly(2 / x, _K1_HI) / mx.sqrt(x)
    out = mx.where(x <= 2, lo, hi)
    return mx.where(x == 0, mx.full_like(out, float("inf")),
                    mx.where(x > 0, out, mx.full_like(out, float("nan")))).astype(d)


def _sk0(a):
    # e^x * k0 in stable form: asymptotic branch has no exp at all.
    d = _mx(a).dtype
    x = _mx(a).astype(mx.float32)
    lo = mx.exp(x) * (-mx.log(x / 2) * _i0(x) + _poly(x * x / 4, _K0_LO))
    hi = _poly(2 / x, _K0_HI) / mx.sqrt(x)
    out = mx.where(x <= 2, lo, hi)
    return mx.where(x == 0, mx.full_like(out, float("inf")),
                    mx.where(x > 0, out, mx.full_like(out, float("nan")))).astype(d)


def _sk1(a):
    d = _mx(a).dtype
    x = _mx(a).astype(mx.float32)
    lo = mx.exp(x) * (mx.log(x / 2) * _i1(x) + _poly(x * x / 4, _K1_LO) / x)
    hi = _poly(2 / x, _K1_HI) / mx.sqrt(x)
    out = mx.where(x <= 2, lo, hi)
    return mx.where(x == 0, mx.full_like(out, float("inf")),
                    mx.where(x > 0, out, mx.full_like(out, float("nan")))).astype(d)


def _gs_pad_idx(i, n, mode, ac):
    # integer index -> (mapped index, keep) under padding mode:
    # zeros (0): out-of-range corners contribute nothing; border (1): clamp;
    # reflection (2): mirror — align_corners reflects about the end pixel
    # centers (triangle on [0,n-1]); non-ac reflects about the outer pixel
    # edges, so index -1 -> 0 and index n -> n-1 (period 2n).
    if mode == 0:
        return i, (i >= 0) & (i < n)
    if mode == 1:
        return mx.clip(i, 0, n - 1), mx.ones(i.shape, dtype=mx.bool_)
    if n <= 1:
        return mx.zeros_like(i), mx.ones(i.shape, dtype=mx.bool_)
    if ac:
        p = 2 * (n - 1)
        r = mx.abs(mx.remainder(i + n - 1, p) - (n - 1))
    else:
        m = mx.remainder(i, 2 * n)
        r = mx.where(m < n, m, 2 * n - 1 - m)
    return r.astype(mx.int32), mx.ones(i.shape, dtype=mx.bool_)

def _grid_sampler_nd_backward(gout, x, grid, interp, pad, ac, out_mask):
    # aten.grid_sampler_{2d,3d}_backward: bilinear (0) and nearest (1).
    # Grid coords are normalized [-1,1]; the last grid component indexes x.
    if interp not in (0, 1):
        return _raise("grid_sampler backward: bicubic")
    g, xx, gr = _mx(gout).astype(mx.float32), _mx(x).astype(mx.float32), _mx(grid)
    nd = gr.shape[-1]
    sp = xx.shape[2:]                                # (H,W) or (D,H,W)
    out_shape = gr.shape[1:-1]
    nch, hwo = xx.shape[:2], int(np.prod(out_shape))
    # per axis a: normalized coord, then pixel coord
    cs = []
    for a in range(nd):
        c = _mx(gr)[..., a].astype(mx.float32)
        n = sp[nd - 1 - a]
        cs.append((c + 1) * (n - 1) / 2 if ac else ((c + 1) * n - 1) / 2)
    g_flat = mx.reshape(g, (nch[0], nch[1], hwo))
    ggi = mx.reshape(mx.zeros_like(xx), (-1,))
    hw = int(np.prod(sp))
    bc = (mx.arange(nch[0], dtype=mx.int32)[:, None] * nch[1]
          + mx.arange(nch[1], dtype=mx.int32)[None, :])[:, :, None]
    ch_off = bc * hw
    gg = mx.zeros_like(gr)
    if interp == 1:
        lins, keeps = [], []
        for a in range(nd):
            r = mx.floor(cs[a] + 0.5).astype(mx.int32)
            m, k = _gs_pad_idx(r, sp[nd - 1 - a], pad, ac)
            lins.append(m)
            keeps.append(k)
        keep = keeps[0]
        for k_ in keeps[1:]:
            keep = mx.logical_and(keep, k_)
        lin = lins[nd - 1]
        for d in range(1, nd):
            lin = lin * sp[d] + lins[nd - 1 - d]
        idx = (mx.reshape(lin, (nch[0], hwo))[:, None, :] + ch_off).reshape(-1)
        src = mx.where(mx.reshape(keep, (nch[0], 1, hwo)), g_flat, 0.0).reshape(-1)
        gi = ggi.at[idx].add(src)
    else:
        fs = [mx.floor(c) for c in cs]
        ds = [c - f for c, f in zip(cs, fs)]
        cv = []
        for corner in range(2 ** nd):
            lins, keeps, ws = [], [], []
            for a in range(nd):
                hi = (corner >> (nd - 1 - a)) & 1
                m, k = _gs_pad_idx((fs[a] + hi).astype(mx.int32), sp[nd - 1 - a], pad, ac)
                lins.append(m)
                keeps.append(k)
                ws.append(ds[a] if hi else 1 - ds[a])
            keep = keeps[0]
            for k_ in keeps[1:]:
                keep = mx.logical_and(keep, k_)
            lin = lins[nd - 1]
            for d in range(1, nd):
                lin = lin * sp[d] + lins[nd - 1 - d]
            wprod = ws[0]
            for w_ in ws[1:]:
                wprod = wprod * w_
            idx2 = mx.reshape(lin, (nch[0], hwo))[:, None, :] + ch_off
            src = mx.where(mx.reshape(keep, (nch[0], 1, hwo)), g_flat * mx.reshape(wprod, (nch[0], 1, hwo)), 0.0).reshape(-1)
            ggi = ggi.at[idx2.reshape(-1)].add(src)
            # corner value (zero where out of bounds) for the grid grad
            v = mx.take_along_axis(
                mx.reshape(xx, (nch[0] * nch[1], -1)),
                mx.broadcast_to(mx.reshape(lin, (nch[0], 1, hwo)),
                                (nch[0], nch[1], hwo)).reshape(-1, hwo),
                axis=-1)
            v = mx.where(mx.broadcast_to(mx.reshape(keep, (nch[0], 1, hwo)),
                                       (nch[0], nch[1], hwo)).reshape(-1, hwo),
                         v, 0.0)
            cv.append((v, keep))
        dg = []
        for a in range(nd):
            tot = mx.zeros((nch[0] * nch[1], hwo), dtype=mx.float32)
            for corner in range(2 ** nd):
                sign = 1.0 if (corner >> (nd - 1 - a)) & 1 else -1.0
                wprod = mx.ones(out_shape, dtype=mx.float32)
                for b_ in range(nd):
                    if b_ == a:
                        continue
                    hi2 = (corner >> (nd - 1 - b_)) & 1
                    wprod = wprod * (ds[b_] if hi2 else 1 - ds[b_])
                v, keep = cv[corner]
                tot = tot + sign * v * mx.broadcast_to(
                    mx.reshape(wprod, (nch[0], 1, hwo)),
                    (nch[0], nch[1], hwo)).reshape(-1, hwo)
            n = sp[nd - 1 - a]
            scale = (n - 1) / 2 if ac else n / 2
            dg.append(mx.reshape(
                mx.sum(mx.reshape(tot * mx.reshape(g_flat, (-1, hwo)),
                                  (nch[0], nch[1], hwo)), axis=1) * scale,
                (nch[0],) + tuple(out_shape)))
        gi = ggi
        gg = mx.stack([dg[a] for a in range(nd)], axis=-1)
    gi = mx.reshape(gi, xx.shape).astype(_mx(x).dtype)
    gg = gg.astype(_mx(grid).dtype)
    mask = list(out_mask) if out_mask is not None else [True, True]
    return (gi if mask[0] else None, gg if mask[1] else None)

def _grid_sampler_2d_backward(gout, x, grid, interp, pad, ac, out_mask):
    return _grid_sampler_nd_backward(gout, x, grid, interp, pad, ac, out_mask)

def _grid_sampler_3d_backward(gout, x, grid, interp, pad, ac, out_mask):
    return _grid_sampler_nd_backward(gout, x, grid, interp, pad, ac, out_mask)
def _ldl_core(a):
    # unpivoted LDL: returns (L strict-lower columns stacked, d vector).
    # Sequential over n (small dense SPD workloads); vectorized over batch.
    x = _mx(a).astype(mx.float32)
    if x.ndim < 2 or x.shape[-1] != x.shape[-2]:
        return _raise("linalg_ldl: non-square")
    n = x.shape[-1]
    cols, ds = [], []
    for j in range(n):
        d = x[..., j, j]
        for k in range(j):
            d = d - cols[k][..., j] * cols[k][..., j] * ds[k]
        ds.append(d)
        tail = x[..., j + 1:, j]
        for k in range(j):
            tail = tail - cols[k][..., j + 1:] * cols[k][..., j, None] * ds[k][..., None]
        safe = mx.where(d == 0, mx.ones_like(d), d)
        col = mx.concatenate(
            [mx.zeros((*x.shape[:-2], j + 1), dtype=x.dtype),
             tail / safe[..., None]], axis=-1)
        cols.append(col)
    return mx.stack(cols, axis=-1), mx.stack(ds, axis=-1)

def _ger(a, vec2):
    a, v = _mx(a), _mx(vec2)
    return a.reshape((-1, 1)) * v.reshape((1, -1))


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
def _frexp(a):
    # aten.frexp -> (mantissa in [0.5,1), exponent). Bit-level on float32:
    # e = biased_exp - 126, mantissa bits grafted onto exponent 126.
    # Subnormals normalize in the integer domain: a float multiply of the
    # subnormal input flushes to zero, so the top set bit p of the mantissa
    # field comes from an exact float32 cast (mant < 2^23) instead.
    a, f = _opmath_f32(a)
    if f.dtype != mx.float32:
        return _frexp_f64(a, f)
    u = f.view(mx.uint32)
    sign = u // 2147483648
    ebits = (u // 8388608) % 256
    mant = u % 8388608
    sub = (ebits == 0) & (mant != 0)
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
    m = mx.where(keep, mb.view(mx.float32), f)
    return m.astype(a.dtype), mx.where(keep, e, 0).astype(mx.int32)


def _erfc(a):
    return 1.0 - mx.erf(_mx(a))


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


def _ldl_factor(a, hermitian=False):
    L, d = _ldl_core(a)
    n = a.shape[-1]
    LD = mx.tril(L, -1) + mx.eye(n, dtype=L.dtype) * d[..., None, :]
    piv = mx.broadcast_to(
        mx.arange(1, n + 1, dtype=mx.int32), (*a.shape[:-2], n))
    return LD, piv

def _ldl_factor_ex(a, hermitian=False, check_errors=False):
    L, d = _ldl_core(a)
    n = a.shape[-1]
    LD = mx.tril(L, -1) + mx.eye(n, dtype=L.dtype) * d[..., None, :]
    piv = mx.broadcast_to(
        mx.arange(1, n + 1, dtype=mx.int32), (*a.shape[:-2], n))
    # info = first zero pivot position (1-based), like LAPACK.
    zer = (d == 0)
    info = (mx.any(zer, axis=-1).astype(mx.int32)
            * (mx.argmax(zer.astype(mx.int32), axis=-1) + 1)).astype(mx.int32)
    if check_errors and bool(np.array(mx.any(info != 0))):
        return _raise("linalg_ldl_factor_ex: singular")
    return LD, piv, info

def _ldl_solve(LD, pivots, B, hermitian=False):
    # pivots are the identity permutation for the unpivoted factorization.
    ld = _mx(LD).astype(mx.float32)
    n = ld.shape[-1]
    L = mx.tril(ld, -1) + mx.eye(n, dtype=ld.dtype)
    d = mx.diagonal(ld, axis1=-2, axis2=-1)
    y = mx.linalg.solve_triangular(L, _mx(B).astype(mx.float32))
    z = y / d[..., None]
    return mx.linalg.solve_triangular(
        mx.swapaxes(L, -1, -2), z, upper=True).astype(_mx(B).dtype)

def _up_sizes(input_shape, output_size, scale_factors, k):
    sp = list(input_shape[-k:])
    if output_size is not None:
        out = [int(v) for v in output_size]
    else:
        sf = list(scale_factors)
        out = [int(sp[i] * sf[i]) for i in range(k)]
    return sp, out

def _src_coord(ins, outs, align_corners):
    j = mx.arange(outs, dtype=mx.float32)
    if align_corners and outs > 1:
        return j * ((ins - 1) / (outs - 1))
    return (j + 0.5) * (ins / outs) - 0.5

def _orthopoly(x, n, kind):
    # orthogonal polynomial eval via three-term recurrence; n broadcasts
    # against x and may differ elementwise — run to max(n) and select.
    x = _mx(x).astype(mx.float32)
    ni = _mx(n).astype(mx.int32)
    if ni.size == 1:
        ni = mx.broadcast_to(ni, x.shape)
    else:
        x, ni = mx.broadcast_arrays(x, ni)
    maxn = int(np.array(mx.max(ni)))
    if kind == "chebu":
        pm1, p0 = mx.ones_like(x), 2 * x
        rec = lambda k, b, a: 2 * x * b - a
    elif kind == "chebv":
        pm1, p0 = mx.ones_like(x), 2 * x - 1
        rec = lambda k, b, a: 2 * x * b - a
    elif kind == "chebw":
        pm1, p0 = mx.ones_like(x), 2 * x + 1
        rec = lambda k, b, a: 2 * x * b - a
    elif kind == "hermite_he":
        pm1, p0 = mx.ones_like(x), x
        rec = lambda k, b, a: x * b - (k - 1) * a
    else:
        return _raise("orthopoly kind")
    out = mx.where(ni == 0, pm1, p0)
    for k in range(2, maxn + 1):
        pm1, p0 = p0, rec(k, p0, pm1)
        out = mx.where(ni == k, p0, out)
    return out


def _logit(a, eps=None):
    # aten.logit(input, eps=None): log(x/(1-x)); an eps argument clamps
    # into [eps, 1-eps] first, with the bounds quantized into the input
    # dtype (bf16 1-eps rounds back to 1.0, so x==1 stays NaN/inf like
    # aten). Outside [0,1] unclamped aten gives NaN; log of a
    # nonpositive ratio does the same here.
    a, f = _opmath_f32(a)
    if eps is not None:
        lo = float(mx.array(float(eps)).astype(a.dtype).astype(mx.float32))
        hi = float(mx.array(1.0 - float(eps)).astype(a.dtype)
                   .astype(mx.float32))
        f = mx.clip(f, lo, hi)
    return mx.log(f / (1.0 - f)).astype(a.dtype)


_LANCZOS_G = 7
_LANCZOS_C = [0.99999999999980993, 676.5203681218851, -1259.1392167224028,
              771.32342877765313, -176.61502916214059, 12.507343278686905,
              -0.13857109526572012, 9.9843695780195716e-6,
              1.5056327351493116e-7]


def _gammaln(a):
    # Lanczos g=7; reflection for x < 0.5.
    d = _mx(a).dtype
    x = _mx(a).astype(mx.float32)
    z = mx.where(x < 0.5, 1 - x, x)
    t = z - 1
    s = mx.full_like(t, _LANCZOS_C[0])
    for i, c in enumerate(_LANCZOS_C[1:], 1):
        s = s + c / (t + i)
    tt = t + _LANCZOS_G + 0.5
    lg = 0.5 * math.log(2 * math.pi) + (t + 0.5) * mx.log(tt) - tt + mx.log(s)
    return mx.where(x < 0.5,
                    math.log(math.pi) - mx.log(mx.sin(math.pi * x)) - lg,
                    lg).astype(d)

def _nearest_exact(a, k, output_size, scale_factors):
    d = _mx(a).dtype
    x = _mx(a).astype(mx.float32)
    sp, out = _up_sizes(x.shape, output_size, scale_factors, k)
    for ax, (i, o) in enumerate(zip(sp, out)):
        idx = mx.floor((mx.arange(o, dtype=mx.float32) + 0.5)
                       * (i / o)).astype(mx.int32)
        x = mx.take(x, idx, axis=2 + ax)
    return x.astype(d)

def _aa_taps(ins, outs, radius_per_s):
    # aa upsample per-axis taps: s = min(1, scale); taps i in
    # [floor(src-r), ceil(src+r)) clipped to [0, ins), r = radius/s.
    s = min(1.0, outs / ins)
    r = radius_per_s / s
    src = _src_coord(ins, outs, False)
    ntap = int(2 * math.ceil(r)) + 2
    i0 = mx.floor(src - r)
    k = mx.arange(ntap, dtype=mx.float32)
    idx_f = i0[:, None] + k                      # (outs, ntap)
    inr = (idx_f >= 0) & (idx_f <= ins - 1)
    idx = mx.minimum(mx.maximum(idx_f, 0), ins - 1).astype(mx.int32)
    return idx, inr, src, s

def _aa_2d(a, k_radius, kern, output_size, align_corners, scale_factors):
    # separable antialiased 2D upsample; kern(t, s) gives unnormalized
    # weights for offset t = src - i.
    if align_corners:
        return _raise("upsample aa align_corners")
    d = _mx(a).dtype
    x = _mx(a).astype(mx.float32)
    (ih, iw), (oh, ow) = _up_sizes(x.shape, output_size, scale_factors, 2)
    iy, my, sy, sh = _aa_taps(ih, oh, k_radius)
    ix, mxk, sx, sw = _aa_taps(iw, ow, k_radius)
    wy = kern(sy[:, None] - iy.astype(mx.float32), sh) * my
    wx = kern(sx[:, None] - ix.astype(mx.float32), sw) * mxk
    wy = wy / wy.sum(-1, keepdims=True)
    wx = wx / wx.sum(-1, keepdims=True)
    acc = mx.zeros(x.shape[:2] + (oh, ow), dtype=mx.float32)
    for p in range(iy.shape[1]):
        row = x[:, :, iy[:, p]]
        for q in range(ix.shape[1]):
            v = row[:, :, :, ix[:, q]]
            acc = acc + v * (wy[:, p][:, None] * wx[:, q][None, :])[None, None]
    return acc.astype(d)

def _upsample_bilinear2d_aa(a, output_size=None, align_corners=False,
                            scales_h=None, scales_w=None, **k):
    def kern(t, s):
        return mx.maximum(0.0, 1 - mx.abs(t) * s)
    sf = [scales_h, scales_w] if scales_h is not None else None
    return _aa_2d(a, 1.0, kern, output_size, align_corners, sf)

def _upsample_bicubic2d_aa_v(a, output_size=None, align_corners=False,
                             scales_h=None, scales_w=None, **k):
    # Keys cubic A = -0.5 for the aa variant (verified vs aten).
    def kern(t, s):
        t = mx.abs(t) * s
        t2, t3 = t * t, t * t * t
        w = mx.where(t <= 1, 1.5 * t3 - 2.5 * t2 + 1,
                     mx.where(t <= 2,
                              -0.5 * t3 + 2.5 * t2 - 4 * t + 2, 0.0))
        return w * s
    sf = [scales_h, scales_w] if scales_h is not None else None
    return _aa_2d(a, 2.0, kern, output_size, align_corners, sf)
def _isreal(a):
    # no complex dtypes reach the backend, so every element is real.
    a = _mx(a)
    return mx.ones(a.shape, dtype=mx.bool_)

def _isclose(a, b, rtol=1e-05, atol=1e-08, equal_nan=False):
    a, b = _mx(a), _mx(b)
    # torch semantics: equal values are close (covers inf==inf where a-b=nan)
    res = (a == b) | (mx.abs(a - b) <= atol + rtol * mx.abs(b))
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
def _poly_rec(x, n, p1, step):
    # aten special_* polynomial family: P_0 = 1, P_1 = p1(x),
    # P_k = step(x, P_{k-1}, P_{k-2}, k). The degree n is a broadcast
    # per-element tensor: elements hold at their own k (non-integer n
    # floors, negative n returns 0).
    x, n = mx.broadcast_arrays(_mx(x), _mx(n))
    n = mx.where(n < 0, mx.ceil(n), mx.floor(n))  # torch truncs the degree
    kmax = int(np.array(mx.max(n)))
    p0 = mx.ones_like(x)
    p1v = p1(x)
    ans = mx.where(n == 0, p0, mx.where(n < 0, mx.zeros_like(x), p1v))
    for k in range(2, kmax + 1):
        pk = step(x, p1v, p0, k)
        ans = mx.where(n >= k, pk, ans)
        p0, p1v = p1v, pk
    return ans

def _cheb_t(x, n):
    return _poly_rec(x, n, lambda v: v, lambda v, a, b, k: 2 * v * a - b)

def _cheb_u(x, n):
    return _poly_rec(x, n, lambda v: 2 * v, lambda v, a, b, k: 2 * v * a - b)

def _cheb_v(x, n):
    return _poly_rec(x, n, lambda v: 2 * v - 1, lambda v, a, b, k: 2 * v * a - b)

def _cheb_w(x, n):
    return _poly_rec(x, n, lambda v: 2 * v + 1, lambda v, a, b, k: 2 * v * a - b)

def _hermite_h(x, n):
    return _poly_rec(x, n, lambda v: 2 * v,
                     lambda v, a, b, k: 2 * v * a - 2 * (k - 1) * b)

def _hermite_he(x, n):
    return _poly_rec(x, n, lambda v: v,
                     lambda v, a, b, k: v * a - (k - 1) * b)

def _laguerre(x, n):
    return _poly_rec(x, n, lambda v: 1 - v,
                     lambda v, a, b, k: ((2 * k - 1 - v) * a - (k - 1) * b) / k)

def _legendre(x, n):
    return _poly_rec(x, n, lambda v: v,
                     lambda v, a, b, k: ((2 * k - 1) * v * a - (k - 1) * b) / k)

def _sph_j0(x):
    x = _mx(x)
    return mx.where(x == 0, mx.ones_like(x), mx.sin(x) / x)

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


def _multigammaln(a, p):
    d = _mx(a).dtype
    x = _mx(a).astype(mx.float32)
    out = x * (p * (p - 1) / 4.0) * 0.0 \
        + (p * (p - 1) / 4.0) * math.log(math.pi)
    for j in range(1, int(p) + 1):
        out = out + _lgamma(x + (1 - j) / 2.0)
    return out.astype(d)

def _gammainc_pair(a, x):
    # Returns (P, Q) regularized incomplete gamma, float32.
    a, x = mx.broadcast_arrays(_mx(a).astype(mx.float32),
                               _mx(x).astype(mx.float32))
    g = mx.exp(-x + a * mx.log(mx.maximum(x, 1e-38)) - _lgamma(a))
    # series for x < a+1: P = g * sum_k x^k / (a)_{k+1}
    ap = a
    term = 1.0 / a
    psum = mx.zeros_like(a) + term
    for _ in range(200):
        ap = ap + 1
        term = term * x / ap
        psum = psum + term
    p = mx.minimum(mx.maximum(g * psum, 0.0), 1.0)
    # Lentz CF for x >= a+1: Q = g / h, h = x+1-a + 1(1-a)/(x+3-a+...)
    tiny = 1e-30
    f = mx.full_like(a, tiny)
    c = mx.full_like(a, 1.0 / tiny)
    dd = 1.0 / (x + 1 - a)
    h = dd
    for i in range(1, 200):
        an = -i * (i - a)
        b = x + 2 * i + 1 - a
        dd = b + an * dd
        dd = mx.where(mx.abs(dd) < tiny, tiny, dd)
        c = b + an / c
        c = mx.where(mx.abs(c) < tiny, tiny, c)
        dd = 1.0 / dd
        h = h * dd * c
    qq = mx.minimum(mx.maximum(g * h, 0.0), 1.0)
    sel = x < a + 1
    return (mx.where(sel, p, 1 - qq), mx.where(sel, 1 - p, qq))

def _gammainc(a, x):
    d = _mx(a).dtype
    return _gammainc_pair(a, x)[0].astype(d)

def _gammaincc(a, x):
    d = _mx(a).dtype
    return _gammainc_pair(a, x)[1].astype(d)

def _index_reduce(self, dim, index, src, reduce, include_self=True):
    # aten.index_reduce: reduce src columns into the positions index[j]
    # along dim. Same flat-position scatter machinery as scatter_reduce;
    # include_self=False keeps untouched positions at self and starts
    # touched ones from the identity (sum/prod needs the dup-count mask).
    t, idx, s = _mx(self), _mx(index).astype(mx.int32), _mx(src)
    d = dim % t.ndim
    tm = mx.moveaxis(t, d, -1)
    sm = mx.moveaxis(s, d, -1)
    n_d = tm.shape[-1]
    rows = int(np.prod(tm.shape[:-1])) if tm.ndim > 1 else 1
    tf = tm.reshape(rows, n_d)
    sf = sm.reshape(rows, -1)
    lin = (mx.arange(rows)[:, None] * n_d + idx[None, :]).reshape(-1)
    vals = sf.reshape(-1)
    out = tf.reshape(-1)
    if reduce == "sum":
        if not include_self:
            out = out.at[lin].multiply(mx.zeros(lin.shape[0], dtype=out.dtype))
        out = out.at[lin].add(vals)
    elif reduce == "prod":
        if not include_self:
            cnt = mx.zeros(out.shape, dtype=out.dtype).at[lin].add(mx.ones(lin.shape[0]))
            out = mx.where(cnt > 0, mx.ones_like(out), out)
        out = out.at[lin].multiply(vals)
    elif reduce in ("amax", "amin"):
        if not include_self:
            if _is_integral_dtype(out.dtype):
                bound = (mx.iinfo(out.dtype).min if reduce == "amax"
                         else mx.iinfo(out.dtype).max)
            else:
                bound = -float("inf") if reduce == "amax" else float("inf")
            touched = mx.zeros(out.shape, dtype=out.dtype).at[lin].add(
                mx.ones(lin.shape[0], dtype=out.dtype)) > 0
            out = mx.where(touched,
                           mx.full(out.shape, bound, dtype=out.dtype), out)
        out = out.at[lin].maximum(vals) if reduce == "amax" else out.at[lin].minimum(vals)
    elif reduce == "mean":
        cnt = mx.zeros(out.shape, dtype=out.dtype).at[lin].add(mx.ones(lin.shape[0]))
        if include_self:
            num = out.at[lin].add(vals)
            den = mx.maximum(cnt + 1, 1)
            res = num // den if _is_integral_dtype(out.dtype) \
                else num.astype(mx.float32) / den
            out = res.astype(out.dtype) if res.dtype != out.dtype else res
        else:
            num = mx.zeros(out.shape, dtype=out.dtype).at[lin].add(vals)
            den = mx.maximum(cnt, 1)
            res = num // den if _is_integral_dtype(out.dtype) \
                else num.astype(mx.float32) / den
            if res.dtype != out.dtype:
                res = res.astype(out.dtype)
            out = mx.where(cnt > 0, res, out)
    else:
        return _raise(f"index_reduce {reduce}")
    return mx.moveaxis(out.reshape(rows, n_d).reshape(tm.shape), -1, d)


def _dist(a, b, p=2.0):
    d = mx.abs(_mx(a) - _mx(b))
    p = float(p)
    if p == float("inf"):
        return mx.max(d)
    if p == float("-inf"):
        return mx.min(d)
    if p == 0:
        return mx.sum((d != 0).astype(mx.int32)).astype(d.dtype)
    return mx.power(mx.sum(mx.power(d, p)), 1.0 / p)


def _nansum(a, dim=None, keepdim=False, dtype=None):
    a = _mx(a)
    # aten.nansum refuses complex; defer so the CPU op raises the real error
    if mx.issubdtype(a.dtype, mx.complexfloating):
        return _raise("aten.nansum: torch refuses complex inputs")
    out = _sum(mx.where(mx.isnan(a), mx.zeros_like(a), a), dim, keepdim, dtype)
    if dtype is None and not mx.issubdtype(a.dtype, mx.floating):
        # torch.nansum promotes integer/bool inputs to int64 like torch.sum
        out = out.astype(mx.int64)
    return out


def _nanmean(a, dim=None, keepdim=False, dtype=None):
    a = _mx(a)
    # aten.nanmean takes floating inputs only; defer so the CPU op raises the
    # real error for int/bool/complex inputs and non-floating dtype args
    if not mx.issubdtype(a.dtype, mx.floating):
        return _raise("aten.nanmean: torch refuses non-floating inputs")
    if dtype is not None and (dtype not in _MX_DT or
                              not mx.issubdtype(_MX_DT[dtype], mx.floating)):
        return _raise(f"aten.nanmean: torch refuses non-floating dtype {dtype}")
    mask = mx.isnan(a)
    zeroed = mx.where(mask, mx.zeros_like(a), a)
    good = (~mask).sum() if dim is None else (~mask).sum(axis=dim, keepdims=bool(keepdim))
    total = _sum(zeroed, dim, keepdim, dtype)
    return total / good


def _fillv(a, v):
    a = _mx(a)
    v = _mx(v)
    return mx.broadcast_to(v, a.shape).astype(a.dtype)


# in-place ops first lowered here: the build loop writes the result back
# into env[args[0]] so later consumers of the placeholder see the mutation.
_IP_OWN = ("zero_", "fill_", "trunc_", "fix_", "index_reduce_")


def _elu(a, alpha=1.0, scale=1.0, input_scale=1.0):
    """aten.elu: scale * max(0, x) + scale * min(0, alpha * (exp(input_scale * x) - 1))."""
    x = _mx(a)
    zero = x * 0
    return (mx.maximum(x, zero) + mx.minimum(alpha * (mx.exp(x * input_scale) - 1), zero)) * scale


def _selu(a, scale=1.0507009873554804934193349852946, alpha=1.6732632423543772848170429916717):
    """aten.selu: scale * max(0, x) + min(0, alpha * (exp(x) - 1)) — the documented constants as defaults."""
    x = _mx(a)
    zero = x * 0
    return (mx.maximum(x, zero) + mx.minimum(alpha * (mx.exp(x) - 1), zero)) * scale


def _celu(a, alpha=1.0):
    """aten.celu: max(0, x) + min(0, alpha * (exp(x / alpha) - 1))."""
    x = _mx(a)
    zero = x * 0
    return mx.maximum(x, zero) + mx.minimum(alpha * (mx.exp(x / alpha) - 1), zero)


_FUNC_SPECS = {
    "linear": _linear,
    "matmul": lambda a, b: mx.matmul(_mx(a), _mx(b)).astype(_mx(a).dtype),
    "bmm": lambda a, b: mx.matmul(_mx(a), _mx(b)).astype(_mx(a).dtype),
    "mm": lambda a, b: mx.matmul(_mx(a), _mx(b)).astype(_mx(a).dtype),
    "addmm": lambda b, m1, m2, beta=1, alpha=1: (_blas_beta(b, beta) + alpha * mx.matmul(m1, m2)).astype(_mx(b).dtype),
    "baddbmm": lambda b, m1, m2, beta=1, alpha=1: (_blas_beta(b, beta) + alpha * mx.matmul(m1, m2)).astype(_mx(b).dtype),
    "mv": lambda a, v: mx.matmul(a, v),
    "dot": lambda a, b: mx.sum(_mx(a) * _mx(b)),
    "addmv": lambda b, m, v, beta=1, alpha=1: _blas_beta(b, beta) + alpha * mx.matmul(m, v),
    "addbmm": lambda b, b1, b2, beta=1, alpha=1: _blas_beta(b, beta) + alpha * mx.sum(mx.matmul(b1, b2), axis=0),
    "addr": lambda b, v1, v2, beta=1, alpha=1: _blas_beta(b, beta) + alpha * mx.outer(_mx(v1), _mx(v2)),
    "vdot": lambda a, b: mx.sum(mx.conjugate(_mx(a)) * _mx(b)),
    "reshape": _reshape, "view": _reshape, "_unsafe_view": _reshape,
    "unsafe_view": _reshape,
    "add": lambda a, b, alpha=1, *k: _alpha_arith(a, b, alpha, +1),
    "sub": lambda a, b, alpha=1, *k: _alpha_arith(a, b, alpha, -1),
    "mul": lambda a, b, *k: _ar(_mx(a) * _mx(b)),
    "mul_": lambda a, b, *k: _ar(_mx(a) * _mx(b)),
    "div": lambda a, b, *k: _ar(_mx(a) / _mx(b)),
    "truediv": lambda a, b, *k: _ar(_mx(a) / _mx(b)),
    "true_divide": lambda a, b, *k: _ar(_mx(a) / _mx(b)),
    # aten.remainder: numpy-style modulo (result takes the divisor's sign,
    # matching torch.remainder); mx.remainder has the same contract and the
    # omarchy backend implements it for float and int (Remainder eval_gpu).
    # Go through %, not mx.remainder: scalar-only calls (remainder(7, 3))
    # evaluate in Python first so _ar boxes int64 like the binop specs, and
    # a bare scalar stays weak beside a narrow-int tensor operand.
    "remainder": lambda a, b, *k: _ar(_mx(a) % _mx(b)),
    # aten.addcmul/addcdiv(input, t1, t2, *, value=1): input + value*t1*t2
    "addcmul": _addcmul,
    "addcdiv": _addcdiv,
    "neg": lambda a: -a,
    "pow": lambda a, b: mx.power(_mx(a), _mx(b)),
    "sqrt": mx.sqrt, "rsqrt": mx.rsqrt, "exp": mx.exp, "log": mx.log,
    # PT-AL-e: basic math ops used in normalization chains
    "reciprocal": mx.reciprocal, "frac": _frac,
    # Q-57: scatter family along a dim; unique-index happy path only -
    # duplicate indices (the atomic path) refuse, reduce modes beyond
    # sum/prod/mean/amax/amin defer.
    "scatter": _scatter,
    "scatter_add": lambda a, dim, index, src: _scatter_reduce(
        a, dim, index, src, "sum", True),
    "scatter_reduce": _scatter_reduce,
    "reciprocal_": mx.reciprocal, "frac_": _frac,
    "sigmoid": mx.sigmoid, "tanh": mx.tanh, "erf": mx.erf,
    # PT-AL-a: the elu family per the aten spec (alpha/scale/input_scale).
    "elu": _elu, "selu": _selu, "celu": _celu,
    "transpose": lambda a, d0, d1: mx.transpose(a, axes=_perm_swap(a, d0, d1)),
    "permute": lambda a, *d: mx.transpose(a, axes=tuple(d[0]) if len(d) == 1 else tuple(d)),
    "flatten": lambda a, start=0, end=-1: mx.reshape(a, (*a.shape[:start], int(np.prod(a.shape[start:end + 1])), *a.shape[end + 1:]) if end != -1 else (*a.shape[:start], int(np.prod(a.shape[start:])))),
    "unsqueeze": lambda a, d: mx.expand_dims(a, axis=d),
    "squeeze": _squeeze, "squeeze_": _squeeze,
    "expand": _expand, "expand_as": lambda a, o: mx.broadcast_to(a, o.shape),
    "cat": _cat_impl,
    "concat": _cat_impl,
    "stack": lambda t, dim=0: mx.stack([_mx(x) for x in t], axis=dim),
    "split": lambda a, ss, dim=0: _split_even(a, ss, dim) if isinstance(ss, int) else _split_sizes(a, ss, dim),
    "split_with_sizes": lambda a, ss, dim=0: _split_sizes(a, ss, dim),
    "chunk": _chunk, "unbind": lambda a, dim=0: _unbind(a, dim),
    # functionalization *_copy ops are value-semantics on mx — the
    # view result is already materialized.
    "diagonal_copy": lambda a, offset=0, dim1=0, dim2=1: mx.diagonal(_mx(a), offset=offset, axis1=dim1, axis2=dim2),
    "narrow_copy": lambda a, dim, start, length: _slice(a, dim, start, start + length, 1),
    "view_copy": _view_copy,
    "permute_copy": lambda a, dims: mx.transpose(a, axes=tuple(dims)),
    "transpose_copy": lambda a, dim0, dim1: mx.transpose(a, axes=_perm_swap(a, dim0, dim1)),
    "t_copy": lambda a: a if a.ndim < 2 else mx.transpose(a, axes=(-1, -2)),
    "squeeze_copy": _squeeze,
    "unsqueeze_copy": lambda a, dim: mx.expand_dims(a, axis=dim),
    "expand_copy": lambda a, size, implicit=False: _expand(a, size),
    "unbind_copy": lambda a, dim=0: _unbind(a, dim),
    "split_with_sizes_copy": _unsafe_split,
    "alias_copy": lambda a: a,
    "copy_": _copy_,
    "broadcast_tensors": lambda tensors: tuple(mx.broadcast_arrays(*[_mx(t) for t in tensors])),
    "tensor_split": _tensor_split,
    "unsafe_split": _unsafe_split,
    "unsafe_split_with_sizes": _unsafe_split,
    "unsafe_chunk": _chunk,
    "swapdims": lambda a, dim0, dim1: mx.transpose(a, axes=_perm_swap(a, dim0, dim1)),
    "adjoint": lambda a: mx.swapaxes(_mx(a), -2, -1),
    "mT": lambda a: mx.swapaxes(_mx(a), -2, -1),
    "t_": lambda a: a if a.ndim < 2 else mx.transpose(a, axes=(-1, -2)),
    "transpose_": lambda a, dim0, dim1: mx.transpose(a, axes=_perm_swap(a, dim0, dim1)),
    "nonzero_static": _nonzero_static,
    "empty_strided": _empty_strided,
    "empty_permuted": lambda size, physical_layout=None, dtype=None, **kw: _empty_strided(size, None, dtype, **kw),
    "new_empty_strided": lambda a, size, stride=None, dtype=None, **kw: _new_empty_strided(a, size, dtype),
    "meshgrid": _meshgrid,
    # complex family (piece 13)
    "conj": lambda a: mx.conj(_mx(a)),
    "conj_physical": lambda a: mx.conj(_mx(a)),
    "real": lambda a: mx.real(_mx(a)),
    "imag": lambda a: mx.imag(_mx(a)),
    "angle": lambda a: mx.arctan2(mx.imag(_mx(a)), mx.real(_mx(a))),
    "polar": _complex_polar,
    # shape-op extras (piece 10): diag family, block_diag, the two index
    # producers, and the reshape-only shuffles.
    "diag": lambda a, diagonal=0: mx.diag(_mx(a), diagonal),
    "diag_embed": _diag_embed,
    "block_diag": _block_diag,
    "tril_indices": lambda row, col, offset=0, dtype=None, **kw: _tri_indices(row, col, offset, dtype, True),
    "triu_indices": lambda row, col, offset=0, dtype=None, **kw: _tri_indices(row, col, offset, dtype, False),
    "channel_shuffle": _channel_shuffle,
    # upsample family: separable index-map composition (no mx.interpolate).
    "upsample_nearest1d": lambda a, output_size=None, *args, **kw: _up(a, 1, "nearest", False, output_size, args, kw),
    "upsample_nearest2d": lambda a, output_size=None, *args, **kw: _up(a, 2, "nearest", False, output_size, args, kw),
    "upsample_nearest3d": lambda a, output_size=None, *args, **kw: _up(a, 3, "nearest", False, output_size, args, kw),
    "upsample_linear1d": lambda a, output_size=None, align_corners=False, *args, **kw: _up(a, 1, "linear", align_corners, output_size, args, kw),
    "upsample_bilinear2d": lambda a, output_size=None, align_corners=False, *args, **kw: _up(a, 2, "linear", align_corners, output_size, args, kw),
    "upsample_trilinear3d": lambda a, output_size=None, align_corners=False, *args, **kw: _up(a, 3, "linear", align_corners, output_size, args, kw),
    "upsample_bicubic2d": lambda a, output_size=None, align_corners=False, *args, **kw: _up(a, 2, "bicubic", align_corners, output_size, args, kw),
    # torch's norm=None means "backward", same as mx's default
    "fft_fft": lambda a, n=None, dim=-1, norm=None: mx.fft.fft(_mx(a), n, axis=dim, norm=norm or "backward"),
    "fft_ifft": lambda a, n=None, dim=-1, norm=None: mx.fft.ifft(_mx(a), n, axis=dim, norm=norm or "backward"),
    # PT-AU-b: real<->complex transforms (Parakeet mel-spectrogram)
    "fft_rfft": lambda a, n=None, dim=-1, norm=None: mx.fft.rfft(_mx(a), n, axis=dim, norm=norm or "backward"),
    # fft extras (piece 12): hermitian transforms compose conj+rfft/irfft;
    # mx.fft covers the rfft2/irfft2/rfftn/irfftn signatures directly.
    "fft_hfft": _hfft, "fft_ihfft": _ihfft,
    "fft_rfft2": lambda a, s=None, dim=(-2, -1), norm=None: mx.fft.rfft2(_mx(a), s, axes=dim, norm=norm or "backward"),
    "fft_irfft2": lambda a, s=None, dim=(-2, -1), norm=None: mx.fft.irfft2(_mx(a), s, axes=dim, norm=norm or "backward"),
    "fft_rfftn": lambda a, s=None, dim=None, norm=None: mx.fft.rfftn(_mx(a), s, axes=dim, norm=norm or "backward"),
    "fft_irfftn": lambda a, s=None, dim=None, norm=None: mx.fft.irfftn(_mx(a), s, axes=dim, norm=norm or "backward"),
    "hann_window": lambda window_length, periodic=True, dtype=None, **kw: _hann(int(window_length), periodic, dtype),
    "stft": lambda a, n_fft, hop_length=None, win_length=None, window=None, normalized=False, onesided=None, return_complex=None, align_to_window=None: _stft(a, n_fft, hop_length, win_length, window, normalized, onesided, return_complex, align_to_window),
    "fft_irfft": lambda a, n=None, dim=-1, norm=None: mx.fft.irfft(_mx(a), n, axis=dim, norm=norm or "backward"),
    # PT-AU-c: 2-D transforms (vision, spectrogram models)
    "fft_fft2": lambda a, s=None, dim=(-2, -1), norm=None: mx.fft.fft2(_mx(a), s, axes=_fft_axes(_mx(a), dim), norm=norm or "backward"),
    "fft_ifft2": lambda a, s=None, dim=(-2, -1), norm=None: mx.fft.ifft2(_mx(a), s, axes=dim, norm=norm or "backward"),
    "fft_hfft2": lambda a, s=None, dim=(-2, -1), norm=None: _hfftn(a, s, dim, norm),
    "fft_hfftn": _hfftn,
    "fft_ihfft2": lambda a, s=None, dim=(-2, -1), norm=None: _ihfftn(a, s, dim, norm),
    "fft_ihfftn": _ihfftn,
    "istft": _istft,
    "fft_fftn": lambda a, s=None, dim=None, norm=None: mx.fft.fftn(_mx(a), s, axes=_fft_axes(_mx(a), dim, s), norm=norm or "backward"),
    "fft_ifftn": lambda a, s=None, dim=None, norm=None: mx.fft.ifftn(_mx(a), s, axes=_fft_axes(_mx(a), dim, s), norm=norm or "backward"),
    "fft_fftshift": lambda a, dim=None: _fft_roll(_mx(a), dim, +1),
    "fft_ifftshift": lambda a, dim=None: _fft_roll(_mx(a), dim, -1),
    "select": lambda a, dim, i: _slice(a, dim, i % a.shape[dim % a.ndim], i % a.shape[dim % a.ndim] + 1, 1)[tuple(0 if d == dim % a.ndim else slice(None) for d in range(a.ndim))],
    "slice": _slice, "narrow": lambda a, dim, s, n: _slice(a, dim, s, s + n, 1),
    "narrow_copy": lambda a, dim, start, length: _slice(a, dim, start, start + length, 1),
    "select_scatter": _select_scatter,
    "slice_scatter": _slice_scatter,
    "diagonal_scatter": _diagonal_scatter,
    "masked_scatter": _masked_scatter,
    "as_strided_scatter": _as_strided_scatter,
    "mean": _mean, "sum": _sum,
    "amin": _amin, "amax": _amax, "aminmax": _aminmax,
    "prod": _prod, "nanmedian": _nanmedian,
    # PT-AL-g: aten.logsumexp(self, int[1] dim, keepdim) — the dim list
    # becomes the axis tuple; mx.logsumexp is the same stable reduction.
    "logsumexp": lambda a, dim, keepdim=False: mx.logsumexp(_mx(a), axis=tuple(dim) if isinstance(dim, (list, tuple)) else dim, keepdims=keepdim),
    "max": lambda a, d=None, keepdim=False, *k: (mx.max(a, axis=d, keepdims=keepdim), mx.argmax(a, axis=d, keepdims=keepdim)) if d is not None else mx.max(a),
    "min": lambda a, d=None, keepdim=False, *k: (mx.min(a, axis=d, keepdims=keepdim), mx.argmin(a, axis=d, keepdims=keepdim)) if d is not None else mx.min(a),
    "where": lambda c, a, b: mx.where(_mx(c), _mx(a), _mx(b)),
    "ger": _ger,
    "inner": _inner,
    "vander": _vander,
    "kron": _kron,
    "ldexp_": _ldexp,
    "cartesian_prod": _cartesian_prod,
    "renorm_": _renorm,
    "trapz": _trapz,
    "cumulative_trapezoid": _cumulative_trapezoid,
    "tensordot": _tensordot,
    "erfinv_": lambda a: mx.erfinv(_mx(a)),
    "special_erfinv": lambda a: mx.erfinv(_mx(a)),
    "i1": _i1,
    "i1_": _i1,
    "digamma_": _digamma,
    "special_psi": _digamma,
    "lgamma_": _lgamma,
    "mvlgamma_": _mvlgamma,
    "polygamma": _polygamma,
    "polygamma_": lambda a, n: _polygamma(n, a),
    "igamma": _igamma,
    "igamma_": _igamma,
    "igammac": _igammac,
    "igammac_": _igammac,
    "erfc_": _erfc,
    "special_erf": lambda a: mx.erf(_mx(a)),
    "special_erfc": _erfc,
    "special_expit": lambda a: mx.sigmoid(_mx(a)),
    "entr": _entr,
    "special_log1p": _log1p,
    "special_round": lambda a: mx.round(_mx(a)),
    "special_sinc": _sinc_pi,
    "chain_matmul": _chain_matmul,
    "ravel": lambda a: _mx(a).reshape(-1),
    "linalg_vander": lambda a, N=None: _vander_like(a, N),
    "cov": _cov,
    "corrcoef": _corrcoef,
    "gradient": _gradient,
    "isreal": _isreal,
    "isclose": _isclose,
    "allclose": _allclose,
    "nan_to_num": _nan_to_num,
    "nan_to_num_": _nan_to_num,
    "mH": lambda a: mx.swapaxes(_mx(a), -2, -1),
    "conj_": lambda a: mx.conj(_mx(a)),
    "conj_physical_": lambda a: mx.conj(_mx(a)),
    "resolve_conj": lambda a: _mx(a),
    "resolve_neg": lambda a: _mx(a),
    "zeros": lambda *a, **k: mx.zeros(_shape_of(a, k), dtype=_q71_dt(k)),
    "zeros_like": lambda a, **k: mx.zeros(a.shape, dtype=_q71_dt(k, _mx(a).dtype)),
    "ones": lambda *a, **k: mx.ones(_shape_of(a, k), dtype=_q71_dt(k)),
    "ones_like": lambda a, **k: mx.ones(a.shape, dtype=_q71_dt(k, _mx(a).dtype)),
    "full": lambda s, v, **k: mx.full(tuple(s), v, dtype=_q71_dt(k)),
    "full_like": lambda a, v, **k: mx.full(a.shape, v, dtype=_q71_dt(k, _mx(a).dtype)),
    "tril": lambda a, d=0: mx.tril(a, d) if hasattr(mx, "tril") else _raise("tril"),
    "getitem": lambda t, i: _raise("aten.getitem: a bool index tensor is a mask in aten, not an int index") if _has_bool_index(i) else t[_coerce_index(i)],
    "detach": lambda a, *a_, **k_: a, "clone": lambda a, *a_, **k_: a.clone() if isinstance(a, torch.Tensor) else a, "contiguous": lambda a, *a_, **k_: a,
    "alias": lambda a: a, "lift_fresh": lambda a: a,
    "lift_fresh_copy": lambda a, *a_, **k_: _mx(a),
    "to": lambda a, *a_, **k_: a,
    "_to_copy": lambda a, **k_: a, "size": lambda a, d=None: a.shape[d] if d is not None else a.shape,
    "numel": lambda a: int(a.size),
    "native_layer_norm": _ln_native,
    "dropout": lambda a, p=0.5, training=False, *k: a,
    # aten.batch_norm order: (x, weight, bias, running_mean, running_var, training, momentum, eps, cudnn)
    "batch_norm": lambda x, w, b, rm, rv, training, momentum, eps, *k: _bn3(x, w, b, rm, rv, training, momentum, eps)[0],
    "native_batch_norm": lambda x, w, b, rm, rv, training, momentum, eps: _bn3(x, w, b, rm, rv, training, momentum, eps),
    "_native_batch_norm_legit_functional": _bn_legit_functional,
    # the aot/functional EVAL graph lowers to this op; without an entry
    # every eval batch-norm through torch.compile is unlowerable (PAR-41)
    # aten order: (x, weight, bias, running_mean, running_var, momentum, eps)
    # - no training flag. Torch returns (out, empty, empty); MLX returns the
    # running stats in slots 2/3 like native_batch_norm.
    # aten order: (x, weight, bias, running_mean, running_var, momentum, eps)
    # - no training flag. Torch returns (out, empty, empty): the save stats
    # are typed length-0 tensors, so the lowering returns typed empties too
    # and keeps _bn3's eval math for the output only.
    "_native_batch_norm_legit_no_training": lambda x, w, b, rm, rv, momentum, eps, *k: (
        lambda r: (r[0].astype(_mx(x).dtype), _mx(rm).reshape(-1)[:0], _mx(rv).reshape(-1)[:0]))(_bn3(
            x, w, b, rm, rv, False, momentum, eps)),
    "native_batch_norm_backward": _bn_backward,
    "batch_norm_backward": lambda go, x, w, rm, rv, sm, sv, update, eps,
                              mask, reserve=None, **k:
        _bn_backward(go, x, w, rm, rv, sm, sv, update, eps, mask),
    "native_group_norm_backward": _gn_backward,
    "rrelu_with_noise": lambda a, noise=None, lower=0.125, upper=1/3,
                               training=False, generator=None, **k:
        _rrelu_noise(a, noise, lower, upper, training),
    "rrelu_with_noise_functional": lambda a, noise=None, lower=0.125,
                                          upper=1/3, training=False,
                                          generator=None, **k:
        (_rrelu_noise(a, noise, lower, upper, training), _mx(noise)),
    "rrelu_with_noise_backward": lambda go, a, noise, lower, upper,
                                        training, self_is_result=False, **k:
        _rrelu_noise_bw(go, a, noise, lower, upper, training),
    "alpha_dropout": lambda a, p=0.5, train=False, **k:
        _mx(a) if not train else _raise("alpha_dropout train"),
    "native_dropout": lambda a, p=0.5, train=None, **k:
        (_mx(a), mx.ones(a.shape, dtype=mx.bool_))
        if not train or float(p) == 0.0 else _raise("native_dropout train"),
    "_euclidean_dist": lambda a, b, **k: _cdist(a, b, 2.0),
    "_cdist_forward": lambda a, b, p=2.0, compute_mode=None, **k:
        _cdist(a, b, float(p)),
    "_cdist_backward": lambda go, x1, x2, p, cdist, **k:
        _cdist_backward(go, x1, x2, float(p), cdist),
    "_pdist_forward": lambda a, p=2.0, **k:
        _pdist(a, float(p)) if _mx(a).ndim == 2 else _raise("_pdist_forward batch"),
    "_pdist_backward": lambda go, x, p, pdist, **k:
        _pdist_backward(go, x, float(p), pdist),
    "_batch_norm_no_update": _bn_no_update,
    "_batch_norm_with_update_functional": _bn_with_update_functional,
    "native_group_norm": _gn_native,
    "conv2d": _conv2d,
    "im2col": _im2col,
    "col2im": _col2im,
    "max_pool2d": lambda a, kernel_size, stride=None, padding=0, dilation=1, ceil_mode=False, return_indices=False: _max_pool2d(a, kernel_size, stride, padding, dilation, ceil_mode, return_indices),
    "max_pool2d_with_indices": lambda a, kernel_size, stride=None, padding=0, dilation=1, ceil_mode=False: _max_pool2d(a, kernel_size, stride, padding, dilation, ceil_mode, return_indices=True),
    "max_pool2d_with_indices_backward": _max_pool2d_bwd,
    "linalg_ldl_factor": _ldl_factor,
    "linalg_ldl_factor_ex": _ldl_factor_ex,
    "linalg_ldl_solve": _ldl_solve,
    "avg_pool2d": _avg_pool2d,
    "special_bessel_j0": _bessel_j0, "special_bessel_j1": _bessel_j1,
    "special_bessel_y0": _bessel_y0, "special_bessel_y1": _bessel_y1,
    "special_ndtri": _ndtri,
    "special_log_ndtr": _log_ndtr,
    "special_logit": _logit,
    "special_xlogy": _xlogy,
    "special_exp2": lambda a: mx.exp(_mx(a).astype(mx.float32) * math.log(2)).astype(_mx(a).dtype),
    "special_expm1": _expm1,
    "special_gammaln": _gammaln,
    "special_digamma": _digamma,
    "special_i0": _i0, "special_modified_bessel_i0": _i0,
    "special_i1": _i1, "special_modified_bessel_i1": _i1,
    "special_i0e": _i0e, "special_i1e": _i1e,
    "special_modified_bessel_k0": _k0, "special_modified_bessel_k1": _k1,
    "special_scaled_modified_bessel_k0": _sk0,
    "special_scaled_modified_bessel_k1": _sk1,
    "grid_sampler_2d_backward": _grid_sampler_2d_backward,
    "grid_sampler_3d_backward": _grid_sampler_3d_backward,
    "_upsample_nearest_exact1d": lambda a, output_size=None,
        scales=None, **k: _nearest_exact(a, 1, output_size,
        [scales] if scales is not None else None),
    "_upsample_nearest_exact2d": lambda a, output_size=None,
        scales_h=None, scales_w=None, **k:
        _nearest_exact(a, 2, output_size,
        [scales_h, scales_w] if scales_h is not None else None),
    "_upsample_nearest_exact3d": lambda a, output_size=None,
        scales_d=None, scales_h=None, scales_w=None, **k:
        _nearest_exact(a, 3, output_size,
        [scales_d, scales_h, scales_w] if scales_d is not None else None),
    "_upsample_bilinear2d_aa": _upsample_bilinear2d_aa,
    "_upsample_bicubic2d_aa": _upsample_bicubic2d_aa_v,
    "special_zeta": _zeta, "special_polygamma": _polygamma,
    "special_multigammaln": _multigammaln,
    "special_gammainc": _gammainc, "special_gammaincc": _gammaincc,
    "avg_pool2d_backward": _avg_pool2d_backward,
    "adaptive_avg_pool2d": _adaptive_avg_pool2d,
    "_adaptive_avg_pool2d": _adaptive_avg_pool2d,
    "adaptive_avg_pool2d_backward": _adaptive_avg_pool2d_backward,
    "_adaptive_avg_pool2d_backward": _adaptive_avg_pool2d_backward,
    "conv1d": _conv1d,
    "diff": _diff,
    "im2col": _im2col,
    "col2im": _col2im,
    "convolution": _convolution,
    "convolution_backward": _convolution_backward,
    "t": lambda a: a if a.ndim < 2 else mx.transpose(a, axes=(-1, -2)),
    "threshold_backward": lambda g, x, t=0.0: mx.where(mx.greater(_mx(x), t), _mx(g), mx.zeros_like(_mx(g))),
    "select_backward": _select_backward,
    "tanh_backward": _tanh_backward,
    "nll_loss_forward": _nll_loss_forward,
    "nll_loss2d_forward": _nll_loss_forward,
    "nll_loss_backward": _nll_loss_backward,
    # PT-AL-bw3: pool backward family.
    "adaptive_max_pool2d_backward": lambda g, a, indices: _idx_pool_backward(g, indices, _mx(a).shape[2:]),
    "adaptive_max_pool3d_backward": lambda g, a, indices: _idx_pool_backward(g, indices, _mx(a).shape[2:]),
    "max_pool3d_with_indices_backward": lambda g, a, *ar, indices=None, **kw: _idx_pool_backward(g, indices if indices is not None else ar[-1], _mx(a).shape[2:]),
    "avg_pool3d_backward": _avg_pool3d_backward,
    # PT-AL-bw2: pad/upsample/view backward family.
    "reflection_pad1d_backward": lambda g, a, padding: _edge_pad_backward(g, a, padding, "reflect"),
    "reflection_pad2d_backward": lambda g, a, padding: _edge_pad_backward(g, a, padding, "reflect"),
    "reflection_pad3d_backward": lambda g, a, padding: _edge_pad_backward(g, a, padding, "reflect"),
    "replication_pad1d_backward": lambda g, a, padding: _edge_pad_backward(g, a, padding, "edge"),
    "replication_pad2d_backward": lambda g, a, padding: _edge_pad_backward(g, a, padding, "edge"),
    "replication_pad3d_backward": lambda g, a, padding: _edge_pad_backward(g, a, padding, "edge"),
    "upsample_nearest2d_backward": _upsample_nearest2d_backward,
    "unfold_backward": _unfold_backward,
    "diagonal_backward": _diagonal_backward,
    "masked_scatter_backward": _masked_scatter_backward,
    "native_dropout_backward": _native_dropout_backward,
    "_embedding_bag": lambda w, i, o, scale_grad_by_freq=False, mode=0,
                             sparse=False, per_sample_weights=None,
                             include_last_offset=False, padding_idx=-1, **k:
        _embedding_bag_fwd(w, i, o, scale_grad_by_freq, mode, sparse,
                           per_sample_weights, include_last_offset,
                           padding_idx, False),
    "_embedding_bag_forward_only": lambda w, i, o, scale_grad_by_freq=False,
                                          mode=0, sparse=False,
                                          per_sample_weights=None,
                                          include_last_offset=False,
                                          padding_idx=-1, **k:
        _embedding_bag_fwd(w, i, o, scale_grad_by_freq, mode, sparse,
                           per_sample_weights, include_last_offset,
                           padding_idx, True),
    "_addmm_activation": lambda bias, m1, m2, beta=1, alpha=1,
                                use_gelu=False, **k:
        (mx.maximum(beta * _mx(bias) + alpha * _mx(m1) @ _mx(m2),
                    mx.zeros(1))
         if not use_gelu else
         0.5 * (beta * _mx(bias) + alpha * _mx(m1) @ _mx(m2)) *
         (1.0 + mx.erf((beta * _mx(bias) + alpha * _mx(m1) @ _mx(m2))
                       / math.sqrt(2.0)))),
    "_prelu_kernel": lambda a, w, **k:
        mx.where(_mx(a) > 0, _mx(a), _mx(a) * _mx(w).astype(_mx(a).dtype)),
    "_prelu_kernel_backward": _prelu_kernel_bw,
    "_convolution": lambda x, w, b, stride, padding, dilation, transposed,
                           output_padding, groups, benchmark=False,
                           deterministic=False, cudnn_enabled=True,
                           allow_tf32=True, **k:
        _convolution(x, w, b, stride, padding, dilation, transposed,
                     output_padding, groups),
    "_fft_c2c": _fft_c2c,
    "_fft_r2c": _fft_r2c,
    "_fft_c2r": _fft_c2r,
    "_linalg_det": _linalg_det,
    "_linalg_slogdet": _linalg_slogdet,
    "_linalg_solve_ex": _linalg_solve_ex_internal,
    "_linalg_eigh": _linalg_eigh,
    "_linalg_eigvals": lambda a, **k: mx.linalg.eigvals(_mx(a)),
    "_linalg_svd": _linalg_svd,
    "_fused_rms_norm": _fused_rms_norm,
    "log_sigmoid_forward": _log_sigmoid_forward,
    "multilabel_margin_loss_forward": _mlm_forward,
    "unfold": lambda a, dimension, size, step, **k:
        _unfold_impl(a, int(dimension), int(size), int(step)),
    "unfold_copy": lambda a, dimension, size, step, **k:
        _unfold_impl(a, int(dimension), int(size), int(step)),
    "copy": lambda a, src, non_blocking=False, **k:
        _mx(src).astype(_mx(a).dtype),
    "zero": lambda a, **k: mx.zeros_like(_mx(a)),
    "trunc": lambda a, **k: mx.trunc(_mx(a)),
    "masked_select": _masked_select,
    "nonzero": _nonzero,
    "nonzero_numpy": _nonzero_numpy,
    "view_as_real": lambda a, **k:
        mx.stack([_mx(a).real, _mx(a).imag], axis=-1),
    "view_as_complex": lambda a, **k:
        _mx(a)[..., 0] + _mx(a)[..., 1] * 1j,
    "nll_loss2d_backward": _nll_loss_backward,
    # PT-AL-bw: elementwise/loss backward family.
    "glu_backward": _glu_backward,
    "hardtanh_backward": _hardtanh_backward,
    "leaky_relu_backward": _leaky_relu_backward,
    "logit_backward": _logit_backward,
    "log_sigmoid_backward": _log_sigmoid_backward,
    "mish_backward": _mish_backward,
    "mse_loss_backward": _mse_loss_backward,
    "smooth_l1_loss_backward": _smooth_l1_loss_backward,
    "soft_margin_loss_backward": _soft_margin_loss_backward,
    "huber_loss_backward": _huber_loss_backward,
    "binary_cross_entropy_backward": _bce_backward,
    "gelu_backward": _gelu_backward,
    "group_norm": _group_norm,
    "interpolate": _interpolate,
    "softmax": lambda a, dim=-1, dtype=None, **k: _softmax_fwd(a, dim, dtype=dtype),
    "_softmax": _softmax_fwd,
    "gelu": lambda a, approximate="none": (0.5 * a * (1.0 + mx.tanh(math.sqrt(2.0 / math.pi) * (a + 0.044715 * a * a * a))) if approximate == "tanh" else 0.5 * a * (1.0 + mx.erf(a / math.sqrt(2.0)))),
    "cross_entropy": lambda logits, target, weight=None, size_average=None, ignore_index=-100, reduce=None, reduction="mean", label_smoothing=0.0, *a_, **k_: (
        _ce(logits, target, weight, ignore_index, label_smoothing, _red(reduction, size_average, reduce))),
    "nll_loss": lambda logp, target, weight=None, size_average=None, ignore_index=-100, reduce=None, reduction="mean", *a_, **k_: (
        _nll(logp, target, weight, ignore_index, _red(reduction, size_average, reduce))),
    "mse_loss": lambda a, b, size_average=None, reduce=None, reduction="mean": _mxnn.losses.mse_loss(a, b, reduction=_red(reduction, size_average, reduce)),
    # linalg extras (piece 14): thin-wraps around mx.linalg plus composed
    # ops (lu_unpack pivot replay, matrix_exp scaling-squaring, pinv with
    # explicit rcond, unitriangular diag forcing).
    "linalg_qr": _linalg_qr,
    "linalg_eig": lambda a: mx.linalg.eig(_mx(a)),
    "linalg_lu": _linalg_lu,
    "linalg_lu_factor_ex": _linalg_lu_factor_ex,
    "linalg_inv_ex": _linalg_inv_ex,
    "linalg_solve_triangular": _linalg_solve_tri,
    "linalg_matrix_exp": _matrix_exp,
    "linalg_cross": lambda a, b, dim=-1: mx.linalg.cross(_mx(a), _mx(b), axis=dim),
    "linalg_cholesky_ex": _linalg_cholesky_ex,
    "svd": _svd,
    "lu_unpack": _lu_unpack,
    "triangular_solve": _triangular_solve,
    "cholesky_solve": _cholesky_solve,
    "cholesky_inverse": lambda a, upper=False: mx.linalg.cholesky_inv(_mx(a), upper=upper),
    "renorm": _renorm,
    "linalg_pinv": _pinv,
    "linalg_eigvals": lambda a: mx.linalg.eigvals(_mx(a)),
    "linalg_eigvalsh": _eigvalsh_uplo,
    "linalg_eigh": _eigh_uplo,
    "linalg_slogdet": lambda a: mx.linalg.slogdet(_mx(a)),
    "matrix_power": _matrix_power,
    "matrix_exp": _matrix_exp,
    "linalg_solve": _linalg_solve,
    "linalg_solve_ex": _linalg_solve_ex,
    "linalg_det": lambda a: mx.linalg.det(_mx(a)),
    "det": lambda a: mx.linalg.det(_mx(a)),
    "linalg_inv": _linalg_inv,
    "linalg_cholesky": _linalg_cholesky,
    "linalg_householder_product": _householder,
    "ormqr": _ormqr,
    "lu_solve": _lu_solve,
    "linalg_matrix_rank": _matrix_rank,
    "matrix_rank": lambda a, symmetric=False: _matrix_rank(
        a, max(a.shape[-2:]) * 2.220446049250313e-16 *
        float(np.array(mx.max(mx.abs(mx.linalg.svd(_mx(a))[1])))),
        hermitian=symmetric),
    # loss extras (piece 11): mean divides by numel even when weighted;
    # _loss_reduce holds that contract.
    "binary_cross_entropy": _bce,
    "binary_cross_entropy_with_logits": _bce_logits,
    "huber_loss": lambda a, b, reduction=1, delta=1.0: _huber(a, b, delta, reduction),
    "smooth_l1_loss": lambda a, b, reduction=1, beta=1.0: _smooth_l1(a, b, beta, reduction),
    "soft_margin_loss": lambda a, b, reduction=1: _loss_reduce(mx.log1p(mx.exp(-_mx(b) * _mx(a))), _red(reduction, None, None)),
    "hinge_embedding_loss": lambda a, b, margin=1.0, reduction=1: _hinge_emb(a, b, margin, reduction),
    "margin_ranking_loss": lambda a, b, t, margin=0.0, reduction=1: _margin_rank(a, b, t, margin, reduction),
    "multi_margin_loss": lambda a, t, p=1, margin=1.0, weight=None, reduction=1: _multi_margin(a, t, p, margin, weight, reduction),
    "cosine_embedding_loss": lambda a, b, t, margin=0.0, reduction=1: _cos_emb_loss(a, b, t, margin, reduction),
    "pairwise_distance": lambda a, b, p=2.0, eps=1e-6, keepdim=False: _pairwise_dist(a, b, p, eps, keepdim),
    "dist": _dist,
    "native_layer_norm_backward": _ln_backward,
    "_scaled_dot_product_flash_attention_for_cpu": _sdpa_flash_cpu,
    "_scaled_dot_product_flash_attention_for_cpu_backward": _sdpa_flash_cpu_bwd,
    "embedding_dense_backward": _embedding_dense_backward,
    "_embedding_bag_dense_backward": _embedding_bag_dense_backward,
    "_embedding_bag_backward": _embedding_bag_backward,
    "_embedding_bag_per_sample_weights_backward": _embedding_bag_psw_backward,
    "slice_backward": _slice_backward,
    "silu_backward": _silu_backward,
    "sigmoid_backward": _sigmoid_backward,
    "elu_backward": _elu_backward,
    "hardswish_backward": _hardswish_backward,
    "hardsigmoid_backward": _hardsigmoid_backward,
    "softplus_backward": _softplus_backward,
    "silu": lambda a, inplace=False: a * mx.sigmoid(a),
    "relu": lambda a, inplace=False: mx.maximum(a, 0.0),
    "softplus": _softplus,
    "mish": _mish,
    "relu_": lambda a: mx.maximum(a, 0.0),
    # PT-AL-a: the elu family (ViT, Conformer, speech models).
    "elu": _elu,
    "elu_": _elu,
    "selu": _selu,
    "selu_": _selu,
    "celu": _celu,
    "celu_": _celu,
    # PT-AL-d: aten.glu (GDN gate, Conformer)
    "glu": _glu,
    # PT-AL-b: the piecewise activation family (MobileNetV3 et al.)
    "hardsigmoid": _hardsigmoid,
    "hardswish": _hardswish,
    "hardsigmoid_": _hardsigmoid,
    "hardswish_": _hardswish,
    "hardshrink": _hardshrink,
    "softshrink": _softshrink,
    "tanhshrink": _tanhshrink,
    "softsign": _softsign,
    # activation forwards (MobileNet relu6/hardtanh, CNN leaky_relu/prelu):
    # threshold(x, t, v) keeps x only where x > t. Q-63 covers the backward
    # nodes; these are the forward surfaces.
    "leaky_relu": lambda a, negative_slope=0.01: _lrelu(a, negative_slope),
    "leaky_relu_": lambda a, negative_slope=0.01: _lrelu(a, negative_slope),
    "hardtanh": _hardtanh,
    "hardtanh_": _hardtanh,
    "relu6": lambda a: _hardtanh(a, 0.0, 6.0),
    "prelu": _prelu,
    "threshold": lambda a, threshold, value: _threshold(a, threshold, value),
    "threshold_": lambda a, threshold, value: _threshold(a, threshold, value),
    # the directional stack/split helpers (Q-60).
    "hstack": lambda t: _dir_stack(t, "hstack"),
    "vstack": lambda t: _dir_stack(t, "vstack"),
    "row_stack": lambda t: _dir_stack(t, "vstack"),
    "dstack": lambda t: _dir_stack(t, "dstack"),
    "column_stack": lambda t: _dir_stack(t, "column_stack"),
    "hsplit": lambda a, ios: _dir_split(a, ios, "hsplit"),
    "vsplit": lambda a, ios: _dir_split(a, ios, "vsplit"),
    "dsplit": lambda a, ios: _dir_split(a, ios, "dsplit"),
    "unflatten": _unflatten,
    "rrelu": _rrelu,
    "rrelu_": _rrelu,
    # the shape/index extras (Q-64).
    "pixel_shuffle": _pixel_shuffle,
    "pixel_unshuffle": _pixel_unshuffle,
    "one_hot": _one_hot,
    # the scatter family (Q-62).
    "scatter_": lambda a, dim, i, src: _scatter(a, dim, i, src),
    "scatter_add_": lambda a, dim, i, src: _scatter_reduce(
        a, dim, i, src, "sum", True),
    # the diag/trace index family + elementwise residue (Q-65 slot):
    # diag/trace/tri_indices/elu/selu/celu/hypot/sinc/scatter_add ship on
    # main already; this slice adds only lerp, fmod, fliplr, flipud.
    "lerp": lambda a, b, weight=1.0: _mx(a) + _mx(weight) * (_mx(b) - _mx(a)),
    "fmod": _fmod,
    "fliplr": _fliplr,
    "flipud": _flipud,
    "scaled_dot_product_attention": _sdpa,
    "_scaled_dot_product_efficient_attention": _sdpa_eff,
    "_efficient_attention_forward": _sdpa_eff_fwd,
    "eq": lambda a, b: mx.equal(_mx(a), _mx(b)),
    "ne": lambda a, b: mx.not_equal(_mx(a), _mx(b)),
    "not_equal": lambda a, b: mx.not_equal(_mx(a), _mx(b)),
    "gt": lambda a, b: mx.greater(_mx(a), _mx(b)),
    "lt": lambda a, b: mx.less(_mx(a), _mx(b)),
    # PT-AL-f: log/exp stability family as named specs (log1p/expm1 keep
    # small-x accuracy, logaddexp is max + log1p(exp(-|a-b|))).
    "cos": mx.cos, "sin": mx.sin, "log1p": _log1p,
    "expm1": _expm1, "expm1_": _expm1,
    "logaddexp": _logaddexp,
    "as_strided": _as_strided,
    # Q-16: the logaddexp family beyond the wheel's logaddexp. hypot uses
    # the scaled form so 1e200-scale inputs do not overflow the squares;
    # logcumsumexp shifts by the row max and maps the all--inf row's NaN
    # back to -inf (aten semantics); logaddexp2 is base-2 logaddexp via
    # max + log2(1 + 2^-|a-b|), exact at inf/-inf asymmetry.
    "hypot": _hypot, "hypot_": _hypot,
    "logaddexp2": _logaddexp2,
    "logcumsumexp": _logcumsumexp,
    # PT-AL-g: log/exp extras. logit clamps into [eps, 1-eps] when eps
    # is given; logspace is base**linspace.
    "log2": mx.log2, "log2_": mx.log2,
    "log10": mx.log10, "log10_": mx.log10,
    "logit": _logit, "logit_": _logit,
    "logspace": _logspace,
    "exp2": _exp2, "exp2_": _exp2,
    "square": mx.square, "square_": mx.square,
    "xlogy": _xlogy, "xlog1py": _xlog1py,
    # aten registers torch.special.xlog1py as special_xlog1py
    "special_xlog1py": _xlog1py,
    "erfc": lambda a: 1.0 - mx.erf(_mx(a)),
    "erfinv": lambda a: mx.erfinv(_mx(a)),
    "lgamma": _lgamma,
    "mvlgamma": _mvlgamma,
    "digamma": _digamma,
    "special_entr": _entr,
    "special_ndtr": lambda a: 0.5 * (1.0 + mx.erf(_mx(a) / math.sqrt(2.0))),
    "special_erfcx": _erfcx,
    "special_chebyshev_polynomial_t": _cheb_t,
    "special_chebyshev_polynomial_u": _cheb_u,
    "special_chebyshev_polynomial_v": _cheb_v,
    "special_chebyshev_polynomial_w": _cheb_w,
    "special_shifted_chebyshev_polynomial_t": lambda x, n: _cheb_t(2 * _mx(x) - 1, n),
    "special_shifted_chebyshev_polynomial_u": lambda x, n: _cheb_u(2 * _mx(x) - 1, n),
    "special_shifted_chebyshev_polynomial_v": lambda x, n: _cheb_v(2 * _mx(x) - 1, n),
    "special_shifted_chebyshev_polynomial_w": lambda x, n: _cheb_w(2 * _mx(x) - 1, n),
    "special_hermite_polynomial_h": _hermite_h,
    "special_hermite_polynomial_he": _hermite_he,
    "special_laguerre_polynomial_l": _laguerre,
    "special_legendre_polynomial_p": _legendre,
    "special_spherical_bessel_j0": _sph_j0,
    "sinh": _sinh, "cosh": _cosh,
    "asinh": _asinh, "acosh": _acosh, "atanh": mx.atanh,
    "acos": mx.acos, "asin": mx.asin, "atan": mx.atan, "atan2": _atan2,
    # PT-AL-i: trig extras — arc* names alias the a* spellings;
    # deg2rad/rad2deg and sinc run through f32 opmath; sinc(0)=1.
    "sinh_": _sinh, "cosh_": _cosh,
    "asinh_": _asinh, "acosh_": _acosh, "atanh_": mx.atanh,
    "asin_": mx.asin, "acos_": mx.acos, "atan_": mx.atan,
    "atan2_": _atan2,
    "arcsinh": _asinh, "arccosh": _acosh, "arctanh": mx.atanh,
    "arcsin": mx.asin, "arccos": mx.acos, "arctan": mx.atan,
    "arctan2": _atan2,
    "arcsinh_": _asinh, "arccosh_": _acosh, "arctanh_": mx.atanh,
    "arcsin_": mx.asin, "arccos_": mx.acos, "arctan_": mx.atan,
    "arctan2_": _atan2,
    "tan": mx.tan, "tan_": mx.tan,
    "deg2rad": _deg2rad, "deg2rad_": _deg2rad,
    "rad2deg": _rad2deg, "rad2deg_": _rad2deg,
    "sinc": _sinc, "sinc_": _sinc,
    "outer": mx.outer, "einsum": lambda *a: mx.einsum(*a),
    "argmax": lambda a, dim=None, keepdim=False: mx.argmax(a, axis=dim, keepdims=keepdim),
    "argmin": lambda a, dim=None, keepdim=False: mx.argmin(a, axis=dim, keepdims=keepdim),
    "topk": _topk,
    "diagonal": _diagonal,
    "trace": _trace,
    "quantile": _quantile,
    "nanquantile": _nanquantile,
    "multinomial": _multinomial,
    "histc": _histc,
    "histogram": _histogram,
    "mode": _mode,
    "kthvalue": _kthvalue,
    "index_put": _index_put,
    "index_put_": _index_put,
    "index_add": _index_add,
    "index_add_": _index_add,
    "index_copy": _index_copy,
    "index_copy_": _index_copy,
    "index_fill": _index_fill,
    "index_fill_": _index_fill,
    "take": lambda a, i, dim=None: mx.take(a, _int_index(i, "aten.take"), axis=dim),
    "index_select": lambda a, dim, i: mx.take(a, _int_index(i, "aten.index_select"), axis=dim),
    "gather": lambda a, dim, i: mx.take_along_axis(a, _int_index(i, "aten.gather"), axis=dim),
    "take_along_dim": lambda a, i, dim: mx.take_along_axis(a, _int_index(i, "aten.take_along_dim"), axis=dim),
    "index": _aten_index,
    # PT-AL-i: membership (aten.isin; in1d is its legacy alias in old graphs)
    "isin": _isin,
    "in1d": _isin,
    "bincount": _bincount,
    "triu": lambda a, k=0: mx.triu(a, k),
    # PT-IM-b: windowing. "unfold" is Tensor.unfold's sliding window (the
    # call_method path and the aten.unfold opname both land here); aten.
    # im2col/col2im are what F.unfold/F.fold (nn.Unfold/nn.Fold, the ViT
    # patch-embedding pair) dispatch to — the F.* objects bind below, past
    # the FUNC_TABLE_BY_NAME build, so the name "unfold" keeps Tensor
    # semantics there.
    "unfold": _unfold,
    "pad": _pad,
    "constant_pad_nd": _const_pad,
    "reflection_pad1d": lambda a, padding: _edge_pad(a, padding, "reflect"),
    "reflection_pad2d": lambda a, padding: _edge_pad(a, padding, "reflect"),
    "reflection_pad3d": lambda a, padding: _edge_pad(a, padding, "reflect"),
    "replication_pad1d": lambda a, padding: _edge_pad(a, padding, "edge"),
    "replication_pad2d": lambda a, padding: _edge_pad(a, padding, "edge"),
    "replication_pad3d": lambda a, padding: _edge_pad(a, padding, "edge"),
    "pad_sequence": _pad_sequence,
    "tile": lambda a, d: mx.tile(a, tuple(d)),
    "repeat": lambda a, *d: mx.tile(a, tuple(d[0]) if len(d) == 1 and isinstance(d[0], (list, tuple)) else tuple(d)),
    # PT-AL-i: aten.repeat_interleave (self_int / self_Tensor / .Tensor
    # overloads) and aten.roll's dims=[] schema default.
    "repeat_interleave": _repeat_interleave,
    "movedim": lambda a, src, dst: mx.moveaxis(a, src, dst),
    "moveaxis": lambda a, src, dst: mx.moveaxis(a, src, dst),
    "swapaxes": lambda a, d0, d1: mx.swapaxes(a, d0, d1),
    "flip": _flip, "rot90": _rot90,
    "abs": mx.abs,
    "maximum": mx.maximum, "minimum": mx.minimum, "fmax": mx.maximum, "fmin": mx.minimum,
    "floor": mx.floor, "ceil": mx.ceil, "round": mx.round, "floor_divide": mx.floor_divide,
    # PT-AL-k: misc math — full-spelling op names, the in-place
    # variants of elementwise ops (result dtype equals the input dtype,
    # so they map straight like expm1_), nan_to_num, hypot, gcd/lcm
    # (unrolled euclid), and i0 (unrolled power series).
    "divide": lambda a, b, *k: _ar(_mx(a) / _mx(b)),
    "multiply": lambda a, b, *k: _ar(_mx(a) * _mx(b)),
    "subtract": lambda a, b, alpha=1, *k: _alpha_arith(a, b, alpha, -1),
    "pow_": lambda a, b: mx.power(_mx(a), _mx(b)),
    "sqrt_": mx.sqrt, "rsqrt_": mx.rsqrt, "exp_": mx.exp, "log_": mx.log,
    "log1p_": _log1p,
    "neg_": lambda a: -a,
    "abs_": mx.abs, "sign_": mx.sign,
    "floor_": mx.floor, "ceil_": mx.ceil, "round_": mx.round,
    "clip_": lambda a, min=None, max=None: mx.clip(a, _mx(min) if min is not None else -float("inf"), _mx(max) if max is not None else float("inf")),
    "remainder_": lambda a, b, *k: _ar(_mx(a) % _mx(b)),
    "sigmoid_": mx.sigmoid, "tanh_": mx.tanh, "erf_": mx.erf,
    "i0": _i0, "i0_": _i0,
    "xlogy_": _xlogy,
    "nan_to_num": lambda a, nan=0.0, posinf=None, neginf=None: mx.nan_to_num(
        _mx(a), nan=nan, posinf=posinf, neginf=neginf),
    "nan_to_num_": lambda a, nan=0.0, posinf=None, neginf=None: mx.nan_to_num(
        _mx(a), nan=nan, posinf=posinf, neginf=neginf),
    "hypot": _hypot,
    "gcd": _gcd, "lcm": _lcm,
    "gcd_": lambda a, b: _inplace_result(_gcd(a, b), a),
    "lcm_": lambda a, b: _inplace_result(_lcm(a, b), a),
    "negative": mx.negative, "isnan": mx.isnan, "isinf": mx.isinf,
    "isposinf": mx.isposinf, "isneginf": mx.isneginf,
    # aten.sign/sgn: sign(0)=0, sign(NaN)=0 (sign-bit extraction); mx.sign
    # matches.
    "sign": mx.sign,
    "sgn": mx.sign,
    "isfinite": lambda a: mx.logical_not(mx.isinf(a)),
    "linspace": lambda s, e, n, **k: mx.linspace(s, e, n).astype(_q71_dt(k, mx.float32)),
    "arange": lambda *a, **k: _arange(*a, **k),
    "eye": lambda n, m=None, **k: (mx.eye(n, m) if m else mx.eye(n)).astype(_q71_dt(k, mx.float32)),
    "ge": lambda a, b: mx.greater_equal(_mx(a), _mx(b)),
    "le": lambda a, b: mx.less_equal(_mx(a), _mx(b)),
    "greater": lambda a, b: mx.greater(_mx(a), _mx(b)),
    "less": lambda a, b: mx.less(_mx(a), _mx(b)),
    "logical_and": lambda a, b: mx.logical_and(_mx(a), _mx(b)),
    "bitwise_and": lambda a, b: _bitwise_or_logical(a, b, mx.bitwise_and, mx.logical_and),
    "bitwise_or": lambda a, b: _bitwise_or_logical(a, b, mx.bitwise_or, mx.logical_or),
    "bitwise_xor": lambda a, b: _bitwise_or_logical(a, b, mx.bitwise_xor, mx.bitwise_xor),
    "and_": lambda a, b: _bitwise_or_logical(a, b, mx.bitwise_and, mx.logical_and),
    "bitwise_and_": lambda a, b: _inplace_result(_bitwise_or_logical(a, b, mx.bitwise_and, mx.logical_and), a),
    "or_": lambda a, b: _bitwise_or_logical(a, b, mx.bitwise_or, mx.logical_or),
    "xor": lambda a, b: _bitwise_or_logical(a, b, mx.bitwise_xor, mx.bitwise_xor),
    "logical_or": lambda a, b: mx.logical_or(_mx(a), _mx(b)),
    "logical_not": lambda a: mx.logical_not(a),
    "invert": lambda a: mx.logical_not(a),
    # PT-AL-h: comparison/bitwise extras. Comparison/logical in-place
    # variants go through _cmp_inplace (bool result casts into the dest
    # dtype like aten); bitwise in-place keep _inplace_result.
    # Floating bitwise shifts/not are NotImplemented in aten too.
    "greater_equal": lambda a, b: mx.greater_equal(_mx(a), _mx(b)),
    "greater_equal_": lambda a, b: _cmp_inplace(
        mx.greater_equal(_mx(a), _mx(b)), a),
    "ge_": lambda a, b: _cmp_inplace(
        mx.greater_equal(_mx(a), _mx(b)), a),
    "greater_": lambda a, b: _cmp_inplace(
        mx.greater(_mx(a), _mx(b)), a),
    "less_equal": lambda a, b: mx.less_equal(_mx(a), _mx(b)),
    "less_equal_": lambda a, b: _cmp_inplace(
        mx.less_equal(_mx(a), _mx(b)), a),
    "le_": lambda a, b: _cmp_inplace(
        mx.less_equal(_mx(a), _mx(b)), a),
    "less_": lambda a, b: _cmp_inplace(
        mx.less(_mx(a), _mx(b)), a),
    "gt_": lambda a, b: _cmp_inplace(
        mx.greater(_mx(a), _mx(b)), a),
    "lt_": lambda a, b: _cmp_inplace(
        mx.less(_mx(a), _mx(b)), a),
    "eq_": lambda a, b: _cmp_inplace(
        mx.equal(_mx(a), _mx(b)), a),
    "not_equal_": lambda a, b: _cmp_inplace(
        mx.not_equal(_mx(a), _mx(b)), a),
    "logical_xor": lambda a, b: mx.logical_xor(_mx(a), _mx(b)),
    "logical_xor_": lambda a, b: _cmp_inplace(
        mx.logical_xor(_mx(a), _mx(b)), a),
    "logical_and_": lambda a, b: _cmp_inplace(
        mx.logical_and(_mx(a), _mx(b)), a),
    "logical_or_": lambda a, b: _cmp_inplace(
        mx.logical_or(_mx(a), _mx(b)), a),
    "logical_not_": lambda a: _cmp_inplace(
        mx.logical_not(_mx(a)), a),
    "isneginf": lambda a: mx.isneginf(_mx(a)),
    "isposinf": lambda a: mx.isposinf(_mx(a)),
    "bitwise_not": _bitwise_not,
    "bitwise_not_": lambda a: _inplace_result(_bitwise_not(a), a),
    "bitwise_left_shift": lambda a, b: _bitwise_shift(
        a, b, mx.left_shift, "bitwise_left_shift"),
    "bitwise_left_shift_": lambda a, b: _inplace_result(
        _bitwise_shift(a, b, mx.left_shift, "bitwise_left_shift"), a),
    "bitwise_right_shift": lambda a, b: _bitwise_shift(
        a, b, mx.right_shift, "bitwise_right_shift"),
    "bitwise_right_shift_": lambda a, b: _inplace_result(
        _bitwise_shift(a, b, mx.right_shift, "bitwise_right_shift"), a),
    "bitwise_or_": lambda a, b: _inplace_result(
        _bitwise_or_logical(a, b, mx.bitwise_or, mx.logical_or), a),
    "bitwise_xor_": lambda a, b: _inplace_result(
        _bitwise_or_logical(a, b, mx.bitwise_xor, mx.bitwise_xor), a),
    # PT-AL-j: sign/copysign family — signbit/copysign/nextafter read the
    # IEEE sign-magnitude int view so -0.0 and -NaN keep aten semantics;
    # frexp normalizes subnormals through a 2^25 scale; heaviside takes
    # the values arg at x==0.
    "sgn_": mx.sign,
    "signbit": _signbit,
    "heaviside": _heaviside, "heaviside_": _heaviside,
    "copysign": _copysign, "copysign_": _copysign,
    "frexp": _frexp,
    "ldexp": _ldexp,
    "nextafter": _nextafter, "nextafter_": _nextafter,
    "positive": lambda a: _mx(a),
    "fix": lambda a: mx.trunc(_mx(a)),
    "absolute": mx.abs, "absolute_": mx.abs,
    "clamp": lambda a, min=None, max=None: mx.clip(a, _mx(min) if min is not None else -float("inf"), _mx(max) if max is not None else float("inf")),
    "clamp_": lambda a, min=None, max=None: mx.clip(a, _mx(min) if min is not None else -float("inf"), _mx(max) if max is not None else float("inf")),
    "clip": lambda a, min=None, max=None: mx.clip(a, _mx(min) if min is not None else -float("inf"), _mx(max) if max is not None else float("inf")),
    "clamp_min": lambda a, min: mx.maximum(a, _mx(min)),
    "clamp_min_": lambda a, min: mx.maximum(a, _mx(min)),
    "clamp_max": lambda a, max: mx.minimum(a, _mx(max)),
    "clamp_max_": lambda a, max: mx.minimum(a, _mx(max)),
    "rsub": _rsub,
    "sub_": _sub_inplace,
    "sub_.Tensor": _sub_inplace,
    "masked_fill": lambda a, m, v: mx.where(_bool_mask(m, "aten.masked_fill"), v, a),
    "masked_fill_": lambda a, m, v: mx.where(_bool_mask(m, "aten.masked_fill_"), v, a),
    # order-stats / set family (piece 15)
    "sort": _sort,
    "argsort": _argsort,
    "msort": _msort,
    "median": _median,
    "median.dim": _median,
    "nanmedian": _nanmedian,
    "nanmedian.dim": _nanmedian,
    "aminmax": _aminmax,
    "searchsorted": _searchsorted,
    "bucketize": _bucketize,
    "_unique": _unique,
    "_unique2": _unique2,
    "unique": _unique_torch,
    "unique_consecutive": _unique_consecutive,
    "cumsum": _cumsum,
    "cumprod": _cumprod,
    "cummax": _cummax,
    "cummin": _cummin,
    "affine_grid_generator": _affine_grid,
    "grid_sampler_2d": _grid_sampler,
    "grid_sampler_3d": _grid_sampler,
    "segment_reduce": _segment_reduce,
    "unique_dim": _unique_dim,
    "adaptive_max_pool2d": _adaptive_max_pool,
    "adaptive_max_pool3d": _adaptive_max_pool,
    "max_pool3d_with_indices": lambda a, *ar, **kw: _max_pool_nd(a, *ar, return_indices=True, **kw),
    "avg_pool3d": _avg_pool_nd,
    "fractional_max_pool2d": _fractional_max_pool2d,
    "max_unpool2d": _max_unpool,
    "max_unpool3d": _max_unpool,
    "std": _std, "var": _var, "var_mean": _var_mean, "std_mean": _std_mean,
    "roll": _roll,
    "log_softmax": lambda a, dim=-1, dtype=None, **k: _log_softmax_fwd(a, dim, dtype=dtype),
    "_log_softmax": _log_softmax_fwd,
    "_log_softmax_backward_data": _log_softmax_bwd,
    "normalize": lambda x, p=2, dim=1, eps=1e-12: x / mx.maximum(mx.sum(mx.power(mx.abs(x), p), axis=dim, keepdims=True), eps),
    "norm": _pnorm,
    # PT-NORM-b: the linalg norm family (normalization, grad clipping)
    "linalg_vector_norm": lambda a, ord=2, dim=None, keepdim=False, *, dtype=None: _linalg_vector_norm(a, ord, dim, keepdim, dtype),
    "linalg_norm": lambda a, ord=None, dim=None, keepdim=False, *, dtype=None: _linalg_norm(a, ord, dim, keepdim, dtype),
    # PT-PAIR-a: pairwise distances used in metric learning.
    "cdist": lambda a, b, p=2.0, compute_mode=None: _cdist(a, b, p, compute_mode),
    "pdist": lambda a, p=2.0: _pdist(a, p),
    "rms_norm": lambda a, ns, w=None, eps=None: mx.fast.rms_norm(a, _mx(w) if w is not None else None, eps if eps is not None else 1e-6),
    # aten.cosine_similarity clamps each l2 norm at eps separately, not
    # their product (device-checked against torch 2.15 CPU).
    "cosine_similarity": lambda x1, x2, dim=1, eps=1e-8: mx.sum(_mx(x1) * _mx(x2), axis=dim) / (_l2_clamped(x1, dim, eps) * _l2_clamped(x2, dim, eps)),
    "embedding": _embedding_any,
    "all": lambda a, dim=None, keepdim=False: mx.all(a, axis=tuple(dim) if isinstance(dim, (list, tuple)) else dim, keepdims=keepdim),
    "any": lambda a, dim=None, keepdim=False: mx.any(a, axis=tuple(dim) if isinstance(dim, (list, tuple)) else dim, keepdims=keepdim),
    "count_nonzero": lambda a, dim=None: mx.sum((a != 0).astype(mx.int32), axis=dim),
    "empty": lambda *a, **k: mx.zeros(_shape_of(a, k), dtype=_q71_dt(k, mx.float32)),
    "empty_like": lambda a, **k: mx.zeros(a.shape, dtype=_q71_dt(k, _mx(a).dtype)),
    "new_zeros": lambda a, s, **k: mx.zeros(tuple(s), dtype=_q71_dt(k, _mx(a).dtype)),
    "new_ones": lambda a, s, **k: mx.ones(tuple(s), dtype=_q71_dt(k, _mx(a).dtype)),
    "new_empty": lambda a, s, **k: mx.zeros(tuple(s), dtype=_q71_dt(k, _mx(a).dtype)),
    "new_full": lambda a, s, v, **k: mx.full(tuple(s), v, dtype=_q71_dt(k, _mx(a).dtype)),
    "scalar_tensor": lambda v, **k: mx.array(v, _q71_dt(k, mx.int64 if type(v) is int else None)),
    "tensor": lambda d, **k: _tensor(d, **k),
    "as_tensor": lambda d, **k: _mx(d),
    "einsum_fn": mx.einsum,
    "_local_scalar_dense": _local_scalar_dense,
    "Float": _float_scalar,
    "index_reduce": _index_reduce,
    "index_reduce_": lambda a, *r, **k: _inplace_result(_index_reduce(a, *r, **k), a),
    "nansum": _nansum,
    "nanmean": _nanmean,
    "dist": _dist,
    "to_dense": lambda a, dtype=None, **k: _to_dense(a, dtype),
    "zero": lambda a: mx.zeros_like(_mx(a)),
    "zero_": lambda a: mx.zeros_like(_mx(a)),
    "fill": _fillv,
    "fill_": lambda a, v: _inplace_result(_fillv(a, v), a),
    "trunc": lambda a: mx.trunc(_mx(a)),
    "trunc_": lambda a: _inplace_result(mx.trunc(_mx(a)), a),
    "fix": lambda a: mx.trunc(_mx(a)),
    "fix_": lambda a: _inplace_result(mx.trunc(_mx(a)), a),
    "linalg_lu_solve": _lu_solve_ex,
    "linalg_polar": _polar,
    "linalg_matrix_sqrth": _matrix_sqrth,
}

def _cast_back(upd, dst):
    # In-place comparison contract: the bool result casts into the
    # destination dtype unconditionally (float dest gets 0.0/1.0), and
    # the broadcast result may not grow the destination shape.
    dst = _mx(dst)
    if tuple(upd.shape) != tuple(dst.shape):
        _raise(f"in-place result shape {tuple(upd.shape)} vs dest {tuple(dst.shape)}")
    return upd.astype(dst.dtype)

# aten `foo_` in-place aliases for ops already lowered above. The value
# is the base op under torch's in-place cast-back contract; the build
# loop's _INPLACE_SPECS branch models the mutation by writing the result
# back into env[n.args[0]] (and any same-storage placeholder alias).
_INPLACE_SPECS = {
    "addbmm_": lambda a, *r, **k: _inplace_result(_FUNC_SPECS["addbmm"](a, *r, **k), a),
    "addcdiv_": lambda a, *r, **k: _inplace_result(_FUNC_SPECS["addcdiv"](a, *r, **k), a),
    "addcmul_": lambda a, *r, **k: _inplace_result(_FUNC_SPECS["addcmul"](a, *r, **k), a),
    "addmm_": lambda a, *r, **k: _inplace_result(_FUNC_SPECS["addmm"](a, *r, **k), a),
    "addmv_": lambda a, *r, **k: _inplace_result(_FUNC_SPECS["addmv"](a, *r, **k), a),
    "baddbmm_": lambda a, *r, **k: _inplace_result(_FUNC_SPECS["baddbmm"](a, *r, **k), a),
    "cos_": lambda a: _inplace_result(mx.cos(a), a),
    "cumsum_": lambda a, dim, dtype=None: _inplace_result(mx.cumsum(a, axis=dim), a),
    "div_": lambda a, b, *k: _inplace_result(_ar(_mx(a) / _mx(b)), a),
    "floor_divide_": lambda a, b, *k: _inplace_result(mx.floor_divide(_mx(a), _mx(b)), a),
    "gelu_": lambda a, approximate="none": _inplace_result(_FUNC_SPECS["gelu"](a, approximate), a),
    "mish_": lambda a: _inplace_result(_mish(a), a),
    "ne_": lambda a, b: _cast_back(mx.not_equal(_mx(a), _mx(b)), a),
    "negative_": lambda a: _inplace_result(mx.negative(a), a),
    "silu_": lambda a: _inplace_result(a * mx.sigmoid(a), a),
    "sin_": lambda a: _inplace_result(mx.sin(a), a),
    "tril_": lambda a, diagonal=0: _inplace_result(mx.tril(a, diagonal), a),
    "triu_": lambda a, diagonal=0: _inplace_result(mx.triu(a, diagonal), a),
    "true_divide_": lambda a, b, *k: _inplace_result(_ar(_mx(a) / _mx(b)), a),
    "unsqueeze_": lambda a, dim: mx.expand_dims(a, axis=dim),
}
_FUNC_SPECS.update(_INPLACE_SPECS)

def _raise(name):
    raise NotImplementedError(name)

def _q71_dt(k, default=None):
    # Producer dtype kwarg: torch dtypes must map through _MX_DT; an
    # unknown dtype raises by name instead of silently falling back to
    # the default (Q-71 sweep contract, same shape as the reductions).
    tdtype = k.get("dtype")
    if tdtype is None:
        return default
    if tdtype not in _MX_DT:
        return _raise(f"dtype {tdtype}")
    return _MX_DT[tdtype]

FUNC_TABLE = {}
_FN_SOURCES = [torch, F, torch.special, operator]

def _resolve(dotted):
    parts = dotted.split(".")
    obj = globals()[parts[0]]
    for part in parts[1:]:
        obj = getattr(obj, part)
    return obj

def _bd_inner(tgt, args, kwargs):
    """Resolve torch.nn.functional.boolean_dispatch.<locals>.fn wrappers
    (F.max_pool2d's return_indices arm and friends) to the inner torch
    function the call actually selects, so table lookups can hit; returns
    the wrapper unchanged when the closure cannot be read."""
    if not getattr(tgt, "__qualname__", "").startswith("boolean_dispatch"):
        return tgt
    try:
        nv = inspect.getclosurevars(tgt).nonlocals
        aname, aidx = nv.get("arg_name"), nv.get("arg_index")
        use_true = False
        if aname and aname in kwargs:
            use_true = bool(kwargs[aname])
        elif isinstance(aidx, int) and 0 <= aidx < len(args):
            use_true = bool(args[aidx])
        inner = nv.get("if_true" if use_true else "if_false")
        return inner if inner is not None else tgt
    except Exception:
        return tgt

def _build_func_table():
    candidates = []
    for fn_name, lowering in _FUNC_SPECS.items():
        if fn_name in ("embedding", "batch_norm"):
            continue  # specs are aten order; python-order names map explicitly below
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
        ("torch.nn.functional.batch_norm", lambda x, rm, rv, w=None, b=None, training=False, momentum=0.1, eps=1e-5: _bn3(x, w, b, rm, rv, training, momentum, eps)[0]),
        ("torch.batch_norm", _FUNC_SPECS["batch_norm"]),
        ("torch.nn.functional.embedding", _embedding_any),
        ("torch.embedding", _embedding),
        ("operator.getitem", lambda t, i: t[i]),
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
# dotted-name resolve only covers torch attrs; operator.* objects register directly
FUNC_TABLE[operator.iadd] = _FUNC_SPECS["add"]
FUNC_TABLE[operator.isub] = _FUNC_SPECS["sub"]
FUNC_TABLE[torch.ops.aten.sub_.Tensor] = _FUNC_SPECS["sub_.Tensor"]
FUNC_TABLE[torch.rsub] = _FUNC_SPECS["rsub"]

# name-keyed fallback: dynamo may reference e.g. torch._C._VariableFunctions.matmul
# which is a different object than torch.matmul
FUNC_TABLE_BY_NAME = {}
for _fn, _low in FUNC_TABLE.items():
    FUNC_TABLE_BY_NAME.setdefault(getattr(_fn, "__name__", ""), _low)

# F.unfold/F.fold (nn.Unfold/nn.Fold) are the im2col/col2im pair — spec-name
# resolution bound F.unfold to Tensor.unfold's lowering, so the objects are
# re-bound here; BY_NAME["unfold"] then holds _im2col via F.unfold's
# __name__, which is wrong for aten.unfold targets, so it is set back.
FUNC_TABLE[F.unfold] = _FUNC_SPECS["im2col"]
FUNC_TABLE[F.fold] = _FUNC_SPECS["col2im"]
FUNC_TABLE_BY_NAME["unfold"] = _FUNC_SPECS["unfold"]
FUNC_TABLE_BY_NAME["im2col"] = _FUNC_SPECS["im2col"]
FUNC_TABLE_BY_NAME["col2im"] = _FUNC_SPECS["col2im"]

# ops that produce arrays from scalars/shapes — lower even with no mx inputs
_PRODUCERS = {"arange", "zeros", "ones", "full", "empty", "eye", "linspace",
              "logspace",
              "tensor", "zeros_like", "ones_like", "full_like", "empty_like",
              "rand", "randn", "randint", "randperm", "new_zeros", "new_ones",
              "new_empty", "new_full", "scalar_tensor", "hann_window",
              "tril_indices", "triu_indices",
              "empty_strided", "empty_permuted"}

# sampling ops: mx.compile would trace an mx.random draw once and replay
# it, and mx.random cannot honor torch's RNG contract anyway — the family
# deliberately falls back to torch (see the note above _FUNC_SPECS); this
# guard keeps a future re-lowering out of the compiled path
_SAMPLERS = {"uniform", "normal", "cauchy", "exponential", "geometric",
             "log_normal"}

# ops that must never CPU-fallback: lower even when upstream nodes produced
# torch tensors (e.g. pool bwd behind an unlowered conv/bn backward), and
# cheap elementwise binops whose sampled forms can arrive with scalar-only
# args (aten.mul.default(2, 3) style — no mx input to trip has_mx)
# tensor-rearrangement ops: dtype-exact in mx, so their args convert with
# the exact bf16 view instead of the arithmetic-op fallback-to-CPU path
_EXACT_BF16 = {"hstack", "vstack", "dstack", "column_stack", "row_stack"}

_ALWAYS_LOWER = {"hstack", "vstack", "dstack", "column_stack", "row_stack",
                 "max_pool2d", "max_pool2d_with_indices",
                 "quantile", "nanquantile", "diagonal", "trace",
                 "max_pool2d_with_indices_backward", "avg_pool2d",
                 "avg_pool2d_backward", "adaptive_avg_pool2d",
                 "_adaptive_avg_pool2d", "adaptive_avg_pool2d_backward",
                 "_adaptive_avg_pool2d_backward", "convolution_backward",
                 "threshold_backward", "native_batch_norm_backward",
                 "Float",
                 "add", "sub", "mul", "div", "truediv", "true_divide",
                 "remainder", "xlogy", "special_xlog1py", "relu", "relu_",
                 # comparison ops: the aten .default overloads are
                 # (Scalar, Scalar) -> bool — no mx operand, same gate as
                 # the scalar arith forms above.
                 "eq", "ne", "lt", "le", "gt", "ge"}

# aten.* OpOverload name table (same lowerings, keyed by opname)
ATEN_TABLE = {name: f for name, f in _FUNC_SPECS.items()}
ATEN_TABLE["aten.rsub.Scalar"] = _FUNC_SPECS["rsub"]
ATEN_TABLE["aten.rsub.Tensor"] = _FUNC_SPECS["rsub"]
ATEN_TABLE["aten.index_put"] = _FUNC_SPECS["index_put"]
ATEN_TABLE["aten.index_put_"] = _FUNC_SPECS["index_put_"]
ATEN_TABLE["aten.index_add"] = _FUNC_SPECS["index_add"]
ATEN_TABLE["aten.index_add_"] = _FUNC_SPECS["index_add_"]
ATEN_TABLE["aten.index_add.Tensor"] = _FUNC_SPECS["index_add"]
ATEN_TABLE["aten.index_copy"] = _FUNC_SPECS["index_copy"]
ATEN_TABLE["aten.index_copy_"] = _FUNC_SPECS["index_copy_"]
ATEN_TABLE["aten.index_fill.int"] = _FUNC_SPECS["index_fill"]
ATEN_TABLE["aten.index_fill_.int"] = _FUNC_SPECS["index_fill_"]
ATEN_TABLE["aten.index_fill.Tensor"] = _FUNC_SPECS["index_fill"]
ATEN_TABLE["aten.index_fill_.Tensor"] = _FUNC_SPECS["index_fill_"]
ATEN_TABLE["aten.copysign.Scalar"] = _FUNC_SPECS["copysign"]
ATEN_TABLE["aten.copysign_.Scalar"] = _FUNC_SPECS["copysign_"]
ATEN_TABLE["aten.isin.Tensor_Scalar"] = _FUNC_SPECS["isin"]
ATEN_TABLE["aten.isin.Scalar_Tensor"] = _FUNC_SPECS["isin"]
ATEN_TABLE["_native_batch_norm_legit"] = _FUNC_SPECS["native_batch_norm"]
# aten.embedding is (weight, indices): F.embedding is (input, weight).
ATEN_TABLE["embedding"] = _embedding_any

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

# In-place dunder math methods (x += y comes through as call_method
# "__iadd__"): the trailing-underscore rule misses them, the leading "__"
# guard drops them, but they mutate args[0] and return the tensor itself.
_INPLACE_DUNDERS = frozenset((
    "__iadd__", "__isub__", "__imul__", "__itruediv__", "__ifloordiv__",
    "__imod__", "__ipow__", "__ilshift__", "__irshift__", "__iand__",
    "__ior__", "__ixor__", "__imatmul__",
))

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
            tdt = kwargs.get("dtype")
            if tdt is not None and tdt not in _MX_DT:
                return _raise(f"{name} dtype {tdt}")
            dt = _MX_DT[tdt] if tdt is not None else obj.dtype
            if name == "new_full" and len(args) < 2:
                args = (kwargs["size"], args[0] if args else kwargs["fill_value"])
            shape = tuple(args[0] if args else kwargs["size"])
            if name == "new_ones":
                return mx.ones(shape, dtype=dt), True
            if name == "new_full":
                return mx.full(shape, args[1], dtype=dt), True
            return mx.zeros(shape, dtype=dt), True
        if name in ("cpu", "detach", "type", "cuda"):
            return obj, True
        if name == "to":
            dt = next((a for a in args if isinstance(a, torch.dtype)), kwargs.get("dtype"))
            if dt is not None and dt not in _MX_DT:
                return _raise(f"to dtype {dt}")
            mdt = _MX_DT[dt] if dt is not None else obj.dtype
            return obj if mdt == obj.dtype else obj.astype(mdt), True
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
    strided = _strided_nodes(gm.graph.nodes)
    refused = _refused_nodes(gm.graph.nodes, strided)
    _nprof = os.environ.get("MV_NODE_PROF")
    if _nprof:
        stats["node_ms"] = {}
        import time as _nt

    def resolve(a, env):
        if isinstance(a, torch.fx.Node):
            return env[a]
        if isinstance(a, (tuple, list, torch.fx.immutable_collections.immutable_list)):
            return type(a)(resolve(x, env) for x in a)
        return a

    def _deep_mx(v, exact_bf16=False):
        if isinstance(v, torch.Tensor):
            if exact_bf16:
                return _mx(v)  # rearrangement ops are dtype-exact: the
                # uint16 view keeps bf16 exact where mx.array(numpy) fails
            return mx.array(v.detach().cpu().numpy())
        if isinstance(v, (tuple, list)):
            return type(v)(_deep_mx(x, exact_bf16) for x in v)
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
            if _nprof:
                _t0 = _nt.perf_counter()

            def _tick(nm):
                if _nprof:
                    stats["node_ms"][nm] = stats["node_ms"].get(nm, 0.0) + (_nt.perf_counter() - _t0) * 1e3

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
                _tick("get_attr")
                continue
            if (node.target is operator.getitem or name == "getitem") and node not in refused:
                try:
                    if isinstance(args[0], mx.array) and _has_bool_index(args[1]):
                        raise ValueError("a bool index tensor is a mask in aten; the gather path reads it as 0/1")
                    env[node] = args[0][_coerce_index(args[1])]
                    stats["glue"].append("getitem")
                    _tick("getitem")
                    continue
                except Exception as e:
                    # Mixed-domain getitem (torch source, mlx index): coerce the
                    # indexable side to mx when any operand lives there.
                    if has_mx((args[0], args[1])) and not _has_bool_index(args[1]):
                        try:
                            env[node] = _mx(args[0])[_deep_mx(_coerce_index(args[1]))]
                            stats["glue"].append("getitem")
                            _tick("getitem")
                            continue
                        except Exception:
                            pass
                    log.info("LOWER-FAIL	getitem	%s", e)

            val = None
            on_mlx = False
            if node.op == "call_function":
                tgt = _bd_inner(node.target, args, kwargs)
                tn = getattr(tgt, "__name__", "")
                lowering = (FUNC_TABLE.get(tgt)
                            or FUNC_TABLE_BY_NAME.get(tn)
                            or FUNC_TABLE_BY_NAME.get(tn.lstrip("_"))
                            or ATEN_TABLE.get(name))
                is_producer = (getattr(node.target, "__name__", "") in _PRODUCERS
                               or getattr(node.target, "__name__", "") in _ALWAYS_LOWER
                               or name in _PRODUCERS
                               or name in _ALWAYS_LOWER)
                if node in refused:
                    lowering = None
                if lowering is not None and (has_mx(args) or is_producer):
                    try:
                        # aten.<op>.out: the out kwarg is write-only for the
                        # lowering - strip it, then rebind the out arg's env
                        # entry to the computed value (the in-place convention
                        # the "_" ops use on node.args[0]).
                        out_node = None
                        lkw = kwargs
                        # overload spellings: aten.mul.out, aten.sum.IntList_out
                        if str(node.target).rsplit(".", 1)[-1].endswith("out"):
                            out_node = node.kwargs.get("out")
                            lkw = {k: v for k, v in kwargs.items() if k != "out"}
                        val = lowering(*_deep_mx(args, name in _EXACT_BF16), **{k: _deep_mx(v) for k, v in lkw.items()})
                        if isinstance(out_node, torch.fx.Node):
                            env[out_node] = val
                        elif torch.is_tensor(out_node):
                            # aten *.out resizes the out buffer before copying;
                            # a baked `out=torch.empty(0)` reaches here with no
                            # elements, so copy_ alone would raise. resize_
                            # first - and keep on_mlx False until the write-back
                            # lands so a raise here falls back to torch instead
                            # of recording LOWERED with out left unwritten.
                            tv = _torch(val)
                            if tuple(out_node.shape) != tuple(tv.shape):
                                out_node.resize_(tv.shape)
                            out_node.copy_(tv)
                        on_mlx = True
                        # d-review: an in-place ATen op (masked_fill_, add_, ...)
                        # must mutate the graph's input placeholder, so later
                        # nodes - and an output that returns the placeholder -
                        # see the filled values, matching torch.
                        if name.endswith("_") and node.args \
                                and isinstance(node.args[0], torch.fx.Node):
                            env[node.args[0]] = val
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
                    _tick(name)
                    continue
            elif node.op == "call_method":
                if node in refused:
                    val, on_mlx = None, False
                else:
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
            # In-place ATen ops mutate args[0] on the CPU path too: the torch
            # call writes the tensor in place, but env[args[0]] still holds
            # the pre-mutation array without this writeback, so a later node
            # (or an output returning the placeholder) reads stale data.
            # Same predicate as the lowered branch; dunder indexing ops are
            # out (getitem does not mutate; setitem returns None, not the
            # tensor). In-place dunder math ops return the mutated tensor.
            if (node.op in ("call_function", "call_method")
                    and node.args and isinstance(node.args[0], torch.fx.Node)
                    and (name.endswith("_") and not name.startswith("__")
                         or name in _INPLACE_DUNDERS)):
                env[node.args[0]] = val
            if _DBG_ENV is not None:
                _DBG_ENV[node] = val
            _tick(name)
        return None

    return run, stats

def _eager_run(gm, return_all_outputs=False):
    run, stats = make_executor(gm)
    run._mlx_stats = stats
    return run

def _boxed(runner):
    """aot_autograd's runtime passes the inputs flat (some paths boxed as
    one list). Normalize to *args for the executor, which consumes one
    positional per placeholder."""
    def call(*inputs):
        flat = inputs
        if (len(inputs) == 1 and isinstance(inputs[0], (list, tuple))
                and not isinstance(inputs[0], mx.array)
                and all(isinstance(i, (torch.Tensor, mx.array))
                        for i in inputs[0])):
            flat = tuple(inputs[0])
        return runner(*flat)

    call._boxed_call = True
    return call

@torch._dynamo.register_backend(name="mlx_vulkan")
def mlx_vulkan_backend(gm: torch.fx.GraphModule, example_inputs, _dt=None,
                       return_all_outputs=False):
    if os.environ.get("MLX_VK_EAGER"):
        return _eager_run(gm)
    _record_artifact(gm)
    try:
        run_c = make_compiled_executor(gm, dt=_dt,
                                       return_all_outputs=return_all_outputs)
    except Exception as e:
        log.warning("compiled executor setup failed: %s", e)
        return _eager_run(gm, return_all_outputs)
    holder = {"run": None}

    def guarded(*args):
        if holder["run"] is None:
            try:
                out = run_c(*args)
            except Exception as e:
                log.warning("compiled executor failed (%s); falling back to eager", e,
                            exc_info=True)
                holder["run"] = _eager_run(gm)
            else:
                holder["run"] = run_c
                return out
        return holder["run"](*args)

    guarded._mlx_stats = run_c._mlx_stats
    guarded.return_all_outputs = return_all_outputs
    return guarded

# Training variant: AOTAutograd splits fwd/bwd and compiles both subgraphs
# through the same lowering tables, so *_backward aten nodes lower to mx
# (aten.convolution_backward -> transposed conv + batch->groups conv via
# mx.conv_general; pools fwd+bwd). Use for train graphs:
# backend="mlx_vulkan_train". Kept a separate name: aot functionalizes
# input mutations, which the decode state machinery in
# make_compiled_executor does not model.
def _aot_compiler(gm, example_inputs):
    try:
        from torch._functorch._aot_autograd.utils import make_boxed_func
    except ImportError:
        from functorch.compile import make_boxed_func
    # Training defaults to fp32: bf16 grads drift the loss vs CPU. Explicit
    # MV_DT still overrides. MV_AOT_EAGER=1 forces the per-node interpreter
    # (A/B against the compiled executor).
    run = (_eager_run(gm) if os.environ.get("MV_AOT_EAGER")
           else mlx_vulkan_backend(gm, example_inputs,
                                   _dt=None if os.environ.get("MV_DT") else mx.float32))

    def unboxed(*args):
        # aot's bw runtime may deliver the arg list nested one level deep
        while len(args) == 1 and isinstance(args[0], (list, tuple)):
            args = tuple(args[0])
        return run(*args)

    return make_boxed_func(unboxed)

try:
    from torch._dynamo.backends.common import aot_autograd
    torch._dynamo.register_backend(name="mlx_vulkan_train")(
        aot_autograd(fw_compiler=_aot_compiler,
                     bw_compiler=_aot_compiler,
                     inference_compiler=_aot_compiler))
except Exception as e:
    log.warning("mlx_vulkan_train backend unavailable: %s", e)

# ================= compiled executor (v2) ==========# Whole-graph lazy lowering wrapped in mx.compile. Cache mutations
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
        if not str(p.target).startswith(("G_", "L_self_", "l_self_")):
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
        nm[n] = getattr(n.target, "__name__", None) or _opname(n)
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

def _fuse_rope(nodes):
    """HF NeoX-style rotary: add(mul(x, cos), mul(cat(neg(x[h:]), x[:h]), sin))
    -> mx.fast.rope(x, 2h, traditional=False, base=theta, offset=pos0).

    Only fuses when the cos/sin operands provably come from cos()/sin() nodes
    (optionally scaled by a python-float attention scaling). Returns
    (skip, fused) where fused[add_node] = (x_node, half_dim, out_scale).
    """
    nm = {n: getattr(n.target, "__name__", None) or _opname(n) for n in nodes}

    def _slice_get(n):
        # only a slice on the LAST axis (preceded by Ellipsis/full slices)
        if nm.get(n) != "getitem" or len(n.args) != 2:
            return None
        idx = n.args[1]
        if not isinstance(idx, tuple):
            idx = (idx,)
        # last-axis slice is only provable via Ellipsis (x[..., h:]): a bare
        # x[:h] is a one-element index on axis 0, and x[:, :h] slices axis 1;
        # without the tensor's ndim neither can be distinguished.
        if not idx or Ellipsis not in idx or not isinstance(idx[-1], slice):
            return None
        if any(s is not Ellipsis and s != slice(None) for s in idx[:-1]):
            return None
        sl = idx[-1]
        if sl.step is not None:
            return None
        return n.args[0], sl.start, sl.stop

    def _rot_src(cat):
        if nm.get(cat) != "cat":
            return None
        seq = cat.args[0]
        dim = cat.kwargs.get("dim", cat.args[1] if len(cat.args) > 1 else -1)
        if dim != -1 or not (isinstance(seq, (tuple, list)) and len(seq) == 2):
            return None
        nneg, x1 = seq
        if nm.get(nneg) != "neg" or not nneg.args:
            return None
        g2, g1 = _slice_get(nneg.args[0]), _slice_get(x1)
        if not g1 or not g2 or g1[0] is not g2[0]:
            return None
        if (g1[1] in (0, None) and isinstance(g2[1], int) and g2[1] > 0
                and g2[1] == g1[2] and g2[2] is None):
            return g1[0], g2[1], {cat, nneg, x1, nneg.args[0]}
        return None

    _THIN = ("unsqueeze", "to", "contiguous", "detach", "float")

    def _trig_root(a, want):
        # unsqueeze/cast*(trig | mul(trig, scalar)) -> (node, scale)
        while (nm.get(a) in _THIN
               and a.args and isinstance(a.args[0], torch.fx.Node)):
            a = a.args[0]
        if nm.get(a) == want:
            return a, 1.0
        if nm.get(a) == "mul" and len(a.args) == 2:
            for t, sc in ((a.args[0], a.args[1]), (a.args[1], a.args[0])):
                if nm.get(t) == want and isinstance(sc, (int, float)):
                    return t, float(sc)
        return None, None

    def _thin_root(a):
        while (nm.get(a) in _THIN
               and a.args and isinstance(a.args[0], torch.fx.Node)):
            a = a.args[0]
        return a

    fused = {}
    for n in nodes:
        if nm.get(n) != "add" or len(n.args) != 2:
            continue
        for m_cos, m_sin in ((n.args[0], n.args[1]), (n.args[1], n.args[0])):
            if nm.get(m_cos) != "mul" or nm.get(m_sin) != "mul":
                continue
            cat = next((a for a in m_sin.args
                        if isinstance(a, torch.fx.Node) and nm.get(a) == "cat"), None)
            rot = _rot_src(cat) if cat is not None else None
            if not rot:
                continue
            x_rot, half, chain = rot
            # m_cos must multiply the SAME rotated tensor: mul(x, cos).
            if (len(m_cos.args) != 2 or x_rot not in m_cos.args
                    or len(m_sin.args) != 2):
                break
            sin_op = next((a for a in m_sin.args if a is not cat
                           and isinstance(a, torch.fx.Node)), None)
            cos_op = next((a for a in m_cos.args if a is not x_rot
                           and isinstance(a, torch.fx.Node)), None)
            if cos_op is None or sin_op is None:
                break
            cn, csc = _trig_root(cos_op, "cos")
            sn, ssc = _trig_root(sin_op, "sin")
            # cos and sin must share the same angle input (compared after
            # stripping transparent wrappers: dynamo may not CSE them).
            if (cn is None or sn is None or csc != ssc
                    or not cn.args or not sn.args
                    or not isinstance(cn.args[0], torch.fx.Node)
                    or not isinstance(sn.args[0], torch.fx.Node)
                    or _thin_root(cn.args[0]) is not _thin_root(sn.args[0])):
                break
            fused[n] = (x_rot, half, csc, {m_cos, m_sin} | chain)
            break
    consumers = {}
    for n in nodes:
        for a in n.args:
            if isinstance(a, torch.fx.Node):
                consumers.setdefault(a, []).append(n)
            elif isinstance(a, (tuple, list)):
                for x in a:
                    if isinstance(x, torch.fx.Node):
                        consumers.setdefault(x, []).append(n)
    skip = set()
    final = {}
    for out, (x_rot, half, csc, chain) in fused.items():
        ok = all(c in chain or c in fused
                 for x in chain - {x_rot}
                 for c in consumers.get(x, []))
        if ok:
            final[out] = (x_rot, half, csc)
            skip.update(chain)
    return skip, final

def _inplace_writeback(dst, upd):
    # torch in-place contract: the result must fit the destination shape and
    # cast back to the destination dtype (float-family -> integral is
    # rejected, and nothing casts into bool; int64 -> int8 wraps fine).
    if upd.shape != dst.shape:
        raise RuntimeError(
            "output with shape %s doesn't match the broadcast shape %s"
            % (list(dst.shape), list(upd.shape)))
    if upd.dtype != dst.dtype:
        if (dst.dtype == mx.bool_ or
                (_is_floatish_dtype(upd.dtype) and _is_integral_dtype(dst.dtype))):
            raise RuntimeError(
                "result type %s can't be cast to the desired output type %s"
                % (upd.dtype, dst.dtype))
        upd = upd.astype(dst.dtype)
    return upd

def make_compiled_executor(gm, dt=None, return_all_outputs=False):
    nodes = list(gm.graph.nodes)
    phs = [n for n in nodes if n.op == "placeholder"]
    strided = _strided_nodes(nodes)
    skip, fused = _fuse_rmsnorm(nodes)
    rskip, rfused = _fuse_rope(nodes)
    pos_ph = next((n for n in phs if "position_ids" in str(n.target)), None)
    invf_ph = next((n for n in phs if "inv_freq" in str(n.target)), None)
    _halves = {v[1] for v in rfused.values()}
    _n_invf = sum(1 for n in phs if "inv_freq" in str(n.target))
    # fuse only when every site shares one rotary width, exactly one inv_freq
    # placeholder exists (multi-theta graphs need per-site bases), and we can
    # find the position placeholder the emit needs.
    if pos_ph is None or invf_ph is None or len(_halves) != 1 or _n_invf != 1:
        rfused = {}
    else:
        skip |= rskip
    # mx.fast.rope takes base=rope_theta (this fork's freqs= is the wavelength
    # basis, not inv_freq). theta = inv_freq[1]^(-dims/2); recovered once from
    # the runtime tensor so no host sync lands inside the traced graph.
    _rope = {"base": None}
    _invf_i = phs.index(invf_ph) if invf_ph is not None else -1
    _pos_i = phs.index(pos_ph) if pos_ph is not None else -1
    _rope_half = next(iter(rfused.values()))[1] if rfused else 0
    fp32_params = {str(w.target) for _, w, _ in fused.values()}
    # embedding gathers feed the whole residual spine; keep their source weights
    # fp32 (a gather is not a GEMM and gains nothing from the bf16 cast).
    _pass = {"to", "detach", "clone", "contiguous", "view"}
    for n in nodes:
        if n.op == "call_function" and _opname(n) == "embedding" and len(n.args) > 1:
            w = n.args[1]
            while getattr(w, "op", None) == "call_method" and _opname(w) in _pass and w.args:
                w = w.args[0]
            if getattr(w, "op", None) == "placeholder":
                fp32_params.add(str(w.target))
    # same-storage, same-shape aliases only: an in-place op on a derived
    # tensor (neg/matmul/cat output, a dtype-cast result, a reshaped view)
    # does not write back to the placeholder, so it must not mark state and
    # its post-mutation value must not be written back to env[ph] either.
    _alias = {"detach", "alias", "lift_fresh", "lift_fresh_copy"}

    def _ph_of(n):
        while n is not None and n.op != "placeholder":
            if ((getattr(n.target, "__name__", None) or _opname(n)) not in _alias
                    or not getattr(n, "args", None)
                    or not isinstance(n.args[0], torch.fx.Node)):
                return None
            n = n.args[0]
        return n

    def _state_ph(t):
        # torch>=2.15 names StaticCache buffers
        # L_kwargs_past_key_values_layers_N_{keys,values,cumulative_length};
        # older dynamo lifted them as *_cache_layers_*.
        return ("_cache_layers_" in t or
                ("past_key_values" in t and
                 t.endswith(("_keys", "_values", "_cumulative_length"))))

    state_names = {str(n.target) for n in phs if _state_ph(str(n.target))}
    # cache placeholders only count as mutated state when the graph actually
    # mutates them in place; HF concat-style cache (cat -> new outputs) must not
    # replay step-1 state on later calls.
    _mutfns = (("index_copy_", "add_", "sub_", "mul_", "div_", "copy_",
                "scatter_", "index_put_", "bitwise_and_", "masked_fill_")
               + _IP_OWN + tuple(_INPLACE_SPECS))
    if not any(
            n.op == "call_method" and _opname(n) in _mutfns
            and getattr(n.args[0], "op", None)
            and (lambda p: p is not None and str(p.target) in state_names)(
                _ph_of(n.args[0]))
            for n in nodes):
        state_names = set()
    # dynamo names: G_* (older torch lifted globals) and L_self_*/l_self_*
    # (torch>=2.4 nn params/buffers) are the static weights; L_kwargs_* are
    # per-call inputs and stay dynamic.
    static_names = ({str(n.target) for n in phs
                     if str(n.target).startswith(("G_", "L_self_", "l_self_"))}
                    - state_names)
    mutated = [n for n in phs if str(n.target) in state_names]
    quant_names = _quantizable_phs(phs) if _Q_BITS else set()
    conv_static = {}
    state = {}
    holder = {}

    _dte = dt or (mx.float32
                  if return_all_outputs and not os.environ.get("MV_DT")
                  else _DT)

    def _cast(x, dt=_dte):
        return x.astype(dt) if isinstance(x, mx.array) and x.dtype != dt else x

    def build(*flat):
        env = _DBG_ENV if _DBG_ENV is not None else {}
        for n, v in zip(phs, flat):
            env[n] = _QW(*v) if str(n.target) in quant_names and isinstance(v, (tuple, list)) else v

        def res(a):
            if isinstance(a, torch.fx.Node):
                if a not in env:
                    order = []
                    for n2 in nodes:
                        order.append("%s/%s" % (n2.op, str(n2.target)[:20]))
                        if n2 is a:
                            break
                    raise KeyError("node %s (%s) target=%s not in env; the "
                                   "graph order up to it: %s"
                                   % (a, a.op, str(a.target)[:40],
                                      order[-8:]))
                return env[a]
            if isinstance(a, (tuple, list)):
                return type(a)(res(x) for x in a)
            return a

        for n in nodes:
            if n.op == "placeholder" or n in skip:
                continue
            name = (getattr(n.target, "__name__", None) or _opname(n)).split(".")[0]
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
            if n in rfused:
                xn, half, osc = rfused[n]
                _x, _p = env[xn], env[pos_ph]
                # fused rope only models [B,H,L,D] with the sequence on axis 2
                # and the rotary width covering the head dim; anything else
                # must fail loudly at trace time, not miscompile.
                if (_x.ndim != 4 or _x.shape[-1] != 2 * half
                        or _x.shape[2] != _p.shape[-1]):
                    raise RuntimeError(
                        "fused rope: unsupported layout "
                        f"x={_x.shape} pos={_p.shape} half={half}")
                r = mx.fast.rope(_x, 2 * half, traditional=False,
                                 base=_rope["base"], scale=1.0,
                                 offset=_p.reshape(-1)[0])
                env[n] = r * osc if osc != 1.0 else r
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
            if name == "index_put_":
                upd = _index_put(args[0], args[1], args[2],
                                 kwargs.get("accumulate",
                                            args[3] if len(args) > 3 else False))
                env[n.args[0]] = upd      # model in-place mutation
                _ph = _ph_of(n.args[0])
                if _ph is not None and _ph is not n.args[0]:
                    env[_ph] = upd        # same-storage alias of a state ph
                env[n] = upd
                continue
            if name == "index_copy_":
                t, dim, idx, src = args[0], args[1], args[2], args[3]
                if _has_bool_index(idx):
                    raise RuntimeError(
                        "aten.index_copy_: a bool index tensor is a mask in "
                        "aten; refused to the per-node path for torch semantics")
                if dim < 0:
                    dim += src.ndim
                if not mx.issubdtype(idx.dtype, mx.integer):
                    _raise("index_copy_: non-integral index dtype")
                if isinstance(src, mx.array) and src.dtype != t.dtype:
                    _raise("index_copy_: src dtype must match self dtype")
                sh = [1] * src.ndim
                sh[dim] = idx.shape[0] if idx.ndim else 1
                ib = mx.broadcast_to(idx.reshape(sh).astype(mx.int32), src.shape)
                upd = mx.put_along_axis(t, ib, src.astype(t.dtype), axis=dim)
                env[n.args[0]] = upd      # model in-place mutation
                _ph = _ph_of(n.args[0])
                if _ph is not None and _ph is not n.args[0]:
                    env[_ph] = upd        # same-storage alias of a state ph
                env[n] = upd
                continue
            if name in ("index_add_", "index_add"):
                t, dim, idx, src = args[0], args[1], args[2], args[3]
                alpha = kwargs.get("alpha", args[4] if len(args) > 4 else 1)
                upd = _index_add(t, dim, idx, src, alpha)
                if name.endswith("_"):
                    env[n.args[0]] = upd      # model in-place mutation
                    _ph = _ph_of(n.args[0])
                    if _ph is not None and _ph is not n.args[0]:
                        env[_ph] = upd        # same-storage alias of a state ph
                env[n] = upd
                continue
            if name in ("index_fill_", "index_fill"):
                t, dim, idx, val = args[0], args[1], args[2], args[3]
                upd = _index_fill(t, dim, idx, val)
                if name.endswith("_"):
                    env[n.args[0]] = upd      # model in-place mutation
                    _ph = _ph_of(n.args[0])
                    if _ph is not None and _ph is not n.args[0]:
                        env[_ph] = upd        # same-storage alias of a state ph
                env[n] = upd
                continue
            if name == "add_":
                alpha = kwargs.get("alpha", args[2] if len(args) > 2 else 1)
                upd = _inplace_writeback(env[n.args[0]],
                                         env[n.args[0]] + args[1] * alpha)
                env[n.args[0]] = upd
                _ph = _ph_of(n.args[0])
                if _ph is not None and _ph is not n.args[0]:
                    env[_ph] = upd        # same-storage alias of a state ph
                env[n] = upd
                continue
            if name in ("sub_", "sub_.Tensor"):
                dst = env[n.args[0]]
                alpha = kwargs.get("alpha", args[2] if len(args) > 2 else 1)
                if (dst.dtype == mx.bool_
                        or _dtype_of(args[1]) == mx.bool_):
                    raise RuntimeError(
                        "Subtraction, the `-` operator, with a bool tensor is "
                        "not supported. If you are trying to invert a mask, "
                        "use the `~` or `logical_not()` operator instead.")
                upd = _inplace_writeback(dst, dst - args[1] * alpha)
                env[n.args[0]] = upd
                _ph = _ph_of(n.args[0])
                if _ph is not None and _ph is not n.args[0]:
                    env[_ph] = upd        # same-storage alias of a state ph
                env[n] = upd
                continue
            if name in ("rsub", "rsub.Scalar") and n.op == "call_function":
                alpha = kwargs.get("alpha", args[2] if len(args) > 2 else 1)
                env[n] = _rsub(args[0], args[1], alpha)
                continue
            if name == "mul_":
                upd = _inplace_writeback(env[n.args[0]], env[n.args[0]] * args[1])
                env[n.args[0]] = upd
                _ph = _ph_of(n.args[0])
                if _ph is not None and _ph is not n.args[0]:
                    env[_ph] = upd        # same-storage alias of a state ph
                env[n] = upd
                continue
            if name == "bitwise_and_":
                upd = _inplace_result(
                    _bitwise_or_logical(env[n.args[0]], args[1], mx.bitwise_and, mx.logical_and),
                    env[n.args[0]])
                env[n.args[0]] = upd
                _ph = _ph_of(n.args[0])
                if _ph is not None and _ph is not n.args[0]:
                    env[_ph] = upd        # same-storage alias of a state ph
                env[n] = upd
                continue
            if name in _IP_OWN and isinstance(n.args[0], torch.fx.Node):
                upd = _FUNC_SPECS[name](*args, **kwargs)
                env[n.args[0]] = upd
                _ph = _ph_of(n.args[0])
                if _ph is not None and _ph is not n.args[0]:
                    env[_ph] = upd        # same-storage alias of a state ph
                env[n] = upd
                continue
            if name in _INPLACE_SPECS and isinstance(n.args[0], torch.fx.Node):
                upd = _INPLACE_SPECS[name](*args, **kwargs)
                env[n.args[0]] = upd
                _ph = _ph_of(n.args[0])
                if _ph is not None and _ph is not n.args[0]:
                    env[_ph] = upd        # same-storage alias of a state ph
                env[n] = upd
                continue
            # The aot backward graph: these ops must stay on mx or the whole
            # training step crosses to torch per node (PT-T1 speed gate).
            # Unmatched ops fall through to the generic handlers below; a
            # per-op failure raises and lets the guarded wrapper fall back
            # to the per-node eager executor, keeping the run correct.
            if name == "t" and n.op == "call_function":
                env[n] = mx.swapaxes(args[0], -1, -2)
                continue
            if name in ("transpose", "transpose.int") and n.op == "call_function":
                a0 = args[0]
                d0, d1 = int(args[1]), int(args[2])
                env[n] = mx.swapaxes(a0, d0 % a0.ndim, d1 % a0.ndim)
                continue
            if name in _VIEW_OPS and n.op == "call_function":
                if _view_refused(name, n, strided):
                    raise RuntimeError(
                        f"{name} on a possibly non-contiguous input: "
                        "refused to the per-node path for torch stride "
                        "semantics")
                shape = args[1]
                if isinstance(shape, torch.fx.Node):
                    shape = env[shape]
                if isinstance(shape, int):
                    shape = (shape,)
                env[n] = mx.reshape(args[0], tuple(int(s) for s in shape))
                continue
            if name == "detach" and n.op == "call_function":
                env[n] = args[0]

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
                    mask = "causal"  # prefill graphs emit is_causal instead of a mask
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
                y = mx.matmul(_cast(args[0]), _wt(_cast(args[1])))
                bias = args[2] if len(args) > 2 else kwargs.get("bias")
                if bias is not None:
                    y = y + _cast(bias)
                env[n] = y.astype(mx.float32)
                continue
            if n.op == "call_method":
                if _view_refused(name, n, strided):
                    raise RuntimeError(
                        f"{name} on a possibly non-contiguous input: "
                        "refused to the per-node path for torch stride "
                        "semantics")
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
                if name in _SAMPLERS:
                    raise RuntimeError(
                        f"unlowerable node {name}: mx.compile freezes "
                        "mx.random draws; sampling stays on the "
                        "per-node path")
                tgt = _bd_inner(n.target, args, kwargs)
                tn = getattr(tgt, "__name__", "")
                low = (FUNC_TABLE.get(tgt)
                       or FUNC_TABLE_BY_NAME.get(tn)
                       or FUNC_TABLE_BY_NAME.get(tn.lstrip("_"))
                       or ATEN_TABLE.get(name))
                if low is not None:
                    kw2 = {k: v for k, v in kwargs.items() if k != "device"}
                    val = low(*args, **kw2)
                    env[n] = val
                    if (n.args and isinstance(n.args[0], torch.fx.Node)
                            and (name.endswith("_") and not name.startswith("__")
                                 or name in _INPLACE_DUNDERS)):
                        env[n.args[0]] = val
                    continue
                if n.target in GLUE_FNS:
                    env[n] = n.target(*args, **kwargs)
                    continue
            raise RuntimeError(f"unlowerable node {name} {n.target}")
        raise RuntimeError("no output node")

    cfn = mx.compile(build)
    stats = {"fused_rms": len(fused), "fused_rope": len(rfused),
             "state": len(state_names), "static": len(static_names),
             "quant": len(quant_names)}
    log.warning("compiled executor: fused_rms=%d fused_rope=%d state=%d static=%d quant=%d",
                stats["fused_rms"], stats["fused_rope"], stats["state"],
                stats["static"], stats["quant"])

    import time as _t
    _profile = os.environ.get("MV_PROF")
    _acc = {"prep": 0.0, "cfn": 0.0, "conv": 0.0, "n": 0}

    ph_names = [str(n.target) for n in phs]
    _slots = {"flat": None, "dyn": [], "st": []}
    pcache = {}

    def run(*runtime_inputs):
        t0 = _t.perf_counter()
        flat = _slots["flat"]
        if flat is not None:
            # steady state: statics are resident; refresh only state slots
            # (rebound by the mutated-tail writeback) and per-call inputs.
            _st, _dyn = _slots["st"], _slots["dyn"]
            for i in _st:
                flat[i] = state[ph_names[i]]
            for i, n in _dyn:
                v = runtime_inputs[i]
                # aot partitions re-feed the same param tensors each step:
                # reuse the mx array unless the torch tensor was mutated
                ent = pcache.get(n)
                if (ent is not None and ent[0] is v
                        and ent[1] == getattr(v, "_version", None)):
                    flat[i] = ent[2]
                else:
                    arr = _mx(v)
                    if isinstance(v, torch.Tensor):
                        pcache[n] = (v, getattr(v, "_version", None), arr)
                    flat[i] = arr
        else:
            flat, st, dyn = [], [], []
            for i, (n, v) in enumerate(zip(phs, runtime_inputs)):
                name = ph_names[i]
                if name in state:
                    flat.append(state[name])
                    st.append(i)   # retry path: keep the slot tracked
                elif name in conv_static:
                    flat.append(conv_static[name])
                elif name in state_names:
                    arr = _mx(v)
                    if not isinstance(arr, mx.array):
                        arr = mx.array(arr)   # scalars must not be signature constants
                    elif arr.ndim >= 2:
                        arr = _cast(arr)
                    state[name] = arr
                    flat.append(arr)
                    st.append(i)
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
                    else:
                        dyn.append((i, n))
                        if isinstance(v, torch.Tensor):
                            pcache[n] = (v, getattr(v, "_version", None), arr)
                    flat.append(arr)
            # publish only after a clean build so a mid-setup exception
            # cannot leave a partially populated slot cache behind.
            _slots["st"], _slots["dyn"], _slots["flat"] = st, dyn, flat
        if rfused:
            # positions are gated on EVERY call (a caller may retry after a
            # call-1 raise or pass divergent rows later); the scalar-offset
            # emit only models per-row-uniform, unit-contiguous positions.
            pt = runtime_inputs[_pos_i]
            pt = pt.reshape(-1, pt.shape[-1])
            if not bool((pt == pt[:1]).all()):
                raise RuntimeError("fused rope: per-row positions unsupported")
            row = pt[0]
            if row.numel() > 1 and not bool((row[1:] - row[:-1] == 1).all()):
                raise RuntimeError("fused rope: non-contiguous positions")
            if _rope["base"] is None:
                # theta = inv_freq[1]^(-half) only for a geometric inv_freq
                # anchored at 1.0; scaled (linear rope: f[0] != 1), YaRN and
                # otherwise non-uniform spacing raise instead of miscomputing.
                f = runtime_inputs[_invf_i].reshape(-1)
                if f.numel() != _rope_half or f.numel() < 2:
                    raise RuntimeError(
                        f"fused rope: inv_freq numel {f.numel()} != half {_rope_half}")
                if abs(float(f[0]) - 1.0) > 1e-4:
                    raise RuntimeError("fused rope: scaled inv_freq")
                if not (0.0 < float(f[1]) < 1.0):
                    raise RuntimeError("fused rope: inv_freq out of range")
                r = f[:-1].double() / f[1:].double()
                if not bool(((r - r[0]).abs() <= 1e-4 * r[0].abs()).all()):
                    raise RuntimeError("fused rope: non-geometric inv_freq")
                _rope["base"] = float(f[1]) ** (-_rope_half)
        t1 = _t.perf_counter()
        outs = (build if _DBG_ENV is not None else cfn)(*flat)
        outs = outs if isinstance(outs, (tuple, list)) else (outs,)
        mx.eval(*[o for o in outs if isinstance(o, mx.array)])
        t2 = _t.perf_counter()
        # outs = real outputs + len(mutated) state tail. aot graphs have no
        # mutated placeholders, so all outputs are real (and include the
        # saved-for-backward tensors aot needs back). holder["n_out"] marks
        # the boundary when the output node ran multi-output.
        n_out = holder.get("n_out", 1)
        real = outs[:n_out] if n_out else outs[:1]
        extra = outs[n_out:] if n_out else outs[1:]
        for m, arr in zip(mutated, extra):
            state[str(m.target)] = arr
        out = tuple(_torch(x) for x in real)
        t3 = _t.perf_counter()
        if _profile:
            _acc["prep"] += t1 - t0; _acc["cfn"] += t2 - t1; _acc["conv"] += t3 - t2; _acc["n"] += 1
            if _acc["n"] % 10 == 0:
                print(f"MV_PROF n={_acc['n']} prep={_acc['prep']/_acc['n']*1e3:.1f}ms cfn={_acc['cfn']/_acc['n']*1e3:.1f}ms conv={_acc['conv']/_acc['n']*1e3:.1f}ms", flush=True)
        if return_all_outputs:
            return tuple(_torch(t) for t in outs)
        return out

    run._mlx_stats = stats
    return run
