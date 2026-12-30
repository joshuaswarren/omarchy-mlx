# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Opt-in per-projection routing for Omarchy MLX.

For an existing oQ3e checkpoint use ``Plan.from_mlx(config['quantization'])``.
For a new affine conversion, e.g. ``nn.quantize(model, class_predicate=plan.predicate)``::

    plan = Plan(Layout(6, 64), roles={
        'attention': Layout(8, 64), 'router': None,
        'shared': Layout(6, 32), 'expert': Layout(3, 64),
    }, layers={'model.layers.0.mlp.switch_mlp.down_proj': Layout(4, 32)})

None keeps a projection dense. Exact module paths beat roles. A policy for a
new conversion must never be used to reinterpret a packed checkpoint.
For STQ-4 pass explicit Layout(4, 128, 'pair1-w16-v1') expert and e.g.
Layout(6, 128, 'spec1-w16') trunk entries matching the pack. ``matmul``
takes the flat trellis and suh/svh planes in place of affine w/scales/biases.
Only row-major grids of 16x16 tiles are accepted, not repacked GPU caches.

Patched mlx-lm loads both formats in one checkpoint. Under ``quantization``
use affine defaults (e.g. bits=3, group_size=64) and override each STQ
projection by its full module path with bits=4, group_size=128 and
mode='pair1-w16-v1'. Store ``.trellis``, ``.suh`` and ``.svh`` instead
of ``.weight`` there. The same modules run prefill and cached decode.
"""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass


@dataclass(frozen=True)
class Layout:
    bits: int
    group_size: int
    mode: str = 'affine'

    def __post_init__(self):
        if type(self.bits) is not int or type(self.group_size) is not int:
            raise ValueError('bits and group_size must be integers')
        if self.mode == 'affine':
            if self.bits in (2, 3, 4, 5, 6, 8) and self.group_size in (32, 64, 128):
                return
        elif self.group_size == 128:  # H128 reconstruction, not affine groups
            if self.mode == 'pair1-w16-v1' and self.bits in (3, 4):
                return
            if self.mode in ('spec1-w15', 'spec1-w16') and self.bits == 6:
                return
        raise ValueError(f'unsupported quantization layout: {self}')

    def affine_args(self):
        if self.mode != 'affine':
            raise ValueError('STQ requires packed trellis weights, not nn.quantize')
        return {'bits': self.bits, 'group_size': self.group_size, 'mode': self.mode}


def _role(path):
    # Match path components, not substrings: gate_proj is not the router.
    parts = set(path.split('.'))
    if parts.intersection(('shared_expert', 'shared_experts', 'shared_expert_mlp')):
        return 'shared'
    if parts.intersection(('switch_mlp', 'experts', 'routed_experts')):
        return 'expert'
    if parts.intersection(('self_attn', 'attention', 'linear_attn', 'attn')):
        return 'attention'
    if parts.intersection(('gate', 'router', 'shared_expert_gate')):
        return 'router'
    return None


class Plan:
    def __init__(self, default, *, roles=None, layers=None):
        self.default = default
        self.roles = dict(roles or {})
        self.layers = dict(layers or {})
        if self.roles.keys() - {'shared', 'expert', 'attention', 'router'}:
            raise ValueError('unknown projection role')
        for layout in (default, *self.roles.values(), *self.layers.values()):
            if layout is not None and not isinstance(layout, Layout):
                raise ValueError('expected a Layout or None for dense weights')

    @classmethod
    def from_mlx(cls, quantization):
        """Read MLX global affine defaults and per-module overrides verbatim."""
        q = dict(quantization)
        if q.pop('mode', 'affine') != 'affine':
            raise ValueError('from_mlx expects affine checkpoint metadata')
        default = Layout(q.pop('bits', None), q.pop('group_size', None))
        layers = {}
        for path, entry in q.items():
            if entry is False:
                layers[path] = None
            elif isinstance(entry, dict):
                layers[path] = Layout(**{**default.affine_args(), **entry})
            else:
                raise ValueError(f'{path}: expected a quantization mapping or false')
        return cls(default, layers=layers)

    def resolve(self, path):
        return self.layers.get(path, self.roles.get(_role(path), self.default))

    def predicate(self, path, module):
        """Class predicate for mlx.nn.quantize; never requantize a packed layer."""
        if not hasattr(module, 'to_quantized') or hasattr(module, 'scales'):
            return False
        layout = self.resolve(path)
        return layout.affine_args() if layout and layout.mode == 'affine' else False

    def matmul(self, path, x, weight, scales=None, biases=None, *, indices=None):
        """Apply a projection; indices select expert matrices as in gather_qmm.

        For top-k routing use x [tokens, 1, 1, K], indices [tokens, top_k].
        The leading batch axes broadcast, preserving one input row per token.
        STQ banks use a single leading expert axis on all three flat planes.
        """
        import mlx.core as mx

        layout = self.resolve(path)
        if layout is None:
            if (scales is not None or biases is not None or
                    weight.dtype not in (mx.float16, mx.bfloat16, mx.float32)):
                raise ValueError(f'{path}: expected dense weights')
            w = mx.swapaxes(weight, -1, -2)
            if indices is not None:
                return mx.gather_mm(x, w, rhs_indices=indices)
            return mx.matmul(x, w)
        if scales is None or biases is None:
            raise ValueError(f'{path}: both scale planes are required')
        if layout.mode != 'affine':
            return _stq_matmul(mx, layout, x, weight, scales, biases, indices)

        k = x.shape[-1]
        if (k % layout.group_size or weight.dtype != mx.uint32 or
                weight.shape[-1] * 32 != k * layout.bits or
                scales.shape != (*weight.shape[:-1], k // layout.group_size) or
                biases.shape != scales.shape):
            raise ValueError(f'{path}: packed affine planes do not match {layout}')
        args = layout.affine_args()
        if indices is not None:
            return mx.gather_qmm(x, weight, scales, biases, rhs_indices=indices,
                                 transpose=True, **args)
        return mx.quantized_matmul(x, weight, scales, biases, transpose=True, **args)


class _VerifyCache:
    """Share reconstructed weights across loop visits, never across forwards."""

    def __init__(self, stats):
        self.weights = {}
        self.remaining = 64 << 20  # cap additional live dense weights per verify
        self.stats = stats

    def record(self, event):
        if self.stats is not None:
            self.stats[event] = self.stats.get(event, 0) + 1

    def get(self, key, build):
        if key in self.weights:
            self.record('stq_reuses')
            return self.weights[key]
        value = build()
        # MLX reports shape * itemsize even on lazy arrays. Do not force eval.
        if value.nbytes <= self.remaining:
            self.remaining -= value.nbytes
            self.weights[key] = value
        return value


def prepare_mixed(model, weights, quantization):
    """Bind STQ projections before mlx-lm's normal affine and strict weight load.

    Return a private copy of the MLX overrides. A bound projection is already
    packed, so the affine conversion predicate must return False for it.
    """
    import mlx.core as mx
    from mlx import nn
    from mlx.utils import tree_unflatten

    # Bank-specific metadata (per_expert_bits, global_scale, etc.) belongs
    # to the existing loader, not to a uniform per-projection Layout.
    plan = Plan.from_mlx({
        path: entry for path, entry in quantization.items()
        if not isinstance(entry, dict) or entry.get('mode', 'affine') != 'affine'
        or entry.keys() <= {'bits', 'group_size', 'mode'}
    })
    modules = dict(model.named_modules())
    overrides = dict(quantization)
    replacements = {}
    verification = ContextVar('mixed_verification', default=None)

    @contextmanager
    def verify(stats=None):
        token = verification.set(_VerifyCache(stats))
        try:
            yield
        finally:
            verification.reset(token)

    class STQLinear(nn.Module):
        def __init__(self, layer, layout, planes):
            super().__init__()
            self._layout = layout
            self.bits, self.mode = layout.bits, layout.mode
            shape = layer.weight.shape
            self.input_dims, self.output_dims = shape[-1], shape[-2]
            if len(shape) == 3:
                self.num_experts = shape[0]
            self.trellis, self.suh, self.svh = planes
            if 'bias' in layer:
                self.bias = layer.bias
            self.freeze()

        def __call__(self, x, indices=None, sorted_indices=False):
            if hasattr(self, 'num_experts') != (indices is not None):
                raise ValueError('STQ expert banks require indices; linears do not')
            y = _stq_matmul(mx, self._layout, x, self.trellis, self.suh,
                            self.svh, indices, sorted_indices, verification.get())
            if 'bias' in self:
                bias = self.bias if indices is None else mx.expand_dims(self.bias[indices], -2)
                y = y + bias
            return y

    for path, layout in plan.layers.items():
        if layout is None:
            continue
        if layout.mode == 'affine':
            # Partial oQ3e overrides inherit the checkpoint's global layout,
            # not the defaults of Linear.to_quantized.
            overrides[path] = layout.affine_args()
            continue
        layer = modules.get(path)
        if not (isinstance(layer, nn.Linear) or
                (hasattr(layer, 'to_quantized') and hasattr(layer, 'num_experts')
                 and layer.weight.ndim == 3)):
            raise ValueError(f'{path}: expected a linear projection or switch bank')
        planes = _stq_planes(mx, path, layout, layer.weight.shape, weights)
        replacements[path] = STQLinear(layer, layout, planes)
        overrides[path] = False

    if replacements:
        if not hasattr(mx.fast, 'stq_decode'):
            raise RuntimeError('STQ checkpoints require Omarchy Vulkan mx.fast.stq_decode')
        model.update_modules(tree_unflatten(replacements))
        model._omarchy_mixed_verify = verify
    return overrides


def _stq_planes(mx, path, layout, shape, weights):
    """Validate against the model, not just the self-reported scale lengths."""
    *batch, n, k = shape
    try:
        t, u, v = (weights[f'{path}.{key}'] for key in ('trellis', 'suh', 'svh'))
    except KeyError as exc:
        raise ValueError(f'{path}: missing STQ plane {exc}') from exc
    if any(f'{path}.{key}' in weights for key in ('weight', 'scales', 'biases')):
        raise ValueError(f'{path}: ambiguous STQ and dense or affine weights')
    if (not k or not n or k % 128 or n % 128 or
            t.dtype != mx.uint16 or u.dtype not in (mx.float16, mx.uint16) or
            v.dtype not in (mx.float16, mx.uint16) or
            u.shape != (*batch, k) or v.shape != (*batch, n) or
            t.shape not in ((*batch, k * n * layout.bits // 16),
                            (*batch, k // 16, n // 16, layout.bits * 16))):
        raise ValueError(f'{path}: invalid STQ planes for {shape} and {layout}')
    return t, u, v


def _stq_matmul(mx, layout, x, trellis, suh, svh, indices, sorted_indices=False, cache=None):
    if not svh.shape or not x.shape:
        raise ValueError('expected STQ input and scale vectors')
    k, n = x.shape[-1], svh.shape[-1]
    batch = () if indices is None else trellis.shape[:1]
    if cache is not None:
        cache.record('stq_projections')
        # The model owns these planes throughout the forward. Do not key on
        # the transient flat reshape below, whose id can be recycled.
        key = (id(trellis), id(suh), id(svh), layout, x.dtype)
    if trellis.shape == (*batch, k // 16, n // 16, layout.bits * 16):
        trellis = trellis.reshape(*batch, -1)
    if (not k or not n or k % 128 or n % 128 or
            trellis.shape != (*batch, k * n * layout.bits // 16) or
            suh.shape != (*batch, k) or svh.shape != (*batch, n)):
        raise ValueError('invalid STQ tile grid or scale vectors')

    def decode(t, u, v):
        if cache is not None:
            cache.record('stq_decodes')
        return mx.fast.stq_decode(t, u, v, k, n, layout.bits, layout.mode,
                                  out_dtype=x.dtype, stream=mx.gpu)

    if indices is None:
        def matrix():
            return decode(trellis, suh, svh)

        return mx.matmul(x, matrix() if cache is None else cache.get(key, matrix))
    # Keep indices on device. For a long prefill bound reconstruction by the
    # bank size rather than materializing a matrix for every token and slot.
    if not indices.size:
        raise ValueError('empty STQ expert selection')
    if indices.size >= trellis.shape[0]:
        def full_bank():
            return mx.stack([decode(trellis[i], suh[i], svh[i])
                             for i in range(trellis.shape[0])])

        bank = full_bank() if cache is None else cache.get(key, full_bank)
        return mx.gather_mm(x, bank, rhs_indices=indices, sorted_indices=sorted_indices)
    # Each visit routes independently. Never reuse a slot-indexed subset.
    flat = indices.reshape(-1)
    t, u, v = (mx.take(a, flat, axis=0) for a in (trellis, suh, svh))
    selected = mx.stack([decode(t[i], u[i], v[i]) for i in range(indices.size)])
    slots = mx.arange(indices.size, dtype=mx.uint32).reshape(indices.shape)
    return mx.gather_mm(x, selected, rhs_indices=slots)
