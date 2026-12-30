# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Route stock mlx-lm's qwen4_exp layers/model to fused omarchy primitives.

Unpatched stock ``mlx-lm`` ships ``mlx_lm.models.qwen4_exp`` without calling
omarchy's fused hyper-connection and MoE primitives. On Qwen4-35B-A3B
(40 layers = 80 ``GatedResidual`` + 80 ``_inject`` + 40 ``SparseMoeBlock``):

- Unfused ``GatedResidual``, ``_inject``, and ``SparseMoeBlock`` combine +
  shared-expert residual emit ~882 extra GPU dispatches per decode token.
- Missing ``mx.fast.moe_shared_residual`` and ``mx.fast.hc_inject`` also
  prevent ``GatherQmmWsumFold`` from folding ``down_proj`` + combine +
  shared residual + inject into ``GatherQmmQ4W2R2S4MoeEpiBF16`` (-120
  additional dispatches and serial barriers per token).
- Unpatched ``qwen4_exp.model.Model.__call__`` projects the full ``[B, S, V]``
  head during cached prefill when callers only consume the final position.

Imported fail-open from ``mlx._omarchy_gdn_route`` at ``mlx.core`` init,
so stock ``pip install mlx-lm`` installs receive the same fused routes as
``scripts/patch-mlx-lm-qwen4-hc-mix.py`` and
``scripts/patch-mlx-lm-qwen4-moe-combine.py`` without editing files on disk.
Modules already patched on disk are detected via source inspection and left
untouched.

Kill switches:
- ``MLX_OMARCHY_NO_QWEN4_ROUTE=1`` disables all hooks in this module.
- ``MLX_OMARCHY_HC_MIX=0`` disables ``hc_residual_mix`` and ``hc_inject``.
- ``MLX_OMARCHY_MOE_COMBINE=0`` disables ``inkling_moe_combine`` and
  ``moe_shared_residual``.
- ``MLX_OMARCHY_FULL_LOGITS=1`` disables cached-prefill last-logits slicing.
"""

import importlib.abc
import importlib.machinery
import inspect
import os
import sys

_LAYERS_TARGET = "mlx_lm.models.qwen4_exp.layers"
_MODEL_TARGET = "mlx_lm.models.qwen4_exp.model"
_TARGETS = (_LAYERS_TARGET, _MODEL_TARGET)


def _disabled():
    return os.environ.get("MLX_OMARCHY_NO_QWEN4_ROUTE") == "1"


def _get_source_safe(obj):
    try:
        return inspect.getsource(obj)
    except (OSError, TypeError):
        return None


def _wrap_gated_residual(module, mx, qlinear_cls):
    cls = getattr(module, "GatedResidual", None)
    if cls is None:
        return
    orig = cls.__dict__.get("__call__")
    if orig is None or getattr(orig, "_omarchy_route", None) is not None:
        return
    src = _get_source_safe(orig)
    if src is None or "hc_residual_mix" in src:
        return
    if not (
        "input_mix_weight_down" in src
        and "input_mix_weight_up" in src
        and "hc_norm" in src
        and "nn.silu(" in src
        and "self.hc" in src
    ):
        return

    def routed_gated_residual(self, hyper):
        w_down = getattr(self, "input_mix_weight_down", None)
        w_up = getattr(self, "input_mix_weight_up", None)
        hc_norm = getattr(self, "hc_norm", None)
        if (
            not _disabled()
            and not getattr(self, "training", False)
            and getattr(self, "use_combine", False)
            and os.environ.get("MLX_OMARCHY_HC_MIX", "1") != "0"
            and hasattr(mx.fast, "hc_residual_mix")
            and qlinear_cls is not None
            and hc_norm is not None
            and w_down is not None
            and w_up is not None
            and hyper.dtype == mx.bfloat16
            and hc_norm.weight.dtype == mx.bfloat16
            and mx.default_device() == mx.gpu
        ):
            hd = self.hc * self.d
            if (
                hd > 0
                and hyper.size > 0
                and hyper.size <= 8 * hd
                and hyper.size % hd == 0
                and isinstance(w_down, qlinear_cls)
                and isinstance(w_up, qlinear_cls)
                and getattr(w_down, "mode", "affine") == "affine"
                and getattr(w_up, "mode", "affine") == "affine"
                and w_down.biases is not None
                and w_up.biases is not None
                and w_down.group_size == 64
                and w_up.group_size == 64
                and w_down.bits in (4, 8)
                and w_up.bits in (4, 8)
            ):
                return mx.fast.hc_residual_mix(
                    hyper,
                    hc_norm.weight,
                    w_down.weight,
                    w_down.scales,
                    w_down.biases,
                    w_up.weight,
                    w_up.scales,
                    w_up.biases,
                    self.lowrank,
                    self.hc,
                    hc_norm.eps,
                )
        return orig(self, hyper)

    routed_gated_residual._omarchy_route = orig
    cls.__call__ = routed_gated_residual


def _wrap_inject(module, mx):
    orig = getattr(module, "_inject", None)
    if orig is None or getattr(orig, "_omarchy_route", None) is not None:
        return
    src = _get_source_safe(orig)
    if src is None or "hc_inject" in src:
        return

    def routed_inject(hyper, x, inject):
        if (
            not _disabled()
            and os.environ.get("MLX_OMARCHY_HC_MIX", "1") != "0"
            and hasattr(mx.fast, "hc_inject")
            and hyper.dtype == mx.bfloat16
            and x.dtype == mx.bfloat16
            and inject.dtype == mx.bfloat16
            and hyper.size > 0
            and mx.default_device() == mx.gpu
            and inject.ndim >= 1
            and x.ndim >= 1
            and hyper.ndim >= 1
            and hyper.shape[-1] == inject.shape[-1] * x.shape[-1]
        ):
            return mx.fast.hc_inject(hyper, x, inject, inject.shape[-1])
        return orig(hyper, x, inject)

    routed_inject._omarchy_route = orig
    module._inject = routed_inject


def _wrap_sparse_moe(module, mx):
    cls = getattr(module, "SparseMoeBlock", None)
    if cls is None:
        return
    orig = cls.__dict__.get("__call__")
    if orig is None or getattr(orig, "_omarchy_route", None) is not None:
        return
    src = _get_source_safe(orig)
    if src is None or "moe_shared_residual" in src:
        return
    required = (
        "self.gate(x.astype(mx.float32))",
        "mx.argpartition(-logits, self.top_k - 1, axis=-1)",
        "mx.softmax(mx.take_along_axis(logits, idx, axis=-1), axis=-1)",
        "self.switch_mlp(x, idx)",
        "self.shared_expert_gate(x)",
        "self.shared_expert(x)",
    )
    forbidden = (
        "norm_topk_prob",
        "e_score_correction_bias",
        "routed_scaling_factor",
    )
    if not all(tok in src for tok in required) or any(
        tok in src for tok in forbidden
    ):
        return

    def routed_sparse_moe(self, x):
        if (
            _disabled()
            or getattr(self, "training", False)
            or os.environ.get("MLX_OMARCHY_MOE_COMBINE", "1") == "0"
            or mx.default_device() != mx.gpu
            or (
                not hasattr(mx.fast, "inkling_moe_combine")
                and not hasattr(mx.fast, "moe_shared_residual")
            )
        ):
            return orig(self, x)
        logits = self.gate(x.astype(mx.float32))
        idx = mx.argpartition(-logits, self.top_k - 1, axis=-1)[
            ..., : self.top_k
        ]
        idx = mx.stop_gradient(idx)
        w = mx.softmax(mx.take_along_axis(logits, idx, axis=-1), axis=-1)
        expert_states = self.switch_mlp(x, idx)
        if (
            hasattr(mx.fast, "inkling_moe_combine")
            and expert_states.dtype == mx.bfloat16
            and w.dtype == mx.float32
            and x.dtype == mx.bfloat16
        ):
            out = mx.fast.inkling_moe_combine(expert_states, w)
        else:
            out = (expert_states * w[..., None]).sum(axis=-2).astype(x.dtype)
        shared_gate = self.shared_expert_gate(x)
        shared_expert = self.shared_expert(x)
        if (
            hasattr(mx.fast, "moe_shared_residual")
            and out.dtype == mx.bfloat16
            and shared_expert.dtype == mx.bfloat16
            and shared_gate.dtype == mx.bfloat16
        ):
            return mx.fast.moe_shared_residual(out, shared_expert, shared_gate)
        return out + mx.sigmoid(shared_gate) * shared_expert

    routed_sparse_moe._omarchy_route = orig
    cls.__call__ = routed_sparse_moe


def _wrap_model(module):
    cls = getattr(module, "Model", None)
    if cls is None:
        return
    orig = cls.__dict__.get("__call__")
    if orig is None or getattr(orig, "_omarchy_route", None) is not None:
        return
    src = _get_source_safe(orig)
    if src is None or "MLX_OMARCHY_FULL_LOGITS" in src:
        return
    if not (
        "self.model(" in src
        and "self.lm_head(" in src
        and "tie_word_embeddings" in src
    ):
        return
    if "final_logit_softcapping" in src or "unpadded_vocab_size" in src:
        return

    def routed_model_call(
        self, inputs, cache=None, input_embeddings=None, *args, **kwargs
    ):
        if (
            cache is None
            or args
            or kwargs
            or _disabled()
            or os.environ.get("MLX_OMARCHY_FULL_LOGITS", "") == "1"
        ):
            if args:
                return orig(
                    self, inputs, cache, input_embeddings, *args, **kwargs
                )
            return orig(
                self,
                inputs,
                cache=cache,
                input_embeddings=input_embeddings,
                **kwargs,
            )
        if input_embeddings is None:
            out = self.model(inputs, cache)
        else:
            out = self.model(inputs, cache, input_embeddings)
        if out.ndim >= 2 and out.shape[1] > 1:
            out = out[:, -1:, :]
        text_args = getattr(self.args, "text", self.args)
        if getattr(text_args, "tie_word_embeddings", False):
            return self.model.embed_tokens.as_linear(out)
        return self.lm_head(out)

    routed_model_call._omarchy_route = orig
    cls.__call__ = routed_model_call


def _wrap(module):
    name = getattr(module, "__name__", "")
    if name == _LAYERS_TARGET:
        import mlx.core as mx

        try:
            from mlx import nn

            qlinear_cls = getattr(nn, "QuantizedLinear", None)
        except ImportError:
            qlinear_cls = None
        _wrap_gated_residual(module, mx, qlinear_cls)
        _wrap_inject(module, mx)
        _wrap_sparse_moe(module, mx)
    elif name == _MODEL_TARGET:
        _wrap_model(module)


class _Loader(importlib.abc.Loader):
    def __init__(self, loader):
        self._loader = loader

    def create_module(self, spec):
        if hasattr(self._loader, "create_module"):
            return self._loader.create_module(spec)
        return None

    def exec_module(self, module):
        self._loader.exec_module(module)
        _wrap(module)

    def __getattr__(self, name):
        return getattr(self._loader, name)


class _Finder(importlib.abc.MetaPathFinder):
    _omarchy_finder_key = __name__

    def find_spec(self, fullname, path=None, target=None):
        if fullname not in _TARGETS:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is None or spec.loader is None:
            return None
        if not hasattr(spec.loader, "exec_module"):
            return None
        spec.loader = _Loader(spec.loader)
        return spec


def _install():
    if _disabled():
        return
    for target in _TARGETS:
        loaded = sys.modules.get(target)
        if loaded is not None:
            _wrap(loaded)
    sys.meta_path[:] = [
        f
        for f in sys.meta_path
        if getattr(f, "_omarchy_finder_key", None) != __name__
    ]
    sys.meta_path.insert(0, _Finder())


_install()
