# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Route pip mlx-lm's gated_delta_update to the fused backend primitive.

Stock pip-installed ``mlx-lm`` fails to reach the fused Vulkan gated-delta
decode path across all three release lines:

- ``<= 0.31.3`` and ``0.32.x`` gate ``gated_delta_kernel`` on
  ``mx.metal.is_available()``, which is ``False`` on this backend, so all
  GDN layers fall into pure-Python ``gated_delta_ops``.
- ``0.32.x`` adds keyword-only ``lower_bound`` and ``allow_neg_eigval``
  parameters to ``gated_delta_update``.
- Post-refactor ``mlx-lm`` (``ba37bdb7`` / ``0.33+``, which ships
  ``qwen4_exp``) moves ``gated_delta_update`` from
  ``mlx_lm.models.gated_delta`` to ``mlx_lm.layers.recurrent``.
- Any stock module that calls ``mx.fast.gated_delta_update`` directly
  without ``mx.fast.gated_delta_update_raw`` passes ``float32`` ``g`` from
  ``compute_g`` on ``T == 1`` decode; ``GatedDeltaUpdate::eval_gpu`` only
  admits ``raw_gates_mode`` or ``bf16`` gates on ``T == 1``, so every GDN
  layer falls back and calls ``encoder.synchronize("gated_delta_fallback")``
  and misses ``GdnEagerConvFold``.

``mlx.core`` imports this module at init. When ``mlx_lm.models.gated_delta``
or ``mlx_lm.layers.recurrent`` loads, a ``meta_path`` hook wraps
``gated_delta_update`` so standard inference calls reach
``mx.fast.gated_delta_update_raw`` (decode, without tracing dead ``beta``
or ``g`` graphs) and ``mx.fast.gated_delta_update`` (prefill, repeating
``q``/``k`` when ``Hk != Hv``). Modules already patched to call
``gated_delta_update_raw`` are left untouched. No ``mlx-lm`` file on disk
is modified.

Kill switch: ``MLX_OMARCHY_NO_GDN_ROUTE=1`` leaves gated-delta modules
unwrapped.
"""

import contextlib
import importlib
import importlib.abc
import importlib.machinery
import inspect
import os
import sys

_TARGETS = (
    "mlx_lm.models.gated_delta",
    "mlx_lm.layers.recurrent",
)


def _disabled():
    return os.environ.get("MLX_OMARCHY_NO_GDN_ROUTE") == "1"


def _resolve_compute_g(module, orig):
    fn = getattr(module, "compute_g", None)
    if fn is not None:
        return fn
    orig_mod = sys.modules.get(getattr(orig, "__module__", ""))
    if orig_mod is not None:
        return getattr(orig_mod, "compute_g", None)
    return None


def _wrap(module):
    orig = getattr(module, "gated_delta_update", None)
    if orig is None or getattr(orig, "_omarchy_route", None) is not None:
        return
    compute_g = _resolve_compute_g(module, orig)
    if compute_g is None:
        return
    # Leave already-patched modules (calling gated_delta_update_raw) and
    # sourceless (.pyc-only / namespace) installs untouched so an import
    # never turns into an exception or double-wraps a patched venv.
    # Stock modules that only call mx.fast.gated_delta_update (without
    # gated_delta_update_raw) STILL need wrapping on T == 1 decode:
    # compute_g returns float32, which misses GatedDeltaUpdate::eval_gpu's
    # decode gate and forces an encoder.synchronize fallback per GDN layer.
    try:
        src = inspect.getsource(module)
    except (OSError, TypeError):
        return
    if "gated_delta_update_raw" in src:
        return

    try:
        orig_params = inspect.signature(orig).parameters
    except (TypeError, ValueError):
        orig_params = {}
    has_varkw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in orig_params.values()
    )
    accepts_lower_bound = has_varkw or "lower_bound" in orig_params
    accepts_allow_neg = has_varkw or "allow_neg_eigval" in orig_params

    import mlx.core as mx

    def _call_orig(
        q,
        k,
        v,
        a,
        b,
        A_log,
        dt_bias,
        state,
        mask,
        use_kernel,
        lower_bound,
        allow_neg_eigval,
        kw,
    ):
        call_kw = dict(kw)
        if lower_bound is not None or accepts_lower_bound:
            call_kw["lower_bound"] = lower_bound
        if allow_neg_eigval or accepts_allow_neg:
            call_kw["allow_neg_eigval"] = allow_neg_eigval
        return orig(
            q,
            k,
            v,
            a,
            b,
            A_log,
            dt_bias,
            state=state,
            mask=mask,
            use_kernel=use_kernel,
            **call_kw,
        )

    def routed(
        q,
        k,
        v,
        a,
        b,
        A_log,
        dt_bias,
        state=None,
        mask=None,
        use_kernel=True,
        *,
        lower_bound=None,
        allow_neg_eigval=False,
        **kw,
    ):
        routable = (
            use_kernel
            and lower_bound is None
            and not allow_neg_eigval
            and not kw
            and not _disabled()
            and hasattr(mx.fast, "gated_delta_update")
            and mx.default_device() == mx.gpu
        )
        if not routable:
            return _call_orig(
                q,
                k,
                v,
                a,
                b,
                A_log,
                dt_bias,
                state,
                mask,
                use_kernel,
                lower_bound,
                allow_neg_eigval,
                kw,
            )
        # Allocate float32 recurrent state when state is None so one-token
        # prompts still enter gated_delta_update_raw with an f32 state.
        if state is None:
            state = mx.zeros(
                (q.shape[0], v.shape[-2], v.shape[-1], q.shape[-1]),
                dtype=mx.float32,
            )
        # Short-circuit decode (T == 1) straight to gated_delta_update_raw
        # BEFORE computing beta/g: avoids 30 dead sigmoid+compute_g graphs
        # per decode token, avoids GatedDeltaUpdate::eval_gpu's f32-gate
        # encoder.synchronize fallback, and unlocks GdnEagerConvFold.
        if q.shape[1] == 1 and hasattr(mx.fast, "gated_delta_update_raw"):
            out, st = mx.fast.gated_delta_update_raw(
                q, k, v, a, b, A_log, dt_bias, state, mask
            )
            return out, st
        beta = mx.sigmoid(b)
        g = compute_g(A_log, a, dt_bias)
        Hk, Hv = q.shape[-2], v.shape[-2]
        if Hv != Hk and q.shape[1] > 1:
            q = mx.repeat(q, Hv // Hk, -2)
            k = mx.repeat(k, Hv // Hk, -2)
        out, st = mx.fast.gated_delta_update(q, k, v, g, beta, state, mask)
        return out, st

    routed._omarchy_route = orig
    module.gated_delta_update = routed
    for mod_name, mod in list(sys.modules.items()):
        if (
            mod is not None
            and mod_name.startswith("mlx_lm.")
            and getattr(mod, "gated_delta_update", None) is orig
        ):
            mod.gated_delta_update = routed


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

    # Installed ahead of PathFinder: it resolves the real spec, then
    # wraps the loader so the patch lands right after exec_module.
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

# Install companion stock mlx-lm Qwen4 routes (fail-open so minimal stub
# test trees that stage only _omarchy_gdn_route.py stay self-contained).
with contextlib.suppress(ImportError):
    from . import _omarchy_qwen4_route  # noqa: F401
