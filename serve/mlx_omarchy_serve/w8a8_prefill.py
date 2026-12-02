"""Prefill-only W8A8 (int8 weight x int8 activation) shadow quantization for MLX.

Attaches a symmetric per-channel int8 shadow copy of eligible 4-bit quantized
linear and MoE switch-linear weights at model load when the shadow copy fits
within the device's memory budget:

  * Prefill (tokens >= min_prefill_tokens): dynamically quantizes activations
    with ``mx.fast.quantize_int8_act`` and executes ``mx.fast.int8_matmul``
    (dense) or ``mx.fast.gather_int8_matmul`` (MoE experts).
  * Decode (tokens < min_prefill_tokens, including MTP verify): runs the
    original 4-bit decode weights untouched so decode bandwidth is unchanged.

Works generically across every quantized model served by the MLX stack
(Inkling-2-Mini-4bit, Qwen3/3.5/3.8, Gemma, Llama, Nemotron-30B-A3B, etc.)
with zero model-specific branches.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn

try:
    from mlx_lm.layers.moe import QuantizedSwitchLinear
except Exception:  # pragma: no cover - optional when mlx_lm is absent
    QuantizedSwitchLinear = ()  # type: ignore[assignment]


DEFAULT_GROUP = 128
DEFAULT_DENSE_GROUP = 0  # per-token (group == K) for pure-dense models on NAX V4
# Measured M5 Max (G17C) NAX 16x16x16 s8s8->s32 crossover & top-1 >= 99% gate:
# - Inkling-2-Mini-4bit: L=256 -> 1.387x, long512 -> 1.080x (KLD 0.00031, 100% top1)
# - Qwen3-4B-Instruct-2507-4bit (per-token): L=128 -> 1.164x, L=256 -> 1.561x,
#   long512 -> 1.827x (KLD 0.00127, 100% top1, 64/64 exact), long2048 -> 1.643x
#   (KLD 0.00056, 100% top1, 64/64 exact). At min=128, code (217t) dropped to
#   84.4% top-1; gating at 256 keeps short/code prompts on 4-bit (100% top-1)
#   while capturing all long-prefill gains at >= 99% top-1 agreement.
DEFAULT_MIN_PREFILL_TOKENS = 256
DEFAULT_HEADROOM_RATIO = 0.80
DEFAULT_KV_RESERVE_BYTES = 4 * 1024 * 1024 * 1024  # 4 GiB KV + scratch floor


@dataclass
class ShadowPlan:
    eligible_dense: int
    eligible_moe: int
    dense_shadow_bytes: int
    moe_shadow_bytes: int
    scale_bytes: int
    model_param_bytes: int
    budget_bytes: int
    fits: bool
    reason: str

    @property
    def total_shadow_bytes(self) -> int:
        return self.dense_shadow_bytes + self.moe_shadow_bytes + self.scale_bytes


def _is_quantized_switch(mod: Any) -> bool:
    return bool(QuantizedSwitchLinear) and isinstance(mod, QuantizedSwitchLinear)


def _layer_dims(mod: Any) -> Optional[tuple[int, int, int]]:
    """Return (E_or_1, N, K) for a QuantizedLinear or QuantizedSwitchLinear."""
    if _is_quantized_switch(mod):
        w = mod["weight"]
        E = int(w.shape[0])
        N = int(w.shape[1])
        K = int(mod["scales"].shape[2]) * int(mod.group_size)
        return E, N, K
    if isinstance(mod, nn.QuantizedLinear):
        w = mod["weight"]
        N = int(w.shape[0])
        K = int(mod["scales"].shape[-1]) * int(mod.group_size)
        return 1, N, K
    return None


def _device_has_g17c_nax() -> bool:
    """Return True when the active GPU reports 16x16x16 s8s8->s32 NAX coopmat."""
    try:
        info = mx.device_info()
        return int(info.get("cooperative_matrix_s8_16", 0) or 0) != 0
    except Exception:
        return False


def _model_has_gated_deltanet(model: Any) -> bool:
    """Return True for hybrid GatedDeltaNet (linear_attn) models (e.g. Qwen3.5).

    On M5 Max NAX, Qwen3.5-9B-MLX-4bit gains +8.8% to +11.7% prefill speed under
    W8A8 shadow quantization but exhibits elevated long-context KLD (1.49-1.59
    mean, 78.1-87.5% top-1) because the recurrent delta-state path amplifies
    quantization drift. Disabled by default; set MLX_OMARCHY_W8A8_ALLOW_GDN=1
    (or pass allow_gdn=True) to opt in for testing.
    """
    try:
        for name, _ in model.named_modules():
            if "linear_attn" in name:
                return True
    except Exception:
        pass
    return False


def _is_eligible_layer(
    mod: Any,
    *,
    name: str = "",
    group: int,
    max_source_bits: int = 4,
    include_dense: bool = True,
    include_moe: bool = True,
    min_dense_out_features: int = 128,
) -> bool:
    if name == "lm_head" or name.endswith(".lm_head"):
        return False
    is_moe = _is_quantized_switch(mod)
    is_dense = isinstance(mod, nn.QuantizedLinear) and not is_moe
    if is_moe and not include_moe:
        return False
    if is_dense and not include_dense:
        return False
    if not (is_moe or is_dense):
        return False
    bits = int(getattr(mod, "bits", 0))
    if bits <= 0 or bits > max_source_bits:
        return False
    dims = _layer_dims(mod)
    if dims is None:
        return False
    _, N, K = dims
    eff_group = K if group <= 0 else group
    if is_dense and N < min_dense_out_features:
        return False
    if K % 64 != 0 or N < 32:
        return False
    if eff_group < 64 or eff_group % 64 != 0 or K % eff_group != 0:
        return False
    return True


def _model_param_bytes(model: Any) -> int:
    total = 0
    try:
        from mlx.utils import tree_flatten

        for _, arr in tree_flatten(model.parameters()):
            if hasattr(arr, "nbytes"):
                total += int(arr.nbytes)
    except Exception:
        pass
    return total


def _device_memory_budget(
    memory_budget_bytes: Optional[int] = None,
    headroom_ratio: float = DEFAULT_HEADROOM_RATIO,
) -> int:
    if memory_budget_bytes is not None:
        return int(memory_budget_bytes)
    try:
        info = mx.device_info()
        ws = int(
            info.get("max_recommended_working_set_size")
            or info.get("memory_size")
            or 0
        )
        if ws > 0:
            return int(ws * headroom_ratio)
    except Exception:
        pass
    return 0


def plan_w8a8_shadow(
    model: Any,
    *,
    group: int = DEFAULT_GROUP,
    max_source_bits: int = 4,
    include_dense: bool = True,
    include_moe: bool = True,
    memory_budget_bytes: Optional[int] = None,
    headroom_ratio: float = DEFAULT_HEADROOM_RATIO,
    kv_reserve_bytes: int = DEFAULT_KV_RESERVE_BYTES,
    require_nax: bool = True,
    allow_gdn: bool = False,
) -> ShadowPlan:
    """Compute exact int8 shadow footprint and check whether it fits memory."""
    dense_cnt = 0
    moe_cnt = 0
    dense_bytes = 0
    moe_bytes = 0
    scale_bytes = 0
    for name, mod in model.named_modules():
        if not _is_eligible_layer(
            mod,
            name=name,
            group=group,
            max_source_bits=max_source_bits,
            include_dense=include_dense,
            include_moe=include_moe,
        ):
            continue
        E, N, K = _layer_dims(mod)  # type: ignore[misc]
        w_bytes = E * N * K
        s_bytes = E * N * 4
        if _is_quantized_switch(mod):
            moe_cnt += 1
            moe_bytes += w_bytes
        else:
            dense_cnt += 1
            dense_bytes += w_bytes
        scale_bytes += s_bytes

    param_bytes = _model_param_bytes(model)
    budget = _device_memory_budget(memory_budget_bytes, headroom_ratio)
    total_shadow = dense_bytes + moe_bytes + scale_bytes
    if require_nax and not _device_has_g17c_nax():
        return ShadowPlan(
            dense_cnt, moe_cnt, dense_bytes, moe_bytes, scale_bytes,
            param_bytes, budget, False,
            "requires G17C NAX 16x16x16 s8s8->s32 cooperative matrix",
        )
    if not allow_gdn and _model_has_gated_deltanet(model):
        return ShadowPlan(
            dense_cnt, moe_cnt, dense_bytes, moe_bytes, scale_bytes,
            param_bytes, budget, False,
            "disabled by default on GatedDeltaNet (linear_attn) models (KLD gate); "
            "set MLX_OMARCHY_W8A8_ALLOW_GDN=1 to test",
        )
    if total_shadow == 0:
        return ShadowPlan(
            dense_cnt, moe_cnt, dense_bytes, moe_bytes, scale_bytes,
            param_bytes, budget, False, "no eligible <=4-bit layers",
        )
    if budget <= 0:
        return ShadowPlan(
            dense_cnt, moe_cnt, dense_bytes, moe_bytes, scale_bytes,
            param_bytes, budget, False, "device memory budget unavailable",
        )
    needed = param_bytes + total_shadow + kv_reserve_bytes
    fits = needed <= budget
    reason = (
        f"fits ({needed / 1e9:.2f} GB <= {budget / 1e9:.2f} GB budget)"
        if fits
        else f"exceeds budget ({needed / 1e9:.2f} GB > {budget / 1e9:.2f} GB)"
    )
    return ShadowPlan(
        dense_cnt, moe_cnt, dense_bytes, moe_bytes, scale_bytes,
        param_bytes, budget, fits, reason,
    )


def _dequantize_and_quantize_channelwise_i8(mod: Any) -> tuple[mx.array, mx.array]:
    """Convert a 4-bit quantized weight to symmetric per-channel int8 + f32 scale."""
    w = mod["weight"]
    s = mod["scales"]
    b = mod.get("biases", None)
    gs = int(mod.group_size)
    bits = int(mod.bits)
    mode = str(mod.mode)
    gscale = getattr(mod, "global_scale", None)

    def _quant_block(wf: mx.array) -> tuple[mx.array, mx.array]:
        amax = mx.maximum(mx.max(mx.abs(wf), axis=-1, keepdims=True), 1e-12)
        scale = (amax / 127.0).astype(mx.float32)
        qi8 = mx.clip(mx.round(wf / scale), -127.0, 127.0).astype(mx.int8)
        return qi8, scale.squeeze(-1)

    if _is_quantized_switch(mod):
        E = int(w.shape[0])
        q_chunks = []
        s_chunks = []
        # Process 8 experts at a time and clear cache per chunk to cap transient
        # GPU VA heap usage (<180 MB f32 intermediates, preventing BO heap exhaustion).
        for e0 in range(0, E, 8):
            e1 = min(E, e0 + 8)
            if gscale is not None:
                sub = [
                    mx.dequantize(
                        w[e], s[e], None,
                        group_size=gs, bits=bits, mode=mode,
                        global_scale=gscale[e], dtype=mx.float32,
                    )
                    for e in range(e0, e1)
                ]
                wf = mx.stack(sub, axis=0)
            else:
                wf = mx.dequantize(
                    w[e0:e1], s[e0:e1], b[e0:e1] if b is not None else None,
                    group_size=gs, bits=bits, mode=mode, dtype=mx.float32,
                )
            qi8, ws = _quant_block(wf)
            mx.eval(qi8, ws)
            q_chunks.append(qi8)
            s_chunks.append(ws)
            del wf
            mx.clear_cache()
        w_i8 = mx.concatenate(q_chunks, axis=0)
        w_scale = mx.concatenate(s_chunks, axis=0)
        mx.eval(w_i8, w_scale)
        return w_i8, w_scale

    wf = mx.dequantize(
        w, s, b,
        group_size=gs, bits=bits, mode=mode, dtype=mx.float32,
    )
    w_i8, w_scale = _quant_block(wf)
    mx.eval(w_i8, w_scale)
    return w_i8, w_scale


class _W8A8ShadowState:
    def __init__(self, group: int, min_prefill_tokens: int):
        self.group = group
        self.min_prefill_tokens = min_prefill_tokens
        self.dense: dict[int, tuple[mx.array, mx.array, mx.array, int]] = {}
        self.moe: dict[int, tuple[mx.array, mx.array, int]] = {}


_ACTIVE_STATES: dict[int, _W8A8ShadowState] = {}
_PATCHED_CLASSES = False
_ORIG_QL_CALL = None
_ORIG_QS_CALL = None


def _ensure_class_hooks() -> None:
    global _PATCHED_CLASSES, _ORIG_QL_CALL, _ORIG_QS_CALL
    if _PATCHED_CLASSES:
        return
    _ORIG_QL_CALL = nn.QuantizedLinear.__call__

    def _ql_call(self, x):
        state = getattr(self, "_w8a8_shadow_state", None)
        if state is not None:
            entry = state.dense.get(id(self))
            if entry is not None:
                tokens = x.size // x.shape[-1]
                if tokens >= state.min_prefill_tokens:
                    w_i8, w_scale, bias_f32, grp = entry
                    orig_dt = x.dtype
                    x_q, x_s = mx.fast.quantize_int8_act(x, group=grp)
                    y = mx.fast.int8_matmul(
                        x_q, x_s, w_i8, w_scale, bias_f32,
                        group=grp, swiglu=False,
                    )
                    return y if y.dtype == orig_dt else y.astype(orig_dt)
        return _ORIG_QL_CALL(self, x)

    nn.QuantizedLinear.__call__ = _ql_call  # type: ignore[method-assign]

    if QuantizedSwitchLinear:
        _ORIG_QS_CALL = QuantizedSwitchLinear.__call__

        def _qs_call(self, x, indices, sorted_indices=False):
            state = getattr(self, "_w8a8_shadow_state", None)
            if state is not None:
                entry = state.moe.get(id(self))
                if entry is not None and sorted_indices and indices.size >= state.min_prefill_tokens * 8:
                    w_i8, w_scale, grp = entry
                    orig_dt = x.dtype
                    x_q, x_s = mx.fast.quantize_int8_act(x, group=grp)
                    y = mx.fast.gather_int8_matmul(
                        x_q, x_s, w_i8, w_scale, indices,
                        group=grp, sorted_indices=sorted_indices,
                    )
                    if "bias" in self:
                        y = y + mx.expand_dims(self["bias"][indices], -2)
                    return y if y.dtype == orig_dt else y.astype(orig_dt)
            return _ORIG_QS_CALL(self, x, indices, sorted_indices=sorted_indices)

        QuantizedSwitchLinear.__call__ = _qs_call  # type: ignore[method-assign]

    _PATCHED_CLASSES = True


def attach_w8a8_prefill_shadow(
    model: Any,
    *,
    group: int = DEFAULT_GROUP,
    min_prefill_tokens: int = DEFAULT_MIN_PREFILL_TOKENS,
    max_source_bits: int = 4,
    include_dense: bool = True,
    include_moe: bool = True,
    memory_budget_bytes: Optional[int] = None,
    headroom_ratio: float = DEFAULT_HEADROOM_RATIO,
    kv_reserve_bytes: int = DEFAULT_KV_RESERVE_BYTES,
    require_nax: bool = True,
    allow_gdn: bool = False,
    force: bool = False,
) -> tuple[ShadowPlan, float]:
    """Attach prefill-only W8A8 shadow weights if they fit the memory budget.

    Returns ``(plan, build_seconds)``. When ``not plan.fits and not force``,
    the model is left untouched and ``build_seconds == 0.0``.
    """
    if not (
        hasattr(mx.fast, "quantize_int8_act")
        and hasattr(mx.fast, "int8_matmul")
        and hasattr(mx.fast, "gather_int8_matmul")
    ):
        plan = plan_w8a8_shadow(
            model, group=group, max_source_bits=max_source_bits,
            include_dense=include_dense, include_moe=include_moe,
            memory_budget_bytes=memory_budget_bytes,
            headroom_ratio=headroom_ratio, kv_reserve_bytes=kv_reserve_bytes,
            require_nax=require_nax, allow_gdn=allow_gdn,
        )
        plan.fits = False
        plan.reason = "mx.fast W8A8 kernels unavailable in installed wheel"
        return plan, 0.0

    plan = plan_w8a8_shadow(
        model,
        group=group,
        max_source_bits=max_source_bits,
        include_dense=include_dense,
        include_moe=include_moe,
        memory_budget_bytes=memory_budget_bytes,
        headroom_ratio=headroom_ratio,
        kv_reserve_bytes=kv_reserve_bytes,
        require_nax=require_nax,
        allow_gdn=allow_gdn,
    )
    if not plan.fits and not force:
        return plan, 0.0

    detach_w8a8_prefill_shadow(model)
    _ensure_class_hooks()
    state = _W8A8ShadowState(group=group, min_prefill_tokens=min_prefill_tokens)
    t0 = time.perf_counter()
    old_cache_limit = None
    if hasattr(mx, "set_cache_limit"):
        try:
            old_cache_limit = mx.set_cache_limit(1024 * 1024 * 1024)
        except Exception:
            old_cache_limit = None
    mx.clear_cache()
    try:
        for name, mod in model.named_modules():
            if not _is_eligible_layer(
                mod,
                name=name,
                group=group,
                max_source_bits=max_source_bits,
                include_dense=include_dense,
                include_moe=include_moe,
            ):
                continue
            _, N, K = _layer_dims(mod)  # type: ignore[misc]
            eff_group = K if group <= 0 else group
            w_i8, w_scale = _dequantize_and_quantize_channelwise_i8(mod)
            if _is_quantized_switch(mod):
                state.moe[id(mod)] = (w_i8, w_scale, eff_group)
            else:
                if "bias" in mod:
                    bias_f32 = mod["bias"].astype(mx.float32)
                else:
                    bias_f32 = mx.zeros((N,), dtype=mx.float32)
                mx.eval(bias_f32)
                state.dense[id(mod)] = (w_i8, w_scale, bias_f32, eff_group)
            setattr(mod, "_w8a8_shadow_state", state)
            mx.clear_cache()
    finally:
        mx.clear_cache()
        if old_cache_limit is not None:
            try:
                mx.set_cache_limit(old_cache_limit)
            except Exception:
                pass

    _ACTIVE_STATES[id(model)] = state
    return plan, time.perf_counter() - t0


def detach_w8a8_prefill_shadow(model: Any) -> None:
    """Remove any attached W8A8 prefill shadow weights and release GPU buffers."""
    _ACTIVE_STATES.pop(id(model), None)
    for _, mod in model.named_modules():
        if hasattr(mod, "_w8a8_shadow_state"):
            delattr(mod, "_w8a8_shadow_state")
    mx.clear_cache()


def install_w8a8_prefill_shadow(server_module: Any) -> None:
    """Wrap ModelProvider.load in mlx_lm.server to auto-attach W8A8 prefill shadow.

    Controlled by ``MLX_OMARCHY_W8A8_PREFILL``:
      * ``0`` / ``off`` / ``false``: disabled
      * ``auto`` (default): attach on G17C NAX when shadow fits budget and model
        passes the KLD gate (standard dense & MoE models; GatedDeltaNet models
        such as Qwen3.5 are skipped by default)
      * ``1`` / ``force``: bypass G17C NAX gate
    Optional overrides:
      * ``MLX_OMARCHY_W8A8_ALLOW_GDN=1``: re-enable on GatedDeltaNet models for testing
      * ``MLX_OMARCHY_W8A8_GROUP`` (default ``auto``: 0 per-token for dense-only, 128 for MoE)
      * ``MLX_OMARCHY_W8A8_MIN_TOKENS`` (default 256; >= 99% top-1 gate)
    """
    mode = os.environ.get("MLX_OMARCHY_W8A8_PREFILL", "auto").strip().lower()
    if mode in ("0", "off", "false", "no"):
        return
    provider_cls = getattr(server_module, "ModelProvider", None)
    if provider_cls is None or getattr(provider_cls, "_w8a8_shadow_wrapped", False):
        return
    orig_load = provider_cls.load
    group_env = os.environ.get("MLX_OMARCHY_W8A8_GROUP", "auto").strip().lower()
    min_tokens = int(
        os.environ.get("MLX_OMARCHY_W8A8_MIN_TOKENS", str(DEFAULT_MIN_PREFILL_TOKENS))
    )
    require_nax = mode not in ("1", "force", "true", "yes")
    allow_gdn = os.environ.get("MLX_OMARCHY_W8A8_ALLOW_GDN", "0").strip().lower() in (
        "1", "true", "yes", "on",
    )

    def _wrapped_load(self, *args, **kwargs):
        result = orig_load(self, *args, **kwargs)
        model = result[0] if isinstance(result, tuple) and result else result
        if model is not None and hasattr(model, "named_modules"):
            try:
                if group_env == "auto":
                    probe = plan_w8a8_shadow(
                        model, group=DEFAULT_GROUP, require_nax=False, allow_gdn=True,
                    )
                    eff_group = (
                        DEFAULT_DENSE_GROUP
                        if probe.eligible_moe == 0 and probe.eligible_dense > 0
                        else DEFAULT_GROUP
                    )
                else:
                    eff_group = int(group_env)
                plan, build_s = attach_w8a8_prefill_shadow(
                    model, group=eff_group, min_prefill_tokens=min_tokens,
                    require_nax=require_nax, allow_gdn=allow_gdn,
                )
                status = "enabled" if plan.fits else "skipped"
                print(
                    f"[w8a8-prefill] {status}: dense={plan.eligible_dense} "
                    f"moe={plan.eligible_moe} shadow={plan.total_shadow_bytes/1e9:.2f}GB "
                    f"({plan.reason})"
                    + (f" built in {build_s:.2f}s" if plan.fits else ""),
                    flush=True,
                )
            except Exception as exc:  # fail open: serving must never break
                print(f"[w8a8-prefill] skipped due to error: {exc}", flush=True)
        return result

    provider_cls.load = _wrapped_load
    provider_cls._w8a8_shadow_wrapped = True
