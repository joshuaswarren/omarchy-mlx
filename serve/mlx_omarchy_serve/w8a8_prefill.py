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
DEFAULT_GDN_HADAMARD_BLOCK = 4096  # fused online RHT block size for GatedDeltaNet models
# Measured M5 Max (G17C) NAX 16x16x16 s8s8->s32 crossover & top-1 >= 99% gate:
# - Inkling-2-Mini-4bit: L=256 -> 1.387x, long512 -> 1.080x (KLD 0.00031, 100% top1)
# - Qwen3-4B-Instruct-2507-4bit (per-token): L=128 -> 1.164x, L=256 -> 1.561x,
#   long512 -> 1.827x (KLD 0.00127, 100% top1, 64/64 exact), long2048 -> 1.643x
#   (KLD 0.00056, 100% top1, 64/64 exact). At min=128, code (217t) dropped to
#   84.4% top-1; gating at 256 keeps short/code prompts on 4-bit (100% top-1)
#   while capturing all long-prefill gains at >= 99% top-1 agreement.
# - Qwen3.5-9B-MLX-4bit (hybrid GatedDeltaNet): enabled by default on G17C NAX
#   with fused online block-Hadamard RHT (B=4096, deterministic SplitMix32
#   Rademacher signs, linear_attn kept in 4-bit). Measured on M5 Max (matched
#   4-arm ABBA, replicated): arch512 (656t) 57.5 -> 67.1 tok/s (1.166x; rerun
#   1.161x), arch2048 (2064t) 60.2 -> 68.4 tok/s (1.136x; rerun 1.140x),
#   100.0% top-1 vs exact_fp32, and 64/64 exact greedy decode-digest match vs
#   ref_4bit across all prompts (eng/code/chat/arch512/arch2048). Fails closed
#   on older wheels lacking fused QuantizeInt8ActRht.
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
    """Return True for hybrid GatedDeltaNet (linear_attn) models (e.g. Qwen3.5)."""
    try:
        for name, _ in model.named_modules():
            if "linear_attn" in name:
                return True
    except Exception:
        pass
    return False


def _quantize_int8_act_supports_hadamard() -> bool:
    """Return True when mx.fast.quantize_int8_act supports fused hadamard_block."""
    fn = getattr(getattr(mx, "fast", None), "quantize_int8_act", None)
    if fn is None:
        return False
    doc = getattr(fn, "__doc__", "") or ""
    if "hadamard_block" in doc:
        return True
    try:
        import inspect

        return "hadamard_block" in inspect.signature(fn).parameters
    except Exception:
        return False


def _effective_hadamard_block(k: int, requested: int) -> int:
    """Largest power-of-2 block in [64, min(requested, 4096)] dividing k, else 0."""
    if requested <= 0 or k <= 0:
        return 0
    cap = min(int(requested), 4096)
    p2 = k & -k
    blk = min(p2, cap)
    # Round cap down to power of 2 if caller passed a non-power-of-2 ceiling.
    b = 1
    while (b << 1) <= blk:
        b <<= 1
    return b if b >= 64 and (k % b) == 0 else 0


def _rademacher_signs_f32(k: int) -> mx.array:
    """Deterministic SplitMix32 Rademacher {-1, +1} vector matching quantize_int8_act_rht.comp."""
    idx = mx.arange(k, dtype=mx.uint32)
    h = idx * mx.array(0x9E3779B1, dtype=mx.uint32)
    h = h ^ (h >> mx.array(16, dtype=mx.uint32))
    h = h * mx.array(0x85EBCA6B, dtype=mx.uint32)
    h = h ^ (h >> mx.array(13, dtype=mx.uint32))
    return mx.where((h & mx.array(1, dtype=mx.uint32)) == 0, 1.0, -1.0).astype(mx.float32)


def _resolve_gdn_policy(
    model: Any,
    *,
    hadamard_block: Optional[int],
    skip_linear_attn: Optional[bool],
    allow_gdn: bool,
) -> tuple[bool, int, bool, bool]:
    """Return (is_gdn, eff_hadamard_block, eff_skip_linear_attn, gdn_allowed)."""
    is_gdn = _model_has_gated_deltanet(model)
    eff_hblk = (
        DEFAULT_GDN_HADAMARD_BLOCK
        if (hadamard_block is None and is_gdn)
        else int(hadamard_block or 0)
    )
    eff_skip_lin = bool(is_gdn) if skip_linear_attn is None else bool(skip_linear_attn)
    if not is_gdn:
        return False, eff_hblk, eff_skip_lin, True
    return True, eff_hblk, eff_skip_lin, bool(allow_gdn)


def _effective_dense_group(k: int, group: int, eff_hblk: int) -> int:
    if eff_hblk > 0:
        return eff_hblk if group <= 0 else min(group, eff_hblk)
    return k if group <= 0 else group


def _is_eligible_layer(
    mod: Any,
    *,
    name: str = "",
    group: int,
    max_source_bits: int = 4,
    include_dense: bool = True,
    include_moe: bool = True,
    min_dense_out_features: int = 128,
    skip_linear_attn: bool = False,
    hadamard_block: int = 0,
) -> bool:
    if name == "lm_head" or name.endswith(".lm_head"):
        return False
    if skip_linear_attn and "linear_attn" in name:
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
    if is_dense and N < min_dense_out_features:
        return False
    if K % 64 != 0 or N < 32:
        return False
    if is_dense and hadamard_block > 0:
        eff_hblk = _effective_hadamard_block(K, hadamard_block)
        if eff_hblk < 64:
            return False
        eff_group = _effective_dense_group(K, group, eff_hblk)
        if eff_group < 64 or eff_group % 64 != 0 or eff_hblk % eff_group != 0:
            return False
    else:
        eff_group = K if group <= 0 else group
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
    allow_gdn: bool = True,
    hadamard_block: Optional[int] = None,
    skip_linear_attn: Optional[bool] = None,
) -> ShadowPlan:
    """Compute exact int8 shadow footprint and check whether it fits memory."""
    is_gdn, eff_hblk_req, eff_skip_lin, gdn_ok = _resolve_gdn_policy(
        model,
        hadamard_block=hadamard_block,
        skip_linear_attn=skip_linear_attn,
        allow_gdn=allow_gdn,
    )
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
            skip_linear_attn=eff_skip_lin,
            hadamard_block=eff_hblk_req,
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
    if is_gdn and not gdn_ok:
        return ShadowPlan(
            dense_cnt, moe_cnt, dense_bytes, moe_bytes, scale_bytes,
            param_bytes, budget, False,
            "disabled on GatedDeltaNet (linear_attn) models (allow_gdn=False)",
        )
    if eff_hblk_req > 0 and not _quantize_int8_act_supports_hadamard():
        return ShadowPlan(
            dense_cnt, moe_cnt, dense_bytes, moe_bytes, scale_bytes,
            param_bytes, budget, False,
            "requested hadamard_block requires fused QuantizeInt8ActRht in installed wheel",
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


def _dequantize_and_quantize_channelwise_i8(
    mod: Any,
    *,
    hadamard_block: int = 0,
    hadamard_signs: Optional[mx.array] = None,
) -> tuple[mx.array, mx.array]:
    """Convert a 4-bit quantized weight to symmetric per-channel int8 + f32 scale."""
    w = mod["weight"]
    s = mod["scales"]
    b = mod.get("biases", None)
    gs = int(mod.group_size)
    bits = int(mod.bits)
    mode = str(mod.mode)
    gscale = getattr(mod, "global_scale", None)

    def _quant_block(wf: mx.array) -> tuple[mx.array, mx.array]:
        if hadamard_block > 0:
            orig_shape = wf.shape
            k_dim = int(orig_shape[-1])
            if hadamard_signs is not None:
                wf = wf * hadamard_signs
            if hadamard_block < k_dim:
                wf = mx.hadamard_transform(
                    wf.reshape(*orig_shape[:-1], k_dim // hadamard_block, hadamard_block)
                ).reshape(orig_shape)
            else:
                wf = mx.hadamard_transform(wf)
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
        self.dense: dict[int, tuple[mx.array, mx.array, mx.array, int, int, bool]] = {}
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
                    w_i8, w_scale, bias_f32, grp, hblk, use_signs = entry
                    orig_dt = x.dtype
                    if hblk > 0:
                        x_q, x_s = mx.fast.quantize_int8_act(
                            x, group=grp, hadamard_block=hblk, hadamard_signs=use_signs,
                        )
                    else:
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
    allow_gdn: bool = True,
    hadamard_block: Optional[int] = None,
    hadamard_signs: bool = True,
    skip_linear_attn: Optional[bool] = None,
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
            hadamard_block=hadamard_block, skip_linear_attn=skip_linear_attn,
        )
        plan.fits = False
        plan.reason = "mx.fast W8A8 kernels unavailable in installed wheel"
        return plan, 0.0

    _, eff_hblk_req, eff_skip_lin, _ = _resolve_gdn_policy(
        model,
        hadamard_block=hadamard_block,
        skip_linear_attn=skip_linear_attn,
        allow_gdn=allow_gdn,
    )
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
        hadamard_block=hadamard_block,
        skip_linear_attn=skip_linear_attn,
    )
    if not plan.fits and not force:
        return plan, 0.0

    detach_w8a8_prefill_shadow(model)
    _ensure_class_hooks()
    state = _W8A8ShadowState(group=group, min_prefill_tokens=min_prefill_tokens)
    sign_cache: dict[int, mx.array] = {}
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
                skip_linear_attn=eff_skip_lin,
                hadamard_block=eff_hblk_req,
            ):
                continue
            _, N, K = _layer_dims(mod)  # type: ignore[misc]
            if _is_quantized_switch(mod):
                eff_group = K if group <= 0 else group
                w_i8, w_scale = _dequantize_and_quantize_channelwise_i8(mod)
                state.moe[id(mod)] = (w_i8, w_scale, eff_group)
            else:
                eff_hblk = _effective_hadamard_block(K, eff_hblk_req)
                eff_group = _effective_dense_group(K, group, eff_hblk)
                use_signs = bool(hadamard_signs) and eff_hblk > 0
                signs_arr = None
                if use_signs:
                    if K not in sign_cache:
                        sign_cache[K] = _rademacher_signs_f32(K)
                        mx.eval(sign_cache[K])
                    signs_arr = sign_cache[K]
                w_i8, w_scale = _dequantize_and_quantize_channelwise_i8(
                    mod, hadamard_block=eff_hblk, hadamard_signs=signs_arr,
                )
                if "bias" in mod:
                    bias_f32 = mod["bias"].astype(mx.float32)
                else:
                    bias_f32 = mx.zeros((N,), dtype=mx.float32)
                mx.eval(bias_f32)
                state.dense[id(mod)] = (
                    w_i8, w_scale, bias_f32, eff_group, eff_hblk, use_signs,
                )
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
      * ``auto`` (default): attach on G17C NAX when shadow fits budget; hybrid
        GatedDeltaNet models run with fused online block-Hadamard RHT (B=4096,
        Rademacher signs, linear_attn kept in 4-bit) when the installed wheel
        provides fused ``QuantizeInt8ActRht``
      * ``1`` / ``force``: bypass G17C NAX gate
    Optional overrides:
      * ``MLX_OMARCHY_W8A8_DISABLE_GDN=1``: opt out on GatedDeltaNet models
        (for correctness / A-B isolation)
      * ``MLX_OMARCHY_W8A8_HADAMARD`` (default ``auto``: 4096 on GDN, 0 otherwise)
      * ``MLX_OMARCHY_W8A8_GDN_INCLUDE_LINATTN=1``: also shadow ``linear_attn`` on GDN
      * ``MLX_OMARCHY_W8A8_GROUP`` (default ``auto``: 0 per-token/block for dense-only, 128 for MoE)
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
    disable_gdn = os.environ.get("MLX_OMARCHY_W8A8_DISABLE_GDN", "0").strip().lower() in (
        "1", "true", "yes", "on",
    )
    allow_gdn = not disable_gdn
    hblk_env = os.environ.get("MLX_OMARCHY_W8A8_HADAMARD", "auto").strip().lower()
    if hblk_env in ("", "auto"):
        hadamard_block: Optional[int] = None
    elif hblk_env in ("0", "off", "false", "no"):
        hadamard_block = 0
    else:
        hadamard_block = int(hblk_env)
    inc_lin_env = os.environ.get("MLX_OMARCHY_W8A8_GDN_INCLUDE_LINATTN", "").strip().lower()
    skip_linear_attn: Optional[bool] = (
        False if inc_lin_env in ("1", "true", "yes", "on") else None
    )

    def _wrapped_load(self, *args, **kwargs):
        result = orig_load(self, *args, **kwargs)
        model = result[0] if isinstance(result, tuple) and result else result
        # mlx_lm.server calls load() for every request it does not batch (a seed, a draft model) and
        # gets the loaded model back, so attach once per model. The mark sits on the model: a
        # reference held here would keep a replaced model's weights in memory.
        if (model is not None and hasattr(model, "named_modules")
                and not getattr(model, "_w8a8_shadow_decided", False)):
            try:
                model._w8a8_shadow_decided = True
                if group_env == "auto":
                    probe = plan_w8a8_shadow(
                        model, group=DEFAULT_GROUP, require_nax=False, allow_gdn=True,
                        hadamard_block=0, skip_linear_attn=False,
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
                    hadamard_block=hadamard_block, skip_linear_attn=skip_linear_attn,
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
