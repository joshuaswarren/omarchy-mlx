"""Discrete-GPU KV budget: the zero-OOM context cap (G27).

On a discrete GPU the KV cache draws from the device-local (VRAM) heap, the
same heap the inference weights occupy. A KV cache sized past the remainder
dies mid-decode with a driver allocation error — exactly the failure a
budget is supposed to prevent. This module is the arithmetic both callers
(the bench harness and the serve CLI) share:

    cap_tokens = (device_local_memory
                  - device_local_weight_memory      # card-resident weights
                  - workspace_reserve_bytes)        # activations + slack
                  // kv_bytes_per_token

Everything here is pure and conservative. Unknown inputs return None and the
caller skips the check loudly instead of pretending a budget it cannot see:

- ``device_local_memory`` missing → no heap identity, no budget.
- ``device_local_weight_memory`` missing (a wheel older than the hybrid
  offload counter) → weights UNKNOWN; the caller refuses on its own terms
  (existing workspace guard), this module adds nothing.

The KV bytes-per-token estimate matches the mlx-lm caches: float16 K and V
(2 bytes each), or quantized K/V at ``bits`` with one f32 scale and one f32
bias per group of ``group_size`` elements. tests/test_vram_kv_budget.py
keeps the two formulas pinned.
"""

from dataclasses import dataclass

GiB = 1024 ** 3
MiB = 1024 ** 2

# Workspace the KV budget holds back on a discrete heap: decode
# activations, allocator reuse-cache slack, and the composed-prefill
# temporaries that survive one chunk. The weight fill reserves 1 GiB for
# exactly this under MLX_OMARCHY_HYBRID_OFFLOAD; the same default here
# keeps the harness and the backend fill consistent. callers may pass a
# different reserve.
DEFAULT_WORKSPACE_RESERVE_BYTES = 1 * GiB

# Matches kWeightHeapHeadroomBytes in overlay/mlx/backend/omarchy/inference_weights.h.
WEIGHT_HEAP_HEADROOM_BYTES = 64 * MiB

# mlx-lm KVCache grows in 256-token blocks; the kv-presize patch reserves
# prompt + up to 1024 decode tokens once, but a longer run still grows.
# Charging one growth block is the cheap safety margin that keeps the cap
# honest across a growth step.
KV_GROWTH_BLOCK_TOKENS = 256

# Planning bytes per 32 parameters, heaviest to lightest. FITQ (3.75 bpw
# calibrated trellis quant) targets 6 GB legacy GPUs such as GTX 1660 Super.
COMPACT_QUANT_BYTES_PER_32 = {
    "Q4_K_XL": 22,
    "Q4_K_M": 20,
    "MXFP4": 17,
    "Q3_K_M": 16,
    "FITQ": 15,
    "IQ3_XS": 14,
}
FITQ_QUANT = "FITQ"

# 6 GB class discrete cards may report slightly under nominal 6 GiB
# (e.g., decimal 6 GB or 5900 MiB free on a GTX 1660 Super).
LEGACY_6GB_MIN_VRAM_BYTES = 11 * GiB // 2
LEGACY_6GB_MAX_VRAM_BYTES = 6 * GiB


def _positive_int(value, name):
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _non_negative_int(value, name):
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _quant_rate(quant):
    if quant not in COMPACT_QUANT_BYTES_PER_32:
        raise ValueError(f"unsupported compact quant: {quant}")
    return COMPACT_QUANT_BYTES_PER_32[quant]


@dataclass(frozen=True)
class QuantProfile:
    """Compact quant and KV-sizing profile for a bounded discrete VRAM class."""

    name: str
    target_gpu_class: str
    quant: str
    fallback_quant: str | None
    vram_bytes: int
    workspace_reserve_bytes: int
    weight_heap_headroom_bytes: int
    kv_bits: int | None
    kv_group_size: int
    max_context_tokens: int
    growth_block_tokens: int = KV_GROWTH_BLOCK_TOKENS
    allow_hybrid_offload: bool = True

    def __post_init__(self):
        rate = _quant_rate(self.quant)
        if (self.fallback_quant is not None
                and _quant_rate(self.fallback_quant) >= rate):
            raise ValueError(
                "fallback_quant must be strictly lighter than quant")
        _positive_int(self.vram_bytes, "vram_bytes")
        _non_negative_int(
            self.workspace_reserve_bytes, "workspace_reserve_bytes")
        _non_negative_int(
            self.weight_heap_headroom_bytes, "weight_heap_headroom_bytes")
        if (self.workspace_reserve_bytes + self.weight_heap_headroom_bytes
                >= self.vram_bytes):
            raise ValueError(
                "workspace reserve and weight headroom must leave positive VRAM")
        if self.kv_bits is not None:
            if type(self.kv_bits) is not int or not 1 <= self.kv_bits <= 16:
                raise ValueError("kv_bits must be an integer in 1..16 or None")
            _positive_int(self.kv_group_size, "kv_group_size")
        else:
            _non_negative_int(self.kv_group_size, "kv_group_size")
        _positive_int(self.max_context_tokens, "max_context_tokens")
        _non_negative_int(self.growth_block_tokens, "growth_block_tokens")

    @property
    def bits_per_weight(self) -> float:
        return COMPACT_QUANT_BYTES_PER_32[self.quant] * 8.0 / 32.0

    @property
    def usable_vram_bytes(self) -> int:
        return (self.vram_bytes
                - self.workspace_reserve_bytes
                - self.weight_heap_headroom_bytes)


# GTX 1660 Super class (6 GB VRAM) FITQ compact quant profile (G27):
# 3.75 bpw FITQ with IQ3_XS step-down, Q8 quantized KV cache, 8192-token
# max context, 1 GiB workspace reserve, 64 MiB C++ weight heap headroom,
# and hybrid CPU/GPU weight offload when a 12B-13B artifact exceeds the
# card's weight budget.
GTX_1660_SUPER_6GB_PROFILE = QuantProfile(
    name="gtx-1660-super-6gb-fitq",
    target_gpu_class="GTX 1660 Super (6 GB VRAM)",
    quant=FITQ_QUANT,
    fallback_quant="IQ3_XS",
    vram_bytes=6 * GiB,
    workspace_reserve_bytes=DEFAULT_WORKSPACE_RESERVE_BYTES,
    weight_heap_headroom_bytes=WEIGHT_HEAP_HEADROOM_BYTES,
    kv_bits=8,
    kv_group_size=64,
    max_context_tokens=8192,
    growth_block_tokens=KV_GROWTH_BLOCK_TOKENS,
    allow_hybrid_offload=True,
)


@dataclass(frozen=True)
class VramKvBudgetPlan:
    """Zero-OOM discrete-VRAM weight + KV budget plan at max context."""

    profile_name: str
    quant: str
    vram_bytes: int
    total_weight_bytes: int
    card_weight_bytes: int
    host_weight_bytes: int
    hybrid_offload: bool
    hybrid_kv_reserve_bytes: int
    kv_bytes_per_token: int
    max_context_tokens: int
    kv_bytes_at_max_context: int
    kv_growth_margin_bytes: int
    kv_budget_bytes: int
    context_cap_tokens: int
    peak_vram_bytes: int
    headroom_bytes: int
    fits: bool

    def hybrid_env(self) -> dict[str, str]:
        """Environment knobs for overlay/mlx/backend/omarchy/inference_weights.h."""
        if not self.hybrid_offload:
            return {}
        return {
            "MLX_OMARCHY_HYBRID_OFFLOAD": "1",
            "MLX_OMARCHY_HYBRID_KV_RESERVE_BYTES": str(
                self.hybrid_kv_reserve_bytes),
        }


def quant_weights_bytes(num_params: int, quant: str) -> int:
    """Exact planning weight bytes for ``num_params`` at ``quant``."""
    _positive_int(num_params, "num_params")
    return ((num_params + 31) // 32) * _quant_rate(quant)


def profile_for_vram(device_local_memory: int, *, unified_memory: bool = False):
    """Return the 6 GB FITQ profile for a 6 GB class discrete GPU, or None."""
    if unified_memory or type(device_local_memory) is not int:
        return None
    if LEGACY_6GB_MIN_VRAM_BYTES <= device_local_memory <= LEGACY_6GB_MAX_VRAM_BYTES:
        return GTX_1660_SUPER_6GB_PROFILE
    return None


def kv_bytes_per_token(model_args, kv_bits=None, kv_group_size=64):
    """Bytes one resident context token costs across every layer, or None.

    Reads the model config the way the harness already does (getattr
    chains over ``model.args``). None when the config lacks the shapes —
    a caller that cannot compute the estimate must skip the budget check
    loudly, not assume zero.
    """
    n_layers = getattr(model_args, "num_hidden_layers", None)
    if not n_layers:
        return None
    n_kv = getattr(model_args, "num_key_value_heads", None) or getattr(
        model_args, "num_attention_heads", None)
    if not n_kv:
        return None
    head_dim = getattr(model_args, "head_dim", None)
    if head_dim is None:
        hidden = getattr(model_args, "hidden_size", None)
        n_heads = getattr(model_args, "num_attention_heads", None)
        if not hidden or not n_heads:
            return None
        head_dim = hidden // n_heads
    if kv_bits is None:
        per_kv_element = 2.0  # float16 key or value
        return int(n_layers * 2 * n_kv * head_dim * per_kv_element)
    if not kv_group_size or kv_group_size <= 0:
        return None
    elements = n_kv * head_dim
    # Quantized payload at bits/8 per element plus one f32 scale and one
    # f32 bias per group (mlx-lm QuantizedKVCache), for K and for V.
    per_kv = elements * (kv_bits / 8.0) + elements / kv_group_size * 8.0
    return int(n_layers * 2 * per_kv)


def kv_context_cap(
        device_local_memory,
        device_local_weight_memory,
        kv_per_token,
        workspace_reserve_bytes=DEFAULT_WORKSPACE_RESERVE_BYTES,
        growth_block_tokens=KV_GROWTH_BLOCK_TOKENS):
    """Largest context (prompt + generated) the KV cache can hold, or None.

    None only when an input is UNKNOWN (no heap, no weight counter, no KV
    estimate). The cap never counts the reuse cache: releasable bytes are
    not a KV budget.
    """
    if not device_local_memory or not kv_per_token:
        return None
    if device_local_weight_memory is None:
        return None
    remaining = (int(device_local_memory)
                 - int(device_local_weight_memory)
                 - int(workspace_reserve_bytes))
    if remaining <= 0:
        return 0
    # The growth block is a margin inside the cap, never a negative cap: a
    # remainder holding fewer than one growth block's worth of tokens is a
    # cap of 0 (no context fits), not a negative number a caller could
    # hand downstream as a context length.
    return max(0, int(remaining // kv_per_token) - int(growth_block_tokens))


def budget_report(kv_per_token, cap_tokens, prompt_tokens, requested_tokens):
    """One human-readable budget line plus the over-budget verdict.

    Returns (ok, line). ``ok`` is False only when the request would
    overflow the cap; UNKNOWN inputs are the caller's problem (they never
    reach this function — the callers skip loudly instead).
    """
    resident = prompt_tokens + requested_tokens
    kv_mib = cap_tokens * kv_per_token / MiB
    line = (f"kv-budget: {kv_per_token} B/token, cap {cap_tokens} tokens "
            f"({kv_mib:.0f} MiB of KV), request {resident} tokens")
    ok = resident <= cap_tokens
    if not ok:
        line += (f" — REFUSED: {resident} tokens need "
                 f"{resident * kv_per_token / MiB:.0f} MiB of KV and "
                 f"overrun the budget; rerun with prompt+tokens <= "
                 f"{cap_tokens} (or --kv-bits to shrink the cache)")
    return ok, line


def _resolve_quant_weights(profile, max_card_weights, *, num_params,
                           weights_bytes, quant):
    """Pick (quant_name, total_weight_bytes) honoring explicit overrides first."""
    if weights_bytes is not None:
        _positive_int(weights_bytes, "weights_bytes")
        selected = profile.quant if quant is None else quant
        _quant_rate(selected)
        return selected, weights_bytes
    if num_params is None:
        raise ValueError("provide weights_bytes or num_params")
    _positive_int(num_params, "num_params")
    candidates = ((quant,) if quant is not None else tuple(
        q for q in (profile.quant, profile.fallback_quant) if q is not None))
    sized = [(q, quant_weights_bytes(num_params, q)) for q in candidates]
    for q, size in sized:
        if size <= max_card_weights:
            return q, size
    # Prefer the primary quant when hybrid offload splits weights across
    # VRAM and host RAM; otherwise report the lightest candidate's deficit.
    return sized[0] if profile.allow_hybrid_offload else sized[-1]


def plan_vram_kv_budget(
        model_args,
        *,
        profile: QuantProfile = GTX_1660_SUPER_6GB_PROFILE,
        num_params: int | None = None,
        weights_bytes: int | None = None,
        quant: str | None = None,
        device_local_memory: int | None = None,
        max_context_tokens: int | None = None) -> VramKvBudgetPlan | None:
    """Compute a zero-OOM discrete-VRAM weight + KV budget plan at max context.

    Returns None when ``model_args`` lacks the attention geometry needed to
    price the KV cache (an unknown KV rate is never declared zero-OOM).
    """
    vram = (profile.vram_bytes if device_local_memory is None
            else _positive_int(device_local_memory, "device_local_memory"))
    target_ctx = (profile.max_context_tokens if max_context_tokens is None
                  else _positive_int(max_context_tokens, "max_context_tokens"))
    kv_per_tok = kv_bytes_per_token(
        model_args, kv_bits=profile.kv_bits, kv_group_size=profile.kv_group_size)
    if kv_per_tok is None:
        return None

    kv_at_max = target_ctx * kv_per_tok
    kv_growth = profile.growth_block_tokens * kv_per_tok
    kv_needed = kv_at_max + kv_growth
    reserved_kv_and_ws = profile.workspace_reserve_bytes + kv_needed
    effective_heap = max(0, vram - profile.weight_heap_headroom_bytes)
    max_card_weights = effective_heap - reserved_kv_and_ws

    selected_quant, total_weights = _resolve_quant_weights(
        profile, max_card_weights,
        num_params=num_params, weights_bytes=weights_bytes, quant=quant)

    if max_card_weights <= 0:
        card_weights, host_weights, hybrid = 0, total_weights, False
    elif total_weights <= max_card_weights:
        card_weights, host_weights, hybrid = total_weights, 0, False
    elif profile.allow_hybrid_offload:
        card_weights = max_card_weights
        host_weights = total_weights - card_weights
        hybrid = True
    else:
        card_weights, host_weights, hybrid = total_weights, 0, False

    hybrid_kv_reserve = max(profile.workspace_reserve_bytes, reserved_kv_and_ws)
    kv_budget = max(
        0, effective_heap - card_weights - profile.workspace_reserve_bytes)
    cap = (kv_context_cap(
        effective_heap, card_weights, kv_per_tok,
        workspace_reserve_bytes=profile.workspace_reserve_bytes,
        growth_block_tokens=profile.growth_block_tokens)
        if effective_heap > 0 else 0)
    peak_vram = (card_weights + profile.workspace_reserve_bytes
                 + profile.weight_heap_headroom_bytes + kv_needed)
    headroom = vram - peak_vram
    fits = (card_weights > 0
            and peak_vram <= vram
            and cap >= target_ctx
            and (profile.allow_hybrid_offload or host_weights == 0))

    return VramKvBudgetPlan(
        profile_name=profile.name,
        quant=selected_quant,
        vram_bytes=vram,
        total_weight_bytes=total_weights,
        card_weight_bytes=card_weights,
        host_weight_bytes=host_weights,
        hybrid_offload=hybrid,
        hybrid_kv_reserve_bytes=hybrid_kv_reserve,
        kv_bytes_per_token=kv_per_tok,
        max_context_tokens=target_ctx,
        kv_bytes_at_max_context=kv_at_max,
        kv_growth_margin_bytes=kv_growth,
        kv_budget_bytes=kv_budget,
        context_cap_tokens=cap,
        peak_vram_bytes=peak_vram,
        headroom_bytes=headroom,
        fits=fits,
    )
