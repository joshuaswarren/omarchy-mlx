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

GiB = 1024 ** 3
MiB = 1024 ** 2

# Workspace the KV budget holds back on a discrete heap: decode
# activations, allocator reuse-cache slack, and the composed-prefill
# temporaries that survive one chunk. The weight fill reserves 1 GiB for
# exactly this under MLX_OMARCHY_HYBRID_OFFLOAD; the same default here
# keeps the harness and the backend fill consistent. callers may pass a
# different reserve.
DEFAULT_WORKSPACE_RESERVE_BYTES = 1 * GiB

# mlx-lm KVCache grows in 256-token blocks; the kv-presize patch reserves
# prompt + up to 1024 decode tokens once, but a longer run still grows.
# Charging one growth block is the cheap safety margin that keeps the cap
# honest across a growth step.
KV_GROWTH_BLOCK_TOKENS = 256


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
