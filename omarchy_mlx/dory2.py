"""Dory 2.0 offline port (WB #361): the three runtime contracts behind the
Dec 24 Dory-2.0 bring-up, as pure-Python semantics that run anywhere.

1. GDP recurrent state defaults to FP32. The gated-delta-product recurrence
   (see ``receipts/2026-12-23-gated-delta-product``) accumulates ``S`` over
   the whole stream; carrying it in the model dtype (bfloat16) rounds every
   step and the error compounds across the contraction into double-digit
   percent drift by 128K tokens. States created here are float32 unless a
   caller explicitly asks for bfloat16, and every step rounds only its
   per-step operands - never the carried state - when float32 is in force.
2. Loop gates are constant-folded at load. The per-step decay gates of a
   loop are checkpoint constants, so their prefix products are computed once
   at load and decode applies a single multiply per state element instead of
   one multiply per step.
3. KV cache keys are namespaced by ``(model, loop_depth, tenant_salt)``.
   Bare model strings collide across loop depths and tenants; the canonical
   key hashes a JSON encoding of the whole triple, so keys differing in any
   one component never collide even when names embed separator characters.

Nothing here reads weights or touches a GPU; the math mirrors the fused
kernel contract bit-for-bit at float64/float32 (the kernel's own bit-parity
test covers the Vulkan side).
"""
from __future__ import annotations

import hashlib
import json
import math
import struct
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

STATE_DTYPE = "float32"
STATE_DTYPES = ("float32", "bfloat16")


# ---- dtype simulation ------------------------------------------------------

def float32_round(x: float) -> float:
    """Round to IEEE binary32, the precision the FP32 contract carries."""
    return struct.unpack(">f", struct.pack(">f", x))[0]


def bfloat16_round(x: float) -> float:
    """Truncate the binary32 mantissa to bfloat16 (top 16 bits kept)."""
    (b,) = struct.unpack(">I", struct.pack(">f", x))
    return struct.unpack(">f", struct.pack(">I", b & 0xFFFF0000))[0]


def _round_to(dtype: str, x: float) -> float:
    if dtype == "float32":
        return float32_round(x)
    if dtype == "bfloat16":
        return bfloat16_round(x)
    raise ValueError(f"state dtype must be one of {STATE_DTYPES}, got {dtype!r}")


# ---- 1. GDP recurrent state ------------------------------------------------

def new_gdp_state(n_heads: int, dv: int, dk: int, *, dtype: str = STATE_DTYPE):
    """A zeroed per-head ``[dv, dk]`` GDP state, FP32 unless told otherwise."""
    if dtype not in STATE_DTYPES:
        raise ValueError(f"state dtype must be one of {STATE_DTYPES}, got {dtype!r}")
    if not (type(n_heads) is int and type(dv) is int and type(dk) is int):
        raise ValueError("n_heads, dv, dk must be ints")
    if n_heads < 1 or dv < 1 or dk < 1:
        raise ValueError("state dimensions must be positive")
    return [[[0.0] * dk for _ in range(dv)] for _ in range(n_heads)]


def gdp_step_scalar(state: float, k: float, v: float, beta: float,
                    decay: float, *, dtype: str = STATE_DTYPE) -> float:
    """One GDP recurrence step on a scalar state element:

        S <- decay * S;  S <- S + beta * (v - S * k) * k

    Per-step operands are rounded to ``dtype`` (that is what bf16 math does
    to every operand); under the float32 default the carried state keeps
    binary32 precision end to end.
    """
    s = _round_to(dtype, decay * state)
    return _round_to(dtype, s + _round_to(dtype, beta * _round_to(dtype, v - _round_to(dtype, s * k)) * k))


def gdp_step(state, k, v, beta, decay, *, dtype: str = STATE_DTYPE):
    """The recurrence over a ``[dv, dk]`` state, per head row:

        S <- decay * S;  S <- S + beta * (v_r - S k) k

    so the dot product reads the decayed state, as the fused kernel does.
    ``k`` has ``dk`` entries and ``v`` has one entry per head row.
    """
    if len(k) != len(state[0]) or len(v) != len(state):
        raise ValueError("k must match dk and v must match the state's dv dimension")
    out = []
    for r, row in enumerate(state):
        dec = [_round_to(dtype, x * decay) for x in row]
        dot = sum(dec[j] * k[j] for j in range(len(k)))
        upd = [_round_to(dtype, beta * _round_to(dtype, v[r] - _round_to(dtype, dot)) * k[j])
               for j in range(len(k))]
        out.append([_round_to(dtype, dec[j] + upd[j]) for j in range(len(k))])
    return out


# ---- 2. load-time constant folding of loop gates ---------------------------

@dataclass(frozen=True)
class FoldedLoopGates:
    """Prefix products of a loop's per-step decay gates (checkpoint constants).

    ``prefix[i]`` is the product of the first ``i`` gates, so decaying a state
    through ``i`` steps is one multiply by ``prefix[i]`` instead of ``i``
    multiplies. ``ops_per_element`` is the decode-time multiply count.
    """

    prefix: tuple[float, ...]

    def __post_init__(self):
        if any(not math.isfinite(g) for g in self.prefix):
            raise ValueError("loop gates must be finite")

    def decay_after(self, state: Sequence[float], steps: int) -> list[float]:
        if type(steps) is not int or not 0 <= steps < len(self.prefix):
            raise ValueError(f"steps must be in [0, {len(self.prefix) - 1}], got {steps!r}")
        g = self.prefix[steps]
        return [g * x for x in state]

    @property
    def ops_per_element(self) -> int:
        return 1


def fold_loop_gates(decays: Sequence[float]) -> FoldedLoopGates:
    """Fold per-step decay gates into prefix products at load time."""
    gates = list(decays)
    if not gates or any(type(g) not in (int, float) or isinstance(g, bool)
                        or not math.isfinite(g) for g in gates):
        raise ValueError("loop gates must be non-empty finite numbers")
    prefix = [1.0]
    for g in gates:
        prefix.append(prefix[-1] * g)
    return FoldedLoopGates(tuple(prefix))


def apply_decay_naive(state: Sequence[float], decays: Sequence[float]) -> list[float]:
    """Unfolded reference: one multiply per step per element."""
    out = list(state)
    for g in decays:
        out = [g * x for x in out]
    return out


# ---- 3. namespaced KV cache keys -------------------------------------------

def kv_key(model: str, loop_depth: int, tenant_salt: str) -> str:
    """Canonical cache key for the (model, loop_depth, tenant_salt) triple.

    The triple is JSON-encoded and hashed, so keys differing in exactly one
    component stay distinct even when names embed the separator a naive join
    would collide on.
    """
    if not isinstance(model, str) or not model:
        raise ValueError("model must be a non-empty string")
    if type(loop_depth) is not int or loop_depth < 0:
        raise ValueError(f"loop_depth must be a non-negative int, got {loop_depth!r}")
    if not isinstance(tenant_salt, str) or not tenant_salt:
        raise ValueError("tenant_salt must be a non-empty string")
    payload = json.dumps([model, loop_depth, tenant_salt],
                         ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def naive_join_key(model: str, loop_depth: int, tenant_salt: str) -> str:
    """The pre-port key form: a separator join of the raw components."""
    return "\x1f".join((model, str(loop_depth), tenant_salt))


class NamespacedKV:
    """A KV store whose keys are (model, loop_depth, tenant_salt) triples."""

    def __init__(self):
        self._store: dict[str, Any] = {}

    def put(self, model: str, loop_depth: int, tenant_salt: str, value: Any) -> None:
        self._store[kv_key(model, loop_depth, tenant_salt)] = value

    def get(self, model: str, loop_depth: int, tenant_salt: str) -> Any:
        return self._store[kv_key(model, loop_depth, tenant_salt)]

    def delete(self, model: str, loop_depth: int, tenant_salt: str) -> None:
        self._store.pop(kv_key(model, loop_depth, tenant_salt), None)

    def __len__(self) -> int:
        return len(self._store)
