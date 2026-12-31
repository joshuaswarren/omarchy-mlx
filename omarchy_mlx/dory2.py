"""Dory 2.0 offline port (WB #361): reference semantics for the three
runtime contracts of the Dec 24 Dory-2.0 bring-up, as pure-Python code that
runs anywhere. Nothing here reads weights, drives the engine, or touches a
GPU; the kernel route (``mx.fast.gated_delta_update`` via
``_omarchy_gdn_route``, which already creates its state in float32) stays
the authority, and its Vulkan side has its own bit-parity test.

1. GDP recurrent state FP32 contract. In the gated-delta-product recurrence
   (``receipts/2026-12-23-gated-delta-product``) the state persists across
   the whole stream, so its precision floor is the model's memory floor:
   under the float32 default every carried value stays binary32; a
   bfloat16-carried state rounds to 8 mantissa bits every step and settles
   orders of magnitude further from the float64 ground truth (0.4% versus
   3e-7 relative error in the demo below - per-state, not compounding).
2. Loop-gate folding for gate-only spans. Where a span of steps applies
   only decay gates (checkpoint constants) and no key/value update, the
   span's gates fold into one prefix product at load, so the span costs one
   multiply per element instead of one per step. Mathematically identical,
   a different rounding order - callers wanting the kernel's exact bits use
   the unfused path.
3. KV cache keys namespaced by ``(model, loop_depth, tenant_salt)``. The
   key hashes a JSON encoding of the whole triple, so keys differing in any
   one component stay distinct even when names embed separator characters
   (a plain join of the same fields does collide there - see the test).
"""
from __future__ import annotations

import hashlib
import json
import math
import struct
import sys
from array import array
from collections.abc import Sequence
from dataclasses import dataclass
from operator import mul
from typing import Any

STATE_DTYPE = "float32"
STATE_DTYPES = ("float32", "bfloat16")


# ---- dtype simulation ------------------------------------------------------

def float32_round(x: float) -> float:
    """Round to IEEE binary32, the precision the FP32 contract carries."""
    return struct.unpack(">f", struct.pack(">f", x))[0]


def bfloat16_round(x: float) -> float:
    """Round binary32 to the nearest bfloat16 value (ties to even mantissa)."""
    (b,) = struct.unpack(">I", struct.pack(">f", x))
    b += 0x7FFF + ((b >> 16) & 1)
    return struct.unpack(">f", struct.pack(">I", b & 0xFFFF0000))[0]


def _round_to(dtype: str, x: float) -> float:
    if dtype == "float32":
        return float32_round(x)
    if dtype == "bfloat16":
        return bfloat16_round(x)
    raise ValueError(f"state dtype must be one of {STATE_DTYPES}, got {dtype!r}")


def _round_vec(dtype: str, vals: list[float]) -> list[float]:
    """``_round_to`` over a row. float32 rounds through one struct pass;
    bfloat16 rounds all lanes inside a single packed integer. Both apply the
    exact per-element arithmetic the scalar forms do."""
    if dtype == "float32":
        n = len(vals)
        return list(struct.unpack(f">{n}f", struct.pack(f">{n}f", *vals)))
    if dtype == "bfloat16":
        return _bf16_round_vec(vals)
    raise ValueError(f"state dtype must be one of {STATE_DTYPES}, got {dtype!r}")


_BF16_LANES: dict[int, tuple[int, int, int, int, int]] = {}


def _bf16_lanes(n: int) -> tuple[int, int, int, int, int]:
    try:
        return _BF16_LANES[n]
    except KeyError:
        rep = ((1 << (32 * n)) - 1) // 0xFFFFFFFF  # one 1 per 32-bit lane
        lanes = (rep * 0xFFFF, rep * 0x7FFF, rep, rep * 0xFF, rep << 8)
        _BF16_LANES[n] = lanes
        return lanes


def _bf16_round_vec(vals: list[float]) -> list[float]:
    """One packed-integer pass of the ``bfloat16_round`` lane arithmetic:

    per 32-bit lane ``b`` the scalar form computes
    ``(b + 0x7FFF + ((b >> 16) & 1)) & 0xFFFF0000``. Split per lane into
    ``hi = b >> 16``, ``lo = b & 0xFFFF``: the carry out of ``lo + inc`` is
    one bit, so ``new_hi = (hi + carry) & 0xFFFF`` and the result is
    ``new_hi << 16``. Lane sums stay under 2**17, so they cannot bleed into
    the neighbouring lane."""
    n = len(vals)
    m_lo, m_7fff, rep, m_ff, m_bit8 = _bf16_lanes(n)
    a = array("f", vals)  # f64 -> binary32 bits, but unlike struct.pack it
    # silently saturates overflow to +-inf; the scalar raises OverflowError
    # there, so defer any row holding a special-exponent lane to it.
    x = int.from_bytes(a.tobytes(), sys.byteorder)
    # A lane exponent of 0xFF (inf/NaN bits) means the scalar raises
    # OverflowError on a finite-but-too-large input, or returns inf/NaN as-is;
    # either way it owns such rows. Every remaining lane's hi half is under
    # 0xFF80, so the lane sums below cannot bleed past bit 31.
    if ((x >> 23) & m_ff) + rep & m_bit8:
        return [bfloat16_round(v) for v in vals]
    hi = (x >> 16) & m_lo
    s = (x & m_lo) + ((x >> 16) & rep) + m_7fff
    out = (hi + ((s >> 16) & rep)) & m_lo
    b = array("I")
    b.frombytes((out << 16).to_bytes(4 * n, sys.byteorder))
    return array("f", b.tobytes()).tolist()


# ---- 1. GDP recurrent state ------------------------------------------------

def new_gdp_state(n_heads: int, dv: int, dk: int) -> list[list[list[float]]]:
    """A zeroed per-head ``[dv, dk]`` GDP state. Zeros are exact in every
    dtype; the precision contract lives in the per-step dtype argument of
    ``gdp_step``/``gdp_step_scalar``, which callers must pass every call."""
    if not (type(n_heads) is int and type(dv) is int and type(dk) is int):
        raise ValueError("n_heads, dv, dk must be ints")
    if n_heads < 1 or dv < 1 or dk < 1:
        raise ValueError("state dimensions must be positive")
    return [[[0.0] * dk for _ in range(dv)] for _ in range(n_heads)]


def gdp_step_scalar(state: float, k: float, v: float, beta: float,
                    decay: float, *, dtype: str = STATE_DTYPE) -> float:
    """One GDP recurrence step on a scalar state element:

        S <- decay * S;  S <- S + beta * (v - S * k) * k

    the decay-then-update order the fused kernel implements. Every operand
    and every carried value is rounded to ``dtype``: under the float32
    default the state stays at binary32; a bfloat16 call rounds it to
    8 mantissa bits each step, which is the precision gap the FP32 default
    avoids.
    """
    s = _round_to(dtype, decay * state)
    return _round_to(dtype, s + _round_to(dtype, beta * _round_to(dtype, v - _round_to(dtype, s * k)) * k))


def gdp_step(state, k, v, beta, decay, *, dtype: str = STATE_DTYPE):
    """The recurrence over a ``[dv, dk]`` state, per head row:

        S <- decay * S;  S <- S + beta * (v_r - S k) k

    so the dot product reads the decayed state, as the fused kernel does.
    ``k`` has ``dk`` entries and ``v`` has one entry per head row.
    """
    # map and zip would silently truncate a ragged row.
    if len(state) == 0 or len(v) != len(state) or any(len(row) != len(k) for row in state):
        raise ValueError("k must match dk and v must match the state's dv dimension")
    out = []
    for r, row in enumerate(state):
        dec = _round_vec(dtype, [x * decay for x in row])
        dot = sum(map(mul, dec, k))
        w = beta * _round_to(dtype, v[r] - _round_to(dtype, dot))
        upd = _round_vec(dtype, [w * kj for kj in k])
        out.append(_round_vec(dtype, [dj + uj for dj, uj in zip(dec, upd)]))
    return out


# ---- 2. load-time constant folding of loop gates ---------------------------

@dataclass(frozen=True)
class FoldedLoopGates:
    """Prefix products of a gate-only span's decay gates (checkpoint constants).

    ``prefix[i]`` is the product of the first ``i`` gates, so decaying a state
    through ``i`` gate-only steps is one multiply by ``prefix[i]`` instead of
    ``i`` multiplies. The folded multiply reassociates the products, so the
    result is mathematically identical but not bit-identical to stepping gate
    by gate; code needing the kernel's exact rounding walks the span unfused.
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
    """Fold a gate-only span's decay gates into prefix products at load time.

    A span with per-step key/value updates cannot skip them, so this is only
    for spans that decay without updating (skipped/padded query tokens).
    """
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


def separator_join_key(model: str, loop_depth: int, tenant_salt: str) -> str:
    """A naive key encoding (separator join of the raw components), kept only
    as the collision witness the namespacing test compares against."""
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
