"""Draft-only vocabulary shortlist for DSpark proposals (Workbook #187).

Port of the draft lm_head row subset from danveloper/frankenstein-engine
(MIT): the draft head only needs argmax over a small candidate set — the
leading rows that carry common tokens, the trailing special-token rows, and
a capped session tail of recently emitted ids — while the target's
full-vocab verify stays lossless. A proposal outside the shortlist merely
verifies worse; emitted tokens are always target-verified, so output is
unchanged.

The gathered weight rows are materialized once per bank and appended
incrementally as tail ids arrive, so the per-round draft lm_head reads
~``lead_rows`` rows instead of the full vocabulary.
"""

import os
from typing import List, Optional

import mlx.core as mx
import mlx.nn as nn


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, "") or default)
    except ValueError:
        return default


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "1").strip().lower() not in ("0", "false", "off", "no")


class _Bank:
    """Gathered row subset of one contiguous lm_head weight range."""

    def __init__(self, lo: int, hi: int, kind: str, cast_dtype=None):
        self.lo = lo
        self.hi = hi
        self.kind = kind  # "dense" or "quant"
        self.cast_dtype = cast_dtype
        self.members: List[int] = []
        self.base_count = 0
        self.w = None
        self.bias = None
        self.scales = None
        self.biases = None
        self.group_size = 0
        self.bits = 0
        self.mode = None
        self.mw2 = None
        self._src = {}

    def add(self, global_ids: List[int], src: dict, mw2_weight):
        """Gather rows for new member ids (global) and append them."""
        local = mx.array([g - self.lo for g in global_ids], dtype=mx.int32)
        gids = mx.array(global_ids, dtype=mx.int32)
        if self.w is None:
            if self.kind == "quant":
                self.w = src["weight"][local]
                self.scales = src["scales"][local]
                if src.get("biases") is not None:
                    self.biases = src["biases"][local]
            else:
                self.w = src["weight"][local]
            if src.get("bias") is not None:
                self.bias = src["bias"][gids]
        elif self.kind == "quant":
            self.w = mx.concatenate([self.w, src["weight"][local]], axis=0)
            self.scales = mx.concatenate([self.scales, src["scales"][local]], axis=0)
            if src.get("biases") is not None:
                self.biases = (
                    self.biases
                    if self.biases is not None
                    else mx.zeros((0,) + tuple(src["biases"].shape[1:]), src["biases"].dtype)
                )
                self.biases = mx.concatenate([self.biases, src["biases"][local]], axis=0)
            if src.get("bias") is not None:
                self.bias = (
                    self.bias if self.bias is not None else mx.zeros((0,), src["bias"].dtype)
                )
                self.bias = mx.concatenate([self.bias, src["bias"][gids]], axis=0)
        else:
            self.w = mx.concatenate([self.w, src["weight"][local]], axis=0)
            if src.get("bias") is not None:
                self.bias = (
                    self.bias if self.bias is not None else mx.zeros((0,), src["bias"].dtype)
                )
                self.bias = mx.concatenate([self.bias, src["bias"][gids]], axis=0)
        if mw2_weight is not None:
            rows = mw2_weight[gids]
            self.mw2 = rows if self.mw2 is None else mx.concatenate([self.mw2, rows], axis=0)
        self.members.extend(global_ids)

    def truncate(self, count: int):
        """Drop tail members past ``count`` (per-request reset)."""
        if len(self.members) <= count:
            return
        del self.members[count:]
        k = count
        self.w = self.w[:k]
        if self.bias is not None:
            self.bias = self.bias[:k]
        if self.scales is not None:
            self.scales = self.scales[:k]
            if self.biases is not None:
                self.biases = self.biases[:k]
        if self.mw2 is not None:
            self.mw2 = self.mw2[:k]


def _head_weight(h):
    """Return ``(weight, bias_or_None)`` for dense lm_head flavours."""
    w = getattr(h, "weight", None)
    if isinstance(w, mx.array) and w.ndim == 2:
        bias = h["bias"] if hasattr(h, "get") and h.get("bias") is not None else None
        return w, bias
    owner = getattr(h, "__self__", None)  # e.g. embed_tokens.as_linear bound method
    w = getattr(owner, "weight", None)
    if isinstance(w, mx.array) and w.ndim == 2:
        return w, None
    return None, None


def _make_banks(lm_head) -> Optional[List[_Bank]]:
    """Split lm_head into contiguous row banks, or None when unsupported."""
    if isinstance(lm_head, nn.QuantizedLinear):
        w = lm_head["weight"]
        bank = _Bank(0, w.shape[0], "quant")
        bank.group_size = lm_head.group_size
        bank.bits = lm_head.bits
        bank.mode = lm_head.mode
        bank._src = {
            "weight": w,
            "scales": lm_head["scales"],
            "biases": lm_head.get("biases"),
            "bias": lm_head.get("bias"),
        }
        return [bank]
    slices = getattr(lm_head, "slices", None)
    if slices is not None and len(slices) and all(
        isinstance(s, mx.array) and s.ndim == 2 for s in slices
    ):
        dtype = getattr(lm_head, "dtype", None)
        banks = []
        lo = 0
        for s in slices:
            bank = _Bank(lo, lo + s.shape[0], "dense", cast_dtype=dtype)
            bank._src = {"weight": s, "bias": None}
            banks.append(bank)
            lo += s.shape[0]
        return banks
    w, bias = _head_weight(lm_head)
    if w is not None:
        bank = _Bank(0, w.shape[0], "dense")
        bank._src = {"weight": w, "bias": bias}
        return [bank]
    return None


class DraftShortlist:
    """Row-subset lm_head evaluator plus id mapping for draft proposals."""

    def __init__(self, lm_head, markov_head=None):
        self.enabled = False
        self._banks: List[_Bank] = []
        self._col_ids: List[int] = []
        self._seen = set()
        self._tail: List[int] = []
        self._markov = None
        self._markov_fallback = None
        self._x_dtype = None
        self.vocab = 0

        if not _env_flag("MLX_OMARCHY_DRAFT_SHORTLIST"):
            return
        banks = _make_banks(lm_head)
        if not banks:
            return
        self.vocab = max(b.hi for b in banks)
        lead = min(_env_int("MLX_OMARCHY_DRAFT_LEAD_ROWS", 65536), self.vocab)
        special = min(_env_int("MLX_OMARCHY_DRAFT_SPECIAL_ROWS", 256), self.vocab)
        self._tail_max = max(0, _env_int("MLX_OMARCHY_DRAFT_TAIL_MAX", 256))
        base_ids = list(
            dict.fromkeys(
                list(range(lead))
                + list(range(max(0, self.vocab - special), self.vocab))
            )
        )
        if len(base_ids) >= self.vocab:
            return  # the shortlist would be the whole vocabulary — no win

        # VanillaMarkov-shaped heads get a gathered w2 subset; anything else
        # falls back to a full bias evaluated then indexed by column ids.
        w1 = getattr(markov_head, "markov_w1", None)
        w2 = getattr(markov_head, "markov_w2", None)
        if w1 is not None and w2 is not None and isinstance(getattr(w2, "weight", None), mx.array):
            self._markov = (w1, w2.weight)
        elif markov_head is not None:
            self._markov_fallback = markov_head

        self._banks = banks
        self._seen = set(base_ids)
        by_bank = {id(b): [] for b in banks}
        for i in base_ids:
            for b in banks:
                if b.lo <= i < b.hi:
                    by_bank[id(b)].append(i)
                    break
        for b in banks:
            members = by_bank[id(b)]
            if members:
                b.add(members, b._src, self._markov[1] if self._markov else None)
            b.base_count = len(b.members)
        cast = next((b.cast_dtype for b in banks if b.cast_dtype is not None), None)
        self._x_dtype = cast
        self._refresh_cols()
        self.enabled = True

    def _refresh_cols(self):
        self._col_ids = [i for b in self._banks for i in b.members]
        self._col_ids_arr = mx.array(self._col_ids, dtype=mx.int32)

    @property
    def size(self) -> int:
        return len(self._col_ids)

    def record(self, ids) -> None:
        """Add newly emitted token ids to the session tail (dedup, capped)."""
        if not self.enabled or self._tail_max <= len(self._tail):
            return
        fresh = []
        for raw in ids:
            i = int(raw)
            if 0 <= i < self.vocab and i not in self._seen:
                self._seen.add(i)
                if len(self._tail) + len(fresh) < self._tail_max:
                    fresh.append(i)
        if not fresh:
            return
        self._tail.extend(fresh)
        for b in self._banks:
            members = [i for i in fresh if b.lo <= i < b.hi]
            if members:
                b.add(members, b._src, self._markov[1] if self._markov else None)
        self._refresh_cols()

    def reset(self) -> None:
        """Drop the session tail; the lead/special base stays gathered."""
        if not self.enabled:
            return
        self._tail = []
        base = []
        for b in self._banks:
            base.extend(b.members[: b.base_count])
        self._seen = set(base)
        for b in self._banks:
            b.truncate(b.base_count)
        self._refresh_cols()

    def logits(self, x: mx.array):
        """Subset logits ``(..., K)`` whose columns map through ``decode``."""
        xin = x.astype(self._x_dtype) if self._x_dtype is not None else x
        parts = []
        for b in self._banks:
            if b.w is None:
                continue
            if b.kind == "quant":
                y = mx.quantized_matmul(
                    xin,
                    b.w,
                    scales=b.scales,
                    biases=b.biases,
                    transpose=True,
                    group_size=b.group_size,
                    bits=b.bits,
                    mode=b.mode,
                )
            else:
                y = xin @ b.w.T
            if b.bias is not None:
                y = y + b.bias
            parts.append(y)
        return mx.concatenate(parts, axis=-1) if len(parts) > 1 else parts[0]

    def markov_bias(self, prev_id: int):
        """Subset bigram bias ``(K,)`` aligned with ``logits`` columns."""
        if self._markov is not None:
            w1, _ = self._markov
            v = w1(mx.array([prev_id], dtype=mx.int32)).reshape(-1)
            parts = [b.mw2 @ v for b in self._banks if b.mw2 is not None]
            return mx.concatenate(parts, axis=-1) if len(parts) > 1 else parts[0]
        if self._markov_fallback is not None:
            return self._markov_fallback.bias(prev_id)[self._col_ids_arr]
        return None

    def decode(self, col: int) -> int:
        """Map a shortlist-column argmax back to the real token id."""
        return self._col_ids[int(col)]
