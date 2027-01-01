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
    return os.environ.get(name, "").strip().lower() in ("1", "true", "on", "yes")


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
        self.use_ring = True
        self.tail_room = 0

    def add(self, global_ids: List[int], src: dict, mw2_weight):
        """Gather rows for new member ids (global) and append them."""
        if self.use_ring:
            self._add_ring(global_ids, src, mw2_weight)
        else:
            self._add_concat(global_ids, src, mw2_weight)
        self.members.extend(global_ids)

    def _alloc(self, cap: int, src: dict, mw2_weight):
        """Allocate row buffers with ``cap`` rows of dead tail capacity."""
        w = src["weight"]
        self.w = mx.zeros((cap,) + tuple(w.shape[1:]), w.dtype)
        if self.kind == "quant":
            self.scales = mx.zeros((cap,) + tuple(src["scales"].shape[1:]), src["scales"].dtype)
            if src.get("biases") is not None:
                self.biases = mx.zeros(
                    (cap,) + tuple(src["biases"].shape[1:]), src["biases"].dtype
                )
        if src.get("bias") is not None:
            self.bias = mx.zeros((cap,), src["bias"].dtype)
        if mw2_weight is not None:
            self.mw2 = mx.zeros((cap,) + tuple(mw2_weight.shape[1:]), mw2_weight.dtype)

    def _grow(self, newcap: int):
        """Relocate active rows into a larger capacity (capacity overflow)."""
        n = len(self.members)
        for name in ("w", "scales", "biases", "bias", "mw2"):
            old = getattr(self, name)
            if old is None:
                continue
            new = mx.zeros((newcap,) + tuple(old.shape[1:]), old.dtype)
            new[:n] = old[:n]
            setattr(self, name, new)

    def _add_ring(self, global_ids: List[int], src: dict, mw2_weight):
        """Scatter gathered rows into the preallocated tail capacity.

        The record() caller bounds the tail at ``tail_max`` ids per bank, so
        one gather+scatter per tensor replaces a full-buffer concatenate.
        """
        local = mx.array([g - self.lo for g in global_ids], dtype=mx.int32)
        gids = mx.array(global_ids, dtype=mx.int32)
        n = len(self.members)
        need = n + len(global_ids)
        if self.w is None:
            self._alloc(need + self.tail_room, src, mw2_weight)
        elif need > self.w.shape[0]:
            self._grow(need + self.tail_room)
        self.w[n:need] = src["weight"][local]
        if self.kind == "quant":
            self.scales[n:need] = src["scales"][local]
            if src.get("biases") is not None:
                if self.biases is None:
                    self.biases = mx.zeros(
                        (self.w.shape[0],) + tuple(src["biases"].shape[1:]),
                        src["biases"].dtype,
                    )
                self.biases[n:need] = src["biases"][local]
        if src.get("bias") is not None:
            if self.bias is None:
                self.bias = mx.zeros((self.w.shape[0],), src["bias"].dtype)
            self.bias[n:need] = src["bias"][gids]
        if mw2_weight is not None:
            if self.mw2 is None:
                self.mw2 = mx.zeros(
                    (self.w.shape[0],) + tuple(mw2_weight.shape[1:]),
                    mw2_weight.dtype,
                )
            self.mw2[n:need] = mw2_weight[gids]

    def _add_concat(self, global_ids: List[int], src: dict, mw2_weight):
        """Legacy append: gather rows and concatenate onto each buffer."""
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

    def truncate(self, count: int):
        """Drop tail members past ``count`` (per-request reset)."""
        if len(self.members) <= count:
            return
        del self.members[count:]
        if self.use_ring:
            # Dead rows past the count are capacity the next add() overwrites;
            # the [:len(members)] views in logits/markov_bias never read them.
            return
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
        return w, h.get("bias") if hasattr(h, "get") else None
    return None, None


def _make_banks(lm_head) -> Optional[List[_Bank]]:
    """Split lm_head into contiguous row banks, or None when unsupported."""
    # Resolve tied embed_tokens.as_linear before treating any rank-2 weight as dense.
    lm_head = getattr(lm_head, "__self__", lm_head)
    if isinstance(lm_head, (nn.QuantizedLinear, nn.QuantizedEmbedding)):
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
        self._col_ids_arr = None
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
        # Opt-in until the ring is measured on real MLX: __setitem__ writes
        # through slice_update, which reuses the buffer only when it can be
        # donated — a still-alive logits() view would make record() copy the
        # whole reserved buffer, worse than the concat it replaces.
        ring = os.environ.get("MLX_OMARCHY_DRAFT_TAIL_RING", "0").strip().lower() not in (
            "0",
            "false",
            "off",
            "no",
        )
        for b in banks:
            b.use_ring = ring
            b.tail_room = self._tail_max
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
        # The array form is only read by the markov-fallback gather; build it
        # lazily so record() pays no dispatch for a path most heads never take.
        self._col_ids_arr = None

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
            n = len(b.members)
            if n == 0 or b.w is None:
                continue
            if b.kind == "quant":
                y = mx.quantized_matmul(
                    xin,
                    b.w[:n],
                    scales=b.scales[:n],
                    biases=b.biases[:n] if b.biases is not None else None,
                    transpose=True,
                    group_size=b.group_size,
                    bits=b.bits,
                    mode=b.mode,
                )
            else:
                y = xin @ b.w[:n].T
            if b.bias is not None:
                y = y + b.bias[:n]
            parts.append(y)
        return mx.concatenate(parts, axis=-1) if len(parts) > 1 else parts[0]

    def markov_bias(self, prev_id: int):
        """Subset bigram bias ``(K,)`` aligned with ``logits`` columns."""
        if self._markov is not None:
            w1, _ = self._markov
            v = w1(mx.array([prev_id], dtype=mx.int32)).reshape(-1)
            parts = [
                b.mw2[: len(b.members)] @ v
                for b in self._banks
                if b.members and b.mw2 is not None
            ]
            return mx.concatenate(parts, axis=-1) if len(parts) > 1 else parts[0]
        if self._markov_fallback is not None:
            if self._col_ids_arr is None:
                self._col_ids_arr = mx.array(self._col_ids, dtype=mx.int32)
            return self._markov_fallback.bias(prev_id)[self._col_ids_arr]
        return None

    def decode(self, col: int) -> int:
        """Map a shortlist-column argmax back to the real token id."""
        return self._col_ids[int(col)]
