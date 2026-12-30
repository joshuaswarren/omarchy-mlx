"""Hybrid sliding-window KV: dynamic block-size planning and a zero-copy
ring-buffer eviction path (Joshua #17938, Track 3).

Gemma-4-style hybrids interleave sliding-window attention layers with
full-attention layers (5:1 local:global); Qwen4 and Ling-3.3 variants do
the same. ``omarchy_mlx.allotrope.AllotropeCache`` is append-only - every
block ever stored stays live until ``evict_layer`` drops the whole layer,
so a sliding-window layer pays O(seq_len) memory and O(seq_len) per
``dense_view`` read even though the kernel can only ever see the last W
tokens.

Reference semantics, pure Python, no mlx import: token payloads are opaque
and a "block" is a tuple of them. The quantized-span byte model
(``kv_block_nbytes``) matches ``downshift_kv.packed_span_nbytes`` so memory
figures carry over to the packed INT4/INT8 route.

1. Dynamic block size. ``plan_window_blocks`` picks the block width that
   minimizes retained tokens ``ceil(W/b) * b`` (tie-break: widest block),
   so block width adapts to the window instead of staying pinned at the
   engine default. A window of 4000 keeps 4000 tokens at b=50 instead of
   4032 at b=64.
2. Zero-copy ring-buffer eviction. A sliding-window layer gets
   ``ceil(W/b)`` stationary spans allocated once. When the ring is full,
   the newest full block is written into the oldest block's span in place:
   no alloc, no free, no move of survivors. ``span_allocs`` never exceeds
   the slot count and ``span_frees`` stays zero forever. A single
   ``extend`` larger than the window skips materializing the blocks it
   overwrites within the same call, so even one huge prefill writes at
   most ``ceil(W/b)`` spans.
3. Full-attention layers keep append-all semantics (``NaiveWindowCache``
   with no window) - the kernel reads the whole stream there anyway.
   ``HybridWindowCache`` routes per layer.
4. Parity contract. ``dense_view`` on a ring-backed window layer returns
   exactly the last ``window_tokens`` payloads - identical bytes to the
   append-all baseline's ``flat[-W:]`` on every stream. The naive baseline
   ships the same API so the benchmark and tests compare like for like.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from itertools import islice
from typing import Any

DEFAULT_BLOCK_TOKENS = 64
MIN_BLOCK_TOKENS = 8


def _check_int(name: str, x: Any, minimum: int) -> int:
    if not isinstance(x, int) or isinstance(x, bool) or x < minimum:
        raise ValueError(f"{name} must be an int >= {minimum}, got {x!r}")
    return x


def plan_window_blocks(
    window_tokens: int,
    max_block_tokens: int = DEFAULT_BLOCK_TOKENS,
    min_block_tokens: int = MIN_BLOCK_TOKENS,
) -> tuple[int, int]:
    """Pick ``(block_tokens, ring_slots)`` for a sliding window of
    ``window_tokens``.

    The ring needs ``ceil(W/b)`` slots of ``b`` tokens to cover the window.
    We choose the width that retains the fewest tokens (least KV memory);
    ties go to the widest block (fewest span headers, fewest kernel block
    dispatches). A window smaller than one block degenerates to a
    single-slot ring.
    """
    w = _check_int("window_tokens", window_tokens, 1)
    hi = _check_int("max_block_tokens", max_block_tokens, 1)
    lo = _check_int("min_block_tokens", min_block_tokens, 1)
    if lo > hi:
        raise ValueError(f"min_block_tokens {lo} > max_block_tokens {hi}")
    hi = min(hi, w)
    if hi == w:
        # One block already covers the window: a single slot of W is optimal.
        return w, 1
    best_b, best_cap = hi, -(-w // hi)
    best_held = best_cap * best_b
    # Descending scan: the first minimal-``held`` hit is the widest block.
    for b in range(hi - 1, lo - 1, -1):
        cap = -(-w // b)
        held = cap * b
        if held < best_held:
            best_b, best_cap, best_held = b, cap, held
    return best_b, best_cap


def kv_block_nbytes(
    block_tokens: int,
    kv_heads: int,
    head_dim: int,
    bits: int = 4,
    group_size: int = 64,
    elem_bytes: int = 2,
) -> int:
    """Packed quantized span bytes for one K *or* V block, matching
    ``downshift_kv.packed_span_nbytes``: ``elems*bits/8`` payload plus
    scales and biases at ``elem_bytes`` per group."""
    elems = (
        _check_int("block_tokens", block_tokens, 1)
        * _check_int("kv_heads", kv_heads, 1)
        * _check_int("head_dim", head_dim, 1)
    )
    _check_int("bits", bits, 1)
    _check_int("group_size", group_size, 1)
    _check_int("elem_bytes", elem_bytes, 1)
    return elems * bits // 8 + 2 * (elems // group_size) * elem_bytes


class WindowRingCache:
    """Sliding-window layer cache: ``n_slots`` stationary block spans plus a
    sub-block tail. Full blocks flush into the ring; once full, each new
    block rewrites the oldest slot's span in place (zero-copy eviction).
    A single ``extend`` supplying more full blocks than the ring holds
    materializes only the surviving ``n_slots`` blocks and advances ring
    bookkeeping for the rest, bounding per-call span writes."""

    def __init__(
        self,
        window_tokens: int,
        block_tokens: int | None = None,
        *,
        max_block_tokens: int = DEFAULT_BLOCK_TOKENS,
        min_block_tokens: int = MIN_BLOCK_TOKENS,
    ) -> None:
        self.window_tokens = _check_int("window_tokens", window_tokens, 1)
        if block_tokens is None:
            self.block_tokens, self.n_slots = plan_window_blocks(
                self.window_tokens, max_block_tokens, min_block_tokens
            )
        else:
            self.block_tokens = _check_int("block_tokens", block_tokens, 1)
            self.n_slots = -(-self.window_tokens // self.block_tokens)
        self._slots: list[tuple[Any, ...] | None] = [None] * self.n_slots
        self._head = 0
        self._size = 0
        self._tail: list[Any] = []
        # Span bookkeeping: a slot's span is allocated on first touch and
        # rewritten in place on every wrap - never freed, never moved.
        self.span_allocs = 0
        self.span_frees = 0
        self.overwrites = 0

    def _push_block(self, block: tuple[Any, ...]) -> None:
        if self._size < self.n_slots:
            idx = (self._head + self._size) % self.n_slots
            self._size += 1
            if self._slots[idx] is None:
                self.span_allocs += 1
        else:
            idx = self._head
            self._head = (self._head + 1) % self.n_slots
            self.overwrites += 1
        self._slots[idx] = block

    def _stage(self, tokens: Iterable[Any]) -> int:
        """Append the surviving suffix and return the number of skipped blocks."""
        b = self.block_tokens
        # Exact built-ins allow direct slicing. An arbitrary iterable
        # (including a subclass with custom iteration) must be consumed.
        if type(tokens) in (list, tuple, range, bytes, bytearray, str):
            skip = (len(self._tail) + len(tokens)) // b - self.n_slots
            if skip <= 0:
                self._tail.extend(tokens)
                return 0
            # The first skipped block absorbs any prior partial tail.
            suffix = tokens[skip * b - len(self._tail) :]
            self._tail = suffix if type(suffix) is list else list(suffix)
            return skip

        # Once two rings are staged, the second completely overwrites
        # the first. Discard only whole blocks to preserve alignment.
        capacity = self.n_slots * b
        pending = self._tail.copy()
        stream = iter(tokens)
        skipped = 0
        while True:
            pending.extend(islice(stream, 2 * capacity - len(pending)))
            if len(pending) < 2 * capacity:
                break
            del pending[:capacity]
            skipped += self.n_slots
        extra = len(pending) // b - self.n_slots
        if extra > 0:
            del pending[:extra * b]
            skipped += extra
        self._tail = pending
        return skipped

    def extend(self, tokens: Iterable[Any]) -> None:
        skip = self._stage(tokens)
        b = self.block_tokens
        n_full = (len(self._tail) // b) * b
        if not n_full:
            return
        # Advance head and counters as though each dropped block was pushed.
        if skip:
            fill = min(skip, self.n_slots - self._size)
            self._size += fill
            self.span_allocs += fill
            self._head = (self._head + skip - fill) % self.n_slots
            self.overwrites += skip - fill
        for i in range(0, n_full, b):
            self._push_block(tuple(self._tail[i : i + b]))
        del self._tail[:n_full]

    def dense_view(self) -> tuple[Any, ...]:
        """Last ``window_tokens`` payloads in stream order - byte-identical
        to the append-all baseline's ``flat[-W:]``."""
        flat: list[Any] = []
        n = self.n_slots
        for i in range(self._size):
            flat.extend(self._slots[(self._head + i) % n])
        flat.extend(self._tail)
        if len(flat) > self.window_tokens:
            return tuple(flat[-self.window_tokens :])
        return tuple(flat)

    @property
    def retained_tokens(self) -> int:
        return self._size * self.block_tokens + len(self._tail)

    @property
    def live_spans(self) -> int:
        return self._size

    def footprint_bytes(self, kv_heads: int, head_dim: int, **kw: Any) -> int:
        """Retained quantized span bytes for K+V plus the unpacked tail."""
        nb = kv_block_nbytes(self.block_tokens, kv_heads, head_dim, **kw)
        tok = kv_block_nbytes(1, kv_heads, head_dim, **kw)
        return 2 * (self.live_spans * nb + len(self._tail) * tok)


class NaiveWindowCache:
    """Append-all baseline: today's ``AllotropeCache`` behavior. Every block
    stays live; ``dense_view`` flattens the whole stream and slices - O(n)
    retained memory and O(n) per read. ``window_tokens=None`` keeps all
    tokens (full-attention mode)."""

    def __init__(self, window_tokens: int | None = None, block_tokens: int = DEFAULT_BLOCK_TOKENS) -> None:
        self.window_tokens = (
            None if window_tokens is None else _check_int("window_tokens", window_tokens, 1)
        )
        self.block_tokens = _check_int("block_tokens", block_tokens, 1)
        self._blocks: list[tuple[Any, ...]] = []
        self._tail: list[Any] = []
        self.span_allocs = 0
        self.span_frees = 0
        self.overwrites = 0

    def extend(self, tokens: Iterable[Any]) -> None:
        self._tail.extend(tokens)
        b = self.block_tokens
        n_full = (len(self._tail) // b) * b
        for i in range(0, n_full, b):
            self._blocks.append(tuple(self._tail[i : i + b]))
            self.span_allocs += 1
        if n_full:
            del self._tail[:n_full]

    def dense_view(self) -> tuple[Any, ...]:
        flat: list[Any] = []
        for block in self._blocks:
            flat.extend(block)
        flat.extend(self._tail)
        if self.window_tokens is None or len(flat) <= self.window_tokens:
            return tuple(flat)
        return tuple(flat[-self.window_tokens :])

    @property
    def retained_tokens(self) -> int:
        return len(self._blocks) * self.block_tokens + len(self._tail)

    @property
    def live_spans(self) -> int:
        return len(self._blocks)

    def footprint_bytes(self, kv_heads: int, head_dim: int, **kw: Any) -> int:
        nb = kv_block_nbytes(self.block_tokens, kv_heads, head_dim, **kw)
        tok = kv_block_nbytes(1, kv_heads, head_dim, **kw)
        return 2 * (self.live_spans * nb + len(self._tail) * tok)


class HybridWindowCache:
    """Per-layer router for hybrid sliding-window + full-attention models
    (Gemma 4 / Qwen4 / Ling-3.3): sliding-window layers get a
    ``WindowRingCache``, every other layer gets an append-all
    ``NaiveWindowCache``. Same ``extend``/``dense_view`` contract on both."""

    def __init__(
        self,
        n_layers: int,
        sw_layers: Sequence[int],
        window_tokens: int,
        *,
        max_block_tokens: int = DEFAULT_BLOCK_TOKENS,
        min_block_tokens: int = MIN_BLOCK_TOKENS,
    ) -> None:
        self.n_layers = _check_int("n_layers", n_layers, 1)
        self.sw_layers = frozenset(_check_int("sw_layers[]", l, 0) for l in sw_layers)
        for l in self.sw_layers:
            if l >= self.n_layers:
                raise ValueError(f"sw_layers entry {l} >= n_layers {self.n_layers}")
        self.window_tokens = _check_int("window_tokens", window_tokens, 1)
        self.block_plans = {
            l: plan_window_blocks(self.window_tokens, max_block_tokens, min_block_tokens)
            for l in self.sw_layers
        }
        self._caches = {
            l: (
                WindowRingCache(
                    self.window_tokens,
                    self.block_plans[l][0],
                    max_block_tokens=max_block_tokens,
                    min_block_tokens=min_block_tokens,
                )
                if l in self.sw_layers
                else NaiveWindowCache(None, max_block_tokens)
            )
            for l in range(self.n_layers)
        }

    def layer_mode(self, layer: int) -> str:
        _check_int("layer", layer, 0)
        if layer >= self.n_layers:
            raise ValueError(f"layer {layer} >= n_layers {self.n_layers}")
        return "sliding-window" if layer in self.sw_layers else "full"

    def update(self, layer: int, tokens: Iterable[Any]) -> None:
        _check_int("layer", layer, 0)
        if layer >= self.n_layers:
            raise ValueError(f"layer {layer} >= n_layers {self.n_layers}")
        self._caches[layer].extend(tokens)

    def dense_view(self, layer: int) -> tuple[Any, ...]:
        _check_int("layer", layer, 0)
        if layer >= self.n_layers:
            raise ValueError(f"layer {layer} >= n_layers {self.n_layers}")
        return self._caches[layer].dense_view()

    def cache_for(self, layer: int) -> WindowRingCache | NaiveWindowCache:
        return self._caches[layer]

    def footprint_bytes(self, kv_heads: int, head_dim: int, **kw: Any) -> int:
        return sum(c.footprint_bytes(kv_heads, head_dim, **kw) for c in self._caches.values())

    def span_stats(self) -> dict[str, int]:
        return {
            "span_allocs": sum(c.span_allocs for c in self._caches.values()),
            "span_frees": sum(c.span_frees for c in self._caches.values()),
            "overwrites": sum(c.overwrites for c in self._caches.values()),
        }
