"""Allotrope-style unified mixed-precision KV slab allocator + virtual page table.

Port of the storage layer of "Unifying Mixed-Precision KV Cache Policies for LLM
Serving with Allotrope" (arXiv:2612.14202): one unified byte arena shares memory
across heterogeneous pages, a virtual page table maps logical (layer, kv, block)
slots to physical spans, and a format abstraction makes every mixed-precision
policy a combination of per-layer/per-region precision choices over the same
codecs. Pages carry the production affine format (`mx.quantize`, group_size 64,
bits 4 or 8 — the same triple layout `QuantizedKV` uses in mlx-serve) or raw
fp16/bf16 bytes; attention keeps the composable contract — a `dense_view`
stages each layer's K/V back to a contiguous dense tensor for the fused SDPA
kernels, the same `denseView` contract mlx-serve's `KVCache` already serves.

Layout inside a span: [packed q bytes][scales bytes][biases bytes] for quantized
pages (all three flattened row-major over [B, H, T, D]), or the raw value bytes
for dense pages. The allocator is a first-fit free-list over one pre-allocated
uint8 arena with neighbour coalescing on free — savings are real bytes, since a
Q4 block occupies roughly a quarter of its dense span.

`AllotropeCache` mirrors the per-model KV contract (`update`, `dense_view`,
`n_tokens`) that serve adapters can drop in behind a policy — including the
one-token decode step: a sub-block tail buffers dense outside the slab until a
full `tokens_per_block` block lands, so decode mints no pages and `dense_view`
never concatenates O(tokens) parts. `LayeredCaches` is the naive per-layer
reference used by the parity gate.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from operator import attrgetter

import mlx.core as mx

GROUP_SIZE = 64
TOKENS_PER_BLOCK = 64
_SPAN_OFFSET = attrgetter("offset")


class Precision:
    FP16 = 16
    Q8 = 8
    Q4 = 4

    ALL = (FP16, Q8, Q4)


@dataclass(frozen=True)
class Format:
    """One page codec: bits 16 = dense passthrough, 8/4 = affine triple."""

    bits: int
    group_size: int = GROUP_SIZE

    def __post_init__(self):
        if self.bits not in Precision.ALL:
            raise ValueError(f"unsupported KV page precision: {self.bits}")
        if self.bits != Precision.FP16 and self.group_size <= 0:
            raise ValueError("quantized pages need a positive group_size")

    @property
    def quantized(self) -> bool:
        return self.bits != Precision.FP16


@dataclass
class Policy:
    """The paper's four precision dimensions, reduced to the two that change a
    block's format: which layer, and whether the block is an attention sink.
    First/last `anchor_layers` and the first `sink_blocks` of every layer stay
    at `anchor_bits`; everything else takes `mid_bits`."""

    anchor_layers: int = 2
    anchor_bits: int = Precision.FP16
    mid_bits: int = Precision.Q8
    sink_blocks: int = 1

    def format_for(self, layer: int, n_layers: int, block_idx: int) -> Format:
        if layer < self.anchor_layers or layer >= n_layers - self.anchor_layers:
            return Format(self.anchor_bits)
        if block_idx < self.sink_blocks:
            return Format(self.anchor_bits)
        return Format(self.mid_bits)


@dataclass
class Span:
    offset: int
    nbytes: int


class SlabFull(Exception):
    pass


class Slab:
    """One logical uint8 arena; variable-length spans over a first-fit
    free list with neighbour coalescing. MLX caps a single array at
    2**31 elements, so the arena is a list of CHUNK-byte segments and
    every free span stays inside one segment — a page never crosses
    a chunk boundary."""

    CHUNK = 256 << 20

    def __init__(self, capacity_bytes: int):
        self.capacity = capacity_bytes
        n_chunks = -(-capacity_bytes // self.CHUNK)
        self.chunks = [mx.zeros((min(self.CHUNK, capacity_bytes - i * self.CHUNK),), dtype=mx.uint8)
                       for i in range(n_chunks)]
        # free spans are pre-segmented so no returned span crosses a chunk
        self._free = [Span(i * self.CHUNK, int(c.size)) for i, c in enumerate(self.chunks)]

    @property
    def used_bytes(self) -> int:
        return self.capacity - sum(s.nbytes for s in self._free)

    @property
    def free_spans(self) -> int:
        return len(self._free)

    def _chunk_of(self, span: Span) -> mx.array:
        return self.chunks[span.offset // self.CHUNK]

    def write(self, span: Span, data: mx.array) -> None:
        chunk = self._chunk_of(span)
        off = span.offset % self.CHUNK
        chunk[off : off + data.size] = data

    def read(self, span: Span) -> mx.array:
        chunk = self._chunk_of(span)
        off = span.offset % self.CHUNK
        return chunk[off : off + span.nbytes]

    def alloc(self, nbytes: int) -> Span:
        for i, span in enumerate(self._free):
            if span.nbytes >= nbytes:
                self._free[i] = Span(span.offset + nbytes, span.nbytes - nbytes)
                if self._free[i].nbytes == 0:
                    self._free.pop(i)
                return Span(span.offset, nbytes)
        raise SlabFull(f"{nbytes} bytes requested, {self.capacity - self.used_bytes} free")

    def free(self, span: Span) -> None:
        free = self._free
        start, end = span.offset, span.offset + span.nbytes
        chunk = start // self.CHUNK
        i = bisect_right(free, start, key=_SPAN_OFFSET)
        if i < len(free) and (right := free[i]).offset == end and end // self.CHUNK == chunk:
            right.offset = start
            right.nbytes += span.nbytes
        else:
            right = Span(start, span.nbytes)
            free.insert(i, right)
        if i:
            left = free[i - 1]
            if left.offset + left.nbytes == start and left.offset // self.CHUNK == chunk:
                left.nbytes += right.nbytes
                free.pop(i)


@dataclass
class Page:
    span: Span
    fmt: Format
    n_tokens: int
    dtype: mx.Dtype
    shape: tuple  # [B, H, T, D] of the stored block


def _page_runs(pages: list[Page], chunk_bytes: int):
    """Consecutive logical pages with a common physical stride in one chunk."""
    run: list[Page] = []
    step = 0
    for page in pages:
        eligible = (page.fmt.bits in (Precision.Q4, Precision.Q8) and page.fmt.group_size == 64
                    and page.dtype == mx.bfloat16 and page.span.offset % 4 == 0)
        if not eligible:
            if run:
                yield run
                run, step = [], 0
            yield [page]
            continue
        if run:
            first, last = run[0], run[-1]
            gap = page.span.offset - last.span.offset
            if (page.fmt != first.fmt or page.shape != first.shape or page.span.nbytes != first.span.nbytes
                    or page.span.offset // chunk_bytes != first.span.offset // chunk_bytes
                    or gap < first.span.nbytes or (step and gap != step)):
                yield run
                run, step = [], 0
            else:
                step = gap
        run.append(page)
    if run:
        yield run


class VirtualPageTable:
    """(layer, which) -> ordered list of Pages; the logical->physical map."""

    def __init__(self):
        self._pages: dict[tuple[int, str], list[Page]] = {}

    def append(self, layer: int, which: str, page: Page) -> None:
        self._pages.setdefault((layer, which), []).append(page)

    def pages(self, layer: int, which: str) -> list[Page]:
        return self._pages.get((layer, which), [])

    def all_pages(self):
        for key in sorted(self._pages):
            yield key, self._pages[key]

    def clear_layer(self, layer: int) -> list[Page]:
        out = []
        for key in [k for k in self._pages if k[0] == layer]:
            out.extend(self._pages.pop(key))
        return out


def _pack_quantized(q: mx.array, scales: mx.array, biases: mx.array) -> mx.array:
    """Flatten the affine triple into one contiguous byte run."""
    parts = []
    for arr in (q, scales, biases):
        parts.append(mx.reshape(mx.view(mx.contiguous(arr), mx.uint8), (-1,)))
    return mx.concatenate(parts)


def _packed_sizes(shape: tuple, dtype: mx.Dtype, fmt: Format) -> tuple[int, int, int]:
    b, h, t, d = shape
    assert d % fmt.group_size == 0, f"head_dim {d} not divisible by group {fmt.group_size}"
    elem = dtype.size  # scales/biases carry the input dtype
    sc_b = b * h * t * (d // fmt.group_size) * elem
    q_b = b * h * t * (d * fmt.bits) // 8
    return q_b, sc_b, sc_b


class AllotropeCache:
    """Unified-slab KV cache: one arena, mixed-precision pages, a virtual page
    table, and a dense staging view that keeps fused SDPA inputs unchanged."""

    def __init__(self, n_layers: int, capacity_bytes: int, policy: Policy | None = None,
                 tokens_per_block: int = TOKENS_PER_BLOCK):
        if not isinstance(tokens_per_block, int) or isinstance(tokens_per_block, bool) \
                or tokens_per_block < 1:
            raise ValueError(f"tokens_per_block must be a positive int, got {tokens_per_block!r}")
        self.n_layers = n_layers
        self.policy = policy or Policy()
        self.tokens_per_block = tokens_per_block
        self.slab = Slab(capacity_bytes)
        self.vpt = VirtualPageTable()
        # Dense sub-block tails, (layer, kv) -> [B, H, <block] rows, staged
        # outside the slab so a stored page is always a full block.
        self._pending: dict[tuple[int, str], mx.array] = {}

    def n_tokens(self, layer: int) -> int:
        # update only stores full blocks; partial blocks stay in _pending.
        n = len(self.vpt.pages(layer, "k")) * self.tokens_per_block
        pend = self._pending.get((layer, "k"))
        return n + (0 if pend is None else int(pend.shape[2]))

    def _store_block(self, layer: int, which: str, block_idx: int, x: mx.array) -> None:
        fmt = self.policy.format_for(layer, self.n_layers, block_idx)
        if fmt.quantized:
            q, sc, bi = mx.quantize(x, group_size=fmt.group_size, bits=fmt.bits)
            packed = _pack_quantized(q, sc, bi)
        else:
            packed = mx.reshape(mx.view(mx.contiguous(x), mx.uint8), (-1,))
        span = self.slab.alloc(int(packed.size))
        self.slab.write(span, packed)
        self.vpt.append(layer, which, Page(span, fmt, int(x.shape[2]), x.dtype, tuple(x.shape)))

    def update(self, layer: int, keys: mx.array, values: mx.array) -> None:
        assert keys.shape == values.shape, "K and V blocks must share a shape"
        for which, x in (("k", keys), ("v", values)):
            pend = self._pending.get((layer, which))
            buf = x if pend is None else mx.concatenate([pend, x], axis=2)
            n_full = (buf.shape[2] // self.tokens_per_block) * self.tokens_per_block
            base = len(self.vpt.pages(layer, which))
            for i in range(0, n_full, self.tokens_per_block):
                j = i + self.tokens_per_block
                self._store_block(layer, which, base + i // self.tokens_per_block, buf[:, :, i:j, :])
            if n_full < buf.shape[2]:
                self._pending[(layer, which)] = buf[:, :, n_full:, :]
            else:
                self._pending.pop((layer, which), None)

    def _read_block(self, page: Page) -> mx.array:
        raw = self.slab.read(page.span)
        b, h, t, d = page.shape
        if not page.fmt.quantized:
            return mx.reshape(mx.view(raw, page.dtype), page.shape)
        q_b, sc_b, bi_b = _packed_sizes(page.shape, page.dtype, page.fmt)
        q = mx.reshape(mx.view(raw[:q_b], mx.uint32), (b, h, t, (d * page.fmt.bits) // 32))
        sc = mx.reshape(mx.view(raw[q_b : q_b + sc_b], page.dtype), (b, h, t, d // page.fmt.group_size))
        end = q_b + sc_b + bi_b
        bi = mx.reshape(mx.view(raw[q_b + sc_b : end], page.dtype), (b, h, t, d // page.fmt.group_size))
        return mx.dequantize(q, sc, bi, group_size=page.fmt.group_size, bits=page.fmt.bits)

    def _read_run(self, pages: list[Page]) -> mx.array:
        first, last = pages[0], pages[-1]
        step = pages[1].span.offset - first.span.offset
        raw = self.slab.read(Span(first.span.offset, last.span.offset + last.span.nbytes - first.span.offset))
        b, h, t, d = first.shape
        count = len(pages)
        q_b, sc_b, _ = _packed_sizes(first.shape, first.dtype, first.fmt)

        def view(dtype, item_bytes, width, offset):
            # View the whole enclosing byte span before making the
            # [B,H,page,T,width] strided alias; no packing or transpose copy.
            typed = mx.view(raw, dtype)
            return mx.as_strided(typed, (b, h, count, t, width),
                                 (h * t * width, t * width, step // item_bytes, width, 1),
                                 offset // item_bytes)

        group_size, bits = first.fmt.group_size, first.fmt.bits
        groups = d // group_size
        q = view(mx.uint32, 4, d * bits // 32, 0)
        scales = view(first.dtype, 2, groups, q_b)
        biases = view(first.dtype, 2, groups, q_b + sc_b)
        dense = mx.dequantize(q, scales, biases, group_size=group_size, bits=bits)
        return dense.reshape(b, h, count * t, d)

    def dense_view(self, layer: int, *, coalesce: bool = False) -> tuple[mx.array, mx.array]:
        """Stage pages in token order for fused SDPA.

        Coalescing uses one dequantization per regular Q4/Q8 BF16 run.
        Enable MLX_OMARCHY_KV_PAGE_DEQUANT=1 on Vulkan for direct slab reads.
        """
        out = []
        for which in ("k", "v"):
            pages = self.vpt.pages(layer, which)
            if coalesce:
                # Very short runs do not amortize the path change. Dense,
                # misaligned, irregular and cross-chunk pages stay on the
                # original path.
                parts = [part for run in _page_runs(pages, self.slab.CHUNK)
                         for part in ([self._read_run(run)] if len(run) >= 4
                                      else [self._read_block(p) for p in run])]
            else:
                parts = [self._read_block(p) for p in pages]
            pend = self._pending.get((layer, which))
            if pend is not None:
                parts.append(pend)
            if not parts:
                raise KeyError(f"layer {layer} has no {which} pages")
            out.append(mx.concatenate(parts, axis=2))
        return out[0], out[1]

    def evict_layer(self, layer: int) -> int:
        freed = 0
        self._pending.pop((layer, "k"), None)
        self._pending.pop((layer, "v"), None)
        for page in self.vpt.clear_layer(layer):
            freed += page.span.nbytes
            self.slab.free(page.span)
        return freed


class LayeredCaches:
    """Naive reference: the same policy and codecs, one independent array list
    per (layer, kv) — no shared arena. The parity gate compares `dense_view`
    byte-for-byte against `AllotropeCache`."""

    def __init__(self, n_layers: int, policy: Policy | None = None,
                 tokens_per_block: int = TOKENS_PER_BLOCK):
        self.n_layers = n_layers
        self.policy = policy or Policy()
        self.tokens_per_block = tokens_per_block
        self._store: dict[tuple[int, str], list] = {}
        self._pending: dict[tuple[int, str], mx.array] = {}
        self._bytes = 0

    def n_tokens(self, layer: int) -> int:
        n = sum(t for _, t, _ in self._store.get((layer, "k"), []))
        pend = self._pending.get((layer, "k"))
        return n + (0 if pend is None else int(pend.shape[2]))

    @property
    def used_bytes(self) -> int:
        return self._bytes

    def _store_block(self, layer: int, which: str, block_idx: int, x: mx.array) -> None:
        fmt = self.policy.format_for(layer, self.n_layers, block_idx)
        if fmt.quantized:
            entry = ("q", fmt, x.shape[2], x.dtype, tuple(x.shape),
                     mx.quantize(x, group_size=fmt.group_size, bits=fmt.bits))
            elem = mx.array(0, dtype=x.dtype).itemsize
            self._bytes += int(x.size * fmt.bits // 8) + 2 * int(x.size // fmt.group_size) * elem
        else:
            entry = ("d", fmt, x.shape[2], x.dtype, tuple(x.shape), x)
            self._bytes += int(x.size) * mx.array(0, dtype=x.dtype).itemsize
        self._store.setdefault((layer, which), []).append(entry)

    def update(self, layer: int, keys: mx.array, values: mx.array) -> None:
        for which, x in (("k", keys), ("v", values)):
            pend = self._pending.get((layer, which))
            buf = x if pend is None else mx.concatenate([pend, x], axis=2)
            n_full = (buf.shape[2] // self.tokens_per_block) * self.tokens_per_block
            base = len(self._store.get((layer, which), []))
            for i in range(0, n_full, self.tokens_per_block):
                j = i + self.tokens_per_block
                self._store_block(layer, which, base + i // self.tokens_per_block, buf[:, :, i:j, :])
            if n_full < buf.shape[2]:
                self._pending[(layer, which)] = buf[:, :, n_full:, :]
            else:
                self._pending.pop((layer, which), None)

    def dense_view(self, layer: int) -> tuple[mx.array, mx.array]:
        out = []
        for which in ("k", "v"):
            blocks = []
            for block in self._store.get((layer, which), []):
                kind, fmt, payload = block[0], block[1], block[5]
                if kind == "q":
                    q, sc, bi = payload
                    blocks.append(mx.dequantize(q, sc, bi, group_size=fmt.group_size, bits=fmt.bits))
                else:
                    blocks.append(payload)
            pend = self._pending.get((layer, which))
            if pend is not None:
                blocks.append(pend)
            if not blocks:
                raise KeyError(f"layer {layer} has no {which} blocks")
            out.append(mx.concatenate(blocks, axis=2))
        return out[0], out[1]
