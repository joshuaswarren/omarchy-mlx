"""Downshift: 3-plane nested INT8->INT4 KV cache tiering (Joshua #14407 prototype).

Quantized pages store affine **three planes** (q, scales, biases) in one slab
span (``omarchy_mlx.allotrope``). Warm blocks use INT8; ``downshift_block``
retiers to INT4 in-place when Q4 packed bytes fit in the span (same shape).

Nested coarse->fine: dequant INT8, re-quant INT4, rewrite the same span.

``DownshiftCache`` mirrors Allotrope's update / dense_view contract.
``kv_tier_footprint`` reports bytes for NeuralSplice conductor tier spill.
"""

from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx

from omarchy_mlx.allotrope import (
    GROUP_SIZE,
    TOKENS_PER_BLOCK,
    AllotropeCache,
    Format,
    LayeredCaches,
    Page,
    Policy,
    Precision,
    Span,
    _pack_quantized,
    _packed_sizes,
)


@dataclass
class DownshiftPolicy(Policy):
    """Middle layers: store INT8 first; cold blocks downshift to INT4."""

    coarse_bits: int = Precision.Q8
    fine_bits: int = Precision.Q4

    def format_for(self, layer: int, n_layers: int, block_idx: int) -> Format:
        base = super().format_for(layer, n_layers, block_idx)
        if base.bits == Precision.FP16:
            return base
        return Format(self.coarse_bits, base.group_size)


def packed_span_nbytes(
    shape: tuple, dtype: mx.Dtype, bits: int, group_size: int = GROUP_SIZE
) -> int:
    fmt = Format(bits, group_size)
    if not fmt.quantized:
        b, h, t, d = shape
        return int(b * h * t * d) * mx.array(0, dtype=dtype).itemsize
    q_b, sc_b, _ = _packed_sizes(shape, dtype, fmt)
    return q_b + sc_b + sc_b


def _pages_per_batch(page: Page, dense_bytes: int) -> int:
    page_bytes = packed_span_nbytes(page.shape, page.dtype, Precision.FP16)
    return max(1, dense_bytes // page_bytes)


def kv_tier_footprint(
    n_layers: int,
    n_tokens: int,
    n_heads_kv: int,
    head_dim: int,
    *,
    dtype: mx.Dtype = mx.bfloat16,
    tokens_per_block: int = TOKENS_PER_BLOCK,
    coarse_bits: int = Precision.Q8,
    fine_bits: int = Precision.Q4,
    fine_block_fraction: float = 0.5,
) -> dict[str, int]:
    """Byte budget for conductor spill: dense tail + Q8 warm + Q4 cold blocks."""
    if not isinstance(tokens_per_block, int) or isinstance(tokens_per_block, bool) \
            or tokens_per_block < 1:
        raise ValueError(f"tokens_per_block must be a positive int, got {tokens_per_block!r}")
    n_blocks = max(1, (n_tokens + tokens_per_block - 1) // tokens_per_block)
    n_fine = int(n_blocks * fine_block_fraction)
    n_coarse = n_blocks - n_fine
    tpb = tokens_per_block
    block_shape = (1, n_heads_kv, tpb, head_dim)
    fine_per = packed_span_nbytes(block_shape, dtype, fine_bits) * 2 * n_layers * n_fine
    warm_b = (
        packed_span_nbytes(block_shape, dtype, coarse_bits) * 2 * n_layers * n_coarse
    )
    pending = n_tokens % tokens_per_block
    dense_tail = 0
    if pending:
        tail_shape = (1, n_heads_kv, pending, head_dim)
        dense_tail = (
            packed_span_nbytes(tail_shape, dtype, Precision.FP16) * 2 * n_layers
        )
    total = warm_b + fine_per + dense_tail
    return {
        "kv_bytes_coarse_warm": warm_b,
        "kv_bytes_fine_downshifted": fine_per,
        "kv_bytes_dense_tail": dense_tail,
        "kv_bytes_total": total,
        "n_blocks": n_blocks,
        "n_fine_blocks_per_layer": n_fine,
    }


def _pad_to_span(packed: mx.array, span_nbytes: int) -> mx.array:
    n = int(packed.size)
    if n == span_nbytes:
        return packed
    if n > span_nbytes:
        raise ValueError(f"packed {n} B exceeds span {span_nbytes} B")
    pad = mx.zeros((span_nbytes - n,), dtype=mx.uint8)
    return mx.concatenate([packed, pad])


class DownshiftCache(AllotropeCache):
    """Allotrope slab cache with in-span INT8->INT4 downshift."""

    def __init__(
        self,
        n_layers: int,
        capacity_bytes: int,
        policy: DownshiftPolicy | None = None,
        tokens_per_block: int = TOKENS_PER_BLOCK,
    ):
        pol = policy or DownshiftPolicy()
        super().__init__(n_layers, capacity_bytes, pol, tokens_per_block)
        self.downshift_policy: DownshiftPolicy = pol

    def _alloc_quantized_span(
        self, shape: tuple, dtype: mx.Dtype, coarse_fmt: Format
    ) -> Span:
        """Reserve a span for either tier at the page's group size."""
        coarse = packed_span_nbytes(shape, dtype, coarse_fmt.bits, coarse_fmt.group_size)
        fine = packed_span_nbytes(
            shape, dtype, self.downshift_policy.fine_bits, coarse_fmt.group_size
        )
        return self.slab.alloc(max(coarse, fine))

    def _store_block(self, layer: int, which: str, block_idx: int, x: mx.array) -> None:
        fmt = self.policy.format_for(layer, self.n_layers, block_idx)
        if not fmt.quantized:
            packed = mx.reshape(mx.view(mx.contiguous(x), mx.uint8), (-1,))
            sp = self.slab.alloc(int(packed.size))
            self.slab.write(sp, packed)
            self.vpt.append(
                layer, which, Page(sp, fmt, int(x.shape[2]), x.dtype, tuple(x.shape))
            )
            return
        q, sc, bi = mx.quantize(x, group_size=fmt.group_size, bits=fmt.bits)
        packed = _pack_quantized(q, sc, bi)
        sp = self._alloc_quantized_span(tuple(x.shape), x.dtype, fmt)
        self.slab.write(sp, _pad_to_span(packed, sp.nbytes))
        self.vpt.append(
            layer, which, Page(sp, fmt, int(x.shape[2]), x.dtype, tuple(x.shape))
        )

    def downshift_block(self, layer: int, which: str, block_index: int) -> int:
        """Retier one page INT8->INT4 in the same slab span. Returns bytes saved."""
        pages = self.vpt.pages(layer, which)
        if block_index < 0 or block_index >= len(pages):
            raise IndexError(f"block {block_index} out of range ({len(pages)} pages)")
        page = pages[block_index]
        if page.fmt.bits != self.downshift_policy.coarse_bits:
            return 0
        fine_fmt = Format(self.downshift_policy.fine_bits, page.fmt.group_size)
        dense = self._read_block(page)
        q, sc, bi = mx.quantize(
            dense, group_size=fine_fmt.group_size, bits=fine_fmt.bits
        )
        packed = _pack_quantized(q, sc, bi)
        mx.eval(packed)
        if int(packed.size) > page.span.nbytes:
            raise ValueError("fine pack exceeds coarse span")
        self.slab.write(page.span, _pad_to_span(packed, page.span.nbytes))
        pages[block_index] = Page(
            page.span, fine_fmt, page.n_tokens, page.dtype, page.shape
        )
        before = page.span.nbytes
        after = int(packed.size)
        return max(0, before - after)

    def downshift_cold_blocks(
        self, keep_warm_blocks: int, *, batch_dense_bytes: int = 0
    ) -> int:
        """Retier cold pages serially unless a positive dense-stack budget is given."""
        saved = 0
        for layer in range(self.n_layers):
            for which in ("k", "v"):
                pages = self.vpt.pages(layer, which)
                cold = range(max(0, len(pages) - keep_warm_blocks))
                if batch_dense_bytes > 0 and len(cold) > 1:
                    saved += self._downshift_batch(layer, which, pages, cold, batch_dense_bytes)
                    continue
                for bi in cold:
                    saved += self.downshift_block(layer, which, bi)
        return saved

    def _downshift_batch(
        self, layer: int, which: str, pages: list[Page], cold: range, dense_bytes: int
    ) -> int:
        """Partition cold pages before stacking or choosing their fine format."""
        groups: dict[tuple[tuple, mx.Dtype, int], list[int]] = {}
        for block_index in cold:
            page = pages[block_index]
            if page.fmt.bits == self.downshift_policy.coarse_bits:
                key = (page.shape, page.dtype, page.fmt.group_size)
                groups.setdefault(key, []).append(block_index)

        saved = 0
        for group in groups.values():
            size = _pages_per_batch(pages[group[0]], dense_bytes)
            for start in range(0, len(group), size):
                batch = group[start:start + size]
                if len(batch) == 1:
                    saved += self.downshift_block(layer, which, batch[0])
                else:
                    saved += self._downshift_group(pages, batch)
        return saved

    def _downshift_group(self, pages: list[Page], group: list[int]) -> int:
        first = pages[group[0]]
        fine_fmt = Format(self.downshift_policy.fine_bits, first.fmt.group_size)
        dense = mx.stack([self._read_block(pages[block_index]) for block_index in group])
        q, sc, bias = mx.quantize(dense, group_size=fine_fmt.group_size, bits=fine_fmt.bits)
        packed = _pack_quantized(q, sc, bias)
        # _pack_quantized lays the stacked bytes out region-major: all q
        # words, then all scales, then all biases. Page i's span payload is
        # therefore three per-page slices, one per region — never one
        # contiguous run.
        q_b, sc_b, bi_b = _packed_sizes(first.shape, first.dtype, fine_fmt)
        n = len(group)
        saved = 0
        for i, block_index in enumerate(group):
            page = pages[block_index]
            q_lo, q_hi = i * q_b, (i + 1) * q_b
            run = mx.concatenate([
                packed[q_lo:q_hi],
                packed[n * q_b + i * sc_b : n * q_b + (i + 1) * sc_b],
                packed[n * (q_b + sc_b) + i * bi_b : n * (q_b + sc_b) + (i + 1) * bi_b],
            ])
            if int(run.size) > page.span.nbytes:
                raise ValueError("fine pack exceeds coarse span")
            self.slab.write(page.span, _pad_to_span(run, page.span.nbytes))
            pages[block_index] = Page(
                page.span, fine_fmt, page.n_tokens, page.dtype, page.shape
            )
            saved += max(0, page.span.nbytes - int(run.size))
        # Materialize the writes now so later batches don't retain this packed buffer.
        chunks = {pages[i].span.offset // self.slab.CHUNK for i in group}
        mx.eval([self.slab.chunks[i] for i in chunks])
        return saved

    def tier_stats(self) -> dict[str, int]:
        q8_pages = q4_pages = fp_pages = 0
        used = self.slab.used_bytes
        for _, pages in self.vpt.all_pages():
            for p in pages:
                if p.fmt.bits == Precision.FP16:
                    fp_pages += 1
                elif p.fmt.bits == Precision.Q8:
                    q8_pages += 1
                elif p.fmt.bits == Precision.Q4:
                    q4_pages += 1
        return {
            "slab_used_bytes": used,
            "pages_fp16": fp_pages,
            "pages_q8": q8_pages,
            "pages_q4": q4_pages,
        }


def direct_q4_reference(
    cache: LayeredCaches, layer: int, which: str, block_index: int
) -> mx.array:
    """LayeredCaches block dequant at Q4 (parity target after downshift)."""
    blocks = []
    for kind, fmt, _nt, _dtype, _shape, payload in cache._store.get((layer, which), []):
        if kind == "q":
            q, sc, bi = payload
            blocks.append(
                mx.dequantize(q, sc, bi, group_size=fmt.group_size, bits=fmt.bits)
            )
        else:
            blocks.append(payload)
    return blocks[block_index]
