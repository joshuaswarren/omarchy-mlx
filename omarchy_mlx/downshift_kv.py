"""Downshift: 3-plane nested INT8->INT4 KV cache tiering (Joshua #14407 prototype).

Quantized pages store affine **three planes** (q, scales, biases) in one slab
span (``omarchy_mlx.allotrope``). Warm blocks use INT8; ``downshift_block``
retiers to INT4 in-place when Q4 packed bytes fit in the span (same shape).

Nested coarse->fine: dequant INT8, re-quant INT4, rewrite the same span.

``DownshiftCache`` mirrors Allotrope's update / dense_view contract.
``kv_tier_footprint`` reports bytes for NeuralSplice conductor tier spill.
"""

from __future__ import annotations

import fcntl
import logging
import os
import sys
import weakref
from array import array
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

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
        self, shape: tuple, dtype: mx.Dtype, coarse_bits: int
    ) -> Span:
        """Reserve span sized for coarse tier; must still hold a later fine pack."""
        coarse = packed_span_nbytes(shape, dtype, coarse_bits)
        fine = packed_span_nbytes(shape, dtype, self.downshift_policy.fine_bits)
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
        sp = self._alloc_quantized_span(tuple(x.shape), x.dtype, fmt.bits)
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

    def downshift_cold_blocks(self, keep_warm_blocks: int) -> int:
        """Downshift all but the last ``keep_warm_blocks`` per (layer, k/v)."""
        saved = 0
        for layer in range(self.n_layers):
            for which in ("k", "v"):
                pages = self.vpt.pages(layer, which)
                n = len(pages)
                for bi in range(max(0, n - keep_warm_blocks)):
                    saved += self.downshift_block(layer, which, bi)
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


class PrefixKVStore:
    """Bounded MLX-LM checkpoints, indexed once under the single-worker lock.

    Only the owning store may add or evict files while the directory is locked.
    """

    def __init__(self, directory, namespace, *, max_entries=8, max_bytes=8 << 30):
        self.directory = Path(directory)
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.tag = sha256(namespace.encode()).hexdigest()
        self.max_entries = max_entries
        self.max_bytes = max_bytes
        fd = os.open(self.directory, os.O_DIRECTORY | os.O_NOFOLLOW)
        self.close = weakref.finalize(self, os.close, fd)
        try:
            info = os.fstat(fd)
            if info.st_uid != os.getuid() or info.st_mode & 0o077:
                raise ValueError("prefix KV directory must be private to the worker user")
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            for temporary in self.directory.glob(".kv1-*.tmp.safetensors"):
                temporary.unlink()
            self._digests: dict[int, set[str]] = {}
            for path in self.directory.glob(f"kv1-{self.tag}-*.safetensors"):
                key = self._checkpoint_key(path)
                if key is not None:
                    count, digest = key
                    self._digests.setdefault(count, set()).add(digest)
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _path(self, count, digest):
        return self.directory / f"kv1-{self.tag}-{count}-{digest}.safetensors"

    def _checkpoint_key(self, path):
        prefix = f"kv1-{self.tag}-"
        if not path.name.startswith(prefix):
            return None
        count, _, digest = path.stem[len(prefix):].partition("-")
        if not count.isascii() or not count.isdecimal():
            return None
        size = int(count)
        if str(size) != count or len(digest) != 64 or any(
            ch not in "0123456789abcdef" for ch in digest
        ):
            return None
        return size, digest

    def _forget(self, count, digest):
        digests = self._digests.get(count)
        if digests is not None:
            digests.discard(digest)
            if not digests:
                del self._digests[count]

    @staticmethod
    def _pack_tokens(tokens):
        packed = array("I", tokens)
        if sys.byteorder != "little":
            packed.byteswap()
        return packed

    def _candidates(self, tokens, min_prefix):
        lengths = sorted(count for count in self._digests if min_prefix < count < len(tokens))
        if not lengths:
            return []
        # Copy/pack once, then hash only the newly covered tokens at each
        # checkpoint boundary. Digests remain compatible with existing files.
        packed = self._pack_tokens(tokens[:lengths[-1]])
        data = memoryview(packed).cast("B")
        hashed = sha256()
        matches = []
        start = 0
        for count in lengths:
            end = count * packed.itemsize
            hashed.update(data[start:end])
            digest = hashed.hexdigest()
            if digest in self._digests[count]:
                matches.append((count, digest))
            start = end
        return matches

    def fetch(self, tokens, min_prefix=0):
        from mlx_lm.models.cache import load_prompt_cache

        from omarchy_mlx.mflashkv_io import drop_file_pages

        for count, digest in reversed(self._candidates(tokens, min_prefix)):
            path = self._path(count, digest)
            try:
                cache = load_prompt_cache(str(path))
                mx.eval([layer.state for layer in cache])
                drop_file_pages(path, touch=True)
                return cache, tokens[count:]
            except FileNotFoundError:
                self._forget(count, digest)
            except (OSError, ValueError, RuntimeError, KeyError) as exc:
                logging.warning("Prefix KV restore failed: %s", exc)
        return None, tokens

    def put(self, tokens, cache):
        from mlx_lm.models.cache import save_prompt_cache

        from omarchy_mlx.mflashkv_io import drop_file_pages

        count, digest = len(tokens), sha256(self._pack_tokens(tokens)).hexdigest()
        path = self._path(count, digest)
        if path.is_file() or sum(layer.nbytes for layer in cache) > self.max_bytes:
            return
        temporary = None
        try:
            with NamedTemporaryFile(dir=self.directory, prefix=".kv1-",
                                    suffix=".tmp.safetensors", delete=False) as file:
                temporary = Path(file.name)
            save_prompt_cache(str(temporary), cache)
            size = temporary.stat().st_size
            if size > self.max_bytes:
                return
            drop_file_pages(temporary, sync=True)
            entries = [(p.stat(), p) for p in self.directory.glob("kv1-*.safetensors")]
            total = sum(s.st_size for s, _ in entries) + size
            for remaining, (info, old) in zip(
                range(len(entries), 0, -1), sorted(entries, key=lambda item: item[0].st_mtime_ns)
            ):
                if remaining < self.max_entries and total <= self.max_bytes:
                    break
                old.unlink()
                key = self._checkpoint_key(old)
                if key is not None:
                    self._forget(*key)
                total -= info.st_size
            temporary.replace(path)
            self._digests.setdefault(count, set()).add(digest)
        except (OSError, ValueError, RuntimeError) as exc:
            logging.warning("Prefix KV checkpoint failed: %s", exc)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)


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
