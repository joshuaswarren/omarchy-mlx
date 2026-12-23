# KVQSA: KV-cache query-sparse attention for the Muse Glimmer 1.5 global
# (NoPE full-attention) layers — clean-room prototype (#15733).
#
# The 13 global layers hold the whole context in a fractional-Q4 KV cache.
# Dense decode reads and dequantizes every cached K/V row on every token, so
# decode cost grows linearly with context. KVQSA keeps the *attention* cost
# flat past a pinned recent window:
#
#   * Block keys: K rows are mean-pooled over aligned blocks of
#     ``block_ratio`` (r=4) tokens. Sums/counts are kept in a sealed+pending
#     layout so per-token updates touch only a 64-block pending window
#     (amortized O(1)); the sealed region is one contiguous fp32 tensor.
#   * Routing: each query group scores every block with ReLU(q . block_key)
#     summed over ``route_heads`` (4Q) sampled query heads per KV group and
#     over the KV heads, then keeps the top ``sparse_tokens`` (1K) worth of
#     blocks.
#   * PIN_RECENT: the newest ``pin_recent`` (12288) tokens are always
#     gathered; routing only covers the older region.
#   * Gather: selected block members plus the pinned tail are gathered from
#     the *packed* Q4 store in ascending cache order and only the gathered
#     rows are dequantized. The dense path dequantizes all T rows.
#
# The gathered K/V are the same packed codes the dense path reads, so the
# attention math over the selected set is exact; what changes is which keys
# participate. When the selection covers the whole cache the sparse path
# falls back to the dense path (bit-identical).
#
# Scope: decode-shaped calls (L <= ``max_sparse_prompt``). Longer prompts
# keep the dense path; the block index is still maintained so the first
# decode steps after a long prefill route correctly.

import os
from dataclasses import astuple, dataclass
from typing import Optional

import numpy as np

import mlx.core as mx
import mlx_lm.models.cache as _cache_mod

from .muse_glimmer import FractionalQ4KVCache

PENDING_BLOCKS = 64  # one pending window = 64 blocks = 256 tokens at r=4


@dataclass
class KVQSAConfig:
    """Sparse-global-attention parameters (#15733)."""

    block_ratio: int = 4  # r: tokens per mean-pooled block key
    pin_recent: int = 12288  # PIN_RECENT: always-attended tail tokens
    route_heads: int = 4  # 4Q: query heads sampled per KV group for routing
    sparse_tokens: int = 1024  # 1K: routed token budget (excluding pinned)
    max_sparse_prompt: int = 32  # sparse path only for L <= this
    enabled: bool = True

    @classmethod
    def from_env(cls):
        flag = os.environ.get("MLX_OMARCHY_KVQSA", "")
        if flag in ("", "0", "off", "false", "dense"):
            return None
        cfg = cls()
        for name in ("block_ratio", "pin_recent", "route_heads",
                     "sparse_tokens", "max_sparse_prompt"):
            raw = os.environ.get(f"MLX_OMARCHY_KVQSA_{name.upper()}")
            if raw:
                setattr(cfg, name, int(raw))
        return cfg


def _n_blocks(n_tokens: int, ratio: int) -> int:
    return (n_tokens + ratio - 1) // ratio


class KVQSACache(FractionalQ4KVCache):
    """FractionalQ4KVCache plus the incremental r=4 block-key index.

    Block sums accumulate the *dequantized* K rows read back from the packed
    store, so the index is bit-consistent with what attention sees and with
    the trim/rebuild paths (which can only see the packed store). Gathered
    attention K/V also come from the packed store, bit-exact.

    Layout: ``_blk_sealed`` covers blocks ``[0, _sealed_blocks)`` and
    ``_blk_pend`` covers ``[_sealed_blocks, _sealed_blocks + 64)``. Inserts
    are sequential, so a token's block is always >= ``_sealed_blocks``; the
    pending window seals into the sealed region whenever it would overflow.
    """

    def __init__(self, config: Optional[KVQSAConfig] = None):
        super().__init__()
        self.kvqsa = config or KVQSAConfig()
        self._blk_sealed = None      # [B,Hk,cap,D] fp32 sums
        self._blk_sealed_fill = None  # [B,Hk,cap] fp32 counts
        self._blk_pend = None        # [B,Hk,64,D] fp32 sums
        self._blk_pend_fill = None   # [B,Hk,64] fp32 counts
        self._sealed_blocks = 0
        self._geom = None            # (B, Hk, D) once known
        self._last_sel = None        # diagnostic: last sparse gather indices

    # -- geometry ------------------------------------------------------------

    def _init_geom(self, B, H, D):
        self._geom = (B, H, D)
        self._blk_pend = mx.zeros((B, H, PENDING_BLOCKS, D), mx.float32)
        self._blk_pend_fill = mx.zeros((B, H, PENDING_BLOCKS), mx.float32)

    def _check_geom(self, B, H, D):
        if self._geom is None:
            self._init_geom(B, H, D)
        elif self._geom != (B, H, D):
            raise ValueError("KVQSACache batch/head geometry changed")

    def _ensure_sealed(self, n_blocks):
        """Grow the sealed region to hold ``n_blocks`` blocks."""
        cap = 0 if self._blk_sealed is None else self._blk_sealed.shape[2]
        if cap >= n_blocks:
            return
        new_cap = ((max(n_blocks, 2 * cap, 64) + 63) // 64) * 64
        B, H, D = self._geom
        new_sum = mx.zeros((B, H, new_cap, D), mx.float32)
        new_fill = mx.zeros((B, H, new_cap), mx.float32)
        if cap:
            new_sum[:, :, :cap, :] = self._blk_sealed
            new_fill[:, :, :cap] = self._blk_sealed_fill
        self._blk_sealed, self._blk_sealed_fill = new_sum, new_fill

    def _seal_pending(self):
        """Move the pending window into the sealed region (S += 64)."""
        self._ensure_sealed(self._sealed_blocks + PENDING_BLOCKS)
        S = self._sealed_blocks
        self._blk_sealed[:, :, S:S + PENDING_BLOCKS, :] = self._blk_pend
        self._blk_sealed_fill[:, :, S:S + PENDING_BLOCKS] = self._blk_pend_fill
        self._blk_pend = mx.zeros_like(self._blk_pend)
        self._blk_pend_fill = mx.zeros_like(self._blk_pend_fill)
        self._sealed_blocks = S + PENDING_BLOCKS

    # -- block index maintenance --------------------------------------------

    def _accumulate(self, keys, prev: int):
        """Add raw K rows [B,Hk,L,D] at positions prev..prev+L-1."""
        r = self.kvqsa.block_ratio
        B, H, L, D = keys.shape
        self._check_geom(B, H, D)
        kf = keys.astype(mx.float32)

        # Split the insert into: head partial block, aligned full blocks,
        # tail partial block. Positions are consecutive, so at most three
        # pieces touch the block grid.
        first_off = prev % r
        head = min(L, r - first_off)
        mid = (L - head) // r
        tail = L - head - mid * r
        b0 = prev // r

        pieces = []
        pieces.append((b0, kf[:, :, :head, :].sum(axis=2)[:, :, None, :],
                       mx.full((B, H, 1), head, mx.float32)))
        if mid:
            body = kf[:, :, head:head + mid * r, :]
            body = body.reshape(B, H, mid, r, D).sum(axis=3)
            pieces.append((b0 + 1, body,
                           mx.full((B, H, mid), r, mx.float32)))
        if tail:
            pieces.append((b0 + 1 + mid,
                           kf[:, :, head + mid * r:, :].sum(axis=2)[:, :, None, :],
                           mx.full((B, H, 1), tail, mx.float32)))

        for b_start, sums, cnts in pieces:
            m = sums.shape[2]
            off = 0
            while off < m:
                b = b_start + off
                if b < self._sealed_blocks:
                    # Writes into the sealed region only happen on paths that
                    # bypass sequential append (none today); keep it correct.
                    n = min(m - off, self._sealed_blocks - b)
                    self._blk_sealed[:, :, b:b + n, :] += sums[:, :, off:off + n, :]
                    self._blk_sealed_fill[:, :, b:b + n] += cnts[:, :, off:off + n]
                    off += n
                    continue
                pend_off = b - self._sealed_blocks
                if pend_off >= PENDING_BLOCKS:
                    self._seal_pending()
                    continue
                n = min(m - off, PENDING_BLOCKS - pend_off)
                self._blk_pend[:, :, pend_off:pend_off + n, :] += \
                    sums[:, :, off:off + n, :]
                self._blk_pend_fill[:, :, pend_off:pend_off + n] += \
                    cnts[:, :, off:off + n]
                off += n

    def _accumulate_stored(self, prev: int, L: int):
        """Accumulate block sums from the packed store's dequantized K rows.

        Using the stored (Q4-dequantized) values keeps the block index
        bit-consistent with what attention sees and with the trim/rebuild
        paths, which can only see the packed store.
        """
        idx = mx.arange(prev, prev + L, dtype=mx.int32)
        codes, scales, offsets = self.caches
        kd = self._dequantize(mx.take(codes.keys, idx, axis=2),
                              mx.take(scales.keys, idx, axis=2),
                              mx.take(offsets.keys, idx, axis=2),
                              mx.float32)
        self._accumulate(kd, prev)

    # -- packed store ---------------------------------------------------------

    def _store(self, keys, values):
        """Quantize + append K/V to the packed sub-caches (no dequantize)."""
        codes, scales, offsets = self.caches
        k_packed, k_scale, k_offset = self._quantize(keys)
        v_packed, v_scale, v_offset = self._quantize(values)
        codes.update_and_fetch(k_packed, v_packed)
        scales.update_and_fetch(k_scale, v_scale)
        offsets.update_and_fetch(k_offset, v_offset)

    def _fetch(self, dtype_k, dtype_v):
        """Dequantize the full cache — the dense-path K/V."""
        codes, scales, offsets = self.caches
        T = self.offset
        k = self._dequantize(codes.keys[..., :T, :], scales.keys[..., :T, :],
                             offsets.keys[..., :T, :], dtype_k)
        v = self._dequantize(codes.values[..., :T, :],
                             scales.values[..., :T, :],
                             offsets.values[..., :T, :], dtype_v)
        return k, v

    # -- routing ---------------------------------------------------------------

    def _route_queries(self, queries, Hk):
        """Sample ``route_heads`` query heads per KV group -> [B,Hk,G',L,D]."""
        B, n_heads, L, D = queries.shape
        G = n_heads // Hk
        step = max(1, G // self.kvqsa.route_heads)
        return queries.reshape(B, Hk, G, L, D)[:, :, ::step, :, :]

    @staticmethod
    def _block_scores(q, blk_keys, scale):
        """ReLU(q.block_key) summed over route heads and KV heads.

        q: [B,Hk,G',L,D]; blk_keys: [B,Hk,K,D] -> scores [B,L,K].
        """
        s = mx.einsum("bhgld,bhkd->bhglk", q, blk_keys) * scale
        s = mx.maximum(s, 0)
        return s.sum(axis=(1, 2))

    def _scores(self, q, n_blocks: int, scale: float):
        """Block scores for blocks [0, n_blocks) -> [B,L,n_blocks]."""
        parts = []
        ns = min(self._sealed_blocks, n_blocks)
        if ns:
            bk = self._blk_sealed[:, :, :ns, :] / mx.maximum(
                self._blk_sealed_fill[:, :, :ns, None], 1.0)
            parts.append(self._block_scores(q, bk, scale))
        np_ = min(PENDING_BLOCKS, n_blocks - self._sealed_blocks)
        if np_ > 0:
            bk = self._blk_pend[:, :, :np_, :] / mx.maximum(
                self._blk_pend_fill[:, :, :np_, None], 1.0)
            parts.append(self._block_scores(q, bk, scale))
        if not parts:
            return mx.zeros((q.shape[0], q.shape[2], 0), mx.float32)
        return mx.concatenate(parts, axis=-1) if len(parts) > 1 else parts[0]

    def store_and_select(self, keys, values, queries, scale, mask):
        """Store K/V, then return sparse or dense attention inputs.

        Returns ``(k, v, mask)``. On the sparse path ``mask`` is a boolean
        ``[L, T_sel]`` causal mask over gathered positions (None for L == 1);
        on the dense fallback it is the caller's ``mask`` unchanged.
        """
        cfg = self.kvqsa
        B, n_heads, L, D = queries.shape
        prev = self.offset
        self._store(keys, values)
        if L:
            self._accumulate_stored(prev, L)

        sel = None
        if (cfg.enabled and L <= cfg.max_sparse_prompt and self.offset
                and self._geom is not None):
            Hk = self.caches[0].keys.shape[1]
            pin_start = max(0, self.offset - cfg.pin_recent)
            # Snap the pin boundary down to the block grid: with a
            # floor-divided routed_blocks count the straddling block is
            # excluded from routing, and its members below the raw
            # pin_start would fall outside both the routed set and the
            # pinned tail — unreachable positions. Pinning the whole
            # straddling block costs at most r-1 extra tokens.
            pin_start -= pin_start % cfg.block_ratio
            routed_blocks = pin_start // cfg.block_ratio
            routed_sel = None
            if routed_blocks > 0:
                q = self._route_queries(queries, Hk)
                s = self._scores(q, routed_blocks, scale)  # [B,L,routed_blocks]
                k_budget = min(
                    -(-cfg.sparse_tokens // cfg.block_ratio), routed_blocks)
                if k_budget >= routed_blocks:
                    routed_sel = mx.broadcast_to(
                        mx.arange(routed_blocks, dtype=mx.int32)[None, None, :],
                        (B, L, routed_blocks))
                else:
                    part = mx.argpartition(-s, k_budget, axis=-1)[..., :k_budget]
                    cand = mx.take_along_axis(s, part, axis=-1)
                    order = mx.argsort(-cand, axis=-1)
                    routed_sel = mx.take_along_axis(part, order, axis=-1)

            pieces = []
            if routed_sel is not None and routed_sel.shape[-1] > 0:
                members = (routed_sel[..., None] * cfg.block_ratio
                           + mx.arange(cfg.block_ratio, dtype=mx.int32)
                           [None, None, None, :])
                members = members.reshape(B, L, -1)
                pieces.append(members.reshape(-1))
            if pin_start < self.offset:
                pieces.append(mx.arange(pin_start, self.offset,
                                        dtype=mx.int32))
            if pieces:
                all_idx = mx.concatenate(pieces)
                # Dedup is host-side logic over ~sparse_tokens elements;
                # mx.unique sorts as int64 which the Omarchy Vulkan backend
                # does not implement, so dedup in numpy and upload.
                idx_np = np.unique(np.asarray(all_idx))
                idx = mx.array(idx_np, mx.int32)
                if idx.shape[0] < self.offset:
                    sel = idx
        self._last_sel = sel

        if sel is None:
            k, v = self._fetch(keys.dtype, values.dtype)
            return k, v, mask

        codes, scales, offsets = self.caches
        k = self._dequantize(mx.take(codes.keys, sel, axis=2),
                             mx.take(scales.keys, sel, axis=2),
                             mx.take(offsets.keys, sel, axis=2),
                             keys.dtype)
        v = self._dequantize(mx.take(codes.values, sel, axis=2),
                             mx.take(scales.values, sel, axis=2),
                             mx.take(offsets.values, sel, axis=2),
                             values.dtype)

        if L > 1:
            prev = self.offset - L
            qpos = prev + mx.arange(L, dtype=mx.int32)
            smask = sel[None, :] <= qpos[:, None]  # [L,T_sel], True = attend
            return k, v, smask
        return k, v, None

    # -- dense-path compatibility ---------------------------------------------

    def update_and_fetch(self, keys, values):
        # Used if anything bypasses store_and_select: store, maintain the
        # block index, then dequantize everything (dense semantics).
        L = keys.shape[2]
        prev = self.offset
        self._store(keys, values)
        if L:
            self._accumulate_stored(prev, L)
        return self._fetch(keys.dtype, values.dtype)

    # -- cache protocol ---------------------------------------------------------

    @property
    def state(self):
        return (super().state, self._blk_sealed, self._blk_sealed_fill,
                self._blk_pend, self._blk_pend_fill, self._sealed_blocks,
                astuple(self.kvqsa))

    @state.setter
    def state(self, v):
        (base, self._blk_sealed, self._blk_sealed_fill, self._blk_pend,
         self._blk_pend_fill, self._sealed_blocks, cfg) = v
        self.kvqsa = KVQSAConfig(*cfg)
        self.caches = tuple(
            getattr(_cache_mod, t).from_state(s) for s, t in base)
        if self._blk_pend is not None:
            self._geom = (self._blk_pend.shape[0], self._blk_pend.shape[1],
                          self._blk_pend.shape[3])

    @classmethod
    def from_state(cls, state):
        (base, blk_sealed, blk_sealed_fill, blk_pend, blk_pend_fill,
         sealed_blocks, cfg) = state
        c = cls(KVQSAConfig(*cfg))
        c.caches = tuple(
            getattr(_cache_mod, t).from_state(s) for s, t in base)
        c._blk_sealed = blk_sealed
        c._blk_sealed_fill = blk_sealed_fill
        c._blk_pend = blk_pend
        c._blk_pend_fill = blk_pend_fill
        c._sealed_blocks = sealed_blocks
        if blk_pend is not None:
            c._geom = (blk_pend.shape[0], blk_pend.shape[1], blk_pend.shape[3])
        return c

    def trim(self, n):
        prev_off = self.offset
        n = super().trim(n)
        self._fix_after_tail_trim(prev_off, self.offset)
        return n

    def _fix_after_tail_trim(self, old_off, new_off):
        """Repair the block index after the tail ``old_off-new_off`` tokens
        were dropped. Only the boundary block needs recomputing; fully
        trimmed blocks are zeroed."""
        if self._geom is None or new_off == old_off:
            return
        r = self.kvqsa.block_ratio
        S = self._sealed_blocks
        new_n_valid = _n_blocks(new_off, r)
        old_n_valid = _n_blocks(old_off, r)
        # Blocks at or past new_n_valid lost all their members; zero them in
        # one slice per region.
        lo, hi = new_n_valid, old_n_valid
        s_lo, s_hi = min(lo, S), min(hi, S)
        if s_hi > s_lo and self._blk_sealed is not None:
            self._blk_sealed[:, :, s_lo:s_hi, :] = 0
            self._blk_sealed_fill[:, :, s_lo:s_hi] = 0
        p_lo = max(lo - S, 0)
        p_hi = min(hi - S, PENDING_BLOCKS)
        if p_hi > p_lo and self._blk_pend is not None:
            self._blk_pend[:, :, p_lo:p_hi, :] = 0
            self._blk_pend_fill[:, :, p_lo:p_hi] = 0
        # The last kept block may have lost tail members; rebuild it from
        # the packed store (<= r rows).
        if new_off:
            b = (new_off - 1) // r
            cnt = min(r, new_off - b * r)
            rows = mx.arange(b * r, b * r + cnt, dtype=mx.int32)
            kd = FractionalQ4KVCache._dequantize(
                mx.take(self.caches[0].keys, rows, axis=2),
                mx.take(self.caches[1].keys, rows, axis=2),
                mx.take(self.caches[2].keys, rows, axis=2),
                mx.float32)  # [B,Hk,cnt,D]
            s = kd.sum(axis=2)  # [B,Hk,D]
            self._set_block(b, s, mx.full(s.shape[:2] + (1,), cnt, mx.float32))

    def _set_block(self, b, sums, cnts):
        """Overwrite one block's sum/count (sums [B,H,D], cnts [B,H,1])."""
        if self._blk_sealed is not None and b < self._sealed_blocks:
            self._blk_sealed[:, :, b, :] = sums
            self._blk_sealed_fill[:, :, b] = cnts[:, :, 0]
        elif self._blk_pend is not None:
            p = b - self._sealed_blocks
            if 0 <= p < PENDING_BLOCKS:
                self._blk_pend[:, :, p, :] = sums
                self._blk_pend_fill[:, :, p] = cnts[:, :, 0]

    def extend(self, other):
        # Block indices cannot be realigned without raw K rows; rebuild the
        # index from the packed store after the append (rare path).
        super().extend(other)
        self._rebuild_blocks()

    def _rebuild_blocks(self):
        """Recompute the block index from the packed store over [0, offset).

        Rare path (extend/merge-adjacent ops only): dequantize K in chunks.
        """
        T = self.offset
        if T == 0 or self.caches[0].keys is None:
            self._blk_sealed = self._blk_sealed_fill = None
            self._blk_pend = self._blk_pend_fill = None
            self._sealed_blocks = 0
            self._geom = None
            return
        r = self.kvqsa.block_ratio
        n_valid = _n_blocks(T, r)
        codes, scales, offsets = self.caches
        B, H, _, D2 = codes.keys.shape
        D = D2 * 2
        self._check_geom(B, H, D)

        # Dequantize K in pending-window-sized chunks and collect per-block
        # sums, then place them directly into the sealed/pending layout.
        sum_parts, cnt_parts = [], []
        step = PENDING_BLOCKS * r
        for row0 in range(0, T, step):
            row1 = min(T, row0 + step)
            idx = mx.arange(row0, row1, dtype=mx.int32)
            kd = FractionalQ4KVCache._dequantize(
                mx.take(codes.keys, idx, axis=2),
                mx.take(scales.keys, idx, axis=2),
                mx.take(offsets.keys, idx, axis=2),
                mx.float32)  # [B,H,len,D]
            pad = (-kd.shape[2]) % r
            if pad:
                kd = mx.concatenate(
                    [kd, mx.zeros(kd.shape[:2] + (pad, D), mx.float32)], axis=2)
            nb = kd.shape[2] // r
            sum_parts.append(kd.reshape(B, H, nb, r, D).sum(axis=3))
            cnt_parts.append(mx.full((B, H, nb), r, mx.float32))
        sums_all = mx.concatenate(sum_parts, axis=2)[:, :, :n_valid, :]
        cnts_all = mx.concatenate(cnt_parts, axis=2)[:, :, :n_valid]
        # Last block may be partial.
        rem = T % r
        if rem:
            cnts_all[:, :, -1] = rem

        S = (n_valid // PENDING_BLOCKS) * PENDING_BLOCKS
        self._sealed_blocks = 0
        self._blk_sealed = self._blk_sealed_fill = None
        self._blk_pend = mx.zeros((B, H, PENDING_BLOCKS, D), mx.float32)
        self._blk_pend_fill = mx.zeros((B, H, PENDING_BLOCKS), mx.float32)
        if S:
            self._ensure_sealed(S)
            self._blk_sealed[:, :, :S, :] = sums_all[:, :, :S, :]
            self._blk_sealed_fill[:, :, :S] = cnts_all[:, :, :S]
            self._sealed_blocks = S
        p = n_valid - S
        if p:
            self._blk_pend[:, :, :p, :] = sums_all[:, :, S:, :]
            self._blk_pend_fill[:, :, :p] = cnts_all[:, :, S:]

    def _map_sub_caches(self, fn):
        """Apply ``fn(keys, values) -> (keys, values)`` to every packed
        sub-cache, preserving type/state via ``from_state``."""
        out = []
        for c in self.caches:
            k, v, off = c.state
            if k is None:
                out.append(type(c).from_state((None, None, off)))
            else:
                nk, nv = fn(k, v)
                out.append(type(c).from_state((nk, nv, off)))
        return tuple(out)

    def filter(self, batch_indices):
        # KVCache sub-caches have no filter(); slice keys/values directly.
        self.caches = self._map_sub_caches(
            lambda k, v: (k[batch_indices], v[batch_indices]))
        if self._blk_sealed is not None:
            self._blk_sealed = self._blk_sealed[batch_indices]
            self._blk_sealed_fill = self._blk_sealed_fill[batch_indices]
        if self._blk_pend is not None:
            self._blk_pend = self._blk_pend[batch_indices]
            self._blk_pend_fill = self._blk_pend_fill[batch_indices]
            # Batch dim changed; keep _geom in step or the next append
            # raises a spurious geometry error.
            self._geom = (self._blk_pend.shape[0], self._blk_pend.shape[1],
                          self._blk_pend.shape[3])

    def extract(self, idx):
        c = KVQSACache(self.kvqsa)
        c.caches = self._map_sub_caches(
            lambda k, v: (k[idx:idx + 1], v[idx:idx + 1]))
        if self._blk_sealed is not None:
            c._blk_sealed = self._blk_sealed[idx:idx + 1]
            c._blk_sealed_fill = self._blk_sealed_fill[idx:idx + 1]
        if self._blk_pend is not None:
            c._blk_pend = self._blk_pend[idx:idx + 1]
            c._blk_pend_fill = self._blk_pend_fill[idx:idx + 1]
        c._sealed_blocks = self._sealed_blocks
        for cc, sc in zip(c.caches, self.caches):
            cc.offset = sc.offset
        if c._blk_pend is not None:
            c._geom = (c._blk_pend.shape[0], c._blk_pend.shape[1],
                       c._blk_pend.shape[3])
        return c

    @classmethod
    def merge(cls, caches):
        # Batch merge: concatenate the block index along dim 0 like the
        # packed sub-caches do. KVCache.merge returns a BatchKVCache, so
        # concatenate the packed buffers directly instead.
        merged = cls(caches[0].kvqsa)
        merged.caches = tuple(
            type(caches[0].caches[i]).from_state((
                mx.concatenate([c.caches[i].keys for c in caches], axis=0)
                if caches[0].caches[i].keys is not None else None,
                mx.concatenate([c.caches[i].values for c in caches], axis=0)
                if caches[0].caches[i].values is not None else None,
                caches[0].caches[i].offset,
            ))
            for i in range(len(caches[0].caches)))
        # Sealed and pending regions are allocated independently: below
        # 64 blocks (256 tokens at r=4) the whole index lives in the
        # pending window and _blk_sealed is still None. Merge each region
        # on its own presence or short-context batches lose the index.
        if caches[0]._blk_sealed is not None:
            merged._blk_sealed = mx.concatenate(
                [c._blk_sealed for c in caches], axis=0)
            merged._blk_sealed_fill = mx.concatenate(
                [c._blk_sealed_fill for c in caches], axis=0)
        if caches[0]._blk_pend is not None:
            merged._blk_pend = mx.concatenate(
                [c._blk_pend for c in caches], axis=0)
            merged._blk_pend_fill = mx.concatenate(
                [c._blk_pend_fill for c in caches], axis=0)
            merged._sealed_blocks = caches[0]._sealed_blocks
            merged._geom = (merged._blk_pend.shape[0],
                            merged._blk_pend.shape[1],
                            merged._blk_pend.shape[3])
        return merged

    def nbytes(self):
        n = super().nbytes
        for a in (self._blk_sealed, self._blk_sealed_fill, self._blk_pend,
                  self._blk_pend_fill):
            if a is not None:
                n += a.nbytes
        return n
