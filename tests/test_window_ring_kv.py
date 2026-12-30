"""WindowRingCache / HybridWindowCache (omarchy_mlx/window_ring_kv.py):
sliding-window + full-attention hybrid KV block management.

- dynamic block-size plan minimizes retained tokens
- ring order, wrap eviction, sub-block tails, exact-window boundary
- zero-copy: span count is stationary; evictions rewrite spans in place
- byte-identical dense_view parity with the append-all naive baseline
- hybrid routing: SW layers windowed, FA layers keep the whole stream
- O(W) retained memory regardless of stream length

Pure Python: no mlx import, no GPU, no weights.
"""
import random
import sys
import tracemalloc
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from omarchy_mlx.window_ring_kv import (
    HybridWindowCache,
    NaiveWindowCache,
    WindowRingCache,
    kv_block_nbytes,
    plan_window_blocks,
)

W = 4096


class TestPlanWindowBlocks:
    def test_window_multiple_of_max(self):
        assert plan_window_blocks(4096, 64) == (64, 64)

    def test_non_multiple_picks_exact_fit(self):
        # 4000 = 80 * 50 exactly; b=64 would retain 4032.
        b, slots = plan_window_blocks(4000, 64)
        assert (b, slots) == (50, 80)
        assert slots * b == 4000

    def test_min_slack_then_widest(self):
        b, slots = plan_window_blocks(4099, 64)
        assert slots * b >= 4099
        assert slots * b <= 64 * -(-4099 // 64)  # never worse than max-width

    def test_tiny_window_degenerates(self):
        assert plan_window_blocks(5, 64) == (5, 1)

    def test_bad_inputs(self):
        for bad in (0, -1, 1.5, "x", True, None):
            with pytest.raises(ValueError):
                plan_window_blocks(bad, 64)
        with pytest.raises(ValueError):
            plan_window_blocks(4096, 0)
        with pytest.raises(ValueError):
            plan_window_blocks(4096, 8, 16)  # min > max


class TestKvBlockNbytes:
    def test_quantized_layout(self):
        # 64 tok * 4 heads * 128 dim * 4 bits / 8 = 16384 q bytes
        # + 2 * (elems/64) * 2 = 2 * 512 * 2 = 2048 aux bytes
        assert kv_block_nbytes(64, 4, 128, bits=4, group_size=64) == 18432


class TestWindowRing:
    def ring(self, window=W, **kw):
        return WindowRingCache(window, **kw)

    def test_order_and_wrap(self):
        c = WindowRingCache(8, 4)  # 2 slots
        c.extend(range(12))        # blocks (0-3),(4-7),(8-11); slot0 overwritten
        assert c.dense_view() == tuple(range(4, 12))
        assert c.overwrites == 1
        assert c.span_allocs == 2
        assert c.span_frees == 0

    def test_parity_random_stream(self):
        rng = random.Random(0)
        naive, ring = NaiveWindowCache(W), WindowRingCache(W)
        for _ in range(300):
            chunk = [rng.randrange(1 << 30) for _ in range(rng.randrange(1, 40))]
            naive.extend(chunk)
            ring.extend(chunk)
        assert ring.dense_view() == naive.dense_view()
        assert len(ring.dense_view()) == W

    def test_parity_many_wraps_chunked_decode(self):
        naive, ring = NaiveWindowCache(1024), WindowRingCache(1024)
        pos = 0
        for step in range(2000):
            chunk = list(range(pos, pos + 3))  # 1-token decode steps, batched x3
            pos += 3
            naive.extend(chunk)
            ring.extend(chunk)
            if step % 137 == 0:
                assert ring.dense_view() == naive.dense_view()
        assert ring.dense_view() == naive.dense_view()

    def test_exact_window_boundary(self):
        c = WindowRingCache(64, 64)
        c.extend(range(64))
        assert c.dense_view() == tuple(range(64))
        assert c.overwrites == 0
        c.extend([64])  # tail, no block flush; token 0 slides out of the window
        assert c.dense_view() == tuple(range(1, 65))
        assert c.retained_tokens == 65

    def test_short_stream_returns_all(self):
        c = WindowRingCache(100, 10)
        c.extend(range(30))
        assert c.dense_view() == tuple(range(30))

    def test_span_churn_is_stationary(self):
        c = WindowRingCache(256, 64)  # 4 slots
        c.extend(range(64 * 200))
        assert c.span_allocs == 4          # fixed after warmup
        assert c.span_frees == 0
        assert c.overwrites == 196         # 200 blocks - 4 slots
        assert c.live_spans == 4

    def test_large_prefill_skips_doomed_blocks(self):
        # One extend larger than the whole window: its first
        # n_blocks - n_slots blocks are rewritten by later blocks of the
        # same call, so they must never materialize spans; survivors, view
        # and stats stay identical to the append-all baseline.
        naive = NaiveWindowCache(8)
        c = WindowRingCache(8, 4)  # 2 slots
        c.extend(range(6))         # partially filled ring: block 0 + tail [4, 5]
        naive.extend(range(6))
        assert c.live_spans == 1 and c.span_allocs == 1

        stream = range(6, 29)      # tail [4, 5] + 23 new tokens: 6 full blocks
        c.extend(stream)           # flush, 1 remainder token (28) stays in tail
        naive.extend(stream)
        assert c.live_spans == 2
        assert c.dense_view() == naive.dense_view() == tuple(range(21, 29))
        assert c.span_allocs == 2 and c.span_frees == 0
        assert c.overwrites == 5            # 7 total pushes - 2 slots
        assert c.retained_tokens == 9

        # follow-up push forming one full block wraps normally
        c.extend([29, 30, 31])     # tail [28, 29, 30, 31] -> 1 full block
        naive.extend([29, 30, 31])
        assert c.dense_view() == naive.dense_view() == tuple(range(24, 32))
        assert c.overwrites == 6 and c.span_allocs == 2
        assert c.retained_tokens == 8

        # full ring from one huge prefill: spans bounded by the slot count
        c2, n2 = WindowRingCache(64, 16), NaiveWindowCache(64)  # 4 slots
        c2.extend(range(16 * 40 + 7))
        n2.extend(range(16 * 40 + 7))
        assert c2.dense_view() == n2.dense_view() == tuple(range(583, 647))
        assert c2.span_allocs == 4 and c2.span_frees == 0
        assert c2.overwrites == 36          # 40 blocks - 4 slots
        assert c2.retained_tokens == 64 + 7

    @pytest.mark.parametrize("source", [list, tuple, range, iter])
    def test_prefill_staging_is_bounded(self, source):
        # Exclude storage already owned by the caller. Even a list of
        # references to the whole input would need over a MiB here.
        values = range(200_000)
        tokens = values if source is range else source(values)
        ring = WindowRingCache(256, 16)
        if tracemalloc.is_tracing():
            pytest.skip("requires an isolated tracemalloc peak")
        tracemalloc.start()
        try:
            ring.extend(tokens)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        assert peak < 128 * 1024
        assert ring.dense_view() == tuple(values[-256:])

    @pytest.mark.parametrize("stream", [False, True])
    def test_prefill_alignment_and_counters(self, stream):
        # A partial first block, several wraps, and an update completing
        # the final partial block of a non-block-aligned window.
        ring = WindowRingCache(11, 4)
        ref = WindowRingCache(11, 4)
        start = 0
        for count in (7, 23, 50, 3, 129, 1, 11, 48):
            values = range(start, start + count)
            ring.extend(iter(values) if stream else list(values))
            for token in values:
                ref.extend([token])
            start += count
            assert ring.dense_view() == ref.dense_view() == tuple(range(max(start - 11, 0), start))
            assert ring.retained_tokens == ref.retained_tokens
            assert ring.span_allocs == ref.span_allocs
            assert ring.overwrites == ref.overwrites

    @pytest.mark.parametrize("stream", [False, True])
    def test_large_prefill_push_count_bounded(self, stream):
        # Regression: _push_block must run only for surviving blocks, so
        # unoptimized materialize-everything code fails this count.
        calls = []

        class Counting(WindowRingCache):
            def _push_block(self, block):
                calls.append(block)
                super()._push_block(block)

        c = Counting(64, 16)             # 4 slots
        values = range(16 * 40 + 7)      # 40 full blocks + 7 tail
        c.extend(iter(values) if stream else values)
        assert calls == [
            tuple(range(576, 592)),
            tuple(range(592, 608)),
            tuple(range(608, 624)),
            tuple(range(624, 640)),
        ]
        assert c.span_allocs == 4 and c.overwrites == 36
        assert c.span_frees == 0 and c.live_spans == 4
        assert c.retained_tokens == 64 + 7

    def test_memory_bound(self):
        c = WindowRingCache(W)
        c.extend(range(W * 16))
        per_tok = kv_block_nbytes(1, 4, 128)
        bound = 2 * (c.n_slots * c.block_tokens + c.block_tokens) * per_tok
        assert c.footprint_bytes(4, 128) <= bound
        assert c.retained_tokens < 2 * W

    def test_auto_planned_block_size(self):
        c = WindowRingCache(4000)
        assert (c.block_tokens, c.n_slots) == (50, 80)

    def test_empty(self):
        c = WindowRingCache(W)
        assert c.dense_view() == ()
        c.extend([])
        assert c.dense_view() == ()

    def test_bad_inputs(self):
        with pytest.raises(ValueError):
            WindowRingCache(0)
        with pytest.raises(ValueError):
            WindowRingCache(64, 0)


class TestHybridWindowCache:
    SW = [l for l in range(10) if l % 5 != 4]  # 8 SW + 2 FA (layers 4, 9)

    def hybrid(self):
        return HybridWindowCache(10, self.SW, 512)

    def test_layer_modes(self):
        h = self.hybrid()
        assert h.layer_mode(0) == "sliding-window"
        assert h.layer_mode(4) == "full"

    def test_sw_trims_fa_keeps(self):
        h = self.hybrid()
        for l in range(10):
            h.update(l, range(2000))
        assert len(h.dense_view(0)) == 512
        assert len(h.dense_view(4)) == 2000
        sw = h.dense_view(0)
        assert sw == tuple(range(2000 - 512, 2000))

    def test_footprint_bounded(self):
        h = self.hybrid()
        for l in range(10):
            h.update(l, range(2000))
        sw = h.cache_for(0)
        per_tok = kv_block_nbytes(1, 4, 128)
        fa_bytes = 2 * (2000 * per_tok)
        bound = 8 * 2 * (sw.n_slots * sw.block_tokens + sw.block_tokens) * per_tok + 2 * fa_bytes
        assert h.footprint_bytes(4, 128) <= bound

    def test_span_stats(self):
        h = self.hybrid()
        for l in range(10):
            h.update(l, range(512 * 4))
        stats = h.span_stats()
        assert stats["span_frees"] == 0
        assert stats["overwrites"] > 0          # SW rings wrapped
        assert stats["span_allocs"] < 10 * 33   # far below append-all

    def test_bad_layer(self):
        h = self.hybrid()
        with pytest.raises(ValueError):
            h.update(10, [1])
        with pytest.raises(ValueError):
            h.dense_view(-1)
        with pytest.raises(ValueError):
            HybridWindowCache(4, [4], 512)

    def test_hybrid_parity_vs_naive(self):
        rng = random.Random(1)
        h = HybridWindowCache(6, [0, 2, 4], 512)
        naive_sw = {l: NaiveWindowCache(512) for l in (0, 2, 4)}
        naive_fa = {l: NaiveWindowCache(None) for l in (1, 3, 5)}
        for _ in range(100):
            chunk = [rng.randrange(1 << 30) for _ in range(rng.randrange(1, 30))]
            for l in range(6):
                h.update(l, chunk)
                (naive_sw if l in naive_sw else naive_fa)[l].extend(chunk)
        for l in range(6):
            ref = (naive_sw if l in naive_sw else naive_fa)[l]
            assert h.dense_view(l) == ref.dense_view()
