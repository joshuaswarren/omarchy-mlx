"""Parity and contract tests for omarchy_mlx.kv_page_scratch (Joshua #17938)."""
import random
import sys
import time
import unittest
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omarchy_mlx.kv_page_scratch import NaivePageIndex, ScratchPool


class Alloc:
    def __init__(self):
        self.mints = 0

    def __call__(self):
        self.mints += 1
        return self.mints


def pair(batch=4, page=16, max_pages=64):
    an, asn = Alloc(), Alloc()
    idx = NaivePageIndex(page, an)
    pool = ScratchPool(batch, page, max_pages, asn)
    for s in range(batch):
        idx.begin(s)
        pool.begin(s)
    return idx, pool, an, asn


class PageScratchTest(unittest.TestCase):
    def test_first_token_mints_a_page_and_later_tokens_reuse_it(self):
        pool = ScratchPool(1, 4, 8, Alloc())
        pool.begin(0)
        pool.append(0)
        self.assertEqual(pool.page_ids(0), [1])
        pool.append(0)
        pool.append(0)
        self.assertEqual(pool.page_ids(0), [1])
        pool.append(0)  # 4th token completes page 1
        pool.append(0)  # 5th crosses
        self.assertEqual(pool.page_ids(0), [1, 2])

    def test_page_ids_match_naive_on_every_token(self):
        idx, pool, an, asn = pair(page=8)
        for step in range(200):
            for s in range(4):
                idx.append(s)
                pool.append(s)
            for s in range(4):
                self.assertEqual(pool.page_ids(s), idx.pages(s))
        self.assertEqual(an.mints, asn.mints)

    def test_materialize_returns_identical_objects_every_call(self):
        pool = ScratchPool(2, 16, 8, Alloc())
        pool.begin(0)
        pool.append(0)
        a = pool.materialize()
        pool.append(0)
        b = pool.materialize()
        self.assertIs(a[0], b[0])
        self.assertIs(a[2], b[2])
        self.assertEqual(a[1], b[1])

    def test_flat_layout_and_lengths_match_naive_materialization(self):
        idx, pool, _, _ = pair(batch=3, page=4)
        for _ in range(11):
            for s in range(3):
                idx.append(s)
                pool.append(s)
        flat, stride, lengths = pool.materialize()
        nfl, noff, nlen = idx.materialize()
        for s in range(3):
            self.assertEqual([flat[s * stride + i] for i in range(lengths[s])],
                             nfl[noff[s]:noff[s] + nlen[s]])
        self.assertEqual(list(lengths), nlen)

    def test_release_and_begin_reuse_the_row_with_fresh_page_ids(self):
        idx, pool, an, asn = pair(batch=2, page=4)
        for _ in range(6):
            idx.append(0)
            pool.append(0)
        idx.release(0)
        pool.release(0)
        idx.begin(0)
        pool.begin(0)
        for _ in range(9):
            idx.append(0)
            pool.append(0)
        self.assertEqual(pool.page_ids(0), idx.pages(0))
        self.assertEqual(pool.tokens(0), 9)

    def test_stale_tail_does_not_leak_into_the_live_index(self):
        pool = ScratchPool(1, 4, 8, Alloc())
        pool.begin(0)
        for _ in range(12):  # 3 pages live
            pool.append(0)
        pool.release(0)
        pool.begin(0)
        pool.append(0)
        self.assertEqual(pool.page_ids(0), [4])  # old ids 1..3 hidden by lengths=1
        flat, stride, lengths = pool.materialize()
        self.assertEqual(lengths[0], 1)

    def test_row_exhaustion_fails_closed(self):
        pool = ScratchPool(1, 4, 2, Alloc())
        pool.begin(0)
        for _ in range(8):
            pool.append(0)
        self.assertRaises(OverflowError, pool.append, 0)

    def test_append_on_dead_slot_refuses(self):
        pool = ScratchPool(1, 4, 4, Alloc())
        self.assertEqual(pool.tokens(0), 0)
        self.assertRaises(ValueError, pool.append, 0)
        pool.begin(0)
        self.assertEqual(pool.tokens(0), 0)
        pool.append(0)
        pool.release(0)
        self.assertEqual(pool.tokens(0), 0)
        self.assertRaises(ValueError, pool.release, 0)
        self.assertRaises(ValueError, pool.append, 0)

    def test_double_begin_and_bad_slots_refuse(self):
        pool = ScratchPool(2, 4, 4, Alloc())
        pool.begin(0)
        self.assertRaises(ValueError, pool.begin, 0)
        for bad in (-1, 2, "0", None, True):
            self.assertRaises(ValueError, pool.begin, bad)

    def test_constructor_hygiene(self):
        for args in ((0, 4, 4), (4, 0, 4), (4, 4, 0), (4, True, 4), (4, 4, "x")):
            self.assertRaises(ValueError, ScratchPool, *args, Alloc())

    def test_seeded_random_parity_over_mixed_lifetimes(self):
        rng = random.Random(20261227)
        idx, pool, an, asn = pair(batch=8, page=16, max_pages=80)
        for step in range(600):
            s = rng.randrange(8)
            if rng.random() < 0.05:
                idx.release(s)
                pool.release(s)
                idx.begin(s)
                pool.begin(s)
            for _ in range(rng.randrange(1, 5)):
                idx.append(s)
                pool.append(s)
            for s2 in range(8):
                self.assertEqual(pool.page_ids(s2), idx.pages(s2), f"step {step} slot {s2}")
        self.assertEqual(an.mints, asn.mints)

    def test_materialize_step_cost_stays_flat_as_length_grows(self):
        # Not a perf gate (machines vary): the scratch materialize of a full
        # batch at long context must stay cheaper than a rebuild at short
        # context, or the resident-row design regressed to O(pages).
        idx = NaivePageIndex(16, Alloc())
        pool = ScratchPool(16, 16, 300, Alloc())
        for s in range(16):
            idx.begin(s)
            pool.begin(s)
        for _ in range(64):  # short-context steady state
            for s in range(16):
                idx.append(s)
                pool.append(s)
        for _ in range(600):  # long context: 41+ pages per slot
            for s in range(16):
                pool.append(s)

        # A single call takes microseconds. A descheduled thread can invert
        # that comparison. Time equal blocks in both orders and compare medians.
        def sample(materialize):
            start = time.perf_counter_ns()
            for _ in range(64):
                materialize()
            return time.perf_counter_ns() - start

        short_naive, long_scratch = [], []
        for _ in range(7):
            short_naive.append(sample(idx.materialize))
            long_scratch.append(sample(pool.materialize))
            long_scratch.append(sample(pool.materialize))
            short_naive.append(sample(idx.materialize))
        self.assertLess(median(long_scratch), median(short_naive))


if __name__ == "__main__":
    unittest.main()
