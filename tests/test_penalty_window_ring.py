"""PenaltyWindowRing vs NaivePenaltyWindow: identical penalty-window views.

The ring must expose exactly what the rescan baseline derives from
``hist[-W:]`` - presence, counts, frequency map, length - at every step,
across rollover, duplicate decays, and per-session isolation.
"""
import random
import unittest

from omarchy_mlx.penalty_window_ring import (
    NaivePenaltyWindow, PenaltyWindowRing)


def _assert_same(case, ring, naive, vocab):
    case.assertEqual(ring.frequencies(), naive.frequencies())
    case.assertEqual(len(ring), len(naive))
    for tok in range(vocab):
        case.assertEqual(ring.contains(tok), naive.contains(tok))
        case.assertEqual(ring.count(tok), naive.count(tok))


class PenaltyWindowRingTest(unittest.TestCase):

    def test_frequency_snapshot_does_not_alias_the_ring(self):
        ring = PenaltyWindowRing(2)
        ring.push(5)
        snapshot = ring.frequencies()
        ring.push(5)
        self.assertEqual(snapshot, {5: 1})
        snapshot.clear()
        self.assertEqual(ring.count(5), 2)

    def test_benchmark_evicts_on_first_timed_step(self):
        from scripts.bench_penalty_window_ring import PROBES, batch

        observed = []

        class RecordingRing(PenaltyWindowRing):
            def frequencies(self):
                counts = super().frequencies()
                observed.append(counts)
                return counts

        batch(RecordingRing, 2, 1, 1, [1, 2, 3] + [4] * PROBES)
        self.assertEqual(observed, [{2: 1, 3: 1}])

    def test_exactly_window_fills(self):
        # no eviction yet at exactly `window` pushes
        r, n = PenaltyWindowRing(8), NaivePenaltyWindow(8)
        for tok in range(8):
            r.push(tok)
            n.push(tok)
        _assert_same(self, r, n, 16)
        self.assertEqual(len(r), 8)

    def test_rollover_evicts_oldest(self):
        r, n = PenaltyWindowRing(4), NaivePenaltyWindow(4)
        for tok in (1, 2, 3, 4, 5, 6):
            r.push(tok)
            n.push(tok)
        _assert_same(self, r, n, 8)
        self.assertFalse(r.contains(1))
        self.assertFalse(r.contains(2))
        self.assertEqual(r.frequencies(), {3: 1, 4: 1, 5: 1, 6: 1})

    def test_duplicate_decay_keeps_live_copies(self):
        # evicting one copy of a token must leave other live copies counted
        r, n = PenaltyWindowRing(3), NaivePenaltyWindow(3)
        for tok in (7, 7, 9):
            r.push(tok)
            n.push(tok)
        r.push(1)  # evicts the first 7: count 2 -> 1, still live
        n.push(1)
        _assert_same(self, r, n, 16)
        self.assertEqual(r.count(7), 1)
        self.assertEqual(r.frequencies(), {7: 1, 9: 1, 1: 1})
        r.push(2)  # evicts the second 7: fully gone
        n.push(2)
        _assert_same(self, r, n, 16)
        self.assertEqual(r.count(7), 0)
        self.assertFalse(r.contains(7))

    def test_window_of_one(self):
        r, n = PenaltyWindowRing(1), NaivePenaltyWindow(1)
        for tok in (5, 5, 5, 9):
            r.push(tok)
            n.push(tok)
            _assert_same(self, r, n, 16)
        self.assertEqual(r.frequencies(), {9: 1})

    def test_long_history_parity(self):
        rng = random.Random(0)
        r, n = PenaltyWindowRing(64), NaivePenaltyWindow(64)
        for _ in range(600):
            tok = rng.randrange(24)
            r.push(tok)
            n.push(tok)
            _assert_same(self, r, n, 24)
        self.assertEqual(len(r), 64)

    def test_interleaved_sessions_isolated(self):
        rng = random.Random(7)
        naive = [NaivePenaltyWindow(16) for _ in range(4)]
        rings = [PenaltyWindowRing(16) for _ in range(4)]
        for _ in range(400):
            s = rng.randrange(4)
            tok = rng.randrange(12)
            naive[s].push(tok)
            rings[s].push(tok)
        for s in range(4):
            _assert_same(self, rings[s], naive[s], 12)

    def test_unbounded_history_keeps_window_view(self):
        # naive history grows forever; len stays window-capped for both
        r, n = PenaltyWindowRing(5), NaivePenaltyWindow(5)
        for tok in range(50):
            r.push(tok)
            n.push(tok)
        self.assertEqual(len(r), 5)
        self.assertEqual(len(n), 5)
        self.assertEqual(len(n.hist), 50)
        _assert_same(self, r, n, 64)

    def test_hygiene_refusals(self):
        with self.assertRaises(ValueError):
            PenaltyWindowRing(0)
        with self.assertRaises(ValueError):
            PenaltyWindowRing(-3)
        with self.assertRaises(ValueError):
            PenaltyWindowRing(True)     # bool is not an int width
        r = PenaltyWindowRing(4)
        with self.assertRaises(ValueError):
            r.push(-1)
        with self.assertRaises(ValueError):
            r.push(True)                # bool is not a token id
        with self.assertRaises(ValueError):
            NaivePenaltyWindow(0)


if __name__ == "__main__":
    unittest.main()
