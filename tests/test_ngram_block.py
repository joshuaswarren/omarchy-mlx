"""Parity and contract tests for omarchy_mlx.ngram_block (Joshua #17938)."""
import gc
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omarchy_mlx.ngram_block import NaiveNgramBlock, NgramBlockTable


def pair(n=3):
    return NaiveNgramBlock(n), NgramBlockTable(n)


class NgramBlockTest(unittest.TestCase):
    def test_banned_matches_naive_on_every_token(self):
        for n in (2, 3, 4):
            naive, table = pair(n)
            rng = random.Random(n)
            for step in range(400):
                self.assertEqual(table.banned(), naive.banned())
                tok = rng.randrange(97) if rng.random() < 0.7 else rng.randrange(131072)
                naive.push(tok)
                table.push(tok)

    def test_no_bans_until_history_reaches_n(self):
        naive, table = pair(4)
        for step in range(3):
            self.assertEqual(table.banned(), frozenset())
            naive.push(step)
            table.push(step)
        self.assertEqual(table.banned(), naive.banned())

    def test_repeated_ngram_bans_its_follower(self):
        naive, table = pair(3)
        for ids in ([5, 9, 7], [5, 9]):
            for t in ids:
                naive.push(t)
                table.push(t)
        # history ends in (5,9); (5,9,7) was seen -> 7 banned
        self.assertEqual(table.banned(), {7})
        self.assertEqual(table.banned(), naive.banned())

    def test_pop_restores_exact_prior_bans(self):
        naive, table = pair(3)
        seq = [1, 2, 3, 1, 2, 3, 9, 1, 2, 4]
        for t in seq:
            naive.push(t)
            table.push(t)
        self.assertEqual(table.banned(), naive.banned())
        for _ in range(4):
            naive.pop()
            table.pop()
            self.assertEqual(table.hist, naive.hist)
            self.assertEqual(table.banned(), naive.banned())
        for t in (7, 7, 8):
            naive.push(t)
            table.push(t)
            self.assertEqual(table.banned(), naive.banned())

    def test_pop_past_duplicate_occurrences_keeps_ban_until_last_source(self):
        naive, table = pair(2)
        for t in (10, 20, 10, 20):
            naive.push(t)
            table.push(t)
        table.pop()
        naive.pop()
        self.assertEqual(table.banned(), naive.banned())
        table.pop()
        naive.pop()
        self.assertEqual(table.banned(), naive.banned())  # (10,20) still seen once

    def test_seed_reaches_push_state(self):
        naive, table = pair(3)
        prompt = [4, 8, 15, 16, 23, 42, 4, 8]
        naive.seed(prompt)
        table.seed(prompt)
        pushed = NgramBlockTable(3)
        for t in prompt:
            pushed.push(t)
        self.assertEqual(table.hist, pushed.hist)
        self.assertEqual(table.fanout, pushed.fanout)
        self.assertEqual(table.banned(), naive.banned())

    def test_journal_length_tracks_history(self):
        _, table = pair(3)
        for t in range(50):
            table.push(t)
        self.assertEqual(len(table.journal), len(table.hist))
        for _ in range(20):
            table.pop()
        self.assertEqual(len(table.journal), len(table.hist))

    def test_fanout_never_exceeds_history(self):
        _, table = pair(3)
        rng = random.Random(7)
        for _ in range(300):
            table.push(rng.randrange(50))
        self.assertLessEqual(len(table.fanout), len(table.hist))
        self.assertEqual(len(table.journal), len(table.hist))

    def test_pop_on_empty_raises(self):
        _, table = pair(3)
        with self.assertRaises(IndexError):
            table.pop()

    def test_bad_inputs_rejected(self):
        for cls in (NaiveNgramBlock, NgramBlockTable):
            for bad in (0, 1, -2, 2.5, True):
                with self.assertRaises(ValueError, msg=f"{cls.__name__} n={bad}"):
                    cls(bad)
        _, table = pair(3)
        for bad in (-1, 1.5, "x", True):
            with self.assertRaises(ValueError):
                table.push(bad)


if __name__ == "__main__":
    gc.disable()
    unittest.main()
