"""Parity and contract tests for omarchy_mlx.stop_scan (Joshua #17938)."""
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omarchy_mlx.stop_scan import NaiveStopScan, StopScan


STOPS = ["<|im_end|>", "<|endoftext|>", "\n\nHuman:", "</tool_call>", "STOP"]


def run(text, stops, pieces):
    """Feed `text` in the given piece sizes; collect each feed's result."""
    a = NaiveStopScan(stops)
    b = StopScan(stops)
    out_a, out_b = [], []
    pos = 0
    for size in pieces:
        seg = text[pos : pos + size]
        pos += size
        out_a.append(a.feed(seg))
        out_b.append(b.feed(seg))
    return out_a, out_b, a.text, b.text


class StopScanTest(unittest.TestCase):
    def test_no_match_returns_none_every_feed(self):
        out_a, out_b, ta, tb = run("the quick brown fox jumps", STOPS, [3] * 9)
        self.assertEqual(out_a, [None] * 9)
        self.assertEqual(out_b, out_a)
        self.assertEqual(ta, tb)

    def test_match_inside_one_feed(self):
        text = "abc" + STOPS[0] + "def"
        out_a, out_b, _, _ = run(text, STOPS, [len(text)])
        self.assertEqual(out_a, [(0, 3)])
        self.assertEqual(out_b, out_a)

    def test_stop_spanning_feed_boundaries(self):
        stop = "<|im_end|>"
        for cut in range(1, len(stop)):
            text = "xy" + stop + "zz"
            out_a, out_b, _, _ = run(text, STOPS, [2 + cut, 10])
            self.assertEqual(out_a[-1], (0, 2), cut)
            self.assertEqual(out_b, out_a, cut)

    def test_single_char_feeds(self):
        text = "work " + STOPS[2] + " more text"
        out_a, out_b, _, _ = run(text, STOPS, [1] * len(text))
        self.assertEqual(out_a[-1], (2, 5))
        self.assertEqual(out_b, out_a)

    def test_lowest_stop_index_wins_within_a_feed(self):
        # STOP (index 4) starts earlier in the new text than <|im_end|>
        # (index 0); list order, not position, decides.
        text = "pad" + "STOP mid " + "<|im_end|>"
        out_a, out_b, _, _ = run(text, STOPS, [len(text)])
        self.assertEqual(out_a, [(0, 12)])
        self.assertEqual(out_b, out_a)

    def test_later_feed_can_lower_the_answer(self):
        # Index 4 matches first; a later feed brings the index-0 stop.
        text = "STOP here" + "<|im_end|>" + "tail"
        out_a, out_b, _, _ = run(text, STOPS, [9, 10, 4])
        self.assertEqual(out_a[0], (4, 0))
        self.assertEqual(out_a[1], (0, 9))
        self.assertEqual(out_b, out_a)

    def test_match_at_feed_boundary(self):
        out_a, out_b, _, _ = run("abcSTOP", STOPS, [6, 1])
        self.assertEqual(out_a, [None, (4, 3)])
        self.assertEqual(out_b, out_a)

    def test_overlapping_stops(self):
        stops = ["ab", "aab", "b"]
        text = "zaabz"
        out_a, out_b, _, _ = run(text, stops, [2, 3])
        # "ab" (index 0) at position 2 beats "aab" (index 1) at position 1:
        # list order, not position, decides.
        self.assertEqual(out_a[-1], (0, 2))
        self.assertEqual(out_b, out_a)

    def test_empty_stop_strings_are_ignored(self):
        out_a, out_b, _, _ = run("hello", ["", "bye"], [5])
        self.assertEqual(out_a, [None])
        self.assertEqual(out_b, out_a)

    def test_empty_feeds(self):
        out_a, out_b, _, _ = run("STOP", STOPS, [0, 4, 0])
        self.assertEqual(out_a, [None, (4, 0), (4, 0)])
        self.assertEqual(out_b, out_a)

    def test_unicode_stops(self):
        stops = ["", "→"]
        text = "résultat → " + "!"
        out_a, out_b, _, _ = run(text, stops, [4] * 6)
        self.assertEqual(out_a[-1], (0, 9))  # "" ignored; "→" is index 0 after filtering
        self.assertEqual(out_b, out_a)

    def test_random_segmentation_parity(self):
        rng = random.Random(20261226)
        alphabet = "abc<>|/STOPim_end " + ""
        for trial in range(60):
            stops = [
                "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 12)))
                for _ in range(rng.randint(1, 6))
            ]
            text = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 300)))
            # Sprinkle real stop strings at random depths.
            for _ in range(rng.randint(0, 3)):
                s = rng.choice(stops)
                if s:
                    at = rng.randrange(len(text) + 1)
                    text = text[:at] + s + text[at:]
            pieces = [rng.randint(1, 9) for _ in range(rng.randint(1, 40))]
            out_a, out_b, ta, tb = run(text, stops, pieces)
            self.assertEqual(out_b, out_a, f"trial {trial}")
            self.assertEqual(ta, tb)
