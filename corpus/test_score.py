import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score as sc


class Words(unittest.TestCase):
    def test_ones_tens_and_teens(self):
        self.assertEqual(sc.words(0), "zero")
        self.assertEqual(sc.words(7), "seven")
        self.assertEqual(sc.words(13), "thirteen")
        self.assertEqual(sc.words(40), "forty")
        self.assertEqual(sc.words(42), "forty two")
        self.assertEqual(sc.words(99), "ninety nine")


class Normalize(unittest.TestCase):
    def test_symbols_digits_and_case_collapse_to_words(self):
        self.assertEqual(sc.normalize("one & two"), "ONE AND TWO")
        self.assertEqual(sc.normalize("50%"), "FIFTY PERCENT")
        self.assertEqual(sc.normalize("hello,  world!"), "HELLO WORLD")
        self.assertEqual(sc.normalize("1,234"), "ONE THOUSAND TWO HUNDRED THIRTY FOUR")
        self.assertEqual(sc.normalize("3.5"), "THREE POINT FIVE")
        self.assertEqual(sc.normalize("came 1st"), "CAME FIRST")
        self.assertEqual(sc.normalize("the 22nd time"), "THE TWENTY SECOND TIME")
        self.assertEqual(sc.normalize(None), "")

    def test_reference_and_hypothesis_share_one_normalizer(self):
        # the same utterance scores zero edits whichever side carries the noise
        self.assertEqual(sc.normalize("It is 2:00 & done"), sc.normalize("it is two zero and done"))


class Edits(unittest.TestCase):
    def test_levenshtein_over_words(self):
        self.assertEqual(sc.edits([], []), 0)
        self.assertEqual(sc.edits(["a"], []), 1)
        self.assertEqual(sc.edits([], ["a", "b"]), 2)
        self.assertEqual(sc.edits("the cat sat".split(), "the cat sat".split()), 0)
        self.assertEqual(sc.edits("the cat sat".split(), "the dog sat".split()), 1)
        self.assertEqual(sc.edits("a b c".split(), "a x b y c".split()), 2)


class Score(unittest.TestCase):
    def manifest(self):
        return {"samples": [
            {"utt_id": "u1", "subset": "clean", "reference": "the quick brown fox"},
            {"utt_id": "u2", "subset": "clean", "reference": "jumps over"},
            {"utt_id": "u3", "subset": "noise", "reference": "fifty percent"},
        ]}

    def test_wer_buckets_per_subset(self):
        rows = {"u1": {"hypothesis": "the quick brown fox", "latency_ms": 100},
                "u2": {"hypothesis": "jumps over it", "latency_ms": 50},
                "u3": {"hypothesis": None}}
        out = sc.score(self.manifest(), rows)
        clean = out["clean"]
        self.assertEqual((clean["n"], clean["scored"], clean["ref_words"], clean["edits"]), (2, 2, 6, 1))
        self.assertEqual(clean["wer"], round(1 / 6, 4))
        self.assertEqual(clean["empty_rate"], 0.0)
        self.assertEqual((clean["latency_p50_ms"], clean["latency_p95_ms"]), (50, 100))
        noise = out["noise"]
        self.assertEqual((noise["errors"], noise["scored"], noise["wer"]), (1, 0, 1.0))
        self.assertIsNone(noise["empty_rate"])

    def test_a_missing_row_counts_every_reference_word_as_a_deletion(self):
        out = sc.score(self.manifest(), {})
        self.assertEqual(out["clean"]["edits"], 6)
        self.assertEqual(out["clean"]["errors"], 2)

    def test_empty_hypothesis_counts_in_the_empty_rate(self):
        rows = {"u1": {"hypothesis": "the quick brown fox"},
                "u2": {"hypothesis": ""}, "u3": {"hypothesis": "fifty percent"}}
        out = sc.score(self.manifest(), rows)
        self.assertEqual(out["clean"]["empty"], 1)
        self.assertEqual(out["clean"]["empty_rate"], 0.5)


if __name__ == "__main__":
    unittest.main()
