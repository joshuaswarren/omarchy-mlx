"""Parity tests for omarchy_mlx.detok_fast (pure Python, no mlx import)."""

import random
import unittest

from omarchy_mlx.detok_fast import FastBPE, StockBPE, _byte_decoder


class _FakeTokenizer:
    """Minimal tokenizer surface: __len__ + convert_ids_to_tokens."""

    def __init__(self, pieces):
        self.pieces = pieces

    def __len__(self):
        return len(self.pieces)

    def convert_ids_to_tokens(self, ids):
        return [self.pieces[i] for i in ids]


def _bpe_vocab():
    """A byte-level-BPE-ish vocab exercising every stock code path."""
    decoder = _byte_decoder()
    alphabet = list(decoder)                      # all mappable chars
    rng = random.Random(0xB9E)
    pieces = []
    # Single chars cover byte 0 ('Ā' falsy quirk), 'Ġ' lone space, ASCII.
    pieces.extend(alphabet)
    # Multi-char pieces incl. split-utf8 fragments ('Ã', '©' ... map to
    # individual high bytes that only decode in pairs).
    for _ in range(2000):
        pieces.append("".join(rng.choice(alphabet) for _ in range(rng.randint(1, 6))))
    # Non-alphabet chars hit the utf-8 fallback branch of _decode_bytes.
    # "€Ã" ends in the held b'\xc3' byte, so '€' reaches finalize's
    # char loop unflushed (KeyError path); "€" alone always flushes.
    pieces.extend(["€", "✓x", "", "€Ã"])
    # A lone 'Ġ' is guaranteed present via the alphabet singles.
    return pieces


class TestFastBPEParity(unittest.TestCase):
    def setUp(self):
        self.vocab = _bpe_vocab()
        self.tok = _FakeTokenizer(self.vocab)

    def _run(self, stream):
        """Feed a token stream; compare full observable state each step."""
        a, b = StockBPE(self.tok), FastBPE(self.tok)
        for t in stream:
            a.add_token(t)
            b.add_token(t)
            self.assertEqual(a.text, b.text, f"text diverged after token {t}")
            self.assertEqual(a.last_segment, b.last_segment)
            self.assertEqual(a.offset, b.offset)
        self.assertEqual(a.tokens, b.tokens)
        # finalize on whatever is still held back
        try:
            a.finalize()
        except KeyError:
            with self.assertRaises(KeyError):
                b.finalize()
        else:
            b.finalize()
        self.assertEqual(a.text, b.text)
        self.assertEqual(a.last_segment, b.last_segment)
        self.assertEqual(a.offset, b.offset)
        return a.text

    def test_random_streams(self):
        rng = random.Random(0xD3C)
        for _ in range(40):
            self._run([rng.randrange(len(self.vocab)) for _ in range(rng.randint(1, 60))])

    def test_padded_vocab_fallback(self):
        n = len(self.vocab)
        self._run([n, n + 7, 3, n])           # ids past the map -> "!"

    def test_lone_space_holdback(self):
        g = self.vocab.index("Ġ")             # the lone space char
        a = self.vocab.index("a")
        # A lone 'Ġ' piece flushes only after the next piece arrives.
        self._run([g, a, g, g, a])

    def test_split_utf8_holdback(self):
        # 'Ã' -> b'\xc3' alone decodes as U+FFFD (held); '©' -> b'\xa9'
        # completes it to 'é'. Both orders exercised.
        c3 = self.vocab.index("Ã")
        a9 = self.vocab.index("©")
        self._run([c3, a9, c3, a9])
        self._run([c3])                        # finalize on held bytes

    def test_byte0_quirk(self):
        # 'Ā' maps to byte 0; add_token's falsy test emits its utf-8
        # instead (b'\xc4\x80'). Only finalize maps it to b'\x00'.
        a0 = self.vocab.index("Ā")
        self._run([a0, self.vocab.index("x")])
        # A held-back 'Ā'-ending piece reaches finalize's different path.
        self._run([a0])

    def test_finalize_keyerror_mirrored(self):
        # A non-alphabet char held at finalize KeyErrors in stock; the
        # fast path must raise the same KeyError, not succeed. "€Ã"'s
        # byte image ends in the incomplete b'\xc3', so '€' stays in
        # _unflushed where finalize's char loop sees it.
        t = self.vocab.index("€Ã")
        a, b = StockBPE(self.tok), FastBPE(self.tok)
        a.add_token(t)
        b.add_token(t)
        self.assertTrue(a._unflushed)
        with self.assertRaises(KeyError):
            a.finalize()
        with self.assertRaises(KeyError):
            b.finalize()

    def test_reset(self):
        rng = random.Random(7)
        a, b = StockBPE(self.tok), FastBPE(self.tok)
        for t in rng.sample(range(len(self.vocab)), 20):
            a.add_token(t)
            b.add_token(t)
        a.reset()
        b.reset()
        self.assertEqual(a.text, b.text)
        self.assertEqual(a.offset, b.offset)
        for t in rng.sample(range(len(self.vocab)), 20):
            a.add_token(t)
            b.add_token(t)
            self.assertEqual(a.last_segment, b.last_segment)

    def test_first_space_trim(self):
        # Leading space of the first flushed text is trimmed once.
        g = self.vocab.index("Ġ")
        x = self.vocab.index("x")
        y = self.vocab.index("y")
        self._run([g, x, g, y])


if __name__ == "__main__":
    unittest.main()
