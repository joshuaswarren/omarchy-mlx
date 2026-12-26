# SPDX-License-Identifier: Apache-2.0
"""Lossless 12-bit BFloat16 KV staging: pack/unpack and the exhaustive grid test (WB #262)."""

from __future__ import annotations

import math
import random
import unittest

from omarchy_mlx.kv_stage12 import (
    CODE_WORDS,
    FINITE_WORDS,
    NAN_WORDS,
    SCALE,
    NotAStagingValueError,
    bf16_bits_to_float,
    bf16_bits_to_word,
    decode_word,
    dense_nbytes,
    e2m1_to_float,
    e4m3fn_to_float,
    float_to_bf16_bits,
    is_nan_word,
    is_staging_value,
    pack_bf16_bits,
    pack_words,
    scratch_savings_fraction,
    staging_nbytes,
    unpack_bf16_bits,
    unpack_words,
    word_to_bf16_bits,
)


class TestWordDecode(unittest.TestCase):
    def test_word_is_e2m1_times_e4m3fn_times_2_pow_minus_112(self):
        for e2 in range(16):
            for e4 in (0x00, 0x38, 0x40, 0x7E):
                word = (e2 << 8) | e4
                want = e2m1_to_float(e2) * e4m3fn_to_float(e4) * SCALE
                self.assertEqual(decode_word(word), want)

    def test_scale_is_two_to_the_minus_112(self):
        self.assertEqual(SCALE, 2.0**-112)

    def test_known_e2m1_values(self):
        self.assertEqual(
            sorted(e2m1_to_float(c) for c in range(16)),
            [-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0,
             0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
        )

    def test_known_e4m3fn_values(self):
        self.assertEqual(e4m3fn_to_float(0x00), 0.0)
        self.assertEqual(e4m3fn_to_float(0x01), 2.0**-9)
        self.assertEqual(e4m3fn_to_float(0x38), 1.0)
        self.assertEqual(e4m3fn_to_float(0x7E), 448.0)
        self.assertEqual(e4m3fn_to_float(0xB8), -1.0)
        self.assertTrue(math.isnan(e4m3fn_to_float(0x7F)))
        self.assertTrue(math.isnan(e4m3fn_to_float(0xFF)))

    def test_word_range_is_bf16_normal(self):
        finite = [decode_word(c) for c in range(CODE_WORDS) if not is_nan_word(c)]
        mags = [abs(v) for v in finite]
        self.assertEqual(min(m for m in mags if m > 0.0), 2.0**-122)
        self.assertEqual(max(mags), 2688.0 * 2.0**-112)

    def test_out_of_range_word_is_rejected(self):
        with self.assertRaises(ValueError):
            decode_word(-1)
        with self.assertRaises(ValueError):
            decode_word(CODE_WORDS)


class TestExhaustiveFinitePairs(unittest.TestCase):
    def test_all_4096_words_split_into_4064_finite_and_32_nan(self):
        nan = [c for c in range(CODE_WORDS) if is_nan_word(c)]
        self.assertEqual(len(nan), NAN_WORDS)
        self.assertEqual(CODE_WORDS - len(nan), FINITE_WORDS)
        for code in nan:
            self.assertTrue(math.isnan(decode_word(code)))
        for code in range(CODE_WORDS):
            if code not in nan:
                self.assertTrue(math.isfinite(decode_word(code)))

    def test_every_finite_pair_decodes_bit_exactly_to_bf16(self):
        """All 4,064 finite (E2M1, E4M3FN) pairs are exact BFloat16 values."""
        checked = 0
        for e2 in range(16):
            for e4 in range(256):
                if is_nan_word(e4):
                    continue
                word = (e2 << 8) | e4
                value = decode_word(word)
                bits = float_to_bf16_bits(value)
                # decode is exact: bf16 round-trip reproduces the value
                self.assertEqual(bf16_bits_to_float(bits), value, hex(word))
                # and the word's bf16 bits equal the conversion of the value
                self.assertEqual(word_to_bf16_bits(word), bits, hex(word))
                # the canonical word for those bits decodes to the same value
                self.assertEqual(
                    decode_word(bf16_bits_to_word(bits)), value, hex(word)
                )
                checked += 1
        self.assertEqual(checked, FINITE_WORDS)

    def test_every_finite_word_round_trips_through_bf16_bits(self):
        for code in range(CODE_WORDS):
            if is_nan_word(code):
                continue
            bits = word_to_bf16_bits(code)
            self.assertTrue(is_staging_value(bits), hex(code))
            self.assertEqual(
                word_to_bf16_bits(bf16_bits_to_word(bits)), bits, hex(code)
            )

    def test_off_grid_bf16_is_rejected(self):
        one = float_to_bf16_bits(1.0)
        self.assertFalse(is_staging_value(one))
        with self.assertRaises(NotAStagingValueError):
            bf16_bits_to_word(one)


class TestPacking(unittest.TestCase):
    def test_four_words_fill_six_bytes(self):
        words = [0x000, 0x181, 0x7FE, 0xFFF]
        packed = pack_words(words)
        self.assertEqual(len(packed), 6)
        self.assertEqual(unpack_words(packed, 4), words)

    def test_tail_group_uses_partial_bytes(self):
        for n in (1, 2, 3, 4, 5):
            words = [(0x123 + i * 0x111) & 0xFFF for i in range(n)]
            packed = pack_words(words)
            self.assertEqual(len(packed), (n * 12 + 7) // 8)
            self.assertEqual(unpack_words(packed, n), words)

    def test_all_4096_words_round_trip_in_groups(self):
        for start in range(0, CODE_WORDS, 4):
            group = list(range(start, start + 4))
            self.assertEqual(unpack_words(pack_words(group), 4), group)

    def test_pack_rejects_out_of_range_word(self):
        with self.assertRaises(ValueError):
            pack_words([0x1000])
        with self.assertRaises(ValueError):
            pack_words([-1])

    def test_unpack_short_buffer_is_rejected(self):
        with self.assertRaises(ValueError):
            unpack_words(pack_words([0x001]), 2)


class TestBFloat16StagingRoundTrip(unittest.TestCase):
    def _sample_bits(self):
        bits = []
        for code in range(0, CODE_WORDS, 13):
            if is_nan_word(code):
                continue
            bits.append(word_to_bf16_bits(code))
        return bits

    def test_pack_bf16_bits_round_trips_bit_exactly(self):
        bits = self._sample_bits()
        packed = pack_bf16_bits(bits)
        self.assertEqual(len(packed), staging_nbytes(len(bits)))
        self.assertEqual(unpack_bf16_bits(packed, len(bits)), bits)

    def test_off_grid_bf16_is_not_packable(self):
        with self.assertRaises(NotAStagingValueError):
            pack_bf16_bits([float_to_bf16_bits(1.0)])

    def test_64b_to_48b_scratch_cut(self):
        self.assertEqual(dense_nbytes(4), 8)
        self.assertEqual(staging_nbytes(4), 6)
        self.assertEqual(scratch_savings_fraction(), 0.25)
        # one 12-bit sample still rounds up to two bytes; groups of four save 2.
        self.assertEqual(staging_nbytes(1), dense_nbytes(1))
        for n in (4, 8, 256):
            self.assertLess(staging_nbytes(n), dense_nbytes(n))
        self.assertEqual(staging_nbytes(256), 384)
        self.assertEqual(dense_nbytes(256), 512)
    def _pair_parity_bytes(self, words):
        """Reference bytes from a carry-free big-int shift, independent of the
        production walk: the words are one 12n-bit little-endian number."""
        n = len(words)
        value = 0
        for i in range(n - 1, -1, -1):
            value = (value << 12) | words[i]
        return value.to_bytes((n * 12 + 7) // 8, "little")

    def test_pack_words_matches_one_bigint_shift_at_odd_sizes(self):
        rng = random.Random(20261225)
        for n in (0, 1, 2, 3, 5, 8, 31, 64, 4095, 4097):
            words = [rng.randrange(0, CODE_WORDS) for _ in range(n)]
            self.assertEqual(pack_words(words), self._pair_parity_bytes(words), n)
            self.assertEqual(unpack_words(pack_words(words), n), words, n)

    def test_unpack_words_odd_tail_reads_two_bytes_not_one(self):
        # a lone trailing word needs its high nibble from the next byte
        words = [0xABC, 0xDEF]
        packed = pack_words(words)
        self.assertEqual(len(packed), 3)
        self.assertEqual(unpack_words(packed, 2), words)
        # truncating the tail byte loses the second word outright, old and new
        with self.assertRaises(ValueError):
            unpack_words(packed[:2], 2)
        with self.assertRaises(ValueError):
            unpack_words(packed[:1], 2)


if __name__ == "__main__":
    unittest.main()
