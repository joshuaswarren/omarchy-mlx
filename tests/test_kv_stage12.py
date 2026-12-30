# SPDX-License-Identifier: Apache-2.0
"""Lossless 12-bit BFloat16 KV staging: pack/unpack and the exhaustive grid test (WB #262)."""

from __future__ import annotations

import math
import random
import unittest

import numpy as np

from omarchy_mlx import kv_stage12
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


class TestVectorizedParity(unittest.TestCase):
    """The numpy batch paths are bit-identical to the scalar reference twins."""

    def test_pack_words_matches_scalar_over_random_counts(self):
        rng = random.Random(7)
        for n in list(range(17)) + [255, 256, 257, 4096, 4097]:
            words = [rng.randrange(CODE_WORDS) for _ in range(n)]
            self.assertEqual(pack_words(words), kv_stage12._pack_words_ref(words), n)

    def test_unpack_words_matches_scalar(self):
        rng = random.Random(11)
        for n in (1, 2, 3, 4, 5, 127, 1024):
            words = [rng.randrange(CODE_WORDS) for _ in range(n)]
            packed = pack_words(words)
            self.assertEqual(
                unpack_words(packed, n),
                kv_stage12._unpack_words_ref(packed, n),
            )
        packed = pack_words(list(range(CODE_WORDS))) + b"\xaa\xbb"
        self.assertEqual(
            unpack_words(packed, CODE_WORDS),
            kv_stage12._unpack_words_ref(packed, CODE_WORDS),
        )

    def test_unpack_short_buffer_error_text_matches(self):
        for data, count in ((b"\x01\x02", 5), (b"", 1), (pack_words([1, 2]), 3)):
            with self.assertRaises(ValueError) as got:
                unpack_words(data, count)
            with self.assertRaises(ValueError) as want:
                kv_stage12._unpack_words_ref(data, count)
            self.assertEqual(str(got.exception), str(want.exception))

    def test_pack_words_error_reports_first_bad_code(self):
        for bad in ([1, 2, 4096, 3], [-1] + [0] * 3):
            with self.assertRaises(ValueError) as got:
                pack_words(bad)
            with self.assertRaises(ValueError) as want:
                kv_stage12._pack_words_ref(bad)
            self.assertEqual(str(got.exception), str(want.exception))

    def test_pack_words_takes_generators_and_coercible_inputs(self):
        words = [7, 8, 9, 10]
        self.assertEqual(pack_words(iter(words)), pack_words(words))
        self.assertEqual(pack_words([True, 2.9]), pack_words([1, 2]))
        self.assertEqual(unpack_words(bytearray(pack_words(words)), 4), words)
        self.assertEqual(unpack_words(list(pack_words(words)), 4), words)

    def test_bf16_paths_match_scalar_composition(self):
        rng = random.Random(13)
        words = [
            w
            for w in (rng.randrange(CODE_WORDS) for _ in range(4097))
            if not is_nan_word(w)
        ]
        bits = [word_to_bf16_bits(w) for w in words]
        packed = pack_bf16_bits(bits)
        self.assertEqual(
            packed,
            kv_stage12._pack_words_ref(bf16_bits_to_word(b) for b in bits),
        )
        self.assertEqual(
            unpack_bf16_bits(packed, len(bits)),
            [word_to_bf16_bits(c) for c in unpack_words(packed, len(bits))],
        )
        self.assertEqual(unpack_bf16_bits(packed, len(bits)), bits)

    def test_nan_words_unpack_to_canonical_bf16_nan(self):
        packed = pack_words([0x07F, 0x0FF, 0x17F, 0xFFF])
        self.assertEqual(unpack_bf16_bits(packed, 4), [0x7FC0, 0x7FC0, 0x7FC0, 0x7FC0])

    def test_off_grid_bits_error_matches_scalar(self):
        for bits in ([float_to_bf16_bits(1.0), 3, 4], [0xFFFF, 0x1234]):
            with self.assertRaises(NotAStagingValueError) as got:
                pack_bf16_bits(bits)
            with self.assertRaises(NotAStagingValueError) as want:
                kv_stage12._pack_words_ref(bf16_bits_to_word(b) for b in bits)
            self.assertEqual(str(got.exception), str(want.exception))


class TestPackingArrayInputs(unittest.TestCase):
    def test_strided_readonly_integer_buffers_match_iterables(self):
        for pack, values in (
            (pack_words, [0, 0x123, 0xFFF, 0xABC, 42]),
            (pack_bf16_bits, [word_to_bf16_bits(x) for x in (0, 1, 2, 3, 4)]),
        ):
            for dtype in ("<u2", ">u2", "i4", "u8"):
                backing = np.zeros(2 * len(values), dtype=dtype)
                view = backing[-1::-2]
                view[:] = values
                view.flags.writeable = False
                self.assertEqual(pack(view), pack(values))
                self.assertEqual(pack(view[:0]), b"")

    def test_first_invalid_integer_keeps_the_same_error(self):
        for pack, dtype, values in (
            (pack_words, "u8", [0, 2**64 - 1, 4096]),
            (pack_bf16_bits, ">u2", [word_to_bf16_bits(0), 3, 0xFFFF]),
        ):
            with self.assertRaises(ValueError) as array_error:
                pack(np.array(values, dtype=dtype))
            with self.assertRaises(ValueError) as iterable_error:
                pack(values)
            self.assertIs(type(array_error.exception), type(iterable_error.exception))
            self.assertEqual(str(array_error.exception), str(iterable_error.exception))


class TestPackingDimensions(unittest.TestCase):
    def test_packers_reject_non_1d_arrays(self):
        for pack in (pack_bf16_bits, pack_words):
            for shape in ((4, 4), (2, 2, 2), (0, 4), ()):
                with (
                    self.subTest(packer=pack.__name__, shape=shape),
                    self.assertRaisesRegex(TypeError, "one-dimensional"),
                ):
                    pack(np.zeros(shape, dtype=np.uint16))

    def test_packers_reject_nested_lists(self):
        for pack in (pack_bf16_bits, pack_words):
            for values in ([[0, 1, 2, 3], [4, 5, 6, 7]], [[0], [1, 2]]):
                with (
                    self.subTest(packer=pack.__name__, values=values),
                    self.assertRaisesRegex(TypeError, "one-dimensional"),
                ):
                    pack(values)


if __name__ == "__main__":
    unittest.main()
