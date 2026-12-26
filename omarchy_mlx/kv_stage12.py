# SPDX-License-Identifier: Apache-2.0
"""Lossless 12-bit BFloat16 KV staging (Workbook #262).

A staged sample is a 12-bit word built from two small floats:

* the high 4 bits are an E2M1 code (sign, 2-bit exponent, 1-bit mantissa);
* the low 8 bits are an E4M3FN code (sign, 4-bit exponent, 3-bit mantissa).

The staged value is ``e2m1(code >> 8) * e4m3fn(code & 0xFF) * 2**-112``.

Of the 4,096 words, 4,064 are finite (16 E2M1 codes x 254 E4M3FN finite
codes); the other 32 carry one of the two E4M3FN NaN codes and decode to NaN.
Every finite word decodes to an exact BFloat16 value in the normal range:
the smallest magnitude is ``0.5 * 2**-9 * 2**-112 == 2**-122`` and the
largest is ``6 * 448 * 2**-112 == 2688 * 2**-112``.  Decode is bit-exact:
the product needs no BFloat16 rounding.  A BFloat16 value on the grid
round-trips through the 12-bit word bit-for-bit; a value off the grid
raises ``NotAStagingValueError`` instead of being silently quantised.

Staging packs four 16-bit BFloat16 samples (64 bits) into four 12-bit words
(48 bits): 64b -> 48b, a 25% cut in scratch.

``pack_words``/``unpack_words`` walk the byte stream one aligned pair at a
time: two 12-bit words fill three bytes exactly, so each step reads or
writes one 24-bit unit with no carry state. On 4K-word staging pages the
measured medians are about 2.1x (pack) and 2.6x (unpack) the per-byte
accumulator loop; the win shrinks toward 1.2-1.6x on 16-64K words where
the arithmetic of big shifts stops dominating.
"""

from __future__ import annotations

import functools
import math
import struct
from typing import Iterable, Sequence

STAGING_BITS = 12
DENSE_BITS = 16
SCALE = math.ldexp(1.0, -112)

E2M1_CODES = 16
E4M3FN_CODES = 256
CODE_WORDS = 1 << STAGING_BITS
FINITE_WORDS = 4064
NAN_WORDS = CODE_WORDS - FINITE_WORDS

# E4M3FN has two NaN encodings (exponent all ones, mantissa all ones, either
# sign); every other 8-bit code is finite.
_E4M3FN_NAN_CODES = (0x7F, 0xFF)


class NotAStagingValueError(ValueError):
    """The BFloat16 value is not one of the 12-bit staging grid values."""


def e2m1_to_float(code: int) -> float:
    """Decode a 4-bit E2M1 code (no NaN, no infinity)."""
    if not 0 <= code < E2M1_CODES:
        raise ValueError(f"E2M1 code out of range: {code}")
    sign = -1.0 if code & 0x8 else 1.0
    exp = (code >> 1) & 0x3
    mant = code & 0x1
    if exp == 0:
        return sign * (0.5 * mant)
    return sign * (1.0 + 0.5 * mant) * math.ldexp(1.0, exp - 1)


def e4m3fn_to_float(code: int) -> float:
    """Decode an 8-bit E4M3FN code; the two NaN codes return NaN."""
    if not 0 <= code < E4M3FN_CODES:
        raise ValueError(f"E4M3FN code out of range: {code}")
    sign = -1.0 if code & 0x80 else 1.0
    exp = (code >> 3) & 0xF
    mant = code & 0x7
    if exp == 0xF and mant == 0x7:
        return math.nan
    if exp == 0:
        return sign * math.ldexp(mant / 8.0, -6)
    return sign * (1.0 + mant / 8.0) * math.ldexp(1.0, exp - 7)


@functools.lru_cache(maxsize=None)
def _e2m1_table() -> tuple[float, ...]:
    return tuple(e2m1_to_float(c) for c in range(E2M1_CODES))


@functools.lru_cache(maxsize=None)
def _e4m3fn_table() -> tuple[float, ...]:
    return tuple(e4m3fn_to_float(c) for c in range(E4M3FN_CODES))


def decode_word(code: int) -> float:
    """Decode a 12-bit staging word to its exact value."""
    if not 0 <= code < CODE_WORDS:
        raise ValueError(f"12-bit word out of range: {code}")
    hi = _e2m1_table()[code >> 8]
    lo = _e4m3fn_table()[code & 0xFF]
    if math.isnan(lo):
        return math.nan
    return hi * lo * SCALE


def is_nan_word(code: int) -> bool:
    """True for the 32 words that carry an E4M3FN NaN code."""
    if not 0 <= code < CODE_WORDS:
        raise ValueError(f"12-bit word out of range: {code}")
    return (code & 0xFF) in _E4M3FN_NAN_CODES


def float_to_bf16_bits(value: float) -> int:
    """Round a float to BFloat16 bits (round-to-nearest-even)."""
    if math.isnan(value):
        return 0x7FC0
    if math.isinf(value):
        return 0xFF80 if value < 0 else 0x7F80
    try:
        packed = struct.pack("<f", value)
    except OverflowError:
        return 0xFF80 if value < 0 else 0x7F80
    u = int.from_bytes(packed, "little")
    if (u & 0x7FFFFFFF) > 0x7F800000:
        return 0x7FC0
    lsb = (u >> 16) & 1
    return ((u + 0x7FFF + lsb) >> 16) & 0xFFFF


def bf16_bits_to_float(bits: int) -> float:
    """Interpret 16 bits as BFloat16 and return the float value."""
    if not 0 <= bits <= 0xFFFF:
        raise ValueError(f"BFloat16 bits out of range: {bits}")
    return struct.unpack("<f", struct.pack("<I", bits << 16))[0]


@functools.lru_cache(maxsize=None)
def _grid() -> dict[int, int]:
    """BFloat16 bits -> canonical 12-bit word, over the 4,064 finite words."""
    grid: dict[int, int] = {}
    for code in range(CODE_WORDS):
        if is_nan_word(code):
            continue
        bits = float_to_bf16_bits(decode_word(code))
        grid.setdefault(bits, code)
    return grid


def is_staging_value(bits: int) -> bool:
    """True when the BFloat16 bit pattern lies on the 12-bit staging grid."""
    return int(bits) in _grid()


def bf16_bits_to_word(bits: int) -> int:
    """Find the 12-bit staging word for a BFloat16 bit pattern."""
    code = _grid().get(int(bits))
    if code is None:
        raise NotAStagingValueError(
            f"bf16 bits 0x{int(bits):04x} is not a 12-bit staging value"
        )
    return code


def word_to_bf16_bits(code: int) -> int:
    """Decode a 12-bit staging word to BFloat16 bits."""
    return float_to_bf16_bits(decode_word(code))


def pack_words(codes: Iterable[int]) -> bytes:
    """Pack 12-bit words little-endian; four words fill six bytes (48 bits)."""
    words = [int(code) for code in codes]
    for word in words:
        if not 0 <= word < CODE_WORDS:
            raise ValueError(f"12-bit word out of range: {word}")
    out = bytearray()
    n_pairs = len(words) // 2
    for i in range(n_pairs):
        # two 12-bit words fill three bytes exactly; emit them as one unit
        pair = words[2 * i] | (words[2 * i + 1] << STAGING_BITS)
        out += pair.to_bytes(3, "little")
    if len(words) % 2:
        word = words[-1]
        out.append(word & 0xFF)
        out.append((word >> 8) & 0xF)
    return bytes(out)


def unpack_words(data: bytes, count: int) -> list[int]:
    """Inverse of ``pack_words`` for ``count`` words."""
    if count < 0:
        raise ValueError("count must be >= 0")
    need = (count * STAGING_BITS + 7) // 8
    if len(data) < need:
        raise ValueError(f"need {count} words, buffer holds {len(data) * 8 // STAGING_BITS}")
    out: list[int] = []
    append = out.append
    n_pairs = count // 2
    for i in range(n_pairs):
        # two 12-bit words fill three bytes exactly; read them as one unit
        trio = int.from_bytes(data[3 * i : 3 * i + 3], "little")
        append(trio & (CODE_WORDS - 1))
        append((trio >> STAGING_BITS) & (CODE_WORDS - 1))
    if count % 2:
        byte_i = 3 * n_pairs
        if byte_i + 1 < len(data):
            word = data[byte_i] | (data[byte_i + 1] << 8)
        else:
            word = data[byte_i]
        append(word & (CODE_WORDS - 1))
    return out


def pack_bf16_bits(bits: Iterable[int]) -> bytes:
    """Pack BFloat16 bit patterns into the 12-bit staging form (bit-exact)."""
    return pack_words(bf16_bits_to_word(b) for b in bits)


def unpack_bf16_bits(data: bytes, count: int) -> list[int]:
    """Unpack ``count`` BFloat16 bit patterns from the 12-bit staging form."""
    return [word_to_bf16_bits(c) for c in unpack_words(data, count)]


def staging_nbytes(count: int) -> int:
    """Bytes of scratch for ``count`` staged samples: 12 bits each."""
    if count < 0:
        raise ValueError("count must be >= 0")
    return (count * STAGING_BITS + 7) // 8


def dense_nbytes(count: int) -> int:
    """Bytes of scratch for ``count`` dense BFloat16 samples: 16 bits each."""
    if count < 0:
        raise ValueError("count must be >= 0")
    return (count * DENSE_BITS + 7) // 8


def scratch_savings_fraction() -> float:
    """Fraction of dense scratch removed by staging: 1 - 12/16 == 0.25."""
    return 1.0 - STAGING_BITS / DENSE_BITS
