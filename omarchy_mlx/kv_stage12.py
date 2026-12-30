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
"""

from __future__ import annotations

import functools
import math
import struct
from collections.abc import Iterable

import numpy as np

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


@functools.cache
def _e2m1_table() -> tuple[float, ...]:
    return tuple(e2m1_to_float(c) for c in range(E2M1_CODES))


@functools.cache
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


@functools.cache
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


def _pack_words_ref(codes: Iterable[int]) -> bytes:
    """Scalar reference of ``pack_words``: the ABBA bench's legacy arm."""
    out = bytearray()
    acc = 0
    nbits = 0
    for code in codes:
        word = int(code)
        if not 0 <= word < CODE_WORDS:
            raise ValueError(f"12-bit word out of range: {code}")
        acc |= word << nbits
        nbits += STAGING_BITS
        while nbits >= 8:
            out.append(acc & 0xFF)
            acc >>= 8
            nbits -= 8
    if nbits:
        out.append(acc & 0xFF)
    return bytes(out)


def _unpack_words_ref(data: bytes, count: int) -> list[int]:
    """Scalar reference of ``unpack_words``: the ABBA bench's legacy arm."""
    if count < 0:
        raise ValueError("count must be >= 0")
    out: list[int] = []
    acc = 0
    nbits = 0
    for byte in data:
        acc |= byte << nbits
        nbits += 8
        while nbits >= STAGING_BITS and len(out) < count:
            out.append(acc & (CODE_WORDS - 1))
            acc >>= STAGING_BITS
            nbits -= STAGING_BITS
    if len(out) != count:
        raise ValueError(f"need {count} words, buffer holds {len(out)}")
    return out


@functools.cache
def _word_bits_lut() -> np.ndarray:
    """``uint16[CODE_WORDS]``: staging word -> BFloat16 bits (NaN -> 0x7FC0)."""
    return np.array([word_to_bf16_bits(c) for c in range(CODE_WORDS)], dtype=np.uint16)


@functools.cache
def _bits_word_lut() -> np.ndarray:
    """``int32[1 << 16]``: BFloat16 bits -> canonical word, -1 off the grid."""
    table = np.full(1 << 16, -1, dtype=np.int32)
    for bits, code in _grid().items():
        table[bits] = code
    return table


def _pack_words_arr(words: np.ndarray) -> bytes:
    """Bit-pack validated words; two words fill three bytes exactly."""
    n = int(words.shape[0])
    if n == 0:
        return b""
    a = words.astype(np.uint16, copy=False)
    if n & 1:
        a = np.concatenate([a, np.zeros(1, np.uint16)])
    p = a.reshape(-1, 2)
    out = np.stack(
        (
            p[:, 0] & 0xFF,
            (p[:, 0] >> 8) | ((p[:, 1] & 0xF) << 4),
            p[:, 1] >> 4,
        ),
        axis=1,
    ).astype(np.uint8)
    return out.reshape(-1)[: (n * STAGING_BITS + 7) // 8].tobytes()


def _pack_input(values: Iterable[int]) -> tuple[list[int] | np.ndarray, np.ndarray]:
    """Use a typed integer buffer directly, or materialize a generic iterable."""
    message = "packing requires a one-dimensional input"
    # Converting an empty array to a list would lose its original shape.
    if getattr(values, "ndim", 1) != 1:
        raise TypeError(message)
    if type(values) is np.ndarray and values.dtype.kind in "iub":
        return values, values
    raw = list(values)
    try:
        arr = np.asarray(raw)
    except ValueError as exc:
        # NumPy cannot infer a shape for ragged nested sequences.
        raise TypeError(message) from exc
    if arr.ndim != 1:
        raise TypeError(message)
    return raw, arr


def pack_words(codes: Iterable[int]) -> bytes:
    """Pack 1D 12-bit words little-endian; four words fill six bytes (48 bits)."""
    raw, arr = _pack_input(codes)
    if arr.dtype.kind in "iub":
        words = arr.astype(np.int64, copy=False)
        bad = np.flatnonzero((words < 0) | (words >= CODE_WORDS))
        if bad.size:
            raise ValueError(f"12-bit word out of range: {raw[int(bad[0])]}")
    else:
        vals = []
        for c in raw:
            w = int(c)
            if not 0 <= w < CODE_WORDS:
                raise ValueError(f"12-bit word out of range: {c}")
            vals.append(w)
        words = np.asarray(vals, dtype=np.int64)
    return _pack_words_arr(words)


def _unpack_words_arr(data: bytes, count: int) -> np.ndarray:
    """Extract ``count`` 12-bit words; three bytes hold two words exactly."""
    avail = len(data) * 8 // STAGING_BITS
    if avail < count:
        raise ValueError(f"need {count} words, buffer holds {avail}")
    buf = np.frombuffer(data[: (count * STAGING_BITS + 7) // 8], dtype=np.uint8)
    pad = -buf.size % 3
    if pad:
        buf = np.concatenate([buf, np.zeros(pad, np.uint8)])
    t = buf.reshape(-1, 3).astype(np.uint16)
    words = np.empty(t.shape[0] * 2, np.uint16)
    words[0::2] = t[:, 0] | ((t[:, 1] & 0xF) << 8)
    words[1::2] = (t[:, 1] >> 4) | (t[:, 2] << 4)
    return words[:count]


def unpack_words(data: bytes, count: int) -> list[int]:
    """Inverse of ``pack_words`` for ``count`` words."""
    if count < 0:
        raise ValueError("count must be >= 0")
    if not isinstance(data, (bytes, bytearray, memoryview)):
        data = bytes(data)
    return _unpack_words_arr(data, count).tolist()


def pack_bf16_bits(bits: Iterable[int]) -> bytes:
    """Pack 1D BFloat16 bit patterns into the 12-bit staging form (bit-exact)."""
    raw, arr = _pack_input(bits)
    table = _bits_word_lut()
    if arr.dtype.kind == "u" and arr.dtype.itemsize == 2:
        # Every uint16 bit pattern is in range for the lookup.
        words = table[arr]
    else:
        if arr.dtype.kind in "iub":
            vals = arr.astype(np.int64, copy=False)
        else:
            vals = np.asarray([int(b) for b in raw], dtype=np.int64)
        ok = (vals >= 0) & (vals <= 0xFFFF)
        words = np.where(ok, table[np.clip(vals, 0, 0xFFFF)], -1)
    bad = np.flatnonzero(words < 0)
    if bad.size:
        i = int(bad[0])
        raise NotAStagingValueError(
            f"bf16 bits 0x{int(raw[i]):04x} is not a 12-bit staging value"
        )
    return _pack_words_arr(words.astype(np.uint16))


def unpack_bf16_bits(data: bytes, count: int) -> list[int]:
    """Unpack ``count`` BFloat16 bit patterns from the 12-bit staging form."""
    if count < 0:
        raise ValueError("count must be >= 0")
    if not isinstance(data, (bytes, bytearray, memoryview)):
        data = bytes(data)
    return _word_bits_lut()[_unpack_words_arr(data, count)].tolist()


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
