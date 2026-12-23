"""Old vs new bf16_store over every float32 with an all-ones exponent (2^24 patterns).

For any other exponent both NaN tests are false, so both versions run the same
rounding line and cannot differ.
"""
import numpy as np

U = np.uint32
mant = np.arange(1 << 23, dtype=U)
b = np.concatenate([U(0x7F800000) | mant, U(0xFF800000) | mant])
rne = ((b + U(0x7FFF) + ((b >> U(16)) & U(1))) >> U(16)) & U(0xFFFF)
quiet = (b >> U(16)) | U(0x40)
nan = (b & U(0x7FFFFFFF)) > U(0x7F800000)
old = np.where((b & U(0x7FFF0000)) == U(0x7F800000), quiet, rne)
new = np.where(nan, quiet, rne)
is_nan16 = lambda h: (h & U(0x7FFF)) > U(0x7F80)

for i in np.flatnonzero(~nan):
    print(f"inf {b[i]:#010x}: old {old[i]:#06x} new {new[i]:#06x}")
print("NaN inputs:", int(nan.sum()))
print("stored as non-NaN, old:", int((nan & ~is_nan16(old)).sum()))
print("stored as non-NaN, new:", int((nan & ~is_nan16(new)).sum()))
print("0x7fffffff: old", hex(int(old[(1 << 23) - 1])), "new", hex(int(new[(1 << 23) - 1])))
assert not (nan & ~is_nan16(new)).any()
assert (new[~nan] == (b[~nan] >> U(16))).all()
