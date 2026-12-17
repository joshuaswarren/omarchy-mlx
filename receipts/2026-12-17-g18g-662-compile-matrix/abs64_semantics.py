import random

M = (1 << 64) - 1

def s64(x):
    x &= M
    return x - (1 << 64) if x >> 63 else x

def old_abs(a):  # (a ^ (a >> 63)) - (a >> 63), arithmetic shift, wrap
    sh = a >> 63
    return s64((a ^ sh) - sh)

def new_abs(a):  # (a ^ -int64(a < 0)) + int64(a < 0), wrap
    m = 1 if a < 0 else 0
    return s64((a ^ s64(-m)) + m)

def ref_abs(a):  # numpy/MLX semantics: wrapping two's complement, INT64_MIN stays INT64_MIN
    return s64(-a) if a < 0 else a

edge = [0, 1, -1, 2, -2, 2**31 - 1, -2**31, 2**31, -2**31 - 1, 2**32, -2**32, 2**63 - 1, -2**63, -2**63 + 1]
random.seed(662)
vals = edge + [s64(random.getrandbits(64)) for _ in range(200000)]
bad = [(v, old_abs(v), new_abs(v), ref_abs(v)) for v in vals if not (old_abs(v) == new_abs(v) == ref_abs(v))]
print("values checked:", len(vals), "mismatches:", len(bad), bad[:3])
print("INT64_MIN ->", new_abs(-2**63), "(wraps to itself, as before)")
