"""Trig-invariance probe: sin/cos/fast.rope on one backend, dumped as raw
f32 bits, compared across backends.

Leg A (Vulkan):  python3 tests/trig_backend_parity.py dump > leg_vulkan.json
Leg B (Metal):   python3 tests/trig_backend_parity.py dump > leg_metal.json
Compare:         python3 tests/trig_backend_parity.py compare leg_a.json leg_b.json

Every input is deterministic and generated from stdlib math/struct only,
so the two legs agree bit-for-bit on the inputs. Outputs are f32 bit
patterns (hex) so NaN payloads and signed zeros survive the round trip.
The compare step also evaluates a float64 oracle for sin/cos and for
rope(traditional=False) so a divergence is attributed to a side, not
just counted.
"""

import json
import math
import platform
import struct
import sys


def bits(f):
    return struct.unpack("<I", struct.pack("<f", f))[0]


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def lcg_values(n, seed=0x5DEECE66D):
    # Deterministic f32 inputs in [-1, 1] via a 48-bit LCG, same on every host.
    out = []
    state = seed & ((1 << 48) - 1)
    for _ in range(n):
        state = (state * 0x5DEECE66D + 0xB) & ((1 << 48) - 1)
        out.append(f32((state / float(1 << 48)) * 2.0 - 1.0))
    return out


def logspace(lo, hi, n):
    llo, lhi = math.log10(lo), math.log10(hi)
    return [f32(10.0 ** (llo + (lhi - llo) * i / (n - 1))) for i in range(n)]


def rope_angles(positions, dims, base):
    # The args the rope kernels actually feed trig: pos * base^(-2i/dims).
    half = dims // 2
    inv = [f32(base ** (-2.0 * i / dims)) for i in range(half)]
    return [f32(p * f) for p in positions for f in inv]


def case_args():
    edges = [
        0.0, -0.0, 1e-45, -1e-45,
        f32(1e4 - 1e-3), f32(-(1e4 - 1e-3)), 10000.0, -10000.0,
        f32(1e4 + 1e-3), f32(-(1e4 + 1e-3)),
        f32(5e5 - 1.0), f32(-(5e5 - 1.0)), 500000.0, -500000.0,
        f32(5e5 + 1.0), f32(-(5e5 + 1.0)),
        1e6, -1e6, 1e9, -1e9,
        math.inf, -math.inf, math.nan,
    ]
    builtin_band = logspace(1e-3, 1e4, 700)
    reduced_band = logspace(1e4 + 1e-3, 5e5, 700)
    positions = [0, 1, 2, 3, 7, 15, 63, 127, 511, 1023, 2047, 4095, 8191, 16383]
    rope10k = rope_angles(positions, 128, 10000.0)
    rope500k = rope_angles(positions, 128, 500000.0)
    mirror = [f32(-a) for a in rope10k if a > 0]
    return {
        "edges": edges,
        "builtin_band": builtin_band,
        "reduced_band": reduced_band,
        "rope_theta1e4": rope10k,
        "rope_theta5e5": rope500k,
        "rope_neg": mirror,
    }


def dump():
    import mlx.core as mx

    cases = {}
    for name, args in case_args().items():
        a = mx.array(args, dtype=mx.float32)
        s = mx.sin(a)
        c = mx.cos(a)
        mx.eval(s, c)
        cases[name] = {
            "args_hex": [format(bits(v), "08x") for v in args],
            "sin_hex": [format(bits(v), "08x") for v in s.tolist()],
            "cos_hex": [format(bits(v), "08x") for v in c.tolist()],
        }

    # rope op cases: x is (T, D) f32, dims = D.
    T, D = 64, 128
    x = lcg_values(T * D)
    xa = mx.array(x, dtype=mx.float32).reshape(1, 1, T, D)
    for label, traditional, base, offset in [
        ("rope_tradFalse_b1e4", False, 10000.0, 0),
        ("rope_tradFalse_b1e4_off512", False, 10000.0, 512),
        ("rope_tradFalse_b5e5_off2048", False, 500000.0, 2048),
        ("rope_tradTrue_b1e4", True, 10000.0, 0),
    ]:
        y = mx.fast.rope(
            xa, D, traditional=traditional, base=base, scale=1.0,
            offset=offset)
        mx.eval(y)
        cases[label] = {
            "x_hex": [format(bits(v), "08x") for v in x],
            "T": T,
            "D": D,
            "traditional": traditional,
            "base": base,
            "offset": offset,
            "out_hex": [
                format(bits(v), "08x")
                for v in y.reshape(-1).tolist()
            ],
        }

    print(json.dumps({
        "mlx": mx.__version__,
        "host": platform.node(),
        "machine": platform.machine(),
        "cases": cases,
    }, indent=1))


def unhex(v):
    return struct.unpack("<f", struct.pack("<I", int(v, 16)))[0]


def ulp_delta(a, b):
    # Ordered-int distance; only meaningful for same-sign finite values.
    if math.isnan(a) or math.isnan(b):
        return None
    if math.isinf(a) or math.isinf(b):
        return 0 if a == b else None
    if (a < 0) != (b < 0):
        return None
    ia, ib = bits(a), bits(b)
    return abs(ia - ib)


def rope_oracle_f64(case):
    # traditional=False half-split rope in float64.
    T, D, base, offset = case["T"], case["D"], case["base"], case["offset"]
    x = [unhex(v) for v in case["x_hex"]]
    half = D // 2
    out = []
    for t in range(T):
        pos = t + offset
        row = x[t * D:(t + 1) * D]
        for i in range(half):
            ang = pos * (base ** (-2.0 * i / D))
            c, s = math.cos(ang), math.sin(ang)
            out.append(row[i] * c - row[i + half] * s)
        for i in range(half):
            ang = pos * (base ** (-2.0 * i / D))
            c, s = math.cos(ang), math.sin(ang)
            out.append(row[i + half] * c + row[i] * s)
    return out


def stats(name, args, got_a, got_b, oracle):
    n = len(got_a)
    bitexact = sum(
        1 for i in range(n) if format(bits(got_a[i]), "08x")
        == format(bits(got_b[i]), "08x"))
    nan_a = [math.isnan(v) for v in got_a]
    nan_b = [math.isnan(v) for v in got_b]
    nan_mismatch = sum(1 for i in range(n) if nan_a[i] != nan_b[i])
    max_ulp, max_abs = 0, 0.0
    for i in range(n):
        d = ulp_delta(got_a[i], got_b[i])
        if d is not None:
            max_ulp = max(max_ulp, d)
        if math.isfinite(got_a[i]) and math.isfinite(got_b[i]):
            max_abs = max(max_abs, abs(got_a[i] - got_b[i]))
    err_a = err_b = 0.0
    if oracle is not None:
        for i in range(n):
            if math.isfinite(got_a[i]):
                err_a = max(err_a, abs(got_a[i] - oracle[i]))
            if math.isfinite(got_b[i]):
                err_b = max(err_b, abs(got_b[i] - oracle[i]))
    return {
        "case": name, "n": n, "bitexact": bitexact,
        "nan_mismatch": nan_mismatch, "max_ulp": max_ulp,
        "max_abs": max_abs, "err_a_vs_f64": err_a, "err_b_vs_f64": err_b,
    }


def compare(path_a, path_b):
    A = json.load(open(path_a))
    B = json.load(open(path_b))
    rows = []
    for name, ca in A["cases"].items():
        if name not in B["cases"]:
            rows.append({"case": name, "missing_in_b": True})
            continue
        cb = B["cases"][name]
        if ca.get("args_hex") and ca["args_hex"] != cb["args_hex"]:
            rows.append({"case": name, "input_mismatch": True})
            continue
        for key in ("sin_hex", "cos_hex"):
            if key not in ca:
                continue
            ga = [unhex(v) for v in ca[key]]
            gb = [unhex(v) for v in cb[key]]
            oracle = None
            if "args_hex" in ca:
                args = [unhex(v) for v in ca["args_hex"]]
                fn = math.sin if key == "sin_hex" else math.cos
                oracle = [fn(a) if math.isfinite(a) else math.nan
                          for a in args]
            rows.append(stats(
                name + "." + key[:-4], ca["args_hex"], ga, gb, oracle))
        if "out_hex" in ca:
            ga = [unhex(v) for v in ca["out_hex"]]
            gb = [unhex(v) for v in cb["out_hex"]]
            oracle = None
            if not ca["traditional"]:
                oracle = rope_oracle_f64(ca)
            rows.append(stats(name, None, ga, gb, oracle))
    print(json.dumps({"a": {"mlx": A["mlx"], "host": A["host"]},
                      "b": {"mlx": B["mlx"], "host": B["host"]},
                      "rows": rows}, indent=1))


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "dump":
        dump()
    elif len(sys.argv) >= 4 and sys.argv[1] == "compare":
        compare(sys.argv[2], sys.argv[3])
    else:
        print(__doc__)
        sys.exit(2)
