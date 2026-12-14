"""Python reference for the host-side HINT8-PC pack (D1 byte parity).

Transcribed from refract quant.zig:332-537 (packHint8PcCpu). The C++
twin lives in overlay/mlx/backend/omarchy/hint8_pack.h; test_hint8_pack.cpp
compares their packed bytes on seeded fixtures.
"""

import math
import struct

HINT8_BLOCK_SIZE = 256


def f32(x: float) -> float:
    """Round-trip a Python f64 through IEEE f32, matching the canonical Zig
    packHint8PcCpu (quant.zig:531,544,545 use f32 for amax/scale/inv_scale).
    Without this, Python's f64 intermediates diverge from the C++/Zig f32 path
    at round-to-nearest-even ties."""
    return struct.unpack("<f", struct.pack("<f", x))[0]
HINT8_DEFAULT_SEED = 0x52454652
HINT8_SCALE_FLOOR = 1e-20


def hint8_hadamard_sign(col: int, seed: int) -> float:
    h = ((col ^ seed) * 0x9E3779B1) & 0xFFFFFFFFFFFFFFFF
    h ^= h >> 16
    h = (h * 0x85EBCA6B) & 0xFFFFFFFFFFFFFFFF
    h ^= h >> 13
    return -1.0 if (h & 1) else 1.0


def fwht256_in_place(buf: list[float]) -> None:
    half = 1
    while half < 256:
        for base in range(0, 256, half << 1):
            for j in range(half):
                a, b = buf[base + j], buf[base + j + half]
                buf[base + j] = f32(a + b)
                buf[base + j + half] = f32(a - b)
        half <<= 1
    for i in range(256):
        buf[i] = f32(buf[i] * 0.0625)


def rotate_hint8_block_forward(src: list[float], col_base: int, seed: int) -> list[float]:
    # Absolute column (quant.zig:418), matching the act-side rotation.
    dst = [f32(src[col_base + c] * hint8_hadamard_sign(col_base + c, seed)) for c in range(256)]
    fwht256_in_place(dst)
    return dst


def round_to_nearest_even_i8(x: float) -> int:
    if not math.isfinite(x):
        return 0
    clamped = max(-127.0, min(127.0, x))
    floor_v = math.floor(clamped)
    frac = clamped - floor_v
    if frac > 0.5:
        v = floor_v + 1.0
    elif frac < 0.5:
        v = floor_v
    else:
        v = floor_v + 1.0 if (int(floor_v) & 1) else floor_v
    return int(max(-127.0, min(127.0, v)))


def pack_hint8_pc(src: list[list[float]], seed: int = HINT8_DEFAULT_SEED):
    """Returns (i8_bytes row-major, scales list[float])."""
    rows = len(src)
    cols = len(src[0]) if rows else 0
    out_i8 = bytearray(rows * cols)
    out_scales: list[float] = []
    for r in range(rows):
        rot: list[float] = []
        amax = 0.0
        for g in range(0, cols, 256):
            rot.extend(rotate_hint8_block_forward(src[r], g, seed))
        for v in rot:
            amax = max(amax, abs(v))
        positive = amax > 0.0 and math.isfinite(amax)
        scale = f32(amax / 127.0) if positive else 0.0
        inv_scale = f32(127.0 / max(amax, HINT8_SCALE_FLOOR)) if positive else 0.0
        out_scales.append(scale)
        for c in range(cols):
            out_i8[r * cols + c] = round_to_nearest_even_i8(f32(rot[c] * inv_scale)) & 0xFF
    return bytes(out_i8), out_scales


def scale_bytes(scales: list[float]) -> bytes:
    return b"".join(struct.pack("<f", s) for s in scales)