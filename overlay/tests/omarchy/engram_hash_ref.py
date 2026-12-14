"""Python reference for EngramHashSpec + PLE row dequant (D5 fixture gen).

Transcribed bit-exact from refract qwen4_config.zig (splitmix64, isPrime,
nthPrimeAfter, init, hashStep) and rfrt_io.zig (dequantizeTokenRows). The
C++ twin lives in overlay/mlx/backend/omarchy/engram_hash.h.
"""

import struct

SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
SPLITMIX_M1 = 0xBF58476D1CE4E5B9
SPLITMIX_M2 = 0x94D049BB133111EB
PLE_LAYER_PRIME = 10007
MASK64 = (1 << 64) - 1


def splitmix64(v: int) -> int:
    v = (v + SPLITMIX_GAMMA) & MASK64
    v = ((v ^ (v >> 30)) * SPLITMIX_M1) & MASK64
    v = ((v ^ (v >> 27)) * SPLITMIX_M2) & MASK64
    return v ^ (v >> 31)


def is_prime(v: int) -> bool:
    if v < 2:
        return False
    if v == 2:
        return True
    if v % 2 == 0:
        return False
    d = 3
    while d * d <= v:
        if v % d == 0:
            return False
        d += 2
    return True


def nth_prime_after(start: int, count: int) -> int:
    p = start
    remaining = count
    while remaining > 0:
        remaining -= 1
        p += 1
        while not is_prime(p):
            p += 1
    return p


def init(vocab_size: int, ngram_size: int, ngram_heads: int,
         heads_per_ngram: int, ple_seed: int, layer_index: int,
         ngram_vocab_size_base: int):
    max_i64 = (1 << 63) - 1
    half = max(1, (max_i64 // max(1, vocab_size)) // 2)
    layer_seed = (ple_seed + PLE_LAYER_PRIME * layer_index) & MASK64
    multipliers = []
    for i in range(ngram_size):
        h = splitmix64((layer_seed + SPLITMIX_GAMMA * (i + 1)) & MASK64)
        multipliers.append(2 * (h % half) + 1)
    base_start = ngram_vocab_size_base - 1 if ngram_vocab_size_base > 0 else 0
    p = base_start
    skip = layer_index * ngram_heads
    if skip > 0:
        p = nth_prime_after(p, skip)
    head_vocab_sizes = []
    for _ in range(ngram_heads):
        p = nth_prime_after(p, 1)
        head_vocab_sizes.append(p)
    return multipliers, head_vocab_sizes


def hash_step(multipliers, head_vocab_sizes, prev, cur, eos):
    ngram_size = len(prev) + 1
    shifted = [0] * ngram_size
    shifted[0] = cur
    shifted[1] = prev[ngram_size - 2]
    for s in range(2, ngram_size):
        older = prev[ngram_size - 1 - s]
        shifted[s] = eos if shifted[s - 1] == eos else older
    mixed = shifted[0] * multipliers[0]
    out_rows = [0] * len(head_vocab_sizes)
    for order in range(1, ngram_size):
        mixed ^= shifted[order] * multipliers[order]
        lo = (order - 1) * (len(head_vocab_sizes) // (ngram_size - 1))
        heads = len(head_vocab_sizes) // (ngram_size - 1)
        for j in range(heads):
            out_rows[lo + j] = mixed % head_vocab_sizes[lo + j]
    return out_rows


def bf16_to_f32(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits << 16))[0]


def dequant_row(w, scales, biases):
    """w: list[int] holding u8 bytes (refract @floatFromInt(Vec8U8), zero-extend),
    scales/biases: list[int16 bf16 bits]. Returns list[float]."""
    dst = [0.0] * len(w)
    for g, (s, b) in enumerate(zip(scales, biases)):
        s = bf16_to_f32(s)
        b = bf16_to_f32(b)
        for e in range(64):
            dst[g * 64 + e] = w[g * 64 + e] * s + b
    return dst
