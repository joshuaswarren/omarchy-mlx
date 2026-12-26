#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""ABBA bench: scalar vs vectorized 12-bit staging codec paths.

Arm A is the scalar per-word/per-byte implementation (_pack_words_ref /
_unpack_words_ref plus per-element dict/struct conversions) -- the code the
module shipped before this change. Arm B is the numpy-vectorized batch path.
Both arms run the same generated workload each rep; output parity (packed
bytes and unpacked ints) is asserted every rep.
"""

from __future__ import annotations

import argparse
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from omarchy_mlx import kv_stage12 as k


def build_workload(n_samples: int, seed: int):
    rng = random.Random(seed)
    # Realistic staging mix: the whole finite grid cycled, plus noise.
    grid_words = [c for c in range(k.CODE_WORDS) if not k.is_nan_word(c)]
    words = [grid_words[rng.randrange(len(grid_words))] for _ in range(n_samples)]
    bits = [k.word_to_bf16_bits(w) for w in words]
    return words, bits


def arm_scalar(words, bits):
    packed_w = k._pack_words_ref(words)
    unpacked_w = k._unpack_words_ref(packed_w, len(words))
    packed_b = k._pack_words_ref(k.bf16_bits_to_word(b) for b in bits)
    unpacked_b = [
        k.word_to_bf16_bits(c) for c in k._unpack_words_ref(packed_b, len(bits))
    ]
    return packed_w, unpacked_w, packed_b, unpacked_b


def arm_vector(words, bits):
    packed_w = k.pack_words(words)
    unpacked_w = k.unpack_words(packed_w, len(words))
    packed_b = k.pack_bf16_bits(bits)
    unpacked_b = k.unpack_bf16_bits(packed_b, len(bits))
    return packed_w, unpacked_w, packed_b, unpacked_b


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=131072)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()

    words, bits = build_workload(args.samples, args.seed)

    # Warm both arms once; assert byte/int parity on every timed rep.
    for name, arm in (("scalar", arm_scalar), ("vector", arm_vector)):
        out = arm(words, bits)
        globals()[f"_{name}_golden"] = out

    a_ms, b_ms = [], []
    for rep in range(args.reps):
        order = (
            (("a", arm_scalar), ("b", arm_vector))
            if rep % 2 == 0
            else (
                ("b", arm_vector),
                ("a", arm_scalar),
            )
        )
        for tag, arm in order:
            t0 = time.perf_counter()
            out = arm(words, bits)
            ms = (time.perf_counter() - t0) * 1000.0
            assert out == _scalar_golden == _vector_golden, (
                f"parity break rep {rep} arm {tag}"
            )
            (a_ms if tag == "a" else b_ms).append(ms)
            print(f"rep {rep} {tag}: {ms:9.2f} ms")

    am, bm = statistics.median(a_ms), statistics.median(b_ms)
    print(f"\nsamples={args.samples} reps={args.reps}")
    print(f"scalar   median {am:9.2f} ms")
    print(f"vector   median {bm:9.2f} ms")
    print(f"speedup {am / bm:6.2f}x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
