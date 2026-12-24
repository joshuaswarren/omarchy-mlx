"""Head select for wide ArgPartition (shaders/argpartition_head.comp).

A model of the shader's four phases, run tile by tile in shuffled order, against
a plain stable sort. No GPU, no MLX, standard library only. The shader itself
runs against a host stable sort in overlay/tests/omarchy/test_indexing_ops.cpp.
"""

import random
import re
import struct
from pathlib import Path

import pytest

SHADERS = Path(__file__).resolve().parents[1] / "overlay/mlx/backend/omarchy/shaders"
TILE = 2048
ALL = 0xFFFFFFFF
# (shift, bins, mask of the digits already found), as in find_digit().
PHASES = [(21, 2048, 0), (10, 2048, 0xFFE00000), (0, 1024, 0xFFFFFC00)]


def key_of(v):
    bits = struct.unpack("<I", struct.pack("<f", v))[0]
    if (bits & 0x7FFFFFFF) > 0x7F800000:
        return ALL
    if v == 0.0:
        bits = 0
    return ~bits & ALL if bits & 0x80000000 else bits | 0x80000000


def head_select(keys, k, rng):
    n = len(keys)
    tiles = [range(t, min(t + TILE, n)) for t in range(0, n, TILE)]
    prefix, rank = 0, k
    ties_before = []
    for shift, bins, found in PHASES:
        hist = [0] * bins
        tile_hist = [None] * len(tiles)
        for t in rng.sample(range(len(tiles)), len(tiles)):
            own = [0] * bins
            for i in tiles[t]:
                if (keys[i] ^ prefix) & found == 0:
                    own[(keys[i] >> shift) & (bins - 1)] += 1
            tile_hist[t] = own
            hist = [a + b for a, b in zip(hist, own)]
        assert 1 <= rank <= sum(hist)
        below = digit = 0
        while below + hist[digit] < rank:
            below += hist[digit]
            digit += 1
        prefix |= digit << shift
        rank -= below
        if bins == 1024:
            run = 0
            for own in tile_hist:
                ties_before.append(run)
                run += own[digit]

    assert prefix == sorted(keys)[k - 1]
    assert k - rank == sum(key < prefix for key in keys)

    out = [None] * n
    picks = [None] * k
    counter = 0
    for t in rng.sample(range(len(tiles)), len(tiles)):
        ties = ties_before[t]
        slots = {}
        for i in tiles[t]:
            if keys[i] == prefix:
                if ties < rank:
                    slots[i] = k - rank + ties
                ties += 1
        # Threads of a tile reach the pick counter in any order.
        for i in rng.sample(tiles[t], len(tiles[t])):
            if keys[i] < prefix:
                slots[i] = counter
                counter += 1
            if i in slots:
                assert picks[slots[i]] is None
                picks[slots[i]] = (keys[i], i)
            elif i >= k:
                out[i] = i
    assert counter == k - rank

    head = [i for _, i in sorted(picks)]
    out[:k] = head
    unpicked = sorted(set(range(k)) - set(head))
    holes = [i for i in head if i >= k]
    assert len(unpicked) == len(holes)
    for hole, i in zip(holes, unpicked):
        assert out[hole] is None
        out[hole] = i
    return out


def rows(n, rng):
    inf, nan = float("inf"), float("nan")
    yield "random", [rng.uniform(-1, 1) for _ in range(n)]
    yield "ascending", [float(i) for i in range(n)]
    yield "descending", [float(-i) for i in range(n)]
    yield "all equal", [1.5] * n
    yield "few values", [float(rng.randrange(5)) for _ in range(n)]
    yield "signed zeros", [rng.choice((0.0, -0.0)) for _ in range(n)]
    yield "one low bit apart", [
        struct.unpack("<f", struct.pack("<I", 0x3F800000 + rng.randrange(3)))[0]
        for _ in range(n)
    ]
    # QSA: negated relu sums, many exactly zero, blocks past the query at +inf.
    yield "qsa", [
        inf if i >= n - n // 3 else -max(0.0, rng.gauss(0, 1)) for i in range(n)
    ]
    yield "fewer visible than k", [
        -rng.random() if i < 100 else inf for i in range(n)
    ]
    yield "nan and inf", [rng.choice((nan, inf, -inf, 0.0, 1.0)) for _ in range(n)]
    yield "mostly nan", [1.0 if i % 997 == 0 else nan for i in range(n)]
    yield "subnormal", [rng.uniform(-1e-39, 1e-39) for _ in range(n)]


@pytest.mark.parametrize("n", [8193, 10240, 16385])
def test_head_matches_stable_argsort_and_rest_is_a_permutation(n):
    rng = random.Random(n)
    for name, row in rows(n, rng):
        keys = [key_of(v) for v in row]
        want = sorted(range(n), key=lambda i: (keys[i], i))
        for k in (1, 2, 255, 511, 512):
            got = head_select(keys, k, rng)
            assert got[:k] == want[:k], (name, k)
            assert sorted(got) == list(range(n)), (name, k)


def test_longest_row():
    rng = random.Random(20)
    n = 1 << 20
    keys = [key_of(float(rng.randrange(5000))) for _ in range(n)]
    got = head_select(keys, 512, rng)
    assert got[:512] == sorted(range(n), key=lambda i: (keys[i], i))[:512]
    assert sorted(got) == list(range(n))


def test_arrival_order_does_not_change_the_output():
    rng = random.Random(7)
    keys = [key_of(float(rng.randrange(40))) for _ in range(12000)]
    first = head_select(keys, 512, random.Random(0))
    for seed in range(1, 6):
        assert head_select(keys, 512, random.Random(seed)) == first


def _function(text, name):
    start = text.index(name)
    return text[start : text.index("\n}\n", start) + 3]


def test_shader_orders_keys_like_the_sort_it_replaces():
    head = (SHADERS / "argpartition_head.comp").read_text()
    wide = (SHADERS / "argsort_radix_wide.comp").read_text()
    assert _function(head, "uint key_of(float v)") == _function(
        wide, "uint key_of(float v)"
    )


def test_model_uses_the_shader_digits():
    text = (SHADERS / "argpartition_head.comp").read_text()
    shifts = re.search(r"phase == 0u \? (\d+)u : phase == 1u \? (\d+)u : (\d+)u;", text)
    assert [int(s) for s in shifts.groups()] == [p[0] for p in PHASES]
    masks = re.search(
        r"phase == 0u \? 0u : phase == 1u \? 0x(\w+)u : 0x(\w+)u;", text
    )
    assert [0] + [int(m, 16) for m in masks.groups()] == [p[2] for p in PHASES]
    assert "#define TILE_ELEMS 2048u" in text
    # The three digits cover each of the 32 key bits once.
    digits = [(bins - 1) << shift for shift, bins, _ in PHASES]
    assert sum(digits) == ALL and digits[0] | digits[1] | digits[2] == ALL
