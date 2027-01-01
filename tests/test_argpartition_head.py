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
# Fills the pick sort up to a power of two. The same bits as a NaN key.
PAD = ALL


def key_of(v):
    bits = struct.unpack("<I", struct.pack("<f", v))[0]
    if (bits & 0x7FFFFFFF) > 0x7F800000:
        return ALL
    if v == 0.0:
        bits = 0
    return ~bits & ALL if bits & 0x80000000 else bits | 0x80000000


def sort_steps(width):
    """(size, [(lo, hi), ...]) for each step between two barriers of the pick sort."""
    size = 2
    while size <= width:
        stride = size >> 1
        while stride:
            pairs = []
            for tid in range(width // 2):
                lo = ((tid & ~(stride - 1)) << 1) | (tid & (stride - 1))
                pairs.append((lo, lo | stride))
            yield size, pairs
            stride >>= 1
        size <<= 1


def sort_picks(picks):
    width = 1
    while width < len(picks):
        width <<= 1
    s = picks + [(PAD, PAD)] * (width - len(picks))
    for size, pairs in sort_steps(width):
        for lo, hi in pairs:
            if (s[lo] > s[hi]) == ((lo & size) == 0):
                s[lo], s[hi] = s[hi], s[lo]
    return s[: len(picks)]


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

    head = [i for _, i in sort_picks(picks)]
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
        for k in (1, 2, 3, 255, 257, 511, 512):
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


def test_pick_sort_sorts_every_input():
    # 0-1 principle: compare-exchange steps that sort every input of zeros and
    # ones sort every input. By induction over size, a block of the size loop
    # gets an ascending half, then a descending half, so (size / 2 + 1)^2 inputs
    # cover it. Input a * n + b has a ones at the end of the first half and b at
    # the start of the second; that bit of wires[i] is its value at position i.
    for width in [1 << w for w in range(1, 10)]:
        steps = list(sort_steps(width))
        for _, pairs in steps:
            # No position is in two pairs, so threads of a step do not race.
            assert sorted(i for pair in pairs for i in pair) == list(range(width))
        for size in sorted({size for size, _ in steps}):
            half = size // 2
            n = half + 1
            every = (1 << n * n) - 1
            each_a = every // ((1 << n) - 1)
            block = [every - ((1 << (half - i) * n) - 1) for i in range(half)]
            block += [((1 << n) - (2 << i)) * each_a for i in range(half)]
            wires = block * (width // size)
            for step_size, pairs in steps:
                if step_size != size:
                    continue
                for lo, hi in pairs:
                    small, large = wires[lo] & wires[hi], wires[lo] | wires[hi]
                    up = (lo & size) == 0
                    wires[lo], wires[hi] = (small, large) if up else (large, small)
            for i in range(width - 1):
                if i // size == (i + 1) // size:
                    up = (i & size) == 0
                    low, high = (i, i + 1) if up else (i + 1, i)
                    assert wires[low] & ~wires[high] == 0, (width, size, i)


def test_nan_picks_sort_before_the_padding():
    # Equal keys, so only the index keeps a NaN pick ahead of the padding. The
    # host admits rows up to 2^20, so no index reaches PAD.
    assert key_of(float("nan")) == PAD
    last = (1 << 20) - 1
    for k in (1, 3, 5, 129, 255, 257, 511):
        picks = [(PAD, last - i) for i in range(k)]
        assert sort_picks(picks) == picks[::-1]
    host = (SHADERS.parent / "primitives.cpp").read_text()
    guard = host[host.index("const bool head_shape_ok") :]
    assert "row_length <= (1u << 20)" in guard[: guard.index(";")]


# sort_picks() models this text. Change both together.
SHADER_PICK_SORT = """
  uint width = 1u;
  while (width < k) {
    width <<= 1u;
  }
  for (uint i = tid; i < MAX_HEAD; i += 256u) {
    S_KEY(i) = i < k ? cand.values[cand_key + i] : PAD;
    S_IDX(i) = i < k ? cand.values[cand_idx + i] : PAD;
    S_MARK(i) = 0u;
  }
  barrier();
  for (uint size = 2u; size <= width; size <<= 1u) {
    for (uint stride = size >> 1u; stride > 0u; stride >>= 1u) {
      if (tid < width / 2u) {
        uint lo = ((tid & ~(stride - 1u)) << 1u) | (tid & (stride - 1u));
        uint hi = lo | stride;
        uint ka = S_KEY(lo);
        uint kb = S_KEY(hi);
        uint ia = S_IDX(lo);
        uint ib = S_IDX(hi);
        bool after = ka > kb || (ka == kb && ia > ib);
        if (after == ((lo & size) == 0u)) {
          S_KEY(lo) = kb;
          S_KEY(hi) = ka;
          S_IDX(lo) = ib;
          S_IDX(hi) = ia;
        }
      }
      barrier();
    }
  }
"""


def test_model_uses_the_shader_pick_sort():
    text = (SHADERS / "argpartition_head.comp").read_text()
    assert "#define PAD 0xFFFFFFFFu\n" in text
    start = text.index("  uint width = 1u;")
    end = text.index("  // The head, and a mark", start)
    assert text[start:end].split() == SHADER_PICK_SORT.split()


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
