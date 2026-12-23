"""CPU model of the norm: how often would each broken order show in the output?
Checks the new input classes before spending GPU time. float32 throughout."""
import numpy as np

rng = np.random.default_rng(7)
f = np.float32
N = 2560


def bf(v):
    b = np.asarray(v, f).view(np.uint32).astype(np.uint64)
    return ((b + 0x7FFF + ((b >> 16) & 1)) >> 16).astype(np.uint32)


def un(h):
    return (h.astype(np.uint32) << 16).view(f)


def fold(groups):
    """Sum each row left to right, then a pairwise tree over the rows."""
    acc = np.zeros(groups.shape[0], f)
    for c in range(groups.shape[1]):
        acc = (acc + groups[:, c] * groups[:, c]).astype(f)
    while len(acc) > 1:
        if len(acc) & 1:
            acc = np.append(acc, f(0))
        acc = (acc[0::2] + acc[1::2]).astype(f)
    return acc[0]


def out(total, a, w):
    norm = f(1) / np.sqrt(f(total / f(N)) + f(1e-6), dtype=f)
    return bf((a * (f(norm) * w).astype(f)).astype(f))


def make(c):
    w = un(bf((2 * rng.random(N) + 0.1).astype(f)))
    if c == 0:
        return un(bf((8 * rng.standard_normal(N)).astype(f))), w
    a = (np.ldexp(1 + rng.random(N), -30) * rng.choice([-1, 1], N)).astype(f)
    l = rng.integers(256)
    big = {1: 0, 2: 9, 3: rng.integers(10)}[c]
    v = np.ldexp(0.75 + 0.24 * rng.random(10), -12)
    v[big] = 1 + 0.4 * rng.random()
    a[10 * l:10 * l + 10] = v
    return un(bf(a.astype(f))), w


for c in range(4):
    n = 2000
    hit = {"reversed": 0, "sibling tree": 0}
    for _ in range(n):
        a, w = make(c)
        ten = a.reshape(256, 10)
        ref = out(fold(ten), a, w)
        rev = ten.reshape(256, 5, 2)[:, ::-1].reshape(256, 10)
        hit["reversed"] += np.any(out(fold(rev), a, w) != ref)
        q = a.reshape(320, 8)
        sib = np.zeros((256, 16), f)
        sib[:, :8] = q[:256]
        sib[:64, 8:] = q[256:]
        hit["sibling tree"] += np.any(out(fold(sib), a, w) != ref)
    print(f"class {c}: of {n} seeds", hit)
