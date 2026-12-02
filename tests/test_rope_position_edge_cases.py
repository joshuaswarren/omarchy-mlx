#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""RoPE position-index edge cases: 0, 1, max_ctx.

Contract under test: fused mx.fast.rope must index token positions as
offset + arange(T) — the same indices a KV-cache decode stream visits
(upstream rope.metal: `L = scale * (pos.y + batch_offset)`). Three
indices bound that indexing:

  pos 0        theta = 0 in every band, so the rotation is the identity.
               The gate is BIT-EXACT: cos(0)=1 and sin(0)=0 exactly in
               every trig path, so a kernel that starts counting at 1,
               reads a stale offset, or applies any nonzero phase cannot
               pass. An off-by-one here is invisible to any tolerance
               gate (theta ~1e-2 max) — only identity catches it.

  pos 1        the smallest nonzero step; every band rotates by inv_freq
               exactly once. fp32-reachable gate 1e-5, the same bound
               tests/test_trig_rope_parity.py applies at offsets 0-31.

  max_ctx      the tail window whose last token sits at index
               MAX_CTX - 1 = 32767 (the fleet's trained context:
               tests/test_serve_catalog.py "trained_tokens": 32768).
               theta reaches 3.3e4 rad — inside the Cody-Waite band on
               Vulkan and metal::fast::sin on Metal — where rounding
               theta to fp32 (ulp(3.3e4) ~ 2e-3) sets the error floor,
               not the trig path. The gate is computed from that floor,
               not a fixed number: an off-by-one or index wrap at the
               context end moves theta by one full inv_freq step (up to
               1 rad) and is O(1) — it cannot hide under the floor.

Both pairing layouts are checked: traditional=True rotates pairs
(2i, 2i+1); traditional=False rotates (i, i + dims/2). Frequencies are
identical (base^-2i/dims); only the pairing differs.

Run on any host with mlx + a working default device:

    python3 tests/test_rope_position_edge_cases.py
    python3 -m pytest tests/test_rope_position_edge_cases.py -v

Harness self-check (any host, no mlx needed, must exit 0):

    python3 tests/test_rope_position_edge_cases.py --selfcheck
"""

import sys
from pathlib import Path

import numpy as np

SEED = 20261201
DIMS = 64
BASE = 10000.0
SCALE = 1.0
# Last admissible position index is MAX_CTX - 1.
MAX_CTX = 32768
TOL_POS1 = 1e-5
# Gate headroom over the fp32-theta floor. The floor covers only the
# theta rounding; the kernel also pays fp32 sin/cos and rotation
# arithmetic on top, which measured ~4x the floor on an M1 Vulkan
# wheel — 8x leaves room for other trig paths while the target bug
# class (an index shift is O(1)) stays two orders of magnitude above
# the gate. The additive term is the Z2 Cody-Waite band bound the
# kernel trig path adds (tests/test_trig_rope_parity.py TOL_Z2).
FLOOR_FACTOR = 8.0
TRIG_BAND_MARGIN = 1e-4


def inv_freqs(dims=DIMS, base=BASE):
    """base^{-2i/dims} for i in [0, dims/2) — identical in both layouts."""
    half = dims // 2
    return np.exp(-np.arange(half, dtype=np.float64) * np.log(base) / half)


def rope_ref(x64, positions, dims=DIMS, base=BASE, scale=SCALE,
             traditional=False, theta=None):
    """Float64 RoPE over explicit position indices.

    theta lets a caller substitute the fp32-rounded kernel argument to
    measure the floor any fp32-theta kernel must pay. Pairing matches
    upstream rope.metal: traditional pairs (2i, 2i+1), otherwise
    (i, i + dims/2). Forward rotation: x1*c - x2*s, x1*s + x2*c.
    """
    T = x64.shape[-2]
    assert len(positions) == T
    if theta is None:
        theta = (positions.astype(np.float64) * scale)[:, None] \
            * inv_freqs(dims, base)[None, :]
    c, s = np.cos(theta), np.sin(theta)
    out = x64.copy()
    half = dims // 2
    if traditional:
        x1 = x64[..., 0::2]
        x2 = x64[..., 1::2]
        out[..., 0::2] = x1 * c - x2 * s
        out[..., 1::2] = x1 * s + x2 * c
    else:
        x1 = x64[..., :half]
        x2 = x64[..., half:]
        out[..., :half] = x1 * c - x2 * s
        out[..., half:] = x1 * s + x2 * c
    return out


def kernel_theta(positions, dims=DIMS, base=BASE, scale=SCALE):
    """theta as the kernel computes it: L = scale * pos in fp32, then
    theta = L * inv_freq in fp32 (rope.metal)."""
    L32 = np.float32(scale) * positions.astype(np.float32)
    inv32 = inv_freqs(dims, base).astype(np.float32)
    return (L32[:, None] * inv32[None, :]).astype(np.float64)


def max_abs_err(got32, ref64):
    return float(np.max(np.abs(np.asarray(got32, dtype=np.float64) - ref64)))


def selfcheck():
    """Prove the gates can fail. Pure numpy, no mlx.

    Failing-first: an identity check that cannot fail, or a comparator
    that cannot exceed its gate, cannot be trusted on the GPU.
    """
    rng = np.random.default_rng(SEED)
    x = rng.standard_normal((1, 2, 1, DIMS)).astype(np.float32)
    x64 = x.astype(np.float64)

    # pos 0: a one-position shift is invisible to tolerance but must
    # break bit-exact identity.
    shifted = rope_ref(x64, np.array([1]), traditional=False)
    identity_catches = not np.array_equal(
        np.asarray(shifted, dtype=np.float32), x)
    print(f"selfcheck: pos-0 identity catches a +1 index shift="
          f"{identity_catches}")
    if not identity_catches:
        print("FAIL: identity gate cannot fail")
        return 2

    # max_ctx: a +1 index shift at the tail is O(1) and must exceed the
    # computed floor gate.
    positions = np.arange(MAX_CTX - 4, MAX_CTX, dtype=np.float64)
    xt = rng.standard_normal((1, 2, 4, DIMS)).astype(np.float32)
    xt64 = xt.astype(np.float64)
    ref = rope_ref(xt64, positions, traditional=False)
    floor = max_abs_err(
        rope_ref(xt64, positions, traditional=False,
                 theta=kernel_theta(positions)),
        ref)
    gate = FLOOR_FACTOR * floor + TRIG_BAND_MARGIN
    wrong = rope_ref(xt64, positions + 1, traditional=False)
    err_wrong = max_abs_err(wrong, ref)
    detected = err_wrong > gate
    print(f"selfcheck: max_ctx floor={floor:.3e} gate={gate:.3e} "
          f"+1-index err={err_wrong:.3e} detected={detected}")
    if not detected:
        print("FAIL: max_ctx gate cannot catch an index shift")
        return 2

    print("PASS: harness gates can fail")
    return 0


def evald(mx, *xs):
    mx.eval(*xs)
    return xs


def run_gpu_arm(mx):
    """Run the three edge cases on the default device in both layouts."""
    import time

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    try:
        from mlx_provenance import native_provenance, provenance_line
        print(provenance_line(native_provenance()))
    except Exception as exc:
        print(f"provenance: unresolved ({exc})")

    rng = np.random.default_rng(SEED + 1)
    dev = str(mx.default_device())

    for traditional in (False, True):
        layout = "traditional" if traditional else "half-split"

        # Edge 1: position index 0 — the rotation is the identity.
        x0 = rng.standard_normal((1, 2, 1, DIMS)).astype(np.float32)
        got0 = np.asarray(evald(mx, mx.fast.rope(
            mx.array(x0), DIMS, traditional=traditional,
            base=BASE, scale=SCALE, offset=0))[0].tolist(),
            dtype=np.float32)
        identical = np.array_equal(got0, x0)
        print(f"rope pos-0 identity ({layout}, {dev}): "
              f"bit-exact={identical}")
        assert identical, (
            f"rope at position index 0 ({layout}): output is not the "
            f"identity — the kernel applies a nonzero phase or reads a "
            f"position other than offset+0 on {dev}")

        # Edge 2: position index 1 — one step per band, vs float64 ref.
        x1in = rng.standard_normal((1, 2, 1, DIMS)).astype(np.float32)
        ref1 = rope_ref(x1in.astype(np.float64), np.array([1]),
                        traditional=traditional)
        got1 = np.asarray(evald(mx, mx.fast.rope(
            mx.array(x1in), DIMS, traditional=traditional,
            base=BASE, scale=SCALE, offset=1))[0].tolist(),
            dtype=np.float32)
        e1 = max_abs_err(got1, ref1)
        print(f"rope pos-1 ({layout}, {dev}): max abs err {e1:.3e} "
              f"tol {TOL_POS1:.0e}")
        assert e1 <= TOL_POS1, (
            f"rope at position index 1 ({layout}): abs err {e1:.3e} "
            f"exceeds {TOL_POS1:.0e} on {dev}")

        # Edge 3: tail window whose last index is max_ctx - 1.
        positions = np.arange(MAX_CTX - 4, MAX_CTX, dtype=np.float64)
        xt = rng.standard_normal((1, 2, 4, DIMS)).astype(np.float32)
        xt64 = xt.astype(np.float64)
        ref = rope_ref(xt64, positions, traditional=traditional)
        floor = max_abs_err(
            rope_ref(xt64, positions, traditional=traditional,
                     theta=kernel_theta(positions)),
            ref)
        gate = FLOOR_FACTOR * floor + TRIG_BAND_MARGIN
        got = np.asarray(evald(mx, mx.fast.rope(
            mx.array(xt), DIMS, traditional=traditional,
            base=BASE, scale=SCALE, offset=MAX_CTX - 4))[0].tolist(),
            dtype=np.float32)
        e = max_abs_err(got, ref)
        print(f"rope max_ctx window idx {int(positions[0])}.."
              f"{int(positions[-1])} ({layout}, {dev}): "
              f"err {e:.3e} gate {gate:.3e} (floor {floor:.3e})")
        assert e <= gate, (
            f"rope at position indices {int(positions[0])}.."
            f"{int(positions[-1])} ({layout}): abs err {e:.3e} exceeds "
            f"{gate:.3e} (fp32-theta floor {floor:.3e} x{FLOOR_FACTOR} "
            f"+ {TRIG_BAND_MARGIN:.0e}) on {dev} — an index off-by-one "
            f"or wrap at the context end is O(1)")

    print(f"PASS rope position-index edges "
          f"({dev}, {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())})")


def _gpu_mx():
    try:
        import mlx.core as mx

        mx.set_default_device(mx.gpu)
        mx.eval(mx.sin(mx.array([0.1], dtype=mx.float32)))
        return mx
    except Exception as exc:
        return None, f"no usable GPU device: {exc}"


def test_selfcheck_gates_can_fail():
    assert selfcheck() == 0


def test_rope_position_index_edges():
    import pytest

    got = _gpu_mx()
    mx = got[0] if isinstance(got, tuple) else got
    if mx is None:
        pytest.skip(got[1])
    run_gpu_arm(mx)


if __name__ == "__main__":
    if "--selfcheck" in sys.argv:
        sys.exit(selfcheck())
    got = _gpu_mx()
    mx = got[0] if isinstance(got, tuple) else got
    if mx is None:
        print(f"SKIP: {got[1]}")
        sys.exit(0)
    run_gpu_arm(mx)
