#!/usr/bin/env python3
"""4-dim (block-stacked) coverage for the mlx-lm-inkling2-conv-4dim patch.

In the inkling2 attention-residual-block loop, DecoderLayer sees
block_states stacked as [num_blocks, B, L, D], so every conv helper and
conv module must treat only the last two axes as (sequence, channels).
Before the patch the helpers assumed rank 3: _conv_state built rank-3
gather indices (take_along_axis requires indices.ndim == arr.ndim),
DynamicShortConvolution unpacked ``B, L, C = hidden_states.shape``, and
the fast-path guards read shape[1] - which is B, not L, on a 4-dim input
and can misroute into 3-D-only fused kernels.

Skipped when the vendored patch is not applied (the module imports but the
3-dim-only code would fail these cases)."""
import math

import pytest

mlx_lm = pytest.importorskip("mlx_lm")
mx = pytest.importorskip("mlx.core")
import mlx.core as mx
from mlx_lm.models.inkling2 import layers

NB, B, L, C, K, H = 2, 3, 7, 8, 4, 2
N = K - 1


def _mk(seed, shape):
    return mx.random.normal(shape, key=mx.random.key(seed))


def test_conv_input_4dim_state_and_none():
    hidden = _mk(0, (NB, B, L, C))
    state = _mk(1, (NB, B, N, C))
    window = layers._conv_input(hidden, state, None, K)
    assert window.shape == (NB, B, N + L, C)
    assert mx.array_equal(window[:, :, :N], state)
    assert mx.array_equal(window[:, :, N:], hidden)
    # conv_state=None zero-pads across every leading dim.
    window0 = layers._conv_input(hidden, None, None, K)
    assert window0.shape == (NB, B, N + L, C)
    assert mx.array_equal(window0[:, :, :N], mx.zeros((NB, B, N, C)))


def test_conv_state_4dim_tail():
    window = _mk(2, (NB, B, N + L, C))
    state = layers._conv_state(window, None, N)
    assert state.shape == (NB, B, N, C)
    assert mx.array_equal(state, window[:, :, -N:])


def test_conv_state_4dim_lengths_2d_and_flat():
    window = _mk(3, (NB, B, N + L, C))
    Lu = N + L
    lengths = mx.array([[5, 6, 7], [4, 9, 3]])
    state = layers._conv_state(window, lengths, N)
    assert state.shape == (NB, B, N, C)
    for i in range(NB):
        for j in range(B):
            end = max(0, min(int(lengths[i, j].item()), Lu - N))
            want = window[i, j, end : end + N]
            got = state[i, j]
            assert mx.allclose(got, want), (i, j, end)
    # A flat (NB*B,) lengths must reshape to the leading dims identically.
    flat = layers._conv_state(window, lengths.reshape(-1), N)
    assert mx.allclose(flat, state)


def test_conv_state_3dim_regression():
    window = _mk(4, (B, N + L, C))
    lengths = mx.array([6, 9, 3])
    state = layers._conv_state(window, lengths, N)
    assert state.shape == (B, N, C)
    for j in range(B):
        end = max(0, min(int(lengths[j].item()), N + L - N))
        assert mx.allclose(state[j], window[j, end : end + N])


def test_short_conv_4dim_matches_per_block_3dim():
    conv = layers.ShortConvolution(C, K)
    hidden = _mk(5, (NB, B, L, C))
    state = _mk(6, (NB, B, N, C))
    out4, win4 = conv(hidden, state, None)
    assert out4.shape == (NB, B, L, C)
    assert win4.shape == (NB, B, N + L, C)
    for i in range(NB):
        out3, win3 = conv(hidden[i], state[i], None)
        assert mx.allclose(out4[i], out3, atol=1e-5)
        assert mx.array_equal(win4[i], win3)


def test_short_conv_4dim_no_fastpath_misroute():
    # B == K-1 makes a 4-dim conv_state's shape[1] look like the state
    # axis; without the ndim guard this would take the 3-D fused kernel.
    conv = layers.ShortConvolution(C, K)
    hidden = _mk(7, (NB, K - 1, L, C))
    state = _mk(8, (NB, K - 1, N, C))
    out, window = conv(hidden, state, None)
    assert out.shape == (NB, K - 1, L, C)
    assert window.shape == (NB, K - 1, N + L, C)


def test_dynamic_short_conv_4dim_matches_per_block_3dim():
    conv = layers.DynamicShortConvolution(C, C, H, K)
    hidden = _mk(9, (NB, B, L, C))
    dyn = _mk(10, (NB, B, L, C))
    state = _mk(11, (NB, B, N, C))
    out4, win4 = conv(hidden, dyn, state, None)
    assert out4.shape == (NB, B, L, C)
    assert win4.shape == (NB, B, N + L, C)
    for i in range(NB):
        out3, win3 = conv(hidden[i], dyn[i], state[i], None)
        assert mx.allclose(out4[i], out3, atol=1e-5)
        assert mx.array_equal(win4[i], win3)
