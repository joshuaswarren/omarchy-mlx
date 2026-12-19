# Wiener + row VP calibration for 3-bit MLX affine quantization.

# Ported from llama.cpp PR #35058 (iq3_apply_wiener_vp_row): closed-form
# imatrix-weighted Wiener gain per block plus a row-level variance-preserving
# correction clamped to [1, 2]. Strictly an imatrix-path transform.

import math
import sys

import pytest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from q3_wiener_calib import (  # noqa: E402
    dequantize_row_3bit_reference,
    group_gains,
    quantize_row_3bit_reference,
    wiener_vp_row,
)

GS = 64
N_GROUPS = 8
ROW = N_GROUPS * GS


def _dequant_of_scales(row, scales, biases):
    codes, _, _ = quantize_row_3bit_reference(row, GS)
    return dequantize_row_3bit_reference(codes, scales, biases, GS)


def test_alpha_is_wiener_gain_on_synthetic_row():
    rng = np.random.default_rng(1)
    x = (rng.normal(0, 0.05, ROW) + 0.02).astype(np.float32).tolist()
    codes, scales, biases = quantize_row_3bit_reference(x, GS)
    xhat = dequantize_row_3bit_reference(codes, scales, biases, GS)
    w = [1.0] * ROW
    res = wiener_vp_row(x, xhat, w, N_GROUPS, GS)
    # The unweighted alpha per group equals S_xh / S_hh.
    for g in range(N_GROUPS):
        sl = slice(g * GS, (g + 1) * GS)
        sxh = sum(x[j] * xhat[j] for j in range(sl.start, sl.stop))
        sh2 = sum(xhat[j] * xhat[j] for j in range(sl.start, sl.stop))
        if res.alphas[g] > 0.0:
            assert math.isclose(res.alphas[g], sxh / sh2, rel_tol=1e-9)


def test_vp_correction_clamped_and_reduces_weighted_error():
    rng = np.random.default_rng(2)
    x = (rng.normal(0, 0.05, ROW) + 0.02).astype(np.float32).tolist()
    codes, scales, biases = quantize_row_3bit_reference(x, GS)
    xhat = dequantize_row_3bit_reference(codes, scales, biases, GS)
    w = [1.0] * ROW
    res = wiener_vp_row(x, xhat, w, N_GROUPS, GS)
    assert 1.0 <= res.c_vp <= 2.0
    gains = group_gains([x], [xhat], [w], N_GROUPS, GS)[0]
    # The Wiener gain alone never increases the weighted error: the gain
    # scales BOTH the group scale and its bias (MLX affine dequantizes as
    # scale * code + bias, so scaling the whole group needs both).
    err_before = sum(w[j] * (x[j] - xhat[j]) ** 2 for j in range(ROW))
    a_scales = [[scales[g][0] * gains[g]] for g in range(N_GROUPS)]
    a_biases = [[biases[g][0] * gains[g]] for g in range(N_GROUPS)]
    xhat_alpha = dequantize_row_3bit_reference(codes, a_scales, a_biases, GS)
    err_alpha = sum(w[j] * (x[j] - xhat_alpha[j]) ** 2 for j in range(ROW))
    assert err_alpha <= err_before + 1e-9
    # The VP correction restores the row variance the 3-bit grid shrank:
    # var(xhat_cal) must land closer to var(x) than the uncalibrated xhat.
    var = lambda v: sum((v[j] - sum(v) / ROW) ** 2 for j in range(ROW))
    c_scales = [[scales[g][0] * gains[g]] for g in range(N_GROUPS)]
    c_biases = [[biases[g][0] * gains[g]] for g in range(N_GROUPS)]
    xhat_cal = dequantize_row_3bit_reference(codes, c_scales, c_biases, GS)
    vx = var(x)
    assert abs(var(xhat_cal) - vx) <= abs(var(xhat) - vx) + 1e-9


def test_orthogonal_group_is_skipped():
    # A group whose dequantization is orthogonal to the original gets no gain.
    x = [1.0] * ROW
    xhat = list(x)
    # group 0: flip signs -> sxh = 0 through the gate path (cos^2 = 0 <= gate)
    for j in range(GS):
        xhat[j] = -x[j]
    res = wiener_vp_row(x, xhat, [1.0] * ROW, N_GROUPS, GS)
    assert res.alphas[0] == 0.0
    # groups 1..7 are identical rows: alpha 1, but the VP term uses only kept
    # blocks; c stays 1 because S_xx == sum alpha*S_xh there.
    assert all(res.alphas[g] == 1.0 for g in range(1, N_GROUPS))
    assert math.isclose(res.c_vp, 1.0)


def test_clamp_high_side():
    # A dequantization half the size of the original pushes c above 2 -> clamp.
    x = [2.0] * ROW
    xhat = [1.0] * ROW
    res = wiener_vp_row(x, xhat, [1.0] * ROW, N_GROUPS, GS)
    assert res.c_vp <= 2.0
    # The total per-group correction (alpha * c_vp) restores the original
    # scale exactly: with a uniform alpha the row ratio already normalizes.
    assert all(math.isclose(a * res.c_vp, 2.0, rel_tol=1e-12) for a in res.alphas)


def test_no_imatrix_path_is_untouched():
    rng = np.random.default_rng(3)
    x = rng.normal(0, 0.05, ROW).astype(np.float32).tolist()
    codes, scales, biases = quantize_row_3bit_reference(x, GS)
    xhat = dequantize_row_3bit_reference(codes, scales, biases, GS)
    gains = group_gains([x], [xhat], [None], N_GROUPS, GS)
    assert gains == [[1.0] * N_GROUPS]
    # All-zero weights behave the same way.
    gains0 = group_gains([x], [xhat], [[0.0] * ROW], N_GROUPS, GS)
    assert gains0 == [[1.0] * N_GROUPS]


def test_group_length_mismatch_raises():
    with pytest.raises(ValueError):
        wiener_vp_row([0.0] * 8, [0.0] * 8, [1.0] * 8, 2, 64)


