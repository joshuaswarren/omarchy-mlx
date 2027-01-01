# SPDX-License-Identifier: Apache-2.0
"""Verify band snapping for speculative decode (Workbook #179).

The QMM verify pass pads rows 9..255 to the next fast tile and the NAX
verify window bands M in [min_m, 32] to 16-row tiles, so a num_draft that
lands mid-band pays the band's full cost for fewer accepted tokens.
MLX_OMARCHY_SPEC_BAND=up|down snaps the count to an efficient one; the
tests pin the band edges, the cap, and the opt-in gates.
"""

import pytest

from omarchy_mlx import spec_band


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    orig = spec_band._device_name
    for var in (
        "MLX_OMARCHY_SPEC_BAND",
        "MLX_OMARCHY_SPEC_BAND_ROWS",
        "MLX_OMARCHY_QMM_PAD_ROWS",
        "MLX_OMARCHY_QMM_NAX_VERIFY",
        "MLX_OMARCHY_QMM_NAX_BF16",
    ):
        monkeypatch.delenv(var, raising=False)
    orig.cache_clear()
    yield
    fn = spec_band._device_name
    if hasattr(fn, "cache_clear"):
        fn.cache_clear()
    orig.cache_clear()


def _pad_on(monkeypatch):
    monkeypatch.setenv("MLX_OMARCHY_QMM_PAD_ROWS", "1")


def test_identity_when_unset_or_invalid(monkeypatch):
    assert spec_band.snap_num_draft(8, 15) == 8
    for bad in ("", "1", "down ", "UP", "0"):
        monkeypatch.setenv("MLX_OMARCHY_SPEC_BAND", bad)
        assert spec_band.snap_num_draft(8, 15) == 8
        monkeypatch.delenv("MLX_OMARCHY_SPEC_BAND")


def test_identity_without_a_banded_route(monkeypatch):
    monkeypatch.setenv("MLX_OMARCHY_SPEC_BAND", "up")
    monkeypatch.setenv("MLX_OMARCHY_QMM_PAD_ROWS", "0")
    assert spec_band.snap_num_draft(8, 15) == 8
    assert spec_band.snap_num_draft(20, 63) == 20


def test_identity_for_zero_drafts(monkeypatch):
    _pad_on(monkeypatch)
    monkeypatch.setenv("MLX_OMARCHY_SPEC_BAND", "up")
    assert spec_band.snap_num_draft(0, 15) == 0


def test_pad_model_up_fills_the_band(monkeypatch):
    _pad_on(monkeypatch)
    monkeypatch.setenv("MLX_OMARCHY_SPEC_BAND", "up")
    # m = num_draft + 1; rows 9..15 pad to the 16 tile, 17..31 to 32.
    assert spec_band.snap_num_draft(8, 15) == 15    # m 9 -> 16
    assert spec_band.snap_num_draft(9, 15) == 15    # m 10 -> 16
    assert spec_band.snap_num_draft(16, 31) == 31   # m 17 -> 32
    assert spec_band.snap_num_draft(20, 63) == 31   # m 21 -> 32 band top
    assert spec_band.snap_num_draft(32, 63) == 63   # m 33 -> 64
    assert spec_band.snap_num_draft(100, 255) == 127  # m 101 -> 128
    assert spec_band.snap_num_draft(200, 255) == 255  # m 201 -> 256


def test_pad_model_up_respects_cap(monkeypatch):
    _pad_on(monkeypatch)
    monkeypatch.setenv("MLX_OMARCHY_SPEC_BAND", "up")
    assert spec_band.snap_num_draft(8, 12) == 8     # 15 drafts exceed cap
    assert spec_band.snap_num_draft(8, 15) == 15
    assert spec_band.snap_num_draft(20, 30) == 20   # 63 drafts exceed cap


def test_repeated_verify_round_does_not_rescan_a_band(monkeypatch):
    _pad_on(monkeypatch)
    monkeypatch.setenv("MLX_OMARCHY_SPEC_BAND", "up")
    checked = []
    efficient = spec_band._efficient

    def count(draft, model):
        checked.append(draft)
        return efficient(draft, model)

    monkeypatch.setattr(spec_band, "_efficient", count)
    assert spec_band.snap_num_draft(201, 255) == 255
    assert 255 in checked
    checked.clear()
    assert spec_band.snap_num_draft(201, 255) == 255
    assert checked == [201]
    assert spec_band.snap_num_draft(201, 254) == 201
    monkeypatch.setenv("MLX_OMARCHY_SPEC_BAND_ROWS", "203,256")
    assert spec_band.snap_num_draft(201, 255) == 202
    monkeypatch.setenv("MLX_OMARCHY_SPEC_BAND", "down")
    assert spec_band.snap_num_draft(203, 255) == 202


def test_pad_model_down_drops_to_band_bottom(monkeypatch):
    _pad_on(monkeypatch)
    monkeypatch.setenv("MLX_OMARCHY_SPEC_BAND", "down")
    assert spec_band.snap_num_draft(8, 15) == 7     # m 9 -> m 8 GEMV
    assert spec_band.snap_num_draft(20, 63) == 15   # m 21 -> m 16
    assert spec_band.snap_num_draft(16, 31) == 15   # m 17 -> m 16
    assert spec_band.snap_num_draft(100, 200) == 95  # m 101 -> m 96


def test_efficient_counts_are_kept(monkeypatch):
    _pad_on(monkeypatch)
    monkeypatch.setenv("MLX_OMARCHY_SPEC_BAND", "up")
    for d in (1, 3, 7, 15, 31, 63, 95, 127, 191, 255):
        assert spec_band.snap_num_draft(d, 300) == d, d
    monkeypatch.setenv("MLX_OMARCHY_SPEC_BAND", "down")
    for d in (1, 3, 7, 15, 31, 63, 95, 127, 191, 255):
        assert spec_band.snap_num_draft(d, 300) == d, d


def test_rows_above_255_have_no_pad_band(monkeypatch):
    _pad_on(monkeypatch)
    monkeypatch.setenv("MLX_OMARCHY_SPEC_BAND", "up")
    assert spec_band.snap_num_draft(255, 300) == 255  # m 256 is a fast row
    assert spec_band.snap_num_draft(256, 300) == 256  # m 257 unpadded


def test_nax_only_model(monkeypatch):
    monkeypatch.setenv("MLX_OMARCHY_SPEC_BAND", "up")
    monkeypatch.setenv("MLX_OMARCHY_QMM_PAD_ROWS", "0")
    monkeypatch.setenv("MLX_OMARCHY_QMM_NAX_VERIFY", "1")
    monkeypatch.setenv("MLX_OMARCHY_QMM_NAX_BF16", "1")
    # NAX claims M in [5, 32]: 5..15 -> one 16 tile, 17..31 -> two.
    assert spec_band.snap_num_draft(4, 15) == 15    # m 5 -> 16
    assert spec_band.snap_num_draft(8, 15) == 15    # m 9 -> 16
    assert spec_band.snap_num_draft(16, 31) == 31   # m 17 -> 32
    assert spec_band.snap_num_draft(3, 15) == 3     # m 4 stays GEMV
    assert spec_band.snap_num_draft(31, 40) == 31   # m 32 is a tile edge
    assert spec_band.snap_num_draft(32, 40) == 32   # m 33 unpadded, no pad rows


def test_nax_explicit_min_m(monkeypatch):
    monkeypatch.setenv("MLX_OMARCHY_SPEC_BAND", "up")
    monkeypatch.setenv("MLX_OMARCHY_QMM_PAD_ROWS", "0")
    monkeypatch.setenv("MLX_OMARCHY_QMM_NAX_VERIFY", "12")
    monkeypatch.setenv("MLX_OMARCHY_QMM_NAX_BF16", "1")
    # M < 12 is not NAX: m 5..8 stay on the GEMV, m 9..11 run unpadded.
    assert spec_band.snap_num_draft(8, 15) == 8
    # m=12 is inside [12,32] and is no tile edge -> dead; next edge m=16.
    assert spec_band.snap_num_draft(11, 15) == 15


def test_nax_requires_a_capable_part(monkeypatch):
    monkeypatch.setenv("MLX_OMARCHY_SPEC_BAND", "up")
    monkeypatch.setenv("MLX_OMARCHY_QMM_PAD_ROWS", "0")
    monkeypatch.setenv("MLX_OMARCHY_QMM_NAX_VERIFY", "1")
    monkeypatch.setattr(spec_band, "_device_name", lambda: "llvmpipe")
    assert spec_band.snap_num_draft(8, 15) == 8


def test_g16s_device_default_pad(monkeypatch):
    monkeypatch.setenv("MLX_OMARCHY_SPEC_BAND", "up")
    monkeypatch.setattr(spec_band, "_device_name", lambda: "Apple G16S GPU")
    assert spec_band.snap_num_draft(8, 15) == 15


def test_g16c_device_default_no_pad(monkeypatch):
    monkeypatch.setenv("MLX_OMARCHY_SPEC_BAND", "up")
    monkeypatch.setattr(spec_band, "_device_name", lambda: "Apple G16C GPU")
    assert spec_band.snap_num_draft(8, 15) == 8


def test_explicit_rows_override(monkeypatch):
    monkeypatch.setenv("MLX_OMARCHY_SPEC_BAND", "up")
    monkeypatch.setenv("MLX_OMARCHY_SPEC_BAND_ROWS", "8,16,32")
    assert spec_band.snap_num_draft(3, 31) == 7    # m 4 unlisted -> m 8
    assert spec_band.snap_num_draft(8, 31) == 15   # m 9 dead -> m 16
    assert spec_band.snap_num_draft(15, 31) == 15  # m 16 efficient
    assert spec_band.snap_num_draft(16, 31) == 31  # m 17 dead -> m 32
    assert spec_band.snap_num_draft(31, 40) == 31  # m 32 efficient
    assert spec_band.snap_num_draft(32, 40) == 32  # m 33 not listed -> dead,
    # no efficient count above within cap -> stays (up never lowers)


def test_explicit_rows_invalid_is_identity(monkeypatch):
    monkeypatch.setenv("MLX_OMARCHY_SPEC_BAND", "up")
    monkeypatch.setenv("MLX_OMARCHY_SPEC_BAND_ROWS", "abc,,")
    assert spec_band.snap_num_draft(8, 15) == 8


def test_patch_and_mtp_wire_the_snap():
    """The opt-in hook must stay wired in both verify loops."""
    import pathlib

    repo = pathlib.Path(__file__).resolve().parent.parent
    patch = (repo / "patches" / "mlx-lm-speculative-verify.patch").read_text()
    assert "from omarchy_mlx.spec_band import snap_num_draft" in patch
    assert "_spec_band_snap(" in patch
    assert "if _spec_band_snap is not None and not lookup:" in patch
    mtp = (repo / "serve" / "mlx_omarchy_ergo" / "mtp.py").read_text()
    assert "from omarchy_mlx.spec_band import snap_num_draft" in mtp
    assert "_spec_band_snap(" in mtp
