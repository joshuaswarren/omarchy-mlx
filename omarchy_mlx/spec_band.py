# SPDX-License-Identifier: Apache-2.0
"""Speculative-decode verify band snapping (Workbook #179 cliff audit).

The 4-bit G64 QMM verify pass pads its row count to the next fast tile
(``qmm_pad_rows_for`` in ``overlay/mlx/backend/omarchy/device.h``: rows
9..255 pad to {16, 32, 64, 96, 128, 192, 256}; G16S default,
``MLX_OMARCHY_QMM_PAD_ROWS`` overrides) and the NAX verify window bands M in
[min_m, 32] to 16-row tiles (``MLX_OMARCHY_QMM_NAX_VERIFY`` on G17C /
RADV GFX1201 / RTX 5060 Ti, ``MLX_OMARCHY_QMM_NAX_BF16`` overrides). Rows
1..8 stay on the per-row batch-shared GEMV unless NAX claims them. Drafting
into the middle of a band pays the band's full verify cost for fewer
accepted tokens, so ``MLX_OMARCHY_SPEC_BAND`` snaps ``num_draft`` to an
efficient count:

* ``up``   -> smallest efficient ``num_draft`` >= the requested one, capped
  at ``cap`` (never lowers it);
* ``down`` -> largest efficient ``num_draft`` below the requested one
  (never raises it);
* unset or any other value -> identity.

Efficient verify rows are ``num_draft + 1``. ``MLX_OMARCHY_SPEC_BAND_ROWS``
("m,...") replaces the backend model with an explicit efficient verify-row
list, for shapes the auto model does not cover (bf16 ``matmul_pad_rows``,
non-G64 quants). Opt-in: enable after an ABBA receipt on the target part.
"""

import functools
import os

_FAST_ROWS = (16, 32, 64, 96, 128, 192, 256)
_NAX_PARTS = ("G17C", "RADV GFX1201", "RTX 5060 Ti")


@functools.lru_cache(maxsize=1)
def _device_name():
    try:
        import mlx.core as mx

        return str(mx.device_info(mx.gpu).get("device_name", ""))
    except Exception:
        return ""


def _nax_min_m():
    env = os.environ.get("MLX_OMARCHY_QMM_NAX_VERIFY", "")
    if env == "1":
        m = 5
    elif env.isdigit() and 2 <= int(env) <= 32:
        m = int(env)
    else:
        return 0
    dev = os.environ.get("MLX_OMARCHY_QMM_NAX_BF16", "")
    if dev:
        return m if dev != "0" else 0
    name = _device_name()
    return m if any(t in name for t in _NAX_PARTS) else 0


def _pad_rows():
    env = os.environ.get("MLX_OMARCHY_QMM_PAD_ROWS")
    if env:
        return env != "0"
    return "G16S" in _device_name()


def _model():
    override = os.environ.get("MLX_OMARCHY_SPEC_BAND_ROWS", "")
    if override.strip():
        try:
            return "rows", frozenset(
                int(x) for x in override.split(",") if x.strip()
            )
        except ValueError:
            return None
    pad, nax = _pad_rows(), _nax_min_m()
    if not pad and not nax:
        return None
    return "auto", pad, nax


def _efficient(draft, model):
    m = draft + 1
    if model[0] == "rows":
        return m in model[1]
    _, pad, nax = model
    if m <= 1:
        return True
    if nax and nax <= m <= 32:
        return m == 16 or m == 32
    if m <= 8:
        return True
    if pad and m <= 255:
        return m in _FAST_ROWS
    return True


def snap_num_draft(num_draft, cap):
    """Return ``num_draft`` snapped to an efficient verify-row count.

    ``cap`` is the largest available draft count. A model drafter can use
    its configured limit clipped to the remaining token budget; a lookup
    drafter uses the length of the proposal it already found. Identity unless
    ``MLX_OMARCHY_SPEC_BAND`` is ``up`` or ``down`` and a banded verify route
    is active.
    """
    mode = os.environ.get("MLX_OMARCHY_SPEC_BAND", "")
    if mode not in ("up", "down") or num_draft <= 0:
        return num_draft
    model = _model()
    if model is None:
        return num_draft
    d = int(num_draft)
    if _efficient(d, model):
        return d
    if mode == "down":
        for cand in range(d - 1, 0, -1):
            if _efficient(cand, model):
                return cand
        return d
    cap = max(1, int(cap))
    for cand in range(d + 1, cap + 1):
        if _efficient(cand, model):
            return cand
    return d
