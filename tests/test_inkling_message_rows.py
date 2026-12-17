# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""The message-rows patch reads the same four rows with fewer graph nodes.

A decode token's messages array is (..., 4, D). Each row read was a Slice and a
Squeeze node (messages[..., i, :]); the patch builds one flat view of the array and
reads each row as one AsStrided over it. The rows must equal the slices bit for bit,
a multi-token array must keep the slice, and the env switch must restore it.

The behavior tests run on CPU mlx against an installed mlx_lm that carries the patch;
without that they skip, and the series-equality test still runs.
"""

import importlib.util
import io
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NAME = "mlx-lm-inkling2-message-rows.patch"
DIMS = 24


def test_message_rows_patch_is_the_same_in_both_series():
    one = (ROOT / "patches" / NAME).read_text(encoding="utf-8")
    two = (ROOT / "patches" / "mlx-lm-0.32" / NAME).read_text(encoding="utf-8")
    assert one == two


def test_message_rows_patch_applies_after_parameter_views_in_the_script():
    script = (ROOT / "scripts" / "apply-mlx-lm-patches.sh").read_text(encoding="utf-8")
    series = script.split("SERIES_PATCHES=(", 1)[1].split("\n)", 1)[0].split()
    assert series[-2:] == ["mlx-lm-inkling2-parameter-views.patch", NAME]
    assert script.index("apply mlx-lm-inkling2-parameter-views.patch") < script.index(f"apply {NAME}")


@pytest.fixture(scope="module")
def layers():
    mx = pytest.importorskip("mlx.core")
    try:
        mx.eval(mx.zeros(1, stream=mx.cpu))
    except Exception as error:  # noqa: BLE001
        pytest.skip(f"no usable CPU mlx: {error}")
    spec = importlib.util.find_spec("mlx_lm")
    if spec is None or not spec.submodule_search_locations:
        pytest.skip("mlx_lm is not installed")
    path = Path(next(iter(spec.submodule_search_locations))) / "models/inkling2/layers.py"
    if not path.is_file() or "_message_row" not in path.read_text():
        pytest.skip("the installed mlx_lm does not carry the message-rows patch")
    module_spec = importlib.util.spec_from_file_location("inkling_layers_rows", path)
    assert module_spec is not None and module_spec.loader is not None
    module = importlib.util.module_from_spec(module_spec)
    sys.modules["inkling_layers_rows"] = module
    module_spec.loader.exec_module(module)
    return module


def _nodes(mx, *outputs):
    buf = io.StringIO()
    mx.export_to_dot(buf, *outputs)
    return sum(1 for line in buf.getvalue().splitlines() if "[label =" in line)


def _messages(mx, shape):
    mx.random.seed(3)
    out = mx.random.normal(shape).astype(mx.float32)
    mx.eval(out)
    return out


@pytest.mark.parametrize("shape", [(1, 1, 4, DIMS), (1, 4, DIMS), (4, DIMS)])
def test_rows_equal_the_slices_and_cost_three_fewer_nodes(layers, shape):
    import mlx.core as mx

    messages = mx.zeros(shape, mx.float32) + _messages(mx, shape)
    rows = [layers._message_row(messages, i) for i in range(4)]
    slices = [messages[..., i, :] for i in range(4)]
    assert [r.shape for r in rows] == [s.shape for s in slices]
    assert _nodes(mx, *slices) - _nodes(mx, *rows) == 3
    mx.eval(rows, slices)
    for row, ref in zip(rows, slices):
        assert mx.array_equal(row, ref).item()


def test_a_new_messages_array_gets_its_own_flat_view(layers):
    import mlx.core as mx

    first = _messages(mx, (1, 1, 4, DIMS))
    second = first + 1.0
    mx.eval(second)
    got = [layers._message_row(first, 2), layers._message_row(second, 2)]
    mx.eval(got)
    assert mx.array_equal(got[0], first[..., 2, :]).item()
    assert mx.array_equal(got[1], second[..., 2, :]).item()


def test_multi_token_messages_keep_the_slice(layers):
    import mlx.core as mx

    messages = _messages(mx, (1, 3, 4, DIMS))
    row = layers._message_row(messages, 1)
    assert _nodes(mx, row) == _nodes(mx, messages[..., 1, :])
    mx.eval(row)
    assert mx.array_equal(row, messages[..., 1, :]).item()


def test_the_env_switch_restores_the_slice(layers, monkeypatch):
    import mlx.core as mx

    monkeypatch.setenv("MLX_OMARCHY_INKLING_MESSAGE_ROWS", "0")
    messages = _messages(mx, (1, 1, 4, DIMS))
    row = layers._message_row(messages, 0)
    assert _nodes(mx, row) == _nodes(mx, messages[..., 0, :])
