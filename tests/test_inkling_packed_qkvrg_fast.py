# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""The packed-qkvrg fast path answers from one identity check and still repacks on change.

Attention._ensure_packed_qkvrg runs for every layer on every decode token. Once the six
projections are packed their parameter arrays do not change, so the method returns the
cached pack after comparing the identities of those arrays. It must return the same
pack objects while nothing changes, repack when a parameter array is replaced, give up
when a projection is no longer a quantized linear, and return nothing in training.

The behavior tests run on CPU mlx against an installed mlx_lm that carries the patch;
without that they skip, and the series-equality test still runs.
"""

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NAME = "mlx-lm-inkling2-packed-qkvrg-fast.patch"


def test_packed_qkvrg_fast_patch_is_the_same_in_both_series():
    one = (ROOT / "patches" / NAME).read_text(encoding="utf-8")
    two = (ROOT / "patches" / "mlx-lm-0.32" / NAME).read_text(encoding="utf-8")
    assert one == two


def test_packed_qkvrg_fast_patch_is_registered_last_in_the_script():
    script = (ROOT / "scripts" / "apply-mlx-lm-patches.sh").read_text(encoding="utf-8")
    series = script.split("SERIES_PATCHES=(", 1)[1].split("\n)", 1)[0].split()
    assert series[-1] == NAME
    assert script.count(f"apply {NAME}") == 1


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
    if not path.is_file() or "_packed_qkvrg_cached" not in path.read_text():
        pytest.skip("the installed mlx_lm does not carry the packed-qkvrg fast-path patch")
    module_spec = importlib.util.spec_from_file_location("inkling_layers_packed", path)
    assert module_spec is not None and module_spec.loader is not None
    module = importlib.util.module_from_spec(module_spec)
    sys.modules["inkling_layers_packed"] = module
    module_spec.loader.exec_module(module)
    return module


def _holder(layers):
    import mlx.core as mx
    from mlx import nn

    class Holder(nn.Module):
        _ensure_packed_qkvrg = layers.Attention._ensure_packed_qkvrg

        def __init__(self):
            super().__init__()
            quantized = lambda out: nn.QuantizedLinear(64, out, bias=False, group_size=64, bits=4)
            self.q_proj, self.r_proj, self.gate_proj = quantized(64), quantized(32), quantized(16)
            self.sink_proj, self.k_proj, self.v_proj = quantized(8), quantized(32), quantized(32)
            mx.eval(self.parameters())

    holder = Holder()
    holder.eval()
    return holder


def test_unchanged_projections_return_the_same_pack(layers):
    holder = _holder(layers)
    first = holder._ensure_packed_qkvrg()
    assert first[0] is not None and first[1] is not None
    again = holder._ensure_packed_qkvrg()
    assert again[0] is first[0] and again[1] is first[1]


def test_the_pack_holds_the_projections_in_order(layers):
    import mlx.core as mx

    holder = _holder(layers)
    (w, *_, offs), (qw, *_, qoffs) = holder._ensure_packed_qkvrg()
    names = ("q_proj", "r_proj", "gate_proj", "sink_proj", "k_proj", "v_proj")
    for i, name in enumerate(names):
        assert mx.array_equal(w[offs[i] : offs[i + 1]], getattr(holder, name).weight).item()
    assert qoffs == offs[:5] and qw.shape[0] == offs[4]


def test_a_replaced_parameter_repacks(layers):
    import mlx.core as mx

    holder = _holder(layers)
    first = holder._ensure_packed_qkvrg()
    holder.k_proj.weight = holder.k_proj.weight + 0
    mx.eval(holder.k_proj.weight)
    second = holder._ensure_packed_qkvrg()
    assert second[0] is not first[0]
    assert second[0] is holder._ensure_packed_qkvrg()[0]


def test_a_projection_that_is_no_longer_quantized_gives_up(layers):
    from mlx import nn

    holder = _holder(layers)
    assert holder._ensure_packed_qkvrg()[0] is not None
    setattr(holder, "v_proj", nn.Linear(64, 32, bias=False))
    assert holder._ensure_packed_qkvrg() == (None, None)


def test_training_never_packs(layers):
    holder = _holder(layers)
    holder.train()
    assert holder._ensure_packed_qkvrg() == (None, None)
