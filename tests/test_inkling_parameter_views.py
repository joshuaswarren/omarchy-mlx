# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""The parameter-views patch keeps BlockAttentionResidual, MessageInput and Experts bit-equal.

Every decode token rebuilt a reshape of the depth-attention query and a slice plus
squeeze of the message query, graph nodes on parameters that never change. The patch
keeps each view until its parameter is replaced. The output must not move, the second
call's graph must be smaller, a replaced parameter must invalidate the view, training
must keep the live op, and the cache must stay out of the parameter tree. The same
patch drops the StopGradient that Experts put on the routed indices and the fast
router put on its output outside training, where it is the identity and costs a graph
node per MoE visit; training keeps it.

The behavior tests run on CPU mlx against an installed mlx_lm that carries the patch;
the original module is rebuilt by reverse-applying the patch to a copy of it. Without
that setup they skip, and the series-equality test still runs.
"""

import importlib.util
import io
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NAME = "mlx-lm-inkling2-parameter-views.patch"
LAYERS = "mlx_lm/models/inkling2/layers.py"


def test_parameter_views_patch_is_the_same_in_both_series():
    one = (ROOT / "patches" / NAME).read_text(encoding="utf-8")
    two = (ROOT / "patches" / "mlx-lm-0.32" / NAME).read_text(encoding="utf-8")
    assert one == two


def test_parameter_views_patch_is_applied_last_in_the_script():
    script = (ROOT / "scripts" / "apply-mlx-lm-patches.sh").read_text(encoding="utf-8")
    series = script.split("SERIES_PATCHES=(", 1)[1].split("\n)", 1)[0].split()
    # parameter-views stays last among the structural patches. Two successors
    # are permitted: looptopk, whose hunks anchor on its output, and the
    # expert-banks patch, which touches only switch_layers.py and utils.py.
    assert series[-3:] == [NAME, "mlx-lm-inkling2-looptopk.patch", "mlx-lm-moe-expert-banks.patch"]
    assert script.count(f"apply {NAME}") == 1
    touched = {
        line.split()[1] for series_dir in ("patches", "patches/mlx-lm-0.32")
        for line in (ROOT / series_dir / "mlx-lm-moe-expert-banks.patch").read_text(encoding="utf-8").splitlines()
        if line.startswith("+++ b/")
    }
    assert touched == {"b/mlx_lm/models/switch_layers.py", "b/mlx_lm/utils.py"}


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def layers():
    mx = pytest.importorskip("mlx.core")
    try:
        mx.eval(mx.zeros(1, stream=mx.cpu))
    except Exception as error:  # pragma: no cover
        pytest.skip(f"no usable CPU mlx: {error}")
    spec = importlib.util.find_spec("mlx_lm")
    if spec is None or not spec.submodule_search_locations:
        pytest.skip("mlx_lm is not installed")
    installed = Path(next(iter(spec.submodule_search_locations))) / "models/inkling2/layers.py"
    if not installed.is_file() or "_parameter_view" not in installed.read_text():
        pytest.skip("the installed mlx_lm does not carry the parameter-views patch")
    work = Path(tempfile.mkdtemp(prefix="inkling-views-"))
    try:
        target = work / LAYERS
        target.parent.mkdir(parents=True)
        shutil.copy(installed, target)
        subprocess.run(
            ["patch", "-R", "-p1", "-i", str(ROOT / "patches" / NAME)],
            cwd=work,
            check=True,
            capture_output=True,
        )
        original = _load("inkling_layers_original", target)
        patched = _load("inkling_layers_patched", installed)
        yield original, patched
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _nodes(mx, *outputs):
    buf = io.StringIO()
    mx.export_to_dot(buf, *outputs)
    return sum(1 for line in buf.getvalue().splitlines() if "[label =" in line)


def _pair(layers, name, *args):
    import mlx.core as mx

    original, patched = layers
    one, two = getattr(original, name)(*args), getattr(patched, name)(*args)
    mx.random.seed(0)
    query = mx.random.normal(one.query.shape).astype(mx.float32)
    one.query = query
    two.query = query
    one.eval()
    two.eval()
    return one, two


def _compare(mx, call_one, call_two):
    first = [call_one(), call_two()]
    mx.eval(first)
    assert mx.array_equal(first[0], first[1]).item()
    second = [call_one(), call_two()]
    before, after = _nodes(mx, second[0]), _nodes(mx, second[1])
    mx.eval(second)
    assert mx.array_equal(second[0], second[1]).item()
    return before, after


DIMS = 32


def _inputs(mx):
    mx.random.seed(1)
    block = mx.random.normal((3, 1, 1, DIMS)).astype(mx.float32)
    partial = mx.random.normal((1, 1, DIMS)).astype(mx.float32)
    mx.eval(block, partial)
    return block, partial


@pytest.mark.parametrize("queries", [1, 4])
def test_block_attention_residual_view_is_bit_equal_and_one_node_smaller(layers, queries):
    import mlx.core as mx

    one, two = _pair(layers, "BlockAttentionResidual", DIMS, queries)
    block, partial = _inputs(mx)
    before, after = _compare(mx, lambda: one(block, partial), lambda: two(block, partial))
    assert before - after == 1


@pytest.mark.parametrize("index", [0, 3, 5])
def test_message_input_view_is_bit_equal_and_two_nodes_smaller(layers, index):
    import mlx.core as mx

    one, two = _pair(layers, "MessageInput", DIMS, 6)
    bank = _inputs(mx)
    before, after = _compare(mx, lambda: one(bank, index), lambda: two(bank, index))
    assert before - after == 2


def test_a_replaced_parameter_drops_the_cached_view(layers):
    import mlx.core as mx

    original, patched = layers
    block, partial = _inputs(mx)
    live = patched.BlockAttentionResidual(DIMS, 1)
    live.eval()
    live.query = mx.ones((DIMS,), mx.float32)
    mx.eval(live(block, partial))
    live.query = mx.full((DIMS,), 2.0, mx.float32)
    reference = original.BlockAttentionResidual(DIMS, 1)
    reference.eval()
    reference.query = mx.full((DIMS,), 2.0, mx.float32)
    assert mx.array_equal(live(block, partial), reference(block, partial)).item()


def _expert_args():
    from types import SimpleNamespace

    return SimpleNamespace(
        hidden_size=DIMS,
        intermediate_size=16,
        n_routed_experts=8,
        mlp_gate_softcap=8.0,
        mlp_up_softcap=8.0,
    )


def _dot(mx, *outputs):
    buf = io.StringIO()
    mx.export_to_dot(buf, *outputs)
    return buf.getvalue()


def test_experts_drop_the_identity_stop_gradient_outside_training(layers):
    import mlx.core as mx

    original, patched = layers
    reference, serving = original.Experts(_expert_args()), patched.Experts(_expert_args())
    serving.update(reference.parameters())
    reference.eval()
    serving.eval()
    mx.random.seed(2)
    x = mx.random.normal((1, 1, DIMS)).astype(mx.float32)
    indices = mx.array([[[3, 0, 7, 5]]], dtype=mx.uint32)
    mx.eval(x, indices, reference.parameters())
    want, got = reference(x, indices), serving(x, indices)
    assert "StopGradient" in _dot(mx, want)
    assert "StopGradient" not in _dot(mx, got)
    mx.eval(want, got)
    assert mx.array_equal(want, got).item()
    serving.train()
    assert "StopGradient" in _dot(mx, serving(x, indices))


def test_training_keeps_the_live_op_and_the_cache_stays_out_of_the_parameters(layers):
    import mlx.core as mx
    from mlx.utils import tree_flatten

    _, patched = layers
    block, partial = _inputs(mx)
    training = patched.BlockAttentionResidual(DIMS, 1)
    training.train()
    training(block, partial)
    assert "_parameter_views" not in training.__dict__
    serving = patched.BlockAttentionResidual(DIMS, 1)
    serving.eval()
    mx.eval(serving(block, partial))
    assert [key for key, _ in tree_flatten(serving.parameters())] == ["query"]
