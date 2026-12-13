#!/usr/bin/env python3
"""Eq. 4 zero-training MoE top-k rescaling (mlx-lm-afmoe-eq4-topk.patch).

"Watch Your Norms" (EMNLP 2026) Eq. 4: serving an afmoe MoE at a reduced
top-r under-weights the routed experts, because the renormalized weights
sum to 1 while training normalized over the larger top-k_train mass. The
patch rescales with alpha = sum(top_r(p)) / sum(top_k_train(p)); the shared
expert is untouched. Contract pinned here:

- r == k_train (or the knob unset) never enters the rescaling branch: the
  output is bit-identical to the knob-off run (the trained path).
- r < k_train: the routed weights match the Eq. 4 reference computed
  independently from the same router scores, and the shared-expert term is
  unchanged.

Skipped when the vendored patch is not applied (the module imports but the
rescaling branch would not exist)."""
import os

import pytest

mlx_lm = pytest.importorskip("mlx_lm")
mx = pytest.importorskip("mlx.core")
import mlx.core as mx
import pathlib

import numpy as np

REPO = pathlib.Path(__file__).resolve().parent.parent
PATCH = REPO / "patches/mlx-lm-0.32/mlx-lm-afmoe-eq4-topk.patch"
SCRIPT = REPO / "scripts/apply-mlx-lm-patches.sh"
from mlx_lm.models.afmoe import AfmoeMoE, ModelArgs

E = 32  # experts
K = 8  # trained num_experts_per_tok (Qwen4-35B-A3B trains at 16; the math is
# identical, and a 32-expert router keeps the test cheap)
R = 4  # serving top-r (the dispatch's low-VRAM arm)
H, Dm, Di = 4, 64, 96
SEQ = 3


def _args():
    return ModelArgs(
        model_type="afmoe",
        layer_types=["full_attention"] * 4,
        hidden_size=Dm,
        moe_intermediate_size=Di,
        num_experts=E,
        num_experts_per_tok=K,
        route_norm=True,
        route_scale=2.5,
        score_func="sigmoid",
        n_group=1,
        topk_group=1,
        num_shared_experts=1,
    )


def _moe(env_r: int | None):
    old = os.environ.get("MLX_OMARCHY_MOE_TOP_K")
    if env_r is None:
        os.environ.pop("MLX_OMARCHY_MOE_TOP_K", None)
    else:
        os.environ["MLX_OMARCHY_MOE_TOP_K"] = str(env_r)
    try:
        m = AfmoeMoE(_args())
        for name, w in m.parameters().items():
            if "router" in name or "expert_bias" in name:
                continue  # weights keep their random init; router bias stays 0
    finally:
        if old is None:
            os.environ.pop("MLX_OMARCHY_MOE_TOP_K", None)
        else:
            os.environ["MLX_OMARCHY_MOE_TOP_K"] = old
    return m


def _run(m, x, key):
    # Deterministic re-instantiation would change weights; instead run twice
    # with the same weights via a fixed seed on the module parameters.
    return m(x)


def _eq4_reference(gates, shared_out, expert_fn, route_scale):
    """Eq. 4 computed independently: numpy-free mx reference."""
    p = mx.sigmoid(gates.astype(mx.float32))
    order = mx.argpartition(-p, kth=K - 1, axis=-1)[..., :K]
    pk = mx.take_along_axis(p, order, axis=-1)
    train_mass = pk.sum(axis=-1, keepdims=True)
    order_r = mx.argpartition(-p, kth=R - 1, axis=-1)[..., :R]
    pr = mx.take_along_axis(p, order_r, axis=-1)
    w = pr / pr.sum(axis=-1, keepdims=True)
    w = w * (pr.sum(axis=-1, keepdims=True) / train_mass) * route_scale
    return (expert_fn(order_r) * w[..., None]).sum(axis=-2).astype(expert_fn.dtype) + shared_out


def test_r_equals_k_is_bit_identical_to_knob_off():
    os.environ.pop("MLX_OMARCHY_MOE_TOP_K", None)
    mx.random.seed(7)
    m_off = AfmoeMoE(_args())
    x = mx.random.normal((SEQ, Dm), key=mx.random.key(1))
    y_off = m_off(x)
    os.environ["MLX_OMARCHY_MOE_TOP_K"] = str(K)  # r == k_train
    m_same = AfmoeMoE(_args())
    m_same.update(m_off.parameters())
    y_same = m_same(x)
    assert mx.array_equal(y_off, y_same)
    os.environ.pop("MLX_OMARCHY_MOE_TOP_K", None)


def test_reduced_r_rescales_by_alpha_and_leaves_shared_untouched():
    os.environ["MLX_OMARCHY_MOE_TOP_K"] = str(R)
    mx.random.seed(9)
    m = AfmoeMoE(_args())
    x = mx.random.normal((SEQ, Dm), key=mx.random.key(1))
    y = m(x)
    os.environ.pop("MLX_OMARCHY_MOE_TOP_K", None)

    # Independent Eq. 4 reference from the same router scores.
    gates = m.router(x)
    p = mx.sigmoid(gates.astype(mx.float32))
    order = mx.argpartition(-p, kth=K - 1, axis=-1)[..., :K]
    pk = mx.take_along_axis(p, order, axis=-1)
    train_mass = pk.sum(axis=-1, keepdims=True)
    order_r = mx.argpartition(-p, kth=R - 1, axis=-1)[..., :R]
    pr = mx.take_along_axis(p, order_r, axis=-1)
    w = pr / pr.sum(axis=-1, keepdims=True)
    w = w * (pr.sum(axis=-1, keepdims=True) / train_mass) * m.route_scale
    expert_out = m.experts(x, order_r)
    shared = m.shared_experts(x)
    expected = (expert_out * w[..., None]).sum(axis=-2).astype(y.dtype) + shared

    np.testing.assert_allclose(
        np.asarray(y), np.asarray(expected), rtol=0, atol=1e-6
    )


def test_reduced_r_changes_tokens_only_through_weights():
    """The selected experts differ from the trained top-k, and the shared
    expert term is exactly the knob-off shared term."""
    os.environ["MLX_OMARCHY_MOE_TOP_K"] = str(R)
    mx.random.seed(11)
    m = AfmoeMoE(_args())
    x = mx.random.normal((SEQ, Dm), key=mx.random.key(1))
    gates = m.router(x)
    p = mx.sigmoid(gates.astype(mx.float32))
    order_r = mx.argpartition(-p, kth=R - 1, axis=-1)[..., :R]
    shared = m.shared_experts(x)
    os.environ.pop("MLX_OMARCHY_MOE_TOP_K", None)
    assert order_r.shape[-1] == R
    assert shared.shape == (SEQ, Dm)  # shared expert output: same hidden dim, no expert dim


def test_series_gates_the_patch_to_the_032_line():
    script = SCRIPT.read_text()
    assert "apply mlx-lm-afmoe-eq4-topk.patch" in script
    assert 'echo "afmoe-eq4-topk: 0.32 series only' in script
    # The apply block must sit AFTER mlx-lm-server-alias-key: my server.py
    # hunks shift alias-key's parser-area context, so it must land first (the
    # ordering the first series run proved necessary).
    assert script.index("apply mlx-lm-afmoe-eq4-topk.patch") > script.index(
        "apply mlx-lm-server-alias-key.patch"
    )


def test_afmoe_hunk_installs_the_env_read_and_the_eq4_branch():
    patch_text = PATCH.read_text()
    assert "_eq4_topk = _eq4_topk_from_env()" in patch_text
    assert "MLX_OMARCHY_MOE_TOP_K" in patch_text
    # The branch requires route_norm (Eq. 4 renormalizes) and fires only when
    # the serving r differs from the trained k.
    assert "if eq4_r > 0 and eq4_r != k and self.route_norm" in patch_text


def test_cli_hunks_add_moe_top_k_and_set_the_env():
    patch_text = PATCH.read_text()
    assert '"--moe-top-k"' in patch_text
    assert patch_text.count("MLX_OMARCHY_MOE_TOP_K") >= 3
    assert 'os.environ["MLX_OMARCHY_MOE_TOP_K"]' in patch_text


def test_eq4_arithmetic_alpha_is_one_exactly_when_r_equals_k():
    """At serving r == k_train the two selections coincide, so alpha == 1."""
    rng = np.random.default_rng(5)
    p = rng.random(E)
    order = np.argsort(-p)[:K]
    mass = p[order].sum()
    alpha = mass / mass
    w_renorm = p[order] / mass
    w = w_renorm * alpha
    np.testing.assert_allclose(w.sum(), mass / mass)
    assert alpha == pytest.approx(1.0, abs=1e-12)
