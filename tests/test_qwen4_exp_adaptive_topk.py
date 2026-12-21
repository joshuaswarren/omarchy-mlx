# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Routing-entropy-gated adaptive top-k for qwen4_exp SparseMoeBlock.

``MLX_OMARCHY_MOE_ADAPTIVE_TOPK=1`` lets each token row drop from the
trained top-8 to top-6 or top-4 when the Shannon entropy of its full
softmax routing distribution falls under the ``*_T4``/``*_T6`` cutoffs
(nats). The feature is off by default: unset env keeps the stock path
bit-exact. Contract pinned here:

- Disabled (or malformed thresholds, or top_k != 8) never enters the
  adaptive branch: output is bit-identical to the stock path.
- All rows above the cutoffs (every row k=8) is bit-identical to stock.
- Rows under a cutoff match an independent top-k reference computed
  from the same router logits.
- The moe-combine patcher anchors still match the vendored file, so the
  fused expert-combine route keeps applying on top.
"""
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

import pytest

REPO = pathlib.Path(__file__).resolve().parent.parent
VENDOR_LAYERS = (
    REPO
    / "scripts"
    / "vendor"
    / "mlx_lm_qwen4_exp"
    / "models"
    / "qwen4_exp"
    / "layers.py"
)
PATCH_MOE = REPO / "scripts" / "patch-mlx-lm-qwen4-moe-combine.py"

ENV_FLAG = "MLX_OMARCHY_MOE_ADAPTIVE_TOPK"
ENV_T4 = "MLX_OMARCHY_MOE_ADAPTIVE_T4"
ENV_T6 = "MLX_OMARCHY_MOE_ADAPTIVE_T6"
_ADAPTIVE_ENVS = (ENV_FLAG, ENV_T4, ENV_T6)


def _clear_adaptive_env():
    for name in _ADAPTIVE_ENVS:
        os.environ.pop(name, None)


class AdaptiveTopKContract(unittest.TestCase):
    def test_vendored_block_keeps_the_stock_tail_for_the_moe_combine_patcher(self):
        text = VENDOR_LAYERS.read_text()
        self.assertIn(
            "out = (self.switch_mlp(x, idx) * w[..., None]).sum(axis=-2).astype(x.dtype)",
            text,
        )
        self.assertIn(
            "return out + mx.sigmoid(self.shared_expert_gate(x)) * self.shared_expert(x)",
            text,
        )

    def test_moe_combine_patcher_still_applies_on_the_adaptive_file(self):
        with tempfile.TemporaryDirectory() as td:
            venv = pathlib.Path(td)
            target = (
                venv
                / "lib"
                / "python3.12"
                / "site-packages"
                / "mlx_lm"
                / "models"
                / "qwen4_exp"
                / "layers.py"
            )
            target.parent.mkdir(parents=True)
            target.write_text(VENDOR_LAYERS.read_text())
            proc = subprocess.run(
                [sys.executable, str(PATCH_MOE), str(venv)],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("applied", proc.stdout)
            patched = target.read_text()
            self.assertIn("mx.fast.inkling_moe_combine(", patched)
            # The adaptive branch survives the patch and keeps its own
            # fused-combine fallback for the tiered expert calls.
            self.assertIn("_adaptive_call", patched)
            self.assertGreaterEqual(patched.count("inkling_moe_combine"), 2)

    def test_env_gate_is_off_by_default_in_source(self):
        text = VENDOR_LAYERS.read_text()
        self.assertIn(f'os.environ.get("{ENV_FLAG}") != "1"', text)
        self.assertIn(f'os.environ.get("{ENV_T4}", "1.0")', text)
        self.assertIn(f'os.environ.get("{ENV_T6}", "2.0")', text)
        # The trained top_k gate: the {4,6,8} tiers only exist for k=8.
        self.assertIn("self.top_k == 8", text)


# --- GPU behavior: needs a real mlx + the vendored qwen4_exp package ---

E = 64  # experts (256 in the shipped config; math is identical, test stays cheap)
K = 8
HID, MOE_HID, SEQ = 48, 96, 5


@pytest.fixture()
def gpu():
    """(SparseMoeBlock, mx, np) on a host that can actually run mlx."""
    layers_mod = pytest.importorskip("mlx_lm.models.qwen4_exp.layers")
    mx = pytest.importorskip("mlx.core")
    np = pytest.importorskip("numpy")
    return layers_mod.SparseMoeBlock, mx, np


@pytest.fixture(autouse=True)
def _env():
    _clear_adaptive_env()
    yield
    _clear_adaptive_env()


def _args(top_k=K):
    class _A:
        pass

    a = _A()
    a.hidden_size = HID
    a.num_experts = E
    a.num_experts_per_tok = top_k
    a.moe_intermediate_size = MOE_HID
    a.shared_expert_intermediate_size = MOE_HID // 2
    return a


def _block(SparseMoeBlock, mx, top_k=K):
    mx.random.seed(3)
    return SparseMoeBlock(_args(top_k))


def _combine(block, mx, x, logits, k):
    """Independent top-k reference: same selection + softmax-weighted
    expert sum + shared expert as the stock path, at width k."""
    idx = mx.argpartition(-logits, k - 1, axis=-1)[..., :k]
    idx = mx.stop_gradient(idx)
    w = mx.softmax(mx.take_along_axis(logits, idx, axis=-1), axis=-1)
    e = block.switch_mlp(x, idx)
    out = (e * w[..., None]).sum(axis=-2).astype(x.dtype)
    return out + mx.sigmoid(block.shared_expert_gate(x)) * block.shared_expert(x)


def test_disabled_is_bit_identical_to_stock(gpu):
    SparseMoeBlock, mx, np = gpu
    block = _block(SparseMoeBlock, mx)
    x = mx.random.normal((SEQ, HID))
    logits = block.gate(x.astype(mx.float32))
    y_off = block(x)
    y_ref = _combine(block, mx, x, logits, K)
    assert mx.array_equal(y_off, y_ref)


def test_all_rows_k8_is_bit_identical_to_stock(gpu):
    """Cutoffs below every attainable entropy force all rows to k=8; the
    tiered path must reproduce the stock output bit-for-bit."""
    SparseMoeBlock, mx, np = gpu
    os.environ[ENV_FLAG] = "1"
    os.environ[ENV_T4] = "-1.0"
    os.environ[ENV_T6] = "-1.0"
    block = _block(SparseMoeBlock, mx)
    x = mx.random.normal((SEQ, HID))
    logits = block.gate(x.astype(mx.float32))
    y_ad = block(x)
    y_ref = _combine(block, mx, x, logits, K)
    assert mx.array_equal(y_ad, y_ref)


def test_all_rows_k4_matches_top4_reference(gpu):
    """Huge cutoffs drop every row to k=4; each row must equal the
    independent top-4 softmax-weighted expert sum."""
    SparseMoeBlock, mx, np = gpu
    os.environ[ENV_FLAG] = "1"
    os.environ[ENV_T4] = "1e9"
    os.environ[ENV_T6] = "1e9"
    block = _block(SparseMoeBlock, mx)
    x = mx.random.normal((SEQ, HID))
    logits = block.gate(x.astype(mx.float32))
    y_ad = block(x)
    y_ref = _combine(block, mx, x, logits, 4)
    np.testing.assert_allclose(np.asarray(y_ad), np.asarray(y_ref), rtol=0, atol=0)


def test_mixed_tiers_route_by_entropy_and_match_per_tier_reference(gpu):
    """Craft logits landing rows in all three tiers; the k assignment
    must follow the router entropy and each row's output must match its
    tier's independent reference."""
    SparseMoeBlock, mx, np = gpu
    os.environ[ENV_FLAG] = "1"
    os.environ[ENV_T4] = "1.0"
    os.environ[ENV_T6] = "2.5"
    block = _block(SparseMoeBlock, mx)
    x = mx.random.normal((SEQ, HID))

    # Row 0 peaked (H ~ 0 -> k=4), row 1 flat (H = ln E -> k=8),
    # row 2 eight-way tie (H ~ ln 8 -> k=6); rows 3-4 random.
    logits = mx.random.normal((SEQ, E)) * 0.1
    logits = logits.tolist()
    logits[0] = [8.0] + [-8.0] * (E - 1)
    logits[1] = [0.0] * E
    logits[2] = [3.0] * 8 + [-3.0] * (E - 8)
    logits_mx = mx.array(logits, dtype=mx.float32)

    probs = mx.softmax(logits_mx, axis=-1)
    h = -(probs * mx.log(mx.maximum(probs, 1e-30))).sum(axis=-1)
    k_row = mx.where(h <= 1.0, 4, mx.where(h <= 2.5, 6, 8))
    ks = np.asarray(k_row.tolist())
    assert ks[0] == 4
    assert ks[1] == 8
    assert ks[2] == 6

    y_ad = block._adaptive_call(x, logits_mx, 1.0, 2.5)
    for k in (4, 6, 8):
        rows = [i for i in range(SEQ) if ks[i] == k]
        if not rows:
            continue
        ref = _combine(block, mx, x, logits_mx, k)
        for i in rows:
            np.testing.assert_allclose(
                np.asarray(y_ad[i]), np.asarray(ref[i]), rtol=1e-5, atol=1e-6
            )


def test_thresholds_env_parsing_edges(gpu):
    """Malformed thresholds disable the feature; inverted cutoffs clamp."""
    SparseMoeBlock, mx, np = gpu
    from mlx_lm.models.qwen4_exp.layers import _adaptive_topk_thresholds

    _clear_adaptive_env()
    assert _adaptive_topk_thresholds() is None
    os.environ[ENV_FLAG] = "1"
    assert _adaptive_topk_thresholds() == (1.0, 2.0)
    os.environ[ENV_T4] = "bogus"
    assert _adaptive_topk_thresholds() is None
    os.environ[ENV_T4] = "3.0"
    os.environ[ENV_T6] = "1.0"
    assert _adaptive_topk_thresholds() == (1.0, 3.0)
    os.environ[ENV_T4] = "nan"
    assert _adaptive_topk_thresholds() is None


def test_non8_topk_never_adapts(gpu):
    """A trained top_k other than 8 keeps the stock path even when the
    feature is enabled."""
    SparseMoeBlock, mx, np = gpu
    os.environ[ENV_FLAG] = "1"
    block = _block(SparseMoeBlock, mx, top_k=6)
    x = mx.random.normal((SEQ, HID))
    logits = block.gate(x.astype(mx.float32))
    y = block(x)
    ref = _combine(block, mx, x, logits, 6)
    assert mx.array_equal(y, ref)


if __name__ == "__main__":
    unittest.main()
