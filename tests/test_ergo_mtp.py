"""DSpark MTP head + stream_generate shim tests on the tiny Ergo fixture."""

import importlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
FIXTURES = REPO / "tests" / "fixtures" / "ergo"
sys.path.insert(0, str(REPO / "serve"))
sys.path.insert(0, str(FIXTURES))

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")

import mlx_omarchy_ergo  # noqa: E402
import weights  # noqa: E402


def setUpModule():
    """Print which MLX binary the numbers below come from (AGENTS.md test rules)."""
    sys.path.insert(0, str(REPO / "scripts"))
    from mlx_provenance import native_provenance, provenance_line

    for kwargs in ({}, {"upstream_cpu": True}):
        try:
            print(provenance_line(native_provenance(**kwargs)), flush=True)
            return
        except Exception as exc:  # the macOS probe fails on Linux and the reverse
            error = exc
    print(f"provenance: unresolved ({error})", flush=True)


DSPARK_CFG = {
    "model_type": "qwen3",
    "hidden_size": 64,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "intermediate_size": 128,
    "rms_norm_eps": 1e-5,
    "rope_parameters": {"rope_theta": 10000.0},
    "block_size": 4,
    "markov_rank": 8,
    "markov_head_type": "vanilla",
    "target_layer_ids": [1, 4],
    "mask_token_id": 5,
    "vocab_size": 128,
    "sliding_window": 32,
    "attention_bias": False,
    "enable_confidence_head": True,
    "confidence_head_with_markov": True,
}


def _module():
    mlx_omarchy_ergo.register()
    return importlib.import_module(mlx_omarchy_ergo.MODEL_NAME)


def _dense_model():
    module = _module()
    model = module.Model(module.ModelArgs.from_dict(weights.CONFIG))
    dense, _, _ = weights.make_weights()
    model.load_weights(list(model.sanitize({k: mx.array(v) for k, v in dense.items()}).items()), strict=True)
    mx.eval(model.parameters())
    return model


def _dspark_state(cfg=DSPARK_CFG, seed=7):
    rng = np.random.RandomState(seed)
    h, hd, nh, nkv, mi = (
        cfg["hidden_size"],
        cfg["head_dim"],
        cfg["num_attention_heads"],
        cfg["num_key_value_heads"],
        cfg["intermediate_size"],
    )

    def normal(*shape, std=0.08):
        return (rng.standard_normal(shape) * std).astype(np.float32)

    def ones(*shape):
        return np.ones(shape, np.float32)

    state = {
        "fc.weight": normal(h, len(cfg["target_layer_ids"]) * h),
        "hidden_norm.weight": ones(h),
        "norm.weight": ones(h),
    }
    for n in range(cfg["num_hidden_layers"]):
        p = f"layers.{n}."
        state.update(
            {
                p + "input_layernorm.weight": ones(h),
                p + "post_attention_layernorm.weight": ones(h),
                p + "self_attn.q_proj.weight": normal(nh * hd, h),
                p + "self_attn.k_proj.weight": normal(nkv * hd, h),
                p + "self_attn.v_proj.weight": normal(nkv * hd, h),
                p + "self_attn.o_proj.weight": normal(h, nh * hd),
                p + "self_attn.q_norm.weight": ones(hd),
                p + "self_attn.k_norm.weight": ones(hd),
                p + "mlp.gate_proj.weight": normal(mi, h),
                p + "mlp.up_proj.weight": normal(mi, h),
                p + "mlp.down_proj.weight": normal(h, mi),
            }
        )
    r = cfg["markov_rank"]
    state["markov_head.markov_w1.weight"] = normal(cfg["vocab_size"], r)
    state["markov_head.markov_w2.weight"] = normal(cfg["vocab_size"], r)
    state["confidence_head.proj.weight"] = normal(1, h + r)
    state["confidence_head.proj.bias"] = np.zeros(1, np.float32)
    return state


def _stage(tmpdir, cfg=DSPARK_CFG):
    ckpt = Path(tmpdir)
    (ckpt / "config.json").write_text(json.dumps(weights.CONFIG))
    head_dir = ckpt / "mtp"
    head_dir.mkdir()
    (head_dir / "config.json").write_text(json.dumps(cfg))
    mx.save_safetensors(
        str(head_dir / "model.safetensors"), {k: mx.array(v) for k, v in _dspark_state(cfg).items()}
    )
    return ckpt


class DSparkAttachTests(unittest.TestCase):
    def test_load_mtp_attaches_head_and_shim(self):
        model = _dense_model()
        with tempfile.TemporaryDirectory() as td:
            draft = model.load_mtp(_stage(td))
        self.assertIsNotNone(draft)
        self.assertIs(model.mtp_draft, draft)
        self.assertIsNotNone(model.mtp)
        self.assertTrue(draft.is_dspark_mtp)
        self.assertTrue(draft.supports_pipeline)
        self.assertEqual(draft.num_draft_tokens, DSPARK_CFG["block_size"])
        inner = model.model
        self.assertIsNotNone(inner._mtp_capture)
        self.assertEqual(list(inner._mtp_tap_ids), DSPARK_CFG["target_layer_ids"])

    def test_capture_packs_taps_and_out(self):
        model = _dense_model()
        with tempfile.TemporaryDirectory() as td:
            model.load_mtp(_stage(td))
        ids = mx.array([[3, 4, 5, 6, 7]])
        cache = model.make_cache()
        logits = model(ids, cache=cache)
        mx.eval(logits)
        capture = model.model._mtp_capture
        self.assertEqual(len(capture), 1)
        packed = capture[0]
        L = ids.shape[1]
        self.assertEqual(packed.shape, (L, len(DSPARK_CFG["target_layer_ids"]) + 1, 64))
        # Both tap layers are owned locally in a single-rank run.
        self.assertGreater(float(mx.abs(packed[:, 0]).sum()), 0)
        self.assertGreater(float(mx.abs(packed[:, 1]).sum()), 0)
        # The last slot is the normed hidden feeding lm_head — logits must match the real forward.
        from_out = model.lm_head(packed[L - 1, -1])
        np.testing.assert_allclose(
            np.array(mx.argmax(from_out)), np.array(mx.argmax(logits[0, L - 1])), atol=0
        )


class DSparkShimTests(unittest.TestCase):
    def _model_with_draft(self, td):
        model = _dense_model()
        draft = model.load_mtp(_stage(td))
        return model, draft

    def test_shim_serves_peaked_proposals(self):
        with tempfile.TemporaryDirectory() as td:
            model, draft = self._model_with_draft(td)
            ids = mx.array([[3, 4, 5, 6]])
            draft.make_cache()  # per-request reset (stock path calls this first)
            model(ids, cache=model.make_cache())
            mx.eval(model.model._mtp_capture)
            logits = draft(ids[:, -1:])
            mx.eval(logits)
            self.assertEqual(logits.shape, (1, 1, DSPARK_CFG["vocab_size"]))
            served = int(mx.argmax(logits[0, 0]))
            self.assertIn(served, draft._served)
            # One block of block_size proposals is queued for this round.
            self.assertEqual(len(draft._served) + len(draft._pending), DSPARK_CFG["block_size"])

    def test_shim_verify_round_advances_ctx(self):
        with tempfile.TemporaryDirectory() as td:
            model, draft = self._model_with_draft(td)
            prompt = mx.array([[3, 4, 5, 6]])
            draft.make_cache()
            model(prompt, cache=model.make_cache())
            draft(prompt[:, -1:])  # drain prefill taps, first block drafted
            ctx_after_prefill = draft._pos
            self.assertEqual(ctx_after_prefill, prompt.shape[1])
            # Simulate the stock verify: model forwards [anchor | proposals].
            proposals = list(draft._served) + list(draft._pending)
            verify = mx.concatenate([prompt[:, -1:], mx.array(proposals, mx.int32)[None]], axis=1)
            model(verify, cache=model.make_cache())
            mx.eval(model.model._mtp_capture)
            while draft._pending:  # the rest of this round's draft calls
                draft(verify[:, -1:])
            draft(verify[:, -1:])  # next round's first call: triggers sync of the verify entry
            # keep >= 1 (the anchor row always commits).
            self.assertGreaterEqual(draft._pos, ctx_after_prefill + 1)

    def test_draft_prefill_calls_are_inert(self):
        with tempfile.TemporaryDirectory() as td:
            model, draft = self._model_with_draft(td)
            draft.make_cache()
            logits = draft(mx.array([[3, 4]]))  # target has not forwarded yet
            mx.eval(logits)
            self.assertEqual(draft._pos, 0)
            # No context yet: the served block is the anchor (harmless —
            # an anchor that matches is a genuinely correct proposal).
            self.assertEqual(list(draft._pending), [4] * (draft.args.block_size - 1))

    def test_speculative_generate_step_end_to_end(self):
        from mlx_lm.generate import speculative_generate_step
        from mlx_lm.sample_utils import greedy_sampler

        with tempfile.TemporaryDirectory() as td:
            model, draft = self._model_with_draft(td)
            prompt = mx.array([3, 4, 5, 6, 7])
            emitted, from_draft = [], []
            for tok, _logprobs, drafted in speculative_generate_step(
                prompt,
                model=model,
                draft_model=draft,
                num_draft_tokens=draft.num_draft_tokens,
                max_tokens=8,
                sampler=greedy_sampler,
                prefill_step_size=4,
            ):
                emitted.append(int(tok))
                from_draft.append(bool(drafted))
            self.assertGreater(len(emitted), 0)
            for t in emitted:
                self.assertGreaterEqual(t, 0)
                self.assertLess(t, DSPARK_CFG["vocab_size"])
            # Context ring really advanced during the run.
            self.assertGreater(draft._pos, prompt.size - 1)

    def test_reset_clears_state(self):
        with tempfile.TemporaryDirectory() as td:
            model, draft = self._model_with_draft(td)
            draft.make_cache()
            model(mx.array([[3, 4, 5]]), cache=model.make_cache())
            draft(mx.array([[5]]))
            self.assertTrue(draft._pending or draft._served)
            draft.make_cache()
            self.assertFalse(draft._pending)
            self.assertEqual(draft._pos, 0)
            for layer in model.mtp.layers:
                self.assertIsNone(layer.self_attn._ck)


if __name__ == "__main__":
    unittest.main()
