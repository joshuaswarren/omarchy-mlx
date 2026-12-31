"""DSpark MTP head + stream_generate shim tests on the tiny Ergo fixture."""

import importlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
FIXTURES = REPO / "tests" / "fixtures" / "ergo"
sys.path.insert(0, str(REPO / "serve"))
sys.path.insert(0, str(FIXTURES))

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")

from mlx_lm.sample_utils import make_sampler  # noqa: E402

import mlx_omarchy_ergo  # noqa: E402
from mlx_omarchy_ergo.draft_shortlist import DraftShortlist  # noqa: E402
import weights  # noqa: E402

import mlx.nn as nn  # noqa: E402

greedy_sampler = make_sampler(temp=0.0)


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


def _stage(tmpdir, cfg=DSPARK_CFG, state_cfg=None):
    ckpt = Path(tmpdir)
    (ckpt / "config.json").write_text(json.dumps(weights.CONFIG))
    head_dir = ckpt / "mtp"
    head_dir.mkdir()
    (head_dir / "config.json").write_text(json.dumps(cfg))
    mx.save_safetensors(
        str(head_dir / "model.safetensors"),
        {k: mx.array(v) for k, v in _dspark_state(state_cfg or cfg).items()},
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

    def test_block_size_is_pinned_to_verify_budget(self):
        # Workbook #186: Apple Silicon DFlash-2 defaults pin block_size to
        # the 8-row verify budget even when the checkpoint ships 16.
        model = _dense_model()
        with tempfile.TemporaryDirectory() as td:
            draft = model.load_mtp(_stage(td, dict(DSPARK_CFG, block_size=16)))
        self.assertEqual(draft.args.block_size, 8)
        self.assertEqual(draft.num_draft_tokens, 8)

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

    def test_serve_token_ids_matches_peaked_serves(self):
        """``serve_token_ids`` must emit the identical ids the peaked-logits
        ``__call__`` argmaxes to, and advance the same queue state — the
        speculative loop only consumes the ids."""
        with tempfile.TemporaryDirectory() as td, tempfile.TemporaryDirectory() as td2:
            model_a, peaked = self._model_with_draft(td)
            model_b, served = self._model_with_draft(td2)
            prompt = mx.array([[3, 4, 5, 6]])
            for d in (peaked, served):
                d.make_cache()
            for m in (model_a, model_b):
                m(prompt, cache=m.make_cache())
            mx.eval(model_a.model._mtp_capture, model_b.model._mtp_capture)
            peaked(prompt[:, -1:])
            served(prompt[:, -1:])
            num_draft = peaked.args.block_size - 1
            via_call = []
            for _ in range(num_draft):
                logits = peaked(mx.array([[peaked._served[-1]]], mx.int32))
                via_call.append(int(mx.argmax(logits[0, 0])))
            via_serve = served.serve_token_ids(
                mx.array([served._served[-1]], mx.uint32), num_draft
            )
            self.assertEqual(via_serve.tolist(), via_call)
            self.assertEqual(served._served, peaked._served)
            self.assertEqual(list(served._pending), list(peaked._pending))

    def test_direct_proposal_burst_refills_from_last_id_and_discards_stale_tail(self):
        with tempfile.TemporaryDirectory() as td:
            model, draft = self._model_with_draft(td)
            model.model._mtp_capture.clear()
            draft._served = [7]
            draft._pending.extend([11, draft.args.vocab_size])
            anchors = []

            def refill(tokens):
                anchors.append(int(tokens.reshape(-1)[-1]))
                model.model._mtp_capture.clear()
                draft._served.clear()
                draft._pending.extend([19, 23, 29])

            with patch.object(draft, "_sync", side_effect=refill):
                self.assertEqual(draft.serve_token_ids(mx.array([7]), 0).tolist(), [])
                self.assertEqual(draft.serve_token_ids(mx.array([7]), 4).tolist(), [11, 0, 19, 23])
                self.assertEqual(anchors, [0])
                self.assertEqual(draft._served, [19, 23])
                self.assertEqual(list(draft._pending), [29])

                # A new target capture invalidates the tail even when the
                # anchor happens to match the previous continuation token.
                model.model._mtp_capture.append(mx.zeros((1,)))
                self.assertEqual(draft.serve_token_ids(mx.array([23]), 1).tolist(), [19])
                self.assertEqual(anchors, [0, 23])
                self.assertEqual(list(draft._pending), [23, 29])

    def test_serve_token_id_advances_like_call(self):
        """``serve_token_id`` (the prefill-side serve) runs the same queue
        bookkeeping as ``__call__`` for the same chunk sequence, without
        building the peaked array."""
        with tempfile.TemporaryDirectory() as td, tempfile.TemporaryDirectory() as td2:
            model_a, peaked = self._model_with_draft(td)
            model_b, served = self._model_with_draft(td2)
            peaked.make_cache()
            served.make_cache()
            for m in (model_a, model_b):
                m(mx.array([[3, 4, 5, 6]]), cache=m.make_cache())
            chunks = [mx.array([3, 4]), mx.array([5, 6]), mx.array([6])]
            for chunk in chunks:
                mx.eval(peaked(chunk))
                served.serve_token_id(chunk)
            self.assertEqual(served._served, peaked._served)
            self.assertEqual(list(served._pending), list(peaked._pending))
            self.assertEqual(served._pos, peaked._pos)

    def test_capped_vocab_keeps_served_ids_in_range(self):
        """A head whose ``vocab_size`` caps the draft vocab proposes only
        ids < cap — ``draft()`` trims the lm_head rows instead of padding
        the markov bias out to full width."""
        cap = dict(DSPARK_CFG, vocab_size=DSPARK_CFG["vocab_size"] // 2)
        with tempfile.TemporaryDirectory() as td:
            model = _dense_model()
            draft = model.load_mtp(_stage(td, cap))
            self.assertEqual(draft.args.vocab_size, cap["vocab_size"])
            draft.make_cache()
            model(mx.array([[3, 4, 5, 6]]), cache=model.make_cache())
            draft(mx.array([[6]]))
            ids = draft.serve_token_ids(
                mx.array([6], mx.uint32), draft.args.block_size
            ).tolist()
            self.assertTrue(ids)
            for t in ids:
                self.assertGreaterEqual(t, 0)
                self.assertLess(t, cap["vocab_size"])
            # The peaked contract still works under the cap, at capped width.
            logits = draft(mx.array([[draft._served[-1]]], mx.int32))
            self.assertEqual(logits.shape, (1, 1, cap["vocab_size"]))
            self.assertLess(int(mx.argmax(logits[0, 0])), cap["vocab_size"])

    def test_anchor_above_cap_serves_peaked_argmax(self):
        """w71: with a capped draft vocab, an anchor at or above the cap
        marks no 30.0 entry in the peaked row, whose argmax is 0 — the
        ids path must serve that same 0, not the raw anchor id."""
        cap = dict(DSPARK_CFG, vocab_size=DSPARK_CFG["vocab_size"] // 2)
        anchor = cap["vocab_size"] + 10  # valid target id, >= cap
        self.assertLess(anchor, weights.CONFIG["vocab_size"])
        with tempfile.TemporaryDirectory() as td, tempfile.TemporaryDirectory() as td2:
            model_a = _dense_model()
            peaked = model_a.load_mtp(_stage(td, cap))
            model_b = _dense_model()
            served = model_b.load_mtp(_stage(td2, cap))
            for d in (peaked, served):
                d.make_cache()
            # No target forward yet: _pos == 0, so the queued block is
            # all anchor pads — the case that diverged before _peaked_id.
            prompt = mx.array([[anchor]])
            peaked(prompt)
            served.serve_token_id(mx.array([anchor], mx.uint32))
            num_draft = peaked.args.block_size - 1
            via_call = []
            for _ in range(num_draft):
                logits = peaked(mx.array([[peaked._served[-1]]], mx.int32))
                via_call.append(int(mx.argmax(logits[0, 0])))
            via_serve = served.serve_token_ids(
                mx.array([served._served[-1]], mx.uint32), num_draft
            )
            self.assertEqual(via_serve.tolist(), via_call)
            self.assertTrue(via_serve.tolist())
            for t in via_serve.tolist():
                self.assertEqual(t, 0)
            self.assertEqual(served._served, peaked._served)
            self.assertEqual(list(served._pending), list(peaked._pending))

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
                # The real loop feeds the popped token back in; mirror it.
                draft(mx.array([[draft._served[-1]]], mx.int32))
            draft(verify[:, -1:])  # next round's first call: triggers sync of the verify entry
            # keep >= 1 (the anchor row always commits).
            self.assertGreaterEqual(draft._pos, ctx_after_prefill + 1)

    def test_shim_discards_leftovers_at_round_boundary(self):
        """num_draft < block_size (adaptive EMA) leaves _pending populated
        when the verify round finishes; the next round must discard those
        leftovers and consume the new capture instead of serving stale
        proposals."""
        with tempfile.TemporaryDirectory() as td:
            model, draft = self._model_with_draft(td)
            prompt = mx.array([[3, 4, 5, 6]])
            draft.make_cache()
            model(prompt, cache=model.make_cache())
            draft(prompt[:, -1:])  # prefill sync -> full block queued
            block_size = draft.args.block_size
            num_draft = 2
            for _ in range(num_draft):  # draft calls of this round
                mx.eval(draft(mx.array([[draft._served[-1]]], mx.int32)))
            leftovers = list(draft._pending)
            self.assertEqual(len(leftovers), block_size - (num_draft + 1))
            # Verify round: target forwards [anchor | proposals], capture lands.
            proposals = draft._served[: num_draft + 1]
            verify = mx.concatenate(
                [prompt[:, -1:], mx.array(proposals, mx.int32)[None]], axis=1
            )
            model(verify, cache=model.make_cache())
            mx.eval(model.model._mtp_capture)
            pos_before = draft._pos
            # The fed-back token is the last served proposal, so the anchor
            # continuity check alone does NOT fire — the new capture must.
            mx.eval(draft(mx.array([[draft._served[-1]]], mx.int32)))
            # A fresh full block was queued (minus the token just served),
            # not the stale leftovers (which would leave block_size -
            # num_draft - 2 remaining).
            self.assertEqual(len(draft._pending), block_size - 1)
            # The verify taps were observed: ctx advanced past the anchor row.
            self.assertGreaterEqual(draft._pos, pos_before + 1)
            self.assertFalse(model.model._mtp_capture)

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
                self.assertEqual(layer.self_attn._offset, 0)

    def test_step_grown_kv_matches_concat_reference(self):
        from mlx_omarchy_ergo.mtp import DSparkArgs, DSparkAttention

        args = DSparkArgs.from_dict(DSPARK_CFG)
        attn = DSparkAttention(args)
        attn.kv_step = 8
        mx.eval(attn.parameters())
        rng = np.random.RandomState(11)
        ck_ref, cv_ref = None, None
        pos = 0
        for rows in (5, 3, 4, 3):
            ctx = mx.array(rng.standard_normal((rows, args.hidden_size)).astype(np.float32))
            x = mx.array(rng.standard_normal((1, args.block_size, args.hidden_size)).astype(np.float32))
            rk = attn.k_norm(attn.k_proj(ctx).reshape(rows, attn.n_kv, attn.head_dim)).transpose(1, 0, 2)[None]
            rv = attn.v_proj(ctx).reshape(rows, attn.n_kv, attn.head_dim).transpose(1, 0, 2)[None]
            rk = attn.rope(rk.astype(mx.float32), offset=pos).astype(rv.dtype)
            ck_ref = rk if ck_ref is None else mx.concatenate([ck_ref, rk], axis=2)
            cv_ref = rv if cv_ref is None else mx.concatenate([cv_ref, rv], axis=2)

            attn.observe(ctx, pos)
            pos += rows
            got = attn.block(x, pos)

            B = x.shape[1]
            q = attn.q_norm(attn.q_proj(x).reshape(1, B, attn.n_heads, attn.head_dim)).transpose(0, 2, 1, 3)
            bk = attn.k_norm(attn.k_proj(x).reshape(1, B, attn.n_kv, attn.head_dim)).transpose(0, 2, 1, 3)
            bv = attn.v_proj(x).reshape(1, B, attn.n_kv, attn.head_dim).transpose(0, 2, 1, 3)
            q = attn.rope(q.astype(mx.float32), offset=pos).astype(x.dtype)
            bk = attn.rope(bk.astype(mx.float32), offset=pos).astype(x.dtype)
            o = mx.fast.scaled_dot_product_attention(
                q, mx.concatenate([ck_ref, bk], axis=2), mx.concatenate([cv_ref, bv], axis=2), scale=attn.scale
            )
            want = attn.o_proj(o.transpose(0, 2, 1, 3).reshape(1, B, -1))
            mx.eval(got, want)
            np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


class DSparkRingTests(unittest.TestCase):
    """Multi-rank lockstep pieces, simulated single-process by faking
    ``pipeline_rank``/``_world`` and spying on ``mx.distributed``/``mx.eval``."""

    def _model_with_draft(self, td):
        model = _dense_model()
        draft = model.load_mtp(_stage(td))
        return model, draft

    def _follower_draft(self, td):
        model = _dense_model()
        inner = model.model
        inner.pipeline_rank = 1
        inner.pipeline_size = 2
        draft = model.load_mtp(_stage(td))
        self.assertIsNone(draft.head)
        return model, draft

    def test_follower_omitted_vocab_uses_target_config(self):
        # wB1: a follower's embed_tokens is _NoEmbed (no weight/slices), so the
        # vocab_size fallback must come from the target checkpoint's config.
        with tempfile.TemporaryDirectory() as td:
            no_vocab = {k: v for k, v in DSPARK_CFG.items() if k != "vocab_size"}
            model = _dense_model()
            inner = model.model
            inner.pipeline_rank = 1
            inner.pipeline_size = 2
            inner.embed_tokens = _module()._NoEmbed(inner.args.hidden_size)
            draft = model.load_mtp(_stage(td, no_vocab, DSPARK_CFG))
            self.assertIsNone(draft.head)
            self.assertEqual(draft.args.vocab_size, weights.CONFIG["vocab_size"])

    def test_follower_broadcasts_zero_block(self):
        # Kilo CRITICAL: a follower that pads with its anchor poisons the
        # all_sum — the contribution must be literal zeros.
        with tempfile.TemporaryDirectory() as td:
            _, draft = self._follower_draft(td)
            draft.make_cache()
            seen = []
            orig = mx.distributed.all_sum
            mx.distributed.all_sum = lambda x, **k: (seen.append(x.tolist()), x)[1]
            try:
                logits = draft(mx.array([[9]]))
                mx.eval(logits)
            finally:
                mx.distributed.all_sum = orig
            self.assertEqual(len(seen), 1)
            self.assertEqual(seen[0], [0] * draft.args.block_size)

    def test_leader_broadcasts_real_block(self):
        with tempfile.TemporaryDirectory() as td:
            model = _dense_model()
            draft = model.load_mtp(_stage(td))
            draft._world = 2  # fake a ring; rank stays 0 so no ring ops run
            draft.make_cache()
            model(mx.array([[3, 4, 5, 6]]), cache=model.make_cache())
            mx.eval(model.model._mtp_capture)
            seen = []
            orig = mx.distributed.all_sum
            mx.distributed.all_sum = lambda x, **k: (seen.append(x.tolist()), x)[1]
            try:
                logits = draft(mx.array([[6]]))
                mx.eval(logits)
            finally:
                mx.distributed.all_sum = orig
            self.assertEqual(len(seen), 1)
            # The broadcast block is exactly what the shim queued/served.
            self.assertEqual(
                seen[0], draft._served + list(draft._pending)
            )

    def test_follower_evals_drained_packs(self):
        # Codex P1: the tap all_sum inside each captured pack is a lazy op;
        # a follower that never evaluates it would leave rank 0 hanging.
        with tempfile.TemporaryDirectory() as td:
            model, draft = self._follower_draft(td)
            draft.make_cache()
            sentinel = mx.array([[1.0]]) + mx.array([[2.0]])
            model.model._mtp_capture.append(sentinel)
            evals = []
            orig_eval = mx.eval
            orig_sum = mx.distributed.all_sum
            mx.eval = lambda *a: (evals.append(a), orig_eval(*a))[1]
            mx.distributed.all_sum = lambda x, **k: x
            try:
                logits = draft(mx.array([[9]]))
                orig_eval(logits)
            finally:
                mx.eval = orig_eval
                mx.distributed.all_sum = orig_sum
            self.assertTrue(any(a and a[0] is sentinel for a in evals))

    def test_stale_block_discarded_on_new_anchor(self):
        # Codex P2: leftovers from an old anchor must not be served into the
        # next round — the first call whose token isn't the served
        # continuation drops them.
        with tempfile.TemporaryDirectory() as td:
            model, draft = self._model_with_draft(td)
            draft.make_cache()
            draft._pending.extend([11, 12, 13])
            draft._served = [42]
            logits = draft(mx.array([[7]]))  # 7 != 42 -> stale block dropped
            mx.eval(logits)
            self.assertNotIn(11, list(draft._pending))
            self.assertNotIn(12, list(draft._pending))
            self.assertNotIn(13, list(draft._pending))
            self.assertEqual(draft._served[-1], 7)
            # Negative control: a matching continuation pops normally.
            draft._pending.clear()
            draft._pending.extend([21, 22])
            logits = draft(mx.array([[7]]))  # == served[-1] -> keep pending
            mx.eval(logits)
            self.assertEqual(draft._served[-1], 21)
            self.assertEqual(list(draft._pending), [22])

    def test_partial_residency_draft_io_matches_resident_greedy(self):
        from mlx_lm.generate import generate_step, generation_stream
        from mlx_lm.utils import load_model

        from mlx_omarchy_ergo.stream import stream_experts
        from omarchy_mlx.lumi_expert_cache import DraftExpertPlanner

        _module()
        prompt = mx.array([3, 4, 5, 6, 7])
        with tempfile.TemporaryDirectory() as td, tempfile.TemporaryDirectory() as head:
            path = weights.write_checkpoint(td, weights.make_weights()[1], "mxfp4")
            resident, _ = load_model(path)
            expected = [int(t) for t, _ in generate_step(prompt, resident, max_tokens=8)]
            model, _ = load_model(path, lazy=True)
            draft = model.load_mtp(_stage(head))
            store = stream_experts(
                model, path, set(range(2, 8)), cache_bytes=10_240,
                host_cache_bytes=14_336, unified_memory=True,
            )
            self.addCleanup(store.close)
            # Cross the eight-row sliding window with and without draft I/O.
            plain = draft.pipeline_spec_step(prompt, model, draft, generation_stream, max_tokens=8)
            self.assertEqual([int(t) for t, _, _ in plain], expected)
            # Predict a full layer so a zero budget must leave only the anchor.
            layer = [(2, e) for e in range(weights.CONFIG["num_experts"])]
            self.assertLess(store.cache.host_slots, len(layer))
            for budget in (0, store.row_bytes):
                routes = {t: layer[:1] if budget else layer for t in range(weights.CONFIG["vocab_size"])}
                policy = DraftExpertPlanner(
                    store.cache, routes, bytes_per_token=32 * store.row_bytes, max_bytes=budget
                )
                actual = [
                    int(t) for t, _, _ in draft.pipeline_spec_step(
                        prompt, model, draft, generation_stream, max_tokens=8, expert_io=policy
                    )
                ]
                self.assertEqual(actual, expected)
                self.assertEqual(bool(policy._tried), bool(budget))
                store.cache.assert_invariants()

    def test_pipeline_spec_step_matches_stock_single_rank(self):
        # World-size-1 leader path must emit the identical greedy rollout the
        # stock step produces (spec decode never changes the target's tokens).
        from mlx_lm.generate import generation_stream, speculative_generate_step

        prompt = mx.array([3, 4, 5, 6, 7])
        with tempfile.TemporaryDirectory() as tda:
            model_a, draft_a = self._model_with_draft(tda)
        with tempfile.TemporaryDirectory() as tdb:
            model_b, draft_b = self._model_with_draft(tdb)
        # Stock trim cannot rewind a filled window. Its parity check is valid
        # before wrap; the partial-residency test above checks wrap against greedy.
        model_a.args.local_attention_window = model_b.args.local_attention_window = 32
        stock = [
            t
            for t, _lp, _fd in speculative_generate_step(
                prompt,
                model=model_a,
                draft_model=draft_a,
                num_draft_tokens=draft_a.num_draft_tokens,
                max_tokens=8,
                sampler=greedy_sampler,
                prefill_step_size=4,
            )
        ]
        # Bit-exactness is the fixed-draft contract: the adaptive path (default
        # on) shrinks the verify batch on rejections, and a different batch
        # shape can flip a near-tie argmax — the same documented caveat the
        # stock verify pass carries.
        old = os.environ.get("MLX_OMARCHY_SPEC_ADAPT")
        os.environ["MLX_OMARCHY_SPEC_ADAPT"] = "0"
        try:
            ours = [
                t
                for t, _lp, _fd in draft_b.pipeline_spec_step(
                    prompt,
                    model_b,
                    draft_b,
                    generation_stream,
                    num_draft_tokens=draft_b.num_draft_tokens,
                    max_tokens=8,
                    sampler=greedy_sampler,
                    prefill_step_size=4,
                )
            ]
        finally:
            if old is None:
                os.environ.pop("MLX_OMARCHY_SPEC_ADAPT", None)
            else:
                os.environ["MLX_OMARCHY_SPEC_ADAPT"] = old
        self.assertEqual([int(t) for t in stock], [int(t) for t in ours])

    def test_capture_pack_dtype_defaults_f32(self):
        with tempfile.TemporaryDirectory() as td:
            model, _ = self._model_with_draft(td)
            model(mx.array([[3, 4, 5]]), cache=model.make_cache())
            mx.eval(model.model._mtp_capture)
            self.assertEqual(model.model._mtp_capture[0].dtype, mx.float32)

    def test_capture_pack_wire_bf16_flag(self):
        # omarchy-cluster sets mx.distributed._omarchy_wire_bf16 after hello
        # negotiation: the packed tap all_sum must ride the wire in bf16 while
        # _sync restores f32 at the consume site.
        ids = mx.array([[3, 4, 5]])
        with tempfile.TemporaryDirectory() as td:
            model, draft = self._model_with_draft(td)
            model(ids, cache=model.make_cache())
            mx.eval(model.model._mtp_capture)
            f32_pack = model.model._mtp_capture.pop()
            had = hasattr(mx.distributed, "_omarchy_wire_bf16")
            old = getattr(mx.distributed, "_omarchy_wire_bf16", False)
            mx.distributed._omarchy_wire_bf16 = True
            try:
                model(ids, cache=model.make_cache())
                mx.eval(model.model._mtp_capture)
                pack = model.model._mtp_capture[0]
                self.assertEqual(pack.dtype, mx.bfloat16)
                # Same input, deterministic forward: the bf16 pack only rounds the f32 one.
                self.assertTrue(
                    bool(
                        mx.allclose(
                            pack.astype(mx.float32), f32_pack, rtol=0.03, atol=0.03
                        )
                    )
                )
                # _sync consumes the bf16 pack: taps reach observe as f32, ctx advances.
                draft.make_cache()
                self.assertFalse(model.model._mtp_capture)
                model(ids, cache=model.make_cache())
                mx.eval(model.model._mtp_capture)
                mx.eval(draft(ids[:, -1:]))
                self.assertEqual(draft._pos, ids.shape[1])
            finally:
                if had:
                    mx.distributed._omarchy_wire_bf16 = old
                else:
                    del mx.distributed._omarchy_wire_bf16

    def test_capture_pack_wire_bf16_env(self):
        with tempfile.TemporaryDirectory() as td:
            model, _ = self._model_with_draft(td)
            old = os.environ.get("MLX_OMARCHY_MTP_TAP_BF16")
            os.environ["MLX_OMARCHY_MTP_TAP_BF16"] = "1"
            try:
                model(mx.array([[3, 4, 5]]), cache=model.make_cache())
                mx.eval(model.model._mtp_capture)
            finally:
                if old is None:
                    os.environ.pop("MLX_OMARCHY_MTP_TAP_BF16", None)
                else:
                    os.environ["MLX_OMARCHY_MTP_TAP_BF16"] = old
            self.assertEqual(model.model._mtp_capture[0].dtype, mx.bfloat16)

    def test_capture_pack_submit_orders_after_hop_send(self):
        # Codex P1: a follower's pack depends only on the pre-send taps, so an
        # eager submit could queue the tap all_sum ahead of the hop send on the
        # ring comm stream — rank 0 blocked in recv while the follower blocks
        # in all_sum deadlocks the ring. The hop tensor must be submitted
        # (and depended on) before the pack.
        with tempfile.TemporaryDirectory() as td:
            model, _ = self._follower_draft(td)
            inner = model.model
            inner._skip_all_gather = True
            sent, submitted = {}, []
            orig_send = mx.distributed.send
            orig_sum = mx.distributed.all_sum
            orig_ae = mx.async_eval

            def fake_send(x, dst):
                sent["h"] = x * 1.0  # distinct lazy array standing in for the hop op
                return sent["h"]

            mx.distributed.send = fake_send
            mx.distributed.all_sum = lambda x, **k: x
            mx.async_eval = lambda *a: (submitted.extend(a), orig_ae(*a))[1]
            try:
                out = model(mx.array([[3]]), cache=model.make_cache())
                mx.eval(out)
            finally:
                mx.distributed.send = orig_send
                mx.distributed.all_sum = orig_sum
                mx.async_eval = orig_ae
            pack = inner._mtp_capture[-1]
            self.assertIs(submitted[-2], sent["h"])
            self.assertIs(submitted[-1], pack)

    def _spec_step_verify_rows(self, model, draft, max_tokens, bad_id):
        """Run pipeline_spec_step with a draft that always proposes bad_id;
        return (verify row counts, emitted tokens, from_draft flags). The row
        counts cover every target forward after the first yield — i.e. each
        decode verify pass."""
        from mlx_lm.generate import generation_stream

        draft.head.draft = lambda *a: [bad_id] * draft.args.block_size
        rows = []
        orig_call = type(model).__call__

        def spy(m, inputs, cache=None, input_embeddings=None):
            rows.append(inputs.shape[-1])
            return orig_call(m, inputs, cache=cache, input_embeddings=input_embeddings)

        type(model).__call__ = spy
        emitted, from_draft = [], []
        try:
            gen = draft.pipeline_spec_step(
                mx.array([3, 4, 5, 6, 7]),
                model,
                draft,
                generation_stream,
                num_draft_tokens=draft.num_draft_tokens,
                max_tokens=max_tokens,
                sampler=greedy_sampler,
                prefill_step_size=4,
            )
            it = iter(gen)
            tok, _lp, fd = next(it)
            emitted.append(int(tok))
            from_draft.append(bool(fd))
            # Round 1's verify was consumed by the first yield; drop it and the
            # prefill rows so only decode verify passes remain.
            rows.clear()
            for tok, _lp, fd in it:
                emitted.append(int(tok))
                from_draft.append(bool(fd))
        finally:
            type(model).__call__ = orig_call
        return rows, emitted, from_draft

    def _all_reject_bad_id(self, max_tokens):
        """A proposal id that every verify round rejects, proven in-run by the
        from_draft flags (an accepted proposal would be emitted from_draft)."""
        for bad_id in range(DSPARK_CFG["vocab_size"] - 1, -1, -1):
            with tempfile.TemporaryDirectory() as td:
                model, draft = self._model_with_draft(td)
                _, emitted, from_draft = self._spec_step_verify_rows(
                    model, draft, max_tokens, bad_id
                )
            if not any(from_draft):
                self.assertNotIn(bad_id, emitted)
                return bad_id
        self.fail("no token id is a guaranteed rejection")

    def test_spec_adapt_shrinks_verify_rows_on_rejection(self):
        max_tokens = 16
        bad_id = self._all_reject_bad_id(max_tokens)
        with tempfile.TemporaryDirectory() as tdb:
            model_b, draft_b = self._model_with_draft(tdb)
            adapt_rows, adapt_emitted, adapt_fd = self._spec_step_verify_rows(
                model_b, draft_b, max_tokens, bad_id
            )
        self.assertFalse(any(adapt_fd))  # same bad_id, same rejection schedule
        # All-reject rounds decay the accept EMA 0.8x per round and
        # num_draft = ceil(block_size * ema): verify rows shrink
        # [5,4,4,3,3,3,2,2,...] instead of a flat block_size + 1.
        self.assertEqual(adapt_rows[:7], [5, 4, 4, 3, 3, 3, 2])
        with tempfile.TemporaryDirectory() as tdc:
            model_c, draft_c = self._model_with_draft(tdc)
            old = os.environ.get("MLX_OMARCHY_SPEC_ADAPT")
            os.environ["MLX_OMARCHY_SPEC_ADAPT"] = "0"
            try:
                fixed_rows, fixed_emitted, _ = self._spec_step_verify_rows(
                    model_c, draft_c, max_tokens, bad_id
                )
            finally:
                if old is None:
                    os.environ.pop("MLX_OMARCHY_SPEC_ADAPT", None)
                else:
                    os.environ["MLX_OMARCHY_SPEC_ADAPT"] = old
        # Disabled: every round verifies the full block until the token budget
        # clamps it — row counts never shrink on their own.
        self.assertEqual(fixed_rows[:8], [5] * 8)
        # Both runs still emit max_tokens target-verified ids.
        self.assertEqual(len(adapt_emitted), max_tokens)
        self.assertEqual(len(fixed_emitted), max_tokens)


class DraftShortlistUnitTests(unittest.TestCase):
    """Workbook #187: draft-only vocab shortlist row-gather parity."""

    ENV = {
        "MLX_OMARCHY_DRAFT_LEAD_ROWS": "16",
        "MLX_OMARCHY_DRAFT_SPECIAL_ROWS": "8",
        "MLX_OMARCHY_DRAFT_TAIL_MAX": "16",
    }

    def _sl(self, head, markov=None, **env):
        with patch.dict(os.environ, self.ENV, MLX_OMARCHY_DRAFT_SHORTLIST="1"):
            os.environ.update(env)
            return DraftShortlist(head, markov)

    def _parity(self, head, x, sl):
        """Subset logits must equal the full head's rows at col_ids, exactly."""
        full = head(x) if not hasattr(head, "slices") else mx.concatenate(
            [x.astype(head.dtype) @ s.T for s in head.slices], axis=-1
        )
        sub = sl.logits(x)
        ids = mx.array(sl._col_ids, dtype=mx.int32)
        self.assertEqual(sub.shape[-1], sl.size)
        self.assertTrue(bool(mx.all(sub == mx.take(full, ids, axis=-1))))

    def test_dense_parity_and_record(self):
        mx.random.seed(0)
        h, v = 8, 64
        head = nn.Linear(h, v, bias=False)
        head.weight = mx.random.normal((v, h))
        x = mx.random.normal((3, h))
        sl = self._sl(head)
        self.assertTrue(sl.enabled)
        self.assertEqual(sl.vocab, v)
        self.assertLess(sl.size, v)
        self._parity(head, x, sl)
        # Tail ids append without disturbing existing columns.
        sl.record([20, 21, 5, 20, 40])
        self.assertEqual(sl.size, 24 + 3)  # 16 lead + 8 special + 3 fresh
        self._parity(head, x, sl)
        j = int(mx.argmax(sl.logits(x)[0]))
        self.assertEqual(sl.decode(j), sl._col_ids[j])
        self.assertIn(
            sl.decode(j), list(range(16)) + list(range(56, 64)) + [20, 21, 40]
        )

    def test_dense_bias_parity(self):
        mx.random.seed(1)
        h, v = 8, 64
        head = nn.Linear(h, v)
        head.weight = mx.random.normal((v, h))
        head.bias = mx.random.normal((v,))
        x = mx.random.normal((3, h))
        sl = self._sl(head)
        self.assertTrue(sl.enabled)
        self._parity(head, x, sl)

    def test_quantized_parity(self):
        mx.random.seed(2)
        h, v, gs = 64, 64, 32
        wf = mx.random.normal((v, h))
        wq, scales, biases = mx.quantize(wf, group_size=gs, bits=4)
        head = nn.QuantizedLinear(h, v, bias=False, group_size=gs, bits=4)
        head["weight"] = wq
        head["scales"] = scales
        head["biases"] = biases
        x = mx.random.normal((3, h)).astype(scales.dtype)
        sl = self._sl(head)
        self.assertTrue(sl.enabled)
        full = head(x)
        sub = sl.logits(x)
        ids = mx.array(sl._col_ids, dtype=mx.int32)
        self.assertTrue(bool(mx.all(sub == mx.take(full, ids, axis=-1))))

    def test_tied_embedding_parity(self):
        mx.random.seed(3)
        h, v = 8, 64
        emb = nn.Embedding(v, h)
        emb.weight = mx.random.normal((v, h))
        head = emb.as_linear
        x = mx.random.normal((3, h))
        sl = self._sl(head)
        self.assertTrue(sl.enabled)
        self._parity(head, x, sl)

    def test_tied_quantized_embedding_parity(self):
        mx.random.seed(7)
        emb = nn.QuantizedEmbedding(64, 128, group_size=32, bits=4)
        head = emb.as_linear
        x = mx.random.normal((3, 128)).astype(emb.scales.dtype)
        sl = self._sl(head)
        self.assertTrue(sl.enabled)
        self._parity(head, x, sl)
        sl.record([20, 40])
        self.assertEqual(sl.size, 26)
        self._parity(head, x, sl)
        sl.reset()
        self.assertEqual(sl.size, 24)
        self._parity(head, x, sl)

    def test_chunked_parity(self):
        mx.random.seed(4)
        h, v = 8, 64
        w = mx.random.normal((v, h)).astype(mx.bfloat16)

        class Chunked:
            dtype = mx.bfloat16
            slices = [w[:32], w[32:]]

            def __call__(self, x):
                xb = x.astype(self.dtype)
                return mx.concatenate([xb @ s.T for s in self.slices], axis=-1)

        head = Chunked()
        x = mx.random.normal((3, h))
        sl = self._sl(head)
        self.assertTrue(sl.enabled)
        self.assertEqual(len(sl._banks), 2)
        self._parity(head, x, sl)
        # A tail id landing in the second slice gathers into that bank only.
        sl.record([40])
        self.assertEqual(sl._banks[1].members[-1], 40)
        self._parity(head, x, sl)

    def test_markov_bias_parity(self):
        mx.random.seed(5)
        h, v, r = 8, 64, 4
        head = nn.Linear(h, v, bias=False)
        head.weight = mx.random.normal((v, h))
        w1 = nn.Embedding(v, r)
        w1.weight = mx.random.normal((v, r))
        w2 = nn.Linear(r, v, bias=False)
        w2.weight = mx.random.normal((v, r))

        class Markov:
            markov_w1 = w1
            markov_w2 = w2

            def bias(self, prev):
                return self.markov_w2(self.markov_w1(mx.array([prev], dtype=mx.int32)))[0]

        markov = Markov()
        sl = self._sl(head, markov)
        self.assertTrue(sl.enabled)
        ids = mx.array(sl._col_ids, dtype=mx.int32)
        for prev in (0, 7, 33):
            want = markov.bias(prev)[ids]
            got = sl.markov_bias(prev)
            self.assertTrue(bool(mx.all(got == want)))

    def test_shortlist_requires_opt_in(self):
        head = nn.Linear(8, 64, bias=False)
        with patch.dict(os.environ, self.ENV):
            os.environ.pop("MLX_OMARCHY_DRAFT_SHORTLIST", None)
            self.assertFalse(DraftShortlist(head).enabled)
        self.assertFalse(self._sl(head, MLX_OMARCHY_DRAFT_SHORTLIST="0").enabled)
        self.assertFalse(self._sl(head, MLX_OMARCHY_DRAFT_SHORTLIST="typo").enabled)
        self.assertTrue(self._sl(head).enabled)

    def test_disabled_for_tiny_vocab_and_unsupported_heads(self):
        mx.random.seed(6)
        h, v = 8, 64
        head = nn.Linear(h, v, bias=False)
        head.weight = mx.random.normal((v, h))
        # Base covering the whole vocab disables the shortlist.
        self.assertFalse(
            self._sl(
                head,
                **{
                    "MLX_OMARCHY_DRAFT_LEAD_ROWS": "64",
                    "MLX_OMARCHY_DRAFT_SPECIAL_ROWS": "64",
                },
            ).enabled
        )
        # Unsupported head types disable cleanly.
        self.assertFalse(self._sl(lambda x: x).enabled)

    def test_reset_drops_tail(self):
        mx.random.seed(7)
        h, v = 8, 64
        head = nn.Linear(h, v, bias=False)
        head.weight = mx.random.normal((v, h))
        x = mx.random.normal((2, h))
        sl = self._sl(head)
        base_size = sl.size
        sl.record([20, 21, 22])
        self.assertEqual(sl.size, base_size + 3)
        sl.reset()
        self.assertEqual(sl.size, base_size)
        self._parity(head, x, sl)

    def test_tail_ring_is_opt_in_until_measured(self):
        # The ring writes through slice_update, whose buffer reuse is
        # unproven on real MLX — default off, env opts in.
        head = nn.Linear(8, 64, bias=False)
        head.weight = mx.random.normal((64, 8))
        sl = self._sl(head)
        self.assertFalse(sl._banks[0].use_ring)
        sl = self._sl(head, MLX_OMARCHY_DRAFT_TAIL_RING="1")
        self.assertTrue(sl._banks[0].use_ring)

    def test_tail_ring_grows_in_place(self):
        """Ring tail: record() scatters into reserved rows, no reallocation."""
        mx.random.seed(11)
        h, v = 8, 64
        head = nn.Linear(h, v, bias=False)
        head.weight = mx.random.normal((v, h))
        x = mx.random.normal((3, h))
        sl = self._sl(head, MLX_OMARCHY_DRAFT_TAIL_RING="1")
        self.assertTrue(sl.enabled)
        for b in sl._banks:
            self.assertTrue(b.use_ring)
            self.assertEqual(b.w.shape[0], b.base_count + self.ENV_TAIL)
        w0 = sl._banks[0].w
        sl.record([20, 21])
        self.assertIs(sl._banks[0].w, w0)  # scatter, not concatenate
        sl.record([40])
        self.assertIs(sl._banks[0].w, w0)
        self._parity(head, x, sl)

    def test_tail_ring_reset_reuses_capacity(self):
        """truncate() under the ring is a count move; re-record overwrites."""
        mx.random.seed(12)
        h, v = 8, 64
        head = nn.Linear(h, v, bias=False)
        head.weight = mx.random.normal((v, h))
        x = mx.random.normal((2, h))
        sl = self._sl(head, MLX_OMARCHY_DRAFT_TAIL_RING="1")
        w0 = sl._banks[0].w
        base_size = sl.size
        sl.record([20, 21, 22])
        sl.reset()
        self.assertEqual(sl.size, base_size)
        self.assertIs(sl._banks[0].w, w0)  # no slicing back
        self._parity(head, x, sl)
        sl.record([30, 31])
        self.assertIs(sl._banks[0].w, w0)
        self.assertEqual(sl.size, base_size + 2)
        self._parity(head, x, sl)

    def test_reset_skips_allocated_banks_with_no_active_rows(self):
        h, v, r = 8, 96, 4
        weights = (mx.arange(v * h).reshape(v, h) % 11).astype(mx.float32)

        class Chunked:
            dtype = mx.float32
            slices = [weights[:32], weights[32:64], weights[64:]]

        class Markov:
            markov_w1 = nn.Embedding(v, r)
            markov_w2 = nn.Linear(r, v, bias=False)

        class EmptyBankRows:
            def __getitem__(self, _index):
                raise AssertionError("an empty shortlist bank must not be sliced")

        head, markov = Chunked(), Markov()
        markov.markov_w1.weight = (mx.arange(v * r).reshape(v, r) % 5).astype(mx.float32)
        markov.markov_w2.weight = (mx.arange(v * r).reshape(v, r) % 7).astype(mx.float32)
        x = mx.ones((2, h), dtype=mx.float32)
        prev_id = 7
        full_markov = markov.markov_w2(
            markov.markov_w1(mx.array([prev_id], dtype=mx.int32))
        )[0]

        for ring in ("1", "0"):
            with self.subTest(ring=ring):
                sl = self._sl(head, markov, MLX_OMARCHY_DRAFT_TAIL_RING=ring)
                middle = sl._banks[1]
                self.assertEqual(middle.members, [])
                sl.record([40])
                self.assertEqual(middle.members, [40])
                self._parity(head, x, sl)

                sl.reset()
                self.assertEqual(middle.members, [])
                self.assertIsNotNone(middle.w)
                self.assertIsNotNone(middle.mw2)
                ids = mx.array(sl._col_ids, dtype=mx.int32)
                with patch.object(middle, "w", EmptyBankRows()), patch.object(
                    middle, "mw2", EmptyBankRows()
                ):
                    self._parity(head, x, sl)
                    self.assertTrue(bool(mx.all(sl.markov_bias(prev_id) == full_markov[ids])))

                sl.record([41])
                self.assertEqual(middle.members, [41])
                self._parity(head, x, sl)

    def test_tail_ring_matches_legacy_outputs(self):
        """Ring and concat arms produce identical cols and logits, bit-exact."""
        mx.random.seed(13)
        h, v = 8, 64
        head = nn.Linear(h, v, bias=False)
        head.weight = mx.random.normal((v, h))
        x = mx.random.normal((4, h))
        ring = self._sl(head, MLX_OMARCHY_DRAFT_TAIL_RING="1")
        legacy = self._sl(head, MLX_OMARCHY_DRAFT_TAIL_RING="0")
        self.assertEqual(ring._col_ids, legacy._col_ids)
        for ids in ([20, 21], [5, 40, 41], [20, 42]):
            ring.record(ids)
            legacy.record(ids)
            self.assertEqual(ring._col_ids, legacy._col_ids)
            self.assertTrue(bool(mx.all(ring.logits(x) == legacy.logits(x))))
        ring.reset()
        legacy.reset()
        self.assertEqual(ring._col_ids, legacy._col_ids)
        self.assertTrue(bool(mx.all(ring.logits(x) == legacy.logits(x))))

    def test_tail_ring_cap_boundary(self):
        """Past-tail-max record() is a no-op; in-range adds stay in place."""
        mx.random.seed(14)
        h, v = 8, 64
        head = nn.Linear(h, v, bias=False)
        head.weight = mx.random.normal((v, h))
        x = mx.random.normal((2, h))
        sl = self._sl(head, MLX_OMARCHY_DRAFT_TAIL_RING="1")
        w0 = sl._banks[0].w
        tail_max = int(self.ENV["MLX_OMARCHY_DRAFT_TAIL_MAX"])
        sl.record(list(range(16, 16 + tail_max + 4)))  # overlaps lead range
        self.assertLessEqual(sl.size, 16 + 8 + tail_max)
        self._parity(head, x, sl)
        size_full = sl.size
        sl.record([17, 18, 19, 43])
        self.assertEqual(sl.size, size_full)  # tail full: no growth
        self.assertIs(sl._banks[0].w, w0)
        self._parity(head, x, sl)

    ENV_TAIL = 16  # MLX_OMARCHY_DRAFT_TAIL_MAX above


class DraftShortlistShimTests(unittest.TestCase):
    """End-to-end: shortlist drafting + _mtp_preds accept accounting."""

    SHORTLIST_ENV = {
        "MLX_OMARCHY_DRAFT_SHORTLIST": "1",
        "MLX_OMARCHY_DRAFT_LEAD_ROWS": "32",
        "MLX_OMARCHY_DRAFT_SPECIAL_ROWS": "16",
        "MLX_OMARCHY_DRAFT_TAIL_MAX": "8",
    }

    def _model_with_draft(self, td):
        model = _dense_model()
        draft = model.load_mtp(_stage(td))
        return model, draft

    def test_shortlist_enabled_and_preds_align(self):
        old = {k: os.environ.get(k) for k in self.SHORTLIST_ENV}
        os.environ.update(self.SHORTLIST_ENV)
        try:
            with tempfile.TemporaryDirectory() as td:
                model, draft = self._model_with_draft(td)
        finally:
            for k, v in old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        sl = draft.head._shortlist
        self.assertIsNotNone(sl)
        self.assertTrue(sl.enabled)
        self.assertLess(sl.size, DSPARK_CFG["vocab_size"])
        ids = mx.array([[3, 4, 5, 6]])
        draft.make_cache()
        logits = model(ids, cache=model.make_cache())
        caps = model.model._mtp_capture
        preds = model.model._mtp_preds
        self.assertEqual(len(preds), len(caps))
        self.assertEqual(preds[-1].shape[0], caps[-1].shape[0])
        # Captured preds equal the argmax of the logits this forward returned.
        want = mx.argmax(logits[0], axis=-1)
        np.testing.assert_array_equal(np.array(preds[-1]), np.array(want))
        # A draft round syncs both sinks and records emitted ids into the tail.
        draft(ids[:, -1:])
        self.assertEqual(len(model.model._mtp_capture), 0)
        self.assertEqual(len(model.model._mtp_preds), 0)
        self.assertGreaterEqual(sl.size, 48)

    def test_spec_decode_output_identical_with_shortlist(self):
        from mlx_lm.generate import generation_stream

        def run(env):
            old = {k: os.environ.get(k) for k in env}
            os.environ.update(env)
            try:
                with tempfile.TemporaryDirectory() as td:
                    model, draft = self._model_with_draft(td)
                    emitted = []
                    gen = draft.pipeline_spec_step(
                        mx.array([3, 4, 5, 6, 7]),
                        model,
                        draft,
                        generation_stream,
                        num_draft_tokens=draft.num_draft_tokens,
                        max_tokens=16,
                        sampler=greedy_sampler,
                        prefill_step_size=4,
                    )
                    for tok, _lp, _fd in gen:
                        emitted.append(int(tok))
                    return emitted, draft.head._shortlist
            finally:
                for k, v in old.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v

        off_env = {"MLX_OMARCHY_DRAFT_SHORTLIST": "0"}
        emitted_off, sl_off = run(off_env)
        emitted_on, sl_on = run(self.SHORTLIST_ENV)
        self.assertFalse(sl_off.enabled)
        self.assertTrue(sl_on.enabled)
        # Verify is authoritative: emitted tokens are identical either way.
        self.assertEqual(emitted_off, emitted_on)
        self.assertEqual(len(emitted_on), 16)


if __name__ == "__main__":
    unittest.main()
