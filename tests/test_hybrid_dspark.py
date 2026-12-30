# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Hybrid DSpark drafting: taps, drafter math, and lossless decode with mixer-only rollback.

The models are tiny and random. Scripted drafters propose the target's own continuation up to a
chosen point, so every kind of round (all accepted, some, none) runs on each hybrid family."""

import importlib.util
import itertools
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

try:
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from mlx_lm.models import bailing_moe_linear, kimi_linear, qwen3, qwen3_5
    from mlx_lm.models.cache import make_prompt_cache

    from omarchy_mlx import hybrid_dspark
    from omarchy_mlx.ane_prefill import AnePrefill
    from omarchy_mlx.hybrid_dspark import (
        Drafter,
        DrafterArgs,
        decode,
        full_attention_layers,
        load_drafter,
        recurrent_mixers,
    )
    from omarchy_mlx.solospec import _split

    _HAS_MLX = True
except ImportError:
    _HAS_MLX = False

HIDDEN = 64
VOCAB = 160
MASK = 150
PROMPT = [3, 9, 17, 44, 5, 21, 8]


def _qwen35(layers=8):
    text = {
        "model_type": "qwen3_5_text", "hidden_size": HIDDEN, "intermediate_size": 128,
        "num_hidden_layers": layers, "num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 32,
        "vocab_size": VOCAB, "linear_num_value_heads": 4, "linear_num_key_heads": 2,
        "linear_key_head_dim": 16, "linear_value_head_dim": 16, "full_attention_interval": 4,
    }
    return qwen3_5.Model(qwen3_5.ModelArgs.from_dict({"model_type": "qwen3_5", "text_config": text}))


def _kimi(layers=8):
    return kimi_linear.Model(kimi_linear.ModelArgs(
        model_type="kimi_linear", vocab_size=VOCAB, hidden_size=HIDDEN, num_hidden_layers=layers,
        num_attention_heads=2, num_key_value_heads=2, intermediate_size=128, head_dim=32,
        rope_theta=10000.0, rms_norm_eps=1e-6, model_max_length=512, num_experts=4,
        num_experts_per_token=2, num_shared_experts=1, moe_intermediate_size=32, kv_lora_rank=16,
        qk_nope_head_dim=16, qk_rope_head_dim=16, v_head_dim=32, mla_use_nope=True,
        first_k_dense_replace=1,
        linear_attn_config={
            "kda_layers": [i for i in range(1, layers + 1) if i % 4], "num_heads": 2,
            "head_dim": 32, "short_conv_kernel_size": 4,
        },
    ))


def _ling(layers=8):
    return bailing_moe_linear.Model(bailing_moe_linear.ModelArgs(
        model_type="bailing_moe_linear", hidden_size=HIDDEN, intermediate_size=128, moe_intermediate_size=32,
        num_hidden_layers=layers, num_attention_heads=2, num_key_value_heads=2, num_experts=4,
        num_experts_per_tok=2, num_shared_experts=1, norm_topk_prob=True, topk_group=1,
        first_k_dense_replace=1, layer_group_size=4, group_norm_size=1, vocab_size=VOCAB,
        rms_norm_eps=1e-6, rope_theta=10000.0, max_position_embeddings=512, head_dim=32,
    ))


def _ling_mla(layers=8):
    from mlx_lm.models import bailing_hybrid

    return bailing_hybrid.Model(bailing_hybrid.ModelArgs(
        model_type="bailing_hybrid", hidden_size=HIDDEN, intermediate_size=128, moe_intermediate_size=32,
        num_hidden_layers=layers, num_attention_heads=2, num_key_value_heads=2, num_experts=4,
        num_experts_per_tok=2, num_shared_experts=1, n_group=1, topk_group=1, first_k_dense_replace=1,
        layer_group_size=4, group_norm_size=1, vocab_size=VOCAB, rms_norm_eps=1e-6, rope_theta=10000.0,
        max_position_embeddings=512, routed_scaling_factor=1.0, head_dim=32, kv_lora_rank=16,
        qk_rope_head_dim=16, qk_nope_head_dim=16, v_head_dim=32,
    ))


def _dense(layers=4):
    return qwen3.Model(qwen3.ModelArgs(
        model_type="qwen3", hidden_size=HIDDEN, num_hidden_layers=layers, intermediate_size=128,
        num_attention_heads=2, rms_norm_eps=1e-6, vocab_size=VOCAB, num_key_value_heads=2,
        max_position_embeddings=512, rope_theta=10000.0, head_dim=32, tie_word_embeddings=False,
    ))


FAMILIES = {"qwen3.5": _qwen35, "kimi": _kimi, "ling": _ling, "dense": _dense}
if importlib.util.find_spec("mlx_lm") and importlib.util.find_spec("mlx_lm.models.bailing_hybrid"):
    FAMILIES["ling-mla"] = _ling_mla  # mlx-lm 0.32


def _config(**extra):
    return {
        "hidden_size": HIDDEN, "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
        "head_dim": 16, "intermediate_size": 96, "rms_norm_eps": 1e-6, "vocab_size": VOCAB,
        "rope_parameters": {"rope_theta": 10000.0}, "block_size": 7, "mask_token_id": MASK,
        "markov_rank": 8, **extra,
    }


def _drafter(model, **extra):
    return Drafter(DrafterArgs.from_config(_config(**extra), _split(model)[1]), model)


def _plain(model, prompt, count, sampler=None):
    """(tokens, cache) of one-token decode; the cache has seen the prompt and every token but none after."""
    pick = sampler or (lambda row: int(mx.argmax(row)))
    cache = make_prompt_cache(model)
    model(mx.array([prompt[:-1]]), cache=cache)
    logits = model(mx.array([prompt[-1:]]), cache=cache)[0, -1]
    out = []
    for _ in range(count):
        out.append(pick(logits))
        logits = model(mx.array([out[-1:]]), cache=cache)[0, -1]
    return out, cache


def _sampled(seed):
    mx.random.seed(seed)
    return lambda row: int(mx.random.categorical(row[None] / 0.8)[0])


def _scripted(model, prompt, answer, right):
    """A drafter that proposes `answer` for `right[round]` tokens and then wrong ones."""
    drafter = _drafter(model)
    rounds = itertools.cycle(right)

    def draft(token, cache, confidence=0.0):
        done = cache[0].offset - len(prompt)
        assert answer[done] == token
        block, keep = answer[done + 1 : done + 1 + drafter.args.block_size], next(rounds)
        return [t if j < keep else (t + 1) % VOCAB for j, t in enumerate(block)]

    drafter.draft = draft
    return drafter


@unittest.skipUnless(_HAS_MLX, "mlx + mlx_lm are not installed on this host")
class TapTest(unittest.TestCase):
    def test_default_taps_are_the_last_three_full_attention_layers(self):
        for name, build in FAMILIES.items():
            if name == "dense":
                continue
            with self.subTest(name):
                model = build(16)
                self.assertEqual(full_attention_layers(_split(model)[1]), [3, 7, 11, 15])
                self.assertEqual(_drafter(model).args.target_layer_ids, [7, 11, 15])

    def test_dense_trunk_has_no_recurrent_mixer(self):
        self.assertEqual(recurrent_mixers(_dense().model), {})

    def test_config_taps_and_window_win(self):
        args = _drafter(_qwen35(), dspark_config={"target_layer_ids": [1, 6], "swa_window_size": 5}).args
        self.assertEqual((args.target_layer_ids, args.windows), ([1, 6], [5, 5]))
        kinds = ["full_attention", "sliding_attention"]
        self.assertEqual(_drafter(_qwen35(), layer_types=kinds, sliding_window=9).args.windows, [None, 9])
        self.assertEqual(_drafter(_qwen35(), sliding_window=None).args.windows, [None, None])

    def test_recording_keeps_layer_outputs_and_puts_the_classes_back(self):
        model = _qwen35()
        trunk = _split(model)[1]
        before = [type(layer) for layer in trunk.layers]
        ids = mx.array([PROMPT])
        h = trunk.embed_tokens(ids)
        want = {}
        cache = make_prompt_cache(model)
        for i, (layer, c) in enumerate(zip(trunk.layers, cache)):
            h = want[i] = layer(h, mask=None if layer.is_linear else "causal", cache=c)
        with self.assertRaises(KeyError):
            with hybrid_dspark._recording(trunk, [3, 7], recurrent_mixers(trunk)) as (outputs, inputs):
                model(ids, cache=make_prompt_cache(model))
                raise KeyError
        self.assertEqual([type(layer) for layer in trunk.layers], before)
        self.assertEqual(sorted(inputs), [0, 1, 2, 4, 5, 6])
        for i in (3, 7):
            self.assertTrue(mx.allclose(outputs[i], want[i], atol=1e-5).item())


@unittest.skipUnless(_HAS_MLX, "mlx + mlx_lm are not installed on this host")
class DrafterTest(unittest.TestCase):
    def setUp(self):
        mx.random.seed(5)
        self.model = _qwen35(16)

    def _reference(self, drafter, taps, token, window):
        """DeepSpec's Qwen3DSparkModel forward, written out: one attention over [context, block]."""
        args = drafter.args

        def rotate(x, positions):
            inv = args.rope_theta ** (-mx.arange(0, args.head_dim, 2) / args.head_dim)
            angle = mx.concatenate([positions[:, None] * inv] * 2, axis=-1)
            a, b = mx.split(x, 2, axis=-1)
            return x * mx.cos(angle) + mx.concatenate([-b, a], axis=-1) * mx.sin(angle)

        context = drafter.hidden_norm(drafter.fc(taps))
        block = [token] + [MASK] * (args.block_size - 1)
        x = drafter._embed(mx.array(block))
        n = len(taps)
        for layer in drafter.layers:
            attn = layer.self_attn
            y = layer.input_layernorm(x)
            rows = mx.concatenate([context, y])
            total = len(rows)
            q = attn.q_norm(attn.q_proj(y).reshape(len(y), -1, args.head_dim)).swapaxes(0, 1)
            k = attn.k_norm(attn.k_proj(rows).reshape(total, -1, args.head_dim)).swapaxes(0, 1)
            v = attn.v_proj(rows).reshape(total, -1, args.head_dim).swapaxes(0, 1)
            q, k = rotate(q, mx.arange(n, total)), rotate(k, mx.arange(total))
            groups = args.num_attention_heads // args.num_key_value_heads
            k, v = mx.repeat(k, groups, axis=0), mx.repeat(v, groups, axis=0)
            scores = q @ k.swapaxes(1, 2) / args.head_dim**0.5
            if window is not None:
                scores = mx.where(mx.arange(total) < n - window, -mx.inf, scores)
            out = (mx.softmax(scores, axis=-1) @ v).swapaxes(0, 1).reshape(len(y), -1)
            x = x + attn.o_proj(out)
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        hidden = drafter.norm(x)
        logits = drafter._head(hidden)
        proposed, sure, previous = [], [], token
        for row, h in zip(logits, hidden):
            w1 = drafter.markov_head.markov_w1.weight[previous]
            sure.append(mx.sigmoid(drafter.confidence_head.proj(mx.concatenate([h, w1]))).item())
            previous = mx.argmax(row + drafter.markov_head.markov_w2.weight @ w1).item()
            proposed.append(previous)
        return proposed, sure

    def test_block_matches_the_reference_forward(self):
        for window in (None, 4, 50):
            with self.subTest(window=window):
                drafter = _drafter(self.model, swa_window_size=window)
                taps = mx.random.normal((11, 3 * HIDDEN))
                cache = drafter.make_cache()
                drafter.observe(taps[:6], cache)
                drafter.draft(33, cache)  # leaves no trace in the context
                drafter.observe(taps[6:], cache)
                proposed, sure = self._reference(drafter, taps, 12, window)
                self.assertEqual(drafter.draft(12, cache), proposed)
                self.assertEqual(cache[0].offset, 11)
                cut = sum(sorted(sure)[3:5]) / 2
                keep = next((i for i, p in enumerate(sure) if p < cut), len(sure))
                self.assertEqual(drafter.draft(12, cache, confidence=cut), proposed[:keep])

    def test_confidence_reads_the_block_together_and_stops_at_the_first_miss(self):
        drafter = _drafter(self.model)
        cache = drafter.make_cache()
        drafter.observe(mx.random.normal((5, 3 * HIDDEN)), cache)
        proposed = drafter.draft(12, cache)
        for keep in range(len(proposed) + 1):
            with self.subTest(keep=keep):
                # Ties pass. A later hit cannot rescue an earlier miss.
                scores = mx.array([0.25 if i == keep else 0.5 for i in range(len(proposed))])
                with (
                    mock.patch.object(hybrid_dspark.ConfidenceHead, "__call__", return_value=scores),
                    mock.patch.object(mx, "eval", wraps=mx.eval) as evaluate,
                ):
                    got = drafter.draft(12, cache, confidence=0.5)
                self.assertEqual(got, proposed[:keep])
                evaluate.assert_called_once()
                ids, flags = evaluate.call_args.args
                self.assertEqual(ids.tolist(), proposed)
                self.assertEqual(flags.tolist(), [i != keep for i in range(len(proposed))])
                self.assertEqual(cache[0].offset, 5)

    def test_load_shares_the_targets_embedding_and_head(self):
        drafter = _drafter(self.model)
        weights = dict(tree_flatten(drafter.parameters()))
        self.assertFalse([k for k in weights if "embed" in k or "head.weight" in k])
        weights["embed_tokens.weight"] = weights["lm_head.weight"] = mx.zeros((VOCAB, HIDDEN))
        with tempfile.TemporaryDirectory() as tmp:
            mx.save_safetensors(str(Path(tmp) / "model.safetensors"), weights)
            (Path(tmp) / "config.json").write_text(json.dumps(_config()))
            loaded = load_drafter(tmp, self.model)
        self.assertEqual(loaded.args.target_layer_ids, [7, 11, 15])
        taps = mx.random.normal((5, 3 * HIDDEN))
        blocks = []
        for d in (drafter, loaded):
            cache = d.make_cache()
            d.observe(taps, cache)
            blocks.append(d.draft(7, cache))
        self.assertEqual(*blocks)


@unittest.skipUnless(_HAS_MLX, "mlx + mlx_lm are not installed on this host")
class DecodeTest(unittest.TestCase):
    def setUp(self):
        mx.random.seed(11)

    def test_prompt_projection_stops_before_the_last_prompt_token_and_verification(self):
        model = _dense()
        drafter = _drafter(model)
        model.set_dtype(mx.float16)
        drafter.set_dtype(mx.float16)
        prompt = (PROMPT * 293)[:2048]
        want = decode(model, prompt, drafter, 5).tokens
        worker = ProjectionWorker(drafter.fc)
        split = AnePrefill(drafter.fc, worker, "fc", 128)
        observed = []

        def sample(row):
            with split.gate.prefill(2048) as admitted:
                observed.append(admitted)
            return mx.argmax(row).item()

        got = decode(model, prompt, drafter, 5, sampler=sample, ane_prefill=split)
        self.assertEqual(got.tokens, want)
        self.assertEqual(worker.rows, [128] * 4)
        self.assertTrue(observed)
        self.assertFalse(any(observed))
        with split.gate.prefill(2048) as admitted:
            self.assertTrue(admitted)

    def test_failed_sampler_does_not_block_the_next_request(self):
        model = _dense()
        drafter = _drafter(model)
        split = AnePrefill(drafter.fc, ProjectionWorker(drafter.fc), "fc", 2)

        def fail(row):
            raise ValueError("stop sampling")

        with self.assertRaisesRegex(ValueError, "stop sampling"):
            decode(model, PROMPT, drafter, 3, sampler=fail, ane_prefill=split)
        with split.gate.prefill(4096) as admitted:
            self.assertTrue(admitted)

    def test_untrained_drafter_never_changes_the_output(self):
        for name, build in FAMILIES.items():
            with self.subTest(name):
                model = build()
                drafter = _drafter(model)
                want, _ = _plain(model, PROMPT, 30)
                self.assertEqual(decode(model, PROMPT, drafter, 30).tokens, want)
                self.assertEqual(decode(model, PROMPT, drafter, 30, prefill_step=2).tokens, want)
                want, _ = _plain(model, PROMPT, 30, _sampled(3))
                self.assertEqual(decode(model, PROMPT, drafter, 30, sampler=_sampled(3)).tokens, want)

    def test_rejection_rebuilds_the_state_without_another_target_pass(self):
        """After rounds that keep 0 to all of a block, the caches hold what one-token decode
        leaves, and the target ran one pass per round."""
        for name, build in FAMILIES.items():
            with self.subTest(name):
                model = build()
                trunk = _split(model)[1]
                answer, _ = _plain(model, PROMPT, 60)
                drafter = _scripted(model, PROMPT, answer, [2, 7, 0, 5, 1])
                cache, passes = make_prompt_cache(model), []
                last = trunk.layers[-1].mlp
                call = type(last).__call__

                def counted(self, x):
                    if self is last:
                        passes.append(x.shape[1])
                    return call(self, x)

                with mock.patch("mlx_lm.models.cache.make_prompt_cache", return_value=cache), \
                        mock.patch.object(type(last), "__call__", counted):
                    got = decode(model, PROMPT, drafter, 40)

                self.assertEqual(got.tokens, answer[:40])
                self.assertEqual([r.accepted for r in got.rounds[:5]], [2, 7, 0, 5, 1])
                # The prompt takes two passes: all but its last token, then that token.
                self.assertEqual(passes[2:], [len(r.proposal) for r in got.rounds])

                _, want = _plain(model, PROMPT, 40)
                for i, (a, b) in enumerate(zip(cache, want)):
                    if i in recurrent_mixers(trunk):
                        pairs = zip(a.cache, b.cache)
                    else:
                        self.assertEqual(a.offset, b.offset)
                        n = b.offset
                        pairs = [(a.keys[..., :n, :], b.keys[..., :n, :]), (a.values[..., :n, :], b.values[..., :n, :])]
                    for x, y in pairs:
                        self.assertTrue(mx.allclose(x, y, rtol=1e-3, atol=1e-4).item(), f"layer {i}")

    def test_stops_and_limits(self):
        model = _qwen35()
        answer, _ = _plain(model, PROMPT, 60)
        stop = answer[9]
        first = answer.index(stop)
        for right in ([7], [0], [3]):
            drafter = _scripted(model, PROMPT, answer, right)
            got = decode(model, PROMPT, drafter, 40, stops={stop})
            self.assertEqual((got.tokens, got.terminal), (answer[:first], stop))
            for limit in (1, 5, 9):
                drafter = _scripted(model, PROMPT, answer, right)
                got = decode(model, PROMPT, drafter, limit)
                self.assertEqual((got.tokens, got.terminal), (answer[:limit], None))

    def test_looped_models_are_refused(self):
        model = _qwen35()
        drafter = _drafter(model)
        _split(model)[1].loopres = object()
        with self.assertRaisesRegex(ValueError, "LoopRes"):
            decode(model, PROMPT, drafter, 4)

    def test_confidence_zero_cut_falls_back_to_one_token_rounds(self):
        model = _qwen35()
        drafter = _drafter(model)
        got = decode(model, PROMPT, drafter, 12, confidence=1.1)
        self.assertEqual(got.tokens, _plain(model, PROMPT, 12)[0])
        self.assertEqual([len(r.proposal) for r in got.rounds], [1] * 12)


class ProjectionWorker:
    """Exercise the worker byte boundary with an independent MLX projection."""

    def __init__(self, linear):
        self.linear = linear
        self.rows = []

    def submit(self, bundle, tag, inputs, outputs):
        import numpy as np

        (payload,) = inputs.values()
        x = np.frombuffer(payload, dtype=np.float16).reshape(-1, self.linear.weight.shape[1])
        self.rows.append(len(x))
        return {outputs[0]: np.asarray(self.linear(mx.array(x))).tobytes()}


@unittest.skipUnless(_HAS_MLX, "mlx + mlx_lm are not installed on this host")
class ProjectionTest(unittest.TestCase):
    def setUp(self):
        import mlx.nn as nn

        self.linear = nn.Linear(4, 3, bias=False)
        self.linear.weight = mx.arange(12, dtype=mx.float16).reshape(3, 4)
        self.worker = ProjectionWorker(self.linear)
        self.split = AnePrefill(self.linear, self.worker, "fc", 4)
        self.x = mx.arange(36, dtype=mx.float16).reshape(1, 9, 4)

    def test_prefix_and_uneven_gpu_tail_preserve_every_row_in_order(self):
        got = self.split.project(self.linear, self.x, 8192)
        self.assertEqual(self.worker.rows, [4])
        self.assertEqual(got.dtype, self.x.dtype)
        self.assertEqual(got.tolist(), self.linear(self.x).tolist())

    def test_ineligible_chunks_use_the_original_linear(self):
        for x in (self.x[:, :1], self.x[:, :4], self.x.astype(mx.float32), mx.repeat(self.x, 2, axis=0)):
            self.assertEqual(self.split.project(self.linear, x, 2048).tolist(), self.linear(x).tolist())
        for tokens in (2047, 8193):
            self.assertEqual(self.split.project(self.linear, self.x, tokens).tolist(), self.linear(self.x).tolist())
        with self.split.gate.decode():
            self.assertEqual(self.split.project(self.linear, self.x, 2048).tolist(), self.linear(self.x).tolist())
        self.assertEqual(self.worker.rows, [])

    def test_other_weights_never_use_the_bound_program(self):
        import mlx.nn as nn

        other = nn.Linear(4, 3, bias=False)
        other.weight = -self.linear.weight
        self.assertEqual(self.split.project(other, self.x, 2048).tolist(), other(self.x).tolist())
        self.assertEqual(self.worker.rows, [])

    def test_replaced_weights_or_a_bias_use_the_gpu(self):
        self.linear.weight = -self.linear.weight
        got = self.split.project(self.linear, self.x, 2048)
        self.assertEqual(got.tolist(), self.linear(self.x).tolist())
        self.linear.bias = mx.ones(3, dtype=mx.float16)
        biased = AnePrefill(self.linear, self.worker, "fc", 4)
        got = biased.project(self.linear, self.x, 2048)
        self.assertEqual(got.tolist(), self.linear(self.x).tolist())
        self.assertEqual(self.worker.rows, [])

    def test_invalid_tile_size_is_rejected(self):
        for size in (0, -1, 1.5, True):
            with self.assertRaises(ValueError):
                AnePrefill(self.linear, self.worker, "fc", size)

    def test_bad_result_and_worker_timeout_propagate_without_retry(self):
        for error, result in ((ValueError, {"y": b"bad"}), (TimeoutError, TimeoutError("deadline"))):
            with mock.patch.object(self.worker, "submit", side_effect=[result]) as submit:
                with self.assertRaises(error):
                    self.split.project(self.linear, self.x, 2048)
                self.assertEqual(submit.call_count, 1)
        self.split.project(self.linear, self.x, 2048)
        self.assertEqual(self.worker.rows, [4])


if __name__ == "__main__":
    unittest.main()
