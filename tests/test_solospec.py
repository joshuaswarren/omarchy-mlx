# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""SoloSpec / FuseSpec self-speculation: exact-lossless parity vs unsteered decode.

A random LoRA drafter proposes garbage on purpose — every committed token still comes from the
frozen base's causal verification, so greedy and sampled outputs must equal the unsteered stream
bit-for-bit whatever the draft quality. `FuseSpecTest` covers the single-pass fused schedule: the
Eq. 25 mask, the row gate, the Eq. 16 soft tail, the block's positions, and the cache it leaves.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

try:
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm.models.base import create_causal_mask
    from mlx_lm.models.cache import make_prompt_cache
    from mlx_lm.models.qwen3 import Model, ModelArgs

    from omarchy_mlx import solospec
    from omarchy_mlx.solospec import SoloSpecAdapter, decode

    _HAS_MLX = True
except ImportError:
    _HAS_MLX = False

VOCAB = 160
MASK_ID = 150
EOS_ID = 151
HIDDEN = 64
NLAYERS = 2
WIDTH = 8


class _Tok:
    eos_token_id = EOS_ID

    def convert_tokens_to_ids(self, token):
        return {"<|fim_pad|>": MASK_ID}[token]

    def convert_ids_to_tokens(self, i):
        return "<|fim_pad|>" if i == MASK_ID else f"<t{i}>"


class _NoStop(_Tok):
    eos_token_id = None


def _tiny_model(seed=7):
    mx.random.seed(seed)
    args = ModelArgs(
        model_type="qwen3",
        hidden_size=HIDDEN,
        num_hidden_layers=NLAYERS,
        intermediate_size=HIDDEN * 2,
        num_attention_heads=2,
        rms_norm_eps=1e-6,
        vocab_size=VOCAB,
        num_key_value_heads=2,
        max_position_embeddings=512,
        rope_theta=10000.0,
        head_dim=HIDDEN // 2,
        tie_word_embeddings=False,
    )
    return Model(args)


def _adapter_dir(layers=NLAYERS, rank=4, extra=None, gain=1.0, targets=("self_attn.o_proj",)):
    mx.random.seed(99)
    tmp = Path(tempfile.mkdtemp())
    tensors = {}
    for i in range(layers) if isinstance(layers, int) else layers:
        for target in targets:
            stem = f"base_model.model.model.layers.{i}.{target}"
            tensors[f"{stem}.lora_A.weight"] = mx.random.normal((rank, HIDDEN)).astype(mx.float32)
            tensors[f"{stem}.lora_B.weight"] = (gain * mx.random.normal((HIDDEN, rank))).astype(mx.float32)
    if extra:
        tensors.update(extra)
    mx.save_safetensors(str(tmp / "adapter_model.safetensors"), tensors)
    cfg = {
        "peft_type": "LORA",
        "r": rank,
        "lora_alpha": rank * 2,
        "target_modules": ["o_proj", "out_proj"],
        "use_dora": False,
        "use_rslora": False,
    }
    (tmp / "adapter_config.json").write_text(json.dumps(cfg))
    return tmp


def _unsteered(model, prefix, max_new, sampler=None, width=None, stops=(EOS_ID,)):
    cache = make_prompt_cache(model)
    logits = model(prefix[None], cache)[0, -1]
    out = []
    pick = sampler or (lambda row: int(mx.argmax(row)))
    while len(out) < max_new:
        pending = pick(logits)
        if pending in stops:
            return out, pending
        out.append(pending)
        logits = model(mx.array([[pending]]), cache)[0, -1]
    return out, None


def _sampled(seed):
    mx.random.seed(seed)
    return lambda row: int(mx.random.categorical(row[None] / 0.8)[0])


@unittest.skipUnless(_HAS_MLX, "mlx + mlx_lm are not installed on this host")
class SoloSpecTest(unittest.TestCase):
    def test_adapter_load_strict_and_toggle(self):
        model = _tiny_model()
        adapter = SoloSpecAdapter.load(_adapter_dir())
        self.assertEqual(adapter.rank, 4)
        self.assertEqual(len(adapter.pairs), NLAYERS)
        adapter.attach(model)
        x = mx.random.normal((1, 3, HIDDEN))
        lin = model.model.layers[0].self_attn.o_proj
        adapter.enabled = False
        base_out = lin(x)
        adapter.enabled = True
        self.assertFalse(bool(mx.allclose(base_out, lin(x))))
        adapter.enabled = False
        self.assertTrue(bool(mx.array_equal(base_out, lin(x))))
        adapter.detach()
        self.assertTrue(bool(mx.array_equal(base_out, model.model.layers[0].self_attn.o_proj(x))))

    def test_adapter_rejects_bad_peft(self):
        model = _tiny_model()
        bad = _adapter_dir(extra={"base_model.model.model.layers.0.self_attn.o_proj.lora_B.weight": mx.zeros((HIDDEN, 9))})
        with self.assertRaises(ValueError):
            SoloSpecAdapter.load(bad)

    def test_greedy_parity_is_bit_exact(self):
        model = _tiny_model()
        prefix = mx.array([3, 9, 17, 44], dtype=mx.int32)
        want, want_term = _unsteered(model, prefix, 40)
        adapter = SoloSpecAdapter.load(_adapter_dir()).attach(model)
        for fused in (None, False):
            got = decode(model, _Tok(), prefix, adapter, width=WIDTH, max_new_tokens=40, fused=fused)
            self.assertEqual(got.tokens, want)
            self.assertEqual(got.terminal, want_term)
            self.assertFalse(adapter.enabled)
            self.assertGreater(len(got.rounds), 0)

    def test_sampled_parity_is_bit_exact(self):
        model = _tiny_model()
        prefix = mx.array([5, 6, 7, 8, 9, 10], dtype=mx.int32)
        want, _ = _unsteered(model, prefix, 48, sampler=_sampled(41))
        adapter = SoloSpecAdapter.load(_adapter_dir()).attach(model)
        for fused in (None, False):
            got = decode(model, _Tok(), prefix, adapter, width=WIDTH, max_new_tokens=48, sampler=_sampled(41), fused=fused)
            self.assertEqual(got.tokens, want)

    def test_second_decode_is_repeatable(self):
        model = _tiny_model()
        prefix = mx.array([1, 2, 3], dtype=mx.int32)
        adapter = SoloSpecAdapter.load(_adapter_dir()).attach(model)
        a = decode(model, _Tok(), prefix, adapter, width=WIDTH, max_new_tokens=24)
        b = decode(model, _Tok(), prefix, adapter, width=WIDTH, max_new_tokens=24)
        self.assertEqual(a.tokens, b.tokens)

    def test_mask_token_required(self):
        model = _tiny_model()
        adapter = SoloSpecAdapter.load(_adapter_dir()).attach(model)

        class NoMask(_Tok):
            def convert_ids_to_tokens(self, i):
                return f"<t{i}>"

        with self.assertRaises(ValueError):
            decode(model, NoMask(), mx.array([1]), adapter, width=4, max_new_tokens=4)

    def test_restore_does_not_alias_snapshot_list(self):
        from omarchy_mlx.solospec import _restore, _snapshot

        class _ArraysCache:
            def __init__(self):
                self.cache = [mx.array([1.0]), mx.array([2.0])]

            @property
            def state(self):
                return self.cache

            @state.setter
            def state(self, v):
                self.cache = v

            def __setitem__(self, i, v):
                self.cache[i] = v

        c = _ArraysCache()
        snap = _snapshot([c])
        c[0] = mx.array([9.0])
        _restore([c], snap)
        self.assertTrue(bool(mx.array_equal(c.cache[0], mx.array([1.0]))))
        c[0] = mx.array([7.0])
        _restore([c], snap)
        self.assertTrue(bool(mx.array_equal(c.cache[0], mx.array([1.0]))))

    def test_unattached_adapter_still_lossless(self):
        model = _tiny_model()
        prefix = mx.array([4, 8, 15, 16, 23], dtype=mx.int32)
        want, _ = _unsteered(model, prefix, 32)
        adapter = SoloSpecAdapter.load(_adapter_dir()).attach(model)
        adapter.detach()
        got = decode(model, _Tok(), prefix, adapter, width=WIDTH, max_new_tokens=32)
        self.assertEqual(got.tokens, want)


def _echo_model():
    """Every token shares one input embedding, so the base emits one token for ever and a block
    of masks drafts that same token: every proposal is accepted in full."""
    model = _tiny_model()
    table = model.model.embed_tokens.weight
    model.model.embed_tokens.weight = mx.repeat(table[:1], table.shape[0], axis=0)
    return model


class _PositionModel:
    """The base continues token t with t + 1. A drafting row answers with the token that belongs
    at its own RoPE position, so a draft is right only where it is used at that position."""

    def __init__(self, adapter, start):
        self.adapter, self.start = adapter, start
        self.embed_tokens = nn.Embedding(VOCAB, VOCAB)
        self.embed_tokens.weight = mx.eye(VOCAB)
        rope = lambda x, offset=0: x + offset + mx.arange(x.shape[-2])[:, None]
        self.layers = [SimpleNamespace(self_attn=SimpleNamespace(rope=rope))]

    def __call__(self, inputs, cache, input_embeddings=None):
        h = self.embed_tokens(inputs) if input_embeddings is None else input_embeddings
        create_attention_mask(h, cache)
        rows = h.shape[1]
        blank = mx.zeros((1, 1, rows, 1))
        position = self.layers[0].self_attn.rope(blank, offset=cache[0].offset)[0, 0, :, 0]
        cache[0].update_and_fetch(blank, blank)
        verify = rows if self.adapter.draft_from is None else self.adapter.draft_from
        token = mx.where(mx.arange(rows) < verify, mx.argmax(h[0], axis=-1) + 1, position + self.start)
        return 9 * mx.eye(VOCAB)[token.astype(mx.int32)][None]


def create_attention_mask(h, cache):
    """The name the fused pass replaces in a trunk's module; `_PositionModel` lives in this one."""


def _keeping(make, made):
    def make_and_keep(model):
        made.append(make(model))
        return made[-1]

    return make_and_keep


def _committed(result):
    out = []
    for r in result.rounds:
        out.extend(r.proposal[: 1 + r.accepted])
    return out


@unittest.skipUnless(_HAS_MLX, "mlx + mlx_lm are not installed on this host")
class FuseSpecTest(unittest.TestCase):
    def test_fused_mask_is_eq25(self):
        cached, n, block = 5, 4, 3
        for k_hat in range(1, n + 1):
            got = solospec.fused_mask(cached, n, block, k_hat).tolist()
            self.assertEqual((len(got), len(got[0])), (n + block, cached + n + block))
            for r in range(n + block):
                if r < n:  # A(v_i) = C + {v_1..v_i}
                    allowed = set(range(cached + r + 1))
                else:  # A(d_i) = C + {v_1..v_k} + D
                    allowed = set(range(cached + k_hat)) | set(range(cached + n, cached + n + block))
                self.assertEqual({c for c, on in enumerate(got[r]) if on}, allowed, (k_hat, r))
        for bad in (0, n + 1):
            with self.assertRaises(ValueError):
                solospec.fused_mask(cached, n, block, bad)

    def test_row_gate_adds_the_delta_to_drafting_rows_only(self):
        model = _tiny_model()
        adapter = SoloSpecAdapter.load(_adapter_dir()).attach(model)
        lin = model.model.layers[0].self_attn.o_proj
        x = mx.random.normal((1, 7, HIDDEN))
        base = lin(x)
        adapter.enabled = True
        drafted = lin(x)
        adapter.enabled = False
        adapter.draft_from = 3
        gated = lin(x)
        adapter.draft_from = None
        self.assertTrue(bool(mx.array_equal(gated[:, :3], base[:, :3])))
        self.assertTrue(bool(mx.array_equal(gated[:, 3:], drafted[:, 3:])))
        self.assertFalse(bool(mx.allclose(gated[:, 3:], base[:, 3:])))
        self.assertTrue(bool(mx.array_equal(lin(x), base)))

    def test_soft_tail_is_the_renormalised_top_k_mixture(self):
        mx.random.seed(3)
        embed = nn.Embedding(12, 5)
        probs = mx.softmax(mx.random.normal((3, 12)) * 2, axis=-1)
        got = solospec.soft_tail(embed, probs, topk=4)
        for r in range(3):
            row = probs[r].tolist()
            top = sorted(range(12), key=lambda i: -row[i])[:4]
            want = sum(row[i] * embed.weight[i] for i in top) / sum(row[i] for i in top)
            self.assertTrue(bool(mx.allclose(got[r], want, atol=1e-6)))
        one_hot = mx.zeros((1, 12))
        one_hot[0, 7] = 1.0
        self.assertTrue(bool(mx.allclose(solospec.soft_tail(embed, one_hot)[0], embed.weight[7], atol=1e-6)))
        self.assertEqual(solospec.SOFT_TAIL_TOPK, 64)

    def test_block_queries_place_the_soft_tail_by_logical_position(self):
        mx.random.seed(3)
        embed = nn.Embedding(12, 5)
        mask_row = embed(mx.array([11]))
        # A proposal of 5 tokens: positions 2..5 were drafted as tokens 2..5, each with certainty.
        tail_q = mx.zeros((4, 12))
        for i in range(4):
            tail_q[i, 2 + i] = 1.0
        for k_hat in range(1, 6):
            got = solospec.block_queries(embed, mask_row, 6, tail_q, 5, k_hat)
            self.assertEqual(got.shape, (6, 5))
            for r in range(6):
                position = k_hat + 1 + r
                want = embed.weight[position] if position <= 5 else mask_row[0]
                self.assertTrue(bool(mx.allclose(got[r], want, atol=1e-6)), (k_hat, r))
        short = solospec.block_queries(embed, mask_row, 2, tail_q, 5, 1)
        self.assertTrue(bool(mx.allclose(short, embed.weight[2:4], atol=1e-6)))
        fresh = solospec.block_queries(embed, mask_row, 3, None, 1, 1)
        self.assertTrue(bool(mx.array_equal(fresh, mx.repeat(mask_row, 3, axis=0))))

    def test_confident_prefix(self):
        self.assertEqual(solospec.confident_prefix([]), 1)
        self.assertEqual(solospec.confident_prefix([0.9, 0.6, 0.4, 0.99]), 3)
        self.assertEqual(solospec.confident_prefix([0.1, 0.9]), 1)
        self.assertEqual(solospec.confident_prefix([0.9, 0.9], threshold=0.95), 1)

    def test_fused_pass_rows_match_separate_passes(self):
        """One fused pass against the two passes it replaces: its verification rows are the base's
        causal rows, and its drafting rows are a drafting pass run after the first k_hat tokens."""
        model = _tiny_model()
        adapter = SoloSpecAdapter.load(
            _adapter_dir(targets=("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"))
        ).attach(model)
        trunk, embed = model.model, model.model.embed_tokens
        prefix = mx.array([[3, 9, 17, 44, 2]], dtype=mx.int32)
        tokens = [11, 12, 13, 14, 15]
        n, block = len(tokens), 6
        mx.random.seed(5)
        queries = mx.random.normal((block, HIDDEN))

        def fused(k_hat, tokens=tokens, queries=queries):
            cache = make_prompt_cache(model)
            trunk(prefix, cache)
            rows = mx.concatenate([embed(mx.array(tokens)), queries], axis=0)[None]
            mask = solospec.fused_mask(prefix.shape[1], n, block, k_hat)
            with solospec._fused_pass(trunk, adapter, mask, n, k_hat):
                return trunk(mx.zeros((1, 1), dtype=mx.int32), cache, rows)[0]

        cache = make_prompt_cache(model)
        trunk(prefix, cache)
        causal = trunk(mx.array([tokens]), cache)[0]
        for k_hat in (1, 3, n):
            got = fused(k_hat)
            self.assertTrue(bool(mx.allclose(got[:n], causal, atol=1e-5)), k_hat)

            cache = make_prompt_cache(model)
            trunk(mx.concatenate([prefix, mx.array([tokens[:k_hat]])], axis=1), cache)
            adapter.enabled = True
            with solospec._all_visible(trunk):
                drafted = trunk(mx.zeros((1, 1), dtype=mx.int32), cache, queries[None])[0]
            adapter.enabled = False
            self.assertTrue(bool(mx.allclose(got[n:], drafted, atol=1e-4)), k_hat)

            # Tokens after the prefix do not reach the block; the block does not reach verification.
            other = tokens[:k_hat] + [t + 20 for t in tokens[k_hat:]]
            self.assertTrue(bool(mx.allclose(fused(k_hat, tokens=other)[n:], got[n:], atol=1e-6)), k_hat)
            self.assertTrue(bool(mx.allclose(fused(k_hat, queries=queries * 3)[:n], got[:n], atol=1e-6)), k_hat)
        if n > 1:
            self.assertFalse(bool(mx.allclose(fused(1)[n:], fused(n)[n:], atol=1e-4)))
        self.assertIsNone(adapter.draft_from)
        self.assertNotIsInstance(trunk.layers[0].self_attn.rope, solospec._SplitRoPE)

    def test_fused_is_the_default_and_takes_one_pass_a_round(self):
        model = _tiny_model()
        prefix = mx.array([3, 9, 17, 44], dtype=mx.int32)
        adapter = SoloSpecAdapter.load(_adapter_dir()).attach(model)
        trunk_cls = type(model.model)
        inner, calls = trunk_cls.__call__, []

        def counted(self, inputs, cache=None, input_embeddings=None):
            calls.append((inputs if input_embeddings is None else input_embeddings).shape[1])
            return inner(self, inputs, cache, input_embeddings)

        mask_fn = sys.modules[trunk_cls.__module__].create_attention_mask
        with mock.patch.object(trunk_cls, "__call__", counted):
            got = decode(model, _Tok(), prefix, adapter, width=WIDTH, max_new_tokens=24)
            fused_calls = list(calls)
            calls.clear()
            seq = decode(model, _Tok(), prefix, adapter, width=WIDTH, max_new_tokens=24, fused=False)
        self.assertEqual((got.schedule, seq.schedule), ("fused", "sequential"))
        self.assertEqual(got.tokens, seq.tokens)
        self.assertEqual(len(fused_calls), 1 + len(got.rounds))
        self.assertLessEqual(max(fused_calls[1:]), 2 * WIDTH)
        self.assertGreaterEqual(len(calls), 1 + 2 * len(seq.rounds))
        self.assertTrue(all(1 <= r.prefix <= len(r.proposal) for r in got.rounds))
        self.assertTrue(all(r.prefix is None for r in seq.rounds))
        self.assertIs(sys.modules[trunk_cls.__module__].create_attention_mask, mask_fn)
        self.assertIsNone(adapter.draft_from)

    def test_fused_parity_for_every_prefix_policy(self):
        prefix = mx.array([5, 6, 7, 8, 9, 10], dtype=mx.int32)
        for build in (_tiny_model, _echo_model):
            model = build()
            want, _ = _unsteered(model, prefix, 28)
            want_sampled, _ = _unsteered(model, prefix, 28, sampler=_sampled(41))
            adapter = SoloSpecAdapter.load(_adapter_dir()).attach(model)
            for policy in (None, 1, 3, lambda confidence: 99):
                got = decode(model, _Tok(), prefix, adapter, width=WIDTH, max_new_tokens=28, fused=True, prefix_policy=policy)
                self.assertEqual(got.tokens, want, (build.__name__, policy))
                got = decode(
                    model, _Tok(), prefix, adapter, width=WIDTH, max_new_tokens=28, fused=True, prefix_policy=policy,
                    sampler=_sampled(41),
                )
                self.assertEqual(got.tokens, want_sampled, (build.__name__, policy))
            adapter.detach()

    def test_only_carried_rows_reach_draft_softmax(self):
        model = _echo_model()
        adapter = SoloSpecAdapter.load(_adapter_dir(gain=0.0)).attach(model)
        prefix = mx.array([4, 8, 15], dtype=mx.int32)
        shapes, confidences = [], []
        softmax = mx.softmax

        def record(x, *args, **kwargs):
            if x.ndim == 2 and x.shape[1] == VOCAB:
                shapes.append(x.shape)
            return softmax(x, *args, **kwargs)

        def policy(confidence):
            confidences.append(confidence)
            return WIDTH

        with mock.patch.object(mx, "softmax", record):
            got = decode(model, _NoStop(), prefix, adapter, width=WIDTH,
                         max_new_tokens=1 + WIDTH, fused=True, prefix_policy=policy)
        self.assertEqual([len(r.proposal) for r in got.rounds], [1, WIDTH])
        self.assertEqual(shapes, [(WIDTH - 1, VOCAB)])
        self.assertEqual([len(c) for c in confidences], [0, WIDTH - 1])

    def test_fixed_prefix_skips_confidence_reduction(self):
        model = _echo_model()
        adapter = SoloSpecAdapter.load(_adapter_dir(gain=0.0)).attach(model)
        prefix = mx.array([4, 8, 15], dtype=mx.int32)
        reduce_max = mx.max

        def check(x, *args, **kwargs):
            self.assertFalse(x.ndim == 2 and x.shape[1] == VOCAB)
            return reduce_max(x, *args, **kwargs)

        with mock.patch.object(mx, "max", check):
            got = decode(model, _NoStop(), prefix, adapter, width=WIDTH,
                         max_new_tokens=1 + WIDTH, fused=True, prefix_policy=WIDTH)
        self.assertEqual([r.prefix for r in got.rounds], [1, WIDTH])

    def test_accepted_blocks_carry_into_the_next_round(self):
        """A drafter that agrees with the base: a hit on the predicted prefix makes the block the
        next proposal, and a short prefix still hands over the rows past the accepted position."""
        model = _echo_model()
        prefix = mx.array([4, 8, 15], dtype=mx.int32)
        want, _ = _unsteered(model, prefix, 48)
        adapter = SoloSpecAdapter.load(_adapter_dir(gain=0.0)).attach(model)
        full = decode(model, _Tok(), prefix, adapter, width=WIDTH, max_new_tokens=48, prefix_policy=WIDTH)
        self.assertEqual(full.tokens, want)
        self.assertEqual([len(r.proposal) for r in full.rounds[:3]], [1, WIDTH, WIDTH])
        self.assertTrue(all(r.accepted == WIDTH - 1 for r in full.rounds[1:]))
        self.assertEqual(len(full.rounds), 1 + (48 - 1 + WIDTH - 1) // WIDTH)

        short = decode(model, _Tok(), prefix, adapter, width=WIDTH, max_new_tokens=48, prefix_policy=3)
        self.assertEqual(short.tokens, want)
        # Round 2 accepts 8 from a block drafted after 3: the base's token and that block's rows
        # for positions 10 and 11 are left. Round 3 accepts those 3 and its prefix is 3: a hit.
        self.assertEqual([len(r.proposal) for r in short.rounds[:4]], [1, WIDTH, 3, WIDTH])
        self.assertEqual([r.prefix for r in short.rounds[:4]], [1, 3, 3, 3])

    def test_fused_cache_holds_the_committed_tokens_only(self):
        from mlx_lm.models import cache as cache_mod

        prefix = mx.array([3, 9, 17, 44], dtype=mx.int32)
        for build, gain in ((_tiny_model, 1.0), (_echo_model, 0.0)):
            model = build()
            adapter = SoloSpecAdapter.load(_adapter_dir(gain=gain)).attach(model)
            made, make = [], cache_mod.make_prompt_cache
            with mock.patch.object(cache_mod, "make_prompt_cache", _keeping(make, made)):
                got = decode(model, _Tok(), prefix, adapter, width=WIDTH, max_new_tokens=21, prefix_policy=3)
            adapter.detach()
            self.assertEqual(got.schedule, "fused")
            committed = _committed(got)
            self.assertEqual(committed[: len(got.tokens)], got.tokens)
            ref = make(model)
            model(mx.array(prefix.tolist() + committed)[None], ref)
            for c, r in zip(made[0], ref):
                self.assertEqual(c.offset, r.offset)
                # mlx-lm 0.32 returns the whole buffer; slots past `offset` are unused.
                for a, b in zip(c.state[:2], r.state[:2]):
                    a, b = a[..., : c.offset, :], b[..., : c.offset, :]
                    self.assertTrue(bool(mx.allclose(a, b, atol=1e-5)), build.__name__)

    def test_carried_drafts_land_on_their_own_positions(self):
        adapter = SimpleNamespace(enabled=False, draft_from=None, mask_token="<|fim_pad|>")
        start, prompt = 2, 4
        prefix = mx.arange(start, start + prompt)
        for width in (2, 3, WIDTH):
            for policy in (None, 1, 2, 3, width, lambda confidence: 99):
                model = _PositionModel(adapter, start)
                got = decode(model, _Tok(), prefix, adapter, width=width, max_new_tokens=40, fused=True, prefix_policy=policy)
                self.assertEqual(got.tokens, list(range(start + prompt, start + prompt + 40)))
                for r in got.rounds:
                    want = list(range(r.proposal[0], r.proposal[0] + len(r.proposal)))
                    self.assertEqual((r.proposal, r.accepted), (want, len(want) - 1), (width, r.prefix))
                self.assertGreater(max(len(r.proposal) for r in got.rounds), 1)

    def test_masked_rows_change_no_bit(self):
        """0 ULP: with equal shapes, rows the Eq. 25 mask hides change no bit of the rows that
        cannot see them, however large they are."""
        model = _tiny_model()
        adapter = SoloSpecAdapter.load(_adapter_dir()).attach(model)
        trunk, embed = model.model, model.model.embed_tokens
        prefix = mx.array([[3, 9, 17, 44, 2]], dtype=mx.int32)
        mx.random.seed(5)
        for n, block in ((1, 1), (1, WIDTH), (5, 1), (5, 6), (WIDTH, WIDTH)):
            tokens = list(range(11, 11 + n))
            queries = mx.random.normal((block, HIDDEN))

            def fused(k_hat, tokens, queries):
                cache = make_prompt_cache(model)
                trunk(prefix, cache)
                rows = mx.concatenate([embed(mx.array(tokens)), queries], axis=0)[None]
                mask = solospec.fused_mask(prefix.shape[1], n, block, k_hat)
                # Cached calls in patched mlx-lm otherwise return only the last drafting row.
                with solospec._full_logits(), solospec._fused_pass(trunk, adapter, mask, n, k_hat):
                    logits = model(mx.zeros((1, 1), dtype=mx.int32), cache, input_embeddings=rows)[0]
                self.assertEqual(logits.shape[0], n + block)
                return logits

            for k_hat in range(1, n + 1):
                got = fused(k_hat, tokens, queries)
                for scale in (0.0, -1.0, 1e6):
                    other = fused(k_hat, tokens, queries * scale)
                    self.assertTrue(bool(mx.array_equal(other[:n], got[:n])), (n, block, k_hat, scale))
                late = tokens[:k_hat] + [t + 20 for t in tokens[k_hat:]]
                self.assertTrue(bool(mx.array_equal(fused(k_hat, late, queries)[n:], got[n:])), (n, block, k_hat))

    def test_parity_at_the_edges_of_width_length_and_kv_buffer(self):
        """One-token prompts and blocks, a one-token budget, and passes that cross the 256-slot
        step at which KVCache grows its buffer."""
        model = _tiny_model()
        adapter = SoloSpecAdapter.load(_adapter_dir()).attach(model)
        for length in (1, 247, 255, 256, 257):
            prefix = (mx.arange(length) * 7 + 3) % MASK_ID
            adapter.detach()
            want, _ = _unsteered(model, prefix, 12, stops=())
            adapter.attach(model)
            for width in (1, 2, 32):
                for budget in (1, 12):
                    got = decode(model, _NoStop(), prefix, adapter, width=width, max_new_tokens=budget, fused=True)
                    self.assertEqual(got.tokens, want[:budget], (length, width, budget))

    def test_drafter_that_overflows_cannot_change_a_token(self):
        """A masked weight is 0 and 0 * NaN is NaN, so non-finite drafting rows reach the
        verification rows of their pass. The decode drops that pass and stays lossless."""
        model = _tiny_model()
        prefix = mx.array([3, 9, 17, 44], dtype=mx.int32)
        want, _ = _unsteered(model, prefix, 20)
        want_sampled, _ = _unsteered(model, prefix, 20, sampler=_sampled(41))
        # Layer 0 spoils the first pass. The last layer spoils only the draft it hands to round 2.
        for layers in ([0], [NLAYERS - 1]):
            for gain in (1e38, float("inf"), float("nan")):
                adapter = SoloSpecAdapter.load(_adapter_dir(layers=layers, gain=gain)).attach(model)
                got = decode(model, _Tok(), prefix, adapter, width=WIDTH, max_new_tokens=20, prefix_policy=1)
                self.assertEqual((got.schedule, got.tokens), ("sequential", want), (layers, gain))
                got = decode(
                    model, _Tok(), prefix, adapter, width=WIDTH, max_new_tokens=20, prefix_policy=1,
                    sampler=_sampled(41),
                )
                self.assertEqual(got.tokens, want_sampled, (layers, gain))
                with self.assertRaises(RuntimeError):
                    decode(model, _Tok(), prefix, adapter, width=WIDTH, max_new_tokens=20, prefix_policy=1, fused=True)
                self.assertIsNone(adapter.draft_from)
                adapter.detach()

    def test_trunk_that_ignores_the_steering_falls_back(self):
        """A trunk that builds its mask elsewhere would let verification rows see the block. The
        first pass notices, rolls back, and the sequential schedule takes over."""
        from mlx_lm.models import base

        model = _tiny_model()
        prefix = mx.array([3, 9, 17, 44], dtype=mx.int32)
        want, _ = _unsteered(model, prefix, 20)
        adapter = SoloSpecAdapter.load(_adapter_dir()).attach(model)

        def own_mask(self, inputs, cache=None, input_embeddings=None):
            h = self.embed_tokens(inputs) if input_embeddings is None else input_embeddings
            mask = base.create_attention_mask(h, cache[0])
            for layer, c in zip(self.layers, cache):
                h = layer(h, mask, c)
            return self.norm(h)

        with mock.patch.object(type(model.model), "__call__", own_mask):
            got = decode(model, _Tok(), prefix, adapter, width=WIDTH, max_new_tokens=20)
            self.assertEqual((got.schedule, got.tokens), ("sequential", want))
            with self.assertRaises(RuntimeError):
                decode(model, _Tok(), prefix, adapter, width=WIDTH, max_new_tokens=20, fused=True)
        self.assertIsNone(adapter.draft_from)
        self.assertNotIsInstance(model.model.layers[0].self_attn.rope, solospec._SplitRoPE)

    def test_stop_token_ends_a_fused_decode_like_an_unsteered_one(self):
        model = _tiny_model()
        prefix = mx.array([3, 9, 17, 44], dtype=mx.int32)
        free, _ = _unsteered(model, prefix, 30, stops=())
        stop = free[11]
        want, want_term = _unsteered(model, prefix, 30, stops=(stop,))
        self.assertEqual(want_term, stop)

        class Tok(_Tok):
            eos_token_id = stop

        adapter = SoloSpecAdapter.load(_adapter_dir()).attach(model)
        for policy in (None, WIDTH):
            got = decode(model, Tok(), prefix, adapter, width=WIDTH, max_new_tokens=30, prefix_policy=policy)
            self.assertEqual((got.tokens, got.terminal), (want, stop))

    def test_full_logits_request_is_scoped_to_the_decode(self):
        model = _tiny_model()
        adapter = SoloSpecAdapter.load(_adapter_dir()).attach(model)
        seen = []
        for before in (None, "0"):
            with mock.patch.dict(os.environ):
                os.environ.pop("MLX_OMARCHY_FULL_LOGITS", None)
                if before is not None:
                    os.environ["MLX_OMARCHY_FULL_LOGITS"] = before
                decode(
                    model, _Tok(), mx.array([1, 2, 3]), adapter, width=4, max_new_tokens=4,
                    on_round=lambda r: seen.append(os.environ.get("MLX_OMARCHY_FULL_LOGITS")),
                )
                self.assertEqual(os.environ.get("MLX_OMARCHY_FULL_LOGITS"), before)
        self.assertEqual(set(seen), {"1"})


@unittest.skipUnless(_HAS_MLX, "mlx + mlx_lm are not installed on this host")
class HybridGuardTest(unittest.TestCase):
    """A GatedDeltaNet trunk keeps the sequential schedule and its snapshot rollback."""

    @staticmethod
    def _hybrid():
        from mlx_lm.models import qwen3_5

        mx.random.seed(11)
        text = {
            "model_type": "qwen3_5_text", "hidden_size": HIDDEN, "intermediate_size": HIDDEN * 2,
            "num_hidden_layers": 4, "num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": HIDDEN // 2,
            "vocab_size": VOCAB, "linear_num_value_heads": 4, "linear_num_key_heads": 2,
            "linear_key_head_dim": 16, "linear_value_head_dim": 16, "full_attention_interval": 4,
        }
        return qwen3_5.Model(qwen3_5.ModelArgs.from_dict({"model_type": "qwen3_5", "text_config": text}))

    def test_unfusable_names_the_recurrent_layer_and_the_cache(self):
        model = self._hybrid()
        trunk = model.language_model.model
        self.assertIn("layer 0", solospec._unfusable(trunk, make_prompt_cache(model)))
        dense = _tiny_model()
        cache = make_prompt_cache(dense)
        self.assertIsNone(solospec._unfusable(dense.model, cache))

        class Other:
            offset = 0

        self.assertIn("Other", solospec._unfusable(dense.model, [cache[0], Other()]))
        self.assertIn("line up", solospec._unfusable(dense.model, cache[:1]))

    def test_hybrid_decode_stays_sequential_and_lossless(self):
        model = self._hybrid()
        prefix = mx.array([3, 9, 17, 44], dtype=mx.int32)
        want, _ = _unsteered(model, prefix, 20)
        adapter = SoloSpecAdapter.load(_adapter_dir(layers=[3])).attach(model)
        got = decode(model, _Tok(), prefix, adapter, width=WIDTH, max_new_tokens=20)
        self.assertEqual(got.schedule, "sequential")
        self.assertEqual(got.tokens, want)
        with self.assertRaises(ValueError):
            decode(model, _Tok(), prefix, adapter, width=WIDTH, max_new_tokens=20, fused=True)


if __name__ == "__main__":
    unittest.main()
