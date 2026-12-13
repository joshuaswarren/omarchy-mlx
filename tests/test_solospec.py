# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""SoloSpec two-pass self-speculation: exact-lossless parity vs unsteered decode.

A random LoRA drafter proposes garbage on purpose — every committed token still comes from the
frozen base's causal verification, so greedy and sampled outputs must equal the unsteered stream
bit-for-bit whatever the draft quality.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

try:
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm.models.base import create_causal_mask
    from mlx_lm.models.cache import make_prompt_cache
    from mlx_lm.models.qwen3 import Model, ModelArgs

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


def _adapter_dir(layers=NLAYERS, rank=4, extra=None):
    mx.random.seed(99)
    tmp = Path(tempfile.mkdtemp())
    tensors = {}
    for i in range(layers):
        stem = f"base_model.model.model.layers.{i}.self_attn.o_proj"
        tensors[f"{stem}.lora_A.weight"] = mx.random.normal((rank, HIDDEN)).astype(mx.float32)
        tensors[f"{stem}.lora_B.weight"] = mx.random.normal((HIDDEN, rank)).astype(mx.float32)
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
        got = decode(model, _Tok(), prefix, adapter, width=WIDTH, max_new_tokens=40)
        self.assertEqual(got.tokens, want)
        self.assertEqual(got.terminal, want_term)
        self.assertFalse(adapter.enabled)
        self.assertGreater(len(got.rounds), 0)

    def test_sampled_parity_is_bit_exact(self):
        model = _tiny_model()
        prefix = mx.array([5, 6, 7, 8, 9, 10], dtype=mx.int32)
        want, _ = _unsteered(model, prefix, 48, sampler=_sampled(41))
        adapter = SoloSpecAdapter.load(_adapter_dir()).attach(model)
        got = decode(model, _Tok(), prefix, adapter, width=WIDTH, max_new_tokens=48, sampler=_sampled(41))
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


if __name__ == "__main__":
    unittest.main()
