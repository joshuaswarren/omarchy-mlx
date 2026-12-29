# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Contract, bit-exact parity, and 32K/4 buffer-bound tests for:

1. patches/mlx-lm-0.32/mlx-lm-server-cache-sampler.patch
   - Reuses sampler callables across concurrent mlx_lm.server requests with
     matching sampling parameters when XTC is inactive so GenerationBatch._step's
     `all(s is samplers[0])` batched path fires instead of slicing and
     dispatching B separate [1, vocab] sampler graphs per token.
   - Skips tokenizer.encode("\\n") when XTC is inactive.
   - Keeps XTC requests on fresh per-request closures (apply_xtc draws a single
     scalar coin flip per call).
   - Respects MLX_OMARCHY_SERVER_CACHE_SAMPLER=0.

2. scripts/vendor/mlx_lm_qwen4_exp/models/qwen4_exp/layers.py (QSAIndexer.__call__)
   - Bounds each [B, n_heads, q_rows, step] f32 indexer score slab to
     QSAIndexer._SCORE_BYTES (64 MiB) so batched long-context prefill (32K/4)
     stays 32x below Apple Silicon's 2 GiB maxStorageBufferRange (and 2x below
     Vulkan's 128 MiB minimum) instead of throwing ValueError / generation_failed.
   - Preserves bit-exact (tok, valid) outputs against the unchunked indexer
     across B=1..4, padded/unpadded batches, single-step and multi-step key
     blocks, and with/without cache.
"""

from __future__ import annotations

import importlib.util
import math
import os
import pathlib
import subprocess
import sys
import types
import unittest
from types import SimpleNamespace

REPO = pathlib.Path(__file__).resolve().parent.parent
PATCH = REPO / "patches" / "mlx-lm-0.32" / "mlx-lm-server-cache-sampler.patch"
APPLY_SCRIPT = REPO / "scripts" / "apply-mlx-lm-patches.sh"
VENDOR_ROOT = REPO / "scripts" / "vendor" / "mlx_lm_qwen4_exp" / "models"


def _load_patched_server_helper(env_override: dict[str, str] | None = None):
    """Extract and exec the patched _make_sampler block from the patch file
    against a minimal make_sampler stub so the contract runs without requiring
    an installed mlx_lm wheel or network."""
    patch_text = PATCH.read_text(encoding="utf-8")
    added = []
    in_hunk = False
    for line in patch_text.splitlines():
        if line.startswith("@@ "):
            in_hunk = True
            continue
        if not in_hunk:
            continue
        if line.startswith("+"):
            added.append(line[1:])
        elif line.startswith(" "):
            added.append(line[1:])
    # Slice from the first helper line through the end of the patched _make_sampler hunk.
    start = next(i for i, l in enumerate(added) if l.startswith("_CACHE_SAMPLER"))
    src = "\n".join(added[start:]) + "\n"

    calls = []

    def greedy_sampler(logprobs):
        return logprobs

    def make_sampler(
        temp=0.0,
        top_p=0.0,
        min_p=0.0,
        min_tokens_to_keep=1,
        top_k=0,
        xtc_probability=0.0,
        xtc_threshold=0.1,
        xtc_special_tokens=None,
    ):
        calls.append(
            (temp, top_p, top_k, min_p, xtc_probability, xtc_threshold, xtc_special_tokens)
        )
        if temp == 0:
            return greedy_sampler

        def sampler(logprobs):
            return (logprobs, temp, top_p, top_k, min_p, xtc_probability)

        return sampler

    fake_env = dict(os.environ)
    fake_env.pop("MLX_OMARCHY_SERVER_CACHE_SAMPLER", None)
    if env_override:
        fake_env.update(env_override)

    fake_os = SimpleNamespace(environ=fake_env)
    ns = {
        "os": fake_os,
        "Dict": dict,
        "Tuple": tuple,
        "Any": object,
        "make_sampler": make_sampler,
    }
    exec(compile(src, str(PATCH), "exec"), ns)
    return ns, calls, greedy_sampler


def _args(
    temperature=0.6,
    top_p=0.95,
    top_k=20,
    min_p=0.0,
    xtc_probability=0.0,
    xtc_threshold=0.1,
):
    return SimpleNamespace(
        sampling=SimpleNamespace(
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            xtc_probability=xtc_probability,
            xtc_threshold=xtc_threshold,
        )
    )


class _CountingTokenizer:
    def __init__(self):
        self.encode_calls = 0
        self.eos_token_ids = [2]

    def encode(self, text):
        self.encode_calls += 1
        return [198]


class ServerSamplerCacheContract(unittest.TestCase):
    def test_patch_wired_into_apply_script(self):
        self.assertTrue(PATCH.is_file())
        script = APPLY_SCRIPT.read_text(encoding="utf-8")
        self.assertIn("mlx-lm-server-cache-sampler.patch", script)

    def test_matching_non_xtc_requests_share_exact_sampler_and_skip_encode(self):
        ns, calls, _ = _load_patched_server_helper()
        tok = _CountingTokenizer()
        s1 = ns["_make_sampler"](_args(0.6, 0.95, 20, 0.0), tok)
        s2 = ns["_make_sampler"](_args(0.6, 0.95, 20, 0.0), tok)
        self.assertIs(s1, s2)
        self.assertEqual(len(calls), 1)
        self.assertEqual(tok.encode_calls, 0)

    def test_inactive_top_p_and_top_k_canonicalize_to_same_entry(self):
        ns, calls, _ = _load_patched_server_helper()
        tok = _CountingTokenizer()
        s1 = ns["_make_sampler"](_args(0.7, top_p=1.0, top_k=0), tok)
        s2 = ns["_make_sampler"](_args(0.7, top_p=0.0, top_k=-5), tok)
        self.assertIs(s1, s2)
        self.assertEqual(len(calls), 1)

    def test_distinct_params_return_distinct_samplers(self):
        ns, calls, _ = _load_patched_server_helper()
        tok = _CountingTokenizer()
        s1 = ns["_make_sampler"](_args(0.6, 0.95, 20, 0.0), tok)
        s2 = ns["_make_sampler"](_args(0.8, 0.95, 20, 0.0), tok)
        s3 = ns["_make_sampler"](_args(0.6, 0.90, 20, 0.0), tok)
        s4 = ns["_make_sampler"](_args(0.6, 0.95, 40, 0.0), tok)
        s5 = ns["_make_sampler"](_args(0.6, 0.95, 20, 0.05), tok)
        self.assertEqual(len({id(s) for s in (s1, s2, s3, s4, s5)}), 5)
        self.assertEqual(len(calls), 5)

    def test_greedy_returns_shared_greedy_sampler_without_encode(self):
        ns, calls, greedy = _load_patched_server_helper()
        tok = _CountingTokenizer()
        s1 = ns["_make_sampler"](_args(0.0, 0.95, 20, 0.0), tok)
        s2 = ns["_make_sampler"](_args(0.0, 1.0, 0, 0.0), tok)
        self.assertIs(s1, greedy)
        self.assertIs(s2, greedy)
        self.assertEqual(tok.encode_calls, 0)

    def test_xtc_requests_stay_uncached_for_independent_coin_flips(self):
        ns, calls, _ = _load_patched_server_helper()
        tok = _CountingTokenizer()
        s1 = ns["_make_sampler"](_args(0.7, 0.95, 20, 0.0, xtc_probability=0.5), tok)
        s2 = ns["_make_sampler"](_args(0.7, 0.95, 20, 0.0, xtc_probability=0.5), tok)
        self.assertIsNot(s1, s2)
        self.assertEqual(tok.encode_calls, 2)
        self.assertEqual(calls[0][6], [198, 2])

    def test_cache_is_bounded_and_ignores_nan(self):
        ns, _, _ = _load_patched_server_helper()
        tok = _CountingTokenizer()
        for i in range(160):
            ns["_make_sampler"](_args(temperature=0.1 + i * 0.01), tok)
        self.assertLessEqual(len(ns["_SAMPLER_CACHE"]), ns["_SAMPLER_CACHE_MAX"])
        before = len(ns["_SAMPLER_CACHE"])
        ns["_make_sampler"](_args(temperature=float("nan")), tok)
        self.assertEqual(len(ns["_SAMPLER_CACHE"]), before)

    def test_kill_switch_restores_fresh_closures(self):
        ns, calls, _ = _load_patched_server_helper(
            {"MLX_OMARCHY_SERVER_CACHE_SAMPLER": "0"}
        )
        tok = _CountingTokenizer()
        s1 = ns["_make_sampler"](_args(0.6, 0.95, 20, 0.0), tok)
        s2 = ns["_make_sampler"](_args(0.6, 0.95, 20, 0.0), tok)
        self.assertIsNot(s1, s2)
        self.assertEqual(len(calls), 2)
        self.assertEqual(tok.encode_calls, 2)


def _try_import_mlx():
    try:
        import mlx.core as mx
        import mlx.nn as nn
        # Probe that a device is usable (CPU or Vulkan).
        _ = mx.zeros((1,), dtype=mx.float32).item()
        return mx, nn
    except Exception:
        return None, None


def _load_vendored_qwen4_layers():
    """Load scripts/vendor/mlx_lm_qwen4_exp/models/qwen4_exp/layers.py using real
    mlx.core / mlx.nn and lightweight stubs for unrelated mlx_lm.models helpers."""
    saved = {}
    stub_names = [
        "mlx_lm",
        "mlx_lm.models",
        "mlx_lm.models.base",
        "mlx_lm.models.switch_layers",
        "mlx_lm.models.gated_delta",
        "mlx_lm.models.qwen4_exp",
        "mlx_lm.models.qwen4_exp.config",
        "mlx_lm.models.qwen4_exp._sparse_attention",
        "mlx_lm.models.qwen4_exp.layers",
    ]
    for name in stub_names:
        if name in sys.modules:
            saved[name] = sys.modules[name]

    import dataclasses

    mlx_lm_pkg = types.ModuleType("mlx_lm")
    models_pkg = types.ModuleType("mlx_lm.models")
    models_pkg.__path__ = [str(VENDOR_ROOT)]
    base = types.ModuleType("mlx_lm.models.base")

    class BaseModelArgs:
        @classmethod
        def from_dict(cls, params):
            fields = {f.name for f in dataclasses.fields(cls)}
            return cls(**{k: v for k, v in params.items() if k in fields})

    base.BaseModelArgs = BaseModelArgs
    base.scaled_dot_product_attention = lambda *a, **k: None
    base.quantized_scaled_dot_product_attention = base.scaled_dot_product_attention
    switch = types.ModuleType("mlx_lm.models.switch_layers")
    switch.SwitchGLU = type("SwitchGLU", (), {})
    gated = types.ModuleType("mlx_lm.models.gated_delta")
    gated.gated_delta_update = lambda *a, **k: None

    sys.modules["mlx_lm"] = mlx_lm_pkg
    sys.modules["mlx_lm.models"] = models_pkg
    sys.modules["mlx_lm.models.base"] = base
    sys.modules["mlx_lm.models.switch_layers"] = switch
    sys.modules["mlx_lm.models.gated_delta"] = gated

    q4_pkg = types.ModuleType("mlx_lm.models.qwen4_exp")
    q4_pkg.__path__ = [str(VENDOR_ROOT / "qwen4_exp")]
    sys.modules["mlx_lm.models.qwen4_exp"] = q4_pkg

    def load_mod(mod_name: str, file_path: pathlib.Path):
        spec = importlib.util.spec_from_file_location(mod_name, file_path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
        return mod

    cfg_mod = load_mod("mlx_lm.models.qwen4_exp.config", VENDOR_ROOT / "qwen4_exp" / "config.py")
    load_mod(
        "mlx_lm.models.qwen4_exp._sparse_attention",
        VENDOR_ROOT / "qwen4_exp" / "_sparse_attention.py",
    )
    layers_mod = load_mod(
        "mlx_lm.models.qwen4_exp.layers", VENDOR_ROOT / "qwen4_exp" / "layers.py"
    )

    def cleanup():
        for name in stub_names:
            sys.modules.pop(name, None)
        sys.modules.update(saved)

    return cfg_mod, layers_mod, cleanup


def _make_text_args(TextArgs, *, n_heads=8, head_dim=32, budget=32, compress_ratio=4):
    return TextArgs(
        hidden_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=head_dim,
        vocab_size=128,
        rms_norm_eps=1e-5,
        rope_parameters={"rope_theta": 10000.0},
        eos_token_id=1,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        hc_count=2,
        hc_lowrank=4,
        indexer_n_heads=n_heads,
        indexer_kv_heads=1,
        indexer_head_dim=head_dim,
        indexer_budget=budget,
        indexer_compress_ratio=compress_ratio,
        ngram_size=3,
        heads_per_ngram=2,
        ngram_vocab_size_base=64,
        ple_embed_dim=8,
        ple_layer_ids=[],
    )


class _DummyIndexerCache:
    def __init__(self, mx, B: int, init_len: int, head_dim: int, left_padding=None):
        self.mx = mx
        self.offset = init_len
        self.left_padding = left_padding
        self.keys = mx.random.normal((B, 1, init_len, head_dim)).astype(mx.bfloat16)
        self.values = mx.random.normal((B, 1, init_len, head_dim)).astype(mx.bfloat16)

    def clone(self):
        c = _DummyIndexerCache.__new__(_DummyIndexerCache)
        c.mx = self.mx
        c.offset = self.offset
        c.left_padding = (
            self.mx.array(self.left_padding) if self.left_padding is not None else None
        )
        c.keys = self.mx.array(self.keys)
        c.values = self.mx.array(self.values)
        return c

    def update_and_fetch(self, k, v):
        self.keys = self.mx.concatenate([self.keys, k], axis=2)
        self.values = self.mx.concatenate([self.values, v], axis=2)
        return self.keys, self.values


class QSAIndexerTilingContract(unittest.TestCase):
    def setUp(self):
        self.mx, self.nn = _try_import_mlx()
        if self.mx is None:
            self.skipTest("usable mlx.core device unavailable")
        self.cfg_mod, self.layers_mod, self._cleanup = _load_vendored_qwen4_layers()
        self.addCleanup(self._cleanup)

    def test_tiling_math_bounds_32k4_to_64mib(self):
        # At 32K/4 (B=4, H=16, S=2048, n_blocks=4096), unchunked scores is
        # 4 * 16 * 2048 * 4096 * 4 = 2,147,483,648 bytes (> 2 GiB maxStorageBufferRange).
        # With _SCORE_BYTES = 64 MiB, every slab is <= 64 MiB.
        budget = self.layers_mod.QSAIndexer._SCORE_BYTES
        self.assertEqual(budget, 64 * 1024 * 1024)
        for B, H, S, n_blocks, k in [
            (4, 16, 2048, 4096, 512),
            (4, 32, 2048, 4096, 512),
            (4, 64, 512, 8192, 512),
            (8, 32, 2048, 8192, 512),
        ]:
            step = max(self.layers_mod._TOPK_KEY_BLOCK, k)
            col_span = min(step, n_blocks)
            if 4 * B * H * col_span > budget:
                step = max(k, budget // max(1, 4 * B * H))
                col_span = min(step, n_blocks)
            q_step = max(1, budget // max(1, 4 * B * H * col_span))
            slab_bytes = 4 * B * H * min(q_step, S) * col_span
            self.assertLessEqual(slab_bytes, budget, (B, H, S, n_blocks, slab_bytes))

    def test_query_tiled_matches_unchunked_bit_exact(self):
        mx = self.mx
        QSAIndexer = self.layers_mod.QSAIndexer
        mx.random.seed(42)
        args = _make_text_args(
            self.cfg_mod.TextArgs, n_heads=8, head_dim=32, budget=32, compress_ratio=4
        )
        indexer = QSAIndexer(args)
        mx.eval(indexer.parameters())

        # Case 1: unpadded cache, single key-block step (n_blocks <= step, exercises kb_single)
        B, S, init_len = 4, 37, 160
        x = mx.random.normal((B, S, args.hidden_size)).astype(mx.bfloat16)
        c_ref = _DummyIndexerCache(mx, B, init_len, args.indexer_head_dim)
        c_tiled = c_ref.clone()
        mx.eval(x, c_ref.keys, c_ref.values, c_tiled.keys, c_tiled.values)

        old_budget = QSAIndexer._SCORE_BYTES
        try:
            QSAIndexer._SCORE_BYTES = 1 << 30  # force unchunked reference
            tok_ref, valid_ref = indexer(x, c_ref)
            mx.eval(tok_ref, valid_ref)

            # Force q_step = 7 (6 tiles across S=37) with exact same key-block step.
            QSAIndexer._SCORE_BYTES = 4 * B * args.indexer_n_heads * 7 * ((init_len + S) // 4)
            tok_tiled, valid_tiled = indexer(x, c_tiled)
            mx.eval(tok_tiled, valid_tiled)
        finally:
            QSAIndexer._SCORE_BYTES = old_budget

        self.assertTrue(mx.array_equal(tok_ref, tok_tiled).item())
        self.assertTrue(mx.array_equal(valid_ref, valid_tiled).item())

        # Case 2: left-padded batch with array offsets and multi-step key blocks
        pad = mx.array([0, 7, 13, 3], dtype=mx.int32)
        c_ref2 = _DummyIndexerCache(mx, B, init_len, args.indexer_head_dim, left_padding=pad)
        c_ref2.offset = mx.array([init_len - int(p) for p in pad.tolist()], dtype=mx.int32)
        c_tiled2 = c_ref2.clone()
        c_tiled2.offset = mx.array(c_ref2.offset)
        mx.eval(c_ref2.keys, c_ref2.values, c_tiled2.keys, c_tiled2.values)

        old_key_block = self.layers_mod._TOPK_KEY_BLOCK
        try:
            self.layers_mod._TOPK_KEY_BLOCK = 16  # 49 blocks -> 4 key-block steps
            QSAIndexer._SCORE_BYTES = 1 << 30
            tok_ref2, valid_ref2 = indexer(x, c_ref2)
            mx.eval(tok_ref2, valid_ref2)

            QSAIndexer._SCORE_BYTES = 4 * B * args.indexer_n_heads * 9 * 16
            tok_tiled2, valid_tiled2 = indexer(x, c_tiled2)
            mx.eval(tok_tiled2, valid_tiled2)
        finally:
            self.layers_mod._TOPK_KEY_BLOCK = old_key_block
            QSAIndexer._SCORE_BYTES = old_budget

        self.assertTrue(mx.array_equal(tok_ref2, tok_tiled2).item())
        self.assertTrue(mx.array_equal(valid_ref2, valid_tiled2).item())

        # Case 3: cache=None (prompt-only path)
        x_nocache = mx.random.normal((2, 96, args.hidden_size)).astype(mx.bfloat16)
        mx.eval(x_nocache)
        try:
            QSAIndexer._SCORE_BYTES = 1 << 30
            tok_ref3, valid_ref3 = indexer(x_nocache, None)
            mx.eval(tok_ref3, valid_ref3)

            QSAIndexer._SCORE_BYTES = 4 * 2 * args.indexer_n_heads * 11 * 24
            tok_tiled3, valid_tiled3 = indexer(x_nocache, None)
            mx.eval(tok_tiled3, valid_tiled3)
        finally:
            QSAIndexer._SCORE_BYTES = old_budget

        self.assertTrue(mx.array_equal(tok_ref3, tok_tiled3).item())
        self.assertTrue(mx.array_equal(valid_ref3, valid_tiled3).item())


if __name__ == "__main__":
    unittest.main()
