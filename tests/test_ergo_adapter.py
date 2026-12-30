"""Amazon Ergo adapter tests (CPU): logits against transformers ErgoForCausalLM on tiny random weights.

fixtures/ergo/ergo_tiny_reference.json holds the fp32 logits transformers computes from the bf16-layout checkpoint of
fixtures/ergo/weights.py (regenerate with fixtures/ergo/generate_fixture.py). The tests rebuild the same weights and load
them through the class in the Ergo-bf16 layout and in the packed MXFP4 layout of Amazon-FMR/Ergo, then compare every
position, one-shot and through the KV caches past the sliding window. It is not a model-quality test.
"""

import importlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).resolve().parent / "fixtures" / "ergo"
for path in (REPO / "serve", FIXTURES):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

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


REFERENCE = json.loads((FIXTURES / "ergo_tiny_reference.json").read_text())
LOGITS = np.array(REFERENCE["logits"], dtype=np.float32)
IDS = mx.array(REFERENCE["ids"])[None]
MAX_ABS = 1e-4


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


def _incremental(model, prefill):
    cache = model.make_cache()
    out = [model(IDS[:, :prefill], cache=cache)[0]]
    for t in range(prefill, IDS.shape[1]):
        out.append(model(IDS[:, t : t + 1], cache=cache)[0])
    return np.array(mx.concatenate(out, axis=0))


class ErgoLogitsTests(unittest.TestCase):
    def test_reference_inputs_match_the_weights(self):
        self.assertEqual(REFERENCE["ids"], weights.make_weights()[2].tolist())

    def test_one_shot_logits_match_transformers(self):
        got = np.array(_dense_model()(IDS)[0])
        np.testing.assert_allclose(got, LOGITS, atol=MAX_ABS, rtol=0)

    def test_cached_decode_past_the_window_matches_transformers(self):
        # 24 tokens against a window of 8: the sliding layers rotate their cache, the global layers keep everything.
        model = _dense_model()
        for prefill in (1, 5, 11):
            np.testing.assert_allclose(_incremental(model, prefill), LOGITS, atol=MAX_ABS, rtol=0, err_msg=f"{prefill=}")

    def _check_packed(self, state, quantization_config, mode, bits, f8_keys=()):
        from mlx_lm.utils import load_model

        _module()
        with tempfile.TemporaryDirectory() as tmp:
            weights.write_safetensors(f"{tmp}/model.safetensors", state, f8_keys)
            Path(tmp, "config.json").write_text(json.dumps({**weights.CONFIG, "quantization_config": quantization_config}))
            model, _ = load_model(Path(tmp))
        fc1 = model.model.layers[1].mlp.switch_mlp.fc1
        self.assertEqual((type(fc1).__name__, fc1.mode, fc1.bits, fc1.group_size), ("QuantizedSwitchLinear", mode, bits, 32))
        self.assertEqual(model.model.layers[1].self_attn.qkv_proj.weight.dtype, mx.float32)
        np.testing.assert_allclose(np.array(model(IDS)[0]), LOGITS, atol=MAX_ABS, rtol=0)
        np.testing.assert_allclose(_incremental(model, 5), LOGITS, atol=MAX_ABS, rtol=0)

    def test_mxfp4_checkpoint_loads_packed_and_matches(self):
        _, mxfp4, _ = weights.make_weights()
        self._check_packed(mxfp4, {"quant_method": "mxfp4"}, "mxfp4", 4)

    def test_mxfp8_checkpoint_loads_packed_and_matches(self):
        mxfp8 = weights.to_mxfp8(weights.make_weights()[1])
        f8 = {k for k in mxfp8 if f"{k}_scale" in mxfp8}
        config = {"quant_method": "mxfp8", "activation_scheme": "dynamic", "weight_block_size": [1, 32]}
        self._check_packed(mxfp8, config, "mxfp8", 8, f8)

    def test_sanitize_passes_converted_weights_through(self):
        from mlx.utils import tree_flatten

        model = _dense_model()
        converted = dict(tree_flatten(model.parameters()))
        self.assertEqual(model.sanitize(converted).keys(), converted.keys())

    def _split(self, rank, prune):
        from unittest import mock

        model = _dense_model()

        class Group:
            def rank(self):
                return rank

            def size(self):
                return 2

        with mock.patch.dict("os.environ", {"MLX_OMARCHY_PIPELINE_PRUNE": "1" if prune else "0"}):
            model.model.pipeline(Group())  # even split: rank 0 runs layers 4-7, rank 1 layers 0-3
        return model

    def test_pipeline_split_keeps_the_layer_numbers(self):
        model = self._split(0, prune=False)
        self.assertEqual([model.args.is_sliding(i) for i in range(4, 8)], [layer.self_attn.is_sliding for layer in model.layers])
        self.assertEqual(len(model.make_cache()), 4)
        self.assertIsInstance(model.make_cache()[-1], importlib.import_module("mlx_lm.models.cache").KVCache)
        self.assertEqual(model.model.embed_tokens.weight.shape, (128, 64))

    def test_pruning_drops_only_the_tensors_a_rank_never_reads(self):
        from mlx.utils import tree_flatten

        last = dict(tree_flatten(self._split(0, prune=True).parameters()))
        self.assertIn("lm_head.weight", last)
        self.assertIn("model.norm.weight", last)
        self.assertNotIn("model.embed_tokens.weight", last)
        first = self._split(1, prune=True)
        names = dict(tree_flatten(first.parameters()))
        self.assertIn("model.embed_tokens.weight", names)
        self.assertNotIn("model.norm.weight", names)
        self.assertEqual(names["lm_head.weight"].dtype, mx.uint8)
        with self.assertRaises(RuntimeError):
            first.lm_head(mx.zeros((1, 64)))
        unpruned = dict(tree_flatten(self._split(1, prune=False).parameters()))
        self.assertIn("model.norm.weight", unpruned)
        self.assertEqual(unpruned["lm_head.weight"].dtype, mx.float32)

    def test_pruned_pipeline_skips_redundant_hidden_all_gather(self):
        from unittest import mock

        r1 = self._split(1, prune=True)
        r0 = self._split(0, prune=True)
        r1.lm_head = lambda h: h
        sent = {}
        gathers = []

        def fake_send(x, dst):
            sent[dst] = x
            return x

        def fake_recv_like(x, src):
            return sent[0]

        def fake_all_gather(x):
            gathers.append(x.shape)
            return x

        with mock.patch.object(mx.distributed, "send", fake_send), \
                mock.patch.object(mx.distributed, "recv_like", fake_recv_like), \
                mock.patch.object(mx.distributed, "all_gather", fake_all_gather):
            mx.eval(r1(IDS))
            got = np.array(r0(IDS)[0])
        self.assertEqual(gathers, [])
        np.testing.assert_allclose(got, LOGITS, atol=MAX_ABS, rtol=0)

        # Opt-out env restores hidden-state all_gather when explicitly requested.
        class Group:
            def __init__(self, r):
                self._r = r
            def rank(self):
                return self._r
            def size(self):
                return 2

        m_opt = _dense_model()
        with mock.patch.dict("os.environ", {"MLX_OMARCHY_PIPELINE_PRUNE": "1", "MLX_OMARCHY_PIPELINE_GATHER": "1"}):
            m_opt.model.pipeline(Group(0))
        with mock.patch.object(mx.distributed, "recv_like", fake_recv_like), \
                mock.patch.object(mx.distributed, "all_gather", fake_all_gather):
            mx.eval(m_opt(IDS))
        self.assertEqual(len(gathers), 1)


class RegistrationTests(unittest.TestCase):
    def test_register_is_idempotent(self):
        mlx_omarchy_ergo.register()
        self.assertTrue(mlx_omarchy_ergo.is_registered())
        self.assertFalse(mlx_omarchy_ergo.register())

    def test_unknown_routing_is_refused(self):
        module = _module()
        with self.assertRaises(ValueError):
            module.ModelArgs.from_dict({**weights.CONFIG, "moe_routing_method": "softmax_topk"})


class ExpertStreamingTests(unittest.TestCase):
    def _check(self, state, method, f8_keys=()):
        from mlx.utils import tree_flatten
        from mlx_lm.utils import load_model

        from mlx_omarchy_ergo.stream import stream_experts

        _module()
        with tempfile.TemporaryDirectory() as tmp:
            path = weights.write_checkpoint(tmp, state, method, f8_keys)
            resident, _ = load_model(path)
            model, _ = load_model(path, lazy=True)
            # a cache of three experts' fc1 or fc2 forces evictions: each step needs 2 experts x 2 tensors per layer
            one = resident.model.layers[1].mlp.switch_mlp.fc1
            per = (one.weight.nbytes + one.scales.nbytes) // weights.CONFIG["num_experts"]
            store = stream_experts(model, path, set(range(2, 8)), cache_bytes=3 * per)
            mx.eval(model.parameters())
            held = dict(tree_flatten(model.parameters()))
            self.assertEqual(held["model.layers.5.mlp.switch_mlp.switch.fc1.weight"].shape[0], 0)
            self.assertEqual(held["model.layers.1.mlp.switch_mlp.fc1.weight"].shape[0], weights.CONFIG["num_experts"])
            np.testing.assert_array_equal(np.array(model(IDS)), np.array(resident(IDS)))
            np.testing.assert_array_equal(_incremental(model, 5), _incremental(resident, 5))
        self.assertGreater(store.misses, 0)
        self.assertLessEqual(store.held, 3 * per)
        self.assertEqual(store.read_bytes, store.misses * per)

    def test_streamed_mxfp4_layers_match_resident_layers_exactly(self):
        self._check(weights.make_weights()[1], "mxfp4")

    def test_streamed_mxfp8_layers_match_resident_layers_exactly(self):
        mxfp8 = weights.to_mxfp8(weights.make_weights()[1])
        self._check(mxfp8, "mxfp8", {k for k in mxfp8 if f"{k}_scale" in mxfp8})

    def test_pressure_eviction_preserves_mxfp4_logits_with_one_expert_waves(self):
        from mlx_lm.utils import load_model
        from mlx_omarchy_ergo.stream import stream_experts

        from omarchy_mlx.expert_pressure import ExpertPressure, Headroom
        from scripts.bench_expert_eviction import model_identity

        _module()
        with tempfile.TemporaryDirectory() as tmp:
            path = weights.write_checkpoint(tmp, weights.make_weights()[1], "mxfp4")
            resident, _ = load_model(path)
            model, _ = load_model(path, lazy=True)
            # A cold row, its upload and stack fit in 8 KiB, but two don't.
            pressure = ExpertPressure(lambda: Headroom(65536, 8192), unified_memory=True)
            store = stream_experts(model, path, set(range(8)), cache_bytes=65536,
                                   host_cache_bytes=32768, pressure=pressure, wave_size=2)
            try:
                mx.eval(model.parameters())
                np.testing.assert_array_equal(_incremental(model, 5), _incremental(resident, 5))
                self.assertEqual(store.stats.wave_reductions, 1)
                self.assertGreater(store.stats.pressure_gpu_evictions, 0)
                self.assertGreater(store.stats.pressure_host_evictions, 0)
                self.assertLessEqual(store.gpu_held, store.host_held)
                self.assertLessEqual(store.host_held, 32768)
                store.cache.assert_invariants()
                identity = model_identity(model, store, path, hash_weights=True)
                self.assertEqual(identity["routed_parameters"], 7 * 8 * 2 * 64 * 32)
                self.assertEqual(identity["quantization"], ["mxfp4"])
            finally:
                store.close()

    def test_a_cache_that_holds_everything_reads_each_expert_once(self):
        from mlx_lm.utils import load_model

        from mlx_omarchy_ergo.stream import stream_experts

        _module()
        with tempfile.TemporaryDirectory() as tmp:
            path = weights.write_checkpoint(tmp, weights.make_weights()[1], "mxfp4")
            model, _ = load_model(path, lazy=True)
            store = stream_experts(model, path, set(range(8)), cache_bytes=1 << 30)
            mx.eval(model(IDS))
            first = store.misses
            mx.eval(model(IDS))
        self.assertEqual(store.misses, first)
        self.assertGreater(store.hits, 0)

    def test_the_cache_evicts_the_least_recently_used_expert(self):
        from mlx_omarchy_ergo.stream import ExpertStore

        with tempfile.TemporaryDirectory() as tmp:
            path = weights.write_checkpoint(tmp, weights.make_weights()[1], "mxfp4")
            probe = ExpertStore(path, 1 << 30)
            per = sum(a.nbytes for a in probe.get(1, "fc1", 0))
            store = ExpertStore(path, 2 * per)
            for expert in (0, 1, 0, 2):
                store.get(1, "fc1", expert)
            self.assertEqual(list(store.cache), [(1, "fc1", 0), (1, "fc1", 2)])
            np.testing.assert_array_equal(np.array(store.get(1, "fc1", 2)[0]), np.array(probe.get(1, "fc1", 2)[0]))


class IntegrationTests(unittest.TestCase):
    def test_a_head_swapped_for_a_function_is_called_with_the_hidden_state(self):
        # omarchy-cluster's _share_token replaces lm_head with a plain function on every rank but 0
        model = _dense_model()
        seen = []
        model.lm_head = lambda h: seen.append(h.dtype) or mx.zeros((*h.shape[:-1], 128))
        mx.eval(model(IDS))
        self.assertEqual(seen, [mx.float32])

    def test_converted_packed_experts_reload(self):
        from mlx.utils import tree_flatten
        from mlx_lm.utils import load_model

        module = _module()
        mxfp8 = weights.to_mxfp8(weights.make_weights()[1])
        for state, method, f8 in ((weights.make_weights()[1], "mxfp4", ()), (mxfp8, "mxfp8", {k for k in mxfp8 if f"{k}_scale" in mxfp8})):
            with tempfile.TemporaryDirectory() as tmp:
                model, _ = load_model(weights.write_checkpoint(tmp, state, method, f8))
            converted = dict(tree_flatten(model.parameters()))
            fresh = module.Model(module.ModelArgs.from_dict(weights.CONFIG))
            fresh.load_weights(list(fresh.sanitize(converted).items()), strict=True)
            np.testing.assert_array_equal(np.array(fresh(IDS)), np.array(model(IDS)), err_msg=method)

    def test_the_runner_streams_every_moe_layer_and_generates(self):
        import contextlib
        import io

        from mlx_omarchy_ergo import run

        with tempfile.TemporaryDirectory() as tmp:
            path = weights.write_tokenizer(weights.write_checkpoint(tmp, weights.make_weights()[1], "mxfp4"))
            model, _, store = run.load(path, "all", 0.001)
            kinds = [type(layer.mlp.switch_mlp).__name__ for layer in model.model.layers[1:]]
            self.assertEqual(kinds, ["StreamedSwitchMLP"] * 7)
            self.assertIsNotNone(store)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                run.main([str(path), "--raw", "--prompt", "t15 t19 t27", "--max-tokens", "4", "--temp", "0",
                          "--stream-gb", "0.001"])
        self.assertIn("generated 4 tok", out.getvalue())
        self.assertRegex(out.getvalue(), r"^provenance: mlx ")
        self.assertRegex(out.getvalue(), r"expert cache: \d+ hits, [1-9]\d* misses")

    def test_the_runner_refuses_a_checkpoint_with_a_missing_shard(self):
        from mlx_omarchy_ergo import run

        with tempfile.TemporaryDirectory() as tmp:
            path = weights.write_checkpoint(tmp, weights.make_weights()[1], "mxfp4")
            (path / "model-00000.safetensors").unlink()  # embedding, norm and head
            for stream in ("all", "none"):
                with self.assertRaises(ValueError, msg=stream):
                    run.load(path, stream, 0.001)

    def test_a_reply_shows_the_reasoning_then_returns_the_answer_alone(self):
        from types import SimpleNamespace
        from unittest import mock

        from mlx_omarchy_ergo import run

        pieces = ["17 * 23", " is 391.<ctrl2>It", " is 391."]
        fake = lambda *a, **k: (SimpleNamespace(text=t) for t in pieces)  # noqa: E731
        shown = []
        with mock.patch("mlx_lm.generate.stream_generate", fake):
            answer, last = run.reply(None, None, [1], 8, None, shown.append)
        self.assertEqual(answer, "It is 391.")
        self.assertEqual("".join(shown), "17 * 23 is 391.\n\nIt is 391.")
        self.assertEqual(last.text, " is 391.")

    def test_chat_sends_each_answer_back_without_its_reasoning(self):
        import contextlib
        import io
        from types import SimpleNamespace
        from unittest import mock

        from mlx_lm.tokenizer_utils import load as load_tokenizer

        from mlx_omarchy_ergo import run

        with tempfile.TemporaryDirectory() as tmp:
            tokenizer = load_tokenizer(weights.write_tokenizer(Path(tmp)), eos_token_ids=[1, 10])
        prompts = []

        def stream(model, tok, prompt, **kwargs):
            prompts.append(prompt)
            stats = dict(prompt_tokens=len(prompt), prompt_tps=1.0, generation_tokens=2, generation_tps=1.0, peak_memory=0)
            return (SimpleNamespace(text=text, **stats) for text in ["t20<ctrl2>", "t21"])

        lines = ["t15 t19", "t27"]

        def ask(_):
            if not lines:
                raise EOFError
            return lines.pop(0)

        with mock.patch.object(run, "load", lambda *a: (None, tokenizer, None)), \
                mock.patch("mlx_lm.generate.stream_generate", stream), mock.patch("builtins.input", ask), \
                contextlib.redirect_stdout(io.StringIO()):
            run.main(["unused", "--chat"])
        first = "User <ctrl0> t15 t19 <ctrl100> Assistant <ctrl0> <ctrl1>".split()
        second = first + "<ctrl2> t21 <ctrl100> User <ctrl0> t27 <ctrl100> Assistant <ctrl0> <ctrl1>".split()
        self.assertEqual([tokenizer.convert_ids_to_tokens(p) for p in prompts], [first, second])

    def test_large_embed_and_lm_head_stay_within_binding_limit_and_match_logits(self):
        from unittest import mock

        model = _dense_model()
        # Fixture embed_tokens and lm_head are 128 x 64 x 4 = 32768 bytes each; force chunking at 8192 bytes.
        with mock.patch.dict("os.environ", {"MLX_ERGO_MAX_BINDING_BYTES": "8192"}):
            got = np.array(model(IDS)[0])
        self.assertEqual(type(model.model.embed_tokens).__name__, "_ChunkedEmbedding")
        self.assertGreater(len(model.model.embed_tokens.slices), 1)
        for sl in model.model.embed_tokens.slices:
            self.assertLessEqual(sl.nbytes, 8192)
        self.assertEqual(type(model.lm_head).__name__, "_ChunkedLinear")
        self.assertGreater(len(model.lm_head.slices), 1)
        for sl in model.lm_head.slices:
            self.assertLessEqual(sl.nbytes, 8192)
        np.testing.assert_allclose(got, LOGITS, atol=MAX_ABS, rtol=0)

        # Also verify bfloat16 lm_head detachment preserves dtype and exact parity.
        model_bf16 = _dense_model()
        model_bf16.lm_head.weight = model_bf16.lm_head.weight.astype(mx.bfloat16)
        mx.eval(model_bf16.parameters())
        want_bf16 = model_bf16(IDS)[0]
        with mock.patch.dict("os.environ", {"MLX_ERGO_MAX_BINDING_BYTES": "4096"}):
            got_bf16 = model_bf16(IDS)[0]
        self.assertEqual(type(model_bf16.lm_head).__name__, "_ChunkedLinear")
        self.assertTrue(all(sl.dtype == mx.bfloat16 and sl.nbytes <= 4096 for sl in model_bf16.lm_head.slices))
        self.assertTrue(mx.array_equal(got_bf16, want_bf16).item())

    def test_large_switch_mlp_chunks_into_expert_banks_and_matches_exact(self):
        from unittest import mock

        from mlx_lm.models.switch_layers import SwitchMLP
        from mlx_lm.utils import load_model

        module = _module()
        # 1. Unquantized SwitchMLP (both multi-token prefill and single-token cached decode).
        model = _dense_model()
        with mock.patch.dict("os.environ", {"MLX_ERGO_MAX_BINDING_BYTES": "8192"}):
            got_prefill = np.array(model(IDS)[0])
            got_inc = _incremental(model, 5)
        smlp = model.model.layers[1].mlp.switch_mlp
        self.assertEqual(type(smlp).__name__, "_ChunkedSwitchMLP")
        self.assertGreater(len(smlp.fc1_banks), 1)
        for b1, b2 in zip(smlp.fc1_banks, smlp.fc2_banks):
            self.assertLessEqual(b1.weight.nbytes, 8192)
            self.assertLessEqual(b2.weight.nbytes, 8192)
        np.testing.assert_allclose(got_prefill, LOGITS, atol=MAX_ABS, rtol=0)
        np.testing.assert_allclose(got_inc, LOGITS, atol=MAX_ABS, rtol=0)

        # 2. Packed MXFP4 QuantizedSwitchLinear: exact match for prefill and decode.
        with tempfile.TemporaryDirectory() as tmp:
            path = weights.write_checkpoint(tmp, weights.make_weights()[1], "mxfp4")
            ref, _ = load_model(path)
            chunked, _ = load_model(path)
        limit = ref.model.layers[1].mlp.switch_mlp.fc1.weight.nbytes // 2
        with mock.patch.dict("os.environ", {"MLX_ERGO_MAX_BINDING_BYTES": str(limit)}):
            np.testing.assert_array_equal(np.array(chunked(IDS)), np.array(ref(IDS)))
            np.testing.assert_array_equal(_incremental(chunked, 5), _incremental(ref, 5))
        csmlp = chunked.model.layers[1].mlp.switch_mlp
        self.assertEqual(type(csmlp).__name__, "_ChunkedSwitchMLP")
        self.assertGreater(len(csmlp.fc1_banks), 1)
        self.assertTrue(all(b.weight.nbytes <= limit for b in csmlp.fc1_banks + csmlp.fc2_banks))

        # 3. Direct affine Q2/Q3(f16)/Q4 QuantizedSwitchLinear parity (1-token decode + multi-token prefill).
        rng = mx.random.key(7)
        for bits, gs, scale_dt in ((4, 64, mx.bfloat16), (2, 64, mx.bfloat16), (3, 64, mx.float16)):
            raw = SwitchMLP(64, 64, 16, activation=module._relu2)
            raw.fc1.weight = mx.random.normal((16, 64, 64), key=rng).astype(scale_dt) * 0.1
            raw.fc2.weight = mx.random.normal((16, 64, 64), key=rng).astype(scale_dt) * 0.1
            q_smlp = SwitchMLP(64, 64, 16, activation=module._relu2)
            q_smlp.fc1 = raw.fc1.to_quantized(group_size=gs, bits=bits, mode="affine")
            q_smlp.fc2 = raw.fc2.to_quantized(group_size=gs, bits=bits, mode="affine")
            mx.eval(q_smlp.parameters())
            banked = module._ChunkedSwitchMLP(q_smlp, max_bytes=q_smlp.fc1.weight.nbytes // 2)
            self.assertGreater(len(banked.fc1_banks), 1)
            # Single-token decode spanning multiple banks (bf16 input, exercising f16 auto-cast for Q3).
            x1 = mx.random.normal((1, 1, 64), key=rng).astype(mx.bfloat16)
            inds1 = mx.array([[[15, 2, 9, 0, 14, 5, 11, 3]]], dtype=mx.uint32)
            want1 = q_smlp(x1.astype(scale_dt), inds1)
            got1 = banked(x1, inds1)
            self.assertTrue(mx.array_equal(got1, want1).item(), msg=f"decode bits={bits} gs={gs}")
            # Single-bank decode edge case.
            inds_one = mx.array([[[0, 1, 2, 0]]], dtype=mx.uint32)
            self.assertTrue(mx.array_equal(banked(x1, inds_one), q_smlp(x1.astype(scale_dt), inds_one)).item())
            # Small-batch multi-token verify (indices.size = 12 * 8 = 96 <= 128 -> CPU-bucketed lhs_indices path).
            x12 = mx.random.normal((1, 12, 64), key=rng).astype(mx.bfloat16)
            inds12 = mx.random.randint(0, 16, shape=(1, 12, 8), key=rng).astype(mx.uint32)
            want12 = q_smlp(x12.astype(scale_dt), inds12)
            got12 = banked(x12, inds12)
            self.assertTrue(mx.array_equal(got12, want12).item(), msg=f"verify bits={bits} gs={gs}")
            # Larger prefill (indices.size = 20 * 8 = 160 > 128 -> GPU-sorted path).
            x20 = mx.random.normal((1, 20, 64), key=rng).astype(mx.bfloat16)
            inds20 = mx.random.randint(0, 16, shape=(1, 20, 8), key=rng).astype(mx.uint32)
            want20 = q_smlp(x20.astype(scale_dt), inds20)
            got20 = banked(x20, inds20)
            self.assertTrue(mx.array_equal(got20, want20).item(), msg=f"prefill bits={bits} gs={gs}")


