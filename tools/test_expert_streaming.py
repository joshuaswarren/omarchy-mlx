"""Real packed GPT-OSS SwitchGLU, no downloaded weights or speed assertions."""

import sys
from pathlib import Path

import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")
gpt = pytest.importorskip("mlx_lm.models.gpt_oss")
sys.path.insert(0, str(Path(__file__).parent / "moe-decode-bench"))


def test_prefill_and_decode_match_resident_with_nonzero_bias(tmp_path):
    from expert_streaming import GptOssExperts, LumiExpertStore
    from mlx.utils import tree_flatten

    mx.random.seed(25)
    block = gpt.MLPBlock(gpt.ModelArgs(hidden_size=64, intermediate_size=64, num_local_experts=8))
    for name in ("gate_proj", "up_proj", "down_proj"):
        linear = getattr(block.experts, name)
        linear.bias = mx.random.normal((8, 64)).astype(mx.bfloat16)
    nn.quantize(block.experts, bits=4, group_size=32, mode="mxfp4")
    weights = dict(tree_flatten(block.experts.parameters(), prefix=".model.layers.0.mlp.experts"))
    mx.save_safetensors(str(tmp_path / "model.safetensors"), weights)
    prefill = mx.array([[[6, 4, 0, 1], [3, 5, 7, 2], [7, 6, 2, 3]]])
    decode = mx.array([[[1, 7, 5, 2]]])
    inputs = [(mx.random.normal((1, ids.shape[1], 64)), ids) for ids in (prefill, decode)]
    expected = [block.experts(x, ids) for x, ids in inputs]
    mx.eval(expected)

    row_bytes = sum(w.nbytes for k, w in weights.items() if not k.endswith(".bias")) // 8
    store = LumiExpertStore(tmp_path, [0], 4 * row_bytes, unified_memory=True, wave_size=2)
    try:
        streamed = GptOssExperts(block.experts, store, 0)
        for (x, ids), ref in zip(inputs, expected):
            assert mx.array_equal(streamed(x, ids), ref).item()
        assert store.stats.wave_prefetches == 3
        assert store.stats.host_evictions > 0 and store.stats.gpu_evictions > 0
        store.cache.assert_invariants()
    finally:
        store.close()


@pytest.fixture
def model():
    mx.random.seed(28)  # Distinct greedy predictions at the first and last prompt positions.
    return gpt.Model(gpt.ModelArgs(
        hidden_size=64, intermediate_size=64, num_local_experts=8, num_hidden_layers=2,
        head_dim=32, num_attention_heads=2, num_key_value_heads=1, vocab_size=128,
        layer_types=["sliding_attention", "full_attention"],
    ))


def test_exact_decode_and_pair_gate(model):
    import expert_streaming
    from expert_streaming import compare, measure

    mx.eval(model.parameters())
    prompt = [11, 7, 43]
    logits = model(mx.array([prompt]))
    expected = [mx.argmax(logits[0, -1]).item()]
    for _ in range(3):
        full = model(mx.array([prompt + expected]))
        expected.append(mx.argmax(full[0, -1]).item())
    clock = iter([1.0, 1.25, 2.0])
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(expert_streaming, "perf_counter", lambda: next(clock))
        run = measure(model, prompt, 4)
    assert run.ids == expected
    assert run.ttft_s == 0.25 and run.decode_tok_s == 4

    resident = {"arm": "resident", "ids": run.ids, "prompt_ids": prompt, "provenance": {}, "cache": None}
    active = {"wave_prefetches": 1, "gpu_evictions": 2, "host_evictions": 2, "prefetch_failures": 0}
    streamed = {**resident, "arm": "streamed", "cache": active}
    assert compare(resident, streamed) == [resident, streamed]
    with pytest.raises(ValueError, match="cache"):
        compare(streamed, streamed)
    with pytest.raises(ValueError, match="tokens"):
        compare(resident, {**streamed, "ids": expected[:1]})
    for key in ("prompt_ids", "provenance"):
        with pytest.raises(ValueError, match="matched"):
            compare(resident, {**streamed, key: None})
    for counter, value in active.items():
        with pytest.raises(ValueError, match="cache"):
            compare(resident, {**streamed, "cache": {**active, counter: 0 if value else 1}})


def test_whole_checkpoint_through_both_policies(tmp_path, model, monkeypatch):
    import json
    from dataclasses import asdict

    import expert_streaming as ab
    from mlx.utils import tree_flatten
    from mlx_lm import utils

    quant = {"bits": 4, "group_size": 32, "mode": "mxfp4"}
    for layer in model.layers:
        nn.quantize(layer.mlp.experts, **quant)
    (tmp_path / "config.json").write_text(json.dumps({**asdict(model.args), "quantization": quant}))
    weights = dict(tree_flatten(model.parameters()))
    mx.save_safetensors(str(tmp_path / "model.safetensors"), weights)
    row = sum(w.nbytes for k, w in weights.items() if ".0.mlp.experts." in k and not k.endswith(".bias")) // 8
    prompt = [1, 9, 23, 5, 8, 47, 32, 11]
    clock = iter([1, 3, 4, 4.5, 6, 7, 7.25, 9] * 2)
    monkeypatch.setattr(ab, "perf_counter", lambda: next(clock))
    resident = ab.infer(tmp_path, prompt, "resident")
    load = utils.load_model

    def check_initial_footprint(*args, **kwargs):
        before = mx.get_active_memory()
        loaded = load(*args, **kwargs)
        assert mx.get_active_memory() - before < row * 8 * 2
        return loaded

    monkeypatch.setattr(utils, "load_model", check_initial_footprint)
    streamed = ab.infer(tmp_path, prompt, "streamed", budget=row * 4, wave_size=2)
    for result in (resident, streamed):
        assert result["load_s"] == 2
        assert result["cold_ttft_ms"] == 500
        assert result["ttft_ms"] == 250
        assert result["decode_tok_s"] == 32 / 1.75
    assert len(resident["ids"]) == 33
    assert resident["ids"] == streamed["ids"]
    assert resident["cache"] is None
    assert resident["cache_bytes"] == resident["wave_size"] == 0
    assert streamed["cache"]["ssd_read_bytes"] > 0
    assert streamed["cache"]["wave_prefetches"] > 0
    assert streamed["cache"]["host_evictions"] > 0
    assert streamed["cache"]["h2d_bytes"] == 0
    assert streamed["decode_tokens"] == 32
    assert streamed["cache_bytes"] == row * 4
    assert streamed["wave_size"] == 2
    (tmp_path / "model.safetensors.index.json").write_text("{}")
    (tmp_path / "tokenizer.json").write_text("{}")
    with pytest.raises(ValueError, match=ab.MODEL):
        ab.checkpoint(tmp_path)


@pytest.mark.parametrize("verified,gpu", [("mismatch", True), ("match", False)])
def test_refuse_unverified_or_cpu(monkeypatch, tmp_path, verified, gpu):
    import expert_streaming as ab

    monkeypatch.setattr(ab, "prepare_probe", lambda _: {"verified": verified})
    monkeypatch.setattr(mx, "default_device", lambda: mx.gpu if gpu else mx.cpu)
    with pytest.raises(RuntimeError, match="verified MLX GPU"):
        ab.run_arm(tmp_path, "resident", {})


def test_refuse_insufficient_gpu_working_set(monkeypatch, tmp_path):
    import expert_streaming as ab

    monkeypatch.setattr(ab, "prepare_probe", lambda _: {"verified": "match"})
    monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)
    info = {"max_recommended_working_set_size": 48 << 30, "memory_size": 96 << 30}
    monkeypatch.setattr(mx, "device_info", lambda: info)
    with pytest.raises(RuntimeError, match="working set"):
        ab.run_arm(tmp_path, "resident", {})
    info["max_recommended_working_set_size"] = 64 << 30
    with pytest.raises(FileNotFoundError, match="config.json"):
        ab.run_arm(tmp_path, "resident", {})


def test_refuse_non_mac(monkeypatch, tmp_path):
    import expert_streaming as ab

    monkeypatch.setattr(sys, "argv", ["expert_streaming", str(tmp_path)])
    monkeypatch.setattr(ab.bench, "env_block", lambda _: {"system": "Linux", "chip": "x86", "machine": "x86_64"})
    with pytest.raises(SystemExit) as exc:
        ab.main()
    assert exc.value.code == 2
