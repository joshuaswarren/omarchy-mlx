"""Expert streaming with next-layer prefetch: output equals the resident model, whatever the prefetch guesses."""

import json
import threading

import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")

import numpy as np
from mlx import nn
from mlx.utils import tree_flatten
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.utils import load_model

from omarchy_mlx import expert_prefetch as ep

LAYERS, EXPERTS, TOP_K = 4, 16, 3
CONFIG = {
    "model_type": "qwen3_moe", "vocab_size": 128, "hidden_size": 64, "intermediate_size": 128,
    "num_hidden_layers": LAYERS, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
    "num_experts": EXPERTS, "num_experts_per_tok": TOP_K, "moe_intermediate_size": 64, "decoder_sparse_step": 1,
    "mlp_only_layers": [], "norm_topk_prob": True, "rms_norm_eps": 1e-6, "rope_theta": 1e6,
    "tie_word_embeddings": False, "max_position_embeddings": 512,
    "quantization": {"group_size": 32, "bits": 4},
}
PROMPT = [5, 17, 99, 3, 42, 8, 77]


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    from mlx_lm.models.qwen3_moe import Model, ModelArgs

    path = tmp_path_factory.mktemp("moe")
    mx.random.seed(7)
    model = Model(ModelArgs.from_dict(CONFIG))
    model.set_dtype(mx.bfloat16)
    nn.quantize(model, group_size=32, bits=4,
                class_predicate=lambda p, m: hasattr(m, "to_quantized") and not p.endswith("mlp.gate"))
    weights = dict(tree_flatten(model.parameters()))
    # An MTP head's own layer 0 must not be taken for the decoder's.
    decoy = {"mtp." + k.removeprefix("model."): mx.zeros_like(v) for k, v in weights.items() if ".layers.0.mlp.switch" in k}
    mx.save_safetensors(str(path / "model.safetensors"), weights)
    mx.save_safetensors(str(path / "extra.safetensors"), decoy)
    index = {k: "model.safetensors" for k in weights} | {k: "extra.safetensors" for k in decoy}
    (path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
    (path / "config.json").write_text(json.dumps(CONFIG))
    return path


def expert_bytes(path):
    layer = ep.discover_layer(ep._load_weight_map(path), {}, path, 0)
    return sum(t.stride for t in layer)


def load(path, slots=None, **kwargs):
    model, _ = load_model(path, lazy=True)
    if slots is None:
        return model, None
    return model, ep.stream_moe(model, path, slots * LAYERS * expert_bytes(path), **kwargs)


def decode(model, steps=24):
    """Logits of a prompt pass and `steps` greedy single-token steps."""
    cache = make_prompt_cache(model)
    out = [model(mx.array([PROMPT]), cache=cache)[:, -1]]
    for _ in range(steps):
        out.append(model(mx.argmax(out[-1], axis=-1)[None], cache=cache)[:, -1])
    return np.array(mx.concatenate(out).astype(mx.float32))


@pytest.fixture(scope="module")
def resident(checkpoint):
    return decode(load(checkpoint)[0])


@pytest.mark.parametrize("prefetch", [False, True])
@pytest.mark.parametrize("slots", [TOP_K, 6, EXPERTS])
def test_decode_is_bit_identical_to_the_resident_model(checkpoint, resident, slots, prefetch):
    model, stream = load(checkpoint, slots, prefetch=prefetch)
    np.testing.assert_array_equal(decode(model), resident)
    s = stream.stats
    assert s.read_bytes == (s.misses + s.prefetch_reads) * expert_bytes(checkpoint)
    assert (s.prefetch_reads > 0) == prefetch
    stream.close()


def test_wrong_predictions_do_not_change_the_output(checkpoint, resident, monkeypatch):
    def worst(self, x, k):
        logits = self._successor[1](x).reshape(-1, EXPERTS)
        return mx.argsort(logits, axis=-1)[:, :k], mx.ones((logits.shape[0], k))

    monkeypatch.setattr(ep.StreamedSwitchGLU, "_predict", worst)
    model, stream = load(checkpoint, 6)
    np.testing.assert_array_equal(decode(model), resident)
    assert stream.stats.prefetch_wasted > 0
    stream.close()


def test_failed_prefetch_falls_back_to_a_demand_read(checkpoint, resident, monkeypatch):
    read = ep.ExpertStream._read

    def flaky(self, pool, expert, slot):
        if threading.current_thread().name.startswith("expert-prefetch"):
            raise OSError("injected")
        return read(self, pool, expert, slot)

    monkeypatch.setattr(ep.ExpertStream, "_read", flaky)
    monkeypatch.setattr(ep.ExpertStream, "prefetch", _settled(ep.ExpertStream.prefetch))
    model, stream = load(checkpoint, 6)
    np.testing.assert_array_equal(decode(model), resident)
    assert stream.stats.prefetch_hits == stream.stats.prefetch_late == 0
    stream.close()


def _settled(prefetch):
    """prefetch() that returns once its reads have ended, so a test does not race them."""
    def run(self, layer, experts):
        prefetch(self, layer, experts)
        for f in list(self.pools[layer].reading.values()):
            f.exception()
    return run


def test_a_failed_demand_read_is_reported(checkpoint, monkeypatch):
    def broken(self, pool, expert, slot):
        raise OSError("disk gone")

    model, stream = load(checkpoint, 6, prefetch=False)
    monkeypatch.setattr(ep.ExpertStream, "_read", broken)
    with pytest.raises(OSError, match="disk gone"):
        decode(model, steps=1)
    assert all(not p.slot_of and not p.reading for p in stream.pools.values())
    stream.close()


def test_prefetched_experts_are_used_by_the_next_layer(checkpoint, monkeypatch):
    monkeypatch.setattr(ep.ExpertStream, "prefetch", _settled(ep.ExpertStream.prefetch))
    model, stream = load(checkpoint, 6)
    for i in range(1, LAYERS):  # same router and same expert picks: every prediction of a repeated input is right
        model.layers[i].mlp.gate.weight = model.layers[0].mlp.gate.weight
    decode(model)
    assert stream.stats.prefetch_hits > 0
    stream.close()


def test_the_next_layer_loads_while_the_current_one_does(checkpoint, monkeypatch):
    """Layer 0's demand reads are held until a read of layer 1 has started, so a serial order would time out."""
    model, stream = load(checkpoint, 6)
    read, started, overlapped = ep.ExpertStream._read, threading.Event(), []

    def gated(self, pool, expert, slot):
        if pool is self.pools[1]:
            started.set()
        elif pool is self.pools[0]:
            overlapped.append(started.wait(10))
        return read(self, pool, expert, slot)

    monkeypatch.setattr(ep.ExpertStream, "_read", gated)
    mx.eval(model(mx.array([[5]])))
    assert overlapped and all(overlapped)
    stream.close()


def test_an_unevaluated_output_survives_the_next_step(checkpoint):
    model, stream = load(checkpoint, TOP_K)
    first = model(mx.array([[5]]))
    model(mx.array([[99]]))
    other, other_stream = load(checkpoint, TOP_K)
    np.testing.assert_array_equal(np.array(first.astype(mx.float32)),
                                  np.array(other(mx.array([[5]])).astype(mx.float32)))
    stream.close()
    other_stream.close()


def test_a_prompt_wider_than_the_pool_matches_the_resident_model(checkpoint):
    prompt = mx.array([np.random.default_rng(0).integers(0, 128, 64).tolist()])
    want = load(checkpoint)[0](prompt).astype(mx.float32)
    model, stream = load(checkpoint, 5)
    np.testing.assert_allclose(np.array(model(prompt).astype(mx.float32)), np.array(want), rtol=0, atol=2e-2)
    stream.close()


def test_min_share_limits_the_prefetch(checkpoint):
    model, stream = load(checkpoint, 6, min_share=1.1)
    decode(model)
    assert stream.stats.prefetch_reads == 0
    stream.close()


def test_a_pool_smaller_than_one_token_is_refused(checkpoint):
    model, stream = load(checkpoint, TOP_K - 1)
    with pytest.raises(ValueError, match="pool rows"):
        decode(model, steps=1)
    stream.close()
    with pytest.raises(ValueError, match="less than one expert"):
        load(checkpoint, 0)


@pytest.mark.parametrize("name", ["bias", "global_scale"])
def test_other_per_expert_arrays_are_refused(checkpoint, name):
    model, _ = load(checkpoint)
    setattr(model.layers[2].mlp.switch_mlp.up_proj, name, mx.zeros((EXPERTS, 1)))
    with pytest.raises(ValueError, match=f"layer 2 up_proj.*{name}"):
        ep.stream_moe(model, checkpoint, 8 * LAYERS * expert_bytes(checkpoint))


def test_the_full_expert_tensors_are_not_parameters(checkpoint):
    model, stream = load(checkpoint, 4)
    weight = dict(tree_flatten(model.parameters()))["model.layers.0.mlp.switch_mlp.switch.gate_proj.weight"]
    assert weight.shape[0] == 4
    stream.close()
