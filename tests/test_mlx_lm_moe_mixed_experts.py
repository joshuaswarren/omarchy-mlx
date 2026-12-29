"""mlx_lm.utils.load_model loads a DeepSeek-style MoE bank quantized per expert.

A batched ``switch_mlp`` bank is one module, so a per-expert schedule (4-bit
experts 0-15, 8-bit experts 16-31) is representable only as a padded packed
bank plus a per-expert bits vector in the state dict. A random-weight
deepseek_v3 is packed that way, saved, and loaded back through the real
patched mlx-lm (both series): every tensor must come back as saved, the state
dict must carry the per-expert widths, and a greedy decode must match the
float32 dequantized reference token for token — with both bit-width groups
actually routed.
"""
import pytest

from tests.test_apply_mlxlm_series import VERSIONS, _patched_mlx_lm, _run_patched

CODE = r"""
import json
import pathlib
import sys
import tempfile
import types

pkg = types.ModuleType("mlx_lm"); pkg.__path__ = [sys.argv[1]]; sys.modules["mlx_lm"] = pkg
from mlx_provenance import native_provenance, provenance_line

prov = native_provenance(upstream_cpu=True)
print(provenance_line(prov), flush=True)
assert prov["verified"] == "match", prov
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from mlx_lm.models.deepseek_v3 import Model, ModelArgs
from mlx_lm.utils import load_model

E = 32
HIDDEN = 64
MOE_INTER = 128
LAYERS = 2
ARGS = dict(
    model_type="deepseek_v3",
    vocab_size=128,
    hidden_size=HIDDEN,
    intermediate_size=128,
    moe_intermediate_size=MOE_INTER,
    num_hidden_layers=LAYERS,
    num_attention_heads=4,
    num_key_value_heads=4,
    n_routed_experts=E,
    num_experts_per_tok=4,
    norm_topk_prob=True,
    scoring_func="sigmoid",
    topk_method="noaux_tc",
    kv_lora_rank=32,
    q_lora_rank=32,
    qk_rope_head_dim=8,
    qk_nope_head_dim=8,
    v_head_dim=8,
    max_position_embeddings=128,
    rms_norm_eps=1e-6,
    rope_theta=10000.0,
)
mix = {str(i): 4 for i in range(16)}
mix.update({str(i): 8 for i in range(16, E)})
BANKS = [
    f"model.layers.{l}.mlp.switch_mlp.{proj}"
    for l in range(LAYERS)
    for proj in ("gate_proj", "up_proj", "down_proj")
]
quantization = {"group_size": 64, "bits": 4, "mode": "affine"}
for base in BANKS:
    quantization[base] = {
        "group_size": 64,
        "bits": 4,
        "mode": "affine",
        "per_expert_bits": dict(mix),
    }

mx.random.seed(11)
model = Model(ModelArgs.from_dict(ARGS))
nn.quantize(
    model,
    group_size=64,
    bits=4,
    mode="affine",
    class_predicate=lambda p, m: quantization.get(p, False),
)

saved = dict(tree_flatten(model.parameters()))
for base in BANKS:
    assert saved[f"{base}.weight_bits"].tolist() == [4] * 16 + [8] * 16, base
    w = saved[f"{base}.weight"]
    in_dims = MOE_INTER if base.endswith("down_proj") else HIDDEN
    out_dims = HIDDEN if base.endswith("down_proj") else MOE_INTER
    assert w.dtype == mx.uint32 and w.shape == (E, out_dims, in_dims * 8 // 32), (base, w.shape)
    words4 = in_dims * 4 // 32
    for e in range(16):
        assert int(mx.abs(w[e, :, words4:]).max().item()) == 0, (base, e)

with tempfile.TemporaryDirectory() as d:
    path = pathlib.Path(d)
    mx.save_safetensors(str(path / "model.safetensors"), saved)
    config = dict(ARGS)
    config["quantization"] = quantization
    (path / "config.json").write_text(json.dumps(config))
    loaded, _ = load_model(path)

got = dict(tree_flatten(loaded.parameters()))
assert sorted(got) == sorted(saved), sorted(set(got) ^ set(saved))[:6]
for key, value in saved.items():
    assert got[key].dtype == value.dtype and mx.array_equal(got[key], value).item(), key

# Same checkpoint, but the config names only the uniform default: the loader
# must recover the per-expert widths from the saved bits vector.
with tempfile.TemporaryDirectory() as d:
    path = pathlib.Path(d)
    mx.save_safetensors(str(path / "model.safetensors"), saved)
    config = dict(ARGS)
    config["quantization"] = {"group_size": 64, "bits": 4, "mode": "affine"}
    (path / "config.json").write_text(json.dumps(config))
    loaded_inferred, _ = load_model(path)
got_inferred = dict(tree_flatten(loaded_inferred.parameters()))
assert sorted(got_inferred) == sorted(saved)
for key, value in saved.items():
    assert mx.array_equal(got_inferred[key], value).item(), key

# Deterministic routing coverage: the random router concentrates on a few
# experts, so promote two 4-bit and two 8-bit experts into the top-k bias and
# every decode step exercises both bit widths.
PROMOTED = (2, 7, 16, 23)
for l in range(LAYERS):
    loaded.model.layers[l].mlp.gate.e_score_correction_bias = mx.array(
        [100.0 if i in PROMOTED else 0.0 for i in range(E)]
    )
got_decode = dict(tree_flatten(loaded.parameters()))

# Reference: the same decode with each expert's bank dequantized to float32.
# Reference: the same decode with each expert's bank dequantized to float32.
def build_reference(loaded, tree):
    ref = Model(ModelArgs.from_dict(ARGS))
    assign = {
        k: v
        for k, v in tree.items()
        if not (
            ".switch_mlp." in k
            and k.split(".")[-1] in ("weight", "scales", "biases", "weight_bits")
        )
    }
    for l in range(LAYERS):
        for proj in ("gate_proj", "up_proj", "down_proj"):
            bank = getattr(loaded.model.layers[l].mlp.switch_mlp, proj)
            in_dims = MOE_INTER if proj == "down_proj" else HIDDEN
            rows = []
            for e, b in enumerate(bank.weight_bits.tolist()):
                words = in_dims * b // 32
                rows.append(mx.dequantize(
                    bank.weight[e, :, :words], bank.scales[e], bank.biases[e],
                    group_size=bank.group_size, bits=b,
                ))
            base = f"model.layers.{l}.mlp.switch_mlp.{proj}"
            assign[f"{base}.weight"] = mx.stack(rows)
            if "bias" in bank:
                assign[f"{base}.bias"] = bank.bias
    ref.load_weights(list(assign.items()))
    ref_tree = dict(tree_flatten(ref.parameters()))
    assert set(ref_tree) == set(assign), sorted(set(ref_tree) ^ set(assign))[:6]
    for key, value in assign.items():
        assert ref_tree[key].dtype == value.dtype, key
        assert mx.array_equal(ref_tree[key], value).item(), key
    return ref


def greedy(m, prompt, steps):
    toks = list(prompt)
    logits = None
    for _ in range(steps):
        logits = m(mx.array([toks]))
        toks.append(int(mx.argmax(logits[0, -1]).item()))
    return toks[len(prompt):], logits


seen = []
mixed_cls = type(loaded.model.layers[0].mlp.switch_mlp.gate_proj)
orig_mixed_call = mixed_cls._mixed_call


def recording_mixed_call(self, x, indices):
    seen.append((int(indices.min().item()), int(indices.max().item())))
    return orig_mixed_call(self, x, indices)


mixed_cls._mixed_call = recording_mixed_call
try:
    ref = build_reference(loaded, got_decode)
    mx.random.seed(3)
    prompt = mx.random.randint(1, 128, (6,)).tolist()
    toks_q, logits_q = greedy(loaded, prompt, 8)
    toks_r, logits_r = greedy(ref, prompt, 8)
finally:
    mixed_cls._mixed_call = orig_mixed_call

diff = mx.abs(logits_q[0, -1] - logits_r[0, -1]).max().item()
print(f"tokens_q={toks_q} tokens_r={toks_r} max|dlogit|={diff:.2e} routed={seen[:3]}...")
assert diff < 1e-3, diff
assert toks_q == toks_r, (toks_q, toks_r)
assert any(lo < 16 for lo, _ in seen) and any(hi >= 16 for _, hi in seen), seen[:6]
srt = mx.sort(logits_r[0, -1])
margin = (srt[-1] - srt[-2]).item()
assert margin > 10 * max(diff, 1e-6), (margin, diff)
print(f"margin={margin:.3f}")
"""


@pytest.fixture(scope="module", params=VERSIONS)
def site(request, tmp_path_factory):
    return _patched_mlx_lm(tmp_path_factory.mktemp("moe_mixed"), request.param)


def test_per_expert_mixed_bank_loads_and_decodes_token_exact(site):
    """A 4/8-bit per-expert map loads as padded banks carrying per-expert
    widths in the state dict and decodes token-exactly against the
    dequantized reference, through the explicit config map and through the
    checkpoint-inferred path."""
    _run_patched(CODE, site)
