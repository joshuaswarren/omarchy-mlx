"""Banked expert checkpoints load through the patched mlx-lm and compute
what the unbanked checkpoint computes.

A random-weight quantized ``qwen3_moe`` is saved, planned with
``omarchy_mlx.moe_expert_placement`` and materialized into
``banks.vram`` / ``banks.ram`` tensors by ``scripts/moe_expert_banks.py``.
Both copies then load through the real patched ``mlx_lm.utils.load_model``
(both patch series): the banked copy must build ``BankedQuantizedSwitchLinear``
with the planned bank sizes and placement vectors, match the unbanked
logits bit for bit on decode-sized (unsorted) and prefill-sized (sorted)
inputs, decode greedily to the same tokens, and load its shards in name
order. A fixture with an empty bank must load and run on either side, and
a plain checkpoint must load exactly as before.
"""

import os
import pathlib
import subprocess
import sys

import pytest

from tests.test_apply_mlxlm_series import VERSIONS, _patched_mlx_lm

REPO = pathlib.Path(__file__).resolve().parent.parent
SCRIPTS = REPO / "scripts"
sys.path.insert(0, str(REPO))


def _run(code: str, site: pathlib.Path, work: pathlib.Path):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(REPO), str(SCRIPTS)]),
               BANKS_SCRIPT=str(SCRIPTS / "moe_expert_banks.py"), BANKS_SCRIPTS=str(SCRIPTS))
    r = subprocess.run([sys.executable, "-c", code, str(site), str(work)], capture_output=True,
                       text=True, timeout=600, env=env)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-4000:]
    return r.stdout


CODE = r'''
import os
import importlib.util
import json
import pathlib
import sys
import types

site = pathlib.Path(sys.argv[1])
work = pathlib.Path(sys.argv[2])
pkg = types.ModuleType("mlx_lm"); pkg.__path__ = [str(site)]; sys.modules["mlx_lm"] = pkg

from mlx_provenance import native_provenance, provenance_line

prov = native_provenance(upstream_cpu=True)
print(provenance_line(prov), flush=True)
assert prov["verified"] == "match", prov

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models.qwen3_moe import Model, ModelArgs
from mlx_lm.models.switch_layers import BankedQuantizedSwitchLinear, QuantizedSwitchLinear
from mlx_lm.utils import load_model

spec = importlib.util.spec_from_file_location("moe_expert_banks", os.environ["BANKS_SCRIPT"])
banks = importlib.util.module_from_spec(spec); spec.loader.exec_module(banks)
from omarchy_mlx.moe_expert_placement import (
    RAM_BANK, VRAM_BANK, WEIGHT_HEAP_HEADROOM_BYTES, plan_from_checkpoint,
    switch_modules, checkpoint_tensors, expert_bytes_per_layer,
)

E, L, H, I = 8, 2, 64, 128
ARGS = dict(model_type="qwen3_moe", hidden_size=H, num_hidden_layers=L, intermediate_size=I,
            moe_intermediate_size=I, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
            num_experts=E, num_experts_per_tok=2, decoder_sparse_step=1, mlp_only_layers=[],
            rms_norm_eps=1e-6, vocab_size=128, rope_theta=1000000.0, tie_word_embeddings=True,
            max_position_embeddings=512, norm_topk_prob=True)
config = dict(ARGS, quantization={"group_size": 64, "bits": 4, "mode": "affine"})

# 1. A standard (unbanked) quantized checkpoint.
plain = work / "plain"; plain.mkdir(parents=True)
mx.random.seed(1)
model = Model(ModelArgs.from_dict(config))
nn.quantize(model, group_size=64, bits=4, mode="affine")
model.save_weights(str(plain / "model.safetensors"))
(plain / "config.json").write_text(json.dumps(config))

# 2. Plan six of eight experts per layer to VRAM and materialize.
num_experts, modules = switch_modules(checkpoint_tensors(plain))
dense = sum(t.nbytes for n, t in checkpoint_tensors(plain).items()
            if not any(n.startswith(m + ".") for ps in modules.values() for m in ps))
per_layer = expert_bytes_per_layer(checkpoint_tensors(plain), modules, num_experts)
heap = dense + L * 3 * 2 * E * 4 + WEIGHT_HEAP_HEADROOM_BYTES + 1000 + 6 * sum(per_layer.values())
hotness = {f"model.layers.{l}": [8 - e for e in range(E)] for l in range(L)}
plan = plan_from_checkpoint(plain, hotness, device_local_heap_bytes=heap, activation_reserve_bytes=1000)
assert all(plan.plan.layer(f"model.layers.{l}").vram_experts == (0, 1, 2, 3, 4, 5) for l in range(L)), plan.plan
(plan_path := work / "plan.json").write_text(json.dumps(plan.to_json(plain)))
assert banks.main(["materialize", str(plain), "--plan", str(plan_path), "--out", str(work / "banked")]) == 0
saved = json.loads((work / "banked" / "placement_plan.json").read_text())
assert saved["env"]["MLX_OMARCHY_VRAM_WEIGHTS"] == str((work / "banked").resolve())
assert saved["env"]["MLX_OMARCHY_VRAM_ACTIVATIONS"] == "0"
assert saved["kv_reserve_bytes"] == 1000
index = json.loads((work / "banked" / "model.safetensors.index.json").read_text())["weight_map"]
ram_shards = {index[n] for n in index if ".banks.ram." in n}
assert ram_shards and all(".banks.ram." in n for n in index if index[n] in ram_shards), "a shard mixes banks"
assert (work / "banked" / "config.json").read_text() == (plain / "config.json").read_text()

# 3. The loader evaluates every non-ram tensor of a banked checkpoint before
#    anything else: evaluation order is placement priority in the Omarchy
#    weight fill. (On the CPU wheel mx.load is eager, so the hook's eval is a
#    no-op for values but still names exactly the phase-1 tensors.)
evals = []
real_eval = mx.eval
def recording_eval(*arrays, **kw):
    flat = []
    def walk(a):
        if isinstance(a, dict):
            for x in a.values():
                walk(x)
        elif isinstance(a, (list, tuple)):
            for x in a:
                walk(x)
        else:
            flat.append(a)
    for a in arrays:
        walk(a)
    evals.append(sorted(a.nbytes for a in flat))
    return real_eval(*arrays, **kw)
mx.eval = recording_eval
real_load = mx.load
loads = []
def recording_load(f, *a, **k):
    loads.append(pathlib.Path(f).name); return real_load(f, *a, **k)
mx.load = recording_load
ref, _ = load_model(plain, lazy=False)
assert loads == ["model.safetensors"]
loads.clear(); evals.clear()
banked, _ = load_model(work / "banked", lazy=False)
mx.eval = real_eval; mx.load = real_load
from omarchy_mlx.moe_expert_placement import checkpoint_tensors
tensors = checkpoint_tensors(work / "banked")
expected = sorted(t.nbytes for n, t in tensors.items() if ".banks.ram." not in n)
# The first eval after the loads is the hook's: exactly the non-ram tensors,
# as a multiset of sizes (so no banks.ram tensor is in it).
assert evals[0] == expected, (len(evals[0]), len(expected))
assert sum(evals[0]) == sum(expected)
assert any(".banks.ram." in n for n in tensors)

# 4. Module structure: plain stays plain; banked builds two banks.
def leaves(model):
    for item in model.modules():  # 0.32 yields (path, module); 0.31.3 yields modules
        yield item[1] if isinstance(item, tuple) else item
assert not any(isinstance(m, BankedQuantizedSwitchLinear) for m in leaves(ref))
for l in range(L):
    for name in ("gate_proj", "up_proj", "down_proj"):
        m = getattr(banked.model.layers[l].mlp.switch_mlp, name)
        assert isinstance(m, BankedQuantizedSwitchLinear), type(m)
        assert m.banks[VRAM_BANK].num_experts == 6 and m.banks[RAM_BANK].num_experts == 2
        assert m["weight_placement"].tolist() == [0] * 6 + [1] * 2
        assert m["bank_index"].tolist() == list(range(6)) + list(range(2))
        assert "bias" not in m.banks[VRAM_BANK] and "biases" in m.banks[VRAM_BANK]

# 5. Bit-exact logits on both call paths and identical greedy decode.
mx.random.seed(2)
for T in (1, 7, 31, 32, 200):
    toks = mx.random.randint(0, 128, (1, T))
    a = banked(toks); b = ref(toks)
    assert a.shape == b.shape and mx.array_equal(a, b), (T, float(mx.abs(a - b).max()))
from moe_expert_placement_check import _decode_ids
from mlx_lm.utils import get_total_parameters

assert get_total_parameters(banked) == get_total_parameters(ref)
ids = _decode_ids(banked, [3], 128)
assert len(ids) == 128 and ids == _decode_ids(ref, [3], 128)

# 6. Profiling the banked model recovers the hot set of each layer.
sys.path.insert(0, os.environ["BANKS_SCRIPTS"])
from moe_expert_stats import profile
stats, tokens = profile(banked, [[1, 5, 9, 13], [2, 4, 6, 8]], 8)
assert set(stats) == {f"model.layers.{l}" for l in range(L)} and tokens > 0
for key, counts in stats.items():
    assert sum(counts) == tokens * 2, (key, sum(counts), tokens)

# 7. Fixtures with an empty bank load and run on either side.
for hot in (0, E):
    out = work / f"fixture-{hot}"
    argv = ["fixture", str(out), "--layers", str(L), "--experts", str(E), "--hidden", str(H), "--moe-inter", str(I),
            "--heads", "4", "--kv-heads", "2", "--head-dim", "16", "--vocab", "128", "--top-k", "2",
            "--hot-experts", str(hot), "--seed", "7", "--shard-bytes", "20000"]
    assert banks.main(argv) == 0
    fx, _ = load_model(out, lazy=False)
    for l in range(L):
        m = fx.model.layers[l].mlp.switch_mlp.gate_proj
        assert m.banks[VRAM_BANK].num_experts == hot and m.banks[RAM_BANK].num_experts == E - hot
        assert m["weight_placement"].tolist() == [0] * hot + [1] * (E - hot)
    for T in (1, 40):
        y = fx(mx.random.randint(0, 128, (1, T)))
        assert y.shape == (1, T, 128) and bool(mx.all(mx.isfinite(y)).item()), (hot, T)
print("BANKS_OK", {site.name})
'''


@pytest.mark.parametrize("version", VERSIONS)
def test_banked_checkpoint_matches_plain_through_patched_loader(tmp_path, version):
    site = _patched_mlx_lm(tmp_path, version)
    work = tmp_path / "work"
    work.mkdir()
    out = _run(CODE, site, work)
    assert "BANKS_OK" in out
    assert "verified=match" in out
