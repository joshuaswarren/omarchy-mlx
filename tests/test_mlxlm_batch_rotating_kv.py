"""Exercise the 0.32 server's routing and cache conversion without MLX or weights."""
import ast
import os
from types import SimpleNamespace as NS

import pytest

from tests.test_apply_mlxlm_series import _apply, _pristine_venv
from tests.test_mlxlm_generation_failure import extract


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    root = _pristine_venv(tmp_path_factory.mktemp("batch-ring"), "0.32.0")
    result = _apply(root)
    assert result.returncode == 0, result.stdout[-400:] + result.stderr[-400:]
    return root / "lib/python3.11/site-packages/mlx_lm"


def definitions(path, names, ns):
    module = ast.parse("from __future__ import annotations\n")
    module.body.extend(n for n in ast.parse(path.read_text()).body
                       if getattr(n, "name", None) in names)
    exec(compile(module, str(path), "exec"), ns)


@pytest.fixture(scope="module")
def api(site):
    mx = NS(array=list, clear_cache=lambda: None, max=lambda x: NS(item=lambda: max(x)))
    ns = dict(os=os, mx=mx, gc=NS(collect=lambda: None), _SEAL_KV=False, _TRACKK_KV=False)
    definitions(site / "models/cache.py", {
        "_BaseCache", "_rotkv_host_list", "CacheList", "KVCache", "QuantizedKVCache",
        "RotatingKVCache", "RotatingQuantizedKVCache", "BatchRotatingKVCache",
        "BatchKVCache", "BatchQuantizedKVCache", "make_prompt_cache",
    }, ns)
    definitions(site / "generate.py", {
        "_entry_offset", "_quantize_uniform_entry", "maybe_quantize_kv_cache",
    }, ns)
    ns["cache_utils"] = NS(**ns)
    server = site / "server.py"
    extract(server, "ModelProvider", {"_load", "reset"}, ns)
    extract(server, "ResponseGenerator", {"_is_batchable", "_effective_kv_bits", "cli_args"}, ns)
    models = {}
    for name in ("gemma3_text", "gemma4_text"):
        cls = extract(site / "models" / (name + ".py"), "Model", {"make_cache"}, ns)
        model = cls()
        model.args = NS(num_hidden_layers=2, num_kv_shared_layers=0, sliding_window=8,
                        sliding_window_pattern=2, layer_types=["sliding_attention", "full_attention"])
        models[name] = model
    models["nested"] = NS(make_cache=lambda: [
        ns["CacheList"](ns["CacheList"](ns["RotatingKVCache"](8)))])
    models["plain"] = NS(make_cache=lambda: [ns["KVCache"]()])
    ns["load"] = lambda key, **kwargs: (models[key], NS(vocab_size=32))
    return NS(**ns)


def worker(api, key, bits):
    provider = api.ModelProvider()
    provider.cli_args = NS(kv_bits=bits, trust_remote_code=False, use_default_chat_template=False)
    provider.is_distributed = False
    provider._tokenizer_config = {}
    provider._load(key)
    gen = api.ResponseGenerator()
    gen.model_provider = provider
    return gen


@pytest.mark.parametrize("key", ["gemma3_text", "gemma4_text", "nested"])
@pytest.mark.parametrize("bits,env", [(4, ""), (8, "4"), (None, "8")])
def test_rotating_kv_uses_supported_conversion(api, monkeypatch, key, bits, env):
    monkeypatch.setenv("MLX_OMARCHY_KV_BITS", env)
    gen = worker(api, key, bits)
    active = gen._effective_kv_bits()
    assert active == (bits or int(env))
    layer = gen.model_provider.model.make_cache()[0]
    if gen._is_batchable(NS(seed=None)):
        layer = layer.merge([layer])
    cache = [layer]
    api.maybe_quantize_kv_cache(cache, 0, 64, active)
    if key == "nested":
        assert type(cache[0][0][0]) is api.RotatingKVCache
    else:
        assert isinstance(cache[0], api.RotatingQuantizedKVCache)
        assert cache[0].bits == active


def test_batching_follows_the_loaded_model_and_effective_width(api, monkeypatch):
    monkeypatch.delenv("MLX_OMARCHY_KV_BITS", raising=False)
    gen = worker(api, "gemma4_text", None)
    args = NS(seed=None)
    assert gen._is_batchable(args)
    gen.cli_args.kv_bits = 8
    assert not gen._is_batchable(args)
    gen.model_provider._load("plain")
    assert gen._is_batchable(args)
    gen.cli_args.kv_bits = 4
    assert gen._is_batchable(args)
    assert not gen._is_batchable(NS(seed=42))
    gen.cli_args.kv_bits = 2
    assert not gen._is_batchable(args)
    gen.cli_args.kv_bits = 4
    gen.model_provider._load("nested")
    assert not gen._is_batchable(args)
    gen.model_provider._load("plain", draft_model_path="plain")
    assert not gen._is_batchable(args)
