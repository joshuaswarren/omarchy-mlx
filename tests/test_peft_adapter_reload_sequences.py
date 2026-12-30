"""Every short sequence of adapter requests on the patched mlx_lm.server gives each adapter's own answer.

test_mlx_lm_adapter_switch.py covers single swaps. A stale module, or an eviction that drops too much,
shows only after a certain order of requests, so this runs all of them: Hugging Face PEFT and mlx-lm
adapters that share layers, cover different ones, or are refused, at each resident limit, through
evictions and reloads from disk. The answers must match a server that never loaded anything else.

Python only: the model and the tensors are the fakes from that file.
"""

import itertools

import pytest

from tests.test_mlx_lm_adapter_switch import (
    SERVER_STUB_031,
    SERVER_STUB_032,
    _adapter_b_weights,
    _cli_args,
    _FakeTensor,
    _load_patched_server_module,
    _peft_weights,
    _write_adapter,
    _write_peft_adapter,
)

X = _FakeTensor([[1.0, -2.0]])
BASE = ""
REFUSED = "refused"


def write_adapters(root):
    """name -> path. q and q_rslora share every layer; v and mlx_v share only layer 3."""
    v = _peft_weights(layers=[0, 3], module="self_attn.v_proj")
    paths = {
        "q": _write_peft_adapter(root / "q"),
        "q_rslora": _write_peft_adapter(root / "q_rslora", lora_alpha=3, use_rslora=True),
        "v": _write_peft_adapter(root / "v", v, target_modules=["v_proj"]),
        "mlx_v": _write_adapter(
            root / "mlx_v", weights=_adapter_b_weights(), num_layers=2, keys=["self_attn.v_proj"]
        ),
        # Refused for one tensor of the last layer; its config is fine.
        REFUSED: _write_peft_adapter(
            root / REFUSED,
            {**_peft_weights(), "base_model.model.model.layers.3.self_attn.q_proj.lora_A.weight": [[1.0] * 3] * 2},
        ),
    }
    return {name: str(path) for name, path in paths.items()} | {BASE: BASE}


@pytest.mark.parametrize("limit", ["1", "2", "3"])
@pytest.mark.parametrize("stub", [SERVER_STUB_031, SERVER_STUB_032], ids=["0.31.3", "0.32.0"])
def test_every_request_sequence_gives_each_adapter_its_own_answer(tmp_path, monkeypatch, stub, limit):
    server, base_loads, _ = _load_patched_server_module(
        tmp_path, monkeypatch, stub=stub, env_overrides={"MLX_OMARCHY_MAX_RESIDENT_ADAPTERS": limit}
    )
    paths = write_adapters(tmp_path)

    def request(provider, name):
        model, _ = provider.load("default_model", paths[name], "default_model")
        return model, model(X).tolist()

    alone = {n: request(server.ModelProvider(_cli_args()), n)[1] for n in paths if n != REFUSED}
    assert len(set(map(str, alone.values()))) == len(alone), "two adapters answer alike"

    # One server answers all sequences of four, back to back, as a running one would.
    provider = server.ModelProvider(_cli_args())
    base_loads.clear()
    model, _ = request(provider, BASE)
    modules = dict(model.named_modules())
    active, seen = BASE, [BASE]
    for name in itertools.chain.from_iterable(itertools.product(paths, repeat=4)):
        seen.append(name)
        recent = f"after {seen[-8:]}"
        if name == REFUSED:
            key = provider.model_key
            with pytest.raises(ValueError):
                request(provider, name)
            assert provider.model_key == key, recent
            assert model(X).tolist() == alone[active], recent
            continue
        swapped, answer = request(provider, name)
        assert swapped is model, recent
        assert answer == alone[name], recent
        active = name
        if name == BASE:
            restored = dict(model.named_modules())
            assert restored.keys() == modules.keys(), recent
            assert all(restored[path] is modules[path] for path in modules), recent
    assert len(base_loads) == 1


def test_an_evicted_peft_adapter_is_read_from_disk_again(tmp_path, monkeypatch):
    """The one reload every version of the patch does: it must read the new config and tensors."""
    server, base_loads, _ = _load_patched_server_module(
        tmp_path, monkeypatch, env_overrides={"MLX_OMARCHY_MAX_RESIDENT_ADAPTERS": "2"}
    )
    paths = write_adapters(tmp_path)
    provider = server.ModelProvider(_cli_args())

    def request(name):
        return provider.load("default_model", paths[name], "default_model")[0](X).tolist()

    old = request("q")
    request("v")
    request("mlx_v")  # third adapter: q is evicted
    _write_peft_adapter(tmp_path / "q", _peft_weights(b=[[-1.0, 0.5], [0.25, 2.0]]), lora_alpha=5)
    fresh = server.ModelProvider(_cli_args())
    want = fresh.load("default_model", paths["q"], "default_model")[0](X).tolist()
    assert request("q") == want != old
    assert len(base_loads) == 2  # one per provider
