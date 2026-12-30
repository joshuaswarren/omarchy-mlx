"""A refused adapter leaves the patched mlx_lm.server as it was: config validation and rollback (WB #331).

test_mlx_lm_adapter_switch.py refuses adapters whose tensors or PEFT options are wrong, always from a loaded adapter
on the same model. This file covers what is left: an adapter_config.json that is not what either format expects, and
a refusal on the first request, on a change of base model, at a resident limit of 1, and part way through a load.

After each refusal the model must answer as before, `model_key` must name what answers, the resident adapters must
be the same ones in the same order, and no base weights may have been read again.

Python only: the model and the tensors are the fakes from that file.
"""

import json

import pytest

from tests.test_mlx_lm_adapter_switch import (
    PEFT_A,
    SERVER_STUB_031,
    SERVER_STUB_032,
    _adapter_a_weights,
    _cli_args,
    _FakeTensor,
    _FakeTransformer,
    _load_patched_server_module,
    _peft_weights,
    _write_adapter,
    _write_peft_adapter,
)

X = _FakeTensor([[1.0, -2.0]])
STUBS = pytest.mark.parametrize("stub", [SERVER_STUB_031, SERVER_STUB_032], ids=["0.31.3", "0.32.0"])


def _state(provider, model):
    registry = provider._adapter_registry
    return (
        model(X).tolist(),
        provider.model_key,
        registry.active_adapter,
        registry.resident_adapters,
        sorted(registry._base_slots),
        provider._base_load_count,
    )


def _modules(model):
    """The module object in each slot that an adapter can take."""
    return [(layer.self_attn.q_proj, layer.self_attn.v_proj) for layer in model.layers]


def _same_objects(now, before):
    return all(a is b for pair_now, pair_before in zip(now, before, strict=True) for a, b in zip(pair_now, pair_before, strict=True))


def _rewrite(adapter, change):
    """Change the config of a good adapter. `change` edits the dict, or returns the text of the file."""
    path = adapter / "adapter_config.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    text = change(config)
    path.write_text(text if isinstance(text, str) else json.dumps(config), encoding="utf-8")
    return adapter


def _good_then(tmp_path, monkeypatch, **kwargs):
    """A provider that serves a good PEFT adapter, with its model and the calls that read base weights."""
    server_mod, load_calls, _ = _load_patched_server_module(tmp_path, monkeypatch, **kwargs)
    good = _write_peft_adapter(tmp_path / "good")
    provider = server_mod.ModelProvider(_cli_args())
    model, _ = provider.load("default_model", str(good), "default_model")
    return server_mod, provider, model, good, load_calls


def _refused(provider, model, adapter, error, match=None):
    before, modules = _state(provider, model), _modules(model)
    with pytest.raises(error, match=match):
        provider.load("default_model", str(adapter), "default_model")
    assert _state(provider, model) == before
    assert _same_objects(_modules(model), modules)


# ---------------------------------------------------------------------------
# adapter_config.json that neither format accepts

# A config that is not JSON, or not an object, or names no format, is refused with a ValueError.
PEFT_CONFIGS_REFUSED = {
    "array": (lambda c: "[1, 2]", "must be a JSON object"),
    "null": (lambda c: "null", "must be a JSON object"),
    "text": (lambda c: '"LORA"', "must be a JSON object"),
    "cut_short": (lambda c: json.dumps(c)[:-9], "Unterminated|Expecting"),
    "empty_file": (lambda c: "", "Expecting value"),
    "empty_object": (lambda c: "{}", "missing lora_parameters object"),
    "fine_tune_type_unknown": (lambda c: c.update(fine_tune_type="ia3"), "supports lora/dora, got 'ia3'"),
    "fine_tune_type_null": (lambda c: c.update(fine_tune_type=None), "supports lora/dora, got 'None'"),
    "peft_type_null": (lambda c: c.update(peft_type=None), "only LORA is supported"),
    "peft_type_adalora": (lambda c: c.update(peft_type="ADALORA"), "only LORA is supported"),
    "r_true": (lambda c: c.update(r=True), "invalid rank True"),
    "r_float": (lambda c: c.update(r=2.0), "invalid rank 2.0"),
    "r_text": (lambda c: c.update(r="2"), "invalid rank '2'"),
    "r_negative": (lambda c: c.update(r=-2), "invalid rank -2"),
    "r_missing": (lambda c: c.pop("r") and None, "invalid rank None"),
    "rank_pattern_true": (lambda c: c.update(rank_pattern={"q_proj": True}), "invalid rank True"),
    "alpha_true": (lambda c: c.update(lora_alpha=True), "invalid lora_alpha True"),
    "alpha_text": (lambda c: c.update(lora_alpha="8"), "invalid lora_alpha '8'"),
    "alpha_missing": (lambda c: c.pop("lora_alpha") and None, "invalid lora_alpha None"),
    "use_dora_nonboolean": (lambda c: c.update(use_dora="false"), "use_dora must be a boolean"),
    "use_dora_without_magnitudes": (lambda c: c.update(use_dora=True), "expected .*'m'"),
    "init_loftq": (lambda c: c.update(init_lora_weights="loftq"), "init_lora_weights=loftq"),
    "init_pissa_upper": (lambda c: c.update(init_lora_weights="PiSSA"), "init_lora_weights=PiSSA"),
}


@pytest.mark.parametrize("name", PEFT_CONFIGS_REFUSED)
def test_peft_config_that_is_not_a_lora_config_is_refused(tmp_path, monkeypatch, name):
    change, match = PEFT_CONFIGS_REFUSED[name]
    _, provider, model, good, load_calls = _good_then(tmp_path, monkeypatch)
    bad = _rewrite(_write_peft_adapter(tmp_path / "bad"), change)
    for _ in range(2):  # the second request must not find a half-loaded adapter from the first
        _refused(provider, model, bad, ValueError, match)
    assert len(load_calls) == 1
    provider.load("default_model", str(good), "default_model")


# These fail inside Python and not in a check of the script, so the error is not a ValueError with the adapter's
# name in it. What must hold is the same: nothing is loaded, and nothing changes.
PEFT_CONFIGS_WRONG_TYPE = {
    "rank_pattern_list": lambda c: c.update(rank_pattern=["q_proj"]),
    "rank_pattern_text": lambda c: c.update(rank_pattern="q_proj"),
    "alpha_pattern_list": lambda c: c.update(alpha_pattern=["q_proj"]),
    "alpha_pattern_not_a_regex": lambda c: c.update(alpha_pattern={"q_proj(": 2}),
}


@pytest.mark.parametrize("name", PEFT_CONFIGS_WRONG_TYPE)
def test_peft_config_with_a_field_of_the_wrong_type_changes_nothing(tmp_path, monkeypatch, name):
    _, provider, model, _good, load_calls = _good_then(tmp_path, monkeypatch)
    bad = _rewrite(_write_peft_adapter(tmp_path / "bad"), PEFT_CONFIGS_WRONG_TYPE[name])
    _refused(provider, model, bad, Exception)
    assert len(load_calls) == 1


MLX_CONFIGS = {
    "lora_parameters_null": (lambda c: c.update(lora_parameters=None), ValueError, "missing lora_parameters object"),
    "lora_parameters_list": (lambda c: c.update(lora_parameters=[2]), ValueError, "missing lora_parameters object"),
    "fine_tune_type_upper": (lambda c: c.update(fine_tune_type="FULL"), ValueError, "supports lora/dora, got 'FULL'"),
    "rank_zero": (lambda c: c["lora_parameters"].update(rank=0), ValueError, "does not match expected"),
    "rank_other": (lambda c: c["lora_parameters"].update(rank=3), ValueError, "does not match expected"),
    "keys_text": (lambda c: c["lora_parameters"].update(keys="self_attn.q_proj"), ValueError, "selected no target layers"),
    "keys_no_such_layer": (lambda c: c["lora_parameters"].update(keys=["self_attn.o_proj"]), ValueError, "selected no target layers"),
    "num_layers_text": (lambda c: c.update(num_layers="two"), ValueError, "invalid literal"),
    # Not ValueErrors: Python fails before a check of the script does.
    "rank_missing": (lambda c: c["lora_parameters"].pop("rank") and None, Exception, None),
    "rank_text": (lambda c: c["lora_parameters"].update(rank="2"), Exception, None),
    "num_layers_null": (lambda c: c.update(num_layers=None), Exception, None),
    "keys_number": (lambda c: c["lora_parameters"].update(keys=3), Exception, None),
}


@pytest.mark.parametrize("name", MLX_CONFIGS)
def test_mlx_config_that_cannot_be_applied_changes_nothing(tmp_path, monkeypatch, name):
    change, error, match = MLX_CONFIGS[name]
    _, provider, model, _good, load_calls = _good_then(tmp_path, monkeypatch)
    bad = _write_adapter(tmp_path / "bad", weights=_adapter_a_weights(), keys=["self_attn.q_proj"])
    _refused(provider, model, _rewrite(bad, change), error, match)
    assert len(load_calls) == 1


@pytest.mark.parametrize(
    "config,scale",
    [
        ({"peft_type": "lora"}, 4.0),
        ({"bias": None}, 4.0),
        ({"init_lora_weights": False}, 4.0),
        ({"init_lora_weights": "GAUSSIAN"}, 4.0),
        ({"lora_alpha": -8}, -4.0),
        ({"lora_alpha": 2.5}, 1.25),
    ],
    ids=["peft_type_lower", "bias_null", "init_false", "init_upper", "alpha_negative", "alpha_fraction"],
)
def test_peft_config_values_that_plain_lora_allows_are_loaded(tmp_path, monkeypatch, config, scale):
    server_mod, _, _ = _load_patched_server_module(tmp_path, monkeypatch)
    adapter = _write_peft_adapter(tmp_path / "peft", **config)
    provider = server_mod.ModelProvider(_cli_args())
    model, _ = provider.load("default_model", str(adapter), "default_model")
    assert [layer.self_attn.q_proj.scale for layer in model.layers] == [scale] * 4


def test_peft_alpha_of_zero_answers_as_the_base_model(tmp_path, monkeypatch):
    server_mod, _, _ = _load_patched_server_module(tmp_path, monkeypatch)
    adapter = _write_peft_adapter(tmp_path / "peft", lora_alpha=0)
    provider = server_mod.ModelProvider(_cli_args())
    model, _ = provider.load("default_model", str(adapter), "default_model")
    assert provider._adapter_registry.active_adapter == str(adapter.resolve())
    assert model(X) == _FakeTransformer()(X)


# ---------------------------------------------------------------------------
# rollback


def _wrong_width(tmp_path):
    """A PEFT adapter whose last module is one input wider than the layer. The three before it fit."""
    weights = _peft_weights(module="self_attn.v_proj")
    weights["base_model.model.model.layers.3.self_attn.v_proj.lora_A.weight"] = [[*row, 0.0] for row in PEFT_A]
    return _write_peft_adapter(tmp_path / "wide", weights)


@STUBS
def test_refusal_on_the_first_request_leaves_the_base_model(tmp_path, monkeypatch, stub):
    server_mod, load_calls, _ = _load_patched_server_module(tmp_path, monkeypatch, stub=stub)
    bad = _write_peft_adapter(tmp_path / "bad", r=4)
    good = _write_peft_adapter(tmp_path / "good")
    provider = server_mod.ModelProvider(_cli_args())
    base = _FakeTransformer()(X)

    with pytest.raises(ValueError, match="config gives rank 4"):
        provider.load("default_model", str(bad), "default_model")
    # The base weights are in memory and the adapter is not. model_key says so, so a base request is served.
    assert provider.model_key == ("base-model", None, None)
    assert provider.model(X) == base
    assert provider._adapter_registry.resident_adapters == ()
    assert provider._adapter_registry.active_adapter is None

    model, _ = provider.load("default_model", "", "default_model")
    assert model(X) == base
    model, _ = provider.load("default_model", str(good), "default_model")
    assert model(X) != base
    assert load_calls == [("base-model", None)]


@STUBS
def test_refusal_of_an_adapter_that_does_not_exist_keeps_the_other_model_out(tmp_path, monkeypatch, stub):
    _, provider, model, good, load_calls = _good_then(tmp_path, monkeypatch, stub=stub)
    before = _state(provider, model)
    with pytest.raises(FileNotFoundError, match="does not exist"):
        provider.load("other-model", str(tmp_path / "absent"), "default_model")
    # Its config is read before any weights, so the model in memory was not given up for it.
    assert provider.model is model
    assert _state(provider, model) == before
    assert load_calls == [("base-model", None)]


@STUBS
def test_refusal_after_a_change_of_base_model_leaves_the_new_base(tmp_path, monkeypatch, stub):
    _, provider, model, good, load_calls = _good_then(tmp_path, monkeypatch, stub=stub)
    adapted = model(X)
    bad = _write_peft_adapter(tmp_path / "bad", r=4)

    with pytest.raises(ValueError, match="config gives rank 4"):
        provider.load("other-model", str(bad), "default_model")
    # The tensors are checked against the new base, so it is loaded first, and the old one is gone.
    assert provider.model is not model
    assert provider.model_key == ("other-model", None, None)
    assert provider.model(X) == _FakeTransformer()(X)
    assert provider._adapter_registry.resident_adapters == ()
    assert load_calls == [("base-model", None), ("other-model", None)]

    # The first model's adapter is not carried over to the second, and it comes back with its own base.
    again, _ = provider.load("default_model", str(good), "default_model")
    assert again(X) == adapted
    assert load_calls == [("base-model", None), ("other-model", None), ("base-model", None)]


def test_refusal_at_a_resident_limit_of_one_does_not_evict_the_active_adapter(tmp_path, monkeypatch):
    _, provider, model, good, load_calls = _good_then(
        tmp_path, monkeypatch, env_overrides={"MLX_OMARCHY_MAX_RESIDENT_ADAPTERS": "1"}
    )
    _refused(provider, model, _write_peft_adapter(tmp_path / "bad", r=4), ValueError, "config gives rank 4")
    _refused(provider, model, _wrong_width(tmp_path), ValueError, "does not match expected")
    assert provider._adapter_registry.resident_adapters == (str(good.resolve()),)
    assert len(load_calls) == 1


def test_refusal_does_not_change_which_adapter_is_evicted_next(tmp_path, monkeypatch):
    server_mod, load_calls, _ = _load_patched_server_module(
        tmp_path, monkeypatch, env_overrides={"MLX_OMARCHY_MAX_RESIDENT_ADAPTERS": "2"}
    )
    first = _write_peft_adapter(tmp_path / "first")
    second = _write_peft_adapter(tmp_path / "second", lora_alpha=2)
    third = _write_peft_adapter(tmp_path / "third", lora_alpha=4)
    provider = server_mod.ModelProvider(_cli_args())
    provider.load("default_model", str(first), "default_model")
    model, _ = provider.load("default_model", str(second), "default_model")

    _refused(provider, model, _wrong_width(tmp_path), ValueError, "does not match expected")
    assert provider._adapter_registry.resident_adapters == (str(first.resolve()), str(second.resolve()))
    provider.load("default_model", str(third), "default_model")
    assert provider._adapter_registry.resident_adapters == (str(second.resolve()), str(third.resolve()))
    assert len(load_calls) == 1


def test_refusal_part_way_through_a_load_leaves_no_slot_and_no_wrapped_module(tmp_path, monkeypatch):
    server_mod, load_calls, _ = _load_patched_server_module(tmp_path, monkeypatch)
    provider = server_mod.ModelProvider(_cli_args())
    model, _ = provider.load("default_model", None, "default_model")
    base, base_modules = model(X), _modules(model)
    good = _write_peft_adapter(tmp_path / "good", _peft_weights(layers=[0, 1]))
    wide = _wrong_width(tmp_path)

    # From the base model: three v_proj modules were wrapped before the fourth was refused.
    _refused(provider, model, wide, ValueError, "layers.3.self_attn.v_proj.lora_a' shape")
    assert provider._adapter_registry._base_slots == {}
    assert _same_objects(_modules(model), base_modules)

    # From an adapter on other modules: its two q_proj slots are the only ones known afterwards.
    provider.load("default_model", str(good), "default_model")
    _refused(provider, model, wide, ValueError, "layers.3.self_attn.v_proj.lora_a' shape")
    assert sorted(provider._adapter_registry._base_slots) == [
        "model.layers.0.self_attn.q_proj",
        "model.layers.1.self_attn.q_proj",
    ]

    provider.load("default_model", "", "default_model")
    assert model(X) == base
    assert _same_objects(_modules(model), base_modules)
    assert len(load_calls) == 1


@pytest.mark.parametrize("where", ["eval", "load_weights"])
def test_error_from_the_backend_during_a_load_is_rolled_back(tmp_path, monkeypatch, where):
    server_mod, provider, model, good, load_calls = _good_then(tmp_path, monkeypatch)
    other = _write_peft_adapter(tmp_path / "other", _peft_weights(module="self_attn.v_proj"), lora_alpha=2)

    def out_of_memory(*_args, **_kwargs):
        raise RuntimeError("[metal] out of memory")

    with monkeypatch.context() as patch:
        if where == "eval":
            patch.setattr(server_mod.mx, "eval", out_of_memory)
        else:
            from tests.test_mlx_lm_adapter_switch import _FakeLoRALinear

            patch.setattr(_FakeLoRALinear, "load_weights", out_of_memory)
        _refused(provider, model, other, RuntimeError, "out of memory")

    # The same adapter loads once the backend works again: nothing of the failed load was kept.
    provider.load("default_model", str(other), "default_model")
    assert provider._adapter_registry.resident_adapters == (str(good.resolve()), str(other.resolve()))
    assert len(load_calls) == 1


def test_refusal_while_the_base_model_answers_keeps_the_base_model(tmp_path, monkeypatch):
    _, provider, model, good, load_calls = _good_then(tmp_path, monkeypatch)
    provider.load("default_model", "", "default_model")
    base = _FakeTransformer()(X)
    assert model(X) == base

    _refused(provider, model, _write_peft_adapter(tmp_path / "bad", r=4), ValueError, "config gives rank 4")
    _refused(provider, model, _wrong_width(tmp_path), ValueError, "does not match expected")
    assert provider.model_key == ("base-model", None, None)
    assert model(X) == base
    assert provider._adapter_registry.resident_adapters == (str(good.resolve()),)
    assert len(load_calls) == 1
