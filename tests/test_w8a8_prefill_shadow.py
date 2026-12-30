"""Unit tests for universal prefill-only W8A8 shadow quantization planner & hook."""
from __future__ import annotations

import gc
import os
import sys
import types
import weakref
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "serve"))


class _FakeArray:
    def __init__(self, shape, itemsize=1):
        self.shape = tuple(shape)
        self.size = 1
        for d in self.shape:
            self.size *= d
        self.nbytes = self.size * itemsize


def _make_fake_env(monkeypatch, *, has_nax: bool = True, has_hadamard: bool = True):
    fake_mx = types.ModuleType("mlx.core")
    if has_hadamard:
        def _fake_quant(x, *, group, hadamard_block=0, hadamard_signs=False):
            return (x, x)
        _fake_quant.__doc__ = "quantize_int8_act(x, *, group, hadamard_block=0, hadamard_signs=False)"
    else:
        def _fake_quant(x, *, group):
            return (x, x)
        _fake_quant.__doc__ = "quantize_int8_act(x, *, group)"
    fake_mx.fast = types.SimpleNamespace(
        quantize_int8_act=_fake_quant,
        int8_matmul=lambda *a, **k: a[0],
        gather_int8_matmul=lambda *a, **k: a[0],
    )
    fake_mx.device_info = lambda: {
        "max_recommended_working_set_size": 128 * 1024**3,
        "cooperative_matrix_s8_16": 1 if has_nax else 0,
    }
    fake_mx.clear_cache = lambda: None

    class FakeQL:
        def __init__(self, N, K, bits=4, group_size=64, mode="affine"):
            self.bits = bits
            self.group_size = group_size
            self.mode = mode
            self._d = {
                "weight": _FakeArray((N, K // (32 // bits)), 4),
                "scales": _FakeArray((N, K // group_size), 2),
            }

        def __getitem__(self, k):
            return self._d[k]

        def get(self, k, default=None):
            return self._d.get(k, default)

        def __call__(self, x):
            return ("4bit_dense", x)

    class FakeQS:
        def __init__(self, E, N, K, bits=4, group_size=16, mode="nvfp4"):
            self.bits = bits
            self.group_size = group_size
            self.mode = mode
            self.global_scale = _FakeArray((E,), 4)
            self._d = {
                "weight": _FakeArray((E, N, K // (32 // bits)), 4),
                "scales": _FakeArray((E, N, K // group_size), 1),
            }

        def __getitem__(self, k):
            return self._d[k]

        def get(self, k, default=None):
            return self._d.get(k, default)

        def __call__(self, x, indices, sorted_indices=False):
            return ("4bit_moe", x)

    fake_nn = types.ModuleType("mlx.nn")
    fake_nn.QuantizedLinear = FakeQL
    fake_mlx = types.ModuleType("mlx")
    fake_mlx.core = fake_mx
    fake_mlx.nn = fake_nn

    fake_utils = types.ModuleType("mlx.utils")
    fake_utils.tree_flatten = lambda p: p

    fake_moe = types.ModuleType("mlx_lm.layers.moe")
    fake_moe.QuantizedSwitchLinear = FakeQS
    fake_layers = types.ModuleType("mlx_lm.layers")
    fake_layers.moe = fake_moe
    fake_mlxlm = types.ModuleType("mlx_lm")
    fake_mlxlm.layers = fake_layers

    for name, mod in [
        ("mlx", fake_mlx),
        ("mlx.core", fake_mx),
        ("mlx.nn", fake_nn),
        ("mlx.utils", fake_utils),
        ("mlx_lm", fake_mlxlm),
        ("mlx_lm.layers", fake_layers),
        ("mlx_lm.layers.moe", fake_moe),
    ]:
        monkeypatch.setitem(sys.modules, name, mod)
    sys.modules.pop("mlx_omarchy_serve.w8a8_prefill", None)
    import mlx_omarchy_serve.w8a8_prefill as w8a8

    return w8a8, FakeQL, FakeQS


def test_plan_fits_128gb_inkling_and_rejects_16gb(monkeypatch):
    w8a8, FakeQL, FakeQS = _make_fake_env(monkeypatch)

    class FakeModel:
        def __init__(self):
            self.mods = [
                ("layers.0.self_attn.q_proj", FakeQL(3072, 2304, bits=4, group_size=64)),
                ("layers.0.mlp.experts.gate_up", FakeQS(128, 2304, 2304, bits=4, group_size=16)),
                ("layers.0.mlp.experts.down", FakeQS(128, 2304, 1152, bits=4, group_size=16)),
                ("layers.0.already_8bit", FakeQL(2304, 2304, bits=8, group_size=64)),
            ]

        def named_modules(self):
            return self.mods

        def parameters(self):
            # Simulate 16 GiB 4-bit weights
            return [("p", _FakeArray((16 * 1024**3,), 1))]

    model = FakeModel()
    plan_128 = w8a8.plan_w8a8_shadow(model, group=128, memory_budget_bytes=100 * 1024**3)
    assert plan_128.eligible_dense == 1
    assert plan_128.eligible_moe == 2
    assert plan_128.fits is True
    assert plan_128.moe_shadow_bytes == 128 * (2304 * 2304 + 2304 * 1152)

    plan_16 = w8a8.plan_w8a8_shadow(model, group=128, memory_budget_bytes=12 * 1024**3)
    assert plan_16.fits is False
    assert "exceeds budget" in plan_16.reason


def test_install_hook_respects_disable_env(monkeypatch):
    w8a8, _, _ = _make_fake_env(monkeypatch)
    monkeypatch.setenv("MLX_OMARCHY_W8A8_PREFILL", "0")

    class FakeProvider:
        def load(self, *a, **k):
            return ("model", "tok")

    srv = types.SimpleNamespace(ModelProvider=FakeProvider)
    w8a8.install_w8a8_prefill_shadow(srv)
    assert not getattr(FakeProvider, "_w8a8_shadow_wrapped", False)

    monkeypatch.setenv("MLX_OMARCHY_W8A8_PREFILL", "auto")
    w8a8.install_w8a8_prefill_shadow(srv)
    assert getattr(FakeProvider, "_w8a8_shadow_wrapped", False)
    assert w8a8.DEFAULT_MIN_PREFILL_TOKENS == 256


def test_g17c_nax_gate_and_dense_filters(monkeypatch):
    w8a8, FakeQL, _ = _make_fake_env(monkeypatch, has_nax=False)

    class DenseQwenModel:
        def __init__(self):
            self.mods = [
                ("model.layers.0.self_attn.q_proj", FakeQL(4096, 4096, bits=4, group_size=64)),
                ("model.layers.0.linear_attn.in_proj_a", FakeQL(32, 4096, bits=4, group_size=64)),
                ("model.layers.0.mlp.gate_proj", FakeQL(12288, 4096, bits=4, group_size=64)),
                ("lm_head", FakeQL(151936, 4096, bits=4, group_size=64)),
            ]

        def named_modules(self):
            return self.mods

        def parameters(self):
            return [("p", _FakeArray((5 * 1024**3,), 1))]

    model = DenseQwenModel()
    # Non-G17C device must be gated off by default
    plan_no_nax = w8a8.plan_w8a8_shadow(model, group=128, memory_budget_bytes=100 * 1024**3)
    assert plan_no_nax.fits is False
    assert "G17C NAX" in plan_no_nax.reason
    # lm_head and tiny in_proj_a (N=32 < 128) must be excluded from eligible_dense
    assert plan_no_nax.eligible_dense == 2

    # G17C NAX device fits and selects q_proj + gate_proj only (standard dense model)
    w8a8_nax, FakeQL2, _ = _make_fake_env(monkeypatch, has_nax=True)
    model_std = DenseQwenModel()
    model_std.mods = [
        ("model.layers.0.self_attn.q_proj", FakeQL2(2560, 2560, bits=4, group_size=64)),
        ("model.layers.0.mlp.gate_proj", FakeQL2(9216, 2560, bits=4, group_size=64)),
        ("lm_head", FakeQL2(151936, 2560, bits=4, group_size=64)),
    ]
    plan_nax = w8a8_nax.plan_w8a8_shadow(model_std, group=0, memory_budget_bytes=100 * 1024**3)
    assert plan_nax.fits is True
    assert plan_nax.eligible_dense == 2
    assert plan_nax.dense_shadow_bytes == (2560 + 9216) * 2560

    # Hybrid GatedDeltaNet (linear_attn) models (e.g. Qwen3.5-9B):
    # - Enabled by default (allow_gdn=True) with fused online Hadamard (B=4096)
    #   and linear_attn projections kept in 4-bit (MLP + self_attn run RHT W8A8).
    # - Explicit opt-out (allow_gdn=False) skips GDN cleanly.
    model_gdn = DenseQwenModel()
    model_gdn.mods = [
        ("model.layers.0.self_attn.q_proj", FakeQL2(4096, 4096, bits=4, group_size=64)),
        ("model.layers.0.linear_attn.in_proj_qkv", FakeQL2(8192, 4096, bits=4, group_size=64)),
        ("model.layers.0.linear_attn.in_proj_a", FakeQL2(32, 4096, bits=4, group_size=64)),
        ("model.layers.0.mlp.gate_proj", FakeQL2(12288, 4096, bits=4, group_size=64)),
        ("model.layers.0.mlp.down_proj", FakeQL2(4096, 12288, bits=4, group_size=64)),
        ("lm_head", FakeQL2(151936, 4096, bits=4, group_size=64)),
    ]
    plan_gdn_default = w8a8_nax.plan_w8a8_shadow(model_gdn, group=0, memory_budget_bytes=100 * 1024**3)
    assert plan_gdn_default.fits is True
    # Excludes lm_head, tiny in_proj_a, AND linear_attn.in_proj_qkv by default.
    assert plan_gdn_default.eligible_dense == 3
    assert plan_gdn_default.dense_shadow_bytes == (4096 * 4096 + 12288 * 4096 + 4096 * 12288)

    plan_gdn_optout = w8a8_nax.plan_w8a8_shadow(
        model_gdn, group=0, memory_budget_bytes=100 * 1024**3, allow_gdn=False,
    )
    assert plan_gdn_optout.fits is False
    assert "GatedDeltaNet" in plan_gdn_optout.reason
    assert "allow_gdn=False" in plan_gdn_optout.reason

    plan_gdn_all = w8a8_nax.plan_w8a8_shadow(
        model_gdn, group=0, memory_budget_bytes=100 * 1024**3,
        skip_linear_attn=False,
    )
    assert plan_gdn_all.fits is True
    assert plan_gdn_all.eligible_dense == 4

    # On an older wheel without fused QuantizeInt8ActRht:
    # - Explicit hadamard_block=4096 is rejected.
    # - Default GDN (allow_gdn=True, hadamard_block=None) is ALSO rejected
    #   rather than silently attaching unprotected plain-int8 W8A8 on GDN.
    w8a8_old, FakeQL3, _ = _make_fake_env(monkeypatch, has_nax=True, has_hadamard=False)
    model_std_old = DenseQwenModel()
    model_std_old.mods = [
        ("model.layers.0.self_attn.q_proj", FakeQL3(4096, 4096, bits=4, group_size=64)),
        ("model.layers.0.mlp.gate_proj", FakeQL3(12288, 4096, bits=4, group_size=64)),
    ]
    plan_old_hblk = w8a8_old.plan_w8a8_shadow(
        model_std_old, group=0, memory_budget_bytes=100 * 1024**3, hadamard_block=4096,
    )
    assert plan_old_hblk.fits is False
    assert "QuantizeInt8ActRht" in plan_old_hblk.reason

    model_gdn_old = DenseQwenModel()
    model_gdn_old.mods = [
        ("model.layers.0.self_attn.q_proj", FakeQL3(4096, 4096, bits=4, group_size=64)),
        ("model.layers.0.linear_attn.in_proj_qkv", FakeQL3(8192, 4096, bits=4, group_size=64)),
        ("model.layers.0.mlp.gate_proj", FakeQL3(12288, 4096, bits=4, group_size=64)),
    ]
    plan_old_gdn_default = w8a8_old.plan_w8a8_shadow(
        model_gdn_old, group=0, memory_budget_bytes=100 * 1024**3,
    )
    assert plan_old_gdn_default.fits is False
    assert "QuantizeInt8ActRht" in plan_old_gdn_default.reason


def test_install_hook_gdn_default_and_disable_env(monkeypatch):
    w8a8, FakeQL, _ = _make_fake_env(monkeypatch, has_nax=True, has_hadamard=True)

    class FakeGDNModel:
        def named_modules(self):
            return [
                ("model.layers.0.self_attn.q_proj", FakeQL(4096, 4096, bits=4, group_size=64)),
                ("model.layers.0.linear_attn.in_proj_qkv", FakeQL(8192, 4096, bits=4, group_size=64)),
                ("model.layers.0.mlp.gate_proj", FakeQL(12288, 4096, bits=4, group_size=64)),
            ]

        def parameters(self):
            return [("p", _FakeArray((5 * 1024**3,), 1))]

    seen_allow_gdn = []

    def _spy_attach(model, **kwargs):
        seen_allow_gdn.append(kwargs["allow_gdn"])
        return w8a8.plan_w8a8_shadow(model, group=kwargs["group"], allow_gdn=kwargs["allow_gdn"]), 0.0

    monkeypatch.setattr(w8a8, "attach_w8a8_prefill_shadow", _spy_attach)
    monkeypatch.setenv("MLX_OMARCHY_W8A8_PREFILL", "auto")
    monkeypatch.delenv("MLX_OMARCHY_W8A8_DISABLE_GDN", raising=False)

    class FakeProviderDefault:
        def load(self, *a, **k):
            return (FakeGDNModel(), "tok")

    w8a8.install_w8a8_prefill_shadow(types.SimpleNamespace(ModelProvider=FakeProviderDefault))
    FakeProviderDefault().load()
    assert seen_allow_gdn == [True]

    monkeypatch.setenv("MLX_OMARCHY_W8A8_DISABLE_GDN", "1")

    class FakeProviderOptOut:
        def load(self, *a, **k):
            return (FakeGDNModel(), "tok")

    w8a8.install_w8a8_prefill_shadow(types.SimpleNamespace(ModelProvider=FakeProviderOptOut))
    FakeProviderOptOut().load()
    assert seen_allow_gdn == [True, False]


class _OneLayerModel:
    def __init__(self, layer):
        self.layer = layer

    def named_modules(self):
        return [("model.layers.0.mlp.gate_proj", self.layer)]

    def parameters(self):
        return []


def _hooked_provider(monkeypatch, quantize):
    """The load hook, running the real attach, on a stand-in for mlx-lm 0.31.3's ModelProvider.

    mlx_lm.server calls load() at startup and again for every request it does not batch: a request
    with a seed, any request with a draft model, and the first request. load() then returns the
    model it already holds. scripts/patch-mlx-lm-adapter-switch.py also keeps the model when only
    the adapter changes. `quantize(layer)` stands in for building one layer's int8 copy."""
    w8a8, FakeQL, _ = _make_fake_env(monkeypatch)
    for name in [k for k in os.environ if k.startswith("MLX_OMARCHY_W8A8_")]:
        monkeypatch.delenv(name)
    monkeypatch.setattr(w8a8.mx, "float32", "float32", raising=False)
    monkeypatch.setattr(w8a8.mx, "eval", lambda *a: None, raising=False)
    monkeypatch.setattr(w8a8.mx, "zeros", lambda shape, dtype=None: _FakeArray(shape, 4), raising=False)
    monkeypatch.setattr(w8a8, "_dequantize_and_quantize_channelwise_i8", lambda mod, **_k: quantize(mod))

    class Layer(FakeQL):
        def __contains__(self, key):
            return key in self._d

    class ModelProvider:
        def __init__(self):
            self.model_path = self.model = None

        def load(self, model_path, adapter_path=None, draft_model_path=None):
            if self.model_path != model_path:
                self.model = None
                self.model = _OneLayerModel(Layer(2560, 2560))
                self.model_path = model_path
            return self.model, "tok"

    w8a8.install_w8a8_prefill_shadow(types.SimpleNamespace(ModelProvider=ModelProvider))
    return ModelProvider()


def test_shadow_is_built_once_while_the_same_model_serves_requests(monkeypatch):
    built = []

    def quantize(layer):
        built.append(id(layer))
        return "w_i8", "w_scale"

    provider = _hooked_provider(monkeypatch, quantize)
    model, _ = provider.load("base")
    for request in (("base",), ("base",), ("base", "adapter-a"), ("base",)):
        assert provider.load(*request) == (model, "tok")
    assert built == [id(model.layer)]
    # The one copy is still attached, so prefill keeps using it.
    assert id(model.layer) in model.layer._w8a8_shadow_state.dense


def test_a_model_loaded_later_gets_its_own_shadow(monkeypatch):
    built = []

    def quantize(layer):
        built.append(layer)
        return "w_i8", "w_scale"

    provider = _hooked_provider(monkeypatch, quantize)
    layers = [provider.load(path)[0].layer for path in ("a", "b", "a")]
    assert len({id(layer) for layer in layers}) == 3
    assert [id(layer) for layer in built] == [id(layer) for layer in layers]


def test_a_failed_shadow_build_is_not_repeated_on_every_request(monkeypatch):
    attempts = []

    def quantize(layer):
        attempts.append(id(layer))
        raise RuntimeError("out of memory")

    provider = _hooked_provider(monkeypatch, quantize)
    model, _ = provider.load("base")
    for _ in range(3):
        assert provider.load("base") == (model, "tok")  # serving goes on with the 4-bit weights
    assert len(attempts) == 1


def _fake_shadow_buffers(layer):
    rows, packed_cols = layer["weight"].shape
    return _FakeArray((rows, packed_cols * (32 // layer.bits))), _FakeArray((rows,), 4)


def _shadow_refs(layer):
    state = layer._w8a8_shadow_state
    weight, scale, bias, *_ = state.dense[id(layer)]
    return tuple(weakref.ref(obj) for obj in (state, weight, scale, bias))


def test_replacing_a_model_releases_its_shadow_buffers(monkeypatch):
    provider = _hooked_provider(monkeypatch, _fake_shadow_buffers)
    old, _ = provider.load("a")
    replaced = weakref.ref(old)
    refs = _shadow_refs(old.layer)
    new, _ = provider.load("b")
    # An in-flight owner may still be using the old model. Holding it through
    # the switch also rules out Python reusing its id for the new model.
    assert new is not old
    assert all(ref() is not None for ref in refs)
    del old
    gc.collect()
    assert replaced() is None
    assert all(ref() is None for ref in refs)
    assert id(new.layer) in new.layer._w8a8_shadow_state.dense


def test_explicit_detach_releases_shadow_without_unloading_base(monkeypatch):
    provider = _hooked_provider(monkeypatch, _fake_shadow_buffers)
    from mlx_omarchy_serve.w8a8_prefill import detach_w8a8_prefill_shadow

    model, _ = provider.load("a")
    refs = _shadow_refs(model.layer)
    base_weight = model.layer["weight"]

    detach_w8a8_prefill_shadow(model)
    gc.collect()
    assert not hasattr(model.layer, "_w8a8_shadow_state")
    assert all(ref() is None for ref in refs)
    assert provider.model is model
    assert model.layer["weight"] is base_weight
