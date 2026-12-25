"""Tests for scripts/patch-mlx-lm-adapter-switch.py and in-place LoRA switching.

Covers both the patcher contract (0.31.3 & 0.32.0 server.py anchors,
idempotence, refusal on unrecognized content, apply-mlx-lm-patches.sh wiring)
and the runtime invariants of _OmarchyAdapterRegistry + ModelProvider:
- base weights load exactly once across base <-> A <-> B <-> base;
- resident adapters wrap shared base layer objects (zero weight copies);
- switching back to no adapter restores exact unwrapped base objects and
  bit-for-bit identical base output;
- A, base, A, base yields two distinct, stable outputs (with dropout eval'd);
- partial layer subsets (num_layers) restore non-overlapping slots to base;
- invalid / mismatched / base-overwriting adapters fail atomically without
  mutating the active model;
- LRU eviction bounds resident adapter count without reloading base;
- full fine-tune and MLX_OMARCHY_INPLACE_ADAPTER_SWITCH=0 fall back cleanly;
- Hugging Face PEFT adapters (adapter_model.safetensors) load without conversion,
  scale by lora_alpha / r, swap with mlx-lm adapters, and reset to exact base;
- PEFT options and tensors the loader cannot reproduce are refused atomically.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import itertools
import json
import math
import os
import py_compile
import re
import subprocess
import sys
import textwrap
import types
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
PATCHER = REPO / "scripts" / "patch-mlx-lm-adapter-switch.py"
APPLY_SCRIPT = REPO / "scripts" / "apply-mlx-lm-patches.sh"

# The condition in ResponseGenerator._generate that adds a request to the open batch.
BATCH_STUB = '''

class ResponseGenerator:
    def __init__(self, model_provider):
        self.model_provider = model_provider

    def joins_open_batch(self, batch_generator, current_model, current_model_key, args):
        return (
                    batch_generator is not None
                    and current_model == args.model
                    and self._is_batchable(args)
        )

    def _is_batchable(self, args):
        return True
'''

SERVER_STUB_031 = textwrap.dedent(
    '''\
    import argparse
    import json
    import logging
    import time
    from pathlib import Path
    from typing import Any, Dict, List, Optional, Tuple

    import mlx.core as mx

    from .models.cache import make_prompt_cache
    from .utils import load, sharded_load


    class ModelProvider:
        def __init__(self, cli_args: argparse.Namespace):
            """Load models on demand and persist them across the whole process."""
            self.cli_args = cli_args
            self.model_key = None
            self.model = None
            self.tokenizer = None
            self.draft_model = None
            self.is_batchable = False

            group = mx.distributed.init()
            self.pipeline_group = group if group.size() > 1 and cli_args.pipeline else None
            self.tensor_group = (
                group if group.size() > 1 and not cli_args.pipeline else None
            )
            self.is_distributed = group.size() > 1

            self._model_map = {}
            self._adapter_map = {}
            self._draft_model_map = {}
            self._model_map["default_model"] = self.cli_args.model
            self._adapter_map["default_model"] = self.cli_args.adapter_path
            self._draft_model_map["default_model"] = self.cli_args.draft_model

            self._tokenizer_config = {
                "trust_remote_code": True if cli_args.trust_remote_code else None
            }
            if cli_args.chat_template:
                self._tokenizer_config["chat_template"] = cli_args.chat_template

        def _load(self, model_path, adapter_path=None, draft_model_path=None):
            if self.is_distributed and (
                adapter_path is not None or draft_model_path is not None
            ):
                raise ValueError(
                    "Loading with adapters or draft models not supported in distributed mode"
                )

            # Remove the old model if it exists.
            self.model_key = None
            self.model = None
            self.tokenizer = None
            self.draft_model = None

            if self.is_distributed:
                model, tokenizer = sharded_load(
                    model_path,
                    pipeline_group=self.pipeline_group,
                    tensor_group=self.tensor_group,
                    tokenizer_config=self._tokenizer_config,
                )
            else:
                model, tokenizer = load(
                    model_path,
                    adapter_path=adapter_path,
                    tokenizer_config=self._tokenizer_config,
                )

            draft_model = None
            if draft_model_path is not None:
                draft_model, _ = load(draft_model_path)

            is_batchable = draft_model is None
            is_batchable = is_batchable and all(
                hasattr(c, "merge") for c in make_prompt_cache(model)
            )

            self.model_key = (model_path, adapter_path, draft_model_path)
            self.model = model
            self.tokenizer = tokenizer
            self.draft_model = draft_model
            self.is_batchable = is_batchable

        def load_default(self):
            if self._model_map["default_model"] is not None:
                self.load("default_model", None, "default_model")

        def load(self, model_path, adapter_path=None, draft_model_path=None):
            model_path = self._model_map.get(model_path, model_path)
            adapter_path = self._adapter_map.get(model_path, adapter_path)
            draft_model_path = self._draft_model_map.get(draft_model_path, draft_model_path)

            model_key = (model_path, adapter_path, draft_model_path)
            if self.model_key != model_key:
                self._load(*model_key)

            return self.model, self.tokenizer
    '''
) + BATCH_STUB

SERVER_STUB_032 = textwrap.dedent(
    '''\
    import argparse
    import gc
    import json
    import logging
    import time
    from pathlib import Path
    from typing import Any, Dict, List, Optional, Tuple

    import mlx.core as mx

    from .models.cache import make_prompt_cache
    from .utils import load, sharded_load


    class ModelProvider:
        def __init__(self, cli_args: argparse.Namespace):
            """Load models on demand and persist them across the whole process."""
            self.cli_args = cli_args
            self.model_key = None
            self.model = None
            self.tokenizer = None
            self.draft_model = None
            self.is_batchable = False

            group = mx.distributed.init()
            self.pipeline_group = group if group.size() > 1 and cli_args.pipeline else None
            self.tensor_group = (
                group if group.size() > 1 and not cli_args.pipeline else None
            )
            self.is_distributed = group.size() > 1

            self._model_map = {}
            self._adapter_map = {}
            self._draft_model_map = {}
            self._model_map["default_model"] = self.cli_args.model
            self._adapter_map["default_model"] = self.cli_args.adapter_path
            self._draft_model_map["default_model"] = self.cli_args.draft_model

            self._tokenizer_config = {"trust_remote_code": cli_args.trust_remote_code}
            if cli_args.chat_template:
                self._tokenizer_config["chat_template"] = cli_args.chat_template

        def reset(self) -> None:
            self.model_key = None
            self.model = None
            self.tokenizer = None
            self.draft_model = None
            self.is_batchable = False

        def _load(self, model_path, adapter_path=None, draft_model_path=None):
            if self.is_distributed and (
                adapter_path is not None or draft_model_path is not None
            ):
                raise ValueError(
                    "Loading with adapters or draft models not supported in distributed mode"
                )

            self.reset()
            gc.collect()
            mx.clear_cache()

            if self.is_distributed:
                model, tokenizer = sharded_load(
                    model_path,
                    pipeline_group=self.pipeline_group,
                    tensor_group=self.tensor_group,
                    tokenizer_config=self._tokenizer_config,
                    trust_remote_code=self.cli_args.trust_remote_code,
                )
            else:
                model, tokenizer = load(
                    model_path,
                    adapter_path=adapter_path,
                    tokenizer_config=self._tokenizer_config,
                    trust_remote_code=self.cli_args.trust_remote_code,
                )

            draft_model = None
            if draft_model_path is not None:
                draft_model, _ = load(draft_model_path)

            is_batchable = draft_model is None
            is_batchable = is_batchable and all(
                hasattr(c, "merge") for c in make_prompt_cache(model)
            )

            self.model_key = (model_path, adapter_path, draft_model_path)
            self.model = model
            self.tokenizer = tokenizer
            self.draft_model = draft_model
            self.is_batchable = is_batchable

        def load_default(self):
            if self._model_map["default_model"] is not None:
                self.load("default_model", None, "default_model")

        def load(self, model_path, adapter_path=None, draft_model_path=None):
            adapter_path = self._adapter_map.get(model_path, adapter_path)
            model_path = self._model_map.get(model_path, model_path)
            draft_model_path = self._draft_model_map.get(draft_model_path, draft_model_path)

            model_key = (model_path, adapter_path, draft_model_path)
            if self.model_key != model_key:
                self._load(*model_key)

            return self.model, self.tokenizer
    '''
) + BATCH_STUB


def _make_venv(tmp_path: Path, text: str) -> tuple[Path, Path]:
    pkg = tmp_path / "lib" / "python3.14" / "site-packages" / "mlx_lm"
    pkg.mkdir(parents=True)
    target = pkg / "server.py"
    target.write_text(text, encoding="utf-8")
    return tmp_path, target


def _run_patcher(venv: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(PATCHER), str(venv)],
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize(
    "series,stub",
    [("0.31.3", SERVER_STUB_031), ("0.32.0", SERVER_STUB_032)],
    ids=["0.31.3", "0.32.0"],
)
def test_patcher_applies_once_and_is_idempotent(tmp_path, series, stub):
    venv, target = _make_venv(tmp_path, stub)
    first = _run_patcher(venv)
    assert first.returncode == 0, first.stdout + first.stderr
    assert "patched:" in first.stdout
    py_compile.compile(str(target), doraise=True)
    after_first = target.read_text(encoding="utf-8")
    assert "class _OmarchyAdapterRegistry:" in after_first
    assert "_INPLACE_ADAPTER_SWITCH" in after_first
    if series == "0.32.0":
        assert "def reset(self) -> None:\n        self.model_key = None" in after_first

    second = _run_patcher(venv)
    assert second.returncode == 0, second.stdout + second.stderr
    assert "already patched:" in second.stdout
    assert target.read_text(encoding="utf-8") == after_first


@pytest.mark.parametrize(
    "old,new",
    [
        ("self._load(*model_key)", "self._reload(*model_key)"),
        ("current_model == args.model", "current_model is args.model"),
    ],
    ids=["load", "batch"],
)
def test_patcher_refuses_unrecognized_content(tmp_path, old, new):
    bad = SERVER_STUB_031.replace(old, new)
    venv, target = _make_venv(tmp_path, bad)
    res = _run_patcher(venv)
    assert res.returncode != 0
    assert "refusing" in (res.stdout + res.stderr)
    assert target.read_text(encoding="utf-8") == bad


def test_wired_into_apply_script_and_install_fetch_pattern():
    apply_text = APPLY_SCRIPT.read_text(encoding="utf-8")
    assert 'scripts/patch-mlx-lm-adapter-switch.py' in apply_text
    # install.sh and test_documented_patch_paths.py discover helpers with this exact regex.
    helpers = set(re.findall(r"scripts/([a-z0-9_-]+\.py)", apply_text))
    assert "patch-mlx-lm-adapter-switch.py" in helpers


# ---------------------------------------------------------------------------
# Behavioral tests for the patched ModelProvider + _OmarchyAdapterRegistry
# (runs everywhere without requiring MLX hardware/wheels).


class _FakeTensor:
    """Minimal 2D float matrix supporting @, +, *, shape, and exact value equality."""

    def __init__(self, rows: list[list[float]]):
        self.rows = [[float(v) for v in r] for r in rows]
        self.shape = (len(self.rows), len(self.rows[0]) if self.rows else 0)

    def __matmul__(self, other: "_FakeTensor") -> "_FakeTensor":
        assert self.shape[1] == other.shape[0], (self.shape, other.shape)
        out = []
        for i in range(self.shape[0]):
            row = []
            for j in range(other.shape[1]):
                s = 0.0
                for k in range(self.shape[1]):
                    s += self.rows[i][k] * other.rows[k][j]
                row.append(s)
            out.append(row)
        return _FakeTensor(out)

    def __add__(self, other: "_FakeTensor") -> "_FakeTensor":
        assert self.shape == other.shape
        return _FakeTensor(
            [
                [self.rows[i][j] + other.rows[i][j] for j in range(self.shape[1])]
                for i in range(self.shape[0])
            ]
        )

    def __rmul__(self, scalar: float) -> "_FakeTensor":
        return _FakeTensor([[scalar * v for v in r] for r in self.rows])

    @property
    def T(self) -> "_FakeTensor":
        return _FakeTensor(
            [[self.rows[i][j] for i in range(self.shape[0])] for j in range(self.shape[1])]
        )

    def tolist(self) -> list[list[float]]:
        return [list(r) for r in self.rows]

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _FakeTensor) and self.rows == other.rows


class _FakeModule:
    def __init__(self):
        self.training = True

    def eval(self):
        self.training = False
        for _, child in self.named_modules():
            if child is not self and isinstance(child, _FakeModule):
                child.training = False
        return self

    def named_modules(self, prefix: str = ""):
        out = [(prefix, self)]
        for k, v in self.__dict__.items():
            if k.startswith("_") or k == "training":
                continue
            sub = f"{prefix}.{k}" if prefix else k
            if isinstance(v, _FakeModule):
                out.extend(v.named_modules(sub))
            elif isinstance(v, list):
                for idx, elem in enumerate(v):
                    if isinstance(elem, _FakeModule):
                        out.extend(elem.named_modules(f"{sub}.{idx}"))
        return out

    def apply_to_modules(self, fn):
        for p, m in self.named_modules():
            if p:
                fn(p, m)

    def load_weights(self, weights, strict=True):
        for k, v in weights:
            setattr(self, k, v)


class _FakeLinear(_FakeModule):
    def __init__(self, weight: _FakeTensor):
        super().__init__()
        self.weight = weight

    def __call__(self, x: _FakeTensor) -> _FakeTensor:
        return x @ self.weight.T


class _FakeLoRALinear(_FakeModule):
    @staticmethod
    def from_base(linear: _FakeLinear, r: int = 2, dropout: float = 0.0, scale: float = 1.0):
        out_dim, in_dim = linear.weight.shape
        mod = _FakeLoRALinear(in_dim, out_dim, r=r, dropout=dropout, scale=scale)
        mod.linear = linear
        return mod

    def __init__(self, in_dim: int, out_dim: int, r: int = 2, dropout: float = 0.0, scale: float = 1.0):
        super().__init__()
        self.linear = None
        self.dropout_p = dropout
        self.scale = scale
        self.lora_a = _FakeTensor([[0.0] * r for _ in range(in_dim)])
        self.lora_b = _FakeTensor([[0.0] * out_dim for _ in range(r)])

    def __call__(self, x: _FakeTensor) -> _FakeTensor:
        if self.training and self.dropout_p > 0.0:
            raise AssertionError("LoRA module executed in training mode with dropout > 0")
        y = self.linear(x)
        z = (x @ self.lora_a) @ self.lora_b
        return y + (self.scale * z)


class _FakeDoRALinear(_FakeLoRALinear):
    @staticmethod
    def from_base(linear: _FakeLinear, r: int = 2, dropout: float = 0.0, scale: float = 1.0):
        out_dim, in_dim = linear.weight.shape
        mod = _FakeDoRALinear(in_dim, out_dim, r=r, dropout=dropout, scale=scale)
        mod.linear = linear
        mod.m = _FakeTensor([[1.0] * out_dim])
        return mod


class _FakeSwitchLinear(_FakeModule):
    pass


class _FakeEmbedding(_FakeModule):
    pass


class _FakeBlock(_FakeModule):
    def __init__(self, idx: int):
        super().__init__()
        # Deterministic distinct 2x2 weights per layer
        self.self_attn = _FakeModule()
        self.self_attn.q_proj = _FakeLinear(_FakeTensor([[1.0 + 0.1 * idx, 0.2], [0.0, 1.0]]))
        self.self_attn.v_proj = _FakeLinear(_FakeTensor([[1.0, 0.0], [0.3, 1.0 + 0.1 * idx]]))

    def __call__(self, x: _FakeTensor) -> _FakeTensor:
        return self.self_attn.v_proj(self.self_attn.q_proj(x))


class _FakeTransformer(_FakeModule):
    def __init__(self, n_layers: int = 4, tag: str = "base"):
        super().__init__()
        self.tag = tag
        self.model = _FakeModule()
        self.model.layers = [_FakeBlock(i) for i in range(n_layers)]
        self.eval()

    @property
    def layers(self):
        return self.model.layers

    def __call__(self, x: _FakeTensor) -> _FakeTensor:
        h = x
        for layer in self.layers:
            h = layer(h)
        return h


def _write_adapter(
    adapter_dir: Path,
    *,
    weights: dict[str, list[list[float]]],
    num_layers: int = -1,
    rank: int = 2,
    scale: float = 2.0,
    dropout: float = 0.0,
    keys: list[str] | None = None,
    fine_tune_type: str = "lora",
) -> Path:
    adapter_dir.mkdir(parents=True, exist_ok=True)
    lora_params: dict[str, object] = {"rank": rank, "scale": scale, "dropout": dropout}
    if keys is not None:
        lora_params["keys"] = keys
    cfg = {
        "fine_tune_type": fine_tune_type,
        "num_layers": num_layers,
        "lora_parameters": lora_params,
    }
    (adapter_dir / "adapter_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (adapter_dir / "adapters.safetensors").write_text(json.dumps(weights), encoding="utf-8")
    return adapter_dir


def _load_patched_server_module(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    stub: str = SERVER_STUB_031,
    env_overrides: dict[str, str] | None = None,
):
    """Patch a server.py stub and execute it against lightweight fake mlx/mlx_lm modules."""
    if env_overrides:
        for k, v in env_overrides.items():
            monkeypatch.setenv(k, v)

    venv, server_file = _make_venv(tmp_path / "venv", stub)
    res = _run_patcher(venv)
    assert res.returncode == 0, res.stdout + res.stderr

    eval_calls: list[int] = []
    load_calls: list[tuple[str, str | None]] = []

    fake_mx = types.ModuleType("mlx")
    fake_mx_core = types.ModuleType("mlx.core")

    class _FakeGroup:
        def size(self):
            return 1

    fake_mx_core.distributed = types.SimpleNamespace(init=lambda: _FakeGroup())
    fake_mx_core.clear_cache = lambda: None

    def _fake_mx_load(path: str):
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return {k: _FakeTensor(v) for k, v in raw.items()}

    def _fake_mx_eval(*arrays):
        eval_calls.append(len(arrays))

    fake_mx_core.load = _fake_mx_load
    fake_mx_core.eval = _fake_mx_eval
    fake_mx_core.contiguous = lambda a: a

    fake_mx_nn = types.ModuleType("mlx.nn")
    fake_mx_nn.Module = _FakeModule
    fake_mx_nn.Linear = _FakeLinear
    fake_mx_nn.QuantizedLinear = _FakeLinear
    fake_mx_nn.Embedding = _FakeEmbedding
    fake_mx_nn.QuantizedEmbedding = _FakeEmbedding

    fake_pkg = types.ModuleType("mlx_lm_testpkg")
    fake_pkg.__path__ = []
    fake_models = types.ModuleType("mlx_lm_testpkg.models")
    fake_models.__path__ = []
    fake_cache = types.ModuleType("mlx_lm_testpkg.models.cache")
    fake_cache.make_prompt_cache = lambda model: [types.SimpleNamespace(merge=lambda *a: None)]
    fake_switch = types.ModuleType("mlx_lm_testpkg.models.switch_layers")
    fake_switch.SwitchLinear = _FakeSwitchLinear
    fake_switch.QuantizedSwitchLinear = _FakeSwitchLinear
    fake_tuner = types.ModuleType("mlx_lm_testpkg.tuner")
    fake_tuner.__path__ = []
    fake_lora = types.ModuleType("mlx_lm_testpkg.tuner.lora")
    fake_lora.LoRALinear = _FakeLoRALinear
    fake_lora.LoRASwitchLinear = _FakeLoRALinear
    fake_lora.LoRAEmbedding = _FakeLoRALinear
    fake_dora = types.ModuleType("mlx_lm_testpkg.tuner.dora")
    fake_dora.DoRALinear = _FakeDoRALinear
    fake_dora.DoRAEmbedding = _FakeLoRALinear

    fake_utils = types.ModuleType("mlx_lm_testpkg.utils")

    def _fake_load(model_path, adapter_path=None, **_kwargs):
        load_calls.append((model_path, adapter_path))
        return _FakeTransformer(n_layers=4, tag=f"{model_path}:{adapter_path}"), object()

    fake_utils.load = _fake_load
    fake_utils.sharded_load = _fake_load

    for name, mod in {
        "mlx": fake_mx,
        "mlx.core": fake_mx_core,
        "mlx.nn": fake_mx_nn,
        "mlx_lm_testpkg": fake_pkg,
        "mlx_lm_testpkg.models": fake_models,
        "mlx_lm_testpkg.models.cache": fake_cache,
        "mlx_lm_testpkg.models.switch_layers": fake_switch,
        "mlx_lm_testpkg.tuner": fake_tuner,
        "mlx_lm_testpkg.tuner.lora": fake_lora,
        "mlx_lm_testpkg.tuner.dora": fake_dora,
        "mlx_lm_testpkg.utils": fake_utils,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)

    server_mod = types.ModuleType("mlx_lm_testpkg.server")
    server_mod.__package__ = "mlx_lm_testpkg"
    exec(compile(server_file.read_text(encoding="utf-8"), str(server_file), "exec"), server_mod.__dict__)
    return server_mod, load_calls, eval_calls


def _cli_args(model="base-model", adapter_path=None, draft_model=None):
    return argparse.Namespace(
        model=model,
        adapter_path=adapter_path,
        draft_model=draft_model,
        pipeline=False,
        trust_remote_code=False,
        chat_template=None,
        use_default_chat_template=False,
    )


def _adapter_a_weights(scale_val: float = 0.25) -> dict[str, list[list[float]]]:
    w = {}
    for i in range(4):
        w[f"model.layers.{i}.self_attn.q_proj.lora_a"] = [[scale_val, 0.0], [0.0, scale_val]]
        w[f"model.layers.{i}.self_attn.q_proj.lora_b"] = [[1.0, 0.5], [-0.25, 1.0]]
    return w


def _adapter_b_weights(scale_val: float = -0.4) -> dict[str, list[list[float]]]:
    # Only last 2 layers (layers 2 and 3)
    w = {}
    for i in (2, 3):
        w[f"model.layers.{i}.self_attn.v_proj.lora_a"] = [[scale_val, 0.1], [0.0, scale_val]]
        w[f"model.layers.{i}.self_attn.v_proj.lora_b"] = [[0.5, -1.0], [0.75, 0.25]]
    return w


@pytest.mark.parametrize("stub", [SERVER_STUB_031, SERVER_STUB_032], ids=["0.31.3", "0.32.0"])
def test_inplace_switching_single_base_load_bitexact_base_and_stable_alternation(
    tmp_path, monkeypatch, stub
):
    server_mod, load_calls, eval_calls = _load_patched_server_module(tmp_path, monkeypatch, stub=stub)
    adapter_a = _write_adapter(
        tmp_path / "adapter_a",
        weights=_adapter_a_weights(0.25),
        num_layers=-1,
        keys=["self_attn.q_proj"],
        dropout=0.2,  # must be eval'd so inference never triggers training dropout
    )
    adapter_b = _write_adapter(
        tmp_path / "adapter_b",
        weights=_adapter_b_weights(-0.4),
        num_layers=2,
        keys=["self_attn.v_proj"],
    )

    provider = server_mod.ModelProvider(_cli_args())
    x = _FakeTensor([[1.0, -2.0]])

    # 1. Initial unadapted base
    model, _ = provider.load("default_model", None, "default_model")
    assert load_calls == [("base-model", None)]
    assert provider._base_load_count == 1
    orig_q = [layer.self_attn.q_proj for layer in model.layers]
    orig_v = [layer.self_attn.v_proj for layer in model.layers]
    out_base_0 = model(x)
    key_base = provider.model_key

    # 2. A, base, A, base sequence + B
    model_a1, _ = provider.load("default_model", str(adapter_a), "default_model")
    assert model_a1 is model
    assert len(load_calls) == 1  # NO base reload
    assert provider._base_load_count == 1
    assert len(eval_calls) == 1  # adapter A tensors evaluated once on cold load
    # Shared base layers (zero copy)
    for i, layer in enumerate(model.layers):
        assert isinstance(layer.self_attn.q_proj, _FakeLoRALinear)
        assert layer.self_attn.q_proj.linear is orig_q[i]
        assert layer.self_attn.v_proj is orig_v[i]
    out_a1 = model(x)
    key_a = provider.model_key
    assert key_a != key_base
    assert out_a1 != out_base_0

    # Switch back to base
    model_b1, _ = provider.load("default_model", None, "default_model")
    assert model_b1 is model
    assert len(load_calls) == 1
    assert provider.model_key == key_base
    for i, layer in enumerate(model.layers):
        assert layer.self_attn.q_proj is orig_q[i]
        assert layer.self_attn.v_proj is orig_v[i]
    out_base_1 = model(x)
    assert out_base_1 == out_base_0  # bit-for-bit identical

    # Switch back to A (warm — trailing slash must hit the same canonical resident key!)
    model_a2, _ = provider.load("default_model", str(adapter_a) + "/", "default_model")
    assert model_a2 is model
    assert len(load_calls) == 1
    assert len(eval_calls) == 1  # warm hit, no re-load / re-eval
    assert provider.model_key == key_a
    out_a2 = model(x)
    assert out_a2 == out_a1

    # Switch directly A -> B (different layer subset: B only adapts layers 2..3 v_proj)
    provider.load("default_model", str(adapter_b), "default_model")
    assert len(load_calls) == 1
    assert len(eval_calls) == 2
    for i, layer in enumerate(model.layers):
        # All q_proj slots from A must be restored to original base!
        assert layer.self_attn.q_proj is orig_q[i]
        if i in (2, 3):
            assert isinstance(layer.self_attn.v_proj, _FakeLoRALinear)
            assert layer.self_attn.v_proj.linear is orig_v[i]
        else:
            assert layer.self_attn.v_proj is orig_v[i]
    out_b = model(x)
    assert out_b != out_base_0
    assert out_b != out_a1

    # Final switch B -> base (via explicit empty string "")
    provider.load("default_model", "", "default_model")
    assert len(load_calls) == 1
    assert provider.model_key == key_base
    for i, layer in enumerate(model.layers):
        assert layer.self_attn.q_proj is orig_q[i]
        assert layer.self_attn.v_proj is orig_v[i]
    out_base_2 = model(x)
    assert out_base_2 == out_base_0


def test_atomic_rollback_on_invalid_or_mismatched_adapter(tmp_path, monkeypatch):
    server_mod, load_calls, _ = _load_patched_server_module(tmp_path, monkeypatch)
    adapter_a = _write_adapter(
        tmp_path / "adapter_a",
        weights=_adapter_a_weights(0.3),
        keys=["self_attn.q_proj"],
    )
    bad_shape = _write_adapter(
        tmp_path / "bad_shape",
        weights={"model.layers.0.self_attn.q_proj.lora_a": [[1.0, 2.0, 3.0]]},  # wrong shape
        keys=["self_attn.q_proj"],
    )
    bad_base_overwrite = _write_adapter(
        tmp_path / "bad_overwrite",
        weights={"model.layers.0.self_attn.q_proj.linear.weight": [[9.0, 9.0], [9.0, 9.0]]},
        keys=["self_attn.q_proj"],
    )
    bad_unmatched = _write_adapter(
        tmp_path / "bad_unmatched",
        weights={"nonexistent.layer.lora_a": [[1.0, 0.0], [0.0, 1.0]]},
        keys=["self_attn.q_proj"],
    )

    provider = server_mod.ModelProvider(_cli_args())
    x = _FakeTensor([[1.0, 1.0]])
    model, _ = provider.load("default_model", str(adapter_a), "default_model")
    out_a = model(x)
    key_a = provider.model_key

    # 1. Missing directory
    with pytest.raises(FileNotFoundError):
        provider.load("default_model", str(tmp_path / "does_not_exist"), "default_model")
    assert provider.model_key == key_a
    assert model(x) == out_a

    # 2. Wrong tensor shape
    with pytest.raises(ValueError, match="shape"):
        provider.load("default_model", str(bad_shape), "default_model")
    assert provider.model_key == key_a
    assert model(x) == out_a

    # 3. Attempting to overwrite base linear.weight
    with pytest.raises(ValueError, match="base layer weights"):
        provider.load("default_model", str(bad_base_overwrite), "default_model")
    assert provider.model_key == key_a
    assert model(x) == out_a

    # 4. Zero matched weights
    with pytest.raises(ValueError, match="matched no target layers"):
        provider.load("default_model", str(bad_unmatched), "default_model")
    assert provider.model_key == key_a
    assert model(x) == out_a
    assert len(load_calls) == 1


def test_empty_adapter_does_not_replace_active_adapter(tmp_path, monkeypatch):
    server_mod, _, _ = _load_patched_server_module(tmp_path, monkeypatch)
    valid = _write_adapter(tmp_path / "valid", weights=_adapter_a_weights())
    empty = _write_adapter(tmp_path / "empty", weights={})
    provider = server_mod.ModelProvider(_cli_args())
    model, _ = provider.load("default_model", str(valid), "default_model")
    key = provider.model_key
    x = _FakeTensor([[1.0, 1.0]])
    out = model(x)

    with pytest.raises(ValueError, match="empty"):
        provider.load("default_model", str(empty), "default_model")

    assert provider.model_key == key
    assert model(x) == out


def test_default_cli_adapter_path_and_explicit_base_override(tmp_path, monkeypatch):
    server_mod, load_calls, _ = _load_patched_server_module(tmp_path, monkeypatch)
    adapter_a = _write_adapter(
        tmp_path / "adapter_a",
        weights=_adapter_a_weights(0.5),
        keys=["self_attn.q_proj"],
    )
    provider = server_mod.ModelProvider(_cli_args(adapter_path=str(adapter_a)))
    x = _FakeTensor([[2.0, -1.0]])

    # load_default() loads clean base once, then activates default adapter A
    provider.load_default()
    assert load_calls == [("base-model", None)]
    out_default_a = provider.model(x)
    assert provider.model_key[:3] == ("base-model", str(adapter_a.resolve()), None)

    # Explicit "" requests plain base without reloading base weights
    provider.load("default_model", "", "default_model")
    assert len(load_calls) == 1
    out_base = provider.model(x)
    assert out_base != out_default_a
    assert provider.model_key == ("base-model", None, None)

    # Omitting adapter (None) returns to CLI default A without reloading
    provider.load("default_model", None, "default_model")
    assert len(load_calls) == 1
    assert provider.model(x) == out_default_a


def test_lru_eviction_and_reload_without_base_reload(tmp_path, monkeypatch):
    server_mod, load_calls, eval_calls = _load_patched_server_module(
        tmp_path,
        monkeypatch,
        env_overrides={"MLX_OMARCHY_MAX_RESIDENT_ADAPTERS": "2"},
    )
    a = _write_adapter(tmp_path / "a", weights=_adapter_a_weights(0.1), keys=["self_attn.q_proj"])
    b = _write_adapter(tmp_path / "b", weights=_adapter_a_weights(0.2), keys=["self_attn.q_proj"])
    c = _write_adapter(tmp_path / "c", weights=_adapter_a_weights(0.3), keys=["self_attn.q_proj"])

    provider = server_mod.ModelProvider(_cli_args())
    provider.load("default_model", str(a), "default_model")
    provider.load("default_model", str(b), "default_model")
    assert len(provider._adapter_registry.resident_adapters) == 2

    # Loading C evicts LRU (a) while keeping base loaded once
    provider.load("default_model", str(c), "default_model")
    assert len(load_calls) == 1
    assert len(provider._adapter_registry.resident_adapters) == 2
    assert str(a.resolve()) not in provider._adapter_registry.resident_adapters
    assert str(b.resolve()) in provider._adapter_registry.resident_adapters
    assert str(c.resolve()) in provider._adapter_registry.resident_adapters

    # Re-activating a reloads only a's tensors, still 1 base load
    provider.load("default_model", str(a), "default_model")
    assert len(load_calls) == 1
    assert len(eval_calls) == 4


def test_resident_cap_of_one_keeps_only_the_active_adapter(tmp_path, monkeypatch):
    server_mod, _, _ = _load_patched_server_module(
        tmp_path, monkeypatch, env_overrides={"MLX_OMARCHY_MAX_RESIDENT_ADAPTERS": "1"}
    )
    provider = server_mod.ModelProvider(_cli_args())
    for name in ("a", "b"):
        adapter = _write_adapter(
            tmp_path / name, weights=_adapter_a_weights(0.1), keys=["self_attn.q_proj"]
        )
        provider.load("default_model", str(adapter), "default_model")
        assert provider._adapter_registry.resident_adapters == (str(adapter.resolve()),)


def test_kill_switch_and_full_finetune_fallback(tmp_path, monkeypatch):
    # 1. Kill switch MLX_OMARCHY_INPLACE_ADAPTER_SWITCH=0 -> upstream reload on every change
    server_off, load_calls_off, _ = _load_patched_server_module(
        tmp_path / "off",
        monkeypatch,
        env_overrides={"MLX_OMARCHY_INPLACE_ADAPTER_SWITCH": "0"},
    )
    a = _write_adapter(tmp_path / "a", weights=_adapter_a_weights(0.2), keys=["self_attn.q_proj"])
    prov_off = server_off.ModelProvider(_cli_args())
    prov_off.load("default_model", None, "default_model")
    prov_off.load("default_model", str(a), "default_model")
    prov_off.load("default_model", None, "default_model")
    assert len(load_calls_off) == 3

    # 2. fine_tune_type="full" falls back to _load, then base request reloads clean base
    server_on, load_calls_on, _ = _load_patched_server_module(
        tmp_path / "on",
        monkeypatch,
        env_overrides={"MLX_OMARCHY_INPLACE_ADAPTER_SWITCH": "1"},
    )
    full_ft = _write_adapter(
        tmp_path / "full_ft",
        weights=_adapter_a_weights(0.2),
        fine_tune_type="full",
    )
    prov_on = server_on.ModelProvider(_cli_args())
    prov_on.load("default_model", None, "default_model")
    prov_on.load("default_model", str(full_ft), "default_model")
    prov_on.load("default_model", None, "default_model")
    assert load_calls_on == [
        ("base-model", None),
        ("base-model", str(full_ft.resolve())),
        ("base-model", None),
    ]


# ---------------------------------------------------------------------------
# Hugging Face PEFT adapters (adapter_config.json + adapter_model.safetensors).

# Asymmetric on purpose: a missing transpose or swapped A/B changes the output.
PEFT_A = [[0.5, -0.25], [0.125, 1.0]]
PEFT_B = [[1.0, 0.5], [-2.0, 0.75]]


def _peft_weights(
    layers=range(4), module="self_attn.q_proj", prefix="model.layers", a=PEFT_A, b=PEFT_B
) -> dict[str, list[list[float]]]:
    w = {}
    for i in layers:
        stem = f"base_model.model.{prefix}.{i}.{module}"
        w[f"{stem}.lora_A.weight"] = a
        w[f"{stem}.lora_B.weight"] = b
    return w


def _write_peft_adapter(adapter_dir: Path, weights=None, **config) -> Path:
    adapter_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "peft_type": "LORA",
        "r": 2,
        "lora_alpha": 8,
        "lora_dropout": 0.1,
        "target_modules": ["q_proj"],
        "bias": "none",
        "init_lora_weights": True,
        "modules_to_save": None,
        "use_dora": False,
        "use_rslora": False,
        "rank_pattern": {},
        "alpha_pattern": {},
        **config,
    }
    # The order of save_pretrained: weights, then config.
    (adapter_dir / "adapter_model.safetensors").write_text(
        json.dumps(_peft_weights() if weights is None else weights), encoding="utf-8"
    )
    (adapter_dir / "adapter_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    return adapter_dir


def _matvec(matrix, vec):
    return [sum(m * v for m, v in zip(row, vec, strict=True)) for row in matrix]


def _peft_reference(model, x, scales, a=PEFT_A, b=PEFT_B):
    """PEFT's forward, W x + scale * B (A x) on q_proj, without the loader's layout."""
    h = list(x)
    for layer, scale in zip(model.layers, scales, strict=True):
        q = layer.self_attn.q_proj
        base = getattr(q, "linear", q).weight.rows
        delta = _matvec(b, _matvec(a, h))
        h = [w + scale * d for w, d in zip(_matvec(base, h), delta, strict=True)]
        h = _matvec(layer.self_attn.v_proj.weight.rows, h)
    return h


@pytest.mark.parametrize(
    "config,scales",
    [
        ({}, [4.0] * 4),
        ({"lora_alpha": 3}, [1.5] * 4),
        ({"use_rslora": True}, [8 / math.sqrt(2)] * 4),
        ({"alpha_pattern": {"q_proj": 2}}, [1.0] * 4),
        ({"alpha_pattern": {r"layers\.[01]\.self_attn\.q_proj": 2}}, [1.0, 1.0, 4.0, 4.0]),
        # "proj" is not a whole path component, so the pattern must not match.
        ({"alpha_pattern": {"proj": 2}}, [4.0] * 4),
    ],
    ids=["alpha/r", "fractional", "rslora", "alpha_pattern", "alpha_regex", "no_partial_name"],
)
def test_peft_adapter_scaling_matches_peft_forward(tmp_path, monkeypatch, config, scales):
    server_mod, load_calls, _ = _load_patched_server_module(tmp_path, monkeypatch)
    adapter = _write_peft_adapter(tmp_path / "peft", **config)
    provider = server_mod.ModelProvider(_cli_args())
    model, _ = provider.load("default_model", str(adapter), "default_model")

    assert [layer.self_attn.q_proj.scale for layer in model.layers] == pytest.approx(scales)
    got = model(_FakeTensor([[1.0, -2.0]])).tolist()[0]
    assert got == pytest.approx(_peft_reference(model, [1.0, -2.0], scales))
    assert load_calls == [("base-model", None)]


def test_peft_rank_pattern_sets_rank_and_scale_per_module(tmp_path, monkeypatch):
    server_mod, _, _ = _load_patched_server_module(tmp_path, monkeypatch)
    weights = _peft_weights(layers=range(1, 4))
    weights.update(_peft_weights(layers=[0], a=[[0.5, -0.25]], b=[[1.0], [-2.0]]))
    adapter = _write_peft_adapter(
        tmp_path / "peft", weights, rank_pattern={"layers.0.self_attn.q_proj": 1}
    )
    provider = server_mod.ModelProvider(_cli_args())
    model, _ = provider.load("default_model", str(adapter), "default_model")
    assert [layer.self_attn.q_proj.scale for layer in model.layers] == [8.0, 4.0, 4.0, 4.0]
    assert model.layers[0].self_attn.q_proj.lora_a.shape == (2, 1)


@pytest.mark.parametrize("stub", [SERVER_STUB_031, SERVER_STUB_032], ids=["0.31.3", "0.32.0"])
def test_peft_hot_swap_with_mlx_adapter_and_clean_reset(tmp_path, monkeypatch, stub):
    server_mod, load_calls, eval_calls = _load_patched_server_module(tmp_path, monkeypatch, stub=stub)
    peft_q = _write_peft_adapter(tmp_path / "peft_q")
    peft_v = _write_peft_adapter(
        tmp_path / "peft_v", _peft_weights(layers=[3], module="self_attn.v_proj")
    )
    native = _write_adapter(
        tmp_path / "native", weights=_adapter_a_weights(0.25), keys=["self_attn.q_proj"]
    )

    provider = server_mod.ModelProvider(_cli_args())
    x = _FakeTensor([[1.0, -2.0]])
    model, _ = provider.load("default_model", None, "default_model")
    modules = dict(model.named_modules())
    outputs = {"": model(x)}
    order = [peft_q, native, peft_v, "", peft_q, peft_v, native, ""]
    for adapter in order:
        swapped, _ = provider.load("default_model", str(adapter), "default_model")
        assert swapped is model
        out = model(x)
        assert outputs.setdefault(str(adapter), out) == out
    assert len({str(o.rows) for o in outputs.values()}) == 4

    # One base load, one tensor load per adapter, and the exact base objects back.
    assert load_calls == [("base-model", None)]
    assert len(eval_calls) == 3
    restored = dict(model.named_modules())
    assert restored.keys() == modules.keys()
    assert all(restored[path] is modules[path] for path in modules)


def test_peft_dora_loads_magnitude_vector(tmp_path, monkeypatch):
    server_mod, _, _ = _load_patched_server_module(tmp_path, monkeypatch)
    weights = _peft_weights(layers=[2])
    stem = "base_model.model.model.layers.2.self_attn.q_proj"
    weights[f"{stem}.lora_magnitude_vector"] = [[1.5, 0.5]]
    adapter = _write_peft_adapter(tmp_path / "dora", weights, use_dora=True)
    provider = server_mod.ModelProvider(_cli_args())
    model, _ = provider.load("default_model", str(adapter), "default_model")
    q_proj = model.layers[2].self_attn.q_proj
    assert isinstance(q_proj, _FakeDoRALinear)
    assert q_proj.m.rows == [[1.5, 0.5]]


@pytest.mark.parametrize("prefix", ["model.layers", "model.language_model.layers"])
def test_peft_paths_resolve_on_multimodal_nesting(tmp_path, monkeypatch, prefix):
    server_mod, _, _ = _load_patched_server_module(tmp_path, monkeypatch)

    class _Nested(_FakeModule):
        def __init__(self):
            super().__init__()
            self.language_model = _FakeTransformer()

        @property
        def layers(self):
            return self.language_model.layers

    model = _Nested()
    registry = server_mod._OmarchyAdapterRegistry(model)
    adapter = _write_peft_adapter(tmp_path / "peft", _peft_weights(prefix=prefix))
    registry.activate(str(adapter), server_mod._adapter_version(str(adapter)))
    assert all(isinstance(la.self_attn.q_proj, _FakeLoRALinear) for la in model.layers)

    vision = _write_peft_adapter(
        tmp_path / "vision", _peft_weights(prefix="model.vision_tower.layers")
    )
    with pytest.raises(ValueError, match="does not exist on the loaded model"):
        registry.activate(str(vision), server_mod._adapter_version(str(vision)))
    assert registry.active_adapter == str(adapter)


def test_mlx_adapter_config_with_leftover_peft_keys_stays_mlx(tmp_path, monkeypatch):
    server_mod, _, _ = _load_patched_server_module(tmp_path, monkeypatch)
    adapter = _write_adapter(
        tmp_path / "converted", weights=_adapter_a_weights(0.25), keys=["self_attn.q_proj"], scale=3.0
    )
    config = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
    config.update(peft_type="LORA", r=2, lora_alpha=64)
    (adapter / "adapter_config.json").write_text(json.dumps(config), encoding="utf-8")
    provider = server_mod.ModelProvider(_cli_args())
    model, _ = provider.load("default_model", str(adapter), "default_model")
    assert model.layers[0].self_attn.q_proj.scale == 3.0


_Q0 = "base_model.model.model.layers.0.self_attn.q_proj"


@pytest.mark.parametrize(
    "config,extra,match",
    [
        ({"peft_type": "IA3"}, {}, "only LORA"),
        ({"modules_to_save": ["lm_head"]}, {}, "modules_to_save"),
        ({"bias": "all"}, {}, "bias=all"),
        ({"init_lora_weights": "pissa_niter_4"}, {}, "init_lora_weights=pissa_niter_4"),
        ({"layer_replication": [[0, 2]]}, {}, "layer_replication"),
        ({"r": 0}, {}, "invalid rank 0"),
        ({"r": 4}, {}, "rank 2 in lora_A and 2 in lora_B, but its config gives rank 4"),
        ({"rank_pattern": {"layers.3.self_attn.q_proj": 1}}, {}, "layers.3.*config gives rank 1"),
        ({}, {f"{_Q0}.lora_B.weight": [[1.0], [-2.0]]}, "rank 2 in lora_A and 1 in lora_B"),
        ({"lora_alpha": None}, {}, "invalid lora_alpha None"),
        ({"lora_alpha": math.nan}, {}, "invalid lora_alpha nan"),
        ({"alpha_pattern": {"q_proj": math.inf}}, {}, "invalid lora_alpha inf"),
        ({"use_rslora": "false"}, {}, "use_rslora must be a boolean"),
        ({"use_dora": "false"}, {}, "use_dora must be a boolean"),
        ({"use_dora": True}, {}, "expected .*'m'"),
        ({}, {f"{_Q0}.lora_magnitude_vector": [[1.0, 1.0]]}, "has tensors"),
        ({}, {f"{_Q0}.lora_B.weight": None}, "has tensors"),
        ({}, {f"{_Q0}.base_layer.weight": [*PEFT_A, [0.0, 0.0]]}, "resized base layer"),
        ({}, {f"{_Q0}.base_layer.bias": PEFT_A}, "Unsupported PEFT adapter tensor"),
        ({}, {"base_model.model.lm_head.base_layer.weight": PEFT_A}, "has tensors"),
        ({}, {"model.layers.0.self_attn.q_proj.lora_A.weight": PEFT_A}, "Unsupported PEFT adapter tensor"),
        (
            {},
            {k.replace("layers.0", "layers.9"): v for k, v in _peft_weights(layers=[0]).items()},
            "does not exist on the loaded model",
        ),
        ({}, _peft_weights(layers=[0], module="self_attn"), "only linear layers"),
        ({}, _peft_weights(layers=[0], prefix="layers"), "both map to"),
    ],
)
def test_peft_refusals_keep_the_active_adapter(tmp_path, monkeypatch, config, extra, match):
    server_mod, load_calls, _ = _load_patched_server_module(tmp_path, monkeypatch)
    good = _write_peft_adapter(tmp_path / "good")
    weights = {k: v for k, v in {**_peft_weights(), **extra}.items() if v is not None}
    bad = _write_peft_adapter(tmp_path / "bad", weights, **config)

    provider = server_mod.ModelProvider(_cli_args())
    x = _FakeTensor([[1.0, 1.0]])
    model, _ = provider.load("default_model", str(good), "default_model")
    out, key = model(x), provider.model_key
    with pytest.raises(ValueError, match=match):
        provider.load("default_model", str(bad), "default_model")
    assert provider.model_key == key
    assert model(x) == out
    assert str(bad.resolve()) not in provider._adapter_registry.resident_adapters
    assert len(load_calls) == 1


def test_peft_copy_of_the_frozen_base_layer_is_ignored(tmp_path, monkeypatch):
    # save_pretrained adds this copy by default when lm_head is a LoRA target.
    server_mod, _, _ = _load_patched_server_module(tmp_path, monkeypatch)
    plain = _write_peft_adapter(tmp_path / "plain")
    copy = _write_peft_adapter(
        tmp_path / "copy", {**_peft_weights(), f"{_Q0}.base_layer.weight": [[9.0, 9.0], [9.0, 9.0]]}
    )
    provider = server_mod.ModelProvider(_cli_args())
    x = _FakeTensor([[1.0, -2.0]])
    model, _ = provider.load("default_model", None, "default_model")
    base = model(x)
    provider.load("default_model", str(plain), "default_model")
    want = model(x)
    provider.load("default_model", str(copy), "default_model")
    assert model(x) == want
    provider.load("default_model", "", "default_model")
    assert model(x) == base


def test_peft_config_without_safetensors_names_the_missing_file(tmp_path, monkeypatch):
    server_mod, _, _ = _load_patched_server_module(tmp_path, monkeypatch)
    adapter = _write_peft_adapter(tmp_path / "peft")
    (adapter / "adapter_model.safetensors").rename(adapter / "adapter_model.bin")
    provider = server_mod.ModelProvider(_cli_args())
    with pytest.raises(FileNotFoundError, match="adapter_model.safetensors"):
        provider.load("default_model", str(adapter), "default_model")


def _joins_open_batch(server_mod, provider, adapter) -> bool:
    """Whether a request for the bound adapter is served without another load()."""
    request = argparse.Namespace(model="default_model", adapter=adapter, draft="default_model")
    return server_mod.ResponseGenerator(provider).joins_open_batch(
        object(), request, provider.model_key, argparse.Namespace(model=request)
    )


def _save_again(write, adapter_dir: Path, *args, **kwargs) -> None:
    """Rewrite an adapter in place, with an mtime that differs on any clock resolution."""
    write(adapter_dir, *args, **kwargs)
    for file in adapter_dir.iterdir():
        stat = file.stat()
        os.utime(file, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))


@pytest.mark.parametrize("stub", [SERVER_STUB_031, SERVER_STUB_032], ids=["0.31.3", "0.32.0"])
@pytest.mark.parametrize("fmt", ["peft", "mlx"])
def test_adapter_saved_again_to_the_same_path_is_read_again(tmp_path, monkeypatch, stub, fmt):
    server_mod, load_calls, eval_calls = _load_patched_server_module(tmp_path, monkeypatch, stub=stub)
    if fmt == "peft":
        write, old, new = _write_peft_adapter, {}, {"lora_alpha": 2}
    else:
        write = _write_adapter
        old = {"weights": _adapter_a_weights(0.25), "keys": ["self_attn.q_proj"]}
        new = {**old, "weights": _adapter_a_weights(0.5)}
    adapter, fresh = tmp_path / "adapter", tmp_path / "fresh"
    write(adapter, **old)
    write(fresh, **new)

    provider = server_mod.ModelProvider(_cli_args())
    x = _FakeTensor([[1.0, -2.0]])
    model, _ = provider.load("default_model", str(fresh), "default_model")
    want = model(x)
    provider.load("default_model", str(adapter), "default_model")
    before, old_key = model(x), provider.model_key
    assert before != want

    # Unchanged files: the resident copy and its prompt-cache key are used again.
    provider.load("default_model", "", "default_model")
    provider.load("default_model", str(adapter), "default_model")
    assert (model(x), provider.model_key, len(eval_calls)) == (before, old_key, 2)

    # Saved again, both while another adapter is bound and while this one is.
    provider.load("default_model", "", "default_model")
    _save_again(write, adapter, **new)
    provider.load("default_model", str(adapter), "default_model")
    assert model(x) == want
    # The server's prompt cache is keyed on model_key: old KV must not be reused.
    assert provider.model_key != old_key
    assert _joins_open_batch(server_mod, provider, str(adapter))
    _save_again(write, adapter, **old)
    assert not _joins_open_batch(server_mod, provider, str(adapter))
    provider.load("default_model", str(adapter), "default_model")
    assert model(x) == before
    assert _joins_open_batch(server_mod, provider, str(adapter))
    provider.load("default_model", "", "default_model")
    assert _joins_open_batch(server_mod, provider, "")
    assert len(load_calls) == 1


@pytest.mark.parametrize("stub", [SERVER_STUB_031, SERVER_STUB_032], ids=["0.31.3", "0.32.0"])
@pytest.mark.parametrize("where", ["adapter", "parent", "command line"])
def test_repointed_link_closes_the_open_batch(tmp_path, monkeypatch, stub, where):
    server_mod, load_calls, eval_calls = _load_patched_server_module(tmp_path, monkeypatch, stub=stub)
    runs = [tmp_path / "run1", tmp_path / "run2"]
    for run, alpha in zip(runs, (8, 2)):
        _write_peft_adapter(run / "adapter", lora_alpha=alpha)
    link = tmp_path / "latest"
    path = str(link / "adapter") if where == "parent" else str(link)

    def point_at(run):
        link.unlink(missing_ok=True)
        link.symlink_to(run if where == "parent" else run / "adapter")

    point_at(runs[0])
    on_command_line = where == "command line"
    provider = server_mod.ModelProvider(_cli_args(adapter_path=path if on_command_line else None))
    requested = None if on_command_line else path
    x = _FakeTensor([[1.0, -2.0]])
    outputs = []
    for run in (runs[0], runs[1], runs[0]):
        point_at(run)
        assert not _joins_open_batch(server_mod, provider, requested)
        model, _ = provider.load("default_model", requested, "default_model")
        assert _joins_open_batch(server_mod, provider, requested)
        assert provider.model_key[1] == str((run / "adapter").resolve())
        outputs.append(model(x))
    assert outputs[0] == outputs[2] != outputs[1]
    # Pointing back finds the first adapter still resident.
    assert (len(load_calls), len(eval_calls)) == (1, 2)


def test_deleted_working_directory_is_an_error_for_its_adapter_only(tmp_path, monkeypatch):
    server_mod, load_calls, _ = _load_patched_server_module(tmp_path, monkeypatch)
    run = tmp_path / "run"
    adapter = _write_peft_adapter(run / "adapters")
    monkeypatch.chdir(run)
    provider = server_mod.ModelProvider(_cli_args())
    provider.load("default_model", "adapters", "default_model")
    assert _joins_open_batch(server_mod, provider, "adapters")
    for file in adapter.iterdir():
        file.unlink()
    adapter.rmdir()
    run.rmdir()
    # An exception here would end the worker thread, and every later request would hang.
    assert not _joins_open_batch(server_mod, provider, "adapters")
    with pytest.raises(FileNotFoundError, match="adapter path does not exist"):
        provider.load("default_model", "adapters", "default_model")
    provider.load("default_model", "", "default_model")
    assert _joins_open_batch(server_mod, provider, "")
    assert len(load_calls) == 1


@pytest.mark.parametrize("adapter", ["", "adapter"])
def test_kill_switch_keeps_the_batch_open(tmp_path, monkeypatch, adapter):
    server_mod, load_calls, _ = _load_patched_server_module(
        tmp_path, monkeypatch, env_overrides={"MLX_OMARCHY_INPLACE_ADAPTER_SWITCH": "0"}
    )
    path = str(_write_peft_adapter(tmp_path / adapter)) if adapter else ""
    provider = server_mod.ModelProvider(_cli_args())
    provider.load("default_model", path, "default_model")
    # A key that never matched would close and reopen the batch forever.
    assert _joins_open_batch(server_mod, provider, path)
    provider.load("default_model", path, "default_model")
    assert len(load_calls) == 1


def test_broken_or_deleted_resave_is_an_error_not_the_old_weights(tmp_path, monkeypatch):
    server_mod, load_calls, _ = _load_patched_server_module(tmp_path, monkeypatch)
    adapter = _write_peft_adapter(tmp_path / "peft")
    provider = server_mod.ModelProvider(_cli_args())
    x = _FakeTensor([[1.0, -2.0]])
    model, _ = provider.load("default_model", None, "default_model")
    base, base_key = model(x), provider.model_key
    provider.load("default_model", str(adapter), "default_model")
    good, good_key = model(x), provider.model_key

    # While it is the active adapter: refused, and the binding does not move.
    _save_again(_write_peft_adapter, adapter, r=4)
    for _ in range(2):
        with pytest.raises(ValueError, match="config gives rank 4"):
            provider.load("default_model", str(adapter), "default_model")
        assert (model(x), provider.model_key) == (good, good_key)

    # From base: the resident copy of the old files is not a fallback.
    provider.load("default_model", "", "default_model")
    with pytest.raises(ValueError, match="config gives rank 4"):
        provider.load("default_model", str(adapter), "default_model")
    assert (model(x), provider.model_key) == (base, base_key)

    _save_again(_write_peft_adapter, adapter)
    provider.load("default_model", str(adapter), "default_model")
    assert model(x) == good

    for file in list(adapter.iterdir()):
        file.unlink()
    with pytest.raises(FileNotFoundError, match="adapter_config.json"):
        provider.load("default_model", str(adapter), "default_model")
    provider.load("default_model", "", "default_model")
    assert model(x) == base
    assert len(load_calls) == 1


def test_adapter_that_changes_during_the_load_is_refused(tmp_path, monkeypatch):
    server_mod, _, _ = _load_patched_server_module(tmp_path, monkeypatch)
    adapter = _write_peft_adapter(tmp_path / "peft")
    provider = server_mod.ModelProvider(_cli_args())
    x = _FakeTensor([[1.0, -2.0]])
    model, _ = provider.load("default_model", None, "default_model")
    base = model(x)
    with monkeypatch.context() as patch:
        patch.setattr(
            server_mod.mx, "eval", lambda *_: _save_again(_write_peft_adapter, adapter, lora_alpha=2)
        )
        with pytest.raises(RuntimeError, match="changed while it was loading"):
            provider.load("default_model", str(adapter), "default_model")
    assert model(x) == base
    provider.load("default_model", str(adapter), "default_model")
    assert model.layers[0].self_attn.q_proj.scale == 1.0


def _peft_save_halfway(tmp_path, server_mod):
    """An adapter of scale 4 that is resident, then saved again up to the weights."""
    adapter = _write_peft_adapter(tmp_path / "peft")
    provider = server_mod.ModelProvider(_cli_args())
    model, _ = provider.load("default_model", str(adapter), "default_model")
    assert model.layers[0].self_attn.q_proj.scale == 4.0
    config = adapter / "adapter_config.json"
    os.utime(config, ns=(0, config.stat().st_mtime_ns - 60_000_000_000))
    (adapter / "adapter_model.safetensors").write_text(
        json.dumps(_peft_weights(a=PEFT_B, b=PEFT_A)), encoding="utf-8"
    )
    return adapter, provider, model


@pytest.mark.parametrize("ahead", [0.0, 0.5], ids=["same_clock", "file_clock_ahead"])
def test_load_between_the_two_writes_of_a_peft_save_waits_for_the_config(tmp_path, monkeypatch, ahead):
    server_mod, _, _ = _load_patched_server_module(tmp_path, monkeypatch)
    adapter, provider, model = _peft_save_halfway(tmp_path, server_mod)
    written = (adapter / "adapter_model.safetensors").stat().st_mtime
    monkeypatch.setattr(server_mod.time, "time", lambda: written - ahead)
    waits = []

    def write_config_on_the_third_wait(seconds):
        waits.append(seconds)
        if len(waits) == 3:
            _write_peft_adapter(adapter, _peft_weights(a=PEFT_B, b=PEFT_A), lora_alpha=2)

    monkeypatch.setattr(server_mod.time, "sleep", write_config_on_the_third_wait)
    provider.load("default_model", str(adapter), "default_model")
    assert model.layers[0].self_attn.q_proj.scale == 1.0
    assert len(waits) == 3
    # The key names the files that were read, so the next request does not load again.
    assert _joins_open_batch(server_mod, provider, str(adapter))
    provider.load("default_model", str(adapter), "default_model")
    assert len(waits) == 3


def test_weights_that_stay_newer_than_their_config_load_after_a_limited_wait(tmp_path, monkeypatch):
    # A copy or a download can write the config first. That adapter must still load.
    server_mod, _, _ = _load_patched_server_module(tmp_path, monkeypatch)
    adapter, provider, model = _peft_save_halfway(tmp_path, server_mod)
    start = (adapter / "adapter_model.safetensors").stat().st_mtime
    clock = [start]
    monkeypatch.setattr(server_mod.time, "time", lambda: clock[0])
    monkeypatch.setattr(server_mod.time, "sleep", lambda _: clock.append(clock.pop() + 0.5))
    provider.load("default_model", str(adapter), "default_model")
    assert clock[0] - start == pytest.approx(server_mod._PEFT_CONFIG_WAIT_S, abs=0.5)
    assert model.layers[0].self_attn.q_proj.lora_a.rows != PEFT_A

    # Not a new save any more: a later load does not wait.
    before = clock[0]
    provider._adapter_registry._resident.clear()
    provider.load("default_model", "", "default_model")
    provider.load("default_model", str(adapter), "default_model")
    assert clock[0] == before


@pytest.mark.parametrize("saving", [False, True], ids=["stalled-wall-clock", "continuous-saves"])
def test_peft_config_wait_has_a_per_request_deadline(tmp_path, monkeypatch, saving):
    server_mod, _, _ = _load_patched_server_module(tmp_path, monkeypatch)
    adapter, provider, model = _peft_save_halfway(tmp_path, server_mod)
    weights = adapter / "adapter_model.safetensors"
    start = weights.stat().st_mtime_ns
    old_key = provider.model_key
    x = _FakeTensor([[1.0, -2.0]])
    old_output = model(x)
    elapsed = [0.0]
    limit = server_mod._PEFT_CONFIG_WAIT_S
    monkeypatch.setattr(server_mod.time, "monotonic", lambda: elapsed[0])
    monkeypatch.setattr(server_mod.time, "time", lambda: start / 1e9 + (elapsed[0] if saving else 0))

    def advance(seconds):
        assert 0 < seconds <= limit - elapsed[0], "wait went past the request deadline"
        elapsed[0] += 0.5
        if saving:
            os.utime(weights, ns=(start, start + int(elapsed[0] * 1e9)))

    monkeypatch.setattr(server_mod.time, "sleep", advance)
    if saving:
        with pytest.raises(RuntimeError, match="changed .* waiting .* config"):
            provider.load("default_model", str(adapter), "default_model")
        assert (provider.model_key, model(x)) == (old_key, old_output)
    else:
        provider.load("default_model", str(adapter), "default_model")
        assert model(x) != old_output
    assert elapsed[0] == pytest.approx(limit)


def test_mlx_adapter_written_config_first_does_not_wait(tmp_path, monkeypatch):
    server_mod, _, _ = _load_patched_server_module(tmp_path, monkeypatch)
    adapter = _write_adapter(tmp_path / "a", weights=_adapter_a_weights(), keys=["self_attn.q_proj"])
    os.utime(adapter / "adapter_config.json", ns=(0, 0))
    monkeypatch.setattr(server_mod.time, "sleep", lambda _: pytest.fail("waited"))
    server_mod.ModelProvider(_cli_args()).load("default_model", str(adapter), "default_model")


@pytest.mark.parametrize("scale", [math.nan, math.inf, -math.inf, "2.0", None, True])
def test_mlx_adapter_with_an_invalid_scale_is_refused(tmp_path, monkeypatch, scale):
    server_mod, _, _ = _load_patched_server_module(tmp_path, monkeypatch)
    good = _write_adapter(tmp_path / "good", weights=_adapter_a_weights(), keys=["self_attn.q_proj"])
    bad = _write_adapter(tmp_path / "bad", weights=_adapter_a_weights(), keys=["self_attn.q_proj"], scale=scale)
    provider = server_mod.ModelProvider(_cli_args())
    x = _FakeTensor([[1.0, -2.0]])
    model, _ = provider.load("default_model", str(good), "default_model")
    out, key = model(x), provider.model_key
    with pytest.raises(ValueError, match="invalid lora_parameters.scale"):
        provider.load("default_model", str(bad), "default_model")
    assert (model(x), provider.model_key) == (out, key)


@pytest.mark.parametrize("missing", ["lora_a", "lora_b"])
@pytest.mark.parametrize("layers", [range(4), [2]], ids=["every_layer", "one_layer"])
def test_mlx_adapter_with_half_a_pair_is_refused(tmp_path, monkeypatch, missing, layers):
    server_mod, _, _ = _load_patched_server_module(tmp_path, monkeypatch)
    gone = {f"model.layers.{i}.self_attn.q_proj.{missing}" for i in layers}
    weights = {k: v for k, v in _adapter_a_weights().items() if k not in gone}
    adapter = _write_adapter(tmp_path / "a", weights=weights, keys=["self_attn.q_proj"])
    provider = server_mod.ModelProvider(_cli_args())
    x = _FakeTensor([[1.0, -2.0]])
    model, _ = provider.load("default_model", None, "default_model")
    base = model(x)
    with pytest.raises(ValueError, match="expected lora_a and lora_b"):
        provider.load("default_model", str(adapter), "default_model")
    assert model(x) == base


def test_mlx_adapter_with_an_empty_weights_file_is_refused(tmp_path, monkeypatch):
    # An empty adapters.safetensors must not bind as a base-equivalent adapter;
    # the PEFT arm already refuses "no LoRA tensors", so both formats refuse.
    server_mod, _, _ = _load_patched_server_module(tmp_path, monkeypatch)
    good = _write_adapter(tmp_path / "good", weights=_adapter_a_weights(), keys=["self_attn.q_proj"])
    empty = _write_adapter(tmp_path / "empty", weights={}, keys=["self_attn.q_proj"])
    provider = server_mod.ModelProvider(_cli_args())
    x = _FakeTensor([[1.0, -2.0]])
    model, _ = provider.load("default_model", str(good), "default_model")
    out, key = model(x), provider.model_key
    with pytest.raises(ValueError, match="empty"):
        provider.load("default_model", str(empty), "default_model")
    assert (model(x), provider.model_key) == (out, key)


@pytest.mark.parametrize("opt", ["rank_pattern", "alpha_pattern"])
def test_peft_adapter_with_a_non_object_pattern_option_is_refused(tmp_path, monkeypatch, opt):
    server_mod, _, _ = _load_patched_server_module(tmp_path, monkeypatch)
    adapter = _write_peft_adapter(tmp_path / "peft", **{opt: ["q_proj"]})
    provider = server_mod.ModelProvider(_cli_args())
    x = _FakeTensor([[1.0, -2.0]])
    model, _ = provider.load("default_model", None, "default_model")
    base = model(x)
    with pytest.raises(ValueError, match=f"non-object {opt}"):
        provider.load("default_model", str(adapter), "default_model")
    assert model(x) == base


def test_peft_adapter_with_an_invalid_pattern_regex_is_refused(tmp_path, monkeypatch):
    server_mod, _, _ = _load_patched_server_module(tmp_path, monkeypatch)
    adapter = _write_peft_adapter(tmp_path / "peft", alpha_pattern={"q_proj(": 2})
    provider = server_mod.ModelProvider(_cli_args())
    with pytest.raises(ValueError, match="not a valid regex"):
        provider.load("default_model", str(adapter), "default_model")


def test_lora_path_saved_again_as_full_finetune_reloads_once(tmp_path, monkeypatch):
    server_mod, load_calls, _ = _load_patched_server_module(tmp_path, monkeypatch)
    adapter = tmp_path / "adapter"
    lora = {"weights": _adapter_a_weights(0.25), "keys": ["self_attn.q_proj"]}
    _write_adapter(adapter, **lora)
    provider = server_mod.ModelProvider(_cli_args())
    provider.load("default_model", str(adapter), "default_model")
    _save_again(_write_adapter, adapter, **lora, fine_tune_type="full")
    for _ in range(2):
        provider.load("default_model", str(adapter), "default_model")
    assert load_calls == [("base-model", None), ("base-model", str(adapter.resolve()))]


@pytest.mark.parametrize("stub", [SERVER_STUB_031, SERVER_STUB_032], ids=["0.31.3", "0.32.0"])
def test_full_adapter_changed_during_reload_is_not_served(tmp_path, monkeypatch, stub):
    server_mod, load_calls, _ = _load_patched_server_module(tmp_path, monkeypatch, stub=stub)
    adapter = tmp_path / "full"
    options = {"weights": _adapter_a_weights(), "fine_tune_type": "full"}
    _write_adapter(adapter, **options)
    provider = server_mod.ModelProvider(_cli_args())
    load = server_mod.load

    def save_during_load(*args, **kwargs):
        result = load(*args, **kwargs)
        _save_again(_write_adapter, adapter, **options, scale=2)
        return result

    with monkeypatch.context() as patch:
        patch.setattr(server_mod, "load", save_during_load)
        with pytest.raises(RuntimeError, match="changed while it was loading"):
            provider.load("default_model", str(adapter), "default_model")
    assert provider.model_key is None
    assert provider.load("default_model", str(adapter), "default_model")[0] is provider.model
    assert provider.model_key == provider.request_key("default_model", str(adapter))
    assert len(load_calls) == 2


@pytest.mark.parametrize("stub", [SERVER_STUB_031, SERVER_STUB_032], ids=["0.31.3", "0.32.0"])
def test_patcher_upgrades_only_known_previous_blocks(monkeypatch, stub):
    spec = importlib.util.spec_from_file_location("patch_adapter_switch", PATCHER)
    patcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(patcher)
    fresh, _ = patcher.patch_text(stub)
    old_load = patcher.LOAD_NEW.replace("In-place adapter switch", "Older adapter switch")
    with_math = patcher.HELPER_BLOCK.replace("_PEFT_LAYER_PATH", "_OLDER_NAME")
    # The first version of the block had no math import, so it starts one line later.
    without_math = with_math.replace("import math as _math_adapter_switch\n", "")
    for old_helper, old_batch in itertools.product(
        (with_math, without_math), patcher.PREVIOUS_BATCHES
    ):
        installed = (
            fresh.replace(patcher.HELPER_BLOCK, old_helper)
            .replace(patcher.LOAD_NEW, old_load)
            .replace(patcher.BATCH_NEW, old_batch)
        )
        with pytest.raises(RuntimeError, match="refusing"):
            patcher.patch_text(installed)
        known = hashlib.sha256((old_helper + old_load).encode()).hexdigest()
        with monkeypatch.context() as patch:
            patch.setattr(patcher, "PREVIOUS_BLOCKS_SHA256", (known,))
            assert patcher.patch_text(installed) == (fresh, "upgraded")
            with pytest.raises(RuntimeError, match="refusing"):
                patcher.patch_text(installed.replace("Older adapter switch", "Edited by hand"))
