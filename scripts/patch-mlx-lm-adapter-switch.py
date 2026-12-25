#!/usr/bin/env python3
"""In-place per-request LoRA/DoRA adapter switching for mlx_lm.server.

Upstream mlx_lm.server's ModelProvider.load() keys on
(model_path, adapter_path, draft_model_path) and calls _load() whenever
adapter_path changes, dropping self.model and reloading every base weight from
disk on every base <-> adapter alternation.

This patcher injects _OmarchyAdapterRegistry into mlx_lm/server.py and updates
ModelProvider so:
- Base weights load once and remain resident for the lifetime of (model, draft).
- Each requested LoRA/DoRA adapter loads only its low-rank tensors once and
  wraps the shared base layers (zero base weight copies), kept resident in an
  LRU registry (MLX_OMARCHY_MAX_RESIDENT_ADAPTERS, default 16).
- Switching between base (None / "") and resident adapters rebinds module slots
  in place in O(#adapted_layers) Python attribute writes (~0.1 ms).
- A request with no adapter restores the exact original unwrapped base module
  objects, giving bit-for-bit identical output to unadapted base and keeping
  every quantized fast path intact.
- Both adapter formats load: mlx-lm's own (adapters.safetensors) and Hugging
  Face PEFT LoRA/DoRA (adapter_model.safetensors), with no conversion step.
  PEFT scaling is lora_alpha / r, or lora_alpha / sqrt(r) with use_rslora, and
  rank_pattern / alpha_pattern apply per module. A PEFT option or tensor that
  this path cannot reproduce is an error, never a partly applied adapter.
- An adapter saved again to the same path, or a symlink in the path that points
  somewhere new, is read again on its next request, and does not share
  prompt-cache entries with the old weights. If the new files are broken or
  gone, the request is an error. PEFT writes the weights
  before the config, so a load that finds new weights next to an older config
  waits up to 3 s for the config. A stable pair loads after that wait;
  files still changing are refused. Renaming a finished directory into place
  needs no wait.
- Full fine-tune adapters (fine_tune_type == "full") fall back to _load().
- Invalid/missing adapters fail atomically without mutating the active model.
- Kill switch: MLX_OMARCHY_INPLACE_ADAPTER_SWITCH=0 restores upstream reload.

Supports the mlx-lm 0.31.3 and 0.32.0 server.py shapes.
Idempotent; upgrades earlier versions of this patch in place; refuses
unrecognized content. Usage: patch <venv>
"""

import glob
import hashlib
import sys

MARKER = "class _OmarchyAdapterRegistry:"

# sha256 of HELPER_BLOCK + LOAD_NEW as earlier versions of this patch wrote
# them: an upgrade replaces both blocks with the ones below.
PREVIOUS_BLOCKS_SHA256 = (
    # mlx-lm adapter format only
    "d386e1a3642dd1328ea787fce25b2980ad30feb0baf41d59fb777b2dfed44295",
    # PEFT adapters; resident adapters keyed on their path alone
    "8b1c3c955da0992d56028b436add54b5ac67c5d41ed7dd0c67683ecd25c8f0d1",
    # an open batch checks the files its adapter was loaded from, not the request's path
    "9df653d6d9728549ea94a4f93a7b89f541d3d412694811878eb757bd277c356b",
    # request-path batch keys, but the config wait has no per-request deadline
    "32592fb23774739715b4aa9792b50696af546d8f3b876ef6b9f1ed6633ad251e",
    # bounded config wait, before full reloads checked their version;
    # before rejecting empty weights and nonboolean PEFT mode flags.
    "8b5ccb9b5b476c1e743d3c3d45db3e6bdd3aed93f7dbda90a386efb81e5ba59a",
)

HELPER_BLOCK = '''import math as _math_adapter_switch
import os as _os_adapter_switch
import re as _re_adapter_switch
from collections import OrderedDict as _AdapterOrderedDict

_INPLACE_ADAPTER_SWITCH = (
    _os_adapter_switch.environ.get("MLX_OMARCHY_INPLACE_ADAPTER_SWITCH", "1") != "0"
)
try:
    _MAX_RESIDENT_ADAPTERS = max(
        1, int(_os_adapter_switch.environ.get("MLX_OMARCHY_MAX_RESIDENT_ADAPTERS", "16"))
    )
except ValueError:
    _MAX_RESIDENT_ADAPTERS = 16


def _normalize_adapter_key(adapter_path: Optional[str]) -> Optional[str]:
    if adapter_path is None:
        return None
    text = str(adapter_path).strip()
    if not text:
        return None
    text = _os_adapter_switch.path.expanduser(text)
    try:
        return _os_adapter_switch.path.realpath(text)
    except OSError:
        # A relative path after the working directory was deleted. The batch check has
        # no handler for errors, so leave it to load() to report the missing adapter.
        return text


def _adapter_version(adapter_key: str) -> Tuple[Any, ...]:
    """Identify the adapter files on disk, to notice an adapter saved again in place."""
    version = []
    for name in (
        "adapter_config.json",
        "adapter_model.safetensors",
        "adapters.safetensors",
    ):
        try:
            st = _os_adapter_switch.stat(_os_adapter_switch.path.join(adapter_key, name))
        except OSError:
            version.append(None)
        else:
            version.append((st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns))
    return tuple(version)


# Longer than the longest gap seen between the two writes of one PEFT save (2.5 s
# on an overloaded host; the usual gap is about 2 ms).
_PEFT_CONFIG_WAIT_S = 3.0


def _settled_adapter_version(adapter_key: str) -> Tuple[Any, ...]:
    """_adapter_version, once a PEFT save in progress has written its config.

    save_pretrained writes the weights, then the config. In between, the new
    weights sit next to the old config, and nothing changes while they load. A copy
    can leave the weights newer for good, so only new weights are worth a wait.
    The deadline is per request, not per version: a writer replacing the weights
    repeatedly must not keep the generation worker waiting. The version returned
    is the one that was checked: a save that starts later changes it, and the
    load then fails.
    """
    deadline = time.monotonic() + _PEFT_CONFIG_WAIT_S
    initial = version = _adapter_version(adapter_key)
    while True:
        config, weights = version[:2]
        if config is None or weights is None or config[2] >= weights[2]:
            return version
        # A file server's clock, or rounding, can put a new file slightly ahead.
        if abs(time.time() - weights[2] / 1e9) >= _PEFT_CONFIG_WAIT_S:
            return version
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            if version != initial:
                raise RuntimeError(
                    f"Adapter at {adapter_key} changed while waiting for its config; retry the request"
                )
            return version
        time.sleep(min(0.005, remaining))
        version = _adapter_version(adapter_key)


def _peek_adapter_fine_tune_type(adapter_key: str) -> str:
    adapter_dir = Path(adapter_key)
    if not adapter_dir.is_dir():
        raise FileNotFoundError(f"The adapter path does not exist: {adapter_dir}")
    config_file = adapter_dir / "adapter_config.json"
    if not config_file.is_file():
        raise FileNotFoundError(f"Adapter config not found: {config_file}")
    with open(config_file, "r", encoding="utf-8") as fid:
        config = json.load(fid)
    if not isinstance(config, dict):
        raise ValueError(f"Adapter config must be a JSON object: {config_file}")
    return str(config.get("fine_tune_type", "lora"))


def _resolve_module_slot(root, dotted_path: str):
    parts = dotted_path.split(".")
    cur = root
    for part in parts[:-1]:
        if isinstance(cur, list):
            cur = cur[int(part)]
        elif isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            cur = getattr(cur, part)
    last = parts[-1]
    if isinstance(cur, list):
        return cur, int(last), True
    return cur, last, False


def _set_module_slot(parent, key, is_list: bool, module) -> None:
    if is_list:
        parent[key] = module
    elif isinstance(parent, dict) and not hasattr(parent, "named_modules"):
        parent[key] = module
    else:
        setattr(parent, key, module)


def _iter_lora_target_types():
    import mlx.nn as nn
    from .models.switch_layers import QuantizedSwitchLinear, SwitchLinear

    return (
        nn.Linear,
        nn.QuantizedLinear,
        SwitchLinear,
        QuantizedSwitchLinear,
        nn.Embedding,
        nn.QuantizedEmbedding,
    )


def _wrap_base_module_for_lora(layer, config: Dict[str, Any], use_dora: bool = False):
    import mlx.nn as nn
    from .models.switch_layers import QuantizedSwitchLinear, SwitchLinear
    from .tuner.dora import DoRAEmbedding, DoRALinear
    from .tuner.lora import LoRAEmbedding, LoRALinear, LoRASwitchLinear

    rank = config["rank"]
    scale = config["scale"]
    dropout = config.get("dropout", 0.0)
    if not use_dora and hasattr(layer, "to_lora"):
        return layer.to_lora(r=rank, scale=scale, dropout=dropout)

    if isinstance(layer, (nn.Linear, nn.QuantizedLinear)):
        lora_cls = DoRALinear if use_dora else LoRALinear
    elif isinstance(layer, (SwitchLinear, QuantizedSwitchLinear)):
        if use_dora:
            raise ValueError(f"{type(layer).__name__} doesn't support DoRA yet.")
        lora_cls = LoRASwitchLinear
    elif isinstance(layer, (nn.Embedding, nn.QuantizedEmbedding)):
        lora_cls = DoRAEmbedding if use_dora else LoRAEmbedding
    else:
        raise ValueError(
            f"Can't convert layer of type {type(layer).__name__} to LoRA"
        )
    return lora_cls.from_base(layer, r=rank, scale=scale, dropout=dropout)


# PEFT LoraConfig options that change inference in a way lora_a/lora_b/m on a
# linear layer cannot express. All are unset or false in a plain LoRA config.
_PEFT_UNSUPPORTED_OPTIONS = (
    "alora_invocation_tokens",
    "arrow_config",
    "kasa_config",
    "layer_replication",
    "lora_bias",
    "modules_to_save",
    "monteclora_config",
    "target_parameters",
    "trainable_token_indices",
    "use_bdlora",
    "use_qalora",
    "velora_config",
)
# String init_lora_weights modes that leave the base weights alone. The others
# (pissa, olora, corda, ...) rewrite them, so A and B only fit that rewritten base.
_PEFT_BASE_PRESERVING_INITS = ("eva", "gaussian", "nora", "orthogonal")
_PEFT_TENSOR_KEY = _re_adapter_switch.compile(
    r"base_model\\.model\\.(.+)\\.(lora_A\\.weight|lora_B\\.weight|lora_magnitude_vector|base_layer\\.weight)"
)
_PEFT_TENSOR_NAMES = {
    "lora_A.weight": "lora_a",
    "lora_B.weight": "lora_b",
    "lora_magnitude_vector": "m",
    "base_layer.weight": "base",
}
_PEFT_LAYER_PATH = _re_adapter_switch.compile(
    r"(?:(?:model|language_model)\\.)*layers\\.(\\d+)\\.(.+)"
)


def _is_peft_config(config: Dict[str, Any]) -> bool:
    return "peft_type" in config and not isinstance(
        config.get("lora_parameters"), dict
    )


def _peft_pattern_value(pattern: Optional[Dict[str, Any]], path: str, default):
    # Same rule as peft.utils.other.get_pattern_key: first key that matches the
    # whole path or a dotted suffix of it, as a regular expression.
    for key, value in (pattern or {}).items():
        try:
            matched = (
                _re_adapter_switch.match(rf"(.*\\.)?({key})$", path) is not None
            )
        except _re_adapter_switch.error:
            raise ValueError(
                f"PEFT pattern option key {key!r} is not a valid regex"
            ) from None
        if matched:
            return value
    return default


def _peft_lora_modules(
    config: Dict[str, Any], weights: Dict[str, Any], adapter_dir: Path
) -> Dict[str, Tuple[Dict[str, Any], Dict[str, Any]]]:
    """Map each PEFT module path to (mlx-lm LoRA parameters, mlx-lm tensors)."""
    peft_type = str(config["peft_type"]).upper()
    if peft_type != "LORA":
        raise ValueError(
            f"PEFT adapter at {adapter_dir} has peft_type {peft_type!r}; only LORA is supported"
        )
    for option in ("use_dora", "use_rslora"):
        if not isinstance(config.get(option, False), bool):
            raise ValueError(f"PEFT adapter at {adapter_dir}: {option} must be a boolean")
    unsupported = [name for name in _PEFT_UNSUPPORTED_OPTIONS if config.get(name)]
    if (config.get("bias") or "none") != "none":
        unsupported.append(f"bias={config['bias']}")
    init = config.get("init_lora_weights")
    if isinstance(init, str) and init.lower() not in _PEFT_BASE_PRESERVING_INITS:
        unsupported.append(f"init_lora_weights={init}")
    if unsupported:
        raise ValueError(
            f"PEFT adapter at {adapter_dir} uses unsupported options: {', '.join(unsupported)}"
        )
    for opt in ("rank_pattern", "alpha_pattern"):
        if config.get(opt) is not None and not isinstance(config[opt], dict):
            raise ValueError(
                f"PEFT adapter at {adapter_dir} has a non-object {opt} option"
            )

    tensors: Dict[str, Dict[str, Any]] = {}
    for key, value in weights.items():
        match = _PEFT_TENSOR_KEY.fullmatch(key)
        if match is None:
            raise ValueError(f"Unsupported PEFT adapter tensor {key!r} in {adapter_dir}")
        path, kind = match.groups()
        if kind in ("lora_A.weight", "lora_B.weight"):
            if len(value.shape) != 2:
                raise ValueError(
                    f"PEFT adapter tensor {key!r} must be 2-D, got shape {tuple(value.shape)}"
                )
            # PEFT stores A as (r, in) and B as (out, r); mlx-lm multiplies by
            # (in, r) and (r, out). Copy once so decode never reads a strided view.
            value = mx.contiguous(value.T)
        tensors.setdefault(path, {})[_PEFT_TENSOR_NAMES[kind]] = value
    if not tensors:
        raise ValueError(f"PEFT adapter at {adapter_dir} has no LoRA tensors")

    expected = {"lora_a", "lora_b"} | ({"m"} if config.get("use_dora") else set())
    modules = {}
    for path, module_tensors in tensors.items():
        # PEFT saves a copy of the frozen base layer when lm_head is a target. Its
        # shape differs from the LoRA pair's only if training resized the vocabulary.
        base = module_tensors.pop("base", None)
        if set(module_tensors) != expected:
            raise ValueError(
                f"PEFT adapter module {path!r} has tensors {sorted(module_tensors)}, "
                f"expected {sorted(expected)}"
            )
        layer_shape = (module_tensors["lora_b"].shape[1], module_tensors["lora_a"].shape[0])
        if base is not None and tuple(base.shape) != layer_shape:
            raise ValueError(
                f"PEFT adapter module {path!r} has a resized base layer: "
                f"{tuple(base.shape)}, expected {layer_shape}"
            )
        rank = _peft_pattern_value(config.get("rank_pattern"), path, config.get("r"))
        alpha = _peft_pattern_value(
            config.get("alpha_pattern"), path, config.get("lora_alpha")
        )
        if type(rank) is not int or rank <= 0:
            raise ValueError(f"PEFT adapter module {path!r} has invalid rank {rank!r}")
        rank_a = module_tensors["lora_a"].shape[1]
        rank_b = module_tensors["lora_b"].shape[0]
        if (rank_a, rank_b) != (rank, rank):
            raise ValueError(
                f"PEFT adapter module {path!r} has rank {rank_a} in lora_A and {rank_b} "
                f"in lora_B, but its config gives rank {rank}"
            )
        if type(alpha) not in (int, float) or not _math_adapter_switch.isfinite(alpha):
            raise ValueError(
                f"PEFT adapter module {path!r} has invalid lora_alpha {alpha!r}"
            )
        divisor = _math_adapter_switch.sqrt(rank) if config.get("use_rslora") else rank
        modules[path] = ({"rank": rank, "scale": alpha / divisor}, module_tensors)
    return modules


class _OmarchyAdapterRegistry:
    """Keep base weights loaded and switch resident LoRA/DoRA layers in place."""

    def __init__(self, model, max_resident: int = _MAX_RESIDENT_ADAPTERS):
        self._model = model
        self._max_resident = max(1, int(max_resident))
        self._base_slots: Dict[str, Tuple[Any, Any, bool, Any]] = {}
        # adapter key -> (version of its files, wrapped modules by path)
        self._resident: "_AdapterOrderedDict[str, Tuple[Any, Dict[str, Any]]]" = (
            _AdapterOrderedDict()
        )
        self._active_key: Optional[str] = None
        self._active_paths: set = set()

    @property
    def active_adapter(self) -> Optional[str]:
        return self._active_key

    @property
    def resident_adapters(self) -> Tuple[str, ...]:
        return tuple(self._resident.keys())

    def is_resident(self, adapter_key: str, version) -> bool:
        entry = self._resident.get(adapter_key)
        return entry is not None and entry[0] == version

    def _bind(self, adapter_key: Optional[str]) -> None:
        target = {} if adapter_key is None else self._resident[adapter_key][1]
        for path in self._active_paths:
            if path not in target:
                parent, key, is_list, base_mod = self._base_slots[path]
                _set_module_slot(parent, key, is_list, base_mod)
        for path, lora_mod in target.items():
            parent, key, is_list, _ = self._base_slots[path]
            _set_module_slot(parent, key, is_list, lora_mod)
        self._active_key = adapter_key
        self._active_paths = set(target.keys())
        if adapter_key is not None:
            self._resident.move_to_end(adapter_key)

    def _select_targets(
        self, num_layers: int, lora_params: Dict[str, Any]
    ) -> List[Tuple[str, Any]]:
        id_to_path = {
            id(mod): path for path, mod in self._model.named_modules() if path
        }
        layers = list(getattr(self._model, "layers", ()))
        keys = lora_params.get("keys", None)
        if keys is None:
            keys_set = set()
            target_types = _iter_lora_target_types()

            def _collect(rel_path, mod):
                if hasattr(mod, "to_lora") or isinstance(mod, target_types):
                    keys_set.add(rel_path)

            for layer in layers:
                layer.apply_to_modules(_collect)
        else:
            keys_set = set(keys)

        targets: List[Tuple[str, Any]] = []
        seen = set()
        if layers:
            layer_slice = layers[-max(int(num_layers), 0) :]
            for layer in layer_slice:
                layer_prefix = id_to_path.get(id(layer), "")
                for rel_k, mod in layer.named_modules():
                    if rel_k in keys_set:
                        full_path = f"{layer_prefix}.{rel_k}" if layer_prefix else rel_k
                        if full_path not in seen:
                            seen.add(full_path)
                            targets.append((full_path, mod))

        for full_k, mod in self._model.named_modules():
            if full_k in keys_set and full_k not in seen:
                seen.add(full_k)
                targets.append((full_k, mod))

        return targets

    def _select_peft_targets(self, peft_paths) -> Dict[str, Tuple[str, Any]]:
        """Map each PEFT module path to (path, linear layer) on the loaded model."""
        import mlx.nn as nn

        path_to_module = {
            path: mod for path, mod in self._model.named_modules() if path
        }
        id_to_path = {id(mod): path for path, mod in path_to_module.items()}
        layers = list(getattr(self._model, "layers", ()))

        selected: Dict[str, Tuple[str, Any]] = {}
        claimed: Dict[str, str] = {}
        for peft_path in peft_paths:
            # Text-only and multimodal checkpoints nest the same decoder under
            # different model./language_model. prefixes.
            candidates = [peft_path, f"language_model.{peft_path}"]
            match = _PEFT_LAYER_PATH.fullmatch(peft_path)
            if match is not None and int(match.group(1)) < len(layers):
                layer_path = id_to_path.get(id(layers[int(match.group(1))]))
                if layer_path is not None:
                    candidates.append(f"{layer_path}.{match.group(2)}")
            path = next((c for c in candidates if c in path_to_module), None)
            if path is None:
                raise ValueError(
                    f"PEFT adapter module {peft_path!r} does not exist on the loaded model"
                )
            module = path_to_module[path]
            if not isinstance(module, (nn.Linear, nn.QuantizedLinear)):
                raise ValueError(
                    f"PEFT adapter module {peft_path!r} is a {type(module).__name__}; "
                    "only linear layers are supported"
                )
            if path in claimed:
                raise ValueError(
                    f"PEFT adapter modules {claimed[path]!r} and {peft_path!r} "
                    f"both map to {path!r}"
                )
            claimed[path] = peft_path
            selected[peft_path] = (path, module)
        return selected

    def _load_adapter(self, adapter_key: str, version) -> None:
        adapter_dir = Path(adapter_key)
        if not adapter_dir.is_dir():
            raise FileNotFoundError(f"The adapter path does not exist: {adapter_dir}")
        config_file = adapter_dir / "adapter_config.json"
        if not config_file.is_file():
            raise FileNotFoundError(f"Adapter config not found: {config_file}")
        with open(config_file, "r", encoding="utf-8") as fid:
            config = json.load(fid)
        if not isinstance(config, dict):
            raise ValueError(f"Adapter config must be a JSON object: {config_file}")
        is_peft = _is_peft_config(config)
        if not is_peft and not isinstance(config.get("lora_parameters"), dict):
            raise ValueError(f"Adapter config missing lora_parameters object: {config_file}")

        fine_tune_type = str(config.get("fine_tune_type", "lora"))
        if fine_tune_type not in ("lora", "dora"):
            raise ValueError(
                f"In-place adapter switching supports lora/dora, got {fine_tune_type!r}"
            )
        weights_file = adapter_dir / (
            "adapter_model.safetensors" if is_peft else "adapters.safetensors"
        )
        if not weights_file.is_file():
            raise FileNotFoundError(f"Adapter weights not found: {weights_file}")

        weights = mx.load(str(weights_file))
        if not isinstance(weights, dict):
            raise ValueError(f"Adapter weights must be a mapping: {weights_file}")
        peft_modules = (
            _peft_lora_modules(config, weights, adapter_dir) if is_peft else {}
        )

        prev_key = self._active_key
        if prev_key is not None:
            self._bind(None)

        try:
            weights_by_target: Dict[str, List[Tuple[str, Any]]] = {}
            if is_peft:
                use_dora = bool(config.get("use_dora"))
                targets = []
                params_by_target = {}
                selected = self._select_peft_targets(peft_modules)
                for peft_path, (full_path, base_mod) in selected.items():
                    params, tensors = peft_modules[peft_path]
                    targets.append((full_path, base_mod))
                    params_by_target[full_path] = params
                    weights_by_target[full_path] = list(tensors.items())
            else:
                use_dora = fine_tune_type == "dora"
                num_layers = config.get("num_layers", -1)
                lora_params = dict(config["lora_parameters"])
                scale = lora_params.get("scale")
                if type(scale) not in (int, float) or not _math_adapter_switch.isfinite(
                    scale
                ):
                    raise ValueError(
                        f"Adapter at {adapter_dir} has invalid lora_parameters.scale {scale!r}"
                    )
                targets = self._select_targets(num_layers, lora_params)
                if not targets:
                    raise ValueError(
                        f"Adapter at {adapter_dir} selected no target layers on the loaded model"
                    )

                target_paths = {p for p, _ in targets}
                params_by_target = dict.fromkeys(target_paths, lora_params)
                for w_key, w_val in weights.items():
                    parent_path, sep, rel_key = w_key.rpartition(".")
                    if sep and parent_path in target_paths:
                        if rel_key in ("linear", "embedding"):
                            raise ValueError(
                                f"Adapter weight {w_key!r} attempts to overwrite base layer weights"
                            )
                        weights_by_target.setdefault(parent_path, []).append(
                            (rel_key, w_val)
                        )
                        continue
                    for full_path, _ in targets:
                        pref = full_path + "."
                        if w_key.startswith(pref):
                            rel_sub = w_key[len(pref) :]
                            if rel_sub.startswith(("linear.", "embedding.")) or rel_sub in (
                                "linear",
                                "embedding",
                            ):
                                raise ValueError(
                                    f"Adapter weight {w_key!r} attempts to overwrite base layer weights"
                                )
                            weights_by_target.setdefault(full_path, []).append(
                                (rel_sub, w_val)
                            )
                            break

            new_slots: Dict[str, Tuple[Any, Any, bool, Any]] = {}
            adapter_modules: Dict[str, Any] = {}
            eval_arrays = []
            matched_keys = 0

            for full_path, base_mod in targets:
                if full_path not in self._base_slots:
                    parent, key, is_list = _resolve_module_slot(self._model, full_path)
                    new_slots[full_path] = (parent, key, is_list, base_mod)

                lora_mod = _wrap_base_module_for_lora(
                    base_mod, params_by_target[full_path], use_dora=use_dora
                )
                if hasattr(lora_mod, "eval"):
                    lora_mod.eval()

                sub_weights = []
                for rel_w_key, w_val in weights_by_target.get(full_path, ()):
                    existing = getattr(lora_mod, rel_w_key, None)
                    if (
                        existing is not None
                        and hasattr(existing, "shape")
                        and hasattr(w_val, "shape")
                        and tuple(existing.shape) != tuple(w_val.shape)
                    ):
                        raise ValueError(
                            f"Adapter weight {full_path + '.' + rel_w_key!r} shape {tuple(w_val.shape)} "
                            f"does not match expected {tuple(existing.shape)}"
                        )
                    sub_weights.append((rel_w_key, w_val))
                    eval_arrays.append(w_val)

                if sub_weights:
                    # A missing lora_b would stay zero and answer as the base model.
                    names = sorted(name for name, _ in sub_weights)
                    if not {"lora_a", "lora_b"}.issubset(names):
                        raise ValueError(
                            f"Adapter module {full_path!r} has tensors {names}, "
                            "expected lora_a and lora_b"
                        )
                    lora_mod.load_weights(sub_weights, strict=False)
                    matched_keys += len(sub_weights)

                adapter_modules[full_path] = lora_mod

            if not weights:
                raise ValueError(f"Adapter weights file is empty: {weights_file}")
            if matched_keys == 0:
                raise ValueError(
                    f"Adapter weights at {weights_file} matched no target layers on the loaded model"
                )

            if eval_arrays:
                mx.eval(*eval_arrays)
            # A save in progress can pair the old config with the new tensors.
            if _adapter_version(adapter_key) != version:
                raise RuntimeError(
                    f"Adapter at {adapter_dir} changed while it was loading; retry the request"
                )

            self._base_slots.update(new_slots)
            self._resident[adapter_key] = (version, adapter_modules)
        except Exception:
            if prev_key is not None:
                self._bind(prev_key)
            raise

    def activate(self, adapter_key: Optional[str], version) -> None:
        if adapter_key is not None and not self.is_resident(adapter_key, version):
            self._load_adapter(adapter_key, version)
        self._bind(adapter_key)
        # _bind moved the active adapter to the end, so it is never the one evicted.
        while len(self._resident) > self._max_resident:
            self._resident.popitem(last=False)


class ModelProvider:
'''

CLASS_ANCHOR = "class ModelProvider:\n"

INIT_OLD = '''        if cli_args.chat_template:
            self._tokenizer_config["chat_template"] = cli_args.chat_template
'''

INIT_NEW = '''        if cli_args.chat_template:
            self._tokenizer_config["chat_template"] = cli_args.chat_template

        # mlx-omarchy: resident base + in-place per-request adapter switching state
        self._base_key = None
        self._adapter_registry = None
        self._last_adapter_switch_ms = 0.0
        self._base_load_count = 0
'''

RESET_032_OLD = '''    def reset(self) -> None:
        self.model_key = None
        self.model = None
        self.tokenizer = None
        self.draft_model = None
        self.is_batchable = False
'''

RESET_032_NEW = '''    def reset(self) -> None:
        self.model_key = None
        self.model = None
        self.tokenizer = None
        self.draft_model = None
        self.is_batchable = False
        self._base_key = None
        self._adapter_registry = None
'''

RESET_031_OLD = '''        # Remove the old model if it exists.
        self.model_key = None
        self.model = None
        self.tokenizer = None
        self.draft_model = None
'''

RESET_031_NEW = '''        # Remove the old model if it exists.
        self.model_key = None
        self.model = None
        self.tokenizer = None
        self.draft_model = None
        self._base_key = None
        self._adapter_registry = None
'''

LOAD_031_OLD = '''    def load(self, model_path, adapter_path=None, draft_model_path=None):
        model_path = self._model_map.get(model_path, model_path)
        adapter_path = self._adapter_map.get(model_path, adapter_path)
        draft_model_path = self._draft_model_map.get(draft_model_path, draft_model_path)

        model_key = (model_path, adapter_path, draft_model_path)
        if self.model_key != model_key:
            self._load(*model_key)

        return self.model, self.tokenizer
'''

LOAD_032_OLD = '''    def load(self, model_path, adapter_path=None, draft_model_path=None):
        adapter_path = self._adapter_map.get(model_path, adapter_path)
        model_path = self._model_map.get(model_path, model_path)
        draft_model_path = self._draft_model_map.get(draft_model_path, draft_model_path)

        model_key = (model_path, adapter_path, draft_model_path)
        if self.model_key != model_key:
            self._load(*model_key)

        return self.model, self.tokenizer
'''

LOAD_NEW = '''    def request_key(self, model_path, adapter_path=None, draft_model_path=None):
        """The model_key that serves this request, from the adapter files on disk now."""
        raw_model_path = model_path
        model_path = self._model_map.get(model_path, model_path)
        if adapter_path is None:
            adapter_path = self._adapter_map.get(
                raw_model_path, self._adapter_map.get(model_path, None)
            )
        draft_model_path = self._draft_model_map.get(draft_model_path, draft_model_path)

        if not _INPLACE_ADAPTER_SWITCH:
            return (model_path, adapter_path or None, draft_model_path)
        adapter_key = _normalize_adapter_key(adapter_path)
        if adapter_key is None:
            return (model_path, None, draft_model_path)
        # The server keys its prompt cache on model_key, so the version keeps KV
        # computed with an adapter's old weights away from its new ones.
        return (model_path, adapter_key, draft_model_path, _adapter_version(adapter_key))

    def load(self, model_path, adapter_path=None, draft_model_path=None):
        model_key = self.request_key(model_path, adapter_path, draft_model_path)
        if self.model_key == model_key:
            return self.model, self.tokenizer
        if not _INPLACE_ADAPTER_SWITCH:
            self._load(*model_key)
            self._base_load_count += 1
            return self.model, self.tokenizer

        model_path, adapter_key, draft_model_path = model_key[:3]
        version = None if adapter_key is None else model_key[3]
        if self.is_distributed and (
            adapter_key is not None or draft_model_path is not None
        ):
            raise ValueError(
                "Loading with adapters or draft models not supported in distributed mode"
            )

        if adapter_key is not None and (
            self._adapter_registry is None
            or not self._adapter_registry.is_resident(adapter_key, version)
        ):
            version = _settled_adapter_version(adapter_key)
            model_key = (model_path, adapter_key, draft_model_path, version)
            if _peek_adapter_fine_tune_type(adapter_key) == "full":
                self._load(model_path, adapter_key, draft_model_path)
                if _adapter_version(adapter_key) != version:
                    self.model_key = None
                    raise RuntimeError(
                        f"Adapter at {adapter_key} changed while it was loading; retry the request"
                    )
                self.model_key = model_key
                self._base_load_count += 1
                return self.model, self.tokenizer

        base_key = (model_path, draft_model_path)
        if (
            self.model is None
            or self._base_key != base_key
            or self._adapter_registry is None
        ):
            self._load(model_path, None, draft_model_path)
            self._base_key = base_key
            self._adapter_registry = _OmarchyAdapterRegistry(self.model)
            self._base_load_count += 1

        t0 = time.perf_counter()
        self._adapter_registry.activate(adapter_key, version)
        self._last_adapter_switch_ms = (time.perf_counter() - t0) * 1000.0
        self.model_key = model_key
        logging.info(
            "In-place adapter switch -> %s (%.3f ms)",
            adapter_key or "base",
            self._last_adapter_switch_ms,
        )
        return self.model, self.tokenizer
'''


# The server answers consecutive requests for one adapter from an open batch and
# does not call load() again. The batch matches on the adapter path as the client
# wrote it, so a request whose path leads to other files now closes the batch first.
BATCH_OLD = '''                    batch_generator is not None
                    and current_model == args.model
                    and self._is_batchable(args)
'''

BATCH_NEW = '''                    batch_generator is not None
                    and current_model == args.model
                    and current_model_key == self.model_provider.request_key(
                        args.model.model, args.model.adapter, args.model.draft
                    )
                    and self._is_batchable(args)
'''

# The same condition as each earlier version of this patch left it.
PREVIOUS_BATCHES = (
    BATCH_NEW,
    BATCH_OLD,
    BATCH_OLD.replace(
        "== args.model\n",
        "== args.model\n                    and not _adapter_files_changed(current_model_key)\n",
    ),
)

# First and last lines of the installed blocks. The first version of the patch had
# no math import, and versions before request_key start at load.
HELPER_STARTS = ("import math as _math_adapter_switch\n", "import os as _os_adapter_switch\n")
LOAD_STARTS = tuple(block[: block.index("\n") + 1] for block in (LOAD_NEW, LOAD_031_OLD))
LOAD_END = LOAD_NEW[LOAD_NEW.index("            self._last_adapter_switch_ms,\n") :]


def _installed_block(text: str, starts: tuple[str, ...], end: str) -> str:
    """Text from the first start line present through end, or "" if either is absent."""
    start = next((i for i in map(text.find, starts) if i >= 0), -1)
    stop = text.find(end, start)
    return "" if start < 0 or stop < 0 else text[start : stop + len(end)]


def patch_text(text: str, path: str = "<memory>") -> tuple[str, str]:
    """Patch mlx_lm/server.py source text. Returns (new_text, status)."""
    if MARKER in text:
        if INIT_NEW in text:
            if HELPER_BLOCK in text and LOAD_NEW in text and BATCH_NEW in text:
                return text, "already patched"
            helper = _installed_block(text, HELPER_STARTS, CLASS_ANCHOR)
            load = _installed_block(text, LOAD_STARTS, LOAD_END)
            digest = hashlib.sha256((helper + load).encode("utf-8")).hexdigest()
            batch = next((b for b in PREVIOUS_BATCHES if text.count(b) == 1), None)
            if digest in PREVIOUS_BLOCKS_SHA256 and batch is not None:
                upgraded = (
                    text.replace(helper, HELPER_BLOCK, 1)
                    .replace(load, LOAD_NEW, 1)
                    .replace(batch, BATCH_NEW, 1)
                )
                return upgraded, "upgraded"
        raise RuntimeError(
            f"patched content not recognized in {path}; refusing to patch"
        )

    if text.count(CLASS_ANCHOR) != 1:
        raise RuntimeError(
            f"ModelProvider anchor not unique in {path}; refusing to patch"
        )
    if text.count(INIT_OLD) != 1:
        raise RuntimeError(
            f"ModelProvider.__init__ anchor not unique in {path}; refusing to patch"
        )

    if text.count(BATCH_OLD) != 1:
        raise RuntimeError(f"batch anchor not unique in {path}; refusing to patch")

    if text.count(RESET_032_OLD) == 1:
        reset_old, reset_new = RESET_032_OLD, RESET_032_NEW
    elif text.count(RESET_031_OLD) == 1:
        reset_old, reset_new = RESET_031_OLD, RESET_031_NEW
    else:
        raise RuntimeError(
            f"ModelProvider reset anchor not unique in {path}; refusing to patch"
        )

    if text.count(LOAD_031_OLD) == 1:
        load_old = LOAD_031_OLD
    elif text.count(LOAD_032_OLD) == 1:
        load_old = LOAD_032_OLD
    else:
        raise RuntimeError(
            f"ModelProvider.load anchor not unique in {path}; refusing to patch"
        )

    patched = (
        text.replace(CLASS_ANCHOR, HELPER_BLOCK, 1)
        .replace(INIT_OLD, INIT_NEW, 1)
        .replace(reset_old, reset_new, 1)
        .replace(load_old, LOAD_NEW, 1)
        .replace(BATCH_OLD, BATCH_NEW, 1)
    )
    return patched, "patched"


def main(argv=None) -> int:
    args = sys.argv[1:] if argv is None else argv
    venv = args[0] if args else "."
    sites = glob.glob(venv.rstrip("/") + "/lib/python3*/site-packages/mlx_lm")
    if not sites:
        sys.exit("mlx_lm not found under " + venv)
    path = sites[0] + "/server.py"
    with open(path, "r", encoding="utf-8") as fid:
        text = fid.read()
    try:
        new_text, status = patch_text(text, path)
    except RuntimeError as exc:
        sys.exit(str(exc))
    if status == "already patched":
        print("already patched:", path)
        return 0
    with open(path, "w", encoding="utf-8") as fid:
        fid.write(new_text)
    print(f"{status}:", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
