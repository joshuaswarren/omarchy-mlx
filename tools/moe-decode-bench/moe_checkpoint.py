#!/usr/bin/env python3
# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Checkpoint leg of the MoE decode benchmark: a banked sparse-MoE
checkpoint, frontier-class, with mixed-precision expert quantization.

A checkpoint as ``scripts/moe_expert_banks.py`` writes it (``fixture`` or
``materialize``): every switched projection of every layer is stored as
``banks.vram.*`` / ``banks.ram.*`` tensors with ``weight_placement`` and
``bank_index`` vectors, each layer's experts packed affine at that layer's
own bit width (``expert_bits.json``). ``moe_decode_bench.py --checkpoint``
decodes it through the patched ``mlx_lm`` banked loader and records the
same ``tool_call_pass_rate`` as the fixture run.

Three entry points:

- ``read_identity`` (standard library): the receipt's ``model`` block,
  read from ``config.json``, ``expert_bits.json``, ``placement_plan.json``
  and the safetensors headers alone — never tensor data.
- ``identity_errors``: the fail-closed structural rules a frontier
  checkpoint must satisfy (sparse MoE, banked layout, per-layer affine
  expert quantization at two or more bit widths, a minimum declared
  parameter count). The CI gate runs the same rules on the pinned
  receipt.
- ``load_checkpoint`` (lazy ``mlx`` import): ``mlx_lm.utils.load_model``,
  i.e. the banked loader; returns the model plus the bit widths the
  loaded banks actually carry, so a run can cross-check them against the
  headers before emitting numbers.

Like ``moe_fixture``, this module imports clean on a machine with neither
``mlx`` nor ``numpy``.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))

from omarchy_mlx.moe_expert_placement import (  # noqa: E402
    RAM_BANK,
    VRAM_BANK,
    ExpertPlacementError,
    PlacementPlan,
    checkpoint_tensors,
    layer_key,
    parent_module,
)

CHECKPOINT_KIND = "banked-moe-checkpoint"
# The frontier-class bar a pinned receipt must clear: a 95B+ parameter
# sparse MoE (G25).
FRONTIER_MIN_PARAMS = 95_000_000_000
_MODEL_TYPES = frozenset({"qwen3_moe"})


class CheckpointError(ValueError):
    """A checkpoint that cannot be described or loaded for the leg."""


def _bits_from_bank(weight_shape: tuple[int, ...], scales_shape: tuple[int, ...],
                    group_size: int) -> int:
    """The affine bit width a packed bank was written at, from its header:
    one U32 word holds 32 bits of one row, scales cover group_size inputs."""
    if len(weight_shape) != 3 or len(scales_shape) != 3:
        raise CheckpointError(f"bank tensors must be 3-dimensional, got {weight_shape} / {scales_shape}")
    words, scales_in = weight_shape[2], scales_shape[2]
    in_dim = scales_in * group_size
    if in_dim <= 0 or (words * 32) % in_dim:
        raise CheckpointError(
            f"{words} U32 words do not describe {in_dim} inputs at a whole bit width")
    return (words * 32) // in_dim


def read_identity(directory: str | Path) -> dict[str, Any]:
    """The receipt's ``model`` block, from headers and sidecar files only."""
    directory = Path(directory)
    try:
        config = json.loads((directory / "config.json").read_text())
    except OSError as exc:
        raise CheckpointError(f"{directory}: cannot read config.json: {exc}") from exc
    try:
        tensors = checkpoint_tensors(directory)
    except ExpertPlacementError as exc:
        raise CheckpointError(str(exc)) from exc

    bits_doc: dict[str, Any] = {}
    if (directory / "expert_bits.json").exists():
        try:
            bits_doc = json.loads((directory / "expert_bits.json").read_text())
        except ValueError as exc:
            raise CheckpointError(f"expert_bits.json: {exc}") from exc
        if not isinstance(bits_doc.get("layers"), dict):
            raise CheckpointError("expert_bits.json carries no layers map")
    group_size = int(bits_doc.get("group_size")
                     or (config.get("quantization") or {}).get("group_size") or 64)
    mode = bits_doc.get("mode") or (config.get("quantization") or {}).get("mode") or "affine"

    layer_bits: dict[str, int] = {}
    banked_modules = 0
    bank_sizes: list[int] = []
    experts_seen: set[int] = set()
    for name, tensor in tensors.items():
        if not name.endswith(".banks.vram.weight"):
            continue
        module = parent_module(name[:-len(".weight")])
        scales = tensors.get(f"{module}.banks.{VRAM_BANK}.scales")
        if scales is None:
            raise CheckpointError(f"{module}: vram weight bank without scales")
        bits = _bits_from_bank(tensor.shape, scales.shape, group_size)
        if not 2 <= bits <= 8:
            raise CheckpointError(f"{module}: bit width {bits} outside 2..8")
        unit = layer_key(module)
        previous = layer_bits.setdefault(unit, bits)
        if previous != bits:
            raise CheckpointError(
                f"{unit}: modules disagree on the expert bit width ({previous} vs {bits})")
        ram = tensors.get(f"{module}.banks.{RAM_BANK}.weight")
        vram_count = tensor.shape[0]
        ram_count = ram.shape[0] if ram is not None else 0
        banked_modules += 1
        bank_sizes.append(vram_count)
        experts_seen.add(vram_count + ram_count)

    experts_declared = int(config.get("num_experts") or 0)
    layers = int(config.get("num_hidden_layers") or 0)
    top_k = int(config.get("num_experts_per_tok") or 0)
    hidden = int(config.get("hidden_size") or 0)
    moe_inter = int(config.get("moe_intermediate_size") or config.get("intermediate_size") or 0)
    vocab = int(config.get("vocab_size") or 0)
    heads = int(config.get("num_attention_heads") or 0)
    kv_heads = int(config.get("num_key_value_heads") or heads)
    head_dim = int(config.get("head_dim") or (hidden // heads if heads else 0))
    if experts_seen and experts_declared and experts_seen != {experts_declared}:
        raise CheckpointError(
            f"banks hold {sorted(experts_seen)} experts per module; config declares {experts_declared}")

    ordered_bits = [layer_bits.get(f"model.layers.{layer}") for layer in range(layers)]
    if any(bit is None for bit in ordered_bits):
        missing = [layer for layer, bit in enumerate(ordered_bits) if bit is None]
        raise CheckpointError(f"layers {missing[:4]} carry no banked expert tensors")

    declared = {
        "model_type": str(config.get("model_type") or ""),
        "layers": layers, "experts": experts_declared, "top_k": top_k,
        "hidden": hidden, "moe_intermediate": moe_inter, "vocab": vocab,
    }
    # Declared sparse-MoE parameter count (the fixture formula: routed
    # experts, attention projections, routers, embeddings). A real
    # checkpoint may differ by biases and norms; the receipt says
    # "declared", and the pinned bar is on this number.
    q_dim, kv_dim = heads * head_dim, kv_heads * head_dim
    n_params = (layers * experts_declared * 3 * moe_inter * hidden
                + layers * (2 * q_dim * hidden + 2 * kv_dim * hidden)
                + layers * experts_declared * hidden + vocab * hidden)

    hot_experts: list[int] | None = None
    vram_bytes = ram_bytes = None
    plan_path = directory / "placement_plan.json" if (directory / "placement_plan.json").exists() \
        else directory / "plan.json"
    if plan_path.exists():
        try:
            plan = PlacementPlan.from_json(json.loads(plan_path.read_text()))
        except (ExpertPlacementError, ValueError, OSError) as exc:
            raise CheckpointError(f"{plan_path.name}: {exc}") from exc
        hot_experts = [len(plan.layer(f"model.layers.{layer}").vram_experts)
                       for layer in range(layers)]
        vram_bytes, ram_bytes = plan.vram_bytes, plan.ram_bytes

    index_path = directory / "model.safetensors.index.json"
    digest = hashlib.sha256()
    digest.update((directory / "config.json").read_bytes())
    if index_path.exists():
        digest.update(index_path.read_bytes())
    for name in sorted(tensors):
        tensor = tensors[name]
        digest.update(f"{name}\x00{tensor.dtype}\x00{','.join(map(str, tensor.shape))}"
                      f"\x00{tensor.file}\x00{tensor.data_offset}\n".encode())

    return {
        "kind": CHECKPOINT_KIND,
        **declared,
        "n_params": int(n_params),
        "n_bytes": int(sum(tensor.nbytes for tensor in tensors.values())),
        "shards": len({tensor.file for tensor in tensors.values()}),
        "banked": banked_modules > 0,
        "banked_modules": banked_modules,
        "expert_bits": ordered_bits,
        "distinct_expert_bits": sorted(set(ordered_bits)),
        "quantization": {"group_size": group_size, "bits": max(ordered_bits), "mode": mode},
        "hot_experts": hot_experts,
        "vram_bytes": vram_bytes, "ram_bytes": ram_bytes,
        "router": "planted" if (directory / "planted_hot_experts.json").exists() else "checkpoint",
        "tokenizer": "byte-level",
        "experts_impl": "mlx_lm BankedQuantizedSwitchLinear/gather_qmm",
        "checkpoint_sha256": digest.hexdigest(),
    }


def identity_errors(identity: Any, *, min_params: int = 0) -> list[str]:
    """The frontier contract a pinned checkpoint receipt must satisfy.

    Sparse MoE (>= 2 experts routed top-k), a banked expert layout, every
    layer's experts affine at a declared width, at least two distinct
    widths in the decode (mixed precision), and, with ``min_params``, a
    declared parameter count at or above the bar.
    """
    errors: list[str] = []
    if not isinstance(identity, dict):
        return ["model block is not a JSON object"]
    if identity.get("kind") != CHECKPOINT_KIND:
        errors.append(f"model.kind must be {CHECKPOINT_KIND!r}, got {identity.get('kind')!r}")
    if identity.get("model_type") not in _MODEL_TYPES:
        errors.append(f"model.model_type must be one of {sorted(_MODEL_TYPES)}, "
                      f"got {identity.get('model_type')!r}")
    if identity.get("banked") is not True:
        errors.append("model.banked must be true (the banked loader built the decode)")
    if not isinstance(identity.get("banked_modules"), int) or identity["banked_modules"] < 1:
        errors.append("model.banked_modules must count at least one banked switched projection")
    experts = identity.get("experts")
    if not isinstance(experts, int) or experts < 2:
        errors.append("model.experts must be >= 2 (a sparse MoE routes)")
    top_k = identity.get("top_k")
    if not isinstance(top_k, int) or not 1 <= top_k <= (experts or 0):
        errors.append("model.top_k must be between 1 and the expert count")
    if not isinstance(identity.get("layers"), int) or identity["layers"] < 1:
        errors.append("model.layers must be >= 1")
    bits = identity.get("expert_bits")
    if not isinstance(bits, list) or not bits:
        errors.append("model.expert_bits must list one width per layer")
    else:
        if any((not isinstance(bit, int)) or isinstance(bit, bool) or not 2 <= bit <= 8
               for bit in bits):
            errors.append("every model.expert_bits entry must be an int in 2..8")
        elif len(set(bits)) < 2:
            errors.append(f"mixed precision needs >= 2 distinct expert bit widths, got {sorted(set(bits))}")
        if isinstance(identity.get("layers"), int) and len(bits) != identity["layers"]:
            errors.append("model.expert_bits must cover every layer")
    quant = identity.get("quantization")
    if not isinstance(quant, dict) or quant.get("mode") != "affine" \
            or not (isinstance(quant.get("group_size"), int) and quant["group_size"] >= 1):
        errors.append("model.quantization must be affine with a positive group size")
    hot = identity.get("hot_experts")
    if hot is not None:
        if not isinstance(hot, list) or any((not isinstance(count, int)) or count < 0
                                            for count in hot):
            errors.append("model.hot_experts must list a per-layer bank size")
        elif isinstance(experts, int) and any(count > experts for count in hot):
            errors.append("model.hot_experts counts cannot exceed the expert count")
        if isinstance(identity.get("layers"), int) and len(hot) != identity["layers"]:
            errors.append("model.hot_experts must cover every layer")
    if min_params > 0:
        n_params = identity.get("n_params")
        if not isinstance(n_params, int) or isinstance(n_params, bool) or n_params < min_params:
            errors.append(f"model.n_params {n_params!r} is below the required {min_params}")
    for key in ("n_bytes", "shards"):
        value = identity.get(key)
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            errors.append(f"model.{key} must be a positive number")
    return errors


def load_checkpoint(directory: str | Path) -> tuple[Any, dict[str, Any]]:
    """Load through the patched ``mlx_lm`` banked loader (lazy import).

    Returns ``(model, loaded)`` where ``loaded`` carries the banked-module
    count and the sorted bit widths the loaded banks declare, for the
    cross-check against ``read_identity`` before numbers are emitted.
    """
    try:
        from mlx_lm.utils import load_model  # noqa: PLC0415
    except ImportError as exc:
        raise CheckpointError(f"mlx_lm is not importable: {exc}") from exc
    try:
        model, _ = load_model(Path(directory), lazy=False)
    except TypeError as exc:
        raise CheckpointError(f"load_model refused this checkpoint: {exc}") from exc
    try:
        from mlx_lm.models.switch_layers import BankedQuantizedSwitchLinear  # noqa: PLC0415
    except ImportError as exc:
        raise CheckpointError(f"mlx_lm.models.switch_layers is not importable: {exc}") from exc
    banked = [item if not isinstance(item, tuple) else item[1]
              for item in model.modules()
              if isinstance(item if not isinstance(item, tuple) else item[1],
                            BankedQuantizedSwitchLinear)]
    if not banked:
        raise CheckpointError(
            "the loader built no BankedQuantizedSwitchLinear — is the "
            "moe-expert-banks patch applied to this mlx_lm?")
    widths: set[int] = set()
    for module in banked:
        bank = module.banks[VRAM_BANK]
        bits = getattr(bank, "bits", None)
        if bits is not None:
            widths.add(int(bits))
    return model, {"banked_modules": len(banked),
                   "expert_bits": sorted(widths) if widths else None}
