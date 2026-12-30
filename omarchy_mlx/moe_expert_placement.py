# SPDX-License-Identifier: Apache-2.0
"""VRAM/RAM expert placement planner for mixture-of-experts checkpoints.

On an Apple GPU under the Omarchy Vulkan backend the device reports two
heaps that matter for weights: a pure ``DEVICE_LOCAL`` heap (23.66 GiB on
the 64 GB M1 Max; "VRAM" below) and a host-visible system-memory heap
(46.71 GiB on the same machine; "RAM"). Only a direct Safetensors load can
land in VRAM: ``Load::eval_gpu`` allocates through ``malloc_weight`` when
``MLX_OMARCHY_VRAM_WEIGHTS`` names the checkpoint directory, and the
decision is made per tensor from the bytes placed so far. The loads are
lazy and the fill runs at evaluation, so **evaluation order is placement
priority**; left alone it is the parameter tree's order. Every derived
array (a slice, a stack, a copy) is mapped by the general allocator into RAM.

A MoE checkpoint stacks all experts of a layer into one tensor per
projection (``SwitchLinear`` weight ``[experts, out, in]``), so an
order-based fill places whole projections — early layers in VRAM, late
layers in RAM — and can never keep the hot experts of every layer close.
This module plans an expert-granular split:

* rank the experts of each layer by a router hotness table (per-expert
  assignment counts from ``scripts/moe_expert_stats.py``, or a uniform
  cold start when no table exists),
* give every layer a VRAM share proportional to its expert bytes, because
  every layer executes for every token and a globally greedy fill would
  starve later layers; take each layer's hottest experts up to its share,
* spend what the proportional pass leaves over on the globally hottest
  remaining experts, so the heap is filled without breaking the per-layer
  floor,
* report the ``MLX_OMARCHY_HYBRID_KV_RESERVE_BYTES`` that makes the
  backend's hybrid budget refuse VRAM to everything placed after the hot
  banks (dense weights and hot banks load first; the reserve plus the
  64 MiB headroom then exceed what a RAM bank would need), so the split
  is clean instead of "cold banks fill the rest of VRAM".

The plan is a pure function of the hotness table, the per-expert bytes and
the budget: same inputs, same plan, no mlx import. Standard library only.
"""

from __future__ import annotations

import json
import math
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

SCHEMA = "omarchy-mlx/moe-expert-placement/v1"
STATS_SCHEMA = "omarchy-mlx/moe-expert-stats/v1"

VRAM_BANK = "vram"
RAM_BANK = "ram"
BANKS = (VRAM_BANK, RAM_BANK)

# Mirrors kWeightHeapHeadroomBytes in overlay/mlx/backend/omarchy/inference_weights.h:
# the weight fill charges this margin on top of every placement.
WEIGHT_HEAP_HEADROOM_BYTES = 64 * 1024 * 1024

# Room the plan leaves in VRAM for the KV cache and activations, which the
# backend also routes to the device-local heap on integrated parts.
DEFAULT_ACTIVATION_RESERVE_BYTES = 2 * 1024 * 1024 * 1024

# Safetensors bounds the JSON header at 100 MiB.
_MAX_HEADER_BYTES = 100 * 1024 * 1024

_DTYPES = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}


class ExpertPlacementError(ValueError):
    """A placement request that cannot produce a plan."""


@dataclass(frozen=True)
class TensorInfo:
    """One tensor of a Safetensors checkpoint: header facts only."""

    name: str
    dtype: str
    shape: tuple[int, ...]
    nbytes: int
    file: str
    data_offset: int


def _safetensors_header(path: Path) -> dict[str, Any]:
    # Read the 8-byte length and the JSON header only; a shard is many GiB.
    with open(path, "rb") as handle:
        raw = handle.read(8)
        if len(raw) != 8:
            raise ExpertPlacementError(f"{path.name}: not a safetensors file (short header)")
        (header_bytes,) = struct.unpack("<Q", raw)
        if header_bytes == 0 or header_bytes > _MAX_HEADER_BYTES:
            raise ExpertPlacementError(
                f"{path.name}: safetensors header length {header_bytes} out of range"
            )
        body = handle.read(header_bytes)
    if len(body) != header_bytes:
        raise ExpertPlacementError(f"{path.name}: truncated safetensors header")
    try:
        header = json.loads(body)
    except ValueError as exc:
        raise ExpertPlacementError(f"{path.name}: unreadable safetensors header: {exc}") from exc
    if not isinstance(header, dict):
        raise ExpertPlacementError(f"{path.name}: safetensors header is not an object")
    return header


def checkpoint_tensors(directory: str | Path) -> dict[str, TensorInfo]:
    """Every tensor of a checkpoint directory, from headers only.

    Honours ``model.safetensors.index.json`` when present; every mapped
    name must then exist in its shard. Never reads tensor data.
    """
    directory = Path(directory)
    if not directory.is_dir():
        raise ExpertPlacementError(f"checkpoint directory not found: {directory}")
    index_path = directory / "model.safetensors.index.json"
    weight_map: dict[str, str] | None = None
    if index_path.exists():
        try:
            weight_map = json.loads(index_path.read_text())["weight_map"]
        except (ValueError, KeyError, TypeError, OSError) as exc:
            raise ExpertPlacementError(f"{index_path.name}: unreadable weight map: {exc}") from exc
        if not isinstance(weight_map, dict) or not weight_map:
            raise ExpertPlacementError(f"{index_path.name}: empty weight map")
        shards = sorted({directory / name for name in weight_map.values()})
    else:
        shards = sorted(directory.glob("*.safetensors"))
    if not shards:
        raise ExpertPlacementError(f"no safetensors shards in {directory}")

    tensors: dict[str, TensorInfo] = {}
    for shard in shards:
        header = _safetensors_header(shard)
        for name, entry in header.items():
            if name == "__metadata__":
                continue
            try:
                dtype = entry["dtype"]
                shape = tuple(int(d) for d in entry["shape"])
                start, end = (int(v) for v in entry["data_offsets"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ExpertPlacementError(f"{shard.name}: malformed entry {name!r}: {exc}") from exc
            if dtype not in _DTYPES:
                raise ExpertPlacementError(f"{shard.name}: {name} has unknown dtype {dtype!r}")
            if any(d < 0 for d in shape) or end < start:
                raise ExpertPlacementError(f"{shard.name}: {name} has an invalid shape or offsets")
            expected = math.prod(shape) * _DTYPES[dtype]
            if expected != end - start:
                raise ExpertPlacementError(
                    f"{shard.name}: {name} spans {end - start} bytes; "
                    f"shape {shape} of {dtype} needs {expected}"
                )
            if name in tensors:
                raise ExpertPlacementError(
                    f"{name} is stored in two shards ({tensors[name].file}, {shard.name})"
                )
            tensors[name] = TensorInfo(name, dtype, shape, expected, shard.name, start)
    if weight_map is not None:
        missing = sorted(set(weight_map) - set(tensors))
        if missing:
            raise ExpertPlacementError(
                f"weight map names {len(missing)} tensors absent from the shards; "
                f"first: {missing[:3]}"
            )
    return tensors


def layer_key(path: str) -> str:
    """The routing unit a module path belongs to.

    Every switched projection under ``...layers.<N>`` shares the layer's
    router, so it shares one hot set. A path with no ``layers.<N>``
    component belongs to the unit named by its first component.
    """
    parts = path.split(".")
    for i in range(len(parts) - 1):
        if parts[i] == "layers" and parts[i + 1].isdigit():
            return ".".join(parts[: i + 2])
    return parts[0]


_BANK_SUFFIX = re.compile(r"\.banks\.(vram|ram)$")
_SWITCHED_LEAF = re.compile(
    r"^(?P<module>.+?)(?:\.banks\.(?:vram|ram))?\.(?P<leaf>weight|scales|biases)$"
)


def parent_module(module: str) -> str:
    """``a.b.banks.vram`` -> ``a.b``; any other path is returned as is."""
    return _BANK_SUFFIX.sub("", module)


def switch_modules(tensors: Mapping[str, TensorInfo]) -> tuple[int, dict[str, list[str]]]:
    """The stacked expert projections of a checkpoint, grouped by layer.

    A switched projection is the parent module of a ``*.weight`` tensor
    with at least three axes whose leading axis is the expert count; dense
    projections are two-dimensional and the router ``[experts, hidden]`` is
    two-dimensional as well. A banked checkpoint (``module.banks.vram`` and
    ``module.banks.ram`` tensors) reports its parent module with the two
    bank sizes summed. All stacked weights must agree on the expert count.
    """
    experts: dict[str, int] = {}
    for name, info in tensors.items():
        parts = name.split(".")
        if parts[-1] != "weight" or len(info.shape) < 3:
            continue
        module = parent_module(".".join(parts[:-1]))
        experts[module] = experts.get(module, 0) + info.shape[0]
    counts: dict[int, list[str]] = {}
    for module, count in experts.items():
        counts.setdefault(count, []).append(module)
    if len(counts) > 1:
        detail = "; ".join(
            f"{count} experts: {sorted(modules)[:2]}" for count, modules in sorted(counts.items())
        )
        raise ExpertPlacementError(
            "stacked expert weights disagree on the expert count, so the router "
            f"axis cannot be identified ({detail})"
        )
    num_experts = next(iter(counts)) if counts else 0
    grouped: dict[str, list[str]] = {}
    for module in sorted(experts):
        grouped.setdefault(layer_key(module), []).append(module)
    return num_experts, grouped


def switched_tensors(tensors: Mapping[str, TensorInfo], modules: Mapping[str, Sequence[str]]) -> dict[str, list[str]]:
    """Expert tensors of each switched module: ``module.leaf`` directly, or
    ``module.banks.vram.leaf`` and ``module.banks.ram.leaf`` when banked."""
    wanted = {module for paths in modules.values() for module in paths}
    found: dict[str, list[str]] = {module: [] for module in wanted}
    for name in tensors:
        match = _SWITCHED_LEAF.match(name)
        if match and match.group("module") in wanted:
            found[match.group("module")].append(name)
    return found


def expert_bytes_per_layer(
    tensors: Mapping[str, TensorInfo],
    modules: Mapping[str, Sequence[str]],
    num_experts: int,
) -> dict[str, int]:
    """Bytes one expert of each layer occupies across all its projections."""
    if num_experts <= 0:
        raise ExpertPlacementError("expert count must be positive")
    switched = switched_tensors(tensors, modules)
    per_layer: dict[str, int] = {}
    for key, paths in modules.items():
        total = 0
        for module in paths:
            names = switched.get(module, [])
            leaves = {name.rsplit(".", 1)[1] for name in names}
            if "weight" not in leaves or "scales" not in leaves:
                raise ExpertPlacementError(
                    f"{module}: not a quantized switched projection (missing weight or scales)"
                )
            banked = [".banks." in name for name in names]
            if any(banked) and not all(banked):
                raise ExpertPlacementError(f"{module}: mixes banked and unbanked expert tensors")
            for name in names:
                info = tensors[name]
                if info.nbytes % num_experts:
                    raise ExpertPlacementError(
                        f"{name}: {info.nbytes} bytes do not divide by {num_experts} experts"
                    )
                total += info.nbytes // num_experts
        if total == 0:
            raise ExpertPlacementError(f"layer {key} has switched modules but no expert tensors")
        per_layer[key] = total
    return per_layer


def dense_bytes(tensors: Mapping[str, TensorInfo], modules: Mapping[str, Sequence[str]]) -> int:
    """Bytes of every tensor outside the switched expert projections (the
    placement vectors of a banked checkpoint included: they load with the
    dense weights)."""
    switched = {name for names in switched_tensors(tensors, modules).values() for name in names}
    return sum(info.nbytes for name, info in tensors.items() if name not in switched)


def _check_int(value: Any, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ExpertPlacementError(f"{what} must be an integer, got {value!r}")
    return value


@dataclass(frozen=True)
class LayerPlan:
    layer: str
    vram_experts: tuple[int, ...]
    ram_experts: tuple[int, ...]

    @property
    def num_experts(self) -> int:
        return len(self.vram_experts) + len(self.ram_experts)

    def bank_of(self, expert: int) -> str:
        return VRAM_BANK if expert in self.vram_experts else RAM_BANK

    def bank_index(self) -> list[int]:
        """Slot of each expert inside its bank: rank in ascending id order.

        The sorted prefill path orders rows by global expert id, so a
        bank's local indices stay non-decreasing on any id-sorted run and
        ``sorted_indices=True`` remains valid per bank.
        """
        slots = [0] * self.num_experts
        for slot, expert in enumerate(self.vram_experts):
            slots[expert] = slot
        for slot, expert in enumerate(self.ram_experts):
            slots[expert] = slot
        return slots


@dataclass(frozen=True)
class PlacementPlan:
    num_experts: int
    layers: tuple[LayerPlan, ...]
    vram_bytes: int
    ram_bytes: int
    budget_bytes: int

    def layer(self, key: str) -> LayerPlan:
        for plan in self.layers:
            if plan.layer == key:
                return plan
        raise KeyError(key)

    def to_json(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "num_experts": self.num_experts,
            "budget_bytes": self.budget_bytes,
            "vram_bytes": self.vram_bytes,
            "ram_bytes": self.ram_bytes,
            "layers": [
                {
                    "layer": plan.layer,
                    "vram_experts": list(plan.vram_experts),
                    "ram_experts": list(plan.ram_experts),
                }
                for plan in self.layers
            ],
        }

    @classmethod
    def from_json(cls, doc: Mapping[str, Any]) -> "PlacementPlan":
        if not isinstance(doc, Mapping) or doc.get("schema") != SCHEMA:
            raise ExpertPlacementError(
                f"placement plan schema {doc.get('schema') if isinstance(doc, Mapping) else type(doc)!r}"
                f" is not {SCHEMA!r}"
            )
        try:
            layers = tuple(
                LayerPlan(
                    str(entry["layer"]),
                    tuple(int(e) for e in entry["vram_experts"]),
                    tuple(int(e) for e in entry["ram_experts"]),
                )
                for entry in doc["layers"]
            )
            plan = cls(
                int(doc["num_experts"]),
                layers,
                int(doc["vram_bytes"]),
                int(doc["ram_bytes"]),
                int(doc["budget_bytes"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ExpertPlacementError(f"malformed placement plan: {exc}") from exc
        for layer in layers:
            ids = sorted(layer.vram_experts + layer.ram_experts)
            if ids != list(range(plan.num_experts)):
                raise ExpertPlacementError(
                    f"plan layer {layer.layer} does not partition experts 0..{plan.num_experts - 1}"
                )
        return plan


def plan_expert_placement(
    hotness: Mapping[str, Sequence[float]],
    expert_bytes: Mapping[str, int],
    vram_budget_bytes: int,
) -> PlacementPlan:
    """Split every layer's experts into a VRAM bank and a RAM bank.

    ``hotness`` maps a layer key to one non-negative finite score per
    expert (higher is hotter); ``expert_bytes`` maps the same keys to the
    bytes one expert of that layer occupies. Ties break by expert id, so
    a uniform table is the deterministic cold start: the lowest ids fill
    VRAM first. The VRAM bank never exceeds ``vram_budget_bytes``.
    """
    _check_int(vram_budget_bytes, "vram_budget_bytes")
    if vram_budget_bytes < 0:
        raise ExpertPlacementError("vram_budget_bytes must not be negative")
    if not hotness:
        raise ExpertPlacementError("hotness table is empty")
    if set(hotness) != set(expert_bytes):
        raise ExpertPlacementError(
            f"hotness and expert_bytes disagree on layers: {sorted(set(hotness) ^ set(expert_bytes))[:4]}"
        )
    counts = {len(scores) for scores in hotness.values()}
    if len(counts) != 1:
        raise ExpertPlacementError(
            "hotness rows disagree on the expert count: "
            + ", ".join(f"{key}={len(scores)}" for key, scores in hotness.items())
        )
    num_experts = counts.pop()
    if num_experts == 0:
        raise ExpertPlacementError("hotness rows have no experts")
    for key, scores in hotness.items():
        for expert, score in enumerate(scores):
            if isinstance(score, bool) or not isinstance(score, (int, float)):
                raise ExpertPlacementError(f"{key}: expert {expert} hotness {score!r} is not a number")
            if not math.isfinite(score) or score < 0:
                raise ExpertPlacementError(
                    f"{key}: expert {expert} hotness {score!r} must be finite and >= 0"
                )
    for key, size in expert_bytes.items():
        _check_int(size, f"{key}: expert bytes")
        if size <= 0:
            raise ExpertPlacementError(f"{key}: expert bytes must be positive, got {size}")

    keys = sorted(hotness)
    layer_total = {key: num_experts * expert_bytes[key] for key in keys}
    total = sum(layer_total.values())
    budget = min(vram_budget_bytes, total)
    if budget == total:
        return PlacementPlan(
            num_experts,
            tuple(LayerPlan(key, tuple(range(num_experts)), ()) for key in keys),
            total,
            0,
            vram_budget_bytes,
        )
    if budget == 0:
        return PlacementPlan(
            num_experts,
            tuple(LayerPlan(key, (), tuple(range(num_experts))) for key in keys),
            0,
            total,
            vram_budget_bytes,
        )

    # Pass 1: every layer's hottest experts up to its proportional share.
    order = {key: sorted(range(num_experts), key=lambda e: (-hotness[key][e], e)) for key in keys}
    rank = {key: {expert: r for r, expert in enumerate(order[key])} for key in keys}
    chosen: dict[str, list[int]] = {}
    used = 0
    for key in keys:
        share = (budget * layer_total[key]) // total
        size = expert_bytes[key]
        picked: list[int] = []
        for expert in order[key]:
            if (len(picked) + 1) * size > share:
                break
            picked.append(expert)
        chosen[key] = picked
        used += len(picked) * size

    # Pass 2: spend the remainder on the globally hottest experts left over,
    # so the heap fills without dipping below any layer's proportional floor.
    slack = budget - used
    leftovers = sorted(
        (
            (key, expert)
            for key in keys
            for expert in order[key]
            if rank[key][expert] >= len(chosen[key])
        ),
        key=lambda item: (-hotness[item[0]][item[1]], keys.index(item[0]), item[1]),
    )
    for key, expert in leftovers:
        size = expert_bytes[key]
        if size <= slack:
            chosen[key].append(expert)
            slack -= size
            used += size

    layers = []
    for key in keys:
        vram = tuple(sorted(chosen[key]))
        layers.append(LayerPlan(key, vram, tuple(e for e in range(num_experts) if e not in vram)))
    plan = PlacementPlan(num_experts, tuple(layers), used, total - used, vram_budget_bytes)
    assert plan.vram_bytes <= budget, (plan.vram_bytes, budget)
    return plan


def uniform_hotness(layer_keys: Iterable[str], num_experts: int) -> dict[str, list[float]]:
    """The cold-start table: every expert equally hot."""
    return {key: [1.0] * num_experts for key in layer_keys}


def load_hotness(
    path: str | Path, *, layer_keys: Sequence[str] | None = None
) -> dict[str, list[float]]:
    """Read a router statistics file written by ``scripts/moe_expert_stats.py``.

    Scores are per-expert assignment counts. With ``layer_keys`` the table
    must cover exactly those layers.
    """
    path = Path(path)
    try:
        doc = json.loads(path.read_text())
    except (ValueError, OSError) as exc:
        raise ExpertPlacementError(f"{path}: unreadable hotness table: {exc}") from exc
    if not isinstance(doc, dict) or doc.get("schema") != STATS_SCHEMA:
        raise ExpertPlacementError(f"{path}: schema is not {STATS_SCHEMA!r}")
    rows = doc.get("layers")
    if not isinstance(rows, dict) or not rows:
        raise ExpertPlacementError(f"{path}: no per-layer rows")
    hotness: dict[str, list[float]] = {}
    for key, row in rows.items():
        counts = row.get("counts") if isinstance(row, dict) else None
        if not isinstance(counts, list) or not counts:
            raise ExpertPlacementError(f"{path}: layer {key} has no counts")
        try:
            hotness[key] = [float(count) for count in counts]
        except (TypeError, ValueError) as exc:
            raise ExpertPlacementError(f"{path}: layer {key} has a non-numeric count: {exc}") from exc
    if layer_keys is not None:
        missing = sorted(set(layer_keys) - set(hotness))
        extra = sorted(set(hotness) - set(layer_keys))
        if missing or extra:
            raise ExpertPlacementError(
                f"{path}: hotness layers do not match the checkpoint "
                f"(missing {missing[:3]}, unknown {extra[:3]})"
            )
    return hotness


def dump_hotness(
    path: str | Path,
    hotness: Mapping[str, Sequence[float]],
    *,
    model: str = "",
    tokens: int = 0,
) -> None:
    doc = {
        "schema": STATS_SCHEMA,
        "model": model,
        "tokens": int(tokens),
        "layers": {key: {"counts": [int(c) for c in scores]} for key, scores in hotness.items()},
    }
    Path(path).write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")


def placement_env(checkpoint: str | Path, kv_reserve_bytes: int) -> dict[str, str]:
    """Keep mapped cold banks on the host even on cards with VRAM activations."""
    return {
        "MLX_OMARCHY_VRAM_WEIGHTS": str(Path(checkpoint).resolve()),
        "MLX_OMARCHY_HYBRID_OFFLOAD": "1",
        "MLX_OMARCHY_HYBRID_KV_RESERVE_BYTES": str(kv_reserve_bytes),
        "MLX_OMARCHY_VRAM_ACTIVATIONS": "0",
    }


@dataclass(frozen=True)
class CheckpointPlan:
    plan: PlacementPlan
    modules: dict[str, tuple[str, ...]]
    dense_bytes: int
    expert_bytes: int
    device_local_heap_bytes: int
    activation_reserve_bytes: int

    @property
    def kv_reserve_bytes(self) -> int:
        """The hybrid KV reserve that stops the VRAM fill after the hot banks.

        The backend places a tensor in VRAM while ``tensor + placed +
        reserve + 64 MiB`` fits the device-local heap. With the reserve set
        to the heap minus the dense weights, the hot banks and the
        headroom, every later tensor is refused VRAM and lands in RAM.
        """
        reserve = (
            self.device_local_heap_bytes
            - self.dense_bytes
            - self.plan.vram_bytes
            - WEIGHT_HEAP_HEADROOM_BYTES
        )
        if reserve < self.activation_reserve_bytes:
            raise ExpertPlacementError(
                f"VRAM plan leaves {reserve} bytes for activations, below the "
                f"{self.activation_reserve_bytes} byte reserve"
            )
        return reserve

    def env(self, checkpoint: str | Path) -> dict[str, str]:
        return placement_env(checkpoint, self.kv_reserve_bytes)

    def to_json(self, checkpoint: str | Path | None = None) -> dict[str, Any]:
        doc = self.plan.to_json()
        doc.update(
            {
                "modules": {key: list(paths) for key, paths in self.modules.items()},
                "dense_bytes": self.dense_bytes,
                "expert_bytes": self.expert_bytes,
                "device_local_heap_bytes": self.device_local_heap_bytes,
                "activation_reserve_bytes": self.activation_reserve_bytes,
                "kv_reserve_bytes": self.kv_reserve_bytes,
            }
        )
        if checkpoint is not None:
            doc["checkpoint"] = str(Path(checkpoint).resolve())
            doc["env"] = self.env(checkpoint)
        return doc


def plan_from_checkpoint(
    checkpoint: str | Path,
    hotness: Mapping[str, Sequence[float]],
    *,
    device_local_heap_bytes: int,
    activation_reserve_bytes: int = DEFAULT_ACTIVATION_RESERVE_BYTES,
) -> CheckpointPlan:
    """Plan a checkpoint against a hotness table and a device-local heap.

    The dense allocation includes the two int32 routing vectors materialized
    per switched projection. Already banked inputs store those vectors.
    """
    _check_int(device_local_heap_bytes, "device_local_heap_bytes")
    _check_int(activation_reserve_bytes, "activation_reserve_bytes")
    if device_local_heap_bytes <= 0:
        raise ExpertPlacementError("device_local_heap_bytes must be positive")
    if activation_reserve_bytes < 0:
        raise ExpertPlacementError("activation_reserve_bytes must not be negative")
    tensors = checkpoint_tensors(checkpoint)
    num_experts, modules = switch_modules(tensors)
    if not modules:
        raise ExpertPlacementError(f"{checkpoint}: no stacked expert tensors found")
    per_layer = expert_bytes_per_layer(tensors, modules, num_experts)
    if set(hotness) != set(per_layer):
        raise ExpertPlacementError(
            f"hotness layers do not match the checkpoint: "
            f"missing {sorted(set(per_layer) - set(hotness))[:3]}, "
            f"unknown {sorted(set(hotness) - set(per_layer))[:3]}"
        )
    dense = dense_bytes(tensors, modules)
    dense += 2 * num_experts * _DTYPES["I32"] * sum(
        f"{module}.weight" in tensors for paths in modules.values() for module in paths
    )
    expert_total = sum(num_experts * size for size in per_layer.values())
    budget = (
        device_local_heap_bytes - dense - WEIGHT_HEAP_HEADROOM_BYTES - activation_reserve_bytes
    )
    if budget <= 0:
        raise ExpertPlacementError(
            f"device-local heap {device_local_heap_bytes} bytes cannot hold the dense weights "
            f"({dense}) plus the headroom and the {activation_reserve_bytes} byte activation reserve"
        )
    plan = plan_expert_placement(hotness, per_layer, budget)
    return CheckpointPlan(
        plan=plan,
        modules={key: tuple(paths) for key, paths in modules.items()},
        dense_bytes=dense,
        expert_bytes=expert_total,
        device_local_heap_bytes=device_local_heap_bytes,
        activation_reserve_bytes=activation_reserve_bytes,
    )
