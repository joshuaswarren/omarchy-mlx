#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""VRAM/RAM expert banks for mixture-of-experts checkpoints (G25).

Standard library plus numpy; ``materialize`` also needs ``mlx`` and
``mlx_lm`` for the model's ``sanitize`` step.

``plan CHECKPOINT --hotness STATS.json --device-local-heap-bytes N``
    Which experts of every layer go to VRAM. Writes the plan and the loader
    environment as JSON. ``--uniform`` plans without a table (the cold
    start: lowest ids first).

``materialize CHECKPOINT --plan PLAN.json --out OUT_DIR``
    A banked copy of the checkpoint, one tensor at a time: every switched
    projection becomes ``banks.vram.*`` and ``banks.ram.*`` tensors plus a
    ``weight_placement`` and a ``bank_index`` vector. Dense weights and
    vram banks are written first, ram banks last. An empty bank is written
    as a zero-expert tensor.

``fixture OUT_DIR [--layers 48 --experts 128 ...]``
    A banked random-weight ``qwen3_moe`` checkpoint written directly. The
    router is planted so a seeded random subset of every layer's experts
    receives every routed token, and ``expert_stats.json`` beside the
    checkpoint carries the planted routing counts, so ``plan`` on the
    fixture reproduces its banks exactly. Without ``--hot-experts`` the
    subset is whatever the planner picks for ``--device-local-heap-bytes``.
    ``--expert-bits 4,4,3,3`` cycles the affine bit width across layers
    (mixed-precision expert quantization); the per-layer widths land in
    ``expert_bits.json`` and the packed shapes, so the banked loader
    rebuilds every bank at its own width from headers alone.

Why evaluation order matters: on the Omarchy Vulkan backend only a direct
Safetensors load can land in the pure device-local heap (VRAM), the loads are
lazy, and the fill places each tensor by the bytes already placed when the
load is evaluated - normally in parameter-tree order, which interleaves cold
banks with hot ones. ``mlx_lm.utils.load_model`` therefore evaluates the dense
weights and every ``banks.vram`` tensor of a banked checkpoint before any
``banks.ram`` tensor is touched.

Example (64 GB M1 Max, 23.66 GiB device-local heap):

    python3 scripts/moe_expert_banks.py plan ~/.cache/model \\
        --hotness stats.json --device-local-heap-bytes 25400705024 --out plan.json
    python3 scripts/moe_expert_banks.py materialize ~/.cache/model \\
        --plan plan.json --out ~/.cache/model-vram-banks
    env $(python3 -c "import json;print(' '.join(f'{k}={v}' for k,v in json.load(open('plan.json'))['env'].items()))") \\
        mlx_lm.generate --model ~/.cache/model-vram-banks --prompt "..."
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from omarchy_mlx.moe_expert_placement import (  # noqa: E402
    DEFAULT_ACTIVATION_RESERVE_BYTES,
    RAM_BANK,
    VRAM_BANK,
    WEIGHT_HEAP_HEADROOM_BYTES,
    CheckpointPlan,
    ExpertPlacementError,
    LayerPlan,
    PlacementPlan,
    checkpoint_tensors,
    dump_hotness,
    expert_bytes_per_layer,
    load_hotness,
    plan_from_checkpoint,
    switch_modules,
    uniform_hotness,
)

# safetensors dtype -> (numpy dtype, bytes per element)
DTYPES = {
    "F64": ("f8", 8),
    "F32": ("f4", 4),
    "F16": ("f2", 2),
    "BF16": ("u2", 2),  # raw 2-byte words, written and loaded opaquely
    "I64": ("i8", 8),
    "I32": ("i4", 4),
    "I16": ("i2", 2),
    "I8": ("i1", 1),
    "U8": ("u1", 1),
    "U16": ("u2", 2),
    "U32": ("u4", 4),
    "BOOL": ("b1", 1),
}

LEAVES = ("weight", "scales", "biases")
RAM_MARKER = f".banks.{RAM_BANK}."
EXPERT_BITS_SCHEMA = "omarchy-mlx/moe-expert-bits/v1"


def _parse_expert_bits(spec: str) -> list[int]:
    """``--expert-bits``: a comma list of affine bit widths, cycled per layer."""
    try:
        bits = [int(part) for part in str(spec).split(",") if part.strip()]
    except ValueError:
        raise ExpertPlacementError(f"--expert-bits must be a comma list of integers, got {spec!r}")
    if not bits:
        raise ExpertPlacementError("--expert-bits must name at least one bit width")
    for bits_one in bits:
        if not 2 <= bits_one <= 8:
            raise ExpertPlacementError(f"expert bit width {bits_one} outside 2..8")
    return bits


def per_expert_bytes(moe_inter: int, hidden: int, bits: int) -> int:
    """Bytes per expert per layer: the three switched projections packed
    affine at ``bits`` bits, group 64 (weights U32 plus F16 scales/biases)."""
    return 3 * (moe_inter * hidden * bits // 8 + 2 * moe_inter * hidden // 64 * 2)


def tensor_bytes(dtype: str, shape) -> int:
    return math.prod(shape) * DTYPES[dtype][1]


def pack_shards(entries: list[tuple], max_bytes: int) -> list[list[int]]:
    """Indices of ``entries`` grouped into shards of at most ``max_bytes``,
    in order; a single oversized entry gets its own shard."""
    groups: list[list[int]] = [[]]
    acc = 0
    for index, entry in enumerate(entries):
        size = tensor_bytes(entry[1], entry[2])
        if acc + size > max_bytes and groups[-1]:
            groups.append([])
            acc = 0
        groups[-1].append(index)
        acc += size
    return groups


def pack_placement_order(entries: list[tuple], max_bytes: int) -> list[list[int]]:
    """Shards in placement order: every entry that is not a ram bank is
    packed first, then the ram banks, each group starting a fresh shard so
    a shard never mixes the two when it fits."""
    vram_first = [i for i, e in enumerate(entries) if RAM_MARKER not in e[0]]
    ram = [i for i, e in enumerate(entries) if RAM_MARKER in e[0]]
    groups = [[vram_first[i] for i in group] for group in pack_shards([entries[i] for i in vram_first], max_bytes)]
    groups += [[ram[i] for i in group] for group in pack_shards([entries[i] for i in ram], max_bytes)]
    return groups


def shard_name(index: int, total: int) -> str:
    return "model.safetensors" if total == 1 else f"model-{index:05d}-of-{total:05d}.safetensors"


class ShardWriter:
    """One safetensors shard: the padded header is written first so the
    data can stream at fixed offsets."""

    def __init__(self, path: Path, entries: list[tuple[str, str, tuple[int, ...]]]):
        self.path = path
        self.names = [name for name, _, _ in entries]
        if len(set(self.names)) != len(self.names):
            raise ExpertPlacementError(f"{path.name}: duplicate tensor names")
        data_start = 8
        while True:
            header = {"__metadata__": {"format": "pt"}}
            offset = data_start
            for name, dtype, shape in entries:
                size = tensor_bytes(dtype, shape)
                # data_offsets are relative to the data section start.
                header[name] = {
                    "dtype": dtype,
                    "shape": list(shape),
                    "data_offsets": [offset - data_start, offset - data_start + size],
                }
                offset += size
            encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
            header_bytes = (len(encoded) + 7) // 8 * 8
            if data_start == 8 + header_bytes:
                break
            data_start = 8 + header_bytes
        # The declared header length includes the 8-byte alignment padding
        # (trailing spaces), so the data begins exactly where planned.
        with open(path, "wb") as handle:
            handle.write(header_bytes.to_bytes(8, "little"))
            handle.write(encoded)
            handle.write(b" " * (header_bytes - len(encoded)))
        self.header = header
        self.data_start = data_start
        self.offset = data_start
        self.total = offset
        self._handle = open(path, "r+b")  # noqa: SIM115 (closed in close())
        self._handle.seek(data_start)
        self.written: set[str] = set()

    def write(self, name: str, array) -> None:
        import numpy as np

        entry = self.header[name]
        start = self.data_start + entry["data_offsets"][0]
        end = self.data_start + entry["data_offsets"][1]
        if start != self.offset:
            raise ExpertPlacementError(
                f"{self.path.name}: {name} is written at {self.offset}, planned at {start}"
            )
        expected = np.dtype(DTYPES[entry["dtype"]][0])
        if array.dtype != expected:
            raise ExpertPlacementError(
                f"{self.path.name}: {name} arrives as {array.dtype}, planned {expected}"
            )
        if tuple(array.shape) != tuple(entry["shape"]):
            raise ExpertPlacementError(
                f"{self.path.name}: {name} arrives as {tuple(array.shape)}, planned {tuple(entry['shape'])}"
            )
        # A zero-expert bank has no bytes; memoryview.cast refuses empty views.
        raw = memoryview(np.ascontiguousarray(array)).cast("B") if array.size else b""
        if len(raw) != end - start:
            raise ExpertPlacementError(
                f"{self.path.name}: {name} spans {len(raw)} bytes, planned {end - start}"
            )
        self._handle.write(raw)
        self.offset += len(raw)
        self.written.add(name)

    def close(self) -> None:
        missing = [name for name in self.names if name not in self.written]
        self._handle.close()
        if missing:
            raise ExpertPlacementError(f"{self.path.name}: never wrote {missing[:3]}")


def write_index(out: Path, weight_map: dict[str, str], total_size: int) -> None:
    (out / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_size}, "weight_map": weight_map}, indent=1) + "\n"
    )


# --------------------------------------------------------------------------- plan


def cmd_plan(args: argparse.Namespace) -> int:
    if args.uniform:
        num_experts, modules = switch_modules(checkpoint_tensors(args.checkpoint))
        hotness = uniform_hotness(modules, num_experts)
    else:
        if not args.hotness:
            raise ExpertPlacementError("plan needs --hotness STATS.json or --uniform")
        hotness = load_hotness(args.hotness)
    result = plan_from_checkpoint(
        args.checkpoint,
        hotness,
        device_local_heap_bytes=args.device_local_heap_bytes,
        activation_reserve_bytes=args.activation_reserve_bytes,
    )
    doc = result.to_json(args.checkpoint)
    if args.out:
        Path(args.out).write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    plan = result.plan
    print(
        json.dumps(
            {
                "checkpoint": str(Path(args.checkpoint).resolve()),
                "out": args.out,
                "layers": len(plan.layers),
                "experts": plan.num_experts,
                "vram_experts": sum(len(layer.vram_experts) for layer in plan.layers),
                "vram_bytes": plan.vram_bytes,
                "ram_bytes": plan.ram_bytes,
                "dense_bytes": result.dense_bytes,
                "budget_bytes": plan.budget_bytes,
                "kv_reserve_bytes": result.kv_reserve_bytes,
                "env": result.env(args.checkpoint),
            }
        )
    )
    return 0


# -------------------------------------------------------------------- materialize

def _safetensors_dtype(dtype) -> str:
    """The safetensors name of an MLX dtype."""
    import mlx.core as mx

    names = {
        mx.uint8: "U8", mx.uint16: "U16", mx.uint32: "U32", mx.uint64: "U64",
        mx.int8: "I8", mx.int16: "I16", mx.int32: "I32", mx.int64: "I64",
        mx.float16: "F16", mx.bfloat16: "BF16", mx.float32: "F32", mx.float64: "F64",
        mx.bool_: "BOOL", mx.complex64: None,
    }
    name = names.get(dtype)
    if name is None:
        raise ExpertPlacementError(f"unsupported dtype for banking: {dtype}")
    return name


def _to_numpy(arr):
    import numpy as np

    import mlx.core as mx

    if arr.dtype == mx.bfloat16:
        return np.array(arr.view(mx.uint16))
    return np.array(arr)


def cmd_materialize(args: argparse.Namespace) -> int:
    import numpy as np

    import mlx.core as mx
    from mlx_lm import utils as mlx_lm_utils

    source = Path(args.checkpoint)
    out = Path(args.out)
    doc = json.loads(Path(args.plan).read_text())
    plan = PlacementPlan.from_json(doc)
    modules = {key: tuple(paths) for key, paths in doc["modules"].items()}
    layer_of = {module: key for key, paths in modules.items() for module in paths}
    tensors = checkpoint_tensors(source)
    num_experts = plan.num_experts
    if out.exists() and any(out.iterdir()):
        raise ExpertPlacementError(f"{out} is not empty")
    for module in layer_of:
        if f"{module}.weight" not in tensors:
            raise ExpertPlacementError(f"{module}: planned module is not in the checkpoint")

    out.mkdir(parents=True, exist_ok=True)
    for extra in sorted(p for p in source.iterdir() if p.is_file() and not p.name.startswith("model")):
        shutil.copy2(extra, out / extra.name)
    shutil.copy2(args.plan, out / "placement_plan.json")

    config = mlx_lm_utils.load_config(source)
    # mlx-lm 0.32 exposes get_model_classes; 0.31.3 keeps it as _get_classes.
    resolve = getattr(mlx_lm_utils, "get_model_classes", None) or mlx_lm_utils._get_classes
    model_class, args_class = resolve(config=config)
    model = model_class(args_class.from_dict(config))
    weights = {}
    for shard in sorted({t.file for t in tensors.values()}):
        weights.update(mx.load(str(source / shard)))
    if hasattr(model, "sanitize"):
        weights = model.sanitize(weights)

    # Output entries in source order: (out name, dtype, shape, source name
    # or None for the plan vectors, bank or None).
    pieces: list[tuple[str, str, tuple, str | None, str | None]] = []
    seen_vectors: set[str] = set()
    for name, arr in weights.items():
        parts = name.split(".")
        module, leaf = ".".join(parts[:-1]), parts[-1]
        dtype = _safetensors_dtype(arr.dtype)
        if module in layer_of and leaf in LEAVES:
            layer = plan.layer(layer_of[module])
            for bank, ids in ((VRAM_BANK, layer.vram_experts), (RAM_BANK, layer.ram_experts)):
                pieces.append((f"{module}.banks.{bank}.{leaf}", dtype, (len(ids),) + tuple(arr.shape[1:]), name, bank))
            if module not in seen_vectors:
                seen_vectors.add(module)
                pieces.append((f"{module}.weight_placement", "I32", (num_experts,), None, None))
                pieces.append((f"{module}.bank_index", "I32", (num_experts,), None, None))
        else:
            pieces.append((name, dtype, tuple(arr.shape), name, None))

    # Placement priority: everything that is not a ram bank first.
    groups = pack_placement_order([p[:3] for p in pieces], args.max_shard_bytes)
    total = len(groups)
    writers: dict[int, ShardWriter] = {}
    weight_map = {}
    total_size = 0
    for gi, group in enumerate(groups):
        entries = [pieces[i][:3] for i in group]
        writer = ShardWriter(out / shard_name(gi + 1, total), entries)
        for index, entry in zip(group, entries):
            writers[index] = writer
            weight_map[entry[0]] = writer.path.name
        total_size += writer.total

    for index, (out_name, _, _, src_name, bank) in enumerate(pieces):
        if bank == RAM_BANK:
            continue  # written with its vram sibling
        if src_name is None:
            if not out_name.endswith(".weight_placement"):
                continue  # bank_index is written with weight_placement
            module = out_name.rsplit(".", 1)[0]
            layer = plan.layer(layer_of[module])
            placement = np.array([0 if e in set(layer.vram_experts) else 1 for e in range(num_experts)], np.int32)
            writers[index].write(out_name, placement)
            writers[index + 1].write(f"{module}.bank_index", np.array(layer.bank_index(), np.int32))
            continue
        arr = weights[src_name]
        mx.eval(arr)
        array = _to_numpy(arr)
        if bank == VRAM_BANK:
            module, leaf = out_name.split(".banks.")[0], out_name.rsplit(".", 1)[1]
            layer = plan.layer(layer_of[module])
            writers[index].write(
                out_name, array[list(layer.vram_experts)] if layer.vram_experts else array[:0]
            )
            writers[index + 1].write(
                f"{module}.banks.{RAM_BANK}.{leaf}",
                array[list(layer.ram_experts)] if layer.ram_experts else array[:0],
            )
        else:
            writers[index].write(out_name, array)
        del array
    for writer in dict.fromkeys(writers.values()):
        writer.close()
    write_index(out, weight_map, total_size)
    print(json.dumps({"out": str(out), "shards": total, "total_size": total_size, "tensors": len(weight_map)}))
    return 0


# ------------------------------------------------------------------------ fixture


def cmd_fixture(args: argparse.Namespace) -> int:
    import numpy as np

    out = Path(args.out)
    E, L, H, I = args.experts, args.layers, args.hidden, args.moe_inter
    heads, kv_heads, head_dim, vocab, top_k = args.heads, args.kv_heads, args.head_dim, args.vocab, args.top_k
    if H % 64 or I % 64:
        raise ExpertPlacementError("hidden and moe-inter must be multiples of 64 (4-bit, group 64)")
    if not 0 < top_k <= E:
        raise ExpertPlacementError("top-k must be between 1 and the expert count")
    q_dim, kv_dim = heads * head_dim, kv_heads * head_dim
    bits_cycle = _parse_expert_bits(args.expert_bits)
    layer_bits = {layer: bits_cycle[layer % len(bits_cycle)] for layer in range(L)}
    for layer, bits in layer_bits.items():
        for in_dim in (H, I):
            if (in_dim * bits) % 32:
                raise ExpertPlacementError(
                    f"layer {layer}: input dim {in_dim} at {bits} bits does not pack "
                    "into whole 32-bit words")
    per_expert_bits = {bits: per_expert_bytes(I, H, bits) for bits in set(layer_bits.values())}
    per_expert = per_expert_bits[layer_bits[0]]
    expert_bytes = E * sum(per_expert_bits[layer_bits[layer]] for layer in range(L))
    dense = (
        L * (2 * q_dim * H + 2 * kv_dim * H) // 8 * 4  # attention weights
        + L * (2 * q_dim * H + 2 * kv_dim * H) // 64 * 4  # attention scales + biases
        + L * E * H * 2  # routers, unquantized
        + vocab * H * 2  # embeddings
        + (L * (2 * H + 2 * head_dim) + H) * 4  # norms
        + L * 3 * 2 * E * 4  # weight_placement and bank_index vectors
    )
    if args.hot_experts is not None:
        K = args.hot_experts
    else:
        if len(per_expert_bits) > 1:
            raise ExpertPlacementError(
                "mixed --expert-bits needs --hot-experts: the planner splits the heap "
                "per layer by that layer's byte share, so no single K reproduces it")
        if args.device_local_heap_bytes is None:
            raise ExpertPlacementError("fixture needs --hot-experts or --device-local-heap-bytes")
        budget = args.device_local_heap_bytes - dense - WEIGHT_HEAP_HEADROOM_BYTES - args.activation_reserve_bytes
        K = max(0, min(E, budget // (per_expert * L)))
    if not 0 <= K <= E:
        raise ExpertPlacementError("hot experts must be between 0 and the expert count")
    if out.exists() and any(out.iterdir()):
        raise ExpertPlacementError(f"{out} is not empty")
    out.mkdir(parents=True, exist_ok=True)

    root = np.random.SeedSequence(args.seed)
    seeds = root.spawn(L + 2)
    planted: dict[str, tuple[int, ...]] = {}
    stats: dict[str, list[int]] = {}
    router: dict[str, np.ndarray] = {}
    for l in range(L):
        rng = np.random.default_rng(seeds[l])
        key = f"model.layers.{l}"
        vram = tuple(sorted(int(e) for e in rng.choice(E, size=K, replace=False))) if K else ()
        planted[key] = vram
        w = rng.standard_normal((E, H)).astype(np.float32)
        w /= np.sqrt((w**2).sum(axis=1, keepdims=True))
        hot_mask = np.zeros(E, dtype=bool)
        hot_mask[list(vram)] = True
        w[hot_mask] *= 10.0
        w[~hot_mask] *= 0.01
        router[key] = w.astype(np.float16)
        # Routing counts on isotropic hidden states: the planted structure
        # dominates the top-k, so these stand in for a profiling run.
        hidden = np.random.default_rng(seeds[L]).standard_normal((2048, H)).astype(np.float32)
        hidden /= np.sqrt((hidden**2).mean(axis=1, keepdims=True))
        gates = np.exp(hidden @ w.T)
        gates /= gates.sum(axis=1, keepdims=True)
        top = np.argpartition(-gates, top_k - 1, axis=1)[:, :top_k]
        stats[key] = np.bincount(top.ravel(), minlength=E).astype(int).tolist()
        del hidden, gates, top, w

    config = {
        "model_type": "qwen3_moe",
        "hidden_size": H,
        "num_hidden_layers": L,
        "intermediate_size": I,
        "moe_intermediate_size": I,
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
        "num_experts": E,
        "num_experts_per_tok": top_k,
        "decoder_sparse_step": 1,
        "mlp_only_layers": [],
        "rms_norm_eps": 1e-6,
        "vocab_size": vocab,
        "rope_theta": 1000000.0,
        "tie_word_embeddings": True,
        "max_position_embeddings": 40960,
        "norm_topk_prob": True,
        "quantization": {"group_size": 64, "bits": 4, "mode": "affine"},
    }
    (out / "config.json").write_text(json.dumps(config, indent=1) + "\n")
    dump_hotness(out / "expert_stats.json", stats, model=f"qwen3_moe-fixture:{args.seed}", tokens=2048 * top_k)
    (out / "planted_hot_experts.json").write_text(json.dumps(planted, indent=1, sort_keys=True) + "\n")
    (out / "expert_bits.json").write_text(json.dumps({
        "schema": EXPERT_BITS_SCHEMA, "model_type": "qwen3_moe",
        "mode": "affine", "group_size": 64,
        "layers": {f"model.layers.{layer}": layer_bits[layer] for layer in range(L)},
    }, indent=1, sort_keys=True) + "\n")

    # Layout: (name, dtype, shape). Every tensor is produced at write time
    # from a seed derived from (seed, layout index), so write order never
    # changes the bytes and only one tensor is resident.
    layout: list[tuple[str, str, tuple]] = []

    def add(name, dtype, shape):
        layout.append((name, dtype, tuple(shape)))

    for l in range(L):
        p = f"model.layers.{l}"
        add(f"{p}.input_layernorm.weight", "F32", (H,))
        add(f"{p}.post_attention_layernorm.weight", "F32", (H,))
        for name, out_dim, in_dim in (("q_proj", q_dim, H), ("k_proj", kv_dim, H), ("v_proj", kv_dim, H), ("o_proj", H, q_dim)):
            for leaf in LEAVES:
                add(f"{p}.self_attn.{name}.{leaf}", "U32" if leaf == "weight" else "F16",
                    (out_dim, in_dim // (8 if leaf == "weight" else 64)))
        add(f"{p}.self_attn.q_norm.weight", "F32", (head_dim,))
        add(f"{p}.self_attn.k_norm.weight", "F32", (head_dim,))
        vram = planted[p]
        ram = tuple(e for e in range(E) if e not in set(vram))
        bits = layer_bits[l]
        for name, out_dim, in_dim in (("gate_proj", I, H), ("up_proj", I, H), ("down_proj", H, I)):
            module = f"{p}.mlp.switch_mlp.{name}"
            words, groups = in_dim * bits // 32, in_dim // 64
            for bank, ids in ((VRAM_BANK, vram), (RAM_BANK, ram)):
                for leaf in LEAVES:
                    add(f"{module}.banks.{bank}.{leaf}", "U32" if leaf == "weight" else "F16",
                        (len(ids), out_dim, words if leaf == "weight" else groups))
            add(f"{module}.weight_placement", "I32", (E,))
            add(f"{module}.bank_index", "I32", (E,))
        add(f"{p}.mlp.gate.weight", "F16", (E, H))
    add("model.embed_tokens.weight", "F16", (vocab, H))
    add("model.norm.weight", "F32", (H,))

    def produce(index, name, dtype, shape):
        rng = np.random.default_rng(np.random.SeedSequence(entropy=args.seed, spawn_key=(index,)))
        parts = name.split(".")
        leaf = parts[-1]
        if leaf == "gate" or name.endswith(".mlp.gate.weight"):
            return router[".".join(parts[:3])]
        if leaf == "weight_placement":
            vram = planted[".".join(parts[:3])]
            return np.array([0 if e in set(vram) else 1 for e in range(E)], np.int32)
        if leaf == "bank_index":
            vram = planted[".".join(parts[:3])]
            slots = [0] * E
            for slot, e in enumerate(vram):
                slots[e] = slot
            for slot, e in enumerate(e for e in range(E) if e not in set(vram)):
                slots[e] = slot
            return np.array(slots, np.int32)
        if "norm.weight" in name:
            return np.ones(shape, np.float32)
        if leaf == "scales" or leaf == "biases":
            source = index if leaf == "scales" else index - 1
            srng = np.random.default_rng(np.random.SeedSequence(entropy=args.seed, spawn_key=(source,)))
            scales = (srng.random(shape) * 0.01 + 0.005).astype(np.float16)
            return scales if leaf == "scales" else (-scales / 2).astype(np.float16)
        if dtype == "U32":
            return rng.integers(0, 2**32, size=shape, dtype=np.uint32)
        if name == "model.embed_tokens.weight":
            return (rng.standard_normal(shape) * 0.02).astype(np.float16)
        raise ExpertPlacementError(f"{name}: no producer")

    # Placement priority: everything that is not a ram bank first.
    groups = pack_placement_order(layout, args.shard_bytes)
    total = len(groups)
    weight_map = {}
    total_size = 0
    for gi, group in enumerate(groups):
        entries = [layout[i] for i in group]
        writer = ShardWriter(out / shard_name(gi + 1, total), entries)
        for index, (name, dtype, shape) in zip(group, entries):
            writer.write(name, produce(index, name, dtype, shape))
            weight_map[name] = writer.path.name
        writer.close()
        total_size += writer.total
    write_index(out, weight_map, total_size)

    # The plan beside the checkpoint names the real device-local heap, so its
    # KV reserve stops the fill right after the planted hot banks. Without an
    # explicit --hot-experts the planted banks must be what the planner
    # chooses for that heap; with one, the planted subset is deliberate and
    # the planner's own choice is recorded beside it.
    checkpoint_tensors(out)
    result = None
    planner_choice = None
    if args.device_local_heap_bytes is not None:
        tensors = checkpoint_tensors(out)
        num_experts, modules = switch_modules(tensors)
        per_layer = expert_bytes_per_layer(tensors, modules, num_experts)
        chosen = plan_from_checkpoint(
            out,
            load_hotness(out / "expert_stats.json"),
            device_local_heap_bytes=args.device_local_heap_bytes,
            activation_reserve_bytes=args.activation_reserve_bytes,
        )
        planner_choice = len(chosen.plan.layers[0].vram_experts) if chosen.plan.layers else 0
        if args.hot_experts is None:
            result = chosen
            mismatched = [k for k in planted if result.plan.layer(k).vram_experts != planted[k]]
            if mismatched:
                raise ExpertPlacementError(
                    f"planner chose different banks for {len(mismatched)} layers (first {mismatched[:2]}): "
                    f"planned {result.plan.layer(mismatched[0]).vram_experts[:5]}..., planted {planted[mismatched[0]][:5]}..."
                )
        else:
            layers = tuple(
                LayerPlan(key, planted[key], tuple(e for e in range(E) if e not in set(planted[key])))
                for key in sorted(planted)
            )
            vram_bytes = sum(len(planted[key]) * per_layer[key] for key in planted)
            result = CheckpointPlan(
                plan=PlacementPlan(E, layers, vram_bytes, chosen.expert_bytes - vram_bytes, chosen.plan.budget_bytes),
                modules=chosen.modules,
                dense_bytes=chosen.dense_bytes,
                expert_bytes=chosen.expert_bytes,
                device_local_heap_bytes=args.device_local_heap_bytes,
                activation_reserve_bytes=args.activation_reserve_bytes,
            )
        (out / "plan.json").write_text(json.dumps(result.to_json(out), indent=1, sort_keys=True) + "\n")
    params = L * E * 3 * I * H + L * (2 * q_dim * H + 2 * kv_dim * H) + L * E * H + vocab * H
    print(json.dumps({
        "out": str(out), "layers": L, "experts": E, "hot_experts": K, "top_k": top_k, "seed": args.seed,
        "params": int(params), "expert_bytes": int(expert_bytes), "dense_bytes": int(dense),
        "expert_bits": {f"model.layers.{layer}": layer_bits[layer] for layer in range(L)},
        "shards": total, "total_size": total_size,
        "kv_reserve_bytes": result.kv_reserve_bytes if result else None,
        "planner_choice": planner_choice,
        "env": result.env(out) if result else None,
    }))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("plan", help="plan expert placement for a checkpoint")
    p.add_argument("checkpoint")
    p.add_argument("--hotness", help="router statistics JSON (scripts/moe_expert_stats.py)")
    p.add_argument("--uniform", action="store_true", help="cold start: lowest ids first")
    p.add_argument("--device-local-heap-bytes", type=int, required=True,
                   help="the pure DEVICE_LOCAL heap size (vulkaninfo memoryHeaps[0] size)")
    p.add_argument("--activation-reserve-bytes", type=int, default=DEFAULT_ACTIVATION_RESERVE_BYTES)
    p.add_argument("--out")
    p.set_defaults(func=cmd_plan)

    m = sub.add_parser("materialize", help="write a banked copy of a checkpoint")
    m.add_argument("checkpoint")
    m.add_argument("--plan", required=True)
    m.add_argument("--out", required=True)
    m.add_argument("--max-shard-bytes", type=int, default=4 * 1024**3)
    m.set_defaults(func=cmd_materialize)

    f = sub.add_parser("fixture", help="write a banked random-weight qwen3_moe checkpoint")
    f.add_argument("out")
    f.add_argument("--layers", type=int, default=48)
    f.add_argument("--experts", type=int, default=128)
    f.add_argument("--hidden", type=int, default=4096)
    f.add_argument("--moe-inter", type=int, default=1216)
    f.add_argument("--heads", type=int, default=32)
    f.add_argument("--kv-heads", type=int, default=8)
    f.add_argument("--head-dim", type=int, default=128)
    f.add_argument("--vocab", type=int, default=151936)
    f.add_argument("--top-k", type=int, default=8)
    f.add_argument("--hot-experts", type=int, help="planted hot experts per layer (default: what the heap allows)")
    f.add_argument("--expert-bits", default="4",
                   help="affine bit widths cycled across layers, e.g. 4,4,3,3 (default: 4)")
    f.add_argument("--device-local-heap-bytes", type=int)
    f.add_argument("--activation-reserve-bytes", type=int, default=DEFAULT_ACTIVATION_RESERVE_BYTES)
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--shard-bytes", type=int, default=4 * 1024**3)
    f.set_defaults(func=cmd_fixture)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ExpertPlacementError as exc:
        raise SystemExit(f"moe_expert_banks: {exc}")
