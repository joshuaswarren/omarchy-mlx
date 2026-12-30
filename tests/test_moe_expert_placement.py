"""VRAM/RAM expert placement: planner math, checkpoint discovery, shard
layout and the banked fixture, all on plain Python (no mlx).

The planner is a pure function of a hotness table, per-expert bytes and a
budget; these tests pin its proportional floors, its leftover fill, its
determinism and its refusals, and they pin that a banked checkpoint is laid
out so that load order is placement priority.
"""

import importlib.util
import json
import struct
from pathlib import Path

import pytest

from omarchy_mlx.moe_expert_placement import (
    RAM_BANK,
    STATS_SCHEMA,
    VRAM_BANK,
    WEIGHT_HEAP_HEADROOM_BYTES,
    ExpertPlacementError,
    PlacementPlan,
    checkpoint_tensors,
    dense_bytes,
    dump_hotness,
    expert_bytes_per_layer,
    layer_key,
    load_hotness,
    plan_expert_placement,
    plan_from_checkpoint,
    switch_modules,
    uniform_hotness,
)

from scripts import moe_expert_placement_check as check

REPO = Path(__file__).resolve().parent.parent


def _script():
    spec = importlib.util.spec_from_file_location(
        "moe_expert_banks", REPO / "scripts" / "moe_expert_banks.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


HOT = {
    "model.layers.0": [8, 7, 6, 5, 4, 3, 2, 1],
    "model.layers.1": [1] * 8,
    "model.layers.2": [1, 2, 3, 4, 5, 6, 7, 8],
}
BYTES = {"model.layers.0": 100, "model.layers.1": 100, "model.layers.2": 100}


class TestPlanner:
    def test_proportional_floors_pick_each_layers_hottest(self):
        plan = plan_expert_placement(HOT, BYTES, 1200)
        assert plan.vram_bytes == 1200 and plan.ram_bytes == 1200
        assert [layer.vram_experts for layer in plan.layers] == [
            (0, 1, 2, 3),
            (0, 1, 2, 3),
            (4, 5, 6, 7),
        ]
        assert all(layer.ram_experts == tuple(e for e in range(8) if e not in layer.vram_experts) for layer in plan.layers)

    def test_leftover_goes_to_the_globally_hottest_remaining_expert(self):
        plan = plan_expert_placement(HOT, BYTES, 1300)
        assert plan.vram_bytes == 1300
        # Layer 0's next expert scores 4, layer 2's next scores 4: the tie
        # breaks on layer order, then expert id.
        assert plan.layers[0].vram_experts == (0, 1, 2, 3, 4)
        assert plan.layers[1].vram_experts == (0, 1, 2, 3)
        assert plan.layers[2].vram_experts == (4, 5, 6, 7)

    def test_budget_is_never_exceeded_and_is_deterministic(self):
        for budget in range(0, 2401, 7):
            plan = plan_expert_placement(HOT, BYTES, budget)
            assert plan.vram_bytes <= budget
            assert plan == plan_expert_placement(HOT, BYTES, budget)

    def test_whole_budget_and_no_budget(self):
        full = plan_expert_placement(HOT, BYTES, 10**9)
        assert full.ram_bytes == 0 and all(layer.ram_experts == () for layer in full.layers)
        none = plan_expert_placement(HOT, BYTES, 0)
        assert none.vram_bytes == 0 and all(layer.vram_experts == () for layer in none.layers)

    def test_unequal_layers_get_shares_proportional_to_their_bytes(self):
        plan = plan_expert_placement(
            {"model.layers.0": [3, 2, 1], "model.layers.1": [1, 2, 3]},
            {"model.layers.0": 100, "model.layers.1": 300},
            500,
        )
        # Layer 0 is 300 of 900 bytes -> share 166 -> one expert; layer 1
        # is 600 of 900 -> share 333 -> one expert; leftover 100 -> layer 0.
        assert plan.layers[0].vram_experts == (0, 1)
        assert plan.layers[1].vram_experts == (2,)
        assert plan.vram_bytes == 500

    def test_json_round_trip_and_partition_check(self):
        plan = plan_expert_placement(HOT, BYTES, 1300)
        assert PlacementPlan.from_json(plan.to_json()) == plan
        broken = plan.to_json()
        broken["layers"][0]["ram_experts"] = []
        with pytest.raises(ExpertPlacementError, match="does not partition"):
            PlacementPlan.from_json(broken)
        with pytest.raises(ExpertPlacementError, match="schema"):
            PlacementPlan.from_json({"schema": "other"})

    @pytest.mark.parametrize(
        "bad, message",
        [
            ({"model.layers.0": [1] * 7, **{k: v for k, v in HOT.items() if k != "model.layers.0"}}, "expert count"),
            ({"model.layers.0": [1] * 8}, "disagree on layers"),
            ({k: [float("nan")] * 8 for k in HOT}, "finite"),
            ({k: [-1] * 8 for k in HOT}, "finite"),
            ({k: [True] + [1] * 7 for k in HOT}, "not a number"),
            ({}, "empty"),
        ],
    )
    def test_refuses_malformed_hotness(self, bad, message):
        with pytest.raises(ExpertPlacementError, match=message):
            plan_expert_placement(bad, BYTES, 1000)

    def test_refuses_malformed_budget_and_bytes(self):
        with pytest.raises(ExpertPlacementError, match="integer"):
            plan_expert_placement(HOT, BYTES, True)
        with pytest.raises(ExpertPlacementError, match="negative"):
            plan_expert_placement(HOT, BYTES, -1)
        with pytest.raises(ExpertPlacementError, match="positive"):
            plan_expert_placement(HOT, dict(BYTES, **{"model.layers.0": 0}), 1000)

    def test_uniform_cold_start_and_bank_index(self):
        table = uniform_hotness(["model.layers.0"], 8)
        assert table == {"model.layers.0": [1.0] * 8}
        plan = plan_expert_placement(table, {"model.layers.0": 10}, 30)
        assert plan.layers[0].vram_experts == (0, 1, 2)
        # Slot inside the bank by ascending id, so an id-sorted run stays
        # sorted per bank.
        assert plan.layers[0].bank_index() == [0, 1, 2, 0, 1, 2, 3, 4]
        assert plan.layers[0].bank_of(0) == VRAM_BANK and plan.layers[0].bank_of(7) == RAM_BANK

    def test_hotness_file_round_trip_and_mismatch(self, tmp_path):
        path = tmp_path / "stats.json"
        dump_hotness(path, HOT, model="m", tokens=10)
        assert load_hotness(path) == HOT
        assert json.loads(path.read_text())["schema"] == STATS_SCHEMA
        with pytest.raises(ExpertPlacementError, match="do not match"):
            load_hotness(path, layer_keys=["model.layers.0"])
        path.write_text(json.dumps({"schema": "x", "layers": {}}))
        with pytest.raises(ExpertPlacementError, match="schema"):
            load_hotness(path)
        path.write_text(json.dumps({"schema": STATS_SCHEMA, "layers": {"a": {"counts": [1]}}}))
        assert load_hotness(path) == {"a": [1.0]}


def _safetensors(path, tensors, header_extra=0):
    """Write a safetensors file from {name: (dtype, shape, bytes)}."""
    header = {"__metadata__": {"format": "pt"}}
    data_start = 8
    while True:
        header = {"__metadata__": {"format": "pt"}}
        offset = data_start
        for name, (dtype, shape, _) in tensors.items():
            size = len(tensors[name][2])
            header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset - data_start, offset - data_start + size]}
            offset += size
        encoded = json.dumps(header, separators=(",", ":")).encode()
        total = (len(encoded) + 7 + header_extra) // 8 * 8
        if data_start == 8 + total:
            break
        data_start = 8 + total
    with open(path, "wb") as handle:
        handle.write(total.to_bytes(8, "little"))
        handle.write(encoded)
        handle.write(b" " * (total - len(encoded)))
        for _, (_, _, raw) in tensors.items():
            handle.write(raw)
    return offset


def _checkpoint(tmp_path, banked=False, shards=1):
    """A tiny qwen3_moe-shaped checkpoint: two layers, 8 experts, 4-bit."""
    E, OUT, IN_WORDS, IN = 8, 16, 2, 16
    per = {"weight": ("U32", (E, OUT, IN_WORDS), bytes(4 * E * OUT * IN_WORDS)),
           "scales": ("F16", (E, OUT, 1), bytes(2 * E * OUT)),
           "biases": ("F16", (E, OUT, 1), bytes(2 * E * OUT))}
    tensors = {}
    for layer in range(2):
        p = f"model.layers.{layer}"
        tensors[f"{p}.mlp.gate.weight"] = ("F16", (E, IN), bytes(2 * E * IN))
        tensors[f"{p}.input_layernorm.weight"] = ("F32", (IN,), bytes(4 * IN))
        for proj in ("gate_proj", "up_proj", "down_proj"):
            module = f"{p}.mlp.switch_mlp.{proj}"
            if banked:
                for bank, n in ((VRAM_BANK, 6), (RAM_BANK, 2)):
                    for leaf, (dtype, shape, raw) in per.items():
                        tensors[f"{module}.banks.{bank}.{leaf}"] = (dtype, (n,) + shape[1:], raw[: len(raw) * n // E])
                tensors[f"{module}.weight_placement"] = ("I32", (E,), bytes(4 * E))
                tensors[f"{module}.bank_index"] = ("I32", (E,), bytes(4 * E))
            else:
                for leaf, spec in per.items():
                    tensors[f"{module}.{leaf}"] = spec
    d = tmp_path / ("banked" if banked else "plain")
    d.mkdir()
    names = list(tensors)
    groups = [names[i::shards] for i in range(shards)] if shards > 1 else [names]
    weight_map = {}
    for index, group in enumerate(groups):
        name = "model.safetensors" if shards == 1 else f"model-{index + 1:05d}-of-{shards:05d}.safetensors"
        _safetensors(d / name, {k: tensors[k] for k in group})
        weight_map.update({k: name for k in group})
    (d / "config.json").write_text(json.dumps({"model_type": "qwen3_moe"}))
    (d / "tokenizer.json").write_text("{}")
    if shards > 1:
        (d / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    return d


class TestCheckpointDiscovery:
    def test_switch_modules_and_layer_keys(self, tmp_path):
        d = _checkpoint(tmp_path)
        tensors = checkpoint_tensors(d)
        experts, modules = switch_modules(tensors)
        assert experts == 8
        assert set(modules) == {"model.layers.0", "model.layers.1"}
        assert len(modules["model.layers.0"]) == 3
        assert layer_key("model.layers.3.mlp.switch_mlp.gate_proj") == "model.layers.3"
        assert layer_key("model.switch_mlp.gate_proj") == "model"
        per_layer = expert_bytes_per_layer(tensors, modules, experts)
        # 3 projections x (8 experts x 16 x 2 words x 4 B + 2 x 8 x 16 x 2 B) / 8 experts
        assert per_layer["model.layers.0"] == 3 * (16 * 2 * 4 + 2 * 16 * 2)
        dense = dense_bytes(tensors, modules)
        assert dense == 2 * (8 * 16 * 2 + 16 * 4)

    def test_banked_checkpoint_reports_the_parent_module_with_summed_banks(self, tmp_path):
        d = _checkpoint(tmp_path, banked=True)
        tensors = checkpoint_tensors(d)
        experts, modules = switch_modules(tensors)
        assert experts == 8
        assert set(modules) == {"model.layers.0", "model.layers.1"}
        plain = checkpoint_tensors(_checkpoint(tmp_path))
        assert expert_bytes_per_layer(tensors, modules, experts) == expert_bytes_per_layer(
            plain, modules, experts
        )
        # The placement vectors load with the dense weights.
        assert dense_bytes(tensors, modules) == dense_bytes(plain, modules) + 2 * 3 * 2 * 8 * 4

    def test_plan_from_checkpoint_budget_reserve_and_env(self, tmp_path):
        d = _checkpoint(tmp_path)
        per_layer_bytes = 3 * (16 * 2 * 4 + 2 * 16 * 2) * 8
        banked = _checkpoint(tmp_path, banked=True)
        dense = sum(t.nbytes for n, t in checkpoint_tensors(banked).items() if ".banks." not in n)
        heap = dense + WEIGHT_HEAP_HEADROOM_BYTES + 1000 + per_layer_bytes
        result = plan_from_checkpoint(
            d, uniform_hotness(["model.layers.0", "model.layers.1"], 8),
            device_local_heap_bytes=heap, activation_reserve_bytes=1000,
        )
        # One layer's worth of experts fits: the proportional pass gives
        # every layer half, so four experts of each layer take VRAM.
        assert result.plan.layers[0].vram_experts == (0, 1, 2, 3)
        assert result.plan.vram_bytes == per_layer_bytes
        assert result.dense_bytes == dense
        assert result.kv_reserve_bytes == 1000
        assert result == plan_from_checkpoint(
            banked, uniform_hotness(["model.layers.0", "model.layers.1"], 8),
            device_local_heap_bytes=heap, activation_reserve_bytes=1000,
        )
        env = result.env(d)
        assert env["MLX_OMARCHY_HYBRID_OFFLOAD"] == "1"
        assert env["MLX_OMARCHY_VRAM_WEIGHTS"] == str(d.resolve())
        assert env["MLX_OMARCHY_HYBRID_KV_RESERVE_BYTES"] == str(result.kv_reserve_bytes)

    def test_plan_from_checkpoint_refusals(self, tmp_path):
        d = _checkpoint(tmp_path)
        dense = 2 * (8 * 16 * 2 + 16 * 4)
        with pytest.raises(ExpertPlacementError, match="cannot hold the dense weights"):
            plan_from_checkpoint(d, uniform_hotness(["model.layers.0", "model.layers.1"], 8), device_local_heap_bytes=dense)
        with pytest.raises(ExpertPlacementError, match="do not match the checkpoint"):
            plan_from_checkpoint(d, {"model.layers.0": [1] * 8}, device_local_heap_bytes=2**40)
        with pytest.raises(ExpertPlacementError, match="no safetensors shards"):
            plan_from_checkpoint(d.parent, {"x": [1]}, device_local_heap_bytes=2**40)
        dense_only = tmp_path / "dense"
        dense_only.mkdir()
        _safetensors(dense_only / "model.safetensors", {"model.norm.weight": ("F32", (4,), bytes(16))})
        with pytest.raises(ExpertPlacementError, match="no stacked expert"):
            plan_from_checkpoint(dense_only, {"x": [1]}, device_local_heap_bytes=2**40)

    def test_header_errors(self, tmp_path):
        d = _checkpoint(tmp_path, shards=2)
        (d / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"ghost": "model-00001-of-00002.safetensors"}}))
        with pytest.raises(ExpertPlacementError, match="absent from the shards"):
            checkpoint_tensors(d)
        bad = tmp_path / "bad"
        bad.mkdir()
        (bad / "model.safetensors").write_bytes(b"\x01" * 3)
        with pytest.raises(ExpertPlacementError, match="short header"):
            checkpoint_tensors(bad)


class TestSmoke95B:
    sequence = [("embed.weight", 8), ("gate.banks.vram.weight", 32), ("gate.banks.ram.weight", 64)]
    hot = ("[omarchy-weights] placement=device-local heap=0 bytes=8 mapped=0\n"
           "[omarchy-weights] placement=staging heap=1 bytes=8 mapped=1\n"
           "[omarchy-weights] placement=device-local heap=0 bytes=32 mapped=0\n")
    mapped = "[omarchy-weights] placement=mapped copies=0\n"

    def finish(self, *, rss=87, log=None, sequence=None, **fields):
        result = {
            "smoke_95b": True, "control": False, "parameters": 95_000_000_000,
            "experts": 128, "experts_per_token": 8, "checkpoint_bytes": 104,
            "device_info": {"device_local_memory": 48, "total_memory": 96},
            "meminfo_start": {"MemTotal": 128, "MemAvailable": 112},
            "after_load": {"mx_peak_memory": 104, "meminfo": {"MemAvailable": 40}},
            "after_decode": {"mx_peak_memory": 110, "meminfo": {"MemAvailable": 39}},
            "after_prefill": {"mx_peak_memory": 114, "meminfo": {"MemAvailable": 38}},
            "decode": {"tokens": 128, "vk_compute_dispatches": 512},
            **fields,
        }
        if failure := check._model_failure(result):
            result.update(verdict="FAIL", fail_reason=failure)
        else:
            check._finish(result, sequence or self.sequence, self.hot + self.mapped if log is None else log, rss, 0)
        return result

    def test_peak_counts_card_allocations_once_and_excludes_staging_and_mapped_weights(self):
        result = self.finish()
        assert result["verdict"] == "PASS"
        assert result["peak"]["vram_bytes"] == 40
        assert result["peak"]["rss_plus_vram_bytes"] == 127

    @pytest.mark.parametrize("case,reason", [
        ({"rss": 88}, "strictly below"),
        ({"rss": 89}, "strictly below"),
        ({"rss": 0}, "invalid peak"),
        ({"parameters": 94_999_999_999}, "95B"),
        ({"experts_per_token": 128}, "sparse"),
        ({"checkpoint_bytes": 48}, "exceed device-local"),
        ({"device_info": {"total_memory": 48, "device_local_memory": 48}}, "host-visible heap"),
        ({"device_info": {"simulated": 1}}, "simulated"),
        ({"decode": {"tokens": 127, "vk_compute_dispatches": 512}}, "128 tokens"),
        ({"decode": {"tokens": 128, "vk_compute_dispatches": 0}}, "Vulkan"),
        ({"log": hot}, "mapped allocations"),
        ({"log": mapped + hot}, "mapped allocations"),
        ({"log": mapped}, "placement counts"),
        ({"sequence": sequence[:2]}, "cold experts"),
        ({"verdict": "FAIL", "fail_reason": "OOM"}, "OOM"),
    ])
    def test_negative_controls(self, case, reason):
        result = self.finish(**case)
        assert result["verdict"] == "FAIL"
        assert reason in result["fail_reason"]

    @pytest.mark.parametrize("args", [["--control"], ["--decode", "127"]])
    def test_rejects_weaker_arms_before_loading(self, tmp_path, args, capsys):
        with pytest.raises(SystemExit) as exc:
            check.main([str(tmp_path), "--smoke-95b", "--weights-log", "weights.log", "--out", "result.json", *args])
        assert exc.value.code == 2
        assert "exactly 128 tokens" in capsys.readouterr().err


class TestShardLayout:
    def test_writer_emits_relative_offsets_and_pads_the_header(self, tmp_path):
        module = _script()
        entries = [("a.weight", "U32", (2, 3)), ("b.scales", "F16", (2, 4)), ("c", "F32", (1,))]
        writer = module.ShardWriter(tmp_path / "model.safetensors", entries)
        import numpy as np

        writer.write("a.weight", np.zeros((2, 3), np.uint32))
        writer.write("b.scales", np.zeros((2, 4), np.float16))
        writer.write("c", np.zeros((1,), np.float32))
        writer.close()
        raw = (tmp_path / "model.safetensors").read_bytes()
        (header_bytes,) = struct.unpack("<Q", raw[:8])
        assert header_bytes % 8 == 0 and len(raw) == writer.total
        header = json.loads(raw[8 : 8 + header_bytes])
        assert header["a.weight"]["data_offsets"] == [0, 24]
        assert header["c"]["data_offsets"] == [24 + 16, 24 + 16 + 4]
        infos = checkpoint_tensors(tmp_path)
        assert set(infos) == {"a.weight", "b.scales", "c"}
        assert infos["a.weight"].data_offset == 0

    def test_writer_refuses_out_of_order_or_wrong_arrays(self, tmp_path):
        module = _script()
        import numpy as np

        writer = module.ShardWriter(tmp_path / "m.safetensors", [("a", "U32", (2,)), ("b", "U32", (2,))])
        with pytest.raises(ExpertPlacementError, match="planned <class 'numpy.uint32'>|planned uint32"):
            writer.write("a", np.zeros((2,), np.float32))
        writer.write("a", np.zeros((2,), np.uint32))
        with pytest.raises(ExpertPlacementError, match="written at"):
            writer.write("a", np.zeros((2,), np.uint32))
        with pytest.raises(ExpertPlacementError, match="never wrote"):
            writer.close()

    def test_placement_order_groups_and_shard_names(self):
        module = _script()
        entries = [("d0", "U32", (10,)), ("v0", "U32", (10,)), (f"x.banks.{RAM_BANK}.weight", "U32", (10,)),
                   ("d1", "U32", (10,)), (f"x.banks.{VRAM_BANK}.weight", "U32", (10,)), (f"y.banks.{RAM_BANK}.scales", "U32", (10,))]
        groups = module.pack_placement_order(entries, 10 * 4)
        assert groups == [[0], [1], [3], [4], [2], [5]]
        assert module.shard_name(1, 1) == "model.safetensors"
        assert module.shard_name(2, 12) == "model-00002-of-00012.safetensors"


class TestFixture:
    def test_fixture_layout_plan_and_planted_banks(self, tmp_path, capsys):
        module = _script()
        out = tmp_path / "fx"
        heap = _toy_heap(module, hot=6)
        code = module.main([
            "fixture", str(out), "--layers", "2", "--experts", "8", "--hidden", "64", "--moe-inter", "128",
            "--heads", "4", "--kv-heads", "2", "--head-dim", "16", "--vocab", "128", "--top-k", "2",
            "--hot-experts", "6", "--seed", "5", "--shard-bytes", "20000", "--device-local-heap-bytes", str(heap),
            "--activation-reserve-bytes", "1000",
        ])
        assert code == 0
        index = json.loads((out / "model.safetensors.index.json").read_text())
        sequence = _load_sequence(out, index["weight_map"])
        first_ram = next(i for i, name in enumerate(sequence) if f".banks.{RAM_BANK}." in name)
        assert all(f".banks.{RAM_BANK}." in name for name in sequence[first_ram:])
        assert first_ram > 0 and len(sequence) - first_ram == 2 * 3 * 3  # 2 layers x 3 projections x 3 leaves
        # Every shard before the first ram bank holds no ram bank.
        shard_of = index["weight_map"]
        ram_shards = {shard_of[name] for name in sequence[first_ram:]}
        assert all(shard_of[name] not in ram_shards for name in sequence[:first_ram])
        with pytest.raises(SystemExit) as exc:
            check.main([str(out), "--smoke-95b", "--weights-log", "weights.log", "--out", "result.json"])
        assert exc.value.code == 2
        assert "not a generated fixture" in capsys.readouterr().err
        planted = json.loads((out / "planted_hot_experts.json").read_text())
        assert all(len(v) == 6 for v in planted.values())
        plan = json.loads((out / "plan.json").read_text())
        assert {layer["layer"]: tuple(layer["vram_experts"]) for layer in plan["layers"]} == {
            k: tuple(v) for k, v in planted.items()
        }
        stats = load_hotness(out / "expert_stats.json")
        for key, counts in stats.items():
            assert sum(counts) == 2048 * 2
            hot = sorted(range(8), key=lambda e: -counts[e])[:6]
            assert sorted(hot) == sorted(planted[key]), (key, counts)
        # Re-planning the banked checkpoint from its stats reproduces it too.
        again = plan_from_checkpoint(out, stats, device_local_heap_bytes=heap, activation_reserve_bytes=1000)
        assert {layer.layer: layer.vram_experts for layer in again.plan.layers} == {k: tuple(v) for k, v in planted.items()}

    def test_fixture_refuses_a_non_empty_directory_and_checks_the_plan(self, tmp_path):
        module = _script()
        out = tmp_path / "fx"
        out.mkdir()
        (out / "x").write_text("")
        with pytest.raises(ExpertPlacementError, match="not empty"):
            module.main(["fixture", str(out), "--layers", "1", "--experts", "8", "--hidden", "64", "--moe-inter", "128",
                         "--heads", "4", "--kv-heads", "2", "--head-dim", "16", "--vocab", "128", "--top-k", "2",
                         "--hot-experts", "4", "--device-local-heap-bytes", str(2**40), "--activation-reserve-bytes", "1"])
        with pytest.raises(ExpertPlacementError, match="needs --hot-experts or --device-local-heap-bytes"):
            module.main(["fixture", str(tmp_path / "fx2"), "--layers", "1", "--experts", "8", "--hidden", "64",
                         "--moe-inter", "128", "--heads", "4", "--kv-heads", "2", "--head-dim", "16", "--vocab", "128"])
        with pytest.raises(ExpertPlacementError, match="multiples of 64"):
            module.main(["fixture", str(tmp_path / "fx3"), "--hidden", "65", "--experts", "8", "--hot-experts", "4"])


def _toy_heap(module, hot):
    """The toy heap for which the planner picks exactly ``hot`` experts per layer."""
    L, E, H, I = 2, 8, 64, 128
    per_expert = 3 * (I * H // 8 * 4 + 2 * I * H // 64 * 2)
    dense = 2 * (2 * 64 * H + 2 * 32 * H) // 8 * 4 + 2 * (2 * 64 * H + 2 * 32 * H) // 64 * 4 + 2 * E * H * 2 + 128 * H * 2 + (2 * (2 * H + 32) + H) * 4 + 2 * 3 * 2 * E * 4
    return dense + WEIGHT_HEAP_HEADROOM_BYTES + 1000 + hot * per_expert * L


def _load_sequence(out, weight_map):
    """Tensor names in load order: shards by name, header order within."""
    sequence = []
    for shard in sorted(set(weight_map.values())):
        with open(out / shard, "rb") as handle:
            (header_bytes,) = struct.unpack("<Q", handle.read(8))
            header = json.loads(handle.read(header_bytes))
        sequence += [name for name in header if name != "__metadata__"]
    return sequence


class TestFixtureExplicitHotSet:
    def test_explicit_hot_set_with_a_large_heap_keeps_the_reserve_after_the_banks(self, tmp_path):
        """--hot-experts plants a deliberate subset; the plan then names the
        real (large) heap so the KV reserve refuses VRAM to every cold bank."""
        module = _script()
        out = tmp_path / "fx"
        big_heap = 25400705024  # the 23.66 GiB device-local heap of a 64 GB M1 Max
        assert module.main([
            "fixture", str(out), "--layers", "2", "--experts", "8", "--hidden", "64", "--moe-inter", "128",
            "--heads", "4", "--kv-heads", "2", "--head-dim", "16", "--vocab", "128", "--top-k", "2",
            "--hot-experts", "3", "--seed", "1", "--shard-bytes", "20000",
            "--device-local-heap-bytes", str(big_heap), "--activation-reserve-bytes", "1000",
        ]) == 0
        plan = json.loads((out / "plan.json").read_text())
        planted = json.loads((out / "planted_hot_experts.json").read_text())
        assert {layer["layer"]: tuple(layer["vram_experts"]) for layer in plan["layers"]} == {
            k: tuple(v) for k, v in planted.items()
        }
        assert all(len(v) == 3 for v in planted.values())
        tensors = checkpoint_tensors(out)
        experts, modules = switch_modules(tensors)
        per_layer = expert_bytes_per_layer(tensors, modules, experts)
        dense = dense_bytes(tensors, modules)
        hot = sum(3 * per_layer[k] for k in per_layer)
        assert plan["vram_bytes"] == hot
        assert plan["kv_reserve_bytes"] == big_heap - dense - hot - WEIGHT_HEAP_HEADROOM_BYTES
        assert plan["device_local_heap_bytes"] == big_heap
        # The planner alone would have taken every expert for a heap that large.
        again = plan_from_checkpoint(out, load_hotness(out / "expert_stats.json"),
                                     device_local_heap_bytes=big_heap, activation_reserve_bytes=1000)
        assert all(len(layer.vram_experts) == 8 for layer in again.plan.layers)
