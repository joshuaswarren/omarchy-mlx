"""Header, transport, and two-process MLX-LM reference tests for expert sharding."""

import io
import json
import os
import struct
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from omarchy_mlx.expert_sharding import (
    Checkpoint,
    ExpertPeer,
    read_message,
    send_message,
)
from scripts import bench_expert_sharding as bench

ROOT = Path(__file__).resolve().parents[1]


def _config():
    return {
        "model_type": "qwen3_5_moe",
        "text_config": {
            "model_type": "qwen3_5_moe_text",
            "num_hidden_layers": 2,
            "num_experts": 7,
            "num_experts_per_tok": 3,
            "hidden_size": 64,
            "intermediate_size": 128,
            "vocab_size": 128,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 32,
            "moe_intermediate_size": 64,
            "shared_expert_intermediate_size": 64,
            "full_attention_interval": 2,
            "linear_num_value_heads": 2,
            "linear_num_key_heads": 2,
            "linear_key_head_dim": 32,
            "linear_value_head_dim": 32,
        },
    }


def _name(layer, proj):
    return f"language_model.model.layers.{layer}.mlp.switch_mlp.{proj}_proj"


def _tiny_headers(root):
    config = _config()
    config["quantization"] = {"group_size": 32, "bits": 4}
    (root / "config.json").write_text(json.dumps(config))
    header = {}
    data = bytearray()
    for layer in range(2):
        for proj in ("gate", "up", "down"):
            for field, dtype, size in (
                ("weight", "U32", 4),
                ("scales", "BF16", 2),
                ("biases", "BF16", 2),
            ):
                start = len(data)
                for row in range(7):
                    data.extend(bytes([row]) * size)
                header[f"{_name(layer, proj)}.{field}"] = {
                    "data_offsets": [start, len(data)],
                    "dtype": dtype,
                    "shape": [7, 1, 1],
                }
    header["language_model.model.norm.weight"] = {
        "data_offsets": [len(data), len(data) + 4],
        "dtype": "F32",
        "shape": [1],
    }
    data.extend(bytes(4))
    encoded = json.dumps(header).encode()
    path = root / "model.safetensors"
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + data)
    return path, len(data)


def test_unequal_split_reads_exact_disjoint_rows_and_dense_once(tmp_path):
    path, size = _tiny_headers(tmp_path)
    plan = Checkpoint(tmp_path, 2)
    assert sum(plan.sizes) == size
    assert plan.parameters == 2 * 3 * 7 * 8 + 1
    assert plan.working_set(True) == [plan.sizes[0], 3 * 3 * (4 + 2 + 2)]
    with pytest.raises(MemoryError, match="top-k"):
        plan.load_peer(plan.working_set(True)[1] - 1, page_peer=True)
    for rank in (0, 1):
        with pytest.raises(MemoryError, match="weights alone"):
            plan.load(rank, plan.sizes[rank] - 1)
    assert (len(plan.spans[0]), len(plan.spans[1])) == (19, 18)
    for field in ("weight", "scales", "biases"):
        left = plan.spans[0][_name(1, "down") + "." + field]
        right = plan.spans[1][f"banks.1.down_proj.{field}"]
        assert left.offset + left.size == right.offset
        assert (left.shape[0], right.shape[0]) == (2, 5)
        assert set(path.read_bytes()[left.offset : right.offset]) == {0, 1}
        assert set(path.read_bytes()[right.offset : right.offset + right.size]) == set(range(2, 7))
    assert Checkpoint(tmp_path).identity != plan.identity
    for split in (-1, 0, 7):
        with pytest.raises(ValueError, match="non-empty"):
            Checkpoint(tmp_path, split)
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match="extent"):
        Checkpoint(tmp_path)


def test_bad_expert_axis(tmp_path):
    _tiny_headers(tmp_path)
    cfg = json.loads((tmp_path / "config.json").read_text())
    cfg["text_config"]["num_experts"] = 8
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="expert axis"):
        Checkpoint(tmp_path)


def test_protocol_rejects_aliases_mismatched_checkpoint_and_truncation(monkeypatch):
    plan = SimpleNamespace(identity="model")
    monkeypatch.setattr(bench, "_node_id", lambda _: "driver")
    for hello, error in (
        (["other", "peer", "gpu"], "differs"),
        (["model", "driver", "gpu"], "different node"),
    ):
        wire = io.BytesIO()
        send_message(wire, hello)
        wire.seek(0)
        with pytest.raises(ValueError, match=error):
            bench._handshake(plan, wire, io.BytesIO())
    with pytest.raises(EOFError):
        read_message(io.BytesIO(b"[1"))
    with pytest.raises(ValueError, match="count mismatch"):
        ExpertPeer(plan, io.BytesIO(b'{"routes":1}\n'), io.BytesIO()).finish()


def test_local_handshake_requires_distinct_physical_gpus(monkeypatch):
    plan = SimpleNamespace(identity="model")
    monkeypatch.setattr(bench, "_node_id", lambda _: "driver")
    local = {"device": "card", "pci_bus": "bus-a", "placement": "device-local"}
    assert bench._physical_id({"device": "card", "placement": "device-local"}) is None
    assert bench._physical_id({"placement": "unified"}) == "integrated"
    for node, gpu in (
        ("wrong-host", "bus-b"),
        ("driver", "bus-a"),
        ("driver", "bus-b"),
    ):
        wire, reply = io.BytesIO(), io.BytesIO()
        send_message(wire, ["model", node, gpu])
        wire.seek(0)
        if (node, gpu) == ("driver", "bus-b"):
            bench._handshake(plan, wire, reply, local)
            assert reply.getvalue().endswith(b'"load"\n')
        else:
            with pytest.raises(ValueError, match="physical GPUs"):
                bench._handshake(plan, wire, reply, local)
            assert b"load" not in reply.getvalue()


def test_cli_plan_and_simulation_guard(tmp_path):
    _tiny_headers(tmp_path)
    cmd = [sys.executable, "scripts/bench_expert_sharding.py", "--model", str(tmp_path)]
    out = subprocess.check_output([*cmd, "--plan"], cwd=ROOT)
    assert json.loads(out)["weight_bytes"] == Checkpoint(tmp_path).sizes
    paged = json.loads(subprocess.check_output([*cmd, "--plan", "--page-peer"], cwd=ROOT))
    assert paged["working_set_weight_bytes"] == Checkpoint(tmp_path).working_set(True)
    assert paged["expert_bytes"] == [3 * 48, 4 * 48]
    duplicate = subprocess.run(
        [*cmd, "--devices", "0,0", "--plan"], cwd=ROOT, capture_output=True, check=False
    )
    assert duplicate.returncode != 0 and b"different GPUs" in duplicate.stderr
    assert paged["page_peer"] is True
    env = dict(os.environ, MLX_OMARCHY_CAPS_SIM="test")
    proc = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, timeout=30, check=False)
    assert proc.returncode == 3 and b"REFUSING" in proc.stderr


def test_header_planning_does_not_initialize_mlx(tmp_path):
    _tiny_headers(tmp_path)
    code = """
import runpy, sys
sys.argv = ['bench_expert_sharding', '--model', sys.argv[1], '--plan']
runpy.run_module('scripts.bench_expert_sharding', run_name='__main__')
assert 'mlx.core' not in sys.modules
"""
    subprocess.run([sys.executable, "-c", code, str(tmp_path)], cwd=ROOT, check=True, timeout=30)


def test_reopen_must_match_execution_and_reproducer_is_redacted(tmp_path, monkeypatch):
    node = {
        "index": 1,
        "device": "card",
        "placement": "device-local",
        "pci_bus": "bus-a",
        "driver": "version",
        "provenance": "test-wheel",
    }
    probe = dict(node, sum_0_to_7=28, state={"time_ns": 1})
    args = SimpleNamespace(
        devices=None,
        peer="private-host",
        peer_model=Path("/private/model"),
        peer_root=Path("/private/repo"),
        peer_python="private-python",
        page_peer=True,
        budget_gib=10,
        peer_budget_gib=2,
        prompt_ids=[5, 7],
        warmup=1,
        tokens=4,
        timeout=30,
        lock_fd=None,
        device=1,
        worker=False,
        out=tmp_path / "decode.json",
    )
    command = bench._reproducer(args, 3)
    assert "private" not in command
    assert "--split 3" in command and "--prompt-ids 5,7" in command
    args.devices, args.peer_icd = [1, 0], Path("/private/peer-icd")
    command = bench._reproducer(args, 3)
    assert "private" not in command and "--devices 1,0 --peer-icd PEER_ICD" in command
    payload = json.dumps({"devices": [node], "split": 3}).encode()
    monkeypatch.setattr(bench.mlx_provenance, "harness_commit", lambda: "test-commit")
    monkeypatch.setattr(subprocess, "run", lambda *_a, **_k: SimpleNamespace(stdout=payload))
    with (tmp_path / "lock").open("a") as lock:
        for change in (
            {"pci_bus": "bus-b"},
            {"sum_0_to_7": 0},
            {"provenance": "other"},
        ):
            monkeypatch.setattr(
                bench, "_reopen", lambda _index, change=change: dict(probe, **change)
            )
            with pytest.raises(RuntimeError, match="device reopen"):
                bench._supervise(args, lock)
            assert not args.out.exists()


def test_device_counters_report_missing_and_observed_values(monkeypatch, tmp_path):
    real_path = Path
    monkeypatch.setattr(bench, "Path", lambda path: tmp_path / path.lstrip("/"))
    device = {"pci_bus": "bus-a"}
    missing = bench._sample(device)
    assert "vram_used_bytes" not in missing and missing["max_sensor_millicelsius"] is None
    root = real_path(tmp_path) / "sys/bus/pci/devices/bus-a"
    sensors = root / "hwmon/hwmon0"
    sensors.mkdir(parents=True)
    (sensors / "temp1_input").write_text("53000")
    (sensors / "temp2_input").write_text("57500")
    (root / "mem_info_vram_used").write_text("1234567")
    (root / "vbios_version").write_text("test-firmware")
    state = bench._sample(device)
    assert state["vram_used_bytes"] == 1234567 and state["max_sensor_millicelsius"] == 57500
    assert len(bench._firmware_digest(device)) == 64


def test_cpu_cannot_issue_a_benchmark_receipt():
    mx = pytest.importorskip("mlx.core")
    if mx.default_device() == mx.cpu:
        with pytest.raises(RuntimeError, match="requires a GPU"):
            bench._device()


@pytest.mark.skipif(not hasattr(os, "memfd_create"), reason="Linux card upload")
def test_discrete_upload_rejects_unverified_placement():
    mx = pytest.importorskip("mlx.core")
    if mx.default_device() != mx.cpu:
        pytest.skip("negative control needs upstream CPU")
    from omarchy_mlx.expert_sharding import vram_array

    with pytest.raises(RuntimeError, match="device-local expert allocation"):
        vram_array(bytes(16), "U32", (1, 2, 2))


def test_budget_checks_capacity_and_user_limit(monkeypatch):
    monkeypatch.setattr(Path, "is_file", lambda _: False)
    monkeypatch.setattr(Path, "exists", lambda _: False)
    args = SimpleNamespace(budget_gib=8)
    device = {"placement": "device-local", "memory_bytes": 10 << 30}
    assert bench._weight_budget(args, device) == 6 << 30
    device["memory_bytes"] = 20 << 30
    assert bench._weight_budget(args, device) == 8 << 30


def test_bad_peer_requests_and_truncated_activation():
    pytest.importorskip("mlx.core")
    from omarchy_mlx.expert_sharding import serve_banks

    plan = SimpleNamespace(layers=1, experts=5, split=3, top_k=2, width=8)
    for header in ([1, [0], "BF16"], [0, [2], "BF16"], [0, [0], "U32"], [0, [], "F32"]):
        reader = io.BytesIO()
        send_message(reader, header)
        reader.seek(0)
        with pytest.raises(ValueError):
            serve_banks(plan, [], reader, io.BytesIO())
    with pytest.raises(EOFError, match="truncated"):
        serve_banks(plan, [], io.BytesIO(b'[0,[1],"BF16"]\nabc'), io.BytesIO())


def test_timing_excludes_warmup_and_rejects_idle_peer(monkeypatch):
    mx = pytest.importorskip("mlx.core")
    boundaries = []
    peer = SimpleNamespace(
        routes=[0, 0],
        plan=SimpleNamespace(layers=1, moe_layers=[0], top_k=2),
        begin_decode=lambda: boundaries.append(sum(peer.routes)),
    )

    class Toy:
        def make_cache(self):
            return []

        def __call__(self, ids, cache):
            cache.append(ids.item())
            # Only the first timed decode exercises the peer, not the second.
            remote = int(len(cache) <= 5)
            peer.routes[0] += 2 - remote
            peer.routes[1] += remote
            return mx.array([[[0.0, 1.0]]])

    ticks = iter([0, 500, 800, 1200] * 2)
    monkeypatch.setattr(bench, "time", SimpleNamespace(perf_counter_ns=lambda: next(ticks)))
    result = bench.decode(
        Toy(), peer, [0, 1], warmup=2, tokens=2, dispatch_count=lambda: sum(peer.routes)
    )
    assert boundaries == [8]
    assert result["driver_dispatches"] == 4
    assert result["prefill_first_token_ns"] == 500
    assert result["decode_ns"] == 400
    assert result["decode_tok_s"] == 2 * 1e9 / 400
    assert result["decode_routes"] == [3, 1]
    with pytest.raises(RuntimeError, match="both expert shards"):
        bench.decode(Toy(), peer, [0, 1], warmup=3, tokens=2)


def _fixture(mx, root, bits):
    from mlx import nn
    from mlx.utils import tree_flatten
    from mlx_lm.models.qwen3_5_moe import Model, ModelArgs

    mx.random.seed(25)
    config = _config()
    reference = Model(ModelArgs.from_dict(config))
    if bits:
        reference.set_dtype(mx.bfloat16)
        q = {"group_size": 32, "bits": bits, "mode": "affine"}
        override = _name(1, "gate")
        special = {"group_size": 32, "bits": 8, "mode": "affine"}
        nn.quantize(
            reference,
            **q,
            class_predicate=lambda k, m: special if k == override else hasattr(m, "to_quantized"),
        )
        config["quantization"] = {**q, override: special}
    reference.eval()
    (root / "config.json").write_text(json.dumps(config))
    weights = tree_flatten(reference.parameters())
    index = {}
    for i in range(2):
        shard = f"part-{i}.safetensors"
        part = dict(weights[i::2])
        mx.save_safetensors(str(root / shard), part)
        index.update(dict.fromkeys(part, shard))
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
    return reference


# The subprocess uses the same loader and wire loop as the SSH worker. No GPU
# provenance bypass in the benchmark command, and no CPU rates reported here.
_WORKER = """
import signal, sys
from pathlib import Path
from omarchy_mlx.expert_sharding import Checkpoint, serve_banks
signal.alarm(60)
plan = Checkpoint(Path(sys.argv[1]), int(sys.argv[3]) if len(sys.argv) > 3 else None)
paged = sys.argv[2] == "True"
banks, _ = plan.load_peer(plan.working_set(paged)[1], paged)
serve_banks(plan, banks, sys.stdin.buffer, sys.stdout.buffer)
"""


def test_paging_hash_and_selected_bytes(tmp_path):
    mx = pytest.importorskip("mlx.core")
    pytest.importorskip("mlx_lm")
    _fixture(mx, tmp_path, 2)
    plan = Checkpoint(tmp_path)
    resident, digest = plan.load_peer(plan.sizes[1])
    paged, paged_digest = plan.load_peer(plan.working_set(True)[1], page_peer=True)
    assert digest == paged_digest
    x = mx.random.normal((1, 1, 64)).astype(mx.bfloat16)
    for layer, picks in enumerate(([3], [2, 0])):
        a = resident[layer](x, mx.array([[picks]], dtype=mx.uint32))
        b = paged.run(layer, x, picks)
        np.testing.assert_allclose(a.tolist(), b.tolist(), rtol=1e-5, atol=1e-6)
    assert paged.read_bytes == plan.peer_row_bytes[0] + 2 * plan.peer_row_bytes[1]
    assert paged.read_bytes < plan.sizes[1]


@pytest.mark.parametrize("paged", [False, True])
@pytest.mark.parametrize("bits", [None, 2, 4])
def test_two_process_routing_and_cached_decode_match_unsharded(tmp_path, bits, paged):
    mx = pytest.importorskip("mlx.core")
    pytest.importorskip("mlx_lm")
    from scripts import mlx_provenance

    if mx.default_device() == mx.cpu:
        print(mlx_provenance.provenance_line(mlx_provenance.native_provenance(upstream_cpu=True)))
    else:
        mlx_provenance.prepare_probe(mx)
    reference = _fixture(mx, tmp_path, bits)
    plan = Checkpoint(tmp_path)
    model, _ = plan.load(0, plan.sizes[0])
    residency = bench._residency(plan, 0, [layer.mlp.switch_mlp for layer in model.layers])
    assert residency["resident_expert_bytes"] == plan.expert_bytes[0]
    assert residency["expert_range"] == [0, 3]
    assert model.layers[0].mlp.gate.weight.shape[0] == 7
    assert model.layers[0].mlp.switch_mlp.up_proj.weight.shape[0] == 3
    with subprocess.Popen(
        [sys.executable, "-c", _WORKER, str(tmp_path), str(paged)],
        cwd=ROOT,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as worker:
        try:
            peer = ExpertPeer(plan, worker.stdout, worker.stdin)
            peer.install(model)
            x = mx.random.normal((1, 1, 64)).astype(mx.bfloat16 if bits else mx.float32)
            for picks in ([0, 2, 1], [3, 6, 4], [6, 0, 3], [1, 4, 2]):
                indices = mx.array([[picks]], dtype=mx.uint32)
                expected = reference.layers[1].mlp.switch_mlp(x, indices)
                actual = model.layers[1].mlp.switch_mlp(x, indices)
                np.testing.assert_allclose(actual.tolist(), expected.tolist(), rtol=1e-5, atol=1e-6)
            assert peer.routes == [6, 6]
            ref_cache, cache = reference.make_cache(), model.make_cache()
            token = 42
            for _ in range(6):
                ids = mx.array([[token]])
                expected = reference(ids, cache=ref_cache)
                actual = model(ids, cache=cache)
                np.testing.assert_allclose(actual.tolist(), expected.tolist(), rtol=1e-5, atol=1e-6)
                token = mx.argmax(expected[0, -1]).item()
                assert mx.argmax(actual[0, -1]).item() == token
            result = bench.decode(model, peer, [1, 42], warmup=1, tokens=4)
            assert sum(result["decode_routes"]) == 4 * 2 * 3
            assert len(result["decode_ids"]) == 4
            summary = peer.finish()
            assert summary["routes"] > 0
            assert (summary["routed_read_bytes"] > 0) == paged
            if paged:
                assert summary["peak_paged_rows"] == 3
                assert summary["peak_paged_expert_bytes"] == plan.working_set(True)[1]
                assert len(summary["routed_sha256"]) == 64
            assert worker.wait(timeout=10) == 0
        finally:
            if worker.poll() is None:
                worker.kill()


def _mistral_config():
    return {
        "model_type": "mistral_large5",
        "text_config": {
            "model_type": "mistral_large5",
            "vocab_size": 64,
            "hidden_size": 32,
            "num_attention_heads": 4,
            "num_key_value_heads": 1,
            "head_dim": 16,
            "v_head_dim": 16,
            "intermediate_size": 32,
            "rms_norm_eps": 1e-5,
            "hybrid_layer_pattern": "ME*EM-",
            "activation_tanh_clamp_scale": 16.0,
            "num_residual_streams": 2,
            "wide_residual_max_forget": 0.1,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 2,
            "linear_key_head_dim": 8,
            "linear_value_head_dim": 8,
            "linear_conv_kernel_dim": 4,
            "linear_num_householder": 2,
            "linear_decay_lower_bound": -20.0,
            "n_routed_experts": 6,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 16,
            "moe_latent_size": 8,
            "n_shared_experts": 1,
            "routed_scaling_factor": 2.0,
            "use_load_balancing_bias": True,
            "router_bias_space": "logit",
            "scoring_func": "sigmoid",
            "norm_topk_prob": True,
            "index_topk": 4,
            "index_n_heads": 2,
            "index_head_dim": 8,
            "indexer_norm_eps": 1e-6,
            "unemb_logits_in_fp32": True,
            "tie_word_embeddings": False,
        },
    }


def test_mistral_header_plan_splits_at_latent_width(tmp_path, monkeypatch):
    mx = pytest.importorskip("mlx.core")
    models = pytest.importorskip("mlx_lm.models")
    from mlx.utils import tree_flatten

    vendor = ROOT / "scripts/vendor/mlx_lm_mistral_large5/models"
    monkeypatch.setattr(models, "__path__", [*models.__path__, str(vendor)])
    from mlx_lm.models.mistral_large5 import Model, ModelArgs

    mx.random.seed(25)
    config = _mistral_config()
    reference = Model(ModelArgs.from_dict(config))
    reference.eval()
    weights = dict(tree_flatten(reference.parameters()))
    (tmp_path / "config.json").write_text(json.dumps(config))
    mx.save_safetensors(str(tmp_path / "model.safetensors"), weights)
    plan = Checkpoint(tmp_path, 2)
    assert plan.width == 8
    assert plan.experts == 6 and plan.top_k == 2
    assert plan.moe_layers == [0, 1]
    assert plan.expert_bytes == [sum(plan.peer_row_bytes) * 2, sum(plan.peer_row_bytes) * 4]
    resident, _ = plan.load_peer(plan.sizes[1])
    x = mx.random.normal((1, 1, 8)).astype(mx.bfloat16)
    for layer, picks in ((0, [3]), (1, [1, 3])):
        a = resident[layer](x, mx.array([[picks]], dtype=mx.uint32))
        global_ids = [p + 2 for p in picks]
        b = reference.layers[layer].mlp.switch_mlp(
            x, mx.array([[global_ids]], dtype=mx.uint32)
        )
        np.testing.assert_allclose(a.tolist(), b.tolist(), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("paged", [False, True])
def test_mistral_large5_two_process_split_matches_unsharded(tmp_path, paged, monkeypatch):
    mx = pytest.importorskip("mlx.core")
    models = pytest.importorskip("mlx_lm.models")
    from mlx.utils import tree_flatten

    vendor = ROOT / "scripts/vendor/mlx_lm_mistral_large5/models"
    monkeypatch.setattr(models, "__path__", [*models.__path__, str(vendor)])
    from mlx_lm.models.mistral_large5 import Model, ModelArgs

    mx.random.seed(25)
    config = _mistral_config()
    reference = Model(ModelArgs.from_dict(config))
    reference.eval()
    (tmp_path / "config.json").write_text(json.dumps(config))
    weights = dict(tree_flatten(reference.parameters()))
    mx.save_safetensors(str(tmp_path / "model.safetensors"), weights)
    plan = Checkpoint(tmp_path, 2)
    model, _ = plan.load(0, plan.sizes[0])
    residency = bench._residency(
        plan,
        0,
        [
            layer.mlp.switch_mlp
            for layer in model.layers
            if hasattr(layer.mlp, "switch_mlp")
        ],
    )
    assert residency["resident_expert_bytes"] == plan.expert_bytes[0]
    assert model.layers[0].mlp.gate.weight.shape[0] == 6
    assert model.layers[0].mlp.router_biases.shape[0] == 6
    assert model.layers[0].mlp.switch_mlp.w1.weight.shape[0] == 2
    assert model.layers[2].mlp.w1.weight.shape[0] == reference.layers[2].mlp.w1.weight.shape[0]
    with subprocess.Popen(
        [sys.executable, "-c", _WORKER, str(tmp_path), str(paged), "2"],
        cwd=ROOT,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as worker:
        try:
            peer = ExpertPeer(plan, worker.stdout, worker.stdin)
            peer.install(model)
            x = mx.random.normal((1, 1, 8)).astype(mx.float32)
            for picks in ([0, 5], [2, 4], [5, 1], [3, 0]):
                indices = mx.array([[picks]], dtype=mx.uint32)
                expected = reference.layers[1].mlp.switch_mlp(x, indices)
                actual = model.layers[1].mlp.switch_mlp(x, indices)
                np.testing.assert_allclose(
                    actual.tolist(), expected.tolist(), rtol=1e-5, atol=1e-6
                )
            ref_cache, cache = reference.make_cache(), model.make_cache()
            token = 7
            for _ in range(6):
                ids = mx.array([[token]])
                expected = reference(ids, cache=ref_cache)
                actual = model(ids, cache=cache)
                np.testing.assert_allclose(
                    actual.tolist(), expected.tolist(), rtol=1e-5, atol=1e-6
                )
                token = mx.argmax(expected[0, -1]).item()
                assert mx.argmax(actual[0, -1]).item() == token
            result = bench.decode(model, peer, [1, 7], warmup=1, tokens=4)
            assert sum(result["decode_routes"]) == 4 * len(plan.moe_layers) * plan.top_k
            assert len(result["decode_ids"]) == 4
            summary = peer.finish()
            assert summary["routes"] > 0
            assert (summary["routed_read_bytes"] > 0) == paged
            if paged:
                assert summary["peak_paged_rows"] == 2
            assert worker.wait(timeout=10) == 0
        finally:
            if worker.poll() is None:
                worker.kill()


def test_qwen4_file_backed_ple_and_experts_match_unsharded(tmp_path, monkeypatch):
    mx = pytest.importorskip("mlx.core")
    models = pytest.importorskip("mlx_lm.models")
    from mlx.utils import tree_flatten

    from scripts import mlx_provenance

    vendor = ROOT / "scripts/vendor/mlx_lm_qwen4_exp/models"
    monkeypatch.setattr(models, "__path__", [*models.__path__, str(vendor)])
    from mlx_lm.models.qwen4_exp import Model, ModelArgs
    from mlx_lm.models.qwen4_exp.checkpoint import _FOLD_ONE

    if mx.default_device() == mx.cpu:
        print(mlx_provenance.provenance_line(mlx_provenance.native_provenance(upstream_cpu=True)))
    else:
        mlx_provenance.prepare_probe(mx)
    mx.random.seed(25)
    config = _config()
    config["model_type"] = "qwen4_exp"
    text = config["text_config"]
    text.update(
        model_type="qwen4_exp_text",
        rms_norm_eps=1e-5,
        eos_token_id=1,
        rope_parameters={"rope_theta": 10000.0},
        linear_conv_kernel_dim=4,
        hc_count=2,
        hc_lowrank=4,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=32,
        indexer_budget=64,
        indexer_compress_ratio=2,
        ngram_size=3,
        heads_per_ngram=2,
        ngram_vocab_size_base=64,
        ple_embed_dim=128,
        ple_layer_ids=[1],
    )
    reference = Model(ModelArgs.from_dict(config))
    reference.eval()
    weights = {"language_model." + k: v for k, v in tree_flatten(reference.parameters())}
    prefix = "language_model.model.layers.0.ple.ple_embedding.ngram_embedding."
    heads = reference.layers[0].ple.ple_embedding.ngram_embedding
    # File shards cut through the middle of vocabulary heads. Use the same
    # packed row shape and different default/override groups as the oQ5 export.
    rows = mx.concatenate([weights.pop(f"{prefix}{i}.weight") for i in range(len(heads))])
    rows = mx.pad(rows, [(0, -rows.shape[0] % 3), (0, 0)])
    q = {"group_size": 64, "bits": 4, "mode": "affine"}
    cfg = {"group_size": 32, "bits": 5, "mode": "affine"}
    tables = []
    for i, chunk in enumerate(mx.split(rows, 3)):
        key = prefix + f"shards.{i}"
        q[key] = cfg
        packed = mx.quantize(chunk, **cfg)
        tables.append(mx.dequantize(*packed, **cfg))
        for name, value in zip(("weight", "scales", "biases"), packed):
            weights[key + "." + name] = value
    joined = mx.concatenate(tables)
    start = 0
    for h in heads:
        end = start + h.weight.shape[0]
        h.weight = joined[start:end]
        start = end
    for key, value in weights.items():
        if key.endswith(_FOLD_ONE):
            weights[key] = value - 1.0
    weights[prefix + "weight_scale"] = mx.ones((1,))
    weights["mtp.layers.0.mlp.switch_mlp.gate_proj.weight"] = mx.ones((1,))
    config["quantization"] = q
    (tmp_path / "config.json").write_text(json.dumps(config))
    mx.save_safetensors(str(tmp_path / "model.safetensors"), weights)
    plan = Checkpoint(tmp_path)
    assert plan.ngram_bytes > 0 and all(".shards." not in k for k in plan.spans[0])
    model, _ = plan.load(0, plan.sizes[0])
    before = plan.ngram_digest.hexdigest()
    for i, h in enumerate(model.layers[0].ple.ple_embedding.ngram_embedding):
        for row in (0, heads[i].weight.shape[0] - 1):
            ids = mx.array([[row]])
            np.testing.assert_array_equal(h(ids).tolist(), heads[i](ids).tolist())
    assert before != plan.ngram_digest.hexdigest()
    banks, digest = plan.load_peer(plan.working_set(True)[1], True, hash_all=False)
    assert digest is None and banks.read_bytes == 0
    peer = ExpertPeer(plan, None, None)
    peer.dispatch = banks.run
    peer.install(model)
    ref_cache, cache = reference.make_cache(), model.make_cache()
    for token in (1, 42, 13):
        ids = mx.array([[token]])
        expected = reference(ids, cache=ref_cache)
        actual = model(ids, cache=cache)
        np.testing.assert_allclose(actual.tolist(), expected.tolist(), rtol=1e-5, atol=1e-6)
        assert mx.argmax(actual).item() == mx.argmax(expected).item()
    assert min(peer.routes) > 0
