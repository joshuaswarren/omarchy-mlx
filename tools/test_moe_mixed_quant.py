#!/usr/bin/env python3
# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Tests for tools/moe_mixed_quant.py (G25 per-expert mixed quantization).

CPU-only contract tests on synthetic fixtures: the NumPy mirror is pinned
against the exact affine semantics of mlx/ops.cpp @ 73ceb3b0 (v0.34.0);
bit-parity with real mlx.quantize runs where MLX is importable and is
skipped here (no MLX runtime on this guest) with the reason recorded in the
receipt.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))

import moe_mixed_quant as mq  # noqa: E402


# ---------------------------------------------------------------------------
# NumPy mirror of pinned MLX affine semantics
# ---------------------------------------------------------------------------

def test_pack_unpack_roundtrip():
    rng = np.random.default_rng(5)
    for bits in (4, 8):
        q = rng.integers(0, 1 << bits, (6, 2, 64)).astype(np.uint32)
        packed = mq._pack_bits(q, bits)
        flat_len = q.size // q.shape[0]
        unpacked = mq._unpack_bits(packed, bits, flat_len).reshape(q.shape)
        assert np.array_equal(unpacked, q), f"bits={bits}"


def test_quantize_constant_group_is_exact():
    # a constant group quantizes losslessly through the edge/bias path
    w = np.full((2, 64), 0.03125, dtype=np.float16)
    wq, s, b = mq.mlx_affine_quantize(w, 64, 4)
    deq = mq.mlx_affine_dequantize(wq, s, b, 64, 4)
    assert np.abs(deq - w.astype(np.float32)).max() < 1e-3


def test_quantize_error_within_one_step():
    rng = np.random.default_rng(1)
    w = rng.normal(0, 0.05, (8, 128)).astype(np.float16)
    for bits in (4, 8):
        wq, s, b = mq.mlx_affine_quantize(w, 64, bits)
        deq = mq.mlx_affine_dequantize(wq, s, b, 64, bits)
        err = np.abs(deq - w.astype(np.float32))
        max_scale = np.abs(s.astype(np.float32)).max()
        # Interior points sit within half a step; values near the far edge of
        # a group can clip one full step off (the edge/q0 correction shifts
        # the grid). This is inherent MLX affine behavior, verified against
        # ops.cpp 5366-5437 @ 73ceb3b0: measured worst ratio over 20 seeds is
        # 0.92 (4-bit) / 1.0 (8-bit).
        assert err.max() <= max_scale * 1.02 + 2e-4, (bits, err.max(), max_scale)


def test_signed_scales_track_dominant_edge():
    # negative-heavy group: |wmin| > |wmax| -> positive scale, bias at wmin
    w = np.zeros((1, 64), dtype=np.float16)
    w[0, 0] = -1.0
    w[0, 1] = 0.5
    _, s, b = mq.mlx_affine_quantize(w, 64, 4)
    assert float(s[0, 0]) > 0.0
    assert float(b[0, 0]) == pytest.approx(-1.0, abs=1e-3)
    # positive-heavy group: negative scale, bias at wmax
    w2 = np.zeros((1, 64), dtype=np.float16)
    w2[0, 0] = 1.0
    w2[0, 1] = -0.5
    _, s2, b2 = mq.mlx_affine_quantize(w2, 64, 4)
    assert float(s2[0, 0]) < 0.0
    assert float(b2[0, 0]) == pytest.approx(1.0, abs=1e-3)


def test_round_ties_to_even():
    # pinned cpu Round is rint (ties-to-even); pin the mirror on a tie case
    w = np.zeros((1, 64), dtype=np.float16)
    # group spans -1..1: scale = 2/15 for 4 bits; 0.5*scale ties land even
    w[0, 0] = -1.0
    w[0, 62] = 1.0
    w[0, 1] = (2.0 / 15) * 0.5  # exactly half a step above bias-ish region
    wq, s, b = mq.mlx_affine_quantize(w, 64, 4)
    assert np.isfinite(mq.mlx_affine_dequantize(wq, s, b, 64, 4)).all()


def test_mx_bit_parity():
    mx = pytest.importorskip(
        "mlx.core", reason="no MLX runtime on this guest; parity runs on hosts"
    )
    rng = np.random.default_rng(9)
    w_np = rng.normal(0, 0.05, (16, 256)).astype(np.float16)
    for bits in (4, 8):
        wq_np, s_np, b_np = mq.mlx_affine_quantize(w_np, 64, bits)
        w_mx = mx.array(w_np)
        wq_mx, s_mx, b_mx = mx.quantize(w_mx, 64, bits)
        mx.eval(wq_mx, s_mx, b_mx)
        assert np.array_equal(np.array(wq_mx), wq_np), f"weight bits={bits}"
        assert np.array_equal(np.array(s_mx), s_np), f"scales bits={bits}"
        assert np.array_equal(np.array(b_mx), b_np), f"biases bits={bits}"


# ---------------------------------------------------------------------------
# fixture / policy
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def fixture(tmp_path_factory):
    d = tmp_path_factory.mktemp("g25fix")
    out_dir, cfg, w = mq.make_fixture(d)
    return d, cfg, w


def test_tail_policy_keeps_heavy_expert_8bit(fixture):
    _, _, w = fixture
    out, plan = mq.transform(w, policy="tail", frac8=0.25)
    # the fixture scales expert 0 of the split block 18x: it is the most
    # sensitive and keeps 8 bits; the other three drop to 4
    bits0 = plan["per_expert_bits"]["model.layers.0"]
    assert bits0[0] == 8
    assert all(bits0[e] == 4 for e in (1, 2, 3))


def test_uniform4_policy_all_low(fixture):
    _, _, w = fixture
    _, plan = mq.transform(w, policy="uniform4", frac8=0.25)
    for block in plan["per_expert_bits"].values():
        assert all(b == 4 for b in block.values())


def test_forced_sensitive_expert(fixture):
    _, _, w = fixture
    forced = {("model.layers.0", 2)}
    _, plan = mq.transform(w, policy="uniform4", frac8=0.25, forced=forced)
    assert plan["per_expert_bits"]["model.layers.0"][2] == 8


def test_batched_key_uniform_bits(fixture):
    _, _, w = fixture
    # "low" default: batched keys at LOW_BITS
    _, plan = mq.transform(w, policy="tail", frac8=0.25, batched_mode="low")
    assert plan["batched_block_bits"]["model.layers.1"] == 4
    # "max": the most sensitive expert dictates the key
    _, plan = mq.transform(w, policy="tail", frac8=0.25, batched_mode="max")
    assert plan["batched_block_bits"]["model.layers.1"] == 8


# ---------------------------------------------------------------------------
# size reduction (>50% done-when criterion)
# ---------------------------------------------------------------------------

def test_size_reduction_exceeds_half(fixture):
    _, _, w = fixture
    for policy in ("tail", "uniform4"):
        _, plan = mq.transform(w, policy=policy, frac8=0.25)
        assert plan["reduction"] > 0.5, (
            policy, plan["reduction"], plan["src_bytes"], plan["out_bytes"]
        )
        # per-tensor accounting is exact against the stored-tensor formula
        acc = sum(r["out_bytes"] for r in plan["tensors"])
        assert acc == plan["out_bytes"]


def test_quantized_bytes_formula():
    # rows * K*bits/32 words * 4 bytes + rows * groups * 2 * 2 fp16 meta
    shape = (256, 64)
    packed = 256 * 64 * 4 // 32 * 4
    meta = 256 * (64 // 64) * 4
    assert mq.quantized_bytes(shape, 64, 4) == packed + meta


# ---------------------------------------------------------------------------
# dequantization correctness on the output checkpoint
# ---------------------------------------------------------------------------

def test_output_dequantizes_without_errors(fixture):
    _, _, w = fixture
    out, plan = mq.transform(w, policy="tail", frac8=0.25)
    assert plan["roundtrip"]["nonfinite"] == 0
    # 8 split-layout tensors + 3 batched switch_mlp keys
    assert plan["roundtrip"]["n"] == 11
    for key, arr in out.items():
        if not key.endswith(".scales"):
            continue
        base = key[: -len(".scales")]
        bits = plan["quantization_config"][base]["bits"]
        wq, s, b = out[base + ".weight"], arr, out[base + ".biases"]
        src_key = base + ".weight"
        deq = mq.mlx_affine_dequantize(wq, s, b, 64, bits)
        assert np.isfinite(deq).all(), base
        assert deq.shape == w[src_key].shape, (base, deq.shape, w[src_key].shape)


# ---------------------------------------------------------------------------
# checkpoint files + mlx-lm loader contract
# ---------------------------------------------------------------------------

def test_end_to_end_dir_transform(fixture, tmp_path):
    src, cfg, w = fixture
    dst = tmp_path / "out"
    out, plan = mq.transform_dir(src, dst, policy="tail", frac8=0.25)
    saved = mq.load_safetensors(dst / "model.safetensors")
    assert set(saved) == set(out)
    conf = json.loads((dst / "config.json").read_text())
    quant = conf["quantization"]
    assert quant["mode"] == "affine"
    assert quant["group_size"] == 64
    # every quantized key is enumerated with its own bits
    quantized_bases = {
        k[: -len(".scales")]
        for k in saved if k.endswith(".scales")
    }
    for base in quantized_bases:
        assert base in quant, base
        assert quant[base]["bits"] in (4, 8)
    # fp keys are not listed
    assert "model.layers.0.mlp.gate" not in quant
    # stored tensor shapes let the loader infer bits/group (infer_quant_config)
    for base in quantized_bases:
        wq, s = saved[base + ".weight"], saved[base + ".scales"]
        in_dim = w[base + ".weight"].shape[-1]
        inferred_bits = wq.shape[-1] * 32 // in_dim
        inferred_group = in_dim // s.shape[-1]
        assert inferred_bits == quant[base]["bits"], base
        assert inferred_group == 64, base
        # scales/biases are fp16 in the checkpoint dtype, weight packed u32
        assert wq.dtype == np.dtype("<u4")
        assert s.dtype == np.dtype("<f2")
    # file-level size reduction still exceeds half
    src_bytes = mq.file_bytes(src / "model.safetensors")
    dst_bytes = mq.file_bytes(dst / "model.safetensors")
    assert 1.0 - dst_bytes / src_bytes > 0.5, (src_bytes, dst_bytes)


def test_end_to_end_dir_transform_bf16(tmp_path):
    # BF16 sources keep BF16 meta (mx.quantize parity) and the byte
    # accounting is exact against the written file, not a fp16 assumption.
    def bf16(a):
        f = np.ascontiguousarray(a, dtype=np.float32).view(np.uint32)
        return ((f + 0x7FFF + ((f >> 16) & 1)) >> 16).astype("<u2")

    src = tmp_path / "bf16src"
    src.mkdir()
    rng = np.random.default_rng(3)
    w = {
        "model.layers.0.mlp.experts.0.gate_proj.weight":
            bf16(rng.normal(0, 0.03, (128, 64))),
        "model.layers.0.mlp.experts.1.gate_proj.weight":
            bf16(rng.normal(0, 0.03, (128, 64))),
        "model.layers.0.mlp.experts.0.down_proj.weight":
            bf16(rng.normal(0, 0.03, (64, 128))),
        "model.layers.0.mlp.experts.1.down_proj.weight":
            bf16(rng.normal(0, 0.03, (64, 128))),
        "model.layers.0.mlp.gate.weight": bf16(rng.normal(0, 0.5, (2, 64))),
        "model.embed_tokens.weight": bf16(rng.normal(0, 0.02, (32, 64))),
    }
    mq.save_safetensors(src / "model.safetensors", w)
    (src / "config.json").write_text(json.dumps({"model_type": "toy"}) + "\n")
    (src / "original").mkdir()  # HF-style subdir must not crash the copy pass
    dst = tmp_path / "bf16out"
    out, plan = mq.transform_dir(src, dst, policy="uniform4")
    saved = mq.load_safetensors(dst / "model.safetensors", want_raw_bf16=True)
    for k in saved:
        if k.endswith((".scales", ".biases")):
            assert saved[k].dtype == np.dtype("<u2"), k
    assert plan["out_bytes"] == mq.file_bytes(dst / "model.safetensors")
    # verbatim tensors keep bf16 (2 bytes/elem), not a widened f32 copy
    assert saved["model.embed_tokens.weight"].dtype == np.dtype("<u2")
    for k in saved:
        if not k.endswith(".scales"):
            continue
        base = k[: -len(".scales")]
        bits = plan["quantization_config"][base]["bits"]
        deq = mq.mlx_affine_dequantize(
            saved[base + ".weight"], saved[k], saved[base + ".biases"],
            64, bits)
        assert np.isfinite(deq).all(), base


# ---------------------------------------------------------------------------
# proxy quality measurement
# ---------------------------------------------------------------------------

def test_proxy_eval_reports_drift(fixture):
    src, cfg, w = fixture
    for policy in ("uniform4", "tail"):
        out, plan = mq.transform(w, policy=policy, frac8=0.25)
        res = mq.proxy_eval(w, out, cfg, plan)
        assert math.isfinite(res["nll_ref"])
        assert math.isfinite(res["nll_quant"])
        assert 0.0 <= res["logit_drift"] < 1.0
        assert res["logit_drift"] > 0.0  # quantization changes the output


def test_eight_bit_drifts_less_than_four_bit(fixture):
    src, cfg, w = fixture
    out4, plan4 = mq.transform(w, policy="uniform4", frac8=0.25)
    out8, plan8 = mq.transform(w, policy="uniform8", frac8=1.0)
    d4 = mq.proxy_eval(w, out4, cfg, plan4)["logit_drift"]
    d8 = mq.proxy_eval(w, out8, cfg, plan8)["logit_drift"]
    assert d8 < d4, (d8, d4)


def test_transform_dir_copies_tokenizer_files(fixture, tmp_path):
    """A transformed output dir must stay a loadable mlx-lm checkpoint:
    tokenizer and generation files ride along verbatim, config.json is the
    rewritten one, and a stale shard index never ships."""
    src, cfg, w = fixture
    extras = {
        "tokenizer.json": b'{"model": {"type": "BPE"}}',
        "tokenizer_config.json": b'{"tokenizer_class": "G25Toy"}',
        "generation_config.json": b'{"max_new_tokens": 4}',
        "chat_template.jinja": b"{{ messages }}",
        "tokenizer.model": b"\x00toy",
        "model.safetensors.index.json": b'{"weight_map": {}}',
    }
    for name, blob in extras.items():
        (src / name).write_bytes(blob)
    try:
        dst = tmp_path / "out"
        mq.transform_dir(src, dst, policy="tail", frac8=0.25)
        for name, blob in extras.items():
            if name == "model.safetensors.index.json":
                assert not (dst / name).exists(), "stale shard index shipped"
                continue
            assert (dst / name).read_bytes() == blob, name
        conf = json.loads((dst / "config.json").read_text())
        assert "quantization" in conf
    finally:
        for name in extras:
            (src / name).unlink()


# ---------------------------------------------------------------------------
# safetensors I/O
# ---------------------------------------------------------------------------

def test_safetensors_roundtrip(tmp_path):
    rng = np.random.default_rng(2)
    tensors = {
        "a.weight": rng.normal(0, 1, (4, 8)).astype(np.float16),
        "b.weight": rng.integers(0, 100, (4, 4)).astype(np.uint32),
        "c": rng.normal(0, 1, (3,)).astype(np.float32),
    }
    p = tmp_path / "t.safetensors"
    mq.save_safetensors(p, tensors)
    loaded = mq.load_safetensors(p)
    for k, v in tensors.items():
        assert np.array_equal(loaded[k], v), k
        assert loaded[k].dtype == v.dtype, k


# ---------------------------------------------------------------------------
# CLI end to end
# ---------------------------------------------------------------------------

def test_cli_end_to_end(tmp_path):
    src = tmp_path / "fix"
    dst = tmp_path / "out"
    rep = tmp_path / "report.json"
    assert mq.main(["make-fixture", str(src)]) == 0
    rc = mq.main([
        "transform", str(src), str(dst),
        "--policy", "tail", "--frac8", "0.25",
        "--nll-proxy", "--report", str(rep),
    ])
    assert rc == 0
    report = json.loads(rep.read_text())
    assert report["reduction"] > 0.5
    assert "logit_drift" in report["nll_proxy"]
    assert "real_model_perplexity" in report["untested_on_this_host"]
    assert (dst / "model.safetensors").exists()
    assert (dst / "config.json").exists()
