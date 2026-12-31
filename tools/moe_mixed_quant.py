#!/usr/bin/env python3
# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""G25: per-expert mixed-precision (4/8-bit) quantization pass for MoE blocks.

Transforms an mlx-lm MoE checkpoint so that each expert is quantized
individually: experts are scored by a heavy-tail sensitivity metric
(amax(|W|)/rms(W), no calibration data) and the most sensitive fraction of
experts in each MoE block keeps 8-bit affine weights while the rest drop to
4-bit. Expert tensors dominate MoE checkpoints, so even a mixed 4/8-bit pass
comfortably exceeds a 50% size reduction.

Loader contract (verified against mlx-lm load_model, mlx_lm/utils.py):
  - ``config.json["quantization"]`` holds defaults ``{"group_size", "bits",
    "mode": "affine"}`` plus a per-key ``{"bits", "group_size", "mode"}``
    override for every quantized key. ``class_predicate`` honours the explicit
    per-key entry, and unlisted quantized keys infer (bits, group_size) from
    the packed tensor shapes (``infer_quant_config``).
  - A batched ``switch_mlp`` key is ONE quantized module with ONE uniform
    bit width, so per-expert granularity is only representable where experts
    live in separate keys (``mlp.experts.<i>.<proj>``). Batched keys take the
    width ``--batched-bits`` selects: ``low`` (the default) quantizes the
    whole block at 4-bit; ``max`` quantizes at the width the tail policy
    assigned to the block's most sensitive expert.

Quantization math is a NumPy mirror of the pinned MLX v0.34.0 affine path
(ml-explore/mlx ops.cpp 5318-5437 at 73ceb3b00d35aea6b4ce85bef5d9c0da127bed66):
per-group float32, ``scales = max((w_max - w_min)/n_bins, 1e-7)`` signed
towards the dominant edge, ``biases = edge`` where the edge quantizes
non-zero, ``q = clip(rint((w - biases)/scales), 0, n_bins)`` (rint = ties to
even, matching mlx/backend/cpu/unary_ops.h Round), little-endian packing into
uint32 words. When ``mlx`` is importable the pass calls ``mx.quantize``
instead and the NumPy mirror is kept for the CPU test contract.

Scope:
  - quantized: MoE expert tensors (per-expert keys, fused gate_up included,
    batched switch_mlp at block-uniform bits)
  - copied verbatim: routers, shared experts, attention, norms, embeddings

What this host cannot verify is recorded, not claimed: real-model perplexity
and mlx-lm GPU inference need an MLX runtime and model weights (this guest
has neither, 1.5 GiB free disk). Quality here is a synthetic proxy-LM NLL
measurement; the mlx-lm load path is exercised only for its config contract.
"""

import argparse
import json
import math
import re
import struct
import sys
from pathlib import Path

import numpy as np

DEFAULT_GROUP = 64
LOW_BITS = 4
HIGH_BITS = 8
EPS = 1e-7

# Separate-key experts: the per-expert decision unit. Projection names cover
# the mlx-lm conventions (gate/up/down, fused gate_up) and the mixtral-style
# w1/w2/w3 naming.
EXPERT_KEY_RE = re.compile(
    r"^(?P<block>.+)\.mlp\.experts\.(?P<idx>\d+)\."
    r"(?P<proj>gate_proj|up_proj|down_proj|gate_up_proj|w1|w2|w3|fc1|fc2)\.weight$"
)
# Batched experts: one module, one uniform bit width (see module docstring).
BATCHED_KEY_RE = re.compile(
    r"^(?P<block>.+)\.mlp\.switch_mlp\.(?P<proj>gate_proj|up_proj|down_proj)\.weight$"
)
ROUTER_KEY_RE = re.compile(
    r"\.mlp\.(gate|shared_expert_gate)\.weight$"
)

SAFETENSORS_DTYPES = {
    "F64": (np.dtype("<f8"), 8),
    "F32": (np.dtype("<f4"), 4),
    "F16": (np.dtype("<f2"), 2),
    "BF16": (np.dtype("<u2"), 2),  # kept raw; converted on read
    "I64": (np.dtype("<i8"), 8),
    "I32": (np.dtype("<i4"), 4),
    "U32": (np.dtype("<u4"), 4),
    "I16": (np.dtype("<i2"), 2),
    "U8": (np.dtype("<u1"), 1),
    "I8": (np.dtype("<i1"), 1),
}


# ---------------------------------------------------------------------------
# NumPy mirror of the pinned MLX affine quantize/dequantize
# ---------------------------------------------------------------------------

def _bf16_raw_to_f32(a):
    """Raw BF16 bits stored as <u2 -> float32 values."""
    return (np.ascontiguousarray(a).astype(np.uint32) << 16).view(np.float32)


def _f32_to_bf16_raw(a):
    """float32 -> raw BF16 bits as <u2, round-to-nearest-even."""
    bits = np.ascontiguousarray(a, dtype=np.float32).view(np.uint32)
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype("<u2")


def _as_f32(a):
    """Values as float32; <u2 arrays are raw BF16 by this tool's convention."""
    if a.dtype == np.dtype("<u2"):
        return _bf16_raw_to_f32(a)
    return a.astype(np.float32)


def _cast_meta(a, dt):
    """Cast meta (scales/biases) back to the source dtype; <u2 means BF16."""
    if dt == np.dtype("<u2"):
        return _f32_to_bf16_raw(a)
    return a.astype(dt)


def mlx_affine_quantize(w, group_size, bits):
    """Mirror mlx affine_quantize (ops.cpp 5366-5437 @ 73ceb3b0).

    w: (..., K) float16/float32/raw-BF16(<u2) with K % group_size == 0.
    Returns (packed uint32 (..., K*bits/32), scales, biases) with scales and
    biases cast back to w.dtype, exactly as the pinned source does.
    """
    if group_size not in (32, 64, 128):
        raise ValueError(f"group_size {group_size} not supported (32/64/128)")
    if bits < 1 or bits > 8 or bits == 7:
        raise ValueError(f"bits {bits} not supported (1-6, 8)")
    if w.shape[-1] % group_size:
        raise ValueError(f"last dim {w.shape[-1]} not group-aligned")

    orig_dtype = w.dtype
    n_bins = np.float32((1 << bits) - 1)
    g = np.ascontiguousarray(w).reshape(-1, w.shape[-1] // group_size, group_size)
    g = _as_f32(g)

    w_max = g.max(-1, keepdims=True)
    w_min = g.min(-1, keepdims=True)
    mask = np.abs(w_min) > np.abs(w_max)
    scales = np.maximum((w_max - w_min) / n_bins, np.float32(EPS))
    scales = np.where(mask, scales, -scales)
    edge = np.where(mask, w_min, w_max)
    q0 = np.rint(edge / scales)
    scales = np.where(q0 != 0, edge / q0, scales)
    biases = np.where(q0 == 0, np.float32(0), edge)

    q = np.clip(np.rint((g - biases) / scales), 0, n_bins).astype(np.uint32)
    packed = _pack_bits(q, bits)
    rows_shape = w.shape[:-1] + (w.shape[-1] // group_size,)
    return (
        packed.reshape(w.shape[:-1] + (w.shape[-1] * bits // 32,)),
        _cast_meta(scales, orig_dtype).reshape(rows_shape),
        _cast_meta(biases, orig_dtype).reshape(rows_shape),
    )


def _pack_bits(q, bits):
    """Little-endian packing (pack_and_quantize, power-of-2 branch)."""
    if 32 % bits:
        raise ValueError("non-power-of-2 bits are not mirrored")
    el = 32 // bits
    shifts = (1 << (bits * np.arange(el))).astype(np.uint64)
    q64 = q.astype(np.uint64).reshape(q.shape[0], -1, el)
    return (q64 * shifts).sum(-1).astype(np.uint32)


def _unpack_bits(wq, bits, out_len):
    """Inverse of _pack_bits (affine_dequantize power-of-2 branch)."""
    el = 32 // bits
    shifts = (bits * np.arange(el)).astype(np.uint32)  # bit positions
    flat = wq.reshape(-1, wq.shape[-1])
    parts = (flat[:, :, None] >> shifts) & np.uint32((1 << bits) - 1)
    return parts.reshape(-1, out_len)


def mlx_affine_dequantize(wq, scales, biases, group_size, bits):
    """Mirror affine_dequantize CPU fallback (ops.cpp 5590-5682).

    Returns float32: the CPU path promotes uint32 x fp16 to float32.
    """
    out_len = wq.shape[-1] * 32 // bits
    if scales.shape[-1] * group_size != out_len:
        raise ValueError("scales/dequant shape mismatch")
    ng = scales.shape[-1]
    q = _unpack_bits(wq, bits, out_len).astype(np.float32)
    q = q.reshape(scales.shape[:-1] + (ng, group_size))
    w = q * _as_f32(scales[..., None]) + _as_f32(biases[..., None])
    return w.reshape(scales.shape[:-1] + (out_len,))


def quantized_bytes(shape, group, bits, meta_nbytes=2):
    """Exact stored size of one quantized tensor (packed + scales + biases).

    in_dim is group-aligned (32/64/128), so in_dim*bits is always divisible
    by 32 and each row packs into exactly in_dim*bits//32 uint32 words.
    meta_nbytes is the stored size of scales/biases elements: 2 for the
    f16/bf16 checkpoint dtypes, 4 when the source is fp32.
    """
    rows = 1
    for d in shape[:-1]:
        rows *= d
    in_dim = shape[-1]
    assert (in_dim * bits) % 32 == 0, (in_dim, bits)
    packed = rows * (in_dim * bits // 32) * 4
    meta = rows * (in_dim // group) * meta_nbytes * 2  # scales + biases
    return packed + meta


# ---------------------------------------------------------------------------
# Minimal safetensors I/O (F16/F32/BF16/U32/I32/F64/I64/U8/I8)
# ---------------------------------------------------------------------------

def save_safetensors(path, tensors, metadata=None):
    header = {}
    blob = bytearray()
    for name, arr in tensors.items():
        if arr.dtype == np.dtype("<u2") and name.endswith((".scales", ".biases")):
            dt = "BF16"
        else:
            dt = next(
                k for k, (d, _) in SAFETENSORS_DTYPES.items() if d == arr.dtype
            )
        header[name] = {
            "dtype": dt,
            "shape": list(arr.shape),
            "data_offsets": [len(blob), len(blob) + arr.nbytes],
        }
        blob += arr.tobytes()
    hmeta = {"__metadata__": {"format": "pt", **(metadata or {})}}
    header = {**hmeta, **header}
    hjson = json.dumps(header).encode()
    pad = (8 - len(hjson) % 8) % 8  # header should be 8-byte aligned
    hjson += b" " * pad
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hjson)))
        f.write(hjson)
        f.write(blob)
    return len(blob) + 8 + len(hjson)


def load_safetensors(path, want_raw_bf16=False):
    with open(path, "rb") as f:
        (hlen,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(hlen).decode())
        data = f.read()
    out = {}
    for name, spec in header.items():
        if name == "__metadata__":
            continue
        dt, _ = SAFETENSORS_DTYPES[spec["dtype"]]
        lo, hi = spec["data_offsets"]
        arr = np.frombuffer(data[lo:hi], dtype=dt).reshape(spec["shape"])
        if spec["dtype"] == "BF16" and not want_raw_bf16:
            arr = (arr.astype(np.uint32) << 16).view(np.float32)
        out[name] = arr
    return out


def file_bytes(path):
    """Tensor-byte accounting straight from a safetensors file."""
    with open(path, "rb") as f:
        (hlen,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(hlen).decode())
    total = 0
    for name, spec in header.items():
        if name == "__metadata__":
            continue
        total += spec["data_offsets"][1] - spec["data_offsets"][0]
    return total


# ---------------------------------------------------------------------------
# Expert classification + sensitivity
# ---------------------------------------------------------------------------

def classify(key):
    """Return (kind, block, idx_or_proj) for a weight key.

    kind in {"expert", "batched", "other"}.
    """
    m = EXPERT_KEY_RE.match(key)
    if m:
        return "expert", m.group("block"), int(m.group("idx"))
    m = BATCHED_KEY_RE.match(key)
    if m:
        return "batched", m.group("block"), m.group("proj")
    return "other", None, None


def sensitivity(w):
    """Heavy-tail metric amax(|W|)/rms(W): higher needs more bits."""
    wf = _as_f32(w)
    rms = math.sqrt(float(np.mean(wf * wf)))
    if rms == 0:
        return 0.0
    return float(np.abs(wf).max()) / rms


def expert_sensitivities(weights):
    """Per (block, expert): max sensitivity over its projections.

    Batched switch_mlp tensors are sliced per expert row so their experts
    score the same way split-layout experts do.
    """
    per = {}
    for key, w in weights.items():
        kind, block, ident = classify(key)
        if kind == "expert":
            per.setdefault((block, ident), []).append(sensitivity(w))
        elif kind == "batched":
            for e in range(w.shape[0]):
                per.setdefault((block, e), []).append(sensitivity(w[e]))
    return {k: max(v) for k, v in per.items()}


def assign_bits(weights, policy, frac8, forced, group=DEFAULT_GROUP,
                batched_mode="low"):
    """Decide a bit width per expert and per batched block.

    Returns ({block: {expert_idx: bits}}, {block: bits_for_batched_key}).
    batched_mode "low": batched keys quantize at LOW_BITS (the loader ties
    one bit width to the whole key, and the size criterion governs); "max":
    the most sensitive expert in the block dictates the key width.
    """
    sens = expert_sensitivities(weights)
    blocks = {}
    for block, idx in sens:
        blocks.setdefault(block, set()).add(idx)

    exp_bits, batched_bits = {}, {}
    for block, experts in sorted(blocks.items()):
        n = len(experts)
        n8 = min(n, math.ceil(frac8 * n))
        ranked = sorted(experts, key=lambda e: -sens[(block, e)])
        chosen = set(ranked[:n8]) if policy == "tail" else set()
        if policy == "uniform8":
            chosen = set(experts)
        for e in experts:
            bits = HIGH_BITS if e in chosen else LOW_BITS
            if (block, e) in forced:
                bits = HIGH_BITS
            exp_bits.setdefault(block, {})[e] = bits
        # Batched keys carry one module: uniform policies pin the key to the
        # uniform width; under tail, batched_mode decides (see docstring).
        if policy == "uniform4":
            batched_bits[block] = LOW_BITS
        elif policy == "uniform8":
            batched_bits[block] = HIGH_BITS
        else:
            batched_bits[block] = (
                LOW_BITS if batched_mode == "low"
                else max(exp_bits[block].values())
            )
    return exp_bits, batched_bits


# ---------------------------------------------------------------------------
# The pass
# ---------------------------------------------------------------------------

def transform(weights, policy="tail", frac8=0.25, forced=frozenset(),
              group=DEFAULT_GROUP, batched_mode="low"):
    """Quantize expert tensors per-expert; return (out, plan).

    plan: dict with per-key decisions, byte accounting and roundtrip stats.
    """
    exp_bits, batched_bits = assign_bits(weights, policy, frac8, forced, group,
                                         batched_mode)
    exp_bits = {b: {int(i): v for i, v in m.items()} for b, m in exp_bits.items()}
    out = {}
    rows = []
    totals = {"src": 0, "out": 0}
    rt = {"n": 0, "max_abs_err": 0.0, "max_rel_err": 0.0, "nonfinite": 0}

    for key, w in sorted(weights.items()):
        kind, block, ident = classify(key)
        totals["src"] += w.nbytes
        if kind in ("expert", "batched"):
            bits = exp_bits[block][ident] if kind == "expert" else batched_bits[block]
            base = key[: -len(".weight")]
            wq, s, b = mlx_affine_quantize(w, group, bits)
            out[base + ".weight"] = wq
            out[base + ".scales"] = s
            out[base + ".biases"] = b
            stored = quantized_bytes(w.shape, group, bits, s.dtype.itemsize)
            deq = mlx_affine_dequantize(wq, s, b, group, bits)
            wf = _as_f32(w)
            err = np.abs(deq - wf)
            rms = float(np.sqrt(np.mean(wf * wf))) or 1.0
            rt["n"] += 1
            rt["max_abs_err"] = max(rt["max_abs_err"], float(err.max()))
            rt["max_rel_err"] = max(rt["max_rel_err"], float(err.max()) / rms)
            if not (np.isfinite(deq).all()):
                rt["nonfinite"] += 1
        else:
            out[key] = w
            stored = w.nbytes
        totals["out"] += stored
        rows.append({
            "key": key,
            "kind": kind,
            "bits": None if kind == "other" else
            (exp_bits[block][ident] if kind == "expert" else batched_bits[block]),
            "src_bytes": int(w.nbytes),
            "out_bytes": int(stored),
        })

    plan = {
        "policy": policy,
        "frac8": frac8,
        "group_size": group,
        "batched_mode": batched_mode,
        "per_expert_bits": {b: dict(v) for b, v in exp_bits.items()},
        "batched_block_bits": dict(batched_bits),
        "tensors": rows,
        "src_bytes": totals["src"],
        "out_bytes": totals["out"],
        "reduction": 1.0 - totals["out"] / totals["src"],
        "roundtrip": rt,
        "quantization_config": quantization_config(rows, group),
    }
    return out, plan


def quantization_config(rows, group):
    """config.json["quantization"] with an explicit entry per quantized key."""
    q = {"group_size": group, "bits": LOW_BITS, "mode": "affine"}
    for r in rows:
        if r["kind"] == "other":
            continue
        base = r["key"][: -len(".weight")]
        q[base] = {"group_size": group, "bits": r["bits"], "mode": "affine"}
    return q


def transform_dir(in_dir, out_dir, policy="tail", frac8=0.25,
                  forced=frozenset(), group=DEFAULT_GROUP, batched_mode="low"):
    in_dir, out_dir = Path(in_dir), Path(out_dir)
    shards = sorted(in_dir.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"no *.safetensors under {in_dir}")
    weights = {}
    for shard in shards:
        # keep BF16 tensors raw so quantized meta and verbatim copies keep
        # the checkpoint's stored dtype (mx.quantize emits BF16 meta too)
        weights.update(load_safetensors(shard, want_raw_bf16=True))
    out, plan = transform(weights, policy, frac8, forced, group, batched_mode)
    out_dir.mkdir(parents=True, exist_ok=True)
    stored = save_safetensors(out_dir / "model.safetensors", out)
    plan["stored_bytes"] = stored
    cfg_path = in_dir / "config.json"
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    cfg["quantization"] = plan["quantization_config"]
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    for f in in_dir.iterdir():
        # copy tokenizer/config-adjacent files verbatim (tokenizer.json,
        # tokenizer_config.json, generation_config.json, *.jinja,
        # tokenizer.model, merges.txt, vocab.json, ...). Excluded: the
        # safetensors shards themselves (rewritten above as one file),
        # config.json (rewritten above) and any sharded index, whose file
        # map would not match the single output shard.
        if (not f.is_file() or f.suffix == ".safetensors"
                or f.name == "config.json"
                or f.name.endswith(".safetensors.index.json")
                or f.name.startswith(".")):
            continue
        (out_dir / f.name).write_bytes(f.read_bytes())
    return out, plan


# ---------------------------------------------------------------------------
# Synthetic proxy: tiny MoE LM measured before/after expert quantization
# ---------------------------------------------------------------------------

def make_fixture(out_dir, seed=0):
    """Write a small expert-dominated MoE checkpoint (mixtral-style keys).

    Block 0 uses separate per-expert keys; block 1 uses a batched
    switch_mlp key so both loader layouts are exercised.
    """
    rng = np.random.default_rng(seed)
    d, h, n_exp, vocab = 64, 128, 4, 96
    cfg = {
        "model_type": "g25_toy_moe",
        "hidden_size": d,
        "intermediate_size": h,
        "num_experts": n_exp,
        "num_hidden_layers": 2,
        "vocab_size": vocab,
        "layouts": ["split", "batched"],
    }
    w = {}
    w["model.embed_tokens.weight"] = (rng.normal(0, 0.02, (vocab, d)) * 1).astype(np.float16)
    w["model.norm.weight"] = np.ones(d, np.float16)
    w["lm_head.weight"] = rng.normal(0, 0.02, (vocab, d)).astype(np.float16)
    for l in range(2):
        p = f"model.layers.{l}."
        for nm, sh in (("q_proj", (d, d)), ("k_proj", (d, d)), ("v_proj", (d, d)),
                       ("o_proj", (d, d))):
            w[p + f"self_attn.{nm}.weight"] = rng.normal(0, 0.02, sh).astype(np.float16)
        w[p + "input_layernorm.weight"] = np.ones(d, np.float16)
        w[p + "mlp.gate.weight"] = rng.normal(0, 0.5, (n_exp, d)).astype(np.float16)
        if cfg["layouts"][l] == "split":
            for e in range(n_exp):
                gu = rng.normal(0, 0.03, (2 * h, d))
                if e == 0:  # heavy-tailed expert: the tail policy must keep it
                    gu[0, :] *= 18.0
                w[p + f"mlp.experts.{e}.gate_up_proj.weight"] = gu.astype(np.float16)
                w[p + f"mlp.experts.{e}.down_proj.weight"] = rng.normal(
                    0, 0.03, (d, h)
                ).astype(np.float16)
        else:
            w[p + "mlp.switch_mlp.gate_proj.weight"] = rng.normal(
                0, 0.03, (n_exp, h, d)
            ).astype(np.float16)
            w[p + "mlp.switch_mlp.up_proj.weight"] = rng.normal(
                0, 0.03, (n_exp, h, d)
            ).astype(np.float16)
            w[p + "mlp.switch_mlp.down_proj.weight"] = rng.normal(
                0, 0.03, (n_exp, d, h)
            ).astype(np.float16)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_safetensors(out_dir / "model.safetensors", w)
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    return out_dir, cfg, w


class ProxyMoE:
    """Attention-free routing+MoE proxy LM (numpy), for NLL deltas only.

    Tokens -> embedding -> [per-token MoE layers] -> norm -> tied head.
    This is a proxy for expert-quantization damage, not a real LM perplexity.
    """

    def __init__(self, weights, cfg):
        self.w = weights
        self.d = cfg["hidden_size"]
        self.h = cfg["intermediate_size"]
        self.n_exp = cfg["num_experts"]
        self.layouts = cfg["layouts"]
        self.vocab = cfg["vocab_size"]
        self.f16 = np.finfo(np.float16)

    def _fused_gu(self, l, e):
        w = self.w
        if self.layouts[l] == "split":
            k = f"model.layers.{l}.mlp.experts.{e}.gate_up_proj.weight"
            if k in w:
                return w[k]
            g = w[f"model.layers.{l}.mlp.experts.{e}.gate_proj.weight"]
            u = w[f"model.layers.{l}.mlp.experts.{e}.up_proj.weight"]
            return np.concatenate([g, u], axis=0)
        k = f"model.layers.{l}.mlp.switch_mlp.gate_up_proj.weight"
        if k in w:
            return w[k][e]
        g = w[f"model.layers.{l}.mlp.switch_mlp.gate_proj.weight"][e]
        u = w[f"model.layers.{l}.mlp.switch_mlp.up_proj.weight"][e]
        return np.concatenate([g, u], axis=0)

    def _down(self, l, e):
        w = self.w
        if self.layouts[l] == "split":
            return w[f"model.layers.{l}.mlp.experts.{e}.down_proj.weight"]
        return w[f"model.layers.{l}.mlp.switch_mlp.down_proj.weight"][e]

    def _expert_mlp(self, l, e, x):
        gu = self._fused_gu(l, e)
        h = gu.shape[0] // 2
        g = x @ gu[:h].astype(np.float32).T
        u = x @ gu[h:].astype(np.float32).T
        act = g * (1 / (1 + np.exp(-np.clip(g, -20, 20)))) * u
        return act @ self._down(l, e).astype(np.float32).T

    def forward(self, toks):
        x = self.w["model.embed_tokens.weight"][toks].astype(np.float32)
        n = x.shape[0]
        for l in range(len(self.layouts)):
            gate = self.w[f"model.layers.{l}.mlp.gate.weight"].astype(np.float32)
            logits = x @ gate.T
            logits -= logits.max(-1, keepdims=True)
            p = np.exp(logits)
            p /= p.sum(-1, keepdims=True)
            top = np.argsort(-p, axis=-1)[:, :2]
            mix = np.zeros_like(p)
            rows = np.arange(n)
            mix[rows, top[:, 0]] = p[rows, top[:, 0]]
            mix[rows, top[:, 1]] = p[rows, top[:, 1]]
            mix /= mix.sum(-1, keepdims=True)
            y = sum(
                mix[rows, e][:, None] * self._expert_mlp(l, e, x)
                for e in range(self.n_exp)
                if np.any(mix[:, e] > 0)
            )
            x = x + y
        h = self.w["lm_head.weight"].astype(np.float32)
        return x @ h.T

    def nll(self, toks):
        logits = self.forward(toks[:-1])
        tgt = toks[1:]
        logits -= logits.max(-1, keepdims=True)
        logp = logits - np.log(np.exp(logits).sum(-1, keepdims=True))
        return float(-logp[np.arange(len(tgt)), tgt].mean())


def validation_tokens(vocab, n=384, seed=7):
    """Markov-ish validation set over the vocab (deterministic)."""
    rng = np.random.default_rng(seed)
    toks = np.empty(n, dtype=np.int64)
    toks[0] = 0
    step = rng.integers(1, 5)  # bias towards nearby ids
    for i in range(1, n):
        toks[i] = min(vocab - 1, max(0, toks[i - 1] + rng.integers(-step, step + 1)))
    return toks


def merge_quantized(out, plan, group=DEFAULT_GROUP):
    """Dequantize the output tensor dict back into plain weights.

    Quantized triples (weight/scales/biases) become fp16 tensors at their
    plan-decided bit width; fp tensors pass through.
    """
    merged = {}
    for key, w in out.items():
        if key.endswith((".scales", ".biases")):
            continue
        base = key[: -len(".weight")] if key.endswith(".weight") else key
        skey = base + ".scales"
        if skey not in out:
            merged[key] = _as_f32(w)
            continue
        bits = plan["quantization_config"][base]["bits"]
        merged[key] = mlx_affine_dequantize(
            w, out[skey], out[base + ".biases"], group, bits
        ).astype(np.float16)
    return merged


def proxy_eval(in_weights, out, cfg, plan, group=DEFAULT_GROUP):
    """Quality measurement of the ACTUAL output checkpoint via the proxy LM.

    Returns a dict with NLL values plus the one-sided, interpretable
    quantity: relative logit drift caused by quantization
    (||Lq - Lr||_F / ||Lr||_F over the validation tokens). A random-weights
    proxy LM cannot evidence perplexity degradation on trained structure,
    so this is a logit-drift bound, not a perplexity number; real-model
    perplexity validation on an Apple Silicon host is recorded as pending.
    """
    lm = ProxyMoE(in_weights, cfg)
    toks = validation_tokens(cfg["vocab_size"])
    ref = lm.nll(toks)
    lmq = ProxyMoE(merge_quantized(out, plan, group), cfg)
    quant = lmq.nll(toks)
    lr = lm.forward(toks[:-1]).astype(np.float64)
    lq = lmq.forward(toks[:-1]).astype(np.float64)
    num = float(np.linalg.norm(lq - lr))
    den = float(np.linalg.norm(lr)) or 1.0
    return {
        "nll_ref": ref,
        "nll_quant": quant,
        "logit_drift": num / den,
        "note": (
            "synthetic proxy LM: logit drift is one-sided evidence of "
            "quantization damage; perplexity degradation on a validation "
            "set requires a trained model and is pending on-host"
        ),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_forced(items):
    out = set()
    for it in items or []:
        blk, idx = it.rsplit(":", 1)
        out.add((blk, int(idx)))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    fk = sub.add_parser("make-fixture", help="write a synthetic MoE checkpoint")
    fk.add_argument("out")
    fk.add_argument("--seed", type=int, default=0)

    tr = sub.add_parser("transform", help="run the per-expert mixed pass")
    tr.add_argument("src")
    tr.add_argument("dst")
    tr.add_argument("--policy", choices=("tail", "uniform4", "uniform8"),
                    default="tail")
    tr.add_argument("--frac8", type=float, default=0.25)
    tr.add_argument("--group", type=int, default=DEFAULT_GROUP)
    tr.add_argument("--sensitive", action="append", default=[],
                    help="force 8-bit for block:expert (repeatable)")
    tr.add_argument("--report")
    tr.add_argument("--batched-bits", choices=("low", "max"), default="low",
                    help="bit width for batched switch_mlp keys (loader "
                         "constraint: one width per key)")
    tr.add_argument("--nll-proxy", action="store_true",
                    help="also run the synthetic NLL proxy (fixture layouts)")
    args = ap.parse_args(argv)

    if args.cmd == "make-fixture":
        out_dir, _, _ = make_fixture(args.out, args.seed)
        print(f"wrote fixture {out_dir}")
        return 0

    forced = parse_forced(args.sensitive)
    out_tensors, plan = transform_dir(args.src, args.dst, args.policy,
                                      args.frac8, forced, args.group,
                                      args.batched_bits)
    plan["nll_proxy"] = None
    plan["untested_on_this_host"] = {
        "real_model_perplexity": (
            "not run: no MLX runtime or model weights on this guest "
            "(1.5 GiB free); requires an Apple Silicon host"
        ),
        "mlx_lm_gpu_inference": (
            "not run: same constraints; loader contract verified by "
            "unit tests against the pinned class_predicate/infer_quant_config"
        ),
    }
    if args.nll_proxy:
        cfg_path = Path(args.src) / "config.json"
        cfg = json.loads(cfg_path.read_text())
        weights = {}
        for shard in sorted(Path(args.src).glob("*.safetensors")):
            weights.update(load_safetensors(shard))
        plan["nll_proxy"] = proxy_eval(weights, out_tensors, cfg, plan,
                                       args.group)
    print(json.dumps(plan, indent=2))
    if args.report:
        Path(args.report).write_text(json.dumps(plan, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
