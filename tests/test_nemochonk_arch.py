#!/usr/bin/env python3
"""NemoChonk architecture tests: config contract, checkpoint name contract,
MXFP4 readiness, and MQA / NoPE / DSA semantics.

The semantics legs run a pure-Python reference so they execute anywhere; the
mlx implementation is compared against that reference when a backend exists
(a release mlx without a GPU refuses CPU tensors, so the leg skips there).
"""
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from omarchy_mlx import nemochonk as nc

PARAMS = ROOT / "tests/fixtures/nemochonk-params.json"

fails = []


def check(name, cond, detail=""):
    print(("ok  " if cond else "FAIL ") + name + (f"  [{detail}]" if detail and not cond else ""))
    if not cond:
        fails.append(name)


def mlx_ok():
    try:
        import mlx.core as mx
        mx.array([1.0]).sum().item()
        return mx
    except (ImportError, RuntimeError):
        return None


ARGS = nc.NemoChonkArgs.from_params_file(PARAMS)


# ---- config contract -----------------------------------------------------

def test_config_parses_and_validates():
    ARGS.validate()  # raises on any inconsistency
    check("params.json parses + validates", True)
    check("72 layers", ARGS.n_layers == 72)
    check("dim/head_dim/hidden_dim",
          (ARGS.dim, ARGS.head_dim, ARGS.hidden_dim) == (3072, 256, 12288))


def test_hybrid_layer_layout():
    kinds = ARGS.layer_kinds()
    counts = {}
    for k in kinds.values():
        counts[k] = counts.get(k, 0) + 1
    check("layer kinds", counts == {"gdp": 32, "dsa": 8, "dense": 4, "absent": 28},
          str(counts))
    check("44 layers carry tensors", len(ARGS.present_layers()) == 44)
    star = tuple(i for i, c in enumerate(ARGS.hybrid_layer_pattern) if c == "*")
    check("'*' slots are the DSA full-sharing layers",
          star == ARGS.dsa.full_layers == (5, 12, 21, 30, 39, 48, 57, 64),
          f"{star} vs {ARGS.dsa.full_layers}")
    check("dsa topk/n_heads/head_dim",
          (ARGS.dsa.topk, ARGS.dsa.n_heads, ARGS.dsa.head_dim) == (2048, 4, 128))


def test_mqa_and_nope():
    check("MQA: single KV head", ARGS.is_mqa and ARGS.n_kv_heads == 1)
    check("kv_repeat == n_heads", ARGS.kv_repeat == ARGS.n_heads == 16)
    check("NoPE", ARGS.is_nope)
    check("indexer is position-free",
          ARGS.dsa.rope_head_dim == 0 and ARGS.dsa.match_nope)


def test_mxfp4_readiness():
    r = ARGS.mxfp4_readiness()
    check("routed experts are mxfp4", r["routed_experts_mxfp4"])
    check("experts are packed", r["packed_experts"])
    check("ready", r["ready"])
    check("ue8m0 expert scales", r["expert_scales"] == "ue8m0")
    check("block_size_in 32", r["block_size_in"] == 32)
    check("fp8 indexer + kv cache", r["indexer_fp8"] and r["kv_cache_fp8"])
    check("512 experts, 10 per token",
          (ARGS.moe.num_experts, ARGS.moe.num_experts_per_tok) == (512, 10))


# ---- checkpoint name contract -------------------------------------------

def test_tensor_name_contract():
    dense = ARGS.expected_tensor_names(1, has_moe=False)
    check("dense layer names", dense == tuple(f"layers.1.{t}" for t in nc.DENSE_TENSORS))
    check("dense layer has no attention", not any(".attention." in n for n in dense))

    gdp = ARGS.expected_tensor_names(0, has_moe=False)
    check("gdp layer names", gdp == tuple(f"layers.0.{t}" for t in nc.GDP_TENSORS))
    check("gdp carries conv1d + decay",
          "layers.0.attention.q_conv1d.weight" in gdp
          and "layers.0.attention.decay.A_log" in gdp)

    dsa = ARGS.expected_tensor_names(5, has_moe=True)
    check("dsa layer carries the indexer",
          "layers.5.attention.indexer.wk.weight" in dsa
          and "layers.5.attention.indexer.wq_b.qscale_weight" in dsa)
    check("dsa attention is fp8 block-quantised",
          all(f"layers.5.attention.{p}.qscale_weight" in dsa
              for p in ("wq", "wk", "wv", "wo")))
    check("routed experts are packed pairs",
          "layers.5.experts.0.w1.weight" in dsa
          and "layers.5.experts.0.w1.weight_scale" in dsa)
    check("expert tensor count", sum(".experts." in n for n in dsa) == 512 * 4)

    try:
        ARGS.expected_tensor_names(6, has_moe=False)  # 'E' slot
        check("absent layer raises", False, "no raise")
    except ValueError:
        check("absent layer raises", True)


def test_moe_layer_detection_round_trip():
    moe_layers = tuple(sorted(ARGS.dsa_layers() + (7, 9)))
    names = []
    for layer in ARGS.present_layers():
        names += ARGS.expected_tensor_names(layer, has_moe=layer in moe_layers)
    check("moe layers recovered from names",
          nc.moe_layers_from_weight_names(names) == moe_layers)


# ---- semantics (reference always, mlx when a backend exists) -------------

def _ref_attention(q, k, v, topk=None):
    """Pure-Python top-k attention: softmax over the selected keys only."""
    n_k = len(k)
    topk = n_k if topk is None else min(topk, n_k)
    d = len(q)
    scores = [sum(q[i] * kk[i] for i in range(d)) * d ** -0.5 for kk in k]
    order = sorted(range(n_k), key=lambda j: -scores[j])[:topk]
    mx_ = max(scores[j] for j in order)
    exps = {j: 2.718281828459045 ** (scores[j] - mx_) for j in order}
    total = sum(exps.values())
    out = [0.0] * len(v[0])
    for j in order:
        w = exps[j] / total
        for i, val in enumerate(v[j]):
            out[i] += w * val
    return out, order


def test_dsa_semantics():
    q = [0.5, -0.25, 0.75]
    k = [[0.5, -0.25, 0.75], [0.1, 0.2, 0.3], [-0.9, 0.4, 0.1], [0.2, 0.2, 0.2]]
    v = [[1.0, 0.0], [0.0, 1.0], [0.5, 0.5], [2.0, 2.0]]
    full, _ = _ref_attention(q, k, v)
    sparse, order = _ref_attention(q, k, v, topk=2)
    check("top-k selects 2 keys", len(order) == 2)
    check("sparse differs from dense", sparse != full)
    check("sparse output is a convex combination",
          all(min(v[j][i] for j in order) - 1e-9 <= sparse[i]
              <= max(v[j][i] for j in order) + 1e-9 for i in range(2)))
    dense_again, _ = _ref_attention(q, k, v, topk=len(k))
    check("topk == n_k matches dense", dense_again == full)


def test_mlx_leg():
    mx = mlx_ok()
    if mx is None:
        print("SKIP mlx leg: no usable mlx backend on this host")
        return
    q = mx.array([[0.5, -0.25, 0.75]])
    k = mx.array([[0.5, -0.25, 0.75], [0.1, 0.2, 0.3],
                  [-0.9, 0.4, 0.1], [0.2, 0.2, 0.2]])
    v = mx.array([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5], [2.0, 2.0]])
    got = nc.dsa_sparse_attention(q, k, v, topk=2)
    ref, _ = _ref_attention([0.5, -0.25, 0.75], list(k.tolist()),
                            list(v.tolist()), topk=2)
    got_row = list(got[0].tolist())
    check("mlx dsa matches reference",
          all(abs(a - b) < 1e-5 for a, b in zip(got_row, ref)),
          f"{got_row} vs {ref}")
    dense_row = list(nc.dsa_sparse_attention(q, k, v, topk=4)[0].tolist())
    ref_dense = _ref_attention([0.5, -0.25, 0.75], list(k.tolist()),
                               list(v.tolist()))[0]
    check("mlx topk == n_k is dense",
          all(abs(a - b) < 1e-5 for a, b in zip(dense_row, ref_dense)))
    kv = mx.array([[[1.0, 2.0]]])  # 1 kv head
    check("mqa broadcast repeats the head",
          nc.mqa_broadcast(kv, 4).shape[-3] == 4)
    check("nope returns x unchanged",
          nc.nope_rotary(q, ARGS).tolist() == q.tolist())
    roped = replace(ARGS.dsa, rope_head_dim=32)
    try:
        nc.dsa_indexer_scores(q, k, replace(ARGS, dsa=roped))
        check("indexer refuses a roped config", False, "no raise")
    except ValueError:
        check("indexer refuses a roped config", True)


if __name__ == "__main__":
    for fn in (test_config_parses_and_validates, test_hybrid_layer_layout,
               test_mqa_and_nope, test_mxfp4_readiness,
               test_tensor_name_contract, test_moe_layer_detection_round_trip,
               test_dsa_semantics, test_mlx_leg):
        fn()
    print(f"\n{'ALL PASS' if fails == [] else str(fails) + ' FAILED'}")
    sys.exit(0 if fails == [] else 1)
