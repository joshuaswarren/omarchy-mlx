#!/usr/bin/env python3
"""Hy4.1-Flash (hy_v4_flash / DFly2.1) architecture tests: config contract,
layer layout, gated-MLA head geometry, compressed-indexer and LatentMoE
contracts, DFly2.1 draft metadata, and the engram spec bridge to
overlay/mlx/backend/omarchy/engram_hash.h's EngramHashSpec::init.

All legs run on the released config.json metadata; nothing here reads weights.
"""
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from omarchy_mlx import hy4_flash as hy4

CONFIG = ROOT / "tests/fixtures/hy4_flash-config.json"


def check(name, cond, detail=""):
    print(("ok  " if cond else "FAIL ") + name + (f"  [{detail}]" if detail and not cond else ""))
    assert cond, f"{name}  [{detail}]" if detail else name


ARGS = hy4.Hy4FlashConfig.from_config_file(CONFIG)
ARGS.validate()
T = ARGS.text_config


# ---- released geometry ----------------------------------------------------

def test_config_parses_and_validates():
    check("model_type", ARGS.model_type == "hy_v4_flash")
    check("architecture", "HYV4FlashForConditionalGeneration" in ARGS.architectures)
    check("42 layers / hidden 3072 / vocab 120832",
          (T.num_hidden_layers, T.hidden_size, T.vocab_size) == (42, 3072, 120832))
    check("MLA lora ranks", (T.q_lora_rank, T.kv_lora_rank) == (1024, 512))
    check("gated MLA elementwise", T.gated_mla and T.gating_type == "elementwise")
    check("4-stream iHC", T.enable_ihc and T.hc_mult == 4)


def test_layer_tables():
    kinds = {}
    for k in T.layer_types:
        kinds[k] = kinds.get(k, 0) + 1
    check("12 DSA + 30 sliding", kinds == {"deepseek_sparse_attention": 12,
                                           "sliding_attention": 30}, str(kinds))
    check("DSA layers 0,1 then every fourth", T.dsa_layers()
          == (0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41))
    check("indexer full on all layers",
          all(k == "full" for k in T.indexer_types))
    mlp = {}
    for k in T.mlp_layer_types:
        mlp[k] = mlp.get(k, 0) + 1
    check("1 dense + 41 sparse (first_k_dense_replace=1)",
          mlp == {"dense": 1, "sparse": 41} and T.first_k_dense_replace == 1)


def test_head_shapes():
    dsa = T.head_shape(0)
    swa = T.head_shape(2)
    check("DSA head shape", (dsa.heads, dsa.non_rotary, dsa.rotary, dsa.value)
          == (32, 192, 64, 256))
    check("SWA head shape", (swa.heads, swa.non_rotary, swa.rotary, swa.value)
          == (64, 192, 64, 256))
    check("DSA q/kv rows", (dsa.query_rows, dsa.kv_rows) == (8192, 14336))
    check("SWA q/kv rows", (swa.query_rows, swa.kv_rows) == (16384, 28672))
    check("rope theta per kind",
          T.rope_parameters["sliding_attention"].rope_theta == 10000 and
          T.rope_parameters["deepseek_sparse_attention"].rope_theta == 10000000)


def test_indexer_and_moe_contract():
    check("indexer 4x512 = 2048 candidates",
          T.compressed_indexer_compress_ratio * T.compressed_indexer_group_topk
          == T.compressed_indexer_candidate_topk == 2048)
    check("indexer heads/dim", (T.compressed_indexer_num_attention_heads,
                              T.compressed_indexer_head_dim) == (16, 128))
    check("LatentMoE 512 experts x16, latent 1536",
          (T.n_routed_experts, T.num_experts_per_tok, T.n_shared_experts,
           T.routed_expert_hidden_size, T.moe_intermediate_size)
          == (512, 16, 1, 1536, 1536))
    check("sigmoid router + expert bias + norm_topk",
          T.moe_router_use_sigmoid and T.moe_router_enable_expert_bias and T.norm_topk_prob)
    check("swiglu limit / scaling", T.swiglu_limit == 10.0 and
          abs(T.routed_scaling_factor - 3.998) < 1e-9)


# ---- engram bridge to engram_hash.h ----------------------------------------

def test_engram_spec_matches_engram_hash_init_contract():
    check("engram layers (1-based)", T.engram_layer_ids == (2, 12, 22, 32))
    spec = T.engram_spec(12)
    check("init args: vocab/ngram/heads", (spec.vocab_size, spec.ngram_size,
          spec.ngram_heads, spec.heads_per_ngram) == (120832, 3, 16, 8))
    check("init args: seed/ordinal/base", (spec.ple_seed, spec.layer_index,
          spec.ngram_vocab_size_base) == (0, 1, 10312000))
    check("ngram_heads = (ngram_size-1)*heads_per_ngram",
          spec.ngram_heads == (spec.ngram_size - 1) * spec.heads_per_ngram)
    check("engram head width", T.engram_head_width() == 96)
    check("zero-based is_engram_layer",
          T.is_engram_layer(1) and not T.is_engram_layer(0) and T.is_engram_layer(31))


def test_published_vocab_tables_are_the_nth_prime_chain():
    # EngramHashSpec::init chains (orders-1)*heads_per_ngram = 16 consecutive
    # primes per engram layer from base 10312000, engram-ordinal indexed.
    for layer_id in (2, 12, 22, 32):
        derived = T.expected_engram_head_vocab_sizes(layer_id)
        published = tuple(p for heads in T.published_engram_head_vocab_sizes(layer_id)
                          for p in heads)
        check(f"layer {layer_id}: 16 published primes == derived chain",
              published == derived and len(published) == 16)
    check("L2 heads are the first 16 primes after base",
          T.expected_engram_head_vocab_sizes(2)[0] == 10312007)
    check("engram row counts", T.engram_rows(32) == 165008942,
          str(T.engram_rows(32)))


def test_engram_vocab_table_rejects_a_mutant():
    broken = json.loads(CONFIG.read_text())
    heads = broken["text_config"]["engram_layer_head_vocab_sizes"]["22"]
    heads[1][3] += 1  # shift one published prime
    cfg = hy4.Hy4FlashConfig.from_dict(broken)
    try:
        cfg.validate()
    except ValueError as e:
        check("mutant prime table fails closed", "engram layer 22" in str(e), str(e))
        return
    raise AssertionError("mutant engram table passed validation")


# ---- DFly2.1 draft metadata -------------------------------------------------

def test_dfly21_metadata():
    d = ARGS.dfly
    check("5 draft layers", d.num_hidden_layers == 5)
    check("target layers", d.target_index_layer == d.target_kv_layers == (25, 29, 33, 37, 41))
    check("index topk = candidate topk", d.target_index_topk == 2048)
    check("fuse012 mtp fusion", d.mtp_fusion == "fuse012" and d.use_mtp_fuse012)
    check("dense draft mlp @9216", d.mlp_type == "dense" and d.intermediate_size == 9216)
    check("confidence head w/ lc", d.enable_confidence_head and d.confidence_head_with_lc)
    check("logit correction", d.enable_logit_correction and
          (d.logit_correction_rank, d.logit_correction_num_slots) == (128, 7))
    check("mask id", d.mask_token_id == 120009)
    check("draft targets are DSA layers",
          all(T.layer_types[i] == "deepseek_sparse_attention" for i in d.target_index_layer))


def test_dfly_rejects_a_sliding_index_source():
    broken = json.loads(CONFIG.read_text())
    broken["dfly_target_index_layer"] = [2, 29, 33, 37, 41]  # layer 2 is sliding
    cfg = hy4.Hy4FlashConfig.from_dict(broken)
    try:
        cfg.validate()
    except ValueError as e:
        check("sliding dfly index source fails closed", "index source" in str(e), str(e))
        return
    raise AssertionError("sliding dfly index source passed validation")


# ---- validation guards ------------------------------------------------------

def test_validation_rejects_mutant_configs():
    cases = {
        "wrong family": lambda c: c.update(model_type="llama"),
        "short layer table": lambda c: c["text_config"].update(
            layer_types=c["text_config"]["layer_types"][:-1]),
        "ihc off": lambda c: c["text_config"].update(enable_ihc=False),
        "topk over experts": lambda c: c["text_config"].update(num_experts_per_tok=513),
        "indexer topk mismatch": lambda c: c["text_config"].update(
            compressed_indexer_candidate_topk=1024),
        "dense mlp after first": lambda c: c["text_config"].update(
            mlp_layer_types=["dense"] * 2 + c["text_config"]["mlp_layer_types"][2:]),
        "bad engram layer order": lambda c: c["text_config"].update(
            engram_layer_ids=[32, 2, 12, 22]),
        "dfly topk off trunk": lambda c: c.update(dfly_target_index_topk=512),
    }
    for name, mutate in cases.items():
        broken = json.loads(CONFIG.read_text())
        mutate(broken)
        cfg = hy4.Hy4FlashConfig.from_dict(broken)
        try:
            cfg.validate()
        except ValueError:
            check(f"mutant rejected: {name}", True)
            continue
        raise AssertionError(f"mutant passed validation: {name}")


# ---- tensor-name contract ----------------------------------------------------

def test_weight_name_contract():
    names = ARGS.global_weight_names()
    check("global names", names[:3] == ("model.embed_tokens.weight",
                                        "lm_head.weight", "model.norm.weight"))
    dense = set(ARGS.layer_weight_names(0))
    check("layer 0 = DSA + dense MLP, no engram",
          "model.layers.0.self_attn.compressed_indexer.token_key_projection.weight" in dense and
          "model.layers.0.mlp.gate_proj.weight" in dense and
          not any("engram_layer" in n or "mlp.experts" in n for n in dense))
    sliding = set(ARGS.layer_weight_names(2))
    check("layer 2 = sliding + LatentMoE, no indexer",
          "model.layers.2.mlp.experts.gate_up_proj" in sliding and
          "model.layers.2.mlp.gate.e_score_correction_bias" in sliding and
          not any("compressed_indexer" in n for n in sliding))
    dsa_sparse = set(ARGS.layer_weight_names(1))
    check("layer 1 = DSA + LatentMoE + engram",
          "model.layers.1.self_attn.compressed_indexer.query_projection.weight" in dsa_sparse and
          "model.layers.1.mlp.experts.down_proj" in dsa_sparse and
          "model.layers.1.engram_layer.multi_head_embedding.embedding.weight" in dsa_sparse)
    engram = set(ARGS.layer_weight_names(11))
    check("layer 12 (0-based 11) carries engram",
          "model.layers.11.engram_layer.lookup_per_head_norms.15.weight" in engram and
          "model.layers.11.engram_layer.key_projs.3.bias" in engram and
          "model.layers.10.engram_layer.lookup_table" not in
          set(ARGS.layer_weight_names(10)))
    dfly = ARGS.dfly_weight_names()
    check("dfly head names: 5 draft layers + fusion",
          len([n for n in dfly if n.startswith("model.dfly_layers.0.")]) == 15 and
          "model.dfly_layers.mtp_fusion.eh_proj.weight" in dfly and
          not any("hidden_correction" in n for n in dfly))  # release disables it


def test_a_number_past_the_float_range_is_refused_by_name():
    """A JSON whole number has no size limit: float() raised OverflowError out of
    from_dict, which is not this module's named refusal, so a config.json with a
    400-digit swiglu_limit ended in a traceback instead of naming the field."""
    for key in ("swiglu_limit", "routed_scaling_factor"):
        broken = json.loads(CONFIG.read_text())
        broken["text_config"][key] = 10 ** 400
        try:
            hy4.Hy4FlashConfig.from_dict(broken)
        except ValueError as e:
            check(f"{key} past the float range is refused by name", key in str(e), str(e)[:80])
        else:
            raise AssertionError(f"{key} past the float range was accepted")
    ok = json.loads(CONFIG.read_text())
    ok["text_config"]["swiglu_limit"] = 7
    cfg = hy4.Hy4FlashConfig.from_dict(ok)
    check("an integer inside the float range still parses", cfg.text_config.swiglu_limit == 7.0)
