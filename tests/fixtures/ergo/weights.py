"""Deterministic tiny Amazon Ergo weights in the released checkpoint layout, for the adapter test and its fixture generator.

Names, dtypes and axis order follow Amazon-FMR/Ergo-bf16 (experts stored [experts, in, out], router and shared expert
stored [in, out]) and Amazon-FMR/Ergo (MXFP4 experts [experts, out, in / 2] uint8, low nibble first, plus E8M0 block
scales [experts, out, in / 32]). Every expert weight is an exact MXFP4 value, so the bf16-layout and MXFP4 checkpoints
hold the same numbers and one reference run covers both. numpy RandomState keeps the stream stable across versions.
"""

import numpy as np

# Dimensions differ on purpose (moe 32, shared 96, dense 128) so a swapped axis cannot pass. Eight layers put a
# global layer (index 3 and 7) in each half of a two-stage pipeline split.
CONFIG = {
    "model_type": "ergo",
    "architectures": ["ErgoForCausalLM"],
    "vocab_size": 128,
    "hidden_size": 64,
    "num_hidden_layers": 8,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "first_dense_intermediate_size": 128,
    "num_dense_blocks": 1,
    "intermediate_size": 32,
    "moe_intermediate_size": 32,
    "shared_intermediate_size": 96,
    "num_experts": 8,
    "num_experts_per_tok": 2,
    "moe_routed_scaling_factor": 2.8284271247461903,
    "moe_routing_method": "sigmoid_topk",
    "moe_expert_output_rms_norm": True,
    "moe_latent_size": 0,
    "rms_norm_eps": 1e-12,
    "rope_theta": 1000000.0,
    "local_attention_window": 8,
    "global_attention_every_n_layers": 4,
    "global_attention_scale": None,
    "max_position_embeddings": 4096,
    "tie_word_embeddings": False,
    "pad_token_id": 0,
    "bos_token_id": 2,
    "eos_token_id": 1,
}
SEED = 0
IDS_COUNT = 24
FP4 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], np.float32)


def _experts(rng, e, out, inp):
    """Random MXFP4 codes and E8M0 scales [e, out, inp]; returns (dequantized fp32, packed uint8, scales uint8)."""
    codes = rng.randint(0, 16, size=(e, out, inp)).astype(np.uint8)
    scales = rng.randint(127 - 6, 127 - 3, size=(e, out, inp // 32)).astype(np.uint8)
    deq = FP4[codes] * np.repeat(np.exp2(scales.astype(np.float32) - 127), 32, axis=-1)
    packed = (codes[..., 0::2] | (codes[..., 1::2] << 4)).astype(np.uint8)
    return deq.astype(np.float32), packed, scales


def make_weights(cfg=CONFIG):
    """Return (bf16-layout state, MXFP4-layout state, ids). Both states hold numpy arrays under the checkpoint names."""
    rng = np.random.RandomState(SEED)
    h, v = cfg["hidden_size"], cfg["vocab_size"]
    hd, nh, nkv = cfg["head_dim"], cfg["num_attention_heads"], cfg["num_key_value_heads"]
    e, mi, si, di = cfg["num_experts"], cfg["moe_intermediate_size"], cfg["shared_intermediate_size"], cfg[
        "first_dense_intermediate_size"
    ]

    def normal(*shape, std=0.08):
        return (rng.standard_normal(shape) * std).astype(np.float32)

    def around_one(*shape):
        return (1.0 + rng.standard_normal(shape) * 0.1).astype(np.float32)

    dense = {"tok_embeddings.weight": normal(v, h, std=1.0), "norm.weight": around_one(h), "output.weight": normal(v, h)}
    packed = {}
    for n in range(cfg["num_hidden_layers"]):
        p = f"layers.{n}."
        dense.update(
            {
                p + "attention.wqkv.weight": normal((nh + 2 * nkv) * hd, h, std=0.15),
                p + "attention.wo.weight": normal(h, nh * hd),
                p + "attention.q_norm.weight": around_one(hd),
                p + "attention.k_norm.weight": around_one(hd),
                p + "attention_norm.weight": around_one(h),
                p + "ffn_norm.weight": around_one(h),
                p + "post_attention_norm.weight": around_one(h),
                p + "post_ffn_norm.weight": around_one(h),
                p + "post_attention_residual.scale": normal(h, std=1.0),
                p + "post_ffn_residual.scale": normal(h, std=1.0),
            }
        )
        if n < cfg["num_dense_blocks"]:
            dense[p + "feed_forward.up.weight"] = normal(di, h)
            dense[p + "feed_forward.down.weight"] = normal(h, di)
            continue
        up, up_q, up_s = _experts(rng, e, mi, h)
        down, down_q, down_s = _experts(rng, e, h, mi)
        dense.update(
            {
                p + "feed_forward.gate_kernel": normal(h, e, std=0.3),
                p + "feed_forward.router_bias": normal(e, std=0.1),
                p + "feed_forward.expert_output_norm.scale": around_one(e, h),
                p + "feed_forward.shared_up_proj": normal(h, si),
                p + "feed_forward.shared_down_proj": normal(si, h),
                p + "feed_forward.shared_expert_output_norm.scale": around_one(h),
                # Ergo-bf16 stores the experts as [experts, in, out].
                p + "feed_forward.up_proj": np.ascontiguousarray(up.transpose(0, 2, 1)),
                p + "feed_forward.down_proj": np.ascontiguousarray(down.transpose(0, 2, 1)),
            }
        )
        packed.update(
            {
                p + "feed_forward.up_proj": up_q,
                p + "feed_forward.up_proj_scale": up_s,
                p + "feed_forward.down_proj": down_q,
                p + "feed_forward.down_proj_scale": down_s,
            }
        )
    mxfp4 = {k: a for k, a in dense.items() if k not in packed}
    mxfp4.update(packed)
    ids = rng.randint(3, v, size=(IDS_COUNT,)).astype(np.int64)
    return dense, mxfp4, ids


# E4M3 bytes of the sixteen FP4 values: every MXFP4 code is exact in MXFP8 under the same block scale.
_FP4_AS_E4M3 = np.array([0x00, 0x30, 0x38, 0x3C, 0x40, 0x44, 0x48, 0x4C] * 2, np.uint8) | np.repeat([0, 0x80], 8).astype(
    np.uint8
)


def to_mxfp8(mxfp4):
    """The Ergo-mxfp8 layout of an MXFP4 state: experts [experts, out, in] as E4M3 bytes, the same E8M0 scales."""
    out = dict(mxfp4)
    for key in [k for k in mxfp4 if f"{k}_scale" in mxfp4]:
        packed = mxfp4[key]
        codes = np.stack([packed & 15, packed >> 4], axis=-1).reshape(*packed.shape[:-1], -1)
        out[key] = _FP4_AS_E4M3[codes]
    return out


def write_safetensors(path, state, f8_keys=()):
    """Write numpy arrays as safetensors, tagging f8_keys F8_E4M3 the way the Ergo-mxfp8 shards do."""
    import json
    import struct

    names = {np.dtype(np.float32): "F32", np.dtype(np.uint8): "U8", np.dtype(np.int64): "I64"}
    header, blobs, offset = {}, [], 0
    for key, array in state.items():
        data = np.ascontiguousarray(array).tobytes()
        dtype = "F8_E4M3" if key in f8_keys else names[array.dtype]
        header[key] = {"dtype": dtype, "shape": list(array.shape), "data_offsets": [offset, offset + len(data)]}
        blobs.append(data)
        offset += len(data)
    raw = json.dumps(header).encode()
    raw += b" " * (-len(raw) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(raw)) + raw + b"".join(blobs))


def write_checkpoint(directory, state, quant_method, f8_keys=()):
    """A release-style checkpoint directory: one shard per layer plus one for the rest, an index, and the config."""
    import json
    from pathlib import Path

    directory = Path(directory)
    shards = {}
    for key, value in state.items():
        name = "model-%05d.safetensors" % (int(key.split(".")[1]) + 1 if key.startswith("layers.") else 0)
        shards.setdefault(name, {})[key] = value
    for name, part in shards.items():
        write_safetensors(str(directory / name), part, {k for k in f8_keys if k in part})
    index = {"metadata": {"total_size": sum(v.nbytes for v in state.values())},
             "weight_map": {k: n for n, part in shards.items() for k in part}}
    (directory / "model.safetensors.index.json").write_text(json.dumps(index))
    (directory / "config.json").write_text(json.dumps({**CONFIG, "quantization_config": {"quant_method": quant_method}}))
    return directory


# Ergo's chat format (Label<ctrl0>text<ctrl100>, turns joined by a newline, every assistant turn opens with its
# reasoning block) reduced to what the tests send: no tools, no default system prompt.
CHAT_TEMPLATE = (
    "{%- set labels = {'system': 'System', 'user': 'User', 'assistant': 'Assistant'} -%}"
    "{%- for m in messages -%}"
    "{{- ('\\n' if not loop.first else '') ~ labels[m.role] ~ '<ctrl0>' -}}"
    "{%- if m.role == 'assistant' -%}{{- '<ctrl1><ctrl2>' -}}{%- endif -%}"
    "{{- m.content ~ '<ctrl100>' -}}"
    "{%- endfor -%}"
    "{%- if add_generation_prompt -%}{{- '\\nAssistant<ctrl0><ctrl1>' -}}"
    "{%- if enable_thinking is defined and not enable_thinking -%}{{- '<ctrl2>' -}}{%- endif -%}{%- endif -%}"
)
SPECIAL = ["<pad>", "<eos>", "<bos>", "<unk>", "System", "User", "Assistant", "<ctrl0>", "<ctrl1>", "<ctrl2>", "<ctrl100>"]


def write_tokenizer(directory):
    """A word-level tokenizer over the CONFIG vocabulary with Ergo's control tokens at their real roles: <ctrl100>
    (id 10 here, 248 in the release) closes a turn and stops generation like <eos>, as the release's
    generation_config.json says. The words are t11 ... t127."""
    import json
    from pathlib import Path

    from tokenizers import AddedToken, Tokenizer, models, pre_tokenizers

    directory = Path(directory)
    vocab = {token: i for i, token in enumerate(SPECIAL)}
    vocab.update({f"t{i}": i for i in range(len(SPECIAL), CONFIG["vocab_size"])})
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.add_special_tokens([AddedToken(t, special=True) for t in SPECIAL if t.startswith("<")])
    tok.save(str(directory / "tokenizer.json"))
    (directory / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "PreTrainedTokenizerFast", "bos_token": "<bos>", "eos_token": "<ctrl100>",
        "unk_token": "<unk>", "pad_token": "<pad>"}))
    (directory / "chat_template.jinja").write_text(CHAT_TEMPLATE)
    (directory / "generation_config.json").write_text(json.dumps({"eos_token_id": [1, 10]}))
    return directory
