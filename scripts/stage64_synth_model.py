#!/usr/bin/env python3
"""Build a tiny random-init qwen3_5 model with #2643 stage64-eligible shapes.

The stage64 gate needs head_dim=256, affine KV8 group=64, and GQA 8:1
(heads/kv_heads == 8). No small dense model in the Qwen3.5/3.8 family has
that ratio, so this script synthesizes one: 4 full-attention layers
(full_attention_interval=1), hq=16, hkv=2, head_dim=256, random weights.
Attention kernel time is shape-driven, not weight-driven, so decode ABBA
on this model measures the same kernels a real eligible model would.

Tokenizer and generation config are copied from a real snapshot so
bench_decode can tokenize prompts; vocab_size is taken from that
snapshot's config to keep token ids in range.

Usage (scratch venv with the #2643 diag wheel):
    python3 scripts/stage64_synth_model.py --out /path/to/synth-model
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

TOKENIZER_FILES = [
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "generation_config.json",
    "chat_template.jinja",
    "tokenizer.model",
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--tokenizer-src",
        default="nvythong/Qwen3.8-2B-Distill-mlx-4Bit",
        help="HF repo to copy tokenizer/generation files and vocab_size from",
    )
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--hidden", type=int, default=2048)
    ap.add_argument("--intermediate", type=int, default=2048)
    ap.add_argument("--max-pos", type=int, default=4096)
    args = ap.parse_args()

    import mlx.core as mx
    from huggingface_hub import snapshot_download
    from mlx_lm.models.qwen3_5 import Model, ModelArgs

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    src = Path(
        snapshot_download(args.tokenizer_src, allow_patterns=TOKENIZER_FILES + ["config.json"])
    )
    src_cfg = json.loads((src / "config.json").read_text())
    vocab = int(src_cfg.get("text_config", src_cfg).get("vocab_size", 151936))

    text_config = {
        "model_type": "qwen3_5_text",
        "hidden_size": args.hidden,
        "intermediate_size": args.intermediate,
        "num_hidden_layers": args.layers,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "full_attention_interval": 1,
        "vocab_size": vocab,
        "max_position_embeddings": args.max_pos,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": True,
        "attention_bias": False,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 16,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "rope_parameters": {
            "type": "default",
            "mrope_section": [11, 11, 10],
            "rope_theta": 100000,
            "partial_rotary_factor": 0.25,
        },
    }
    cfg = {"model_type": "qwen3_5", "text_config": text_config}

    model = Model(ModelArgs.from_dict(cfg))
    mx.eval(model.parameters())
    model.save_weights(str(out / "model.safetensors"))
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    for name in TOKENIZER_FILES:
        f = src / name
        if f.is_file():
            shutil.copy2(f, out / name)

    # Round-trip check: the dir must load through the normal path.
    from mlx_lm.utils import load

    load_model, tokenizer = load(str(out))
    print(f"SYNTH_OK {out} vocab={vocab} params_loaded", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
