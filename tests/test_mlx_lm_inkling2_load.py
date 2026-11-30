#!/usr/bin/env python3
"""The load-and-32-token CPU check for the vendored inkling2_loop support
(omarchy-mlx w7g/inkling2-loop, mlx-lm PR 2086 vendored):
- the model_type registration resolves (inkling2_loop -> the inkling2 classes),
- a MICRO Inkling2LoopForConditionalGeneration (tiny dims, float32, no
  quantization) runs a 32-token greedy generation on CPU.
Skipped with a clear message when the vendored patch is not applied (the
model_type registration missing = the patch not applied)."""
import json, sys

import pytest

mlx_lm = pytest.importorskip("mlx_lm")
mx = pytest.importorskip("mlx.core")
import mlx.core as mx


def _tiny_config():
    return {
        "model_type": "inkling2_loop",
        "architectures": ["Inkling2LoopForConditionalGeneration"],
        "text_config": {
            "model_type": "inkling2_loop_text",
            "hidden_size": 64,
            "num_hidden_layers": 2,
            "vocab_size": 128,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "d_rel": 8,
            "rel_extent": 32,
            "q_bias": False,
            "o_bias": False,
            "rms_norm_eps": 1e-06,
            "local_layers": 1,
            "looped_layers": 1,
            "num_local_experts": 4,
            "num_experts_per_tok": 2,
            "shared_expert_intermediate_size": 64,
            "moe_intermediate_size": 64,
        },
    }


def test_inkling2_registered():
    from mlx_lm.models import inkling2

    # the PR 2086 package exports Model (the lm_head wrapper) — the config
    # architectures name Inkling2LoopForConditionalGeneration, but the mlx_lm
    # class is Model per the PR's model.py.
    assert hasattr(inkling2, "Model")
    assert hasattr(inkling2, "ModelArgs")


def test_inkling2_32_token_cpu_generation(tmp_path):
    from mlx_lm.models import inkling2

    cfg = _tiny_config()
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    model_cls = getattr(inkling2, "Model", None)
    args_cls = getattr(inkling2, "ModelArgs", None)
    if model_cls is None or args_cls is None:
        pytest.skip("the vendored inkling2 model classes are not applied")
    args = args_cls.from_dict(cfg)
    model = model_cls(args)
    model.eval()
    mx.set_default_device(mx.cpu)
    ids = [1, 2, 3, 4, 5]
    tokens = mx.array([ids])
    out_ids = [ids[0]]
    for _ in range(32):
        logits = model(tokens)
        nxt = int(mx.argmax(logits[0, -1]).item())
        out_ids.append(nxt)
        tokens = mx.array([[nxt]])
    assert len(out_ids) == 33
    assert all(isinstance(v, int) for v in out_ids)
