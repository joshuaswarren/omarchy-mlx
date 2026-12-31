#!/usr/bin/env python3
"""The load-and-32-token CPU check for the vendored inkling2_loop support
(omarchy-mlx w7g/inkling2-loop, mlx-lm PR 2086 vendored):
- the model_type registration resolves (inkling2_loop -> the inkling2 classes),
- a MICRO Inkling2LoopForConditionalGeneration (the real 24-layer / 48-visit
  loop structure at tiny dims, float32, no quantization) runs a 32-token
  greedy generation on CPU.
Skipped with a clear message when the vendored patch is not applied (the
model_type registration missing = the patch not applied)."""
import pytest

mlx_lm = pytest.importorskip("mlx_lm")
mx = pytest.importorskip("mlx.core")
import mlx.core as mx


def micro_text_config(**overrides):
    """The vendored text_config at tiny dims — the same field set the real
    checkpoint config carries (24 layers -> 20 local + 4 unique core layers
    x3 passes = the 48-visit loop). Overrides let the G24 harness size the
    routed-expert banks to the 128-wide tiles STQ-4 packs natively; the
    defaults stay byte-identical for every other caller."""
    return {
        "hidden_size": 64,
        "num_hidden_layers": 24,
        "vocab_size": 128,
        "unpadded_vocab_size": 128,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "swa_num_attention_heads": 4,
        "swa_num_key_value_heads": 2,
        "swa_head_dim": 16,
        "sliding_window_size": 64,
        "local_layer_ids": [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22],
        "d_rel": 4,
        "rel_extent": 32,
        "log_scaling_n_floor": 8192,
        "log_scaling_alpha": 0.1,
        "rms_norm_eps": 1e-06,
        "qk_l2_clip_threshold": 22.627,
        "rel_l2_clip_threshold": 8.0,
        "sconv_kernel_size": 4,
        "n_layers_per_attn_res_block": 6,
        "n_routed_experts": 8,
        "num_experts_per_tok": 2,
        "intermediate_size": 128,
        "mlp_gate_softcap": 4.0,
        "mlp_up_softcap": 25.0,
        "route_scale": 8.0,
        "final_logit_softcapping": 30.0,
        "loop_config": {
            "core_start": 6,
            "core_end": 18,
            "num_passes": 3,
            "gate_rank": 16,
            "is_varloop": False,
        },
        **overrides,
    }


def micro_model_args(**overrides):
    from mlx_lm.models import inkling2

    return inkling2.ModelArgs.from_dict(
        {
            "model_type": "inkling2_loop",
            "architectures": ["Inkling2LoopForConditionalGeneration"],
            "text_config": micro_text_config(**overrides),
        }
    )


def test_inkling2_registered():
    from mlx_lm.models import inkling2

    # the PR 2086 package exports Model (the lm_head wrapper) — the config
    # architectures name Inkling2LoopForConditionalGeneration, but the mlx_lm
    # class is Model per the PR's model.py.
    assert hasattr(inkling2, "Model")
    assert hasattr(inkling2, "ModelArgs")


def test_inkling2_32_token_cpu_generation():
    from mlx_lm.generate import generate_step
    from mlx_lm.models import inkling2

    if getattr(inkling2, "Model", None) is None:
        pytest.skip("the vendored inkling2 model classes are not applied")
    model = inkling2.Model(micro_model_args())
    model.eval()
    mx.set_default_device(mx.cpu)
    out = [int(y) for y, _ in generate_step(mx.array([1, 2, 3, 4, 5]), model, max_tokens=32)]
    assert len(out) == 32
    assert all(isinstance(v, int) for v in out)


def test_inkling2_message_gate_up_weights_are_row_contiguous():
    """A strided view here costs two weight copies per message gate per token on the GPU."""
    checkpoint = pytest.importorskip("mlx_lm.models.inkling2.checkpoint")
    rank, hidden = 2, 3
    fused = mx.arange(rank * 2 * hidden, dtype=mx.float32).reshape(rank, 2 * hidden)
    message, forget = checkpoint._message_gate_up(fused, hidden)
    mx.eval(message, forget)
    assert message.tolist() == [[0, 6], [1, 7], [2, 8]]
    assert forget.tolist() == [[3, 9], [4, 10], [5, 11]]
    assert memoryview(message).c_contiguous
    assert memoryview(forget).c_contiguous
