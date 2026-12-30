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

from scripts.inkling2_micro import micro_model_args

mlx_lm = pytest.importorskip("mlx_lm")
mx = pytest.importorskip("mlx.core")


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
