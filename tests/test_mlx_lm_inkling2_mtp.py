#!/usr/bin/env python3
"""The draft+verify identity check for the vendored DSpark MTP head
(omarchy-mlx wAX/ink-mtp): a random-weight inkling2 model with the real
24-layer / 48-visit loop structure (tiny dims, float32) and a random MTP
module. mtp_generate_step must emit the same tokens as plain greedy
generate_step — that exercises the residual-tap capture hooks, the conv
window stash and rewind, the KV trim and the draft loop without a
checkpoint. An oracle draft (returns the true continuation) additionally
exercises the accept paths. Skipped when the vendored patch is not applied."""
import mlx.core as mx
import pytest

mlx_lm = pytest.importorskip("mlx_lm")
mx = pytest.importorskip("mlx.core")
import mlx.core as mx

mx.random.seed(7)

PROMPT = [1, 5, 9, 13, 42, 7, 3]
MAX_TOKENS = 32


def _micro_model():
    from mlx_lm.models.inkling2.config import ModelArgs
    from mlx_lm.models.inkling2.model import Model

    text = dict(
        hidden_size=64,
        num_hidden_layers=24,
        vocab_size=128,
        unpadded_vocab_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        swa_head_dim=16,
        sliding_window_size=64,
        local_layer_ids=[0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22],
        d_rel=4,
        rel_extent=32,
        log_scaling_n_floor=8192,
        log_scaling_alpha=0.1,
        rms_norm_eps=1e-6,
        qk_l2_clip_threshold=22.627,
        rel_l2_clip_threshold=8.0,
        sconv_kernel_size=4,
        n_layers_per_attn_res_block=6,
        n_routed_experts=8,
        num_experts_per_tok=2,
        intermediate_size=128,
        mlp_gate_softcap=4.0,
        mlp_up_softcap=25.0,
        route_scale=8.0,
        final_logit_softcapping=30.0,
        loop_config={
            "core_start": 6,
            "core_end": 18,
            "num_passes": 3,
            "gate_rank": 16,
            "is_varloop": False,
        },
    )
    args = ModelArgs(model_type="inkling2", text_config=text, vision_config=None)
    model = Model(args)
    mx.eval(model.parameters())
    return model, args


def _attach_micro_mtp(model, args):
    from mlx_lm.models.inkling2.mtp import Inkling2MTP, MTPArgs

    mtp_args = MTPArgs(
        hidden_size=64,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        intermediate_size=128,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        q_bias=False,
        o_bias=False,
        local_layer_ids=[0, 2],
        sliding_window_size=64,
        block_size=8,
        markov_rank=32,
        markov_head_type="rnn_hidden",
        target_layer_ids=[5, 23, 41, 48],
    )
    mtp = Inkling2MTP(mtp_args, args.text.vocab_size)
    mtp.attach(model, args.text)
    model.mtp = mtp
    mx.eval(mtp.parameters())
    return mtp


def _greedy_ids(model, n):
    from mlx_lm.generate import generate_step

    prompt = mx.array(PROMPT, dtype=mx.uint32)
    return [int(y) for y, _ in generate_step(prompt, model, max_tokens=n)]


def _mtp_ids(model, n):
    from mlx_lm.models.inkling2.mtp import mtp_generate_step

    prompt = mx.array(PROMPT, dtype=mx.uint32)
    toks, from_draft = [], 0
    for y, _lp, fd in mtp_generate_step(prompt, model, max_tokens=n):
        toks.append(int(y))
        from_draft += int(fd)
    return toks, from_draft


def test_mtp_generate_identical_to_greedy():
    model, args = _micro_model()
    _attach_micro_mtp(model, args)
    greedy = _greedy_ids(model, MAX_TOKENS)
    toks, _ = _mtp_ids(model, MAX_TOKENS)
    assert toks == greedy


def test_mtp_oracle_draft_accept_path():
    model, args = _micro_model()
    mtp = _attach_micro_mtp(model, args)
    greedy = _greedy_ids(model, MAX_TOKENS)
    model.mtp.reset()
    seq, plen = list(greedy), len(PROMPT)

    def oracle_draft(anchor, anchor_pos):
        i = anchor_pos - plen + 1
        return seq[i : i + 8]

    mtp.draft = oracle_draft
    toks, from_draft = _mtp_ids(model, MAX_TOKENS)
    assert toks == greedy
    assert from_draft > 0
