#!/usr/bin/env python3
"""The draft+verify identity check for the vendored DSpark MTP head
(omarchy-mlx wAX/ink-mtp): a random-weight inkling2 model with the real
24-layer / 48-visit loop structure (tiny dims, float32) and a random MTP
module. mtp_generate_step must emit the same tokens as plain greedy
generate_step — that exercises the residual-tap capture hooks, the conv
window stash and rewind, the KV trim and the draft loop without a
checkpoint. An oracle draft (returns the true continuation) additionally
exercises the accept paths. Skipped when the vendored patch is not applied."""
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


def test_mtp_cached_ctx_kv_matches_uncached():
    """Cached per-layer context KV + mx.fast.rope matches direct uncached MTPAttention."""
    from mlx_lm.models.inkling2.mtp import _mix_rmsnorm

    model, args = _micro_model()
    mtp = _attach_micro_mtp(model, args)
    mtp.attach(model, args.text, fold_dtype="f32")
    mx.eval(mtp.parameters(), mtp._fuse_alpha, mtp._fold_weight, mtp._fold_bias)

    taps = mx.random.normal((10, 4, 64))
    pos = mx.arange(10, dtype=mx.int32)
    mtp.reset()
    mtp.observe(taps[:6], pos[:6], start_pos=0)
    mtp.observe(taps[6:], pos[6:], start_pos=6)
    mtp.stage_f_rnn(taps[-1])

    # Compare layer 0 attention output: cached_kv vs raw ctx
    layer0 = mtp.layers[0]
    x = mx.random.normal((1, 8, 64))
    blk_pos = 10 + mx.arange(8, dtype=mx.int32)
    out_cached = layer0.self_attn(
        x,
        ctx_positions=pos,
        blk_positions=blk_pos,
        window=mtp.args.sliding_window_size,
        cached_kv=(mtp._ctx_k[0], mtp._ctx_v[0]),
        anchor_pos=10,
    )
    ctx_raw = _mix_rmsnorm(
        taps, mtp._fuse_alpha[0], layer0.dflare_norm.weight, mtp.args.rms_norm_eps
    ).astype(x.dtype)
    out_raw = layer0.self_attn(
        x,
        ctx=ctx_raw,
        ctx_positions=pos,
        blk_positions=blk_pos,
        window=mtp.args.sliding_window_size,
    )
    max_diff = float(mx.max(mx.abs(out_cached - out_raw)).item())
    assert max_diff < 1e-4, f"cached ctx KV drifted from uncached: max_diff={max_diff}"

    # Also verify precomputed MarkovHead matches direct step()
    h = mx.random.normal((1, 7, 64))
    f_rnn = mx.random.normal((1, 64))
    w_se_t, hf_proj = mtp.markov_head.precompute_hf(h, f_rnn)
    st_a = mx.zeros((1, mtp.markov_head.markov_rank), mx.float32)
    st_b = mx.zeros((1, mtp.markov_head.markov_rank), mx.float32)
    prev = mx.array([3], mx.uint32)
    for s in range(7):
        st_a, out_a = mtp.markov_head.step(st_a, prev, h[:, s], f_rnn)
        st_b, out_b = mtp.markov_head.step_precomputed(st_b, prev, w_se_t, hf_proj[:, s])
        assert float(mx.max(mx.abs(out_a - out_b)).item()) < 1e-4
        assert float(mx.max(mx.abs(st_a - st_b)).item()) < 1e-4
        prev = mx.array([(s + 5) % 64], mx.uint32)


def test_mtp_rotating_kv_rewind_past_window():
    """RotatingKVCache rewind past sliding_window_size keeps strict temporal order."""
    from mlx_lm.generate import generate_step
    from mlx_lm.models.inkling2.config import ModelArgs
    from mlx_lm.models.inkling2.model import Model
    from mlx_lm.models.inkling2.mtp import Inkling2MTP, MTPArgs, mtp_generate_step

    mx.random.seed(11)
    text = dict(
        hidden_size=32,
        num_hidden_layers=24,
        vocab_size=64,
        unpadded_vocab_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        swa_head_dim=8,
        sliding_window_size=12,
        local_layer_ids=[0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22],
        d_rel=4,
        rel_extent=16,
        log_scaling_n_floor=8192,
        log_scaling_alpha=0.1,
        rms_norm_eps=1e-6,
        qk_l2_clip_threshold=22.627,
        rel_l2_clip_threshold=8.0,
        sconv_kernel_size=4,
        n_layers_per_attn_res_block=6,
        n_routed_experts=4,
        num_experts_per_tok=2,
        intermediate_size=64,
        mlp_gate_softcap=4.0,
        mlp_up_softcap=25.0,
        route_scale=8.0,
        final_logit_softcapping=30.0,
        loop_config={
            "core_start": 6,
            "core_end": 18,
            "num_passes": 3,
            "gate_rank": 8,
            "is_varloop": False,
        },
    )
    args = ModelArgs(model_type="inkling2", text_config=text, vision_config=None)
    model = Model(args)
    mx.eval(model.parameters())
    mtp_args = MTPArgs(
        hidden_size=32,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        intermediate_size=64,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        q_bias=False,
        o_bias=False,
        local_layer_ids=[0, 2],
        sliding_window_size=12,
        block_size=8,
        markov_rank=16,
        markov_head_type="rnn_hidden",
        target_layer_ids=[5, 23, 41, 48],
    )
    mtp = Inkling2MTP(mtp_args, 64)
    mtp.attach(model, args.text, fold_dtype="bf16")
    model.mtp = mtp
    mx.eval(mtp.parameters())

    prompt = mx.array([1, 5, 9, 13, 42, 7, 3, 2, 4, 6, 8, 10, 11, 12], dtype=mx.uint32)
    full_greedy = [int(y) for y, _ in generate_step(prompt, model, max_tokens=22)]

    # Run MTP for 14 tokens (past sliding_window_size=12) using an explicit cache,
    # then verify every RotatingKVCache has _idx == keys.shape[2] and clean continuation.
    cache = model.make_cache()
    mtp_part = [
        int(y)
        for y, _, _ in mtp_generate_step(
            prompt, model, max_tokens=14, prompt_cache=cache
        )
    ]
    assert mtp_part == full_greedy[:14]
    for entry in cache:
        kv = entry[0]
        if hasattr(kv, "max_size") and kv.offset > kv.max_size:
            assert kv._idx == kv.keys.shape[2]

    # Continuing with plain L=1 decode on the rewound cache must match plain greedy.
    cont = []
    cur = mx.array([[mtp_part[-1]]], dtype=mx.uint32)
    for _ in range(8):
        logits = model(cur, cache=cache)
        nxt = int(mx.argmax(logits[0, -1], axis=-1).item())
        cont.append(nxt)
        cur = mx.array([[nxt]], dtype=mx.uint32)
    assert cont == full_greedy[14:22]


def test_mtp_fold_modes_num_draft_and_min_p():
    """bf16/q8/q4 folded head, num_draft_tokens, draft_min_p, and default_device stream."""
    import inspect
    from mlx_lm.models.inkling2 import mtp as mtp_mod

    src = inspect.getsource(mtp_mod.mtp_generate_step)
    assert "mx.stream(mx.default_device())" in src
    assert "mx.stream(mx.cpu)" not in src

    model, args = _micro_model()
    mtp_args = mtp_mod.MTPArgs(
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
        markov_rank=64,
        markov_head_type="rnn_hidden",
        target_layer_ids=[5, 23, 41, 48],
    )
    greedy = _greedy_ids(model, 12)
    prompt = mx.array(PROMPT, dtype=mx.uint32)

    for mode, qbits, nd, mp in (
        ("bf16", 0, 4, None),
        ("q8", 0, 7, 0.1),
        ("q4", 0, 5, None),
        ("q4", 8, 5, None),
        ("q4", 4, 5, None),
    ):
        mtp = mtp_mod.Inkling2MTP(mtp_args, args.text.vocab_size)
        mtp.attach(model, args.text, fold_dtype=mode, quant_bits=qbits)
        if qbits > 0:
            import mlx.nn as nn

            assert isinstance(mtp.layers[0].self_attn.q_proj, nn.QuantizedLinear)
        model.mtp = mtp
        mx.eval(mtp.parameters())
        toks = [
            int(y)
            for y, _, _ in mtp_mod.mtp_generate_step(
                prompt,
                model,
                max_tokens=12,
                num_draft_tokens=nd,
                draft_min_p=mp,
            )
        ]
        assert toks == greedy, f"mismatch for mode={mode}, qbits={qbits}, nd={nd}, mp={mp}"


def test_mtp_row_sdpa_verify_matches_single_token_bf16():
    """Verify L=2..16 per-row fused SDPA matches L=1 decode bit-for-bit in bf16."""
    from mlx_lm.models.cache import RotatingKVCache

    model, args = _micro_model()
    attn = model.model.language_model.layers[0].self_attn
    attn.eval()

    H, Hkv, D, R = (
        args.text.swa_num_attention_heads,
        args.text.swa_num_key_value_heads,
        args.text.swa_head_dim,
        args.text.rel_extent,
    )
    prefix_len, verify_len = 12, 4
    k_pre = mx.random.normal((1, Hkv, prefix_len, D)).astype(mx.bfloat16)
    v_pre = mx.random.normal((1, Hkv, prefix_len, D)).astype(mx.bfloat16)
    q_ver = mx.random.normal((1, H, verify_len, D)).astype(mx.bfloat16)
    k_ver = mx.random.normal((1, Hkv, verify_len, D)).astype(mx.bfloat16)
    v_ver = mx.random.normal((1, Hkv, verify_len, D)).astype(mx.bfloat16)
    rel_ver = mx.random.normal((1, verify_len, H, R)).astype(mx.bfloat16)
    sinks_ver = mx.random.normal((1, verify_len, H)).astype(mx.bfloat16)
    mx.eval(k_pre, v_pre, q_ver, k_ver, v_ver, rel_ver, sinks_ver)

    # Step-by-step L=1 decode reference
    c1 = RotatingKVCache(max_size=args.text.sliding_window_size)
    c1.update_and_fetch(k_pre, v_pre)
    outs_l1 = []
    for i in range(verify_len):
        k_all, v_all = c1.update_and_fetch(
            k_ver[:, :, i : i + 1, :], v_ver[:, :, i : i + 1, :]
        )
        o_i = attn._attention(
            q_ver[:, :, i : i + 1, :],
            k_all,
            v_all,
            rel_ver[:, i : i + 1, :, :],
            sinks_ver[:, i : i + 1, :],
            c1,
        )
        outs_l1.append(o_i)
    ref = mx.concatenate(outs_l1, axis=1)

    # Batched L=4 verify using per-row fused SDPA
    c4 = RotatingKVCache(max_size=args.text.sliding_window_size)
    c4.update_and_fetch(k_pre, v_pre)
    k_all, v_all = c4.update_and_fetch(k_ver, v_ver)
    got = attn._attention(q_ver, k_all, v_all, rel_ver, sinks_ver, c4)
    mx.eval(ref, got)
    assert mx.array_equal(ref, got), (
        f"max_abs={float(mx.max(mx.abs(ref.astype(mx.float32) - got.astype(mx.float32))).item())}"
    )
