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


@pytest.fixture(autouse=True)
def _rounds_only(monkeypatch):
    """The plain-decode gate decides from wall time; these tests check the draft and verify path, so it is
    off unless a test turns it on."""
    monkeypatch.setenv("MLX_OMARCHY_MTP_GATE", "0")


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


@pytest.mark.parametrize("kind", ["mtp", "dflash2"])
def test_expert_io_prunes_before_target_and_preserves_greedy(kind, monkeypatch, tmp_path):
    from mlx_lm.models.inkling2.mtp import mtp_generate_step
    from omarchy_mlx.lumi_expert_cache import (
        DraftExpertPlanner, InclusiveExpertCache, SafetensorsExpertSource, discover_ergo_bindings,
    )
    from tests.test_lumi_expert_cache import _make_ergo_mxfp4_checkpoint

    model, args = _micro_model()
    greedy = _greedy_ids(model, 8)
    prompt = mx.array(PROMPT, dtype=mx.uint32)
    if kind == "mtp":
        _attach_micro_mtp(model, args)
        monkeypatch.setenv("MLX_OMARCHY_MTP_ADAPT", "0")
        generate = mtp_generate_step
        extra = {}
    else:
        from mlx_lm.models.inkling2.dflash2 import Inkling2DFlash2, dflash2_generate_step

        if mx.default_device() == mx.cpu:
            monkeypatch.setenv("MLX_OMARCHY_DFLASH2_KERNELS", "0")
        head = Inkling2DFlash2(dict(
            hidden_size=64, num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
            head_dim=16, intermediate_size=128, rms_norm_eps=1e-6, sliding_window=64,
            vocab_size=128, rope_parameters={"rope_theta": 10000.0},
            dflash_config=dict(block_size=4, target_layer_ids=[5, 23, 41, 48], mask_token_id=5,
                               conv_kernel_size=2, conv_group_size=16, selector_rank=8, selector_top_k=4),
        ))
        generate = dflash2_generate_step
        extra = dict(dflash=head, gate=False)

    _make_ergo_mxfp4_checkpoint(tmp_path, n_layers=1)
    source = SafetensorsExpertSource(tmp_path, discover_ergo_bindings(tmp_path, [0]))
    cache = InclusiveExpertCache(source, gpu_slots=1, host_slots=2, force_pread=True)
    widths = []
    forward = type(model).__call__

    def counted(self, inputs, *a, **k):
        widths.append(inputs.shape[1])
        return forward(self, inputs, *a, **k)

    monkeypatch.setattr(type(model), "__call__", counted)
    try:
        for budget in (0, source.row_bytes):
            widths.clear()
            policy = DraftExpertPlanner(
                cache, {tok: [(0, 1)] for tok in range(128)},
                bytes_per_token=4 * source.row_bytes, max_bytes=budget,
            )
            ids = [int(y) for y, _, _ in generate(prompt, model, max_tokens=8, expert_io=policy, **extra)]
            assert ids == greedy
            assert any(w > 1 for w in widths[2:]) == bool(budget)
    finally:
        cache.close()
    assert cache.resident_host_keys() == [(0, 1)]


def test_mtp_prefill_splits_the_prompt_where_generate_step_does(monkeypatch):
    """With an automatic chunk size, MTP prefill takes generate_step's chunk schedule, so both caches carry the
    same bits; the CPU backend picks 2048 either way, so the test forces a small automatic chunk."""
    import importlib

    from mlx_lm.models.inkling2.mtp import mtp_generate_step

    gen = importlib.import_module("mlx_lm.generate")
    monkeypatch.setattr(gen, "_omarchy_prefill_step", lambda requested, context, headroom: requested or 3)
    model, args = _micro_model()
    _attach_micro_mtp(model, args)
    rows = []
    forward = type(model).__call__

    def counted(self, inputs, *a, **k):
        rows.append(int(inputs.shape[1]))
        return forward(self, inputs, *a, **k)

    monkeypatch.setattr(type(model), "__call__", counted)
    prompt = mx.array(PROMPT, dtype=mx.uint32)
    next(gen.generate_step(prompt, model, max_tokens=1))
    plain = [n for n in rows if n > 1]
    rows.clear()
    next(mtp_generate_step(prompt, model, max_tokens=1))
    assert [n for n in rows if n > 1] == plain == [3, 3]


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
        ctx_len=mtp._ctx_len,  # the ring buffers carry spare capacity past the context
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


def test_mtp_fused_conv_multi_round_rewind_identical_to_greedy(monkeypatch):
    """Multi-round MTP verify with all four BF16 fused conv paths active must
    preserve full (K-1+L) rewind windows, survive consecutive rejected rounds,
    and emit tokens identical to plain greedy L=1 decode."""
    from mlx_lm.models.inkling2 import mtp as mtp_mod

    # Wrap real mx.fast.inkling_* ops when present (Omarchy wheels) or install
    # exact-contract stubs returning only the trailing (K-1)-row next state
    # (matching the Vulkan kernel output contract on CPU-only CI runners).
    call_counts = {
        "inkling_short_conv": 0,
        "inkling_dyn_short_conv": 0,
        "inkling_post_attn_conv_norm": 0,
        "inkling_post_mlp_conv_res": 0,
    }
    l_gt1_counts = {k: 0 for k in call_counts}

    def _ref_short_conv(state, x, weight, inv_scale):
        K = weight.shape[1]
        L = x.shape[1]
        win = mx.concatenate([state, x], axis=1)
        c = mx.conv1d(win.astype(weight.dtype), weight, groups=weight.shape[0])
        out = ((c.astype(mx.float32) + x.astype(mx.float32)) * inv_scale).astype(
            x.dtype
        )
        # Fused kernel returns only the trailing (K-1)-row next state.
        new_state = win[:, L : L + K - 1, :]
        return out, new_state

    def _ref_dyn_short_conv(state, x, dyn_w, static_w, num_heads, inv_scale):
        B, L, C = x.shape
        K = static_w.shape[0]
        win = mx.concatenate([state, x], axis=1)
        windows = mx.stack(
            [win[:, K - 1 - lag : K - 1 - lag + L] for lag in range(K)], axis=-1
        ).reshape(B, L, num_heads, -1, K)
        weights = (
            static_w.astype(mx.float32).T.reshape(num_heads, -1, K)
            + dyn_w.astype(mx.float32).reshape(B, L, num_heads, 1, K)
        )
        out = (windows * weights).sum(axis=-1).reshape(B, L, C)
        out = ((out + x.astype(mx.float32)) * inv_scale).astype(x.dtype)
        new_state = win[:, L : L + K - 1, :]
        return out, new_state

    def _ref_post_attn_conv_norm(
        state, x, weight, block_res, inv_scale, eps=1e-6, add_res=True
    ):
        cv, new_state = _ref_short_conv(state, x, weight, inv_scale)
        h = cv.astype(mx.float32)
        res = block_res.astype(mx.float32) + h if add_res else h
        normed = mx.fast.rms_norm(res, None, eps)
        return res, normed, new_state

    def _ref_post_mlp_conv_res(state, x, weight, residual, inv_scale, eps=1e-6):
        cv, new_state = _ref_short_conv(state, x, weight, inv_scale)
        nh = (residual + cv.astype(mx.float32)).astype(mx.bfloat16)
        nn_out = mx.fast.rms_norm(nh.astype(mx.float32), None, eps)
        return nh, new_state, nn_out

    fallbacks = {
        "inkling_short_conv": _ref_short_conv,
        "inkling_dyn_short_conv": _ref_dyn_short_conv,
        "inkling_post_attn_conv_norm": _ref_post_attn_conv_norm,
        "inkling_post_mlp_conv_res": _ref_post_mlp_conv_res,
    }
    for name, ref_fn in fallbacks.items():
        base_fn = getattr(mx.fast, name, ref_fn)

        def _make_wrapper(op_name, fn):
            def _wrapped(state, x, *args, **kwargs):
                call_counts[op_name] += 1
                if x.shape[1] > 1:
                    l_gt1_counts[op_name] += 1
                return fn(state, x, *args, **kwargs)

            return _wrapped

        monkeypatch.setattr(mx.fast, name, _make_wrapper(name, base_fn), raising=False)

    import mlx.nn as nn

    model, args = _micro_model()
    model.set_dtype(mx.bfloat16)
    nn.quantize(
        model,
        group_size=32,
        bits=4,
        class_predicate=lambda p, m: hasattr(m, "to_quantized") and "experts" in p,
    )
    model.eval()
    mx.eval(model.parameters())
    mtp = _attach_micro_mtp(model, args)
    K_state = args.text.sconv_kernel_size - 1

    # Plain L=1 greedy reference tokens (BF16 fused conv path active)
    greedy = _greedy_ids(model, 18)

    # 1. Explicit two consecutive rejected verify rounds: check retained (K-1+L)
    #    mtp_windows and exact (K-1) rewound conv states before and after both.
    cache_ref = model.make_cache()
    prompt_arr = mx.array([PROMPT], dtype=mx.uint32)
    lg0 = model(prompt_arr, cache=cache_ref)
    anchor0 = int(mx.argmax(lg0[0, -1], axis=-1).item())
    assert anchor0 == greedy[0]

    cache_mtp = model.make_cache()
    lg_m0 = model(prompt_arr, cache=cache_mtp)
    assert int(mx.argmax(lg_m0[0, -1], axis=-1).item()) == anchor0
    mx.eval([c.state for c in cache_ref], [c.state for c in cache_mtp])

    # Round 1: L=4 verify where draft[0] matches greedy[1], draft[1] mismatches -> keep=2
    wrong_tok_1 = (greedy[2] + 1) % args.text.vocab_size
    verify1 = mx.array([[anchor0, greedy[1], wrong_tok_1, wrong_tok_1]], dtype=mx.uint32)
    mtp_mod._set_conv_capture(cache_mtp, True)
    lg_v1 = model(verify1, cache=cache_mtp)
    mtp_mod._set_conv_capture(cache_mtp, False)
    toks_v1 = [int(t) for t in mx.argmax(lg_v1[0], axis=-1).tolist()]
    assert toks_v1[0] == greedy[1]
    assert toks_v1[1] == greedy[2]

    # All four fused conv kernels must have run with L > 1 during verify + mtp_capture.
    for name, cnt in l_gt1_counts.items():
        assert cnt > 0, f"fused conv {name} was not invoked for L>1 MTP verify"

    # Captured mtp_windows must carry the full (K-1+L) rewind window, not just (K-1).
    for entry in cache_mtp:
        conv = entry[1]
        assert conv.mtp_windows is not None
        for w in conv.mtp_windows:
            if w is not None:
                if isinstance(w, tuple):
                    prev_s, x_in = w
                    assert prev_s.shape[1] == K_state
                    assert x_in.shape[1] == 4
                else:
                    assert w.shape[1] == K_state + 4

    mtp_mod._rewind_kv_cache(cache_mtp, 4 - 2)
    mtp_mod._rewind_conv_states(cache_mtp, 2)
    for entry in cache_mtp:
        conv = entry[1]
        for i in range(4):
            if conv[i] is not None:
                assert conv[i].shape[1] == K_state

    # Advance plain reference by the same 2 committed tokens (anchor0, greedy[1])
    _ = model(mx.array([[anchor0]], dtype=mx.uint32), cache=cache_ref)
    _ = model(mx.array([[greedy[1]]], dtype=mx.uint32), cache=cache_ref)
    mx.eval([c.state for c in cache_ref], [c.state for c in cache_mtp])
    for e_ref, e_mtp in zip(cache_ref, cache_mtp):
        for i in range(4):
            if e_ref[1][i] is not None:
                assert mx.array_equal(e_ref[1][i], e_mtp[1][i])

    # Round 2 (second consecutive rejected round, rewinding from already-rewound state):
    # draft[0] mismatches greedy[3] immediately -> keep=1
    wrong_tok_2 = (greedy[3] + 1) % args.text.vocab_size
    verify2 = mx.array(
        [[greedy[2], wrong_tok_2, wrong_tok_2, wrong_tok_2]], dtype=mx.uint32
    )
    mtp_mod._set_conv_capture(cache_mtp, True)
    lg_v2 = model(verify2, cache=cache_mtp)
    mtp_mod._set_conv_capture(cache_mtp, False)
    toks_v2 = [int(t) for t in mx.argmax(lg_v2[0], axis=-1).tolist()]
    assert toks_v2[0] == greedy[3]

    for entry in cache_mtp:
        conv = entry[1]
        assert conv.mtp_windows is not None
        for w in conv.mtp_windows:
            if w is not None:
                if isinstance(w, tuple):
                    prev_s, x_in = w
                    assert prev_s.shape[1] == K_state
                    assert x_in.shape[1] == 4
                else:
                    assert w.shape[1] == K_state + 4

    mtp_mod._rewind_kv_cache(cache_mtp, 4 - 1)
    mtp_mod._rewind_conv_states(cache_mtp, 1)
    _ = model(mx.array([[greedy[2]]], dtype=mx.uint32), cache=cache_ref)
    mx.eval([c.state for c in cache_ref], [c.state for c in cache_mtp])
    for e_ref, e_mtp in zip(cache_ref, cache_mtp):
        for i in range(4):
            if e_ref[1][i] is not None:
                assert e_mtp[1][i].shape[1] == K_state
                assert mx.array_equal(e_ref[1][i], e_mtp[1][i])

    # Round 3 continuation after two consecutive rejected rounds matches greedy[4].
    lg_v3 = model(mx.array([[greedy[3]]], dtype=mx.uint32), cache=cache_mtp)
    assert int(mx.argmax(lg_v3[0, -1], axis=-1).item()) == greedy[4]

    # 2. End-to-end mtp_generate_step with a forced-partial-reject draft head across
    #    multiple consecutive rejected rounds must emit tokens identical to greedy.
    model.mtp.reset()
    plen = len(PROMPT)
    reject_rounds = 0

    def partial_reject_draft(anchor, anchor_pos, num_draft=7):
        nonlocal reject_rounds
        reject_rounds += 1
        i = anchor_pos - plen + 1
        drafts = []
        for k in range(num_draft):
            idx = i + k
            true_tok = greedy[idx] if idx < len(greedy) else 0
            # Accept first draft token, force rejection on second every round.
            drafts.append(true_tok if k == 0 else (true_tok + 1) % args.text.vocab_size)
        return drafts

    mtp.draft = partial_reject_draft
    toks, from_draft = _mtp_ids(model, 18)
    assert reject_rounds >= 3
    assert from_draft >= 3
    assert toks == greedy


def test_mtp_draft_length_policy():
    """The per-round draft length grows on accepted text and shrinks on rejected text."""
    from mlx_lm.models.inkling2.mtp import _DraftLength

    easy = _DraftLength(7, gate=False)
    for _ in range(40):
        k = easy.choose(7)
        easy.update(k, k)
    assert easy.choose(7) == 7
    assert easy.choose(3) == 3

    hard = _DraftLength(7, gate=False)
    for _ in range(40):
        hard.update(hard.choose(7), 0)
    assert hard.choose(7) == 1

    # One accepted then a reject every round: drafting past the reject only costs.
    half = _DraftLength(7, gate=False)
    for _ in range(40):
        k = half.choose(7)
        half.update(k, min(k, 1))
    assert half.choose(7) <= 2


def test_mtp_adaptive_draft_length_identity_and_kill_switch(monkeypatch):
    """Default-on adaptive draft length changes the draft size, never the tokens;
    MLX_OMARCHY_MTP_ADAPT=0 drafts the full cap (gamma, at most MAX_VERIFY_ROWS - 1) every round."""
    from mlx_lm.models.inkling2 import mtp as mtp_mod

    model, args = _micro_model()
    mtp = _attach_micro_mtp(model, args)
    greedy = _greedy_ids(model, MAX_TOKENS)
    sizes = []
    real = mtp_mod.Inkling2MTP.draft_tokens

    def spy(self, anchor, anchor_pos, min_p=None, num_draft=None):
        out = real(self, anchor, anchor_pos, min_p, num_draft)
        assert isinstance(out, mx.array) and out.dtype == mx.uint32
        sizes.append(out.size)
        return out

    monkeypatch.setattr(mtp_mod.Inkling2MTP, "draft_tokens", spy)
    toks, _ = _mtp_ids(model, MAX_TOKENS)
    assert toks == greedy
    adaptive_sizes = list(sizes)
    cap = min(mtp.gamma, mtp_mod.MAX_VERIFY_ROWS - 1)
    # first round already drafts fewer than the cap with tokens to spare
    assert adaptive_sizes[0] < cap, adaptive_sizes

    sizes.clear()
    monkeypatch.setenv("MLX_OMARCHY_MTP_ADAPT", "0")
    toks, _ = _mtp_ids(model, MAX_TOKENS)
    assert toks == greedy
    # the full cap, shortened only by the tokens left at the end
    assert sizes[0] == cap and sizes == sorted(sizes, reverse=True), sizes


def test_mtp_gate_decodes_plain_while_rounds_lose():
    """With the gate on, plain steps are timed first. The round after each plain stretch starts a run;
    that round is untimed, and the run ends once MIN_RUN timed rounds lose to plain decode over the
    window. The stretch doubles up to its cap after runs that end at once, and restarts at its minimum
    after a run that lasted."""
    from mlx_lm.models.inkling2.mtp import _DraftLength

    def losing_run(gate):
        k = gate.choose(7)
        assert k >= 1
        gate.update(k, 0)
        gate.time_round(k, 1e4, 1)  # the round that starts a run is not a sample: this outlier must not count
        rounds = 0
        while k := gate.choose(7):
            gate.update(k, 0)
            gate.time_round(k, 40.0 + 8.0 * k, 1)
            rounds += 1
        return rounds

    gate = _DraftLength(7)
    assert gate.choose(7) == 0
    assert gate.stretch() == 8
    gate.time_plain(20.0)
    assert losing_run(gate) == gate.MIN_RUN
    for want in (16, 32, 64, 64):
        assert gate.stretch() == want
        assert losing_run(gate) == gate.MIN_RUN
    gate.stretch()
    k = gate.choose(7)
    for _ in range(40):
        gate.update(k, k)
        gate.time_round(k, 22.0 + 4.0 * k, k + 1)
        k = gate.choose(7)
        assert k >= 1
    assert k == 7
    rounds = 0
    while k:
        gate.update(k, 0)
        gate.time_round(k, 22.0 + 4.0 * k, 1)
        k = gate.choose(7)
        rounds += 1
    assert rounds <= gate.WINDOW
    assert gate.stretch() == 8


def test_mtp_gate_plain_stretches_keep_greedy_tokens(monkeypatch):
    """Plain stretches between rounds keep plain greedy decode's tokens, and the draft context sees every
    fed position once, in order."""
    from mlx_lm.models.inkling2 import mtp as mtp_mod

    monkeypatch.setenv("MLX_OMARCHY_MTP_GATE", "1")
    model, args = _micro_model()
    mtp = _attach_micro_mtp(model, args)
    greedy = _greedy_ids(model, MAX_TOKENS)
    plan = iter([0, 2, 0, 3, 1])
    real = mtp_mod._DraftLength.choose
    chosen = []

    def scripted(self, limit):
        k = next(plan, None)
        k = real(self, limit) if k is None else min(k, limit)
        chosen.append(k)
        return k

    monkeypatch.setattr(mtp_mod._DraftLength, "choose", scripted)
    toks, _ = _mtp_ids(model, MAX_TOKENS)
    assert toks == greedy
    assert chosen[:2] == [0, 2] and 0 in chosen[2:], chosen
    ctx = mtp._ctx_pos.tolist()
    assert ctx == list(range(len(ctx))) and len(ctx) >= len(PROMPT) + 8, ctx
