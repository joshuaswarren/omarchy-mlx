"""The Inkling2 decode path through mx.fast.inkling_qkvr_conv_norm matches the unfused path.

The real patched mlx-lm runs on the stock MLX CPU wheel, which has no
inkling_qkvr_conv_norm. The test installs one built from the model's own
reference pieces (ShortConvolution, ScaledL2Clip, L2Clip, unweighted_rms_norm),
so it checks what the Python side owns: which operands reach the op, where its
new conv states go, and what an MTP capture step keeps for a rollback. The
kernel's bit-exactness against the unfused ops is a GPU doctest
(test_sdpa_split.cpp, block 18)."""
import pytest

from tests.test_apply_mlxlm_series import VERSIONS, _patched_mlx_lm, _run_patched

CODE = r"""
import math, os, sys, types
pkg = types.ModuleType("mlx_lm"); pkg.__path__ = [sys.argv[1]]; sys.modules["mlx_lm"] = pkg
from mlx_provenance import native_provenance, provenance_line

prov = native_provenance(upstream_cpu=True)
print(provenance_line(prov), flush=True)
assert prov["verified"] == "match", prov
import mlx.core as mx
import mlx.nn as nn
from mlx_lm.generate import generate_step
from mlx_lm.models.inkling2 import layers, mtp
from mlx_lm.models.inkling2.config import ModelArgs
from mlx_lm.models.inkling2.model import Model

assert not hasattr(mx.fast, "inkling_qkvr_conv_norm")
calls = []


def qkvr_conv_norm(q, q_scale, k_raw, v_raw, r, r_scale, k_state, k_weight, v_state,
                   v_weight, qk_threshold, rel_threshold, conv_inv_scale, tau=1.0, eps=1e-6,
                   transpose_qkv=False):
    calls.append((k_raw.shape, transpose_qkv))
    B, L, _, _ = k_raw.shape
    K = k_weight.shape[1]
    assert conv_inv_scale == 1.0 / math.sqrt(K + 1)

    def conv(state, x, weight):
        sc = layers.ShortConvolution(x.shape[-1], K)
        sc.conv1d.weight = weight
        out, window = sc(x, state, None)
        return out, window[:, -(K - 1):]

    k, k_new = conv(k_state, k_raw.reshape(B, L, -1), k_weight)
    v, v_new = conv(v_state, v_raw.reshape(B, L, -1), v_weight)
    q_clip = layers.ScaledL2Clip(q.shape[2], q.shape[3], qk_threshold)
    q_clip.scale = q_scale
    r_clip = layers.ScaledL2Clip(r.shape[2], r.shape[3], rel_threshold)
    r_clip.scale = r_scale
    k = layers.L2Clip(qk_threshold)(k.reshape(k_raw.shape))
    v = layers.unweighted_rms_norm(v.reshape(v_raw.shape).astype(mx.float32), eps).astype(v_raw.dtype)
    q_out = q_clip(q, tau=tau)
    r_out = r_clip(r, tau=tau)
    if transpose_qkv:
        q_out = q_out.transpose(0, 2, 1, 3)
        k = k.transpose(0, 2, 1, 3)
        v = v.transpose(0, 2, 1, 3)
    return q_out, k, v, r_out, k_new, v_new

mx.fast.inkling_qkvr_conv_norm = qkvr_conv_norm

TEXT = dict(
    hidden_size=64, num_hidden_layers=24, vocab_size=128, unpadded_vocab_size=128,
    num_attention_heads=4, num_key_value_heads=2, head_dim=16,
    swa_num_attention_heads=4, swa_num_key_value_heads=2, swa_head_dim=16,
    sliding_window_size=64,
    local_layer_ids=[0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22],
    d_rel=4, rel_extent=32, log_scaling_n_floor=8192, log_scaling_alpha=0.1,
    rms_norm_eps=1e-6, qk_l2_clip_threshold=0.5, rel_l2_clip_threshold=0.25,
    sconv_kernel_size=4, n_layers_per_attn_res_block=6, n_routed_experts=8,
    num_experts_per_tok=2, intermediate_size=128, mlp_gate_softcap=4.0,
    mlp_up_softcap=25.0, route_scale=8.0, final_logit_softcapping=30.0,
    loop_config={"core_start": 6, "core_end": 18, "num_passes": 3, "gate_rank": 16,
                 "is_varloop": False},
)
mx.random.seed(11)
model = Model(ModelArgs(model_type="inkling2", text_config=TEXT, vision_config=None))
model.set_dtype(mx.bfloat16)
# 4-bit experts (CPU GatherMM is float32-only) and 4-bit/64 attention projections,
# so the sliding layers take the packed projection branch of a 4-bit model.
PROJS = ("q_proj", "k_proj", "v_proj", "r_proj", "gate_proj", "sink_proj")
nn.quantize(model, group_size=32, bits=4,
            class_predicate=lambda p, m: hasattr(m, "to_quantized") and "experts" in p)
nn.quantize(model, group_size=64, bits=4,
            class_predicate=lambda p, m: isinstance(m, nn.Linear) and p.rsplit(".", 1)[-1] in PROJS)
model.eval()
mx.eval(model.parameters())
PROMPT = [1, 5, 9, 13, 42, 7, 3]


def arm(fused):
    os.environ["MLX_OMARCHY_INKLING_KV_CONV_NORM"] = "1" if fused else "0"
    calls.clear()
    steps = generate_step(mx.array(PROMPT, dtype=mx.uint32), model, max_tokens=12)
    tokens = [int(y) for y, _ in steps]
    decode_calls = len(calls)

    # One MTP capture step after the prompt, then a rollback of that step.
    cache = model.make_cache()
    model(mx.array([PROMPT], dtype=mx.uint32), cache=cache)
    before = [[entry[1][i] for i in range(4)] for entry in cache]
    mtp._set_conv_capture(cache, True)
    logits = model(mx.array([[tokens[0]]], dtype=mx.uint32), cache=cache)
    windows = [entry[1].mtp_windows for entry in cache]
    after = [[entry[1][i] for i in range(4)] for entry in cache]
    mtp._rewind_conv_states(cache, 0)
    rewound = [[entry[1][i] for i in range(4)] for entry in cache]
    mx.eval(logits, before, after, rewound)

    # Multi-token MTP verify step (L=5) with transpose_qkv=True, then partial rollback (accepted=2).
    verify_calls_before = len(calls)
    cache5 = model.make_cache()
    model(mx.array([PROMPT], dtype=mx.uint32), cache=cache5)
    mtp._set_conv_capture(cache5, True)
    logits5 = model(mx.array([tokens[:5]], dtype=mx.uint32), cache=cache5)
    verify_calls = calls[verify_calls_before:]
    after5 = [[entry[1][i] for i in range(4)] for entry in cache5]
    mtp._rewind_conv_states(cache5, 2)
    rewound5 = [[entry[1][i] for i in range(4)] for entry in cache5]
    mx.eval(logits5, after5, rewound5)
    return tokens, decode_calls, logits, windows, before, after, rewound, verify_calls, logits5, after5, rewound5

# Sliding-attention visits per forward: the 3-pass core runs its sliding layers 3 times.
CORE = range(TEXT["loop_config"]["core_start"], TEXT["loop_config"]["core_end"])
VISITS = sum(TEXT["loop_config"]["num_passes"] if l in CORE else 1 for l in TEXT["local_layer_ids"])
ref = arm(False)
got = arm(True)
assert ref[1] == 0, ref[1]
# Every one-token forward takes the fused op on every sliding visit, and decode ran some.
assert got[1] >= VISITS and got[1] % VISITS == 0, (got[1], VISITS)
assert got[0] == ref[0], (got[0], ref[0])
assert mx.array_equal(got[2], ref[2]).item()
for name, a, b in (("after", got[5], ref[5]), ("rewound", got[6], ref[6])):
    for v, (sa, sb) in enumerate(zip(a, b)):
        for i in range(4):
            assert mx.array_equal(sa[i], sb[i]).item(), (name, v, i)
for v, (sb, sr) in enumerate(zip(ref[4], got[6])):
    for i in range(4):
        assert mx.array_equal(sb[i], sr[i]).item(), ("rollback", v, i)
fused_tuples = sum(
    1 for w in got[3] for i in (0, 1)
    if isinstance(w[i], tuple) and w[i][1].shape == (1, 1, TEXT["swa_num_key_value_heads"] * 16)
)
assert fused_tuples == 2 * VISITS, (fused_tuples, VISITS)
assert len(got[7]) == VISITS, (len(got[7]), VISITS)
assert all(shape[1] == 5 and tqkv is True for shape, tqkv in got[7]), got[7][:3]
assert len(ref[7]) == 0, ref[7]
assert mx.array_equal(got[8], ref[8]).item(), "L=5 MTP verify logits mismatch"
for name, a, b in (("after5", got[9], ref[9]), ("rewound5", got[10], ref[10])):
    for v, (sa, sb) in enumerate(zip(a, b)):
        for i in range(4):
            assert mx.array_equal(sa[i], sb[i]).item(), (name, v, i)
packed = sum(1 for _, m in model.named_modules()
             if isinstance(m, layers.SlidingAttention) and getattr(m, "_packed_qkvrg_sig", None))
assert packed == len(TEXT["local_layer_ids"]), packed
print("kv-conv-norm: tokens", got[0], "fused calls", got[1], "verify L=5 calls", len(got[7]), flush=True)
"""


@pytest.fixture(scope="module", params=VERSIONS)
def site(request, tmp_path_factory):
    return _patched_mlx_lm(tmp_path_factory.mktemp("kvconvnorm"), request.param)


def test_fused_kv_conv_norm_matches_the_unfused_path(site):
    """Same greedy tokens and logits, the same conv states after a capture step and after
    its rollback, and the op runs on every sliding-attention visit of every decode token."""
    _run_patched(CODE, site)
