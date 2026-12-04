"""Inkling-2 attention on a q8 rotating KV cache runs the real patched mlx-lm.

Stock CPU MLX has no omarchy fast ops, so the subprocess stands in for the two
the q8 decode route reads: `quantized_sdpa_decode` as dequantize + SDPA, and
`inkling_rel_logits_mask` as the exact fused relative-logits + causal/window
mask op. Everything else is the patched inkling2 code."""
import os
import subprocess
import sys

import pytest

from tests.test_apply_mlxlm_series import REPO, SCRIPT, VERSIONS, _pristine_venv

CODE = r"""
import sys, types
pkg = types.ModuleType("mlx_lm"); pkg.__path__ = [sys.argv[1]]; sys.modules["mlx_lm"] = pkg
from mlx_provenance import native_provenance, provenance_line

prov = native_provenance(upstream_cpu=True)
print(provenance_line(prov), flush=True)
assert prov["verified"] == "match", prov
import mlx.core as mx
from mlx_lm.models.inkling2 import layers
from mlx_lm.models.inkling2.config import TextArgs
from mlx_lm.models.cache import RotatingKVCache

H, HKV, D, HID, R = 4, 2, 128, 256, 16
args = TextArgs(hidden_size=HID, num_hidden_layers=1, vocab_size=8, unpadded_vocab_size=8,
    num_attention_heads=H, num_key_value_heads=HKV, head_dim=D,
    swa_num_attention_heads=H, swa_num_key_value_heads=HKV, swa_head_dim=D,
    sliding_window_size=64, local_layer_ids=[0], d_rel=R, rel_extent=64,
    log_scaling_n_floor=1, log_scaling_alpha=0.0, rms_norm_eps=1e-6,
    qk_l2_clip_threshold=10.0, rel_l2_clip_threshold=10.0, sconv_kernel_size=4,
    n_layers_per_attn_res_block=1, n_routed_experts=1, num_experts_per_tok=1,
    intermediate_size=8, mlp_gate_softcap=1.0, mlp_up_softcap=1.0, route_scale=1.0,
    final_logit_softcapping=1.0)
mx.random.seed(3)
attn = layers.Attention(args, sliding=True); attn.set_dtype(mx.bfloat16); attn.eval()
calls = []

def q8_decode(q, kq, ks, kb, vq, vs, vb, scale, group_size, bits, mask, sinks):
    calls.append("quantized_sdpa_decode")
    k = mx.dequantize(kq, ks, kb, group_size=group_size, bits=bits)
    v = mx.dequantize(vq, vs, vb, group_size=group_size, bits=bits)
    if sinks is not None and sinks.ndim == 2:
        rows = [
            mx.fast.scaled_dot_product_attention(
                q[:, :, i : i + 1, :],
                k,
                v,
                scale=scale,
                mask=mask[:, :, i : i + 1, :] if mask is not None else None,
                sinks=sinks[i],
            )
            for i in range(q.shape[2])
        ]
        return mx.concatenate(rows, axis=2)
    return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask, sinks=sinks)

def rel_logits_mask(rel_states, proj, q_start, key_end, rot_idx, S, window, is_rot):
    calls.append("inkling_rel_logits_mask")
    L, Hq, Dr = rel_states.shape
    R = proj.shape[1]
    logits = mx.matmul(rel_states.astype(mx.float32), proj.astype(mx.float32)).astype(rel_states.dtype)
    qpos = mx.arange(q_start, q_start + L, dtype=mx.int32)[:, None]
    k = mx.arange(S, dtype=mx.int32)
    if is_rot and L == 1:
        k = (k - int(rot_idx)) % S
    kpos = (k + (int(key_end) - S))[None, :]
    dist = qpos - kpos
    idx = mx.broadcast_to(mx.clip(dist[:, None, :], 0, R - 1), (L, Hq, S))
    bias = mx.take_along_axis(logits, idx, axis=-1)
    bias = mx.where(dist[:, None, :] < R, bias, mx.zeros_like(bias))
    vis = (dist >= 0) & (kpos >= 0)
    if window:
        vis = vis & (dist < int(window))
    return mx.where(vis[:, None, :], bias, -mx.inf).astype(rel_states.dtype).transpose(1, 0, 2)[None]

def set_ops(q8, rel):
    for name, fn, on in (("quantized_sdpa_decode", q8_decode, q8),
                         ("inkling_rel_logits_mask", rel_logits_mask, rel)):
        if on:
            setattr(mx.fast, name, fn)
        elif hasattr(mx.fast, name):
            delattr(mx.fast, name)

def inputs(L):
    return [mx.random.normal(s).astype(mx.bfloat16)
            for s in ((1, L, HID), (1, L, H * D), (1, L, HKV * D), (1, L, HKV * D), (1, L, H * R))]

def attend(cache, x):
    out = attn._attend(*x, cache); mx.eval(out); return out

def bf16_cache(history):
    set_ops(False, False)
    cache = RotatingKVCache(max_size=64)
    for x in history:
        attend(cache, x)
    return cache

history = [inputs(1) for _ in range(8)]
"""

DECODE = CODE + r"""
step = inputs(1)
base = bf16_cache(history)
outs = []
for rel in (False, True):
    cache = base.to_quantized(group_size=64, bits=8)
    set_ops(True, rel)
    calls.clear()
    outs.append(attend(cache, step))
    want = ["inkling_rel_logits_mask", "quantized_sdpa_decode"] if rel else ["quantized_sdpa_decode"]
    assert calls == want, (rel, calls)
assert mx.array_equal(outs[0], outs[1]).item()

# Also verify post-wrap rotating cache (offset > max_size, non-zero ring rot_idx).
wrapped_hist = [inputs(1) for _ in range(70)]
wrapped_base = bf16_cache(wrapped_hist)
assert wrapped_base.offset == 70 and wrapped_base._idx != 0 and wrapped_base._idx != 64
wrapped_outs = []
for rel in (False, True):
    cache = wrapped_base.to_quantized(group_size=64, bits=8)
    set_ops(True, rel)
    calls.clear()
    wrapped_outs.append(attend(cache, step))
    want = ["inkling_rel_logits_mask", "quantized_sdpa_decode"] if rel else ["quantized_sdpa_decode"]
    assert calls == want, (rel, calls)
assert mx.array_equal(wrapped_outs[0], wrapped_outs[1]).item()
"""


@pytest.fixture(scope="module", params=VERSIONS)
def site(request, tmp_path_factory):
    pytest.importorskip("mlx.core")
    try:
        from importlib.metadata import version as dist_version
        dist_version("mlx-cpu")
    except Exception:
        pytest.skip("requires the upstream MLX CPU wheel")
    root = _pristine_venv(tmp_path_factory.mktemp("q8kv"), request.param)
    r = subprocess.run(["bash", str(SCRIPT), str(root)], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout[-400:] + r.stderr[-400:]
    return root / "lib" / "python3.11" / "site-packages" / "mlx_lm"


def _run(code, site):
    r = subprocess.run([sys.executable, "-c", code, str(site)], capture_output=True, text=True,
                       timeout=300, env=dict(os.environ, PYTHONPATH=str(REPO / "scripts")))
    assert r.returncode == 0, r.stderr[-1200:]


def test_q8_decode_matches_with_and_without_fused_rel_mask_op(site):
    """One-token decode on a q8 rotating cache takes quantized_sdpa_decode, and the fused
    rel-logits mask op's presence (which leaves position_bias unset) does not change the result."""
    _run(DECODE, site)


MULTI = CODE + r"""
step = inputs(4)
ref = attend(bf16_cache(history), step)
outs = []
for rel in (False, True):
    cache = bf16_cache(history).to_quantized(group_size=64, bits=8)
    set_ops(True, rel)
    calls.clear()
    out = attend(cache, step)
    want = ["inkling_rel_logits_mask", "quantized_sdpa_decode"] if rel else ["quantized_sdpa_decode"]
    assert calls == want, (rel, calls)
    assert isinstance(cache.keys, tuple) and cache.offset == 12, (type(cache.keys), cache.offset)
    err = mx.abs(out.astype(mx.float32) - ref.astype(mx.float32)).max().item()
    assert err < 0.02, (rel, err)
    outs.append(out)
assert mx.array_equal(outs[0], outs[1]).item()
"""


def test_multi_token_call_on_q8_rotating_cache(site):
    """A 4-token call (second prefill chunk, MTP verify) on a q8 rotating cache keeps it
    quantized and matches the bf16 cache within 8-bit KV error."""
    _run(MULTI, site)

