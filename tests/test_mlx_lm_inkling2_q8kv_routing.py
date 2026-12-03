"""Inkling-2 attention on a q8 rotating KV cache runs the real patched mlx-lm.

Stock CPU MLX has no omarchy fast ops, so the subprocess stands in for the two
the q8 decode route reads: `quantized_sdpa_decode` as dequantize + SDPA, and
`inkling_rel_logits_mask` as a presence flag that must not be called on the
q8 route. Everything else is the patched inkling2 code."""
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

def rel_logits_mask(*a):
    raise AssertionError("the q8 route must not call inkling_rel_logits_mask")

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
    assert calls == ["quantized_sdpa_decode"], (rel, calls)
assert mx.array_equal(outs[0], outs[1]).item()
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
    assert calls == ["quantized_sdpa_decode"], (rel, calls)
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

