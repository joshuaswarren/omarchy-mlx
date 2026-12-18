# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Long-context Inkling-2 prefill query tiling.

Tiles through Attention._attention when L>16, preserving numerics vs the dense
_attention_reference path and exercising the mx.fast.inkling_relative_attention
route on tile-sized inputs (the Vulkan path's internal fallback stays bounded).
"""
import pytest

from tests.test_apply_mlxlm_series import VERSIONS, _patched_mlx_lm, _run_patched


@pytest.mark.parametrize("version", VERSIONS)
def test_long_prefill_query_tiling_matches_reference(tmp_path, version):
    site = _patched_mlx_lm(tmp_path, version)
    code = r'''
import os, sys, types
pkg = types.ModuleType("mlx_lm"); pkg.__path__ = [sys.argv[1]]; sys.modules["mlx_lm"] = pkg
from mlx_provenance import native_provenance, provenance_line

prov = native_provenance(upstream_cpu=True)
print(provenance_line(prov), flush=True)
assert prov["verified"] == "match", prov
import mlx.core as mx
from mlx_lm.models.inkling2 import layers
from mlx_lm.models.inkling2.config import TextArgs

mx.set_default_device(mx.cpu)
args = TextArgs(
    hidden_size=64, num_hidden_layers=1, vocab_size=32, unpadded_vocab_size=32,
    num_attention_heads=4, num_key_value_heads=2, head_dim=16,
    swa_num_attention_heads=4, swa_num_key_value_heads=2, swa_head_dim=16,
    sliding_window_size=7, local_layer_ids=[], d_rel=4, rel_extent=8,
    log_scaling_n_floor=8192, log_scaling_alpha=0.0, rms_norm_eps=1e-6,
    qk_l2_clip_threshold=22.6, rel_l2_clip_threshold=8.0, sconv_kernel_size=4,
    n_layers_per_attn_res_block=1, n_routed_experts=2, num_experts_per_tok=1,
    intermediate_size=8, mlp_gate_softcap=1.0, mlp_up_softcap=1.0, route_scale=1.0,
    final_logit_softcapping=1.0,
)
attn = layers.Attention(args, sliding=False)
attn.eval()
reference = layers._attention_reference

def run(dtype, bits=None, *, tiled=True):
    os.environ["MLX_OMARCHY_INKLING2_PREFILL_TILING"] = "1" if tiled else "0"
    mx.random.seed(19)
    B, H, Hk, L, S, D, R = 1, 4, 2, 19, 31, 64, 4
    q = mx.random.normal((B, H, L, D)).astype(dtype)
    k = mx.random.normal((B, Hk, S, D)).astype(dtype)
    v = mx.random.normal((B, Hk, S, D)).astype(dtype)
    rel = mx.random.normal((B, L, H, R)).astype(dtype)
    bias = mx.random.normal((B, L, H, R)).astype(dtype)
    sinks = mx.random.normal((B, L, H)).astype(dtype)
    cache = type("C", (), {"offset": S - 3, "bits": bits, "group_size": 32})()
    if bits is not None:
        k = mx.quantize(k, group_size=32, bits=bits)
        v = mx.quantize(v, group_size=32, bits=bits)
        kr, vr = (mx.dequantize(*pack, group_size=32, bits=bits) for pack in (k, v))
    else:
        kr, vr = k, v

    def fused(qt, kt, vt, bt, st, scale, window, key_start):
        n = qt.shape[2]
        ks = kt.shape[2]
        assert n < L if tiled else n == L
        assert ks <= S
        calls["fused"] += 1
        qpos = mx.arange(ks - n, ks) - key_start
        kpos = mx.arange(ks) - key_start
        return layers._attention_reference(
            qt, kt, vt, bt, st, scale=scale, window=window,
            query_positions=qpos, key_positions=kpos,
        )

    rows = []
    def record_reference(qt, *args, **kwargs):
        rows.append(qt.shape[2])
        return reference(qt, *args, **kwargs)

    layers._attention_reference = record_reference
    calls = {"fused": 0}
    layers._ATTENTION_TILE_BYTES = B * H * S * 4 * 6  # 6, 6, 6, 1 rows
    layers._use_kernels = lambda: False
    mx.fast.inkling_relative_attention = fused
    got = attn._attention(q, k, v, bias, sinks, cache, relative_states=rel)
    assert rows == ([6, 6, 6, 1] if tiled else [L]), rows
    expected = reference(
        q, kr, vr, bias, sinks, scale=attn.scaling, window=attn.sliding_window,
        query_positions=layers._positions(cache.offset - L, L),
        key_positions=layers._key_positions(cache, S, L, cache.offset),
    )
    mx.eval(got, expected)
    atol = 0.02 if dtype == mx.bfloat16 else 1e-5
    rtol = 0.02 if dtype == mx.bfloat16 else 1e-5
    assert mx.allclose(got, expected, atol=atol, rtol=rtol).item()
    if dtype == mx.bfloat16:
        assert calls["fused"] == (4 if tiled else 1)

for dt in (mx.float32, mx.bfloat16):
    for bits in (None, 4, 8):
        run(dt, bits)
    run(dt, tiled=False)
print("ok")
'''
    _run_patched(code, site)
