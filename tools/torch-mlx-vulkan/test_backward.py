#!/usr/bin/env python3
"""PAR-5.2 backward lowering parity tests vs CPU aten ops (allclose 1e-5/1e-5)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import mlx.core as mx
import mlx_vulkan

TOL = 1e-5


def _tm(a):
    if getattr(a, "dtype", None) in (mx.bfloat16, mx.float16):
        a = a.astype(mx.float32)
    return torch.from_numpy(np.array(a))


def _am(t):
    # torch tensor -> mx array preserving bf16 (numpy has no bf16).
    if t.dtype == torch.bfloat16:
        return mx.array(t.float().numpy()).astype(mx.bfloat16)
    return mx.array(t.numpy())


def _cmp(tag, mine, ref):
    d = float((_tm(mine) - ref).abs().max())
    assert torch.allclose(_tm(mine), ref, atol=TOL, rtol=TOL), f"{tag}: {d:.3e}"
    print(f"PASS {tag} maxdiff={d:.3e}")


def test_native_layer_norm_backward():
    torch.manual_seed(0)
    for ns_shape, xshape in [((128,), (4, 64, 128)), ((64,), (8, 64)), ((8, 16), (4, 8, 16))]:
        x = torch.randn(*xshape)
        w = torch.randn(*ns_shape)
        b = torch.randn(*ns_shape)
        out, mean, rstd = torch.native_layer_norm(x, list(ns_shape), w, b, 1e-5)
        g = torch.randn_like(out)
        ref = torch.ops.aten.native_layer_norm_backward(
            g, x, list(ns_shape), mean, rstd, w, b, [True, True, True])
        my = mlx_vulkan.ATEN_TABLE["native_layer_norm_backward"](
            mx.array(g.numpy()), mx.array(x.numpy()), list(ns_shape),
            mx.array(mean.numpy()), mx.array(rstd.numpy()),
            mx.array(w.numpy()), mx.array(b.numpy()), [True, True, True])
        for tag, m, r in zip(("dx", "dw", "db"), my, ref):
            _cmp(f"ln_bwd{ns_shape}.{tag}", m, r)
    # PAR-41 census rerun: the OpInfo/aot graph can hand mean/rstd squeezed
    # (x.shape[:-ndim] without the trailing singletons); the lowering must
    # restore keepdims so they broadcast over the normalized dims.
    x = torch.randn(2, 4)
    w = torch.randn(4)
    b = torch.randn(4)
    out, mean, rstd = torch.native_layer_norm(x, [4], w, b, 1e-5)
    g = torch.randn_like(out)
    ref = torch.ops.aten.native_layer_norm_backward(
        g, x, [4], mean, rstd, w, b, [True, True, True])
    my = mlx_vulkan.ATEN_TABLE["native_layer_norm_backward"](
        mx.array(g.numpy()), mx.array(x.numpy()), [4],
        mx.array(mean.squeeze(-1).numpy()), mx.array(rstd.squeeze(-1).numpy()),
        mx.array(w.numpy()), mx.array(b.numpy()), [True, True, True])
    for tag, m, r in zip(("dx", "dw", "db"), my, ref):
        _cmp(f"ln_bwd_squeezed_stats.{tag}", m, r)


def test_native_layer_norm_backward_bf16_and_fp32():
    """PT-C: the training-path backward at both dtypes, including the
    weightless/biasless graph shapes aot_autograd emits when the norm has no
    affine parameters, and the output_maskFalse arms for the grads torch
    does not need. The bf16 reference runs the aten op in fp32 (torch 2.4
    has no bf16 CPU kernel for this backward - it raises a device error)
    and compares upcast with a tolerance that covers the bf16 mantissa;
    mean/rstd stay fp32, which is what aot_autograd saves for bf16 inputs."""
    torch.manual_seed(0)
    for dtype, tol in ((torch.float32, 1e-5), (torch.bfloat16, 2e-2)):
        for ns_shape, xshape in [((64,), (8, 64)), ((32,), (4, 6, 32))]:
            for affine in (True, False):
                x = torch.randn(*xshape, dtype=dtype)
                w = torch.randn(*ns_shape, dtype=dtype) if affine else None
                b = torch.randn(*ns_shape, dtype=dtype) if affine else None
                out, mean, rstd = torch.native_layer_norm(
                    x.float(), list(ns_shape), None if w is None else w.float(),
                    None if b is None else b.float(), 1e-5)
                out = out.to(dtype)
                g = torch.randn_like(out)

                def mx_or_none(t):
                    if t is None:
                        return None
                    if t.dtype == torch.bfloat16:
                        return mx.array(t.float().numpy()).astype(mx.bfloat16)
                    return mx.array(t.numpy())

                for mask in ([True, True, True], [True, False, False]):
                    my = mlx_vulkan.ATEN_TABLE["native_layer_norm_backward"](
                        mx_or_none(g), mx_or_none(x), list(ns_shape),
                        mx_or_none(mean), mx_or_none(rstd),
                        mx_or_none(w), mx_or_none(b), mask)
                    # torch 2.4 CPU has no kernel for weight=None on this
                    # backward ("tensor does not have a device"), so the
                    # weightless reference is autograd's dx through
                    # F.layer_norm; dw/db have no CPU reference and torch
                    # never requests them for an affine-free norm, so only
                    # dx is compared there.
                    if affine:
                        ref_m = torch.ops.aten.native_layer_norm_backward(
                            g.float(), x.float(), list(ns_shape), mean, rstd,
                            w.float(), b.float(), mask)
                        pairs = [(tag, my[i], ref_m[i])
                                 for i, tag in enumerate(("dx", "dw", "db"))
                                 if mask[i]]
                    else:
                        xg = x.float().clone().requires_grad_(True)
                        F.layer_norm(xg, list(ns_shape), None, None, 1e-5) \
                            .backward(g.float())
                        pairs = [("dx", my[0], xg.grad)]
                    for tag, m, r in pairs:
                        m32 = m.astype(mx.float32) if m.dtype == mx.bfloat16 else m
                        d = float((_tm(m32) - r).abs().max())
                        assert torch.allclose(_tm(m32), r, atol=tol, rtol=tol), \
                            f"ln_bwd {dtype} {ns_shape} affine={affine} {tag}: {d:.3e}"
                        print(f"PASS ln_bwd {dtype} {ns_shape} affine={affine} "
                              f"mask={mask}.{tag} maxdiff={d:.3e}")


def test_flash_cpu_fwd():
    torch.manual_seed(1)
    q = torch.randn(2, 4, 16, 32)
    k = torch.randn(2, 4, 16, 32)
    v = torch.randn(2, 4, 16, 32)
    for causal in (False, True):
        ref_out, ref_lse = torch.ops.aten._scaled_dot_product_flash_attention_for_cpu(
            q, k, v, 0.0, causal)
        my_out, my_lse = mlx_vulkan.ATEN_TABLE["_scaled_dot_product_flash_attention_for_cpu"](
            mx.array(q.numpy()), mx.array(k.numpy()), mx.array(v.numpy()),
            0.0, causal)
        _cmp(f"flash_fwd out causal={causal}", my_out, ref_out)
        _cmp(f"flash_fwd lse causal={causal}", my_lse, ref_lse)


def test_flash_cpu_bwd_gqa():
    torch.manual_seed(3)
    q = torch.randn(2, 16, 32, 64)
    k = torch.randn(2, 8, 32, 64)
    v = torch.randn(2, 8, 32, 64)
    g = torch.randn(2, 16, 32, 64)
    out, lse = torch.ops.aten._scaled_dot_product_flash_attention_for_cpu(
        q, k, v, 0.0, True)
    ref = torch.ops.aten._scaled_dot_product_flash_attention_for_cpu_backward(
        g, q, k, v, out, lse, 0.0, True)
    my = mlx_vulkan.ATEN_TABLE["_scaled_dot_product_flash_attention_for_cpu_backward"](
        mx.array(g.numpy()), mx.array(q.numpy()), mx.array(k.numpy()),
        mx.array(v.numpy()), mx.array(out.numpy()), mx.array(lse.numpy()),
        0.0, True)
    for tag, m, r in zip(("dq", "dk", "dv"), my, ref):
        _cmp(f"flash_bwd_gqa {tag}", m, r)


def test_slice_backward():
    torch.manual_seed(4)
    x = torch.randn(2, 8, 64, 128, requires_grad=True)
    y = x[:, :, 4:36, :]
    g = torch.randn_like(y)
    y.backward(g)
    ref = torch.ops.aten.slice_backward(
        g, [2, 8, 64, 128], 2, 4, 36, 1)
    my = mlx_vulkan.ATEN_TABLE["slice_backward"](
        mx.array(g.numpy()), [2, 8, 64, 128], 2, 4, 36, 1)
    _cmp("slice_backward", my, ref)
    g2 = torch.randn(2, 8, 60, 128)
    ref2 = torch.ops.aten.slice_backward(
        g2, [2, 8, 64, 128], 2, 4, 9223372036854775807, 1)
    my2 = mlx_vulkan.ATEN_TABLE["slice_backward"](
        mx.array(g2.numpy()), [2, 8, 64, 128], 2, 4, 9223372036854775807, 1)
    _cmp("slice_backward[max_end]", my2, ref2)


def test_slice_backward_clamp():
    # bounds below -N clamp to 0 (no wraparound)
    g = torch.ones(4)
    ref = torch.zeros(10); ref[0:4] = 1  # slice(-20, 4) -> [0:4]
    my = mlx_vulkan.ATEN_TABLE["slice_backward"](
        mx.array(g.numpy()), (10,), 0, -20, 4, 1)
    _cmp("slice_backward[start<-N]", my, ref)
    g6 = torch.ones(6)
    ref = torch.zeros(10); ref[0:6] = 1  # slice(-25, -4) -> [0:6]
    my = mlx_vulkan.ATEN_TABLE["slice_backward"](
        mx.array(g6.numpy()), (10,), 0, -25, -4, 1)
    _cmp("slice_backward[both<-N]", my, ref)


def test_flash_cpu_causal_rect():
    # T != S: torch causal mask is top-left aligned
    torch.manual_seed(3)
    q = torch.randn(2, 4, 48, 32)
    k = torch.randn(2, 4, 64, 32)
    v = torch.randn(2, 4, 64, 32)
    g = torch.randn(2, 4, 48, 32)
    out, lse, *_ = torch.ops.aten._scaled_dot_product_flash_attention_for_cpu(
        q, k, v, 0.0, True)
    my_out, my_lse = mlx_vulkan.ATEN_TABLE["_scaled_dot_product_flash_attention_for_cpu"](
        mx.array(q.numpy()), mx.array(k.numpy()), mx.array(v.numpy()), 0.0, True)
    _cmp("flash_fwd causal T<S out", my_out, out)
    _cmp("flash_fwd causal T<S lse", my_lse, lse)
    ref = torch.ops.aten._scaled_dot_product_flash_attention_for_cpu_backward(
        g, q, k, v, out, lse, 0.0, True)
    my = mlx_vulkan.ATEN_TABLE["_scaled_dot_product_flash_attention_for_cpu_backward"](
        mx.array(g.numpy()), mx.array(q.numpy()), mx.array(k.numpy()),
        mx.array(v.numpy()), mx.array(out.numpy()), mx.array(lse.numpy()),
        0.0, True)
    for tag, m, r in zip(("dq", "dk", "dv"), my, ref):
        _cmp(f"flash_bwd causal T<S {tag}", m, r)


def test_silu_backward():
    torch.manual_seed(5)
    x = torch.randn(4, 64)
    g = torch.randn(4, 64)
    ref = torch.ops.aten.silu_backward(g, x)
    my = mlx_vulkan.ATEN_TABLE["silu_backward"](
        mx.array(g.numpy()), mx.array(x.numpy()))
    _cmp("silu_backward", my, ref)


def test_flash_cpu_bwd():
    torch.manual_seed(2)
    q = torch.randn(2, 4, 16, 32)
    k = torch.randn(2, 4, 16, 32)
    v = torch.randn(2, 4, 16, 32)
    g = torch.randn(2, 4, 16, 32)
    for causal in (False, True):
        out, lse = torch.ops.aten._scaled_dot_product_flash_attention_for_cpu(
            q, k, v, 0.0, causal)
        ref = torch.ops.aten._scaled_dot_product_flash_attention_for_cpu_backward(
            g, q, k, v, out, lse, 0.0, causal)
        my = mlx_vulkan.ATEN_TABLE["_scaled_dot_product_flash_attention_for_cpu_backward"](
            mx.array(g.numpy()), mx.array(q.numpy()), mx.array(k.numpy()),
            mx.array(v.numpy()), mx.array(out.numpy()), mx.array(lse.numpy()),
            0.0, causal)
        for tag, m, r in zip(("dq", "dk", "dv"), my, ref):
            _cmp(f"flash_bwd {tag} causal={causal}", m, r)




def test_flash_cpu_fwd_gqa():
    torch.manual_seed(11)
    q = torch.randn(2, 8, 16, 32)
    k = torch.randn(2, 4, 16, 32)
    v = torch.randn(2, 4, 16, 32)
    ref_out, ref_lse = torch.ops.aten._scaled_dot_product_flash_attention_for_cpu(
        q, k.repeat_interleave(2, dim=1), v.repeat_interleave(2, dim=1), 0.0, False)
    my_out, my_lse = mlx_vulkan.ATEN_TABLE["_scaled_dot_product_flash_attention_for_cpu"](
        mx.array(q.numpy()), mx.array(k.numpy()), mx.array(v.numpy()), 0.0, False)
    _cmp("flash_gqa_fwd out", my_out, ref_out)
    _cmp("flash_gqa_fwd lse", my_lse, ref_lse)


def test_flash_cpu_mask_and_dtype():
    torch.manual_seed(12)
    for dt in (torch.float32, torch.bfloat16):
        q = torch.randn(2, 4, 8, 16, dtype=dt)
        k = torch.randn(2, 4, 8, 16, dtype=dt)
        v = torch.randn(2, 4, 8, 16, dtype=dt)
        bmask = torch.ones(8, 8, dtype=torch.bool).tril()
        fmask = torch.where(bmask, 0.0, float("-inf")).expand(2, 4, 8, 8)
        for tag, am in (("bool", bmask), ("float", fmask)):
            if tag == "float":
                ref_out, ref_lse = torch.ops.aten._scaled_dot_product_flash_attention_for_cpu(
                    q, k, v, 0.0, False, attn_mask=am.to(dt))
            else:
                # aten flash_cpu on this torch rejects bool masks; math sdpa
                # gives the same keep/drop semantics, lse scored manually.
                ref_out = torch.nn.functional.scaled_dot_product_attention(
                    q, k, v, attn_mask=am)
                sc = torch.matmul(q.float(), k.float().transpose(-2, -1)) / 16 ** 0.5
                sc = sc.masked_fill(~am, float("-inf"))
                ref_lse = torch.logsumexp(sc, dim=-1)
            my_out, my_lse = mlx_vulkan.ATEN_TABLE["_scaled_dot_product_flash_attention_for_cpu"](
                _am(q), _am(k), _am(v), 0.0, False, attn_mask=_am(am))
            assert my_out.dtype == (mx.bfloat16 if dt == torch.bfloat16 else mx.float32), \
                f"out dtype {my_out.dtype}"
            assert my_lse.dtype == mx.float32, f"lse dtype {my_lse.dtype}"
            tol = 2e-2 if dt == torch.bfloat16 else TOL
            d_out = float((_tm(my_out).float() - ref_out.float()).abs().max())
            d_lse = float((_tm(my_lse) - ref_lse).abs().max())
            assert d_out < tol and d_lse < tol, f"{tag}/{dt}: {d_out:.3e} {d_lse:.3e}"
            print(f"PASS flash mask {tag} {dt} out={d_out:.3e} lse={d_lse:.3e}")


def _eff_ref(q, k, v, causal_off=0):
    # manual fp32 math reference: top-left causal, softmax@v + logsumexp.
    sc = torch.matmul(q.float(), k.float().transpose(-2, -1)) / q.shape[-1] ** 0.5
    sq, sk = q.shape[-2], k.shape[-2]
    keep = torch.arange(sk)[None, :] <= torch.arange(sq)[:, None] + causal_off
    sc = sc.masked_fill(~keep, float("-inf"))
    lse = torch.logsumexp(sc, dim=-1)
    return torch.softmax(sc, dim=-1).matmul(v.float()), lse


def test_efficient_attention_arity_and_causal():
    torch.manual_seed(13)
    q = torch.randn(1, 4, 6, 16)
    k = torch.randn(1, 4, 10, 16)
    v = torch.randn(1, 4, 10, 16)
    # no CPU kernel for the aten op on this build; manual top-left ref.
    ref_out, ref_lse = _eff_ref(q, k, v)
    my = mlx_vulkan.ATEN_TABLE["_scaled_dot_product_efficient_attention"](
        mx.array(q.numpy()), mx.array(k.numpy()), mx.array(v.numpy()),
        None, True, 0.0, True)
    assert len(my) == 4, f"efficient_attention must return 4-tuple, got {len(my)}"
    _cmp("eff out", my[0], ref_out)
    _cmp("eff lse", my[1], ref_lse)


def test_flash_cpu_bwd_dtype():
    torch.manual_seed(15)
    q32 = torch.randn(2, 4, 8, 16)
    k32 = torch.randn(2, 4, 8, 16)
    v32 = torch.randn(2, 4, 8, 16)
    g32 = torch.randn(2, 4, 8, 16)
    qb, kb, vb, gb = (t.bfloat16() for t in (q32, k32, v32, g32))
    out32, lse32 = torch.ops.aten._scaled_dot_product_flash_attention_for_cpu(
        q32, k32, v32, 0.0, False)
    ref = torch.ops.aten._scaled_dot_product_flash_attention_for_cpu_backward(
        g32, q32, k32, v32, out32, lse32, 0.0, False)
    my_out, my_lse = mlx_vulkan.ATEN_TABLE["_scaled_dot_product_flash_attention_for_cpu"](
        _am(qb), _am(kb), _am(vb), 0.0, False)
    my = mlx_vulkan.ATEN_TABLE["_scaled_dot_product_flash_attention_for_cpu_backward"](
        _am(gb), _am(qb), _am(kb), _am(vb), my_out, my_lse, 0.0, False)
    for tag, m, r in zip(("dq", "dk", "dv"), my, ref):
        assert m.dtype == mx.bfloat16, f"{tag} dtype {m.dtype}, want bfloat16"
        d = float((_tm(m) - r).abs().max())
        assert d < 2e-2, f"bwd bf16 {tag}: {d:.3e}"
        print(f"PASS flash_bwd bf16 {tag} maxdiff={d:.3e}")


def test_efficient_attention_forward_schema():
    torch.manual_seed(14)
    # aten._efficient_attention_forward takes BSHD (S != H catches swaps).
    B, S, H, D = 1, 5, 3, 8
    q = torch.randn(B, S, H, D)
    k = torch.randn(B, S, H, D)
    v = torch.randn(B, S, H, D)
    ref_out, ref_lse = _eff_ref(q.transpose(1, 2), k.transpose(1, 2),
                                v.transpose(1, 2))
    ref_out = ref_out.transpose(1, 2)  # back to BSHD; lse stays BHS
    my = mlx_vulkan.ATEN_TABLE["_efficient_attention_forward"](
        mx.array(q.numpy()), mx.array(k.numpy()), mx.array(v.numpy()),
        None, None, None, S, S, 0.0, 1, True)
    assert len(my) == 6, f"efficient_attention_forward must return 6-tuple, got {len(my)}"
    assert type(my[4]) is int and type(my[5]) is int,         f"max_seqlens must be SymInt, got {type(my[4])}, {type(my[5])}"
    assert my[4] == S and my[5] == S
    _cmp("eff_fwd out", my[0], ref_out)
    _cmp("eff_fwd lse", my[1], ref_lse)
    # 4-D bias stays (B, H, Sq, Sk) - H != Sq catches layout swaps.
    bias = torch.randn(B, H, S, S) * 0.5
    qb, kb, vb = (t_.transpose(1, 2) for t_ in (q, k, v))
    sc = torch.matmul(qb.float(), kb.float().transpose(-2, -1)) / D ** 0.5
    sc = sc + bias.float()
    ref_out_b = torch.softmax(sc, dim=-1).matmul(vb.float()).transpose(1, 2)
    ref_lse_b = torch.logsumexp(sc, dim=-1)
    my_b = mlx_vulkan.ATEN_TABLE["_efficient_attention_forward"](
        mx.array(q.numpy()), mx.array(k.numpy()), mx.array(v.numpy()),
        _am(bias), None, None, S, S, 0.0, 0, True)
    _cmp("eff_fwd bias out", my_b[0], ref_out_b)
    _cmp("eff_fwd bias lse", my_b[1], ref_lse_b)


def test_no_duplicate_table_keys():
    import ast as _ast, collections
    src = open(mlx_vulkan.__file__).read()
    tree = _ast.parse(src)
    dups = []
    for node in _ast.walk(tree):
        if isinstance(node, _ast.Dict):
            keys = collections.Counter(
                kk.value for kk in node.keys
                if isinstance(kk, _ast.Constant) and isinstance(kk.value, str))
            dups += [k for k, c in keys.items() if c > 1]
    # "log"/"t"/"tril" are pre-existing intentional overrides inherited from
    # main (later entries refine earlier fallbacks); this test guards against
    # NEW shadowing duplicates like the flash-for-cpu one this PR removes.
    dups = [k for k in set(dups) - {"log", "t", "tril"}]
    assert not dups, f"new duplicate keys shadowed within one table literal: {dups}"
    assert mlx_vulkan.ATEN_TABLE["_scaled_dot_product_flash_attention_for_cpu"] is \
        mlx_vulkan._sdpa_flash_cpu


def test_native_layer_norm_backward_lowered_in_training_graph():
    """PT-C census rerun: a LayerNorm training step through aot_autograd
    must dispatch native_layer_norm_backward through the MLX lowering -
    the wrapped ATEN_TABLE entry counts the calls and no
    'FALLBACK native_layer_norm_backward' record may appear."""
    import logging
    from torch._dynamo.backends.common import aot_autograd

    class TinyLN(nn.Module):
        def __init__(self):
            super().__init__()
            self.ln = nn.LayerNorm(8)
            self.fc = nn.Linear(8, 4)

        def forward(self, x):
            return self.fc(self.ln(x))

    torch.manual_seed(0)
    model = TinyLN()
    calls = []
    real = mlx_vulkan.ATEN_TABLE["native_layer_norm_backward"]

    def counting(*a, **k):
        calls.append(a)
        return real(*a, **k)

    mlx_vulkan.ATEN_TABLE["native_layer_norm_backward"] = counting
    records = []
    handler = logging.Handler()
    handler.emit = lambda record: records.append(record.getMessage())
    log = logging.getLogger("mlx_vulkan")
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    try:
        def lower(gm, ex):
            runner = mlx_vulkan.mlx_vulkan_backend(gm, ex,
                                                   return_all_outputs=True)

            def call(*inputs):
                flat = inputs
                if (len(inputs) == 1 and isinstance(inputs[0], (list, tuple))
                        and not torch.is_tensor(inputs[0])):
                    flat = tuple(inputs[0])
                return runner(*flat)

            call._boxed_call = True
            return call

        step_fn = torch.compile(model, backend=aot_autograd(
            fw_compiler=lower, bw_compiler=lower))
        x = torch.randn(2, 8)
        target = torch.randn(2, 4)
        loss = torch.nn.functional.mse_loss(step_fn(x), target)
        loss.backward()
    finally:
        mlx_vulkan.ATEN_TABLE["native_layer_norm_backward"] = real
        log.removeHandler(handler)

    assert calls, "native_layer_norm_backward never reached the MLX lowering"
    fallbacks = [r for r in records
                 if "FALLBACK" in r and "native_layer_norm_backward" in r]
    assert not fallbacks, f"the backward CPU-fell back: {fallbacks}"
    print(f"PASS census: {len(calls)} native_layer_norm_backward dispatches "
          f"through the MLX lowering, 0 fallback records")
def test_embedding_dense_backward():
    torch.manual_seed(6)
    cases = [
        (32, 16, 48, -1, False),
        (32, 16, 48, 3, False),
        (64, 32, 128, 7, True),
        (16, 8, 24, 0, True),
    ]
    for num_weights, feat, rows, padding_idx, scale in cases:
        idx = torch.randint(0, num_weights, (rows,))
        idx[0] = padding_idx if padding_idx >= 0 else idx[0]
        g = torch.randn(rows, feat)
        ref = torch.ops.aten.embedding_dense_backward(
            g, idx, num_weights, padding_idx, scale)
        my = mlx_vulkan.ATEN_TABLE["embedding_dense_backward"](
            mx.array(g.numpy()), mx.array(idx.numpy().astype(np.int64)),
            num_weights, padding_idx, scale)
        _cmp(f"emb_dense_bwd W{num_weights} f{feat} pad{padding_idx} scale={scale}",
             my, ref)


def test_select_backward():
    torch.manual_seed(7)
    cases = [
        ((2, 8, 64), 2, 3),
        ((4, 6), 1, 2),
        ((10,), 0, 9),
        ((4,), 0, 1),
        ((3, 5), -1, 4),
    ]
    for shape, dim, index in cases:
        g_shape = list(shape)
        del g_shape[dim]
        g = torch.randn(*g_shape) if g_shape else torch.randn(1)[0:0] + torch.zeros(())
        g = torch.randn(*g_shape) if g_shape else torch.zeros(())
        ref = torch.ops.aten.select_backward(g, list(shape), dim, index)
        my = mlx_vulkan.ATEN_TABLE["select_backward"](
            mx.array(g.numpy()), list(shape), dim, index)
        _cmp(f"select_backward {shape} dim={dim} idx={index}", my, ref)


def test_relu_inplace_and_boolean_dispatch():
    """PT-M salvage (superseded #812): the relu_/relu_ aten lowerings match
    CPU and sit in the always-lower gate, and a boolean_dispatch'd
    F.max_pool2d(return_indices=True) call unwraps to the inner aten
    function so the executor lowers it instead of CPU-falling back."""
    torch.manual_seed(7)
    x = torch.randn(2, 4, 16, 16)
    ref = torch.relu(x)
    _cmp("relu", mlx_vulkan.ATEN_TABLE["relu"](mx.array(x.numpy())), ref)
    _cmp("relu_", mlx_vulkan.ATEN_TABLE["relu_"](mx.array(x.numpy())), ref)
    assert {"relu", "relu_"} <= mlx_vulkan._ALWAYS_LOWER

    tgt = mlx_vulkan._bd_inner(
        F.max_pool2d, (x,), {"kernel_size": 2, "stride": 2, "return_indices": True})
    assert tgt is not F.max_pool2d, "F.max_pool2d is not boolean_dispatch'd on this torch"
    tn = getattr(tgt, "__name__", "")
    assert "max_pool2d" in tn, tn
    lowered = mlx_vulkan.FUNC_TABLE_BY_NAME.get(tn) or mlx_vulkan.ATEN_TABLE.get(tn)
    assert lowered is not None, f"no lowering for unwrapped {tn}"
    out, idx = F.max_pool2d(x, 2, return_indices=True)
    my_out, my_idx = lowered(mx.array(x.numpy()), 2, 2, 0, 1, False)
    _cmp("bd.max_pool2d", my_out, out)
    assert np.array_equal(np.array(my_idx), idx.numpy())


def test_norm_dist_backward_family():
    """PT-AL-nb: norm/dist/dropout/rrelu backward + helpers vs CPU aten."""
    T = mlx_vulkan.ATEN_TABLE
    torch.manual_seed(0)
    a = torch.ops.aten
    # batch_norm_backward: train (save stats) and eval (running stats)
    x = torch.randn(2, 3, 4, 5); w = torch.randn(3)
    go = torch.randn(2, 3, 4, 5)
    rm = torch.randn(3); rv = torch.rand(3) + 0.5
    sm = torch.randn(3); siv = torch.rand(3) + 0.5
    for upd in (True, False):
        ref = a.batch_norm_backward(go, x, w, rm, rv, sm, siv, upd, 1e-5,
                                    [True, True, True], torch.empty(0))
        got = T["batch_norm_backward"](_am(go), _am(x), _am(w), _am(rm), _am(rv),
                                       _am(sm), _am(siv), upd, 1e-5,
                                       [True, True, True], None)
        for i, tag in enumerate(("dx", "dw", "db")):
            _cmp(f"bn_bw_{tag}_u{upd}", got[i], ref[i])

    # native_group_norm_backward
    N, C, HW, G = 2, 6, 20, 3
    xg = torch.randn(N, C, HW); gog = torch.randn(N, C, HW)
    mean = torch.randn(N, G); rstd = torch.rand(N, G) + 0.5
    gam = torch.randn(C)
    ref = a.native_group_norm_backward(gog, xg, mean, rstd, gam, N, C, HW, G,
                                       [True, True, True])
    got = T["native_group_norm_backward"](_am(gog), _am(xg), _am(mean),
                                          _am(rstd), _am(gam), N, C, HW, G,
                                          [True, True, True])
    for i, tag in enumerate(("dx", "dg", "db")):
        _cmp(f"gn_bw_{tag}", got[i], ref[i])

    # triangular_solve: 4 flag combos
    A = torch.randn(4, 4).triu() + torch.eye(4) * 2
    B = torch.randn(4, 3)
    for up, tr, un in ((True, False, False), (False, False, False),
                       (True, True, False), (True, False, True)):
        ref = a.triangular_solve(B, A, upper=up, transpose=tr,
                                 unitriangular=un)
        got = T["triangular_solve"](_am(B), _am(A), up, tr, un)
        _cmp(f"tsol_{up}{tr}{un}", got[0], ref[0])
        _cmp(f"tsolA_{up}{tr}{un}", got[1], ref[1])

    # rrelu_with_noise family (eval only for forward)
    xr = torch.randn(3, 8) - 0.5
    noise = torch.rand(3, 8)
    _cmp("rrelu_ev", T["rrelu_with_noise"](_am(xr), _am(noise), 0.125, 0.333,
                                           False, None),
         a.rrelu_with_noise(xr, noise.clone(), 0.125, 0.333, False))
    got = T["rrelu_with_noise_functional"](_am(xr), _am(noise), 0.125, 0.333,
                                           False, None)
    ref = a.rrelu_with_noise_functional(xr, noise.clone(), 0.125, 0.333,
                                        False, None)
    _cmp("rrelu_fn", got[0], ref[0])
    _cmp("rrelu_fn_noise", got[1], ref[1])
    gr = torch.randn(3, 8)
    for tr in (True, False):
        _cmp(f"rrelu_bw_{tr}",
             T["rrelu_with_noise_backward"](_am(gr), _am(xr), _am(noise),
                                            0.125, 0.333, tr, False),
             a.rrelu_with_noise_backward(gr, xr, noise, 0.125, 0.333, tr, False))

    # dropout eval paths
    xi = torch.randn(3, 4)
    _cmp("adrop_ev", T["alpha_dropout"](_am(xi), 0.3, False),
         a.alpha_dropout(xi, 0.3, False))
    got = T["native_dropout"](_am(xi), 0.3, False)
    ref = a.native_dropout(xi, 0.3, False)
    _cmp("ndrop_ev", got[0], ref[0])
    assert bool(np.all(np.array(got[1]) == ref[1].numpy())), "ndrop mask"

    # distance family
    x1 = torch.randn(2, 4, 3); x2 = torch.randn(2, 5, 3)
    _cmp("euc", T["_euclidean_dist"](_am(x1), _am(x2)),
         a._euclidean_dist(x1, x2))
    for p_ in (1.0, 2.0, 0.5, float("inf"), 0.0):
        _cmp(f"cdist_p{p_}", T["_cdist_forward"](_am(x1), _am(x2), p_, None),
             a._cdist_forward(x1, x2, p_, None))
    gd = torch.randn(2, 4, 5)
    for p_ in (1.0, 2.0, 0.5, float("inf")):
        d = a._cdist_forward(x1, x2, p_, None)
        _cmp(f"cdist_bw_p{p_}",
             T["_cdist_backward"](_am(gd), _am(x1), _am(x2), p_, _am(d)),
             a._cdist_backward(gd, x1, x2, p_, d))
    xp = torch.randn(6, 4)
    for p_ in (2.0, float("inf")):
        ref = a._pdist_forward(xp, p_)
        _cmp(f"pdist_p{p_}", T["_pdist_forward"](_am(xp), p_), ref)
    gp = torch.randn(15)
    pd = a._pdist_forward(xp, 2.0)
    _cmp("pdist_bw", T["_pdist_backward"](_am(gp), _am(xp), 2.0, _am(pd)),
         a._pdist_backward(gp, xp, 2.0, pd))

    # _batch_norm functional helpers
    ref = a._batch_norm_no_update(x, w, None, rm, rv, 0.1, 1e-5)
    got = T["_batch_norm_no_update"](_am(x), _am(w), None, _am(rm), _am(rv),
                                     0.1, 1e-5)
    _cmp("bn_nu", got[0], ref[0])
    ref = a._batch_norm_with_update_functional(x, w, None, rm, rv, 0.1, 1e-5)
    got = T["_batch_norm_with_update_functional"](_am(x), _am(w), None,
                                                  _am(rm), _am(rv), 0.1, 1e-5)
    for i, tag in enumerate(("out", "sm", "siv", "", "rm", "rv")):
        if tag:
            _cmp(f"bn_wu_{tag}", got[i], ref[i])
def test_pool_backward_family():
    """PT-AL-bw3: pool backwards vs CPU aten (allclose 1e-5)."""
    T = mlx_vulkan.ATEN_TABLE
    torch.manual_seed(0)
    a = torch.ops.aten
    x = torch.randn(2, 3, 4, 5)
    for osize in ((2, 2), (3, 3)):
        _, idx = a.adaptive_max_pool2d(x, osize)
        g = torch.randn(2, 3, *osize)
        _cmp(f"admp2d_bw{osize}",
             T["adaptive_max_pool2d_backward"](_am(g), _am(x), _am(idx)),
             a.adaptive_max_pool2d_backward(g, x, idx))

    x3 = torch.randn(2, 2, 3, 4, 3)
    _, idx3 = a.adaptive_max_pool3d(x3, (2, 2, 2))
    g3 = torch.randn(2, 2, 2, 2, 2)
    _cmp("admp3d_bw",
         T["adaptive_max_pool3d_backward"](_am(g3), _am(x3), _am(idx3)),
         a.adaptive_max_pool3d_backward(g3, x3, idx3))

    x4 = torch.randn(1, 2, 4, 4, 4)
    _, idx4 = a.max_pool3d_with_indices(x4, (2, 2, 2), (1, 1, 1), (0, 0, 0),
                                        (1, 1, 1), False)
    g4 = torch.randn(1, 2, 3, 3, 3)
    _cmp("mp3d_idx_bw",
         T["max_pool3d_with_indices_backward"](_am(g4), _am(x4), (2, 2, 2),
                                               (1, 1, 1), (0, 0, 0), (1, 1, 1),
                                               False, _am(idx4)),
         a.max_pool3d_with_indices_backward(g4, x4, (2, 2, 2), (1, 1, 1),
                                            (0, 0, 0), (1, 1, 1), False, idx4))
    _, idx5 = a.max_pool3d_with_indices(x4, (2, 2, 2), (2, 2, 2), (1, 1, 1),
                                        (1, 1, 1), False)
    g5 = torch.randn(1, 2, 3, 3, 3)
    _cmp("mp3d_idx_bw_pad",
         T["max_pool3d_with_indices_backward"](_am(g5), _am(x4), (2, 2, 2),
                                               (2, 2, 2), (1, 1, 1), (1, 1, 1),
                                               False, _am(idx5)),
         a.max_pool3d_with_indices_backward(g5, x4, (2, 2, 2), (2, 2, 2),
                                            (1, 1, 1), (1, 1, 1), False, idx5))

    xa = torch.randn(1, 2, 4, 4, 4)
    for cip in (True, False):
        go = torch.randn(1, 2, 3, 3, 3)
        _cmp(f"avg3_bw_cip{cip}",
             T["avg_pool3d_backward"](_am(go), _am(xa), (2, 2, 2), (1, 1, 1),
                                      (0, 0, 0), False, cip, None),
             a.avg_pool3d_backward(go, xa, (2, 2, 2), (1, 1, 1), (0, 0, 0),
                                   False, cip, None))
    go2 = torch.randn(1, 2, 5, 5, 5)
    _cmp("avg3_bw_pad",
         T["avg_pool3d_backward"](_am(go2), _am(xa), (2, 2, 2), (1, 1, 1),
                                  (1, 1, 1), False, False, None),
         a.avg_pool3d_backward(go2, xa, (2, 2, 2), (1, 1, 1), (1, 1, 1),
                               False, False, None))
    _cmp("avg3_bw_div",
         T["avg_pool3d_backward"](_am(go), _am(xa), (2, 2, 2), (1, 1, 1),
                                  (0, 0, 0), False, False, 4),
         a.avg_pool3d_backward(go, xa, (2, 2, 2), (1, 1, 1), (0, 0, 0),
                               False, False, 4))



def test_pad_view_backward_family():
    """PT-AL-bw2: pad/upsample/unfold/diagonal/masked_scatter/dropout
    backwards vs CPU aten (allclose 1e-5)."""
    T = mlx_vulkan.ATEN_TABLE
    torch.manual_seed(0)
    a = torch.ops.aten

    x = torch.randn(2, 3, 5)
    g = torch.randn(2, 3, 9)
    _cmp("reflect1d_bw", T["reflection_pad1d_backward"](_am(g), _am(x), (3, 1)),
         a.reflection_pad1d_backward(g, x, (3, 1)))
    _cmp("replic1d_bw", T["replication_pad1d_backward"](_am(g), _am(x), (3, 1)),
         a.replication_pad1d_backward(g, x, (3, 1)))

    x2 = torch.randn(2, 3, 4)
    g2 = torch.randn(2, 4, 8)
    _cmp("reflect2d_bw", T["reflection_pad2d_backward"](_am(g2), _am(x2), (2, 2, 1, 0)),
         a.reflection_pad2d_backward(g2, x2, (2, 2, 1, 0)))
    _cmp("replic2d_bw", T["replication_pad2d_backward"](_am(g2), _am(x2), (2, 2, 1, 0)),
         a.replication_pad2d_backward(g2, x2, (2, 2, 1, 0)))

    x3 = torch.randn(2, 3, 4, 5)
    g3 = torch.randn(2, 3, 4, 8)
    _cmp("replic3d_bw", T["replication_pad3d_backward"](_am(g3), _am(x3), (2, 1, 0, 0, 0, 0)),
         a.replication_pad3d_backward(g3, x3, (2, 1, 0, 0, 0, 0)))

    go = torch.randn(1, 2, 6, 9)
    _cmp("up2d_nearest_bw",
         T["upsample_nearest2d_backward"](_am(go), (6, 9), (1, 2, 3, 4)),
         a.upsample_nearest2d_backward(go, (6, 9), (1, 2, 3, 4)))
    _cmp("up2d_nearest_bw_sc",
         T["upsample_nearest2d_backward"](_am(go), (6, 9), (1, 2, 3, 4), 0.5, 0.75),
         a.upsample_nearest2d_backward(go, (6, 9), (1, 2, 3, 4), 0.5, 0.75))

    gu = torch.arange(6.0).reshape(3, 2) + 1
    _cmp("unfold_bw_1d", T["unfold_backward"](_am(gu), (4,), 0, 2, 1),
         a.unfold_backward(gu, (4,), 0, 2, 1))
    g2d = torch.arange(16.0).reshape(2, 4, 2) + 1
    _cmp("unfold_bw_2d", T["unfold_backward"](_am(g2d), (2, 5), 1, 2, 1),
         a.unfold_backward(g2d, (2, 5), 1, 2, 1))
    g3d = torch.arange(16.0).reshape(2, 2, 2, 2) + 1
    _cmp("unfold_bw_3d", T["unfold_backward"](_am(g3d), (2, 2, 4), 2, 2, 2),
         a.unfold_backward(g3d, (2, 2, 4), 2, 2, 2))

    gd = torch.tensor([1., 2., 3., 4.])
    _cmp("diag_bw_off1", T["diagonal_backward"](_am(gd), (4, 5), 1, 0, 1),
         a.diagonal_backward(gd, (4, 5), 1, 0, 1))
    gd2 = torch.tensor([5., 6.])
    _cmp("diag_bw_off-2", T["diagonal_backward"](_am(gd2), (4, 5), -2, 0, 1),
         a.diagonal_backward(gd2, (4, 5), -2, 0, 1))
    gd3 = torch.arange(6.0).reshape(2, 3) + 1
    _cmp("diag_bw_3d", T["diagonal_backward"](_am(gd3), (2, 3, 3), 0, 1, 2),
         a.diagonal_backward(gd3, (2, 3, 3), 0, 1, 2))

    gm = torch.tensor([10., 20., 30., 40.])
    mk = torch.tensor([True, False, True, False])
    _cmp("masked_scatter_bw", T["masked_scatter_backward"](_am(gm), _am(mk), (4,)),
         a.masked_scatter_backward(gm, mk, (4,)))

    gdr = torch.tensor([10., 20., 30., 40.])
    mk2 = torch.tensor([True, False, True, False])
    _cmp("dropout_bw", T["native_dropout_backward"](_am(gdr), _am(mk2), 2.0),
         a.native_dropout_backward(gdr, mk2, 2.0))

def test_elementwise_loss_backward_family():
    """PT-AL-bw: loss/activation backward ops vs CPU aten (allclose 1e-5)."""
    T = mlx_vulkan.ATEN_TABLE
    torch.manual_seed(0)
    a = torch.ops.aten

    g = torch.randn(2, 4)
    x8 = torch.randn(2, 8)
    _cmp("glu_backward", T["glu_backward"](_am(g), _am(x8), 1),
         a.glu_backward(g, x8, 1))

    x = torch.tensor([-2.0, -1.0, -0.5, 0.5, 1.0, 2.0])
    g1 = torch.ones(6)
    _cmp("hardtanh_backward", T["hardtanh_backward"](_am(g1), _am(x), -1.0, 1.0),
         a.hardtanh_backward(g1, x, -1.0, 1.0))

    xl = torch.tensor([-1.0, 0.0, 2.0])
    g3 = torch.ones(3)
    _cmp("leaky_relu_backward", T["leaky_relu_backward"](_am(g3), _am(xl), 0.1, False),
         a.leaky_relu_backward(g3, xl, 0.1, False))
    _cmp("leaky_relu_backward_res", T["leaky_relu_backward"](_am(g3), _am(xl), 0.1, True),
         a.leaky_relu_backward(g3, xl, 0.1, True))

    xg = torch.tensor([1e-4, 0.25, 0.5, 0.999999])
    g4 = torch.ones(4)
    _cmp("logit_backward_eps", T["logit_backward"](_am(g4), _am(xg), 1e-3),
         a.logit_backward(g4, xg, 1e-3))
    _cmp("logit_backward", T["logit_backward"](_am(g4), _am(xg), None),
         a.logit_backward(g4, xg))

    xs = torch.tensor([-3.0, -0.5, 0.0, 2.0])
    buf = torch.exp(-xs.abs())
    _cmp("log_sigmoid_backward",
         T["log_sigmoid_backward"](_am(g4), _am(xs), _am(buf)),
         a.log_sigmoid_backward(g4, xs, buf))

    xm = torch.tensor([-5.0, -1.0, 0.0, 1.0, 8.0])
    g5 = torch.ones(5)
    _cmp("mish_backward", T["mish_backward"](_am(g5), _am(xm)),
         a.mish_backward(g5, xm))
    _cmp("mish_backward_bf16",
         T["mish_backward"](_am(g5), _am(xm.bfloat16())),
         a.mish_backward(g5, xm.bfloat16()).float())

    xe = torch.randn(2, 3)
    te = torch.randn(2, 3)
    for red in (0, 1, 2):
        gs = torch.tensor(1.7) if red else torch.randn(2, 3)
        _cmp(f"mse_loss_backward_r{red}", T["mse_loss_backward"](_am(gs), _am(xe), _am(te), red),
             a.mse_loss_backward(gs, xe, te, red))
        _cmp(f"smooth_l1_backward_r{red}", T["smooth_l1_loss_backward"](_am(gs), _am(xe), _am(te), red, 1.0),
             a.smooth_l1_loss_backward(gs, xe, te, red, 1.0))
        _cmp(f"soft_margin_backward_r{red}", T["soft_margin_loss_backward"](_am(gs), _am(xe), _am(te), red),
             a.soft_margin_loss_backward(gs, xe, te, red))
        _cmp(f"huber_backward_r{red}", T["huber_loss_backward"](_am(gs), _am(xe), _am(te), red, 1.5),
             a.huber_loss_backward(gs, xe, te, red, 1.5))

    xb = torch.tensor([[0.5, 0.2, 0.9], [0.1, 0.6, 0.4]])
    tb = torch.tensor([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
    wb = torch.tensor([[1.0, 2.0, 0.5], [1.0, 1.0, 3.0]])
    for red in (0, 1, 2):
        gs = torch.tensor(0.9) if red else torch.randn(2, 3)
        _cmp(f"bce_backward_r{red}", T["binary_cross_entropy_backward"](_am(gs), _am(xb), _am(tb), None, red),
             a.binary_cross_entropy_backward(gs, xb, tb, None, red))
    _cmp("bce_backward_weight",
         T["binary_cross_entropy_backward"](_am(torch.ones(2, 3)), _am(xb), _am(tb), _am(wb), 0),
         a.binary_cross_entropy_backward(torch.ones(2, 3), xb, tb, wb, 0))


def test_nll_loss2d_backward():
    """PT-AL-bw: N-d nll backward — 4-D input, weight, ignore_index,
    total_weight — vs CPU aten."""
    T = mlx_vulkan.ATEN_TABLE
    torch.manual_seed(0)
    a = torch.ops.aten
    x = torch.randn(2, 4, 2, 3)
    tgt = torch.tensor([[[0, 1, 2], [2, -100, 1]], [[1, 3, 0], [2, 0, 3]]])
    w = torch.tensor([1.0, 2.0, 3.0, 4.0])
    tw = torch.tensor(18.0)
    for red in (0, 1, 2):
        go = torch.randn(2, 2, 3) if red == 0 else torch.tensor(2.5)
        _cmp(f"nll2d_bw_r{red}_w",
             T["nll_loss2d_backward"](_am(go), _am(x), _am(tgt), _am(w), red, -100, _am(tw)),
             a.nll_loss2d_backward(go, x, tgt, w, red, -100, tw))
        _cmp(f"nll2d_bw_r{red}",
             T["nll_loss2d_backward"](_am(go), _am(x), _am(tgt), None, red, -100, _am(tw)),
             a.nll_loss2d_backward(go, x, tgt, None, red, -100, tw))
    # 2-D nll_loss_backward stays covered (weight now admitted too)
    x2 = torch.randn(3, 5)
    t2 = torch.tensor([0, 2, -100])
    _cmp("nll_bw_2d_w",
         T["nll_loss_backward"](_am(torch.tensor(1.5)), _am(x2), _am(t2),
                                _am(torch.arange(5.0) + 1), 2, -100,
                                _am(torch.tensor(9.0))),
         a.nll_loss_backward(torch.tensor(1.5), x2, t2,
                             torch.arange(5.0) + 1, 2, -100,
                             torch.tensor(9.0)))


def test_backward_edge_gates():
    """Review pins: nll_loss_backward defers on a target outside [0, C)
    that is not ignore_index (aten device-asserts), and logit_backward's
    eps gate is inclusive at the boundary (g/(eps(1-eps)), not 0)."""
    a = torch.ops.aten
    x = mx.zeros((2, 5))
    try:
        mlx_vulkan._nll_loss_backward(mx.ones((2,)), x,
                                      mx.array([3, 7]), None, 0, -100,
                                      mx.array(1.0))
        raise AssertionError("out-of-range target did not defer")
    except NotImplementedError:
        pass
    out = mlx_vulkan._nll_loss_backward(mx.ones((2,)), x,
                                        mx.array([3, -100]), None, 0, -100,
                                        mx.array(1.0))
    assert tuple(out.shape) == (2, 5), out.shape
    eps = 0.1
    xt = torch.tensor([eps, 1.0 - eps, 0.5])
    ref = a.logit_backward(torch.tensor([1.0]), xt, eps)
    got = mlx_vulkan._logit_backward(mx.array([1.0]),
                                     mx.array([eps, 1.0 - eps, 0.5]), eps)
    _cmp("logit_backward_eps_boundary", got, ref)



if __name__ == "__main__":
    test_native_layer_norm_backward()
    test_embedding_dense_backward()
    test_select_backward()
    test_flash_cpu_fwd()
    test_flash_cpu_bwd()
    test_flash_cpu_bwd_gqa()
    test_slice_backward()
    test_slice_backward_clamp()
    test_flash_cpu_causal_rect()
    test_silu_backward()
    test_flash_cpu_fwd_gqa()
    test_flash_cpu_mask_and_dtype()
    test_efficient_attention_arity_and_causal()
    test_flash_cpu_bwd_dtype()
    test_efficient_attention_forward_schema()
    test_no_duplicate_table_keys()
    test_relu_inplace_and_boolean_dispatch()
    test_native_layer_norm_backward_bf16_and_fp32()
    test_native_layer_norm_backward_lowered_in_training_graph()
    test_norm_dist_backward_family()
    test_pool_backward_family()
    test_pad_view_backward_family()
    test_elementwise_loss_backward_family()
    test_nll_loss2d_backward()
    test_backward_edge_gates()
    print("ALL PASS")


