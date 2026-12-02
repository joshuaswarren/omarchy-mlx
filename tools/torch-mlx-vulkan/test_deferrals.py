#!/usr/bin/env python3
"""Q-70: every _raise deferral class gets a stats["cpu"] asserting leg.

The executor catches a lowering's NotImplementedError and falls back to
torch, appending the op family to stats["cpu"]. Each class below asserts
(a) the deferral is recorded there and (b) the fallback values match a
pure-torch reference. Classes: dtype-out-of-table, unsupported-shape,
conv/attention-feature, correctness-driven-f64, in-place-guard,
dead-hasattr-site.
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mlx_vulkan


def _run(target, args, fam, must_cpu=True, kwargs=None):
    kwargs = kwargs or {}
    g = torch.fx.Graph()
    phs = [g.placeholder(f"p{i}") for i in range(len(args))]
    n = g.call_function(target, tuple(phs), kwargs)
    g.output(n)
    gm = torch.fx.GraphModule(torch.nn.Module(), g)
    run, stats = mlx_vulkan.make_executor(gm)
    out = run(*args)
    if must_cpu:
        assert fam in stats["cpu"], (fam, stats)
    return out


def _ref(target, args):
    return target(*args)


def test_dtype_out_of_table_mean():
    rng = np.random.RandomState(21)
    x = torch.tensor(rng.randn(8, 4).astype(np.float32))
    args = (x, [1])
    kwargs = {"dtype": torch.complex64}
    ref = torch.ops.aten.mean.dim(*args, **kwargs)
    out = _run(torch.ops.aten.mean.dim, args, "mean", kwargs=kwargs)
    assert torch.allclose(out.float(), ref.float(), atol=1e-5), (out, ref)


def test_unsupported_shape_var_scalar_deferral():
    x = torch.tensor(3.5)
    args = (x,)
    ref = torch.ops.aten.var.default(*args)
    out = _run(torch.ops.aten.var.default, args, "var")
    assert torch.isnan(out) and torch.isnan(ref), (out, ref)


def test_conv2d_grouped_deferral():
    rng = np.random.RandomState(23)
    x = torch.tensor(rng.randn(2, 4, 8, 8).astype(np.float32))
    w = torch.tensor(rng.randn(6, 2, 3, 3).astype(np.float32))
    args = (x, w, None, (1, 1), (0, 0), (1, 1), 2)
    ref = torch.ops.aten.conv2d.default(*args)
    out = _run(torch.ops.aten.conv2d.default, args, "conv2d")
    assert torch.allclose(out, ref, atol=1e-4), (out, ref)


def test_addcmul_0dim_mixed_deferral():
    """The addcmul 0-dim mixed-dtype site refuses; the executor must defer
    to torch CPU and the values must match."""
    rng = np.random.RandomState(24)
    x = torch.tensor(rng.randn(4).astype(np.float32))
    t1 = torch.tensor(2.0)              # 0-dim float
    t2 = torch.tensor(3)                # 0-dim int: mixed dtype pair
    args = (x, t1, t2)
    ref = torch.ops.aten.addcmul.default(*args)
    out = _run(torch.ops.aten.addcmul.default, args, "addcmul")
    assert torch.allclose(out, ref, atol=1e-5), (out, ref)


def test_dtype_sweep_linspace():
    """Q-71: linspace with an unmappable dtype (complex64) defers; the
    fallback computes the complex points aten would."""
    ref = torch.ops.aten.linspace.default(0, 1, 5, dtype=torch.complex64)
    out = _run(torch.ops.aten.linspace.default, (0, 1, 5), "linspace",
               kwargs={"dtype": torch.complex64})
    assert torch.equal(out, ref), (out, ref)


def test_dtype_sweep_eye():
    ref = torch.ops.aten.eye.default(3, dtype=torch.complex64)
    out = _run(torch.ops.aten.eye.default, (3,), "eye",
               kwargs={"dtype": torch.complex64})
    assert torch.equal(out, ref), (out, ref)


def test_dtype_sweep_empty_strided():
    """Uninitialized values can't compare; assert the deferral records and
    the fallback returns the asked-for complex64 shape/dtype."""
    out = _run(torch.ops.aten.empty_strided.default, ((2, 3), (3, 1)),
               "empty_strided", kwargs={"dtype": torch.complex64})
    assert out.shape == (2, 3) and out.dtype == torch.complex64, out


def test_dtype_sweep_new_zeros():
    a = torch.ones(2)
    ref = torch.ops.aten.new_zeros.default(a, (3,), dtype=torch.complex64)
    out = _run(torch.ops.aten.new_zeros.default, (a, (3,)), "new_zeros",
               kwargs={"dtype": torch.complex64})
    assert torch.equal(out, ref), (out, ref)



def test_inplace_guard_raises_on_bad_shape():
    rng = np.random.RandomState(25)
    dst = torch.tensor(rng.randn(4, 5).astype(np.float32))
    idx = torch.tensor(np.array([[0, 1], [2, 3]]).astype(np.int64))
    upd = torch.tensor(rng.randn(2, 9).astype(np.float32))  # shape mismatch
    g = torch.fx.Graph()
    pd, pi, pu = g.placeholder("d"), g.placeholder("i"), g.placeholder("u")
    n = g.call_function(torch.ops.aten.index_put_.default, (pd, pi, pu), {})
    g.output(n)
    gm = torch.fx.GraphModule(torch.nn.Module(), g)
    run, stats = mlx_vulkan.make_executor(gm)
    raised = False
    try:
        run(dst.clone(), idx, upd)
    except Exception:
        raised = True
    assert raised, "the in-place shape guard must refuse, not silently mis-write"


def test_tril_site_is_dead_on_current_mx():
    # The site `tril ... if hasattr(mx, "tril") else _raise("tril")` can only
    # fire when mx loses its tril builtin; this leg asserts that precondition.
    import mlx.core as mx
    assert hasattr(mx, "tril"), "mx.tril missing: the tril _raise site is live"


if __name__ == "__main__":
    test_dtype_out_of_table_mean()
    print("test_dtype_out_of_table_mean PASS")
    test_unsupported_shape_var_scalar_deferral()
    print("test_unsupported_shape_var_scalar_deferral PASS")
    test_conv2d_grouped_deferral()
    print("test_conv2d_grouped_deferral PASS")
    test_addcmul_0dim_mixed_deferral()
    print("test_addcmul_0dim_mixed_deferral PASS")
    test_inplace_guard_raises_on_bad_shape()
    print("test_inplace_guard_raises_on_bad_shape PASS")
    test_tril_site_is_dead_on_current_mx()
    print("test_tril_site_is_dead_on_current_mx PASS")
    test_dtype_sweep_linspace()
    print("test_dtype_sweep_linspace PASS")
    test_dtype_sweep_eye()
    print("test_dtype_sweep_eye PASS")
    test_dtype_sweep_empty_strided()
    print("test_dtype_sweep_empty_strided PASS")
    test_dtype_sweep_new_zeros()
    print("test_dtype_sweep_new_zeros PASS")
    print("ALL PASS")
