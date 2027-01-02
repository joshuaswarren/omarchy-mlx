#!/usr/bin/env python3
"""Parity tests for the topk/multinomial lowerings in mlx_vulkan.

Runs under plain python3 (no pytest needed) or pytest.
Requires torch + mlx on the path; run from this directory or set
PYTHONPATH to it.
"""
import math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import mlx.core as mx
import mlx_vulkan


def _np(a):
    return np.array(a)


def _provenance():
    # AGENTS.md: a parity result travels with the loaded binary's identity.
    # Prefer the repo gate (libmlx hash vs the wheel's RECORD); a bare file
    # copy outside the tree falls back to a direct libmlx hash.
    scripts = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           os.pardir, os.pardir, "scripts")
    if os.path.exists(os.path.join(scripts, "mlx_provenance.py")):
        sys.path.insert(0, scripts)
        import mlx_provenance
        print("provenance:", mlx_provenance.provenance_line(
            mlx_provenance.installed_provenance()))
        return
    import hashlib
    lib = os.path.join(os.path.dirname(mx.__file__), "lib", "libmlx.so")
    h = hashlib.sha256(open(lib, "rb").read()).hexdigest()[:16]
    print(f"provenance: mx={mx.__version__} libmlx sha256:{h} "
          "(source build, no RECORD)")


def test_topk():
    rng = np.random.RandomState(0)
    x = rng.randn(4, 7).astype(np.float32)
    for k, dim in ((1, 0), (3, 0), (1, 1), (3, 1), (7, 1), (2, -1)):
        vals, idx = mlx_vulkan._topk(mx.array(x), k, dim)
        tv, ti = torch.topk(torch.tensor(x), k, dim)
        assert np.allclose(_np(vals), tv.numpy()), (k, dim)
        assert np.array_equal(_np(idx), ti.numpy()), (k, dim)
    # largest=False
    vals, idx = mlx_vulkan._topk(mx.array(x), 3, 1, largest=False)
    tv, ti = torch.topk(torch.tensor(x), 3, 1, largest=False)
    assert np.allclose(_np(vals), tv.numpy())
    assert np.array_equal(_np(idx), ti.numpy())
    # 3-D, middle dim
    x3 = rng.randn(2, 5, 3).astype(np.float32)
    vals, idx = mlx_vulkan._topk(mx.array(x3), 2, 1)
    tv, ti = torch.topk(torch.tensor(x3), 2, 1)
    assert np.allclose(_np(vals), tv.numpy())
    assert np.array_equal(_np(idx), ti.numpy())
    print("test_topk PASS")


def test_mode():
    rng = np.random.RandomState(1)
    # fp32 with duplicates: value must match torch.mode, index must point at
    # a position holding the mode value (torch's exact duplicate pick is not
    # stable-defined; the value and the position's value are the contract)
    x = rng.randn(4, 9).astype(np.float32)
    x[0, 0] = x[0, 1] = x[0, 2] = 0.5
    x[1, :] = [1.0, 1.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 3.0]  # tie 3/3 -> smallest 2.0
    for dim in (1, 0, -1):
        vals, idx = mlx_vulkan._mode(mx.array(x), dim)
        tv, ti = torch.mode(torch.tensor(x), dim)
        assert np.allclose(_np(vals), tv.numpy()), (dim, _np(vals), tv.numpy())
        got = _np(idx)
        # every returned index must point at a position holding the mode value
        deff = dim % x.ndim
        gax = got.reshape([1 if i == deff else got.size for i in range(x.ndim)])
        held = np.take_along_axis(x, gax, axis=deff)
        assert np.array_equal(held.reshape(-1), np.broadcast_to(
            tv.reshape(-1).numpy(), held.size)), (dim, held.reshape(-1))
    # int64
    xi = rng.randint(0, 4, size=(3, 11)).astype(np.int64)
    vi, ii = mlx_vulkan._mode(mx.array(xi), 1)
    tvi, tii = torch.mode(torch.tensor(xi), 1)
    assert np.array_equal(_np(vi), tvi.numpy())
    assert np.array_equal(_np(ii), tii.numpy()), (_np(ii), tii.numpy())
    # 1-D, keepdim both ways
    x1 = np.array([7, 7, 7, 1, 2], dtype=np.int64)
    v1, i1 = mlx_vulkan._mode(mx.array(x1), keepdim=True)
    tv1, ti1 = torch.mode(torch.tensor(x1), keepdim=True)
    assert v1.shape == tv1.shape and np.array_equal(_np(v1), tv1.numpy())
    v2, i2 = mlx_vulkan._mode(mx.array(x1), 0, keepdim=False)
    assert v2.shape == torch.mode(torch.tensor(x1), 0).values.shape
    assert int(_np(v2)) == 7
    # 3-D middle dim
    x3 = rng.randint(0, 3, size=(2, 5, 3)).astype(np.int64)
    v3, i3 = mlx_vulkan._mode(mx.array(x3), 1)
    tv3, ti3 = torch.mode(torch.tensor(x3), 1)
    assert np.array_equal(_np(v3), tv3.numpy())
    assert np.array_equal(_np(i3), ti3.numpy())
    print("test_mode PASS")


def test_kthvalue():
    rng = np.random.RandomState(2)
    # fp32 distinct values: value and index must match exactly
    x = rng.randn(4, 9).astype(np.float32)
    for k, dim in ((1, 1), (3, 1), (5, 1), (2, 0), (1, 0), (4, -1)):
        vals, idx = mlx_vulkan._kthvalue(mx.array(x), k, dim)
        tv, ti = torch.kthvalue(torch.tensor(x), k, dim)
        assert np.allclose(_np(vals), tv.numpy()), (k, dim)
        # torch CPU's kthvalue index is a quickselect artifact (it can point
        # at a different element than the returned value, even for distinct
        # inputs), so the index is verified against the value contract: the
        # element at the returned index must equal the returned k-th value
        deff = dim % x.ndim
        shape = [1] * x.ndim
        free = [i for i in range(x.ndim) if i != deff][0]
        shape[free] = _np(idx).size
        gax = _np(idx).reshape(shape)
        held = np.take_along_axis(x, gax, axis=deff)
        ref = np.broadcast_to(_np(vals).reshape(shape).astype(np.float32), held.shape)
        assert np.array_equal(held, ref), (k, dim, held, ref)
    # int64 with duplicates: the k-th smallest VALUE must match torch
    # exactly. torch CPU's index is a quickselect artifact and does not even
    # point at the returned value on duplicates (x row 0, k=1: value -2.13 at
    # index 2, torch's index 7 holds -1.24), so the lowering's index is
    # verified against the value contract instead: the element at the
    # returned index must equal the returned k-th value.
    xi = np.array([[3, 1, 3, 2, 3, 1, 2], [5, 5, 5, 1, 1, 2, 2]], dtype=np.int64)
    for k in (1, 2, 3, 4, 5, 6):
        vals, idx = mlx_vulkan._kthvalue(mx.array(xi), k, 1)
        tv, ti = torch.kthvalue(torch.tensor(xi), k, 1)
        assert np.array_equal(_np(vals), tv.numpy()), (k, _np(vals), tv.numpy())
        gshape = [1] * xi.ndim
        gshape[1 - 1] = _np(idx).size
        held = np.take_along_axis(xi, _np(idx).reshape(gshape), axis=1)
        assert np.array_equal(held.reshape(-1), np.asarray(_np(vals)).reshape(-1)), (k, held.reshape(-1), _np(vals))
    # 1-D + keepdim
    x1 = np.array([9, 4, 7, 1, 8, 2], dtype=np.int64)
    v1, i1 = mlx_vulkan._kthvalue(mx.array(x1), 3, 0, keepdim=True)
    tv1, ti1 = torch.kthvalue(torch.tensor(x1), 3, 0, keepdim=True)
    assert v1.shape == tv1.shape
    assert np.array_equal(_np(v1), tv1.numpy())
    assert int(_np(x1)[_np(i1)[0]]) == int(_np(v1)[0])
    # 3-D middle dim
    x3 = rng.randn(2, 6, 3).astype(np.float32)
    v3, i3 = mlx_vulkan._kthvalue(mx.array(x3), 2, 1)
    tv3, ti3 = torch.kthvalue(torch.tensor(x3), 2, 1)
    assert np.allclose(_np(v3), tv3.numpy())
    shape3 = list(x3.shape)
    shape3[1] = 1
    held = np.take_along_axis(x3, _np(i3).reshape(shape3), axis=1)
    assert np.array_equal(held.reshape(-1), np.asarray(_np(v3)).reshape(-1))
    print("test_kthvalue PASS")


def test_multinomial():
    rng = np.random.RandomState(0)
    # peaked dist: sample must be the argmax row-wise (deterministic check)
    probs = np.full((8, 16), 1e-4, np.float32)
    peak = np.array([3, 9, 0, 15, 7, 1, 12, 5])
    probs[np.arange(8), peak] = 0.99
    out = mlx_vulkan._multinomial(mx.array(probs), 1)
    assert np.array_equal(_np(out).reshape(-1), peak), _np(out)
    assert _np(out).dtype == np.int64
    # shape/dtype: n>1 without replacement gives n distinct in-range draws
    probs2 = rng.rand(4, 32).astype(np.float32)
    out2 = np.array(mlx_vulkan._multinomial(mx.array(probs2), 5))
    assert out2.shape == (4, 5) and out2.dtype == np.int64
    assert out2.min() >= 0 and out2.max() < 32
    for row in out2:
        assert len(set(row.tolist())) == 5  # without replacement: distinct
    # replacement=True: shape only (draws may repeat)
    out3 = np.array(mlx_vulkan._multinomial(mx.array(probs2), 5, replacement=True))
    assert out3.shape == (4, 5) and out3.dtype == np.int64
    print("test_multinomial PASS")


def test_bincount():
    rng = np.random.RandomState(7)
    idx = rng.randint(0, 11, size=(64,)).astype(np.int64)
    t = torch.tensor(idx)
    out = mlx_vulkan._bincount(mx.array(idx))
    assert _np(out).dtype == np.int64
    assert np.array_equal(_np(out), t.bincount().numpy())
    # minlength above the max index pads the output
    out = mlx_vulkan._bincount(mx.array(idx), minlength=16)
    assert np.array_equal(_np(out), t.bincount(minlength=16).numpy())
    # minlength below the max index: the max still wins
    out = mlx_vulkan._bincount(mx.array(idx), minlength=3)
    assert np.array_equal(_np(out), t.bincount(minlength=3).numpy())
    # float32 weights: output takes the weights dtype
    w = rng.randn(64).astype(np.float32)
    out = mlx_vulkan._bincount(mx.array(idx), weights=mx.array(w), minlength=13)
    assert _np(out).dtype == np.float32
    assert np.allclose(_np(out), t.bincount(torch.tensor(w), 13).numpy(), atol=1e-6)
    # int32 input and int64 weights
    x32 = rng.randint(0, 5, size=(33,)).astype(np.int32)
    out = mlx_vulkan._bincount(mx.array(x32))
    assert np.array_equal(_np(out), torch.tensor(x32).bincount().numpy())
    # float64 weights: the GPU wheel's mx.array silently casts f64 to
    # float32 before the lowering sees them, so a lowering-level f64
    # refusal is unreachable and the sums accumulate in f32 — values stay
    # within f32 tolerance of torch, and true f64 parity needs the torch
    # CPU fallback this wheel's dispatch does not trigger for this op
    w64 = rng.randn(64).astype(np.float64)
    out = mlx_vulkan._bincount(mx.array(idx), weights=mx.array(w64))
    assert np.allclose(_np(out), t.bincount(torch.tensor(w64)).numpy(), atol=1e-5), \
        (float(np.abs(_np(out) - t.bincount(torch.tensor(w64)).numpy()).max()),)
    wi = rng.randint(-9, 10, size=(64,)).astype(np.int64)
    out = mlx_vulkan._bincount(mx.array(idx), weights=mx.array(wi))
    assert _np(out).dtype == np.int64
    assert np.array_equal(_np(out), t.bincount(torch.tensor(wi)).numpy())
    # PT-1088: large int64 weights whose SUM overflows int32 even though
    # each element passes a per-element check: the lowering refuses at
    # dispatch (_raise -> NotImplementedError) and the executor falls back
    # to torch, which returns exact sums — the pre-fix code returned
    # wrapped int32 here (64 weights of 2**30 sum past 2**31).
    wbig = np.full(64, 2 ** 30, dtype=np.int64)
    try:
        mlx_vulkan._bincount(mx.array(idx), weights=mx.array(wbig))
        raise AssertionError("the overflow case must refuse at dispatch")
    except NotImplementedError:
        pass
    wbig[1::2] = -(2 ** 30)
    try:
        mlx_vulkan._bincount(mx.array(idx), weights=mx.array(wbig))
        raise AssertionError("the mixed-sign overflow case must refuse at dispatch")
    except NotImplementedError:
        pass
    # empty input -> zeros(minlength)
    out = mlx_vulkan._bincount(mx.array(np.empty(0, np.int64)), minlength=4)
    assert np.array_equal(_np(out), torch.tensor([], dtype=torch.int64).bincount(minlength=4).numpy())
    print("test_bincount PASS")


def test_bincount_lowering():
    # aten.bincount lowers through the executor (no CPU fallback) on an
    # int64 index tensor — the embedding-grad accumulation shape.
    g = torch.fx.Graph()
    x = g.placeholder("x")
    bc = g.call_function(torch.ops.aten.bincount.default, (x,), {"minlength": 16})
    g.output(bc)
    gm = torch.fx.GraphModule(torch.nn.Module(), g)
    run, stats = mlx_vulkan.make_executor(gm)
    idx = torch.tensor([0, 5, 5, 2, 15], dtype=torch.int64)
    out = run(idx)
    assert stats["cpu"] == [], (stats, [str(n.target) for n in gm.graph.nodes])
    assert np.array_equal(_np(out), torch.bincount(idx, minlength=16).numpy())
    print("test_bincount_lowering PASS")


def test_convolution_backward():
    rng = np.random.RandomState(0)
    for (n, ci, co, k, s, p, d) in ((2, 3, 8, 3, 1, 1, 1), (1, 4, 4, 2, 2, 0, 1), (2, 3, 5, 3, 1, 2, 2)):
        xn = rng.randn(n, ci, 9, 9).astype(np.float32)
        wn = rng.randn(co, ci, k, k).astype(np.float32) * 0.1
        dyn = rng.randn(n, co, (9 + 2 * p - d * (k - 1) - 1) // s + 1, (9 + 2 * p - d * (k - 1) - 1) // s + 1).astype(np.float32)
        mask = [True, True, True]
        gx, gw, gb = mlx_vulkan._convolution_backward(
            mx.array(dyn), mx.array(xn), mx.array(wn), [co],
            (s, s), (p, p), (d, d), False, (0, 0), 1, mask)
        tx = torch.tensor(xn, requires_grad=True)
        tw = torch.tensor(wn, requires_grad=True)
        ty = torch.conv2d(tx, tw, stride=s, padding=p, dilation=d)
        ty.backward(torch.tensor(dyn))
        assert np.abs(_np(gx) - tx.grad.numpy()).max() < 2e-4, (s, p, d)
        assert np.abs(_np(gw) - tw.grad.numpy()).max() < 2e-4, (s, p, d)
        tgb = torch.tensor(dyn).sum(dim=(0, 2, 3))
        assert np.abs(_np(gb) - tgb.numpy()).max() < 2e-4, (s, p, d)
    # mask: only grad_input requested
    xn = rng.randn(1, 2, 5, 5).astype(np.float32)
    wn = rng.randn(3, 2, 3, 3).astype(np.float32)
    dyn = rng.randn(1, 3, 3, 3).astype(np.float32)
    gx, gw, gb = mlx_vulkan._convolution_backward(
        mx.array(dyn), mx.array(xn), mx.array(wn), [3],
        (1, 1), (0, 0), (1, 1), False, (0, 0), 1, [True, False, False])
    assert gx is not None and gw is None and gb is None
    print("test_convolution_backward PASS")


def test_threshold_backward():
    rng = np.random.RandomState(1)
    x = rng.randn(4, 6).astype(np.float32)
    dy = rng.randn(4, 6).astype(np.float32)
    out = mlx_vulkan.ATEN_TABLE["threshold_backward"](mx.array(dy), mx.array(x), 0.0)
    tx, tdy = torch.tensor(x), torch.tensor(dy)
    exp = tdy * (tx > 0)
    assert np.array_equal(_np(out), exp.numpy())
    print("test_threshold_backward PASS")


def test_t():
    x = np.random.RandomState(2).randn(3, 5).astype(np.float32)
    out = mlx_vulkan.ATEN_TABLE["t"](mx.array(x))
    assert np.array_equal(_np(out), torch.tensor(x).t().numpy())
    print("test_t PASS")


def test_embedding_dense_backward():
    rng = np.random.RandomState(7)
    V, D = 9, 4
    for (shape, pad, scale) in (
            ((7,), -1, False), ((2, 5), -1, False), ((2, 5), 3, False),
            ((2, 5), -1, True), ((2, 5), 3, True), ((3, 4, 6), 0, False)):
        go = rng.randn(*shape, D).astype(np.float32)
        idx = rng.randint(0, V, size=shape).astype(np.int64)
        got = mlx_vulkan._embedding_dense_backward(
            mx.array(go), mx.array(idx), V, pad, scale)
        tw = torch.zeros(V, D, requires_grad=True)
        tidx = torch.tensor(idx)
        ty = torch.nn.functional.embedding(
            tidx, tw, padding_idx=pad if pad >= 0 else None,
            scale_grad_by_freq=scale)
        ty.backward(torch.tensor(go))
        assert np.abs(_np(got) - tw.grad.numpy()).max() < 1e-5, (shape, pad, scale)
    # duplicate indices accumulate; unused rows stay zero
    go = rng.randn(5, D).astype(np.float32)
    idx = np.array([4, 4, 4, 0, 8])
    got = _np(mlx_vulkan._embedding_dense_backward(
        mx.array(go), mx.array(idx), V, -1, False))
    exp = np.zeros((V, D), np.float32)
    np.add.at(exp, idx, go)
    assert np.abs(got - exp).max() < 1e-5
    # padding_idx with a NaN/Inf grad row must still produce an exact 0 row
    # (a mask multiply would turn 0*NaN into NaN)
    go = np.full((2, D), np.nan, dtype=np.float32)
    got = _np(mlx_vulkan._embedding_dense_backward(
        mx.array(go), mx.array(np.array([3, 3])), V, 3, False))
    assert np.array_equal(got, np.zeros((V, D), np.float32)), got[3]
    # scale_grad_by_freq counts must accumulate in int32: at 65536 dups an
    # fp16 count overflows to inf and out*1/inf collapses the row to 0
    n_dup = 65536
    go = np.zeros((n_dup, D), np.float16)
    go[0] = 1.0
    got = _np(mlx_vulkan._embedding_dense_backward(
        mx.array(go), mx.array(np.full(n_dup, 5)), V, -1, True))
    exp = 1.0 / n_dup
    assert np.abs(got[5] - exp).max() < 1e-5 and got[5].max() > 0, got[5]
    print("test_embedding_dense_backward PASS")


def test_bn_legit_functional():
    rng = np.random.RandomState(3)
    x = rng.randn(4, 6, 3, 3).astype(np.float32)
    w = rng.rand(6).astype(np.float32) + 0.5
    b = rng.randn(6).astype(np.float32) * 0.1
    rm = rng.randn(6).astype(np.float32)
    rv = rng.rand(6).astype(np.float32) + 0.5
    mom, eps = 0.1, 1e-5
    out, sm, si, nrm, nrv = mlx_vulkan._bn_legit_functional(
        mx.array(x), mx.array(w), mx.array(b), mx.array(rm), mx.array(rv), True, mom, eps)
    tx = torch.tensor(x)
    tw, tb = torch.tensor(w), torch.tensor(b)
    trm, trv = torch.tensor(rm), torch.tensor(rv)
    tout, tsm, tsi = torch.native_batch_norm(tx, tw, tb, trm.clone(), trv.clone(), True, mom, eps)
    # functional variant also returns updated running stats (unbiased var)
    n = x.shape[0] * x.shape[2] * x.shape[3]
    trm2 = trm * (1 - mom) + mom * tx.mean(dim=(0, 2, 3))
    trv2 = trv * (1 - mom) + mom * tx.var(dim=(0, 2, 3), unbiased=False) * (n / (n - 1))
    assert np.abs(_np(out) - tout.numpy()).max() < 2e-5
    assert np.abs(_np(sm) - tsm.numpy()).max() < 2e-5
    assert np.abs(_np(si) - tsi.numpy()).max() < 2e-5
    assert np.abs(_np(nrm) - trm2.numpy()).max() < 2e-5
    assert np.abs(_np(nrv) - trv2.numpy()).max() < 2e-5
    print("test_bn_legit_functional PASS")
def test_arange():
    cases = [
        ((5,), {}, torch.arange(5)),
        ((0, 5), {}, torch.arange(0, 5)),
        ((0, 5, 2), {}, torch.arange(0, 5, 2)),
        ((), {"end": 5}, torch.arange(5)),
        ((), {"start": 0, "end": 5}, torch.arange(0, 5)),
        ((), {"start": 0, "end": 8, "step": 2}, torch.arange(0, 8, 2)),
        ((), {"start": 0, "end": 16, "dtype": torch.float32},
         torch.arange(0, 16, dtype=torch.float32)),
        ((), {"start": 0.5, "end": 3.0, "step": 0.5},
         torch.arange(0.5, 3.0, 0.5)),
        ((0, 5), {"step": 2}, torch.arange(0, 5, 2)),
        ((1.5, 4.0), {}, torch.arange(1.5, 4.0)),
        # dynamo normalizes arange to all-kwargs; step kwarg has no valid
        # torch.arange spelling, so references use the positional form
        ((5,), {"step": 2}, torch.arange(0, 5, 2)),
        ((), {"end": 8, "step": 2}, torch.arange(0, 8, 2)),
        ((), {"start": 3, "end": 9, "step": 2},
         torch.arange(3, 9, 2)),
    ]
    for args, kw, want in cases:
        got = _np(mlx_vulkan._arange(*args, **kw))
        assert got.shape == want.numpy().shape, (args, kw, got.shape)
        assert got.dtype == want.numpy().dtype, (args, kw, got.dtype)
        assert np.allclose(got, want.numpy()), (args, kw)
    print("test_arange PASS")


def test_mul():
    # PT-A: aten.mul.default is the PAR-41 census top fallback (17,208 uses).
    # Prove the eager executor lowers mul/mul.Scalar/mul_ (stats["mlx"]) and
    # matches torch CPU at fp32 and bf16, including mixed-dtype promotion.
    x32 = torch.tensor([[1.5, -2.0], [3.0, 0.25]])
    y32 = torch.tensor([[2.0, 0.5], [-1.0, 4.0]])
    xb, yb = x32.bfloat16(), y32.bfloat16()
    i64 = torch.tensor([[2, 3], [-1, 4]], dtype=torch.int64)
    cases = [
        (torch.ops.aten.mul.default, (x32, y32), torch.mul(x32, y32)),
        (torch.ops.aten.mul.default, (xb, yb), torch.mul(xb, yb)),
        (torch.ops.aten.mul.Scalar, (x32,), torch.mul(x32, 2.5)),
        (torch.ops.aten.mul_.Tensor, (x32.clone(), y32), torch.mul(x32, y32)),
        (torch.ops.aten.mul.default, (x32, i64), torch.mul(x32, i64)),
        (torch.mul, (x32, y32), torch.mul(x32, y32)),
    ]
    for target, ins, ref in cases:
        g = torch.fx.Graph()
        phs = [g.placeholder(f"p{i}") for i in range(len(ins))]
        args = tuple(phs) if target is not torch.ops.aten.mul.Scalar else (phs[0], 2.5)
        n = g.call_function(target, args, {})
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(*ins)
        assert stats["cpu"] == [], (stats, [str(t.target) for t in gm.graph.nodes])
        assert any("mul" in s for s in stats["mlx"]), stats
        got = out.float().numpy()
        assert np.allclose(got, ref.float().numpy(), atol=2e-2), (str(target), got)
        # the executor's _torch output widens bf16 -> fp32 (numpy has no
        # bf16 buffer); dtype fidelity lives at the lowering, so the bf16
        # case also checks the spec result dtype directly
        assert out.dtype == ref.dtype or (
            ref.dtype == torch.bfloat16 and out.dtype == torch.float32), \
            (str(target), out.dtype, ref.dtype)
        if ref.dtype == torch.bfloat16:
            low = mlx_vulkan._FUNC_SPECS["mul"](mlx_vulkan._mx(xb), mlx_vulkan._mx(yb))
            assert low.dtype == mx.bfloat16, low.dtype
    print("test_mul PASS")


def test_remainder():
    # PT-AN: aten.remainder.default is a receipt-zero PAR-41 census row
    # (elementwise modulo for quantization / zigzag index math). Prove the
    # eager executor lowers remainder/remainder.Scalar (stats["mlx"]) and
    # matches torch CPU at fp32, bf16, and int64 on negative operands:
    # torch.remainder takes the divisor's sign, the same numpy-style
    # contract mx.remainder implements.
    x32 = torch.tensor([[7.0, -7.0], [7.5, -7.5]])
    y32 = torch.tensor([[3.0, 3.0], [-2.0, -2.0]])
    xb, yb = x32.bfloat16(), y32.bfloat16()
    i64 = torch.tensor([[7, -7], [7, -7]], dtype=torch.int64)
    j64 = torch.tensor([[3, 3], [-4, -4]], dtype=torch.int64)
    cases = [
        (torch.ops.aten.remainder.default, (x32, y32), None, torch.remainder(x32, y32)),
        (torch.ops.aten.remainder.default, (xb, yb), None, torch.remainder(xb, yb)),
        (torch.ops.aten.remainder.Scalar, (x32,), -2.0, torch.remainder(x32, -2.0)),
        (torch.ops.aten.remainder.Scalar, (i64,), 3, torch.remainder(i64, 3)),
        (torch.ops.aten.remainder.default, (i64, j64), None, torch.remainder(i64, j64)),
        (torch.remainder, (x32, y32), None, torch.remainder(x32, y32)),
        # scalar-only call (aten.remainder.default(7, 3)): torch returns the
        # int64 scalar 1; boxing must not leave an int32 mx array behind.
        (torch.ops.aten.remainder.default, (7, 3), None,
         torch.ops.aten.remainder.default(7, 3)),
    ]
    for target, ins, scalar, ref in cases:
        g = torch.fx.Graph()
        phs = [g.placeholder(f"p{i}") for i in range(len(ins))]
        args = tuple(phs) if scalar is None else (phs[0], scalar)
        n = g.call_function(target, args, {})
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(*ins)
        ref = torch.as_tensor(ref)
        assert stats["cpu"] == [], (stats, [str(t.target) for t in gm.graph.nodes])
        assert any("remainder" in s for s in stats["mlx"]), stats
        got = out.float().numpy()
        assert np.allclose(got, ref.float().numpy(), atol=1e-5), (str(target), got)
        assert out.dtype == ref.dtype or (
            ref.dtype == torch.bfloat16 and out.dtype == torch.float32), \
            (str(target), out.dtype, ref.dtype)
        if ref.dtype == torch.bfloat16:
            low = mlx_vulkan._FUNC_SPECS["remainder"](mlx_vulkan._mx(xb), mlx_vulkan._mx(yb))
            assert low.dtype == mx.bfloat16, low.dtype
    print("test_remainder PASS")



def test_xlogy_xlog1py():
    # PT-AL-h: aten.xlogy/xlog1py (KL-divergence / custom-loss paths):
    # self * log(other) / self * log1p(other) with aten's NaN-first rule —
    # NaN in either operand gives NaN even when self == 0; otherwise
    # self == 0 gives 0 for every other, including other <= 0 where the
    # product form is 0 * -inf. fp32 + bf16 parity vs torch CPU on zero,
    # negative and NaN operands.
    x = torch.tensor([[0.0, 2.0], [-3.0, 0.5], [0.0, -1.0], [0.0, float("nan")]])
    y = torch.tensor([[4.0, 0.0], [2.0, -1.0], [-2.0, 0.25], [float("nan"), 2.0]])
    xb, yb = x.bfloat16(), y.bfloat16()
    cases = [
        (torch.ops.aten.xlogy.Tensor, (x, y), torch.xlogy(x, y), "xlogy", None),
        (torch.ops.aten.xlogy.Tensor, (xb, yb), torch.xlogy(xb, yb), "xlogy", (xb, yb)),
        (torch.xlogy, (x, y), torch.xlogy(x, y), "xlogy", None),
        (torch.ops.aten.xlogy.Scalar_Self, (y,), torch.ops.aten.xlogy.Scalar_Self(0.0, y), "xlogy", (0.0, y)),
        (torch.ops.aten.special_xlog1py.default, (x, y), torch.special.xlog1py(x, y), "xlog1py", None),
        (torch.ops.aten.special_xlog1py.default, (xb, yb), torch.special.xlog1py(xb, yb), "xlog1py", (xb, yb)),
        (torch.special.xlog1py, (x, y), torch.special.xlog1py(x, y), "xlog1py", None),
        (torch.ops.aten.special_xlog1py.self_scalar, (y,), torch.ops.aten.special_xlog1py.self_scalar(0.0, y), "xlog1py", (0.0, y)),
    ]
    for target, ins, ref, name, low_in in cases:
        g = torch.fx.Graph()
        phs = [g.placeholder(f"p{i}") for i in range(len(ins))]
        # the *_scalar overloads carry the scalar in the op call, not a placeholder
        args = (0.0, phs[0]) if ("Scalar_Self" in str(target) or "self_scalar" in str(target)) else tuple(phs)
        n = g.call_function(target, args, {})
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(*ins)
        ref = torch.as_tensor(ref)
        assert stats["cpu"] == [], (stats, [str(t.target) for t in gm.graph.nodes])
        assert any(name in s for s in stats["mlx"]), stats
        got = out.float().numpy()
        tol = 2e-2 if ref.dtype == torch.bfloat16 else 1e-5
        assert np.allclose(got, ref.float().numpy(), atol=tol,
                           equal_nan=True), (str(target), got)
        assert out.dtype == ref.dtype or (
            ref.dtype == torch.bfloat16 and out.dtype == torch.float32), \
            (str(target), out.dtype, ref.dtype)
        if ref.dtype == torch.bfloat16:
            low = mlx_vulkan._FUNC_SPECS[name](
                *[mlx_vulkan._mx(v) for v in low_in])
            assert low.dtype == mx.bfloat16, low.dtype
    print("test_xlogy_xlog1py PASS")

def test_scalar_tensor_factory_lowering():
    # BERT emits scalar_tensor factory nodes (scalar arg, no tensor inputs):
    # the eager executor only lowers call_function nodes with an mx input or
    # a _PRODUCERS entry, so scalar_tensor used to hit the torch fallback.
    # symbolic_trace lifts constants to get_attr, so build the fx graph the
    # way dynamo emits it: a call_function on the aten OpOverload.
    g = torch.fx.Graph()
    x = g.placeholder("x")
    st = g.call_function(torch.ops.aten.scalar_tensor.default, (3,),
                         {"dtype": torch.float32})
    add = g.call_function(torch.ops.aten.add.Tensor, (x, st), {})
    g.output(add)
    gm = torch.fx.GraphModule(torch.nn.Module(), g)
    run, stats = mlx_vulkan.make_executor(gm)
    out = run(torch.tensor([1.0, 2.0]))
    assert stats["cpu"] == [], (stats, [str(n.target) for n in gm.graph.nodes])
    assert np.allclose(_np(out), np.array([4.0, 5.0], dtype=np.float32))
    print("test_scalar_tensor_factory_lowering PASS")


def _closure_dict(run, key_is_node):
    for cell in (run.__closure__ or ()):
        v = cell.cell_contents
        if isinstance(v, dict) and all(isinstance(k, torch.fx.Node) for k in v) == key_is_node:
            return v
    return None


def test_pcache_skips_static_weights():
    # G_* placeholders are static weights: conv_static pins the (possibly
    # quantized) array, and pcache must not retain the raw source alongside.
    g = torch.fx.Graph()
    w = g.placeholder("G_w")
    p = g.placeholder("p_bias")
    x = g.placeholder("x")
    mm = g.call_function(torch.ops.aten.mm.default, (x, w), {})
    out = g.call_function(torch.ops.aten.add.Tensor, (mm, p), {})
    g.output(out)
    gm = torch.fx.GraphModule(torch.nn.Module(), g)
    run = mlx_vulkan.make_compiled_executor(gm, dt=mx.float32)
    tw = torch.randn(8, 8); tp = torch.randn(8); tx = torch.randn(4, 8)
    o1 = run(tw, tp, tx)
    o2 = run(tw, tp, tx)  # second call: pcache reuse path
    pcache = _closure_dict(run, True)
    assert pcache is not None
    names = {str(n.target) for n in pcache}
    assert "p_bias" in names and "G_w" not in names, names
    exp = (tx @ tw + tp).numpy()
    assert np.allclose(_np(o2[0]), exp, atol=1e-4)
    print("test_pcache_skips_static_weights PASS")


def test_compiled_executor_nonarray_outputs():
    # aot partitions can emit a non-array element among tensor outputs
    # (glue values); mx.eval must not be called on them.
    g = torch.fx.Graph()
    x = g.placeholder("x")
    y = g.call_function(torch.ops.aten.add.Tensor, (x, x), {})
    g.output((y, 7))
    gm = torch.fx.GraphModule(torch.nn.Module(), g)
    run = mlx_vulkan.make_compiled_executor(gm, dt=mx.float32)
    out = run(torch.tensor([1.0, 2.0]))
    assert np.allclose(_np(out[0]), [2.0, 4.0])
    assert out[1] == 7
    print("test_compiled_executor_nonarray_outputs PASS")


def test_gelu_backward():
    rng = np.random.RandomState(2)
    # fp32: exact formula vs the aten reference, both approximate modes.
    x = rng.randn(6, 8).astype(np.float32) * 3.0  # wide spread to hit both tails
    dy = rng.randn(6, 8).astype(np.float32)
    for approximate in ("none", "tanh"):
        tx = torch.tensor(x, requires_grad=True)
        torch.nn.functional.gelu(tx, approximate=approximate).backward(torch.tensor(dy))
        out = mlx_vulkan.ATEN_TABLE["gelu_backward"](
            mx.array(dy), mx.array(x), approximate=approximate)
        assert np.abs(_np(out) - tx.grad.numpy()).max() < 1e-5, approximate
    # bf16: aten runs the formula in fp32 opmath and rounds to bf16; the
    # lowering must do the same or the bf16 tail values drift.
    xb = torch.tensor(x, dtype=torch.bfloat16)
    gb = torch.tensor(dy, dtype=torch.bfloat16)
    for approximate in ("none", "tanh"):
        ref = torch.ops.aten.gelu_backward.default(gb, xb, approximate=approximate)
        mine = mlx_vulkan.ATEN_TABLE["gelu_backward"](
            mx.array(gb.float().numpy()).astype(mx.bfloat16),
            mx.array(xb.float().numpy()).astype(mx.bfloat16),
            approximate=approximate)
        assert mine.dtype == mx.bfloat16, mine.dtype
        got = torch.from_numpy(np.array(mine.astype(mx.float32)))
        d = float((got - ref.float()).abs().max())
        assert d < 0.02, f"bf16 {approximate}: {d:.3e}"
    # executor path: the aten.gelu_backward.default node must land in
    # stats["mlx"], not the CPU fallback — the census "lowered" status is
    # exactly this fact.
    gfx = torch.fx.Graph()
    ph_g, ph_x = gfx.placeholder("g"), gfx.placeholder("x")
    gfx.output(gfx.call_function(torch.ops.aten.gelu_backward.default, (ph_g, ph_x)))
    gm = torch.fx.GraphModule(torch.nn.Module(), gfx)
    run, stats = mlx_vulkan.make_executor(gm)
    ref = torch.ops.aten.gelu_backward.default(torch.tensor(dy), torch.tensor(x))
    assert np.abs(_np(run(torch.tensor(dy), torch.tensor(x))) - ref.numpy()).max() < 1e-5
    assert "gelu_backward" in stats["mlx"], stats
    assert "gelu_backward" not in stats["cpu"], stats
    print("test_gelu_backward PASS")


def test_activation_backwards():
    # Q-63: the backward nodes aot_autograd emits for the covered activation
    # forwards — aten.elu_backward, hardswish_backward, sigmoid_backward,
    # hardsigmoid_backward, softplus_backward. mean.dim/sum backwards
    # decompose to unsqueeze/expand/div (already lowered); leaky_relu and
    # hardtanh forwards are not lowered, so their backwards are out of scope.
    rng = np.random.RandomState(7)
    # wide spread crossing every piecewise boundary (+-3, 0, threshold 20).
    # The boundary probes sit 1e-4 INSIDE each band, not on the exact +-3:
    # torch's own hardswish_backward is shape-inconsistent there (the
    # small-tensor scalar path gives 1.0*grad at +3, the vectorized path
    # gives 1.5*grad), so the exact value is ambiguous in torch itself and
    # no single convention can match both its kernels.
    x = rng.randn(4, 12).astype(np.float32) * 8.0
    x[0, :4] = [-3.0001, -2.9999, 2.9999, 3.0001]
    dy = rng.randn(4, 12).astype(np.float32)

    def autograd_grad(fn, x, dy):
        tx = torch.tensor(x, requires_grad=True)
        fn(tx).backward(torch.tensor(dy))
        return tx.grad.numpy()

    # elu_backward: aot saves the elu result (is_result=True)
    ref = autograd_grad(torch.nn.functional.elu, x, dy)
    got = mlx_vulkan.ATEN_TABLE["elu_backward"](
        mx.array(dy), 1.0, 1.0, 1.0, True, mx.array(torch.nn.functional.elu(torch.tensor(x)).numpy()))
    assert np.abs(_np(got) - ref).max() < 1e-5
    # is_result=False: self_or_result is the input (non-default scales too)
    ref = torch.ops.aten.elu_backward.default(
        torch.tensor(dy), 1.7, 1.3, 1.1, False, torch.tensor(x)).numpy()
    got = mlx_vulkan.ATEN_TABLE["elu_backward"](
        mx.array(dy), 1.7, 1.3, 1.1, False, mx.array(x))
    assert np.abs(_np(got) - ref).max() < 1e-5
    # celu routes through the same node with input_scale=1/alpha (aot emits
    # alpha=0.5, input_scale=2.0, is_result=False, primal input)
    ref = autograd_grad(lambda t: torch.nn.functional.celu(t, alpha=0.5), x, dy)
    got = mlx_vulkan.ATEN_TABLE["elu_backward"](
        mx.array(dy), 0.5, 1, 2.0, False, mx.array(x))
    assert np.abs(_np(got) - ref).max() < 1e-4

    # hardswish_backward: band boundaries probed just inside. The reference
    # is the direct aten node on the same shape, not autograd through the
    # composite: hardswish is non-differentiable at exactly +-3 and torch's
    # own kernels disagree there (scalar 1.0*grad vs vectorized 1.5*grad at
    # +3), so exact-boundary values cannot referee anything — near-boundary
    # values pin the band edges unambiguously. aot_autograd emits the node.
    ref = torch.ops.aten.hardswish_backward.default(
        torch.tensor(dy), torch.tensor(x)).numpy()
    got = mlx_vulkan.ATEN_TABLE["hardswish_backward"](mx.array(dy), mx.array(x))
    assert np.abs(_np(got) - ref).max() < 1e-5

    # sigmoid_backward: takes the saved forward output
    ref = autograd_grad(torch.sigmoid, x, dy)
    got = mlx_vulkan.ATEN_TABLE["sigmoid_backward"](
        mx.array(dy), mx.array(torch.sigmoid(torch.tensor(x)).numpy()))
    assert np.abs(_np(got) - ref).max() < 1e-6

    # hardsigmoid_backward: strict bounds (grad 0 exactly at +-3)
    ref = autograd_grad(torch.nn.functional.hardsigmoid, x, dy)
    got = mlx_vulkan.ATEN_TABLE["hardsigmoid_backward"](mx.array(dy), mx.array(x))
    assert np.abs(_np(got) - ref).max() < 1e-6

    # softplus_backward: default beta/threshold plus a non-default beta
    ref = autograd_grad(torch.nn.functional.softplus, x, dy)
    got = mlx_vulkan.ATEN_TABLE["softplus_backward"](mx.array(dy), mx.array(x), 1, 20)
    assert np.abs(_np(got) - ref).max() < 1e-5
    ref = autograd_grad(lambda t: torch.nn.functional.softplus(t, beta=4.0), x, dy)
    got = mlx_vulkan.ATEN_TABLE["softplus_backward"](mx.array(dy), mx.array(x), 4.0, 20)
    assert np.abs(_np(got) - ref).max() < 1e-4

    # bf16 opmath: sigmoid_backward must round once after fp32 math
    xb = torch.tensor(x, dtype=torch.bfloat16)
    ob = torch.sigmoid(xb)
    gb = torch.tensor(dy, dtype=torch.bfloat16)
    ref = torch.ops.aten.sigmoid_backward.default(gb, ob)
    mine = mlx_vulkan.ATEN_TABLE["sigmoid_backward"](
        mx.array(gb.float().numpy()).astype(mx.bfloat16),
        mx.array(ob.float().numpy()).astype(mx.bfloat16))
    assert mine.dtype == mx.bfloat16
    d = float((torch.from_numpy(np.array(mine.astype(mx.float32))) - ref.float()).abs().max())
    assert d < 0.02, f"bf16 sigmoid_backward: {d:.3e}"

    # executor dispatch: each node lands in stats["mlx"], never stats["cpu"].
    # Scalar args are baked as literals (as aot emits them); only tensors are
    # placeholders.
    cases = [
        (torch.ops.aten.elu_backward.default, ("g", 1.0, 1, 1.0, False, "x"), "elu_backward"),
        (torch.ops.aten.hardswish_backward.default, ("g", "x"), "hardswish_backward"),
        (torch.ops.aten.sigmoid_backward.default, ("g", "x"), "sigmoid_backward"),
        (torch.ops.aten.hardsigmoid_backward.default, ("g", "x"), "hardsigmoid_backward"),
        (torch.ops.aten.softplus_backward.default, ("g", "x", 1, 20), "softplus_backward"),
    ]
    for op, spec, name in cases:
        gfx = torch.fx.Graph()
        ph = {}
        args = []
        for a in spec:
            if isinstance(a, str):
                if a not in ph:
                    ph[a] = gfx.placeholder(a)
                args.append(ph[a])
            else:
                args.append(a)
        gfx.output(gfx.call_function(op, tuple(args)))
        gm = torch.fx.GraphModule(torch.nn.Module(), gfx)
        run, stats = mlx_vulkan.make_executor(gm)
        inputs = {"g": torch.tensor(dy), "x": torch.tensor(x)}
        run(*[inputs[k] for k in ph])
        assert name in stats["mlx"], (name, stats)
        assert name not in stats["cpu"], (name, stats)
    print("test_activation_backwards PASS")


def test_tanh_backward():
    # PT-U4: aten.tanh_backward.default (PAR-41 census rank 29, 275 receipts).
    # The aten signature is tanh_backward(grad_output, OUTPUT) — the forward
    # result y=tanh(x), not x — so grad * (1 - y^2).
    rng = np.random.RandomState(4)
    x = rng.randn(6, 8).astype(np.float32) * 4.0  # saturating inputs: y -> +-1
    dy = rng.randn(6, 8).astype(np.float32)
    # fp32: exact formula vs the aten reference.
    y = np.tanh(x)
    ref = torch.ops.aten.tanh_backward.default(torch.tensor(dy), torch.tensor(y))
    out = mlx_vulkan.ATEN_TABLE["tanh_backward"](mx.array(dy), mx.array(y))
    assert np.abs(_np(out) - ref.numpy()).max() < 1e-5
    # saturated edge: y=+-1 exactly must give grad*0, not a fp artifact.
    ys = np.array([[-1.0, 1.0], [1.0, -1.0]], dtype=np.float32)
    ds = np.array([[2.0, -3.0], [0.5, 4.0]], dtype=np.float32)
    ref_s = torch.ops.aten.tanh_backward.default(torch.tensor(ds), torch.tensor(ys))
    got_s = mlx_vulkan.ATEN_TABLE["tanh_backward"](mx.array(ds), mx.array(ys))
    assert np.array_equal(_np(got_s), ref_s.numpy()), (_np(got_s), ref_s.numpy())
    # bf16: aten runs the formula in fp32 opmath and rounds to bf16.
    yb = torch.tensor(y, dtype=torch.bfloat16)
    gb = torch.tensor(dy, dtype=torch.bfloat16)
    ref_b = torch.ops.aten.tanh_backward.default(gb, yb)
    mine = mlx_vulkan.ATEN_TABLE["tanh_backward"](
        mx.array(gb.float().numpy()).astype(mx.bfloat16),
        mx.array(yb.float().numpy()).astype(mx.bfloat16))
    assert mine.dtype == mx.bfloat16, mine.dtype
    got_b = torch.from_numpy(np.array(mine.astype(mx.float32)))
    d = float((got_b - ref_b.float()).abs().max())
    assert d < 0.02, f"bf16: {d:.3e}"
    # executor path: the aten.tanh_backward.default node must land in
    # stats["mlx"], not the CPU fallback.
    gfx = torch.fx.Graph()
    ph_g, ph_y = gfx.placeholder("g"), gfx.placeholder("y")
    gfx.output(gfx.call_function(torch.ops.aten.tanh_backward.default, (ph_g, ph_y)))
    gm = torch.fx.GraphModule(torch.nn.Module(), gfx)
    run, stats = mlx_vulkan.make_executor(gm)
    out_e = run(torch.tensor(dy), torch.tensor(y))
    assert np.abs(_np(out_e) - ref.numpy()).max() < 1e-5
    assert "tanh_backward" in stats["mlx"], stats
    assert "tanh_backward" not in stats["cpu"], stats
    print("test_tanh_backward PASS")


def test_comparisons():
    # PT-U7: the comparison family — aten .default overloads are the
    # (Scalar, Scalar) -> bool forms, which hit the has_mx gate with no mx
    # operand (same miss class as PT-U8's scalar arith). The .Tensor and
    # .Scalar overloads lower via the tensor operand already.
    rng = np.random.RandomState(5)
    a = rng.randn(4, 6).astype(np.float32)
    b = rng.randn(4, 6).astype(np.float32)
    OPS = [
        ("eq", torch.ops.aten.eq.Tensor, mx.equal),
        ("ne", torch.ops.aten.ne.Tensor, mx.not_equal),
        ("lt", torch.ops.aten.lt.Tensor, mx.less),
        ("le", torch.ops.aten.le.Tensor, mx.less_equal),
        ("gt", torch.ops.aten.gt.Tensor, mx.greater),
        ("ge", torch.ops.aten.ge.Tensor, mx.greater_equal),
    ]
    # elementwise Tensor forms: bool dtype + value parity vs aten
    for name, aten_op, _ in OPS:
        ref = aten_op(torch.tensor(a), torch.tensor(b))
        got = mlx_vulkan.ATEN_TABLE[name](mx.array(a), mx.array(b))
        assert got.dtype == mx.bool_, (name, got.dtype)
        assert np.array_equal(_np(got), ref.numpy()), name
    # Scalar overloads: (Scalar, Scalar) -> bool through the executor must
    # lower despite no tensor operand (the _ALWAYS_LOWER fix).
    for name, aten_default, _ in [
            ("eq", torch.ops.aten.eq.default, None),
            ("ne", torch.ops.aten.ne.default, None),
            ("lt", torch.ops.aten.lt.default, None),
            ("le", torch.ops.aten.le.default, None),
            ("gt", torch.ops.aten.gt.default, None),
            ("ge", torch.ops.aten.ge.default, None)]:
        gfx = torch.fx.Graph()
        gfx.output(gfx.call_function(aten_default, (2, 2)))
        gm = torch.fx.GraphModule(torch.nn.Module(), gfx)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run()
        exp = aten_default(2, 2)
        assert bool(torch.as_tensor(out)) == exp, (name, out, exp)
        assert name in stats["mlx"], (name, stats)
        assert name not in stats["cpu"], (name, stats)
    # .Scalar (Tensor, Scalar) forms: mixed dtype must still lower via the
    # tensor operand, bool result parity.
    for name, aten_scalar in [
            ("eq", torch.ops.aten.eq.Scalar), ("ne", torch.ops.aten.ne.Scalar),
            ("lt", torch.ops.aten.lt.Scalar), ("le", torch.ops.aten.le.Scalar),
            ("gt", torch.ops.aten.gt.Scalar), ("ge", torch.ops.aten.ge.Scalar)]:
        ref = aten_scalar(torch.tensor(a), 0.5)
        got = mlx_vulkan.ATEN_TABLE[name](mx.array(a), mx.array(0.5))
        assert got.dtype == mx.bool_, name
        assert np.array_equal(_np(got), ref.numpy()), name
    # executor path on a Tensor pair: lands in stats["mlx"]
    gfx = torch.fx.Graph()
    pa, pb = gfx.placeholder("a"), gfx.placeholder("b")
    gfx.output(gfx.call_function(torch.ops.aten.eq.Tensor, (pa, pb)))
    gm = torch.fx.GraphModule(torch.nn.Module(), gfx)
    run, stats = mlx_vulkan.make_executor(gm)
    out = run(torch.tensor(a), torch.tensor(b))
    assert np.array_equal(_np(out), torch.eq(torch.tensor(a), torch.tensor(b)).numpy())
    assert "eq" in stats["mlx"], stats
    assert "eq" not in stats["cpu"], stats
    print("test_comparisons PASS")


def test_frac_reciprocal_rsqrt():
    # PT-AL-e: aten.reciprocal / aten.rsqrt / aten.frac — basic math ops in
    # normalization chains. frac = x - trunc(x) (keeps the sign on negatives).
    rng = np.random.RandomState(6)
    x = rng.randn(4, 6).astype(np.float32) * 3.0
    OPS = [
        ("reciprocal", torch.ops.aten.reciprocal.default,
         lambda a: np.abs(a) > 1e-3),       # keep off the singularity
        ("rsqrt", torch.ops.aten.rsqrt.default,
         lambda a: a > 0),                  # domain: positive only
        ("frac", torch.ops.aten.frac.default,
         lambda a: np.ones_like(a, dtype=bool)),
    ]
    for name, aten_op, domain in OPS:
        a = np.where(domain(x), x, np.ones_like(x))
        # fp32 parity vs the aten reference
        ref = aten_op(torch.tensor(a))
        got = mlx_vulkan.ATEN_TABLE[name](mx.array(a))
        np.testing.assert_allclose(_np(got), ref.numpy(), rtol=1e-5, atol=1e-6,
                                   err_msg=name)
        # bf16: aten rounds through fp32 opmath; tolerance per the family
        ab = torch.tensor(a, dtype=torch.bfloat16)
        ref_b = aten_op(ab)
        mine = mlx_vulkan.ATEN_TABLE[name](
            mx.array(ab.float().numpy()).astype(mx.bfloat16))
        assert mine.dtype == mx.bfloat16, name
        d = float(np.abs(_np(mine.astype(mx.float32))
                         - ref_b.float().numpy()).max())
        assert d < 0.02, f"{name} bf16: {d:.3e}"
        # executor path: lands in stats["mlx"], not the CPU fallback
        gfx = torch.fx.Graph()
        pa = gfx.placeholder("a")
        gfx.output(gfx.call_function(aten_op, (pa,)))
        gm = torch.fx.GraphModule(torch.nn.Module(), gfx)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(torch.tensor(a))
        np.testing.assert_allclose(_np(out), ref.numpy(), rtol=1e-5, atol=1e-6,
                                   err_msg=name)
        assert name in stats["mlx"], (name, stats)
        assert name not in stats["cpu"], (name, stats)
    print("test_frac_reciprocal_rsqrt PASS")


def test_linear():
    rng = np.random.RandomState(3)
    x = rng.randn(2, 4, 8).astype(np.float32)   # batched input
    w = rng.randn(6, 8).astype(np.float32)      # (out_features, in_features)
    b = rng.randn(6).astype(np.float32)
    for bias in (b, None):
        exp = torch.nn.functional.linear(torch.tensor(x), torch.tensor(w),
                                         None if bias is None else torch.tensor(bias))
        out = mlx_vulkan._linear(mx.array(x), mx.array(w), None if bias is None else mx.array(bias))
        assert np.abs(_np(out) - exp.numpy()).max() < 1e-5
    # through the eager executor: the aten.linear node must lower, not
    # fall back (compiled executor has its own hardcoded linear branch)
    tx, tw, tb = torch.randn(3, 8), torch.randn(6, 8), torch.randn(6)
    for args, bias_kw in ((("x", "w", "b"), False), (("x", "w"), False), (("x", "w"), True)):
        g = torch.fx.Graph()
        needed = set(args) | ({"b"} if bias_kw else set())
        ph = {k: g.placeholder(k) for k in ("x", "w", "b") if k in needed}
        kw = {"bias": ph["b"]} if bias_kw else {}
        n = g.call_function(torch.ops.aten.linear.default, tuple(ph[k] for k in args), kw)
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        ins = [tx, tw] + ([tb] if "b" in args or bias_kw else [])
        out = run(*ins)
        assert "linear" in stats["mlx"], stats
        assert "linear" not in stats["cpu"], stats
        exp = torch.nn.functional.linear(tx, tw, tb if len(ins) == 3 else None)
        assert np.allclose(_np(out), exp.numpy(), atol=1e-4)
    # PAR-41 census rerun @d08a7e37f: aten.linear's 1-D-input OpInfo sample
    # decomposes to t + unsqueeze + mm + squeeze_.dim - the missing squeeze_
    # spec sent that node to CPU, counting `linear` as the census's top
    # fallback. The whole 1-D graph must lower end to end.
    t1, w1 = torch.randn(8), torch.randn(6, 8)
    g = torch.fx.Graph()
    pw, px = g.placeholder("w"), g.placeholder("x")
    n_t = g.call_function(torch.ops.aten.t.default, (pw,), {})
    n_u = g.call_function(torch.ops.aten.unsqueeze.default, (px, 0), {})
    n_mm = g.call_function(torch.ops.aten.mm.default, (n_u, n_t), {})
    n_sq = g.call_function(torch.ops.aten.squeeze_.dim, (n_mm, 0), {})
    g.output(n_sq)
    gm = torch.fx.GraphModule(torch.nn.Module(), g)
    run, stats = mlx_vulkan.make_executor(gm)
    out = run(w1, t1)
    assert stats["cpu"] == [], stats
    exp = torch.nn.functional.linear(t1, w1)
    assert np.allclose(_np(out), exp.numpy(), atol=1e-4)
    print("test_linear PASS")


def test_squeeze_inplace():
    # squeeze_ covers aten.squeeze_.default / .dim / .dims via _opname's
    # first-component mapping; the executor's inplace rebinding gives the
    # input node the squeezed value, matching torch's in-place semantics.
    x = torch.randn(1, 4, 1, 3)
    for target, args in ((torch.ops.aten.squeeze_.default, ()),
                         (torch.ops.aten.squeeze_.dim, (0,)),
                         (torch.ops.aten.squeeze_.dim, (2,))):
        g = torch.fx.Graph()
        ph = g.placeholder("x")
        n = g.call_function(target, (ph,) + args, {})
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(x)
        assert stats["cpu"] == [], (target, stats)
        exp = x.clone()
        target(exp, *args) if args else exp.squeeze_()
        assert np.allclose(_np(out), exp.numpy(), atol=0)
    # squeeze.dims takes an int[] dim list positionally
    g = torch.fx.Graph()
    ph = g.placeholder("x")
    n = g.call_function(torch.ops.aten.squeeze.dims, (ph, [0, 2]), {})
    g.output(n)
    gm = torch.fx.GraphModule(torch.nn.Module(), g)
    run, stats = mlx_vulkan.make_executor(gm)
    out = run(x)
    assert stats["cpu"] == [], stats
    assert np.allclose(_np(out), x.squeeze().numpy(), atol=0)
    print("test_squeeze_inplace PASS")


def test_clamp_bounds():
    # PAR-41 census rerun (w7R, true main): clamp_min.clamp_max had no specs
    # (plain FALLBACK). Scalar bounds pass python numbers, .Tensor bounds pass
    # broadcastable tensors; the in-place variants share the lowerings.
    x = torch.randn(4, 5)
    lo = torch.full((5,), -0.5)
    hi = torch.full((5,), 0.5)
    cases = (
        (torch.ops.aten.clamp_min.default, (x,), {"min": 0.2},
         torch.clamp_min(x, 0.2)),
        (torch.ops.aten.clamp_min.Tensor, (x, lo), {},
         torch.clamp_min(x, lo)),
        (torch.ops.aten.clamp_max.default, (x,), {"max": -0.2},
         torch.clamp_max(x, -0.2)),
        (torch.ops.aten.clamp_max.Tensor, (x, hi), {},
         torch.clamp_max(x, hi)),
        (torch.ops.aten.clamp_min_.default, (x,), {"min": 0.0},
         x.clone().clamp_min_(0.0)),
        (torch.ops.aten.clamp_max_.default, (x,), {"max": 0.0},
         x.clone().clamp_max_(0.0)),
        (torch.ops.aten.clamp.Tensor, (x, lo, hi), {},
         torch.clamp(x, lo, hi)),
    )
    for target, ins, kw, ref in cases:
        g = torch.fx.Graph()
        phs = [g.placeholder(f"p{i}") for i in range(len(ins))]
        n = g.call_function(target, tuple(phs), kw)
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(*ins)
        assert stats["cpu"] == [], (target, stats)
        assert np.allclose(_np(out), ref.numpy(), atol=1e-6), target
    print("test_clamp_bounds PASS")


def test_cat_clone():
    # PT-AC: aten.cat.default (PAR-41 rank 13, 16,632 receipts) and
    # aten.clone.default (rank 97, op_db-only) were already registered —
    # the gap was coverage plus two edge defects fixed here: out-of-range
    # cat dims silently wrapped via `dim % nd` (torch IndexErrors), and
    # identity clone on a torch-tensor env value let a downstream in-place
    # op mutate the source's storage.
    rng = np.random.RandomState(5)

    def fx_run(nodes_fn, ins):
        g = torch.fx.Graph()
        phs = [g.placeholder(f"p{i}") for i in range(len(ins))]
        out = nodes_fn(g, phs)
        g.output(out)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        return run(*ins), stats

    # multi-input cat, dim=1, fp32 + bf16
    for dt in (torch.float32, torch.bfloat16):
        xs = [torch.tensor(rng.randn(2, n).astype(np.float32), dtype=dt)
              for n in (3, 4, 1)]
        out, stats = fx_run(
            lambda g, phs: g.call_function(torch.ops.aten.cat.default,
                                           ([phs[0], phs[1], phs[2]], 1), {}),
            xs)
        ref = torch.cat(xs, 1)
        assert stats["cpu"] == [], stats
        assert "cat" in stats["mlx"], stats
        assert np.allclose(_np(out), ref.float().numpy(), atol=2e-2)
        # dtype fidelity at the lowering: bf16 stays bf16 (the executor's
        # _torch output widens bf16 -> fp32, numpy has no bf16 buffer)
        got = mlx_vulkan.ATEN_TABLE["cat"]([mlx_vulkan._mx(x) for x in xs], 1)
        assert got.dtype == (mx.bfloat16 if dt == torch.bfloat16 else mx.float32), got.dtype

    # non-contiguous inputs on the cat axis
    xa = torch.tensor(rng.randn(4, 3).astype(np.float32)).t()
    xb = torch.tensor(rng.randn(4, 3).astype(np.float32)).t()
    assert not xa.is_contiguous() and not xb.is_contiguous()
    out, stats = fx_run(
        lambda g, phs: g.call_function(torch.ops.aten.cat.default,
                                       ([phs[0], phs[1]], 0), {}),
        [xa, xb])
    assert stats["cpu"] == [], stats
    assert np.allclose(_np(out), torch.cat([xa, xb], 0).numpy())

    # negative dim + empty-tensor filtering
    ea = torch.tensor(rng.randn(2, 3).astype(np.float32))
    eb = torch.empty(2, 0)
    out, stats = fx_run(
        lambda g, phs: g.call_function(torch.ops.aten.cat.default,
                                       ([phs[0], phs[1]], -1), {}),
        [ea, eb])
    assert stats["cpu"] == [], stats
    assert np.allclose(_np(out), torch.cat([ea, eb], -1).numpy())

    # out-of-range dim: torch IndexErrors, the executor must not silently
    # wrap to another axis
    try:
        torch.cat([ea, ea], 5)
        raise AssertionError("torch.cat accepted dim=5 on 2-D")
    except IndexError:
        pass
    try:
        fx_run(lambda g, phs: g.call_function(torch.ops.aten.cat.default,
                                              ([phs[0], phs[1]], 5), {}),
               [ea, ea])
        raise AssertionError("cat dim=5 on 2-D lowered silently")
    except IndexError:
        pass

    # clone lowers and returns equal values; clone-then-mul_ leaves the
    # source unmutated, and mul_ on the source leaves the clone unchanged
    z = torch.tensor([2.0, 3.0, 4.0])
    out, stats = fx_run(
        lambda g, phs: g.call_function(torch.ops.aten.clone.default,
                                       (phs[0],), {}),
        [z])
    assert stats["cpu"] == [], stats
    assert "clone" in stats["mlx"], stats
    assert np.allclose(_np(out), z.numpy())

    def clone_mul_graph(mutate_clone):
        def f(g, phs):
            cl = g.call_function(torch.ops.aten.clone.default, (phs[0],), {})
            tgt, operand = (cl, phs[0]) if mutate_clone else (phs[0], cl)
            g.call_function(torch.ops.aten.mul_.Tensor, (tgt, operand), {})
            return g.call_function(torch.ops.aten.cat.default,
                                   ([cl, phs[0]], 0), {})
        return f

    out, stats = fx_run(clone_mul_graph(True), [z])
    ref = torch.cat([z * z, z], 0)          # b = z.clone(); b *= z
    assert stats["cpu"] == [], stats
    assert np.allclose(_np(out), ref.numpy()), _np(out)

    out, stats = fx_run(clone_mul_graph(False), [z])
    ref = torch.cat([z, z * z], 0)          # b = z.clone(); z *= z
    assert stats["cpu"] == [], stats
    assert np.allclose(_np(out), ref.numpy()), _np(out)

    # compiled executor: same alias semantics
    g = torch.fx.Graph()
    a = g.placeholder("a")
    cl = g.call_function(torch.ops.aten.clone.default, (a,), {})
    g.call_function(torch.ops.aten.mul_.Tensor, (a, cl), {})
    g.output(g.call_function(torch.ops.aten.cat.default, ([cl, a], 0), {}))
    gm = torch.fx.GraphModule(torch.nn.Module(), g)
    run = mlx_vulkan.make_compiled_executor(gm, dt=mx.float32)
    out = run(z)
    o = out[0] if isinstance(out, (tuple, list)) else out
    assert np.allclose(_np(o), torch.cat([z, z * z], 0).numpy()), _np(o)

    # clone of a torch-tensor env value (post-fallback crossing) must be a
    # real duplicate: an in-place op on the clone cannot reach the source
    src = torch.tensor([1.0, 2.0])
    dup = mlx_vulkan._FUNC_SPECS["clone"](src)
    assert dup is not src
    dup.mul_(5)
    assert src.tolist() == [1.0, 2.0], src.tolist()
    print("test_cat_clone PASS")


def test_dispatch_registered():
    assert torch.topk in mlx_vulkan.FUNC_TABLE
    assert torch.multinomial in mlx_vulkan.FUNC_TABLE
    assert torch.bincount in mlx_vulkan.FUNC_TABLE
    for name in ("topk", "multinomial", "convolution", "convolution_backward",
                 "_native_batch_norm_legit_functional", "threshold_backward", "t",
                 "gelu_backward", "tanh_backward", "embedding_dense_backward", "linear",
                 "cat", "clone", "bincount"):
        assert name in mlx_vulkan.ATEN_TABLE, name
    print("test_dispatch_registered PASS")


def test_numel():
    rng = np.random.RandomState(9)
    for shape in ((), (0,), (5,), (2, 4, 8), (1, 1)):
        x = np.asarray(rng.randn(*shape), dtype=np.float32)
        exp = torch.numel(torch.tensor(x))
        got = mlx_vulkan._FUNC_SPECS["numel"](mx.array(x))
        assert got == exp, (shape, got, exp)
        assert isinstance(got, int), (shape, type(got))
    # through the eager executor: the aten.numel node must lower (glue),
    # not fall back to the CPU op
    t = torch.randn(3, 5, 2)
    g = torch.fx.Graph()
    ph = g.placeholder("x")
    n = g.call_function(torch.ops.aten.numel.default, (ph,))
    g.output(n)
    gm = torch.fx.GraphModule(torch.nn.Module(), g)
    run, stats = mlx_vulkan.make_executor(gm)
    out = run(mx.array(t.numpy()))
    assert out == t.numel(), (out, t.numel())
    assert "numel" in stats["mlx"], stats
    assert "numel" not in stats["cpu"], stats
    print("test_numel PASS")


def test_slice():
    rng = np.random.RandomState(11)
    x = rng.randn(6, 16, 9).astype(np.float32)
    tx = torch.tensor(x)
    a = mx.array(x)
    cases = [
        (1, 2, 10, 1),      # basic
        (1, None, None, 1),  # full dim
        (0, 3, None, 1),     # open stop
        (1, None, 5, 1),     # open start
        (2, -4, -1, 1),      # negative bounds
        (1, 30, 40, 1),      # clamped out-of-range
        (2, 0, 9, 2),        # positive step
    ]
    for dim, start, end, step in cases:
        exp = torch.ops.aten.slice.Tensor(tx, dim, start, end, step).numpy()
        got = mlx_vulkan._slice(a, dim, start, end, step)
        assert np.array_equal(_np(got), exp), (dim, start, end, step)
    # PT-U6: aten.slice.Tensor defaults every arg after self — the OpInfo
    # census hand-samples `slice(x, 0)` (dim only) and all-kwarg calls,
    # which TypeError'd against the old required-arg signature
    opt_cases = [
        ((0,), {}),                                   # dim only
        ((), {"dim": 1, "start": 1, "end": -2}),      # all kwargs
        ((), {"dim": 1, "start": 1, "end": -2, "step": 3}),
        ((), {"dim": 0, "start": -10, "end": -2, "step": 2}),
        ((), {}),                                     # every default
    ]
    for pos, kw in opt_cases:
        exp = torch.ops.aten.slice.Tensor(tx, *pos, **kw).numpy()
        got = mlx_vulkan._slice(a, *pos, **kw)
        assert np.array_equal(_np(got), exp), (pos, kw)
    # through the eager executor: the aten.slice node must lower
    t = torch.randn(4, 12)
    for dim, start, end, step in ((0, 1, 3, 1), (1, None, 7, 2)):
        g = torch.fx.Graph()
        ph = g.placeholder("x")
        n = g.call_function(torch.ops.aten.slice.Tensor,
                            (ph, dim, start, end, step))
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(mx.array(t.numpy()))
        exp = torch.ops.aten.slice.Tensor(t, dim, start, end, step).numpy()
        assert np.array_equal(_np(out), exp), (dim, start, end, step)
        assert "slice" in stats["mlx"], stats
        assert "slice" not in stats["cpu"], stats
    # PT-U6: dim-only and kwargs node forms through the executor (the
    # OpInfo census's exact dispatch-miss shapes)
    for pos, kw in (((0,), {}), ((), {"dim": 1, "start": 1, "end": -2})):
        g = torch.fx.Graph()
        ph = g.placeholder("x")
        n = g.call_function(torch.ops.aten.slice.Tensor, (ph, *pos), kw)
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(mx.array(t.numpy()))
        exp = torch.ops.aten.slice.Tensor(t, *pos, **kw).numpy()
        assert np.array_equal(_np(out), exp), (pos, kw)
        assert "slice" in stats["mlx"], stats
        assert "slice" not in stats["cpu"], stats
    print("test_slice PASS")


def test_fft():
    # PT-AU-a: aten.fft_fft / aten.fft_ifft -> mx.fft — audio-model ops
    # (Parakeet, Whisper). Parity vs torch CPU over fp32 (promotes to
    # complex64) and complex64 inputs, exercising n (pad/truncate), dim
    # and norm; then the executor must lower both aten nodes.
    rng = np.random.RandomState(17)
    xr = rng.randn(4, 6, 10).astype(np.float32)
    xc = (rng.randn(4, 6, 10) + 1j * rng.randn(4, 6, 10)).astype(np.complex64)
    for name, torch_op in (("fft_fft", torch.ops.aten.fft_fft),
                           ("fft_ifft", torch.ops.aten.fft_ifft)):
        low = mlx_vulkan._FUNC_SPECS[name]
        for x_np in (xr, xc):
            tx = torch.tensor(x_np)
            a = mx.array(x_np)
            for pos, kw in [
                ((), {}),                              # all defaults
                ((10,), {}),                           # positional n
                ((), {"n": 16}),                       # pad with zeros
                ((), {"n": 4}),                        # truncate
                ((), {"dim": 1}),                      # middle axis
                ((), {"dim": -1, "norm": "ortho"}),    # normalization
                ((), {"dim": 0, "norm": "forward"}),   # axis 0 + forward
            ]:
                exp = torch_op(tx, *pos, **kw).resolve_conj().numpy()
                got = low(a, *pos, **kw)
                assert np.allclose(_np(got), exp, rtol=2e-4, atol=2e-5), \
                    (name, x_np.dtype, pos, kw)
        t = torch.randn(4, 12)
        g = torch.fx.Graph()
        ph = g.placeholder("x")
        n = g.call_function(torch_op, (ph,), {})
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(mx.array(t.numpy()))
        exp = torch_op(t).resolve_conj().numpy()
        assert np.allclose(_np(out), exp, rtol=2e-4, atol=2e-5), name
        assert name in stats["mlx"], stats
        assert name not in stats["cpu"], stats
    print("test_fft PASS")


def test_rfft():
    # PT-AU-b: aten.fft_rfft / aten.fft_irfft -> mx.fft — the
    # real<->complex transforms (Parakeet mel-spectrogram). Parity vs
    # torch CPU: rfft on fp32 input (promotes to complex64), irfft on
    # complex64 input (fp32 out), exercising n, dim and norm.
    rng = np.random.RandomState(29)
    xr = rng.randn(4, 6, 10).astype(np.float32)
    xc = (rng.randn(4, 6, 10) + 1j * rng.randn(4, 6, 10)).astype(np.complex64)
    for name, torch_op, x_np in (
            ("fft_rfft", torch.ops.aten.fft_rfft, xr),
            ("fft_irfft", torch.ops.aten.fft_irfft, xc)):
        low = mlx_vulkan._FUNC_SPECS[name]
        tx = torch.tensor(x_np)
        a = mx.array(x_np)
        for pos, kw in [
            ((), {}),                              # all defaults
            ((10,), {}),                           # positional n
            ((), {"n": 16}),                       # pad with zeros
            ((), {"n": 4}),                        # truncate
            ((), {"dim": 1}),                      # middle axis
            ((), {"dim": -1, "norm": "ortho"}),    # normalization
            ((), {"dim": 0, "norm": "forward"}),   # axis 0 + forward
        ]:
            exp = torch_op(tx, *pos, **kw).resolve_conj().numpy()
            got = low(a, *pos, **kw)
            assert np.allclose(_np(got), exp, rtol=2e-4, atol=2e-5), \
                (name, x_np.dtype, pos, kw)
        if name == "fft_rfft":
            t = torch.randn(4, 12)
        else:
            t = (torch.randn(4, 7) + 1j * torch.randn(4, 7))
def test_fft2():
    # PT-AU-c: aten.fft_fft2 / aten.fft_ifft2 -> mx.fft — the 2-D
    # transforms (vision, spectrogram models). Parity vs torch CPU over
    # fp32 and complex64 inputs, exercising s (per-axis pad/truncate),
    # dim (axis pair) and norm.
    rng = np.random.RandomState(41)
    xr = rng.randn(4, 6, 10).astype(np.float32)
    xc = (rng.randn(4, 6, 10) + 1j * rng.randn(4, 6, 10)).astype(np.complex64)
    for name, torch_op in (("fft_fft2", torch.ops.aten.fft_fft2),
                           ("fft_ifft2", torch.ops.aten.fft_ifft2)):
        low = mlx_vulkan._FUNC_SPECS[name]
        for x_np in (xr, xc):
            tx = torch.tensor(x_np)
            a = mx.array(x_np)
            for pos, kw in [
                ((), {}),                                # all defaults
                (([8, 12],), {}),                        # positional s
                ((), {"s": [3, 5]}),                     # truncate both
                ((), {"dim": [0, 1]}),                   # leading axes
                ((), {"dim": [-1, -2], "norm": "ortho"}),  # swapped axes
                ((), {"s": [4, 6], "dim": [0, 2],
                      "norm": "forward"}),               # all three
            ]:
                exp = torch_op(tx, *pos, **kw).resolve_conj().numpy()
                got = low(a, *pos, **kw)
                assert np.allclose(_np(got), exp, rtol=2e-4, atol=2e-5), \
                    (name, x_np.dtype, pos, kw)
        t = torch.randn(4, 12, 8)
        g = torch.fx.Graph()
        ph = g.placeholder("x")
        n = g.call_function(torch_op, (ph,), {})
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(mx.array(t.numpy()))
        exp = torch_op(t).resolve_conj().numpy()
        assert np.allclose(_np(out), exp, rtol=2e-4, atol=2e-5), name
        assert name in stats["mlx"], stats
        assert name not in stats["cpu"], stats
    print("test_rfft PASS")
    print("test_fft2 PASS")


def test_transpose_expand():
    # PT-Z: aten.transpose.int (PAR-41 census rank 4, 59592 receipts) and
    # aten.expand.default (rank 33, 233 receipts) — broadcast glue around
    # matmul/SDPA. Shape + digest parity vs eager on 2D/4D, covering
    # negative dims, the -1 keep-dim sentinel, and leading broadcast dims.
    def _exec(target, ins):
        g = torch.fx.Graph()
        targs = [a for a in ins if torch.is_tensor(a)]
        phs = [g.placeholder(f"p{i}") for i in range(len(targs))]
        pit = iter(phs)
        args = tuple(next(pit) if torch.is_tensor(a) else a for a in ins)
        n = g.call_function(target, args)
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(*[mx.array(t.numpy()) for t in targs])
        return torch.as_tensor(_np(out)), stats

    x2, x4 = torch.randn(3, 5), torch.randn(2, 3, 4, 5)
    for ins in ((x2, 0, 1), (x2, -1, 0), (x4, 1, 3), (x4, -2, -1)):
        got, stats = _exec(torch.ops.aten.transpose.int, ins)
        exp = torch.ops.aten.transpose.int(*ins)
        assert got.shape == exp.shape and torch.equal(got, exp), (ins[1:], got.shape, exp.shape)
        assert "transpose" in stats["mlx"], stats
        assert "transpose" not in stats["cpu"], stats

    v1 = torch.randn(5)
    for ins in ((v1, (3, -1)),                # leading broadcast dim + sentinel
                (x2, (-1, -1)),               # keep both dims
                (x2, (2, -1, -1)),            # leading dim + two sentinels
                (torch.randn(1, 4), (3, -1)),
                (x4, (-1, -1, -1, -1)),
                (torch.randn(1, 4), (2, 3, -1, 4))):
        got, stats = _exec(torch.ops.aten.expand.default, ins)
        exp = torch.ops.aten.expand.default(*ins)
        assert got.shape == exp.shape and torch.equal(got, exp), (ins[1], got.shape, exp.shape)
        assert "expand" in stats["mlx"], stats
        assert "expand" not in stats["cpu"], stats

    # -1 in a leading non-existent dim is a lowering error (eager errors too)
    try:
        mlx_vulkan._expand(mx.array(v1.numpy()), (-1, 2))
        raise AssertionError("leading -1 must not lower")
    except ValueError:
        pass
    print("test_transpose_expand PASS")
def test_sum():
    # PT-U1: aten.sum.dim_IntList is the PAR-41 census top remaining fallback
    # (6,025 uses). The spec existed, but three forms fell back or mismatched:
    # dim 0/-1 on a 0-d tensor (mx.sum rejects axis >= ndim), an empty dim
    # list (aten reduces all dims), and the dtype= kwarg (was swallowed).
    # Prove the eager executor lowers every form (stats["mlx"], no stats["cpu"])
    # and matches torch CPU at fp32 and bf16.
    x32 = torch.tensor([[1.5, -2.0, 0.25], [3.0, -1.0, 2.0]])
    xb = x32.bfloat16()
    x0 = torch.tensor(5.0)
    cases = [
        (x32, {"dim": [1]}, torch.sum(x32, dim=[1])),
        (x32, {"dim": [1], "keepdim": True}, torch.sum(x32, dim=[1], keepdim=True)),
        (x32, {"dim": (0, 1)}, torch.sum(x32, dim=(0, 1))),
        (x32, {"dim": [-1]}, torch.sum(x32, dim=[-1])),
        (x32, {"dim": []}, torch.sum(x32)),
        (x32, {"dim": [], "keepdim": True}, torch.sum(x32, dim=[0, 1], keepdim=True)),
        (xb, {"dim": [1], "dtype": torch.float32}, torch.sum(xb, dim=[1], dtype=torch.float32)),
        (x0, {"dim": [0]}, torch.ops.aten.sum.dim_IntList(x0, [0])),
        (x0, {"dim": [-1], "keepdim": True}, torch.ops.aten.sum.dim_IntList(x0, [-1], True)),
    ]
    for ins, kw, ref in cases:
        g = torch.fx.Graph()
        ph = g.placeholder("p0")
        n = g.call_function(torch.ops.aten.sum.dim_IntList, (ph,), kw)
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(ins)
        assert stats["cpu"] == [], (stats, kw)
        assert any("sum" in s for s in stats["mlx"]), (stats, kw)
        got = out.float().numpy()
        assert np.allclose(got, ref.float().numpy(), atol=2e-2), (kw, got, ref.float().numpy())
        assert out.dtype == ref.dtype, (kw, out.dtype, ref.dtype)
    for kw, ref in (({"dim": [1]}, torch.sum(xb, dim=[1])),
                    ({"dim": [1], "keepdim": True}, torch.sum(xb, dim=[1], keepdim=True))):
        g = torch.fx.Graph()
        ph = g.placeholder("p0")
        n = g.call_function(torch.ops.aten.sum.dim_IntList, (ph,), kw)
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(xb)
        assert stats["cpu"] == [], (stats, kw)
        got = out.float().numpy()
        assert np.allclose(got, ref.float().numpy(), atol=3e-2), (kw, got, ref.float().numpy())
    print("test_sum PASS")


def test_reductions():
    # PT-AB: mean.dim had the same 0-d/empty-dims/dtype gaps fixed for sum in
    # #867; var/var_mean/std_mean had no spec at all; and the std lambda
    # ignored `correction` so it silently computed ddof=0 (biased) where torch
    # defaults to ddof=1 (unbiased). Covers dim lists, keepdim, empty-dims,
    # correction values, 0-d tensors, dtype cast, fp32 + bf16 + fp16.
    x32 = torch.tensor([[1.5, -2.0, 0.25], [3.0, -1.0, 2.0]])
    xb = x32.bfloat16()
    xh = x32.half()
    x0 = torch.tensor(5.0)

    def run_one(target, ins, kw):
        ref = target(*ins, **kw)
        g = torch.fx.Graph()
        phs = [g.placeholder(f"p{i}") for i in range(len(ins))]
        n = g.call_function(target, tuple(phs), kw)
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(*ins)
        assert stats["cpu"] == [], (stats, str(target), kw)
        # #864: _torch widens bf16 outputs to f32 (numpy has no bf16 buffer)
        assert out.dtype == ref.dtype or (ref.dtype == torch.bfloat16 and out.dtype == torch.float32), \
            (str(target), out.dtype, ref.dtype)
        # allclose broadcasts — pin the shape too so a scalar-vs-(1,1)
        # keepdim slip can't pass silently
        assert torch.as_tensor(out).shape == ref.shape, \
            (str(target), kw, torch.as_tensor(out).shape, ref.shape)
        assert np.allclose(torch.as_tensor(out).float().numpy(), ref.float().numpy(), atol=2e-2), \
            (str(target), kw, torch.as_tensor(out).float().numpy(), ref.float().numpy())

    for target, ins, kw in [
        (torch.ops.aten.mean.dim, (x32,), {"dim": [1]}),
        (torch.ops.aten.mean.dim, (x32,), {"dim": [1], "keepdim": True}),
        (torch.ops.aten.mean.dim, (x32,), {"dim": []}),
        (torch.ops.aten.mean.dim, (x32,), {"dim": [1], "dtype": torch.float32}),
        (torch.ops.aten.mean.dim, (x0,), {"dim": [0]}),
        (torch.ops.aten.mean.dim, (x0,), {"dim": [-1], "keepdim": True}),
        (torch.ops.aten.mean.dim, (xb,), {"dim": [1]}),
        (torch.ops.aten.mean.dim, (xh,), {"dim": [1]}),
        (torch.ops.aten.mean.dim, (x32,), {"dim": [0, 1]}),
        (torch.ops.aten.mean.dim, (x32,), {"dim": [0, 1], "keepdim": True}),
        (torch.ops.aten.var.dim, (x32,), {"dim": [1]}),
        (torch.ops.aten.var.dim, (x32,), {"dim": [1], "unbiased": False}),
        (torch.ops.aten.var.dim, (x32,), {"dim": [0], "keepdim": True}),
        (torch.ops.aten.var.dim, (x32,), {"dim": []}),
        (torch.ops.aten.var.dim, (x32,), {"dim": [0, 1]}),
        (torch.ops.aten.var.dim, (x32,), {"dim": [0, 1], "keepdim": True}),
        (torch.ops.aten.var.dim, (xh,), {"dim": [1]}),
        (torch.ops.aten.std.dim, (x32,), {"dim": [1]}),
        (torch.ops.aten.std.dim, (x32,), {"dim": [0], "keepdim": True}),
        (torch.ops.aten.std.dim, (x32,), {"dim": [0, 1]}),
        (torch.ops.aten.std.dim, (x32,), {"dim": [0, 1], "keepdim": True}),
        (torch.ops.aten.std.dim, (xb,), {"dim": [1]}),
        (torch.ops.aten.std.dim, (xh,), {"dim": [1]}),
    ]:
        run_one(target, ins, kw)

    # correction lives on the .correction overloads (unbiased=1 default)
    for target in (torch.ops.aten.var.correction, torch.ops.aten.std.correction):
        for corr in (0, 1, 2):
            run_one(target, (x32,), {"dim": [1], "correction": corr})

    # .default overloads bind a bool `unbiased` as arg 2, not dim — a missed
    # rebind once produced per-row vectors instead of scalars (w74 review)
    for target in (torch.ops.aten.var.default, torch.ops.aten.std.default):
        for ub in (True, False):
            ref = target(x32, ub)
            g = torch.fx.Graph()
            ph = g.placeholder("p0")
            n = g.call_function(target, (ph, ub), {})
            g.output(n)
            gm = torch.fx.GraphModule(torch.nn.Module(), g)
            run, stats = mlx_vulkan.make_executor(gm)
            out = run(x32)
            assert stats["cpu"] == [], (stats, str(target), ub)
            assert np.allclose(torch.as_tensor(out).float().numpy(), ref.float().numpy(), atol=2e-2), \
                (str(target), ub, torch.as_tensor(out).float().numpy(), ref.float().numpy())

    # dof<=0 semantics (w74 review): positive ssq / nonpositive dof -> +inf,
    # zero ssq -> nan; negative correction widens dof. Scalar/empty inputs
    # intentionally fall back to CPU (subtle inf/nan cases) — parity only.
    x3 = torch.tensor([1.0, 2.0, 3.0])
    for target, ins, kw, lowers in [
        (torch.ops.aten.var.correction, (x3,), {"dim": [0], "correction": 3.5}, True),
        (torch.ops.aten.var.correction, (x3,), {"dim": [0], "correction": 3}, True),
        (torch.ops.aten.std.correction, (x3,), {"dim": [0], "correction": 3.5}, True),
        (torch.ops.aten.var.correction, (x3,), {"dim": [0], "correction": -1}, True),
        (torch.ops.aten.var.correction, (x0,), {"correction": -1}, False),
        (torch.ops.aten.var.correction, (x0,), {"correction": 1}, False),
        (torch.ops.aten.std.correction, (x0,), {"correction": 2}, False),
        (torch.ops.aten.var.correction, (x32,), {"dim": [1], "correction": 0.5}, True),
    ]:
        ref = target(*ins, **kw)
        g = torch.fx.Graph()
        ph = g.placeholder("p0")
        n = g.call_function(target, (ph,), kw)
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(*ins)
        assert (stats["cpu"] == []) == lowers, (stats, str(target), kw)
        assert np.allclose(torch.as_tensor(out).float().numpy(), ref.float().numpy(), atol=2e-2, equal_nan=True), \
            (str(target), kw, torch.as_tensor(out).float().numpy(), ref.float().numpy())

    # tuple-output ops
    for target, kw in ((torch.ops.aten.var_mean.dim, {"dim": [1]}),
                       (torch.ops.aten.std_mean.dim, {"dim": [1]}),
                       (torch.ops.aten.var_mean.default, {}),
                       (torch.ops.aten.std_mean.default, {})):
        ref = target(x32, **kw)
        g = torch.fx.Graph()
        ph = g.placeholder("p0")
        n = g.call_function(target, (ph,), kw)
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(x32)
        assert stats["cpu"] == [], (stats, str(target))
        for o, r in zip(out, ref):
            assert np.allclose(torch.as_tensor(o).float().numpy(), r.float().numpy(), atol=2e-2), \
                (str(target), o, r)
    print("test_reductions PASS")


def test_hyperbolic():
    # PT-U11: the hyperbolic family — the top unclaimed aten family in
    # w7R's PAR-41 fallback census once the circular arc-trig ops went to
    # #889. Prove the eager executor lowers each op (stats["mlx"]) and
    # matches torch CPU at fp32 and bf16.
    u = torch.tensor([[0.5, -0.75], [0.125, 0.999]])
    v = torch.tensor([[1.5, 2.0], [1.001, 4.25]])   # acosh domain: x >= 1
    a = torch.tensor([[0.5, -0.75], [0.125, 0.9]])  # atanh domain: |x| < 1
    ub, vb, ab = u.bfloat16(), v.bfloat16(), a.bfloat16()
    cases = [
        (torch.ops.aten.sinh.default, (u,), torch.sinh(u), "sinh"),
        (torch.ops.aten.sinh.default, (ub,), torch.sinh(ub), "sinh"),
        (torch.ops.aten.cosh.default, (u,), torch.cosh(u), "cosh"),
        (torch.ops.aten.cosh.default, (ub,), torch.cosh(ub), "cosh"),
        (torch.ops.aten.asinh.default, (u,), torch.asinh(u), "asinh"),
        (torch.ops.aten.asinh.default, (ub,), torch.asinh(ub), "asinh"),
        (torch.ops.aten.acosh.default, (v,), torch.acosh(v), "acosh"),
        (torch.ops.aten.acosh.default, (vb,), torch.acosh(vb), "acosh"),
        (torch.ops.aten.atanh.default, (a,), torch.atanh(a), "atanh"),
        (torch.ops.aten.atanh.default, (ab,), torch.atanh(ab), "atanh"),
    ]
    for target, ins, ref, name in cases:
        g = torch.fx.Graph()
        phs = [g.placeholder(f"p{i}") for i in range(len(ins))]
        n = g.call_function(target, tuple(phs), {})
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(*ins)
        assert stats["cpu"] == [], (stats, name)
        assert any(name in s for s in stats["mlx"]), (stats, name)
        assert np.allclose(out.float().numpy(), ref.float().numpy(),
                           atol=2e-2), (name, out.float().numpy())
        assert out.dtype == ref.dtype or (
            ref.dtype == torch.bfloat16 and out.dtype == torch.float32), \
            (name, out.dtype, ref.dtype)
    # domain guards: acosh(x < 1) and atanh(|x| >= 1) are NaN in torch;
    # the lowering must produce NaN, not a wrong number or an exception.
    for target, oob in ((torch.ops.aten.acosh.default,
                         torch.tensor([0.5, -1.0])),
                        (torch.ops.aten.atanh.default,
                         torch.tensor([1.0, -1.5]))):
        g = torch.fx.Graph()
        p = g.placeholder("p0")
        n = g.call_function(target, (p,), {})
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(oob)
        assert stats["cpu"] == [], stats
        assert bool(torch.isnan(out).all()) == bool(
            torch.isnan(target(oob)).all()), target
    # IEEE edges the Vulkan kernels drop: sinh(-0) keeps the sign bit,
    # asinh(+/-inf) returns the signed infinities, cosh(+/-inf) = +inf,
    # acosh(+inf) = +inf. Pin value AND sign bit against torch.
    for target, xv in (
            (torch.ops.aten.sinh.default, -0.0),
            (torch.ops.aten.sinh.default, float("inf")),
            (torch.ops.aten.sinh.default, float("-inf")),
            (torch.ops.aten.asinh.default, float("inf")),
            (torch.ops.aten.asinh.default, float("-inf")),
            (torch.ops.aten.asinh.default, -0.0),
            (torch.ops.aten.cosh.default, float("inf")),
            (torch.ops.aten.cosh.default, float("-inf")),
            (torch.ops.aten.acosh.default, float("inf"))):
        xt = torch.tensor([xv])
        g = torch.fx.Graph()
        p = g.placeholder("p0")
        n = g.call_function(target, (p,), {})
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(xt)
        ref = target(xt)
        assert stats["cpu"] == [], (target, stats)
        assert out.item() == ref.item(), (target, xv, out.item(), ref.item())
        assert math.copysign(1.0, out.item()) == \
            math.copysign(1.0, ref.item()), (target, xv, out.item())
    print("test_hyperbolic PASS")


def test_piecewise_activations():
    # PT-AL-b: the piecewise activation family (MobileNetV3 et al.) —
    # hardswish, hardsigmoid, hardshrink, softshrink, tanhshrink, softsign.
    # Prove the eager executor lowers each op (stats["mlx"], no CPU leg)
    # and matches torch at fp32 and bf16; the bf16 reference is computed
    # in fp32 and compared with a bf16-scale tolerance.
    x = torch.tensor([[-4.0, -2.9, -0.49, 0.0, 0.51, 3.1, 7.0],
                      [-3.2, -0.5, 0.5, 1.0, -1.0, 2.9, -7.0]])
    cases = [
        (torch.ops.aten.hardswish.default, (x,), torch.nn.functional.hardswish(x), "hardswish"),
        (torch.ops.aten.hardsigmoid.default, (x,), torch.nn.functional.hardsigmoid(x), "hardsigmoid"),
        (torch.ops.aten.hardshrink.default, (x, 0.5), torch.nn.functional.hardshrink(x, 0.5), "hardshrink"),
        (torch.ops.aten.softshrink.default, (x, 0.5), torch.nn.functional.softshrink(x, 0.5), "softshrink"),
    ]
    for dtype, tol in ((torch.float32, 1e-5), (torch.bfloat16, 2e-2)):
        for target, ins, ref, name in cases:
            ins = tuple(t.to(dtype) if torch.is_tensor(t) else t for t in ins)
            ref = ref.to(torch.float32) if dtype == torch.bfloat16 else ref
            g = torch.fx.Graph()
            phs = [g.placeholder(f"p{i}") for i in range(len(ins))]
            n = g.call_function(target, tuple(phs), {})
            g.output(n)
            gm = torch.fx.GraphModule(torch.nn.Module(), g)
            run, stats = mlx_vulkan.make_executor(gm)
            out = run(*ins)
            assert stats["cpu"] == [], (stats, name)
            assert any(name in s for s in stats["mlx"]), (stats, name)
            assert np.allclose(out.float().numpy(), ref.float().numpy(),
                               atol=tol), (name, dtype, out.float().numpy())
    # boundary pins: hardshrink/softshrink kill |x| == lambd exactly;
    # hardsigmoid saturates at x <= -3 and x >= 3.
    edge = torch.tensor([-0.5, 0.5, -3.0, 3.0])
    for target, ins, ref, name in (
            (torch.ops.aten.hardshrink.default, (edge, 0.5),
             torch.tensor([0.0, 0.0, -3.0, 3.0]), "hardshrink-edge"),
            (torch.ops.aten.hardsigmoid.default, (edge,),
             torch.tensor([2.5 / 6, 3.5 / 6, 0.0, 1.0]), "hardsigmoid-edge")):
        g = torch.fx.Graph()
        phs = [g.placeholder(f"p{i}") for i in range(len(ins))]
        n = g.call_function(target, tuple(phs), {})
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(*ins)
        assert stats["cpu"] == [], (stats, name)
        assert np.allclose(out.float().numpy(), ref.numpy(), atol=1e-5), \
            (name, out.float().numpy(), ref.numpy())
    # torch 2.15 registers no aten.tanhshrink / aten.softsign dispatcher op —
    # F.* decomposes to primitives at trace time. Keep the table entries for
    # torch versions that do dispatch them, and prove parity at the table.
    F = torch.nn.functional
    for name, ref in (("tanhshrink", F.tanhshrink(x)),
                      ("softsign", F.softsign(x)),
                      ("hardswish_", F.hardswish(x)),
                      ("hardsigmoid_", F.hardsigmoid(x))):
        lowering = mlx_vulkan.ATEN_TABLE[name]
        for dtype, tol in ((torch.float32, 1e-5), (torch.bfloat16, 2e-2)):
            m = mx.array(x.numpy())
            if dtype == torch.bfloat16:
                m = m.astype(mx.bfloat16)
            got = torch.from_numpy(np.array(lowering(m).astype(mx.float32)))
            assert torch.allclose(got, ref.float(), atol=tol, rtol=tol), \
                (name, dtype, (got - ref.float()).abs().max())
    print("test_piecewise_activations PASS")


def test_bitwise_and_():
    # PT-X: aten.bitwise_and_.Tensor (PAR-41 census rank 45) — the last
    # unclaimed in-place _ op, built on PT-W's mul_ propagation (#861).
    # Covers the Tensor + bool/logical paths, write-back so downstream
    # reads of the mutated arg see the update, and stats['mlx'] proof.
    xi = torch.tensor([[0b1100, 0b1010], [0b1111, 0b0000]], dtype=torch.int32)
    yi = torch.tensor([[0b1010, 0b1100], [0b1111, 0b1111]], dtype=torch.int32)
    xb = torch.tensor([[True, False], [True, True]])
    yb = torch.tensor([[True, True], [False, True]])
    for ins in ((xi.clone(), yi), (xb.clone(), yb), (xi.clone(), torch.tensor(0b1100, dtype=torch.int32))):
        g = torch.fx.Graph()
        px, py = g.placeholder("x"), g.placeholder("y")
        args = (px, py) if torch.is_tensor(ins[1]) else (px, ins[1])
        n = g.call_function(torch.ops.aten.bitwise_and_.Tensor, args)
        # downstream read of the ORIGINAL placeholder must see the mutation:
        # x | (x&y) = x if stale, (x&y) | (x&y) = x&y if write-back landed
        n2 = g.call_function(torch.ops.aten.bitwise_or.Tensor, (px, n))
        g.output(n2)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        targs = [a for a in ins if torch.is_tensor(a)]
        out = run(*[mx.array(t.numpy()) for t in targs])
        ref = ins[0].clone()
        torch.ops.aten.bitwise_and_.Tensor(ref, ins[1])
        exp = torch.ops.aten.bitwise_or.Tensor(ref, ref)
        got = torch.as_tensor(_np(out))
        assert got.shape == exp.shape and torch.equal(got, exp), (got, exp)
        assert "bitwise_and_" in stats["mlx"], stats
        assert "bitwise_and_" not in stats["cpu"], stats

    # In-place contract: the broadcast result keeps the destination's shape
    # and dtype kind (int64->int8 narrows back; int64->bool and shape growth
    # refuse the same way torch does, verified 2026-11-24).
    di8 = torch.tensor([[127, 6]], dtype=torch.int8)
    ri64 = torch.tensor([[255, 3]], dtype=torch.int64)
    g = torch.fx.Graph()
    px, py = g.placeholder("x"), g.placeholder("y")
    n = g.call_function(torch.ops.aten.bitwise_and_.Tensor, (px, py))
    n2 = g.call_function(torch.ops.aten.bitwise_or.Tensor, (px, n))
    g.output(n2)
    gm = torch.fx.GraphModule(torch.nn.Module(), g)
    run, stats = mlx_vulkan.make_executor(gm)
    out = run(mx.array(di8.numpy()), mx.array(ri64.numpy()))
    ref = di8.clone()
    torch.ops.aten.bitwise_and_.Tensor(ref, ri64)
    exp = torch.ops.aten.bitwise_or.Tensor(ref, ref)
    got = torch.as_tensor(_np(out))
    assert got.dtype == torch.int8 and torch.equal(got, exp), (got, exp)
    assert "bitwise_and_" in stats["mlx"] and "bitwise_and_" not in stats["cpu"], stats

    for xt, yt in (
        (torch.tensor([[True, False]]), torch.tensor([[1, 0]], dtype=torch.int64)),
        (torch.tensor([[1, 2]], dtype=torch.int32), torch.tensor([[3, 4], [5, 6]], dtype=torch.int32)),
    ):
        try:
            torch.ops.aten.bitwise_and_.Tensor(xt.clone(), yt)
        except RuntimeError:
            pass
        else:
            raise AssertionError("torch itself accepts this case; not a refusal test")
        g = torch.fx.Graph()
        px, py = g.placeholder("x"), g.placeholder("y")
        n = g.call_function(torch.ops.aten.bitwise_and_.Tensor, (px, py))
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        try:
            run(mx.array(xt.numpy()), mx.array(yt.numpy()))
        except RuntimeError:
            pass
        else:
            raise AssertionError(
                f"in-place refusal expected: {xt.dtype}{tuple(xt.shape)} & {yt.dtype}{tuple(yt.shape)}")
    print("test_bitwise_and_ PASS")


def test_arc_trig():
    # PT-AH: the circular arc-trig set, the highest-ranked unclaimed aten
    # family in w7R's PAR-41 fallback census: acos rank 53, asin 77,
    # atan 79, atan2 78 (hyperbolic sibling trio owned by wB1). Prove the
    # eager executor lowers each aten op (stats["mlx"]) and matches torch
    # CPU at fp32 and bf16; atan2 additionally covers broadcasting.
    u = torch.tensor([[0.5, -0.75], [0.125, 0.999]])
    w = torch.tensor([[0.2, -0.3], [-0.6, 0.45]])
    ub, wb = u.bfloat16(), w.bfloat16()
    cases = [
        (torch.ops.aten.acos.default, (u,), torch.acos(u), "acos"),
        (torch.ops.aten.acos.default, (ub,), torch.acos(ub), "acos"),
        (torch.ops.aten.asin.default, (u,), torch.asin(u), "asin"),
        (torch.ops.aten.asin.default, (ub,), torch.asin(ub), "asin"),
        (torch.ops.aten.atan.default, (u,), torch.atan(u), "atan"),
        (torch.ops.aten.atan.default, (ub,), torch.atan(ub), "atan"),
        (torch.ops.aten.atan2.default, (u, w), torch.atan2(u, w), "atan2"),
        (torch.ops.aten.atan2.default, (ub, wb), torch.atan2(ub, wb), "atan2"),
        (torch.ops.aten.atan2.default, (u, w[0]), torch.atan2(u, w[0]), "atan2"),
    ]
    for target, ins, ref, name in cases:
        g = torch.fx.Graph()
        phs = [g.placeholder(f"p{i}") for i in range(len(ins))]
        n = g.call_function(target, tuple(phs), {})
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(*ins)
        assert stats["cpu"] == [], (stats, name)
        assert any(name in s for s in stats["mlx"]), (stats, name)
        assert np.allclose(out.float().numpy(), ref.float().numpy(),
                           atol=2e-2), (name, out.float().numpy())
        assert out.dtype == ref.dtype or (
            ref.dtype == torch.bfloat16 and out.dtype == torch.float32), \
            (name, out.dtype, ref.dtype)
    # domain guard: acos/asin inputs outside [-1, 1] must produce NaN like
    # torch, not a wrong number or an exception
    oob = torch.tensor([1.5, -1.5])
    for target in (torch.ops.aten.acos.default, torch.ops.aten.asin.default):
        g = torch.fx.Graph()
        p = g.placeholder("p0")
        n = g.call_function(target, (p,), {})
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(oob)
        assert stats["cpu"] == [], stats
        assert bool(torch.isnan(out).all()) == bool(
            torch.isnan(target(oob)).all()), target
    # IEEE signed-zero quadrants: atan2(+0, -0) = +pi, atan2(-0, -0) = -pi.
    # Pin values and sign bits for all four (+/-0, +/-0) pairs, plus the
    # non-zero-y rows of the x = -0 column the fix must not regress.
    for yv, xv in ((0.0, 0.0), (0.0, -0.0), (-0.0, 0.0), (-0.0, -0.0),
                   (1.0, -0.0), (-1.0, -0.0),
                   (float("inf"), -0.0), (float("-inf"), -0.0),
                   (float("nan"), -0.0)):
        yt = torch.tensor([yv])
        xt = torch.tensor([xv])
        g = torch.fx.Graph()
        py, px = g.placeholder("y"), g.placeholder("x")
        n = g.call_function(torch.ops.aten.atan2.default, (py, px), {})
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(yt, xt)
        ref = torch.atan2(yt, xt)
        assert stats["cpu"] == [], stats
        if math.isnan(ref.item()):
            assert math.isnan(out.item()), (yv, xv, out.item())
            continue
        assert out.item() == ref.item(), (yv, xv, out.item(), ref.item())
        assert math.copysign(1.0, out.item()) == math.copysign(1.0, ref.item()), \
            (yv, xv, out.item(), ref.item())
    # the correction must not widen the result: FP16 inputs keep FP16 and
    # torch's rounded fp16 pi, BF16 inputs keep BF16 through the helper.
    for dt, yv, xv in ((torch.float16, 0.0, -0.0), (torch.float16, -0.0, -0.0)):
        yt = torch.tensor([yv], dtype=dt)
        xt = torch.tensor([xv], dtype=dt)
        g = torch.fx.Graph()
        py, px = g.placeholder("y"), g.placeholder("x")
        n = g.call_function(torch.ops.aten.atan2.default, (py, px), {})
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(yt, xt)
        ref = torch.atan2(yt, xt)
        assert stats["cpu"] == [], stats
        assert out.dtype == ref.dtype == dt, (out.dtype, ref.dtype)
        assert out.item() == ref.item(), (dt, yv, xv, out.item(), ref.item())
    b16 = mlx_vulkan._atan2(mx.array([-0.0], dtype=mx.bfloat16),
                            mx.array([-0.0], dtype=mx.bfloat16))
    assert b16.dtype == mx.bfloat16, b16.dtype
    assert float(b16[0]) == torch.atan2(
        torch.tensor(-0.0, dtype=torch.bfloat16),
        torch.tensor(-0.0, dtype=torch.bfloat16)).item(), float(b16[0])
    print("test_arc_trig PASS")


def test_addcmul_addcdiv():
    # PT-U10: aten.addcmul/addcdiv (input + value*t1*t2, input + value*t1/t2)
    # — the last unclaimed receipt-zero composite row. Prove the eager
    # executor lowers both (stats["mlx"]) and matches torch CPU at fp32
    # and bf16, with broadcasting and a non-default value.
    rng = np.random.RandomState(7)
    a = torch.tensor(rng.randn(2, 3).astype(np.float32))
    t1 = torch.tensor(rng.randn(2, 3).astype(np.float32))
    t2 = torch.tensor(rng.randn(2, 3).astype(np.float32) + 1.5)
    rb = torch.tensor(rng.randn(1, 3).astype(np.float32))

    def fx_run(target, ins, kw):
        ref = target(*ins, **kw)
        g = torch.fx.Graph()
        phs = [g.placeholder(f"p{i}") for i in range(len(ins))]
        n = g.call_function(target, tuple(phs), kw)
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(*ins)
        assert stats["cpu"] == [], (stats, str(target))
        name = str(target).split("aten.")[1].split(".")[0]
        assert any(name in s for s in stats["mlx"]), (stats, name)
        assert torch.as_tensor(out).shape == ref.shape, \
            (str(target), torch.as_tensor(out).shape, ref.shape)
        # the executor's bf16 output path widens to fp32 (no bf16 numpy
        # dtype); pin dtype parity everywhere it can be expressed
        if ref.dtype != torch.bfloat16:
            assert str(out.dtype).split(".")[-1] == \
                str(ref.dtype).split(".")[-1], \
                (str(target), kw, str(out.dtype), str(ref.dtype))
        assert np.allclose(torch.as_tensor(out).float().numpy(),
                           ref.float().numpy(), atol=2e-2), \
            (str(target), kw, torch.as_tensor(out).float().numpy(),
             ref.float().numpy())

    def fx_expect_raise(target, ins, kw):
        g = torch.fx.Graph()
        phs = [g.placeholder(f"p{i}") for i in range(len(ins))]
        n = g.call_function(target, tuple(phs), kw)
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        try:
            run(*ins)
        except RuntimeError:
            return
        raise AssertionError("no raise", str(target), kw)

    def fx_defer(target, ins, kw):
        # 0-dim mixed-dtype promotion is weak in torch; the lowering defers
        # to the CPU fallback, whose output must still match torch
        ref = target(*ins, **kw)
        g = torch.fx.Graph()
        phs = [g.placeholder(f"p{i}") for i in range(len(ins))]
        n = g.call_function(target, tuple(phs), kw)
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(*ins)
        name = str(target).split("aten.")[1].split(".")[0]
        assert any(name in s for s in stats["cpu"]), (stats, name)
        assert torch.as_tensor(out).dtype == ref.dtype, \
            (str(target), torch.as_tensor(out).dtype, ref.dtype)
        assert np.allclose(torch.as_tensor(out).float().numpy(),
                           ref.float().numpy(), atol=2e-2), \
            (str(target), kw, torch.as_tensor(out).float().numpy(),
             ref.float().numpy())

    ia = torch.tensor([1, -2, 3], dtype=torch.int64)
    it1 = torch.tensor([4, 5, -6], dtype=torch.int64)
    it2 = torch.tensor([2, -1, 3], dtype=torch.int64)
    b3 = torch.tensor([True, True, True])
    h0 = torch.zeros(1, dtype=torch.float16)
    h6 = torch.full((1,), 60000.0, dtype=torch.float16)
    hq = torch.full((1,), 0.25, dtype=torch.float16)

    cases = [
        (torch.ops.aten.addcmul.default, (a, t1, t2), {}),
        (torch.ops.aten.addcmul.default, (a, t1, t2), {"value": 2.5}),
        (torch.ops.aten.addcmul.default, (a, t1, rb), {}),
        (torch.ops.aten.addcmul.default,
         (a.bfloat16(), t1.bfloat16(), t2.bfloat16()), {}),
        (torch.ops.aten.addcdiv.default, (a, t1, t2), {}),
        (torch.ops.aten.addcdiv.default, (a, t1, t2), {"value": -0.5}),
        (torch.ops.aten.addcdiv.default, (a, t1, rb), {}),
        (torch.ops.aten.addcdiv.default,
         (a.bfloat16(), t1.bfloat16(), t2.bfloat16()), {}),
        # int value is legal (promotes like a wrapped scalar)
        (torch.ops.aten.addcmul.default, (a, t1, t2), {"value": 1}),
        # integral tensors: result stays integral; a fractional value
        # truncates to the compute dtype (wrapped-scalar rule)
        (torch.ops.aten.addcmul.default, (ia, it1, it2), {"value": 2}),
        (torch.ops.aten.addcmul.default, (ia, it1, it2), {"value": 2.5}),
        (torch.ops.aten.addcmul.default, (ia, it1, it2), {"value": -2.5}),
        # mixed integral/floating promotes to float — legal
        (torch.ops.aten.addcmul.default, (ia, t1[0], it2), {"value": 0.5}),
        (torch.ops.aten.addcdiv.default, (ia, t1[0], it2), {}),
        # fp32 opmath: value*t1 overflows fp16 but the torch result is
        # finite (2*(60000*0.25)=30000, 2*(60000/60000)=2)
        (torch.ops.aten.addcmul.default, (h0, h6, hq), {"value": 2}),
        (torch.ops.aten.addcdiv.default, (h0, h6, h6), {"value": 2}),
        # bool+int mix promotes to int — legal
        (torch.ops.aten.addcmul.default,
         (b3, torch.tensor([2, 2, 2]), torch.tensor([3, 3, 3])), {}),
        # value applies to t1 first: 0*(t1*t2) with an inf fp32 product
        # would be NaN; (0*t1)*t2 is 0 like torch
        (torch.ops.aten.addcmul.default,
         (a, torch.full((2, 3), 1e20), torch.full((2, 3), 1e20)),
         {"value": 0}),
        (torch.ops.aten.addcdiv.default,
         (a, torch.full((2, 3), 1e20), torch.full((2, 3), 1e-20)),
         {"value": 0}),
        # operands cast to the common dtype before multiply: 2*int8(100)
        # wraps to -112 in int8 but is 400 at int64
        (torch.ops.aten.addcmul.default,
         (torch.zeros(1, dtype=torch.int64),
          torch.full((1,), 100, dtype=torch.int8),
          torch.full((1,), 2, dtype=torch.int64)), {"value": 2}),
        (torch.ops.aten.addcmul.default,
         (torch.zeros(1, dtype=torch.int64),
          torch.full((1,), 100, dtype=torch.int8),
          torch.full((1,), 2, dtype=torch.int8)), {"value": 1}),
    ]
    for target, ins, kw in cases:
        fx_run(target, ins, kw)

    # Torch raises on integral addcdiv (integer division unsupported) —
    # the guard keys on the division operands, not self
    fx_expect_raise(torch.ops.aten.addcdiv.default, (ia, it1, it2), {})
    fx_expect_raise(torch.ops.aten.addcdiv.default, (ia, it1, it2),
                    {"value": 1})
    fx_expect_raise(torch.ops.aten.addcdiv.default, (a[0], it1, it2), {})
    fx_expect_raise(torch.ops.aten.addcdiv.default, (a[0], b3, it2), {})
    # all-bool addcmul has no kernel
    fx_expect_raise(torch.ops.aten.addcmul.default, (b3, b3, b3), {})

    # 0-dim mixed-dtype operands: torch promotes weakly, so the lowering
    # defers to the CPU fallback rather than emulate it
    fx_defer(torch.ops.aten.addcmul.default,
             (h0, torch.tensor(2.0, dtype=torch.float32),
              hq.expand(1)), {"value": 1})
    fx_defer(torch.ops.aten.addcdiv.default,
             (h0, torch.tensor(2.0, dtype=torch.float32),
              hq.expand(1)), {"value": 1})
    fx_defer(torch.ops.aten.addcmul.default,
             (torch.zeros(3, dtype=torch.int8),
              torch.tensor(100, dtype=torch.int64),
              torch.full((3,), 2, dtype=torch.int8)), {"value": 1})
    print("test_addcmul_addcdiv PASS")

def test_blas_accum():
    # PT-AJ: the BLAS accumulate family — aten.addmv, aten.addbmm,
    # aten.addr, aten.vdot (receipt-zero rows in the PAR-41 census).
    # Prove the eager executor lowers all four (stats["mlx"]) and matches
    # torch CPU at fp32 and bf16, including non-default beta/alpha, the
    # aten beta=0 input-drop rule (NaN payload must NOT leak), batch-sum
    # semantics for addbmm, and complex-conjugate vdot.
    rng = np.random.RandomState(11)
    inp_mv = torch.tensor(rng.randn(3).astype(np.float32))
    inp_bmm = torch.tensor(rng.randn(3, 4).astype(np.float32))
    inp_addr = torch.tensor(rng.randn(4, 6).astype(np.float32))
    mat = torch.tensor(rng.randn(3, 5).astype(np.float32))
    vec = torch.tensor(rng.randn(5).astype(np.float32))
    v1 = torch.tensor(rng.randn(4).astype(np.float32))
    v2 = torch.tensor(rng.randn(6).astype(np.float32))
    b1 = torch.tensor(rng.randn(2, 3, 5).astype(np.float32))
    b2 = torch.tensor(rng.randn(2, 5, 4).astype(np.float32))
    nanmv = inp_mv.clone()
    nanmv[1] = float("nan")

    def fx_run(target, ins, kw, atol=2e-2):
        ref = target(*ins, **kw)
        g = torch.fx.Graph()
        phs = [g.placeholder(f"p{i}") for i in range(len(ins))]
        n = g.call_function(target, tuple(phs), kw)
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(*ins)
        assert stats["cpu"] == [], (stats, str(target))
        raw = getattr(target, "__name__", None) or str(target)
        name = raw.split("aten.")[-1].split(".")[0]
        assert any(name in s for s in stats["mlx"]), (stats, name)
        got = torch.as_tensor(out).float().numpy()
        refn = ref.float().numpy() if torch.is_tensor(ref) else np.asarray(ref)
        assert got.shape == refn.shape, (str(target), got.shape, refn.shape)
        assert np.allclose(got, refn, atol=atol), (str(target), kw, got, refn)

    fx_run(torch.ops.aten.addmv.default, (inp_mv, mat, vec), {})
    fx_run(torch.ops.aten.addmv.default, (inp_mv, mat, vec), {"beta": 0.5, "alpha": 2.0})
    fx_run(torch.ops.aten.addmv.default, (nanmv, mat, vec), {"beta": 0})
    fx_run(torch.ops.aten.addbmm.default, (inp_bmm, b1, b2), {})
    fx_run(torch.ops.aten.addbmm.default, (inp_bmm, b1, b2), {"beta": 0.5, "alpha": 2.0})
    fx_run(torch.ops.aten.addr.default, (inp_addr, v1, v2), {})
    fx_run(torch.ops.aten.addr.default, (inp_addr, v1, v2), {"beta": 0.5, "alpha": 3.0})
    fx_run(torch.ops.aten.addr.default, (inp_addr, v1, v2), {"beta": 0})
    # PT-AK: a 0-dim input broadcasts against the outer product.
    scalar_inp = torch.tensor(2.0)
    fx_run(torch.ops.aten.addr.default, (scalar_inp, v1, v2), {})
    fx_run(torch.ops.aten.addr.default, (scalar_inp, v1, v2), {"beta": 0.5, "alpha": 2.0})
    fx_run(torch.ops.aten.vdot.default, (vec, vec), {})
    # vdot conjugates the first argument for complex inputs
    ca = torch.tensor(rng.randn(4) + 1j * rng.randn(4)).cfloat()
    cb = torch.tensor(rng.randn(4) + 1j * rng.randn(4)).cfloat()
    fx_run(torch.ops.aten.vdot.default, (ca, cb), {}, atol=2e-3)
    # bf16 dtype fidelity for this family (aten requires one dtype here):
    xb = mat.bfloat16()
    vb = vec.bfloat16()
    ib = inp_mv.bfloat16()
    fx_run(torch.ops.aten.addmv.default, (ib, xb, vb), {})
    # torch.* functional entrypoints take the same lowering
    fx_run(torch.addmv, (inp_mv, mat, vec), {})
    fx_run(torch.addr, (inp_addr, v1, v2), {})
    print("test_blas_accum PASS")

def test_group_norm():
    # PT-AL: aten.native_group_norm (receipt-zero PAR-41 row; the
    # diffusion/vision family after PT-AJ's BLAS accumulate set).
    # aten signature: (input(N,C,HxW), weight?(C), bias?(C), N, C, HxW,
    # group, eps) -> (out, mean(N,group), rstd(N,group)). Prove the eager
    # executor lowers it (stats["mlx"]) and matches torch CPU at fp32 and
    # bf16, with and without the affine weight/bias, and across group
    # counts. mx.group_norm is absent in the pinned tree, so the lowering
    # computes mean/rstd manually and reshapes.
    rng = np.random.RandomState(5)
    N, C, HxW, group = 2, 8, 16, 4
    x = torch.tensor(rng.randn(N, C, HxW).astype(np.float32))
    w = torch.tensor(rng.randn(C).astype(np.float32))
    b = torch.tensor(rng.randn(C).astype(np.float32))
    # the diffusion/vision case: 4-D NCHW input (HxW = H*W); aten
    # returns out shaped like the INPUT, mean/rstd still (N, group)
    x4 = torch.tensor(rng.randn(2, 8, 2, 8).astype(np.float32))

    def fx_run(ins, atol=2e-2):
        ref = torch.ops.aten.native_group_norm.default(*ins)
        g = torch.fx.Graph()
        phs = [g.placeholder(f"p{i}") for i in range(len(ins))]
        out_node = g.call_function(torch.ops.aten.native_group_norm.default,
                                   tuple(phs), {})
        g.output(out_node)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(*ins)
        assert stats["cpu"] == [], (stats, ins[1:])
        assert any("group_norm" in s for s in stats["mlx"]), stats
        assert len(out) == 3 and len(ref) == 3, (len(out), len(ref))
        for got_t, ref_t, name in zip(out, ref,
                                      ("out", "mean", "rstd"), strict=True):
            got = torch.as_tensor(got_t).float().numpy()
            refn = ref_t.float().numpy()
            assert got.shape == refn.shape, (name, got.shape, refn.shape)
            assert np.allclose(got, refn, atol=atol), \
                (name, got, refn)

    fx_run((x, None, None, N, C, HxW, group, 1e-5))
    fx_run((x, w, b, N, C, HxW, group, 1e-5))
    fx_run((x, w, None, N, C, HxW, group, 1e-5))
    fx_run((x, None, b, N, C, HxW, 2, 1e-5))
    # 4-D NCHW: out must come back rank-4 with the affine applied over
    # the channel axis of the real trailing dims
    fx_run((x4, w, b, 2, C, 16, group, 1e-5))
    xb = x.bfloat16()
    fx_run((xb, None, None, N, C, HxW, group, 1e-5))
    print("test_group_norm PASS")

def test_random_family():
    # PT-U12: the aten sampling family (uniform/cauchy/exponential/
    # geometric/log_normal/normal.*) was evaluated for lowering and
    # deliberately deferred: mx.random cannot reproduce torch's
    # generator-state consumption, exclusive-bound semantics, or weak
    # promotion. Every op must land in stats["cpu"], freshness and
    # seed-replay must hold, and torch's param checks must surface.
    def _fx(target, arglist, kw=None):
        ins = [a for a in arglist if isinstance(a, torch.Tensor)]
        g = torch.fx.Graph()
        phs = [g.placeholder(f"p{i}") for i in range(len(ins))]
        it = iter(phs)
        n = g.call_function(
            target, tuple(
                next(it) if isinstance(a, torch.Tensor) else a
                for a in arglist), kw or {})
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(*ins)
        name = str(target).split("aten.")[1].split(".")[0]
        return torch.as_tensor(out), stats, name

    def fx_defer(target, arglist, kw=None):
        out, stats, name = _fx(target, arglist, kw)
        assert name in stats["cpu"], (stats, name)
        return out

    big = torch.zeros(20000)
    # each member of the family defers to torch and draws correctly
    o = fx_defer(torch.ops.aten.uniform.default, [big, 2.0, 5.0])
    assert o.shape == big.shape and o.min() >= 2.0 and o.max() < 5.0
    o = fx_defer(torch.ops.aten.exponential.default, [big],
                 {"lambd": 0.5})
    assert o.min() >= 0 and 1.6 < o.mean() < 2.4
    o = fx_defer(torch.ops.aten.geometric.default, [big], {"p": 0.25})
    assert o.min() >= 1 and 3.6 < o.mean() < 4.4
    o = fx_defer(torch.ops.aten.cauchy.default, [big],
                 {"median": 2.0, "sigma": 0.5})
    assert 1.9 < o.median() < 2.1
    o = fx_defer(torch.ops.aten.log_normal.default, [big],
                 {"mean": 1.0, "std": 0.5})
    lo = torch.log(o)
    assert 0.9 < lo.mean() < 1.1 and 0.4 < lo.std() < 0.6
    mt = torch.full((20000,), 2.0)
    st = torch.full((20000,), 0.5)
    for arglist in ([mt, st], [mt, 0.5], [2.0, st], [2.0, 0.5, (4, 3)]):
        target = (torch.ops.aten.normal.Tensor_Tensor
                  if len(arglist) == 2
                  and all(isinstance(a, torch.Tensor) for a in arglist)
                  else torch.ops.aten.normal.Tensor_float
                  if isinstance(arglist[0], torch.Tensor)
                  else torch.ops.aten.normal.float_Tensor
                  if isinstance(arglist[1], torch.Tensor)
                  else torch.ops.aten.normal.float_float)
        fx_defer(target, arglist)

    # deferred draws stay fresh across calls through the registered
    # backend, and a torch.manual_seed reset replays the same sample
    def reg_uniform():
        g = torch.fx.Graph()
        ph = g.placeholder("x")
        n = g.call_function(torch.ops.aten.uniform.default, (ph,))
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        return mlx_vulkan.mlx_vulkan_backend(gm, [])
    runner = reg_uniform()
    x = torch.zeros(4096)

    def r1():
        o = runner(x)
        return torch.as_tensor(
            o[0] if isinstance(o, (tuple, list)) else o)

    o1, o2 = r1(), r1()
    assert not torch.equal(o1, o2)
    torch.manual_seed(1729)
    s1 = r1()
    torch.manual_seed(1729)
    s2 = r1()
    assert torch.equal(s1, s2)
    # and the deferred op consumed torch's generator: the next torch
    # draw after our call matches eager torch's next draw
    torch.manual_seed(1729)
    defer_then_torch = r1(), torch.zeros(4096).uniform_()
    torch.manual_seed(1729)
    eager_then_torch = torch.zeros(4096).uniform_(), torch.zeros(4096).uniform_()
    assert torch.equal(defer_then_torch[1], eager_then_torch[1])

    # torch's parameter checks surface through the fallback
    def fx_raise(target, arglist, kw=None):
        ins = [a for a in arglist if isinstance(a, torch.Tensor)]
        g = torch.fx.Graph()
        phs = [g.placeholder(f"p{i}") for i in range(len(ins))]
        it = iter(phs)
        n = g.call_function(
            target, tuple(
                next(it) if isinstance(a, torch.Tensor) else a
                for a in arglist), kw or {})
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, _stats = mlx_vulkan.make_executor(gm)
        try:
            run(*ins)
        except RuntimeError:
            return
        raise AssertionError(f"{target} accepted invalid params")

    fx_raise(torch.ops.aten.uniform.default, [big, 5.0, 2.0])
    fx_raise(torch.ops.aten.exponential.default, [big], {"lambd": 0.0})
    fx_raise(torch.ops.aten.exponential.default, [big], {"lambd": -0.5})
    fx_raise(torch.ops.aten.geometric.default, [big], {"p": 0.0})
    fx_raise(torch.ops.aten.geometric.default, [big], {"p": 1.0})
    fx_raise(torch.ops.aten.geometric.default, [big], {"p": 1.5})
    fx_raise(torch.ops.aten.cauchy.default, [big], {"sigma": 0.0})
    fx_raise(torch.ops.aten.log_normal.default, [big], {"std": 0.0})
    fx_raise(torch.ops.aten.log_normal.default, [big], {"std": -1.0})
    fx_raise(torch.ops.aten.normal.Tensor_float, [big, -0.5])
    st_bad = torch.full((20000,), 0.5)
    st_bad[0] = -1.0
    fx_raise(torch.ops.aten.normal.Tensor_Tensor, [big, st_bad])
    fx_raise(torch.ops.aten.uniform.default,
             [torch.zeros(4, dtype=torch.int32)])
    print("test_random_family PASS")



def test_sum_aot_dim_input():
    # PT-B: AOT graphs functionalize the dim list into a tensor graph input.
    # The lowering must accept a tensor of dims, not only python lists.
    import numpy as np
    x32 = torch.tensor([[1.5, -2.0, 0.25], [3.0, -1.0, 2.0]])
    g = torch.fx.Graph()
    ph = g.placeholder("p0")
    dp = g.placeholder("p1")
    n = g.call_function(torch.ops.aten.sum.dim_IntList, (ph,), {"dim": dp, "keepdim": True})
    g.output(n)
    gm = torch.fx.GraphModule(torch.nn.Module(), g)
    run, stats = mlx_vulkan.make_executor(gm)
    dim = torch.tensor([1])
    out = run(x32, dim)
    ref = torch.sum(x32, dim=[1], keepdim=True)
    assert stats["cpu"] == [], (stats, "aten.sum.dim_IntList fell back")
    assert np.allclose(out.float().numpy(), ref.numpy(), atol=2e-2), (out, ref)
    print("test_sum_aot_dim_input PASS")


def test_bmm_matmul():
    # PT-AE: aten.bmm.default and aten.matmul.default are the batched-GEMM
    # census rows (PAR-41: matmul/bmm carry the MLP/BERT weight). Prove the
    # eager executor lowers both overloads into stats["mlx"] and matches
    # eager at fp32 and bf16, including the 2D x 3D broadcast.
    import numpy as np
    a3 = torch.randn(2, 2, 3)
    b3 = torch.randn(2, 3, 4)
    a2 = torch.randn(3, 4)
    ab2 = torch.randn(2, 3)
    a3b, b3b = a3.bfloat16(), b3.bfloat16()
    cases = [
        (torch.ops.aten.bmm.default, (a3, b3), torch.bmm(a3, b3)),
        (torch.ops.aten.bmm.default, (a3b, b3b), torch.bmm(a3b, b3b)),
        (torch.ops.aten.matmul.default, (a3, b3), torch.matmul(a3, b3)),
        (torch.ops.aten.matmul.default, (a3b, b3b), torch.matmul(a3b, b3b)),
        (torch.ops.aten.matmul.default, (ab2, b3), torch.matmul(ab2, b3)),  # 2D x 3D broadcast
        (torch.ops.aten.matmul.default, (a3, a2), torch.matmul(a3, a2)),   # 3D x 2D broadcast
    ]
    for target, ins, ref in cases:
        g = torch.fx.Graph()
        phs = [g.placeholder(f"p{i}") for i in range(len(ins))]
        n = g.call_function(target, tuple(phs), {})
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(*ins)
        assert stats["cpu"] == [], (stats, str(target))
        assert any(k in s for s in stats["mlx"] for k in ("matmul", "bmm")), (stats, str(target))
        got = out.float().numpy()
        assert np.allclose(got, ref.float().numpy(), atol=3e-2), (str(target), got, ref.float().numpy())
        if out.dtype != ref.dtype:
            # KNOWN GAP (d-PT-AE follow-up): bf16 GEMM answers fp32; values match
            # exactly and the mx lowering is bf16 - the executor output path
            # upcasts. Tracked; do not hide it silently.
            print(f"WARN {target}: out {out.dtype} != torch {ref.dtype} (values match)")
        else:
            print(f"dtype ok {target}")
    print("test_bmm_matmul PASS")
def test_sub_div():
    _provenance()
    # PT-U8: aten.sub.default/div.default/true_divide.Scalar (+ mul.default,
    # PAR-41 rank 11, 17,208 receipts) had specs yet missed the table on the
    # census's sampled forms — three separate binding defects fixed here:
    # scalar-only args never tripped the has_mx gate, an alpha kwarg (or
    # positional alpha, which the old *k spec silently dropped) broke the
    # lambdas, and the "true_divide" opname had no ATEN_TABLE entry.
    x32 = torch.tensor([[3.0, -1.5], [0.5, 4.0]])
    y32 = torch.tensor([[1.0, 2.5], [-2.0, 0.25]])
    i64 = torch.tensor([[2, -3], [4, 1]], dtype=torch.int64)

    def fx_fn(target, args, ins, kwargs=None):
        g = torch.fx.Graph()
        phs = [g.placeholder(f"p{i}") for i in range(len(ins))]
        it = iter(phs)
        a = tuple(next(it) if torch.is_tensor(v) else v for v in args)
        n = g.call_function(target, a, kwargs or {})
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        return run(*ins), stats

    def check(name, target, args, ins, ref, kwargs=None):
        out, stats = fx_fn(target, args, ins, kwargs)
        assert stats["cpu"] == [], (name, stats)
        assert name in stats["mlx"], (name, stats)
        out = torch.as_tensor(out).float()
        ref = torch.as_tensor(ref).float()
        assert np.allclose(_np(out), ref.numpy(), atol=2e-2), \
            (name, _np(out), ref)

    # tensor forms incl. alpha both ways (positional alpha was silently
    # dropped by the old (a, b, *k) spec; kwarg alpha TypeError'd it)
    check("sub", torch.ops.aten.sub.Tensor, (x32, y32), [x32, y32],
          torch.sub(x32, y32))
    check("sub", torch.ops.aten.sub.Tensor, (x32, y32, 2), [x32, y32],
          torch.sub(x32, y32, alpha=2))
    check("sub", torch.ops.aten.sub.Tensor, (x32, y32), [x32, y32],
          torch.sub(x32, y32, alpha=2), kwargs={"alpha": 2})
    check("sub", torch.ops.aten.sub.Scalar, (x32, 1.5), [x32],
          torch.sub(x32, 1.5))
    # alpha*other computes in the PROMOTED dtype: f16 40000 * 2 must yield
    # f32 80000, not an f16 intermediate that overflows to inf (codex P2).
    z32 = torch.zeros(2, dtype=torch.float32)
    big16 = torch.full((2,), 40000.0, dtype=torch.float16)
    check("add", torch.ops.aten.add.Tensor, (z32, big16, 2), [z32, big16],
          torch.add(z32, big16, alpha=2))
    check("add", torch.ops.aten.add.Tensor, (x32, y32), [x32, y32],
          torch.add(x32, y32, alpha=2), kwargs={"alpha": 2})
    check("add", torch.ops.aten.add.Scalar, (x32, 0.5), [x32],
          torch.add(x32, 0.5))
    # int tensor + int alpha lowers (integral alpha is legal)
    check("sub", torch.ops.aten.sub.Tensor, (i64, i64, 2), [i64, i64],
          torch.sub(i64, i64, alpha=2))

    # div family: div.Tensor, div.Scalar, true_divide.{Scalar,Tensor}
    check("div", torch.ops.aten.div.Tensor, (x32, y32), [x32, y32],
          torch.div(x32, y32))
    check("div", torch.ops.aten.div.Scalar, (x32, 2.0), [x32],
          torch.div(x32, 2.0))
    check("true_divide", torch.ops.aten.true_divide.Scalar, (x32, 2.0),
          [x32], torch.div(x32, 2.0))
    check("true_divide", torch.ops.aten.true_divide.Tensor, (x32, y32),
          [x32, y32], torch.div(x32, y32))

    # scalar-only args: no mx input, previously gated to CPU
    check("mul", torch.ops.aten.mul.default, (2, 3), [],
          torch.ops.aten.mul.default(2, 3))
    check("sub", torch.ops.aten.sub.default, (2, 3), [],
          torch.ops.aten.sub.default(2, 3))
    check("div", torch.ops.aten.div.default, (2, 3), [],
          torch.ops.aten.div.default(2, 3))

    # method path: t.sub(x, alpha=2) routes through _run_method -> spec
    g = torch.fx.Graph()
    p1, p2 = g.placeholder("p1"), g.placeholder("p2")
    n = g.call_method("sub", (p1, p2), {"alpha": 2})
    g.output(n)
    gm = torch.fx.GraphModule(torch.nn.Module(), g)
    run, stats = mlx_vulkan.make_executor(gm)
    out = run(x32, y32)
    assert stats["cpu"] == [], stats
    assert np.allclose(_np(out), torch.sub(x32, y32, alpha=2).numpy())

    # parity on torch's rejections: float alpha on integral operands and
    # bool subtraction must raise, matching torch's errors
    for mk in (lambda: torch.sub(i64, i64, alpha=2.5),
               lambda: fx_fn(torch.ops.aten.sub.Tensor, (i64, i64, 2.5),
                             [i64, i64])):
        try:
            mk()
            raise AssertionError("float alpha on integral inputs accepted")
        except RuntimeError:
            pass
    bx = torch.tensor([True, False])
    by = torch.tensor([True, True])
    for mk in (lambda: torch.sub(bx, by),
               lambda: fx_fn(torch.ops.aten.sub.Tensor, (bx, by), [bx, by])):
        try:
            mk()
            raise AssertionError("bool subtraction accepted")
        except RuntimeError:
            pass
    print("test_sub_div PASS")


def test_meshgrid():
    rng = np.random.RandomState(3)
    x = torch.tensor(rng.randn(4).astype(np.float32))
    y = torch.tensor(rng.randn(3).astype(np.float32))
    z = torch.tensor(rng.randn(2).astype(np.float32))
    i = torch.tensor([5, 1, 7, 2], dtype=torch.int64)
    h = torch.tensor(rng.randn(3).astype(np.float16))

    def fx_mesh(target, ins, kw):
        ref = target(*ins, **kw)
        g = torch.fx.Graph()
        phs = [g.placeholder(f"p{j}") for j in range(len(ins))]
        n = g.call_function(target, tuple(phs), kw)
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(*ins)
        assert stats["cpu"] == [], (stats, str(target))
        assert any("meshgrid" in s for s in stats["mlx"]), (stats, str(target))
        outs = list(out) if isinstance(out, (list, tuple)) else [out]
        assert len(outs) == len(ref), (len(outs), len(ref), str(target))
        for o, r in zip(outs, ref):
            o = torch.as_tensor(o)
            assert tuple(o.shape) == tuple(r.shape), \
                (str(target), kw, o.shape, r.shape)
            assert str(o.dtype).split(".")[-1] == str(r.dtype).split(".")[-1], \
                (str(target), kw, str(o.dtype), str(r.dtype))
            assert np.allclose(o.float().numpy(), r.float().numpy(), atol=2e-2), \
                (str(target), kw)

    i2 = torch.tensor([3, 9], dtype=torch.int64)
    h2 = torch.tensor(rng.randn(2).astype(np.float16))
    for ins, kw in (
        ((x,), {}),
        ((x, y), {}),
        ((x, y), {"indexing": "ij"}),
        ((x, y), {"indexing": "xy"}),
        ((x, y, z), {}),
        ((x, y, z), {"indexing": "xy"}),
        ((i, i2), {}),  # same-dtype int pair
        ((h, h2), {}),  # same-dtype fp16 pair
    ):
        fx_mesh(torch.meshgrid, ins, kw)

    # same lowering via the aten overloads (single Tensor[] arg)
    def fx_aten(target, ins, kw):
        ref = target(list(ins), **kw)
        g = torch.fx.Graph()
        phs = [g.placeholder(f"p{j}") for j in range(len(ins))]
        n = g.call_function(target, (list(phs),), kw)
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(*ins)
        assert stats["cpu"] == [], (stats, str(target))
        for o, r in zip(out, ref):
            o = torch.as_tensor(o)
            assert tuple(o.shape) == tuple(r.shape), (o.shape, r.shape)
            assert np.allclose(o.float().numpy(), r.float().numpy(), atol=2e-2)

    fx_aten(torch.ops.aten.meshgrid.default, (x, y), {})
    fx_aten(torch.ops.aten.meshgrid.indexing, (x, y), {"indexing": "xy"})
    fx_aten(torch.ops.aten.meshgrid.indexing, (x, y, z), {"indexing": "ij"})

    # 0-D scalar input is legal aten ("0D or 1D"); treat as length-1 axis
    fx_aten(torch.ops.aten.meshgrid.default, (torch.tensor(2.5), y), {})

    # aten requires same dtype; mx accepts mixed — the lowering defers
    # and the CPU fallback raises torch's own error
    g = torch.fx.Graph()
    p0, p1 = g.placeholder("p0"), g.placeholder("p1")
    n = g.call_function(torch.ops.aten.meshgrid.default, ([p0, p1],), {})
    g.output(n)
    gm = torch.fx.GraphModule(torch.nn.Module(), g)
    run, stats = mlx_vulkan.make_executor(gm)
    try:
        run(i, y)
        raise AssertionError("no raise on mixed dtypes")
    except RuntimeError:
        pass

    # aten also raises on >1-D input where mx silently flattens — same
    # defer-to-raise contract
    m = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    run2, stats2 = mlx_vulkan.make_executor(gm)
    try:
        run2(m, y)
        raise AssertionError("no raise on >1-D input")
    except RuntimeError:
        pass
    print("test_meshgrid PASS")


def test_im2col_col2im():
    # PT-IM-a: aten.im2col / aten.col2im lower via reshape+transpose over the
    # strided window field; fp32 parity vs torch CPU across kernel, stride,
    # dilation and padding, including a pad-start window and overlap summing.
    torch.manual_seed(0)
    x = torch.randn(2, 3, 8, 9)

    def fx_aten(target, args, kw):
        ref = target(*args, **kw)
        g = torch.fx.Graph()
        phs = [g.placeholder(f"p{i}") for i, a in enumerate(args)
               if isinstance(a, torch.Tensor)]
        call_args = tuple(
            phs.pop(0) if isinstance(a, torch.Tensor) else a for a in args)
        n = g.call_function(target, call_args, kw)
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        ins = [a for a in args if isinstance(a, torch.Tensor)]
        out = run(*ins)
        assert stats["cpu"] == [], (stats, str(target))
        assert tuple(out.shape) == tuple(ref.shape), (out.shape, ref.shape)
        got = out.float().numpy() if hasattr(out, "float") else _np(out)
        assert np.allclose(got, ref.float().numpy(), atol=1e-5), (
            str(target), float(abs(got - ref.float().numpy()).max()))

    a = torch.ops.aten
    for ks, dl, pd, st in [((3, 3), (1, 1), (1, 1), (1, 1)),
                           ((2, 3), (1, 1), (0, 0), (2, 2)),
                           ((3, 2), (2, 1), (1, 0), (2, 1)),
                           ((3, 3), (1, 1), (2, 2), (4, 4)),
                           ((1, 1), (1, 1), (3, 3), (1, 1))]:
        fx_aten(a.im2col.default, (x, list(ks), list(dl), list(pd), list(st)), {})
        oh = max((8 + 2 * pd[0] - dl[0] * (ks[0] - 1) - 1) // st[0] + 1, 0)
        ow = max((9 + 2 * pd[1] - dl[1] * (ks[1] - 1) - 1) // st[1] + 1, 0)
        cols = torch.ops.aten.im2col.default(
            x, list(ks), list(dl), list(pd), list(st))
        assert cols.shape[2] == oh * ow
        fx_aten(a.col2im.default,
                (cols, [8, 9], list(ks), list(dl), list(pd), list(st)), {})

    # overlap: stride<kernel sums window contributions (round-trip not identity)
    cols = a.im2col.default(x, [3, 3], [1, 1], [1, 1], [1, 1])
    fx_aten(a.col2im.default, (cols, [8, 9], [3, 3], [1, 1], [1, 1], [1, 1]), {})
    print("test_im2col_col2im PASS")



def test_where_masked_fill():
    # PT-AA: aten.where.self (PAR-41 census rank 25, 900 uses, already
    # lowered) and aten.masked_fill.Tensor/Scalar/_ (registered but no
    # Tensor-variant coverage). Prove lowering + dtype promotion + parity
    # at fp32/fp16/bf16 with a shared bool-mask digest.
    cond = torch.tensor([True, False, True, False])
    x32, y32 = torch.tensor([1.0, -2.0, 3.5, -4.0]), torch.tensor([0.5, 2.0, -1.0, 4.0])
    cases = [
        (torch.ops.aten.where.self, (cond, x32, y32)),
        (torch.ops.aten.where.self, (cond, x32, torch.tensor([1, 2, 3, 4]))),
        (torch.ops.aten.where.self, (cond, x32.half(), y32)),
        (torch.ops.aten.where.self, (cond, x32.bfloat16(), y32)),
        (torch.ops.aten.where.self, (cond, torch.tensor([1, 2, 3, 4]),
                                    torch.tensor([5, 6, 7, 8], dtype=torch.int32))),
        (torch.ops.aten.masked_fill.Scalar, (x32, cond, 9.0)),
        (torch.ops.aten.masked_fill.Tensor, (x32, cond, torch.tensor(9.0))),
        (torch.ops.aten.masked_fill.Scalar, (x32.bfloat16(), cond, 2.5)),
        (torch.ops.aten.masked_fill.Scalar, (x32.half(), cond, 2.5)),
        (torch.ops.aten.masked_fill.Scalar, (torch.randn(2, 3),
                                             torch.tensor([[True], [False]]), 7.0)),
    ]
    for target, ins in cases:
        ref = target(*ins)
        g = torch.fx.Graph()
        targs = [a for a in ins if torch.is_tensor(a)]
        phs = [g.placeholder(f"p{i}") for i in range(len(targs))]
        pit = iter(phs)
        args = tuple(next(pit) if torch.is_tensor(a) else a for a in ins)
        n = g.call_function(target, args, {})
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(*targs)
        assert stats["cpu"] == [], (stats, str(target))
        fam = "where" if "where" in str(target) else "masked_fill"
        assert any(fam in s for s in stats["mlx"]), (stats, str(target))
        got = torch.as_tensor(out)
        # the executor's _torch output widens bf16 -> fp32 (numpy has no
        # bf16 buffer); dtype fidelity lives at the lowering, so the bf16
        # case also checks the spec result dtype directly
        assert got.dtype == ref.dtype or (
            ref.dtype == torch.bfloat16 and got.dtype == torch.float32), \
            (str(target), got.dtype, ref.dtype)
        if ref.dtype == torch.bfloat16:
            low = mlx_vulkan._FUNC_SPECS[fam](*(
                mlx_vulkan._mx(a) if torch.is_tensor(a) else a for a in ins))
            assert low.dtype == mx.bfloat16, low.dtype
        assert torch.equal(got.float(), ref.float()), (str(target), got, ref)

    # d-review: the in-place case used to share one tensor between the torch
    # reference and the executor, so the reference mutated it first and a
    # functional (out-of-place) lowering passed unnoticed. Independent inputs,
    # and the graph returns the INPUT placeholder too: after masked_fill_ the
    # graph's own view of the input must carry the fill, matching torch
    # in-place semantics for any later node.
    ref_in = x32.clone()
    ref = torch.ops.aten.masked_fill_.Scalar(ref_in, cond, 9.0)
    exec_in = x32.clone()
    g = torch.fx.Graph()
    p0 = g.placeholder("p0")
    p1 = g.placeholder("p1")
    p2 = g.placeholder("p2")
    n = g.call_function(torch.ops.aten.masked_fill_.Scalar, (p0, p1, p2), {})
    g.output((p0, n))
    gm = torch.fx.GraphModule(torch.nn.Module(), g)
    run, stats = mlx_vulkan.make_executor(gm)
    seen, out = run(exec_in, cond, torch.tensor(9.0))
    assert stats["cpu"] == [] and any("masked_fill" in s for s in stats["mlx"]), stats
    assert torch.equal(torch.as_tensor(seen).float(), ref.float()), (
        "masked_fill_ did not mutate the graph's input placeholder: "
        f"seen={torch.as_tensor(seen)} ref={ref}"
    )
    assert torch.equal(torch.as_tensor(out).float(), ref.float())
    print("test_where_masked_fill PASS")


def test_write_family_dup_targets():
    # Q-73 write-family audit: duplicated target positions must resolve
    # last-write-wins (aten slot semantics) — never sum or max — unless the
    # op is explicitly accumulate. masked_fill is mask-indexed so positions
    # can't duplicate; every other family member gets a dup leg. Each
    # in-place leg also returns the input placeholder: a write invisible to
    # the graph's own view of the input is a stale-env bug, not a semantics
    # choice.
    t32 = torch.zeros(5)
    legs = [
        # (target, args, inplace) — refs computed by torch below.
        (torch.ops.aten.index_copy_.default,
         (t32, 0, torch.tensor([1, 3, 1, 2]), torch.tensor([10., 20., 30., 40.])), True),
        (torch.ops.aten.index_copy_.default,
         (torch.zeros(3, 4), 1, torch.tensor([0, 2, 0]), torch.ones(3, 3)), True),
        (torch.ops.aten.index_copy.default,
         (t32, 0, torch.tensor([1, 3, 1, 2]), torch.tensor([10., 20., 30., 40.])), False),
        (torch.ops.aten.scatter_.src,
         (torch.zeros(4), 0, torch.tensor([0, 0, 1]), torch.tensor([5., 7., 9.])), True),
        (torch.ops.aten.index_put_.default,
         (torch.zeros(4), [torch.tensor([0, 0])], torch.tensor([5., 7.]), False), True),
        (torch.ops.aten.index_fill_.int_Scalar,
         (torch.zeros(4), 0, torch.tensor([0, 0, 2]), 9.0), True),
        (torch.ops.aten.put_.default,
         (torch.zeros(4), torch.tensor([0, 0, 1]), torch.tensor([5., 7., 9.]), False), True),
        # the one legal exception: put_ asked to accumulate sums the dup
        # positions instead of last-write-wins.
        (torch.ops.aten.put_.default,
         (torch.zeros(4), torch.tensor([0, 0, 1]), torch.tensor([5., 7., 9.]), True), True),
    ]
    for target, ins, inplace in legs:
        ref_in = [a.clone() if torch.is_tensor(a) else a for a in ins]
        ref = target(*ref_in)
        g = torch.fx.Graph()

        def _flat(a):
            if torch.is_tensor(a):
                yield a
            elif isinstance(a, (list, tuple)):
                for x in a:
                    yield from _flat(x)
        targs = [t for a in ins for t in _flat(a)]
        phs = [g.placeholder(f"p{i}") for i in range(len(targs))]
        pit = iter(phs)

        def _lift(a):
            if torch.is_tensor(a):
                return next(pit)
            if isinstance(a, (list, tuple)):
                return type(a)(_lift(x) for x in a)
            return a
        n = g.call_function(target, tuple(_lift(a) for a in ins), {})
        g.output((phs[0], n) if inplace else n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(*[a.clone() for a in targs])
        if inplace:
            seen, got = out
            # the placeholder must carry the mutation too: the deferred path
            # used to leave env[args[0]] at the pre-mutation array, so a graph
            # reading the input after the write saw stale data.
            assert torch.equal(torch.as_tensor(seen).float(), ref.float()), (
                str(target), "placeholder not mutated", torch.as_tensor(seen), ref)
        else:
            got = out
        assert torch.equal(torch.as_tensor(got).float(), ref.float()), (
            str(target), torch.as_tensor(got), ref)

    # compiled executor: index_copy_ has a dedicated lowering
    # (mx.put_along_axis -> the two-phase scatter kernel whose phase 0
    # atomicMax makes the highest update index the deterministic winner),
    # so the same dup leg must hold on the compiled path, not just eager.
    g = torch.fx.Graph()
    p0 = g.placeholder("p0")
    p1 = g.placeholder("p1")
    p2 = g.placeholder("p2")
    n = g.call_function(torch.ops.aten.index_copy_.default, (p0, 0, p1, p2), {})
    g.output((p0, n))
    gm = torch.fx.GraphModule(torch.nn.Module(), g)
    run = mlx_vulkan.make_compiled_executor(gm, dt=mx.float32)
    ref = torch.zeros(5).index_copy_(0, torch.tensor([1, 3, 1, 2]),
                                     torch.tensor([10., 20., 30., 40.]))
    seen, got = run(torch.zeros(5), torch.tensor([1, 3, 1, 2]),
                    torch.tensor([10., 20., 30., 40.]))
    assert np.allclose(_np(seen), ref.numpy()), (_np(seen), ref)
    assert np.allclose(_np(got), ref.numpy()), (_np(got), ref)

    # as_strided_scatter with overlapping storage (stride 0 writes every
    # element to one position): aten refuses, so the lowering defers
    # rather than silently summing the duplicate positions.
    t = torch.zeros(6)
    src = torch.arange(4, dtype=torch.float32) + 1
    try:
        mlx_vulkan.ATEN_TABLE["as_strided_scatter"](
            mlx_vulkan._mx(t), mlx_vulkan._mx(src), (4,), (0,), 1)
        raise AssertionError("as_strided_scatter should refuse dup positions")
    except NotImplementedError:
        pass
    # unique positions still lower and match torch exactly
    src2 = torch.tensor([10.0, 20.0])
    got = mlx_vulkan.ATEN_TABLE["as_strided_scatter"](
        mlx_vulkan._mx(t), mlx_vulkan._mx(src2), (2,), (3,), 1)
    ref = torch.ops.aten.as_strided_scatter.default(t, src2, (2,), (3,), 1)
    assert torch.equal(torch.as_tensor(_np(got)), ref), (got, ref)
    print("test_write_family_dup_targets PASS")


def test_mv_addmv():
    # PT-U9: aten.mv.default and aten.addmv.default are the matvec census
    # rows. #825's glue block added the _FUNC_SPECS entries; this pins that
    # both reach stats["mlx"] (not the torch fallback) and match eager,
    # including addmv's beta/alpha kwargs and the degenerate beta=0 arm.
    import numpy as np
    m32 = torch.randn(4, 3)
    v32 = torch.randn(3)
    b32 = torch.randn(4)
    cases = [
        (torch.ops.aten.mv.default, (m32, v32), {}, "mv"),
        (torch.ops.aten.mv.default, (m32.bfloat16(), v32.bfloat16()), {}, "mv"),
        (torch.ops.aten.mv.default, (m32.half(), v32.half()), {}, "mv"),
        (torch.ops.aten.addmv.default, (b32, m32, v32), {}, "addmv"),
        (torch.ops.aten.addmv.default, (b32, m32, v32), {"beta": 0.5, "alpha": 2.0}, "addmv"),
        (torch.ops.aten.addmv.default, (b32, m32, v32), {"beta": 0, "alpha": 1}, "addmv"),
        (torch.ops.aten.addmv.default, (b32.bfloat16(), m32.bfloat16(), v32.bfloat16()), {}, "addmv"),
    ]
    for target, ins, kwargs, fam in cases:
        ref = target(*ins, **kwargs)
        g = torch.fx.Graph()
        phs = [g.placeholder(f"p{i}") for i in range(len(ins))]
        n = g.call_function(target, tuple(phs), dict(kwargs))
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(*ins)
        assert stats["cpu"] == [], (stats, str(target), kwargs)
        # "mv" is a substring of "addmv": match the spec name exactly.
        assert fam in stats["mlx"], (stats, str(target), kwargs)
        got = torch.as_tensor(out)
        assert got.dtype == ref.dtype or (
            ref.dtype == torch.bfloat16 and got.dtype == torch.float32), (
            str(target), got.dtype, ref.dtype)
        if ref.dtype == torch.bfloat16:
            # Same dtype-fidelity contract as test_mul: _torch widens bf16
            # to fp32 at the executor boundary (numpy has no bf16 buffer);
            # the lowering itself must still produce bf16.
            low = mlx_vulkan._FUNC_SPECS[fam](*(
                mlx_vulkan._mx(a) if torch.is_tensor(a) else a for a in ins),
                **kwargs)
            assert low.dtype == mx.bfloat16, low.dtype
        assert np.allclose(got.float().numpy(), ref.float().numpy(), atol=3e-2), (
            str(target), kwargs, got, ref)
    print("test_mv_addmv PASS")


def test_softplus_mish():
    # PT-AL-c: softplus (T5, GDN gate) + mish (EfficientNet).
    # aten.softplus(x, beta=1, threshold=20) is log1p(exp(beta*x))/beta,
    # reverting to the linear x only when beta*x > threshold — strictly
    # greater, so the equality point stays on the log branch. The inputs
    # straddle that edge at the defaults (x crosses 20) and at
    # beta=2,threshold=10 (the edge moves to x=5). bf16 pins the aten
    # opmath contract: fp32 math rounded to bf16, not bf16 intermediates.
    x32 = torch.tensor([[-4.0, -1.0, 0.0], [0.001, 1.0, 5.0]])
    e32 = torch.tensor([[19.5, 20.0], [20.5, 21.0]])      # default edge: beta*x == 20
    e32b = torch.tensor([[4.5, 5.0], [5.5, 6.0]])         # beta=2 edge: beta*x == 10
    m32 = torch.tensor([[-5.0, -1.0], [0.0, 3.0]])
    xb, eb, mb = x32.bfloat16(), e32.bfloat16(), m32.bfloat16()
    cases = [
        (torch.ops.aten.softplus.default, (x32,), {},
         torch.ops.aten.softplus.default(x32, 1, 20), "softplus"),
        (torch.ops.aten.softplus.default, (e32,), {},
         torch.ops.aten.softplus.default(e32, 1, 20), "softplus"),
        (torch.ops.aten.softplus.default, (e32b,), {"beta": 2, "threshold": 10},
         torch.ops.aten.softplus.default(e32b, 2, 10), "softplus"),
        (torch.ops.aten.softplus.default, (xb,), {},
         torch.ops.aten.softplus.default(xb, 1, 20), "softplus"),
        (torch.ops.aten.softplus.default, (eb,), {},
         torch.ops.aten.softplus.default(eb, 1, 20), "softplus"),
        (torch.nn.functional.softplus, (x32,), {}, torch.nn.functional.softplus(x32), "softplus"),
        (torch.nn.functional.softplus, (x32,), {"beta": 0.5, "threshold": 40},
         torch.nn.functional.softplus(x32, beta=0.5, threshold=40), "softplus"),
        (torch.ops.aten.mish.default, (m32,), {},
         torch.ops.aten.mish.default(m32), "mish"),
        (torch.ops.aten.mish.default, (mb,), {},
         torch.ops.aten.mish.default(mb), "mish"),
        (torch.nn.functional.mish, (m32,), {}, torch.nn.functional.mish(m32), "mish"),
    ]
    for target, ins, kw, ref, name in cases:
        g = torch.fx.Graph()
        phs = [g.placeholder(f"p{i}") for i in range(len(ins))]
        n = g.call_function(target, tuple(phs), kw)
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(*ins)
        assert stats["cpu"] == [], (stats, str(target), kw)
        assert any(name in s for s in stats["mlx"]), (stats, str(target))
        got = out.float().numpy()
        assert np.allclose(got, ref.float().numpy(), atol=2e-2), \
            (str(target), kw, got, ref.float().numpy())
        assert out.dtype == ref.dtype or (
            ref.dtype == torch.bfloat16 and out.dtype == torch.float32), \
            (str(target), kw, out.dtype, ref.dtype)
        if ref.dtype == torch.bfloat16:
            # Same dtype-fidelity contract as test_mul: _torch widens bf16
            # to fp32 at the executor boundary (numpy has no bf16 buffer);
            # the lowering itself must still produce bf16.
            low = mlx_vulkan._FUNC_SPECS[name](mlx_vulkan._mx(ins[0]), **kw)
            assert low.dtype == mx.bfloat16, low.dtype
    print("test_softplus_mish PASS")



def test_elu_selu_celu():
    # PT-AL-a: the elu family (ViT, Conformer, speech models).
    # aten.elu(input, alpha=1, scale=1, input_scale=1):
    #   scale*x for x > 0, else alpha*scale*(exp(input_scale*x) - 1).
    # aten.selu is elu at the published constants (scale
    # 1.0507009873554805, alpha 1.6732632423543772). aten.celu(input,
    # alpha=1) is max(0,x) + min(0, alpha*(exp(x/alpha) - 1)). The inputs
    # straddle zero and run deep negative so the exp branch saturates to
    # -alpha*scale.
    x = torch.tensor([[-8.0, -2.5, -0.3, 0.0], [0.25, 1.5, 6.0, -0.001]])
    for dtype, tol in ((torch.float32, 1e-5), (torch.bfloat16, 2e-2)):
        xd = x.to(dtype)
        cases = [
            (torch.ops.aten.elu.default, (xd,), {},
             torch.ops.aten.elu.default(xd, 1.0, 1.0, 1.0), "elu"),
            (torch.ops.aten.elu.default, (xd,), {"alpha": 2.0},
             torch.ops.aten.elu.default(xd, 2.0, 1.0, 1.0), "elu"),
            (torch.ops.aten.elu.default, (xd, 1.5, 1.2, 0.8), {},
             torch.ops.aten.elu.default(xd, 1.5, 1.2, 0.8), "elu"),
            (torch.ops.aten.selu.default, (xd,), {},
             torch.ops.aten.selu.default(xd), "selu"),
            (torch.ops.aten.celu.default, (xd,), {},
             torch.ops.aten.celu.default(xd, 1.0), "celu"),
            (torch.ops.aten.celu.default, (xd,), {"alpha": 2.5},
             torch.ops.aten.celu.default(xd, 2.5), "celu"),
            (torch.nn.functional.elu, (xd,), {"alpha": 0.5},
             torch.nn.functional.elu(xd, alpha=0.5), "elu"),
            (torch.nn.functional.selu, (xd,), {},
             torch.nn.functional.selu(xd), "selu"),
            (torch.nn.functional.celu, (xd,), {"alpha": 1.5},
             torch.nn.functional.celu(xd, alpha=1.5), "celu"),
        ]
        for target, ins, kw, ref, name in cases:
            g = torch.fx.Graph()
            phs = [g.placeholder(f"p{i}") for i in range(len(ins))]
            n = g.call_function(target, tuple(phs), kw)
            g.output(n)
            gm = torch.fx.GraphModule(torch.nn.Module(), g)
            run, stats = mlx_vulkan.make_executor(gm)
            out = run(*ins)
            assert stats["cpu"] == [], (stats, str(target), kw)
            assert any(name in s for s in stats["mlx"]), (stats, str(target))
            got = out.float().numpy()
            assert np.allclose(got, ref.float().numpy(), atol=tol), \
                (str(target), kw, dtype, got, ref.float().numpy())
    # the in-place aten names share the table entries — parity at the table.
    F = torch.nn.functional
    for name, ref, params in (("elu_", F.elu(x, alpha=1.7), (1.7,)),
                              ("selu_", F.selu(x), ()),
                              ("celu_", F.celu(x, alpha=2.2), (2.2,))):
        lowering = mlx_vulkan.ATEN_TABLE[name]
        m = mx.array(x.numpy())
        got = torch.from_numpy(
            np.array(lowering(m, *params).astype(mx.float32)))
        assert torch.allclose(got, ref.float(), atol=1e-5), \
            (name, (got - ref.float()).abs().max())
    # exact-zero pin: all three give 0 at x = 0 under any parameters.
    z = mx.zeros((2,))
    for name in ("elu", "selu", "celu"):
        got = np.array(mlx_vulkan.ATEN_TABLE[name](z))
        assert np.all(np.array(got) == 0.0), (name, got)
    print("test_elu_selu_celu PASS")


def test_parametric_activations():
    # Q-58: the parameterized activation family.
    # aten.leaky_relu(input, negative_slope=0.01): x when x >= 0, else
    # negative_slope*x. aten.hardtanh(input, min_val=-1, max_val=1) is a
    # clamp. aten.threshold(input, threshold, value): x when x > threshold,
    # else value. aten.prelu(input, weight) scales negatives by a scalar or
    # per-channel weight. aten.rrelu eval mode is leaky_relu at the mean of
    # [lower, upper]; training samples noise and refuses.
    x = torch.tensor([[-6.0, -0.25], [0.5, -0.001]])  # 2 channels: wc needs size(1) == 2
    w1 = torch.tensor([0.2])          # scalar weight
    wc = torch.tensor([0.1, 0.3])     # per-channel weight (dim 1)
    x4 = torch.tensor([[[[-2.0], [-1.0]], [[0.5], [3.0]]]])  # NCHW, C=2
    for dtype, tol in ((torch.float32, 1e-5), (torch.bfloat16, 2e-2)):
        xd = x.to(dtype)
        w1d = w1.to(dtype)
        wcd = wc.to(dtype)
        x4d = x4.to(dtype)
        cases = [
            (torch.ops.aten.leaky_relu.default, (xd,), {},
             torch.ops.aten.leaky_relu.default(xd), "leaky_relu"),
            (torch.ops.aten.leaky_relu.default, (xd, 0.2), {},
             torch.ops.aten.leaky_relu.default(xd, 0.2), "leaky_relu"),
            (torch.ops.aten.hardtanh.default, (xd,), {},
             torch.ops.aten.hardtanh.default(xd), "hardtanh"),
            (torch.ops.aten.hardtanh.default, (xd, -0.5, 0.5), {},
             torch.ops.aten.hardtanh.default(xd, -0.5, 0.5), "hardtanh"),
            (torch.ops.aten.threshold.default, (xd, 0.0, -1.0), {},
             torch.ops.aten.threshold.default(xd, 0.0, -1.0), "threshold"),
            (torch.ops.aten.threshold.default, (xd, 0.25, 0.0), {},
             torch.ops.aten.threshold.default(xd, 0.25, 0.0), "threshold"),
            (torch.ops.aten.prelu.default, (xd, w1d), {},
             torch.ops.aten.prelu.default(xd, w1d), "prelu"),
            (torch.ops.aten.prelu.default, (xd, wcd), {},
             torch.ops.aten.prelu.default(xd, wcd), "prelu"),
            (torch.ops.aten.prelu.default, (x4d, wcd), {},
             torch.ops.aten.prelu.default(x4d, wcd), "prelu"),
            (torch.ops.aten.rrelu.default, (xd,), {},
             torch.ops.aten.rrelu.default(xd, training=False), "rrelu"),
            (torch.ops.aten.rrelu.default, (xd, 0.1, 0.5, False), {},
             torch.ops.aten.rrelu.default(xd, 0.1, 0.5, False), "rrelu"),
            (torch.nn.functional.leaky_relu, (xd,), {"negative_slope": 0.3},
             torch.nn.functional.leaky_relu(xd, negative_slope=0.3),
             "leaky_relu"),
            (torch.nn.functional.hardtanh, (xd,), {},
             torch.nn.functional.hardtanh(xd), "hardtanh"),
            (torch.nn.functional.threshold, (xd, 0.5, 9.0), {},
             torch.nn.functional.threshold(xd, 0.5, 9.0), "threshold"),
        ]
        for target, ins, kw, ref, name in cases:
            g = torch.fx.Graph()
            phs = [g.placeholder(f"p{i}") for i in range(len(ins))]
            n = g.call_function(target, tuple(phs), kw)
            g.output(n)
            gm = torch.fx.GraphModule(torch.nn.Module(), g)
            run, stats = mlx_vulkan.make_executor(gm)
            out = run(*ins)
            assert stats["cpu"] == [], (stats, str(target), kw)
            assert any(name.split("_")[0] in s for s in stats["mlx"]), \
                (stats, str(target))
            got = out.float().numpy()
            assert np.allclose(got, ref.float().numpy(), atol=tol), \
                (str(target), kw, dtype, got, ref.float().numpy())
    # rrelu with training=True has no deterministic lowering — the node
    # falls back to torch CPU rather than sampling on the accelerator.
    g = torch.fx.Graph()
    ph = g.placeholder("x")
    n = g.call_function(torch.ops.aten.rrelu.default, (ph,),
                        {"training": True})
    g.output(n)
    gm = torch.fx.GraphModule(torch.nn.Module(), g)
    run, stats = mlx_vulkan.make_executor(gm)
    out = run(x)
    assert stats["cpu"], stats
    ref = torch.ops.aten.rrelu.default(x, training=False)
    # eval-equivalent pins the table entry: mean slope of [0.125, 1/3].
    m = mx.array(x.numpy())
    got = torch.from_numpy(np.array(
        mlx_vulkan.ATEN_TABLE["rrelu"](m).astype(mx.float32)))
    assert torch.allclose(got, ref.float(), atol=1e-5), \
        (got - ref.float()).abs().max()
    # the in-place aten names share the table entries — parity at the table.
    F = torch.nn.functional
    for name, ref, params in (("leaky_relu_", F.leaky_relu(x, 0.15), (0.15,)),
                              ("hardtanh_", F.hardtanh(x, -0.4, 0.4), (-0.4, 0.4)),
                              ("threshold_", F.threshold(x, 0.1, -1.5), (0.1, -1.5))):
        lowering = mlx_vulkan.ATEN_TABLE[name]
        got = torch.from_numpy(np.array(
            lowering(m, *params).astype(mx.float32)))
        assert torch.allclose(got, ref.float(), atol=1e-5), \
            (name, (got - ref.float()).abs().max())
    # exact-zero pin: x = 0 stays 0 for the whole family.
    z = mx.zeros((2,))
    for name, params in (("leaky_relu", (0.01,)), ("hardtanh", ()),
                         ("threshold", (0.0, 0.0)),
                         ("prelu", (mx.array([0.25]),)), ("rrelu", ())):
        got = np.array(mlx_vulkan.ATEN_TABLE[name](z, *params))
        assert np.all(np.array(got) == 0.0), (name, got)
    # threshold at x == threshold yields `value`, not x (strictly greater).
    got = np.array(mlx_vulkan.ATEN_TABLE["threshold"](z, 0.0, -3.0))
    assert np.all(np.array(got) == -3.0), got
    print("test_parametric_activations PASS")
def test_out_variants():
    # PAR-41 census fallback: aten.mul.out (and the .out family) passed an
    # out= kwarg the functional spec rejected, so every .out overload fell
    # back - and specs that accepted it silently dropped the write. The
    # walk now strips out= for the lowering and rebinds the out arg's env
    # entry (or copies into a baked literal) - pinned below.
    import numpy as np
    a = torch.randn(4)
    b = torch.randn(4)

    # 1) mul.out with the out tensor as a graph input: the node result AND
    #    the rebased out placeholder must both equal a*b.
    g = torch.fx.Graph()
    pa, pb, po = g.placeholder("a"), g.placeholder("b"), g.placeholder("o")
    n = g.call_function(torch.ops.aten.mul.out, (pa, pb), {"out": po})
    g.output((n, po))
    gm = torch.fx.GraphModule(torch.nn.Module(), g)
    ref_buf = torch.empty(4)
    ref = torch.ops.aten.mul.out(a, b, out=ref_buf)
    run, stats = mlx_vulkan.make_executor(gm)
    buf = torch.empty(4)
    got, got_o = run(a, b, buf)
    assert stats["cpu"] == [], stats
    assert np.allclose(torch.as_tensor(got).float().numpy(), ref.float().numpy(), atol=3e-2)
    assert np.allclose(torch.as_tensor(got_o).float().numpy(), ref_buf.float().numpy(), atol=3e-2), (
        "out placeholder was not rebound to the computed value", got_o, ref_buf)

    # 2) a downstream consumer of the out arg sees the written value:
    #    add(out, out) == 2*a*b after mul.out writes it.
    g = torch.fx.Graph()
    pa, pb, po = g.placeholder("a"), g.placeholder("b"), g.placeholder("o")
    n1 = g.call_function(torch.ops.aten.mul.out, (pa, pb), {"out": po})
    n2 = g.call_function(torch.ops.aten.add.Tensor, (po, po), {})
    g.output(n2)
    gm = torch.fx.GraphModule(torch.nn.Module(), g)
    run, stats = mlx_vulkan.make_executor(gm)
    got = run(a, b, torch.empty(4))
    assert stats["cpu"] == [], stats
    assert np.allclose(torch.as_tensor(got).float().numpy(), (2 * a * b).numpy(), atol=3e-2)

    # 3) sum.out: previously "lowered" while silently ignoring out=.
    g = torch.fx.Graph()
    pa, po = g.placeholder("a"), g.placeholder("o")
    n = g.call_function(torch.ops.aten.sum.IntList_out,
                        (pa, [0]), {"keepdim": False, "out": po})
    g.output((n, po))
    gm = torch.fx.GraphModule(torch.nn.Module(), g)
    ref_buf = torch.empty(())
    ref = torch.ops.aten.sum.IntList_out(a, [0], keepdim=False, out=ref_buf)
    run, stats = mlx_vulkan.make_executor(gm)
    got, got_o = run(a, torch.empty(()))
    assert stats["cpu"] == [], stats
    assert np.allclose(torch.as_tensor(got).float().numpy(), ref.float().numpy(), atol=3e-2)
    assert np.allclose(torch.as_tensor(got_o).float().numpy(), ref_buf.float().numpy(), atol=3e-2), (
        "sum.IntList_out lowered but did not write the out buffer", got_o, ref_buf)

    # 4) add.out sibling arm + a baked-literal out tensor (copy_ path).
    g = torch.fx.Graph()
    pa, pb = g.placeholder("a"), g.placeholder("b")
    lit = torch.empty(4)
    n = g.call_function(torch.ops.aten.add.out, (pa, pb), {"out": lit})
    g.output(n)
    gm = torch.fx.GraphModule(torch.nn.Module(), g)
    run, stats = mlx_vulkan.make_executor(gm)
    got = run(a, b)
    assert stats["cpu"] == [], stats
    assert np.allclose(lit.float().numpy(), (a + b).float().numpy(), atol=3e-2), (
        "baked-literal out tensor was not written", lit, a + b)

    # 5) out=None behaves like the functional op (no write target).
    g = torch.fx.Graph()
    pa, pb = g.placeholder("a"), g.placeholder("b")
    n = g.call_function(torch.ops.aten.mul.out, (pa, pb), {"out": None})
    g.output(n)
    gm = torch.fx.GraphModule(torch.nn.Module(), g)
    run, stats = mlx_vulkan.make_executor(gm)
    got = run(a, b)
    assert stats["cpu"] == [], stats
    assert np.allclose(torch.as_tensor(got).float().numpy(), (a * b).numpy(), atol=3e-2)

    # 6) bf16: dtype fidelity at the lowering (out buffer dtype matches
    #    torch's .out result).
    ab, bb = a.bfloat16(), b.bfloat16()
    ref_buf = torch.empty(4, dtype=torch.bfloat16)
    ref = torch.ops.aten.mul.out(ab, bb, out=ref_buf)
    g = torch.fx.Graph()
    pa, pb, po = g.placeholder("a"), g.placeholder("b"), g.placeholder("o")
    n = g.call_function(torch.ops.aten.mul.out, (pa, pb), {"out": po})
    g.output((n, po))
    gm = torch.fx.GraphModule(torch.nn.Module(), g)
    run, stats = mlx_vulkan.make_executor(gm)
    got, got_o = run(ab, bb, torch.empty(4, dtype=torch.bfloat16))
    assert stats["cpu"] == [], stats
    assert np.allclose(torch.as_tensor(got).float().numpy(), ref.float().numpy(), atol=3e-2)
    assert np.allclose(torch.as_tensor(got_o).float().numpy(), ref_buf.float().numpy(), atol=3e-2)

    # 7) a resizable baked literal (PyTorch's `out=torch.empty(0)` pattern)
    #    must be resized before the write: without resize_ the copy_ raised,
    #    LOWER-FAIL logged, and the node still recorded LOWERED with the
    #    buffer left unwritten (gemini-4-neon review on 979d832a9).
    g = torch.fx.Graph()
    pa, pb = g.placeholder("a"), g.placeholder("b")
    lit = torch.empty(0)
    n = g.call_function(torch.ops.aten.mul.out, (pa, pb), {"out": lit})
    g.output(n)
    gm = torch.fx.GraphModule(torch.nn.Module(), g)
    run, stats = mlx_vulkan.make_executor(gm)
    got = run(a, b)
    assert stats["cpu"] == [], stats
    assert tuple(lit.shape) == (4,), lit.shape
    assert np.allclose(lit.float().numpy(), (a * b).float().numpy(), atol=3e-2), (
        "resizable out literal was left unwritten", lit, a * b)
    print("test_out_variants PASS")


def test_dir_stack_split():
    # Q-60: the directional stack/split helpers.
    # aten.hstack concatenates on axis 0 for all-1-D input else axis 1;
    # vstack/row_stack pad 1-D to (1,N) and cat on axis 0; dstack pads 1-D
    # to (1,N,1) and 2-D to (M,N,1) then cats on axis 2; column_stack pads
    # 1-D to (N,1) and cats on axis 1. hsplit/vsplit/dsplit split on fixed
    # axes by count or index list. unflatten reshapes one dim to `sizes`
    # with a single inferring -1.
    rng = np.random.RandomState(7)

    x1 = [torch.tensor(rng.randn(4).astype(np.float32)) for _ in range(2)]
    # vstack and hstack over the same list need equal shape off their own
    # axis, so the multi-dim lists hold same-shaped tensors.
    x2 = [torch.tensor(rng.randn(2, 3).astype(np.float32)) for _ in range(2)]
    x3 = [torch.tensor(rng.randn(2, 3, 2).astype(np.float32)) for _ in range(2)]
    for dtype, tol in ((torch.float32, 1e-5), (torch.bfloat16, 2e-2)):
        u = torch.tensor(rng.randn(2, 12).astype(np.float32))
        a1 = [t.to(dtype) for t in x1]
        a2 = [t.to(dtype) for t in x2]
        a3 = [t.to(dtype) for t in x3]
        cases = [
            (torch.ops.aten.hstack.default, (a1,), torch.hstack(a1), "hstack"),
            (torch.ops.aten.hstack.default, (a2,), torch.hstack(a2), "hstack"),
            (torch.ops.aten.vstack.default, (a1,), torch.vstack(a1), "vstack"),
            (torch.ops.aten.vstack.default, (a2,), torch.vstack(a2), "vstack"),
            (torch.ops.aten.dstack.default, (a1,), torch.dstack(a1), "dstack"),
            (torch.ops.aten.dstack.default, (a2,), torch.dstack(a2), "dstack"),
            (torch.ops.aten.column_stack.default, (a1,),
             torch.column_stack(a1), "column_stack"),
            (torch.ops.aten.column_stack.default, (a2,),
             torch.column_stack(a2), "column_stack"),
            (torch.ops.aten.row_stack.default, (a1,),
             torch.row_stack(a1), "row_stack"),
            (torch.ops.aten.unflatten.int,
             (u.to(dtype), 1, [3, 4]),
             torch.unflatten(u.to(dtype), 1, [3, 4]),
             "unflatten"),
        ]
        for target, ins, ref, name in cases:
            g = torch.fx.Graph()
            phs = [g.placeholder(f"p{i}") for i in range(len(ins))]
            # a list arg (Tensor[] for the stacks) becomes one placeholder.
            args = tuple(phs)
            n = g.call_function(target, args, {})
            g.output(n)
            gm = torch.fx.GraphModule(torch.nn.Module(), g)
            run, stats = mlx_vulkan.make_executor(gm)
            out = run(*ins)
            assert stats["cpu"] == [], (stats, str(target))
            assert any(name.split("_")[0] in s for s in stats["mlx"]), \
                (stats, str(target))
            assert np.allclose(out.float().numpy(), ref.float().numpy(),
                               atol=tol), (name, dtype)

    # table-level parity for the fixed-axis splits: int counts and index
    # lists, aten output is a list of tensors.
    a = torch.tensor(rng.randn(4, 8).astype(np.float32))
    a3 = torch.tensor(rng.randn(4, 8, 6).astype(np.float32))
    m = mx.array(a.numpy())
    m3 = mx.array(a3.numpy())
    T = mlx_vulkan.ATEN_TABLE
    for name, ref, got in (
        ("hsplit", torch.hsplit(a, 4), T["hsplit"](m, 4)),
        ("hsplit", torch.hsplit(a, [3, 5]), T["hsplit"](m, [3, 5])),
        ("hsplit", torch.hsplit(a[:, 0].reshape(-1), 2),
         T["hsplit"](mx.array(a[:, 0].numpy()), 2)),
        ("vsplit", torch.vsplit(a, 2), T["vsplit"](m, 2)),
        ("vsplit", torch.vsplit(a, [3]), T["vsplit"](m, [3])),
        ("dsplit", torch.dsplit(a3, 3), T["dsplit"](m3, 3)),
        ("dsplit", torch.dsplit(a3, [2, 4]), T["dsplit"](m3, [2, 4])),
    ):
        assert len(ref) == len(got), (name, len(ref), len(got))
        for r, gpart in zip(ref, got):
            assert np.allclose(np.array(gpart), r.numpy(), atol=1e-5), name
    # fixed-axis rank guards: vsplit refuses 1-D, dsplit refuses <3-D.
    for name, args in (("vsplit", (mx.array(x1[0].numpy()), 2)),
                       ("dsplit", (m, 2))):
        try:
            T[name](*args)
            raise AssertionError(name + " accepted a low-rank input")
        except NotImplementedError:
            pass
    # unflatten with an inferring -1, parity at the table.
    got = np.array(T["unflatten"](m3, 1, [2, -1]))
    ref = torch.unflatten(a3, 1, (2, -1))
    assert got.shape == ref.shape and np.allclose(got, ref.numpy()), got.shape
    print("test_dir_stack_split PASS")




def test_pixel_onehot():
    # Q-64: shape/index extras.
    # aten.pixel_shuffle moves r*r channel blocks into the spatial dims;
    # pixel_unshuffle is the inverse. one_hot emits int64 class rows with
    # num_classes defaulting to max+1.
    rng = np.random.RandomState(13)
    for dtype, tol in ((torch.float32, 1e-5), (torch.bfloat16, 2e-2)):
        x = torch.tensor(rng.randn(2, 12, 3, 5).astype(np.float32)).to(dtype)
        y = torch.tensor(rng.randn(2, 3, 8, 8).astype(np.float32)).to(dtype)
        cases = [
            (torch.ops.aten.pixel_shuffle.default, (x, 2), {},
             torch.pixel_shuffle(x, 2), "pixel_shuffle"),
            (torch.ops.aten.pixel_shuffle.default, (x[:, :3], 1), {},
             torch.pixel_shuffle(x[:, :3], 1), "pixel_shuffle"),
            (torch.ops.aten.pixel_unshuffle.default, (y, 2), {},
             torch.pixel_unshuffle(y, 2), "pixel_unshuffle"),
            (torch.ops.aten.pixel_unshuffle.default, (y, 4), {},
             torch.pixel_unshuffle(y, 4), "pixel_unshuffle"),
        ]
        for target, ins, kw, ref, name in cases:
            g = torch.fx.Graph()
            phs = [g.placeholder(f"p{i}") for i in range(len(ins))]
            n = g.call_function(target, tuple(phs), kw)
            g.output(n)
            gm = torch.fx.GraphModule(torch.nn.Module(), g)
            run, stats = mlx_vulkan.make_executor(gm)
            out = run(*ins)
            assert stats["cpu"] == [], (stats, str(target))
            assert np.allclose(out.float().numpy(), ref.float().numpy(),
                               atol=tol), (str(target), dtype)
    # one_hot at the table: explicit classes, inferred classes, and the
    # out-of-range all-zero row.
    c = torch.tensor([0, 1, 3, 2])
    T = mlx_vulkan.ATEN_TABLE
    got = np.array(T["one_hot"](mx.array(c.numpy()), 5))
    ref = torch.nn.functional.one_hot(c, 5)
    assert np.array_equal(got, ref.numpy()), got
    got = np.array(T["one_hot"](mx.array(c.numpy())))
    ref = torch.nn.functional.one_hot(c)
    assert np.array_equal(got, ref.numpy()), got
    got = np.array(T["one_hot"](mx.array([4]), 3))
    assert (got == 0).all(), got
    print("test_pixel_onehot PASS")

def test_scatter_family():
    # Q-62: the scatter family.
    # aten.scatter(input, dim, index, src) writes src along dim; the
    # .value overload passes a Scalar; scatter_add accumulates into the
    # indexed positions instead. aten.take flattens then gathers.
    rng = np.random.RandomState(11)
    base = torch.tensor(rng.randn(3, 4).astype(np.float32))
    src = torch.tensor(rng.randn(3, 3).astype(np.float32))
    idx = torch.tensor([[0, 2, 1], [3, 0, 2], [1, 1, 3]])
    # the dim-0 case uses a full-width index: put_along_axis (the mx
    # primitive) matches input shape off the axis, and rows top out at 2
    idx0 = torch.tensor([[0, 2, 1, 2], [1, 0, 2, 0], [1, 1, 2, 1]])
    src0 = torch.tensor(rng.randn(3, 4).astype(np.float32))

    for dtype, tol in ((torch.float32, 1e-5), (torch.bfloat16, 2e-2)):
        bd, sd = base.to(dtype), src.to(dtype)
        sd0 = src0.to(dtype)
        cases = [
            (torch.ops.aten.scatter.src, (bd, 1, idx, sd), {},
             torch.scatter(bd, 1, idx, sd), "scatter"),
            (torch.ops.aten.scatter.src, (bd, 0, idx0, sd0), {},
             torch.scatter(bd, 0, idx0, sd0), "scatter"),
            (torch.ops.aten.scatter.value, (bd, 1, idx, 9.5), {},
             torch.ops.aten.scatter.value(bd, 1, idx, 9.5), "scatter"),
            (torch.ops.aten.scatter_add.default, (bd, 1, idx, sd), {},
             torch.scatter_add(bd, 1, idx, sd), "scatter_add"),
            (torch.ops.aten.scatter_add_.default, (bd.clone(), 1, idx, sd), {},
             torch.scatter_add(bd, 1, idx, sd), "scatter_add"),
            (torch.ops.aten.take.default,
             (bd, torch.tensor([0, 5, 11])), {},
             torch.take(bd, torch.tensor([0, 5, 11])), "take"),
        ]
        for target, ins, kw, ref, name in cases:
            g = torch.fx.Graph()
            phs = [g.placeholder(f"p{i}") for i in range(len(ins))]
            n = g.call_function(target, tuple(phs), kw)
            g.output(n)
            gm = torch.fx.GraphModule(torch.nn.Module(), g)
            run, stats = mlx_vulkan.make_executor(gm)
            out = run(*ins)
            assert stats["cpu"] == [], (stats, str(target))
            assert np.allclose(out.float().numpy(), ref.float().numpy(),
                               atol=tol), (str(target), dtype)
    # table-level pins: the scalar .value path and scatter_add semantics.
    m = mx.array(base.numpy())
    mi = mx.array(idx.numpy())
    ms = mx.array(src.numpy())
    T = mlx_vulkan.ATEN_TABLE
    got = np.array(T["scatter"](m, 1, mi, 5.0))
    ref = torch.ops.aten.scatter.value(base, 1, idx, 5.0)
    assert np.allclose(got, ref.numpy()), "scatter.value"
    # scatter_add on duplicate indices accumulates every hit.
    dup = torch.tensor([[0, 0, 0]])
    dup_src = torch.tensor([[1.0, 2.0, 4.0]])
    got = np.array(T["scatter_add"](mx.array(base[:1].numpy()), 1,
                                    mx.array(dup.numpy()),
                                    mx.array(dup_src.numpy())))
    ref = torch.scatter_add(base[:1], 1, dup, dup_src)
    assert np.allclose(got, ref.numpy(), atol=1e-5), got
    # scatter_reduce: every reduce mode on unique indices, both
    # include_self values — mean/include_self=False pins the s/2 bug.
    uidx = torch.tensor([[0, 1, 2], [1, 2, 3], [0, 2, 3]])
    for reduce in ("sum", "prod", "mean", "amax", "amin"):
        for include_self in (True, False):
            got = np.array(T["scatter_reduce"](
                mx.array(base.numpy()), 1, mx.array(uidx.numpy()),
                mx.array(src.numpy()), reduce, include_self))
            ref = torch.scatter_reduce(
                base, 1, uidx, src, reduce=reduce,
                include_self=include_self)
            assert np.allclose(got, ref.numpy(), atol=1e-5), (
                reduce, include_self, got, ref)
    print("test_scatter_family PASS")




def test_view_scatter_family():
    # Q-58: the view-position scatter family - each op is "copy self,
    # write src into the view's positions". select_scatter pins a single
    # slice (negative index wraps); slice_scatter pins a strided range
    # (negative bounds wrap once then clamp, like torch's slice);
    # diagonal_scatter pins the (dim1, dim2) diagonal at an offset.
    rng = np.random.RandomState(13)
    base = torch.tensor(rng.randn(3, 4).astype(np.float32))
    b3 = torch.tensor(rng.randn(3, 2, 4).astype(np.float32))
    a = torch.ops.aten
    cases = [
        (a.select_scatter.default, (base, torch.ones(4), 0, 1), {},
         a.select_scatter(base, torch.ones(4), 0, 1), "select_scatter"),
        (a.select_scatter.default, (base, torch.ones(3), -1, -1), {},
         a.select_scatter(base, torch.ones(3), -1, -1), "select_scatter"),
        (a.select_scatter.default, (base, torch.ones(3), 1, 2), {},
         a.select_scatter(base, torch.ones(3), 1, 2), "select_scatter"),
        (a.slice_scatter.default, (base, torch.ones(3, 2), 1, 0, 2), {},
         a.slice_scatter(base, torch.ones(3, 2), 1, 0, 2), "slice_scatter"),
        (a.slice_scatter.default, (base, torch.ones(3, 2), -1, -3, -1), {},
         a.slice_scatter(base, torch.ones(3, 2), -1, -3, -1),
         "slice_scatter"),
        (a.slice_scatter.default, (base, torch.ones(3, 4), -1, -95), {},
         a.slice_scatter(base, torch.ones(3, 4), -1, -95),
         "slice_scatter"),
        (a.slice_scatter.default, (base, torch.ones(3, 2), 1, 0, 4, 2), {},
         a.slice_scatter(base, torch.ones(3, 2), 1, 0, 4, 2),
         "slice_scatter"),
        (a.slice_scatter.default, (base, torch.ones(0, 4), 0, 4, 2), {},
         a.slice_scatter(base, torch.ones(0, 4), 0, 4, 2), "slice_scatter"),
        (a.diagonal_scatter.default, (base, torch.ones(3), 0, 0, 1), {},
         a.diagonal_scatter(base, torch.ones(3), 0, 0, 1),
         "diagonal_scatter"),
        (a.diagonal_scatter.default, (base, torch.ones(3), 1, 0, 1), {},
         a.diagonal_scatter(base, torch.ones(3), 1, 0, 1),
         "diagonal_scatter"),
        (a.diagonal_scatter.default, (base, torch.ones(2), -1, 0, 1), {},
         a.diagonal_scatter(base, torch.ones(2), -1, 0, 1),
         "diagonal_scatter"),
        (a.diagonal_scatter.default, (b3, torch.ones(2, 2), -1, 0, 2), {},
         a.diagonal_scatter(b3, torch.ones(2, 2), -1, 0, 2),
         "diagonal_scatter"),
    ]
    for target, ins, kw, ref, name in cases:
        g = torch.fx.Graph()
        phs = [g.placeholder(f"p{i}") for i in range(len(ins))]
        n = g.call_function(target, tuple(phs), kw)
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(*ins)
        assert stats["cpu"] == [], (stats, str(target))
        assert np.allclose(np.array(out.float()), ref.float().numpy(),
                           atol=1e-5), (str(target), name,
                                        np.array(out), ref.numpy())

    # |index| >= n: torch select() wraps once then IndexErrors; the executor
    # must refuse too, never silently wrap to a position (review finding on
    # e5b47bd6: `%` over-wrapped -95 to slot 1 on n=6).
    for bad_index in (-95, 5, 95):
        try:
            a.select_scatter(base, torch.ones(4), 0, bad_index)
            raise AssertionError(f"torch accepted select index {bad_index}")
        except IndexError:
            pass
        g = torch.fx.Graph()
        phs = [g.placeholder(f"p{i}") for i in range(4)]
        n = g.call_function(a.select_scatter.default, tuple(phs), {})
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        try:
            run(base, torch.ones(4), 0, bad_index)
            raise AssertionError(
                f"select index {bad_index} lowered silently")
        except IndexError:
            pass
    print("test_view_scatter_family PASS")




def test_cosine_similarity():
    # PT-NORM-a: aten.cosine_similarity.default (embedding-eval family).
    # sum(x1*x2, dim) / (clamp(norm1,eps) * clamp(norm2,eps)) - eps clamps
    # each norm separately, pinned by the small-norm case below.
    import numpy as np
    a32 = torch.randn(4, 3)
    b32 = torch.randn(4, 3)
    a3d = torch.randn(2, 5, 4)
    b3d = torch.randn(2, 5, 4)
    tiny_a = torch.randn(4, 3) * 1e-3
    tiny_b = torch.randn(4, 3) * 1e-3
    cases = [
        (torch.ops.aten.cosine_similarity.default, (a32, b32), {}, "cosine_similarity"),
        (torch.ops.aten.cosine_similarity.default, (a32, b32), {"dim": 0}, "cosine_similarity"),
        (torch.ops.aten.cosine_similarity.default, (a3d, b3d), {"dim": 2}, "cosine_similarity"),
        (torch.ops.aten.cosine_similarity.default, (tiny_a, tiny_b), {"eps": 0.5}, "cosine_similarity"),
        (torch.ops.aten.cosine_similarity.default, (a32.bfloat16(), b32.bfloat16()), {}, "cosine_similarity"),
    ]
    for target, ins, kwargs, fam in cases:
        ref = target(*ins, **kwargs)
        g = torch.fx.Graph()
        phs = [g.placeholder(f"p{i}") for i in range(len(ins))]
        n = g.call_function(target, tuple(phs), dict(kwargs))
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(*ins)
        assert stats["cpu"] == [], (stats, str(target), kwargs)
        assert fam in stats["mlx"], (stats, str(target), kwargs)
        got = torch.as_tensor(out)
        assert got.dtype == ref.dtype or (
            ref.dtype == torch.bfloat16 and got.dtype == torch.float32), (
            str(target), got.dtype, ref.dtype)
        if ref.dtype == torch.bfloat16:
            # Same dtype-fidelity contract as test_mul: _torch widens bf16
            # to fp32 at the executor boundary (numpy has no bf16 buffer);
            # the lowering itself must still produce bf16.
            low = mlx_vulkan._FUNC_SPECS[fam](*(
                mlx_vulkan._mx(a) if torch.is_tensor(a) else a for a in ins),
                **kwargs)
            assert low.dtype == mx.bfloat16, low.dtype
        assert np.allclose(got.float().numpy(), ref.float().numpy(), atol=3e-2), (
            str(target), kwargs, got, ref)
    print("test_cosine_similarity PASS")


def test_glu():
    # PT-AL-d: aten.glu.default (GDN gate, Conformer).
    # aten.glu(input, dim=-1): the input halves along dim; a * sigmoid(b).
    x2 = torch.randn(3, 8)
    x3 = torch.randn(2, 6, 4)
    x1 = torch.randn(10)
    F = torch.nn.functional
    for dtype, tol in ((torch.float32, 1e-5), (torch.bfloat16, 2e-2)):
        cases = [
            (torch.ops.aten.glu.default, (x2.to(dtype),), {},
             F.glu(x2.to(dtype)), "glu"),
            (torch.ops.aten.glu.default, (x3.to(dtype),), {"dim": 0},
             F.glu(x3.to(dtype), dim=0), "glu"),
            (torch.ops.aten.glu.default, (x3.to(dtype),), {"dim": 1},
             F.glu(x3.to(dtype), dim=1), "glu"),
            (torch.ops.aten.glu.default, (x1.to(dtype),), {},
             F.glu(x1.to(dtype)), "glu"),
            (F.glu, (x2.to(dtype),), {},
             F.glu(x2.to(dtype)), "glu"),
            (F.glu, (x3.to(dtype),), {"dim": -2},
             F.glu(x3.to(dtype), dim=-2), "glu"),
        ]
        for target, ins, kw, ref, name in cases:
            g = torch.fx.Graph()
            phs = [g.placeholder(f"p{i}") for i in range(len(ins))]
            n = g.call_function(target, tuple(phs), kw)
            g.output(n)
            gm = torch.fx.GraphModule(torch.nn.Module(), g)
            run, stats = mlx_vulkan.make_executor(gm)
            out = run(*ins)
            assert stats["cpu"] == [], (stats, str(target), kw)
            assert any(name in s for s in stats["mlx"]), (stats, str(target))
            got = out.float().numpy()
            assert np.allclose(got, ref.float().numpy(), atol=tol), \
                (str(target), kw, dtype, got, ref.float().numpy())
    print("test_glu PASS")


def test_reciprocal_frac():
    # PT-AL-e: aten.reciprocal + aten.frac (rsqrt was already lowered).
    # frac is x - trunc(x), sign-kept: frac(-2.3) == -0.3, NOT x - floor(x)
    # (+0.7) — the negative inputs below pin that contract.
    x = torch.tensor([[-2.3, -0.7, -0.5, 0.0], [0.25, 1.9, 8.0, -4.0]])
    F = torch.nn.functional
    for dtype, tol in ((torch.float32, 1e-5), (torch.bfloat16, 2e-2)):
        xd = x.to(dtype)
        cases = [
            (torch.ops.aten.reciprocal.default, (xd,), {},
             torch.ops.aten.reciprocal.default(xd), "reciprocal"),
            (torch.ops.aten.frac.default, (xd,), {},
             torch.ops.aten.frac.default(xd), "frac"),
            (torch.ops.aten.reciprocal_.default, (xd,), {},
             torch.ops.aten.reciprocal.default(xd), "reciprocal"),
            (torch.ops.aten.frac_.default, (xd,), {},
             torch.ops.aten.frac.default(xd), "frac"),
            (torch.frac, (xd,), {}, torch.frac(xd), "frac"),
            (torch.reciprocal, (xd,), {},
             torch.reciprocal(xd), "reciprocal"),
        ]
        for target, ins, kw, ref, name in cases:
            g = torch.fx.Graph()
            phs = [g.placeholder(f"p{i}") for i in range(len(ins))]
            n = g.call_function(target, tuple(phs), kw)
            g.output(n)
            gm = torch.fx.GraphModule(torch.nn.Module(), g)
            run, stats = mlx_vulkan.make_executor(gm)
            out = run(*ins)
            assert stats["cpu"] == [], (stats, str(target), kw)
            assert any(name in s for s in stats["mlx"]), (stats, str(target))
            got = out.float().numpy()
            assert np.allclose(got, ref.float().numpy(), atol=tol), \
                (str(target), kw, dtype, got, ref.float().numpy())
    # sign pin: frac of a negative keeps the negative part.
    m = mx.array([-2.3, -0.7, 1.9])
    got = np.array(mlx_vulkan.ATEN_TABLE["frac"](m))
    assert np.allclose(got, [-0.3, -0.7, 0.9], atol=1e-6), got
    print("test_reciprocal_frac PASS")


def test_linalg_norm():
    # PT-NORM-b: aten.linalg_vector_norm + aten.linalg_norm (normalization,
    # grad clipping). Also pins aten.norm's inf/-inf contract: the prior
    # lowering silently computed a 2-norm for both.
    x = torch.randn(3, 4)
    x3 = torch.randn(2, 3, 4)
    cases = [
        (torch.ops.aten.linalg_vector_norm.default, (x,), {},
         torch.linalg.vector_norm(x), "linalg_vector_norm"),
        (torch.ops.aten.linalg_vector_norm.default, (x,), {"ord": 1.0},
         torch.linalg.vector_norm(x, ord=1.0), "linalg_vector_norm"),
        (torch.ops.aten.linalg_vector_norm.default, (x,),
         {"ord": float("inf"), "dim": [1]},
         torch.linalg.vector_norm(x, ord=float("inf"), dim=[1]),
         "linalg_vector_norm"),
        (torch.ops.aten.linalg_vector_norm.default, (x3,),
         {"ord": 0.5, "dim": [1, 2], "keepdim": True},
         torch.linalg.vector_norm(x3, ord=0.5, dim=[1, 2], keepdim=True),
         "linalg_vector_norm"),
        (torch.ops.aten.linalg_vector_norm.default, (x,),
         {"dtype": torch.float64},
         torch.linalg.vector_norm(x, dtype=torch.float64),
         "linalg_vector_norm"),
        (torch.ops.aten.linalg_norm.default, (x,), {},
         torch.linalg.norm(x), "linalg_norm"),
        (torch.ops.aten.linalg_norm.default, (x,),
         {"ord": float("-inf"), "dim": [0]},
         torch.linalg.norm(x, ord=float("-inf"), dim=[0]), "linalg_norm"),
        (torch.ops.aten.linalg_norm.default, (x3,), {"ord": 2.0, "dim": [2]},
         torch.linalg.norm(x3, ord=2.0, dim=[2]), "linalg_norm"),
    ]
    for target, ins, kw, ref, name in cases:
        g = torch.fx.Graph()
        phs = [g.placeholder(f"p{i}") for i in range(len(ins))]
        n = g.call_function(target, tuple(phs), kw)
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(*ins)
        assert stats["cpu"] == [], (stats, str(target), kw)
        assert any(name in s for s in stats["mlx"]), (stats, str(target))
        got = out.float().numpy()
        assert np.allclose(got, ref.float().numpy(), atol=1e-5), \
            (str(target), kw, got, ref.float().numpy())
    # the aten.norm inf/-inf fix at table level.
    m = mx.array(x.numpy())
    for p, ref in (("inf", torch.norm(x, float("inf"))),
                   ("-inf", torch.norm(x, float("-inf"))),
                   (1.0, torch.norm(x, 1.0)),
                   (2.0, torch.norm(x, 2.0))):
        got = torch.from_numpy(np.array(
            mlx_vulkan.ATEN_TABLE["norm"](m, p)))
        assert torch.allclose(got, ref.float(), atol=1e-5), \
            (p, float(got), float(ref))
    print("test_linalg_norm PASS")


def test_logsumexp():
    # PT-AL-g: aten.logsumexp(self, int[1] dim, keepdim) — used in
    # contrastive learning. mx.logsumexp is the same stable reduction;
    # the dim list becomes the axis tuple.
    x2 = torch.randn(3, 4)
    x3 = torch.randn(2, 3, 4)
    cases = [
        (torch.ops.aten.logsumexp.default, (x2,), {"dim": [0]}, "logsumexp"),
        (torch.ops.aten.logsumexp.default, (x2,), {"dim": [0, 1]}, "logsumexp"),
        (torch.ops.aten.logsumexp.default, (x3,), {"dim": [2]}, "logsumexp"),
        (torch.ops.aten.logsumexp.default, (x3,),
         {"dim": [0, 2], "keepdim": True}, "logsumexp"),
        (torch.ops.aten.logsumexp.default, (x2,), {"dim": [-1]}, "logsumexp"),
        (torch.ops.aten.logsumexp.default, (x2.bfloat16(),), {"dim": [1]},
         "logsumexp"),
        # numerically hostile: large logits would overflow a naive
        # log(sum(exp)) — the stable path must match torch.
        (torch.ops.aten.logsumexp.default, (x2 + 1e4,), {"dim": [1]},
         "logsumexp"),
    ]
    for target, ins, kwargs, fam in cases:
        ref = target(*ins, **kwargs)
        g = torch.fx.Graph()
        phs = [g.placeholder(f"p{i}") for i in range(len(ins))]
        n = g.call_function(target, tuple(phs), dict(kwargs))
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(*ins)
        assert stats["cpu"] == [], (stats, str(target), kwargs)
        assert fam in stats["mlx"], (stats, str(target), kwargs)
        got = torch.as_tensor(out)
        tol = 2e-2 if ins[0].dtype == torch.bfloat16 else 1e-5
        assert np.allclose(got.float().numpy(), ref.float().numpy(), atol=tol), (
            str(target), kwargs, got, ref)
    print("test_logsumexp PASS")


def test_pdist_cdist():
    # PT-PAIR-a: aten.pdist + aten.cdist (pairwise distance, metric
    # learning). Composed from broadcast-difference norms; the pdist
    # condense order is built arithmetically (mx has no compress).
    a = torch.randn(5, 3)
    b = torch.randn(4, 3)
    ab = torch.randn(2, 5, 3)
    bb = torch.randn(2, 4, 3)
    cases = [
        (torch.ops.aten.cdist.default, (a, b), {}, "cdist"),
        (torch.ops.aten.cdist.default, (a, b), {"p": 1.0}, "cdist"),
        (torch.ops.aten.cdist.default, (a, b), {"p": 0.5}, "cdist"),
        (torch.ops.aten.cdist.default, (a, b), {"p": float("inf")}, "cdist"),
        (torch.ops.aten.cdist.default, (ab, bb), {}, "cdist"),
        (torch.ops.aten.pdist.default, (a,), {}, "pdist"),
        (torch.ops.aten.pdist.default, (a,), {"p": 1.0}, "pdist"),
        (torch.ops.aten.pdist.default, (a,), {"p": float("inf")}, "pdist"),
    ]
    for target, ins, kwargs, fam in cases:
        ref = target(*ins, **kwargs)
        g = torch.fx.Graph()
        phs = [g.placeholder(f"p{i}") for i in range(len(ins))]
        n = g.call_function(target, tuple(phs), dict(kwargs))
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(*ins)
        assert stats["cpu"] == [], (stats, str(target), kwargs)
        assert any(fam in s for s in stats["mlx"]), (stats, str(target), kwargs)
        got = torch.as_tensor(out)
        assert np.allclose(got.float().numpy(), ref.float().numpy(), atol=1e-5), (
            str(target), kwargs, got, ref)
    print("test_pdist_cdist PASS")


def test_searchsorted_bucketize():
    # Q-08/PT-IDX-a: aten.searchsorted + aten.bucketize (rank/bucket ops
    # used by quantizers, loss curves and lookups). The lowering calls
    # mx.searchsorted per 1-D row and casts to int64/int32; aten and
    # mx both rank NaN to len(seq).
    seq = torch.tensor([1, 2, 2, 5, 8])
    v = torch.tensor([0, 1, 2, 3, 8, 9])
    seq2 = torch.tensor([[1, 3], [2, 8]])
    v2 = torch.tensor([[0, 2, 9], [4, 5, 6]])
    useq = torch.tensor([8, 1, 5, 2])
    perm = torch.argsort(useq)
    seqf = torch.tensor([1.0, 2.0, 3.0, 4.0])
    vf = torch.tensor([1.0, float("nan"), 5.0])
    seqi = torch.tensor([1, 3, 5], dtype=torch.int32)
    vi = torch.tensor([0, 3, 9])
    b = torch.tensor([2, 5, 8])
    x = torch.tensor([-1, 2, 5, 8, 9])
    xf = torch.tensor([1.0, float("nan"), 9.0])
    x2 = torch.tensor([[-1, 5], [8, 9]])
    be = torch.empty(0, dtype=torch.int64)
    cases = [
        (torch.ops.aten.searchsorted.Tensor, (seq, v), {}, "searchsorted"),
        (torch.ops.aten.searchsorted.Tensor, (seq, v), {"right": True}, "searchsorted"),
        (torch.ops.aten.searchsorted.Tensor, (seq, v), {"out_int32": True}, "searchsorted"),
        (torch.ops.aten.searchsorted.Tensor, (seq, v), {"right": True, "out_int32": True}, "searchsorted"),
        (torch.ops.aten.searchsorted.Tensor, (seq, v), {"side": "right"}, "searchsorted"),
        (torch.ops.aten.searchsorted.Tensor, (useq, v), {"sorter": perm}, "searchsorted"),
        (torch.ops.aten.searchsorted.Tensor, (seqf, vf), {}, "searchsorted"),
        (torch.ops.aten.searchsorted.Tensor, (seqi, vi), {}, "searchsorted"),
        (torch.ops.aten.searchsorted.Tensor, (seq2, v2), {}, "searchsorted"),
        (torch.ops.aten.searchsorted.Tensor, (seq, torch.tensor(3)), {}, "searchsorted"),
        (torch.ops.aten.searchsorted.Scalar, (seq, 2), {}, "searchsorted"),
        (torch.ops.aten.searchsorted.Scalar, (seq, 2), {"right": True}, "searchsorted"),
        (torch.ops.aten.searchsorted.Scalar, (seqf, float("nan")), {}, "searchsorted"),
        (torch.ops.aten.bucketize.Tensor, (x, b), {}, "bucketize"),
        (torch.ops.aten.bucketize.Tensor, (x, b), {"right": True}, "bucketize"),
        (torch.ops.aten.bucketize.Tensor, (x, b), {"out_int32": True}, "bucketize"),
        (torch.ops.aten.bucketize.Tensor, (xf, b), {}, "bucketize"),
        (torch.ops.aten.bucketize.Tensor, (x2, b), {}, "bucketize"),
        (torch.ops.aten.bucketize.Tensor, (x, be), {}, "bucketize"),
        (torch.ops.aten.bucketize.Scalar, (5, b), {}, "bucketize"),
    ]
    for target, ins, kwargs, fam in cases:
        ref = target(*ins, **kwargs)
        g = torch.fx.Graph()
        phs = [g.placeholder(f"p{i}") for i in range(len(ins))]
        n = g.call_function(target, tuple(phs), dict(kwargs))
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(*ins)
        assert stats["cpu"] == [], (stats, str(target), kwargs)
        assert any(fam in s for s in stats["mlx"]), (stats, str(target), kwargs)
        got = torch.as_tensor(out)
        assert got.dtype == ref.dtype, (str(target), kwargs, got.dtype, ref.dtype)
        assert np.array_equal(got.numpy(), ref.numpy()), (
            str(target), kwargs, got, ref)
    print("test_searchsorted_bucketize PASS")


def test_log1p_expm1_logaddexp():
    # PT-AL-f: the dev table must match the wheel table — aten.expm1,
    # aten.logaddexp lower with fp32/bf16 parity including near-zero
    # inputs where the naive forms lose precision.
    torch.manual_seed(0)
    x = torch.tensor([0.0, 1e-9, -1e-9, 1e-7, -1e-7, 1e-4, -1e-4,
                      1e-2, -1e-2, -0.5, 0.5, 1.0, -0.9999, 2.0])
    y = torch.tensor([0.0, 1e-9, -1e-9, -20.0, 20.0, 1e-4, -1.0,
                      0.5, -0.5, 3.0, -3.0, 10.0, -10.0, 0.001])
    cases = [
        (torch.ops.aten.log1p.default, (x,), {}, "log1p"),
        (torch.ops.aten.expm1.default, (x,), {}, "expm1"),
        (torch.ops.aten.expm1_.default, (x,), {}, "expm1"),
        (torch.ops.aten.logaddexp.default, (x, y), {}, "logaddexp"),
        (torch.ops.aten.expm1.default, (x.bfloat16(),), {}, "expm1"),
        (torch.ops.aten.logaddexp.default,
         (x.bfloat16(), y.bfloat16()), {}, "logaddexp"),
    ]
    for target, ins, kwargs, fam in cases:
        ref = target(*[a.clone() if isinstance(a, torch.Tensor) else a for a in ins], **kwargs)
        g = torch.fx.Graph()
        phs = [g.placeholder(f"p{i}") for i in range(len(ins))]
        n = g.call_function(target, tuple(phs), dict(kwargs))
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(*ins)
        assert stats["cpu"] == [], (stats, str(target), kwargs)
        assert any(fam in s for s in stats["mlx"]), (stats, str(target), kwargs)
        got = torch.as_tensor(out)
        tol = 2e-2 if ins[0].dtype == torch.bfloat16 else 1e-5
        assert np.allclose(got.float().numpy(), ref.float().numpy(), atol=tol), (
            str(target), got, ref)
    print("test_log1p_expm1_logaddexp PASS")


def test_trig_extras():
    # PT-AL-i: trig extras — tan, deg2rad/rad2deg, sinc (sinc(0)=1),
    # the arc* aliases of the existing a* spellings, and the in-place
    # variants of the trig family.
    torch.manual_seed(0)
    xt = torch.tensor([-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0])
    xd = torch.tensor([0.0, 30.0, 45.0, 90.0, 180.0, 360.0])
    xs = torch.tensor([0.0, 1e-7, 0.25, 0.5, 1.0, 2.5, -3.5])
    xa = torch.tensor([-0.99, -0.5, 0.0, 0.5, 0.99])
    xh = torch.tensor([1.0, 1.5, 2.0, 10.0])
    cases = [
        (torch.ops.aten.tan.default, (xt,), {}, "tan"),
        (torch.ops.aten.tan_.default, (xt,), {}, "tan"),
        (torch.ops.aten.deg2rad.default, (xd,), {}, "deg2rad"),
        (torch.ops.aten.deg2rad_.default, (xd,), {}, "deg2rad"),
        (torch.ops.aten.rad2deg.default, (xd,), {}, "rad2deg"),
        (torch.ops.aten.rad2deg_.default, (xd,), {}, "rad2deg"),
        (torch.ops.aten.sinc.default, (xs,), {}, "sinc"),
        (torch.ops.aten.sinc_.default, (xs,), {}, "sinc"),
        (torch.ops.aten.arccos.default, (xa,), {}, "arccos"),
        (torch.ops.aten.arcsin.default, (xa,), {}, "arcsin"),
        (torch.ops.aten.arctan.default, (xt,), {}, "arctan"),
        (torch.ops.aten.arctan2.default, (xt, xs), {}, "arctan2"),
        (torch.ops.aten.arccosh.default, (xh,), {}, "arccosh"),
        (torch.ops.aten.arcsinh.default, (xt,), {}, "arcsinh"),
        (torch.ops.aten.arctanh.default, (xa,), {}, "arctanh"),
        (torch.ops.aten.arccos_.default, (xa,), {}, "arccos"),
        (torch.ops.aten.arctan2_.default, (xt, xs), {}, "arctan2"),
        (torch.ops.aten.sinh_.default, (xt,), {}, "sinh"),
        (torch.ops.aten.cosh_.default, (xt,), {}, "cosh"),
        (torch.ops.aten.asin_.default, (xa,), {}, "asin"),
        (torch.ops.aten.acos_.default, (xa,), {}, "acos"),
        (torch.ops.aten.atan_.default, (xt,), {}, "atan"),
        (torch.ops.aten.asinh_.default, (xt,), {}, "asinh"),
        (torch.ops.aten.acosh_.default, (xh,), {}, "acosh"),
        (torch.ops.aten.atanh_.default, (xa,), {}, "atanh"),
        (torch.ops.aten.sinc.default, (xs.bfloat16(),), {}, "sinc"),
        (torch.ops.aten.deg2rad.default, (xd.bfloat16(),), {}, "deg2rad"),
    ]
    for target, ins, kwargs, fam in cases:
        ref = target(*[a.clone() for a in ins], **kwargs)
        g = torch.fx.Graph()
        phs = [g.placeholder(f"p{i}") for i in range(len(ins))]
        n = g.call_function(target, tuple(phs), dict(kwargs))
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(*ins)
        assert stats["cpu"] == [], (stats, str(target), kwargs)
        assert any(fam in s for s in stats["mlx"]), (stats, str(target), kwargs)
        got = torch.as_tensor(out)
        tol = 2e-2 if ins[0].dtype == torch.bfloat16 else 1e-5
        assert np.allclose(got.float().numpy(), ref.float().numpy(), atol=tol), (
            str(target), got, ref)
    print("test_trig_extras PASS")


def test_misc_math_extras():
    # PT-AL-k: misc math — full-spelling op names (divide/multiply/
    # subtract), elementwise in-place variants, nan_to_num's nan/inf
    # replacements, hypot's scaled form (0/0 and inf arms), gcd/lcm
    # (unrolled euclid), and i0 (unrolled series).
    torch.manual_seed(0)
    xf = torch.tensor([-2.0, -0.5, 0.0, 0.5, 1.0, 2.0])
    yf = torch.tensor([4.0, -1.5, 0.5, 2.0, 3.0, 8.0])
    xn = torch.tensor([float("nan"), float("inf"), -float("inf"),
                       1.0, -2.0])
    xh = torch.tensor([0.0, 3.0, 1e30, float("inf"), float("nan")])
    yh = torch.tensor([0.0, 4.0, 2e30, 1.0, 1.0])
    xi = torch.tensor([12, 18, 0, 7, 100], dtype=torch.int64)
    yi = torch.tensor([4, 9, 5, 0, 30], dtype=torch.int64)
    xb = torch.tensor([-1.5, 0.0, 1.0, 5.0, 10.0])
    cases = [
        (torch.ops.aten.divide.Tensor, (xf, yf), {}, "divide"),
        (torch.ops.aten.multiply.Tensor, (xf, yf), {}, "multiply"),
        (torch.ops.aten.subtract.Tensor, (xf, yf), {}, "subtract"),
        (torch.ops.aten.subtract.Tensor, (xf, yf), {"alpha": 2},
         "subtract"),
        (torch.ops.aten.pow_.Tensor, (xf, yf), {}, "pow_"),
        (torch.ops.aten.sqrt_.default, (yf + 4,), {}, "sqrt_"),
        (torch.ops.aten.rsqrt_.default, (yf + 4,), {}, "rsqrt_"),
        (torch.ops.aten.exp_.default, (xf,), {}, "exp_"),
        (torch.ops.aten.log_.default, (yf + 4,), {}, "log_"),
        (torch.ops.aten.log1p_.default, (xf,), {}, "log1p_"),
        (torch.ops.aten.neg_.default, (xf,), {}, "neg_"),
        (torch.ops.aten.abs_.default, (xf,), {}, "abs_"),
        (torch.ops.aten.sign_.default, (xf,), {}, "sign_"),
        (torch.ops.aten.floor_.default, (xf,), {}, "floor_"),
        (torch.ops.aten.ceil_.default, (xf,), {}, "ceil_"),
        (torch.ops.aten.round_.default, (xf,), {}, "round_"),
        (torch.ops.aten.clip_.default, (xf,), {"min": -1.0, "max": 1.5},
         "clip_"),
        (torch.ops.aten.remainder_.Tensor, (yf, xf + 4), {},
         "remainder_"),
        (torch.ops.aten.sigmoid_.default, (xf,), {}, "sigmoid_"),
        (torch.ops.aten.tanh_.default, (xf,), {}, "tanh_"),
        (torch.ops.aten.erf_.default, (xf,), {}, "erf_"),
        (torch.ops.aten.i0.default, (xb,), {}, "i0"),
        (torch.ops.aten.i0_.default, (xb,), {}, "i0"),
        (torch.ops.aten.xlogy_.Tensor, (xf + 3, yf + 4), {}, "xlogy"),
        (torch.ops.aten.nan_to_num.default, (xn,), {}, "nan_to_num"),
        (torch.ops.aten.nan_to_num.default, (xn,),
         {"nan": -1.0, "posinf": 3.0, "neginf": -3.0}, "nan_to_num"),
        (torch.ops.aten.nan_to_num_.default, (xn,), {}, "nan_to_num"),
        (torch.ops.aten.hypot.default, (xh, yh), {}, "hypot"),
        (torch.ops.aten.gcd.default, (xi, yi), {}, "gcd"),
        (torch.ops.aten.lcm.default, (xi, yi), {}, "lcm"),
        (torch.ops.aten.gcd_.default, (xi, yi), {}, "gcd"),
        (torch.ops.aten.lcm_.default, (xi, yi), {}, "lcm"),
    ]
    for target, ins, kwargs, fam in cases:
        ref = target(*[a.clone() for a in ins], **kwargs)
        g = torch.fx.Graph()
        phs = [g.placeholder(f"p{i}") for i in range(len(ins))]
        n = g.call_function(target, tuple(phs), dict(kwargs))
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(*ins)
        assert stats["cpu"] == [], (stats, str(target), kwargs)
        assert any(fam in s for s in stats["mlx"]), (stats, str(target), kwargs)
        got = torch.as_tensor(out)
        tol = 5e-4 if fam == "i0" else 1e-5
        assert np.allclose(got.float().numpy(), ref.float().numpy(),
                           atol=tol, equal_nan=True), (str(target), got, ref)
    print("test_misc_math_extras PASS")


def test_sign_copysign_extras():
    # PT-AL-j: sign/copysign family — sgn/signbit/heaviside/copysign/
    # frexp/ldexp/nextafter/float_power/positive/fix/absolute. The IEEE
    # cases pin the bits: signbit(-0.0) is True, copysign(1,-0)=-1,
    # nextafter walks the representable grid, frexp normalizes
    # subnormals.
    torch.manual_seed(0)
    xf = torch.tensor([-2.0, -0.0, 0.0, 0.5, 1.0, 2.0,
                       float("nan"), float("inf"), -float("inf")])
    yf = torch.tensor([1.0, -1.0, -0.0, -0.0, 3.0, -4.0, 1.0, -1.0, 0.0])
    hv = torch.tensor([9.0, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0])
    xn = torch.tensor([1.0, -2.0, -0.0, 0.0, 1e38, -1e-40, -1e-40])
    yn = torch.tensor([3.0, -3.0, -1.0, 1.0, 1e39, -1.0, 1.0])
    ie = torch.tensor([-1, 0, 1, 2, 25, -25, 10, -10, 0], dtype=torch.int32)
    xs = torch.tensor([1e-40, -1e-40, 0.5, 2.0, -3.5, 0.0, -0.0])
    cases = [
        (torch.ops.aten.sgn.default, (xf,), {}, "sgn"),
        (torch.ops.aten.signbit.default, (xf,), {}, "signbit"),
        (torch.ops.aten.signbit.default, (xf.bfloat16(),), {}, "signbit"),
        (torch.ops.aten.heaviside.default, (xf, hv), {}, "heaviside"),
        (torch.ops.aten.heaviside_.default, (xf, hv), {}, "heaviside"),
        (torch.ops.aten.copysign.Tensor, (xf, yf), {}, "copysign"),
        (torch.ops.aten.copysign_.Tensor, (xf, yf), {}, "copysign"),
        (torch.ops.aten.copysign.Tensor, (xn, yn), {}, "copysign"),
        (torch.ops.aten.ldexp.Tensor, (xf[:5], ie[:5]), {}, "ldexp"),
        (torch.ops.aten.nextafter.default, (xn, yn), {}, "nextafter"),
        (torch.ops.aten.nextafter_.default, (xn, yn), {}, "nextafter"),
        (torch.ops.aten.positive.default, (xf,), {}, "positive"),
        (torch.ops.aten.fix.default, (xf[:6],), {}, "fix"),
        (torch.ops.aten.absolute.default, (xf[:6],), {}, "absolute"),
        (torch.ops.aten.absolute_.default, (xf[:6],), {}, "absolute"),
    ]
    for target, ins, kwargs, fam in cases:
        ref = target(*[a.clone() if isinstance(a, torch.Tensor) else a for a in ins], **kwargs)
        g = torch.fx.Graph()
        phs = [g.placeholder(f"p{i}") for i in range(len(ins))]
        n = g.call_function(target, tuple(phs), dict(kwargs))
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(*ins)
        assert stats["cpu"] == [], (stats, str(target), kwargs)
        assert any(fam in s for s in stats["mlx"]), (stats, str(target), kwargs)
        got = torch.as_tensor(out)
        assert got.dtype == ref.dtype, (str(target), got.dtype, ref.dtype)
        g_np, r_np = got.float().numpy(), ref.float().numpy()
        if fam == "sgn" and torch.is_tensor(ins[0]):
            # The row's aten contract is sgn(NaN)=NaN; this torch build
            # returns 0.0 at input-NaN positions — compare the finite
            # input positions only (same quirk nan_inf_sign_family masks).
            keep = ~np.isnan(ins[0].float().numpy())
            g_np, r_np = g_np[keep], r_np[keep]
        assert np.allclose(g_np, r_np,
                           atol=1e-5, equal_nan=True), (str(target), got, ref)
    # frexp returns a tuple — compare each side
    refm, refe = torch.ops.aten.frexp.Tensor(xs)
    g = torch.fx.Graph()
    p0 = g.placeholder("p0")
    n = g.call_function(torch.ops.aten.frexp.Tensor, (p0,), {})
    g.output(n)
    gm = torch.fx.GraphModule(torch.nn.Module(), g)
    run, stats = mlx_vulkan.make_executor(gm)
    out = run(xs)
    assert stats["cpu"] == [], stats
    assert any("frexp" in s for s in stats["mlx"]), stats
    gotm, gote = torch.as_tensor(out[0]), torch.as_tensor(out[1])
    assert np.allclose(gotm.float().numpy(), refm.float().numpy(),
                       atol=1e-5), (gotm, refm)
    assert torch.equal(gote, refe), (gote, refe)
    print("test_sign_copysign_extras PASS")




def test_log_exp_extras():
    # PT-AL-g: log/exp extras — log2/log10/logit/logaddexp2/logspace/
    # exp2/square lower with fp32 parity vs torch CPU and zero CPU
    # fallback. logit's eps clamps endpoints; logaddexp2 covers the
    # +-80 magnitudes where the naive log2(2^a+2^b) overflows fp32.
    torch.manual_seed(0)
    xp = torch.tensor([1e-8, 1e-4, 0.5, 1.0, 2.0, 10.0, 1e6])
    xg = torch.tensor([-2.0, -0.5, 0.0, 0.5, 1.0, 3.0])
    xi = torch.tensor([1e-6, 0.01, 0.5, 0.99, 0.999999])
    xc = torch.tensor([0.0, 1e-4, 0.5, 0.9999, 1.0])
    a2 = torch.tensor([-80.0, -10.0, 0.0, 1.0, 10.0, 80.0])
    b2 = torch.tensor([-80.0, -5.0, 0.5, 2.0, -10.0, 80.0])
    xe = torch.tensor([-20.0, -2.0, -0.5, 0.0, 0.5, 1.0, 10.0, 20.0])
    cases = [
        (torch.ops.aten.log2.default, (xp,), {}, "log2"),
        (torch.ops.aten.log2_.default, (xp,), {}, "log2"),
        (torch.ops.aten.log10.default, (xp,), {}, "log10"),
        (torch.ops.aten.log10_.default, (xp,), {}, "log10"),
        (torch.ops.aten.square.default, (xg,), {}, "square"),
        (torch.ops.aten.square_.default, (xg,), {}, "square"),
        (torch.ops.aten.logit.default, (xi,), {}, "logit"),
        (torch.ops.aten.logit.default, (xc,), {"eps": 1e-3}, "logit"),
        (torch.ops.aten.logit_.default, (xc,), {"eps": 1e-3}, "logit"),
        (torch.ops.aten.logaddexp2.default, (a2, b2), {}, "logaddexp2"),
        (torch.ops.aten.exp2.default, (xe,), {}, "exp2"),
        (torch.ops.aten.exp2_.default, (xe,), {}, "exp2"),
        (torch.ops.aten.logspace.default, (0.0, 2.0, 5), {}, "logspace"),
        (torch.ops.aten.logspace.default, (0.0, 4.0, 5),
         {"base": 2.0}, "logspace"),
        (torch.ops.aten.log2.default, (xp.bfloat16(),), {}, "log2"),
        (torch.ops.aten.exp2.default, (xe.bfloat16(),), {}, "exp2"),
        (torch.ops.aten.logit.default, (xi.bfloat16(),),
         {"eps": 1e-3}, "logit"),
    ]
    for target, ins, kwargs, fam in cases:
        ref = target(*[a.clone() if isinstance(a, torch.Tensor) else a
                       for a in ins], **kwargs)
        g = torch.fx.Graph()
        phs = [g.placeholder(f"p{i}") for i in range(len(ins))]
        n = g.call_function(target, tuple(phs), dict(kwargs))
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(*ins)
        assert stats["cpu"] == [], (stats, str(target), kwargs)
        assert any(fam in s for s in stats["mlx"]), (stats, str(target), kwargs)
        got = torch.as_tensor(out)
        tol = 2e-2 if getattr(ins[0], "dtype", None) == torch.bfloat16 else 1e-5
        assert np.allclose(got.float().numpy(), ref.float().numpy(), atol=tol), (
            str(target), got, ref)

    # logspace honors dtype= through _MX_DT instead of swallowing it in
    # **k: float64 takes the repo's f64 -> f32 convention, and int64
    # truncates like any aten float -> int cast
    for dt, exp_dt in ((torch.float64, torch.float32),
                       (torch.int64, torch.int64)):
        s, e, n = (0.0, 1.0, 3) if dt == torch.int64 else (0.0, 3.0, 4)
        ref = torch.ops.aten.logspace.default(s, e, n, dtype=dt)
        g = torch.fx.Graph()
        phs = [g.placeholder(f"p{i}") for i in range(3)]
        node = g.call_function(torch.ops.aten.logspace.default, tuple(phs),
                               {"dtype": dt})
        g.output(node)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(s, e, n)
        assert stats["cpu"] == [], (stats, dt)
        got = torch.as_tensor(out)
        assert got.dtype == exp_dt, (got.dtype, exp_dt, dt)
        assert np.allclose(got.float().numpy(), ref.float().numpy(),
                           atol=1e-5), (dt, got, ref)
    print("test_log_exp_extras PASS")


def test_flip_rot90():
    # PT-Q11: aten.flip(self, int[] dims) reverses along each listed dim;
    # aten.rot90(self, int k=1, int[] dims=[0,1]) is the ATen
    # flip/transpose decomposition per quarter-turn. Both are view-level
    # permutes — the lowered path must stay on mx with zero CPU fallback.
    torch.manual_seed(0)
    x2 = torch.randn(3, 5)
    x3 = torch.randn(2, 3, 4)
    cases = [
        (torch.ops.aten.flip.default, (x2,), {"dims": [0]}, "flip"),
        (torch.ops.aten.flip.default, (x2,), {"dims": [1]}, "flip"),
        (torch.ops.aten.flip.default, (x2,), {"dims": [0, 1]}, "flip"),
        (torch.ops.aten.flip.default, (x2,), {"dims": [-1]}, "flip"),
        (torch.ops.aten.flip.default, (x3,), {"dims": [0, 2]}, "flip"),
        (torch.ops.aten.flip.default, (x2.bfloat16(),), {"dims": [1]}, "flip"),
        (torch.ops.aten.rot90.default, (x2,), {"k": 1}, "rot90"),
        (torch.ops.aten.rot90.default, (x2,), {"k": 2}, "rot90"),
        (torch.ops.aten.rot90.default, (x2,), {"k": 3}, "rot90"),
        (torch.ops.aten.rot90.default, (x2,), {"k": 4}, "rot90"),
        (torch.ops.aten.rot90.default, (x2,), {"k": -1}, "rot90"),
        (torch.ops.aten.rot90.default, (x3,), {"k": 1, "dims": [1, 2]}, "rot90"),
        (torch.ops.aten.rot90.default, (x3,), {"k": 2, "dims": [0, 2]}, "rot90"),
        (torch.ops.aten.rot90.default, (x3,), {"k": 3, "dims": [-1, -2]}, "rot90"),
        (torch.ops.aten.rot90.default, (x2.bfloat16(),), {"k": 1}, "rot90"),
    ]
    for target, ins, kwargs, fam in cases:
        ref = target(*[a.clone() if isinstance(a, torch.Tensor) else a for a in ins], **kwargs)
        g = torch.fx.Graph()
        phs = [g.placeholder(f"p{i}") for i in range(len(ins))]
        n = g.call_function(target, tuple(phs), dict(kwargs))
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(*ins)
        assert stats["cpu"] == [], (stats, str(target), kwargs)
        assert any(fam in s for s in stats["mlx"]), (stats, str(target), kwargs)
        got = torch.as_tensor(out)
        tol = 2e-2 if ins[0].dtype == torch.bfloat16 else 1e-5
        assert np.allclose(got.float().numpy(), ref.float().numpy(), atol=tol), (
            str(target), kwargs, got, ref)
    print("test_flip_rot90 PASS")

def test_inplace_sweep():
    # aten `foo_` in-place aliases lowered through _INPLACE_SPECS: the
    # returned tensor is the mutated self, and a later consumer of the
    # same placeholder must see the mutated value.
    def run_fx(target, args, kwargs, *ins):
        g = torch.fx.Graph()
        phs = [g.placeholder(f"p{i}") for i in range(len(ins))]
        n = g.call_function(target, tuple(phs), dict(kwargs))
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(*[a.clone() for a in ins])
        assert stats["cpu"] == [], (stats, str(target))
        ref_ins = [a.clone() for a in ins]
        ref = target(*ref_ins, **kwargs)
        got = torch.as_tensor(out)
        assert got.shape == ref.shape and got.dtype == ref.dtype, (
            str(target), got.shape, got.dtype, ref.shape, ref.dtype)
        assert np.allclose(got.float().numpy(), ref.float().numpy(),
                           atol=1e-5), (str(target), got, ref)

    A = torch.ops.aten
    x = torch.randn(3, 4, dtype=torch.float32)
    xb = torch.randn(2, 3, 4, dtype=torch.float32)
    pos = torch.rand(3, 4, dtype=torch.float32) + 0.5
    run_fx(A.cos_.default, (), {}, x)
    run_fx(A.sin_.default, (), {}, x)
    run_fx(A.negative_.default, (), {}, x)
    run_fx(A.gelu_.default, (), {}, x)
    run_fx(A.gelu_.default, (), {"approximate": "tanh"}, x)
    run_fx(A.mish_.default, (), {}, x)
    run_fx(A.silu_.default, (), {}, x)
    run_fx(A.cumsum_.default, (), {"dim": 1}, x)
    run_fx(A.tril_.default, (), {"diagonal": 1}, x)
    run_fx(A.triu_.default, (), {"diagonal": -1}, x)
    run_fx(A.unsqueeze_.default, (), {"dim": 1}, x)
    run_fx(A.div_.Tensor, (), {}, x, pos)
    run_fx(A.true_divide_.Tensor, (), {}, x, pos)
    run_fx(A.floor_divide_.Tensor, (), {}, x, pos)
    run_fx(A.ne_.Tensor, (), {}, x, torch.randn(3, 4))
    # comparison in-place keeps the destination dtype (bool -> 0.0/1.0)
    ref = x.clone(); r = ref.ne_(torch.zeros(3, 4))
    assert r.dtype == torch.float32
    m1 = torch.randn(3, 4); m2 = torch.randn(4, 5)
    run_fx(A.addmm_.default, (), {"beta": 0.5, "alpha": 2.0},
           torch.randn(3, 5), m1, m2)
    run_fx(A.baddbmm_.default, (), {"beta": 0.0},
           torch.randn(2, 3, 5), xb, torch.randn(2, 4, 5))
    run_fx(A.addbmm_.default, (), {}, torch.randn(3, 5), xb,
           torch.randn(2, 4, 5))
    run_fx(A.addmv_.default, (), {"alpha": -1.0}, torch.randn(3),
           torch.randn(3, 4), torch.randn(4))
    run_fx(A.addcmul_.default, (), {"value": 0.5}, x, pos, pos)
    run_fx(A.addcdiv_.default, (), {"value": 2.0}, x, x, pos)

    # mutation must be visible to later consumers of the placeholder
    g = torch.fx.Graph()
    p = g.placeholder("x")
    g.call_function(A.sin_.default, (p,))
    m = g.call_function(A.mul_.Scalar if False else A.mul.Scalar, (p, 2))
    g.output(m)
    gm = torch.fx.GraphModule(torch.nn.Module(), g)
    run, stats = mlx_vulkan.make_executor(gm)
    xx = torch.randn(5)
    out = run(xx.clone())
    assert stats["cpu"] == [], stats
    ref = xx.clone(); ref.sin_(); ref = ref * 2
    assert np.allclose(torch.as_tensor(out).numpy(), ref.numpy(), atol=1e-6)

    # unsqueeze_ shape change must reach later consumers
    g = torch.fx.Graph()
    p = g.placeholder("x")
    u = g.call_function(A.unsqueeze_.default, (p, 0))
    m2n = g.call_function(A.sum.dim_IntList, (p, [0]))
    g.output(m2n)
    gm = torch.fx.GraphModule(torch.nn.Module(), g)
    run, stats = mlx_vulkan.make_executor(gm)
    xx = torch.randn(3, 4)
    out = run(xx.clone())
    assert stats["cpu"] == [], stats
    ref = xx.clone(); ref.unsqueeze_(0); ref = ref.sum(dim=0)
    assert np.allclose(torch.as_tensor(out).numpy(), ref.numpy(), atol=1e-6)
    print("test_inplace_sweep PASS")

def test_order_stats():
    # piece 15: order-stats/set family — sort/median/nanmedian/aminmax,
    # cummax/cummin (tie-late indices), cumprod/logcumsumexp, searchsorted,
    # bucketize, unique_consecutive. Executor parity vs torch CPU, no fallback.
    rng = np.random.RandomState(0)

    def run_aten(target, args, kwargs=None):
        kwargs = kwargs or {}
        ins = [a for a in list(args) + list(kwargs.values()) if torch.is_tensor(a)]
        g = torch.fx.Graph()
        phs = [g.placeholder(f"p{i}") for i in range(len(ins))]
        it = iter(phs)
        n = g.call_function(target,
                            tuple(next(it) if torch.is_tensor(a) else a for a in args),
                            {k: next(it) if torch.is_tensor(v) else v for k, v in kwargs.items()})
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(*ins)
        assert stats["cpu"] == [], (stats, target)
        return out

    def close(out, ref, name="", tol=1e-6, exact=None):
        outs = out if isinstance(out, (tuple, list)) else (out,)
        refs = ref if isinstance(ref, (tuple, list)) else (ref,)
        assert len(outs) == len(refs), (name, len(outs), len(refs))
        for i, (o, r) in enumerate(zip(outs, refs)):
            on, rn = np.array(o), r.numpy()
            if exact and i in exact:
                assert np.array_equal(on.astype(np.int64), rn.astype(np.int64)), (name, i, on, rn)
            else:
                assert np.allclose(on, rn.astype(on.dtype), atol=tol), (name, i, on, rn)

    # distinct values -> unique argsort, exact index parity
    x = torch.tensor(rng.randn(3, 7).astype(np.float32))
    close(run_aten(torch.ops.aten.sort.default, (x,)),
          torch.ops.aten.sort(x), name="sort", exact={1})
    close(run_aten(torch.ops.aten.sort.default, (x,), {"dim": 0, "descending": True}),
          torch.ops.aten.sort(x, dim=0, descending=True), name="sort desc", exact={1})
    close(run_aten(torch.ops.aten.sort.stable, (x,), {"stable": True, "dim": 1}),
          torch.ops.aten.sort.stable(x, stable=True, dim=1), name="sort.stable", exact={1})

    # median: values exact, indices must point at a position holding the value
    mv, mi = run_aten(torch.ops.aten.median.dim, (x,), {"dim": 1})
    tv, ti = torch.median(x, dim=1)
    assert np.allclose(np.array(mv), tv.numpy()), "median dim values"
    picked = x.numpy()[np.arange(x.shape[0]), np.array(mi)]
    assert np.allclose(picked, tv.numpy()), "median idx"
    close(run_aten(torch.ops.aten.median.default, (x,)),
          torch.ops.aten.median(x), name="median flat")
    xn = x.clone(); xn[0, 2] = float("nan"); xn[1, :] = float("nan")
    nv, ni = run_aten(torch.ops.aten.nanmedian.dim, (xn,), {"dim": 1})
    tvn, tin = torch.nanmedian(xn, dim=1)
    assert np.allclose(np.array(nv), tvn.numpy(), equal_nan=True), "nanmedian values"
    close(run_aten(torch.ops.aten.nanmedian.default, (xn,)),
          torch.ops.aten.nanmedian(xn), name="nanmedian flat")

    close(run_aten(torch.ops.aten.aminmax.default, (x,)),
          torch.ops.aten.aminmax(x), name="aminmax flat")
    close(run_aten(torch.ops.aten.aminmax.default, (x,), {"dim": 1, "keepdim": True}),
          torch.ops.aten.aminmax(x, dim=1, keepdim=True), name="aminmax dim")

    # cummax/cummin: duplicate-heavy input to pin the tie-late index contract
    xd = torch.tensor([[3., 1., 2., 1., 3., 0., 3.]], dtype=torch.float32)
    close(run_aten(torch.ops.aten.cummax.default, (xd,), {"dim": 1}),
          torch.ops.aten.cummax(xd, 1), name="cummax", exact={1})
    close(run_aten(torch.ops.aten.cummin.default, (xd,), {"dim": 1}),
          torch.ops.aten.cummin(xd, 1), name="cummin", exact={1})

    close(run_aten(torch.ops.aten.cumprod.default, (x,), {"dim": 1}),
          torch.ops.aten.cumprod(x, 1), name="cumprod")
    close(run_aten(torch.ops.aten.logcumsumexp.default, (x,), {"dim": 1}),
          torch.ops.aten.logcumsumexp(x, 1), name="logcumsumexp")

    # Q-12: reverse scanned reductions via flip+scan+flip - the in-model
    # composition for right-to-left scans. Each leg scans the flipped input
    # through the same forward kernel (no CPU fallback) and must land
    # exactly on numpy's independent reverse accumulation read back.
    xr = torch.tensor(rng.randn(3, 7).astype(np.float32))
    rev_refs = {
        "cumsum": lambda t: np.cumsum(t[:, ::-1], axis=-1)[:, ::-1],
        "cumprod": lambda t: np.cumprod(t[:, ::-1], axis=-1)[:, ::-1],
    }
    for name, aten_op in [("cumsum", torch.ops.aten.cumsum.default),
                          ("cumprod", torch.ops.aten.cumprod.default)]:
        flipped = torch.flip(xr, [1])
        got = run_aten(aten_op, (flipped,), {"dim": 1})
        back = torch.flip(torch.from_numpy(np.array(got)), [1])
        assert np.allclose(back.numpy(), rev_refs[name](xr.numpy()),
                           atol=1e-5), name
    # cummax/cummin reverse: values exact vs numpy's reverse accumulate; the
    # returned index must point at a position within the scanned suffix that
    # holds the returned value (the contract torch pins for cum indices).
    for name, scan_fn, red in [("cummax", mx.cummax, np.maximum),
                               ("cummin", mx.cummin, np.minimum)]:
        flipped = torch.flip(xr, [1])
        vals, idxs = run_aten(getattr(torch.ops.aten, name).default,
                              (flipped,), {"dim": 1})
        vb = torch.flip(torch.from_numpy(np.array(vals)), [1]).numpy()
        # the scan ran on the flipped input: its index tensor is the flipped-
        # coords position sequence. Original position for output i is
        # (n - 1) - idx_flipped[n - 1 - i] - reverse the sequence AND map.
        n = xr.shape[1]
        ib = (n - 1) - np.array(idxs).astype(np.int64)[:, ::-1]
        acc = np.maximum.accumulate(xr.numpy()[:, ::-1], axis=-1)[:, ::-1] \
            if name == "cummax" \
            else np.minimum.accumulate(xr.numpy()[:, ::-1], axis=-1)[:, ::-1]
        assert np.allclose(vb, red(acc, xr.numpy()), atol=1e-5), name
        held = np.take_along_axis(xr.numpy(), ib, axis=-1)
        assert np.allclose(held, vb, atol=1e-5), (name, "idx holds value")
    print("reverse flip+scan PASS")

    seq = torch.tensor([1., 2., 3., 3., 5.])
    vals = torch.tensor([0., 1., 1.5, 3., 9.])
    close(run_aten(torch.ops.aten.searchsorted.Tensor, (seq, vals), {}),
          torch.ops.aten.searchsorted(seq, vals), name="searchsorted", exact={0})
    close(run_aten(torch.ops.aten.searchsorted.Tensor, (seq, vals), {"right": True}),
          torch.ops.aten.searchsorted(seq, vals, right=True), name="searchsorted right", exact={0})
    close(run_aten(torch.ops.aten.searchsorted.Tensor, (seq, vals), {"out_int32": True}),
          torch.ops.aten.searchsorted(seq, vals, out_int32=True), name="searchsorted i32", exact={0})
    sorter = torch.argsort(torch.tensor([3., 1., 2., 5., 3.]))
    seq2 = torch.tensor([3., 1., 2., 5., 3.])
    close(run_aten(torch.ops.aten.searchsorted.Tensor, (seq2, vals), {"sorter": sorter}),
          torch.ops.aten.searchsorted(seq2, vals, sorter=sorter), name="searchsorted sorter", exact={0})
    close(run_aten(torch.ops.aten.bucketize.Tensor, (vals, seq), {}),
          torch.ops.aten.bucketize(vals, seq), name="bucketize", exact={0})
    close(run_aten(torch.ops.aten.bucketize.Tensor, (vals, seq), {"right": True}),
          torch.ops.aten.bucketize(vals, seq, right=True), name="bucketize right", exact={0})

    xu = torch.tensor([3., 3., 1., 1., 1., 2., 3., 3.])
    close(run_aten(torch.ops.aten.unique_consecutive.default, (xu,),
                   {"return_inverse": True, "return_counts": True}),
          torch.ops.aten.unique_consecutive(xu, return_inverse=True, return_counts=True),
          name="unique_consecutive", exact={0, 1, 2})
    m2 = torch.tensor([[1., 2.], [1., 2.], [5., 6.], [1., 2.]])
    close(run_aten(torch.ops.aten.unique_consecutive.default, (m2,),
                   {"return_inverse": True, "dim": 0}),
          torch.ops.aten.unique_consecutive(m2, return_inverse=True, dim=0),
          name="unique_consecutive dim", exact={0, 1})

    # Q-53 ordering: _unique/_unique2 sort the flattened input and return
    # EMPTY int64 extras for unrequested flags; `sorted` is a no-op at
    # aten level (values stay ordered either way).
    for ri, rc in [(False, False), (True, False), (False, True), (True, True)]:
        close(run_aten(torch.ops.aten._unique2.default, (xu,),
                       {"sorted": True, "return_inverse": ri, "return_counts": rc}),
              torch.ops.aten._unique2(xu, sorted=True, return_inverse=ri,
                                      return_counts=rc),
              name=f"_unique2 ri={ri} rc={rc}", exact={0, 1, 2})
    close(run_aten(torch.ops.aten._unique2.default, (xu,), {"sorted": False,
                   "return_inverse": True, "return_counts": True}),
          torch.ops.aten._unique2(xu, sorted=False, return_inverse=True,
                                  return_counts=True),
          name="_unique2 sorted=F", exact={0, 1, 2})
    close(run_aten(torch.ops.aten._unique.default, (xu,), {"return_inverse": True}),
          torch.ops.aten._unique(xu, return_inverse=True), name="_unique",
          exact={0, 1})
    close(run_aten(torch.ops.aten._unique.default, (xu,), {}),
          torch.ops.aten._unique(xu), name="_unique bare", exact={0, 1})
    # unrequested extras are empty int64, not populated tensors
    out = run_aten(torch.ops.aten.unique_consecutive.default, (xu,), {})
    ref = torch.ops.aten.unique_consecutive(xu)
    for i in range(3):
        on, rn = np.array(out[i]), ref[i].numpy()
        assert on.shape == rn.shape and np.array_equal(on.astype(np.int64), rn.astype(np.int64)), \
            ("unique_consecutive bare", i, on, rn)
        exp_dt = np.int64 if i else rn.dtype
        assert on.dtype == exp_dt, ("unique_consecutive bare dtype", i, on.dtype, exp_dt)
    # unique_dim sorts rows even when sorted=False (aten ignores the flag)
    close(run_aten(torch.ops.aten.unique_dim.default, (m2,),
                   {"dim": 0, "sorted": False, "return_inverse": True,
                    "return_counts": True}),
          torch.ops.aten.unique_dim(m2, dim=0, sorted=False, return_inverse=True,
                                    return_counts=True),
          name="unique_dim sorted=F", exact={0, 1, 2})
    # nonzero/nonzero_numpy emit int64 coords in row-major flat order
    nzw = torch.tensor([[0., 5., 0.], [7., 0., 9.]])
    nz_out = run_aten(torch.ops.aten.nonzero.default, (nzw,), {})
    assert np.array(nz_out).dtype == np.int64 and \
        np.array_equal(np.array(nz_out), torch.nonzero(nzw).numpy()), np.array(nz_out)
    npz = run_aten(torch.ops.aten.nonzero_numpy.default, (nzw,), {})
    ref = torch.nonzero(nzw, as_tuple=True)
    for i in range(2):
        assert np.array(npz[i]).dtype == np.int64 and \
            np.array_equal(np.array(npz[i]), ref[i].numpy()), (i, np.array(npz[i]))
    # masked_select gathers in row-major flat order
    ms = run_aten(torch.ops.aten.masked_select.default,
                  (torch.tensor([[5., 1.], [9., 3.]]),
                   torch.tensor([[True, True], [False, True]])), {})
    assert np.array_equal(np.array(ms), np.array([5., 1., 3.])), np.array(ms)
    print("test_order_stats PASS")


def test_linalg_extras():
    # piece 14: the linalg family — thin mx.linalg wraps plus composed
    # ops (lu_unpack/lu_solve pivot replay, matrix_exp scaling-squaring,
    # pinv rcond, unitriangular diag forcing, householder products).
    rng = np.random.RandomState(0)

    def run_aten(target, args, kwargs=None):
        kwargs = kwargs or {}
        ins = [a for a in list(args) + list(kwargs.values()) if torch.is_tensor(a)]
        g = torch.fx.Graph()
        phs = [g.placeholder(f"p{i}") for i in range(len(ins))]
        it = iter(phs)

        def wire(v):
            return next(it) if torch.is_tensor(v) else v

        n = g.call_function(target, tuple(wire(a) for a in args),
                            {k: wire(v) for k, v in kwargs.items()})
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(*ins)
        assert stats["cpu"] == [], (stats, target)
        return out

    def refnum(t):
        t = t.resolve_conj() if t.is_conj() else t
        return t.float().numpy()

    def close(out, ref, tol=2e-4, name=""):
        outs = out if isinstance(out, (tuple, list)) else (out,)
        refs = ref if isinstance(ref, (tuple, list)) else (ref,)
        assert len(outs) == len(refs), (name, len(outs), len(refs))
        for o, r in zip(outs, refs):
            rn = refnum(r)
            on = np.array(o).astype(rn.dtype) if rn.dtype == np.float64 else np.array(o)
            assert np.allclose(on, rn.astype(on.dtype), atol=tol), (name, on, rn)

    def spd(n, seed=0):
        m = rng.randn(n, n).astype(np.float32)
        return torch.tensor(m @ m.T + np.eye(n, dtype=np.float32))

    a34 = torch.tensor(rng.randn(3, 4).astype(np.float32))
    a53 = torch.tensor(rng.randn(5, 3).astype(np.float32))
    a44 = torch.tensor(rng.randn(4, 4).astype(np.float32))
    sym = torch.tensor((lambda m: m @ m.T + np.eye(4, dtype=np.float32))(
        rng.randn(4, 4).astype(np.float32)))

    # --- factorizations -------------------------------------------------
    close(run_aten(torch.ops.aten.linalg_qr.default, (a53,), {"mode": "reduced"}),
          torch.ops.aten.linalg_qr(a53, "reduced"), name="qr reduced")
    qr_r = run_aten(torch.ops.aten.linalg_qr.default, (a53,), {"mode": "r"})
    assert np.allclose(np.array(qr_r[1]), torch.ops.aten.linalg_qr(a53, "r")[1].numpy(), atol=1e-5)
    assert np.array(qr_r[0]).size == 0  # torch mode="r" returns an empty Q
    close(run_aten(torch.ops.aten.linalg_qr.default, (a34,), {"mode": "complete"}),
          torch.ops.aten.linalg_qr(a34, "complete"), name="qr complete wide")
    p, l, u = run_aten(torch.ops.aten.linalg_lu.default, (a44,))
    pt, lt, ut = torch.ops.aten.linalg_lu(a44)
    close((p, l, u), (pt, lt, ut), name="linalg_lu")
    lu, piv, info = run_aten(torch.ops.aten.linalg_lu_factor_ex.default, (a44,))
    lut, pivt, infot = torch.ops.aten.linalg_lu_factor_ex(a44)
    assert np.array_equal(np.array(lu), lut.numpy()), "lu_factor LU"
    assert np.array_equal(np.array(piv).astype(np.int64), pivt.numpy()), "lu_factor pivots"
    assert np.array_equal(np.array(info), infot.numpy()), "lu_factor info"
    # lu_unpack on the torch-produced factors
    pl, ll, ul = run_aten(torch.ops.aten.lu_unpack.default, (lut, pivt))
    plt, llt, ult = torch.ops.aten.lu_unpack(lut, pivt)
    close((pl, ll, ul), (plt, llt, ult), name="lu_unpack")
    close(run_aten(torch.ops.aten.linalg_inv_ex.default, (a44,)),
          torch.ops.aten.linalg_inv_ex(a44), name="inv_ex")
    w, v = run_aten(torch.ops.aten.linalg_eig.default, (a44,))
    wt, vt = torch.ops.aten.linalg_eig(a44)
    assert np.allclose(np.sort_complex(np.array(w).astype(np.complex128)),
                       np.sort_complex(wt.numpy()), atol=1e-3), "eig w"
    av = np.array(a44) @ np.array(v)
    assert np.allclose(av, np.array(v) * np.array(w)[None, :], atol=1e-4), "eig Av=wv"
    wv = run_aten(torch.ops.aten.linalg_eigvals.default, (a44,))
    assert np.allclose(np.sort_complex(np.array(wv).astype(np.complex128)),
                       np.sort_complex(torch.ops.aten.linalg_eigvals(a44).numpy()),
                       atol=1e-3), "eigvals"
    ew, ev = run_aten(torch.ops.aten.linalg_eigh.default, (sym,))
    ewt, evt = torch.ops.aten.linalg_eigh(sym)
    assert np.allclose(np.array(ew), ewt.numpy(), atol=1e-4), "eigh w"
    eu, _ = run_aten(torch.ops.aten.linalg_eigh.default, (sym,), {"UPLO": "U"})
    assert np.allclose(np.array(eu), torch.ops.aten.linalg_eigh(sym, UPLO="U")[0].numpy(),
                       atol=1e-4), "eigh UPLO=U w"
    close(run_aten(torch.ops.aten.linalg_eigvalsh.default, (sym,)),
          torch.ops.aten.linalg_eigvalsh(sym), name="eigvalsh")
    us, ss, vs = run_aten(torch.ops.aten.svd.default, (a53,))
    ust, sst, vst = torch.ops.aten.svd(a53)
    assert np.allclose(np.array(ss), sst.numpy(), atol=1e-5), "svd S"
    recon = np.array(us) @ np.diag(np.array(ss)) @ np.array(vs)
    assert np.allclose(recon, np.array(a53), atol=1e-4), "svd recon"
    usf, ssf, vsf = run_aten(torch.ops.aten.svd.default, (a53,), {"some": False})
    assert tuple(np.array(usf).shape) == tuple(torch.ops.aten.svd(a53, some=False)[0].shape)
    close(run_aten(torch.ops.aten.linalg_slogdet.default, (a44,)),
          torch.ops.aten.linalg_slogdet(a44), name="slogdet")
    close(run_aten(torch.ops.aten.det.default, (a44,)),
          torch.ops.aten.det(a44), name="det")
    close(run_aten(torch.ops.aten.linalg_det.default, (a44,)),
          torch.ops.aten.linalg_det(a44), name="linalg_det")
    close(run_aten(torch.ops.aten.linalg_inv.default, (a44,)),
          torch.ops.aten.linalg_inv(a44), name="linalg_inv")

    # --- solves ---------------------------------------------------------
    b43 = torch.tensor(rng.randn(4, 2).astype(np.float32))
    b42 = torch.tensor(rng.randn(4, 2).astype(np.float32))
    close(run_aten(torch.ops.aten.linalg_solve.default, (a44, b43)),
          torch.ops.aten.linalg_solve(a44, b43), name="solve")
    b24 = torch.tensor(rng.randn(2, 4).astype(np.float32))
    close(run_aten(torch.ops.aten.linalg_solve.default, (a44, b24), {"left": False}),
          torch.ops.aten.linalg_solve(a44, b24, left=False), name="solve left=False")
    close(run_aten(torch.ops.aten.linalg_solve_ex.default, (a44, b43)),
          torch.ops.aten.linalg_solve_ex(a44, b43), name="solve_ex")
    upper = torch.tensor(np.triu(rng.randn(4, 4)) + 4 * np.eye(4), dtype=torch.float32)
    close(run_aten(torch.ops.aten.linalg_solve_triangular.default, (upper, b43),
                   {"upper": True}),
          torch.ops.aten.linalg_solve_triangular(upper, b43, upper=True), name="tri upper")
    close(run_aten(torch.ops.aten.linalg_solve_triangular.default, (upper, b42.T),
                   {"upper": True, "left": False}),
          torch.ops.aten.linalg_solve_triangular(upper, b42.T, upper=True, left=False),
          name="tri left=False")
    close(run_aten(torch.ops.aten.linalg_solve_triangular.default, (upper, b43),
                   {"upper": True, "unitriangular": True}),
          torch.ops.aten.linalg_solve_triangular(upper, b43, upper=True, unitriangular=True),
          name="tri unit")
    ts = run_aten(torch.ops.aten.triangular_solve.default, (b43, upper))
    tst = torch.ops.aten.triangular_solve(b43, upper)
    close(ts, tst, name="triangular_solve")
    xlu = run_aten(torch.ops.aten.lu_solve.default, (b43, lut, pivt))
    xlut = torch.ops.aten.lu_solve(b43, lut, pivt)
    close(xlu, xlut, name="lu_solve")
    c44 = torch.linalg.cholesky(sym)
    close(run_aten(torch.ops.aten.linalg_cholesky.default, (sym,)),
          torch.ops.aten.linalg_cholesky(sym), name="linalg_cholesky")
    close(run_aten(torch.ops.aten.linalg_cholesky_ex.default, (sym,), {"upper": True}),
          torch.ops.aten.linalg_cholesky_ex(sym, upper=True), name="cholesky_ex")
    close(run_aten(torch.ops.aten.cholesky_solve.default, (b43, c44)),
          torch.ops.aten.cholesky_solve(b43, c44), name="cholesky_solve")
    close(run_aten(torch.ops.aten.cholesky_inverse.default, (c44,)),
          torch.ops.aten.cholesky_inverse(c44), name="cholesky_inverse")

    # --- products / ranks / misc ---------------------------------------
    close(run_aten(torch.ops.aten.matrix_power.default, (a44,), {"n": 3}),
          torch.ops.aten.matrix_power(a44, 3), name="matpow3")
    close(run_aten(torch.ops.aten.matrix_power.default, (a44,), {"n": -2}),
          torch.ops.aten.matrix_power(a44, -2), name="matpow-2")
    close(run_aten(torch.ops.aten.matrix_power.default, (a44,), {"n": 0}),
          torch.ops.aten.matrix_power(a44, 0), name="matpow0")
    close(run_aten(torch.ops.aten.linalg_matrix_exp.default, (a44 * 0.3,)),
          torch.ops.aten.linalg_matrix_exp(a44 * 0.3), tol=1e-4, name="matrix_exp")
    cx = torch.tensor(rng.randn(2, 3).astype(np.float32))
    cy = torch.tensor(rng.randn(2, 3).astype(np.float32))
    close(run_aten(torch.ops.aten.linalg_cross.default, (cx, cy), {"dim": -1}),
          torch.ops.aten.linalg_cross(cx, cy, dim=-1), name="cross")
    h, tau = torch.ops.aten.geqrf.default(a53)
    close(run_aten(torch.ops.aten.linalg_householder_product.default, (h, tau)),
          torch.ops.aten.linalg_householder_product(h, tau), name="householder")
    c52 = torch.tensor(rng.randn(5, 2).astype(np.float32))
    close(run_aten(torch.ops.aten.ormqr.default, (h, tau, c52), {"left": True}),
          torch.ops.aten.ormqr(h, tau, c52, True), name="ormqr left")
    close(run_aten(torch.ops.aten.ormqr.default, (h, tau, c52),
                   {"left": True, "transpose": True}),
          torch.ops.aten.ormqr(h, tau, c52, True, True), name="ormqr T")
    close(run_aten(torch.ops.aten.trace.default, (a44,)),
          torch.ops.aten.trace(a44), name="trace")
    close(run_aten(torch.ops.aten.renorm.default, (a53,),
                   {"p": 2.0, "dim": 1, "maxnorm": 0.5}),
          torch.ops.aten.renorm(a53, 2.0, 1, 0.5), name="renorm")
    close(run_aten(torch.ops.aten.linalg_pinv.default, (a34,), {"rcond": 1e-7}),
          torch.ops.aten.linalg_pinv(a34, 1e-7), tol=1e-4, name="pinv")
    close(run_aten(torch.ops.aten.linalg_pinv.default, (sym,),
                   {"rcond": 1e-7, "hermitian": True}),
          torch.ops.aten.linalg_pinv(sym, 1e-7, True), tol=1e-4, name="pinv herm")
    close(run_aten(torch.ops.aten.linalg_matrix_rank.default, (a34,), {"tol": 0.1}),
          torch.ops.aten.linalg_matrix_rank(a34, 0.1), name="matrix_rank")

    # --- failure contracts: singular / non-PD inputs (torch raises or
    # reports info>0; the lowering must not return silent garbage) ------
    sing = torch.tensor([[1., 2.], [2., 4.]])
    for target, args in [
        (torch.ops.aten.linalg_inv.default, (sing,)),
        (torch.ops.aten.linalg_cholesky.default,
         (torch.tensor([[1., 2.], [2., 1.]]),)),
        (torch.ops.aten.linalg_solve.default, (sing, torch.eye(2))),
    ]:
        try:
            run_aten(target, args)
            assert False, f"{target} on bad input did not raise"
        except AssertionError:
            raise
        except Exception:
            pass  # torch's LinAlgError/RuntimeError via the CPU fallback
    for target, args, want in [
        (torch.ops.aten.linalg_inv_ex.default, (sing,), 2),
        (torch.ops.aten.linalg_cholesky_ex.default,
         (torch.tensor([[1., 2.], [2., 1.]]),), 2),
        (torch.ops.aten.linalg_solve_ex.default, (sing, torch.eye(2)), 2),
    ]:
        _out, info = run_aten(target, args)
        ti = target(*args)[-1]
        assert int(np.array(info)) == want == int(ti), (target, np.array(info), ti)
    # per-matrix rcond cutoff in pinv (batch with very different scales)
    bpin = torch.stack([torch.diag(torch.tensor([1., 1e-3])),
                        torch.diag(torch.tensor([1e3, 1.]))])
    close(run_aten(torch.ops.aten.linalg_pinv.default, (bpin,), {"rcond": 1e-2}),
          torch.ops.aten.linalg_pinv(bpin, 1e-2), name="pinv batched rcond")
    close(run_aten(torch.ops.aten.linalg_pinv.default, (bpin,),
                   {"rcond": 1e-2, "hermitian": True}),
          torch.ops.aten.linalg_pinv(bpin, 1e-2, True), name="pinv batched herm")
    print("test_linalg_extras PASS")
def test_loss_extras():
    # PT-AL-loss: elementwise/margin losses; mean divides by numel even
    # when weighted (verified vs aten), reductions 0/1/2 = none/mean/sum.
    torch.manual_seed(0)
    x = torch.rand(4, 3) * 0.8 + 0.1
    t01 = (torch.rand(4, 3) > 0.5).float()
    pm = torch.tensor([[-1., 1., -1.], [1., 1., -1.], [-1., -1., 1.], [1., -1., 1.]])
    xd = torch.randn(4, 3)
    cases = [
        (torch.ops.aten.binary_cross_entropy.default, (x, t01), {"reduction": 1}, "binary_cross_entropy"),
        (torch.ops.aten.binary_cross_entropy.default, (x, t01), {"reduction": 0}, "binary_cross_entropy"),
        (torch.ops.aten.binary_cross_entropy.default, (x, t01), {"weight": torch.rand(4, 3), "reduction": 2}, "binary_cross_entropy"),
        (torch.ops.aten.binary_cross_entropy_with_logits.default, (xd, t01), {"reduction": 1}, "binary_cross_entropy_with_logits"),
        (torch.ops.aten.binary_cross_entropy_with_logits.default, (xd, t01), {"pos_weight": torch.full((3,), 3.0), "reduction": 1}, "binary_cross_entropy_with_logits"),
        (torch.ops.aten.binary_cross_entropy_with_logits.default, (xd, t01), {"weight": torch.rand(4, 3), "reduction": 2}, "binary_cross_entropy_with_logits"),
        (torch.ops.aten.huber_loss.default, (xd, torch.randn(4, 3)), {"reduction": 1, "delta": 0.5}, "huber_loss"),
        (torch.ops.aten.huber_loss.default, (xd, torch.randn(4, 3)), {"reduction": 0, "delta": 2.0}, "huber_loss"),
        (torch.ops.aten.smooth_l1_loss.default, (xd, torch.randn(4, 3)), {"reduction": 1, "beta": 0.5}, "smooth_l1_loss"),
        (torch.ops.aten.smooth_l1_loss.default, (xd, torch.randn(4, 3)), {"reduction": 2}, "smooth_l1_loss"),
        (torch.ops.aten.soft_margin_loss.default, (xd, pm), {"reduction": 1}, "soft_margin_loss"),
        (torch.ops.aten.soft_margin_loss.default, (xd, pm), {"reduction": 0}, "soft_margin_loss"),
        (torch.ops.aten.hinge_embedding_loss.default, (xd, pm), {"margin": 0.5, "reduction": 1}, "hinge_embedding_loss"),
        (torch.ops.aten.hinge_embedding_loss.default, (xd, pm), {"margin": 0.5, "reduction": 0}, "hinge_embedding_loss"),
        (torch.ops.aten.margin_ranking_loss.default, (xd, torch.randn(4, 3), pm), {"margin": 0.3, "reduction": 1}, "margin_ranking_loss"),
        (torch.ops.aten.multi_margin_loss.default, (xd, torch.tensor([0, 1, 2, 0])), {"p": 1, "margin": 1.0, "reduction": 1}, "multi_margin_loss"),
        (torch.ops.aten.multi_margin_loss.default, (xd, torch.tensor([0, 1, 2, 0])), {"p": 2, "margin": 0.5, "weight": torch.tensor([1., 2., 3.]), "reduction": 2}, "multi_margin_loss"),
        (torch.ops.aten.cosine_embedding_loss.default, (xd, torch.randn(4, 3), torch.tensor([1., -1., 1., -1.])), {"margin": 0.2, "reduction": 0}, "cosine_embedding_loss"),
        (torch.ops.aten.cosine_embedding_loss.default, (xd, torch.randn(4, 3), torch.tensor([1., -1., 1., -1.])), {"reduction": 1}, "cosine_embedding_loss"),
        (torch.ops.aten.pairwise_distance.default, (torch.randn(3, 4), torch.randn(3, 4)), {"p": 2.0}, "pairwise_distance"),
        (torch.ops.aten.pairwise_distance.default, (torch.randn(3, 4), torch.randn(3, 4)), {"p": 1.5, "keepdim": True}, "pairwise_distance"),
        (torch.ops.aten.dist.default, (xd, torch.randn(4, 3)), {"p": 2}, "dist"),
        (torch.ops.aten.dist.default, (xd, torch.randn(4, 3)), {"p": 0}, "dist"),
        (torch.ops.aten.dist.default, (xd, torch.randn(4, 3)), {"p": float("inf")}, "dist"),
        (torch.ops.aten.dist.default, (xd, torch.randn(4, 3)), {"p": float("-inf")}, "dist"),
        (torch.ops.aten.dist.default, (xd, torch.randn(4, 3)), {"p": 3.5}, "dist"),
    ]
    for target, ins, kwargs, fam in cases:
        ref = target(*[a.clone() for a in ins], **kwargs)
        g = torch.fx.Graph()
        phs = [g.placeholder(f"p{i}") for i in range(len(ins))]
        wargs = dict(kwargs)
        # weight/pos_weight kwargs that are tensors become placeholders too
        extra = [k for k, v in wargs.items() if isinstance(v, torch.Tensor)]
        for k in extra:
            wargs[k] = g.placeholder(f"w{k}")
        n = g.call_function(target, tuple(phs), dict(wargs))
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(*ins, *[kwargs[k] for k in extra])
        assert stats["cpu"] == [], (stats, str(target), kwargs)
        assert any(fam in s for s in stats["mlx"]), (stats, str(target), kwargs)
        got = torch.as_tensor(out)
        assert np.allclose(got.float().numpy(), ref.float().numpy(), atol=1e-5), (
            str(target), kwargs, np.abs(got.float().numpy() - ref.float().numpy()).max())
    print("test_loss_extras PASS")


def test_shape_ops_extras():
    # PT-AL-shp: diag family, block_diag, index producers, shuffles.
    torch.manual_seed(0)
    x33 = torch.randn(3, 3)
    x23 = torch.randn(2, 3)
    cases = [
        (torch.ops.aten.diag.default, (x33,), {}, "diag"),
        (torch.ops.aten.diag.default, (x33,), {"diagonal": 1}, "diag"),
        (torch.ops.aten.diag.default, (x33,), {"diagonal": -1}, "diag"),
        (torch.ops.aten.diag.default, (torch.randn(4),), {}, "diag"),
        (torch.ops.aten.diag.default, (torch.randn(4),), {"diagonal": 2}, "diag"),
        (torch.ops.aten.diag_embed.default, (x23,), {}, "diag_embed"),
        (torch.ops.aten.diag_embed.default, (x23,), {"offset": 1}, "diag_embed"),
        (torch.ops.aten.diag_embed.default, (x23,), {"offset": -2, "dim1": 0, "dim2": 1}, "diag_embed"),
        (torch.ops.aten.diag_embed.default, (torch.randn(4),), {"offset": -1, "dim1": 1, "dim2": 0}, "diag_embed"),
        (torch.ops.aten.block_diag.default, ([x23, torch.randn(1, 2)],), {}, "block_diag"),
        (torch.ops.aten.block_diag.default, ([torch.tensor([1., 2.]), torch.tensor(3.), x33],), {}, "block_diag"),
        (torch.ops.aten.pixel_shuffle.default, (torch.randn(1, 8, 3, 4),), {"upscale_factor": 2}, "pixel_shuffle"),
        (torch.ops.aten.pixel_shuffle.default, (torch.randn(2, 9, 2, 2),), {"upscale_factor": 3}, "pixel_shuffle"),
        (torch.ops.aten.pixel_unshuffle.default, (torch.randn(1, 2, 6, 8),), {"downscale_factor": 2}, "pixel_unshuffle"),
        (torch.ops.aten.channel_shuffle.default, (torch.randn(1, 12, 2, 2),), {"groups": 4}, "channel_shuffle"),
        (torch.ops.aten.channel_shuffle.default, (torch.randn(2, 6, 1, 3),), {"groups": 3}, "channel_shuffle"),
    ]
    for target, ins, kwargs, fam in cases:
        ref = target(*[a.clone() if isinstance(a, torch.Tensor) else
                       [t.clone() for t in a] for a in ins], **kwargs)
        g = torch.fx.Graph()
        phs, args = [], []
        for a in ins:
            if isinstance(a, (list, tuple)):
                args.append(tuple(g.placeholder(f"p{len(phs) + i}")
                                  for i, _ in enumerate(a)))
                phs.extend(args[-1])
            else:
                phs.append(g.placeholder(f"p{len(phs)}"))
                args.append(phs[-1])
        n = g.call_function(target, tuple(args), dict(kwargs))
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        flat = [t for a in ins for t in (a if isinstance(a, (list, tuple)) else (a,))]
        out = run(*flat)
        assert stats["cpu"] == [], (stats, str(target), kwargs)
        assert any(fam in s for s in stats["mlx"]), (stats, str(target), kwargs)
        got = torch.as_tensor(out)
        assert np.allclose(got.float().numpy(), ref.float().numpy(), atol=1e-5), (
            str(target), kwargs)
    # producers: zero tensor inputs
    for target, kwargs, fam in [
        (torch.ops.aten.tril_indices.default, {"row": 4, "col": 3}, "tril_indices"),
        (torch.ops.aten.tril_indices.default, {"row": 3, "col": 5, "offset": -1}, "tril_indices"),
        (torch.ops.aten.triu_indices.default, {"row": 4, "col": 4, "offset": 1}, "triu_indices"),
        (torch.ops.aten.triu_indices.default, {"row": 2, "col": 5, "offset": -1}, "triu_indices"),
    ]:
        ref = target(**kwargs)
        g = torch.fx.Graph()
        n = g.call_function(target, (), dict(kwargs))
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run()
        assert stats["cpu"] == [], (stats, str(target), kwargs)
        assert any(fam in s for s in stats["mlx"]), (stats, str(target), kwargs)
        assert np.array_equal(np.array(out), ref.numpy()), (str(target), kwargs)
    print("test_shape_ops_extras PASS")


def test_view_copy_extras():
    # PT-AL-view: aten view/copy extras — the functionalization *_copy
    # family (value semantics on mx), the unsafe/split-with-sizes split
    # spellings, hsplit/vsplit/dsplit, tensor_split's near-equal and
    # boundary modes, broadcast_tensors, copy_, nonzero_static, and the
    # strided-empty producers.
    torch.manual_seed(0)
    x34 = torch.randn(3, 4)
    x234 = torch.randn(2, 3, 4)
    x10 = torch.randn(10)
    nz = torch.tensor([[0, 1, 0], [2, 0, 3]])
    cases = [
        (torch.ops.aten.diagonal.default, (x34,), {}, "diagonal"),
        (torch.ops.aten.diagonal.default, (x34,), {"offset": 1}, "diagonal"),
        (torch.ops.aten.diagonal.default, (x234,), {"offset": -1, "dim1": 1, "dim2": 2}, "diagonal"),
        (torch.ops.aten.diagonal_copy.default, (x34,), {"offset": 2}, "diagonal_copy"),
        (torch.ops.aten.narrow_copy.default, (x34,), {"dim": 1, "start": 1, "length": 2}, "narrow_copy"),
        (torch.ops.aten.view_copy.default, (x34,), {"size": [12]}, "view_copy"),
        (torch.ops.aten.view_copy.dtype, (x34,), {"dtype": torch.float16}, "view_copy"),
        (torch.ops.aten.view_copy.dtype, (x34,), {"dtype": torch.int32}, "view_copy"),
        (torch.ops.aten.permute_copy.default, (x234,), {"dims": [2, 0, 1]}, "permute_copy"),
        (torch.ops.aten.transpose_copy.int, (x234,), {"dim0": 0, "dim1": 2}, "transpose_copy"),
        (torch.ops.aten.t_copy.default, (x34,), {}, "t_copy"),
        (torch.ops.aten.squeeze_copy.default, (torch.randn(1, 3, 1),), {}, "squeeze_copy"),
        (torch.ops.aten.squeeze_copy.dim, (torch.randn(1, 3, 1),), {"dim": 0}, "squeeze_copy"),
        (torch.ops.aten.squeeze_copy.dims, (torch.randn(1, 3, 1),), {"dim": [0, 2]}, "squeeze_copy"),
        (torch.ops.aten.unsqueeze_copy.default, (x34,), {"dim": 1}, "unsqueeze_copy"),
        (torch.ops.aten.expand_copy.default, (torch.randn(3, 1),), {"size": [3, 4]}, "expand_copy"),
        (torch.ops.aten.unbind_copy.int, (x34,), {"dim": 0}, "unbind_copy"),
        (torch.ops.aten.split_with_sizes_copy.default, (x10,), {"split_sizes": [3, 7], "dim": 0}, "split_with_sizes_copy"),
        (torch.ops.aten.alias_copy.default, (x34,), {}, "alias_copy"),
        (torch.ops.aten.copy_.Tensor, (torch.zeros(3, 4), x34), {}, "copy_"),
        (torch.ops.aten.copy_.default, (torch.zeros(2, 2), torch.tensor([5.0])), {}, "copy_"),
        (torch.ops.aten.broadcast_tensors.default, ([torch.randn(3, 1), torch.randn(1, 4)],), {}, "broadcast_tensors"),
        (torch.ops.aten.tensor_split.sections, (x10,), {"sections": 3}, "tensor_split"),
        (torch.ops.aten.tensor_split.sections, (x10,), {"sections": 4, "dim": 0}, "tensor_split"),
        (torch.ops.aten.tensor_split.indices, (x10,), {"indices": [3, 8]}, "tensor_split"),
        (torch.ops.aten.tensor_split.tensor_indices_or_sections, (x10,), {"tensor_indices_or_sections": torch.tensor([2, 5])}, "tensor_split"),
        (torch.ops.aten.tensor_split.tensor_indices_or_sections, (x10,), {"tensor_indices_or_sections": torch.tensor(3)}, "tensor_split"),
        (torch.ops.aten.unsafe_split.Tensor, (x10,), {"split_size": 4}, "unsafe_split"),
        (torch.ops.aten.unsafe_split_with_sizes.default, (x10,), {"split_sizes": [6, 4]}, "unsafe_split_with_sizes"),
        (torch.ops.aten.unsafe_chunk.default, (x10,), {"chunks": 3, "dim": 0}, "unsafe_chunk"),
        (torch.ops.aten.hsplit.int, (x10,), {"sections": 5}, "hsplit"),
        (torch.ops.aten.hsplit.array, (x34,), {"indices": [1, 3]}, "hsplit"),
        (torch.ops.aten.vsplit.int, (x34,), {"sections": 3}, "vsplit"),
        (torch.ops.aten.vsplit.array, (x34,), {"indices": [1]}, "vsplit"),
        (torch.ops.aten.dsplit.int, (x234,), {"sections": 2}, "dsplit"),
        (torch.ops.aten.unflatten.int, (x34,), {"dim": 0, "sizes": [1, 3]}, "unflatten"),
        (torch.ops.aten.swapdims.default, (x234,), {"dim0": 0, "dim1": 2}, "swapdims"),
        (torch.ops.aten.adjoint.default, (x34,), {}, "adjoint"),
        (torch.ops.aten.mT.default, (x234,), {}, "mT"),
        (torch.ops.aten.t_.default, (x34,), {}, "t_"),
        (torch.ops.aten.transpose_.default, (x234,), {"dim0": 1, "dim1": 2}, "transpose_"),
        (torch.ops.aten.nonzero_static.default, (nz,), {"size": 4}, "nonzero_static"),
        (torch.ops.aten.nonzero_static.default, (nz,), {"size": 2, "fill_value": -9}, "nonzero_static"),
        (torch.ops.aten.nonzero_static.default, (nz,), {"size": 1}, "nonzero_static"),
    ]
    for target, ins, kwargs, fam in cases:
        ref = target(*[a.clone() if isinstance(a, torch.Tensor) else [s.clone() for s in a] for a in ins], **kwargs)
        flat = []
        for a in ins:
            flat += a if isinstance(a, list) else [a]
        g = torch.fx.Graph()
        phs = [g.placeholder(f"p{i}") for i in range(len(flat))]
        args = []
        pos = 0
        for a in ins:
            if isinstance(a, list):
                args.append(phs[pos:pos + len(a)])
                pos += len(a)
            else:
                args.append(phs[pos])
                pos += 1
        n = g.call_function(target, tuple(args), dict(kwargs))
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(*flat)
        assert stats["cpu"] == [], (stats, str(target), kwargs)
        assert any(fam in s for s in stats["mlx"]), (stats, str(target), kwargs)
        refs = ref if isinstance(ref, (tuple, list)) else (ref,)
        outs = out if isinstance(out, (tuple, list)) else (out,)
        assert len(outs) == len(refs), (str(target), kwargs)
        for o, r in zip(outs, refs):
            got = torch.as_tensor(o)
            # mx narrows f64 -> f32 (no f64 compute): skip dtype parity
            # when the ref kind is unrepresentable.
            if r.dtype != torch.float64:
                assert got.dtype == r.dtype, (str(target), kwargs, got.dtype, r.dtype)
            assert np.allclose(got.float().numpy(), r.float().numpy(), atol=1e-5), (
                str(target), kwargs, got, r)
    # producers: no tensor input, uninitialized content — assert the
    # lowered node ran on mlx and shape/dtype match, not values.
    for target, kwargs in [
        (torch.ops.aten.empty_strided.default, {"size": [2, 3], "stride": [3, 1]}),
        (torch.ops.aten.empty_strided.default, {"size": [2, 3], "stride": [3, 1], "dtype": torch.int32}),
        (torch.ops.aten.empty_permuted.default, {"size": [2, 3], "physical_layout": [0, 1]}),
    ]:
        ref = target(**kwargs)
        g = torch.fx.Graph()
        n = g.call_function(target, (), dict(kwargs))
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run()
        assert stats["cpu"] == [], (stats, str(target), kwargs)
        got = torch.as_tensor(out)
        assert got.shape == ref.shape and got.dtype == ref.dtype, (
            str(target), kwargs, got.shape, ref.shape)
    print("test_view_copy_extras PASS")


def test_pad_family():
    # PT-AL-pads: aten pad family — constant_pad_nd (with negative crop
    # arms), the mode-dispatching aten.pad, reflection/replication pads,
    # and pad_sequence. reflection/replication lower as index maps so the
    # aten negative-pad arms stay exact.
    torch.manual_seed(0)
    x34 = torch.randn(3, 4)
    x35 = torch.randn(3, 5)
    x235 = torch.randn(2, 3, 5)
    x2345 = torch.randn(2, 3, 4, 5)
    seqs = [torch.randn(3, 2), torch.randn(5, 2), torch.randn(1, 2)]
    cases = [
        (torch.ops.aten.constant_pad_nd.default, (x34,), {"pad": [1, 1]}, "constant_pad_nd"),
        (torch.ops.aten.constant_pad_nd.default, (x34,), {"pad": [1, 1, 2, 0]}, "constant_pad_nd"),
        (torch.ops.aten.constant_pad_nd.default, (x34,), {"pad": [-1, -1]}, "constant_pad_nd"),
        (torch.ops.aten.constant_pad_nd.default, (x34,), {"pad": [-2, 3, -1, 1]}, "constant_pad_nd"),
        (torch.ops.aten.constant_pad_nd.default, (x34,), {"pad": [1, 1], "value": 2.5}, "constant_pad_nd"),
        (torch.ops.aten.constant_pad_nd.default, (torch.arange(6).reshape(2, 3),), {"pad": [1, 0], "value": -7}, "constant_pad_nd"),
        (torch.ops.aten.constant_pad_nd.default, (x34.bfloat16(),), {"pad": [0, 1, 1, 0], "value": 1.5}, "constant_pad_nd"),
        (torch.ops.aten.pad.default, (x34,), {"pad": [1, 1]}, "pad"),
        (torch.ops.aten.pad.default, (x34,), {"pad": [1, 1], "value": 3.0}, "pad"),
        (torch.ops.aten.pad.default, (x34,), {"pad": [1, 1], "mode": "reflect"}, "pad"),
        (torch.ops.aten.pad.default, (x34,), {"pad": [1, 2], "mode": "replicate"}, "pad"),
        (torch.ops.aten.pad.default, (x34,), {"pad": [2, 0], "mode": "circular"}, "pad"),
        (torch.ops.aten.pad.default, (x34,), {"pad": [-1, 1], "mode": "reflect"}, "pad"),
        (torch.ops.aten.reflection_pad1d.default, (x35,), {"padding": [1, 1]}, "reflection_pad"),
        (torch.ops.aten.reflection_pad1d.default, (x235,), {"padding": [2, 1]}, "reflection_pad"),
        (torch.ops.aten.reflection_pad1d.default, (x35,), {"padding": [-1, 4]}, "reflection_pad"),
        (torch.ops.aten.reflection_pad1d.default, (x35,), {"padding": [4, -1]}, "reflection_pad"),
        (torch.ops.aten.reflection_pad2d.default, (x2345,), {"padding": [1, 1, 2, 0]}, "reflection_pad"),
        (torch.ops.aten.reflection_pad2d.default, (x2345[0],), {"padding": [0, 2, 1, 1]}, "reflection_pad"),
        (torch.ops.aten.reflection_pad3d.default, (x2345,), {"padding": [1, 0, 1, 1, 0, 1]}, "reflection_pad"),
        (torch.ops.aten.replication_pad1d.default, (x35,), {"padding": [1, 1]}, "replication_pad"),
        (torch.ops.aten.replication_pad1d.default, (x35,), {"padding": [7, 0]}, "replication_pad"),
        (torch.ops.aten.replication_pad1d.default, (x35,), {"padding": [-1, 4]}, "replication_pad"),
        (torch.ops.aten.replication_pad2d.default, (x2345,), {"padding": [2, 0, 1, 1]}, "replication_pad"),
        (torch.ops.aten.replication_pad3d.default, (x2345,), {"padding": [0, 1, 0, 1, 1, 0]}, "replication_pad"),
        (torch.ops.aten.pad_sequence.default, (seqs,), {}, "pad_sequence"),
        (torch.ops.aten.pad_sequence.default, (seqs,), {"batch_first": True}, "pad_sequence"),
        (torch.ops.aten.pad_sequence.default, (seqs,), {"padding_value": -3.0}, "pad_sequence"),
        (torch.ops.aten.pad_sequence.default, ([torch.arange(3), torch.arange(1)],), {}, "pad_sequence"),
        (torch.ops.aten.pad_sequence.default, ([torch.ones(2, dtype=torch.int32), torch.ones(4, dtype=torch.float64)],), {}, "pad_sequence"),
    ]
    for target, ins, kwargs, fam in cases:
        ref = target(*[a.clone() if isinstance(a, torch.Tensor) else [s.clone() for s in a] for a in ins], **kwargs)
        flat = []
        for a in ins:
            flat += a if isinstance(a, list) else [a]
        g = torch.fx.Graph()
        phs = [g.placeholder(f"p{i}") for i in range(len(flat))]
        args = []
        pos = 0
        for a in ins:
            if isinstance(a, list):
                args.append(phs[pos:pos + len(a)])
                pos += len(a)
            else:
                args.append(phs[pos])
                pos += 1
        n = g.call_function(target, tuple(args), dict(kwargs))
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(*flat)
        assert stats["cpu"] == [], (stats, str(target), kwargs)
        assert any(fam in s for s in stats["mlx"]), (stats, str(target), kwargs)
        got = torch.as_tensor(out)
        # _torch widens bf16 -> f32 at the output boundary (numpy has no
        # bf16 buffer); only assert dtype parity on representable kinds.
        if ref.dtype != torch.bfloat16:
            assert got.dtype == ref.dtype, (str(target), kwargs, got.dtype, ref.dtype)
        tol = 2e-2 if flat[0].dtype == torch.bfloat16 else 1e-5
        assert np.allclose(got.float().numpy(), ref.float().numpy(), atol=tol), (
            str(target), kwargs, got, ref)
    # expected-fail guards: aten rejects these; the lowering must refuse
    # to the CPU fallback (same error) rather than compute wrong values.
    for target, ins, kwargs in [
        (torch.ops.aten.constant_pad_nd.default, (x34,), {"pad": [1]}),
        (torch.ops.aten.constant_pad_nd.default, (x34,), {"pad": [1, 1, 1, 1, 1, 1]}),
        (torch.ops.aten.reflection_pad1d.default, (x35,), {"padding": [5, 5]}),
        (torch.ops.aten.reflection_pad1d.default, (torch.randn(5),), {"padding": [1, 1]}),
    ]:
        g = torch.fx.Graph()
        phs = [g.placeholder(f"p{i}") for i in range(len(ins))]
        n = g.call_function(target, tuple(phs), dict(kwargs))
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        raised = False
        try:
            run(*ins)
        except Exception:
            raised = True
        assert raised, (str(target), kwargs)
    print("test_pad_family PASS")



def test_special_polys():
    # special_* polynomial family: P_0=1/P_1=seed/three-term recurrence,
    # per-element broadcast degree (non-integer floors, negative -> 0).
    def run_fx(target, args, kwargs, *ins):
        g = torch.fx.Graph()
        phs = [g.placeholder(f"p{i}") for i in range(len(ins))]
        n = g.call_function(target, tuple(phs), dict(kwargs))
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(*[a.clone() for a in ins])
        assert stats["cpu"] == [], (stats, str(target))
        ref = target(*[a.clone() for a in ins], **kwargs)
        got = torch.as_tensor(out)
        assert got.shape == ref.shape, (str(target), got.shape, ref.shape)
        assert np.allclose(got.float().numpy(), ref.float().numpy(),
                           atol=1e-4), (str(target), got, ref)

    A = torch.ops.aten
    x = torch.linspace(-2, 2, 9)
    polys = ["special_chebyshev_polynomial_t",
             "special_chebyshev_polynomial_u",
             "special_chebyshev_polynomial_v",
             "special_chebyshev_polynomial_w",
             "special_shifted_chebyshev_polynomial_t",
             "special_shifted_chebyshev_polynomial_u",
             "special_shifted_chebyshev_polynomial_v",
             "special_shifted_chebyshev_polynomial_w",
             "special_hermite_polynomial_h",
             "special_hermite_polynomial_he",
             "special_laguerre_polynomial_l",
             "special_legendre_polynomial_p"]
    for name in polys:
        f = getattr(A, name).default
        for deg in (0, 1, 2, 3, 5):
            run_fx(f, (), {}, x, torch.tensor(float(deg)))
        # per-element degree broadcast + floor of non-integer degrees
        run_fx(f, (), {}, x, torch.linspace(-1, 5.5, 9))
        # n broadcast from a different shape
        run_fx(f, (), {}, x.reshape(3, 3), torch.tensor([[0.], [2.], [4.]]))
    run_fx(A.special_spherical_bessel_j0.default, (), {},
           torch.tensor([0.0, 0.5, 1.0, 3.14159, -2.0]))
    print("test_special_polys PASS")


def test_q71_dtype_guard():
    # Q-71: every lowering accepting dtype= must map torch dtypes through
    # _MX_DT and raise by name on an unknown dtype - the sweep found
    # arange silently defaulting (.get with no raise) and cumsum silently
    # dropping the kwarg. Producer kwargs (zeros/ones/full/empty and the
    # _like forms) share the same guard.
    x = torch.tensor([[1.7, 2.2], [3.9, 4.1]])
    # cumsum dtype casts the input BEFORE the operation (torch docs): an
    # int64 kwarg on a float input truncates first, so the result is int64
    # - distinguishable from silently dropping the kwarg, which would
    # keep float32. (f64 maps to f32 in _MX_DT on this backend, so int64
    # is the discriminating probe.)
    g = torch.fx.Graph()
    p = g.placeholder("x")
    g.output(g.call_function(torch.ops.aten.cumsum.default, (p, 1),
                             {"dtype": torch.int64}))
    run, stats = mlx_vulkan.make_executor(
        torch.fx.GraphModule(torch.nn.Module(), g))
    ref = torch.ops.aten.cumsum.default(x, 1, dtype=torch.int64)
    out = run(x)
    assert stats["cpu"] == [], stats
    assert out.dtype == torch.int64, out.dtype
    assert np.array_equal(out.numpy(), ref.numpy()), (out, ref)
    # Unknown dtypes raise by name on every swept site.
    for name, args in [
        ("cumsum", (x.numpy(), 1)),
        ("arange", (4,)),
    ]:
        try:
            mlx_vulkan._FUNC_SPECS[name](*args, dtype=torch.complex128)
            raise SystemExit(f"{name} accepted an unmapped dtype")
        except RuntimeError as exc:
            assert "dtype" in str(exc), (name, exc)
    # Producers map the known dtypes and refuse the unknown ones.
    assert mlx_vulkan._FUNC_SPECS["zeros"](2, 2, dtype=torch.float16).dtype == mx.float16
    try:
        mlx_vulkan._FUNC_SPECS["zeros"](2, 2, dtype=torch.complex128)
        raise SystemExit("zeros accepted an unmapped dtype")
    except RuntimeError as exc:
        assert "dtype" in str(exc), exc
    print("test_q71_dtype_guard PASS")
def test_math_extras():
    # Math-extras family: ger/inner contract the last dims via reshape +
    # matmul, kron/tensordot/cartesian_prod are pure broadcast products,
    # trapz/cumulative_trapezoid share the take-based segment kernel, and
    # nextafter walks one ulp via the ordered-int float32 bit trick.
    torch.manual_seed(0)
    x23 = torch.randn(2, 3)
    x34 = torch.randn(3, 4)
    x234 = torch.randn(2, 3, 4)
    v4 = torch.randn(4)
    v5 = torch.randn(5)
    cases = [
        (torch.ops.aten.ger.default, (v4, v5), {}, "ger"),
        (torch.ops.aten.inner.default, (x23, x34[:, :3]), {}, "inner"),
        (torch.ops.aten.inner.default, (x234, torch.randn(2, 5, 4)), {}, "inner"),
        (torch.ops.aten.vander.default, (v4,), {}, "vander"),
        (torch.ops.aten.vander.default, (v4,), {"N": 3, "increasing": True}, "vander"),
        (torch.ops.aten.kron.default, (x23, x34[:2, :2]), {}, "kron"),
        (torch.ops.aten.kron.default, (v4, x23), {}, "kron"),
        (torch.ops.aten.deg2rad.default, (x23,), {}, "deg2rad"),
        (torch.ops.aten.rad2deg.default, (x23,), {}, "rad2deg"),
        (torch.ops.aten.ldexp.Tensor, (x23, torch.randint(-3, 4, (2, 3))), {}, "ldexp"),
        (torch.ops.aten.cartesian_prod.default, ([v4[:3], v5[:2], v4[:4]],), {}, "cartesian_prod"),
        (torch.ops.aten.renorm.default, (x23,), {"p": 2.0, "dim": 0, "maxnorm": 1.0}, "renorm"),
        (torch.ops.aten.renorm.default, (x234,), {"p": 1.0, "dim": 1, "maxnorm": 2.0}, "renorm"),
        (torch.ops.aten.trapz.dx, (x23,), {"dx": 0.5, "dim": 1}, "trapz"),
        (torch.ops.aten.trapz.x, (x23, v4[:3]), {"dim": 1}, "trapz"),
        (torch.ops.aten.cumulative_trapezoid.dx, (x23,), {"dx": 2.0, "dim": 1}, "cumulative_trapezoid"),
        (torch.ops.aten.tensordot.default, (x234, x34), {"dims_self": [1, 2], "dims_other": [0, 1]}, "tensordot"),
        (torch.ops.aten.tensordot.default, (x23, x34), {"dims_self": [1], "dims_other": [0]}, "tensordot"),
        (torch.ops.aten.nextafter.default, (x23, x23 + 1.0), {}, "nextafter"),
        (torch.ops.aten.nextafter.default, (x23, x23 - 1.0), {}, "nextafter"),
        (torch.ops.aten.nextafter.default, (zpm4 := torch.tensor([0.0, -0.0, 1.0, -1.0]), torch.tensor([1.0, -1.0, 0.0, 0.0])), {}, "nextafter"),
    ]
    for target, ins, kwargs, fam in cases:
        ref = target(*[a.clone() if isinstance(a, torch.Tensor) else a for a in ins], **kwargs)
        g = torch.fx.Graph()
        phs = [g.placeholder(f"p{i}") for i in range(len(ins))]
        n = g.call_function(target, tuple(phs), dict(kwargs))
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(*ins)
        assert stats["cpu"] == [], (stats, str(target), kwargs)
        assert any(fam in s_ for s_ in stats["mlx"]), (stats, str(target), kwargs)
        got = torch.as_tensor(out)
        if ref.dtype == torch.bool:
            assert torch.equal(got, ref), (str(target), kwargs, got, ref)
            continue
        if fam == "nextafter":
            assert torch.equal(got.view(torch.int32), ref.view(torch.int32)), (
                str(target), kwargs, got.view(torch.int32), ref.view(torch.int32))
            continue
        src = ins[0][0] if isinstance(ins[0], (list, tuple)) else ins[0]
        tol = 2e-2 if src.dtype == torch.bfloat16 else 1e-4
        assert np.allclose(got.float().numpy(), ref.float().numpy(), atol=tol), (
            str(target), kwargs, got, ref)
    print("test_math_extras PASS")


def test_bool_index_defers():
    # Q-67: a bool index tensor is a mask in aten, never 0/1 ints - every
    # index-family lowering must defer rather than gather wrong positions.
    import mlx.core as mx

    x = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    xm = mx.array(x)
    mask1 = torch.tensor([True, False, True])
    mask2 = torch.tensor([True, False, True, False])

    def raises(fn, *args, **kwargs):
        try:
            fn(*args, **kwargs)
        except NotImplementedError:
            return True
        return False

    # int-index family: defer on bool (aten itself rejects bool here, so the
    # deferral also reproduces torch's own error path)
    assert raises(mlx_vulkan.ATEN_TABLE["index_select"], xm, 0, mask1)
    assert raises(mlx_vulkan.ATEN_TABLE["take"], xm, mask1.reshape(-1)[:6])
    assert raises(mlx_vulkan.ATEN_TABLE["gather"], xm, 0, torch.tensor([[True, False]]))
    assert raises(mlx_vulkan.ATEN_TABLE["take_along_dim"], xm, torch.tensor([[True]]), 0)
    assert raises(mlx_vulkan.ATEN_TABLE["index"], xm, (mask1,))
    assert raises(mlx_vulkan.ATEN_TABLE["index"], xm, (mask1, mask2[:3]))
    assert raises(mlx_vulkan.ATEN_TABLE["getitem"], xm, (mask1,))
    assert raises(mlx_vulkan.ATEN_TABLE["embedding"], mx.array(torch.randn(8, 4)), mask1[:2])
    # masked_fill: a bool mask is handled (mask semantics, not an index)
    got = mlx_vulkan.ATEN_TABLE["masked_fill"](xm, mask2.unsqueeze(0).expand(3, -1), -1.0)
    ref = torch.ops.aten.masked_fill(x, mask2.unsqueeze(0).expand(3, -1), -1.0)
    assert np.array_equal(_np(got), ref.numpy()), (_np(got), ref.numpy())
    # ...but a non-bool mask defers instead of silently astype'ing to bool
    assert raises(mlx_vulkan.ATEN_TABLE["masked_fill"], xm,
                  torch.tensor([1, 0, 1, 0], dtype=torch.int64).unsqueeze(0).expand(3, -1), -1.0)
    # scatter family: a bool index is a mask in aten, never 0/1 positions -
    # defer rather than write the wrong slots.
    bidx = torch.tensor([[True, False], [False, True]])
    assert raises(mlx_vulkan.ATEN_TABLE["scatter"], xm, 0, bidx, xm[:, :2])
    assert raises(mlx_vulkan.ATEN_TABLE["scatter_add"], xm, 0, bidx, xm[:, :2])
    assert raises(mlx_vulkan.ATEN_TABLE["scatter_reduce"], xm, 0, bidx,
                  xm[:, :2], "sum")
    # masked_scatter: the bool mask lowers; a non-bool mask defers.
    mflat = torch.tensor([True, False, True] + [False] * 9)
    got = mlx_vulkan.ATEN_TABLE["masked_scatter"](
        xm, mflat, torch.tensor([7.0, 8.0, 9.0]))
    ref = torch.ops.aten.masked_scatter(x.clone(), mflat,
                                        torch.tensor([7.0, 8.0, 9.0]))
    assert np.array_equal(_np(got), ref.numpy()), (_np(got), ref.numpy())
    assert raises(mlx_vulkan.ATEN_TABLE["masked_scatter"], xm,
                  torch.tensor([1, 0, 1] + [0] * 9, dtype=torch.int64),
                  torch.tensor([7.0, 8.0, 9.0]))
    assert raises(mlx_vulkan.ATEN_TABLE["masked_scatter_backward"],
                  torch.tensor([1.0, 2.0]),
                  torch.tensor([1, 0, 1] + [0] * 9, dtype=torch.int64), [12])
    # index_add/copy/fill: a bool index is a mask, not an int - defer.
    bcol = torch.tensor([True, False, True])
    assert raises(mlx_vulkan.ATEN_TABLE["index_add"], xm, 0, bcol, xm)
    assert raises(mlx_vulkan.ATEN_TABLE["index_copy"], xm, 0, bcol, xm)
    assert raises(mlx_vulkan.ATEN_TABLE["index_fill"], xm, 0, bcol, -1.0)
    # the int paths still lower normally
    got = mlx_vulkan.ATEN_TABLE["index_select"](xm, 0, torch.tensor([0, 2]))
    ref = torch.index_select(x, 0, torch.tensor([0, 2]))
    assert np.array_equal(_np(got), ref.numpy()), (_np(got), ref.numpy())
    got = mlx_vulkan.ATEN_TABLE["index"](xm, (torch.tensor([0, 2]),))
    ref = torch.ops.aten.index(x, (torch.tensor([0, 2]),))
    assert np.array_equal(_np(got), ref.numpy()), (_np(got), ref.numpy())
    print("test_bool_index_defers PASS")


def test_predicates_sign_compare():
    # Predicate/sign/compare family: mask outputs are data-independent,
    # heaviside keeps the aten a==0 -> values contract, copysign keeps the
    # IEEE sign bit (incl -0.0) via 1/x, nan_to_num defaults to the dtype's
    # largest finite, and isin lowers as broadcast-eq + any because unlike
    # nonzero its output shape is static.
    torch.manual_seed(0)
    x23 = torch.randn(2, 3)
    vals = torch.tensor([10.0, 20.0, -30.0])
    zpm = torch.tensor([-0.0, 0.0, 1.5, -2.5])
    nans = torch.tensor([float("nan"), 1.0, float("inf"), float("-inf"), -0.0])
    cases = [
        (torch.ops.aten.heaviside.default, (x23, x23 + 1), {}, "heaviside"),
        (torch.ops.aten.heaviside.default, (zpm, torch.tensor([-1.0, 5.0, 7.0, -3.0])), {}, "heaviside"),
        (torch.ops.aten.copysign.Tensor, (x23, -x23), {}, "copysign"),
        (torch.ops.aten.copysign.Tensor, (x23[:, :1], zpm), {}, "copysign"),
        (torch.ops.aten.copysign.Scalar, (x23, -1.5), {}, "copysign"),
        (torch.ops.aten.copysign.Tensor,
         (torch.tensor([3, -2], dtype=torch.int64),
          torch.tensor([-1, 1], dtype=torch.int64)), {}, "copysign"),
        (torch.ops.aten.signbit.default, (zpm,), {}, "signbit"),
        (torch.ops.aten.signbit.default, (nans,), {}, "signbit"),
        (torch.ops.aten.isreal.default, (x23,), {}, "isreal"),
        (torch.ops.aten.isin.Tensor_Tensor, (x23, torch.randn(5)), {}, "isin"),
        (torch.ops.aten.isin.Tensor_Tensor, (x23, torch.randn(4)), {"invert": True}, "isin"),
        (torch.ops.aten.isin.Tensor_Scalar, (x23, 0.5), {}, "isin"),
        (torch.ops.aten.isclose.default, (x23, x23 + 1e-6), {}, "isclose"),
        (torch.ops.aten.isclose.default, (x23, x23), {"equal_nan": True}, "isclose"),
        (torch.ops.aten.isclose.default, (nans, nans), {"equal_nan": True}, "isclose"),
        (torch.ops.aten.nan_to_num.default, (nans,), {}, "nan_to_num"),
        (torch.ops.aten.nan_to_num.default, (nans,), {"nan": 5.0, "posinf": 9.0, "neginf": -9.0}, "nan_to_num"),
        (torch.ops.aten.nan_to_num.default, (torch.tensor([0.5, -0.5], dtype=torch.bfloat16),), {}, "nan_to_num"),
    ]
    for target, ins, kwargs, fam in cases:
        ref = target(*[a.clone() if isinstance(a, torch.Tensor) else a for a in ins], **kwargs)
        g = torch.fx.Graph()
        phs = [g.placeholder(f"p{i}") for i in range(len(ins))]
        n = g.call_function(target, tuple(phs), dict(kwargs))
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(*ins)
        assert stats["cpu"] == [], (stats, str(target), kwargs)
        assert any(fam in s_ for s_ in stats["mlx"]), (stats, str(target), kwargs)
        got = torch.as_tensor(out)
        if ref.dtype == torch.bool:
            assert torch.equal(got, ref), (str(target), kwargs, got, ref)
            continue
        if ref.dtype != torch.bfloat16:
            assert got.dtype == ref.dtype, (str(target), kwargs, got.dtype, ref.dtype)
        tol = 2e-2 if ins[0].dtype == torch.bfloat16 else 1e-5
        assert np.allclose(got.float().numpy(), ref.float().numpy(), atol=tol), (
            str(target), kwargs, got, ref)
    # allclose returns a Python bool — verify the lowered scalar agrees.
    for target, ins, kwargs in [
        (torch.ops.aten.allclose.default, (x23, x23), {}),
        (torch.ops.aten.allclose.default, (x23, x23 + 1.0), {}),
    ]:
        ref = target(*[a.clone() if isinstance(a, torch.Tensor) else a for a in ins], **kwargs)
        g = torch.fx.Graph()
        phs = [g.placeholder(f"p{i}") for i in range(len(ins))]
        n = g.call_function(target, tuple(phs), dict(kwargs))
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(*ins)
        assert stats["cpu"] == [], (stats, str(target), kwargs)
        assert bool(np.array(torch.as_tensor(out))) == ref, (str(target), kwargs)
    print("test_predicates_sign_compare PASS")




def test_reduction_variants():
    # Q-64 / PT: aten.amin, amax, aminmax, prod, nanmedian — reduction
    # variants over multi-dim tuples and keepdim. Every executor leg asserts
    # stats["cpu"] == [] (zero CPU fallback on the happy path).
    rng = np.random.RandomState(7)
    x32 = rng.randn(2, 3, 4).astype(np.float32)
    xn = x32.copy()
    xn[0, 1, 2] = np.nan
    xn[1, :, :] = np.nan  # one all-NaN plane

    def run_one(target, ins, kw):
        ref = target(*ins, **kw)
        g = torch.fx.Graph()
        phs = [g.placeholder(f"p{i}") for i in range(len(ins))]
        n = g.call_function(target, tuple(phs), kw)
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(*ins)
        assert stats["cpu"] == [], (stats, str(target), kw)
        return ref, out

    def close(a, b, what=""):
        assert np.allclose(np.asarray(a, dtype=np.float64),
                           np.asarray(b, dtype=np.float64),
                           atol=2e-5, equal_nan=True), (what, a, b)

    # single-output ops through the executor: value + shape parity
    for target, ins, kw in [
        (torch.ops.aten.amin.default, (torch.tensor(x32),), {"dim": [1]}),
        (torch.ops.aten.amin.default, (torch.tensor(x32),), {"dim": [0, 2]}),
        (torch.ops.aten.amin.default, (torch.tensor(x32),), {"dim": [0, 2], "keepdim": True}),
        (torch.ops.aten.amin.default, (torch.tensor(x32),), {"dim": []}),
        (torch.ops.aten.amin.default, (torch.tensor(5.0),), {"dim": [0]}),
        (torch.ops.aten.amax.default, (torch.tensor(x32),), {"dim": [2]}),
        (torch.ops.aten.amax.default, (torch.tensor(x32),), {"dim": [0, 1], "keepdim": True}),
        (torch.ops.aten.amax.default, (torch.tensor(x32),), {"dim": []}),
        (torch.ops.aten.amax.default, (torch.tensor(xn),), {"dim": [1]}),  # NaN propagates
        (torch.ops.aten.prod.default, (torch.tensor(x32),), {}),
        (torch.ops.aten.prod.dim_int, (torch.tensor(x32),), {"dim": 1}),
        (torch.ops.aten.prod.dim_int, (torch.tensor(x32),), {"dim": 2, "keepdim": True}),
        (torch.ops.aten.prod.dim_int,
         (torch.arange(6, dtype=torch.int64).reshape(2, 3),), {"dim": 0}),
        (torch.ops.aten.prod.dim_int,
         (torch.arange(6, dtype=torch.int64).reshape(2, 3),),
         {"dim": 0, "dtype": torch.float32}),  # input cast before reducing
        (torch.ops.aten.nanmedian.default, (torch.tensor(xn),), {}),
        (torch.ops.aten.nanmedian.default, (torch.tensor(x32),), {}),
    ]:
        ref, out = run_one(target, ins, kw)
        assert torch.as_tensor(out).shape == ref.shape, \
            (str(target), kw, torch.as_tensor(out).shape, ref.shape)
        close(torch.as_tensor(out).float().numpy(), ref.float().numpy(),
              f"{target} {kw}")

    # integral prod promotes to int64 like torch; without the cast the
    # product wraps at 2**31
    pi = torch.tensor([100000, 100000], dtype=torch.int32)
    ref, out = run_one(torch.ops.aten.prod.default, (pi,), {})
    assert ref.dtype == torch.int64 and torch.as_tensor(out).dtype == ref.dtype
    assert ref.item() == 10000000000 and torch.as_tensor(out).item() == ref.item()

    # masked-NaN vs real +inf tie: the (isnan, value) lexsort keeps real
    # +inf ahead of the masked tail, so the median picks inf like torch
    ref, out = run_one(torch.ops.aten.nanmedian.default,
                       (torch.tensor([np.nan, np.inf]),), {})
    assert _np(out).item() == ref.item() == np.inf

    # aminmax returns the (min, max) pair through the executor
    for kw in [{}, {"dim": 1}, {"dim": 0, "keepdim": True}]:
        ref, out = run_one(torch.ops.aten.aminmax.default, (torch.tensor(x32),), kw)
        omin, omax = out
        rmin, rmax = (ref[0], ref[1]) if isinstance(ref, tuple) else (ref.min, ref.max)
        assert torch.as_tensor(omin).shape == rmin.shape, (kw,)
        assert torch.as_tensor(omax).shape == rmax.shape
        close(torch.as_tensor(omin).float().numpy(), rmin.float().numpy(),
              f"aminmax {kw} min")
        close(torch.as_tensor(omax).float().numpy(), rmax.float().numpy(),
              f"aminmax {kw} max")

    # aminmax on a 0-d tensor: (scalar, scalar)
    omin, omax = mlx_vulkan._aminmax(mx.array(4.0), dim=None)
    assert omin.shape == () and _np(omin).item() == 4.0 and _np(omax).item() == 4.0

    # nanmedian.dim through the executor: (values, indices) + the
    # index-position contract (each returned index holds the returned
    # value, or the position is NaN on all-NaN rows)
    xt = torch.tensor(xn)
    for dim, keepdim in [(1, False), (2, False), (1, True), (0, False), (-1, True)]:
        ref = torch.nanmedian(xt, dim, keepdim=keepdim)
        out_v, out_i = run_one(torch.ops.aten.nanmedian.dim, (xt,),
                               {"dim": dim, "keepdim": keepdim})[1]
        v_np, i_np = _np(out_v), _np(out_i)
        assert v_np.shape == ref.values.shape, (dim, keepdim, v_np.shape, ref.values.shape)
        assert i_np.shape == ref.indices.shape, (dim, keepdim, i_np.shape, ref.indices.shape)
        close(v_np, ref.values.numpy(), f"nanmedian dim={dim} keepdim={keepdim} values")
        d = dim % xn.ndim
        i_full = i_np if keepdim else np.expand_dims(i_np, d)
        v_full = v_np if keepdim else np.expand_dims(v_np, d)
        held = np.take_along_axis(xn, i_full, axis=d)
        assert np.isclose(held, np.broadcast_to(v_full, held.shape),
                          atol=1e-6, equal_nan=True).all(), \
            (dim, keepdim, held, v_full)

    # nanmedian.dim on NaN/+inf rows: real +inf beats the masked NaN
    xninf = np.array([[np.nan, np.inf, 1.0], [np.inf, np.nan, np.inf]])
    ref = torch.nanmedian(torch.tensor(xninf), 1)
    vals, idx = mlx_vulkan._nanmedian(mx.array(xninf), dim=1)
    assert np.array_equal(_np(vals), ref.values.numpy()), (_np(vals), ref.values)
    held = np.take_along_axis(xninf, _np(idx)[:, None], axis=1)
    assert np.isclose(held[:, 0], _np(vals), atol=1e-6, equal_nan=True).all()

    # int64 nanmedian: no NaN path, still a correct lower-middle median.
    # (the integral sort runs on an explicit CPU stream in the lowering;
    # it bypasses this call so the executor stat check does not see it)
    xi = rng.randint(0, 9, size=(3, 8)).astype(np.int64)
    ref = torch.nanmedian(torch.tensor(xi), 1)
    vals, idx = mlx_vulkan._nanmedian(mx.array(xi), dim=1)
    assert np.array_equal(_np(vals), ref.values.numpy()), (_np(vals), ref.values)
    print("test_reduction_variants PASS")


def test_upsample():
    # PT-AL-up: aten upsample family — nearest via floor index maps,
    # linear/bilinear/trilinear as separable two-tap gathers, bicubic
    # via the Keys kernel (a = -0.75). Both .default output_size and
    # .vec scale_factors paths.
    torch.manual_seed(0)
    x1 = torch.randn(1, 2, 6)
    x2 = torch.randn(1, 2, 6, 6)
    x3 = torch.randn(1, 2, 4, 5, 6)
    cases = [
        (torch.ops.aten.upsample_nearest1d.default, (x1,), {"output_size": [12]}, "upsample_nearest"),
        (torch.ops.aten.upsample_nearest1d.default, (x1,), {"output_size": [4]}, "upsample_nearest"),
        (torch.ops.aten.upsample_nearest1d.vec, (x1,), {"output_size": None, "scale_factors": [2.5]}, "upsample_nearest"),
        (torch.ops.aten.upsample_nearest2d.default, (x2,), {"output_size": [12, 9]}, "upsample_nearest"),
        (torch.ops.aten.upsample_nearest2d.default, (x2,), {"output_size": [3, 3]}, "upsample_nearest"),
        (torch.ops.aten.upsample_nearest2d.default, (x2,), {"output_size": [12, 9], "scales_h": 2.0, "scales_w": 1.5}, "upsample_nearest"),
        (torch.ops.aten.upsample_nearest2d.vec, (x2,), {"output_size": None, "scale_factors": [2.0, 0.5]}, "upsample_nearest"),
        (torch.ops.aten.upsample_nearest3d.default, (x3,), {"output_size": [8, 10, 3]}, "upsample_nearest"),
        (torch.ops.aten.upsample_linear1d.default, (x1,), {"output_size": [12], "align_corners": False}, "upsample_linear"),
        (torch.ops.aten.upsample_linear1d.default, (x1,), {"output_size": [12], "align_corners": True}, "upsample_linear"),
        (torch.ops.aten.upsample_linear1d.default, (x1,), {"output_size": [4], "align_corners": False}, "upsample_linear"),
        (torch.ops.aten.upsample_linear1d.vec, (x1,), {"output_size": None, "align_corners": False, "scale_factors": [2.0]}, "upsample_linear"),
        (torch.ops.aten.upsample_bilinear2d.default, (x2,), {"output_size": [12, 12], "align_corners": False}, "upsample_bilinear"),
        (torch.ops.aten.upsample_bilinear2d.default, (x2,), {"output_size": [12, 12], "align_corners": True}, "upsample_bilinear"),
        (torch.ops.aten.upsample_bilinear2d.default, (x2,), {"output_size": [4, 4], "align_corners": False}, "upsample_bilinear"),
        (torch.ops.aten.upsample_bilinear2d.default, (x2,), {"output_size": [7, 5], "align_corners": False, "scales_h": 1.0, "scales_w": 1.0}, "upsample_bilinear"),
        (torch.ops.aten.upsample_bilinear2d.vec, (x2,), {"output_size": None, "align_corners": False, "scale_factors": [2.0, 2.0]}, "upsample_bilinear"),
        (torch.ops.aten.upsample_trilinear3d.default, (x3,), {"output_size": [8, 10, 12], "align_corners": False}, "upsample_trilinear"),
        (torch.ops.aten.upsample_trilinear3d.default, (x3,), {"output_size": [8, 10, 12], "align_corners": True}, "upsample_trilinear"),
        (torch.ops.aten.upsample_bicubic2d.default, (x2,), {"output_size": [12, 12], "align_corners": False}, "upsample_bicubic"),
        (torch.ops.aten.upsample_bicubic2d.default, (x2,), {"output_size": [12, 12], "align_corners": True}, "upsample_bicubic"),
        (torch.ops.aten.upsample_bicubic2d.default, (x2,), {"output_size": [4, 4], "align_corners": False}, "upsample_bicubic"),
        (torch.ops.aten.upsample_nearest2d.default, (x2.bfloat16(),), {"output_size": [8, 8]}, "upsample_nearest"),
    ]
    for target, ins, kwargs, fam in cases:
        ref = target(*[a.clone() for a in ins], **kwargs)
        g = torch.fx.Graph()
        phs = [g.placeholder(f"p{i}") for i in range(len(ins))]
        n = g.call_function(target, tuple(phs), dict(kwargs))
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(*ins)
        assert stats["cpu"] == [], (stats, str(target), kwargs)
        assert any(fam in s for s in stats["mlx"]), (stats, str(target), kwargs)
        got = torch.as_tensor(out)
        tol = 3e-2 if ins[0].dtype == torch.bfloat16 else 1e-4
        assert np.allclose(got.float().numpy(), ref.float().numpy(), atol=tol), (
            str(target), kwargs,
            np.abs(got.float().numpy() - ref.float().numpy()).max())
    print("test_upsample PASS")
def test_special_zeta():
    # Q-72: aten.special_zeta lowers as Hurwitz zeta -- Euler-Maclaurin
    # (50-term sum + tail integral + three Bernoulli corrections).
    # Covers the tensor-tensor and both scalar overloads; the s->1 pole
    # falls out as +-inf through the 1/(s-1) term.
    torch.manual_seed(0)
    s_vals = torch.tensor([0.5, 1.5, 2.0, 3.7, 6.0, 0.2])
    x_vals = torch.tensor([1.0, 2.5, 1.1, 0.5, 4.0, 8.0])
    cases = [
        (torch.ops.aten.special_zeta.default, (s_vals, x_vals), {},
         "special_zeta"),
        (torch.ops.aten.special_zeta.other_scalar, (s_vals, 2.5), {},
         "special_zeta"),
        (torch.ops.aten.special_zeta.self_scalar, (1.7, x_vals), {},
         "special_zeta"),
        (torch.ops.aten.special_zeta.default,
         (torch.tensor([2.5, 8.0]), torch.tensor([0.3, 20.0])), {},
         "special_zeta"),
    ]
    for target, ins, kwargs, fam in cases:
        tin = tuple(a for a in ins if torch.is_tensor(a))
        ref = target(*[a.clone() if torch.is_tensor(a) else a
                       for a in ins], **kwargs)
        g = torch.fx.Graph()
        phs = [g.placeholder(f"p{i}") for i in range(len(tin))]
        it = iter(phs)
        args = tuple(next(it) if torch.is_tensor(a) else a for a in ins)
        n = g.call_function(target, args, dict(kwargs))
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(*tin)
        assert stats["cpu"] == [], (stats, str(target), kwargs)
        got = torch.as_tensor(out)
        assert np.allclose(got.float().numpy(), ref.float().numpy(),
                           atol=2e-4, rtol=2e-4, equal_nan=True), (
            str(target), kwargs, got, ref)
    # torch's CPU zeta only covers s > 1 with x > 0 — the impl must mirror
    # the nan/inf domain edges, not the true Hurwitz values
    z = mlx_vulkan._zeta
    g = _np(z(mx.array([0.5, -2.0]), mx.array([1.0, 3.0])))
    assert np.isnan(g).all(), g
    g = _np(z(mx.array([2.0]), mx.array([-1.0])))
    assert np.isinf(g[0]) and g[0] > 0, g
    # s < -7 refuses (too few Bernoulli terms) so the executor falls
    # back to the CPU which computes zeta(-n, x) exactly
    try:
        z(mx.array([-8.0]), mx.array([1.0]))
        raise AssertionError("s<-7 must refuse")
    except NotImplementedError:
        pass
    print("test_special_zeta PASS")


def test_special_gamma_family():
    # w7W pt-27: composed special functions. lgamma uses the Lanczos g=7
    # approximation + reflection; digamma reflects negative args, recurs
    # to w>=6 and applies the asymptotic series; erfcx switches to its
    # asymptotic series where f32 erf saturates. Edge cases match aten:
    # lgamma/digamma poles at nonpositive integers, entr's -inf/zero/pos
    # split, and erfc/ndtr are thin erf compositions.
    torch.manual_seed(0)
    S = torch.ops.aten
    x = torch.randn(4, 6) * 2
    xneg = -torch.rand(5) * 8 - 0.3  # negative non-integers
    cases = [
        (S.erfc.default, (x,), {}, "erfc", 1e-5),
        (S.erfc.default, (x * 3,), {}, "erfc", 1e-5),
        (S.erfinv.default, (torch.rand(8) * 1.8 - 0.9,), {}, "erfinv", 1e-5),
        (S.lgamma.default, (torch.rand(8) * 20 + 0.6,), {}, "lgamma", 1e-4),
        (S.lgamma.default, (xneg,), {}, "lgamma", 1e-4),
        (S.lgamma.default, (torch.tensor([-2., -1., 0., 1., 5.]),), {},
         "lgamma", 1e-4),
        (S.digamma.default, (torch.rand(8) * 20 + 0.05,), {}, "digamma", 5e-4),
        (S.digamma.default, (xneg,), {}, "digamma", 5e-3),
        (S.digamma.default, (torch.tensor([0., 1., 2.]),), {}, "digamma", 5e-4),
        (S.mvlgamma.default, (torch.rand(6) * 10 + 3,), {"p": 2},
         "mvlgamma", 1e-4),
        (S.mvlgamma.default, (torch.rand(6) * 10 + 4,), {"p": 4},
         "mvlgamma", 1e-4),
        (S.special_entr.default,
         (torch.tensor([-1., 0., 0.5, 1., 2.]),), {}, "special_entr", 1e-5),
        (S.special_ndtr.default, (x,), {}, "special_ndtr", 1e-5),
        (S.special_ndtr.default, (x * 4,), {}, "special_ndtr", 1e-5),
        (S.special_erfcx.default, (torch.randn(8) * 2,), {},
         "special_erfcx", 1e-4),
        (S.special_erfcx.default, (torch.rand(8) * 10 + 4,), {},
         "special_erfcx", 1e-4),
    ]
    for target, ins, kwargs, fam, tol in cases:
        ref = target(*[a.clone() for a in ins], **kwargs)
        g = torch.fx.Graph()
        phs = [g.placeholder(f"p{i}") for i in range(len(ins))]
        n = g.call_function(target, tuple(phs), dict(kwargs))
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(*ins)
        assert stats["cpu"] == [], (stats, str(target), kwargs)
        assert any(fam in s for s in stats["mlx"]), (stats, str(target))
        got = torch.as_tensor(out)
        refn = ref.float().numpy()
        gotn = got.float().numpy()
        ok = np.isclose(gotn, refn, atol=tol, rtol=tol)
        both_inf = np.isinf(gotn) & np.isinf(refn) & (np.sign(gotn) == np.sign(refn))
        both_nan = np.isnan(gotn) & np.isnan(refn)
        assert np.all(ok | both_inf | both_nan), (
            str(target), kwargs, got, ref)
    print("test_special_gamma_family PASS")


def test_forward_losses():
    # w7W pt-26: forward-loss extras. nll_loss2d_forward is the N-d
    # (N,C,...) form of nll_loss and returns (loss, total_weight);
    # log_sigmoid_forward returns (log_sigmoid(x), exp(-|x|) buffer);
    # multilabel_margin_loss_forward returns (loss, is_target) where
    # loss[n] = (1/C) * sum over target slots t and non-target classes i
    # of relu(1 - (x[t] - x[i])).
    torch.manual_seed(0)
    S = torch.ops.aten
    x4 = torch.randn(2, 3, 4, 4)
    t4 = torch.randint(0, 3, (2, 4, 4))
    t4[0, 0, 0] = -100
    xl = torch.randn(6)
    xm = torch.randn(3, 5)
    tm = torch.tensor([[0, 2, -1, -1, -1], [1, 3, 4, -1, -1],
                       [2, -1, -1, -1, -1]])
    x2 = torch.randn(4, 3)
    t2 = torch.randint(0, 3, (4,))
    cases = [
        (S.nll_loss2d_forward.default, (x4, t4),
         {"weight": None, "reduction": 1, "ignore_index": -100}, "nll_loss2d"),
        (S.nll_loss2d_forward.default, (x4, t4),
         {"weight": None, "reduction": 2, "ignore_index": -100}, "nll_loss2d"),
        (S.nll_loss2d_forward.default, (x4, t4),
         {"weight": None, "reduction": 0, "ignore_index": -100}, "nll_loss2d"),
        (S.log_sigmoid_forward.default, (xl,), {}, "log_sigmoid_forward"),
        (S.multilabel_margin_loss_forward.default, (xm, tm),
         {"reduction": 0}, "multilabel_margin"),
        (S.multilabel_margin_loss_forward.default, (xm, tm),
         {"reduction": 1}, "multilabel_margin"),
        (S.multilabel_margin_loss_forward.default, (xm, tm),
         {"reduction": 2}, "multilabel_margin"),
        # the 2-D form still routes through the same shared helper
        (S.nll_loss_forward.default, (x2, t2),
         {"weight": None, "reduction": 1, "ignore_index": -100}, "nll_loss"),
    ]
    for target, ins, kwargs, fam in cases:
        ref = target(*[a.clone() for a in ins], **kwargs)
        g = torch.fx.Graph()
        phs = [g.placeholder(f"p{i}") for i in range(len(ins))]
        n = g.call_function(target, tuple(phs), dict(kwargs))
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(*ins)
        assert stats["cpu"] == [], (stats, str(target), kwargs)
        assert any(fam in s for s in stats["mlx"]), (stats, str(target))
        outs = out if isinstance(out, (tuple, list)) else (out,)
        refs = ref if isinstance(ref, (tuple, list)) else (ref,)
        for got_t, ref_t in zip(outs, refs):
            got = torch.as_tensor(got_t)
            assert np.allclose(got.float().numpy(), ref_t.float().numpy(),
                               atol=1e-5), (str(target), kwargs, got, ref_t)
    print("test_forward_losses PASS")

def test_nanmean_family():
    # Q-13: aten.nanmean — mean over non-NaN cells only, dim/keepdim like
    # nansum; all-NaN slices give NaN like torch; dtype is an output cast.
    import mlx.core as mx

    x = torch.tensor([[1.0, float("nan"), 3.0], [float("nan"), float("nan"), 6.0]])
    got = mlx_vulkan.ATEN_TABLE["nanmean"](mx.array(x.numpy()))
    assert np.allclose(_np(got), torch.nanmean(x).numpy(), atol=1e-6), "nanmean all-cells"
    for dim, kd in ((0, False), (0, True), (1, False), (1, True), (-1, False)):
        ref = torch.nanmean(x, dim=dim, keepdim=kd)
        got = mlx_vulkan.ATEN_TABLE["nanmean"](mx.array(x.numpy()), dim, keepdim=kd)
        assert np.allclose(_np(got), ref.numpy(), atol=1e-6, equal_nan=True), (dim, kd)
    got = mlx_vulkan.ATEN_TABLE["nanmean"](mx.array(x.numpy()), 1, dtype=torch.float32)
    assert _np(got).dtype == np.float32, "nanmean dtype cast"
    # nan_to_num/nansum regression pins alongside the new nanmean
    filled = mlx_vulkan.ATEN_TABLE["nan_to_num"](mx.array(x.numpy()))
    assert np.array_equal(_np(filled), np.array([[1.0, 0.0, 3.0], [0.0, 0.0, 6.0]])), "nan_to_num regressed"
    assert float(_np(filled)[0][1]) == 0.0, "nan_to_num nan cell"
    s = mlx_vulkan.ATEN_TABLE["nansum"](mx.array(x.numpy()), 1)
    assert np.allclose(_np(s), [4.0, 6.0], atol=1e-6), "nansum per-row"
    print("test_nanmean_family PASS")


def test_nan_family_policy_deferrals():
    # Q-13: NaN-policy cases the lowering cannot match defer to the CPU op —
    # nanmean takes floating inputs only (int/bool/complex raise in torch),
    # nansum refuses complex; deferring lets torch raise its own error rather
    # than the lowering silently differing.
    import mlx.core as mx

    def _exec(target, args, kwargs=None):
        g = torch.fx.Graph()
        phs = [g.placeholder(f"p{i}") for i in range(len(args))]
        n = g.call_function(target, tuple(phs), kwargs or {})
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        return run(*args), stats

    xi = torch.tensor([1, 2, 3])
    xb = torch.tensor([True, False, True])
    xc = torch.tensor([1 + 2j, float("nan") * 1j], dtype=torch.complex64)
    # the lowering itself refuses: _raise (NotImplementedError) at the table
    for fam, args in (("nanmean", (mx.array([1, 2, 3]),)),
                      ("nanmean", (mx.array([True, False]),)),
                      ("nansum", (mx.array([1 + 2j]),)),):
        try:
            mlx_vulkan.ATEN_TABLE[fam](*args)
            raise AssertionError(f"{fam} lowering should refuse {args[0].dtype}")
        except NotImplementedError:
            pass
    # through the executor the real torch error surfaces (deferral, not a
    # silently-wrong on-device answer)
    for target, bad in ((torch.ops.aten.nanmean.default, xi),
                        (torch.ops.aten.nanmean.default, xb),
                        (torch.ops.aten.nanmean.default, xc),
                        (torch.ops.aten.nansum.default, xc)):
        try:
            _exec(target, (bad,))
            raise AssertionError(f"{target} on {bad.dtype} should raise torch's error")
        except AssertionError:
            raise
        except Exception:
            pass
    # nanmean's non-floating dtype arg defers the same way
    try:
        _exec(torch.ops.aten.nanmean.default,
              (torch.tensor([1.0, float("nan")]),), {"dtype": torch.int32})
        raise AssertionError("nanmean dtype=int32 should raise torch's error")
    except AssertionError:
        raise
    except Exception:
        pass
    # nansum integer/bool inputs stay on-device and promote to int64
    # (torch.sum's rule); nansum dtype=int32 on floats lowers too
    for bad in (xi, xb):
        out, stats = _exec(torch.ops.aten.nansum.default, (bad,))
        assert out.dtype == torch.int64 and int(out) == int(torch.nansum(bad)), (bad.dtype, out)
        assert stats["cpu"] == [], stats
    out, stats = _exec(torch.ops.aten.nansum.default,
                       (torch.tensor([1.0, float("nan"), 3.0]),), {"dtype": torch.int32})
    assert out.dtype == torch.int32 and stats["cpu"] == [], (out, stats)
    print("test_nan_family_policy_deferrals PASS")


def test_nan_inf_sign_family():
    # Q-17b: isnan/isinf/isposinf/isneginf/sign/sgn — NaN/inf/-0.0 semantics
    # per aten on this build: sign(0)=0, sign(-0.0)=0.0, sign(NaN)=0.0,
    # isinf family exact on +-inf, sgn identical to sign on real inputs.
    # (#1303: the row's stated sign(NaN)=NaN contract was wrong — aten
    # returns 0.0 at NaN input positions, and mx.sign agrees.)
    import mlx.core as mx

    vals = [0.0, -0.0, float("nan"), float("inf"), float("-inf"), 1.5, -2.5]
    x = torch.tensor(vals)
    cases = [
        ("isnan", torch.isnan, mx.isnan),
        ("isinf", torch.isinf, mx.isinf),
        ("isposinf", torch.ops.aten.isposinf.default, mx.isposinf),
        ("isneginf", torch.ops.aten.isneginf.default, mx.isneginf),
        ("sign", torch.sign, mx.sign),
        ("sgn", torch.sgn, mx.sign),
    ]
    for name, t_op, mx_op in cases:
        got = mlx_vulkan.ATEN_TABLE[name](mx.array(vals))
        ref = t_op(x)
        assert np.array_equal(_np(got), ref.numpy()), (name, _np(got), ref.numpy())
    # point semantics per aten
    got_sign = mlx_vulkan.ATEN_TABLE["sign"](mx.array(vals))
    sv = [_np(got_sign)[i] for i in range(len(vals))]
    assert sv[0] == 0.0 and sv[1] == 0.0, (sv[0], sv[1])
    assert sv[2] == 0.0, sv[2]  # aten: sign(NaN) = 0.0
    assert sv[3] == 1.0 and sv[4] == -1.0, (sv[3], sv[4])
    # int input: sign returns int tensor, sgn likewise
    xi = torch.tensor([-3, 0, 5])
    gi = mlx_vulkan.ATEN_TABLE["sign"](mx.array(xi))
    assert np.array_equal(_np(gi), torch.sign(xi).numpy())
    # Q-54: the same six ops through make_executor — the happy path stays
    # on-device (zero CPU fallback) with exact aten parity, including the
    # non-float inputs upstream predicates serve natively (int/bool ->
    # all-false masks, bool sign is the identity). f32 inputs: the GPU
    # wheel has no f64 storage dtype.
    xf = x.float()
    xb = torch.tensor([True, False, True])
    exec_cases = [
        (torch.ops.aten.isnan.default, (xf,), "isnan"),
        (torch.ops.aten.isinf.default, (xf,), "isinf"),
        (torch.ops.aten.isposinf.default, (xf,), "isposinf"),
        (torch.ops.aten.isneginf.default, (xf,), "isneginf"),
        (torch.ops.aten.sign.default, (xf,), "sign"),
        (torch.ops.aten.sgn.default, (xf,), "sgn"),
        (torch.ops.aten.isnan.default, (xi,), "isnan"),
        (torch.ops.aten.isinf.default, (xi,), "isinf"),
        (torch.ops.aten.isposinf.default, (xi,), "isposinf"),
        (torch.ops.aten.isneginf.default, (xi,), "isneginf"),
        (torch.ops.aten.sign.default, (xi,), "sign"),
        (torch.ops.aten.sgn.default, (xi,), "sgn"),
        (torch.ops.aten.isnan.default, (xb,), "isnan"),
        (torch.ops.aten.isinf.default, (xb,), "isinf"),
        (torch.ops.aten.sign.default, (xb,), "sign"),
        (torch.ops.aten.sgn.default, (xb,), "sgn"),
    ]
    for target, ins, fam in exec_cases:
        ref = target(*[a.clone() if isinstance(a, torch.Tensor) else a for a in ins])
        g = torch.fx.Graph()
        phs = [g.placeholder(f"p{i}") for i in range(len(ins))]
        n = g.call_function(target, tuple(phs), {})
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(*ins)
        assert stats["cpu"] == [], (stats, str(target))
        assert any(fam in s for s in stats["mlx"]), (stats, str(target))
        got = torch.as_tensor(out)
        assert got.dtype == ref.dtype, (str(target), got.dtype, ref.dtype)
        assert np.array_equal(got.numpy(), ref.numpy()), (str(target), got, ref)
    print("test_nan_inf_sign_family PASS")



def test_diag_trace_residue():
    # Q-65 slot: the diag/trace index family + elementwise residue.
    # diag extract uses closed-form flat indices; diag_embed pads + masks
    # (no nonzero needed — the output shape is data-independent);
    # fmod is the C trunc remainder, not Python floor-mod.
    torch.manual_seed(0)
    v = torch.randn(4)
    x23 = torch.randn(2, 3)
    x34 = torch.randn(3, 4)
    x44 = torch.randn(4, 4)
    x235 = torch.randn(2, 3, 5)
    cases = [
        (torch.ops.aten.diag.default, (v,), {"diagonal": 0}, "diag"),
        (torch.ops.aten.diag.default, (v,), {"diagonal": 1}, "diag"),
        (torch.ops.aten.diag.default, (v,), {"diagonal": -2}, "diag"),
        (torch.ops.aten.diag.default, (x23,), {"diagonal": 0}, "diag"),
        (torch.ops.aten.diag.default, (x23,), {"diagonal": 1}, "diag"),
        (torch.ops.aten.diag.default, (x23,), {"diagonal": -1}, "diag"),
        (torch.ops.aten.diag.default, (x44.bfloat16(),), {"diagonal": 0}, "diag"),
        (torch.ops.aten.diag_embed.default, (v,), {"offset": 0}, "diag_embed"),
        (torch.ops.aten.diag_embed.default, (x235,), {"offset": 1}, "diag_embed"),
        (torch.ops.aten.diag_embed.default, (x235,), {"offset": -1, "dim1": 0, "dim2": 2}, "diag_embed"),
        (torch.ops.aten.trace.default, (x44,), {}, "trace"),
        (torch.ops.aten.trace.default, (x23,), {}, "trace"),
        (torch.ops.aten.lerp.Tensor, (x23, x44[:2, :3], torch.rand(2, 3)), {}, "lerp"),
        (torch.ops.aten.lerp.Scalar, (x23, x44[:2, :3], 0.25), {}, "lerp"),
        (torch.ops.aten.hypot.default, (x23, x44[:2, :3]), {}, "hypot"),
        (torch.ops.aten.sinc.default, (torch.tensor([0.0, 1.0, -2.5]),), {}, "sinc"),
        (torch.ops.aten.fmod.Tensor, (x23, x44[:2, :3]), {}, "fmod"),
        (torch.ops.aten.fmod.Scalar, (x23, -2.0), {}, "fmod"),
        (torch.ops.aten.fliplr.default, (x23,), {}, "fliplr"),
        (torch.ops.aten.fliplr.default, (x235,), {}, "fliplr"),
        (torch.ops.aten.flipud.default, (x23,), {}, "flipud"),
        (torch.ops.aten.flipud.default, (x235,), {}, "flipud"),
        (torch.ops.aten.flipud.default, (v,), {}, "flipud"),
    ]
    for target, ins, kwargs, fam in cases:
        ref = target(*[a.clone() if isinstance(a, torch.Tensor) else a for a in ins], **kwargs)
        g = torch.fx.Graph()
        phs = [g.placeholder(f"p{i}") for i in range(len(ins))]
        n = g.call_function(target, tuple(phs), dict(kwargs))
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(*ins)
        assert stats["cpu"] == [], (stats, str(target), kwargs)
        assert any(fam in s for s in stats["mlx"]), (stats, str(target), kwargs)
        got = torch.as_tensor(out)
        if ref.dtype != torch.bfloat16:
            assert got.dtype == ref.dtype, (str(target), kwargs, got.dtype, ref.dtype)
        tol = 2e-2 if ins[0].dtype == torch.bfloat16 else 1e-5
        assert np.allclose(got.float().numpy(), ref.float().numpy(), atol=tol), (
            str(target), kwargs, got, ref)
    # tril_indices/triu_indices produce a (2, K) index tensor — shape is
    # data-independent, so unlike nonzero they can lower.
    for target, ins, kwargs, fam in [
        (torch.ops.aten.tril_indices.default, (3, 4), {}, "tril_indices"),
        (torch.ops.aten.tril_indices.default, (3, 4), {"offset": 1}, "tril_indices"),
        (torch.ops.aten.tril_indices.default, (3, 4), {"offset": -2}, "tril_indices"),
        (torch.ops.aten.triu_indices.default, (3, 4), {}, "triu_indices"),
        (torch.ops.aten.triu_indices.default, (3, 4), {"offset": -1}, "triu_indices"),
        (torch.ops.aten.triu_indices.default, (4, 3), {"offset": 2}, "triu_indices"),
    ]:
        ref = target(*ins, **kwargs)
        g = torch.fx.Graph()
        phs = [g.placeholder(f"p{i}") for i in range(len(ins))]
        n = g.call_function(target, tuple(phs), dict(kwargs))
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(*ins)
        assert stats["cpu"] == [], (stats, str(target), kwargs)
        got = torch.as_tensor(out)
        assert torch.equal(got, ref), (str(target), kwargs, got, ref)
    print("test_diag_trace_residue PASS")



def test_fold_unfold():
    """PT-IM-b: aten.unfold (Tensor.unfold sliding windows) + the
    im2col/col2im pair (torch.nn.functional.unfold/torch.nn.functional.fold, ViT patch embedding) lower with
    fp32 parity vs torch CPU."""
    rng = np.random.RandomState(7)

    def fx_fn(target, ins, kwargs, method=None):
        g = torch.fx.Graph()
        phs = [g.placeholder(f"p{i}")
               for i in range(1 if method is not None else len(ins))]
        if method is not None:
            n = g.call_method(method, (phs[0],) + tuple(ins[1:]), kwargs)
        else:
            n = g.call_function(target, tuple(phs), kwargs)
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        return mlx_vulkan.make_executor(gm)

    def check(name, out, ref, stats):
        assert stats["cpu"] == [], (name, stats)
        o = torch.as_tensor(out).float()
        r = torch.as_tensor(ref).float()
        assert o.shape == r.shape, (name, o.shape, r.shape)
        assert np.allclose(o.numpy(), r.numpy(), atol=1e-5), \
            (name, np.abs(o.numpy() - r.numpy()).max())

    # aten.unfold / Tensor.unfold: dim shrinks to n windows, `size` axis
    # appended last; overlapping (step<size) and negative dims.
    x = torch.tensor(rng.randn(2, 3, 10).astype(np.float32))
    for d, s, st in [(2, 4, 2), (2, 4, 4), (-1, 3, 1), (1, 2, 1), (2, 10, 1)]:
        ref = x.unfold(d, s, st)
        for tgt in (torch.ops.aten.unfold, "method"):
            if tgt == "method":
                run, stats = fx_fn(None, (x, d, s, st), {}, method="unfold")
                out = run(x)
            else:
                run, stats = fx_fn(tgt, (x,), {"dimension": d, "size": s, "step": st})
                out = run(x)
            check(f"unfold{d},{s},{st}", out, ref, stats)
    print("unfold PASS")

    # aten.im2col / torch.nn.functional.unfold: ViT patch-embedding cells — non-overlapping
    # kernel==stride, overlapping, padding, dilation, asymmetric params.
    for shape, ks, dl, pd, st in [
        ((1, 3, 8, 8), 2, 1, 0, 2),    # ViT patchify
        ((1, 2, 8, 8), 4, 1, 0, 4),
        ((2, 3, 7, 9), 3, 1, 0, 1),    # overlap stride 1
        ((1, 2, 9, 9), 3, 1, 1, 2),    # padding
        ((1, 2, 12, 12), 3, 2, 0, 2),  # dilation
        ((1, 2, 8, 8), (2, 3), 1, (1, 0), (2, 1)),  # asymmetric
    ]:
        xx = torch.tensor(rng.randn(*shape).astype(np.float32))
        ref = torch.nn.functional.unfold(xx, ks, dilation=dl, padding=pd, stride=st)
        run, stats = fx_fn(torch.nn.functional.unfold, (xx,), {"kernel_size": ks, "dilation": dl,
                                             "padding": pd, "stride": st})
        check(f"im2col{shape}", run(xx), ref, stats)
        run, stats = fx_fn(torch.ops.aten.im2col, (xx,), {"kernel_size": [ks] * 2 if isinstance(ks, int) else list(ks),
                                                          "dilation": [dl] * 2, "padding": [pd] * 2 if isinstance(pd, int) else list(pd),
                                                          "stride": [st] * 2 if isinstance(st, int) else list(st)})
        check(f"aten.im2col{shape}", run(xx), ref, stats)
    print("im2col PASS")

    # aten.col2im / torch.nn.functional.fold: the accumulating inverse — overlap sums land on
    # a strided output grid.
    for osz, ks, dl, pd, st in [
        ((8, 8), 2, 1, 0, 2),
        ((7, 9), 3, 1, 0, 1),    # heavy overlap
        ((9, 9), 3, 1, 1, 2),
        ((12, 12), 3, 2, 0, 2),  # dilation
        ((11, 10), 3, 1, 2, 3),  # stride 3 + pad 2
    ]:
        kk, dd, pp, ss = (np.atleast_1d(v).astype(int) for v in (ks, dl, pd, st))
        kk = [int(v) for v in (kk.tolist() * 2 if len(kk) == 1 else kk)]
        L = int(np.prod([(osz[i] + 2 * (pp[i] if len(pp) > 1 else pp[0])
                          - (dd[i] if len(dd) > 1 else dd[0]) * (kk[i] - 1) - 1)
                         // (ss[i] if len(ss) > 1 else ss[0]) + 1 for i in range(2)]))
        xx = torch.tensor(rng.randn(1, 2 * int(np.prod(kk)), L).astype(np.float32))
        ref = torch.nn.functional.fold(xx, osz, ks, dilation=dl, padding=pd, stride=st)
        run, stats = fx_fn(torch.nn.functional.fold, (xx,), {"output_size": list(osz), "kernel_size": ks,
                                          "dilation": dl, "padding": pd, "stride": st})
        check(f"col2im{osz}", run(xx), ref, stats)
        run, stats = fx_fn(torch.ops.aten.col2im, (xx,),
                           {"output_size": list(osz), "kernel_size": kk,
                            "dilation": [dl] * 2, "padding": [pd] * 2 if isinstance(pd, int) else list(pd),
                            "stride": [st] * 2 if isinstance(st, int) else list(st)})
        check(f"aten.col2im{osz}", run(xx), ref, stats)
    print("col2im PASS")

    # round-trip: fold(unfold(x)) == x * hit-count (same mx pipeline both ways)
    xx = torch.tensor(rng.randn(1, 2, 8, 8).astype(np.float32))
    ref = torch.nn.functional.fold(torch.nn.functional.unfold(xx, 3, padding=1), (8, 8), 3, padding=1)
    run, stats = fx_fn(torch.nn.functional.unfold, (xx,), {"kernel_size": 3, "padding": 1})
    cols = torch.as_tensor(run(xx))
    run, stats = fx_fn(torch.nn.functional.fold, (cols,), {"output_size": [8, 8], "kernel_size": 3, "padding": 1})
    check("roundtrip", run(cols), ref, stats)
    print("test_fold_unfold PASS")


def test_view_misc_family():
    # PT-AL-tf: misc forwards - trace, tri-index grids, unfold, unsafe
    # splits, *_copy view aliases, copy, to_dense, zero, trunc,
    # masked_select, nonzero, view_as_real/complex.
    torch.manual_seed(0)
    a = torch.ops.aten
    sq = torch.randn(3, 3)
    rect = torch.randn(3, 4)
    y = torch.randn(2, 5)
    m3 = torch.tensor([[True, False], [False, True]])
    cmp2 = torch.complex(torch.ones(2, 3), torch.zeros(2, 3))
    cases = [
        (a.trace.default, (sq,), {}, "trace"),
        (a.tril_indices.default, (3, 4), {}, "tril_indices"),
        (a.tril_indices.default, (3, 4), {"offset": 1}, "tril_indices"),
        (a.triu_indices.default, (3, 4), {}, "triu_indices"),
        (a.triu_indices.default, (3, 4), {"offset": -1}, "triu_indices"),
        (a.unfold.default, (y, 1, 2, 1), {}, "unfold"),
        (a.unfold_copy.default, (y, 1, 2, 1), {}, "unfold_copy"),
        (a.unsafe_chunk.default, (torch.randn(7, 3), 3, 0), {}, "unsafe_chunk"),
        (a.unsafe_split_with_sizes.default,
         (torch.randn(7, 3), [2, 4, 1], 0), {}, "unsafe_split_with_sizes"),
        (a.unsqueeze_copy.default, (y, 1), {}, "unsqueeze_copy"),
        (a.view_copy.default, (y, (5, 2)), {}, "view_copy"),
        (a.copy.default, (rect, torch.ones(3, 4)), {}, "copy"),
        (a.to_dense.default, (rect,), {}, "to_dense"),
        (a.zero.default, (rect,), {}, "zero"),
        (a.trunc.default, (torch.tensor([-1.7, 1.7, -0.3, 0.9]),), {}, "trunc"),
        (a.masked_select.default, (torch.tensor([[1., 2.], [3., 4.]]), m3),
         {}, "masked_select"),
        (a.masked_select.default,
         (torch.tensor([[1., 2.], [3., 4.]]), torch.tensor([True, False])),
         {}, "masked_select"),
        (a.nonzero.default, (torch.tensor([[0., 5.], [7., 0.]]),), {}, "nonzero"),
        (a.nonzero_numpy.default, (torch.tensor([[0., 5.], [7., 0.]]),),
         {}, "nonzero_numpy"),
        (a.view_as_real.default, (cmp2,), {}, "view_as_real"),
        (a.view_as_complex.default, (torch.randn(2, 3, 2),), {},
         "view_as_complex"),
    ]
    for target, ins, kwargs, fam in cases:
        ref = target(*ins, **kwargs)
        t_ins = tuple(t for t in ins if isinstance(t, torch.Tensor))
        g = torch.fx.Graph()
        phs, j = [], 0
        args = []
        for v in ins:
            if isinstance(v, torch.Tensor):
                args.append(g.placeholder(f"p{j}")); j += 1
            else:
                args.append(v)
        n = g.call_function(target, tuple(args), dict(kwargs))
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(*t_ins)
        assert stats["cpu"] == [], (stats, str(target), kwargs)
        assert any(fam in s for s in stats["mlx"]), (stats, str(target), kwargs)
        refs = list(ref) if isinstance(ref, (tuple, list)) else [ref]
        outs = list(out) if isinstance(out, (tuple, list)) else [out]
        assert len(outs) == len(refs), (str(target), kwargs, len(outs), len(refs))
        for i, (o, r) in enumerate(zip(outs, refs)):
            got = torch.as_tensor(np.array(o))
            assert np.allclose(got.float().numpy(), r.float().numpy(),
                               atol=1e-5), (str(target), kwargs, i, got, r)
    print("test_view_misc_family PASS")


def test_activation_forwards():
    # Activation forwards census piece: leaky_relu (custom slope +
    # in-place), hardtanh (default and custom bounds), relu6, prelu
    # (scalar and per-channel weight), threshold (edge at x == t ->
    # value). fp32 parity vs torch CPU through the executor; the
    # lowered path must stay on mx with zero CPU fallback.
    torch.manual_seed(0)
    x = torch.tensor([-3.0, -1.0, -0.25, 0.0, 0.25, 1.0, 3.0],
                     dtype=torch.float32)
    x4 = torch.tensor([[[[-1.0, 2.0]], [[3.0, -4.0]]],
                       [[[-0.5, 0.5]], [[2.5, -2.5]]]], dtype=torch.float32)
    w_scalar = torch.tensor([0.15], dtype=torch.float32)
    w_chan = torch.tensor([0.1, 0.4], dtype=torch.float32)
    cases = [
        (torch.ops.aten.leaky_relu.default, (x,), {}, "leaky_relu"),
        (torch.ops.aten.leaky_relu.default, (x,), {"negative_slope": 0.2},
         "leaky_relu"),
        (torch.ops.aten.leaky_relu_.default, (x,), {}, "leaky_relu"),
        (torch.ops.aten.hardtanh.default, (x,), {}, "hardtanh"),
        (torch.ops.aten.hardtanh.default, (x,),
         {"min_val": -0.5, "max_val": 0.5}, "hardtanh"),
        (torch.ops.aten.hardtanh_.default, (x,), {}, "hardtanh"),
        (torch.ops.aten.relu6.default, (x,), {}, "relu6"),
        (torch.ops.aten.prelu.default, (x4, w_scalar), {}, "prelu"),
        (torch.ops.aten.prelu.default, (x4, w_chan), {}, "prelu"),
        (torch.ops.aten.threshold.default, (x, 0.0, -1.0), {}, "threshold"),
        (torch.ops.aten.threshold.default, (x, 0.5, 9.0), {}, "threshold"),
        (torch.ops.aten.threshold_.default, (x, 0.0, -1.0), {}, "threshold"),
    ]
    for target, ins, kwargs, fam in cases:
        ref = target(*[a.clone() if torch.is_tensor(a) else a
                       for a in ins], **kwargs)
        g = torch.fx.Graph()
        phs = [g.placeholder(f"p{i}") for i in range(len(ins))]
        n = g.call_function(target, tuple(phs), dict(kwargs))
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(*ins)
        assert stats["cpu"] == [], (stats, str(target), kwargs)
        assert any(fam in s for s in stats["mlx"]), (stats, str(target), kwargs)
        got = torch.as_tensor(out)
        assert np.allclose(got.float().numpy(), ref.float().numpy(),
                           atol=1e-5), (str(target), kwargs, got, ref)
    print("test_activation_forwards PASS")


def test_def_binding_identity():
    # One def per name: the module bindings are main's surviving impls
    # (float-refusing bitwise_not, CF-based erfcx), not shadow copies.
    import inspect
    bn_src = inspect.getsource(mlx_vulkan._bitwise_not)
    assert "_raise" in bn_src and "logical_not" in bn_src
    assert "-a - 1" not in bn_src
    assert "_erfcx_cf" in inspect.getsource(mlx_vulkan._erfcx)


def test_comparison_bitwise_extras():
    # PT-AL-h: comparison/bitwise extras — ge/le aliases plus every
    # in-place comparison and logical variant, isneginf/isposinf, and
    # the bitwise not/shift/or/xor family. In-place comparison ops cast
    # the bool result back into the dest dtype like aten (ge_ on a
    # float tensor writes 1.0/0.0 floats).
    torch.manual_seed(0)
    xf = torch.tensor([-1.0, 0.0, 0.5, 2.0, 1e6])
    yf = torch.tensor([-1.0, 0.5, 0.5, -2.0, 1e5])
    xi = torch.tensor([0b1100, 0b1010, 7, -3], dtype=torch.int32)
    yi = torch.tensor([0b1010, 0b1100, 2, 1], dtype=torch.int32)
    xb = torch.tensor([True, False, True, False])
    yb = torch.tensor([True, True, False, False])
    xe = torch.tensor([float("-inf"), -1.0, 0.0,
                       float("nan"), float("inf")])
    cases = [
        (torch.ops.aten.greater_equal.Tensor, (xf, yf), {}, "greater_equal"),
        (torch.ops.aten.greater_equal.Tensor, (xi, yi), {}, "greater_equal"),
        (torch.ops.aten.less_equal.Tensor, (xf, yf), {}, "less_equal"),
        (torch.ops.aten.less_equal.Tensor, (xi, yi), {}, "less_equal"),
        (torch.ops.aten.logical_xor.default, (xb, yb), {}, "logical_xor"),
        (torch.ops.aten.logical_xor.default, (xf, yf), {}, "logical_xor"),
        (torch.ops.aten.isneginf.default, (xe,), {}, "isneginf"),
        (torch.ops.aten.isposinf.default, (xe,), {}, "isposinf"),
        (torch.ops.aten.bitwise_not.default, (xi,), {}, "bitwise_not"),
        (torch.ops.aten.bitwise_not.default, (xb,), {}, "bitwise_not"),
        (torch.ops.aten.bitwise_not_.default, (xi,), {}, "bitwise_not_"),
        (torch.ops.aten.bitwise_left_shift.Tensor, (xi, yi), {},
         "bitwise_left_shift"),
        (torch.ops.aten.bitwise_left_shift_.Tensor, (xi, yi), {},
         "bitwise_left_shift_"),
        (torch.ops.aten.bitwise_right_shift.Tensor, (xi, yi), {},
         "bitwise_right_shift"),
        (torch.ops.aten.bitwise_right_shift_.Tensor, (xi, yi), {},
         "bitwise_right_shift_"),
        (torch.ops.aten.bitwise_or_.Tensor, (xi, yi), {}, "bitwise_or_"),
        (torch.ops.aten.bitwise_xor_.Tensor, (xi, yi), {}, "bitwise_xor_"),
        # in-place comparisons: bool dest keeps bool, float dest gets
        # the bool result cast back like aten
        (torch.ops.aten.ge_.Tensor, (xb, yb), {}, "ge_"),
        (torch.ops.aten.ge_.Tensor, (xf.clone(), yf), {}, "ge_"),
        (torch.ops.aten.le_.Tensor, (xb, yb), {}, "le_"),
        (torch.ops.aten.gt_.Tensor, (xb, yb), {}, "gt_"),
        (torch.ops.aten.lt_.Tensor, (xb, yb), {}, "lt_"),
        (torch.ops.aten.eq_.Tensor, (xb, yb), {}, "eq_"),
        (torch.ops.aten.not_equal_.Tensor, (xb, yb), {}, "not_equal_"),
        (torch.ops.aten.greater_.Tensor, (xb, yb), {}, "greater_"),
        (torch.ops.aten.less_.Tensor, (xb, yb), {}, "less_"),
        (torch.ops.aten.greater_equal_.Tensor, (xb, yb), {},
         "greater_equal_"),
        (torch.ops.aten.less_equal_.Tensor, (xb, yb), {},
         "less_equal_"),
        (torch.ops.aten.logical_xor_.default, (xb, yb), {},
         "logical_xor_"),
        (torch.ops.aten.logical_and_.default, (xb, yb), {},
         "logical_and_"),
        (torch.ops.aten.logical_and_.default, (xf.clone(), yf), {},
         "logical_and_"),
        (torch.ops.aten.logical_or_.default, (xb, yb), {},
         "logical_or_"),
        (torch.ops.aten.logical_not_.default, (xb,), {}, "logical_not_"),
    ]
    for target, ins, kwargs, fam in cases:
        ref = target(*[a.clone() for a in ins], **kwargs)
        g = torch.fx.Graph()
        phs = [g.placeholder(f"p{i}") for i in range(len(ins))]
        n = g.call_function(target, tuple(phs), dict(kwargs))
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(*ins)
        assert stats["cpu"] == [], (stats, str(target), kwargs)
        assert any(fam in s for s in stats["mlx"]), (stats, str(target), kwargs)
        got = torch.as_tensor(out)
        assert torch.equal(got, ref) or np.allclose(
            got.float().numpy(), ref.float().numpy(), atol=1e-5), (
            str(target), got, ref)
    print("test_comparison_bitwise_extras PASS")



def test_set_extras():
    # isin / index_reduce(+_) / nansum / dist / to_dense / zero / fill /
    # trunc-fix family parity vs torch CPU.
    def run_fx(target, argmask, kwargs, *ins):
        # argmask: None marks a placeholder slot fed by the next tensor
        # in ins; any other entry is a literal positional arg.
        g = torch.fx.Graph()
        phs = [g.placeholder(f"p{i}") for i in range(len(ins))]
        it = iter(phs)
        cargs = tuple(next(it) if m is None else m for m in argmask)
        n = g.call_function(target, cargs, dict(kwargs))
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(*[a.clone() for a in ins])
        assert stats["cpu"] == [], (stats, str(target))
        it2 = iter([a.clone() for a in ins])
        rargs = tuple(next(it2) if m is None else m for m in argmask)
        ref = target(*rargs, **kwargs)
        got = torch.as_tensor(out)
        assert got.shape == ref.shape, (str(target), got.shape, ref.shape)
        assert np.allclose(got.float().numpy(), ref.float().numpy(),
                           atol=1e-5, equal_nan=True), (str(target), got, ref)

    A = torch.ops.aten
    x = torch.randn(3, 4)
    run_fx(A.isin.Tensor_Tensor, (None, None), {}, torch.arange(6).reshape(2, 3),
           torch.tensor([1, 5, 7]))
    run_fx(A.isin.Tensor_Tensor, (None, None), {"invert": True},
           torch.arange(6).reshape(2, 3), torch.tensor([1, 5, 7]))
    run_fx(A.isin.Tensor_Scalar, (None, 0.5), {}, x)
    run_fx(A.isin.Scalar_Tensor, (3.0, None), {}, torch.tensor([1.0, 3.0]))

    for red in ("prod", "mean", "amax", "amin"):
        for inc in (True, False):
            idx = torch.tensor([0, 2, 2, 0])
            run_fx(A.index_reduce.default, (None, 1, None, None, red),
                   {"include_self": inc}, x, idx, torch.randn(3, 4))
            run_fx(A.index_reduce_.default, (None, 0, None, None, red),
                   {"include_self": inc}, x, torch.tensor([1, 1, 0]),
                   torch.randn(3, 4))

    # int64 legs: torch keeps the dtype — mean floor-divides, amin/amax
    # seed touched slots from the dtype bound (not +/-inf).
    xi = torch.tensor([[10, 20, 30], [40, 50, 60]], dtype=torch.int64)
    si = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.int64)
    zi = torch.tensor([[-10, -20, -30], [-40, -50, -60]], dtype=torch.int64)
    wi = torch.tensor([[-1, -2, -3], [-5, -5, -5]], dtype=torch.int64)
    for inc in (True, False):
        run_fx(A.index_reduce.default, (None, 0, None, None, "mean"),
               {"include_self": inc}, xi, torch.tensor([0, 0]), si)
        run_fx(A.index_reduce_.default, (None, 0, None, None, "mean"),
               {"include_self": inc}, xi, torch.tensor([0, 0]), si)
    run_fx(A.index_reduce.default, (None, 0, None, None, "mean"),
           {"include_self": False}, zi, torch.tensor([0, 0]), wi)
    for red in ("amin", "amax"):
        run_fx(A.index_reduce.default, (None, 0, None, None, red),
               {"include_self": False}, xi, torch.tensor([0, 0]), si)
        run_fx(A.index_reduce_.default, (None, 0, None, None, red),
               {"include_self": False}, xi, torch.tensor([0, 0]), si)
    out = mlx_vulkan._index_reduce(xi, 0, torch.tensor([0, 0]), si,
                                   "mean", True)
    assert out.dtype == mlx_vulkan.mx.int64, out.dtype
    ref = xi.index_reduce(0, torch.tensor([0, 0]), si, "mean",
                          include_self=True)
    assert np.array_equal(np.array(out), ref.numpy()), (out, ref)

    nanx = torch.tensor([[1.0, float("nan")], [float("nan"), 4.0]])
    run_fx(A.nansum.default, (None,), {}, nanx)
    run_fx(A.nansum.default, (None, [1]), {"keepdim": True}, nanx)
    run_fx(A.dist.default, (None, None), {"p": 2}, x, torch.randn(3, 4))
    run_fx(A.dist.default, (None, None), {"p": 1.5}, x, torch.randn(3, 4))
    run_fx(A.dist.default, (None, None), {"p": float("inf")}, x, torch.randn(3, 4))
    run_fx(A.to_dense.default, (None,), {}, x)
    run_fx(A.zero.default, (None,), {}, x)
    run_fx(A.zero_.default, (None,), {}, x)
    run_fx(A.fill.Scalar, (None, 2.5), {}, x)
    run_fx(A.fill.Tensor, (None, None), {}, x, torch.tensor(1.5))
    run_fx(A.fill_.Scalar, (None, -3.0), {}, x)
    run_fx(A.fill_.Tensor, (None, None), {}, x, torch.tensor(7.0))
    run_fx(A.trunc.default, (None,), {}, x)
    run_fx(A.trunc_.default, (None,), {}, x)
    run_fx(A.fix.default, (None,), {}, x)
    run_fx(A.fix_.default, (None,), {}, x)

    # in-place writeback must reach later consumers
    g = torch.fx.Graph()
    p = g.placeholder("x")
    g.call_function(A.zero_.default, (p,))
    m = g.call_function(A.add.Tensor, (p, torch.tensor(3.0)))
    g.output(m)
    gm = torch.fx.GraphModule(torch.nn.Module(), g)
    run, stats = mlx_vulkan.make_executor(gm)
    out = run(torch.randn(4))
    assert stats["cpu"] == [], stats
    assert np.allclose(torch.as_tensor(out).numpy(), np.full(4, 3.0))
    print("test_set_extras PASS")



def test_specials_hard():
    # Q-70: iterative/series specials -- erfinv (Winitzki seed + Newton),
    # ndtri via the erfinv relation, Bessel I0/I1 series with asymptotic
    # tails (and the e^-|x|-scaled variants), digamma/lgamma by
    # recurrence + Stirling (lgamma also through the reflection formula
    # on negative non-integers), mvlgamma, polygamma n in {0,1}, and
    # regularized igamma/igammac by the NR series/continued-fraction
    # split. All must lower with zero CPU fallback.
    torch.manual_seed(0)
    pos = torch.linspace(0.3, 12.0, 8)
    neg = torch.tensor([-2.3, -0.4, -1.7])
    cases = [
        (torch.ops.aten.erfinv.default,
         (torch.linspace(-0.9, 0.9, 9),), {}, "erfinv"),
        (torch.ops.aten.special_ndtri.default,
         (torch.linspace(0.02, 0.98, 9),), {}, "ndtri"),
        (torch.ops.aten.i0.default,
         (torch.linspace(-20.0, 20.0, 9),), {}, "i0"),
        (torch.ops.aten.special_i1.default,
         (torch.linspace(-20.0, 20.0, 9),), {}, "i1"),
        (torch.ops.aten.special_i0e.default,
         (torch.linspace(-50.0, 50.0, 9),), {}, "i0e"),
        (torch.ops.aten.special_i1e.default,
         (torch.linspace(-50.0, 50.0, 9),), {}, "i1e"),
        (torch.ops.aten.digamma.default, (pos,), {}, "digamma"),
        (torch.ops.aten.digamma.default, (neg,), {}, "digamma"),
        (torch.ops.aten.special_digamma.default, (pos,), {}, "digamma"),
        (torch.ops.aten.lgamma.default, (pos,), {}, "lgamma"),
        (torch.ops.aten.lgamma.default, (neg,), {}, "lgamma"),
        (torch.ops.aten.special_gammaln.default, (pos,), {}, "gammaln"),
        (torch.ops.aten.special_expm1.default,
         (torch.linspace(-2.0, 2.0, 7),), {}, "expm1"),
        (torch.ops.aten.special_exp2.default,
         (torch.linspace(-3.0, 3.0, 7),), {}, "exp2"),
        (torch.ops.aten.igamma.default,
         (torch.tensor([0.5, 1.0, 2.5]), torch.tensor([0.5, 3.0, 8.0])),
         {}, "igamma"),
        (torch.ops.aten.igammac.default,
         (torch.tensor([0.5, 1.0, 2.5]), torch.tensor([0.5, 3.0, 8.0])),
         {}, "igammac"),
    ]
    # const-arg ops cannot ride the all-placeholder loop above.
    const_cases = [
        (torch.ops.aten.polygamma.default, (0,), (pos,), {}, "polygamma"),
        (torch.ops.aten.polygamma.default, (1,), (pos,), {}, "polygamma"),
        (torch.ops.aten.mvlgamma.default, (),
         (torch.tensor([2.0, 3.0, 4.0]),), {"p": 2}, "mvlgamma"),
    ]
    for target, ins, kwargs, fam in cases:
        ref = target(*[a.clone() for a in ins], **kwargs)
        g = torch.fx.Graph()
        phs = [g.placeholder(f"p{i}") for i in range(len(ins))]
        n = g.call_function(target, tuple(phs), dict(kwargs))
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(*ins)
        assert stats["cpu"] == [], (stats, str(target), kwargs)
        got = torch.as_tensor(out)
        assert np.allclose(got.float().numpy(), ref.float().numpy(),
                           atol=2e-4, rtol=2e-4), (
            str(target), kwargs, got, ref)
    for target, pre, ins, kwargs, fam in const_cases:
        ref = target(*pre, *[a.clone() for a in ins], **kwargs)
        g = torch.fx.Graph()
        phs = [g.placeholder(f"p{i}") for i in range(len(ins))]
        n = g.call_function(target, tuple(pre) + tuple(phs), dict(kwargs))
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(*ins)
        assert stats["cpu"] == [], (stats, str(target), kwargs)
        got = torch.as_tensor(out)
        assert np.allclose(got.float().numpy(), ref.float().numpy(),
                           atol=2e-4, rtol=2e-4), (
            str(target), kwargs, got, ref)
    # poles: non-positive integers of digamma/lgamma and the mvlgamma
    # pole through them must match aten exactly (inf propagates, nan==nan).
    pole_cases = [
        (torch.ops.aten.digamma.default, (),
         (torch.tensor([0.0, -1.0, -2.0, 0.5]),), {}),
        (torch.ops.aten.lgamma.default, (),
         (torch.tensor([0.0, -1.0, -2.0, 0.5]),), {}),
        (torch.ops.aten.mvlgamma.default, (),
         (torch.tensor([-1.0, 2.0]),), {"p": 2}),
    ]
    for target, pre, ins, kwargs in pole_cases:
        ref = target(*pre, *[a.clone() for a in ins], **kwargs)
        g = torch.fx.Graph()
        phs = [g.placeholder(f"p{i}") for i in range(len(ins))]
        n = g.call_function(target, tuple(pre) + tuple(phs), dict(kwargs))
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(*ins)
        assert stats["cpu"] == [], (stats, str(target), kwargs)
        got = torch.as_tensor(out)
        assert np.allclose(got.float().numpy(), ref.float().numpy(),
                           atol=2e-4, rtol=2e-4, equal_nan=True), (
            str(target), kwargs, got, ref)
    print("test_specials_hard PASS")



def test_special_stats_residue():
    # Special-mirror + stats residue: erfcx/log_ndtr swap in asymptotic
    # branches where the direct product overflows/underflows fp32;
    # cov centers over the last axis per aten; corrcoef is the
    # normalized covariance.
    torch.manual_seed(0)
    x23 = torch.randn(2, 3)
    x45 = torch.randn(4, 5)
    tail = torch.tensor([-40.0, -12.0, -1.0, 0.0, 1.0, 8.5, 10.0])
    cases = [
        (torch.ops.aten.erfc.default, (x23,), {}, "erfc"),
        (torch.ops.aten.special_erf.default, (x23,), {}, "special_erf"),
        (torch.ops.aten.special_erfc.default, (x23,), {}, "special_erfc"),
        (torch.ops.aten.special_erfcx.default, (x23,), {}, "special_erfcx"),
        (torch.ops.aten.special_erfcx.default, (tail,), {}, "special_erfcx"),
        (torch.ops.aten.special_ndtr.default, (x23,), {}, "special_ndtr"),
        (torch.ops.aten.special_log_ndtr.default, (x23,), {}, "special_log_ndtr"),
        (torch.ops.aten.special_log_ndtr.default, (tail[:4],), {}, "special_log_ndtr"),
        (torch.ops.aten.special_expit.default, (x23,), {}, "special_expit"),
        (torch.ops.aten.special_entr.default, (x23,), {}, "special_entr"),
        (torch.ops.aten.special_log1p.default, (x23,), {}, "special_log1p"),
        (torch.ops.aten.special_round.default, (x23 * 10,), {}, "special_round"),
        (torch.ops.aten.special_sinc.default, (x23,), {}, "special_sinc"),
        (torch.ops.aten.chain_matmul.default, ([x23, x45[:3], x45.t()],), {}, "chain_matmul"),
        (torch.ops.aten.ravel.default, (x23,), {}, "ravel"),
        (torch.ops.aten.linalg_vander.default, (x23[0],), {}, "linalg_vander"),
        (torch.ops.aten.linalg_vander.default, (x23[0],), {"N": 5}, "linalg_vander"),
        (torch.ops.aten.cov.default, (x45,), {}, "cov"),
        (torch.ops.aten.cov.default, (x45,), {"correction": 0}, "cov"),
        (torch.ops.aten.corrcoef.default, (x45,), {}, "corrcoef"),
        (torch.ops.aten.corrcoef.default, (x45[0],), {}, "corrcoef"),
    ]
    for target, ins, kwargs, fam in cases:
        ref = target(*[a.clone() if isinstance(a, torch.Tensor) else a for a in ins], **kwargs)
        g = torch.fx.Graph()
        phs = [g.placeholder(f"p{i}") for i in range(len(ins))]
        n = g.call_function(target, tuple(phs), dict(kwargs))
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(*ins)
        assert stats["cpu"] == [], (stats, str(target), kwargs)
        assert any(fam in s_ for s_ in stats["mlx"]), (stats, str(target), kwargs)
        got = torch.as_tensor(out)
        # erfcx/log_ndtr agree only where fp32 can represent them
        mask = torch.isfinite(ref)
        assert torch.equal(torch.isfinite(got), mask), (str(target), kwargs)
        tol = 2e-2 if fam in ("special_erfcx", "special_log_ndtr") else 1e-4
        assert np.allclose(got[mask].float().numpy(), ref[mask].float().numpy(), atol=tol, rtol=1e-2), (
            str(target), kwargs, got, ref)
    print("test_special_stats_residue PASS")




def test_fft_extras():
    # PT-AL-fft: hermitian transforms compose conj+rfft/irfft with the
    # {n, 1, sqrt(n)} norm scale; rfft2/irfft2/rfftn/irfftn map direct;
    # aten::stft never pads (center lives upstream in the wrapper).
    torch.manual_seed(0)
    xc = torch.randn(2, 8).to(torch.complex64)
    xr = torch.randn(2, 8)
    x33 = torch.randn(2, 6, 5)
    w = torch.hann_window(8)
    cases = [
        (torch.ops.aten.fft_hfft.default, (xc,), {"n": 14}, "fft_hfft"),
        (torch.ops.aten.fft_hfft.default, (xc,), {}, "fft_hfft"),
        (torch.ops.aten.fft_hfft.default, (xc,), {"n": 14, "norm": "ortho"}, "fft_hfft"),
        (torch.ops.aten.fft_hfft.default, (xc,), {"n": 14, "norm": "forward"}, "fft_hfft"),
        (torch.ops.aten.fft_ihfft.default, (xr,), {}, "fft_ihfft"),
        (torch.ops.aten.fft_ihfft.default, (xr,), {"norm": "ortho"}, "fft_ihfft"),
        (torch.ops.aten.fft_ihfft.default, (xr,), {"norm": "forward"}, "fft_ihfft"),
        (torch.ops.aten.fft_rfft2.default, (x33,), {}, "fft_rfft2"),
        (torch.ops.aten.fft_rfft2.default, (x33,), {"s": [8, 8]}, "fft_rfft2"),
        (torch.ops.aten.fft_rfft2.default, (x33,), {"s": [8, 8], "norm": "ortho"}, "fft_rfft2"),
        (torch.ops.aten.fft_irfft2.default, (torch.randn(2, 6, 4).to(torch.complex64),), {}, "fft_irfft2"),
        (torch.ops.aten.fft_irfft2.default, (torch.randn(2, 6, 4).to(torch.complex64),), {"s": [6, 6]}, "fft_irfft2"),
        (torch.ops.aten.fft_rfftn.default, (x33,), {}, "fft_rfftn"),
        (torch.ops.aten.fft_rfftn.default, (x33,), {"s": [8, 8], "dim": [0, 2]}, "fft_rfftn"),
        (torch.ops.aten.fft_irfftn.default, (torch.randn(2, 6, 4).to(torch.complex64),), {"s": [6, 6, 6], "dim": [0, 1, 2]}, "fft_irfftn"),
        (torch.ops.aten.stft.default, (torch.randn(64),), {"n_fft": 16, "hop_length": 4, "win_length": 8, "window": w, "return_complex": True}, "stft"),
        (torch.ops.aten.stft.default, (torch.randn(64),), {"n_fft": 16, "hop_length": 4, "win_length": 16, "window": torch.hann_window(16), "normalized": True, "return_complex": True}, "stft"),
        (torch.ops.aten.stft.default, (torch.randn(64),), {"n_fft": 16, "return_complex": False}, "stft"),
    ]
    for target, ins, kwargs, fam in cases:
        ref = target(*[a.clone() for a in ins], **kwargs)
        g = torch.fx.Graph()
        phs = [g.placeholder(f"p{i}") for i in range(len(ins))]
        wargs = dict(kwargs)
        extra = [k for k, v in wargs.items() if isinstance(v, torch.Tensor)]
        for k in extra:
            wargs[k] = g.placeholder(f"w{k}")
        n = g.call_function(target, tuple(phs), dict(wargs))
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(*ins, *[kwargs[k] for k in extra])
        assert stats["cpu"] == [], (stats, str(target), kwargs)
        assert any(fam in s for s in stats["mlx"]), (stats, str(target), kwargs)
        got = np.array(out)
        rref = ref.resolve_conj().numpy() if ref.is_conj() else ref.numpy()
        assert np.allclose(got.astype(np.complex128), rref.astype(np.complex128), atol=1e-4), (
            str(target), kwargs, np.abs(got.astype(np.complex128) - rref.astype(np.complex128)).max())
    # producer: hann_window (default periodic=True and the .periodic overload)
    for target, kwargs, fam in [
        (torch.ops.aten.hann_window.default, {"window_length": 8}, "hann_window"),
        (torch.ops.aten.hann_window.periodic, {"window_length": 8, "periodic": False}, "hann_window"),
        (torch.ops.aten.hann_window.periodic, {"window_length": 5, "periodic": True}, "hann_window"),
    ]:
        ref = target(**kwargs)
        g = torch.fx.Graph()
        n = g.call_function(target, (), dict(kwargs))
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run()
        assert stats["cpu"] == [], (stats, str(target), kwargs)
        assert any(fam in s for s in stats["mlx"]), (stats, str(target), kwargs)
        assert np.allclose(np.array(out), ref.numpy(), atol=1e-6), (str(target), kwargs)
    print("test_fft_extras PASS")

def test_complex_extras():
    # PT-AL-cx: conjugates, real/imag parts, angle via atan2, polar
    # via m*exp(i*phase), and the two view_as bitcasts via mx.view.
    torch.manual_seed(0)
    xc = (torch.randn(3, 4) + 1j * torch.randn(3, 4)).to(torch.complex64)
    xr = torch.randn(3, 4)
    cases = [
        (torch.ops.aten.conj.default, (xc,), {}, "conj"),
        (torch.ops.aten.conj.default, (xr,), {}, "conj"),
        (torch.ops.aten.conj_physical.default, (xc,), {}, "conj_physical"),
        (torch.ops.aten.conj_physical.default, (xr,), {}, "conj_physical"),
        (torch.ops.aten.real.default, (xc,), {}, "real"),
        (torch.ops.aten.real.default, (xr,), {}, "real"),
        (torch.ops.aten.imag.default, (xc,), {}, "imag"),
        (torch.ops.aten.angle.default, (xc,), {}, "angle"),
        (torch.ops.aten.angle.default, (xr,), {}, "angle"),
        (torch.ops.aten.polar.default, (torch.rand(4) + 0.5, torch.randn(4)), {}, "polar"),
        (torch.ops.aten.view_as_complex.default, (torch.randn(3, 2),), {}, "view_as_complex"),
        (torch.ops.aten.view_as_complex.default, (torch.randn(2, 5, 2),), {}, "view_as_complex"),
        (torch.ops.aten.view_as_real.default, (xc,), {}, "view_as_real"),
        (torch.ops.aten.view_as_real.default, (torch.randn(4).to(torch.complex64),), {}, "view_as_real"),
    ]
    for target, ins, kwargs, fam in cases:
        ref = target(*[a.clone() for a in ins], **kwargs)
        g = torch.fx.Graph()
        phs = [g.placeholder(f"p{i}") for i in range(len(ins))]
        n = g.call_function(target, tuple(phs), dict(kwargs))
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(*ins)
        assert stats["cpu"] == [], (stats, str(target), kwargs)
        assert any(fam in s for s in stats["mlx"]), (stats, str(target), kwargs)
        got = np.array(out)
        rref = ref.resolve_conj().numpy() if ref.is_conj() else ref.numpy()
        assert np.allclose(got.astype(np.complex128), rref.astype(np.complex128), atol=1e-5), (
            str(target), kwargs)
    print("test_complex_extras PASS")


def test_gradient():
    # Q-71: aten.gradient returns Tensor[] -- uniform scalar spacing or a
    # per-dim spacing list, dim=int/list/None (=all dims), edge_order 1
    # (one-sided ends) and 2 (three-point ends). All dims must stay on
    # mlx with zero CPU fallback.
    torch.manual_seed(0)
    x2 = torch.randn(4, 6)
    x3 = torch.randn(3, 5, 7)
    cases = [
        (torch.ops.aten.gradient.array, (x2,), {"dim": [0]}, "gradient"),
        (torch.ops.aten.gradient.array, (x2,), {"dim": [0, 1]}, "gradient"),
        (torch.ops.aten.gradient.array, (x2,), {"dim": [0, 1],
         "edge_order": 2}, "gradient"),
        (torch.ops.aten.gradient.array, (x3,), {"dim": [0, 1, 2]}, "gradient"),
        (torch.ops.aten.gradient.scalarint, (x2,),
         {"spacing": 2.0, "dim": 1}, "gradient"),
        (torch.ops.aten.gradient.scalarint, (x3,),
         {"spacing": 0.5, "dim": -1, "edge_order": 2}, "gradient"),
        (torch.ops.aten.gradient.scalararray, (x2,),
         {"spacing": 0.25, "dim": [0, 1]}, "gradient"),
        (torch.ops.aten.gradient.scalarrayint, (x2,),
         {"spacing": [2.0, 0.5]}, "gradient"),
        (torch.ops.aten.gradient.scalararray, (x3,),
         {"spacing": 4.0, "dim": [2, 0], "edge_order": 2}, "gradient"),
        (torch.ops.aten.gradient.array,
         (torch.randn(2, 8),), {"dim": [1]}, "gradient"),
        (torch.ops.aten.gradient.array,
         (torch.randn(3, 8),), {"dim": [1], "edge_order": 2}, "gradient"),
    ]
    for target, ins, kwargs, fam in cases:
        ref = target(*[a.clone() for a in ins], **kwargs)
        g = torch.fx.Graph()
        phs = [g.placeholder(f"p{i}") for i in range(len(ins))]
        n = g.call_function(target, tuple(phs), dict(kwargs))
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(*ins)
        assert stats["cpu"] == [], (stats, str(target), kwargs)
        outs = list(out) if isinstance(out, (list, tuple)) else [out]
        assert len(outs) == len(ref), (str(target), kwargs, len(ref))
        for got, want in zip(outs, ref):
            got = torch.as_tensor(got)
            assert np.allclose(got.float().numpy(), want.float().numpy(),
                               atol=1e-5, rtol=1e-5), (
                str(target), kwargs, got, want)
    print("test_gradient PASS")
def test_embedding_bag_misc_family():
    # PT-AL-eb: _embedding_bag modes, _addmm_activation, _prelu_kernel,
    # _convolution adapter.
    torch.manual_seed(0)
    a = torch.ops.aten
    w = torch.randn(10, 4)
    idx = torch.tensor([1, 2, 3, 4, 5])
    off = torch.tensor([0, 2, 5])
    b = torch.randn(3, 3); m1 = torch.randn(3, 4); m2 = torch.randn(4, 3)
    xp = torch.randn(2, 3); pw = torch.randn(3)
    xin = torch.randn(1, 3, 5, 5); wt = torch.randn(4, 3, 3, 3)
    cases = [
        (a._embedding_bag.default, (w, idx, off), {}, "_embedding_bag"),
        (a._embedding_bag.default, (w, idx, off), {"mode": 1}, "_embedding_bag"),
        (a._embedding_bag.default, (w, idx, off), {"mode": 2}, "_embedding_bag"),
        (a._embedding_bag.default, (w, idx, torch.tensor([0, 2])),
         {"include_last_offset": True}, "_embedding_bag"),
        (a._embedding_bag.default, (w, idx, off),
         {"per_sample_weights": torch.rand(5)}, "_embedding_bag"),
        (a._embedding_bag.default, (w, idx, off), {"padding_idx": 3},
         "_embedding_bag"),
        (a._embedding_bag_forward_only.default, (w, idx, off), {"mode": 2},
         "_embedding_bag_forward_only"),
        (a._addmm_activation.default, (b, m1, m2),
         {"use_gelu": True}, "_addmm_activation"),
        (a._addmm_activation.default, (b, m1, m2),
         {"use_gelu": False}, "_addmm_activation"),
        (a._prelu_kernel.default, (xp, pw), {}, "_prelu_kernel"),
        (a._prelu_kernel_backward.default,
         (torch.randn(2, 3), xp, pw), {}, "_prelu_kernel_backward"),
        (a._convolution.default,
         (xin, wt, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1,
          False, False, True, True), {}, "_convolution"),
    ]
    for target, ins, kwargs, fam in cases:
        ref = target(*ins, **kwargs)
        g = torch.fx.Graph()
        args, j = [], 0
        for v in ins:
            if isinstance(v, torch.Tensor):
                args.append(g.placeholder(f"p{j}")); j += 1
            else:
                args.append(v)
        n = g.call_function(target, tuple(args), dict(kwargs))
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        t_ins = tuple(t for t in ins if isinstance(t, torch.Tensor))
        out = run(*t_ins)
        assert stats["cpu"] == [], (stats, str(target), kwargs)
        assert any(fam in s for s in stats["mlx"]), (stats, str(target), kwargs)
        refs = list(ref) if isinstance(ref, (tuple, list)) else [ref]
        outs = list(out) if isinstance(out, (tuple, list)) else [out]
        assert len(outs) == len(refs), (str(target), kwargs)
        for i, (o, r) in enumerate(zip(outs, refs)):
            got = torch.as_tensor(np.array(o))
            assert np.allclose(got.float().numpy(), r.float().numpy(),
                               atol=1e-5), (str(target), kwargs, i, got, r)
    print("test_embedding_bag_misc_family PASS")




def test_rsub_tensor():
    # PT-Q17: aten.rsub.Tensor (tensor - alpha * tensor) through the table.
    import mlx.core as mx

    a = torch.randn(3, 4)
    b = torch.randn(3, 4)
    for alpha in (1.0, 2.5):
        got = mlx_vulkan.ATEN_TABLE["aten.rsub.Tensor"](
            mx.array(a), mx.array(b), alpha=alpha)
        ref = torch.ops.aten.rsub.Tensor(a, b, alpha=alpha)
        assert np.allclose(_np(got), ref.numpy()), (alpha, _np(got), ref.numpy())
    print("test_rsub_tensor PASS")


def test_index_add():
    # PT-Q56: aten.index_add - accumulate-add at the matched dim slots;
    # duplicate indices SUM (not last-write), negative wrap, alpha scales.
    x = torch.zeros(5, dtype=torch.float32)
    idx = torch.tensor([1, 3, 1])
    vals = torch.tensor([1.0, 2.0, 4.0])
    m = mlx_vulkan.ATEN_TABLE["aten.index_add"](mx.array(x), 0, idx, vals)
    r = torch.ops.aten.index_add(x, 0, idx, vals)
    assert np.allclose(_np(m), r.numpy()), (_np(m), r.numpy())
    assert _np(m)[1] == 5.0 and _np(m)[3] == 2.0, "duplicates must sum"
    assert _np(m)[0] == 0.0 and _np(m)[2] == 0.0
    # int64: bit-exact accumulation (order-free for ints)
    xi = torch.zeros(5, dtype=torch.int64)
    vi = torch.tensor([10, 20, 40], dtype=torch.int64)
    mi = mlx_vulkan.ATEN_TABLE["aten.index_add"](mx.array(xi), 0, idx, vi)
    ri = torch.ops.aten.index_add(xi, 0, idx, vi)
    assert np.array_equal(_np(mi), ri.numpy()), (_np(mi), ri.numpy())
    # dim=1 on 2-D, negative wrap, alpha
    x2 = torch.zeros(2, 3)
    i2 = torch.tensor([2, 0])
    s2 = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    m2 = mlx_vulkan.ATEN_TABLE["aten.index_add"](mx.array(x2), 1, i2, s2, alpha=2.0)
    r2 = torch.ops.aten.index_add(x2, 1, i2, s2, alpha=2.0)
    assert np.allclose(_np(m2), r2.numpy()), (_np(m2), r2.numpy())
    assert _np(m2)[0, 2] == 2.0 and _np(m2)[0, 0] == 4.0
    assert _np(m2)[1, 2] == 6.0 and _np(m2)[1, 0] == 8.0
    # torch's index_add refuses negative indices (no wrap): defer likewise
    # (correctly-shaped source so the pin hits the negative path)
    try:
        mlx_vulkan.ATEN_TABLE["aten.index_add"](mx.array(x2), 1,
                                                torch.tensor([-1]),
                                                torch.ones(2, 1))
        raise AssertionError("negative index_add must defer")
    except NotImplementedError:
        pass
    # float index tensors defer (torch requires int32/int64; the int32
    # cast would silently truncate)
    try:
        mlx_vulkan.ATEN_TABLE["aten.index_add"](mx.array(x), 0,
                                                torch.tensor([0.9]),
                                                torch.tensor([1.0]))
        raise AssertionError("float index must defer")
    except NotImplementedError:
        pass
    # dtype-mismatched source defers (torch requires same scalar type)
    try:
        mlx_vulkan.ATEN_TABLE["aten.index_add"](mx.array(xi), 0, idx,
                                                torch.ones(3,
                                                           dtype=torch.float32))
        raise AssertionError("dtype-mismatched source must defer")
    except NotImplementedError:
        pass
    # int64 accumulation is exact above 2**24 (scatter path, not f32 matmul)
    big = torch.zeros(5, dtype=torch.int64)
    vb = torch.tensor([2**25 + 1, 2**25 + 3, 7], dtype=torch.int64)
    mb = mlx_vulkan.ATEN_TABLE["aten.index_add"](mx.array(big), 0, idx, vb)
    rb = torch.ops.aten.index_add(big, 0, idx, vb)
    assert np.array_equal(_np(mb), rb.numpy()), (_np(mb), rb.numpy())
    # out-of-range refuses (zero CPU fallback on the happy path only)
    try:
        mlx_vulkan.ATEN_TABLE["aten.index_add"](mx.array(x), 0,
                                                torch.tensor([9]), vals[:1])
        raise AssertionError("out of range must refuse")
    except NotImplementedError:
        pass
    # functional index_add must not clobber the input placeholder in the
    # compiled executor (only the _ variant writes back)
    g = torch.fx.Graph()
    px = g.placeholder("x")
    pi = g.placeholder("i")
    ps = g.placeholder("s")
    n = g.call_function(torch.ops.aten.index_add.default,
                        (px, 0, pi, ps))
    g.output((px, n))
    gm = torch.fx.GraphModule(torch.nn.Module(), g)
    run, stats = mlx_vulkan.make_executor(gm)
    tin = torch.zeros(4)
    outs = run(tin, torch.tensor([1, 2]), torch.tensor([5.0, 7.0]))
    assert np.array_equal(_np(outs[0]), np.zeros(4)), _np(outs[0])
    assert np.array_equal(_np(outs[1]),
                          torch.index_add(tin, 0, torch.tensor([1, 2]),
                                          torch.tensor([5.0, 7.0])).numpy())
    print("test_index_add PASS")


def test_index_copy():
    # PT-Q56: aten.index_copy - the dim-scoped assignment; the last-write
    # slot rule keeps duplicate indices deterministic (torch leaves them
    # undefined, so the tests use distinct indices).
    x = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    idx = torch.tensor([1, 0])
    src = torch.tensor([[10.0, 11.0, 12.0], [20.0, 21.0, 22.0]])
    m = mlx_vulkan.ATEN_TABLE["aten.index_copy"](mx.array(x), 0, idx, src)
    r = torch.ops.aten.index_copy(x, 0, idx, src)
    assert np.array_equal(_np(m), r.numpy()), (_np(m), r.numpy())
    assert _np(m)[0, 0] == 20.0 and _np(m)[1, 0] == 10.0
    # dim=1
    m2 = mlx_vulkan.ATEN_TABLE["aten.index_copy"](mx.array(x), 1,
                                                  torch.tensor([2]),
                                                  torch.tensor([[9.0], [8.0]]))
    r2 = torch.ops.aten.index_copy(x, 1, torch.tensor([2]),
                                   torch.tensor([[9.0], [8.0]]))
    assert np.array_equal(_np(m2), r2.numpy()), (_np(m2), r2.numpy())
    # shape mismatch refuses
    try:
        mlx_vulkan.ATEN_TABLE["aten.index_copy"](mx.array(x), 0, idx,
                                                 src[:1])
        raise AssertionError("shape mismatch must refuse")
    except NotImplementedError:
        pass
    print("test_index_copy PASS")


def test_index_fill():
    # PT-Q56: aten.index_fill - broadcast a scalar (or 0-dim tensor) into
    # the indexed dim slots.
    x = torch.ones(4, 2)
    idx = torch.tensor([1, 3])
    m = mlx_vulkan.ATEN_TABLE["aten.index_fill.int"](mx.array(x), 0, idx, 7.0)
    r = torch.ops.aten.index_fill(x, 0, idx, 7.0)
    assert np.array_equal(_np(m), r.numpy()), (_np(m), r.numpy())
    assert _np(m)[1].tolist() == [7.0, 7.0] and _np(m)[0].tolist() == [1.0, 1.0]
    # 0-dim tensor value
    t = torch.tensor(5.0)
    m2 = mlx_vulkan.ATEN_TABLE["aten.index_fill.int"](mx.array(x), 0, idx, t)
    r2 = torch.ops.aten.index_fill(x, 0, idx, t)
    assert np.array_equal(_np(m2), r2.numpy()), (_np(m2), r2.numpy())
    # dim=1
    m3 = mlx_vulkan.ATEN_TABLE["aten.index_fill.int"](mx.array(x), 1,
                                                  torch.tensor([0]), 3.0)
    r3 = torch.ops.aten.index_fill(x, 1, torch.tensor([0]), 3.0)
    assert np.array_equal(_np(m3), r3.numpy()), (_np(m3), r3.numpy())
    # negative wrap
    m4 = mlx_vulkan.ATEN_TABLE["aten.index_fill.int"](mx.array(x), 0,
                                                  torch.tensor([-1]), 9.0)
    r4 = torch.ops.aten.index_fill(x, 0, torch.tensor([3]), 9.0)
    assert np.array_equal(_np(m4), r4.numpy()), (_np(m4), r4.numpy())
    print("test_index_fill PASS")


def test_index_put():
    # PT-Q17: aten.index_put accumulate=False; accumulate=True defers to the
    # executor's torch fallback (no atomic scatter primitive in the backend).
    import mlx.core as mx

    x = torch.arange(6, dtype=torch.float32)
    idx = torch.tensor([1, 4])
    vals = torch.tensor([10.0, 20.0])
    m1 = mlx_vulkan.ATEN_TABLE["aten.index_put"](mx.array(x), (idx,), vals)
    r1 = torch.ops.aten.index_put(x, (idx,), vals)
    assert np.array_equal(_np(m1), r1.numpy()), (_np(m1), r1.numpy())
    x2 = torch.zeros(3, 5)
    i0 = torch.tensor([0, 2])
    i1 = torch.tensor([1, 4])
    m2 = mlx_vulkan.ATEN_TABLE["aten.index_put"](mx.array(x2), (i0, i1), torch.tensor([9.0, 8.0]))
    r2 = torch.ops.aten.index_put(x2, (i0, i1), torch.tensor([9.0, 8.0]))
    assert np.array_equal(_np(m2), r2.numpy()), (_np(m2), r2.numpy())
    m3 = mlx_vulkan.ATEN_TABLE["aten.index_put"](mx.array(x), (idx,), torch.tensor(7.0))
    r3 = torch.ops.aten.index_put(x, (idx,), torch.tensor(7.0))
    assert np.array_equal(_np(m3), r3.numpy()), (_np(m3), r3.numpy())
    # int64 self with int64 values: exact dtype match, matching torch
    xi = torch.arange(6, dtype=torch.int64)
    mi = mlx_vulkan.ATEN_TABLE["aten.index_put"](mx.array(xi), (idx,), torch.tensor([10, 20]))
    ri = torch.ops.aten.index_put(xi, (torch.tensor([1, 4]),), torch.tensor([10, 20]))
    assert np.array_equal(_np(mi), ri.numpy()), (_np(mi), ri.numpy())
    # accumulate=True defers: NotImplementedError -> the executor's torch fallback
    try:
        mlx_vulkan.ATEN_TABLE["aten.index_put"](mx.array(x), (idx,), vals, True)
        raise AssertionError("accumulate=True must defer, not compute")
    except NotImplementedError:
        pass
    # float index tensor defers (torch refuses non-integral indices; the
    # int32 cast would silently truncate 0.9 -> 0)
    try:
        mlx_vulkan.ATEN_TABLE["aten.index_put"](
            mx.array(x), (torch.tensor([0.9]),), torch.tensor([1.0]))
        raise AssertionError("float index must defer, not compute")
    except NotImplementedError:
        pass
    # float values into an int64 self defers (torch requires dtype match)
    try:
        mlx_vulkan.ATEN_TABLE["aten.index_put"](
            mx.array(xi), (idx,), torch.tensor([1.5, 2.5]))
        raise AssertionError("float values into int self must defer")
    except NotImplementedError:
        pass

    # duplicate indices keep the last write, not the sum
    dup = torch.tensor([2, 2, 2])
    md = mlx_vulkan.ATEN_TABLE["aten.index_put"](
        mx.array(torch.arange(5, dtype=torch.float32)), (dup,),
        torch.tensor([1.0, 2.0, 7.0]))
    rd = torch.ops.aten.index_put(
        torch.arange(5, dtype=torch.float32), (dup,),
        torch.tensor([1.0, 2.0, 7.0]))
    assert np.array_equal(_np(md), rd.numpy()), (_np(md), rd.numpy())
    # negative indices wrap like torch
    neg = torch.tensor([-1])
    mn = mlx_vulkan.ATEN_TABLE["aten.index_put"](
        mx.array(torch.arange(5, dtype=torch.float32)), (neg,),
        torch.tensor([9.0]))
    rn = torch.ops.aten.index_put(
        torch.arange(5, dtype=torch.float32), (neg,), torch.tensor([9.0]))
    assert np.array_equal(_np(mn), rn.numpy()), (_np(mn), rn.numpy())
    # fewer index tensors than dims: every trailing slice updates, and
    # values broadcast to bshape + the trailing shape
    i0 = torch.tensor([0, 2])
    mp = mlx_vulkan.ATEN_TABLE["aten.index_put"](
        mx.array(torch.zeros(3, 4)), (i0,),
        torch.tensor([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]))
    rp = torch.ops.aten.index_put(
        torch.zeros(3, 4), (i0,),
        torch.tensor([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]))
    assert np.array_equal(_np(mp), rp.numpy()), (_np(mp), rp.numpy())
    ms = mlx_vulkan.ATEN_TABLE["aten.index_put"](
        mx.array(torch.zeros(3, 4)), (i0,), torch.tensor(9.0))
    rs = torch.ops.aten.index_put(
        torch.zeros(3, 4), (i0,), torch.tensor(9.0))
    assert np.array_equal(_np(ms), rs.numpy()), (_np(ms), rs.numpy())
    # out of range defers like accumulate (torch raises IndexError on
    # the fallback path; a silent drop would be wrong)
    try:
        mlx_vulkan.ATEN_TABLE["aten.index_put"](
            mx.array(torch.arange(5, dtype=torch.float32)),
            (torch.tensor([9]),), torch.tensor([1.0]))
        raise AssertionError("out-of-range must defer, not silently drop")
    except NotImplementedError:
        pass
    # bool index tensors are masks in aten, not 0/1 integers - defer
    try:
        mlx_vulkan.ATEN_TABLE["aten.index_put"](
            mx.array(torch.arange(5, dtype=torch.float32)),
            (torch.tensor([True, False, True, False, False]),),
            torch.tensor([1.0, 1.0]))
        raise AssertionError("bool mask indices must defer")
    except NotImplementedError:
        pass
    # index_put_ through the executor writes the mutation back
    g = torch.fx.Graph()
    pa = g.placeholder("a")
    n = g.call_function(torch.ops.aten.index_put_.default,
                        (pa, (torch.tensor([0, 2]),),
                         torch.tensor([5.0, 6.0])), {})
    g.output(n)
    run = mlx_vulkan.make_compiled_executor(
        torch.fx.GraphModule(torch.nn.Module(), g), dt=mx.float32)
    o = run(torch.zeros(4))[0]
    rw = torch.zeros(4)
    rw.index_put_((torch.tensor([0, 2]),), torch.tensor([5.0, 6.0]))
    assert np.allclose(_np(o), rw.numpy()), (_np(o), rw.numpy())
    print("test_index_put PASS")
def test_linalg_fft_internal_family():
    # PT-AL-li: internal _linalg_* / _fft_* / _fused_rms_norm wrappers.
    torch.manual_seed(0)
    a = torch.ops.aten
    A = torch.randn(4, 4) + torch.eye(4) * 3
    B = torch.randn(4, 2)
    S = torch.randn(4, 4); S = S @ S.T + torch.eye(4) * 4
    xc = (torch.randn(2, 3) + 1j * torch.randn(2, 3)).to(torch.complex64)
    xr = torch.randn(2, 4)
    cx4 = torch.fft.rfft(xr)
    cases = [
        (a._linalg_det.default, (A,), {}, "_linalg_det"),
        (a._linalg_slogdet.default, (A,), {}, "_linalg_slogdet"),
        (a._linalg_solve_ex.default, (A, B), {}, "_linalg_solve_ex"),
        (a._linalg_eigh.default, (S,), {}, "_linalg_eigh"),
        (a._linalg_eigh.default, (S,), {"UPLO": "U"}, "_linalg_eigh"),
        (a._linalg_eigvals.default, (A,), {}, "_linalg_eigvals"),
        (a._linalg_svd.default, (torch.randn(4, 3),), {}, "_linalg_svd"),
        (a._fft_c2c.default, (xc, [0, 1], 0, True), {}, "_fft_c2c"),
        (a._fft_c2c.default, (xc, [1], 1, True), {}, "_fft_c2c"),
        (a._fft_c2c.default, (xc, [0, 1], 0, False), {}, "_fft_c2c"),
        (a._fft_c2c.default, (xc, [0, 1], 2, False), {}, "_fft_c2c"),
        (a._fft_c2c.default, (xc, [1], 1, False), {}, "_fft_c2c"),
        (a._fft_r2c.default, (xr, [1], 0, True), {}, "_fft_r2c"),
        (a._fft_r2c.default, (xr, [1], 0, False), {}, "_fft_r2c"),
        (a._fft_r2c.default, (xr, [0, 1], 2, True), {}, "_fft_r2c"),
        (a._fft_c2r.default, (cx4, [1], 0, 4), {}, "_fft_c2r"),
        (a._fft_c2r.default, (cx4, [1], 2, 4), {}, "_fft_c2r"),
        (a._fused_rms_norm.default,
         (xr, [4], torch.randn(4), 1e-5), {}, "_fused_rms_norm"),
        (a._fused_rms_norm.default,
         (xr, [4], None, 1e-5), {}, "_fused_rms_norm"),
    ]
    for target, ins, kwargs, fam in cases:
        ref = target(*ins, **kwargs)
        g = torch.fx.Graph()
        args, j = [], 0
        for v in ins:
            if isinstance(v, torch.Tensor):
                args.append(g.placeholder(f"p{j}")); j += 1
            else:
                args.append(v)
        n = g.call_function(target, tuple(args), dict(kwargs))
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        t_ins = tuple(t for t in ins if isinstance(t, torch.Tensor))
        out = run(*t_ins)
        assert stats["cpu"] == [], (stats, str(target), kwargs)
        assert any(fam in s for s in stats["mlx"]), (stats, str(target), kwargs)
        refs = list(ref) if isinstance(ref, (tuple, list)) else [ref]
        outs = list(out) if isinstance(out, (tuple, list)) else [out]
        assert len(outs) == len(refs), (str(target), kwargs)
        for i, (o, r) in enumerate(zip(outs, refs)):
            got = torch.as_tensor(np.array(o))
            if str(target).startswith("aten._linalg_svd"):
                continue   # U/Vh signs are sign-free; check reconstruct below
            if str(target).startswith("aten._linalg_eigh") and i == 1:
                # eigenvector columns are sign-free: check eigenspace
                v = got.float()
                w = torch.as_tensor(np.array(outs[0])).float()
                A_in = ins[0]
                assert np.allclose(
                    (A_in @ v).numpy(), (v * w.unsqueeze(0)).numpy(),
                    atol=1e-4), (kwargs, i)
                assert np.allclose((v.T @ v).numpy(),
                                   torch.eye(v.shape[0]).numpy(),
                                   atol=1e-5)
                continue
            assert np.allclose(got.float().numpy(), r.float().numpy(),
                               atol=1e-5), (str(target), kwargs, i, got, r)
        if str(target).startswith("aten._linalg_svd"):
            u = torch.as_tensor(np.array(outs[0])).float()
            sv = torch.as_tensor(np.array(outs[1])).float()
            vh = torch.as_tensor(np.array(outs[2])).float()
            rec = u @ torch.diag_embed(sv) @ vh
            assert np.allclose(rec.numpy(), ins[0].numpy(), atol=1e-4)
    print("test_linalg_fft_internal_family PASS")


def test_bit_conj_meta():
    # Bit/conj/meta residue: frexp is bit-level (subnormals pre-scaled by
    # 2^24), bitwise_not is two's-complement -a-1, mH/conj_physical/
    # resolve_* are identities for real dtypes, mH swaps the last two dims.
    torch.manual_seed(0)
    x23 = torch.randn(2, 3)
    xi = torch.randint(-100, 100, (2, 4))
    vals = torch.tensor([0.5, -0.25, 1.0, -2.0, 8.0, 1e-40, -1e-39, 1234.5])
    infv = torch.tensor([float("inf"), float("-inf"), 1.5, -0.0])
    cases = [
        (torch.ops.aten.bitwise_not.default, (xi,), {}, "bitwise_not"),
        (torch.ops.aten.bitwise_not.default, (xi > 0,), {}, "bitwise_not"),
        (torch.ops.aten.mH.default, (x23,), {}, "mH"),
        (torch.ops.aten.positive.default, (x23,), {}, "positive"),
        (torch.ops.aten.conj.default, (x23,), {}, "conj"),
        (torch.ops.aten.conj_physical.default, (x23,), {}, "conj_physical"),
        (torch.ops.aten.resolve_conj.default, (x23,), {}, "resolve_conj"),
        (torch.ops.aten.resolve_neg.default, (x23,), {}, "resolve_neg"),
        (torch.ops.aten.isneginf.default, (infv,), {}, "isneginf"),
        (torch.ops.aten.isposinf.default, (infv,), {}, "isposinf"),
    ]
    for target, ins, kwargs, fam in cases:
        ref = target(*[a.clone() for a in ins], **kwargs)
        g = torch.fx.Graph()
        phs = [g.placeholder(f"p{i}") for i in range(len(ins))]
        n = g.call_function(target, tuple(phs), dict(kwargs))
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(*ins)
        assert stats["cpu"] == [], (stats, str(target), kwargs)
        assert any(fam in s_ for s_ in stats["mlx"]), (stats, str(target), kwargs)
        got = torch.as_tensor(out)
        assert torch.equal(got, ref), (str(target), kwargs, got, ref)
    # frexp returns the (mantissa, exponent) pair — bit-exact on float32,
    # including subnormals via the 2^24 pre-scale.
    for ins in [(vals,), (vals * 1e-30,), (torch.tensor([0.0, -0.0, 1e-38]),)]:
        ref = torch.ops.aten.frexp.Tensor(*ins)
        g = torch.fx.Graph()
        phs = [g.placeholder(f"p{i}") for i in range(len(ins))]
        n = g.call_function(torch.ops.aten.frexp.Tensor, tuple(phs), {})
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(*ins)
        assert stats["cpu"] == [], stats
        gm_, ge_ = torch.as_tensor(out[0]), torch.as_tensor(out[1])
        rm, re = ref
        assert torch.equal(ge_.to(re.dtype), re), (ge_, re)
        assert torch.equal(gm_.view(torch.int32), rm.view(torch.int32)), (gm_, rm)
    print("test_bit_conj_meta PASS")

def test_linalg_residue():
    # linalg_lu_solve (all left/adjoint combos, batched), linalg_polar,
    # linalg_matrix_sqrth parity vs torch CPU.
    def run_fx(target, argmask, kwargs, *ins):
        g = torch.fx.Graph()
        phs = [g.placeholder(f"p{i}") for i in range(len(ins))]
        it = iter(phs)
        cargs = tuple(next(it) if m is None else m for m in argmask)
        n = g.call_function(target, cargs, dict(kwargs))
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(*[a.clone() for a in ins])
        assert stats["cpu"] == [], (stats, str(target))
        it2 = iter([a.clone() for a in ins])
        rargs = tuple(next(it2) if m is None else m for m in argmask)
        ref = target(*rargs, **kwargs)
        outs = out if isinstance(out, (tuple, list)) else (out,)
        refs = ref if isinstance(ref, (tuple, list)) else (ref,)
        for g_, r_ in zip(outs, refs):
            got = torch.as_tensor(g_)
            assert got.shape == r_.shape, (str(target), got.shape, r_.shape)
            assert np.allclose(got.float().numpy(), r_.float().numpy(),
                               atol=2e-4), (str(target), got, r_)

    A = torch.ops.aten
    mat = torch.tensor([[2., 1., 1.], [4., 3., 3.], [8., 7., 9.]])
    LU, piv = torch.linalg.lu_factor(mat)
    LU, piv = LU.float(), piv.int()
    B = torch.randn(3, 2)
    run_fx(A.linalg_lu_solve.default, (None, None, None), {}, LU, piv, B)
    run_fx(A.linalg_lu_solve.default, (None, None, None), {"adjoint": True},
           LU, piv, B)
    run_fx(A.linalg_lu_solve.default, (None, None, None), {"left": False},
           LU, piv, torch.randn(2, 3))
    run_fx(A.linalg_lu_solve.default, (None, None, None),
           {"left": False, "adjoint": True}, LU, piv, torch.randn(2, 3))
    LU2, piv2 = torch.linalg.lu_factor(torch.stack([mat, mat * 2]))
    run_fx(A.linalg_lu_solve.default, (None, None, None), {},
           LU2.float(), piv2.int(), torch.randn(2, 3, 2))

    run_fx(A.linalg_polar.default, (None,), {}, torch.randn(5, 3))
    run_fx(A.linalg_polar.default, (None,), {},
           torch.randn(2, 4, 4) @ torch.randn(4, 4))
    S = torch.tensor([[4., 1.], [1., 3.]])
    run_fx(A.linalg_matrix_sqrth.default, (None,), {}, S)
    run_fx(A.linalg_matrix_sqrth.default, (None,), {},
           torch.stack([S, S * 2]))
    print("test_linalg_residue PASS")

def test_fft_residue():
    # fft_hfft2/hfftn/ihfft2/ihfftn (conj + norm-scale composition) and
    # istft (mx.fft.istft wrap) parity vs torch CPU.
    def run_fx(target, argmask, kwargs, *ins):
        g = torch.fx.Graph()
        phs = [g.placeholder(f"p{i}") for i in range(len(ins))]
        it = iter(phs)
        cargs = tuple(next(it) if m is None else m for m in argmask)
        n = g.call_function(target, cargs, dict(kwargs))
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(*[a.clone() for a in ins])
        assert stats["cpu"] == [], (stats, str(target))
        it2 = iter([a.clone() for a in ins])
        rargs = tuple(next(it2) if m is None else m for m in argmask)
        ref = target(*rargs, **kwargs)
        got = torch.as_tensor(out)
        assert got.shape == ref.shape, (str(target), got.shape, ref.shape)
        gnp = np.array(got, copy=True).astype(np.complex128)
        rnp = ref.numpy().astype(np.complex128)
        assert np.allclose(gnp, rnp, atol=1e-4), (str(target), gnp, rnp)

    A = torch.ops.aten
    hs = torch.randn(3, 5) + 1j * torch.randn(3, 5)  # half-spectrum-ish input
    for norm in (None, "forward", "ortho", "backward"):
        run_fx(A.fft_hfft2.default, (None,), {"s": (6, 8), "norm": norm}, hs)
        run_fx(A.fft_hfft2.default, (None,), {"norm": norm}, hs)
        run_fx(A.fft_hfftn.default, (None,), {"s": (6, 8), "dim": (0, 1),
                                              "norm": norm}, hs)
        run_fx(A.fft_ihfft2.default, (None,), {"s": (6, 8), "norm": norm},
               torch.randn(3, 4))
        run_fx(A.fft_ihfftn.default, (None,), {"norm": norm},
               torch.randn(3, 4))

    w = torch.hann_window(16)
    spec = torch.stft(torch.randn(400), n_fft=16, hop_length=4,
                      win_length=16, window=w, center=True,
                      return_complex=True)
    for kw in ({}, {"normalized": True}, {"length": 380}):
        run_fx(A.istft.default, (None, 16, 4, 16, None),
               {"center": kw.get("center", True),
                "normalized": kw.get("normalized", False),
                "length": kw.get("length")}, spec, w)
    print("test_fft_residue PASS")


def test_searchsorted_bucketize():
    rng = np.random.RandomState(11)
    sorted_ = np.sort(rng.randn(16).astype(np.float32))
    s = torch.tensor(sorted_)
    vals = torch.tensor(rng.randn(24).astype(np.float32))

    def fx_run(target, ins, kw):
        ref = target(*ins, **kw)
        g = torch.fx.Graph()
        phs = [g.placeholder(f"p{j}") for j in range(len(ins))]
        n = g.call_function(target, tuple(phs), kw)
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(*ins)
        assert stats["cpu"] == [], (stats, str(target))
        o = torch.as_tensor(out)
        assert str(o.dtype).split(".")[-1] == str(ref.dtype).split(".")[-1], \
            (str(target), kw, str(o.dtype), str(ref.dtype))
        assert np.array_equal(o.numpy(), ref.numpy()), \
            (str(target), kw, o.numpy()[:12], ref.numpy()[:12])

    # int64/fp32 parity, both sides, both out_int32 settings.
    for right in (False, True):
        for o32 in (False, True):
            fx_run(torch.searchsorted, (s, vals),
                   {"right": right, "out_int32": o32})
    # 2-D sorted rows along dim=-1 (batched boundaries).
    s2 = torch.tensor(np.sort(rng.randn(3, 16).astype(np.float32), axis=1))
    v2 = torch.tensor(rng.randn(3, 8).astype(np.float32))
    for right in (False, True):
        fx_run(torch.searchsorted, (s2, v2), {"right": right})
    # bucketize: torch.bucketize(v, b, right=R) == searchsorted(b, v, right=R).
    b = torch.tensor(np.sort(rng.randn(12).astype(np.float32)))
    for right in (False, True):
        for o32 in (False, True):
            fx_run(torch.bucketize, (vals, b),
                   {"right": right, "out_int32": o32})
    print("test_searchsorted_bucketize PASS")


def test_tensordot_vander_corrcoef_cov():
    # PT-Q62: aten.tensordot (dims-as-pairs), aten.vander (increasing
    # flag), aten.corrcoef and aten.cov (the normalization matrix:
    # fweights/aweights/correction). Zero CPU fallback on the happy path.
    a = torch.randn(4, 5, 6, 3)
    b_int = torch.randn(6, 3, 2)
    b_pair = torch.randn(5, 3, 2, 4)
    x = torch.randn(6)
    m = torch.randn(3, 9)
    f = torch.randint(1, 4, (9,))
    aw = torch.rand(9) + 0.5
    one_d = torch.randn(12)
    cases = [
        (torch.ops.aten.tensordot.default, (a, b_int, [-2, -1], [0, 1]), {}, "tensordot"),
        (torch.ops.aten.tensordot.default, (a, b_int, [2, 3], [0, 1]), {}, "tensordot"),
        (torch.ops.aten.tensordot.default, (a, b_pair, [1, 3], [0, 1]), {}, "tensordot"),
        (torch.ops.aten.vander.default, (x,), {}, "vander"),
        (torch.ops.aten.vander.default, (x,), {"N": 4}, "vander"),
        (torch.ops.aten.vander.default, (x,), {"N": 4, "increasing": True}, "vander"),
        (torch.ops.aten.corrcoef.default, (m,), {}, "corrcoef"),
        (torch.ops.aten.corrcoef.default, (one_d,), {}, "corrcoef"),
        (torch.ops.aten.cov.default, (m,), {}, "cov"),
        (torch.ops.aten.cov.default, (m,), {"correction": 0}, "cov"),
        (torch.ops.aten.cov.default, (m,), {"fweights": f}, "cov"),
        (torch.ops.aten.cov.default, (m,), {"aweights": aw}, "cov"),
        (torch.ops.aten.cov.default, (m,), {"fweights": f, "aweights": aw}, "cov"),
        (torch.ops.aten.cov.default, (m,), {"correction": 0, "fweights": f, "aweights": aw}, "cov"),
    ]
    for target, ins, kwargs, fam in cases:
        ref = target(*ins, **kwargs)
        g = torch.fx.Graph()
        phs = [g.placeholder(f"p{i}") for i in range(len(ins))]
        n = g.call_function(target, tuple(phs), dict(kwargs))
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(*ins)
        assert stats["cpu"] == [], (stats, str(target), kwargs)
        assert any(fam in s for s in stats["mlx"]), (stats, str(target), kwargs)
        got = torch.as_tensor(out)
        assert tuple(got.shape) == tuple(ref.shape), (
            str(target), kwargs, got.shape, ref.shape)
        assert np.allclose(got.float().numpy(), ref.float().numpy(), atol=1e-4), (
            str(target), kwargs, got, ref)
    print("test_tensordot_vander_corrcoef_cov PASS")


def test_i64_gather_index_sites():
    # Q-72 follow-up: index arrays that arrive int64 must reach the i32
    # index kernels as int32. _max_unpool/_index_reduce cast the incoming
    # index to int32 so every derived `lin` stays int32 for .at/argsort;
    # topk/median/unique_dim take the _searchsorted CPU-stream guard on
    # sort inputs wider than 32 bits.
    mx = mlx_vulkan.mx

    # max_unpool: torch hands int64 indices; the lowered sort/scatter
    # indices must stay int32.
    v = torch.tensor([[[[5.0]]]])
    out = mlx_vulkan._max_unpool(v, torch.tensor([[[[2]]]]), (2, 2))
    ref = torch.nn.functional.max_unpool2d(v, torch.tensor([[[[2]]]]),
                                         kernel_size=2, stride=2)
    assert np.array_equal(np.array(out), ref.numpy()), (out, ref)

    # index_reduce with an int64 index tensor (torch's own index dtype).
    xi = torch.tensor([[10, 20, 30], [40, 50, 60]], dtype=torch.int64)
    si = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.int64)
    out = mlx_vulkan._index_reduce(xi, 0, torch.tensor([0, 0],
                                   dtype=torch.int64), si, "mean", True)
    ref = xi.index_reduce(0, torch.tensor([0, 0]), si, "mean",
                          include_self=True)
    assert np.array_equal(np.array(out), ref.numpy()), (out, ref)

    # repeat_interleave with an int64 repeats tensor.
    x = torch.tensor([10.0, 20.0, 30.0])
    out = mlx_vulkan._repeat_interleave(
        x, torch.tensor([2, 0, 1], dtype=torch.int64))
    ref = torch.repeat_interleave(x, torch.tensor([2, 0, 1]))
    assert np.array_equal(np.array(out), ref.numpy()), (out, ref)

    # >32-bit argsort inputs take the CPU-stream guard.
    x64 = torch.tensor([[5, 1], [3, 4]], dtype=torch.int64)
    vals, idxs = mlx_vulkan._topk(x64, 1, dim=1)
    tv, ti = torch.topk(x64, 1, dim=1)
    assert np.array_equal(np.array(vals), tv.numpy()), (vals, tv)
    assert np.array_equal(np.array(idxs), ti.numpy()), (idxs, ti)

    mv, mi = mlx_vulkan._median_dim(x64, 1)
    rv, ri = torch.median(x64, dim=1)
    assert np.array_equal(np.array(mv), rv.numpy()), (mv, rv)
    assert np.array_equal(np.array(mi), ri.numpy()), (mi, ri)

    uv, uinv, ucnt = mlx_vulkan._unique_dim(
        x64, 0, return_inverse=True, return_counts=True)
    ruv, ruinv, rucnt = torch.unique(x64, dim=0, return_inverse=True,
                                     return_counts=True)
    assert np.array_equal(np.array(uv), ruv.numpy()), (uv, ruv)
    assert np.array_equal(np.array(uinv), ruinv.numpy()), (uinv, ruinv)
    assert np.array_equal(np.array(ucnt), rucnt.numpy()), (ucnt, rucnt)

    print("test_i64_gather_index_sites PASS")


if __name__ == "__main__":
    # Every module-level test_* runs: a fixed call list already let
    # test_nan_family_policy_deferrals rot uncalled (and double-listed
    # others), so the runner iterates the module like test_histogram.py.
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    print("ALL PASS")
