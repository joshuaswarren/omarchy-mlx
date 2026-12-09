#!/usr/bin/env python3
"""PT-AL-b: the piecewise activation family parity (MobileNetV3 et al.).

Covers aten.hardsigmoid / aten.hardswish (with the inplace overloads),
aten.hardshrink / aten.softshrink (lambd threshold parameter), and
F.tanhshrink / F.softsign — the last two have no aten op; they dispatch
through FUNC_TABLE's functional mapping.

Each case drives the op through make_executor on a hand-built fx graph
(compiled path, stats prove mlx lowering with zero CPU fallback) plus a
direct spec call for bf16 dtype fidelity.

fp32 compares at atol=1e-5; bf16 compares upcast at bf16-mantissa
tolerance.

Runs under plain python3 (no pytest needed) or pytest.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import torch.nn.functional as F
import mlx.core as mx
import mlx_vulkan


# spans every piece boundary: +-3 clamps, +-lambd thresholds, zeros, signs
X = torch.tensor([[-4.0, -3.0, -1.0, 0.0, 1.0, 3.0, 4.0],
                  [-0.5, -0.25, 0.25, 0.5, 0.6, 2.0, -2.0]])
XB = X.bfloat16()


def _provenance():
    # AGENTS.md: a parity result travels with the loaded binary's identity.
    # The repo gate hashes the loaded libmlx against the wheel's RECORD and
    # refuses on mismatch; a bare file copy outside the tree falls back to a
    # direct libmlx hash.
    scripts = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           os.pardir, os.pardir, "scripts")
    if os.path.exists(os.path.join(scripts, "mlx_provenance.py")):
        sys.path.insert(0, scripts)
        import mlx_provenance
        prov = mlx_provenance.installed_provenance()
        line = mlx_provenance.provenance_line(prov)
        if prov["verified"] == "mismatch":
            print(f"{line}\nREFUSING TO MEASURE: {prov['mismatch']}",
                  file=sys.stderr)
            sys.exit(3)
        print(line)
        return
    import hashlib
    lib = os.path.join(os.path.dirname(mx.__file__), "lib", "libmlx.so")
    h = hashlib.sha256(open(lib, "rb").read()).hexdigest()[:16]
    print(f"provenance: mx={mx.__version__} libmlx sha256:{h} "
          "(source build, no RECORD)")


_provenance()


def _run_case(target, ins, args, ref, atol):
    g = torch.fx.Graph()
    phs = [g.placeholder(f"p{i}") for i in range(len(ins))]
    n = g.call_function(target, (phs[0],) + args, {})
    g.output(n)
    gm = torch.fx.GraphModule(torch.nn.Module(), g)
    run, stats = mlx_vulkan.make_executor(gm)
    out = run(*ins)
    ref = torch.as_tensor(ref)
    assert stats["cpu"] == [], (stats, [str(t.target) for t in gm.graph.nodes])
    got = out.float().numpy()
    assert np.allclose(got, ref.float().numpy(), atol=atol), \
        (str(target), args, got, ref.float().numpy())
    assert out.dtype == ref.dtype or (
        ref.dtype == torch.bfloat16 and out.dtype == torch.float32), \
        (str(target), out.dtype, ref.dtype)


def _eager_bf16(spec_name, ref_fn, *args):
    low = mlx_vulkan._FUNC_SPECS[spec_name](mlx_vulkan._mx(XB), *args)
    assert low.dtype == mx.bfloat16, (spec_name, low.dtype)
    ref = ref_fn(XB, *args)
    assert np.allclose(np.array(low.astype(mx.float32)),
                       ref.float().numpy(), atol=2e-2), (spec_name, args)


def test_hardsigmoid():
    for target in (torch.ops.aten.hardsigmoid.default,
                   torch.ops.aten.hardsigmoid_.default):
        _run_case(target, (X,), (), torch.ops.aten.hardsigmoid.default(X), 1e-5)
        _run_case(target, (XB,), (), torch.ops.aten.hardsigmoid.default(XB), 2e-2)
    _eager_bf16("hardsigmoid", torch.ops.aten.hardsigmoid.default)
    print("test_hardsigmoid PASS")


def test_hardswish():
    for target in (torch.ops.aten.hardswish.default,
                   torch.ops.aten.hardswish_.default):
        _run_case(target, (X,), (), torch.ops.aten.hardswish.default(X), 1e-5)
        _run_case(target, (XB,), (), torch.ops.aten.hardswish.default(XB), 2e-2)
    _eager_bf16("hardswish", torch.ops.aten.hardswish.default)
    print("test_hardswish PASS")


def test_hardshrink():
    # aten.hardshrink(self, lambd=0.5): x if |x| > lambd else 0
    for lambd in (0.5, 0.6, 1.0):
        _run_case(torch.ops.aten.hardshrink.default, (X,), (lambd,),
                  torch.ops.aten.hardshrink.default(X, lambd), 1e-5)
    _run_case(torch.ops.aten.hardshrink.default, (XB,), (0.4,),
              torch.ops.aten.hardshrink.default(XB, 0.4), 2e-2)
    _eager_bf16("hardshrink", torch.ops.aten.hardshrink.default, 0.6)
    print("test_hardshrink PASS")


def test_softshrink():
    # aten.softshrink(self, lambd=0.5): x-lambd if x > lambd,
    # x+lambd if x < -lambd, else 0
    for lambd in (0.5, 0.75):
        _run_case(torch.ops.aten.softshrink.default, (X,), (lambd,),
                  torch.ops.aten.softshrink.default(X, lambd), 1e-5)
    _run_case(torch.ops.aten.softshrink.default, (XB,), (0.4,),
              torch.ops.aten.softshrink.default(XB, 0.4), 2e-2)
    _eager_bf16("softshrink", torch.ops.aten.softshrink.default, 0.75)
    print("test_softshrink PASS")


def test_tanhshrink():
    # no aten.tanhshrink — F.tanhshrink dispatches via FUNC_TABLE.
    # x - tanh(x): the spec is a composite over aten primitives.
    for ins, atol in ((X, 1e-5), (XB, 2e-2)):
        _run_case(F.tanhshrink, ins, (), F.tanhshrink(ins[0]), atol)
    _eager_bf16("tanhshrink", F.tanhshrink)
    print("test_tanhshrink PASS")


def test_softsign():
    # no aten.softsign — F.softsign dispatches via FUNC_TABLE.
    # x / (1 + |x|)
    for ins, atol in ((X, 1e-5), (XB, 2e-2)):
        _run_case(F.softsign, ins, (), F.softsign(ins[0]), atol)
    _eager_bf16("softsign", F.softsign)
    print("test_softsign PASS")


if __name__ == "__main__":
    test_hardsigmoid()
    test_hardswish()
    test_hardshrink()
    test_softshrink()
    test_tanhshrink()
    test_softsign()
    print("PT-AL-b PASS: hardsigmoid, hardswish, hardshrink, softshrink,"
          " tanhshrink, softsign — fp32/bf16 parity, zero CPU fallback")
