#!/usr/bin/env python3
"""Q-52: aten.triu/diagonal/trace parity + the executor-path proof.

triu is already lowered on main; the PR adds the diagonal/trace lowerings
and proves all three run on the mlx executor with zero CPU fallback.
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mlx_vulkan


def _run(target, args):
    g = torch.fx.Graph()
    phs = [g.placeholder(f"p{i}") for i in range(len(args))]
    n = g.call_function(target, tuple(phs), {})
    g.output(n)
    gm = torch.fx.GraphModule(torch.nn.Module(), g)
    run, stats = mlx_vulkan.make_executor(gm)
    out = run(*args)
    fam = getattr(target, "__name__", str(target)).split(".")[0]
    fam = fam.split("aten.")[-1]
    assert stats["cpu"] == [], stats
    assert any(fam == s or s.startswith(fam) for s in stats["mlx"]), (fam, stats)
    return out


def _check(out, ref, tag, atol=1e-5):
    assert torch.allclose(out.float(), ref.float(), atol=atol), (tag, out, ref)


def test_triu_offsets_and_nonsquare():
    rng = np.random.RandomState(11)
    for shape in ((5, 5), (3, 6), (6, 3)):
        x = torch.tensor(rng.randn(*shape).astype(np.float32))
        for k in (-2, -1, 0, 1, 2):
            ref = torch.ops.aten.triu.default(x, k)
            out = _run(torch.ops.aten.triu.default, (x, k))
            _check(out, ref, f"triu{shape}k{k}")


def test_diagonal_offsets_dims_nonsquare():
    rng = np.random.RandomState(12)
    x2 = torch.tensor(rng.randn(4, 7).astype(np.float32))
    for k in (-3, -1, 0, 1, 3):
        ref = torch.ops.aten.diagonal.default(x2, k)
        out = _run(torch.ops.aten.diagonal.default, (x2, k))
        _check(out, ref, f"diag2 k{k}")
    x3 = torch.tensor(rng.randn(2, 4, 5).astype(np.float32))
    for (d1, d2, k) in ((0, 1, 0), (0, 2, -1), (1, 2, 2), (2, 0, 0)):
        ref = torch.ops.aten.diagonal.default(x3, k, d1, d2)
        out = _run(torch.ops.aten.diagonal.default, (x3, k, d1, d2))
        _check(out, ref, f"diag3 {d1}{d2} k{k}")


def test_trace_matrix_zero_cpu():
    rng = np.random.RandomState(13)
    x = torch.tensor(rng.randn(5, 4).astype(np.float32))
    ref = torch.ops.aten.trace.default(x)
    out = _run(torch.ops.aten.trace.default, (x,))
    _check(out, ref, "trace")
    xi = torch.tensor(rng.randint(-9, 9, (3, 3)).astype(np.int64))
    refi = torch.ops.aten.trace.default(xi)
    outi = _run(torch.ops.aten.trace.default, (xi,))
    _check(outi, refi, "trace-int", atol=0)


if __name__ == "__main__":
    test_triu_offsets_and_nonsquare()
    print("test_triu_offsets_and_nonsquare PASS")
    test_diagonal_offsets_dims_nonsquare()
    print("test_diagonal_offsets_dims_nonsquare PASS")
    test_trace_matrix_zero_cpu()
    print("test_trace_matrix_zero_cpu PASS")
    print("ALL PASS")
