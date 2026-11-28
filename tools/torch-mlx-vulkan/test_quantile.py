#!/usr/bin/env python3
"""Q-14: aten.quantile/nanquantile parity + the executor-path proof.

Written as a standalone file so the suite stays a single test module.
Runs against torch CPU (the reference) and the mlx_vulkan executor
(the lowering under test).
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mlx_vulkan


def _executor_for(target, args):
    import torch.fx

    g = torch.fx.Graph()
    phs = [g.placeholder(f"p{i}") for i in range(len(args))]
    n = g.call_function(target, tuple(phs), {})
    g.output(n)
    gm = torch.fx.GraphModule(torch.nn.Module(), g)
    return mlx_vulkan.make_executor(gm)


def _fam_in_stats(target, stats):
    nm = getattr(target, "__name__", str(target))
    fam = nm.split("aten.")[-1].split(".")[0]
    return any(fam == s or fam in s for s in stats["mlx"])


def test_quantile_fp32_parity():
    rng = np.random.RandomState(7)
    x = rng.randn(64).astype(np.float32)
    qs = [0.25, 0.5, 0.75]
    ref = torch.ops.aten.quantile.default(torch.tensor(x), torch.tensor(qs))
    xg = torch.tensor(x)
    qg = torch.tensor(qs)
    g = torch.fx.Graph()
    px, pq = g.placeholder("x"), g.placeholder("q")
    n = g.call_function(torch.ops.aten.quantile.default, (px, pq), {})
    g.output(n)
    gm = torch.fx.GraphModule(torch.nn.Module(), g)
    run, stats = mlx_vulkan.make_executor(gm)
    out = run(xg, qg)
    assert stats["cpu"] == [], stats
    assert _fam_in_stats(torch.ops.aten.quantile.default, stats), stats
    assert torch.allclose(out.float(), ref, atol=1e-5), (out, ref)


def test_quantile_scalar_q_and_edges():
    rng = np.random.RandomState(8)
    x = rng.randn(33).astype(np.float32)
    for q in (0.0, 0.5, 1.0):
        ref = torch.ops.aten.quantile.default(torch.tensor(x), torch.tensor(q))
        xg = torch.tensor(x)
        qg = torch.tensor(q)
        g = torch.fx.Graph()
        px, pq = g.placeholder("x"), g.placeholder("q")
        n = g.call_function(torch.ops.aten.quantile.default, (px, pq), {})
        g.output(n)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        run, stats = mlx_vulkan.make_executor(gm)
        out = run(xg, qg)
        assert tuple(out.shape) == tuple(ref.shape), (q, out.shape, ref.shape)
        assert torch.allclose(out.float(), ref, atol=1e-5), (q, out, ref)


def test_nanquantile_parity_and_executor_path():
    rng = np.random.RandomState(9)
    x = rng.randn(64).astype(np.float32)
    x[::7] = np.nan
    qs = [0.25, 0.5, 0.75]
    clean = torch.tensor(x[~np.isnan(x)])
    ref = torch.ops.aten.nanquantile.default(clean, torch.tensor(qs))
    xg = torch.tensor(x)
    qg = torch.tensor(qs)
    g = torch.fx.Graph()
    px, pq = g.placeholder("x"), g.placeholder("q")
    n = g.call_function(torch.ops.aten.nanquantile.default, (px, pq), {})
    g.output(n)
    gm = torch.fx.GraphModule(torch.nn.Module(), g)
    run, stats = mlx_vulkan.make_executor(gm)
    out = run(xg, qg)
    assert stats["cpu"] == [], stats
    assert _fam_in_stats(torch.ops.aten.nanquantile.default, stats), stats
    assert torch.allclose(out.float(), ref, atol=1e-5), (out, ref)


if __name__ == "__main__":
    test_quantile_fp32_parity()
    print("test_quantile_fp32_parity PASS")
    test_quantile_scalar_q_and_edges()
    print("test_quantile_scalar_q_and_edges PASS")
    test_nanquantile_parity_and_executor_path()
    print("test_nanquantile_parity_and_executor_path PASS")
    print("ALL PASS")
