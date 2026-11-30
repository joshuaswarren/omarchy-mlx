# Q-51: aten.sort/argsort/msort — descending flag, dim arg, stable flag.
# mx.argsort is documented stable, so stable=True needs no defer; integral
# sorts run on an explicit CPU stream (no integral argsort kernel in the
# omarchy backend), which is still the MLX path — not a torch fallback.
import numpy as np
import torch

import mlx_vulkan
import mlx.core as mx


def _np(a):
    return np.array(a)


def _sort_parity(name, target, ins, tail, ref):
    g = torch.fx.Graph()
    x = g.placeholder("x")
    n = g.call_function(target, (x,) + tail, {})
    g.output(n)
    gm = torch.fx.GraphModule(torch.nn.Module(), g)
    run, stats = mlx_vulkan.make_executor(gm)
    out = run(*ins)
    assert stats["cpu"] == [], (name, stats, [str(t.target) for t in gm.graph.nodes])
    if isinstance(ref, tuple):
        rv, ri = ref
        assert np.allclose(_np(out[0]).astype(np.float64), rv.float().numpy(), atol=1e-6, equal_nan=True), (name, _np(out[0]), rv)
        assert np.array_equal(_np(out[1]), ri.numpy()), (name, _np(out[1]), ri)
    else:
        assert np.array_equal(_np(out), ref.numpy()), (name, _np(out), ref)


def test_sort():
    # dim/descending/stable variants on float and int tensors with
    # duplicate keys; stable=True keeps first-seen index order on ties.
    x = torch.tensor([[3.0, 1.0, 2.0, 1.0], [0.5, -2.0, 0.5, 4.0]])
    for dim, desc, stable in [(-1, False, None), (0, False, None),
                              (-1, True, None), (1, True, True), (0, True, True)]:
        op = torch.ops.aten.sort.stable if stable else torch.ops.aten.sort.default
        tail = (dim, desc, stable) if stable else (dim, desc)
        _sort_parity(f"sort dim={dim} desc={desc} stable={stable}", op, (x,), tail,
                     torch.sort(x, dim=dim, descending=desc, stable=bool(stable)))
    xi = torch.tensor([[3, -2**31, 1, 1], [0, 7, 0, -2**31]], dtype=torch.int64)
    for dim, desc in [(-1, False), (-1, True), (0, True)]:
        _sort_parity(f"sort int64 dim={dim} desc={desc}", torch.ops.aten.sort.default,
                     (xi,), (dim, desc), torch.sort(xi, dim=dim, descending=desc))
    # NaN: aten treats NaN as greater than every value, so it ends ascending
    # and starts descending.
    xn = torch.tensor([[1.0, float("nan"), 2.0, float("nan")], [0.5, -2.0, 0.5, 4.0]])
    for desc in (False, True):
        _sort_parity(f"sort nan desc={desc}", torch.ops.aten.sort.default,
                     (xn,), (-1, desc), torch.sort(xn, dim=-1, descending=desc))
        _sort_parity(f"argsort nan desc={desc}", torch.ops.aten.argsort.default,
                     (xn,), (-1, desc), torch.argsort(xn, dim=-1, descending=desc))
    print("test_sort PASS")


def test_argsort():
    x = torch.tensor([[3.0, 1.0, 2.0, 1.0], [0.5, -2.0, 0.5, 4.0]])
    for dim, desc, stable in [(-1, False, None), (0, False, None),
                              (-1, True, None), (1, True, True)]:
        op = torch.ops.aten.argsort.stable if stable else torch.ops.aten.argsort.default
        tail = (dim, desc, stable) if stable else (dim, desc)
        _sort_parity(f"argsort dim={dim} desc={desc} stable={stable}", op, (x,), tail,
                     torch.argsort(x, dim=dim, descending=desc, stable=bool(stable)))
    xi = torch.tensor([[3, -2**31, 1, 1], [0, 7, 0, -2**31]], dtype=torch.int64)
    for dim, desc in [(-1, False), (-1, True), (0, True)]:
        _sort_parity(f"argsort int64 dim={dim} desc={desc}", torch.ops.aten.argsort.default,
                     (xi,), (dim, desc), torch.argsort(xi, dim=dim, descending=desc))
    print("test_argsort PASS")


def test_msort():
    x = torch.tensor([[3.0, 1.0], [0.5, -2.0], [2.0, 4.0]])
    _sort_parity("msort f32", torch.ops.aten.msort.default, (x,), (), torch.msort(x))
    xi = torch.tensor([[3, -2**31], [0, 7], [-5, 1]], dtype=torch.int64)
    _sort_parity("msort int64", torch.ops.aten.msort.default, (xi,), (), torch.msort(xi))
    print("test_msort PASS")


if __name__ == "__main__":
    test_sort()
    test_argsort()
    test_msort()
    print("ALL PASS")
