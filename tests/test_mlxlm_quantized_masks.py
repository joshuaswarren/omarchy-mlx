"""Exercise the Python affine attention fallback on both patched wheels."""
import pytest

from tests.test_apply_mlxlm_series import _patched_mlx_lm, _run_patched
from tests.test_mlxlm_batch_kv_compress import _PROV_SNIPPET


@pytest.fixture(scope="module", params=["0.31.3", "0.32.0"])
def site(tmp_path_factory, request):
    return _patched_mlx_lm(tmp_path_factory.mktemp("masked-kv"), request.param)


@pytest.mark.parametrize("kind", ["bool", "additive", "causal", "batch", "kv", "query"])
def test_empty_rows_and_visible_neighbors(site, kind):
    _run_patched(_PROV_SNIPPET + f"\nkind = {kind!r}\n" + r"""
import importlib.util
import os
import sys
from pathlib import Path
import mlx.core as mx

spec = importlib.util.spec_from_file_location("base", Path(sys.argv[1]) / "models/base.py")
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
os.environ["MLX_OMARCHY_PREFILL_CHUNK"] = "0"
# Zero queries isolate the mask. Distinct nonzero values expose wrong
# batch/head broadcasting, and a uniform output on a hidden row.
b, h, g, rows, cols, d = 2, 2, 3, 4, 3, 64
queries = mx.zeros((b, h*g, rows, d))
values = mx.arange(1, b*h*cols*d+1, dtype=mx.float32).reshape(b, h, cols, d) / 256

for bits in (4, 8):
    packed = mx.quantize(values, group_size=d, bits=bits)
    reference = mx.dequantize(*packed, group_size=d, bits=bits)
    v = mx.repeat(reference, g, axis=1)
    hidden = mx.zeros_like(v[:, :, 0])
    if kind == "causal":
        mask = "causal"
        expected = mx.stack([hidden, v[:, :, 0], v[:, :, :2].mean(axis=2), v.mean(axis=2)], axis=2)
    else:
        # [batch, head, row, key] with alternating choices of visible key.
        n = {"batch": b, "kv": b*h, "query": b*h*g}.get(kind, 1)
        chosen = mx.arange(n) % cols
        visible = chosen[:, None] == mx.arange(cols)[None]
        mask = mx.stack([mx.zeros_like(visible), visible, ~visible, mx.ones_like(visible)], axis=1)
        if kind in ("bool", "additive"):
            mask = mask[0]
        elif kind in ("query", "kv"):
            mask = mask.reshape(b, n//b, rows, cols)
        if kind == "additive":
            # Finite bias, even the lowest representable value, is visible.
            mask = mx.where(mask, 0.0, -mx.inf)
            mask[-1] = mx.finfo(mx.float32).min
        ix = mx.repeat(chosen, b*h*g//n).reshape(b, h*g, 1, 1)
        selected = mx.take_along_axis(v, ix, axis=2).squeeze(2)
        expected = mx.stack([hidden, selected, (v.sum(axis=2)-selected)/2, v.mean(axis=2)], axis=2)
    actual = base.quantized_scaled_dot_product_attention(
        queries, packed, packed, 1.0, mask, group_size=d, bits=bits
    )
    assert actual.shape == expected.shape
    assert mx.all(actual[:, :, 0] == 0).item(), (kind, bits, actual[:, :, 0, 0])
    assert mx.allclose(actual, expected, atol=1e-5, rtol=0).item(), (kind, bits)
""", site)


def test_affine_attention_preserves_query_input(site):
    _run_patched(_PROV_SNIPPET + r"""
import importlib.util
import sys
from pathlib import Path
import mlx.core as mx

spec = importlib.util.spec_from_file_location("base", Path(sys.argv[1]) / "models/base.py")
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
q = mx.ones((1, 1, 1, 64))
kv = mx.quantize(mx.ones((1, 1, 3, 64)), group_size=64, bits=4)
base.quantized_scaled_dot_product_attention(q, kv, kv, 0.125, None, bits=4)
assert mx.all(q == 1).item()
""", site)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32"])
def test_finite_row_offsets_preserve_nonzero_scores(site, dtype):
    _run_patched(_PROV_SNIPPET + f"\ndtype = {dtype!r}\n" + r"""
import importlib.util
import math
import os
import sys
from pathlib import Path
import mlx.core as mx

spec = importlib.util.spec_from_file_location("base", Path(sys.argv[1]) / "models/base.py")
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
d = getattr(mx, dtype)
lo = mx.finfo(d).min
mask = mx.array([[lo, lo, lo], [lo, -mx.inf, lo], [-mx.inf]*3, [-lo]*3, [0, -1, -4]], dtype=d)
def packed(rows):
    a = mx.array(rows, dtype=d).reshape(1, 1, 3, 1)
    return mx.quantize(mx.broadcast_to(a, (1, 1, 3, 64)), group_size=64, bits=bits)
def mean(steps):
    weights = [math.exp(x) for x in steps]
    return sum((i+1)*w for i,w in enumerate(weights)) / sum(weights)
for bits in (4, 8):
    v = packed([1, 2, 3])
    # Constant keys yield -32. The stepped keys yield -32, -30 and -28.
    for step in (0, 2):
        # Keep the stepped dot products exact in the CPU BF16 accumulator.
        n = 16 if step else 64
        q = mx.broadcast_to((mx.arange(64) < n).astype(d) * (-128/n), (1, 1, 5, 64))
        k = packed([2, 2-step/16, 2-step/8])
        full = mean([0, step, 2*step])
        expected = mx.array([full, mean([0, -math.inf, 2*step]), 0, full,
                             mean([0, step-1, 2*step-4])]).reshape(1, 1, 5, 1)
        modes = ("0", "auto") if hasattr(base, "_quantized_sdpa_chunked") else ("0",)
        for mode in modes:
            os.environ["MLX_OMARCHY_PREFILL_CHUNK"] = mode
            os.environ["MLX_OMARCHY_SDPA_AUTO_CHUNK_BYTES"] = "1"
            calls = []
            def tiles(*args):
                calls.append(args)
                return 2, 2
            base._resolve_sdpa_tiles = tiles
            actual = base.quantized_scaled_dot_product_attention(q, k, v, 0.125, mask, 64, bits)
            assert bool(calls) == (mode == "auto")
            assert actual.dtype == d
            assert mx.all(actual[:, :, 2] == 0).item()
            tol = {"float16": 0.003, "bfloat16": 0.02, "float32": 1e-5}[dtype]
            error = mx.max(mx.abs(actual.astype(mx.float32) - expected)).item()
            assert error < tol, (mode, bits, step, error, actual[0, 0, :, 0])
""", site)
