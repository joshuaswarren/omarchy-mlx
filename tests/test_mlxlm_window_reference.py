"""Check the opt-in reference against actual one-row MLX-LM attention calls."""
import pytest

from tests.test_apply_mlxlm_series import _patched_mlx_lm, _run_patched
from tests.test_mlxlm_batch_kv_compress import _PROV_SNIPPET


@pytest.fixture(scope="module", params=["0.31.3", "0.32.0"])
def site(tmp_path_factory, request):
    return _patched_mlx_lm(tmp_path_factory.mktemp("window-order"), request.param)


@pytest.mark.parametrize("bits", [None, 4, 8])
def test_window_reference_preserves_decode_order(site, bits):
    _run_patched(_PROV_SNIPPET + f"\nbits = {bits!r}\n" + r"""
import os, sys, types
from pathlib import Path
pkg = types.ModuleType("mlx_lm")
pkg.__path__ = [sys.argv[1]]
sys.modules["mlx_lm"] = pkg
pkg.models = types.ModuleType("mlx_lm.models")
pkg.models.__path__ = [str(Path(sys.argv[1]) / "models")]
sys.modules["mlx_lm.models"] = pkg.models
import mlx.core as mx
from mlx_lm.models.base import scaled_dot_product_attention as sdpa
from mlx_lm.models.cache import RotatingKVCache, RotatingQuantizedKVCache

mx.random.seed(802)
scale = 0.125
q, k, v = [mx.random.uniform(-1, 1, (1, h, 29, 64)) for h in (4, 2, 2)]
mx.eval(q, k, v)

def run(widths, flag):
    os.environ["MLX_OMARCHY_REFERENCE_WINDOW"] = flag
    cache = (RotatingKVCache(8) if bits is None else
             RotatingQuantizedKVCache(8, group_size=64, bits=bits))
    pos, outputs = 0, []
    for width in widths:
        sel = slice(pos, pos+width)
        mask = cache.make_mask(width, window_size=8)
        keys, values = cache.update_and_fetch(k[..., sel, :], v[..., sel, :])
        outputs.append(sdpa(q[..., sel, :], keys, values, cache, scale, mask))
        mx.eval(outputs[-1], cache.state)
        pos += width
        assert cache.offset == pos
    assert pos == q.shape[2]
    return mx.concatenate(outputs, axis=-2)

expected = run([1]*29, "1")
for widths in ([3, 8, 1, 1, 11, 4, 1], [12, 16, 1], [1]*11+[6, 3, 7, 1, 1]):
    result = run(widths, "1")
    assert mx.array_equal(result, expected).item(), (bits, widths, mx.max(mx.abs(result-expected)).item())
""", site)


def test_reference_declines_custom_masks_sinks_and_fixed_prefixes(site):
    _run_patched(_PROV_SNIPPET + r"""
import os, sys, types
from pathlib import Path
pkg = types.ModuleType("mlx_lm")
pkg.__path__ = [sys.argv[1]]
sys.modules["mlx_lm"] = pkg
pkg.models = types.ModuleType("mlx_lm.models")
pkg.models.__path__ = [str(Path(sys.argv[1]) / "models")]
sys.modules["mlx_lm.models"] = pkg.models
import mlx.core as mx
from mlx_lm.models.base import scaled_dot_product_attention as sdpa
from mlx_lm.models.cache import RotatingKVCache
from mlx_lm.omarchy_prefill_sdpa import reference_window

cache = RotatingKVCache(8)
q = mx.ones((1, 1, 3, 64))
k, v = cache.update_and_fetch(q, q)
visible = mx.arange(3)[:, None] >= mx.arange(3)[None]
def reject(*args, **kwargs):
    raise AssertionError("unexpected affine route")
for mask in (None, mx.zeros((3, 3), dtype=mx.bool_), mx.eye(3), visible[None]):
    assert reference_window(q, k, v, cache, 1.0, mask, reject) is None
cache.keep = 1
assert reference_window(q, k, v, cache, 1.0, "causal", reject) is None
cache.keep = 0
from unittest.mock import patch
with patch("mlx_lm.omarchy_prefill_sdpa.reference_window", side_effect=AssertionError):
    os.environ["MLX_OMARCHY_REFERENCE_WINDOW"] = "0"
    mx.eval(sdpa(q, k, v, cache, 1.0, "causal"))
    os.environ["MLX_OMARCHY_REFERENCE_WINDOW"] = "1"
    mx.eval(sdpa(q, k, v, cache, 1.0, "causal", mx.zeros((1,))))
""", site)
