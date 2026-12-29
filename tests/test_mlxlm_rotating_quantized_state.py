"""Quantized windows must be usable after an MLX-LM prompt-cache round trip."""
import ast
from importlib.metadata import PackageNotFoundError, version
from types import SimpleNamespace as NS

import pytest

from tests.test_apply_mlxlm_series import _apply, _pristine_venv, _run_patched


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    root = _pristine_venv(tmp_path_factory.mktemp("rotating-state"), "0.32.0")
    result = _apply(root)
    assert result.returncode == 0, result.stdout[-400:] + result.stderr[-400:]
    return root / "lib/python3.11/site-packages/mlx_lm"


@pytest.fixture(scope="module")
def api(site):
    # Stand in for mlx.utils on the nested tuples of packed planes.
    def tree_map(fn, tree):
        if isinstance(tree, tuple):
            return tuple(tree_map(fn, child) for child in tree)
        return fn(tree)

    path = site / "models/cache.py"
    names = {"_BaseCache", "RotatingKVCache", "RotatingQuantizedKVCache", "CacheList"}
    module = ast.parse("from __future__ import annotations\n")
    module.body.extend(n for n in ast.parse(path.read_text()).body
                       if getattr(n, "name", None) in names)
    ns = {"tree_map": tree_map}
    exec(compile(module, str(path), "exec"), ns)
    return NS(**ns)


class Plane:
    def __init__(self, rows):
        self.rows = rows
        self.shape = (1, 2, len(rows), 1)

    def __getitem__(self, index):
        return Plane(self.rows[index[-2]])


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("offset, cursor", [(0, 0), (5, 5), (8, 8), (23, 5)])
def test_restore_window(api, bits, nested, offset, cursor):
    layer = api.RotatingQuantizedKVCache(8, keep=2, group_size=32, bits=bits)
    layer.offset, layer._idx = offset, cursor
    if offset:
        layer.keys = tuple(Plane(range(i, i + 8)) for i in (0, 10, 20))
        layer.values = tuple(Plane(range(i, i + 8)) for i in (30, 40, 50))
    outer = api.CacheList(api.CacheList(layer)) if nested else layer
    restored = type(outer).from_state(outer.state)
    if nested:
        restored = restored[0][0]
    assert restored.meta_state == layer.meta_state
    assert restored.size() == min(offset, 8)
    if offset:
        for original, saved in ((layer.keys, restored.keys), (layer.values, restored.values)):
            assert [p.rows for p in saved] == [p.rows[:offset] for p in original]
            assert all(len(p.rows) == 8 for p in original)
    else:
        assert restored.keys is restored.values is None


def test_old_window_without_cursor_requires_rebuilding(api):
    with pytest.raises(ValueError, match="rebuild"):
        api.RotatingQuantizedKVCache.from_state((None, None))


def test_plane_assignment_keeps_initialized_window(api):
    layer = api.RotatingQuantizedKVCache(8, keep=2, group_size=32, bits=4)
    before = layer.meta_state
    keys, values = (1, 2, 3), (4, 5, 6)
    layer.state = keys, values
    assert (layer.keys, layer.values, layer.meta_state) == (keys, values, before)


def test_safetensors_continuation(site):
    try:
        version("mlx-cpu")
    except PackageNotFoundError:
        pytest.skip("requires the upstream MLX CPU wheel")
    _run_patched("""
import sys
import tempfile
import types
from pathlib import Path
from mlx_provenance import native_provenance, provenance_line
import mlx.core as mx

p = native_provenance(upstream_cpu=True)
print(provenance_line(p), flush=True)
assert p["verified"] == "match" and mx.default_device() == mx.cpu
pkg = types.ModuleType("mlx_lm")
pkg.__path__ = [sys.argv[1]]
sys.modules["mlx_lm"] = pkg
from mlx_lm.models.cache import (
    CacheList, RotatingQuantizedKVCache, load_prompt_cache, save_prompt_cache,
)

mx.random.seed(3)
with tempfile.TemporaryDirectory() as tmp:
    path = str(Path(tmp) / 'test.safetensors')
    for bits in (4, 8):
        for count in (0, 3, 13):
            ring = RotatingQuantizedKVCache(8, keep=2, group_size=32, bits=bits)
            for _ in range(count):
                x = mx.random.normal((1, 1, 1, 64))
                ring.update_and_fetch(x, -x)
            save_prompt_cache(path, [ring, CacheList(ring)], {"model": "test"})
            restored, metadata = load_prompt_cache(path, return_metadata=True)
            assert metadata == {"model": "test"}
            others = [restored[0], restored[1][0]]
            for other in others:
                assert other.meta_state == ring.meta_state
                if count == 3:
                    for plane in (*other.keys, *other.values):
                        assert plane.shape[2] == count
            for width in (1, 3, 1):
                x = mx.random.normal((1, 1, width, 64))
                expected = ring.update_and_fetch(x, -x)
                for other in others:
                    actual = other.update_and_fetch(x, -x)
                    assert other.meta_state == ring.meta_state
                    for a, b in zip(actual, expected):
                        assert len(a) == len(b) == 3
                        for u, v in zip(a, b):
                            assert mx.array_equal(u, v).item()
""", site)
