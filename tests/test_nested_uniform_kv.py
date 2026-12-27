"""Single-sequence uniform KV conversion walks the installed cache tree."""
import pytest

from tests.test_apply_mlxlm_series import VERSIONS, _patched_mlx_lm, _run_patched


@pytest.mark.parametrize('version', VERSIONS)
def test_nested_uniform_quantization(tmp_path, version):
    site = _patched_mlx_lm(tmp_path, version)
    _run_patched(r'''
import sys, types
pkg = types.ModuleType('mlx_lm'); pkg.__path__ = [sys.argv[1]]; sys.modules['mlx_lm'] = pkg
from mlx_provenance import native_provenance, provenance_line
p = native_provenance(upstream_cpu=True); print(provenance_line(p)); assert p['verified'] == 'match'
import mlx.core as mx
from mlx_lm.generate import maybe_quantize_kv_cache
from mlx_lm.models.cache import ArraysCache, CacheList, KVCache, QuantizedKVCache, RotatingKVCache

for bits in (4, 8):
    conv, below, ready, ring = ArraysCache(1), KVCache(), KVCache(), RotatingKVCache(max_size=8)
    values = mx.ones((1, 1, 11, 64), dtype=mx.float32)
    conv[0] = values
    for cache, length in ((below, 3), (ready, 11), (ring, 8)):
        cache.update_and_fetch(values[:, :, :length], values[:, :, :length])
    row = CacheList(conv, (below, [ready, ring]))
    prompt_cache = [row]
    maybe_quantize_kv_cache(prompt_cache, 10, 64, None)
    assert row[1][1][0] is ready
    maybe_quantize_kv_cache(prompt_cache, 10, 64, bits)
    packed = row[1][1][0]
    assert prompt_cache[0] is row and row[0] is conv and row[0][0] is values
    assert isinstance(packed, QuantizedKVCache) and packed.offset == 11 and packed.bits == bits
    assert row[1][0] is below and row[1][1][1] is ring
    maybe_quantize_kv_cache(prompt_cache, 0, 64, bits)
    assert row[1][1][0] is packed and isinstance(row[1][0], QuantizedKVCache)
    assert row[1][1][1] is ring
''', site)


@pytest.mark.parametrize('version', VERSIONS)
def test_uniform_quantization_does_not_rewrite_unchanged_slots(tmp_path, version):
    site = _patched_mlx_lm(tmp_path, version)
    _run_patched(r'''
import sys, types
pkg = types.ModuleType('mlx_lm'); pkg.__path__ = [sys.argv[1]]; sys.modules['mlx_lm'] = pkg
from mlx_provenance import native_provenance, provenance_line
p = native_provenance(upstream_cpu=True); print(provenance_line(p)); assert p['verified'] == 'match'
from mlx_lm.generate import maybe_quantize_kv_cache
from mlx_lm.models.cache import ArraysCache, CacheList, QuantizedKVCache

class WriteCountingList(list):
    writes = 0

    def __setitem__(self, key, value):
        self.writes += 1
        super().__setitem__(key, value)

leaves = WriteCountingList([QuantizedKVCache(group_size=64, bits=8)])
row = CacheList(ArraysCache(2), leaves)
prompt_cache = WriteCountingList([row])
children = row.caches
maybe_quantize_kv_cache(prompt_cache, 0, 64, 8)
assert (prompt_cache.writes, leaves.writes) == (0, 0), "unchanged KV slots were rewritten"
assert row.caches is children
''', site)
