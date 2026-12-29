# SPDX-License-Identifier: MIT
"""Restored prefix-only snapshots preserve logical KV and isolate array updates."""

from tests.test_apply_mlxlm_series import _patched_mlx_lm, _run_patched


CHILD = r"""
import sys
from pathlib import Path

import mlx.core as mx
from mlx_provenance import native_provenance, provenance_line

prov = native_provenance(upstream_cpu=True)
print(provenance_line(prov), file=sys.stderr, flush=True)
assert prov['verified'] == 'match', prov
mx.set_default_device(mx.cpu)
sys.path.insert(0, str(Path(sys.argv[1]).parent))

from mlx_lm.models.cache import KVCache
import mlx_lm.models.cache as cache_module

k = mx.arange(2 * 19 * 8).reshape(1, 2, 19, 8).astype(mx.float16)
v = -k[..., :4]
src = KVCache()
src.update_and_fetch(k, v)
cache = KVCache()
cache.state = src.state

real_concatenate = cache_module.mx.concatenate
def no_concatenate(*args, **kwargs):
    raise AssertionError("prefix-only snapshot concatenated")
cache_module.mx.concatenate = no_concatenate
try:
    direct_k, direct_v = cache.keys_and_values()
    assert mx.array_equal(direct_k, k).item()
    assert mx.array_equal(direct_v, v).item()
finally:
    cache_module.mx.concatenate = real_concatenate


def check(expected_k, expected_v):
    keys, values, offset = cache.state
    assert offset == expected_k.shape[2]
    assert mx.array_equal(keys, expected_k).item()
    assert mx.array_equal(values, expected_v).item()
    keys[..., :1, :] = -1000
    values[..., :1, :] = 1000
    restored_k, restored_v = cache.keys_and_values()
    assert mx.array_equal(restored_k, expected_k).item()
    assert mx.array_equal(restored_v, expected_v).item()
    restored_k[..., :1, :] = -2000
    restored_v[..., :1, :] = 2000
    reread_k, reread_v = cache.keys_and_values()
    assert mx.array_equal(reread_k, expected_k).item()
    assert mx.array_equal(reread_v, expected_v).item()


check(k, v)
cache.trim(3)
check(k[..., :16, :], v[..., :16, :])
add_k = -k[..., 16:, :]
add_v = -v[..., 16:, :]
cache.update_and_fetch(add_k, add_v)
check(mx.concatenate([k[..., :16, :], add_k], axis=2),
      mx.concatenate([v[..., :16, :], add_v], axis=2))
cache.trim(3)
check(k[..., :16, :], v[..., :16, :])
assert mx.array_equal(src.keys_and_values()[0], k).item()
assert mx.array_equal(src.keys_and_values()[1], v).item()
"""


def test_restored_prefix_snapshot_is_logical_and_independent(tmp_path):
    site = _patched_mlx_lm(tmp_path, "0.32.0")
    _run_patched(CHILD, site)
