# Copyright © 2026 Joshua Warren / omarchy-mlx contributors.
# SPDX-License-Identifier: MIT
"""KV quantization must consume the logical prefix and tail after state restore."""

import pytest

from tests.test_apply_mlxlm_series import _patched_mlx_lm, _run_patched


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    return _patched_mlx_lm(tmp_path_factory.mktemp("twoseg-sealkv"), "0.32.0")


CHILD = r"""
import os
import sys
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten
from mlx_provenance import native_provenance, provenance_line

prov = native_provenance(upstream_cpu=True)
print(provenance_line(prov), file=sys.stderr, flush=True)
assert prov["verified"] == "match", prov
mx.set_default_device(mx.cpu)
sys.path.insert(0, str(Path(sys.argv[1]).parent))

from mlx_lm.generate import configure_seal_kv, maybe_quantize_kv_cache
from mlx_lm.models.cache import KVCache, SealedQuantizedKVCache
from mlx_lm.models.kvarn import KVarNQuantizedKVCache

restore, initial, trim, tail = CASE
mx.random.seed(42)
k = mx.random.normal((1, 2, 340, 128)).astype(mx.bfloat16)
v = mx.random.normal((1, 2, 340, 128)).astype(mx.bfloat16)
src = KVCache()
if initial:
    src.update_and_fetch(k[..., :initial, :], v[..., :initial, :])
if restore:
    cache = KVCache()
    cache.state = src.state
    assert (cache.prefix_keys is not None) == bool(initial)
else:
    cache = src
if trim:
    assert cache.trim(trim) == trim
live = initial - trim
expected_k, expected_v = k[..., :live, :], v[..., :live, :]
if tail:
    # Append different rows from the ones discarded by trim.
    tk, tv = k[..., 290:290 + tail, :], v[..., 290:290 + tail, :]
    cache.update_and_fetch(tk, tv)
    expected_k = mx.concatenate([expected_k, tk], axis=-2)
    expected_v = mx.concatenate([expected_v, tv], axis=-2)
live += tail
assert cache.offset == live

# Affine quantization must preserve packed words, scales and biases, not just
# the dequantized values. Use a dense copy of the logical sequence as oracle.
if live:
    for group_size, bits in ((32, 4), (64, 8)):
        dense = KVCache()
        dense.update_and_fetch(expected_k, expected_v)
        expected = dense.to_quantized(group_size, bits)
        quant = cache.to_quantized(group_size, bits)
        assert quant.offset == expected.offset
        add_k, add_v = k[..., -17:, :], v[..., -17:, :]
        for step in range(2):
            for actual, reference in zip(quant.keys_and_values(), expected.keys_and_values()):
                for a, b in zip(actual, reference):
                    assert a.dtype == b.dtype and mx.array_equal(a, b).item()
            if step == 0:
                quant.update_and_fetch(add_k, add_v)
                expected.update_and_fetch(add_k, add_v)
else:
    quant = cache.to_quantized()
    assert quant.offset == 0 and quant.empty()

# Compare the real conversion route with sealing the same arrays directly.
# Equality tests the boundary between prefix and tail, not quantization error.
ref = SealedQuantizedKVCache(group_size=64, bits=4, v_bits=2)
if live:
    ref.update_and_fetch(expected_k, expected_v)
configure_seal_kv(True, v_bits=2)
caches = [cache]
maybe_quantize_kv_cache(caches, live, 64, 4)
got = caches[0]
assert isinstance(got, SealedQuantizedKVCache)
assert (got.k_bits, got.v_bits) == (4, 2)
assert got.offset == live, (got.offset, live)


def check_view(length):
    assert got.offset == length
    assert got.sealed_len == length // got.block * got.block
    if length == 0:
        assert got.keys_and_values() == (None, None)
    else:
        for name, actual, expected in zip("KV", got.keys_and_values(), ref.keys_and_values()):
            assert actual.shape == expected.shape == (1, 2, length, 128), name
            assert mx.array_equal(actual, expected).item(), name


check_view(live)
# Follow-up appends must preserve the token position and seal the next block.
add_k, add_v = k[..., -17:, :], v[..., -17:, :]
got.update_and_fetch(add_k, add_v)
ref.update_and_fetch(add_k, add_v)
check_view(live + 17)

# KVarN tiles may straddle the split. Compare packed planes and the residual
# against quantizing the original logical rows in one contiguous update.
configure_seal_kv(False)
os.environ["MLX_OMARCHY_KVARN"] = "1"
for tile in (64, 128):
    os.environ["MLX_OMARCHY_KVARN_TILE"] = str(tile)
    caches = [cache]
    maybe_quantize_kv_cache(caches, live, 64, 4)
    got = caches[0]
    assert isinstance(got, KVarNQuantizedKVCache)
    ref = KVarNQuantizedKVCache(tile=tile)
    if live:
        ref.update_and_fetch(expected_k, expected_v)
    for length in (live, live + 17):
        if length != live:
            got.update_and_fetch(add_k, add_v)
            ref.update_and_fetch(add_k, add_v)
        assert got.offset == ref.offset == length, (tile, got.offset, length)
        if not length:
            assert got.empty()
            continue
        actual, expected = map(lambda c: dict(tree_flatten(c.state)), (got, ref))
        assert actual.keys() == expected.keys()
        for name, a in actual.items():
            b = expected[name]
            assert a.dtype == b.dtype and mx.array_equal(a, b).item(), (tile, length, name)
if restore:
    assert src.offset == initial
"""


@pytest.mark.parametrize(
    "restore,initial_lengths,trim,tail",
    [
        (False, (33,), 0, 0),
        (True, (0,), 0, 0),
        (True, (273,), 0, 0),
        # The same seven-token tail stays within a tile or crosses both tile sizes.
        (True, (31, 125), 0, 7),
        (True, (273,), 11, 5),
    ],
    ids=["unsplit", "empty-restore", "prefix-only", "prefix-and-tail", "trim-into-prefix"],
)
def test_quantization_preserves_restored_kv(site, restore, initial_lengths, trim, tail):
    for initial in initial_lengths:
        case = restore, initial, trim, tail
        _run_patched(f"CASE = {case!r}\n{CHILD}", site)
