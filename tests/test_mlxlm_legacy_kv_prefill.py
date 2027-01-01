"""MLX-LM 0.31.3 must pack a prefix at the same row across prefill sizes."""

import pytest

from tests.test_apply_mlxlm_series import _patched_mlx_lm, _run_patched
from tests.test_mlxlm_batch_kv_compress import _PROV_SNIPPET


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    return _patched_mlx_lm(tmp_path_factory.mktemp("kv-prefill"), "0.31.3")


@pytest.mark.parametrize("start", [0, 1, 13, 77])
def test_prefill_precision(site, start):
    pytest.importorskip("transformers")
    _run_patched(_PROV_SNIPPET + f"\nstart = {start}\n" + r"""
import sys, types
pkg = types.ModuleType("mlx_lm")
pkg.__path__ = [sys.argv[1]]
sys.modules["mlx_lm"] = pkg
import mlx.core as mx
import mlx.nn as nn
from mlx_lm.generate import generate_step, speculative_generate_step
from mlx_lm.models.cache import CacheList, KVCache, QuantizedKVCache

class Model(nn.Module):
    layers = [None]

    def __call__(self, tokens, cache):
        kv, indexer = cache[0].caches
        indexer._omarchy_indexer = True
        assert isinstance(indexer, KVCache)
        width = tokens.shape[1]
        seen.extend([isinstance(kv, QuantizedKVCache)] * width)
        plane = mx.ones((1, 1, width, 64))
        kv.update_and_fetch(plane, plane)
        indexer.update_and_fetch(plane, plane)
        return mx.zeros((1, width, 8))

for bits in (4, 8, None):
    for step in (1, 3, 16):
        for split in (0, 9):
            seen = []
            cache = [CacheList(KVCache(), KVCache())]
            opts = dict(prompt_cache=cache, prefill_step_size=step,
                        kv_bits=bits, kv_group_size=64, quantized_kv_start=start)
            if split:
                list(generate_step(mx.arange(split), Model(), max_tokens=0, **opts))
            list(generate_step(mx.arange(split, 21), Model(), max_tokens=1, **opts))
            expected = [bits is not None and i >= max(1, start) for i in range(21)]
            assert seen[:21] == expected, (bits, step, split, start, seen)

        # Draft and target must see the same format at every prefill row.
        seen = []
        opts["prompt_cache"] = [CacheList(KVCache(), KVCache()) for _ in range(2)]
        list(speculative_generate_step(mx.arange(21), Model(), Model(),
                                       max_tokens=1, num_draft_tokens=1, **opts))
        assert seen[:40] == expected[:20] * 2, (bits, step, start, seen)
""", site)


def test_enable_compression_on_a_dense_prefix(site):
    pytest.importorskip("transformers")
    _run_patched(_PROV_SNIPPET + r"""
import sys, types
pkg = types.ModuleType("mlx_lm")
pkg.__path__ = [sys.argv[1]]
sys.modules["mlx_lm"] = pkg
import mlx.core as mx
import mlx.nn as nn
from mlx_lm.generate import generate_step
from mlx_lm.models.cache import KVCache

class Model(nn.Module):
    def __call__(self, x, cache):
        rows = x.shape[1]
        seen.extend([getattr(cache[0], "bits", None) is not None] * rows)
        plane = mx.ones((1, 1, rows, 64))
        cache[0].update_and_fetch(plane, plane)
        return mx.zeros((1, rows, 8))

# Reuse a dense five-row prefix, then enable compression after the
# requested threshold. The first resumed input still uses the old cache.
from mlx_lm.generate import _omarchy_kv_prefill_rows
from mlx_lm.models.cache import RotatingKVCache
for cls in (KVCache, lambda: RotatingKVCache(max_size=8)):
    for bits in (4, 8):
        for step in (1, 16):
            for start in (0, 3, 5, 9):
                dense = max(6, start)
                seen = []
                layers = [cls()]
                list(generate_step(mx.arange(5), Model(), max_tokens=0, prompt_cache=layers))
                list(generate_step(mx.arange(5, 15), Model(), max_tokens=1, prompt_cache=layers,
                                   prefill_step_size=step, kv_bits=bits, kv_group_size=64,
                                   quantized_kv_start=start))
                assert seen[:15] == [False] * dense + [True] * (15-dense), (bits, step, start, seen)
                assert _omarchy_kv_prefill_rows(16, layers, bits, start) == 16
""", site)
