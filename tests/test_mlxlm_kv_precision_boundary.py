"""A compressed prefix must not change the precision used for earlier rows."""
from importlib.metadata import PackageNotFoundError, version
from types import SimpleNamespace as NS

import pytest

from tests.test_apply_mlxlm_series import _apply, _pristine_venv, _run_patched
from tests.test_mlxlm_batch_kv_compress import _PROV_SNIPPET
from tests.test_mlxlm_generation_failure import extract


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    root = _pristine_venv(tmp_path_factory.mktemp("precision"), "0.32.0")
    result = _apply(root)
    assert result.returncode == 0, result.stderr[-800:]
    return root / "lib/python3.11/site-packages/mlx_lm"


class Layer:
    def __init__(self, offset):
        self.offset = offset


class Packed(Layer):
    pass


class Group:
    def __init__(self, *layers):
        self.caches = layers


@pytest.mark.parametrize("suffix,packed,expected", [
    (0, True, 0),   # Exact replay needs dense KV for the last input.
    (4, True, 0),   # A longer match was already shortened by the trie.
    (0, False, 12),
    (4, False, 9),
])
def test_precision_of_replayed_prefix(site, suffix, packed, expected):
    def trim(cache, n):
        cache[0].offset -= n
        return n

    types = NS(CacheList=Group, QuantizedKVCache=Packed, RotatingQuantizedKVCache=Packed,
               BatchQuantizedKVCache=Packed, trim_prompt_cache=trim)
    generator = extract(site / "server.py", "ResponseGenerator", {"_fetch_prompt_cache"},
                        {"cache_utils": types})()
    generator.cli_args = NS(quantized_kv_start=13)
    prompt = list(range(13))
    layer = (Packed if packed else Layer)(13 - suffix)
    cache = [layer] if not suffix else [Group(Layer(9), (layer,))]
    rest = prompt[13 - suffix:]
    generator.prompt_cache = NS(fetch_nearest_cache=lambda *_: (cache, rest))
    reused, remaining = generator._fetch_prompt_cache("m", prompt)
    assert remaining == prompt[expected:]
    assert bool(reused) == bool(expected)
    if packed:
        assert layer.offset == 13 - suffix
        # At the boundary the next input does use quantized KV.
        generator.cli_args.quantized_kv_start = 13 - max(suffix, 1)
        reused, remaining = generator._fetch_prompt_cache("m", prompt)
        assert reused and remaining == (rest or prompt[-1:])


def _run_cpu(code, site):
    try:
        version("mlx-cpu")
    except PackageNotFoundError:
        pytest.skip("requires the upstream MLX CPU wheel")
    pytest.importorskip("mlx.core")
    pytest.importorskip("transformers")
    _run_patched(_PROV_SNIPPET + code, site)


def test_prefill_converts_at_the_configured_row(site):
    _run_cpu(r"""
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

for bits in (4, 8):
    for step in (1, 3, 16):
        for start, dense in ((13, 13), (1, 1), (0, 1)):
            seen = []
            list(generate_step(mx.arange(17), Model(), max_tokens=1, prompt_cache=[KVCache()],
                               prefill_step_size=step, kv_bits=bits, kv_group_size=64,
                               quantized_kv_start=start))
            assert seen[:17] == [False] * dense + [True] * (17 - dense), (bits, step, start, seen)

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


def test_deferred_quantization_in_mixed_batches(site):
    _run_cpu(r"""
import sys, types
pkg = types.ModuleType("mlx_lm")
pkg.__path__ = [sys.argv[1]]
sys.modules["mlx_lm"] = pkg
import mlx.core as mx
from mlx_lm.generate import BatchGenerator
from mlx_lm.models.cache import BatchQuantizedKVCache, KVCache, QuantizedKVCache

class Model:
    def make_cache(self):
        return [KVCache()]

    def __call__(self, tokens, cache):
        b, n = tokens.shape
        layer = cache[0]
        packed = isinstance(layer, BatchQuantizedKVCache)
        calls.append((b, packed))
        plane = mx.broadcast_to(tokens[:, None, :, None].astype(mx.float32), (b, 1, n, 64))
        layer.update_and_fetch(plane, plane)
        # Expose the precision used for this prediction as a greedy token.
        return mx.broadcast_to(mx.array([0., 1., 2. if packed else 0.]), (b, n, 3))

def run(lengths, caches=None, start=13):
    calls.clear()
    gen = BatchGenerator(Model(), max_tokens=8, prefill_batch_size=2,
                         completion_batch_size=2, prefill_step_size=step,
                         kv_bits=bits, kv_group_size=64, quantized_kv_start=start)
    ids = gen.insert([[3] * n for n in lengths], caches=caches)
    output = {u: [] for u in ids}
    done = {}
    try:
        for _ in range(64):
            pr, gr = gen.next()
            if not pr and not gr:
                break
            for r in gr:
                output[r.uid].append(r.token)
                if r.finish_reason:
                    done[r.uid] = r.prompt_cache
        assert len(done) == len(ids)
        assert all(isinstance(done[u][0], QuantizedKVCache) for u in ids)
        return [output[u] for u in ids], [done[u] for u in ids]
    finally:
        gen.close()

calls = []
for bits in (4, 8):
    for step in (3, 16):
        # The short row sees five dense predictions, even if padding or a
        # packed decode peer takes the physical batch length past 13 first.
        out, caches = run([9, 16])
        assert out == [[1] * 5 + [2] * 3, [2] * 8], (bits, step, out)
        assert (2, False) in calls and (2, True) in calls
        # A restored packed prefix must not promote a fresh prompt at merge.
        out, _ = run([2, 9], caches=[caches[1], None])
        assert out == [[2] * 8, [1] * 5 + [2] * 3], (bits, step, out)
        # With immediate packing the first input still creates the KV
        # planes. A packed peer must not change that first prediction.
        out, caches = run([1, 9], start=0)
        assert out == [[1] + [2] * 7, [2] * 8], (bits, step, out)
        out, _ = run([2, 1], caches=[caches[1], None], start=0)
        assert out == [[2] * 8, [1] + [2] * 7], (bits, step, out)

# Cancel in the middle of two dense rows and a packed peer. Check lookup
# across the group boundary and make sure accounting retires every row.
gen = BatchGenerator(Model(), max_tokens=10, prefill_batch_size=3,
                     completion_batch_size=3, prefill_step_size=16,
                     kv_bits=4, quantized_kv_start=13)
a, b, c = gen.insert([[3] * 8, [4] * 8, [5] * 17])
try:
    for _ in range(8):
        gen.next()
        if len(gen._generation_batch) == 3:
            break
    assert len(gen._generation_batch) == 3
    saved = gen.remove([b], return_prompt_caches=True)
    assert saved[b][1][:8] == [4] * 8
    assert not gen.extract_cache([b])
    snapshot = gen.extract_cache([a, c])
    assert snapshot[a][1][:8] == [3] * 8 and snapshot[c][1] == [5] * 17
    assert isinstance(snapshot[a][0][0], KVCache)
    assert isinstance(snapshot[c][0][0], QuantizedKVCache)
    assert gen.prompt_cache_nbytes > 0
    done = set()
    for _ in range(12):
        _, responses = gen.next()
        for r in responses:
            assert r.uid in (a, c)
            if r.finish_reason:
                assert r.prompt_cache[0].offset == len(r.all_tokens)
                done.add(r.uid)
    assert done == {a, c} and gen.prompt_cache_nbytes == 0
finally:
    gen.close()

# Preserve ordinary padded decode when neither row can reach conversion.
calls.clear()
gen = BatchGenerator(Model(), max_tokens=4, prefill_step_size=16,
                     kv_bits=8, quantized_kv_start=5000)
try:
    gen.insert([[3] * 5, [4] * 9])
    for _ in range(10):
        gen.next()
    assert calls.count((2, False)) >= 3 and not any(packed for _, packed in calls)
finally:
    gen.close()
""", site)
