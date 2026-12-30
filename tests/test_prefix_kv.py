import os
import sys

import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")

from mlx.utils import tree_flatten
from mlx_lm.generate import BatchGenerator
from mlx_lm.models.cache import ArraysCache, CacheList, KVCache, LRUPromptCache, make_prompt_cache
from mlx_lm.models.qwen3 import Model, ModelArgs

from omarchy_mlx.prefix_kv import TieredPromptCache


def _dense(value=0):
    cache = KVCache()
    keys = (mx.arange(96).reshape(1, 1, 3, 32) + value).astype(mx.bfloat16)
    cache.update_and_fetch(keys, -keys)
    return cache


def _store(tmp_path, *, size=5, hot=0, total=1 << 20):
    return TieredPromptCache(size, hot, tmp_path, max_bytes=total)


def test_cold_hybrid_restore_preserves_packed_state_and_isolation(tmp_path):
    store = _store(tmp_path)
    dense = _dense()
    packed = dense.to_quantized(group_size=32, bits=8)
    recurrent = ArraysCache(2)
    recurrent[1] = mx.array([[1.5, -2.5]], dtype=mx.bfloat16)
    # Lengths count pending prefill positions, not the stored prefix length.
    recurrent.prepare(lengths=[3])
    recurrent.advance(3)
    recurrent.finalize()
    store.insert_cache("model", [1, 2, 3], [CacheList(packed, recurrent)])

    (hybrid,), tail = store.fetch_nearest_cache("model", [1, 2, 3, 4])
    assert tail == [4] and hybrid[0].offset == 3 and hybrid[1][0] is None
    assert hybrid[1][1].dtype == mx.bfloat16
    # Serial decode reads the restored recurrent cache without a batch merge.
    assert hybrid[1].lengths is None and hybrid[1].left_padding is None
    assert hybrid[1].make_mask(1) is None
    hybrid[1].advance(1)
    assert hybrid[1].lengths is None
    hybrid[1].prepare(lengths=[2])
    hybrid[1].advance(1)
    assert hybrid[1].lengths.tolist() == [1]
    assert hybrid[1].make_mask(2).tolist() == [[True, False]]
    hybrid[1].finalize()
    for (path, original), (restored_path, restored) in zip(
        tree_flatten(packed.state), tree_flatten(hybrid[0].state), strict=True
    ):
        assert restored_path == path
        if isinstance(original, mx.array):
            assert mx.array_equal(original, restored).item()
        else:
            assert restored == original
    hybrid[1][1][0, 0] = 123
    (again,), _ = store.fetch_nearest_cache("model", [1, 2, 3, 4])
    assert again[1][1][0, 0].item() == 1.5
    for model, prompt in [("adapter", [1, 2, 3, 4]), ("model", [1, 2, 3])]:
        assert store.fetch_nearest_cache(model, prompt) == (None, prompt)


def test_frequent_prefix_stays_hot_and_total_trim_unlinks(tmp_path):
    dense = _dense()
    hot = sum(plane.nbytes for plane in dense.state if isinstance(plane, mx.array))
    store = _store(tmp_path, hot=hot, total=3 * hot)
    store.insert_cache("model", [1, 2, 3], [dense])
    for _ in range(3):
        restored, tail = store.fetch_nearest_cache("model", [1, 2, 9])
        assert restored[0].offset == 2 and tail == [9]
    for i in range(4, 7):
        store.insert_cache("model", [i, i, i], [_dense(i)])
    assert len(store) == 3 and store.nbytes == 3 * hot
    assert store.hot_bytes == hot
    # Two cold files; the frequent prefix should not require I/O or be trimmed.
    assert len(list(tmp_path.glob("*/*"))) == 2
    assert store.fetch_nearest_cache("model", [1, 2, 3, 9])[0] is not None
    store.trim_to(n_bytes=hot)
    assert store.nbytes == hot and not list(tmp_path.glob("*/*"))


def test_slot_cap_and_exact_byte_limit(tmp_path):
    layer = ArraysCache(1)
    store = _store(tmp_path, size=2, total=4)
    store.insert_cache("model", [0], [layer])
    assert len(store) == 0
    layer[0] = mx.array([7], dtype=mx.uint8)
    for token in (1, 2, 3):
        store.insert_cache("model", [token], [layer])
    assert len(store) == 2 and store.nbytes == 2
    assert store.stats_by_type() == {"assistant": {"n_sequences": 2, "n_bytes": 2}}
    assert store.fetch_nearest_cache("model", [1, 9]) == (None, [1, 9])
    for token in (2, 3):
        restored, tail = store.fetch_nearest_cache("model", [token, 9])
        assert restored is not None and restored[0][0].item() == 7 and tail == [9]

    single = _store(tmp_path, size=1, total=1)
    single.insert_cache("model", [1], [layer])
    assert len(single) == single.nbytes == 1


@pytest.mark.skipif(sys.platform != "linux", reason="Linux page cache advice")
def test_serving_spill_syncs_before_discard_and_discards_after_read(tmp_path, monkeypatch):
    events = []
    sync, advise = os.fdatasync, os.posix_fadvise

    def synced(fd):
        sync(fd)
        events.append("sync")

    def advised(fd, offset, length, advice):
        advise(fd, offset, length, advice)
        events.append((offset, length, advice))

    monkeypatch.setattr(os, "fdatasync", synced)
    monkeypatch.setattr(os, "posix_fadvise", advised)
    store = _store(tmp_path)
    store.insert_cache("model", [1, 2, 3], [_dense()])
    restored, tail = store.fetch_nearest_cache("model", [1, 2, 3, 4])
    assert restored[0].offset == 3 and tail == [4]
    discard = (0, 0, os.POSIX_FADV_DONTNEED)
    assert events == ["sync", discard, discard]


def test_failed_spill_is_a_cache_miss(tmp_path, monkeypatch):
    store = _store(tmp_path)

    def out_of_space(*_):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(store._store._codec, "dump", out_of_space)
    store.insert_cache("model", [1, 2, 3], [_dense()])
    assert store.fetch_nearest_cache("model", [1, 2, 3, 4]) == (None, [1, 2, 3, 4])
    assert len(store) == store.nbytes == 0 and not list(tmp_path.glob("*/*"))


def test_four_cold_resumed_rows_match_stock_warm_decode(tmp_path):
    mx.random.seed(3)
    model = Model(ModelArgs(
        model_type="qwen3", hidden_size=32, num_hidden_layers=2,
        intermediate_size=64, num_attention_heads=4, head_dim=8,
        rms_norm_eps=1e-6, vocab_size=128, num_key_value_heads=2,
        max_position_embeddings=256, rope_theta=10000, tie_word_embeddings=True,
    ))
    store, stock = _store(tmp_path), LRUPromptCache()
    prefixes = [[i, 2, 3, 4, 5, 6] for i in range(7, 11)]
    for prefix in prefixes:
        state = make_prompt_cache(model)
        mx.eval(model(mx.array([prefix]), cache=state))
        store.insert_cache("model", prefix, state)
        stock.insert_cache("model", prefix, state)

    def decode(cache):
        generator = BatchGenerator(
            model, completion_batch_size=4, prefill_batch_size=4, prefill_step_size=4
        )
        for prefix in prefixes:
            prompt = prefix + [11, 12]
            state, rest = cache.fetch_nearest_cache("model", prompt)
            assert rest == [11, 12]
            generator.insert([rest], max_tokens=[4], caches=[state], all_tokens=[prefix[:]])
        outputs = {}
        for _ in range(20):
            _, responses = generator.next()
            for response in responses:
                outputs.setdefault(response.uid, []).append(response.token)
            if sum(map(len, outputs.values())) == 16:
                break
        generator.close()
        assert len(outputs) == 4 and all(len(tokens) == 4 for tokens in outputs.values())
        return outputs

    assert decode(store) == decode(stock)
