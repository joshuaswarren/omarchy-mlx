import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")

from mlx_lm.generate import BatchGenerator
from mlx_lm.models.cache import ArraysCache, KVCache
from mlx_lm.models.qwen3 import Model, ModelArgs

from omarchy_mlx.prefix_kv import TieredPromptCache


def _state():
    cache = KVCache()
    keys = mx.arange(12).reshape((1, 1, 3, 4)).astype(mx.bfloat16)
    cache.update_and_fetch(keys, -keys)
    return cache


@pytest.mark.parametrize("hot_bytes", [0, 4096])
def test_checkpoint_restore_isolated_and_exact(tmp_path, hot_bytes):
    cache = TieredPromptCache(2, hot_bytes, cold_dir=tmp_path)
    recurrent = ArraysCache(2)
    recurrent[1] = mx.array([[1.5, -2.5]], dtype=mx.bfloat16)
    cache.insert_cache("model", [1, 2, 3], [_state(), recurrent], cache_type="system")
    restored, tail = cache.fetch_nearest_cache("model", [1, 2, 3, 4])
    assert tail == [4]
    assert restored[1].state[0] is None
    assert restored[0].keys.dtype == restored[1][1].dtype == mx.bfloat16
    assert restored[0].keys[0, 0, 2, 0].item() == 8
    assert restored[0].values[0, 0, 2, 0].item() == -8
    restored[0].keys[0, 0, 2, 0] = 123
    restored[1][1][0, 0] = 123
    again, _ = cache.fetch_nearest_cache("model", [1, 2, 3, 4])
    assert again[0].keys[0, 0, 2, 0].item() == 8
    assert again[1][1][0, 0].item() == 1.5
    assert cache.hits["hot" if hot_bytes else "cold"] == 2
    assert cache.fetch_nearest_cache("adapter", [1, 2, 3, 4]) == (None, [1, 2, 3, 4])
    assert cache.fetch_nearest_cache("model", [1, 2, 4]) == (None, [1, 2, 4])
    cache.trim_to(n_bytes=0)
    assert len(cache) == cache.nbytes == 0
    assert not list(tmp_path.glob("*/*"))


def test_longest_prefix_backs_up_one_token_for_logits():
    cache = TieredPromptCache(3, 0)
    cache.insert_cache("model", [1, 2, 3], [_state()])
    for prompt in ([1, 2, 3], [1, 2, 11]):
        restored, tail = cache.fetch_nearest_cache("model", prompt)
        assert restored[0].offset == 2
        assert tail == prompt[-1:]


def test_continuous_batch_cold_prefix_matches_uncached_decode():
    mx.random.seed(3)
    model = Model(
        ModelArgs(
            model_type="qwen3",
            hidden_size=64,
            num_hidden_layers=2,
            intermediate_size=96,
            num_attention_heads=4,
            head_dim=16,
            rms_norm_eps=1e-6,
            vocab_size=128,
            num_key_value_heads=2,
            max_position_embeddings=256,
            rope_theta=10000,
            tie_word_embeddings=True,
        )
    )
    prefix = [1, 2, 3, 4, 5, 6]
    prompts = [prefix + [7, 8], prefix + [9, 10], prefix + [11]]
    seed_gen = BatchGenerator(
        model, completion_batch_size=2, prefill_batch_size=1, prefill_step_size=4
    )
    (seed_uid,) = seed_gen.insert_segments([[prefix, [12]]], max_tokens=[1])
    while True:
        prefill, _ = seed_gen.next()
        if any(p.end_of_segment and not p.end_of_prompt for p in prefill):
            break
    checkpoint, tokens = seed_gen.extract_cache([seed_uid])[seed_uid]
    assert tokens == prefix
    seed_gen.close()
    cache = TieredPromptCache(2, 0)
    cache.insert_cache("model", prefix, checkpoint)

    def run(tiered):
        gen = BatchGenerator(
            model, completion_batch_size=2, prefill_batch_size=1, prefill_step_size=4
        )
        outputs = {}

        def insert(prompt):
            state, rest = (
                cache.fetch_nearest_cache("model", prompt) if tiered else (None, prompt)
            )
            (uid,) = gen.insert(
                [rest],
                max_tokens=[6],
                caches=[state],
                all_tokens=[prompt[: len(prompt) - len(rest)]],
            )
            outputs[uid] = []

        insert(prompts[0])
        insert(prompts[1])
        overlap = False
        for _ in range(40):
            _, responses = gen.next()
            overlap |= len(responses) == 2
            for response in responses:
                outputs[response.uid].append(response.token)
            if len(outputs) == 2 and any(outputs.values()):
                insert(prompts[2])
            if len(outputs) == 3 and all(len(v) == 6 for v in outputs.values()):
                break
        gen.close()
        assert overlap
        assert [len(v) for v in outputs.values()] == [6, 6, 6]
        return list(outputs.values())

    assert run(True) == run(False)
