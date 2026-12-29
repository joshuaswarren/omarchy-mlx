from dataclasses import dataclass
from random import Random

import pytest

if pytest.importorskip("mlx_lm").__version__ != "0.31.3":
    pytest.skip("mlx-lm 0.31.3 pin required", allow_module_level=True)
from mlx_lm.models import cache

from omarchy_mlx.prompt_cache import FastPromptCache


@dataclass
class Layer:
    name: str
    offset: int
    trimmable: bool = True
    nbytes = 1

    def is_trimmable(self):
        return self.trimmable

    def trim(self, count):
        self.offset -= count
        return count


def test_fetch_matches_pinned_cache():
    a, b = cache.LRUPromptCache(), FastPromptCache()
    for label, tokens, trimmable in [
        ("empty", [], False),
        ("short", [1], False),
        ("later", [1, 2, 3, 4], True),
        ("tie", [1, 2, 8, 9], False),
        ("deep", [5, 6, 7, 8], True),
        ("prefix", [5, 6], False),
        ("deep", [5, 6, 9, 8], False),
        ("empty", [], False),
    ]:
        for c in (a, b):
            c.insert_cache("model", tokens, [Layer(label, len(tokens), trimmable)])
    for model, tokens in [("other", [1, 2])] + [
        ("model", tokens) for tokens in (
            [], [0], [1], [1, 2], [1, 2, 3], [1, 2, 3, 4], [1, 2, 0],
            [5, 6, 7, 0], [5, 6, 0], [5, 6, 7, 8, 0],
        )
    ]:
        assert b.fetch_nearest_cache(model, tokens) == a.fetch_nearest_cache(model, tokens)
    fetched, _ = b.fetch_nearest_cache("model", [1, 2, 3, 4])
    fetched[0].trim(1)
    assert b.fetch_nearest_cache("model", [1, 2, 3, 4])[0][0].offset == 4


def test_lookup_parity_after_eviction_and_overwrite():
    a, b = cache.LRUPromptCache(max_size=5), FastPromptCache(max_size=5)
    rng = Random(0)
    for i in range(70):
        model = i % 2
        tokens = [rng.randrange(3) for _ in range(rng.randint(1, 8))]
        for c in (a, b):
            c.insert_cache(model, tokens, [Layer(str(i), len(tokens), i % 2 == 0)])
            if i % 5 == 0:
                c.trim_to(n_bytes=3)
        assert a.stats_by_type() == b.stats_by_type()
        for prompt in (tokens, tokens[:-1], tokens + [2], [1, 2]):
            assert b.fetch_nearest_cache(model, prompt) == a.fetch_nearest_cache(model, prompt)
