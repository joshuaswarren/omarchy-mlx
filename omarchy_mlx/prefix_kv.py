"""Lossless MLX-LM prompt checkpoints with bounded hot and total residency."""

from collections import OrderedDict
from copy import copy
from dataclasses import dataclass

import mlx.core as mx
from mlx.utils import tree_flatten, tree_unflatten
from mlx_lm.models.cache import PromptTrie, can_trim_prompt_cache, trim_prompt_cache

from .kv_hot_cold import MLXBlockCodec, TieredKV


@dataclass
class _Checkpoint:
    size: int
    kind: str
    trimmable: bool
    layers: list

    def restore(self, arrays):
        return [
            cls.from_state(
                tree_unflatten(
                    [
                        (path, copy(arrays[name]) if name is not None else leaf)
                        for path, name, leaf in leaves
                    ]
                ),
                meta,
            )
            for cls, meta, leaves in self.layers
        ]


class TieredPromptCache:
    """ResponseGenerator's cache interface; the generation thread owns it.

    Cold checkpoints are exact SafeTensors bytes, not downshifted attention
    state. Each restore constructs independent, mutable MLX-LM cache objects.
    """

    def __init__(self, max_size, hot_bytes, cold_dir=None):
        self._max_size = max_size
        self._entries = OrderedDict()
        self._trie = PromptTrie()
        self._store = TieredKV(hot_bytes, MLXBlockCodec(), cold_dir=cold_dir)
        self._nbytes = 0
        self.hits = {"hot": 0, "cold": 0}

    def __len__(self):
        return len(self._entries)

    @property
    def nbytes(self):
        return self._nbytes

    def stats_by_type(self):
        result = {}
        for entry in self._entries.values():
            stats = result.setdefault(entry.kind, {"n_sequences": 0, "n_bytes": 0})
            stats["n_sequences"] += 1
            stats["n_bytes"] += entry.size
        return result

    def insert_cache(self, model, tokens, cache, *, cache_type="assistant"):
        prefix = tuple(tokens)
        key = (model, prefix)
        if self._max_size == 0 or not prefix:
            return
        # Equal model + tokens are immutable; don't rewrite a warm checkpoint.
        if key in self._entries:
            self._entries.move_to_end(key)
            return
        arrays = {}
        layers = []
        for i, layer in enumerate(cache):
            leaves = []
            for path, value in tree_flatten(layer.state):
                if isinstance(value, mx.array):
                    name = f"{i}.{path}"
                    arrays[name] = copy(value)
                    leaves.append((path, name, None))
                else:
                    leaves.append((path, None, value))
            layers.append((type(layer), layer.meta_state, leaves))
        size = sum(value.nbytes for value in arrays.values())
        if not size:
            return
        self.trim_to(n_sequences=self._max_size - 1)
        self._store.open_session(key, model)
        try:
            self._store.put(key, prefix, arrays)
        except Exception:
            self._store.close_session(key)
            raise
        entry = _Checkpoint(size, cache_type, can_trim_prompt_cache(cache), layers)
        self._trie.add(model, tokens, entry)
        self._entries[key] = entry
        self._nbytes += size

    def fetch_nearest_cache(self, model, tokens):
        # Even an exact prompt needs an uncached input for next-token logits.
        if len(tokens) < 2:
            return None, tokens
        result = self._trie.search(model, tokens[:-1])
        prefix = result.exact or result.shorter
        length = len(prefix) if prefix else 0
        if result.longer is not None and result.common_prefix > length:
            longer = self._trie.get(model, result.longer)
            if longer.trimmable:
                prefix = result.longer
                length = result.common_prefix
        if prefix is None:
            return None, tokens
        key = (model, tuple(prefix))
        entry = self._entries[key]
        tier = self._store.tier(key, key[1])
        cache = entry.restore(self._store.get(key, key[1]))
        self.hits[tier] += 1
        self._entries.move_to_end(key)
        if length < len(prefix):
            trim_prompt_cache(cache, len(prefix) - length)
        return cache, tokens[length:]

    def trim_to(self, *, n_sequences=None, n_bytes=None):
        while (
            n_sequences is not None
            and len(self) > max(0, n_sequences)
            or n_bytes is not None
            and self.nbytes > max(0, n_bytes)
        ):
            key, entry = next(iter(self._entries.items()))
            self._store.close_session(key)
            self._trie.pop(*key)
            del self._entries[key]
            self._nbytes -= entry.size
