"""Lossless offload for inactive MLX-LM prompt checkpoints."""

import logging
from collections import OrderedDict
from copy import copy, deepcopy
from dataclasses import dataclass

import mlx.core as mx
from mlx.utils import tree_map
from mlx_lm.models.cache import CacheList, PromptTrie, can_trim_prompt_cache, trim_prompt_cache

from .kv_hot_cold import MLXBlockCodec, TieredKV


@dataclass(frozen=True)
class _Plane:
    name: str


@dataclass
class _Layer:
    cls: type
    state: object
    meta: object = None

    def restore(self, arrays):
        if issubclass(self.cls, CacheList):
            return self.cls(*tree_map(lambda layer: layer.restore(arrays), self.state))

        def restore_leaf(leaf):
            return copy(arrays[leaf.name]) if isinstance(leaf, _Plane) else deepcopy(leaf)

        # 0.31.3 separates metadata; 0.32 folds it into state for stock caches.
        # Like mlx-lm's from_state, let ArraysCache initialize its padding
        # and length fields before restoring the 0.31.3 tensor-only state.
        cache = self.cls.__new__(self.cls)
        cache.state = tree_map(restore_leaf, self.state)
        if self.meta is not None:
            cache.meta_state = deepcopy(self.meta)
        return cache


@dataclass
class _Checkpoint:
    size: int
    kind: str
    trimmable: bool
    layers: list[_Layer]

    def restore(self, arrays):
        return [layer.restore(arrays) for layer in self.layers]


def _snapshot(cache):
    arrays = {}

    def save_leaf(leaf):
        if isinstance(leaf, mx.array):
            name = str(len(arrays))
            arrays[name] = copy(leaf)
            return _Plane(name)
        return deepcopy(leaf)

    def save_layer(layer):
        if isinstance(layer, CacheList):
            return _Layer(type(layer), tree_map(save_layer, layer.caches))
        return _Layer(
            type(layer), tree_map(save_leaf, layer.state),
            deepcopy(getattr(layer, "meta_state", None)),
        )

    return arrays, [save_layer(layer) for layer in cache]


class TieredPromptCache:
    """ResponseGenerator's cache interface, owned by its generation thread."""

    def __init__(self, max_size, hot_bytes, cold_dir, *, max_bytes):
        self._max_size = max_size
        self._max_bytes = max_bytes
        self._entries = OrderedDict()
        self._trie = PromptTrie()
        self._store = TieredKV(hot_bytes, MLXBlockCodec(), cold_dir=cold_dir)
        self._nbytes = 0

    def __len__(self):
        return len(self._entries)

    @property
    def nbytes(self):
        return self._nbytes

    @property
    def hot_bytes(self):
        return self._store.hot_bytes

    def stats_by_type(self):
        result = {}
        for entry in self._entries.values():
            stats = result.setdefault(entry.kind, {"n_sequences": 0, "n_bytes": 0})
            stats["n_sequences"] += 1
            stats["n_bytes"] += entry.size
        return result

    def insert_cache(self, model, tokens, cache, *, cache_type="assistant"):
        if not tokens or self._max_size <= 0:
            return
        prefix = tuple(tokens)
        key = (model, prefix)
        if key in self._entries:
            self._entries.move_to_end(key)
            return
        arrays, layers = _snapshot(cache)
        size = sum(value.nbytes for value in arrays.values())
        if not 0 < size <= self._max_bytes:
            return
        self.trim_to(n_sequences=self._max_size - 1, n_bytes=self._max_bytes - size)
        self._store.open_session(key, model)
        try:
            self._store.put(key, prefix, arrays)
        except OSError as exc:
            self._store.close_session(key)
            logging.warning("Could not spill prompt KV: %s", exc.strerror)
            return
        entry = _Checkpoint(size, cache_type, can_trim_prompt_cache(cache), layers)
        self._trie.add(model, prefix, entry)
        self._entries[key] = entry
        self._nbytes += size

    def _match(self, model, tokens):
        # Reserve one input token for next-token logits, even on an exact hit.
        result = self._trie.search(model, tokens[:-1])
        prefix = result.exact or result.shorter
        length = len(prefix) if prefix else 0
        if result.longer is not None and result.common_prefix > length:
            if self._trie.get(model, result.longer).trimmable:
                return result.longer, result.common_prefix
        return prefix, length

    def fetch_nearest_cache(self, model, tokens):
        prefix, length = self._match(model, tokens)
        if prefix is None:
            return None, tokens
        key = (model, tuple(prefix))
        try:
            arrays = self._store.get(key, key[1])
        except OSError as exc:
            logging.warning("Could not restore prompt KV: %s", exc.strerror)
            return None, tokens
        cache = self._entries[key].restore(arrays)
        self._entries.move_to_end(key)
        if length < len(prefix):
            trim_prompt_cache(cache, len(prefix) - length)
        return cache, tokens[length:]

    def trim_to(self, *, n_sequences=None, n_bytes=None):
        slots = self._max_size if n_sequences is None else max(0, n_sequences)
        limit = self._max_bytes if n_bytes is None else max(0, n_bytes)
        while len(self) > slots or self.nbytes > limit:
            cold = (key for key in self._entries if self._store.tier(key, key[1]) == "cold")
            key = next(cold, next(iter(self._entries)))
            self._store.close_session(key)
            self._trie.pop(*key)
            self._nbytes -= self._entries.pop(key).size
