# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Request-local Q8 attention KV for the MLX-LM 0.32 Qwen4 server."""

import os
import sys

import mlx.core as mx
from mlx_lm.models.cache import BatchKVCache, CacheList, QuantizedKVCache

MAX_ROWS = 4
MAX_PROMPT = 32768
MAX_CONTEXT = MAX_PROMPT + 2048
# shortcut: one prompt lane at 64 tokens per dispatch, raise after a Vulkan fence ladder
PREFILL_STEP = 64


def enabled(model, args, default_kv_start):
    if (
        sys.platform != "linux"
        or os.environ.get("MLX_OMARCHY_QWEN4_BATCH_KV", "1") == "0"
        or type(model).__module__ != "mlx_lm.models.qwen4_exp.model"
        or args.kv_bits not in (None, 8)
        or args.kv_group_size != 64
        or args.quantized_kv_start not in (0, default_kv_start)
        or mx.default_device() != mx.gpu
    ):
        return False
    return "G17C" in mx.device_info().get("device_name", "")


def validate_context(prompt, decode):
    if prompt > MAX_PROMPT or prompt + decode > MAX_CONTEXT:
        raise ValueError(f"Qwen4 batch limit: {MAX_PROMPT} prompt tokens and "
                         f"{MAX_CONTEXT} total prompt and output tokens")


def make_q8_cache(caches):
    # QSA's indexer reads and updates its dense block summaries in place.
    for i, cache in enumerate(caches):
        if isinstance(cache, CacheList):
            _, indexer = cache.caches
            caches[i] = CacheList(_FreshQ8(), indexer)
    return caches


class _FreshQ8(QuantizedKVCache):
    @classmethod
    def merge(cls, caches):
        if any(c.offset for c in caches):
            raise ValueError("Qwen4 batch requires a fresh request cache")
        return _BatchQ8(*(BatchKVCache([0] * len(caches)) for _ in range(3)))


class _BatchQ8(CacheList):
    """Batch-only storage: each upstream cache holds one packed Q8 plane."""
    bits = 8
    group_size = 64

    @property
    def offset(self):
        return self[0].offset

    def make_mask(self, *args, **kwargs):
        return self[0].make_mask(*args, **kwargs)

    def update_and_fetch(self, keys, values):
        k = mx.quantize(keys, group_size=self.group_size, bits=self.bits)
        v = mx.quantize(values, group_size=self.group_size, bits=self.bits)
        return tuple(zip(*(c.update_and_fetch(a, b) for c, a, b in zip(self.caches, k, v))))

    def extract(self, idx):
        planes = [c.extract(idx) for c in self.caches]
        cache = QuantizedKVCache(self.group_size, self.bits)
        cache.keys = tuple(c.keys for c in planes)
        cache.values = tuple(c.values for c in planes)
        cache.offset = planes[0].offset
        return cache
