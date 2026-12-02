"""Expert streaming for Ergo layers that do not fit in memory.

stream_experts() drops the resident routed experts of chosen MoE layers. Each forward step then reads only the experts
the router picked, straight from the release shards (one pread per tensor slice at its safetensors offset), and keeps
them in a byte-bounded LRU cache in device memory. The step runs the same SwitchMLP and gather_qmm as a resident layer,
on a stack of just the picked experts with the routing indices remapped, so its output equals the resident output.

A step through a streamed layer synchronizes once, to read the router's picks. A token uses 8 of 256 experts, about
0.27 GiB of a 9.04 GiB MXFP4 layer; what the cache already holds is not read again.
"""

import json
import os
from collections import OrderedDict
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

_PROJ = {"fc1": "up_proj", "fc2": "down_proj"}
_ONE_BYTE = {"U8", "F8_E4M3", "F8_E5M2"}


class ExpertStore:
    """Packed expert slices read on demand from the native (Amazon-FMR/Ergo, Ergo-mxfp8) shard files, LRU-cached."""

    def __init__(self, path, cache_bytes):
        self.path = Path(path)
        self.weight_map = json.loads((self.path / "model.safetensors.index.json").read_text())["weight_map"]
        self.cache_bytes = int(cache_bytes)
        self.cache = OrderedDict()
        self.held = 0
        self.hits = self.misses = self.read_bytes = 0
        self._files = {}

    def _tensor(self, name):
        """(fd, absolute byte offset, shape) of a one-byte-per-element tensor in its shard."""
        shard = self.weight_map[name]
        if shard not in self._files:
            fd = os.open(self.path / shard, os.O_RDONLY)
            n = int.from_bytes(os.pread(fd, 8, 0), "little")
            self._files[shard] = (fd, 8 + n, json.loads(os.pread(fd, n, 8)))
        fd, base, header = self._files[shard]
        info = header[name]
        if info["dtype"] not in _ONE_BYTE:
            raise ValueError(f"Ergo streaming reads packed experts only; {name} is {info['dtype']}")
        return fd, base + info["data_offsets"][0], info["shape"]

    def _slice(self, name, expert, words):
        fd, offset, shape = self._tensor(name)
        size = int(np.prod(shape[1:]))
        raw = os.pread(fd, size, offset + expert * size)
        if len(raw) != size:
            raise OSError(f"short read of {name} expert {expert}: {len(raw)} of {size} bytes")
        self.read_bytes += size
        array = np.frombuffer(raw, np.uint8).reshape(shape[1], -1)
        return mx.array(array.view(np.uint32) if words else array)

    def get(self, layer, fc, expert):
        """(weight as uint32 words, E8M0 scales) of one expert's fc1 or fc2, in the QuantizedSwitchLinear layout."""
        key = (layer, fc, expert)
        hit = self.cache.get(key)
        if hit is not None:
            self.hits += 1
            self.cache.move_to_end(key)
            return hit
        self.misses += 1
        stem = f"layers.{layer}.feed_forward.{_PROJ[fc]}"
        pair = (self._slice(stem, expert, True), self._slice(stem + "_scale", expert, False))
        size = pair[0].nbytes + pair[1].nbytes
        while self.cache and self.held + size > self.cache_bytes:
            _, old = self.cache.popitem(last=False)
            self.held -= old[0].nbytes + old[1].nbytes
        if size <= self.cache_bytes:
            self.cache[key] = pair
            self.held += size
        return pair


class StreamedSwitchMLP(nn.Module):
    """A layer's SwitchMLP whose expert tensors hold only the experts of the current step."""

    def __init__(self, switch, store, layer):
        super().__init__()
        self.switch = switch
        self._store, self._layer = store, layer
        self._empty()

    def _empty(self):
        for fc in _PROJ:
            linear = getattr(self.switch, fc)
            linear.weight = mx.zeros((0, *linear.weight.shape[1:]), linear.weight.dtype)
            linear.scales = mx.zeros((0, *linear.scales.shape[1:]), linear.scales.dtype)

    def __call__(self, x, indices):
        picked, local = np.unique(np.array(indices), return_inverse=True)
        for fc in _PROJ:
            parts = [self._store.get(self._layer, fc, int(e)) for e in picked]
            linear = getattr(self.switch, fc)
            linear.weight = mx.stack([p[0] for p in parts])
            linear.scales = mx.stack([p[1] for p in parts])
        # unique() sorts, so the remapped indices keep the order SwitchMLP's sort relies on
        out = self.switch(x, mx.array(local.reshape(indices.shape), dtype=indices.dtype))
        self._empty()
        return out


def stream_experts(model, path, layers, cache_bytes):
    """Stream the routed experts of `layers` (layer numbers this rank holds) from the shards under `path`.
    Call after the pipeline split and before evaluating the parameters, so the dropped experts are never read.
    Returns the shared ExpertStore (hits, misses and read_bytes count its traffic)."""
    from mlx_lm.models.switch_layers import QuantizedSwitchLinear

    store = ExpertStore(path, cache_bytes)
    for i, layer in enumerate(model.model.layers):
        if layer is None or i not in layers:
            continue
        switch = getattr(layer.mlp, "switch_mlp", None)
        if switch is None:
            continue  # the dense leading layer has no experts
        if not isinstance(switch.fc1, QuantizedSwitchLinear):
            raise ValueError(f"layer {i}: only packed MXFP4/MXFP8 experts stream")
        layer.mlp.switch_mlp = StreamedSwitchMLP(switch, store, i)
    return store
