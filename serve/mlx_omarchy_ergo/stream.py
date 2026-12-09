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
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

_PROJ = {"fc1": "up_proj", "fc2": "down_proj"}
_ONE_BYTE = {"U8", "F8_E4M3", "F8_E5M2"}
READERS = 4
READ_BATCH = 16  # bound in-flight pread results per step (~16 x 5.7 MiB numpy)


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
        self._pool = None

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
        """One expert's bytes of a tensor as numpy (thread-safe: pread on a shared fd, headers read beforehand)."""
        fd, offset, shape = self._tensor(name)
        size = int(np.prod(shape[1:]))
        raw = os.pread(fd, size, offset + expert * size)
        if len(raw) != size:
            raise OSError(f"short read of {name} expert {expert}: {len(raw)} of {size} bytes")
        array = np.frombuffer(raw, np.uint8).reshape(shape[1], -1)
        return array.view(np.uint32) if words else array

    def _read(self, layer, fc, expert):
        stem = f"layers.{layer}.feed_forward.{_PROJ[fc]}"
        return self._slice(stem, expert, True), self._slice(stem + "_scale", expert, False)

    def get(self, layer, fc, expert):
        """(weight as uint32 words, E8M0 scales) of one expert's fc1 or fc2, in the QuantizedSwitchLinear layout."""
        return self.get_many(layer, [(fc, expert)])[0]

    def get_many(self, layer, wanted):
        """get() for every (fc, expert) of one step; the misses are read with READERS parallel preads (wDE measured
        +18 % read rate on the Spark USB SSD and +34 % on the 13-inch NVMe with 4, omarchy-cluster#178)."""
        # Take this step's hits first: a miss inserted below may evict them from the cache.
        pairs = {}
        for k in dict.fromkeys(wanted):
            hit = self.cache.get((layer, *k))
            if hit is not None:
                self.cache.move_to_end((layer, *k))
                pairs[k] = hit
        missing = [k for k in dict.fromkeys(wanted) if k not in pairs]
        for fc in {fc for fc, _ in missing}:  # open shards and parse headers before the threads share them
            stem = f"layers.{layer}.feed_forward.{_PROJ[fc]}"
            self._tensor(stem), self._tensor(stem + "_scale")
        if len(missing) > 1 and self._pool is None:
            self._pool = ThreadPoolExecutor(READERS)
        for i in range(0, len(missing), READ_BATCH):  # bound the numpy bytes in flight
            chunk = missing[i : i + READ_BATCH]
            if len(chunk) > 1:
                raw = dict(zip(chunk, self._pool.map(lambda k: self._read(layer, *k), chunk)))
            else:
                raw = {chunk[0]: self._read(layer, *chunk[0])}
            for k in chunk:
                pair = tuple(mx.array(a) for a in raw[k])
                size = pair[0].nbytes + pair[1].nbytes
                self.read_bytes += size
                if size <= self.cache_bytes:
                    while self.cache and self.held + size > self.cache_bytes:
                        _, old = self.cache.popitem(last=False)
                        self.held -= old[0].nbytes + old[1].nbytes
                    self.cache[(layer, *k)] = pair
                    self.held += size
                pairs[k] = pair
        self.misses += len(missing)
        self.hits += len(dict.fromkeys(wanted)) - len(missing)
        return [pairs[k] for k in wanted]

    def close(self):
        """Shut the reader pool and drop the shard descriptors."""
        if self._pool is not None:
            self._pool.shutdown()
            self._pool = None
        for fd in {f[0] for f in self._files.values()}:
            os.close(fd)
        self._files.clear()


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
        pairs = self._store.get_many(self._layer, [(fc, int(e)) for fc in _PROJ for e in picked])
        for i, fc in enumerate(_PROJ):
            parts = pairs[i * len(picked) : (i + 1) * len(picked)]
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
