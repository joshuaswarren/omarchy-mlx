"""Stream a MoE model's routed experts from disk, reading the next layer's while the current layer computes.

`stream_moe()` replaces the expert tensors of every quantized SwitchGLU layer with a pool of `slots` rows. A step reads
only the experts the router picked and that the pool does not hold, straight from the checkpoint into the pool's
GPU-visible memory, and runs the layer's own SwitchGLU with the routes renumbered to pool rows.

Next-layer prefetch: the routes of layer L+1 are not known until layer L is done, so they are predicted by applying
layer L+1's router to layer L's MoE input. The prediction is evaluated together with layer L's own routes, so it adds
no synchronization, and the predicted experts are read while layer L's experts load and compute. A prediction only ever
fills a pool row. Layer L+1 still computes with exactly the experts its own router picks, so the output does not depend
on it. A wrong prediction costs disk bandwidth, which is why `min_share` drops the unlikely ones.
"""

from __future__ import annotations

import fcntl
import os
import sys
import threading
import time
from collections import OrderedDict
from collections.abc import Iterable, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, fields
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx import nn

from .lumi_expert_cache import _load_weight_map, _read_safetensors_header

PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
KINDS = ("weight", "scales", "biases")
# (type the pool row is allocated as, type the layer computes with). bfloat16 has no buffer-protocol format.
_DTYPES = {
    "U32": (mx.uint32, mx.uint32),
    "BF16": (mx.uint16, mx.bfloat16),
    "F16": (mx.float16, mx.float16),
    "F32": (mx.float32, mx.float32),
}
PREFETCH_ROWS = 4  # predict for decode steps; a prompt chunk routes to most of a layer anyway


@dataclass(frozen=True)
class ExpertTensor:
    """One stacked expert tensor of one layer: expert `e` is `stride` bytes at `offset + e * stride`."""

    projection: str
    kind: str
    path: str
    offset: int
    stride: int
    dtype: str
    shape: tuple[int, ...]


@dataclass
class StreamStats:
    hits: int = 0  # already in the pool, not brought in by a prefetch since its last use
    prefetch_hits: int = 0  # brought in by the prefetch and complete when asked for
    prefetch_late: int = 0  # the prefetch was still reading it when asked for
    misses: int = 0  # read on demand
    prefetch_reads: int = 0  # experts the prefetch started to read
    prefetch_wasted: int = 0  # of those, not picked by the next step of their layer
    read_bytes: int = 0
    wait_seconds: float = 0.0  # time the decode loop was blocked on reads


def discover_layer(weight_map, headers, root: Path, layer: int) -> tuple[ExpertTensor, ...]:
    """The stacked expert tensors of one decoder layer. An MTP head numbers its own layers from 0, so it is skipped."""
    out = []
    for projection in PROJECTIONS:
        for kind in KINDS:
            tail = f"layers.{layer}.mlp.switch_mlp.{projection}.{kind}"
            names = [
                n for n in weight_map
                if (n == tail or n.endswith("." + tail)) and "mtp" not in n[: -len(tail)].split(".")
            ]
            if not names and kind == "biases":
                continue  # symmetric modes have none
            if len(names) != 1:
                raise ValueError(f"expected one checkpoint tensor for {tail}, found {names}")
            shard = weight_map[names[0]]
            if shard not in headers:
                headers[shard] = _read_safetensors_header(root / shard)
            base, header = headers[shard]
            info = header[names[0]]
            if info["dtype"] not in _DTYPES:
                raise ValueError(f"{names[0]}: cannot stream dtype {info['dtype']}")
            start, end = info["data_offsets"]
            shape = tuple(info["shape"])
            out.append(ExpertTensor(projection, kind, str(root / shard), base + start,
                                    (end - start) // shape[0], info["dtype"], shape))
    if len({t.shape[0] for t in out}) != 1:
        raise ValueError(f"layer {layer}: expert tensors disagree on the expert count")
    return tuple(out)


class _LayerPool:
    """`slots` experts of one layer in fixed rows of GPU-visible memory."""

    def __init__(self, tensors: Sequence[ExpertTensor], slots: int):
        self.tensors = tensors
        self.experts = tensors[0].shape[0]
        self.slots = slots
        self.arrays = {}
        self.rows = []  # (tensor, writable bytes of all rows)
        for t in tensors:
            store, compute = _DTYPES[t.dtype]
            raw = mx.zeros((slots, *t.shape[1:]), store)
            array = raw if store == compute else raw.view(compute)
            mx.eval(raw, array)
            view = memoryview(raw).cast("B")
            self.arrays[t.projection, t.kind] = array
            self.rows.append((t, view))
        self.slot_of: OrderedDict[int, int] = OrderedDict()  # expert -> row, least recently used first
        self.free = list(range(slots - 1, -1, -1))
        self.reading: dict[int, Future] = {}
        self.prefetched: set[int] = set()  # brought in by a prefetch, not used yet

    def check_shared(self):
        """Refuse a backend where the array's host buffer is not the memory the GPU reads."""
        (t, view), array = self.rows[0], self.arrays[self.rows[0][0].projection, self.rows[0][0].kind]
        view[: t.stride] = b"\x01" * t.stride
        seen = mx.any(array[0] != 0).item()
        view[: t.stride] = bytes(t.stride)
        if not seen or mx.any(array[0] != 0).item():
            raise RuntimeError("expert streaming needs unified memory: host writes do not reach this device's arrays")


class ExpertStream:
    """The pools of all streamed layers, their readers, and the next-layer prefetch."""

    def __init__(self, layers: dict[int, Sequence[ExpertTensor]], slots: int, *, readers: int = 8,
                 prefetch_readers: int = 8, direct: bool = False):
        self.stats = StreamStats()
        self._lock = threading.Lock()
        self._fds: dict[str, int] = {}
        for path in {t.path for tensors in layers.values() for t in tensors}:
            fd = self._fds[path] = os.open(path, os.O_RDONLY)
            if direct:
                if sys.platform != "darwin":
                    raise ValueError("direct reads are only supported on macOS")
                fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)
        self.pools = {i: _LayerPool(tensors, min(slots, tensors[0].shape[0])) for i, tensors in layers.items()}
        next(iter(self.pools.values())).check_shared()
        # Separate workers, so a demand read never queues behind a guess.
        self._demand = ThreadPoolExecutor(readers, thread_name_prefix="expert-read")
        self._ahead = ThreadPoolExecutor(prefetch_readers, thread_name_prefix="expert-prefetch")
        # Outputs that may still have to read pool rows. No row is rewritten before these are evaluated.
        self._pending: list[mx.array] = []

    def sync(self, *arrays: mx.array):
        """Evaluate `arrays` and every earlier layer output, after which all pool rows may be rewritten."""
        mx.eval(*arrays, *self._pending)
        self._pending.clear()

    def track(self, out: mx.array):
        self._pending.append(out)
        mx.async_eval(out)  # start the layer now; the next layer's reads overlap it

    def _read(self, pool: _LayerPool, expert: int, slot: int) -> int:
        total = 0
        for t, view in pool.rows:
            at, end = slot * t.stride, (slot + 1) * t.stride
            offset = t.offset + expert * t.stride
            while at < end:
                n = os.preadv(self._fds[t.path], [view[at:end]], offset)
                if n <= 0:
                    raise OSError(f"short read of expert {expert} ({t.projection}.{t.kind}) in {t.path}")
                at, offset = at + n, offset + n
            total += t.stride
        with self._lock:
            self.stats.read_bytes += total
        return total

    @staticmethod
    def _take_slot(pool: _LayerPool, keep: set[int]) -> int | None:
        if pool.free:
            return pool.free.pop()
        for expert in pool.slot_of:
            if expert not in keep and expert not in pool.reading:
                pool.prefetched.discard(expert)
                return pool.slot_of.pop(expert)
        return None

    def _start(self, executor, pool: _LayerPool, expert: int, slot: int):
        pool.slot_of[expert] = slot
        pool.reading[expert] = executor.submit(self._read, pool, expert, slot)

    def _drop(self, pool: _LayerPool, expert: int):
        pool.reading.pop(expert, None)
        pool.prefetched.discard(expert)
        slot = pool.slot_of.pop(expert, None)
        if slot is not None:
            pool.free.append(slot)

    def _settle(self, pool: _LayerPool, needed: set[int]):
        """Close the last prefetch of a layer whose routes are now known."""
        for expert in list(pool.reading):
            future = pool.reading[expert]
            if future.cancel():  # not started: give the row back, a needed one is read on demand
                self._drop(pool, expert)
                self.stats.prefetch_reads -= 1
            elif future.done():
                if future.exception() is not None:
                    self._drop(pool, expert)  # a needed one is retried on demand, which reports the error
                else:
                    del pool.reading[expert]
        for expert in list(pool.prefetched):
            if expert not in needed:
                self.stats.prefetch_wasted += 1
                pool.prefetched.discard(expert)
                pool.slot_of.move_to_end(expert, last=False)  # the first to be evicted

    def begin(self, layer: int, experts: Iterable[int]) -> list[int]:
        """Start demand reads and return the experts whose speculative reads are still in flight."""
        pool = self.pools[layer]
        needed = set(experts)
        if len(needed) > pool.slots:
            raise ValueError(f"layer {layer}: {len(needed)} experts in one step exceed {pool.slots} pool rows")
        late = []
        self._settle(pool, needed)
        for expert in needed:
            if expert not in pool.slot_of:
                continue
            pool.slot_of.move_to_end(expert)
            if expert in pool.reading:
                late.append(expert)
                self.stats.prefetch_late += 1
            elif expert in pool.prefetched:
                self.stats.prefetch_hits += 1
            else:
                self.stats.hits += 1
            pool.prefetched.discard(expert)
        for expert in sorted(needed - pool.slot_of.keys()):
            slot = self._take_slot(pool, needed)
            if slot is None:
                # Only wrong predictions can yield a row. Settling the whole pool again
                # would cancel queued demand reads that we just submitted.
                stale = {f: e for e, f in pool.reading.items() if e not in needed}
                start = time.perf_counter()
                done, _ = wait(stale, return_when=FIRST_COMPLETED)
                self.stats.wait_seconds += time.perf_counter() - start
                self._drop(pool, stale[next(iter(done))])
                slot = pool.free.pop()
            self._start(self._demand, pool, expert, slot)
            self.stats.misses += 1
        return late

    def finish(self, layer: int, experts: Sequence[int], late: Sequence[int]) -> dict[int, int]:
        """Wait for the requested rows, retrying a failed speculation once as a demand read."""
        pool = self.pools[layer]
        start = time.perf_counter()
        for expert in late:
            if pool.reading[expert].exception() is not None:
                self._start(self._demand, pool, expert, pool.slot_of[expert])
                self.stats.misses += 1
        waits = (pool.reading[e] for e in experts if e in pool.reading)
        errors = [e for e in (f.exception() for f in waits) if e is not None]
        self.stats.wait_seconds += time.perf_counter() - start
        for expert in list(pool.reading):
            if pool.reading[expert].done():
                if pool.reading[expert].exception() is not None:
                    self._drop(pool, expert)
                else:
                    del pool.reading[expert]
        if errors:
            raise errors[0]
        return {e: pool.slot_of[e] for e in experts}

    def prefetch(self, layer: int, experts: Sequence[int]):
        """Start reading `experts` (most likely first) into rows of `layer`, which is not computing now."""
        pool = self.pools[layer]
        keep = set(experts)
        for expert in experts:
            if expert in pool.slot_of:
                pool.slot_of.move_to_end(expert)
                continue
            slot = self._take_slot(pool, keep)
            if slot is None:
                return
            self._start(self._ahead, pool, expert, slot)
            pool.prefetched.add(expert)
            self.stats.prefetch_reads += 1

    def clear(self):
        """Empty every pool, so a benchmark arm starts cold."""
        self.sync()
        for pool in self.pools.values():
            for future in pool.reading.values():
                future.cancel() or future.exception()
            pool.reading.clear()
            pool.prefetched.clear()
            pool.slot_of.clear()
            pool.free = list(range(pool.slots - 1, -1, -1))

    def drain(self):
        """Finish outstanding work without evicting rows at a benchmark window boundary."""
        self.sync()
        for pool in self.pools.values():
            for future in pool.reading.values():
                future.exception()  # a wrong prediction may fail; begin() handles it on reuse

    def reset_stats(self):
        with self._lock:
            for f in fields(StreamStats):
                setattr(self.stats, f.name, f.default)

    def close(self):
        self._demand.shutdown()
        self._ahead.shutdown()
        for fd in self._fds.values():
            os.close(fd)
        self._fds.clear()


class StreamedSwitchGLU(nn.Module):
    """A layer's SwitchGLU over a pool of its experts."""

    def __init__(self, switch, stream: ExpertStream, layer: int, successor=None, *, min_share: float = 0.0):
        super().__init__()
        self.switch = switch
        for (projection, kind), array in stream.pools[layer].arrays.items():
            setattr(getattr(switch, projection), kind, array)
        self._stream, self._layer = stream, layer
        self._successor = successor  # (layer number, its router); the underscore keeps it out of the parameters
        self.prefetch = successor is not None
        self.min_share = min_share

    def _predict(self, x: mx.array, k: int):
        """(experts, share of the predicted top-k weight) of the next layer, from this layer's input."""
        logits = self._successor[1](x).reshape(-1, self._stream.pools[self._successor[0]].experts)
        top = mx.argpartition(-logits, k - 1, axis=-1)[:, :k]
        return top, mx.softmax(mx.take_along_axis(logits, top, axis=-1).astype(mx.float32), axis=-1)

    def _start_prefetch(self, prediction):
        experts, share = (np.array(a).reshape(-1) for a in prediction)
        likely = [int(experts[i]) for i in np.argsort(-share, kind="stable") if share[i] >= self.min_share]
        self._stream.prefetch(self._successor[0], list(dict.fromkeys(likely)))

    def __call__(self, x: mx.array, indices: mx.array) -> mx.array:
        stream, layer = self._stream, self._layer
        k = indices.shape[-1]
        rows = indices.size // k
        prediction = self._predict(x, k) if self.prefetch and rows <= PREFETCH_ROWS else ()
        stream.sync(indices, *prediction)
        routes = np.array(indices).reshape(rows, k)
        groups = _groups(routes, stream.pools[layer].slots)
        if len(groups) == 1:
            return self._step(x, routes, indices.shape, prediction)
        flat = x.reshape(rows, 1, -1)
        parts = []
        for start, stop in groups:
            stream.sync()
            parts.append(self._step(flat[start:stop], routes[start:stop], (stop - start, 1, k), ()))
        return mx.concatenate(parts).reshape(*indices.shape, -1)

    def _step(self, x, routes, shape, prediction):
        stream, layer = self._stream, self._layer
        needed = [int(e) for e in np.unique(routes)]
        late = stream.begin(layer, needed)
        if prediction:
            self._start_prefetch(prediction)
        slot_of = stream.finish(layer, needed, late)
        table = np.zeros(stream.pools[layer].experts, np.uint32)
        table[needed] = [slot_of[e] for e in needed]
        out = self.switch(x, mx.array(table[routes].reshape(shape)))
        stream.track(out)
        return out


def _groups(routes: np.ndarray, slots: int) -> list[tuple[int, int]]:
    """Split token rows into runs that each route to at most `slots` experts."""
    if len(np.unique(routes)) <= slots:
        return [(0, len(routes))]
    groups, start, held = [], 0, set()
    for i, row in enumerate(routes):
        row = set(row.tolist())
        if len(row) > slots:
            raise ValueError(f"one token routes to {len(row)} experts, more than {slots} pool rows")
        if len(held | row) > slots:
            groups.append((start, i))
            start, held = i, set()
        held |= row
    groups.append((start, len(routes)))
    return groups


def stream_moe(model, path, pool_bytes: int, *, prefetch: bool = True, min_share: float = 0.0,
               readers: int = 8, prefetch_readers: int = 8, direct: bool = False) -> ExpertStream:
    """Stream the experts of every quantized SwitchGLU layer of `model` from the checkpoint directory `path`.

    Call it on a lazily loaded model, before its parameters are evaluated, so the full expert tensors are never read.
    `pool_bytes` is the memory for all expert pools together. `direct` bypasses the page cache (macOS).
    """
    root = Path(path)
    weight_map = _load_weight_map(root)
    headers: dict = {}
    blocks = {i: layer.mlp for i, layer in enumerate(model.layers) if hasattr(getattr(layer, "mlp", None), "switch_mlp")}
    if not blocks:
        raise ValueError("the model has no switch_mlp layers to stream")
    for i, block in blocks.items():
        for projection in PROJECTIONS:
            if not hasattr(getattr(block.switch_mlp, projection, None), "scales"):
                raise ValueError(f"layer {i}: only quantized gate/up/down experts stream")
    layers = {i: discover_layer(weight_map, headers, root, i) for i in blocks}
    for i, tensors in layers.items():
        for projection in PROJECTIONS:
            linear = getattr(blocks[i].switch_mlp, projection)
            held = {name for name, value in linear.items() if isinstance(value, mx.array)}
            read = {t.kind for t in tensors if t.projection == projection}
            if held != read:  # a per-expert bias or global scale would be indexed by pool row
                raise ValueError(f"layer {i} {projection}: cannot stream per-expert arrays {sorted(held ^ read)}")
    slots = int(pool_bytes) // sum(t.stride for tensors in layers.values() for t in tensors)
    if slots < 1:
        raise ValueError(f"pool_bytes={pool_bytes} holds less than one expert per layer")
    stream = ExpertStream(layers, slots, readers=readers, prefetch_readers=prefetch_readers, direct=direct)
    order = sorted(blocks)
    for i, following in zip(order, [*order[1:], None]):
        successor = (following, blocks[following].gate) if prefetch and following is not None else None
        blocks[i].switch_mlp = StreamedSwitchGLU(blocks[i].switch_mlp, stream, i, successor, min_share=min_share)
    return stream
