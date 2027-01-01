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
import sys
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# omarchy_mlx/ lives one level above serve/; `python -m mlx_omarchy_ergo.run` puts serve/ on sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from omarchy_mlx import lumi_expert_cache, mflashkv_io  # noqa: E402

import mlx.core as mx
import mlx.nn as nn
import numpy as np

_PROJ = {"fc1": "up_proj", "fc2": "down_proj"}
# Next-layer streaming prefetch in the decode loop (A1706): default OFF.
# Set OMARCHY_EXPERT_NEXT_LAYER_PREFETCH=1 to warm the next streamed layer's
# last-seen experts in the Host tier while the current layer computes.
EXPERT_NEXT_LAYER_PREFETCH_ENV = "OMARCHY_EXPERT_NEXT_LAYER_PREFETCH"
_ONE_BYTE = {"U8", "F8_E4M3", "F8_E5M2"}
READERS = 4
READ_BATCH = 16  # bound in-flight pread results per step (~16 x 5.7 MiB numpy)


class ExpertStore:
    """Packed expert slices read on demand from native FP8/MXFP4/MXFP8 shards, with 1-anchor-slot/layer LRU."""

    def __init__(self, path, cache_bytes, *, anchor_per_layer=1):
        self.path = Path(path)
        self.weight_map = json.loads((self.path / "model.safetensors.index.json").read_text())["weight_map"]
        self.cache_bytes = int(cache_bytes)
        self.anchor_per_layer = int(anchor_per_layer)
        self.cache = OrderedDict()
        self.held = 0
        self.hits = self.misses = self.read_bytes = 0
        self.anchor_protections = 0
        self._freq = {}  # (layer, fc) -> {expert: count}
        self._recency = {}  # (layer, fc, expert) -> monotonic rank
        self._recency_seq = 0
        # MFlashKV-shaped Linux io_uring reader by default (omarchy_mlx/mflashkv_io); OMARCHY_EXPERT_IO=0
        # forces the pread threads. The ring needs liburing on Linux; elsewhere the reader IS the pread pool.
        self._io = mflashkv_io.ExpertReader(
            force_pread=os.environ.get("OMARCHY_EXPERT_IO", "1") == "0"
        )

        self._files = {}
        self._pool = None

    def _record_access(self, layer, fc, expert):
        freq_map = getattr(self, "_freq", None)
        if freq_map is None:
            return
        per_layer = freq_map.setdefault((layer, fc), {})
        per_layer[expert] = per_layer.get(expert, 0) + 1
        self._recency_seq = getattr(self, "_recency_seq", 0) + 1
        self._recency[(layer, fc, expert)] = self._recency_seq

    def _anchor_score(self, key):
        freq_map = getattr(self, "_freq", None) or {}
        return (
            freq_map.get(key[:2], {}).get(key[2], 0),
            getattr(self, "_recency", {}).get(key, 0),
        )

    def _protecting(self):
        """Anchor protection is on only with a positive anchor_per_layer and recorded accesses."""
        return getattr(self, "anchor_per_layer", 0) > 0 and bool(
            getattr(self, "_freq", None)
        )

    def _anchors(self):
        """grp -> (score, key) of the (freq, recency)-hottest cached key per
        (layer, fc) — the map _evict_one protects. Its inputs only move in
        _record_access and on cache membership changes, so a caller can keep it
        live across a burst: update it on each insert and let _evict_one repair
        the rare group whose anchor the popitem fallback removes."""
        if not self._protecting():
            return {}
        anchors = {}
        for key in self.cache:
            grp = key[:2]
            score = self._anchor_score(key)
            if grp not in anchors or score > anchors[grp][0]:
                anchors[grp] = (score, key)
        return anchors

    def _evict_one(self, anchors=None):
        """Evict the LRU entry while protecting 1 hottest anchor per (layer, fc) when non-anchors exist."""
        if anchors is None:
            anchors = self._anchors()
        protected = {key for _, key in anchors.values()}
        if protected:
            skipped = False
            for key in self.cache:
                if key in protected:
                    skipped = True
                    continue
                if skipped:
                    self.anchor_protections = getattr(self, "anchor_protections", 0) + 1
                old = self.cache.pop(key)
                self.held -= old[0].nbytes + old[1].nbytes
                return
        key, old = self.cache.popitem(last=False)
        self.held -= old[0].nbytes + old[1].nbytes
        # The fallback can evict a protected anchor; repair that group's entry
        # from the cache's next-hottest member so the caller's map stays exact.
        grp = key[:2]
        if grp in anchors and anchors[grp][1] == key:
            best = None
            for cand in self.cache:
                if cand[:2] == grp:
                    score = self._anchor_score(cand)
                    if best is None or score > best[0]:
                        best = (score, cand)
            if best is None:
                anchors.pop(grp, None)
            else:
                anchors[grp] = best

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
            self._record_access(layer, k[0], k[1])
            hit = self.cache.get((layer, *k))
            if hit is not None:
                self.cache.move_to_end((layer, *k))
                pairs[k] = hit
        missing = [k for k in dict.fromkeys(wanted) if k not in pairs]
        # The anchor map changes only via this call's inserts/evictions — every
        # _record_access ran in the hit pass above — so keep it live here instead
        # of rescanning the whole cache inside every _evict_one.
        anchors = None
        for fc in {fc for fc, _ in missing}:  # open shards and parse headers before the threads share them
            stem = f"layers.{layer}.feed_forward.{_PROJ[fc]}"
            self._tensor(stem), self._tensor(stem + "_scale")
        io = getattr(self, "_io", None)  # a __new__-built store (the get_many bounds fixture) has no reader
        if len(missing) > 1 and self._pool is None and (io is None or io._ring is None):
            self._pool = ThreadPoolExecutor(READERS)
        for i in range(0, len(missing), READ_BATCH):  # bound the numpy bytes in flight
            chunk = missing[i : i + READ_BATCH]
            if io is not None and io._ring is not None:
                wants = []
                for k in chunk:
                    stem = f"layers.{layer}.feed_forward.{_PROJ[k[0]]}"
                    for name, words in ((stem, True), (stem + "_scale", False)):
                        fd, offset, shape = self._tensor(name)
                        wants.append(
                            (str(self.path / self.weight_map[name]),
                             offset + k[1] * int(np.prod(shape[1:])),
                             int(np.prod(shape[1:]))))
                got = io.read_slices(wants)
                raw = {}
                at = 0
                for k in chunk:
                    stem = f"layers.{layer}.feed_forward.{_PROJ[k[0]]}"
                    w_shape = self._tensor(stem)[2]
                    s_shape = self._tensor(stem + "_scale")[2]
                    raw[k] = (
                        np.frombuffer(got[at], np.uint8).reshape(w_shape[1], -1).view(np.uint32),
                        np.frombuffer(got[at + 1], np.uint8).reshape(s_shape[1], -1),
                    )
                    at += 2
            elif len(chunk) > 1:
                raw = dict(zip(chunk, self._pool.map(lambda k: self._read(layer, *k), chunk)))
            else:
                raw = {chunk[0]: self._read(layer, *chunk[0])}
            for k in chunk:
                pair = tuple(mx.array(a) for a in raw[k])
                size = pair[0].nbytes + pair[1].nbytes
                self.read_bytes += size
                if size <= self.cache_bytes:
                    while self.cache and self.held + size > self.cache_bytes:
                        if anchors is None:
                            anchors = self._anchors()
                        self._evict_one(anchors)
                    key = (layer, *k)
                    self.cache[key] = pair
                    self.held += size
                    # Gate on _protecting(), not map truthiness: with protection
                    # off the map must stay empty or inserts would fabricate
                    # anchors the rescan arm never had; with it on, the map can
                    # legitimately drain empty and must keep tracking inserts.
                    if anchors is not None and self._protecting():
                        grp = key[:2]
                        score = self._anchor_score(key)
                        if grp not in anchors or score > anchors[grp][0]:
                            anchors[grp] = (score, key)
                pairs[k] = pair
        self.misses += len(missing)
        self.hits += len(dict.fromkeys(wanted)) - len(missing)
        return [pairs[k] for k in wanted]

    def close(self):
        """Shut the reader pool and drop the shard descriptors."""
        if self._pool is not None:
            self._pool.shutdown()
            self._pool = None
        if getattr(self, "_io", None) is not None:
            self._io.close()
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


class LumiExpertStore:
    """Inclusive GPU <= Host <= SSD expert store with 1-anchor-slot/layer + overlapped wave prefill."""

    def __init__(
        self,
        path,
        layers,
        gpu_cache_bytes,
        host_cache_bytes=None,
        *,
        aligned_pack_dir=None,
        anchor_per_layer=1,
        unified_memory=False,
        wave_size=None,
        next_layer_prefetch=None,
    ):
        # Resolve the flag at construction so per-call reads never hit the
        # environment in the hot decode path. An explicit value wins.
        if next_layer_prefetch is None:
            next_layer_prefetch = os.environ.get(EXPERT_NEXT_LAYER_PREFETCH_ENV, "0") == "1"
        self.next_layer_prefetch = bool(next_layer_prefetch)
        self.path = Path(path)
        if aligned_pack_dir is not None:
            source = lumi_expert_cache.AlignedExpertPack.open(aligned_pack_dir)
        else:
            sorted_layers = sorted(layers)
            bindings = lumi_expert_cache.discover_ergo_bindings(self.path, sorted_layers)
            if not bindings:
                bindings = lumi_expert_cache.discover_moe_3bank_bindings(self.path, sorted_layers)
            if not bindings:
                raise ValueError(f"No MoE expert bindings discovered under {self.path} for layers {sorted_layers}")
            source = lumi_expert_cache.SafetensorsExpertSource(self.path, bindings)
        row_bytes = int(source.row_bytes)
        if row_bytes <= 0:
            raise ValueError(f"LUMI expert source under {aligned_pack_dir or self.path} has zero row_bytes")
        gpu_slots = max(1, int(gpu_cache_bytes) // row_bytes)
        effective_host_bytes = int(host_cache_bytes) if host_cache_bytes is not None else int(gpu_cache_bytes)
        host_slots = max(gpu_slots, effective_host_bytes // row_bytes)
        self.row_bytes = row_bytes
        self.bank_names = tuple(source.bank_names)
        self.cache = lumi_expert_cache.InclusiveExpertCache(
            source,
            gpu_slots=gpu_slots,
            host_slots=host_slots,
            anchor_per_layer=anchor_per_layer,
            unified_memory=unified_memory,
            force_pread=os.environ.get("OMARCHY_EXPERT_IO", "1") == "0",
        )
        self.wave_scheduler = lumi_expert_cache.WavePrefillScheduler(self.cache, wave_size=wave_size)
        self._streamed_layers = sorted({int(ly) for ly in layers})
        self._last_routes: dict[int, tuple[int, ...]] = {}

    def record_routes(self, layer: int, experts) -> None:
        """Remember the routed experts of one layer's latest decode call."""
        self._last_routes[int(layer)] = tuple(sorted({int(e) for e in experts}))

    def prefetch_next_layer(self, current_layer: int) -> None:
        """Warm the next streamed layer's last-seen experts, if the flag is on.

        No-op when the flag is off, when the next streamed layer has no
        recorded routes yet (first token), or when it is not a streamed
        layer. The hint is fire-and-forget: the cache drops it if a prefetch
        is already in flight, so a cold prediction never queues ahead of
        demand.
        """
        if not self.next_layer_prefetch:
            return
        nxt = next((ly for ly in self._streamed_layers if ly > current_layer), None)
        if nxt is None or nxt not in self._last_routes:
            return
        self.cache.prefetch_next_layer(nxt, self._last_routes[nxt])

    @property
    def stats(self):
        return self.cache.stats

    @property
    def hits(self):
        return self.cache.stats.gpu_hits + self.cache.stats.host_hits

    @property
    def misses(self):
        return self.cache.stats.ssd_misses

    @property
    def read_bytes(self):
        return self.cache.stats.ssd_read_bytes

    @property
    def gpu_held(self):
        return len(self.cache.resident_gpu_keys()) * self.row_bytes

    @property
    def host_held(self):
        return len(self.cache.resident_host_keys()) * self.row_bytes

    @property
    def held(self):
        # Inclusive cache invariant (GPU <= Host): host_held covers total resident RAM bytes.
        return self.host_held

    def close(self):
        self.wave_scheduler.close()
        self.cache.close()


class LumiStreamedSwitchMLP(nn.Module):
    """SwitchMLP backed by InclusiveExpertCache (overlapped H2D/SSD decode + double-buffered wave prefill)."""

    def __init__(self, switch, store: LumiExpertStore, layer: int):
        super().__init__()
        required = {f"{fc}.{kind}" for fc in _PROJ for kind in ("weight", "scales")}
        missing = sorted(required - set(store.bank_names))
        if missing:
            raise ValueError(f"LumiStreamedSwitchMLP missing required expert banks {missing} (got {list(store.bank_names)})")
        self.switch = switch
        self._store, self._layer = store, layer
        self._empty()

    def _empty(self):
        for fc in _PROJ:
            linear = getattr(self.switch, fc)
            linear.weight = mx.zeros((0, *linear.weight.shape[1:]), linear.weight.dtype)
            linear.scales = mx.zeros((0, *linear.scales.shape[1:]), linear.scales.dtype)

    def _bind_banks(self, expert_ids, banks_by_expert):
        for fc in _PROJ:
            linear = getattr(self.switch, fc)
            linear.weight = mx.stack([banks_by_expert[e][f"{fc}.weight"] for e in expert_ids])
            linear.scales = mx.stack([banks_by_expert[e][f"{fc}.scales"] for e in expert_ids])

    def __call__(self, x, indices):
        idx_np = np.array(indices, dtype=np.int64)
        picked = np.unique(idx_np)
        # Decode only: exactly one position. Record this layer's routes, then
        # start warming the next streamed layer's last-seen experts BEFORE this
        # layer's fetch/compute below, so the SSD read overlaps it. Prefill
        # (multi-token) takes the wave path and does not use this hint.
        if idx_np.ndim >= 1 and idx_np.shape[0] == 1:
            self._store.record_routes(self._layer, picked)
            self._store.prefetch_next_layer(self._layer)
        if len(picked) == 0:
            return mx.zeros((*indices.shape, x.shape[-1]), dtype=x.dtype)

        # Single-wave decode / small chunk: overlapped H2D + SSD fetch (Eq. 2), single GPU dispatch.
        is_single_token = idx_np.size <= (idx_np.shape[-1] if idx_np.ndim >= 1 else 1)
        if len(picked) <= self._store.wave_scheduler.wave_size or (
            is_single_token and len(picked) <= self._store.cache.gpu_slots
        ):
            expert_ids = [int(e) for e in picked]
            banks = self._store.cache.fetch_experts(self._layer, expert_ids, keep_pinned=True)
            try:
                self._bind_banks(expert_ids, banks)
                local = np.searchsorted(picked, idx_np).astype(np.uint32)
                out = self.switch(x, mx.array(local, dtype=indices.dtype))
                mx.eval(out)
            finally:
                self._empty()
                self._store.cache.release_experts(self._layer, expert_ids)
            return out

        # Multi-token prefill exceeding one wave: double-buffered alternating A/B wave prefill (Appendix A.4).
        orig_shape = indices.shape
        k = int(orig_shape[-1])
        d = int(x.shape[-1])
        x_rows = x.reshape(-1, d)
        idx_flat = idx_np.reshape(-1)

        def _compute_wave(wave_experts, banks, flat_positions):
            self._bind_banks(wave_experts, banks)
            tok_ids = (flat_positions // k).astype(np.int32)
            local = np.searchsorted(np.asarray(wave_experts, dtype=np.int64), idx_flat[flat_positions]).astype(np.uint32)
            x_sub = mx.take(x_rows, mx.array(tok_ids, dtype=mx.uint32), axis=0)
            out_sub = self.switch(x_sub, mx.array(local[:, None], dtype=indices.dtype))
            self._empty()
            return out_sub.reshape(len(flat_positions), d)

        wave_outs = self._store.wave_scheduler.run_layer(self._layer, idx_flat, _compute_wave)
        parts = [w_out for _, _, w_out in wave_outs]
        all_pos = np.concatenate([pos for _, pos, _ in wave_outs])
        inv = np.empty(len(idx_flat), dtype=np.uint32)
        inv[all_pos] = np.arange(len(idx_flat), dtype=np.uint32)
        cat = parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=0)
        return mx.take(cat, mx.array(inv, dtype=mx.uint32), axis=0).reshape(*orig_shape, d)


def stream_experts_lumi(
    model,
    path,
    layers,
    gpu_cache_bytes,
    host_cache_bytes=None,
    *,
    aligned_pack_dir=None,
    anchor_per_layer=1,
    unified_memory=False,
    wave_size=None,
    next_layer_prefetch=None,
):
    """Stream routed experts using LUMI inclusive GPU/Host/SSD cache + overlapped wave prefill."""
    from mlx_lm.models.switch_layers import QuantizedSwitchLinear

    store = LumiExpertStore(
        path,
        layers,
        gpu_cache_bytes,
        host_cache_bytes=host_cache_bytes,
        aligned_pack_dir=aligned_pack_dir,
        anchor_per_layer=anchor_per_layer,
        unified_memory=unified_memory,
        wave_size=wave_size,
        next_layer_prefetch=next_layer_prefetch,
    )
    for i, layer in enumerate(model.model.layers):
        if layer is None or i not in layers:
            continue
        switch = getattr(layer.mlp, "switch_mlp", None)
        if switch is None:
            continue
        if not isinstance(switch.fc1, QuantizedSwitchLinear):
            raise ValueError(f"layer {i}: only packed MXFP4/MXFP8 experts stream")
        layer.mlp.switch_mlp = LumiStreamedSwitchMLP(switch, store, i)
    return store


def stream_experts(
    model,
    path,
    layers,
    cache_bytes,
    *,
    host_cache_bytes=None,
    aligned_pack_dir=None,
    anchor_per_layer=1,
    unified_memory=False,
    wave_size=None,
    next_layer_prefetch=None,
):
    """Stream the routed experts of `layers` (layer numbers this rank holds) from the shards under `path`.
    Call after the pipeline split and before evaluating the parameters, so the dropped experts are never read.
    Returns the shared store (`LumiExpertStore` when host_cache_bytes or aligned_pack_dir is set, else `ExpertStore`)."""
    if host_cache_bytes is not None or aligned_pack_dir is not None:
        return stream_experts_lumi(
            model,
            path,
            layers,
            cache_bytes,
            host_cache_bytes=host_cache_bytes,
            aligned_pack_dir=aligned_pack_dir,
            anchor_per_layer=anchor_per_layer,
            unified_memory=unified_memory,
            wave_size=wave_size,
            next_layer_prefetch=next_layer_prefetch,
        )
    from mlx_lm.models.switch_layers import QuantizedSwitchLinear

    store = ExpertStore(path, cache_bytes, anchor_per_layer=anchor_per_layer)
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
