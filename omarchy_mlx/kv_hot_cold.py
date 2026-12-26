"""Exact residency tiering for immutable KV blocks, independent of their format.

One scheduler owns the cache and serializes calls at decode boundaries. Namespaces
are trusted caller identities (tenant, model, adapter and KV format); keys must
identify the full prefix or private block, not just the tokens in that block.
A session owns each block it puts or hits until it closes. Pause releases hot
residency for blocks with no other active owner; resume reloads on demand. The
hot budget counts logical payload bytes, not allocator overhead or references
retained by the caller. Treat inserted and returned values as immutable; drop
the serving references after pausing.
"""

from __future__ import annotations

import io
import math
import os
import sys
from collections import OrderedDict
from collections.abc import Hashable, Iterable, Iterator
from dataclasses import dataclass, field
from itertools import islice
from operator import itemgetter
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from typing import BinaryIO, Generic, Protocol, TypeVar

from omarchy_mlx import mflashkv_io

T = TypeVar("T")
Key = tuple[Hashable, Hashable]

_PREFETCH_BLOCKS = 4
_PREFETCH_BYTES = 4 << 20  # per file, 16 MiB across a full window


class BlockCodec(Protocol[T]):
    """Lossless codec; load must finish reading before the stream closes."""

    def nbytes(self, block: T) -> int: ...
    def dump(self, file: BinaryIO, block: T) -> None: ...
    def load(self, file: BinaryIO) -> T: ...


class MLXBlockCodec:
    """SafeTensors preserves the original dtype, shape and bits of named planes.

    Pass dense K/V, an existing quantized K/V triple, or packed slab bytes.
    Nothing is quantized or dequantized on the storage path.
    """

    def __init__(self, stream=None):
        import mlx.core as mx

        self.mx = mx
        # Metal uses a host read into unified memory; Vulkan implements GPU Load.
        self.stream = mx.cpu if stream is None and mx.metal.is_available() else stream

    def nbytes(self, block) -> int:
        return sum(array.nbytes for array in block.values())

    def dump(self, file: BinaryIO, block) -> None:
        self.mx.save_safetensors(file, block)

    def load(self, file: BinaryIO):
        # File-object SafeTensors loads are evaluated before returning.
        return self.mx.load(file, format="safetensors", stream=self.stream)


def _nocache(file: BinaryIO) -> None:
    if sys.platform == "darwin":
        import fcntl

        fcntl.fcntl(file.fileno(), getattr(fcntl, "F_NOCACHE", 48), 1)


def _discard_pages(file: BinaryIO) -> None:
    if sys.platform == "linux":
        os.posix_fadvise(file.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


@dataclass
class _Entry:
    size: int
    tick: int
    score: float = 1.0
    active: int = 1
    owners: int = 1
    cold: bytes | Path | None = None


@dataclass
class _Session:
    namespace: Hashable
    active: bool = True
    keys: set[Key] = field(default_factory=set)


class TieredKV(Generic[T]):
    """Bounded hot residency with RAM or scratch-file backing for cold blocks.

    Frequency decays by half every ``half_life`` accesses. Admission favors
    higher frequency, breaking ties by recency. LRU mode keeps the same two
    tiers and session lifecycle without frequency admission.

    Cold blocks are retained until their last owner closes. Use a scratch
    directory for workloads whose cold working set won't fit in host RAM.
    An I/O error propagates without discarding any block; completed spills
    are still cold if a later write fails.
    """

    def __init__(
        self,
        hot_bytes: int,
        codec: BlockCodec[T],
        *,
        cold_dir: str | Path | None = None,
        half_life: float = 128,
        policy: str = "frequency",
    ):
        if hot_bytes < 0 or not math.isfinite(half_life) or half_life <= 0:
            raise ValueError(
                "hot_bytes must be nonnegative and half_life positive and finite"
            )
        if policy not in ("frequency", "lru"):
            raise ValueError("policy must be frequency or lru")
        self._limit = hot_bytes
        self._codec = codec
        self._half_life = half_life
        self._frequency = policy == "frequency"
        self._directory = (
            None
            if cold_dir is None
            else TemporaryDirectory(prefix="kv-cold-", dir=cold_dir)
        )
        self._sessions: dict[Hashable, _Session] = {}
        self._entries: dict[Key, _Entry] = {}
        self._hot: OrderedDict[Key, tuple[_Entry, T]] = OrderedDict()
        self._hot_bytes = 0
        self._tick = 0
        self._closed = False

    @property
    def hot_bytes(self) -> int:
        return self._hot_bytes

    def __enter__(self) -> TieredKV[T]:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        self._sessions.clear()
        self._entries.clear()
        self._hot.clear()
        self._hot_bytes = 0
        self._closed = True
        if self._directory is not None:
            self._directory.cleanup()

    def open_session(self, session: Hashable, namespace: Hashable) -> None:
        if self._closed:
            raise RuntimeError("KV cache is closed")
        if session in self._sessions:
            raise ValueError("session is already open")
        self._sessions[session] = _Session(namespace)

    def _demote_last_active(self, session: _Session, *, keeping: bool) -> None:
        for key in session.keys:
            entry = self._entries[key]
            if key in self._hot and entry.active == 1 and (keeping or entry.owners > 1):
                self._spill(key)

    def pause(self, session: Hashable) -> None:
        owner = self._sessions[session]
        if owner.active:
            self._demote_last_active(owner, keeping=True)
            for key in owner.keys:
                self._entries[key].active -= 1
            owner.active = False

    def resume(self, session: Hashable) -> None:
        owner = self._sessions[session]
        if not owner.active:
            for key in owner.keys:
                self._entries[key].active += 1
            owner.active = True

    def close_session(self, session: Hashable) -> None:
        owner = self._sessions[session]
        if owner.active:
            self._demote_last_active(owner, keeping=False)
        # Unlink before removing the last owner so a failed unlink can be retried.
        for key in tuple(owner.keys):
            entry = self._entries[key]
            if entry.owners == 1:
                self._remove_cold(entry)
                if key in self._hot:
                    del self._hot[key]
                    self._hot_bytes -= entry.size
                del self._entries[key]
            else:
                entry.owners -= 1
                entry.active -= owner.active
            owner.keys.remove(key)
        del self._sessions[session]

    def _active_session(self, session: Hashable) -> _Session:
        owner = self._sessions[session]
        if not owner.active:
            raise RuntimeError("resume the session before using KV blocks")
        return owner

    def tier(self, session: Hashable, block: Hashable) -> str | None:
        key = (self._sessions[session].namespace, block)
        if key in self._hot:
            return "hot"
        if key in self._entries:
            return "cold"
        return None

    def put(self, session: Hashable, block: Hashable, value: T) -> None:
        owner = self._active_session(session)
        key = (owner.namespace, block)
        if key in self._entries:
            raise ValueError("KV key already exists; look it up to share it")
        size = self._codec.nbytes(value)
        if size <= 0:
            raise ValueError("a KV block must have positive payload bytes")
        self._tick += 1
        entry = _Entry(size, self._tick)
        if not self._admit(key, entry, value):
            entry.cold = self._write_cold(value)
        self._entries[key] = entry
        owner.keys.add(key)

    def get(self, session: Hashable, block: Hashable) -> T | None:
        """Look up a block and attach this session as an owner on a hit."""
        owner = self._active_session(session)
        key = (owner.namespace, block)
        entry = self._entries.get(key)
        if entry is None:
            return None
        hot = key in self._hot
        value = self._hot[key][1] if hot else self._read_cold(entry)
        self._tick += 1
        if self._frequency:
            entry.score = self._decayed(entry) + 1.0
        entry.tick = self._tick
        if hot:
            self._hot.move_to_end(key)
        else:
            self._admit(key, entry, value)
        if key not in owner.keys:
            owner.keys.add(key)
            entry.owners += 1
            entry.active += 1
        return value

    def iter_blocks(
        self, session: Hashable, blocks: Iterable[Hashable]
    ) -> Iterator[T | None]:
        """Yield lookups in caller order, issuing bounded Linux scratch read-ahead.

        The iterator may consume up to four keys from ``blocks`` before yielding.
        Hints are advisory: each lookup still uses ``get`` and performs the same
        admission and ownership updates. Fully consume the iterator to restore
        the whole batch; an abandoned window may leave hinted pages cached.
        """
        if self._directory is None or sys.platform != "linux":
            for block in blocks:
                yield self.get(session, block)
            return

        pending = iter(blocks)
        while window := tuple(islice(pending, _PREFETCH_BLOCKS)):
            owner = self._active_session(session)
            for block in dict.fromkeys(window):
                key = (owner.namespace, block)
                entry = self._entries.get(key)
                if (
                    entry is not None
                    and key not in self._hot
                    and isinstance(entry.cold, Path)
                ):
                    mflashkv_io.prefetch_prefix(
                        entry.cold, min(entry.size, _PREFETCH_BYTES)
                    )
            for block in window:
                yield self.get(session, block)

    def _decayed(self, entry: _Entry) -> float:
        return entry.score * 2.0 ** (-(self._tick - entry.tick) / self._half_life)

    def _frequency_victims(self, threshold: float, need: int) -> Iterable[Key]:
        eligible = [
            (score, victim)
            for victim, (resident, _) in self._hot.items()
            if (score := self._decayed(resident)) <= threshold
        ]
        if not eligible:
            return ()
        by_score = itemgetter(0)
        _, first = min(eligible, key=by_score)
        if self._entries[first].size >= need:
            return (first,)
        eligible.sort(key=by_score)
        return (victim for _, victim in eligible)

    def _admit(self, key: Key, entry: _Entry, value: T) -> bool:
        if entry.size > self._limit:
            return False
        need = self._hot_bytes + entry.size - self._limit
        if need > 0:
            ranked = (
                self._frequency_victims(entry.score, need)
                if self._frequency else self._hot
            )
            victims = []
            for victim in ranked:
                victims.append(victim)
                need -= self._entries[victim].size
                if need <= 0:
                    break
            if need > 0:
                return False
            for victim in victims:
                self._spill(victim)
        self._remove_cold(entry)
        self._hot[key] = (entry, value)
        self._hot_bytes += entry.size
        return True

    def _spill(self, key: Key) -> None:
        entry, value = self._hot[key]
        entry.cold = self._write_cold(value)
        del self._hot[key]
        self._hot_bytes -= entry.size

    def _write_cold(self, value: T) -> bytes | Path:
        if self._directory is None:
            with io.BytesIO() as file:
                self._codec.dump(file, value)
                return file.getvalue()
        path = None
        try:
            with NamedTemporaryFile(dir=self._directory.name, delete=False) as file:
                path = Path(file.name)
                _nocache(file)
                self._codec.dump(file, value)
                file.flush()
                if sys.platform == "linux":
                    # DONTNEED cannot evict dirty pages; sync before issuing the hint.
                    os.fdatasync(file.fileno())
                _discard_pages(file)
        except BaseException:
            if path is not None:
                path.unlink(missing_ok=True)
            raise
        return path

    def _read_cold(self, entry: _Entry) -> T:
        if isinstance(entry.cold, Path):
            with entry.cold.open("rb") as file:
                _nocache(file)
                try:
                    return self._codec.load(file)
                finally:
                    _discard_pages(file)
        with io.BytesIO(entry.cold) as file:
            return self._codec.load(file)

    @staticmethod
    def _remove_cold(entry: _Entry) -> None:
        if isinstance(entry.cold, Path):
            entry.cold.unlink(missing_ok=True)
        entry.cold = None
