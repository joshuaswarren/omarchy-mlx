# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Model warm-cache eviction policy (pinned by docs/serve.md).

The warm cache is the downloaded-weights cache under the HF hub dir
(``models--*`` directories). Copies there are re-downloadable, so eviction
is safe; RESIDENT services are never touched — this module only ever
removes cache directories, never kills a serving child.

Policy (one place, referenced by the serve CLI):

- Eviction runs ONLY at a would-be disk refusal for a new download,
  never proactively and never for memory admission (the memory gate
  stays conservative and refuses instead).
- Order: least-recently-used first, where recency is the newest file
  mtime inside the model's cache directory (a refresh of any shard
  counts as use).
- Protected: repo ids listed in the pins file (one per line, ``#``
  comments) are never selected. Pins default to none — a host that
  wants a model kept warm names it there.
- The plan stops as soon as the freed total covers the need; if the
  evictable set cannot cover the need, everything evictable is
  selected (partial eviction) and the caller re-checks and refuses if
  the disk is still short — the refusal message names the pins file so
  the operator can see what was protected.
"""

from __future__ import annotations

import shutil
import stat as stat_module
from dataclasses import dataclass
from pathlib import Path

import mlx_omarchy_paths

PREFIX = "models--"


@dataclass(frozen=True)
class CacheEntry:
    name: str  # directory name, e.g. models--org--repo
    repo_id: str  # org/repo
    size_bytes: int
    mtime: float  # newest file mtime inside the directory


def cache_entries(hub: Path) -> list[CacheEntry]:
    """Every ``models--*`` cache directory with size and recency."""
    entries: list[CacheEntry] = []
    if not hub.is_dir():
        return entries
    for d in hub.iterdir():
        if not d.is_dir() or not d.name.startswith(PREFIX):
            continue
        size = 0
        newest = 0.0
        for f in d.rglob("*"):
            try:
                st = f.stat()
            except OSError:
                continue  # raced lock/partial file: skip the entry, keep the scan
            if stat_module.S_ISREG(st.st_mode):
                size += st.st_size
                newest = max(newest, st.st_mtime)
        entries.append(CacheEntry(d.name, d.name[len(PREFIX):].replace("--", "/"),
                                  size, newest))
    return entries


def pins_path(home: Path | None = None) -> Path:
    return mlx_omarchy_paths.default_data_home() / "warm-cache-pins" \
        if home is None else home / "warm-cache-pins"


def read_pins(path: Path) -> set[str]:
    """Repo ids to keep warm: one per line, ``#`` comments, blanks skipped."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return set()
    return {ln.strip() for ln in lines
            if ln.strip() and not ln.strip().startswith("#")}


def evict_plan(entries: list[CacheEntry], need_bytes: int,
               pinned: set[str]) -> tuple[list[CacheEntry], int]:
    """LRU order, pins protected, until freed >= need (or all evictable)."""
    chosen: list[CacheEntry] = []
    freed = 0
    for e in sorted(entries, key=lambda e: (e.mtime, e.name)):
        if e.repo_id in pinned:
            continue
        chosen.append(e)
        freed += e.size_bytes
        if freed >= need_bytes:
            break
    return chosen, freed


def evict_lru(hub: Path, need_bytes: int, pins_path: Path) -> list[str]:
    """Plan against the live cache and remove the selected directories.

    Returns the repo ids actually removed; a directory that vanished
    mid-plan (another process downloading/gc-ing) is skipped, not fatal.
    """
    pinned = read_pins(pins_path)
    chosen, _ = evict_plan(cache_entries(hub), need_bytes, pinned)
    removed: list[str] = []
    for e in chosen:
        d = hub / e.name
        try:
            shutil.rmtree(d)
        except OSError:
            continue  # raced with another evicter/download; leave the rest
        removed.append(e.repo_id)
    return removed
