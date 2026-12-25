# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Model warm-cache eviction policy (pinned by docs/serve.md).

The warm cache is the downloaded-weights cache under the HF hub dir
(``models--*`` directories). Copies there are re-downloadable, so eviction
is safe for the cache itself; RESIDENT services are protected two ways —
this module only ever removes cache directories (never kills a child),
and the caller must pass every repo a live reservation mentions as
``protected`` so a serving model's files are never removed underneath it.

Policy (one place, referenced by the serve CLI):

- Eviction runs ONLY at a would-be disk refusal for a new download,
  never proactively and never for memory admission (the memory gate
  stays conservative and refuses instead).
- All-or-nothing: the plan must estimate at least ``need_bytes`` of
  reclaimable data, or NOTHING is deleted. Snapshot symlinks and
  multiply linked files do not contribute. The caller re-checks the
  disk after eviction.
- Order: least-recently-used first, where recency is the newest file
  mtime inside the model's cache directory (a refresh of any shard
  counts as use).
- Protected: repo ids listed in the pins file (one per line, ``#``
  comments), every repo any active reservation mentions, and the target
  repo of the download itself. A pin matches the repo id OR its exact
  cache-directory encoding; a repo id containing ``--`` is ambiguous
  under HF's encoding, so pin such a repo by its cache directory name
  (``models--…``) — the docs say so.
"""

from __future__ import annotations

import logging
import shutil
import stat as stat_module
from dataclasses import dataclass
from pathlib import Path

import mlx_omarchy_paths

PREFIX = "models--"


@dataclass(frozen=True)
class CacheEntry:
    name: str  # directory name, e.g. models--org--repo
    repo_id: str  # best-effort decode; ambiguous when the id itself has "--"
    size_bytes: int  # regular file bytes with no other links
    mtime: float  # newest regular file mtime inside the directory


def cache_entries(hub: Path) -> list[CacheEntry]:
    """Scan real ``models--*`` directories for candidate bytes and recency."""
    entries: list[CacheEntry] = []
    if not hub.is_dir():
        return entries
    for d in hub.iterdir():
        if not d.name.startswith(PREFIX):
            continue
        try:
            if not stat_module.S_ISDIR(d.lstat().st_mode):
                continue
        except OSError:
            continue
        size = 0
        newest = 0.0
        for f in d.rglob("*"):
            try:
                st = f.lstat()
            except OSError:
                continue  # raced lock/partial file: skip the entry, keep the scan
            if stat_module.S_ISREG(st.st_mode):
                newest = max(newest, st.st_mtime)
                # HF snapshots reference blobs via symlinks, which add no
                # reclaimable file bytes. Hardlinks may survive outside d.
                if st.st_nlink == 1:
                    size += st.st_size
        entries.append(CacheEntry(d.name, d.name[len(PREFIX):].replace("--", "/"),
                                  size, newest))
    return entries


def pins_path(home: Path | None = None) -> Path:
    """The pins file under the SAME data home the serve command uses."""
    base = mlx_omarchy_paths.default_data_home() if home is None else home
    return Path(base) / "warm-cache-pins"


def read_pins(path: Path) -> set[str]:
    """Read pins, treating only a missing file as an empty policy."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        # ENOENT may mean a configured symlink has lost its target, not
        # that the user opted out of pins.
        try:
            path.lstat()
        except FileNotFoundError:
            return set()
        raise
    return {ln.strip() for ln in lines
            if ln.strip() and not ln.strip().startswith("#")}


def pin_matches(entry: CacheEntry, pins: set[str]) -> bool:
    """A pin protects an entry by repo id or by exact cache-directory name."""
    for p in pins:
        if entry.repo_id == p or entry.name == p:
            return True
        if entry.name == PREFIX + p.replace("/", "--"):
            return True
    return False


def evict_plan(entries: list[CacheEntry], need_bytes: int,
               pinned: set[str]) -> tuple[list[CacheEntry], int, bool]:
    """LRU order, protected entries skipped.

    Returns (chosen, freed, covers) where covers says whether the plan
    can free at least ``need_bytes``. The caller must treat covers=False
    as "delete nothing".
    """
    chosen: list[CacheEntry] = []
    freed = 0
    for e in sorted(entries, key=lambda e: (e.mtime, e.name)):
        if e.size_bytes <= 0 or pin_matches(e, pinned):
            continue
        chosen.append(e)
        freed += e.size_bytes
        if freed >= need_bytes:
            return chosen, freed, True
    return chosen, freed, False


def evict_lru(hub: Path, need_bytes: int, pins_path: Path,
              protected: frozenset[str] | set[str] = frozenset()) -> list[str]:
    """Plan against the live cache and remove the selected directories.

    All-or-nothing: when the evictable set cannot cover ``need_bytes``,
    nothing is deleted and the empty list is returned. ``protected`` repo
    ids (and any pin) are never candidates. If the pin policy cannot be
    read, skip eviction. Returns the repo ids actually removed; a directory
    that vanished mid-plan is skipped, not fatal.
    """
    try:
        pins = read_pins(pins_path) | set(protected)
    except (OSError, UnicodeError) as exc:
        logging.getLogger(__name__).warning(
            "Skipping warm-cache eviction: cannot read pins at %s: %s",
            pins_path, exc,
        )
        return []
    chosen, _freed, covers = evict_plan(cache_entries(hub), need_bytes, pins)
    if not covers:
        return []
    removed: list[str] = []
    for e in chosen:
        d = hub / e.name
        try:
            shutil.rmtree(d)
        except OSError:
            continue  # raced with another evicter/download; leave the rest
        removed.append(e.repo_id)
    return removed
