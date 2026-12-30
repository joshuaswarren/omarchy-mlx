"""Offline regression tests for reclaimable bytes in HF-style caches."""

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "serve"))
from mlx_omarchy_serve import warm_cache  # noqa: E402

BLOB_SIZE = 4096


def write_weights(path, *, mtime):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\0" * BLOB_SIZE)
    os.utime(path, (mtime, mtime))
    return path


@pytest.fixture
def snapshot_cache(tmp_path):
    hub = tmp_path / "hub"
    repo = hub / "models--org--snapshots"
    write_weights(repo / "blobs" / "weights", mtime=200)
    for revision in ("first", "second"):
        snapshot = repo / "snapshots" / revision
        snapshot.mkdir(parents=True)
        (snapshot / "weights.safetensors").symlink_to("../../blobs/weights")
    return hub, repo


def test_count_blob_once_across_snapshot_revisions(snapshot_cache):
    hub, _ = snapshot_cache
    [entry] = warm_cache.cache_entries(hub)
    assert entry.size_bytes == BLOB_SIZE
    assert entry.mtime == 200


def test_do_not_evict_when_only_double_counted_bytes_would_fit(snapshot_cache, tmp_path):
    hub, repo = snapshot_cache
    pins = tmp_path / "pins"
    assert warm_cache.evict_lru(hub, BLOB_SIZE + 1, pins) == []
    assert (repo / "snapshots" / "second" / "weights.safetensors").is_file()
    assert warm_cache.evict_lru(hub, BLOB_SIZE, pins) == ["org/snapshots"]
    assert not repo.exists()


def test_skip_symlinked_model_directory(tmp_path):
    hub = tmp_path / "hub"
    hub.mkdir()
    outside = write_weights(tmp_path / "outside" / "weights", mtime=100)
    (hub / "models--org--linked").symlink_to(outside.parent, target_is_directory=True)
    assert warm_cache.cache_entries(hub) == []


@pytest.mark.parametrize("link_kind", ["symbolic", "hard"])
def test_skip_link_only_cache_even_if_another_repo_can_cover(tmp_path, link_kind):
    hub = tmp_path / "hub"
    outside = write_weights(tmp_path / "shared-weights", mtime=100)
    alias = hub / "models--org--alias" / "weights"
    alias.parent.mkdir(parents=True)
    if link_kind == "symbolic":
        alias.symlink_to(outside)
    else:
        alias.hardlink_to(outside)
    own_weights = write_weights(hub / "models--org--owned" / "weights", mtime=300)
    assert warm_cache.evict_lru(hub, BLOB_SIZE, tmp_path / "pins") == ["org/owned"]
    assert not own_weights.parent.exists()
    assert alias.samefile(outside)
