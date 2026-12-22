"""Warm-cache eviction policy: scan, LRU plan, pins, execute."""

import os
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "serve"))

from mlx_omarchy_serve import warm_cache  # noqa: E402


def make_model(hub: Path, repo: str, gib: float, mtime: float) -> Path:
    d = hub / ("models--" + repo.replace("/", "--"))
    d.mkdir(parents=True)
    f = d / "weights.safetensors"
    f.write_bytes(b"\0" * int(gib * 1000))  # small stand-in; sizes are bytes
    os.utime(f, (mtime, mtime))
    return d


class CacheScanTest(unittest.TestCase):
    def test_entries_scan_size_recency_and_ids(self):
        with tempfile.TemporaryDirectory() as td:
            hub = Path(td)
            make_model(hub, "org/a", 2.0, 100.0)
            make_model(hub, "org/b", 1.0, 300.0)
            (hub / "not-a-model").mkdir()
            es = {e.repo_id: e for e in warm_cache.cache_entries(hub)}
            self.assertEqual(set(es), {"org/a", "org/b"})
            self.assertEqual(es["org/a"].size_bytes, 2000)
            self.assertEqual(es["org/b"].mtime, 300.0)

    def test_missing_hub_is_empty(self):
        self.assertEqual(warm_cache.cache_entries(Path("/nonexistent-hub")), [])


class PlanTest(unittest.TestCase):
    def entries(self):
        return [
            warm_cache.CacheEntry("models--o--old", "o/old", 5, 100.0),
            warm_cache.CacheEntry("models--o--mid", "o/mid", 5, 200.0),
            warm_cache.CacheEntry("models--o--new", "o/new", 5, 300.0),
        ]

    def test_lru_order_and_early_stop(self):
        plan, freed = warm_cache.evict_plan(self.entries(), 7, set())
        self.assertEqual([e.repo_id for e in plan], ["o/old", "o/mid"])
        self.assertEqual(freed, 10)

    def test_pinned_are_never_selected(self):
        plan, freed = warm_cache.evict_plan(self.entries(), 7, {"o/old"})
        self.assertEqual([e.repo_id for e in plan], ["o/mid", "o/new"])
        self.assertEqual(freed, 10)

    def test_unsatisfiable_selects_all_evictable(self):
        plan, freed = warm_cache.evict_plan(self.entries(), 99, {"o/old"})
        self.assertEqual([e.repo_id for e in plan], ["o/mid", "o/new"])
        self.assertEqual(freed, 10)


class ExecuteTest(unittest.TestCase):
    def test_evict_lru_removes_only_selected_and_respects_pins(self):
        with tempfile.TemporaryDirectory() as td:
            hub = Path(td, "hub")
            hub.mkdir()
            d_old = make_model(hub, "org/old", 2.0, 100.0)
            d_new = make_model(hub, "org/new", 2.0, 300.0)
            pins = Path(td, "pins")
            pins.write_text("# keep the daily driver\norg/old\n")
            removed = warm_cache.evict_lru(hub, 1, pins)
            self.assertEqual(removed, ["org/new"])
            self.assertFalse(d_new.exists())
            self.assertTrue(d_old.exists())

    def test_pins_file_format(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td, "pins")
            p.write_text("org/a\n\n  org/b  \n# comment\n\n")
            self.assertEqual(warm_cache.read_pins(p), {"org/a", "org/b"})
        self.assertEqual(warm_cache.read_pins(Path("/nonexistent-pins")), set())


if __name__ == "__main__":
    unittest.main()
