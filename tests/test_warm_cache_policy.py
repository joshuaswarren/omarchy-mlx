"""Warm-cache eviction policy: scan, LRU plan, pins, execute, serve gate."""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "serve"))

from mlx_omarchy_serve import budget, warm_cache  # noqa: E402
from mlx_omarchy_serve import __main__ as serve_main  # noqa: E402

GiB = 1024**3


def make_model(hub: Path, repo: str, size: int, mtime: float) -> Path:
    d = hub / ("models--" + repo.replace("/", "--"))
    d.mkdir(parents=True)
    f = d / "weights.safetensors"
    f.write_bytes(b"\0" * size)
    os.utime(f, (mtime, mtime))
    return d


class CacheScanTest(unittest.TestCase):
    def test_entries_scan_size_recency_and_ids(self):
        with tempfile.TemporaryDirectory() as td:
            hub = Path(td)
            make_model(hub, "org/a", 2000, 100.0)
            make_model(hub, "org/b", 1000, 300.0)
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
        plan, freed, covers = warm_cache.evict_plan(self.entries(), 7, set())
        self.assertEqual([e.repo_id for e in plan], ["o/old", "o/mid"])
        self.assertEqual(freed, 10)
        self.assertTrue(covers)

    def test_pinned_are_never_selected(self):
        plan, _f, covers = warm_cache.evict_plan(self.entries(), 7, {"o/old"})
        self.assertEqual([e.repo_id for e in plan], ["o/mid", "o/new"])
        self.assertTrue(covers)

    def test_unsatisfiable_plan_does_not_cover(self):
        plan, freed, covers = warm_cache.evict_plan(self.entries(), 99, {"o/old"})
        self.assertEqual([e.repo_id for e in plan], ["o/mid", "o/new"])
        self.assertEqual(freed, 10)
        self.assertFalse(covers)

    def test_pin_matches_by_id_and_dir_name(self):
        e = warm_cache.CacheEntry("models--o--old", "o/old", 5, 100.0)
        self.assertTrue(warm_cache.pin_matches(e, {"o/old"}))
        self.assertTrue(warm_cache.pin_matches(e, {"models--o--old"}))
        self.assertFalse(warm_cache.pin_matches(e, {"o/other"}))


class ExecuteTest(unittest.TestCase):
    def test_evict_lru_all_or_nothing_and_pins(self):
        with tempfile.TemporaryDirectory() as td:
            hub = Path(td, "hub")
            hub.mkdir()
            d_old = make_model(hub, "org/old", 2, 100.0)
            d_new = make_model(hub, "org/new", 2, 300.0)
            pins = Path(td, "pins")
            pins.write_text("# keep the daily driver\norg/old\n")
            # need cannot be covered (old pinned): nothing deleted
            self.assertEqual(warm_cache.evict_lru(hub, 99, pins), [])
            self.assertTrue(d_old.exists() and d_new.exists())
            # need coverable: only the unpinned LRU entry goes
            removed = warm_cache.evict_lru(hub, 1, pins)
            self.assertEqual(removed, ["org/new"])
            self.assertFalse(d_new.exists())
            self.assertTrue(d_old.exists())

    def test_protected_repos_are_never_candidates(self):
        with tempfile.TemporaryDirectory() as td:
            hub = Path(td, "hub")
            hub.mkdir()
            d_old = make_model(hub, "org/old", 2, 100.0)
            d_new = make_model(hub, "org/new", 2, 300.0)
            removed = warm_cache.evict_lru(hub, 1, Path(td, "absent-pins"),
                                           protected={"org/new"})
            self.assertEqual(removed, ["org/old"])  # the protected one stays
            self.assertFalse(d_old.exists())
            self.assertTrue(d_new.exists())

    def test_unreadable_pin_policy_never_plans_eviction(self):
        def dangling(path):
            path.symlink_to(path.with_name("absent-target"))

        for name, setup in (
            ("directory", lambda p: p.mkdir()),
            ("invalid UTF-8", lambda p: p.write_bytes(b"org/old\n\xff")),
            ("dangling symlink", dangling),
        ):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as td:
                hub = Path(td, "hub")
                old = make_model(hub, "org/old", 2, 100.0)
                new = make_model(hub, "org/new", 2, 300.0)
                pins = Path(td, "pins")
                setup(pins)
                with mock.patch.object(warm_cache, "cache_entries", wraps=warm_cache.cache_entries) as scan, \
                     self.assertLogs(warm_cache.__name__, level="WARNING") as logs:
                    self.assertEqual(warm_cache.evict_lru(hub, 1, pins), [])
                scan.assert_not_called()
                self.assertIn("cannot read pins", logs.output[0])
                self.assertTrue(old.is_dir() and new.is_dir())

    def test_permission_error_does_not_discard_pins(self):
        with tempfile.TemporaryDirectory() as td:
            hub = Path(td, "hub")
            old = make_model(hub, "org/old", 2, 100.0)
            pins = Path(td, "pins")
            pins.write_text("org/old\n", encoding="utf-8")
            with mock.patch.object(Path, "read_text", side_effect=PermissionError("unreadable")), \
                 self.assertLogs(warm_cache.__name__, level="WARNING"):
                self.assertEqual(warm_cache.evict_lru(hub, 1, pins), [])
            self.assertTrue(old.is_dir())

    def test_readable_symlink_pins_still_protect_models(self):
        with tempfile.TemporaryDirectory() as td:
            hub = Path(td, "hub")
            old = make_model(hub, "org/old", 2, 100.0)
            new = make_model(hub, "org/new", 2, 300.0)
            target = Path(td, "policy")
            target.write_text("org/old\n", encoding="utf-8")
            pins = Path(td, "pins")
            pins.symlink_to(target)
            self.assertEqual(warm_cache.evict_lru(hub, 1, pins), ["org/new"])
            self.assertTrue(old.is_dir())
            self.assertFalse(new.exists())

    def test_pins_file_format(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td, "pins")
            p.write_text("org/a\n\n  org/b  \n# comment\n\n")
            self.assertEqual(warm_cache.read_pins(p), {"org/a", "org/b"})
        self.assertEqual(warm_cache.read_pins(Path("/nonexistent-pins")), set())


class GateTest(unittest.TestCase):
    """The cmd_serve seam: what may trigger eviction, and what may not."""

    def resolved_repo(self, repo="org/new"):
        return serve_main.resolve_target(repo, {"models": []})

    def gate(self, patches, resolved=None):
        r = resolved if resolved is not None else self.resolved_repo()
        return serve_main.warm_cache_gate(r, mock.Mock(fits=True), False, self.home)

    def setUp(self):
        self.home = Path(tempfile.mkdtemp())

    def tearDown(self):
        import shutil
        shutil.rmtree(self.home, ignore_errors=True)

    def test_memory_refusal_never_evicts(self):
        admission = mock.Mock(fits=False)
        with mock.patch.object(warm_cache, "evict_lru") as ev:
            disk_ok, evicted = serve_main.warm_cache_gate(
                self.resolved_repo(), admission, False, self.home)
        self.assertEqual((disk_ok, evicted), (False, []))
        ev.assert_not_called()

    def test_local_path_never_evicts(self):
        local = Path(self.home, "local-model")
        local.mkdir()
        r = serve_main.resolve_target(str(local), {"models": []})
        with mock.patch.object(warm_cache, "evict_lru") as ev:
            disk_ok, evicted = serve_main.warm_cache_gate(
                r, mock.Mock(fits=True), False, self.home)
        self.assertEqual((disk_ok, evicted), (False, []))
        ev.assert_not_called()

    def test_covering_eviction_rechecks_disk(self):
        with mock.patch.object(serve_main, "hf_cache_dir",
                               return_value=self.home / "hub"), \
             mock.patch.object(serve_main, "disk_need_bytes", return_value=5), \
             mock.patch.object(budget, "load_reservations", return_value={}), \
             mock.patch.object(warm_cache, "evict_lru",
                               return_value=["o/big"]) as ev, \
             mock.patch.object(budget, "disk_check",
                               return_value=(True, 2 * GiB, str(self.home))):
            disk_ok, evicted = self.gate(None)
        self.assertTrue(disk_ok)
        self.assertEqual(evicted, ["o/big"])
        self.assertEqual(ev.call_args.kwargs["protected"], {"org/new"})

    def test_reservation_notes_become_protected(self):
        res = {"cli-launch-x": {"note": "CLI launch: org/live", "bytes": 1,
                                "state": "resident"}}
        with mock.patch.object(serve_main, "hf_cache_dir",
                               return_value=self.home / "hub"), \
             mock.patch.object(serve_main, "disk_need_bytes", return_value=5), \
             mock.patch.object(budget, "load_reservations", return_value=res), \
             mock.patch.object(warm_cache, "evict_lru",
                               return_value=["o/big"]) as ev, \
             mock.patch.object(budget, "disk_check",
                               return_value=(True, 2 * GiB, str(self.home))):
            self.gate(None)
        self.assertIn("org/live", ev.call_args.kwargs["protected"])

    def test_uncovered_plan_deletes_nothing_and_stays_refused(self):
        with mock.patch.object(serve_main, "hf_cache_dir",
                               return_value=self.home / "hub"), \
             mock.patch.object(serve_main, "disk_need_bytes", return_value=5), \
             mock.patch.object(budget, "load_reservations", return_value={}), \
             mock.patch.object(warm_cache, "evict_lru", return_value=[]) as ev, \
             mock.patch.object(budget, "disk_check") as chk:
            disk_ok, evicted = self.gate(None)
        self.assertFalse(disk_ok)
        self.assertEqual(evicted, [])
        ev.assert_called_once()
        chk.assert_not_called()  # nothing removed -> no recheck needed

    def test_unreadable_pin_policy_keeps_the_disk_refusal(self):
        hub = self.home / "hub"
        old = make_model(hub, "org/old", 5, 100.0)
        warm_cache.pins_path(self.home).mkdir()
        with mock.patch.object(serve_main, "hf_cache_dir", return_value=hub), \
             mock.patch.object(serve_main, "disk_need_bytes", return_value=5), \
             mock.patch.object(budget, "load_reservations", return_value={}), \
             mock.patch.object(budget, "disk_check") as recheck, \
             self.assertLogs(warm_cache.__name__, level="WARNING"):
            self.assertEqual(self.gate(None), (False, []))
        recheck.assert_not_called()
        self.assertTrue(old.is_dir())

    def test_unreadable_reservations_fail_closed(self):
        with tempfile.TemporaryDirectory() as td:
            r = self.resolved_repo()
            with mock.patch.object(serve_main, "hf_cache_dir",
                                   return_value=Path(td, "hub")), \
                 mock.patch.object(budget, "load_reservations",
                                   side_effect=budget.BudgetError("unreadable")), \
                 mock.patch.object(warm_cache, "evict_lru") as ev:
                disk_ok, evicted = serve_main.warm_cache_gate(
                    r, mock.Mock(fits=True), False, Path(td))
            self.assertEqual((disk_ok, evicted), (False, []))
            ev.assert_not_called()


if __name__ == "__main__":
    unittest.main()
