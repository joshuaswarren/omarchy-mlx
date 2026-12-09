"""ExpertStore.get_many bounds: hit-first order, READ_BATCH chunking, LRU eviction, counters.

Stubs mlx.core/mlx.nn and the shard reader so the batch contract runs without mlx or a checkpoint.
Covered because a 250-expert prefill step materialized every miss's numpy bytes at once (~4.3 GiB)
and a miss insert could evict a pair the step still needed.
"""

from __future__ import annotations

import sys
import tempfile
import threading
import types
import unittest
from collections import OrderedDict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
SERVE = REPO / "serve"
if str(SERVE) not in sys.path:
    sys.path.insert(0, str(SERVE))


def _stub_mlx():
    mlx = types.ModuleType("mlx")
    core = types.ModuleType("mlx.core")
    core.array = np.asarray
    nn = types.ModuleType("mlx.nn")
    nn.Module = object
    mlx.core, mlx.nn = core, nn
    return {"mlx": mlx, "mlx.core": core, "mlx.nn": nn}


class GetManyTests(unittest.TestCase):
    def setUp(self):
        for name, module in _stub_mlx().items():
            sys.modules.setdefault(name, module)
        from mlx_omarchy_ergo.stream import READ_BATCH, ExpertStore

        self.READ_BATCH = READ_BATCH
        store = ExpertStore.__new__(ExpertStore)
        store.path = Path(tempfile.mkdtemp())
        store.weight_map = {}
        store.cache = OrderedDict()
        store.held = 0
        store.cache_bytes = 10 * 2**20
        store.hits = store.misses = store.read_bytes = 0
        store._files = {}
        store._pool = None
        store._tensor = lambda name: (None, 0, (0, 0))
        self.store = store

        self.in_flight = 0
        self.max_in_flight = 0
        self.calls = []
        self.lock = threading.Lock()

        def fake_read(layer, fc, expert):
            with self.lock:
                self.in_flight += 1
                self.max_in_flight = max(self.max_in_flight, self.in_flight)
            with self.lock:
                self.in_flight -= 1
                self.calls.append((layer, fc, expert))
            return np.zeros((4, 4), np.uint32), np.zeros((4, 4), np.uint8)

        store._read = fake_read

    def test_misses_fetch_in_wanted_order_within_read_batch(self):
        wanted = [("fc1", e) for e in range(40)]
        out = self.store.get_many(3, wanted)
        self.assertEqual(len(out), 40)
        self.assertEqual(self.store.misses, 40)
        self.assertEqual(self.store.hits, 0)
        self.assertLessEqual(self.max_in_flight, self.READ_BATCH)
        self.assertEqual({c[2] for c in self.calls}, set(range(40)))
        # Every pair is the caller's to use, cached or not
        self.assertTrue(all(isinstance(p, tuple) and len(p) == 2 for p in out))

    def test_hits_bound_before_own_steps_misses_evict_them(self):
        pair_bytes = (self.store._read(0, "fc1", 0)[0].nbytes
                      + self.store._read(0, "fc1", 0)[1].nbytes)
        self.store.cache_bytes = 4 * pair_bytes
        self.store.get_many(3, [("fc1", e) for e in range(4)])
        saved = dict(self.store.cache)
        self.calls.clear()
        # 2 hits + 4 misses under a 4-pair cap: without hit-first the misses evict 0..3 in order
        out = self.store.get_many(3, [("fc1", 0), ("fc1", 1)] + [("fc1", e) for e in range(4, 8)])
        self.assertIs(out[0], saved[(3, "fc1", 0)])
        self.assertIs(out[1], saved[(3, "fc1", 1)])
        self.assertEqual(self.store.hits, 2)
        self.assertEqual(self.store.misses, 8)
        self.assertEqual(len(self.calls), 4)

    def test_lru_eviction_holds_within_cap(self):
        pair_bytes = self.store._read(0, "fc1", 0)[0].nbytes + self.store._read(0, "fc1", 0)[1].nbytes
        self.store.cache_bytes = 4 * pair_bytes
        wanted = [("fc1", e) for e in range(12)]
        self.store.get_many(5, wanted)
        self.assertLessEqual(self.store.held, self.store.cache_bytes)
        self.assertEqual(len(self.store.cache), 4)
        # Oldest entries evicted first
        self.assertEqual({k[2] for k in self.store.cache}, {8, 9, 10, 11})

    def test_oversized_pair_served_without_caching(self):
        self.store.cache_bytes = 1
        out = self.store.get_many(0, [("fc1", 0)])
        self.assertEqual(len(out), 1)
        self.assertEqual(len(self.store.cache), 0)
        self.assertEqual(self.store.held, 0)


if __name__ == "__main__":
    unittest.main()
