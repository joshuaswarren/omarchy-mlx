"""ExpertStore.get_many bounds: hit-first order, READ_BATCH chunking, LRU eviction, counters.

Runs in a clean subprocess: the stubbed mlx/sys.modules must never touch the shared pytest
worker (a module-level stub collecting before real-mlx tests poisons their imports). Covered
because a 250-expert prefill step materialized every miss's numpy bytes at once (~4.3 GiB) and
a miss insert could evict a pair the step still needed.
"""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

SERVE = Path(__file__).resolve().parents[1] / "serve"

RUNNER = r'''
import sys, tempfile, threading, types
from collections import OrderedDict
from pathlib import Path
import numpy as np

sys.path.insert(0, sys.argv[1])
mlx = types.ModuleType("mlx")
core = types.ModuleType("mlx.core")
core.array = np.asarray
nn = types.ModuleType("mlx.nn")
nn.Module = object
mlx.core, mlx.nn = core, nn
sys.modules["mlx"], sys.modules["mlx.core"], sys.modules["mlx.nn"] = mlx, core, nn

from mlx_omarchy_ergo.stream import READ_BATCH, ExpertStore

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

state = {"in_flight": 0, "max_in_flight": 0, "calls": []}
lock = threading.Lock()

def fake_read(layer, fc, expert):
    with lock:
        state["in_flight"] += 1
        state["max_in_flight"] = max(state["max_in_flight"], state["in_flight"])
    with lock:
        state["in_flight"] -= 1
        state["calls"].append((layer, fc, expert))
    return np.zeros((4, 4), np.uint32), np.zeros((4, 4), np.uint8)

store._read = fake_read
scenario = sys.argv[2]

if scenario == "batch_order":
    wanted = [("fc1", e) for e in range(40)]
    events = []
    def seq_read(layer, fc, expert):
        with lock:
            events.append(("read", expert))
        return np.full((4, 4), expert, np.uint32), np.zeros((4, 4), np.uint8)
    store._read = seq_read
    orig = core.array
    def tracked_array(a):
        events.append(("convert",))
        return orig(a)
    core.array = tracked_array  # stream.py looks mx.array up at call time
    out = store.get_many(3, wanted)
    core.array = orig
    assert len(out) == 40, len(out)
    assert store.misses == 40 and store.hits == 0
    # pairs come back in request order across batches (each pair's weight codes its expert)
    assert [int(p[0][0, 0]) for p in out] == list(range(40))
    # batch k+1's reads start only after batch k's 16 pairs (32 arrays) are converted
    first_late_read = next(i for i, e in enumerate(events) if e[0] == "read" and e[1] >= READ_BATCH)
    converts_before = sum(1 for e in events[:first_late_read] if e[0] == "convert")
    assert converts_before == 2 * READ_BATCH, converts_before

elif scenario == "hit_first":
    pair_bytes = (store._read(0, "fc1", 0)[0].nbytes + store._read(0, "fc1", 0)[1].nbytes)
    store.cache_bytes = 4 * pair_bytes
    store.get_many(3, [("fc1", e) for e in range(4)])
    saved = dict(store.cache)
    state["calls"].clear()
    # 2 hits + 4 misses under a 4-pair cap: without hit-first the misses evict 0..3 in order
    out = store.get_many(3, [("fc1", 0), ("fc1", 1)] + [("fc1", e) for e in range(4, 8)])
    assert out[0] is saved[(3, "fc1", 0)], "step lost a hit to its own misses"
    assert out[1] is saved[(3, "fc1", 1)]
    assert store.hits == 2 and store.misses == 8
    assert len(state["calls"]) == 4

elif scenario == "eviction":
    pair_bytes = (store._read(0, "fc1", 0)[0].nbytes + store._read(0, "fc1", 0)[1].nbytes)
    store.cache_bytes = 4 * pair_bytes
    store.get_many(5, [("fc1", e) for e in range(12)])
    assert store.held <= store.cache_bytes, store.held
    assert len(store.cache) == 4
    assert {k[2] for k in store.cache} == {8, 9, 10, 11}

elif scenario == "oversized":
    store.cache_bytes = 1
    out = store.get_many(0, [("fc1", 0)])
    assert len(out) == 1
    assert len(store.cache) == 0 and store.held == 0

else:
    raise SystemExit(f"unknown scenario {scenario}")
print("ok")
'''


class GetManyTests(unittest.TestCase):
    def _scenario(self, name):
        r = subprocess.run(
            [sys.executable, "-c", RUNNER, str(SERVE), name],
            capture_output=True, text=True, timeout=120,
        )
        self.assertEqual(r.returncode, 0, r.stderr[-2000:] or r.stdout[-2000:])

    def test_misses_fetch_in_wanted_order_within_read_batch(self):
        self._scenario("batch_order")

    def test_hits_bound_before_own_steps_misses_evict_them(self):
        self._scenario("hit_first")

    def test_lru_eviction_holds_within_cap(self):
        self._scenario("eviction")

    def test_oversized_pair_served_without_caching(self):
        self._scenario("oversized")


if __name__ == "__main__":
    unittest.main()
