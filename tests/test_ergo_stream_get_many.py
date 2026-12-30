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

elif scenario == "protected_anchor_eviction":
    store._freq = {}
    store._recency = {}
    store._recency_seq = 0
    store.anchor_per_layer = 1
    store.anchor_protections = 0
    store.cache_bytes = 2 * sum(a.nbytes for a in store._read(1, "fc1", 3))
    store.get_many(1, [("fc1", 3)])
    store.get_many(1, [("fc2", 3), ("fc1", 3), ("fc1", 1), ("fc2", 1)])
    assert list(store.cache) == [(1, "fc1", 1), (1, "fc2", 1)], list(store.cache)

elif scenario == "anchor_burst":
    # Live-anchor eviction (get_many keeps `anchors` across its burst) must pick
    # exactly the same victims as the per-call rescan it replaced: two stores run
    # the same traffic and must end byte-for-byte identical, counters included.
    def clone_store():
        s = ExpertStore.__new__(ExpertStore)
        s.path = store.path
        s.weight_map = dict(store.weight_map)
        s.cache = OrderedDict()
        s.held = 0
        s.hits = s.misses = s.read_bytes = 0
        s._files = {}
        s._pool = None
        s._tensor = store._tensor
        s._read = store._read
        s._io = None
        s.cache_bytes = store.cache_bytes
        s._freq = {}
        s._recency = {}
        s._recency_seq = 0
        s.anchor_per_layer = 1
        s.anchor_protections = 0
        return s

    pair_bytes = (store._read(0, "fc1", 0)[0].nbytes + store._read(0, "fc1", 0)[1].nbytes)
    live, rescan = clone_store(), clone_store()
    for s in (live, rescan):
        s.cache_bytes = 6 * pair_bytes
    # The rescan arm recomputes anchors inside every eviction — the algorithm
    # the live map replaced — by ignoring the caller-supplied map.
    rescan._evict_one = lambda anchors=None: ExpertStore._evict_one(rescan)

    script = [
        (3, [("fc1", e) for e in range(8)]),
        (3, [("fc2", e) for e in range(6)]),
        (3, [("fc1", 5), ("fc1", 6)] + [("fc2", e) for e in range(6, 10)]
            + [("fc1", e) for e in range(8, 12)]),
        (7, [("fc1", e) for e in range(10)]),
        (3, [("fc1", 5), ("fc2", 9)] + [("fc1", e) for e in range(12, 18)]),
    ]
    outs = {}
    for tag, s in (("live", live), ("rescan", rescan)):
        outs[tag] = [s.get_many(layer, wanted) for layer, wanted in script]
    for a, b in zip(*outs.values()):
        assert all(np.array_equal(x, y) for pa, pb in zip(a, b) for x, y in zip(pa, pb))
    assert list(live.cache) == list(rescan.cache), (
        list(live.cache), list(rescan.cache))
    for attr in ("held", "hits", "misses", "anchor_protections"):
        assert getattr(live, attr) == getattr(rescan, attr), (
            attr, getattr(live, attr), getattr(rescan, attr))
    # Invariant pin: a live map maintained through eviction+insert equals the
    # fresh recompute at every step.
    probe = clone_store()
    probe.cache_bytes = 4 * pair_bytes
    probe.get_many(2, [("fc1", e) for e in range(6)])
    anchors = probe._anchors()
    probe._evict_one(anchors)
    assert anchors == probe._anchors()
    key = (2, "fc1", 99)
    probe.cache[key] = probe._read(2, "fc1", 99)
    score = probe._anchor_score(key)
    if key[:2] not in anchors or score > anchors[key[:2]][0]:
        anchors[key[:2]] = (score, key)
    assert anchors == probe._anchors()

    # Edge twins: protection disabled (anchor_per_layer=0) must stay a pure
    # LRU — inserts may not fabricate anchors the rescan arm never had; and
    # cap = 1 pair forces every insert to drain its group's anchor through
    # the popitem fallback, so the live map must re-anchor on the next insert.
    for apl, cap in ((0, 6 * pair_bytes), (1, pair_bytes)):
        arms = [clone_store(), clone_store()]
        for s in arms:
            s.anchor_per_layer = apl
            s.cache_bytes = cap
        arms[1]._evict_one = lambda anchors=None: ExpertStore._evict_one(arms[1])
        for s in arms:
            for layer, wanted in script:
                s.get_many(layer, wanted)
        assert list(arms[0].cache) == list(arms[1].cache), (
            apl, list(arms[0].cache), list(arms[1].cache))
        assert arms[0].anchor_protections == arms[1].anchor_protections
        assert arms[0].held == arms[1].held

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

    def test_live_anchor_map_matches_per_eviction_rescan(self):
        self._scenario("anchor_burst")

    def test_live_anchor_map_repairs_evicted_protected_key(self):
        self._scenario("protected_anchor_eviction")


if __name__ == "__main__":
    unittest.main()
