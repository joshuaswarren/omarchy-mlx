# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Offline coverage for the bounded 128 MiB SLRU slab pool policy."""

import importlib.util
import pathlib
import sys
import unittest

REPO = pathlib.Path(__file__).resolve().parent.parent
_SPEC = importlib.util.spec_from_file_location(
    "_omarchy_gpu_slab_pool_under_test",
    REPO / "overlay" / "python" / "mlx" / "_omarchy_gpu_slab_pool.py")
_mod = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _mod
_SPEC.loader.exec_module(_mod)

S = _mod.SlabPoolState
E = _mod.SlabEntry
LIMIT = _mod.SLAB_POOL_LIMIT_BYTES
MiB = 1024 * 1024


def slab(name, mib):
    return E(name, mib * MiB)


class TestBoundsAndValidation(unittest.TestCase):
    def test_limit_is_128_mib(self):
        self.assertEqual(128 * MiB, LIMIT)

    def test_protected_share_is_half(self):
        self.assertEqual(64 * MiB, _mod.protected_limit())
        self.assertEqual(32 * MiB, _mod.protected_limit(64 * MiB))

    def test_entries_are_validated(self):
        state = S()
        for bad in (E("", 1), E("x", 0), E("x", -1), E("x", 1.5),
                    E("x", True), "not-an-entry"):
            with self.assertRaises(ValueError):
                _mod.admit_slab(state, bad)

    def test_limit_is_validated(self):
        state = S()
        for bad in (0, -1, 1.5, True):
            with self.assertRaises(ValueError):
                _mod.evict_for(state, slab("a", 1), bad)

    def test_segment_names_are_validated(self):
        state = S()
        with self.assertRaises(ValueError):
            state.segment("bogus")


class TestAdmission(unittest.TestCase):
    def test_fresh_pool_admits_without_eviction(self):
        state = S()
        plan = _mod.admit_slab(state, slab("a", 32))
        self.assertEqual((), plan.evicted)
        self.assertEqual([slab("a", 32)], state.probationary)
        self.assertEqual(32 * MiB, state.used())

    def test_pool_never_exceeds_the_bound(self):
        state = S()
        for name in ("a", "b", "c"):
            _mod.admit_slab(state, slab(name, 60))
        self.assertLessEqual(state.used(), LIMIT)
        # 60+60 fits the pool; the third admission evicts the head (a), then
        # b and c share the pool at 120 MiB.
        self.assertEqual(120 * MiB, state.used())
        self.assertEqual(["b", "c"], [e.name for e in state.probationary])

    def test_larger_than_pool_is_refused_not_flushed(self):
        state = S()
        _mod.admit_slab(state, slab("a", 100))
        with self.assertRaises(_mod.PoolRefusalError) as ctx:
            _mod.admit_slab(state, slab("huge", 129))
        self.assertIn("bounded at", str(ctx.exception))
        self.assertEqual([slab("a", 100)], state.probationary)


class TestPromotion(unittest.TestCase):
    def test_probationary_hit_promotes(self):
        state = S()
        _mod.admit_slab(state, slab("a", 32))
        self.assertEqual("protected", _mod.hit_slab(state, "a"))
        self.assertEqual([], state.probationary)
        self.assertEqual([slab("a", 32)], state.protected)

    def test_unknown_hit_is_a_miss_not_an_error(self):
        state = S()
        self.assertIsNone(_mod.hit_slab(state, "ghost"))

    def test_promotion_respects_the_protected_cap(self):
        state = S()
        _mod.admit_slab(state, slab("a", 40))
        _mod.admit_slab(state, slab("b", 40))
        self.assertEqual("protected", _mod.hit_slab(state, "a"))
        # Promoting b(40) would put 80 MiB in a 64 MiB segment: a(40), the
        # protected LRU tail, demotes back to probationary.
        self.assertEqual("protected", _mod.hit_slab(state, "b"))
        self.assertEqual(["b"], [e.name for e in state.protected])
        self.assertEqual(["a"], [e.name for e in state.probationary])

    def test_promotion_demotes_protected_lru_tail(self):
        state = S()
        _mod.admit_slab(state, slab("a", 30))
        _mod.admit_slab(state, slab("b", 30))
        _mod.hit_slab(state, "a")
        _mod.hit_slab(state, "b")   # both protected: 60 <= 64 MiB cap
        _mod.admit_slab(state, slab("c", 30))
        self.assertEqual("protected", _mod.hit_slab(state, "c"))
        # b+c = 60 fits; a(30) is demoted to the probationary head.
        self.assertEqual(["b", "c"], [e.name for e in state.protected])
        self.assertEqual(["a"], [e.name for e in state.probationary])

    def test_protected_hit_refreshes_recency(self):
        state = S()
        _mod.admit_slab(state, slab("a", 30))
        _mod.admit_slab(state, slab("b", 30))
        _mod.hit_slab(state, "a")
        _mod.hit_slab(state, "b")
        _mod.hit_slab(state, "a")   # refresh: b is now the protected LRU tail
        self.assertEqual(["b", "a"], [e.name for e in state.protected])
        _mod.admit_slab(state, slab("c", 30))
        plan = _mod.evict_for(state, slab("d", 60))
        # Promoting d(60) demotes protected head b to probationary's recent
        # end; the untouched probationary head (c, then b) is the victim.
        self.assertIn(plan.evicted[0].name, ("b", "c"))


class TestEvictionOrder(unittest.TestCase):
    def test_probationary_lru_leaves_first(self):
        state = S()
        _mod.admit_slab(state, slab("old", 60))
        _mod.admit_slab(state, slab("new", 60))
        plan = _mod.admit_slab(state, slab("next", 60))
        self.assertEqual(("old",), tuple(e.name for e in plan.evicted))
        self.assertEqual(60 * MiB, plan.freed_bytes)
        self.assertEqual(52 * MiB, plan.required_bytes)
        names = [e.name for e in state.probationary]
        self.assertIn("next", names)

    def test_promoted_slabs_outlive_unpromoted_ones(self):
        state = S()
        _mod.admit_slab(state, slab("hot", 60))
        _mod.admit_slab(state, slab("cold", 60))
        _mod.hit_slab(state, "hot")
        # hot(60) protected; cold(60) probationary head is the victim for next.
        plan = _mod.evict_for(state, slab("next", 60))
        self.assertEqual(("cold",), tuple(e.name for e in plan.evicted))
        self.assertIn("hot", [e.name for e in state.protected])
        _mod.admit_slab(state, slab("next", 40))
        self.assertIn("hot", [e.name for e in state.protected])

    def test_plan_is_all_or_nothing(self):
        state = S()
        _mod.admit_slab(state, slab("a", 120))
        plan = _mod.evict_for(state, slab("big", 100))
        self.assertTrue(plan.feasible)
        self.assertEqual(("a",), tuple(e.name for e in plan.evicted))
        # Not feasible: nothing can make a 129 MiB slab fit under the bound.
        with self.assertRaises(_mod.PoolRefusalError):
            _mod.evict_for(state, slab("impossible", 129))

    def test_doomed_admission_leaves_pool_untouched(self):
        state = S()
        _mod.admit_slab(state, slab("a", 60))
        with self.assertRaises(_mod.PoolRefusalError):
            _mod.admit_slab(state, slab("huge", 200))
        self.assertEqual([slab("a", 60)], state.probationary)
        self.assertEqual(60 * MiB, state.used())

    def test_refused_readmission_keeps_the_old_slab_exactly(self):
        # w71: admit a(10), b(20), then re-admit a at 200 MiB. The refusal
        # used to leave only b in the pool - a's old 10 MiB entry was popped
        # before evict_for refused. The pool must be byte- and
        # position-identical after the refusal.
        state = S()
        _mod.admit_slab(state, slab("a", 10))
        _mod.admit_slab(state, slab("b", 20))
        before = [(e.name, e.size_bytes) for e in state.probationary]
        with self.assertRaises(_mod.PoolRefusalError):
            _mod.admit_slab(state, slab("a", 200))
        self.assertEqual(before, [(e.name, e.size_bytes)
                                  for e in state.probationary])
        self.assertIn(slab("a", 10 * MiB), state.probationary)
        self.assertIn(slab("b", 20 * MiB), state.probationary)

    def test_readmitting_a_name_replaces_not_duplicates(self):
        state = S()
        _mod.admit_slab(state, slab("model", 60))
        _mod.admit_slab(state, slab("model", 60))
        self.assertEqual(60 * MiB, state.used())
        self.assertEqual(["model"], [e.name for e in state.probationary])

    def test_oversized_hit_stays_probationary_and_cap_holds(self):
        state = S()
        _mod.admit_slab(state, slab("big", 100))   # > 64 MiB protected cap
        _mod.admit_slab(state, slab("small", 20))
        # The hit must not demote the whole protected segment and then
        # break the cap: it refreshes probationary recency instead.
        self.assertEqual("probationary", _mod.hit_slab(state, "big"))
        self.assertLessEqual(
            sum(e.size_bytes for e in state.protected), _mod.protected_limit())
        self.assertEqual(["small", "big"],
                         [e.name for e in state.probationary])

    def test_eviction_head_is_untouched_probationary_even_with_big_slabs(self):
        state = S()
        _mod.admit_slab(state, slab("big", 100))
        _mod.admit_slab(state, slab("small", 20))
        _mod.hit_slab(state, "big")       # oversized: probationary refresh
        plan = _mod.evict_for(state, slab("new", 40))
        # required = 120 + 40 - 128 = 32; the head is small(20), then big.
        self.assertEqual(("small", "big"),
                         tuple(e.name for e in plan.evicted))
        self.assertEqual(120 * MiB, plan.freed_bytes)
        self.assertEqual(32 * MiB, plan.required_bytes)


if __name__ == "__main__":
    unittest.main()
