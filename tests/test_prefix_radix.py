"""PrefixRadixIndex (omarchy_mlx/prefix_radix.py): salted multi-tenant
longest-prefix matching and zero-copy KV block reuse.

- longest-match semantics on shared headers, splits, and mid-edge walks
- tenant_salt / model / loop_depth isolation: each namespace walks only
  its own tree
- zero-copy: the stored block tuple comes back by identity, never rebuilt
- parity with the flat-dict NaivePrefixIndex baseline on a random workload
- the radix path scales with prefix length, not with stored entries

Pure Python: no mlx import, no GPU, no weights.
"""
import random
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from omarchy_mlx.prefix_radix import NaivePrefixIndex, PrefixRadixIndex

T_A = ("model-x", 0, "salt-a")
T_B = ("model-x", 0, "salt-b")
T_D = ("model-x", 1, "salt-a")
T_M = ("model-y", 0, "salt-a")


def test_benchmark_uses_one_search_and_only_reusable_blocks():
    from types import SimpleNamespace
    from unittest.mock import Mock

    from omarchy_mlx.dory2 import kv_key
    from scripts.bench_prefix_radix import trie_lookup

    trie = Mock()
    trie.get.return_value = ("block",)
    for exact, shorter in (([1, 2, 3], [1, 2]), (None, [1, 2]), (None, None)):
        trie.reset_mock()
        trie.search.return_value = SimpleNamespace(
            exact=exact, shorter=shorter, longer=[1, 2, 3, 4])
        result = trie_lookup(trie, T_A, [1, 2, 3])
        trie.search.assert_called_once_with(kv_key(*T_A), [1, 2, 3])
        prefix = exact or shorter
        if prefix:
            assert result == (len(prefix), ("block",))
            trie.get.assert_called_once_with(kv_key(*T_A), prefix)
        else:
            assert result == (0, None)
            trie.get.assert_not_called()


def test_longest_match_picks_the_deepest_stored_prefix():
    idx = PrefixRadixIndex()
    idx.store(*T_A, [10, 20, 30, 40], ("blk1",))
    idx.store(*T_A, [10, 20, 55], ("blk2",))
    idx.store(*T_A, [10, 20, 30, 40, 50, 60], ("blk3",))
    m = idx.longest_match(*T_A, [10, 20, 30, 40, 50, 60, 70])
    assert (m.reusable_tokens, m.blocks) == (6, ("blk3",))
    m = idx.longest_match(*T_A, [10, 20, 30, 40])
    assert (m.reusable_tokens, m.blocks) == (4, ("blk1",))
    m = idx.longest_match(*T_A, [10, 20, 55, 99])
    assert (m.reusable_tokens, m.blocks) == (3, ("blk2",))


def test_a_shared_walk_with_no_block_boundary_reuses_nothing():
    idx = PrefixRadixIndex()
    idx.store(*T_A, [10, 20, 30, 40], ("blk1",))
    idx.store(*T_A, [10, 20, 55], ("blk2",))
    m = idx.longest_match(*T_A, [10, 20, 30, 41])
    # tokens [10,20,30] are genuinely shared, but no stored key ends there -
    # blocks cover whole stored sequences, so nothing is reusable.
    assert (m.matched_tokens, m.reusable_tokens, m.blocks) == (3, 0, None)


def test_miss_and_empty_tree():
    idx = PrefixRadixIndex()
    assert idx.longest_match(*T_A, [1, 2]).blocks is None
    idx.store(*T_A, [1, 2, 3], ("b",))
    m = idx.longest_match(*T_A, [9, 9])
    assert (m.matched_tokens, m.blocks) == (0, None)


def test_tenant_salt_isolates_prefixes():
    idx = PrefixRadixIndex()
    idx.store(*T_A, [10, 20, 30], ("a-blocks",))
    idx.store(*T_B, [10, 20, 30], ("b-blocks",))
    assert idx.longest_match(*T_A, [10, 20, 30, 99]).blocks == ("a-blocks",)
    assert idx.longest_match(*T_B, [10, 20, 30, 99]).blocks == ("b-blocks",)


def test_loop_depth_and_model_isolate_prefixes():
    idx = PrefixRadixIndex()
    idx.store(*T_A, [10, 20, 30], ("a-blocks",))
    for t in (T_D, T_M):
        m = idx.longest_match(*t, [10, 20, 30, 99])
        assert m.blocks is None and m.reusable_tokens == 0


def test_zero_copy_blocks_come_back_by_identity():
    idx = PrefixRadixIndex()
    blocks = ("kv-layer-0", "kv-layer-1")
    idx.store(*T_A, [1, 2, 3], blocks)
    m = idx.longest_match(*T_A, [1, 2, 3, 4])
    assert m.blocks is blocks          # the stored tuple itself, not a copy


def test_restorage_overwrites_without_double_counting():
    idx = PrefixRadixIndex()
    idx.store(*T_A, [1, 2, 3], ("old",))
    idx.store(*T_A, [1, 2, 3], ("new",))
    assert len(idx) == 1
    assert idx.longest_match(*T_A, [1, 2, 3]).blocks == ("new",)


def test_edge_splits_preserve_every_stored_key():
    idx = PrefixRadixIndex()
    seqs = ([1, 2, 3, 4, 5], [1, 2, 3], [1, 2, 3, 4, 9], [1, 7], [8])
    for i, s in enumerate(seqs):
        idx.store(*T_A, s, (f"blk{i}",))
    for i, s in enumerate(seqs):
        m = idx.longest_match(*T_A, s)
        assert m.blocks == (f"blk{i}",) and m.reusable_tokens == len(s)
    # a longer query over a split edge still finds the deep key
    m = idx.longest_match(*T_A, [1, 2, 3, 4, 5, 6])
    assert (m.reusable_tokens, m.blocks) == (5, ("blk0",))


def test_drop_namespace_leaves_other_tenants_alone():
    idx = PrefixRadixIndex()
    idx.store(*T_A, [1, 2], ("a",))
    idx.store(*T_B, [1, 2], ("b",))
    idx.drop_namespace(*T_A)
    assert len(idx) == 1
    assert idx.longest_match(*T_A, [1, 2]).blocks is None
    assert idx.longest_match(*T_B, [1, 2]).blocks == ("b",)


def test_match_batch_matches_per_prompt():
    idx = PrefixRadixIndex()
    idx.store(*T_A, [1, 2, 3], ("b",))
    out = idx.match_batch(*T_A, [[1, 2, 3, 4], [9], [1, 2, 3]])
    assert [m.blocks for m in out] == [("b",), None, ("b",)]


def test_parity_with_the_naive_baseline_on_a_random_workload():
    rng = random.Random(7)
    naive, radix = NaivePrefixIndex(), PrefixRadixIndex()
    headers = [[rng.randrange(1000) for _ in range(64)] for _ in range(4)]
    stored = []
    for i in range(400):
        t = ("m", 0, f"salt-{i % 4}")
        toks = headers[i % 4] + [rng.randrange(1000) for _ in range(32)]
        stored.append((t, toks))
        blocks = (f"b{i}",)
        naive.store(*t, toks, blocks)
        radix.store(*t, toks, blocks)
    for i in range(500):
        t, toks = stored[rng.randrange(len(stored))]
        q = toks + [rng.randrange(1000) for _ in range(rng.randrange(0, 20))]
        a = naive.longest_match(*t, q)
        b = radix.longest_match(*t, q)
        assert a.reusable_tokens == b.reusable_tokens
        assert a.blocks == b.blocks


def test_radix_lookup_cost_is_independent_of_entry_count():
    # At 20k stored entries the flat-dict scan costs hundreds of times more
    # per lookup than the trie walk; a small smoke at 2k entries keeps the
    # test fast while still separating the two orders of growth.
    rng = random.Random(3)
    radix, naive = PrefixRadixIndex(), NaivePrefixIndex()
    header = [rng.randrange(50257) for _ in range(128)]
    for i in range(2000):
        toks = header + [rng.randrange(50257) for _ in range(32)]
        radix.store(*T_A, toks, (i,))
        naive.store(*T_A, toks, (i,))
    queries = [header + [rng.randrange(50257) for _ in range(16)]
               for _ in range(200)]

    def us_per_lookup(index):
        t0 = time.perf_counter_ns()
        for q in queries:
            index.longest_match(*T_A, q)
        return (time.perf_counter_ns() - t0) / len(queries) / 1000

    radix_us = us_per_lookup(radix)
    naive_us = us_per_lookup(naive)
    # ordering only - absolute ratios live in scripts/bench_prefix_radix.py
    # (~330x at 20k entries); a small smoke run just proves the trie walk
    # does not pay the flat scan's per-entry cost.
    assert radix_us < naive_us / 2, (radix_us, naive_us)


def test_inputs_must_be_real_token_sequences_and_blocks():
    idx = PrefixRadixIndex()
    with pytest.raises(ValueError):
        idx.store(*T_A, [], ("b",))
    with pytest.raises(ValueError):
        idx.store(*T_A, [1, "x"], ("b",))
    with pytest.raises(ValueError):
        idx.store(*T_A, [1], [])
    with pytest.raises(ValueError):
        idx.longest_match(*T_A, [])
