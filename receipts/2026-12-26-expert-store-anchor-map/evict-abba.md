# ExpertStore eviction: live anchor map vs per-eviction rescan

`get_many` inserts each missed expert pair and, while over `cache_bytes`, calls
`_evict_one` — which rebuilt the per-group anchor set by scanning the whole
cache and then scanned again for the first unprotected key: O(cache) per
eviction, repeated for every insert of a miss burst.

The change keeps one `grp -> (score, key)` anchor map live across the burst:
computed lazily on the first eviction, updated O(1) on each insert, repaired by
`_evict_one` only in the rare case the all-protected `popitem` fallback removes
a group's anchor. `anchors[grp]` always maps to a live key or is absent, so the
victim choice is byte-identical to the per-call rescan. Anchor protection
off (`anchor_per_layer <= 0` or no recorded accesses) leaves the map empty —
gated on `_protecting()`, not map truthiness, so a drained map under enabled
protection still re-anchors on insert.

## Bench

`evict_abba.py` — deterministic skewed traffic (rotating hot window, 64
experts x 8 groups), tiny fixed reads so only the Python eviction bookkeeping
is timed. Arms alternate A B B A; cache contents, counters and outputs must be
identical every rep or the run fails. Jarvis 6-core, numpy 2.4.6, mlx stubbed.

```
cache=256 pairs, 120 calls x 24 wanted, 12 reps, seed 7
  rescan median   188.85 ms  min   161.68 ms
  live   median    49.63 ms  min    42.20 ms
  speedup 3.81x

cache=128 pairs, 120 calls x 24 wanted, 12 reps
  rescan median   162.84 ms
  live   median    42.30 ms
  speedup 3.85x
```

Cache-size sweep (6 reps): 64 pairs 1.87x, 128 3.31x, 256 4.20x, 512 0.88x.
At 512 the whole 512-key space fits — 88 misses, ~0 evictions — so there is
nothing to speed up and the delta is the per-insert `_protecting()` check plus
noise. The win exists exactly where the cache is under pressure, which is the
state ExpertStore exists for: real MoE keyspaces (groups x experts) are far
larger than any byte budget.
