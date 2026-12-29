# InclusiveExpertCache eviction: live anchor maps vs per-eviction rescan

`_evict_one_host_locked` / `_evict_one_gpu_locked` called
`_protected_anchors_locked`, which ran `_layer_anchor_locked` once per
distinct layer in the table — and each of those scans the whole table:
**O(layers x cache) per eviction**, repeated for every miss insert while the
tier is full (`while len(table) >= slots`).

The change keeps two `layer -> (score, key)` anchor maps live
(`_host_anchors`, `_gpu_anchors`):

- `_record_access_locked` and the host/gpu insert paths update O(1) — scores
  only grow (freq and recency are monotonic), so an incumbent loses only to a
  strictly better score.
- `_drop_anchor_locked` rescans a single layer's members only when the
  evicted key was itself the anchor — reachable only via the all-protected
  LRU fallback, which the victim scan never produces.
- `_note_anchor_locked` gates on `anchor_per_layer > 0`, table membership,
  and non-empty layer freq — so disabled protection stays pure LRU and a
  prefetched-but-never-accessed key cannot fabricate an anchor.
- `assert_invariants` now re-derives each layer's anchor with the kept
  reference rescan (`_scan_layer_anchor_locked`) and asserts equality — every
  existing invariant check verifies the maps for free.

## Bench

`bench_lumi_anchors.py` — deterministic skewed traffic (rotating hot window),
real `AlignedExpertPack` built in a tempdir, twin caches per rep, arms
alternate A B B A. Resident keys, eviction counters and fetch outputs must be
identical every rep or the run fails. Jarvis 6-core, numpy only (mlx stubbed
by the `try:` import path — cache code paths are mlx-free with a host-copy
uploader).

```
layers=16 experts=256 gpu=64 host=512, 200 calls x 16 wanted, 10 reps
  rescan median  1393.69 ms
  live   median   223.31 ms
  speedup 6.24x

layers=8 experts=128 gpu=48 host=256, 200 calls x 12 wanted, 8 reps
  rescan 422.74 ms -> live 133.28 ms  = 3.17x
```

The win grows with the table sizes and miss rate — exactly the regime the
three-tier cache exists for (real MoE keyspaces: 60+ layers x 128 experts
under a fixed byte budget).
