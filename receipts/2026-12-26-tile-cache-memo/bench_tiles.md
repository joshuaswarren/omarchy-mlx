# tile-cache + device-label memoization -- ABBA receipt

`scripts/omarchy_prefill_sdpa.py` (copied into `mlx_lm/` by the patch
series): the opt-in chunked-SDPA route calls `resolve_tiles` on every
eligible attention call -- every layer of every prefill step once the score
buffer clears `CHUNK_MIN_BYTES` (a 32K prompt at prefill_step 512 on a
60-layer model is ~3800 calls). Each call read and `json.loads`'d the
per-device tile cache file, and `tile_key` re-queried `mx.device_info()`
through `_device_label`.

## Change

- `load_tile_cache` keys the parsed JSON on (path, mtime_ns, ctime_ns,
  ino, size): a call now stats the file (~1us) instead of open+read+parse
  (~70us). ino/ctime join the stamp because a same-size rewrite inside a
  coarse mtime tick would otherwise serve stale data. A rewrite by
  `record_tile` or an external autotune bumps the stamp, so the next call
  re-reads -- missing, rewritten, unparsable and deleted files behave
  exactly as before.
- `_device_label` memoizes through a module global: the device name cannot
  change inside a process, so the driver query runs once. A failed query
  returns "unknown" without pinning it, so the next call retries.

## Parity

- `test_load_tile_cache_memo_follows_rewrite` pins missing/created/
  rewritten/unparsable/deleted transitions to the old return values.
- `test_resolve_tiles_precedence` (existing: record then resolve) passes --
  the stamp change invalidates correctly.
- The bench re-asserts identical tile pairs every rep, including one
  mid-run cache rewrite.

## ABBA (200 calls/rep, 9 reps, x86 Linux host, software Vulkan)

| arm                  | median per call |
|----------------------|-----------------|
| per-call file IO     | 69.3 us         |
| memoized             | 33.1 us         |
| **speedup**          | **2.09x**       |

~36us saved per call; on a 32K chunked prefill (~3800 calls) that is
~140 ms of host time, plus one driver query per call for `_device_label`
(not measurable on this host -- no mlx).

## Reproduce

```
python3 receipts/2026-12-26-tile-cache-memo/bench_tiles.py
```
