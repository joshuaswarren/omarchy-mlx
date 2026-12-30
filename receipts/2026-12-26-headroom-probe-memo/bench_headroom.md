# headroom backend-probe memoization -- ABBA receipt

`_omarchy_prefill_headroom_bytes` (added by
`patches/mlx-lm-prefill-step-memory.patch`, both series) probes
`importlib.metadata.version("mlx-omarchy")` on every call to decide
whether the memory ladder applies. That call builds the installed-
distribution index by walking sys.path metadata; it costs ~150 us warm on
this lean host and tens of ms on populated serve environments (3.8 ms
cold here with only ~22 dists installed). The probe runs once in the
`generate_step` keyword argument and again in `_omarchy_rechoose_step`
(mlx-lm-kv-presize.patch) at the prefill->decode boundary, so every
request pays the scan twice; the inkling2 dflash2/loopahead/mtp generate
loops pay it once each.

## Change

- New `_omarchy_backend_packaged()` helper probes once per process into a
  module-level `_OMARCHY_BACKEND_PACKAGED` sentinel. The answer cannot
  change inside a process, so the second and later headroom calls skip
  the scan.
- The exception list mirrors the caller's (PackageNotFoundError, KeyError,
  TypeError, ValueError, AttributeError) so every probe failure still
  resolves to the same `headroom_bytes() -> None` contract; exceptions
  outside that list propagate exactly as before (and are not cached).
- `mx.device_info()` and `mx.get_active_memory()` stay live: the heap
  reading must follow allocations, only the dist presence is memoized.
- Both twin copies updated (0.31.3 + 0.32) and the declared-divergence
  hashes re-pinned in `patches/mlx-lm-twin-sync.json`.

## Parity

- `test_backend_probe_runs_once_per_process`: counting `version()` stub,
  two headroom calls, one probe, identical return.
- `test_backend_probe_caches_the_absent_answer_too`: same for the
  PackageNotFoundError path.
- All pre-existing headroom tests pass unchanged (heap-source selection,
  discrete-heap device_local_memory, None cases, HK_SYSMEM/proc bypass).
- Real-wheel apply verified: `patch --fuzz=0` of prefill-step-memory +
  fence-step-cap onto pristine mlx-lm 0.31.3 and 0.32.0 wheels, both
  clean (the fence patch's context requires two blank lines after
  `_omarchy_prefill_step`; the helper sits after them).

## ABBA (50 calls/rep, 11 reps, test host, stub mx)

| arm                        | median per call |
|----------------------------|-----------------|
| per-call dist scan, absent | 143.4 us        |
| memoized, absent           | 0.4 us          |
| per-call scan, installed   | 149.7 us        |
| memoized, installed        | 1.0 us          |
| **speedup**                | **157x-319x**   |

Cold-process probe (first call, real scan): 3.8 ms on this host; tens of
ms where hundreds of distributions are installed. Net saving per request:
2x the scan (~0.3 ms here, ~8-60 ms on a populated env).
