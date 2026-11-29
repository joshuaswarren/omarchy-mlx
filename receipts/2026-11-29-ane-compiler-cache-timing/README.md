# ANE compiler cache: warm vs cold program load timing (R99)

Measures what the content-addressed compiled-bundle cache
(`overlay/tools/coreml/compiled_cache.py`) costs and saves on ANE
program load: a cold load (cache miss — produce + hash + publish +
verify) vs a warm load (cache hit — re-verify the stored entry).

Status: host-only measurement, no ANE device touched. The compiler
cache is host-side code; every number below is from real production
code paths on real program bytes. MEASURED = timed on this host;
INFERENCE = read from source, not timed.

## Provenance

- Repo: `joshuaswarren/omarchy-mlx` @ `2a19059ebddf1175df1533321ff11220b6fe72ed`
- Harness: `receipts/2026-11-29-ane-compiler-cache-timing/tools/compiler_cache_timing.py`
- Raw samples: `receipts/2026-11-29-ane-compiler-cache-timing/results.json`
- Host: x86_64 Linux build host (identifier withheld), kernel `7.0.14-30-pve`,
  Python 3.11.2, 16 cores, NVMe disk. Load1 during runs: see `results.json`
  (per-sample, range 24.45–26.17 — a shared build host; medians reported).
- Bundle inputs:
  - `h13-explicit-chain-add-mul` package (35 KB, two programs):
    `overlay/tests/omarchy/ane/fixtures/h13-explicit-chain-add-mul`
    (`program-0.anec` `9a6a6a9a…`, `program-1.anec` `62595e4a…`,
    `manifest.json` `5a9d3605…`, `source.json` `29369f23…`).
  - Parakeet whole-encoder bundle (458 MB, one program, 13,701 TDs):
    `program-0.anec` `13c7442315…` (the hardware-proven container) +
    `manifest.json` `08769793f8…` (byte-identical to the bundle the
    `7c64d9a` wheel receipt pinned).

## Method

Two legs through the production call chain:

1. **Package leg** — `cached_bundle()` (the worker-facing wrapper in
   `bundle_cache.py`) on the 35 KB package. Cold = fresh cache root per
   rep: `h13_package_to_bundle.adapt` runs, the bundle is hashed,
   `cache.json` written, atomically renamed, re-verified. Warm = same
   root: `_verify_entry` re-hashes the stored bundle and returns it.
2. **Encoder leg** — `CompiledCache.get_or_create` on the 458 MB bundle
   with the production key axes from `build_whole_encoder_bundle.py`
   and a producer that writes the byte-identical bundle contents. The
   archived `encoder.hwx` (`020428fca…`) is not on this host, so the
   producer stage writes the verified container directly instead of
   converting — the cache's own work (write + SHA-256 + publish +
   verify vs verify alone) is identical either way.
3. **`warm_fadvise`** — a warm hit after `POSIX_FADV_DONTNEED` on the
   stored bundle, i.e. a warm compiler cache with a cold page cache.

## Results (median ms; n and ranges in results.json)

| Program | Cold (miss) | Warm (hit) | Warm, cold page cache |
|---|---:|---:|---:|
| `h13-explicit-chain-add-mul` (35 KB) | 4.19 | 1.38 | 1.37 |
| `parakeet-encoder-whole` (458 MB) | 1483.29 | 293.90 | 337.39 |

## Findings

1. **A warm hit is not free — it re-hashes the whole stored bundle**
   (MEASURED). `_verify_entry` SHA-256s every artifact on every
   `get_or_create`, so warm-load time is O(bundle bytes): 1.38 ms at
   35 KB → 293.90 ms at 458 MB on this host (~1.56 GB/s single-stream
   `hashlib` SHA-256). There is no size-independent fast path.
2. **Cold adds the produce+publish work on top of two full hash
   passes** (MEASURED): 1483 ms at 458 MB ≈ write (~0.5 GB) + hash +
   atomic rename + verify-hash. For the 35 KB package the cold side
   also runs the real adapter (`h13_package_to_bundle.adapt`): 4.19 ms
   total, ~2.8 ms of which is adaptation.
3. **The verify pass is CPU-bound, not disk-bound** (MEASURED):
   dropping the page cache under a warm entry costs +43 ms at 458 MB
   (+15%) on this host's NVMe — the re-hash dominates.
4. **On the whole-encoder path a "warm" invocation still pays the
   conversion** (INFERENCE). `build_whole_encoder_bundle.py` hashes the
   hwx and runs `hwxv2-to-anec` unconditionally *before*
   `get_or_create`; the cache only dedups publish+verify. The
   `cached_bundle` wrapper does skip adaptation on hit (measured —
   `adapter.adapt` runs inside `produce`, which only runs on miss).
   The conversion itself is unmeasured here (hwx absent).
5. **End-to-end context** (from prior receipts): the worker's
   device-side open of this same 458 MB bundle costs ~870 ms per new
   process on T6001 (omarchy-ane `receipts/2026-10-03-ane-cold-start`:
   ~435 ms seal + ~352 ms `__ane_init`), and a warm submit is not
   slower than a cold one. The compiler-cache hit measured here is a
   *separate* ~300 ms that the produce-side pays once per cache key,
   not per process open.

## Bottom line

At the encoder's real 458 MB scale on this host: **cold load ≈ 1.48 s,
warm load ≈ 0.29 s through the compiler cache** — the cache saves the
produce+publish half of the work, and its remaining warm cost is the
integrity re-hash, which grows linearly with program size.
