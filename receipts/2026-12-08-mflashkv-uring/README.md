# 2026-12-08: MFlashKV Linux io_uring expert reads ported into omarchy-mlx (#10579)

## Change

- `omarchy_mlx/mflashkv_io.py`: the verified omarchy-cluster IoBatch reader
  (receipts/2026-12-07-uring-expert-reads, `omarchy_cluster/iobatch.py`) ported
  into omarchy-mlx. One session io_uring, reads split into 1 MiB chunks, O_DIRECT
  on Linux when the filesystem allows it, buffers pooled by size and registered
  once (sparse fixed-buffer table), `ExpertReader.read_slices()` as the one
  caller interface with a parallel-`os.pread` fallback that raises on short
  reads exactly like the ring path.
- `serve/mlx_omarchy_ergo/stream.py`: `ExpertStore` creates one session
  `ExpertReader` and reads miss chunks through `read_slices()`; default-on when
  `mflashkv_io.available()` (Linux + liburing + io_uring allowed), OMARCHY_EXPERT_IO=0
  forces the pread pool. The old pread-pool path is unchanged as the fallback.

## Why

Joshua (#10579): "It's only in cluster? There was no way to put this in omarchy
mlx?" — the verified cluster reader was reusable; the streamed-expert path is
the same shape (many 5-17 MiB safetensors slice reads per step).

## Verification

- Unit tests `tests/test_mflashkv_io.py`: 8/8 on the 16-inch M1 Max (Aurora
  Linux, liburing 2.x, io_uring enabled — ring path), 8 run / 5 ring-skipped on
  the x86-64 lab host without liburing (pread fallback path). One real bug the
  fallback tests caught: short reads at EOF did not raise on the pread path;
  fixed to match the ring path's contract.
- Matched before/after bench (`scripts/mflashkv_read_bench.py`, same ABBA
  methodology as the cluster receipt; both arms through `read_slices()`), on
  the 16-inch M1 Max (Aurora Linux):
  - The production Ergo shard on a network-filesystem share (12.9 GB): MEDIAN pread x4 281 MB/s vs
    uring pooled 291 MB/s (n=10 rounds each), +3.6%. O_DIRECT does not apply
    on NFS; the ring reads buffered there.
  - Local NVMe (a 3.8 GB release shard):
    MEDIAN pread x4 5966 MB/s vs uring pooled 4092 MB/s (n=12), -31% — the
    Python per-chunk submit + copy-out cost dominates at local-NVMe speed for
    this read size. NOT a win; recorded as-is. The cluster receipt's wins were
    on cold multi-GB layer files with depth-64 queues; a tuned variant
    (bigger chunks, batched submit, mmap views instead of bytes copies) is
    follow-up work before calling local-NVMe streaming a win.
- Default-on is per the order; the -31% local-NVMe result means the env
  kill-switch (OMARCHY_EXPERT_IO=0) matters and is documented.

## Not run

- A full streamed Ergo decode before/after on the 16-inch (the shard path is
  NFS there; decode-rate comparison is CI/w7Z territory).

## Per-file selection (wFQ review)

`ExpertReader` picks the ring per file via statfs: reads on a network
filesystem (NFS magic 0x6969 in the known set) take the ring — the arm the
bench measured winning on the share — and local block devices keep preads, so
default-on never regresses a local read. A 12/12 suite pass on the 16-inch
(including "a local file must use the pread threads even on a ring host") and
8-run/5-skipped on the no-liburing x86-64 host.

## Wiring smoke

A minimal two-tensor safetensors fixture through the wired `ExpertStore.get_many`/
`_read`: byte-exact on the pread path (an x86-64 host without liburing) and on the
ring path (the 16-inch M1 Max), and ring vs force_pread produce identical bytes.
