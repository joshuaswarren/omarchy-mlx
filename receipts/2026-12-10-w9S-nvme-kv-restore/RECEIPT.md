# Local-NVMe KV-restore read paths: batched pread vs O_DIRECT vs io_uring

Does an O_DIRECT or io_uring restore shim beat the batched-buffered pread that
`patches/mlx-io-read-batches.patch` (#1832) already gives `ParallelFileReader`,
for the MFlashKV/SSD-tier shape (many 2–64 MiB chunk files, read once each)?

**Answer on this host: no.** The batched buffered pread pool is the best cold
and warm path. O_DIRECT on OpenZFS serializes device reads without readahead
aggregation and loses 2.5–6.7× cold; io_uring does not beat the thread pool.

- Host: x86_64 PVE container on a shared multi-device NVMe ZFS pool
  (OpenZFS 2.4.4-pve1), kernel 7.0.14-32-pve, 16 vCPU
- Source commit: `w9s/nvme-kv-restore-bench` (receipt dir)
- Dataset: 64 × 16 MiB PRNG-filled chunk files (1 GiB; PRNG because ZFS
  compresses zero blocks — a zero dataset would fabricate read rates)
- Cold-pass method: 40 GiB of fresh PRNG writes between legs evicts the
  dataset from the 34 GiB ARC cap; `demand_data_misses` deltas printed per leg

## Byte-integrity contract (the test)

`bench_kv_restore --selftest`: all five read paths over the same 32 MiB set
return the **identical sampled fold** — serial pread, pooled batched pread,
pooled O_DIRECT, io_uring buffered, io_uring+O_DIRECT:

```
serial=3ade0cad334012a1 batched=3ade0cad334012a1 odirect=3ade0cad334012a1
uring=3ade0cad334012a1 uring-odirect=3ade0cad334012a1 -> PASS
```

Run 3× clean (`receipt-run.log`). The sampled fold mixes offset+length with
every-4KiB words — it catches misplacement, short reads, and stale buffers,
which are the failure modes that matter for a restore shim.

## Numbers (1 GiB restore, `receipt-run.log`)

Cold (ARC-evicted, one pass per mode):

| mode | GB/s | restore ms |
|---|---|---|
| serial pread | 1.28 | 839 |
| batched pread pool (8w, #1832 shape) | **3.28** / 6.26† | **327** / 172† |
| io_uring QD=64 buffered | 2.57 | 418 |
| pooled O_DIRECT | 1.31 / 0.93† | 819 / 1153† |
| io_uring QD=64 + O_DIRECT | 1.20 | 892 |

† second cold observation — shared pool, noisy; ranking is stable.

Warm (ARC-resident medians, noisy shared pool): batched ~6–16, uring ~10–16,
odirect ~4–18, uring-odirect ~5–16 GB/s.

## The ARC-consult proof

Reading the fully ARC-resident 1 GiB dataset with `O_DIRECT` produced
**36,253 `demand_data_hits` vs 281 misses** — on OpenZFS 2.4.4, O_DIRECT reads
still look up ARC and serve from it. O_DIRECT on this filesystem is not a
page-cache bypass; it only skips ARC *insertion* for blocks that miss. The
18 GB/s "odirect" numbers seen pre-eviction were ARC reads, not device reads.

## Interpretation for MFlashKV restore

- Keep the #1832 batched buffered pread for restore. ZFS readahead+aggregation
  over demand misses is what wins the cold pass (3.3–6.3 GB/s vs ~1.2 serial
  and ~1.0–1.3 direct).
- io_uring's syscall batching adds nothing over a pread pool at 1 MiB pieces —
  the pool already saturates the device path ZFS exposes.
- The one argument for O_DIRECT — not polluting ARC with single-use KV bytes —
  costs 2.5×+ on this filesystem and can be had cheaper with
  `posix_fadvise(DONTNEED)` after the read if it ever matters. Not worth it.
- Cross-filesystem caution: this verdict is ZFS-specific. On plain ext4/xfs,
  O_DIRECT and io_uring could rank differently; the harness is the cheap way
  to find out on a given host (`run.sh`, ~4 min).

## Artifacts

`bench_kv_restore.cpp` (self-contained, no deps beyond `<linux/io_uring.h>`),
`run.sh` (build + selftest + churn protocol + warm legs), `receipt-run.log`,
`provenance.json`.
