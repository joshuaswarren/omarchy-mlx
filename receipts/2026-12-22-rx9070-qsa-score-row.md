# RX 9070: row-layout Qwen4 QSA scorer against the current kernel

`MLX_OMARCHY_INDEXER_SCORE_ROW=1` (`indexer_score_row.comp`) against the default
`indexer_score.comp`, bf16 keys. Kernel timing only: no model ran, so this says
nothing about tokens per second.

## Identity

- Source commit: `158d8161616152d80dcfa3bf28006e36b4ada891`
- Binary: `omarchy_indexer_select_tests`, aarch64, sha256
  `3d5d50dc3797540f4f05e5cd42bc9cccadcb12854a41c2e3424546ebf964eb6f`. Both arms are in this one binary.
- Host class: `m2max-aarch64-egpu`, kernel `7.3.0-2-20261110.1-lab-ARCH`
- Device: `AMD Radeon RX 9070 (RADV GFX1201)`, VBIOS `113-APM7606CL-103`
- Driver: Mesa RADV `26.3.1-arch1.3`
- Run by lane `worker-j1:w13`, 2026-12-22 17:49:29Z to 17:50:01Z. Load average 2.02 at the start.

## Command

```bash
export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/radeon_icd.json MLX_OMARCHY_ALLOW_NON_APPLE=1
bin="taskset -c 4-11 ./omarchy_indexer_select_tests"
$bin                                                             # correctness
INDEXER_SCORE_BENCH=1 MLX_OMARCHY_VRAM_ACTIVATIONS=1 $bin \
  -tc='row-layout indexer score ABBA timing'                     # three fresh processes
RADV_DEBUG=shaders,shaderstats,nocache $bin \
  -tc='row-layout indexer scores are bit-identical to the per-thread kernel'
```

## Correctness

7 of 7 test cases, 170 of 170 assertions. The two kernels gave the same bits in every case, and
again at each benchmark shape. Every timed run asserted which kernel the trace recorded.

## Timing

H=4, D=128, one block per 4 tokens, every block visible. Each process: one discarded run per arm,
then 12 A B B A rounds, 24 samples per arm. A sample is the wall time of 32 calls in one eval,
divided by 32, so it includes a share of submission. Values are medians in microseconds.

| Rows (S) | Keys (kv_len) | Process | Current p10 / median / p90 | Row p10 / median / p90 | Speedup |
|---:|---:|---:|---:|---:|---:|
| 1 | 8,192 | 1 | 22.6 / 23.7 / 27.5 | 7.9 / 8.7 / 9.2 | 2.74x |
| 1 | 8,192 | 2 | 26.9 / 29.6 / 41.9 | 6.6 / 8.3 / 9.6 | 3.58x |
| 1 | 8,192 | 3 | 24.5 / 41.3 / 59.3 | 7.9 / 9.2 / 11.3 | 4.48x |
| 1 | 32,768 | 1 | 114.4 / 128.6 / 138.2 | 11.6 / 12.4 / 12.8 | 10.38x |
| 1 | 32,768 | 2 | 133.0 / 137.0 / 143.9 | 9.1 / 11.8 / 17.7 | 11.62x |
| 1 | 32,768 | 3 | 103.1 / 106.3 / 109.5 | 11.0 / 12.3 / 14.2 | 8.67x |
| 1 | 262,144 | 1 | 3995 / 4136 / 4151 | 150 / 183 / 206 | 22.65x |
| 1 | 262,144 | 2 | 3993 / 4095 / 4122 | 141 / 144 / 152 | 28.39x |
| 1 | 262,144 | 3 | 3988 / 4153 / 4182 | 144 / 182 / 198 | 22.87x |
| 64 | 8,192 | 1 | 462 / 738 / 880 | 39 / 79 / 158 | 9.34x |
| 64 | 8,192 | 2 | 637 / 656 / 1012 | 55 / 56 / 169 | 11.78x |
| 64 | 8,192 | 3 | 469 / 653 / 791 | 40 / 64 / 111 | 10.13x |
| 64 | 32,768 | 1 | 5791 / 6109 / 7190 | 233 / 298 / 680 | 20.47x |
| 64 | 32,768 | 2 | 5338 / 6094 / 7099 | 199 / 306 / 734 | 19.92x |
| 64 | 32,768 | 3 | 5396 / 6110 / 6963 | 199 / 286 / 614 | 21.33x |

The slowest p90 of the row kernel is below the fastest p10 of the current kernel at every shape.
Clocks and temperature were not recorded.

## What the driver compiled (bf16)

| | Current | Row |
|---|---|---|
| Query, per dimension | one `buffer_load_b32` per head and thread | scalar: 4 `s_buffer_load_b256` per 8 dimensions, shared by the subgroup |
| Keys | one `buffer_load_u16` per dimension and head | 4 `buffer_load_b32` per 8 dimensions, once for 4 heads |
| Vector loads per block | 1024 | 64 |
| LDS | 0 | 0 |

The loads above account for a 16x drop. How much of the time comes from scalar registers and how
much from fewer key loads was not measured separately.

## Recovery

Five processes opened the device in turn, and all finished. Card memory in use was 111,443,968 B
before and 86,261,760 B after.

## Raw logs

Kept on the benchmark host with a `SHA256SUMS` file, under
`~/.local/share/apple-silicon-lab/artifacts/worker-j1/rx9070-qsa-row-abba/`. Prefix
`worker-j1-wb294-`:

- `bench1.log` `c6aa2429d2e037a428292fb284ba967d1baad8223c45a07e5c54f1489570f3ba`
- `bench2.log` `0a3ff4349190862728e51bfa7557cc1b8d7bfc3a559e72b657b19b6300548308`
- `bench3.log` `15ede21574b2d694f226b1da5e32f7531947c887ec15151ce34b8328ba688bf2`
- `tests.log` `c3b60911993fe3e4e8adf79a519d3e04ee13b2a14a995759084dd56249d29534`
- `isa.log` `c303b247157a67f1c9b3b88af5eac0f36b3d8e9d5a6a0360429e1f99eb7656f0`
