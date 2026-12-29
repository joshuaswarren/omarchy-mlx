# M5 Max MLX/NAX decode + prefill: 47.3 tok/s decode, 200/426 tok/s prefill on the installed release wheel, NAX prefill kernels verified

Date: 2026-12-27 (UTC).

- Harness: `scripts/bench_nax_decode_prefill.py` (commit
  `b7b85655274820d9c5f9a2a6cbf452a9c4c2b35b`, branch `cez/8d284b16`), driving
  `scripts/bench_decode.py` (pinned-length decode, EOS suppressed, prefill
  timed separately, provenance-gated) plus one traced probe pass per context
  that proves the NAX kernels from the backend's own dispatch trace.
- Host: `<m5-linux-host>` (placeholder; Apple M5 Max, G17C B1, 128 GB, 40-core GPU)
- Kernel: `Linux 7.3.0-k114c-ARCH-m5-3in1r2 #5 SMP PREEMPT_DYNAMIC aarch64 GNU/Linux` (uname with the hostname field dropped)
- Installed stack: `omarchy-mlx 0.7.56-1`, venv python 3.14,
  `mlx-omarchy 0.32.4.dev202612031906+9a89fad90` (wheel RECORD verified:
  `verified=match`, `libmlx.so=sha256:8b9cf42841721799`),
  `mlx-lm 0.31.3` carrying the `.omarchy-serve-patches` stamp (`series=patches`).
- Vulkan device: `Apple M5 Max (G17C B1)`, vendor `0x10005` device `0x6050`,
  device-local heap `63488 MiB`, API `1.4.370`
- Vulkan driver: `Mesa 27.0.0-devel (git-d3ab9bb2a0), Borealis`
  (`mesa-aurora`/`vulkan-aurora 1:27.0.0_devel.20261220.243657.d3ab9bb2a08-3`)
- ICD: `/usr/share/vulkan/icd.d/aurora_icd.aarch64.json` (system aurora
  manifest, selected with `VK_ICD_FILENAMES` +
  `MLX_OMARCHY_FOREIGN_ICD=<same path>`). Two facts force this on the
  installed release wheel: the packaged private ICD
  (`/usr/lib/omarchy-mlx/vulkan/libvulkan_asahi.so`, git `439dc032d7`)
  fails to load (`libdisplay-info.so.3: cannot open shared object file`), and
  the Dec-3 wheel's Honeykrisp manifest matcher predates the Dec-15
  `asahi_icd` -> `aurora_icd` rename, so it neither accepts the system
  manifest as Honeykrisp nor finds a working packaged fallback.
- Model: `mlx-community/Qwen4-35B-A3B-4bit`, snapshot
  `8f55c0174eea7d6ee46ccaefdc1b59b219800209` (affine 4-bit, group 64; all
  seven shards present; ids digests below pin the exact weights used).
- Env for the run: `VK_ICD_FILENAMES`/`MLX_OMARCHY_FOREIGN_ICD` as above,
  `MLX_DISABLE_COMPILE=1`, `MLX_OMARCHY_DEFER_TOKENS=0`, `HF_HUB_OFFLINE=1`.
  uclamp placement module absent from the temp harness copy: no clamp.

## Command

Run on the host from a temporary copy of five `scripts/` files under
`/tmp/naxbench` (removed after the run):

```sh
cd /tmp/naxbench && \
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/aurora_icd.aarch64.json \
MLX_OMARCHY_FOREIGN_ICD=/usr/share/vulkan/icd.d/aurora_icd.aarch64.json \
MLX_DISABLE_COMPILE=1 HF_HUB_OFFLINE=1 MLX_OMARCHY_DEFER_TOKENS=0 \
/usr/lib/omarchy-mlx/venv/bin/python scripts/bench_nax_decode_prefill.py \
  --model <snapshot>/8f55c0174eea7d6ee46ccaefdc1b59b219800209 \
  --ctx 128 512 --tokens 128 --reps 1 --require-nax \
  --probe-trace out/probe-trace.txt --out out/result.ndjson
```

Provenance line beside every number (from the run):

```text
provenance: mlx-omarchy 0.32.4.dev202612031906+9a89fad90 mx=0.32.4.dev202612031906+9a89fad90 verified=match harness=unknown core.cpython-314-aarch64-linux-gnu.so=sha256:394de24066e5d6d7 libmlx.so=sha256:8b9cf42841721799
```

The prompts are the harness's tiled transistor prompt (the same base
sentence `bench/macos/m3-macos-baseline.sh` pins); the tiler lands at 107 and
401 prompt tokens on this tokenizer, and each row reports the measured
count.

## Results

| ctx | prompt_tokens | decode tok/s | prefill tok/s | prefill s | ids sha256 (16) |
|---:|---:|---:|---:|---:|---|
| 128 | 107 | **47.31** | **200.44** | 0.534 | `3476b0832039ea64` |
| 512 | 401 | **46.18** | **425.72** | 0.942 | `664437215b9a8987` |

Raw rows: `result.ndjson` (one JSON line per context).

## Backend dispatch trace (NAX verification)

The probe pass runs one `stream_generate` under `MLX_OMARCHY_TRACE_DISPATCH=1`
with host markers around the load, prefill and decode windows; the
`[rtmod] DISPATCH kernel=<id>` lines are mapped through the *installed
wheel's own* `compute.h` (1001 kernels, 13 NAX). NAX dispatches per window:

| window | total dispatches | NAX dispatches | kernels |
|---|---:|---:|---|
| prefill (ctx 128) | 10,900 | **553** | `QmmPrefillCoopmat16NaxBF16` 514, `GatedDeltaPrefillCoopmat16NaxBF16` 30, `SdpaCausalFlashCoopmat16NaxBF16Hd256` 9 |
| prefill (ctx 512) | 12,928 | **553** | same three kernels |
| decode (128 tok) | 9,786 (76.5/step) | **0** | — (M=1 decode runs the GEMV kernels; the NAX tile kernels are prefill-shape gates) |

`probe-trace-kernels.txt` carries every traced NAX dispatch line with its
kernel name and the window markers; the harness ran with `--require-nax` and
exited 0.

## Comparison

Same machine, committed Linux references (2026-12-19 G17C receipts,
`Qwen4-35B-A3B-4bit`, dev wheel `0.33.0.dev20261219*` on Mesa
`git-d4ad4a4dce`): decode 48.19 tok/s base / 67.97 tok/s with the HC+MoE
fusion PRs (ctx 128), prefill 611.36 tok/s (ctx 128) and 1048.65 tok/s
(ctx 512). This run's installed release wheel (Dec-3 source, before the
HC/MoE fusion and NAX-prefill-default work) reads 47.31 tok/s decode and
200-426 tok/s prefill — the decode figure sits on the Dec-19 base row, and
the prefill figure sits below it because the release wheel predates the
prefill-side default-on work those receipts shipped.

macOS baseline anchors committed for this chip (community-data records
`42009a119fab`, macOS 27.0, mlx 0.32.3, 2026-10-02 and `8d9eb7ba597e`,
macOS 27.0.1, mlx 0.32.4, 2026-10-22; fp32 matmul probe n=256/512/1024,
median of 8):

| n | macOS 27.0.1 (8d9eb7ba) | macOS 27.0 (42009a11) | Linux this run | Linux / macOS 27.0.1 |
|---:|---:|---:|---:|---:|
| 256 | 0.262 ms, 0.128 TFLOPS | 0.235 ms, 0.143 TFLOPS | 0.184 ms, **0.183 TFLOPS** | 1.43x |
| 512 | 0.291 ms, 0.922 TFLOPS | 0.264 ms, 1.018 TFLOPS | 0.245 ms, **1.094 TFLOPS** | 1.19x |
| 1024 | 0.492 ms, 4.366 TFLOPS | 0.497 ms, 4.323 TFLOPS | 0.323 ms, **6.654 TFLOPS** | 1.52x |

The Linux matmul leg ran the collector's exact `BENCH_PROBE` snippet
(`matmul-anchor-run.txt`, same wheel provenance as the rows above). The macOS
records are collector rows from October builds; they are the macOS baseline
numbers committed for this chip today.

macOS decode/prefill cells for the same model come from
`bench/macos/m5-macos-baseline.sh` (same harness, same snapshot
`8f55c0174eea`, same tiled prompts): it pins this run's digests
(`3476b0832039ea64` / `664437215b9a8987`) as `EXPECT_DIGEST_*` and flags any
digest that differs from this Linux run.

## Timing and thermal procedure

Pinned 128-token decode with EOS suppressed, 4 untimed warmup tokens, greedy
(temp 0, seed 0), prefill timed separately and excluded from the decode
window; `MLX_OMARCHY_DEFER_TOKENS=0` pinned so deferred token yield cannot
shift decode tokens into prefill. One measurement per context. The host was
**not quiescent**: load average `2.65 3.01 2.87` at run start, `3.63 3.19
2.93` at the first row end and `5.27 3.68 3.10` at the second (co-resident
load spiked mid-run), with co-resident
GPU work — a resident SandRunes `llama-server` serving
`Qwen4-35B-A3B-AD-Q4_K_M` over Vulkan, a darkhorse `llama-server`
(`MAI-UI-8B.Q4_K_M`, `-ngl 999`) started six minutes before the run, the
GPU STT worker, the desktop compositor, and an `omarchy-cluster place`
invocation that started two minutes before the run. The decode and prefill
figures are therefore lower bounds for a quiet machine; the digest rows and
the NAX dispatch counts are exact regardless of load. No temperature
telemetry was sampled.

Post-run Vulkan device reopen: 2/2 fresh `mlx-omarchy-info` opens report
`Apple M5 Max (G17C B1)` / Borealis `d3ab9bb2a0`.

`SHA256SUMS` covers every file in this directory.
