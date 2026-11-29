# M6 (G18G) 2B decode submission-path attribution (DEC-22)

Date: 2026-11-28/29 (captures 2026-11-26 and 2026-11-29 UTC). Board: Apple
M6 (G18G B1), Linux kernel `7.1.12-aurora-m6usb-ARCH`, boot id
`9fabaf67-5597-420f-a1eb-1c1d0d62331b` (single boot for every run below).
Vulkan: Honeykrisp (Mesa) 26.1.4, Vulkan 1.4.335, ICD
`w8G-mesa-ioto/v2/libvulkan_asahi.so` (sha256 prefix `52d15269f796ae52`),
via `VK_DRIVER_FILES`. The driver module is the kernel's built-in
`g18_drm` path; no separate firmware file exists on the board to hash.

Model: Qwen3.8-2B mlx 4-bit
(`models--SiddhJagani--Qwen3.8-2B-mlx-4Bit`, snapshot
`0867d98bfb174b042d88461c0e7c97b86b34b381`, model.safetensors sha256
prefix `b0d5de688567bf4a`, 1,059,404,429 bytes). Greedy decode, temp 0,
128 generated tokens (16 warmup tokens on the timeline arms), single
stream.

Workloads measured:

| Arm | Wheel | Prompt | Rate | Purpose |
|---|---|---|---|---|
| W (claim point) | `0.32.4.dev202611131843+nocpu.pr328r419` | 20 tok | 7.02 tok/s untraced, 7.05 traced = 142.4 ms/tok | the DEC-22 claim point (ladder10 2B, `AGX3_TRANSCODE_CACHE=1`, `MLX_OMARCHY_BATCH_WORK=40000`, `MLX_DISABLE_COMPILE=1`, `MLX_OMARCHY_DEFER_TOKENS=0`); ids sha16 `be2ba4e61d2bcfc7` |
| X (current build) | runtime-b (`wAX-par53/m6-nogate`) + `MLX_OMARCHY_STEP_TIMELINE` | 20 tok | 3.81-3.84 tok/s = 262.5 ms/tok | the full five-bucket split; ids match the W arm |
| Y (long context) | runtime-b + timeline + fence tracepoints | 512 tok | 2.26 traced / 3.45 untraced tok/s | the prefill-heavy point; shows the same shape at larger KV |

The DEC-22 claim (6.7 tok/s = 149 ms/tok) is the `AGX3_TRANSCODE_CACHE=0`
arm of the same ladder; the `=1` reruns here land at 7.02-7.05 tok/s
(141.8-142.4 ms/tok). Same board, same ids.

## Board limitation that bounds the split

The M6 board refuses per-submission GPU timestamps
(`receipts/2026-11-24-m6-diagnostics-submission-timestamps`: any submit
carrying a timestamp command is rejected with `-EINVAL` by
`admit_compute()`, surfaced as VK_ERROR_DEVICE_LOST). GPU-active time and
firmware/kernel wait are therefore **jointly bounded** by the
`dma_fence` init-to-signal span; they are not separable on this board.
Every number below comes from (a) `MLX_OMARCHY_STEP_TIMELINE` ring
events, (b) `dma_fence_*` tracepoints under
`/sys/kernel/tracing/instances/`, both on `CLOCK_MONOTONIC`, aligned to
the per-token driver windows.

## Arm X: the five-bucket split at the current build (262.5 ms/tok mean)

| Bucket | ms/tok | share | detail |
|---|---|---|---|
| Host encode (outside submit) | 4.8 | 1.8% | `cmd_record/wave_emit` 4.19 (3 calls x 1.39 ms), `desc_update` 0.24, `cmd_begin` 0.16 |
| vkQueueSubmit | 251.7 | 95.9% | 3.02 calls/tok, 84.3 ms/call median |
| - submit lead (entry -> first fence init) | 100.6 | 38.3% | 33.3 ms/call median |
| - fence-exec residual (first init -> last in-call signal) | -12.1 | -4.6% | -3.1 ms/call median: negative because one fence is outstanding across calls - fence k signals inside call k+1's window (after its lead), so per-call medians do not decompose additively. This residual is the direct evidence for the one-fence-outstanding serialization. |
| - submit drain (last in-call signal -> return) | 163.2 | 62.2% | 54.1 ms/call median; the call then blocks until the next call's lead boundary |
| Post-submit host tail (not additive - overlaps the token-gap boundary) | 10.8 | 4.1% | `wait/drain_through` + step finalize; measured inside the token span, overlapping the gap, so it is outside the additive closure below |
| Closure of the additive buckets (encode + submit) | 256.5 | 97.7% | vs 262.5 ms/tok mean gap; adding the boundary-overlapping tail gives 267.3 (101.8%), the overlap being the gap/span timing jitter |

Python-side fence waits are zero (732 waits, all on already-signaled
fences, ~1 us each): the eval loop never blocks; all blocking is inside
`vkQueueSubmit`.

Shape: the three per-token submits serialize against one-fence-outstanding
job execution. Each call blocks ~84 ms while the previous job's fence
completes and its own job is admitted; wall time per token ~= encode 4.8
+ 3 x (84.3 call period) ~= 258 ms.

## Arm W: the claim point (142.4 ms/tok), kernel-side

The r419 wheel predates the timeline ring, so the split is kernel-side
fence evidence plus the bench wall:

| Measure | Value |
|---|---|
| Fence-guarded jobs | 410 fences / 128 tokens = 3.2/tok |
| Fence init -> signal (firmware/kernel + GPU) | 47.0 ms median, 46.9 mean |
| Signal-to-signal cadence | 48.0 ms median (one fence outstanding) |
| GPU-side sum | 3.2 x 47.0 ~= 150 ms/tok |
| Bench wall | 142.4 ms/tok (7.02 tok/s) |

The same serialized structure as arm X with 47 ms jobs instead of 84 ms
jobs. The submission path, not shader execution, carries the decode
budget; the wAK compiler audit already ruled out shader spills (identical
0-spill QMV/GDN instruction counts to G14C).

## Arm Y: long context (512-token prompt), same wheel as X

1.01 submit/tok at 427.3 ms/call median (the context length collapses
the submit count to one and lengthens each job):
lead 150.5 ms median, fence lifetime 105.6 ms median, drain 6.9 ms,
python fence waits 712 x 23.5 ms (16.76 s total). Steady gap 488.3 ms
traced, 298.7 ms untraced - fence tracepoints cost ~35% on this arm;
the traced 20-token arms show no measurable trace cost (7.02 vs 7.05).

## Exact commands

- Arm W: `w7G/w7g_dec41.sh` cell pattern - `VK_DRIVER_FILES=<v2 icd>
  AGX3_TRANSCODE_CACHE=1 MLX_OMARCHY_BATCH_WORK=40000
  MLX_OMARCHY_DEFER_TOKENS=0 MLX_DISABLE_COMPILE=1 <venv-r419 python>
  ~/scratch/w7Q/bench_decode.py --model <M2B snapshot> --tokens 128
  --prompt "Write a short story about a lighthouse keeper." --temp 0`
- Arm X/Y: `w70-dec22/capture8.sh` / `capture9.sh` /
  `capture4.sh` - the same env plus `PYTHONPATH/LD_LIBRARY_PATH` at the
  runtime-b tree, `MLX_OMARCHY_STEP_TIMELINE=<steps .ndjson>
  MLX_OMARCHY_STEP_TIMELINE_CAP=4194304`, driver.py `--prompt ... --tokens
  128 --warmup-tokens 16 --out driver9.jsonl`; capture9 also enables
  `dma_fence` tracepoints in a private tracing instance
  (`trace_clock=mono`, 4 MiB buffer).
- Attribution: `w70-dec22/analyze9.py` (buckets), `analyze9b.py` (python
  waits), `analyze8.py` (untraced split), `analyze5.py`/`analyze7.py`
  (arm Y / arm W fence stats).

## Artifact hashes (sha256 prefixes, on the M6 at `~/scratch/w70-dec22/`)

| File | sha16 | Arm |
|---|---|---|
| `driver9.jsonl` | `1d0360145d5c2d13` | X |
| `steps9.ndjson` | `5b6e01ac3c380cb5` | X |
| `ktrace9.txt` | `bb60c41361481c0f` | X |
| `driver8.jsonl` | `fee08ba945ec908d` | X untraced |
| `steps8.ndjson` | `d0a1a1d3be81953f` | X untraced |
| `ktrace7-traced.txt` | `0f556493023b495b` | W |
| `driver4.jsonl` | `256fd582ecdae10a` | Y |
| `steps4.ndjson` | `17d929500f418ebd` | Y |
| `ktrace4.txt` | `3f1c5c31e66f5947` | Y |

`data/` carries the bench outputs and the analysis stdout for both arms.

## What this names for the DEC-22 row

Per token at the claim point (149 ms/tok): host encode ~5 ms; one
vkQueueSubmit-class blocking period per job, 3.0-3.2 jobs/tok; the job
period (~47-84 ms depending on wheel/context) is firmware/kernel wait +
GPU active jointly; drain-through-the-return ~54 ms/call on the current
build. The path to parity with G14C's 128.17 tok/s is job-serialization:
overlap the three per-token submits (async depth > 1 fence) or shorten
the job period; host encode is already 2%.
