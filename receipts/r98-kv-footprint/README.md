# R98: KV-cache memory footprint per ctx, Qwen3-4B-Instruct-2507-4bit

Host: the 13-inch M1 (T8103, 16 GB). The run used GPU flock
`/tmp/m1-gpu.lock` and the system Vulkan ICD
(`/usr/share/vulkan/icd.d/asahi_icd.aarch64.json`); the packaged
Honeykrisp ICD binds no device on this host.

This receipt measures KV-cache bytes and process RSS for Qwen3-4B's prompt
cache. It makes no performance claim, so no timing or thermal procedure
applies.

## Source and driver identity

- Measured mlx-omarchy source commit: `6313140cd` (wheel stamp)
- Kernel: `7.3.0-6-1-ARCH`, `aarch64`
- mlx-omarchy wheel: `0.32.4.dev202612051204+6313140cd`
  - `mlx.core` sha256 `4a103f8fda3d9dbfa6741fac636b8de345304190f74f436808a58906afeb36a8`
  - `libmlx.so` sha256 `f9d9ea8a9d2cbf6b6d7f8d1c6ed5a2f6148a19b950ed0b6a4eebd18d7a6c42e5`
  - both match the installed wheel RECORD (`verified: match`)
- Packages:
  - `mesa-aurora 1:26.3.0_devel.20261201.234660.a47a8a6766b-1`
  - `vulkan-aurora 1:26.3.0_devel.20261207.236187.ea19aab59df4-3`
  - `omarchy-mlx 0.7.54rc4-2`
  - `omarchy-mlx-vulkan 0.7.54rc4-1`
- Vulkan device: `Apple M1 (G13G B1)`, API `1.4.363`, vendor `65541`,
  device `33027`, driver `Borealis` / `Mesa 26.3.0-devel`
- Firmware identity:
  - `asahi,os-fw-version=13.5`
  - `asahi,system-fw-version=27.0`
  - `asahi,iboot1-version=mBoot-20457.1.29`
  - `asahi,iboot2-version=iBoot-8422.141.2`
  - `asahi,m1n1-stage1-version=v1.6.1-dirty`
  - `asahi,m1n1-stage2-version=1.0.0b18-g3f0fcc9d`
  - `u-boot,version=2026.07-g84382f65f672-dirty`
- ANE identity: not applicable; this receipt uses the Vulkan device only.

Full environment capture: [`environment.txt`](environment.txt).

## Model and quantization identity

Model: `mlx-community/Qwen3-4B-Instruct-2507-4bit`, snapshot
`50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b`.

- `config.json` sha256 `574349e5a343236546fda55e4744a76e181f534182d7dc60ff1bad7e7a502849`
- `model.safetensors` sha256 `2a73c6c248601ab904e035548abd8e6abb65ea27dcb5f342fb0a8910eb44173f`
- `model.safetensors.index.json` sha256 `388d811b8b7c2608dd04cce1bcb04a8bf715d19b42790894e6d3427ff429a777`
- `tokenizer.json` sha256 `aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4`
- `tokenizer_config.json` sha256 `4397cc477eb6d79715ccd2000accd6b3531928f30029665832fa1b255f24d2b9`
- quantization config `{"bits":4,"group_size":64}`, sha256
  `4952fcd6b27eda69be81c1a695ca32544e62b6b6edc197d191ea132c0afc314b`

## Commands and probes

The committed probe files are the scripts used for the capture; their
on-host `/tmp` names are noted in `session-output.txt`.

```sh
python3 scripts/mlx_provenance.py
flock /tmp/m1-gpu.lock -c 'python3 /tmp/r98_probe.py'
flock /tmp/m1-gpu.lock -c 'python3 /tmp/r98_probe2.py'
flock /tmp/m1-gpu.lock -c 'HF_HUB_OFFLINE=1 MLX_OMARCHY_TRACE_DISPATCH=1 python3 /tmp/r98_trace_probe.py'
flock /tmp/m1-gpu.lock -c 'python3 /tmp/r98_reopen.py'
```

- [`r98_probe.py`](r98_probe.py): unchunked prefill probe; captures the OOM
  boundary.
- [`r98_probe2.py`](r98_probe2.py): chunked-prefill probe; runs
  `model(prompt, cache)` in ≤512-token chunks and sums every layer's
  `keys.nbytes + values.nbytes`.
- [`trace_probe.py`](trace_probe.py): 32-token dispatch-trace probe.
- [`reopen.py`](reopen.py): fresh-process Vulkan reopen and finite-matmul
  check after the OOM capture.
- [`session-output.txt`](session-output.txt): session transcript.
- [`oom-output.txt`](oom-output.txt): failed unchunked run output.
- [`measured-output.txt`](measured-output.txt): original successful run
  output used for the table.
- [`probe-output.txt`](probe-output.txt): receipt-respin rerun output.
- [`dispatch-trace.log`](dispatch-trace.log): full backend dispatch trace.
- [`dispatch-trace.stdout`](dispatch-trace.stdout): trace-probe stdout.
- [`reopen-output.txt`](reopen-output.txt): reopen output.

## Result

Model resident (weights + tokenizer + first forward): **2512 MiB RSS**.

| ctx | KV cache bytes | per token | peak RSS | RSS delta vs base |
|---:|---:|---:|---:|---:|
| 512 | 72.0 MiB (75,497,472 B) | 147,456 B | 3,628 MiB | +1,119 MiB |
| 2,048 | 288.0 MiB (301,989,888 B) | 147,456 B | 4,303 MiB | +1,795 MiB |
| 8,192 | 1,152.0 MiB (1,207,959,552 B) | 147,456 B | 6,968 MiB | +4,460 MiB |

KV cache is exactly linear: **147,456 B/token = 144 KiB/token**
(36 layers × 8 KV heads × 128 head-dim × K+V × 2 B), or **72 MiB per
512 ctx and 1.13 GiB at 8,192 ctx**.

RSS delta is the scheduling number, not the cache itself: each ctx peak
includes prefill temporaries, final logits (`ctx × 151,936 vocab × 4 B`),
attention and MLP intermediates, and Vulkan device allocations. At 8,192
ctx the cache is 1.13 GiB but the process carries 4.46 GiB over baseline.

The first unchunked 8,192 prefill hit `VK_ERROR_OUT_OF_DEVICE_MEMORY`; see
`oom-output.txt`. The measured rows used 512-token prefill chunks, which
bounds logits while leaving KV bytes chunking-independent.

## Dispatch trace and reopen result

The 32-token trace captured 4,461 backend lines: 833
`DISPATCH kernel=` records and 32 `SUBMIT`/`SUBMIT-ENTER` records. The
dominant dispatch counts were 181× kernel 448, 145× kernel 9, and 72× each
of kernels 770, 769, 58, and 449. Full trace: `dispatch-trace.log`.

A fresh process after the OOM reopened `Device(gpu, 0)` as
`Apple M1 (G13G B1)`, ran a finite `64×256 @ 256×128` matmul, and printed
`REOPEN_OK`; see `reopen-output.txt`.

## Method note

RSS uses `ru_maxrss`/`VmRSS` and is cumulative across rows. Cache buffers
were freed between rows with `mx.clear_cache()`, so the per-row KV byte
count is exact even where the RSS peak is cumulative. KV bytes are
layout-determined and host-independent; RSS deltas are specific to this
host, driver, model build, and prefill procedure.
