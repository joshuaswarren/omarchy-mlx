# M1 Max (G13C): split-K attention at 8 query heads per key-value head and width 256. The gain depends on the driver build

Date: 2026-12-27 UTC. Author-Model: anthropic/claude-opus-5-6

| Driver | Old call at 512 keys | New call | Whole decode, 8-layer cut |
|---|---:|---:|---|
| Mesa a47a8a6766 (omarchy-mlx-vulkan 0.7.54rc3) | 561.5 us | 48.1 us, 11.6x | +19 percent |
| Mesa ea19aab59df4 (vulkan-aurora 26.3.0_devel.20261207) | 80.5 us | 47.3 us, 1.69x | +0.5 to +1.4 percent |

Output is bit-identical in every run. **The host was not quiet**: the one-minute load average was 0.86 to 1.66 in the first run, 2.43 in the short driver
sweep and 2.49 to 3.60 in the last decode run. Both arms alternate in one process beside a null arm.

## Why the drivers differ

The two builds compile today's shader (8 query heads in one workgroup) very differently:

| Driver | Heads a workgroup | Instructions | Code bytes | Registers | Threads a core |
|---|---:|---:|---:|---:|---:|
| a47a8a6766 | 8 | 6331 | 54780 | 219 | 448 |
| a47a8a6766 | 4 | 1531 | 10692 | 137 | 704 |
| ea19aab59df4 | 8 | 2526 | 18148 | 167 | 576 |
| ea19aab59df4 | 4 | 1545 | 11034 | 151 | 640 |

The slow call goes with the 54 KB program. That it no longer fits the instruction cache is a guess, not a measurement. No build spills. The old route alone decodes the
cut at 172 tok/s with the first driver and 203 tok/s with the second.

## Change

`sdpa_split_share_select.h` gets a G13C rule: 4 workgroups share the 8 query heads up to 1024 keys, 2 up to 4096, 1 above. It wins with both drivers. The shaders are those of
`receipts/2026-12-26-g14c-sdpa-r8-head-share`. The split-K route starts at 320 keys on this part, and Qwen4 leaves it above 2048 cached keys.

## One attention call

16 query and 2 key-value heads, width 256, bf16. 40 chained calls a leg, both passes, six blocks of old, new, new, old. Median speedup, worst block in brackets.
Bold is the new default.

Mesa ea19aab59df4, null arm 0.981 to 1.023:

| Keys | Old, us | 2 share | 4 share | 8 share |
|---:|---:|---:|---:|---:|
| 320 | 77.6 | 1.38 (1.35) | **1.68 (1.67)** | 1.83 (1.79) |
| 512 | 80.5 | 1.41 (1.39) | **1.69 (1.65)** | 1.65 (1.65) |
| 768 | 81.8 | 1.40 (1.34) | **1.56 (1.54)** | 1.43 (1.40) |
| 1024 | 81.0 | 1.41 (1.39) | **1.54 (1.52)** | 1.24 (1.21) |
| 2048 | 81.1 | **1.30 (1.28)** | 1.17 (1.15) | 0.75 (0.74) |
| 4096 | 85.2 | **1.16 (1.15)** | 0.82 (0.81) | 0.47 (0.46) |
| 8192 | 111.2 | 0.85 (0.85) | 0.55 (0.55) | 0.35 (0.35) |

Mesa a47a8a6766, null arm 0.996 to 1.004:

| Keys | Old, us | 2 share | 4 share | 8 share |
|---:|---:|---:|---:|---:|
| 320 | 538.9 | 10.44 (10.26) | **11.41 (10.81)** | 12.14 (11.69) |
| 512 | 561.5 | 10.73 (10.18) | **11.65 (11.44)** | 11.53 (11.01) |
| 768 | 561.9 | 10.27 (9.82) | **10.12 (9.78)** | 9.64 (9.35) |
| 1024 | 560.8 | 10.32 (10.30) | **10.17 (10.05)** | 8.52 (8.45) |
| 1536 | 559.9 | **9.54 (9.45)** | 8.95 (8.85) | 6.88 (6.82) |
| 2048 | 562.0 | **9.29 (8.94)** | 7.74 (7.57) | 5.71 (5.65) |
| 3072 | 721.4 | **10.21 (9.99)** | 7.97 (7.86) | 5.05 (4.96) |
| 4096 | 728.5 | **8.78 (8.70)** | 6.80 (6.77) | 4.23 (4.17) |
| 8192 | 1312.8 | 9.05 (8.97) | 6.09 (6.01) | 4.19 (4.16) |
| 16384 | 2267.4 | 8.37 (8.27) | 6.06 (6.03) | 3.81 (3.80) |

Above 4096 keys the first driver would still gain from 2 share, but the second loses 15 percent at 8192, so the default stops there.

## Whole decode

The 8-layer cut of mlx-community/Qwen4-35B-A3B-4bit from the G14C receipt, 96 greedy tokens, eight blocks. Token IDs are identical in every leg. It is not a
full-model result.

| Driver | Prompt | Share | Old, tok/s | New, tok/s | Median ratio (worst) | Null range |
|---|---:|---:|---:|---:|---:|---|
| a47a8a6766 | 400 | 2 | 172.04 | 205.05 | 1.193 (1.188) | 0.998 to 1.001 |
| a47a8a6766 | 800 | 2 | 171.68 | 204.67 | 1.193 (1.187) | 0.996 to 1.004 |
| a47a8a6766 | 1400 | 2 | 171.65 | 204.16 | 1.188 (1.185) | 0.995 to 1.002 |
| a47a8a6766 | 1900 | 2 | 171.39 | 203.73 | 1.189 (1.182) | 0.994 to 1.004 |
| ea19aab59df4 | 400 | 4 | 203.56 | 206.45 | 1.014 (1.011) | 0.995 to 1.003 |
| ea19aab59df4 | 800 | 4 | 203.10 | 206.66 | 1.014 (0.926), inside the null range | 0.995 to 1.027 |
| ea19aab59df4 | 1400 | 2 | 202.98 | 204.11 | 1.005 (1.000) | 0.999 to 1.002 |
| ea19aab59df4 | 1900 | 2 | 202.94 | 203.91 | 1.005 (0.999) | 0.999 to 1.003 |

With the first driver, decode was timed with 2 share at every length. The default uses 4 there up to 1024 keys, where the call takes the same time within 9 percent.

## Bits

240 of 240 assertions of the head-share test pass on this part with Mesa a47a8a6766. A build with two head groups swapped fails 63. Every timed leg, with both drivers, was compared byte for
byte with the old route.

## Provenance

- Apple M1 Max, 32 GPU cores (G13C C0). Kernel 7.3.0-6-2-egpu-ARCH. Firmware identity and temperature: not captured.
- libvulkan_asahi.so sha256: a47a8a6766 e3f6055c09811d58ad15893775c39e68a663de4ddaabb7c7c15c393d69c5546a, ea19aab59df4
  d85408e6e7fbcb6a01d2ad1ed265412304dd0f3e26ed997f3378d109824767b0.
- Wheel, test binary, bench scripts and cut model as in the G14C receipt (commit 471aef67b0, wheel sha256 1ed99f9b37d0e6c1...).
- GPU timeouts 0 and foreign GPU use 0 in the three runs above. An earlier run was discarded, because another process used the GPU in it.

## Not checked

- omarchy-mlx-vulkan 0.7.57 and newer: 0.7.57 listed no Vulkan device on this host when loaded from a private folder.
- A quiet host, the full model, and the M1 Max with an ordinary installed 0.7.58.
