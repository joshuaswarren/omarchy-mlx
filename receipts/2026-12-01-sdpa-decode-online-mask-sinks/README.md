# SdpaDecodeOnlineMaskSinks (`sdpa_decode_online.comp`): Apple M1 Max (G13C) Hardware Receipt

Date: 2026-12-01.
Source commit: `29dcc1a2085cd2b0f716889522320da59bdb32a7` (kernel `[866] SdpaDecodeOnlineMaskSinksSg32BF16Hd128` — single-dispatch BF16 `head_dim=128` online-softmax decode SDPA with additive BF16 mask and/or learned per-head attention sinks, `MLX_OMARCHY_SDPA_ONLINE=0` / `MLX_OMARCHY_SDPA_DECODE=0` opt-outs).

## 1. Hardware, Kernel, Mesa, Firmware, and Wheel Provenance
- **Platform**: `apple,j316c`, `apple,t6001`, `apple,arm-platform` (32-core Apple M1 Max GPU, 62 GiB Linux RAM).
- **Kernel**: `Linux <m1max-host> 7.1.12-2-20261103.2-lab-ARCH #3 SMP PREEMPT_DYNAMIC Tue Nov 3 08:18:50 UTC 2026 aarch64 GNU/Linux`
- **Mesa / Vulkan Driver**: `mesa 1:26.2.4-1`, `vulkan-asahi-omarchy 1:26.2.4.git69bde15340-2` (`apiVersion = 1.4.362`, `driverVersion = 26.2.99`, `driverName = Honeykrisp`, `driverInfo = Mesa 26.3.0-devel (git-1650fc1a33)`, `conformanceVersion = 1.4.0.0`).
- **Vulkan Device & AGX Firmware Identity**:
  - `deviceName`: `Apple M1 Max (G13C C0)` (`deviceType = PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU`, `vendorID = 0x10005`, `subgroup = 32`, `bindings = 28`).
  - Kernel GPU probe: `Type: G13C`, `Cores: 8 (32)`, `Active cores: 32`, `RTKit: protocol version 12`.
- **Wheel & Source Provenance** (`scripts/mlx_provenance.py` -> `verified: match`, `version_match: true`):
  - Source commit: `29dcc1a2085cd2b0f716889522320da59bdb32a7`
  - Wheel version: `mlx-omarchy 0.32.4.dev202612011518+29dcc1a20`
  - `mlx/core.cpython-314-aarch64-linux-gnu.so` SHA-256: `1b611ac52216026f7130b2bd4faa2db027748ffff85383c01098da1fbd33e1e7`
  - `mlx/lib/libmlx.so` SHA-256: `deecd8206a3ebda3322eab1c320ddaaa49958485ea6e11e4dc7b73039ce56919`
  - `mlx-lm 0.31.3` with repo `scripts/apply-mlx-lm-patches.sh` (`mlx_lm.models.inkling2` native `inkling2_loop`, `strict=True`).

## 2. Exact Commands
1. C++ SDPA suite:
   ```bash
   ./.work/build/tests/omarchy/omarchy_sdpa_split_tests
   ```
2. C++ shape microbenchmark (24Q/8KV HD=128 BF16 additive mask + sinks, composed fallback vs fused `SdpaDecodeOnlineMaskSinksSg32BF16Hd128`):
   ```bash
   ./bench_sdpa_sinks
   ```
3. End-to-end `mlx-community/Inkling-2-Mini-4bit` (`9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62`) 4-leg interleaved ABBA (`off`, `on`, `on`, `off`) from one venv/build, plus 2-leg same-session noise control (`on` x2) and reference prompt check:
   ```bash
   # Off arm (legs 1, 4):
   MLX_OMARCHY_SDPA_ONLINE=0 python bench_lever2_e2e.py --mode leg --arm off --prompt <eng|long512> --warmup 4 --gen 32
   # On arm (legs 2, 3, and noise control legs 1, 2):
   python bench_lever2_e2e.py --mode leg --arm on --prompt <eng|long512> --warmup 4 --gen 32
   # Reference prompt check (32 greedy tokens):
   python bench_lever2_e2e.py --mode leg --arm on --prompt ref --warmup 0 --gen 31
   ```
4. 1-token decode dispatch trace (`long512`, `off` vs `on`):
   ```bash
   MLX_OMARCHY_SDPA_ONLINE=0 MLX_OMARCHY_TRACE_DISPATCH=1 python bench_lever2_e2e.py --mode trace --arm off --prompt long512
   MLX_OMARCHY_TRACE_DISPATCH=1 python bench_lever2_e2e.py --mode trace --arm on --prompt long512
   ```
5. Vulkan device reopen check:
   ```bash
   ./.work/build/tests/omarchy/omarchy_runtime_tests -tc='*reopen*'
   python bench_inkling_e2e.py --mode reopen
   ```

## 3. C++ Unit Suite and Microbenchmark Results (G13C)
- `omarchy_sdpa_split_tests`: **20/20 test cases passed, 280,947/280,947 assertions passed, 0 failed, 0 skipped** (covers `k_len` 1/15/31/32/33/64/65/256/1024/2048, mask+sinks, sinks-only, mask-only, broadcast `mask.shape(1)==1`, non-zero offsets, all-`-inf` masked keys with sink dominance, and kill-switch fallback).
- `bench_sdpa_sinks` (24Q/8KV HD=128 BF16 additive mask + sinks):

| `k_len` | Composed Fallback (11 dispatches) | Fused `SdpaDecodeOnlineMaskSinksSg32BF16Hd128` (1 dispatch, `k=866`) | Speedup | `rel_diff` vs Reference |
|---:|---:|---:|---:|---:|
| 256 | 509.6 us | **207.4 us** | **2.46x** | `2.89e-07` |
| 1024 | 676.4 us | **215.3 us** | **3.14x** | `1.16e-03` |
| 4096 | 1,420.6 us | **284.5 us** | **4.99x** | `1.75e-04` |
| 20480 | 6,076.7 us | **827.9 us** | **7.34x** | `2.45e-03` |

## 4. End-to-End `Inkling-2-Mini-4bit` ABBA + Same-Session Noise Control (G13C)
- **Model & quantization**: `mlx-community/Inkling-2-Mini-4bit` (`9c0e2960609b`, `config.json` SHA-256 `df541505558c5dcc6b1268129b015a016850a42cda7bfb8739ec58420df9238f`, `model.safetensors.index.json` SHA-256 `6e2d0fbb83f4ec2488f22f521e57855375ea93b473a704da10871398f952d9f5`), affine 4-bit g64 dense + `nvfp4` g16 HGS layers 0–19 + `mxfp8` g32 layers 20–23.
- **Isolation & timing procedure**: Single-tenant GPU queue slot (`GPU-TIMEOUTS after=0 delta=0`, `FOREIGN-GPU-USED count=0`, `dmesg` fault lines `92 -> 92`, delta `0`). Fresh Python process per leg from one identical venv and wheel, interleaved ABBA (`off`, `on`, `on`, `off`) with 6 s cooldown between legs. Cold-start load, prefill + first token, and 4 warmup decode tokens are timed separately from the 32 steady-state greedy decode tokens (per-token `mx.eval` + `mx.synchronize`). `macsmc_hwmon` fan/temp/power rails are logged before and after every leg.

### Same-Session Noise Control (`eng`, 70 tokens, identical venv/build, `arm=on` x2)
- Leg 1: `5.388 tok/s` (`p50 = 185.465 ms`, `fan1 = 0->0 RPM`, `bat = 27.0->27.1 C`, `sha = d496b0d462d7e8af`)
- Leg 2: `5.367 tok/s` (`p50 = 185.455 ms`, `fan1 = 0->0 RPM`, `bat = 27.1->27.2 C`, `sha = d496b0d462d7e8af`)
- Control delta: **`-0.390%`** (identical greedy tokens).

### Prompt `eng` (70 prompt tokens, 4 warmup + 32 steady-state greedy tokens)

| Leg | Arm | Load (s) | Prefill (tok/s) | Warmup (s) | Steady Decode (tok/s) | Step Median (ms) | Step p95 (ms) | Peak Mem (GB) | Token SHA-16 | Fan1 (RPM) | Bat / NAND (C) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| 1 | `off` (`SDPA_ONLINE=0`) | 2.667 | 51.78 | 0.767 | 5.205 | 191.928 | 193.890 | 18.229 | `d496b0d462d7e8af` | 0 -> 0 | 26.2->26.3 / 32.91->33.06 |
| 2 | `on` (default) | 2.638 | 51.79 | 0.753 | **5.362** | 186.498 | 188.105 | 18.229 | `d496b0d462d7e8af` | 0 -> 0 | 26.3->26.4 / 33.03->33.14 |
| 3 | `on` (default) | 2.657 | 51.72 | 0.750 | **5.366** | 186.055 | 187.891 | 18.229 | `d496b0d462d7e8af` | 0 -> 0 | 26.4->26.4 / 33.18->33.30 |
| 4 | `off` (`SDPA_ONLINE=0`) | 2.632 | 51.71 | 0.767 | 5.236 | 190.917 | 192.717 | 18.229 | `d496b0d462d7e8af` | 0 -> 0 | 26.5->26.5 / 33.30->33.46 |

- Median steady-state decode: **`5.220 -> 5.364 tok/s`** (**`+2.75%` raw**, **`+3.14%` minus `-0.390%` same-session control**; `191.423 -> 186.276 ms/tok`, **`-5.146 ms/tok`**).
- All 4 legs produce **37/37 identical greedy tokens** (`d496b0d462d7e8af`, coherent English: `"<|message_model|><|content_thinking|>The user is asking a fairly technical question about grouped quantized matrix-vector kernels for 128-expert MoE with top-8 routing, specifically about avoiding redundant weight"`).

### Prompt `long512` (632 prompt tokens, 4 warmup + 32 steady-state greedy tokens)

| Leg | Arm | Load (s) | Prefill (tok/s) | Warmup (s) | Steady Decode (tok/s) | Step Median (ms) | Step p95 (ms) | Peak Mem (GB) | Token SHA-16 | Fan1 (RPM) | Bat / NAND (C) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| 1 | `off` (`SDPA_ONLINE=0`) | 2.606 | 69.54 | 0.836 | 4.853 | 205.943 | 207.733 | 19.679 | `c47ed93f8c49f047` | 0 -> 0 | 26.5->26.6 / 33.53->33.63 |
| 2 | `on` (default) | 2.634 | 69.46 | 0.788 | **5.128** | 194.921 | 196.149 | 19.679 | `c47ed93f8c49f047` | 0 -> 0 | 26.6->26.7 / 33.78->33.95 |
| 3 | `on` (default) | 2.614 | 69.47 | 0.797 | **5.184** | 194.433 | 197.847 | 19.679 | `c47ed93f8c49f047` | 0 -> 0 | 26.7->26.8 / 33.95->34.19 |
| 4 | `off` (`SDPA_ONLINE=0`) | 2.648 | 69.51 | 0.806 | 5.000 | 199.882 | 201.043 | 19.679 | `c47ed93f8c49f047` | 0 -> 0 | 26.9->27.0 / 34.15->34.51 |

- Median steady-state decode: **`4.926 -> 5.156 tok/s`** (**`+4.66%` raw**, **`+5.05%` minus `-0.390%` same-session control**; `202.913 -> 194.677 ms/tok`, **`-8.236 ms/tok`**).
- All 4 legs produce **37/37 identical greedy tokens** (`c47ed93f8c49f047`, coherent English: `"<|message_model|><|content_thinking|>The user wants a concrete engineering summary of memory-traffic and dispatch-count advantages of fusing additive mask and attention sinks into a single online-softmax decode kernel. Need"`).

### Reference Prompt Check (32 greedy tokens)
- `"The history of the Apple silicon transition is a story about"`: `on` decoded at **5.396 tok/s** (`185.021 ms/tok`, peak `18.116 GB`, `tok_sha16 = 4fbb55c6ce4704cc`) and matched the recorded MLX CPU reference **32/32 tokens bit-for-bit**.

## 5. Backend Dispatch Trace (1 Steady-State Decode Token, `long512`, `off` vs `on`)
- `off` (`MLX_OMARCHY_SDPA_ONLINE=0`): `11,044` total GPU dispatches (0 CPU dispatches), including `48x [33] SoftmaxF32`, `1684x [9] CastBF16F32`, `424x [23] MatmulF32`, `688x [58] CopyGeneralBF16`, `1446x [723] BinarySimpleF32`, `888x [10] CastF32BF16`.
- `on` (default): **`10,468` total GPU dispatches (`-576` dispatches/token, 0 CPU dispatches)**:
  - `48x [866] SdpaDecodeOnlineMaskSinksSg32BF16Hd128` (100% of Inkling-2-Mini's 48 attention layer visits)
  - `0x SoftmaxF32` (`-48`), `CastBF16F32` `1684 -> 1444` (`-240`), `MatmulF32` `424 -> 328` (`-96`), `CopyGeneralBF16` `688 -> 592` (`-96`), `BinarySimpleF32` `1446 -> 1350` (`-96`), `CastF32BF16` `888 -> 840` (`-48`).

## 6. Vulkan Device Reopen Result (G13C)
- `omarchy_runtime_tests -tc='*reopen*'`: `[child/reopen] fresh process device reopen ok` — **1/1 passed, 2/2 assertions passed**.
- Fresh-process Python reopen: `REOPEN_OK mx_version=0.32.4.dev202612011518+29dcc1a20 val=64.0 peak_mb=0.02`.
- Kernel `dmesg` GPU fault line delta: `0` (`92 -> 92`), `GPU-TIMEOUTS after=0 delta=0`, `FOREIGN-GPU-USED count=0`.
