# GatherQmmFpWord (`gather_qmm_fp_word.comp`): Apple M1 (G13G) and M1 Max (G13C) Hardware Receipt

Date: 2026-12-01.
Follow-up to PR #1449 (`c9029f203` / PR head `1d1cb0ef4`), verified at follow-up commit `6c020840f015630945f2ed5c323e1d8c001bb766` (128-lane subgroup admission parity in `overlay/mlx/backend/omarchy/primitives.cpp` and `overlay/tests/omarchy/test_matmul_family.cpp`).

## 1. Apple M1 (G13G B1, 13-inch, 16 GB RAM) — Unit Suite, Dispatch Trace, Microbenchmark, and Device Reopen

### Hardware, Kernel, Mesa, and Firmware Identity
- **Platform**: `apple,j293`, `apple,t8103`, `apple,arm-platform` (8-core Apple M1 GPU, 1 cluster, 8 active cores, 15 GiB Linux RAM; DRM GPU limits: device 10366 MiB, per-client 7736 MiB).
- **Kernel**: `Linux <m1-host> 7.3.0-2-20261110.1-lab-ARCH #4 SMP PREEMPT_DYNAMIC Tue Nov 10 06:03:56 UTC 2026 aarch64 GNU/Linux`
- **Mesa / Vulkan Driver**: `mesa-aurora 1:26.3.0_devel.20261127.234134.a6853addcd0-1`, `vulkan-aurora 1:26.3.0_devel.20261127.234134.a6853addcd0-1` (ICD `api_version = 1.4.362`, Honeykrisp/Borealis).
- **Vulkan Device & AGX Firmware Identity**:
  - `deviceName`: `Apple M1 (G13G B1)`, `subgroupSize = 32`, `binding_limit = 28`
  - Kernel GPU probe: `aurora 206400000.gpu: GPU ID registers: 0x4021100 0x40a04 0x30808 0x40404 0x1320300 0x101311`, `Type: G13G`, `Cores: 8 (8)`, `Active cores: 8`, `RTKit: Initializing (protocol version 12)`.
- **Memory constraint note**: With 15 GiB RAM and a 7.55 GiB per-client GPU allocation limit, the 17 GB `mlx-community/Inkling-2-Mini-4bit` checkpoint cannot load on this 13-inch M1 host. End-to-end model verification and decode A/B are measured on the 16-inch M1 Max (62 GiB RAM) in Section 2 below.

### Exact Commands (G13G)
1. Unit suite at `6c020840f015630945f2ed5c323e1d8c001bb766`:
   ```bash
   ./.work/build/tests/omarchy/omarchy_matmul_family_tests -tc='*gather_qmm*'
   ```
2. Dispatch trace at `6c020840f015630945f2ed5c323e1d8c001bb766`:
   ```bash
   MLX_OMARCHY_TRACE_DISPATCH=1 ./.work/build/tests/omarchy/omarchy_matmul_family_tests -tc='*fp_word direct*'
   ```
3. Vulkan device reopen check at `6c020840f015630945f2ed5c323e1d8c001bb766`:
   ```bash
   ./.work/build/tests/omarchy/omarchy_runtime_tests -tc='*reopen*'
   ./.work/build/tests/omarchy/omarchy_matmul_family_tests -tc='*fp_word direct*'
   ./.work/build/tests/omarchy/omarchy_matmul_family_tests -tc='*fp_word direct*'
   ```
4. Shape microbenchmark (ABBA + scalar control) at PR #1449 head `1d1cb0ef4b54089ba5cd7bc81254984e883e1606`:
   ```bash
   ./bench_fp_gather
   ```
   (Compiled from standalone C++ harness against `libmlx.a`; synthetic `mt19937(20261201)` Inkling-2-Mini 128-expert BF16 shapes.)

### Numerical and Test Results (G13G, `6c020840f`)
- `omarchy_matmul_family_tests -tc='*gather_qmm*'`: **11/11 test cases passed, 61,906/61,906 assertions passed, 0 failed**.
- Kernel-identity assertions verified all three dispatch routes on real hardware:
  - Default (`MLX_OMARCHY_GATHER_QMM_DIRECT` unset): `GatherQmmFpWord{F32,F16,BF16}`
  - `MLX_OMARCHY_GATHER_QMM_DIRECT=0`: `GatherQmmNbSubFp{,Hgs}{F32,F16,BF16}`
  - `MLX_OMARCHY_GATHER_QMM_SUB=0`: `GatherQmmNbFp{,Hgs}{F32,F16,BF16}`

### Backend Dispatch Trace (G13G, `*fp_word direct*`, `6c020840f`)
`MLX_OMARCHY_TRACE_DISPATCH=1` captured 44 total GPU compute dispatches across 8 kernels (0 CPU tensor dispatches):
- `8x  [865] GatherQmmFpWordBF16` (default direct arm across Inkling-2-Mini w13/w2, odd `n=1/3/5`, nonzero offset, and scalar global-scale checks)
- `6x  [403] GatherQmmNbFpHgsBF16` (scalar HGS reference arm)
- `2x  [400] GatherQmmNbFpBF16` (scalar mxfp8 reference arm)
- `16x [  9] CastBF16F32`, `7x [ 10] CastF32BF16` (test readback casts)

### Timing and Thermal Procedure & Microbenchmark Results (G13G, `1d1cb0ef4`)
- **Procedure**: Single-tenant GPU queue slot (`FOREIGN-GPU-USED count=0`, `GPU-TIMEOUTS delta=0`). Each shape allocates 128 experts in BF16 and runs interleaved ABBA legs (`staged_sub`, `fp_word`, `fp_word`, `staged_sub`) plus a scalar control (`MLX_OMARCHY_GATHER_QMM_SUB=0`). Warmup dispatches are excluded; timed iterations (`25` per leg for `top_k=8` decode shapes, `15` for `mtp64`, `5`/`3` for scalar control) synchronize per call with `last.eval()` and report median wall time (`std::chrono::steady_clock`). Relative error vs scalar (`rel_diff_vs_scalar`) and vs staged subgroup (`rel_diff_vs_sub`) is checked over all output elements.

| Shape (E=128, BF16) | Scalar (`k=400/403`) | Staged Sub (`k=622/862`) | Direct `fp_word` (`k=865`) | Speedup vs Staged | Speedup vs Scalar | `rel_diff` vs Scalar |
|---|---:|---:|---:|---:|---:|---:|
| `w13_nvfp4_dec8` (2304x2304, k=8, g16+HGS) | 55,923.3 us | 7,148.1 us (3.3 GB/s) | **750.3 us (31.8 GB/s)** | **9.53x** | **74.53x** | `3.30e-06` |
| `w2_nvfp4_dec8` (2304x1152, k=8, g16+HGS) | 28,231.8 us | 3,887.2 us (3.1 GB/s) | **527.6 us (22.6 GB/s)** | **7.37x** | **53.51x** | `0.00e+00` |
| `w13_mxfp8_dec8` (2304x2304, k=8, g32) | 55,066.2 us | 4,907.9 us (8.9 GB/s) | **911.8 us (48.0 GB/s)** | **5.38x** | **60.39x** | `2.46e-04` |
| `w2_mxfp8_dec8` (2304x1152, k=8, g32) | 17,738.2 us | 2,785.8 us (7.9 GB/s) | **569.6 us (38.4 GB/s)** | **4.89x** | **31.14x** | `1.45e-03` |
| `w13_nvfp4_mtp64` (2304x2304, 64 rows, g16+HGS) | 474,472.5 us | 42,012.9 us (4.5 GB/s) | **4,692.5 us (40.7 GB/s)** | **8.95x** | **101.11x** | `2.72e-03` |

- Microbenchmark sum over Inkling-2-Mini's 96 MoE calls/token (44 nvfp4 + 4 mxfp8 layer visits, synthetic weights): `3,994.04 ms` scalar -> `516.33 ms` staged -> `62.15 ms` `fp_word` (**8.31x** vs staged). Note: this microbenchmark sum measures isolated `gather_qmm` calls only; see Section 2 for measured end-to-end Inkling-2-Mini-4bit decode tok/s.

### Vulkan Device Reopen Result (G13G, `6c020840f`)
- `omarchy_runtime_tests -tc='*reopen*'`: `[child/reopen] fresh process device reopen ok` — **1/1 passed, 2/2 assertions passed**.
- Two consecutive fresh-process invocations of `omarchy_matmul_family_tests -tc='*fp_word direct*'`: `REOPEN_RUN1_OK`, `REOPEN_RUN2_OK`.
- Kernel `dmesg` GPU fault line delta: `0` (`40 -> 40`), `GPU-TIMEOUTS after=0 delta=0`.

---

## 2. Apple M1 Max (G13C C0, 16-inch, 64 GB RAM) — End-to-End Inkling-2-Mini-4bit Decode A/B

### Hardware, Kernel, Mesa, Firmware, and Wheel Provenance
- **Platform**: `apple,j316c`, `apple,t6001`, `apple,arm-platform` (32-core Apple M1 Max GPU, 62 GiB Linux RAM).
- **Kernel**: `Linux <m1max-host> 7.1.12-2-20261103.2-lab-ARCH #3 SMP PREEMPT_DYNAMIC Tue Nov 3 08:18:50 UTC 2026 aarch64 GNU/Linux`
- **Mesa / Vulkan Driver**: `mesa 1:26.2.4-1`, `vulkan-asahi-omarchy 1:26.2.4.git69bde15340-2` (`apiVersion = 1.4.362`, `driverVersion = 26.2.99`, `driverName = Honeykrisp`, `driverInfo = Mesa 26.3.0-devel (git-1650fc1a33)`, `conformanceVersion = 1.4.0.0`).
- **Vulkan Device & AGX Firmware Identity**:
  - `deviceName`: `Apple M1 Max (G13C C0)` (`deviceType = PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU`, `vendorID = 0x10005`)
  - Kernel GPU probe: `asahi 406400000.gpu: GPU ID registers: 0x4042000 0x40a06 0x30808 0x40404 0x1320200 0x204311`, `Type: G13C`, `Cores: 8 (32)`, `Active cores: 32`, `RTKit: Initializing (protocol version 12)`.
- **Wheel & Source Provenance** (`scripts/mlx_provenance.py` -> `verified: match`, `version_match: true`):
  - Source commit: `6c020840f015630945f2ed5c323e1d8c001bb766`
  - Wheel version: `mlx-omarchy 0.32.4.dev202612011306+6c020840f`
  - `mlx/core.cpython-314-aarch64-linux-gnu.so` SHA-256: `1b611ac52216026f7130b2bd4faa2db027748ffff85383c01098da1fbd33e1e7`
  - `mlx/lib/libmlx.so` SHA-256: `cb5753f0bad2816f5a681bdfc85e33292fdb79663c2c8febd3064de1ade6994f`
  - `mlx-lm 0.31.3` with repo `scripts/apply-mlx-lm-patches.sh` (`mlx_lm.models.inkling2` native `inkling2_loop`, `strict=True`).

### Model, Quantization, and Shard Hashes
- **Model**: `mlx-community/Inkling-2-Mini-4bit` (snapshot `9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62`, 24 physical / 48 looped layer visits, 128 routed experts, top-8 routing, `hidden_size=2304`, `intermediate_size=1152`).
- **Quantization**: default 4-bit `affine` (`group_size=64`) on dense/attention/lm_head projections; layers 0–19 MoE experts `nvfp4` (`group_size=16`, `global_scale=True`); layers 20–23 MoE experts `mxfp8` (`group_size=32`).
- **File hashes**:
  - `config.json` SHA-256: `df541505558c5dcc6b1268129b015a016850a42cda7bfb8739ec58420df9238f`
  - `model.safetensors.index.json` SHA-256: `6e2d0fbb83f4ec2488f22f521e57855375ea93b473a704da10871398f952d9f5`
  - `model-00001-of-00004.safetensors` (`5,333,674,617` B): `2e51f82d978af1ee86e899f6a20ab1e13ea16256d2f7c435cc200680d688d8ec`
  - `model-00002-of-00004.safetensors` (`5,031,793,948` B): `34055bc7f80403eae61911ea47ede7fb3ccf5bce098472f940606bf9945a73a3`
  - `model-00003-of-00004.safetensors` (`4,978,917,244` B): `99fff9b3a485daee7dbf309caf77b2805cab6d7e529efee2b9f090ec439c8eb7`
  - `model-00004-of-00004.safetensors` (`1,963,940,474` B): `760cbed0fa51b69be20427da7cb1953043b664da717cc4413836468c8dbe3685`

### Exact Commands and Timing/Thermal Procedure (G13C)
- **Isolation**: Single-tenant GPU queue slot (`GPU-TIMEOUTS after=0 delta=0`, `FOREIGN-GPU-USED count=0`, `dmesg` GPU fault lines `72 -> 72`, delta `0`).
- **Procedure**: Fresh Python process per leg (`MLX_OMARCHY_GATHER_QMM_DIRECT=0` for `staged`, unset for `direct`), interleaved ABBA order (`staged`, `direct`, `direct`, `staged`) with an 8 s cooldown between legs. Each leg separates cold-start model load (`load_s`), prompt prefill + first greedy token (`prefill_s`), 4 warmup decode tokens (`warmup_s`, excluded from decode throughput), and 32 steady-state greedy decode tokens (`decode_s`, per-token `mx.eval` + `mx.synchronize`, `time.perf_counter()`). `macsmc_hwmon` fan, temperature, and power rails are read immediately before and after each leg.
- **Commands**:
  ```bash
  # Staged arm (legs 1, 4):
  MLX_OMARCHY_GATHER_QMM_DIRECT=0 python bench_inkling_e2e.py --mode leg --arm staged --prompt eng --warmup 4 --gen 32
  # Direct GatherQmmFpWordBF16 arm (legs 2, 3):
  python bench_inkling_e2e.py --mode leg --arm direct --prompt eng --warmup 4 --gen 32
  # Reference-matching prompt check (32 greedy tokens):
  python bench_inkling_e2e.py --mode leg --arm direct --prompt ref --warmup 0 --gen 31
  ```

### End-to-End ABBA Results (G13C, 70-token chat prompt, 4 warmup + 32 steady-state greedy tokens)

| Leg | Arm | Load (s) | Prefill (tok/s) | Warmup (s) | Steady Decode (tok/s) | Step Median (ms) | Step p95 (ms) | Peak Mem (GB) | Token SHA-16 | Fan1 (RPM) | Bat / NAND (C) | Heatpipe (W) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|---|
| 1 | `staged` (`DIRECT=0`) | 2.647 | 10.25 (6.831 s) | 1.207 | **3.319** | 301.208 | 304.707 | 18.229 | `d496b0d462d7e8af` | 0 -> 0 | 23.2->23.2 / 28.11->28.30 | 20.95 -> 32.48 |
| 2 | `direct` (default) | 2.636 | 51.78 (1.352 s) | 0.765 | **5.228** | 190.924 | 195.387 | 18.229 | `d496b0d462d7e8af` | 0 -> 0 | 23.2->23.1 / 28.23->28.34 | 9.57 -> 25.81 |
| 3 | `direct` (default) | 2.632 | 51.74 (1.353 s) | 0.768 | **5.220** | 191.324 | 194.535 | 18.229 | `d496b0d462d7e8af` | 0 -> 0 | 23.1->23.1 / 28.11->28.23 | 10.67 -> 20.93 |
| 4 | `staged` (`DIRECT=0`) | 2.627 | 10.25 (6.829 s) | 1.207 | **3.315** | 301.360 | 305.066 | 18.229 | `d496b0d462d7e8af` | 0 -> 0 | 23.1->23.0 / 28.23->28.39 | 10.57 -> 32.65 |

- **End-to-end steady-state decode speedup**: **`3.317 -> 5.224 tok/s` (`1.575x`, `+57.5%`)**, median step latency **`301.284 -> 191.124 ms/tok`** (**`-110.160 ms/tok`**, ~0.1% leg-to-leg variance).
- **End-to-end prefill speedup (70-token prompt)**: **`10.25 -> 51.76 tok/s` (`5.05x`, `6.830 s -> 1.352 s`)**.
- **Reference and cross-arm token verification**:
  - All 4 ABBA legs produced **37/37 identical greedy tokens** (`tok_sha16 = d496b0d462d7e8af`), starting with coherent output: `"<|message_model|><|content_thinking|>The user is asking a fairly technical question about grouped quantized matrix-vector kernels for 128-expert MoE with top-8 routing, specifically about avoiding redundant weight"`.
  - First-token logits (`direct` vs `staged`): `max_abs = 0.243264`, `mean_abs = 0.038013`, identical top-1 argmax (`200001`).
  - Reference prompt (`"The history of the Apple silicon transition is a story about"`, 11 prompt tokens, 32 greedy tokens): `direct` decoded at **5.220 tok/s** (`190.922 ms/tok`, peak `18.116 GB`, `tok_sha16 = 4fbb55c6ce4704cc`) and matched the recorded MLX CPU reference **32/32 tokens bit-for-bit** (`first_diff_idx = null`, `" the evolution of the Mac.\n\nThe transition to Apple silicon was a major milestone for the Mac, and it's a story that's still unfold"`).
  - Note: upstream `mlx-cpu 0.32.5` cannot execute the `nvfp4` `global_scale` path directly (`ValueError: [gather_qmm] Global scale is only supported on the GPU`), so CPU parity is verified via the recorded MLX CPU reference on the same snapshot above and via the C++ scalar/staged GPU reference checks in `omarchy_matmul_family_tests`.
