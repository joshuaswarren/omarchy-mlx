# 2026-12-01: F32 Cooperative-Matrix Shape Gate (`M >= 16 && N >= 16`)

## Summary

Gating `MatmulF32Coopmat` on `M >= 16 && N >= 16` (and adding `N >= 16` to
`MatmulRbF32` so tall-narrow shapes do not enter the 64x64 register-blocked
tile) routes `M=2..8, N=1, K=2304` depth-attention projections off the
single-workgroup `8x8` cooperative-matrix kernel onto `MatmulF32`, while
keeping square and wide shapes (`M >= 16, N >= 16`) on the cooperative-matrix
route.

- **16-inch Apple M1 Max (`G13C C0`, 1-venv ABBA, 64-token greedy decode):**
  `5.350 -> 7.713 tok/s` (**`1.442x` / `+44.2%`**), `64/64` bit-identical
  tokens (`sha16=e4973bd394e4114d`), `MatmulF32Coopmat` dispatches `152 -> 0`,
  `0` CPU tensor dispatches.
- **Apple M5 Max (`G17C B1`, matched `profile_inkling_kernels.py`):**
  `2.671 -> 4.525 tok/s` (**`1.694x` / `+69.4%`**, `-153.4 ms/tok`), `5/5`
  bit-identical tokens.

## Source Commits and Build Provenance

| Build | Source commit | Wheel version | `mlx/lib/libmlx.so` SHA-256 (prefix) |
| --- | --- | --- | --- |
| Before (baseline `main`) | `7914c1713` | `0.32.4.dev202612011906+7914c1713` | `966d41ddd4bef314` |
| After (PR #1462) | `77225d1e4` | `0.32.4.dev202612011911+77225d1e4` | `1da108e5539b6d8c` |
| Matched M1 Max / M5 Max profiler build (`MLX_OMARCHY_NO_COOPMAT=0` vs `1`) | `fa7101c` (`+diag`) | `0.32.4.dev202612011702+diag.fa7101c` | `9c8d3a94a049c6f3` |

Both A/B wheels were built with clean CMake directories and verified at load
time against wheel `RECORD` via `scripts/mlx_provenance.py` (`version_match: true`,
`verified: "match"`, distinct commit stamps and `libmlx.so` hashes).

## Hardware and Software Environment

### Machine A — 16-inch Apple M1 Max (64 GB unified memory, redacted host `m1max-16`)

- **OS / Kernel:** Omarchy Linux `aarch64`, `7.1.12-2-20261103.2-lab-ARCH`
- **Vulkan device:** `Apple M1 Max (G13C C0)`, Vulkan API `1.4.362`
- **Vulkan driver:** `Honeykrisp`, `Mesa 26.3.0-devel (git-1650fc1a33)`
- **Firmware:** OS firmware `13.5`, system firmware `26.6.2`, `m1n1` stage2 `v1.6.1-omarchy.aurora14`
- **Python:** `3.14.7`

### Machine B — Apple M5 Max (redacted host `m5max`, no-CLPC baseline kernel)

- **OS / Kernel:** Omarchy Linux `aarch64`, `7.3.0-k114c-ARCH-a3m-daily2`
- **Vulkan device:** `Apple M5 Max (G17C B1)`, Vulkan API `1.4.363`
- **Vulkan driver:** `Borealis`, `Mesa 26.3.0-devel (git-d4ad4a4dce), Borealis, derived from Honeykrisp`
- **Python:** `3.14.10`

## Model and Quantization Hashes

- **Model:** `mlx-community/Inkling-2-Mini-4bit` (snapshot `9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62`, 4-bit quantized)
- **`config.json` SHA-256:** `df541505558c5dcc6b1268129b015a016850a42cda7bfb8739ec58420df9238f`
- **`model.safetensors.index.json` SHA-256:** `6e2d0fbb83f4ec2488f22f521e57855375ea93b473a704da10871398f952d9f5`
- **Weight shards (SHA-256):**
  - `model-00001-of-00004.safetensors`: `2e51f82d978af1ee86e899f6a20ab1e13ea16256d2f7c435cc200680d688d8ec`
  - `model-00002-of-00004.safetensors`: `34055bc7f80403eae61911ea47ede7fb3ccf5bce098472f940606bf9945a73a3`
  - `model-00003-of-00004.safetensors`: `99fff9b3a485daee7dbf309caf77b2805cab6d7e529efee2b9f090ec439c8eb7`
  - `model-00004-of-00004.safetensors`: `760cbed0fa51b69be20427da7cb1953043b664da717cc4413836468c8dbe3685`

## Exact Commands

1. **C++ Hardware Tests on Apple M1 Max (`G13C C0`, head `77225d1e4`):**
   ```bash
   ./omarchy_matmul_family_tests
   ./omarchy_capability_sim_tests m1-honeykrisp-fork --test-case="*coopmat f32*"
   ./omarchy_capability_sim_tests m1-stock-no-coopmat --test-case="*coopmat f32*"
   ```
2. **1-Venv ABBA Decode, Microbenchmarks, and Dispatch Trace (`m1max-16`, `7914c1713` vs `77225d1e4`):**
   - Single Python 3.14 venv; each arm swaps only the `mlx-omarchy` wheel (`--no-deps --force-reinstall`), runs `scripts/mlx_provenance.py`, and executes a fresh process in `A1 -> B1 -> B2 -> A2` order:
   ```bash
   python scripts/mlx_provenance.py
   python bench_ab_and_stacked.py --mode ab --prompt eng --max-tokens 64 --out ab_<arm>.json
   MLX_OMARCHY_TRACE_DISPATCH=1 python bench_ab_and_stacked.py --mode trace --prompt eng --out trace_<side>.json 2> trace_<side>.err
   ```
3. **Matched M1 Max vs M5 Max Per-Kernel & Wall Comparison (`fa7101c` `+diag`):**
   ```bash
   python profile_inkling_kernels.py --out-dir <out> --label <label>
   ```

## Numerical and Unit-Test Results

### C++ Unit Tests on Real `G13C C0` (`cooperative_matrix_f32_8=1`, `subgroup_size=32`)

- `omarchy_matmul_family_tests`: **2/2 test cases PASS (`106,879/106,879` assertions)**
  - Verifies `matmul_f32_coopmat_admitted(m, n)` boundary table and live GPU dispatch routing: `(8,2304,1)`, `(2,2304,1)`, `(4,16,256)`, `(32,64,1)` -> `MatmulF32`; `(16,16,16)`, `(64,64,64)` -> `MatmulF32Coopmat` / `MatmulDirectF32Nn`; `cube8` `1x8x8x8` -> `tiled` (`max_abs_err=0`).
- `omarchy_capability_sim_tests m1-honeykrisp-fork --test-case="*coopmat f32*"`: **1/1 PASS (`258/258` assertions)**
- `omarchy_capability_sim_tests m1-stock-no-coopmat --test-case="*coopmat f32*"`: **1/1 PASS (`258/258` assertions)**

### End-to-End Token Identity (`Inkling-2-Mini-4bit`, greedy argmax, 70-token `eng` prompt)

- **1-venv ABBA (`m1max-16`, 64 decode tokens):** all 4 arms (`A1`, `B1`, `B2`, `A2`) produced **64/64 bit-identical token IDs** (`sha256[:16] = e4973bd394e4114d`, first 8 tokens `[200001, 200008, 371, 150409, 149884, 161646, 149878, 172859]`).
- **Matched M1 Max / M5 Max profiler runs (`5` steady-state decode tokens):** `5/5` bit-identical tokens `[150409, 149884, 161646, 149878, 172859]` across default and `MLX_OMARCHY_NO_COOPMAT=1` on both machines.

## Backend Dispatch Trace (`m1max-16`, 1 steady-state decode step)

| Arm | Source commit | Total GPU dispatches | CPU tensor dispatches | `MatmulF32Coopmat` (`kernel=24`) | `MatmulF32` (`kernel=23`) |
| --- | --- | ---: | ---: | ---: | ---: |
| Before | `7914c1713` | `10,468` | `0` | `152` | `328` |
| After | `77225d1e4` | `10,468` | `0` | `0` | `480` |

All `152` narrow depth-attention projections (`M=2..8, N=1, K=2304`) moved cleanly from `MatmulF32Coopmat` to `MatmulF32` with zero CPU tensor dispatches.

## Timing and Thermal Procedure

- **Host quiescence (`m1max-16`):** Serialized under the GPU queue guard with `quiet-host` settle (`SETTLE runnable=0.3700`), `FOREIGN-GPU-USED count=0`, `GPU-TIMEOUTS before=5 after=5 delta=0`, >29 GiB available memory.
- **Measurement separation:** Prefill and steady-state 64-token decode are reported separately; isolated microbenchmarks run after warmup before decode in each arm.
- **Interleaving:** `A1 (before) -> B1 (after) -> B2 (after) -> A2 (before)` in one venv to cancel thermal drift.

### 1-Venv ABBA Results on 16-inch Apple M1 Max (`G13C C0`)

| Arm | Commit | Prefill (tok/s) | Decode (tok/s) | Median step (ms) | `f32_8x2304x1` (us) | `f32_512x512x512` (us) | 64-tok SHA-256[:16] |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `A1` (before) | `7914c1713` | `51.61` | `5.362` | `185.77` | `907.09` | `100.46` | `e4973bd394e4114d` |
| `B1` (after) | `77225d1e4` | `56.01` | `7.753` | `127.89` | `396.03` | `94.99` | `e4973bd394e4114d` |
| `B2` (after) | `77225d1e4` | `55.95` | `7.673` | `128.91` | `372.51` | `98.73` | `e4973bd394e4114d` |
| `A2` (before) | `7914c1713` | `51.68` | `5.338` | `186.22` | `913.88` | `130.14` | `e4973bd394e4114d` |
| **Mean Before** | `7914c1713` | **`51.65`** | **`5.350`** | **`186.00`** | **`910.49`** | **`115.30`** | `e4973bd394e4114d` |
| **Mean After** | `77225d1e4` | **`55.98`** | **`7.713`** | **`128.40`** | **`384.27`** | **`96.86`** | `e4973bd394e4114d` |
| **Delta** | — | **`+8.4%`** | **`+44.2%` (`1.442x`)** | **`-57.60 ms`** | **`2.37x` faster** | **preserved** | **64/64 identical** |

### Matched M5 Max (`G17C B1`) vs M1 Max (`G13C C0`) Profile Comparison (`fa7101c` `+diag`)

Measured with the same `profile_inkling_kernels.py` script (`70`-token prompt, `5` steady-state decode tokens, warm steady-state medians, power reading `25.22 W` on `m1max-16` and `20.67 W` on `m5max`):

| Machine | Default (ms/tok) | Default (tok/s) | Narrow shapes off coopmat (ms/tok) | Off coopmat (tok/s) | Speedup | Isolated `8x2304x1` `dt1` (us) | Tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 16-inch M1 Max (`G13C C0`) | `184.65` | `5.416` | `128.14` | `7.804` | `+44.1%` (`-56.51 ms`) | `927.6` | `5/5` identical |
| M5 Max (`G17C B1`, no-CLPC baseline) | `374.39` | `2.671` | `220.97` | `4.525` | `+69.4%` (`-153.42 ms`) | `1,965.9` | `5/5` identical |

## Vulkan Device Reopen Result

- **1-venv ABBA (`m1max-16`, `7914c1713` / `77225d1e4`):** 6 consecutive fresh-process Vulkan device open/close cycles (`A1`, `B1`, `B2`, `A2`, `trace_before`, `trace_after`) completed cleanly with `GPU-TIMEOUTS delta=0`.
- **Explicit reopen smoke (`profile_inkling_kernels.py`):**
  - `m1max-16`: `REOPEN_OK ver=0.32.4.dev202612011702+diag.fa7101c sum=64.0`
  - `m5max`: `REOPEN_OK ver=0.32.4.dev202612011702+diag.fa7101c sum=64.0`
