# Subgroup-parallel `InklingMoeRouterTopKSg32F32` decode speedup (PR #1471)

- Date: `2026-12-02`
- Baseline commit: `bf2035e0c` (`origin/main`)
- Candidate commit: `9b1d0f11d` (sealed cp314 wheel `0.32.4.dev202612020115+9b1d0f1`)
- Motivation: Per-kernel decode profiling of `Inkling-2-Mini-4bit` at `bf2035e0c` on Apple M5 Max (`G17C B1`) showed `InklingMoeRouterTopKF32` (`48` dispatches/tok, `grid=(1,1,1)`, `1,117.6 us` median) consuming `54.03 ms` (`38.1%`) of total decode GPU time (`141.73 ms/tok`) due to a single-thread `if (tid == 0u)` loop with dynamically indexed scratch-spilling local arrays.

## Hardware and software identity

### Primary target: Apple M5 Max (`G17C B1`)

- Host: `<host-m5>` (Apple M5 Max, G17C B1)
- Kernel: `Linux <host-m5> 7.3.0-k114c-ARCH-a3m-daily2 #1 SMP PREEMPT_DYNAMIC Wed Nov 18 17:52:07 UTC 2026 aarch64 GNU/Linux`
- Vulkan API: `1.4.363`
- Vulkan device: `Apple M5 Max (G17C B1)`
- Vulkan driver: `Borealis`, `Mesa 26.3.0-devel (git-d4ad4a4dce), Borealis, derived from Honeykrisp`

### Secondary target (QmmVecQ4 lookahead evaluation + combined lever): 16-inch Apple M1 Max (`G13C C0`)

- Host: `<host-m1max>` (16-inch Apple M1 Max, G13C C0)
- Kernel: `Linux <host-m1max> 7.1.12-2-20261103.2-lab-ARCH #3 SMP PREEMPT_DYNAMIC Tue Nov  3 08:18:50 UTC 2026 aarch64 GNU/Linux`
- Vulkan API: `1.4.362`
- Vulkan device: `Apple M1 Max (G13C C0)`
- Vulkan driver: `Honeykrisp`, `Mesa 26.3.0-devel (git-1650fc1a33)`

### Model and quantization hashes

- Model: `mlx-community/Inkling-2-Mini-4bit` (snapshot `9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62`; `nvfp4` g16 + `mxfp8` g32 routed experts, affine 4-bit g64 dense projections)
  - `config.json` SHA-256: `df541505558c5dcc6b1268129b015a016850a42cda7bfb8739ec58420df9238f`
  - `model.safetensors.index.json` SHA-256: `6e2d0fbb83f4ec2488f22f521e57855375ea93b473a704da10871398f952d9f5`
  - `model-00001-of-00004.safetensors`: `2e51f82d978af1ee86e899f6a20ab1e13ea16256d2f7c435cc200680d688d8ec`
  - `model-00002-of-00004.safetensors`: `34055bc7f80403eae61911ea47ede7fb3ccf5bce098472f940606bf9945a73a3`
  - `model-00003-of-00004.safetensors`: `99fff9b3a485daee7dbf309caf77b2805cab6d7e529efee2b9f090ec439c8eb7`
  - `model-00004-of-00004.safetensors`: `760cbed0fa51b69be20427da7cb1953043b664da717cc4413836468c8dbe3685`
- MTP draft weights (`mtp.safetensors`) SHA-256: `7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2`

## Build provenance (two distinct sealed wheels)

| Arm | Wheel version | Wheel SHA-256 | `libmlx.so` SHA-256 (prefix) |
| --- | --- | --- | --- |
| BEFORE (`A1`, `A2`) | `0.32.4.dev202612012335+bf2035e` | `759a1a91f522570a89fa5e138ba1a8d183c5fb1da50d32305181b52dd2aab988` | `5930e5e1e9443d6b` |
| AFTER (`B1`, `B2`, clean head `9b1d0f11d`) | `0.32.4.dev202612020115+9b1d0f1` | `5102306f8b488167663c92e4d5128c3804e6d6abf0745a0399e904d977effae0` | `728008a7b3c65f4b` |

Wheel RECORD verification (`zipfile` RECORD SHA-256 vs unpacked binary SHA-256, harness commit `9b1d0f11d`):
- BEFORE wheel (`0.32.4.dev202612012335+bf2035e`):
  - `mlx/lib/libmlx.so` SHA-256: `5930e5e1e9443d6b159b9f5edaeac394f6d0340acc9cd88d947aad8b2106d01f` (`record_match=true`, verified via `scripts/mlx_provenance.py` on `<host-m1max>`: `"verified": "match"`, `"version_match": true`)
  - `mlx/core.cpython-314-aarch64-linux-gnu.so` SHA-256: `63e3eedd24043a2fd9e5677ae6177a66c4b866b9337aa26688a2a4ae1b466b1a` (`record_match=true`)
- AFTER wheel (`0.32.4.dev202612020115+9b1d0f1`):
  - `mlx/lib/libmlx.so` SHA-256: `728008a7b3c65f4b0540c12193d5a3744d22a61ef3d9ade09d7810751ca6fc4d` (`record_match=true`)
  - `mlx/core.cpython-314-aarch64-linux-gnu.so` SHA-256: `63e3eedd24043a2fd9e5677ae6177a66c4b866b9337aa26688a2a4ae1b466b1a` (`record_match=true`)

Per-arm runtime provenance emitted by `bench_m5_decode_abba.py` (hashing the loaded `mlx/lib/libmlx.so` directly inside each Python process; distinct stamps & binary digests asserted before reporting):

```text
PROVENANCE {'arm': 'A1_before', 'mx_version': '0.32.4.dev202612012335+bf2035e', 'libmlx_path': '<work>/mlx-before/mlx/lib/libmlx.so', 'libmlx_sha16': '5930e5e1e9443d6b', 'device': 'Device(gpu, 0)'}
PROVENANCE {'arm': 'B1_after',  'mx_version': '0.32.4.dev202612020115+9b1d0f1', 'libmlx_path': '<work>/mlx-after/mlx/lib/libmlx.so',  'libmlx_sha16': '728008a7b3c65f4b', 'device': 'Device(gpu, 0)'}
PROVENANCE {'arm': 'B2_after',  'mx_version': '0.32.4.dev202612020115+9b1d0f1', 'libmlx_path': '<work>/mlx-after/mlx/lib/libmlx.so',  'libmlx_sha16': '728008a7b3c65f4b', 'device': 'Device(gpu, 0)'}
PROVENANCE {'arm': 'A2_before', 'mx_version': '0.32.4.dev202612012335+bf2035e', 'libmlx_path': '<work>/mlx-before/mlx/lib/libmlx.so', 'libmlx_sha16': '5930e5e1e9443d6b', 'device': 'Device(gpu, 0)'}
```

## Command, timing, and thermal procedure

Matched symmetric 4-arm ABBA (`A1_before`, `B1_after`, `B2_after`, `A2_before`) on a single boot of a quiescent machine with identical kernel, Vulkan ICD, Python 3.14 runtime, and Wave 4 `mlx_lm` model files, alternating only the unpacked `mlx-omarchy` wheel on `PYTHONPATH`. Symmetric `A1/B1/B2/A2` interleaving cancels monotonic thermal drift; steady-state per-arm values remained within 0.3% across repeated arms (`eng` plain `A1=7.80 / A2=7.81 tok/s`, `B1=13.00 / B2=13.02 tok/s`; `code` plain `A1=7.74 / A2=7.75 tok/s`, `B1=12.84 / B2=12.85 tok/s`; `chat` plain `A1=7.82 / A2=7.80 tok/s`, `B1=13.01 / B2=12.97 tok/s`):

```bash
PYTHONPATH="<wheel-dir>:<patched-mlx_lm-dir>:<site-packages>" \
  python3 bench_m5_decode_abba.py --arm <arm> --out <out.json>
```

Prefill and steady-state 64-token greedy decode are measured and reported separately. Both plain decode and full-stack MTP (`g=5` on `eng`/`code`, `g=4` on `chat`) assert exact 64/64 greedy token bit-identity across all four arms.

## Matched 4-arm ABBA results on Apple M5 Max (`G17C B1`, `bf2035e` vs `9b1d0f1`)

### End-to-end `Inkling-2-Mini-4bit` decode & prefill

| Workload | BEFORE mean (tok/s) | AFTER mean (tok/s) | Speedup | BEFORE -> AFTER median (ms/tok) | Prefill (tok/s) | Token SHA-256 prefix (all 4 arms) | Bit-identical |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `eng` plain (64-tok) | `7.81` | **`13.01`** | **`1.667x`** (`+66.7%`) | `127.65 -> 76.50` (`-51.15 ms`) | `37.4 -> 37.4` | `4e55220c716d2363` | Yes (64/64) |
| `code` plain (64-tok) | `7.75` | **`12.85`** | **`1.658x`** (`+65.8%`) | `128.50 -> 77.35` (`-51.15 ms`) | `42.2 -> 42.2` | `0bcc529e88a1a909` | Yes (64/64) |
| `chat` plain (64-tok) | `7.81` | **`12.99`** | **`1.663x`** (`+66.3%`) | `127.70 -> 76.55` (`-51.15 ms`) | `33.9 -> 33.9` | `5e8023f0dd8dbd16` | Yes (64/64) |
| `eng` MTP `g=5` (64-tok) | `14.64` | **`18.42`** | **`1.258x`** (`+25.8%`) | — | — | `4e55220c716d2363` | Yes (64/64) |
| `code` MTP `g=5` (64-tok) | `15.56` | **`19.23`** | **`1.236x`** (`+23.6%`) | — | — | `0bcc529e88a1a909` | Yes (64/64) |
| `chat` MTP `g=4` (64-tok) | `10.39` | **`13.25`** | **`1.275x`** (`+27.5%`) | — | — | `5e8023f0dd8dbd16` | Yes (64/64) |

- Per-arm plain decode steadiness (`A1 / B1 / B2 / A2`):
  - `eng`: `7.80 / 13.00 / 13.02 / 7.81 tok/s` (`127.7 / 76.5 / 76.5 / 127.6 ms`)
  - `code`: `7.74 / 12.84 / 12.85 / 7.75 tok/s` (`128.5 / 77.4 / 77.3 / 128.5 ms`)
  - `chat`: `7.82 / 13.01 / 12.97 / 7.80 tok/s` (`127.6 / 76.5 / 76.6 / 127.8 ms`)
- Per-arm MTP steadiness (`A1 / B1 / B2 / A2`):
  - `eng` (`g=5`): `14.65 / 18.45 / 18.38 / 14.63 tok/s`
  - `code` (`g=5`): `15.53 / 19.30 / 19.16 / 15.58 tok/s`
  - `chat` (`g=4`): `10.40 / 13.26 / 13.23 / 10.37 tok/s`
- `ALL_M5_DECODE_ABBA_CHECKS_PASSED`

### Baseline dispatch trace (motivation, `bf2035e0c`, `decode_eng_1tok`, Apple M5 Max)

```text
=== M5 BF2035E0 decode_eng_1tok (disps=1370, sum_dt1=141.73 ms, gpu_buf=129.62 ms/tok) ===
   54.03 ms ( 38.1%) | n=  48 | med= 1117.6 us | grid=(1,1,1) | InklingMoeRouterTopKF32
   23.11 ms ( 16.3%) | n=  96 | med=  239.0 us | grid=(1152,1,1) | GatherQmmFpWordBF16
    5.53 ms (  3.9%) | n=  96 | med=   56.9 us | grid=(64,1,1) | InklingMessageGatePreDownBF16
    4.91 ms (  3.5%) | n=  48 | med=  101.6 us | grid=(32,1,1) | InklingMoeRouterScoresSg32F32
```

In `9b1d0f11d`, all 48 decode router-topk dispatches route to `InklingMoeRouterTopKSg32F32` (32-lane register-only `subgroupMax`/`subgroupMin` TopK with exact lowest-index tie-breaking, zero local-array scratch spills), recovering `-51.15 ms/tok` (94.7% of the `54.03 ms` router-topk stall) across all three prompts while keeping zero CPU tensor dispatches.

## Vulkan reopen recovery

```text
REOPEN_OK 0.32.4.dev202612020115+9b1d0f1 2.0
```

## C++ unit test verification

- `omarchy_sdpa_split_tests` (Lavapipe, `9b1d0f11d`): `24/24` test cases (`88,074/88,074` assertions) PASS, including exact lowest-index tie-break contracts at `E=128` and `E=256`.

## Appendix: Evaluated and dropped `QmmVecQ4` K-loop software-pipelined lookahead

A 1-iteration software-pipelined K-loop lookahead on `QmmVecQ4WordSubgroupBF16` (`qmm_vec.comp`) was implemented and evaluated via matched 4-arm 0-ULP ABBA (`bf2035e` vs `d353102`, wheel SHA-256 `6b3ce43fc20bb2ab5d65428c20bd19925675dfc99493a2138f19d24d9fd7605a`) on both Apple M1 Max (`G13C`, `W2`) and Apple M5 Max (`G17C B1`, `R2S16`):

| Shape (`N x K`) | 16-inch M1 Max (`W2`) BEFORE -> AFTER (GB/s) | M1 Max delta | M5 Max (`R2S16`) BEFORE -> AFTER (GB/s) | M5 Max delta | 0-ULP bit-identical |
| --- | ---: | ---: | ---: | ---: | --- |
| `4096 x 4096` | `51.3 -> 48.1` (`0.184 -> 0.197 ms`) | `-6.4%` | `34.8 -> 35.8` (`0.272 -> 0.264 ms`) | `+2.8%` | Yes (`83647827ef19d958`) |
| `12288 x 4096` | `113.2 -> 112.7` (`0.251 -> 0.252 ms`) | `-0.5%` | `74.0 -> 73.5` (`0.383 -> 0.386 ms`) | `-0.8%` | Yes (`32f334ec892de78d` / `369ad6f4508de7e7`) |
| `4096 x 12288` | `111.0 -> 109.4` (`0.255 -> 0.260 ms`) | `-1.6%` | `70.8 -> 65.7` (`0.400 -> 0.432 ms`) | `-7.3%` | Yes (`ffe9f191f9a32833`) |
| `2304 x 2304` | `19.5 -> 18.1` (`0.154 -> 0.166 ms`) | `-6.9%` | `12.6 -> 13.3` (`0.238 -> 0.225 ms`) | `+5.9%` | Yes (`4a838a7cf48a638f`) |
| `100512 x 2304` | `185.9 -> 171.4` (`0.702 -> 0.761 ms`) | `-7.8%` | `113.8 -> 114.1` (`1.147 -> 1.143 ms`) | `+0.3%` | Yes (`8ee911a9c688ed96` / `391ef45e5e30924a`) |

Because double-buffering `w`/`x`/`scale`/`bias` in registers reduced AGX warp occupancy and regressed all 5/5 shapes on 16-inch M1 Max (`-0.5%` to `-7.8%`) and `4096x12288` on M5 Max (`-7.3%`), the K-loop lookahead was dropped cleanly in `ada7f0d6d` / `9b1d0f11d`.

On 16-inch Apple M1 Max (`G13C C0`), the same `InklingMoeRouterTopKSg32F32` kernel (measured in `d353102` before dropping the lookahead, `REOPEN_OK`, `dmesg delta=0`) accelerated `Inkling-2-Mini-4bit` decode across all three prompts with 64/64 bit-identity: `eng` plain `15.61 -> 20.76 tok/s` (`1.330x`, MTP `24.66 -> 28.24`), `code` plain `14.83 -> 19.61 tok/s` (`1.322x`, MTP `23.53 -> 30.48`), `chat` plain `15.53 -> 20.93 tok/s` (`1.348x`, MTP `20.23 -> 24.60`).
