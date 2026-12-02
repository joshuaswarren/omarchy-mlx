# Receipt: `GatherQmmFp4WordBF16` Shared-Memory LUT 4-Bit FP Gather-QMM (`nvfp4` / `mxfp4`)

Date: 2026-12-02 UTC
PR: `joshuaswarren/omarchy-mlx#1535`
Author-Model: `google/gemini-4-neon`

## 1. Motivation & Baseline Profile

Single-step GPU dispatch profiling of `mlx-community/Inkling-2-Mini-4bit` on Apple M5 Max (`G17C B1`, Borealis) at `main` (`259f407`) identified `GatherQmmFpWordBF16` (`96` calls/step across 48 MoE layers: `w13` `[128, 2304, 2304]` + `w2` `[128, 2304, 1152]`, `top_k=8`, 44 NVFP4 layers + 4 MXFP8 layers) as the single largest kernel in both plain decode and MTP verify:

- `decode_M1`: `22.96 ms` / `83.75 ms` GPU span (`27.4%`)
- `verify_L5`: `94.15 ms` / `198.18 ms` GPU span (`47.5%`)
- `verify_L8`: `148.50 ms` / `267.61 ms` GPU span (`55.5%`)

SPIR-V disassembly of `gather_qmm_fp_word.comp` (`2,140` lines) showed `877` bitwise/shift instructions (`323 AND + 284 SHL + 196 OR + 74 SHR`) unpacking `nvfp4` E2M1 nibble pairs and FP8 scales inline across 4 rows per subgroup while carrying dead `mxfp8` branches.

`GatherQmmFp4WordBF16` (`overlay/mlx/backend/omarchy/shaders/gather_qmm_fp4_word.comp`) is a dedicated 4-bit (`nvfp4` / `mxfp4`) `bfloat16` word-gather kernel using 2 KiB of cooperative workgroup shared memory (`shared uint s_fp4[256]` via `packHalf2x16` + `shared float s_scale[256]`) and the exact right-nested `float32` `dot16_f32` FMA accumulation order of `GatherQmmFpWordBF16` (`1,095` SPIR-V lines, `0` `OpVariable Function` spills, `133` bitops — `6.6x` fewer bitops, zero `shaderFloat16` dependency). It is on by default when `max_compute_shared_memory_size >= 2048` (`MLX_OMARCHY_GATHER_QMM_FP4_LUT=0` restores `GatherQmmFpWordBF16`).

## 2. Environment & Provenance

| Field | Value |
|---|---|
| Hardware | Apple M5 Max (`G17C B1`) |
| Kernel | `Linux 7.3.0-k114c-ARCH-a3m-daily2 #1 SMP PREEMPT_DYNAMIC Wed Nov 18 17:52:07 UTC 2026 aarch64` |
| Boot ID | `838f1c9c-abd9-4566-8768-01b331accfd6` |
| Vulkan / Mesa | Vulkan `1.4.363`, `Mesa 26.3.0-devel (git-d4ad4a4dce), Borealis` |
| Base commit (`A`) | `d9a4697cb` (`0.32.4.dev202612021227+d9a4697`) |
| Candidate commit (`B`) | `f532cbb28` (`0.32.4.dev202612021244+f532cbb`) |
| Base wheel SHA-256 | `0a7812fca80f5fe7b436ab41d282babe7a8d1c364a5d7e3e9ae1905e17c1de16` |
| Candidate wheel SHA-256 | `c4bad78020aa70521ab6dde57f6e307b09ea091bdfb08a09dd6b125c968b92e8` |
| Base `libmlx.so` SHA-256 | `6602d329bf2db32a7d377f11cac1ec7fe428815c97c8f985da6e9be74dd7dadc` |
| Candidate `libmlx.so` SHA-256 | `01e0c8708b8b0911c3479b7600c0af6cd54c595a4fc783eb37ffaa6bbd631098` |
| Model | `mlx-community/Inkling-2-Mini-4bit` (HF rev `9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62`) |
| `config.json` SHA-256 | `df541505558c5dcc6b1268129b015a016850a42cda7bfb8739ec58420df9238f` |
| `model.safetensors.index.json` SHA-256 | `6e2d0fbb83f4ec2488f22f521e57855375ea93b473a704da10871398f952d9f5` |
| `tokenizer_config.json` SHA-256 | `2090107583ef1cd15a08cb644e3218dafe62f29dbadf5c8026839d13b8b24dde` |
| `mtp.safetensors` SHA-256 | `7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2` |
| Overlay `layers.py` SHA-256 | `1a63b70c2ba12328143a54527c16eca1006c22d47d0e5ce367e3e6c5f130e7f9` |
| Overlay `model.py` SHA-256 | `c42e3424c0e0af8f53378f1f41f56a4ec5dc49c912653c13508af6f883b655b8` |
| Overlay `moe.py` SHA-256 | `e26139d212a10043d5cd226f04af0b4b5a509be6c2f2f0b98283a31c1e711705` |
| Overlay `mtp.py` SHA-256 | `6352bc0a9a854551a2d9f4283b54d793552e0414853ace4d4a9d00e54f94a425` |
| Harness `run_gfp4_abba.sh` SHA-256 | `8be69fb9af60aa56ab03da09c1778a9960a54e0b7c58c7999ef905602ce83059` |
| Harness `bench_wave5_full.py` SHA-256 | `f58e5568f0ef4d3b50491679d52f6e2f03f7176bf72bee61111f07552e4590f9` |
| Harness `bench_gather_fp_screen.py` SHA-256 | `7204e8e5986ee2275829e5ce1a21db3aed86f4c89fd9dea84e9955ea31a3fe1a` |

## 3. Procedure & Exact Commands

Sole-tenant matched single-venv 4-arm ABBA (`A1 -> B1 -> B2 -> A2`, `2026-12-02T12:53:42Z` to `12:59:32Z`), swapping only the extracted `mlx` wheel directory on `PYTHONPATH` while holding Python 3.14, `mlx-lm` overlay, model weights, prompts (`chat`, `code`, `eng`), and greedy decode length (`64` tokens, `temperature=0`) identical:

```bash
# 1. Matched 4-arm ABBA (A1 -> B1 -> B2 -> A2)
PYTHONPATH="$PP_A" "$BASE_PY" bench_wave5_full.py --arm A1_main   --mtp-weights "$MTP" --out out-m5/ab_A1.json
PYTHONPATH="$PP_B" "$BASE_PY" bench_wave5_full.py --arm B1_fp4lut --mtp-weights "$MTP" --out out-m5/ab_B1.json
PYTHONPATH="$PP_B" "$BASE_PY" bench_wave5_full.py --arm B2_fp4lut --mtp-weights "$MTP" --out out-m5/ab_B2.json
PYTHONPATH="$PP_A" "$BASE_PY" bench_wave5_full.py --arm A2_main   --mtp-weights "$MTP" --out out-m5/ab_A2.json

# 2. Verify-only dispatch traces (L=5 and L=8)
MLX_OMARCHY_TRACE_DISPATCH=1 PYTHONPATH="$PP_A" "$BASE_PY" bench_wave5_full.py --arm trace_A --mode trace_verify --trace-Ls 5,8 --out out-m5/trace_A.json
MLX_OMARCHY_TRACE_DISPATCH=1 PYTHONPATH="$PP_B" "$BASE_PY" bench_wave5_full.py --arm trace_B --mode trace_verify --trace-Ls 5,8 --out out-m5/trace_B.json

# 3. Matched per-shape NVFP4 microbench & bit-exactness check
PYTHONPATH="$PP_A" "$BASE_PY" bench_gather_fp_screen.py --label micro_A --ref-dir "$REF" --save-ref --out out-m5/micro_A.json
PYTHONPATH="$PP_B" "$BASE_PY" bench_gather_fp_screen.py --label micro_B --ref-dir "$REF"            --out out-m5/micro_B.json

# 4. Vulkan reopen check
PYTHONPATH="$PP_B" "$BASE_PY" -c 'import mlx.core as mx; x = mx.ones((4,), dtype=mx.float32); mx.eval(x + x); print("REOPEN_OK", mx.__version__, float((x + x)[0].item()))'
```

Thermal / drift stability across the ABBA bracket:
- Max `A1` vs `A2` verify drift: **`0.26%`**; max `B1` vs `B2` verify drift: **`0.50%`**
- Max `A1` vs `A2` decode drift: **`0.85%`**; max `B1` vs `B2` decode drift: **`1.27%`**

## 4. End-to-End 4-Arm ABBA Results (Apple M5 Max, `Inkling-2-Mini-4bit`)

Every arm produced **`64/64` identical greedy tokens (`ident=True`)** and identical `mean_accepted` across all four runs (`A1`, `B1`, `B2`, `A2`):

| Prompt | Arm | Base `A` (`A1`/`A2`, mean) | Cand `B` (`B1`/`B2`, mean) | Verify Delta | E2E `tok/s` Delta | Token SHA-16 (`A1=A2=B1=B2`) |
|---|---|---:|---:|---:|---:|---|
| `chat` | `PLAIN` | `13.38 / 13.32` (`13.35`) | `13.77 / 13.72` (`13.75`) | step `74.53 -> 72.37 ms` | **`+2.94%`** | `2f1dc7c1f83bda73` |
| `chat` | `g4 (L=5)` | `14.70 / 14.73` (`14.72`), ver `167.80 ms` | `15.62 / 15.66` (`15.64`), ver `156.77 ms` | **`-6.57%` (`1.07x`)** | **`+6.28%`** | `2f1dc7c1f83bda73` (`acc=1.62`) |
| `chat` | `g5 (L=6)` | `13.44 / 13.43` (`13.44`), ver `192.06 ms` | `14.19 / 14.15` (`14.17`), ver `177.95 ms` | **`-7.34%` (`1.08x`)** | **`+5.48%`** | `2f1dc7c1f83bda73` (`acc=1.74`) |
| `chat` | `g7 (L=8)` | `11.49 / 11.49` (`11.49`), ver `236.46 ms` | `12.48 / 12.53` (`12.50`), ver `219.13 ms` | **`-7.33%` (`1.08x`)** | **`+8.81%`** | `2f1dc7c1f83bda73` (`acc=1.86`) |
| `code` | `PLAIN` | `13.17 / 13.13` (`13.15`) | `13.51 / 13.50` (`13.50`) | step `75.75 -> 73.70 ms` | **`+2.72%`** | `6921e2acf6671c16` |
| `code` | `g4 (L=5)` | `18.93 / 18.86` (`18.90`), ver `170.80 ms` | `20.12 / 20.07` (`20.09`), ver `159.52 ms` | **`-6.60%` (`1.07x`)** | **`+6.33%`** | `6921e2acf6671c16` (`acc=2.56`) |
| `code` | `g5 (L=6)` | `21.00 / 21.17` (`21.08`), ver `195.04 ms` | `22.09 / 22.03` (`22.06`), ver `181.77 ms` | **`-6.80%` (`1.07x`)** | **`+4.63%`** | `6921e2acf6671c16` (`acc=3.50`) |
| `code` | `g7 (L=8)` | `18.75 / 18.91` (`18.83`), ver `241.95 ms` | `20.45 / 20.43` (`20.44`), ver `223.61 ms` | **`-7.58%` (`1.08x`)** | **`+8.58%`** | `6921e2acf6671c16` (`acc=3.92`) |
| `eng` | `PLAIN` | `13.29 / 13.28` (`13.29`) | `13.61 / 13.71` (`13.66`) | step `74.84 -> 72.71 ms` | **`+2.79%`** | `cd542f5ab5b02806` |
| `eng` | `g4 (L=5)` | `15.04 / 15.16` (`15.10`), ver `168.57 ms` | `16.08 / 16.18` (`16.13`), ver `157.02 ms` | **`-6.85%` (`1.07x`)** | **`+6.84%`** | `cd542f5ab5b02806` (`acc=1.78`) |
| `eng` | `g5 (L=6)` | `14.62 / 14.51` (`14.57`), ver `191.83 ms` | `15.28 / 15.39` (`15.34`), ver `177.61 ms` | **`-7.42%` (`1.08x`)** | **`+5.30%`** | `cd542f5ab5b02806` (`acc=2.05`) |
| `eng` | `g7 (L=8)` | `12.60 / 12.62` (`12.61`), ver `237.06 ms` | `13.83 / 13.66` (`13.75`), ver `219.75 ms` | **`-7.31%` (`1.08x`)** | **`+9.05%`** | `cd542f5ab5b02806` (`acc=2.37`) |

## 5. Per-Shape NVFP4 Microbenchmark & Bit-Exact Verification

All four accuracy checks (`w13_m1` `18,432` elems, `w2_m1` `18,432` elems, `w13_l5` `92,160` elems, `odd_n` `4,144` elems; total `133,168` BF16 elements) matched `GatherQmmFpWordBF16` **bit-for-bit**:

- `bit_exact=True`, `diff_elems=0`, `max_abs=0.0`, `max_rel=0.0`

| Shape (`E=128, top_k=8, nvfp4`) | `L` | Base `A` (`med_us`, `GB/s`) | Cand `B` (`med_us`, `GB/s`) | Speedup |
|---|---:|---:|---:|---:|
| `w13` (`N=2304, K=2304`) | `1` | `263.85 us` (`90.5`) | `240.28 us` (`99.4`) | **`1.10x`** |
| `w13` (`N=2304, K=2304`) | `5` | `1,193.87 us` (`100.0`) | `1,035.61 us` (`115.3`) | **`1.15x`** |
| `w13` (`N=2304, K=2304`) | `8` | `1,994.73 us` (`95.8`) | `1,692.70 us` (`112.9`) | **`1.18x`** |
| `w2` (`N=2304, K=1152`) | `1` | `174.78 us` (`68.3`) | `153.22 us` (`78.0`) | **`1.14x`** |
| `w2` (`N=2304, K=1152`) | `5` | `740.90 us` (`80.6`) | `663.96 us` (`89.9`) | **`1.12x`** |
| `w2` (`N=2304, K=1152`) | `8` | `1,198.32 us` (`79.7`) | `1,067.83 us` (`89.5`) | **`1.12x`** |
| **48-layer total (`48 * (w13 + w2)`)** | `1` | `21.05 ms` | `18.89 ms` | **`1.11x` (`-10.3%`)** |
| **48-layer total (`48 * (w13 + w2)`)** | `5` | `92.87 ms` | `81.58 ms` | **`1.14x` (`-12.2%`)** |
| **48-layer total (`48 * (w13 + w2)`)** | `8` | `153.27 ms` | `132.51 ms` | **`1.16x` (`-13.5%`)** |

## 6. Dispatch Trace Proof

Verify-only dispatch counts (`total_disps = 2,134` at both `L=5` and `L=8`):

| Trace | `L` | `GatherQmmFpWordBF16` (`id=865`) | `GatherQmmFp4WordBF16` (`id=921`) | Notes |
|---|---:|---:|---:|---|
| `trace_A` (`d9a4697`) | `5` | `96` | `0` | 44 NVFP4 + 4 MXFP8 layers |
| `trace_B` (`f532cbb`) | `5` | `8` | `88` | All 44 NVFP4 layers (`88` disps) moved to `GatherQmmFp4WordBF16`; 4 MXFP8 layers (`8` disps) stay on `GatherQmmFpWordBF16` |
| `trace_A` (`d9a4697`) | `8` | `96` | `0` | 44 NVFP4 + 4 MXFP8 layers |
| `trace_B` (`f532cbb`) | `8` | `8` | `88` | Exact match |

## 7. Recovery, Stability & CI

- **Vulkan reopen**: `REOPEN_OK 0.32.4.dev202612021244+f532cbb 2.0`
- **Kernel dmesg fault/timeout/hang/OOM lines**: `before=1860`, `after=1860`, **`delta=0`**
- **Automated unit tests (`overlay/tests/omarchy/test_matmul_family.cpp`)**: verifies `GatherQmmFp4WordBF16` dispatch on both `nvfp4` and `mxfp4`, element-wise bit-equality (`CHECK_EQ(got[i], legacy_vals[i])`) vs `GatherQmmFpWordBF16`, `MLX_OMARCHY_GATHER_QMM_FP4_LUT=0` fallback, and large-magnitude `|x| ~ 1024` safety.
- **CI**: `10/10` checks green on `f532cbb28`.
