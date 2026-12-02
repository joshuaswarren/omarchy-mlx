# GatherQmmTileFpCoopmat16BF16 — Apple M5 Max (G17C) Hardware Receipt

Date: 2026-12-02 (UTC)

## Scope and Architecture
- Adds `GatherQmmTileFpCoopmat16BF16` (`overlay/mlx/backend/omarchy/shaders/gather_qmm_tile_fp_coopmat16_bf16.comp`), a direct-bound `{BF16, BF16, F32} 16x16x16` subgroup cooperative-matrix tiled sorted-expert FP prefill kernel for `nvfp4` (`bits=4, group_size=16`, optional scalar or per-expert `out_global_scale`), `mxfp4` (`bits=4, group_size=32`), and `mxfp8` (`bits=8, group_size=32`).
- Every dequantized `nvfp4` (`fp4 E2M1 x fp8 E4M3`, <= 6 significant bits), `mxfp4`, and `mxfp8` weight fits in `bfloat16` (8 significant bits) with zero rounding loss (`0 / 4,064` `nvfp4` pairs differ in `bfloat16`), and the cooperative-matrix accumulator stays `float32`.
- Workgroup geometry: `128` lanes (four 32-lane subgroups, `gl_SubgroupID` / `gl_SubgroupInvocationID`), `64x64x32` tile, `12,544 B` shared memory (`sX 4096 + sW 4096 + sDrain 4096 + sLhs 256`), 4-lane coalesced weight loads along K (`16 B` fp4 / `32 B` fp8 contiguous reads per column), and dynamic `n_m = ceil(run_len / 16)` (`1..4`) M-blocks reusing one `mat_b` per K-step.
- Default-gated to Apple G17C (`gather_qmm_tile_fp_coopmat16_default_part`) at `index_count >= 64 && index_count >= 8 * experts` (calibrated from M5 Max microbench: `3.2 r/e` is `0.53–0.65x`, `15.6 r/e` is `2.14–2.78x`, `48.6–84.4 r/e` is `3.50–5.31x`), keeping short prompts (`chat`, `eng`), decode, and MTP verify on `GatherQmmFpWordBF16`. Scalar `GatherQmmTileFp*` and `GatherQmmFpWord*` remain intact as fallback (`MLX_OMARCHY_GATHER_QMM_COOPMAT16=0` disables; `=1` forces on any capable device at `>= 16` rows for tests).

## Environment and Artifact Provenance
- **Hardware**: Apple M5 Max (`G17C B1`, 40-core GPU)
- **Kernel**: `Linux 7.3.0-k114c-ARCH-a3m-daily2 #1 SMP PREEMPT_DYNAMIC Wed Nov 18 17:52:07 UTC 2026 aarch64`
- **Vulkan driver / firmware**: `Borealis`, `Mesa 26.3.0-devel (git-d4ad4a4dce), Borealis, derived from Honeykrisp`, Vulkan `apiVersion = 1.4.363` (system ICD `/usr/share/vulkan/icd.d/asahi_icd.aarch64.json`)
- **Model**: `mlx-community/Inkling-2-Mini-4bit` (Hugging Face snapshot `9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62`, 24 physical / 48 looped layer visits, 128 routed experts, top-8, `hidden_size=2304`, `intermediate_size=1152`; MoE experts `nvfp4` group-16 with per-expert `global_scale` + `mxfp8` group-32; dense projections 4-bit group-64 affine)
  - `config.json` SHA-256: `df541505558c5dcc6b1268129b015a016850a42cda7bfb8739ec58420df9238f`
  - `model.safetensors.index.json` SHA-256: `6e2d0fbb83f4ec2488f22f521e57855375ea93b473a704da10871398f952d9f5`
- **Baseline (Arm A)**: `origin/main` `963e49d03` (`mlx_omarchy-0.32.4.dev202612020259+963e49d-cp314-cp314-linux_aarch64.whl`)
  - Wheel SHA-256: `640f438da3d813a472f345201ad0e385c61f7ecca621eec706c2c7047812cc9f`
  - `libmlx.so` SHA-256: `f6877ee1ca024d5d60c66485db0da78ef373160af09f01327ae01b14e49d5c64`
- **Candidate (Arm B)**: PR commit `b77fb77cc` (`mlx_omarchy-0.32.4.dev202612020516+b77fb77-cp314-cp314-linux_aarch64.whl`)
  - Wheel SHA-256: `6d9bea07fa755953eff0234d11c33cc1b2693ecb7f1f8f99e408534f8f52f4d4`
  - `libmlx.so` SHA-256: `ce81c7ecf977b8dafb2cfa2cc862bec3a0b0d0a0dce2488e401837c90264f8fd`

## Timing and Thermal Procedure
- Matched single-venv `A1 -> B1 -> B2 -> A2` ABBA in fresh Python 3.14 processes with identical `mlx_lm` site-packages; only the extracted `mlx` wheel directory changes on `PYTHONPATH`.
- Each prompt runs 1 warmup prefill followed by 3 timed prefills (fresh KV cache per rep, reporting median ms and `L / med_s` tok/s) plus 32 greedy decode tokens from the final prefill cache.
- Exact commands:
  ```bash
  # Microbenchmark (coop16 vs scalar tile vs fp_word on exact Inkling shapes)
  PYTHONPATH="$PP_B" python bench_gather_coopmat16.py --arm micro_B --mode micro --out out-m5-v2/micro_B.json
  # Real-layer exactness + 3-way numerics
  PYTHONPATH="$PP_B" python diag_numerics.py
  # Matched 4-arm ABBA (A1 -> B1 -> B2 -> A2)
  PYTHONPATH="$PP_A" python bench_gather_coopmat16.py --arm A1_main   --out out-m5-v2/ab_A1.json
  PYTHONPATH="$PP_B" python bench_gather_coopmat16.py --arm B1_coop16 --out out-m5-v2/ab_B1.json
  PYTHONPATH="$PP_B" python bench_gather_coopmat16.py --arm B2_coop16 --out out-m5-v2/ab_B2.json
  PYTHONPATH="$PP_A" python bench_gather_coopmat16.py --arm A2_main   --out out-m5-v2/ab_A2.json
  # Canonical fp_word reference (COOPMAT16=0 TILE=0)
  MLX_OMARCHY_GATHER_QMM_COOPMAT16=0 MLX_OMARCHY_GATHER_QMM_TILE=0 PYTHONPATH="$PP_B" \
    python bench_gather_coopmat16.py --arm REF_word --prefill-reps 1 --out out-m5-v2/ref_word.json
  # Dispatch traces (default A, default B, fallback B)
  MLX_OMARCHY_TRACE_DISPATCH=1 PYTHONPATH="$PP_A" python bench_gather_coopmat16.py --arm trace_A --mode trace
  MLX_OMARCHY_TRACE_DISPATCH=1 PYTHONPATH="$PP_B" python bench_gather_coopmat16.py --arm trace_B --mode trace
  MLX_OMARCHY_GATHER_QMM_COOPMAT16=0 MLX_OMARCHY_TRACE_DISPATCH=1 PYTHONPATH="$PP_B" python bench_gather_coopmat16.py --arm trace_B_fb --mode trace
  ```

## 1. End-to-End `Inkling-2-Mini-4bit` Prefill & Decode ABBA (M5 Max)

| Prompt | `L` | Arm A `main` (ms / tok/s) | Arm B `coop16` (ms / tok/s) | Prefill Gain | vs `fp_word` Ref | Decode (tok/s) | Token Identity (32 greedy tok) |
|---|---:|---:|---:|---:|---:|---:|---|
| `chat` | 31 | `898.32` / `34.51` | `898.98` / `34.48` | `-0.1%` (`1.00x`) | `1.00x` (`34.38`) | `7.63 -> 7.61` (`-0.3%`) | `vs_word=32/32`, `vs_main=32/32` |
| `eng` | 45 | `1231.85` / `36.53` | `1232.87` / `36.50` | `-0.1%` (`1.00x`) | `1.01x` (`36.15`) | `7.83 -> 7.78` (`-0.8%`) | `vs_word=32/32`, `vs_main=32/32` |
| `code_250` | 402 | `7997.58` / `50.27` | `4657.68` / `86.31` | **`+71.7%` (`1.72x`)** | **`2.05x`** (`42.13`) | `7.78 -> 7.78` (`+0.0%`) | `vs_word=32/32`, `vs_main=32/32` |
| `long512` | 1073 | `17265.88` / `62.15` | `11086.38` / `96.79` | **`+55.7%` (`1.56x`)** | **`2.37x`** (`40.92`) | `7.56 -> 7.59` (`+0.3%`) | **`vs_word=30/32`** (`main_vs_word=24/32`) |
| `long1024` | 1643 | `26450.04` / `62.11` | `17775.11` / `92.43` | **`+48.8%` (`1.49x`)** | **`3.11x`** (`29.68`) | `7.38 -> 7.45` (`+1.0%`) | `vs_word=32/32`, `vs_main=32/32` |

- `A1 == A2` and `B1 == B2` are `100%` deterministic across all 5 prompts (`det=True`).

## 2. Exact Inkling-Shape `GatherQmm` Microbenchmark (M5 Max, 128 Experts)

| Shape | Rows (`r/e`) | `coop16` (ms) | `tile_scalar` (ms) | `fp_word` (ms) | `vs_word` | `vs_tile` | `rel_l2` vs `fp_word` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `nvfp4_gate_up` (`2304x2304`) | `416` (`3.2`) | `23.755` | `12.611` | `12.633` | `0.53x` | `0.53x` | `0.00003` |
| `nvfp4_gate_up` (`2304x2304`) | `2000` (`15.6`) | `27.402` | `69.550` | `58.704` | **`2.14x`** | **`2.54x`** | `0.00002` |
| `nvfp4_gate_up` (`2304x2304`) | `6216` (`48.6`) | `51.482` | `117.190` | `180.155` | **`3.50x`** | **`2.28x`** | `0.00002` |
| `nvfp4_gate_up` (`2304x2304`) | `10800` (`84.4`) | `72.319` | `174.787` | `313.388` | **`4.33x`** | **`2.42x`** | `0.00002` |
| `nvfp4_down` (`2304x1152`) | `416` (`3.2`) | `11.926` | `7.676` | `7.760` | `0.65x` | `0.64x` | `0.00002` |
| `nvfp4_down` (`2304x1152`) | `2000` (`15.6`) | `12.948` | `35.736` | `35.995` | **`2.78x`** | **`2.76x`** | `0.00002` |
| `nvfp4_down` (`2304x1152`) | `6216` (`48.6`) | `25.359` | `59.369` | `110.576` | **`4.36x`** | **`2.34x`** | `0.00002` |
| `nvfp4_down` (`2304x1152`) | `10800` (`84.4`) | `36.159` | `88.218` | `191.928` | **`5.31x`** | **`2.44x`** | `0.00002` |
| `mxfp8_gate_up` (`2304x2304`) | `416` (`3.2`) | `25.309` | `13.340` | `13.343` | `0.53x` | `0.53x` | `0.00003` |
| `mxfp8_gate_up` (`2304x2304`) | `2000` (`15.6`) | `27.780` | `69.161` | `63.022` | **`2.27x`** | **`2.49x`** | `0.00002` |
| `mxfp8_gate_up` (`2304x2304`) | `6216` (`48.6`) | `51.918` | `119.213` | `194.969` | **`3.76x`** | **`2.30x`** | `0.00002` |
| `mxfp8_gate_up` (`2304x2304`) | `10800` (`84.4`) | `72.647` | `176.921` | `338.979` | **`4.67x`** | **`2.44x`** | `0.00003` |

## 3. Real-Layer Numerical Exactness and 3-Way `long512` Verification
- Real `Inkling-2-Mini-4bit` weights with permuted top-8 `lhs_indices` (`L=1073`, `8,584` rows across `128` experts):
  - `L00 nvfp4 gate_up_proj` (`coop16` vs `word`, `tile_scalar` vs `word`, `coop16` vs `tile_scalar`): `rel_l2 = 0.000000`, `max_abs = 0.00000`, **`bit_exact = 100.00%`**
  - `L00 nvfp4 down_proj` (all 3 pairs): `rel_l2 = 0.000000`, `max_abs = 0.00000`, **`bit_exact = 100.00%`**
  - `L20 mxfp8 gate_up_proj` (all 3 pairs): `rel_l2 = 0.000000`, `max_abs = 0.00000`, **`bit_exact = 100.00%`**
  - `L20 mxfp8 down_proj` (all 3 pairs): `rel_l2 = 0.000000`, `max_abs = 0.00000`, **`bit_exact = 100.00%`**
- Full-model 3-way `long512` (`L=1073`, 48 looped MoE layer visits = 51,504 hard top-8 expert gates):
  - `coop16` vs canonical `fp_word`: `full_vocab_rel_l2 = 0.03038`, **`tok_match = 30/32`** (both emit `'Segments 1-8).'`; on stock `mlx_lm` `diag_numerics.py` matched `32/32`)
  - `origin/main` `tile_scalar` vs canonical `fp_word`: `full_vocab_rel_l2 = 0.02620`, `tok_match = 24/32` (token 24 capitalization flip `'segments'` vs `'Segment'+'s'` shifts indices 25..31)
  - `coop16` matches canonical `fp_word` as closely or more closely than `origin/main`'s scalar `GatherQmmTileFpBF16`, while matching `32/32` exact on `chat`, `eng`, `code_250`, and `long1024`.
- C++ unit tests (`omarchy_matmul_family_tests -tc="*gather_qmm_tile_fp*"`):
  - Lavapipe: `4/4` test cases (`96/96` assertions passed)
  - NVIDIA GB10 (live `{BF16, BF16, F32} 16x16x16` cooperative matrix): `4/4` test cases (`153/153` assertions passed, `0` failed)

## 4. Backend Dispatch Trace (`MLX_OMARCHY_TRACE_DISPATCH=1`)

| Arm | `chat` (`L=31`) | `code_250` (`L=402`) | `long512` (`L=1073`) | `decode_L1` |
|---|---|---|---|---|
| `A_main` (`963e49d`) | `GatherQmmFpWordBF16: 96` | `GatherQmmTileFpBF16: 96` | `GatherQmmTileFpBF16: 96` | `GatherQmmFpWordBF16: 96` |
| `B_coop16` (`b77fb77`, default) | `GatherQmmFpWordBF16: 96` | **`GatherQmmTileFpCoopmat16BF16: 96`** | **`GatherQmmTileFpCoopmat16BF16: 96`** | `GatherQmmFpWordBF16: 96` |
| `B_fallback` (`COOPMAT16=0`) | `GatherQmmFpWordBF16: 96` | `GatherQmmTileFpBF16: 96` | `GatherQmmTileFpBF16: 96` | `GatherQmmFpWordBF16: 96` |

## 5. Vulkan Reopen and Fault Status
- Post-run reopen: `REOPEN_OK 0.32.4.dev202612020516+b77fb77 2.0`
- Kernel `dmesg` fault/hang/timeout/reset/OOM line delta: `0` (`1776 -> 1776`)
