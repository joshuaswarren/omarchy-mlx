# Receipt: Scalarized 1W/2W Split for `QmmVecQ4WordSubgroupBatch{4,8}BF16`

- **Date**: 2026-12-02 (UTC)
- **PR**: `joshuaswarren/omarchy-mlx#1507`
- **Base (`A`)**: `19ea53e65` (`0.32.4.dev202612020724+19ea53e`, `libmlx.so` SHA-256 `a312b48ef9c646913d2b9fae314d4864456cce66754149784dbc3cde304f845a`)
- **Candidate (`B`)**: `6e45bf3e1` (`0.32.4.dev202612020823+6e45bf3`, `libmlx.so` SHA-256 `c8a5dca5e2fb76ae745f9d5506b8015bf581fd4506bb963a419d0b74ad062ac0`)
- **Model**: `mlx-community/Inkling-2-Mini-4bit` (`HF` snapshot `9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62`, `model_type: inkling2_loop`, quantization `bits=4, group_size=64, mode=affine`, `bf16` activations, `MTP` speculative verify at `gamma=4,5,7` -> `L=5,6,8` plus `PLAIN` `M=1` control)
- **Author-Model**: `google/gemini-4-neon`

## Model, Quantization, and Harness Hashes

- **Model & Quantization (`mlx-community/Inkling-2-Mini-4bit`, rev `9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62`)**:
  - `config.json` (`bits=4`, `group_size=64`, `mode=affine`): SHA-256 `df541505558c5dcc6b1268129b015a016850a42cda7bfb8739ec58420df9238f`
  - `model.safetensors.index.json`: SHA-256 `6e2d0fbb83f4ec2488f22f521e57855375ea93b473a704da10871398f952d9f5`
  - `tokenizer_config.json`: SHA-256 `2090107583ef1cd15a08cb644e3218dafe62f29dbadf5c8026839d13b8b24dde`
  - `mtp.safetensors` (MTP draft weights): SHA-256 `7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2`
- **Wheels & Native Library (`libmlx.so`)**:
  - Base `A` wheel (`19ea53e65`): SHA-256 `ab721b3cf071673aa19402a908d41fee9096498a3c29495e3680739b589122d1`, `libmlx.so` SHA-256 `a312b48ef9c646913d2b9fae314d4864456cce66754149784dbc3cde304f845a`
  - Candidate `B` wheel (`6e45bf3e1`): SHA-256 `024f3758b99abc39bdf350bf7098bd84e5da54b253f41f7cd1734245cf976c9d`, `libmlx.so` SHA-256 `c8a5dca5e2fb76ae745f9d5506b8015bf581fd4506bb963a419d0b74ad062ac0`
- **Shared `mlx_lm` Overlay & Benchmark Scripts (identical across A and B)**:
  - `mlx_lm/models/inkling2/layers.py`: SHA-256 `1a63b70c2ba12328143a54527c16eca1006c22d47d0e5ce367e3e6c5f130e7f9`
  - `mlx_lm/models/inkling2/model.py`: SHA-256 `c42e3424c0e0af8f53378f1f41f56a4ec5dc49c912653c13508af6f883b655b8`
  - `mlx_lm/layers/moe.py`: SHA-256 `e26139d212a10043d5cd226f04af0b4b5a509be6c2f2f0b98283a31c1e711705`
  - `mlx_lm/models/inkling2/mtp.py`: SHA-256 `6352bc0a9a854551a2d9f4283b54d793552e0414853ace4d4a9d00e54f94a425`
  - Harness scripts (archived in the private run bundle): `run_qmm_batch8_abba.sh` (`9078b06e7e013db6ab27475a06e9d44165d1c701da81066a0d4e0bcdc2e397a1`), `bench_wave5_full.py` (`f58e5568f0ef4d3b50491679d52f6e2f03f7176bf72bee61111f07552e4590f9`), `bench_qmm_batch8_screen.py` (`8a38dcb37bbb925ccba69f9a214b30e293887829b8eb533f4809b9b9aa16f9ae`).

## Exact Benchmark Commands & Workload Specification

All runs used `MLX_OMARCHY_NO_MLXLM_WARNING=1` with no other `MLX_OMARCHY_*` overrides (all routing defaults active). Base `A` (`PP_A="$WORK/mlx-A:$WORK/sp:$BASE_SP"`) and candidate `B` (`PP_B="$WORK/mlx-B:$WORK/sp:$BASE_SP"`) swapped only the unpacked `mlx` wheel directory inside the same Python 3.14 virtualenv:

```bash
# 1. Matched 4-arm ABBA (greedy 64 tokens per prompt/gamma; prompts: chat, code, eng; modes: PLAIN, g4, g5, g7)
PYTHONPATH="$PP_A" "$BASE_PY" bench_wave5_full.py --arm A1_main    --mtp-weights "$MTP" --out "$OUT/ab_A1.json"
PYTHONPATH="$PP_B" "$BASE_PY" bench_wave5_full.py --arm B1_b8split --mtp-weights "$MTP" --out "$OUT/ab_B1.json"
PYTHONPATH="$PP_B" "$BASE_PY" bench_wave5_full.py --arm B2_b8split --mtp-weights "$MTP" --out "$OUT/ab_B2.json"
PYTHONPATH="$PP_A" "$BASE_PY" bench_wave5_full.py --arm A2_main    --mtp-weights "$MTP" --out "$OUT/ab_A2.json"

# 2. Verify-only dispatch traces at L=5 and L=8
MLX_OMARCHY_TRACE_DISPATCH=1 PYTHONPATH="$PP_A" "$BASE_PY" bench_wave5_full.py --arm trace_A --mode trace_verify --trace-Ls 5,8 --out "$OUT/trace_A.json" 2>"$OUT/trace_A.err"
MLX_OMARCHY_TRACE_DISPATCH=1 PYTHONPATH="$PP_B" "$BASE_PY" bench_wave5_full.py --arm trace_B --mode trace_verify --trace-Ls 5,8 --out "$OUT/trace_B.json" 2>"$OUT/trace_B.err"

# 3. Matched per-shape kernel microbench + 54-case bit-exactness check
#    Shapes: 3072x2304 (x96), 1024x2304 (x96), 2304x3072 (x48), 384x2304 (x48),
#            24x2304 (x48), 32x2304 (x16), 201024x2304 (x1), 6144x2048 (x0)
#    Weights: mx.quantize(normal((N,K), f32, seed=5000+N%997)*0.05, group_size=64, bits=4, mode="affine") with bf16 scales/biases
#    Inputs:  normal((1,M,K), f32, seed=6000+M).astype(bf16), M in {4,5,6,8}; warmup=3, reps=7, iters=16 (4 for N>32768)
#    Exactness: 9 shapes ({3072x2304,1024x2304,2304x3072,384x2304,24x2304,32x2304,6144x2048,520x2048,130x448}) x M={2,4,5,6,7,8}
#               checked bit-equal (mx.array_equal) against concatenated M=1 slices
PYTHONPATH="$PP_A" "$BASE_PY" bench_qmm_batch8_screen.py --label micro_A --skip-exact --ms 4,5,6,8 --reps 7 --iters 16 --out "$OUT/micro_A.json"
PYTHONPATH="$PP_B" "$BASE_PY" bench_qmm_batch8_screen.py --label micro_B              --ms 4,5,6,8 --reps 7 --iters 16 --out "$OUT/micro_B.json"

# 4. Fresh-process Vulkan reopen check
PYTHONPATH="$PP_B" "$BASE_PY" -c 'import mlx.core as mx; x = mx.ones((4,), dtype=mx.float32); mx.eval(x + x); print("REOPEN_OK", mx.__version__, float((x + x)[0].item()))'

# 5. In-tree C++ unit test (covers K%512!=0 W1 dispatch trace and bit-exactness vs M=1 reference)
./omarchy_qmv_batch_tests
```

- **Prompts used in `bench_wave5_full.py` (greedy decoding, 64 generated tokens per arm)**:
  - `chat`: `"Explain in three concise bullet points why speculative decoding speeds up autoregressive LLM inference without changing the output distribution."`
  - `code`: `"Review this Python code for bugs, edge cases, and time complexity, then provide a corrected version:"` followed by `binary_search`, `fib`, and `merge_sort` snippets.
  - `eng`: `"You are designing a fault-tolerant distributed key-value store with Raft consensus. Describe how log compaction via snapshots interacts with slow followers, and list two concrete invariants that prevent data loss during leader elections."`

## Summary

Eliminated all 11 `OpVariable Function` local arrays (~296 B/lane scratch stack) from `overlay/mlx/backend/omarchy/shaders/qmm_vec.comp`'s `QMM_VEC_BATCH` path (`11 -> 0` `OpVariable Function` across all 4 batch shaders) and split dedicated 1-word (`QMM_BATCH_1W_ONLY`, for `K % 512 != 0 || N % 8 != 0`) and 2-word (`QMM_BATCH_2W_ONLY`, for `K % 512 == 0 && N % 8 == 0`) builds (`QmmVecQ4WordSubgroupBatch{4,8}W1BF16` + `QmmVecQ4WordSubgroupBatch{4,8}BF16`) so non-512-multiple `K` shapes (`K=2304`, 305/353 dispatches per Inkling verify step) do not reserve dead-branch `nb` registers on Apple AGX.

- **Apple M1 Max (G13C C0, Honeykrisp)**:
  - **Kernel microbench (Inkling-weighted across all 353 verify dispatches)**: **`1.23x–1.31x`** faster (`-19.0%` to `-23.9%`), peaking at **`1.60x`** on `3072×2304 M=4` (`74.3 -> 46.5 us`) and **`1.59x`** on `lm_head 201024×2304 M=4` (`3210.1 -> 2022.5 us`).
  - **End-to-end Inkling-2-Mini-4bit MTP decode (4-arm ABBA, `A1->B1->B2->A2`)**: **all 9 MTP arms win `+2.49%` to `+3.19%` tok/s** (`verify_ms_med` `-1.79%` to `-2.43%`), e.g. `code g5` `33.54 -> 34.49 tok/s` (`+2.84%`), `code g7` `30.24 -> 31.20 tok/s` (`+3.19%`). `PLAIN` (`M=1`, untouched) stays within noise (`-0.73%` to `+0.57%`).
  - **Correctness**: `54/54` micro bit-exact (`0` mismatches vs single-row `M=1` reference across `M={2,4,5,6,7,8}` and 9 shapes); `64/64` tokens identical (`ident=True`) on all 12 end-to-end arms.
- **Apple M5 Max (G17C B1, Borealis)**:
  - **Kernel microbench (Inkling-weighted)**: **flat within noise** (`M=4` `20.96 -> 21.66 ms` `0.97x`, `M=5` `24.87 -> 24.94 ms` `1.00x`, `M=6` `27.64 -> 27.61 ms` `1.00x`, `M=8` `32.77 -> 32.91 ms` `1.00x`; `3072×2304 M=8` `125.4 -> 125.9 us`, `lm_head M=8` `7312.5 -> 7282.0 us`).
  - **End-to-end Inkling-2-Mini-4bit MTP decode (4-arm ABBA, `A1->B1->B2->A2`)**: **plainly flat within noise** (`-0.35%` to `+0.40%` tok/s, `verify_ms_med` `-0.14%` to `+0.33%`; e.g. `code g5` `21.22 -> 21.22 tok/s`, `code g7` `18.79 -> 18.87 tok/s`).
  - **Correctness**: `54/54` micro bit-exact (`0` mismatches); `64/64` tokens identical (`ident=True`) on all 12 end-to-end arms.
  - **Root cause of the M1 Max vs M5 Max split**: On G13C (M1 Max), keeping dead-branch `nb` state in the unified shader pushed register usage past the 64 half-register occupancy cliff; splitting 1W/2W restores occupancy. On G17C (M5 Max / Borealis), scalar `QmmVecQ4WordSubgroupBatch*` scales linearly with `M` (`~31.6–35.8 GB/s` at `M=8` vs `46.9–55.9 GB/s` on M1 Max) because it is scalar-ALU bound rather than occupancy-cliff bound; cutting `M=5..8` verify cost on M5 Max requires routing off scalar FMA onto cooperative-matrix (`QmmPrefillCoopmat*`), tracked as a separate follow-up.

## Measurement Protocol & Thermal / Isolation Controls

Both hosts ran the exact same wheel-only-swap harness (`run_qmm_batch8_abba.sh`, single shared Python 3.14 virtualenv and identical `mlx_lm` overlay; only `mlx` wheel directory swapped via `PYTHONPATH`):

- **Arm ordering**: 4-arm matched ABBA (`A1 -> B1 -> B2 -> A2`), each arm running in a fresh Python process and asserting exact `mx.__version__` (`+19ea53e` vs `+6e45bf3`) and `libmlx.so` SHA-256 prefix (`a312b48ef9c64691` vs `c8a5dca5e2fb76ae`).
- **Warmup & pacing**: Each arm executes an unmeasured model load + prompt prefill + warmup decode before recording 64 generated tokens per prompt (`chat`, `code`, `eng`) across `PLAIN` and `gamma={4,5,7}` (`12` sub-arms per process; `~65 s` per arm on M1 Max, `~84 s` per arm on M5 Max).
- **Thermal & host isolation**: Sole GPU tenant on both machines; stock passive/automatic cooling with no external thermal manipulation; symmetric `A1/B1/B2/A2` ordering cancels monotonic thermal drift. Measured within-group ABBA drift confirms tight stability on both hosts:
  - **Apple M1 Max**: `verify` max drift `A=0.46%`, `B=0.20%`; `decode` max drift `A=0.83%`, `B=1.02%`.
  - **Apple M5 Max**: `verify` max drift `A=0.38%`, `B=0.36%`; `decode` max drift `A=1.01%`, `B=0.65%`.
- **Health & dispatch checks**: After the ABBA, both runs captured `MLX_OMARCHY_TRACE_DISPATCH=1` verify traces at `L=5` and `L=8` (`2,134` dispatches unchanged; `353` `QmmVecQ4WordSubgroupBatch8BF16` split cleanly into `305` `Batch8W1BF16` + `48` `Batch8BF16`), ran the 54-case micro bit-exactness + per-shape microbench (`bench_qmm_batch8_screen.py`), verified fresh-process Vulkan reopen (`REOPEN_OK`), and recorded `dmesg` fault/timeout/reset line deltas.

---

## Host 1: Apple M1 Max (`G13C C0`, 16-inch MacBook Pro)

- **Kernel / Driver**: Linux `7.1.12-2-20261103.2-lab-ARCH`, Vulkan `1.4.362`, `Honeykrisp` (`Mesa 26.3.0-devel (git-1650fc1a33)`)
- **Boot ID**: `ef5c9356-33f0-4a43-8cb9-3f1f21a8128b`
- **Timestamps (UTC)**: start `08:47:36Z`, `A1` `08:47:42Z`, `B1` `08:48:49Z`, `B2` `08:49:54Z`, `A2` `08:50:59Z`, traces `08:52:04Z–08:52:19Z`, micro `08:52:19Z–08:52:22Z`, done `08:52:22Z`
- **Health**: `REOPEN_OK`, `dmesg` fault/reset lines `40 -> 40` (`delta=0`), `54/54` micro bit-exact, `12/12` arms `64/64` identical tokens.

### End-to-End Inkling-2-Mini-4bit Decode (Apple M1 Max, 4-arm ABBA)

| Prompt | Mode | A1 / A2 tok/s | A mean | B1 / B2 tok/s | B mean | tok/s Δ | Verify ms (A → B) | Verify Δ | Token SHA16 (all 4 arms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `chat` | `PLAIN` | 21.59 / 21.77 | 21.68 | 21.63 / 21.41 | 21.52 | -0.73% | — | — | `2f1dc7c1f83bda73` |
| `chat` | `g4` (`L=5`) | 22.19 / 22.19 | 22.19 | 22.76 / 22.87 | 22.81 | **+2.81%** | 105.06 → 103.06 | -1.91% | `2f1dc7c1f83bda73` |
| `chat` | `g5` (`L=6`) | 20.63 / 20.62 | 20.63 | 21.14 / 21.15 | 21.14 | **+2.49%** | 119.51 → 117.07 | -2.04% | `2f1dc7c1f83bda73` |
| `chat` | `g7` (`L=8`) | 17.61 / 17.66 | 17.64 | 18.20 / 18.14 | 18.17 | **+3.02%** | 148.53 → 145.02 | -2.36% | `2f1dc7c1f83bda73` |
| `code` | `PLAIN` | 20.67 / 20.81 | 20.74 | 20.83 / 20.75 | 20.79 | +0.24% | — | — | `6921e2acf6671c16` |
| `code` | `g4` (`L=5`) | 29.85 / 29.82 | 29.84 | 30.70 / 30.73 | 30.72 | **+2.95%** | 106.70 → 104.58 | -2.00% | `6921e2acf6671c16` |
| `code` | `g5` (`L=6`) | 33.52 / 33.56 | 33.54 | 34.47 / 34.51 | 34.49 | **+2.84%** | 121.56 → 119.04 | -2.07% | `6921e2acf6671c16` |
| `code` | `g7` (`L=8`) | 30.12 / 30.35 | 30.24 | 31.26 / 31.14 | 31.20 | **+3.19%** | 151.08 → 147.42 | -2.43% | `6921e2acf6671c16` |
| `eng` | `PLAIN` | 21.64 / 21.68 | 21.66 | 21.73 / 21.83 | 21.78 | +0.57% | — | — | `f859ec22660f1e49` |
| `eng` | `g4` (`L=5`) | 22.02 / 21.96 | 21.99 | 22.53 / 22.61 | 22.57 | **+2.61%** | 104.97 → 103.10 | -1.79% | `f859ec22660f1e49` |
| `eng` | `g5` (`L=6`) | 22.13 / 22.26 | 22.20 | 22.90 / 22.76 | 22.83 | **+2.85%** | 119.66 → 116.97 | -2.24% | `f859ec22660f1e49` |
| `eng` | `g7` (`L=8`) | 19.14 / 19.05 | 19.09 | 19.63 / 19.64 | 19.64 | **+2.86%** | 148.56 → 145.27 | -2.22% | `f859ec22660f1e49` |

### Kernel Microbench (Apple M1 Max, Inkling-weighted & key shapes)

| Batch `M` | Inkling-weighted sum (A → B) | Speedup | `3072×2304` (×96) | `1024×2304` (×96) | `2304×3072` (×48) | `lm_head 201024×2304` (×1) |
|---|---:|---:|---:|---:|---:|---:|
| `M=4` | 17.17 → 13.07 ms (-23.9%) | **1.31x** | 74.3 → 46.5 us (**1.60x**) | 28.1 → 24.8 us (1.13x) | 48.1 → 43.6 us (1.10x) | 3210.1 → 2022.5 us (**1.59x**) |
| `M=5` | 21.95 → 17.30 ms (-21.2%) | **1.27x** | 99.7 → 64.5 us (**1.55x**) | 31.3 → 27.9 us (1.12x) | 65.3 → 62.1 us (1.05x) | 4287.7 → 3431.1 us (**1.25x**) |
| `M=6` | 23.58 → 19.11 ms (-19.0%) | **1.23x** | 102.4 → 71.6 us (**1.43x**) | 34.6 → 30.9 us (1.12x) | 73.1 → 71.2 us (1.03x) | 4853.3 → 3839.8 us (**1.26x**) |
| `M=8` | 28.92 → 22.59 ms (-21.9%) | **1.28x** | 125.7 → 84.8 us (**1.48x**) | 46.8 → 37.4 us (**1.25x**) | 87.3 → 84.6 us (1.03x) | 6048.1 → 4664.2 us (**1.30x**) |

---

## Host 2: Apple M5 Max (`G17C B1`, Borealis)

- **Kernel / Driver**: Linux `7.3.0-k114c-ARCH-a3m-daily2`, Vulkan `1.4.363`, `Borealis` (`Mesa 26.3.0-devel (git-d4ad4a4dce), Borealis, derived from Honeykrisp`)
- **Boot ID**: `838f1c9c-abd9-4566-8768-01b331accfd6`
- **Timestamps (UTC)**: start `09:02:55Z`, `A1` `09:02:59Z`, `B1` `09:04:23Z`, `B2` `09:05:47Z`, `A2` `09:07:11Z`, traces `09:08:35Z–09:08:49Z`, micro `09:08:49Z–09:08:53Z`, done `09:08:53Z`
- **Health**: `REOPEN_OK`, `dmesg` fault/reset lines `1812 -> 1788` (`delta=-24`, ring-buffer scroll; 0 new faults), `54/54` micro bit-exact, `12/12` arms `64/64` identical tokens.

### End-to-End Inkling-2-Mini-4bit Decode (Apple M5 Max, 4-arm ABBA — Flat Within Noise)

| Prompt | Mode | A1 / A2 tok/s | A mean | B1 / B2 tok/s | B mean | tok/s Δ | Verify ms (A → B) | Verify Δ | Token SHA16 (all 4 arms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `chat` | `PLAIN` | 13.47 / 13.46 | 13.46 | 13.47 / 13.38 | 13.43 | -0.27% | — | — | `2f1dc7c1f83bda73` |
| `chat` | `g4` (`L=5`) | 14.74 / 14.66 | 14.70 | 14.66 / 14.72 | 14.69 | -0.07% | 167.36 → 167.69 | +0.19% | `2f1dc7c1f83bda73` |
| `chat` | `g5` (`L=6`) | 13.44 / 13.49 | 13.46 | 13.45 / 13.44 | 13.44 | -0.16% | 191.66 → 191.81 | +0.08% | `2f1dc7c1f83bda73` |
| `chat` | `g7` (`L=8`) | 11.46 / 11.49 | 11.48 | 11.47 / 11.45 | 11.46 | -0.17% | 236.44 → 236.63 | +0.08% | `2f1dc7c1f83bda73` |
| `code` | `PLAIN` | 13.20 / 13.19 | 13.19 | 13.23 / 13.22 | 13.23 | +0.26% | — | — | `6921e2acf6671c16` |
| `code` | `g4` (`L=5`) | 18.88 / 18.92 | 18.90 | 18.99 / 18.94 | 18.96 | +0.34% | 170.31 → 170.17 | -0.09% | `6921e2acf6671c16` |
| `code` | `g5` (`L=6`) | 21.26 / 21.17 | 21.22 | 21.19 / 21.24 | 21.22 | -0.00% | 194.09 → 194.17 | +0.04% | `6921e2acf6671c16` |
| `code` | `g7` (`L=8`) | 18.88 / 18.70 | 18.79 | 18.91 / 18.82 | 18.87 | +0.40% | 242.08 → 241.75 | -0.14% | `6921e2acf6671c16` |
| `eng` | `PLAIN` | 13.39 / 13.25 | 13.32 | 13.43 / 13.39 | 13.41 | +0.67% | — | — | `cd542f5ab5b02806` |
| `eng` | `g4` (`L=5`) | 15.24 / 15.28 | 15.26 | 15.19 / 15.22 | 15.21 | -0.35% | 167.09 → 167.64 | +0.33% | `cd542f5ab5b02806` |
| `eng` | `g5` (`L=6`) | 14.62 / 14.62 | 14.62 | 14.57 / 14.63 | 14.60 | -0.14% | 191.44 → 191.57 | +0.07% | `cd542f5ab5b02806` |
| `eng` | `g7` (`L=8`) | 12.68 / 12.64 | 12.66 | 12.66 / 12.67 | 12.67 | +0.06% | 236.38 → 236.37 | -0.01% | `cd542f5ab5b02806` |

### Kernel Microbench (Apple M5 Max, Inkling-weighted & key shapes — Flat)

| Batch `M` | Inkling-weighted sum (A → B) | Speedup | `3072×2304` (×96) | `1024×2304` (×96) | `2304×3072` (×48) | `lm_head 201024×2304` (×1) |
|---|---:|---:|---:|---:|---:|---:|
| `M=4` | 20.96 → 21.66 ms (+3.3%) | 0.97x | 77.8 → 77.4 us (1.00x) | 35.6 → 41.2 us (0.86x) | 74.3 → 74.6 us (1.00x) | 4205.4 → 4143.9 us (1.01x) |
| `M=5` | 24.87 → 24.94 ms (+0.3%) | 1.00x | 94.6 → 95.8 us (0.99x) | 41.5 → 41.8 us (0.99x) | 84.7 → 85.9 us (0.99x) | 5298.0 → 5264.0 us (1.01x) |
| `M=6` | 27.64 → 27.61 ms (-0.1%) | 1.00x | 104.4 → 103.8 us (1.01x) | 46.5 → 46.5 us (1.00x) | 96.1 → 96.0 us (1.00x) | 5961.0 → 5946.1 us (1.00x) |
| `M=8` | 32.77 → 32.91 ms (+0.4%) | 1.00x | 125.4 → 125.9 us (1.00x) | 53.3 → 53.6 us (1.00x) | 115.5 → 117.5 us (0.98x) | 7312.5 → 7282.0 us (1.00x) |

- **M5 Max `QMV_SMALL_T=0` coopmat control probe** (`MLX_OMARCHY_QMV_SMALL_T=0` on `6e45bf3e1`, same `bench_qmm_batch8_screen.py --skip-exact`): summed Inkling-weighted latency across `M={4,5,6,8}` was `106.38 ms` on default `QMV_SMALL_T=8` (`Batch8`) vs `204.02 ms` (`0.52x`) on `QMV_SMALL_T=0` (`QmmPrefillCoopmatM16*`), `203.44 ms` (`0.52x`) with `MLX_OMARCHY_QMM_M16_LDSPAD=1`, `198.43 ms` (`0.54x`) with `+CHUNK=1`, and `203.52 ms` (`0.52x`) with `MLX_OMARCHY_QMM_COOPMAT_WG_PER_CORE=0`. This confirms the shipped 8×8×8 FP32 coopmat route is ~2× slower than `Batch8` at `M=4..8` on M5 Max.

## Verification & Unit Tests

- `scripts/check_compute_kernel_wiring.py`: PASS (`QmmVecQ4WordSubgroupBatch4W1BF16` and `QmmVecQ4WordSubgroupBatch8W1BF16` wired cleanly in `CMakeLists.txt`, `compute.h`, `compute.cpp`, `primitives.cpp`).
- `overlay/tests/omarchy/test_qmv_batch.cpp` (`omarchy_qmv_batch_tests`): added `K % 512 != 0` (`K=2304` / `K=448`) bit-exactness + dispatch-trace test case; all tests PASS.
- GitHub Actions CI on `6e45bf3e1`: `10/10` checks `SUCCESS`.
