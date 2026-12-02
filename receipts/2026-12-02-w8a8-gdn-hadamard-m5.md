# M5 Max Fused Online Block-Hadamard (RHT) W8A8 NAX Prefill on Hybrid GatedDeltaNet Models Receipt

## Summary

Fuses an orthonormal online block-Hadamard transform with deterministic
SplitMix32 Rademacher sign flips directly into `fast::QuantizeInt8Act`
(`QuantizeInt8ActRht{F32,F16,BF16}Op`, single-pass `17 KiB` shared-memory
shader `shaders/quantize_int8_act_rht.comp`, zero extra global-memory
round-trips or intermediate BF16 rounding), and wires fused online RHT into
`serve/mlx_omarchy_serve/w8a8_prefill.py` for opt-in hybrid GatedDeltaNet
(`linear_attn`) models such as `mlx-community/Qwen3.5-9B-MLX-4bit`
(`MLX_OMARCHY_W8A8_ALLOW_GDN=1`). GatedDeltaNet models remain opt-in by default
to uphold the `>= 99%` top-1 agreement gate against the 4-bit reference.

Measured on Apple M5 Max (G17C B1) running Borealis with side-by-side NAX ICD
(`VK_ICD_FILENAMES` only):

- **Live M5 C++ tests (`omarchy_int8_matmul_tests`)**: **10/10 test cases PASS**
  on both M5 NAX `16x16x16` `s8s8->s32` and `MLX_OMARCHY_INT8_NAX=0` fallback
  (including new float64 WHT + Rademacher reference tests across `B=64..4096`
  and the `1000x` activation-outlier crush contract test; `89,900/89,900`
  assertions verified).
- **Fused `QuantizeInt8ActRhtBF16Op` microbenchmark (0-ULP bit-exact `exact=True`
  vs 12-pass unfused `mx.hadamard_transform` + `quantize_int8_act` across all
  4 shapes)**:
  - Activation quant + RHT speeds up **`2.92x–3.68x`** over unfused 12-pass
    (`4.442 -> 1.207 ms` at `2064x4096`, `11.327 -> 3.328 ms` at `2064x12288`).
  - End-to-end fused RHT + `Int8MatmulS8Coop16Op` reaches **`5.79 TIOP/s`
    (`2.08x` faster than 4-bit)** on `2064x12288x4096` (`74.746 -> 35.864 ms`)
    and **`5.23 TIOP/s` (`1.96x` faster than 4-bit)** on `2064x4096x4096`.
- **Activation outlier mitigation on `Qwen3.5-9B-MLX-4bit`**:
  - Online RHT (`B=4096`, deterministic Rademacher signs) crushes peak
    activation crest factor (`absmax / rms`) by **`25x–55x`**:
    - `layers.6.mlp.down_proj`: `crest 1,010.9 -> 18.4`, `err_pt 6.79% -> 0.86%`
    - `layers.6.linear_attn.out_proj`: `crest 423.3 -> 10.4`, `err_pt 4.10% -> 0.83%`
    - `layers.31.mlp.down_proj`: `crest 256.0 -> 10.0`, `err_pt 6.49% -> 0.93%`
    - `layers.11.self_attn.q_proj`: `crest 99.1 -> 4.0`, `err_pt 12.61% -> 0.60%`
- **`Qwen3.5-9B-MLX-4bit` opt-in GDN policy (`MLX_OMARCHY_W8A8_ALLOW_GDN=1`,
  `dense=128` MLP + `self_attn`, `5.31 GB` shadow, `B=4096`, `group=4096`,
  `hadamard_signs=True`, `linear_attn` kept in 4-bit, `min_prefill_tokens=256`)
  — Matched 4-Arm ABBA**:
  - **`arch512` (`656t`, non-repetitive `docs/architecture.md`)**:
    **`57.5 -> 67.1 tok/s` (`1.166x`, `11,407.4 -> 9,783.7 ms`)**, decode flat
    (`0.996x`), `vs_4bit KLD=0.00119` (`max=0.0028`), **`top1=100.0%`**,
    **`64/64` exact** (`sha=a0075786a1d309a3`); `vs_fp32 KLD=0.00110`,
    **`top1=100.0%`**.
  - **`arch2048` (`2064t`, non-repetitive `docs/architecture.md`)**:
    **`60.2 -> 68.4 tok/s` (`1.136x`, `34,304.6 -> 30,208.7 ms`)**, decode flat
    (`0.995x`), `vs_fp32 KLD=0.00175` (`max=0.0057`), **`top1=100.0%`**,
    **`64/64` exact** (`sha=4e1fe541aa37f6d6`, matching both `ref_4bit` and
    `exact_fp32` bit-for-bit); `vs_4bit KLD=0.00151` (`max=0.0055`),
    `top1=96.9%` (matching `exact_fp32` vs `ref_4bit`'s own `96.9%`),
    **`64/64` exact**.
  - **`eng` (`37t`), `code` (`225t`), `chat` (`46t`)**: flat (`0.989–1.001x`
    prefill, `0.994–1.001x` decode), `KLD=0.00000`, `100.0%` top-1, `64/64` exact.
- **Root-cause note on synthetic 13x/35x verbatim-repeated prompts**:
  The earlier synthetic `long512` (`Section 1..13` verbatim repeat) and
  `long2048` (`Part 1..35` verbatim repeat) prompts trigger a 1-ULP chaotic
  state in `Qwen3.5-9B`'s 24 GatedDeltaNet layers where even zero-quantization
  4-bit `QmmTileBF16` (`MLX_OMARCHY_NO_COOPMAT=1`) and `QmmPrefillCoopmatBF16`
  diverge from `exact_fp32` (`x.f32 @ dequant(W).f32.T`: `KLD=0.520/0.752`,
  `top1=87.5/84.4%` on `long512`; `KLD=0.353`, `top1=90.6%`, `dec64=57/64` on
  `long2048`), while `Int8MatmulS8Coop16Op` (`NAX=1` vs `NAX=0`) and GDN
  variants (`default` vs `no_hoist` vs `no_coopmat_gdn`) are `0.000000` KLD
  bit-exact. On real non-repetitive prose (`prose600`, `arch512`, `arch2048`),
  `exact_fp32`, `ref_4bit`, and fused-RHT W8A8 all converge tightly (`KLD <=
  0.00175`, `100.0%` top-1 vs `exact_fp32`, `64/64` exact decode vs `ref_4bit`).
- **Vulkan reopen**: `REOPEN_OK` on `0.32.4.dev202612020816+39f3ef42`.

## Environment & Provenance

| Field | Value |
| --- | --- |
| Hardware | Apple M5 Max (G17C B1), 128 GB unified memory (`host-m5`) |
| Kernel | `Linux <host-m5> 7.3.0-k114c-ARCH-a3m-daily2 #1 SMP PREEMPT_DYNAMIC Wed Nov 18 17:52:07 UTC 2026 aarch64 GNU/Linux` |
| Vulkan Device | `Apple M5 Max (G17C B1)` (`cooperative_matrix_s8_16 = 1`, `cooperative_matrix_f32_8 = 1`) |
| Vulkan Driver | `Borealis` — `Mesa 26.3.0-devel (git-e087c101e3), Borealis, derived from Honeykrisp` |
| Side-by-side ICD | `VK_ICD_FILENAMES=<nax-icd>/asahi_icd.json` (no system Mesa replacement) |
| Source commit (M5 sealed build) | `39f3ef42` |
| Sealed wheel | `mlx_omarchy-0.32.4.dev202612020816+39f3ef42-cp314-cp314-linux_aarch64.whl` |
| Wheel SHA-256 | `79555cc57a5766e4c777de45159b8e518a5883b7145046711e177fc4395ac160` |
| `libmlx.so` SHA-256 | `5d3e28610bae6c9520ff586f39aba5e8d9e46b6eb1a8153dfdf664159a550e45` (`RECORD` match: `True`) |
| `mlx/core...so` SHA-256 | `dc2dd2c7e5e4013432bdf9d0999c59f7840efef2823a017d6891bab54f7ba84b` (`RECORD` match: `True`) |
| Model | `mlx-community/Qwen3.5-9B-MLX-4bit`, snapshot `938d8919941c6e7efd3c7150eff7fe9d12afa631` |
| Non-repetitive long prompts | `docs/architecture.md` sliced to `640` / `2048` tokens + summary suffix (`arch512=656t`, `arch2048=2064t`) |
| Completion timestamp (UTC) | `2026-12-02T08:37:41Z` |

### Exact Commands

```bash
VK_ICD_FILENAMES=<nax-icd>/asahi_icd.json ./omarchy_int8_matmul_tests
VK_ICD_FILENAMES=<nax-icd>/asahi_icd.json MLX_OMARCHY_INT8_NAX=0 ./omarchy_int8_matmul_tests

VK_ICD_FILENAMES=<nax-icd>/asahi_icd.json MLX_OMARCHY_TRACE_DISPATCH=1 python -c "
import mlx.core as mx
x = mx.ones((64, 4096), dtype=mx.bfloat16)
w = mx.ones((64, 4096), dtype=mx.int8)
ws = mx.ones((64,), dtype=mx.float32); b = mx.zeros((64,), dtype=mx.float32)
mx.eval(x, w, ws, b)
xq, xs = mx.fast.quantize_int8_act(x, group=4096, hadamard_block=4096, hadamard_signs=True)
y = mx.fast.int8_matmul(xq, xs, w, ws, b, group=4096, swiglu=False)
mx.eval(y)
"

VK_ICD_FILENAMES=<nax-icd>/asahi_icd.json MLX_OMARCHY_NO_MLXLM_WARNING=1 \
  python bench_gdn_rht_abba.py \
    --model <hf-cache>/models--mlx-community--Qwen3.5-9B-MLX-4bit/snapshots/938d8919941c6e7efd3c7150eff7fe9d12afa631 \
    --arch-md docs/architecture.md \
    --out out-m5/m5_gdn_rht_abba.json --n-decode 64

VK_ICD_FILENAMES=<nax-icd>/asahi_icd.json python -c \
  "import mlx.core as mx; a = mx.ones((64, 64), dtype=mx.bfloat16); mx.eval(a + a); print('REOPEN_OK', mx.__version__, float((a+a)[0,0].item()))"
```

## Timing & Thermal Procedure

- **Host quiescence & thermal control**: Executed sequentially on an otherwise
  idle Apple M5 Max (`host-m5`) under an exclusive GPU lock with zero concurrent
  serving or benchmark workloads. End-to-end model comparisons use a symmetric
  4-arm **ABBA** schedule (`A1_4bit -> B1_rht_w8a8 -> B2_rht_w8a8 -> A2_4bit`)
  to cancel monotonic thermal drift across arms (`A1` vs `A2` prefill steadiness:
  `arch512` `57.8` vs `57.2 tok/s`, `arch2048` `60.3` vs `60.1 tok/s`).
- **Microbenchmark (`run_fused_rht_microbench`)**:
  - Inputs and rotated shadow weights are materialized via `mx.eval(...)` before
    timing; `mx.clear_cache()` runs between shapes.
  - Each timed kernel (`4-bit qmm`, unfused 12-pass RHT + quant, fused single-pass
    `QuantizeInt8ActRhtBF16Op`, and end-to-end RHT + `Int8MatmulS8Coop16Op`) runs
    **2 warmup** iterations followed by **8 timed** iterations.
  - Synchronization: wall-clock `time.perf_counter()` wraps dispatch and
    `mx.eval(out)` per iteration so GPU completion is included in every sample.
  - Aggregation: reported latency (`ms`) and throughput (`TIOP/s` =
    `2 * M * N * K / (ms * 1e9)`) use the **minimum** latency across timed
    iterations.
- **End-to-end ABBA & KLD (`bench_gdn_rht_abba.py`)**:
  - Warmup: one unmeasured `"Hello world"` prefill + 4-token decode runs after
    model load (`make_prompt_cache(model)`), followed by the `exact_fp32` ground
    truth reference runs for `arch512` and `arch2048` so all compute pipelines
    are compiled and warm before ABBA begins.
  - Synchronization: prefill latency wraps `logits = model(x, cache=cache); mx.eval(logits)`
    with `time.perf_counter()` on a fresh `make_prompt_cache(model)` per prompt.
    Decode runs **64 greedy tokens** (`n_decode=64`), synchronizing each of the
    63 incremental steps on `int(mx.argmax(step_logits[0, -1, :]).item())`, with
    `mx.clear_cache()` after each prompt.
  - Aggregation: ABBA summary reports the arithmetic mean of `(A1_4bit, A2_4bit)`
    vs `(B1_rht_w8a8, B2_rht_w8a8)`.
  - Quality: `KLD_mean`, `KLD_max`, `KLD_last`, and `top1_match` are computed in
    `float64` over the last 32 prompt-token logit distributions (`kld_tail=32`)
    comparing `B1_rht_w8a8` against both `A1_4bit` (`ref_4bit`) and `exact_fp32`
    (`x.f32 @ dequant(W).f32.T -> bf16`), plus 64-token greedy match count and
    SHA-256 prefix.

## Verification Gates

### 1. Live M5 C++ Tests & Dispatch Trace

- `omarchy_int8_matmul_tests` (NAX ON): **10/10 test cases PASS**
- `omarchy_int8_matmul_tests` (`MLX_OMARCHY_INT8_NAX=0`): **10/10 test cases PASS**
- `MLX_OMARCHY_TRACE_DISPATCH=1`: dispatches `QuantizeInt8ActRhtBF16Op` followed
  by `Int8MatmulS8Coop16Op` with zero CPU tensor dispatches.

### 2. Fused `QuantizeInt8ActRhtBF16Op` Microbenchmark (`39f3ef42`)

| Shape (`M x N x K`) | Quant Unfused -> Fused (`ms`, speedup, 0-ULP exact) | E2E 4-bit (`ms`) | E2E Unfused RHT (`ms`) | E2E Fused RHT (`ms` / `TIOP/s` / vs 4-bit) |
| --- | --- | --- | --- | --- |
| `qwen9b_656x4096x4096` | `1.570 -> 0.538` (**`2.92x`**, `True`) | `10.180` | `6.320` | **`5.386`** / `4.09` / **`1.89x`** |
| `qwen9b_2064x4096x4096` | `4.429 -> 1.244` (**`3.56x`**, `True`) | `26.028` | `16.235` | **`13.248`** / `5.23` / **`1.96x`** |
| `qwen9b_2064x12288x4096` | `4.442 -> 1.207` (**`3.68x`**, `True`) | `74.746` | `38.774` | **`35.864`** / **`5.79`** / **`2.08x`** |
| `qwen9b_2064x4096x12288` | `11.327 -> 3.328` (**`3.40x`**, `True`) | `77.730` | `58.476` | **`50.346`** / `4.13` / **`1.54x`** |

### 3. `Qwen3.5-9B-MLX-4bit` Opt-In Fused-RHT Matched 4-Arm ABBA (`dense=128`)

Opt-in GDN policy (`MLX_OMARCHY_W8A8_ALLOW_GDN=1`): `eligible_dense=128` (MLP +
`self_attn`; 72 `linear_attn` projections kept in 4-bit), `shadow=5.31 GB`
(`fits: 14.64 GB <= 52.37 GB budget`), built in `8.76 s`, `hadamard_block=4096`,
`group=4096`, `hadamard_signs=True`, `min_prefill_tokens=256`. GDN remains
opt-in by default to uphold the `>= 99%` top-1 agreement gate against the 4-bit
reference (`arch2048` `vs_4bit` is `96.9%`, matching `exact_fp32` vs `ref_4bit`'s
own `96.9%`, while `vs_fp32` is `100.0%` and `dec64` is `64/64` against both).

| Prompt (`tokens`) | 4-bit Prefill (`tok/s` / `ms`) | Fused-RHT W8A8 (`tok/s` / `ms`) | Prefill Ratio | Decode (`4-bit -> W8A8`, ratio) | `vs_4bit` KLD (`mean` / `max`) / Top-1 / Dec64 | `vs_fp32` KLD (`mean` / `max`) / Top-1 / Dec64 | 64-tok SHA (`4-bit` / `W8A8` / `fp32`) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `eng` (`37`) | `33.5` / `1,105.4` | `33.1` / `1,117.5` | `0.989x` | `20.05 -> 20.06` (`1.001x`) | `0.00000` / `0.0000` / `100.0%` / `64/64` | — | `fd039657cfd53ca5` / `fd039657cfd53ca5` / — |
| `code` (`225`) | `60.1` / `3,746.5` | `59.9` / `3,757.8` | `0.997x` | `19.60 -> 19.59` (`0.999x`) | `0.00000` / `0.0000` / `100.0%` / `64/64` | — | `60c78edd0ea5beda` / `60c78edd0ea5beda` / — |
| `chat` (`46`) | `37.8` / `1,216.9` | `37.8` / `1,215.4` | `1.001x` | `20.02 -> 19.89` (`0.994x`) | `0.00000` / `0.0000` / `100.0%` / `64/64` | — | `54e526c41d801f34` / `54e526c41d801f34` / — |
| **`arch512` (`656`)** | `57.5` / `11,407.4` | **`67.1` / `9,783.7`** | **`1.166x`** | `18.65 -> 18.59` (`0.996x`) | `0.00119` / `0.0028` / **`100.0%`** / **`64/64`** | `0.00110` / `0.0041` / **`100.0%`** / `63/64` | `a0075786a1d309a3` / `a0075786a1d309a3` / `a0616cce2bd255e1` |
| **`arch2048` (`2064`)** | `60.2` / `34,304.6` | **`68.4` / `30,208.7`** | **`1.136x`** | `20.07 -> 19.96` (`0.995x`) | `0.00151` / `0.0055` / `96.9%` / **`64/64`** | `0.00175` / `0.0057` / **`100.0%`** / **`64/64`** | `4e1fe541aa37f6d6` / `4e1fe541aa37f6d6` / `4e1fe541aa37f6d6` |

### 4. Side-by-Side Comparison: Opt-In All-200 (`MLX_OMARCHY_W8A8_GDN_INCLUDE_LINATTN=1`)

| Prompt | Prefill (`tok/s`, ratio) | Shadow (`GB`, build) | `vs_4bit` KLD / Top-1 / Dec64 | `vs_fp32` KLD / Top-1 / Dec64 |
| --- | --- | --- | --- | --- |
| `arch512` (`656t`) | `69.5` (`1.209x`) | `6.92 GB` (`11.31 s`) | `0.00237` / `100.0%` / `63/64` | `0.00232` / `100.0%` / `64/64` |
| `arch2048` (`2064t`) | `70.0` (`1.164x`) | `6.92 GB` (`11.31 s`) | `0.00259` / `93.8%` / `64/64` | `0.00269` / `96.9%` / `64/64` |

Keeping `linear_attn` in 4-bit by default cuts KLD in half (`0.00110–0.00175`),
reaches `100.0%` top-1 vs `exact_fp32` on both `arch512` and `arch2048` and
`64/64` exact decode vs `ref_4bit` on both, saves `1.61 GB` of unified memory,
and retains `+16.6%` (`arch512`) and `+13.6%` (`arch2048`) end-to-end prefill
speedup.
