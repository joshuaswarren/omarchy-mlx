# Intel Arc Pro B60: scalar-register `MoeRegTopkRenormF16/BF16` and `E <= 64` fast path

## Summary

Eliminates dynamically indexed local arrays (`top_idx[16]`, `top_val[16]`, and `taken[8]`) in `overlay/mlx/backend/omarchy/shaders/moe_reg_topk_renorm_bf16.comp` and adds a 2-slot scalar fast path for Mode 0 when `E <= 64` (covering `qwen2_moe`, `E = 60, K = 4`). On Intel Arc Pro B60 (BMG G21) running `Qwen1.5-MoE-A2.7B-Chat-4bit` (`512` prompt / `64` generated tokens, `16` warmup, greedy `temp=0.0`, clean unperturbed `B1 A1 B2 A2` without per-step logprob copy):

- **Prefill (512 tok):** `373.284 -> 409.321 tok/s` (**+9.65%**, `1.371623 -> 1.250852 s`, `-120.8 ms`, 4/4 non-overlapping).
- **Decode (64 tok):** `49.980 -> 52.812 tok/s` (**+5.67%**, `1.260489 -> 1.192913 s`, `-67.6 ms`, 4/4 non-overlapping).
- **Parity:** `ids_sha256_16 = 6560f4d1a2412cfc` and full float32 per-step vocab `logprobs_sha256_16 = 82abc94f1611b898` are bit-identical across every base and candidate leg.

## Environment and provenance

- **Host:** `<egpu-host>` (aarch64 Linux, kernel `7.3.0-6-2-egpu-ARCH`)
- **Accelerator:** `Intel(R) Arc(tm) Pro B60 Graphics (BMG G21)` (`xe`, `device_local_memory: 25400705024`, `timestamp_period_ns: 52.083332`)
- **Driver / toolchain:** `vulkan-intel 1:26.3.1-3` (`Mesa 26.3.1-arch1.3`), `vulkan-headers 1:1.4.363.0-1`, `shaderc 2026.4-1` (`/usr/bin/glslc 2026.4`), `glslang 1:1.4.363.0-1`
- **Source base commit:** `87d17c206` (`mlx.lock`: upstream MLX `v0.33.0`, `e3bfb83227`)
- **Runtime:** Python 3.14, `mlx_lm 0.32.0`, serialized with `flock -x -w 30 /tmp/m1-gpu.lock`
- **Shader compilation:** `moe_reg_topk_renorm_bf16.comp` compiled cleanly during the ARM64 wheel build via `glslc 2026.4` (`add_dependencies(mlx omarchy_shaders)`) and via `glslangValidator -V -S comp --target-env vulkan1.3` for both `""` (`29720` bytes) and `"-DUSE_FP16=1"` (`32212` bytes).

`scripts/mlx_provenance.py` output (both builds `verified=match`, `version_match=true`):

| Side | `mlx_omarchy` version | Wheel SHA-256 | `mlx/lib/libmlx.so` SHA-256 | `mlx.core` extension SHA-256 |
| --- | --- | --- | --- | --- |
| Base (`B`) | `0.33.0.dev202612190100+base.87d17c2` | `34976b062df0e00f71ab6b90be4d98cf019b79d6fe2f9c563b7a5f660e93e7c9` | `617a61fc6a0f92ab9337aa83d33ba2fb27934000251b8f0d0682bb74654a9d97` | `13f7ad0ae6852ee4f5d60fefa98e245a04366e885c4c65b9dcb1d9c79fcb577a` |
| Opt (`A`) | `0.33.0.dev202612190122+b60opt2.87d17c2` | `d2fb667a54532bbb64453dd481ae0cc2331b9c128384d66c3127562a60e09c0a` | `34096b5ebd3e844032b852d855b95c146f6a9db00b1c23ea4580b0e7c86c4113` | `13f7ad0ae6852ee4f5d60fefa98e245a04366e885c4c65b9dcb1d9c79fcb577a` |

## Change

File modified: `overlay/mlx/backend/omarchy/shaders/moe_reg_topk_renorm_bf16.comp` (`+140/-87`):

- **Per-lane winner scalars:** Replaces `uint top_idx[16]` and `float top_val[16]` with scalar `my_idx` and `my_val` stored only on `lane == r` (Mode 1) or `lane == dst` (Mode 0), fetching `vmax` and `ssum` via `wg_fetch_f32`.
- **Mode 1 (`flags & 2`):** Replaces `bool taken[8]` with a scalar `uint avail` bitmask and an unrolled constant-index `x[s]` select for the winning lane.
- **Mode 0 (`flags & 2 == 0`):** Every valid packed key holds a unique non-zero 16-bit tie key in its low half, so clearing `key[s] = 0u` replaces `taken[8]` without dynamic indexing.
- **Mode 0 `E <= 64` fast path:** Uses two scalar lanes (`i0 = lane`, `i1 = lane + 32u`, `x0/x1`, `ex0/ex1`, `k0/k1`), preserving exact `-inf` max and `+0.0` exp padding equivalence with the 8-slot 256-thread halving tree (`col_sum = ex0 + ex1`).

A separate `copy_general.comp` 4-loop specialization tested in an earlier build regressed `Qwen3-4B-4bit` `N=2048` prefill by `-2.88%` and was reverted before building `b60opt2.87d17c2`.

## Baseline profile motivation

Captured on `Intel(R) Arc(tm) Pro B60 Graphics (BMG G21)` with `0.32.4.dev202612162331+diag.d8a0937` and `Qwen1.5-MoE-A2.7B-Chat-4bit` (`32` generated tokens, `ids_sha256_16 = 6a17923f469e8c61`, `med_inter_token_ms = 32.78`), summarized with `python3 -m coreglass xray <trace> --summary --top 30`:

- `#7 gpu MoeRegTopkRenormF16: 57.19 ms (5.1%) 815 spans, avg 70.2 us`

## Measurements

Command shape (run inside `env -i PATH=/usr/bin:/bin HOME="$HOME"` with `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/intel_icd.json` and `flock -x -w 30 /tmp/m1-gpu.lock`):

```text
<venv>/bin/python e2e_abba.py --model <model> --prompt-tokens <N> --gen-tokens <G> --warmup-tokens 16 [--check-logprobs] --out <out.json>
```

Prompt: 40x repeated technical paragraph tokenized and sliced to `<N>` tokens; EOS suppressed; `make_sampler(temp=0.0)`; `16` untimed warmup tokens followed by timed `stream_generate`.

### 1. Clean unperturbed ABBA — `Qwen1.5-MoE-A2.7B-Chat-4bit` (`512/64`, no `--check-logprobs`)

| Leg | Build | `prefill_s` | `prefill_tps` | `decode_s` | `decode_tps` | `ids_sha256_16` |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `B1` | `base.87d17c2` | `1.376092` | `372.068` | `1.261688` | `49.933` | `6560f4d1a2412cfc` |
| `A1` | `b60opt2.87d17c2` | `1.250761` | `409.351` | `1.195316` | `52.706` | `6560f4d1a2412cfc` |
| `B2` | `base.87d17c2` | `1.367154` | `374.501` | `1.259289` | `50.028` | `6560f4d1a2412cfc` |
| `A2` | `b60opt2.87d17c2` | `1.250943` | `409.291` | `1.190510` | `52.919` | `6560f4d1a2412cfc` |
| Mean `B -> A` | | `1.371623 -> 1.250852` (`-120.8 ms`) | `373.284 -> 409.321` (**+9.65%**) | `1.260489 -> 1.192913` (`-67.6 ms`) | `49.980 -> 52.812` (**+5.67%**) | match |

### 2. Full float32 per-step logprob-parity ABBA — `Qwen1.5-MoE-A2.7B-Chat-4bit` (`512/64`, `--check-logprobs`)

| Leg | Build | `prefill_s` | `prefill_tps` | `decode_s` | `decode_tps` | `ids_sha256_16` | `logprobs_sha256_16` |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| `B1` | `base.87d17c2` | `1.365367` | `374.991` | `3.026955` | `20.813` | `6560f4d1a2412cfc` | `82abc94f1611b898` |
| `A1` | `b60opt2.87d17c2` | `1.249705` | `409.697` | `2.941207` | `21.420` | `6560f4d1a2412cfc` | `82abc94f1611b898` |
| `B2` | `base.87d17c2` | `1.367469` | `374.414` | `3.050998` | `20.649` | `6560f4d1a2412cfc` | `82abc94f1611b898` |
| `A2` | `b60opt2.87d17c2` | `1.246849` | `410.635` | `2.933578` | `21.475` | `6560f4d1a2412cfc` | `82abc94f1611b898` |
| Mean `B -> A` | | | `374.702 -> 410.166` (**+9.46%**) | | `20.731 -> 21.448` (**+3.46%**) | match | match |

Decode throughput in this parity table includes per-step host copy and SHA-256 hashing of the full float32 vocabulary logprob tensor; use Table 1 for clean decode throughput.

### 3. Long-context parity & prefill — `Qwen1.5-MoE-A2.7B-Chat-4bit` (`2048/32`, `--check-logprobs`)

| Leg | Build | `prefill_s` | `prefill_tps` | `decode_s` | `decode_tps` | `ids_sha256_16` | `logprobs_sha256_16` |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| `B1` | `base.87d17c2` | `13.194924` | `155.211` | `8.333720` | `3.720` | `3309fca497c74bb9` | `dc15382e0d7a89ad` |
| `A1` | `b60opt2.87d17c2` | `12.066236` | `169.730` (**+9.35%**, `-1.129 s`) | `5.156925` | `6.011` | `3309fca497c74bb9` | `dc15382e0d7a89ad` |

Decode in Table 3 reflects per-step full-vocab float32 logprob copy overhead (`--check-logprobs`).

### 4. Non-regression check — `Qwen3-4B-4bit` (`2048/64`, `--check-logprobs`)

| Leg | Build | `prefill_s` | `prefill_tps` | `decode_s` | `decode_tps` | `ids_sha256_16` | `logprobs_sha256_16` |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| `B1` | `base.87d17c2` | `7.775594` | `263.388` | `3.096177` | `20.348` | `524d15d4e16bbe59` | `cf4b8fcc1571eebd` |
| `A1` | `b60opt2.87d17c2` | `7.738249` | `264.659` | `3.099105` | `20.328` | `524d15d4e16bbe59` | `cf4b8fcc1571eebd` |

## Gates

- `python3 proofs/verify_pin.py`: `13 source pins match`
- `python3 scripts/ci/fused_parity_gate.py check`: `fused-parity: 51 gated kernels, 4 tolerances, 151 unverified`
- Python MoE edge matrix (`f16` & `bf16`, `64/64` bit-identical; end-to-end `Qwen1.5-MoE-A2.7B-Chat-4bit` validates the fused `MoeRegTopkRenormF16` shader).
