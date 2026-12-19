# Apple M5 Max (G17C B1): Inkling-2-Mini DFlash2 with speculators-format drafters (RedHatAI 3-layer, BF16 and block FP8)

Date: 2026-12-19

## Hardware and Software Provenance

- Host: `m5-max-host` (redacted placeholder)
- Accelerator: `Apple M5 Max (G17C B1)`
- Vulkan driver: `Borealis` (`Mesa 26.3.0-devel (git-d4ad4a4dce)`, package `mesa-aurora 1:26.3.0_devel.20261208.236031.78d870ebcc3-1`, Vulkan API `1.4.363`)
- Kernel: `7.3.0-k114c-ARCH-m5-3in1r2`
- Wheel: `mlx_omarchy-0.33.0.dev202612191353+0c2b30e52`, built by `scripts/build-wheel.sh` at `0c2b30e52`, SHA-256 `0cf29a7c27dbccf19685b16a279612ac22ffd20b052cfab156bc51bc85b47c4c`
- `mlx-lm`: `0.31.3`, patched by `scripts/apply-mlx-lm-patches.sh` from this branch
- DFlash2 dispatch: the three custom Vulkan kernels (`_kernels_enabled() == True`); drafters load with `load_dflash2(quant_bits=8, group_size=64)`
- Models (local Hugging Face cache revisions):
  - target `mlx-community/Inkling-2-Mini-4bit` (`9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62`)
  - `incoai/Inkling-2-Mini-DFlash2` (`4f9088ea66c21f2b99ed657d1941c306b03e84d2`)
  - `RedHatAI/Inkling-2-Mini-speculator.dflash2` (`9098214c221bcac1b7e8ad32761c1a9e7e736188`), `model.safetensors` SHA-256 `eb904294f6027ecbb3a9ec21fafda999a54707cb107c0ca0e8ee41847d9bd4bd`
  - `RedHatAI/Inkling-2-Mini-speculator.dflash2-FP8` (`1b70f373be48432b428decf838b3dc78ff239905`), `model.safetensors` SHA-256 `4275f3fc3c7f6590bc4e27484181a34ee2e73b983bcb606d83e2886e389bf2ce`

## What changed

speculators-format DFlash2 checkpoints (`speculators_model_type: dflash2`) now load next to the nested-schema ones:

1. `_normalize_dflash2_config` maps the speculators schema onto `dflash_config`. `aux_hidden_state_layer_ids` become `target_layer_ids` with the same convention: the state entering that layer visit, 0 being the embedding output. This matches vLLM's Inkling2 capture of `stack[num_blocks]` before each visit, with the head input appended last.
2. With `sample_from_anchor`, draft slot k predicts token p+k+1 (speculators' `_build_targets`), so the drafts p+1..p+bs-1 come from slots `[:-1]` instead of `[1:]`. The verify geometry is unchanged.
3. speculators drafters embed the block with the verifier's raw token table (their own `embed_tokens`). Inkling's `embed()` is `embed_norm(embed_tokens(x))`, so those drafters skip `embed_norm` (`input_embed_norm: false`).
4. compressed-tensors block FP8 (E4M3 bytes, 128x128 F32 scales) is dequantized to BF16 at load, after the format and the scale tiling are validated.

## Thermal and Quiescence Procedure

- The run held the lab's host lease and `flock /tmp/m5-gpu.lock`, the host-local GPU lock the other M5 benchmark agents take. Before and after it: 0 processes above 20% CPU and 0 foreign benchmark processes.
- Thermal zone 0: `32.5 C` before, `32.7 C` after.
- `MLX_OMARCHY_DEFER_TOKENS=0`. Warm-up: one 32-token pass of plain decode and of every drafter with the gate off and on, before timing.
- Each of 3 rounds runs every prompt in turn: `mx.clear_cache()`, plain M=1 greedy (`stream_generate`, temperature 0), then every drafter with `gate=False` and `gate=True`. tok/s counts tokens 4..256 over the wall time from the 4th token, so prefill is excluded.
- Memory use: MLX peak `29.09 GB`, active `26.4 GB` after the timed rounds (target and three drafters loaded).

## Exactness

- M=1 x8 against one M=8 forward from the same prompt context: 0 differing float32 logit bit patterns on each of the 3 prompts (1,600,464 elements each).
- Every drafted run (3 prompts x 3 drafters x gate off/on x 3 rounds = 54) is token-identical to plain decode.

## FP8 dequantization

The 51 dequantized FP8 tensors keep the BF16 release's names. Worst per-tensor max |FP8 - BF16| / max |BF16|: `0.037` (`layers.2.self_attn.v_proj.weight`), inside E4M3's 1/16 rounding bound.

## Results (256 tokens, median of 3 rounds)

| Prompt | Plain M=1 | incoai (5-layer) gate off / on | RedHatAI BF16 (3-layer) gate off / on | RedHatAI FP8 (3-layer) gate off / on |
|---|---:|---:|---:|---:|
| `math_chat` | 82.33 | 156.57 (1.90x) / 156.15 (1.90x) | 164.99 (2.00x) / 165.32 (2.01x) | 169.45 (2.06x) / 169.40 (2.06x) |
| `code_algo` | 82.67 | 86.85 (1.05x) / 86.95 (1.05x) | 93.07 (1.13x) / 87.53 (1.06x) | 92.89 (1.12x) / 87.52 (1.06x) |
| `chat` | 83.03 | 65.50 (0.79x) / 75.47 (0.91x) | 69.78 (0.84x) / 74.05 (0.89x) | 71.89 (0.87x) / 80.42 (0.97x) |

Drafted tokens per 256, gate off (median of 3 rounds):

| Prompt | incoai (5-layer) | RedHatAI BF16 (3-layer) | RedHatAI FP8 (3-layer) |
|---|---:|---:|---:|
| `math_chat` | 212 | 214 | 215 |
| `code_algo` | 182 | 186 | 186 |
| `chat` | 157 | 162 | 165 |

## Slot probe

A teacher-forced probe (`--slot-probe code_algo`, 82 anchors) takes the plain greedy output S and the drafter's taps from one target pass. For each anchor p it observes taps[:p], runs the block [S[p], mask x7], and scores each slot's raw argmax against S[p+s+o].

| Slot | incoai normed, S[p+s+0] | incoai raw, S[p+s+0] | redhat-bf16 normed, S[p+s+1] | redhat-bf16 raw, S[p+s+1] | redhat-fp8 normed, S[p+s+1] | redhat-fp8 raw, S[p+s+1] |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 0.671 | 0.280 | 0.085 | 0.841 | 0.085 | 0.829 |
| 1 | 0.866 | 0.012 | 0.098 | 0.646 | 0.085 | 0.659 |
| 2 | 0.671 | 0.000 | 0.037 | 0.524 | 0.037 | 0.524 |
| 3 | 0.488 | 0.000 | 0.000 | 0.305 | 0.012 | 0.305 |
| 4 | 0.354 | 0.000 | 0.037 | 0.305 | 0.049 | 0.305 |
| 5 | 0.366 | 0.000 | 0.037 | 0.244 | 0.049 | 0.244 |
| 6 | 0.232 | 0.000 | 0.037 | 0.134 | 0.037 | 0.146 |
| 7 | 0.207 | 0.000 | 0.049 | 0.122 | 0.037 | 0.122 |

## Slot alignment A/B

`--alignment-ab redhat-bf16` reruns the BF16 drafter with `sample_from_anchor` forced off (slots `[1:]`):

| Prompt | drafted, `[:-1]` (this change) | drafted, `[1:]` forced | tok/s forced |
|---|---:|---:|---:|
| `math_chat` | 214 | 121 | 48.80 |
| `code_algo` | 186 | 106 | 42.78 |
| `chat` | 162 | 101 | 42.48 |

## Command

```
MLX_OMARCHY_DEFER_TOKENS=0 python scripts/inkling2_dflash2_bench.py \
  --target mlx-community/Inkling-2-Mini-4bit@9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62 \
  --drafter incoai=incoai/Inkling-2-Mini-DFlash2@4f9088ea66c21f2b99ed657d1941c306b03e84d2 \
  --drafter redhat-bf16=RedHatAI/Inkling-2-Mini-speculator.dflash2@9098214c221bcac1b7e8ad32761c1a9e7e736188 \
  --drafter redhat-fp8=RedHatAI/Inkling-2-Mini-speculator.dflash2-FP8@1b70f373be48432b428decf838b3dc78ff239905 \
  --fp8-check redhat-fp8:redhat-bf16 --alignment-ab redhat-bf16 --tokens 256 --rounds 3
```

The probe is the same command with `--slot-probe code_algo --tokens 256` in place of the last line.

## Verification Gates and Device Reopen

- `python3 -m pytest -q tests/test_inkling2_dflash2_patch.py tests/test_mlx_lm_mtp_stream_and_patch_drift.py`: `13 passed, 4 subtests passed`.
- `python3 scripts/inkling2_dflash2_bench.py --self-test`: `self-test: OK`.
- `scripts/privacy_check.py origin/main..HEAD`: clean.
- Vulkan device reopen check (fresh subprocess after the run): `REOPEN_OK 120.0 Device(gpu, 0)`.
