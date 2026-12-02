# Inkling-2 fused single-dispatch q8 KV online decode SDPA — G13C (16-inch M1 Max), 2026-12-01

`fast::QuantizedSdpaDecode` (`SdpaDecodeOnlineQ8MaskSinksSg32BF16Hd128`,
`shaders/sdpa_decode_online_q8.comp`): one dispatch per decode step reads
affine-q8 K/V (`uint32` packed words + bf16 scales/biases, group_size 64)
with optional additive mask and per-head attention sinks, replacing the
unfused bf16 online-decode path. Routed only for `bits==8`,
`group_size == 64`, `batch==1`, `q_len==1`, `head_dim==128`, bf16 q;
every other shape falls back to the reference
`scaled_dot_product_attention` path (`QuantizedSdpaDecode::use_fallback`
kill switch `MLX_OMARCHY_Q8_SDPA_DECODE=0`).

Protocol: `bench_q8kv_e2e.py` 1-venv suite on the 16-inch M1 Max (G13C) —
same process alternates `kv_mode` arms (`bf16_direct`, `q8_gs64_all`,
`q8_gs32_all`, `q8_gs64_full`), warmup 4, gen 32/37, token SHA-16 per run.
Model: `Inkling-2-Mini` NVFP4 weights (model snapshot pinned in run jsons).
Guard receipt: `16m1mbp:~/scratch/w9E-trackc/out-q8id-v2/guard-q8id-v2.log`
(`GPU-TIMEOUTS delta=0`, foreign-GPU count=0, dmesg fault delta=0);
dispatch trace shows `48x SdpaDecodeOnlineQ8MaskSinksSg32BF16Hd128`
(48 KV-bearing layers, one fused dispatch each) in the q8 arms.

## Measured decode (tok/s) and token identity vs bf16

| arm | prompt | decode tok/s | vs bf16 | KV MB (vs bf16) | peak GB | tokens vs bf16 |
|---|---|---|---|---|---|---|
| bf16_direct | eng | 4.149 | — | 58.9 | 17.57 | — |
| q8_gs64_all | eng | 5.086 | **+22.6%** | 31.3 (-47%) | 17.56 | identical 37/37 |
| bf16_direct | waw | 4.259 | — | 49.7 | 17.57 | — |
| q8_gs64_all | waw | 5.154 | **+21.0%** | 26.4 (-47%) | 17.56 | 36/37 (last-token near-tie) |
| bf16_direct | long512 | 4.872 | — | 192.0 | 19.48 | — |
| q8_gs64_all | long512 | 5.168 | **+6.1%** | 102.0 (-47%) | 19.40 | identical 37/37 |
| q8_gs64_full | eng | 5.313 | +28.0% | 55.2 | 17.57 | identical 37/37 |
| q8_gs64_full | long512 | 4.694 | -3.7% | 177.0 | 19.47 | identical 37/37 |

`q8_gs64_all` (all-48-layer q8 KV + fused SDPA decode) is the recommended
arm: fastest on 2/3 prompts, ~47% KV memory cut, tokens identical except a
single last-token divergence on `waw` (position 36/37: base `155508` vs q8
`149882` — a near-tie argmax at the final sampled token, not a correctness
drift; eng and long512 are bit-identical end to end).

## Caveats

- `long2048` was dropped from the suite: the bf16 *prefill* leg binds a
  single AsType buffer one element over `maxStorageBufferRange` (2 GiB) on
  this Vulkan stack — a bench-scale limit of the base path, unrelated to q8.
- `q8_gs32_all` runs the same kernel at group_size 32: faster than bf16
  (+22.8%/+21.1%/+6.4%) but tokens diverge on all three prompts — kept as
  diagnostic only, not recommended. The gate now routes group_size==64
  only, so a gs32 caller gets the reference path instead of the kernel.
- Numbers are decode-phase tok/s; the win shrinks at long512 because prefill
  (bf16, shared) dominates wall time there.

## Verification on the rebased head (omp-lab-local, Lavapipe)

- `scripts/prepare-mlx.sh`: all patches apply clean (q8 patch sequenced
  after `mlx-fast-inkling-glue.patch`; regenerated against post-glue
  context — additive-insertion collision resolution only).
- `scripts/check_compute_kernel_wiring.py`: ok (880 declared / 876
  referenced / 874 dispatch rows; 4 pre-existing dead placeholder entries).
- `scripts/ci/omarchy_syntax_check.py` on `.work/build-lavapipe`:
  33/33 TUs with `g++`, 33/33 with `clang++`.
- `omarchy_sdpa_split_tests` full build: 24/24 cases, 195/195 assertions;
  `*q8*` case skips on this host ("no qualifying Vulkan device" — Lavapipe
  lacks the required subgroup/storage features; hardware run is G13C above).
- `tests/test_mlx_lm_inkling2_q8kv.py`: 3/3 patch-integrity checks pass
  on the rebased tree.
