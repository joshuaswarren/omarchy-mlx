# G13G (base M1) Qwen3.8-2B-4bit decode wall sweep — 2026-12-12

Host: lab M1 13-inch (G13G B1), Asahi Vulkan ICD, kernel 7.3.0-6-1-ARCH,
16 GB. Mesa mesa-aurora 1:26.3.0_devel.20261201.234660.a47a8a6766b-1.
Source: 6313140cd (installed release wheel
mlx_omarchy-0.32.4.dev202612051204+6313140cd) for all quotable tok/s;
diag wheel 0.32.4.dev202612120416+diag.bfc9d23 (MLX_OMARCHY_GPU_PROFILING)
for per-kernel ranking only.
Model: SiddhJagani/Qwen3.8-2B-mlx-4Bit (HF snapshot, 4-bit, vocab 248320).
Harness: scripts/bench_decode.py, prompt 17 tok, 48 decode tokens,
/tmp/m1-gpu.lock held for every run, VK_ICD_FILENAMES=asahi_icd.aarch64.json,
HF_HUB_OFFLINE=1. Co-tenant CPU load on this box is heavy and bursty; all
ABBA numbers below are warm interleaved pairs.

## Wall shape

- Steady-state decode ~50 tok/s (20 ms/token). GPU-bound: release-wheel
  step timeline ~18 ms/token GPU vs ~3.5 ms/token host-busy.
- ~155 dispatches/token in one ~26 ms submit (~1 compute submit/token;
  batch_over_budget splits ~0.4/token).
- Per-dispatch GPU intervals (diag wheel, spans inflated by profiler
  timestamps): kernel busy ~22 ms vs submit span ~26 ms/token — **~16%
  intra-submit idle**, ~27 us mean dispatch-to-dispatch gap. On the
  release wheel the token wall is ~20 ms: ~18 ms GPU-busy leaves ~2 ms
  (~10%) non-GPU, consistent with a ~13 us/dispatch gap — the ~16%/27 us
  figure is diag-wheel only and overstates the release gap.
- Top kernels by GPU time (diag wheel, compiled path; percentages are of
  total GPU-busy ~1393 ms across the whole run — 1 prefill + 47 decode
  tokens, 8340 dispatches; decode-only busy is ~22 ms/token):
  QmmVecQ4SwigluBF16R1S8W2Fast 24.4% (n=1176, 288 us mean),
  QmmVecQ4ResNormVec4BF16R2S16W2Fast 21.3%,
  QmmVecQ4WordSubgroupBF16R2S32W2FastB1 17.5% (n=49, ~4.96 ms each —
  the lm_head vocab GEMV, ~42-50 GB/s vs ~68 GB/s peak),
  QmmVecQ4MultiSubgroupBF16R2S8W2UpfrontFast 17.0%,
  GatedDeltaDecodeConvNormSplit4BF16Sg32Fast 7.1%,
  QmmPrefillCoopmatM16BF16Xbf16FullN 5.5%.

## Env-gate sweep — all wash or loss on G13G

| Gate | Result vs same-window baseline |
|---|---|
| MLX_OMARCHY_DEFER_COMMIT=1 | loss (~-2%) |
| MLX_OMARCHY_COMPUTE_BARRIER=1 | wash, 4-pair ABBA 49.7 vs 49.9, identical ids |
| MLX_OMARCHY_NO_COOPMAT=1 | -45% |
| MLX_OMARCHY_QMM_INTEL=0 | no reroute (kernel unchanged); apparent +6% was contention |
| MLX_OMARCHY_RESNORM_R2S32=1 | wash ~49.3 |
| MLX_OMARCHY_RESNORM_VEC4=0 | wash ~50.1 |
| MLX_OMARCHY_BATCH_WORK=60000 | wash, 4-pair ABBA +0.7% (50.55 vs 50.19) |
| MLX_OMARCHY_GDN_DVSPLIT=0 | loss (~-15% same-window) |
| MLX_OMARCHY_GDN_SG32_FAST=0 | loss (~-17% same-window) |
| MLX_OMARCHY_PUSH_DESCRIPTORS=1 | -5% |
| MLX_OMARCHY_LSE_ARGREDUCE_PREFETCH=0 | -5% |
| MLX_OMARCHY_CATEGORICAL_FUSED=1 | wash (+1.8% single-shot, drift band) |
| MLX_OMARCHY_SDPA_ONEDISP=1 | inapplicable (needs head_dim 128; model 256) |
| MLX_OMARCHY_GDN_INPROJ_BA_FOLD=1 | -2% |
| MLX_OMARCHY_FUSED_TRIO=1 | wash |
| MLX_OMARCHY_QMM_RESIDUAL_NORM=1 | loss (~-7%) |
| MLX_OMARCHY_OUTGATE_FOLD=1 | wash |
| MLX_OMARCHY_PROLOGUE_FOLD=1 | wash (default-on arm) |
| MLX_OMARCHY_VRAM_WEIGHTS=1 | wash |
| MLX_OMARCHY_BATCH_FIRST=1 | wash |
| MLX_OMARCHY_QUEUE_PRIORITY=1 | -6% |
| MLX_OMARCHY_LM_B1=0 / LM_R2S16=1 | wash |
| SWIGLU_R1S4 / R1=0+R2S16 / R1=0+R2S19 | all wash |
| MLX_OMARCHY_DEFER_TOKENS=8 vs 0 | ~50 both — genuinely GPU-bound |
| Greedy word head (MLX_OMARCHY_GREEDY_WORD) | already default-on for G13G |

Every arm produced bit-identical `ids_sha256_16` to its paired baseline.

## Shader experiment — software prefetch in W2_UPFRONT fast loop (rejected)

Targeted the lm_head kernel `qmm_vec_q4_word_subgroup_bf16_r2s32w2_fast_b1`
(qmm_vec.comp, QMM_W2_UPFRONT+FAST_ONLY+BATCH1 macro). Two prefetch
variants tested via libmlx.so drop-in against the wheel build dir, 4-pair
warm interleaved ABBA on jwm1, RECORD provenance updated per arm:

- v1 (prefetch next iter's weight uvec2s only): A mean 49.21 vs B mean
  47.85 tok/s (-2.8%) — rejected.
- v2 (prefetch weights + x-quads + scale/bias one iter ahead): A mean
  48.24 vs B mean 45.28 tok/s (-6.1%) — rejected.

Both bit-identical (`ids_sha256_16=3540f650d0a9ff50` all 8 runs). Extra
registers and the last-iter guard branch cost more than the hidden
load latency buys at iters=4. Loop already issues all loads upfront.

## Conclusions and next levers

G13G decode defaults are well-tuned; no default-off gate wins and the
obvious prefetch restructure of the vocab GEMV loop loses. The two
remaining levers are structural, not env-level:

1. **Vocab GEMV micro-arch** (~5 ms/token, ~18% of GPU busy at ~42-50 GB/s
   vs ~68 peak): the W2_UPFRONT fast loop is already loads-upfront,
   uvec2-paired, 2-rows/slot; RPS=4 is hard-error'd, W4 needs a new
   storage type. Any win needs a new variant, not a tweak.
2. **Dispatch-count reduction** (~4.2 ms/token intra-submit idle, ~27 us
   mean inter-dispatch gap on the serial chain): fewer, fatter kernels —
   e.g. folding the ~18 standalone ResNorms / small elementwise ops into
   neighbors — is where ~16% of token time sits. Wave scheduling and
   hazard-gated barriers are already on.

## Reproduce

    flock /tmp/m1-gpu.lock MLX_OMARCHY_<GATE>=<v> \
      /tmp/w70-v2/bin/python scripts/bench_decode.py \
      --model <hf snapshot> --prompt "What is the capital of France?" --tokens 48

Profile capture:

    MLX_OMARCHY_GPU_PROFILE_DISPATCH=/tmp/prof.ndjson <diag-wheel python> \
      scripts/bench_decode.py --model <hf snapshot> --prompt ... --tokens 48
