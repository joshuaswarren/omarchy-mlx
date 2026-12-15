# G13G (base M1) plateau sweep — post-#2438 env-gate closure — 2026-12-15

Host: lab M1 13-inch (jwm1, G13G B1), Asahi Vulkan ICD, 16 GB.
Source: release wheel post-merge main `6fe0f37` for quotable tok/s;
diag wheel 0.32.4.dev202612151041+diag.6fe0f37 (MLX_OMARCHY_GPU_PROFILE,
16K-entry query pools) for per-kernel maps only.
Harness: scripts/bench_decode.py, 48 decode tokens (32 for profile runs),
/tmp/m1-gpu.lock held per leg, VK_ICD_FILENAMES=asahi_icd.aarch64.json,
HF_HUB_OFFLINE=1, MLX_DISABLE_COMPILE=1, interleaved same-binary ABBA.
A co-tenant llama-server (~4 GB RSS) caused intermittent leg OOM; all
counts below are complete pairs only (retry loop in abba harness).

## Wall shape (post-#2434/#2435/#2438 merges)

- Qwen3-4B-4bit decode ~23.4-24.0 tok/s => ~41.5 ms/token for ~2.3 GB of
  weights+scales => ~56 GB/s effective = **~82% of the 68 GB/s M1 LPDDR4X
  roofline**. Remaining decode headroom is host-pipeline and intra-submit
  dependency bubbles, not kernel throughput.
- GPU busy fraction (diag wheel, inflated by instrumentation): 51.2% on
  the 4B, 54.9% on the 0.6B. Inter-submission gaps: 47 x ~571 us median.
- Wave quantization on the hot kernels is already exact at 8 GPU cores:
  multi GEMV 384 WGs = 48 waves; resnorm R2S32W2 40 WGs = 5 waves;
  swiglu R2S19 gx=256. Column-count variants are dead ends on this part.
- 4B top kernels by GPU-busy share (diag wheel): Swiglu R2S19W2Fast
  31.6% (573 us), ResNormVec4 R2S32W2 28.0% (254 us), Multi
  R2S8W2UpfrontFast 13.1% (238 us), Word R2S32W2FastB1 head 6.1%
  (4.0 ms), FastRopeNormAppleW128 4.5%, SDPA online 1.6%.
- 0.6B top kernels: Multi R2S8W2UpfrontFast 39.9% (73.5 us), Swiglu
  R2S8W2Fast 15.9% (pre-#2438; now R2S32W2Fast), FastRmsNormBF16 12.0%,
  head R2S32W2FastB1 9.7% (1.5 ms), RopeNormW128 8.0%.

## Env-gate sweep on G13G — all wash, regression, or vacuous

| Probe | Result |
|---|---|
| SWIGLU_R2S32=1 vs R2S19 default, 4B (835->1409) | 10 pairs, 6/10, +1.0% median. WASH |
| MULTI_R2S16=1, 4B + 2B + 0.6B | wash 4B/2B; ~-3% 0.6B. LOSS |
| MULTI_R2S16+3M_R2S32 / R2S31 / R4S8, 4B | all engage, all wash (2-3/6) |
| MULTI_3M=1 alone (R2S8W2UpfrontFast3M) | vacuous: QKV/proj groups all carry epilogue/view |
| Q4_UPFRONT=0 (Upfront->Fast3w), 4B | ~-4%, 1/4. Upfront premium confirmed |
| LM_R2S16 midsb (821->831), 4B | +0.98%, 11/20. WASH |
| LM_R2S16 midsb, 0.6B | +0.6%, 6/8. WASH |
| VOCAB_TAIL_CHUNKED=1, 2B | engages 4-way split, 3/5. WASH |
| ROPE_NORM_SG128=1, 4B | engages (775->1192), 2/8. LOSS |
| SWIGLU_R2S19_P2=1, 4B | engages (835->1506), -1.4%, 6/10. WASH/LOSS |
| SWIGLU_R2S32=1, 2B (N=6144) | 5/10. WASH |
| SWIGLU_R2S32=1, 0.8b (N=3584) | 2/8, ~-2.5%. LOSS |
| RESNORM_R2S32=1, 2B (D=2048) | engages (823->818), +0.13%, 7/10. WASH |
| GATED_BARRIERS | already default-ON (12.2% barriers elided) |
| SDPA family | G13G already default split-K at 128 keys; ONLINE_ROPE excluded for correctness on G13G |
| FUSED_TRIO, NORM_APPLE_128, NORM_GATED_SG128, Q4_TOP1_GEMV, ROPE_NORM_PAIR_SG128, WORD_R2S4, RESNORM_4M, RESNORM_R2S8_P2, PROLOGUE_NORM, MULTI_4M_R2S15, RESNORM_D2560_{R2S19,R2S19_VEC,P2,R2S20}, MULTI_3W_R2S19, MULTI_4M_4W, SDPA_HD256_FAST | vacuous on G13G model shapes (census-verified identical dispatch) |

## Probe-build result (not env-reachable)

- `qmm_residual_norm_enabled` allowlist widened to G13G@1024 in a probe
  wheel: the fold engages and is **bit-exact** (kernel 235 gone,
  resnorm 790 x784 + multi 1176->392; identical ids 72109a808ea71e26)
  but is a hard **-5.5% (12/12 pairs)** on the 0.6B. Not admitted;
  patch reverted. The plain FastRmsNorm is already cheap at D=1024.
- ResNorm Fast tile @2560 (4B, 28% GPU share, latency-bound 5 KB
  dispatches): the R2S32W2 fast-upgrade block is shape-gated to
  {2048,4096}; probe wheels admitted 2560. Both reachable variants —
  the D4096 tile (kernel 819) and the generic R2S32W2Fast (kernel 812)
  — engage and agree with each other (ids f27d2f9855227ea5) but
  diverge from the native R2S32W2 baseline (e0f7aa7a75cc787b).
  Fast-tile reduction order is not bit-identical at D=2560 =>
  unshippable under 0-ULP; patch reverted. Control: same binary with
  MLX_OMARCHY_G14C_FAST_ONLY=0 reproduces baseline ids exactly.
- lm_head Word R2S32W2FastB1 runs ~71% of BW (4.0 ms vs ~2.85 ms floor)
  on the 4B — the largest single-dispatch gap left (~+1.2% ceiling);
  #2437's env-opt-in P2 twin targets this surface.

## Driver-version ABBA (mesa-1 avenue, measured same day)

Built `omacom/carry/aurora-7.3` @b55088aa (aurora-wip@701e42f73ba9 intake,
10 days newer than the installed ea19aab; carries #1631 cached
DEVICE_LOCAL via DRM_ASAHI_BIND_CACHED, #415/#2126 G15 carries) on jwm1
and ABBA'd it per-process via VK_ICD_FILENAMES against the system ICD on
Qwen3-4B: **all 12 surviving legs bit-identical** (ids b22272cc6c4d3abf),
medians 23.16 vs 22.92 tok/s — wash. The stale packaged .so files in
/usr/lib/omarchy-mlx/vulkan/ (Nov-19/Nov-26) fail device enumeration
entirely; only a fresh build enumerates. Driver version is not a decode
lever on this part for this workload.

## What is left on this part

All env-gated variants are shipped, washed, or vacuous; the driver
version is measured (wash, bit-exact). The remaining levers are
structural, in descending order of expected value:
1. Host-pipeline overlap (~51% GPU busy on the diag wheel; real but
   bounded by the ~82% roofline share above).
2. Net-new shader algorithms; geometry variants are falsified by the
   wave-quantization analysis above, and the resnorm Fast tiles are
   falsified by the bit-exactness probe above.
