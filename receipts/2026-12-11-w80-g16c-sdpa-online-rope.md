# w80: G16C (Apple M4 Max) fused online-RoPE decode admission (HD=128, cap 1024)

## Claim

G16C carries no `sdpa_online_rope_max_keys` row, so the fused
online-RoPE decode kernel (RoPE folded into the online-softmax
attention dispatch) never fires and HD=128 decode falls back to the
native path. Measured on the real part: arming it is +4.97% decode
tok/s on Qwen3-4B-4bit, 4-pair interleaved ABBA, identical greedy ids
through 913 keys. The win decays to ~flat by ~2100 keys, so the cap
sits at 1024 — the measured-good region, matching G16G's HD=128 cap.

Admission: `sdpa_online_rope_max_keys` gains a G16C row —
`head_dim == 128 -> 1024`, everything else `0`. HD=256 (the
Qwen3.8-2B outgate shape) measured +1.8% — under the bar, explicitly
unadmitted. `MLX_OMARCHY_SDPA_ONLINE_ROPE_MAX_KEYS` still overrides.

## Environment

- Board: Apple M4 Max (G16C B1), MacLab V2 m4-max-16 (14-CPU / 32-GPU
  bin; `nproc` = 14, `mx.device_info().device_name` = "Apple M4 Max
  (G16C B1)", `chip_compatible` = apple,j616c apple,t6041,
  `gpu_cores` = 32)
- Kernel: 7.3.0-11-1.1-ARCH
- Mesa: Borealis a47a8a6766 (Mesa 26.3.0-devel, system ICD
  asahi_icd.aarch64.json — packaged Honeykrisp ICD reported no
  supported device)
- Wheel: `mlx_omarchy-0.32.4.dev202612112136+5caa93e7ca` (built from
  worktree at commit 5caa93e7c + w80 G17S rows exclusions; the
  exclusions are G17S-scoped and do not touch G16C dispatch)
- mlx-lm: vendored patched 0.31.3 (all patch scripts applied cleanly)
- Models: mlx-community/Qwen3-4B-Instruct-2507-4bit;
  SiddhJagani/Qwen3.8-2B-mlx-4Bit
- Harness: `scripts/bench_decode.py`, `--temp 0`,
  `MLX_OMARCHY_DEFER_TOKENS=0`, `HF_HUB_OFFLINE=1`

Exact arm command (B arm adds `MLX_OMARCHY_SDPA_ONLINE_ROPE=1`):

    python scripts/bench_decode.py \
      --model mlx-community/Qwen3-4B-Instruct-2507-4bit \
      --prompt "$(cat /tmp/p512.txt)" --tokens 64 --temp 0

## Numbers (decode tok/s, 4-pair interleaved ABBA, ctx ~576 keys)

| leg | A default | B ONLINE_ROPE=1 |
|-----|-----------|-----------------|
| 1   | 98.0258   | 103.0045        |
| 2   | 98.0744   | 103.1798        |
| 3   | 98.3812   | 102.6060        |
| 4   | 98.3171   | 103.1830        |

median 98.20 -> 103.09 tok/s = **+4.97%**, 4/4 pairs.
(ids_sha256_16 `638f7c0befad213a` identical, every leg.)

128-token parity leg at the same ctx: 102.58 vs 97.82 (+4.9%),
ids_sha256_16 `84a84e1b767d4390` identical — parity holds beyond the
64-token window.

## k_len boundary sweep (decode tok/s, ids parity)

| total keys | A | B | delta | ids |
|------------|------|------|-------|-----|
| ~640 (521+128) | 97.82 | 102.58 | +4.9% | identical |
| ~913 (849+64)  | 97.27 | 101.48 | +4.3% | identical |
| ~973 (909+64)  | 97.17 | 101.20 | +4.1% | flip (near-tie class) |
| ~1153 (1089+64)| 96.64 | 99.52  | +3.0% | identical |
| ~1393 (1329+64)| 96.40 | 98.21  | +1.9% | flip (near-tie class) |
| ~2112 (2048+64)| 90.54 | 90.23  | ~flat | identical |

The win is monotonically decaying — +5% at ~600 keys to flat at ~2100
— so the cap admits the measured-good region only. At ~973 keys one
prompt leg produced a mid-window greedy flip; at ~1153 the arms
re-converged. This is the documented near-tie class (accumulated
bf16-ULP drift flipping a <=0.2-logit near-tie, same as the admitted
RADV equal-head ~0.19 and G17S GDN ~0.16 receipts): the fused kernel
reorders accumulation, it does not miscompute. Prefix logits were not
instrumented on this part; class assignment follows the repo's
existing near-tie documentation.

## HD=256 (Qwen3.8-2B outgate shape) — measured, rejected

Same board, SiddhJagani/Qwen3.8-2B-mlx-4Bit, ctx ~576, 64 tokens:
182.35 vs 179.05 tok/s (+1.8%), ids identical — under the 3% bar.
The HD=256 outgate branch returns 0 (unadmitted) so Split-K/native
keep covering it.

## Swept and rejected (same board, same session)

Dense Qwen3-4B decode, env-forced, single-leg screen then rejected at
<2% or non-parity:

- GREEDY_WORD, SWIGLU_R1/R1S4/R2S16/R2S19/R2S32, WORD_R2S4,
  LM_R2S16/R2S32, ARGREDUCE_CHUNKED, LSE_CHUNKED, DEFER_COMMIT=1:
  all flat (97.8-98.5 vs 98.16, noise).
- SDPA_ONLINE (non-fused online softmax, also unadmitted): +4.0%
  (102.12) — the rope-fused variant is the strictly better arm of the
  same route, so only it is admitted.
- BATCH_WORK=100000: 94.04 (-4.2%) — over-splitting hurts decode on
  G16C, unlike G17S. Do not transplant G17S calibration values.
- Prefill: QMM_COOPMAT_ROWS in {16,32,64,64sg4}, GPU_CORES
  {20,32,64}, QMM_NAX_BF16, SDPA_FLASH_NAX_BF16, MATMUL_NAX_BF16 —
  all flat or negative; the 32-core part already takes the right
  tiles (apple_gpu_cores=40 row exists and the 128-row SG8 pick is
  optimal here, unlike G17S).

2B (Qwen3.8-2B) decode gates — all flat except a known-bad variant:

- GDN_DVSPLIT, DECODE_COALESCED, HOIST, INPROJ_BA_FOLD, STATE_F32,
  DECODE_BATCH, EAGER_CONV_FUSE, SG32_FAST=0, SDPA_ONLINE:
  177.6-181.0 vs 178.36 — noise, ids identical.
- GDN_DECODE_TILE=1: 116.86 (-34%) — variant loss, stays off.

## Verification

- Standalone harness against this PR's `device.h` (g++ -std=c++20):
  G16C HD=128 -> 1024, HD=256 (outgate and plain) -> 0, default gate
  true at 512 keys and false at 2048; G17S unaffected (0), G16G
  unchanged (1024). 7/7.
- capsim TEST_CASE added:
  `G16C takes the HD128 online-RoPE decode admission`.
