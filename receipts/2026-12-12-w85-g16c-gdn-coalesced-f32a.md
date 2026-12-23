# w85: G16C (Apple M4 Max, t6041) f32-A_log GDN decode -> coalesced fused route

## Claim

`gdn_conv_coalesced_f32a_default` listed every measured sibling
(G14C/G13G/G13C/G13D/G16G/G16S/G17C/BMG) but not G16C, so native-GQA
f32-A_log GDN decode on the M4 Max dispatched the
`GatedDeltaDecodeConvNormBF16PfGqa` path instead of the coalesced
`...Sg32Fast` route. Measured on MacLab V2 `m4-max-16` ("Apple M4 Max
(G16C B1)", asahi_icd, mesa-aurora 26.3.0_devel): the coalesced route
wins on this part too.

The equal-head sibling gate `gdn_conv_coalesced_default` and the
`gdn_conv_sg32_fast_default` variant were already G16C-admitted by
receipts/2026-12-11-g16c-gdn-coalesced.md (#2157); this row covers the
f32-A_log / native-GQA shape those did not.

## Numbers (nvythong/Qwen3.8-9B-Distill-mlx-4Bit, hk=16 hv=32, f32 A_log,
## ctx~1100 prompt 1035 tokens, gen 64, greedy temp 0)

4-pair interleaved ABBA on the diagnostics wheel
`mlx_omarchy-0.32.4.dev202612120111+diag.f7c556d` (origin/main f7c556d,
one session, one wheel; B legs differ only by
`MLX_OMARCHY_GDN_COALESCED=1`):

| pair | A off (tok/s) | B on (tok/s) | winner |
|------|---------------|--------------|--------|
| 0    | 63.5185       | 65.5175      | on     |
| 1    | 63.5889       | 65.6841      | on     |
| 2    | 63.6507       | 65.5287      | on     |
| 3    | 63.5456       | 65.5536      | on     |

Median off 63.567 -> on 65.541 tok/s = **+3.105%**, 4/4 pair wins, no
overlap (A 63.52-63.65, B 65.52-65.68). Prefill neutral
(452.85 -> 452.75 tok/s, -0.02%).

A second identical cell with `MLX_OMARCHY_GDN_COALESCED=1` plus
`MLX_OMARCHY_GDN_DECODE_COALESCED=1` reproduced the same arm
(+2.995% median, 4/4 pairs): the fused conv route carries the win on
this model and the standalone-delta lever is a no-op here, so only the
f32a gate moves.

Parity: identical greedy token ids sha `c6b125695a910261` on all 16
legs of both cells — bit-exact across the PfGqa and coalesced routes on
this model/part/prompt.

## Dispatch evidence

GPU profile (`MLX_OMARCHY_GPU_PROFILE=1`, same wheel, same model):
baseline decode runs `GatedDeltaDecodeConvNormBF16PfGqa` n=1560
(~24.8 calls/token, 63.68 ms total, 40.8 us/call, 5.4% GPU busy); with
`MLX_OMARCHY_GDN_COALESCED=1` the same span runs the coalesced
`GatedDeltaDecodeConvNormBF16Sg32Fast` n=1560 (33.44 ms total,
21.4 us/call, 3.0% GPU busy) — the fused dispatch shape is unchanged
(one per GDN layer per token) and the win is the coalesced state
layout plus the Sg32Fast variant already admitted on this part
(-47.5% GPU time on the kernel).

## Environment

- Host: MacLab V2 `m4-max-16` (volunteered M4 Max), kernel
  7.3.0-11-1.1-ARCH, 14-core CPU / 40-core GPU class part
- Device: `mx.device_info()` = "Apple M4 Max (G16C B1)"; coopmat present
- Wheel: `mlx_omarchy-0.32.4.dev202612120111+diag.f7c556d`
  (scripts/build-wheel.sh --diagnostics on origin/main f7c556d)
- Model snapshot: `models--nvythong--Qwen3.8-9B-Distill-mlx-4Bit`
  `e827c31fbd588828f43180a87ab34415a6d8a4bf` (qwen3_5 GDN hybrid:
  24 linear_attention + 8 full_attention layers every 4th, hidden 4096,
  head_dim 256)
- Bench: `scripts/bench_decode.py --tokens 64 --temp 0`, warm legs,
  ABBA order A,B,B,A per pair, one leg per fresh subprocess

## Other arms measured on the same wheel this session (falsified / flat)

- recur32 mode-1 transfer to G16C at 9B scale: mode 2 (452.4 pf tps) >
  mode 1 (449.5) > mode 0 (446.0), ids identical — the merged #2177-style
  mode-1 transfer does not hold on this part; mode-2 admission stands.
- Qwen3.8-9B decode env arms, all flat within +/-0.2% and bit-exact:
  resnorm_d4096_midsb, resnorm_d4096_r2s31, multi_r2s32, word_r2s4,
  q4_upfront, resnorm_vec, qmm_fast_only, g14c_fast_only, fast_stack,
  sdpa_hd256_fast.
- Inkling-2-Mini-4bit env arms, all flat within +/-0.2% and bit-exact:
  word_r2s4, gather_fp4_rows2, gather_coopmat16, lm_r2s32,
  q4_top1_gemv.
- `MLX_OMARCHY_INKLING_REL_ATTN=1` on Inkling-2-Mini-4bit: +6.7%
  prefill tps but greedy ids diverged — not bit-exact on G16C, stays
  off.

## Restore

`MLX_OMARCHY_GDN_COALESCED=0` restores the previous composed kernels.
