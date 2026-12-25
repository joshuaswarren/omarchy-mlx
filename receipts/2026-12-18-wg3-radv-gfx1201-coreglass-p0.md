# wG3: RADV GFX1201 Coreglass #77 P0 sprint — HD128 SDPA fast path probe (receipts-only)

Date: 2026-12-18. Dispatch: Main P0 RX 9070 RDNA4 sprint (#14145), shaderstats
audit from w7B / Coreglass #77 on jw14m2-linux RX 9070 (0/5 spills, Dally floor
10240 B/layer). Top non-weight activation-bounce kernels named:
`SdpaDecodeOnlineRopeSg32BF16Hd128`, `FastRopeNormBF16W128`, `CopyGeneralBF16`,
`FastRmsNormBF16`.

## What decode already runs (Qwen3.8-9B-4bit, ctx ~128)

`omarchy::sdpa_online_rope_max_keys` admits HD=128 online-rope fusion on
`RADV GFX1201` up to 1792 keys (`device.h`). At this bench shape the fused
`SdpaDecodeOnlineRopeSg32BF16Hd128` dispatch is active (not separate
`FastRopeNormBF16W128` + native SDPA). The audit wall time on that kernel name
is expected while separate rope norms remain on non-fused paths (GDN, etc.).

`CopyGeneralBF16` remainder: dense 1D copies already prefer `vkCmdCopyBuffer`
(`MLX_OMARCHY_COPY_VKCMD` default on); aligned strided same-dtype copies use
`CopyGeneralU128`. Residual `CopyGeneralBF16` is non-u128 strided/layout traffic.

## Attack: default-on `SdpaDecodeOnlineRopeSg32BF16Hd128G13C` on GFX1201

The G13C-fast shader variant deletes a barrier and uses disjoint `s_q[128]`
(see `shaders/sdpa_decode_online_rope.comp` `-DSDPA_G13C_FAST=1`). It is the
direct lever on the top audit kernel. Prior same-part sweep
(`receipts/2026-12-10-radv-gfx1201-swiglu-r2s16.md`) listed `SDPA_G13C_FAST`
falsified; re-measured here with 12-leg interleaved ABBA (wG3 script, flock
`/tmp/m1-gpu.lock`).

Host: jw14m2-linux, `rx9070-main` wheel venv, model
`~/models/Qwen3.8-9B-mlx-4Bit`, `bench_decode.py --raw-prompt --tokens 128`,
`MLX_DISABLE_COMPILE=1`, ids digest `8ca0538fe0323f1b` identical all legs.

| arm | median tok/s |
|-----|----------------|
| default (`SDPA_G13C_FAST` off) | 68.7713 |
| `MLX_OMARCHY_SDPA_G13C_FAST=1` | 68.4618 |

**ratio 0.9955 (−0.45%), wins 4/6** — **FAIL** fleet ≥1.05× gate at this
short-ctx shape (Qwen3.8-9B, ctx~128). Ship scoped default-off for `k_len < 1024`
on GFX1201; long-context Qwen3-4B `k_len >= 1024` stays on the validated BLK=2
route (`receipts/2026-12-19-rx9070-rdna4-sdpa-g13c-rope-sg128.md`).

## Secondary probe: `MLX_OMARCHY_Q4_UPFRONT=1`

Same 12-leg harness, same model/digest: base_med 70.6922 vs arm_med 69.2776
**ratio 0.9800 (−2.00%), wins 1/6** — consistent with
`receipts/2026-12-10-radv-gfx1201-swiglu-r2s16.md` falsification list.

## CopyGeneral / FastRopeNorm

No new 0-ULP graph fold landed this sprint. Eliminating audit-listed
`CopyGeneralBF16` without changing numerics needs new multi-dispatch fusion
(same conclusion as `receipts/2026-12-18-w9z-rx9070-decode-lever-sweep.md`).

## Conclusion

Coreglass kernel ranking does not imply an unmeasured default-on lever on this
part: the HD128 SDPA fast path is **slower e2e** despite targeting the hottest
named kernel. Ship **receipts only**; next structural bet remains head
GEMV+argmax or new fusion that beats logits-scan cost on RDNA4.
