# G17P maskless GDN prefill takes Recur32 (mode 1)

Date: 2026-12-11. Lane: w92. Author-Model: devin/swe-2-high.

## Change

`gdn_recur32_default_mode`: maskless prefill on G17P takes mode 1
(`GatedDeltaPrefillRecur32BF16`, per-token subgroup recurrence, T >= 64),
matching the proven G14C/G13G/G13C defaults. Masked G17P prefill stays off
the recurrence path (no evidence); T < 64 stays on the chunked/exact path.

## Hardware / software

- Host: MacBook Neo (lab device neo2, j700 / t8140), Apple A18 Pro
  (G17P B1), 6 CPU cores / 5 GPU cores / 8 GB, kernel 7.3.0-11-1-ARCH.
- Device: internal GPU via system /usr/share/vulkan/icd.d/asahi_icd.aarch64.json
  (Borealis, Mesa 26.3.0-devel git-3f330c9770; api 1.4.363;
  vendor:device 0x10005:0x8140; subgroupSize 32, all subgroup ops incl.
  arithmetic/ballot/shuffle/quad/rotate; renderD128).
- Wheel: mlx_omarchy 0.32.4.dev202612031906+9a89fad90 (v0.7.56 release
  wheel installed into the pacman omarchy-mlx 0.7.40-4 venv; env-screen
  method — MLX_OMARCHY_GDN_RECUR32=1 selects the identical kernel the new
  default admits, same binary both arms).
- Model: qwen38-2b-4bit (mlx-community/Qwen3.8-2B-mlx-4Bit, GDN arch).

## Method

bench_decode.py under /root/rsi on the lab device; prompt ~640 tokens
("Explain the history and future of computing in detail. " *40), 8 decode
tokens, greedy, MLX_DISABLE_COMPILE=1, runs serialized on the device.
4-pair ABBA, arms alternating A(=0) B(=1) B(=1) A(=0):

- leg0 arm=0 pf=332.8 dec=48.0 ids=635e518b235f8569
- leg1 arm=1 pf=345.7 dec=47.2 ids=635e518b235f8569
- leg2 arm=1 pf=316.5 dec=46.5 ids=635e518b235f8569
- leg3 arm=0 pf=295.2 dec=45.5 ids=635e518b235f8569
- leg4 arm=0 pf=286.4 dec=45.5 ids=635e518b235f8569
- leg5 arm=1 pf=289.5 dec=44.2 ids=635e518b235f8569
- leg6 arm=1 pf=286.2 dec=44.2 ids=635e518b235f8569
- leg7 arm=0 pf=276.6 dec=43.1 ids=635e518b235f8569

A med 290.80 tok/s, B med 302.97 tok/s = +4.18% prefill. All four
adjacent pair deltas positive (+3.9, +7.2, +1.1, +3.5%). Greedy ids
identical on all 8 legs (parity).

Dispatch proof (MLX_OMARCHY_TRACE_DISPATCH, same prompt): env=1 swaps the
per-layer GDN prefill kernel 36x kernel=458 -> kernel=461; kernel set
otherwise identical. An earlier dispatch check on the Nov-10 pacman wheel
was vacuous: that wheel predates the Recur32 kernel and the short test
prompt (T=20) sat below the T>=64 gate.

## Other knobs swept on this wheel (all same binary, parity held)

| knob | model | metric | delta | verdict |
|---|---|---|---|---|
| GDN_DECODE_TILE | 2B | decode_tps | -13.94% | keep off (regression) |
| GDN_COALESCED | 2B | prefill_tps | +1.50% | below 3% bar |
| GDN_CONV_DELTA | 2B | prefill_tps | +0.03% | flat |
| BATCH_WORK 20000 vs 5000 | 4B | prefill_tps | -15.88% | current 5000 confirmed |
| GDN_SG32_FAST, GDN_HOIST, GDN_PF, GDN_PF_WIDE | 2B | dispatch | identical kernel sets | not evaluable on this model |
| MULTI_4M_R2S15, MULTI_3M, QMV_BATCH8(_WIDE), GPU_CORES=8 | 4B | dispatch | identical kernel sets | not evaluable on this model |
| gdn_conv_dvsplit | - | - | env absent from wheel | n/a |

## Notes

- Thermal drift is real on this 8 GB phone chip: leg-to-leg prefill fell
  ~17% across the window. ABBA ordering plus all-positive pair deltas keep
  the +4.18% honest, but the margin is thin; treat it as a modest win.
- Same H392 caveat as G13G: recur32 flipped Qwen3.5-9B greedy tokens on
  G13G at pf512 (mode-2 measurement). Divergence is model-dependent, not
  mode-dependent; a 9B-class recheck should gate any broader G17P claim.
- Env-screen evidence only: built-vs-built not run in this window; the
  table change is a verbatim device-name admission matching the
  G14C/G13G/G13C rows.
- recur32 outputs are not bit-identical to the chunked scan internally
  (subgroup reduction trees); the parity claim is the greedy token digest.
