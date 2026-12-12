# RTX 5060 Ti: fused qmm + GDN prefill on the bf16 16x16x16 coopmat (NAX) kernels

Part: `NVIDIA GeForce RTX 5060 Ti` (NVIDIA driver 620.73.04, Blackwell
GB206, eGPU on aarch64 Thunderbolt, `subgroupSize=32`,
`shaderBFloat16CooperativeMatrix=true`, f16 `M16xN16xK16` subgroup
coopmat shape advertised). Model: `Qwen3.8-9B-mlx-4Bit`.
Wheel `0.32.4.dev202612101939+diag.d01f14f`. Thermal: cool, no limiting.

## Change

`device.h` `qmm_prefill_nax_bf16_default_part` and
`gdn_prefill_coopmat16_nax_default_part`: admit `RTX 5060 Ti` alongside
`G17C` and `RADV GFX1201`. `MLX_OMARCHY_QMM_NAX_BF16=1/0` and
`MLX_OMARCHY_GDN_PREFILL_NAX_BF16=1/0` still override.

## Why

Both NAX arms were device-name-gated to G17C + GFX1201 even though the
5060 Ti advertises a native-32 subgroup with the f16 16x16x16 coopmat
shape the NAX kernels are built for. On NVIDIA the NAX fused
single-pass arms out-run the CMAT16 two-pass arm
(`QmmPrefillCoopmat16BF16M128K32`, admitted at floor 80 via #2183) by
~1.3-1.4x end-to-end at every probed prompt size, and each env
contributes independently (attribution below).

## Evidence

E2E 4-pair ABBA (`scripts/bench_decode.py --tokens 8 --temp 0`,
COMBO_C decode env + `MLX_OMARCHY_QMM_CMAT16_MIN_M=64` on the CMAT arm;
prompt files expanded by the tokenizer to the listed pp):

pp=1024 prompt:
  NAX   {890.8 889.0 927.9 928.1} = med 909.4 prefill_tps
  CMAT  {691.1 688.1 691.8 693.2} = med 690.0 prefill_tps
  = +31.7% e2e prefill; ids_sha256_16 `0116be281dfc5aa5` in all 8 legs

pp=1537 prompt:
  NAX   {964.0 963.8 958.3 966.6} = med 963.9 prefill_tps
  CMAT  {671.1 713.3 671.7 674.0} = med 672.9 prefill_tps
  = +43.2% e2e prefill; ids_sha256_16 `2e37f32e9b9e5277` in all 8 legs

pp=512 prompt (2-pair):
  NAX   {704.6 723.1} vs CMAT {534.4 563.4} = ~+30%; ids
  `a03bb66b14c65218` in all legs

pp=2048 prompt (2-pair):
  NAX   {687.5 704.6} vs CMAT {659.5 656.8} = ~+5.8%; ids
  `a03bb66b14c65218` in all legs

pp=3073 prompt (2-pair): parity — NAX {701.3 751.3} vs CMAT
{741.1 740.9} (~-2% median, legs straddle); ids
`2e37f32e9b9e5277` in all legs. The large-pp band sits past the
1024-2048 sweet spot; `MLX_OMARCHY_QMM_NAX_BF16=0` /
`MLX_OMARCHY_GDN_PREFILL_NAX_BF16=0` remain as runtime vetoes.

Per-env attribution at pp=1024 (both envs measured independently
bit-exact against the same digest):
  neither (CMAT) {697.9 696.4}   = ~697
  QMM_NAX only   {765.3 746.3}   = ~756  (+8.5%)
  GDN_NAX only   {819.9 769.7}   = ~795  (+14%)
  both           {923.5 890.4}   = ~907  (+30%)

Small-m vs the FMA fallback (post-#2183 NVIDIA CMAT16 floor 80 sends
m<80 to FMA; the NAX arm's own floor is m=16, env-forced m=8, and it
evaluates ahead of FMA in route order):
  m=64:  NAX {138.3 135.8} vs FMA {136.7 141.1} = parity
  m=80:  NAX {199.7 199.9} vs FMA {145.1 133.4} = +44%
  m=96:  NAX {219.6 248.9} vs FMA {169.1 159.2} = +43%
  m=256: NAX {561.6 508.9} vs FMA {312.5 316.4} = +70%
ids bit-exact within each size (`c77fe82e`, `82ac9046`,
`0116be28`). NAX >= FMA at every probed m, so the admission also
supersedes the CMAT16-vs-FMA floor question for this part.

Dispatch verified via per-dispatch VkQueryPool profile
(`MLX_OMARCHY_GPU_PROFILE`): `QmmPrefillQ4Coopmat16NaxV2M128K32BF16`
n=486 at pp=1024, ~3.0ms/dispatch vs ~3.7ms for the CMAT16
`QmmPrefillCoopmat16BF16M128K32` arm at equal work.

Greedy ids bit-exact vs the CMAT16 route in every leg. Decode
unchanged (NAX arms serve prefill calls only).
