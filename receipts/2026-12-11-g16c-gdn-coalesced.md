# w9S: G16C (Apple M4 Max, t6041) GDN decode -> coalesced + Sg32Fast

## Claim

G16C was absent from nearly every part-specific decode default its
G16S/G17C siblings hold, so equal-head GDN decode on the M4 Max
dispatched the Pf path (`GatedDeltaDecodeConvNormBF16PfWide`) instead of
the fused coalesced route. Measured on MacLab V2 `m4-max-16`
("Apple M4 Max (G16C B1)", asahi_icd, mesa-aurora 26.3.0_devel): the
fused route is the winner on this part too.

`gdn_conv_dvsplit_default` stays unadmitted on G16C: the split measured
regressive here (215.2 tok/s stacked on coalesced+sg32fast, vs 218.9
without it; 197.8 solo vs 199.2 base). G17C's "the wider part needs the
split" does not transfer down a class.

## Numbers (Qwen3.8-2B-4bit, hk = hv = 16, ctx512 prompt, gen 128, greedy)

Env-forced sweep on the diag wheel (same session, one leg each):

| leg                                        | decode tok/s | vs base |
|--------------------------------------------|--------------|---------|
| stock defaults (PfWide)                    | 199.2        | -       |
| GDN_COALESCED=1                            | 218.5        | +9.7%   |
| +GDN_SG32_FAST=1                           | 218.9        | +9.9%   |
| +GDN_DVSPLIT=1                             | 215.2        | regressive |
| GDN_DVSPLIT=1 alone                        | 197.8        | regressive |

4-pair interleaved ABBA on the PR-head release wheel
(b80809d, arm off = MLX_OMARCHY_GDN_COALESCED=0, arm new = new default,
16 legs, one session):

| pair | off (tok/s)     | new (tok/s)     | winner |
|------|-----------------|-----------------|--------|
| 1    | 197.29 / 197.20 | 218.68 / 219.47 | new    |
| 2    | 196.92 / 197.14 | 218.79 / 218.98 | new    |
| 3    | 197.48 / 197.30 | 218.74 / 218.55 | new    |
| 4    | 196.37 / 197.37 | 218.75 / 218.52 | new    |

Median off 197.24 -> new 218.74 tok/s = **+10.9%**, 4/4 pair wins.

Parity: identical greedy token ids (`8e0e971ed8fe`) on all 16 ABBA legs
and on every sweep leg (`4a24d79a4f53`) — bit-exact across PfWide, Sg32,
Sg32Fast and the dvsplit pair on this model/part/prompt.

Restore: `MLX_OMARCHY_GDN_COALESCED=0` and/or
`MLX_OMARCHY_GDN_SG32_FAST=0` bring back the previous kernels.

## Side notes

- Qwen3-8B-4bit decode on the same box is flat under the SwiGLU /
  resnorm / qmm-pad env sweep (66.36 -> 66.49 tok/s); the 8B bottleneck
  sits elsewhere (QMM decode GEMV class), so those G16S levers were not
  admitted blind.
- `apple_gpu_cores` gained a G16C entry (40, top-bin convention): the
  coopmat prefill occupancy floor was vacuous on the part without it.
- Host: Arch ARM kernel 7.3.0-11-1.1, 14-core t6041, 36 GB. Wheel in the
  job: `mlx_omarchy-0.32.4.dev202612111959+b80809d` (parakeet-encoder
  bundle stripped for transport only).
