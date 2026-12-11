# w9S: G16S (Apple M4 Pro) GDN decode -> coalesced (equal-head)

## Claim

G16S was the last M4-generation part missing from
`gdn_conv_coalesced_default` while its G16G/G16C siblings and G17S
hold the fused conv+delta+norm route for equal-head shapes
(hk == hv); its `gdn_conv_coalesced_f32a_default` and
`gdn_conv_sg32_fast_default` siblings already admit it. Equal-head
GDN decode on the M4 Pro dispatched the Pf path
(`GatedDeltaDecodeConvNormBF16PfWide`) instead. Measured on MacLab V2
`m4pro` ("Apple M4 Pro (G16S B1)", Borealis Mesa): the fused route is
a decode win on this part too, mirroring the G16C admission (#2157,
+9.7%).

## Numbers (Qwen3.8-2B-mlx-4Bit, hk = hv = 16, ctx512 prompt, greedy)

Env-forced sweep on the diag wheel (405a8ae, 2 reps per arm,
interleaved, gen 64):

| leg                       | decode tok/s (rep1/rep2) | vs base |
|---------------------------|--------------------------|---------|
| stock defaults (PfWide)   | 191.9 / 192.2            | -       |
| GDN_COALESCED=1           | 204.1 / 204.2            | +6.4%   |
| +GDN_SG32_FAST=1          | 204.3 / 204.5            | +6.5%   |
| GDN_DVSPLIT=1             | 191.8 / 192.2            | flat    |
| SDPA_TRANSPOSE=1          | 192.2 / 192.2            | flat    |

(GDN_SG32_FAST is already default on G16S; the forced stack adds
+0.1%, same shape as G16C's +0.2%.)

4-pair interleaved ABBA on the PR-head release wheel
(51ee0bd, arm off = MLX_OMARCHY_GDN_COALESCED=0, arm new = PR
default, gen 128, one session):

| pair | off | new |
|------|------|------|
| 1 | 177.28 | 187.98 |
| 2 | 177.08 | 188.08 |
| 3 | 176.67 | 187.64 |
| 4 | 176.91 | 187.81 |

median 177.00 -> 187.90 tok/s = **+6.16%**, 4/4 pair wins.

## Parity

- Env sweep: ids_sha `b625ace76bf9` identical across all 10 legs
  (gen 64).
- PR-head ABBA: ids_sha `84e34c5bc7d1` identical across all 8 legs
  (gen 128) - bit-equal greedy output under both arms.

## Also measured, not admitted

- `SDPA_ONLINE_ROPE` on Qwen3-4B-4bit (HD=128): regressive at both
  ctx 512 (93.5-93.8 vs 98.4-98.5 base, -4.9%) and ctx 1024
  (81.3-81.4 vs 88.0-89.8, -7.7%); split=2/4 land at 78.6-85.9. The
  G16C HD=128 win (+4.97%, #2170) does not transfer down a class;
  the G16S HD=128 max_keys stays 0.
- 2B prefill (prompt_tps at p512/p2048): flat under
  GDN_COALESCED (+1.2%/+0.4%, within noise) and GDN_RECUR32=2
  (flat - mode 2 is already the G16S default).
- `prefill_budget`: G16S already runs prefill_budget == budget ==
  15000 (encoder.h row), so the G16G +11.2% split lever has no
  headroom here.

## Change

- device.h: add G16S to the equal-head clause of
  `gdn_conv_coalesced_default`; comment records the measurements.
- test_gdn_conv_delta.cpp: pin the G16S admit + eq-head gate.
