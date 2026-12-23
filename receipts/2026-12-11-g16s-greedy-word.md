# w99: G16S (Apple M4 Pro) kernel-gate audit — greedy_word admission

## Claim

G16S was absent from `greedy_word_over_staged_part`, so greedy decode on
the M4 Pro ran the 8-stage K=2048 `QmmVecGreedyBF16` path where G14C,
G13G, G13C/D, G16G, G17C and G18G all run the 3-dispatch
`QmmVecGreedyWordBF16` route. Measured on MacLab V2 `m4pro`
("Apple M4 Pro (G16S)", asahi_icd, Borealis mesa-aurora): the word route
wins on this part too.

## Numbers (SiddhJagani/Qwen3.8-2B-mlx-4Bit, hk = hv = 16, greedy)

4-pair interleaved ABBA on one wheel
(`mlx_omarchy-0.32.4.dev202612112112+5caa93e`, arm off = defaults, arm on
= MLX_OMARCHY_GREEDY_WORD=1; 8 legs, decode ctx ~512+64 tok, 2 passes x
3 prompts, prefill-512 x5):

| pair | default (tok/s) | word (tok/s) | winner |
|------|-----------------|--------------|--------|
| 0    | 144.70          | 165.60       | word   |
| 1    | 144.32          | 165.85       | word   |
| 2    | 143.97          | 165.52       | word   |
| 3    | 143.77          | 165.65       | word   |

Median 144.15 -> 165.63 tok/s = **+14.9% decode**, 4/4 pair wins.
Prefill-512 flat (2068.8 -> 2068.1 tok/s, -0.03%).

Parity: identical greedy decode digest `53cc7b299d69` on all 8 legs —
bit-exact against the staged path, same as every prior admission.

Restore: `MLX_OMARCHY_GREEDY_WORD=0` brings back the staged path.

## Audit sweep (env-forced, 2-pair quick ABBA each, decode-limit 3)

Qwen3.8-2B-4bit:

| arm                                   | decode % | digest | verdict |
|---------------------------------------|----------|--------|---------|
| GDN_COALESCED=1                       | +5.75    | differs | NOT admitted — see below |
| GDN_COALESCED=1 + GDN_DVSPLIT=1       | +5.41    | differs | NOT admitted |
| GREEDY_WORD=1                         | +14.54   | same   | admitted (4-pair verify above) |
| MULTI_R2S16=1                         | -0.75    | same   | flat/regressive |
| MULTI_R2S16=1 + MULTI_4M_R2S15=1      | +0.44    | same   | below bar |
| SWIGLU_R2S16=1 (N=6144)               | -0.07    | same   | flat |
| RESNORM_R2S32=1 (row 2048)            | -11.99   | same   | regressive — exclusion confirmed |
| Q4_TOP1_GEMV=1                        | +0.03    | same   | flat |
| LM_R2S32=1                            | +0.22 / pf -1.52 | same | below bar |
| MULTI_3W_R2S19=1                      | -0.76    | same   | flat |

Qwen3-8B-4bit (dense qwen3, hidden 4096):

| arm                    | decode % | digest | verdict |
|------------------------|----------|--------|---------|
| GREEDY_WORD=1          | -0.0     | same   | flat |
| LM_R2S16_MIDSB=1       | -0.05    | same   | flat |
| SWIGLU_R2S16=1         | -0.01    | same   | flat |
| SWIGLU_R2S32=1         | +0.02    | same   | flat |
| MULTI_R2S16=1          | -0.31    | same   | flat |
| MULTI_3M_R2S32=1       | -13.29   | same   | regressive — exclusion confirmed |
| LM_R2S32=1             | -17.84   | same   | regressive — exclusion confirmed |
| Q4_TOP1_GEMV=1         | -0.02    | same   | flat |

## GDN_COALESCED on G16S: +5.7% but not bit-identical

10-prompt greedy-64 probe (same wheel): 6/10 prompts bit-identical; 4/10
flip a single argmax late (first divergence at steps 5/19/43/48/61) then
continue coherently — the near-tie-flip class, NOT the MULTI_R2S32
corruption class. Step-logprob probe on the 4 diverging prompts: every
flip is a real near-tie (top-2 logprob gap <= 0.125), but max|dlogprob|
over the shared prefix runs 0.375-0.75 — above the ~0.19 the RADV
equal-head admission documented, so it stays out on a conservative read.
`GDN_DVSPLIT` measured regressive stacked (-0.3pp) and its sibling part
G16C documented dvsplit regressive too, so the split stays out either
way. The +5.7% decode delta is real and reproducible (2/2 quick-pair
wins); candidate for admission if a numerics owner accepts the drift.

## Side notes

- Already default on G16S (no action): gdn_conv_coalesced_f32a,
  gdn_conv_sg32_fast, gdn_decode_coalesced, resnorm_vec4 (2048/4096),
  resnorm_r2s16_spec, resnorm_d2560_r2s10, swiglu_r1/r1s4, word_r2s4,
  vocab_tail_chunked, wave_sched, gdn prefill mode 2, sdpa steel hd256.
- Host: Arch ARM kernel 7.3.0-11-1-ARCH (MacLab V2 `m4pro`, validated),
  46 GB, wheel built on-device from 5caa93e + vulkan-headers.
