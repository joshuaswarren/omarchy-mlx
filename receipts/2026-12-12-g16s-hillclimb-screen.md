# G16S (M4 Pro 14) hill-climb screen — 17 route arms falsified, defaults already optimal

2026-12-12, wFW (google-ai-ultra/gemini-4-neon). MacLab V2 multi-chip hill-climb dispatch (Joshua #11303/#11320/#11362): hypothesize -> build -> bit-exact parity -> warm interleaved ABBA on the M5 Pro 14 (G17S), the M4 Pro 14 (G16S), and/or the M3 Max (G18G), targeting Qwen3.8-2B-4bit et al.

## Outcomes per box
- **G17S (M5 Pro 14)**: `MLX_OMARCHY_GREEDY_WORD=1` measured +11.38% decode / +0.27% prefill, digest-exact, 4/4 pairs on Qwen3.8-2B-mlx-4Bit by the staged G17P rig; admitted to the greedy-word default as joshuaswarren/omarchy-mlx#2208 (merged 2026-12-12 07:09Z). This lane verified the box state and released the lease.
- **G16S (M4 Pro 14, `Apple M4 Pro (G16S B1)`, Mesa 26.3.0-devel Borealis git-78d870ebcc, Vulkan 1.4.363, wheel `0.32.4.dev202612120109+f7c556d0e`)**: this lane's screen, below. **Falsified** — every arm within noise.

## G16S screen 1 (Qwen3.8-2B-mlx-4Bit, ctx ~480, 32 greedy tokens, 2 interleaved pairs per arm, token-id SHA digest per leg)
All arms bit-exact vs base (`3c7e9aae…`). Decode medians vs base 5.87 ms:

`gw` +0.26%, `sw-16` +0.26%, `gdn-coal-dv` +0.17%, `mult4m` +0.22%, `gdn-cd1` +0.14%, `gdn-recur32` +0.02%, `gdn-sg32` -0.07%, `gdn-coal` -0.09%, `mult16` -0.17%, `mult3m-s32` -0.20%, `q4-upfront` -0.26%. Prefill ~1790 tok/s warm in every arm (a pair-1 base 1159 tok/s was a cold-compile artifact).

## G16S screen 2 (GDN route toggles, same protocol)
`MLX_OMARCHY_GDN_PF_WIDE=1` -0.14%, `MLX_OMARCHY_GDN_PF_GQA=0` -0.02%, `MLX_OMARCHY_GDN_DECODE_TILE=1` -0.31%, `=0` -0.21% — all bit-exact, all noise. The equal-head-count `gdn_pf_wide` default (G14C/G13C only) does NOT extend profitably to G16S, and the G16S-included `gdn_pf_gqa` default is already the faster arm.

## Verdict
G16S decode for Qwen3.8-2B is saturated at ~5.85 ms/token with the shipped defaults; 17 arms falsified with bit-exact digests and interleaved pairs. No gate widening is justified; no production change ships. The G17S +11.4% decode default is the one shipped win of this climb (via #2208).

## Ops notes
- `lab lease` + `lab exec` (root) on Volunteer Macs: stage everything under `/var/tmp` (`/var/tmp/omxstage` on the M4 Pro 14: venv + main-based wheel + Qwen3.8-2B-mlx-4Bit HF snapshot); release leases when done.
- The lab `releases/latest` asset may be a kit-branch wheel (w7x-g15s-kit, built from a main ancestor `f7c556d0e`) — check the rev is an ancestor of main before using it for gate comparisons.
- `lab exec` does not forward stdin; ship scripts via `base64` inside the exec command.
- `MLX_OMARCHY_QMM_VEC_Q4_WORD=0` sanity check on G13G collapsed decode 36.1 -> 7.5 tok/s (flag load-bearing).

Author-Model: google-ai-ultra/gemini-4-neon
