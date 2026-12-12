# G16S (M4 Pro 14) hill-climb screen — no improvement detected across 15 route arms

2026-12-12, wFW (google-ai-ultra/gemini-4-neon). MacLab V2 multi-chip hill-climb dispatch (Joshua #11303/#11320/#11362): hypothesize -> build -> bit-exact parity -> warm interleaved ABBA on the M5 Pro 14 (G17S), the M4 Pro 14 (G16S), and/or the M3 Max (G18G), targeting Qwen3.8-2B-4bit et al.

## Outcomes per box
- **G17S (M5 Pro 14)**: `MLX_OMARCHY_GREEDY_WORD=1` measured +11.38% decode / +0.27% prefill, digest-exact, 4/4 pairs on Qwen3.8-2B-mlx-4Bit by the staged G17P rig; admitted to the greedy-word default as joshuaswarren/omarchy-mlx#2208 (merged 2026-12-12 07:09Z). This lane verified the box state and released the lease.
- **G16S (M4 Pro 14, `Apple M4 Pro (G16S B1)`, Mesa 26.3.0-devel Borealis git-78d870ebcc, Vulkan 1.4.363, wheel `0.32.4.dev202612120109+f7c556d0e` — a main ancestor)**: this lane's screen, below. **no improvement detected in this screen** — all 15 route arms land inside the same-config repeat band.

## Exact run command
Each leg is one child process, so the live-read env flags re-resolve per arm:

```
/var/tmp/omxstage/venv/bin/python /var/tmp/omxstage/child.py \
    SiddhJagani/Qwen3.8-2B-mlx-4Bit 480 32        # ctx words = 480, 32 greedy tokens
```

with the arm's env (`MLX_OMARCHY_...=1` comma list) set in the child environment. The screen driver interleaves arms: for each pair, every arm runs one leg (base first), for 2 pairs — so A and B legs alternate in time. Each leg prefills once (fresh prompt cache), decodes 32 greedy tokens, reports the median decode ms over the 31 steady steps, prefill tok/s, and the SHA-256 of the generated token-id list.

## Token-id digest (full, per leg, both screens)
`3c7e9aae01295fcf7c2dd7d8b347253028e3fe06f891dd7943f33a6925b041a8` — identical for **all 34 legs** (12 arms x 2 pairs + base legs + 5 GDN-toggle arms x 2 pairs), i.e. bit-exact greedy token parity in every arm.

## Noise band (computed from repeated same-config legs, not treatment deltas)
Same-config leg-pair deltas — base legs across pairs and each arm's own two legs — ranged 0.03% to 0.36% decode ms (largest: sw-16 5.833 -> 5.854, 0.36%; base screen1 5.869 -> 5.852, 0.29%; base screen2 5.838 -> 5.847, 0.15%). With only 2 legs per arm this repeat spread is the noise reference: an arm is classified **falsified (no improvement detected)** when its treatment delta stays at or below the largest same-config repeat spread (0.36%). The largest treatment delta observed was tile1 at -0.31% — inside the repeat spread, so the -0.31% itself must not be read as a noise-band definition. No arm approaches the 1% bar, let alone the 5% dispatch target.

## Screen 1 — 11 arms + base, per-leg raw timings (decode_med_ms / prefill_tokps)
Arms: `MLX_OMARCHY_GREEDY_WORD=1` (gw), `GDN_COALESCED=1` (gdn-coal), `GDN_COALESCED=1,GDN_DVSPLIT=1` (gdn-coal-dv), `GDN_SG32_FAST=1` (gdn-sg32), `GDN_CONV_DELTA=1` (gdn-cd1), `GDN_RECUR32=1` (gdn-recur32), `MULTI_R2S16=1` (mult16), `MULTI_4M_R2S15=1` (mult4m), `MULTI_3M_R2S32=1` (mult3m-s32), `INKLING_SWIGLU_R2S16=1` (sw-16), `Q4_UPFRONT=1` (q4-upfront).

```
pair1 base:       5.869 / 1158.8   pair2 base:       5.852 / 1797.2
pair1 gw:         5.848 / 1805.1   pair2 gw:         5.854 / 1803.9
pair1 gdn-coal:   5.874 / 1783.6   pair2 gdn-coal:   5.873 / 1782.4
pair1 gdn-coal-dv:5.852 / 1806.6   pair2 gdn-coal-dv:5.859 / 1797.3
pair1 gdn-sg32:   5.864 / 1781.6   pair2 gdn-sg32:   5.873 / 1795.6
pair1 gdn-cd1:    5.860 / 1803.3   pair2 gdn-cd1:    5.861 / 1782.5
pair1 gdn-recur32:5.852 / 1794.1   pair2 gdn-recur32:5.868 / 1783.7
pair1 mult16:     5.871 / 1789.3   pair2 mult16:     5.879 / 1792.7
pair1 mult4m:     5.856 / 1806.6   pair2 mult4m:     5.846 / 1799.0
pair1 mult3m-s32: 5.862 / 1781.4   pair2 mult3m-s32: 5.881 / 1789.2
pair1 sw-16:      5.833 / 1782.2   pair2 sw-16:      5.854 / 1788.4
pair1 q4-upfront: 5.884 / 1792.8   pair2 q4-upfront: 5.882 / 1775.7
```

Median deltas vs base (5.87 ms): gw +0.26%, gdn-coal-dv +0.17%, mult4m +0.22%, gdn-cd1 +0.14%, sw-16 +0.26%, gdn-coal -0.09%, gdn-sg32 -0.07%, gdn-recur32 +0.02%, mult16 -0.17%, mult3m-s32 -0.20%, q4-upfront -0.26%. (The pair1 base prefill 1158.8 is a cold-compile artifact; every other leg prefills ~1790.)

## Screen 2 — 4 GDN route toggles + base, per-leg raw timings
`MLX_OMARCHY_GDN_PF_WIDE=1` (pf-wide), `MLX_OMARCHY_GDN_PF_GQA=0` (pf-gqa-off), `MLX_OMARCHY_GDN_DECODE_TILE=1` (tile1), `MLX_OMARCHY_GDN_DECODE_TILE=0` (tile0).

```
pair1 base:     5.838 / 1805.9   pair2 base:     5.847 / 1804.4
pair1 pf-wide:  5.853 / 1783.2   pair2 pf-wide:  5.855 / 1784.8
pair1 pf-gqa-off:5.848 / 1779.5  pair2 pf-gqa-off:5.834 / 1782.3
pair1 tile1:    5.865 / 1796.8   pair2 tile1:    5.863 / 1803.0
pair1 tile0:    5.859 / 1776.0   pair2 tile0:    5.842 / 1781.3
```

Median deltas: pf-wide -0.14%, pf-gqa-off -0.02%, tile1 -0.31%, tile0 -0.21%. The equal-head-count `gdn_pf_wide` default (G14C/G13C only) does not extend profitably to G16S, and the G16S-included `gdn_pf_gqa` default stays the faster arm.

## Verdict
**15 route arms falsified** (11 screen-1 arms + 4 screen-2 toggles; base is the reference, not an arm). No improvement detected in this screen for G16S decode on Qwen3.8-2B (~5.85-5.88 ms/token across every arm); no gate widening is justified; no production change ships. The G17S +11.4% decode default is the one shipped win of this climb (via #2208).

## Ops notes
- `lab lease` + `lab exec` (root) on Volunteer Macs: stage everything under `/var/tmp` (`/var/tmp/omxstage` on the M4 Pro 14: venv + main-based wheel + Qwen3.8-2B-mlx-4Bit HF snapshot); release leases when done.
- The lab `releases/latest` asset may be a kit-branch wheel (w7x-g15s-kit, built from a main ancestor `f7c556d0e`) — check the rev is an ancestor of main before using it for gate comparisons.
- `lab exec` does not forward stdin; ship scripts via `base64` inside the exec command.
- `MLX_OMARCHY_QMM_VEC_Q4_WORD=0` sanity check on G13G collapsed decode 36.1 -> 7.5 tok/s (flag load-bearing).

Author-Model: google-ai-ultra/gemini-4-neon
