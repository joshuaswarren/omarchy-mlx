# G15S (M3 Pro 14) GDN prefill: recur32 mode 1 admitted — prefill +6.04% (pf480) / +8.64% (pf2048), bit-exact

2026-12-12, wFW (google-ai-ultra/gemini-4-neon). MacLab V2 hill-climb dispatch: the M3 Pro 14 (G15S B1) was missing from `gdn_recur32_default_mode`'s measured part list (default 0 = exact scan + chunked coopmat/hoist). Screen found the signal; this receipt carries the 4-pair / 3-pair verification.

## Setup
- Box: leased MacLab V2 M3 Pro 14, `Apple M3 Pro (G15S B1)`, Mesa 26.3.0-devel Borealis (Honeykrisp ICD), Vulkan 1.4.363, wheel `0.32.4.dev202612112302+51ee0bd3c5` (staged on-box; that rev sits 1 commit diverged from main at measurement time — the staged wheel predates the divergence, which touches no GDN route).
- Model: `SiddhJagani/Qwen3.8-2B-mlx-4Bit` (hybrid 18 GDN + 6 full-attention layers).
- Per-leg command: `/var/tmp/omxstage/venv/bin/python /var/tmp/omxstage/child.py SiddhJagani/Qwen3.8-2B-mlx-4Bit <ctx_words> <gen_tokens>` with the arm env set; base arm = env unset (default mode 0), B arm = `MLX_OMARCHY_GDN_RECUR32=1` (mode 1, T>=64 chunked route). Interleaved arms, token-id SHA-256 per leg.

## pf480 verification (ctx 480 words, 32 greedy tokens, 4 interleaved pairs)
| leg | base prefill tok/s | recur32 prefill tok/s | base decode ms | recur32 decode ms |
|---|---:|---:|---:|---:|
| 1 | 1246.7 | 1321.2 | 9.434 | 9.435 |
| 2 | 1245.8 | 1321.3 | 9.445 | 9.448 |
| 3 | 1245.6 | 1322.0 | 9.451 | 9.486 |
| 4 | 1246.0 | 1320.7 | 9.437 | 9.440 |

Median prefill **1246.0 -> 1321.3 tok/s (+6.04%)**, 4/4 pair wins; decode -0.03% (flat). Token-id digest `4726baceecb805ed414e6bbb1e02ba653b34be146de2e3ef2459ca4a7c550965` identical on all 8 legs — bit-exact.

## pf2048 (ctx 2048 words, 8 tokens, 3 interleaved pairs)
| leg | base prefill tok/s | recur32 prefill tok/s |
|---|---:|---:|
| 1 | 987.0 | 1071.9 |
| 2 | 987.3 | 1073.1 |
| 3 | 988.1 | 1072.6 |

Median **987.3 -> 1072.6 tok/s (+8.64%)**, 3/3 pair wins; digest `a44b8456df25f715862c01446997d5134390e09772c295849e8ff07b82ff1085` identical on all 6 legs — bit-exact.

## pf512 digest check (w7C ask — G15G flipped at pf512, G15S must not)
One leg per arm at ctx 512: base and `MLX_OMARCHY_GDN_RECUR32=1` both produce token-id digest `48d366ef339eb727aacc5ad933f068d2efc834c89194f25168bfb8c247fee2da` (match); prefill 1301.5 -> 1393.5 tok/s (+7.1%). No pf512 token flip on G15S.

## Change
`gdn_recur32_default_mode`: `G15S` joins the mode-1 maskless list (G14C, G14G, G16G, G13G, G13C, G13S, G17P). Masked prefill stays 0 (unmeasured on G15S). Kill switch: `MLX_OMARCHY_GDN_RECUR32=0`. Test: `G15S takes recur32 mode 1 on maskless GDN prefill` in `test_capability_simulation.cpp`.

Author-Model: google-ai-ultra/gemini-4-neon
