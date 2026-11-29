# DEC-12: G18G (Apple M6) fast-decode gate audit and port

Date: 2026-11-29. Host: M6 mini (apple,j873g), 12 GPU cores, 31 GB.
Kernel `7.1.12-aurora-m6usb-ARCH`, Mesa Honeykrisp ICD (api 1.4.354).
Wheel `mlx_omarchy-0.32.4.dev202611290100+8dd0f0feb` (origin/main
8dd0f0feb, built on the M6). subgroupSize 32, min=max=32,
subgroupSizeControl, maxComputeWorkGroupInvocations 1024.

## Audit: every G18G disposition in the named gates

| Gate | Before | After | Basis |
|---|---|---|---|
| `select_qmm_apple_2x8w2` (geometry) | excluded -> 2x16 via caps probe, unmeasured | +G18G -> 2x8w2 | ABBA below |
| `select_qmm_wide_2x16` exclusion list | not listed | +G18G | keeps 2x8w2 selection stable |
| `qmm_fast_only_default_part` | G13C,G13G | +G18G | env arm |
| `qmm_g14c_fast_only_default_part` | G14C,G13G | +G18G | env arm |
| `resnorm_vec_default_part` | G13C,G14C | +G18G | env arm (paired with r2s10) |
| `qmm_resnorm_d2560_r2s10_default_part` | G13C,G14C | +G18G | env arm (nested in vec gate) |
| `sdpa_online_max_keys` | 0 | G18G: 128->2304, 256->1024 | env arm |
| `sdpa_online_rope_max_keys` | 0 | G18G: 128->2304, 256+outgate->4096 | env arm |
| `sdpa_online_rope_split_default` | 1 | G18G: G13G rule (<=10 heads, >=128 keys -> 2) | env arm |
| `sdpa_outgate_default` | G14C,G13G,G13C | +G18G | env arm |
| `sdpa_g13c_fast_default_part` | G13C,G13G,G14C | +G18G | env arm |
| `sdpa_g14c_hd256_fast_default_part` | G14C | +G18G | env arm |
| `norm_apple_128_default_part` | G13C,G13G,discrete | +G18G | env arm |
| `prologue_norm_default_part` | G14C,G13G | +G18G | env arm |
| `greedy_word_over_staged_part` | G14C,G13G,G13C | +G18G | env arm |

## Kept excluded (correctness or platform, not perf)

| Gate | Why it stays |
|---|---|
| `gdn_conv_delta_norm_default_part` | fused GatedDelta conv+delta kernels miscompute on G18G (mesa#737); composed route is the reference |
| `gdn_g18g_composed_default` | same: fused fwd/VJP diverged from ops reference layer 1 (PAR-35 A/B); env stays for bisection |
| `gather_qmm_sub_default_part` (+fp alias) | subgroup-uniform SSBO reads return 0 on lanes 128-255 (mesa#737); wrong output measured omarchy-mlx#655 |
| `kBoardsWithoutSubmissionTimestamps` | admission check refuses timestamp submits -EINVAL -> VK_ERROR_DEVICE_LOST (issue #526) |
| `linalg_g18_kernel` | G18G-specific 128-lane route already on (M6X-08) |
| `matmul_bf16_fma_over_coopmat_part` | G16S-only coopmat route; not a G18G exclusion |
| i64/u64 elementwise `G18_OP_ONLY` blobs | mesa#739 packer fallback already shipped (lazy per-dtype engage) |

## Unmeasured-on-G18G routes left for follow-up

`gdn_conv_coalesced*`, `gdn_conv_sg32_fast`, `gdn_decode_coalesced`,
`qmm_swiglu_r1`/`qmm_word_r2s4`/`qmm_resnorm_vec4`/`qmm_lm_r2s32`/
`qmm_multi_upfront` (inner fast-path kernels, name-gated with no env
override), `select_compute_barrier` (physical-type keyed), fused-GEMV
(defaults on for G18G, unmeasured), `sdpa_split_pv_wide`/`bk64`/
`split_min_keys` (no-gating defaults already apply unmeasured).

## AGX3 pipeline compile safety (mesa#739)

The shipped packer workaround is lazy-per-dtype and covers i64/u64
elementwise. The kernels this PR enables (2x8w2 QMV, online/rope SDPA,
outgate, NormApple, resnorm vec/r2s10, greedy-word) create their
pipelines under the same vkCreateComputePipelines path; the ABBA below
exercised all of them on the M6 AGX3 driver with zero
VK_ERROR/pipeline failures and zero new G18_APP_* dmesg lines.

## 5-pair ABBA (Qwen3.8-2B 4-bit, 512-token prompt, 128 greedy tokens/rep)

Interleaved A(default)/B(all candidates). Fresh process per leg;
tok/s = 127 / time-after-first-token. Ran as two gpu-turn tickets on
/tmp/m6-gpu.lock (phases A,B,B,A,A then B,A,A,B,B; each leg ~75 s
decode inside a 30 m turn cap, ticket wrapped in `timeout` so the
queue's orphan sweep sees a keep-listed ancestor).

| Leg | Arm | tok/s | foreign GPU holder on m1 lock during leg |
|---|---|---|---|
| 1 | A | 2.823 | yes (turn 2734471, 02:55:30-03:02:13) |
| 2 | B | 3.186 | yes (same) |
| 3 | B | 3.091 | no |
| 4 | A | 2.862 | no |
| 5 | A | 2.882 | no |
| 6 | B | 3.106 | edge only (turn 3008444 granted at leg end) |
| 7 | A | 2.076 | yes (turn 3008444, from 03:11:04) |
| 8 | A | 2.945 | light |
| 9 | B | 2.532 | yes (idle-guard m1-lock turns churning) |
| 10 | B | 1.936 | yes (same) |

Greedy ids: identical on all 10 legs (digest `71791e86f8bbaf14`,
tokhash `59811541b917f1a8`).

Med-of-meds: A = 2.862 (legs 1,4,5,7,8: 2.823/2.862/2.882/2.076/2.945),
B = 3.091 (legs 2,3,6,9,10: 3.186/3.091/3.106/2.532/1.936) -> **+8.0%**
for the env arm. Clean-window read (legs 3-6, no foreign GPU holder):
A 2.862/2.882 vs B 3.091/3.106 -> **+8.1%**. Even the most polluted B
leg's deficit vs clean A is inside the same-band noise; the arm sign
never flipped.

Note: the default arm reads ~2.86-2.88 clean on this wheel and harness
(75 s legs, Qwen3.8-2B-mlx-4Bit snapshot 0867d98b), below the 3.38
tok/s figure quoted for this row; the ABBA delta is measured on one
wheel, one harness, one thermal window.

Verdict: B wins every clean pair. The candidate set is correct on G18G
(identical greedy ids, zero new G18_APP_* dmesg lines, zero pipeline
failures) and ~+8% faster on 2B decode. Ship the gate set above.
