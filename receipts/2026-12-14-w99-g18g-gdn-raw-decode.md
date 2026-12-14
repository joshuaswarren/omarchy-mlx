# G18G (Apple M6) GDN raw-gates decode admission — driver-whitelisted default-ON

- **Date:** 2026-12-14
- **Author-Model:** `devin/swe-2`
- **Source commit:** `897feb83d` (origin/main) + this PR's diff; measured wheel `mlx_omarchy-0.32.4.dev202612142320+897feb83d-cp314-cp314-linux_aarch64.whl`
- **Host:** m6 (placeholder), kernel `7.3.0-m6-union+`
- **Device:** Apple M6 (G18G B1), Borealis Vulkan (Honeykrisp-derived), Mesa 26.3.0-devel, api 1.4.363
- **Driver builds verified:** `git-6f9c4c547a` (packaged `honeykrisp_icd.aarch64.json`) and `git-3f330c9770` (system `asahi_icd.aarch64.json`); both shas are the admission whitelist

## Change

`GatedDeltaUpdate::use_fallback` gains a trailing `const bool raw_gates` param
(`patches/mlx-gated-delta-raw-fallback.patch`; upstream decl, defaulted, only
`gated_delta_update_raw` passes true). On gpu+omarchy the raw-gates route
answers through the new `gdn_g18g_decode_fused_default_part(device_name,
driver_sha)`: non-G18G parts fuse unconditionally (unchanged), G18G keeps the
`MLX_OMARCHY_GDN_G18G_FUSED` bisection env (set+nonzero forces fused) and
otherwise admits on the two verified driver builds. Forward/prefill stays
composed via `gdn_g18g_composed_default` (the chunked forward still drifts
~3e-8 on the post-#1688 driver). The raw-gates → Sg32 conv+delta+norm eager
fold is gated by `gdn_conv_delta_norm_default_part` and stays closed on G18G
(the coalesced Sg32 family still diverges there: arm C below).

## Why it is safe

Raw mode is contract-bound to T==1 (`fused_ready=false` → composed for T>1),
so admitting `raw_gates` cannot leak into the broken forward scan. The
admitted kernel route is the prefetch-GQA family
(`gdn_pf_gqa_default_part` is no-gating): `GatedDeltaDecodeBF16PfGqa`, the
family arm B verifies bit-exact below. `gdn_decode_coalesced_default`,
`gdn_conv_coalesced_f32a_default`, and `gdn_conv_delta_norm_default_part`
keep G18G closed, so the Sg32/coalesced families cannot engage.

## Doctest battery (m6, patched build)

| Suite | Driver | Arm | Result |
|---|---|---|---|
| `omarchy_gdn_g18g_ops_route_tests` | 6f9c4c547a | default | 7/7 — raw decode T=1: **1 dispatch fused vs 20 composed** (D=128); gated decode 16 vs 15 composed; prefill T=32 480 vs 480 composed |
| same | 3f330c9770 | default | 7/7 — same: `driver_sha=3f330c9770 -> fused`, 1 vs 20 |
| `omarchy_gdn_conv_delta_tests` | both shas | `FUSED=1` | 17/17 cases, **647/647 assertions bit-exact** vs production chain (incl. f32-A_log GQA Hk=16/Hv32 Dk=Dv=128 taps=4 — Qwen4-35B-A3B's exact GDN geometry) |
| same | — | `FUSED=0` | 10 cases fail: the op's internal composed chain differs byte-wise from `production_pair` (pre-existing quirk; the op is never called composed on G18G — callers compose externally) |
| same | — | coalesced Sg32 forced | 4 cases diverge — Sg32 family NOT admitted |
| `omarchy_gdn_decode_batch_tests` | 6f9c4c547a | `FUSED=1` | 8/9 (masked-prefill single-pass case fails: prefill stays excluded) |
| `omarchy_gdn_bf16_state_tests` | 6f9c4c547a | default | 12/12 |
| `omarchy_gdn_legacy_policy_tests` | 6f9c4c547a | default | 3/3 |
| `omarchy_fused_chain_tests` | 6f9c4c547a | default | 139/148 — 9 pre-existing broadcast/sdpa/cast-edge failures; no GDN fold case regresses (the new gate is unreachable outside `GatedDeltaUpdate(raw_gates)` tape nodes) |

## e2e decode ABBA — Qwen3.5-4B-4bit on m6 (same GDN route family as Qwen4-35B)

Qwen4-35B-A3B-4bit (31.26 GB weights) cannot load on m6: unified RAM 29 GB
and `total_memory` (GPU heap) 16,049,504,256 B — `vkAllocateMemory` fails at
load. The e2e vehicle is `mlx-community/Qwen3.5-4B-4bit` (snapshot
`0e7ffd5c629ef7719d4cbc04069232580bfa9d9c`, weights sha256 prefix
`5fb9acd024686638`), which shares Qwen4's GDN decode route geometry
(Hk=16, Hv=32, Dk=Dv=128, taps=4, f32 A_log) and the same
`gated_delta_update_raw` → `GatedDeltaDecodeBF16PfGqa` dispatch.

Command (4-pair interleaved `A B B A A B B A`, EOS suppressed, 64 pinned
tokens/leg, provenance-asserted wheel):

```
scripts/defer_commit_abba.py --arm-env MLX_OMARCHY_GDN_G18G_FUSED \
  --a 0 --b unset --model <Qwen3.5-4B-4bit snapshot> \
  --prompt "Write a short essay about the history of the steam engine." \
  --tokens 64 --cycles 2 --wheel dist/mlx_omarchy-0.32.4.dev202612142320+897feb83d-...whl
```

| Leg | Arm | Env | decode tok/s | ids_sha256_16 |
|---|---|---|---:|---|
| 0 | A composed | `=0` | 18.41 | d475dbb5eddd8ca9 |
| 1 | B fused | unset (whitelist) | 32.29 | d475dbb5eddd8ca9 |
| 2 | B fused | unset | 32.28 | d475dbb5eddd8ca9 |
| 3 | A composed | `=0` | 16.84 | d475dbb5eddd8ca9 |
| 4 | A composed | `=0` | 18.64 | d475dbb5eddd8ca9 |
| 5 | B fused | unset | 31.75 | d475dbb5eddd8ca9 |
| 6 | B fused | unset | 32.35 | d475dbb5eddd8ca9 |
| 7 | A composed | `=0` | 17.57 | d475dbb5eddd8ca9 |

- **A median 17.99 tok/s, B median 32.28 tok/s → 1.79x decode, 4/4 unanimous pairs.**
- **Token IDs identical on all 8 legs** (`d475dbb5eddd8ca9`) — 0-ULP greedy decode.
- Provenance: `mlx-omarchy 0.32.4.dev202612142320+897feb83d`, `verified=match`, single provenance across legs.
- Arm B is the shipping default on this driver: env unset → `gdn_g18g_decode_fused_default_part` → whitelist → fused. On an unlisted driver the same wheel composes (fails closed to correct output).

## Vulkan device reopen

The battery + ABBA reopen the device per process; dozens of open/eval/close
cycles ran clean on both ICDs. The RX 7600 (amdgpu) is absent from this
measurement: its DRM nodes are gone pending a wedged unbind (see lane
report); the aurora-integrated GPU path is unaffected.
