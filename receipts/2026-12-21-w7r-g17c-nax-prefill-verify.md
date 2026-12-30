# G17C (M5 Max, Borealis) — live verification: 32-lane NAX 16x16x16 coopmat prefill QMM (w7r)

Verification receipt for the capability-gated NAX prefill route on
m5-linux (#2668 admission gate + #2671 min-M 9 floor). The P0 premise —
"coopmat prefill required 64-lane subgroups" — was stale: the 32-lane
NAX route exists, fires by default on this part, and is bit-exact vs
every fallback. This receipt is the device evidence plus the one
coverage gap it exposed (capsim did not model the NAX arm).

Wheel under test: `mlx_omarchy-0.33.0.dev202612210319+1e405cff4`
(built on-host from a worktree at origin/main). All runs under
`flock /tmp/m5-gpu.lock`.

## Device truth

- "Apple M5 Max (G17C B1)" / Honeykrisp fork, `subgroup_size=32`
  (min==max), 32 KiB max shared, 1024 max workgroup invocations,
  5+ storage bindings, `storage_buffer_16bit_access` + `shader_int16`.
- `vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR`: subgroup-scope
  16x16x16 (and smaller) shapes for f16/bf16/int8/fp8 **plus the fp32
  8x8x8 row the Dec-1 capsim note claimed** — proven live by the
  control arm below landing inside the `coopmat_reachable` block.
- The 64-lane wave kernel `QmmPrefillCoopmatBF16x16` is structurally
  unreachable here (no wave64 admission on this part) — correctly.

## Dispatch trace (`[rtmod] DISPATCH kernel=` + `compute_kernel_name`)

| cell | env | kernel |
|---|---|---|
| bf16 q4 g64, M=64, K=1024 | default | 1667 `QmmPrefillQ4Coopmat16NaxV2M64K32BF16` |
| bf16 q4 g64, M>=256 | default | 1024/1025 `QmmPrefillQ4Coopmat16NaxV2M128K32BF16` |
| bf16 q4 g64, M=64 | `MLX_OMARCHY_QMM_NAX_BF16=0` | 1152 `QmmPrefillCoopmatM16BF16Xbf16FullN` (fp32-route staged-x m16 twin — sits inside the `coopmat_reachable` block, proving fp32 8x8x8 is advertised) |
| bf16 q4 g64, M=64 | `MLX_OMARCHY_NAX_V2=0` | `QmmPrefillCoopmat16NaxBF16` (V1) |
| f16 q4 g64 | default | 1555/1556 `QmmPrefillQ4Coopmat16NaxV2M128K32F16` |
| f32 out | default | `QmmTileF32` + `CastBF16F32` (no NAX arm for f32 — expected) |

The M64-vs-M128 crossover matches `qmm_prefill_q4_tile_m64_part`
(G17C, rows <= 128).

## Bit-exact parity matrix — every cell `mism=0`

Exact-math inputs (integer weights/activations, scale=1, bias=0) so
any accumulation-order difference would show. NAX arm vs the same
shape's control arm (`MLX_OMARCHY_QMM_NAX_*`=0), read back as bf16/f16
bits:

- dtypes: bf16, f16
- bits: 4, 8 | group_size: 32, 64, 128
- M: 9, 16, 64, 128, 256 | K: 1024, 4096
- V2 vs V1 (`MLX_OMARCHY_NAX_V2=0`) on fractional inputs:
  0/65536 mismatches

## Coverage note shipped with this PR

`overlay/tests/omarchy/test_capability_simulation.cpp`,
`bf16 q4 g64 prefill routes per the profile`: the expected-kernel model
had no `use_qmm_nax_bf16` arm — under m5-g17c the loose
`coopmat_reachable` branch passed any coopmat kernel and never pinned
the NAX pick. Added the mirror (arm clauses, V2 workgroup/budget
clauses, `require_backed` refusal mirror, and the M64/M128/RADV
expected-kernel ternary) so the profile asserts the actual kernel the
dispatch picks.

Kernel pin inventory: all 34 NAX prefill kernels have
`kernel_subgroup32_workgroup()` entries (compute.cpp ~1713+).

## Matched ABBA — NAX arm vs `MLX_OMARCHY_QMM_NAX_BF16=0` control

Palindromic A B B A A B B A legs, per-iteration `mx.eval` (per-iter
dispatch+sync, no enqueue pipelining), under `flock /tmp/m5-gpu.lock`.
Wheel `mlx_omarchy-0.33.0.dev202612210520+1e405cff4`. bf16 q4 g64
transposed, K=N=4096. Median ms/iter, ratio = nax/control (<1 = NAX
faster). The control arm here is the fp32-route staged coopmat pick
(`QmmPrefillCoopmatM16BF16Xbf16FullN`) — the strongest non-NAX arm on
this part, so "matched" is honest.

| M | control ms | NAX ms | ratio |
|---|---|---|---|
| 16 | 0.362 | 0.296 | 0.82 |
| 64 | 0.510 | 0.351 | 0.69 |
| 128 | 0.562 | 0.360 | 0.64 |
| 256 | 1.067 | 0.476 | 0.45 |

NAX wins every cell, decisively at prefill sizes (18% at M=16,
55% at M=256).

## coreglass profile (AGX_MESA_DEBUG=shaderdb → coreglass xray)

`AGX_MESA_DEBUG=shaderdb` on an M=256 K=N=4096 q4 g64 NAX run parsed
by `coreglass xray` (agx/xe-stats tool). Headline shader is the NAX V2
prefill build: **1981 instrs / 239 GPRs / 384 threads / zero
spills** — flagged "near the AGX occupancy edge". ALU instruction
share 80.5% of the measured ceiling; spill-free share 100%
("register pressure" headroom row is the only caveat the parser
raises — expected, the coopmat tile is deliberately register-fat).
`MLX_OMARCHY_GPU_PROFILE` ndjson is diagnostics-wheel-only
(-DMLX_OMARCHY_GPU_PROFILING=ON); the release wheel compiles it out.

## Pending

- Nothing blocking. gpu.ndjson capture is available via a --diagnostics
  wheel if a lane needs per-dispatch counters later.
