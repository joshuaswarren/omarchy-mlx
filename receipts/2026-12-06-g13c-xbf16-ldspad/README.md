# Staged bf16-x coopmat QMM for 64/128-row LdsPad FullN tiles

Lane w99, 2026-12-06, jw16 (G13C / M1 Max class, 32 KiB LDS, asahi ICD).
Branch `w99/castfree-prefill-ldspad`, base 7a312eb08 (post-#1867 main).

## What

Six `X_BF16=1` twins of the 64/128-row LdsPad FullN q4g64 coopmat
family (`omarchy_shader` in CMakeLists, SPV case-map + enum entries,
staged pick via new `qmm_g4_pad_staged_kernel` in qmm_prefill_select.h).
The `#error` blocking `LDS_PAD + X_BF16` was conservative — LDS_PAD only
pads the w_s stride; the x_s staging is stride-independent. One staged
twin per (rows, SG4/M64, step_k) covers the whole FULL_M/SHIFT_M/
SUBGROUP_DRAIN variant matrix because x_s staging zero-fills OOB rows.

- `QmmPrefillCoopmatSG4BF16Xbf16FullNLdsPad{,K32,K64}` (rows=64, SG4)
- `QmmPrefillCoopmatM64BF16Xbf16FullNLdsPad{,K32}` (rows=64, non-SG4)
- `QmmPrefillCoopmatSG8BF16Xbf16FullNLdsPadK32` (rows=128; the K64 x_s
  alone would fill the 32 KiB budget, so SG8 ships K32 only)

## Functional result (verified)

- m~1400 prefill Qwen3.5-4B-4bit at `MLX_OMARCHY_QMM_XBF16=1`:
  **0 CastBF16F32** (was 188 QuantizedMatmul-fed widens on main);
  generation output clean.
- m=501 trace: widened arm = 221 CastBF16F32 + 195x kernel 841
  (X_F32 SG4-64 g4_pad); staged arm = 0 casts + 195x kernel 1153
  (`SG4BF16Xbf16FullNLdsPadK64`).
- m=1376 trace at =1: 195x kernel 1156 (`SG8BF16Xbf16FullNLdsPadK32`),
  0 casts.
- Doctest staged-vs-widened bit-compare: all Xbf16 labels memcmp-equal
  (staged x_s widen is exact, k chain bit-identical).

## Perf finding — why 64/128 stays env-gated

GPU-busy (MLX_OMARCHY_GPU_PROFILE, merged timestamps, 2 reps/arm):

| pick | widened (XBF16=0/unset) | staged (XBF16=1) |
|------|----------------------:|-----------------:|
| SG4-64 K64, m=501 | QMM 616.7 ms | QMM 2088.8 ms (+238%) |
| SG8-128 K32, m=1376 | QMM 1508 ms | QMM 2702 ms (+79%) |

Mechanism: the 64-row staged tile carries x_s 64x64 f32 = 16 KiB +
w_s ~9.25 KiB = ~25.5 KiB of the 32 KiB LDS -> 1 WG/core, where the
X_F32 tile (9.25 KiB) runs 3 WG/core. The staging cost + occupancy
loss dwarfs the removed cast. The 16/32-row twins keep winning
(x_s <= 8 KiB preserves occupancy) and stay default-on.

Gate shape shipped: rows 16/32 default-on (unchanged), rows 64/128
admitted only at explicit `MLX_OMARCHY_QMM_XBF16=1`, `=0` widens all.
The twins are the groundwork for the staged route on parts with
>=64 KiB LDS (RADV) or if x_s footprint shrinks (fp16 x_s, split
staging, SUBGROUP_DRAIN for X_BF16 - note SUBGROUP_DRAIN is currently
`!defined(X_BF16)`-gated at qmm_coopmat.comp:248).

## Doctest

- 118 cases / 93.57M assertions: 115 pass, 3 fail.
- The 3 failures are PRE-EXISTING on pristine main (verified by a
  pristine-main static build at the same head, filtered re-run):
  floors[] 24 vs kDirectMatmulRows 29 (matmul_direct_select.h, likely
  #1797 b5690533d added rows without floors entries);
  gather_qmm_tile_fp dispatches 1172 vs pinned 909; small-M f32
  splitk dispatches 1097 vs pinned 995. All in dispatch/table paths
  disjoint from this diff; reported to Main for the owning lanes.
- New pins: pure-function map pins for qmm_g4_pad_staged_kernel
  (sg4/sg8 x K16/K32/K64); conditional dispatch pins for rows64
  (=1 staged, =0 widened control) and rows128 (=0 SG8-K64 widened,
  =1 SG8-K32 probe); staged-vs-widened bit-compare extended to every
  Xbf16 label.

## Provenance

Build: static doctest build + setuptools shared build of .work/mlx at
this branch's content; measured libmlx.so sha recorded below.

## Evidence files (jw16)

- /tmp/prof-{0,1}-*.ndjson — GPU-busy profiles per arm (m=1376, SG8 arm)
- /tmp/r5-{0,1}.log.ndjson — m=501 rows-64 arm profiles (explicit env)
- /tmp/r{4,6,7}-*.log — TRACE_DISPATCH captures per arm/m
- /tmp/dt-run3.log — full doctest run at this branch

Measured binaries (sha256):
- libmlx.so (shared build used for trace/profile runs): d7ea33b9e8fc0d1a1a80bda6a05719027035b697afa93981fc7305e7818f5b5e
- omarchy_matmul_family_tests (static doctest build): 9e0fcf88c5932db44b9b89f82de2b2b821b04a17d9eb2c8c9eb09b6f3f4e9c59
Source-install tree (no wheel RECORD); binaries' content is this branch
7d77342f1 over .work/mlx at the same base.
