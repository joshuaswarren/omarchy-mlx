# gather_qmm m > 1: subgroup route for batched / draft-verify gathers

Change: `dispatch_gather_qmm` admits `m > 1` to the `use_sub` affine subgroup
route (env `MLX_OMARCHY_GATHER_QMM_MROWS=0` restores the scalar kernel). No
shader change: `shaders/gather_qmm_sub.comp` already derives
`batch = index / (m * n)`, `row`, `column` from the flat output index and
reads `x_base = lhs * (m * k) + row * k`, so every Sub/SubDirect variant is
m-general. The word-per-lane tier (`gather_qmm_word.comp`,
`gather_qmm_q4_w2.comp`) keeps `m == 1` math — one output row per gather
index — so its selection is re-pinned to `m == 1` and `m > 1` falls through
to the m-general `GatherQmmSubDirect{R8,R4,}*` / staged `GatherQmmSub*` tiers.

## Setup

- Wheel: `mlx_omarchy-0.32.4.dev202612142358+diag.ad3744c`, built from
  `ad3744ca` + this diff (`w82/gather-qmm-m-rows`), diagnostics build, on the
  m2 host (kernel `7.3.0-6-1-egpu-ARCH`). Installed into `~/.venvs/w82-prof`,
  provenance `verified=match`.
- Devices: Apple M2 Max (G14C B1, Mesa 26.3.0-devel Borealis) via
  `asahi_icd.aarch64.json`; AMD Radeon RX 9070 (RADV GFX1201) via
  `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json`.
- Arms: one wheel. A = default (m > 1 on the sub route). B =
  `MLX_OMARCHY_GATHER_QMM_MROWS=0` (scalar `GatherQmmBF16`).

## Dispatch (MLX_OMARCHY_TRACE_DISPATCH, G14C)

- m=4, default: `kernel=619` = `GatherQmmSubDirectR8BF16`, count 65536 (G·M·N).
- m=4, `MROWS=0`: `kernel=220` = `GatherQmmBF16` (scalar).
- m=4, `DIRECT=0`: `kernel=226` = `GatherQmmSubBF16` (staged).
- N=2060 and N=2050 (n % 8 != 0): `kernel=588` = `GatherQmmSubDirectBF16`.
- m == 1 dispatch unchanged (word/Q4W2 tiers still win where they won).

## Correctness

- `overlay/tests/omarchy/test_gather_qmm_parity.py` — all 10 cases pass,
  including the m > 1 cases which now exercise the sub route:
  `affine bmm m4` bad 0/18432, `affine bmm 2d-lhs` bad 0/18432,
  `affine 2dx m8` bad 0/73728; mxfp4 (fp path, still scalar for m > 1)
  unchanged.
- N=2060, N=2050 vs CPU stream: bad 0/65920 (max 2.4e-4), 0/65600 (max 3.1e-5).
- Sub route vs scalar route outputs, same inputs (subprocess arms, seed-pinned):
  - G14C: gateup worst 17/65536 elems differ, max 9.8e-4; down worst
    61/262144, max 3.9e-3. RADV: 16/65536 (9.8e-4) and 65/262144 (3.9e-3).
  - `DIRECT=0` staged: 17/65536, max 9.8e-4.
  - This is fp32 accumulation-order (per-lane partials + subgroupAdd vs the
    scalar serial K loop), the same divergence class the m == 1 subgroup
    route admitted under — it is **not** bit-identical to the scalar path.
    A legs are bit-identical across ABBA pairs on both devices.

## ABBA (same wheel, env-forced arms, 4 interleaved pairs, fresh process per leg, median of 9)

G14C (M2 Max):

| shape (E, N, K, G, M) | scalar (ms) | sub (ms) | speedup | paired wins |
|---|---|---|---|---|
| gateup (64, 2048, 2048, 8, 4) | 14.31 | 1.18 | 12.1x | 4/4 |
| down (256, 512, 2048, 64, 8) | 48.85 | 3.83 | 12.8x | 4/4 |

RADV GFX1201 (RX 9070):

| shape | scalar (ms) | sub (ms) | speedup | paired wins |
|---|---|---|---|---|
| gateup | 7.72 | 0.52 | 14.9x | 4/4 |
| down | 20.12 | 1.56 | 12.9x | 4/4 |

Raw per-pair medians (ms, scalar / sub):

```
gateup G14C  B=[14.330, 14.310, 14.310, 14.312]  A=[1.177, 1.189, 1.181, 1.186]
down   G14C  B=[48.839, 48.858, 48.839, 48.854]  A=[3.830, 3.832, 3.823, 3.842]
gateup RADV  B=[7.825, 7.720, 7.522, 7.768]     A=[0.520, 0.517, 0.514, 0.514]
down   RADV  B=[20.241, 20.051, 20.199, 20.065]  A=[1.557, 1.569, 1.578, 1.560]
```

## Notes

- `m == 1` dispatch selection is untouched (the only change to existing-shape
  routing is the added `m_rows_ok` term, which is true at m == 1).
- mxfp4/nvfp4 (`fp_mode`) m > 1 keeps the previous routes; `use_sub_fp` has
  its own m == 1 gate and is out of scope here.
- The scalar kernel stays reachable: `MROWS=0`, `GATHER_QMM_SUB=0`, or any
  layout outside the proven class (non-transposed, g != 64 for bits 4, f32).
- Harness: `scratch/w82-gqmm-mrows-abba.py` on the m2 host.
