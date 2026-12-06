# GDN prefill recur16 regscan (16 K-lanes x 2 V-cols) — ABBA receipt

Port of aurora-silicon/aurora-lily#94's second regscan shape onto the
merged staged-KQV base (#1841). Where recur8/staged gives each subgroup
lane one 8-element K-row x 1 V-column of state, recur16 gives each lane
8 K-elements x 2 V-columns — four contiguous vec4 state reads per lane
under omarchy's `[hv][dv][dk]` (transposed from aurora's `[h][k][v]`,
same register footprint as recur8's 16x1) — and flushes each 16-token
block of y through shared memory as packed uvec2 stores instead of
per-lane scalar writes.

- Source commit: `2d3c3ec35` (`w86/gdn-recur16`)
- Kernel: `GatedDeltaPrefillRecur16BF16`, grid `(Hv, Dv/16)`,
  128-thread workgroup = 4 subgroups x 32 lanes; TBLK=16 cooperative
  staging of K/Q/V/g/beta shared with the staged kernel's layout;
  2 barriers per block
- Route gate: `gdn_recur8` AND staged-eligible AND
  `output_offset % 4 == 0`; opt-in via `MLX_OMARCHY_GDN_RECUR16=1`
  (default OFF since `cbf4f5086` — see the ABBA result below)
- Chip: Apple M1 Max (16-inch), Omarchy Linux, Honeykrisp/Borealis
  Vulkan (asahi ICD), subgroup size 32
- NOT bit-identical to staged: the 16-lane K partition changes the
  reduction order on the pre-decay state read; y/state match within
  fp64-derived tolerances (y 0.02, state 2e-4)

## Tests

`omarchy_gdn_maskless_correctness_tests` on-device (`receipt-tests3.log`,
first attempt): new cases "GDN recur16 route matches fp64
reference" (T sweep 128/129/143/144/352/512/519 incl. block-boundary
tails, nonzero h0) and "GDN recur16 matches staged + kernel selection"
(RECUR16=0-vs-1 in-process toggle, `last_dispatched_kernel` asserts
Recur16 vs Recur8Staged, `check_close` y 0.02 / state 2e-4).

First attempt result: 12/13 cases passed. The staged bit-identical case
failed on `CHECK(1146 == 1145)` — recur16 is default-on and outranks
staged, so the STAGED=1 arm dispatched `GatedDeltaPrefillRecur16BF16`
and the bit-equality asserts compared recur16's different rounding
order. Test-authoring bug, not a kernel bug; fixed in `65c41357f` by
pinning `MLX_OMARCHY_GDN_RECUR16=0` in both staged cases (the same fix
class as the R2 pin). Rerun receipt: `receipt-tests4.log` at `65c41357f`:
**13/13 cases, 2136 assertions, all passed** — G13C, zero GPU timeouts,
zero foreign-GPU processes during the run (`FOREIGN-GPU-USED count=0`).

## ABBA (matched, interleaved, one process per leg)

`abba.sh` in this directory (receipt log `receipt-abba16c.log`); 5 BABA
pairs per T under `quiet-host` exclusivity. First attempt
(`receipt-abba16.log`) settle-timed-out at preflight (`runnable=2.28`,
a foreign `llama-server` job on the host); second attempt
(`receipt-abba16b.log`) also settle-timed-out (`runnable=0.72`, other
lanes' queued jobs on the shared host). Third attempt landed clean:
`runnable=0.47` settle, zero GPU timeouts, `FOREIGN-GPU-USED count=0`.
Arm A = recur16
(`MLX_OMARCHY_GDN_RECUR16=1`), arm B = staged (`=0`); both carry
`RECUR32=1` + `RECUR8=1` + `RECUR8_R2=0` + `RECUR8_STAGED=1`. Operand
contract identical to the staged receipt: B=1, scalar f32 g `[1,T,Hv]`,
bf16 q/k/v/beta, f32 h0 `[1,Hv,128,128]`, Hv=16, maskless.

| T | recur16 med ms/call | staged med ms/call | recur16 vs staged |
|---|---|---|---|
| 128 | 0.7532 | 0.6507 | 1.158x slower |
| 512 | 1.3703 | 1.0566 | 1.297x slower |
| 2048 | 4.4145 | 3.4714 | 1.272x slower |
| 4096 | 8.6363 | 6.8581 | 1.259x slower |

**Result: recur16 is a uniform regression.** Every pair in every T band
favours staged; the gap grows with T (per-element cost, not fixed
overhead). The 16-lane K x 2-V-col partition and shared-staged uvec2
flush cost more on this silicon than they save over staged's layout.
The kernel stays in the tree for regscan coverage but the dispatch
default was flipped to opt-in (`cbf4f5086`) so the production route is
unchanged; `RECUR16=1` still selects it for experiments.

Dispatch proof: `MLX_OMARCHY_TRACE_DISPATCH=1` preamble in the same log —
arm A submits `GatedDeltaPrefillRecur16BF16`, arm B
`GatedDeltaPrefillRecur8StagedBF16`, identical grid `(Hv=16, Dv/16=8)`.

## Provenance

`scripts/mlx_provenance.py` verbatim output heads `provenance.json`
(`verified=no-mlx`: the bench box runs the C++ harness only, no Python
wheel). Binary identity (full detail in `provenance.json`): harness
commit `65c41357f` (measured runs), clean detached worktree;
`bench_recur8_staged`
sha256 `e122f9f8397d…010a0a4496d1828797b891f`,
`omarchy_gdn_maskless_correctness_tests` sha256
`6fa0683d82cc…a38899322225361` (rebuilt at `65c41357f` for the
RECUR16-pin fix; `a9f191e7…` at `2d3c3ec35` for the first attempt),
`libmlx.a` sha256
`21bfad06ea29…b744e1e87` — statically linked, no libmlx.so; ldd shows
system deps only (openblas/stdc++/gfortran/gomp). Branch head then
moved to `cbf4f5086` for the default-off flip; rebuilt binaries at that
head are listed under `post_abba_head_cbf4f5086` in `provenance.json`
(gate-only delta — kernel, shaders and tests unchanged).
