# GDN prefill recur8 staged (TBLK=16 shared K/Q/V) — ABBA receipt

Port of aurora-silicon/aurora-lily#94's cooperative token-block staging
onto the recur8 lanes_8 prefill scan: the sixteen (hv, dv) state rows a
128-thread workgroup carries all read the same (head, t) K/Q/V rows, so
recur8 fetches each 512-byte row sixteen times as scalar u16 loads. The
staged kernel fills a 16-token shared block once per block — K/Q/V as
coalesced u32 pairs, g/beta one scalar each — then runs the identical
recurrence out of shared memory.

- Source commit: `ba8cb018a` (`w86/gdn-prefill-staged`)
- Kernel: `GatedDeltaPrefillRecur8StagedBF16`, grid `(Hv, Dv/16)`,
  128-thread workgroup = 4 subgroups = 16 state rows, 12,384 B shared
- Route gate: `gdn_recur8` AND NOT r2 AND `Dv == 128` AND even
  lhs/rhs/aux element offsets; `MLX_OMARCHY_GDN_RECUR8_STAGED=0`
  restores recur8
- Chip: Apple M1 Max (16-inch), Omarchy Linux, kernel
  7.3.0-2-20261110.1-lab-ARCH, Honeykrisp/Borealis Vulkan (asahi ICD),
  subgroup size 32
- Bit-identical to `GatedDeltaPrefillRecur8BF16` by construction:
  staging changes where the bytes are read, never the values, the fma
  order, or the 3-step XOR reduction trees

## Tests

`omarchy_gdn_maskless_correctness_tests` on-device (`receipt-tests.log`,
guard ticket 2026-12-06T02:30Z, kernel 7.3.0-2-20261110.1-lab-ARCH,
asahi ICD — the packaged Honeykrisp ICD reports no supported device on
this boot and the run used the system asahi ICD): new cases
"GDN recur8 staged route matches fp64 reference" (T sweep
128/129/143/144/352/512/519 x rep 1-3 incl. block-boundary tails,
nonzero h0) and "GDN recur8 staged is bit-identical to recur8"
(in-process STAGED=0/1 toggle, exact y/state compare, T
128/129/144/512/519 x rep 1-2). RESULTS: **11/11 test cases, 1864/1864
assertions, 0 failed** — the whole suite including both new staged
cases.

## ABBA (matched, interleaved, one process per leg)

`abba.sh` in this directory (receipt log `receipt-abba2.log`; the
first quiet-window attempt `receipt-abba.log` settle-timed-out beside
a concurrent card-family job and produced no numbers); 5 BABA pairs
per T on a single gpu-turn window with `quiet-host` exclusivity. Arm
A = staged (`MLX_OMARCHY_GDN_RECUR8_STAGED=1`), arm B = recur8 (`=0`);
both carry `RECUR32=1` + `RECUR8=1` + `RECUR8_R2=0`. Operand contract:
B=1, scalar f32 g `[1,T,Hv]`, bf16 q/k/v/beta, f32 h0 `[1,Hv,128,128]`,
Hv=16, maskless.

| T | staged med ms/call | recur8 med ms/call | speedup |
|---|---|---|---|
| 128 | 0.6714 | 0.7927 | 1.181x |
| 512 | 1.0400 | 1.5034 | 1.445x |
| 2048 | 3.4014 | 4.9492 | 1.455x |
| 4096 | 6.7846 | 9.7494 | 1.437x |

10 samples per arm per T (5 BABA pairs x 2 legs each); zero arm overlap
at every T — staged tightest at T=2048 (3.393-3.432) vs recur8
(4.930-4.957). Guard job 20261206T025048Z under `quiet-host`;
`SETTLE runnable=0.4788`, `FOREIGN-GPU-USED count=0`, zero GPU timeouts
(boot f01f6a61). Raw legs in `receipt-abba2.log`.

Dispatch proof (trace preamble in the same log, kernel IDs resolved
against `kernel_names.h`): arm A dispatches `kernel=1145` =
`GatedDeltaPrefillRecur8StagedBF16`, arm B `kernel=1097` =
`GatedDeltaPrefillRecur8BF16`, identical grid `(Hv=16, Dv/16=8)`.

## Provenance

`scripts/mlx_provenance.py` verbatim output heads `provenance.json`
(`verified=no-mlx`: the bench box runs the C++ harness only, no Python
wheel). Binary identity (full detail in `provenance.json`): harness
commit `ba8cb018a`, clean detached worktree; `bench_recur8_staged`
sha256 `1e6867214efa…54151cced2541b`,
`omarchy_gdn_maskless_correctness_tests` sha256
`c2a8f0497207…3e9dc74bb53764d071ca6b71fd8035`, `libmlx.a` sha256
`8c9e608386c3…06823ab6d` — statically linked, no libmlx.so; ldd shows
system deps only (openblas/stdc++/gfortran/gomp). Dispatch trace:
`MLX_OMARCHY_TRACE_DISPATCH=1` arm A/B pairs captured in
`receipt-abba2.log` preamble — arm A submits kernel 1145
(`GatedDeltaPrefillRecur8StagedBF16`), arm B kernel 1097
(`GatedDeltaPrefillRecur8BF16`).
