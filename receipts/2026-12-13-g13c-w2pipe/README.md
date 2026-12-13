# G13C plain-W2 pipelined loads (QMM_W2_PIPE port): swiglu R2S19 + resnorm D2560 R2S10

Lane w7W, 2026-12-13. Ports w8Y's merged `QMM_W2_PIPE` double-buffered
load loop (#2291, `QmmVecQ4ResNormVec4BF16R2S32W2FastD4096P2`, +2.45%
wall on RADV GFX1201) onto the **plain-W2 (non-upfront)** serial fast-tile
loop that G13C's two hottest decode kernels run:

- `QmmVecQ4SwigluBF16R2S19W2Fast` -> `QmmVecQ4SwigluBF16R2S19W2FastP2` (608 threads)
- `QmmVecQ4ResNormBF16R2S10W2VecFast` -> `QmmVecQ4ResNormBF16R2S10W2VecFastP2` (320 threads)

## Why these two

On the 16-inch M1 Max G13C decode profile (Qwen3-4B-4bit ctx2048), after the
swiglu R2S19 pick (#2299) the top Q4 GEMV tiles are the R2S19 swiglu and
the D2560 R2S10 resnorm — both on the plain-W2 `#else` loop, which
serializes load->wait->math per iteration with zero cross-iteration
pipelining. The upfront kernels got P2 in #2291; the plain path has the
same binding constraint (loads-in-flight per lane) and, if anything,
more headroom since it never issued its x loads early.

## Mechanism

New `#elif defined(QMM_W2_PIPE) && defined(QMM_FAST_ONLY)` arm in
qmm_vec.comp placed on the plain-W2 chain (before the UPFIFO arm):
iteration 0's weight/scale/bias/x loads are primed, then iteration
wi_+1's loads issue BEFORE wi_'s fma block so two iterations of DRAM
requests stay in flight. The `dot[]`/`acc[]` fma sequence, `input_sum`
order, and per-iteration quad order are identical to the serial
`Q4_ROWS_LOWREG_BODY` (both MIDSB and non-MIDSB variants share the same
`sp[r]`/`sb_delta`/`xp` addressing the P2 body uses) — **identical accumulation
order**; only load issue timing moves. Same guard as the serial
fast tile: `matrix_k % 64 == 0 && n % 8 == 0 && (w_base & 1) == 0`, else
`Q4_ROWS_W2_FALLBACK`.

## Wiring

- **Env-opt-in only** (no device default) — the 16-inch M1 Max ABBA falsified the
  G13C default (see Measurement). `MLX_OMARCHY_SWIGLU_R2S19_P2` and
  `MLX_OMARCHY_RESNORM_D2560_P2` are tri-state (=1 opt-in, =0/unset serial).
  The swiglu override is a post-pick hook so it covers every arm that
  lands on `R2S19W2Fast` (including #2299's R2S19-over-R1 arm).
- capsim case `BEY-05 G13C w2 pipelined tile picks`; both kernels added
  to the fused_parity unverified list (cap 150->152).

## Measurement — FALSIFIED on G13C

Exact-head wheel `mlx_omarchy-0.32.4.dev202612130918+0dba39d` on the 16-inch M1 Max G13C
(Apple M1 Max, Borealis, asahi_icd.aarch64.json), Qwen3-4B-4bit,
prompt 2048 / 48 greedy decode tokens, interleaved pairs. Both arms force
`MLX_OMARCHY_SWIGLU_R2S19=1` so the swiglu pair reaches the R2S19 tile on
this head (#2299's default arm not yet merged); P2 toggles pipelining.

| pair | P2 ms/tok | serial ms/tok | delta |
|------|-----------|---------------|-------|
| 1 | 12.27 | 11.38 | -7.3% |
| 2 | 12.27 | 11.37 | -7.3% |
| 3 | 12.24 | 11.42 | -6.7% |
| 4 | 12.27 | 11.39 | -7.2% |

toksha `e7aae93ef83f9356` identical on every leg — token-exact greedy IDs; the fused-parity differential cases exercise the serial-vs-P2 kernels array-level.

Per-kernel attribution (single-lever splits, same harness):
- resnorm P2 alone (`SWIGLU_R2S19_P2=0`): 12.24 — **-7.5%**, the whole
  combined loss; `R2S10W2VecFastP2` verified dispatching x3986.
- swiglu P2 alone: 3-pair interleaved, `SWIGLU_R1=0` to reach the R2S19
  tile on this head (R1 preempts pre-#2299), resnorm forced serial —
  P2 10.99 vs serial 10.99 ms/tok median, **neutral**; `R2S19W2FastP2`
  verified dispatching x1131, toksha identical.
  (An earlier split attempted `SWIGLU_R2S19=1` but on this head the R1
  arm preempts, so that leg ran serial R1S8 on both sides — corrected by
  the R1=0 isolation above.)

The 320-thread midSB resnorm tile cannot afford the doubled load buffers:
register pressure/occupancy cost exceeds the latency hidden on AGX — the
same reason w8Y dropped his swiglu P2 from #2291 on RADV. The pipelined
arm lands env-opt-in only (no device default) so other parts keep the
lever; the G13C serial tiles stay the shipped route.
