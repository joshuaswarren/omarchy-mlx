# G13C plain-W2 pipelined loads (QMM_W2_PIPE port): swiglu R2S19 + resnorm D2560 R2S10

Lane w7W, 2026-12-13. Ports w8Y's merged `QMM_W2_PIPE` double-buffered
load loop (#2291, `QmmVecQ4ResNormVec4BF16R2S32W2FastD4096P2`, +2.45%
wall on RADV GFX1201) onto the **plain-W2 (non-upfront)** serial fast-tile
loop that G13C's two hottest decode kernels run:

- `QmmVecQ4SwigluBF16R2S19W2Fast` -> `QmmVecQ4SwigluBF16R2S19W2FastP2` (608 threads)
- `QmmVecQ4ResNormBF16R2S10W2VecFast` -> `QmmVecQ4ResNormBF16R2S10W2VecFastP2` (320 threads)

## Why these two

On the jw16 G13C decode profile (Qwen3-4B-4bit ctx2048), after the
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
`sp[r]`/`sb_delta`/`xp` addressing the P2 body uses) — **0-ULP by
construction**; only load issue timing moves. Same guard as the serial
fast tile: `matrix_k % 64 == 0 && n % 8 == 0 && (w_base & 1) == 0`, else
`Q4_ROWS_W2_FALLBACK`.

## Wiring

- Default ON for G13C pending measurement; `MLX_OMARCHY_SWIGLU_R2S19_P2`
  and `MLX_OMARCHY_RESNORM_D2560_P2` are tri-state (=0 serial, =1 opt-in
  elsewhere). The swiglu override is a post-pick hook so it covers every
  arm that lands on `R2S19W2Fast` (including #2299's R2S19-over-R1 arm).
- capsim case `BEY-05 G13C w2 pipelined tile picks`; both kernels added
  to the fused_parity unverified list (cap 150->152).

## Measurement

PENDING: jw16 G13C (Apple M1 Max, Borealis, asahi_icd.aarch64.json)
matched disjoint ABBA, Qwen3-4B-4bit ctx2048 greedy decode — env-unset
(P2 default) vs `MLX_OMARCHY_SWIGLU_R2S19_P2=0 MLX_OMARCHY_RESNORM_D2560_P2=0`
(serial). Exact-head wheel + toksha to be appended; if either twin loses
or moves tokens its default flips off and only the winner stays.
