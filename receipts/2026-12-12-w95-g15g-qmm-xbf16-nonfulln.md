# Falsification: staged-x admission for non-FullN q4 prefill picks (G15G)

- **Hypothesis**: `xbf16_staged` covers only `full_n` bits-4 picks; the
  non-FullN q4g64/g32 GEMMs (GDN projection path) still pay a
  `CastBF16F32` widening plus f32 direct-load. Admitting them under
  `MLX_OMARCHY_QMM_XBF16=1` should remove ~930 MB of cast traffic per
  pf512 run.
- **Result**: falsified. The staged route is **slower** at matched
  ABBA even though every cast it removes really does disappear.

## Evidence

- Source: `51ee0bd3c5` + one-gate edit (non-FullN q4 g64/g32 at
  rows 16/32 admitted under env=1; staged `Xbf16` variants already
  exist in the kernel table).
- Box: MacLab M3 (`Apple M3 (G15G C0)`), 7.64 GiB Honeykrisp heap,
  kernel 7.3.0-11-1-ARCH, Borealis driver (system asahi_icd).
- Wheel base `0.32.4.dev202612112302+51ee0bd3c5`; probe libmlx.so
  swapped into the same venv (`w95-xbf16-nonfulln/libmlx.so` on the
  omx-wheel-transport dataset), restored after.
- Harness: `abba.py` 4-pair warm interleaved, `flock
  /tmp/m3air-gpu.lock`, `MLX_OMARCHY_DEFER_TOKENS=0`,
  `HF_HUB_OFFLINE=1`, model `SiddhJagani/Qwen3.8-2B-mlx-4Bit`,
  pf512/gen16.

| arm | pp tps (median, n=8) | gen tps | sha |
|---|---|---|---|
| default (widen + direct-load) | 300.2 | 20.01 | ce5f2e59381084df |
| XBF16=1 (non-FullN staged)    | 263.8 | 20.02 | ce5f2e59381084df |

- **−12.2% prefill, bit-exact** (identical digest on all 16 legs).
- Dispatch trace confirms the mechanism worked: `kernel=9`
  (CastBF16F32) fell from 165 dispatches (106 x 1,046,528 elems +
  23 x 3,139,584 elems + small) to 36 tiny norm-scalar casts
  (18 x 8176 + 18 x 16). The ~930 MB of widening traffic is gone —
  and the run is still 12% slower.

## Interpretation

Staging cost dominates the cast it removes on this geometry too —
the same mechanism already measured for the 64/128-row staged probes
(G13C m=501 busy 2089 ms staged vs 617 ms widened, noted in
`primitives.cpp` near `xbf16_staged`). The bf16->x_s staging stores
plus address math inside the 16/32-row non-FullN tiles cost more
than ~6-19 MB of host-side cast per GEMM on G15G. The shipped gate
(non-FullN excluded) is correct; no further probe needed on this
axis. The remaining casts are sub-ms wall — dispatch-count noise,
not a structural cut.

## Pointers

- Gate: `primitives.cpp` `xbf16_staged` (~line 16748 at 51ee0bd3c5).
- Restored: box `libmlx.so` back to wheel bytes; `.work` source edit
  reverted after build.
