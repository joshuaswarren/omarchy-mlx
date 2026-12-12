# G17S (Apple M5 Pro): GDN_DVSPLIT verify + Q4_UPFRONT transfer — both flat, bit-exact

> Correction (2026-12-12, post-merge): the board is G17S (Apple M5 Pro,
> T6050), not G17C (Apple M5 Max) — part label fixed throughout; the
> DVSPLIT run therefore measured the un-admitted G17S sibling, and the
> G17C ahead-of-ABBA admission itself is still unverified.

2026-12-12, w7W lane. Board: `m5pro14`, Apple M5 Pro (G17S), kernel
7.3.0-17.v272-28-ARCH, Borealis. Model: `SiddhJagani/Qwen3.8-2B-mlx-4Bit`
(snapshot 0867d98b). Wheel `mlx_omarchy-0.32.4.dev202612120111+diag.f7c556d`,
provenance `verified=match` on every leg. Harness:
`scripts/defer_commit_abba.py --arm-env <KNOB> --a 0 --b 1 --tokens 64
--cycles 5` (20 legs, A/B/B/A interleave so machine drift lands on both
arms symmetrically). Both runs fully serialized inside
`flock -x /tmp/m5pro14-gpu.lock` (box shared with w7X Strata lane).

## 1. MLX_OMARCHY_GDN_DVSPLIT — G17S sibling datapoint

`gdn_conv_dvsplit_default` (device.h) admits G13C/G13G and G17C "ahead
of its ABBA for the w7C verification pass". G17S is **not** admitted.
G16C is excluded as measured-regressive; this session additionally
measured **G16G regressive + ids-divergent** (0.984x; `732f442e6f12c222`
vs `dae973e7e6b0e166`), so the G17S measurement checks whether the
un-admitted sibling shows the same divergence. Serialized 5c ABBA,
`--a 0 --b 1`:

| arm | median decode tok/s | rates (10 legs) |
|-----|--------------------:|-----------------|
| A (DVSPLIT=0) | 172.24 | 171.60–172.86 |
| B (DVSPLIT=1) | 172.31 | 171.70–172.86 |

**speedup 1.000x; ids `732f442e6f12c222` identical on all 20 legs.**
Verdict: neutral — the split is bit-exact on G17S but earns nothing on
this model; the kernels only pay where a 1024-thread per-head workgroup
idles half the part, which the M5 Pro's wider grid already fills at
Hv=16. Exclusion stands; G16G's divergence did not reproduce here.

## 2. MLX_OMARCHY_Q4_UPFRONT — transfer check from the G15G win

w9D measured `MLX_OMARCHY_Q4_UPFRONT=1` at +20.7% decode / +34.8% prefill
(digest-identical) on G15G, which was missing from
`qmm_multi_upfront_default` (admits G14C, G13G, G16G only); the claim was
later retracted by w9D (harness sign inversion + m3air power artifact,
actual G15G neutral). G17S is un-admitted. Serialized 5c ABBA,
`--a 0 --b 1`:

| arm | median decode tok/s | rates (10 legs) |
|-----|--------------------:|-----------------|
| A (Q4_UPFRONT=0) | 172.40 | 171.34–172.69 |
| B (Q4_UPFRONT=1) | 172.61 | 171.52–172.89 |

**speedup 1.001x; ids `732f442e6f12c222` identical on all 20 legs.**
Verdict: flat — the upfront-dequant win does not transfer to G17S;
the part already amortizes the extra dequant work across its wider
dispatch, same shape as G16G's flat. **Falsified for G17S** — do not
extend `qmm_multi_upfront_default` to it.

Cross-family conv-delta context from the same session (same wheel era):
G13G 2-vs-1 = 1.000x, G15G 2-vs-1 = 1.003x, G16G 2-vs-1 = mode2 earns
+3.4% over mode1 — the mode-2 default stands everywhere measured.
