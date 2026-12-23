# G16G (base M4, J604) RSI-1 round 3 — 10-cell env sweep, all bit-exact, no new admissions

2026-12-12, omp-lab-local:w95 (devin/swe-2). RSI-1 round-3 dispatch
(Main 02:00 CST): structural sweep on the parts of the lever space that
fit this board's 7.42 GiB heap — Qwen3.8-2B-4bit, dense/GDN/QMM levers.
Runs on wheel `0.32.4.dev202612120152+f7c556d` (Dec-12) + mlx-lm
0.31.4.dev132+g94cdcae13, `/root/calib/abba.py` 4-pair warm interleaved
ABBA, pf512/gen64, `MLX_OMARCHY_DEFER_TOKENS=0` baseline, greedy
prompt-id hist.

## Results — every arm sha `1e385cade3627c34` (bit-identical)

| cell | env-b (vs default) | pp med (A→B) | gen med (A→B) | verdict |
|---|---|---|---|---|
| vtail | ARGREDUCE_CHUNKED=1 + LSE_CHUNKED=1 | 681.4→680.9 | 91.48→91.46 | flat; vocab-tail chunked route neutral on G16G (2B vocab row) |
| rnvec | RESNORM_VEC=1 | 683.1→683.2 | 92.09→92.11 | flat; D=2048 resnorm vec route neutral |
| q4up0 | Q4_UPFRONT=0 | 681.8→681.7 | 91.66→91.70 | flat; admission holds, no inversion |
| gdnf0 | GDN_COALESCED=0 + GDN_SG32_FAST=0 | 681.7→681.7 | **91.54→88.84** | **admission re-confirmed: −3.0% decode when off** |
| pfwide | GDN_PF_WIDE=1 | 681.4→682.0 | 91.66→91.67 | flat |
| pfgqa | GDN_PF_GQA=1 | 681.4→681.9* | 91.51→91.55* | flat; high variance (one 561/70.4 outlier leg each arm) |
| naxbf | QMM_NAX_BF16=1 | 682.1→681.5 | 91.52→91.54 | flat |
| kvco | SDPA_KV_COHERENT=1 | 680.7→681.6 | 91.45→91.48 | flat |
| swig32 | SWIGLU_R2S32=1 | 681.5→681.3 | 91.48→91.50 | flat |
| wavesch | WAVE_SCHED=1 | 681.4→681.5 | 91.53→91.47 | flat |

`vtail` and `gdnf0` first-run cells in the suite died silently (abba.py
traceback swallowed by the suite grep; likely a cold-start leg crash);
both were rerun standalone with full stderr and completed cleanly —
numbers above are the reruns.

## Conclusion

No lever in this round clears the admission bar; the two highest-value
checks were negative in the useful direction: the GDN_COALESCED +
GDN_SG32_FAST pair is re-verified worth ~3% decode on this part, and the
post-#2224 default set shows no further GREEDY_WORD-class inversion.
G16G's open-lever surface on the 2B workload is now exhausted at pf512 —
remaining uncalibrated axes need a bigger board (Inkling/MoE) or a
different shape (batch>1, ctx>2048).

Author-Model: devin/swe-2
