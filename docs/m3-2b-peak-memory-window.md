# M3 2B peak memory: the v0.7.53 to v0.7.54 window, narrowed

The M3 card's second half wants 2B peak memory back at 1.49 GB (today 1.69 GB
on an M3 Pro row). The regression window is v0.7.53 to v0.7.54. Read each
window commit's gate before bisecting on an M3; most candidates are gated off
there and cannot be the cause.

## Commit-by-commit read (2026-12-07, wAK)

| commit | subject | fires on M3 2B decode? |
| --- | --- | --- |
| `c95bfb909` | admit hardware Vulkan GPUs by default; OPENBLAS_NUM_THREADS=1 | device-class change; check `omarchy::` GPU admission on T8122 |
| `3603d8b07` | G13C 9B decode defaults | no: G13C gate, 9B model |
| `1bdb88969` | rope_trig_gate freqs host-read hardening | unlikely: fixes a crash path |
| `b9e07e085` | qualified-mesa-commit bump | no: packaging |
| `ee5888ee7`, `e81f2f319`, `eda97295e`, `119c78c37`, `46f251c86`, `8f30d2692`, `a6a8333d1` | serve/install hardening | no: serve side |
| `101f412e7` | ResNormVec4 R2S16W2 spec + Multi R2S8W2UpfrontFast3M | opt-in only (`MLX_OMARCHY_MULTI_3M=1`); R2S16W2 rides the G14C_FAST_ONLY list, which is off on M3 |
| `fa714e50a`, `0d7c0297b`, `820766980`, `03f150c55`, `961b8e390`, `3cbad1878`, `17773ab3f` | torch-mlx-vulkan aten lowerings | no: torch path |
| `1a9c1a1e2` | device-local weights default | only when the device cannot map device-local memory; integrated M3 maps it, so the mapped path stays |
| `5d5427bc8` | bonsai2 pack admission refusal | no: bonsai |
| `d8064ee10`, `f9c0908af` | install.sh hardening | no |
| `be678adad` | G13C FIFO-upfront QKV Multi | no: strictly G13C-gated |
| `aeb462a31` | G13C ResNormVec/Pack32 | no: strictly G13C-gated |
| `b4765af46` | G13G Wave 4/5 decode defaults | no: G13G gate |

Remaining suspects, in order:

1. `c95bfb909` — the only window commit that changes GPU admission defaults.
   If the M3's integrated GPU is admitted into the hardware-Vulkan class, a
   different allocation path could raise peak RSS.
2. Anything on main after v0.7.54 that the M3 row's wheel carries but this
   window's tags do not name.

## Measuring

`scripts/peak_rss_probe.py` wraps one decode command and writes
`peak_rss_kib` from `getrusage(RUSAGE_CHILDREN)`, so one line per wheel goes
into the receipt. Run the same prompt and step count on both wheels
(v0.7.53 and v0.7.54) on the M3 and diff the two JSON files; the commit-side
bisect then only needs to separate the two survivors above.
