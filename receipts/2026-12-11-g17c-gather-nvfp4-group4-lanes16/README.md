# G17C NVFP4 Group4 gather site: lanes-16 default on Apple M5 Max

Date: 2026-12-11. Machine: M5 Max (G17C B1), Borealis Mesa driver, Omarchy Linux.
Model: `mlx-community/Inkling-2-Mini-4bit` (snapshot
`9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62`). mlx-lm 0.32.0 with the
repository's patch series, `MLX_DISABLE_COMPILE=1`, greedy decode
(temp 0), `flock /tmp/m5-gpu.lock`.

## Question

Follow-up to #2125: does lanes-16 beat W2Group4 at the Group4 gather site
on G17C? The site fires when a gather call presents
`16 <= index_count <= 128` (`use_fp4_group4`; `index_count = lhs_d.size()`
= index rows per call). On Inkling those shapes occur **only during MTP
draft-verify** (verify batches put tokens x top-k rows in range);
single-token decode (~1 row) and >128-token prefill slices stay outside
the window.

## Where the site actually fires (kernel census, diag wheel `+diag.411fdc3`)

`MLX_OMARCHY_GPU_PROFILE` + `MLX_OMARCHY_GATHER_NVFP4_GROUP4_LANES=16`,
`bench_decode.py --mtp` (MTP draft attached, `mtp_from_draft` reported):

- `GatherQmmNvfp4Group4L16S8BF16` **n=1437**, 129.4ms, 11.7% of GPU busy
  (mean 90.0us) — the site fires under MTP verify.
- `GatherQmmNvfp4W2R4S8BF16` n=1320 (direct-site traffic).
- `GatherQmmMxfp8W4Group4BF16` n=128 — the mxfp8 Group4 path fires too
  (its own lanes pin, out of scope here).

The same census WITHOUT `--mtp` (84-token prompt, decode-only) shows
**zero** Group4-family dispatches — the site is MTP/prefill-batch-only,
which is why the first version of this receipt wrongly called it
unreachable.

## Leg set 1 — same-wheel env A/B (wheel `+e5f432b13`, 8 legs/arm)

`+e5f432b13` is the branch wheel carrying this pin flip — env unset runs
the shipped `16` default; `GROUP4_LANES=32` forces W2Group4 on the same
wheel; `=8` forces the L8 kernel. `bench_decode.py --mtp --tokens 128`,
prompt "What is the capital of France?" (`mtp_from_draft` 8):

| Arm | decode tok/s | ids_sha256_16 |
|---|---|---|
| unset (pin = 16) | 71.86, 72.05, 71.66, 70.09, 71.53, 72.06, 71.69, 70.73 | acd8e11094e21822 |
| `GROUP4_LANES=32` | 69.12, 71.35, 71.17, 71.19, 70.52, 71.57, 71.79, 71.04 | acd8e11094e21822 |
| `GROUP4_LANES=8` | 70.91, 70.72 | 903ec683303b9873 |

Means: **71.58 vs 70.97 (+0.9%)**; medians 71.68 vs 71.18 (+0.7%). The
16/32 arms emit bit-identical ids on every leg — the kernels agree
exactly, so the ordering is a pure speed effect. The `=8` arm emits a
different sequence (`903ec683303b9873`): the L8 Group4 kernel's numerics
diverge enough to flip an argmax near-tie — not investigated further
since lanes-8 is not the shipped candidate, but worth a note if L8 is
ever proposed again.

## Why the earlier +13-18% claim was withdrawn

An earlier env-forced A/B reported Group4L16 at 77-82 vs W2Group4's
68-69.5. Its baseline legs emitted different ids (`356d58a9`) — a
different libmlx.so (stale venv wheel), not a different gather kernel.
Under provenance-checked wheels the honest magnitude is ~+0.9% on MTP
decode; plain decode is unaffected (the site never fires there).

## Site asymmetry note

Two Group4 dispatch sites exist. The first (~`primitives.cpp` 6479) is
where this G17C pin lives (`32` -> `16` here). The second
(~`primitives.cpp` 20868, the fused-SwiGLU gate path) keeps its own
`fp4_lanes_mode` that resolves `32` on G17C (G13C/G13D get 8, everything
else W2; commented "measured 1.5-1.8% faster" on 2026-12-08) and its
`fp4_g4_lanes_mode` inherits that — so site 2 stays on W2Group4 on
G17C; it was not re-measured under the current config. The pin applies
only when `MLX_OMARCHY_GATHER_NVFP4_LANES` is unset, so env-forced lanes
modes still reach both sites for A/B work.

## Verdict

Pin flipped to `16`: +0.7 to +0.9% MTP decode within run spread on 8
interleaved legs, ids bit-exact — a modest measured win on the only
workload this bench reaches (MTP verify batches). Other traffic that
also presents index_count 16-128 — short-prompt prefill batches and
models with different top-k — was not measured; those keep whatever
behaviour the flip implies for them. `MLX_OMARCHY_GATHER_NVFP4_GROUP4_LANES=0/8/16/32`
overrides for future A/B.
