# B60 (BMG G21) norm-prologue Q4 GEMV fusion: engages, bit-exact, no decode gain (+0.21% ABBA, gate +1.5%) -- receipts only

Result: folding the layer RMSNorm into its Q4 word-GEMV consumers (the norm dispatch
disappears, each consumer workgroup recomputes the norm) removes 35 dispatches per
token for the MLP gate/up norms and is **bit-identical on every element and every run**,
but it does **not** speed up decode on the Arc Pro B60. Matched 12-leg B-A-A-B on one
release wheel: **+0.21% median** (gate for default-ON: +1.5%). The patch is kept in
`patch/` and is not merged; nothing in the product changes.

This closes the "candidate lever" in `2026-12-17-b60-decode-dispatch-floor/README.md`
(its section 6 projected about 6% from a stand-in kernel; the real stack does not
reproduce it).

## 1. What was built

`patch/norm-prologue-q4-gemv.patch` (`git apply --check` clean on current main):

- `qmm_vec.comp -DQMM_NORM_PROLOGUE`: a twin of the plain bf16 Q4 R2S16 word GEMV.
  Per workgroup: 256 lanes reproduce the scalar `fast_norm.comp` reduction exactly
  (strided f32 sum of squares, halving tree 128..1, `inversesqrt(sum/K + eps)`); the
  normalised row `bf16(x * scale * w)` (with `bf16(w + 1)` for unit-offset weights) is
  rounded at the same point the standalone norm stores it, then staged in shared
  memory as bf16 quads. The dot loop is untouched and reads the staged quads. No
  atomics, no ticket, no cross-workgroup communication.
- Host fold (`fused_chain.cpp`): a bf16 `fast::RMSNorm` whose every consumer is a plain
  single-row Q4 group-64 affine `QuantizedMatmul` is skipped while pending; each
  consumer fires the prologue kernel on the raw x. If any consumer refuses (kernel pick
  is not the plain R2S16 build, offsets misaligned, row > 4096), the stashed norm is
  replayed once and every consumer takes the ordinary path. Plan-cache template
  extract and instantiate are included. It refuses unless the standalone norm would
  have used the scalar kernel (the prologue reproduces only that reduction tree).
- Base R2S16 SPIR-V is byte-identical with and without the patch (`cmp`).
- Env: `MLX_OMARCHY_NORM_PROLOGUE=0/1` (default on for BMG in the patch),
  `..._CONS_MASK` (bit k allows norms with k consumers), `..._GRID` (persistent
  workgroup count), `..._TRACE` (plan rejection reasons).

## 2. Bit-exactness (raw Vulkan, `np_exact/`)

Prologue vs standalone scalar norm + base R2S16 GEMV, N=12288, K=4096, device
`Intel(R) Arc(tm) Pro B60 Graphics (BMG G21)`: 60 trials of 4,096 norm elements and
12,288 outputs each; magnitudes 1e-3..3000 with x40 outliers, unit-offset flag,
eps in {1e-6, 1e-5, 1e-12}.

| launch grid | norm mismatches | GEMV mismatches |
|---|---|---|
| one workgroup per 32 columns (384) | 0 / 245,760 | 0 / 737,280 |
| 40 persistent workgroups | 0 / 245,760 | 0 / 737,280 |
| 7 persistent workgroups | 0 / 245,760 | 0 / 737,280 |
| 1 persistent workgroup | 0 / 245,760 | 0 / 737,280 |
| **negative control** (eps x8 in the prologue arm only, grid 40, 20 trials) | 8,206 / 81,920 | 26,454 / 245,760 |

In the full stack every run produced the same `ids_sha256_16` as its base arm
(`28adee1d4e64dbc1` for 24 tokens, `d99fc44df1d9dcc5` for 48 tokens).

## 3. Engagement (release wheel, dispatch totals)

`scripts/engage_counts.sh`, 24 decode tokens + 8 warmup, `vk_compute_dispatches` total:

| arm | dispatches | delta vs base |
|---|---|---|
| base (`NORM_PROLOGUE=0`) | 21,013 | - |
| MLP gate/up norms (32 layers) | 19,882 | -1,131 (about -35 per token) |
| attention q/k/v norms (8) | 20,697 | -316 |
| GDN in_proj norms (24) | 20,154 | -859 |
| final norm to lm_head (1) | 20,936 | -77 |
| all | 18,753 | -2,260 (about -70 per token) |

Finding that blocked the first build: the residual Add -> RMSNorm pair planner claims
every layer norm at plan time and then refuses at fire time on BMG ("un-plans on the
first fire"), so any later fold sees `claimed` norms. Trace: every layer norm shows
`claimed=1`, and `MLX_OMARCHY_ADD_NORM_FUSE=0` leaves the dispatch total unchanged
(21,007 vs 21,013). The patch plans the prologue fold ahead of that pair. A plan-time
device gate on that pair would be the clean fix for any future post-residual-norm fold.

## 4. Decode speed

v1: each workgroup recomputes the norm and normalises every x quad at use; one
workgroup per 32 columns. Single runs, base 43.84 / 44.45 tok/s before and after
(mean 44.15):

| consumers | tok/s | vs base |
|---|---|---|
| MLP gate/up | 40.05 | -9.3% |
| attention q/k/v | 42.51 | -3.7% |
| GDN in_proj | 41.75 | -5.4% |
| final norm to lm_head | 42.22 | -4.4% |
| all | 37.59 | -14.9% |

The serial prologue (loads, about 11 barriers) is paid once per workgroup, and a GEMV
has from 384 to about 31,000 of them.

v2 (the patch as shipped in `patch/`): the normalised row is staged in shared memory
once, and the kernel strides over column groups with a fixed number of persistent
workgroups. MLP gate/up only, single runs, base 43.82 / 44.37 (mean 44.10):

| grid | tok/s | vs base |
|---|---|---|
| 20 | 43.61 | -1.1% |
| **40** | **43.95** | **-0.3%** |
| 80 | 43.07 | -2.3% |
| 160 | 43.06 | -2.3% |
| 384 (one per column group) | 42.85 | -2.8% |

All consumers at grid 40: 42.79 vs base 44.43 / 44.47 (-3.7%). The q/k/v, GDN and
head runs at grid 40 landed in a window where the GPU was contended (27 to 30 tok/s)
and are not usable; no claim rests on them.

### Gate run: matched 12-leg B-A-A-B, one wheel (`scripts/abba12.sh`)

A = `MLX_OMARCHY_NORM_PROLOGUE=0`; B = prologue on MLP gate/up, grid 40.
Device in every leg: `Intel(R) Arc(tm) Pro B60 Graphics (BMG G21)`;
`ids_sha256_16 = d99fc44df1d9dcc5` on all 12 legs (0-ULP).

| leg | arm | decode tok/s |
|---|---|---|
| 1 | B | 44.319 |
| 2 | A | 44.292 |
| 3 | A | 44.455 |
| 4 | B | 44.672 |
| 5 | B | 44.374 |
| 6 | A | 44.215 |
| 7 | A | 44.468 |
| 8 | B | 44.258 |
| 9 | B | 32.068 (contended) |
| 10 | A | 31.395 (contended) |
| 11 | A | 31.391 (contended) |
| 12 | B | 44.371 |

Median A 44.255, median B 44.345: **+0.21%**. Dropping the three contended legs
(prefill slowed from 178 to 117 tok/s there too) gives mean A 44.358, B 44.399: +0.09%.
Both are far below the +1.5% default-ON gate, so the patch is not shipped.

## 5. Why it does not pay

Skipping a standalone norm saves one dependent state-changing dispatch, about 12 us as
measured in the dispatch-floor receipt. The MLP-only ceiling is therefore about
35 x 12 us = 0.4 ms of a 22.6 ms token (1.9%); all norms about 3.7%. The prologue
(reduction, about 11 barriers, staging the row) costs about as much as it saves: v1
pays it per workgroup and loses 4 to 15%; v2 pays it once per persistent workgroup and
breaks even, while shrinking the grid below the column-group count lowers weight
streaming parallelism (grid 80 and up lose to grid 40). The per-kernel split of that
overhead was not profiled; the end-to-end gate result is what decides.

The earlier +6% harness projection used a stand-in matmul in raw Vulkan, not the real
kernel's x fetch, 512-lane workgroup, or the dependent-dispatch pattern of the real
graph; the real-stack measurement supersedes it.

Not tried, and it would need its own design (the same prologue overhead would apply):
absorbing the residual Add as well, so the Add -> norm pair (two dispatches per layer
here, since the fused add-norm is refused on BMG) disappears into the consumers, with
one workgroup writing the residual sum.

## 6. Reproduce

1. Apply `patch/norm-prologue-q4-gemv.patch` and build the release wheel
   (`scripts/build-wheel.sh`; a diagnostics build is not valid for timing).
2. Bit-exactness: `SHADER_DIR=<patched shaders dir> np_exact/build_and_run.sh 60`
   (optionally `NP_GRID=40`, `NP_NEG=1`).
3. Engagement and timing on the B60 with the ICD pinned by exact path
   (`VK_ICD_FILENAMES` and `MLX_OMARCHY_FOREIGN_ICD` =
   `/usr/share/vulkan/icd.d/intel_icd.json`), the GPU lock held per leg, and
   `device = ... (BMG G21)` checked in each leg's JSON: `scripts/engage_counts.sh`
   (uses `scripts/bench_counted.py`) then `scripts/abba12.sh`. Without the pin, mlx runs
   on the integrated GPU.

Author-Model: anthropic/claude-sonnet-5-5
