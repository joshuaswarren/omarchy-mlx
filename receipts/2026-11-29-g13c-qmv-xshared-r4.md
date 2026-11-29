# DEC-06: x-in-shared and ROWS_PER_SLOT=4 arms for the R2S8W2 Multi decode GEMV on G13C — proved negative

Row: CARD-QUEUE DEC-06 — 16-inch M1 Max 4B decode, cut `QmmVecQ4`
register pressure and memory-issue overhead. Lane wAX, 2026-11-29.
Follow-up to wAN's W4 screen (`receipts/2026-11-27-g13c-qmv-w4.md`,
proved negative at −7.2% mix bandwidth).

## Arms screened

Both target `QmmVecQ4MultiSubgroupBF16R2S8W2Fast`
(`QMM_VEC_MULTI + QMM_W2 + QMM_FAST_ONLY + QMM_W2_UPFIFO`,
R2S8 = 2 rows × 8 slots × 32 lanes), the variant G13C dispatches for
every bf16 multi-weight decode QMV. wAN's diagnosis was that the
per-iteration x-quad loads — identical across all 8 slot subgroups,
so each x quad crosses L1 eight times per block — dominate issue
slots; these arms attack that from two directions.

- **xsh** (`-DQMM_XSHARED=1`, new define on branch `wAX/dec06-xshared`):
  the workgroup stages the whole x row into threadgroup memory once
  (`shared uvec4 s_xq[QMM_XSH_QUADS]`, cooperative coalesced pass, one
  barrier before the weight partition), and the fast-tile loop reads
  `s_xq[xp]` instead of `input_x.values[xp]`. Global x traffic drops
  8×; per-lane load-issue count is unchanged (shared reads replace
  global reads). Contract: `matrix_k / 8 <= QMM_XSH_QUADS` (1024,
  covers K ≤ 8192), same family as the `QMM_FAST_ONLY` K%512 gate.
- **r4** (`-DROWS_PER_SLOT=4 -DSLOTS_PER_GROUP=4`, zero shader changes —
  `Q4_ROWS` is already generic over the slot geometry): each lane
  amortizes its 2 x-quad loads over 4 rows instead of 2, halving
  x-load issues per column at equal 16 columns/workgroup (128-thread
  workgroup). Costs ~+12 live GPRs (acc/dot/wv/wp/sp arrays double).

## Screens (Apple M1 Max G13C C0, Honeykrisp, `tools/q4-bw-bench`)

`--base-src`/`--base-defs` pin the production shader and flags
(`$B` below); the candidate rides the same build plus its delta.
SPIR-V blobs verified distinct (w2 70,732 B vs xsh 71,348 B vs
r4 70,748 B). `VK_ICD_FILENAMES=asahi_icd.json` pins the Apple GPU
(the bench otherwise picks up the B60 eGPU).

### Bit-exactness (default mode, per-shape `k:eq`, bf16 storage bits)

- xsh: **0 mismatches on all 10 shapes × both legs** at
  `QMM_XSH_QUADS=1024`. (At an interim bound of 640 the `down` shape —
  the only one with K=6144, i.e. 768 quads — failed 2048/2048; that
  was the staged-array bound being exceeded, not an arithmetic
  difference.)
- r4: **0 mismatches on all 10 shapes × both legs.**

### Decode-mix bandwidth (gap mode, `--gap --2b --quick`, widedep 24-set medians, GB/s)

| leg/pass | xsh base | xsh cand | r4 base | r4 cand |
|---|---:|---:|---:|---:|
| a/1 | 265.95 | 253.40 | 262.56 | 249.64 |
| a/2 | 266.05 | 253.31 | 262.82 | 236.98 |
| b/1 | 263.68 | 249.77 | 261.44 | 251.41 |
| b/2 | 248.75 | 239.24 | 248.56 | 239.19 |

- **xsh: ≈ −4.6% mix bandwidth** (253.4 vs 266.0 leg a; ~244.5 vs ~256.2
  leg b). The staging pass + barrier and the shared-memory read path
  cost more than the 8× global-x reduction returns — on AGX,
  threadgroup loads issue through the same LSU, so the saved "issue
  slots" that motivated the arm do not materialize as time.
- **r4: ≈ −5.6% mix bandwidth** (~243.3 vs ~262.7 leg a; ~245.3 vs
  ~255.0 leg b). Halving x issues per column does not pay for the
  added register footprint/workgroup reshape.

iso4 single-layer arms move the same direction (xsh cand ~244–251 vs
base ~262; r4 cand noisier at ~217–248 vs base ~240–249).

## Verdict

**NEGATIVE — both arms proved negative; neither merges.** Together
with wAN's W4 (−7.2%), all three memory-side arms of DEC-06 fail on
G13C: widening weight loads, sharing x through threadgroup memory,
and widening rows-per-slot all lose mix bandwidth to the shipped
`R2S8W2Fast` (UPFIFO) loop.

Reading across the three results: the loop is at a local optimum
under the shipped ordering (wv → xa,xb → s,b → quads → fma). Every
perturbation that trades load instructions for registers or shared
memory loses — consistent with the kernel being bound by its DRAM
weight stream + issue-order scheduling, not by L1 x-fetch count or
raw issue slots. The remaining untried members of the family —
vectorized uvec4 scale/bias fetches and fully-hoisted scales — share
the same "wider loads don't pay" prior behind W4.

The in-model gap (wB2's 139.6 GB/s step share vs ~260 GB/s on this
bench's faithful decode mix) is therefore not addressable inside the
QMV inner loop; it sits in the dispatch/interleave layer (DEC-44
dispatch-order territory), not in per-lane memory issue.

## Artifacts

- Lane branch: `wAX/dec06-xshared` (x-shared shader arm; the r4 arm
  needs no code). Kernel does not merge.
- Screen script and raw NDJSON: `m1max-host:~/scratch/wAX-dec06/`
  (results/d6-{eq,gap}-{xsh,r4}-{a,b}.ndjson), plus
  `m1max-host:/tmp/d6-*.ndjson`, `m1max-host:/tmp/run-dec06-screen.sh`.
- GPU time booked under gpu-turn on the M1 Max host; queue respected
  (one existing 8-row backlog untouched).
