# G17C: 2..4-row Q4 matmul takes the existing kernels, so MTP verify is row-exact

## Defect

On the M5 Max (G17C) at main `b022b97cab`, a 2- to 4-row `quantized_matmul`
(4-bit, group size 64, transposed) ran `QmmVecQ4Batch{2,3,4}LowRegL8S8BF16`,
defaulted on for G17C by #2284. Those kernels do not carry the bits of the
1-row `QmmVecQ4WordSubgroupBF16` kernel. Layer-wise compare at the first
diverging step (two caches built by 1-row steps, 288 arrays bitwise equal;
`[out46]` then `[out47]` against `[out46, out47]`): the first differing
record is the packed q/k/v/r/g projection (`x` bf16 `[1,2,2304]`, `w` 4-bit
`[8600,288]`). Row 0 is exact. Row 1 differs in 1 of 8600 values by
0.000244. `o_proj` (K 3072, N 2304) differs on row 1 the same way. Every
earlier record matched.

Dispatch shapes at N=8600: M=1 `QmmVecQ4WordSubgroupBF16` grid 1075x1x1;
M=2/3/4 `QmmVecQ4Batch{2,3,4}LowRegL8S8BF16` grid 269x1x1; M=5/8
`QmmVecQ4WordSubgroupBatch{5,8}R2S8BF16` grid 538x1x1. M=5 to 8 are exact.

The drift compounds across MTP draft-verify rounds. On Inkling-2-Mini-4bit
chat with a fixed draft length of 1, 2 or 3, decode diverges from greedy at
index 48 (token 161043 against 155443). Draft lengths of 4 to 7 (5- to
8-row verifies) are exact. Adaptive mode mostly picks 1 to 3 drafts, so
default MTP output differed from greedy on chat in 4 of 4 legs and on one
haiku leg.

## Change

`b4_lanes` defaults to 0 at the three selection sites in `primitives.cpp`:
the lowreg-resolves probe, the batch kernel pick and the `small_t` block
loop. `MLX_OMARCHY_QMV_B4_LANES=8/16/32` still forces a variant on any
part. `tests/test_qmv_b4_lanes_default.py` pins the default at all three
sites and the override. A first head that defaulted only two of the three
sites left the replay at 11 of 18 row-exact; the third site is the
transposed 2..4-row path.

## Measurements

M5 Max (G17C), release wheel built at the PR head (`mlx-omarchy
0.32.4.dev202612180801`, sha256 prefix `a9209712c70d6680`), ABBA x2 per
arm, arms are the default against `MLX_OMARCHY_QMV_B4_LANES=8` (the old
behavior) on the same wheel, engine quiet, kernel log free of GPU lines.

Row-exact replay of the recorded layer-0 qkvrg and o_proj calls at real
rows and M=2/3/4 (18 cases): default 18 of 18, `=8` 11 of 18 (the same 7
cases as main).

MTP draft-verify against greedy, 128 tokens, ids digest per arm:

| Prompt | Greedy ids | Default ids | `=8` ids | Default tok/s | `=8` tok/s |
|---|---|---|---|---|---|
| haiku (23 tokens) | `e7582e1d53847031` | same, 4 of 4 legs | diverged in 1 leg | 67.99 | 70.67 |
| chat (52 tokens) | `1b5f328234bbce97` | same, 4 of 4 legs | `17b950667f5b6643`, 4 of 4 | 69.61 | 68.89 |
| code (199 tokens) | `86625d8f3a0dedc5` | same | same | 77.84 | 77.66 |

The code prompt is 199 tokens, not the 250-token prompt of the M1 Max
receipt, whose text is not committed.

Plain greedy decode, haiku, 64 tokens: ids `f310dfc6130b8d54` on both
arms, 84.81 against 85.05 tok/s (the 1-row path is unchanged).

Prefill, 2048-token prompt, default against `=8`: step 128 ids
`dad98b321b63c87a` on both arms, 419.92 against 422.65 tok/s; step 256 ids
`ab11aef4911c8dd2` on both arms, 598.05 against 598.96 tok/s.

## What this does not show

MTP is not faster than greedy on M5 after the fix. With every leg identical
to greedy: haiku greedy 83.03, MTP 68.40 tok/s (0.824x); chat greedy 81.82,
MTP 66.71 (0.815x); code greedy 77.94, MTP 78.56 (1.008x, the third try; the
first two overlapped other GPU work). A verify round costs about 2 decode
steps at one draft (22.5 ms verify plus 2.5 ms draft against a 12.04 ms
step). Accepted tokens per round are 0.96 of 2.07 drafted on haiku, 1.04
of 2.13 on chat and 2.68 of 4.61 on code. This change fixes exactness only.

Not measured: speed or ids of other models that route 2..4-row Q4 calls
through the same kernels on G17C (for example a dense model's speculative
decode). Only Inkling-2-Mini was run.
