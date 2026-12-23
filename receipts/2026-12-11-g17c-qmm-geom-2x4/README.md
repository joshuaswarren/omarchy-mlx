# G17C decode QMM geometry: "2x4am" default on Apple M5 Max

Date: 2026-12-11. Machine: M5 Max (G17C B1), Borealis Mesa driver, Omarchy Linux.
Models: `mlx-community/Inkling-2-Mini-4bit` (snapshot
`9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62`) and
`mlx-community/Qwen3-4B-Instruct-2507-4bit` (snapshot
`50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b`). mlx-lm 0.32.0 with the
repository's patch series, `MLX_DISABLE_COMPILE=1`, greedy decode
(temp 0), 128 tokens per leg, `flock /tmp/m5-gpu.lock`.

## Question

G17C rode the 2x8w2 decode QMM geometry via `select_qmm_apple_2x8w2` as
the SUP-lever3 calibration hypothesis — the entry's own comment names it
a hypothesis pending a 2x8w2-vs-wide A/B that was never run on the part.
The QmmVecQ4 cluster is the second-largest decode consumer on G17C
(~2.7-2.9 ms/token, ~15% of decode busy). Which bundle wins?

## Change

`select_default_qmm_geometry_name` returns `"2x4am"` on G17C and the
part leaves `select_qmm_apple_2x8w2`. The bundle is built from
`make_2x8w2()` with the word kernel swapped to the plain
`QmmVecQ4WordSubgroupBF16` (8 columns, `word_w2` cleared): plain 2x4
word + `QmmVecQ4MultiSubgroupBF16R2S8W2` multi + the 2x8w2 fused
SwiGLU/ResNorm/OutgateResNorm aux kernels. The G17C R2S16 per-N
carve-out (`qmm_g17c_wide_word_n` + its eval block) is deleted — its
picks were tuned against 2x8w2 and regress under the 2x4 base.
`MLX_OMARCHY_QMM_GEOM` still overrides everything, and `2x4a`, `2x4aw`,
and `2x4am` exist as opt-in env geometries for A/B decomposition.

## Results

### Leg set 1 — Inkling geometry sweep on the diag wheel

Wheel: `mlx_omarchy 0.32.4.dev202612110340+diag.411fdc3` (geometry is a
process setting; each arm is its own process).
`MLX_OMARCHY_GATHER_NVFP4_LANES=16` held set to match the #2125 default
direction. Prompt: "What is the capital of France?", 128 greedy tokens.

| Geometry | decode tok/s | ids_sha256_16 |
|---|---|---|
| 2x8w2 (old default) | 86.11, 86.72, 86.45 | acd8e11094e21822 |
| 2x4 | 87.62, 87.68, 87.51 | acd8e11094e21822 |
| 1x8w2 | 86.39 | acd8e11094e21822 |
| 2x16 | 85.55 | acd8e11094e21822 |

Leg order: kernel sweep (2x8w2 -> 1x8w2 -> 2x4 -> 2x16) then confirming
pairs (2x4 -> 2x8w2 -> 2x4 -> 2x8w2). Every 2x4 leg exceeds every 2x8w2
leg — **medians 87.62 vs 86.45 (+1.4%), means 87.60 vs 86.43 (+1.4%)**,
bit-exact ids.

### Leg set 2 — branch wheel vs origin/main wheel, env unset (Inkling)

Two wheels built on the bench host:
`mlx_omarchy 0.32.4.dev202612110437+ddefede8d` (branch) and
`mlx_omarchy 0.32.4.dev202612110441+23845680c` (origin/main incl.
#2125). Same prompt and procedure; no geometry env on the *unset* legs.

| Arm | decode tok/s | ids_sha256_16 |
|---|---|---|
| main env-unset (2x8w2 + R2S16 carve-out) | 85.26, 85.19 | acd8e11094e21822 |
| branch env-unset (hybrid 2x4 + aux + carve-out) | 84.64, 85.49 | acd8e11094e21822 |
| branch `MLX_OMARCHY_QMM_GEOM=2x4` (pure bundle) | 86.46, 86.40 | acd8e11094e21822 |

Means: pure 2x4 **86.43** vs main **85.23** (**+1.4%**) vs hybrid
**85.07**. The pure bundle is strictly fastest on Inkling — the
R2S16 carve-out (the only difference between the hybrid and the pure
bundle that matters at these Ns) regresses under the 2x4 base.

### Leg set 3 — dense Qwen3-4B: pure 2x4 regresses

Same procedure on `mlx-community/Qwen3-4B-Instruct-2507-4bit`, branch
wheel `+bf3c6134b...` (pure-2x4 default, carve-out deleted) vs the main
wheel `+23845680c`, plus same-wheel `MLX_OMARCHY_QMM_GEOM=2x8w2`.

| Arm | decode tok/s | ids_sha256_16 |
|---|---|---|
| main env-unset (2x8w2 + carve-out) | 157.19, 159.87 | b1bf4fc81cd96ba9 |
| branch `QMM_GEOM=2x8w2` (2x8w2, no carve-out) | 159.77, 157.23, 159.99, 159.98 | b1bf4fc81cd96ba9 |
| branch env-unset (pure 2x4) | 154.65, 154.79, 154.72 (138.83 outlier) | b1bf4fc81cd96ba9 |

Pure 2x4 loses **-2.4% on dense** (154.7 vs 159.2 same-wheel mean): the
bundle drops both the R2S8W2 multi pick (and its upfront/trim fast
paths, which key on `geom.multi == R2S8W2`) and the fused aux kernels
that dense models route through. The carve-out contributes nothing on
this model (branch-env 2x8w2 ~ main). Command shape:
`bench_decode.py --model <Qwen3-4B snapshot> --prompt "What is the
capital of France?" --tokens 128 --wheel <whl>`.

### Leg set 4 — per-kernel decomposition on wheel `+d8aeb3ed3...`

Env-probe geometries on one wheel isolate which kernel owns each
model's win. `2x4a` = plain word + plain multi + aux; `2x4aw` = R2S8W2
word + plain multi + aux; `2x4am` = plain word + R2S8W2 multi + aux.

Inkling-2-Mini-4bit:

| Geometry | decode tok/s | ids_sha256_16 |
|---|---|---|
| 2x4a (env unset earlier head) | 86.22, 84.85 | acd8e11094e21822 |
| 2x4aw | 84.93, 84.69 | acd8e11094e21822 |
| **2x4am** | **86.25, 86.07** | acd8e11094e21822 |
| 2x8w2 | 85.75, 85.48 | acd8e11094e21822 |

Qwen3-4B-Instruct-2507-4bit:

| Geometry | decode tok/s | ids_sha256_16 |
|---|---|---|
| 2x4a (env unset) | 157.28, 157.42 | b1bf4fc81cd96ba9 |
| 2x4aw | 157.04, 156.72 | b1bf4fc81cd96ba9 |
| **2x4am** | **160.79, 160.80** | b1bf4fc81cd96ba9 |
| 2x8w2 | 160.59, 157.12 | b1bf4fc81cd96ba9 |

The models want opposite kernels and the wants are complementary:
**Inkling's gain lives in the word kernel** (restoring R2S8W2 word
loses ~1.4 tok/s), while **dense's parity lives in the multi kernel +
aux** (restoring R2S8W2 multi recovers dense to 160.8 ~ 2x8w2's 160.6).
`2x4am` — plain 2x4 word + R2S8W2 multi + 2x8w2 aux — captures both:
+0.6% on Inkling decode (86.16 vs 85.61 means above), ~0% on dense,
bit-exact ids on every leg. Note these probe arms and the shipped
default differ (the probes run more workgroups until the multi_columns
fix) — sets 5-6 carry the shipped-default numbers.

### Leg set 5 — shipped default verification (wheel `+da03a02e4`)

Wheel `mlx_omarchy 0.32.4.dev202612110612+da03a02e4` — env unset runs the
shipped `2x4am` default; the `2x8w2` arm forces the old bundle on the
same wheel (minus the deleted carve-out, which measured inert on both
models). Two interleaved pairs per model.

Inkling-2-Mini-4bit: `2x4am` 85.78, 86.26 (mean **86.02**) vs `2x8w2`
85.33, 85.80 (mean **85.57**) — **+0.5%**, ids `acd8e11094e21822` both.

Qwen3-4B-Instruct-2507-4bit: `2x4am` 160.69, 160.80 (mean **160.75**)
vs `2x8w2` 160.55, 160.31 (mean **160.43**) — **+0.2% (parity)**, ids
`b1bf4fc81cd96ba9` both.

### Leg set 6 — `multi_columns` fix re-verification (wheel `+48b9411f9`)

Review found `2x4am` left `multi_columns = 0`, so the 16-column R2S8W2
multi kernel inherited the word path's 8-column grid and launched twice
the workgroups it needs (extra half ran full dot loops with stores
column-suppressed). Leg sets 1-5 above were measured with that defect.
The shipped head `48b9411f9` sets `multi_columns = 16u` in both `2x4am`
constructions (and gives the `2x4aw` probe the mirrored 16-column word
grid + `multi_columns = 8u`). Re-verified on wheel
`mlx_omarchy 0.32.4.dev202612110632+48b9411f9`, prompt
"What is the capital of France?", 128 tokens:

Inkling-2-Mini-4bit: `2x4am` (env unset) **85.96** vs `2x8w2`
85.54, 85.52 (mean **85.53**) — **+0.5%**, ids `91f6f16f0c8a704c` both.

Ids-hash note: set 6's harness invocation mangled the `--prompt` arg
(a bash quoting bug fed the single word "What"), so its ids
(`91f6f16f0c8a704c` / `4998d7291c325d61`) differ from sets 1-5's
(`acd8e11094e21822` / `b1bf4fc81cd96ba9`) on BOTH arms — a prompt
difference, not a kernel difference. Both arms within set 6 still match
each other, so the pairing is valid; set 7 reruns under the exact
set 1-5 settings.

Qwen3-4B-Instruct-2507-4bit: `2x4am` (env unset) 160.02, 160.00 (mean
**160.01**) vs `2x8w2` 160.17, 160.13 (mean **160.15**) — **parity
(−0.1%)**, ids `4998d7291c325d61` both.

Halving the wasted multi workgroups is wall-neutral on these benches
(the suppressed half already overlapped), but the dispatch contract is
now correct.

### Leg set 7 — set-6 rerun under set 1-5 settings (wheel `+48b9411f9`)

Same wheel, same France prompt as sets 1-5, three interleaved legs per
arm (A B A B A B):

Inkling-2-Mini-4bit: `2x4am` (env unset) 86.33, 84.96, 86.14 vs `2x8w2`
85.69, 85.76, 85.39 — medians **86.14 vs 85.69 (+0.5%)**, means
**85.81 vs 85.61 (+0.2%)**, ids `acd8e11094e21822` on every leg —
matching sets 1-5 exactly.

Qwen3-4B-Instruct-2507-4bit: `2x4am` (env unset) 160.13, 160.13, 160.22
vs `2x8w2` 160.06, 160.12, 160.11 — **parity (160.16 vs 160.10)**,
ids `b1bf4fc81cd96ba9` on every leg — matching sets 1-5 exactly.

Ship claim: the shipped default is ahead on Inkling by ~+0.2-0.5%
(median/mean spread; the two arms overlap in run spread) and at parity
on dense, bit-exact ids on every leg.

## Tests

`tests/test_qmm_geom_g17c.py` pins the contract: G17C absent from
`select_qmm_apple_2x8w2`, `select_default_qmm_geometry_name` returns
`"2x4am"` for G17C before the 2x8w2 branch, the default-branch `2x4am`
construction keeps the plain 2x4 word kernel + R2S8W2 multi +
`multi_columns = 16u` + the R2S8W2 fused aux kernels, and the deleted
R2S16 carve-out helper stays deleted.
`overlay/tests/omarchy/test_vram_activations.cpp` expects
`"2x4am"` for the Apple G17C GeomCase row.

Built and run on the bench host at head `48b9411f9` (test binaries
compiled from the head's sources against the wheel build's objects;
`.work/mlx` verified sha256-identical to the pushed overlay file):
`omarchy_vram_activations_tests` all assertions passed;
`omarchy_runtime_tests` 88/88 cases, 53004 assertions, SUCCESS.

## Files

- `overlay/mlx/backend/omarchy/device_local_activations.h`: G17C removed
  from the Apple 2x8w2 list (SUP-lever3 comment rewritten), explicit
  G17C -> `"2x4am"` in `select_default_qmm_geometry_name`.
- `overlay/mlx/backend/omarchy/primitives.cpp`: the `2x4am` default
  construction plus `2x4a`/`2x4aw`/`2x4am` env probes; the
  `qmm_g17c_wide_word_n` R2S16 carve-out and its eval block deleted.
- `overlay/tests/omarchy/test_vram_activations.cpp`: G17C GeomCase
  expectation `"2x4am"`.
- `tests/test_qmm_geom_g17c.py`: the four source-grep pins.
- Harness: `~/scratch/w7x-abba/scripts/bench_decode.py` on the bench
  host (provenance-stamped, `--wheel` asserts the loaded libmlx.so hash
  against the claimed wheel).
