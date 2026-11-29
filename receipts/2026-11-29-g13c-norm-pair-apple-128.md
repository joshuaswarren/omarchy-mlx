# Apple M1 Max (G13C) rope+norm pair D=128 Apple-tree arm — dispatched, output-identical, at parity with the W64 build (M1MD-5)

Date: 2026-11-29
Device: Apple M1 Max (G13C C0) (integrated, vendor 65541), Honeykrisp Mesa 26.3.0-devel (git-1650fc1a33), Vulkan 1.4.362, packaged `honeykrisp_icd.aarch64.json`. `subgroup_size == 32` with `VK_SUBGROUP_FEATURE_ARITHMETIC_BIT`.
Model: `mlx-community/Qwen3-4B-Instruct-2507-4bit` (`rev 50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b`); cross-model check on `mlx-community/Qwen3-0.6B-4bit` (head_dim=128).
Runner contract: one wheel, `MLX_OMARCHY_NORM_APPLE_128` env selects the arm; `MLX_OMARCHY_ROPE_NORM_PAIR=1` opt-in pair on; `MLX_OMARCHY_DEFER_TOKENS=0`, `MLX_DISABLE_COMPILE=1`, `HF_HUB_OFFLINE=1`, greedy decode-128, decode-prompt ids to ctx 512 / 2048, 5 timed reps per leg after 1 discarded warmup rep.

## Why

wB2's PAR-99 table (`1b553848b`, pre-#984) showed G13C running the
8-barrier shared tree at the 4B's 128-wide rope+norm. #984 carved the
solo fused dispatch out to the subgroup build on
`norm_apple_128_default_part` (G13C/G13G/discrete), but the paired Q+K
norm dispatch from #925 (`FastRopeNormPairBF16`, opt-in via
`MLX_OMARCHY_ROPE_NORM_PAIR=1`) kept calling
`apple_norm_enabled(128, ...)` — a guard that never serves 128 — so the
opt-in pair could never take the subgroup build on G13C. M2D-3 (#1293)
added the 64-thread `FastRopeNormPairBF16W64` as the non-Apple D<=128
selection; this change completes the pair's selection by mirroring the
solo carve-out at the pair site: `reduce_size==128` admits
`FastRopeNormPairAppleBF16` at <=64 rows per side on the admitted parts
behind the subgroup probe, Apple > W64 > shared matching the solo
dispatch's precedence.

## Pins

- Host boot `92222722-a087-4bd3-b89b-44fad8b22479` (jw16-linux), kernel `7.1.12-2-20261103.2-lab-ARCH`, aarch64.
- ABBA wheel `mlx_omarchy 0.32.4.dev202611290148+0e528e9` (pre-M2D-3 base `6c2074e420`); kernel-table wheel `0.32.4.dev202611290223+diag.1b4ff77` (diagnostics, `MLX_OMARCHY_GPU_PROFILING`, post-M2D-3 tree matching the PR head). `mlx_provenance.py` reports `match` for `mlx.core` and `libmlx.so`.
- Harness: `~/scratch/wAY-m1md5/p45_cell_4b.py` (w8j cell, boot-nonce checked) driven by `run_m1md5_abba.py`, `ABBAABBAAB` order per batch.
- Tests: `omarchy_fused_chain_tests` built from the same tree (`.work/build-doctest`).

## Bit-exact tests (doctest, jw16 GPU)

`omarchy_fused_chain_tests` on the PR-head tree (post-M2D-3): all 9
pair cases pass (`-tc="*pair*"`: 9/9, 32722/32722 assertions). New case
`rope norm pair D=128 picks the Apple build on admitted parts` (32 q +
8 kv heads, D=128 — the 4B decode shape): under
`MLX_OMARCHY_NORM_APPLE_128=1` `last_dispatched_kernel ==
FastRopeNormPairAppleBF16`, under `=0` the non-Apple build
(`FastRopeNormPairBF16` or `FastRopeNormPairBF16W64`), both arms one
dispatch, `expect_bit_exact` on q and k outputs.

This change also fixes `rope norm pair covers unequal heads and the kv
window`: M2D-3 widened the case to D=128 but left the values-member
fixture at the D=64 dims (`xv{1,64} x wv{64,128}` produced 128 elements
for a `reshape(1,2,1,128)` needing 256). The fixture now follows the
D-scaled invariant (`xv{1,D} x wv{D,2D}`).

Two suite failures remain pre-existing on main, unrelated:

- `sdpa online rope norm` expects `SdpaDecodeOnlineRopeSg32BF16Hd128`
  (763); G13C correctly dispatches `SdpaDecodeOnlineRopeSg32BF16Hd128G13C`
  (796), the part-tuned variant added by #1277 after the test was
  written (#1135). Assertion never updated.
- `rope-epi covers vd>128` bit-exact mismatch; fails identically with
  `MLX_OMARCHY_NORM_APPLE_128=0` (carve-out disabled), so not from this
  change.

## ABBA timing (leg median tok/s, decode-128)

### apple mode — pair on; A `NORM_APPLE_128=0` (shared tree, pre-change dispatch) vs B `=1` (subgroup build)

| ctx | A legs | A med | B legs | B med |
|---|---|---|---:|---|---:|
| 512 | 85.58, 86.38, 87.17, 85.69, 87.15 | 86.38 | 85.68, 87.25, 86.34, 85.80, 98.11 | 86.34 |
| 2048 | 88.76, 88.85, 88.52, 80.08, 79.85 | 88.52 | 88.84, 88.76, 79.69, 79.96, 79.94 | 79.96 |

### pair mode — `NORM_APPLE_128=1`; A `ROPE_NORM_PAIR=0` (solo) vs B `=1` (paired)

| ctx | A legs | A med | B legs | B med |
|---|---|---|---:|---|---:|
| 512 | 86.91, 87.39, 87.21, 87.51, 87.31 | 87.31 | 87.39, 86.96, 87.42, 87.12, 98.27 | 87.39 |
| 2048 | 88.41, 88.59, 79.58, 79.71, 79.35 | 79.71 | 88.68, 88.79, 79.53, 79.49, 78.49 | 79.53 |

Leg medians drifted ~88 to ~80 mid-batch (host/thermal drift spans both
arms; ABBA order interleaves them). All four batches produced one
greedy digest each — ctx512 `efb521ae04afaad6f2309bc14d21462c72f0a5c836832c1a18d4ddb439e7c7f9`,
ctx2048 `542524d1f692f392f03221d79b8f8cc4345b3247072bf49e7572084bca2118e8`,
identical across arms and identical to the DEC-18 receipt's digests.
End-to-end the arms are token-identical, not just statistically tied.

## Kernel tables (diagnostics wheel, 4B decode window, ctx512 prefill)

`MLX_OMARCHY_SDPA_ONLINE_ROPE=0` isolates the pair route — the online
fold claims 124/125 decode positions on G13C at default, so the pair
only carried 36 leftover dispatches. With the fold off, all 4500
layer-token norm dispatches route through the pair.

Post-M2D-3 wheel (`diag.1b4ff77`, the PR-head tree):

| Kernel | Dispatches | Total ns | ns/dispatch | GB/s |
|---|---:|---:|---:|---:|
| `FastRopeNormPairBF16W64` (arm `=0`) | 4500 | 183,317,059 | 40,737 | 38.8 |
| `FastRopeNormPairAppleBF16` (arm `=1`) | 4500 | 183,130,236 | 40,696 | 38.8 |

The subgroup build and M2D-3's W64 build run at **parity** on G13C at
the 4B decode shape (0.1% apart) on identical work — both profiled runs
produced `tokens_sha256 17ce9a2c79ea5871a488123510b24c5bd2b301c05fb50a496c235230666a8e5c`.
For reference, the same isolation on the pre-M2D-3 wheel measured the
256-thread shared tree at 68,482 ns/dispatch (23.1 GB/s) vs the Apple
build at 60,497 — the W64/Apple builds both land ~40% under the old
tree.

At the default config (online rope on), `=1` additionally eliminates
the leftover pair dispatches entirely — they fold into
`SdpaDecodeOnlineRopeSg32BF16Hd128G13C` instead of running a standalone
pair kernel.

## Cross-model exact-head

`Qwen3-0.6B-4bit` (head_dim 128, 16 q + 8 kv heads), greedy decode-64 at
ctx512, 8 legs alternating `NORM_APPLE_128=0/1` with the pair on: all 8
legs produced digest `30b7ad88a6903a7759c7acd11c889969a4fe6cee4e635d0c484ba18ac65bdc49` —
`XMODEL_IDENTICAL_OK`.

## Verdict

Admit. The pair's D=128 carve-out reproduces the solo dispatch's
admission on G13C: the subgroup pair build dispatches at parity with
M2D-3's W64 build and produces bit-identical output in the tested
shapes and end-to-end greedy decode on two models. The pair's kernel
selection now mirrors the solo fused dispatch's (Apple > W64 > shared),
and where the online-rope fold already claims the norm the leftover
pair dispatches drop out of the plan entirely.
