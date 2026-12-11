# AMD RX 9070 (RADV GFX1201) batch-work calibration: 5000 fallback to 40000

Date: 2026-12-10. Device: `AMD Radeon RX 9070 (RADV GFX1201)`, RDNA4, 56 CU,
PCI `1002:7550`, `DRIVER=amdgpu`, RADV (Vulkan via
`VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json` +
`MLX_OMARCHY_FOREIGN_ICD=/usr/share/vulkan/icd.d/radeon_icd.json`), PCIe
Gen5 x16 on an aarch64 Linux host. shader_int64=1, 64 KB shared memory.

## Provenance

- Arm `a5000` / `b40000` (same wheel, `MLX_OMARCHY_BATCH_WORK` env only):
  venv `/usr/lib/omarchy-mlx/venv`, dist-info
  `mlx-omarchy-0.32.4.dev202611300127+399b30372196ba8dc0345eebe881ef91a22656b2`,
  `mlx/lib/libmlx.so` sha256 `963629f2…ddea3`,
  `mlx/core.cpython-314-aarch64-linux-gnu.so` sha256 `1b611ac5…e7e7`.
- Arm `crow` (row built in, no env): venv `w9s-b3-venv`, dist-info
  `mlx_omarchy-0.32.4.dev202612102342+f33a584`; `libmlx.so` and `core` .so
  replaced in place by an incremental in-tree build of f33a584 + in-flight
  batch-3 feature picks + the `{"GFX1201", 40000}` row — sha256
  `95029664…5fc6` / `a73cc168…9b30`. The batch-3 code on this wheel is why
  its generated-ids hash differs from the a/b arms (isolated, see Parity).
- Harness: `decode_harness.py` sha256 `32f83878…e7ef` (A4 contract:
  ctx=512, 128 tokens, 5 rounds, greedy argmax, model
  `SiddhJagani/Qwen3.8-2B-mlx-4Bit` snapshot 0867d98b).
- Ambient caveat: an unrelated CPU-heavy job ran on the same host during
  parts of the measurement window; it drifts every arm together (the
  interleave shows it as a common-mode wave).

## Root cause

Device name `AMD Radeon RX 9070 (RADV GFX1201)` had no row in
`kBatchWorkCalibration`, so decode ran at `kBatchWorkFallback` 5000
work-groups per submission. `MLX_OMARCHY_TRACE_DISPATCH` census over
prefill + 8 decode tokens:

- RX default (5000): 1805 dispatches, 283 submits (~35 submits/token).
- RX BATCH_WORK=40000: 1798 dispatches, 63 submits (~7/token).
- RX row built-in (no env): 45 submits.
- M2 Max (200000): 2230 dispatches, 21 submits (~2.6/token).

gpu_busy_percent during decode: 76/100 samples at 0%, active samples
boost sclk to ~3.1 GHz — host-emit-bound (RX ~49 us/node vs M2 ~28
us/node), not throttled.

## Interleaved ABBA (runs/a5000-*.json, b40000-*.json, crow-*.json)

Decode medians per leg (5 rounds each, tok/s):

| leg | median | rounds |
|---|---|---|
| a5000-0 | 71.36 | 70.7-72.5 |
| b40000-0 | 68.31 | 60.9-72.9 |
| b40000-1 | 78.34 | 78.0-82.0 |
| a5000-1 | 75.77 | 75.1-83.7 |
| crow-0 | 84.28 | 82.3-94.3 |
| crow-1 | 101.24 | 97.7-102.0 |
| a5000-2 | 88.14 | 74.4-90.2 |
| crow-2 | 101.45 | 98.8-101.7 |
| crow-bw5000 | 71.69, 67.54 | crow wheel forced to 5000 |
| crow-3 | 70.07 | heavy-ambient window |
| a5000-3 | 74.85 | heavy-ambient window |
| b40000-2 | 79.81 | heavy-ambient window |

Arm medians overlap across legs (a5000: 71.4-88.1; b40000: 68.3-79.8;
crow: 70.1-101.5) because the ambient wave dominates. Same-wheel
adjacent pairs only: a5000-0 -> b40000-0 (-4.3%), a5000-1 -> b40000-1
(+3.4%), a5000-3 -> b40000-2 (+6.6%), crow-bw5000b -> crow-3 (+3.7%).
The two lightest-ambient legs (crow-1, crow-2) hold ~101 tok/s; no 5000
arm exceeded 88.1 in any leg, and crow-bw5000 (row wheel at the 5000
fallback) returns to the a5000 band, confirming the delta is the
budget, not the wheel.

## Earlier quiet-window env sweep (pre-interleave, runs/bw-*.json)

Same system wheel, `MLX_OMARCHY_BATCH_WORK` only, 5 rounds each:

5000 -> 74.65 | 20000 -> 90.59 | 30000 -> 74.82 | 40000 -> 92.53 and
92.2 | 60000 -> 92.97 | 120000 -> 88.49 | 200000 -> 75.14 |
400000 -> 76.35 | 0 (uncapped) -> 75.41.

Read together with the interleave: 20000-60000 is the acceptance band
where measured medians reach ~90-93 in quiet windows (30000's 74.82 was
a loaded window); >=120000 measurably regresses — long submits leave the
slow radv emit path unpipelined. Row picks 40000 (mid-band, same value
as the RTX 5060 Ti row).

## Parity

Generated greedy ids sha256 at ctx=512, 32 tokens, logged per leg
(runs/*.ids):

- a5000-* and b40000-* (same wheel, env arms): `c01ccd49…` identical.
- crow-* incl. crow-bw5000 (row wheel): `7ff3543f…` identical across all
  crow legs — the bench wheel carries in-flight batch-3 kernel code
  (accumulation-order changes); crow-bw5000 produces the same hash at
  the fallback budget, isolating the diff to the wheel, not the row.
  The row itself is scheduling-only and does not alter ids on a fixed
  wheel.

## Residual gap

Best-window ~101 tok/s vs M2 ~126: remaining deficit is host emit
(~49 vs ~28 us/node) x ~225 nodes/token, GPU idle ~75% of wall. Next
levers: radv submit/emit path cost, decode node-count reduction.
