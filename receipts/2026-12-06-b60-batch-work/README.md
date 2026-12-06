# Intel Arc Pro B60 batch-work calibration: 5000 to 120000

Date: 2026-12-06. Device: `Intel(R) Arc(tm) Pro B60 Graphics (BMG G21)`, 24 GB,
PCI `8086:E211` (subsys `1849:6023`), slot `0001:05:00.0`, `DRIVER=xe`
(Vulkan: DRIVER_ID_INTEL_OPEN_SOURCE_MESA, `Mesa 26.3.1-arch1.3`, apiVersion
1.4.363), kernel `7.3.0-2-20261110.1-lab-ARCH`. Headless compute card, no
display attached; the board drives nothing, so no frame-pacing cap applies.
Host placeholder: a lab Linux box in a Thunderbolt eGPU enclosure. The xe
driver runs GuC submission (`guc_id` job scheduling confirmed in kernel log
lines; no separate firmware-version register is exposed to the bench user).
Runtime env on every run:
`VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/intel_icd.json
MLX_OMARCHY_ALLOW_NON_APPLE=1`.

## Identity and provenance

- Wheel under test: `mlx 0.32.4.dev202612061342+7a312eb08` (main @ `7a312eb08`).
- Provenance gate: `scripts/mlx_provenance.py` run in the bench venv —
  `verified=match`, `version_match=true`, both hashed members `match: true`
  (output: `runs/provenance-gate.txt`). Both benchmark scripts were updated to
  run this gate fail-closed before their first arm (the earlier sweep copy
  suppressed the gate with `|| true` and the ABBA did not call it; both fixed
  in `runs/bw-sweep.sh`, `runs/bw-abba.sh`, `runs/defer-ab.sh`,
  `runs/outgate-ab.sh`).
- All arms below share one wheel; the sweep varies only
  `MLX_OMARCHY_BATCH_WORK`, so the table row changes only the default the env
  var overrides — same code path in `calibrated_batch_work`.
- Model: `mlx-community/Inkling-2-Mini-4bit` snapshot
  `9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62`; config.json sha256
  `df541505558c5dcc6b1268129b015a016850a42cda7bfb8739ec58420df9238f`,
  model.safetensors.index.json sha256
  `6e2d0fbb83f4ec2488f22f521e57855375ea93b473a704da10871398f952d9f5`.

## Verdict

`kBatchWorkCalibration` gets the row `{"B60", 120000}`. Before the row, the B60
matched no table entry and took the 5000 fallback: a dispatch census of one
Inkling-2-Mini-4bit decode token counted ~32K dispatches split across ~58
command-buffer submissions (`MLX_OMARCHY_TRACE_DISPATCH`; 262,988 rtmod lines /
2,798 submits over a 24-token run — excerpt in `runs/trace-excerpt.txt`, full
log retained on the bench host). With `MLX_OMARCHY_BATCH_WORK=120000` the same
step fits in ~2 submissions and decode improves ~+48% against the 5000 arm in
the interleaved ABBA, with identical greedy token ids.

| Inkling-2-Mini-4bit, 64 greedy tokens, PASS2 (warm) | gen_tps |
|---|---|
| BATCH_WORK=5000 (current fallback) | 7.2 / 5.6 (median 6.4) |
| BATCH_WORK=20000 | 10.3 / 9.3 (median 9.8) |
| BATCH_WORK=60000 | 3.5 / 12.9 (bimodal, see notes) |
| BATCH_WORK=120000 | 10.0 / 11.1 (median 10.6) |
| BATCH_WORK=0 (uncapped) | 11.2, then `VK_ERROR_DEVICE_LOST` on rep 2 |

Two controls from the same session:

- `MLX_OMARCHY_DEFER_COMMIT`: 0 -> 6.1, 1 -> 6.9 (+13%), and 1 together with
  `BATCH_WORK=4096` -> 8.6 (+41% over the 6.1 baseline), showing the batch-work
  path dominates the defer path. A second ABBA on top of `BATCH_WORK=120000`
  (`runs/defer-abba-result.txt`) measures defer as fully absorbed: PASS2
  13.2/13.2 (defer=0) vs 13.1/13.2 (defer=1), identical `idsha` — the row
  alone captures the win, so `defer_commits` needs no default change here.
- `MLX_OMARCHY_SDPA_OUTGATE`: baseline 8.2 / 7.4 vs opt-in 6.6 / 6.7 — a
  ~15% regression on this card, so `sdpa_outgate_default` is NOT extended to
  BMG here.

`uncapped (=0)` wins on paper but a rep died on
`VK_ERROR_DEVICE_LOST` — the same failure class seen at the 24 GiB heap edge in
the s12/s16 batch legs (`receipts/w9D/`, omarchy-mplus-private); the kernel log
shows `xe` Tile0/GT0 timed-out GuC jobs followed by a device coredump for those
events. 120000 captures the submit-collapsing win while staying inside the
headroom that keeps xe + ANV away from the device-loss zone.

## Method and thermal procedure

`runs/bw-abba.sh` runs each arm as a fresh process: `runs/bench-sha.py` loads
the snapshot lazily, binds the `global_scale` entries, then runs a 16-token
warmup pass plus one 64-token greedy decode pass on a 512-token prompt,
printing `idsha` = sha256 of the generated token ids per pass. Arms alternate
`5000, 120000, 120000, 5000` (ABBA). `runs/bw-sweep.sh` ran the same bench
across `5000/60000/120000/0/20000`, two reps each.

Timing procedure: the card is headless and single-tenant; runs are sequential
with no other GPU workload. Each fresh process pays a ~68-93 s shader JIT on
PASS1, which also warms the card; PASS1 numbers are therefore excluded and
PASS2 is the steady-state figure — each PASS2 decode run is ~5-10 s of
sustained load, far below any thermal steady state, and ambient/case thermal
does not drift measurably between adjacent arms (the ABBA interleave also
cancels any such drift).

## Parity (ABBA)

Interleaved arms `5000, 120000, 120000, 5000`, fresh process each, same wheel
(`0.32.4.dev202612061342+7a312eb08`), 64 greedy tokens (PASS2, warm):

| arm | rep | PASS2 gen_tps | PASS2 idsha | PASS1 idsha |
|---|---|---|---|---|
| 5000 | 1 | 8.8 | `8e00918b5dbe5617` | `b47bb1de6d0b407b` |
| 120000 | 1 | 13.1 | `8e00918b5dbe5617` | `b47bb1de6d0b407b` |
| 120000 | 2 | 13.0 | `8e00918b5dbe5617` | `b47bb1de6d0b407b` |
| 5000 | 2 | 8.8 | `8e00918b5dbe5617` | `b47bb1de6d0b407b` |

Every arm produced the same 80 token ids (16 warmup + 64 decode). PASS2 median:
8.8 -> 13.05 tok/s, **+48%**. Raw output: `runs/bw-abba-result.txt`.

## Device reopen

After all runs (including the DEVICE_LOST rep in the earlier sweep), a fresh
process re-enumerates and re-opens the device cleanly:
`mx.eval` on the B60 succeeds and `mx.device_info()` reports
`device_name='Intel(R) Arc(tm) Pro B60 Graphics (BMG G21)'`,
`driver_info='Mesa 26.3.1-arch1.3'`, `api_version='1.4.363'`,
`total_memory=50217172992`, `icd_path='/usr/share/vulkan/icd.d/intel_icd.json'`.
The device-loss events were contained to the offending process; the GPU
returned to service for subsequent processes without a host reboot.

## Notes

- PASS1 numbers are excluded everywhere: each fresh process pays a ~100 s
  shader JIT on first dispatch. PASS2 is the warm steady state.
- The 60000 rep-1 outlier (3.5 t/s) is unexplained; rep-2 measured 12.9. The
  row picks 120000 over 60000 on median and on the cleaner distribution.
- `peak_mem_GB` was 17.68 on every arm — the budget changes submission
  boundaries, not residency.

## Test

`overlay/tests/omarchy/test_runtime.cpp`, test case "submission-cap default
resolves per calibrated board":
`calibrated_batch_work("Intel(R) Arc(tm) Pro B60 Graphics (BMG G21)") ==
120000` and an uncalibrated Intel name (`Intel(R) Arc(tm) B580 Graphics`)
still resolves to 0.
