# Intel Arc Pro B60 batch-work calibration: 5000 to 120000

Date: 2026-12-06. Device: `Intel(R) Arc(tm) Pro B60 Graphics (BMG G21)` (24 GB,
DRIVER_ID_INTEL_OPEN_SOURCE_MESA) on kernel `7.3.0-2-20261110.1-lab-ARCH`, `xe`
driver bound, headless compute card, no display attached. Host placeholder: a
lab Linux box (Thunderbolt eGPU enclosure). Runtime env on every run:
`VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/intel_icd.json
MLX_OMARCHY_ALLOW_NON_APPLE=1`. One venv, wheel
`0.32.4.dev202612061342+7a312eb08`; the sweep varies only
`MLX_OMARCHY_BATCH_WORK`, so both sides run the same binary and the table row
only changes the default the env var overrides.

## Verdict

`kBatchWorkCalibration` gets the row `{"B60", 120000}`. Before the row, the B60
matched no table entry and took the 5000 fallback: a dispatch census of one
Inkling-2-Mini-4bit decode token counted ~32K dispatches split across ~58
command-buffer submissions. With `MLX_OMARCHY_BATCH_WORK=120000` the same step
fits in ~2 submissions and decode improves ~+65% against the 5000 median, with
identical greedy token ids (ABBA below).

| Inkling-2-Mini-4bit, 64 greedy tokens, PASS2 (warm) | gen_tps |
|---|---|
| BATCH_WORK=5000 (current fallback) | 7.2 / 5.6 (median 6.4) |
| BATCH_WORK=20000 | 10.3 / 9.3 (median 9.8) |
| BATCH_WORK=60000 | 3.5 / 12.9 (bimodal, see note) |
| BATCH_WORK=120000 | 10.0 / 11.1 (median 10.6) |
| BATCH_WORK=0 (uncapped) | 11.2, then `VK_ERROR_DEVICE_LOST` on rep 2 |

Two controls from the same session:

- `MLX_OMARCHY_DEFER_COMMIT`: 0 -> 6.1, 1 -> 6.9 (+13%), and 1 together with
  `BATCH_WORK=4096` -> 8.6 (+41% over the 6.1 baseline), showing the batch-work
  path dominates the defer path.
- `MLX_OMARCHY_SDPA_OUTGATE`: baseline 8.2 / 7.4 vs opt-in 6.6 / 6.7 — a
  ~15% regression on this card, so `sdpa_outgate_default` is NOT extended to
  BMG here.

`uncapped (=0)` wins on paper but a rep died on
`VK_ERROR_DEVICE_LOST` — the same failure class seen at the 24 GiB heap edge in
the s12/s16 batch legs (`receipts/w9D/`, omarchy-mplus-private). 120000 captures
the submit-collapsing win while staying inside the heap headroom that keeps
xe+intel Vulkan away from the device-loss zone.

## Method

`runs/bw-abba.sh` runs each arm as a fresh process: `bench-sha.py` loads
`mlx-community/Inkling-2-Mini-4bit` snapshot
`9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62` (config.json sha256
`df541505558c5dcc…`, index sha256 `6e2d0fbb83f4…`), binds the
`global_scale` entries, then runs a 16-token warmup pass plus one 64-token
greedy decode pass on a 512-token prompt, printing `idsha` = sha256 of the
generated token ids per pass. Arms alternate `5000, 120000, 120000, 5000`
(ABBA). The earlier `bw-sweep.sh` ran the same bench across
`5000/60000/120000/0/20000`, two reps each.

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

## Notes

- PASS1 numbers are excluded everywhere: each fresh process pays a ~100 s
  shader JIT on first dispatch. PASS2 is the warm steady state.
- The 60000 rep-1 outlier (3.5 t/s) is unexplained; rep-2 measured 12.9. The
  row picks 120000 over 60000 on median and on the cleaner distribution.
- `peak_mem_GB` was 17.68 on every arm — the budget changes submission
  boundaries, not residency.
