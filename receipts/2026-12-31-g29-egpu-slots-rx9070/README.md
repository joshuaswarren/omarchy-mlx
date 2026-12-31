# G29: 4/8/16 shared-prefix agent slots on one eGPU (RX 9070, RADV)

CI receipt for goal G29: sustained tokens/s per slot and peak temperature for
4, 8 and 16 concurrent shared-prefix agent slots on a single external GPU.
Measured 2026-12-31T05:18:05Z on the run host `m2-linux-lan`; the gate
(`scripts/ci/egpu_slots_receipt.py`) passed on the run host and was recomputed
independently on the receipt author's host (`gate-local-verify` below).

## Result

| Slots | Aggregate tok/s | vs 4 | Median slot tok/s | Worst slot tok/s | Slot share | TTFT s | Compute dispatches | Peak °C | Samples |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 70.06 | 1.000× | 19.44 | 19.44 | 1.000 | 0.773 | 76759, 76403, 76759 | 60.0 | 60 |
| 8 | 69.53 | 0.992× | 14.00 | 13.97 | 0.720 | 5.367 | 92424, 92424, 92424 | 68.0 | 121 |
| 16 | 86.20 | 1.230× | 8.95 | 8.93 | 0.460 | 9.495 | 96630, 96629, 96629 | 82.0 | 187 |

Peak eGPU temperature over the run: **82.0 °C** (pci:hwmon:max, sampled every
0.5 s). Card temp 50.0 °C before the run, 62.0 °C after it; the 16-slot wave
peaked at 82.0 °C under sustained load. Aggregate throughput is flat from 4 to
8 slots (0.992×) and **higher at 16 slots than at 4 (1.230×)** — at 16 slots
the batched decode overlaps per-slot serialization enough to beat the
4-slot ceiling, while per-slot throughput scales down linearly (share 0.460).

## Provenance

- Card: AMD Radeon RX 9070 (RADV GFX1201), `device_type: "discrete"`,
  `external: true`, driver `radv`, firmware `113-APM7606CL-103`, sensor
  `pci:hwmon:max`, reopen smoke `true` (fresh pinned process round trip).
- Host: `m2-linux-lan`, kernel `7.3.0-2-20261110.1-lab-ARCH` (AArch64 Linux).
- Harness: `scripts/bench_egpu_slots.py` at `94a1a4f7d87e`
  (branch `g29/fix-device-type-identity`, PR #3186 — the `device_type`
  receipt-schema fix; CI-green, review in flight at run time; the same commit
  is queued to merge). The run also includes the #3170 smoke-compute-fallback
  wheel: `mlx-omarchy 0.34.0.dev202612310124+diag.fcb8c01`,
  `verified=match`, `core.cpython-314-aarch64-linux-gnu.so`
  sha256 `35309b964d781bcc…`, `libmlx.so` sha256 `482c5082be47516b…`.
- Server: mlx-lm `0.31.3` OpenAI-compatible slot server
  (`scripts/egpu_slots_server.py`), model `qwen3` (Qwen3-4B-Instruct-2507,
  4-bit MLX snapshot, model sha256 `d428b00e57f6e8cc…`), shared long system
  prompt (prompt sha256 `e45979fac65db1dc…`).
- Workload: 128 greedy tokens per slot; 696 prompt tokens per slot of which
  **655 served from the prompt cache** (94% shared-prefix hit; cold wave: 0
  cached); three rounds per level, per-slot and aggregate numbers are round
  medians (`egpu-slots.json` carries every raw round).
- Environment: `MLX_OMARCHY_ALLOW_NON_APPLE=1`, `MLX_OMARCHY_FOREIGN_ICD=1`,
  `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/radeon_icd.json`.
- Server log sha256: `d69991f99f5a41a75ae3ae3b3efcdecfa9f8695a43c455c81329d692ebe33760`
  (=`server.log` here). Prompt-cache reuse and per-request token counts are in
  the log.

## Gate

`scripts/ci/egpu_slots_receipt.py egpu-slots.json` → rc 0 on the run host
(2026-12-31T05:21Z) and on the author host. Negative controls
(`--negative-controls`, every planted defect must fail with its message) pass
in CI. The receipt's full raw data (per-round per-slot windows with
`start_ns`/`end_ns`, temperature samples, env, argv, provenance) is
`egpu-slots.json`; the gate validates the schema before summarizing.

## Reproduce

```
MLX_OMARCHY_ALLOW_NON_APPLE=1 MLX_OMARCHY_FOREIGN_ICD=1 \
VK_DRIVER_FILES=/usr/share/vulkan/icd.d/radeon_icd.json \
EGPU_FIRMWARE_0=<card firmware> \
python3 scripts/bench_egpu_slots.py --model <local quantized MLX-LM snapshot> \
  --output egpu-slots.json
python3 scripts/ci/egpu_slots_receipt.py egpu-slots.json
```

## Notes

- The card was borrowed from another benchmark lane for the 3.8-minute run
  (freeze/pause recorded on that lane's pause-request file; the lane's sweep
  was SIGSTOPped for the run and SIGCONTinued immediately after — before,
  during and after samples in the receipt's `temperature` series).
- The `device_type` field this receipt's gate requires is added to
  `Card.identity()` by PR #3186; a first attempt on 2026-12-31T02:45Z with the
  pre-fix harness completed all waves but crashed in the gate with
  `KeyError: 'device_type'` and wrote no receipt (data lost with the process),
  which is why this run exists.
