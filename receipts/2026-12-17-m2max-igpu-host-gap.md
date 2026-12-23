# Apple M2 Max iGPU (G14C) host-gap profile — falsification receipt

P0 (m2-gpu idle debt): does the M2 Max integrated GPU carry a host-gap
bottleneck like the RX 9070's inter-submission idle debt?

## Answer: No. The M2 Max iGPU is GPU-bound; host-gap is 2.3% of step wall.

## Setup

- Host 14-inch M2 Max host, device "Apple M2 Max (G14C B1)" (Honeykrisp/asahi ICD),
  userspace only; the RX 9070 eGPU was never touched (asahi ICD pinned).
- Wheel mlx_omarchy 0.32.4.dev202612150413+68f22e753 (contains the merged
  #2431 fusion union short-circuit).
- Model nvythong/Qwen3.8-9B-Distill-mlx-4Bit (32 layers, hidden 4096),
  decode 64 tokens, prompt 11.
- `MLX_OMARCHY_DEVICE_INDEX=0 VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json
  MLX_OMARCHY_STEP_TIMELINE=/tmp/m2-igpu-host-gap-steps.ndjson bench_decode.py
  --model nvythong/Qwen3.8-9B-Distill-mlx-4Bit --prompt Hello --tokens 64`

## Numbers (39 recorded steps, 262,146 events)

- decode 48.00 tok/s (20.8 ms/token), prefill 48.14 tok/s
- step wall 830.0 ms over 39 steps = 21.28 ms/step
- host-side work (all non-wait kinds): 323.2 ms over 39 steps = 8.29 ms/step, overlapped
- inter-submission host gap: 21.28 − 20.8 = 0.5 ms/step = 2.3% of wall

Top sync waits are timeline_wait 682.0 ms and event_wait 664.8 ms — the host
waits on the GPU. fusion_check averages 0.62 us/node over 50,451 nodes (the
merged #2431 union short-circuit working; ~3.5 us before it).

## Cross-check of the measured-best defaults for this shape

- QMM prefill: G14C already takes the 128-row SG8 K=64 tile (9B prefill grid
  fills the part at 38 cores); the rows128/rows64/rows32 ladder defaults match
  receipts/2026-12-08-g13g-rows128-short-m.md and the G14C rows in
  qmm_prefill_select.h:193-205.
- Maskless prefill mode 1 is G14C default (device.h:851).
- decode: 48.6 tok/s over 7 tokens, 20.6 ms/token.

## Conclusion

No host-gap lever exists on the M2 Max iGPU; both hosts profiled today (B60
3.5%, M2 iGPU 2.3%) refute the RX 9070 idle-debt pattern. Prefill equal to
decode tok/s is the interesting kernel-side signal for a future QMM shader
effort, but no default-ON 0-ULP host or tile lever measured above 1.5% here,
so no speedup PR is filed from this pass.
