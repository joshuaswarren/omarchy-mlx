# Intel Arc Pro B60 (BMG G21) host-gap profile — falsification receipt

JOSHUA #12799/#9443 P0: does the B60 suffer the same inter-submission host-gap
bottleneck found on the RX 9070 (16.2 s of 19.9 s idle across 2,144 submissions)?

## Answer: No. The B60 is GPU-bound; host-gap is 3.5% of step wall.

## Setup

- Host jw16mbp1-linux, device `0001:05:00.0` `Intel(R) Arc(tm) Pro B60
  Graphics (BMG G21)`, Mesa ANV (`intel_icd.json`), userspace only.
- Wheel mlx_omarchy 0.32.4.dev202612170429+9fe37e0c0 (release build;
  GPU dispatch profiling is compile-time gated, so this receipt uses the
  always-on step-timeline counters).
- Model SiddhJagani/Qwen3.8-2B-mlx-4Bit, decode 64 tokens, prompt 11.
- `MLX_OMARCHY_ALLOW_NON_APPLE=1 VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/intel_icd.json
  MLX_OMARCHY_STEP_TIMELINE=/tmp/w7b-b60-steps.ndjson bench_decode.py
  --model SiddhJagani/Qwen3.8-2B-mlx-4Bit --prompt Hello --tokens 64`

## Numbers (one run, 32 recorded steps, ring dropped 325,703 of 913,550 events)

- decode 44.32 tok/s, 22.4 ms/token, prefill 96.5 tok/s
- generated ids sha256_16 `f8d5975ba7e0dd9d` (matches the same model on the
  M1 Max G13C and the RX 9070 — 0-ULP across three vendors)
- step wall 743.3 ms over 32 steps = 23.23 ms/step
- host-side work (all non-wait kinds): 548.5 ms total = 17.14 ms/step,
  overlapped with GPU execution
- inter-submission host gap: 23.23 − 22.4 = 0.83 ms/step = 3.5% of wall

Top host items (total over 32 steps): desc_write 149.3 ms, wave_emit 161.3 ms,
tape_iter 61.1 ms, eval_node 51.8 ms. Top sync waits are timeline_wait 473.8 ms
and event_wait 455.7 ms — i.e. the host waits on the GPU, not the reverse.

## Conclusion

The RX 9070's idle-debt pattern does not reproduce on B60. No host-gap lever
exists here worth a patch; the next B60 lever would be a GPU-kernel change
(describe/QMM prefill shader), which is out of scope for this falsification.
No speedup PR is filed: no measured >1.5% win exists to claim.
