# B60 large-GRF (256-GRF) qmm experiment: no control exists; the alternative compiler is 2.7x slower

Receipt only, no code change. Falsifies the last open register-pressure lever for the Q4 prefill
qmm on the Arc Pro B60 (Xe2, BMG G21).

## What was asked

The Q4 prefill qmm (`QmmPrefillIntelBF16T256`, 53-61% of busy time) runs with the full 128-GRF
register file and no spare room for more accumulators (spill census in
`receipts/2026-12-17-b60-prefill-xray/`). A compile in Xe2 "large GRF" mode (256 GRF per thread,
half the threads per EU) would be the way to buy accumulators.

## Findings

1. **The driver here has no large-GRF control.** Driver: Mesa 26.3.1 `vulkan-intel`, which compiles
   compute shaders with the new Jay backend (default). The binary's option strings were read
   (`strings` on `libvulkan_intel.so`):
   - `JAY_DEBUG` flags: `noopt`, `printdemand`, `spill`, `sync`, `noacc`, `nosched`, `strict`.
     All of them degrade or instrument the compile; none selects a register-file size.
   - Switches that mention Jay: `anv_disable_jay` (falls back to the brw backend) and `INTEL_JAY`
     (its option strings read "Use jay for <stage>"; `INTEL_JAY=0` changed nothing in the probe).
   - No string for "large GRF", "grf mode" or a 256-register allocation in the Jay path.
   - I know of no Vulkan per-pipeline register-file hint; none is in this driver's option list.
   So there is nothing a mlx-omarchy dispatch can request, and nothing to make default-ON.
2. **Jay vs the brw fallback.** `which_switch_disables_jay.sh` shows two ways to turn Jay off:
   `anv_disable_jay=true` and `INTEL_DEBUG=no-jay` (0 Jay dumps, NIR + brw dumps instead);
   `INTEL_JAY=0` does nothing. Running the full Qwen3-4B-4bit prefill at N=2048 with brw
   (`jay_vs_brw_abba.sh`: 1 warmup per arm, then B A A B x3; A = Jay default, B = brw, each arm
   with its own Mesa shader cache directory):

   | | prefill tok/s, 6 legs sorted | median |
   |---|---|---|
   | A (Jay, default) | 894.8, 1212.5, 2229.5, 2230.2, 2233.7, 2239.9 | 2229.9 |
   | B (brw) | 558.1, 564.3, 755.6, 925.9, 927.0, 928.0 | 840.8 |

   Median A is 2.65x B. `ids_sha256_16` is `e6502041557613ef` on every leg of both arms, so the
   two compilers produce bit-identical output; Jay is simply faster. Not a candidate.
3. **Two legs are outliers and the shared-cache run is contaminated.** The first ABBA
   (`abba-shared-cache-contaminated.log`, default shared cache) shows A legs at ~950 tok/s
   after a B leg: the on-disk cache can serve the other compiler's binaries, so that run
   is not used. The rerun with per-arm cache directories still has two A legs below 1300 tok/s
   (894.8 and 1212.5) and a wide spread in B (558 to 928); the host had a co-tenant, so the
   outliers are disclosed and the medians are used. The direction and size of the Jay-vs-brw gap
   do not depend on them (every Jay leg except the two outliers is 2.4x the best brw leg).

## Closed by this receipt

| Lever | Status |
|---|---|
| 256-GRF (large-GRF) compile of the qmm tile | no control in this ANV/Jay build; nothing to build |
| Switch to the brw backend | bit-identical, 2.65x slower (median) |
| Jay scheduler/accumulator toggles (`nosched`, `noacc`) | only turn optimizations off; not tried as candidates |

Other register-pressure routes are already closed: spill is uniform-register only and sits
before the hot loop; extra accumulators spill (`receipts/2026-12-17-b60-prefill-xray/`,
#2569, #2570).

## Next bottleneck

Same as the 9B prefill profile (`receipts/2026-12-18-b60-9b-prefill-profile/`): after the qmm
(61% of busy at N=2048) and the GDN scan (10.5%), no kernel family exceeds 3.4% and no single
(kernel, shape) group carries more than 0.7% as excess over a 456 GB/s model. A default-ON
>=3% change needs a different shape of work (a fused prefill attention primitive, or a
checkpoint with a different mix such as the MoE Qwen4-35B-A3B, not present on this host).

## Environment

Arc Pro B60 (BMG G21), Mesa 26.3.1 vulkan-intel, Qwen3-4B-4bit, N=2048, `MLX_DISABLE_COMPILE=1`,
patched mlx-lm (1024-token chunking, 16-row tail alignment), GPU lock held per leg.
Files: `which_switch_disables_jay.sh` + `jt.py` (switch probe), `jay_vs_brw_abba.sh` (ABBA driver),
the two ABBA logs.
