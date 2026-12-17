# Arc Pro B60 (BMG G21) prefill: GDN prefill scan in 16-lane subgroups with hoisted products, bit-identical, +13.0% at N=512 and +13.8% at N=2048

Prefill of Qwen3.8-9B-4Bit on the Intel Arc Pro B60, on top of the big-tile change (#2542): **+13.03% at
N=512 (791.16 -> 894.23 tok/s) and +13.84% at N=2048 (1095.57 -> 1247.15 tok/s)** in a strict interleaved
ABBA (1 warmup + B A A B x3 = 13 legs per N), one release wheel built from the PR's head (installed
`libmlx.so` checked by hash against the wheel), `ids_sha256_16` identical on all 24 timed legs and both warmups (`4938cba0a457972c` at N=512, `c3f56a0529a0f6fa` at N=2048), device
`Intel(R) Arc(tm) Pro B60 Graphics (BMG G21)` on every leg. Gate: default-ON at >= +3.0%. Arm B is the
previous build of the same kernel, kept as a fallback (`MLX_OMARCHY_GDN_PREFILL_LEGACY=1`).

## Profile first (diagnostics wheel, not valid for timing)

After #2542 the number one prefill kernel was `GatedDeltaPrefillBF16` (the generic scalar chunked two-pass
scan, `shaders/gated_delta_prefill.comp`): 21% of GPU time at N=2048, chunk 1024. Pass 0 (prefix scan, grid
128x1, one workgroup per 32 Dv rows) is a serial latency-bound chain over 1024 tokens: 5.9 ms per dispatch.
Pass 1 (grid 128x16) replays chunks in parallel: 3.3 ms. The dot products over Dk must keep their
sequential f32 order to stay 0-ULP, so the chains cannot be reassociated.

## Two changes, both needed

1. **Hoisted products.** The per-element products of the two dot chains (`state*g`, `(state*g)*k`, `state*q`)
   do not depend on the chain, yet each lane formed them inside its divergent chain stage. They are now
   formed once, across all lanes, before the stages, which only add. The chain order and every rounding are
   unchanged. The previous form stays under `-DLEGACY_PRODUCTS` (its SPIR-V is the same as the old shader).
2. **16-lane subgroups.** The backend pins `requiredSubgroupSize` to the device's reported size (32 on this
   device) for every pipeline. With 32-lane subgroups the hoisted form is no faster (below). Unpinned, the
   driver runs it in 16-lane subgroups, which is where the speedup is. The chain hand-off stays inside
   groups of 4 lanes (`LANES = 4`), so the kernel is exact at any subgroup size >= 4. `compute.cpp` now pins
   `GatedDeltaPrefillBF16` to 16 where the device admits a 16-lane pin and otherwise keeps the global pin.
   The legacy build stays on the global pin (it is slower at 16: 15.1 ms vs 9.3 ms).

Erratum on the way here: the first wheel built with change 1 alone showed no end-to-end gain (N=2048
1095.36 vs 1095.32 tok/s) although the raw bench showed 1.8x. The raw bench lets the driver choose the
subgroup size; the backend does not. Diagnostics-wheel per-dispatch times with change 1 alone, pinned at 32:
pass 0 5.4 ms vs 5.9 ms, pass 1 3.8 ms vs 3.3 ms. Pinning the bench's pipelines like the backend did
(`GDN_SG=32` below) reproduced it.

## Raw kernel bench (captured model inputs)

`capture_gdn_inputs.py` dumps real `gated_delta_update` prefill inputs from the model run (bf16 q/k/v/beta,
f32 g and state; layer 0 chunk of 1024 tokens, and a second-chunk layer with nonzero state, 1008 tokens).
`run_gdn_bench.sh` + `gdn_prefill_bench.c` run the previous and hoisted SPIR-V through raw Vulkan on those
inputs and compare snapshots, bf16 outputs and terminal state bit for bit. Times (us), Hv=32, `gdn-bench.log`:

| inputs | pin | previous: pass 0 / pass 1 / total | hoisted: pass 0 / pass 1 / total |
|---|---|---|---|
| T=1024 | 32 | 5695 / 3622 / 9317 | 5217 / 4090 / 9307 |
| T=1024 | 16 | 7770 / 7287 / 15057 | 2518 / 2661 / 5179 |
| T=1008, nonzero state | 32 | 5642 / 3548 / 9190 | 5141 / 4002 / 9143 |
| T=1008, nonzero state | 16 | 7664 / 7163 / 14827 | 2486 / 2619 / 5105 |

Every row: `bit-identical`, 0 mismatches in snapshots, outputs and terminal state. The `unpinned` runs in the
log (driver choice) give the same numbers as the 32 pin for the previous build and the 16 pin for the
hoisted one. Earlier synthetic-input runs (random data) covered scalar and per-Dk decay, masked and f32 g,
T in {65, 1000, 1023, 1024, 2048}, Hv in {16, 32, 48}: all bit-identical.

Through the backend (`gdn_direct.py`, `mx.fast.gated_delta_update` on the same captured inputs, release
wheel, `direct.log`): 9.63 ms -> 5.34 ms and 9.35 ms -> 5.25 ms, identical output hash in each pair.

## Strict ABBA (`abba.sh`, `pf-abba.log`)

| N | B (previous, tok/s median of 6) | A (new, median of 6) | delta | ids |
|---|---|---|---|---|
| 512 | 791.16 | 894.23 | +13.03% | identical, 12 legs + warmup |
| 2048 | 1095.57 | 1247.15 | +13.84% | identical, 12 legs + warmup |

Leg 6 of N=2048 (arm A) read 1184.70 tok/s against 1245 to 1250 for the other A legs; the median is not
affected. The other 5 A legs span 1245.52 to 1250.59.

## Caveats

- Only Qwen3.8-9B-4Bit was measured end to end. Other GDN models take the same scan with the same pin.
- The pin applies only where the device admits a 16-lane pin; elsewhere (native 32 or 64 only, no size
  control) behaviour is unchanged.
- `MLX_OMARCHY_GDN_PREFILL_LEGACY=1` restores the previous kernel and the global pin.
- The 16-lane pin was derived from this device's driver behaviour (unpinned choice); other drivers are
  untested.
- Further headroom: pass 1 (2.6 ms per call) depends only on its own head's pass 0, so the two dispatches
  could overlap; not attempted here.
