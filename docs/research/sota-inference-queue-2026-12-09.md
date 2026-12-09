# SOTA Inference Queue — Top 15 actionable across our five targets (2026-12-09)

Mined from `~/src/inference-optimization` (798 techniques, 214 dead ends). Ranked by expected tok/s win × fit to our current measured bottlenecks × effort. Each entry: the corpus technique file, where it lands in our repos, the expected win, the effort. Numbers marked *corpus* are the file's own measured results; ours are estimates to verify by A/B.

## 1. Hand-unrolled strided vocab loops with batched loads — the decode logits tail
- Corpus: `techniques/low-level-gpu/unrolled-strided-vocab-loops-batched-loads.md`
- Target: `omarchy-mlx` sampling/argmax kernel (`overlay/mlx/backend/omarchy/shaders/`), NVIDIA GB10/5060 Ti first, then the Vulkan ports.
- Expected: *corpus* recovers a 4-way unroll LLVM drops on inline-PTX vocab scans on sm_120a with 248k-entry vocabularies; our 5060 Ti decode tail shows the same one-load-per-round-trip class.
- Effort: small (a strided-load helper + bit-exactness check vs the current argmax).

## 2. Little's-law bytes-in-flight weight streaming — the decode bandwidth wall
- Corpus: `techniques/low-level-gpu/littles-law-bytes-in-flight-weight-streaming.md`
- Target: `omarchy-mlx` GDN/QMM decode kernels on G13C/G14C Vulkan; the B60 Xe2 and RX 9070 the same.
- Expected: *corpus* ties decode tok/s to bytes-in-flight per SM; our post-#1830 trace shows the decode side bandwidth-bound — the fix is load-depth, not more threads. Estimate +5-15% decode on G13C if the current kernel under-fills.
- Effort: medium (profile bytes-in-flight, restructure the load schedule).

## 3. CPU/GPU split of RAM-resident experts — the UMA MoE decode lever
- Corpus: `techniques/moe/cpu-gpu-split-of-ram-resident-experts.md`
- Target: `omarchy-mlx` MoE decode on G13C 64 GB UMA (Qwen4-35B-A3B); the formula share = L/(L+kR) picks the split.
- Expected: *corpus* measures the split beating copy-to-GPU at batch 1 on mapped-memory hosts; our 35B UMA case (weights already in host RAM, GPU touching the same DDR) is the ideal fit — no PCIe to pay.
- Effort: medium (the expert-placement policy + the CPU VNNI GEMV path).

## 4. Adaptive GPU expert cache — the B60's 24 GB MoE home
- Corpus: `techniques/moe/adaptive-gpu-expert-cache.md`
- Target: `omarchy-mlx` + `mesa-1` neutral; Arc Pro B60 (24 GB) serving Qwen4-35B-A3B.
- Expected: keeps the hot expert set resident, streams the tail; *corpus* class = the ds4-vram-lru family measured wins when the working set exceeds VRAM. The B60's 24 GB vs the 35B's expert volume is exactly that case.
- Effort: medium.

## 5. Compile-time shape specialization — extend the m2v AOT pinning to the slow paths
- Corpus: `techniques/low-level-gpu/compile-time-shape-specialization.md`
- Target: `omarchy-mlx` `m2v_aot/` — we already pin shapes for the verified modules; the win is specializing the NEXT tier (the remaining dispatch-heavy non-AOT decode ops).
- Expected: *corpus* shows pinned shapes removing predication and index math; our #1995-#1996 rounds proved the AOT modules bit-exact — the same pipeline applied to the top dispatch-count ops.
- Effort: medium (one module per shape, the harness exists).

## 6. Per-block partials instead of contended atomics — the MoE router on Vulkan
- Corpus: `techniques/low-level-gpu/per-block-partials-instead-of-contended-atomics.md`
- Target: `omarchy-mlx` router/topk shaders (G13C/G14C; the RX 9070 Strata path too).
- Expected: *corpus* shows contended shared atomics serializing router reductions; our w7S's moe_red8 lever is the same family — the partials form removes the contention.
- Effort: small-medium.

## 7. Fused router→topk→dispatch chain — kill three dispatches per MoE layer
- Corpus: `techniques/moe/fused-router-topk-publish.md` + `fused-moe-routing-dispatch-chain.md`
- Target: `omarchy-mlx` MoE prefill on the RX 9070 and G13C.
- Expected: *corpus* folds routing+dispatch into one kernel, cutting launch overhead and intermediate traffic; our prefill traces show 3 separate kernels in the chain.
- Effort: medium.

## 8. Vector-width global accesses — the B60 Xe2 and RDNA load width
- Corpus: `techniques/low-level-gpu/vector-width-global-accesses.md`
- Target: `mesa-1` (the Xe2 IR lowering) + `omarchy-mlx` shaders on the RX 9070.
- Expected: *corpus* shows scalar loads wasting sectors on quantized weight rows; both our eGPU targets sit at sector-efficiency < 80% in the recent traces.
- Effort: small per kernel (the load-helper swap).

## 9. Launch-bounds register-cap occupancy — finish the GDN decode occupancy work
- Corpus: `techniques/low-level-gpu/launch-bounds-register-cap-occupancy.md`
- Target: `omarchy-mlx` `gated_delta_decode.comp` — the #1982 ROWS halving (32→16) was this lever's first move; the register cap finishes it.
- Expected: the halving bought occupancy headroom; the cap converts it into concurrent workgroups. Estimate +5-10% GDN decode on G13C.
- Effort: small (one launch-bounds + the coverage test re-run).

## 10. Draft-cost-model speculative decoding — tune the MTP draft length per host
- Corpus: `techniques/speculative/cost-model-per-step-draft-length.md` (+ `dflash-block-diffusion-drafter.md` for the B60)
- Target: `omarchy-mlx` + the serving stack; the oQ4e-mtp Qwen4-35B on every GPU target.
- Expected: *corpus* shows a per-host cost model beating a fixed draft length; our MTP acceptance varies by GPU class (the B60/5060 Ti vs G13C) — the model pays for itself at 3+ serving hosts.
- Effort: small-medium (the model is arithmetic on the measured acceptance curves we already log).

## 11. dram-refresh tuning + hugepage arena for CPU-resident experts
- Corpus: `techniques/hardware-os/dram-refresh-frequency-tuning-cpu-experts.md`
- Target: the GB10 and the M5 Max CPU rung; pairs with entry 3.
- Expected: *corpus* measures the refresh-tuning + hugepage arena lifting CPU-side expert GEMV; our UMA hosts share the same DRAM.
- Effort: small (config + allocation flags).

## 12. GPU clock locking during decode — stop the DVFS jitter in our A/Bs
- Corpus: `techniques/hardware-os/gpu-clock-locking-during-decode.md`
- Target: all five targets' benchmark protocol (`scripts/` in omarchy-mlx + the idle-guard ticket harness).
- Expected: *corpus* removes the DVFS ramp noise that inflates our A/B medians; not a tok/s win per se but it tightens every other queue row's verdict.
- Effort: trivial (the clock-lock wrapper in the ticket preflight).

## 13. KV-cache q8_0 Hadamard layout — match llama.cpp's rotated cache in our serve path
- Corpus: `techniques/kv-cache/` (the quantized-cache format family; the wFE finding: llama.cpp a4e5552 Hadamard-rotates q8_0 K 128 / V 64)
- Target: `omarchy-mlx` serving + `metal2vk`; the 5060 Ti serve rows.
- Expected: *corpus* class = the quantized-KV tok/s + memory win at long context; our serve rows carry q8_0 K/V already — the rotation halves the quality loss at the same bandwidth.
- Effort: medium (the rotation pass in the serve path).

## 14. ANE resident-call batching depth — the H18G ladder's next rung
- Corpus: the ANE analog lives in our own `omarchy-ane#675` (16 calls in flight); the corpus's nearest class is `techniques/launch-fusion/` (batch the launch overhead away).
- Target: `omarchy-ane` H18G on the 13-inch/16-inch M1.
- Expected: the #675 batched submission measured ~98% of the firmware ceiling at depth 16; the remaining gap is the per-call sync — the corpus's launch-fusion class says the win is in the submission path, not the kernels.
- Effort: medium (w82's sysfs A/B already running toward 7000+).

## 15. WDDM-style sysmem fallback budget for the B60 BAR window
- Corpus: `techniques/hardware-os/wddm-sysmem-fallback-vram-budget.md`
- Target: `mesa-1` Xe2 placement policy + `omarchy-mlx` weight placement (the #1848 family).
- Expected: *corpus* shows the explicit sysmem-fallback budget avoiding hard OOM when device-local fills; our B60 BAR window is 256 MB-class — the policy keeps the tail weights streaming instead of failing pipeline creation.
- Effort: medium (the Xe2 placement knob + the Vulkan allocator tests we already have).

## Not queued (the dead-end filter)
- The hand-written SASS/PTX family (`sass-assembler-construction.md`, `hand-written-sass-kernels.md`): the corpus's wins are CUDA-side; our Vulkan/ANE stack has no equivalent assembler leverage this quarter.
- DeepEP-style dispatch (`deepep-low-latency-dispatch-combine.md`): multi-GPU InfiniBand-class; our cluster is 1-2 hops over Ethernet, the win collapses.
- The eplb rebalance family: single-tenant serving; no routing skew to rebalance.

## Verification order
1, 9, 12 first (small, immediately measurable in the existing ticket harness), then 2 and 3 (the UMA MoE pair), then 4-8 (the eGPU MoE/prefill chain), 10 and 13 in the serving stack, 14 with w82's ladder, 15 with the next Xe2 placement round.
