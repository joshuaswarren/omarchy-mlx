# G16G (base M4, J604) RSI-1 round 2 — coopmat8 rel-attn capability PASS, perf cells memory-walled

2026-12-12, omp-lab-local:w95 (devin/swe-2). RSI-1 round-2 dispatch
(Main 01:49 CST): (1) does G16G advertise bf16 coopmat8/16, and does
Inkling-2-Mini rel-attention coopmat8 win at pp2048/pp512 (sibling of
w82's +50% G14C admission, #2221)? (2) Strata Vulkan decode overlap
(`STRATA_VK_OVERLAP`) and chunked prefill on m4base14.

## Provenance

- Host: MacBook Pro 14-inch M4 (J604), `Apple M4 (G16G B0)`, 14.84 GiB
  unified memory. Kernel 7.3.0-11-1-ARCH; Borealis Mesa
  `26.3.0-devel git-78d870ebcc`; Vulkan api 1.4.363.
- Wheel `mlx_omarchy 0.32.4.dev202612120152+f7c556d` (Dec-12 main).
- Shape probe: `vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR`
  enumeration on-device (10 supported shapes).

## (1) Cooperative-matrix capability — measured

| shape | A/B | C/Result | scope | on G16G |
|---|---|---|---|---|
| 8x8x8 | f32 | f32 | subgroup | yes |
| 8x8x8 | fp8 e4m3/e5m2 pairs | f32 / fp8 | subgroup | yes |
| 8x8x8 | f16 | f32 / f16 | subgroup | yes |
| **8x8x8** | **bf16** | **f32** | **subgroup** | **yes** |
| 16x16x16 | any | any | any | **no shapes advertised** |

- `shaderBFloat16CooperativeMatrix = true`, stages = COMPUTE_BIT only.
- The bf16 **8x8x8** shape — exactly what
  `InklingRelAttentionPrefillCoopmat8BF16` consumes — is present, so the
  part is route-eligible. No 16x16x16 shape exists on this Borealis
  build (same as the G14C build in #2221): the coopmat16 rel-attn gate
  correctly stays G17C-only.

## Perf cell — blocked: no Inkling quant fits this board's GPU heap

`VkPhysicalDeviceMemoryProperties`: single heap, size 14.84 GiB,
**budget 7.42 GiB**. Inkling-2-Mini weight footprints vs budget:

| quant | weights | fits 7.42 GiB |
|---|---|---|
| 4bit (mlx-community/Inkling-2-Mini-4bit) | ~17.3 GB | no |
| oQ3e-mtp | ~13 GB | no |
| oQ2.5e-mtp | ~10.9 GB | no |

Live corroboration from the same sweep window:
`mlx-community/Qwen1.5-MoE-A2.7B-Chat-4bit` (~7.6 GB weights) already
fails `vkAllocateMemory` with `VK_ERROR_OUT_OF_DEVICE_MEMORY
(request=92 MB; active=7.65 GB)`. The rel-attn env lever
(`MLX_OMARCHY_INKLING_REL_ATTN`) is Inkling-2-path-only — it cannot be
exercised on the 2B model. **No bit-exact ABBA cell is runnable on this
board**; the admission decision for G16G needs a ≥24 GB G16G host
(there is none in the current MacLab pool) or a ≤7 GB Inkling quant.

## (2) Strata Vulkan decode overlap + chunked prefill — same wall

`STRATA_VK_OVERLAP` (single-slot tape overlap, default on for
NVIDIA/RADV, off on Borealis parts) and the backend-planned prefill
chunk both live in the Strata engine's `inkling2` Vulkan backend, which
serves the Inkling-2 family only. Same heap budget ⇒ same verdict:
unmeasurable on a 14.84 GiB board. No engine change ships; the gate
data (default off on Borealis) stands unverified on G16G, not
falsified.

## Recommendation

Route the next coopmat8 rel-attn admission for G16G to any ≥24 GB M4
board, or revisit when a ≤7 GiB Inkling-2-Mini quant exists. The
capability side (bf16 coopmat8 present, coopmat16 absent) is already
the admission shape w82 verified on G14C, so the gate can flip to
G14C+G16S+G16G the moment a fitting host produces the ABBA legs.

Author-Model: devin/swe-2
