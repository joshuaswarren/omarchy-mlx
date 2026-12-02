# G18G: every descriptor-bearing compute pipeline refused VK_ERROR_UNKNOWN (post-reboot device state)

Found by R75 packer fuzz while validating controls. This is broader than
omarchy-mlx #662 (the i64/icmpsel packer class): on the current boot, **any**
compute shader that declares a descriptor resource is refused at
`vkCreateComputePipelines`, while shaders with no declared resources create fine.

## Environment

- Host: lab Mac (m6), boot 2026-12-01 17:41:59 UTC
- Device: Apple M6 (G18G B1), api 1.4.354, shaderInt64/shaderInt16 = true
- Kernel: 7.1.12-aurora-m6usb-ARCH
- Driver pkg: Honeykrisp Mesa 26.1.4 git-f0c666f3b6 (unchanged since Oct 25)
- Reproduces identically on a second ICD: ~/scratch/w91-mesa-12e05 build
  (w7g's route-b-icd.json), so it is not a single broken .so

## Exact boundary (all probes via tools/packer-fuzz/packfuzz, m6:~/scratch/r75-packer-fuzz/)

| shader declares | pipeline layout | result |
|---|---|---|
| nothing | empty | PASS |
| nothing | 1 SSBO binding | PASS |
| push constants only | empty | PASS |
| 1 SSBO (std430) | matching | **VK_ERROR_UNKNOWN (-13)** |
| 1 SSBO (std140) | matching | **-13** |
| 1 SSBO | empty layout | **-13** |
| 2 SSBO | matching | **-13** |
| w7M's cmp_i64_nosel.spv (pre-reboot PASS artifact) | matching | **-13** |
| w7M's empty.spv (1 binding) | matching | **-13** |

The pipeline layout is irrelevant: an SSBO layout passes when the shader
declares nothing, and an empty layout still fails when the shader declares an
SSBO. The refusal is driven by the SPIR-V declaring a resource — i.e. the
agx3d encode path fails when it must emit descriptor/resource records, not
when it must emit uniform/push-constant records.

## Evidence it is device-state, not artifacts or probe

- w7M's corpus `m6:~/scratch/m6-g18g-icmpsel/` passed these same .spv files
  with their original `compilecheck` binary at ~02:20 UTC Dec 1. The unchanged
  binary + unchanged .spv now refuse on this boot.
- Driver package unchanged since Oct 25; host rebooted 17:41:59 UTC Dec 1.
- w7M's original binary refuses identically → probe-independent.
- Probe creates the VkDevice with all 151 advertised extensions + all chained
  features (VkPhysicalDeviceFeatures2/Vulkan11/12/13): still -13. Not a
  feature-enable gate.
- dmesg at boot: `G18_APP_COMPUTE_POOL_PENDING ... owners retained`.
- w7g's pre-rebench logs on this box (llama-p1-j873, 15:00–15:02 UTC, previous
  boot) already show `Queue::submit: ErrorDeviceLost` and
  `Device::createComputePipeline: ErrorUnknown` — the device may have been
  degrading before the reboot; post-reboot the refusal is deterministic.
- MESA_LOG_FILE shows only the wrapper line
  `hk: vkCreateComputePipelines refused pipeline 0 of 1: VK_ERROR_UNKNOWN` —
  the inner return is an unlogged `vk_error` site, not the "cannot encode
  shader" message at hk_shader.c:2800.
- dmesg is silent at refusal time — pure userspace refuse, no GPU fault.

## Fuzz signal

500-seed fuzz at quiescence: 498 refused / 2 genfail / 0 ok. Every generated
shader carries SSBOs, so this is consistent with the universal refusal — the
fuzzer cannot produce its intended signal (per-seed packer accepts) until the
descriptor encode path works again.

## Reproduce

    ssh m6; cd ~/scratch/r75-packer-fuzz
    glslc --target-env=vulkan1.3 -o /tmp/u1.spv /tmp/u1.comp   # trivial u32 1-SSBO
    ./packfuzz /tmp/u1.spv 1        # -> vkCreateComputePipelines: FAILED (rc=-13)
    ./packfuzz /tmp/u0.spv 0        # descriptor-less -> VK_SUCCESS

## Suggested first check for the driver lane

Diff the agx3d descriptor/resource-record emission path against what device
state it reads (compute-pool/USC allocation handle, kernel-reported feature).
A shader needing no resource records packs fine; one needing any fails — so
whatever supplies the resource-table backing looks absent on this boot.

Harness: worktree r75-fuzz branch w98/r75-packer-fuzz, tools/packer-fuzz/
(commit includes FUZZ_NO64 control group and all-features device create).
