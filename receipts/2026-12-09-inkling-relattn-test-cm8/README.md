# inkling_relative_attention prefill test on parts with 8x8x8 bf16 cooperative matrices

Date: 2026-12-09. Machine: 16-inch M1 Max MacBook Pro (G13C), kernel `7.3.0-2-20261110.1-lab-ARCH`
(`linux-aurora 7.3.0.aurora6-1`), one boot (`29d59f27-2815-48b5-b3a6-52fa71241dd3`). Firmware: OS 13.5, system
26.6.2, m1n1 stage 2 `1.0.0b18-g3f0fcc9d`. Vulkan device `Apple M1 Max (G13C C0)`, Borealis, API 1.4.363, on two
drivers: the system driver `vulkan-aurora 1:26.3.0_devel.20261207.236187.ea19aab59df4-3` (driverInfo
`Mesa 26.3.0-devel`) and the packaged driver `omarchy-mlx-vulkan 0.7.54rc3-1` (driverInfo
`Mesa 26.3.0-devel (git-a47a8a6766)`).

## Failure

Since #1830, `MLX_OMARCHY_INKLING_REL_ATTN=1` runs `InklingRelAttentionPrefillCoopmat8BF16` on parts that have bf16
8x8x8 cooperative matrices and no 16x16x16 shape. The test case `inkling_relative_attention prefill matches the
composed float32 reference` still marked those parts as not fused and required the composed route's exact bits.
At main 4f413ce it failed all six cases on this machine on both drivers: `CHECK(md == 0.0)` with md 0.00195 to
0.0078 and rel_l2 0.0025 to 0.0028, inside the fused tolerances (`doctest-base-asahi_icd.aarch64.log`).

## Fix

The test now expects the kernel that the route takes: the 16x16x16 kernel where the part advertises that shape,
else the 8x8x8 kernel where the part has bf16 8x8x8 cooperative matrices, else the composed route with exact bits.

## Result

`omarchy_sdpa_split_tests` at d9d174b (this branch), on both drivers: 37 of 37 test cases pass
(`run.log`, `doctest-rat-asahi_icd.aarch64.log`, `doctest-rat-honeykrisp_icd.aarch64.log`). `rec-test.sh` is the
guard row that rebuilt the test binary and ran it.

`rat-receipt.sh` (`receipt-fields.log`) ran the test case alone on each driver with
`MLX_OMARCHY_TRACE_DISPATCH=1`: 6 dispatches of kernel id 1197 (`InklingRelAttentionPrefillCoopmat8BF16` at
d9d174b), one per case, and none of kernel id 936 (`InklingRelAttentionPrefillCoopmat16BF16`); 36 of 36
assertions pass. After each run, `vulkaninfo --summary` in a new process reopened the device (exit 0).

Driver files:

```
system:   /usr/share/vulkan/icd.d/asahi_icd.aarch64.json
packaged: /usr/lib/omarchy-mlx/vulkan/honeykrisp_icd.aarch64.json
```
