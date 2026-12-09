# inkling_relative_attention prefill test on parts with 8x8x8 bf16 cooperative matrices

Date: 2026-12-09. Machine: 16-inch M1 Max MacBook Pro (G13C), kernel `7.3.0-2-20261110.1-lab-ARCH`, one boot
(`29d59f27-2815-48b5-b3a6-52fa71241dd3`). Vulkan drivers: the system driver
`vulkan-aurora 1:26.3.0_devel.20261207.236187.ea19aab59df4-3` and the packaged driver
`omarchy-mlx-vulkan 0.7.54rc3-1`.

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

Driver files:

```
system:   /usr/share/vulkan/icd.d/asahi_icd.aarch64.json
packaged: /usr/lib/omarchy-mlx/vulkan/honeykrisp_icd.aarch64.json
```
