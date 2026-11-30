# R21 (Compiler): per-op AIR->SPIR-V lowering audit — SPIR-V capture table

Row R21: audit the AIR->SPIR-V lowering for the mlx neural kernels against
macOS metallib reference outputs. Generated 2026-11-30 by wAQ from the
production shader overlay (82 GLSL compute shaders), compiled with
glslangValidator -V --target-env vulkan1.3 (the repo's own fallback
translator; glslc is a broken shim on this host — its exec of
glslangValidator mangles `-f`).

## Per-op SPIR-V inventory (the Vulkan lowering side)

| kernel (SPIR-V entry source) | spv bytes | SPIR-V ops | entry | descriptor decorations |
|---|---:|---:|---|---:|
| arange | 2636 | 75 | main | 1 |
| argreduce_suffix | 5652 | 147 | main | 2 |
| binary_vec | 5540 | 133 | main | 3 |
| block_mask | 5836 | 136 | main | 3 |
| cast | 2336 | 66 | main | 2 |
| clear_uint | 2696 | 83 | main | 1 |
| compare | 10992 | 292 | main | 4 |
| compare_bool | 12552 | 331 | main | 4 |
| compare_complex | 13504 | 340 | main | 4 |
| complex_elementwise | 54808 | 1154 | main | 4 |
| complex_extract | 3704 | 96 | main | 2 |
| conv | 21628 | 484 | main | 4 |
| copy_general | 6068 | 169 | main | 4 |
| dequant | 14208 | 251 | main | 4 |
| elementwise | 30532 | 696 | main | 4 |
| fast_cross_entropy | 6412 | 171 | main | 3 |
| fast_cross_entropy_vjp | 7380 | 193 | main | 4 |
| fast_norm | 5916 | 158 | main | 3 |
| fast_norm_vjp_dw | 6088 | 165 | main | 3 |
| fast_norm_vjp_dw_reduce | 3248 | 96 | main | 2 |
| fast_norm_vjp_dx | 8320 | 212 | main | 4 |
| fast_rope | 16356 | 352 | main | 3 |
| fft_c2c | 13460 | 300 | main | 3 |
| fft_real_extract | 2216 | 63 | main | 2 |
| fft_stage | 21300 | 510 | main | 3 |
| fill | 2436 | 73 | main | 1 |
| fp8 | 5196 | 135 | main | 2 |
| fused_chain | 8896 | 239 | main | 6 |
| gated_delta_prefill | 18660 | 476 | main | 11 |
| gather_axis | 7720 | 198 | main | 3 |
| gather_mm | 9464 | 216 | main | 4 |
| gather_qmm | 10924 | 232 | main | 4 |
| gather_take | 10344 | 266 | main | 3 |
| hadamard | 8872 | 187 | main | 1 |
| int_elementwise | 12872 | 348 | main | 4 |
| linalg_cholesky | 8788 | 219 | main | 2 |
| linalg_eig | 78360 | 1990 | main | 5 |
| linalg_eigh | 18136 | 413 | main | 4 |
| linalg_inverse | 15736 | 343 | main | 3 |
| linalg_lu | 10544 | 248 | main | 4 |
| linalg_qr | 13540 | 323 | main | 3 |
| linalg_svd | 16568 | 403 | main | 4 |
| linalg_svd_finalize | 22244 | 549 | main | 4 |
| logical_or | 9408 | 240 | main | 4 |
| logsumexp_suffix | 5596 | 148 | main | 2 |
| masked_scatter | 6768 | 189 | main | 3 |
| matmul | 10912 | 250 | main | 4 |
| matmul_fma_bf16 | 14688 | 316 | main | 3 |
| matmul_rb | 14656 | 369 | main | 4 |
| matmul_vec | 7788 | 193 | main | 4 |
| matmul_vec_multi_bf16 | 32324 | 574 | main | 7 |
| qmm | 23528 | 514 | main | 5 |
| qmm_fma | 17156 | 359 | main | 5 |
| qmm_tile | 26276 | 593 | main | 5 |
| qmm_vec | 23288 | 557 | main | 5 |
| qmm_vec_multi | 70028 | 1326 | main | 19 |
| qmm_vec_multi_subgroup | 67924 | 1281 | main | 19 |
| quantize | 15428 | 385 | main | 4 |
| random_bits | 9988 | 215 | main | 2 |
| reduce_general | 12928 | 337 | main | 4 |
| reduce_suffix | 7656 | 195 | main | 3 |
| scan_general | 9520 | 245 | main | 2 |
| scan_suffix | 2992 | 79 | main | 2 |
| scatter | 11192 | 284 | main | 4 |
| scatter_axis | 9200 | 228 | main | 4 |
| sdpa_decode_native | 9960 | 221 | main | 4 |
| sdpa_decode_native_p1 | 8016 | 176 | main | 4 |
| sdpa_decode_native_p2 | 7560 | 190 | main | 2 |
| searchsorted_suffix | 4432 | 124 | main | 3 |
| segmented_mm | 9400 | 220 | main | 4 |
| select | 9848 | 256 | main | 5 |
| slice_update_pair | 5620 | 158 | main | 4 |
| slice_update_reduce | 5228 | 134 | main | 2 |
| softmax_suffix | 8352 | 210 | main | 3 |
| sort_merge | 4524 | 120 | main | 1 |
| sort_suffix | 8252 | 218 | main | 2 |
| swiglu | 6800 | 161 | main | 5 |
| t2 | 23288 | 557 | main | 5 |

## Compile-blocked (glslangValidator feature gaps, named)

- cast_int
- fast_trio
- gated_delta_decode
- gated_delta_prefill_coopmat
- matmul_coopmat
- matmul_coopmat_bf16
- qmm_coopmat

## Metallib reference column: BLOCKED in this environment

The macOS metallib reference outputs are not reachable from this fleet:

- the studio (macOS, M1 Ultra) has no importable mlx wheel (`import mlx`
  fails; pip shows 0.29.3 with no mlx.metallib in site-packages), and its
  mlx-omarchy checkout is the Linux/Vulkan port without the Metal build
  outputs;
- the local and lab hosts run the Linux/Asahi stack (no Apple metal
  compiler);
- AIR->SPIR-V (air2spv) itself is the Asahi translation tool and lives in
  the Asahi driver toolchain, not on macOS.

Capture procedure on a macOS host with the mlx wheel installed:

    python3 -c "import mlx, pathlib; p = pathlib.Path(mlx.__file__).parent; print(p)"
    # the wheel ships mlx.metallib; per-op functions are listed by
    # `xcrun metal-objdump -enumerated-functions <mlx.metallib>` and the
    # per-op AIR by `xcrun metal-air-objdump -disassemble <metallib> -function <name>`
    # then air2spv (the Asahi translator) converts each AIR module to SPIR-V
    # for the op-by-op diff against the rows above.

Until a metallib is reachable, the reference column stays BLOCKED and this
table is the Vulkan-side half of the audit.
