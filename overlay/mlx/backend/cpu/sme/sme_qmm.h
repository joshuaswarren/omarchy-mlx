// Copyright © 2026 Omarchy
//
// SME2 quantized-matmul entry points (Apple M6 and other SME-without-SVE
// silicon). Declared unconditionally; the implementation TU compiles to an
// empty stub off aarch64/__ARM_FEATURE_SME and qmm_sme_available() is false
// everywhere except HWCAP2_SME|SME2 hardware, so callers dispatch at runtime
// without preprocessor guards of their own.

#pragma once

#include <stdint.h>

namespace mlx::core::cpu::sme {

// HWCAP2_SME | HWCAP2_SME2 both present.
bool qmm_sme_available();

// Above + HWCAP2_SME_LUTV2 (hardware 2/4-bit LUT dequant in ZT0).
bool qmm_sme_lutv2_available();

// Transposed-layout 4-bit quantized matmul, bf16 activations/weights:
//   result[M,N] = x[M,K] * dequant(w[N,K/2])^T
// w is packed uint32, row n holding its own K nibbles (low nibble first);
// scales/biases are [N][K/group_size] bf16.
// Handles M <= 16 via widening-dot GEMV and M > 16 via ZA-tile MOPA.
// Returns false (caller falls back) when SME2 is absent, group_size % 64,
// or K % 64.
bool qmm_t_sme_bf16(
    void* result,
    const void* x,
    const uint32_t* w,
    const void* scales,
    const void* biases,
    int M,
    int N,
    int K,
    int group_size);

// Transposed-layout fp-quantized matmul, bf16 activations:
//   bits == 4: e2m1 elements (FP4_LUT), 2 per byte; scales are e4m3 when
//     group_size == 16 (Nvfp4) and e8m0 when group_size == 32 (Mxfp4).
//   bits == 8: e4m3 elements, 1 per byte; scales are e8m0 (Mxfp8, g32).
// w is packed uint32, row n holding K/2 bytes (bits 4) or K bytes (bits 8);
// scales are [N][K/group_size] uint8. No biases: the dequant is
// scale * element, accumulated in f32 and rounded once at the end.
// Returns false (caller falls back) when SME2 is absent, when bits/group_size
// are outside the fp-mode set, or when K % 64 (K % group_size also required).
// The fp4 paths additionally require HWCAP2_SME_LUTV2 (ZT0 per-group tables).
bool fp_qmm_t_sme_bf16(
    void* result,
    const void* x,
    const uint32_t* w,
    const uint8_t* scales,
    int M,
    int N,
    int K,
    int group_size,
    int bits);

} // namespace mlx::core::cpu::sme
