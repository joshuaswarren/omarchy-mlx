// SPDX-License-Identifier: MIT
// Compile this identical shim twice, against the base and head prepared
// MLX trees. It calls the actual implementation used by affine_qmv_fast.
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/steel/gemm/gemm.h"
#include "mlx/backend/metal/kernels/quantized_utils.h"
#include "mlx/backend/metal/kernels/quantized.h"

#define Q6_PROBE(T, NAME) \
  kernel void NAME( \
      const device uint32_t* w [[buffer(0)]], \
      const device T* scales [[buffer(1)]], \
      const device T* biases [[buffer(2)]], \
      const device T* x [[buffer(3)]], \
      device T* y [[buffer(4)]], \
      constant int& k [[buffer(5)]], \
      constant int& n [[buffer(6)]], \
      uint3 tg [[threadgroup_position_in_grid]], \
      uint sg [[simdgroup_index_in_threadgroup]], \
      uint lane [[thread_index_in_simdgroup]]) { \
    if (n % 8 == 0) { \
      qmv_fast_impl<T, 64, 6, false>(w, scales, biases, x, y, k, n, tg, sg, lane); \
    } else { \
      qmv_fast_impl<T, 64, 6, true>(w, scales, biases, x, y, k, n, tg, sg, lane); \
    } \
  }

Q6_PROBE(float16_t, q6_matvec_fp16)
Q6_PROBE(bfloat16_t, q6_matvec_bf16)
#undef Q6_PROBE
