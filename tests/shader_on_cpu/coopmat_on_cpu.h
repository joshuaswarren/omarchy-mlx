// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT
//
// 8x8 f32 and f16 cooperative matrices of subgroup scope for glsl_on_cpu.h. Each of the 32 lanes holds two of the
// 64 cells, two neighbours of one row. Loads and stores touch each cell once, so the buffer checks see what
// a GPU would touch.

#pragma once

#include "glsl_on_cpu.h"

// Rounds to nearest even, as the driver does. Vulkan leaves the mode to it.
using float16_t = _Float16;

struct vec2 {
  float x, y;
};
inline uint min(uint a, uint b) {
  return a < b ? a : b;
}
inline int findLSB(uint value) {
  return value == 0 ? -1 : std::countr_zero(value);
}

constexpr int gl_ScopeSubgroup = 3;
constexpr int gl_MatrixUseA = 0, gl_MatrixUseB = 1, gl_MatrixUseAccumulator = 2;
constexpr int gl_CooperativeMatrixLayoutRowMajor = 0;

template <typename T, int Scope, uint Rows, uint Cols, int Use>
struct coopmat {
  static_assert(Rows == 8 && Cols == 8 && (std::is_same_v<T, float> || std::is_same_v<T, float16_t>));
  T cell[2]{T(std::nanf("")), T(std::nanf(""))};
  coopmat() = default;
  explicit coopmat(float value) : cell{T(value), T(value)} {}
  template <typename From>
  explicit coopmat(const coopmat<From, Scope, Rows, Cols, Use>& other) : cell{T(other.cell[0]), T(other.cell[1])} {}
  T& operator[](uint i) { return cell[i]; }
  uint length() const { return 2; }
};

template <typename Matrix, typename Memory>
void coopMatLoad(Matrix& m, Memory& from, uint offset, uint stride, int) {
  for (uint i = 0; i < 2; ++i) {
    const uint at = 2 * gl_SubgroupInvocationID + i;
    m.cell[i] = from[offset + at / 8 * stride + at % 8];
  }
}

template <typename Matrix, typename Memory>
void coopMatStore(const Matrix& m, Memory& to, uint offset, uint stride, int) {
  for (uint i = 0; i < 2; ++i) {
    const uint at = 2 * gl_SubgroupInvocationID + i;
    to[offset + at / 8 * stride + at % 8] = m.cell[i];
  }
}

namespace cpu {
// The operands of a subgroup's multiply. Two sides, as in shuffle_xor.
inline float operand_a[kLanes / kSubgroup][2][64], operand_b[kLanes / kSubgroup][2][64];
} // namespace cpu

// acc + a * b, one fused multiply-add per k, in ascending k.
template <typename A, typename B, typename Acc>
Acc coopMatMulAdd(const A& a, const B& b, Acc acc) {
  const uint subgroup = gl_SubgroupID, lane = gl_SubgroupInvocationID;
  const uint side = cpu::subgroup_gates[subgroup].generation & 1u;
  float* all_a = cpu::operand_a[subgroup][side];
  float* all_b = cpu::operand_b[subgroup][side];
  for (uint i = 0; i < 2; ++i) {
    all_a[2 * lane + i] = a.cell[i];
    all_b[2 * lane + i] = b.cell[i];
  }
  subgroupBarrier();
  for (uint i = 0; i < 2; ++i) {
    const uint at = 2 * lane + i;
    for (uint k = 0; k < 8; ++k) {
      acc.cell[i] = std::fma(all_a[at / 8 * 8 + k], all_b[k * 8 + at % 8], acc.cell[i]);
    }
  }
  return acc;
}
