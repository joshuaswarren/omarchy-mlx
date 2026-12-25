// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT
//
// 8x8 and 16x16 cooperative matrices of f32 or f16 and subgroup scope for glsl_on_cpu.h. Each of the 32 lanes
// holds two of 64 cells, or eight of 256, all neighbours of one row. Loads and stores touch each cell once, so
// the buffer checks see what a GPU would touch.

#pragma once

#include "glsl_on_cpu.h"

// Rounds to nearest even, as the driver does. Vulkan leaves the mode to it.
using float16_t = _Float16;

struct vec2 {
  float x, y;
};
struct f16vec2 {
  float16_t x, y;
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
  static_assert(Rows == Cols && (Rows == 8 || Rows == 16));
  static_assert(std::is_same_v<T, float> || std::is_same_v<T, float16_t>);
  static constexpr uint kSide = Rows, kCells = Rows * Cols / cpu::kSubgroup;
  T cell[kCells];
  coopmat() : coopmat(std::nanf("")) {}
  explicit coopmat(float value) { std::fill_n(cell, kCells, T(value)); }
  template <typename From>
  explicit coopmat(const coopmat<From, Scope, Rows, Cols, Use>& other) {
    std::copy_n(other.cell, kCells, cell);
  }
  T& operator[](uint i) { return cell[i]; }
  uint length() const { return kCells; }
};

template <typename Matrix, typename Memory>
void coopMatLoad(Matrix& m, Memory& from, uint offset, uint stride, int) {
  for (uint i = 0; i < m.kCells; ++i) {
    const uint at = m.kCells * gl_SubgroupInvocationID + i;
    m.cell[i] = from[offset + at / m.kSide * stride + at % m.kSide];
  }
}

template <typename Matrix, typename Memory>
void coopMatStore(const Matrix& m, Memory& to, uint offset, uint stride, int) {
  for (uint i = 0; i < m.kCells; ++i) {
    const uint at = m.kCells * gl_SubgroupInvocationID + i;
    to[offset + at / m.kSide * stride + at % m.kSide] = m.cell[i];
  }
}

namespace cpu {
// The operands of a subgroup's multiply. Two sides, as in shuffle_xor.
inline float operand_a[kLanes / kSubgroup][2][256], operand_b[kLanes / kSubgroup][2][256];
} // namespace cpu

// acc + a * b, one fused multiply-add per k, in ascending k.
template <typename A, typename B, typename Acc>
Acc coopMatMulAdd(const A& a, const B& b, Acc acc) {
  const uint subgroup = gl_SubgroupID, lane = gl_SubgroupInvocationID;
  const uint side = cpu::subgroup_gates[subgroup].generation & 1u;
  float* all_a = cpu::operand_a[subgroup][side];
  float* all_b = cpu::operand_b[subgroup][side];
  constexpr uint n = A::kSide, cells = A::kCells;
  for (uint i = 0; i < cells; ++i) {
    all_a[cells * lane + i] = a.cell[i];
    all_b[cells * lane + i] = b.cell[i];
  }
  subgroupBarrier();
  for (uint i = 0; i < cells; ++i) {
    const uint at = cells * lane + i;
    for (uint k = 0; k < n; ++k) {
      acc.cell[i] = std::fma(all_a[at / n * n + k], all_b[k * n + at % n], acc.cell[i]);
    }
  }
  return acc;
}
