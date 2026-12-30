// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT
//
// bf16 values and 16x16 cooperative matrices of subgroup scope for glsl_on_cpu.h. Each of the 32 lanes
// holds eight of the 256 cells, neighbours in one row. A load or store outside its array is a fault.

#pragma once

#include "glsl_on_cpu.h"

namespace cpu {
// Vulkan leaves the rounding of float to bf16 to the driver. RADV cuts the low half off.
inline bool cut_to_bf16{false};
} // namespace cpu

struct bfloat16_t {
  uint16_t bits;
  bfloat16_t() = default;
  bfloat16_t(float value) {
    const uint all = std::bit_cast<uint>(value);
    const uint up = cpu::cut_to_bf16 || std::isnan(value) ? 0u : 0x7fffu + (all >> 16 & 1u);
    bits = static_cast<uint16_t>((all + up) >> 16);
  }
  operator float() const { return std::bit_cast<float>(uint{bits} << 16); }
};
struct bf16vec4 {
  bfloat16_t x, y, z, w;
};
struct uvec2 {
  uint x, y;
};
struct u16vec2 {
  uint16_t x, y;
};
inline uint packUint2x16(u16vec2 v) {
  return uint{v.y} << 16 | v.x;
}
inline u16vec2 unpackUint2x16(uint v) {
  return {static_cast<uint16_t>(v), static_cast<uint16_t>(v >> 16)};
}
inline uint bitfieldExtract(uint value, int offset, int bits) {
  return value >> offset & ((1u << bits) - 1u);
}
inline int findLSB(uint value) {
  return value ? std::countr_zero(value) : -1;
}
inline uint min(uint a, uint b) {
  return a < b ? a : b;
}

constexpr int gl_ScopeSubgroup = 3;
constexpr int gl_MatrixUseA = 0, gl_MatrixUseB = 1, gl_MatrixUseAccumulator = 2;
constexpr int gl_CooperativeMatrixLayoutRowMajor = 0, gl_CooperativeMatrixLayoutColumnMajor = 1;

template <typename T, int Scope, uint Rows, uint Cols, int Use>
struct coopmat {
  static_assert(Rows == 16 && Cols == 16);
  using Element = T;
  float cell[8];
  coopmat() { std::fill_n(cell, 8, std::nanf("")); }
  explicit coopmat(float value) { std::fill_n(cell, 8, value); }
};

namespace cpu {

// The first byte of a cell. offset and stride count elements of the array, which may be wider than a cell.
template <typename Matrix, typename Element, size_t N>
size_t cell_byte(Element (&)[N], uint i, uint offset, uint stride, int layout) {
  const uint row = gl_SubgroupInvocationID / 2, column = gl_SubgroupInvocationID % 2 * 8 + i;
  const bool by_row = layout == gl_CooperativeMatrixLayoutRowMajor;
  const size_t line = by_row ? row : column, place = by_row ? column : row;
  const size_t byte = (offset + line * stride) * sizeof(Element) + place * sizeof(typename Matrix::Element);
  if (byte + sizeof(typename Matrix::Element) <= N * sizeof(Element)) {
    return byte;
  }
  fault("a matrix reaches outside its shared array");
  return 0;
}

// The operands of a subgroup's multiply. Two sides, as in shuffle_xor.
inline float operand_a[kLanes / kSubgroup][2][256], operand_b[kLanes / kSubgroup][2][256];

} // namespace cpu

template <typename Matrix, typename Element, size_t N>
void coopMatLoad(Matrix& m, Element (&from)[N], uint offset, uint stride, int layout) {
  for (uint i = 0; i < 8; ++i) {
    typename Matrix::Element value;
    std::memcpy(
        &value, reinterpret_cast<const char*>(from) + cpu::cell_byte<Matrix>(from, i, offset, stride, layout),
        sizeof(value));
    m.cell[i] = value;
  }
}

template <typename Matrix, typename Element, size_t N>
void coopMatStore(const Matrix& m, Element (&to)[N], uint offset, uint stride, int layout) {
  for (uint i = 0; i < 8; ++i) {
    const typename Matrix::Element value = m.cell[i];
    std::memcpy(
        reinterpret_cast<char*>(to) + cpu::cell_byte<Matrix>(to, i, offset, stride, layout), &value, sizeof(value));
  }
}

// acc + a * b, one fused multiply-add per k, in ascending k.
template <typename A, typename B, typename Acc>
Acc coopMatMulAdd(const A& a, const B& b, Acc acc) {
  const uint subgroup = gl_SubgroupID, lane = gl_SubgroupInvocationID;
  const uint side = cpu::subgroup_gates[subgroup].generation & 1u;
  float* all_a = cpu::operand_a[subgroup][side];
  float* all_b = cpu::operand_b[subgroup][side];
  std::copy_n(a.cell, 8, all_a + 8 * lane);
  std::copy_n(b.cell, 8, all_b + 8 * lane);
  subgroupBarrier();
  for (uint i = 0; i < 8; ++i) {
    const uint at = 8 * lane + i;
    for (uint k = 0; k < 16; ++k) {
      acc.cell[i] = std::fma(all_a[at / 16 * 16 + k], all_b[k * 16 + at % 16], acc.cell[i]);
    }
  }
  return acc;
}
