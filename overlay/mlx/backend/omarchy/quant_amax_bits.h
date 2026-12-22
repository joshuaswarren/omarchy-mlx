// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

// Host mirror of the quantized Vulkan magnitude reduce (quantize_int8_act*.comp,
// quantize.comp): clear the IEEE-754 sign bit and reduce the integers. For
// finite values the map x -> bits(x) & 0x7fffffff is strictly monotonic, so
// the integer max equals the float max; a NaN's magnitude bits
// (0x7f800001..0x7fffffff) exceed any finite magnitude and win the reduce,
// so one NaN in the group surfaces in amax exactly like the CPU reduce
// (numpy abs().max()) instead of being silently dropped by an fmax-style
// float max. The GLSL shaders inline the same two lines; this header pins
// the contract where a C++ frontend can test it.

#pragma once

#include <cstdint>
#include <cstring>

namespace mlx::core::omarchy {

inline std::uint32_t amax_abs_bits(float value) {
  std::uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits & 0x7fffffffu;
}

inline float amax_bits_to_float(std::uint32_t magnitude_bits) {
  float value;
  std::memcpy(&value, &magnitude_bits, sizeof(value));
  return value;
}

// The reduce: max over the abs-bit integers, then reinterpret. NaN in the
// group wins; all-finite groups return the true amax; the all-zero group
// returns +0.0f (the shaders floor it at 1e-12 with a comparison, not
// max(), so a NaN amax survives the floor).
template <typename It>
float amax_abs_bits_reduce(It first, It last) {
  std::uint32_t m = 0u;
  for (It it = first; it != last; ++it) {
    m = m < amax_abs_bits(*it) ? amax_abs_bits(*it) : m;
  }
  return amax_bits_to_float(m);
}

}  // namespace mlx::core::omarchy
