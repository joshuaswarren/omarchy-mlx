// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT
//
// Host-side HINT8-PC weight pack, transcribed from refract quant.zig
// (packHint8PcCpu, quant.zig:332-537). Per row: rotate each 256-column
// block by the seeded sign hash, Walsh-Hadamard transform it in place,
// then one int8 scale per row (amax/127). Output layout: [rows*cols]
// i8 row-major, then [rows] f32 LE scales. Pure arithmetic; a host test
// checks byte parity against the Python reference (D1).

#pragma once

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>
#include "mlx/dtype.h"

namespace mlx::core::omarchy {

inline constexpr uint32_t kHint8DefaultSeed = 0x52454652u;
inline constexpr float kHint8ScaleFloor = 1e-20f;

// quant.zig:388-394 hint8HadamardSign
inline float hint8_hadamard_sign(uint32_t col, uint32_t seed) {
  uint32_t h = (col ^ seed) * 0x9E3779B1u;
  h ^= h >> 16;
  h *= 0x85EBCA6Bu;
  h ^= h >> 13;
  return (h & 1u) ? -1.0f : 1.0f;
}

// quant.zig:398-414 fwht256InPlace: radix-2 butterfly then *= 1/sqrt(256) = 0.0625.
inline void fwht256_in_place(float *buf) {
  for (uint32_t half = 1; half < 256; half <<= 1) {
    for (uint32_t base = 0; base < 256; base += half << 1) {
      for (uint32_t j = 0; j < half; j++) {
        float a = buf[base + j], b = buf[base + j + half];
        buf[base + j] = a + b;
        buf[base + j + half] = a - b;
      }
    }
  }
  for (uint32_t i = 0; i < 256; i++) { buf[i] *= 0.0625f; }
}

// quant.zig:416-422 rotateHint8BlockForward: sign-hash multiply, then FWHT.
// quant.zig:418 hashes the ABSOLUTE column (@intCast(col_base + j)), matching
// int8_kernels.zig:196 and the act-side rademacher_bit(col_base + i) rotation;
// a block-local index breaks the rotation pairing in every block >= 1.
inline void rotate_hint8_block_forward(const float *src, float *dst,
                                       uint32_t col_base, uint32_t seed) {
  for (uint32_t c = 0; c < 256; c++) {
    dst[c] = src[col_base + c] * hint8_hadamard_sign(col_base + c, seed);
  }
  fwht256_in_place(dst);
}

// quant.zig:424-438 roundToNearestEvenI8.
inline int8_t round_to_nearest_even_i8(float x) {
  if (!std::isfinite(x)) return 0;
  float clamped = x > 127.0f ? 127.0f : (x < -127.0f ? -127.0f : x);
  float floor_v = std::floor(clamped);
  float frac = clamped - floor_v;
  float v;
  if (frac > 0.5f) v = floor_v + 1.0f;
  else if (frac < 0.5f) v = floor_v;
  else {
    int32_t fi = static_cast<int32_t>(floor_v);
    v = (std::abs(fi) & 1) ? floor_v + 1.0f : floor_v;
  }
  v = v > 127.0f ? 127.0f : (v < -127.0f ? -127.0f : v);
  return static_cast<int8_t>(v);
}

// quant.zig:490-537 packHint8PcCpu tail. Returns [rows*cols] i8
// row-major then [rows] f32 LE scales.
inline void pack_hint8_pc(const float *src, uint32_t rows, uint32_t cols,
                          uint32_t seed, std::vector<int8_t> &out_i8,
                          std::vector<float> &out_scales) {
  // quant.zig validateHint8Dims (error.InvalidShape): without this the
  // block loop writes past the rotation buffer on widths like
  // Inkling-2-Mini's 1152-col MoE down-proj.
  if (rows == 0 || cols == 0 || cols % 256 != 0)
    throw std::runtime_error("[omarchy] hint8 cols must be a positive multiple of 256");
  out_i8.resize(static_cast<size_t>(rows * cols));
  out_scales.resize(rows);
  std::vector<float> rot(cols);
  for (uint32_t r = 0; r < rows; r++) {
    float amax = 0.0f;
    for (uint32_t g = 0; g < cols; g += 256) {
      rotate_hint8_block_forward(src + r * cols, rot.data() + g, g, seed);
      for (uint32_t c = 0; c < 256; c++) {
        float a = rot[g + c] < 0.0f ? -rot[g + c] : rot[g + c];
        if (a > amax) amax = a;
      }
    }
    bool positive = amax > 0.0f && std::isfinite(amax);
    float scale = positive ? amax / 127.0f : 0.0f;
    float inv_scale =
        positive ? 127.0f / std::max(amax, kHint8ScaleFloor) : 0.0f;
    out_scales[r] = scale;
    for (uint32_t c = 0; c < cols; c++) {
      out_i8[r * cols + c] = round_to_nearest_even_i8(rot[c] * inv_scale);
    }
  }
}

} // namespace mlx::core::omarchy