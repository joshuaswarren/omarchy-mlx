// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT
//
// The EXL3 SLC prefill's descriptor marshaling: the upstream TfExl3Expert
// records (exl3_projection.metal: 4 pointers + 2 ulong strides + 6 uints,
// 72 bytes) become 18-uint device records the SLC shaders consume, with the
// pointers replaced by uint-word offsets into the single bound trellis and
// the lut buffer (the su/sv/bias as halfword offsets: byte >> 1, since the
// lut binds as uint16_t[]; the trellis as word offsets: byte >> 2, since
// the trellis binds as uint[]). The layout mirrors
// docs/exl3-slc-dispatch-plan.md on this branch.

#pragma once

#include <cstdint>
#include <cstddef>
#include <vector>

namespace mlx::core::omarchy {

// The upstream struct's field offsets in bytes (exl3_projection.metal).
struct TfExl3ExpertHost {
  uint64_t trellis;       // device byte offset into the trellis buffer
  uint64_t su;            // byte offset into the lut buffer
  uint64_t sv;            // byte offset into the lut buffer
  uint64_t bias;          // byte offset into the lut buffer
  uint64_t tile_k_stride; // bytes per k tile
  uint64_t tile_n_stride; // bytes per n tile
  uint32_t halves;
  uint32_t codebook;
  uint32_t su_signs;
  uint32_t sv_signs;
  uint32_t has_bias;
  uint32_t reserved;
};

// The device record's slot map (uints), matching the shaders' constants:
// trellis lo/hi, su lo/hi, sv lo/hi, bias lo/hi, kstride lo/hi, nstride
// lo/hi, halves, codebook, su_signs, sv_signs, has_bias, reserved.
constexpr size_t kExl3SlcExpStride = 18;
constexpr size_t kExl3SlcExpTrellis = 0;
constexpr size_t kExl3SlcExpSu = 2;
constexpr size_t kExl3SlcExpSv = 4;
constexpr size_t kExl3SlcExpBias = 6;
constexpr size_t kExl3SlcExpKstride = 8;
constexpr size_t kExl3SlcExpNstride = 10;
constexpr size_t kExl3SlcExpHalves = 12;
constexpr size_t kExl3SlcExpCodebook = 13;
constexpr size_t kExl3SlcExpSuSigns = 14;
constexpr size_t kExl3SlcExpSvSigns = 15;
constexpr size_t kExl3SlcExpHasBias = 16;

inline std::vector<uint32_t> marshal_exl3_slc_descriptors(
    const TfExl3ExpertHost* experts,
    size_t count) {
  std::vector<uint32_t> out(count * kExl3SlcExpStride, 0u);
  for (size_t e = 0; e < count; ++e) {
    const auto& x = experts[e];
    uint32_t* d = out.data() + e * kExl3SlcExpStride;
    d[kExl3SlcExpTrellis] = static_cast<uint32_t>(x.trellis >> 2);
    d[kExl3SlcExpTrellis + 1] = 0;  // the word offsets fit 32 bits tonight
    d[kExl3SlcExpSu] = static_cast<uint32_t>(x.su >> 1);
    d[kExl3SlcExpSu + 1] = 0;
    d[kExl3SlcExpSv] = static_cast<uint32_t>(x.sv >> 1);
    d[kExl3SlcExpSv + 1] = 0;
    d[kExl3SlcExpBias] = static_cast<uint32_t>(x.bias >> 1);
    d[kExl3SlcExpBias + 1] = 0;
    d[kExl3SlcExpKstride] = static_cast<uint32_t>(x.tile_k_stride);
    d[kExl3SlcExpKstride + 1] =
        static_cast<uint32_t>(x.tile_k_stride >> 32);
    d[kExl3SlcExpNstride] = static_cast<uint32_t>(x.tile_n_stride);
    d[kExl3SlcExpNstride + 1] =
        static_cast<uint32_t>(x.tile_n_stride >> 32);
    d[kExl3SlcExpHalves] = x.halves;
    d[kExl3SlcExpCodebook] = x.codebook;
    d[kExl3SlcExpSuSigns] = x.su_signs;
    d[kExl3SlcExpSvSigns] = x.sv_signs;
    d[kExl3SlcExpHasBias] = x.has_bias;
  }
  return out;
}

}  // namespace mlx::core::omarchy
