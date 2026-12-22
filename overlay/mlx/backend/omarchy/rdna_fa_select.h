// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

// Vulkan schedule for the RX 9070 (RDNA4 / GFX1201) and RX 7600 (RDNA3 /
// NAVI33) flash-attention paths. The decisions match the admission rules
// that let GQA groups 1..16 and a sliding window of at most 65536 stay on
// the fast causal kernel, and that keep an RDNA4 head-split available when
// the only extra mask is a window. Relative/extent attention still leaves
// that split. IQ3_S and IQ2_S join the RDNA3 fast quant set. Pure: no
// device dispatch.

#pragma once

#include <cstdint>
#include <cstring>

namespace mlx::core::omarchy {

enum class RdnaArch : uint8_t { kUnknown = 0, kRdna3 = 3, kRdna4 = 4 };

enum class RdnaFaRoute : uint8_t {
  kRefuse = 0,
  kDecode,
  kPrefillRdna4Dsplit,
  kPrefillRdna4Qm2,
  kPrefillRdna4Qm1,
  kPrefillRdna3Bn1,
  kPrefillRdna3Bn4,
  kPrefillRdna3Bn2,
};

enum class RdnaFastQuant : uint8_t {
  kOther = 0,
  kIq3Xxs,
  kIq3S,
  kIq2S,
  kIq1S,
};

struct RdnaFaShape {
  int batch = 1;
  int q_heads = 0;
  int kv_heads = 0;
  int q_len = 0;
  int kv_len = 0;
  int head_dim = 0;
  int sliding_window = 0;
  int ring = 0;
  bool causal = true;
  bool relative = false;
};

inline RdnaArch rdna_arch_from_name(const char* device_name) {
  if (device_name == nullptr) {
    return RdnaArch::kUnknown;
  }
  const auto has = [&](const char* needle) {
    return std::strstr(device_name, needle) != nullptr;
  };
  if (has("GFX1201") || has("RX 9070") || has("RDNA4") || has("RDNA 4")) {
    return RdnaArch::kRdna4;
  }
  if (has("NAVI33") || has("RX 7600") || has("GFX1102") || has("RDNA3") ||
      has("RDNA 3")) {
    return RdnaArch::kRdna3;
  }
  return RdnaArch::kUnknown;
}

inline int rdna_gqa_group(const RdnaFaShape& shape) {
  if (shape.batch <= 0 || shape.q_heads <= 0 || shape.kv_heads <= 0) {
    return 0;
  }
  if (shape.q_heads % shape.kv_heads != 0) {
    return 0;
  }
  return shape.q_heads / shape.kv_heads;
}

inline bool rdna3_fast_b_quant(RdnaFastQuant quant) {
  return quant == RdnaFastQuant::kIq3Xxs || quant == RdnaFastQuant::kIq3S ||
      quant == RdnaFastQuant::kIq2S || quant == RdnaFastQuant::kIq1S;
}

inline int rdna_reusable_prefix(int prefix_len, int cached_len, int ring, int window) {
  if (prefix_len < 0 || cached_len < 0 || prefix_len > cached_len || ring < 0 ||
      window < 0) {
    return 0;
  }
  if (ring == 0 || cached_len <= ring ||
      cached_len - prefix_len <= ring - window + 1) {
    return prefix_len;
  }
  return 0;
}

inline int rdna_prefill_chunk(int max_context, int sliding_window, bool blocked) {
  if (max_context <= 0 || max_context % 32 != 0 || blocked || sliding_window > 65536) {
    return 32;
  }
  return 256;
}

inline int rdna_gqa_waves(RdnaArch arch, const RdnaFaShape& shape) {
  const int group = rdna_gqa_group(shape);
  if (group < 1 || group > 16 || shape.head_dim <= 0 || shape.head_dim % 64 != 0) {
    return 0;
  }
  const int d_blks = shape.head_dim / 64;
  const bool use_wd = d_blks >= 4 && d_blks % 2 == 0;
  if (arch == RdnaArch::kRdna4) {
    return group;
  }
  if (arch != RdnaArch::kRdna3) {
    return 0;
  }
  if (use_wd) {
    return group % 2 == 0 ? 2 : 1;
  }
  const int work = (shape.batch * shape.q_heads / 8) * (shape.q_len / 32);
  if (group % 8 == 0 && work >= 96 && !shape.relative) {
    return 8;
  }
  if (group % 4 == 0) {
    return 4;
  }
  return group % 2 == 0 ? 2 : 1;
}

inline RdnaFaRoute rdna_flash_route(RdnaArch arch, const RdnaFaShape& shape);

// Live decode admission for the shipping Vulkan kernels. Non-RDNA devices
// are not gated. A GQA group outside 1..16, a head that is not a 64-wide
// multiple in 1..512, or a window above 65536 leaves the fast kernel.
// An unaligned live KV length (ctx=1341 on RX 9070) is probed at the next
// 64-wide length so this gate does not undo that measured path.
inline bool rdna_decode_fast_admitted(
    const char* device_name,
    int q_heads,
    int kv_heads,
    int q_len,
    int kv_len,
    int head_dim,
    int sliding_window) {
  if (rdna_arch_from_name(device_name) == RdnaArch::kUnknown) {
    return true;
  }
  if (sliding_window > 65536 || q_len <= 0 || kv_len <= 0) {
    return false;
  }
  RdnaFaShape shape;
  shape.q_heads = q_heads;
  shape.kv_heads = kv_heads;
  shape.q_len = q_len;
  shape.kv_len = kv_len % 64 == 0 ? kv_len : kv_len + (64 - kv_len % 64);
  shape.head_dim = head_dim;
  shape.sliding_window = sliding_window < 0 ? 0 : sliding_window;
  shape.causal = true;
  return rdna_flash_route(rdna_arch_from_name(device_name), shape) !=
      RdnaFaRoute::kRefuse;
}

inline RdnaFaRoute rdna_flash_route(RdnaArch arch, const RdnaFaShape& shape) {
  const int group = rdna_gqa_group(shape);
  if (arch == RdnaArch::kUnknown || group < 1 || group > 16) {
    return RdnaFaRoute::kRefuse;
  }
  if (shape.head_dim < 1 || shape.head_dim > 512 || shape.head_dim % 64 != 0) {
    return RdnaFaRoute::kRefuse;
  }
  if (shape.q_len <= 0 || shape.kv_len <= 0 || shape.sliding_window < 0) {
    return RdnaFaRoute::kRefuse;
  }
  const bool decode = shape.causal ? shape.q_len == 1
                                   : shape.q_len <= 256;
  if (decode && shape.kv_len % 64 == 0) {
    return RdnaFaRoute::kDecode;
  }
  if (!shape.causal || shape.q_len % 32 != 0 || shape.kv_len % 32 != 0 ||
      shape.sliding_window > 65536) {
    return RdnaFaRoute::kRefuse;
  }
  const int d_blks = shape.head_dim / 64;
  const bool no_window = shape.sliding_window == 0;
  const bool no_rel = !shape.relative;
  if (arch == RdnaArch::kRdna4) {
    if ((d_blks >= 5 || (d_blks >= 3 && group % 6 == 0)) && no_rel) {
      return RdnaFaRoute::kPrefillRdna4Dsplit;
    }
    if (d_blks <= 2 && shape.q_len >= 512 && no_window && no_rel) {
      return RdnaFaRoute::kPrefillRdna4Qm2;
    }
    return RdnaFaRoute::kPrefillRdna4Qm1;
  }
  const int waves = rdna_gqa_waves(arch, shape);
  const bool use_gqa8 = waves == 8 && !shape.relative;
  if (d_blks >= 8 && no_rel) {
    return RdnaFaRoute::kPrefillRdna3Bn1;
  }
  if (d_blks <= 2 && shape.kv_len % 64 == 0 && no_window && no_rel && !use_gqa8) {
    return RdnaFaRoute::kPrefillRdna3Bn4;
  }
  return RdnaFaRoute::kPrefillRdna3Bn2;
}

}  // namespace mlx::core::omarchy
