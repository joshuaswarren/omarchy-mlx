// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <cstdlib>
#include <string>

namespace mlx::core::omarchy {

// Workgroups per key-value head and block in the split-K pass 1 at head width 256 with 8 query heads per key-value head (Qwen4): 1, 2, 4 or 8, each
// with 8, 4, 2 or 1 of the query heads. Same bits for every value. |env| is MLX_OMARCHY_SDPA_SPLIT_SHARE and overrides; any other value means 1.
//   G14C (Apple M2 Max), both passes, 16 query and 2 key-value heads: 4 is 1.65x at 768 keys, 1.66x at 1024, 1.49x at 1536 and 1.37x at 2048; 2 is
//   1.23x at 3072 and 1.17x at 4096; at 8192 keys the repeated K and V reads make every share slower (receipts/2026-12-26-g14c-sdpa-r8-head-share).
//   G13C (Apple M1 Max) with Mesa ea19aab59df4: 4 is 1.68x at 320 keys and 1.54x at 1024; 2 is 1.30x at 2048 and 1.16x at 4096. Mesa a47a8a6766
//   compiles the build with 8 heads to three times the code, and there the gain is 8.8x to 11.7x (receipts/2026-12-27-g13c-sdpa-r8-head-share).
inline uint32_t sdpa_split_head_share(const char* env, const std::string& device_name, uint32_t k_len) {
  if (env != nullptr) {
    const uint32_t share = static_cast<uint32_t>(std::strtoul(env, nullptr, 10));
    return share == 2u || share == 4u || share == 8u ? share : 1u;
  }
  if (device_name.find("G14C") != std::string::npos) return k_len <= 2048u ? 4u : k_len <= 4096u ? 2u : 1u;
  if (device_name.find("G13C") != std::string::npos) return k_len <= 1024u ? 4u : k_len <= 4096u ? 2u : 1u;
  return 1u;
}

} // namespace mlx::core::omarchy
