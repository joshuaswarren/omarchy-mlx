#pragma once

#include <cstdint>

namespace omarchy::bench {

struct Q4kGemvDevice {
  uint32_t subgroup_size;
  bool compute_subgroups;
  bool subgroup_basic;
  bool subgroup_arithmetic;
  bool shader_int8;
};

// The standalone gemv_q4k shader uses one 32-invocation workgroup and one
// subgroup reduction/elected writer per output pair. It has no cross-subgroup
// reduction. Keep the measured 32-lane contract, not a device-name allowlist.
constexpr const char* q4k_gemv_refusal(Q4kGemvDevice caps) {
  if (caps.subgroup_size != 32 || !caps.compute_subgroups ||
      !caps.subgroup_basic || !caps.subgroup_arithmetic) {
    return "gemv_q4k requires 32-lane compute subgroups with basic and arithmetic operations";
  }
  // The compiled shader declares Int8 even though its weight buffer is uint32.
  if (!caps.shader_int8) {
    return "gemv_q4k requires shaderInt8";
  }
  return nullptr;
}

} // namespace omarchy::bench
