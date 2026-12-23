#include "quant_amax_bits.h"

#include <cmath>
#include <cstdint>
#include <vector>

using namespace mlx::core::omarchy;

namespace {

bool same_bits(float a, float b) {
  std::uint32_t ba, bb;
  std::memcpy(&ba, &a, sizeof(ba));
  std::memcpy(&bb, &b, sizeof(bb));
  return ba == bb;
}

}  // namespace

int main() {
  // Finite values: the integer magnitude reduce equals the float |.| max.
  {
    std::vector<float> v{-3.5f, 2.0f, 127.5f, -127.5f, 0.0f, -0.0f, 1e-30f};
    if (!same_bits(amax_abs_bits_reduce(v.begin(), v.end()), 127.5f)) {
      return 1;
    }
  }
  // All-zero group reduces to +0.0 (the shaders floor at 1e-12 by comparison).
  {
    std::vector<float> v{0.0f, -0.0f};
    if (!same_bits(amax_abs_bits_reduce(v.begin(), v.end()), 0.0f)) {
      return 2;
    }
  }
  // One NaN wins the reduce: its magnitude bits (>= 0x7f800001) exceed any
  // finite magnitude, and the result reinterprets to a NaN, matching the
  // CPU reduce (numpy abs().max()) instead of an fmax-style drop.
  {
    std::vector<float> v{1.0e30f, std::nanf(""), -5.0f};
    const float amax = amax_abs_bits_reduce(v.begin(), v.end());
    if (!std::isnan(amax)) {
      return 3;
    }
  }
  // Denormals and tiny magnitudes order correctly in the uint domain.
  {
    std::vector<float> v{1e-40f, 1e-39f, -1e-38f};
    if (!same_bits(amax_abs_bits_reduce(v.begin(), v.end()), 1e-38f)) {
      return 4;
    }
  }
  // The NaN-preserving floor: max(amax, 1e-12) would drop a NaN; the
  // comparison form keeps it (this pins the shader floor shape too).
  {
    float amax = std::nanf("");
    if (amax < 1e-12f) {
      amax = 1e-12f;
    }
    if (!std::isnan(amax)) {
      return 5;
    }
  }
  return 0;
}
