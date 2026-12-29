// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT
//
// The bf16 cooperative-matrix prefill route of QuantizedMatmul::eval_gpu, for
// tests/test_qmm_coopmat_tiles_on_cpu.py. The .inc files are cut out of the backend, so the kernel, the
// push constants, the row split and the grid come from the shipped code. This file supplies only the
// names that code uses, and prints each dispatch instead of recording it.

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <map>
#include <numeric>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "mlx/backend/omarchy/qmm_out_rows.h"

enum Dtype { float16, bfloat16, float32 };
struct array {
  Dtype type;
  explicit array(Dtype type) : type(type) {}
  array(int, Dtype type, std::nullptr_t, std::initializer_list<int>) : type(type) {}
  Dtype dtype() const { return type; }
  size_t itemsize() const { return type == float32 ? 4 : 2; }
  int shape() const { return 0; }
};

namespace mlx::core::omarchy {
inline std::map<std::string, std::string> environment;
inline const char* env_str(const char* name) {
  const auto it = environment.find(name);
  return it == environment.end() ? nullptr : it->second.c_str();
}
struct CapabilityReport {
  std::string device_name;
  bool cooperative_matrix_f32_8{true};
  uint32_t subgroup_size{32};
  uint32_t max_compute_work_group_invocations{1024};
  std::array<uint32_t, 3> max_compute_work_group_size{1024, 1024, 1024};
  uint32_t max_compute_shared_memory_size{32768};
  uint64_t max_storage_buffer_range{(1ull << 31) - 1};
  uint64_t min_storage_buffer_offset_alignment{16};
  bool cooperative_matrix_f16_8{false};
  bool shader_float16{false};
  bool storage_buffer_16bit_access{false};
  bool shader_int16{false};
};
#include "compute_kernel.inc"
#include "compute_params.inc"
inline const char* kernel_name(ComputeKernel kernel) {
  switch (kernel) {
#include "kernel_names.inc"
    default:
      return "another_kernel";
  }
}
} // namespace mlx::core::omarchy
#include "tile_select.inc"

namespace omarchy {
using namespace mlx::core::omarchy;
inline uint32_t kMaxComputeGroupCountX = 65535; // a case can lower it
struct ComputeBinding {
  const char* buffer;
  uint64_t offset{0}, range{0};
  const void* owner{nullptr};
};
struct Device {
  CapabilityReport caps;
  const CapabilityReport& capabilities() const { return caps; }
  const CapabilityReport& hardware_capabilities() const { return caps; }
};
struct CommandEncoder {
  Device dev;
  Device& device() { return dev; }
  void dispatch_compute(
      ComputeKernel kernel,
      std::span<const ComputeBinding> bindings,
      const ComputeParams& params,
      uint32_t x,
      uint32_t y,
      uint32_t) {
    std::printf(
        "%s %s %llu %llu %u %u", kernel_name(kernel), bindings[0].buffer,
        static_cast<unsigned long long>(bindings.back().offset),
        static_cast<unsigned long long>(bindings.back().range), x, y);
    // The push constant as raw words: the shader's own declaration reads them back.
    static_assert(sizeof(ComputeParams) % 4 == 0);
    std::array<uint32_t, sizeof(ComputeParams) / 4> words;
    std::memcpy(words.data(), &params, sizeof(params));
    for (uint32_t word : words) {
      std::printf(" %u", word);
    }
    std::printf(";");
  }
};
[[noreturn]] inline void unsupported(const std::string& what, const array&) {
  throw std::runtime_error(what);
}
namespace capsim {
template <typename... Args>
void require_backed(Args&&...) {}
} // namespace capsim
} // namespace omarchy

inline omarchy::ComputeBinding binding(const array& a) {
  return {a.type == float32 ? "x_f32" : "x_bf16"};
}

#include "split.inc"
#include "format_kernels.inc"

struct QuantizedMatmul {
  int bits_, group_size_;
  void route(
      omarchy::CommandEncoder& encoder,
      const array& out,
      const array& x_d,
      const std::vector<omarchy::ComputeBinding>& bindings,
      omarchy::ComputeParams params) {
    const auto& coopmat_caps = encoder.device().capabilities();
    const bool rb_enabled = true, coopmat_reachable = true;
    const bool q4_g64_transpose = bits_ == 4 && group_size_ == 64;
    const std::string tag = "route";
#include "route.inc"
    throw std::runtime_error("the route declined the call");
  }
};

// One case for each line: bits, group, batch, own weights for each matrix, M, N, K, rows that fit one
// binding (0: all), workgroup limit, first element of x, w, scales, biases and output, NAME=VALUE pairs
// joined by commas or "-", device name.
int main() {
  for (std::string line; std::getline(std::cin, line);) {
    std::istringstream in(line);
    QuantizedMatmul op;
    uint32_t batch, own, m, n, k, fit, limit;
    omarchy::ComputeParams params{};
    std::string env;
    in >> op.bits_ >> op.group_size_ >> batch >> own >> m >> n >> k >> fit >> limit >> params.lhs_offset >>
        params.rhs_offset >> params.aux_offset >> params.aux_size >> params.output_offset >> env >> std::ws;
    omarchy::CommandEncoder encoder;
    std::getline(in, encoder.dev.caps.device_name);
    omarchy::environment.clear();
    for (std::istringstream pairs(env == "-" ? "" : env); std::getline(pairs, env, ',');) {
      omarchy::environment[env.substr(0, env.find('='))] = env.substr(env.find('=') + 1);
    }
    omarchy::kMaxComputeGroupCountX = limit;
    if (fit != 0) {
      encoder.dev.caps.max_storage_buffer_range = uint64_t{fit} * n * 2;
    }
    params.count = params.output_size = batch * m * n;
    params.matrix_m = m;
    params.matrix_n = n;
    params.matrix_k = k;
    params.shape[0] = batch;
    params.shape[1] = own ? n * k * op.bits_ / 32 : 0;
    params.shape[2] = own ? n * k / op.group_size_ : 0;
    const uint64_t out_bytes = (uint64_t{params.output_offset} + batch * m * n) * 2;
    try {
      op.route(
          encoder, array(bfloat16), array(bfloat16),
          {{"x_bf16"}, {"w"}, {"scales"}, {"biases"}, {"out", 0, out_bytes}}, params);
    } catch (const std::exception& error) {
      std::printf("refused %s", error.what());
    }
    std::printf("\n");
  }
}
