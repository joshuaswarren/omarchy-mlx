// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT
//
// Runs the bf16 builds of the 16x16x16 prefill tiles (M5, RDNA4) on the CPU: the shipped shaders, chosen and
// driven by the route in primitives.cpp. The .inc files are cut from the sources by
// tests/test_qmm_prefill_tiles16_on_cpu.py. Reads one case per line, prints one result per line.

#include "coopmat16_on_cpu.h"
#include "host_on_cpu.h"

#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <sstream>

// One namespace per build of a shader, named after its CMake target.
#include "kernel_builds.inc"

namespace cast {
#include "bf16_store.inc"
}

#define MLX_OMARCHY_BF16_DIRECT

namespace mlx::core {

namespace omarchy {

#include "compute_kernel.inc"

struct Capabilities {
  std::string device_name;
  uint32_t max_compute_shared_memory_size{65536}, subgroup_size{32}, subgroup_size_32_admitted_max_wg{0};
  bool shader_int16{true};
  uint32_t max_compute_work_group_invocations{1024}, max_compute_work_group_size[3]{1024, 1024, 1024};
  bool storage_buffer_16bit_access{true}, vulkan_memory_model{true}, cooperative_matrix_bf16{true};
  bool cooperative_matrix_shapes{true}; // the device lists the bf16 16x16x16 shape
};
Capabilities capabilities;
struct Compute {
  uint32_t binding_limit() const { return 8; }
};
struct Device {
  const Capabilities& capabilities() const { return omarchy::capabilities; }
  const Capabilities& hardware_capabilities() const { return omarchy::capabilities; }
  Compute compute() const { return {}; }
};
bool qmm_prefill_coopmat16_bf16_shape() {
  return true;
}
bool cooperative_matrix_advertises(bool listed, bool) {
  return listed;
}

std::map<std::string, std::string> environment; // what the case sets
const char* env_str(const char* name) {
  const auto at = environment.find(name);
  return at == environment.end() ? nullptr : at->second.c_str();
}
namespace capsim {
template <typename... Args>
void require_backed(Args&&...) {}
} // namespace capsim

#include "device_rules.inc"

std::string tile; // the kernel that ran
size_t shared_bytes;

struct Encoder {
  Device device() const { return {}; }
  template <typename Bindings>
  void dispatch_compute(
      ComputeKernel kernel,
      const Bindings& bindings,
      const ComputeParams& params,
      uint32_t groups_x,
      uint32_t groups_y,
      uint32_t groups_z) {
    tile = name_of(kernel);
    cpu::Shader& shader = shader_of(kernel);
    shared_bytes = 0;
    for (auto [data, size] : shader.shared) {
      shared_bytes += size;
    }
    if (shared_bytes > capabilities.max_compute_shared_memory_size) {
      cpu::fault("more shared memory than the device has");
    }
    if (capabilities.subgroup_size != 32 && capabilities.subgroup_size_32_admitted_max_wg < shader.local_size) {
      cpu::fault("a larger workgroup than the device runs with 32 lanes");
    }
    const std::vector<const cpu::array*> views(bindings.begin(), bindings.end());
    shader.dispatch(views, &params, sizeof(params), groups_x, {}, groups_y, groups_z);
  }
};

} // namespace omarchy

#include "pack_batch_rows.inc"

// The split of an output over the binding limit has its own test (tests/test_qmm_split_row_tiles.py).
template <typename Bindings, typename Fire>
void dispatch_qmm_out_rows(
    omarchy::Encoder&, const array&, const Bindings& bindings, const omarchy::ComputeParams& params, Fire&& fire) {
  fire(std::span<const omarchy::ComputeBinding>(bindings), qmm_pack_batch_rows(params));
}

void prefill(
    const array& x_d,
    const array& scales_d,
    const array& biases_d,
    const std::array<omarchy::ComputeBinding, 5>& bindings,
    const array& out,
    omarchy::ComputeParams params,
    int bits_,
    int group_size_) {
  omarchy::Encoder encoder;
  const auto& coopmat_caps = encoder.device().capabilities();
  // What the lines before the gate decide for a transposed product of two or more rows.
  const bool tile_path = true, rb_enabled = true, coopmat_disabled = false, transpose_ = true;
  const bool nax_verify_candidate = false;
  const struct {
    int ndim() const { return 2; }
  } x;
  const int m = params.matrix_m, n = params.matrix_n, k = params.matrix_k;
#include "nax_gate.inc"
#include "nax_route.inc"
}

} // namespace mlx::core

using namespace mlx::core;

// +-[1, 2) * 2^exponent as bf16.
uint16_t bf16(uint64_t seed, int exponent) {
  const uint32_t m = cpu::mix(seed);
  return static_cast<uint16_t>((m & 0x807fu) | static_cast<uint32_t>(127 + exponent + int((m >> 16) % 5) - 2) << 7);
}
float widen(uint16_t v) {
  return uintBitsToFloat(uint(v) << 16);
}

// "device", shared memory, 0 or the largest workgroup with 32 lanes, 1 for 16-bit integers, most workgroups per
// axis, rows, columns, K, batch, 1 if the batch shares its weights, bits, group size, first elements of x, w,
// scales, biases and output, then any NAME=VALUE for the environment
// -> kernel, shared bytes, wrong elements, bad writes; or "other route"
void tile_case(std::istream& in) {
  auto& caps = omarchy::capabilities = {};
  size_t m, n, k, batch, first[5];
  int shared_weights, bits, group;
  in >> std::quoted(caps.device_name) >> caps.max_compute_shared_memory_size >> caps.subgroup_size_32_admitted_max_wg >>
      caps.shader_int16 >> omarchy::kMaxComputeGroupCountX >> m >> n >> k >> batch >> shared_weights >> bits >> group;
  caps.subgroup_size = caps.subgroup_size_32_admitted_max_wg ? 64 : 32;
  for (size_t& f : first) {
    in >> f;
  }
  cpu::cut_to_bf16 = caps.device_name.find("RADV") != std::string::npos;
  omarchy::tile.clear();
  omarchy::environment.clear();
  for (std::string setting; in >> setting;) {
    const size_t equals = setting.find('=');
    omarchy::environment[setting.substr(0, equals)] = setting.substr(equals + 1);
  }
  const size_t weights = shared_weights ? 1 : batch;
  const size_t row_words = k * bits / 32, row_groups = k / group;
  array x = make<uint16_t>(batch * m * k, first[0], [](size_t i) { return bf16(i, 0); });
  const array w = make<uint32_t>(weights * n * row_words, first[1], [](size_t i) { return cpu::mix(i + (1ull << 40)); });
  array scales = make<uint16_t>(weights * n * row_groups, first[2], [](size_t i) { return bf16(i + (2ull << 40), -4); });
  array biases = make<uint16_t>(weights * n * row_groups, first[3], [](size_t i) { return bf16(i + (3ull << 40), -1); });
  array out = make<uint16_t>(batch * m * n, first[4], [](size_t) { return 0x7fc0; });
  x.type = scales.type = biases.type = out.type = bfloat16;

  omarchy::ComputeParams params;
  params.count = batch * m * n;
  params.operation = bits;
  params.reduce_size = group;
  params.lhs_offset = first[0];
  params.rhs_offset = first[1];
  params.aux_offset = first[2];
  params.aux_size = first[3];
  params.output_offset = first[4];
  params.matrix_m = m;
  params.matrix_n = n;
  params.matrix_k = k;
  params.shape[0] = batch;
  params.shape[1] = shared_weights ? 0 : n * row_words;
  params.shape[2] = shared_weights ? 0 : n * row_groups;
  prefill(
      x, scales, biases, {binding(x), binding(w), binding(scales), binding(biases), binding(out)}, out, params, bits,
      group);
  if (omarchy::tile.empty()) {
    std::cout << "other route";
    return;
  }

  // Each weight is rounded to bf16, the products are added in ascending k, and the sum is rounded once.
  size_t wrong = 0;
  std::vector<float> column(k);
  for (size_t b = 0; b < batch; ++b) {
    for (size_t c = 0; c < n; ++c) {
      const size_t row = (shared_weights ? 0 : b * n) + c;
      for (size_t i = 0; i < k; ++i) {
        const size_t bit = i * bits;
        uint64_t word = data<uint32_t>(w)[row * row_words + bit / 32];
        if (bit % 32 + bits > 32) { // a 3 or 6-bit value can cross into the next word
          word |= uint64_t{data<uint32_t>(w)[row * row_words + bit / 32 + 1]} << 32;
        }
        const auto q = static_cast<float>(word >> (bit % 32) & ((1u << bits) - 1u));
        const size_t g = row * row_groups + i / group;
        column[i] = bfloat16_t(std::fma(q, widen(data<uint16_t>(scales)[g]), widen(data<uint16_t>(biases)[g])));
      }
      for (size_t r = 0; r < m; ++r) {
        float sum = 0;
        for (size_t i = 0; i < k; ++i) {
          sum = std::fma(widen(data<uint16_t>(x)[(b * m + r) * k + i]), column[i], sum);
        }
        wrong += data<uint16_t>(out)[(b * m + r) * n + c] != cast::bf16_store(sum);
      }
    }
  }
  std::cout << omarchy::tile << " " << omarchy::shared_bytes << " " << wrong << " " << bad_writes(out);
}

int main() {
  for (std::string line; std::getline(std::cin, line);) {
    std::istringstream in(line);
    cpu::faults.clear();
    try {
      tile_case(in);
    } catch (const std::invalid_argument& refused) {
      std::cout << "refused: " << refused.what();
    }
    for (const std::string& fault : cpu::faults) {
      std::cout << " | " << fault;
    }
    std::cout << std::endl;
  }
}
