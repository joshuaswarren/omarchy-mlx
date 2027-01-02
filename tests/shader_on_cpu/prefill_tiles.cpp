// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT
//
// Runs the QmmPrefillCoopmat tiles (qmm_coopmat.comp, qmm_coopmat_q236.comp) on the CPU: the shipped
// shaders, chosen and driven by the routes in primitives.cpp and the tile picker in qmm_prefill_select.h.
// The .inc files are cut from the sources by tests/test_qmm_prefill_tiles_on_cpu.py. Reads one case per
// line, prints one result per line.

#include "coopmat_on_cpu.h"
#include "host_on_cpu.h"

#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string_view>

// One namespace per build of the shader, named after its CMake target.
#include "kernel_builds.inc"

namespace cast {
#include "bf16_store.inc"
}

namespace mlx::core {

namespace omarchy {

#include "compute_kernel.inc"

struct CapabilityReport {
  std::string device_name;
  bool cooperative_matrix_f32_8{true};
  uint32_t subgroup_size{32};
  uint32_t max_compute_work_group_invocations{1024}, max_compute_work_group_size[3]{1024, 1024, 1024};
  uint32_t max_compute_shared_memory_size{32768};
  uint32_t subgroup_size_32_admitted_max_wg{0};
  bool subgroup_size_64_admitted{false};
  bool cooperative_matrix_f16_8{false};
  bool shader_float16{false};
  bool storage_buffer_16bit_access{false};
  bool shader_int16{false};
  std::set<std::string> cooperative_matrix_shapes; // only those that the 16x16 route asks for
};
CapabilityReport capabilities;
bool cooperative_matrix_advertises(const std::set<std::string>& shapes, const std::string& shape) {
  return shapes.count(shape) != 0;
}
std::string qmm_prefill_coopmat_shape_f16x16() {
  return "f16 16x16x16";
}
std::string qmm_prefill_coopmat16_bf16_shape() {
  return "bf16 16x16x16";
}
struct Device {
  const CapabilityReport& capabilities() const { return omarchy::capabilities; }
  const CapabilityReport& hardware_capabilities() const { return omarchy::capabilities; }
};

std::map<std::string, std::string> environment; // what the case sets
const char* env_str(const char* name) {
  const auto at = environment.find(name);
  return at == environment.end() ? nullptr : at->second.c_str();
}
// Same gate as env.h's: default off, MLX_OMARCHY_CAST_V4=1 selects it.
bool cast_bf16_f32_v4_default_part() {
  const char* env = env_str("MLX_OMARCHY_CAST_V4");
  return env != nullptr && env[0] == '1' && env[1] == '\0';
}
uint32_t compute_dispatch_group_count(uint32_t) {
  return 1;
}
namespace capsim {
template <typename... Args>
void require_backed(Args&&...) {}
} // namespace capsim

#include "prefill_select.inc"

std::string tile; // the kernel that ran
size_t shared_bytes;

struct Encoder {
  Device device() const { return {}; }
  void add_temporary(const array&) {}
  const array* find_widened_x_f32(const void*, uint32_t, size_t, Dtype) { return nullptr; }
  void note_widened_x_f32(const void*, uint32_t, size_t, const array&) {}
  template <typename Bindings>
  void dispatch_compute(
      ComputeKernel kernel,
      const Bindings& bindings,
      const ComputeParams& params,
      uint32_t groups_x,
      uint32_t groups_y = 1,
      uint32_t = 1) {
    const std::vector<const cpu::array*> views(bindings.begin(), bindings.end());
    if (kernel == ComputeKernel::CastBF16F32) {
      const auto* from = reinterpret_cast<const uint16_t*>(views[0]->memory->words.data());
      for (uint32_t i = 0; i < params.count; ++i) {
        views[2]->memory->words[params.output_offset + i] = uint32_t{from[params.lhs_offset + i]} << 16;
      }
      views[2]->memory->fresh = false;
      return;
    }
    tile = name_of(kernel);
    cpu::Shader& shader = shader_of(kernel);
    shared_bytes = 0;
    for (auto [data, size] : shader.shared) {
      shared_bytes += size;
    }
    if (shared_bytes > capabilities.max_compute_shared_memory_size) {
      cpu::fault("more shared memory than the device has");
    }
    shader.dispatch(views, &params, sizeof(params), groups_x, {}, groups_y);
  }
};

} // namespace omarchy

#include "decode_path_override.inc"
#include "format_kernel.inc"
#include "pack_batch_rows.inc"

// The split of an output over the binding limit has its own test (tests/test_prefill_decode_kernel_contracts.py).
template <typename Bindings, typename Fire>
void dispatch_qmm_out_rows(
    omarchy::Encoder&, const array&, const Bindings& bindings, const omarchy::ComputeParams& params, Fire&& fire) {
  fire(std::span<const omarchy::ComputeBinding>(bindings), qmm_pack_batch_rows(params));
}

template <typename Bindings>
uint32_t qmm_out_rows_per_piece(
    omarchy::Encoder&, const array&, const Bindings&, const omarchy::ComputeParams&) {
  return 0; // whole
}

// The route without cooperative matrices.
template <typename... Args>
void dispatch_qmm_tile(omarchy::Encoder&, const array& out, Args&&...) {
  omarchy::unsupported("the scalar tile", out);
}

void prefill(
    const array& x_d,
    const std::array<omarchy::ComputeBinding, 5>& bindings,
    const array& out,
    omarchy::ComputeParams params,
    int bits_,
    int group_size_) {
  const std::string tag = "QuantizedMatmul";
  omarchy::Encoder encoder;
  const auto& coopmat_caps = encoder.device().capabilities();
  const bool rb_enabled = true, tile_path = true, transpose_ = true, coopmat_disabled = false;
  const bool coopmat_shape_advertised = true, qmm_fma_reachable = false;
  const bool q4_g64_transpose = bits_ == 4 && group_size_ == 64;
  struct {
    int rows, k;
    int ndim() const { return 2; }
    int shape(int axis) const { return axis == -1 ? k : rows; }
  } x{static_cast<int>(params.matrix_m), static_cast<int>(params.matrix_k)};
#include "coopmat_gate.inc"
  if (!coopmat_reachable) {
    // Parts without the f32 8x8x8 shape.
    const uint32_t cmat16_min_m = omarchy::qmm_cmat16_min_m_requested(coopmat_caps.device_name);
#include "prefill_route_16x16.inc"
    omarchy::unsupported("no coopmat tile", out);
  }
#include "prefill_route.inc"
#include "prefill_route_f16.inc"
}

} // namespace mlx::core

using namespace mlx::core;

// +-[1, 2) * 2^exponent as bf16.
uint16_t bf16(uint64_t seed, int exponent) {
  const uint32_t m = cpu::mix(seed);
  return static_cast<uint16_t>((m & 0x807fu) | static_cast<uint32_t>(127 + exponent + int((m >> 16) % 5) - 2) << 7);
}
// The same as f16, which has 10 fraction bits and 5 exponent bits.
uint16_t f16(uint64_t seed, int exponent) {
  const uint32_t m = cpu::mix(seed);
  return static_cast<uint16_t>((m & 0x83ffu) | static_cast<uint32_t>(15 + exponent + int((m >> 16) % 5) - 2) << 10);
}

// device, rows, columns, K, batch, 1 if the batch shares its weights, bits, group size, type of all but the
// weights, first elements of x, w, scales, biases and output, then any NAME=VALUE for the environment
// -> kernel, shared bytes, wrong elements, bad writes
void tile_case(const std::string& device, std::istream& in) {
  std::string type;
  size_t m, n, k, batch, first[5];
  int shared_weights, bits, group;
  in >> m >> n >> k >> batch >> shared_weights >> bits >> group >> type;
  const bool half = type == "f16";
  const auto random = half ? f16 : bf16;
  auto widen = [&](uint16_t v) { return half ? float(std::bit_cast<float16_t>(v)) : uintBitsToFloat(uint(v) << 16); };
  auto store = [&](float v) { return half ? std::bit_cast<uint16_t>(float16_t(v)) : cast::bf16_store(v); };
  for (size_t& f : first) {
    in >> f;
  }
  omarchy::capabilities = {device};
  // An AMD part, by its RADV name: only the f16 16x16x16 shape. "small" allows workgroups of 128.
  if (device.find("GFX") != std::string::npos) {
    omarchy::capabilities.cooperative_matrix_f32_8 = false;
    omarchy::capabilities.cooperative_matrix_shapes = {omarchy::qmm_prefill_coopmat_shape_f16x16()};
    if (device.find("small") != std::string::npos) {
      omarchy::capabilities.max_compute_work_group_invocations = 128;
    }
  }
  omarchy::tile.clear();
  omarchy::environment.clear();
  for (std::string setting; in >> setting;) {
    const size_t equals = setting.find('=');
    omarchy::environment[setting.substr(0, equals)] = setting.substr(equals + 1);
  }
  const size_t weights = shared_weights ? 1 : batch;
  const size_t row_words = k * bits / 32, row_groups = k / group;
  const array x = make<uint16_t>(batch * m * k, first[0], [&](size_t i) { return random(i, 0); });
  const array w = make<uint32_t>(weights * n * row_words, first[1], [](size_t i) { return cpu::mix(i + (1ull << 40)); });
  const size_t groups = weights * n * row_groups;
  const array scales = make<uint16_t>(groups, first[2], [&](size_t i) { return random(i + (2ull << 40), -4); });
  const array biases = make<uint16_t>(groups, first[3], [&](size_t i) { return random(i + (3ull << 40), -1); });
  array out = make<uint16_t>(batch * m * n, first[4], [](size_t) { return 0x7fc0; });
  array typed_x = x;
  typed_x.type = out.type = half ? float16 : bfloat16;

  omarchy::ComputeParams params;
  params.count = batch * m * n;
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
  prefill(typed_x, {binding(typed_x), binding(w), binding(scales), binding(biases), binding(out)}, out, params, bits, group);

  // The 16x16x16 tiles multiply f16 operands and add in f32.
  const bool f16_operands = omarchy::tile.starts_with("QmmPrefillCoopmat16BF16");
  size_t wrong = 0;
  std::vector<float> column(k);
  for (size_t b = 0; b < batch; ++b) {
    for (size_t c = 0; c < n; ++c) {
      const size_t row = (shared_weights ? 0 : b * n) + c;
      for (size_t i = 0; i < k; ++i) {
        // Bit by bit: a 3-bit or 6-bit value can lie across two words.
        uint32_t q = 0;
        for (size_t bit = 0; bit < size_t(bits); ++bit) {
          const size_t at = i * bits + bit;
          q |= (data<uint32_t>(w)[row * row_words + at / 32] >> (at % 32) & 1u) << bit;
        }
        const size_t g = row * row_groups + i / group;
        column[i] = widen(data<uint16_t>(scales)[g]) * float(q) + widen(data<uint16_t>(biases)[g]);
        if (f16_operands) { // The activations made here are exact in f16.
          column[i] = float16_t(column[i]);
        }
      }
      for (size_t r = 0; r < m; ++r) {
        float sum = 0;
        for (size_t i = 0; i < k; ++i) {
          sum = std::fma(widen(data<uint16_t>(x)[(b * m + r) * k + i]), column[i], sum);
        }
        wrong += data<uint16_t>(out)[(b * m + r) * n + c] != store(sum);
      }
    }
  }
  std::cout << omarchy::tile << " " << omarchy::shared_bytes << " " << wrong << " " << bad_writes(out);
}

// cast lhs_offset output_offset count kind
// -> "cast-v4", differing output elements, badly-written halves of the v4 output
void cast_case(std::istream& in) {
  std::string kind;
  size_t lhs_offset, output_offset, count;
  in >> lhs_offset >> output_offset >> count >> kind;
  omarchy::environment.clear();
  // NaN, the infinities, a denormal, the zeros, the largest magnitude.
  static const uint16_t specials[] = {
      0x7fc0, 0x7f80, 0xff80, 0x0001, 0x8000, 0x0000, 0x7f7f, 0x8080, 0x3f80, 0xffff};
  const array x = make<uint16_t>(count, lhs_offset, [&](size_t i) {
    return kind == "specials" ? specials[i % (sizeof(specials) / sizeof(*specials))]
                              : static_cast<uint16_t>(cpu::mix(i + 0x9e3779b97f4a7c15ull));
  });
  array ref = make<float>(count, output_offset, [](size_t) { return 0.0f; });
  array got = make<float>(count, output_offset, [](size_t) { return 0.0f; });
  ref.type = got.type = float32;
  omarchy::ComputeParams params{};
  params.count = count;
  params.lhs_offset = lhs_offset;
  params.output_offset = output_offset;
  omarchy::Encoder encoder;
  const std::array<omarchy::ComputeBinding, 3> to_ref{binding(x), binding(x), binding(ref)};
  encoder.dispatch_compute(omarchy::ComputeKernel::CastBF16F32, to_ref, params, 2);
  const std::array<omarchy::ComputeBinding, 3> to_got{binding(x), binding(x), binding(got)};
  encoder.dispatch_compute(omarchy::ComputeKernel::CastBF16F32V4, to_got, params, 2);
  size_t diffs = 0;
  for (size_t i = 0; i < count; ++i) {
    diffs += data<uint32_t>(ref)[i] != data<uint32_t>(got)[i];
  }
  std::cout << "cast-v4 " << omarchy::shared_bytes << " " << diffs << " " << bad_writes(got);
}

int main() {
  for (std::string line; std::getline(std::cin, line);) {
    std::istringstream in(line);
    cpu::faults.clear();
    try {
      std::string head;
      in >> head;
      if (head == "cast") {
        cast_case(in);
      } else {
        tile_case(head, in);
      }
    } catch (const std::invalid_argument& refused) {
      std::cout << "refused: " << refused.what();
    }
    for (const std::string& fault : cpu::faults) {
      std::cout << " | " << fault;
    }
    std::cout << std::endl;
  }
}
