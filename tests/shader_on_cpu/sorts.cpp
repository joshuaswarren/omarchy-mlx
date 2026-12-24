// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT
//
// Runs the radix sorts (and the head select, when the tree has it) on the CPU: the shipped shaders,
// chosen and driven by the code of dispatch_sort_wide in primitives.cpp. The .inc files are cut from
// the sources by tests/test_long_row_sorts_on_cpu.py. Reads one case per line, prints one result per line.

#include "host_on_cpu.h"

#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>

// One namespace per build of a shader, named after its CMake target.
#include "kernel_builds.inc"

namespace mlx::core {

constexpr size_t kSortMaxRowLength = 1024;
constexpr uint32_t VK_SUBGROUP_FEATURE_BALLOT_BIT = 8;

namespace omarchy {

#include "compute_kernel.inc"
#include "index_span.inc"

struct Capabilities {
  uint32_t subgroup_size{32}, subgroup_size_32_admitted_max_wg{256}, subgroup_operations{0xff};
  uint32_t max_compute_work_group_invocations{1024}, max_compute_work_group_size[3]{1024, 1024, 1024};
  uint32_t max_compute_shared_memory_size{32768};
};
Capabilities capabilities;
struct Device {
  const Capabilities& capabilities() const { return omarchy::capabilities; }
  const Capabilities& hardware_capabilities() const { return omarchy::capabilities; }
};

size_t dispatches;
size_t shared_bytes; // the most that one of the dispatched kernels declares

struct Encoder {
  Device device() const { return {}; }
  void add_temporary(const array&) {}
  void fill_buffer(cpu::Memory* memory, uint32_t value, size_t bytes, size_t offset) {
    std::fill_n(memory->words.begin() + offset / 4, bytes / 4, value);
    memory->fresh = false;
  }
  template <size_t N>
  void dispatch_compute(
      ComputeKernel kernel,
      const std::array<ComputeBinding, N>& bindings,
      const ComputeParams& params,
      uint32_t groups_x,
      uint32_t groups_y = 1) {
    cpu::Shader& shader = shader_of(kernel);
    size_t bytes = 0;
    for (auto [data, size] : shader.shared) {
      bytes += size;
    }
    shared_bytes = std::max(shared_bytes, bytes);
    ++dispatches;
    const std::vector<const cpu::array*> views(bindings.begin(), bindings.end());
    shader.dispatch(views, &params, sizeof(params), groups_x, {}, groups_y);
  }
};

const char* env_str(const char*) {
  return nullptr;
}
bool env_flag(const char*) {
  return true;
}

namespace capsim {
void require_backed(Device, const Capabilities&, bool, const char*, const char*, bool) {}
} // namespace capsim

} // namespace omarchy

#include "select_float_kernel.inc"

// Returns false when neither radix route takes the row, as for the bitonic merge.
bool radix_sort(const array& src, array& out, bool argsort, size_t row_length) {
  const std::string name = "Sort";
  const size_t rows = src.size() / row_length;
  omarchy::Encoder encoder;
  bool taken = false;
  [&] {
#include "radix_routes.inc"
    taken = true; // no route returned
  }();
  return !taken;
}

#ifdef HEAD_SELECT
bool head_select(const array& src, array& out, int kth, size_t row_length) {
  const std::string name = "ArgPartition";
  const bool argsort = true;
  const size_t rows = src.size() / row_length;
  omarchy::Encoder encoder;
  bool taken = false;
  [&] {
#include "head_route.inc"
    taken = true;
  }();
  return !taken;
}
#endif

} // namespace mlx::core

using namespace mlx::core;

const std::map<std::string, Dtype> kDtypes{
    {"f32", float32}, {"f16", float16}, {"bf16", bfloat16}, {"i32", int32}, {"u32", uint32}};

uint32_t raw(const array& a, size_t i) {
  return a.itemsize() == 2 ? data<uint16_t>(a)[i] : data<uint32_t>(a)[i];
}

double value_of(Dtype type, uint32_t bits) {
  if (type == uint32) {
    return bits;
  }
  if (type == int32) {
    return static_cast<int32_t>(bits);
  }
  if (type == float16) {
    const double sign = bits & 0x8000u ? -1 : 1;
    const int exponent = (bits >> 10) & 31;
    const double fraction = (bits & 0x3ffu) / 1024.0;
    if (exponent == 31) {
      return fraction != 0 ? std::nan("") : sign * std::numeric_limits<double>::infinity();
    }
    return sign * (exponent ? std::ldexp(1 + fraction, exponent - 15) : std::ldexp(fraction, -14));
  }
  return std::bit_cast<float>(type == bfloat16 ? bits << 16 : bits);
}

// The order the backend promises: by value, -0 equal to +0, every NaN last, ties by position.
std::vector<uint32_t> stable_order(const array& a, size_t base, size_t n) {
  std::vector<double> values(n);
  for (size_t i = 0; i < n; ++i) {
    values[i] = value_of(a.dtype(), raw(a, base + i));
  }
  std::vector<uint32_t> order(n);
  std::iota(order.begin(), order.end(), 0u);
  std::stable_sort(order.begin(), order.end(), [&](uint32_t x, uint32_t y) {
    return std::isnan(values[y]) ? !std::isnan(values[x]) : values[x] < values[y];
  });
  return order;
}

array input(Dtype type, const std::string& kind, size_t n, size_t rows, size_t first) {
  const bool wide = type.bytes == 4;
  // As f32 or i32: +0, -0, inf, -inf, two NaNs, 1, -1, the smallest subnormals.
  const uint32_t special[] = {0, 0x80000000u, 0x7f800000u, 0xff800000u, 0x7fc00001u, 0xffc12345u,
                              0x3f800000u, 0xbf800000u, 1u, 0x80000001u};
  const uint32_t special_f16[] = {0, 0x8000u, 0x7c00u, 0xfc00u, 0x7e01u, 0xfe55u, 0x3c00u, 0xbc00u, 1u, 0x8001u};
  auto bits = [&](size_t i) -> uint32_t {
    const uint32_t noise = cpu::mix(i + (n << 24));
    const size_t column = i % n;
    if (kind == "ties") { // five values
      return special[noise % 5 == 4 ? 7 : noise % 5 == 3 ? 6 : 0] + (type == bfloat16 ? 0 : noise % 2);
    }
    if (kind == "equal") {
      return special[6];
    }
    if (kind == "down") {
      return wide ? static_cast<uint32_t>(n - column) : static_cast<uint32_t>((n - column) / 4) & 0x7bffu;
    }
    if (kind == "special") {
      return type == float16 ? special_f16[noise % 10] : special[noise % 10];
    }
    if (kind == "nans") { // about one number in 97, so a head of a few hundred ends in NaNs
      return noise % 97 == 0 ? special[noise % 5 == 0 ? 7 : 6] : special[4 + noise % 2];
    }
    if (kind == "scores") { // Qwen4 blocks: negated scores, many of them zero, then +inf past the query
      const float score = static_cast<float>(noise) * 0x1p-32f - 0.6f;
      return column >= n - n / 3 ? special[2] : std::bit_cast<uint32_t>(score > 0 ? -score : -0.0f);
    }
    return noise; // every bit pattern
  };
  array a = wide ? make<uint32_t>(n * rows, first, bits)
                 : make<uint16_t>(n * rows, first, [&](size_t i) {
                     const bool top = type == bfloat16 && kind != "bits" && kind != "down";
                     return static_cast<uint16_t>(top ? bits(i) >> 16 : bits(i));
                   });
  a.type = type;
  return a;
}

// dtype, indices or values, row length, rows, kind of input, first element
// -> dispatches, shared bytes, wrong elements, bad writes
void sort_case(std::istream& in) {
  std::string dtype, what, kind;
  size_t n, rows, first;
  in >> dtype >> what >> n >> rows >> kind >> first;
  const Dtype type = kDtypes.at(dtype);
  const bool argsort = what == "indices";
  const array src = input(type, kind, n, rows, first);
  array out({static_cast<int>(rows), static_cast<int>(n)}, argsort ? uint32 : type, nullptr, {});
  if (!radix_sort(src, out, argsort, n)) {
    std::cout << "merge";
    return;
  }
  size_t wrong = 0;
  for (size_t row = 0; row < rows; ++row) {
    const std::vector<uint32_t> want = stable_order(src, row * n, n);
    for (size_t i = 0; i < n; ++i) {
      wrong += raw(out, row * n + i) != (argsort ? want[i] : raw(src, row * n + want[i]));
    }
  }
  std::cout << omarchy::dispatches << " " << omarchy::shared_bytes << " " << wrong << " " << bad_writes(out);
}

// row length, rows, k, kind of input, first element
// -> dispatches, shared bytes, wrong picks, rows that are no permutation, bad writes
void head_case(std::istream& in) {
#ifdef HEAD_SELECT
  std::string kind;
  size_t n, rows, k, first;
  in >> n >> rows >> k >> kind >> first;
  const array src = input(float32, kind, n, rows, first);
  array out({static_cast<int>(rows), static_cast<int>(n)}, uint32, nullptr, {});
  if (!head_select(src, out, static_cast<int>(k) - 1, n)) {
    std::cout << "sort";
    return;
  }
  size_t wrong = 0, broken = 0;
  for (size_t row = 0; row < rows; ++row) {
    const std::vector<uint32_t> want = stable_order(src, row * n, n);
    for (size_t i = 0; i < k; ++i) {
      wrong += raw(out, row * n + i) != want[i];
    }
    std::vector<bool> seen(n);
    for (size_t i = 0; i < n; ++i) {
      const uint32_t index = raw(out, row * n + i);
      if (index < n) {
        seen[index] = true;
      }
    }
    broken += std::count(seen.begin(), seen.end(), true) != static_cast<ptrdiff_t>(n);
  }
  std::cout << omarchy::dispatches << " " << omarchy::shared_bytes << " " << wrong << " " << broken << " "
            << bad_writes(out);
#endif
}

int main() {
  std::map<std::string, void (*)(std::istream&)> kinds{{"sort", sort_case}, {"head", head_case}};
  for (std::string line; std::getline(std::cin, line);) {
    std::istringstream in(line);
    std::string kind;
    in >> kind;
    cpu::faults.clear();
    omarchy::dispatches = omarchy::shared_bytes = 0;
    omarchy::capabilities = {};
    if (kind == "limit") { // limit <shared memory bytes> <case>
      in >> omarchy::capabilities.max_compute_shared_memory_size >> kind;
    }
    try {
      kinds.at(kind)(in);
    } catch (const std::invalid_argument& refused) {
      std::cout << "refused: " << refused.what();
    }
    for (const std::string& fault : cpu::faults) {
      std::cout << " | " << fault;
    }
    std::cout << std::endl;
  }
}
