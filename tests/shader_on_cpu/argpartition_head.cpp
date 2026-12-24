// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT
//
// Runs argpartition_head.comp on the CPU for tests/test_argpartition_head_on_cpu.py. host.inc is the
// block of dispatch_sort_wide() in primitives.cpp that sizes the scratch arrays, clears one of them and
// makes the four dispatches; shader.inc is the shipped shader after as_cxx(). This file supplies the
// names they use, the input rows, and a stable sort to compare with.
//
// Workgroups run one after another, in a shuffled order when there is one row. They never interleave.

#include <algorithm>
#include <cstdio>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>

#include "glsl_on_cpu.h"

inline void memoryBarrierBuffer() {}
enum { gl_ScopeDevice, gl_StorageSemanticsBuffer, gl_SemanticsAcquireRelease };
template <typename Place, typename... Semantics>
uint atomicAdd(Place&& place, uint value, Semantics...) {
  const uint before = place;
  place = before + value;
  return before;
}

namespace head {
#include "shader.inc"
} // namespace head

enum Dtype { float32, uint32 };
struct Shape {
  int words;
};
struct Allocation {
  size_t bytes;
};
inline Allocation allocate_omarchy(size_t bytes) {
  return {bytes};
}

namespace omarchy {
struct VulkanBuffer {
  cpu::Memory* buffer;
};
} // namespace omarchy

struct array : cpu::array {
  Dtype type;
  omarchy::VulkanBuffer storage{};
  array(size_t count, Dtype type, size_t first) : cpu::array{nullptr, count, 4, first}, type(type) {}
  array(Shape shape, Dtype type, std::nullptr_t, std::initializer_list<int>) : array(shape.words, type, 0) {}
  Dtype dtype() const { return type; }
  void set_data(Allocation allocation) {
    // Fresh memory holds other numbers, as a recycled block does.
    memory = std::make_shared<cpu::Memory>();
    memory->words.resize(first + allocation.bytes / 4 + 64);
    memory->writes.resize(memory->words.size() * 2);
    for (size_t i = 0; i < memory->words.size(); ++i) {
      memory->words[i] = cpu::mix(i + 1);
    }
    storage.buffer = memory.get();
  }
  struct Handle {
    void* pointer;
    void* ptr() const { return pointer; }
  };
  Handle buffer() { return {&storage}; }
};

inline uint32_t checked_u32(size_t value, const char*, const array&) {
  if (value > std::numeric_limits<uint32_t>::max()) {
    cpu::fault("a count is over 32 bits");
  }
  return static_cast<uint32_t>(value);
}
inline uint32_t checked_item_offset(const array& a, size_t, const char*, const array&) {
  return static_cast<uint32_t>(a.first);
}

namespace omarchy {
#include "compute_params.inc"
#include "index_span.inc"
enum class ComputeKernel { ArgPartitionHeadF32 };
using ComputeBinding = const cpu::array*;
struct Capabilities {
  uint32_t max_compute_work_group_invocations{1024};
  uint32_t max_compute_work_group_size[3]{1024, 1024, 1024};
  uint32_t max_compute_shared_memory_size{32768};
};
struct Device {
  Capabilities caps;
  const Capabilities& capabilities() const { return caps; }
};
inline bool flag = true;
inline bool env_flag(const char*) {
  return flag;
}
struct CommandEncoder {
  Device dev;
  uint32_t dispatches{0}, seed{0};
  Device& device() { return dev; }
  void add_temporary(const array&) {}
  void fill_buffer(cpu::Memory* memory, uint32_t value, size_t bytes, size_t offset) {
    std::fill_n(memory->words.begin() + offset / 4, bytes / 4, value);
  }
  void dispatch_compute(
      ComputeKernel, const std::array<ComputeBinding, 5>& bindings, const ComputeParams& params, uint32_t x, uint32_t y) {
    ++dispatches;
    size_t shared = 0;
    for (auto [data, size] : head::shader.shared) {
      shared += size;
    }
    if (shared > dev.caps.max_compute_shared_memory_size) {
      cpu::fault("more workgroup memory than the device has");
    }
    std::vector<uint> order;
    if (y == 1) {
      order.resize(x);
      for (uint i = 0; i < x; ++i) {
        order[i] = i;
      }
      std::shuffle(order.begin(), order.end(), std::mt19937(seed + dispatches));
    }
    head::shader.dispatch(bindings, &params, sizeof(params), x, order, y);
  }
};
} // namespace omarchy

inline omarchy::ComputeBinding binding(const array& a) {
  return &a;
}

// False when the host leaves the call to the sort.
bool dispatch(omarchy::CommandEncoder& encoder, const array& src, array& out, size_t rows, int row_length, int kth) {
  const char* name = "ArgPartition";
  const bool argsort = true;
  [&] {
#include "host.inc"
  }();
  return encoder.dispatches != 0;
}

float element(const std::string& kind, int i, int n, std::mt19937& random) {
  constexpr float inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
  const float u = static_cast<float>(random() >> 8) * 0x1p-24f;
  if (kind == "random") return u * 2.0f - 1.0f;
  if (kind == "descending") return static_cast<float>(-i);
  if (kind == "equal") return 1.5f;
  if (kind == "few") return std::floor(u * 5.0f);
  if (kind == "zeros") return u < 0.5f ? 0.0f : -0.0f;
  if (kind == "subnormal") return (u - 0.5f) * 1e-38f;
  if (kind == "qsa") return i >= n - n / 3 ? inf : -std::max(0.0f, u - 0.6f); // blocks past the query at +inf
  if (kind == "mostly_nan") return i % 997 == 0 ? 1.0f : nan;
  if (kind == "special") return u < 0.25f ? nan : u < 0.5f ? inf : u < 0.75f ? -inf : 0.0f;
  std::cerr << "unknown kind " << kind << "\n";
  std::exit(2);
}

// One case for each line: kind, rows, row length, k, first element of the input and of the output, seed,
// then the flag and the device's workgroup invocations, workgroup size and workgroup memory.
// Prints "ok", "sort" when the host declines, or what is wrong.
int main() {
  for (std::string line; std::getline(std::cin, line);) {
    std::istringstream in(line);
    std::string kind;
    size_t rows, src_first, out_first;
    int n, k;
    omarchy::CommandEncoder encoder;
    auto& caps = encoder.dev.caps;
    in >> kind >> rows >> n >> k >> src_first >> out_first >> encoder.seed >> omarchy::flag >>
        caps.max_compute_work_group_invocations >> caps.max_compute_work_group_size[0] >>
        caps.max_compute_shared_memory_size;
    std::mt19937 random(encoder.seed);
    array src(rows * n, float32, src_first), out(rows * n, uint32, out_first);
    src.set_data({src.nbytes()});
    std::vector<float> values(rows * n);
    for (size_t i = 0; i < values.size(); ++i) {
      values[i] = element(kind, static_cast<int>(i % n), n, random);
    }
    std::memcpy(src.memory->words.data() + src_first, values.data(), values.size() * 4);

    cpu::faults.clear();
    if (!dispatch(encoder, src, out, rows, n, k - 1)) {
      std::cout << "sort" << std::endl;
      continue;
    }
    std::set<std::string> problems = cpu::faults;
    if (encoder.dispatches != 4) {
      problems.insert("not 4 dispatches");
    }
    for (size_t r = 0; r < rows; ++r) {
      const float* row = values.data() + r * n;
      const uint32_t* got = out.memory->words.data() + out_first + r * n;
      std::vector<uint32_t> want(n);
      for (int i = 0; i < n; ++i) {
        want[i] = i;
      }
      std::stable_sort(want.begin(), want.end(), [&](uint32_t a, uint32_t b) {
        return std::isnan(row[b]) ? !std::isnan(row[a]) : row[a] < row[b]; // NaN last, -0 equals +0
      });
      if (!std::equal(got, got + k, want.begin())) {
        problems.insert("the head differs from a stable sort");
      }
      std::vector<int> seen(n);
      for (int i = 0; i < n; ++i) {
        if (got[i] < static_cast<uint32_t>(n)) {
          ++seen[got[i]];
        }
        if (out.memory->writes[(out_first + r * n + i) * 2] != 1) {
          problems.insert("an output is not written once");
        }
      }
      if (std::count(seen.begin(), seen.end(), 1) != n) {
        problems.insert("the row is not a permutation");
      }
    }
    std::string report;
    for (const auto& problem : problems) {
      report += (report.empty() ? "" : "; ") + problem;
    }
    std::cout << (report.empty() ? "ok" : report) << std::endl;
  }
}
