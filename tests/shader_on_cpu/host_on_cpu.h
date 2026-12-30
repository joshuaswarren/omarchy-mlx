// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT
//
// What the code cut out of primitives.cpp needs from the backend. A driver adds its own
// omarchy::ComputeKernel and omarchy::Encoder.

#pragma once

#include "glsl_on_cpu.h"

#include <stdexcept>

namespace mlx::core {

struct Dtype {
  enum class Val { uint16, uint32, int32, float16, bfloat16, float32 } val;
  size_t bytes;
  constexpr operator Val() const { return val; }
};
constexpr Dtype uint16{Dtype::Val::uint16, 2}, uint32{Dtype::Val::uint32, 4}, int32{Dtype::Val::int32, 4};
constexpr Dtype float16{Dtype::Val::float16, 2}, bfloat16{Dtype::Val::bfloat16, 2}, float32{Dtype::Val::float32, 4};

using Shape = std::vector<int>;

namespace omarchy {
struct VulkanBuffer {
  cpu::Memory* buffer;
};
} // namespace omarchy

struct array : cpu::array {
  Dtype type{uint32};
  array() = default;
  array(const Shape& shape, Dtype dtype, std::nullptr_t, const std::vector<int>&) : type(dtype) {
    count = 1;
    for (int n : shape) {
      count *= static_cast<size_t>(n);
    }
    item = dtype.bytes;
  }
  Dtype dtype() const { return type; }
  Shape shape() const { return {static_cast<int>(count)}; }
  std::vector<int64_t> strides() const { return {1}; }
  struct Handle {
    omarchy::VulkanBuffer* block;
    void* ptr() const { return block; }
  };
  Handle buffer() const {
    block.buffer = memory.get();
    return {&block};
  }
  // New memory holds all-ones, a NaN, and reading it before a write is a fault.
  void set_data(size_t bytes) {
    first = 0;
    memory = std::make_shared<cpu::Memory>();
    memory->words.assign((bytes + 3) / 4, 0xffffffffu);
    memory->writes.assign(memory->words.size() * 2, 0);
    memory->fresh = true;
  }
  struct Flags {
    bool contiguous, row_contiguous, col_contiguous;
  };
  void set_data(size_t bytes, size_t, const std::vector<int64_t>&, Flags, int64_t) { set_data(bytes); }

 private:
  mutable omarchy::VulkanBuffer block{};
};

// A view that starts at element `first`, with other numbers around it.
template <typename T, typename Value>
array make(size_t count, size_t first, Value value) {
  array a;
  a.count = count;
  a.item = sizeof(T);
  a.first = first;
  a.memory = std::make_shared<cpu::Memory>();
  auto& words = a.memory->words;
  words.resize(((first + count) * sizeof(T) + 3) / 4 + 4);
  for (size_t i = 0; i < words.size(); ++i) {
    words[i] = cpu::mix(~uint64_t{i});
  }
  a.memory->writes.assign(words.size() * 2, 0);
  for (size_t i = 0; i < count; ++i) {
    const T v = value(i);
    std::memcpy(reinterpret_cast<char*>(words.data()) + (first + i) * sizeof(T), &v, sizeof(T));
  }
  return a;
}

template <typename T>
T* data(const array& a) {
  return reinterpret_cast<T*>(a.memory->words.data()) + a.first;
}

// 16-bit halves of an array that were not written exactly once.
inline size_t bad_writes(const array& a) {
  size_t bad = 0;
  for (size_t half = a.offset() / 2; half < (a.offset() + a.nbytes()) / 2; ++half) {
    bad += a.memory->writes[half] != 1;
  }
  return bad;
}

inline size_t allocate_omarchy(size_t bytes) {
  return bytes;
}

namespace omarchy {

#include "compute_params.inc"

struct ComputeBinding {
  const cpu::array* view;
  const void* buffer;
  operator const cpu::array*() const { return view; }
};
inline uint32_t kMaxComputeGroupCountX = 65535; // a test lowers it to get fewer workgroups than rows

[[noreturn]] inline void unsupported(const std::string& what, const array&) {
  throw std::invalid_argument(what);
}

} // namespace omarchy

inline omarchy::ComputeBinding binding(const array& a) {
  return {&a, a.memory.get()};
}
inline uint32_t checked_u32(size_t value, const std::string& name, const array& out) {
  if (value > UINT32_MAX) {
    omarchy::unsupported(name + " with more than UINT32_MAX elements", out);
  }
  return static_cast<uint32_t>(value);
}
inline uint32_t checked_item_offset(const array& a, size_t, const std::string& name, const array& out) {
  return checked_u32(a.first, name, out);
}

} // namespace mlx::core
