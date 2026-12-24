// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT
//
// Runs a compute shader on the CPU, one fiber per invocation, for shaders with 32-lane subgroups and
// local_size_x = CPU_LANES. as_cxx() in tests/test_kslab_sandwich_edge_cases.py turns the shipped GLSL
// into C++ that uses these names. It checks arithmetic, indexing and synchronization. It says nothing
// about a driver's compiler or about speed.
//
// Every buffer access is checked against the bytes of the array that is bound, not against its
// allocation: an access outside the view is a fault, also where a GPU would return a value.

#pragma once

#include <ucontext.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <span>
#include <string>
#include <utility>
#include <vector>

using uint = uint32_t;
struct uvec3 {
  uint x, y, z;
};

namespace cpu {

#ifndef CPU_LANES
#define CPU_LANES 256
#endif
constexpr uint kLanes = CPU_LANES;
constexpr uint kSubgroup = 32;

inline std::set<std::string> faults;
inline void fault(const std::string& what) {
  faults.insert(what);
}

inline uint32_t mix(uint64_t x) {
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
  return static_cast<uint32_t>(x ^ (x >> 31));
}

struct Memory {
  std::vector<uint32_t> words; // empty: word i is mix(i), for a trellis too large to allocate
  std::vector<uint8_t> writes; // per 16-bit half
  bool fresh{false}; // allocated by the host code and not filled: read only what a shader wrote
  uint64_t lowest{UINT64_MAX}, highest{0}; // bytes touched since the last reset
};

// The part of mlx::core::array that the host code uses.
struct array {
  std::shared_ptr<Memory> memory;
  size_t count{0}, item{0}, first{0};
  size_t size() const { return count; }
  size_t itemsize() const { return item; }
  size_t nbytes() const { return count * item; }
  size_t offset() const { return first * item; }
};

// --- fibers ---

struct Gate {
  uint arrived{0}, generation{0};
};
struct Lane {
  ucontext_t context;
  std::vector<char> stack;
  const Gate* gate;
  uint generation;
  bool done;
};
inline std::array<Lane, kLanes> lanes;
inline ucontext_t scheduler;
inline uint current;
inline Gate group_gate;
inline std::array<Gate, kLanes / kSubgroup> subgroup_gates;
inline float exchanged[kLanes / kSubgroup][2][kSubgroup];
inline uvec3 group_id, group_count;
inline void (*entry)();

inline void wait_at(Gate& gate, uint expected) {
  if (++gate.arrived == expected) {
    gate.arrived = 0;
    ++gate.generation;
    return;
  }
  Lane& lane = lanes[current];
  lane.gate = &gate;
  lane.generation = gate.generation;
  swapcontext(&lane.context, &scheduler);
}

inline float shuffle_xor(float value, uint mask) {
  const uint subgroup = current / kSubgroup, lane = current % kSubgroup;
  Gate& gate = subgroup_gates[subgroup];
  // Two sides: a lane that runs ahead to the next shuffle does not overwrite what others still read.
  float* side = exchanged[subgroup][gate.generation & 1u];
  side[lane] = value;
  wait_at(gate, kSubgroup);
  return side[lane ^ mask];
}

inline void trampoline() {
  entry();
  lanes[current].done = true;
}

inline void run_group(void (*body)(), uvec3 id, uvec3 count) {
  entry = body;
  group_id = id;
  group_count = count;
  group_gate = {};
  subgroup_gates = {};
  for (Lane& lane : lanes) {
    lane.stack.resize(64 << 10);
    lane.gate = nullptr;
    lane.done = false;
    getcontext(&lane.context);
    lane.context.uc_stack.ss_sp = lane.stack.data();
    lane.context.uc_stack.ss_size = lane.stack.size();
    lane.context.uc_link = &scheduler;
    makecontext(&lane.context, trampoline, 0);
  }
  uint left = kLanes;
  auto advance = [&](uint subgroup) {
    bool moved = false;
    for (uint i = subgroup * kSubgroup; i < (subgroup + 1) * kSubgroup; ++i) {
      Lane& lane = lanes[i];
      if (lane.done || (lane.gate && lane.gate->generation == lane.generation)) {
        continue;
      }
      moved = true;
      lane.gate = nullptr;
      current = i;
      swapcontext(&scheduler, &lane.context);
      left -= lane.done;
    }
    return moved;
  };
  while (left > 0) {
    bool moved = false;
    for (uint subgroup = 0; subgroup < kLanes / kSubgroup; ++subgroup) {
      // One subgroup runs as far as it can before the next one starts, so that a missing barrier shows.
      while (advance(subgroup)) {
        moved = true;
      }
    }
    if (!moved) {
      fault("invocations wait at different barriers");
      return;
    }
  }
}

// --- one shader: its bindings, push constants and shared memory ---

struct Shader {
  std::map<uint, std::function<void(const array&)>> bindings;
  std::vector<std::pair<void*, size_t>> shared;
  void* params{nullptr};
  size_t params_size{0};
  void (*body)(){nullptr};

  bool share(void* data, size_t size) {
    shared.emplace_back(data, size);
    return true;
  }
  bool define(void* data, size_t size, void (*main)()) {
    params = data;
    params_size = size;
    body = main;
    return true;
  }
  // only: the workgroups to run in the first row of the grid, the whole grid when it is empty.
  void dispatch(
      std::span<const array* const> arrays,
      const void* push,
      size_t push_size,
      uint groups,
      const std::vector<uint>& only = {},
      uint groups_y = 1) {
    // A shader may declare only the first fields of the host's push constants.
    if (arrays.size() != bindings.size() || push_size < params_size) {
      fault("binding count or push constant size differs between host and shader");
      return;
    }
    for (auto& [slot, bind] : bindings) {
      bind(*arrays[slot]);
    }
    std::memcpy(params, push, params_size);
    auto run = [&](uint x, uint y) {
      // Shared memory is undefined when a workgroup starts. All-ones is a NaN.
      for (auto [data, size] : shared) {
        std::memset(data, 0xff, size);
      }
      run_group(body, {x, y, 0}, {groups, groups_y, 1});
    };
    if (only.empty()) {
      for (uint y = 0; y < groups_y; ++y) {
        for (uint x = 0; x < groups; ++x) {
          run(x, y);
        }
      }
    }
    for (uint x : only) {
      run(x, 0);
    }
  }
};

template <typename T>
class Buffer {
 public:
  Buffer(Shader& shader, uint slot, std::string name) : name_(std::move(name)) {
    shader.bindings[slot] = [this](const array& a) {
      memory_ = a.memory.get();
      begin_ = a.offset();
      end_ = a.offset() + a.nbytes();
      if (sizeof(T) > a.itemsize()) { // 16-bit data read as words: a word may hold one element of it
        begin_ = begin_ / sizeof(T) * sizeof(T);
        end_ = (end_ + sizeof(T) - 1) / sizeof(T) * sizeof(T);
      }
    };
  }
  struct Element {
    Buffer& buffer;
    uint index;
    operator T() const { return buffer.load(index); }
    Element& operator=(T value) {
      buffer.store(index, value);
      return *this;
    }
  };
  Element operator[](uint index) { return {*this, index}; }

 private:
  bool touch(uint64_t byte, const char* how) {
    if (byte < begin_ || byte + sizeof(T) > end_) {
      fault(name_ + " " + how + " outside its array");
      return false;
    }
    memory_->lowest = std::min(memory_->lowest, byte);
    memory_->highest = std::max<uint64_t>(memory_->highest, byte + sizeof(T));
    return true;
  }
  T load(uint index) {
    const uint64_t byte = uint64_t{index} * sizeof(T);
    T value{};
    if (touch(byte, "read")) {
      if (memory_->words.empty()) {
        return static_cast<T>(mix(byte / 4));
      }
      std::memcpy(&value, reinterpret_cast<const char*>(memory_->words.data()) + byte, sizeof(T));
    }
    return value;
  }
  void store(uint index, T value) {
    const uint64_t byte = uint64_t{index} * sizeof(T);
    if (touch(byte, "write")) {
      std::memcpy(reinterpret_cast<char*>(memory_->words.data()) + byte, &value, sizeof(T));
      for (uint64_t half = byte / 2; half < (byte + sizeof(T)) / 2; ++half) {
        ++memory_->writes[half];
      }
    }
  }
  std::string name_;
  Memory* memory_{nullptr};
  uint64_t begin_{0}, end_{0};
};

} // namespace cpu

// --- GLSL names ---

#define gl_WorkGroupID (::cpu::group_id)
#define gl_NumWorkGroups (::cpu::group_count)
#define gl_LocalInvocationID (uvec3{::cpu::current, 0u, 0u})
#define gl_SubgroupID (::cpu::current / ::cpu::kSubgroup)
#define gl_SubgroupInvocationID (::cpu::current % ::cpu::kSubgroup)

inline void barrier() {
  cpu::wait_at(cpu::group_gate, cpu::kLanes);
}
inline void memoryBarrierShared() {}
inline float subgroupShuffleXor(float value, uint mask) {
  return cpu::shuffle_xor(value, mask);
}
inline uint floatBitsToUint(float value) {
  return std::bit_cast<uint>(value);
}
inline float uintBitsToFloat(uint value) {
  return std::bit_cast<float>(value);
}
inline float inversesqrt(float value) {
  return 1.0f / std::sqrt(value);
}
using std::isnan;
