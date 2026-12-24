// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT
//
// Runs Exl3GemvMr (single pass and K-slabs) and RMSNormSandwich on the CPU: the shipped shaders, driven
// by the push constant and dispatch code of primitives.cpp. The .inc files are cut from the sources by
// tests/test_kslab_sandwich_edge_cases.py. Reads one case per line, prints one result per line.

#include "glsl_on_cpu.h"

#include <iostream>
#include <sstream>
#include <stdexcept>

#include "mlx/backend/omarchy/exl3_kslab.h"

namespace single_pass {
#include "exl3_gemv_mr.inc"
}
namespace kslab_pass {
#define EXL3_KSLAB 1
#include "exl3_gemv_mr.inc"
#undef EXL3_KSLAB
} // namespace kslab_pass
namespace sandwich {
#include "rms_norm_sandwich.inc"
}
namespace row_sum {
#include "reduce_row.inc"
}
namespace cast {
#include "bf16_store.inc"
}
namespace reference {
#include "exl3_reference.inc"
}

// --- what the host code of primitives.cpp needs ---

namespace mlx::core {

constexpr size_t float32 = 4;

struct array : cpu::array {
  array() = default;
  array(const std::vector<int>& shape, size_t itemsize, std::nullptr_t, const std::vector<int>&) {
    count = 1;
    for (int n : shape) {
      count *= static_cast<size_t>(n);
    }
    item = itemsize;
  }
  // New memory holds all-ones, a NaN: a sum that starts from it is wrong in every bit.
  void set_data(size_t bytes) {
    memory = std::make_shared<cpu::Memory>();
    memory->words.assign((bytes + 3) / 4, 0xffffffffu);
    memory->writes.assign(memory->words.size() * 2, 0);
  }
};

size_t allocate_omarchy(size_t bytes) {
  return bytes;
}

namespace omarchy {

#include "compute_params.inc"

enum class ComputeKernel { Exl3GemvMrF32, Exl3GemvMrKslabF32, RmsNormSandwichBF16 };
using ComputeBinding = const cpu::array*;
uint32_t kMaxComputeGroupCountX = 65535; // a test lowers it to get fewer workgroups than rows

[[noreturn]] void unsupported(const std::string& what, const array&) {
  throw std::invalid_argument(what);
}

struct Span {
  uint64_t lowest, highest;
};
std::vector<Span> trellis_spans; // bytes of binding 1 that each dispatch touched
std::vector<uint> only_groups;

struct Encoder {
  void add_temporary(const array&) {}
  template <size_t N>
  void dispatch_compute(
      ComputeKernel kernel,
      const std::array<ComputeBinding, N>& bindings,
      const ComputeParams& params,
      uint32_t groups) {
    cpu::Shader& shader = kernel == ComputeKernel::Exl3GemvMrF32 ? single_pass::shader
        : kernel == ComputeKernel::Exl3GemvMrKslabF32            ? kslab_pass::shader
                                                                 : sandwich::shader;
    cpu::Memory& watched = *bindings[1]->memory;
    watched.lowest = UINT64_MAX;
    watched.highest = 0;
    shader.dispatch(bindings, &params, sizeof(params), groups, only_groups);
    trellis_spans.push_back({watched.lowest, watched.highest});
  }
};

} // namespace omarchy

omarchy::ComputeBinding binding(const array& a) {
  return &a;
}
uint32_t checked_u32(size_t value, const std::string&, const array&) {
  return static_cast<uint32_t>(value);
}
uint32_t checked_item_offset(const array& a, size_t, const std::string&, const array&) {
  return static_cast<uint32_t>(a.first);
}

template <typename Plan>
void gemv(
    const array& xd,
    const array& td,
    const array& shd,
    const array& svd,
    array& out,
    int in_features_,
    int out_features_,
    int bits_,
    int window_,
    int rows,
    Plan plan) {
  const std::string tag = "Exl3GemvMr";
  const int in_split = 1;
  omarchy::Encoder encoder;
#include "gemv_geometry.inc"
#include "gemv_params.inc"
  const omarchy::Exl3KslabPlan kslab = plan(td.nbytes(), in_blocks);
#include "gemv_slabs.inc"
#include "gemv_single.inc"
}

void rms_norm_sandwich(
    const array& h,
    const array& residual,
    const array& post_w,
    const array& pre_w,
    array& r,
    array& out,
    size_t dims,
    float post_eps_,
    float pre_eps_,
    float post_offset_,
    float pre_offset_) {
  const std::string tag = "RMSNormSandwich";
  omarchy::Encoder encoder;
#include "sandwich_dispatch.inc"
}

} // namespace mlx::core

using namespace mlx::core;

// --- data: a view that starts at element first, with other numbers around it ---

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

// Elements that a kernel did not write exactly once.
size_t bad_writes(const array& a) {
  size_t bad = 0;
  for (size_t half = a.offset() / 2; half < (a.offset() + a.nbytes()) / 2; ++half) {
    bad += a.memory->writes[half] != 1;
  }
  return bad;
}

uint64_t hash(const array& a) {
  uint64_t h = 0;
  for (size_t i = 0; i < a.count; ++i) {
    h = h * 0x100000001b3ull + data<uint32_t>(a)[i] + 1;
  }
  return h;
}

// --- cases ---

struct Gemv {
  int in_f, out_f, rows, bits, window;
  array x, trellis, suh, svh, out;

  Gemv(std::istream& in, bool wide) {
    size_t t = 0, su = 0, sv = 0, xo = 0, o = 0;
    in >> in_f >> out_f >> rows >> bits >> window >> t >> su >> sv >> xo >> o;
    auto half = [](uint64_t seed) {
      // +-[0.5, 2) as f16.
      return [seed](size_t i) {
        const uint32_t m = cpu::mix(seed + i);
        return static_cast<uint16_t>(((m >> 16) & 0x8000u) | (0x3800u + (m & 0x7ffu)));
      };
    };
    x = make<float>(size_t(rows) * in_f, xo, [](size_t i) {
      return static_cast<float>(cpu::mix(i + (1ull << 40))) * 0x1p-30f - 2.0f;
    });
    suh = make<uint16_t>(in_f, su, half(2ull << 40));
    svh = make<uint16_t>(out_f, sv, half(3ull << 40));
    const size_t count = size_t(in_f) * out_f * bits / 16;
    if (wide) {
      trellis.memory = std::make_shared<cpu::Memory>();
      trellis.count = count;
      trellis.item = 2;
      trellis.first = t;
    } else {
      trellis = make<uint16_t>(
          count, t, [](size_t i) { return static_cast<uint16_t>(cpu::mix(i + (4ull << 40))); });
    }
    out = make<float>(size_t(rows) * out_f, o, [](size_t) { return std::nanf(""); });
  }

  template <typename Plan>
  void run(Plan plan) {
    omarchy::trellis_spans.clear();
    std::fill(out.memory->writes.begin(), out.memory->writes.end(), 0);
    gemv(x, trellis, suh, svh, out, in_f, out_f, bits, window, rows, plan);
  }
};

auto slabs_of(uint32_t blocks) {
  return [blocks](size_t bytes, uint32_t in_blocks) {
    const size_t limit = bytes / in_blocks * blocks;
    return omarchy::exl3_kslab_plan(bytes, in_blocks, limit, limit);
  };
}

// slab_blocks (0: single pass) and a GEMV -> dispatches, hash of the output, bad writes
void gemv_case(std::istream& in) {
  uint32_t slab_blocks;
  in >> slab_blocks;
  Gemv g(in, false);
  g.run(slabs_of(slab_blocks));
  std::cout << omarchy::trellis_spans.size() << " " << hash(g.out) << " " << bad_writes(g.out);
}

// A GEMV -> largest error against the CPU decoder of mlx/fast.cpp, relative to the sum of |terms|
void reference_case(std::istream& in) {
  Gemv g(in, false);
  g.run(slabs_of(0));
  std::vector<float> w(size_t(g.in_f) * g.out_f);
  reference::exl3_reconstruct_impl(
      data<uint16_t>(g.trellis), data<uint16_t>(g.suh), data<uint16_t>(g.svh),
      g.in_f, g.out_f, g.bits, g.window, w.data(), nullptr, nullptr);
  double worst = 0;
  for (int m = 0; m < g.rows; ++m) {
    for (int c = 0; c < g.out_f; ++c) {
      double sum = 0, size = 0;
      for (int k = 0; k < g.in_f; ++k) {
        const double term = double(data<float>(g.x)[m * g.in_f + k]) * w[size_t(k) * g.out_f + c];
        sum += term;
        size += std::fabs(term);
      }
      const double error = std::fabs(data<float>(g.out)[m * g.out_f + c] - sum) / size;
      worst = error <= worst ? worst : error; // keeps a NaN
    }
  }
  std::cout << worst;
}

// A GEMV with a trellis of real lm_head size, MLX_OMARCHY_EXL3_KSLAB_MB=auto. Runs the first, a middle
// and the last workgroup -> trellis bytes, differing outputs, then the bytes each dispatch touched
void wide_case(std::istream& in) {
  Gemv g(in, true);
  const uint groups = g.out_f / 128;
  omarchy::only_groups = {0, groups / 2, groups - 1};
  g.run(slabs_of(0));
  const std::vector<uint32_t> want = g.out.memory->words;
  g.run([](size_t bytes, uint32_t in_blocks) {
    return omarchy::exl3_kslab_plan_from_env("auto", bytes, in_blocks);
  });
  size_t differing = 0;
  for (uint group : omarchy::only_groups) {
    for (int m = 0; m < g.rows; ++m) {
      for (int c = 0; c < 128; ++c) {
        const size_t i = g.out.first + size_t(m) * g.out_f + group * 128 + c;
        differing += g.out.memory->words[i] != want[i] || std::isnan(uintBitsToFloat(want[i]));
      }
    }
  }
  omarchy::only_groups.clear();
  std::cout << g.trellis.nbytes() << " " << differing;
  for (auto [lowest, highest] : omarchy::trellis_spans) {
    std::cout << " " << lowest - g.trellis.offset() << ":" << highest - g.trellis.offset();
  }
}

float widen(uint16_t v) {
  return uintBitsToFloat(uint(v) << 16);
}

// The separate operations, with the row sum of reduce_row.comp.
std::vector<uint16_t> composed_norm(
    const std::vector<uint16_t>& x, const uint16_t* w, size_t n, float eps, float offset) {
  const size_t rows = x.size() / n;
  const array squares = make<float>(x.size(), 0, [&](size_t i) { return widen(x[i]) * widen(x[i]); });
  const array sums = make<float>(rows, 0, [](size_t) { return std::nanf(""); });
  omarchy::ComputeParams params;
  params.reduce_size = n;
  params.output_size = rows;
  const cpu::array* bindings[] = {&squares, &sums};
  row_sum::shader.dispatch(bindings, &params, sizeof(params), rows);
  std::vector<uint16_t> y(x.size());
  for (size_t i = 0; i < x.size(); ++i) {
    const float mean = data<float>(sums)[i / n] * static_cast<float>(1.0 / static_cast<double>(n));
    const float weight = offset != 0.0f ? offset + widen(w[i % n]) : widen(w[i % n]);
    y[i] = cast::bf16_store(widen(x[i]) * inversesqrt(mean + eps) * weight);
  }
  return y;
}

// row length, rows, workgroup limit, kind of input, eps, two weight offsets, six element offsets
// -> differing r, differing out, NaNs in out, bad writes
void sandwich_case(std::istream& in) {
  size_t n, rows, first[6];
  float eps, post_offset, pre_offset;
  std::string kind;
  in >> n >> rows >> omarchy::kMaxComputeGroupCountX >> kind >> eps >> post_offset >> pre_offset;
  for (size_t& f : first) {
    in >> f;
  }
  // Exponents spread over 2^-6..2^6, so that a regrouped sum changes bits.
  auto spread = [&](uint64_t seed, int exponent) {
    return [=](size_t i) {
      const uint32_t m = cpu::mix(seed + i);
      return static_cast<uint16_t>((m & 0x807fu) | uint32_t(exponent - 6 + int((m >> 16) % 13)) << 7);
    };
  };
  auto input = [&](size_t i) -> uint16_t {
    const size_t row = i / n, column = i % n;
    if (kind == "zero") {
      return i & 1 ? 0x8000 : 0; // both zeros
    }
    if (kind == "special" && column == (row * 257 + 255) % n) { // one element of a row, then none
      const uint16_t values[] = {0x7f80, 0xff80, 0x7fc1, 0x7f81};
      return row % 5 < 4 ? values[row % 5] : 0x3f80;
    }
    // huge: squares overflow; tiny: squares are zero or subnormal
    return spread(5ull << 40, kind == "huge" ? 240 : kind == "tiny" ? 60 : 127)(i);
  };
  const array h = make<uint16_t>(rows * n, first[0], input);
  const array residual = kind == "zero"
      ? make<uint16_t>(rows * n, first[1], input)
      : make<uint16_t>(rows * n, first[1], spread(6ull << 40, kind == "tiny" ? 60 : 127));
  const array post_w = make<uint16_t>(n, first[2], spread(7ull << 40, 124));
  const array pre_w = make<uint16_t>(n, first[3], spread(8ull << 40, 124));
  array r = make<uint16_t>(rows * n, first[4], [](size_t) { return 0xffff; });
  array out = make<uint16_t>(rows * n, first[5], [](size_t) { return 0xffff; });
  rms_norm_sandwich(h, residual, post_w, pre_w, r, out, n, eps, 2 * eps, post_offset, pre_offset);

  std::vector<uint16_t> want_r = composed_norm(
      {data<uint16_t>(h), data<uint16_t>(h) + rows * n}, data<uint16_t>(post_w), n, eps, post_offset);
  for (size_t i = 0; i < want_r.size(); ++i) {
    want_r[i] = cast::bf16_store(widen(data<uint16_t>(residual)[i]) + widen(want_r[i]));
  }
  const std::vector<uint16_t> want =
      composed_norm(want_r, data<uint16_t>(pre_w), n, 2 * eps, pre_offset);
  // The sign and payload of a NaN depend on the machine, so any NaN equals any NaN.
  auto differ = [](uint16_t a, uint16_t b) {
    return a != b && !(isnan(widen(a)) && isnan(widen(b)));
  };
  size_t r_differs = 0, out_differs = 0, nans = 0;
  for (size_t i = 0; i < want.size(); ++i) {
    r_differs += differ(data<uint16_t>(r)[i], want_r[i]);
    out_differs += differ(data<uint16_t>(out)[i], want[i]);
    nans += isnan(widen(want[i]));
  }
  std::cout << r_differs << " " << out_differs << " " << nans << " " << bad_writes(r) + bad_writes(out);
}

int main() {
  std::map<std::string, void (*)(std::istream&)> kinds{
      {"gemv", gemv_case}, {"reference", reference_case}, {"wide", wide_case}, {"sandwich", sandwich_case}};
  for (std::string line; std::getline(std::cin, line);) {
    std::istringstream in(line);
    std::string kind;
    in >> kind;
    cpu::faults.clear();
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
