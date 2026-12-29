// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT
//
// Runs the fused SDPA backward on the CPU, with no Vulkan and no MLX build.
//
// test_sdpa_vjp_replay.py cuts the real sources out of the tree and writes
// them next to this file as .inc files: the body of
// ScaledDotProductAttentionVJP::eval_gpu, the training forward's window mask
// and lse dispatches, ScaledDotProductAttention::use_fallback, ComputeParams,
// the allocator's size rounding, and the compute shaders. This file supplies
// the little of MLX they touch, over memory that knows what was written.
//
// Every element a shader or matmul touches is checked:
//   - it lies inside the array that was bound, not just inside its buffer. The
//     encoder places barriers from the bound view (encoder.h binding()), so an
//     access outside the view is unordered on a GPU;
//   - it was written before it is read;
//   - no other invocation of the same dispatch touches it, if one writes it.
// As in the encoder, a buffer is bound whole, at its rounded size, and a
// binding past maxStorageBufferRange is refused.
//
// Not the real code: matmul, copies and the lse and delta (odo) passes are
// plain loops. The last two do one row per workgroup, as their shaders do.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "mlx/backend/omarchy/sdpa_vjp_tiles.h"

[[noreturn]] void fail(const std::string& what) {
  throw std::logic_error(what);
}

namespace mlx::core {

// ---- Memory ---------------------------------------------------------------

constexpr int64_t kMany = -2;

struct Memory {
  explicit Memory(size_t n)
      : value(n, std::numeric_limits<float>::quiet_NaN()), written(n, 0),
        write_dispatch(n, 0), read_dispatch(n, 0), writer(n, -1), reader(n, -1) {}
  std::vector<float> value;
  std::vector<char> written;
  std::vector<uint64_t> write_dispatch, read_dispatch;
  std::vector<int64_t> writer, reader;
};

uint64_t current_dispatch = 0;
int64_t current_invocation = 0;

float load(Memory& m, int64_t i, const char* who) {
  if (!m.written[i]) {
    fail(std::string(who) + " reads element " + std::to_string(i) +
         " that nothing has written");
  }
  if (m.write_dispatch[i] == current_dispatch && m.writer[i] != current_invocation) {
    fail(std::string(who) + " reads an element another invocation writes");
  }
  const bool again = m.read_dispatch[i] == current_dispatch;
  m.reader[i] = again && m.reader[i] != current_invocation ? kMany : current_invocation;
  m.read_dispatch[i] = current_dispatch;
  return m.value[i];
}

void store(Memory& m, int64_t i, float x, const char* who) {
  if ((m.write_dispatch[i] == current_dispatch && m.writer[i] != current_invocation) ||
      (m.read_dispatch[i] == current_dispatch && m.reader[i] != current_invocation)) {
    fail(std::string(who) + " writes an element another invocation touches");
  }
  m.value[i] = x;
  m.written[i] = 1;
  m.write_dispatch[i] = current_dispatch;
  m.writer[i] = current_invocation;
}

// ---- The parts of MLX that eval_gpu uses ----------------------------------

enum Dtype { float32, float16, bfloat16 };
using Shape = std::vector<int>;
using Strides = std::vector<int64_t>;
enum class Device { cpu, gpu };
struct Stream {
  Device device = Device::gpu;
};
enum class CopyType { Vector, General };

uint64_t allocated_bytes = 0;
uint64_t largest_allocation = 0;

std::shared_ptr<Memory> allocate_omarchy(size_t nbytes) {
  allocated_bytes += nbytes;
  largest_allocation = std::max<uint64_t>(largest_allocation, nbytes);
  return std::make_shared<Memory>(nbytes / sizeof(float));
}

class array {
 public:
  struct Flags {
    bool contiguous, row_contiguous, col_contiguous;
  };

  array(Shape shape, Dtype dtype, std::nullptr_t, std::vector<array>)
      : d_(std::make_shared<Desc>()) {
    d_->shape = std::move(shape);
    d_->dtype = dtype;
    d_->strides.assign(d_->shape.size(), 1);
    for (int i = int(d_->shape.size()) - 2; i >= 0; --i) {
      d_->strides[i] = d_->strides[i + 1] * d_->shape[i + 1];
    }
  }

  const Shape& shape() const { return d_->shape; }
  int shape(int i) const { return d_->shape.at(i < 0 ? i + ndim() : i); }
  const Strides& strides() const { return d_->strides; }
  int ndim() const { return int(d_->shape.size()); }
  size_t size() const {
    return std::accumulate(
        d_->shape.begin(), d_->shape.end(), size_t{1}, std::multiplies<>());
  }
  size_t itemsize() const { return sizeof(float); }
  size_t nbytes() const { return size() * itemsize(); }
  Dtype dtype() const { return d_->dtype; }
  int64_t offset() const { return d_->offset * int64_t(itemsize()); } // bytes
  Flags flags() const { return d_->flags; }

  void set_data(std::shared_ptr<Memory> data) {
    d_->data = std::move(data);
    d_->offset = 0;
  }
  void copy_shared_buffer(
      const array& other, const Strides& strides, Flags flags, size_t, int64_t offset = 0) {
    d_->data = other.d_->data;
    d_->strides = strides;
    d_->flags = flags;
    d_->offset = other.d_->offset + offset;
  }

  Memory* memory() const { return d_->data.get(); }
  int64_t first() const { return d_->offset; }
  // One past the last element the view can name.
  int64_t last() const {
    int64_t end = d_->offset + 1;
    for (int i = 0; i < ndim(); ++i) {
      end += int64_t(d_->shape[i] - 1) * d_->strides[i];
    }
    return end;
  }

 private:
  struct Desc {
    Shape shape;
    Strides strides;
    Dtype dtype;
    Flags flags{true, true, false};
    std::shared_ptr<Memory> data;
    int64_t offset{0};
  };
  std::shared_ptr<Desc> d_;
};

namespace config {
std::map<std::string, int> values;
int get(const std::string& name, int fallback) {
  auto it = values.find(name);
  return it == values.end() ? fallback : it->second;
}
} // namespace config

using VkDeviceSize = uint64_t;
VkDeviceSize max_storage_buffer_range = uint64_t{1} << 32;

namespace omarchy {

#include "compute_params.inc"
#include "round_size.inc"

struct ComputeBinding {
  array value;
};

// The backend's constant, and Vulkan's floor for every device. A variable
// here, so that a small plane can be larger than one dispatch.
uint32_t kMaxComputeGroupCountX = 65535;

bool env_flag(const char*) {
  return false;
}

struct GateDevice {
  struct Capabilities {
    VkDeviceSize max_storage_buffer_range;
  };
  Capabilities capabilities() const { return {core::max_storage_buffer_range}; }
};
GateDevice device() {
  return {};
}

enum class ComputeKernel {
  SdpaVjpOdoF32,
  SdpaVjpOdoF16,
  SdpaVjpOdoBF16,
  SdpaVjpDsF32,
  SdpaVjpAccumF32,
  SdpaVjpReduceF32,
  SdpaVjpReduceF16,
  SdpaVjpReduceBF16,
  SdpaVjpWindowMaskF32,
  SdpaVjpLseF32,
};

[[noreturn]] void unsupported(const std::string& what, const array&) {
  fail("unsupported: " + what);
}

} // namespace omarchy

// ---- GLSL -----------------------------------------------------------------

namespace glsl {

using uint = uint32_t;
struct uvec3 {
  uint x, y, z;
};
uvec3 gl_GlobalInvocationID;

enum Access { ReadOnly = 1, WriteOnly = 2, ReadWrite = 3 };

// `float v[]` of one storage buffer.
struct Elements {
  Elements(std::vector<Elements*>& shader, uint slot, Access access, const char* name)
      : slot(slot), access(access), name(name) {
    shader.push_back(this);
  }
  struct Ref {
    Elements& e;
    int64_t i;
    operator float() const {
      if (!(e.access & ReadOnly)) {
        fail(std::string(e.name) + " is write-only");
      }
      return load(*e.bound->memory(), i, e.name);
    }
    void operator=(float x) {
      if (!(e.access & WriteOnly)) {
        fail(std::string(e.name) + " is read-only");
      }
      store(*e.bound->memory(), i, x, e.name);
    }
  };
  Ref operator[](uint i) {
    if (int64_t(i) < bound->first() || int64_t(i) >= bound->last()) {
      fail(std::string(name) + "[" + std::to_string(i) + "] is outside the bound view [" +
           std::to_string(bound->first()) + ", " + std::to_string(bound->last()) + ")");
    }
    return {*this, int64_t(i)};
  }
  uint slot;
  Access access;
  const char* name;
  std::optional<array> bound;
};

using std::exp;
using std::isinf;
uint floatBitsToUint(float x) {
  uint bits;
  std::memcpy(&bits, &x, sizeof(bits));
  return bits;
}

namespace ds {
#include "sdpa_vjp_ds.inc"
}
namespace accum {
#include "sdpa_vjp_accum.inc"
}
namespace reduce {
#include "sdpa_vjp_reduce.inc"
}
namespace window_mask {
#include "sdpa_vjp_window_mask.inc"
}

template <typename Params>
void run(
    void (*shader)(),
    std::vector<Elements*>& buffers,
    Params& push,
    uvec3 local,
    const std::vector<omarchy::ComputeBinding>& bindings,
    const omarchy::ComputeParams& params,
    uvec3 groups) {
  static_assert(sizeof(Params) <= sizeof(omarchy::ComputeParams));
  std::memcpy(&push, &params, sizeof(Params));
  if (buffers.size() != bindings.size()) {
    fail("the shader declares " + std::to_string(buffers.size()) + " buffers, " +
         std::to_string(bindings.size()) + " are bound");
  }
  for (Elements* e : buffers) {
    e->bound = bindings.at(e->slot).value;
    if (e->bound->memory() == nullptr) {
      fail(std::string(e->name) + " is bound without storage");
    }
  }
  current_invocation = 0;
  auto& id = gl_GlobalInvocationID;
  for (id.z = 0; id.z < groups.z * local.z; ++id.z) {
    for (id.y = 0; id.y < groups.y * local.y; ++id.y) {
      for (id.x = 0; id.x < groups.x * local.x; ++id.x) {
        shader();
        ++current_invocation;
      }
    }
  }
}

} // namespace glsl

// ---- Encoder and kernels --------------------------------------------------

std::map<omarchy::ComputeKernel, int> dispatches;

struct Encoder {
  struct Capabilities {
    VkDeviceSize max_storage_buffer_range;
  };
  struct Device {
    Capabilities capabilities() const { return {core::max_storage_buffer_range}; }
  };
  Device device() const { return {}; }
  void add_temporary(const array&) {}

  template <size_t N>
  void dispatch_compute(
      omarchy::ComputeKernel kernel,
      const std::array<omarchy::ComputeBinding, N>& bound,
      const omarchy::ComputeParams& p,
      uint32_t x,
      uint32_t y = 1,
      uint32_t z = 1) {
    std::vector<omarchy::ComputeBinding> b(bound.begin(), bound.end());
    ++current_dispatch;
    ++dispatches[kernel];
    for (const auto& item : b) {
      const size_t bytes = item.value.memory()->value.size() * sizeof(float);
      if (omarchy::round_size(bytes) > core::max_storage_buffer_range) {
        fail("binds a buffer past maxStorageBufferRange");
      }
    }
    if (std::max({x, y, z}) > omarchy::kMaxComputeGroupCountX ||
        std::min({x, y, z}) == 0) {
      fail("dispatch grid " + std::to_string(x) + "x" + std::to_string(y) + "x" +
           std::to_string(z));
    }
#define RUN(shader)                                                        \
  glsl::run(glsl::shader::shader_main, glsl::shader::buffers,              \
            glsl::shader::params, glsl::shader::local_size, b, p, {x, y, z})
    switch (kernel) {
      case omarchy::ComputeKernel::SdpaVjpDsF32:
        return RUN(ds);
      case omarchy::ComputeKernel::SdpaVjpAccumF32:
        return RUN(accum);
      case omarchy::ComputeKernel::SdpaVjpReduceF32:
        return RUN(reduce);
      case omarchy::ComputeKernel::SdpaVjpWindowMaskF32:
        return RUN(window_mask);
      case omarchy::ComputeKernel::SdpaVjpOdoF32:
        return odo(b, p, x);
      case omarchy::ComputeKernel::SdpaVjpLseF32:
        return lse(b, p, x);
      default:
        fail("a 16-bit kernel for float32 operands");
    }
#undef RUN
  }

 private:
  static void lse(
      const std::vector<omarchy::ComputeBinding>& b,
      const omarchy::ComputeParams& p,
      uint32_t groups) {
    for (uint32_t row = 0; row < std::min(p.count, groups); ++row) {
      current_invocation = row;
      int last = int(p.matrix_n) - 1;
      if (p.flags & 1u) {
        last = std::min(int(row % p.matrix_m) + int(p.dims), last);
      }
      double sum = 0;
      for (int j = 0; j <= last; ++j) {
        sum += std::exp(double(
            load(*b[0].value.memory(), p.lhs_offset + row * p.matrix_n + j, "lse")));
      }
      store(*b[1].value.memory(), p.output_offset + row, float(std::log(sum)), "lse");
    }
  }

  static void odo(
      const std::vector<omarchy::ComputeBinding>& b,
      const omarchy::ComputeParams& p,
      uint32_t groups) {
    for (uint32_t row = 0; row < std::min(p.count, groups); ++row) {
      current_invocation = row;
      double sum = 0;
      for (uint32_t d = 0; d < p.matrix_n; ++d) {
        sum += double(load(*b[0].value.memory(), p.lhs_offset + row * p.matrix_n + d, "odo")) *
            load(*b[1].value.memory(), p.rhs_offset + row * p.matrix_n + d, "odo");
      }
      store(*b[2].value.memory(), p.output_offset + row, float(sum), "odo");
    }
  }
};

namespace omarchy {
Encoder& get_command_encoder(Stream) {
  static Encoder encoder;
  return encoder;
}
} // namespace omarchy

omarchy::ComputeBinding binding(const array& a) {
  return {a};
}

uint32_t checked_u32(size_t value, const std::string& name, const array&) {
  if (value > std::numeric_limits<uint32_t>::max()) {
    fail(name + ": value does not fit 32 bits");
  }
  return uint32_t(value);
}

uint32_t checked_item_offset(
    const array& a, size_t, const std::string& name, const array& out) {
  return checked_u32(a.first(), name, out);
}

// Calls f(index of every axis) in row-major order.
void each(const Shape& shape, const std::function<void(const Shape&)>& f) {
  Shape at(shape.size(), 0);
  for (;;) {
    f(at);
    int axis = int(shape.size()) - 1;
    while (axis >= 0 && ++at[axis] == shape[axis]) {
      at[axis--] = 0;
    }
    if (axis < 0) {
      return;
    }
  }
}

int64_t element(const array& a, const Shape& at) {
  int64_t i = a.first();
  for (size_t k = 0; k < at.size(); ++k) {
    i += int64_t(a.shape(int(k)) == 1 ? 0 : at[k]) * a.strides()[k];
  }
  return i;
}

void copy_gpu(const array& in, array& out, CopyType type, Stream) {
  ++current_dispatch;
  // A Vector copy is flat: only the number of elements has to agree.
  const bool flat = type == CopyType::Vector;
  if (flat ? !in.flags().row_contiguous || in.size() != out.size()
           : in.shape() != out.shape()) {
    fail("copy between arrays that do not match");
  }
  if (out.memory() == nullptr) {
    out.set_data(allocate_omarchy(out.nbytes()));
  }
  current_invocation = 0;
  int64_t n = 0;
  each(in.shape(), [&](const Shape& at) {
    const int64_t to = flat ? out.first() + n++ : element(out, at);
    store(*out.memory(), to, load(*in.memory(), element(in, at), "copy"), "copy");
  });
}

array contiguous_copy_gpu(const array& in, Stream s) {
  array out(in.shape(), in.dtype(), nullptr, {});
  copy_gpu(in, out, CopyType::General, s);
  return out;
}

array reshape_in_eval(const array& in, Shape shape, Stream) {
  array out(std::move(shape), in.dtype(), nullptr, {});
  out.copy_shared_buffer(in, Strides(out.strides()), in.flags(), out.size());
  return out;
}

array swapaxes_in_eval(const array& in, int a, int b) {
  Shape shape = in.shape();
  Strides strides = in.strides();
  std::swap(shape.at(a + in.ndim()), shape.at(b + in.ndim()));
  std::swap(strides.at(a + in.ndim()), strides.at(b + in.ndim()));
  array out(shape, in.dtype(), nullptr, {});
  out.copy_shared_buffer(in, strides, {true, false, false}, in.size());
  return out;
}

void dispatch_matmul(
    const std::string&,
    const std::vector<array>& in,
    array& out,
    float,
    float,
    bool,
    Stream) {
  ++current_dispatch;
  const array &a = in.at(0), &b = in.at(1);
  const int M = a.shape(-2), K = a.shape(-1), N = b.shape(-1);
  if (b.shape(-2) != K || out.shape(-2) != M || out.shape(-1) != N) {
    fail("matmul shapes");
  }
  if (a.strides().back() != 1) {
    fail("the matmul kernels take no transposed lhs view here");
  }
  Shape rows = out.shape();
  current_invocation = 0;
  each(rows, [&](const Shape& at) {
    Shape ia = at, ib = at;
    double sum = 0;
    for (int k = 0; k < K; ++k) {
      ia.back() = k;
      ib[ib.size() - 2] = k;
      sum += double(load(*a.memory(), element(a, ia), "matmul")) *
          load(*b.memory(), element(b, ib), "matmul");
    }
    store(*out.memory(), element(out, at), float(sum), "matmul");
    ++current_invocation;
  });
}

// ---- The code under test --------------------------------------------------

struct ScaledDotProductAttentionVJP {
  float scale_;
  bool do_causal_;
  bool has_sinks_;
  int window_size_;
  std::string name() const { return "ScaledDotProductAttentionVJP"; }
  Stream stream() const { return {}; }
  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs);
};

#include "eval_gpu.inc"

struct ScaledDotProductAttention {
  static bool use_fallback(
      const array& q,
      const array& k,
      const array& v,
      bool has_mask,
      bool has_arr_mask,
      bool do_causal,
      bool has_sinks,
      int window_size,
      bool is_training,
      bool output_logsumexp,
      bool force_fused,
      Stream s);
};

#include "use_fallback.inc"

void mask_scores(array scores, int q_len, int k_len, int window_size_, bool do_causal_) {
  const std::string tag = "SDPA";
  const array& out = scores;
  const int batch = scores.shape(0), heads = scores.shape(1);
  const bool window_active =
      omarchy::sdpa_window_active(window_size_, q_len, k_len, do_causal_);
  auto& encoder = omarchy::get_command_encoder({});
#include "window_mask_dispatch.inc"
}

// The training forward's second output, from its masked scores.
array logsumexp(const array& logits, int q_len, int k_len, bool causal_fast) {
  const std::string tag = "SDPA";
  const array& out = logits;
  const int batch = logits.shape(0), heads = logits.shape(1);
  const uint32_t causal_offset = uint32_t(k_len - q_len);
  std::vector<array> outputs{
      logits, array(Shape{batch, heads, q_len, 1}, float32, nullptr, {})};
  auto& encoder = omarchy::get_command_encoder({});
#include "lse_dispatch.inc"
  return outputs.at(1);
}

} // namespace mlx::core

// ---- Cases ----------------------------------------------------------------

using namespace mlx::core;

struct Case {
  int B, H, qL, kL, D, Dv, window;
  bool causal;
  int BQ = 0, BK = 0;
  bool skip = true;
  int KV = 0; // key/value heads; 0 means H

  int kv_heads() const { return KV > 0 ? KV : H; }

  std::string label() const {
    return "B" + std::to_string(B) + " H" + std::to_string(H) + "/" +
        std::to_string(kv_heads()) + " q" + std::to_string(qL) +
        " k" + std::to_string(kL) + " D" + std::to_string(D) + " v" + std::to_string(Dv) +
        " w" + std::to_string(window) + (causal ? " causal" : "") + " tiles " +
        std::to_string(BQ) + "x" + std::to_string(BK) + (skip ? "" : " no skip");
  }
  bool visible(int i, int j) const {
    const int64_t dist = int64_t(i) + kL - qL - j;
    return !(causal && dist < 0) && (window <= 0 || std::abs(dist) < window);
  }
};

uint32_t noise_state = 1;
float noise() {
  noise_state = noise_state * 1664525u + 1013904223u;
  return float((noise_state >> 8) % 20000u) / 10000.0f - 1.0f;
}

// A dense operand, or the same values as a view into a larger buffer whose
// other elements are never written.
array operand(Shape shape, const std::vector<float>& values, bool view) {
  array x(shape, float32, nullptr, {});
  const int64_t lead = view ? 7 : 0;
  const int64_t gap = view ? 3 : 0;
  Strides st(4, 1);
  st[2] = shape[3] + gap;
  st[1] = st[2] * shape[2] + gap;
  st[0] = st[1] * shape[1] + gap;
  array base({int(lead + st[0] * shape[0])}, float32, nullptr, {});
  base.set_data(std::make_shared<Memory>(base.size()));
  x.copy_shared_buffer(base, st, {!view, !view, false}, x.size(), lead);
  size_t n = 0;
  each(shape, [&](const Shape& at) {
    x.memory()->value[element(x, at)] = values[n++];
    x.memory()->written[element(x, at)] = 1;
  });
  return x;
}

struct Problem {
  std::vector<float> q, k, v, g, o, lse;
  std::array<std::vector<double>, 3> want; // dq, dk, dv
};

// Attention and its gradients in double, straight from the definition.
Problem problem(const Case& c) {
  Problem p;
  const int BH = c.B * c.H;
  const int group = c.H / c.kv_heads();
  noise_state = 0x5214;
  auto fill = [&](std::vector<float>& x, int heads, int len, int dim) {
    x.resize(size_t(c.B) * heads * len * dim);
    std::generate(x.begin(), x.end(), noise);
  };
  fill(p.q, c.H, c.qL, c.D);
  fill(p.k, c.kv_heads(), c.kL, c.D);
  fill(p.v, c.kv_heads(), c.kL, c.Dv);
  fill(p.g, c.H, c.qL, c.Dv);
  p.o.resize(p.g.size());
  p.lse.resize(size_t(BH) * c.qL);
  p.want = {std::vector<double>(p.q.size()), std::vector<double>(p.k.size()),
            std::vector<double>(p.v.size())};
  const double scale = 1.0f / std::sqrt(float(c.D));
  std::vector<double> w(c.kL);
  for (int bh = 0; bh < BH; ++bh) {
    for (int i = 0; i < c.qL; ++i) {
      const size_t row = size_t(bh) * c.qL + i;
      const float* q = &p.q[row * c.D];
      const float* g = &p.g[row * c.Dv];
      // Consecutive query heads share one key/value head.
      const size_t kv_row = size_t(bh / group) * c.kL;
      auto k = [&](int j) { return &p.k[(kv_row + j) * c.D]; };
      auto v = [&](int j) { return &p.v[(kv_row + j) * c.Dv]; };
      double total = 0;
      for (int j = 0; j < c.kL; ++j) {
        w[j] = 0;
        if (c.visible(i, j)) {
          w[j] = std::exp(scale * std::inner_product(q, q + c.D, k(j), 0.0));
          total += w[j];
        }
      }
      std::vector<double> o(c.Dv);
      for (int j = 0; j < c.kL; ++j) {
        w[j] /= total;
        for (int d = 0; d < c.Dv; ++d) {
          o[d] += w[j] * v(j)[d];
        }
      }
      const double delta = std::inner_product(g, g + c.Dv, o.begin(), 0.0);
      p.lse[row] = float(std::log(total));
      std::copy(o.begin(), o.end(), &p.o[row * c.Dv]);
      for (int j = 0; j < c.kL; ++j) {
        const double ds = w[j] * (std::inner_product(g, g + c.Dv, v(j), 0.0) - delta) * scale;
        for (int d = 0; d < c.D; ++d) {
          p.want[0][row * c.D + d] += ds * k(j)[d];
          p.want[1][(kv_row + j) * c.D + d] += ds * q[d];
        }
        for (int d = 0; d < c.Dv; ++d) {
          p.want[2][(kv_row + j) * c.Dv + d] += w[j] * g[d];
        }
      }
    }
  }
  return p;
}

// {dq, dk, dv} of the real eval_gpu.
std::vector<array> backward(const Case& c, const Problem& p, bool views = false) {
  allocated_bytes = largest_allocation = 0;
  dispatches.clear();
  config::values = {
      {"MLX_SDPA_VJP_BQ", c.BQ},
      {"MLX_SDPA_VJP_BK", c.BK},
      {"MLX_OMARCHY_SDPA_VJP_NO_TILE_SKIP", c.skip ? 0 : 1}};
  const Shape qs{c.B, c.H, c.qL, c.D}, ks{c.B, c.kv_heads(), c.kL, c.D},
      vs{c.B, c.kv_heads(), c.kL, c.Dv},
      os{c.B, c.H, c.qL, c.Dv}, ls{c.B, c.H, c.qL, 1};
  std::vector<array> in{
      operand(qs, p.q, views), operand(ks, p.k, views), operand(vs, p.v, views),
      operand(os, p.o, views), operand(ls, p.lse, views), operand(os, p.g, views)};
  std::vector<array> out{
      array(qs, float32, nullptr, {}), array(ks, float32, nullptr, {}),
      array(vs, float32, nullptr, {})};
  ScaledDotProductAttentionVJP{1.0f / std::sqrt(float(c.D)), c.causal, false, c.window}
      .eval_gpu(in, out);
  return out;
}

void check_gradients(const Case& c, const Problem& p, const std::vector<array>& got) {
  const char* names[] = {"dq", "dk", "dv"};
  for (int t = 0; t < 3; ++t) {
    const auto& want = p.want[t];
    double peak = 1;
    for (double x : want) {
      peak = std::max(peak, std::abs(x));
    }
    for (size_t i = 0; i < want.size(); ++i) {
      if (!got[t].memory()->written.at(i)) {
        fail(std::string(names[t]) + "[" + std::to_string(i) + "] is never written");
      }
      const float x = got[t].memory()->value[i];
      if (!(std::abs(x - want[i]) <= 2e-5 * peak)) {
        fail(std::string(names[t]) + "[" + std::to_string(i) + "] is " + std::to_string(x) +
             ", want " + std::to_string(want[i]));
      }
      if (want[i] == 0 && x != 0) {
        fail(std::string(names[t]) + "[" + std::to_string(i) + "] must be exactly zero");
      }
    }
  }
}

int cases_run = 0;

void with_label(const Case& c, const std::function<void()>& f) {
  try {
    f();
    ++cases_run;
  } catch (const std::logic_error& e) {
    throw std::runtime_error(c.label() + ": " + e.what());
  }
}

// Every window, mask and tile extent of a few planes. Skipping the hidden
// tiles must not change one bit.
void gradients() {
  for (auto [qL, kL] : {std::pair{7, 7}, {5, 11}, {1, 9}, {1, 1}, {10, 21}}) {
    for (int window : {-1, 0, 1, 2, 3, 6, kL - 1, kL, kL + 1, 2147483647}) {
      for (bool causal : {false, true}) {
        Case c{2, 2, qL, kL, 5, 3, window, causal};
        const Problem p = problem(c);
        for (int bq : {0, 1, 3, 4, 64}) {
          for (int bk : {0, 1, 2, 5, 64}) {
            c.BQ = bq;
            c.BK = bk;
            with_label(c, [&] {
              c.skip = true;
              auto skipped = backward(c, p);
              check_gradients(c, p, skipped);
              c.skip = false;
              auto computed = backward(c, p);
              for (int t = 0; t < 3; ++t) {
                if (skipped[t].memory()->value != computed[t].memory()->value) {
                  fail("skipping hidden tiles changes a gradient");
                }
              }
            });
          }
        }
      }
    }
  }
}

// Tiles, key and value widths on both sides of every shader's workgroup size.
void workgroup_edges() {
  for (bool causal : {false, true}) {
    for (int window : {-1, 9}) {
      for (auto [D, Dv] : {std::pair{31, 33}, {32, 32}, {33, 31}}) {
        for (auto [bq, bk] : {std::pair{0, 0}, {7, 15}, {8, 16}, {9, 17}}) {
          Case c{1, 2, 26, 50, D, Dv, window, causal, bq, bk};
          with_label(c, [&] {
            const Problem p = problem(c);
            check_gradients(c, p, backward(c, p));
          });
        }
      }
    }
  }
}

// Fewer key/value heads than query heads. use_fallback keeps these off the
// fused path today; eval_gpu has the code for them.
void grouped_heads() {
  for (int KV : {1, 2, 3}) {
    for (int window : {-1, 3}) {
      for (bool causal : {false, true}) {
        for (int tile : {0, 4}) {
          Case c{2, 6, 9, 14, 5, 3, window, causal, tile, tile, true, KV};
          with_label(c, [&] {
            const Problem p = problem(c);
            check_gradients(c, p, backward(c, p));
          });
        }
      }
    }
  }
}

// Upstream #5223: an operand that is a view into a larger buffer.
void views() {
  for (bool causal : {false, true}) {
    for (int window : {-1, 4}) {
      for (int tile : {0, 4}) {
        Case c{2, 2, 9, 14, 6, 5, window, causal, tile, tile};
        with_label(c, [&] {
          const Problem p = problem(c);
          check_gradients(c, p, backward(c, p, true));
        });
      }
    }
  }
}

// The default tiles of a window: only tiles with a visible element are
// computed, and no buffer grows with the area of the score plane.
void default_tiles() {
  for (bool causal : {false, true}) {
    // 113 and 145 end exactly at a tile's edge, on the future and past sides.
    for (int window : {1, 40, 113, 145, 257}) {
      Case c{1, 1, 700, 1100, 2, 2, window, causal};
      with_label(c, [&] {
        const Problem p = problem(c);
        check_gradients(c, p, backward(c, p));
        int visible_tiles = 0;
        for (int i0 = 0; i0 < c.qL; i0 += 256) {
          for (int j0 = 0; j0 < c.kL; j0 += 256) {
            bool any = false;
            for (int i = i0; i < std::min(i0 + 256, c.qL); ++i) {
              for (int j = j0; j < std::min(j0 + 256, c.kL); ++j) {
                any |= c.visible(i, j);
              }
            }
            visible_tiles += any;
          }
        }
        const int computed = dispatches[omarchy::ComputeKernel::SdpaVjpDsF32];
        if (computed != visible_tiles) {
          fail("computed " + std::to_string(computed) + " tiles, " +
               std::to_string(visible_tiles) + " have a visible element");
        }
        if (largest_allocation > 256 * 256 * sizeof(float)) {
          fail("a scratch buffer is larger than one tile");
        }
        // S, dP, P and the two transposes, then the gradients with one tile's
        // share of each and delta, whatever the number of tiles.
        const uint64_t rows = 2 * (c.qL + 2 * c.kL) + 2 * 3 * 256;
        const uint64_t outputs = 2 * (c.qL + 2 * c.kL);
        const uint64_t limit = (5 * 256 * 256 + rows + outputs + c.qL) * sizeof(float);
        if (allocated_bytes > limit) {
          fail("allocated " + std::to_string(allocated_bytes) + " bytes, one set of tiles is " +
               std::to_string(limit));
        }
      });
    }
  }
}

// A score tile larger than the limit is refused before anything is allocated.
// Smaller tiles of the same plane run. eval_gpu compares the tile's own size,
// so the sizes here are ones the allocator does not round up.
void binding_range() {
  Case c{1, 2, 64, 128, 4, 4, -1, true};
  with_label(c, [&] {
    const Problem p = problem(c);
    const uint64_t tile = 2 * 32 * 32 * sizeof(float);
    const uint64_t plane = 2 * c.qL * c.kL * sizeof(float);
    if (omarchy::round_size(tile) != tile || omarchy::round_size(plane) != plane) {
      fail("the allocator rounds these sizes; pick others");
    }
    auto refused = [&](uint64_t limit) {
      max_storage_buffer_range = limit;
      try {
        backward(c, p);
      } catch (const std::invalid_argument&) {
        max_storage_buffer_range = uint64_t{1} << 32;
        if (allocated_bytes != 0) {
          fail("allocated before the refusal");
        }
        return true;
      }
      max_storage_buffer_range = uint64_t{1} << 32;
      return false;
    };
    if (!refused(tile)) {
      fail("one tile over the whole plane must be refused");
    }
    c.BQ = c.BK = 32;
    if (refused(tile)) {
      fail("a tile of exactly the limit must run");
    }
    if (!refused(tile - 1)) {
      fail("a tile one byte over the limit must be refused");
    }
    c.BQ = c.BK = 4096;
    if (refused(plane)) {
      fail("a tile larger than the plane must be cut to the plane");
    }
  });
}

// The training forward's mask: the floor goes to each score outside the
// window and to no other. Under a causal mask the future side is left alone.
void window_mask() {
  for (auto [qL, kL] : {std::pair{7, 7}, {5, 11}, {1, 9}, {8, 16}, {9, 17}}) {
    for (int window = 1; window <= kL + 1; ++window) {
      for (bool causal : {false, true}) {
        Case c{2, 3, qL, kL, 1, 1, window, causal};
        with_label(c, [&] {
          const Shape shape{c.B, c.H, qL, kL};
          std::vector<float> before(size_t(c.B) * c.H * qL * kL);
          std::generate(before.begin(), before.end(), noise);
          array scores = operand(shape, before, false);
          mask_scores(scores, qL, kL, window, causal);
          size_t n = 0;
          each(shape, [&](const Shape& at) {
            const bool future = at[3] > at[2] + kL - qL;
            const bool keep = c.visible(at[2], at[3]) || (causal && future);
            if (scores.memory()->value[n] != (keep ? before[n] : -1e30f)) {
              fail("score " + std::to_string(n) + " of query " + std::to_string(at[2]) +
                   ", key " + std::to_string(at[3]));
            }
            ++n;
          });
        });
      }
    }
  }
}

// More score rows than one dispatch holds: the lse and delta passes go out in
// whole heads, and neither they nor any gradient change by one bit.
void row_chunks() {
  const uint32_t vulkan_floor = omarchy::kMaxComputeGroupCountX;
  for (bool causal : {false, true}) {
    for (int window : {-1, 1, 4}) {
      for (int tile : {0, 3}) {
        for (bool view : {false, true}) {
          Case c{2, 3, 7, 11, 5, 3, window, causal, tile, tile};
          const Problem p = problem(c);
          const int rows = c.B * c.H * c.qL;
          std::vector<float> scores(size_t(rows) * c.kL);
          for (int row = 0; row < rows; ++row) {
            const float* q = &p.q[size_t(row) * c.D];
            const float* k = &p.k[size_t(row / c.qL) * c.kL * c.D];
            for (int j = 0; j < c.kL; ++j) {
              scores[size_t(row) * c.kL + j] = float(
                  std::inner_product(q, q + c.D, k + j * c.D, 0.0) / std::sqrt(double(c.D)));
            }
          }
          auto forward = [&] {
            array logits = operand({c.B, c.H, c.qL, c.kL}, scores, false);
            mask_scores(logits, c.qL, c.kL, c.window, c.causal);
            dispatches.clear();
            return logsumexp(logits, c.qL, c.kL, c.causal);
          };
          omarchy::kMaxComputeGroupCountX = vulkan_floor;
          const auto whole_lse = forward().memory()->value;
          const auto whole = backward(c, p, view);
          for (int row = 0; row < rows; ++row) {
            if (std::abs(whole_lse[row] - p.lse[row]) > 1e-5) {
              fail("lse of row " + std::to_string(row));
            }
          }
          for (int limit : {7, 8, 13, 14, 20, 41, 42, 43}) {
            with_label(c, [&] {
              omarchy::kMaxComputeGroupCountX = limit;
              const int chunk = limit / c.qL * c.qL;
              const int want = (rows + chunk - 1) / chunk;
              const array lse = forward();
              if (lse.memory()->value != whole_lse) {
                fail("lse changes at " + std::to_string(limit) + " groups");
              }
              if (dispatches[omarchy::ComputeKernel::SdpaVjpLseF32] != want) {
                fail("lse dispatches at " + std::to_string(limit) + " groups");
              }
              const auto got = backward(c, p, view);
              check_gradients(c, p, got);
              for (int t = 0; t < 3; ++t) {
                if (got[t].memory()->value != whole[t].memory()->value) {
                  fail("a gradient changes at " + std::to_string(limit) + " groups");
                }
              }
              if (dispatches[omarchy::ComputeKernel::SdpaVjpOdoF32] != want) {
                fail("delta dispatches at " + std::to_string(limit) + " groups");
              }
            });
          }
        }
      }
    }
  }
  omarchy::kMaxComputeGroupCountX = vulkan_floor;
}

// Which training shapes take the fused path.
void training_gate() {
  struct Shape5 {
    int B, H, qL, kL, window;
    bool fused;
  };
  // 2 GiB - 1, what Apple GPUs report.
  max_storage_buffer_range = 2147483647;
  for (auto [B, H, qL, kL, window, fused] : {
           // One dispatch of rows: fused with and without a window.
           Shape5{1, 32, 2047, 2047, -1, true},
           Shape5{1, 32, 2047, 2047, 512, true},
           // 32 heads and a 2047-key window, as Phi-3-mini has. 2048 tokens is
           // both the first length it hides a key at and 65,536 rows.
           Shape5{1, 32, 2048, 2048, 2047, true},
           Shape5{1, 32, 3072, 3072, 2047, true},
           Shape5{4, 32, 1024, 1024, 256, true},
           // A window that hides nothing is no window.
           Shape5{1, 32, 2048, 2048, 2048, false},
           Shape5{1, 32, 2048, 2048, -1, false},
           Shape5{4, 32, 1024, 1024, -1, false},
           // 1.875 GiB of scores binds, the next size up is rounded to 2 GiB.
           Shape5{1, 32, 3840, 4096, 512, true},
           Shape5{1, 32, 3841, 4096, 512, false},
           Shape5{1, 32, 4096, 4096, 512, false},
           // Grids that rows are not the reason for.
           Shape5{4, 16384, 2, 4, 1, false},
           Shape5{1, 1, 65536, 65536, 1, false}}) {
    Case c{B, H, qL, kL, 8, 8, window, true};
    with_label(c, [&, qL = qL, kL = kL, fused = fused] {
      auto operand = [&](int len) {
        return array({c.B, c.H, len, c.D}, bfloat16, nullptr, {});
      };
      const bool composed = ScaledDotProductAttention::use_fallback(
          operand(qL), operand(kL), operand(kL), true, false, c.causal, false,
          c.window, true, true, false, {});
      if (composed == fused) {
        fail(fused ? "must take the fused path" : "must take the composed graph");
      }
      // What the training forward binds for a shape sent here.
      const size_t plane = size_t(c.B) * c.H * qL * kL * sizeof(float);
      if (fused && omarchy::round_size(plane) > max_storage_buffer_range) {
        fail("a fused shape whose scores cannot bind");
      }
    });
  }
  max_storage_buffer_range = uint64_t{1} << 32;
}

// Exercise the actual P/dS shader without the finite-only matmul reference.
// Nonfinite values in masked positions must not leak into dQ or dK through dS.
void masked_nonfinite() {
  const float inf = std::numeric_limits<float>::infinity();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  for (bool causal : {false, true}) {
    const Case c{1, 1, 2, 4, 1, 1, 2, causal};
    with_label(c, [&] {
      const Shape plane{1, 1, c.qL, c.kL};
      // A masked score must be overwritten, not left in the in-place dS buffer.
      array scores = operand(plane, {7, 0, 0, causal ? 7.0f : 0.0f, 7, 7, 7, 7}, false);
      array dp = operand(plane, {inf, 8, 10, causal ? nan : 12, inf, nan, -inf, inf}, false);
      array lse = operand({1, 1, 2, 1}, {0, -inf}, false);
      array delta = operand({1, 1, 2, 1}, {2, inf}, false);
      array p(plane, float32, nullptr, {});
      p.set_data(std::make_shared<Memory>(p.size()));
      const std::array<omarchy::ComputeBinding, 5> bindings{
          binding(scores), binding(dp), binding(lse), binding(delta), binding(p)};
      omarchy::ComputeParams params{};
      params.matrix_m = c.qL;
      params.matrix_n = c.kL;
      params.matrix_k = 1;
      params.flags = causal ? 1u : 0u;
      params.alpha = 0.5f;
      params.dims = c.kL - c.qL;
      params.in_strides[0] = c.qL;
      params.in_strides[1] = c.window;
      Encoder{}.dispatch_compute(omarchy::ComputeKernel::SdpaVjpDsF32, bindings, params, 1);
      for (int i = 0; i < c.qL; ++i) {
        for (int j = 0; j < c.kL; ++j) {
          const size_t n = i * c.kL + j;
          const bool visible = i == 0 && c.visible(i, j);
          const float want_ds = visible ? (dp.memory()->value[n] - 2.0f) * params.alpha : 0.0f;
          if (scores.memory()->value[n] != want_ds ||
              !p.memory()->written[n] || p.memory()->value[n] != (visible ? 1.0f : 0.0f)) {
            fail("incorrect P/dS at row " + std::to_string(i) + ", column " + std::to_string(j));
          }
        }
      }
    });
  }
}

int main(int argc, char** argv) {
  const std::map<std::string, void (*)()> groups{
      {"gradients", gradients},         {"workgroup_edges", workgroup_edges},
      {"grouped_heads", grouped_heads}, {"views", views},
      {"default_tiles", default_tiles}, {"binding_range", binding_range},
      {"window_mask", window_mask},     {"row_chunks", row_chunks},
      {"training_gate", training_gate}, {"masked_nonfinite", masked_nonfinite}};
  auto it = groups.find(argc == 2 ? argv[1] : "");
  if (it == groups.end()) {
    std::cerr << "usage: replay <group>\n";
    return 2;
  }
  try {
    it->second();
  } catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
  std::cout << cases_run << " cases\n";
  return 0;
}
