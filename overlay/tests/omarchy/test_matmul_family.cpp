// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT
//
// Wave 6: the matmul family. BlockMaskedMM, GatherMM, SegmentedMM,
// GatherQMM, GatherQQMM, and QQMatmul, each valued against a host
// double-precision reference on small shapes, one edge-tile shape per op,
// and named-error pins for the unsupported quantization modes.

#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest/doctest.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <limits>
#include <random>
#include <thread>
#include <tuple>
#include <unistd.h>
#include <vector>

#include "mlx/backend/gpu/device_info.h"
#include "mlx/backend/cpu/device_info.h"
#include "mlx/backend/omarchy/trace.h"
#include "mlx/backend/omarchy/compute.h"
#include "mlx/backend/omarchy/coopmat_select.h"
#include "mlx/backend/omarchy/device.h"
#include "mlx/backend/omarchy/encoder.h"
#include "mlx/backend/omarchy/gather_tile_policy.h"
#include "mlx/backend/omarchy/matmul_direct_select.h"
#include "mlx/backend/omarchy/qmm_prefill_select.h"
#include "mlx/device.h"
#include "mlx/fast.h"
#include "mlx/ops.h"
#include "mlx/random.h"
#include "mlx/stream.h"
#include "mlx/transforms.h"

using namespace mlx::core;

namespace {

// The no-progress submit watchdog (device.cpp wait_for_timeline_progress)
// sizes its hang interval for hardware: a single-increment timeline wait
// shows no counter motion until its submit completes, so any dispatch that
// legitimately runs longer than MLX_OMARCHY_HANG_NO_PROGRESS_NS is
// misdiagnosed as a hung device. On hardware each prefill submit stays
// under the 10 s default; on the Mesa llvmpipe software rasterizer this
// repo develops against, one 4864x4864 prefill-shape quantized matmul
// takes tens of seconds, so the default window kills the tile case's
// jumbo sweep (and trips a teardown crash on the error path) even though
// the kernel is correct. Provision the documented env override before the
// first wait caches it (device.cpp env_ns_override is static-cached on
// first use): only when the driver is llvmpipe, only when the operator
// has not set a window already. Hardware keeps the 10 s default, and the
// MLX_OMARCHY_MAX_WALL_NS ceiling (30 min default) stays authoritative.
void provision_software_device_watchdog() {
  if (std::getenv("MLX_OMARCHY_HANG_NO_PROGRESS_NS") != nullptr) {
    return;
  }
  if (!gpu::is_available()) {
    return;
  }
  const auto& caps = omarchy::device(0).capabilities();
  if (caps.driver_id != VK_DRIVER_ID_MESA_LLVMPIPE) {
    return;
  }
  std::cout
      << "[provenance] llvmpipe detected: raising submit no-progress"
      << " window to 900 s for jumbo prefill-shape dispatches\n";
  setenv("MLX_OMARCHY_HANG_NO_PROGRESS_NS", "900000000000", 1);
}

} // namespace

int main(int argc, char** argv) {
  provision_software_device_watchdog();
  doctest::Context ctx;
  ctx.applyCommandLine(argc, argv);
  return ctx.run();
}

namespace {

void skip(const char* reason) {
  std::cout << "Skipping: " << reason << "\n";
}

Stream gpu_stream() {
  set_default_device(Device::gpu);
  return new_stream(Device::gpu);
}

// CapabilityReport fixture for the tile-family selectors (DEC-17): the
// measured parts these tests name all advertise the fp32 8x8x8 coopmat
// shape, a 32-lane subgroup, 1024-invocation workgroups and 32 KiB of
// shared memory, so a name-keyed check keeps the same pick it had when
// the selectors took a raw device-name string.
omarchy::CapabilityReport named_caps(const std::string& device_name) {
  omarchy::CapabilityReport caps;
  caps.device_name = device_name;
  caps.subgroup_size = 32u;
  caps.max_compute_work_group_invocations = 1024u;
  caps.max_compute_work_group_size = {1024u, 1024u, 1024u};
  caps.max_compute_shared_memory_size = 32768u;
  caps.cooperative_matrix_f32_8 = true;
  return caps;
}

// The bf16 fp gather kernel a dispatch picks on device 0 at decode-band
// index counts (below the 16-128 Group4 window), in the order of the direct
// site in primitives.cpp: nvfp4 lanes-8 on G13C/G13D (2 rows per lane from 6
// index rows), mxfp4 lanes-16 on G17C/G13C/G13D/G13G, then the zero-shmem
// 256t W2 builds: R2S8 for aligned nvfp4 off the R4 parts, R4S8 on the R4
// parts (G17C/G13G; specialized NVFP4/MXFP4 build when groups_per_row % 4 ==
// 0, else general), else the mxfp8 W4 build for aligned 8-bit, else the
// ROWS_PER_SG=2/4 LUT builds on capable shared memory, else the generic
// FpWord fallback.
omarchy::ComputeKernel expected_fp4_word_kernel(int bits, int group_size, int k, int index_count) {
  const auto& caps = omarchy::device(0).capabilities();
  const bool fast_part =
      (caps.subgroup_size == 32u ||
       caps.subgroup_size_32_admitted_max_wg >= 256u) &&
      caps.max_compute_work_group_invocations >= 256u &&
      caps.max_compute_work_group_size[0] >= 256u;
  const bool shuffle_ok =
      (caps.subgroup_operations & VK_SUBGROUP_FEATURE_SHUFFLE_BIT) != 0u;
  const bool arithmetic_ok =
      (caps.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0u;
  const bool w2_r4_part =
      omarchy::gather_qmm_fp4_w2_default_part(caps.device_name, index_count);
  const auto& dev = caps.device_name;
  const auto is = [&dev](const char* part) {
    return dev.find(part) != std::string::npos;
  };
  if (bits == 4 && fast_part && shuffle_ok) {
    if (group_size == 16 && (k % 64) == 0 && (is("G13C") || is("G13D"))) {
      return index_count >= 6 ? omarchy::ComputeKernel::GatherQmmNvfp4L8S8R2BF16
                              : omarchy::ComputeKernel::GatherQmmNvfp4L8S8BF16;
    }
    if (group_size == 32 && (k % 128) == 0 &&
        (is("G17C") || is("G13C") || is("G13D") || is("G13G"))) {
      return omarchy::ComputeKernel::GatherQmmMxfp4L16S8BF16;
    }
  }
  if (bits == 4 && fast_part && arithmetic_ok && !w2_r4_part &&
      group_size == 16 && (k % 64) == 0) {
    return omarchy::ComputeKernel::GatherQmmNvfp4W2R2S8BF16;
  }
  if (bits == 4 && fast_part && w2_r4_part) {
    if (group_size == 16 && (k % 64) == 0) {
      return omarchy::ComputeKernel::GatherQmmNvfp4W2R4S8BF16;
    }
    if (group_size == 32 && (k % 128) == 0) {
      return omarchy::ComputeKernel::GatherQmmMxfp4W2R4S8BF16;
    }
    return omarchy::ComputeKernel::GatherQmmFp4W2R4S8BF16;
  }
  if (bits == 8 && group_size == 32 && (k % 128) == 0 && fast_part) {
    return omarchy::ComputeKernel::GatherQmmMxfp8W4R4S8BF16;
  }
  const bool fp4_lut = caps.max_compute_shared_memory_size >= 3072u;
  if (bits == 4 && fp4_lut &&
      omarchy::gather_qmm_fp4word_rows2_part(caps.device_name)) {
    return omarchy::ComputeKernel::GatherQmmFp4Word2BF16;
  }
  if (bits == 4 && fp4_lut) {
    return omarchy::ComputeKernel::GatherQmmFp4WordBF16;
  }
  return omarchy::ComputeKernel::GatherQmmFpWordBF16;
}

// Kernel a bf16 x @ w.T prefill product dispatches on device 0: the
// 16x16x16 direct build where the part prefers it over the 8x8x8 routes
// (matmul_direct_c16_nax_default_part, Apple G17C), else the staged 8x8x8 tile.
int64_t dense_bf16_nt_kernel() {
  const auto& c = omarchy::device(0).capabilities();
  const bool nax = omarchy::matmul_direct_c16_nax_default_part(c.device_name) &&
      c.cooperative_matrix_bf16 &&
      omarchy::cooperative_matrix_advertises(
          c.cooperative_matrix_shapes,
          omarchy::matmul_direct_coopmat_shape_c16(omarchy::CoopmatType::BFloat16));
  return static_cast<int64_t>(
      nax ? omarchy::ComputeKernel::MatmulDirectBF16C16Nt
          : omarchy::ComputeKernel::MatmulBF16Coopmat);
}

// Pins the 8x8x8 and tile matmul routes for tests that compare them bit for
// bit: the 16x16x16 route the G17C default takes adds in its own order.
struct NoNaxC16 {
  NoNaxC16() { setenv("MLX_OMARCHY_MATMUL_NAX_C16", "0", 1); }
  ~NoNaxC16() { unsetenv("MLX_OMARCHY_MATMUL_NAX_C16"); }
};

bool compute_available() {
  if (!gpu::is_available()) {
    skip(
        "no qualifying Vulkan device (set MLX_OMARCHY_ALLOW_NON_APPLE=1 on"
        " a development machine).");
    return false;
  }
  return true;
}

bool float16_available() {
  const auto& capabilities = omarchy::device(0).capabilities();
  return capabilities.shader_float16 &&
      capabilities.storage_buffer_16bit_access;
}

std::string evaluation_error(array value) {
  try {
    value.eval();
  } catch (const std::exception& error) {
    return error.what();
  }
  return {};
}

std::vector<float> readback_f32(const Stream& stream, array value) {
  value = astype(value, float32, stream);
  value.eval();
  omarchy::get_command_encoder(stream).synchronize();
  const float* data = value.data<float>();
  return std::vector<float>(data, data + value.size());
}

// Exact bit equality of two readbacks of 16-bit (bf16 or f16) outputs.
// Widening those to f32 is lossless, so comparing the f32 bit patterns is
// comparing the 16-bit patterns; unlike operator== it tells +0 from -0.
bool bits_identical(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() &&
      std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

void expect_close(
    const std::vector<float>& device,
    const std::vector<float>& expected,
    double epsilon) {
  REQUIRE_EQ(device.size(), expected.size());
  for (size_t index = 0; index < expected.size(); ++index) {
    CHECK(device[index] == doctest::Approx(expected[index]).epsilon(epsilon));
  }
}

// fp32 accumulation against a double reference carries a small
// absolute error even where cancellation makes the expected value
// near zero; epsilon alone is pure relative, so add an atol floor.
// Any wrong scale, code, or index misses by O(1) and still fails.
void expect_close_tol(
    const std::vector<float>& device,
    const std::vector<float>& expected,
    double atol,
    double rtol) {
  REQUIRE_EQ(device.size(), expected.size());
  for (size_t index = 0; index < expected.size(); ++index) {
    // This doctest's rule is |a - b| <= eps * (scale + max(|a|, |b|)),
    // so scale(atol / rtol) makes the tolerance atol + rtol * max.
    CHECK(device[index] ==
        doctest::Approx(expected[index]).epsilon(rtol).scale(atol / rtol));
  }
}

double host_at(const std::vector<float>& values, size_t index) {
  return static_cast<double>(values[index]);
}

using cdouble = std::complex<double>;

array complex_array(const std::vector<cdouble>& values, Shape shape) {
  std::vector<complex64_t> host(values.size());
  for (size_t i = 0; i < values.size(); ++i) {
    host[i] = complex64_t(
        static_cast<float>(values[i].real()),
        static_cast<float>(values[i].imag()));
  }
  return array(host.begin(), std::move(shape), complex64);
}

std::vector<cdouble> readback_complex(const Stream& stream, array value) {
  value = contiguous(value, false, stream);
  value.eval();
  omarchy::get_command_encoder(stream).synchronize();
  const complex64_t* data = value.data<complex64_t>();
  std::vector<cdouble> out(value.size());
  for (size_t i = 0; i < value.size(); ++i) {
    out[i] = {data[i].real(), data[i].imag()};
  }
  return out;
}

void expect_complex_close(
    const std::vector<cdouble>& device,
    const std::vector<cdouble>& expected,
    double atol,
    double rtol) {
  REQUIRE_EQ(device.size(), expected.size());
  for (size_t index = 0; index < expected.size(); ++index) {
    INFO("index ", index, " got ", device[index], " expected ", expected[index]);
    CHECK(std::abs(device[index] - expected[index]) <=
        atol + rtol * std::abs(expected[index]));
  }
}

// Host affine quantizer matching the upstream affine_quantize kernel:
// the abs-dominant endpoint picks the scale sign, the q0 refinement pins
// that endpoint exactly, and clipped rounded codes pack LSB-first,
// 32/bits values per uint32 word.
struct HostQuantizedWeights {
  std::vector<uint32_t> words;
  std::vector<float> scales;
  std::vector<float> biases;
};

// Round values through a 16-bit dtype on the device and read the exact
// 16-bit values back, so host references see what the kernel sees.
std::vector<float> round_trip(
    const Stream& stream,
    const std::vector<float>& values,
    Dtype dtype) {
  array device(values.begin(), Shape{static_cast<int>(values.size())}, float32);
  return readback_f32(
      stream, astype(astype(device, dtype, stream), float32, stream));
}

HostQuantizedWeights host_affine_quantize(
    const std::vector<float>& matrix,
    int rows,
    int cols,
    int group_size,
    int bits) {
  HostQuantizedWeights result;
  int groups = cols / group_size;
  // Codes are a contiguous little-endian bit stream along the row, so a
  // 3-bit code can straddle two words (identical to the old layout for
  // 2, 4 and 8 bits).
  int words_per_row = cols * bits / 32;
  float n_bins = static_cast<float>((1 << bits) - 1);
  result.words.assign(static_cast<size_t>(rows) * words_per_row, 0);
  result.scales.resize(static_cast<size_t>(rows) * groups);
  result.biases.resize(static_cast<size_t>(rows) * groups);
  for (int row = 0; row < rows; ++row) {
    for (int group = 0; group < groups; ++group) {
      float w_max = -std::numeric_limits<float>::infinity();
      float w_min = std::numeric_limits<float>::infinity();
      for (int i = 0; i < group_size; ++i) {
        float value = matrix[row * cols + group * group_size + i];
        w_max = std::max(w_max, value);
        w_min = std::min(w_min, value);
      }
      bool min_dominant = std::abs(w_min) > std::abs(w_max);
      float scale = std::max((w_max - w_min) / n_bins, 1e-7f);
      if (!min_dominant) {
        scale = -scale;
      }
      float edge = min_dominant ? w_min : w_max;
      float q0 = std::round(edge / scale);
      if (q0 != 0.0f) {
        scale = edge / q0;
      }
      float bias = (q0 == 0.0f) ? 0.0f : edge;
      result.scales[row * groups + group] = scale;
      result.biases[row * groups + group] = bias;
      for (int i = 0; i < group_size; ++i) {
        float value = matrix[row * cols + group * group_size + i];
        float q = std::clamp(std::round((value - bias) / scale), 0.0f, n_bins);
        uint32_t code = static_cast<uint32_t>(q);
        int col = group * group_size + i;
        int bit_pos = col * bits;
        int shift = bit_pos % 32;
        result.words[row * words_per_row + bit_pos / 32] |= code << shift;
        if (shift + bits > 32) {
          result.words[row * words_per_row + bit_pos / 32 + 1] |=
              code >> (32 - shift);
        }
      }
    }
  }
  return result;
}

// Host dot in double precision: x row m against dequantized w row n,
// dequant = q * scale + bias.
std::vector<float> host_quantized_matmul(
    const HostQuantizedWeights& w,
    const std::vector<float>& x,
    int m,
    int n,
    int k,
    int group_size,
    int bits) {
  int words_per_row = k * bits / 32;
  int groups = k / group_size;
  uint32_t mask = (1u << bits) - 1u;
  std::vector<float> out(static_cast<size_t>(m) * n);
  for (int row = 0; row < m; ++row) {
    for (int column = 0; column < n; ++column) {
      double acc = 0.0;
      for (int inner = 0; inner < k; ++inner) {
        int bit_pos = inner * bits;
        int shift = bit_pos % 32;
        uint32_t word = w.words[column * words_per_row + bit_pos / 32];
        uint32_t code = word >> shift;
        if (shift + bits > 32) {
          code |= w.words[column * words_per_row + bit_pos / 32 + 1] <<
              (32 - shift);
        }
        code &= mask;
        double dequant = static_cast<double>(code) *
                w.scales[column * groups + inner / group_size] +
            w.biases[column * groups + inner / group_size];
        acc += host_at(x, row * k + inner) * dequant;
      }
      out[row * n + column] = static_cast<float>(acc);
    }
  }
  return out;
}

// Reference for the 4-bit f16 decode path. Native qmv (T = half) forms the
// per-group x sum from half-precision chain sums of each x quad,
// ((h0 + h1) + h2) + h3 rounded to half at every add, accumulated in float;
// qmm_vec.comp does the same on purpose (Q4_QUAD_LOAD under USE_FP16). A
// double-precision sum without that rounding drifts from the device by
// about bias * 2^-12 per quad, which grows with k (0.05 at k = 1024).
// x is rounded to half first, as the device receives it; the dot and the
// scale/bias terms stay in double.
std::vector<float> host_quantized_matmul_half_quad_sum(
    const HostQuantizedWeights& w,
    const std::vector<float>& x,
    int n,
    int k,
    int group_size) {
  int words_per_row = k / 8;
  int groups = k / group_size;
  std::vector<float> xh(k);
  for (int i = 0; i < k; ++i) {
    xh[i] = static_cast<float>(float16_t(x[i]));
  }
  auto half_add = [](float a, float b) {
    return static_cast<float>(float16_t(a + b));
  };
  std::vector<double> input_sum(groups, 0.0);
  for (int quad = 0; quad < k / 4; ++quad) {
    float chain = half_add(
        half_add(half_add(xh[4 * quad], xh[4 * quad + 1]), xh[4 * quad + 2]),
        xh[4 * quad + 3]);
    input_sum[(4 * quad) / group_size] += chain;
  }
  std::vector<float> out(n);
  for (int column = 0; column < n; ++column) {
    double acc = 0.0;
    for (int g = 0; g < groups; ++g) {
      double dot = 0.0;
      for (int inner = g * group_size; inner < (g + 1) * group_size; ++inner) {
        uint32_t word = w.words[column * words_per_row + inner / 8];
        dot += static_cast<double>((word >> ((inner % 8) * 4)) & 0xFu) *
            xh[inner];
      }
      acc += w.scales[column * groups + g] * dot +
          w.biases[column * groups + g] * input_sum[g];
    }
    out[column] = static_cast<float>(acc);
  }
  return out;
}

// The GatherQQMM / QQMatmul affine contract carries no biases: the
// dequantized value is q * scale only.
std::vector<float> host_scale_only_quantized_matmul(
    const HostQuantizedWeights& w,
    const std::vector<float>& x,
    int m,
    int n,
    int k,
    int group_size,
    int bits) {
  HostQuantizedWeights zero_bias = w;
  std::fill(zero_bias.biases.begin(), zero_bias.biases.end(), 0.0f);
  return host_quantized_matmul(zero_bias, x, m, n, k, group_size, bits);
}

// BlockMaskedMM reference: a masked block contributes nothing, so the
// element-level filter below is exact upstream block semantics including
// partial edge blocks; the out mask multiplies whole blocks afterwards.
std::vector<float> block_masked_reference(
    const std::vector<float>& a, // (batch, m, k)
    const std::vector<float>& b, // (batch, k, n)
    const std::vector<uint8_t>& lhs_mask,
    const std::vector<uint8_t>& rhs_mask,
    const std::vector<float>* out_mask, // nullptr when absent
    int batch,
    int m,
    int k,
    int n,
    int bs) {
  int tm = (m + bs - 1) / bs;
  int tk = (k + bs - 1) / bs;
  int tn = (n + bs - 1) / bs;
  std::vector<float> expected(static_cast<size_t>(batch) * m * n, 0.0f);
  for (int bt = 0; bt < batch; ++bt) {
    for (int r = 0; r < m; ++r) {
      for (int c = 0; c < n; ++c) {
        double acc = 0.0;
        for (int inner = 0; inner < k; ++inner) {
          bool a_keep =
              lhs_mask[(static_cast<size_t>(bt) * tm + r / bs) * tk +
                       inner / bs];
          bool b_keep =
              rhs_mask[(static_cast<size_t>(bt) * tk + inner / bs) * tn +
                       c / bs];
          if (a_keep && b_keep) {
            acc += host_at(a, (static_cast<size_t>(bt) * m + r) * k + inner) *
                host_at(b, (static_cast<size_t>(bt) * k + inner) * n + c);
          }
        }
        float value = static_cast<float>(acc);
        if (out_mask) {
          value *= (*out_mask)[(static_cast<size_t>(bt) * tm + r / bs) * tn +
                               c / bs];
        }
        expected[(static_cast<size_t>(bt) * m + r) * n + c] = value;
      }
    }
  }
  return expected;
}

// Plain double-precision matmul over stacked operand values.
std::vector<float> host_matmul(
    const std::vector<float>& a, // (m, k) or (batch, m, k)
    const std::vector<float>& b, // (k, n) or (batch, k, n)
    int batch,
    int m,
    int k,
    int n) {
  std::vector<float> out(static_cast<size_t>(batch) * m * n);
  for (int bt = 0; bt < batch; ++bt) {
    for (int r = 0; r < m; ++r) {
      for (int c = 0; c < n; ++c) {
        double acc = 0.0;
        for (int inner = 0; inner < k; ++inner) {
          acc += host_at(a, (static_cast<size_t>(bt) * m + r) * k + inner) *
              host_at(b, (static_cast<size_t>(bt) * k + inner) * n + c);
        }
        out[(static_cast<size_t>(bt) * m + r) * n + c] =
            static_cast<float>(acc);
      }
    }
  }
  return out;
}

} // namespace

TEST_CASE("single-row matmul covers columns beyond the dispatch limit") {
  if (!compute_available()) {
    return;
  }
  const int n = 32 * 65535 + 1;
  Stream stream = gpu_stream();
  std::vector<float> values(n);
  for (int i = 0; i < n; ++i) {
    values[i] = float(1 + i % 7);
  }
  auto got = readback_f32(stream, matmul(
      array({2.5f}, Shape{1, 1}),
      array(values.begin(), Shape{1, n}, float32), stream));
  REQUIRE_EQ(got.size(), values.size());
  for (size_t i = 0; i < values.size(); ++i) {
    CHECK_EQ(got[i], 2.5f * values[i]);
  }
}

TEST_CASE("dense matmul supports complex64 values") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  uint64_t dispatches_before =
      omarchy::trace::counters().vk_compute_dispatches.load();
  std::vector<cdouble> a_values{
      {1.0, 2.0}, {-0.5, 0.25}, {2.0, -1.0},
      {0.75, -0.5}, {1.5, 0.0}, {-1.0, 1.25}};
  std::vector<cdouble> b_values{
      {0.5, -1.0}, {1.0, 0.25},
      {-2.0, 0.5}, {0.75, -0.25},
      {1.25, 1.5}, {-0.5, 2.0}};
  std::vector<cdouble> expected(4);
  for (int row = 0; row < 2; ++row) {
    for (int column = 0; column < 2; ++column) {
      cdouble sum{};
      for (int inner = 0; inner < 3; ++inner) {
        sum += a_values[row * 3 + inner] * b_values[inner * 2 + column];
      }
      expected[row * 2 + column] = sum;
    }
  }
  array out = matmul(
      complex_array(a_values, Shape{2, 3}),
      complex_array(b_values, Shape{3, 2}),
      stream);
  expect_complex_close(readback_complex(stream, out), expected, 1e-6, 1e-5);
  CHECK(omarchy::trace::counters().vk_compute_dispatches.load() >
      dispatches_before);
}

TEST_CASE("dense matmul supports general bias rank and half values") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();

  SUBCASE("general AddMM broadcast") {
    std::vector<float> a_values(2 * 3 * 4);
    std::vector<float> b_values(2 * 4 * 5);
    std::vector<float> c_values(2 * 5);
    for (size_t i = 0; i < a_values.size(); ++i) {
      a_values[i] = static_cast<float>(static_cast<int>(i % 9) - 4) / 8.0f;
    }
    for (size_t i = 0; i < b_values.size(); ++i) {
      b_values[i] = static_cast<float>(static_cast<int>(i % 7) - 3) / 8.0f;
    }
    for (size_t i = 0; i < c_values.size(); ++i) {
      c_values[i] = static_cast<float>(i + 1) / 16.0f;
    }
    std::vector<float> expected(2 * 3 * 5);
    for (int batch = 0; batch < 2; ++batch) {
      for (int row = 0; row < 3; ++row) {
        for (int column = 0; column < 5; ++column) {
          double sum = 0.0;
          for (int inner = 0; inner < 4; ++inner) {
            sum += host_at(a_values, (batch * 3 + row) * 4 + inner) *
                host_at(b_values, (batch * 4 + inner) * 5 + column);
          }
          expected[(batch * 3 + row) * 5 + column] =
              static_cast<float>(0.5 * sum + 2.0 * c_values[batch * 5 + column]);
        }
      }
    }
    array a(a_values.begin(), Shape{2, 3, 4}, float32);
    array b(b_values.begin(), Shape{2, 4, 5}, float32);
    array c(c_values.begin(), Shape{2, 1, 5}, float32);
    expect_close(
        readback_f32(stream, addmm(c, a, b, 0.5f, 2.0f, stream)),
        expected,
        1e-6);
  }

  SUBCASE("rank six broadcasted matrix vector") {
    std::vector<float> a_values(2 * 2 * 3 * 4);
    std::vector<float> b_values(2 * 2 * 2 * 4);
    for (size_t i = 0; i < a_values.size(); ++i) {
      a_values[i] = static_cast<float>(static_cast<int>(i % 11) - 5) / 8.0f;
    }
    for (size_t i = 0; i < b_values.size(); ++i) {
      b_values[i] = static_cast<float>(static_cast<int>(i % 5) - 2) / 4.0f;
    }
    std::vector<float> expected;
    expected.reserve(2 * 2 * 2 * 3);
    for (int batch0 = 0; batch0 < 2; ++batch0) {
      for (int batch2 = 0; batch2 < 2; ++batch2) {
        for (int batch3 = 0; batch3 < 2; ++batch3) {
          for (int row = 0; row < 3; ++row) {
            double sum = 0.0;
            for (int inner = 0; inner < 4; ++inner) {
              size_t a_index = ((batch0 * 2 + batch2) * 3 + row) * 4 + inner;
              size_t b_index =
                  ((batch0 * 2 + batch2) * 2 + batch3) * 4 + inner;
              sum += host_at(a_values, a_index) * host_at(b_values, b_index);
            }
            expected.push_back(static_cast<float>(sum));
          }
        }
      }
    }
    array a(a_values.begin(), Shape{2, 1, 2, 1, 3, 4}, float32);
    array b_column(b_values.begin(), Shape{2, 1, 2, 2, 1, 4}, float32);
    array b = swapaxes(b_column, -1, -2, stream);
    expect_close(readback_f32(stream, matmul(a, b, stream)), expected, 1e-6);
  }

  SUBCASE("float16 transposed lhs and wide AddMM") {
    std::vector<float> a_storage{
        0.25f, -0.5f, 0.75f, 1.0f, -0.25f, 0.5f};
    std::vector<float> b_values{
        0.5f, -0.25f, 1.0f, 0.75f,
        -1.0f, 0.5f, 0.25f, -0.5f};
    std::vector<float> c_values{0.125f, -0.25f, 0.5f, 0.75f};
    array a_dense(a_storage.begin(), Shape{2, 3}, float32);
    array a = astype(swapaxes(a_dense, -1, -2, stream), float16, stream);
    array b = astype(
        array(b_values.begin(), Shape{2, 4}, float32), float16, stream);
    array c = astype(array(c_values.begin(), Shape{4}, float32), float16, stream);
    std::vector<float> expected(3 * 4);
    for (int row = 0; row < 3; ++row) {
      for (int column = 0; column < 4; ++column) {
        double sum = 0.0;
        for (int inner = 0; inner < 2; ++inner) {
          sum += host_at(a_storage, inner * 3 + row) *
              host_at(b_values, inner * 4 + column);
        }
        expected[row * 4 + column] =
            static_cast<float>(sum + c_values[column]);
      }
    }
    expect_close(
        readback_f32(stream, addmm(c, a, b, 1.0f, 1.0f, stream)),
        expected,
        1e-5);
  }
}

// Dense f32 matmul across the shapes the 8x8x8 cooperative-matrix gate
// accepts (dispatch_matmul, primitives.cpp) plus the shapes it must
// refuse. On a device reporting cooperative_matrix_f32_8 (Honeykrisp
// honeykrisp-coopmat branch, AGX_SIMDMAT=1) the gated cases run
// MatmulF32Coopmat; on llvmpipe and stock Mesa every case runs the 16x16
// tile. Operands are small integers so both kernels are exact and the
// comparison is equality, not a tolerance.
TEST_CASE("CMAT16 tile builds pin 32-lane subgroups on wave64 drivers") {
  using mlx::core::omarchy::ComputeKernel;
  using mlx::core::omarchy::kernel_subgroup32_workgroup;
  using mlx::core::omarchy::qmm_cmat16_lanes;
  using mlx::core::omarchy::qmm_cmat16_rows_default;
  // Every CMAT16 tile twin must declare its built-for subgroup width so
  // pipeline creation pins requiredSubgroupSize = 32 on native-wave64
  // drivers (RADV RDNA3: min 32, max 64 — without the pin the workgroup
  // runs 64-lane subgroups against a shader staged for 8x32).
  const uint32_t rows = qmm_cmat16_rows_default();
  CHECK(kernel_subgroup32_workgroup(
            ComputeKernel::QmmPrefillCoopmat16BF16) == 64u);
  CHECK(kernel_subgroup32_workgroup(
            ComputeKernel::QmmPrefillCoopmat16BF16K32) == 64u);
  CHECK(kernel_subgroup32_workgroup(
            ComputeKernel::QmmPrefillCoopmat16BF16K64) == 64u);
  CHECK(kernel_subgroup32_workgroup(
            ComputeKernel::QmmPrefillCoopmat16BF16M64) ==
        qmm_cmat16_lanes(64u));
  CHECK(kernel_subgroup32_workgroup(
            ComputeKernel::QmmPrefillCoopmat16BF16M64K32) ==
        qmm_cmat16_lanes(64u));
  CHECK(kernel_subgroup32_workgroup(
            ComputeKernel::QmmPrefillCoopmat16BF16M64K64) ==
        qmm_cmat16_lanes(64u));
  CHECK(kernel_subgroup32_workgroup(
            ComputeKernel::QmmPrefillCoopmat16BF16M128) ==
        qmm_cmat16_lanes(128u));
  CHECK(kernel_subgroup32_workgroup(
            ComputeKernel::QmmPrefillCoopmat16BF16M128K32) ==
        qmm_cmat16_lanes(128u));
  CHECK(kernel_subgroup32_workgroup(
            ComputeKernel::QmmPrefillCoopmat16BF16M128K64) ==
        qmm_cmat16_lanes(128u));
  CHECK(kernel_subgroup32_workgroup(
            ComputeKernel::QmmPrefillCoopmat16BF16M128K32N64) ==
        qmm_cmat16_lanes(128u));
  // The route default tile and its pin agree by construction.
  CHECK(kernel_subgroup32_workgroup(omarchy::qmm_cmat16_kernel(
            rows, omarchy::qmm_cmat16_stepk_default())) ==
        qmm_cmat16_lanes(rows));
}

TEST_CASE("register-blocked f16 matmul matches the 16x16 tile bit for bit") {
  if (!compute_available()) {
    return;
  }
  if (!float16_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const NoNaxC16 no_nax;
  // The 64x64 register-blocked kernel takes matrix_m >= 32; the same
  // product over a 16-row slice of A runs the 16x16 tile. Each output
  // visits k in the same ascending order with the same zero padding
  // to a multiple of 16, so the stored f16 bits must agree exactly.
  // Shapes follow the prefill attention matmuls: probs @ v (k tail
  // 1052 % 16 = 12, n = 64) and q @ k^T (k = 64, transposed b, n
  // tail), both with a batch of three.
  struct Case {
    int m;
    int k;
    int n;
    bool b_transposed;
  };
  auto bits = [](array x) {
    eval(x);
    return std::vector<uint16_t>(
        x.data<uint16_t>(), x.data<uint16_t>() + x.size());
  };
  for (const Case& c : {Case{40, 1052, 64, false}, Case{70, 64, 70, true},
                        Case{32, 16, 128, false}}) {
    Shape a_shape{3, c.m, c.k};
    Shape b_shape = c.b_transposed ? Shape{3, c.n, c.k} : Shape{3, c.k, c.n};
    std::vector<float> av(3 * c.m * c.k);
    std::vector<float> bv(3 * c.k * c.n);
    for (size_t i = 0; i < av.size(); ++i) {
      av[i] = std::sin(0.13f * static_cast<float>(i)) * 0.5f;
    }
    for (size_t i = 0; i < bv.size(); ++i) {
      bv[i] = std::cos(0.29f * static_cast<float>(i)) * 0.5f;
    }
    array a = astype(array(av.begin(), a_shape, float32), float16, stream);
    array b = astype(array(bv.begin(), b_shape, float32), float16, stream);
    if (c.b_transposed) {
      b = swapaxes(b, 1, 2, stream);
    }
    array full = matmul(a, b, stream);
    array head = matmul(slice(a, {0, 0, 0}, {3, 16, c.k}, stream), b, stream);
    auto full_bits = bits(full);
    auto head_bits = bits(head);
    size_t mismatches = 0;
    for (int batch = 0; batch < 3; ++batch) {
      for (int row = 0; row < 16; ++row) {
        for (int col = 0; col < c.n; ++col) {
          mismatches += full_bits[(batch * c.m + row) * c.n + col] !=
              head_bits[(batch * 16 + row) * c.n + col];
        }
      }
    }
    INFO("m=" << c.m << " k=" << c.k << " n=" << c.n
              << " bT=" << c.b_transposed);
    CHECK_EQ(mismatches, 0u);
    // Host reference under the f32-order anchor bound, so a shared
    // wrong answer cannot pass both kernels.
    array wide = astype(full, float32, stream);
    eval(wide);
    const float* got = wide.data<float>();
    float max_err = 0.0f;
    for (int batch = 0; batch < 3; ++batch) {
      for (int row = 0; row < c.m; ++row) {
        for (int col = 0; col < c.n; ++col) {
          double sum = 0.0;
          for (int inner = 0; inner < c.k; ++inner) {
            float x = float16_t(av[(batch * c.m + row) * c.k + inner]);
            float y = float16_t(
                c.b_transposed ? bv[(batch * c.n + col) * c.k + inner]
                               : bv[(batch * c.k + inner) * c.n + col]);
            sum += static_cast<double>(x) * y;
          }
          max_err = std::max(
              max_err,
              std::abs(got[(batch * c.m + row) * c.n + col] -
                       static_cast<float>(sum)));
        }
      }
    }
    CHECK_LT(max_err, 0.05f);
  }
}

TEST_CASE("the 64-row coopmat prefill tile is a q4-g64 FullN route only") {
  using mlx::core::omarchy::coopmat_tile_rows;
  using mlx::core::omarchy::qmm_prefill_allow_rows64;
  const std::string g16s = "Apple M4 Pro (G16S B1)";
  const uint32_t n_groups = 64u; // a fill-large column grid
  // Allowed: 4-bit group-64 transposed and FullN at M >= 128 on G16S.
  CHECK(qmm_prefill_allow_rows64(true, true));
  CHECK(coopmat_tile_rows(
            128u, n_groups, named_caps(g16s), qmm_prefill_allow_rows64(true, true)) ==
        64u);
  const std::string g17c = "Apple M5 Max (G17C B1)";
  CHECK(coopmat_tile_rows(
            128u, n_groups, named_caps(g17c), qmm_prefill_allow_rows64(true, true)) ==
        32u);
  // Refused: another bf16 format (not q4-g64) at the same shape.
  CHECK_FALSE(qmm_prefill_allow_rows64(false, true));
  CHECK(coopmat_tile_rows(
            128u, n_groups, named_caps(g16s), qmm_prefill_allow_rows64(false, true)) ==
        32u);
  // Refused: a non-FullN N (the X32 build) at the same shape.
  CHECK_FALSE(qmm_prefill_allow_rows64(true, false));
  CHECK(coopmat_tile_rows(
            128u, n_groups, named_caps(g16s), qmm_prefill_allow_rows64(true, false)) ==
        32u);
  // G13G takes 64 rows when allowed and the 64-row grid fills the part;
  // when disallowed or under the occupancy floor, or on parts outside
  // G16S and G13G, it stays 32 rows.
  const std::string g13g = "Apple M1 (G13G B1)";
  CHECK(coopmat_tile_rows(
            128u, n_groups, named_caps(g13g), qmm_prefill_allow_rows64(true, true)) ==
        64u);
  CHECK(coopmat_tile_rows(
            128u, n_groups, named_caps(g13g), qmm_prefill_allow_rows64(false, true)) ==
        32u);
  CHECK(coopmat_tile_rows(
            128u, 16u, named_caps(g13g), qmm_prefill_allow_rows64(true, true)) == 32u);
  // G13G takes the 128-row tile from M 129 (ShiftM) below 256, but keeps
  // the exact 64-row grid where M is a whole number of 64-row tiles.
  CHECK(coopmat_tile_rows(
            200u, n_groups, named_caps(g13g), qmm_prefill_allow_rows64(true, true)) ==
        128u);
  CHECK(coopmat_tile_rows(
            192u, n_groups, named_caps(g13g), qmm_prefill_allow_rows64(true, true)) ==
        64u);
  CHECK(coopmat_tile_rows(
            200u, n_groups, named_caps("Apple M2 Max (G14C B1)"),
            qmm_prefill_allow_rows64(true, true)) != 128u);
  CHECK(coopmat_tile_rows(
            128u, n_groups, named_caps("Apple M2 Max (G14C B1)"), true) == 32u);
  // G13C (32 cores): 2 m-groups x 64 n-groups meets the SG4 floor
  // exactly (128 >= 32 x 4), so the 64-row tile wins at this boundary;
  // the pin below it stays 32 on the wider G14C part (128 < 38 x 4).
  CHECK(coopmat_tile_rows(
            128u, n_groups, named_caps("Apple M1 Max (G13C C0)"), true) == 64u);
}

TEST_CASE("the small-M qmm prefill arm on G16S: the occupancy floor governs") {
  using mlx::core::omarchy::coopmat_tile_rows;
  const std::string g16s = "Apple M4 Pro (G16S B1)";
  // G16S carries its core count (M4 Pro, 20-core GPU, J616s/T6040), so
  // the measured occupancy floor (6 workgroups/core,
  // receipts/2026-09-14-qmm-occupancy-tilem) governs the small-M arm:
  // grids under 20*6 = 120 workgroups step down to the 16-row twin,
  // wider grids keep the shipped 32-row tile, and M <= 16 keeps its
  // unconditional 16-row tile. At M in 17..31 one 32-row m-group covers
  // the prompt (the kit workload is M=23, 9 of 32 tile rows dead).
  CHECK(coopmat_tile_rows(16u, 64u, named_caps(g16s), false) == 16u);
  // M=23: n_groups = ceil(N/32); N=1024 -> 32, N=2048 -> 64,
  // N=4096 -> 128, N=12288 -> 384. The floor boundary is exact.
  CHECK(coopmat_tile_rows(23u, 32u, named_caps(g16s), false) == 16u);
  CHECK(coopmat_tile_rows(23u, 64u, named_caps(g16s), false) == 16u);
  CHECK(coopmat_tile_rows(23u, 119u, named_caps(g16s), false) == 16u);
  CHECK(coopmat_tile_rows(23u, 120u, named_caps(g16s), false) == 32u);
  CHECK(coopmat_tile_rows(23u, 128u, named_caps(g16s), false) == 32u);
  CHECK(coopmat_tile_rows(23u, 384u, named_caps(g16s), false) == 32u);
  // Deeper in the arm four 32-row m-groups need a smaller column grid.
  CHECK(coopmat_tile_rows(127u, 29u, named_caps(g16s), false) == 16u); // 4*29 < 120
  CHECK(coopmat_tile_rows(127u, 30u, named_caps(g16s), false) == 32u); // 4*30 = 120
  // The 64-row default at M >= 128 keeps its fill gate now that the
  // core count is known; the tile64 receipt's shapes still fill.
  CHECK(coopmat_tile_rows(128u, 64u, named_caps(g16s), true) == 64u);
  CHECK(coopmat_tile_rows(128u, 128u, named_caps(g16s), true) == 64u);
  // A 64-row grid too small to fill the part falls to the floor
  // compare instead of the vacuous always-64.
  CHECK(coopmat_tile_rows(128u, 32u, named_caps(g16s), true) == 32u); // 64<120 -> floor 128>=120
  // A part with a known core count still steps a small grid down.
  const std::string m1max = "Apple M1 Max (G13C C0)";
  CHECK(coopmat_tile_rows(23u, 2u, named_caps(m1max), false) == 16u);
}

namespace {

// Saves and restores one environment variable so a test can pin an
// unset state without leaking it (pattern: EnvGuard in test_runtime.cpp).
struct EnvGuard {
  const char* name;
  bool had_value = false;
  std::string value;
  explicit EnvGuard(const char* n) : name(n) {
    if (const char* current = std::getenv(name)) {
      had_value = true;
      value = current;
    }
  }
  ~EnvGuard() {
    if (had_value) {
      setenv(name, value.c_str(), 1);
    } else {
      unsetenv(name);
    }
  }
};

}  // namespace

TEST_CASE("cmat16 tilen selector honors the env pick and stays host-only") {
  using K = omarchy::ComputeKernel;
  EnvGuard tilen_env("MLX_OMARCHY_QMM_CMAT16_TILEN");
  const std::string rdna4 = "AMD Radeon RX 9070 (RADV GFX1201)";
  const std::string rdna3 = "AMD Radeon RX 7600 (RADV GFX1102)";
  const std::string apple = "Apple M4 Pro (G16S)";

  // Unset env: the device default rules — RDNA4 (GFX120x) takes the
  // measured 64-wide strip, everything else the tuned 32.
  unsetenv("MLX_OMARCHY_QMM_CMAT16_TILEN");
  CHECK(omarchy::qmm_cmat16_tilen_requested(rdna4) == 64u);
  CHECK(omarchy::qmm_cmat16_tilen_requested(rdna3) == 32u);
  CHECK(omarchy::qmm_cmat16_tilen_requested(apple) == 32u);
  CHECK(omarchy::qmm_cmat16_tilen_requested("") == 32u);
  // Explicit picks override the device default on every part.
  setenv("MLX_OMARCHY_QMM_CMAT16_TILEN", "64", 1);
  CHECK(omarchy::qmm_cmat16_tilen_requested(rdna3) == 64u);
  CHECK(omarchy::qmm_cmat16_tilen_requested(apple) == 64u);
  setenv("MLX_OMARCHY_QMM_CMAT16_TILEN", "32", 1);
  CHECK(omarchy::qmm_cmat16_tilen_requested(rdna4) == 32u);
  // Unrecognized values keep the device default.
  setenv("MLX_OMARCHY_QMM_CMAT16_TILEN", "128", 1);
  CHECK(omarchy::qmm_cmat16_tilen_requested(rdna4) == 64u);
  CHECK(omarchy::qmm_cmat16_tilen_requested(apple) == 32u);
  setenv("MLX_OMARCHY_QMM_CMAT16_TILEN", "", 1);
  CHECK(omarchy::qmm_cmat16_tilen_requested(rdna4) == 64u);
  unsetenv("MLX_OMARCHY_QMM_CMAT16_TILEN");

  CHECK(omarchy::qmm_cmat16_shared_bytes(128u, 32u, 32u) == 12288u);
  CHECK(omarchy::qmm_cmat16_shared_bytes(128u, 32u, 64u) == 16384u);
  CHECK(omarchy::qmm_cmat16_shared_bytes(128u, 64u, 32u) == 22528u);
  CHECK(omarchy::qmm_cmat16_shared_bytes(32u, 16u, 32u) == 4096u);

  CHECK(omarchy::qmm_cmat16_kernel(128u, 32u, 64u) ==
        K::QmmPrefillCoopmat16BF16M128K32N64);
  CHECK(omarchy::qmm_cmat16_kernel(128u, 32u, 32u) ==
        K::QmmPrefillCoopmat16BF16M128K32);
  // N64 exists only for M128K32: other combos keep their N32 twin.
  CHECK(omarchy::qmm_cmat16_kernel(128u, 64u, 64u) ==
        K::QmmPrefillCoopmat16BF16M128K64);
  CHECK(omarchy::qmm_cmat16_kernel(64u, 32u, 64u) ==
        K::QmmPrefillCoopmat16BF16M64K32);
}

TEST_CASE("register-blocked f32 matmul matches the 16x16 tile bit for bit") {
  if (!compute_available()) {
    return;
  }
  const auto& caps = omarchy::device(0).capabilities();
  if (caps.cooperative_matrix_f32_8 && caps.subgroup_size == 32u) {
    // f32 products at m >= 32 take the direct or staged cooperative
    // matrix there; the 64x64 f32 tile serves drivers without it.
    skip("cooperative_matrix_f32_8 present; f32 takes the cooperative-matrix routes");
    return;
  }
  Stream stream = gpu_stream();
  // The 16-row slice compares against the 16x16 tile, not the split-K route.
  EnvGuard splitk("MLX_OMARCHY_MATMUL_SPLITK_F32");
  setenv("MLX_OMARCHY_MATMUL_SPLITK_F32", "0", 1);
  // Without the cooperative matrix, f32 at matrix_m >= 32 runs the
  // 64x64 register-blocked tile (MatmulRbF32) and a 16-row slice of A
  // runs the 16x16 tile (MatmulF32). Both visit k in ascending order
  // with one float accumulator and zero padding to a multiple of 16, so
  // the stored f32 bits must agree exactly. Shapes: a k tail (1052 % 16
  // = 12), a transposed b with an n tail, a column-major lhs, a square
  // 256 product, and a batch of three in each.
  struct Case {
    int m;
    int k;
    int n;
    bool a_transposed;
    bool b_transposed;
  };
  auto bits = [](array x) {
    eval(x);
    return std::vector<uint32_t>(
        x.data<uint32_t>(), x.data<uint32_t>() + x.size());
  };
  for (const Case& c :
       {Case{40, 1052, 64, false, false}, Case{70, 64, 70, false, true},
        Case{48, 96, 80, true, false}, Case{256, 256, 256, false, false},
        Case{33, 17, 35, true, true}}) {
    Shape a_shape = c.a_transposed ? Shape{3, c.k, c.m} : Shape{3, c.m, c.k};
    Shape b_shape = c.b_transposed ? Shape{3, c.n, c.k} : Shape{3, c.k, c.n};
    std::vector<float> av(3 * c.m * c.k);
    std::vector<float> bv(3 * c.k * c.n);
    for (size_t i = 0; i < av.size(); ++i) {
      av[i] = std::sin(0.13f * static_cast<float>(i)) * 0.5f;
    }
    for (size_t i = 0; i < bv.size(); ++i) {
      bv[i] = std::cos(0.29f * static_cast<float>(i)) * 0.5f;
    }
    array a = array(av.begin(), a_shape, float32);
    array b = array(bv.begin(), b_shape, float32);
    if (c.a_transposed) {
      a = swapaxes(a, 1, 2, stream);
    }
    if (c.b_transposed) {
      b = swapaxes(b, 1, 2, stream);
    }
    array full = matmul(a, b, stream);
    array head = matmul(slice(a, {0, 0, 0}, {3, 16, c.k}, stream), b, stream);
    INFO("m=" << c.m << " k=" << c.k << " n=" << c.n
              << " aT=" << c.a_transposed << " bT=" << c.b_transposed);
    // Each product is the last dispatch of its own evaluation, so the
    // kernel it ran is readable right after eval. Without these two
    // checks the bit comparison also passes when the new route is never
    // taken (both sides would run MatmulF32).
    eval(full);
    omarchy::get_command_encoder(stream).synchronize();
    CHECK_EQ(omarchy::trace::counters().last_dispatched_kernel.load(),
             static_cast<int64_t>(omarchy::ComputeKernel::MatmulRbF32));
    eval(head);
    omarchy::get_command_encoder(stream).synchronize();
    CHECK_EQ(omarchy::trace::counters().last_dispatched_kernel.load(),
             static_cast<int64_t>(omarchy::ComputeKernel::MatmulF32));
    auto full_bits = bits(full);
    auto head_bits = bits(head);
    size_t mismatches = 0;
    for (int batch = 0; batch < 3; ++batch) {
      for (int row = 0; row < 16; ++row) {
        for (int col = 0; col < c.n; ++col) {
          mismatches += full_bits[(batch * c.m + row) * c.n + col] !=
              head_bits[(batch * 16 + row) * c.n + col];
        }
      }
    }
    CHECK_EQ(mismatches, 0u);
    // Host reference over every row, so a shared wrong answer cannot
    // pass both kernels.
    const float* got = full.data<float>();
    float max_err = 0.0f;
    for (int batch = 0; batch < 3; ++batch) {
      for (int row = 0; row < c.m; ++row) {
        for (int col = 0; col < c.n; ++col) {
          double sum = 0.0;
          for (int inner = 0; inner < c.k; ++inner) {
            float x = c.a_transposed
                ? av[(batch * c.k + inner) * c.m + row]
                : av[(batch * c.m + row) * c.k + inner];
            float y = c.b_transposed ? bv[(batch * c.n + col) * c.k + inner]
                                     : bv[(batch * c.k + inner) * c.n + col];
            sum += static_cast<double>(x) * y;
          }
          max_err = std::max(
              max_err,
              std::abs(got[(batch * c.m + row) * c.n + col] -
                       static_cast<float>(sum)));
        }
      }
    }
    CHECK_LT(max_err, 1e-3f);
  }
}

TEST_CASE("f32 addmm at 32 or more rows keeps its bias off the register-blocked tile") {
  if (!compute_available()) {
    return;
  }
  const auto& caps = omarchy::device(0).capabilities();
  if (caps.cooperative_matrix_f32_8 && caps.subgroup_size == 32u) {
    skip("cooperative_matrix_f32_8 present; f32 takes the cooperative-matrix routes");
    return;
  }
  Stream stream = gpu_stream();
  // matmul_rb.comp never reads input_c, so the MatmulRbF32 gate must
  // exclude products with a bias (!use_c). An f32 addmm at m >= 32 with a
  // non-zero bias and alpha, beta != 1 must stay on MatmulF32 and match
  // the host reference; dropping the gate would lose the 2 * c term.
  const int batches = 2;
  const int m = 40;
  const int k = 72;
  const int n = 48;
  std::vector<float> av(batches * m * k);
  std::vector<float> bv(batches * k * n);
  std::vector<float> cv(batches * n);
  for (size_t i = 0; i < av.size(); ++i) {
    av[i] = std::sin(0.11f * static_cast<float>(i)) * 0.5f;
  }
  for (size_t i = 0; i < bv.size(); ++i) {
    bv[i] = std::cos(0.23f * static_cast<float>(i)) * 0.5f;
  }
  for (size_t i = 0; i < cv.size(); ++i) {
    cv[i] = 0.25f + static_cast<float>(i % 7) / 8.0f;
  }
  array a(av.begin(), Shape{batches, m, k}, float32);
  array b(bv.begin(), Shape{batches, k, n}, float32);
  array c(cv.begin(), Shape{batches, 1, n}, float32);
  array out = addmm(c, a, b, 0.5f, 2.0f, stream);
  eval(out);
  omarchy::get_command_encoder(stream).synchronize();
  CHECK_EQ(omarchy::trace::counters().last_dispatched_kernel.load(),
           static_cast<int64_t>(omarchy::ComputeKernel::MatmulF32));
  const float* got = out.data<float>();
  float max_err = 0.0f;
  for (int batch = 0; batch < batches; ++batch) {
    for (int row = 0; row < m; ++row) {
      for (int col = 0; col < n; ++col) {
        double sum = 0.0;
        for (int inner = 0; inner < k; ++inner) {
          sum += static_cast<double>(av[(batch * m + row) * k + inner]) *
              bv[(batch * k + inner) * n + col];
        }
        const double expected = 0.5 * sum + 2.0 * cv[batch * n + col];
        max_err = std::max(
            max_err,
            static_cast<float>(std::abs(
                got[(batch * m + row) * n + col] - expected)));
      }
    }
  }
  CHECK_LT(max_err, 1e-4f);
}

TEST_CASE("qwen4 router scores gate: only the decode-shape transposed GEMV dispatches") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  // qwen4_router_scores_f32.comp hardcodes a row-major [n, k] weight
  // read, an unbatched [1, n] store, and a raw alpha=1 product: the gate
  // must refuse every shape outside those invariants (#1798), where it
  // previously read [k, n] memory as [n, k] or ran batched rows it does
  // not write. Each excluded arm asserts both the refused route and the
  // values, so a buggy gate cannot hide behind either check.
  const auto& c_caps = omarchy::device(0).capabilities();
  const auto& c_hw = omarchy::device(0).hardware_capabilities();
  const bool sg_ok = (c_hw.subgroup_size == 32u ||
                      c_hw.subgroup_size_32_admitted_max_wg >= 128u) &&
      (c_hw.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) !=
          0u &&
      c_caps.storage_buffer_16bit_access;
  const char* r_env = omarchy::env_str("MLX_OMARCHY_ROUTER_SCORES");
  const bool router_on = r_env == nullptr || std::strcmp(r_env, "0") != 0;
  const int k = 2048;
  const int n = 256;
  std::vector<float> xv(k);
  std::vector<float> wv(n * k);
  for (size_t i = 0; i < xv.size(); ++i) {
    xv[i] = std::sin(0.17f * static_cast<float>(i)) * 0.25f;
  }
  for (size_t i = 0; i < wv.size(); ++i) {
    wv[i] = std::cos(0.31f * static_cast<float>(i)) * 0.02f;
  }
  // wv is row-major (n, k): x @ w.T means out[c] = sum xv[inner] * wv[c * k + inner].
  std::vector<float> ref_wt(1 * n);
  for (int c = 0; c < n; ++c) {
    double acc = 0.0;
    for (int inner = 0; inner < k; ++inner) {
      acc += static_cast<double>(xv[inner]) *
          static_cast<double>(wv[static_cast<size_t>(c) * k + inner]);
    }
    ref_wt[static_cast<size_t>(c)] = static_cast<float>(acc);
  }
  const auto kernel_of = [&](array out) {
    eval(out);
    omarchy::get_command_encoder(stream).synchronize();
    return omarchy::trace::counters().last_dispatched_kernel.load();
  };
  const auto close_to = [&](const array& out, const std::vector<float>& ref) {
    const float* got = out.data<float>();
    float max_err = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) {
      max_err = std::max(max_err, std::abs(got[i] - ref[i]));
    }
    return max_err;
  };

  array x(xv.begin(), Shape{1, k}, float32);
  array w(wv.begin(), Shape{n, k}, float32);
  array w_t = transpose(w, stream);

  // The canonical router shape still takes the fused kernel where the
  // device supports it.
  array routed = matmul(x, w_t, stream);
  const int64_t routed_kernel = kernel_of(routed);
  CHECK_EQ(routed_kernel,
           static_cast<int64_t>(
               sg_ok && router_on ? omarchy::ComputeKernel::Qwen4RouterScoresF32
                                  : omarchy::ComputeKernel::MatmulF32));
  CHECK_LT(close_to(routed, ref_wt), 1e-3f);

  // Non-transposed f32 (k, n): the weight read would index [k, n] as
  // [n, k].
  array b_nt(wv.begin(), Shape{k, n}, float32);
  array out_nt = matmul(x, b_nt, stream);
  CHECK_NE(kernel_of(out_nt),
           static_cast<int64_t>(omarchy::ComputeKernel::Qwen4RouterScoresF32));
  CHECK_LT(close_to(out_nt, host_matmul(xv, wv, 1, 1, k, n)), 1e-3f);

  // A bf16 (n, k) weight promotes .T to a contiguous (k, n) f32 buffer:
  // the live Qwen4 router shape (#1798).
  array w_bf16(wv.begin(), Shape{n, k}, bfloat16);
  array w_promoted = astype(transpose(w_bf16, stream), float32, stream);
  array out_promoted = matmul(x, w_promoted, stream);
  CHECK_NE(kernel_of(out_promoted),
           static_cast<int64_t>(omarchy::ComputeKernel::Qwen4RouterScoresF32));
  CHECK_LT(close_to(out_promoted, ref_wt), 0.1f);

  // Batched m == 1: one workgroup writes only the first [1, n] row.
  array x_bat(xv.begin(), Shape{1, k}, float32);
  x_bat = broadcast_to(x_bat, Shape{3, 1, k}, stream);
  array out_bat = matmul(x_bat, w_t, stream);
  CHECK_NE(kernel_of(out_bat),
           static_cast<int64_t>(omarchy::ComputeKernel::Qwen4RouterScoresF32));
  CHECK_EQ(out_bat.shape(), Shape({3, 1, n}));
  std::vector<float> ref_bat;
  for (int bt = 0; bt < 3; ++bt) {
    ref_bat.insert(ref_bat.end(), ref_wt.begin(), ref_wt.end());
  }
  CHECK_LT(close_to(out_bat, ref_bat), 0.1f);

  // A bias (use_c) and a non-unit alpha both write different values than
  // the kernel's raw product.
  std::vector<float> cv(n, 0.5f);
  array c_bias(cv.begin(), Shape{1, n}, float32);
  array out_addmm = addmm(c_bias, x, w_t, 1.0f, 1.0f, stream);
  CHECK_NE(kernel_of(out_addmm),
           static_cast<int64_t>(omarchy::ComputeKernel::Qwen4RouterScoresF32));
  std::vector<float> ref_addmm(n);
  for (int col = 0; col < n; ++col) {
    ref_addmm[col] = ref_wt[col] + cv[col];
  }
  CHECK_LT(close_to(out_addmm, ref_addmm), 0.1f);

  array out_alpha = addmm(c_bias, x, w_t, 2.0f, 0.0f, stream);
  CHECK_NE(kernel_of(out_alpha),
           static_cast<int64_t>(omarchy::ComputeKernel::Qwen4RouterScoresF32));
  std::vector<float> ref_alpha(n);
  for (int col = 0; col < n; ++col) {
    ref_alpha[col] = 2.0f * ref_wt[col];
  }
  CHECK_LT(close_to(out_alpha, ref_alpha), 0.1f);
}

TEST_CASE("direct matmul route: first matching row wins, else the shipped route") {
  using omarchy::ComputeKernel;
  using omarchy::DirectMatmulRoute;
  const DirectMatmulRoute shipped{ComputeKernel::MatmulDirectF16Nt, 64u};
  const DirectMatmulRoute wide{ComputeKernel::MatmulDirectF16Nn, 128u};
  const DirectMatmulRoute any_g13{ComputeKernel::MatmulDirectF16Tn, 64u};
  const std::array<omarchy::DirectMatmulRow, 2> rows{{
      {"G13G", float16, false, true, 128u, 64u, wide},
      {"G13", float16, false, true, 32u, 32u, any_g13},
  }};
  auto pick = [&](std::string_view device, Dtype dtype, bool a_t, bool b_t,
                  uint32_t m, uint32_t n) {
    return omarchy::select_direct_matmul_route(
        rows, device, dtype, a_t, b_t, m, n, shipped);
  };
  const auto m1 = pick("Apple M1 (G13G B1)", float16, false, true, 512u, 4096u);
  CHECK(m1.kernel == wide.kernel);
  CHECK_EQ(m1.tile_n, 128u);
  // Below the first row's m or n floor, the next matching row takes over.
  CHECK(pick("Apple M1 (G13G B1)", float16, false, true, 127u, 4096u).kernel ==
        any_g13.kernel);
  CHECK(pick("Apple M1 (G13G B1)", float16, false, true, 512u, 63u).kernel ==
        any_g13.kernel);
  // The chip key is a device-name substring.
  CHECK(pick("Apple M1 Max (G13C C0)", float16, false, true, 512u, 4096u).kernel ==
        any_g13.kernel);
  // Another chip, dtype, or orientation keeps the shipped route. bf16 and
  // f16 are distinct keys although both are 16-bit.
  const auto g14 = pick("Apple M2 (G14G B1)", float16, false, true, 512u, 4096u);
  CHECK(g14.kernel == shipped.kernel);
  CHECK_EQ(g14.tile_n, 64u);
  CHECK(pick("Apple M1 (G13G B1)", float32, false, true, 512u, 4096u).kernel ==
        shipped.kernel);
  CHECK(pick("Apple M1 (G13G B1)", bfloat16, false, true, 512u, 4096u).kernel ==
        shipped.kernel);
  CHECK(pick("Apple M1 (G13G B1)", float16, false, false, 512u, 4096u).kernel ==
        shipped.kernel);
  CHECK(pick("Apple M1 (G13G B1)", float16, true, true, 512u, 4096u).kernel ==
        shipped.kernel);
  // A 128-wide route never applies below n = 64, even if its row allows it.
  const std::array<omarchy::DirectMatmulRow, 1> loose{{
      {"G13G", float16, false, true, 32u, 32u, wide},
  }};
  CHECK(omarchy::select_direct_matmul_route(
            loose, "Apple M1 (G13G B1)", float16, false, true, 512u, 48u,
            shipped).kernel == shipped.kernel);
  CHECK_EQ(omarchy::select_direct_matmul_route(
               loose, "Apple M1 (G13G B1)", float16, false, true, 512u, 64u,
               shipped).tile_n, 128u);
}

TEST_CASE("direct matmul route: the shipped rows apply only on the measured chips") {
  using omarchy::ComputeKernel;
  const omarchy::DirectMatmulRoute shipped{ComputeKernel::Count, 0u};
  auto kernel = [&](std::string_view device, Dtype dtype, bool a_t, bool b_t) {
    return omarchy::select_direct_matmul_route(
        omarchy::kDirectMatmulRows, device, dtype, a_t, b_t, 4096u, 4096u,
        shipped).kernel;
  };
  for (std::string_view chip : {"Apple M1 (G13G B1)", "Apple M1 Max (G13C C0)"}) {
    CHECK(kernel(chip, float16, false, true) == ComputeKernel::MatmulDirectF16NtK4S8);
    CHECK(kernel(chip, float16, true, false) == ComputeKernel::MatmulDirectF16TnWS8);
    CHECK(kernel(chip, float16, false, false) == shipped.kernel);
    CHECK(kernel(chip, bfloat16, true, false) == ComputeKernel::MatmulDirectBF16TnWS8);
    CHECK(kernel(chip, float32, false, true) == ComputeKernel::MatmulDirectF32NtK4S8);
  }
  // Per-chip rows (MatmulGap H15, H16).
  CHECK(kernel("Apple M1 Max (G13C C0)", bfloat16, false, true) ==
        ComputeKernel::MatmulDirectBF16NtK4S8);
  CHECK(kernel("Apple M1 (G13G B1)", bfloat16, false, true) ==
        ComputeKernel::MatmulDirectBF16Nt);
  // No G13G f32 a @ b row: it lost 8 to 42 % at k 2560 and at n 9728 (MatmulGap H36).
  CHECK(kernel("Apple M1 (G13G B1)", float32, false, false) == shipped.kernel);
  CHECK(kernel("Apple M1 (G13G B1)", float32, true, false) ==
        ComputeKernel::MatmulDirectF32TnWS8);
  CHECK(kernel("Apple M1 Max (G13C C0)", float32, false, false) == shipped.kernel);
  CHECK(kernel("Apple M1 Max (G13C C0)", float32, true, false) == shipped.kernel);
  // M2 Max (device name per receipts/2026-10-04-hwprobe-device-info): three
  // rows (MatmulGap H20); every other cell keeps the shipped route.
  constexpr std::string_view g14c = "Apple M2 Max (G14C B1)";
  CHECK(kernel(g14c, bfloat16, true, false) ==
        ComputeKernel::MatmulDirectBF16TnWS8);
  CHECK(kernel(g14c, bfloat16, false, true) ==
        ComputeKernel::MatmulDirectBF16NtK4S8);
  CHECK(kernel(g14c, float16, false, true) ==
        ComputeKernel::MatmulDirectF16NtK2S8);
  for (Dtype dtype : {float16, bfloat16, float32}) {
    for (bool a_t : {false, true}) {
      for (bool b_t : {false, true}) {
        bool row = (dtype == bfloat16 && a_t != b_t) ||
            (dtype == float16 && !a_t && b_t);
        if (!row) {
          CHECK(kernel(g14c, dtype, a_t, b_t) == shipped.kernel);
        }
      }
    }
  }
}

TEST_CASE("direct matmul route: MLX_OMARCHY_DIRECT_MATMUL overrides the part key") {
  using omarchy::ComputeKernel;
  const omarchy::DirectMatmulRoute shipped{ComputeKernel::Count, 0u};
  auto kernel = [&](std::string_view device, Dtype dtype, bool a_t, bool b_t) {
    return omarchy::select_direct_matmul_route(
        omarchy::kDirectMatmulRows, device, dtype, a_t, b_t, 4096u, 4096u,
        shipped).kernel;
  };
  constexpr std::string_view g14c = "Apple M2 Max (G14C B1)";
  constexpr const char* kEnv = "MLX_OMARCHY_DIRECT_MATMUL";
  // The M3 parts have no rows of their own; every cell keeps the shipped
  // route with the variable unset.
  unsetenv(kEnv);
  omarchy::env_note_eval();
  for (std::string_view chip : {"Apple M3 (G15G B1)", "Apple M3 Pro (G15S B1)",
                              "Apple M3 Max (G15C B1)"}) {
    CAPTURE(chip);
    CHECK(kernel(chip, bfloat16, true, false) == shipped.kernel);
    CHECK(kernel(chip, float16, false, true) == shipped.kernel);
  }
  // "0" keeps the shipped route even on a measured part.
  setenv(kEnv, "0", 1);
  omarchy::env_note_eval();
  CHECK(kernel(g14c, bfloat16, true, false) == shipped.kernel);
  // "1" is the native match: G14C rows still apply on G14C, none on M3.
  setenv(kEnv, "1", 1);
  omarchy::env_note_eval();
  CHECK(kernel(g14c, bfloat16, true, false) ==
        ComputeKernel::MatmulDirectBF16TnWS8);
  CHECK(kernel("Apple M3 Pro (G15S B1)", bfloat16, true, false) ==
        shipped.kernel);
  // A device-name substring aliases the part key: the unlisted M3 parts run
  // the aliased part's measured rows, and "G14C" matches G14C cells only.
  setenv(kEnv, "G14C", 1);
  omarchy::env_note_eval();
  for (std::string_view chip : {"Apple M3 (G15G B1)", "Apple M3 Pro (G15S B1)",
                              "Apple M3 Max (G15C B1)"}) {
    CAPTURE(chip);
    CHECK(kernel(chip, bfloat16, true, false) ==
          ComputeKernel::MatmulDirectBF16TnWS8);
    CHECK(kernel(chip, bfloat16, false, true) ==
          ComputeKernel::MatmulDirectBF16NtK4S8);
    CHECK(kernel(chip, float16, false, true) ==
          ComputeKernel::MatmulDirectF16NtK2S8);
    CHECK(kernel(chip, float32, false, false) == shipped.kernel);
  }
  // An alias that names no row keeps the shipped route.
  setenv(kEnv, "G15S", 1);
  omarchy::env_note_eval();
  CHECK(kernel(g14c, bfloat16, true, false) == shipped.kernel);
  // Unset restores the native match.
  unsetenv(kEnv);
  omarchy::env_note_eval();
  CHECK(kernel(g14c, bfloat16, true, false) ==
        ComputeKernel::MatmulDirectBF16TnWS8);
  CHECK(kernel("Apple M3 Pro (G15S B1)", bfloat16, true, false) ==
        shipped.kernel);
}

TEST_CASE("direct matmul route: every row starts at its measured m floor") {
  using omarchy::ComputeKernel;
  const omarchy::DirectMatmulRoute shipped{ComputeKernel::Count, 0u};
  struct Floor {
    std::string_view device;
    Dtype dtype;
    bool a_t;
    bool b_t;
    uint32_t m;
    uint32_t n;
    ComputeKernel kernel;
  };
  const Floor floors[] = {
      {"Apple M1 (G13G B1)", float16, false, true, 512u, 4096u, ComputeKernel::MatmulDirectF16NtK4S8},
      {"Apple M1 (G13G B1)", float16, true, false, 1024u, 4096u, ComputeKernel::MatmulDirectF16TnWS8},
      {"Apple M1 (G13G B1)", bfloat16, true, false, 512u, 4096u, ComputeKernel::MatmulDirectBF16TnWS8},
      {"Apple M1 (G13G B1)", bfloat16, false, true, 4096u, 4096u, ComputeKernel::MatmulDirectBF16Nt},
      {"Apple M1 (G13G B1)", float32, false, true, 512u, 4096u, ComputeKernel::MatmulDirectF32NtK4S8},
      {"Apple M1 (G13G B1)", float32, true, false, 512u, 4096u, ComputeKernel::MatmulDirectF32TnWS8},
      {"Apple M1 Max (G13C C0)", float16, false, true, 512u, 4096u, ComputeKernel::MatmulDirectF16NtK4S8},
      {"Apple M1 Max (G13C C0)", float16, true, false, 4096u, 4096u, ComputeKernel::MatmulDirectF16TnWS8},
      {"Apple M1 Max (G13C C0)", bfloat16, true, false, 4096u, 4096u, ComputeKernel::MatmulDirectBF16TnWS8},
      {"Apple M1 Max (G13C C0)", bfloat16, false, true, 512u, 4096u, ComputeKernel::MatmulDirectBF16NtK4S8},
      {"Apple M1 Max (G13C C0)", float32, false, true, 4096u, 4096u, ComputeKernel::MatmulDirectF32NtK4S8},
      {"Apple M1 Ultra (G13D C0)", float16, false, true, 512u, 4096u, ComputeKernel::MatmulDirectF16NtK4S8},
      {"Apple M1 Ultra (G13D C0)", float16, true, false, 4096u, 4096u, ComputeKernel::MatmulDirectF16TnWS8},
      {"Apple M1 Ultra (G13D C0)", bfloat16, true, false, 4096u, 4096u, ComputeKernel::MatmulDirectBF16TnWS8},
      {"Apple M1 Ultra (G13D C0)", bfloat16, false, true, 512u, 4096u, ComputeKernel::MatmulDirectBF16NtK4S8},
      {"Apple M1 Ultra (G13D C0)", float32, false, true, 4096u, 4096u, ComputeKernel::MatmulDirectF32NtK4S8},
      {"Apple M2 Max (G14C B1)", float16, false, true, 1024u, 4096u, ComputeKernel::MatmulDirectF16NtK2S8},
      {"Apple M2 Max (G14C B1)", bfloat16, false, true, 512u, 4096u, ComputeKernel::MatmulDirectBF16NtK4S8},
      {"Apple M2 Max (G14C B1)", bfloat16, true, false, 4096u, 4096u, ComputeKernel::MatmulDirectBF16TnWS8},
      {"Apple M4 Pro (G16S B1)", bfloat16, false, false, 512u, 1024u, ComputeKernel::MatmulDirectBF16NnK6S8},
      {"Apple M4 Pro (G16S B1)", bfloat16, false, true, 512u, 1024u, ComputeKernel::MatmulDirectBF16NtK4S8},
      {"Apple M4 Pro (G16S B1)", bfloat16, true, false, 1024u, 1024u, ComputeKernel::MatmulDirectBF16TnWS8},
      {"Apple M4 Pro (G16S B1)", bfloat16, true, false, 512u, 12288u, ComputeKernel::MatmulDirectBF16TnWS8},
      {"Apple M4 Pro (G16S B1)", float16, false, true, 512u, 1024u, ComputeKernel::MatmulDirectF16NtK4S8},
      {"Apple M4 Pro (G16S B1)", float16, true, false, 1024u, 1024u, ComputeKernel::MatmulDirectF16TnWS8},
      {"Apple M4 Pro (G16S B1)", float16, true, false, 512u, 12288u, ComputeKernel::MatmulDirectF16TnWS8},
      {"Apple M5 Max (G17C B1)", bfloat16, true, false, 4096u, 4096u, ComputeKernel::MatmulDirectBF16TnWS8},
      {"Apple M5 Max (G17C B1)", bfloat16, false, true, 512u, 4096u, ComputeKernel::MatmulDirectBF16NtK4S8},
      {"Apple M5 Max (G17C B1)", float16, false, true, 1024u, 4096u, ComputeKernel::MatmulDirectF16NtK2S8},
  };
  for (const auto& f : floors) {
    CAPTURE(f.device);
    CAPTURE(f.m);
    CAPTURE(f.n);
    auto route = [&](uint32_t m, uint32_t n) {
      return omarchy::select_direct_matmul_route(
          omarchy::kDirectMatmulRows, f.device, f.dtype, f.a_t, f.b_t, m, n,
          shipped).kernel;
    };
    CHECK(route(f.m, f.n) == f.kernel);
    CHECK(route(f.m * 2u, f.n) == f.kernel);
    CHECK(route(f.m - 1u, f.n) == shipped.kernel);
    CHECK(route(f.m, f.n - 1u) == shipped.kernel);
  }
  // One floors entry per table row: a row added without its entry fails here.
  CHECK_EQ(std::size(floors), omarchy::kDirectMatmulRows.size());
}

TEST_CASE("direct bf16 NN K_UNROLL=6 SWIZZLE_ROWS=8 matches the base direct kernel bit for bit") {
  if (!compute_available()) {
    return;
  }
  const auto& caps = omarchy::device(0).capabilities();
  if (!caps.cooperative_matrix_bf16_8 || !caps.cooperative_matrix_f32_8 ||
      caps.subgroup_size != 32 || omarchy::env_flag("MLX_OMARCHY_NO_COOPMAT")) {
    skip("requires bf16 8x8x8 direct cooperative-matrix matmul");
    return;
  }
  EnvGuard direct_guard("MLX_OMARCHY_DIRECT_MATMUL");
  const NoNaxC16 no_nax;
  Stream stream = gpu_stream();
  std::mt19937 gen(20261204);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
  // Cover both K divisible by 48 (6*8) and a non-multiple tail (K=400).
  for (int k : {384, 400}) {
    const int m = 512, n = 1024;
    std::vector<float> av(static_cast<size_t>(m) * k);
    std::vector<float> bv(static_cast<size_t>(k) * n);
    for (auto& v : av) v = dist(gen);
    for (auto& v : bv) v = dist(gen);
    array a(av.begin(), Shape{m, k}, bfloat16);
    array b(bv.begin(), Shape{k, n}, bfloat16);
    eval({a, b});
    auto run = [&](const char* env_val) {
      setenv("MLX_OMARCHY_DIRECT_MATMUL", env_val, 1);
      omarchy::env_note_eval();
      array out = matmul(a, b, stream);
      out.eval();
      omarchy::get_command_encoder(stream).synchronize();
      REQUIRE_MESSAGE(evaluation_error(out).empty(), evaluation_error(out));
      const int64_t dispatched =
          omarchy::trace::counters().last_dispatched_kernel.load();
      return std::pair{readback_f32(stream, out), dispatched};
    };
    CAPTURE(k);
    auto [base_out, base_kernel] = run("0");
    auto [k6s8_out, k6s8_kernel] = run("G16S");
    CHECK_EQ(base_kernel, static_cast<int64_t>(omarchy::ComputeKernel::MatmulDirectBF16Nn));
    CHECK_EQ(k6s8_kernel, static_cast<int64_t>(omarchy::ComputeKernel::MatmulDirectBF16NnK6S8));
    REQUIRE_EQ(k6s8_out.size(), base_out.size());
    CHECK(k6s8_out == base_out);
  }
}

TEST_CASE("direct cooperative-matrix matmul matches the 16-row slices in every orientation") {
  if (!compute_available()) {
    return;
  }
  if (!float16_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const NoNaxC16 no_nax;
  // Tail slices under 16 f32 rows compare against the 16x16 tile, not split-K.
  EnvGuard splitk("MLX_OMARCHY_MATMUL_SPLITK_F32");
  setenv("MLX_OMARCHY_MATMUL_SPLITK_F32", "0", 1);
  // On a cooperative-matrix device, f16 and f32 with m >= 32 take
  // MatmulDirect, and bf16 does too where the bf16 shape exists
  // (cooperative_matrix_bf16_8); every 16-row slice of A runs the 16x16
  // tile (f16, bf16) or the staged coopmat tile (f32). All keep one f32
  // accumulator over ascending k on the same operand values, so every
  // stored bit must agree - including the edge tiles that shift back to
  // m - 32 / n - 32 and recompute their neighbour's outputs.
  struct Case {
    int m;
    int k;
    int n;
    bool a_t;
    bool b_t;
  };
  auto bytes = [](array x) {
    eval(x);
    const uint8_t* p = x.data<uint8_t>();
    return std::vector<uint8_t>(p, p + x.nbytes());
  };
  std::vector<Dtype> dtypes{float16, float32};
  if (omarchy::device(0).capabilities().cooperative_matrix_bf16_8) {
    dtypes.push_back(bfloat16);
  }
  for (Dtype dtype : dtypes) {
    // The first five shapes are small. The last seven are above the route-row
    // floors with n = 4096 and m not a multiple of 64 (520, 1030, 2054, 4100), so
    // on a chip with rows the row kernels run their partial row tiles; k = 32
    // keeps the slice reference cheap. Partial column tiles (n = 4098) are
    // covered by the shape sweep in the receipt, not here.
    for (const Case& c :
         {Case{142, 88, 200, false, false}, Case{142, 40, 72, false, true},
          Case{142, 64, 72, true, false}, Case{142, 16, 34, true, true},
          Case{32, 8, 32, false, false}, Case{520, 32, 4096, false, true},
          Case{520, 32, 4096, true, false}, Case{520, 32, 4096, false, false},
          Case{1030, 32, 4096, false, true}, Case{1030, 32, 4096, true, false},
          Case{2054, 32, 4096, false, false}, Case{4100, 32, 4096, true, false}}) {
      std::vector<float> av(2 * c.m * c.k);
      std::vector<float> bv(2 * c.k * c.n);
      for (size_t i = 0; i < av.size(); ++i) {
        av[i] = std::sin(0.37f * static_cast<float>(i));
      }
      for (size_t i = 0; i < bv.size(); ++i) {
        bv[i] = std::cos(0.23f * static_cast<float>(i));
      }
      array a = astype(
          array(av.begin(), c.a_t ? Shape{2, c.k, c.m} : Shape{2, c.m, c.k},
                float32),
          dtype, stream);
      array b = astype(
          array(bv.begin(), c.b_t ? Shape{2, c.n, c.k} : Shape{2, c.k, c.n},
                float32),
          dtype, stream);
      if (c.a_t) {
        a = swapaxes(a, 1, 2, stream);
      }
      if (c.b_t) {
        b = swapaxes(b, 1, 2, stream);
      }
      const size_t row_bytes = static_cast<size_t>(c.n) * size_of(dtype);
      auto full = bytes(matmul(a, b, stream));
      size_t mismatched_rows = 0;
      for (int row0 = 0; row0 < c.m; row0 += 16) {
        int rows = std::min(16, c.m - row0);
        auto part = bytes(matmul(
            slice(a, {0, row0, 0}, {2, row0 + rows, c.k}, stream), b,
            stream));
        for (int batch = 0; batch < 2; ++batch) {
          for (int row = 0; row < rows; ++row) {
            mismatched_rows += std::memcmp(
                full.data() + (batch * c.m + row0 + row) * row_bytes,
                part.data() + (batch * rows + row) * row_bytes,
                row_bytes) != 0;
          }
        }
      }
      INFO("dtype=" << dtype << " m=" << c.m << " k=" << c.k << " n=" << c.n
                    << " aT=" << c.a_t << " bT=" << c.b_t);
      CHECK_EQ(mismatched_rows, 0u);
    }
  }
}

TEST_CASE("dense f32 matmul matches host across coopmat-gated shapes") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const auto& caps = omarchy::device(0).capabilities();
  const bool coopmat_device =
      caps.cooperative_matrix_f32_8 && caps.subgroup_size == 32;
  std::cout << "[provenance] cooperative_matrix_f32_8="
            << (caps.cooperative_matrix_f32_8 ? 1 : 0)
            << " subgroup_size=" << caps.subgroup_size << " -> gated shapes run "
            << (coopmat_device ? "MatmulF32Coopmat" : "MatmulF32 (16x16 tile)")
            << "\n";

  std::mt19937 rng(20260908);
  std::uniform_int_distribution<int> small(-4, 4);
  auto integers = [&](size_t count) {
    std::vector<float> values(count);
    for (auto& v : values) {
      v = static_cast<float>(small(rng));
    }
    return values;
  };
  // Operand a is (batch, m, k) row-major on the host; the device view is
  // either that array or a transposed view of its (batch, k, m) copy so
  // the kernel sees the column-major flag with the same values.
  auto operand = [&](const std::vector<float>& values,
                     int batch,
                     int rows,
                     int cols,
                     bool transposed) {
    if (!transposed) {
      return array(values.begin(), Shape{batch, rows, cols}, float32);
    }
    std::vector<float> swapped(values.size());
    for (int bt = 0; bt < batch; ++bt) {
      for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
          swapped[(static_cast<size_t>(bt) * cols + c) * rows + r] =
              values[(static_cast<size_t>(bt) * rows + r) * cols + c];
        }
      }
    }
    return transpose(
        array(swapped.begin(), Shape{batch, cols, rows}, float32),
        {0, 2, 1},
        stream);
  };
  auto run = [&](const char* label,
                 int batch,
                 int m,
                 int k,
                 int n,
                 bool a_t,
                 bool b_t,
                 bool gated) {
    INFO(label, " batch=", batch, " m=", m, " k=", k, " n=", n,
         " a_t=", a_t, " b_t=", b_t, " path=",
         (gated && coopmat_device ? "coopmat" : "tiled"));
    auto a_values = integers(static_cast<size_t>(batch) * m * k);
    auto b_values = integers(static_cast<size_t>(batch) * k * n);
    std::vector<float> expected = host_matmul(a_values, b_values, batch, m, k, n);
    std::vector<float> got = readback_f32(
        stream,
        matmul(
            operand(a_values, batch, m, k, a_t),
            operand(b_values, batch, k, n, b_t),
            stream));
    REQUIRE_EQ(got.size(), expected.size());
    float max_abs_err = 0.0f;
    for (size_t i = 0; i < expected.size(); ++i) {
      REQUIRE(std::isfinite(got[i]));
      max_abs_err = std::max(max_abs_err, std::fabs(got[i] - expected[i]));
    }
    std::cout << "[matmul-f32] " << label << " " << batch << "x" << m << "x"
              << k << "x" << n << (a_t ? " aT" : " a") << (b_t ? " bT" : " b")
              << " path=" << (gated && coopmat_device ? "coopmat" : "tiled")
              << " max_abs_err=" << max_abs_err << "\n";
    CHECK_EQ(max_abs_err, 0.0f);
  };

  struct Case {
    const char* label;
    int batch, m, k, n;
    bool gated;
  };
  const Case cases[] = {
      {"cube8", 1, 8, 8, 8, false},
      {"cube64", 1, 64, 64, 64, true},
      {"cube128", 1, 128, 128, 128, true},
      {"batched4x32", 4, 32, 32, 32, true},
      {"odd17x23x19", 1, 17, 23, 19, false},
  };
  for (const auto& c : cases) {
    for (bool a_t : {false, true}) {
      for (bool b_t : {false, true}) {
        run(c.label, c.batch, c.m, c.k, c.n, a_t, b_t, c.gated);
      }
    }
  }

  // Nonzero element offsets through slices of a larger parent. A slice at
  // a 16-byte aligned offset with 4-aligned row gaps keeps the coopmat
  // gate; a slice one column over breaks the alignment and must take the
  // tiled kernel on every device.
  {
    const int m = 32, k = 40, n = 24;
    const int pad_rows = 8, pad_cols = 12;
    auto parent_a = integers(static_cast<size_t>(m + pad_rows) * (k + pad_cols));
    auto parent_b = integers(static_cast<size_t>(k + pad_rows) * (n + pad_cols));
    array pa(parent_a.begin(), Shape{m + pad_rows, k + pad_cols}, float32);
    array pb(parent_b.begin(), Shape{k + pad_rows, n + pad_cols}, float32);
    for (int column0 : {4, 5}) {
      const bool gated = column0 % 4 == 0;
      INFO("slice column offset ", column0, " path=",
           (gated && coopmat_device ? "coopmat" : "tiled"));
      std::vector<float> a_values(static_cast<size_t>(m) * k);
      std::vector<float> b_values(static_cast<size_t>(k) * n);
      for (int r = 0; r < m; ++r) {
        for (int c = 0; c < k; ++c) {
          a_values[static_cast<size_t>(r) * k + c] = parent_a
              [static_cast<size_t>(r + pad_rows) * (k + pad_cols) + c + column0];
        }
      }
      for (int r = 0; r < k; ++r) {
        for (int c = 0; c < n; ++c) {
          b_values[static_cast<size_t>(r) * n + c] = parent_b
              [static_cast<size_t>(r + pad_rows) * (n + pad_cols) + c + column0];
        }
      }
      std::vector<float> expected = host_matmul(a_values, b_values, 1, m, k, n);
      array a = slice(pa, {pad_rows, column0}, {pad_rows + m, column0 + k}, stream);
      array b = slice(pb, {pad_rows, column0}, {pad_rows + k, column0 + n}, stream);
      std::vector<float> got = readback_f32(stream, matmul(a, b, stream));
      REQUIRE_EQ(got.size(), expected.size());
      float max_abs_err = 0.0f;
      for (size_t i = 0; i < expected.size(); ++i) {
        REQUIRE(std::isfinite(got[i]));
        max_abs_err = std::max(max_abs_err, std::fabs(got[i] - expected[i]));
      }
      std::cout << "[matmul-f32] slice col" << column0 << " " << m << "x" << k
                << "x" << n << " path="
                << (gated && coopmat_device ? "coopmat" : "tiled")
                << " max_abs_err=" << max_abs_err << "\n";
      CHECK_EQ(max_abs_err, 0.0f);
    }
  }
}

// Round-to-nearest-even bf16 quantization of an f32 value: the exact
// arithmetic of the kernel drain's bf16_store (NaN quiet bit included),
// so a host f32 sum can be folded onto the bf16 grid the way the shader
// folds it.
float host_bf16_round(float value) {
  uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  if (std::isnan(value)) {
    bits = (bits >> 16) | 0x40u;
  } else {
    bits = (bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16;
  }
  bits <<= 16;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

// Double-precision host matmul over (batch, m, k) x (batch, k, n), k
// innermost per row for cache locality, rows split across threads so the
// 1053x4864x4864 model shapes stay inside a single GPU-lock window.
std::vector<float> host_matmul_bf16_reference(
    const std::vector<float>& a, // (batch, m, k)
    const std::vector<float>& b, // (batch, k, n)
    int batch,
    int m,
    int k,
    int n) {
  std::vector<float> out(static_cast<size_t>(batch) * m * n, 0.0f);
  unsigned threads = std::thread::hardware_concurrency();
  if (threads == 0u) {
    threads = 4u;
  }
  threads = std::min(threads, static_cast<unsigned>(m));
  auto worker = [&](unsigned t) {
    size_t row_begin = static_cast<size_t>(m) * t / threads;
    size_t row_end = static_cast<size_t>(m) * (t + 1u) / threads;
    for (int bt = 0; bt < batch; ++bt) {
      for (size_t r = row_begin; r < row_end; ++r) {
        std::vector<double> acc(n, 0.0);
        const float* a_row =
            &a[(static_cast<size_t>(bt) * m + r) * k];
        for (int inner = 0; inner < k; ++inner) {
          double av = a_row[inner];
          const float* b_row = &b[(static_cast<size_t>(bt) * k + inner) * n];
          for (int c = 0; c < n; ++c) {
            acc[c] += av * b_row[c];
          }
        }
        for (int c = 0; c < n; ++c) {
          out[(static_cast<size_t>(bt) * m + r) * n + c] =
              static_cast<float>(acc[c]);
        }
      }
    }
  };
  std::vector<std::thread> pool;
  for (unsigned t = 1u; t < threads; ++t) {
    pool.emplace_back(worker, t);
  }
  worker(0u);
  for (auto& thread : pool) {
    thread.join();
  }
  return out;
}

// Dense bf16 matmul against an independent host reference, proving EVERY
// output row and column of the staged 32x32 cooperative-matrix kernel
// (MatmulBF16Coopmat) across tile tails, the Qwen2.5-0.5B prefill shapes,
// all four transpose orientations, and the even-element offset/batch
// gates. Operands are small integers: exactly representable in bf16 with
// f32-exact partial sums (|sum| < 2^24), so every accumulation order -
// coopmat 8-wide blocks and the 16x16 tiled fallback alike - lands on
// the same f32 value and the comparison is exact equality after one
// round-to-nearest-even bf16 quantization. An earlier verification of
// this kernel passed while checking row 0 only, but the drain then wrote
// only 4 rows of each 8-row block and left the rest stale, so this case
// pins the full matrix and asserts each expected row carries a nonzero
// element: an unwritten or stale row cannot pass.
TEST_CASE("dense bf16 matmul matches host on every row across coopmat shapes") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const auto& caps = omarchy::device(0).capabilities();
  const bool coopmat_device =
      caps.cooperative_matrix_f32_8 && caps.subgroup_size == 32;
  // The Intel/ANV 8x16x16 bf16 shape (MatmulBF16CoopmatXe16) serves
  // the same calls where the fp32 8x8x8 route is absent; the two
  // routes are mutually exclusive per device, so one flag covers the
  // dispatch pin below.
  const bool xe16_device =
      !coopmat_device && caps.cooperative_matrix_bf16 &&
      caps.subgroup_size == 32u &&
      caps.max_compute_work_group_invocations >= 64u &&
      caps.max_compute_work_group_size[0] >= 64u &&
      omarchy::cooperative_matrix_advertises(
          caps.cooperative_matrix_shapes,
          omarchy::matmul_xe16_bf16_shape()) &&
      !omarchy::env_flag("MLX_OMARCHY_NO_MATMUL_XE16") &&
      !omarchy::env_flag("MLX_OMARCHY_NO_COOPMAT");
  std::cout << "[provenance] cooperative_matrix_f32_8="
            << (caps.cooperative_matrix_f32_8 ? 1 : 0)
            << " subgroup_size=" << caps.subgroup_size
            << " xe16_device=" << (xe16_device ? 1 : 0) << "\n";

  std::mt19937 rng(20260908);
  std::uniform_int_distribution<int> small(-4, 4);
  auto integers = [&](size_t count) {
    std::vector<float> values(count);
    for (auto& v : values) {
      v = static_cast<float>(small(rng));
    }
    return values;
  };
  // Operand a is (batch, m, k) row-major on the host; the transposed
  // device view carries the column-major flag with the same values.
  auto bf16_operand = [&](const std::vector<float>& values,
                          int batch,
                          int rows,
                          int cols,
                          bool transposed) {
    if (!transposed) {
      return astype(
          array(values.begin(), Shape{batch, rows, cols}, float32),
          bfloat16,
          stream);
    }
    std::vector<float> swapped(values.size());
    for (int bt = 0; bt < batch; ++bt) {
      for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
          swapped[(static_cast<size_t>(bt) * cols + c) * rows + r] =
              values[(static_cast<size_t>(bt) * rows + r) * cols + c];
        }
      }
    }
    return transpose(
        astype(
            array(swapped.begin(), Shape{batch, cols, rows}, float32),
            bfloat16,
            stream),
        {0, 2, 1},
        stream);
  };
  // One host reference per VALUE array pair; every orientation of the
  // same shape reuses it, then each device result is compared over the
  // full matrix with per-row diagnostics.
  auto run = [&](const char* label,
                 int batch,
                 int m,
                 int k,
                 int n,
                 const std::vector<float>& a_values,
                 const std::vector<float>& b_values) {
    std::vector<float> expected(
        static_cast<size_t>(batch) * m * n);
    {
      auto sums =
          host_matmul_bf16_reference(a_values, b_values, batch, m, k, n);
      for (size_t i = 0; i < sums.size(); ++i) {
        expected[i] = host_bf16_round(sums[i]);
      }
    }
    size_t dead_rows = 0;
    for (size_t i = 0; i < expected.size(); i += static_cast<size_t>(n)) {
      float row_max = 0.0f;
      for (int c = 0; c < n; ++c) {
        row_max = std::max(row_max, std::fabs(expected[i + c]));
      }
      if (row_max == 0.0f) {
        ++dead_rows;
      }
    }
    CHECK_EQ(dead_rows, size_t{0});
    for (bool a_t : {false, true}) {
      for (bool b_t : {false, true}) {
        std::vector<float> got = readback_f32(
            stream,
            matmul(
                bf16_operand(a_values, batch, m, k, a_t),
                bf16_operand(b_values, batch, k, n, b_t),
                stream));
        REQUIRE_EQ(got.size(), expected.size());
        float max_abs_err = 0.0f;
        size_t bad_rows = 0;
        for (size_t base = 0, i = 0; base < expected.size();
             base += static_cast<size_t>(n)) {
          float row_err = 0.0f;
          for (int c = 0; c < n; ++c, ++i) {
            REQUIRE(std::isfinite(got[i]));
            row_err = std::max(row_err, std::fabs(got[i] - expected[i]));
          }
          if (row_err > 0.0f) {
            ++bad_rows;
            if (bad_rows <= 4u) {
              std::cout << "  [row-mismatch] " << label << " row="
                        << (base / static_cast<size_t>(n))
                        << " max_err=" << row_err << "\n";
            }
          }
          max_abs_err = std::max(max_abs_err, row_err);
        }
        std::cout << "[matmul-bf16] " << label << " " << batch << "x" << m
                  << "x" << k << "x" << n << (a_t ? " aT" : " a")
                  << (b_t ? " bT" : " b")
                  << " max_abs_err=" << max_abs_err << "\n";
        CHECK_EQ(max_abs_err, 0.0f);
        if (a_t || b_t) {
          continue;
        }
        if ((coopmat_device || xe16_device) && m >= 32 && k >= 896 &&
            n >= 896) {
          // The route expectation is load-bearing: a gate regression to
          // the 16x16 tile must fail here, so pin the dispatch the way
          // the q4g32 case does. Pinned on the Qwen shapes only: the
          // small tail shapes above take the tile kernel by design.
          std::fflush(stderr);
          int saved = ::dup(::fileno(stderr));
          FILE* cap = std::fopen("/tmp/matmul_bf16_route_cap.log", "w");
          REQUIRE_MESSAGE(cap != nullptr, "route capture open failed");
          ::dup2(::fileno(cap), ::fileno(stderr));
          setenv("MLX_OMARCHY_TRACE_DISPATCH", "1", 1);
          readback_f32(
              stream,
              matmul(
                  bf16_operand(a_values, batch, m, k, false),
                  bf16_operand(b_values, batch, k, n, false),
                  stream));
          omarchy::get_command_encoder(stream).synchronize();
          std::fflush(stderr);
          ::dup2(saved, ::fileno(stderr));
          ::close(saved);
          std::fclose(cap);
          unsetenv("MLX_OMARCHY_TRACE_DISPATCH");
          std::ifstream route_in("/tmp/matmul_bf16_route_cap.log");
          std::string route_trace(
              (std::istreambuf_iterator<char>(route_in)),
              std::istreambuf_iterator<char>());
          // The direct route shadows MatmulBF16Coopmat wherever a row
          // (or the bf16_8 shape) engages; those kernels are the same
          // 8x8x8 coopmat class, so accept the family. The Xe16 kernel
          // is the same cooperative-matrix class on ANV's 8x16x16
          // shape, and MatmulDirectBF16C16Nn on the 16x16x16 shape
          // (NVIDIA, RADV, the G17C default). A regression to the tile or
          // scalar-FMA kernels matches none of them.
          const std::vector<omarchy::ComputeKernel> dense_coopmat{
              omarchy::ComputeKernel::MatmulBF16Coopmat,
              omarchy::ComputeKernel::MatmulBF16CoopmatXe16,
              omarchy::ComputeKernel::MatmulDirectBF16Nn,
              omarchy::ComputeKernel::MatmulDirectBF16Nt,
              omarchy::ComputeKernel::MatmulDirectBF16Tn,
              omarchy::ComputeKernel::MatmulDirectBF16Tt,
              omarchy::ComputeKernel::MatmulDirectBF16NtK4S8,
              omarchy::ComputeKernel::MatmulDirectBF16TnWS8,
              omarchy::ComputeKernel::MatmulDirectBF16C16Nn};
          bool dispatched_dense_coopmat = false;
          for (auto kernel : dense_coopmat) {
            if (route_trace.find("[rtmod] DISPATCH kernel=" +
                    std::to_string(static_cast<uint32_t>(kernel)) + " ") !=
                std::string::npos) {
              dispatched_dense_coopmat = true;
              break;
            }
          }
          std::string seen;
          for (size_t pos = route_trace.find("kernel=");
              pos != std::string::npos;
              pos = route_trace.find("kernel=", pos + 1)) {
            size_t begin = pos + 7;
            size_t end =
                route_trace.find_first_not_of("0123456789", begin);
            seen += route_trace.substr(begin, end - begin) + " ";
          }
          CHECK_MESSAGE(dispatched_dense_coopmat,
              label, " did not dispatch a bf16 coopmat kernel; seen ids: ",
              seen);
        }
      }
    }
  };

  // Tile tails: m tails, n tails across two tile columns, single and
  // multi k steps, and the batch unravel. m8 keeps every row of the one
  // 8-row block honest - rows 4..7 were exactly the old drain's
  // casualties. K is a multiple of 8 and n stays even (bf16 word
  // packing), matching the gate.
  struct TailCase {
    const char* label;
    int batch, m, k, n;
  };
  const TailCase tails[] = {
      {"tail-m8", 1, 8, 8, 8},
      {"tail-m9", 1, 9, 8, 8},
      {"tail-m33-n40", 1, 33, 8, 40},
      {"tile32", 1, 32, 32, 32},
      {"tail-m17-k24-n34", 1, 17, 24, 34},
      {"batch2", 2, 40, 8, 40},
      // m >= 32 with a k % 16 == 8 tail and k < 16: on coopmat devices
      // these route to MatmulBF16Coopmat and so exercise its 16-wide
      // staging's final 8-wide step and its k / 16 == 0 degenerate loop.
      {"tail-m32-k24-n34", 1, 32, 24, 34},
      {"tail-m33-k40-n18", 1, 33, 40, 18},
      {"tail-m48-k8-n16", 1, 48, 8, 16},
  };
  for (const auto& t : tails) {
    run(
        t.label,
        t.batch,
        t.m,
        t.k,
        t.n,
        integers(static_cast<size_t>(t.batch) * t.m * t.k),
        integers(static_cast<size_t>(t.batch) * t.k * t.n));
  }

  // Gate refusals must take the 16x16 tiled kernel on every device.
  run("single-row", 1, 1, 8, 8, integers(8), integers(64));
  run("k12", 1, 17, 12, 34, integers(17 * 12), integers(12 * 34));
  run("odd-n", 1, 17, 8, 17, integers(17 * 8), integers(8 * 17));

  // Qwen2.5-0.5B prefill shapes: token counts M in {30, 262, 1053} against
  // hidden/intermediate K and N in {896, 4864}, every combination, all
  // four orientations. On the coopmat device these run MatmulBF16Coopmat;
  // the tiled fallback needs minutes per jumbo run on llvmpipe, so
  // software devices prove the shape plumbing on the smallest combination
  // only and the full sweep is a hardware leg.
  for (int m : {30, 262, 1053}) {
    for (int k : {896, 4864}) {
      for (int n : {896, 4864}) {
        if (!coopmat_device && (m != 30 || k != 896 || n != 896)) {
          continue;
        }
        run(
            "model",
            1,
            m,
            k,
            n,
            integers(static_cast<size_t>(m) * k),
            integers(static_cast<size_t>(k) * n));
      }
    }
  }

  // Nonzero element offsets through slices of a larger bf16 parent. An
  // even slice offset with even row gaps keeps the coopmat gate; one
  // column over makes the element offset odd and must take the tiled
  // kernel on every device.
  {
    const int m = 32, k = 40, n = 24;
    const int pad_rows = 8, pad_cols = 12;
    auto parent_a_values = integers(static_cast<size_t>(m + pad_rows) * (k + pad_cols));
    auto parent_b_values = integers(static_cast<size_t>(k + pad_rows) * (n + pad_cols));
    for (int column0 : {4, 5}) {
      std::vector<float> a_values(static_cast<size_t>(m) * k);
      std::vector<float> b_values(static_cast<size_t>(k) * n);
      for (int r = 0; r < m; ++r) {
        for (int c = 0; c < k; ++c) {
          a_values[static_cast<size_t>(r) * k + c] = parent_a_values
              [static_cast<size_t>(r + pad_rows) * (k + pad_cols) + c + column0];
        }
      }
      for (int r = 0; r < k; ++r) {
        for (int c = 0; c < n; ++c) {
          b_values[static_cast<size_t>(r) * n + c] = parent_b_values
              [static_cast<size_t>(r + pad_rows) * (n + pad_cols) + c + column0];
        }
      }
      std::vector<float> expected(static_cast<size_t>(m) * n);
      {
        auto sums = host_matmul_bf16_reference(a_values, b_values, 1, m, k, n);
        for (size_t i = 0; i < sums.size(); ++i) {
          expected[i] = host_bf16_round(sums[i]);
        }
      }
      array parent_a = astype(
          array(parent_a_values.begin(),
                Shape{m + pad_rows, k + pad_cols},
                float32),
          bfloat16,
          stream);
      array parent_b = astype(
          array(parent_b_values.begin(),
                Shape{k + pad_rows, n + pad_cols},
                float32),
          bfloat16,
          stream);
      array a = slice(
          parent_a, {pad_rows, column0}, {pad_rows + m, column0 + k}, stream);
      array b = slice(
          parent_b, {pad_rows, column0}, {pad_rows + k, column0 + n}, stream);
      std::vector<float> got = readback_f32(stream, matmul(a, b, stream));
      REQUIRE_EQ(got.size(), expected.size());
      float max_abs_err = 0.0f;
      for (size_t i = 0; i < expected.size(); ++i) {
        REQUIRE(std::isfinite(got[i]));
        max_abs_err = std::max(max_abs_err, std::fabs(got[i] - expected[i]));
      }
      std::cout << "[matmul-bf16] slice col" << column0 << " " << m << "x" << k
                << "x" << n
                << " max_abs_err=" << max_abs_err << "\n";
      CHECK_EQ(max_abs_err, 0.0f);
    }
  }

  // Fractional bf16 operands (pre-quantized to the bf16 grid so host and
  // device widen identical values): accumulation order now rounds in f32,
  // so the check moves from exact equality to the documented anchor bound
  // |got - exact| <= P*(k_steps*4.5*2^-23) + ulp_bf16 amplification, with
  // P the largest partial-sum magnitude. The recorded err against the
  // exact double reference is the evidence; the bound is never tuned to
  // pass.
  {
    const int m = 33, k = 24, n = 40;
    std::uniform_real_distribution<float> frac(-2.0f, 2.0f);
    auto grid = [&](size_t count) {
      std::vector<float> values(count);
      for (auto& v : values) {
        v = host_bf16_round(frac(rng));
      }
      return values;
    };
    auto a_values = grid(static_cast<size_t>(m) * k);
    auto b_values = grid(static_cast<size_t>(k) * n);
    auto sums = host_matmul_bf16_reference(a_values, b_values, 1, m, k, n);
    std::vector<float> expected(sums.size());
    float partial_max = 0.0f;
    for (size_t i = 0; i < sums.size(); ++i) {
      partial_max = std::max(partial_max, std::fabs(sums[i]));
      expected[i] = host_bf16_round(sums[i]);
    }
    const float bound = partial_max *
            (static_cast<float>(k / 8) * 4.5f * 0x1p-23f + 2.0f / 256.0f) +
        2.0f / 256.0f;
    std::vector<float> got = readback_f32(
        stream,
        matmul(
            bf16_operand(a_values, 1, m, k, false),
            bf16_operand(b_values, 1, k, n, false),
            stream));
    REQUIRE_EQ(got.size(), expected.size());
    float max_abs_err = 0.0f;
    for (size_t i = 0; i < expected.size(); ++i) {
      REQUIRE(std::isfinite(got[i]));
      max_abs_err = std::max(max_abs_err, std::fabs(got[i] - expected[i]));
    }
    std::cout << "[matmul-bf16] fractional 33x24x40 bound=" << bound
              << " max_abs_err=" << max_abs_err << " partial_max="
              << partial_max << "\n";
    CHECK(max_abs_err <= bound);
  }
}

// The dense BF16 decode GEMV (packed 4-wide bf16 loads, 128-wide k stripes
// per subgroup, five shuffle-down reduction levels) changed the f32
// accumulation order of every single-row projection, so the generated-token
// digests moved to new per-driver pins (recorded in
// receipts/2026-09-10-bf16-decode-gemv-land). This case pins the accuracy
// the digests no longer carry: the device result must stay inside the
// documented f32 accumulation bound against the float64 host reference on
// every Qwen2.5-0.5B decode projection shape that selects the kernel
// (m=1, k % 128 == 0, n % 4 == 0, transposed weight), on the deep-
// cancellation regime the projections are known to hit, and on the
// fallback shapes that must keep the general tile kernel. The bound is the
// existing fractional-case anchor recomputed for the wider step count
// (k/8 tile steps vs k/32 lane steps + 5 tree levels, so the tile count
// stays the conservative envelope on every device); it is never tuned to
// pass. No digest appears here on purpose.
TEST_CASE("single-row bf16 decode matmul stays inside the f64 bound") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const auto& caps = omarchy::device(0).capabilities();
  const bool subgroup_kernel =
      caps.subgroup_size == 32u &&
      (caps.subgroup_operations & VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT) != 0;
  std::cout << "[provenance] subgroup_size=" << caps.subgroup_size
            << " decode_gemv_path="
            << (subgroup_kernel ? "subgroup-shuffle" : "tile-fallback")
            << "\n";

  std::mt19937 rng(20260910);
  std::uniform_real_distribution<float> frac(-2.0f, 2.0f);
  // Operands pre-quantized to the bf16 grid so host and device widen
  // identical values; the float64 reference then sums exact products.
  auto grid = [&](size_t count) {
    std::vector<float> values(count);
    for (auto& v : values) {
      v = host_bf16_round(frac(rng));
    }
    return values;
  };
  // One check per shape. Weights live in the real [n, k] transposed-operand
  // layout (no host-side swap copy, lm_head included); the f64 reference
  // reads the same flat buffer in [k, n] order. Records the measured error
  // so the receipt can quote it as evidence.
  auto check = [&](const char* label,
                   int k,
                   int n,
                   const std::vector<float>& a_values,
                   const std::vector<float>& w_nt) {
    std::vector<float> sums(n, 0.0f);
    float partial_max = 0.0f;
    for (int c = 0; c < n; ++c) {
      double acc = 0.0;
      for (int r = 0; r < k; ++r) {
        acc += static_cast<double>(a_values[r]) *
            w_nt[(static_cast<size_t>(c) * k) + r];
      }
      sums[c] = static_cast<float>(acc);
      partial_max = std::max(partial_max, std::fabs(sums[c]));
    }
    // fma rounding envelope (4.5 * 2^-23 per step) over the larger of the
    // two shipped step counts (k/8 tile steps vs k/32 lane steps + 5 tree
    // levels), plus one bf16 ulp pair for the kernel's final
    // round-to-nearest-even store and one outside for readback.
    const float steps = static_cast<float>(k / 8 + 5);
    const float bound = partial_max *
            (steps * 4.5f * 0x1p-23f + 2.0f / 256.0f) +
        2.0f / 256.0f;
    array a = astype(
        array(a_values.begin(), Shape{1, k}, float32), bfloat16, stream);
    array b = transpose(
        astype(
            array(w_nt.begin(), Shape{n, k}, float32),
            bfloat16,
            stream),
        {1, 0},
        stream);
    std::vector<float> got = readback_f32(stream, matmul(a, b, stream));
    REQUIRE_EQ(got.size(), sums.size());
    float max_abs_err = 0.0f;
    for (size_t i = 0; i < sums.size(); ++i) {
      REQUIRE(std::isfinite(got[i]));
      max_abs_err = std::max(max_abs_err, std::fabs(got[i] - sums[i]));
    }
    std::cout << "[matmul-bf16-decode] " << label << " 1x" << k << "x" << n
              << " bT bound=" << bound
              << " max_abs_err_vs_f64=" << max_abs_err
              << " partial_max=" << partial_max << "\n";
    CHECK(max_abs_err <= bound);
  };

  // Every real decode projection selects the new kernel on a subgroup-32
  // device (k and n all satisfy the gate) and the tile kernel on
  // llvmpipe; the bound must hold under either order.
  const struct {
    const char* label;
    int k, n;
  } projections[] = {
      {"q_proj", 896, 896},
      {"k_proj", 896, 128},
      {"v_proj", 896, 128},
      {"o_proj", 896, 896},
      {"gate_proj", 896, 4864},
      {"down_proj", 4864, 896},
      {"lm_head", 896, 151936},
  };
  for (const auto& p : projections) {
    check(
        p.label,
        p.k,
        p.n,
        grid(p.k),
        grid(static_cast<size_t>(p.k) * p.n));
  }

  // Deep cancellation: weight columns alternate sign so partial sums grow
  // to k * c^2 while the exact result stays near zero - the regime where
  // macOS Metal rounds real projection elements to zero and this backend
  // stays RNE(f64)-exact (receipts/2026-09-10-bf16-decode-gemv-requal).
  {
    const int k = 896, n = 128;
    std::vector<float> a_values = grid(k);
    std::vector<float> w_nt(static_cast<size_t>(k) * n);
    for (int c = 0; c < n; ++c) {
      for (int r = 0; r < k; ++r) {
        w_nt[(static_cast<size_t>(c) * k) + r] =
            (r % 2 == 0 ? 1.0f : -1.0f) * a_values[r];
      }
    }
    check("cancel896x128", k, n, a_values, w_nt);
  }

  // Gate refusals must keep the general tile kernel everywhere: k not a
  // multiple of 128, n not a multiple of 4. Fractional operands keep the
  // f64 anchor honest on the fallback path too.
  check("fallback-k832", 832, 896, grid(832), grid(832 * 896));
  check("fallback-n897", 896, 897, grid(896), grid(896 * 897));
}

TEST_CASE("block masked mm zeroes and scales blocks") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  std::mt19937 gen(11);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
  std::uniform_int_distribution<int> bit(0, 1);
  constexpr int bs = 32;

  auto build_masks = [&](int batch, int tm, int tk, int tn) {
    std::vector<uint8_t> lhs(static_cast<size_t>(batch) * tm * tk);
    std::vector<uint8_t> rhs(static_cast<size_t>(batch) * tk * tn);
    for (auto& value : lhs) {
      value = static_cast<uint8_t>(bit(gen));
    }
    for (auto& value : rhs) {
      value = static_cast<uint8_t>(bit(gen));
    }
    return std::make_pair(lhs, rhs);
  };

  // Operand masks, batched: 4 inputs, bool grids with both keep and
  // drop blocks present.
  {
    int batch = 2, m = 48, k = 64, n = 48;
    int tm = 2, tk = 2, tn = 2;
    auto [lhs_v, rhs_v] = build_masks(batch, tm, tk, tn);
    std::vector<float> a_values(static_cast<size_t>(batch) * m * k);
    std::vector<float> b_values(static_cast<size_t>(batch) * k * n);
    for (auto& value : a_values) {
      value = dist(gen);
    }
    for (auto& value : b_values) {
      value = dist(gen);
    }
    array a(a_values.begin(), Shape{batch, m, k}, float32);
    array b(b_values.begin(), Shape{batch, k, n}, float32);
    array mask_lhs(lhs_v.begin(), Shape{batch, tm, tk}, bool_);
    array mask_rhs(rhs_v.begin(), Shape{batch, tk, tn}, bool_);
    array out =
        block_masked_mm(a, b, bs, std::nullopt, mask_lhs, mask_rhs, stream);
    REQUIRE(evaluation_error(out).empty());
    std::vector<float> expected = block_masked_reference(
        a_values, b_values, lhs_v, rhs_v, nullptr, batch, m, k, n, bs);
    expect_close(readback_f32(stream, out), expected, 1e-5);
  }

  // Bool masks with transposed block axes and a broadcast batch must be
  // normalized in logical order before their flat bool-to-float cast.
  {
    int batch = 4, m = 64, k = 96, n = 64;
    int tm = 2, tk = 3, tn = 2;
    std::vector<float> a_values(static_cast<size_t>(batch) * m * k);
    std::vector<float> b_values(static_cast<size_t>(batch) * k * n);
    for (auto& value : a_values) {
      value = dist(gen);
    }
    for (auto& value : b_values) {
      value = dist(gen);
    }

    std::vector<uint8_t> lhs_base{1, 0, 0, 1, 1, 0};
    std::vector<uint8_t> rhs_base{1, 0, 1, 0, 1, 1};
    std::vector<uint8_t> out_base{1, 0, 1, 1};
    std::vector<uint8_t> lhs_one{1, 0, 1, 0, 1, 0};
    std::vector<uint8_t> rhs_one{1, 0, 0, 1, 1, 1};
    std::vector<uint8_t> out_one{1, 1, 0, 1};
    std::vector<uint8_t> lhs_v;
    std::vector<uint8_t> rhs_v;
    std::vector<float> out_v;
    for (int i = 0; i < batch; ++i) {
      lhs_v.insert(lhs_v.end(), lhs_one.begin(), lhs_one.end());
      rhs_v.insert(rhs_v.end(), rhs_one.begin(), rhs_one.end());
      out_v.insert(out_v.end(), out_one.begin(), out_one.end());
    }

    array a(a_values.begin(), Shape{batch, m, k}, float32);
    array b(b_values.begin(), Shape{batch, k, n}, float32);
    array lhs = broadcast_to(
        swapaxes(
            array(lhs_base.begin(), Shape{1, tk, tm}, bool_), -1, -2, stream),
        Shape{batch, tm, tk},
        stream);
    array rhs = broadcast_to(
        swapaxes(
            array(rhs_base.begin(), Shape{1, tn, tk}, bool_), -1, -2, stream),
        Shape{batch, tk, tn},
        stream);
    array out_mask = broadcast_to(
        swapaxes(
            array(out_base.begin(), Shape{1, tn, tm}, bool_), -1, -2, stream),
        Shape{batch, tm, tn},
        stream);
    array out = block_masked_mm(a, b, bs, out_mask, lhs, rhs, stream);
    REQUIRE(evaluation_error(out).empty());
    std::vector<float> expected = block_masked_reference(
        a_values, b_values, lhs_v, rhs_v, &out_v, batch, m, k, n, bs);
    expect_close(readback_f32(stream, out), expected, 1e-5);
  }

  // Float32 out mask only, unbatched: block factors 0.0, 0.5, 1.0, and
  // 2.0 exercise zeroing, attenuation, identity, and gain.
  {
    int m = 48, k = 64, n = 48;
    int tm = 2, tn = 2;
    std::vector<float> a_values(static_cast<size_t>(m) * k);
    std::vector<float> b_values(static_cast<size_t>(k) * n);
    for (auto& value : a_values) {
      value = dist(gen);
    }
    for (auto& value : b_values) {
      value = dist(gen);
    }
    std::vector<uint8_t> lhs_keep(static_cast<size_t>(tm) * 2, 1);
    std::vector<uint8_t> rhs_keep(static_cast<size_t>(2) * tn, 1);
    std::vector<float> out_mask_values{0.0f, 0.5f, 1.0f, 2.0f};
    array a(a_values.begin(), Shape{m, k}, float32);
    array b(b_values.begin(), Shape{k, n}, float32);
    array mask_out(out_mask_values.begin(), Shape{tm, tn}, float32);
    array out = block_masked_mm(
        a, b, bs, mask_out, std::nullopt, std::nullopt, stream);
    REQUIRE(evaluation_error(out).empty());
    std::vector<float> expected = block_masked_reference(
        a_values,
        b_values,
        lhs_keep,
        rhs_keep,
        &out_mask_values,
        1,
        m,
        k,
        n,
        bs);
    expect_close(readback_f32(stream, out), expected, 1e-5);
  }

  // All five inputs: batched operand masks plus a bool out mask.
  {
    int batch = 2, m = 48, k = 64, n = 48;
    int tm = 2, tk = 2, tn = 2;
    auto [lhs_v, rhs_v] = build_masks(batch, tm, tk, tn);
    std::vector<uint8_t> out_v(static_cast<size_t>(batch) * tm * tn);
    for (auto& value : out_v) {
      value = static_cast<uint8_t>(bit(gen));
    }
    std::vector<float> a_values(static_cast<size_t>(batch) * m * k);
    std::vector<float> b_values(static_cast<size_t>(batch) * k * n);
    for (auto& value : a_values) {
      value = dist(gen);
    }
    for (auto& value : b_values) {
      value = dist(gen);
    }
    array a(a_values.begin(), Shape{batch, m, k}, float32);
    array b(b_values.begin(), Shape{batch, k, n}, float32);
    array mask_out(out_v.begin(), Shape{batch, tm, tn}, bool_);
    array mask_lhs(lhs_v.begin(), Shape{batch, tm, tk}, bool_);
    array mask_rhs(rhs_v.begin(), Shape{batch, tk, tn}, bool_);
    array out =
        block_masked_mm(a, b, bs, mask_out, mask_lhs, mask_rhs, stream);
    REQUIRE(evaluation_error(out).empty());
    // Bool out mask: false zeroes the block, true multiplies by 1.0.
    std::vector<float> out_scale(out_v.begin(), out_v.end());
    std::vector<float> expected = block_masked_reference(
        a_values, b_values, lhs_v, rhs_v, &out_scale, batch, m, k, n, bs);
    expect_close(readback_f32(stream, out), expected, 1e-5);
  }

  // Edge tiles: 33/65/17 leaves partial 32-wide blocks on every axis.
  {
    int m = 33, k = 65, n = 17;
    int tm = 2, tk = 3, tn = 1;
    auto [lhs_v, rhs_v] = build_masks(1, tm, tk, tn);
    std::vector<float> a_values(static_cast<size_t>(m) * k);
    std::vector<float> b_values(static_cast<size_t>(k) * n);
    for (auto& value : a_values) {
      value = dist(gen);
    }
    for (auto& value : b_values) {
      value = dist(gen);
    }
    array a(a_values.begin(), Shape{m, k}, float32);
    array b(b_values.begin(), Shape{k, n}, float32);
    array mask_lhs(lhs_v.begin(), Shape{tm, tk}, bool_);
    array mask_rhs(rhs_v.begin(), Shape{tk, tn}, bool_);
    array out =
        block_masked_mm(a, b, bs, std::nullopt, mask_lhs, mask_rhs, stream);
    REQUIRE(evaluation_error(out).empty());
    std::vector<float> expected = block_masked_reference(
        a_values, b_values, lhs_v, rhs_v, nullptr, 1, m, k, n, bs);
    expect_close(readback_f32(stream, out), expected, 1e-5);
  }

  // Named error: upstream restricts BlockMaskedMM to float32.
  {
    std::vector<double> wide(16, 0.5);
    array a(wide.begin(), Shape{4, 4}, float64);
    array b(wide.begin(), Shape{4, 4}, float64);
    std::string error;
    try {
      array out = block_masked_mm(
          a, b, bs, std::nullopt, std::nullopt, std::nullopt, stream);
      error = evaluation_error(out);
    } catch (const std::exception& caught) {
      error = caught.what();
    }
    bool f64_pinned = error.find("float64") != std::string::npos ||
        error.find("BlockMaskedMM") != std::string::npos;
    CHECK(f64_pinned);
  }
}

TEST_CASE("gather mm gathers operand matrices") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  std::mt19937 gen(23);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
  std::uniform_int_distribution<uint32_t> index_a(0, 2);
  std::uniform_int_distribution<uint32_t> index_b(0, 3);

  // Batched both sides: lhs (2,3) and rhs (2,3) index a (3,M,K) and
  // b (4,K,N); the reference walks the flat index shape row-major.
  {
    int batch_a = 3, batch_b = 4, m = 6, k = 5, n = 7;
    std::vector<float> a_values(static_cast<size_t>(batch_a) * m * k);
    std::vector<float> b_values(static_cast<size_t>(batch_b) * k * n);
    for (auto& value : a_values) {
      value = dist(gen);
    }
    for (auto& value : b_values) {
      value = dist(gen);
    }
    std::vector<uint32_t> lhs_v(6);
    std::vector<uint32_t> rhs_v(6);
    for (auto& value : lhs_v) {
      value = index_a(gen);
    }
    for (auto& value : rhs_v) {
      value = index_b(gen);
    }
    array a(a_values.begin(), Shape{batch_a, m, k}, float32);
    array b(b_values.begin(), Shape{batch_b, k, n}, float32);
    array lhs(lhs_v.begin(), Shape{2, 3}, uint32);
    array rhs(rhs_v.begin(), Shape{2, 3}, uint32);
    array out = gather_mm(a, b, lhs, rhs, /*sorted_indices=*/false, stream);
    REQUIRE(evaluation_error(out).empty());
    std::vector<float> a_view = a_values;
    std::vector<float> b_view = b_values;
    std::vector<float> expected;
    expected.reserve(6 * static_cast<size_t>(m) * n);
    // Expand the gathered stacks so host_matmul walks batch positions.
    std::vector<float> ga(6 * static_cast<size_t>(m) * k);
    std::vector<float> gb(6 * static_cast<size_t>(k) * n);
    for (size_t i = 0; i < 6; ++i) {
      for (int r = 0; r < m; ++r) {
        for (int inner = 0; inner < k; ++inner) {
          ga[i * m * k + static_cast<size_t>(r) * k + inner] =
              a_view[(static_cast<size_t>(lhs_v[i]) * m + r) * k + inner];
        }
      }
      for (int inner = 0; inner < k; ++inner) {
        for (int c = 0; c < n; ++c) {
          gb[i * k * n + static_cast<size_t>(inner) * n + c] =
              b_view[(static_cast<size_t>(rhs_v[i]) * k + inner) * n + c];
        }
      }
    }
    expected = host_matmul(ga, gb, 6, m, k, n);
    expect_close(readback_f32(stream, out), expected, 1e-5);
  }

  // 2D left operand with omitted lhs indices: they default to zero, so
  // every output draws from the single a matrix while rhs gathers b.
  {
    int batch_b = 4, m = 6, k = 5, n = 7;
    std::vector<float> a_values(static_cast<size_t>(m) * k);
    std::vector<float> b_values(static_cast<size_t>(batch_b) * k * n);
    for (auto& value : a_values) {
      value = dist(gen);
    }
    for (auto& value : b_values) {
      value = dist(gen);
    }
    std::vector<uint32_t> rhs_v{1u, 3u, 0u};
    array a(a_values.begin(), Shape{m, k}, float32);
    array b(b_values.begin(), Shape{batch_b, k, n}, float32);
    array rhs(rhs_v.begin(), Shape{3}, uint32);
    // Default lhs indices compose arange(total, uint32) at the op layer.
    array out = gather_mm(a, b, std::nullopt, rhs, false, stream);
    REQUIRE(evaluation_error(out).empty());
    std::vector<float> ga(3 * static_cast<size_t>(m) * k);
    std::vector<float> gb(3 * static_cast<size_t>(k) * n);
    for (size_t i = 0; i < 3; ++i) {
      std::copy(a_values.begin(), a_values.end(), ga.begin() + i * m * k);
      for (int inner = 0; inner < k; ++inner) {
        for (int c = 0; c < n; ++c) {
          gb[i * k * n + static_cast<size_t>(inner) * n + c] =
              b_values[(static_cast<size_t>(rhs_v[i]) * k + inner) * n + c];
        }
      }
    }
    std::vector<float> expected = host_matmul(ga, gb, 3, m, k, n);
    expect_close(readback_f32(stream, out), expected, 1e-5);
  }

  // Edge tiles: 5/3/7 sits off every 16-wide matmul tile boundary.
  {
    int batch_a = 2, batch_b = 2, m = 5, k = 3, n = 7;
    std::vector<float> a_values(static_cast<size_t>(batch_a) * m * k);
    std::vector<float> b_values(static_cast<size_t>(batch_b) * k * n);
    for (auto& value : a_values) {
      value = dist(gen);
    }
    for (auto& value : b_values) {
      value = dist(gen);
    }
    std::vector<uint32_t> lhs_v{1u, 0u, 1u, 1u};
    std::vector<uint32_t> rhs_v{0u, 1u, 1u, 0u};
    array a(a_values.begin(), Shape{batch_a, m, k}, float32);
    array b(b_values.begin(), Shape{batch_b, k, n}, float32);
    array lhs(lhs_v.begin(), Shape{4}, uint32);
    array rhs(rhs_v.begin(), Shape{4}, uint32);
    array out = gather_mm(a, b, lhs, rhs, false, stream);
    REQUIRE(evaluation_error(out).empty());
    std::vector<float> ga(4 * static_cast<size_t>(m) * k);
    std::vector<float> gb(4 * static_cast<size_t>(k) * n);
    for (size_t i = 0; i < 4; ++i) {
      for (int r = 0; r < m; ++r) {
        for (int inner = 0; inner < k; ++inner) {
          ga[i * m * k + static_cast<size_t>(r) * k + inner] =
              a_values[(static_cast<size_t>(lhs_v[i]) * m + r) * k + inner];
        }
      }
      for (int inner = 0; inner < k; ++inner) {
        for (int c = 0; c < n; ++c) {
          gb[i * k * n + static_cast<size_t>(inner) * n + c] =
              b_values[(static_cast<size_t>(rhs_v[i]) * k + inner) * n + c];
        }
      }
    }
    std::vector<float> expected = host_matmul(ga, gb, 4, m, k, n);
    expect_close(readback_f32(stream, out), expected, 1e-5);
  }

  // A transposed right operand (a transpose view, not a dense stack)
  // takes the materialization path and still gathers correctly.
  {
    int batch_b = 3, m = 6, k = 5, n = 7;
    std::vector<float> a_values(static_cast<size_t>(m) * k);
    std::vector<float> w_values(static_cast<size_t>(batch_b) * n * k);
    for (auto& value : a_values) {
      value = dist(gen);
    }
    for (auto& value : w_values) {
      value = dist(gen);
    }
    array a(a_values.begin(), Shape{m, k}, float32);
    // w has shape (batch_b, n, k); its transpose is (batch_b, k, n).
    array w(w_values.begin(), Shape{batch_b, n, k}, float32);
    array b = transpose(w, {0, 2, 1}, stream);
    std::vector<uint32_t> rhs_v{2u, 0u};
    array rhs(rhs_v.begin(), Shape{2}, uint32);
    array out = gather_mm(a, b, std::nullopt, rhs, false, stream);
    REQUIRE(evaluation_error(out).empty());
    std::vector<float> gb(2 * static_cast<size_t>(k) * n);
    for (size_t i = 0; i < 2; ++i) {
      // b[i] = transpose(w[rhs[i]]): element (inner, c) is
      // w[rhs[i]][c][inner].
      for (int inner = 0; inner < k; ++inner) {
        for (int c = 0; c < n; ++c) {
          gb[i * k * n + static_cast<size_t>(inner) * n + c] =
              w_values[(static_cast<size_t>(rhs_v[i]) * n + c) * k + inner];
        }
      }
    }
    std::vector<float> ga(2 * static_cast<size_t>(m) * k);
    for (size_t i = 0; i < 2; ++i) {
      std::copy(a_values.begin(), a_values.end(), ga.begin() + i * m * k);
    }
    std::vector<float> expected = host_matmul(ga, gb, 2, m, k, n);
    expect_close(readback_f32(stream, out), expected, 1e-5);
  }

  // f16 activations against the same double reference over f16 inputs.
  if (float16_available()) {
    int batch_a = 2, batch_b = 2, m = 6, k = 5, n = 7;
    std::vector<float> a_values(static_cast<size_t>(batch_a) * m * k);
    std::vector<float> b_values(static_cast<size_t>(batch_b) * k * n);
    for (auto& value : a_values) {
      value = dist(gen);
    }
    for (auto& value : b_values) {
      value = dist(gen);
    }
    std::vector<float> a_f16 = round_trip(stream, a_values, float16);
    std::vector<float> b_f16 = round_trip(stream, b_values, float16);
    array a(a_f16.begin(), Shape{batch_a, m, k}, float16);
    array b(b_f16.begin(), Shape{batch_b, k, n}, float16);
    std::vector<uint32_t> lhs_v{0u, 1u};
    std::vector<uint32_t> rhs_v{1u, 0u};
    array lhs(lhs_v.begin(), Shape{2}, uint32);
    array rhs(rhs_v.begin(), Shape{2}, uint32);
    array out = gather_mm(a, b, lhs, rhs, false, stream);
    REQUIRE(evaluation_error(out).empty());
    std::vector<float> ga(2 * static_cast<size_t>(m) * k);
    std::vector<float> gb(2 * static_cast<size_t>(k) * n);
    for (size_t i = 0; i < 2; ++i) {
      for (int r = 0; r < m; ++r) {
        for (int inner = 0; inner < k; ++inner) {
          ga[i * m * k + static_cast<size_t>(r) * k + inner] =
              a_f16[(static_cast<size_t>(lhs_v[i]) * m + r) * k + inner];
        }
      }
      for (int inner = 0; inner < k; ++inner) {
        for (int c = 0; c < n; ++c) {
          gb[i * k * n + static_cast<size_t>(inner) * n + c] =
              b_f16[(static_cast<size_t>(rhs_v[i]) * k + inner) * n + c];
        }
      }
    }
    std::vector<float> expected = host_matmul(ga, gb, 2, m, k, n);
    expect_close(readback_f32(stream, out), expected, 2e-2);
  }
}

TEST_CASE("segmented mm writes per-segment contractions") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  std::mt19937 gen(37);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

  // Segments over K=33: full span, two sub-spans, an empty segment, and
  // an inverted segment; empties must write zeros.
  {
    int m = 6, k = 33, n = 5;
    std::vector<float> a_values(static_cast<size_t>(m) * k);
    std::vector<float> b_values(static_cast<size_t>(k) * n);
    for (auto& value : a_values) {
      value = dist(gen);
    }
    for (auto& value : b_values) {
      value = dist(gen);
    }
    std::vector<uint32_t> segments_v{
        0u, 33u, // full
        0u, 16u, // low sub-span
        16u, 33u, // high sub-span (off-tile boundary)
        7u, 7u, // empty
        20u, 5u, // inverted
    };
    array a(a_values.begin(), Shape{m, k}, float32);
    array b(b_values.begin(), Shape{k, n}, float32);
    array segments(segments_v.begin(), Shape{5, 2}, uint32);
    array out = segmented_mm(a, b, segments, stream);
    REQUIRE(evaluation_error(out).empty());
    REQUIRE_EQ(out.shape(), Shape{5, m, n});
    std::vector<float> expected(static_cast<size_t>(5) * m * n, 0.0f);
    for (int s = 0; s < 5; ++s) {
      uint32_t k_start = segments_v[2 * s];
      uint32_t k_end = segments_v[2 * s + 1];
      if (k_end <= k_start) {
        continue; // zeros stay
      }
      for (int r = 0; r < m; ++r) {
        for (int c = 0; c < n; ++c) {
          double acc = 0.0;
          for (uint32_t inner = k_start; inner < k_end; ++inner) {
            acc += host_at(a_values, static_cast<size_t>(r) * k + inner) *
                host_at(b_values, static_cast<size_t>(inner) * n + c);
          }
          expected[(static_cast<size_t>(s) * m + r) * n + c] =
              static_cast<float>(acc);
        }
      }
    }
    expect_close(readback_f32(stream, out), expected, 1e-5);
  }

  // Transposed operand views take the materialization path; segments
  // stay non-aligned to the 16-wide tile.
  {
    int m = 6, k = 33, n = 5;
    std::vector<float> a_values(static_cast<size_t>(k) * m);
    std::vector<float> b_values(static_cast<size_t>(n) * k);
    for (auto& value : a_values) {
      value = dist(gen);
    }
    for (auto& value : b_values) {
      value = dist(gen);
    }
    // at has shape (k, m); its transpose is (m, k). bt has shape (n, k);
    // its transpose is (k, n).
    array at(a_values.begin(), Shape{k, m}, float32);
    array bt(b_values.begin(), Shape{n, k}, float32);
    array a = transpose(at, {1, 0}, stream);
    array b = transpose(bt, {1, 0}, stream);
    std::vector<uint32_t> segments_v{
        0u, 1u,
        5u, 32u,
        31u, 33u,
    };
    array segments(segments_v.begin(), Shape{3, 2}, uint32);
    array out = segmented_mm(a, b, segments, stream);
    REQUIRE(evaluation_error(out).empty());
    REQUIRE_EQ(out.shape(), Shape{3, m, n});
    std::vector<float> expected(static_cast<size_t>(3) * m * n, 0.0f);
    for (int s = 0; s < 3; ++s) {
      uint32_t k_start = segments_v[2 * s];
      uint32_t k_end = segments_v[2 * s + 1];
      for (int r = 0; r < m; ++r) {
        for (int c = 0; c < n; ++c) {
          double acc = 0.0;
          for (uint32_t inner = k_start; inner < k_end; ++inner) {
            acc += host_at(a_values, static_cast<size_t>(inner) * m + r) *
                host_at(b_values, static_cast<size_t>(c) * k + inner);
          }
          expected[(static_cast<size_t>(s) * m + r) * n + c] =
              static_cast<float>(acc);
        }
      }
    }
    expect_close(readback_f32(stream, out), expected, 1e-5);
  }

  // f16 activations against the double reference.
  if (float16_available()) {
    int m = 4, k = 20, n = 3;
    std::vector<float> a_values(static_cast<size_t>(m) * k);
    std::vector<float> b_values(static_cast<size_t>(k) * n);
    for (auto& value : a_values) {
      value = dist(gen);
    }
    for (auto& value : b_values) {
      value = dist(gen);
    }
    std::vector<float> a_f16 = round_trip(stream, a_values, float16);
    std::vector<float> b_f16 = round_trip(stream, b_values, float16);
    array a(a_f16.begin(), Shape{m, k}, float16);
    array b(b_f16.begin(), Shape{k, n}, float16);
    std::vector<uint32_t> segments_v{0u, 20u, 3u, 17u, 17u, 20u};
    array segments(segments_v.begin(), Shape{3, 2}, uint32);
    array out = segmented_mm(a, b, segments, stream);
    REQUIRE(evaluation_error(out).empty());
    std::vector<float> expected(static_cast<size_t>(3) * m * n, 0.0f);
    for (int s = 0; s < 3; ++s) {
      uint32_t k_start = segments_v[2 * s];
      uint32_t k_end = segments_v[2 * s + 1];
      for (int r = 0; r < m; ++r) {
        for (int c = 0; c < n; ++c) {
          double acc = 0.0;
          for (uint32_t inner = k_start; inner < k_end; ++inner) {
            acc += host_at(a_f16, static_cast<size_t>(r) * k + inner) *
                host_at(b_f16, static_cast<size_t>(inner) * n + c);
          }
          expected[(static_cast<size_t>(s) * m + r) * n + c] =
              static_cast<float>(acc);
        }
      }
    }
    expect_close(readback_f32(stream, out), expected, 2e-2);
  }

  // Named error: upstream rejects batched segmented_mm at the op layer.
  {
    std::vector<float> values(2 * 4 * 4, 1.0f);
    array a(values.begin(), Shape{2, 4, 4}, float32);
    array b(values.begin(), Shape{2, 4, 4}, float32);
    std::vector<uint32_t> segments_v{0u, 4u};
    array segments(segments_v.begin(), Shape{1, 2}, uint32);
    std::string error;
    try {
      array out = segmented_mm(a, b, segments, stream);
      error = evaluation_error(out);
    } catch (const std::exception& caught) {
      error = caught.what();
    }
    CHECK(error.find("segmented_mm") != std::string::npos);
  }
}

TEST_CASE("gather qmm gathers experts with scales and biases") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  std::mt19937 gen(41);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
  std::uniform_int_distribution<uint32_t> index_x(0, 1);
  std::uniform_int_distribution<uint32_t> index_w(0, 2);

  auto run_case = [&](int experts,
                      int x_batch,
                      int m,
                      int k,
                      int n,
                      int group_size,
                      int bits,
                      bool with_lhs,
                      bool half = false) {
    CAPTURE(experts);
    CAPTURE(m);
    CAPTURE(n);
    CAPTURE(k);
    CAPTURE(group_size);
    CAPTURE(bits);
    int groups = k / group_size;
    int words_per_row = k * bits / 32;
    std::vector<HostQuantizedWeights> host_w;
    // uint32, not float: these are raw packed code words. Held in a
    // float vector, every word >= 2^24 is silently rounded by the
    // element conversion (low eight bits destroyed, rounding carry into
    // bit 8), and the uint32 array constructor copies the rounded
    // values verbatim - the kernel then decodes wrong codes.
    std::vector<uint32_t> w_all;
    std::vector<float> scales_all;
    std::vector<float> biases_all;
    for (int e = 0; e < experts; ++e) {
      std::vector<float> matrix(static_cast<size_t>(n) * k);
      for (auto& value : matrix) {
        value = dist(gen);
      }
      HostQuantizedWeights host =
          host_affine_quantize(matrix, n, k, group_size, bits);
      if (half) {
        // The device holds f16 scales and biases; the reference must use them.
        for (auto& value : host.scales) {
          value = static_cast<float>(float16_t(value));
        }
        for (auto& value : host.biases) {
          value = static_cast<float>(float16_t(value));
        }
      }
      host_w.push_back(host);
      w_all.insert(w_all.end(), host.words.begin(), host.words.end());
      scales_all.insert(scales_all.end(), host.scales.begin(),
                        host.scales.end());
      biases_all.insert(biases_all.end(), host.biases.begin(),
                        host.biases.end());
    }
    std::vector<std::vector<float>> x_batches;
    std::vector<float> x_all;
    for (int b = 0; b < x_batch; ++b) {
      std::vector<float> matrix(static_cast<size_t>(m) * k);
      for (auto& value : matrix) {
        value = dist(gen);
        if (half) {
          value = static_cast<float>(float16_t(value));
        }
      }
      x_batches.push_back(matrix);
      x_all.insert(x_all.end(), matrix.begin(), matrix.end());
    }
    int positions = with_lhs ? 6 : x_batch;
    std::vector<uint32_t> lhs_v(positions);
    std::vector<uint32_t> rhs_v(positions);
    for (auto& value : lhs_v) {
      value = index_x(gen) % static_cast<uint32_t>(std::max(x_batch, 1));
    }
    for (auto& value : rhs_v) {
      value = index_w(gen) % static_cast<uint32_t>(experts);
    }
    array w_words(
        w_all.begin(),
        Shape{experts, n, words_per_row},
        uint32);
    array scales(
        scales_all.begin(), Shape{experts, n, groups}, float32);
    array biases(
        biases_all.begin(), Shape{experts, n, groups}, float32);
    array x(
        x_all.begin(),
        Shape{x_batch, m, k},
        float32);
    if (half) {
      scales = astype(scales, float16, stream);
      biases = astype(biases, float16, stream);
      x = astype(x, float16, stream);
    }

    // gather_qmm returns a fresh array in both branches; hold it in an
    // optional so one declaration serves both.
    std::optional<array> out_holder;
    if (with_lhs) {
      array lhs(lhs_v.begin(), Shape{2, 3}, uint32);
      array rhs(rhs_v.begin(), Shape{2, 3}, uint32);
      out_holder = gather_qmm(
          x,
          w_words,
          scales,
          biases,
          lhs,
          rhs,
          /*transpose=*/true,
          group_size,
          bits,
          "affine",
          std::nullopt, /*global_scale*/
          /*sorted_indices=*/false,
          stream);
    } else {
      // Explicit zero lhs indices exercise the x-side broadcast without
      // the op layer's default path, which composes arange(uint32) --
      // a wave-1 Arange gap this backend names separately.
      std::vector<uint32_t> zeros(x_batch, 0u);
      array lhs0(zeros.begin(), Shape{x_batch}, uint32);
      array rhs(rhs_v.begin(), Shape{x_batch}, uint32);
      out_holder = gather_qmm(
          x,
          w_words,
          scales,
          biases,
          lhs0,
          rhs,
          true,
          group_size,
          bits,
          "affine",
          std::nullopt,
          false,
          stream);
    }
    array out = *out_holder;
    REQUIRE(evaluation_error(out).empty());
    REQUIRE_EQ(out.shape(-2), m);
    REQUIRE_EQ(out.shape(-1), n);
    // Reference: per position p, x[lhs[p]] contracted against the
    // affine dequant of the packed codes of expert rhs[p], in double
    // precision over the exact host words, scales, and biases the
    // device buffers carry.
    std::vector<float> expected(
        static_cast<size_t>(lhs_v.size()) * m * n, 0.0f);
    for (size_t p = 0; p < lhs_v.size(); ++p) {
      std::vector<float> piece = host_quantized_matmul(
          host_w[rhs_v[p]],
          // The non-lhs branch passes an all-zero index container to
          // the device (x-side broadcast), so the reference must
          // contract row 0 there too - not the drawn lhs_v[p].
          x_batches[with_lhs ? lhs_v[p] : 0u],
          m,
          n,
          k,
          group_size,
          bits);
      std::copy(
          piece.begin(),
          piece.end(),
          expected.begin() +
              static_cast<ptrdiff_t>(p) * static_cast<ptrdiff_t>(m) * n);
    }
    // f16 rounds the output once (about 5e-4 relative): the reference runs on
    // the f16-rounded inputs the device buffers carry.
    if (half) {
      expect_close_tol(readback_f32(stream, out), expected, 5e-2, 4e-3);
    } else {
      expect_close_tol(readback_f32(stream, out), expected, 1e-4, 1e-3);
    }
  };

  run_case(3, 2, 5, 192, 37, 64, 4, true);
  run_case(3, 2, 5, 192, 37, 64, 4, false);
  run_case(2, 2, 1, 128, 16, 32, 8, true);
  run_case(3, 1, 7, 192, 37, 64, 8, true);
  // 3-bit (the Muse routed-expert layout): transposed affine, codes are a bit
  // stream so most codes straddle a word boundary. k = 192 is 18 words per row.
  run_case(3, 2, 5, 192, 37, 64, 3, true);
  run_case(3, 2, 5, 192, 37, 64, 3, false);
  run_case(2, 2, 1, 128, 16, 32, 3, true);
  run_case(3, 1, 7, 256, 64, 64, 3, true);
  // 2-bit (the smallest routed-expert layout): 16 codes per word, none straddle
  // a word. The scalar kernel's generic pack-factor path decodes it; K is a
  // multiple of 32 (so a row is whole words) with group sizes 32, 64 and 128.
  run_case(3, 2, 5, 192, 37, 64, 2, true);
  run_case(3, 2, 5, 192, 37, 64, 2, false);
  run_case(2, 2, 1, 128, 16, 32, 2, true);
  run_case(3, 1, 7, 256, 64, 128, 2, true);
  run_case(2, 1, 4, 64, 24, 32, 2, true);
  // The same layouts with f16 activations, scales, biases and output (no bf16).
  run_case(3, 2, 5, 192, 37, 64, 2, true, true);
  run_case(2, 2, 1, 128, 16, 32, 2, true, true);
  run_case(3, 1, 7, 256, 64, 128, 2, false, true);

  // Named errors. Each shape is crafted to clear the op layer's shape
  // validation so the rejection provably comes from this backend: the
  // op layer's bit/group equality runs first, so the packed weight and
  // scale shapes must satisfy it even for the rejected parameters.
  {
    // mxfp4 mode: scales must be uint8 and biases absent at the op
    // layer; the primitive then rejects the mode itself.
    std::vector<float> x_values(2 * 64, 0.25f);
    array x(x_values.begin(), Shape{2, 64}, float32);
    std::vector<uint32_t> w_values(8 * 8, 0u);
    array w_words(w_values.begin(), Shape{8, 8}, uint32);
    std::vector<uint8_t> fp_scales(8 * 2, 127u);
    array scales8(fp_scales.begin(), Shape{8, 2}, uint8);
    std::vector<uint32_t> idx0{0u};
    array rhs(idx0.begin(), Shape{1}, uint32);
    array lhs0(idx0.begin(), Shape{1}, uint32);
    std::string mode_error = evaluation_error(gather_qmm(
        x,
        w_words,
        scales8,
        std::nullopt,
        lhs0,
        rhs,
        true,
        std::nullopt,
        std::nullopt,
        "mxfp4",
        std::nullopt,
        false,
        stream));
    // mxfp4 gather computes now: zero codes decode to 0.0 under any e8m0
    // scale, so the gathered product is all zeros.
    REQUIRE(mode_error.empty());
    array fp_out = gather_qmm(
        x, w_words, scales8, std::nullopt, lhs0, rhs, true, std::nullopt,
        std::nullopt, "mxfp4", std::nullopt, false, stream);
    std::vector<float> fp_values = readback_f32(stream, fp_out);
    REQUIRE_EQ(fp_values.size(), static_cast<size_t>(2 * 8));
    for (float v : fp_values) {
      CHECK(v == 0.0f);
    }

    // Non-transposed weights are a value path now: w reads as (k, n)
    // with k == 64, groups along n. Codes are zero and every
    // scale/bias is 0.5, so deq[k][n] == 0.5 and each output element
    // is 64 * (0.25 * 0.5) == 8.
    std::vector<uint32_t> w_nt(64 * 8, 0u);
    array w_nt_words(w_nt.begin(), Shape{64, 8}, uint32);
    std::vector<float> nt_params(64 * 2, 0.5f);
    array nt_scales(nt_params.begin(), Shape{64, 2}, float32);
    array nt_biases(nt_params.begin(), Shape{64, 2}, float32);
    array nt_out = gather_qmm(
        x,
        w_nt_words,
        nt_scales,
        nt_biases,
        lhs0,
        rhs,
        false,
        32,
        4,
        "affine",
        std::nullopt, false,
        stream);
    REQUIRE(evaluation_error(nt_out).empty());
    REQUIRE_EQ(nt_out.shape(), Shape{1, 2, 64});
    std::vector<float> nt_expected(2 * 64, 64.0f * 0.25f * 0.5f);
    expect_close_tol(readback_f32(stream, nt_out), nt_expected, 1e-5, 1e-4);

    // bits=5 is a value path (the scalar kernel's bit-stream decode): k =
    // 20*32/5 = 128 with one scale per 128 columns. Codes are zero and every
    // scale/bias is 0.5, so each output element is 128 * (0.25 * 0.5) == 16.
    std::vector<uint32_t> w5_values(8 * 20, 0u);
    array w5_words(w5_values.begin(), Shape{8, 20}, uint32);
    std::vector<float> x2_values(2 * 128, 0.25f);
    array x2(x2_values.begin(), Shape{2, 128}, float32);
    std::vector<float> one_param(8 * 1, 0.5f);
    array scales_one(one_param.begin(), Shape{8, 1}, float32);
    array biases_one(one_param.begin(), Shape{8, 1}, float32);
    array w5_out = gather_qmm(
        x2,
        w5_words,
        scales_one,
        biases_one,
        lhs0,
        rhs,
        true,
        128,
        5,
        "affine",
        std::nullopt, false,
        stream);
    REQUIRE(evaluation_error(w5_out).empty());
    std::vector<float> w5_expected(w5_out.size(), 16.0f);
    expect_close_tol(readback_f32(stream, w5_out), w5_expected, 1e-5, 1e-4);

    // group_size=128 is a value path now: k = 32*32/4 = 256 with two
    // scales per row. Codes are zero and every scale/bias is 0.5, so
    // each output element is 256 * (0.25 * 0.5) == 32.
    std::vector<uint32_t> w_wide(8 * 32, 0u);
    array w_wide_words(w_wide.begin(), Shape{8, 32}, uint32);
    std::vector<float> two_params(8 * 2, 0.5f);
    array scales_two(two_params.begin(), Shape{8, 2}, float32);
    array biases_two(two_params.begin(), Shape{8, 2}, float32);
    std::vector<float> x4_values(2 * 256, 0.25f);
    array x4(x4_values.begin(), Shape{2, 256}, float32);
    array wide_out = gather_qmm(
        x4,
        w_wide_words,
        scales_two,
        biases_two,
        lhs0,
        rhs,
        true,
        128,
        4,
        "affine",
        std::nullopt, false,
        stream);
    REQUIRE(evaluation_error(wide_out).empty());
    REQUIRE_EQ(wide_out.shape(), Shape{1, 2, 8});
    std::vector<float> wide_expected(16, 256.0f * 0.25f * 0.5f);
    expect_close_tol(readback_f32(stream, wide_out), wide_expected, 1e-5, 1e-4);
  }
}

TEST_CASE("gather qmm subgroup kernel matches scalar at decode shapes") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  // The bf16 arms would take the default word-per-lane route; this case pins the element kernels.
  EnvGuard word_route("MLX_OMARCHY_GATHER_QMM_WORD");
  setenv("MLX_OMARCHY_GATHER_QMM_WORD", "0", 1);
  std::mt19937 gen(131);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
  std::uniform_int_distribution<uint32_t> index_w(0, 2);

  // One case per (dtype, transpose, k edge): decode m == 1 with the
  // routed-expert gather; k 128 divides the 256-lane K split, k 96
  // exercises the tail guard, and the non-transposed layout runs the
  // other weight-routing branch.
  auto run_case_shape = [&](Dtype dtype, bool transpose, int k, int experts,
                            int index_count, int n) {
    const bool bf16 = dtype == bfloat16;
    const int m = 1;
    const int group_size = 64;
    const int bits = 4;
    const int groups = k / group_size;
    const int pack = 32 / bits;
    const int words_per_row = k / pack;
    std::vector<HostQuantizedWeights> host_w;
    std::vector<uint32_t> w_all;
    std::vector<float> scales_all;
    std::vector<float> biases_all;
    for (int e = 0; e < experts; ++e) {
      std::vector<float> matrix(static_cast<size_t>(n) * k);
      for (auto& value : matrix) {
        value = dist(gen);
      }
      HostQuantizedWeights host =
          host_affine_quantize(matrix, n, k, group_size, bits);
      host_w.push_back(host);
      w_all.insert(w_all.end(), host.words.begin(), host.words.end());
      scales_all.insert(
          scales_all.end(), host.scales.begin(), host.scales.end());
      biases_all.insert(
          biases_all.end(), host.biases.begin(), host.biases.end());
    }
    std::vector<std::vector<float>> x_batches;
    std::vector<float> x_all;
    for (int b = 0; b < index_count; ++b) {
      std::vector<float> matrix(static_cast<size_t>(m) * k);
      for (auto& value : matrix) {
        value = dist(gen);
      }
      x_batches.push_back(matrix);
      x_all.insert(x_all.end(), matrix.begin(), matrix.end());
    }
    std::vector<uint32_t> rhs_v(index_count);
    for (auto& value : rhs_v) {
      value = index_w(gen) % static_cast<uint32_t>(experts);
    }
    array w_words(w_all.begin(), Shape{experts, n, words_per_row}, uint32);
    array scales =
        astype(array(scales_all.begin(), Shape{experts, n, groups}, float32),
               dtype,
               stream);
    array biases =
        astype(array(biases_all.begin(), Shape{experts, n, groups}, float32),
               dtype,
               stream);
    array x = astype(
        array(x_all.begin(), Shape{index_count, m, k}, float32), dtype, stream);
    std::vector<uint32_t> lhs_v(index_count);
    for (auto& value : lhs_v) {
      value = index_w(gen) % static_cast<uint32_t>(index_count);
    }
    array lhs(lhs_v.begin(), Shape{index_count}, uint32);
    array rhs(rhs_v.begin(), Shape{index_count}, uint32);

    std::vector<float> expected(index_count * m * n, 0.0f);
    for (int b = 0; b < index_count; ++b) {
      std::vector<float> piece = host_quantized_matmul(
          host_w[rhs_v[b]], x_batches[lhs_v[b]], m, n, k, group_size, bits);
      std::copy(
          piece.begin(),
          piece.end(),
          expected.begin() + static_cast<ptrdiff_t>(b) * m * n);
    }

    auto run_once = [&](bool sub) {
      if (sub) {
        unsetenv("MLX_OMARCHY_GATHER_QMM_SUB");
      } else {
        setenv("MLX_OMARCHY_GATHER_QMM_SUB", "0", 1);
      }
      array out = gather_qmm(
          x,
          w_words,
          scales,
          biases,
        lhs,
          rhs,
          transpose,
          group_size,
          bits,
          "affine",
          std::nullopt,
          false,
          stream);
      REQUIRE(evaluation_error(out).empty());
      return readback_f32(stream, out);
    };

    std::vector<float> scalar_out = run_once(false);
    unsetenv("MLX_OMARCHY_GATHER_QMM_SUB");
    std::vector<float> sub_out = run_once(true);
    unsetenv("MLX_OMARCHY_GATHER_QMM_SUB");
    // The direct route (arrays bound in place) must equal the staged route
    // bit for bit: same kernel arithmetic, only the operand source differs.
    setenv("MLX_OMARCHY_GATHER_QMM_DIRECT", "0", 1);
    std::vector<float> staged_out = run_once(true);
    unsetenv("MLX_OMARCHY_GATHER_QMM_DIRECT");
    REQUIRE(staged_out == sub_out);
    // Multi-output decode kernels (MLX_OMARCHY_GATHER_QMM_ROWS 4 and 8 outputs per
    // workgroup, default 8): each output is bit-identical to the one-output kernel
    // (0), which is the staged route's arithmetic as well.
    for (const char* rows : {"0", "4", "8"}) {
      setenv("MLX_OMARCHY_GATHER_QMM_ROWS", rows, 1);
      std::vector<float> rows_out = run_once(true);
      unsetenv("MLX_OMARCHY_GATHER_QMM_ROWS");
      REQUIRE(bits_identical(rows_out, sub_out));
    }
    // Scale-aware numerics metric (docs/numerics-gate.md spirit): both
    // arms anchor to the fp64-accumulated host reference with rel-L2
    // over the whole output and max-abs error normalized by the
    // reference's max magnitude - elementwise relative error explodes
    // on bf16 outputs of k-large sums that pass near zero. The Sub arm
    // must be within 1.5x the scalar arm's rel-L2 (equal-or-better with
    // slack), and the scalar arm must clear its own absolute bound with
    // margin. Both errors print per case so one run names who fails.
    double ref_l2 = 0.0, ref_max = 0.0;
    for (size_t i = 0; i < expected.size(); ++i) {
      ref_l2 += double(expected[i]) * expected[i];
      ref_max = std::max(ref_max, std::abs(double(expected[i])));
    }
    ref_l2 = std::sqrt(ref_l2);
    auto rel_l2 = [&](const std::vector<float>& v) {
      double acc = 0.0, mx = 0.0;
      for (size_t i = 0; i < v.size(); ++i) {
        double d = double(v[i]) - expected[i];
        acc += d * d;
        mx = std::max(mx, std::abs(d));
      }
      return std::pair<double, double>{std::sqrt(acc) / ref_l2, mx / ref_max};
    };
    auto [s_l2, s_max] = rel_l2(scalar_out);
    auto [b_l2, b_max] = rel_l2(sub_out);
    double scalar_bound = bf16 ? 0.05 : 0.01;
    std::cout << "[gather-qmm-sub] dtype=" << (bf16 ? "bf16" : "f16") << " transpose=" << transpose
              << " k=" << k << " experts=" << experts
              << " index_count=" << index_count << " n=" << n
              << " scalar: relL2=" << s_l2 << " maxabs/ref=" << s_max
              << " | sub: relL2=" << b_l2 << " maxabs/ref=" << b_max
              << " | count=" << expected.size() << std::endl;
    CHECK(s_l2 <= scalar_bound);
    CHECK(s_max <= scalar_bound * 2.0);
    CHECK(b_l2 <= 1.5 * s_l2 + 1e-9);
    CHECK(b_max <= 1.5 * s_max + 1e-9);
    // Direct sub-versus-scalar check (PR review): the 1.5x gate above sits on
    // the output-rounding floor, so it cannot see a small extra error. At
    // least 99 % of the elements must agree within one ulp of the output
    // dtype and no element may differ by more than 2e-3 of the reference
    // maximum (near-zero outputs after cancellation can move more than one
    // ulp, so it is not an every-element ulp rule).
    {
      const int mantissa = bf16 ? 7 : 10;
      size_t within = 0;
      double worst = 0.0;
      for (size_t i = 0; i < sub_out.size(); ++i) {
        const double a = sub_out[i];
        const double b = scalar_out[i];
        const double diff = std::abs(a - b);
        worst = std::max(worst, diff);
        int exponent = 0;
        std::frexp(std::max(std::abs(a), std::abs(b)), &exponent);
        const double ulp = std::ldexp(1.0, exponent - 1 - mantissa);
        within += diff <= ulp ? 1 : 0;
      }
      const double fraction = double(within) / double(sub_out.size());
      std::cout << "[gather-qmm-sub] sub vs scalar: within 1 ulp " << fraction
                << " max abs diff / ref max " << worst / ref_max << std::endl;
      CHECK(fraction >= 0.99);
      CHECK(worst <= 2e-3 * ref_max);
    }
    // z-chunk boundary: with index_count x n > 65535, outputs at flat
    // indices >= 65535 come from the z>=1 workgroup chunks - they must
    // track the reference, not zeros/garbage.
    if (index_count * n > 65535) {
      size_t boundary = 65535;
      double ref_b = 0.0, acc = 0.0;
      for (size_t i = boundary; i < sub_out.size(); ++i) {
        double d = double(sub_out[i]) - expected[i];
        acc += d * d;
        ref_b += double(expected[i]) * expected[i];
      }
      double tail_l2 = std::sqrt(acc) / std::sqrt(ref_b);
      std::cout << "[gather-qmm-sub] z-chunk tail relL2=" << tail_l2
                << std::endl;
      CHECK(tail_l2 <= 1.5 * s_l2 + 1e-9);
    }
  };

  // Only bf16 and f16 transposed configs: they cover the Sub selector's
  // proven class (4-bit, group-64, transposed, m==1). f32 configs are NOT
  // covered by this test (the f32 non-transposed authoring used an
  // invalid weight layout [E, N, K/pack] and the f32 transposed m==1
  // paths are a separate investigation - see the lane receipt).
  // fp16 joined the Sub selector's class with MatmulGap H45: the same
  // shapes, the same gate (sub within 1.5x of the scalar arm against the
  // fp64 host reference).
  for (Dtype dtype : {bfloat16, float16}) {
    run_case_shape(dtype, true, 128, 3, 2, 64);
    run_case_shape(dtype, true, 192, 3, 2, 64);   // k below one 256-lane stride: tail guard
    // GLM-4.5-Air routed shapes: B=1 gate/up gather (index_count 8 x
    // n 1408 = 11,264 workgroups) and a count above the 65535 per-dimension
    // workgroup limit (48 x 1408 = 67,584 -> z-chunked dispatch).
    run_case_shape(dtype, true, 128, 3, 8, 1408);
    run_case_shape(dtype, true, 2048, 3, 8, 1408);
    run_case_shape(dtype, true, 128, 48, 48, 1408);
  }
}

TEST_CASE("gather qmm 2-bit bf16 decode: the default route and the scalar kernel match the host reference") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  std::mt19937 gen(417);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
  const int bits = 2;
  const int m = 1;
  const int experts = 3;
  const int index_count = 5;
  const int n = 40;
  for (int group_size : {64, 128}) {
    const int k = 256;
    CAPTURE(group_size);
    const int groups = k / group_size;
    const int words_per_row = k * bits / 32;
    std::vector<HostQuantizedWeights> host_w;
    std::vector<uint32_t> w_all;
    std::vector<float> scales_all;
    std::vector<float> biases_all;
    for (int e = 0; e < experts; ++e) {
      std::vector<float> matrix(static_cast<size_t>(n) * k);
      for (auto& value : matrix) {
        value = dist(gen);
      }
      HostQuantizedWeights host = host_affine_quantize(matrix, n, k, group_size, bits);
      host.scales = round_trip(stream, host.scales, bfloat16);
      host.biases = round_trip(stream, host.biases, bfloat16);
      host_w.push_back(host);
      w_all.insert(w_all.end(), host.words.begin(), host.words.end());
      scales_all.insert(scales_all.end(), host.scales.begin(), host.scales.end());
      biases_all.insert(biases_all.end(), host.biases.begin(), host.biases.end());
    }
    std::vector<float> x_all;
    for (int b = 0; b < index_count; ++b) {
      for (int i = 0; i < m * k; ++i) {
        x_all.push_back(dist(gen));
      }
    }
    x_all = round_trip(stream, x_all, bfloat16);
    std::vector<uint32_t> lhs_v(index_count);
    std::vector<uint32_t> rhs_v(index_count);
    for (int b = 0; b < index_count; ++b) {
      lhs_v[b] = static_cast<uint32_t>(b);
      rhs_v[b] = static_cast<uint32_t>(gen() % static_cast<uint32_t>(experts));
    }
    array w_words(w_all.begin(), Shape{experts, n, words_per_row}, uint32);
    array scales = astype(array(scales_all.begin(), Shape{experts, n, groups}, float32), bfloat16, stream);
    array biases = astype(array(biases_all.begin(), Shape{experts, n, groups}, float32), bfloat16, stream);
    array x = astype(array(x_all.begin(), Shape{index_count, m, k}, float32), bfloat16, stream);
    array lhs(lhs_v.begin(), Shape{index_count}, uint32);
    array rhs(rhs_v.begin(), Shape{index_count}, uint32);
    std::vector<float> expected(static_cast<size_t>(index_count) * m * n, 0.0f);
    for (int b = 0; b < index_count; ++b) {
      std::vector<float> row(x_all.begin() + static_cast<ptrdiff_t>(b) * k,
                             x_all.begin() + static_cast<ptrdiff_t>(b + 1) * k);
      std::vector<float> piece = host_quantized_matmul(host_w[rhs_v[b]], row, m, n, k, group_size, bits);
      std::copy(piece.begin(), piece.end(), expected.begin() + static_cast<ptrdiff_t>(b) * m * n);
    }
    auto run_once = [&](bool sub) {
      if (sub) {
        unsetenv("MLX_OMARCHY_GATHER_QMM_SUB");
      } else {
        setenv("MLX_OMARCHY_GATHER_QMM_SUB", "0", 1);
      }
      array out = gather_qmm(x, w_words, scales, biases, lhs, rhs, true, group_size, bits, "affine",
                             std::nullopt, false, stream);
      REQUIRE(evaluation_error(out).empty());
      std::vector<float> values = readback_f32(stream, out);
      unsetenv("MLX_OMARCHY_GATHER_QMM_SUB");
      return values;
    };
    std::vector<float> scalar_out = run_once(false);
    std::vector<float> default_out = run_once(true);
    // On a device with 32-lane subgroups the default route is the word-per-lane kernel and the sum
    // order differs from the scalar kernel, so the routes are compared with the host reference
    // and with each other inside the bf16 rounding band.
    double ref_max = 0.0;
    double err_default = 0.0;
    double err_scalar = 0.0;
    double gap = 0.0;
    for (size_t i = 0; i < expected.size(); ++i) {
      ref_max = std::max(ref_max, std::abs(static_cast<double>(expected[i])));
      err_default = std::max(err_default, std::abs(static_cast<double>(default_out[i]) - expected[i]));
      err_scalar = std::max(err_scalar, std::abs(static_cast<double>(scalar_out[i]) - expected[i]));
      gap = std::max(gap, std::abs(static_cast<double>(default_out[i]) - scalar_out[i]));
    }
    MESSAGE("2-bit bf16 g", group_size, ": default max abs ", err_default, " scalar max abs ", err_scalar, " gap ", gap, " ref max ", ref_max);
    CHECK(err_default <= 8e-3 * ref_max);
    CHECK(err_scalar <= 8e-3 * ref_max);
    CHECK(gap <= 8e-3 * ref_max);
  }
}

TEST_CASE("gather qmm 3-bit f16 decode: the direct subgroup kernel matches the scalar kernel and the host reference") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  // The word-stream route claims these calls by default; this case pins the two element kernels.
  EnvGuard word_stream("MLX_OMARCHY_GATHER_QMM_WORD_STREAM");
  setenv("MLX_OMARCHY_GATHER_QMM_WORD_STREAM", "0", 1);
  std::mt19937 gen(977);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
  const int group_size = 64;
  const int bits = 3;
  const int m = 1;
  // k 192 covers the 256-lane tail guard and straddling codes; k 4096 is the
  // real Muse expert width; n is a multiple of 8 (the 8-output kernel).
  auto run_case_shape = [&](int k, int experts, int index_count, int n) {
    CAPTURE(k);
    CAPTURE(n);
    const int groups = k / group_size;
    const int words_per_row = k * bits / 32;
    std::vector<HostQuantizedWeights> host_w;
    std::vector<uint32_t> w_all;
    std::vector<float> scales_all;
    std::vector<float> biases_all;
    for (int e = 0; e < experts; ++e) {
      std::vector<float> matrix(static_cast<size_t>(n) * k);
      for (auto& value : matrix) {
        value = dist(gen);
      }
      HostQuantizedWeights host =
          host_affine_quantize(matrix, n, k, group_size, bits);
      // The kernel reads f16 scales and biases: the reference must see the same values.
      host.scales = round_trip(stream, host.scales, float16);
      host.biases = round_trip(stream, host.biases, float16);
      host_w.push_back(host);
      w_all.insert(w_all.end(), host.words.begin(), host.words.end());
      scales_all.insert(scales_all.end(), host.scales.begin(), host.scales.end());
      biases_all.insert(biases_all.end(), host.biases.begin(), host.biases.end());
    }
    std::vector<float> x_all;
    for (int b = 0; b < index_count; ++b) {
      std::vector<float> row(static_cast<size_t>(m) * k);
      for (auto& value : row) {
        value = dist(gen);
      }
      x_all.insert(x_all.end(), row.begin(), row.end());
    }
    x_all = round_trip(stream, x_all, float16);
    std::vector<uint32_t> lhs_v(index_count);
    std::vector<uint32_t> rhs_v(index_count);
    for (int b = 0; b < index_count; ++b) {
      lhs_v[b] = static_cast<uint32_t>(b);
      rhs_v[b] = static_cast<uint32_t>(gen() % static_cast<uint32_t>(experts));
    }
    array w_words(w_all.begin(), Shape{experts, n, words_per_row}, uint32);
    array scales = astype(array(scales_all.begin(), Shape{experts, n, groups}, float32), float16, stream);
    array biases = astype(array(biases_all.begin(), Shape{experts, n, groups}, float32), float16, stream);
    array x = astype(array(x_all.begin(), Shape{index_count, m, k}, float32), float16, stream);
    array lhs(lhs_v.begin(), Shape{index_count}, uint32);
    array rhs(rhs_v.begin(), Shape{index_count}, uint32);
    std::vector<float> expected(static_cast<size_t>(index_count) * m * n, 0.0f);
    for (int b = 0; b < index_count; ++b) {
      std::vector<float> row(x_all.begin() + static_cast<ptrdiff_t>(b) * k,
                             x_all.begin() + static_cast<ptrdiff_t>(b + 1) * k);
      std::vector<float> piece = host_quantized_matmul(host_w[rhs_v[b]], row, m, n, k, group_size, bits);
      std::copy(piece.begin(), piece.end(), expected.begin() + static_cast<ptrdiff_t>(b) * m * n);
    }
    auto run_once = [&](bool sub) {
      if (sub) {
        unsetenv("MLX_OMARCHY_GATHER_QMM_SUB");
      } else {
        setenv("MLX_OMARCHY_GATHER_QMM_SUB", "0", 1);
      }
      array out = gather_qmm(x, w_words, scales, biases, lhs, rhs, true, group_size, bits, "affine",
                             std::nullopt, false, stream);
      REQUIRE(evaluation_error(out).empty());
      std::vector<float> values = readback_f32(stream, out);
      unsetenv("MLX_OMARCHY_GATHER_QMM_SUB");
      return values;
    };
    std::vector<float> scalar_out = run_once(false);
    std::vector<float> sub_out = run_once(true);
    double ref_max = 0.0;
    for (float value : expected) {
      ref_max = std::max(ref_max, std::abs(static_cast<double>(value)));
    }
    double scalar_err = 0.0;
    double sub_err = 0.0;
    for (size_t i = 0; i < expected.size(); ++i) {
      scalar_err = std::max(scalar_err, std::abs(static_cast<double>(scalar_out[i]) - expected[i]));
      sub_err = std::max(sub_err, std::abs(static_cast<double>(sub_out[i]) - expected[i]));
    }
    MESSAGE("3-bit f16 k=", k, " n=", n, ": scalar max abs ", scalar_err, " sub max abs ", sub_err, " ref max ", ref_max);
    // f16 output rounding is about 5e-4 of the value; both arms must sit inside the same band of the fp64 reference.
    CHECK(scalar_err <= 3e-3 * ref_max);
    CHECK(sub_err <= 3e-3 * ref_max);
  };
  run_case_shape(192, 3, 5, 64);
  run_case_shape(256, 3, 5, 40);
  run_case_shape(4096, 4, 8, 128);
}

TEST_CASE("gather qqmm dequants with scales only") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  std::mt19937 gen(53);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

  auto run_case = [&](int m, int k, int n, int group_size, int bits) {
    CAPTURE(m);
    CAPTURE(n);
    CAPTURE(k);
    int experts = 3;
    int x_batch = 2;
    int groups = k / group_size;
    int pack = 32 / bits;
    int words_per_row = k / pack;
    std::vector<HostQuantizedWeights> host_w;
    // uint32, not float - same packed-words hazard as gather_qmm above.
    std::vector<uint32_t> w_all;
    std::vector<float> scales_all;
    for (int e = 0; e < experts; ++e) {
      std::vector<float> matrix(static_cast<size_t>(n) * k);
      for (auto& value : matrix) {
        value = dist(gen);
      }
      HostQuantizedWeights host =
          host_affine_quantize(matrix, n, k, group_size, bits);
      host_w.push_back(host);
      w_all.insert(w_all.end(), host.words.begin(), host.words.end());
      scales_all.insert(
          scales_all.end(), host.scales.begin(), host.scales.end());
    }
    std::vector<std::vector<float>> x_batches;
    std::vector<float> x_all;
    for (int b = 0; b < x_batch; ++b) {
      std::vector<float> matrix(static_cast<size_t>(m) * k);
      for (auto& value : matrix) {
        value = dist(gen);
      }
      x_batches.push_back(matrix);
      x_all.insert(x_all.end(), matrix.begin(), matrix.end());
    }
    std::vector<uint32_t> lhs_v{0u, 1u, 1u, 0u};
    std::vector<uint32_t> rhs_v{2u, 0u, 1u, 2u};
    array w_words(
        w_all.begin(), Shape{experts, n, words_per_row}, uint32);
    array scales(scales_all.begin(), Shape{experts, n, groups}, float32);
    array x(x_all.begin(), Shape{x_batch, m, k}, float32);
    array lhs(lhs_v.begin(), Shape{2, 2}, uint32);
    array rhs(rhs_v.begin(), Shape{2, 2}, uint32);
    array out = gather_qqmm(
        x,
        w_words,
        scales,
        lhs,
        rhs,
        group_size,
        bits,
        "affine",
        std::nullopt,
        std::nullopt,
        false,
        stream);
    REQUIRE(evaluation_error(out).empty());
    REQUIRE_EQ(out.shape(-2), m);
    REQUIRE_EQ(out.shape(-1), n);
    // Reference: same contraction as GatherQMM but the GatherQQMM
    // affine contract drops the bias, so dequant is q * scale only.
    std::vector<float> expected(4 * static_cast<size_t>(m) * n, 0.0f);
    for (size_t p = 0; p < lhs_v.size(); ++p) {
      std::vector<float> piece = host_scale_only_quantized_matmul(
          host_w[rhs_v[p]],
          x_batches[lhs_v[p]],
          m,
          n,
          k,
          group_size,
          bits);
      std::copy(
          piece.begin(),
          piece.end(),
          expected.begin() +
              static_cast<ptrdiff_t>(p) * static_cast<ptrdiff_t>(m) * n);
    }
    expect_close_tol(readback_f32(stream, out), expected, 1e-4, 1e-3);
  };

  run_case(5, 192, 37, 64, 4);
  run_case(1, 128, 16, 32, 8);

  // Named errors: a non-affine mode outside its group-size family and
  // affine float weights keep named tags; mxfp4 at its own group size
  // computes (covered by the fp qqmm test case below).
  {
    int k = 64, n = 8;
    std::vector<float> matrix(static_cast<size_t>(n) * k, 0.5f);
    auto host = host_affine_quantize(matrix, n, k, 64, 4);
    array w_words(host.words.begin(), Shape{n, k / 8}, uint32);
    array w_float(matrix.begin(), Shape{n, k}, float32);
    array scales(host.scales.begin(), Shape{n, 1}, float32);
    std::vector<float> x_values(static_cast<size_t>(2) * k, 0.25f);
    array x(x_values.begin(), Shape{2, k}, float32);
    std::vector<uint32_t> idx_v{0u};
    array idx(idx_v.begin(), Shape{1}, uint32);

    std::string mode_error = evaluation_error(gather_qqmm(
        x, w_words, scales, idx, idx, 64, 4, "mxfp4", std::nullopt,
        std::nullopt, false, stream));
    CHECK(mode_error.find("GatherQQMM group size") != std::string::npos);

    std::string weight_error = evaluation_error(gather_qqmm(
        x, w_float, scales, idx, idx, 64, 4, "affine", std::nullopt,
        std::nullopt, false, stream));
    CHECK(weight_error.find("GatherQQMM") != std::string::npos);

    // 3-bit and 2-bit are admitted for the biased gather_qmm only: the scale-only
    // GatherQQMM route keeps the named bits refusal.
    {
      auto host3 = host_affine_quantize(matrix, n, k, 64, 3);
      array w_words3(host3.words.begin(), Shape{n, k * 3 / 32}, uint32);
      array scales3(host3.scales.begin(), Shape{n, 1}, float32);
      std::string bits_error = evaluation_error(gather_qqmm(
          x, w_words3, scales3, idx, idx, 64, 3, "affine", std::nullopt,
          std::nullopt, false, stream));
      CHECK(bits_error.find("GatherQQMM bits") != std::string::npos);
    }
  }
}

TEST_CASE("qq matmul matches scale-only quantized and float paths") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  std::mt19937 gen(67);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

  // Quantized weights: scale-only affine dequant, no activation
  // quantization on this backend.
  {
    int m = 7, k = 128, n = 37;
    for (auto [group_size, bits] : std::vector<std::pair<int, int>>{
             {64, 4}, {32, 8}}) {
      int groups = k / group_size;
      int pack = 32 / bits;
      int words_per_row = k / pack;
      std::vector<float> matrix(static_cast<size_t>(n) * k);
      for (auto& value : matrix) {
        value = dist(gen);
      }
      HostQuantizedWeights host =
          host_affine_quantize(matrix, n, k, group_size, bits);
      std::vector<float> x_values(static_cast<size_t>(m) * k);
      for (auto& value : x_values) {
        value = dist(gen);
      }
      array w_words(
          host.words.begin(), Shape{n, words_per_row}, uint32);
      array scales(host.scales.begin(), Shape{n, groups}, float32);
      array x(x_values.begin(), Shape{m, k}, float32);
      array out = qqmm(x, w_words, scales, group_size, bits, "affine",
                       std::nullopt, std::nullopt, stream);
      REQUIRE(evaluation_error(out).empty());
      REQUIRE_EQ(out.shape(), Shape{m, n});
      std::vector<float> expected = host_scale_only_quantized_matmul(
          host, x_values, m, n, k, group_size, bits);
      expect_close(readback_f32(stream, out), expected, 1e-3);
    }
  }

  // Float weights: the un-quantized product x @ w.T against the host.
  {
    int m = 7, k = 20, n = 37;
    std::vector<float> matrix(static_cast<size_t>(n) * k);
    std::vector<float> x_values(static_cast<size_t>(m) * k);
    for (auto& value : matrix) {
      value = dist(gen);
    }
    for (auto& value : x_values) {
      value = dist(gen);
    }
    array w(matrix.begin(), Shape{n, k}, float32);
    array x(x_values.begin(), Shape{m, k}, float32);
    // Float-weight qqmm needs x @ w.T; the backend names the rejection
    // (no transposed view inside an eval). Pin it.
    array out = qqmm(x, w, std::nullopt, 64, 4, "affine", std::nullopt,
                     std::nullopt, stream);
    std::string weight_error = evaluation_error(out);
    CHECK(weight_error.find("QQMatmul weight dtype") != std::string::npos);

    (void)m;
    (void)k;
    (void)n;
  }

  // Named error: a non-affine mode outside its group-size family keeps
  // a named tag; mxfp4 at its own group size computes (covered by the
  // fp qqmm test case below).
  {
    std::vector<float> matrix(4 * 32, 0.5f);
    array w(matrix.begin(), Shape{4, 32}, float32);
    std::vector<float> x_values(2 * 32, 0.25f);
    array x(x_values.begin(), Shape{2, 32}, float32);
    std::string mode_error = evaluation_error(
        qqmm(x, w, std::nullopt, 64, 4, "mxfp4", std::nullopt, std::nullopt,
             stream));
    CHECK(mode_error.find("QQMatmul group size") != std::string::npos);
  }
}

// ---------------------------------------------------------------------------
// fp qqmm: host bit-reference for mxfp4 / mxfp8 / nvfp4.
//
// The conversions transcribe quantize.comp / dequant.comp (which mirror
// the pinned Metal fp4.h / fp8.h bit for bit): e4m3 scale encode is
// round-to-nearest-even with saturation at 448, round-up e8m0 keeps a
// group maximum representable, fp4 e2m1 uses the threshold table, and
// the nvfp4 global scale rides in as the 2688 / global_scale encode
// factor on both the scale byte and the element domain. The expected
// products fold dequant(quant(x)) against dequant(quant(w)) in double
// precision - exactly the upstream python contract
// (test_quantized.py::test_qqmm / test_gather_qqmm): a wrong scale, a
// wrong code, or raw-float activations against dequantized weights all
// miss by O(1).
namespace {

uint32_t host_bits_of(float value) {
  uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

float host_float_of(uint32_t bits) {
  float value;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

float host_half_bits_to_float(uint32_t h) {
  uint32_t sign = (h & 0x8000u) << 16u;
  uint32_t exponent = (h >> 10u) & 0x1Fu;
  uint32_t mantissa = h & 0x3FFu;
  float value;
  if (exponent == 0u) {
    value = std::ldexp(static_cast<float>(mantissa), -24);
  } else if (exponent == 31u) {
    value = mantissa == 0u
        ? std::numeric_limits<float>::infinity()
        : std::numeric_limits<float>::quiet_NaN();
  } else {
    value = std::ldexp(
        static_cast<float>(mantissa | 0x400u),
        static_cast<int>(exponent) - 25);
  }
  return sign != 0u ? -value : value;
}

uint8_t host_fp8_encode(float value) {
  const uint32_t fp8_max = 543u << 21u;
  const uint32_t denorm_mask = 141u << 23u;
  uint32_t f_bits = host_bits_of(value);
  uint32_t sign = f_bits & 0x80000000u;
  f_bits ^= sign;

  uint32_t f_bits_low = host_bits_of(
      host_float_of(f_bits) + host_float_of(denorm_mask));
  uint32_t result_low = (f_bits_low - denorm_mask) & 0xFFu;

  uint32_t mant_odd = (f_bits >> 20u) & 1u;
  uint32_t f_bits_high = f_bits + (((7u - 127u) << 23u) + 0x7FFFFu);
  f_bits_high += mant_odd;
  uint32_t result_high = (f_bits_high >> 20u) & 0xFFu;

  uint32_t result = (f_bits < (121u << 23u)) ? result_low : result_high;
  result = (f_bits >= fp8_max) ? 0x7Eu : result;
  return static_cast<uint8_t>(result | (sign >> 24u));
}

float host_fp8_decode(uint32_t bits) {
  float magnitude = host_half_bits_to_float((bits & 127u) << 7u) * 256.0f;
  return (bits & 128u) != 0u ? -magnitude : magnitude;
}

uint8_t host_e8m0_encode(float x) {
  if (std::isnan(x) || std::isinf(x)) {
    return 0xFF;
  }
  if (x <= 0.0f) {
    return 0x00;
  }
  int n = static_cast<int>(std::round(std::log2(x)));
  n = std::max(-127, std::min(127, n));
  uint8_t bits = static_cast<uint8_t>(n + 127);
  float decoded = host_float_of(static_cast<uint32_t>(
      bits == 0 ? 0x400000u : static_cast<uint32_t>(bits) << 23u));
  if (bits < 0xFE && decoded < x) {
    bits += 1;
  }
  return bits;
}

float host_e8m0_decode(uint8_t bits) {
  return host_float_of(bits == 0
          ? 0x400000u
          : static_cast<uint32_t>(bits) << 23u);
}

uint8_t host_fp4_encode(float x) {
  if (std::isnan(x)) {
    return 0x7;
  }
  uint8_t sign = std::signbit(x) ? 0x8 : 0x0;
  float a = std::abs(x);
  uint8_t m;
  if (a > 5.0f) {
    m = 0x7;
  } else if (a >= 3.5f) {
    m = 0x6;
  } else if (a > 2.5f) {
    m = 0x5;
  } else if (a >= 1.75f) {
    m = 0x4;
  } else if (a > 1.25f) {
    m = 0x3;
  } else if (a >= 0.75f) {
    m = 0x2;
  } else if (a > 0.25f) {
    m = 0x1;
  } else {
    m = 0x0;
  }
  return m | sign;
}

float host_fp4_decode(uint8_t code) {
  static const float lut[8] = {
      0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  float magnitude = lut[code & 7u];
  return (code & 8u) != 0u ? -magnitude : magnitude;
}

// dequant(quant(x)) across both kernels: one scale byte per group
// (fp8 e4m3 at group 16 carrying the 2688 / global_scale encode
// factor, round-up e8m0 at group 32), elements e2m1 / e4m3.
std::vector<float> host_fp_fake_quantize(
    const std::vector<float>& x,
    int group_size,
    int bits,
    const float* global_scale) {
  float maxval = bits == 8 ? 448.0f : 6.0f;
  float global_enc =
      global_scale != nullptr ? 2688.0f / *global_scale : 1.0f;
  float global_dec =
      global_scale != nullptr ? *global_scale / 2688.0f : 1.0f;
  std::vector<float> out(x.size(), 0.0f);
  size_t groups = x.size() / static_cast<size_t>(group_size);
  for (size_t g = 0; g < groups; ++g) {
    size_t base = g * static_cast<size_t>(group_size);
    float amax = 0.0f;
    for (int lane = 0; lane < group_size; ++lane) {
      amax = std::max(amax, std::abs(x[base + lane]));
    }
    float scale_dec = amax / maxval;
    uint8_t q_scale;
    float decoded;
    if (group_size == 16) {
      scale_dec *= global_enc;
      q_scale = host_fp8_encode(scale_dec);
      decoded = host_fp8_decode(q_scale);
    } else {
      q_scale = host_e8m0_encode(scale_dec);
      decoded = host_e8m0_decode(q_scale);
    }
    float inv = (decoded == 0.0f) ? 0.0f : global_enc / decoded;
    for (int lane = 0; lane < group_size; ++lane) {
      float value = x[base + lane] * inv;
      float code = bits == 8
          ? host_fp8_decode(host_fp8_encode(value))
          : host_fp4_decode(host_fp4_encode(value));
      out[base + lane] = decoded * global_dec * code;
    }
  }
  return out;
}

// Packed codes plus scale bytes exactly as the quantize kernels store
// them: fp4 pairs two elements per byte (low element low nibble), fp8
// one byte per element, bytes LSB-first inside uint32 words.
struct HostFpWeights {
  std::vector<uint32_t> words;
  std::vector<uint8_t> scales;
};

HostFpWeights host_fp_quantize_packed(
    const std::vector<float>& w,
    int rows,
    int cols,
    int group_size,
    int bits,
    const float* global_scale) {
  float maxval = bits == 8 ? 448.0f : 6.0f;
  float global_enc =
      global_scale != nullptr ? 2688.0f / *global_scale : 1.0f;
  int groups_per_row = cols / group_size;
  HostFpWeights result;
  result.words.assign(static_cast<size_t>(rows) * (cols * bits / 32), 0u);
  result.scales.assign(static_cast<size_t>(rows) * groups_per_row, 0u);
  for (int row = 0; row < rows; ++row) {
    for (int g = 0; g < groups_per_row; ++g) {
      size_t base = static_cast<size_t>(row) * cols +
          static_cast<size_t>(g) * group_size;
      float amax = 0.0f;
      for (int lane = 0; lane < group_size; ++lane) {
        amax = std::max(amax, std::abs(w[base + lane]));
      }
      float scale_dec = amax / maxval;
      uint8_t q_scale;
      if (group_size == 16) {
        scale_dec *= global_enc;
        q_scale = host_fp8_encode(scale_dec);
      } else {
        q_scale = host_e8m0_encode(scale_dec);
      }
      result.scales[static_cast<size_t>(row) * groups_per_row + g] =
          q_scale;
      float decoded = group_size == 16
          ? host_fp8_decode(q_scale)
          : host_e8m0_decode(q_scale);
      float inv = (decoded == 0.0f) ? 0.0f : global_enc / decoded;
      for (int lane = 0; lane < group_size; ++lane) {
        float value = w[base + lane] * inv;
        uint8_t code = bits == 8 ? host_fp8_encode(value)
                                 : host_fp4_encode(value);
        size_t flat = base + lane;
        if (bits == 8) {
          result.words[flat / 4u] |=
              static_cast<uint32_t>(code) << ((flat % 4u) * 8u);
        } else {
          result.words[flat / 8u] |=
              static_cast<uint32_t>(code) << ((flat % 8u) * 4u);
        }
      }
    }
  }
  return result;
}

std::vector<float> host_fp_dequantize_packed(
    const HostFpWeights& packed,
    int rows,
    int cols,
    int group_size,
    int bits,
    const float* global_scale) {
  float global_dec =
      global_scale != nullptr ? *global_scale / 2688.0f : 1.0f;
  int groups_per_row = cols / group_size;
  std::vector<float> out(static_cast<size_t>(rows) * cols, 0.0f);
  for (int row = 0; row < rows; ++row) {
    for (int g = 0; g < groups_per_row; ++g) {
      uint8_t q_scale =
          packed.scales[static_cast<size_t>(row) * groups_per_row + g];
      float scale = group_size == 16
          ? host_fp8_decode(q_scale)
          : host_e8m0_decode(q_scale);
      scale *= global_dec;
      size_t base = static_cast<size_t>(row) * cols +
          static_cast<size_t>(g) * group_size;
      for (int lane = 0; lane < group_size; ++lane) {
        size_t flat = base + lane;
        uint8_t code;
        if (bits == 8) {
          code = (packed.words[flat / 4u] >> ((flat % 4u) * 8u)) & 0xFFu;
        } else {
          code = (packed.words[flat / 8u] >> ((flat % 8u) * 4u)) & 0xFu;
        }
        float value = bits == 8 ? host_fp8_decode(code)
                                : host_fp4_decode(code);
        out[flat] = scale * value;
      }
    }
  }
  return out;
}

std::vector<float> host_fp_matmul(
    const std::vector<float>& x_hat,
    const std::vector<float>& w_hat,
    int m,
    int n,
    int k) {
  std::vector<float> out(static_cast<size_t>(m) * n, 0.0f);
  for (int row = 0; row < m; ++row) {
    for (int col = 0; col < n; ++col) {
      double acc = 0.0;
      for (int i = 0; i < k; ++i) {
        acc += static_cast<double>(x_hat[static_cast<size_t>(row) * k + i]) *
            static_cast<double>(w_hat[static_cast<size_t>(col) * k + i]);
      }
      out[static_cast<size_t>(row) * n + col] = static_cast<float>(acc);
    }
  }
  return out;
}

} // namespace

TEST_CASE("qqmm fp modes fake-quantize the activation") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  std::mt19937 gen(97);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

  // Exact quant/dequant reference values through the product: an
  // identity weight exposes each fake-quantized activation element as
  // one output entry, threshold-boundary inputs included.
  {
    int k = 32, m = 1;
    std::vector<float> x(k, 0.0f);
    x[0] = 0.25f;
    x[1] = 0.26f;
    x[2] = 0.74f;
    x[3] = 0.76f;
    x[4] = 1.75f;
    x[5] = 2.5f;
    x[6] = 5.0f;
    x[7] = 6.0f;
    x[8] = -0.25f;
    x[9] = -0.5f;
    x[10] = -1.5f;
    x[11] = -6.0f;
    for (int i = 12; i < k; ++i) {
      x[i] = std::ldexp(1.0f, -3 + (i % 5)) * ((i % 2) == 0 ? 1.0f : -1.0f);
    }
    std::vector<float> w(static_cast<size_t>(k) * k, 0.0f);
    for (int i = 0; i < k; ++i) {
      w[static_cast<size_t>(i) * k + i] = 1.0f;
    }
    auto x_hat = host_fp_fake_quantize(x, 32, 4, nullptr);
    auto packed = host_fp_quantize_packed(w, k, k, 32, 4, nullptr);
    auto w_hat = host_fp_dequantize_packed(packed, k, k, 32, 4, nullptr);
    auto expected = host_fp_matmul(x_hat, w_hat, m, k, k);

    array w_words(packed.words.begin(), Shape{k, k * 4 / 32}, uint32);
    array w_scales(packed.scales.begin(), Shape{k, k / 32}, uint8);
    array x_arr(x.begin(), Shape{m, k}, float32);
    array out = qqmm(
        x_arr,
        w_words,
        w_scales,
        32,
        4,
        "mxfp4",
        std::nullopt,
        std::nullopt,
        stream);
    REQUIRE(evaluation_error(out).empty());
    REQUIRE_EQ(out.shape(), Shape{m, k});
    expect_close_tol(readback_f32(stream, out), expected, 1e-5, 1e-4);
  }

  // Un-gathered random products, quantized weights, all three modes;
  // nvfp4 binds both global scales and requires the HGS correction.
  {
    int m = 2, n = 5;
    for (auto [mode, group_size, bits, use_gs] :
        std::vector<std::tuple<const char*, int, int, bool>>{
            {"mxfp8", 32, 8, false},
            {"mxfp4", 32, 4, false},
            {"nvfp4", 16, 4, true}}) {
      CAPTURE(mode);
      int k = group_size * 4;
      std::vector<float> x_values(static_cast<size_t>(m) * k);
      for (auto& value : x_values) {
        value = dist(gen);
      }
      std::vector<float> w_values(static_cast<size_t>(n) * k);
      for (auto& value : w_values) {
        value = dist(gen);
      }
      float global_scale_x = 0.0f;
      float global_scale_w = 0.0f;
      for (float value : x_values) {
        global_scale_x = std::max(global_scale_x, std::abs(value));
      }
      for (float value : w_values) {
        global_scale_w = std::max(global_scale_w, std::abs(value));
      }
      const float* gs_x = use_gs ? &global_scale_x : nullptr;
      const float* gs_w = use_gs ? &global_scale_w : nullptr;

      auto x_hat = host_fp_fake_quantize(x_values, group_size, bits, gs_x);
      auto packed =
          host_fp_quantize_packed(w_values, n, k, group_size, bits, gs_w);
      auto w_hat =
          host_fp_dequantize_packed(packed, n, k, group_size, bits, gs_w);
      auto expected = host_fp_matmul(x_hat, w_hat, m, n, k);

      array x_arr(x_values.begin(), Shape{m, k}, float32);
      array w_words(packed.words.begin(), Shape{n, k * bits / 32}, uint32);
      array w_scales(
          packed.scales.begin(), Shape{n, k / group_size}, uint8);
      array gs_x_arr(global_scale_x);
      array gs_w_arr(global_scale_w);
      array out = qqmm(
          x_arr,
          w_words,
          w_scales,
          group_size,
          bits,
          mode,
          use_gs ? std::optional<array>(gs_x_arr) : std::nullopt,
          use_gs ? std::optional<array>(gs_w_arr) : std::nullopt,
          stream);
      REQUIRE(evaluation_error(out).empty());
      REQUIRE_EQ(out.shape(), Shape{m, n});
      expect_close_tol(readback_f32(stream, out), expected, 1e-4, 1e-3);
    }
  }

  // Gathered fp qqmm across batch slices with expert weights; the
  // gathered product must use the same fake-quantized activation. The
  // nvfp4 w global scale is one float32 scalar for the whole tensor
  // (the pinned upstream python contract), pinned here to 1.0f so the
  // packed scale bytes carry the 2688 encode factor and the HGS output
  // correction divides it back out against the reference, which
  // applies the same factor per group.
  {
    int experts = 2, x_batch = 2, m = 3, n = 5;
    for (auto [mode, group_size, bits, use_gs] :
        std::vector<std::tuple<const char*, int, int, bool>>{
            {"mxfp8", 32, 8, false},
            {"nvfp4", 16, 4, true}}) {
      CAPTURE(mode);
      int k = group_size * 4;
      float global_scale_w = 1.0f;
      const float* gs_w = use_gs ? &global_scale_w : nullptr;

      std::vector<std::vector<float>> x_batches;
      std::vector<float> x_all;
      for (int b = 0; b < x_batch; ++b) {
        std::vector<float> matrix(static_cast<size_t>(m) * k);
        for (auto& value : matrix) {
          value = dist(gen);
        }
        x_batches.push_back(matrix);
        x_all.insert(x_all.end(), matrix.begin(), matrix.end());
      }
      float global_scale_x = 0.0f;
      for (float value : x_all) {
        global_scale_x = std::max(global_scale_x, std::abs(value));
      }
      const float* gs_x = use_gs ? &global_scale_x : nullptr;

      std::vector<HostFpWeights> packed_experts;
      std::vector<uint32_t> w_all;
      std::vector<uint8_t> scales_all;
      for (int e = 0; e < experts; ++e) {
        std::vector<float> matrix(static_cast<size_t>(n) * k);
        for (auto& value : matrix) {
          value = dist(gen);
        }
        auto packed = host_fp_quantize_packed(matrix, n, k, group_size, bits, gs_w);
        packed_experts.push_back(packed);
        w_all.insert(w_all.end(), packed.words.begin(), packed.words.end());
        scales_all.insert(
            scales_all.end(), packed.scales.begin(), packed.scales.end());
      }

      std::vector<uint32_t> lhs_v{0u, 1u, 0u};
      std::vector<uint32_t> rhs_v{1u, 0u, 1u};
      array x_arr(x_all.begin(), Shape{x_batch, m, k}, float32);
      array w_words(
          w_all.begin(), Shape{experts, n, k * bits / 32}, uint32);
      array w_scales(
          scales_all.begin(), Shape{experts, n, k / group_size}, uint8);
      array lhs(lhs_v.begin(), Shape{3}, uint32);
      array rhs(rhs_v.begin(), Shape{3}, uint32);
      array gs_x_arr(global_scale_x);
      array gs_w_arr(global_scale_w);
      array out = gather_qqmm(
          x_arr,
          w_words,
          w_scales,
          lhs,
          rhs,
          group_size,
          bits,
          mode,
          use_gs ? std::optional<array>(gs_x_arr) : std::nullopt,
          use_gs ? std::optional<array>(gs_w_arr) : std::nullopt,
          false,
          stream);
      REQUIRE(evaluation_error(out).empty());
      REQUIRE_EQ(out.shape(), Shape{3, m, n});

      std::vector<float> expected(3 * static_cast<size_t>(m) * n, 0.0f);
      for (size_t p = 0; p < lhs_v.size(); ++p) {
        auto xb = host_fp_fake_quantize(
            x_batches[lhs_v[p]], group_size, bits, gs_x);
        auto wh = host_fp_dequantize_packed(
            packed_experts[rhs_v[p]], n, k, group_size, bits, gs_w);
        auto piece = host_fp_matmul(xb, wh, m, n, k);
        std::copy(
            piece.begin(),
            piece.end(),
            expected.begin() +
                static_cast<ptrdiff_t>(p) * static_cast<ptrdiff_t>(m) * n);
      }
      expect_close_tol(readback_f32(stream, out), expected, 1e-4, 1e-3);
    }
  }

  // Float weights: the backend packs w with the same kernels it backs
  // mx.quantize with, so the product still contracts quantized-x codes
  // against quantized-w codes.
  {
    int m = 2, k = 32, n = 4;
    std::vector<float> x_values(static_cast<size_t>(m) * k);
    for (auto& value : x_values) {
      value = dist(gen);
    }
    std::vector<float> w_values(static_cast<size_t>(n) * k);
    for (auto& value : w_values) {
      value = dist(gen);
    }
    auto x_hat = host_fp_fake_quantize(x_values, 32, 8, nullptr);
    auto packed = host_fp_quantize_packed(w_values, n, k, 32, 8, nullptr);
    auto w_hat = host_fp_dequantize_packed(packed, n, k, 32, 8, nullptr);
    auto expected = host_fp_matmul(x_hat, w_hat, m, n, k);

    array x_arr(x_values.begin(), Shape{m, k}, float32);
    array w_arr(w_values.begin(), Shape{n, k}, float32);
    array out = qqmm(
        x_arr,
        w_arr,
        std::nullopt,
        32,
        8,
        "mxfp8",
        std::nullopt,
        std::nullopt,
        stream);
    REQUIRE(evaluation_error(out).empty());
    REQUIRE_EQ(out.shape(), Shape{m, n});
    expect_close_tol(readback_f32(stream, out), expected, 1e-4, 1e-3);
  }

  // The nvfp4 global_scale_w reaches the kernel as a scalar VIEW whose
  // storage offset inside its buffer is nonzero (a slice of a wider
  // array): the HGS binding pins the whole buffer at word zero, so the
  // offset must ride through aux_size like the quantize/dequantize
  // global-scale siblings, or the correction reads the wrong word.
  {
    int m = 2, k = 64, n = 4;
    std::vector<float> x_values(static_cast<size_t>(m) * k);
    for (auto& value : x_values) {
      value = dist(gen);
    }
    std::vector<float> w_values(static_cast<size_t>(n) * k);
    for (auto& value : w_values) {
      value = dist(gen);
    }
    float global_scale_x = 0.0f;
    float global_scale_w = 0.0f;
    for (float value : x_values) {
      global_scale_x = std::max(global_scale_x, std::abs(value));
    }
    for (float value : w_values) {
      global_scale_w = std::max(global_scale_w, std::abs(value));
    }
    auto x_hat =
        host_fp_fake_quantize(x_values, 16, 4, &global_scale_x);
    auto packed =
        host_fp_quantize_packed(w_values, n, k, 16, 4, &global_scale_w);
    auto w_hat =
        host_fp_dequantize_packed(packed, n, k, 16, 4, &global_scale_w);
    auto expected = host_fp_matmul(x_hat, w_hat, m, n, k);

    // The real scale sits at element 3 of a wider evaluated array.
    std::vector<float> padding{9.0f, 8.0f, 7.0f, global_scale_w, 5.0f};
    array flat(padding.begin(), Shape{5}, float32);
    array gs_w_view = slice(flat, Shape{3}, Shape{4});
    gs_w_view.eval();
    REQUIRE_EQ(gs_w_view.size(), 1);
    array x_arr(x_values.begin(), Shape{m, k}, float32);
    array w_words(packed.words.begin(), Shape{n, k * 4 / 32}, uint32);
    array w_scales(packed.scales.begin(), Shape{n, k / 16}, uint8);
    array gs_x_arr(global_scale_x);
    array out = qqmm(
        x_arr,
        w_words,
        w_scales,
        16,
        4,
        "nvfp4",
        std::optional<array>(gs_x_arr),
        std::optional<array>(gs_w_view),
        stream);
    REQUIRE(evaluation_error(out).empty());
    REQUIRE_EQ(out.shape(), Shape{m, n});
    expect_close_tol(readback_f32(stream, out), expected, 1e-4, 1e-3);
  }

  // Named errors: a noncanonical mode/group/bits combo keeps its mode
  // tag instead of silently misreading the mode-fixed scale stream.
  {
    int k = 32;
    std::vector<float> matrix(static_cast<size_t>(4) * k, 0.5f);
    auto host = host_fp_quantize_packed(matrix, 4, k, 32, 4, nullptr);
    array w_words(host.words.begin(), Shape{4, k * 4 / 32}, uint32);
    array w_scales(host.scales.begin(), Shape{4, k / 32}, uint8);
    std::vector<float> x_values(static_cast<size_t>(2) * k, 0.25f);
    array x(x_values.begin(), Shape{2, k}, float32);

    // nvfp4 labelled but packed at group 32.
    std::string nvfp4_error = evaluation_error(qqmm(
        x, w_words, w_scales, 32, 4, "nvfp4", std::nullopt, std::nullopt,
        stream));
    CHECK(nvfp4_error.find("QQMatmul mode") != std::string::npos);

    // mxfp8 labelled but 4-bit words.
    std::string mxfp8_error = evaluation_error(qqmm(
        x, w_words, w_scales, 32, 4, "mxfp8", std::nullopt, std::nullopt,
        stream));
    CHECK(mxfp8_error.find("QQMatmul mode") != std::string::npos);

    std::vector<uint32_t> idx_v{0u};
    array idx(idx_v.begin(), Shape{1}, uint32);
    std::string gather_error = evaluation_error(gather_qqmm(
        x, w_words, w_scales, idx, idx, 32, 4, "nvfp4", std::nullopt,
        std::nullopt, false, stream));
    CHECK(gather_error.find("GatherQQMM mode") != std::string::npos);
  }
}

// DecodeGemvSubgroup equivalence: with caps.subgroup_size==32 the
// dispatch path in primitives.cpp routes every decode row through the
// new QmmVecSubgroup kernel, so this case is the load-bearing proof
// that the production subgroup path computes the same numbers as the
// CPU double-precision dequant reference across the real decode
// shapes. The microbenchmark in tools/subgroup-bench covers a 32-elem
// float reduction in isolation; this case covers n not divisible by 8
// (workgroup width), n not divisible by 32 (subgroup width), group
// sizes 32 and 64, bits 4 and 8, and f32 / f16 / bf16 storage. bf16
// and f16 store through the same f32 accumulator inside qmm_vec.comp,
// so the reduction order determines the f32 sum bit-for-bit; storage
// quantization then matches both kernels. Where subgroup reduction
// order legitimately changes rounding, the tolerance is one f32 ulp
// at the reduction plus the storage dtype's rtol after STORE_VALUE.
//
// Tree-vs-subgroup bit-exact comparison cannot be expressed through
// the public dispatch API today (the encoder's combined
// scales+biases buffer is private). The microbenchmark covers that
// reduction-order comparison at the kernel level on identical
// 32-element float sums; this test covers the end-to-end shape
// coverage the bench does not.
//
// A red subgroup-vs-host result on the M1 ends the A/B regardless of
// speed, per the assignment.
TEST_CASE("qmm_vec subgroup dispatch matches host reference across decode shapes") {
  if (!compute_available()) {
    return;
  }
  const auto& caps = omarchy::device(0).capabilities();
  bool subgroup_ready = caps.subgroup_size == 32u &&
      (caps.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0;
  if (!subgroup_ready) {
    skip("subgroup size != 32 or no ARITHMETIC; subgroup variant unrunnable on this device");
    return;
  }
  Stream stream = gpu_stream();

  // Shapes: n=1 is a single-element reduction; n=7 is under one
  // workgroup width (COLUMNS_PER_GROUP=8); n=9 crosses one workgroup
  // boundary; n=37 crosses multiple workgroups with a partial last
  // workgroup; n=64 is exactly two workgroups; n=256 is large. k is
  // always 3*group_size so lane boundaries land mid-slot (a known
  // sensitive boundary for the reduction step).
  std::vector<int> n_shapes{1, 7, 9, 37, 64, 256};
  // k_mult 16 gives k = 512 or 1024: k % 512 == 0 and n % 8 == 0 is the
  // 4-bit word path whose scale/bias loads are hoisted ahead of the dot
  // (k = 3 * group never reaches it). Scales and biases differ per row
  // and per group, so a hoisted load that reads the wrong row or group
  // gives a gap of order M_max, far above the bound below.
  std::vector<std::tuple<int, int, int>> qbits{{64, 4, 3}, {32, 4, 3},
      {64, 8, 3}, {32, 8, 3}, {64, 4, 16}, {32, 4, 16}};
  std::vector<Dtype> dtypes{float32};
  if (float16_available()) {
    dtypes.push_back(float16);
  }
  dtypes.push_back(bfloat16);

  std::mt19937 gen(91);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

  for (auto [group_size, bits, k_mult] : qbits) {
    int k = group_size * k_mult;
    int pack = 32 / bits;
    int words_per_row = k / pack;
    int groups_per_row = k / group_size;
    for (auto dtype : dtypes) {
      for (int n : n_shapes) {
        std::vector<float> matrix(static_cast<size_t>(n) * k);
        for (auto& v : matrix) v = dist(gen);
        std::vector<float> x_values(k);
        for (auto& v : x_values) v = dist(gen);
        HostQuantizedWeights host =
            host_affine_quantize(matrix, n, k, group_size, bits);
        // Round-trip scales/biases through the storage dtype the kernel
        // sees, otherwise the host reference uses f32 storage while the
        // device rounds to bf16/f16 and the gap shows up as an
        // apparent equivalence failure unrelated to the reduction.
        std::vector<float> scales_rt = round_trip(stream, host.scales, dtype);
        std::vector<float> biases_rt = round_trip(stream, host.biases, dtype);
        HostQuantizedWeights rounded = host;
        rounded.scales = scales_rt;
        rounded.biases = biases_rt;
        std::vector<float> expected = (dtype == float16 && bits == 4)
            ? host_quantized_matmul_half_quad_sum(
                  rounded, x_values, n, k, group_size)
            : host_quantized_matmul(
                  rounded, x_values, 1, n, k, group_size, bits);

        // With subgroup_ready=true the dispatch path picks
        // QmmVecSubgroup on the M1; this is the production path.
        array x(x_values.begin(), Shape{1, k}, dtype);
        array w_words(host.words.begin(), Shape{n, words_per_row}, uint32);
        array scales(scales_rt.begin(), Shape{n, groups_per_row}, dtype);
        array biases(biases_rt.begin(), Shape{n, groups_per_row}, dtype);
        array out = quantized_matmul(
            x, w_words, scales, biases, true, group_size, bits, "affine", std::nullopt,
            stream);
        REQUIRE(evaluation_error(out).empty());
        REQUIRE_EQ(out.shape(), Shape{1, n});
        std::vector<float> device_result = readback_f32(stream, out);

        float max_diff = 0.0f;
        int worst_idx = -1;
        for (int i = 0; i < n; ++i) {
          float d = std::fabs(device_result[i] - expected[i]);
          if (d > max_diff) {
            max_diff = d;
            worst_idx = i;
          }
        }
        // Per-dtype bound derived from reduction depth and
        // accumulator type. The device computes the dot in f32
        // throughout (qmm_vec.comp promotes scales/biases/x to f32
        // via LOAD_VALUE); the host reference computes in f64
        // (host_quantized_matmul). The gap is therefore dominated
        // by f32 vs f64 multiply-add precision across the K
        // elements of one output column, plus cross-lane reduction
        // (32 lanes summed in 5 pairwise-add rounds on both the
        // tree and the subgroupAdd path, each add rounding at
        // most 1 ulp).
        //
        // Per-element ops: scale * q + bias (2 ops) then x * (...)
        // (1 op) = 3 ops per k element. Per-lane accumulates
        // K/32 elements. 32 cross-lane adds. Total f32 multiply-add
        // count: (3 * K/32 + 32). Each op is bounded by 1 ulp at
        // f32 relative to the operand magnitude. Conservative
        // total error vs the f64 host sum:
        //
        //   E_f32 = (3*K/32 + 32) * M_max * 2^-23
        //
        // For bf16/f16 storage, STORE_VALUE rounds the f32 sum to
        // the storage dtype. The half-ulp at the rounded magnitude
        // adds:
        //
        //   E_storage = M_max * 2^-(mantissa_bits + 1)
        //
        // where mantissa_bits = 23 (f32), 10 (f16), 7 (bf16).
        //
        // Total gap bound (no cancellation assumed):
        //
        //   bound = E_f32 + E_storage
        //
        // A kernel defect (wrong shift, wrong lane, init not
        // reset) would produce a gap of order M_max, not M_max *
        // eps. The derived bound is loose enough to permit
        // legitimate reduction-order and storage rounding, tight
        // enough to catch defects.
        //
        // M_max here is the worst-case |device_result[i]| in this
        // run; using a constant derived from the input range (the
        // test uses dist(-2, 2) for matrix and x, with scales and
        // biases from the same range, and the dequantized w row
        // has magnitude at most 2 * (2^(bits-1) - 1) * 2 + 2).
        // That gives |y| up to ~50 worst case; the empirical
        // |device_result| range was 10-43 on the M1 leg. The bound
        // uses the empirical max with a 2x safety factor so a
        // single test run does not falsely reject when the run's
        // M happens to land near the upper edge of the input
        // distribution.
        double m_max_obs =
            *std::max_element(device_result.begin(), device_result.end(),
                [](float a, float b) {
                  return std::fabs(a) < std::fabs(b);
                });
        m_max_obs = std::fabs(m_max_obs);
        double m_max_bound = std::max(m_max_obs * 2.0, 50.0);
        int storage_mantissa_bits = (dtype == float32)
            ? 23
            : (dtype == float16) ? 10 : 7;
        double ops = 3.0 * k / 32.0 + 32.0;
        double e_f32 = ops * m_max_bound * std::ldexp(1.0, -23);
        double e_storage = m_max_bound *
            std::ldexp(1.0, -(storage_mantissa_bits + 1));
        double bound = e_f32 + e_storage;
        // Floor at 1e-6 so f32 storage's tighter precision is not
        // asserted tighter than the derived math (the f32 E_storage
        // term is below 1e-6 at |M|<16, which is the typical
        // case in this test).
        bound = std::max(bound, 1e-6);
        INFO("bits=" << bits << " group_size=" << group_size
             << " dtype=" << dtype << " n=" << n
             << " worst_idx=" << worst_idx
             << " device=" << device_result[worst_idx]
             << " host=" << expected[worst_idx]
             << " diff=" << max_diff
             << " bound=" << bound
             << " m_max_obs=" << m_max_obs
             << " e_f32=" << e_f32
             << " e_storage=" << e_storage);
        CHECK(max_diff <= bound);
      }
    }
  }
}

// Batched prefill: x is [batch, m, k] with DISTINCT token rows per
// batch, quantized weights shared across the batch (the 2D-w serving
// shape). The bf16-activation coopmat route widens x to f32 once
// (CastBF16F32) and the shader must index that f32 view in f32
// elements per batch; a batch term halved there shifts batch b by
// m / 2 rows, so odd batches read the wrong tokens while b % 2 == 0
// lands on batch b/2 (invisible when every batch holds
// identical rows, which is how the defect shipped: batched
// prefill/serving got wrong logits for every row after the first).
TEST_CASE("batched quantized_matmul matches host on every batch row") {
  if (!compute_available()) {
    return;
  }
  const auto& caps = omarchy::device(0).capabilities();
  bool coopmat =
      caps.cooperative_matrix_f32_8 && caps.subgroup_size == 32u;
  if (!coopmat) {
    skip("no cooperative_matrix_f32_8; batched prefill takes the tile route");
    return;
  }
  Stream stream = gpu_stream();
  std::mt19937 gen(2026);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

  int k = 2048;
  // {batch, m, n} on the dominant 4-bit group-64 transposed layout:
  // the w7B failing shape (2 and 4 batch at T=16, N=6144), odd batch
  // counts, a T that is not a tile multiple (17), the vec route (m=1),
  // and a small-n projection. f16 activations cover the no-cast f16
  // route; bits 8 / group 32 / group 128 take the scalar tile route
  // (the coopmat gate is 4-bit g64 only) and pin its batch math too.
  struct Case {
    int batch, m, n, group_size, bits;
    Dtype dtype;
    const char* label;
  };
  std::vector<Case> cases{
      {2, 16, 6144, 64, 4, bfloat16, "b4-t16-n6144"},
      {4, 16, 6144, 64, 4, bfloat16, "b8-t16-n6144"},
      {3, 16, 2048, 64, 4, bfloat16, "b3-t16-n2048"},
      {8, 4, 2048, 64, 4, bfloat16, "b8-t4-n2048"},
      {5, 17, 2048, 64, 4, bfloat16, "b5-t17-n2048"},
      {2, 64, 2048, 64, 4, bfloat16, "b2-t64-n2048"},
      {2, 1, 2048, 64, 4, bfloat16, "b2-t1-n2048-vec"},
      {4, 16, 16, 64, 4, bfloat16, "b4-t16-n16"},
      // Named route pins (w7Q review): m=16 exercises the M16 FullN
      // build; m=128 at N=2048 gives ceil(m/32)*(N/32) = 256 tile
      // units, past the cores*6 threshold where coopmat_tile_rows
      // picks 32 rows (the earlier m=40/N=256 pin stayed on the M16
      // build: 2*8 = 16 units). The dispatched kernel itself is
      // asserted in the dispatch-pins case below.
      {2, 16, 256, 64, 4, bfloat16, "b2-m16-n256-m16route"},
      {4, 16, 256, 64, 4, bfloat16, "b4-m16-n256-m16route"},
      {2, 128, 2048, 64, 4, bfloat16, "b2-m128-n2048-x32route"},
      {4, 128, 2048, 64, 4, bfloat16, "b4-m128-n2048-x32route"},
  };
  if (float16_available()) {
    cases.push_back({4, 16, 6144, 64, 4, float16, "f16-b4-t16-n6144"});
    cases.push_back({3, 16, 2048, 64, 4, float16, "f16-b3-t16-n2048"});
    cases.push_back({2, 17, 2048, 64, 4, float16, "f16-b2-t17-n2048"});
  }
  cases.push_back({4, 16, 2048, 64, 8, bfloat16, "bits8-tile"});
  cases.push_back({4, 16, 2048, 32, 4, bfloat16, "g32-tile"});
  cases.push_back({4, 16, 2048, 128, 4, bfloat16, "g128-tile"});

  for (const auto& c : cases) {
    CAPTURE(c.label);
    CAPTURE(c.batch);
    CAPTURE(c.m);
    CAPTURE(c.n);
    CAPTURE(c.group_size);
    CAPTURE(c.bits);
    int groups = k / c.group_size;
    int pack = 32 / c.bits;
    int words_per_row = k / pack;

    std::vector<float> matrix(static_cast<size_t>(c.n) * k);
    for (auto& v : matrix) {
      v = dist(gen);
    }
    HostQuantizedWeights host =
        host_affine_quantize(matrix, c.n, k, c.group_size, c.bits);
    std::vector<float> scales_rt = round_trip(stream, host.scales, c.dtype);
    std::vector<float> biases_rt = round_trip(stream, host.biases, c.dtype);
    HostQuantizedWeights rounded = host;
    rounded.scales = scales_rt;
    rounded.biases = biases_rt;

    // DISTINCT token rows per batch (the defect is invisible when
    // every batch repeats one row block).
    std::vector<float> x_flat(static_cast<size_t>(c.batch) * c.m * k);
    for (auto& v : x_flat) {
      v = dist(gen);
    }
    std::vector<float> x_rt = round_trip(stream, x_flat, c.dtype);

    array x(x_rt.begin(), Shape{c.batch, c.m, k}, c.dtype);
    array w_words(host.words.begin(), Shape{c.n, words_per_row}, uint32);
    array scales(scales_rt.begin(), Shape{c.n, groups}, c.dtype);
    array biases(biases_rt.begin(), Shape{c.n, groups}, c.dtype);
    array out = quantized_matmul(
        x, w_words, scales, biases, true, c.group_size, c.bits, "affine", std::nullopt,
        stream);
    REQUIRE(evaluation_error(out).empty());
    REQUIRE_EQ(out.shape(), Shape{c.batch, c.m, c.n});
    std::vector<float> device_result = readback_f32(stream, out);

    // Per-batch-row f64 host reference, all batches first: the bound
    // must derive from the REFERENCE magnitude, not the device result
    // (w7Q review - a device-derived m_max widens the bound exactly
    // where a defect inflates the output). The bound follows the same
    // derivation as the qmm_vec case above with the tile route's
    // deeper k chain carried conservatively (one f32 rounding per k
    // element). With dist(-2,2) over k=2048 the reference |y| tail
    // reaches several hundred, where ONE bf16 storage ulp is already
    // ~1.0 - a fixed-magnitude bound flags legitimate storage
    // rounding. A wrong-row defect still misses by O(|y|), two orders
    // above the bound.
    std::vector<std::vector<float>> expected_batches;
    expected_batches.reserve(c.batch);
    double m_max_ref = 0.0;
    for (int b = 0; b < c.batch; ++b) {
      std::vector<float> x_batch(
          x_rt.begin() + static_cast<ptrdiff_t>(b) * c.m * k,
          x_rt.begin() + static_cast<ptrdiff_t>(b + 1) * c.m * k);
      expected_batches.push_back(host_quantized_matmul(
          rounded, x_batch, c.m, c.n, k, c.group_size, c.bits));
      for (float v : expected_batches.back()) {
        m_max_ref = std::max(m_max_ref,
            static_cast<double>(std::fabs(v)));
      }
    }
    double m_max = std::max(m_max_ref * 2.0, 50.0);
    int storage_mantissa_bits = (c.dtype == float32)
        ? 23
        : (c.dtype == float16) ? 10 : 7;
    double ops = static_cast<double>(k);
    double e_f32 = ops * m_max * std::ldexp(1.0, -23);
    double e_storage =
        m_max * std::ldexp(1.0, -(storage_mantissa_bits + 1));
    double bound = std::max(e_f32 + e_storage, 1e-6);

    for (int b = 0; b < c.batch; ++b) {
      const std::vector<float>& expected = expected_batches[b];
      double max_diff = 0.0;
      int worst = -1;
      for (int i = 0; i < c.m * c.n; ++i) {
        double d = std::fabs(static_cast<double>(
                                 device_result[static_cast<size_t>(b) *
                                         c.m * c.n +
                                     i]) -
            expected[i]);
        if (d > max_diff) {
          max_diff = d;
          worst = i;
        }
      }
      INFO("batch=", b, " worst=", worst, " diff=", max_diff,
          " bound=", bound, " got=",
          device_result[static_cast<size_t>(b) * c.m * c.n + worst],
          " want=", expected[worst]);
      CHECK(max_diff <= bound);
    }
  }
}

TEST_CASE("Q2 decode reads narrow affine constants like explicit FP32 casts") {
  if (!compute_available()) {
    return;
  }
  const auto& caps = omarchy::device(0).capabilities();
  if (caps.device_name.find("G13G") == std::string::npos) {
    return;
  }
  Stream stream = gpu_stream();
  constexpr int n = 4099, k = 512;
  std::mt19937 gen(242);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::vector<float> values(n * k);
  for (auto& v : values) {
    v = dist(gen);
  }
  auto host = host_affine_quantize(values, n, k, 64, 2);
  array w(host.words.begin(), Shape{n, k / 16}, uint32);
  array x(values.begin(), Shape{1, k}, float32);
  EnvGuard word("MLX_OMARCHY_QMM_VEC_Q4_WORD");
  for (Dtype dtype : {float16, bfloat16}) {
    unsetenv(word.name);
    omarchy::env_note_eval();
    array s(host.scales.begin(), Shape{n, k / 64}, dtype);
    array b(host.biases.begin(), Shape{n, k / 64}, dtype);
    auto qmv = [&](const array& scales, const array& biases) {
      return quantized_matmul(
          x, w, scales, biases, true, 64, 2, "affine", std::nullopt, stream);
    };
    auto expected = qmv(astype(s, float32, stream), astype(b, float32, stream));
    auto got = qmv(s, b);
    REQUIRE_EQ(got.dtype(), float32);
    CHECK_EQ(got.inputs()[2].dtype(), dtype);
    CHECK_EQ(got.inputs()[3].dtype(), dtype);
    array rows(values.begin(), Shape{2, k}, float32);
    auto prefill = quantized_matmul(
        rows, w, s, b, true, 64, 2, "affine", std::nullopt, stream);
    CHECK_EQ(prefill.inputs()[2].dtype(), float32);
    CHECK_EQ(prefill.inputs()[3].dtype(), float32);
    CHECK(bits_identical(
        readback_f32(stream, expected), readback_f32(stream, got)));

    auto pending = qmv(s, b);
    setenv(word.name, "0", 1);
    omarchy::env_note_eval();
    auto disabled = qmv(s, b);
    CHECK_EQ(disabled.inputs()[2].dtype(), float32);
    CHECK(bits_identical(
        readback_f32(stream, disabled), readback_f32(stream, pending)));
  }
}

// Batch independence on the coopmat route: every output row's k chain
// is independent of which batch (and of how many sibling batches) run
// beside it, so [batch, m, k] must be bit-identical to each [1, m, k]
// slice run alone. bf16/f16 widen exactly into f32, so memcmp on the
// f32 readback is storage-bit equality.
TEST_CASE("quantized_matmul flattens rank-5 GQA operands into the batch") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  std::mt19937 gen(2026);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
  // The GQA quantized-SDPA shape: queries carry n_repeats as a real
  // leading axis while keys/values broadcast it - either a size-1
  // expand_dims axis or a stride-0 broadcast_to axis. The backend
  // folds the broadcast axis into x's row axis and drops it from the
  // weights; the result must be bit-identical to folding it by hand
  // and running the 3-D batched call over the same buffers.
  const int B = 1, H = 8, R = 4, T = 4, L = 1, K = 128;
  const int group_size = 64, bits = 8;
  const int groups = K / group_size;
  const int words = K * bits / 32;

  std::vector<float> wv(static_cast<size_t>(B) * H * T * K);
  for (auto& v : wv) {
    v = dist(gen);
  }
  HostQuantizedWeights host =
      host_affine_quantize(wv, B * H * T, K, group_size, bits);
  std::vector<float> xv(static_cast<size_t>(B) * H * R * L * K);
  for (auto& v : xv) {
    v = dist(gen);
  }
  array x5(xv.begin(), Shape{B, H, R, L, K}, bfloat16);
  array w4(host.words.begin(), Shape{B, H, T, words}, uint32);
  array s4(host.scales.begin(), Shape{B, H, T, groups}, bfloat16);
  array b4(host.biases.begin(), Shape{B, H, T, groups}, bfloat16);

  array xr = reshape(x5, Shape{B * H, R * L, K}, stream);
  array out_ref = quantized_matmul(
      xr, w4, s4, b4, true, group_size, bits, "affine", std::nullopt, stream);
  std::vector<float> ref = readback_f32(stream, out_ref);

  auto check = [&](const char* name,
                   const array& w5,
                   const array& s5,
                   const array& b5,
                   const std::vector<float>& want) {
    INFO(name);
    array out = quantized_matmul(
        x5, w5, s5, b5, true, group_size, bits, "affine", std::nullopt, stream);
    REQUIRE(evaluation_error(out).empty());
    REQUIRE_EQ(out.shape(), Shape({B, H, R, L, T}));
    std::vector<float> got = readback_f32(stream, out);
    REQUIRE_EQ(got.size(), want.size());
    for (size_t i = 0; i < got.size(); ++i) {
      INFO(name, " element ", i);
      CHECK_EQ(got[i], want[i]);
    }
  };

  // size-1 expand_dims axis
  check("expand_dims",
        expand_dims(w4, 2, stream),
        expand_dims(s4, 2, stream),
        expand_dims(b4, 2, stream),
        ref);
  // stride-0 broadcast_to axis
  check("broadcast_to",
        broadcast_to(
            expand_dims(w4, 2, stream), Shape{B, H, R, T, words}, stream),
        broadcast_to(
            expand_dims(s4, 2, stream), Shape{B, H, R, T, groups}, stream),
        broadcast_to(
            expand_dims(b4, 2, stream), Shape{B, H, R, T, groups}, stream),
        ref);
  // Padded-buffer arm: the quantized KV cache returns T-sliced views
  // of a step-padded buffer, so each head's stride exceeds T * packed.
  // The flatten forwards each operand's real batch stride, so the
  // sliced views keep their padded head gap end to end.
  const int Tcap = T + 8;
  std::vector<uint32_t> wbig(
      static_cast<size_t>(B) * H * Tcap * words, 0xdeadbeefu);
  std::vector<float> sbig(
      static_cast<size_t>(B) * H * Tcap * groups, 0.f);
  std::vector<float> bbig(
      static_cast<size_t>(B) * H * Tcap * groups, 0.f);
  for (int i = 0; i < B * H; ++i) {
    std::memcpy(
        wbig.data() + i * Tcap * words,
        host.words.data() + i * T * words,
        T * words * sizeof(uint32_t));
    std::memcpy(
        sbig.data() + i * Tcap * groups,
        host.scales.data() + i * T * groups,
        T * groups * sizeof(float));
    std::memcpy(
        bbig.data() + i * Tcap * groups,
        host.biases.data() + i * T * groups,
        T * groups * sizeof(float));
  }
  array wbig_a(wbig.begin(), Shape{B, H, Tcap, words}, uint32);
  array sbig_a(sbig.begin(), Shape{B, H, Tcap, groups}, bfloat16);
  array bbig_a(bbig.begin(), Shape{B, H, Tcap, groups}, bfloat16);
  check("padded-slice",
        expand_dims(
            slice(wbig_a, {0, 0, 0, 0}, {B, H, T, words}, stream),
            2,
            stream),
        expand_dims(
            slice(sbig_a, {0, 0, 0, 0}, {B, H, T, groups}, stream),
            2,
            stream),
        expand_dims(
            slice(bbig_a, {0, 0, 0, 0}, {B, H, T, groups}, stream),
            2,
            stream),
        ref);
  // Materialized equal leading dims: a genuinely batched weight where
  // every repeat row carries distinct data; the reference is the
  // flat-batch 3-D call pairing (b,h,r) with w (b,h,r).
  std::vector<float> wv2(static_cast<size_t>(B) * H * R * T * K);
  for (auto& v : wv2) {
    v = dist(gen);
  }
  HostQuantizedWeights host2 =
      host_affine_quantize(wv2, B * H * R * T, K, group_size, bits);
  array w5m(host2.words.begin(), Shape{B, H, R, T, words}, uint32);
  array s5m(host2.scales.begin(), Shape{B, H, R, T, groups}, bfloat16);
  array b5m(host2.biases.begin(), Shape{B, H, R, T, groups}, bfloat16);
  array xf(xv.begin(), Shape{B * H * R, L, K}, bfloat16);
  array w3m(host2.words.begin(), Shape{B * H * R, T, words}, uint32);
  array s3m(host2.scales.begin(), Shape{B * H * R, T, groups}, bfloat16);
  array b3m(host2.biases.begin(), Shape{B * H * R, T, groups}, bfloat16);
  array out_ref2 = quantized_matmul(
      xf, w3m, s3m, b3m, true, group_size, bits, "affine", std::nullopt, stream);
  check("materialized", w5m, s5m, b5m, readback_f32(stream, out_ref2));

  // Negative pins: layouts the flatten must refuse rather than
  // silently misinterpret.
  auto check_fail = [&](const char* name,
                       const array& x,
                       const array& w5,
                       const array& s5,
                       const array& b5) {
    INFO(name);
    array out = quantized_matmul(
        x, w5, s5, b5, true, group_size, bits, "affine", std::nullopt, stream);
    CHECK_FALSE(evaluation_error(out).empty());
  };
  // A non-C-order x (transposed leading axes) fails the C-order scan.
  check_fail(
      "non-c-order x",
      transpose(x5, {0, 2, 1, 3, 4}, stream),
      broadcast_to(
          expand_dims(w4, 1, stream), Shape{B, R, H, T, words}, stream),
      broadcast_to(
          expand_dims(s4, 1, stream), Shape{B, R, H, T, groups}, stream),
      broadcast_to(
          expand_dims(b4, 1, stream), Shape{B, R, H, T, groups}, stream));
  // A broadcast axis behind a shared batch axis would reorder memory;
  // folds are only allowed in the inner contiguous run.
  check_fail(
      "broadcast outside inner run",
      x5,
      broadcast_to(
          slice(w5m, {0, 0, 0, 0, 0}, {B, 1, R, T, words}, stream),
          Shape{B, H, R, T, words},
          stream),
      broadcast_to(
          slice(s5m, {0, 0, 0, 0, 0}, {B, 1, R, T, groups}, stream),
          Shape{B, H, R, T, groups},
          stream),
      broadcast_to(
          slice(b5m, {0, 0, 0, 0, 0}, {B, 1, R, T, groups}, stream),
          Shape{B, H, R, T, groups},
          stream));
}

TEST_CASE("batched quantized_matmul is bit-identical per batch row alone") {
  if (!compute_available()) {
    return;
  }
  const auto& caps = omarchy::device(0).capabilities();
  bool coopmat =
      caps.cooperative_matrix_f32_8 && caps.subgroup_size == 32u;
  if (!coopmat) {
    skip("no cooperative_matrix_f32_8; batched prefill takes the tile route");
    return;
  }
  Stream stream = gpu_stream();
  std::mt19937 gen(409);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

  int k = 2048;
  int n = 2048;
  int group_size = 64;
  int bits = 4;
  int groups = k / group_size;
  int pack = 32 / bits;
  int words_per_row = k / pack;
  std::vector<float> matrix(static_cast<size_t>(n) * k);
  for (auto& v : matrix) {
    v = dist(gen);
  }
  HostQuantizedWeights host = host_affine_quantize(matrix, n, k, group_size, bits);
  std::vector<float> scales_rt = round_trip(stream, host.scales, bfloat16);
  std::vector<float> biases_rt = round_trip(stream, host.biases, bfloat16);
  array w_words(host.words.begin(), Shape{n, words_per_row}, uint32);
  array scales(scales_rt.begin(), Shape{n, groups}, bfloat16);
  array biases(biases_rt.begin(), Shape{n, groups}, bfloat16);

  for (int batch : {2, 5}) {
    // m = 2..4 is out: a lone [m, K] call takes the small-row word kernel
    // (single-row chain), while a batched call takes the cooperative tile.
    // The two sum in a different order, so their bits differ by design.
    for (int m : {1, 17, 64}) {
      CAPTURE(batch);
      CAPTURE(m);
      std::vector<float> x_flat(static_cast<size_t>(batch) * m * k);
      for (auto& v : x_flat) {
        v = dist(gen);
      }
      std::vector<float> x_rt = round_trip(stream, x_flat, bfloat16);
      array x(x_rt.begin(), Shape{batch, m, k}, bfloat16);
      array full = quantized_matmul(
          x, w_words, scales, biases, true, group_size, bits, "affine", std::nullopt,
          stream);
      REQUIRE(evaluation_error(full).empty());
      std::vector<float> full_bits = readback_f32(stream, full);
      if (batch == 2 && m == 64) {
        // The batched prefill must take a cooperative tile kernel, not
        // the register-blocked tile. Pin the dispatch the way the
        // q4g32 case does: a gate regression to the tile route leaves
        // none of these in the trace and fails here.
        using K = omarchy::ComputeKernel;
        // Every bf16 prefill coopmat build, so the pin fails only if
        // no coopmat kernel runs at all (the device picks the variant).
        const std::vector<K> batched_coopmat{
            K::QmmPrefillCoopmatBF16,
            K::QmmPrefillCoopmatM16BF16,
            K::QmmPrefillCoopmatBF16X32,
            K::QmmPrefillCoopmatM16BF16X32,
            K::QmmPrefillCoopmatBF16X32FullN,
            K::QmmPrefillCoopmatM16BF16X32FullN,
            K::QmmPrefillCoopmatM16BF16X32FullNLdsPad,
            K::QmmPrefillCoopmatM16BF16X32FullNChunk,
            K::QmmPrefillCoopmatM16BF16X32FullNChunkPad,
            K::QmmPrefillCoopmatBF16X32FullNRasterSwap,
            K::QmmPrefillCoopmatBF16X32FullNRasterG2,
            K::QmmPrefillCoopmatBF16X32FullNRasterG4,
            K::QmmPrefillCoopmatBF16X32FullNRasterG8,
            K::QmmPrefillCoopmatBF16X32FullNTwoN,
            K::QmmPrefillCoopmatBF16X32FullNChunk,
            K::QmmPrefillCoopmatBF16X32FullNLdsPad,
            K::QmmPrefillCoopmatBF16X32FullNChunkPad,
            K::QmmPrefillCoopmatBF16Xbf16FullN,
            K::QmmPrefillCoopmatM16BF16Xbf16FullN,
            K::QmmPrefillCoopmatBF16Xbf16FullNQ4G32,
            K::QmmPrefillCoopmatM16BF16Xbf16FullNQ4G32};
        std::fflush(stderr);
        int saved = ::dup(::fileno(stderr));
        FILE* cap = std::fopen("/tmp/qmm_batch_route_cap.log", "w");
        REQUIRE_MESSAGE(cap != nullptr, "route capture open failed");
        ::dup2(::fileno(cap), ::fileno(stderr));
        setenv("MLX_OMARCHY_TRACE_DISPATCH", "1", 1);
        array pin_out = quantized_matmul(
            x, w_words, scales, biases, true, group_size, bits,
            "affine", std::nullopt, stream);
        pin_out.eval();
        omarchy::get_command_encoder(stream).synchronize();
        std::fflush(stderr);
        ::dup2(saved, ::fileno(stderr));
        ::close(saved);
        std::fclose(cap);
        unsetenv("MLX_OMARCHY_TRACE_DISPATCH");
        std::ifstream pin_in("/tmp/qmm_batch_route_cap.log");
        std::string pin_trace(
            (std::istreambuf_iterator<char>(pin_in)),
            std::istreambuf_iterator<char>());
        bool dispatched_coopmat = false;
        for (auto kernel : batched_coopmat) {
          if (pin_trace.find("[rtmod] DISPATCH kernel=" +
                  std::to_string(static_cast<uint32_t>(kernel)) + " ") !=
              std::string::npos) {
            dispatched_coopmat = true;
            break;
          }
        }
        CHECK_MESSAGE(dispatched_coopmat,
            "batched bf16 qmm prefill did not take a coopmat kernel");
      }
      for (int b = 0; b < batch; ++b) {
        std::vector<float> x_one(
            x_rt.begin() + static_cast<ptrdiff_t>(b) * m * k,
            x_rt.begin() + static_cast<ptrdiff_t>(b + 1) * m * k);
        array x1(x_one.begin(), Shape{1, m, k}, bfloat16);
        array alone = quantized_matmul(
            x1, w_words, scales, biases, true, group_size, bits, "affine", std::nullopt,
            stream);
        REQUIRE(evaluation_error(alone).empty());
        std::vector<float> alone_bits = readback_f32(stream, alone);
        REQUIRE_EQ(full_bits.size(),
            static_cast<size_t>(batch) * m * n);
        REQUIRE_EQ(alone_bits.size(), static_cast<size_t>(m) * n);
        size_t row_bytes = static_cast<size_t>(m) * n * sizeof(float);
        bool equal = std::memcmp(
            full_bits.data() + static_cast<size_t>(b) * m * n,
            alone_bits.data(),
            row_bytes) == 0;
        INFO("batch=", b, " rows differ from the alone run");
        CHECK(equal);
      }
    }
  }
}

// w7Q review: the batched-prefill pins must prove WHICH compiled build
// ran, not only that some coopmat kernel was numerically right. The
// dispatch trace ("[rtmod] DISPATCH kernel=<id>", ids = the
// ComputeKernel enum) is captured around one call and matched against
// the named enum member, so a route silently drifting to another build
// fails here instead of quietly covering a different shader site.
// Sites covered: qmm_tile's X_F32 x_slice (M16 FullN and 32-row
// FullN builds) and qmm_tile_two's (the TwoN build, which only
// dispatches under MLX_OMARCHY_QMM_TWON=1 with N % 64 == 0).
// qmm_tile_two correctness is asserted against the f64 host
// reference, so this case fails-before on the unfixed shader.
TEST_CASE("coopmat prefill dispatch pins M16, 32-row and TwoN builds") {
  if (!compute_available()) {
    return;
  }
  const auto& caps = omarchy::device(0).capabilities();
  bool coopmat =
      caps.cooperative_matrix_f32_8 && caps.subgroup_size == 32u;
  if (!coopmat) {
    skip("no cooperative_matrix_f32_8; dispatch pins need the coopmat route");
    return;
  }
  Stream stream = gpu_stream();
  std::mt19937 gen(614);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

  int k = 2048;
  int group_size = 64;
  int bits = 4;
  int groups = k / group_size;
  int words_per_row = k / 8;
  std::vector<float> w_matrix_2048(static_cast<size_t>(2048) * k);
  for (auto& v : w_matrix_2048) {
    v = dist(gen);
  }
  std::vector<float> w_matrix_256(static_cast<size_t>(256) * k);
  for (auto& v : w_matrix_256) {
    v = dist(gen);
  }
  HostQuantizedWeights host_2048 =
      host_affine_quantize(w_matrix_2048, 2048, k, group_size, bits);
  HostQuantizedWeights host_256 =
      host_affine_quantize(w_matrix_256, 256, k, group_size, bits);
  std::vector<float> scales_rt = round_trip(stream, host_2048.scales, bfloat16);
  std::vector<float> biases_rt =
      round_trip(stream, host_2048.biases, bfloat16);
  std::vector<float> scales_rt_256 =
      round_trip(stream, host_256.scales, bfloat16);
  std::vector<float> biases_rt_256 =
      round_trip(stream, host_256.biases, bfloat16);

  auto captured = [&](const std::function<void()>& call) {
    std::fflush(stderr);
    int saved = ::dup(::fileno(stderr));
    FILE* cap = std::fopen("/tmp/qmm_dispatch_cap.log", "w");
    REQUIRE(cap != nullptr);
    ::dup2(::fileno(cap), ::fileno(stderr));
    setenv("MLX_OMARCHY_TRACE_DISPATCH", "1", 1);
    call();
    omarchy::get_command_encoder(stream).synchronize();
    std::fflush(stderr);
    ::dup2(saved, ::fileno(stderr));
    ::close(saved);
    std::fclose(cap);
    unsetenv("MLX_OMARCHY_TRACE_DISPATCH");
    std::ifstream in("/tmp/qmm_dispatch_cap.log");
    std::string text((std::istreambuf_iterator<char>(in)),
        std::istreambuf_iterator<char>());
    return text;
  };
  auto dispatches = [](const std::string& text,
                           uint32_t kernel_id) {
    return text.find("[rtmod] DISPATCH kernel=" +
                     std::to_string(kernel_id) + " ") !=
        std::string::npos;
  };
  auto seen_kernels = [](const std::string& text) {
    std::string ids;
    for (size_t pos = text.find("kernel=");
        pos != std::string::npos;
        pos = text.find("kernel=", pos + 1)) {
      size_t begin = pos + 7;
      size_t end = text.find_first_not_of("0123456789", begin);
      ids += text.substr(begin, end - begin) + " ";
    }
    return ids;
  };
  auto kernel_of = [](omarchy::ComputeKernel kernel) {
    return static_cast<uint32_t>(kernel);
  };

  struct Pin {
    int m, n;
    const char* env_name;
    const char* env_value;
    const char* env_name2;
    const char* env_value2;
    omarchy::ComputeKernel expected;
    const char* label;
  };
  // The M16 full-n route defaults to the LDS-padded build on G14C and to the
  // plain build elsewhere (primitives.cpp, default_pad). Every pin of an
  // X_F32 direct-load build also sets MLX_OMARCHY_QMM_XBF16=0: unset routes
  // the staged Xbf16 build, which out-scopes the twin envs.
  const bool g14c = caps.device_name.find("G14C") != std::string::npos;
  // rows64/128 staged picks: the expected twin is whatever this part's
  // pick table produces (SG4 K64 on G13C/G14C, SG4 K32 on G13G, M64
  // non-SG4 on G16S). The pins stay skipped where the occupancy floor
  // or the shared budget keeps the 32-row route.
  const bool allow64_staged = omarchy::qmm_prefill_allow_rows64(true, true);
  const uint32_t rows_at_256 = omarchy::coopmat_tile_rows(
      256u, 64u, caps, allow64_staged);
  const uint32_t rows_at_1024 = omarchy::coopmat_tile_rows(
      1024u, 64u, caps, allow64_staged);
  const bool stage_sg4 = omarchy::qmm_coopmat_sg4_requested(caps);
  const uint32_t stage_step_at_256 = omarchy::qmm_coopmat_stepk_requested(
      caps, rows_at_256, stage_sg4);
  std::vector<Pin> pins{
      {16, 256, "MLX_OMARCHY_QMM_XBF16", "0", nullptr, nullptr,
          g14c ? omarchy::ComputeKernel::QmmPrefillCoopmatM16BF16X32FullNLdsPad
               : omarchy::ComputeKernel::QmmPrefillCoopmatM16BF16X32FullN,
          g14c ? "M16FullNLdsPad" : "M16FullN"},
      {128, 2048, "MLX_OMARCHY_QMM_NO_RASTER", "1",
          "MLX_OMARCHY_QMM_XBF16", "0",
          omarchy::ComputeKernel::QmmPrefillCoopmatBF16X32FullN,
          "X32FullN"},
      {128, 2048, "MLX_OMARCHY_QMM_TWON", "1",
          "MLX_OMARCHY_QMM_XBF16", "0",
          omarchy::ComputeKernel::QmmPrefillCoopmatBF16X32FullNTwoN,
          "TwoN"},
      {16, 256, "MLX_OMARCHY_QMM_XBF16", "1", nullptr, nullptr,
          omarchy::ComputeKernel::QmmPrefillCoopmatM16BF16Xbf16FullN,
          "M16Xbf16FullN"},
  };
  if (rows_at_256 == 64u) {
    pins.push_back({256, 2048, "MLX_OMARCHY_QMM_XBF16", "1",
        nullptr, nullptr,
        omarchy::qmm_g4_pad_staged_kernel(
            64u, stage_sg4, stage_step_at_256),
        "Rows64Xbf16"});
    // Control: the same pick widened when the staged route is off.
    // m=256 is a full 64-row tile, so the X_F32 arm is the FullM
    // build where one exists.
    pins.push_back({256, 2048, "MLX_OMARCHY_QMM_XBF16", "0",
        nullptr, nullptr,
        omarchy::qmm_load_ahead_kernel(
            caps.device_name,
            omarchy::qmm_g4_pad_ratio_kernel(
                64u, stage_sg4, stage_step_at_256, false, true, false,
                false)),
        "Rows64Widened"});
  }
  if (rows_at_1024 == 128u) {
    // Default keeps the X_F32 SG8 K64 route (m=1024 is a full tile,
    // n1 needs matrix_k >= 8192); an explicit =1 admits the SG8-K32
    // staged probe.
    pins.push_back({1024, 2048, "MLX_OMARCHY_QMM_XBF16", "0",
        nullptr, nullptr,
        omarchy::qmm_load_ahead_kernel(
            caps.device_name,
            omarchy::qmm_g4_pad_ratio_kernel(
                128u, stage_sg4, 64u, false, true, false, false)),
        "Rows128Widened"});
    pins.push_back({1024, 2048, "MLX_OMARCHY_QMM_XBF16", "1",
        nullptr, nullptr,
        omarchy::ComputeKernel::
            QmmPrefillCoopmatSG8BF16Xbf16FullNLdsPadK32,
        "Rows128Xbf16Probe"});
  }

  for (const auto& pin : pins) {
    CAPTURE(pin.label);
    HostQuantizedWeights& host = pin.n == 256 ? host_256 : host_2048;
    std::vector<float>& scales_use = pin.n == 256 ? scales_rt_256 : scales_rt;
    std::vector<float>& biases_use = pin.n == 256 ? biases_rt_256 : biases_rt;
    std::vector<float> x_flat(static_cast<size_t>(2) * pin.m * k);
    for (auto& v : x_flat) {
      v = dist(gen);
    }
    std::vector<float> x_rt = round_trip(stream, x_flat, bfloat16);
    array x(x_rt.begin(), Shape{2, pin.m, k}, bfloat16);
    array w_words(host.words.begin(), Shape{pin.n, words_per_row}, uint32);
    array scales(scales_use.begin(), Shape{pin.n, groups}, bfloat16);
    array biases(biases_use.begin(), Shape{pin.n, groups}, bfloat16);

    const char* old_env = pin.env_name != nullptr
        ? std::getenv(pin.env_name) : nullptr;
    std::string saved_env = old_env != nullptr ? old_env : "";
    if (pin.env_name != nullptr) {
      setenv(pin.env_name, pin.env_value, 1);
    }
    const char* old_env2 = pin.env_name2 != nullptr
        ? std::getenv(pin.env_name2) : nullptr;
    std::string saved_env2 = old_env2 != nullptr ? old_env2 : "";
    if (pin.env_name2 != nullptr) {
      setenv(pin.env_name2, pin.env_value2, 1);
    }
    std::optional<array> out_holder;
    std::string trace = captured([&] {
      out_holder = quantized_matmul(
          x, w_words, scales, biases, true, group_size, bits, "affine", std::nullopt,
          stream);
      out_holder->eval();
    });
    if (pin.env_name != nullptr) {
      if (old_env != nullptr) {
        setenv(pin.env_name, saved_env.c_str(), 1);
      } else {
        unsetenv(pin.env_name);
      }
    }
    if (pin.env_name2 != nullptr) {
      if (old_env2 != nullptr) {
        setenv(pin.env_name2, saved_env2.c_str(), 1);
      } else {
        unsetenv(pin.env_name2);
      }
    }
    uint32_t expected_id = kernel_of(pin.expected);
    bool hit = dispatches(trace, expected_id);
    INFO("pin=", pin.label, " expected kernel id ", expected_id,
        " seen ids: ", seen_kernels(trace));
    CHECK(hit);

    if (std::string(pin.label).find("Xbf16") != std::string::npos) {
      EnvGuard xbf16_guard("MLX_OMARCHY_QMM_XBF16");
      // The staged-x build must be bit-identical to the widened
      // direct-load route: same call with the staged route killed,
      // then a full readback compare of the bf16 output words.
      REQUIRE(evaluation_error(*out_holder).empty());
      setenv("MLX_OMARCHY_QMM_XBF16", "0", 1);
      array widened = quantized_matmul(
          x, w_words, scales, biases, true, group_size, bits, "affine", std::nullopt,
          stream);
      widened.eval();
      std::vector<float> a_bits = readback_f32(stream, *out_holder);
      std::vector<float> w_bits = readback_f32(stream, widened);
      REQUIRE_EQ(a_bits.size(), w_bits.size());
      CHECK(std::memcmp(a_bits.data(), w_bits.data(),
            a_bits.size() * sizeof(float)) == 0);
      // And the trace must not carry a CastBF16F32 dispatch.
      CHECK(!dispatches(trace,
            kernel_of(omarchy::ComputeKernel::CastBF16F32)));
    }

    if (std::string(pin.label) == "TwoN") {
      // The TwoN build owns the qmm_tile_two x_slice site: its batched
      // rows must also be numerically right, so this pin fails-before
      // on the unfixed shader.
      REQUIRE(evaluation_error(*out_holder).empty());
      std::vector<float> device_result = readback_f32(stream, *out_holder);
      std::vector<std::vector<float>> expected_batches;
      double m_max_ref = 0.0;
      for (int b = 0; b < 2; ++b) {
        std::vector<float> x_batch(
            x_rt.begin() + static_cast<ptrdiff_t>(b) * pin.m * k,
            x_rt.begin() + static_cast<ptrdiff_t>(b + 1) * pin.m * k);
        expected_batches.push_back(host_quantized_matmul(
            host, x_batch, pin.m, pin.n, k, group_size, bits));
        for (float v : expected_batches.back()) {
          m_max_ref = std::max(m_max_ref,
              static_cast<double>(std::fabs(v)));
        }
      }
      double m_max = std::max(m_max_ref * 2.0, 50.0);
      double bound = k * m_max * std::ldexp(1.0, -23) +
          m_max * std::ldexp(1.0, -8);
      for (int b = 0; b < 2; ++b) {
        double max_diff = 0.0;
        for (int i = 0; i < pin.m * pin.n; ++i) {
          max_diff = std::max(max_diff,
              std::fabs(static_cast<double>(
                            device_result[static_cast<size_t>(b) *
                                    pin.m * pin.n +
                                i]) -
                  expected_batches[b][i]));
        }
        INFO("TwoN batch=", b, " diff=", max_diff, " bound=", bound);
        CHECK(max_diff <= bound);
      }
    }
  }
}

// Q8 staged-x twins (w80): bits_==8 coopmat prefills bind bf16 x
// directly through the xbf16 builds instead of paying a CastBF16F32
// widen + f32 buffer. One pin per group size asserts the named kernel
// id; each staged output must be bit-identical to the widened route
// (MLX_OMARCHY_QMM_XBF16=0) and its trace carry no CastBF16F32.
TEST_CASE("coopmat prefill Q8 dispatch pins the staged xbf16 builds") {
  if (!compute_available()) {
    return;
  }
  const auto& caps = omarchy::device(0).capabilities();
  bool coopmat =
      caps.cooperative_matrix_f32_8 && caps.subgroup_size == 32u;
  if (!coopmat) {
    skip("no cooperative_matrix_f32_8; dispatch pins need the coopmat route");
    return;
  }
  Stream stream = gpu_stream();
  std::mt19937 gen(271);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

  int k = 2048;
  int bits = 8;
  int n = 256;
  std::vector<float> w_matrix(static_cast<size_t>(n) * k);
  for (auto& v : w_matrix) {
    v = dist(gen);
  }
  const std::string cap_path =
      "/tmp/qmm_dispatch_cap_" + std::to_string(::getpid()) + ".log";
  auto captured = [&](const std::function<void()>& call) {
    std::fflush(stderr);
    int saved = ::dup(::fileno(stderr));
    FILE* cap = std::fopen(cap_path.c_str(), "w");
    REQUIRE(cap != nullptr);
    ::dup2(::fileno(cap), ::fileno(stderr));
    setenv("MLX_OMARCHY_TRACE_DISPATCH", "1", 1);
    call();
    omarchy::get_command_encoder(stream).synchronize();
    std::fflush(stderr);
    ::dup2(saved, ::fileno(stderr));
    ::close(saved);
    std::fclose(cap);
    unsetenv("MLX_OMARCHY_TRACE_DISPATCH");
    std::ifstream in(cap_path);
    std::string text((std::istreambuf_iterator<char>(in)),
        std::istreambuf_iterator<char>());
    return text;
  };
  auto dispatches = [](const std::string& text, uint32_t kernel_id) {
    return text.find("[rtmod] DISPATCH kernel=" +
                     std::to_string(kernel_id) + " ") !=
        std::string::npos;
  };

  struct Pin {
    int m, n, group_size;
    omarchy::ComputeKernel expected;
    const char* label;
  };
  using K = omarchy::ComputeKernel;
  const Pin pins[] = {
      {16, 256, 64, K::QmmPrefillCoopmatM16BF16Xbf16FullNQ8G64, "Q8G64"},
      {16, 256, 32, K::QmmPrefillCoopmatM16BF16Xbf16FullNQ8G32, "Q8G32"},
      {16, 256, 128, K::QmmPrefillCoopmatM16BF16Xbf16FullNQ8G128,
          "Q8G128"},
      {32, 256, 64, K::QmmPrefillCoopmatBF16Xbf16FullNQ8G64,
          "Q8G64-32row"},
      {16, 104, 128, K::QmmPrefillCoopmatM16BF16Xbf16Q8G128,
          "Q8G128-nonFullN"},
      {32, 104, 32, K::QmmPrefillCoopmatBF16Xbf16Q8G32,
          "Q8G32-nonFullN-32row"},
  };
  for (const auto& pin : pins) {
    CAPTURE(pin.label);
    HostQuantizedWeights host =
        host_affine_quantize(w_matrix, pin.n, k, pin.group_size, bits);
    std::vector<float> scales_rt =
        round_trip(stream, host.scales, bfloat16);
    std::vector<float> biases_rt =
        round_trip(stream, host.biases, bfloat16);
    int words_per_row = k * bits / 32;
    int groups = k / pin.group_size;
    std::vector<float> x_flat(static_cast<size_t>(pin.m) * k);
    for (auto& v : x_flat) {
      v = dist(gen);
    }
    std::vector<float> x_rt = round_trip(stream, x_flat, bfloat16);
    array x(x_rt.begin(), Shape{pin.m, k}, bfloat16);
    array w_words(host.words.begin(), Shape{pin.n, words_per_row}, uint32);
    array scales(scales_rt.begin(), Shape{pin.n, groups}, bfloat16);
    array biases(biases_rt.begin(), Shape{pin.n, groups}, bfloat16);

    EnvGuard xbf16_guard("MLX_OMARCHY_QMM_XBF16");
    setenv("MLX_OMARCHY_QMM_XBF16", "1", 1);
    std::optional<array> staged;
    std::string trace = captured([&] {
      staged = quantized_matmul(
          x, w_words, scales, biases, true, pin.group_size, bits,
          "affine", std::nullopt, stream);
      staged->eval();
    });
    REQUIRE(evaluation_error(*staged).empty());
    uint32_t expected_id = static_cast<uint32_t>(pin.expected);
    INFO("pin=", pin.label, " expected kernel id ", expected_id);
    CHECK(dispatches(trace, expected_id));
    CHECK(!dispatches(trace,
        static_cast<uint32_t>(omarchy::ComputeKernel::CastBF16F32)));

    setenv("MLX_OMARCHY_QMM_XBF16", "0", 1);
    array widened = quantized_matmul(
        x, w_words, scales, biases, true, pin.group_size, bits,
        "affine", std::nullopt, stream);
    widened.eval();
    std::vector<float> a_bits = readback_f32(stream, *staged);
    std::vector<float> w_bits = readback_f32(stream, widened);
    REQUIRE_EQ(a_bits.size(), w_bits.size());
    CHECK(std::memcmp(a_bits.data(), w_bits.data(),
          a_bits.size() * sizeof(float)) == 0);
  }
}

// CMAT16 default tile (DEC-20 follow-up): the NVIDIA-class route
// dispatches the measured 128-row SG8 STEP_K=32 build by default (PR
// #1313 on an RTX 5060 Ti: 2.04 ms vs 2.72 ms for the shipped 32-row
// K16 kernel, about 1.25-1.33x, ~244k vs ~190k tok/s). The pin
// asserts the named kernel id and its 128-row grid, then the
// double-precision host bound. The variant bit-equality itself was
// pinned on hardware in PR #1313; the shipped 32-row kernel stays
// reachable only through the capability fallback, which this host
// does not take. Hosts without the route skip: under a simulated
// nvidia-c16-coopmat profile the case also skips unless the runtime
// hardware itself advertises the shape (require_backed would refuse
// the dispatch by name).
TEST_CASE("cmat16 prefill default dispatches the 128-row K32 tile") {
  if (!compute_available()) {
    return;
  }
  const auto& caps = omarchy::device(0).capabilities();
  const auto& hw_caps = omarchy::device(0).hardware_capabilities();
  const bool c16_route =
      caps.cooperative_matrix_bf16 && caps.subgroup_size == 32u &&
      omarchy::cooperative_matrix_advertises(
          caps.cooperative_matrix_shapes,
          omarchy::qmm_prefill_coopmat_shape_f16x16()) &&
      !omarchy::cooperative_matrix_advertises(
          caps.cooperative_matrix_shapes,
          omarchy::qmm_prefill_coopmat_shape()) &&
      // The default tile is the 256-lane SG8 build; its STEP_K=32
      // staging needs 12288 shared bytes.
      caps.max_compute_work_group_invocations >= 256u &&
      caps.max_compute_work_group_size[0] >= 256u &&
      omarchy::qmm_cmat16_shared_bytes(128u, 32u) <=
          caps.max_compute_shared_memory_size &&
      // Under a capability-simulation profile, dispatch is reachable
      // only where the runtime hardware also backs the shape.
      (!caps.simulated ||
       omarchy::cooperative_matrix_advertises(
           hw_caps.cooperative_matrix_shapes,
           omarchy::qmm_prefill_coopmat_shape_f16x16()));
  if (!c16_route) {
    skip("no backed CMAT16 prefill route; the default-tile pin needs "
         "the NVIDIA-class coopmat list");
    return;
  }
  Stream stream = gpu_stream();
  std::mt19937 gen(77);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

  // m = 200 tails the 128-row tile (one full tile plus a 72-row
  // remainder); n = 64 gives two column tiles; k = 256 is four 64-wide
  // groups.
  const int m = 200;
  const int n = 64;
  const int k = 256;
  const int group_size = 64;
  const int bits = 4;
  const int groups = k / group_size;
  const int words_per_row = k / 8;
  std::vector<float> matrix(static_cast<size_t>(n) * k);
  for (auto& v : matrix) {
    v = dist(gen);
  }
  HostQuantizedWeights host =
      host_affine_quantize(matrix, n, k, group_size, bits);
  std::vector<float> scales_rt = round_trip(stream, host.scales, bfloat16);
  std::vector<float> biases_rt = round_trip(stream, host.biases, bfloat16);
  std::vector<float> x_flat(static_cast<size_t>(m) * k);
  for (auto& v : x_flat) {
    v = dist(gen);
  }
  std::vector<float> x_rt = round_trip(stream, x_flat, bfloat16);
  array x(x_rt.begin(), Shape{m, k}, bfloat16);
  array w_words(host.words.begin(), Shape{n, words_per_row}, uint32);
  array scales(scales_rt.begin(), Shape{n, groups}, bfloat16);
  array biases(biases_rt.begin(), Shape{n, groups}, bfloat16);

  auto captured = [&](const std::function<void()>& call) {
    std::fflush(stderr);
    int saved = ::dup(::fileno(stderr));
    FILE* cap = std::fopen("/tmp/qmm_cmat16_dispatch_cap.log", "w");
    REQUIRE(cap != nullptr);
    ::dup2(::fileno(cap), ::fileno(stderr));
    setenv("MLX_OMARCHY_TRACE_DISPATCH", "1", 1);
    call();
    omarchy::get_command_encoder(stream).synchronize();
    std::fflush(stderr);
    ::dup2(saved, ::fileno(stderr));
    ::close(saved);
    std::fclose(cap);
    unsetenv("MLX_OMARCHY_TRACE_DISPATCH");
    std::ifstream in("/tmp/qmm_cmat16_dispatch_cap.log");
    return std::string(
        (std::istreambuf_iterator<char>(in)),
        std::istreambuf_iterator<char>());
  };
  // The dispatch trace names the kernel id and its grid; the default
  // 128-row tile steps m=200 into two row groups (gy=2) and n=64 into
  // two column tiles (gx=2).
  auto kernel_line = [](const std::string& text, uint32_t kernel_id) {
    const size_t at = text.find(
        "[rtmod] DISPATCH kernel=" + std::to_string(kernel_id) + " ");
    return at == std::string::npos
        ? std::string()
        : text.substr(at, text.find('\n', at) - at);
  };

  // Pin a clean selector env: a leaked TILEN/STEPK pick must not
  // contaminate the default leg, and the guards restore the caller's
  // state on scope exit.
  EnvGuard tilen_env("MLX_OMARCHY_QMM_CMAT16_TILEN");
  EnvGuard stepk_env("MLX_OMARCHY_QMM_CMAT16_STEPK");
  unsetenv("MLX_OMARCHY_QMM_CMAT16_TILEN");
  unsetenv("MLX_OMARCHY_QMM_CMAT16_STEPK");

  // The default leg's kernel is whatever this device's tile pick is:
  // N64 on RDNA4 (GFX120x), N32 elsewhere — the dispatch reads the
  // same device_name the test does — mirrored with its fallbacks
  // (N64 only exists for M128K32; a too-small shared budget drops the
  // arm to the shipped 32-row K16 tile).
  uint32_t leg_rows = 128u;
  uint32_t leg_step_k = 32u;
  uint32_t leg_tile_n =
      omarchy::qmm_cmat16_tilen_requested(hw_caps.device_name);
  if (leg_tile_n == 64u && (leg_rows != 128u || leg_step_k != 32u)) {
    leg_tile_n = 32u;
  }
  if (omarchy::qmm_cmat16_shared_bytes(leg_rows, leg_step_k, leg_tile_n) >
      caps.max_compute_shared_memory_size) {
    leg_rows = 32u;
    leg_step_k = 16u;
    leg_tile_n = 32u;
  }
  const uint32_t expected_id = static_cast<uint32_t>(
      omarchy::qmm_cmat16_kernel(leg_rows, leg_step_k, leg_tile_n));
  std::optional<array> out_holder;
  std::string trace = captured([&] {
    out_holder = quantized_matmul(
        x, w_words, scales, biases, true, group_size, bits, "affine", std::nullopt,
        stream);
    out_holder->eval();
  });
  const std::string line = kernel_line(trace, expected_id);
  INFO("expected kernel id ", expected_id, " trace:\n", trace);
  REQUIRE(!line.empty());
  INFO("kernel line: ", line);
  CHECK(line.find(leg_rows == 128u ? "gy=2 " : "gy=7 ") !=
        std::string::npos);
  REQUIRE(evaluation_error(*out_holder).empty());
  std::vector<float> got = readback_f32(stream, *out_holder);

  // Double-precision host reference with the suite's bound derivation
  // (one f32 chain rounding per k element plus one bf16 storage
  // rounding per element): the variant bit-equality itself was pinned
  // on hardware in PR #1313; the shipped 32-row kernel stays reachable
  // only through the capability fallback, which this host does not
  // take.
  HostQuantizedWeights rounded = host;
  rounded.scales = scales_rt;
  rounded.biases = biases_rt;
  const std::vector<float> expected =
      host_quantized_matmul(rounded, x_rt, m, n, k, group_size, bits);
  double m_max = 0.0;
  for (float v : expected) {
    m_max = std::max(m_max, static_cast<double>(std::fabs(v)));
  }
  m_max = std::max(m_max * 2.0, 50.0);
  const double bound = std::max(
      static_cast<double>(k) * m_max * std::ldexp(1.0, -23) +
          m_max * std::ldexp(1.0, -8),
      1e-6);
  double max_diff = 0.0;
  for (size_t i = 0; i < expected.size(); ++i) {
    max_diff = std::max(max_diff,
        std::fabs(static_cast<double>(got[i]) - expected[i]));
  }
  INFO("diff=", max_diff, " bound=", bound);
  CHECK(max_diff <= bound);

  // The TILEN=64 env pick must dispatch the N64 kernel with the halved
  // column-group count (n=64: one 64-wide tile) and produce identical
  // output bits — the widened tile never reorders an output's k chain.
  // N64 stages 16384 shared bytes (vs the 12288 the route gate
  // covers); devices that cannot stage it skip the N64 sub-legs.
  const uint32_t n64_id = static_cast<uint32_t>(
      omarchy::ComputeKernel::QmmPrefillCoopmat16BF16M128K32N64);
  const bool n64_fits =
      omarchy::qmm_cmat16_shared_bytes(128u, 32u, 64u) <=
      caps.max_compute_shared_memory_size;
  if (n64_fits) {
    setenv("MLX_OMARCHY_QMM_CMAT16_TILEN", "64", 1);
    std::optional<array> n64_holder;
    const std::string n64_trace = captured([&] {
      n64_holder = quantized_matmul(
          x, w_words, scales, biases, true, group_size, bits, "affine", std::nullopt,
          stream);
      n64_holder->eval();
    });
    unsetenv("MLX_OMARCHY_QMM_CMAT16_TILEN");
    const std::string n64_line = kernel_line(n64_trace, n64_id);
    INFO("expected kernel id ", n64_id, " trace:\n", n64_trace);
    REQUIRE(!n64_line.empty());
    INFO("kernel line: ", n64_line);
    CHECK(n64_line.find("gx=1 ") != std::string::npos);
    REQUIRE(evaluation_error(*n64_holder).empty());
    std::vector<float> got_n64 = readback_f32(stream, *n64_holder);
    REQUIRE(got_n64.size() == got.size());
    CHECK(got_n64 == got);
  }

  // Partial column tiles: n = 48 leaves 16 empty columns under N64
  // (gx=1) and a half-full second tile under N32 (gx=2). The
  // column_ok store predicates keep the edge tile exact in both
  // arms, so outputs must still be bit-identical.
  const int n_part = 48;
  std::vector<float> matrix_part(
      matrix.begin(), matrix.begin() + static_cast<size_t>(n_part) * k);
  HostQuantizedWeights host_part =
      host_affine_quantize(matrix_part, n_part, k, group_size, bits);
  std::vector<float> scales_prt = round_trip(stream, host_part.scales, bfloat16);
  std::vector<float> biases_prt = round_trip(stream, host_part.biases, bfloat16);
  array w_words_p(host_part.words.begin(), Shape{n_part, words_per_row}, uint32);
  array scales_p(scales_prt.begin(), Shape{n_part, groups}, bfloat16);
  array biases_p(biases_prt.begin(), Shape{n_part, groups}, bfloat16);

  auto run_part = [&](uint32_t kernel_id) {
    std::optional<array> holder;
    const std::string trace = captured([&] {
      holder = quantized_matmul(
          x, w_words_p, scales_p, biases_p, true, group_size, bits,
          "affine", std::nullopt, stream);
      holder->eval();
    });
    const std::string line = kernel_line(trace, kernel_id);
    INFO("expected kernel id ", kernel_id, " trace:\n", trace);
    REQUIRE(!line.empty());
    REQUIRE(evaluation_error(*holder).empty());
    return std::make_pair(line, readback_f32(stream, *holder));
  };

  // Explicit N32 pick so the partial-tile N32 leg runs the N32 arm
  // even where the device default is already 64-wide (RDNA4).
  setenv("MLX_OMARCHY_QMM_CMAT16_TILEN", "32", 1);
  const uint32_t n32_id = static_cast<uint32_t>(
      omarchy::ComputeKernel::QmmPrefillCoopmat16BF16M128K32);
  const auto [n32p_line, got_n32p] = run_part(n32_id);
  unsetenv("MLX_OMARCHY_QMM_CMAT16_TILEN");
  CHECK(n32p_line.find("gx=2 ") != std::string::npos);
  if (n64_fits) {
    setenv("MLX_OMARCHY_QMM_CMAT16_TILEN", "64", 1);
    const auto [n64p_line, got_n64p] = run_part(n64_id);
    unsetenv("MLX_OMARCHY_QMM_CMAT16_TILEN");
    CHECK(n64p_line.find("gx=1 ") != std::string::npos);
    REQUIRE(got_n64p.size() == got_n32p.size());
    CHECK(got_n64p == got_n32p);
  }

  // TILEN=64 beside a non-K32 STEP_K pick has no compiled kernel;
  // dispatch must fall back to that pick's N32 build. K64N32 stages
  // 22528 shared bytes; skip the leg where it cannot fit.
  const bool k64_fits =
      omarchy::qmm_cmat16_shared_bytes(128u, 64u, 32u) <=
      caps.max_compute_shared_memory_size;
  if (k64_fits) {
    setenv("MLX_OMARCHY_QMM_CMAT16_STEPK", "64", 1);
    setenv("MLX_OMARCHY_QMM_CMAT16_TILEN", "64", 1);
    const uint32_t k64_id = static_cast<uint32_t>(
        omarchy::ComputeKernel::QmmPrefillCoopmat16BF16M128K64);
    const auto [k64_line, got_k64] = run_part(k64_id);
    unsetenv("MLX_OMARCHY_QMM_CMAT16_STEPK");
    unsetenv("MLX_OMARCHY_QMM_CMAT16_TILEN");
    CHECK(k64_line.find("gx=2 ") != std::string::npos);
    CHECK(got_k64 == got_n32p);
  }
}

namespace {

struct QmmVecQ4WordGate {
  explicit QmmVecQ4WordGate(bool on) {
    set(on);
  }
  ~QmmVecQ4WordGate() {
    unsetenv("MLX_OMARCHY_QMM_VEC_Q4_WORD");
  }
  void set(bool on) {
    setenv("MLX_OMARCHY_QMM_VEC_Q4_WORD", on ? "1" : "0", 1);
  }
};

// Forces the PrefillQmmTile dispatch gates. Always restores every variable to
// unset, so an aborting REQUIRE cannot leak a switch into later cases.
struct QmmTileGate {
  explicit QmmTileGate(bool on, bool register_block = false) {
    set(on);
    set_register_block(register_block);
  }
  ~QmmTileGate() {
    unsetenv("MLX_OMARCHY_QMM_TILE");
    unsetenv("MLX_OMARCHY_QMM_TILE_RB");
  }
  void set(bool on) {
    setenv("MLX_OMARCHY_QMM_TILE", on ? "1" : "0", 1);
  }
  void set_register_block(bool on) {
    setenv("MLX_OMARCHY_QMM_TILE_RB", on ? "1" : "0", 1);
  }
};

} // namespace

TEST_CASE("qmm_vec packed-word candidate matches baseline and host reference") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  std::vector<Dtype> dtypes{float32};
  if (float16_available()) {
    dtypes.push_back(float16);
  }
  dtypes.push_back(bfloat16);

  auto finite_max = [](const std::vector<float>& values, double& max_abs) {
    max_abs = 0.0;
    for (float v : values) {
      if (!std::isfinite(v)) {
        return false;
      }
      max_abs = std::max(max_abs, std::fabs(static_cast<double>(v)));
    }
    return true;
  };
  auto max_diff = [](
      const std::vector<float>& lhs, const std::vector<float>& rhs) {
    double result = 0.0;
    for (size_t i = 0; i < lhs.size(); ++i) {
      result = std::max(
          result, std::fabs(static_cast<double>(lhs[i]) - rhs[i]));
    }
    return result;
  };
  auto storage_mantissa = [](Dtype dtype) {
    return dtype == float32 ? 23 : (dtype == float16 ? 10 : 7);
  };

  const std::vector<std::pair<int, int>> shapes{
      {64, 7}, {896, 9}, {4864, 37}, {8192, 7}};
  for (auto dtype : dtypes) {
    for (auto [k, n] : shapes) {
      INFO("dtype=" << dtype << " n=" << n << " k=" << k);
      std::mt19937 gen(static_cast<unsigned>(k + n * 101));
      std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
      std::vector<float> matrix(static_cast<size_t>(n) * k);
      std::vector<float> x_values(k);
      for (auto& v : matrix) v = dist(gen);
      for (auto& v : x_values) v = dist(gen);

      HostQuantizedWeights host = host_affine_quantize(matrix, n, k, 64, 4);
      HostQuantizedWeights rounded = host;
      rounded.scales = round_trip(stream, host.scales, dtype);
      rounded.biases = round_trip(stream, host.biases, dtype);
      std::vector<float> x_rt = round_trip(stream, x_values, dtype);
      std::vector<float> expected =
          host_quantized_matmul(rounded, x_rt, 1, n, k, 64, 4);

      array x(x_rt.begin(), Shape{1, k}, dtype);
      array w_words(host.words.begin(), Shape{n, k / 8}, uint32);
      array scales(rounded.scales.begin(), Shape{n, k / 64}, dtype);
      array biases(rounded.biases.begin(), Shape{n, k / 64}, dtype);

      QmmVecQ4WordGate gate(false);
      array base = quantized_matmul(
          x, w_words, scales, biases, true, 64, 4, "affine", std::nullopt, stream);
      const auto base_error = evaluation_error(base);
      REQUIRE_MESSAGE(base_error.empty(), base_error);
      std::vector<float> base_v = readback_f32(stream, base);

      gate.set(true);
      array candidate = quantized_matmul(
          x, w_words, scales, biases, true, 64, 4, "affine", std::nullopt, stream);
      const auto candidate_error = evaluation_error(candidate);
      REQUIRE_MESSAGE(candidate_error.empty(), candidate_error);
      std::vector<float> candidate_v = readback_f32(stream, candidate);

      REQUIRE_EQ(candidate_v.size(), base_v.size());
      REQUIRE_EQ(candidate_v.size(), expected.size());
      double base_max = 0.0;
      double candidate_max = 0.0;
      double host_max = 0.0;
      REQUIRE_MESSAGE(finite_max(base_v, base_max),
          "baseline qmm_vec produced a non-finite output");
      REQUIRE_MESSAGE(finite_max(candidate_v, candidate_max),
          "packed-word qmm_vec produced a non-finite output");
      REQUIRE_MESSAGE(finite_max(expected, host_max),
          "host reference produced a non-finite output");

      double magnitude =
          std::max({base_max, candidate_max, host_max, 1.0}) * 2.0;
      double f32_error = (3.0 * k / 32.0 + 32.0) * magnitude *
          std::ldexp(1.0, -23);
      double storage_error =
          magnitude * std::ldexp(1.0, -(storage_mantissa(dtype) + 1));
      double host_bound = std::max(f32_error + storage_error, 1e-6);
      double pair_bound = 2.0 * host_bound;
      double candidate_host_diff = max_diff(candidate_v, expected);
      double base_host_diff = max_diff(base_v, expected);
      double pair_diff = max_diff(candidate_v, base_v);
      INFO("candidate_host_diff=" << candidate_host_diff
           << " base_host_diff=" << base_host_diff
           << " pair_diff=" << pair_diff
           << " host_bound=" << host_bound
           << " pair_bound=" << pair_bound);
      CHECK(candidate_host_diff <= host_bound);
      CHECK(base_host_diff <= host_bound);
      CHECK(pair_diff <= pair_bound);
    }
  }

  // A row-contiguous f16 slice can start between 16-byte boundaries. The
  // packed activation view must materialize it before its uvec4 loads.
  if (float16_available()) {
    constexpr int view_k = 64;
    constexpr int view_n = 9;
    std::vector<float> matrix(static_cast<size_t>(view_n) * view_k);
    std::vector<float> x_values(view_k);
    for (size_t i = 0; i < matrix.size(); ++i) {
      matrix[i] = static_cast<float>(static_cast<int>(i % 29) - 14) * 0.03125f;
    }
    for (int i = 0; i < view_k; ++i) {
      x_values[i] = static_cast<float>((i * 7) % 23 - 11) * 0.0625f;
    }
    HostQuantizedWeights weights =
        host_affine_quantize(matrix, view_n, view_k, 64, 4);
    weights.scales = round_trip(stream, weights.scales, float16);
    weights.biases = round_trip(stream, weights.biases, float16);
    x_values = round_trip(stream, x_values, float16);
    std::vector<float> parent_values(view_k + 1, 123.0f);
    std::copy(x_values.begin(), x_values.end(), parent_values.begin() + 1);
    array parent = astype(
        array(parent_values.begin(), Shape{1, view_k + 1}, float32),
        float16,
        stream);
    array x_view = slice(parent, {0, 1}, {1, view_k + 1}, stream);
    array x_aligned(x_values.begin(), Shape{1, view_k}, float16);
    array w(
        weights.words.begin(), Shape{view_n, view_k / 8}, uint32);
    array scales(
        weights.scales.begin(), Shape{view_n, view_k / 64}, float16);
    array biases(
        weights.biases.begin(), Shape{view_n, view_k / 64}, float16);
    QmmVecQ4WordGate gate(true);
    auto aligned = readback_f32(stream, quantized_matmul(
        x_aligned, w, scales, biases, true, 64, 4, "affine", std::nullopt, stream));
    auto unaligned = readback_f32(stream, quantized_matmul(
        x_view, w, scales, biases, true, 64, 4, "affine", std::nullopt, stream));
    CHECK_EQ(unaligned, aligned);
  }

  const int k = 64;
  const int n = 9;
  std::vector<float> matrix(static_cast<size_t>(n) * k, 0.25f);
  std::vector<float> x_values(k, -0.5f);
  HostQuantizedWeights host = host_affine_quantize(matrix, n, k, 64, 8);
  array x(x_values.begin(), Shape{1, k}, float32);
  array w_words(host.words.begin(), Shape{n, k / 4}, uint32);
  array scales(host.scales.begin(), Shape{n, 1}, float32);
  array biases(host.biases.begin(), Shape{n, 1}, float32);
  QmmVecQ4WordGate gate(false);
  std::vector<float> base_v = readback_f32(stream, quantized_matmul(
      x, w_words, scales, biases, true, 64, 8, "affine", std::nullopt, stream));
  gate.set(true);
  std::vector<float> gated_v = readback_f32(stream, quantized_matmul(
      x, w_words, scales, biases, true, 64, 8, "affine", std::nullopt, stream));
  CHECK_EQ(gated_v, base_v);
}

// The group-128 word kernel must actually dispatch: with the gate on and off,
// a 4-bit group-128 transposed bf16 decode GEMV has to differ in at least one
// element, because the two kernels accumulate in a different order. Bit
// identical output means the word route is dead code.
TEST_CASE("qmm_vec group-128 word route dispatches") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const auto& caps = omarchy::device(0).capabilities();
  const bool subgroup_kernel =
      caps.subgroup_size == 32u &&
      (caps.subgroup_operations & VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT) != 0;
  if (subgroup_kernel) {
    const int k = 12288;
    const int n = 64;
    std::mt19937 gen(503128);
    std::normal_distribution<float> wdist(0.0f, 0.02f);
    std::normal_distribution<float> xdist(0.0f, 1.0f);
    std::vector<float> matrix(static_cast<size_t>(n) * k);
    for (auto& value : matrix) {
      value = wdist(gen);
    }
    HostQuantizedWeights host = host_affine_quantize(matrix, n, k, 128, 4);
    std::vector<float> x_values(k);
    for (auto& value : x_values) {
      value = xdist(gen);
    }
    array x = astype(
        array(x_values.begin(), Shape{1, k}, float32), bfloat16, stream);
    array w(host.words.begin(), Shape{n, k / 8}, uint32);
    array scales = astype(
        array(host.scales.begin(), Shape{n, k / 128}, float32),
        bfloat16,
        stream);
    array biases = astype(
        array(host.biases.begin(), Shape{n, k / 128}, float32),
        bfloat16,
        stream);
    // The two kernels can agree bit for bit at bf16 rounding, so liveness is
    // asserted through the route's own trace line, not the output bytes: with
    // MLX_OMARCHY_TRACE_QMM_VEC set, the gate-on eval must name the G128
    // kernel and the gate-off eval must not.
    auto eval_once = [&](void) {
      return readback_f32(stream, quantized_matmul(
          x, w, scales, biases, true, 128, 4, "affine", std::nullopt, stream));
    };
    auto captured_trace = [&](void) {
      std::fflush(stderr);
      int saved_stderr = dup(fileno(stderr));
      FILE* captured = std::tmpfile();
      dup2(fileno(captured), fileno(stderr));
      eval_once();
      std::fflush(stderr);
      dup2(saved_stderr, fileno(stderr));
      close(saved_stderr);
      rewind(captured);
      std::vector<char> captured_bytes;
      for (int ch; (ch = std::fgetc(captured)) != EOF;) {
        captured_bytes.push_back(static_cast<char>(ch));
      }
      std::fclose(captured);
      return std::string(captured_bytes.begin(), captured_bytes.end());
    };
    setenv("MLX_OMARCHY_TRACE_QMM_VEC", "1", 1);
    QmmVecQ4WordGate gate(false);
    std::string off_trace = captured_trace();
    gate.set(true);
    std::string on_trace = captured_trace();
    unsetenv("MLX_OMARCHY_TRACE_QMM_VEC");
    INFO("group-128 trace with the gate off: ", off_trace);
    INFO("group-128 trace with the gate on: ", on_trace);
    CHECK(
        on_trace.find("QmmVecQ4WordSubgroupBF16G128 dispatched") !=
        std::string::npos);
    CHECK(
        off_trace.find("QmmVecQ4WordSubgroupBF16G128 dispatched") ==
        std::string::npos);
  }
}

// 4-bit group 32 and 8-bit group 64/32 affine weights (transposed, f16 or
// bf16) take the multi-row word decode kernel at m == 1 and the coopmat
// prefill builds at m > 1 (QBITS/QGROUP in qmm_vec.comp and
// qmm_coopmat.comp). Decode matches the host reference and the generic
// qmm_vec kernel within qmm_vec's derived bound; prefill matches the host
// reference within the coopmat bound of the Qwen-shape test. Each case
// pins the kernel id so a gate regression back to the generic kernels
// fails here.
TEST_CASE("q4g32 and q8 affine formats take the word decode and coopmat prefill routes") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const auto& caps = omarchy::device(0).capabilities();
  const bool subgroup_ready = caps.subgroup_size == 32u &&
      (caps.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0;
  const bool coopmat =
      caps.cooperative_matrix_f32_8 && caps.subgroup_size == 32u;
  // The fp16 qmm prefill coopmat kernel is reachable only where the device
  // advertises the shape it emits (qmm_prefill_coopmat_shape, fp32xfp32 since
  // the fp16 activations are widened); bf16 output tracks the plain coopmat
  // flag.
  const bool f16_coopmat = coopmat &&
      omarchy::cooperative_matrix_advertises(
          caps.cooperative_matrix_shapes,
          omarchy::qmm_prefill_coopmat_shape());
  using K = omarchy::ComputeKernel;

  auto trace_of = [&](const std::function<void()>& call) {
    std::fflush(stderr);
    int saved = ::dup(::fileno(stderr));
    FILE* cap = std::fopen("/tmp/qmm_format_cap.log", "w");
    REQUIRE(cap != nullptr);
    ::dup2(::fileno(cap), ::fileno(stderr));
    setenv("MLX_OMARCHY_TRACE_DISPATCH", "1", 1);
    call();
    omarchy::get_command_encoder(stream).synchronize();
    std::fflush(stderr);
    ::dup2(saved, ::fileno(stderr));
    ::close(saved);
    std::fclose(cap);
    unsetenv("MLX_OMARCHY_TRACE_DISPATCH");
    std::ifstream in("/tmp/qmm_format_cap.log");
    return std::string((std::istreambuf_iterator<char>(in)),
        std::istreambuf_iterator<char>());
  };
  auto dispatched = [](const std::string& text, K kernel) {
    return text.find("[rtmod] DISPATCH kernel=" +
               std::to_string(static_cast<uint32_t>(kernel)) + " ") !=
        std::string::npos;
  };
  auto max_diff = [](
      const std::vector<float>& lhs, const std::vector<float>& rhs) {
    double result = 0.0;
    for (size_t i = 0; i < lhs.size(); ++i) {
      result = std::max(
          result, std::fabs(static_cast<double>(lhs[i]) - rhs[i]));
    }
    return result;
  };
  auto max_abs = [](const std::vector<float>& values) {
    double result = 1.0;
    for (float v : values) {
      REQUIRE(std::isfinite(v));
      result = std::max(result, std::fabs(static_cast<double>(v)));
    }
    return result;
  };

  struct Format {
    int bits, group_size;
    K decode_f16, decode_bf16;
    std::vector<K> prefill;
  };
  const std::vector<Format> formats{
      {4, 32, K::QmmVecWordSubgroupF16Q4G32, K::QmmVecWordSubgroupBF16Q4G32,
          {K::QmmPrefillCoopmatF16Q4G32, K::QmmPrefillCoopmatM16F16Q4G32,
              K::QmmPrefillCoopmatBF16X32Q4G32,
              K::QmmPrefillCoopmatM16BF16X32Q4G32,
              K::QmmPrefillCoopmatBF16X32FullNQ4G32,
              K::QmmPrefillCoopmatM16BF16X32FullNQ4G32,
              K::QmmPrefillCoopmatBF16X32FullNLdsPadQ4G32,
              K::QmmPrefillCoopmatBF16Xbf16FullNQ4G32,
              K::QmmPrefillCoopmatM16BF16Xbf16FullNQ4G32}},
      {8, 64, K::QmmVecWordSubgroupF16Q8G64, K::QmmVecWordSubgroupBF16Q8G64,
          {K::QmmPrefillCoopmatF16Q8G64, K::QmmPrefillCoopmatM16F16Q8G64,
              K::QmmPrefillCoopmatBF16X32Q8G64,
              K::QmmPrefillCoopmatM16BF16X32Q8G64,
              K::QmmPrefillCoopmatBF16X32FullNQ8G64,
              K::QmmPrefillCoopmatM16BF16X32FullNQ8G64,
              K::QmmPrefillCoopmatBF16X32FullNLdsPadQ8G64}},
      {8, 32, K::QmmVecWordSubgroupF16Q8G32, K::QmmVecWordSubgroupBF16Q8G32,
          {K::QmmPrefillCoopmatF16Q8G32, K::QmmPrefillCoopmatM16F16Q8G32,
              K::QmmPrefillCoopmatBF16X32Q8G32,
              K::QmmPrefillCoopmatM16BF16X32Q8G32,
              K::QmmPrefillCoopmatBF16X32FullNQ8G32,
              K::QmmPrefillCoopmatM16BF16X32FullNQ8G32,
              K::QmmPrefillCoopmatBF16X32FullNLdsPadQ8G32}},
  };
  std::vector<Dtype> dtypes{bfloat16};
  if (float16_available()) {
    dtypes.push_back(float16);
  }
  // k 512: the two-word qmv_fast step; k 192: the one-word step and a
  // group-32 k that is not a multiple of 128. n 264 is full-n for the
  // 8-column decode tile; n 100 clamps the last multi-row slot and leaves
  // a partial coopmat column tile. m 16 runs the 16-row coopmat
  // mapping. m 100 runs the 32-row mapping only on a device missing from
  // apple_gpu_cores; on the listed chips coopmat_tile_rows keeps these
  // grids at 16 rows, so the pins there cover M16 builds only.
  const std::vector<std::pair<int, int>> kn{{512, 264}, {192, 100}};
  unsigned seed = 4242u;
  for (const auto& f : formats) {
    for (auto dtype : dtypes) {
      for (auto [k, n] : kn) {
        const int words_per_row = k * f.bits / 32;
        const int groups_per_row = k / f.group_size;
        std::mt19937 gen(seed++);
        std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
        std::vector<float> matrix(static_cast<size_t>(n) * k);
        for (auto& v : matrix) v = dist(gen);
        HostQuantizedWeights host =
            host_affine_quantize(matrix, n, k, f.group_size, f.bits);
        host.scales = round_trip(stream, host.scales, dtype);
        host.biases = round_trip(stream, host.biases, dtype);
        array w_words(host.words.begin(), Shape{n, words_per_row}, uint32);
        array scales(host.scales.begin(), Shape{n, groups_per_row}, dtype);
        array biases(host.biases.begin(), Shape{n, groups_per_row}, dtype);
        const int mantissa = dtype == float16 ? 10 : 7;

        for (int m : {1, 16, 100}) {
          INFO("bits=" << f.bits << " group_size=" << f.group_size
               << " dtype=" << dtype << " m=" << m << " n=" << n
               << " k=" << k);
          std::vector<float> x_values(static_cast<size_t>(m) * k);
          for (auto& v : x_values) v = dist(gen);
          x_values = round_trip(stream, x_values, dtype);
          const std::vector<float> expected = host_quantized_matmul(
              host, x_values, m, n, k, f.group_size, f.bits);
          array x(x_values.begin(), Shape{m, k}, dtype);
          auto run = [&] {
            array out = quantized_matmul(x, w_words, scales, biases, true,
                f.group_size, f.bits, "affine", std::nullopt, stream);
            const auto error = evaluation_error(out);
            REQUIRE_MESSAGE(error.empty(), error);
            REQUIRE_EQ(out.shape(), Shape{m, n});
            return readback_f32(stream, out);
          };
          std::vector<float> fast;
          const std::string trace = trace_of([&] { fast = run(); });
          const double magnitude =
              std::max(max_abs(fast), max_abs(expected)) * 2.0;

          if (m == 1) {
            if (subgroup_ready) {
              CHECK(dispatched(trace,
                  dtype == float16 ? f.decode_f16 : f.decode_bf16));
            }
            QmmVecQ4WordGate gate(false);
            const std::vector<float> generic = run();
            const double host_bound = std::max(
                (3.0 * k / 32.0 + 32.0) * magnitude * std::ldexp(1.0, -23) +
                    magnitude * std::ldexp(1.0, -(mantissa + 1)),
                1e-6);
            INFO("word_host=" << max_diff(fast, expected)
                 << " generic_host=" << max_diff(generic, expected)
                 << " pair=" << max_diff(fast, generic)
                 << " bound=" << host_bound);
            CHECK(max_diff(fast, expected) <= host_bound);
            CHECK(max_diff(fast, generic) <= 2.0 * host_bound);
          } else {
            if (dtype == float16 ? f16_coopmat : coopmat) {
              bool hit = false;
              for (K kernel : f.prefill) {
                hit = hit || dispatched(trace, kernel);
              }
              CHECK(hit);
            }
            const double host_bound =
                (3.0 * k + 1.0) * magnitude * std::ldexp(1.0, -23) +
                magnitude * std::ldexp(1.0, -(mantissa + 1));
            INFO("host_diff=" << max_diff(fast, expected)
                 << " bound=" << host_bound);
            CHECK(max_diff(fast, expected) <= host_bound);
          }
        }
      }
    }
  }
}

// 4-bit and 8-bit group-128 affine weights (transposed, f16 or bf16) take
// the coopmat prefill builds at m > 1 (QGROUP=128 in qmm_coopmat.comp: one
// scale and bias per two 64-wide k chunks) instead of the scalar tile
// kernel. Every m matches the host reference within the coopmat bound of
// the format test above, and each m > 1 case pins the kernel id so a gate
// regression back to the tile kernel fails here. The non-transposed layout
// is not a coopmat route; it is held to the same host bound so the gate
// change cannot reroute it.
TEST_CASE("group-128 affine formats take the coopmat prefill route") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const auto& caps = omarchy::device(0).capabilities();
  const bool coopmat =
      caps.cooperative_matrix_f32_8 && caps.subgroup_size == 32u;
  const bool f16_coopmat = coopmat &&
      omarchy::cooperative_matrix_advertises(
          caps.cooperative_matrix_shapes,
          omarchy::qmm_prefill_coopmat_shape());
  using K = omarchy::ComputeKernel;

  auto trace_of = [&](const std::function<void()>& call) {
    std::fflush(stderr);
    int saved = ::dup(::fileno(stderr));
    FILE* cap = std::fopen("/tmp/qmm_g128_cap.log", "w");
    REQUIRE(cap != nullptr);
    ::dup2(::fileno(cap), ::fileno(stderr));
    setenv("MLX_OMARCHY_TRACE_DISPATCH", "1", 1);
    call();
    omarchy::get_command_encoder(stream).synchronize();
    std::fflush(stderr);
    ::dup2(saved, ::fileno(stderr));
    ::close(saved);
    std::fclose(cap);
    unsetenv("MLX_OMARCHY_TRACE_DISPATCH");
    std::ifstream in("/tmp/qmm_g128_cap.log");
    return std::string((std::istreambuf_iterator<char>(in)),
        std::istreambuf_iterator<char>());
  };
  auto dispatched = [](const std::string& text, K kernel) {
    return text.find("[rtmod] DISPATCH kernel=" +
               std::to_string(static_cast<uint32_t>(kernel)) + " ") !=
        std::string::npos;
  };
  auto max_diff = [](
      const std::vector<float>& lhs, const std::vector<float>& rhs) {
    double result = 0.0;
    for (size_t i = 0; i < lhs.size(); ++i) {
      result = std::max(
          result, std::fabs(static_cast<double>(lhs[i]) - rhs[i]));
    }
    return result;
  };
  auto max_abs = [](const std::vector<float>& values) {
    double result = 1.0;
    for (float v : values) {
      REQUIRE(std::isfinite(v));
      result = std::max(result, std::fabs(static_cast<double>(v)));
    }
    return result;
  };
  // Dequantized [rows, cols] value of a host_affine_quantize result.
  auto dequant = [](const HostQuantizedWeights& w, int row, int col, int cols,
                     int group_size, int bits) {
    const int words_per_row = cols * bits / 32;
    const int groups = cols / group_size;
    const int bit_pos = col * bits;
    const uint32_t code =
        (w.words[row * words_per_row + bit_pos / 32] >> (bit_pos % 32)) &
        ((1u << bits) - 1u);
    return static_cast<double>(code) * w.scales[row * groups + col / group_size] +
        w.biases[row * groups + col / group_size];
  };

  struct Format {
    int bits;
    std::vector<K> prefill;
  };
  const std::vector<Format> formats{
      {4, {K::QmmPrefillCoopmatF16Q4G128, K::QmmPrefillCoopmatM16F16Q4G128,
              K::QmmPrefillCoopmatBF16X32Q4G128,
              K::QmmPrefillCoopmatM16BF16X32Q4G128,
              K::QmmPrefillCoopmatBF16X32FullNQ4G128,
              K::QmmPrefillCoopmatM16BF16X32FullNQ4G128,
              K::QmmPrefillCoopmatBF16X32FullNLdsPadQ4G128}},
      {8, {K::QmmPrefillCoopmatF16Q8G128, K::QmmPrefillCoopmatM16F16Q8G128,
              K::QmmPrefillCoopmatBF16X32Q8G128,
              K::QmmPrefillCoopmatM16BF16X32Q8G128,
              K::QmmPrefillCoopmatBF16X32FullNQ8G128,
              K::QmmPrefillCoopmatM16BF16X32FullNQ8G128,
              K::QmmPrefillCoopmatBF16X32FullNLdsPadQ8G128}},
  };
  std::vector<Dtype> dtypes{bfloat16};
  if (float16_available()) {
    dtypes.push_back(float16);
  }
  // k 384: an odd group count (3) over six 64-wide chunks. n 264 is full-n;
  // n 100 leaves a partial coopmat column tile. m 300 runs past the 16-row
  // mapping; m 2 and 8 are the smallest prefill shapes.
  const std::vector<std::pair<int, int>> kn{{512, 264}, {384, 100}};
  constexpr int group_size = 128;
  unsigned seed = 9128u;
  for (const auto& f : formats) {
    for (auto dtype : dtypes) {
      const int mantissa = dtype == float16 ? 10 : 7;
      for (bool transpose : {true, false}) {
        for (auto [k, n] : kn) {
          // The non-transposed layout quantizes along n.
          if (!transpose) {
            n = 256;
          }
          const int rows = transpose ? n : k;
          const int cols = transpose ? k : n;
          std::mt19937 gen(seed++);
          std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
          std::vector<float> matrix(static_cast<size_t>(rows) * cols);
          for (auto& v : matrix) v = dist(gen);
          HostQuantizedWeights host =
              host_affine_quantize(matrix, rows, cols, group_size, f.bits);
          host.scales = round_trip(stream, host.scales, dtype);
          host.biases = round_trip(stream, host.biases, dtype);
          const int words_per_row = cols * f.bits / 32;
          const int groups_per_row = cols / group_size;
          array w_words(host.words.begin(), Shape{rows, words_per_row}, uint32);
          array scales(host.scales.begin(), Shape{rows, groups_per_row}, dtype);
          array biases(host.biases.begin(), Shape{rows, groups_per_row}, dtype);

          for (int m : {1, 2, 8, 16, 100, 300}) {
            INFO("bits=" << f.bits << " dtype=" << dtype
                 << " transpose=" << transpose << " m=" << m << " n=" << n
                 << " k=" << k);
            std::vector<float> x_values(static_cast<size_t>(m) * k);
            for (auto& v : x_values) v = dist(gen);
            x_values = round_trip(stream, x_values, dtype);
            std::vector<float> expected(static_cast<size_t>(m) * n);
            for (int row = 0; row < m; ++row) {
              for (int column = 0; column < n; ++column) {
                double acc = 0.0;
                for (int inner = 0; inner < k; ++inner) {
                  const double wv = transpose
                      ? dequant(host, column, inner, cols, group_size, f.bits)
                      : dequant(host, inner, column, cols, group_size, f.bits);
                  acc += static_cast<double>(x_values[row * k + inner]) * wv;
                }
                expected[row * n + column] = static_cast<float>(acc);
              }
            }
            array x(x_values.begin(), Shape{m, k}, dtype);
            std::vector<float> fast;
            const std::string trace = trace_of([&] {
              array out = quantized_matmul(x, w_words, scales, biases,
                  transpose, group_size, f.bits, "affine", std::nullopt, stream);
              const auto error = evaluation_error(out);
              REQUIRE_MESSAGE(error.empty(), error);
              REQUIRE_EQ(out.shape(), Shape{m, n});
              fast = readback_f32(stream, out);
            });
            bool hit = false;
            for (K kernel : f.prefill) {
              hit = hit || dispatched(trace, kernel);
            }
            if (transpose && m > 1 && (dtype == float16 ? f16_coopmat : coopmat)) {
              CHECK(hit);
            } else {
              CHECK_FALSE(hit);
            }
            const double magnitude =
                std::max(max_abs(fast), max_abs(expected)) * 2.0;
            const double host_bound =
                (3.0 * k + 1.0) * magnitude * std::ldexp(1.0, -23) +
                magnitude * std::ldexp(1.0, -(mantissa + 1));
            INFO("host_diff=" << max_diff(fast, expected)
                 << " bound=" << host_bound);
            CHECK(max_diff(fast, expected) <= host_bound);
          }
        }
      }
    }
  }
}

TEST_CASE("qmm tile covers the large-prefill arithmetic path") {
  if (!compute_available() || !float16_available()) {
    return;
  }
  Stream stream = gpu_stream();
  constexpr int m = 1024;
  constexpr int n = 17;
  constexpr int k = 64;
  std::vector<float> x_values(static_cast<size_t>(m) * k);
  for (int row = 0; row < m; ++row) {
    for (int inner = 0; inner < k; ++inner) {
      x_values[row * k + inner] =
          static_cast<float>((row * 3 + inner * 5) % 17 - 8) * 0.03125f;
    }
  }
  HostQuantizedWeights weights;
  weights.words.resize(static_cast<size_t>(n) * (k / 8));
  weights.scales.assign(n, 0.03125f);
  weights.biases.assign(n, -0.25f);
  for (int column = 0; column < n; ++column) {
    for (int pack = 0; pack < k / 8; ++pack) {
      uint32_t word = 0;
      for (int lane = 0; lane < 8; ++lane) {
        word |= static_cast<uint32_t>((column + pack + lane * 3) & 15)
            << (lane * 4);
      }
      weights.words[column * (k / 8) + pack] = word;
    }
  }
  std::vector<float> x_rounded = round_trip(stream, x_values, float16);
  std::vector<float> expected =
      host_quantized_matmul(weights, x_rounded, m, n, k, 64, 4);
  array x(x_rounded.begin(), Shape{m, k}, float16);
  array w(weights.words.begin(), Shape{n, k / 8}, uint32);
  array scales(weights.scales.begin(), Shape{n, 1}, float16);
  array biases(weights.biases.begin(), Shape{n, 1}, float16);
  QmmTileGate gate(true, true);
  array out = quantized_matmul(
      x, w, scales, biases, true, 64, 4, "affine", std::nullopt, stream);
  REQUIRE(evaluation_error(out).empty());
  expect_close_tol(readback_f32(stream, out), expected, 1e-3, 1e-3);
}

// PrefillQmmTile equivalence: the env-gated m-tiled kernel must match
// the general qmm.comp kernel it stands in for at matrix_m > 1. Both
// sides run on device through the public dispatch - the gate selects
// qmm_tile unless MLX_OMARCHY_QMM_TILE is "0" (OFF), selecting qmm.comp.
//
// Bound derivation. Both kernels accumulate x * (scale*q + bias) over
// ascending k into a single f32 accumulator per output element in the
// SAME order, so there is no reduction-depth term between them: the
// residual gap is (a) FMA contraction differences between two shaders
// whose expression shapes differ - at most one f32 ulp per k step
// against the output magnitude, (k + 2) * M * 2^-23 - and (b) the
// final STORE_VALUE rounding, at most one storage-dtype ulp,
// M * 2^-(mantissa + 1). A defect (row/column swap, tail overrun,
// barrier misordering, wrong group index) misses by O(M), not by
// eps-scale dust, because the dequantized weights span both signs.
//
// The host-anchored tail case (m=17, n=37) pins the tile kernel to the
// f64 affine contract itself, so tile cannot drift in step with
// qmm.comp; the f16/bf16 anchor round-trips x, scales, and biases
// through the storage dtype so the reference sees exactly the operand
// rounding the kernel sees. The anchor bound adds the per-element
// dequant (2 ops) and mul-add (1 op) across the sequential k
// reduction: (3k + 1) * M * 2^-23 plus storage rounding, the same
// derivation as the qmm_vec case above.
//
// Every device readback is asserted finite BEFORE the max/abs
// reductions. NaN never wins a `>` comparison, so one NaN in the
// output would leave max_diff at 0 and false-pass the CHECK; +Inf
// would inflate the observed maximum and with it the bound to Inf,
// and Inf <= Inf compares true. The finite gate closes both holes.
//
// The default sweep matrix is bounded: every dtype x bits/group combo
// over m {2, 15, 16, 17, 1023} at the hidden width (n = k = 896, all
// m tail classes), plus the wide 4864 x 4864 gate/up projection at
// both m extremes for a 4-bit/f16 and an 8-bit/bf16 combo. The full
// m x n x k x quant x dtype cross product is opt-in for hardware
// validation runs via MLX_OMARCHY_QMM_TILE_FULL_SWEEP=1; it is the
// same cases through the same helper, unbounded in software-GPU time.
TEST_CASE("qmm tile matches host reference and qmm.comp across prefill shapes") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();

  std::vector<Dtype> dtypes{float32};
  if (float16_available()) {
    dtypes.push_back(float16);
  }
  dtypes.push_back(bfloat16);
  std::vector<std::pair<int, int>> qbits{
      {32, 4}, {64, 4}, {32, 8}, {64, 8}};

  auto storage_mantissa = [](Dtype dtype) {
    return dtype == float32 ? 23 : (dtype == float16 ? 10 : 7);
  };

  // Maximum magnitude over a readback, refusing non-finite values:
  // returns false if any element is NaN or Inf, with the finite max in
  // max_abs either way.
  auto finite_max = [](const std::vector<float>& values, double& max_abs) {
    max_abs = 0.0;
    for (float v : values) {
      if (!std::isfinite(v)) {
        return false;
      }
      max_abs = std::max(max_abs, std::fabs(static_cast<double>(v)));
    }
    return true;
  };

  // One tile-vs-qmm.comp case through the public dispatch: gate ON
  // selects qmm_tile, gate OFF selects qmm.comp, same inputs. Carries
  // the finite guard, the derived bound, and the worst-element report.
  auto run_tile_case = [&](Dtype dtype, int group_size, int bits, int k,
      int n, int m, unsigned seed) {
    const int pack = 32 / bits;
    const int words_per_row = k / pack;
    const int groups_per_row = k / group_size;
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    std::vector<float> matrix(static_cast<size_t>(n) * k);
    for (auto& v : matrix) {
      v = dist(gen);
    }
    std::vector<float> x_values(static_cast<size_t>(m) * k);
    for (auto& v : x_values) {
      v = dist(gen);
    }
    HostQuantizedWeights host =
        host_affine_quantize(matrix, n, k, group_size, bits);
    HostQuantizedWeights rounded = host;
    rounded.scales = round_trip(stream, host.scales, dtype);
    rounded.biases = round_trip(stream, host.biases, dtype);
    array x(x_values.begin(), Shape{m, k}, dtype);
    array w_words(host.words.begin(), Shape{n, words_per_row}, uint32);
    array scales(rounded.scales.begin(), Shape{n, groups_per_row}, dtype);
    array biases(rounded.biases.begin(), Shape{n, groups_per_row}, dtype);

    QmmTileGate gate(true);
    array out_tile = quantized_matmul(
        x, w_words, scales, biases, true, group_size, bits, "affine", std::nullopt,
        stream);
    INFO("dtype=", dtype, " group=", group_size, " bits=", bits,
        " m=", m, " n=", n, " k=", k);
    const auto error = evaluation_error(out_tile);
    REQUIRE_MESSAGE(error.empty(), error);
    std::vector<float> tile_v = readback_f32(stream, out_tile);
    gate.set(false);
    array out_base = quantized_matmul(
        x, w_words, scales, biases, true, group_size, bits, "affine", std::nullopt,
        stream);
    std::vector<float> base_v = readback_f32(stream, out_base);

    REQUIRE_EQ(tile_v.size(), base_v.size());
    double tile_max = 0.0;
    double base_max = 0.0;
    REQUIRE_MESSAGE(finite_max(tile_v, tile_max),
        "tile kernel produced a non-finite output");
    REQUIRE_MESSAGE(finite_max(base_v, base_max),
        "qmm kernel produced a non-finite output");
    double m_bound = std::max(std::max(tile_max, base_max) * 2.0, 1.0);
    double bound =
        (static_cast<double>(k) + 2.0) * m_bound * std::ldexp(1.0, -23) +
        m_bound * std::ldexp(1.0, -(storage_mantissa(dtype) + 1));
    bound = std::max(bound, 1e-6);
    double max_diff = 0.0;
    size_t worst = 0;
    for (size_t i = 0; i < tile_v.size(); ++i) {
      double d =
          std::fabs(static_cast<double>(tile_v[i]) - base_v[i]);
      if (d > max_diff) {
        max_diff = d;
        worst = i;
      }
    }
    INFO("tile case dtype=" << dtype << " bits=" << bits
         << " group_size=" << group_size << " m=" << m << " n=" << n
         << " k=" << k << " worst=" << worst << " diff=" << max_diff
         << " bound=" << bound);
    CHECK(max_diff <= bound);
  };

  // Host-anchored tail case: m and n straddle one tile boundary each;
  // k = 3 groups puts group boundaries inside every k span the tile
  // crosses. x, scales, and biases are round-tripped through the
  // storage dtype so the host reference sees the kernel's operands.
  for (auto dtype : dtypes) {
    for (auto [group_size, bits] : qbits) {
      const int m = 17;
      const int n = 37;
      const int k = group_size * 3;
      const int pack = 32 / bits;
      const int words_per_row = k / pack;
      const int groups_per_row = k / group_size;
      std::mt19937 gen(17);
      std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
      std::vector<float> matrix(static_cast<size_t>(n) * k);
      for (auto& v : matrix) {
        v = dist(gen);
      }
      std::vector<float> x_values(static_cast<size_t>(m) * k);
      for (auto& v : x_values) {
        v = dist(gen);
      }
      HostQuantizedWeights host =
          host_affine_quantize(matrix, n, k, group_size, bits);
      HostQuantizedWeights rounded = host;
      rounded.scales = round_trip(stream, host.scales, dtype);
      rounded.biases = round_trip(stream, host.biases, dtype);
      std::vector<float> x_rt = round_trip(stream, x_values, dtype);
      std::vector<float> expected =
          host_quantized_matmul(rounded, x_rt, m, n, k, group_size, bits);

      QmmTileGate gate(true);
      array x(x_rt.begin(), Shape{m, k}, dtype);
      array w_words(host.words.begin(), Shape{n, words_per_row}, uint32);
      array scales(rounded.scales.begin(), Shape{n, groups_per_row}, dtype);
      array biases(rounded.biases.begin(), Shape{n, groups_per_row}, dtype);
      array out = quantized_matmul(
          x, w_words, scales, biases, true, group_size, bits, "affine", std::nullopt,
          stream);
      REQUIRE(evaluation_error(out).empty());
      REQUIRE_EQ(out.shape(), Shape{m, n});
      std::vector<float> device_result = readback_f32(stream, out);

      double m_max = 0.0;
      REQUIRE_MESSAGE(finite_max(device_result, m_max),
          "tile kernel produced a non-finite output");
      double m_bound = std::max(m_max * 2.0, 1.0);
      double ops = 3.0 * k + 1.0;
      double bound = ops * m_bound * std::ldexp(1.0, -23) +
          m_bound * std::ldexp(1.0, -(storage_mantissa(dtype) + 1));
      bound = std::max(bound, 1e-6);
      double max_diff = 0.0;
      size_t worst = 0;
      for (size_t i = 0; i < expected.size(); ++i) {
        double d = std::fabs(
            static_cast<double>(device_result[i]) - expected[i]);
        if (d > max_diff) {
          max_diff = d;
          worst = i;
        }
      }
      INFO("anchor bits=" << bits << " group_size=" << group_size
           << " dtype=" << dtype << " worst=" << worst
           << " diff=" << max_diff << " bound=" << bound);
      CHECK(max_diff <= bound);
    }
  }

  // Device-vs-device sweep: gate ON must reproduce qmm.comp. Weights
  // quantize once per case; seeds are order-deterministic.
  const bool full_sweep = [] {
    const char* v = std::getenv("MLX_OMARCHY_QMM_TILE_FULL_SWEEP");
    return v != nullptr && v[0] == '1';
  }();
  std::vector<int> m_shapes = full_sweep
      ? std::vector<int>{2, 15, 16, 17, 64, 255, 256, 1023}
      : std::vector<int>{2, 15, 16, 17, 1023};
  std::vector<int> n_shapes =
      full_sweep ? std::vector<int>{64, 896, 4864} : std::vector<int>{896};
  std::vector<int> k_shapes =
      full_sweep ? std::vector<int>{896, 4864} : std::vector<int>{896};
  unsigned seed = 47;
  for (auto dtype : dtypes) {
    for (auto [group_size, bits] : qbits) {
      for (int k : k_shapes) {
        for (int n : n_shapes) {
          for (int m : m_shapes) {
            run_tile_case(dtype, group_size, bits, k, n, m, seed++);
          }
        }
      }
    }
  }
  if (!full_sweep) {
    // The 4864 x 4864 gate/up projection at both m extremes, one
    // 4-bit/f16 and one 8-bit/bf16 combo, keeps the largest real
    // shapes covered without the cross product.
    for (Dtype dtype : {float16, bfloat16}) {
      if (std::find(dtypes.begin(), dtypes.end(), dtype) ==
          dtypes.end()) {
        continue;
      }
      for (int m : {2, 1023}) {
        run_tile_case(dtype, 32, 4, 4864, 4864, m, seed++);
        run_tile_case(dtype, 64, 8, 4864, 4864, m, seed++);
      }
    }
  }
}

// The fp16 qmm prefill coopmat route must engage wherever the device
// advertises fp32xfp32 8x8x8 - the shape the selector reports for BOTH
// output dtypes since the f16 x is widened to an f32 A matrix. This pin
// is unconditional on that advertised shape: a selector that reports an
// unadvertised shape (an f16 A matrix, as before the f32 widening) makes
// the gate refuse and the tile kernel run, and fails here on exactly
// those devices.
TEST_CASE("f16 qmm prefill dispatches coopmat wherever fp32xfp32 8x8x8 is advertised") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const auto& caps = omarchy::device(0).capabilities();
  const bool subgroup_ready = caps.subgroup_size == 32u &&
      (caps.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0;
  omarchy::CoopmatShape want;
  want.m = 8u;
  want.n = 8u;
  want.k = 8u;
  want.a = omarchy::CoopmatType::Float32;
  want.b = omarchy::CoopmatType::Float32;
  want.c = omarchy::CoopmatType::Float32;
  want.result = omarchy::CoopmatType::Float32;
  want.scope = omarchy::CoopmatScope::Subgroup;
  want.saturating = false;
  if (!caps.cooperative_matrix_f32_8 || !subgroup_ready ||
      !omarchy::cooperative_matrix_advertises(
          caps.cooperative_matrix_shapes, want)) {
    return;
  }
  std::mt19937 gen(20261116);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
  int k = 2048;
  int n = 2048;
  int groups = k / 64;
  std::vector<float> matrix(static_cast<size_t>(n) * k);
  for (auto& v : matrix) {
    v = dist(gen);
  }
  HostQuantizedWeights host =
      host_affine_quantize(matrix, n, k, 64, 4);
  std::vector<float> scales_rt = round_trip(stream, host.scales, float16);
  std::vector<float> biases_rt =
      round_trip(stream, host.biases, float16);
  std::vector<float> x_flat(16 * k);
  for (auto& v : x_flat) {
    v = dist(gen);
  }
  std::vector<float> x_rt = round_trip(stream, x_flat, float16);
  array x(x_rt.begin(), Shape{16, k}, float16);
  array w_words(host.words.begin(), Shape{n, k / 8}, uint32);
  // Scales and biases must share x's f16 dtype: the route requires the
  // affine dtype to match the output, or the call falls out of the
  // specialized path into the generic dequantize fallback.
  array scales(scales_rt.begin(), Shape{n, groups}, float16);
  array biases(biases_rt.begin(), Shape{n, groups}, float16);

  std::fflush(stderr);
  int saved = ::dup(::fileno(stderr));
  FILE* cap = std::fopen("/tmp/qmm_f16_shape_cap.log", "w");
  REQUIRE(cap != nullptr);
  ::dup2(::fileno(cap), ::fileno(stderr));
  setenv("MLX_OMARCHY_TRACE_DISPATCH", "1", 1);
  array out = quantized_matmul(
      x, w_words, scales, biases, true, 64, 4, "affine", std::nullopt, stream);
  out.eval();
  omarchy::get_command_encoder(stream).synchronize();
  std::fflush(stderr);
  ::dup2(saved, ::fileno(stderr));
  ::close(saved);
  std::fclose(cap);
  unsetenv("MLX_OMARCHY_TRACE_DISPATCH");
  std::ifstream in("/tmp/qmm_f16_shape_cap.log");
  std::string text((std::istreambuf_iterator<char>(in)),
      std::istreambuf_iterator<char>());
  const std::vector<omarchy::ComputeKernel> f16_prefill{
      omarchy::ComputeKernel::QmmPrefillCoopmatM16F16,
      omarchy::ComputeKernel::QmmPrefillCoopmatF16};
  bool dispatched_f16_coopmat = false;
  for (auto kernel : f16_prefill) {
    if (text.find("[rtmod] DISPATCH kernel=" +
            std::to_string(static_cast<uint32_t>(kernel)) + " ") !=
        std::string::npos) {
      dispatched_f16_coopmat = true;
      break;
    }
  }
  std::string seen;
  for (size_t pos = text.find("kernel=");
      pos != std::string::npos;
      pos = text.find("kernel=", pos + 1)) {
    size_t begin = pos + 7;
    size_t end = text.find_first_not_of("0123456789", begin);
    seen += text.substr(begin, end - begin) + " ";
  }
  CHECK_MESSAGE(dispatched_f16_coopmat,
      "f16 qmm prefill did not take a coopmat kernel; seen ids: ", seen);
}

TEST_CASE("qmm non-transposed small-k zone matches host reference") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const auto& capabilities = omarchy::device(0).capabilities();
  if (!capabilities.shader_float16 ||
      !capabilities.storage_buffer_16bit_access) {
    skip("Vulkan device lacks required FP16 shader and storage features.");
    return;
  }

  // Host dot in double precision against a [k, n] non-transposed packed
  // weight: word (row, col / pack) holds the codes along n.
  auto host_nt_matmul = [](const HostQuantizedWeights& w,
                           const std::vector<float>& x,
                           int m,
                           int n,
                           int k,
                           int group_size,
                           int bits) {
    int pack = 32 / bits;
    int words_per_row = n / pack;
    int groups = n / group_size;
    uint32_t mask = (1u << bits) - 1u;
    std::vector<float> out(static_cast<size_t>(m) * n);
    for (int row = 0; row < m; ++row) {
      for (int column = 0; column < n; ++column) {
        double acc = 0.0;
        for (int inner = 0; inner < k; ++inner) {
          uint32_t code =
              (w.words[inner * words_per_row + column / pack] >>
              ((column % pack) * bits)) &
              mask;
          double dequant =
              static_cast<double>(code) *
              w.scales[inner * groups + column / group_size] +
              w.biases[inner * groups + column / group_size];
          acc += host_at(x, row * k + inner) * dequant;
        }
        out[static_cast<size_t>(row) * n + column] = static_cast<float>(acc);
      }
    }
    return out;
  };

  auto finite_max = [](const std::vector<float>& values, double& max_abs) {
    max_abs = 0.0;
    for (float v : values) {
      if (!std::isfinite(v)) {
        return false;
      }
      max_abs = std::max(max_abs, static_cast<double>(std::fabs(v)));
    }
    return true;
  };

  // One non-transposed case: batched=false builds x [m, k] against a
  // 2D weight, batched_shared pairs x [B, m, k] with the shared 2D
  // weight, and batched_paired builds a 3D weight one slice per batch
  // index. The bound mirrors the transposed anchor: fp32 matmul
  // accumulation plus one storage-dtype rounding per output element.
  auto run_nt_case = [&](Dtype dtype,
                         int group_size,
                         int bits,
                         int m,
                         int n,
                         int k,
                         int batch,
                         bool paired,
                         unsigned seed) {
    int storage_mantissa_bits =
        dtype == float32 ? 23 : (dtype == float16 ? 10 : 7);
    int pack = 32 / bits;
    // Non-transposed packing runs along n: w is [K, n * bits / 32]
    // with scales/biases [K, n / group_size]; n must be a group
    // multiple for the shape contract.
    int words_per_row = n / pack;
    int groups = n / group_size;
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    std::vector<float> matrix(static_cast<size_t>(k) * n);
    std::vector<float> x_values(
        static_cast<size_t>(batch) * m * k);
    for (auto& value : matrix) {
      value = dist(gen);
    }
    for (auto& value : x_values) {
      value = dist(gen);
    }
    HostQuantizedWeights host =
        host_affine_quantize(matrix, k, n, group_size, bits);
    auto round_trip = [&](const std::vector<float>& values) {
      array device(
          values.begin(), Shape{static_cast<int>(values.size())}, float32);
      return readback_f32(
          stream, astype(astype(device, dtype, stream), float32, stream));
    };
    HostQuantizedWeights rounded = host;
    rounded.scales = round_trip(host.scales);
    rounded.biases = round_trip(host.biases);
    std::vector<float> x_rt = round_trip(x_values);
    std::vector<float> expected =
        host_nt_matmul(rounded, x_rt, batch * m, n, k, group_size, bits);

    // A paired 3D weight carries one full copy of the quantized matrix
    // per batch slice; both slices are equal, so the host reference
    // stays the single-matrix product over batch * m rows.
    HostQuantizedWeights paired_words = rounded;
    if (paired) {
      paired_words.words.insert(
          paired_words.words.end(),
          rounded.words.begin(),
          rounded.words.end());
      paired_words.scales.insert(
          paired_words.scales.end(),
          rounded.scales.begin(),
          rounded.scales.end());
      paired_words.biases.insert(
          paired_words.biases.end(),
          rounded.biases.begin(),
          rounded.biases.end());
    }
    auto words_shape = Shape{k, words_per_row};
    auto params_shape = Shape{k, groups};
    if (paired) {
      words_shape.insert(words_shape.begin(), batch);
      params_shape.insert(params_shape.begin(), batch);
    }
    array x(
        x_rt.begin(),
        Shape{batch * m, k},
        dtype);
    array w_words(paired_words.words.begin(), words_shape, uint32);
    array w_scales(paired_words.scales.begin(), params_shape, dtype);
    array w_biases(paired_words.biases.begin(), params_shape, dtype);
    // A rank-3 x rides the broadcast/pairing contracts of the eval; a
    // paired weight needs the matching rank.
    if (batch > 1) {
      x = reshape(x, Shape{batch, m, k}, stream);
    }
    array out = quantized_matmul(
        x, w_words, w_scales, w_biases, /*transpose=*/false, group_size,
        bits, "affine", std::nullopt, stream);
    INFO("nt case dtype=" << dtype << " bits=" << bits
         << " group_size=" << group_size << " m=" << m << " n=" << n
         << " k=" << k << " batch=" << batch << " paired=" << paired);
    const auto error = evaluation_error(out);
    REQUIRE_MESSAGE(error.empty(), error);
    REQUIRE_EQ(
        out.shape(),
        batch > 1 ? Shape{batch, m, n} : Shape{m, n});
    std::vector<float> device_values = readback_f32(stream, out);
    REQUIRE_EQ(device_values.size(), expected.size());
    double out_max = 0.0;
    REQUIRE_MESSAGE(
        finite_max(device_values, out_max), "non-finite qmm nt output");
    double m_bound = std::max(out_max * 2.0, 1.0);
    double ops = 3.0 * k + 1.0;
    double bound = ops * m_bound * std::ldexp(1.0, -23) +
        m_bound * std::ldexp(1.0, -(storage_mantissa_bits + 1));
    bound = std::max(bound, 1e-6);
    double max_diff = 0.0;
    size_t worst = 0;
    for (size_t i = 0; i < expected.size(); ++i) {
      double d =
          std::fabs(static_cast<double>(device_values[i]) - expected[i]);
      if (d > max_diff) {
        max_diff = d;
        worst = i;
      }
    }
    INFO("nt worst=" << worst << " diff=" << max_diff
         << " bound=" << bound);
    CHECK(max_diff <= bound);
  };

  // The bf16 composed zone: every affine bit width the route serves,
  // group sizes 32/64/128, aligned and straddling m, and the k = 64,
  // n = 2048 projection class the 2B hybrid backward trips on.
  for (auto [group_size, bits] :
       std::vector<std::pair<int, int>>{
           {32, 4}, {64, 4}, {128, 4}, {32, 8}, {64, 8}}) {
    int k = std::min(2 * group_size, 128);
    run_nt_case(bfloat16, group_size, bits, 17, 128, k, 1, false, 101);
    run_nt_case(bfloat16, group_size, bits, 33, 128, 128, 1, false, 103);
  }
  run_nt_case(bfloat16, 64, 4, 32, 2048, 64, 1, false, 107);
  // Rank-3 x: one shared 2D weight broadcast across the batch, and one
  // 3D weight paired slice per batch index.
  run_nt_case(bfloat16, 64, 4, 17, 128, 128, 2, false, 109);
  run_nt_case(bfloat16, 64, 4, 17, 128, 128, 2, true, 113);
  // The routes this change did not touch stay pinned: f16 and f32 keep
  // the direct tile route, and bits 2 bf16 passes it, all inside the
  // same k <= 128 non-transposed zone.
  run_nt_case(float16, 64, 4, 17, 128, 128, 1, false, 127);
  run_nt_case(float32, 64, 4, 17, 128, 128, 1, false, 131);
  run_nt_case(bfloat16, 32, 2, 17, 128, 128, 1, false, 137);
}

TEST_CASE(
    "qmm packed-word register-block prefill matches baseline tile and host") {
  if (!compute_available() || !float16_available()) {
    return;
  }
  Stream stream = gpu_stream();
  // Where the fp16 qmm prefill coopmat route is reachable the register-block
  // gate selects QmmPrefillCoopmatF16 (a different accumulation order), so the
  // bitwise pin against the 16x16 tile only holds where it is not; the host
  // bound below applies everywhere. That route needs the shape
  // qmm_prefill_coopmat_shape names advertised; where it is not, the route
  // falls back to the tile and the bitwise pin holds.
  const auto& caps = omarchy::device(0).capabilities();
  const bool coopmat_device =
      caps.cooperative_matrix_f32_8 && caps.subgroup_size == 32;
  const bool f16_coopmat_device = coopmat_device &&
      omarchy::cooperative_matrix_advertises(
          caps.cooperative_matrix_shapes,
          omarchy::qmm_prefill_coopmat_shape());

  for (auto [m, n, k, seed] : {
           std::tuple{2, 7, 64, 67u},
           std::tuple{15, 17, 192, 69u},
           std::tuple{32, 32, 128, 71u},
           std::tuple{33, 17, 64, 73u}}) {
    constexpr int group_size = 64;
    constexpr int bits = 4;
    constexpr int pack = 32 / bits;
    const int words_per_row = k / pack;
    const int groups_per_row = k / group_size;
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    std::vector<float> matrix(static_cast<size_t>(n) * k);
    std::vector<float> x_values(static_cast<size_t>(m) * k);
    for (auto& value : matrix) {
      value = dist(gen);
    }
    for (auto& value : x_values) {
      value = dist(gen);
    }

    HostQuantizedWeights weights =
        host_affine_quantize(matrix, n, k, group_size, bits);
    weights.scales = round_trip(stream, weights.scales, float16);
    weights.biases = round_trip(stream, weights.biases, float16);
    x_values = round_trip(stream, x_values, float16);
    const std::vector<float> expected = host_quantized_matmul(
        weights, x_values, m, n, k, group_size, bits);

    array x(x_values.begin(), Shape{m, k}, float16);
    array w_words(weights.words.begin(), Shape{n, words_per_row}, uint32);
    array scales(
        weights.scales.begin(), Shape{n, groups_per_row}, float16);
    array biases(
        weights.biases.begin(), Shape{n, groups_per_row}, float16);

    QmmTileGate gate(true, true);
    array candidate = quantized_matmul(
        x, w_words, scales, biases, true, group_size, bits, "affine", std::nullopt, stream);
    INFO("packed-word candidate m=" << m << " n=" << n << " k=" << k);
    const auto candidate_error = evaluation_error(candidate);
    REQUIRE_MESSAGE(candidate_error.empty(), candidate_error);
    const std::vector<float> candidate_values = readback_f32(stream, candidate);

    gate.set_register_block(false);
    array baseline = quantized_matmul(
        x, w_words, scales, biases, true, group_size, bits, "affine", std::nullopt, stream);
    const auto baseline_error = evaluation_error(baseline);
    REQUIRE_MESSAGE(baseline_error.empty(), baseline_error);
    const std::vector<float> baseline_values = readback_f32(stream, baseline);

    REQUIRE_EQ(candidate_values.size(), baseline_values.size());
    REQUIRE_EQ(candidate_values.size(), expected.size());
    double max_abs = 1.0;
    double candidate_baseline_max = 0.0;
    for (size_t index = 0; index < expected.size(); ++index) {
      REQUIRE(std::isfinite(candidate_values[index]));
      REQUIRE(std::isfinite(baseline_values[index]));
      REQUIRE(std::isfinite(expected[index]));
      max_abs = std::max({
          max_abs,
          std::fabs(static_cast<double>(candidate_values[index])),
          std::fabs(static_cast<double>(baseline_values[index])),
          std::fabs(static_cast<double>(expected[index]))});
      candidate_baseline_max = std::max(
          candidate_baseline_max,
          std::fabs(static_cast<double>(candidate_values[index]) -
              baseline_values[index]));
      if (!f16_coopmat_device) {
        CHECK_EQ(candidate_values[index], baseline_values[index]);
      }
    }
    const double bound =
        (3.0 * k + 1.0) * (2.0 * max_abs) * std::ldexp(1.0, -23) +
        (2.0 * max_abs) * std::ldexp(1.0, -11);
    double candidate_host_max = 0.0;
    double baseline_host_max = 0.0;
    for (size_t index = 0; index < expected.size(); ++index) {
      const double candidate_error = std::fabs(
          static_cast<double>(candidate_values[index]) - expected[index]);
      const double baseline_error = std::fabs(
          static_cast<double>(baseline_values[index]) - expected[index]);
      candidate_host_max = std::max(candidate_host_max, candidate_error);
      baseline_host_max = std::max(baseline_host_max, baseline_error);
      INFO("index=" << index << " candidate=" << candidate_values[index]
           << " baseline=" << baseline_values[index]
           << " expected=" << expected[index] << " bound=" << bound);
      CHECK(candidate_error <= bound);
      CHECK(baseline_error <= bound);
    }
    std::cout << "[qmm-rb-word] m=" << m << " n=" << n << " k=" << k
              << " candidate_vs_baseline_max=" << candidate_baseline_max
              << " candidate_vs_host_max=" << candidate_host_max
              << " baseline_vs_host_max=" << baseline_host_max
              << " bound=" << bound << "\n";
  }
}

// QmmPrefillCoopmat: the transposed affine 4-bit/group-64 f16 prefill at
// the Qwen2.5-0.5B-4bit shapes (hidden 896, intermediate 4864, kv 128)
// against the f64 host reference, at m spanning one 8-row block, one
// full 32-row tile, and the two README prefill lengths (262, 1053) that
// leave a tail row block. On a cooperative_matrix_f32_8 device with
// subgroup size 32 the default dispatch runs QmmPrefillCoopmatF16; on
// llvmpipe and stock Mesa it runs the register-blocked tile, so the
// case pins both to the same anchor bound as the qmm tile case
// ((3k + 1) f32 ops plus one f16 store rounding against twice the
// output magnitude). Coopmat accumulates the 8-wide products in the
// matrix unit's own order, so there is no bitwise pin against the tile.
TEST_CASE("qmm coopmat prefill matches host reference at Qwen shapes") {
  if (!compute_available() || !float16_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const auto& caps = omarchy::device(0).capabilities();
  const bool coopmat_device =
      caps.cooperative_matrix_f32_8 && caps.subgroup_size == 32;
  // The fp16 route runs QmmPrefillCoopmatF16 only where the shape
  // qmm_prefill_coopmat_shape names is advertised; otherwise it falls back to
  // the register-blocked tile. Both hold the same host bound below.
  const bool f16_coopmat_device = coopmat_device &&
      omarchy::cooperative_matrix_advertises(
          caps.cooperative_matrix_shapes,
          omarchy::qmm_prefill_coopmat_shape());
  std::cout << "[provenance] cooperative_matrix_f32_8="
            << (caps.cooperative_matrix_f32_8 ? 1 : 0)
            << " subgroup_size=" << caps.subgroup_size
            << " -> f16 q4/g64 prefill runs "
            << (f16_coopmat_device ? "QmmPrefillCoopmatF16" : "QmmTileRbF16")
            << "\n";

  constexpr int group_size = 64;
  constexpr int bits = 4;
  unsigned seed = 90u;
  for (auto [k, n] : {std::pair{896, 896}, std::pair{896, 4864},
           std::pair{4864, 896}, std::pair{896, 128}}) {
    const int words_per_row = k / (32 / bits);
    const int groups_per_row = k / group_size;
    std::mt19937 gen(seed++);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    std::vector<float> matrix(static_cast<size_t>(n) * k);
    for (auto& value : matrix) {
      value = dist(gen);
    }
    HostQuantizedWeights weights =
        host_affine_quantize(matrix, n, k, group_size, bits);
    weights.scales = round_trip(stream, weights.scales, float16);
    weights.biases = round_trip(stream, weights.biases, float16);
    array w_words(weights.words.begin(), Shape{n, words_per_row}, uint32);
    array scales(
        weights.scales.begin(), Shape{n, groups_per_row}, float16);
    array biases(
        weights.biases.begin(), Shape{n, groups_per_row}, float16);

    for (int m : {8, 32, 262, 1053}) {
      std::vector<float> x_values(static_cast<size_t>(m) * k);
      for (auto& value : x_values) {
        value = dist(gen);
      }
      x_values = round_trip(stream, x_values, float16);
      const std::vector<float> expected = host_quantized_matmul(
          weights, x_values, m, n, k, group_size, bits);
      array x(x_values.begin(), Shape{m, k}, float16);

      QmmTileGate gate(true, true);
      array out = quantized_matmul(
          x, w_words, scales, biases, true, group_size, bits, "affine", std::nullopt,
          stream);
      INFO("coopmat prefill m=" << m << " n=" << n << " k=" << k);
      const auto error = evaluation_error(out);
      REQUIRE_MESSAGE(error.empty(), error);
      REQUIRE_EQ(out.shape(), Shape{m, n});
      const std::vector<float> device_values = readback_f32(stream, out);
      REQUIRE_EQ(device_values.size(), expected.size());

      double max_abs = 1.0;
      for (size_t index = 0; index < expected.size(); ++index) {
        REQUIRE(std::isfinite(device_values[index]));
        REQUIRE(std::isfinite(expected[index]));
        max_abs = std::max({
            max_abs,
            std::fabs(static_cast<double>(device_values[index])),
            std::fabs(static_cast<double>(expected[index]))});
      }
      const double bound =
          (3.0 * k + 1.0) * (2.0 * max_abs) * std::ldexp(1.0, -23) +
          (2.0 * max_abs) * std::ldexp(1.0, -11);
      double max_diff = 0.0;
      size_t worst = 0;
      for (size_t index = 0; index < expected.size(); ++index) {
        const double d = std::fabs(
            static_cast<double>(device_values[index]) - expected[index]);
        if (d > max_diff) {
          max_diff = d;
          worst = index;
        }
      }
      INFO("worst=" << worst << " device=" << device_values[worst]
           << " expected=" << expected[worst] << " diff=" << max_diff
           << " bound=" << bound);
      CHECK(max_diff <= bound);
      std::cout << "[qmm-coopmat] kernel="
                << (f16_coopmat_device ? "QmmPrefillCoopmatF16" : "QmmTileRbF16")
                << " m=" << m << " n=" << n << " k=" << k
                << " max_abs_err=" << max_diff
                << " rel_err=" << max_diff / max_abs
                << " bound=" << bound << "\n";
    }
  }
}

// NEON M3 bisect (Aurora seq 3348): the coopmat A-tile coopMatLoad
// covers 8 whole rows, so a workgroup on the ragged edge of a
// 23-token (M % 32 != 0) prefill read past input_x and the driver
// raised event 4 / EIO; the aligned 33-token prompt passed. The
// kernel now stages an edge tile's A blocks through shared memory
// with per-element row guards. These cases run both dtype routes at
// m values straddling the 8-row matrix block and the 32-row tile -
// including m < 8, where no in-bounds 8-row load exists at all - and
// hold each to the same host bound as the aligned cases while the
// non-coopmat baseline anchors the comparison.
TEST_CASE("qmm coopmat prefill keeps ragged m tails in bounds") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const auto& caps = omarchy::device(0).capabilities();
  const bool coopmat_device =
      caps.cooperative_matrix_f32_8 && caps.subgroup_size == 32 &&
      omarchy::cooperative_matrix_advertises(
          caps.cooperative_matrix_shapes,
          omarchy::qmm_prefill_coopmat_shape());
  std::cout << "[provenance] cooperative_matrix_f32_8="
            << (caps.cooperative_matrix_f32_8 ? 1 : 0)
            << " subgroup_size=" << caps.subgroup_size
            << " -> ragged-m prefill runs "
            << (coopmat_device ? "QmmPrefillCoopmat*" : "QmmTile*/Qmm*")
            << "\n";

  constexpr int group_size = 64;
  constexpr int bits = 4;
  constexpr int k = 2048;
  constexpr int n = 512;
  const int words_per_row = k / (32 / bits);
  const int groups_per_row = k / group_size;
  std::mt19937 gen(20261124);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
  std::vector<float> matrix(static_cast<size_t>(n) * k);
  for (auto& value : matrix) {
    value = dist(gen);
  }
  HostQuantizedWeights weights =
      host_affine_quantize(matrix, n, k, group_size, bits);

  for (auto dtype : {bfloat16, float16}) {
    if (dtype == float16 && !float16_available()) {
      continue;
    }
    HostQuantizedWeights rounded = weights;
    rounded.scales = round_trip(stream, weights.scales, dtype);
    rounded.biases = round_trip(stream, weights.biases, dtype);
    array w_words(
        weights.words.begin(), Shape{n, words_per_row}, uint32);
    array scales(
        rounded.scales.begin(), Shape{n, groups_per_row}, dtype);
    array biases(
        rounded.biases.begin(), Shape{n, groups_per_row}, dtype);
    const int mantissa = dtype == float16 ? 10 : 7;

    // m < 8 can never feed an 8-row A load; 23 reproduces the M3
    // bisect prompt; 33 and 40 cross the 32-row tile mid-block.
    for (int m : {7, 23, 33, 40}) {
      std::vector<float> x_values(static_cast<size_t>(m) * k);
      for (auto& value : x_values) {
        value = dist(gen);
      }
      x_values = round_trip(stream, x_values, dtype);
      const std::vector<float> expected = host_quantized_matmul(
          rounded, x_values, m, n, k, group_size, bits);
      array x(x_values.begin(), Shape{m, k}, dtype);

      QmmTileGate gate(true, true);
      array out_coop = quantized_matmul(
          x, w_words, scales, biases, true, group_size, bits, "affine", std::nullopt,
          stream);
      INFO("ragged m=", m, " dtype=", dtype);
      const auto error = evaluation_error(out_coop);
      REQUIRE_MESSAGE(error.empty(), error);
      const std::vector<float> coop_v = readback_f32(stream, out_coop);

      gate.set(false);
      array out_base = quantized_matmul(
          x, w_words, scales, biases, true, group_size, bits, "affine", std::nullopt,
          stream);
      const std::vector<float> base_v = readback_f32(stream, out_base);

      double max_abs = 1.0;
      for (size_t index = 0; index < expected.size(); ++index) {
        REQUIRE(std::isfinite(coop_v[index]));
        REQUIRE(std::isfinite(base_v[index]));
        max_abs = std::max(
            {max_abs, std::fabs(static_cast<double>(coop_v[index])),
             std::fabs(static_cast<double>(base_v[index])),
             std::fabs(static_cast<double>(expected[index]))});
      }
      const double bound =
          (3.0 * k + 1.0) * (2.0 * max_abs) * std::ldexp(1.0, -23) +
          (2.0 * max_abs) * std::ldexp(1.0, -(mantissa + 1));
      double coop_diff = 0.0;
      double base_diff = 0.0;
      for (size_t index = 0; index < expected.size(); ++index) {
        coop_diff = std::max(
            coop_diff, std::fabs(
                           static_cast<double>(coop_v[index]) -
                           expected[index]));
        base_diff = std::max(
            base_diff, std::fabs(
                           static_cast<double>(base_v[index]) -
                           expected[index]));
      }
      INFO("m=" << m << " dtype=" << dtype << " coop_diff=" << coop_diff
           << " base_diff=" << base_diff << " bound=" << bound);
      CHECK(coop_diff <= bound);
      CHECK(base_diff <= bound);
      if (coopmat_device) {
        // The whole point of the case: the coopmat arm must produce
        // the same in-bounds output as the scalar baseline.
        double arm_diff = 0.0;
        for (size_t index = 0; index < expected.size(); ++index) {
          arm_diff = std::max(
              arm_diff, std::fabs(
                            static_cast<double>(coop_v[index]) -
                            base_v[index]));
        }
        INFO("m=" << m << " arm_diff=" << arm_diff);
        CHECK(arm_diff <= 2.0 * bound);
      }
    }
  }
}

// The coopmat gate used to reroute a row-contiguous x view at an odd
// f16-element offset to the register-blocked tile kernel, whose different
// accumulation order silently changes generated tokens under allocator
// pressure (receipts/2026-09-10-qmm-splitk-parity: long-decode-128
// flipped 4cc08910 -> f873dc2b under concurrent GPU load, and a
// device_info() call before model load triggered the same flip). The
// dispatch now stages an unaligned view into an aligned buffer, so the
// same data must produce bit-identical output regardless of the view's
// offset parity. On a device without cooperative-matrix support both
// arms take the tile route and the check is inert; on the M1 fork it
// fails on pre-fix code because the odd arm lands on the tile kernel.
TEST_CASE("qmm coopmat output is bit-identical across x offset alignment") {
  if (!compute_available() || !float16_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const auto& caps = omarchy::device(0).capabilities();
  const bool coopmat_device =
      caps.cooperative_matrix_f32_8 && caps.subgroup_size == 32;
  // The fp16 route takes the coopmat path only where the shape
  // qmm_prefill_coopmat_shape names is advertised; elsewhere both arms take the tile and
  // the offset-parity check is inert (still correct) rather than exercising
  // the coopmat staging.
  const bool f16_coopmat_device = coopmat_device &&
      omarchy::cooperative_matrix_advertises(
          caps.cooperative_matrix_shapes,
          omarchy::qmm_prefill_coopmat_shape());
  std::cout << "[provenance] cooperative_matrix_f32_8="
            << (caps.cooperative_matrix_f32_8 ? 1 : 0)
            << " subgroup_size=" << caps.subgroup_size
            << " -> offset-parity repro "
            << (f16_coopmat_device ? "compares coopmat vs staged coopmat"
                                   : "is inert without coopmat support")
            << "\n";

  constexpr int group_size = 64;
  constexpr int bits = 4;
  constexpr int m = 64;
  constexpr int k = 896;
  constexpr int n = 896;
  const int words_per_row = k / (32 / bits);
  const int groups_per_row = k / group_size;
  std::mt19937 gen(410u);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
  std::vector<float> matrix(static_cast<size_t>(n) * k);
  for (auto& value : matrix) {
    value = dist(gen);
  }
  HostQuantizedWeights weights =
      host_affine_quantize(matrix, n, k, group_size, bits);
  weights.scales = round_trip(stream, weights.scales, float16);
  weights.biases = round_trip(stream, weights.biases, float16);
  array w_words(weights.words.begin(), Shape{n, words_per_row}, uint32);
  array scales(weights.scales.begin(), Shape{n, groups_per_row}, float16);
  array biases(weights.biases.begin(), Shape{n, groups_per_row}, float16);

  std::vector<float> x_values(static_cast<size_t>(m) * k);
  for (auto& value : x_values) {
    value = dist(gen);
  }
  x_values = round_trip(stream, x_values, float16);
  const std::vector<float> expected =
      host_quantized_matmul(weights, x_values, m, n, k, group_size, bits);

  // Aligned arm: a whole buffer, element offset 0.
  array x_aligned(x_values.begin(), Shape{m, k}, float16);

  // Unaligned arm: the same values as a row-contiguous view whose first
  // element sits at f16 element offset 1 (byte offset 2) inside a parent
  // buffer - the shape memory pressure produces.
  std::vector<float> parent_values(static_cast<size_t>(m) * k + 1, 123.0f);
  std::copy(x_values.begin(), x_values.end(), parent_values.begin() + 1);
  array parent(parent_values.begin(), Shape{m * k + 1}, float16);
  parent.eval();
  array x_odd = reshape(slice(parent, {1}, {m * k + 1}, stream), {m, k});
  // Slice and reshape are graph nodes; the shared-buffer view with its
  // nonzero offset materializes when the node evaluates.
  x_odd.eval();
  REQUIRE_EQ(x_odd.offset(), size_t{2});
  REQUIRE(x_odd.flags().row_contiguous);

  QmmTileGate gate(true, true);
  array out_aligned = quantized_matmul(
      x_aligned, w_words, scales, biases, true, group_size, bits, "affine", std::nullopt,
      stream);
  array out_odd = quantized_matmul(
      x_odd, w_words, scales, biases, true, group_size, bits, "affine", std::nullopt,
      stream);

  // Determinism contract: offset parity must not change one bit of the
  // generated activations (exact f32 widenings of the f16 outputs;
  // f16 -> f32 is exact, and finite data rules out signed-zero noise).
  const auto aligned = readback_f32(stream, out_aligned);
  const auto odd = readback_f32(stream, out_odd);
  REQUIRE_EQ(aligned.size(), expected.size());
  REQUIRE_EQ(odd.size(), expected.size());
  size_t mismatched = 0;
  size_t worst = 0;
  for (size_t index = 0; index < aligned.size(); ++index) {
    if (aligned[index] != odd[index]) {
      ++mismatched;
      worst = index;
    }
  }
  INFO("offset-parity mismatches=" << mismatched << " worst=" << worst
       << " aligned=" << aligned[worst] << " odd=" << odd[worst]
       << (f16_coopmat_device ? " (old code reroutes the odd arm to the tile"
                              : ""));
  CHECK_EQ(mismatched, size_t{0});

  // Both arms also hold the coopmat host-reference bound, so the staged
  // arm is not merely self-consistent but correct.
  double max_abs = 1.0;
  for (size_t index = 0; index < expected.size(); ++index) {
    REQUIRE(std::isfinite(aligned[index]));
    REQUIRE(std::isfinite(odd[index]));
    max_abs = std::max({
        max_abs,
        std::fabs(static_cast<double>(aligned[index])),
        std::fabs(static_cast<double>(odd[index])),
        std::fabs(static_cast<double>(expected[index]))});
  }
  const double bound =
      (3.0 * k + 1.0) * (2.0 * max_abs) * std::ldexp(1.0, -23) +
      (2.0 * max_abs) * std::ldexp(1.0, -11);
  double aligned_diff = 0.0;
  double odd_diff = 0.0;
  for (size_t index = 0; index < expected.size(); ++index) {
    aligned_diff = std::max(aligned_diff, std::fabs(
        static_cast<double>(aligned[index]) - expected[index]));
    odd_diff = std::max(odd_diff, std::fabs(
        static_cast<double>(odd[index]) - expected[index]));
  }
  INFO("aligned_diff=" << aligned_diff << " odd_diff=" << odd_diff
       << " bound=" << bound);
  CHECK(aligned_diff <= bound);
  CHECK(odd_diff <= bound);
  std::cout << "[qmm-offset-parity] coopmat_device=" << coopmat_device
            << " m=" << m << " n=" << n << " k=" << k
            << " mismatches=" << mismatched
            << " aligned_diff=" << aligned_diff
            << " odd_diff=" << odd_diff << " bound=" << bound << "\n";
}

// ---------------------------------------------------------------------------
// The bf16 coopmat alpha == 1 bit-identity pin (2026-09-11 bf16-alpha-fix).
//
// The fix made MatmulBF16Coopmat scale its f32 accumulator by alpha at the
// drain. At alpha == 1 that multiply is exact, so every alpha == 1 dispatch
// (the projection and residual matmuls that always rode this kernel) must
// stay bit-identical to the pre-fix kernel, which ignored alpha entirely.
// The digests below are FNV-1a-64 over the raw bf16 output bits of seeded
// workloads, captured in the bf16-alpha-fix D2 window on the fork driver
// (M1-class, subgroup 32), where the pre-fix kernel (fix's relaxed gate,
// pre-fix shader) and the fixed kernel produced byte-identical dumps for
// every alpha == 1 leg. A one-bit move in an alpha == 1 output changes the
// digest and fails the test - bit-identity, not a tolerance. Re-pin only
// with a named, reviewed mechanism change; never widen to a tolerance.

namespace {

uint64_t alpha1_fnv1a64(const void* data, size_t bytes) {
  const uint8_t* p = (const uint8_t*)data;
  uint64_t h = 0xcbf29ce484222325ull;
  for (size_t i = 0; i < bytes; ++i) {
    h ^= p[i];
    h *= 0x100000001b3ull;
  }
  return h;
}

// The D2 instrument's exact input generator (the receipt probe's
// convention); the pinned digests are only meaningful against these bytes.
std::vector<float> alpha1_pattern(size_t count, uint32_t seed) {
  std::vector<float> data(count);
  uint32_t state = seed;
  for (size_t i = 0; i < count; ++i) {
    state = state * 1664525u + 1013904223u;
    data[i] = ((state >> 8) & 0xFFFF) / 16384.0f - 2.0f;
  }
  return data;
}

}  // namespace

TEST_CASE("gather_qmm fp subgroup decode gates G18G on the fixed driver") {
  // omarchy-mlx#655: gather_qmm_sub.comp -DFP_MODE reads the e8m0 scale
  // byte wrong on G18G (outputs ~2^-125 low); the scalar kernel is right.
  // The fp route admits verified builds by sha (git-3f330c9770 and
  // packaged git-6f9c4c547a: the fp parity battery passes on both —
  // sub route engaged, subgroup kernel == scalar kernel on the M6).
  EnvGuard guard("MLX_OMARCHY_GATHER_QMM_SUB");
  unsetenv("MLX_OMARCHY_GATHER_QMM_SUB");
  unsetenv("MLX_OMARCHY_GATHER_QMM_SUB_FP");
  CHECK(omarchy::gather_qmm_sub_fp_default_part("Apple M6 (G18G B1)", "3f330c9770"));
  CHECK(omarchy::gather_qmm_sub_fp_default_part("Apple M6 (G18G B1)", "6f9c4c547a"));
  CHECK_FALSE(omarchy::gather_qmm_sub_fp_default_part("Apple M6 (G18G B1)", ""));
  CHECK_FALSE(omarchy::gather_qmm_sub_fp_default_part("Apple M6 (G18G B1)", "439dc032d7"));
  CHECK(omarchy::gather_qmm_sub_fp_default_part("Apple M1 (G13G B1)", ""));
  CHECK(omarchy::gather_qmm_sub_fp_default_part("Apple M4 (G16G B1)", ""));
  setenv("MLX_OMARCHY_GATHER_QMM_SUB", "0", 1);
  CHECK_FALSE(omarchy::gather_qmm_sub_fp_default_part("Apple M1 (G13G B1)", ""));
  setenv("MLX_OMARCHY_GATHER_QMM_SUB", "1", 1);
  CHECK(omarchy::gather_qmm_sub_fp_default_part("Apple M6 (G18G B1)", "3f330c9770"));
  unsetenv("MLX_OMARCHY_GATHER_QMM_SUB");
  CHECK(omarchy::gather_qmm_sub_fp_default_part("Apple M6 (G18G B1)", "3f330c9770"));
  CHECK_FALSE(omarchy::gather_qmm_sub_fp_default_part("Apple M6 (G18G B1)", ""));
  // The swiglu and combine epilogue dispatch sites share the env switches
  // but stay fail-closed on G18G for every build until they are measured.
  CHECK_FALSE(omarchy::gather_qmm_sub_fp_epilogue_default_part(
      "Apple M6 (G18G B1)", "3f330c9770"));
  CHECK_FALSE(omarchy::gather_qmm_sub_fp_epilogue_default_part(
      "Apple M6 (G18G B1)", "6f9c4c547a"));
  CHECK(omarchy::gather_qmm_sub_fp_epilogue_default_part(
      "Apple M4 (G16G B1)", ""));
  setenv("MLX_OMARCHY_GATHER_QMM_SUB_FP", "1", 1);
  CHECK(omarchy::gather_qmm_sub_fp_epilogue_default_part(
      "Apple M6 (G18G B1)", "3f330c9770"));
  unsetenv("MLX_OMARCHY_GATHER_QMM_SUB_FP");
}

TEST_CASE("qmm multi R2S32W2UpfrontFast stays blocked on G18G under every arm") {
  // QmmVecQ4MultiSubgroupBF16R2S32W2UpfrontFast is falsified (deterministic
  // garbage on Qwen3.8-2B hybrid-GDN decode groups on Honeykrisp, so the
  // defect is in the S32 build, not a driver). On G18G under the env arm it
  // also miscomputes ordinary decode: Qwen3-4B step-1 logits diverge up to
  // 35.3 absolute from the R2S16 route, which is bit-identical to default.
  // The gate refuses G18G outright so no env or future admission path can
  // arm the kernel there.
  EnvGuard guard("MLX_OMARCHY_MULTI_R2S32");
  unsetenv("MLX_OMARCHY_MULTI_R2S32");
  CHECK_FALSE(omarchy::qmm_multi_r2s32_default_part("Apple M6 (G18G B1)"));
  CHECK_FALSE(omarchy::qmm_multi_r2s32_default_part("Apple M4 (G16G B1)"));
  CHECK_FALSE(omarchy::qmm_multi_r2s32_default_part(""));
  setenv("MLX_OMARCHY_MULTI_R2S32", "1", 1);
  CHECK_FALSE(omarchy::qmm_multi_r2s32_default_part("Apple M6 (G18G B1)"));
  CHECK(omarchy::qmm_multi_r2s32_default_part("AMD RADV GFX1201"));
  CHECK(omarchy::qmm_multi_r2s32_default_part(""));
  setenv("MLX_OMARCHY_MULTI_R2S32", "0", 1);
  CHECK_FALSE(omarchy::qmm_multi_r2s32_default_part("AMD RADV GFX1201"));
  unsetenv("MLX_OMARCHY_MULTI_R2S32");
}

TEST_CASE("gather_qmm affine and q3 subgroup decodes gate G18G on the fixed driver") {
  // mesa#737's uniform-load defect is dead on the Borealis
  // 6f9c4c547a driver: the subgroup route matches the scalar kernel on
  // G18G (identical tokhash over ~1300 decode tokens; elementwise diff
  // is reassociation-level), so the affine and q3 routes default on for
  // G18G only when the driver sha is a verified-fixed build. Older or
  // sha-less drivers keep the scalar kernel (fails closed).
  EnvGuard guard("MLX_OMARCHY_GATHER_QMM_SUB");
  unsetenv("MLX_OMARCHY_GATHER_QMM_SUB");
  CHECK(omarchy::gather_qmm_sub_default_part("Apple M6 (G18G B1)", "6f9c4c547a"));
  // git-3f330c9770 admitted on the doctest battery (1790 assertions,
  // sub == scalar == host ref); the ABBA ran on 6f9c4c547a.
  CHECK(omarchy::gather_qmm_sub_default_part("Apple M6 (G18G B1)", "3f330c9770"));
  CHECK_FALSE(omarchy::gather_qmm_sub_default_part("Apple M6 (G18G B1)", ""));
  CHECK_FALSE(omarchy::gather_qmm_sub_default_part("Apple M6 (G18G B1)", "439dc032d7"));
  CHECK(omarchy::gather_qmm_sub_default_part("Apple M1 (G13G B1)", ""));
  CHECK(omarchy::gather_qmm_sub_default_part("Apple M4 (G16G B1)", ""));
  setenv("MLX_OMARCHY_GATHER_QMM_SUB", "0", 1);
  CHECK_FALSE(omarchy::gather_qmm_sub_default_part("Apple M1 (G13G B1)", "6f9c4c547a"));
  setenv("MLX_OMARCHY_GATHER_QMM_SUB", "1", 1);
  CHECK(omarchy::gather_qmm_sub_default_part("Apple M6 (G18G B1)", ""));
  unsetenv("MLX_OMARCHY_GATHER_QMM_SUB");
  CHECK(omarchy::gather_qmm_sub_default_part("Apple M6 (G18G B1)", "6f9c4c547a"));
}

TEST_CASE("G13G 64-row SG4 STEPK=32 coopmat prefill default and env overrides") {
  using mlx::core::omarchy::ComputeKernel;
  using mlx::core::omarchy::coopmat_tile_rows;
  using mlx::core::omarchy::qmm_coopmat_sg4_requested;
  using mlx::core::omarchy::qmm_coopmat_stepk_requested;
  using mlx::core::omarchy::qmm_g4_pad_ratio_kernel;
  using mlx::core::omarchy::qmm_prefill_allow_rows64;

  EnvGuard rows_guard("MLX_OMARCHY_QMM_COOPMAT_ROWS");
  EnvGuard stepk_guard("MLX_OMARCHY_QMM_COOPMAT_STEPK");
  EnvGuard p64_guard("MLX_OMARCHY_QMM_COOPMAT_P64_M");
  unsetenv("MLX_OMARCHY_QMM_COOPMAT_ROWS");
  omarchy::env_note_eval();
  unsetenv("MLX_OMARCHY_QMM_COOPMAT_STEPK");
  omarchy::env_note_eval();
  unsetenv("MLX_OMARCHY_QMM_COOPMAT_P64_M");
  omarchy::env_note_eval();

  const std::string g13g = "Apple M1 (G13G B1)";
  const std::string g16s = "Apple M4 Pro (G16S B1)";
  const std::string g14c = "Apple M2 Max (G14C B1)";
  const std::string g13c = "Apple M1 Max (G13C C0)";
  const std::string g17c = "Apple M5 Max (G17C B1)";
  const bool allow64 = qmm_prefill_allow_rows64(true, true);

  // Default G13G (M=128, n_groups=64 fills 8 cores): 64-row SG4 + STEP_K=32.
  uint32_t rows = coopmat_tile_rows(128u, 64u, named_caps(g13g), allow64);
  bool sg4 = qmm_coopmat_sg4_requested(named_caps(g13g));
  uint32_t step_k = qmm_coopmat_stepk_requested(named_caps(g13g), rows, sg4);
  CHECK(rows == 64u);
  CHECK(sg4);
  CHECK(step_k == 32u);
  CHECK(qmm_g4_pad_ratio_kernel(rows, sg4, step_k, false) ==
        ComputeKernel::QmmPrefillCoopmatSG4BF16X32FullNLdsPadK32);

  // When a small G13G grid falls back to 32 rows, STEP_K must stay 16.
  rows = coopmat_tile_rows(128u, 16u, named_caps(g13g), allow64);
  step_k = qmm_coopmat_stepk_requested(named_caps(g13g), rows, sg4);
  CHECK(rows == 32u);
  CHECK(step_k == 16u);
  CHECK(qmm_g4_pad_ratio_kernel(rows, sg4, step_k, false) ==
        ComputeKernel::QmmPrefillCoopmatBF16X32FullNLdsPad);

  // Kill switch ROWS=32 restores shipped 32-row K=16 on G13G.
  setenv("MLX_OMARCHY_QMM_COOPMAT_ROWS", "32", 1);
  omarchy::env_note_eval();
  rows = coopmat_tile_rows(128u, 64u, named_caps(g13g), allow64);
  sg4 = qmm_coopmat_sg4_requested(named_caps(g13g));
  step_k = qmm_coopmat_stepk_requested(named_caps(g13g), rows, sg4);
  CHECK(rows == 32u);
  CHECK_FALSE(sg4);
  CHECK(step_k == 16u);
  CHECK(qmm_g4_pad_ratio_kernel(rows, sg4, step_k, false) ==
        ComputeKernel::QmmPrefillCoopmatBF16X32FullNLdsPad);

  // Kill switch ROWS=64 selects M64 K=16 on G13G.
  setenv("MLX_OMARCHY_QMM_COOPMAT_ROWS", "64", 1);
  omarchy::env_note_eval();
  rows = coopmat_tile_rows(128u, 64u, named_caps(g13g), allow64);
  sg4 = qmm_coopmat_sg4_requested(named_caps(g13g));
  step_k = qmm_coopmat_stepk_requested(named_caps(g13g), rows, sg4);
  CHECK(rows == 64u);
  CHECK_FALSE(sg4);
  CHECK(step_k == 16u);
  CHECK(qmm_g4_pad_ratio_kernel(rows, sg4, step_k, false) ==
        ComputeKernel::QmmPrefillCoopmatM64BF16X32FullNLdsPad);

  // Kill switch STEPK=16 keeps 64-row SG4 at K=16 on G13G.
  unsetenv("MLX_OMARCHY_QMM_COOPMAT_ROWS");
  omarchy::env_note_eval();
  setenv("MLX_OMARCHY_QMM_COOPMAT_STEPK", "16", 1);
  omarchy::env_note_eval();
  rows = coopmat_tile_rows(128u, 64u, named_caps(g13g), allow64);
  sg4 = qmm_coopmat_sg4_requested(named_caps(g13g));
  step_k = qmm_coopmat_stepk_requested(named_caps(g13g), rows, sg4);
  CHECK(rows == 64u);
  CHECK(sg4);
  CHECK(step_k == 16u);
  CHECK(qmm_g4_pad_ratio_kernel(rows, sg4, step_k, false) ==
        ComputeKernel::QmmPrefillCoopmatSG4BF16X32FullNLdsPad);

  // Explicit opt-in STEPK=32 overrides 32-row default when asked for A/B.
  setenv("MLX_OMARCHY_QMM_COOPMAT_STEPK", "32", 1);
  omarchy::env_note_eval();
  setenv("MLX_OMARCHY_QMM_COOPMAT_ROWS", "32", 1);
  omarchy::env_note_eval();
  rows = coopmat_tile_rows(128u, 64u, named_caps(g13g), allow64);
  sg4 = qmm_coopmat_sg4_requested(named_caps(g13g));
  step_k = qmm_coopmat_stepk_requested(named_caps(g13g), rows, sg4);
  CHECK(rows == 32u);
  CHECK(step_k == 32u);
  CHECK(qmm_g4_pad_ratio_kernel(rows, sg4, step_k, false) ==
        ComputeKernel::QmmPrefillCoopmatBF16X32FullNLdsPadK32);

  // Other parts keep their existing defaults cleanly.
  unsetenv("MLX_OMARCHY_QMM_COOPMAT_ROWS");
  omarchy::env_note_eval();
  unsetenv("MLX_OMARCHY_QMM_COOPMAT_STEPK");
  omarchy::env_note_eval();
  rows = coopmat_tile_rows(128u, 64u, named_caps(g16s), allow64);
  sg4 = qmm_coopmat_sg4_requested(named_caps(g16s));
  step_k = qmm_coopmat_stepk_requested(named_caps(g16s), rows, sg4);
  CHECK(rows == 64u);
  CHECK_FALSE(sg4);
  CHECK(step_k == 32u);
  CHECK(qmm_g4_pad_ratio_kernel(rows, sg4, step_k, false) ==
        ComputeKernel::QmmPrefillCoopmatM64BF16X32FullNLdsPadK32);

  // G13C, G14C and G13G default to 128-row SG8 coalesced-W K=64 on large
  // grids (FULL_M when M % rows == 0, ragged twin otherwise), step down
  // to 64-row SG4 on smaller M/N, and honor ROWS=32 kill switch.
  rows = coopmat_tile_rows(512u, 32u, named_caps(g13g), allow64);
  sg4 = qmm_coopmat_sg4_requested(named_caps(g13g));
  step_k = qmm_coopmat_stepk_requested(named_caps(g13g), rows, sg4);
  CHECK(rows == 128u);
  CHECK(sg4);
  CHECK(step_k == 64u);
  CHECK(qmm_g4_pad_ratio_kernel(rows, sg4, step_k, false, true) ==
        ComputeKernel::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64FullM);
  CHECK(qmm_g4_pad_ratio_kernel(rows, sg4, step_k, false, false) ==
        ComputeKernel::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64);

  // Six N groups fill the 64-row grid (8*6 >= 48), but not the
  // 128-row grid (4*6 < 32).
  rows = coopmat_tile_rows(512u, 6u, named_caps(g13g), allow64);
  step_k = qmm_coopmat_stepk_requested(named_caps(g13g), rows, sg4);
  CHECK(rows == 64u);
  CHECK(step_k == 32u);
  CHECK(qmm_g4_pad_ratio_kernel(rows, sg4, step_k, false) ==
        ComputeKernel::QmmPrefillCoopmatSG4BF16X32FullNLdsPadK32);

  rows = coopmat_tile_rows(512u, 4u, named_caps(g13g), allow64);
  step_k = qmm_coopmat_stepk_requested(named_caps(g13g), rows, sg4);
  CHECK(rows == 32u);
  CHECK(step_k == 16u);
  CHECK(qmm_g4_pad_ratio_kernel(rows, sg4, step_k, false) ==
        ComputeKernel::QmmPrefillCoopmatBF16X32FullNLdsPad);

  // G13C/G14C prefer the 64-row SG4 K=64 tile below M=1024 even when the
  // 128-row grid clears the fill floor (BEY-06: +3.1..+9.7% ctx-512
  // prefill, bit-exact, vs -0.4..-8.0% at 2048+); at M >= 1024 the
  // 128-row SG8 pick is unchanged.
  rows = coopmat_tile_rows(512u, 32u, named_caps(g13c), allow64);
  sg4 = qmm_coopmat_sg4_requested(named_caps(g13c));
  step_k = qmm_coopmat_stepk_requested(named_caps(g13c), rows, sg4);
  CHECK(rows == 64u);
  CHECK(sg4);
  CHECK(step_k == 64u);
  CHECK(qmm_g4_pad_ratio_kernel(rows, sg4, step_k, false, true) ==
        ComputeKernel::QmmPrefillCoopmatSG4BF16X32FullNLdsPadK64FullM);
  CHECK(qmm_g4_pad_ratio_kernel(rows, sg4, step_k, false, false) ==
        ComputeKernel::QmmPrefillCoopmatSG4BF16X32FullNLdsPadK64);

  rows = coopmat_tile_rows(2048u, 32u, named_caps(g13c), allow64);
  step_k = qmm_coopmat_stepk_requested(named_caps(g13c), rows, sg4);
  CHECK(rows == 128u);
  CHECK(step_k == 64u);
  CHECK(qmm_g4_pad_ratio_kernel(rows, sg4, step_k, false, true) ==
        ComputeKernel::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64FullM);

  rows = coopmat_tile_rows(256u, 32u, named_caps(g13c), allow64);
  step_k = qmm_coopmat_stepk_requested(named_caps(g13c), rows, sg4);
  CHECK(rows == 64u);
  CHECK(step_k == 64u);
  CHECK(qmm_g4_pad_ratio_kernel(rows, sg4, step_k, false, true) ==
        ComputeKernel::QmmPrefillCoopmatSG4BF16X32FullNLdsPadK64FullM);
  CHECK(qmm_g4_pad_ratio_kernel(rows, sg4, step_k, false, false, true) ==
        ComputeKernel::QmmPrefillCoopmatSG4BF16X32FullNLdsPadK64ShiftM);

  // Ragged-M twins: M >= rows with M % rows != 0 (mlx-lm M = ctx - 1) take the
  // shift-back builds; aligned M keeps the untouched FullM SPIR-V; an M below
  // one tile, or the env kill switch, keep the staged tail build.
  unsetenv("MLX_OMARCHY_QMM_SHIFT_FM");
  omarchy::env_note_eval();
  CHECK(mlx::core::omarchy::qmm_shift_m_eligible(511u, 128u));
  CHECK(mlx::core::omarchy::qmm_shift_m_eligible(2047u, 128u));
  CHECK(mlx::core::omarchy::qmm_shift_m_eligible(65u, 64u));
  CHECK_FALSE(mlx::core::omarchy::qmm_shift_m_eligible(512u, 128u));
  CHECK_FALSE(mlx::core::omarchy::qmm_shift_m_eligible(2048u, 128u));
  CHECK_FALSE(mlx::core::omarchy::qmm_shift_m_eligible(127u, 128u));
  CHECK_FALSE(mlx::core::omarchy::qmm_shift_m_eligible(63u, 64u));
  CHECK_FALSE(mlx::core::omarchy::qmm_shift_m_eligible(511u, 0u));
  CHECK(qmm_g4_pad_ratio_kernel(128u, true, 64u, false, false, true) ==
        ComputeKernel::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64ShiftM);
  CHECK(qmm_g4_pad_ratio_kernel(128u, true, 64u, false, true, false) ==
        ComputeKernel::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64FullM);
  CHECK(qmm_g4_pad_ratio_kernel(128u, true, 64u, false, false, false) ==
        ComputeKernel::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64);
  setenv("MLX_OMARCHY_QMM_SHIFT_FM", "0", 1);
  omarchy::env_note_eval();
  CHECK_FALSE(mlx::core::omarchy::qmm_shift_m_eligible(511u, 128u));
  CHECK_FALSE(mlx::core::omarchy::qmm_shift_m_eligible(65u, 64u));
  unsetenv("MLX_OMARCHY_QMM_SHIFT_FM");
  omarchy::env_note_eval();
  CHECK(qmm_g4_pad_ratio_kernel(rows, sg4, step_k, false, false) ==
        ComputeKernel::QmmPrefillCoopmatSG4BF16X32FullNLdsPadK64);

  // G14C (38 cores): the same prefer-64 gate holds at M=512 (n_groups
  // 80 and 32 both take 64-row SG4 K=64); at M >= 1024 the fill floor
  // governs again - wide grids take 128-row SG8 and narrow ones step
  // down to 64-row SG4.
  rows = coopmat_tile_rows(512u, 80u, named_caps(g14c), allow64);
  sg4 = qmm_coopmat_sg4_requested(named_caps(g14c));
  step_k = qmm_coopmat_stepk_requested(named_caps(g14c), rows, sg4);
  CHECK(rows == 64u);
  CHECK(sg4);
  CHECK(step_k == 64u);
  CHECK(qmm_g4_pad_ratio_kernel(rows, sg4, step_k, false, true) ==
        ComputeKernel::QmmPrefillCoopmatSG4BF16X32FullNLdsPadK64FullM);

  rows = coopmat_tile_rows(512u, 32u, named_caps(g14c), allow64);
  step_k = qmm_coopmat_stepk_requested(named_caps(g14c), rows, sg4);
  CHECK(rows == 64u);
  CHECK(step_k == 64u);
  CHECK(qmm_g4_pad_ratio_kernel(rows, sg4, step_k, false, true) ==
        ComputeKernel::QmmPrefillCoopmatSG4BF16X32FullNLdsPadK64FullM);

  rows = coopmat_tile_rows(2048u, 80u, named_caps(g14c), allow64);
  step_k = qmm_coopmat_stepk_requested(named_caps(g14c), rows, sg4);
  CHECK(rows == 128u);
  CHECK(step_k == 64u);
  CHECK(qmm_g4_pad_ratio_kernel(rows, sg4, step_k, false, true) ==
        ComputeKernel::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64FullM);

  // P64_M env: 0 restores the shipped 128-row pick at M=512 on the Max
  // parts; a larger threshold extends prefer-64 past the default gate;
  // non-Max parts are untouched (G13G keeps its 128-row receipt pick).
  setenv("MLX_OMARCHY_QMM_COOPMAT_P64_M", "0", 1);
  omarchy::env_note_eval();
  CHECK(coopmat_tile_rows(512u, 32u, named_caps(g13c), allow64) == 128u);
  CHECK(coopmat_tile_rows(512u, 80u, named_caps(g14c), allow64) == 128u);
  setenv("MLX_OMARCHY_QMM_COOPMAT_P64_M", "4096", 1);
  omarchy::env_note_eval();
  CHECK(coopmat_tile_rows(2048u, 80u, named_caps(g14c), allow64) == 64u);
  CHECK(coopmat_tile_rows(2048u, 32u, named_caps(g13g), allow64) == 128u);
  unsetenv("MLX_OMARCHY_QMM_COOPMAT_P64_M");
  omarchy::env_note_eval();
  CHECK(coopmat_tile_rows(512u, 32u, named_caps(g13g), allow64) == 128u);
  // G17C has no prefer-64 gate either: the capability probe admits the
  // 128-row pick, its own fill floor (4*32 < 38*4) is what steps it
  // down to 64 here.
  CHECK(coopmat_tile_rows(512u, 32u, named_caps(g17c), allow64) == 64u);
  CHECK(coopmat_tile_rows(2048u, 80u, named_caps(g17c), allow64) == 128u);

  setenv("MLX_OMARCHY_QMM_COOPMAT_ROWS", "32", 1);
  omarchy::env_note_eval();
  for (const std::string& maxpart : {g13c, g14c, g13g}) {
    rows = coopmat_tile_rows(512u, 80u, named_caps(maxpart), allow64);
    sg4 = qmm_coopmat_sg4_requested(named_caps(maxpart));
    step_k = qmm_coopmat_stepk_requested(named_caps(maxpart), rows, sg4);
    CHECK(rows == 32u);
    CHECK_FALSE(sg4);
    CHECK(step_k == 16u);
    CHECK(qmm_g4_pad_ratio_kernel(rows, sg4, step_k, false) ==
          ComputeKernel::QmmPrefillCoopmatBF16X32FullNLdsPad);
  }
  unsetenv("MLX_OMARCHY_QMM_COOPMAT_ROWS");
  omarchy::env_note_eval();

  // G17C is unlisted in the measured table: the capability probe
  // (DEC-17) now reports it SG4-eligible (an f32 8x8x8 part with room
  // for 128-lane workgroups), but at this 2x64 grid the fill gate
  // still keeps it on the 32-row tile and the kernel is the same
  // either way - the flags only bind when a 64-row grid wins.
  for (const std::string& keep32 : {g17c}) {
    rows = coopmat_tile_rows(128u, 64u, named_caps(keep32), allow64);
    sg4 = qmm_coopmat_sg4_requested(named_caps(keep32));
    step_k = qmm_coopmat_stepk_requested(named_caps(keep32), rows, sg4);
    CHECK(rows == 32u);
    CHECK(sg4);
    CHECK(step_k == 16u);
    CHECK(qmm_g4_pad_ratio_kernel(rows, sg4, step_k, false) ==
          ComputeKernel::QmmPrefillCoopmatBF16X32FullNLdsPad);
  }

  // Staged-x (Xbf16) twins of every pick above: one canonical build
  // per (sg4, step_k) - the x_s stage zero-fills past matrix_m, so the
  // FullM/ShiftM tail variants collapse; the 128-row staged route is
  // the SG8 STEP_K=32 build (no K64 staged twin fits 32 KiB shared).
  using mlx::core::omarchy::qmm_g4_pad_staged_kernel;
  CHECK(qmm_g4_pad_staged_kernel(64u, true, 64u) ==
        ComputeKernel::QmmPrefillCoopmatSG4BF16Xbf16FullNLdsPadK64);
  CHECK(qmm_g4_pad_staged_kernel(64u, true, 32u) ==
        ComputeKernel::QmmPrefillCoopmatSG4BF16Xbf16FullNLdsPadK32);
  CHECK(qmm_g4_pad_staged_kernel(64u, true, 16u) ==
        ComputeKernel::QmmPrefillCoopmatSG4BF16Xbf16FullNLdsPad);
  CHECK(qmm_g4_pad_staged_kernel(64u, false, 32u) ==
        ComputeKernel::QmmPrefillCoopmatM64BF16Xbf16FullNLdsPadK32);
  CHECK(qmm_g4_pad_staged_kernel(64u, false, 16u) ==
        ComputeKernel::QmmPrefillCoopmatM64BF16Xbf16FullNLdsPad);
  CHECK(qmm_g4_pad_staged_kernel(128u, true, 64u) ==
        ComputeKernel::QmmPrefillCoopmatSG8BF16Xbf16FullNLdsPadK32);
  CHECK(qmm_g4_pad_staged_kernel(128u, false, 64u) ==
        ComputeKernel::QmmPrefillCoopmatSG8BF16Xbf16FullNLdsPadK32);
}

TEST_CASE("G13C/G13G n-fastest RASTER_GM=1 twin default and env overrides") {
  using mlx::core::omarchy::ComputeKernel;
  using mlx::core::omarchy::qmm_g4_pad_ratio_kernel;
  using mlx::core::omarchy::qmm_k64_n1_requested;
  EnvGuard n1_guard("MLX_OMARCHY_QMM_N1");
  unsetenv("MLX_OMARCHY_QMM_N1");
  omarchy::env_note_eval();

  // The GM=4 raster keeps four row bands of A live per wave
  // (4 * 128 * K * 4B); at K >= 8192 that live set thrashes the f32 A
  // panel on G13C and G13G, so deep-K 128-row SG8 K64 GEMMs take the
  // n-fastest GM=1 twin. Below 8192 and on unmeasured parts the shipped
  // GM=4 pick stands.
  const std::string g13c = "Apple M1 Max (G13C)";
  const std::string g13g = "Apple M1 (G13G B1)";
  CHECK(qmm_k64_n1_requested(g13c, 8192u));
  CHECK(qmm_k64_n1_requested(g13c, 9728u));
  CHECK_FALSE(qmm_k64_n1_requested(g13c, 4096u));
  CHECK(qmm_k64_n1_requested(g13g, 9728u));
  CHECK(qmm_k64_n1_requested(g13g, 8192u));
  CHECK_FALSE(qmm_k64_n1_requested(g13g, 6144u));
  CHECK_FALSE(qmm_k64_n1_requested("Apple M2 Max (G14C)", 9728u));
  CHECK_FALSE(qmm_k64_n1_requested("Apple M1 Pro (G13S)", 9728u));

  // The twin binds only inside the 128-row K64 family and mirrors the
  // FullM/ShiftM split.
  CHECK(qmm_g4_pad_ratio_kernel(128u, true, 64u, false, true, false, true) ==
        ComputeKernel::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64FullMN1);
  CHECK(qmm_g4_pad_ratio_kernel(128u, true, 64u, false, false, true, true) ==
        ComputeKernel::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64ShiftMN1);
  CHECK(qmm_g4_pad_ratio_kernel(128u, true, 64u, false, true, false, false) ==
        ComputeKernel::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64FullM);
  CHECK(qmm_g4_pad_ratio_kernel(64u, true, 64u, false, true, false, true) ==
        ComputeKernel::QmmPrefillCoopmatSG4BF16X32FullNLdsPadK64FullM);

  // Ragged M with the shift path disabled (MLX_OMARCHY_QMM_SHIFT_FM=0)
  // has no N1 tile: neither twin is a staged-tail build, so a FullM pick
  // would read past the activation. The pick falls back to the GM=4
  // staged-tail K64 kernel.
  CHECK(qmm_g4_pad_ratio_kernel(128u, true, 64u, false, false, false, true) ==
        ComputeKernel::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64);
  EnvGuard shift_guard("MLX_OMARCHY_QMM_SHIFT_FM");
  setenv("MLX_OMARCHY_QMM_SHIFT_FM", "0", 1);
  omarchy::env_note_eval();
  CHECK_FALSE(mlx::core::omarchy::qmm_shift_m_eligible(2047u, 128u));
  CHECK(qmm_g4_pad_ratio_kernel(
            128u,
            true,
            64u,
            false,
            (2047u % 128u) == 0u,
            mlx::core::omarchy::qmm_shift_m_eligible(2047u, 128u),
            true) == ComputeKernel::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64);
  setenv("MLX_OMARCHY_QMM_SHIFT_FM", "1", 1);
  omarchy::env_note_eval();
  CHECK(qmm_g4_pad_ratio_kernel(
            128u,
            true,
            64u,
            false,
            (2047u % 128u) == 0u,
            mlx::core::omarchy::qmm_shift_m_eligible(2047u, 128u),
            true) ==
        ComputeKernel::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64ShiftMN1);

  // Env override: 1 opts any device in, 0 restores GM=4.
  setenv("MLX_OMARCHY_QMM_N1", "1", 1);
  omarchy::env_note_eval();
  CHECK(qmm_k64_n1_requested("Apple M2 Max (G14C)", 9728u));
  CHECK(qmm_k64_n1_requested(g13c, 4096u));
  setenv("MLX_OMARCHY_QMM_N1", "0", 1);
  omarchy::env_note_eval();
  CHECK_FALSE(qmm_k64_n1_requested(g13c, 9728u));
  CHECK_FALSE(qmm_k64_n1_requested(g13g, 9728u));
}

TEST_CASE("QmmPrefillCoopmatSG8 K64 N1 raster twin is bit-identical to GM=4") {
  if (!compute_available()) {
    return;
  }
  const auto& caps = omarchy::device(0).capabilities();
  if (!caps.cooperative_matrix_f32_8 || caps.subgroup_size != 32u) {
    skip("no f32 8x8x8 cooperative matrix; SG8 K64 route unavailable");
    return;
  }
  Stream stream = gpu_stream();
  EnvGuard n1_guard("MLX_OMARCHY_QMM_N1");

  // m=2048 n=2560 k=9728 mirrors the 4-bit down projection: the default
  // pick is the 128-row SG8 K64 FullM build, and MLX_OMARCHY_QMM_N1=1
  // swaps in the n-fastest RASTER_GM=1 twin on any coopmat part.
  const int m = 2048, n = 2560, k = 9728, group_size = 64, bits = 4;
  std::mt19937 gen(0x9d1);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
  std::vector<float> matrix(static_cast<size_t>(n) * k);
  std::vector<float> x_values(static_cast<size_t>(m) * k);
  for (auto& v : matrix) v = dist(gen);
  for (auto& v : x_values) v = dist(gen);
  HostQuantizedWeights host =
      host_affine_quantize(matrix, n, k, group_size, bits);
  std::vector<float> scales_rt =
      round_trip(stream, host.scales, bfloat16);
  std::vector<float> biases_rt =
      round_trip(stream, host.biases, bfloat16);

  const int words_per_row = k * bits / 32;
  const int groups_per_row = k / group_size;
  // bf16 activation: the coopmat prefill route requires an f16/bf16
  // output, so an f32 x falls through to QmmTileF32 on both arms and the
  // parity claim would be untested.
  array x = astype(
      array(x_values.begin(), Shape{m, k}, float32), bfloat16, stream);
  array w_words(host.words.begin(), Shape{n, words_per_row}, uint32);
  array scales(scales_rt.begin(), Shape{n, groups_per_row}, bfloat16);
  array biases(biases_rt.begin(), Shape{n, groups_per_row}, bfloat16);

  auto run = [&](const char* env_val) {
    setenv("MLX_OMARCHY_QMM_N1", env_val, 1);
    omarchy::env_note_eval();
    array out = quantized_matmul(
        x, w_words, scales, biases, true, group_size, bits, "affine", std::nullopt,
        stream);
    out.eval();
    omarchy::get_command_encoder(stream).synchronize();
    REQUIRE_MESSAGE(evaluation_error(out).empty(), evaluation_error(out));
    const int64_t dispatched =
        omarchy::trace::counters().last_dispatched_kernel.load();
    return std::pair{readback_f32(stream, out), dispatched};
  };

  const auto gm4 = run("0");
  const auto n1 = run("1");
  CHECK_MESSAGE(
      gm4.second != n1.second,
      "GM=4 and N=1 arms dispatched the same kernel; the parity claim is untested");
  REQUIRE_EQ(gm4.first.size(), n1.first.size());
  for (size_t i = 0; i < gm4.first.size(); ++i) {
    REQUIRE(gm4.first[i] == n1.first[i]);
  }
}

TEST_CASE("load-ahead prefill tiles: default parts, env override, kernel map") {
  using K = mlx::core::omarchy::ComputeKernel;
  using mlx::core::omarchy::qmm_load_ahead_kernel;
  EnvGuard guard("MLX_OMARCHY_QMM_LOAD_AHEAD");
  const std::string g13g = "Apple M1 (G13G B1)";
  const std::string g13c = "Apple M1 Max (G13C C0)";
  const std::string g14c = "Apple M2 Max (G14C B1)";
  const std::string g16s = "Apple M4 Pro (G16S B1)";
  struct Twin {
    K shipped, ahead;
    bool on_g13g, on_g13c, on_g14c;
  };
  const Twin twins[] = {
      {K::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64FullM,
       K::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64FullMAhead, true, true, true},
      {K::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64ShiftM,
       K::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64ShiftMAhead, true, true, true},
      {K::QmmPrefillCoopmatSG4BF16X32FullNLdsPadK64FullM,
       K::QmmPrefillCoopmatSG4BF16X32FullNLdsPadK64FullMAhead, false, true, true},
      {K::QmmPrefillCoopmatSG4BF16X32FullNLdsPadK64ShiftM,
       K::QmmPrefillCoopmatSG4BF16X32FullNLdsPadK64ShiftMAhead, false, true, true},
      {K::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64FullMN1,
       K::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64FullMN1Ahead, true, true, false},
      {K::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64ShiftMN1,
       K::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64ShiftMN1Ahead, true, true, false},
      {K::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64Swiglu,
       K::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64SwigluAhead, true, true, false},
      {K::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64SwigluShiftM,
       K::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64SwigluShiftMAhead, true, true, false}};
  for (const auto& t : twins) {
    CAPTURE(static_cast<int>(t.shipped));
    unsetenv("MLX_OMARCHY_QMM_LOAD_AHEAD");
    omarchy::env_note_eval();
    CHECK(qmm_load_ahead_kernel(g13g, t.shipped) == (t.on_g13g ? t.ahead : t.shipped));
    CHECK(qmm_load_ahead_kernel(g13c, t.shipped) == (t.on_g13c ? t.ahead : t.shipped));
    CHECK(qmm_load_ahead_kernel(g14c, t.shipped) == (t.on_g14c ? t.ahead : t.shipped));
    CHECK(qmm_load_ahead_kernel(g16s, t.shipped) == t.shipped);
    setenv("MLX_OMARCHY_QMM_LOAD_AHEAD", "0", 1);
    omarchy::env_note_eval();
    for (const auto& part : {g13g, g13c, g14c}) {
      CHECK(qmm_load_ahead_kernel(part, t.shipped) == t.shipped);
    }
    setenv("MLX_OMARCHY_QMM_LOAD_AHEAD", "1", 1);
    omarchy::env_note_eval();
    CHECK(qmm_load_ahead_kernel(g16s, t.shipped) == t.ahead);
    setenv("MLX_OMARCHY_QMM_LOAD_AHEAD", "2", 1);
    omarchy::env_note_eval();
    const K weights_ahead =
        t.shipped == K::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64FullM
        ? K::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64FullMWAhead
        : t.shipped == K::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64ShiftM
        ? K::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64ShiftMWAhead
        : t.ahead;
    CHECK(qmm_load_ahead_kernel(g14c, t.shipped) == weights_ahead);
  }
  // Builds without a twin pass through: a staged-tail pick must not lose its
  // bounds handling.
  CHECK(qmm_load_ahead_kernel(g14c, K::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64) ==
        K::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64);
}

TEST_CASE("QmmPrefillCoopmat load-ahead tiles are bit-identical to coopMatLoad") {
  if (!compute_available()) {
    return;
  }
  const auto& caps = omarchy::device(0).capabilities();
  if (!caps.cooperative_matrix_f32_8 || caps.subgroup_size != 32u) {
    skip("no f32 8x8x8 cooperative matrix; K64 tiles unavailable");
    return;
  }
  Stream stream = gpu_stream();
  EnvGuard ahead_guard("MLX_OMARCHY_QMM_LOAD_AHEAD");
  EnvGuard rows_guard("MLX_OMARCHY_QMM_COOPMAT_ROWS");
  EnvGuard step_guard("MLX_OMARCHY_QMM_COOPMAT_STEPK");
  EnvGuard n1_guard("MLX_OMARCHY_QMM_N1");
  setenv("MLX_OMARCHY_QMM_COOPMAT_STEPK", "64", 1);

  const int n = 2560, k = 1024, group_size = 64, bits = 4;
  std::mt19937 gen(0xa4ead);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
  std::vector<float> matrix(static_cast<size_t>(n) * k);
  for (auto& v : matrix) v = dist(gen);
  HostQuantizedWeights host = host_affine_quantize(matrix, n, k, group_size, bits);
  std::vector<float> scales_rt = round_trip(stream, host.scales, bfloat16);
  std::vector<float> biases_rt = round_trip(stream, host.biases, bfloat16);
  array w_words(host.words.begin(), Shape{n, k * bits / 32}, uint32);
  array scales(scales_rt.begin(), Shape{n, k / group_size}, bfloat16);
  array biases(biases_rt.begin(), Shape{n, k / group_size}, bfloat16);

  // Whole tiles, then a last tile shifted back over the previous one. Each arm
  // must run the tile named here: two arms that differ could both be the GM=4
  // pair where the N1 pair is meant.
  using K = omarchy::ComputeKernel;
  struct Tile {
    const char* rows;
    const char* n1;
    K whole, whole_ahead, ragged, ragged_ahead;
  };
  const Tile tiles[] = {
      {"128sg8", "0",
       K::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64FullM,
       K::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64FullMAhead,
       K::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64ShiftM,
       K::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64ShiftMAhead},
      {"128sg8", "1",
       K::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64FullMN1,
       K::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64FullMN1Ahead,
       K::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64ShiftMN1,
       K::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64ShiftMN1Ahead},
      {"64sg4", "0",
       K::QmmPrefillCoopmatSG4BF16X32FullNLdsPadK64FullM,
       K::QmmPrefillCoopmatSG4BF16X32FullNLdsPadK64FullMAhead,
       K::QmmPrefillCoopmatSG4BF16X32FullNLdsPadK64ShiftM,
       K::QmmPrefillCoopmatSG4BF16X32FullNLdsPadK64ShiftMAhead}};
  for (const auto& [rows, n1, whole, whole_ahead, ragged, ragged_ahead] : tiles) {
    setenv("MLX_OMARCHY_QMM_N1", n1, 1);
    for (const int m : {2048, 2047, 1025}) {
      CAPTURE(rows);
      CAPTURE(n1);
      CAPTURE(m);
      setenv("MLX_OMARCHY_QMM_COOPMAT_ROWS", rows, 1);
      std::vector<float> x_values(static_cast<size_t>(m) * k);
      for (auto& v : x_values) v = dist(gen);
      array x = astype(
          array(x_values.begin(), Shape{m, k}, float32), bfloat16, stream);
      auto run = [&](const char* ahead) {
        setenv("MLX_OMARCHY_QMM_LOAD_AHEAD", ahead, 1);
        omarchy::env_note_eval();
        array out = quantized_matmul(
            x, w_words, scales, biases, true, group_size, bits, "affine",
            std::nullopt, stream);
        out.eval();
        omarchy::get_command_encoder(stream).synchronize();
        REQUIRE_MESSAGE(evaluation_error(out).empty(), evaluation_error(out));
        const int64_t dispatched =
            omarchy::trace::counters().last_dispatched_kernel.load();
        return std::pair{readback_f32(stream, out), dispatched};
      };
      const auto shipped = run("0");
      const auto ahead = run("1");
      const bool full_m = m % 128 == 0;
      CHECK_EQ(shipped.second, static_cast<int64_t>(full_m ? whole : ragged));
      CHECK_EQ(
          ahead.second,
          static_cast<int64_t>(full_m ? whole_ahead : ragged_ahead));
      REQUIRE_EQ(shipped.first.size(), ahead.first.size());
      // Compare bits: float == takes -0 and +0 as equal. The shipped tile
      // returns no NaN here, so a tripped lane-layout guard differs too.
      size_t differing = 0;
      for (size_t i = 0; i < shipped.first.size(); ++i) {
        differing +=
            std::memcmp(&shipped.first[i], &ahead.first[i], sizeof(float)) != 0;
      }
      CHECK(differing == 0u);
      // The 128-row GM=4 tiles have a second twin, with the weights requested
      // early as well.
      if (std::string(rows) == "128sg8" && std::string(n1) == "0") {
        const auto weights = run("2");
        CHECK_EQ(
            weights.second,
            static_cast<int64_t>(
                m % 128 == 0
                    ? omarchy::ComputeKernel::
                          QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64FullMWAhead
                    : omarchy::ComputeKernel::
                          QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64ShiftMWAhead));
        REQUIRE_EQ(shipped.first.size(), weights.first.size());
        CHECK(
            std::memcmp(
                shipped.first.data(),
                weights.first.data(),
                shipped.first.size() * sizeof(float)) == 0);
      }
    }
  }
}

TEST_CASE("QmmPrefillCoopmat tile family selects by capability not name") {
  using mlx::core::omarchy::coopmat_tile_rows;
  using mlx::core::omarchy::qmm_bf16w_default_part;
  using mlx::core::omarchy::qmm_coopmat_rows128_requested;
  using mlx::core::omarchy::qmm_coopmat_rows64_requested;
  using mlx::core::omarchy::qmm_coopmat_sg4_requested;
  using mlx::core::omarchy::qmm_coopmat_stepk_requested;
  using mlx::core::omarchy::CoopmatShape;
  using mlx::core::omarchy::CoopmatScope;
  using mlx::core::omarchy::CoopmatType;

  // A discrete part that advertises the fp32 8x8x8 subgroup shape under
  // a 32-lane subgroup, a 256-lane workgroup and shared memory for the
  // K=64 tile takes the measured-good defaults with no name entry
  // (DEC-17 no-gating).
  omarchy::CapabilityReport discrete_f32 = named_caps("RDNA4 discrete probe");
  discrete_f32.max_compute_shared_memory_size = 49152u;
  CHECK(qmm_coopmat_rows128_requested(discrete_f32));
  CHECK(qmm_coopmat_rows64_requested(discrete_f32));
  CHECK(qmm_coopmat_sg4_requested(discrete_f32));
  CHECK(qmm_coopmat_stepk_requested(discrete_f32, 64u, true) == 64u);
  CHECK(qmm_coopmat_stepk_requested(discrete_f32, 128u, true) == 64u);
  // Unknown core count (cores == 0) takes the wide tile whenever the
  // request passes: the fill gate cannot refuse what it cannot count.
  CHECK(coopmat_tile_rows(512u, 32u, discrete_f32, true) == 128u);
  CHECK(coopmat_tile_rows(128u, 64u, discrete_f32, true) == 64u);
  // An fp32-coopmat part prefers the single-kernel route, so the
  // two-pass bf16w default is off.
  CHECK_FALSE(qmm_bf16w_default_part(discrete_f32));

  // RADV profile: wave64 subgroup, no fp32 8x8x8 shape. The family
  // probe refuses every tile pick even though workgroup and shared
  // memory would admit it - the subgroup width is the binding gate.
  omarchy::CapabilityReport radv;
  radv.device_name = "AMD Radeon (RADV probe)";
  radv.subgroup_size = 64u;
  radv.max_compute_work_group_invocations = 1024u;
  radv.max_compute_work_group_size = {1024u, 1024u, 1024u};
  radv.max_compute_shared_memory_size = 65536u;
  radv.cooperative_matrix_f32_8 = false;
  radv.cooperative_matrix_bf16 = true;
  CHECK_FALSE(qmm_coopmat_rows128_requested(radv));
  CHECK_FALSE(qmm_coopmat_rows64_requested(radv));
  CHECK_FALSE(qmm_coopmat_sg4_requested(radv));
  CHECK(qmm_coopmat_stepk_requested(radv, 64u, true) == 16u);
  CHECK(coopmat_tile_rows(512u, 32u, radv, true) == 32u);
  // A bf16 shape exists, so a single-kernel coopmat route is reachable
  // and the two-pass default stays off.
  CHECK_FALSE(qmm_bf16w_default_part(radv));

  // A wave64 part that DOES advertise the fp32 8x8x8 shape still
  // refuses: the tile shaders assume a 32-lane subgroup.
  omarchy::CapabilityReport wave64_f32 = radv;
  wave64_f32.cooperative_matrix_f32_8 = true;
  CHECK_FALSE(qmm_coopmat_rows128_requested(wave64_f32));
  CHECK_FALSE(qmm_coopmat_rows64_requested(wave64_f32));
  CHECK_FALSE(qmm_coopmat_sg4_requested(wave64_f32));

  // ANV / Intel Arc Pro B60 (BMG G21) profile: subgroup 32, bf16
  // 8x16x16 XMX shape, no fp32 8x8x8 - the tile family stays off and
  // the Intel single-kernel route owns prefill.
  omarchy::CapabilityReport anv;
  anv.device_name = "Intel Arc Pro B60 (ANV probe)";
  anv.subgroup_size = 32u;
  anv.max_compute_work_group_invocations = 1024u;
  anv.max_compute_work_group_size = {1024u, 1024u, 1024u};
  anv.max_compute_shared_memory_size = 49152u;
  anv.cooperative_matrix_bf16 = true;
  CHECK_FALSE(qmm_coopmat_rows128_requested(anv));
  CHECK_FALSE(qmm_coopmat_rows64_requested(anv));
  CHECK_FALSE(qmm_coopmat_sg4_requested(anv));
  CHECK(coopmat_tile_rows(512u, 32u, anv, true) == 32u);
  CHECK_FALSE(qmm_bf16w_default_part(anv));

  // NVIDIA profile (RTX 5060 Ti class): subgroup 32, 16x16x16 f16
  // coopmat shape, no fp32 8x8x8, 48 KiB shared - the CMAT16 route
  // owns qmm prefill and the fp32 tile family stays off.
  omarchy::CapabilityReport nv;
  nv.device_name = "NVIDIA GeForce RTX (probe)";
  nv.subgroup_size = 32u;
  nv.max_compute_work_group_invocations = 1024u;
  nv.max_compute_work_group_size = {1024u, 1024u, 1024u};
  nv.max_compute_shared_memory_size = 49152u;
  nv.cooperative_matrix_shapes.push_back(
      mlx::core::omarchy::qmm_prefill_coopmat_shape_f16x16());
  CHECK_FALSE(qmm_coopmat_rows128_requested(nv));
  CHECK_FALSE(qmm_coopmat_rows64_requested(nv));
  CHECK_FALSE(qmm_coopmat_sg4_requested(nv));
  CHECK(coopmat_tile_rows(512u, 32u, nv, true) == 32u);
  CHECK_FALSE(qmm_bf16w_default_part(nv));

  // A part with no coopmat route at all (no advertised shape) keeps
  // the two-pass default; the bf16w gate cannot open there anyway.
  omarchy::CapabilityReport bare;
  bare.device_name = "no-coopmat probe";
  CHECK(qmm_bf16w_default_part(bare));

  // Measured exceptions keep their picks under the new signatures:
  // G16S is the two-pass part, G13C the single-kernel part.
  CHECK(qmm_bf16w_default_part(named_caps("Apple M4 Pro (G16S B1)")));
  CHECK_FALSE(
      qmm_bf16w_default_part(named_caps("Apple M1 Max (G13C C0)")));
}

TEST_CASE("MatmulBF16Coopmat alpha==1 stays bit-identical to the pre-fix drain") {
  if (!compute_available()) {
    return;
  }
  const auto& caps = omarchy::device(0).capabilities();
  const bool coopmat_device =
      caps.cooperative_matrix_f32_8 && caps.subgroup_size == 32;
  if (!coopmat_device || std::getenv("MLX_OMARCHY_NO_COOPMAT") != nullptr) {
    skip(
        "alpha==1 bit pin exercises MatmulBF16Coopmat (subgroup 32 +"
        " cooperative_matrix_f32_8); other devices run the untouched"
        " non-coopmat kernel.");
    return;
  }
  Stream stream = gpu_stream();
  struct Pin {
    int m, k, n;
    uint64_t digest;
  };
  const Pin pins[] = {
      {32, 16, 32, 0xb2f727a0b237bd3cull},
      {64, 32, 64, 0x0810652b84898613ull},
      {96, 64, 96, 0xa0fe9153f643412full},
      {128, 8, 64, 0x72c6181aaaa64c3full},
  };
  for (const auto& pin : pins) {
    auto a_data = alpha1_pattern((size_t)pin.m * pin.k, 700 + pin.m);
    auto b_data =
        alpha1_pattern((size_t)pin.k * pin.n, 700 + pin.m + 101);
    array a = astype(
        array(a_data.begin(), Shape{pin.m, pin.k}, float32), bfloat16,
        stream);
    array b = astype(
        array(b_data.begin(), Shape{pin.k, pin.n}, float32), bfloat16,
        stream);
    auto out = matmul(a, b, stream);
    out.eval();
    synchronize(stream);
    const uint16_t* bits = out.data<uint16_t>();
    uint64_t digest = alpha1_fnv1a64(bits, out.size() * 2);
    if (digest != pin.digest) {
      std::cout << "  [alpha1-pin] mat " << pin.m << "x" << pin.k << "x"
                << pin.n << " got=0x" << std::hex << digest << " want=0x"
                << pin.digest << std::dec << "\n";
    }
    CHECK_EQ(digest, pin.digest);
  }
}

// ---------------------------------------------------------------------------
// Prefill-axes twins (receipts/2026-10-03-prefill-axes): the rasterization
// order and issue-quality variants of the X32 FullN prefill route must be
// byte-identical to the shipped route on every shape they can be selected
// for - odd M across 16..2048 and the K,N of the pinned 2B/4B/9B models.
// The Qwen3.8-class snapshots are bf16-hybrid (q4/g64, bf16 scales/biases),
// exactly the route the variants twin. Each arm reruns the same tree with
// one env set; the outputs must be bit-equal (a workgroup-to-tile remap or
// a shared A-tile load never touches a per-output ascending-k chain).
// The landed default (multi-row-tile grids -> G4 order) is itself an arm
// against the shipped mapping. Routing itself (which kernel id each env
// selects) is proven per arm in the on-device GPU_PROFILE dispatch
// census, not here.
TEST_CASE("qmm prefill axes twins are bit-identical to the shipped route") {
  if (!compute_available()) {
    return;
  }
  const auto& caps = omarchy::device(0).capabilities();
  const bool coopmat_device =
      caps.cooperative_matrix_f32_8 && caps.subgroup_size == 32;
  if (!coopmat_device || std::getenv("MLX_OMARCHY_NO_COOPMAT") != nullptr) {
    skip("prefill-axes twins run on the coopmat X32 route only");
    return;
  }
  Stream stream = gpu_stream();
  // Every arm below is an X_F32 direct-load twin of the 32-row FullN
  // build; under the default-on staged-x route they would all enter
  // xbf16_staged and compare the staged kernel against itself. Pin the
  // widen route so the twins keep comparing what they were written for.
  const char* saved_xbf16 = std::getenv("MLX_OMARCHY_QMM_XBF16");
  const std::string saved_xbf16_s = saved_xbf16 != nullptr ? saved_xbf16 : "";
  setenv("MLX_OMARCHY_QMM_XBF16", "0", 1);
  const char* saved_cmat8_f16 = std::getenv("MLX_OMARCHY_QMM_CMAT8_F16");
  const std::string saved_cmat8_f16_s =
      saved_cmat8_f16 != nullptr ? saved_cmat8_f16 : "";
  setenv("MLX_OMARCHY_QMM_CMAT8_F16", "0", 1);
  omarchy::env_note_eval();

  constexpr int group_size = 64;
  constexpr int bits = 4;
  struct Variant {
    const char* name;
    const char* key;
    const char* value;
    const char* key2;
    const char* value2;
  };
  // The baseline pins the SHIPPED rasterization order via the opt-out
  // env, so the pin keeps holding the shipped mapping even though the
  // landed default routes multi-row-tile grids to the G4 order. The
  // shared B-tile row stride is padded by default (QmmPeak), so the
  // baseline also sets the LDSPAD kill switch to 0: the pin holds the
  // shipped unpadded kernel, and the default (no-env) arm proves the
  // padded default bit-identical to it.
  const Variant variants[] = {
      {"default-g4-pad", nullptr, nullptr, nullptr, nullptr},
      {"raster-swap", "MLX_OMARCHY_QMM_RASTER", "swap", nullptr, nullptr},
      {"raster-g2", "MLX_OMARCHY_QMM_RASTER", "2", nullptr, nullptr},
      {"raster-g8", "MLX_OMARCHY_QMM_RASTER", "8", nullptr, nullptr},
      {"twon", "MLX_OMARCHY_QMM_TWON", "1", nullptr, nullptr},
      {"persist-4", "MLX_OMARCHY_QMM_PERSIST", "4", nullptr, nullptr},
      {"persist-8", "MLX_OMARCHY_QMM_PERSIST", "8", nullptr, nullptr},
      {"ldspad0", "MLX_OMARCHY_QMM_LDSPAD", "0", nullptr, nullptr},
      {"chunk", "MLX_OMARCHY_QMM_CHUNK", "1", "MLX_OMARCHY_QMM_LDSPAD", "0"},
      {"chunk-pad",
       "MLX_OMARCHY_QMM_CHUNK",
       "1",
       "MLX_OMARCHY_QMM_LDSPAD",
       "1"},
  };

  unsigned seed = 407u;
  for (auto [k, n] : {std::pair{2048, 2048}, std::pair{2048, 6144},
           std::pair{6144, 2048}, std::pair{2560, 9728},
           std::pair{9728, 2560}, std::pair{4096, 4096},
           std::pair{4096, 12288}, std::pair{12288, 4096}}) {
    const int words_per_row = k / (32 / bits);
    const int groups_per_row = k / group_size;
    std::mt19937 gen(seed++);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    std::vector<float> matrix(static_cast<size_t>(n) * k);
    for (auto& value : matrix) {
      value = dist(gen);
    }
    HostQuantizedWeights weights =
        host_affine_quantize(matrix, n, k, group_size, bits);
    // bf16-hybrid: the pinned models store scales and biases in bf16;
    // x is bf16, so the op routes through the staged Xbf16 build on
    // covered 16/32-row FullN picks or CastBF16F32 + X32 FullN (wider
    // tiles); the two routes are bit-identical.
    weights.scales = round_trip(stream, weights.scales, bfloat16);
    weights.biases = round_trip(stream, weights.biases, bfloat16);
    array w_words(weights.words.begin(), Shape{n, words_per_row}, uint32);
    array scales(
        weights.scales.begin(), Shape{n, groups_per_row}, bfloat16);
    array biases(
        weights.biases.begin(), Shape{n, groups_per_row}, bfloat16);

    for (int m :
         {17, 63, 65, 127, 129, 255, 257, 511, 513, 1023, 1025, 2047}) {
      std::vector<float> x_values(static_cast<size_t>(m) * k);
      for (auto& value : x_values) {
        value = dist(gen);
      }
      array x(x_values.begin(), Shape{m, k}, bfloat16);

      auto run_bits = [&]() {
        array out = quantized_matmul(
            x, w_words, scales, biases, true, group_size, bits, "affine", std::nullopt,
            stream);
        out.eval();
        const uint16_t* p = out.data<uint16_t>();
        return std::vector<uint16_t>(p, p + out.size());
      };
      setenv("MLX_OMARCHY_QMM_NO_RASTER", "1", 1);
      setenv("MLX_OMARCHY_QMM_LDSPAD", "0", 1);
      const std::vector<uint16_t> baseline = run_bits();
      unsetenv("MLX_OMARCHY_QMM_NO_RASTER");
      unsetenv("MLX_OMARCHY_QMM_LDSPAD");
      for (const auto& v : variants) {
        if (v.key != nullptr) {
          setenv(v.key, v.value, 1);
        }
        if (v.key2 != nullptr) {
          setenv(v.key2, v.value2, 1);
        }
        std::vector<uint16_t> got = run_bits();
        if (v.key != nullptr) {
          unsetenv(v.key);
        }
        if (v.key2 != nullptr) {
          unsetenv(v.key2);
        }
        REQUIRE_EQ(got.size(), baseline.size());
        size_t mismatches = 0;
        size_t first = 0;
        for (size_t i = 0; i < got.size(); ++i) {
          if (got[i] != baseline[i]) {
            if (mismatches == 0) {
              first = i;
            }
            ++mismatches;
          }
        }
        INFO("variant=", v.name, " m=", m, " k=", k, " n=", n,
             " first_mismatch_index=", first, " got=", got[first],
             " baseline=", baseline[first]);
        CHECK_EQ(mismatches, size_t{0});
      }
    }
    std::cout << "[prefill-axes] k=" << k << " n=" << n
              << " all 10 twin arms bit-identical, m in {17..2047 odd}\n";
  }
  if (saved_xbf16 != nullptr) {
    setenv("MLX_OMARCHY_QMM_XBF16", saved_xbf16_s.c_str(), 1);
  } else {
    unsetenv("MLX_OMARCHY_QMM_XBF16");
  }
  if (saved_cmat8_f16 != nullptr) {
    setenv("MLX_OMARCHY_QMM_CMAT8_F16", saved_cmat8_f16_s.c_str(), 1);
  } else {
    unsetenv("MLX_OMARCHY_QMM_CMAT8_F16");
  }
  omarchy::env_note_eval();
}

TEST_CASE("qmm prefill f16c8 coopmat dispatches expected kernels, handles row chunks, and meets error limits") {
  if (!compute_available()) {
    return;
  }
  const auto& caps = omarchy::device(0).capabilities();
  constexpr uint32_t kCmat8F16SharedBytes =
      64u * 40u * 2u + 8u * 64u * 4u + 64u * 2u;
  if (!caps.cooperative_matrix_f32_8 ||
      !omarchy::qmm_cmat8_f16_hw_backed(caps, 128u, kCmat8F16SharedBytes) ||
      std::getenv("MLX_OMARCHY_NO_COOPMAT") != nullptr) {
    skip("qmm f16c8 coopmat test requires f16+f32 8x8x8 coopmat, int16, sg32, and wg>=256");
    return;
  }

  Stream stream = gpu_stream();
  auto cpu_ref = [](const std::vector<float>& x_vals,
                    const HostQuantizedWeights& w,
                    int m,
                    int k,
                    int n,
                    int group_size,
                    int bits) {
    const int words_per_row = k / (32 / bits);
    const int groups_per_row = k / group_size;
    const uint32_t mask = (1u << bits) - 1u;
    std::vector<float> out(static_cast<size_t>(m) * n, 0.0f);
    for (int row = 0; row < m; ++row) {
      for (int col = 0; col < n; ++col) {
        double acc = 0.0;
        for (int kk = 0; kk < k; ++kk) {
          uint32_t word = w.words[static_cast<size_t>(col) * words_per_row + kk / (32 / bits)];
          uint32_t code = (word >> (bits * (kk % (32 / bits)))) & mask;
          int g = kk / group_size;
          double dq = static_cast<double>(code) *
                  w.scales[static_cast<size_t>(col) * groups_per_row + g] +
              w.biases[static_cast<size_t>(col) * groups_per_row + g];
          acc += static_cast<double>(x_vals[static_cast<size_t>(row) * k + kk]) * dq;
        }
        out[static_cast<size_t>(row) * n + col] = static_cast<float>(acc);
      }
    }
    return out;
  };
  auto measure_err = [](const std::vector<float>& got, const std::vector<float>& want) {
    double num = 0.0, den = 0.0, max_abs = 0.0, max_ref = 0.0;
    for (size_t i = 0; i < want.size(); ++i) {
      double d = std::abs(double(got[i]) - double(want[i]));
      num += d * d;
      den += double(want[i]) * double(want[i]);
      max_abs = std::max(max_abs, d);
      max_ref = std::max(max_ref, std::abs(double(want[i])));
    }
    return std::pair{std::sqrt(num) / std::max(std::sqrt(den), 1e-12),
                     max_abs / std::max(max_ref, 1e-12)};
  };

  auto clear_envs = [] {
    unsetenv("MLX_OMARCHY_QMM_CMAT8_F16");
    unsetenv("MLX_OMARCHY_QMM_XBF16");
    unsetenv("MLX_OMARCHY_QMM_SHIFT_FM");
    unsetenv("MLX_OMARCHY_QMM_COOPMAT_P64_M");
    unsetenv("MLX_OMARCHY_QMM_ROWS128_MIN_M");
    unsetenv("MLX_OMARCHY_QMM_SG4");
    unsetenv("MLX_OMARCHY_QMM_STEPK");
    unsetenv("MLX_OMARCHY_QMM_K64_N1");
    unsetenv("MLX_OMARCHY_QMM_OUT_RANGE_LIMIT");
    unsetenv("MLX_OMARCHY_QMM_XF32_DEDUP");
    unsetenv("MLX_OMARCHY_QMM_COOPMAT_WG_PER_CORE");
    omarchy::env_note_eval();
  };

  std::mt19937 gen(3067u);
  std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

  auto run_f16c8_case = [&](const char* label,
                            int m,
                            int k,
                            int n,
                            bool force_sg4,
                            bool shift_on,
                            uint64_t range_limit,
                            omarchy::ComputeKernel expected_kernel) {
    const int words_per_row = k / 8;
    const int groups_per_row = k / 64;
    std::vector<float> mat(static_cast<size_t>(n) * k);
    for (auto& v : mat) {
      v = dist(gen);
    }
    HostQuantizedWeights hw = host_affine_quantize(mat, n, k, 64, 4);
    array w_arr(hw.words.begin(), Shape{n, words_per_row}, uint32);
    array s_arr = astype(array(hw.scales.begin(), Shape{n, groups_per_row}, float32), bfloat16, stream);
    array b_arr = astype(array(hw.biases.begin(), Shape{n, groups_per_row}, float32), bfloat16, stream);
    std::vector<float> x_vals(static_cast<size_t>(m) * k);
    for (auto& v : x_vals) {
      v = dist(gen);
    }
    array x_bf16 = astype(array(x_vals.begin(), Shape{m, k}, float32), bfloat16, stream);
    eval({w_arr, s_arr, b_arr, x_bf16});
    omarchy::get_command_encoder(stream).synchronize();

    // CPU reference over the exact bf16-rounded x, scales, biases stored on GPU.
    std::vector<float> x_bf16_f32 = readback_f32(stream, astype(x_bf16, float32, stream));
    HostQuantizedWeights hw_bf16 = hw;
    hw_bf16.scales = readback_f32(stream, astype(s_arr, float32, stream));
    hw_bf16.biases = readback_f32(stream, astype(b_arr, float32, stream));
    std::vector<float> ref = cpu_ref(x_bf16_f32, hw_bf16, m, k, n, 64, 4);

    clear_envs();
    setenv("MLX_OMARCHY_QMM_CMAT8_F16", "1", 1);
    setenv("MLX_OMARCHY_QMM_XBF16", "0", 1);
    setenv("MLX_OMARCHY_QMM_SG4", "1", 1);
    setenv("MLX_OMARCHY_QMM_STEPK", "64", 1);
    setenv("MLX_OMARCHY_QMM_SHIFT_FM", shift_on ? "1" : "0", 1);
    setenv("MLX_OMARCHY_QMM_K64_N1", "0", 1);
    setenv("MLX_OMARCHY_QMM_COOPMAT_WG_PER_CORE", "0", 1);
    if (force_sg4) {
      setenv("MLX_OMARCHY_QMM_COOPMAT_P64_M", "999999", 1);
    } else {
      setenv("MLX_OMARCHY_QMM_COOPMAT_P64_M", "0", 1);
      setenv("MLX_OMARCHY_QMM_ROWS128_MIN_M", "128", 1);
    }
    if (range_limit > 0u) {
      setenv("MLX_OMARCHY_QMM_OUT_RANGE_LIMIT", std::to_string(range_limit).c_str(), 1);
    }
    omarchy::env_note_eval();

    uint64_t dispatches_before = omarchy::trace::counters().vk_compute_dispatches.load();
    array out = quantized_matmul(
        x_bf16, w_arr, s_arr, b_arr, true, 64, 4, "affine", std::nullopt, stream);
    REQUIRE(evaluation_error(out).empty());
    int64_t dispatched = omarchy::trace::counters().last_dispatched_kernel.load();
    uint64_t dispatches =
        omarchy::trace::counters().vk_compute_dispatches.load() - dispatches_before;
    std::vector<float> got = readback_f32(stream, out);
    clear_envs();

    INFO("case=", label, " m=", m, " k=", k, " n=", n, " dispatches=", dispatches);
    REQUIRE_EQ(dispatched, static_cast<int64_t>(expected_kernel));
    if (range_limit > 0u) {
      // 1 CastBF16F16 + >=2 row chunks proves nonzero row-chunk lhs_offset ran.
      CHECK_GE(dispatches, uint64_t{3});
    }
    auto [rel_l2, rel_max] = measure_err(got, ref);
    std::cout << "[qmm_f16c8] " << label << " m=" << m << " k=" << k << " n=" << n
              << " dispatches=" << dispatches << " rel_l2=" << rel_l2
              << " rel_max=" << rel_max << "\n";
    CHECK_LE(rel_l2, 0.005);
    CHECK_LE(rel_max, 0.025);
  };

  using K = omarchy::ComputeKernel;
  // SG4 (64-row): FullM, ragged with SHIFT_M on, ragged with SHIFT_M off.
  run_f16c8_case("sg4-fullm", 128, 256, 256, true, true, 0u,
                 K::QmmPrefillCoopmatSG4BF16F16C8FullNLdsPadK64FullM);
  run_f16c8_case("sg4-ragged-shift-on", 137, 256, 256, true, true, 0u,
                 K::QmmPrefillCoopmatSG4BF16F16C8FullNLdsPadK64ShiftM);
  run_f16c8_case("sg4-ragged-shift-off", 137, 256, 256, true, false, 0u,
                 K::QmmPrefillCoopmatSG4BF16F16C8FullNLdsPadK64);
  // SG8 (128-row): FullM, ragged with SHIFT_M on, ragged with SHIFT_M off.
  run_f16c8_case("sg8-fullm", 256, 256, 256, false, true, 0u,
                 K::QmmPrefillCoopmatSG8BF16F16C8FullNLdsPadK64FullM);
  run_f16c8_case("sg8-ragged-shift-on", 301, 256, 256, false, true, 0u,
                 K::QmmPrefillCoopmatSG8BF16F16C8FullNLdsPadK64ShiftM);
  run_f16c8_case("sg8-ragged-shift-off", 301, 256, 256, false, false, 0u,
                 K::QmmPrefillCoopmatSG8BF16F16C8FullNLdsPadK64);
  // Nonzero row-chunk offset: M=320, N=256, bf16 (512 B/row), range_limit=65536
  // splits into 3 chunks (128 @ row 0, 128 @ row 128, 64 @ row 256).
  run_f16c8_case("sg8-row-chunks-nonzero-offset", 320, 256, 256, false, true, 65536u,
                 K::QmmPrefillCoopmatSG8BF16F16C8FullNLdsPadK64);

  // Mixed F16/F32 widen-cache reuse on one BF16 source:
  // q4/g64 takes F16C8 (CastBF16F16 -> float16 cache entry), while q4/g32 takes
  // X32 (CastBF16F32 -> float32 cache entry) on the exact same x buffer in one
  // eval. Test both evaluation orders so neither cache entry can alias the other.
  {
    const int m = 256, k = 256, n = 256;
    std::vector<float> mat64(static_cast<size_t>(n) * k);
    std::vector<float> mat32(static_cast<size_t>(n) * k);
    std::vector<float> x_vals(static_cast<size_t>(m) * k);
    for (auto& v : mat64) v = dist(gen);
    for (auto& v : mat32) v = dist(gen);
    for (auto& v : x_vals) v = dist(gen);
    HostQuantizedWeights hw64 = host_affine_quantize(mat64, n, k, 64, 4);
    HostQuantizedWeights hw32 = host_affine_quantize(mat32, n, k, 32, 4);

    array w64(hw64.words.begin(), Shape{n, k / 8}, uint32);
    array s64 = astype(array(hw64.scales.begin(), Shape{n, k / 64}, float32), bfloat16, stream);
    array b64 = astype(array(hw64.biases.begin(), Shape{n, k / 64}, float32), bfloat16, stream);
    array w32(hw32.words.begin(), Shape{n, k / 8}, uint32);
    array s32 = astype(array(hw32.scales.begin(), Shape{n, k / 32}, float32), bfloat16, stream);
    array b32 = astype(array(hw32.biases.begin(), Shape{n, k / 32}, float32), bfloat16, stream);
    array x_bf16 = astype(array(x_vals.begin(), Shape{m, k}, float32), bfloat16, stream);
    eval({w64, s64, b64, w32, s32, b32, x_bf16});
    omarchy::get_command_encoder(stream).synchronize();

    std::vector<float> x_bf16_f32 = readback_f32(stream, astype(x_bf16, float32, stream));
    HostQuantizedWeights hw64_bf16 = hw64;
    hw64_bf16.scales = readback_f32(stream, astype(s64, float32, stream));
    hw64_bf16.biases = readback_f32(stream, astype(b64, float32, stream));
    HostQuantizedWeights hw32_bf16 = hw32;
    hw32_bf16.scales = readback_f32(stream, astype(s32, float32, stream));
    hw32_bf16.biases = readback_f32(stream, astype(b32, float32, stream));
    std::vector<float> ref64 = cpu_ref(x_bf16_f32, hw64_bf16, m, k, n, 64, 4);
    std::vector<float> ref32 = cpu_ref(x_bf16_f32, hw32_bf16, m, k, n, 32, 4);

    clear_envs();
    setenv("MLX_OMARCHY_QMM_CMAT8_F16", "1", 1);
    setenv("MLX_OMARCHY_QMM_XBF16", "0", 1);
    setenv("MLX_OMARCHY_QMM_XF32_DEDUP", "1", 1);
    setenv("MLX_OMARCHY_QMM_COOPMAT_P64_M", "0", 1);
    setenv("MLX_OMARCHY_QMM_ROWS128_MIN_M", "128", 1);
    setenv("MLX_OMARCHY_QMM_K64_N1", "0", 1);
    setenv("MLX_OMARCHY_QMM_COOPMAT_WG_PER_CORE", "0", 1);
    omarchy::env_note_eval();

    for (bool f16_first : {true, false}) {
      array y64 = quantized_matmul(
          x_bf16, w64, s64, b64, true, 64, 4, "affine", std::nullopt, stream);
      array y32 = quantized_matmul(
          x_bf16, w32, s32, b32, true, 32, 4, "affine", std::nullopt, stream);
      array y64_b = quantized_matmul(
          x_bf16, w64, s64, b64, true, 64, 4, "affine", std::nullopt, stream);
      uint64_t d_before = omarchy::trace::counters().vk_compute_dispatches.load();
      // MLX DFS tape order visits outputs from back to front, so listing both
      // orders exercises F16->F32->F16 and F32->F16->F16 cache reuse on one x.
      if (f16_first) {
        eval({y64_b, y32, y64});
      } else {
        eval({y32, y64_b, y64});
      }
      uint64_t d_count =
          omarchy::trace::counters().vk_compute_dispatches.load() - d_before;
      int64_t last_k = omarchy::trace::counters().last_dispatched_kernel.load();
      omarchy::get_command_encoder(stream).synchronize();
      // 2 casts (CastBF16F16 reused by y64 & y64_b, plus distinct CastBF16F32
      // for y32) + 3 QMM dispatches = 5 dispatches total.
      CHECK_EQ(d_count, uint64_t{5});
      if (f16_first) {
        CHECK_EQ(last_k,
                 static_cast<int64_t>(
                     K::QmmPrefillCoopmatSG8BF16F16C8FullNLdsPadK64FullM));
      } else {
        CHECK_NE(last_k,
                 static_cast<int64_t>(
                     K::QmmPrefillCoopmatSG8BF16F16C8FullNLdsPadK64FullM));
      }
      auto [e64_l2, e64_max] = measure_err(readback_f32(stream, y64), ref64);
      auto [e64b_l2, e64b_max] = measure_err(readback_f32(stream, y64_b), ref64);
      auto [e32_l2, e32_max] = measure_err(readback_f32(stream, y32), ref32);
      std::cout << "[qmm_f16c8_widen_cache] f16_first=" << f16_first
                << " dispatches=" << d_count
                << " e64_l2=" << e64_l2 << " e64b_l2=" << e64b_l2
                << " e32_l2=" << e32_l2 << "\n";
      INFO("widen-cache mixed order f16_first=", f16_first,
           " e64_l2=", e64_l2, " e64b_l2=", e64b_l2, " e32_l2=", e32_l2);
      CHECK_LE(e64_l2, 0.005);
      CHECK_LE(e64_max, 0.025);
      CHECK_LE(e64b_l2, 0.005);
      CHECK_LE(e64b_max, 0.025);
      CHECK_LE(e32_l2, 0.005);
      CHECK_LE(e32_max, 0.025);
    }
    clear_envs();
  }
}

// The CPU quantized matmul full-row dot accumulates in float32 whatever
// the activation dtype: at K=16384 a bfloat16 accumulator drifts several
// percent from the double-precision dequant reference while every
// 64-wide group dot stays correct, so the row result stops being the sum
// of its group partials (reported at K=16384, bits=4, g=64, bf16, with
// K=8192 and K=12288 still inside the bound). The odd 129-group case
// pins the same contract on a non-power-of-two group count.
TEST_CASE("cpu quantized matmul full-row dot matches host at large K") {
  if (!cpu::is_available()) {
    skip("no CPU backend");
    return;
  }
  set_default_device(Device::cpu);
  Stream cpu_stream = new_stream(Device::cpu);
  std::mt19937 gen(16384);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

  auto cpu_round_trip = [&](const std::vector<float>& values, Dtype dtype) {
    array f32(values.begin(),
              Shape{static_cast<int>(values.size())},
              float32);
    array round = astype(astype(f32, dtype, cpu_stream), float32, cpu_stream);
    round.eval();
    synchronize(cpu_stream);
    const float* data = round.data<float>();
    return std::vector<float>(data, data + round.size());
  };

  auto run_case = [&](int k, int n, int group_size, int bits) {
    CAPTURE(k);
    CAPTURE(n);
    CAPTURE(group_size);
    CAPTURE(bits);
    constexpr int m = 1;
    int groups = k / group_size;
    int pack = 32 / bits;
    int words_per_row = k / pack;

    std::vector<float> matrix(static_cast<size_t>(n) * k);
    for (auto& value : matrix) {
      value = dist(gen);
    }
    HostQuantizedWeights host =
        host_affine_quantize(matrix, n, k, group_size, bits);
    std::vector<float> x_values(m * k);
    for (auto& value : x_values) {
      value = dist(gen);
    }
    // bf16 grid: the device sees bfloat16 activations, packed codes, and
    // bfloat16 scales/biases; the host reference uses the same rounded
    // values so the only difference under test is the accumulation dtype.
    std::vector<float> x_bf = cpu_round_trip(x_values, bfloat16);
    std::vector<float> scales_bf = cpu_round_trip(host.scales, bfloat16);
    std::vector<float> biases_bf = cpu_round_trip(host.biases, bfloat16);
    host.scales = scales_bf;
    host.biases = biases_bf;

    array x(x_bf.begin(), Shape{m, k}, bfloat16);
    array w_words(host.words.begin(), Shape{n, words_per_row}, uint32);
    array scales(scales_bf.begin(), Shape{n, groups}, bfloat16);
    array biases(biases_bf.begin(), Shape{n, groups}, bfloat16);
    array out = quantized_matmul(
        x,
        w_words,
        scales,
        biases,
        /*transpose=*/true,
        group_size,
        bits,
        "affine", std::nullopt,
        cpu_stream);
    out = astype(out, float32, cpu_stream);
    out.eval();
    synchronize(cpu_stream);
    std::vector<float> device(
        out.data<float>(),
        out.data<float>() + out.size());
    auto expected =
        host_quantized_matmul(host, x_bf, m, n, k, group_size, bits);
    expect_close(device, expected, 5e-2);
  };

  run_case(16384, 8, 64, 4); // the reported failure: 256 groups, bf16
  run_case(8256, 4, 64, 4); // 129-group tail: non-power-of-two group count
}

// MLX_OMARCHY_GATHER_QMM_ROWS 4 and 8 compute that many consecutive outputs per
// workgroup in the direct decode kernel; 0 is the one-output kernel. Every
// output must have the same bits. N 64 divides 8 and 4; N 100 divides 4 only;
// N 66 divides neither, so rows 4 and 8 must fall back and still match. K 128
// is two groups of 64 inside one 256-wide k step; K 320 leaves a 64-wide tail
// after one full step. The expert ids repeat on purpose.
TEST_CASE("gather_qmm multi-output decode rows give the one-output kernel's output bits") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const auto& caps = omarchy::device(0).capabilities();
  if (caps.subgroup_size != 32u ||
      (caps.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) == 0u ||
      !caps.storage_buffer_16bit_access) {
    skip("no 32-lane subgroup arithmetic");
    return;
  }
  std::mt19937 gen(77);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
  const int experts = 8;
  const int index_count = 8;
  const std::vector<uint32_t> rhs_v{3, 3, 7, 0, 7, 5, 3, 1};
  for (Dtype dtype : {bfloat16, float16}) {
    if (dtype == float16 && !float16_available()) {
      continue;
    }
    for (int k : {128, 320}) {
      for (int n : {64, 100, 66}) {
        std::vector<uint32_t> w_all;
        std::vector<float> scales_all;
        std::vector<float> biases_all;
        for (int e = 0; e < experts; ++e) {
          std::vector<float> matrix(static_cast<size_t>(n) * k);
          for (auto& value : matrix) {
            value = dist(gen);
          }
          HostQuantizedWeights host = host_affine_quantize(matrix, n, k, 64, 4);
          w_all.insert(w_all.end(), host.words.begin(), host.words.end());
          scales_all.insert(scales_all.end(), host.scales.begin(), host.scales.end());
          biases_all.insert(biases_all.end(), host.biases.begin(), host.biases.end());
        }
        std::vector<float> x_all(static_cast<size_t>(index_count) * k);
        for (auto& value : x_all) {
          value = dist(gen);
        }
        array w_words(w_all.begin(), Shape{experts, n, k / 8}, uint32);
        array scales = astype(
            array(scales_all.begin(), Shape{experts, n, k / 64}, float32), dtype, stream);
        array biases = astype(
            array(biases_all.begin(), Shape{experts, n, k / 64}, float32), dtype, stream);
        array x = astype(
            array(x_all.begin(), Shape{index_count, 1, k}, float32), dtype, stream);
        std::vector<uint32_t> lhs_v(index_count);
        for (int b = 0; b < index_count; ++b) {
          lhs_v[b] = static_cast<uint32_t>(b);
        }
        array lhs(lhs_v.begin(), Shape{index_count}, uint32);
        array rhs(rhs_v.begin(), Shape{index_count}, uint32);
        auto run = [&](const char* rows) {
          if (rows != nullptr) {
            setenv("MLX_OMARCHY_GATHER_QMM_ROWS", rows, 1);
          } else {
            unsetenv("MLX_OMARCHY_GATHER_QMM_ROWS");
          }
          array out = gather_qmm(x, w_words, scales, biases, lhs, rhs, true, 64, 4,
              "affine", std::nullopt, false, stream);
          REQUIRE(evaluation_error(out).empty());
          std::vector<float> values = readback_f32(stream, out);
          unsetenv("MLX_OMARCHY_GATHER_QMM_ROWS");
          return values;
        };
        INFO("dtype=" << dtype << " k=" << k << " n=" << n);
        const std::vector<float> one_output = run("0");
        REQUIRE_EQ(one_output.size(), static_cast<size_t>(index_count) * static_cast<size_t>(n));
        for (const char* rows : {"4", "8", static_cast<const char*>(nullptr)}) {
          INFO("rows=" << (rows == nullptr ? "default" : rows));
          CHECK(bits_identical(run(rows), one_output));
        }
      }
    }
  }
}

TEST_CASE("gather_qmm staged mixed quantization only clears padded parameter buffers") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  // Two rows per index keep these formats on the staged scalar path.
  // Select the first and last groups with one-hot rows. All codes are
  // maximal, and all results are integers exactly representable in bf16.
  constexpr int experts = 3, n = 3, k = 128;
  std::vector<float> xv(2 * 2 * k, 0.0f);
  xv[0] = xv[2 * k - 1] = 1.0f;
  xv[2 * k] = xv[4 * k - 1] = 2.0f;
  array x(xv.begin(), Shape{2, 2, k}, bfloat16);
  array lhs({1u, 0u, 0u}, uint32);
  array rhs({2u, 0u, 2u}, uint32);
  const auto& counters = omarchy::trace::counters();
  struct Layer {
    int bits;
    int group_size;
    int fills;
  };
  // Nine parameters per plane at group 128 leave a half-word gap
  // after both scales and biases, even though their sum is word-aligned.
  for (auto [bits, group_size, fills] :
       {Layer{4, 32, 0}, Layer{5, 128, 1}, Layer{3, 64, 0}}) {
    INFO("bits=" << bits << " group_size=" << group_size);
    const int groups = k / group_size;
    const int words = k * bits / 32;
    std::vector<uint32_t> packed(experts * n * words, ~0u);
    std::vector<float> sv(experts * n * groups), bv(sv.size());
    for (int i = 0; i < experts * n * groups; ++i) {
      sv[i] = 1 + i % groups;
      bv[i] = i / groups;
    }
    array w(packed.begin(), Shape{experts, n, words}, uint32);
    array scales(sv.begin(), Shape{experts, n, groups}, bfloat16);
    array biases(bv.begin(), Shape{experts, n, groups}, bfloat16);
    const auto fills_before = counters.vk_buffer_fills.load();
    const auto copies_before = counters.vk_buffer_copies.load();
    auto out = gather_qmm(x, w, scales, biases, lhs, rhs, true,
                          group_size, bits, "affine", std::nullopt, false, stream);
    REQUIRE(evaluation_error(out).empty());
    CHECK(counters.vk_buffer_copies.load() == copies_before + 4);
    CHECK(counters.vk_buffer_fills.load() == fills_before + fills);

    std::vector<float> expected;
    for (auto [expert, activation] : {std::pair{2, 2}, {0, 1}, {2, 1}}) {
      for (int scale : {1, groups}) {
        for (int col = 0; col < n; ++col) {
          const int bias = expert * n + col;
          expected.push_back(activation * (((1 << bits) - 1) * scale + bias));
        }
      }
    }
    CHECK(bits_identical(readback_f32(stream, out), expected));
  }
}

TEST_CASE("gather_qmm staged index broadcast: every output row uses its own lhs/rhs element") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  // The G18G staged-index guard lives in gather_qmm.comp. Pin the scalar
  // kernel so no subgroup or tiled route can mask the index path under
  // test; the staged broadcast then carries the lhs/rhs words.
  setenv("MLX_OMARCHY_GATHER_QMM_SUB", "0", 1);
  setenv("MLX_OMARCHY_GATHER_QMM_TILE", "0", 1);
  setenv("MLX_OMARCHY_GATHER_QMM_ROWS", "0", 1);
  std::mt19937 gen(83);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
  auto dtype_round_trip = [&](const std::vector<float>& values, Dtype dtype) {
    array f32(values.begin(),
              Shape{static_cast<int>(values.size())},
              float32);
    array round = astype(astype(f32, dtype, stream), float32, stream);
    round.eval();
    synchronize(stream);
    const float* data = round.data<float>();
    return std::vector<float>(data, data + round.size());
  };
  const int experts = 8;
  const std::vector<uint32_t> rhs_pattern{7, 1, 4, 1, 0, 6, 2, 5};
  // index_count 8 exercises the staged broadcast (decode shape); 300
  // crosses the stage bound and exercises the direct-load fallback.
  for (int index_count : {8, 300}) {
    for (Dtype dtype : {bfloat16, float16, float32}) {
      if (dtype == float16 && !float16_available()) {
        continue;
      }
      const int k = 128;
      const int n = 64;
      std::vector<uint32_t> w_all;
      std::vector<float> scales_all;
      std::vector<float> biases_all;
      std::vector<HostQuantizedWeights> host_w;
      for (int e = 0; e < experts; ++e) {
        std::vector<float> matrix(static_cast<size_t>(n) * k);
        for (auto& value : matrix) {
          value = dist(gen);
        }
        HostQuantizedWeights host = host_affine_quantize(matrix, n, k, 64, 4);
        // The host reference sees the same rounded scales/biases the
        // kernel sees, so row mismatches name the index path, not
        // quantization rounding.
        host.scales = dtype_round_trip(host.scales, dtype);
        host.biases = dtype_round_trip(host.biases, dtype);
        host_w.push_back(host);
        w_all.insert(w_all.end(), host.words.begin(), host.words.end());
        scales_all.insert(scales_all.end(), host.scales.begin(), host.scales.end());
        biases_all.insert(biases_all.end(), host.biases.begin(), host.biases.end());
      }
      std::vector<float> x_all(static_cast<size_t>(index_count) * k);
      for (auto& value : x_all) {
        value = dist(gen);
      }
      // Same contract as the scales: the reference and the kernel both
      // see the dtype-rounded activations.
      x_all = dtype_round_trip(x_all, dtype);
      std::vector<uint32_t> lhs_v(index_count);
      std::vector<uint32_t> rhs_v(index_count);
      for (int b = 0; b < index_count; ++b) {
        lhs_v[b] = static_cast<uint32_t>(b);
        rhs_v[b] = rhs_pattern[b % rhs_pattern.size()];
      }
      array w_words(w_all.begin(), Shape{experts, n, k / 8}, uint32);
      array scales = astype(
          array(scales_all.begin(), Shape{experts, n, k / 64}, float32), dtype, stream);
      array biases = astype(
          array(biases_all.begin(), Shape{experts, n, k / 64}, float32), dtype, stream);
      array x = astype(
          array(x_all.begin(), Shape{index_count, 1, k}, float32), dtype, stream);
      array lhs(lhs_v.begin(), Shape{index_count}, uint32);
      array rhs(rhs_v.begin(), Shape{index_count}, uint32);
      array out = gather_qmm(x, w_words, scales, biases, lhs, rhs,
          /*transpose=*/true, 64, 4, "affine", std::nullopt,
          /*sorted_indices=*/false, stream);
      REQUIRE(evaluation_error(out).empty());
      const int64_t kernel =
          omarchy::trace::counters().last_dispatched_kernel.load();
      const omarchy::ComputeKernel expected =
          dtype == float32 ? omarchy::ComputeKernel::GatherQmmF32
          : dtype == float16 ? omarchy::ComputeKernel::GatherQmmF16
                             : omarchy::ComputeKernel::GatherQmmBF16;
      INFO("index_count=" << index_count << " dtype=" << dtype);
      CHECK(kernel == static_cast<int64_t>(expected));
      const std::vector<float> values = readback_f32(stream, out);
      REQUIRE_EQ(values.size(), static_cast<size_t>(index_count) * n);
      const double tol =
          dtype == float32 ? 1e-4 : dtype == float16 ? 2e-3 : 8e-3;
      for (int b = 0; b < index_count; ++b) {
        const float* x_row = x_all.data() + static_cast<size_t>(b) * k;
        std::vector<float> x_row_v(x_row, x_row + k);
        const std::vector<float> ref = host_quantized_matmul(
            host_w[rhs_v[b]], x_row_v, 1, n, k, 64, 4);
        INFO("batch element " << b << " rhs=" << rhs_v[b]);
        for (int c = 0; c < n; ++c) {
          const double got = values[static_cast<size_t>(b) * n + c];
          const double want = ref[c];
          CHECK_LE(std::fabs(got - want),
              tol * (1.0 + std::fabs(want)));
        }
      }
    }
  }
  unsetenv("MLX_OMARCHY_GATHER_QMM_SUB");
  unsetenv("MLX_OMARCHY_GATHER_QMM_TILE");
  unsetenv("MLX_OMARCHY_GATHER_QMM_ROWS");
}

TEST_CASE("gather_qmm mxfp4 decode: the subgroup kernel matches the scalar kernel and a host reference") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const auto& caps = omarchy::device(0).capabilities();
  // The scalar kernel is checked against the host reference on every device. The subgroup kernel only where the route exists and the unset default enables it (G18G defaults the route off, omarchy-mlx#655/#656).
  bool has_sub;
  bool has_direct_word;
  {
    // Evaluate the gate's unset default: an ambient
    // MLX_OMARCHY_GATHER_QMM_SUB=1 would otherwise mark G18G as has_sub
    // while run(nullptr) still dispatches the scalar kernel.
    EnvGuard sub_env("MLX_OMARCHY_GATHER_QMM_SUB");
    unsetenv("MLX_OMARCHY_GATHER_QMM_SUB");
    const bool fp_common =
        (caps.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0u &&
        caps.storage_buffer_16bit_access &&
        omarchy::gather_qmm_sub_fp_default_part(caps.device_name, caps.driver_sha);
    has_sub = fp_common &&
        (caps.subgroup_size == 32u ||
         caps.subgroup_size_32_admitted_max_wg >= 256u);
    has_direct_word = fp_common &&
        (caps.subgroup_size == 32u ||
         caps.subgroup_size_32_admitted_max_wg >= 128u) &&
        omarchy::device(0).compute().binding_limit() >= 7;
  }
  std::mt19937 gen(91);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
  std::uniform_int_distribution<uint32_t> word_dist(0u, 0xFFFFFFFFu);
  std::uniform_int_distribution<int> scale_dist(120, 132);
  const int experts = 8;
  const int index_count = 8;
  const std::vector<uint32_t> rhs_v{3, 3, 7, 0, 7, 5, 3, 1};
  struct Case {
    Dtype dtype;
    omarchy::ComputeKernel word_kernel;
    omarchy::ComputeKernel sub_kernel;
    omarchy::ComputeKernel scalar_kernel;
    double relative_tolerance;
  };
  const std::vector<Case> cases{
      {bfloat16, omarchy::ComputeKernel::GatherQmmFpWordBF16,
       omarchy::ComputeKernel::GatherQmmNbSubFpBF16,
       omarchy::ComputeKernel::GatherQmmNbFpBF16, 8e-3},
      {float16, omarchy::ComputeKernel::GatherQmmFpWordF16,
       omarchy::ComputeKernel::GatherQmmNbSubFpF16,
       omarchy::ComputeKernel::GatherQmmNbFpF16, 2e-3},
      {float32, omarchy::ComputeKernel::GatherQmmFpWordF32,
       omarchy::ComputeKernel::GatherQmmNbSubFpF32,
       omarchy::ComputeKernel::GatherQmmNbFpF32, 1e-4},
  };
  for (const Case& c : cases) {
    if (c.dtype == float16 && !float16_available()) {
      continue;
    }
    for (int k : {96, 320, 2880}) {
      for (int n : {64, 100, 66}) {
        std::vector<uint32_t> w_all(static_cast<size_t>(experts) * n * (k / 8));
        for (auto& word : w_all) {
          word = word_dist(gen);
        }
        std::vector<uint8_t> scale_all(static_cast<size_t>(experts) * n * (k / 32));
        for (auto& byte : scale_all) {
          byte = static_cast<uint8_t>(scale_dist(gen));
        }
        std::vector<float> x_all(static_cast<size_t>(index_count) * k);
        for (auto& value : x_all) {
          value = dist(gen);
        }
        array w_words(w_all.begin(), Shape{experts, n, k / 8}, uint32);
        array scales(scale_all.begin(), Shape{experts, n, k / 32}, uint8);
        array x = astype(array(x_all.begin(), Shape{index_count, 1, k}, float32), c.dtype, stream);
        std::vector<uint32_t> lhs_v(index_count);
        for (int b = 0; b < index_count; ++b) {
          lhs_v[b] = static_cast<uint32_t>(b);
        }
        array lhs(lhs_v.begin(), Shape{index_count}, uint32);
        array rhs(rhs_v.begin(), Shape{index_count}, uint32);
        // The reference reads x as the dtype stored it.
        std::vector<float> x_stored = readback_f32(stream, x);
        std::vector<double> reference(static_cast<size_t>(index_count) * n);
        double scale_of_output = 1e-6;
        for (int b = 0; b < index_count; ++b) {
          for (int col = 0; col < n; ++col) {
            const size_t row = (static_cast<size_t>(rhs_v[b]) * n + col);
            double sum = 0.0;
            for (int kk = 0; kk < k; ++kk) {
              uint32_t word = w_all[row * (k / 8) + kk / 8];
              uint8_t code = static_cast<uint8_t>((word >> ((kk % 8) * 4)) & 0xFu);
              float scale = host_e8m0_decode(scale_all[row * (k / 32) + kk / 32]);
              sum += static_cast<double>(x_stored[static_cast<size_t>(b) * k + kk]) *
                  static_cast<double>(scale * host_fp4_decode(code));
            }
            reference[static_cast<size_t>(b) * n + col] = sum;
            scale_of_output = std::max(scale_of_output, std::abs(sum));
          }
        }
        auto run = [&](const char* sub, const char* direct, int64_t expected_kernel) {
          EnvGuard sub_guard("MLX_OMARCHY_GATHER_QMM_SUB");
          EnvGuard direct_guard("MLX_OMARCHY_GATHER_QMM_DIRECT");
          EnvGuard fp4_lut_guard("MLX_OMARCHY_GATHER_QMM_FP4_LUT");
          EnvGuard rows2_guard("MLX_OMARCHY_GATHER_QMM_FP4_ROWS2");
          unsetenv("MLX_OMARCHY_GATHER_QMM_FP4_LUT");
          if (sub != nullptr) {
            setenv("MLX_OMARCHY_GATHER_QMM_SUB", sub, 1);
          } else {
            unsetenv("MLX_OMARCHY_GATHER_QMM_SUB");
          }
          if (direct != nullptr) {
            setenv("MLX_OMARCHY_GATHER_QMM_DIRECT", direct, 1);
          } else {
            unsetenv("MLX_OMARCHY_GATHER_QMM_DIRECT");
          }
          array out = gather_qmm(x, w_words, scales, std::nullopt, lhs, rhs, true, 32, 4,
              "mxfp4", std::nullopt, false, stream);
          REQUIRE(evaluation_error(out).empty());
          // Read the kernel before the readback: the readback dispatches its own cast.
          const int64_t kernel = omarchy::trace::counters().last_dispatched_kernel.load();
          std::vector<float> values = readback_f32(stream, out);
          CHECK_EQ(kernel, expected_kernel);
          return values;
        };
        INFO("dtype=" << c.dtype << " k=" << k << " n=" << n);
        const std::vector<float> scalar =
            run("0", nullptr, static_cast<int64_t>(c.scalar_kernel));
        // With the route on, DIRECT=0 dispatches the staged subgroup kernel
        // and the unset default dispatches the direct word-per-lane kernel
        // (GatherQmmFp4WordBF16 for BF16 MXFP4 when shared_memory >= 3072);
        // where the gate defaults it off (G18G) both stay on scalar.
        const std::vector<float> sub = has_sub
            ? run(nullptr, "0", static_cast<int64_t>(c.sub_kernel))
            : run(nullptr, "0", static_cast<int64_t>(c.scalar_kernel));
        const auto expected_word =
            (c.dtype == bfloat16)
            ? expected_fp4_word_kernel(4, 32, k, index_count)
            : c.word_kernel;
        const std::vector<float> word = has_direct_word
            ? run(nullptr, nullptr, static_cast<int64_t>(expected_word))
            : (has_sub ? run(nullptr, nullptr, static_cast<int64_t>(c.sub_kernel))
                       : run(nullptr, nullptr, static_cast<int64_t>(c.scalar_kernel)));
        REQUIRE_EQ(sub.size(), reference.size());
        REQUIRE_EQ(word.size(), reference.size());
        REQUIRE_EQ(scalar.size(), reference.size());
        const double tolerance = c.relative_tolerance * scale_of_output;
        double worst_sub = 0.0;
        double worst_word = 0.0;
        double worst_scalar = 0.0;
        for (size_t i = 0; i < reference.size(); ++i) {
          worst_sub = std::max(worst_sub, std::abs(static_cast<double>(sub[i]) - reference[i]));
          worst_word = std::max(worst_word, std::abs(static_cast<double>(word[i]) - reference[i]));
          worst_scalar = std::max(worst_scalar, std::abs(static_cast<double>(scalar[i]) - reference[i]));
        }
        CHECK_LE(worst_sub, tolerance);
        CHECK_LE(worst_word, tolerance);
        CHECK_LE(worst_scalar, tolerance);
      }
    }
  }
}

TEST_CASE("gather_qmm nvfp4 and mxfp8 decode: the subgroup kernel matches the scalar kernel and a host reference") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const auto& caps = omarchy::device(0).capabilities();
  bool has_sub;
  bool has_direct_word;
  {
    EnvGuard sub_env("MLX_OMARCHY_GATHER_QMM_SUB");
    unsetenv("MLX_OMARCHY_GATHER_QMM_SUB");
    const bool fp_common =
        (caps.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0u &&
        caps.storage_buffer_16bit_access &&
        omarchy::gather_qmm_sub_fp_default_part(caps.device_name, caps.driver_sha);
    has_sub = fp_common &&
        (caps.subgroup_size == 32u ||
         caps.subgroup_size_32_admitted_max_wg >= 256u);
    has_direct_word = fp_common &&
        (caps.subgroup_size == 32u ||
         caps.subgroup_size_32_admitted_max_wg >= 128u) &&
        omarchy::device(0).compute().binding_limit() >= 7;
  }
  std::mt19937 gen(92);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
  std::uniform_int_distribution<uint32_t> word_dist(0u, 0xFFFFFFFFu);
  // e4m3 scale bytes for nvfp4 (0x28..0x48: 2^-4..2^4). mxfp8 e8m0 bytes
  // run 120..132 (the mxfp4 case's band), narrowed under float16.
  std::uniform_int_distribution<int> fp8_scale_dist(0x28, 0x48);
  std::uniform_real_distribution<float> gs_dist(0.05f, 0.6f);
  const int experts = 8;
  const int index_count = 8;
  const std::vector<uint32_t> rhs_v{3, 3, 7, 0, 7, 5, 3, 1};
  struct Case {
    Dtype dtype;
    omarchy::ComputeKernel word_kernel;
    omarchy::ComputeKernel sub_kernel;
    omarchy::ComputeKernel scalar_kernel;
    omarchy::ComputeKernel sub_hgs_kernel;
    omarchy::ComputeKernel scalar_hgs_kernel;
    double relative_tolerance;
  };
  const std::vector<Case> cases{
      {bfloat16, omarchy::ComputeKernel::GatherQmmFpWordBF16,
       omarchy::ComputeKernel::GatherQmmNbSubFpBF16, omarchy::ComputeKernel::GatherQmmNbFpBF16,
       omarchy::ComputeKernel::GatherQmmNbSubFpHgsBF16, omarchy::ComputeKernel::GatherQmmNbFpHgsBF16, 8e-3},
      {float16, omarchy::ComputeKernel::GatherQmmFpWordF16,
       omarchy::ComputeKernel::GatherQmmNbSubFpF16, omarchy::ComputeKernel::GatherQmmNbFpF16,
       omarchy::ComputeKernel::GatherQmmNbSubFpHgsF16, omarchy::ComputeKernel::GatherQmmNbFpHgsF16, 2e-3},
      {float32, omarchy::ComputeKernel::GatherQmmFpWordF32,
       omarchy::ComputeKernel::GatherQmmNbSubFpF32, omarchy::ComputeKernel::GatherQmmNbFpF32,
       omarchy::ComputeKernel::GatherQmmNbSubFpHgsF32, omarchy::ComputeKernel::GatherQmmNbFpHgsF32, 1e-4},
  };
  for (const Case& c : cases) {
    if (c.dtype == float16 && !float16_available()) {
      continue;
    }
    for (int k : {96, 320, 2880}) {
      for (int n : {64, 100, 66}) {
        std::vector<float> x_all(static_cast<size_t>(index_count) * k);
        for (auto& value : x_all) {
          value = dist(gen);
        }
        array x = astype(array(x_all.begin(), Shape{index_count, 1, k}, float32), c.dtype, stream);
        std::vector<float> x_stored = readback_f32(stream, x);
        std::vector<uint32_t> lhs_v(index_count);
        for (int b = 0; b < index_count; ++b) {
          lhs_v[b] = static_cast<uint32_t>(b);
        }
        array lhs(lhs_v.begin(), Shape{index_count}, uint32);
        array rhs(rhs_v.begin(), Shape{index_count}, uint32);
        std::vector<float> gs_v(experts);
        for (auto& value : gs_v) {
          value = gs_dist(gen);
        }
        array gs(gs_v.begin(), Shape{experts}, float32);
        // Three layouts share the weight-word pool: nvfp4 (fp4 codes,
        // e4m3 scale bytes at group 16, per-expert global scale), mxfp8
        // (fp8 codes, e8m0 at 32), nvfp4 without the scale (plain fp
        // variant - the subgroup kernel serves it identically).
        struct Layout {
          const char* mode;
          int bits;
          int group;
          bool global_scale;
        };
        const Layout layouts[] = {
            {"nvfp4", 4, 16, true},
            {"mxfp8", 8, 32, false},
            {"nvfp4", 4, 16, false},
        };
        for (const Layout& layout : layouts) {
          const int words_per_row = k * layout.bits / 32;
          const int groups = k / layout.group;
          // An fp8 element reaches 448 and the full e8m0 band reaches 32:
          // at k=2880 the fp64 reference itself tops 2e5, so every correct
          // fp16 kernel saturates to inf and the check can never pass.
          // float16 runs of the fp8 layout take the low e8m0 band.
          const int e8m0_hi =
              (c.dtype == float16 && layout.bits == 8) ? 126 : 132;
          std::vector<uint32_t> w_all(static_cast<size_t>(experts) * n * words_per_row);
          for (auto& word : w_all) {
            word = word_dist(gen);
          }
          std::vector<uint8_t> scale_all(static_cast<size_t>(experts) * n * groups);
          for (auto& byte : scale_all) {
            byte = static_cast<uint8_t>(
                layout.group == 16
                    ? fp8_scale_dist(gen)
                    : std::uniform_int_distribution<int>(120, e8m0_hi)(gen));
          }
          array w_words(w_all.begin(), Shape{experts, n, words_per_row}, uint32);
          array scales(scale_all.begin(), Shape{experts, n, groups}, uint8);
          std::vector<double> reference(static_cast<size_t>(index_count) * n);
          double scale_of_output = 1e-6;
          for (int b = 0; b < index_count; ++b) {
            for (int col = 0; col < n; ++col) {
              const size_t row = (static_cast<size_t>(rhs_v[b]) * n + col);
              double sum = 0.0;
              for (int kk = 0; kk < k; ++kk) {
                uint32_t word = w_all[row * words_per_row + kk * layout.bits / 32];
                uint8_t code = static_cast<uint8_t>(
                    (word >> ((kk % (32 / layout.bits)) * layout.bits)) & ((1u << layout.bits) - 1u));
                float scale = layout.group == 16
                    ? host_fp8_decode(scale_all[row * groups + kk / layout.group])
                    : host_e8m0_decode(scale_all[row * groups + kk / layout.group]);
                float element = layout.bits == 8 ? host_fp8_decode(code) : host_fp4_decode(code);
                sum += static_cast<double>(x_stored[static_cast<size_t>(b) * k + kk]) *
                    static_cast<double>(scale * element);
              }
              if (layout.global_scale) {
                sum *= static_cast<double>(gs_v[rhs_v[b]]) / 2688.0;
              }
              reference[static_cast<size_t>(b) * n + col] = sum;
              scale_of_output = std::max(scale_of_output, std::abs(sum));
            }
          }
          auto run = [&](const char* sub, const char* direct, int64_t expected_kernel) {
            EnvGuard sub_guard("MLX_OMARCHY_GATHER_QMM_SUB");
            EnvGuard direct_guard("MLX_OMARCHY_GATHER_QMM_DIRECT");
            EnvGuard fp4_lut_guard("MLX_OMARCHY_GATHER_QMM_FP4_LUT");
          EnvGuard rows2_guard("MLX_OMARCHY_GATHER_QMM_FP4_ROWS2");
            unsetenv("MLX_OMARCHY_GATHER_QMM_FP4_LUT");
            if (sub != nullptr) {
              setenv("MLX_OMARCHY_GATHER_QMM_SUB", sub, 1);
            } else {
              unsetenv("MLX_OMARCHY_GATHER_QMM_SUB");
            }
            if (direct != nullptr) {
              setenv("MLX_OMARCHY_GATHER_QMM_DIRECT", direct, 1);
            } else {
              unsetenv("MLX_OMARCHY_GATHER_QMM_DIRECT");
            }
            array out = gather_qmm(
                x, w_words, scales, std::nullopt, lhs, rhs, true,
                layout.group, layout.bits, layout.mode,
                layout.global_scale ? std::optional<array>(gs) : std::nullopt,
                false, stream);
            REQUIRE(evaluation_error(out).empty());
            const int64_t kernel = omarchy::trace::counters().last_dispatched_kernel.load();
            std::vector<float> values = readback_f32(stream, out);
            CHECK_EQ(kernel, expected_kernel);
            return values;
          };
          INFO("dtype=" << c.dtype << " k=" << k << " n=" << n << " mode=" << layout.mode << " gs=" << layout.global_scale);
          const auto scalar_kernel = layout.global_scale ? c.scalar_hgs_kernel : c.scalar_kernel;
          const auto sub_kernel = layout.global_scale ? c.sub_hgs_kernel : c.sub_kernel;
          const std::vector<float> scalar =
              run("0", nullptr, static_cast<int64_t>(scalar_kernel));
          const std::vector<float> sub = has_sub
              ? run(nullptr, "0", static_cast<int64_t>(sub_kernel))
              : run(nullptr, "0", static_cast<int64_t>(scalar_kernel));
          const auto expected_word =
              (c.dtype == bfloat16)
              ? expected_fp4_word_kernel(layout.bits, layout.group, k, index_count)
              : c.word_kernel;
          const std::vector<float> word = has_direct_word
              ? run(nullptr, nullptr, static_cast<int64_t>(expected_word))
              : (has_sub ? run(nullptr, nullptr, static_cast<int64_t>(sub_kernel))
                         : run(nullptr, nullptr, static_cast<int64_t>(scalar_kernel)));
          REQUIRE_EQ(sub.size(), reference.size());
          REQUIRE_EQ(word.size(), reference.size());
          REQUIRE_EQ(scalar.size(), reference.size());
          const double tolerance = c.relative_tolerance * scale_of_output;
          double worst_sub = 0.0;
          double worst_word = 0.0;
          double worst_scalar = 0.0;
          double worst_pair = 0.0;
          double worst_word_pair = 0.0;
          for (size_t i = 0; i < reference.size(); ++i) {
            worst_sub = std::max(worst_sub, std::abs(static_cast<double>(sub[i]) - reference[i]));
            worst_word = std::max(worst_word, std::abs(static_cast<double>(word[i]) - reference[i]));
            worst_scalar = std::max(worst_scalar, std::abs(static_cast<double>(scalar[i]) - reference[i]));
            worst_pair = std::max(worst_pair, std::abs(static_cast<double>(sub[i]) - static_cast<double>(scalar[i])));
            worst_word_pair = std::max(worst_word_pair, std::abs(static_cast<double>(word[i]) - static_cast<double>(scalar[i])));
          }
          CHECK_LE(worst_sub, tolerance);
          CHECK_LE(worst_word, tolerance);
          CHECK_LE(worst_scalar, tolerance);
          CHECK_LE(worst_pair, tolerance);
          CHECK_LE(worst_word_pair, tolerance);
        }
      }
    }
  }
}

TEST_CASE("gather_qmm fp4 Group4 lanes kernels match a host reference in the 16-128 index band") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const auto& caps = omarchy::device(0).capabilities();
  // Mirrors the use_fp4_group4 gate in primitives.cpp: bf16 out, bits 4,
  // aligned scales (mxfp4 K%128, nvfp4 K%64), index_count in [16,128].
  const bool has_group4 =
      (caps.subgroup_size == 32u ||
       caps.subgroup_size_32_admitted_max_wg >= 256u) &&
      (caps.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0u &&
      caps.max_compute_work_group_invocations >= 256u &&
      caps.max_compute_work_group_size[0] >= 256u &&
      caps.max_compute_shared_memory_size >= 128u * 3u * 4u;
  const bool has_lanes = has_group4 &&
      (caps.subgroup_operations & VK_SUBGROUP_FEATURE_SHUFFLE_BIT) != 0u;
  if (!has_group4) {
    return;
  }
  std::mt19937 gen(117);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
  std::uniform_int_distribution<uint32_t> word_dist(0u, 0xFFFFFFFFu);
  std::uniform_int_distribution<int> e8m0_dist(120, 132);
  std::uniform_int_distribution<int> fp8_scale_dist(0x28, 0x48);
  std::uniform_real_distribution<float> gs_dist(2000.0f, 2688.0f);
  const int experts = 16;
  const int index_count = 64; // in [16,128] -> the Group4 site
  const int n = 64;
  // Duplicate experts across the index stream so pass-1 groups hit cnt>1.
  std::vector<uint32_t> rhs_v(index_count);
  for (int b = 0; b < index_count; ++b) {
    rhs_v[b] = static_cast<uint32_t>((b * 7 + b / 4) % experts);
  }
  std::vector<uint32_t> lhs_v(index_count);
  for (int b = 0; b < index_count; ++b) {
    lhs_v[b] = static_cast<uint32_t>(b);
  }
  struct Layout {
    const char* mode;
    int group;
    bool global_scale;
    const char* env;
    omarchy::ComputeKernel w2_kernel;
    omarchy::ComputeKernel l8_kernel;
    omarchy::ComputeKernel l16_kernel;
  };
  const bool is_g13c_r2 =
      caps.device_name.find("G13C") != std::string::npos;
  const bool is_nv_r2 =
      is_g13c_r2 || caps.device_name.find("G17C") != std::string::npos;
  const std::vector<Layout> layouts{
      {"mxfp4", 32, false, "MLX_OMARCHY_GATHER_MXFP4_GROUP4_LANES",
       omarchy::ComputeKernel::GatherQmmMxfp4W2Group4BF16,
       is_g13c_r2 ? omarchy::ComputeKernel::GatherQmmMxfp4Group4L8S8R2BF16
                  : omarchy::ComputeKernel::GatherQmmMxfp4Group4L8S8BF16,
       omarchy::ComputeKernel::GatherQmmMxfp4Group4L16S8BF16},
      {"nvfp4", 16, true, "MLX_OMARCHY_GATHER_NVFP4_GROUP4_LANES",
       omarchy::ComputeKernel::GatherQmmNvfp4W2Group4BF16,
       is_nv_r2 ? omarchy::ComputeKernel::GatherQmmNvfp4Group4L8S8R2BF16
                : omarchy::ComputeKernel::GatherQmmNvfp4Group4L8S8BF16,
       omarchy::ComputeKernel::GatherQmmNvfp4Group4L16S8BF16},
  };
  std::vector<float> gs_v(experts);
  for (auto& g : gs_v) {
    g = gs_dist(gen);
  }
  array gs(gs_v.begin(), Shape{experts}, float32);
  array lhs(lhs_v.begin(), Shape{index_count}, uint32);
  array rhs(rhs_v.begin(), Shape{index_count}, uint32);
  for (const Layout& layout : layouts) {
    for (int k : {384, 1152}) {
      const int words_per_row = k / 8;
      const int groups = k / layout.group;
      std::vector<uint32_t> w_all(static_cast<size_t>(experts) * n * words_per_row);
      for (auto& w : w_all) {
        w = word_dist(gen);
      }
      std::vector<uint8_t> s_all(static_cast<size_t>(experts) * n * groups);
      for (auto& s : s_all) {
        s = static_cast<uint8_t>(
            layout.group == 16 ? fp8_scale_dist(gen) : e8m0_dist(gen));
      }
      std::vector<float> x_all(static_cast<size_t>(index_count) * k);
      for (auto& v : x_all) {
        v = dist(gen);
      }
      array w_words(w_all.begin(), Shape{experts, n, words_per_row}, uint32);
      array scales(s_all.begin(), Shape{experts, n, groups}, uint8);
      array x = astype(
          array(x_all.begin(), Shape{index_count, 1, k}, float32),
          bfloat16,
          stream);
      std::vector<float> x_stored = readback_f32(stream, x);
      std::vector<double> reference(static_cast<size_t>(index_count) * n);
      double scale_of_output = 1e-6;
      for (int b = 0; b < index_count; ++b) {
        for (int col = 0; col < n; ++col) {
          const size_t row = (static_cast<size_t>(rhs_v[b]) * n + col);
          double sum = 0.0;
          for (int kk = 0; kk < k; ++kk) {
            uint32_t word = w_all[row * words_per_row + kk / 8];
            uint8_t code = static_cast<uint8_t>((word >> ((kk % 8) * 4)) & 0xFu);
            float scale = layout.group == 16
                ? host_fp8_decode(s_all[row * groups + kk / layout.group])
                : host_e8m0_decode(s_all[row * groups + kk / layout.group]);
            sum += static_cast<double>(x_stored[static_cast<size_t>(b) * k + kk]) *
                static_cast<double>(scale * host_fp4_decode(code));
          }
          if (layout.global_scale) {
            sum *= static_cast<double>(gs_v[rhs_v[b]]) / 2688.0;
          }
          reference[static_cast<size_t>(b) * n + col] = sum;
          scale_of_output = std::max(scale_of_output, std::abs(sum));
        }
      }
      auto run = [&](const char* lanes, int64_t expected_kernel) {
        EnvGuard g4_guard(layout.env);
        EnvGuard lut_guard("MLX_OMARCHY_GATHER_QMM_FP4_LUT");
        EnvGuard sub_guard("MLX_OMARCHY_GATHER_QMM_SUB");
        EnvGuard direct_guard("MLX_OMARCHY_GATHER_QMM_DIRECT");
        EnvGuard rows2_guard("MLX_OMARCHY_GATHER_QMM_FP4_ROWS2");
        EnvGuard nv_guard("MLX_OMARCHY_GATHER_NVFP4_LANES");
        EnvGuard mx_guard("MLX_OMARCHY_GATHER_MXFP4_LANES");
        EnvGuard g4r2_guard("MLX_OMARCHY_GATHER_NVFP4_GROUP4_R2");
        EnvGuard mxg4r2_guard("MLX_OMARCHY_GATHER_MXFP4_GROUP4_R2");
        unsetenv("MLX_OMARCHY_GATHER_NVFP4_LANES");
        unsetenv("MLX_OMARCHY_GATHER_MXFP4_LANES");
        unsetenv("MLX_OMARCHY_GATHER_NVFP4_GROUP4_R2");
        unsetenv("MLX_OMARCHY_GATHER_MXFP4_GROUP4_R2");
        if (lanes != nullptr) {
          setenv(layout.env, lanes, 1);
        } else {
          unsetenv(layout.env);
        }
        array out = gather_qmm(
            x, w_words, scales, std::nullopt, lhs, rhs, true,
            layout.group, 4, layout.mode,
            layout.global_scale ? std::optional<array>(gs) : std::nullopt,
            false, stream);
        REQUIRE(evaluation_error(out).empty());
        const int64_t kernel =
            omarchy::trace::counters().last_dispatched_kernel.load();
        std::vector<float> values = readback_f32(stream, out);
        CHECK_EQ(kernel, expected_kernel);
        return values;
      };
      INFO("mode=" << layout.mode << " k=" << k);
      const std::vector<float> w2 =
          run("32", static_cast<int64_t>(layout.w2_kernel));
      const double tolerance = 8e-3 * scale_of_output;
      for (const auto& arm : {std::pair<const char*, omarchy::ComputeKernel>{"8", layout.l8_kernel},
                              {"16", layout.l16_kernel}}) {
        if (!has_lanes) {
          break;
        }
        const std::vector<float> got =
            run(arm.first, static_cast<int64_t>(arm.second));
        REQUIRE_EQ(got.size(), reference.size());
        double worst = 0.0;
        double worst_vs_w2 = 0.0;
        for (size_t i = 0; i < reference.size(); ++i) {
          worst = std::max(worst, std::abs(static_cast<double>(got[i]) - reference[i]));
          worst_vs_w2 = std::max(worst_vs_w2, std::abs(static_cast<double>(got[i]) - static_cast<double>(w2[i])));
        }
        CHECK_LE(worst, tolerance);
        CHECK_LE(worst_vs_w2, tolerance);
      }
      REQUIRE_EQ(w2.size(), reference.size());
      double worst_w2 = 0.0;
      for (size_t i = 0; i < reference.size(); ++i) {
        worst_w2 = std::max(worst_w2, std::abs(static_cast<double>(w2[i]) - reference[i]));
      }
      CHECK_LE(worst_w2, tolerance);
      // Default-resolution guard: with the env unset the site must pick
      // the measured part default — mxfp4 lanes-8 on G13G (R1) and G13C (R2),
      // nvfp4 lanes-8 on G13G/G13C/G13D/G17C (R2 on G13C/G17C for 0-ULP
      // row-count parity), W2 everywhere else. A revert of any default would
      // fail this arm.
      const bool is_g13g =
          caps.device_name.find("G13G") != std::string::npos;
      const bool nv_default_lanes =
          is_g13g ||
          caps.device_name.find("G13C") != std::string::npos ||
          caps.device_name.find("G13D") != std::string::npos ||
          caps.device_name.find("G17C") != std::string::npos;
      int64_t expected_default;
      if (layout.group == 32) {
        expected_default = ((is_g13g || is_g13c_r2) && has_lanes)
            ? static_cast<int64_t>(layout.l8_kernel)
            : static_cast<int64_t>(layout.w2_kernel);
      } else {
        expected_default =
            (nv_default_lanes && has_lanes)
                ? static_cast<int64_t>(layout.l8_kernel)
                : static_cast<int64_t>(layout.w2_kernel);
      }
      const std::vector<float> deflt = run(nullptr, expected_default);
      REQUIRE_EQ(deflt.size(), reference.size());
      double worst_def = 0.0;
      for (size_t i = 0; i < reference.size(); ++i) {
        worst_def = std::max(
            worst_def,
            std::abs(static_cast<double>(deflt[i]) - reference[i]));
      }
      CHECK_LE(worst_def, tolerance);
    }
  }
}

TEST_CASE("direct NVFP4 R8 schedule is an opt-in for one G17C shape") {
  const std::string part = "Apple M5 Max (G17C B1)";
  EnvGuard flag("MLX_OMARCHY_GATHER_FP4_DOWN_R8");
  unsetenv("MLX_OMARCHY_GATHER_FP4_DOWN_R8");
  CHECK_FALSE(omarchy::gather_nvfp4_direct_r8(part, 1152, 2304, 8));
  setenv("MLX_OMARCHY_GATHER_FP4_DOWN_R8", "1", 1);
  CHECK(omarchy::gather_nvfp4_direct_r8(part, 1152, 2304, 8));
  CHECK_FALSE(omarchy::gather_nvfp4_direct_r8("G13C", 1152, 2304, 8));
  CHECK_FALSE(omarchy::gather_nvfp4_direct_r8(part, 2304, 2304, 8));
  CHECK_FALSE(omarchy::gather_nvfp4_direct_r8(part, 1152, 2304, 16));
  CHECK_FALSE(omarchy::gather_nvfp4_direct_r8(part, 1152, 2048, 8));
}

TEST_CASE("gather nvfp4 down R8S8: 0-ULP vs R4 on G17C device") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const auto& caps = omarchy::device(0).capabilities();
  if (caps.device_name.find("G17C") == std::string::npos) {
    return;
  }
  const int k = 1152;
  const int n = 2304;
  const int index_count = 8;
  const int experts = 8;
  std::mt19937 gen(9418);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
  std::uniform_int_distribution<uint32_t> word_dist(0u, 0xFFFFFFFFu);
  std::uniform_int_distribution<int> fp8_scale_dist(0x28, 0x48);
  std::uniform_real_distribution<float> gs_dist(0.05f, 0.6f);
  const int words_per_row = k * 4 / 32;
  const int groups = k / 16;
  std::vector<float> x_all(static_cast<size_t>(index_count) * k);
  for (auto& v : x_all) {
    v = dist(gen);
  }
  std::vector<uint32_t> w_all(static_cast<size_t>(experts) * n * words_per_row);
  for (auto& w : w_all) {
    w = word_dist(gen);
  }
  std::vector<uint8_t> s_all(static_cast<size_t>(experts) * n * groups);
  for (auto& s : s_all) {
    s = static_cast<uint8_t>(fp8_scale_dist(gen));
  }
  std::vector<uint32_t> rhs_v{2, 0, 3, 1, 2, 0, 3, 1};
  std::vector<uint32_t> lhs_v{0, 1, 2, 3, 4, 5, 6, 7};
  std::vector<float> gs_v(experts);
  for (auto& g : gs_v) {
    g = gs_dist(gen);
  }
  array x = astype(array(x_all.begin(), Shape{index_count, 1, k}, float32), bfloat16, stream);
  array w_words(w_all.begin(), Shape{experts, n, words_per_row}, uint32);
  array scales(s_all.begin(), Shape{experts, n, groups}, uint8);
  array lhs(lhs_v.begin(), Shape{index_count}, uint32);
  array rhs(rhs_v.begin(), Shape{index_count}, uint32);
  array gs(gs_v.begin(), Shape{experts}, float32);

  EnvGuard sub_guard("MLX_OMARCHY_GATHER_QMM_SUB");
  EnvGuard fp4_lut_guard("MLX_OMARCHY_GATHER_QMM_FP4_LUT");
  EnvGuard down_r8_guard("MLX_OMARCHY_GATHER_FP4_DOWN_R8");
  EnvGuard fp4_r2_guard("MLX_OMARCHY_GATHER_FP4_R2");
  unsetenv("MLX_OMARCHY_GATHER_QMM_FP4_LUT");
  unsetenv("MLX_OMARCHY_GATHER_FP4_R2");
  unsetenv("MLX_OMARCHY_GATHER_FP4_DOWN_R8");
  unsetenv("MLX_OMARCHY_GATHER_QMM_SUB");
  array r4 = gather_qmm(
      x, w_words, scales, std::nullopt, lhs, rhs, true, 16, 4, "nvfp4",
      std::optional<array>(gs), false, stream);
  REQUIRE(evaluation_error(r4).empty());
  CHECK_EQ(
      omarchy::trace::counters().last_dispatched_kernel.load(),
      static_cast<int64_t>(omarchy::ComputeKernel::GatherQmmNvfp4W2R4S8BF16));

  setenv("MLX_OMARCHY_GATHER_FP4_DOWN_R8", "1", 1);
  array r8 = gather_qmm(
      x, w_words, scales, std::nullopt, lhs, rhs, true, 16, 4, "nvfp4",
      std::optional<array>(gs), false, stream);
  REQUIRE(evaluation_error(r8).empty());
  CHECK_EQ(
      omarchy::trace::counters().last_dispatched_kernel.load(),
      static_cast<int64_t>(omarchy::ComputeKernel::GatherQmmNvfp4W2R8S8BF16));
  std::vector<float> r4_f = readback_f32(stream, r4);
  std::vector<float> r8_f = readback_f32(stream, r8);
  REQUIRE_EQ(r4_f.size(), static_cast<size_t>(n * index_count));
  REQUIRE_EQ(r8_f.size(), r4_f.size());
  CHECK(std::memcmp(r4_f.data(), r8_f.data(), r4_f.size() * sizeof(float)) == 0);
}

TEST_CASE("gather_qmm fp_word direct: Inkling-2-Mini shapes, partial rows, nonzero offsets, scalar global scale") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const auto& caps = omarchy::device(0).capabilities();
  bool has_direct_word;
  {
    EnvGuard sub_env("MLX_OMARCHY_GATHER_QMM_SUB");
    unsetenv("MLX_OMARCHY_GATHER_QMM_SUB");
    has_direct_word =
        (caps.subgroup_size == 32u || caps.subgroup_size_32_admitted_max_wg >= 128u) &&
        (caps.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0u &&
        caps.storage_buffer_16bit_access &&
        omarchy::gather_qmm_sub_fp_default_part(caps.device_name, caps.driver_sha) &&
        omarchy::device(0).compute().binding_limit() >= 7;
  }
  const bool has_fp4_lut = has_direct_word &&
      caps.max_compute_shared_memory_size >= 3072u;
  EnvGuard rows2_env("MLX_OMARCHY_GATHER_QMM_FP4_ROWS2");
  EnvGuard fp4_w2_env("MLX_OMARCHY_GATHER_QMM_FP4_W2");
  unsetenv("MLX_OMARCHY_GATHER_QMM_FP4_ROWS2");
  unsetenv("MLX_OMARCHY_GATHER_QMM_FP4_W2");
  CHECK(omarchy::gather_qmm_fp4word_rows2_part("Apple M1 (G13G B1)"));
  CHECK_FALSE(omarchy::gather_qmm_fp4word_rows2_part("Apple M1 Max (G13C B1)"));
  CHECK_FALSE(omarchy::gather_qmm_fp4word_rows2_part("Apple M5 Max (G17C B1)"));
  CHECK(omarchy::gather_qmm_fp4_w2_default_part("Apple M5 Max (G17C B1)"));
  CHECK(omarchy::gather_qmm_fp4_w2_default_part("Apple M1 (G13G B1)"));
  CHECK_FALSE(omarchy::gather_qmm_fp4_w2_default_part("Apple M1 Max (G13C B1)"));
  // G16C is shape-gated: R4S8 only at prefill-scale fan-out; decode and
  // draft-verify index counts stay on R2S8 (w85 Dec-12 Inkling-2-Mini
  // ABBA: +3.56% pf / -5.98% dec, ids bit-exact).
  CHECK(omarchy::gather_qmm_fp4_w2_default_part("Apple M4 Max (G16C B1)", 64u));
  CHECK(omarchy::gather_qmm_fp4_w2_default_part("Apple M4 Max (G16C B1)", 9328u));
  CHECK_FALSE(omarchy::gather_qmm_fp4_w2_default_part("Apple M4 Max (G16C B1)", 8u));
  CHECK_FALSE(omarchy::gather_qmm_fp4_w2_default_part("Apple M4 Max (G16C B1)", 32u));
  CHECK_FALSE(omarchy::gather_qmm_fp4_w2_default_part("Apple M4 Max (G16C B1)"));
  std::mt19937 gen(93);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
  std::uniform_int_distribution<uint32_t> word_dist(0u, 0xFFFFFFFFu);
  std::uniform_int_distribution<int> fp8_scale_dist(0x28, 0x48);
  std::uniform_real_distribution<float> gs_dist(0.05f, 0.6f);

  // Part 1: exact Inkling-2-Mini w13 (K=2304, N=2304) and w2 (K=1152, N=2304)
  // decode shapes (bf16, nvfp4 + per-expert global scale and mxfp8), plus odd
  // partial-subgroup column counts (n=1, 3, 5).
  struct ShapeCase {
    int k;
    int n;
    const char* mode;
    int bits;
    int group;
    bool global_scale;
  };
  const std::vector<ShapeCase> shape_cases{
      {2304, 2304, "nvfp4", 4, 16, true},
      {1152, 2304, "nvfp4", 4, 16, true},
      {2304, 2304, "mxfp8", 8, 32, false},
      {1152, 1, "nvfp4", 4, 16, true},
      {1152, 3, "nvfp4", 4, 16, true},
      {1152, 5, "mxfp8", 8, 32, false},
  };
  const int experts = 4;
  const int index_count = 4;
  const std::vector<uint32_t> rhs_v{2, 0, 3, 1};
  const std::vector<uint32_t> lhs_v{0, 1, 2, 3};
  for (const ShapeCase& sc : shape_cases) {
    const int words_per_row = sc.k * sc.bits / 32;
    const int groups = sc.k / sc.group;
    std::vector<float> x_all(static_cast<size_t>(index_count) * sc.k);
    for (auto& v : x_all) v = dist(gen);
    std::vector<uint32_t> w_all(static_cast<size_t>(experts) * sc.n * words_per_row);
    for (auto& w : w_all) w = word_dist(gen);
    std::vector<uint8_t> s_all(static_cast<size_t>(experts) * sc.n * groups);
    for (auto& s : s_all) {
      s = static_cast<uint8_t>(
          sc.group == 16 ? fp8_scale_dist(gen)
                         : std::uniform_int_distribution<int>(120, 130)(gen));
    }
    std::vector<float> gs_v(experts);
    for (auto& g : gs_v) g = gs_dist(gen);

    array x = astype(array(x_all.begin(), Shape{index_count, 1, sc.k}, float32), bfloat16, stream);
    array w_words(w_all.begin(), Shape{experts, sc.n, words_per_row}, uint32);
    array scales(s_all.begin(), Shape{experts, sc.n, groups}, uint8);
    array lhs(lhs_v.begin(), Shape{index_count}, uint32);
    array rhs(rhs_v.begin(), Shape{index_count}, uint32);
    array gs(gs_v.begin(), Shape{experts}, float32);

    EnvGuard sub_guard("MLX_OMARCHY_GATHER_QMM_SUB");
    EnvGuard direct_guard("MLX_OMARCHY_GATHER_QMM_DIRECT");
    EnvGuard fp4_lut_guard("MLX_OMARCHY_GATHER_QMM_FP4_LUT");
          EnvGuard rows2_guard("MLX_OMARCHY_GATHER_QMM_FP4_ROWS2");
    unsetenv("MLX_OMARCHY_GATHER_QMM_FP4_LUT");
    setenv("MLX_OMARCHY_GATHER_QMM_SUB", "0", 1);
    array out_scalar = gather_qmm(
        x, w_words, scales, std::nullopt, lhs, rhs, true,
        sc.group, sc.bits, sc.mode,
        sc.global_scale ? std::optional<array>(gs) : std::nullopt,
        false, stream);
    REQUIRE(evaluation_error(out_scalar).empty());
    std::vector<float> ref = readback_f32(stream, out_scalar);

    unsetenv("MLX_OMARCHY_GATHER_QMM_SUB");
    unsetenv("MLX_OMARCHY_GATHER_QMM_DIRECT");
    array out_word = gather_qmm(
        x, w_words, scales, std::nullopt, lhs, rhs, true,
        sc.group, sc.bits, sc.mode,
        sc.global_scale ? std::optional<array>(gs) : std::nullopt,
        false, stream);
    REQUIRE(evaluation_error(out_word).empty());
    const int64_t kernel = omarchy::trace::counters().last_dispatched_kernel.load();
    std::vector<float> got = readback_f32(stream, out_word);
    if (has_direct_word) {
      const auto expected_kernel =
          expected_fp4_word_kernel(sc.bits, sc.group, sc.k, index_count);
      CHECK_EQ(kernel, static_cast<int64_t>(expected_kernel));
    }
    REQUIRE_EQ(got.size(), ref.size());
    double max_mag = 1e-6;
    double max_diff = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
      max_mag = std::max(max_mag, std::abs(static_cast<double>(ref[i])));
      max_diff = std::max(max_diff, std::abs(static_cast<double>(got[i]) - static_cast<double>(ref[i])));
    }
    INFO("k=" << sc.k << " n=" << sc.n << " mode=" << sc.mode);
    CHECK_LE(max_diff, 8e-3 * max_mag);
  }

  // Part 2: nonzero buffer offsets on x, w, scales, lhs, rhs, and a sliced
  // per-expert global scale (shape (experts,) at nonzero offset), plus a
  // scalar global scale via gather_qqmm (shape (1,) at nonzero offset).
  {
    const int k = 128;
    const int n = 10;
    const int words_per_row = k * 4 / 32;
    const int groups = k / 16;
    std::vector<float> x_pad(static_cast<size_t>(index_count + 2) * k);
    for (auto& v : x_pad) v = dist(gen);
    array x_full = astype(array(x_pad.begin(), Shape{index_count + 2, 1, k}, float32), bfloat16, stream);
    x_full.eval();
    array x_slice = slice(x_full, Shape{1, 0, 0}, Shape{index_count + 1, 1, k});

    std::vector<uint32_t> w_pad(static_cast<size_t>(experts + 1) * n * words_per_row);
    for (auto& w : w_pad) w = word_dist(gen);
    array w_full(w_pad.begin(), Shape{experts + 1, n, words_per_row}, uint32);
    w_full.eval();
    array w_slice = slice(w_full, Shape{1, 0, 0}, Shape{experts + 1, n, words_per_row});

    std::vector<uint8_t> s_pad(static_cast<size_t>(experts + 1) * n * groups);
    for (auto& s : s_pad) s = static_cast<uint8_t>(fp8_scale_dist(gen));
    array s_full(s_pad.begin(), Shape{experts + 1, n, groups}, uint8);
    s_full.eval();
    array s_slice = slice(s_full, Shape{1, 0, 0}, Shape{experts + 1, n, groups});

    std::vector<uint32_t> idx_pad{99u, 0u, 1u, 2u, 3u, 99u, 2u, 0u, 3u, 1u};
    array idx_full(idx_pad.begin(), Shape{10}, uint32);
    idx_full.eval();
    array lhs_slice = slice(idx_full, Shape{1}, Shape{5});
    array rhs_slice = slice(idx_full, Shape{6}, Shape{10});

    std::vector<float> gs_pad{9.0f, 8.0f, 0.17f, 0.31f, 0.43f, 0.59f, 7.0f};
    array gs_full(gs_pad.begin(), Shape{7}, float32);
    gs_full.eval();
    array gs_slice = slice(gs_full, Shape{2}, Shape{2 + experts});

    EnvGuard sub_guard("MLX_OMARCHY_GATHER_QMM_SUB");
    EnvGuard direct_guard("MLX_OMARCHY_GATHER_QMM_DIRECT");
    EnvGuard fp4_lut_guard("MLX_OMARCHY_GATHER_QMM_FP4_LUT");
          EnvGuard rows2_guard("MLX_OMARCHY_GATHER_QMM_FP4_ROWS2");
    unsetenv("MLX_OMARCHY_GATHER_QMM_FP4_LUT");
    setenv("MLX_OMARCHY_GATHER_QMM_SUB", "0", 1);
    array out_scalar = gather_qmm(
        x_slice, w_slice, s_slice, std::nullopt, lhs_slice, rhs_slice, true,
        16, 4, "nvfp4", std::optional<array>(gs_slice), false, stream);
    REQUIRE(evaluation_error(out_scalar).empty());
    std::vector<float> ref = readback_f32(stream, out_scalar);

    unsetenv("MLX_OMARCHY_GATHER_QMM_SUB");
    unsetenv("MLX_OMARCHY_GATHER_QMM_DIRECT");
    array out_word = gather_qmm(
        x_slice, w_slice, s_slice, std::nullopt, lhs_slice, rhs_slice, true,
        16, 4, "nvfp4", std::optional<array>(gs_slice), false, stream);
    REQUIRE(evaluation_error(out_word).empty());
    const int64_t kernel = omarchy::trace::counters().last_dispatched_kernel.load();
    std::vector<float> got = readback_f32(stream, out_word);
    if (has_direct_word) {
      const auto expected_kernel = expected_fp4_word_kernel(4, 16, k, index_count);
      CHECK_EQ(kernel, static_cast<int64_t>(expected_kernel));
    }
    REQUIRE_EQ(got.size(), ref.size());
    double max_mag = 1e-6;
    double max_diff = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
      max_mag = std::max(max_mag, std::abs(static_cast<double>(ref[i])));
      max_diff = std::max(max_diff, std::abs(static_cast<double>(got[i]) - static_cast<double>(ref[i])));
    }
    CHECK_LE(max_diff, 8e-3 * max_mag);

    // Part 3: MLX_OMARCHY_GATHER_QMM_FP4_LUT=0 kill switch, mxfp4 group-32,
    // and large-magnitude |x| >= 512 SWAR FP32 fallback safety.
    {
      setenv("MLX_OMARCHY_GATHER_QMM_FP4_LUT", "0", 1);
      array out_legacy = gather_qmm(
          x_slice, w_slice, s_slice, std::nullopt, lhs_slice, rhs_slice, true,
          16, 4, "nvfp4", std::optional<array>(gs_slice), false, stream);
      REQUIRE(evaluation_error(out_legacy).empty());
      if (has_direct_word) {
        CHECK_EQ(
            omarchy::trace::counters().last_dispatched_kernel.load(),
            static_cast<int64_t>(omarchy::ComputeKernel::GatherQmmFpWordBF16));
      }
      // GatherQmmFp4WordBF16 preserves GatherQmmFpWordBF16's exact float32 FMA
      // and subgroupAdd order bit for bit.
      std::vector<float> legacy_vals = readback_f32(stream, out_legacy);
      REQUIRE_EQ(legacy_vals.size(), got.size());
      for (size_t i = 0; i < got.size(); ++i) {
        CHECK_EQ(got[i], legacy_vals[i]);
      }
      unsetenv("MLX_OMARCHY_GATHER_QMM_FP4_LUT");

      std::vector<float> x_big_v(static_cast<size_t>(index_count) * k);
      for (size_t i = 0; i < x_big_v.size(); ++i) {
        x_big_v[i] = ((i & 1u) ? -1024.0f : 1024.0f) + dist(gen) * 256.0f;
      }
      array x_big = astype(
          array(x_big_v.begin(), Shape{index_count, 1, k}, float32),
          bfloat16, stream);
      array lhs_0(lhs_v.begin(), Shape{index_count}, uint32);
      array rhs_0(rhs_v.begin(), Shape{index_count}, uint32);
      std::vector<uint32_t> w_0_v(
          w_pad.begin(), w_pad.begin() + static_cast<size_t>(experts) * n * words_per_row);
      array w_0(w_0_v.begin(), Shape{experts, n, words_per_row}, uint32);
      std::vector<uint8_t> s_mx(static_cast<size_t>(experts) * n * (k / 32), 127u);
      array s_mx_arr(s_mx.begin(), Shape{experts, n, k / 32}, uint8);

      setenv("MLX_OMARCHY_GATHER_QMM_SUB", "0", 1);
      array big_ref_arr = gather_qmm(
          x_big, w_0, s_mx_arr, std::nullopt, lhs_0, rhs_0, true,
          32, 4, "mxfp4", std::nullopt, false, stream);
      REQUIRE(evaluation_error(big_ref_arr).empty());
      std::vector<float> big_ref = readback_f32(stream, big_ref_arr);

      unsetenv("MLX_OMARCHY_GATHER_QMM_SUB");
      unsetenv("MLX_OMARCHY_GATHER_QMM_DIRECT");
      array big_got_arr = gather_qmm(
          x_big, w_0, s_mx_arr, std::nullopt, lhs_0, rhs_0, true,
          32, 4, "mxfp4", std::nullopt, false, stream);
      REQUIRE(evaluation_error(big_got_arr).empty());
      if (has_fp4_lut) {
        CHECK_EQ(
            omarchy::trace::counters().last_dispatched_kernel.load(),
            static_cast<int64_t>(expected_fp4_word_kernel(4, 32, k, index_count)));
      }
      std::vector<float> big_got = readback_f32(stream, big_got_arr);
      REQUIRE_EQ(big_got.size(), big_ref.size());
      double big_mag = 1e-6;
      double big_diff = 0.0;
      for (size_t i = 0; i < big_ref.size(); ++i) {
        REQUIRE(std::isfinite(big_got[i]));
        big_mag = std::max(big_mag, std::abs(static_cast<double>(big_ref[i])));
        big_diff = std::max(
            big_diff,
            std::abs(static_cast<double>(big_got[i]) - static_cast<double>(big_ref[i])));
      }
      CHECK_LE(big_diff, 8e-3 * big_mag);

      // Extreme-activation cancellation test: x[14] = -2^127, x[15] = +2^127
      // with weight 6.0 (nibble 0x7) and scale 1.0 (fp8 0x38). In the 2^-14
      // scaled domain these products cancel to exact 0.0 without overflowing
      // f32, matching GatherQmmFpWordBF16 bit for bit.
      constexpr int ext_k = 64;
      constexpr int ext_n = 4;
      std::vector<float> x_ext_v(ext_k, 0.0f);
      x_ext_v[14] = -std::ldexp(1.0f, 127);
      x_ext_v[15] = std::ldexp(1.0f, 127);
      array x_ext = astype(
          array(x_ext_v.begin(), Shape{1, 1, ext_k}, float32),
          bfloat16, stream);
      std::vector<uint32_t> w_ext_v(static_cast<size_t>(ext_n) * (ext_k / 8), 0x77777777u);
      array w_ext(w_ext_v.begin(), Shape{1, ext_n, ext_k / 8}, uint32);
      std::vector<uint8_t> s_ext_v(static_cast<size_t>(ext_n) * (ext_k / 16), 0x38u);
      array s_ext(s_ext_v.begin(), Shape{1, ext_n, ext_k / 16}, uint8);
      array idx_zero(std::vector<uint32_t>{0u}.begin(), Shape{1}, uint32);

      setenv("MLX_OMARCHY_GATHER_QMM_FP4_LUT", "0", 1);
      array ext_leg_arr = gather_qmm(
          x_ext, w_ext, s_ext, std::nullopt, idx_zero, idx_zero, true,
          16, 4, "nvfp4", std::nullopt, false, stream);
      REQUIRE(evaluation_error(ext_leg_arr).empty());
      std::vector<float> ext_leg = readback_f32(stream, ext_leg_arr);

      unsetenv("MLX_OMARCHY_GATHER_QMM_FP4_LUT");
      array ext_got_arr = gather_qmm(
          x_ext, w_ext, s_ext, std::nullopt, idx_zero, idx_zero, true,
          16, 4, "nvfp4", std::nullopt, false, stream);
      REQUIRE(evaluation_error(ext_got_arr).empty());
      if (has_fp4_lut) {
        CHECK_EQ(
            omarchy::trace::counters().last_dispatched_kernel.load(),
            static_cast<int64_t>(expected_fp4_word_kernel(4, 16, ext_k, 1)));
      }
      std::vector<float> ext_got = readback_f32(stream, ext_got_arr);
      REQUIRE_EQ(ext_got.size(), ext_leg.size());
      // Only the word kernels sum in the 2^-14 domain. Every fallback route
      // overflows to inf - inf = NaN, as the f32 host math does.
      if (has_direct_word) {
        for (size_t i = 0; i < ext_got.size(); ++i) {
          CHECK(std::isfinite(ext_got[i]));
          CHECK_EQ(ext_got[i], 0.0f);
          CHECK_EQ(ext_got[i], ext_leg[i]);
        }
      }
    }

    // Scalar global scale via gather_qqmm (gs_scalar.size() == 1 at nonzero offset).
    array gs_scalar = slice(gs_full, Shape{2}, Shape{3});
    array gs_x(1.0f);
    setenv("MLX_OMARCHY_GATHER_QMM_SUB", "0", 1);
    array qq_scalar = gather_qqmm(
        x_slice, w_slice, s_slice, lhs_slice, rhs_slice, 16, 4, "nvfp4",
        std::optional<array>(gs_x), std::optional<array>(gs_scalar), false, stream);
    REQUIRE(evaluation_error(qq_scalar).empty());
    std::vector<float> qq_ref = readback_f32(stream, qq_scalar);

    unsetenv("MLX_OMARCHY_GATHER_QMM_SUB");
    unsetenv("MLX_OMARCHY_GATHER_QMM_DIRECT");
    array qq_word = gather_qqmm(
        x_slice, w_slice, s_slice, lhs_slice, rhs_slice, 16, 4, "nvfp4",
        std::optional<array>(gs_x), std::optional<array>(gs_scalar), false, stream);
    REQUIRE(evaluation_error(qq_word).empty());
    std::vector<float> qq_got = readback_f32(stream, qq_word);
    REQUIRE_EQ(qq_got.size(), qq_ref.size());
    double qq_mag = 1e-6;
    double qq_diff = 0.0;
    for (size_t i = 0; i < qq_ref.size(); ++i) {
      qq_mag = std::max(qq_mag, std::abs(static_cast<double>(qq_ref[i])));
      qq_diff = std::max(qq_diff, std::abs(static_cast<double>(qq_got[i]) - static_cast<double>(qq_ref[i])));
    }
    CHECK_LE(qq_diff, 8e-3 * qq_mag);
  }
}

TEST_CASE("gather_qmm tile route stays off below four rows per expert") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  // 64 rows over 32 experts: 2 rows per expert, past the 64-row floor but under the
  // measured break-even (H71: 0.55x at 1 row per expert, 0.81x at 2, 1.36x at 4).
  const int experts = 32;
  const int rows = 64;
  const int n = 64;
  const int k = 64;
  std::vector<uint32_t> rhs_v;
  for (int e = 0; e < experts; ++e) {
    rhs_v.insert(rhs_v.end(), rows / experts, static_cast<uint32_t>(e));
  }
  array w = astype(
      random::normal({experts, n, k}, float32, 0.0f, 1.0f, std::nullopt, stream),
      bfloat16,
      stream);
  auto parts = quantize(w, 64, 4, "affine", std::nullopt, stream);
  array x = astype(
      random::normal({rows, 1, k}, float32, 0.0f, 1.0f, std::nullopt, stream),
      bfloat16,
      stream);
  array rhs(rhs_v.begin(), Shape{rows}, uint32);
  setenv("MLX_OMARCHY_GATHER_QMM_TILE", "1", 1);
  array out = gather_qmm(
      x, parts[0], parts[1], parts[2], std::nullopt, rhs, true, 64, 4, "affine",
      std::nullopt, true, stream);
  REQUIRE(evaluation_error(out).empty());
  const int64_t kernel = omarchy::trace::counters().last_dispatched_kernel.load();
  unsetenv("MLX_OMARCHY_GATHER_QMM_TILE");
  CHECK(kernel != static_cast<int64_t>(omarchy::ComputeKernel::GatherQmmTileBF16));
  CHECK(kernel != static_cast<int64_t>(omarchy::ComputeKernel::GatherQmmTileF16));
}

// The tile route lost its break-even after the per-row kernels got faster
// (M1 Max, Qwen3-30B-A3B dims: 0.29x-0.53x at 16-64 rows/expert), so the
// default is the per-row route and the tile route is opt-in only.
TEST_CASE("gather_qmm tile route is opt-in at tile-eligible shapes") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  // 128 rows over 8 experts: 16 rows per expert, above every tile gate
  // (index_count >= 64 and >= 4 * experts, K/N multiples of 64).
  const int experts = 8;
  const int rows = 128;
  const int n = 64;
  const int k = 64;
  std::vector<uint32_t> rhs_v;
  for (int e = 0; e < experts; ++e) {
    rhs_v.insert(rhs_v.end(), rows / experts, static_cast<uint32_t>(e));
  }
  array w = astype(
      random::normal({experts, n, k}, float32, 0.0f, 1.0f, std::nullopt, stream),
      bfloat16,
      stream);
  auto parts = quantize(w, 64, 4, "affine", std::nullopt, stream);
  array x = astype(
      random::normal({rows, 1, k}, float32, 0.0f, 1.0f, std::nullopt, stream),
      bfloat16,
      stream);
  array rhs(rhs_v.begin(), Shape{rows}, uint32);
  const int64_t tile_kernel = static_cast<int64_t>(
      omarchy::ComputeKernel::GatherQmmTileBF16);

  unsetenv("MLX_OMARCHY_GATHER_QMM_TILE");
  array out_default = gather_qmm(
      x, parts[0], parts[1], parts[2], std::nullopt, rhs, true, 64, 4, "affine",
      std::nullopt, true, stream);
  REQUIRE(evaluation_error(out_default).empty());
  CHECK(omarchy::trace::counters().last_dispatched_kernel.load() != tile_kernel);

  setenv("MLX_OMARCHY_GATHER_QMM_TILE", "1", 1);
  array out_opt_in = gather_qmm(
      x, parts[0], parts[1], parts[2], std::nullopt, rhs, true, 64, 4, "affine",
      std::nullopt, true, stream);
  REQUIRE(evaluation_error(out_opt_in).empty());
  CHECK(omarchy::trace::counters().last_dispatched_kernel.load() == tile_kernel);
  unsetenv("MLX_OMARCHY_GATHER_QMM_TILE");
}

// Sorted-expert prefill route of gather_qmm (shaders/gather_qmm_tile.comp):
// x is [B, 1, K] with one expert id per row and the ids sorted, the shape
// mlx-lm's SwitchLinear passes at N*k >= 64 rows. The tile kernel must equal
// an f32 reference built on the GPU stream, and the per-row subgroup route
// (MLX_OMARCHY_GATHER_QMM_TILE=0), whatever the expert-run lengths: runs
// shorter than a 32-row tile, runs spanning tiles, an expert with no rows,
// and ids that are not actually sorted.
TEST_CASE("gather_qmm sorted-expert tile route matches the f32 reference and the per-row route") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  auto rel_l2 = [](const std::vector<float>& got, const std::vector<float>& want) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < want.size(); ++i) {
      double d = double(got[i]) - double(want[i]);
      num += d * d;
      den += double(want[i]) * double(want[i]);
    }
    return std::sqrt(num) / std::max(std::sqrt(den), 1e-12);
  };
  auto run_case = [&](const std::vector<int>& counts,
                      int n,
                      int k,
                      Dtype dtype,
                      bool shuffled,
                      double tolerance) {
    const int experts = static_cast<int>(counts.size());
    std::vector<uint32_t> rhs_v;
    for (int e = 0; e < experts; ++e) {
      rhs_v.insert(rhs_v.end(), counts[e], static_cast<uint32_t>(e));
    }
    if (shuffled) {
      std::mt19937 gen(7);
      std::shuffle(rhs_v.begin(), rhs_v.end(), gen);
    }
    const int rows = static_cast<int>(rhs_v.size());
    array w = astype(
        random::normal({experts, n, k}, float32, 0.0f, 1.0f, std::nullopt, stream),
        dtype,
        stream);
    auto parts = quantize(w, 64, 4, "affine", std::nullopt, stream);
    array x = astype(
        random::normal({rows, 1, k}, float32, 0.0f, 1.0f, std::nullopt, stream),
        dtype,
        stream);
    array rhs(rhs_v.begin(), Shape{rows}, uint32);
    array w_deq = dequantize(
        parts[0], parts[1], parts[2], 64, 4, "affine", std::nullopt, float32, stream);
    array w_sel = take(w_deq, rhs, 0, stream);
    array reference = matmul(
        astype(x, float32, stream), swapaxes(w_sel, 1, 2, stream), stream);
    reference.eval();
    const float* ref_data = reference.data<float>();
    std::vector<float> expected(ref_data, ref_data + reference.size());

    // CPU reference (the G18G guard check): dequant the exact words, scales
    // and biases the device buffers carry and contract in double on the
    // host. The tile kernel can then be proven identical to a reference
    // that never ran on the GPU - the guard this test exists for is a
    // driver defect, so a GPU-built reference could share it.
    parts[0].eval();
    parts[1].eval();
    parts[2].eval();
    array x_f32 = astype(x, float32, stream);
    x_f32.eval();
    omarchy::get_command_encoder(stream).synchronize();
    const uint32_t* w_words_h = parts[0].data<uint32_t>();
    std::vector<float> scales_h =
        readback_f32(stream, astype(parts[1], float32, stream));
    std::vector<float> biases_h =
        readback_f32(stream, astype(parts[2], float32, stream));
    const float* x_h = x_f32.data<float>();
    const int words_per_row = k / 8;
    const int groups = k / 64;
    std::vector<float> expected_cpu(static_cast<size_t>(rows) * n);
    for (int p = 0; p < rows; ++p) {
      const uint32_t* expert_words =
          w_words_h + static_cast<size_t>(rhs_v[p]) * n * words_per_row;
      const float* expert_scales =
          scales_h.data() + static_cast<size_t>(rhs_v[p]) * n * groups;
      const float* expert_biases =
          biases_h.data() + static_cast<size_t>(rhs_v[p]) * n * groups;
      for (int c = 0; c < n; ++c) {
        double acc = 0.0;
        for (int inner = 0; inner < k; ++inner) {
          uint32_t word = expert_words[c * words_per_row + inner / 8];
          uint32_t code = (word >> (4 * (inner % 8))) & 0xfu;
          int group = inner / 64;
          double dequant = static_cast<double>(code) *
                  expert_scales[c * groups + group] +
              expert_biases[c * groups + group];
          acc += static_cast<double>(x_h[p * k + inner]) * dequant;
        }
        expected_cpu[static_cast<size_t>(p) * n + c] = static_cast<float>(acc);
      }
    }

    auto run_gather = [&](const char* tile) {
      setenv("MLX_OMARCHY_GATHER_QMM_TILE", tile, 1);
      array out = gather_qmm(
          x,
          parts[0],
          parts[1],
          parts[2],
          // No lhs: ops.cpp sets right_sorted only when just the rhs indices
          // are given, the way mlx-lm's SwitchLinear calls gather_qmm.
          std::nullopt,
          rhs,
          /*transpose=*/true,
          64,
          4,
          "affine",
          std::nullopt,
          /*sorted_indices=*/true,
          stream);
      REQUIRE(evaluation_error(out).empty());
      int64_t kernel = omarchy::trace::counters().last_dispatched_kernel.load();
      return std::make_pair(readback_f32(stream, out), kernel);
    };
    auto tiled = run_gather("1");
    auto per_row = run_gather("0");
    unsetenv("MLX_OMARCHY_GATHER_QMM_TILE");

    const int64_t tile_kernel = static_cast<int64_t>(
        dtype == float16 ? omarchy::ComputeKernel::GatherQmmTileF16
                         : omarchy::ComputeKernel::GatherQmmTileBF16);
    REQUIRE_EQ(tiled.second, tile_kernel);
    CHECK(per_row.second != tile_kernel);

    double vs_ref = rel_l2(tiled.first, expected);
    double vs_row = rel_l2(tiled.first, per_row.first);
    double vs_cpu = rel_l2(tiled.first, expected_cpu);
    size_t identical = 0;
    for (size_t i = 0; i < expected.size(); ++i) {
      identical += tiled.first[i] == per_row.first[i];
    }
    std::cout << "[gather_qmm_tile] rows=" << rows << " E=" << experts << " N=" << n
              << " K=" << k << (dtype == float16 ? " f16" : " bf16")
              << (shuffled ? " shuffled" : "") << " tile-vs-f32-ref " << vs_ref
              << " tile-vs-cpu-ref " << vs_cpu
              << " tile-vs-per-row " << vs_row << " bit-identical "
              << identical << "/" << expected.size() << "\n";
    std::string what_ref = "tile route vs f32 reference, rel L2 " +
        std::to_string(vs_ref) + " rows=" + std::to_string(rows);
    std::string what_cpu = "tile route vs CPU reference, rel L2 " +
        std::to_string(vs_cpu) + " rows=" + std::to_string(rows);
    std::string what_row = "tile route vs per-row route, rel L2 " +
        std::to_string(vs_row) + " rows=" + std::to_string(rows);
    CHECK_MESSAGE(vs_ref <= tolerance, what_ref);
    CHECK_MESSAGE(vs_cpu <= tolerance, what_cpu);
    CHECK_MESSAGE(vs_row <= tolerance, what_row);
  };

  run_case({50, 0, 31, 33, 64, 22}, 128, 128, bfloat16, false, 0.01);
  run_case({1, 95}, 64, 192, bfloat16, false, 0.01);
  run_case({50, 0, 31, 33, 64, 22}, 128, 128, bfloat16, true, 0.01);
  // M6X-01 (mesa#737 guard): runs so short that one 32-row tile holds 8+
  // expert runs. On the old 256-lane kernel, subgroups 4-7 read expert 0
  // and scanned different run boundaries - divergent barriers, the exact
  // hang shape. The 128-lane kernel must produce the CPU-reference output.
  run_case({4, 4, 4, 4, 4, 4, 4, 4, 32, 28}, 128, 128, bfloat16, false, 0.01);
  run_case({2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 32, 32}, 64, 128,
           bfloat16, false, 0.01);
  if (float16_available()) {
    run_case({40, 40, 40}, 192, 64, float16, false, 0.005);
    run_case({4, 4, 4, 4, 4, 4, 4, 4, 8, 8, 8, 8, 24, 32}, 128, 64, float16,
             false, 0.005);
  }
}

TEST_CASE("gather_qmm coopmat8 bf16-as-f16 tile matches f32 reference in both expert modes") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  auto& dev = omarchy::get_command_encoder(stream).device();
  const auto& caps = dev.capabilities();
  constexpr uint32_t kCm8SharedBytes =
      (32u * 5u + 128u * 5u) * 16u + 4u * 64u * 4u + 32u * 8u;
  if (!caps.storage_buffer_16bit_access || !caps.shader_float16 ||
      !caps.shader_int16 || !caps.cooperative_matrix_f16_8 ||
      (caps.subgroup_size != 32u &&
       caps.subgroup_size_32_admitted_max_wg < 128u) ||
      caps.max_compute_shared_memory_size < kCm8SharedBytes ||
      dev.compute().binding_limit() < 7u) {
    skip("gather_qmm coopmat8 bf16-as-f16 requires f16 8x8x8 coopmat + int16 + sg32");
    return;
  }

  auto rel_l2 = [](const std::vector<float>& got, const std::vector<float>& want) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < want.size(); ++i) {
      double d = double(got[i]) - double(want[i]);
      num += d * d;
      den += double(want[i]) * double(want[i]);
    }
    return std::sqrt(num) / std::max(std::sqrt(den), 1e-12);
  };

  auto run_case = [&](const std::vector<int>& counts,
                      int n,
                      int k,
                      bool expert_mode,
                      double tolerance) {
    const int experts = static_cast<int>(counts.size());
    std::vector<uint32_t> rhs_v;
    for (int e = 0; e < experts; ++e) {
      rhs_v.insert(rhs_v.end(), counts[e], static_cast<uint32_t>(e));
    }
    const int rows = static_cast<int>(rhs_v.size());
    array w = astype(
        random::normal({experts, n, k}, float32, 0.0f, 1.0f, std::nullopt, stream),
        bfloat16,
        stream);
    auto parts = quantize(w, 64, 4, "affine", std::nullopt, stream);
    array x = astype(
        random::normal({rows, 1, k}, float32, 0.0f, 1.0f, std::nullopt, stream),
        bfloat16,
        stream);
    array rhs(rhs_v.begin(), Shape{rows}, uint32);

    // Double-precision CPU reference directly over quantized words/scales/biases.
    parts[0].eval();
    parts[1].eval();
    parts[2].eval();
    array x_f32 = astype(x, float32, stream);
    x_f32.eval();
    omarchy::get_command_encoder(stream).synchronize();
    const uint32_t* w_words_h = parts[0].data<uint32_t>();
    std::vector<float> scales_h =
        readback_f32(stream, astype(parts[1], float32, stream));
    std::vector<float> biases_h =
        readback_f32(stream, astype(parts[2], float32, stream));
    const float* x_h = x_f32.data<float>();
    const int words_per_row = k / 8;
    const int groups = k / 64;
    std::vector<float> expected_cpu(static_cast<size_t>(rows) * n);
    for (int p = 0; p < rows; ++p) {
      const uint32_t* expert_words =
          w_words_h + static_cast<size_t>(rhs_v[p]) * n * words_per_row;
      const float* expert_scales =
          scales_h.data() + static_cast<size_t>(rhs_v[p]) * n * groups;
      const float* expert_biases =
          biases_h.data() + static_cast<size_t>(rhs_v[p]) * n * groups;
      for (int c = 0; c < n; ++c) {
        double acc = 0.0;
        for (int inner = 0; inner < k; ++inner) {
          uint32_t word = expert_words[c * words_per_row + inner / 8];
          uint32_t code = (word >> (4 * (inner % 8))) & 0xfu;
          int group = inner / 64;
          double dequant = static_cast<double>(code) *
                  expert_scales[c * groups + group] +
              expert_biases[c * groups + group];
          acc += static_cast<double>(x_h[p * k + inner]) * dequant;
        }
        expected_cpu[static_cast<size_t>(p) * n + c] = static_cast<float>(acc);
      }
    }

    setenv("MLX_OMARCHY_GATHER_QMM_TILE", "0", 1);
    setenv("MLX_OMARCHY_GATHER_QMM_COOPMAT16", "0", 1);
    setenv("MLX_OMARCHY_GATHER_QMM_COOPMAT8", "1", 1);
    setenv("MLX_OMARCHY_GATHER_QMM_COOPMAT8_F16_BF16", "1", 1);
    setenv("MLX_OMARCHY_GATHER_QMM_COOPMAT8_EXPERT", expert_mode ? "1" : "0", 1);
    omarchy::env_note_eval();

    array out = gather_qmm(
        x,
        parts[0],
        parts[1],
        parts[2],
        std::nullopt,
        rhs,
        /*transpose=*/true,
        64,
        4,
        "affine",
        std::nullopt,
        /*sorted_indices=*/true,
        stream);
    REQUIRE(evaluation_error(out).empty());
    int64_t dispatched = omarchy::trace::counters().last_dispatched_kernel.load();
    auto got = readback_f32(stream, out);

    unsetenv("MLX_OMARCHY_GATHER_QMM_TILE");
    unsetenv("MLX_OMARCHY_GATHER_QMM_COOPMAT16");
    unsetenv("MLX_OMARCHY_GATHER_QMM_COOPMAT8");
    unsetenv("MLX_OMARCHY_GATHER_QMM_COOPMAT8_F16_BF16");
    unsetenv("MLX_OMARCHY_GATHER_QMM_COOPMAT8_EXPERT");
    omarchy::env_note_eval();

    const int64_t expected_kernel = static_cast<int64_t>(
        expert_mode
            ? omarchy::ComputeKernel::GatherQmmTileAffineCoopmat8ExpBF16AsF16
            : omarchy::ComputeKernel::GatherQmmTileAffineCoopmat8BF16AsF16);
    REQUIRE_EQ(dispatched, expected_kernel);

    double err = rel_l2(got, expected_cpu);
    std::cout << "[gather_qmm_cm8_bf16_as_f16] expert=" << expert_mode
              << " rows=" << rows << " E=" << experts << " N=" << n
              << " K=" << k << " rel_l2=" << err << "\n";
    CHECK_MESSAGE(err <= tolerance,
                  "bf16-as-f16 coopmat8 vs CPU ref rel_l2=" << err);
  };

  // Exercises run crossing 32 rows (50, 33), partial run (<32: 17),
  // empty expert (0), N=64, and wider non-128-multiple N=192 in both modes.
  for (bool expert_mode : {false, true}) {
    run_case({50, 0, 17, 33}, 64, 128, expert_mode, 0.01);
    run_case({45, 19, 36}, 192, 128, expert_mode, 0.01);
  }
}

TEST_CASE("gather_qmm_tile_fp_default_part gates to G17C only") {
  unsetenv("MLX_OMARCHY_GATHER_QMM_TILE");
  omarchy::env_note_eval();
  CHECK_FALSE(omarchy::gather_qmm_tile_fp_default_part("Apple M1 Max (G13C C0)"));
  CHECK_FALSE(omarchy::gather_qmm_tile_fp_default_part("Apple M1 (G13G B1)"));
  CHECK_FALSE(omarchy::gather_qmm_tile_fp_default_part("Apple M2 Max (G14C C0)"));
  CHECK_FALSE(omarchy::gather_qmm_tile_fp_default_part("Apple M5 (G18G A0)"));
  CHECK_FALSE(omarchy::gather_qmm_tile_fp_default_part("llvmpipe (LLVM 19.1.7, 128 bits)"));
  CHECK(omarchy::gather_qmm_tile_fp_default_part("Apple M5 Max (G17C B1)"));
  setenv("MLX_OMARCHY_GATHER_QMM_TILE", "1", 1);
  omarchy::env_note_eval();
  CHECK(omarchy::gather_qmm_tile_fp_default_part("Apple M1 Max (G13C C0)"));
  setenv("MLX_OMARCHY_GATHER_QMM_TILE", "0", 1);
  omarchy::env_note_eval();
  CHECK_FALSE(omarchy::gather_qmm_tile_fp_default_part("Apple M5 Max (G17C B1)"));
  unsetenv("MLX_OMARCHY_GATHER_QMM_TILE");
  omarchy::env_note_eval();
}

TEST_CASE("matmul_direct_c16_nax_default_part gates to G17C only") {
  unsetenv("MLX_OMARCHY_MATMUL_NAX_C16");
  omarchy::env_note_eval();
  CHECK_FALSE(omarchy::matmul_direct_c16_nax_default_part("Apple M1 Max (G13C C0)"));
  CHECK_FALSE(omarchy::matmul_direct_c16_nax_default_part("Apple M2 Max (G14C C0)"));
  CHECK_FALSE(omarchy::matmul_direct_c16_nax_default_part("Apple M4 Pro (G16S A0)"));
  CHECK_FALSE(omarchy::matmul_direct_c16_nax_default_part("NVIDIA GB10"));
  CHECK(omarchy::matmul_direct_c16_nax_default_part("Apple M5 Max (G17C B1)"));
  setenv("MLX_OMARCHY_MATMUL_NAX_C16", "1", 1);
  omarchy::env_note_eval();
  CHECK(omarchy::matmul_direct_c16_nax_default_part("Apple M1 Max (G13C C0)"));
  setenv("MLX_OMARCHY_MATMUL_NAX_C16", "0", 1);
  omarchy::env_note_eval();
  CHECK_FALSE(omarchy::matmul_direct_c16_nax_default_part("Apple M5 Max (G17C B1)"));
  unsetenv("MLX_OMARCHY_MATMUL_NAX_C16");
  omarchy::env_note_eval();
}

// The route G17C takes by default, forced on any device advertising the
// 16x16x16 operand shape. Inputs are multiples of 1/64 in [-2, 2], so every
// product and every partial sum is exact in the f32 accumulator: the stored
// value is the f64 reference rounded once to the 16-bit output, whatever
// order the matrix unit adds in. Ragged m exercises the shifted edge tile.
TEST_CASE("forced 16x16x16 dense matmul is exact on prefill shapes") {
  if (!compute_available() || !float16_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const auto& caps = omarchy::device(0).capabilities();
  const bool c16_subgroup = caps.subgroup_size == 32u ||
      caps.subgroup_size_32_admitted_max_wg >= 128u;
  std::cout << "[provenance] device=" << caps.device_name
            << " subgroup_size=" << caps.subgroup_size
            << " cooperative_matrix_bf16=" << (caps.cooperative_matrix_bf16 ? 1 : 0)
            << " bf16_c16_shape="
            << (omarchy::cooperative_matrix_advertises(
                    caps.cooperative_matrix_shapes,
                    omarchy::matmul_direct_coopmat_shape_c16(
                        omarchy::CoopmatType::BFloat16))
                    ? 1
                    : 0)
            << " f16_c16_shape="
            << (omarchy::cooperative_matrix_advertises(
                    caps.cooperative_matrix_shapes,
                    omarchy::matmul_direct_coopmat_shape_c16(
                        omarchy::CoopmatType::Float16))
                    ? 1
                    : 0)
            << "\n";
  struct ForceNaxC16 {
    ForceNaxC16() { setenv("MLX_OMARCHY_MATMUL_NAX_C16", "1", 1); }
    ~ForceNaxC16() { unsetenv("MLX_OMARCHY_MATMUL_NAX_C16"); }
  } force;
  for (const Dtype dtype : {bfloat16, float16}) {
    const bool bf16 = dtype == bfloat16;
    const bool advertised = c16_subgroup &&
        (!bf16 || caps.cooperative_matrix_bf16) &&
        omarchy::cooperative_matrix_advertises(
            caps.cooperative_matrix_shapes,
            omarchy::matmul_direct_coopmat_shape_c16(
                bf16 ? omarchy::CoopmatType::BFloat16
                     : omarchy::CoopmatType::Float16));
    if (!advertised) {
      continue;
    }
    for (const bool b_transposed : {true, false}) {
      constexpr int m = 200;
      constexpr int n = 96;
      constexpr int k = 256;
      std::vector<float> a_h(static_cast<size_t>(m) * k);
      std::vector<float> w_h(static_cast<size_t>(n) * k);
      for (size_t i = 0; i < a_h.size(); ++i) {
        a_h[i] = static_cast<float>(static_cast<int>((i * 37 + 11) % 257) - 128) / 64.0f;
      }
      for (size_t i = 0; i < w_h.size(); ++i) {
        w_h[i] = static_cast<float>(static_cast<int>((i * 53 + 5) % 251) - 125) / 64.0f;
      }
      // w_h is [n, k]: the linear-layer weight. b_transposed multiplies
      // a @ w.T straight from that layout; otherwise w.T is materialized
      // as a row-major [k, n] operand.
      array w = astype(array(w_h.data(), Shape{n, k}, float32), dtype, stream);
      array b = b_transposed ? transpose(w, stream)
                             : contiguous(transpose(w, stream), false, stream);
      array a = astype(array(a_h.data(), Shape{m, k}, float32), dtype, stream);
      eval(b);
      array out = matmul(a, b, stream);
      eval(out);
      omarchy::get_command_encoder(stream).synchronize();
      const std::string label =
          std::string(bf16 ? "bf16" : "f16") + (b_transposed ? " NT" : " NN");
      INFO(label);
      const int64_t want = static_cast<int64_t>(
          bf16 ? (b_transposed ? omarchy::ComputeKernel::MatmulDirectBF16C16Nt
                               : omarchy::ComputeKernel::MatmulDirectBF16C16Nn)
               : (b_transposed ? omarchy::ComputeKernel::MatmulDirectF16C16Nt
                               : omarchy::ComputeKernel::MatmulDirectF16C16Nn));
      CHECK_EQ(omarchy::trace::counters().last_dispatched_kernel.load(), want);
      std::vector<float> expected(static_cast<size_t>(m) * n);
      for (int r = 0; r < m; ++r) {
        for (int col = 0; col < n; ++col) {
          double acc = 0.0;
          for (int inner = 0; inner < k; ++inner) {
            acc += static_cast<double>(a_h[r * k + inner]) * w_h[col * k + inner];
          }
          expected[r * n + col] = static_cast<float>(acc);
        }
      }
      const std::vector<float> rounded = readback_f32(
          stream, astype(array(expected.data(), Shape{m, n}, float32), dtype, stream));
      auto differ = [&](const array& result, const std::vector<float>& ref) {
        const std::vector<float> got = readback_f32(stream, result);
        size_t count = 0;
        double worst = 0.0;
        for (size_t i = 0; i < got.size(); ++i) {
          if (got[i] != ref[i]) {
            ++count;
            worst = std::max(worst, std::abs(static_cast<double>(got[i]) - ref[i]));
          }
        }
        MESSAGE(label, ": ", count, " of ", got.size(), " outputs differ, max abs ", worst);
        return count;
      };
      CHECK_EQ(differ(out, rounded), 0u);
      if (!bf16) {
        continue;
      }
      // bf16 AddMM takes the same build: alpha * (a @ b) + beta * bias, the
      // bias broadcast over rows. Powers of two keep every value exact
      // before the one rounding.
      std::vector<float> bias_h(n);
      for (int col = 0; col < n; ++col) {
        bias_h[col] = static_cast<float>(col % 61 - 30) / 64.0f;
      }
      array bias = astype(array(bias_h.data(), Shape{n}, float32), dtype, stream);
      array fused = addmm(bias, a, b, 0.5f, 2.0f, stream);
      eval(fused);
      omarchy::get_command_encoder(stream).synchronize();
      CHECK_EQ(omarchy::trace::counters().last_dispatched_kernel.load(), want);
      std::vector<float> expected_c(expected.size());
      for (int r = 0; r < m; ++r) {
        for (int col = 0; col < n; ++col) {
          expected_c[r * n + col] = 0.5f * expected[r * n + col] + 2.0f * bias_h[col];
        }
      }
      CHECK_EQ(differ(fused, readback_f32(stream,
          astype(array(expected_c.data(), Shape{m, n}, float32), dtype, stream))), 0u);
    }
  }
}

TEST_CASE("gather_qmm_tile_fp handles sorted nvfp4, mxfp4, and mxfp8 prefill accurately") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const auto& caps = omarchy::device(0).capabilities();
  constexpr uint32_t kTileSharedBytes = (64u * 34u + 64u * 64u + 32u) * 4u;
  if (!caps.storage_buffer_16bit_access ||
      caps.max_compute_shared_memory_size < kTileSharedBytes ||
      omarchy::device(0).compute().binding_limit() < 7) {
    return;
  }

  auto run_fp_case = [&](std::vector<int> run_lengths,
                         int n,
                         int k,
                         const std::string& mode,
                         int group_size,
                         int bits,
                         bool with_gs,
                         Dtype dtype,
                         double tol) {
    int experts = static_cast<int>(run_lengths.size());
    int rows = 0;
    std::vector<uint32_t> rhs_h;
    for (int e = 0; e < experts; ++e) {
      rows += run_lengths[e];
      for (int i = 0; i < run_lengths[e]; ++i) {
        rhs_h.push_back(static_cast<uint32_t>(e));
      }
    }
    std::vector<float> x_h(static_cast<size_t>(rows) * k);
    for (size_t i = 0; i < x_h.size(); ++i) {
      x_h[i] = static_cast<float>((static_cast<int>((i * 29 + 7) % 19) - 9)) * 0.08f;
    }
    std::vector<float> w_h(static_cast<size_t>(experts) * n * k);
    for (size_t i = 0; i < w_h.size(); ++i) {
      w_h[i] = static_cast<float>((static_cast<int>((i * 37 + 13) % 23) - 11)) * 0.07f;
    }
    array x = astype(array(x_h.data(), Shape{rows, 1, k}, float32), dtype, stream);
    array w_f = astype(array(w_h.data(), Shape{experts, n, k}, float32), dtype, stream);
    std::optional<array> gs_q = std::nullopt;
    std::optional<array> gs_gmm = std::nullopt;
    if (with_gs) {
      float scalar_gs = 1.25f;
      gs_q = array(&scalar_gs, Shape{}, float32);
      std::vector<float> gs_h(static_cast<size_t>(experts));
      for (int e = 0; e < experts; ++e) {
        gs_h[e] = 0.75f + 0.125f * static_cast<float>(e % 5);
      }
      gs_gmm = array(gs_h.data(), Shape{experts}, float32);
    }
    auto parts = quantize(w_f, group_size, bits, mode, gs_q, stream);
    array rhs(rhs_h.data(), Shape{rows}, uint32);
    REQUIRE(evaluation_error(x).empty());
    REQUIRE(evaluation_error(parts[0]).empty());
    REQUIRE(evaluation_error(parts[1]).empty());
    REQUIRE(evaluation_error(rhs).empty());
    if (gs_gmm) {
      REQUIRE(evaluation_error(*gs_gmm).empty());
    }

    auto run_gather = [&](const char* tile_flag) {
      setenv("MLX_OMARCHY_GATHER_QMM_COOPMAT16", "0", 1);
      setenv("MLX_OMARCHY_GATHER_QMM_FP_COOPMAT8", "0", 1);
      if (tile_flag) {
        setenv("MLX_OMARCHY_GATHER_QMM_TILE", tile_flag, 1);
      } else {
        unsetenv("MLX_OMARCHY_GATHER_QMM_TILE");
      }
      array out = gather_qmm(
          x,
          parts[0],
          parts[1],
          std::nullopt,
          std::nullopt,
          rhs,
          /*transpose=*/true,
          group_size,
          bits,
          mode,
          gs_gmm,
          /*sorted_indices=*/true,
          stream);
      REQUIRE(evaluation_error(out).empty());
      int64_t kernel = omarchy::trace::counters().last_dispatched_kernel.load();
      unsetenv("MLX_OMARCHY_GATHER_QMM_COOPMAT16");
      unsetenv("MLX_OMARCHY_GATHER_QMM_FP_COOPMAT8");
      return std::make_pair(readback_f32(stream, out), kernel);
    };
    auto tiled = run_gather("1");
    auto per_row = run_gather("0");
    auto default_run = run_gather(nullptr);
    unsetenv("MLX_OMARCHY_GATHER_QMM_TILE");

    const int64_t tile_kernel = static_cast<int64_t>(
        dtype == float16 ? omarchy::ComputeKernel::GatherQmmTileFpF16
                         : omarchy::ComputeKernel::GatherQmmTileFpBF16);
    if (rows >= 64 && rows >= 4 * experts) {
      REQUIRE_EQ(tiled.second, tile_kernel);
      CHECK(per_row.second != tile_kernel);
    } else {
      CHECK(tiled.second != tile_kernel);
    }
    const bool expect_default_tile =
        omarchy::gather_qmm_tile_fp_default_part(caps.device_name) &&
        rows >= 64 && rows >= 24 * experts;
    CHECK_EQ(default_run.second == tile_kernel, expect_default_tile);

    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < tiled.first.size(); ++i) {
      double d = static_cast<double>(tiled.first[i]) - static_cast<double>(per_row.first[i]);
      double r = static_cast<double>(per_row.first[i]);
      num += d * d;
      den += r * r;
    }
    double err = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
    CHECK_MESSAGE(
        err <= tol,
        "gather_qmm_tile_fp " << mode << " rows=" << rows << " rel_l2=" << err);
  };

  run_fp_case({50, 0, 31, 33, 64, 22}, 128, 128, "nvfp4", 16, 4, true, bfloat16, 0.01);
  run_fp_case({4, 4, 4, 4, 4, 4, 4, 4, 32, 28}, 128, 128, "nvfp4", 16, 4, true, bfloat16, 0.01);
  run_fp_case({24, 24, 24, 24}, 128, 128, "mxfp4", 32, 4, false, bfloat16, 0.01);
  run_fp_case({24, 24, 24, 24}, 128, 128, "mxfp8", 32, 8, false, bfloat16, 0.01);
  // Decode-scale (< 4 * experts) must stay off the tile route.
  run_fp_case({1, 1, 1, 1, 1, 1, 1, 1}, 128, 128, "nvfp4", 16, 4, true, bfloat16, 0.01);
  if (float16_available()) {
    run_fp_case({40, 40, 40}, 128, 128, "nvfp4", 16, 4, true, float16, 0.005);
    run_fp_case({24, 24, 24, 24}, 128, 128, "mxfp8", 32, 8, false, float16, 0.005);
  }
}

TEST_CASE("gather_qmm_tile_coopmat16_default_part gates to G17C and RADV GFX1201") {
  unsetenv("MLX_OMARCHY_GATHER_QMM_COOPMAT16");
  omarchy::env_note_eval();
  CHECK_FALSE(omarchy::gather_qmm_tile_coopmat16_default_part("Apple M1 Max (G13C C0)"));
  CHECK_FALSE(omarchy::gather_qmm_tile_coopmat16_default_part("Apple M1 (G13G B1)"));
  CHECK_FALSE(omarchy::gather_qmm_tile_coopmat16_default_part("Apple M2 Max (G14C C0)"));
  CHECK_FALSE(omarchy::gather_qmm_tile_coopmat16_default_part("Apple M5 (G18G A0)"));
  CHECK_FALSE(omarchy::gather_qmm_tile_coopmat16_default_part("AMD Radeon RX 7600 (RADV NAVI33)"));
  CHECK_FALSE(omarchy::gather_qmm_tile_coopmat16_default_part("llvmpipe (LLVM 19.1.7, 128 bits)"));
  CHECK(omarchy::gather_qmm_tile_coopmat16_default_part("Apple M5 Max (G17C B1)"));
  CHECK(omarchy::gather_qmm_tile_coopmat16_default_part("AMD Radeon RX 9070 (RADV GFX1201)"));
  setenv("MLX_OMARCHY_GATHER_QMM_COOPMAT16", "1", 1);
  omarchy::env_note_eval();
  CHECK(omarchy::gather_qmm_tile_coopmat16_default_part("Apple M1 Max (G13C C0)"));
  setenv("MLX_OMARCHY_GATHER_QMM_COOPMAT16", "0", 1);
  omarchy::env_note_eval();
  CHECK_FALSE(omarchy::gather_qmm_tile_coopmat16_default_part("Apple M5 Max (G17C B1)"));
  CHECK_FALSE(omarchy::gather_qmm_tile_coopmat16_default_part("AMD Radeon RX 9070 (RADV GFX1201)"));
  unsetenv("MLX_OMARCHY_GATHER_QMM_COOPMAT16");
  omarchy::env_note_eval();
}

TEST_CASE("gather_qmm_tile_coopmat8_default_part gates to G16S and G14C with per-part row floors") {
  unsetenv("MLX_OMARCHY_GATHER_QMM_COOPMAT8");
  omarchy::env_note_eval();
  CHECK(omarchy::gather_qmm_tile_coopmat8_default_part("Apple M4 Pro (G16S B0)"));
  CHECK(omarchy::gather_qmm_tile_coopmat8_default_part("Apple M2 Max (G14C B1)"));
  CHECK_FALSE(omarchy::gather_qmm_tile_coopmat8_default_part("Apple M1 Max (G13C C0)"));
  CHECK_FALSE(omarchy::gather_qmm_tile_coopmat8_default_part("Apple M1 (G13G B1)"));
  CHECK_FALSE(omarchy::gather_qmm_tile_coopmat8_default_part("Apple M2 Pro (G14S B1)"));
  CHECK_FALSE(omarchy::gather_qmm_tile_coopmat8_default_part("Apple M5 Max (G17C B1)"));
  CHECK_FALSE(omarchy::gather_qmm_tile_coopmat8_default_part("AMD Radeon RX 9070 (RADV GFX1201)"));
  CHECK(omarchy::gather_qmm_tile_coopmat8_min_rows_per_expert("Apple M2 Max (G14C B1)") == 24u);
  CHECK(omarchy::gather_qmm_tile_coopmat8_min_rows_per_expert("Apple M4 Pro (G16S B0)") == 6u);
  // The f16 build is default only where measured.
  CHECK(omarchy::gather_qmm_tile_coopmat8_f16_default_part("Apple M2 Max (G14C B1)"));
  CHECK_FALSE(omarchy::gather_qmm_tile_coopmat8_f16_default_part("Apple M4 Pro (G16S B0)"));
  CHECK_FALSE(omarchy::gather_qmm_tile_coopmat8_f16_default_part("Apple M1 Max (G13C C0)"));
  setenv("MLX_OMARCHY_GATHER_QMM_COOPMAT8", "0", 1);
  omarchy::env_note_eval();
  CHECK_FALSE(omarchy::gather_qmm_tile_coopmat8_default_part("Apple M2 Max (G14C B1)"));
  CHECK_FALSE(omarchy::gather_qmm_tile_coopmat8_default_part("Apple M4 Pro (G16S B0)"));
  CHECK_FALSE(omarchy::gather_qmm_tile_coopmat8_f16_default_part("Apple M2 Max (G14C B1)"));
  setenv("MLX_OMARCHY_GATHER_QMM_COOPMAT8", "1", 1);
  omarchy::env_note_eval();
  CHECK(omarchy::gather_qmm_tile_coopmat8_default_part("Apple M1 Max (G13C C0)"));
  CHECK(omarchy::gather_qmm_tile_coopmat8_f16_default_part("Apple M4 Pro (G16S B0)"));
  unsetenv("MLX_OMARCHY_GATHER_QMM_COOPMAT8");
  omarchy::env_note_eval();
}

TEST_CASE("gather_qmm_q4_rows_enabled defaults on G14C only; env 0 kills, any other value forces") {
  unsetenv("MLX_OMARCHY_GATHER_Q4_ROWS");
  CHECK(omarchy::gather_qmm_q4_rows_enabled("Apple M2 Max (G14C B1)"));
  CHECK_FALSE(omarchy::gather_qmm_q4_rows_enabled("Apple M1 Max (G13C C0)"));
  CHECK_FALSE(omarchy::gather_qmm_q4_rows_enabled("Apple M4 Pro (G16S B0)"));
  CHECK_FALSE(omarchy::gather_qmm_q4_rows_enabled("AMD Radeon RX 9070 (RADV GFX1201)"));
  setenv("MLX_OMARCHY_GATHER_Q4_ROWS", "", 1);
  CHECK(omarchy::gather_qmm_q4_rows_enabled("Apple M2 Max (G14C B1)"));
  CHECK_FALSE(omarchy::gather_qmm_q4_rows_enabled("Apple M1 Max (G13C C0)"));
  setenv("MLX_OMARCHY_GATHER_Q4_ROWS", "0", 1);
  CHECK_FALSE(omarchy::gather_qmm_q4_rows_enabled("Apple M2 Max (G14C B1)"));
  setenv("MLX_OMARCHY_GATHER_Q4_ROWS", "1", 1);
  CHECK(omarchy::gather_qmm_q4_rows_enabled("Apple M1 Max (G13C C0)"));
  CHECK(omarchy::gather_qmm_q4_rows_enabled("AMD Radeon RX 9070 (RADV GFX1201)"));
  unsetenv("MLX_OMARCHY_GATHER_Q4_ROWS");
}

TEST_CASE("gather_qmm_tile_coopmat8_expert_part: G14C default, env switch") {
  unsetenv("MLX_OMARCHY_GATHER_QMM_COOPMAT8_EXPERT");
  CHECK(omarchy::gather_qmm_tile_coopmat8_expert_part("Apple M2 Max (G14C B1)"));
  // Default only where measured.
  CHECK_FALSE(omarchy::gather_qmm_tile_coopmat8_expert_part("Apple M4 Pro (G16S B0)"));
  CHECK_FALSE(omarchy::gather_qmm_tile_coopmat8_expert_part("Apple M1 Max (G13C C0)"));
  CHECK_FALSE(omarchy::gather_qmm_tile_coopmat8_expert_part("AMD Radeon RX 9070 (RADV GFX1201)"));
  setenv("MLX_OMARCHY_GATHER_QMM_COOPMAT8_EXPERT", "0", 1);
  CHECK_FALSE(omarchy::gather_qmm_tile_coopmat8_expert_part("Apple M2 Max (G14C B1)"));
  setenv("MLX_OMARCHY_GATHER_QMM_COOPMAT8_EXPERT", "1", 1);
  CHECK(omarchy::gather_qmm_tile_coopmat8_expert_part("Apple M4 Pro (G16S B0)"));
  unsetenv("MLX_OMARCHY_GATHER_QMM_COOPMAT8_EXPERT");
}

TEST_CASE("gather_qmm_tile_fp_coopmat16 handles sorted nvfp4, mxfp4, and mxfp8 prefill accurately") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const auto& caps = omarchy::device(0).capabilities();
  constexpr uint32_t kCoopSharedBytes =
      (64u * 32u + 32u * 64u) * 2u + 4u * 16u * 16u * 4u + 64u * 4u;
  if (!caps.storage_buffer_16bit_access ||
      !caps.cooperative_matrix_bf16 ||
      !omarchy::cooperative_matrix_advertises(
          caps.cooperative_matrix_shapes,
          omarchy::qmm_prefill_coopmat16_bf16_shape()) ||
      !(caps.subgroup_size == 32u ||
        caps.subgroup_size_32_admitted_max_wg >= 128u) ||
      caps.max_compute_shared_memory_size < kCoopSharedBytes ||
      omarchy::device(0).compute().binding_limit() < 7) {
    return;
  }

  auto run_coop_case = [&](std::vector<int> run_lengths,
                           int n,
                           int k,
                           const std::string& mode,
                           int group_size,
                           int bits,
                           bool with_gs,
                           double tol) {
    int experts = static_cast<int>(run_lengths.size());
    int rows = 0;
    std::vector<uint32_t> rhs_h;
    for (int e = 0; e < experts; ++e) {
      rows += run_lengths[e];
      for (int i = 0; i < run_lengths[e]; ++i) {
        rhs_h.push_back(static_cast<uint32_t>(e));
      }
    }
    std::vector<float> x_h(static_cast<size_t>(rows) * k);
    for (size_t i = 0; i < x_h.size(); ++i) {
      x_h[i] = static_cast<float>((static_cast<int>((i * 29 + 7) % 19) - 9)) * 0.08f;
    }
    std::vector<float> w_h(static_cast<size_t>(experts) * n * k);
    for (size_t i = 0; i < w_h.size(); ++i) {
      w_h[i] = static_cast<float>((static_cast<int>((i * 37 + 13) % 23) - 11)) * 0.07f;
    }
    array x = astype(array(x_h.data(), Shape{rows, 1, k}, float32), bfloat16, stream);
    array w_f = astype(array(w_h.data(), Shape{experts, n, k}, float32), bfloat16, stream);
    std::optional<array> gs_q = std::nullopt;
    std::optional<array> gs_gmm = std::nullopt;
    if (with_gs) {
      float scalar_gs = 1.25f;
      gs_q = array(&scalar_gs, Shape{}, float32);
      std::vector<float> gs_h(static_cast<size_t>(experts));
      for (int e = 0; e < experts; ++e) {
        gs_h[e] = 0.75f + 0.125f * static_cast<float>(e % 5);
      }
      gs_gmm = array(gs_h.data(), Shape{experts}, float32);
    }
    auto parts = quantize(w_f, group_size, bits, mode, gs_q, stream);
    array rhs(rhs_h.data(), Shape{rows}, uint32);
    REQUIRE(evaluation_error(x).empty());
    REQUIRE(evaluation_error(parts[0]).empty());
    REQUIRE(evaluation_error(parts[1]).empty());
    REQUIRE(evaluation_error(rhs).empty());
    if (gs_gmm) {
      REQUIRE(evaluation_error(*gs_gmm).empty());
    }

    auto run_gather = [&](const char* coop_flag, const char* tile_flag) {
      if (coop_flag) {
        setenv("MLX_OMARCHY_GATHER_QMM_COOPMAT16", coop_flag, 1);
      } else {
        unsetenv("MLX_OMARCHY_GATHER_QMM_COOPMAT16");
      }
      if (tile_flag) {
        setenv("MLX_OMARCHY_GATHER_QMM_TILE", tile_flag, 1);
      } else {
        unsetenv("MLX_OMARCHY_GATHER_QMM_TILE");
      }
      array out = gather_qmm(
          x,
          parts[0],
          parts[1],
          std::nullopt,
          std::nullopt,
          rhs,
          /*transpose=*/true,
          group_size,
          bits,
          mode,
          gs_gmm,
          /*sorted_indices=*/true,
          stream);
      REQUIRE(evaluation_error(out).empty());
      int64_t kernel = omarchy::trace::counters().last_dispatched_kernel.load();
      return std::make_pair(readback_f32(stream, out), kernel);
    };

    auto coop = run_gather("1", nullptr);
    auto ref = run_gather("0", "0");
    auto def = run_gather(nullptr, nullptr);
    unsetenv("MLX_OMARCHY_GATHER_QMM_COOPMAT16");
    unsetenv("MLX_OMARCHY_GATHER_QMM_TILE");

    const int64_t coop_kernel =
        static_cast<int64_t>(omarchy::ComputeKernel::GatherQmmTileFpCoopmat16BF16);
    if (rows >= 16) {
      REQUIRE_EQ(coop.second, coop_kernel);
      CHECK(ref.second != coop_kernel);
    } else {
      CHECK(coop.second != coop_kernel);
    }
    const bool expect_default_coop =
        omarchy::gather_qmm_tile_coopmat16_default_part(caps.device_name) &&
        rows >= 64 && rows >= 8 * experts;
    CHECK_EQ(def.second == coop_kernel, expect_default_coop);

    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < coop.first.size(); ++i) {
      double d = static_cast<double>(coop.first[i]) - static_cast<double>(ref.first[i]);
      double r = static_cast<double>(ref.first[i]);
      num += d * d;
      den += r * r;
    }
    double err = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
    CHECK_MESSAGE(
        err <= tol,
        "gather_qmm_tile_fp_coopmat16 " << mode << " rows=" << rows << " rel_l2=" << err);
  };

  // Long + partial runs exercising two_m=true (>16), two_m=false (<=16), and empty experts.
  run_coop_case({50, 0, 31, 33, 64, 22}, 128, 128, "nvfp4", 16, 4, true, 0.015);
  // Short-prefill runs (<=16 rows/expert) sharing a single 32-row tile.
  run_coop_case({4, 4, 4, 4, 4, 4, 4, 4, 15, 17}, 128, 96, "nvfp4", 16, 4, true, 0.015);
  run_coop_case({24, 12, 20, 8}, 128, 128, "mxfp4", 32, 4, false, 0.015);
  run_coop_case({24, 12, 20, 8}, 128, 128, "mxfp8", 32, 8, false, 0.015);
  // Decode-scale (< 16 rows even when forced, and < 64 default) stays off coopmat16.
  run_coop_case({1, 1, 1, 1, 1, 1, 1, 1}, 128, 128, "nvfp4", 16, 4, true, 0.015);
}

namespace {

float round_to_bf16(float value) {
  uint32_t u = 0;
  std::memcpy(&u, &value, sizeof(u));
  u = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
  std::memcpy(&value, &u, sizeof(u));
  return value;
}

// A sorted (or not) 5-bit affine MoE case plus its host-decoded weights:
// w_f32[e][col][kk] = scale * q + bias in f32, the value both the scalar
// kernel and the coopmat16 tile compute before their own rounding.
struct Affine5Case {
  array x;
  std::vector<array> parts;
  array rhs;
  std::vector<float> x_h;
  std::vector<float> w_f32;
  std::vector<uint32_t> rhs_h;
  int rows;
  int experts;
  int n;
  int k;
};

Affine5Case make_affine5_case(
    const Stream& stream,
    const std::vector<int>& run_lengths,
    int n,
    int k,
    int group_size,
    bool interleave) {
  int experts = static_cast<int>(run_lengths.size());
  std::vector<uint32_t> rhs_h;
  for (int e = 0; e < experts; ++e) {
    for (int i = 0; i < run_lengths[e]; ++i) {
      rhs_h.push_back(static_cast<uint32_t>(e));
    }
  }
  if (interleave) {
    std::reverse(rhs_h.begin(), rhs_h.end());
  }
  int rows = static_cast<int>(rhs_h.size());
  std::vector<float> x_f(static_cast<size_t>(rows) * k);
  for (size_t i = 0; i < x_f.size(); ++i) {
    x_f[i] = static_cast<float>((static_cast<int>((i * 29 + 7) % 19) - 9)) * 0.08f;
  }
  // One extra leading expert is quantized and sliced off, so the weight,
  // scale and bias views the routes see start at a nonzero offset. The
  // per-group amplitude gives every group its own scale and bias.
  const int stored = experts + 1;
  std::vector<float> w_h(static_cast<size_t>(stored) * n * k);
  for (size_t i = 0; i < w_h.size(); ++i) {
    w_h[i] = static_cast<float>((static_cast<int>((i * 37 + 13) % 23) - 11)) * 0.07f *
        static_cast<float>(1 + (i / group_size) % 5);
  }
  array x = astype(array(x_f.data(), Shape{rows, 1, k}, float32), bfloat16, stream);
  array w_bf = astype(array(w_h.data(), Shape{stored, n, k}, float32), bfloat16, stream);
  auto full = quantize(w_bf, group_size, 5, "affine", std::nullopt, stream);
  REQUIRE_EQ(full.size(), 3u);
  REQUIRE_EQ(full[1].dtype(), bfloat16);
  array rhs(rhs_h.data(), Shape{rows}, uint32);
  eval({x, full[0], full[1], full[2], rhs});
  omarchy::get_command_encoder(stream).synchronize();

  std::vector<float> scales_h = readback_f32(stream, full[1]);
  std::vector<float> biases_h = readback_f32(stream, full[2]);
  const uint32_t* words = full[0].data<uint32_t>();
  const size_t words_per_row = static_cast<size_t>(k) * 5 / 32;
  const size_t groups_per_row = static_cast<size_t>(k / group_size);
  const size_t skipped_rows = static_cast<size_t>(n);
  std::vector<float> w_f32(static_cast<size_t>(experts) * n * k);
  for (size_t row = 0; row < static_cast<size_t>(experts) * n; ++row) {
    const uint32_t* w_row = words + (row + skipped_rows) * words_per_row;
    for (int kk = 0; kk < k; ++kk) {
      uint32_t bit = static_cast<uint32_t>(kk) * 5u;
      uint32_t shift = bit & 31u;
      uint32_t q = w_row[bit >> 5u] >> shift;
      if (shift > 27u) {
        q |= w_row[(bit >> 5u) + 1u] << (32u - shift);
      }
      size_t g = (row + skipped_rows) * groups_per_row + static_cast<size_t>(kk / group_size);
      w_f32[row * k + kk] = scales_h[g] * static_cast<float>(q & 31u) + biases_h[g];
    }
  }
  std::vector<array> parts;
  for (const array& part : full) {
    parts.push_back(slice(part, Shape{1, 0, 0}, part.shape(), stream));
  }
  eval(parts);
  return Affine5Case{
      x, parts, rhs, readback_f32(stream, x), std::move(w_f32), std::move(rhs_h),
      rows, experts, n, k};
}

std::pair<std::vector<float>, int64_t> run_affine5_gather(
    const Stream& stream,
    const Affine5Case& c,
    int group_size,
    bool sorted,
    const char* coop_flag) {
  if (coop_flag) {
    setenv("MLX_OMARCHY_GATHER_QMM_COOPMAT16", coop_flag, 1);
  } else {
    unsetenv("MLX_OMARCHY_GATHER_QMM_COOPMAT16");
  }
  array out = gather_qmm(
      c.x,
      c.parts[0],
      c.parts[1],
      c.parts[2],
      std::nullopt,
      c.rhs,
      /*transpose=*/true,
      group_size,
      5,
      "affine",
      std::nullopt,
      sorted,
      stream);
  REQUIRE(evaluation_error(out).empty());
  int64_t kernel = omarchy::trace::counters().last_dispatched_kernel.load();
  unsetenv("MLX_OMARCHY_GATHER_QMM_COOPMAT16");
  return {readback_f32(stream, out), kernel};
}

} // namespace

TEST_CASE("gather_qmm affine 5-bit matches a host reference on the scalar route") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  EnvGuard word_stream("MLX_OMARCHY_GATHER_QMM_WORD_STREAM");
  setenv("MLX_OMARCHY_GATHER_QMM_WORD_STREAM", "0", 1);
  auto check = [&](std::vector<int> runs, int group_size, bool sorted) {
    Affine5Case c = make_affine5_case(stream, runs, 128, 256, group_size, !sorted);
    auto got = run_affine5_gather(stream, c, group_size, sorted, "0");
    CHECK(got.second !=
          static_cast<int64_t>(omarchy::ComputeKernel::GatherQmmTileAffineCoopmat16BF16));
    std::vector<float> expected(static_cast<size_t>(c.rows) * c.n);
    for (int r = 0; r < c.rows; ++r) {
      const float* w_e = c.w_f32.data() + static_cast<size_t>(c.rhs_h[r]) * c.n * c.k;
      for (int col = 0; col < c.n; ++col) {
        double acc = 0.0;
        for (int kk = 0; kk < c.k; ++kk) {
          acc += static_cast<double>(c.x_h[static_cast<size_t>(r) * c.k + kk]) *
              w_e[static_cast<size_t>(col) * c.k + kk];
        }
        expected[static_cast<size_t>(r) * c.n + col] = static_cast<float>(acc);
      }
    }
    expect_close_tol(got.first, expected, 0.03, 0.01);
  };
  check({50, 0, 31, 33}, 64, true);
  check({24, 12, 20, 8}, 32, true);
  check({24, 12, 20, 8}, 128, true);
  // Decode shape: one row per expert, unsorted.
  check({1, 1, 1, 1, 1, 1, 1, 1}, 64, false);
}

TEST_CASE("gather_qmm_tile_affine_coopmat16 5-bit equals the bf16 gather_mm tile bit for bit") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const auto& caps = omarchy::device(0).capabilities();
  constexpr uint32_t kCoopSharedBytes =
      (64u * 32u + 32u * 64u) * 2u + 4u * 16u * 16u * 4u + 64u * 4u;
  if (!caps.storage_buffer_16bit_access ||
      !caps.cooperative_matrix_bf16 ||
      !omarchy::cooperative_matrix_advertises(
          caps.cooperative_matrix_shapes,
          omarchy::qmm_prefill_coopmat16_bf16_shape()) ||
      !(caps.subgroup_size == 32u ||
        caps.subgroup_size_32_admitted_max_wg >= 128u) ||
      caps.max_compute_shared_memory_size < kCoopSharedBytes ||
      omarchy::device(0).compute().binding_limit() < 7) {
    return;
  }
  const int64_t coop_kernel =
      static_cast<int64_t>(omarchy::ComputeKernel::GatherQmmTileAffineCoopmat16BF16);
  auto check = [&](std::vector<int> runs, int group_size) {
    Affine5Case c = make_affine5_case(stream, runs, 128, 256, group_size, false);
    auto coop = run_affine5_gather(stream, c, group_size, true, "1");
    auto stock = run_affine5_gather(stream, c, group_size, true, "0");
    auto def = run_affine5_gather(stream, c, group_size, true, nullptr);
    REQUIRE_EQ(coop.second, coop_kernel);
    CHECK(stock.second != coop_kernel);
    // Opt-in until measured on the M5 Max: the default route stays scalar.
    CHECK(def.second != coop_kernel);

    // The tile rounds each dequantized weight to bf16 before the MMA, so the
    // same bf16 weights through the bf16 gather_mm tile (same 16x16x16 MMA
    // order over K) must give the identical output bits.
    std::vector<float> w_bf16(c.w_f32.size());
    std::transform(c.w_f32.begin(), c.w_f32.end(), w_bf16.begin(), round_to_bf16);
    array w_deq = astype(
        array(w_bf16.data(), Shape{c.experts, c.n, c.k}, float32), bfloat16, stream);
    setenv("MLX_OMARCHY_GATHER_MM_COOPMAT16", "1", 1);
    array mm = gather_mm(c.x, swapaxes(w_deq, -1, -2, stream), std::nullopt, c.rhs, true, stream);
    REQUIRE(evaluation_error(mm).empty());
    int64_t mm_kernel = omarchy::trace::counters().last_dispatched_kernel.load();
    unsetenv("MLX_OMARCHY_GATHER_MM_COOPMAT16");
    REQUIRE_EQ(mm_kernel, static_cast<int64_t>(omarchy::ComputeKernel::GatherMmTileCoopmat16BF16));
    CHECK(bits_identical(coop.first, readback_f32(stream, mm)));

    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < coop.first.size(); ++i) {
      double d = static_cast<double>(coop.first[i]) - static_cast<double>(stock.first[i]);
      num += d * d;
      den += static_cast<double>(stock.first[i]) * stock.first[i];
    }
    double err = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
    CHECK_MESSAGE(err <= 0.015, "affine5 coopmat16 g" << group_size << " rel_l2=" << err);
  };
  // Long and partial runs, an empty expert, and every group size.
  check({50, 0, 31, 33, 64, 22}, 64);
  check({24, 12, 20, 8}, 32);
  check({24, 12, 20, 8}, 128);
  // Short runs (<= 16 rows per expert) sharing one 64-row tile.
  check({4, 4, 4, 4, 4, 4, 4, 4, 15, 17}, 64);
}

TEST_CASE("qmm_prefill_fp_nax_bf16_default_part is capability-gated with env override") {
  unsetenv("MLX_OMARCHY_QMM_FP_NAX_BF16");
  omarchy::env_note_eval();
  // Unset: default ON for every device name — admission is decided by the
  // dispatch caps (32-lane subgroup + advertised 16x16x16 coopmat + shared
  // memory), not by a per-part name list.
  CHECK(omarchy::qmm_prefill_fp_nax_bf16_default_part("Apple M1 Max (G13C C0)"));
  CHECK(omarchy::qmm_prefill_fp_nax_bf16_default_part("Apple M1 (G13G B1)"));
  CHECK(omarchy::qmm_prefill_fp_nax_bf16_default_part("Apple M2 Max (G14C C0)"));
  CHECK(omarchy::qmm_prefill_fp_nax_bf16_default_part("Apple M5 (G18G A0)"));
  CHECK(omarchy::qmm_prefill_fp_nax_bf16_default_part("AMD Radeon RX 7600 (RADV NAVI33)"));
  CHECK(omarchy::qmm_prefill_fp_nax_bf16_default_part("llvmpipe (LLVM 19.1.7, 128 bits)"));
  CHECK(omarchy::qmm_prefill_fp_nax_bf16_default_part("Apple M5 Max (G17C B1)"));
  CHECK(omarchy::qmm_prefill_fp_nax_bf16_default_part("AMD Radeon RX 9070 (RADV GFX1201)"));
  setenv("MLX_OMARCHY_QMM_FP_NAX_BF16", "0", 1);
  omarchy::env_note_eval();
  CHECK_FALSE(omarchy::qmm_prefill_fp_nax_bf16_default_part("Apple M5 Max (G17C B1)"));
  CHECK_FALSE(omarchy::qmm_prefill_fp_nax_bf16_default_part("AMD Radeon RX 9070 (RADV GFX1201)"));
  CHECK_FALSE(omarchy::qmm_prefill_fp_nax_bf16_default_part("Apple M1 Max (G13C C0)"));
  setenv("MLX_OMARCHY_QMM_FP_NAX_BF16", "1", 1);
  omarchy::env_note_eval();
  CHECK(omarchy::qmm_prefill_fp_nax_bf16_default_part("Apple M1 Max (G13C C0)"));
  unsetenv("MLX_OMARCHY_QMM_FP_NAX_BF16");
  omarchy::env_note_eval();
}

TEST_CASE("qmm_prefill_fp_coopmat16_nax_bf16 handles nvfp4, mxfp4, and mxfp8 prefill accurately") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const auto& caps = omarchy::device(0).capabilities();
  constexpr uint32_t kFpNaxSharedBytes =
      (64u * 32u + 32u * 64u) * 2u + 4u * 16u * 16u * 4u;
  if (!caps.storage_buffer_16bit_access ||
      !caps.cooperative_matrix_bf16 ||
      !omarchy::cooperative_matrix_advertises(
          caps.cooperative_matrix_shapes,
          omarchy::qmm_prefill_coopmat16_bf16_shape()) ||
      !(caps.subgroup_size == 32u ||
        caps.subgroup_size_32_admitted_max_wg >= 128u) ||
      caps.max_compute_shared_memory_size < kFpNaxSharedBytes ||
      omarchy::device(0).compute().binding_limit() < 4) {
    return;
  }

  auto run_fp_nax = [&](int batch,
                        int m,
                        int n,
                        int k,
                        const std::string& mode,
                        int group_size,
                        int bits,
                        double tol) {
    std::vector<float> x_h(static_cast<size_t>(batch) * m * k);
    for (size_t i = 0; i < x_h.size(); ++i) {
      x_h[i] = static_cast<float>((static_cast<int>((i * 29 + 7) % 19) - 9)) * 0.08f;
    }
    std::vector<float> w_h(static_cast<size_t>(batch) * n * k);
    for (size_t i = 0; i < w_h.size(); ++i) {
      w_h[i] = static_cast<float>((static_cast<int>((i * 37 + 13) % 23) - 11)) * 0.07f;
    }
    Shape x_shape = batch > 1 ? Shape{batch, m, k} : Shape{m, k};
    Shape w_shape = batch > 1 ? Shape{batch, n, k} : Shape{n, k};
    array x = astype(array(x_h.data(), x_shape, float32), bfloat16, stream);
    array w_f = astype(array(w_h.data(), w_shape, float32), bfloat16, stream);
    std::optional<array> gs_q = std::nullopt;
    if (mode == "nvfp4") {
      float scalar_gs = 1.0f;
      gs_q = array(&scalar_gs, Shape{}, float32);
    }
    auto parts = quantize(w_f, group_size, bits, mode, gs_q, stream);
    REQUIRE(evaluation_error(x).empty());
    REQUIRE(evaluation_error(parts[0]).empty());
    REQUIRE(evaluation_error(parts[1]).empty());

    auto run_qmm = [&](const char* nax_flag) {
      if (nax_flag) {
        setenv("MLX_OMARCHY_QMM_FP_NAX_BF16", nax_flag, 1);
      } else {
        unsetenv("MLX_OMARCHY_QMM_FP_NAX_BF16");
      }
      array out = quantized_matmul(
          x,
          parts[0],
          parts[1],
          std::nullopt,
          /*transpose=*/true,
          group_size,
          bits,
          mode, std::nullopt,
          stream);
      REQUIRE(evaluation_error(out).empty());
      int64_t kernel = omarchy::trace::counters().last_dispatched_kernel.load();
      return std::make_pair(readback_f32(stream, out), kernel);
    };

    auto nax = run_qmm("1");
    auto ref = run_qmm("0");
    auto def = run_qmm(nullptr);
    unsetenv("MLX_OMARCHY_QMM_FP_NAX_BF16");

    const int64_t nax_kernel =
        static_cast<int64_t>(omarchy::ComputeKernel::QmmPrefillFpCoopmat16NaxBF16);
    if (m >= 8) {
      REQUIRE_EQ(nax.second, nax_kernel);
      CHECK(ref.second != nax_kernel);
    } else {
      CHECK(nax.second != nax_kernel);
    }
    const bool expect_default =
        omarchy::qmm_prefill_fp_nax_bf16_default_part(caps.device_name) && m >= 16;
    CHECK_EQ(def.second == nax_kernel, expect_default);

    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < nax.first.size(); ++i) {
      double d = static_cast<double>(nax.first[i]) - static_cast<double>(ref.first[i]);
      double r = static_cast<double>(ref.first[i]);
      num += d * d;
      den += r * r;
    }
    double err = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
    CHECK_MESSAGE(
        err <= tol,
        "qmm_prefill_fp_coopmat16_nax_bf16 " << mode << " m=" << m << " n=" << n
            << " k=" << k << " rel_l2=" << err);
  };

  run_fp_nax(1, 17, 96, 128, "nvfp4", 16, 4, 0.015);
  run_fp_nax(1, 130, 192, 256, "nvfp4", 16, 4, 0.015);
  run_fp_nax(1, 33, 128, 96, "mxfp4", 32, 4, 0.015);
  run_fp_nax(1, 65, 130, 128, "mxfp8", 32, 8, 0.015);
  run_fp_nax(2, 20, 128, 128, "nvfp4", 16, 4, 0.015);
  // Decode (M=1) and small M=4 stay off QmmPrefillFpCoopmat16NaxBF16.
  run_fp_nax(1, 1, 128, 128, "nvfp4", 16, 4, 0.015);
  run_fp_nax(1, 4, 128, 128, "mxfp4", 32, 4, 0.015);
}

// 6-bit affine weights (the Muse lm_head format) at up to 32 activation rows
// take the streaming decode kernel on a 32-lane subgroup device. Odd n, k
// beyond one 32-chunk pass and every group size cover the column clamp, the
// lane loop tail and the scale index; rows 9 and 17 cover a partial row
// block. Output matches a double-precision host contraction of the values the
// device holds within the output dtype's rounding.
TEST_CASE("6-bit affine decode matches a host reference at 1 to 17 rows") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const auto& caps = omarchy::device(0).capabilities();
  const bool subgroup_ready = caps.subgroup_size == 32u &&
      (caps.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0;
  using K = omarchy::ComputeKernel;
  auto trace_of = [&](const std::function<void()>& call) {
    std::fflush(stderr);
    int saved = ::dup(::fileno(stderr));
    FILE* cap = std::fopen("/tmp/qmm6_stream_cap.log", "w");
    REQUIRE(cap != nullptr);
    ::dup2(::fileno(cap), ::fileno(stderr));
    setenv("MLX_OMARCHY_TRACE_DISPATCH", "1", 1);
    call();
    omarchy::get_command_encoder(stream).synchronize();
    std::fflush(stderr);
    ::dup2(saved, ::fileno(stderr));
    ::close(saved);
    std::fclose(cap);
    unsetenv("MLX_OMARCHY_TRACE_DISPATCH");
    std::ifstream in("/tmp/qmm6_stream_cap.log");
    return std::string((std::istreambuf_iterator<char>(in)),
        std::istreambuf_iterator<char>());
  };
  auto streamed = [](const std::string& text) {
    for (uint32_t id = static_cast<uint32_t>(K::QmmVec6C4R1F16);
         id <= static_cast<uint32_t>(K::QmmVec6C1R8BF16);
         ++id) {
      if (text.find("[rtmod] DISPATCH kernel=" + std::to_string(id) + " ") !=
          std::string::npos) {
        return true;
      }
    }
    return false;
  };

  constexpr int k = 640;
  constexpr int n = 21;
  std::vector<float> matrix(static_cast<size_t>(n) * k);
  for (size_t i = 0; i < matrix.size(); ++i) {
    matrix[i] = static_cast<float>(static_cast<int>((i * 37u) % 61u) - 30) *
        0.0625f;
  }
  for (Dtype dtype : {bfloat16, float16}) {
    if (dtype == float16 && !float16_available()) {
      continue;
    }
    const double step = dtype == bfloat16 ? 0x1p-7 : 0x1p-10;
    for (int group_size : {32, 64, 128}) {
      HostQuantizedWeights weights =
          host_affine_quantize(matrix, n, k, group_size, 6);
      weights.scales = round_trip(stream, weights.scales, dtype);
      weights.biases = round_trip(stream, weights.biases, dtype);
      array w(weights.words.begin(), Shape{n, k * 6 / 32}, uint32);
      array scales = astype(
          array(weights.scales.begin(), Shape{n, k / group_size}, float32),
          dtype,
          stream);
      array biases = astype(
          array(weights.biases.begin(), Shape{n, k / group_size}, float32),
          dtype,
          stream);
      for (int rows : {1, 2, 8, 9, 17}) {
        std::vector<float> x_values(static_cast<size_t>(rows) * k);
        for (size_t i = 0; i < x_values.size(); ++i) {
          x_values[i] =
              static_cast<float>(static_cast<int>((i * 53u) % 47u) - 23) *
              0.0625f;
        }
        x_values = round_trip(stream, x_values, dtype);
        array x = astype(
            array(x_values.begin(), Shape{rows, k}, float32), dtype, stream);
        std::vector<float> got;
        std::string trace = trace_of([&] {
          got = readback_f32(stream, quantized_matmul(
              x, w, scales, biases, true, group_size, 6, "affine", std::nullopt, stream));
        });
        std::vector<float> expected = host_quantized_matmul(
            weights, x_values, rows, n, k, group_size, 6);
        double max_abs = 0.0;
        for (float v : expected) {
          max_abs = std::max(max_abs, std::fabs(static_cast<double>(v)));
        }
        REQUIRE_EQ(got.size(), expected.size());
        for (size_t i = 0; i < got.size(); ++i) {
          double bound = std::fabs(expected[i]) * step + 1e-4 * max_abs;
          INFO("dtype=" << (dtype == bfloat16 ? "bf16" : "f16")
               << " group=" << group_size << " rows=" << rows
               << " index=" << i);
          CHECK(std::fabs(static_cast<double>(got[i]) - expected[i]) <= bound);
        }
        if (subgroup_ready) {
          INFO("dtype=" << (dtype == bfloat16 ? "bf16" : "f16")
               << " group=" << group_size << " rows=" << rows);
          CHECK(streamed(trace));
        }
      }
      {
        // A view that starts 8 bytes past a 16-byte boundary: the uvec4 reads
        // need it materialized aligned, with the same result as an aligned x.
        std::vector<float> view_values(k);
        for (int i = 0; i < k; ++i) {
          view_values[i] =
              static_cast<float>(((i * 29) % 41) - 20) * 0.0625f;
        }
        view_values = round_trip(stream, view_values, dtype);
        std::vector<float> parent_values(k + 4, 123.0f);
        std::copy(view_values.begin(), view_values.end(),
            parent_values.begin() + 4);
        array parent = astype(
            array(parent_values.begin(), Shape{1, k + 4}, float32),
            dtype,
            stream);
        array x_view = slice(parent, {0, 4}, {1, k + 4}, stream);
        array x_aligned = astype(
            array(view_values.begin(), Shape{1, k}, float32), dtype, stream);
        auto aligned = readback_f32(stream, quantized_matmul(
            x_aligned, w, scales, biases, true, group_size, 6, "affine", std::nullopt,
            stream));
        auto viewed = readback_f32(stream, quantized_matmul(
            x_view, w, scales, biases, true, group_size, 6, "affine", std::nullopt, stream));
        CHECK_EQ(viewed, aligned);
      }
    }
  }
}

// The route is on by default (MLX_OMARCHY_GATHER_QMM_WORD=0 turns it off). Then bf16 4-bit group-64 transposed
// gather_qmm at one row per index (the decode shape) takes the word-per-lane kernel on a
// 32-lane subgroup device. Each selected expert's output equals
// quantized_matmul on that expert's slice bit for bit there. K 640 and K 1024 with N 12 take the
// one-word tile of the dense kernel, K 1024 with N 16 the two-word tile; N 21 makes the output
// count (105) not a multiple of the 4 outputs a workgroup owns. An x view that starts 4 elements
// in is not 16-byte aligned: that call must skip the word route and still match. Without a
// 32-lane subgroup device the route is not taken and the output must match within bf16 rounding.
TEST_CASE("gather_qmm bf16 4-bit decode equals quantized_matmul per selected expert") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  EnvGuard word_route("MLX_OMARCHY_GATHER_QMM_WORD");
  unsetenv("MLX_OMARCHY_GATHER_QMM_WORD");
  const auto& caps = omarchy::device(0).capabilities();
  const bool subgroup_ready = caps.subgroup_size == 32u &&
      (caps.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0;
  constexpr int experts = 6;
  constexpr int top = 5;
  struct Dims {
    int k, n;
  };
  for (Dims shape : {Dims{640, 24}, Dims{1024, 16}, Dims{640, 21}, Dims{1024, 12}}) {
    std::vector<float> matrix(static_cast<size_t>(experts) * shape.n * shape.k);
    for (size_t i = 0; i < matrix.size(); ++i) {
      matrix[i] = static_cast<float>(static_cast<int>((i * 41u) % 67u) - 33) * 0.03125f;
    }
    HostQuantizedWeights weights =
        host_affine_quantize(matrix, experts * shape.n, shape.k, 64, 4);
    weights.scales = round_trip(stream, weights.scales, bfloat16);
    weights.biases = round_trip(stream, weights.biases, bfloat16);
    array w(weights.words.begin(), Shape{experts, shape.n, shape.k / 8}, uint32);
    array scales = astype(
        array(weights.scales.begin(), Shape{experts, shape.n, shape.k / 64}, float32),
        bfloat16,
        stream);
    array biases = astype(
        array(weights.biases.begin(), Shape{experts, shape.n, shape.k / 64}, float32),
        bfloat16,
        stream);
    const std::vector<uint32_t> picked{3, 0, 5, 3, 1};
    for (bool per_expert_x : {false, true}) {
      std::vector<float> x_values(static_cast<size_t>(per_expert_x ? top : 1) * shape.k);
      for (size_t i = 0; i < x_values.size(); ++i) {
        x_values[i] = static_cast<float>(static_cast<int>((i * 53u) % 47u) - 23) * 0.0625f;
      }
      x_values = round_trip(stream, x_values, bfloat16);
      array x = astype(
          array(x_values.begin(), Shape{per_expert_x ? top : 1, 1, shape.k}, float32),
          bfloat16,
          stream);
      std::vector<uint32_t> lhs_values(top, 0u);
      if (per_expert_x) {
        for (int j = 0; j < top; ++j) {
          lhs_values[j] = static_cast<uint32_t>(j);
        }
      }
      array lhs(lhs_values.begin(), Shape{top}, uint32);
      array rhs(picked.begin(), Shape{top}, uint32);
      array gathered = gather_qmm(
          x, w, scales, biases, lhs, rhs, true, 64, 4, "affine", std::nullopt, false, stream);
      gathered.eval();
      omarchy::get_command_encoder(stream).synchronize();
      const int64_t dispatched = omarchy::trace::counters().last_dispatched_kernel.load();
      const bool expect_w2 = subgroup_ready && (shape.k % 64) == 0 && (shape.n % 8) == 0 &&
          caps.max_compute_work_group_invocations >= 256u &&
          caps.max_compute_work_group_size[0] >= 256u;
      if (subgroup_ready) {
        CHECK_EQ(
            dispatched,
            static_cast<int64_t>(expect_w2 ? omarchy::ComputeKernel::GatherQmmQ4W2R4S8BF16
                                           : omarchy::ComputeKernel::GatherQmmWordBF16));
      }
      auto got = readback_f32(stream, gathered);
      REQUIRE_EQ(got.size(), static_cast<size_t>(top) * shape.n);
      for (int j = 0; j < top; ++j) {
        const int e = static_cast<int>(picked[j]);
        array w_e = slice(w, {e, 0, 0}, {e + 1, shape.n, shape.k / 8}, stream);
        array s_e = slice(scales, {e, 0, 0}, {e + 1, shape.n, shape.k / 64}, stream);
        array b_e = slice(biases, {e, 0, 0}, {e + 1, shape.n, shape.k / 64}, stream);
        array x_j = slice(
            x, {per_expert_x ? j : 0, 0, 0}, {per_expert_x ? j + 1 : 1, 1, shape.k}, stream);
        auto dense = readback_f32(stream, quantized_matmul(
            reshape(x_j, Shape{1, shape.k}, stream),
            reshape(w_e, Shape{shape.n, shape.k / 8}, stream),
            reshape(s_e, Shape{shape.n, shape.k / 64}, stream),
            reshape(b_e, Shape{shape.n, shape.k / 64}, stream),
            true, 64, 4, "affine", std::nullopt, stream));
        std::vector<float> row(got.begin() + j * shape.n, got.begin() + (j + 1) * shape.n);
        INFO("k=" << shape.k << " n=" << shape.n << " per_expert_x=" << per_expert_x << " j=" << j);
        if (subgroup_ready) {
          CHECK(bits_identical(row, dense));
        } else {
          double max_abs = 0.0;
          for (float v : dense) {
            max_abs = std::max(max_abs, std::fabs(static_cast<double>(v)));
          }
          for (int c = 0; c < shape.n; ++c) {
            CHECK(std::fabs(static_cast<double>(row[c]) - dense[c]) <= 0.02 * max_abs + 0.05);
          }
        }
      }
    }
    {
      std::vector<float> view_values(shape.k);
      for (int i = 0; i < shape.k; ++i) {
        view_values[i] = static_cast<float>(((i * 29) % 41) - 20) * 0.0625f;
      }
      view_values = round_trip(stream, view_values, bfloat16);
      std::vector<float> parent_values(shape.k + 4, 123.0f);
      std::copy(view_values.begin(), view_values.end(), parent_values.begin() + 4);
      array parent = astype(
          array(parent_values.begin(), Shape{1, 1, shape.k + 4}, float32), bfloat16, stream);
      array x_view = slice(parent, {0, 0, 4}, {1, 1, shape.k + 4}, stream);
      array x_aligned = astype(
          array(view_values.begin(), Shape{1, 1, shape.k}, float32), bfloat16, stream);
      const std::vector<uint32_t> zeros(top, 0u);
      array lhs0(zeros.begin(), Shape{top}, uint32);
      array rhs_v(picked.begin(), Shape{top}, uint32);
      array viewed_out = gather_qmm(
          x_view, w, scales, biases, lhs0, rhs_v, true, 64, 4, "affine", std::nullopt, false, stream);
      viewed_out.eval();
      omarchy::get_command_encoder(stream).synchronize();
      const int64_t viewed_kernel = omarchy::trace::counters().last_dispatched_kernel.load();
      if (subgroup_ready) {
        CHECK_NE(viewed_kernel, static_cast<int64_t>(omarchy::ComputeKernel::GatherQmmWordBF16));
        CHECK_NE(viewed_kernel, static_cast<int64_t>(omarchy::ComputeKernel::GatherQmmQ4W2R4S8BF16));
      }
      auto viewed = readback_f32(stream, viewed_out);
      auto aligned = readback_f32(stream, gather_qmm(
          x_aligned, w, scales, biases, lhs0, rhs_v, true, 64, 4, "affine", std::nullopt, false, stream));
      REQUIRE_EQ(viewed.size(), aligned.size());
      double max_abs = 0.0;
      for (float v : aligned) {
        max_abs = std::max(max_abs, std::fabs(static_cast<double>(v)));
      }
      for (size_t i = 0; i < viewed.size(); ++i) {
        CHECK(std::fabs(static_cast<double>(viewed[i]) - aligned[i]) <= 0.02 * max_abs + 0.05);
      }
      setenv("MLX_OMARCHY_GATHER_QMM_WORD", "0", 1);
      array off_out = gather_qmm(
          x_aligned, w, scales, biases, lhs0, rhs_v, true, 64, 4, "affine", std::nullopt, false, stream);
      off_out.eval();
      omarchy::get_command_encoder(stream).synchronize();
      CHECK_NE(omarchy::trace::counters().last_dispatched_kernel.load(),
               static_cast<int64_t>(omarchy::ComputeKernel::GatherQmmWordBF16));
      CHECK_NE(omarchy::trace::counters().last_dispatched_kernel.load(),
               static_cast<int64_t>(omarchy::ComputeKernel::GatherQmmQ4W2R4S8BF16));
      unsetenv("MLX_OMARCHY_GATHER_QMM_WORD");
    }
  }
}

TEST_CASE("gather_qmm f16 4-bit decode takes GatherQmmWordF16 and matches dense quantized_matmul") {
  if (!compute_available() || !float16_available()) {
    return;
  }
  Stream stream = gpu_stream();
  EnvGuard word_env("MLX_OMARCHY_GATHER_QMM_WORD");
  unsetenv("MLX_OMARCHY_GATHER_QMM_WORD");
  const auto& caps = omarchy::device(0).capabilities();
  const bool subgroup_ready =
      (caps.subgroup_size == 32u || caps.subgroup_size_32_admitted_max_wg >= 256u) &&
      (caps.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0 &&
      caps.storage_buffer_16bit_access &&
      omarchy::gather_qmm_sub_default_part(caps.device_name, caps.driver_sha);
  constexpr int experts = 6;
  constexpr int top = 5;
  struct Dims {
    int k, n;
  };
  for (Dims shape : {Dims{512, 21}, Dims{1024, 16}}) {
    std::vector<float> matrix(static_cast<size_t>(experts) * shape.n * shape.k);
    for (size_t i = 0; i < matrix.size(); ++i) {
      matrix[i] = static_cast<float>(static_cast<int>((i * 37u) % 61u) - 30) * 0.03125f;
    }
    HostQuantizedWeights weights =
        host_affine_quantize(matrix, experts * shape.n, shape.k, 64, 4);
    weights.scales = round_trip(stream, weights.scales, float16);
    weights.biases = round_trip(stream, weights.biases, float16);
    array w(weights.words.begin(), Shape{experts, shape.n, shape.k / 8}, uint32);
    array scales = astype(
        array(weights.scales.begin(), Shape{experts, shape.n, shape.k / 64}, float32),
        float16,
        stream);
    array biases = astype(
        array(weights.biases.begin(), Shape{experts, shape.n, shape.k / 64}, float32),
        float16,
        stream);
    std::vector<float> x_values(static_cast<size_t>(top) * shape.k);
    for (size_t i = 0; i < x_values.size(); ++i) {
      x_values[i] = static_cast<float>(static_cast<int>((i * 43u) % 53u) - 26) * 0.0625f;
    }
    x_values = round_trip(stream, x_values, float16);
    array x = astype(array(x_values.begin(), Shape{top, 1, shape.k}, float32), float16, stream);
    std::vector<uint32_t> lhs_values(top);
    for (int j = 0; j < top; ++j) {
      lhs_values[j] = static_cast<uint32_t>(j);
    }
    const std::vector<uint32_t> picked{3, 0, 5, 3, 1};
    array lhs(lhs_values.begin(), Shape{top}, uint32);
    array rhs(picked.begin(), Shape{top}, uint32);
    array gathered = gather_qmm(
        x, w, scales, biases, lhs, rhs, true, 64, 4, "affine", std::nullopt, false, stream);
    gathered.eval();
    omarchy::get_command_encoder(stream).synchronize();
    if (subgroup_ready) {
      const bool expect_w2 = (shape.k % 512) == 0 && (shape.n % 8) == 0 &&
          caps.max_compute_work_group_invocations >= 256u &&
          caps.max_compute_work_group_size[0] >= 256u;
      CHECK_EQ(
          omarchy::trace::counters().last_dispatched_kernel.load(),
          static_cast<int64_t>(expect_w2 ? omarchy::ComputeKernel::GatherQmmQ4W2R4S8F16
                                         : omarchy::ComputeKernel::GatherQmmWordF16));
    }
    auto got = readback_f32(stream, gathered);
    REQUIRE_EQ(got.size(), static_cast<size_t>(top) * shape.n);
    for (int j = 0; j < top; ++j) {
      const int e = static_cast<int>(picked[j]);
      array w_e = slice(w, {e, 0, 0}, {e + 1, shape.n, shape.k / 8}, stream);
      array s_e = slice(scales, {e, 0, 0}, {e + 1, shape.n, shape.k / 64}, stream);
      array b_e = slice(biases, {e, 0, 0}, {e + 1, shape.n, shape.k / 64}, stream);
      array x_j = slice(x, {j, 0, 0}, {j + 1, 1, shape.k}, stream);
      auto dense = readback_f32(
          stream,
          quantized_matmul(
              reshape(x_j, Shape{1, shape.k}, stream),
              reshape(w_e, Shape{shape.n, shape.k / 8}, stream),
              reshape(s_e, Shape{shape.n, shape.k / 64}, stream),
              reshape(b_e, Shape{shape.n, shape.k / 64}, stream),
              true, 64, 4, "affine", std::nullopt, stream));
      double max_abs = 1e-6;
      for (float v : dense) {
        max_abs = std::max(max_abs, std::fabs(static_cast<double>(v)));
      }
      for (int c = 0; c < shape.n; ++c) {
        CHECK(std::fabs(static_cast<double>(got[j * shape.n + c]) - dense[c]) <=
              2e-3 * max_abs + 2e-3);
      }
    }
    setenv("MLX_OMARCHY_GATHER_QMM_WORD", "0", 1);
    array off_out = gather_qmm(
        x, w, scales, biases, lhs, rhs, true, 64, 4, "affine", std::nullopt, false, stream);
    off_out.eval();
    omarchy::get_command_encoder(stream).synchronize();
    CHECK_NE(
        omarchy::trace::counters().last_dispatched_kernel.load(),
        static_cast<int64_t>(omarchy::ComputeKernel::GatherQmmWordF16));
    CHECK_NE(
        omarchy::trace::counters().last_dispatched_kernel.load(),
        static_cast<int64_t>(omarchy::ComputeKernel::GatherQmmQ4W2R4S8F16));
    unsetenv("MLX_OMARCHY_GATHER_QMM_WORD");
  }
}

// The 2-bit route is on by default (MLX_OMARCHY_GATHER_QMM_WORD2=0 turns it off). Then bf16 2-bit
// group-64 and group-128 transposed gather_qmm at one row per index (the decode shape) takes the
// 2-bit word-per-lane kernel on a 32-lane subgroup device. A 2-bit form has no dense twin, so each
// output is checked against a host float64 contraction of the same bf16 inputs: within 1.5 bf16 steps
// of the largest output of its call. With the switch at 0 the route must not be taken and the same
// bound must hold.
TEST_CASE("gather_qmm bf16 2-bit decode is default-on and within 1.5 bf16 steps of fp64") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const auto& caps = omarchy::device(0).capabilities();
  const bool subgroup_ready = caps.subgroup_size == 32u &&
      (caps.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0;
  constexpr int experts = 6;
  constexpr int top = 5;
  struct Dims {
    int k, n, group;
  };
  for (Dims shape : {Dims{1024, 16, 64}, Dims{1024, 16, 128}, Dims{1024, 21, 64}, Dims{2048, 12, 128}}) {
    std::vector<float> matrix(static_cast<size_t>(experts) * shape.n * shape.k);
    for (size_t i = 0; i < matrix.size(); ++i) {
      matrix[i] = static_cast<float>(static_cast<int>((i * 41u) % 67u) - 33) * 0.03125f;
    }
    HostQuantizedWeights weights =
        host_affine_quantize(matrix, experts * shape.n, shape.k, shape.group, 2);
    weights.scales = round_trip(stream, weights.scales, bfloat16);
    weights.biases = round_trip(stream, weights.biases, bfloat16);
    const int groups = shape.k / shape.group;
    const int words_per_row = shape.k / 16;
    array w(weights.words.begin(), Shape{experts, shape.n, words_per_row}, uint32);
    array scales = astype(
        array(weights.scales.begin(), Shape{experts, shape.n, groups}, float32), bfloat16, stream);
    array biases = astype(
        array(weights.biases.begin(), Shape{experts, shape.n, groups}, float32), bfloat16, stream);
    std::vector<float> x_values(static_cast<size_t>(top) * shape.k);
    for (size_t i = 0; i < x_values.size(); ++i) {
      x_values[i] = static_cast<float>(static_cast<int>((i * 53u) % 47u) - 23) * 0.0625f;
    }
    x_values = round_trip(stream, x_values, bfloat16);
    array x = astype(
        array(x_values.begin(), Shape{top, 1, shape.k}, float32), bfloat16, stream);
    const std::vector<uint32_t> picked{3, 0, 5, 3, 1};
    std::vector<uint32_t> lhs_values(top);
    for (int j = 0; j < top; ++j) {
      lhs_values[j] = static_cast<uint32_t>(j);
    }
    array lhs(lhs_values.begin(), Shape{top}, uint32);
    array rhs(picked.begin(), Shape{top}, uint32);
    EnvGuard word2_scope("MLX_OMARCHY_GATHER_QMM_WORD2");
    for (bool switch_on : {true, false}) {
      if (switch_on) {
        unsetenv("MLX_OMARCHY_GATHER_QMM_WORD2");
      } else {
        setenv("MLX_OMARCHY_GATHER_QMM_WORD2", "0", 1);
      }
      array gathered = gather_qmm(
          x, w, scales, biases, lhs, rhs, true, shape.group, 2, "affine", std::nullopt, false, stream);
      gathered.eval();
      omarchy::get_command_encoder(stream).synchronize();
      const int64_t dispatched = omarchy::trace::counters().last_dispatched_kernel.load();
      const int64_t word2 = static_cast<int64_t>(omarchy::ComputeKernel::GatherQmmWord2BF16);
      INFO("k=" << shape.k << " n=" << shape.n << " group=" << shape.group << " switch_on=" << switch_on);
      if (switch_on && subgroup_ready) {
        CHECK_EQ(dispatched, word2);
      }
      if (!switch_on) {
        CHECK_NE(dispatched, word2);
      }
      auto got = readback_f32(stream, gathered);
      REQUIRE_EQ(got.size(), static_cast<size_t>(top) * shape.n);
      std::vector<double> want(got.size());
      double max_abs = 0.0;
      for (int j = 0; j < top; ++j) {
        const int e = static_cast<int>(picked[j]);
        for (int c = 0; c < shape.n; ++c) {
          double acc = 0.0;
          const size_t row = static_cast<size_t>(e) * shape.n + c;
          for (int i = 0; i < shape.k; ++i) {
            const uint32_t word = weights.words[row * words_per_row + i / 16];
            const double q = static_cast<double>((word >> (2 * (i % 16))) & 3u);
            const int g = i / shape.group;
            const double scale = weights.scales[row * groups + g];
            const double bias = weights.biases[row * groups + g];
            acc += static_cast<double>(x_values[static_cast<size_t>(j) * shape.k + i]) * (q * scale + bias);
          }
          want[static_cast<size_t>(j) * shape.n + c] = acc;
          max_abs = std::max(max_abs, std::fabs(acc));
        }
      }
      const double tol = 1.5 * std::ldexp(1.0, std::ilogb(max_abs) - 7);
      for (size_t i = 0; i < got.size(); ++i) {
        INFO("output " << i << " want " << want[i] << " got " << got[i]);
        CHECK(std::fabs(static_cast<double>(got[i]) - want[i]) <= tol);
      }
    }
  }
}

// The 3- and 5-bit word-per-lane route is on by default (MLX_OMARCHY_GATHER_QMM_WORD_STREAM=0 turns
// it off). Then bf16 and f16 transposed gather_qmm at one row per index, group 32/64/128, takes
// GatherQmmWordQ{3,5}{BF16,F16} on a 32-lane subgroup device. Either way every output stays
// within 1.5 output-dtype steps of an fp64 contraction of the stored codes, scales and biases.
TEST_CASE("gather_qmm 3- and 5-bit word-stream decode is default-on and within 1.5 steps of fp64") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  EnvGuard word_stream("MLX_OMARCHY_GATHER_QMM_WORD_STREAM");
  EnvGuard q3_fast_env("MLX_OMARCHY_GATHER_QMM_Q3_FAST");
  unsetenv("MLX_OMARCHY_GATHER_QMM_Q3_FAST");
  CHECK(omarchy::gather_qmm_q3_fast_default_part("Apple M5 Max (G17C B1)"));
  CHECK_FALSE(omarchy::gather_qmm_q3_fast_default_part("Apple M1 (G13G B1)"));
  CHECK_FALSE(omarchy::gather_qmm_q3_fast_default_part("Apple M1 Max (G13C B1)"));
  CHECK_FALSE(omarchy::gather_qmm_q3_fast_default_part("Apple M2 Max (G14C B1)"));
  const auto& caps = omarchy::device(0).capabilities();
  const bool subgroup_ready =
      (caps.subgroup_size == 32u || caps.subgroup_size_32_admitted_max_wg >= 128u) &&
      (caps.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0;
  const bool q3_fast_default = omarchy::gather_qmm_q3_fast_default_part(caps.device_name);
  constexpr int experts = 6;
  constexpr int top = 5;
  struct Dims {
    int k, n, group;
  };
  for (int bits : {3, 5, 6}) {
    for (Dtype dtype : {bfloat16, float16}) {
      if (dtype == float16 && !float16_available()) {
        continue;
      }
      const int mantissa = dtype == float16 ? 10 : 7;
      const omarchy::ComputeKernel expected = bits == 3
          ? (q3_fast_default
                 ? (dtype == float16 ? omarchy::ComputeKernel::GatherQmmWordQ3FastF16
                                     : omarchy::ComputeKernel::GatherQmmWordQ3FastBF16)
                 : (dtype == float16 ? omarchy::ComputeKernel::GatherQmmWordQ3F16
                                     : omarchy::ComputeKernel::GatherQmmWordQ3BF16))
          : bits == 5
          ? (dtype == float16 ? omarchy::ComputeKernel::GatherQmmWordQ5F16
                              : omarchy::ComputeKernel::GatherQmmWordQ5BF16)
          : (dtype == float16 ? omarchy::ComputeKernel::GatherQmmWordQ6F16
                              : omarchy::ComputeKernel::GatherQmmWordQ6BF16);
      for (Dims shape : {Dims{1024, 16, 64}, Dims{1024, 21, 32}, Dims{2048, 12, 128}, Dims{96, 8, 32}}) {
        // One extra leading expert is sliced off below, so the weight, scale and
        // bias views the kernel sees start at a nonzero offset.
        const int stored = experts + 1;
        std::vector<float> matrix(static_cast<size_t>(stored) * shape.n * shape.k);
        for (size_t i = 0; i < matrix.size(); ++i) {
          matrix[i] = static_cast<float>(static_cast<int>((i * 41u) % 67u) - 33) * 0.03125f *
              static_cast<float>(1 + (i / shape.group) % 5);
        }
        HostQuantizedWeights weights =
            host_affine_quantize(matrix, stored * shape.n, shape.k, shape.group, bits);
        weights.scales = round_trip(stream, weights.scales, dtype);
        weights.biases = round_trip(stream, weights.biases, dtype);
        const int groups = shape.k / shape.group;
        const int words_per_row = shape.k * bits / 32;
        auto tail = [&](array a) { return slice(a, Shape{1, 0, 0}, a.shape(), stream); };
        array w = tail(array(weights.words.begin(), Shape{stored, shape.n, words_per_row}, uint32));
        array scales = tail(astype(
            array(weights.scales.begin(), Shape{stored, shape.n, groups}, float32), dtype, stream));
        array biases = tail(astype(
            array(weights.biases.begin(), Shape{stored, shape.n, groups}, float32), dtype, stream));
        std::vector<float> x_values(static_cast<size_t>(top) * shape.k);
        for (size_t i = 0; i < x_values.size(); ++i) {
          x_values[i] = static_cast<float>(static_cast<int>((i * 53u) % 47u) - 23) * 0.0625f;
        }
        x_values = round_trip(stream, x_values, dtype);
        array x = astype(array(x_values.begin(), Shape{top, 1, shape.k}, float32), dtype, stream);
        const std::vector<uint32_t> picked{3, 0, 5, 3, 1};
        std::vector<uint32_t> lhs_values(top);
        for (int j = 0; j < top; ++j) {
          lhs_values[j] = static_cast<uint32_t>(j);
        }
        array lhs(lhs_values.begin(), Shape{top}, uint32);
        array rhs(picked.begin(), Shape{top}, uint32);
        std::vector<double> want(static_cast<size_t>(top) * shape.n);
        double max_abs = 0.0;
        for (int j = 0; j < top; ++j) {
          for (int c = 0; c < shape.n; ++c) {
            const size_t row = static_cast<size_t>(picked[j] + 1) * shape.n + c;
            double acc = 0.0;
            for (int i = 0; i < shape.k; ++i) {
              const uint32_t bit = static_cast<uint32_t>(i * bits);
              const uint32_t shift = bit % 32u;
              uint32_t q = weights.words[row * words_per_row + bit / 32u] >> shift;
              if (shift + bits > 32u) {
                q |= weights.words[row * words_per_row + bit / 32u + 1u] << (32u - shift);
              }
              q &= (1u << bits) - 1u;
              const int g = i / shape.group;
              acc += static_cast<double>(x_values[static_cast<size_t>(j) * shape.k + i]) *
                  (q * static_cast<double>(weights.scales[row * groups + g]) +
                   weights.biases[row * groups + g]);
            }
            want[static_cast<size_t>(j) * shape.n + c] = acc;
            max_abs = std::max(max_abs, std::fabs(acc));
          }
        }
        const double tol = 1.5 * std::ldexp(1.0, std::ilogb(max_abs) - mantissa);
        for (bool switch_on : {true, false}) {
          if (switch_on) {
            unsetenv("MLX_OMARCHY_GATHER_QMM_WORD_STREAM");
          } else {
            setenv("MLX_OMARCHY_GATHER_QMM_WORD_STREAM", "0", 1);
          }
          array gathered = gather_qmm(
              x, w, scales, biases, lhs, rhs, true, shape.group, bits, "affine", std::nullopt, false, stream);
          gathered.eval();
          omarchy::get_command_encoder(stream).synchronize();
          const int64_t dispatched = omarchy::trace::counters().last_dispatched_kernel.load();
          INFO("bits=" << bits << " f16=" << (dtype == float16) << " k=" << shape.k << " n=" << shape.n
                       << " group=" << shape.group << " switch_on=" << switch_on);
          CHECK_EQ(dispatched == static_cast<int64_t>(expected), switch_on && subgroup_ready);
          auto got = readback_f32(stream, gathered);
          REQUIRE_EQ(got.size(), want.size());
          for (size_t i = 0; i < got.size(); ++i) {
            INFO("output " << i << " want " << want[i] << " got " << got[i]);
            CHECK(std::fabs(static_cast<double>(got[i]) - want[i]) <= tol);
          }
        }
      }
    }
  }
}

// Scalar-FMA bf16 Q4 prefill (shaders/qmm_fma.comp -DUSE_BF16): where the
// cooperative-matrix qmm route is not reachable for the call (the same
// predicate as QuantizedMatmul::eval_gpu: fp32 8x8x8 matrix, subgroup size
// 32, 4 KiB of staging shared memory, MLX_OMARCHY_NO_COOPMAT unset), a
// multi-row bf16 4-bit/group-64 transposed quantized_matmul runs
// QmmPrefillFmaBF16 below 1024 rows and QmmPrefillFmaPreciseBF16 from 1024
// rows; with MLX_OMARCHY_QMM_TILE_RB=0 the same call runs the original
// QmmTileBF16. Both arms stay inside the tile kernel's derived host
// bound (k-step f32 rounding plus one bf16 storage rounding). Shapes cover
// a 64-column tail (n = 130) and three groups per row.
TEST_CASE("bf16 Q4 prefill runs the scalar-FMA build without the cooperative route") {
  if (!compute_available()) {
    return;
  }
  const auto& caps = omarchy::device(0).capabilities();
  const bool coopmat_reachable = caps.cooperative_matrix_f32_8 &&
      caps.subgroup_size == 32 && !omarchy::env_flag("MLX_OMARCHY_NO_COOPMAT") &&
      (32u * 16u + 16u * 32u) * sizeof(float) <=
          caps.max_compute_shared_memory_size;
  // The Intel/ANV bf16-operand 8x16x16 route
  // (QmmPrefillCoopmat16XeBF16) claims the same calls where its shape
  // is advertised - the FMA kernels stay reachable only behind
  // MLX_OMARCHY_NO_QMM_XE16 there, so this arm-vs-arm comparison is
  // not the device's real pick. Mirrors the production gate's
  // device-level terms; the m {5,77,1030}, k=192 shapes below all
  // satisfy the call-level terms.
  const bool qmm_xe16_reachable = caps.cooperative_matrix_bf16 &&
      caps.subgroup_size == 32u &&
      caps.max_compute_work_group_invocations >= 64u &&
      caps.max_compute_work_group_size[0] >= 64u &&
      !omarchy::env_flag("MLX_OMARCHY_NO_QMM_XE16") &&
      !omarchy::env_flag("MLX_OMARCHY_NO_COOPMAT") &&
      omarchy::cooperative_matrix_advertises(
          caps.cooperative_matrix_shapes,
          omarchy::qmm_prefill_coopmat16_xe_shape()) &&
      (16u * 16u + 16u * 32u) * 2u + 2u * 8u * 16u * 4u <=
          caps.max_compute_shared_memory_size;
  std::cout << "[provenance] device=" << caps.device_name
            << " cooperative_matrix_f32_8="
            << (caps.cooperative_matrix_f32_8 ? 1 : 0)
            << " subgroup_size=" << caps.subgroup_size
            << " no_coopmat_flag="
            << (omarchy::env_flag("MLX_OMARCHY_NO_COOPMAT") ? 1 : 0)
            << " coopmat_reachable=" << (coopmat_reachable ? 1 : 0)
            << " qmm_xe16_reachable=" << (qmm_xe16_reachable ? 1 : 0)
            << "\n";
  if (coopmat_reachable || qmm_xe16_reachable) {
    skip("a cooperative-matrix qmm route serves bf16 prefill on this device");
    return;
  }
  if (omarchy::env_flag("MLX_OMARCHY_NO_QMM_FMA") ||
      omarchy::env_flag("MLX_OMARCHY_NO_QMM_FMA_BF16")) {
    skip("the scalar-FMA bf16 route is turned off");
    return;
  }
  unsetenv("MLX_OMARCHY_QMM_TILE");
  unsetenv("MLX_OMARCHY_QMM_TILE_RB");
  Stream stream = gpu_stream();
  const int group_size = 64, bits = 4, k = 192, n = 130;
  std::mt19937 gen(20261101);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
  std::vector<float> matrix(static_cast<size_t>(n) * k);
  for (auto& v : matrix) {
    v = dist(gen);
  }
  HostQuantizedWeights host =
      host_affine_quantize(matrix, n, k, group_size, bits);
  HostQuantizedWeights rounded = host;
  rounded.scales = round_trip(stream, host.scales, bfloat16);
  rounded.biases = round_trip(stream, host.biases, bfloat16);
  array w_words(host.words.begin(), Shape{n, k * bits / 32}, uint32);
  array scales(rounded.scales.begin(), Shape{n, k / group_size}, bfloat16);
  array biases(rounded.biases.begin(), Shape{n, k / group_size}, bfloat16);
  for (int m : {5, 77, 1030}) {
    std::vector<float> x_values(static_cast<size_t>(m) * k);
    for (auto& v : x_values) {
      v = dist(gen);
    }
    std::vector<float> x_rt = round_trip(stream, x_values, bfloat16);
    std::vector<float> expected =
        host_quantized_matmul(rounded, x_rt, m, n, k, group_size, bits);
    array x(x_rt.begin(), Shape{m, k}, bfloat16);
    eval({x, w_words, scales, biases});
    omarchy::get_command_encoder(stream).synchronize();
    struct Arm {
      const char* rb;
      omarchy::ComputeKernel kernel;
    };
    const Arm arms[] = {
        {nullptr,
         m >= 1024 ? omarchy::ComputeKernel::QmmPrefillFmaPreciseBF16
                   : omarchy::ComputeKernel::QmmPrefillFmaBF16},
        {"0", omarchy::ComputeKernel::QmmTileBF16},
    };
    std::vector<std::vector<float>> results;
    for (const auto& arm : arms) {
      if (arm.rb) {
        setenv("MLX_OMARCHY_QMM_TILE_RB", arm.rb, 1);
      } else {
        unsetenv("MLX_OMARCHY_QMM_TILE_RB");
      }
      array out = quantized_matmul(
          x, w_words, scales, biases, true, group_size, bits, "affine", std::nullopt,
          stream);
      out.eval();
      omarchy::get_command_encoder(stream).synchronize();
      const int64_t dispatched =
          omarchy::trace::counters().last_dispatched_kernel.load();
      INFO("m=" << m << " n=" << n << " k=" << k
                << " rb=" << (arm.rb ? arm.rb : "unset"));
      CHECK_EQ(dispatched, static_cast<int64_t>(arm.kernel));
      std::vector<float> got = readback_f32(stream, out);
      REQUIRE_EQ(got.size(), expected.size());
      double m_max = 0.0;
      for (float v : got) {
        REQUIRE(std::isfinite(v));
        m_max = std::max(m_max, std::fabs(static_cast<double>(v)));
      }
      const double m_bound = std::max(m_max * 2.0, 1.0);
      const double bound =
          (3.0 * k + 1.0) * m_bound * std::ldexp(1.0, -23) +
          m_bound * std::ldexp(1.0, -8);
      double max_diff = 0.0;
      for (size_t i = 0; i < expected.size(); ++i) {
        max_diff = std::max(
            max_diff, std::fabs(static_cast<double>(got[i]) - expected[i]));
      }
      std::cout << "[qmm-fma-bf16] m=" << m << " kernel="
                << static_cast<int>(arm.kernel) << " max_diff=" << max_diff
                << " bound=" << bound << "\n";
      CHECK(max_diff <= bound);
      results.push_back(std::move(got));
    }
    size_t differ = 0;
    for (size_t i = 0; i < results[0].size(); ++i) {
      differ += results[0][i] != results[1][i] ? 1 : 0;
    }
    std::cout << "[qmm-fma-bf16] m=" << m << " fma vs tile: " << differ
              << " of " << results[0].size() << " outputs differ\n";
  }
  unsetenv("MLX_OMARCHY_QMM_TILE_RB");
}

// QmmPrefillCoopmat16XeBF16 (shaders/qmm_coopmat16_xe.comp): the bf16-
// operand 8x16x16 subgroup shape ANV advertises on Xe2 (BMG), the same
// hardware shape the dense Xe16 matmul emits. x stages through shared
// as a straight bf16 copy, so a ragged matrix_m tile zero-fills - the
// route claims the q4-g64 bf16 prefill calls the Intel direct kernel's
// m%16 gate declines on a driver whose shape list has no M16 entry.
// Pin the dispatch on m not a multiple of 16 and above the m<=8
// batch-8 short pass (qmv_small_t_default_part), then check the value
// class: bf16 operand staging bounds the call at roughly one 2^-8
// rounding per operand on top of the f32 accumulation chain and the
// bf16 store.
TEST_CASE("bf16 Q4 prefill dispatches the Xe16 coopmat build on ragged rows") {
  if (!compute_available()) {
    return;
  }
  const auto& caps = omarchy::device(0).capabilities();
  const bool xe16_reachable = caps.cooperative_matrix_bf16 &&
      caps.subgroup_size == 32u &&
      caps.max_compute_work_group_invocations >= 64u &&
      caps.max_compute_work_group_size[0] >= 64u &&
      !omarchy::env_flag("MLX_OMARCHY_NO_QMM_XE16") &&
      !omarchy::env_flag("MLX_OMARCHY_NO_COOPMAT") &&
      omarchy::cooperative_matrix_advertises(
          caps.cooperative_matrix_shapes,
          omarchy::qmm_prefill_coopmat16_xe_shape()) &&
      (16u * 16u + 16u * 32u) * 2u + 2u * 8u * 16u * 4u <=
          caps.max_compute_shared_memory_size;
  std::cout << "[provenance] device=" << caps.device_name
            << " xe16_reachable=" << (xe16_reachable ? 1 : 0) << "\n";
  if (!xe16_reachable) {
    skip("no 8x16x16 bf16 subgroup coopmat shape on this device");
    return;
  }
  unsetenv("MLX_OMARCHY_QMM_TILE");
  unsetenv("MLX_OMARCHY_QMM_TILE_RB");
  Stream stream = gpu_stream();
  const int group_size = 64, bits = 4, k = 192, n = 130;
  std::mt19937 gen(20261125);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
  std::vector<float> matrix(static_cast<size_t>(n) * k);
  for (auto& v : matrix) {
    v = dist(gen);
  }
  HostQuantizedWeights host =
      host_affine_quantize(matrix, n, k, group_size, bits);
  HostQuantizedWeights rounded = host;
  rounded.scales = round_trip(stream, host.scales, bfloat16);
  rounded.biases = round_trip(stream, host.biases, bfloat16);
  array w_words(host.words.begin(), Shape{n, k * bits / 32}, uint32);
  array scales(rounded.scales.begin(), Shape{n, k / group_size}, bfloat16);
  array biases(rounded.biases.begin(), Shape{n, k / group_size}, bfloat16);
  for (int m : {17, 77}) {
    std::vector<float> x_values(static_cast<size_t>(m) * k);
    for (auto& v : x_values) {
      v = dist(gen);
    }
    std::vector<float> x_rt = round_trip(stream, x_values, bfloat16);
    std::vector<float> expected =
        host_quantized_matmul(rounded, x_rt, m, n, k, group_size, bits);
    array x(x_rt.begin(), Shape{m, k}, bfloat16);
    eval({x, w_words, scales, biases});
    omarchy::get_command_encoder(stream).synchronize();
    array out = quantized_matmul(
        x, w_words, scales, biases, true, group_size, bits, "affine", std::nullopt,
        stream);
    out.eval();
    omarchy::get_command_encoder(stream).synchronize();
    const int64_t dispatched =
        omarchy::trace::counters().last_dispatched_kernel.load();
    INFO("m=" << m << " n=" << n << " k=" << k);
    CHECK_EQ(dispatched,
             static_cast<int64_t>(
                 omarchy::ComputeKernel::QmmPrefillCoopmat16XeBF16));
    std::vector<float> got = readback_f32(stream, out);
    REQUIRE_EQ(got.size(), expected.size());
    double m_max = 0.0;
    for (float v : got) {
      REQUIRE(std::isfinite(v));
      m_max = std::max(m_max, std::fabs(static_cast<double>(v)));
    }
    const double m_bound = std::max(m_max * 2.0, 1.0);
    // bf16 operands: one 2^-8 relative rounding per factor against
    // the f32 chain term the FMA route's bound uses, then the same
    // bf16 storage rounding.
    const double bound =
        (3.0 * k + 1.0) * m_bound * std::ldexp(1.0, -23) +
        2.0 * k * m_bound * std::ldexp(1.0, -8) +
        m_bound * std::ldexp(1.0, -8);
    double max_diff = 0.0;
    for (size_t i = 0; i < expected.size(); ++i) {
      max_diff = std::max(
          max_diff, std::fabs(static_cast<double>(got[i]) - expected[i]));
    }
    std::cout << "[qmm-xe16-bf16] m=" << m << " max_diff=" << max_diff
              << " bound=" << bound << "\n";
    CHECK(max_diff <= bound);
  }
}

TEST_CASE("bf16 linear-layer FMA over the cooperative matrix: the part rule") {
  // Pure and per call: alternating parts in either order never inherits
  // an earlier answer.
  for (int round = 0; round < 2; ++round) {
    CHECK(omarchy::matmul_bf16_fma_over_coopmat_part("Apple M4 (G16G B1)"));
    CHECK_FALSE(omarchy::matmul_bf16_fma_over_coopmat_part("Apple M1 (G13G B1)"));
  }
  CHECK_FALSE(omarchy::matmul_bf16_fma_over_coopmat_part("Apple M1 (G13G B1)"));
  CHECK(omarchy::matmul_bf16_fma_over_coopmat_part("Apple M4 (G16G B1)"));
  CHECK_FALSE(omarchy::matmul_bf16_fma_over_coopmat_part("Apple M1 (G13G B1)"));
  CHECK_FALSE(
      omarchy::matmul_bf16_fma_over_coopmat_part("Apple M1 Max (G13C C0)"));
  CHECK_FALSE(
      omarchy::matmul_bf16_fma_over_coopmat_part("Apple M2 Max (G14C B1)"));
  CHECK_FALSE(omarchy::matmul_bf16_fma_over_coopmat_part(""));
}

TEST_CASE("bf16 linear-layer FMA over the cooperative matrix: the env override") {
  using omarchy::matmul_bf16_fma_over_coopmat_part;
  constexpr const char* kEnv = "MLX_OMARCHY_MATMUL_BF16_FMA_OVER_COOPMAT";
  // Unset keeps the measured-parts table: G16G only.
  unsetenv(kEnv);
  CHECK(matmul_bf16_fma_over_coopmat_part("Apple M4 (G16G B1)"));
  // =1 admits any part, including the unlisted M3 family.
  setenv(kEnv, "1", 1);
  for (const char* name : {"Apple M3 (G15G B1)", "Apple M3 Pro (G15S B1)",
                           "Apple M3 Max (G15C B1)", "Apple M1 (G13G B1)",
                           "Apple M2 Max (G14C B1)", ""}) {
    CAPTURE(name);
    CHECK(matmul_bf16_fma_over_coopmat_part(name));
  }
  // =0 disables everywhere, including the listed G16G.
  setenv(kEnv, "0", 1);
  CHECK_FALSE(matmul_bf16_fma_over_coopmat_part("Apple M4 (G16G B1)"));
  CHECK_FALSE(matmul_bf16_fma_over_coopmat_part("Apple M3 Max (G15C B1)"));
  // Unset restores the table.
  unsetenv(kEnv);
  CHECK(matmul_bf16_fma_over_coopmat_part("Apple M4 (G16G B1)"));
  CHECK_FALSE(matmul_bf16_fma_over_coopmat_part("Apple M3 (G15G B1)"));
}

// The rule through dispatch_matmul: on a part of
// matmul_bf16_fma_over_coopmat_part whose driver exposes the cooperative
// matrix, a bf16 linear layer (row-major lhs, transposed rhs) runs
// MatmulBf16Fma, and the non-transposed orientation keeps
// MatmulBF16Coopmat. Small-integer operands keep every partial sum exact,
// so both routes must equal the host reference after one bf16 rounding.
TEST_CASE("bf16 linear-layer matmul takes the FMA kernel over the cooperative matrix on G16G") {
  if (!compute_available()) {
    return;
  }
  const auto& caps = omarchy::device(0).capabilities();
  std::cout << "[provenance] device=" << caps.device_name
            << " cooperative_matrix_f32_8="
            << (caps.cooperative_matrix_f32_8 ? 1 : 0)
            << " subgroup_size=" << caps.subgroup_size << "\n";
  if (!omarchy::matmul_bf16_fma_over_coopmat_part(caps.device_name) ||
      !caps.cooperative_matrix_f32_8 || caps.subgroup_size != 32 ||
      omarchy::env_flag("MLX_OMARCHY_NO_COOPMAT") ||
      omarchy::env_flag("MLX_OMARCHY_NO_MATMUL_FMA")) {
    skip("needs a G16G part with the cooperative matrix and both routes on");
    return;
  }
  Stream stream = gpu_stream();
  const int m = 64, k = 256, n = 128;
  std::mt19937 rng(20261101);
  std::uniform_int_distribution<int> small(-4, 4);
  auto integers = [&](size_t count) {
    std::vector<float> values(count);
    for (auto& v : values) {
      v = static_cast<float>(small(rng));
    }
    return values;
  };
  auto a_values = integers(static_cast<size_t>(m) * k);
  auto b_values = integers(static_cast<size_t>(k) * n); // (k, n)
  std::vector<float> expected(static_cast<size_t>(m) * n);
  {
    auto sums = host_matmul_bf16_reference(a_values, b_values, 1, m, k, n);
    for (size_t i = 0; i < sums.size(); ++i) {
      expected[i] = host_bf16_round(sums[i]);
    }
  }
  std::vector<float> b_t_values(b_values.size()); // (n, k)
  for (int r = 0; r < k; ++r) {
    for (int c = 0; c < n; ++c) {
      b_t_values[static_cast<size_t>(c) * k + r] =
          b_values[static_cast<size_t>(r) * n + c];
    }
  }
  array a = astype(array(a_values.begin(), Shape{m, k}, float32), bfloat16, stream);
  array b = astype(array(b_values.begin(), Shape{k, n}, float32), bfloat16, stream);
  array w = astype(array(b_t_values.begin(), Shape{n, k}, float32), bfloat16, stream);
  eval({a, b, w});
  omarchy::get_command_encoder(stream).synchronize();
  struct Leg {
    const char* label;
    array rhs;
    omarchy::ComputeKernel kernel;
  };
  const Leg legs[] = {
      {"linear a @ w.T", transpose(w, {1, 0}, stream),
       omarchy::ComputeKernel::MatmulBf16Fma},
      {"a @ b", b, omarchy::ComputeKernel::MatmulBF16Coopmat},
  };
  for (const auto& leg : legs) {
    array out = matmul(a, leg.rhs, stream);
    out.eval();
    omarchy::get_command_encoder(stream).synchronize();
    const int64_t dispatched =
        omarchy::trace::counters().last_dispatched_kernel.load();
    INFO(leg.label);
    CHECK_EQ(dispatched, static_cast<int64_t>(leg.kernel));
    std::vector<float> got = readback_f32(stream, out);
    REQUIRE_EQ(got.size(), expected.size());
    float max_abs_err = 0.0f;
    for (size_t i = 0; i < expected.size(); ++i) {
      max_abs_err = std::max(max_abs_err, std::fabs(got[i] - expected[i]));
    }
    CHECK_EQ(max_abs_err, 0.0f);
  }

  // Fractional operands on the bf16 grid, both routes, the dense test's
  // documented anchor bound against the double reference:
  // |got - exact| <= P * (k / 8 * 4.5 * 2^-23 + 2^-7) + 2^-7, P the largest
  // partial-sum magnitude.
  std::uniform_real_distribution<float> frac(-2.0f, 2.0f);
  auto grid = [&](size_t count) {
    std::vector<float> values(count);
    for (auto& v : values) {
      v = host_bf16_round(frac(rng));
    }
    return values;
  };
  auto fa = grid(static_cast<size_t>(m) * k);
  auto fb = grid(static_cast<size_t>(k) * n);
  auto sums = host_matmul_bf16_reference(fa, fb, 1, m, k, n);
  float partial_max = 0.0f;
  for (float v : sums) {
    partial_max = std::max(partial_max, std::fabs(v));
  }
  const float bound = partial_max *
          (static_cast<float>(k / 8) * 4.5f * 0x1p-23f + 2.0f / 256.0f) +
      2.0f / 256.0f;
  std::vector<float> fb_t(fb.size());
  for (int r = 0; r < k; ++r) {
    for (int c = 0; c < n; ++c) {
      fb_t[static_cast<size_t>(c) * k + r] = fb[static_cast<size_t>(r) * n + c];
    }
  }
  array fa_dev = astype(array(fa.begin(), Shape{m, k}, float32), bfloat16, stream);
  array fb_dev = astype(array(fb.begin(), Shape{k, n}, float32), bfloat16, stream);
  array fw_dev = astype(array(fb_t.begin(), Shape{n, k}, float32), bfloat16, stream);
  eval({fa_dev, fb_dev, fw_dev});
  omarchy::get_command_encoder(stream).synchronize();
  const std::pair<array, omarchy::ComputeKernel> frac_legs[] = {
      {transpose(fw_dev, {1, 0}, stream), omarchy::ComputeKernel::MatmulBf16Fma},
      {fb_dev, omarchy::ComputeKernel::MatmulBF16Coopmat},
  };
  for (const auto& [rhs, kernel] : frac_legs) {
    array out = matmul(fa_dev, rhs, stream);
    out.eval();
    omarchy::get_command_encoder(stream).synchronize();
    CHECK_EQ(omarchy::trace::counters().last_dispatched_kernel.load(),
             static_cast<int64_t>(kernel));
    std::vector<float> got = readback_f32(stream, out);
    REQUIRE_EQ(got.size(), sums.size());
    float max_err = 0.0f;
    for (size_t i = 0; i < sums.size(); ++i) {
      REQUIRE(std::isfinite(got[i]));
      max_err = std::max(max_err, std::fabs(got[i] - sums[i]));
    }
    std::cout << "[matmul-bf16-route] kernel=" << static_cast<int>(kernel)
              << " fractional max_err=" << max_err << " bound=" << bound
              << "\n";
    CHECK(max_err <= bound);
  }
}


TEST_CASE("short-pass GEMV: per-part default row cap") {
  CHECK(omarchy::qmv_small_t_default_part("Apple M4 Pro (G16S B1)") == 8);
  CHECK(omarchy::qmv_small_t_default_part("Apple M3 (G13C B1)") == 8);
  CHECK(omarchy::qmv_small_t_default_part("Apple M1 (G13G B1)") == 8);
  CHECK(omarchy::qmv_small_t_default_part("Apple M2 Max (G14C B1)") == 8);
  CHECK(omarchy::qmv_small_t_default_part("Apple M5 Max (G17C B1)") == 8);
  CHECK(omarchy::qmv_small_t_default_part("Apple M4 (G16G B1)") == 8);
  CHECK(omarchy::qmv_small_t_default_part("Apple M6 (G18G B1)") == 8);
  CHECK(omarchy::qmv_small_t_default_part("") == 8);
}

TEST_CASE("bf16 Q4 one-pass prefill: rule, kernel and bit-equal to the two-pass route") {
  EnvGuard fused_guard("MLX_OMARCHY_QMM_FUSED_Q4");
  EnvGuard bf16w_guard("MLX_OMARCHY_QMM_BF16W");
  unsetenv("MLX_OMARCHY_QMM_FUSED_Q4");
  CHECK_FALSE(omarchy::qmm_fused_q4_use("Apple M4 Pro (G16S)", 512));
  CHECK_FALSE(omarchy::qmm_fused_q4_use("Apple M4 Pro (G16S)", 1023));
  CHECK_FALSE(omarchy::qmm_fused_q4_use("Apple M4 Pro (G16S)", 1535));
  CHECK_FALSE(omarchy::qmm_fused_q4_use("Apple M4 Pro (G16S)", 1536));
  CHECK_FALSE(omarchy::qmm_fused_q4_use("Apple M4 Pro (G16S)", 2048));
  CHECK_FALSE(omarchy::qmm_fused_q4_use("Apple M1 Max (G13C)", 1023));
  CHECK_FALSE(omarchy::qmm_fused_q4_use("Apple M4 (G16G)", 1023));
  setenv("MLX_OMARCHY_QMM_FUSED_Q4", "0", 1);
  CHECK_FALSE(omarchy::qmm_fused_q4_use("Apple M4 Pro (G16S)", 1023));
  setenv("MLX_OMARCHY_QMM_FUSED_Q4", "1", 1);
  CHECK(omarchy::qmm_fused_q4_use("Apple M4 Pro (G16S)", 4096));
  CHECK(omarchy::qmm_fused_q4_use("Apple M1 Max (G13C)", 1023));
  setenv("MLX_OMARCHY_QMM_FUSED_Q4", "", 1);
  CHECK_FALSE(omarchy::qmm_fused_q4_use("Apple M4 Pro (G16S)", 1023));

  if (!compute_available()) {
    return;
  }
  const auto& caps = omarchy::device(0).capabilities();
  const bool coopmat_reachable = caps.cooperative_matrix_f32_8 &&
      caps.subgroup_size == 32 && !omarchy::env_flag("MLX_OMARCHY_NO_COOPMAT") &&
      (32u * 16u + 16u * 32u) * sizeof(float) <=
          caps.max_compute_shared_memory_size;
  if (!coopmat_reachable) {
    skip("the one-pass route sits behind the cooperative-matrix qmm route");
    return;
  }
  Stream stream = gpu_stream();
  const int group_size = 64, bits = 4, k = 512, n = 640;
  std::mt19937 gen(20261204);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
  std::vector<float> matrix(static_cast<size_t>(n) * k);
  for (auto& v : matrix) {
    v = dist(gen);
  }
  HostQuantizedWeights host =
      host_affine_quantize(matrix, n, k, group_size, bits);
  host.scales = round_trip(stream, host.scales, bfloat16);
  host.biases = round_trip(stream, host.biases, bfloat16);
  array w_words(host.words.begin(), Shape{n, k * bits / 32}, uint32);
  array scales(host.scales.begin(), Shape{n, k / group_size}, bfloat16);
  array biases(host.biases.begin(), Shape{n, k / group_size}, bfloat16);
  setenv("MLX_OMARCHY_QMM_BF16W", "1", 1);
  auto run = [&](const array& x, const char* fused) {
    setenv("MLX_OMARCHY_QMM_FUSED_Q4", fused, 1);
    array out = quantized_matmul(
        x, w_words, scales, biases, true, group_size, bits, "affine", std::nullopt, stream);
    out.eval();
    omarchy::get_command_encoder(stream).synchronize();
    const int64_t dispatched =
        omarchy::trace::counters().last_dispatched_kernel.load();
    REQUIRE_MESSAGE(evaluation_error(out).empty(), evaluation_error(out));
    return std::pair{readback_f32(stream, out), dispatched};
  };
  // 520 / 600 / 1023 rows leave a partial 128-row tile; {2, 300} is a
  // batched x of 600 rows against the one 2D weight.
  for (Shape shape : {Shape{520, k}, Shape{600, k}, Shape{1023, k},
                      Shape{2, 300, k}}) {
    size_t elems = 1;
    for (int d : shape) {
      elems *= static_cast<size_t>(d);
    }
    std::vector<float> x_values(elems);
    for (auto& v : x_values) {
      v = dist(gen);
    }
    array x(x_values.begin(), shape, bfloat16);
    eval({x, w_words, scales, biases});
    auto [two_pass, two_pass_kernel] = run(x, "0");
    auto [one_pass, one_pass_kernel] = run(x, "1");
    INFO("rows=" << elems / k << " n=" << n << " k=" << k);
    CHECK_NE(two_pass_kernel,
        static_cast<int64_t>(omarchy::ComputeKernel::QmmDirectQ4BF16));
    if (one_pass_kernel !=
        static_cast<int64_t>(omarchy::ComputeKernel::QmmDirectQ4BF16)) {
      MESSAGE("one-pass kernel not built (no bf16 cooperative-matrix shaders)");
      continue;
    }
    REQUIRE_EQ(one_pass.size(), two_pass.size());
    // Same bf16-rounded weights and the same f32 accumulation order (k
    // ascending, 8 at a time) as the dense kernel: bit-equal outputs.
    size_t unequal = 0;
    for (size_t i = 0; i < one_pass.size(); ++i) {
      unequal += one_pass[i] != two_pass[i];
    }
    std::cout << "[qmm-fused-q4] rows=" << elems / k << " unequal=" << unequal
              << "/" << one_pass.size() << "\n";
    CHECK_EQ(unequal, 0u);
  }
}

TEST_CASE("bf16 Q4 two-pass prefill: the part and row rules") {
  for (int round = 0; round < 2; ++round) {
    // Measured exceptions (G16S two-pass) and capability defaults
    // (DEC-17): an unlisted part that advertises a shape a
    // single-kernel coopmat qmm route emits prefers that route, so the
    // two-pass default is off for every f32-8x8x8 part - G17C, G16G
    // and G18G included - and only a part with no coopmat shape keeps
    // the two-pass default.
    CHECK(omarchy::qmm_bf16w_default_part(named_caps("Apple M4 Pro (G16S B1)")));
    CHECK_FALSE(omarchy::qmm_bf16w_default_part(named_caps("Apple M5 Max (G17C B1)")));
    CHECK_FALSE(omarchy::qmm_bf16w_default_part(named_caps("Apple M4 (G16G B1)")));
    CHECK_FALSE(omarchy::qmm_bf16w_default_part(named_caps("Apple M1 (G13G B1)")));
    CHECK_FALSE(omarchy::qmm_bf16w_default_part(named_caps("Apple M1 Max (G13C C0)")));
    CHECK_FALSE(omarchy::qmm_bf16w_default_part(named_caps("Apple M2 Max (G14C B1)")));
    CHECK_FALSE(omarchy::qmm_bf16w_default_part(named_caps("Apple M6 (G18G B1)")));
    omarchy::CapabilityReport bare;
    CHECK(omarchy::qmm_bf16w_default_part(bare));
  }
  // Batched-only bf16w admission (batch > 1): G16G routes batched
  // prefill through the two-pass path while B=1 keeps the coopmat
  // route - a blanket admission regressed B=1 pf2048 ~2x
  // (receipts/2026-12-12-w99-g16g-bf16w-batch4.md).
  CHECK(omarchy::qmm_bf16w_batch_part("Apple M4 (G16G B1)"));
  CHECK(omarchy::qmm_bf16w_batch_part("Apple M5 Pro (G17S B1)"));
  CHECK_FALSE(omarchy::qmm_bf16w_batch_part("Apple M4 Pro (G16S B1)"));
  CHECK_FALSE(omarchy::qmm_bf16w_batch_part("Apple M1 (G13G B1)"));
  CHECK_FALSE(omarchy::qmm_bf16w_batch_part("Apple M5 Max (G17C B1)"));
  CHECK_FALSE(omarchy::qmm_bf16w_rows_ok(511, 4096, 4096));
  CHECK(omarchy::qmm_bf16w_rows_ok(512, 4096, 4096));
  CHECK(omarchy::qmm_bf16w_rows_ok(512, 12288, 4096));
  CHECK(omarchy::qmm_bf16w_rows_ok(512, 16384, 4096));
  CHECK_FALSE(omarchy::qmm_bf16w_rows_ok(512, 16385, 4096));
  CHECK_FALSE(omarchy::qmm_bf16w_rows_ok(1023, 151936, 4096));
  CHECK(omarchy::qmm_bf16w_rows_ok(1024, 151936, 4096));
  CHECK_FALSE(omarchy::qmm_bf16w_rows_ok(
      512, std::numeric_limits<size_t>::max() / 2 + 1, 2));
}

// Small-M row padding: the rule (rows 9..255 go to the next fast row
// count; exact fast counts and everything outside stay), the part
// default and the env override, then on the device: the padded route's
// leading rows are bit-identical to the same product run unpadded on an
// x the caller padded itself, for row counts in each padding band.
TEST_CASE("bf16 Q4 small-M row padding: rule, default and padded rows") {
  CHECK_EQ(omarchy::qmm_pad_rows_for(true, 8), 0);
  CHECK_EQ(omarchy::qmm_pad_rows_for(true, 9), 16);
  CHECK_EQ(omarchy::qmm_pad_rows_for(true, 15), 16);
  CHECK_EQ(omarchy::qmm_pad_rows_for(true, 16), 0);
  CHECK_EQ(omarchy::qmm_pad_rows_for(true, 17), 32);
  CHECK_EQ(omarchy::qmm_pad_rows_for(true, 33), 64);
  CHECK_EQ(omarchy::qmm_pad_rows_for(true, 65), 96);
  CHECK_EQ(omarchy::qmm_pad_rows_for(true, 96), 0);
  CHECK_EQ(omarchy::qmm_pad_rows_for(true, 97), 128);
  CHECK_EQ(omarchy::qmm_pad_rows_for(true, 129), 192);
  CHECK_EQ(omarchy::qmm_pad_rows_for(true, 255), 256);
  CHECK_EQ(omarchy::qmm_pad_rows_for(true, 256), 0);
  CHECK_EQ(omarchy::qmm_pad_rows_for(true, 300), 0);
  CHECK_EQ(omarchy::qmm_pad_rows_for(false, 12), 0);
  constexpr auto flag = "MLX_OMARCHY_QMM_PAD_ROWS";
  unsetenv(flag);
  CHECK(omarchy::qmm_pad_rows_enabled("Apple M4 Pro (G16S B1)"));
  CHECK_FALSE(omarchy::qmm_pad_rows_enabled("Apple M1 Max (G13C C0)"));
  CHECK_FALSE(omarchy::qmm_pad_rows_enabled("NVIDIA GeForce RTX 4090"));
  setenv(flag, "0", 1);
  CHECK_FALSE(omarchy::qmm_pad_rows_enabled("Apple M4 Pro (G16S B1)"));
  setenv(flag, "1", 1);
  CHECK(omarchy::qmm_pad_rows_enabled("Apple M1 Max (G13C C0)"));

  if (compute_available()) {
    Stream stream = gpu_stream();
    constexpr int K = 1024;
    constexpr int N = 512;
    array w = astype(
        random::normal(Shape{N, K}, float32, std::nullopt, stream),
        bfloat16, stream);
    auto q = quantize(w, 64, 4, "affine", std::nullopt, stream);
    eval(q);
    for (int rows : {9, 24, 40, 80, 100, 160, 200}) {
      CAPTURE(rows);
      const int padded = omarchy::qmm_pad_rows_for(true, rows);
      REQUIRE_GT(padded, rows);
      array x = astype(
          random::normal(Shape{rows, K}, float32, std::nullopt, stream),
          bfloat16, stream);
      array x_padded = concatenate(
          {x, zeros(Shape{padded - rows, K}, bfloat16, stream)}, 0, stream);
      eval({x, x_padded});
      setenv(flag, "1", 1);
      array y = quantized_matmul(
          x, q[0], q[1], q[2], true, 64, 4, "affine", std::nullopt, stream);
      eval({y});
      setenv(flag, "0", 1);
      array y_ref = slice(
          quantized_matmul(
              x_padded, q[0], q[1], q[2], true, 64, 4, "affine", std::nullopt, stream),
          {0, 0}, {rows, N}, stream);
      eval({y_ref});
      synchronize(stream);
      CHECK_EQ(y.shape(), Shape{rows, N});
      CHECK(array_equal(y, y_ref, false, stream).item<bool>());
    }
  }
  unsetenv(flag);
}

// Dense bf16 small-M row padding (omarchy::matmul_pad_rows_for): a
// row-contiguous [m, K] lhs and 2..31 rows run the same dispatch at
// 32 rows and alias the leading rows back, so the result must equal a
// manually zero-padded product sliced to m rows, for both rhs
// orientations (NN: a contiguous [K, N] rhs; NT: a [N, K] rhs viewed
// transposed, where 2..8 rows keep the MatmulVecBatch kernels instead).
// Default-on only where measured: G16C (omarchy-mlx#1381) and G13C.
TEST_CASE("bf16 dense small-M row padding: rule, default and padded rows") {
  CHECK_EQ(omarchy::matmul_pad_rows_for(true, 0), 0);
  CHECK_EQ(omarchy::matmul_pad_rows_for(true, 1), 0);
  CHECK_EQ(omarchy::matmul_pad_rows_for(true, 2), 32);
  CHECK_EQ(omarchy::matmul_pad_rows_for(true, 8), 32);
  CHECK_EQ(omarchy::matmul_pad_rows_for(true, 31), 32);
  CHECK_EQ(omarchy::matmul_pad_rows_for(true, 32), 0);
  CHECK_EQ(omarchy::matmul_pad_rows_for(true, 40), 0);
  CHECK_EQ(omarchy::matmul_pad_rows_for(false, 12), 0);
  constexpr auto flag = "MLX_OMARCHY_MATMUL_PAD_ROWS";
  unsetenv(flag);
  CHECK(omarchy::matmul_pad_rows_enabled("Apple M4 Max (G16C B1)"));
  CHECK(omarchy::matmul_pad_rows_enabled("Apple M1 Max (G13C C0)"));
  CHECK_FALSE(omarchy::matmul_pad_rows_enabled("Apple M4 Pro (G16S B1)"));
  CHECK_FALSE(omarchy::matmul_pad_rows_enabled("NVIDIA GeForce RTX 4090"));
  setenv(flag, "0", 1);
  CHECK_FALSE(omarchy::matmul_pad_rows_enabled("Apple M4 Max (G16C B1)"));
  setenv(flag, "1", 1);
  CHECK(omarchy::matmul_pad_rows_enabled("Apple M4 Pro (G16S B1)"));

  if (compute_available()) {
    Stream stream = gpu_stream();
    constexpr int K = 1024;
    constexpr int N = 512;
    array w_nn = astype(
        random::normal(Shape{K, N}, float32, std::nullopt, stream),
        bfloat16, stream);
    array w_nt = astype(
        random::normal(Shape{N, K}, float32, std::nullopt, stream),
        bfloat16, stream);
    eval({w_nn, w_nt});
    array w_nt_view = transpose(w_nt, {1, 0}, stream);
    for (bool nt : {false, true}) {
      // A transposed rhs keeps MatmulVecBatch4/8 for 2..8 rows, so the
      // pad window only sees 9..31 in that orientation.
      for (int rows : nt ? std::vector{9, 24, 31} : std::vector{2, 9, 24, 31}) {
        CAPTURE(nt);
        CAPTURE(rows);
        const array& w = nt ? w_nt_view : w_nn;
        array x = astype(
            random::normal(Shape{rows, K}, float32, std::nullopt, stream),
            bfloat16, stream);
        array x_padded = concatenate(
            {x, zeros(Shape{32 - rows, K}, bfloat16, stream)}, 0, stream);
        eval({x, x_padded});
        setenv(flag, "1", 1);
        array y = matmul(x, w, stream);
        eval({y});
        setenv(flag, "0", 1);
        array y_ref = slice(
            matmul(x_padded, w, stream), {0, 0}, {rows, N}, stream);
        eval({y_ref});
        synchronize(stream);
        CHECK_EQ(y.shape(), Shape{rows, N});
        CHECK(array_equal(y, y_ref, false, stream).item<bool>());
      }
    }

    // pad_reaches_faster: padding only pays when the padded dims qualify
    // a route the small-M shape cannot reach. K=4097 fails every
    // k-multiple gate, so flag=1 must keep this product on the scalar
    // tile rather than paying a copy and temporaries for the same
    // kernel; the K=1024 NT product above qualifies the scalar-FMA (or
    // a coopmat route where advertised), so its dispatch ends off the
    // scalar tile.
    {
      constexpr int K2 = 4097;
      array w2 = astype(
          random::normal(Shape{K2, N}, float32, std::nullopt, stream),
          bfloat16, stream);
      array x2 = astype(
          random::normal(Shape{24, K2}, float32, std::nullopt, stream),
          bfloat16, stream);
      eval({w2, x2});
      setenv(flag, "1", 1);
      array y2 = matmul(x2, w2, stream);
      eval({y2});
      omarchy::get_command_encoder(stream).synchronize();
      const int64_t k_padded =
          omarchy::trace::counters().last_dispatched_kernel.load();
      unsetenv(flag);
      array y2_ref = matmul(x2, w2, stream);
      eval({y2_ref});
      omarchy::get_command_encoder(stream).synchronize();
      CHECK_EQ(k_padded,
               omarchy::trace::counters().last_dispatched_kernel.load());
      synchronize(stream);
      CHECK(array_equal(y2, y2_ref, false, stream).item<bool>());

      array x3 = astype(
          random::normal(Shape{24, K}, float32, std::nullopt, stream),
          bfloat16, stream);
      eval({x3});
      setenv(flag, "1", 1);
      array y3 = matmul(x3, w_nt_view, stream);
      eval({y3});
      omarchy::get_command_encoder(stream).synchronize();
      CHECK_NE(omarchy::trace::counters().last_dispatched_kernel.load(),
               static_cast<int64_t>(omarchy::ComputeKernel::MatmulBF16));
      unsetenv(flag);
    }
  }
  unsetenv(flag);
}

TEST_CASE(
    "exact-row MatmulVecBatch{1..8}BF16 parity and M=1 non-128K fallback") {
  if (!gpu::is_available()) {
    skip("GPU not available");
    return;
  }
  Stream stream = default_stream(Device::gpu);
  Stream cpu = default_stream(Device::cpu);
  auto& encoder = omarchy::get_command_encoder(stream);
  const auto& caps = encoder.device().capabilities();
  if (!caps.storage_buffer_16bit_access || !caps.shader_int16) {
    skip("bf16 storage/int16 unavailable");
    return;
  }
  const bool sg32_ok =
      (caps.subgroup_size == 32u ||
       caps.subgroup_size_32_admitted_max_wg >= 256u) &&
      (caps.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0u &&
      caps.max_compute_work_group_invocations >= 256u &&
      caps.max_compute_work_group_size[0] >= 256u;

  const omarchy::ComputeKernel expected_kernels[8] = {
      omarchy::ComputeKernel::MatmulVecBatch1BF16,
      omarchy::ComputeKernel::MatmulVecBatch2BF16,
      omarchy::ComputeKernel::MatmulVecBatch3BF16,
      omarchy::ComputeKernel::MatmulVecBatch4BF16,
      omarchy::ComputeKernel::MatmulVecBatch5BF16,
      omarchy::ComputeKernel::MatmulVecBatch6BF16,
      omarchy::ComputeKernel::MatmulVecBatch7BF16,
      omarchy::ComputeKernel::MatmulVecBatch8BF16,
  };

  struct CaseSpec {
    int batch;
    int K;
    int N;
    bool m1_uses_batch1;
  };
  const std::vector<CaseSpec> specs = {
      {1, 192, 65, true},   // K % 128 != 0 and odd N -> M=1 takes Batch1BF16
      {1, 256, 65, true},   // K % 128 == 0 but N % 4 != 0 -> M=1 takes Batch1BF16
      {1, 256, 128, false}, // K % 128 == 0 and N % 4 == 0 -> M=1 keeps MatmulVecBF16
      {3, 128, 72, false},  // 3D batched NT across M=1..8
  };

  unsetenv("MLX_OMARCHY_MATMUL_VEC_BATCH");
  unsetenv("MLX_OMARCHY_MATMUL_VEC_BF16_M1");

  for (const auto& sp : specs) {
    Shape w_shape = sp.batch == 1 ? Shape{sp.N, sp.K} : Shape{sp.batch, sp.N, sp.K};
    array w_raw = astype(
        random::normal(w_shape, float32, std::nullopt, stream) * 0.25f,
        bfloat16,
        stream);
    eval({w_raw});
    array w_t = sp.batch == 1 ? transpose(w_raw, {1, 0}, stream)
                              : transpose(w_raw, {0, 2, 1}, stream);

    Shape x_full_shape =
        sp.batch == 1 ? Shape{8, sp.K} : Shape{sp.batch, 8, sp.K};
    array x_full = astype(
        random::normal(x_full_shape, float32, std::nullopt, stream) * 0.25f,
        bfloat16,
        stream);
    eval({x_full});

    // Compute per-row M=1 outputs on GPU to verify 0-ULP per-row bit identity
    // across M=2..8 when Batch1BF16 / VecBF16 runs.
    std::vector<array> row_refs;
    row_refs.reserve(8);
    for (int r = 0; r < 8; ++r) {
      array xr = sp.batch == 1
          ? slice(x_full, {r, 0}, {r + 1, sp.K}, stream)
          : slice(x_full, {0, r, 0}, {sp.batch, r + 1, sp.K}, stream);
      array yr = matmul(xr, w_t, stream);
      eval({yr});
      row_refs.push_back(yr);
    }

    for (int M = 1; M <= 8; ++M) {
      CAPTURE(sp.batch);
      CAPTURE(sp.K);
      CAPTURE(sp.N);
      CAPTURE(M);
      array x = sp.batch == 1
          ? slice(x_full, {0, 0}, {M, sp.K}, stream)
          : slice(x_full, {0, 0, 0}, {sp.batch, M, sp.K}, stream);
      array y_fast = matmul(x, w_t, stream);
      eval({y_fast});
      encoder.synchronize();
      const int64_t k_fast =
          omarchy::trace::counters().last_dispatched_kernel.load();

      if (sg32_ok) {
        if (M >= 2 || sp.m1_uses_batch1) {
          CHECK_EQ(k_fast, static_cast<int64_t>(expected_kernels[M - 1]));
        } else {
          CHECK_EQ(k_fast, static_cast<int64_t>(omarchy::ComputeKernel::MatmulVecBF16));
        }
      }

      // Baseline with kill switch disabled must match closely.
      setenv("MLX_OMARCHY_MATMUL_VEC_BATCH", "0", 1);
      array y_base = matmul(x, w_t, stream);
      eval({y_base});
      encoder.synchronize();
      const int64_t k_base =
          omarchy::trace::counters().last_dispatched_kernel.load();
      unsetenv("MLX_OMARCHY_MATMUL_VEC_BATCH");
      if (sg32_ok && (M >= 2 || sp.m1_uses_batch1)) {
        CHECK_NE(k_base, static_cast<int64_t>(expected_kernels[M - 1]));
      }

      // Check M=1 kill switch specifically on non-128K / odd-N shapes.
      if (M == 1 && sp.m1_uses_batch1) {
        setenv("MLX_OMARCHY_MATMUL_VEC_BF16_M1", "0", 1);
        array y_m1_off = matmul(x, w_t, stream);
        eval({y_m1_off});
        encoder.synchronize();
        const int64_t k_m1_off =
            omarchy::trace::counters().last_dispatched_kernel.load();
        unsetenv("MLX_OMARCHY_MATMUL_VEC_BF16_M1");
        if (sg32_ok) {
          CHECK_NE(
              k_m1_off,
              static_cast<int64_t>(omarchy::ComputeKernel::MatmulVecBatch1BF16));
        }
        array diff_m1 = astype(y_fast, float32, cpu) - astype(y_m1_off, float32, cpu);
        eval({diff_m1});
        const float max_err_m1 = max(abs(diff_m1, cpu), cpu).item<float>();
        CHECK(max_err_m1 <= 0.05f);
      }

      array y_fast_f32 = astype(y_fast, float32, cpu);
      array y_base_f32 = astype(y_base, float32, cpu);
      eval({y_fast_f32, y_base_f32});
      const float max_err =
          max(abs(y_fast_f32 - y_base_f32, cpu), cpu).item<float>();
      CHECK(max_err <= 0.05f);

      if (sg32_ok && M >= 2) {
        // Exact 0-ULP per-row bit identity against M=1 row results.
        for (int r = 0; r < M; ++r) {
          array fast_row = sp.batch == 1
              ? slice(y_fast, {r, 0}, {r + 1, sp.N}, stream)
              : slice(y_fast, {0, r, 0}, {sp.batch, r + 1, sp.N}, stream);
          eval({fast_row});
          CHECK(array_equal(fast_row, row_refs[r], false, cpu).item<bool>());
        }
      }
    }
  }
}

// The Intel-shaped bf16 coopmat QMM prefill (QmmPrefillIntelBF16) is
// default-on only for the Intel Arc parts it was measured on: Apple
// and NVIDIA names keep the shipped default, so their dispatch paths
// are unchanged; env=0 switches the route off, env=1 opts an
// unmeasured part in. The kernel's shape/subgroup gate stays the real
// dispatch bound regardless of the default.
TEST_CASE("intel QMM prefill: the part and env rules") {
  constexpr auto flag = "MLX_OMARCHY_QMM_INTEL";
  const char* old_flag = std::getenv(flag);
  const auto saved_flag =
      old_flag ? std::optional<std::string>(old_flag) : std::nullopt;
  unsetenv(flag);
  CHECK(omarchy::qmm_intel_default_part(
      "Intel(R) Arc(tm) Pro B60 Graphics (BMG G21)"));
  CHECK(omarchy::qmm_intel_default_part(
      "Intel(R) Arc(tm) A770 Graphics (DG2)"));
  CHECK(omarchy::qmm_intel_default_part("Apple M4 Pro (G16S B1)"));
  CHECK(omarchy::qmm_intel_default_part("Apple M5 Max (G17C B1)"));
  CHECK(omarchy::qmm_intel_default_part("Apple M2 Max (G14C B1)"));
  CHECK(omarchy::qmm_intel_default_part("Apple M1 (G13G B1)"));
  CHECK(omarchy::qmm_intel_default_part("Apple M6 (G18G B1)"));
  CHECK(omarchy::qmm_intel_default_part(
      "NVIDIA GeForce RTX 5060 Ti"));
  CHECK(omarchy::qmm_intel_default_part("NVIDIA GeForce RTX 4090"));
  CHECK(omarchy::qmm_intel_default_part(""));
  setenv(flag, "0", 1);
  CHECK_FALSE(omarchy::qmm_intel_default_part(
      "Intel(R) Arc(tm) Pro B60 Graphics (BMG G21)"));
  setenv(flag, "1", 1);
  CHECK(omarchy::qmm_intel_default_part("Apple M4 Pro (G16S B1)"));
  if (saved_flag) {
    setenv(flag, saved_flag->c_str(), 1);
  } else {
    unsetenv(flag);
  }
}

TEST_CASE("Intel FP16 QMM reuses weights for whole 32-row tiles on Arc Pro B60") {
  omarchy::CapabilityReport caps;
  caps.vendor_id = 0x8086u;
  caps.device_id = 0xe211u;
  caps.driver_id = VK_DRIVER_ID_INTEL_OPEN_SOURCE_MESA;
  CHECK(omarchy::qmm_intel_f16_tile_rows(caps, 32) == 16);
  CHECK(omarchy::qmm_intel_f16_tile_rows(caps, 48) == 16);
  CHECK(omarchy::qmm_intel_f16_tile_rows(caps, 64) == 32);
  CHECK(omarchy::qmm_intel_f16_tile_rows(caps, 80) == 16);
  CHECK(omarchy::qmm_intel_f16_tile_rows(caps, 96) == 32);
  caps.device_id = 0x56a0u;
  CHECK(omarchy::qmm_intel_f16_tile_rows(caps, 64) == 16);
  caps.device_id = 0xe211u;
  caps.driver_id = VK_DRIVER_ID_INTEL_PROPRIETARY_WINDOWS;
  CHECK(omarchy::qmm_intel_f16_tile_rows(caps, 64) == 16);
  caps.driver_id = VK_DRIVER_ID_INTEL_OPEN_SOURCE_MESA;
  caps.vendor_id = 0x1002u;
  CHECK(omarchy::qmm_intel_f16_tile_rows(caps, 64) == 16);
}

// MLX_OMARCHY_QMM_BF16W=1 on a cooperative-matrix device: a bf16 4-bit
// group-64 transposed product with enough rows is the affine Dequant kernel
// to bf16 followed by the dense bf16 matmul, so it must equal that
// composition bit for bit and end on MatmulBF16Coopmat. The weight is
// rounded to bf16 once, so the error against the host reference may grow by
// one bf16 step of the weight; 0 keeps the single-kernel route, and a short
// pass under the row rule keeps it with the flag set.
TEST_CASE("bf16 Q4 two-pass prefill equals the dequantize and dense matmul composition") {
  EnvGuard fused_guard("MLX_OMARCHY_QMM_FUSED_Q4");
  setenv("MLX_OMARCHY_QMM_FUSED_Q4", "0", 1);  // the two-pass route itself
  // The [N, K] two-pass route; the K x N layout has its own case.
  EnvGuard kn_guard("MLX_OMARCHY_QMM_BF16W_KN");
  setenv("MLX_OMARCHY_QMM_BF16W_KN", "0", 1);
  if (!compute_available()) {
    return;
  }
  const auto& caps = omarchy::device(0).capabilities();
  const bool coopmat_reachable = caps.cooperative_matrix_f32_8 &&
      caps.subgroup_size == 32 && !omarchy::env_flag("MLX_OMARCHY_NO_COOPMAT") &&
      (32u * 16u + 16u * 32u) * sizeof(float) <=
          caps.max_compute_shared_memory_size;
  std::cout << "[provenance] device=" << caps.device_name
            << " coopmat_reachable=" << (coopmat_reachable ? 1 : 0) << "\n";
  if (!coopmat_reachable) {
    skip("the two-pass route needs the cooperative-matrix qmm route");
    return;
  }
  unsetenv("MLX_OMARCHY_QMM_TILE");
  unsetenv("MLX_OMARCHY_QMM_TILE_RB");
  Stream stream = gpu_stream();
  const int group_size = 64, bits = 4, k = 256, n = 640;
  std::mt19937 gen(20261115);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
  std::vector<float> matrix(static_cast<size_t>(n) * k);
  for (auto& v : matrix) {
    v = dist(gen);
  }
  HostQuantizedWeights host =
      host_affine_quantize(matrix, n, k, group_size, bits);
  HostQuantizedWeights rounded = host;
  rounded.scales = round_trip(stream, host.scales, bfloat16);
  rounded.biases = round_trip(stream, host.biases, bfloat16);
  array w_words(host.words.begin(), Shape{n, k * bits / 32}, uint32);
  array scales(rounded.scales.begin(), Shape{n, k / group_size}, bfloat16);
  array biases(rounded.biases.begin(), Shape{n, k / group_size}, bfloat16);
  auto run = [&](const array& x, const char* flag) {
    if (flag) {
      setenv("MLX_OMARCHY_QMM_BF16W", flag, 1);
    } else {
      unsetenv("MLX_OMARCHY_QMM_BF16W");
    }
    array out = quantized_matmul(
        x, w_words, scales, biases, true, group_size, bits, "affine", std::nullopt, stream);
    out.eval();
    omarchy::get_command_encoder(stream).synchronize();
    const int64_t dispatched =
        omarchy::trace::counters().last_dispatched_kernel.load();
    const auto error = evaluation_error(out);
    REQUIRE_MESSAGE(error.empty(), error);
    return std::pair{readback_f32(stream, out), dispatched};
  };
  for (int m : {300, 1024}) {
    std::vector<float> x_values(static_cast<size_t>(m) * k);
    for (auto& v : x_values) {
      v = dist(gen);
    }
    std::vector<float> x_rt = round_trip(stream, x_values, bfloat16);
    std::vector<float> expected =
        host_quantized_matmul(rounded, x_rt, m, n, k, group_size, bits);
    array x(x_rt.begin(), Shape{1, m, k}, bfloat16);
    eval({x, w_words, scales, biases});
    omarchy::get_command_encoder(stream).synchronize();
    auto [single, single_kernel] = run(x, "0");
    auto [forced, forced_kernel] = run(x, "1");
    INFO("m=" << m << " n=" << n << " k=" << k);
    REQUIRE_EQ(single.size(), expected.size());
    REQUIRE_EQ(forced.size(), expected.size());
    if (m < 512) {
      CHECK_NE(forced_kernel, dense_bf16_nt_kernel());
      CHECK(forced == single);
      continue;
    }
    CHECK_EQ(forced_kernel, dense_bf16_nt_kernel());
    unsetenv("MLX_OMARCHY_QMM_BF16W");
    array deq = dequantize(
        w_words, scales, biases, group_size, bits, "affine", std::nullopt,
        std::nullopt, stream);
    array composed = matmul(x, transpose(deq, {1, 0}, stream), stream);
    composed.eval();
    omarchy::get_command_encoder(stream).synchronize();
    std::vector<float> reference = readback_f32(stream, composed);
    REQUIRE_EQ(reference.size(), forced.size());
    CHECK(forced == reference);
    double x_max = 0.0, w_max = 0.0, o_max = 1.0;
    for (float v : x_rt) {
      x_max = std::max(x_max, std::fabs(static_cast<double>(v)));
    }
    for (int i = 0; i < n; ++i) {
      for (int g = 0; g < k / group_size; ++g) {
        const double s = rounded.scales[i * (k / group_size) + g];
        const double b = rounded.biases[i * (k / group_size) + g];
        w_max = std::max({w_max, std::fabs(b), std::fabs(b + 15.0 * s)});
      }
    }
    for (double v : expected) {
      o_max = std::max(o_max, std::fabs(v));
    }
    const double bound = k * x_max * w_max * std::ldexp(1.0, -9) +
        (3.0 * k + 1.0) * 2.0 * o_max * std::ldexp(1.0, -23) +
        2.0 * o_max * std::ldexp(1.0, -8);
    double diff_forced = 0.0, diff_single = 0.0;
    for (size_t i = 0; i < expected.size(); ++i) {
      diff_forced = std::max(
          diff_forced, std::fabs(static_cast<double>(forced[i]) - expected[i]));
      diff_single = std::max(
          diff_single, std::fabs(static_cast<double>(single[i]) - expected[i]));
    }
    std::cout << "[qmm-bf16w] m=" << m << " two-pass max_diff=" << diff_forced
              << " single-kernel max_diff=" << diff_single
              << " bound=" << bound << "\n";
    CHECK(diff_forced <= bound);
  }
  unsetenv("MLX_OMARCHY_QMM_BF16W");
}

TEST_CASE("bf16 Q4 two-pass prefill rank-2 x and batched x match composition") {
  EnvGuard fused_guard("MLX_OMARCHY_QMM_FUSED_Q4");
  setenv("MLX_OMARCHY_QMM_FUSED_Q4", "0", 1);  // the two-pass route itself
  // The [N, K] two-pass route; the K x N layout has its own case.
  EnvGuard kn_guard("MLX_OMARCHY_QMM_BF16W_KN");
  setenv("MLX_OMARCHY_QMM_BF16W_KN", "0", 1);
  if (!compute_available()) {
    return;
  }
  const auto& caps = omarchy::device(0).capabilities();
  const bool coopmat_reachable = caps.cooperative_matrix_f32_8 &&
      caps.subgroup_size == 32 && !omarchy::env_flag("MLX_OMARCHY_NO_COOPMAT") &&
      (32u * 16u + 16u * 32u) * sizeof(float) <=
          caps.max_compute_shared_memory_size;
  if (!coopmat_reachable) {
    skip("the two-pass route needs the cooperative-matrix qmm route");
    return;
  }
  Stream stream = gpu_stream();
  const int group_size = 64, bits = 4, k = 256, n = 640, m = 1024;
  std::mt19937 gen(20261118);
  std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
  std::vector<float> matrix(static_cast<size_t>(n) * k, 0.125f);
  HostQuantizedWeights rounded =
      host_affine_quantize(matrix, n, k, group_size, bits);
  rounded.scales = round_trip(stream, rounded.scales, bfloat16);
  rounded.biases = round_trip(stream, rounded.biases, bfloat16);
  array w_words(rounded.words.begin(), Shape{n, k * bits / 32}, uint32);
  array scales(rounded.scales.begin(), Shape{n, k / group_size}, bfloat16);
  array biases(rounded.biases.begin(), Shape{n, k / group_size}, bfloat16);
  std::vector<float> x_values(static_cast<size_t>(2) * m * k);
  for (auto& v : x_values) {
    v = dist(gen);
  }
  std::vector<float> x_rt = round_trip(stream, x_values, bfloat16);
  auto run_forced = [&](const array& x) {
    setenv("MLX_OMARCHY_QMM_BF16W", "1", 1);
    array out = quantized_matmul(
        x, w_words, scales, biases, true, group_size, bits, "affine", std::nullopt, stream);
    out.eval();
    omarchy::get_command_encoder(stream).synchronize();
    REQUIRE_MESSAGE(evaluation_error(out).empty(), evaluation_error(out));
    return readback_f32(stream, out);
  };
  // The route's dense leg picks per the part's direct/coopmat tables, so
  // the bit-exact contract is the same dequantize-then-matmul composition
  // run on-device; the host f64 chain is checked against the analytic
  // bound like the single-kernel case above instead of bit equality.
  array deq = dequantize(
      w_words, scales, biases, group_size, bits, "affine", std::nullopt,
      std::nullopt, stream);
  auto composed_ref = [&](const array& x) {
    array composed = matmul(x, transpose(deq, {1, 0}, stream), stream);
    composed.eval();
    omarchy::get_command_encoder(stream).synchronize();
    return readback_f32(stream, composed);
  };
  double x_max = 0.0, w_max = 1.0;
  for (float v : x_rt) {
    x_max = std::max(x_max, std::fabs(static_cast<double>(v)));
  }
  for (int i = 0; i < n; ++i) {
    for (int g = 0; g < k / group_size; ++g) {
      const double s = rounded.scales[i * (k / group_size) + g];
      const double b = rounded.biases[i * (k / group_size) + g];
      w_max = std::max({w_max, std::fabs(b), std::fabs(b + 15.0 * s)});
    }
  }
  auto host_check = [&](const std::vector<float>& forced,
                        const std::vector<float>& expected) {
    double o_max = 1.0, diff = 0.0;
    for (double v : expected) {
      o_max = std::max(o_max, std::fabs(v));
    }
    for (size_t i = 0; i < expected.size(); ++i) {
      diff = std::max(
          diff, std::fabs(static_cast<double>(forced[i]) - expected[i]));
    }
    const double bound = k * x_max * w_max * std::ldexp(1.0, -9) +
        (3.0 * k + 1.0) * 2.0 * o_max * std::ldexp(1.0, -23) +
        2.0 * o_max * std::ldexp(1.0, -8);
    CHECK(diff <= bound);
  };
  {
    std::vector<float> row_x(x_rt.begin(), x_rt.begin() + static_cast<size_t>(m) * k);
    array x(row_x.begin(), Shape{m, k}, bfloat16);
    eval({x, w_words, scales, biases});
    std::vector<float> expected =
        host_quantized_matmul(rounded, row_x, m, n, k, group_size, bits);
    std::vector<float> forced = run_forced(x);
    REQUIRE_EQ(forced.size(), expected.size());
    std::vector<float> reference = composed_ref(x);
    REQUIRE_EQ(reference.size(), forced.size());
    CHECK(forced == reference);
    host_check(forced, expected);
  }
  {
    array x(x_rt.begin(), Shape{2, m, k}, bfloat16);
    eval({x, w_words, scales, biases});
    std::vector<float> forced = run_forced(x);
    REQUIRE_EQ(forced.size(), static_cast<size_t>(2) * m * n);
    std::vector<float> reference = composed_ref(x);
    REQUIRE_EQ(reference.size(), forced.size());
    for (int b = 0; b < 2; ++b) {
      std::vector<float> row_x(
          x_rt.begin() + static_cast<size_t>(b) * m * k,
          x_rt.begin() + static_cast<size_t>(b + 1) * m * k);
      std::vector<float> expected =
          host_quantized_matmul(rounded, row_x, m, n, k, group_size, bits);
      for (size_t i = 0; i < expected.size(); ++i) {
        INFO("batch " << b << " idx " << i);
        CHECK(
            forced[static_cast<size_t>(b) * m * n + i] ==
            reference[static_cast<size_t>(b) * m * n + i]);
      }
      std::vector<float> forced_b(
          forced.begin() + static_cast<size_t>(b) * m * n,
          forced.begin() + static_cast<size_t>(b + 1) * m * n);
      host_check(forced_b, expected);
    }
  }
  unsetenv("MLX_OMARCHY_QMM_BF16W");
}

TEST_CASE("bf16 Q4 two-pass prefill: K x N weight layout equals the N x K route") {
  if (!compute_available()) {
    return;
  }
  const auto& caps = omarchy::device(0).capabilities();
  const bool coopmat_reachable = caps.cooperative_matrix_f32_8 &&
      caps.subgroup_size == 32 && !omarchy::env_flag("MLX_OMARCHY_NO_COOPMAT") &&
      (32u * 16u + 16u * 32u) * sizeof(float) <=
          caps.max_compute_shared_memory_size;
  if (!coopmat_reachable) {
    skip("the two-pass route needs the cooperative-matrix qmm route");
    return;
  }
  EnvGuard fused_guard("MLX_OMARCHY_QMM_FUSED_Q4");
  unsetenv("MLX_OMARCHY_QMM_FUSED_Q4");
  EnvGuard kn_guard("MLX_OMARCHY_QMM_BF16W_KN");
  EnvGuard bf16w_guard("MLX_OMARCHY_QMM_BF16W");
  setenv("MLX_OMARCHY_QMM_BF16W", "1", 1);
  Stream stream = gpu_stream();
  const int group_size = 64, bits = 4, k = 384, n = 640;
  std::mt19937 gen(20261204);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
  std::vector<float> matrix(static_cast<size_t>(n) * k);
  for (auto& v : matrix) {
    v = dist(gen);
  }
  HostQuantizedWeights host =
      host_affine_quantize(matrix, n, k, group_size, bits);
  host.scales = round_trip(stream, host.scales, bfloat16);
  host.biases = round_trip(stream, host.biases, bfloat16);
  array w_words(host.words.begin(), Shape{n, k * bits / 32}, uint32);
  array scales(host.scales.begin(), Shape{n, k / group_size}, bfloat16);
  array biases(host.biases.begin(), Shape{n, k / group_size}, bfloat16);
  // The dense kernel a row-major [K, N] bf16 right operand dispatches.
  array deq = dequantize(w_words, scales, biases, group_size, bits, "affine",
      std::nullopt, std::nullopt, stream);
  array deq_kn = contiguous(transpose(deq, {1, 0}, stream), false, stream);
  eval({w_words, scales, biases, deq_kn});
  auto run = [&](const array& x, const char* kn) {
    setenv("MLX_OMARCHY_QMM_BF16W_KN", kn, 1);
    array out = quantized_matmul(
        x, w_words, scales, biases, true, group_size, bits, "affine", std::nullopt, stream);
    out.eval();
    omarchy::get_command_encoder(stream).synchronize();
    const int64_t dispatched =
        omarchy::trace::counters().last_dispatched_kernel.load();
    REQUIRE_MESSAGE(evaluation_error(out).empty(), evaluation_error(out));
    return std::pair{readback_f32(stream, out), dispatched};
  };
  // 1024 and 600 rows of a rank-3 x, a rank-2 x, and a batched {2, 520} x.
  for (Shape shape : {Shape{1, 1024, k}, Shape{1, 600, k}, Shape{700, k},
                      Shape{2, 520, k}}) {
    size_t elems = 1;
    for (int d : shape) {
      elems *= static_cast<size_t>(d);
    }
    std::vector<float> xv(elems);
    for (auto& v : xv) {
      v = dist(gen);
    }
    array x(xv.begin(), shape, bfloat16);
    eval(x);
    array ref = matmul(x, deq_kn, stream);
    ref.eval();
    omarchy::get_command_encoder(stream).synchronize();
    const int64_t nn_kernel =
        omarchy::trace::counters().last_dispatched_kernel.load();
    std::vector<float> reference = readback_f32(stream, ref);
    INFO("rank " << shape.size() << " rows " << shape[shape.size() - 2]);
    auto [nk, nk_kernel] = run(x, "0");
    auto [kn, kn_kernel] = run(x, "1");
    CHECK_EQ(nk_kernel, dense_bf16_nt_kernel());
    CHECK_EQ(kn_kernel, nn_kernel);
    REQUIRE_EQ(kn.size(), nk.size());
    CHECK(kn == reference);
    CHECK(kn == nk);
  }
}

TEST_CASE("bf16 Q4 two-pass encoder scratch is n by k bf16 on forced route") {
  EnvGuard fused_guard("MLX_OMARCHY_QMM_FUSED_Q4");
  setenv("MLX_OMARCHY_QMM_FUSED_Q4", "0", 1);  // the two-pass route itself
  // The [N, K] two-pass route; the K x N layout has its own case.
  EnvGuard kn_guard("MLX_OMARCHY_QMM_BF16W_KN");
  setenv("MLX_OMARCHY_QMM_BF16W_KN", "0", 1);
  const int n = 4096;
  const int k = 4096;
  const int m = 1024;
  const size_t scratch_bytes = static_cast<size_t>(n) * k * 2;
  CHECK(omarchy::qmm_bf16w_rows_ok(m, static_cast<size_t>(n), static_cast<size_t>(k)));
  std::cout << "[qmm-bf16w-scratch] n=" << n << " k=" << k
            << " m=" << m << " encoder_bf16_bytes=" << scratch_bytes
            << " (M4 Pro vocabulary head 151936x4096 would be about "
            << (static_cast<size_t>(151936) * 4096 * 2) << " bytes on his machine only)"
            << "\n";
  if (!compute_available()) {
    return;
  }
  const auto& caps = omarchy::device(0).capabilities();
  const bool coopmat_reachable = caps.cooperative_matrix_f32_8 &&
      caps.subgroup_size == 32 && !omarchy::env_flag("MLX_OMARCHY_NO_COOPMAT") &&
      (32u * 16u + 16u * 32u) * sizeof(float) <=
          caps.max_compute_shared_memory_size;
  if (!coopmat_reachable) {
    return;
  }
  Stream stream = gpu_stream();
  const int group_size = 64, bits = 4;
  std::vector<float> matrix(static_cast<size_t>(n) * k, 0.0625f);
  HostQuantizedWeights rounded =
      host_affine_quantize(matrix, n, k, group_size, bits);
  rounded.scales = round_trip(stream, rounded.scales, bfloat16);
  rounded.biases = round_trip(stream, rounded.biases, bfloat16);
  array w_words(rounded.words.begin(), Shape{n, k * bits / 32}, uint32);
  array scales(rounded.scales.begin(), Shape{n, k / group_size}, bfloat16);
  array biases(rounded.biases.begin(), Shape{n, k / group_size}, bfloat16);
  std::vector<float> x_values(static_cast<size_t>(m) * k, 0.03125f);
  x_values = round_trip(stream, x_values, bfloat16);
  array x(x_values.begin(), Shape{1, m, k}, bfloat16);
  setenv("MLX_OMARCHY_QMM_BF16W", "1", 1);
  array out = quantized_matmul(
      x, w_words, scales, biases, true, group_size, bits, "affine", std::nullopt, stream);
  out.eval();
  omarchy::get_command_encoder(stream).synchronize();
  REQUIRE_MESSAGE(evaluation_error(out).empty(), evaluation_error(out));
  const int64_t forced_kernel =
      omarchy::trace::counters().last_dispatched_kernel.load();
  unsetenv("MLX_OMARCHY_QMM_BF16W");
  // The forced route's dense leg is a plain bf16 [N, K]-operand product;
  // pin it against the same product through public matmul rather than a
  // kernel constant (the direct/coopmat tables re-pick per part).
  array deq = dequantize(
      w_words, scales, biases, group_size, bits, "affine", std::nullopt,
      std::nullopt, stream);
  array nt_ref = matmul(x, transpose(deq, {1, 0}, stream), stream);
  nt_ref.eval();
  omarchy::get_command_encoder(stream).synchronize();
  CHECK_EQ(
      forced_kernel,
      omarchy::trace::counters().last_dispatched_kernel.load());
}

TEST_CASE("small-row qmm matches per-row single-row dispatch bit for bit") {
  if (!compute_available()) {
    return;
  }
  const auto& caps = omarchy::device(0).capabilities();
  bool sg32 = caps.subgroup_size == 32u &&
      (caps.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0u;
  if (!sg32) {
    skip("small-row route needs subgroup_size==32+ARITHMETIC.");
    return;
  }
  Stream stream = gpu_stream();
  // The weights quantize mirrors the mlx pipeline's CPU stream when that
  // backend exists; a no_cpu build has no cpu stream to take, and
  // default_stream(Device::cpu) throws vector::_M_range_check there, so
  // the compute stream stands in. Either way the per-row comparison below
  // only contrasts the two GPU dispatch paths.
  const Stream wq = cpu::is_available() ? default_stream(Device::cpu) : stream;
  std::mt19937 rng(892);
  std::uniform_real_distribution<float> frac(-1.0f, 1.0f);
  for (int m : {2, 3, 4}) {
    // K stays a multiple of 64 (quantize requirement) and of 8 (row-base
    // alignment); 320 takes the hashed-word path, 2048 the wide path.
    for (int k : {320, 2048}) {
      for (int n : {513, 5120}) {
        // Random bf16 activation and fp weights; quantize the weights on
        // the CPU stream exactly as the mlx pipeline does.
        std::vector<float> x_values(static_cast<size_t>(m) * k);
        for (float& v : x_values) {
          v = frac(rng);
        }
        std::vector<float> matrix(static_cast<size_t>(n) * k);
        for (float& v : matrix) {
          v = frac(rng);
        }
        array x = astype(
            array(x_values.begin(), Shape{m, k}, float32), bfloat16, stream);
        array w_fp = array(matrix.begin(), Shape{n, k}, float32);
        auto parts = quantize(w_fp, 64, 4, "affine", std::nullopt, wq);
        array scales = astype(parts[1], bfloat16, stream);
        array biases = astype(parts[2], bfloat16, stream);
        eval(x, parts[0], scales, biases);
        // Reference: one single-row dispatch per row (the m == 1 GEMV
        // path), gathered on the host.
        std::vector<float> want(static_cast<size_t>(m) * n);
        for (int r = 0; r < m; ++r) {
          array xr = slice(x, {r, 0}, Shape{r + 1, k}, Shape{1, 1}, stream);
          array out_r = quantized_matmul(
              xr, parts[0], scales, biases, true, 64, 4, "affine", std::nullopt, stream);
          std::vector<float> row =
              readback_f32(stream, astype(out_r, float32, stream));
          REQUIRE(row.size() == static_cast<size_t>(n));
          std::memcpy(
              want.data() + static_cast<size_t>(r) * n,
              row.data(),
              static_cast<size_t>(n) * sizeof(float));
        }
        // Default dispatch: the short-pass batch-shared GEMV
        // (MLX_OMARCHY_QMV_SMALL_T, default cap 8 on every part) claims
        // batch-1 [T, K] calls ahead of the Rows8 route; its per-row
        // output is bit-identical by construction.
        array out_def = quantized_matmul(
            x, parts[0], scales, biases, true, 64, 4, "affine", std::nullopt, stream);
        REQUIRE(evaluation_error(out_def).empty());
        const int64_t kernel_def =
            omarchy::trace::counters().last_dispatched_kernel.load();
        CHECK(
            kernel_def !=
            static_cast<int64_t>(
                omarchy::ComputeKernel::QmmVecQ4WordSubgroupRows8BF16));
        std::vector<float> got_def =
            readback_f32(stream, astype(out_def, float32, stream));
        REQUIRE(got_def.size() == want.size());
        for (size_t i = 0; i < got_def.size(); ++i) {
          INFO(
              "m " << m << " k " << k << " n " << n << " output " << i
                   << " want " << want[i] << " got " << got_def[i]);
          CHECK(got_def[i] == want[i]);
        }
        // Candidate: one [m, K] dispatch through the small-row route.
        // QMV_SMALL_T=0 keeps the newer short-pass route out so Rows8 is
        // what actually dispatches; QMM_MMA_ROWS is unset for the same
        // reason.
        setenv("MLX_OMARCHY_QMV_SMALL_T", "0", 1);
        unsetenv("MLX_OMARCHY_QMM_MMA_ROWS");
        setenv("MLX_OMARCHY_QMM_ROWS", "1", 1);
        array out = quantized_matmul(
            x, parts[0], scales, biases, true, 64, 4, "affine", std::nullopt, stream);
        REQUIRE(evaluation_error(out).empty());
        const int64_t kernel =
            omarchy::trace::counters().last_dispatched_kernel.load();
        unsetenv("MLX_OMARCHY_QMM_ROWS");
        CHECK(
            kernel ==
            static_cast<int64_t>(
                omarchy::ComputeKernel::QmmVecQ4WordSubgroupRows8BF16));
        std::vector<float> got =
            readback_f32(stream, astype(out, float32, stream));
        REQUIRE(got.size() == want.size());
        for (size_t i = 0; i < got.size(); ++i) {
          INFO(
              "m " << m << " k " << k << " n " << n << " output " << i
                   << " want " << want[i] << " got " << got[i]);
          CHECK(got[i] == want[i]);
        }
        // Gate: with the route off, the same shape must not take Rows8.
        setenv("MLX_OMARCHY_QMM_ROWS", "0", 1);
        array out_off = quantized_matmul(
            x, parts[0], scales, biases, true, 64, 4, "affine", std::nullopt, stream);
        REQUIRE(evaluation_error(out_off).empty());
        const int64_t kernel_off =
            omarchy::trace::counters().last_dispatched_kernel.load();
        unsetenv("MLX_OMARCHY_QMM_ROWS");
        unsetenv("MLX_OMARCHY_QMV_SMALL_T");
        CHECK(
            kernel_off !=
            static_cast<int64_t>(
                omarchy::ComputeKernel::QmmVecQ4WordSubgroupRows8BF16));
      }
    }
  }
  // Narrowed gate: m = 8 with the route on must NOT take Rows8 (the
  // scalar-FMA row chain loses to the coopmat tile there); it takes the
  // tile path instead.
  {
    const int m = 8, k = 2048, n = 5120;
    std::vector<float> x_values(static_cast<size_t>(m) * k, 0.25f);
    std::vector<float> matrix(static_cast<size_t>(n) * k, 0.125f);
    array x = astype(
        array(x_values.begin(), Shape{m, k}, float32), bfloat16, stream);
    array w_fp = array(matrix.begin(), Shape{n, k}, float32);
    auto parts = quantize(w_fp, 64, 4, "affine", std::nullopt, wq);
    array scales = astype(parts[1], bfloat16, stream);
    array biases = astype(parts[2], bfloat16, stream);
    setenv("MLX_OMARCHY_QMM_ROWS", "1", 1);
    array out_wide = quantized_matmul(
        x, parts[0], scales, biases, true, 64, 4, "affine", std::nullopt, stream);
    REQUIRE(evaluation_error(out_wide).empty());
    const int64_t kernel_wide =
        omarchy::trace::counters().last_dispatched_kernel.load();
    unsetenv("MLX_OMARCHY_QMM_ROWS");
    CHECK(
        kernel_wide !=
        static_cast<int64_t>(
            omarchy::ComputeKernel::QmmVecQ4WordSubgroupRows8BF16));
  }
}

TEST_CASE("BM32 BF16 NT matmul records a dedicated Vulkan dispatch") {
  if (!compute_available()) {
    return;
  }
  const Stream stream = gpu_stream();
  constexpr int rows = 64, k = 32, n = 128;
  std::vector<bfloat16_t> x_host(rows * k);
  std::vector<bfloat16_t> w_host((n + 1) * k);
  for (int i = 0; i < rows * k; ++i) {
    x_host[i] = bfloat16_t(static_cast<float>((i * 13) % 23 - 11) / 16.0f);
  }
  for (int i = 0; i < (n + 1) * k; ++i) {
    w_host[i] = bfloat16_t(static_cast<float>((i * 7) % 31 - 15) / 16.0f);
  }
  std::fill_n(x_host.begin(), k, bfloat16_t(0.0f));
  x_host[0] = x_host[1] = x_host[15] = x_host[16] = bfloat16_t(1.0f);
  std::fill_n(w_host.begin() + k, 3 * k, bfloat16_t(0.0f));
  w_host[k] = bfloat16_t(1.0f);
  w_host[k + 1] = w_host[2 * k + 1] = bfloat16_t(0x1p-8f);
  w_host[2 * k] = bfloat16_t(1.0f + 0x1p-7f);
  w_host[3 * k] = bfloat16_t(256.0f);
  w_host[3 * k + 15] = bfloat16_t(1.0f);
  w_host[3 * k + 16] = bfloat16_t(-256.0f);

  array x(x_host.begin(), Shape{2, 32, k}, bfloat16);
  array w(w_host.begin(), Shape{n + 1, k}, bfloat16);
  array wt = transpose(slice(w, {1, 0}, {n + 1, k}, stream), {1, 0}, stream);
  wt.eval();
  omarchy::get_command_encoder(stream).synchronize();

  constexpr auto flag = "MLX_OMARCHY_MATMUL_BM32";
  const char* old_flag = std::getenv(flag);
  const auto saved_flag =
      old_flag ? std::optional<std::string>(old_flag) : std::nullopt;
  auto& trace = omarchy::trace::counters();
  setenv(flag, "0", 1);
  const auto baseline = evaluation_error(matmul(x, wt, stream));
  const auto old_kernel = trace.last_dispatched_kernel.load();
  const auto before = trace.vk_compute_dispatches.load();
  setenv(flag, "1", 1);
  array out = matmul(x, wt, stream);
  const auto candidate = evaluation_error(out);
  if (saved_flag) {
    setenv(flag, saved_flag->c_str(), 1);
  } else {
    unsetenv(flag);
  }

  REQUIRE(baseline.empty());
  REQUIRE(candidate.empty());
  REQUIRE_NE(trace.last_dispatched_kernel.load(), old_kernel);
  CHECK_EQ(
      trace.last_dispatched_kernel.load(),
      static_cast<int64_t>(omarchy::ComputeKernel::MatmulBf16Bm32));
  CHECK_EQ(trace.vk_compute_dispatches.load() - before, 1u);
  CHECK((out.shape() == Shape{2, 32, n}));
  CHECK(out.dtype() == bfloat16);
  const auto got = readback_f32(stream, out);
  REQUIRE_EQ(got.size(), rows * n);
  CHECK_EQ(got[0], 1.0f);
  CHECK_EQ(got[1], 1.0f + 0x1p-6f);
  CHECK_EQ(got[2], 1.0f);
  for (int row = 0; row < rows; ++row) {
    for (int col = 0; col < n; ++col) {
      double acc = 0.0;
      for (int t = 0; t < k; ++t) {
        acc += static_cast<float>(x_host[row * k + t]) *
            static_cast<double>(static_cast<float>(w_host[(col + 1) * k + t]));
      }
      INFO("row=" << row << ", col=" << col);
      CHECK_EQ(
          got[row * n + col],
          static_cast<float>(bfloat16_t(static_cast<float>(acc))));
    }
  }
}

namespace {

// A deterministic sparse-dyadic matrix row: distinct positions drawn from
// the row seed, each value +-2^e with e in [-2, 2]. Every entry is exact
// in bf16 and every product is a power of two in [2^-4, 2^4], so each
// partial dot product is a multiple of 2^-4 bounded by 2^16 — inside
// fp32's 24-bit significand. The shader's fma chain then carries no
// rounding, which lets an integer oracle prove bit equality instead of a
// tolerance.
struct DyadicEntry {
  int pos;
  int sign;
  int exp;
};

std::vector<DyadicEntry> dyadic_row(int k_dim, int count, unsigned seed) {
  std::vector<DyadicEntry> entries;
  entries.reserve(static_cast<size_t>(count));
  std::vector<char> used(static_cast<size_t>(k_dim), 0);
  for (int j = 0; j < count; ++j) {
    const unsigned uj = static_cast<unsigned>(j);
    const int pos = static_cast<int>(
        (seed * 1021u + uj * 37u + uj * uj) % static_cast<unsigned>(k_dim));
    if (used[static_cast<size_t>(pos)]) {
      continue;
    }
    used[static_cast<size_t>(pos)] = 1;
    const int sign = ((pos + j) & 1) == 0 ? 1 : -1;
    const int exp =
        static_cast<int>((pos * 7 + seed * 3 + uj) % 5u) - 2;
    entries.push_back({pos, sign, exp});
  }
  return entries;
}

// IEEE-754 round-to-nearest-even of acc * 2^min_exp into a bf16 bit
// pattern, computed in integers so the oracle shares no code with the
// shader. |acc| < 2^21 holds for the fixtures above, so the 24-bit
// significand is exact and the single rounding is the whole error.
uint16_t oracle_bf16_bits(int64_t acc, int min_exp) {
  if (acc == 0) {
    return 0;
  }
  const uint16_t sign = acc < 0 ? uint16_t(0x8000) : uint16_t(0);
  const uint64_t mag =
      acc < 0 ? static_cast<uint64_t>(-acc) : static_cast<uint64_t>(acc);
  const int top = 63 - __builtin_clzll(mag);
  int exponent = top + min_exp;
  const uint32_t sig = static_cast<uint32_t>(mag << (23 - top));
  uint32_t keep = sig >> 16; // implicit bit plus seven stored mantissa bits
  const uint32_t rem = sig & 0xffffu;
  if (rem > 0x8000u || (rem == 0x8000u && (keep & 1u) != 0u)) {
    keep += 1;
    if (keep == 0x100u) { // mantissa carry into the exponent
      keep = 0x80u;
      exponent += 1;
    }
  }
  return static_cast<uint16_t>(
      sign | uint16_t((exponent + 127) << 7) | uint16_t(keep & 0x7fu));
}

float bf16_bits_as_float(uint16_t bits) {
  const uint32_t widened = static_cast<uint32_t>(bits) << 16;
  float out;
  std::memcpy(&out, &widened, sizeof(out));
  return out;
}

uint32_t float_bits(float value) {
  uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

} // namespace

// The Nemotron Labs Diffusion projection from pinned mlx-vlm
// 111ac668078e017c9db1eb3936f4d7a6e0a88f89: 32 bf16 rows times a
// [4096, 14336] weight, dense or as four 3584-column chunks. This probe
// replays both layouts through plain matmul calls (no checkpointing, no
// model file) and requires the exact bf16 output bits of an independent
// integer round-to-nearest-even oracle — the same contract the small
// BM32 dispatch test pins for its hand-picked fixture.
TEST_CASE("BM32 BF16 projection probe matches the integer oracle for dense and chunked") {
  if (!compute_available()) {
    return;
  }
  const Stream stream = gpu_stream();
  constexpr int m = 32, k = 4096, n = 14336, chunk = 3584;
  constexpr int min_product_exp = -4; // 2^[-2,2] times 2^[-2,2]

  // Sparse-dyadic fixtures. ~256 nonzeros per A row and ~192 per B row
  // give about a dozen nonzero products per output element.
  std::vector<bfloat16_t> a_host(static_cast<size_t>(m) * k, bfloat16_t(0.0f));
  std::vector<bfloat16_t> w_host(static_cast<size_t>(n) * k, bfloat16_t(0.0f));
  std::vector<std::vector<std::pair<int, DyadicEntry>>> a_cols(k);
  for (int r = 0; r < m; ++r) {
    for (const DyadicEntry& e : dyadic_row(k, 256, static_cast<unsigned>(r + 1))) {
      a_host[static_cast<size_t>(r) * k + e.pos] =
          bfloat16_t(std::ldexp(static_cast<float>(e.sign), e.exp));
      a_cols[e.pos].push_back({r, e});
    }
  }
  std::vector<std::vector<DyadicEntry>> w_rows(n);
  for (int c = 0; c < n; ++c) {
    w_rows[c] = dyadic_row(k, 192, static_cast<unsigned>(c + 977));
    for (const DyadicEntry& e : w_rows[c]) {
      w_host[static_cast<size_t>(c) * k + e.pos] =
          bfloat16_t(std::ldexp(static_cast<float>(e.sign), e.exp));
    }
  }

  // Integer oracle: exact signed accumulation at 2^-4 granularity, then
  // one round-to-nearest-even, matching the shader's single output store.
  std::vector<float> expected(static_cast<size_t>(m) * n);
  for (int c = 0; c < n; ++c) {
    int64_t acc[m] = {};
    for (const DyadicEntry& eb : w_rows[c]) {
      for (const auto& [r, ea] : a_cols[eb.pos]) {
        const int shift = ea.exp + eb.exp - min_product_exp;
        acc[r] += static_cast<int64_t>(ea.sign * eb.sign) << shift;
      }
    }
    for (int r = 0; r < m; ++r) {
      expected[static_cast<size_t>(r) * n + c] =
          bf16_bits_as_float(oracle_bf16_bits(acc[r], min_product_exp));
    }
  }

  array a(a_host.begin(), Shape{m, k}, bfloat16);
  array w(w_host.begin(), Shape{n, k}, bfloat16);
  array wt = transpose(w, {1, 0}, stream);
  eval({a, wt});
  omarchy::get_command_encoder(stream).synchronize();

  constexpr auto flag = "MLX_OMARCHY_MATMUL_BM32";
  const char* old_flag = std::getenv(flag);
  const auto saved_flag =
      old_flag ? std::optional<std::string>(old_flag) : std::nullopt;
  auto& trace = omarchy::trace::counters();
  const auto bm32 = static_cast<int64_t>(omarchy::ComputeKernel::MatmulBf16Bm32);

  // Route off: the same projection must not reach the BM32 kernel. A
  // mutation that dropped the route would make the flag-on assertion
  // below fail instead.
  setenv(flag, "0", 1);
  array off = matmul(a, wt, stream);
  REQUIRE(evaluation_error(off).empty());
  CHECK_NE(trace.last_dispatched_kernel.load(), bm32);

  // Route on, dense: exactly one BM32 dispatch, every output bit exact.
  setenv(flag, "1", 1);
  const auto before = trace.vk_compute_dispatches.load();
  array dense = matmul(a, wt, stream);
  REQUIRE(evaluation_error(dense).empty());
  CHECK_EQ(trace.vk_compute_dispatches.load() - before, 1u);
  CHECK_EQ(trace.last_dispatched_kernel.load(), bm32);
  const auto got_dense = readback_f32(stream, dense);
  REQUIRE_EQ(got_dense.size(), expected.size());
  size_t first_bad = expected.size();
  for (size_t i = 0; i < expected.size(); ++i) {
    if (float_bits(got_dense[i]) != float_bits(expected[i])) {
      first_bad = i;
      break;
    }
  }
  INFO("first mismatch at flat index " << first_bad);
  CHECK_EQ(first_bad, expected.size());

  // Route on, chunked: four dispatches, each column slice still exact.
  // readback_f32 astype's to f32 on the device — one more dispatch — so
  // the count is taken around the matmul eval only.
  uint64_t chunk_dispatches = 0;
  for (int c = 0; c < n / chunk; ++c) {
    array wc = slice(w, {c * chunk, 0}, {(c + 1) * chunk, k}, stream);
    array wct = transpose(wc, {1, 0}, stream);
    const auto before_chunk = trace.vk_compute_dispatches.load();
    array out = matmul(a, wct, stream);
    REQUIRE(evaluation_error(out).empty());
    chunk_dispatches += trace.vk_compute_dispatches.load() - before_chunk;
    CHECK_EQ(trace.last_dispatched_kernel.load(), bm32);
    const auto got = readback_f32(stream, out);
    REQUIRE_EQ(got.size(), static_cast<size_t>(m) * chunk);
    size_t first_bad_chunk = got.size();
    for (int r = 0; r < m; ++r) {
      for (int cc = 0; cc < chunk; ++cc) {
        if (float_bits(got[static_cast<size_t>(r) * chunk + cc]) !=
            float_bits(expected[static_cast<size_t>(r) * n + c * chunk + cc])) {
          first_bad_chunk = static_cast<size_t>(r) * chunk + cc;
          break;
        }
      }
      if (first_bad_chunk != got.size()) {
        break;
      }
    }
    INFO("chunk " << c << " first mismatch at index " << first_bad_chunk);
    CHECK_EQ(first_bad_chunk, got.size());
  }
  CHECK_EQ(chunk_dispatches, static_cast<uint64_t>(n / chunk));

  std::cout << "[bm32-projection] m=" << m << " k=" << k << " n=" << n
            << " dense=1 dispatch, chunks=" << n / chunk
            << " dispatches, oracle=integer-RNE\n";

  if (saved_flag) {
    setenv(flag, saved_flag->c_str(), 1);
  } else {
    unsetenv(flag);
  }
}

// SPD-04: the matvec row reduction folded five constant-mask ShuffleDown
// butterflies into subgroupAdd. A first cut used `acc += subgroupAdd(acc)`,
// which counts the lane's own value twice (w86). Only the bf16 decode GEMV
// (MatmulVecBF16: m=1, transposed weight, k % 128 == 0, n % 4 == 0) runs that
// reduction, so the case asserts the route. k=128 is one 4-wide stripe per
// lane; lane i holds 32 - i in each of the four rows (one per accumulator),
// so every row sums 1..32 = 528. Lane 0 holds 32 because the bf16 store
// spaces 512..1024 by 4: a doubled lane 0 stores 560, not a rounded 528.
TEST_CASE("single-row matvec sums 1..32 exactly through the subgroup reduction") {
  if (!compute_available()) {
    return;
  }
  const auto& caps = omarchy::device(0).capabilities();
  if (caps.subgroup_size != 32u ||
      (caps.subgroup_operations & VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT) ==
          0) {
    skip("subgroup size != 32 or no SHUFFLE_RELATIVE; MatmulVecBF16 is not routed");
    return;
  }
  Stream stream = gpu_stream();
  constexpr int k = 128;
  constexpr int n = 4;
  std::vector<float> weight(n * k, 0.0f);
  for (int row = 0; row < n; ++row) {
    for (int lane = 0; lane < 32; ++lane) {
      weight[row * k + lane * 4] = float(32 - lane);
    }
  }
  array x = astype(full({1, k}, 1.0f, float32, stream), bfloat16, stream);
  array w = transpose(
      astype(array(weight.begin(), Shape{n, k}, float32), bfloat16, stream),
      {1, 0},
      stream);
  eval({x, w});
  omarchy::get_command_encoder(stream).synchronize();
  auto& trace = omarchy::trace::counters();
  const auto before = trace.vk_compute_dispatches.load();
  array product = matmul(x, w, stream);
  eval(product);
  omarchy::get_command_encoder(stream).synchronize();
  CHECK_EQ(trace.vk_compute_dispatches.load() - before, 1u);
  CHECK_EQ(trace.last_dispatched_kernel.load(),
           static_cast<int64_t>(omarchy::ComputeKernel::MatmulVecBF16));
  auto got = readback_f32(stream, product);
  REQUIRE_EQ(got.size(), static_cast<size_t>(n));
  for (int row = 0; row < n; ++row) {
    INFO("row " << row);
    CHECK_EQ(got[row], 528.0f);
  }
}

TEST_CASE("wide 256-thread bf16 matvec matches 32-thread MatmulVecBF16 bit-identically") {
  if (!compute_available()) {
    return;
  }
  const auto& caps = omarchy::device(0).capabilities();
  if ((caps.subgroup_size != 32u &&
       caps.subgroup_size_32_admitted_max_wg < 256u) ||
      (caps.subgroup_operations & VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT) == 0 ||
      (caps.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) == 0 ||
      caps.max_compute_work_group_invocations < 256u ||
      caps.max_compute_work_group_size[0] < 256u) {
    skip("256-thread subgroup-32 matvec not available");
    return;
  }
  Stream stream = gpu_stream();
  // Test both N % 32 == 0 and non-32-multiple N % 4 == 0 (tail subgroup guard).
  for (int n : {1024, 1036}) {
    constexpr int k = 256;
    std::mt19937 gen(static_cast<unsigned>(n * 17 + k));
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    std::vector<float> xf(k), wf(static_cast<size_t>(n) * k);
    for (auto& v : xf) v = dist(gen);
    for (auto& v : wf) v = dist(gen);
    array x = astype(array(xf.begin(), Shape{1, k}, float32), bfloat16, stream);
    array w = transpose(
        astype(array(wf.begin(), Shape{n, k}, float32), bfloat16, stream),
        {1, 0},
        stream);
    eval({x, w});
    omarchy::get_command_encoder(stream).synchronize();

    auto& trace = omarchy::trace::counters();
    unsetenv("MLX_OMARCHY_MATMUL_VEC_WIDE");
    array out_wide = matmul(x, w, stream);
    eval(out_wide);
    omarchy::get_command_encoder(stream).synchronize();
    CHECK_EQ(trace.last_dispatched_kernel.load(),
             static_cast<int64_t>(omarchy::ComputeKernel::MatmulVecWideBF16));

    setenv("MLX_OMARCHY_MATMUL_VEC_WIDE", "0", 1);
    array out_base = matmul(x, w, stream);
    eval(out_base);
    omarchy::get_command_encoder(stream).synchronize();
    CHECK_EQ(trace.last_dispatched_kernel.load(),
             static_cast<int64_t>(omarchy::ComputeKernel::MatmulVecBF16));
    unsetenv("MLX_OMARCHY_MATMUL_VEC_WIDE");

    auto got = readback_f32(stream, out_wide);
    auto base = readback_f32(stream, out_base);
    REQUIRE_EQ(got.size(), base.size());
    for (size_t i = 0; i < got.size(); ++i) {
      CHECK_EQ(got[i], base[i]);
    }
  }
}

TEST_CASE("f32 coopmat shape gate skips narrow shapes and keeps square shapes") {
  // Pure helper boundary checks.
  CHECK_FALSE(omarchy::matmul_f32_coopmat_admitted(1, 1));
  CHECK_FALSE(omarchy::matmul_f32_coopmat_admitted(2, 1));
  CHECK_FALSE(omarchy::matmul_f32_coopmat_admitted(8, 1));
  CHECK_FALSE(omarchy::matmul_f32_coopmat_admitted(8, 2304));
  CHECK_FALSE(omarchy::matmul_f32_coopmat_admitted(15, 16));
  CHECK_FALSE(omarchy::matmul_f32_coopmat_admitted(16, 15));
  CHECK_FALSE(omarchy::matmul_f32_coopmat_admitted(64, 1));
  CHECK(omarchy::matmul_f32_coopmat_admitted(16, 16));
  CHECK(omarchy::matmul_f32_coopmat_admitted(32, 16));
  CHECK(omarchy::matmul_f32_coopmat_admitted(16, 32));
  CHECK(omarchy::matmul_f32_coopmat_admitted(64, 64));

  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const auto& caps = omarchy::device(0).capabilities();
  const bool coopmat_device = caps.cooperative_matrix_f32_8 &&
      caps.subgroup_size == 32u && !omarchy::env_flag("MLX_OMARCHY_NO_COOPMAT");
  const char* splitk_env = std::getenv("MLX_OMARCHY_MATMUL_SPLITK_F32");
  const bool splitk_device =
      !(splitk_env != nullptr && splitk_env[0] == '0') &&
      (caps.subgroup_size == 32u || caps.subgroup_size_32_admitted_max_wg >= 256u) &&
      (caps.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0;

  auto check_case = [&](int m, int k, int n, bool expect_coopmat) {
    std::vector<float> av(static_cast<size_t>(m) * k);
    std::vector<float> bv(static_cast<size_t>(k) * n);
    for (size_t i = 0; i < av.size(); ++i) {
      av[i] = static_cast<float>((static_cast<int>(i) % 7) - 3);
    }
    for (size_t i = 0; i < bv.size(); ++i) {
      bv[i] = static_cast<float>((static_cast<int>(i) % 5) - 2);
    }
    std::vector<float> expected = host_matmul(av, bv, 1, m, k, n);
    array a(av.begin(), Shape{1, m, k}, float32);
    array b(bv.begin(), Shape{1, k, n}, float32);
    eval({a, b});
    omarchy::get_command_encoder(stream).synchronize();
    auto& trace = omarchy::trace::counters();
    const auto before = trace.vk_compute_dispatches.load();
    array out = matmul(a, b, stream);
    eval(out);
    omarchy::get_command_encoder(stream).synchronize();
    CHECK_EQ(trace.vk_compute_dispatches.load() - before, 1u);
    const auto dispatched = static_cast<omarchy::ComputeKernel>(
        trace.last_dispatched_kernel.load());
    INFO("m=" << m << " k=" << k << " n=" << n
              << " coopmat_device=" << coopmat_device);
    if (expect_coopmat && coopmat_device) {
      CHECK((dispatched == omarchy::ComputeKernel::MatmulF32Coopmat ||
             dispatched == omarchy::ComputeKernel::MatmulDirectF32Nn));
    } else if (m >= 32 && n >= 16 &&
               !omarchy::env_flag("MLX_OMARCHY_NO_MATMUL_RB_F32")) {
      CHECK_EQ(dispatched, omarchy::ComputeKernel::MatmulRbF32);
    } else if (m <= 16 && k >= 32 && splitk_device) {
      CHECK_EQ(dispatched, omarchy::ComputeKernel::MatmulSplitKF32);
    } else {
      CHECK_EQ(dispatched, omarchy::ComputeKernel::MatmulF32);
    }
    auto got = readback_f32(stream, out);
    REQUIRE_EQ(got.size(), expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
      CHECK_EQ(got[i], expected[i]);
    }
  };

  // Skinny Inkling depth_attention shape and narrow-M / narrow-N edges stay off coopmat.
  check_case(8, 2304, 1, false);
  check_case(2, 2304, 1, false);
  check_case(4, 16, 256, false);
  check_case(32, 64, 1, false);
  // Square/prefill shapes keep coopmat where it wins.
  check_case(16, 16, 16, true);
  check_case(64, 64, 64, true);
}

// Small-M f32 products at the Inkling-2 decode shapes (M <= 16, K 2304: the router
// GEMV and the depth-attention scores; M 1, K 64, N 2304) run MatmulSplitKF32 on a
// device with 32-lane subgroups, and MLX_OMARCHY_MATMUL_SPLITK_F32=0 keeps the 16x16
// tile. Wider products keep the tile: more than 256 outputs, unless one row with a
// K-contiguous rhs or K <= 128, and every batched product. Lane l sums k = l, l + 32, ...
// with fma and subgroupAdd folds the 32 partials, so every output stays within
// (ceil(K / 32) + 31) unit roundoffs of sum |a_k b_k| from an fp64 contraction (a chain of
// ceil(K / 32) fmas, then any order of 32 terms). Cases cover both operand layouts, a K
// tail, batched products (tile), addmm's alpha * AB + beta * C, and both sides of the
// output-count rule.
TEST_CASE("small-M f32 matmul spreads K over a subgroup within the fp64 bound") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  EnvGuard splitk("MLX_OMARCHY_MATMUL_SPLITK_F32");
  unsetenv("MLX_OMARCHY_MATMUL_SPLITK_F32");
  const auto& caps = omarchy::device(0).capabilities();
  const bool splitk_device =
      (caps.subgroup_size == 32u || caps.subgroup_size_32_admitted_max_wg >= 256u) &&
      (caps.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0;
  struct Case {
    int batch, m, k, n;
    bool a_transposed, b_transposed, broadcast_b, with_c;
  };
  for (const Case& c : {Case{1, 1, 2304, 128, false, true, false, false},
                        Case{1, 3, 2304, 1, false, false, false, false},
                        Case{1, 5, 2304, 1, false, true, false, false},
                        Case{1, 4, 2304, 3, false, false, false, false},
                        Case{1, 1, 64, 2304, false, false, false, false},
                        Case{1, 15, 2309, 17, true, true, false, false},
                        Case{3, 2, 1000, 9, false, false, true, false},
                        Case{2, 4, 515, 12, false, true, false, true},
                        Case{1, 1, 512, 512, false, true, false, false},
                        Case{1, 1, 512, 512, false, false, false, false},
                        Case{1, 4, 512, 128, false, true, false, false},
                        Case{1, 8, 2048, 256, false, true, false, false},
                        Case{1, 3, 2048, 128, false, true, false, true},
                        Case{1, 2, 2048, 64, false, true, false, false}}) {
    std::vector<float> av(static_cast<size_t>(c.batch) * c.m * c.k);
    std::vector<float> bv(static_cast<size_t>(c.broadcast_b ? 1 : c.batch) * c.k * c.n);
    std::vector<float> cv(static_cast<size_t>(c.batch) * c.n);
    for (size_t i = 0; i < av.size(); ++i) {
      av[i] = std::sin(0.37f * static_cast<float>(i) + 0.1f) * 1.7f;
    }
    for (size_t i = 0; i < bv.size(); ++i) {
      bv[i] = std::cos(0.71f * static_cast<float>(i)) * 0.9f;
    }
    for (size_t i = 0; i < cv.size(); ++i) {
      cv[i] = 0.25f - static_cast<float>(i % 11) / 8.0f;
    }
    // a(batch, row, inner) and b(batch, inner, col) in their stored layouts.
    auto a_at = [&](int batch, int row, int inner) {
      return c.a_transposed ? av[(static_cast<size_t>(batch) * c.k + inner) * c.m + row]
                            : av[(static_cast<size_t>(batch) * c.m + row) * c.k + inner];
    };
    auto b_at = [&](int batch, int inner, int col) {
      const size_t base = c.broadcast_b ? 0 : static_cast<size_t>(batch) * c.k * c.n;
      return c.b_transposed ? bv[base + static_cast<size_t>(col) * c.k + inner]
                            : bv[base + static_cast<size_t>(inner) * c.n + col];
    };
    array a(av.begin(), c.a_transposed ? Shape{c.batch, c.k, c.m} : Shape{c.batch, c.m, c.k},
            float32);
    const int b_batch = c.broadcast_b ? 1 : c.batch;
    array b(bv.begin(), c.b_transposed ? Shape{b_batch, c.n, c.k} : Shape{b_batch, c.k, c.n},
            float32);
    array bias(cv.begin(), Shape{c.batch, 1, c.n}, float32);
    if (c.a_transposed) {
      a = swapaxes(a, 1, 2, stream);
    }
    if (c.b_transposed) {
      b = swapaxes(b, 1, 2, stream);
    }
    eval({a, b, bias});
    const float alpha = c.with_c ? 0.5f : 1.0f;
    const float beta = 2.0f;
    auto run = [&]() {
      array out = c.with_c ? addmm(bias, a, b, alpha, beta, stream) : matmul(a, b, stream);
      eval(out);
      omarchy::get_command_encoder(stream).synchronize();
      return std::make_pair(readback_f32(stream, out),
                            omarchy::trace::counters().last_dispatched_kernel.load());
    };
    INFO("batch=" << c.batch << " m=" << c.m << " k=" << c.k << " n=" << c.n << " aT="
                  << c.a_transposed << " bT=" << c.b_transposed << " c=" << c.with_c);
    const auto split_run = run();
    setenv("MLX_OMARCHY_MATMUL_SPLITK_F32", "0", 1);
    const auto tile_run = run();
    unsetenv("MLX_OMARCHY_MATMUL_SPLITK_F32");
    const std::vector<float>& split = split_run.first;
    const std::vector<float>& tile = tile_run.first;
    const int64_t splitk_id = static_cast<int64_t>(omarchy::ComputeKernel::MatmulSplitKF32);
    const int64_t splitk_vec4_id =
        static_cast<int64_t>(omarchy::ComputeKernel::MatmulSplitKVec4F32);
    const bool expect_split = splitk_device && c.batch == 1 &&
        (c.m * c.n <= 256 || (c.m == 1 && (c.b_transposed || c.k <= 128)) ||
         (c.b_transposed && c.m <= 16 && c.n <= 512 && c.k >= 2048));
    // A one-column rhs is contiguous both ways; the backend reads it as untransposed.
    const bool expect_vec4 = expect_split && !c.a_transposed && c.b_transposed && c.n > 1 &&
        (c.k % 128 == 0);
    // The decode router shape (m == 1, few outputs, K a multiple of 32)
    // takes the fused router-scores kernel before split-K; that route has
    // its own gate test above.
    const auto& router_hw = omarchy::device(0).hardware_capabilities();
    const char* router_env = omarchy::env_str("MLX_OMARCHY_ROUTER_SCORES");
    const bool expect_router = c.batch == 1 && c.m == 1 && !c.a_transposed &&
        c.b_transposed && !c.with_c && c.n <= 256 && c.k >= 256 &&
        (c.k % 32) == 0 &&
        (router_env == nullptr || std::strcmp(router_env, "0") != 0) &&
        (router_hw.subgroup_size == 32u ||
         router_hw.subgroup_size_32_admitted_max_wg >= 128u) &&
        (router_hw.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0u &&
        caps.storage_buffer_16bit_access;
    if (expect_router) {
      CHECK_EQ(split_run.second,
               static_cast<int64_t>(omarchy::ComputeKernel::Qwen4RouterScoresF32));
    } else if (expect_vec4) {
      CHECK_EQ(split_run.second, splitk_vec4_id);
    } else {
      CHECK_EQ(split_run.second == splitk_id, expect_split);
    }
    CHECK_NE(tile_run.second, splitk_id);
    CHECK_NE(tile_run.second, splitk_vec4_id);
    REQUIRE_EQ(split.size(), static_cast<size_t>(c.batch) * c.m * c.n);
    const double u = std::ldexp(1.0, -24);
    const double chain = std::ceil(c.k / 32.0) + 31.0;
    for (int batch = 0; batch < c.batch; ++batch) {
      for (int row = 0; row < c.m; ++row) {
        for (int col = 0; col < c.n; ++col) {
          double sum = 0.0;
          double magnitude = 0.0;
          for (int inner = 0; inner < c.k; ++inner) {
            const double p =
                static_cast<double>(a_at(batch, row, inner)) * b_at(batch, inner, col);
            sum += p;
            magnitude += std::fabs(p);
          }
          double want = alpha * sum;
          double bound = (chain + 1.0) * u * std::fabs(alpha) * magnitude;
          if (c.with_c) {
            const double term = beta * static_cast<double>(cv[batch * c.n + col]);
            want += term;
            bound += 2.0 * u * (std::fabs(want) + std::fabs(term));
          }
          const size_t at = (static_cast<size_t>(batch) * c.m + row) * c.n + col;
          INFO("row=" << row << " col=" << col << " want=" << want << " got=" << split[at]);
          CHECK(std::fabs(split[at] - want) <= bound);
          CHECK(std::fabs(tile[at] - want) <=
                2.0 * (c.k + 2.0) * u * std::fabs(alpha) * magnitude +
                    (c.with_c ? 2.0 * u * (std::fabs(want) + 2.0 * std::fabs(cv[batch * c.n + col]))
                              : 0.0));
        }
      }
    }
  }
}

TEST_CASE("GatherMmTileCoopmat16BF16 matches reference for sorted BF16 MoE in both B layouts") {
  CHECK(omarchy::gather_mm_tile_coopmat16_default_part("Apple M5 Max (G17C B1)"));
  CHECK(omarchy::gather_mm_tile_coopmat16_default_part("AMD Radeon RX 9070 (RADV GFX1201)"));
  CHECK_FALSE(omarchy::gather_mm_tile_coopmat16_default_part("AMD Radeon RX 7600 (RADV NAVI33)"));
  CHECK_FALSE(omarchy::gather_mm_tile_coopmat16_default_part("Apple M1 Max (G13C)"));
  CHECK_FALSE(omarchy::gather_mm_tile_coopmat16_default_part("Apple M2 Max (G14C)"));

  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const auto& caps = omarchy::device(0).capabilities();
  constexpr uint32_t kSharedBytes =
      (64u * 32u + 32u * 64u) * 2u + 4u * 16u * 16u * 4u + 64u * 4u;
  if (!caps.storage_buffer_16bit_access ||
      !caps.cooperative_matrix_bf16 ||
      !omarchy::cooperative_matrix_advertises(
          caps.cooperative_matrix_shapes,
          omarchy::qmm_prefill_coopmat16_bf16_shape()) ||
      !(caps.subgroup_size == 32u ||
        caps.subgroup_size_32_admitted_max_wg >= 128u) ||
      caps.max_compute_work_group_invocations < 128u ||
      caps.max_compute_work_group_size[0] < 128u ||
      caps.max_compute_shared_memory_size < kSharedBytes ||
      omarchy::device(0).compute().binding_limit() < 5) {
    return;
  }

  auto run_case = [&](int rows, int experts, int n, int k, bool b_transposed) {
    std::vector<float> a_h(static_cast<size_t>(rows) * k);
    for (size_t i = 0; i < a_h.size(); ++i) {
      a_h[i] = static_cast<float>((static_cast<int>((i * 29 + 7) % 19) - 9)) * 0.08f;
    }
    std::vector<float> b_h(static_cast<size_t>(experts) * k * n);
    for (size_t i = 0; i < b_h.size(); ++i) {
      b_h[i] = static_cast<float>((static_cast<int>((i * 37 + 13) % 23) - 11)) * 0.07f;
    }
    // No lhs indices, as mlx-lm's SwitchGLU calls it: MLX marks the rhs
    // indices sorted only when lhs_indices is omitted, and the route
    // requires that.
    std::vector<uint32_t> rhs_idx(rows);
    for (int i = 0; i < rows; ++i) {
      rhs_idx[i] = static_cast<uint32_t>((i * experts) / rows);
    }
    array a = astype(array(a_h.data(), Shape{rows, 1, k}, float32), bfloat16, stream);
    Shape b_raw_shape = b_transposed ? Shape{experts, n, k} : Shape{experts, k, n};
    array b_raw = astype(array(b_h.data(), b_raw_shape, float32), bfloat16, stream);
    array b = b_transposed ? swapaxes(b_raw, -1, -2, stream) : b_raw;
    array ri(rhs_idx.data(), Shape{rows}, uint32);
    eval({a, b_raw, ri});

    auto eval_mode = [&](const char* env_val) {
      if (env_val) {
        setenv("MLX_OMARCHY_GATHER_MM_COOPMAT16", env_val, 1);
      } else {
        unsetenv("MLX_OMARCHY_GATHER_MM_COOPMAT16");
      }
      array out = gather_mm(a, b, std::nullopt, ri, true, stream);
      REQUIRE(evaluation_error(out).empty());
      int64_t kernel = omarchy::trace::counters().last_dispatched_kernel.load();
      return std::make_pair(readback_f32(stream, out), kernel);
    };

    auto nax = eval_mode("1");
    auto ref = eval_mode("0");
    auto def = eval_mode(nullptr);
    unsetenv("MLX_OMARCHY_GATHER_MM_COOPMAT16");

    const int64_t nax_kernel =
        static_cast<int64_t>(omarchy::ComputeKernel::GatherMmTileCoopmat16BF16);
    REQUIRE_EQ(nax.second, nax_kernel);
    CHECK(ref.second != nax_kernel);
    const bool expect_default =
        omarchy::gather_mm_tile_coopmat16_default_part(caps.device_name);
    CHECK_EQ(def.second == nax_kernel, expect_default);

    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < nax.first.size(); ++i) {
      double d = static_cast<double>(nax.first[i]) - static_cast<double>(ref.first[i]);
      double r = static_cast<double>(ref.first[i]);
      num += d * d;
      den += r * r;
    }
    double err = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
    CHECK_MESSAGE(
        err <= 0.01,
        "GatherMmTileCoopmat16BF16 rows=" << rows << " n=" << n << " k=" << k
            << " b_t=" << b_transposed << " rel_l2=" << err);
  };

  // Both B layouts + ragged N/K + multi-expert boundary crossings within 64-row tiles.
  run_case(85, 6, 131, 97, true);
  run_case(73, 5, 97, 65, false);
  run_case(19, 3, 64, 64, true);
}
TEST_CASE("SdpaCausalFlashCoopmat16NaxBF16 default gate and causal prefill parity") {
  CHECK(omarchy::sdpa_causal_flash_coopmat16_nax_default_part("Apple M5 Max (G17C B1)"));
  CHECK_FALSE(omarchy::sdpa_causal_flash_coopmat16_nax_default_part("Apple M1 Max (G13C)"));
  CHECK_FALSE(omarchy::sdpa_causal_flash_coopmat16_nax_default_part("Apple M2 Max (G14C)"));
  setenv("MLX_OMARCHY_SDPA_FLASH_NAX_BF16", "0", 1);
  CHECK_FALSE(omarchy::sdpa_causal_flash_coopmat16_nax_default_part("Apple M5 Max (G17C B1)"));
  setenv("MLX_OMARCHY_SDPA_FLASH_NAX_BF16", "1", 1);
  CHECK(omarchy::sdpa_causal_flash_coopmat16_nax_default_part("Apple M1 Max (G13C)"));
  unsetenv("MLX_OMARCHY_SDPA_FLASH_NAX_BF16");

  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const auto& caps = omarchy::device(0).capabilities();
  if (!caps.storage_buffer_16bit_access ||
      !caps.cooperative_matrix_bf16 || !caps.vulkan_memory_model ||
      !omarchy::cooperative_matrix_advertises(
          caps.cooperative_matrix_shapes,
          omarchy::sdpa_causal_flash_coopmat16_bf16_shape()) ||
      !(caps.subgroup_size == 32u ||
        caps.subgroup_size_32_admitted_max_wg >= 32u) ||
      (caps.subgroup_operations & VK_SUBGROUP_FEATURE_SHUFFLE_BIT) == 0u ||
      caps.max_compute_shared_memory_size < 9216u) {
    return;
  }

  auto run_sdpa = [&](int batch, int q_heads, int kv_heads, int q_len, int k_len) {
    constexpr int hd = 128;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    std::vector<float> q_h(static_cast<size_t>(batch) * q_heads * q_len * hd);
    std::vector<float> k_h(static_cast<size_t>(batch) * kv_heads * k_len * hd);
    std::vector<float> v_h(static_cast<size_t>(batch) * kv_heads * k_len * hd);
    for (size_t i = 0; i < q_h.size(); ++i) {
      q_h[i] = static_cast<float>((static_cast<int>((i * 29 + 3) % 19) - 9)) * 0.1f;
    }
    for (size_t i = 0; i < k_h.size(); ++i) {
      k_h[i] = static_cast<float>((static_cast<int>((i * 37 + 7) % 23) - 11)) * 0.1f;
    }
    for (size_t i = 0; i < v_h.size(); ++i) {
      v_h[i] = static_cast<float>((static_cast<int>((i * 41 + 11) % 17) - 8)) * 0.1f;
    }
    array q = astype(array(q_h.data(), Shape{batch, q_heads, q_len, hd}, float32), bfloat16, stream);
    array k = astype(array(k_h.data(), Shape{batch, kv_heads, k_len, hd}, float32), bfloat16, stream);
    array v = astype(array(v_h.data(), Shape{batch, kv_heads, k_len, hd}, float32), bfloat16, stream);
    eval({q, k, v});

    auto eval_mode = [&](const char* flash_env, const char* nax_env) {
      if (flash_env) setenv("MLX_OMARCHY_SDPA_CAUSAL_FLASH", flash_env, 1);
      else unsetenv("MLX_OMARCHY_SDPA_CAUSAL_FLASH");
      if (nax_env) setenv("MLX_OMARCHY_SDPA_FLASH_NAX_BF16", nax_env, 1);
      else unsetenv("MLX_OMARCHY_SDPA_FLASH_NAX_BF16");
      array out = fast::scaled_dot_product_attention(
          q, k, v, scale, -1, "causal", std::nullopt, std::nullopt, false, stream);
      REQUIRE(evaluation_error(out).empty());
      int64_t kernel = omarchy::trace::counters().last_dispatched_kernel.load();
      return std::make_pair(readback_f32(stream, out), kernel);
    };

    auto nax = eval_mode(nullptr, "1");
    auto ref = eval_mode("0", "0");
    unsetenv("MLX_OMARCHY_SDPA_CAUSAL_FLASH");
    unsetenv("MLX_OMARCHY_SDPA_FLASH_NAX_BF16");

    const int64_t nax_kernel = static_cast<int64_t>(
        omarchy::ComputeKernel::SdpaCausalFlashCoopmat16NaxBF16);
    REQUIRE_EQ(nax.second, nax_kernel);
    CHECK(ref.second != nax_kernel);

    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < nax.first.size(); ++i) {
      double d = static_cast<double>(nax.first[i]) - static_cast<double>(ref.first[i]);
      double r = static_cast<double>(ref.first[i]);
      num += d * d;
      den += r * r;
    }
    double err = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
    CHECK_MESSAGE(
        err <= 0.01,
        "SdpaCausalFlashCoopmat16NaxBF16 q_len=" << q_len << " k_len=" << k_len
            << " rel_l2=" << err);
  };

  // Aligned, ragged q_len/k_len, GQA repeats, and prefix-cache (k_len > q_len).
  run_sdpa(1, 8, 2, 64, 64);
  run_sdpa(1, 8, 2, 73, 73);
  run_sdpa(2, 4, 2, 37, 89);
}

TEST_CASE("q8 wide uvec2 and group-128 bf16 decode GEMV match baseline exactly") {
  if (!compute_available()) {
    return;
  }
  const auto& caps = omarchy::device(0).capabilities();
  const bool sg32 =
      (caps.subgroup_size == 32u || caps.subgroup_size_32_wide_admitted ||
       caps.subgroup_size_32_admitted_max_wg >= 256u) &&
      (caps.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0u;
  if (!sg32) {
    skip("32-lane subgroup arithmetic not available; Q8 word GEMV not routed");
    return;
  }
  Stream stream = gpu_stream();
  auto run_q8 = [&](int n, int k, int group_size, int batch) {
    std::mt19937 gen(static_cast<unsigned>(n * 31 + k * 7 + group_size + batch));
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    std::vector<float> wf(static_cast<size_t>(n) * k);
    for (auto& v : wf) v = dist(gen);
    HostQuantizedWeights host = host_affine_quantize(wf, n, k, group_size, 8);
    host.scales = round_trip(stream, host.scales, bfloat16);
    host.biases = round_trip(stream, host.biases, bfloat16);
    array w(host.words.begin(), Shape{n, k / 4}, uint32);
    array scales(host.scales.begin(), Shape{n, k / group_size}, bfloat16);
    array biases(host.biases.begin(), Shape{n, k / group_size}, bfloat16);
    std::vector<float> xf(static_cast<size_t>(batch) * k);
    for (auto& v : xf) v = dist(gen);
    array x = astype(array(xf.begin(), Shape{batch, 1, k}, float32), bfloat16, stream);
    eval({x, w, scales, biases});
    omarchy::get_command_encoder(stream).synchronize();

    auto& trace = omarchy::trace::counters();
    // Wide / g128 default path
    unsetenv("MLX_OMARCHY_Q8_WIDE");
    unsetenv("MLX_OMARCHY_QMM_VEC_Q4_WORD");
    array out_fast = quantized_matmul(
        x, w, scales, biases, true, group_size, 8, "affine", std::nullopt, stream);
    eval(out_fast);
    omarchy::get_command_encoder(stream).synchronize();
    const auto k_fast = static_cast<omarchy::ComputeKernel>(
        trace.last_dispatched_kernel.load());

    if (group_size == 128) {
      CHECK_EQ(k_fast, omarchy::ComputeKernel::QmmVecWordSubgroupBF16Q8G128);
      setenv("MLX_OMARCHY_QMM_VEC_Q4_WORD", "0", 1);
      array out_ref = quantized_matmul(
          x, w, scales, biases, true, group_size, 8, "affine", std::nullopt, stream);
      eval(out_ref);
      omarchy::get_command_encoder(stream).synchronize();
      unsetenv("MLX_OMARCHY_QMM_VEC_Q4_WORD");
      auto got = readback_f32(stream, out_fast);
      auto ref = readback_f32(stream, out_ref);
      REQUIRE_EQ(got.size(), ref.size());
      for (size_t i = 0; i < got.size(); ++i) {
        CHECK(std::abs(got[i] - ref[i]) <= std::max(0.05f, 0.02f * std::abs(ref[i])));
      }
    } else {
      const bool can_wide =
          caps.max_compute_work_group_invocations >= 512u &&
          caps.max_compute_work_group_size[0] >= 512u &&
          (caps.subgroup_size == 32u || caps.subgroup_size_32_wide_admitted ||
           caps.subgroup_size_32_admitted_max_wg >= 512u);
      if (can_wide && n >= 1024) {
        CHECK_EQ(
            k_fast,
            group_size == 64
                ? omarchy::ComputeKernel::QmmVecWordSubgroupBF16Q8G64R2S16W2
                : omarchy::ComputeKernel::QmmVecWordSubgroupBF16Q8G32R2S16W2);
      }
      setenv("MLX_OMARCHY_Q8_WIDE", "0", 1);
      array out_base = quantized_matmul(
          x, w, scales, biases, true, group_size, 8, "affine", std::nullopt, stream);
      eval(out_base);
      omarchy::get_command_encoder(stream).synchronize();
      unsetenv("MLX_OMARCHY_Q8_WIDE");
      auto got = readback_f32(stream, out_fast);
      auto base = readback_f32(stream, out_base);
      REQUIRE_EQ(got.size(), base.size());
      for (size_t i = 0; i < got.size(); ++i) {
        CHECK_EQ(got[i], base[i]);
      }
    }
  };
  run_q8(1056, 256, 128, 1);
  run_q8(1030, 256, 128, 2);
  run_q8(1056, 512, 64, 1);
  run_q8(1030, 512, 64, 2);
  run_q8(1056, 512, 32, 1);
  run_q8(1030, 256, 32, 1);
}

TEST_CASE("GatedDeltaPrefillCoopmat16NaxBF16 default gate and numerical parity") {
  unsetenv("MLX_OMARCHY_GDN_PREFILL_NAX_BF16");
  CHECK(omarchy::gdn_prefill_coopmat16_nax_default_part("Apple M5 Max (G17C B1)"));
  CHECK_FALSE(omarchy::gdn_prefill_coopmat16_nax_default_part("Apple M1 Max (G13C)"));
  CHECK_FALSE(omarchy::gdn_prefill_coopmat16_nax_default_part("Apple M2 Max (G14C)"));
  setenv("MLX_OMARCHY_GDN_PREFILL_NAX_BF16", "0", 1);
  CHECK_FALSE(omarchy::gdn_prefill_coopmat16_nax_default_part("Apple M5 Max (G17C B1)"));
  setenv("MLX_OMARCHY_GDN_PREFILL_NAX_BF16", "1", 1);
  CHECK(omarchy::gdn_prefill_coopmat16_nax_default_part("Apple M1 Max (G13C)"));
  unsetenv("MLX_OMARCHY_GDN_PREFILL_NAX_BF16");

  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const auto& caps = omarchy::device(0).capabilities();
  constexpr VkSubgroupFeatureFlags kSgFeats =
      VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;
  if (!caps.storage_buffer_16bit_access ||
      !caps.cooperative_matrix_bf16 || !caps.vulkan_memory_model ||
      !omarchy::cooperative_matrix_advertises(
          caps.cooperative_matrix_shapes,
          omarchy::sdpa_causal_flash_coopmat16_bf16_shape()) ||
      !(caps.subgroup_size == 32u ||
        caps.subgroup_size_32_admitted_max_wg >= 32u) ||
      (caps.subgroup_operations & kSgFeats) != kSgFeats ||
      caps.max_compute_work_group_invocations < 32u ||
      caps.max_compute_work_group_size[0] < 32u ||
      caps.max_compute_shared_memory_size < 12416u) {
    return;
  }

  auto run_case = [&](int T, int Hv, bool g_f32) {
    const int D = 128;
    std::vector<float> q_h(static_cast<size_t>(T) * Hv * D);
    std::vector<float> k_h(static_cast<size_t>(T) * Hv * D);
    std::vector<float> v_h(static_cast<size_t>(T) * Hv * D);
    std::vector<float> g_h(static_cast<size_t>(T) * Hv);
    std::vector<float> b_h(static_cast<size_t>(T) * Hv);
    std::vector<float> s_h(static_cast<size_t>(Hv) * D * D);
    for (size_t i = 0; i < q_h.size(); ++i) {
      q_h[i] = static_cast<float>((static_cast<int>((i * 29 + 3) % 19) - 9)) * 0.02f;
      k_h[i] = static_cast<float>((static_cast<int>((i * 37 + 7) % 23) - 11)) * 0.02f;
      v_h[i] = static_cast<float>((static_cast<int>((i * 41 + 11) % 17) - 8)) * 0.05f;
    }
    for (size_t i = 0; i < g_h.size(); ++i) {
      g_h[i] = std::exp(-0.02f - 0.03f * static_cast<float>((i * 13) % 17));
      b_h[i] = 0.1f + 0.04f * static_cast<float>((i * 7) % 19);
    }
    for (size_t i = 0; i < s_h.size(); ++i) {
      s_h[i] = static_cast<float>((static_cast<int>((i * 17 + 5) % 15) - 7)) * 0.01f;
    }
    array q = astype(array(q_h.data(), Shape{1, T, Hv, D}, float32), bfloat16, stream);
    array k = astype(array(k_h.data(), Shape{1, T, Hv, D}, float32), bfloat16, stream);
    array v = astype(array(v_h.data(), Shape{1, T, Hv, D}, float32), bfloat16, stream);
    array g = array(g_h.data(), Shape{1, T, Hv}, float32);
    if (!g_f32) {
      g = astype(g, bfloat16, stream);
    }
    array beta = astype(array(b_h.data(), Shape{1, T, Hv}, float32), bfloat16, stream);
    array h0 = array(s_h.data(), Shape{1, Hv, D, D}, float32);
    eval({q, k, v, g, beta, h0});

    auto eval_mode = [&](const char* env_val) {
      if (env_val) setenv("MLX_OMARCHY_GDN_PREFILL_NAX_BF16", env_val, 1);
      else unsetenv("MLX_OMARCHY_GDN_PREFILL_NAX_BF16");
      auto res = fast::gated_delta_update(
          q, k, v, g, beta, h0, std::nullopt, std::nullopt, false, stream);
      REQUIRE(evaluation_error(res[0]).empty());
      REQUIRE(evaluation_error(res[1]).empty());
      int64_t kernel = omarchy::trace::counters().last_dispatched_kernel.load();
      return std::make_tuple(
          readback_f32(stream, res[0]), readback_f32(stream, res[1]), kernel);
    };

    auto nax = eval_mode("1");
    auto ref = eval_mode("0");
    unsetenv("MLX_OMARCHY_GDN_PREFILL_NAX_BF16");

    const int64_t nax_kernel = static_cast<int64_t>(
        omarchy::ComputeKernel::GatedDeltaPrefillCoopmat16NaxBF16);
    REQUIRE_EQ(std::get<2>(nax), nax_kernel);
    CHECK(std::get<2>(ref) != nax_kernel);

    auto rel_l2 = [](const std::vector<float>& a, const std::vector<float>& b) {
      double num = 0.0, den = 0.0;
      for (size_t i = 0; i < a.size(); ++i) {
        double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        double r = static_cast<double>(b[i]);
        num += d * d;
        den += r * r;
      }
      return den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
    };
    CHECK(rel_l2(std::get<0>(nax), std::get<0>(ref)) <= 0.01);
    CHECK(rel_l2(std::get<1>(nax), std::get<1>(ref)) <= 0.01);
  };

  run_case(64, 2, true);
  run_case(73, 2, false);
}


TEST_CASE("QmmPrefillFpCoopmat16NaxF16 handles nvfp4 mxfp4 and mxfp8 prefill accurately") {
  unsetenv("MLX_OMARCHY_QMM_FP_NAX_F16");
  omarchy::env_note_eval();
  // Unset: default ON for every device name — admission is decided by the
  // dispatch caps, not by a per-part name list.
  CHECK(omarchy::qmm_prefill_fp_nax_f16_default_part("Apple M5 Max (G17C B1)"));
  CHECK(omarchy::qmm_prefill_fp_nax_f16_default_part("AMD Radeon RX 9070 (RADV GFX1201)"));
  CHECK(omarchy::qmm_prefill_fp_nax_f16_default_part("AMD Radeon RX 7600 (RADV NAVI33)"));
  CHECK(omarchy::qmm_prefill_fp_nax_f16_default_part("Apple M1 Max (G13C)"));
  CHECK(omarchy::qmm_prefill_fp_nax_f16_default_part("Apple M2 Max (G14C)"));
  setenv("MLX_OMARCHY_QMM_FP_NAX_F16", "0", 1);
  omarchy::env_note_eval();
  CHECK_FALSE(omarchy::qmm_prefill_fp_nax_f16_default_part("Apple M5 Max (G17C B1)"));
  CHECK_FALSE(omarchy::qmm_prefill_fp_nax_f16_default_part("AMD Radeon RX 9070 (RADV GFX1201)"));
  setenv("MLX_OMARCHY_QMM_FP_NAX_F16", "1", 1);
  omarchy::env_note_eval();
  CHECK(omarchy::qmm_prefill_fp_nax_f16_default_part("Apple M1 Max (G13C)"));
  unsetenv("MLX_OMARCHY_QMM_FP_NAX_F16");
  omarchy::env_note_eval();

  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const auto& caps = omarchy::device(0).capabilities();
  constexpr uint32_t kSharedBytes =
      (64u * 32u + 32u * 64u) * 2u + 4u * 16u * 16u * 4u;
  if (!caps.storage_buffer_16bit_access || !caps.shader_float16 ||
      !caps.vulkan_memory_model ||
      !omarchy::cooperative_matrix_advertises(
          caps.cooperative_matrix_shapes,
          omarchy::matmul_direct_coopmat_shape_c16(
              omarchy::CoopmatType::Float16)) ||
      !(caps.subgroup_size == 32u ||
        caps.subgroup_size_32_admitted_max_wg >= 128u) ||
      caps.max_compute_work_group_invocations < 128u ||
      caps.max_compute_work_group_size[0] < 128u ||
      caps.max_compute_shared_memory_size < kSharedBytes) {
    return;
  }

  auto run_fp_nax = [&](int batch,
                        int m,
                        int n,
                        int k,
                        const std::string& mode,
                        int group_size,
                        int bits,
                        double tol) {
    std::vector<float> x_h(static_cast<size_t>(batch) * m * k);
    for (size_t i = 0; i < x_h.size(); ++i) {
      x_h[i] = static_cast<float>((static_cast<int>((i * 29 + 7) % 19) - 9)) * 0.08f;
    }
    std::vector<float> w_h(static_cast<size_t>(batch) * n * k);
    for (size_t i = 0; i < w_h.size(); ++i) {
      w_h[i] = static_cast<float>((static_cast<int>((i * 37 + 13) % 23) - 11)) * 0.07f;
    }
    Shape x_shape = batch > 1 ? Shape{batch, m, k} : Shape{m, k};
    Shape w_shape = batch > 1 ? Shape{batch, n, k} : Shape{n, k};
    array x = astype(array(x_h.data(), x_shape, float32), float16, stream);
    array w_f = astype(array(w_h.data(), w_shape, float32), float16, stream);
    std::optional<array> gs_q = std::nullopt;
    if (mode == "nvfp4") {
      float scalar_gs = 1.0f;
      gs_q = array(&scalar_gs, Shape{}, float32);
    }
    auto parts = quantize(w_f, group_size, bits, mode, gs_q, stream);
    REQUIRE(evaluation_error(x).empty());
    REQUIRE(evaluation_error(parts[0]).empty());
    REQUIRE(evaluation_error(parts[1]).empty());

    auto run_qmm = [&](const char* nax_flag) {
      if (nax_flag) {
        setenv("MLX_OMARCHY_QMM_FP_NAX_F16", nax_flag, 1);
      } else {
        unsetenv("MLX_OMARCHY_QMM_FP_NAX_F16");
      }
      array out = quantized_matmul(
          x,
          parts[0],
          parts[1],
          std::nullopt,
          /*transpose=*/true,
          group_size,
          bits,
          mode, std::nullopt,
          stream);
      REQUIRE(evaluation_error(out).empty());
      int64_t kernel = omarchy::trace::counters().last_dispatched_kernel.load();
      return std::make_pair(readback_f32(stream, out), kernel);
    };

    auto nax = run_qmm("1");
    auto ref = run_qmm("0");
    auto def = run_qmm(nullptr);
    unsetenv("MLX_OMARCHY_QMM_FP_NAX_F16");

    const int64_t nax_kernel =
        static_cast<int64_t>(omarchy::ComputeKernel::QmmPrefillFpCoopmat16NaxF16);
    if (m >= 8) {
      REQUIRE_EQ(nax.second, nax_kernel);
      CHECK(ref.second != nax_kernel);
    } else {
      CHECK(nax.second != nax_kernel);
    }
    const bool expect_default =
        omarchy::qmm_prefill_fp_nax_f16_default_part(caps.device_name) && m >= 16;
    CHECK_EQ(def.second == nax_kernel, expect_default);

    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < nax.first.size(); ++i) {
      double d = static_cast<double>(nax.first[i]) - static_cast<double>(ref.first[i]);
      double r = static_cast<double>(ref.first[i]);
      num += d * d;
      den += r * r;
    }
    double err = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
    CHECK_MESSAGE(
        err <= tol,
        "qmm_prefill_fp_coopmat16_nax_f16 " << mode << " m=" << m << " n=" << n
            << " k=" << k << " rel_l2=" << err);
  };

  run_fp_nax(1, 17, 96, 128, "nvfp4", 16, 4, 0.01);
  run_fp_nax(1, 130, 192, 256, "nvfp4", 16, 4, 0.01);
  run_fp_nax(1, 33, 128, 96, "mxfp4", 32, 4, 0.01);
  run_fp_nax(1, 65, 130, 128, "mxfp8", 32, 8, 0.01);
  run_fp_nax(2, 20, 128, 128, "nvfp4", 16, 4, 0.01);
  run_fp_nax(1, 1, 128, 128, "nvfp4", 16, 4, 0.01);
  run_fp_nax(1, 4, 128, 128, "mxfp4", 32, 4, 0.01);
}


TEST_CASE("MatmulBF16Coopmat16Nax matches reference across NN/NT/TN/TT, ragged shapes, and 3D/4D batches") {
  CHECK(omarchy::matmul_bf16_nax_default_part("Apple M5 Max (G17C B1)"));
  CHECK_FALSE(omarchy::matmul_bf16_nax_default_part("Apple M1 Max (G13C)"));
  CHECK_FALSE(omarchy::matmul_bf16_nax_default_part("Apple M2 Max (G14C)"));

  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const auto& caps = omarchy::device(0).capabilities();
  constexpr uint32_t kMatmulNaxSharedBytes =
      (64u * 32u + 32u * 64u) * 2u + 4u * 16u * 16u * 4u;
  if (!caps.storage_buffer_16bit_access ||
      !caps.cooperative_matrix_bf16 ||
      !omarchy::cooperative_matrix_advertises(
          caps.cooperative_matrix_shapes,
          omarchy::qmm_prefill_coopmat16_bf16_shape()) ||
      !(caps.subgroup_size == 32u ||
        caps.subgroup_size_32_admitted_max_wg >= 128u) ||
      caps.max_compute_work_group_invocations < 128u ||
      caps.max_compute_work_group_size[0] < 128u ||
      caps.max_compute_shared_memory_size < kMatmulNaxSharedBytes) {
    return;
  }

  auto run_case = [&](int b0,
                      int b1,
                      int m,
                      int n,
                      int k,
                      bool a_t,
                      bool b_t,
                      bool b_broadcast) {
    int total_b = b0 * b1;
    std::vector<float> a_h(static_cast<size_t>(total_b) * m * k);
    for (size_t i = 0; i < a_h.size(); ++i) {
      a_h[i] = static_cast<float>((static_cast<int>((i * 29 + 5) % 17) - 8)) * 0.08f;
    }
    int b_batches = b_broadcast ? 1 : total_b;
    std::vector<float> b_h(static_cast<size_t>(b_batches) * k * n);
    for (size_t i = 0; i < b_h.size(); ++i) {
      b_h[i] = static_cast<float>((static_cast<int>((i * 37 + 11) % 19) - 9)) * 0.07f;
    }

    auto make_shape = [](int d0, int d1, int r, int c) -> Shape {
      if (d0 > 1) return Shape{d0, d1, r, c};
      if (d1 > 1) return Shape{d1, r, c};
      return Shape{r, c};
    };
    Shape a_raw_shape = make_shape(b0, b1, a_t ? k : m, a_t ? m : k);
    Shape b_raw_shape =
        b_broadcast ? Shape{b_t ? n : k, b_t ? k : n}
                    : make_shape(b0, b1, b_t ? n : k, b_t ? k : n);
    array a_raw = astype(array(a_h.data(), a_raw_shape, float32), bfloat16, stream);
    array b_raw = astype(array(b_h.data(), b_raw_shape, float32), bfloat16, stream);
    eval({a_raw, b_raw});
    array a = a_t ? swapaxes(a_raw, -1, -2, stream) : a_raw;
    array b = b_t ? swapaxes(b_raw, -1, -2, stream) : b_raw;

    auto eval_mode = [&](const char* env_val) {
      if (env_val) {
        setenv("MLX_OMARCHY_MATMUL_NAX_BF16", env_val, 1);
      } else {
        unsetenv("MLX_OMARCHY_MATMUL_NAX_BF16");
      }
      array out = matmul(a, b, stream);
      REQUIRE(evaluation_error(out).empty());
      int64_t kernel = omarchy::trace::counters().last_dispatched_kernel.load();
      return std::make_pair(readback_f32(stream, out), kernel);
    };

    auto nax = eval_mode("1");
    auto ref = eval_mode("0");
    auto def = eval_mode(nullptr);
    unsetenv("MLX_OMARCHY_MATMUL_NAX_BF16");

    const int64_t nax_kernel =
        static_cast<int64_t>(omarchy::ComputeKernel::MatmulBF16Coopmat16Nax);
    REQUIRE_EQ(nax.second, nax_kernel);
    CHECK(ref.second != nax_kernel);
    const bool expect_default =
        omarchy::matmul_bf16_nax_default_part(caps.device_name);
    CHECK_EQ(def.second == nax_kernel, expect_default);

    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < nax.first.size(); ++i) {
      double d = static_cast<double>(nax.first[i]) - static_cast<double>(ref.first[i]);
      double r = static_cast<double>(ref.first[i]);
      num += d * d;
      den += r * r;
    }
    double err = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
    CHECK_MESSAGE(
        err <= 0.01,
        "MatmulBF16Coopmat16Nax m=" << m << " n=" << n << " k=" << k
            << " a_t=" << a_t << " b_t=" << b_t << " rel_l2=" << err);
  };

  // All 4 orientations with ragged M/N/K (including M=17 < 32 and odd N/K).
  run_case(1, 1, 17, 97, 65, false, false, false);
  run_case(1, 1, 65, 131, 97, false, true, false);
  run_case(1, 1, 33, 67, 49, true, false, false);
  run_case(1, 1, 49, 81, 63, true, true, false);
  // 3D broadcast (shared 2D weight) and 4D SDPA-shaped Q@K^T (head_dim=256).
  run_case(1, 3, 35, 73, 64, false, true, true);
  run_case(2, 4, 32, 32, 256, false, true, false);
}


TEST_CASE("SdpaCausalFlashCoopmat16NaxBF16Hd256 default gate and numerical parity") {
  unsetenv("MLX_OMARCHY_SDPA_FLASH_NAX_BF16");
  CHECK(omarchy::sdpa_causal_flash_coopmat16_nax_default_part("Apple M5 Max (G17C B1)"));
  CHECK_FALSE(omarchy::sdpa_causal_flash_coopmat16_nax_default_part("Apple M1 Max (G13C)"));

  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const auto& caps = omarchy::device(0).capabilities();
  if (!caps.storage_buffer_16bit_access ||
      !caps.cooperative_matrix_bf16 || !caps.vulkan_memory_model ||
      !omarchy::cooperative_matrix_advertises(
          caps.cooperative_matrix_shapes,
          omarchy::sdpa_causal_flash_coopmat16_bf16_shape()) ||
      !(caps.subgroup_size == 32u ||
        caps.subgroup_size_32_admitted_max_wg >= 32u) ||
      (caps.subgroup_operations & VK_SUBGROUP_FEATURE_SHUFFLE_BIT) == 0u ||
      caps.max_compute_work_group_invocations < 32u ||
      caps.max_compute_work_group_size[0] < 32u ||
      caps.max_compute_shared_memory_size < 25600u) {
    return;
  }

  auto run_sdpa_hd256 = [&](int batch, int q_heads, int kv_heads, int q_len, int k_len) {
    const int hd = 256;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    std::vector<float> q_h(static_cast<size_t>(batch) * q_heads * q_len * hd);
    std::vector<float> k_h(static_cast<size_t>(batch) * kv_heads * k_len * hd);
    std::vector<float> v_h(static_cast<size_t>(batch) * kv_heads * k_len * hd);
    for (size_t i = 0; i < q_h.size(); ++i) {
      q_h[i] = static_cast<float>((static_cast<int>((i * 29 + 3) % 19) - 9)) * 0.08f;
    }
    for (size_t i = 0; i < k_h.size(); ++i) {
      k_h[i] = static_cast<float>((static_cast<int>((i * 37 + 7) % 23) - 11)) * 0.08f;
    }
    for (size_t i = 0; i < v_h.size(); ++i) {
      v_h[i] = static_cast<float>((static_cast<int>((i * 41 + 11) % 17) - 8)) * 0.1f;
    }
    array q = astype(array(q_h.data(), Shape{batch, q_heads, q_len, hd}, float32), bfloat16, stream);
    array k = astype(array(k_h.data(), Shape{batch, kv_heads, k_len, hd}, float32), bfloat16, stream);
    array v = astype(array(v_h.data(), Shape{batch, kv_heads, k_len, hd}, float32), bfloat16, stream);
    eval({q, k, v});

    auto eval_mode = [&](const char* flash_env, const char* nax_env) {
      if (flash_env) setenv("MLX_OMARCHY_SDPA_CAUSAL_FLASH", flash_env, 1);
      else unsetenv("MLX_OMARCHY_SDPA_CAUSAL_FLASH");
      if (nax_env) setenv("MLX_OMARCHY_SDPA_FLASH_NAX_BF16", nax_env, 1);
      else unsetenv("MLX_OMARCHY_SDPA_FLASH_NAX_BF16");
      array out = fast::scaled_dot_product_attention(
          q, k, v, scale, -1, "causal", std::nullopt, std::nullopt, false, stream);
      REQUIRE(evaluation_error(out).empty());
      int64_t kernel = omarchy::trace::counters().last_dispatched_kernel.load();
      return std::make_pair(readback_f32(stream, out), kernel);
    };

    auto nax = eval_mode(nullptr, "1");
    auto ref = eval_mode("0", "0");
    unsetenv("MLX_OMARCHY_SDPA_CAUSAL_FLASH");
    unsetenv("MLX_OMARCHY_SDPA_FLASH_NAX_BF16");

    const int64_t nax_kernel = static_cast<int64_t>(
        omarchy::ComputeKernel::SdpaCausalFlashCoopmat16NaxBF16Hd256);
    REQUIRE_EQ(nax.second, nax_kernel);
    CHECK(ref.second != nax_kernel);

    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < nax.first.size(); ++i) {
      double d = static_cast<double>(nax.first[i]) - static_cast<double>(ref.first[i]);
      double r = static_cast<double>(ref.first[i]);
      num += d * d;
      den += r * r;
    }
    double err = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
    CHECK_MESSAGE(
        err <= 0.01,
        "SdpaCausalFlashCoopmat16NaxBF16Hd256 q_len=" << q_len << " k_len=" << k_len
            << " rel_l2=" << err);
  };

  run_sdpa_hd256(1, 8, 2, 64, 64);
  run_sdpa_hd256(1, 8, 2, 73, 73);
  run_sdpa_hd256(2, 4, 2, 37, 89);
}
TEST_CASE("qmm_prefill_nax_bf16_default_part is capability-gated with env override") {
  unsetenv("MLX_OMARCHY_QMM_NAX_BF16");
  omarchy::env_note_eval();
  // Unset: default ON for every device name — admission is decided by the
  // dispatch caps (32-lane subgroup + advertised 16x16x16 coopmat + shared
  // memory), not by a per-part name list.
  CHECK(omarchy::qmm_prefill_nax_bf16_default_part("Apple M1 Max (G13C C0)"));
  CHECK(omarchy::qmm_prefill_nax_bf16_default_part("Apple M1 (G13G B1)"));
  CHECK(omarchy::qmm_prefill_nax_bf16_default_part("Apple M2 Max (G14C C0)"));
  CHECK(omarchy::qmm_prefill_nax_bf16_default_part("Apple M5 (G18G A0)"));
  CHECK(omarchy::qmm_prefill_nax_bf16_default_part("llvmpipe (LLVM 19.1.7, 128 bits)"));
  CHECK(omarchy::qmm_prefill_nax_bf16_default_part("Apple M5 Max (G17C B1)"));
  CHECK(omarchy::qmm_prefill_nax_bf16_default_part("AMD Radeon RX 9070 (RADV GFX1201)"));
  CHECK(omarchy::qmm_prefill_nax_bf16_default_part("NVIDIA GeForce RTX 5060 Ti"));
  setenv("MLX_OMARCHY_QMM_NAX_BF16", "0", 1);
  omarchy::env_note_eval();
  CHECK_FALSE(omarchy::qmm_prefill_nax_bf16_default_part("Apple M5 Max (G17C B1)"));
  CHECK_FALSE(omarchy::qmm_prefill_nax_bf16_default_part("AMD Radeon RX 9070 (RADV GFX1201)"));
  CHECK_FALSE(omarchy::qmm_prefill_nax_bf16_default_part("Apple M1 Max (G13C C0)"));
  setenv("MLX_OMARCHY_QMM_NAX_BF16", "1", 1);
  omarchy::env_note_eval();
  CHECK(omarchy::qmm_prefill_nax_bf16_default_part("Apple M1 Max (G13C C0)"));
  unsetenv("MLX_OMARCHY_QMM_NAX_BF16");
  omarchy::env_note_eval();
}

TEST_CASE("qmm_prefill_coopmat16_nax_bf16 handles q4 and q8 ragged and batched prefill") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const auto& caps = omarchy::device(0).capabilities();
  constexpr uint32_t kNaxSharedBytes =
      (64u * 32u + 32u * 64u) * 2u + 4u * 16u * 16u * 4u;
  if (!caps.storage_buffer_16bit_access ||
      !caps.cooperative_matrix_bf16 ||
      !omarchy::cooperative_matrix_advertises(
          caps.cooperative_matrix_shapes,
          omarchy::qmm_prefill_coopmat16_bf16_shape()) ||
      !(caps.subgroup_size == 32u ||
        caps.subgroup_size_32_admitted_max_wg >= 128u) ||
      caps.max_compute_shared_memory_size < kNaxSharedBytes ||
      omarchy::device(0).compute().binding_limit() < 5) {
    return;
  }

  auto run_nax_case = [&](int batch,
                          int m,
                          int n,
                          int k,
                          int group_size,
                          int bits,
                          bool batched_w,
                          double tol) {
    std::vector<float> x_h(static_cast<size_t>(batch) * m * k);
    for (size_t i = 0; i < x_h.size(); ++i) {
      x_h[i] = static_cast<float>((static_cast<int>((i * 29 + 7) % 19) - 9)) * 0.08f;
    }
    int w_batch = batched_w ? batch : 1;
    std::vector<float> w_h(static_cast<size_t>(w_batch) * n * k);
    for (size_t i = 0; i < w_h.size(); ++i) {
      w_h[i] = static_cast<float>((static_cast<int>((i * 37 + 13) % 23) - 11)) * 0.07f;
    }
    Shape x_shape = batch > 1 ? Shape{batch, m, k} : Shape{m, k};
    Shape w_shape = batched_w ? Shape{batch, n, k} : Shape{n, k};
    array x = astype(array(x_h.data(), x_shape, float32), bfloat16, stream);
    array w_f = astype(array(w_h.data(), w_shape, float32), bfloat16, stream);
    auto parts = quantize(w_f, group_size, bits, "affine", std::nullopt, stream);
    REQUIRE_EQ(parts.size(), 3u);
    REQUIRE(evaluation_error(x).empty());
    REQUIRE(evaluation_error(parts[0]).empty());
    REQUIRE(evaluation_error(parts[1]).empty());
    REQUIRE(evaluation_error(parts[2]).empty());

    auto run_qmm = [&](const char* nax_flag) {
      if (nax_flag) {
        setenv("MLX_OMARCHY_QMM_NAX_BF16", nax_flag, 1);
      } else {
        unsetenv("MLX_OMARCHY_QMM_NAX_BF16");
      }
      array out = quantized_matmul(
          x,
          parts[0],
          parts[1],
          parts[2],
          /*transpose=*/true,
          group_size,
          bits,
          "affine", std::nullopt,
          stream);
      REQUIRE(evaluation_error(out).empty());
      int64_t kernel = omarchy::trace::counters().last_dispatched_kernel.load();
      return std::make_pair(readback_f32(stream, out), kernel);
    };

    auto nax = run_qmm("1");
    auto ref = run_qmm("0");
    auto def = run_qmm(nullptr);
    unsetenv("MLX_OMARCHY_QMM_NAX_BF16");

    const int64_t nax_kernel =
        static_cast<int64_t>(omarchy::ComputeKernel::QmmPrefillCoopmat16NaxBF16);
    if (m >= 8) {
      REQUIRE_EQ(nax.second, nax_kernel);
      CHECK(ref.second != nax_kernel);
    } else {
      CHECK(nax.second != nax_kernel);
    }
    const bool expect_default =
        omarchy::qmm_prefill_nax_bf16_default_part(caps.device_name) && m >= 16;
    CHECK_EQ(def.second == nax_kernel, expect_default);

    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < nax.first.size(); ++i) {
      double d = static_cast<double>(nax.first[i]) - static_cast<double>(ref.first[i]);
      double r = static_cast<double>(ref.first[i]);
      num += d * d;
      den += r * r;
    }
    double err = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
    CHECK_MESSAGE(
        err <= tol,
        "qmm_prefill_coopmat16_nax_bf16 bits=" << bits << " g=" << group_size
            << " b=" << batch << " m=" << m << " n=" << n << " k=" << k
            << " rel_l2=" << err);
  };

  // Ragged M and ragged N (not multiples of 64) for q4 g64.
  run_nax_case(1, 17, 96, 128, 64, 4, false, 0.015);
  // Multi-tile M (130 = 64 + 64 + 2) and multi-tile N (192).
  run_nax_case(1, 130, 192, 256, 64, 4, false, 0.015);
  // group_size=32 with K % 64 != 0 (K=96) and group_size=128.
  run_nax_case(1, 33, 128, 96, 32, 4, false, 0.015);
  run_nax_case(1, 48, 128, 256, 128, 4, false, 0.015);
  // Affine 8-bit group 64 and group 32 (Qwen3.5-9B-8bit format).
  run_nax_case(1, 65, 130, 128, 64, 8, false, 0.015);
  run_nax_case(1, 32, 96, 96, 32, 8, false, 0.015);
  // Batched 3D weights and broadcast 2D weights.
  run_nax_case(3, 20, 128, 128, 64, 4, true, 0.015);
  run_nax_case(2, 18, 96, 128, 64, 8, false, 0.015);
  // Decode (M=1) and tiny rowbatch (M=4) stay off QmmPrefillCoopmat16NaxBF16.
  run_nax_case(1, 1, 128, 128, 64, 4, false, 0.015);
  run_nax_case(1, 4, 128, 128, 64, 4, false, 0.015);
}
TEST_CASE("MatmulF16Coopmat16Nax matches reference across NN NT TN TT and ragged shapes") {
  unsetenv("MLX_OMARCHY_MATMUL_NAX_F16");
  CHECK(omarchy::matmul_f16_nax_default_part("Apple M5 Max (G17C B1)"));
  CHECK_FALSE(omarchy::matmul_f16_nax_default_part("Apple M1 Max (G13C)"));
  CHECK_FALSE(omarchy::matmul_f16_nax_default_part("Apple M2 Max (G14C)"));
  setenv("MLX_OMARCHY_MATMUL_NAX_F16", "0", 1);
  CHECK_FALSE(omarchy::matmul_f16_nax_default_part("Apple M5 Max (G17C B1)"));
  setenv("MLX_OMARCHY_MATMUL_NAX_F16", "1", 1);
  CHECK(omarchy::matmul_f16_nax_default_part("Apple M1 Max (G13C)"));
  unsetenv("MLX_OMARCHY_MATMUL_NAX_F16");

  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const auto& caps = omarchy::device(0).capabilities();
  constexpr uint32_t kSharedBytes =
      (64u * 32u + 32u * 64u) * 2u + 4u * 16u * 16u * 4u;
  if (!caps.storage_buffer_16bit_access || !caps.shader_float16 ||
      !caps.vulkan_memory_model ||
      !omarchy::cooperative_matrix_advertises(
          caps.cooperative_matrix_shapes,
          omarchy::matmul_direct_coopmat_shape_c16(
              omarchy::CoopmatType::Float16)) ||
      !(caps.subgroup_size == 32u ||
        caps.subgroup_size_32_admitted_max_wg >= 128u) ||
      caps.max_compute_work_group_invocations < 128u ||
      caps.max_compute_work_group_size[0] < 128u ||
      caps.max_compute_shared_memory_size < kSharedBytes) {
    return;
  }

  auto run_case = [&](int B, int M, int N, int K, bool a_t, bool b_t) {
    std::vector<float> a_h(static_cast<size_t>(B) * M * K);
    std::vector<float> b_h(static_cast<size_t>(B) * K * N);
    for (size_t i = 0; i < a_h.size(); ++i) {
      a_h[i] = static_cast<float>((static_cast<int>((i * 29 + 3) % 19) - 9)) * 0.05f;
    }
    for (size_t i = 0; i < b_h.size(); ++i) {
      b_h[i] = static_cast<float>((static_cast<int>((i * 37 + 7) % 23) - 11)) * 0.05f;
    }
    array a = a_t
        ? transpose(astype(array(a_h.data(), Shape{B, K, M}, float32), float16, stream), {0, 2, 1}, stream)
        : astype(array(a_h.data(), Shape{B, M, K}, float32), float16, stream);
    array b = b_t
        ? transpose(astype(array(b_h.data(), Shape{B, N, K}, float32), float16, stream), {0, 2, 1}, stream)
        : astype(array(b_h.data(), Shape{B, K, N}, float32), float16, stream);
    eval({a, b});

    auto eval_mode = [&](const char* env_val) {
      if (env_val) setenv("MLX_OMARCHY_MATMUL_NAX_F16", env_val, 1);
      else unsetenv("MLX_OMARCHY_MATMUL_NAX_F16");
      array out = matmul(a, b, stream);
      REQUIRE(evaluation_error(out).empty());
      int64_t kernel = omarchy::trace::counters().last_dispatched_kernel.load();
      return std::make_pair(readback_f32(stream, out), kernel);
    };

    auto nax = eval_mode("1");
    auto ref = eval_mode("0");
    unsetenv("MLX_OMARCHY_MATMUL_NAX_F16");

    const int64_t nax_kernel =
        static_cast<int64_t>(omarchy::ComputeKernel::MatmulF16Coopmat16Nax);
    REQUIRE_EQ(nax.second, nax_kernel);
    CHECK(ref.second != nax_kernel);

    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < nax.first.size(); ++i) {
      double d = static_cast<double>(nax.first[i]) - static_cast<double>(ref.first[i]);
      double r = static_cast<double>(ref.first[i]);
      num += d * d;
      den += r * r;
    }
    double err = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
    CHECK_MESSAGE(
        err <= 0.005,
        "MatmulF16Coopmat16Nax B=" << B << " M=" << M << " N=" << N << " K=" << K
            << " a_t=" << a_t << " b_t=" << b_t << " rel_l2=" << err);
  };

  run_case(1, 73, 131, 97, false, false);
  run_case(1, 73, 131, 97, false, true);
  run_case(1, 73, 131, 97, true, false);
  run_case(2, 37, 69, 53, true, true);
}


TEST_CASE("QmmPrefillCoopmat16NaxF16 default gate and numerical parity") {
  unsetenv("MLX_OMARCHY_QMM_NAX_F16");
  omarchy::env_note_eval();
  // Unset: default ON for every device name — admission is decided by the
  // dispatch caps, not by a per-part name list.
  CHECK(omarchy::qmm_prefill_nax_f16_default_part("Apple M5 Max (G17C B1)"));
  CHECK(omarchy::qmm_prefill_nax_f16_default_part("AMD Radeon RX 9070 (RADV GFX1201)"));
  CHECK(omarchy::qmm_prefill_nax_f16_default_part("AMD Radeon RX 7600 (RADV NAVI33)"));
  CHECK(omarchy::qmm_prefill_nax_f16_default_part("Apple M1 Max (G13C)"));
  CHECK(omarchy::qmm_prefill_nax_f16_default_part("Apple M2 Max (G14C)"));
  setenv("MLX_OMARCHY_QMM_NAX_F16", "0", 1);
  omarchy::env_note_eval();
  CHECK_FALSE(omarchy::qmm_prefill_nax_f16_default_part("Apple M5 Max (G17C B1)"));
  CHECK_FALSE(omarchy::qmm_prefill_nax_f16_default_part("AMD Radeon RX 9070 (RADV GFX1201)"));
  setenv("MLX_OMARCHY_QMM_NAX_F16", "1", 1);
  omarchy::env_note_eval();
  CHECK(omarchy::qmm_prefill_nax_f16_default_part("Apple M1 Max (G13C)"));
  unsetenv("MLX_OMARCHY_QMM_NAX_F16");
  omarchy::env_note_eval();

  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const auto& caps = omarchy::device(0).capabilities();
  constexpr uint32_t kSharedBytes =
      (64u * 32u + 32u * 64u) * 2u + 4u * 16u * 16u * 4u;
  if (!caps.storage_buffer_16bit_access || !caps.shader_float16 ||
      !caps.vulkan_memory_model ||
      !omarchy::cooperative_matrix_advertises(
          caps.cooperative_matrix_shapes,
          omarchy::qmm_prefill_coopmat_shape_f16x16()) ||
      !(caps.subgroup_size == 32u ||
        caps.subgroup_size_32_admitted_max_wg >= 128u) ||
      caps.max_compute_work_group_invocations < 128u ||
      caps.max_compute_work_group_size[0] < 128u ||
      caps.max_compute_shared_memory_size < kSharedBytes) {
    return;
  }

  auto run_case = [&](int B, int M, int N, int K, int bits, int group_size) {
    std::vector<float> x_h(static_cast<size_t>(B) * M * K);
    std::vector<float> w_h(static_cast<size_t>(B) * N * K);
    for (size_t i = 0; i < x_h.size(); ++i) {
      x_h[i] = static_cast<float>((static_cast<int>((i * 29 + 3) % 19) - 9)) * 0.05f;
    }
    for (size_t i = 0; i < w_h.size(); ++i) {
      w_h[i] = static_cast<float>((static_cast<int>((i * 37 + 7) % 23) - 11)) * 0.05f;
    }
    array x = astype(
        array(x_h.data(), B == 1 ? Shape{M, K} : Shape{B, M, K}, float32),
        float16,
        stream);
    array w_raw = astype(
        array(w_h.data(), B == 1 ? Shape{N, K} : Shape{B, N, K}, float32),
        float16,
        stream);
    auto qres = quantize(w_raw, group_size, bits, "affine", std::nullopt, stream);
    eval(std::vector<array>{x, qres[0], qres[1], qres[2]});

    auto eval_mode = [&](const char* env_val) {
      if (env_val) setenv("MLX_OMARCHY_QMM_NAX_F16", env_val, 1);
      else unsetenv("MLX_OMARCHY_QMM_NAX_F16");
      array out = quantized_matmul(
          x, qres[0], qres[1], qres[2], true, group_size, bits, "affine", std::nullopt, stream);
      REQUIRE(evaluation_error(out).empty());
      int64_t kernel = omarchy::trace::counters().last_dispatched_kernel.load();
      return std::make_pair(readback_f32(stream, out), kernel);
    };

    auto nax = eval_mode("1");
    auto ref = eval_mode("0");
    unsetenv("MLX_OMARCHY_QMM_NAX_F16");

    const int64_t nax_kernel =
        static_cast<int64_t>(omarchy::ComputeKernel::QmmPrefillCoopmat16NaxF16);
    REQUIRE_EQ(nax.second, nax_kernel);
    CHECK(ref.second != nax_kernel);

    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < nax.first.size(); ++i) {
      double d = static_cast<double>(nax.first[i]) - static_cast<double>(ref.first[i]);
      double r = static_cast<double>(ref.first[i]);
      num += d * d;
      den += r * r;
    }
    double err = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
    CHECK_MESSAGE(
        err <= 0.01,
        "QmmPrefillCoopmat16NaxF16 B=" << B << " M=" << M << " N=" << N << " K=" << K
            << " bits=" << bits << " gs=" << group_size << " rel_l2=" << err);
  };

  run_case(1, 73, 131, 128, 4, 64);
  run_case(1, 37, 97, 128, 4, 32);
  run_case(1, 65, 131, 128, 8, 128);
  run_case(2, 23, 67, 128, 8, 64);
}

TEST_CASE("gather_qmm_tile_affine_coopmat16 handles sorted q4 and q8 affine prefill accurately") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const auto& caps = omarchy::device(0).capabilities();
  constexpr uint32_t kCoopSharedBytes =
      (64u * 32u + 32u * 64u) * 2u + 4u * 16u * 16u * 4u + 64u * 4u;
  if (!caps.storage_buffer_16bit_access ||
      !caps.cooperative_matrix_bf16 ||
      !omarchy::cooperative_matrix_advertises(
          caps.cooperative_matrix_shapes,
          omarchy::qmm_prefill_coopmat16_bf16_shape()) ||
      !(caps.subgroup_size == 32u ||
        caps.subgroup_size_32_admitted_max_wg >= 128u) ||
      caps.max_compute_shared_memory_size < kCoopSharedBytes ||
      omarchy::device(0).compute().binding_limit() < 7) {
    return;
  }

  auto run_affine_case = [&](std::vector<int> run_lengths,
                             int n,
                             int k,
                             int group_size,
                             int bits,
                             bool permute_lhs,
                             double tol) {
    int experts = static_cast<int>(run_lengths.size());
    int rows = 0;
    std::vector<uint32_t> rhs_h;
    for (int e = 0; e < experts; ++e) {
      rows += run_lengths[e];
      for (int i = 0; i < run_lengths[e]; ++i) {
        rhs_h.push_back(static_cast<uint32_t>(e));
      }
    }
    std::vector<uint32_t> lhs_h(static_cast<size_t>(rows));
    for (int r = 0; r < rows; ++r) {
      lhs_h[r] = permute_lhs ? static_cast<uint32_t>((r * 7 + 3) % rows)
                             : static_cast<uint32_t>(r);
    }
    std::vector<float> x_h(static_cast<size_t>(rows) * k);
    for (size_t i = 0; i < x_h.size(); ++i) {
      x_h[i] = static_cast<float>((static_cast<int>((i * 29 + 7) % 19) - 9)) * 0.08f;
    }
    std::vector<float> w_h(static_cast<size_t>(experts) * n * k);
    for (size_t i = 0; i < w_h.size(); ++i) {
      w_h[i] = static_cast<float>((static_cast<int>((i * 37 + 13) % 23) - 11)) * 0.07f;
    }
    array x = astype(array(x_h.data(), Shape{rows, 1, k}, float32), bfloat16, stream);
    array w_f = astype(array(w_h.data(), Shape{experts, n, k}, float32), bfloat16, stream);
    auto parts = quantize(w_f, group_size, bits, "affine", std::nullopt, stream);
    REQUIRE_EQ(parts.size(), 3u);
    array rhs(rhs_h.data(), Shape{rows}, uint32);
    std::optional<array> lhs = std::nullopt;
    if (permute_lhs) {
      lhs = array(lhs_h.data(), Shape{rows}, uint32);
      REQUIRE(evaluation_error(*lhs).empty());
    }
    REQUIRE(evaluation_error(x).empty());
    REQUIRE(evaluation_error(parts[0]).empty());
    REQUIRE(evaluation_error(parts[1]).empty());
    REQUIRE(evaluation_error(parts[2]).empty());
    REQUIRE(evaluation_error(rhs).empty());

    auto run_gather = [&](const char* coop_flag, const char* tile_flag) {
      if (coop_flag) {
        setenv("MLX_OMARCHY_GATHER_QMM_COOPMAT16", coop_flag, 1);
      } else {
        unsetenv("MLX_OMARCHY_GATHER_QMM_COOPMAT16");
      }
      if (tile_flag) {
        setenv("MLX_OMARCHY_GATHER_QMM_TILE", tile_flag, 1);
      } else {
        unsetenv("MLX_OMARCHY_GATHER_QMM_TILE");
      }
      array out = gather_qmm(
          x,
          parts[0],
          parts[1],
          parts[2],
          lhs,
          rhs,
          /*transpose=*/true,
          group_size,
          bits,
          "affine",
          std::nullopt,
          /*sorted_indices=*/true,
          stream);
      REQUIRE(evaluation_error(out).empty());
      int64_t kernel = omarchy::trace::counters().last_dispatched_kernel.load();
      return std::make_pair(readback_f32(stream, out), kernel);
    };

    auto coop = run_gather("1", nullptr);
    auto ref = run_gather("0", "0");
    auto def = run_gather(nullptr, nullptr);
    unsetenv("MLX_OMARCHY_GATHER_QMM_COOPMAT16");
    unsetenv("MLX_OMARCHY_GATHER_QMM_TILE");

    const int64_t coop_kernel =
        static_cast<int64_t>(omarchy::ComputeKernel::GatherQmmTileAffineCoopmat16BF16);
    if (rows >= 16) {
      REQUIRE_EQ(coop.second, coop_kernel);
      CHECK(ref.second != coop_kernel);
    } else {
      CHECK(coop.second != coop_kernel);
    }
    const bool expect_default_coop =
        omarchy::gather_qmm_tile_coopmat16_default_part(caps.device_name) &&
        rows >= 64 && rows >= 8 * experts;
    CHECK_EQ(def.second == coop_kernel, expect_default_coop);

    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < coop.first.size(); ++i) {
      double d = static_cast<double>(coop.first[i]) - static_cast<double>(ref.first[i]);
      double r = static_cast<double>(ref.first[i]);
      num += d * d;
      den += r * r;
    }
    double err = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
    CHECK_MESSAGE(
        err <= tol,
        "gather_qmm_tile_affine_coopmat16 bits=" << bits << " g=" << group_size
            << " rows=" << rows << " rel_l2=" << err);
  };

  // Long + partial runs exercising n_m=1..4, empty experts, and permuted lhs_indices.
  run_affine_case({50, 0, 31, 33, 64, 22}, 128, 128, 64, 4, true, 0.015);
  // Short-prefill runs sharing one 64-row tile.
  run_affine_case({4, 4, 4, 4, 4, 4, 4, 4, 15, 17}, 128, 128, 64, 4, false, 0.015);
  // group_size=32 with K % 64 != 0 (K=96, multiple of 32).
  run_affine_case({24, 12, 20, 8}, 128, 96, 32, 4, true, 0.015);
  // group_size=128.
  run_affine_case({24, 12, 20, 8}, 128, 256, 128, 4, false, 0.015);
  // Affine 8-bit group 64 and group 32.
  run_affine_case({50, 0, 31, 33, 64, 22}, 128, 128, 64, 8, true, 0.015);
  run_affine_case({24, 12, 20, 8}, 128, 96, 32, 8, false, 0.015);
  // Decode-scale (< 16 rows even when forced, and < 64 default) stays off coopmat16.
  run_affine_case({1, 1, 1, 1, 1, 1, 1, 1}, 128, 128, 64, 4, false, 0.015);
}
TEST_CASE("SdpaFlashCoopmat16NaxF16 default gate and causal/bidirectional parity") {
  unsetenv("MLX_OMARCHY_SDPA_FLASH_NAX_F16");
  CHECK(omarchy::sdpa_flash_coopmat16_nax_f16_default_part("Apple M5 Max (G17C B1)"));
  CHECK_FALSE(omarchy::sdpa_flash_coopmat16_nax_f16_default_part("Apple M1 Max (G13C)"));
  CHECK_FALSE(omarchy::sdpa_flash_coopmat16_nax_f16_default_part("Apple M2 Max (G14C)"));
  setenv("MLX_OMARCHY_SDPA_FLASH_NAX_F16", "0", 1);
  CHECK_FALSE(omarchy::sdpa_flash_coopmat16_nax_f16_default_part("Apple M5 Max (G17C B1)"));
  setenv("MLX_OMARCHY_SDPA_FLASH_NAX_F16", "1", 1);
  CHECK(omarchy::sdpa_flash_coopmat16_nax_f16_default_part("Apple M1 Max (G13C)"));
  unsetenv("MLX_OMARCHY_SDPA_FLASH_NAX_F16");

  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const auto& caps = omarchy::device(0).capabilities();
  if (!caps.storage_buffer_16bit_access || !caps.shader_float16 ||
      !caps.vulkan_memory_model ||
      !omarchy::cooperative_matrix_advertises(
          caps.cooperative_matrix_shapes,
          omarchy::matmul_direct_coopmat_shape_c16(
              omarchy::CoopmatType::Float16)) ||
      !(caps.subgroup_size == 32u ||
        caps.subgroup_size_32_admitted_max_wg >= 32u) ||
      (caps.subgroup_operations & VK_SUBGROUP_FEATURE_SHUFFLE_BIT) == 0u ||
      caps.max_compute_work_group_invocations < 32u ||
      caps.max_compute_work_group_size[0] < 32u ||
      caps.max_compute_shared_memory_size < 8192u) {
    return;
  }

  auto run_sdpa_f16 = [&](int batch, int q_heads, int kv_heads, int q_len, int k_len, int hd, bool causal) {
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    std::vector<float> q_h(static_cast<size_t>(batch) * q_heads * q_len * hd);
    std::vector<float> k_h(static_cast<size_t>(batch) * kv_heads * k_len * hd);
    std::vector<float> v_h(static_cast<size_t>(batch) * kv_heads * k_len * hd);
    for (size_t i = 0; i < q_h.size(); ++i) {
      q_h[i] = static_cast<float>((static_cast<int>((i * 29 + 3) % 19) - 9)) * 0.08f;
    }
    for (size_t i = 0; i < k_h.size(); ++i) {
      k_h[i] = static_cast<float>((static_cast<int>((i * 37 + 7) % 23) - 11)) * 0.08f;
    }
    for (size_t i = 0; i < v_h.size(); ++i) {
      v_h[i] = static_cast<float>((static_cast<int>((i * 41 + 11) % 17) - 8)) * 0.1f;
    }
    array q = astype(array(q_h.data(), Shape{batch, q_heads, q_len, hd}, float32), float16, stream);
    array k = astype(array(k_h.data(), Shape{batch, kv_heads, k_len, hd}, float32), float16, stream);
    array v = astype(array(v_h.data(), Shape{batch, kv_heads, k_len, hd}, float32), float16, stream);
    eval(std::vector<array>{q, k, v});

    const std::string mask_mode = causal ? "causal" : "";
    auto eval_mode = [&](const char* env_val) {
      if (env_val) setenv("MLX_OMARCHY_SDPA_FLASH_NAX_F16", env_val, 1);
      else unsetenv("MLX_OMARCHY_SDPA_FLASH_NAX_F16");
      array out = fast::scaled_dot_product_attention(
          q, k, v, scale, -1, mask_mode, std::nullopt, std::nullopt, false, stream);
      REQUIRE(evaluation_error(out).empty());
      int64_t kernel = omarchy::trace::counters().last_dispatched_kernel.load();
      return std::make_pair(readback_f32(stream, out), kernel);
    };

    auto nax = eval_mode("1");
    auto ref = eval_mode("0");
    unsetenv("MLX_OMARCHY_SDPA_FLASH_NAX_F16");

    const int64_t nax_kernel = static_cast<int64_t>(
        hd == 128 ? omarchy::ComputeKernel::SdpaFlashCoopmat16NaxF16Hd128
                  : omarchy::ComputeKernel::SdpaFlashCoopmat16NaxF16Hd64);
    REQUIRE_EQ(nax.second, nax_kernel);
    CHECK(ref.second != nax_kernel);

    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < nax.first.size(); ++i) {
      double d = static_cast<double>(nax.first[i]) - static_cast<double>(ref.first[i]);
      double r = static_cast<double>(ref.first[i]);
      num += d * d;
      den += r * r;
    }
    double err = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
    CHECK_MESSAGE(
        err <= 0.005,
        "SdpaFlashCoopmat16NaxF16 hd=" << hd << " causal=" << causal
            << " q_len=" << q_len << " k_len=" << k_len << " rel_l2=" << err);
  };

  run_sdpa_f16(1, 8, 2, 73, 73, 64, true);
  run_sdpa_f16(1, 8, 8, 80, 35, 64, false);
  run_sdpa_f16(1, 8, 2, 73, 73, 128, true);
  run_sdpa_f16(2, 4, 2, 37, 89, 128, false);
}
 // 6-bit affine weights (the Muse lm_head format) at up to 32 activation rows
 // take the streaming decode kernel on a 32-lane subgroup device. Odd n, k
 // beyond one 32-chunk pass and every group size cover the column clamp, the

TEST_CASE("SdpaFlashCoopmat16NaxBF16Gen causal+bidir hd=64 and bidir hd=128 match reference") {
  unsetenv("MLX_OMARCHY_SDPA_FLASH_NAX_BF16");
  CHECK(omarchy::sdpa_causal_flash_coopmat16_nax_default_part(
      "Apple M5 Max (G17C B1)"));
  CHECK_FALSE(omarchy::sdpa_causal_flash_coopmat16_nax_default_part(
      "Apple M1 Max (G13C)"));
  setenv("MLX_OMARCHY_SDPA_FLASH_NAX_BF16", "0", 1);
  CHECK_FALSE(omarchy::sdpa_causal_flash_coopmat16_nax_default_part(
      "Apple M5 Max (G17C B1)"));
  setenv("MLX_OMARCHY_SDPA_FLASH_NAX_BF16", "1", 1);
  CHECK(omarchy::sdpa_causal_flash_coopmat16_nax_default_part(
      "Apple M1 Max (G13C)"));
  unsetenv("MLX_OMARCHY_SDPA_FLASH_NAX_BF16");

  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const auto& caps = omarchy::device(0).capabilities();
  if (!caps.storage_buffer_16bit_access || !caps.cooperative_matrix_bf16 ||
      !caps.vulkan_memory_model ||
      !omarchy::cooperative_matrix_advertises(
          caps.cooperative_matrix_shapes,
          omarchy::sdpa_causal_flash_coopmat16_bf16_shape()) ||
      !(caps.subgroup_size == 32u ||
        caps.subgroup_size_32_admitted_max_wg >= 32u) ||
      (caps.subgroup_operations & VK_SUBGROUP_FEATURE_SHUFFLE_BIT) == 0u ||
      caps.max_compute_work_group_invocations < 32u ||
      caps.max_compute_work_group_size[0] < 32u ||
      caps.max_compute_shared_memory_size < 9216u) {
    return;
  }

  auto make_bf16 = [&](Shape shape, uint32_t seed) {
    std::vector<float> vals(1);
    size_t n = 1;
    for (int d : shape) n *= static_cast<size_t>(d);
    vals.resize(n);
    uint32_t s = seed;
    for (size_t i = 0; i < n; ++i) {
      s = s * 1664525u + 1013904223u;
      vals[i] = (static_cast<float>((s >> 16) & 0xFFFFu) / 32768.0f - 1.0f) * 0.5f;
    }
    array f = array(vals.data(), shape, float32);
    return astype(f, bfloat16, stream);
  };

  auto run_case = [&](int B, int Hq, int Hkv, int Q, int K, int D, bool causal,
                      omarchy::ComputeKernel expected_kernel) {
    array q = make_bf16({B, Hq, Q, D}, 101u + D + (causal ? 1u : 0u));
    array k = make_bf16({B, Hkv, K, D}, 202u + D + (causal ? 1u : 0u));
    array v = make_bf16({B, Hkv, K, D}, 303u + D + (causal ? 1u : 0u));
    eval(std::vector<array>{q, k, v});
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    const std::string mask_mode = causal ? "causal" : "";

    auto eval_mode = [&](const char* val) {
      setenv("MLX_OMARCHY_SDPA_FLASH_NAX_BF16", val, 1);
      array out = fast::scaled_dot_product_attention(
          q, k, v, scale, -1, mask_mode, std::nullopt, std::nullopt, false, stream);
      REQUIRE(evaluation_error(out).empty());
      int64_t kernel = omarchy::trace::counters().last_dispatched_kernel.load();
      return std::make_pair(readback_f32(stream, out), kernel);
    };

    auto nax = eval_mode("1");
    auto ref = eval_mode("0");
    unsetenv("MLX_OMARCHY_SDPA_FLASH_NAX_BF16");

    REQUIRE_EQ(nax.second, static_cast<int64_t>(expected_kernel));
    CHECK(ref.second != static_cast<int64_t>(expected_kernel));

    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < nax.first.size(); ++i) {
      double d = static_cast<double>(nax.first[i]) - static_cast<double>(ref.first[i]);
      double r = static_cast<double>(ref.first[i]);
      num += d * d;
      den += r * r;
    }
    double rel = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
    CHECK(rel <= 0.01);
  };

  run_case(1, 4, 2, 37, 45, 64, true,
           omarchy::ComputeKernel::SdpaFlashCoopmat16NaxBF16Hd64);
  run_case(2, 4, 2, 35, 19, 64, false,
           omarchy::ComputeKernel::SdpaFlashCoopmat16NaxBF16Hd64);
  run_case(1, 4, 2, 37, 51, 128, false,
           omarchy::ComputeKernel::SdpaFlashBidirCoopmat16NaxBF16Hd128);
  run_case(2, 4, 4, 29, 17, 128, false,
           omarchy::ComputeKernel::SdpaFlashBidirCoopmat16NaxBF16Hd128);
}
TEST_CASE("GatherMmTileCoopmat16F16 matches reference for sorted FP16 MoE in both B layouts") {
  unsetenv("MLX_OMARCHY_GATHER_MM_COOPMAT16");
  CHECK(omarchy::gather_mm_tile_coopmat16_default_part("Apple M5 Max (G17C B1)"));
  CHECK(omarchy::gather_mm_tile_coopmat16_default_part("AMD Radeon RX 9070 (RADV GFX1201)"));
  CHECK_FALSE(omarchy::gather_mm_tile_coopmat16_default_part("AMD Radeon RX 7600 (RADV NAVI33)"));
  CHECK_FALSE(omarchy::gather_mm_tile_coopmat16_default_part("Apple M1 Max (G13C)"));
  CHECK_FALSE(omarchy::gather_mm_tile_coopmat16_default_part("Apple M2 Max (G14C)"));

  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const auto& caps = omarchy::device(0).capabilities();
  constexpr uint32_t kSharedBytes =
      (64u * 32u + 32u * 64u) * 2u + 4u * 16u * 16u * 4u + 64u * 4u;
  if (!caps.storage_buffer_16bit_access || !caps.shader_float16 ||
      !caps.vulkan_memory_model ||
      !omarchy::cooperative_matrix_advertises(
          caps.cooperative_matrix_shapes,
          omarchy::matmul_direct_coopmat_shape_c16(
              omarchy::CoopmatType::Float16)) ||
      !(caps.subgroup_size == 32u ||
        caps.subgroup_size_32_admitted_max_wg >= 128u) ||
      caps.max_compute_work_group_invocations < 128u ||
      caps.max_compute_work_group_size[0] < 128u ||
      caps.max_compute_shared_memory_size < kSharedBytes ||
      omarchy::device(0).compute().binding_limit() < 5) {
    return;
  }

  auto run_case = [&](int rows, int experts, int n, int k, bool b_transposed) {
    std::vector<float> a_h(static_cast<size_t>(rows) * k);
    for (size_t i = 0; i < a_h.size(); ++i) {
      a_h[i] = static_cast<float>((static_cast<int>((i * 29 + 7) % 19) - 9)) * 0.08f;
    }
    std::vector<float> b_h(static_cast<size_t>(experts) * k * n);
    for (size_t i = 0; i < b_h.size(); ++i) {
      b_h[i] = static_cast<float>((static_cast<int>((i * 37 + 13) % 23) - 11)) * 0.07f;
    }
    std::vector<uint32_t> rhs_idx(rows);
    for (int i = 0; i < rows; ++i) {
      rhs_idx[i] = static_cast<uint32_t>((i * experts) / rows);
    }
    array a = astype(array(a_h.data(), Shape{rows, 1, k}, float32), float16, stream);
    Shape b_raw_shape = b_transposed ? Shape{experts, n, k} : Shape{experts, k, n};
    array b_raw = astype(array(b_h.data(), b_raw_shape, float32), float16, stream);
    array b = b_transposed ? swapaxes(b_raw, -1, -2, stream) : b_raw;
    array ri(rhs_idx.data(), Shape{rows}, uint32);
    eval(std::vector<array>{a, b_raw, ri});

    auto eval_mode = [&](const char* env_val) {
      if (env_val) {
        setenv("MLX_OMARCHY_GATHER_MM_COOPMAT16", env_val, 1);
      } else {
        unsetenv("MLX_OMARCHY_GATHER_MM_COOPMAT16");
      }
      array out = gather_mm(a, b, std::nullopt, ri, true, stream);
      REQUIRE(evaluation_error(out).empty());
      int64_t kernel = omarchy::trace::counters().last_dispatched_kernel.load();
      return std::make_pair(readback_f32(stream, out), kernel);
    };

    auto nax = eval_mode("1");
    auto ref = eval_mode("0");
    auto def = eval_mode(nullptr);
    unsetenv("MLX_OMARCHY_GATHER_MM_COOPMAT16");

    const int64_t nax_kernel =
        static_cast<int64_t>(omarchy::ComputeKernel::GatherMmTileCoopmat16F16);
    REQUIRE_EQ(nax.second, nax_kernel);
    CHECK(ref.second != nax_kernel);
    const bool expect_default =
        omarchy::gather_mm_tile_coopmat16_default_part(caps.device_name);
    CHECK_EQ(def.second == nax_kernel, expect_default);

    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < nax.first.size(); ++i) {
      double d = static_cast<double>(nax.first[i]) - static_cast<double>(ref.first[i]);
      double r = static_cast<double>(ref.first[i]);
      num += d * d;
      den += r * r;
    }
    double err = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
    CHECK_MESSAGE(
        err <= 0.005,
        "GatherMmTileCoopmat16F16 rows=" << rows << " n=" << n << " k=" << k
            << " bT=" << b_transposed << " rel_l2=" << err);
  };

  run_case(73, 4, 131, 97, false);
  run_case(73, 4, 131, 97, true);
  run_case(25, 3, 77, 53, false);
  run_case(25, 3, 77, 53, true);
}

TEST_CASE("GatherQmmTileFpCoopmat16F16 handles nvfp4 mxfp4 and mxfp8 sorted MoE accurately") {
  unsetenv("MLX_OMARCHY_GATHER_QMM_COOPMAT16");
  CHECK(omarchy::gather_qmm_tile_coopmat16_default_part("Apple M5 Max (G17C B1)"));
  CHECK_FALSE(omarchy::gather_qmm_tile_coopmat16_default_part("Apple M1 Max (G13C)"));
  CHECK_FALSE(omarchy::gather_qmm_tile_coopmat16_default_part("Apple M2 Max (G14C)"));

  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const auto& caps = omarchy::device(0).capabilities();
  constexpr uint32_t kSharedBytes =
      (64u * 32u + 32u * 64u) * 2u + 4u * 16u * 16u * 4u + 64u * 4u;
  if (!caps.storage_buffer_16bit_access || !caps.shader_float16 ||
      !caps.vulkan_memory_model ||
      !omarchy::cooperative_matrix_advertises(
          caps.cooperative_matrix_shapes,
          omarchy::matmul_direct_coopmat_shape_c16(
              omarchy::CoopmatType::Float16)) ||
      !(caps.subgroup_size == 32u ||
        caps.subgroup_size_32_admitted_max_wg >= 128u) ||
      caps.max_compute_work_group_invocations < 128u ||
      caps.max_compute_work_group_size[0] < 128u ||
      caps.max_compute_shared_memory_size < kSharedBytes ||
      omarchy::device(0).compute().binding_limit() < 7) {
    return;
  }

  auto run_coop_case = [&](const std::vector<int>& counts,
                           int n,
                           int k,
                           const std::string& mode,
                           int group_size,
                           int bits,
                           bool with_global_scale,
                           double tol) {
    const int experts = static_cast<int>(counts.size());
    int rows = 0;
    for (int c : counts) rows += c;
    std::vector<uint32_t> rhs_h;
    rhs_h.reserve(rows);
    for (int e = 0; e < experts; ++e) {
      for (int c = 0; c < counts[e]; ++c) {
        rhs_h.push_back(static_cast<uint32_t>(e));
      }
    }
    std::vector<float> x_h(static_cast<size_t>(rows) * k);
    for (size_t i = 0; i < x_h.size(); ++i) {
      x_h[i] = static_cast<float>((static_cast<int>((i * 29 + 7) % 19) - 9)) * 0.08f;
    }
    std::vector<float> w_h(static_cast<size_t>(experts) * n * k);
    for (size_t i = 0; i < w_h.size(); ++i) {
      w_h[i] = static_cast<float>((static_cast<int>((i * 37 + 13) % 23) - 11)) * 0.07f;
    }
    array x = astype(array(x_h.data(), Shape{rows, 1, k}, float32), float16, stream);
    array w_f = astype(array(w_h.data(), Shape{experts, n, k}, float32), float16, stream);
    std::optional<array> gs_q = std::nullopt;
    std::optional<array> gs_gmm = std::nullopt;
    if (mode == "nvfp4") {
      float scalar_gs = 1.0f;
      gs_q = array(&scalar_gs, Shape{}, float32);
    }
    if (with_global_scale) {
      std::vector<float> gs_h(experts);
      for (int e = 0; e < experts; ++e) {
        gs_h[e] = 0.75f + 0.125f * static_cast<float>(e % 5);
      }
      gs_gmm = array(gs_h.data(), Shape{experts}, float32);
    }
    auto parts = quantize(w_f, group_size, bits, mode, gs_q, stream);
    array rhs(rhs_h.data(), Shape{rows}, uint32);
    REQUIRE(evaluation_error(x).empty());
    REQUIRE(evaluation_error(parts[0]).empty());
    REQUIRE(evaluation_error(parts[1]).empty());
    REQUIRE(evaluation_error(rhs).empty());
    if (gs_gmm) {
      REQUIRE(evaluation_error(*gs_gmm).empty());
    }

    auto run_gather = [&](const char* coop_flag, const char* tile_flag) {
      if (coop_flag) setenv("MLX_OMARCHY_GATHER_QMM_COOPMAT16", coop_flag, 1);
      else unsetenv("MLX_OMARCHY_GATHER_QMM_COOPMAT16");
      if (tile_flag) setenv("MLX_OMARCHY_GATHER_QMM_TILE", tile_flag, 1);
      else unsetenv("MLX_OMARCHY_GATHER_QMM_TILE");
      array out = gather_qmm(
          x, parts[0], parts[1], std::nullopt, std::nullopt, rhs,
          /*transpose=*/true, group_size, bits, mode, gs_gmm,
          /*sorted_indices=*/true, stream);
      REQUIRE(evaluation_error(out).empty());
      int64_t kernel = omarchy::trace::counters().last_dispatched_kernel.load();
      return std::make_pair(readback_f32(stream, out), kernel);
    };

    auto coop = run_gather("1", nullptr);
    auto ref = run_gather("0", "0");
    auto def = run_gather(nullptr, nullptr);
    unsetenv("MLX_OMARCHY_GATHER_QMM_COOPMAT16");
    unsetenv("MLX_OMARCHY_GATHER_QMM_TILE");

    const int64_t coop_kernel =
        static_cast<int64_t>(omarchy::ComputeKernel::GatherQmmTileFpCoopmat16F16);
    if (rows >= 16) {
      REQUIRE_EQ(coop.second, coop_kernel);
      CHECK(ref.second != coop_kernel);
    } else {
      CHECK(coop.second != coop_kernel);
    }
    const bool expect_default_coop =
        omarchy::gather_qmm_tile_coopmat16_default_part(caps.device_name) &&
        rows >= 64 && rows >= 8 * experts;
    CHECK_EQ(def.second == coop_kernel, expect_default_coop);

    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < coop.first.size(); ++i) {
      double d = static_cast<double>(coop.first[i]) - static_cast<double>(ref.first[i]);
      double r = static_cast<double>(ref.first[i]);
      num += d * d;
      den += r * r;
    }
    double err = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
    CHECK_MESSAGE(
        err <= tol,
        "GatherQmmTileFpCoopmat16F16 " << mode << " rows=" << rows << " n=" << n
            << " rel_l2=" << err);
  };

  run_coop_case({50, 0, 31, 33, 64, 22}, 130, 128, "nvfp4", 16, 4, true, 0.01);
  run_coop_case({4, 4, 4, 4, 4, 4, 4, 4, 15, 17}, 128, 96, "nvfp4", 16, 4, true, 0.01);
  run_coop_case({24, 12, 20, 8}, 97, 128, "mxfp4", 32, 4, false, 0.01);
  run_coop_case({24, 12, 20, 8}, 131, 128, "mxfp8", 32, 8, false, 0.01);
  run_coop_case({1, 1, 1, 1, 1, 1, 1, 1}, 128, 128, "nvfp4", 16, 4, true, 0.01);
}


TEST_CASE("GatherQmmTileAffineCoopmat16F16 handles sorted q4 and q8 affine MoE accurately") {
  unsetenv("MLX_OMARCHY_GATHER_QMM_COOPMAT16");
  CHECK(omarchy::gather_qmm_tile_coopmat16_default_part("Apple M5 Max (G17C B1)"));
  CHECK_FALSE(omarchy::gather_qmm_tile_coopmat16_default_part("Apple M1 Max (G13C)"));

  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const auto& caps = omarchy::device(0).capabilities();
  constexpr uint32_t kSharedBytes =
      (64u * 32u + 32u * 64u) * 2u + 4u * 16u * 16u * 4u + 64u * 4u;
  if (!caps.storage_buffer_16bit_access || !caps.shader_float16 ||
      !caps.vulkan_memory_model ||
      !omarchy::cooperative_matrix_advertises(
          caps.cooperative_matrix_shapes,
          omarchy::matmul_direct_coopmat_shape_c16(
              omarchy::CoopmatType::Float16)) ||
      !(caps.subgroup_size == 32u ||
        caps.subgroup_size_32_admitted_max_wg >= 128u) ||
      caps.max_compute_work_group_invocations < 128u ||
      caps.max_compute_work_group_size[0] < 128u ||
      caps.max_compute_shared_memory_size < kSharedBytes ||
      omarchy::device(0).compute().binding_limit() < 7) {
    return;
  }

  auto run_affine_case = [&](const std::vector<int>& counts,
                             int n,
                             int k,
                             int group_size,
                             int bits,
                             double tol) {
    const int experts = static_cast<int>(counts.size());
    int rows = 0;
    for (int c : counts) rows += c;
    std::vector<uint32_t> rhs_h;
    rhs_h.reserve(rows);
    for (int e = 0; e < experts; ++e) {
      for (int c = 0; c < counts[e]; ++c) {
        rhs_h.push_back(static_cast<uint32_t>(e));
      }
    }
    std::vector<float> x_h(static_cast<size_t>(rows) * k);
    for (size_t i = 0; i < x_h.size(); ++i) {
      x_h[i] = static_cast<float>((static_cast<int>((i * 29 + 7) % 19) - 9)) * 0.08f;
    }
    std::vector<float> w_h(static_cast<size_t>(experts) * n * k);
    for (size_t i = 0; i < w_h.size(); ++i) {
      w_h[i] = static_cast<float>((static_cast<int>((i * 37 + 13) % 23) - 11)) * 0.07f;
    }
    array x = astype(array(x_h.data(), Shape{rows, 1, k}, float32), float16, stream);
    array w_f = astype(array(w_h.data(), Shape{experts, n, k}, float32), float16, stream);
    auto parts = quantize(w_f, group_size, bits, "affine", std::nullopt, stream);
    array rhs(rhs_h.data(), Shape{rows}, uint32);
    REQUIRE(evaluation_error(x).empty());
    REQUIRE(evaluation_error(parts[0]).empty());
    REQUIRE(evaluation_error(parts[1]).empty());
    REQUIRE(evaluation_error(parts[2]).empty());
    REQUIRE(evaluation_error(rhs).empty());

    auto run_gather = [&](const char* coop_flag, const char* tile_flag) {
      if (coop_flag) setenv("MLX_OMARCHY_GATHER_QMM_COOPMAT16", coop_flag, 1);
      else unsetenv("MLX_OMARCHY_GATHER_QMM_COOPMAT16");
      if (tile_flag) setenv("MLX_OMARCHY_GATHER_QMM_TILE", tile_flag, 1);
      else unsetenv("MLX_OMARCHY_GATHER_QMM_TILE");
      array out = gather_qmm(
          x, parts[0], parts[1], parts[2], std::nullopt, rhs,
          /*transpose=*/true, group_size, bits, "affine", std::nullopt,
          /*sorted_indices=*/true, stream);
      REQUIRE(evaluation_error(out).empty());
      int64_t kernel = omarchy::trace::counters().last_dispatched_kernel.load();
      return std::make_pair(readback_f32(stream, out), kernel);
    };

    auto coop = run_gather("1", nullptr);
    auto ref = run_gather("0", "0");
    auto def = run_gather(nullptr, nullptr);
    unsetenv("MLX_OMARCHY_GATHER_QMM_COOPMAT16");
    unsetenv("MLX_OMARCHY_GATHER_QMM_TILE");

    const int64_t coop_kernel =
        static_cast<int64_t>(omarchy::ComputeKernel::GatherQmmTileAffineCoopmat16F16);
    if (rows >= 16) {
      REQUIRE_EQ(coop.second, coop_kernel);
      CHECK(ref.second != coop_kernel);
    } else {
      CHECK(coop.second != coop_kernel);
    }
    const bool expect_default_coop =
        omarchy::gather_qmm_tile_coopmat16_default_part(caps.device_name) &&
        rows >= 64 && rows >= 8 * experts;
    CHECK_EQ(def.second == coop_kernel, expect_default_coop);

    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < coop.first.size(); ++i) {
      double d = static_cast<double>(coop.first[i]) - static_cast<double>(ref.first[i]);
      double r = static_cast<double>(ref.first[i]);
      num += d * d;
      den += r * r;
    }
    double err = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
    CHECK_MESSAGE(
        err <= tol,
        "GatherQmmTileAffineCoopmat16F16 b=" << bits << " g=" << group_size
            << " rows=" << rows << " n=" << n << " rel_l2=" << err);
  };

  run_affine_case({40, 0, 25, 31}, 130, 128, 64, 4, 0.005);
  run_affine_case({20, 12, 18, 14}, 97, 128, 32, 4, 0.005);
  run_affine_case({24, 16, 12, 12}, 131, 128, 128, 4, 0.005);
  run_affine_case({24, 12, 20, 8}, 129, 128, 64, 8, 0.005);
  run_affine_case({1, 1, 1, 1, 1, 1, 1, 1}, 128, 128, 64, 4, 0.005);
}

TEST_CASE("BlockMaskedMM handles negative-stride operands and float32/bool masks") {
  if (!compute_available() || !cpu::is_available()) {
    return;
  }
  Stream gpu = gpu_stream();
  Stream cpu = new_stream(Device::cpu);

  auto check_close = [&](const array& g, const array& c, const std::string& label) {
    array gf = reshape(g, {static_cast<int>(g.size())}, gpu);
    array cf = reshape(c, {static_cast<int>(c.size())}, cpu);
    eval({gf});
    eval({cf});
    REQUIRE_EQ(gf.size(), cf.size());
    const float* gp = gf.data<float>();
    const float* cp = cf.data<float>();
    for (size_t i = 0; i < gf.size(); ++i) {
      CHECK_MESSAGE(
          std::fabs(gp[i] - cp[i]) <= 1e-3f,
          label << " idx=" << i << " got=" << gp[i] << " want=" << cp[i]);
    }
  };

  // 3D batched shape: batch=2, m=64, k=64, n=64, block_size=32 -> masks [2, 2, 2]
  const int B = 2, M = 64, K = 64, N = 64, BS = 32;
  const int TM = M / BS, TK = K / BS, TN = N / BS;
  std::vector<float> a_vals(B * M * K), b_vals(B * K * N);
  for (size_t i = 0; i < a_vals.size(); ++i) {
    a_vals[i] = std::sin(static_cast<float>(i) * 0.13f) * 0.5f;
  }
  for (size_t i = 0; i < b_vals.size(); ++i) {
    b_vals[i] = std::cos(static_cast<float>(i) * 0.17f) * 0.5f;
  }
  std::vector<float> lm_vals = {1.0f, 0.25f, 0.0f, 0.75f, 0.5f, 1.0f, 0.25f, 0.0f};
  std::vector<float> rm_vals = {0.5f, 1.0f, 0.0f, 0.25f, 1.0f, 0.0f, 0.75f, 0.5f};
  std::vector<float> om_vals = {0.25f, 1.0f, 0.5f, 0.0f, 1.0f, 0.75f, 0.0f, 0.5f};

  array a_base_g(a_vals.begin(), Shape{B, M, K}, float32);
  array b_base_g(b_vals.begin(), Shape{B, K, N}, float32);
  array lm_base_g(lm_vals.begin(), Shape{B, TM, TK}, float32);
  array rm_base_g(rm_vals.begin(), Shape{B, TK, TN}, float32);
  array om_base_g(om_vals.begin(), Shape{B, TM, TN}, float32);
  eval({a_base_g, b_base_g, lm_base_g, rm_base_g, om_base_g});

  // Negative-stride views along batch and matrix axes via as_strided.
  array a_neg_g = as_strided(
      a_base_g, Shape{B, M, K}, Strides{-M * K, K, 1}, (B - 1) * M * K, gpu);
  array b_neg_g = as_strided(
      b_base_g, Shape{B, K, N}, Strides{K * N, -N, 1}, (K - 1) * N, gpu);
  array lm_neg_g = as_strided(
      lm_base_g, Shape{B, TM, TK}, Strides{-TM * TK, TK, 1}, (B - 1) * TM * TK, gpu);
  array rm_neg_g = as_strided(
      rm_base_g, Shape{B, TK, TN}, Strides{TK * TN, -TN, 1}, (TK - 1) * TN, gpu);
  array om_neg_g = as_strided(
      om_base_g, Shape{B, TM, TN}, Strides{-TM * TN, -TN, 1}, (B - 1) * TM * TN + (TM - 1) * TN, gpu);
  eval({a_neg_g, b_neg_g, lm_neg_g, rm_neg_g, om_neg_g});

  // Materialize the negative-stride views on CPU so the reference computes
  // exact ground truth even when upstream CPU BlockMaskedMM assumes positive
  // strides, while GPU receives the raw negative-stride views directly.
  array a_ref_c = contiguous(
      as_strided(a_base_g, Shape{B, M, K}, Strides{-M * K, K, 1}, (B - 1) * M * K, cpu), false, cpu);
  array b_ref_c = contiguous(
      as_strided(b_base_g, Shape{B, K, N}, Strides{K * N, -N, 1}, (K - 1) * N, cpu), false, cpu);
  array lm_ref_c = contiguous(
      as_strided(lm_base_g, Shape{B, TM, TK}, Strides{-TM * TK, TK, 1}, (B - 1) * TM * TK, cpu), false, cpu);
  array rm_ref_c = contiguous(
      as_strided(rm_base_g, Shape{B, TK, TN}, Strides{TK * TN, -TN, 1}, (TK - 1) * TN, cpu), false, cpu);
  array om_ref_c = contiguous(
      as_strided(om_base_g, Shape{B, TM, TN}, Strides{-TM * TN, -TN, 1}, (B - 1) * TM * TN + (TM - 1) * TN, cpu), false, cpu);
  eval({a_ref_c, b_ref_c, lm_ref_c, rm_ref_c, om_ref_c});

  // Case 1: All three float32 masks + negative-stride operands.
  check_close(
      block_masked_mm(a_neg_g, b_neg_g, BS, om_neg_g, lm_neg_g, rm_neg_g, gpu),
      block_masked_mm(a_ref_c, b_ref_c, BS, om_ref_c, lm_ref_c, rm_ref_c, cpu),
      "BlockMaskedMM 3D neg-stride a/b and float32 masks");

  // Case 2: Out mask only with negative-stride float32 out_mask.
  check_close(
      block_masked_mm(a_base_g, b_base_g, BS, om_neg_g, std::nullopt, std::nullopt, gpu),
      block_masked_mm(a_base_g, b_base_g, BS, om_ref_c, std::nullopt, std::nullopt, cpu),
      "BlockMaskedMM 3D neg-stride float32 out_mask only");

  // Case 3: Bool masks with negative strides + negative-stride operands.
  array lm_bool_g = astype(lm_neg_g, bool_, gpu);
  array rm_bool_g = astype(rm_neg_g, bool_, gpu);
  array om_bool_g = astype(om_neg_g, bool_, gpu);
  eval({lm_bool_g, rm_bool_g, om_bool_g});
  array lm_bneg_g = as_strided(
      lm_bool_g, Shape{B, TM, TK}, Strides{-TM * TK, TK, 1}, (B - 1) * TM * TK, gpu);
  array rm_bneg_g = as_strided(
      rm_bool_g, Shape{B, TK, TN}, Strides{TK * TN, -TN, 1}, (TK - 1) * TN, gpu);
  array om_bneg_g = as_strided(
      om_bool_g, Shape{B, TM, TN}, Strides{-TM * TN, TN, 1}, (B - 1) * TM * TN, gpu);
  array lm_bref_c = contiguous(
      as_strided(lm_bool_g, Shape{B, TM, TK}, Strides{-TM * TK, TK, 1}, (B - 1) * TM * TK, cpu), false, cpu);
  array rm_bref_c = contiguous(
      as_strided(rm_bool_g, Shape{B, TK, TN}, Strides{TK * TN, -TN, 1}, (TK - 1) * TN, cpu), false, cpu);
  array om_bref_c = contiguous(
      as_strided(om_bool_g, Shape{B, TM, TN}, Strides{-TM * TN, TN, 1}, (B - 1) * TM * TN, cpu), false, cpu);
  eval({lm_bneg_g, rm_bneg_g, om_bneg_g});
  eval({lm_bref_c, rm_bref_c, om_bref_c});
  check_close(
      block_masked_mm(a_neg_g, b_neg_g, BS, om_bneg_g, lm_bneg_g, rm_bneg_g, gpu),
      block_masked_mm(a_ref_c, b_ref_c, BS, om_bref_c, lm_bref_c, rm_bref_c, cpu),
      "BlockMaskedMM 3D neg-stride a/b and bool masks");
}

TEST_CASE("Matmul and AddMM handle negative batch strides") {
  if (!gpu::is_available() || !cpu::is_available()) {
    return;
  }
  Stream gpu_s = new_stream(Device::gpu);
  Stream cpu_s = new_stream(Device::cpu);
  const auto& caps = omarchy::device(0).capabilities();

  auto make_vec = [](size_t n, int seed) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) {
      v[i] = 0.25f * std::sin(static_cast<float>(i * 13 + seed) * 0.17f);
    }
    return v;
  };
  auto check_close = [&](const array& got_arr, const array& ref_arr, float tol, const char* label) {
    array gf = astype(got_arr, float32, gpu_s);
    array rf = astype(ref_arr, float32, cpu_s);
    gf.eval();
    rf.eval();
    const float* gp = gf.data<float>();
    const float* rp = rf.data<float>();
    REQUIRE_EQ(gf.size(), rf.size());
    float max_diff = 0.0f;
    for (size_t i = 0; i < gf.size(); ++i) {
      max_diff = std::max(max_diff, std::fabs(gp[i] - rp[i]));
    }
    CHECK_MESSAGE(max_diff <= tol, label << " max_diff=" << max_diff);
  };

  auto a3_h = make_vec(3 * 4 * 5, 1);
  auto b3_h = make_vec(3 * 5 * 6, 2);
  auto c3_h = make_vec(3 * 4 * 6, 3);
  auto a4_h = make_vec(2 * 3 * 4 * 5, 4);
  auto b4_h = make_vec(1 * 3 * 5 * 6, 5);

  struct DtCase {
    Dtype dt;
    float tol;
    const char* name;
  };
  std::vector<DtCase> cases = {{float32, 1e-4f, "f32"}};
  if (caps.storage_buffer_16bit_access && caps.shader_float16) {
    cases.push_back({float16, 2e-2f, "f16"});
  }
  if (caps.storage_buffer_16bit_access) {
    cases.push_back({bfloat16, 5e-2f, "bf16"});
  }

  for (const auto& c : cases) {
    array a3 = astype(array(a3_h.data(), Shape{3, 4, 5}, float32), c.dt, cpu_s);
    array b3 = astype(array(b3_h.data(), Shape{3, 5, 6}, float32), c.dt, cpu_s);
    array c3 = astype(array(c3_h.data(), Shape{3, 4, 6}, float32), c.dt, cpu_s);
    a3.eval();
    b3.eval();
    c3.eval();

    array a3_rev = slice(a3, {2, 0, 0}, {-4, 4, 5}, {-1, 1, 1}, cpu_s);
    array b3_rev = slice(b3, {2, 0, 0}, {-4, 5, 6}, {-1, 1, 1}, cpu_s);
    array c3_rev = slice(c3, {2, 0, 0}, {-4, 4, 6}, {-1, 1, 1}, cpu_s);
    array a3_rev_both = slice(a3, {2, 3, 0}, {-4, -5, 5}, {-1, -1, 1}, cpu_s);

    check_close(matmul(a3_rev, b3, gpu_s), matmul(a3_rev, b3, cpu_s), c.tol, c.name);
    check_close(matmul(a3, b3_rev, gpu_s), matmul(a3, b3_rev, cpu_s), c.tol, c.name);
    check_close(matmul(a3_rev_both, b3_rev, gpu_s), matmul(a3_rev_both, b3_rev, cpu_s), c.tol, c.name);
    check_close(
        addmm(c3_rev, a3_rev, b3_rev, 1.0f, 1.0f, gpu_s),
        addmm(c3_rev, a3_rev, b3_rev, 1.0f, 1.0f, cpu_s),
        c.tol,
        c.name);

    array a4 = astype(array(a4_h.data(), Shape{2, 3, 4, 5}, float32), c.dt, cpu_s);
    array b4 = astype(array(b4_h.data(), Shape{1, 3, 5, 6}, float32), c.dt, cpu_s);
    a4.eval();
    b4.eval();
    array a4_rev = slice(a4, {1, 2, 0, 0}, {-3, -4, 4, 5}, {-1, -1, 1, 1}, cpu_s);
    array b4_rev = slice(b4, {0, 2, 0, 0}, {1, -4, 5, 6}, {1, -1, 1, 1}, cpu_s);
    check_close(matmul(a4_rev, b4_rev, gpu_s), matmul(a4_rev, b4_rev, cpu_s), c.tol, c.name);

    array za = zeros(Shape{2, 0, 5}, c.dt, cpu_s);
    array zb = zeros(Shape{2, 5, 6}, c.dt, cpu_s);
    za.eval();
    zb.eval();
    array za_rev = slice(za, {1, 0, 0}, {-3, 0, 5}, {-1, 1, 1}, cpu_s);
    array zb_rev = slice(zb, {1, 0, 0}, {-3, 5, 6}, {-1, 1, 1}, cpu_s);
    array zout = matmul(za_rev, zb_rev, gpu_s);
    zout.eval();
    CHECK_EQ(zout.shape(), Shape{2, 0, 6});
  }
}
