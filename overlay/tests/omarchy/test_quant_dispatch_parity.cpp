// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT
//
// Metal/Vulkan quantization kernel dispatch parity
// (overlay/tests/omarchy/quant_dispatch_parity.json,
// scripts/ci/quant_dispatch_parity.py, docs/parity-contract.md section 10).
//
// One TEST_CASE per table row: every served weight format (affine Q4,
// affine Q8, dense BF16), both weight layouts, and both row classes (decode:
// one row, prefill: many rows). Each case runs the operand through the
// Omarchy backend and values it against an f64 host reference. The gate's
// `run` mode reads the dispatch of each case from its
// MLX_OMARCHY_STEP_TIMELINE file and holds it to the row: Metal runs the
// operand class as a vector kernel or as a GEMM, and the Omarchy backend
// must dispatch the matching ComputeKernel family, never a dense matmul
// behind a dequantize or the reverse.
//
// Run standalone on hardware with MLX_OMARCHY_ALLOW_NON_APPLE=1 set on a
// development machine; the per-case dispatch line is printed for receipts.

#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest/doctest.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <optional>
#include <random>
#include <string>
#include <vector>

#include "mlx/backend/gpu/device_info.h"
#include "mlx/backend/omarchy/compute.h"
#include "mlx/backend/omarchy/device.h"
#include "mlx/backend/omarchy/encoder.h"
#include "mlx/backend/omarchy/trace.h"
#include "mlx/device.h"
#include "mlx/ops.h"
#include "mlx/stream.h"
#include "mlx/transforms.h"

using namespace mlx::core;

namespace {

// Operand shapes shared by every row (the table's `shapes`): k is a multiple
// of every affine group size and of every pack width, so one shape serves
// Q4 and Q8 at groups 32, 64 and 128.
constexpr int kK = 128;
constexpr int kN = 128;
constexpr int kDecodeM = 1;
constexpr int kPrefillM = 64;

void skip(const char* reason) {
  std::cout << "Skipping: " << reason << "\n";
}

Stream gpu_stream() {
  set_default_device(Device::gpu);
  return new_stream(Device::gpu);
}

bool compute_available() {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device (set MLX_OMARCHY_ALLOW_NON_APPLE=1"
         " on a development machine).");
    return false;
  }
  return true;
}

bool bf16_available() {
  const auto& caps = omarchy::device(0).capabilities();
  if (!caps.shader_int16 || !caps.storage_buffer_16bit_access) {
    skip("the device drops the 16-bit path, so no bf16 tensor can be built");
    return false;
  }
  return true;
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

// Round values through a 16-bit dtype on the device so the host reference
// sees what the kernel sees.
std::vector<float> round_trip(
    const Stream& stream,
    const std::vector<float>& values,
    Dtype dtype) {
  array device(values.begin(), Shape{static_cast<int>(values.size())}, float32);
  return readback_f32(
      stream, astype(astype(device, dtype, stream), float32, stream));
}

struct HostQuantizedWeights {
  std::vector<uint32_t> words;
  std::vector<float> scales;
  std::vector<float> biases;
};

// Host affine quantizer matching the upstream affine_quantize kernel (the
// construction test_matmul_family.cpp and test_capability_simulation.cpp
// use): each row of the dequantized [rows, cols] matrix is quantized along
// cols in groups of `group_size` and packed little-endian into words.
HostQuantizedWeights host_affine_quantize(
    const std::vector<float>& matrix,
    int rows,
    int cols,
    int group_size,
    int bits) {
  HostQuantizedWeights result;
  int groups = cols / group_size;
  int pack = 32 / bits;
  int words_per_row = cols / pack;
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
        result.words[row * words_per_row + col / pack] |=
            code << ((col % pack) * bits);
      }
    }
  }
  return result;
}

// Double-precision host product of x [m, k] with the dequantized weight.
// transpose: the weight was quantized as [n, k] rows (the stored [N, K]
// weight, the decode layout); otherwise as [k, n] rows (the stored [K, N]
// weight, packed along its last axis).
std::vector<float> host_quantized_matmul(
    const HostQuantizedWeights& w,
    const std::vector<float>& x,
    int m,
    int n,
    int k,
    int group_size,
    int bits,
    bool transpose) {
  int pack = 32 / bits;
  int groups = transpose ? k / group_size : n / group_size;
  const int width = transpose ? k : n; // columns of one quantized row
  uint32_t mask = (1u << bits) - 1u;
  std::vector<float> out(static_cast<size_t>(m) * n);
  for (int row = 0; row < m; ++row) {
    for (int column = 0; column < n; ++column) {
      double acc = 0.0;
      for (int inner = 0; inner < k; ++inner) {
        const int outer = transpose ? column : inner;
        const int position = transpose ? inner : column;
        uint32_t code =
            (w.words[static_cast<size_t>(outer) * (width / pack) + position / pack] >>
             ((position % pack) * bits)) &
            mask;
        double dequant = static_cast<double>(code) *
                w.scales[static_cast<size_t>(outer) * groups + position / group_size] +
            w.biases[static_cast<size_t>(outer) * groups + position / group_size];
        acc += static_cast<double>(x[row * k + inner]) * dequant;
      }
      out[row * n + column] = static_cast<float>(acc);
    }
  }
  return out;
}

// The bf16 envelope the capability-simulation qmm cases use: k-step f32
// rounding plus one bf16 storage rounding of the output, scaled by the
// output magnitude.
void expect_within_bf16_bound(
    const std::vector<float>& device,
    const std::vector<float>& expected,
    int k) {
    REQUIRE_EQ(device.size(), expected.size());
    double out_max = 0.0;
    double max_diff = 0.0;
    for (size_t i = 0; i < device.size(); ++i) {
      REQUIRE(std::isfinite(device[i]));
      out_max = std::max(out_max, std::fabs(static_cast<double>(device[i])));
      max_diff = std::max(
          max_diff,
          std::fabs(static_cast<double>(device[i]) - expected[i]));
    }
    const double m_bound = std::max(out_max * 2.0, 1.0);
    const double bound = (3.0 * k + 1.0) * m_bound * std::ldexp(1.0, -23) +
        m_bound * std::ldexp(1.0, -8);
    INFO("max_diff ", max_diff, " bound ", bound);
    CHECK(max_diff <= bound);
}

void report(
    const char* id,
    const Stream& stream,
    const std::vector<float>& got,
    const std::vector<float>& expected,
    int k) {
  omarchy::get_command_encoder(stream).synchronize();
  expect_within_bf16_bound(got, expected, k);
  const int64_t kernel =
      omarchy::trace::counters().last_dispatched_kernel.load();
  std::cout << "[quant-dispatch-parity] " << id << " device=\""
            << omarchy::device(0).capabilities().device_name
            << "\" last_kernel=" << kernel << " max_abs="
            << [&] {
                 double peak = 0.0;
                 for (float v : got) {
                   peak = std::max(peak, std::fabs(static_cast<double>(v)));
                 }
                 return peak;
               }()
            << "\n";
}

// One affine row: x [m, k] bf16 against a quantized weight at (bits,
// group_size) in the given layout, valued against the f64 host reference.
void run_affine(
    const char* id,
    int bits,
    int group_size,
    bool transpose,
    int m) {
  if (!compute_available() || !bf16_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const int weight_rows = transpose ? kN : kK; // quantized along its last axis
  const int weight_cols = transpose ? kK : kN;
  std::mt19937 gen(2026);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
  std::vector<float> matrix(static_cast<size_t>(weight_rows) * weight_cols);
  std::vector<float> x_values(static_cast<size_t>(m) * kK);
  for (auto& v : matrix) {
    v = dist(gen);
  }
  for (auto& v : x_values) {
    v = dist(gen);
  }
  auto host = host_affine_quantize(matrix, weight_rows, weight_cols, group_size, bits);
  HostQuantizedWeights rounded = host;
  rounded.scales = round_trip(stream, host.scales, bfloat16);
  rounded.biases = round_trip(stream, host.biases, bfloat16);
  auto x_rt = round_trip(stream, x_values, bfloat16);
  auto expected = host_quantized_matmul(
      rounded, x_rt, m, kN, kK, group_size, bits, transpose);

  array x(x_rt.begin(), Shape{m, kK}, bfloat16);
  array w_words(
      host.words.begin(),
      Shape{weight_rows, weight_cols * bits / 32},
      uint32);
  array scales(
      rounded.scales.begin(),
      Shape{weight_rows, weight_cols / group_size},
      bfloat16);
  array biases(
      rounded.biases.begin(),
      Shape{weight_rows, weight_cols / group_size},
      bfloat16);
  array out = quantized_matmul(
      x, w_words, scales, biases, transpose, group_size, bits, "affine",
      std::nullopt, stream);
  std::string error = evaluation_error(out);
  REQUIRE_MESSAGE(error.empty(), error);
  report(id, stream, readback_f32(stream, out), expected, kK);
}

// One dense row: x [m, k] bf16 against a bf16 weight in the given layout,
// valued against the f64 host reference.
void run_dense(const char* id, bool transpose, int m) {
  if (!compute_available() || !bf16_available()) {
    return;
  }
  Stream stream = gpu_stream();
  std::mt19937 gen(2027);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
  std::vector<float> x_values(static_cast<size_t>(m) * kK);
  std::vector<float> w_values(static_cast<size_t>(kN) * kK);
  for (auto& v : x_values) {
    v = dist(gen);
  }
  for (auto& v : w_values) {
    v = dist(gen);
  }
  auto x_rt = round_trip(stream, x_values, bfloat16);
  auto w_rt = round_trip(stream, w_values, bfloat16);
  // transpose: the weight is stored [N, K], the served bf16 layout, and is
  // multiplied as its own transpose (W[n, k] = w_rt[n * K + k]); otherwise
  // it is stored [K, N] (W[k, n] = w_rt[k * N + n]).
  std::vector<float> expected(static_cast<size_t>(m) * kN);
  for (int row = 0; row < m; ++row) {
    for (int column = 0; column < kN; ++column) {
      double acc = 0.0;
      for (int inner = 0; inner < kK; ++inner) {
        const size_t w_index = transpose
            ? static_cast<size_t>(column) * kK + inner
            : static_cast<size_t>(inner) * kN + column;
        acc += static_cast<double>(x_rt[row * kK + inner]) * w_rt[w_index];
      }
      expected[row * kN + column] = static_cast<float>(acc);
    }
  }

  array x(x_rt.begin(), Shape{m, kK}, bfloat16);
  array wStored(
      w_rt.begin(), transpose ? Shape{kN, kK} : Shape{kK, kN}, bfloat16);
  // The parameter hides mlx::core::transpose, hence the qualified call.
  array out = transpose ? matmul(x, mlx::core::transpose(wStored, {1, 0}, stream), stream)
                        : matmul(x, wStored, stream);
  std::string error = evaluation_error(out);
  REQUIRE_MESSAGE(error.empty(), error);
  report(id, stream, readback_f32(stream, out), expected, kK);
}

} // namespace

// DOCTEST_CONFIG_IMPLEMENT leaves main() to the translation unit (the
// sibling suites do the same).
int main(int argc, char** argv) {
  doctest::Context ctx;
  ctx.applyCommandLine(argc, argv);
  return ctx.run();
}

// Affine Q4, transposed weight (the decode layout), both row classes.
TEST_CASE("quant dispatch parity: affine q4 g32 transposed decode bf16") {
  run_affine("q4-g32-t-decode", 4, 32, true, kDecodeM);
}
TEST_CASE("quant dispatch parity: affine q4 g32 transposed prefill bf16") {
  run_affine("q4-g32-t-prefill", 4, 32, true, kPrefillM);
}
TEST_CASE("quant dispatch parity: affine q4 g64 transposed decode bf16") {
  run_affine("q4-g64-t-decode", 4, 64, true, kDecodeM);
}
TEST_CASE("quant dispatch parity: affine q4 g64 transposed prefill bf16") {
  run_affine("q4-g64-t-prefill", 4, 64, true, kPrefillM);
}
TEST_CASE("quant dispatch parity: affine q4 g128 transposed decode bf16") {
  run_affine("q4-g128-t-decode", 4, 128, true, kDecodeM);
}
TEST_CASE("quant dispatch parity: affine q4 g128 transposed prefill bf16") {
  run_affine("q4-g128-t-prefill", 4, 128, true, kPrefillM);
}

// Affine Q8, transposed weight, both row classes.
TEST_CASE("quant dispatch parity: affine q8 g32 transposed decode bf16") {
  run_affine("q8-g32-t-decode", 8, 32, true, kDecodeM);
}
TEST_CASE("quant dispatch parity: affine q8 g32 transposed prefill bf16") {
  run_affine("q8-g32-t-prefill", 8, 32, true, kPrefillM);
}
TEST_CASE("quant dispatch parity: affine q8 g64 transposed decode bf16") {
  run_affine("q8-g64-t-decode", 8, 64, true, kDecodeM);
}
TEST_CASE("quant dispatch parity: affine q8 g64 transposed prefill bf16") {
  run_affine("q8-g64-t-prefill", 8, 64, true, kPrefillM);
}
TEST_CASE("quant dispatch parity: affine q8 g128 transposed decode bf16") {
  run_affine("q8-g128-t-decode", 8, 128, true, kDecodeM);
}
TEST_CASE("quant dispatch parity: affine q8 g128 transposed prefill bf16") {
  run_affine("q8-g128-t-prefill", 8, 128, true, kPrefillM);
}

// Affine Q4 and Q8, non-transposed weight (packed along N), group 64.
TEST_CASE("quant dispatch parity: affine q4 g64 non-transposed decode bf16") {
  run_affine("q4-g64-n-decode", 4, 64, false, kDecodeM);
}
TEST_CASE("quant dispatch parity: affine q4 g64 non-transposed prefill bf16") {
  run_affine("q4-g64-n-prefill", 4, 64, false, kPrefillM);
}
TEST_CASE("quant dispatch parity: affine q8 g64 non-transposed decode bf16") {
  run_affine("q8-g64-n-decode", 8, 64, false, kDecodeM);
}
TEST_CASE("quant dispatch parity: affine q8 g64 non-transposed prefill bf16") {
  run_affine("q8-g64-n-prefill", 8, 64, false, kPrefillM);
}

// Dense BF16 weights, both layouts, both row classes.
TEST_CASE("quant dispatch parity: dense bf16 transposed decode bf16") {
  run_dense("bf16-t-decode", true, kDecodeM);
}
TEST_CASE("quant dispatch parity: dense bf16 transposed prefill bf16") {
  run_dense("bf16-t-prefill", true, kPrefillM);
}
TEST_CASE("quant dispatch parity: dense bf16 non-transposed decode bf16") {
  run_dense("bf16-n-decode", false, kDecodeM);
}
TEST_CASE("quant dispatch parity: dense bf16 non-transposed prefill bf16") {
  run_dense("bf16-n-prefill", false, kPrefillM);
}


TEST_CASE("Q4 Q8 KV page strides match dense BF16 dequantization bit-exactly") {
  if (!compute_available() || !bf16_available()) {
    return;
  }
  // Different batch/head/page extents and distinct typed offsets/pitches
  // expose mistakes in logical->physical row and slab address calculation.
  constexpr int b = 2, h = 3, pages = 5, t = 7, d = 128;
  const auto stream = gpu_stream();
  struct Env {
    const char* key = "MLX_OMARCHY_KV_PAGE_DEQUANT";
    std::optional<std::string> previous;
    Env() {
      if (const char* value = std::getenv(key)) {
        previous = value;
      }
      setenv(key, "1", 1);
    }
    ~Env() {
      if (previous) {
        setenv(key, previous->c_str(), 1);
      } else {
        unsetenv(key);
      }
    }
  } enable;
  for (const int bits : {4, 8}) {
    CAPTURE(bits);
    const int width = d * bits / 32;
    const int groups = d / 64;
    const int packed_stride = b * h * t * width + 32;
    const int scale_stride = b * h * t * groups + 12;
    const int bias_stride = b * h * t * groups + 19;
    std::vector<uint32_t> codes(11 + pages * packed_stride);
    std::vector<float> scales(17 + pages * scale_stride);
    std::vector<float> biases(7 + pages * bias_stride);
    for (size_t i = 0; i < codes.size(); ++i) {
      codes[i] = static_cast<uint32_t>(i * 0x9e3779b9u);
    }
    for (size_t i = 0; i < scales.size(); ++i) {
      scales[i] = static_cast<float>(i % 79 + 1) * 0.0078125f;
    }
    for (size_t i = 0; i < biases.size(); ++i) {
      biases[i] = static_cast<float>(static_cast<int>(i % 33) - 16) * 0.125f;
    }
    const auto view = [&](array flat, int cols, int pitch, int offset) {
      return as_strided(
          flat, {b, h, pages, t, cols}, {h * t * cols, t * cols, pitch, cols, 1},
          offset, stream);
    };
    auto w = view(array(codes.begin(), {static_cast<int>(codes.size())}, uint32),
                  width, packed_stride, 11);
    auto s = view(array(scales.begin(), {static_cast<int>(scales.size())}, bfloat16),
                  groups, scale_stride, 17);
    auto v = view(array(biases.begin(), {static_cast<int>(biases.size())}, bfloat16),
                  groups, bias_stride, 7);
    auto got = readback_f32(stream, dequantize(w, s, v, 64, bits, "affine", {}, {}, stream));
    auto expect = readback_f32(
        stream,
        dequantize(contiguous(w, false, stream), contiguous(s, false, stream),
                   contiguous(v, false, stream), 64, bits, "affine", {}, {}, stream));
    REQUIRE(got.size() == static_cast<size_t>(b * h * pages * t * d));
    REQUIRE(got.size() == expect.size());
    CHECK(std::memcmp(got.data(), expect.data(), got.size() * sizeof(float)) == 0);
  }
}
