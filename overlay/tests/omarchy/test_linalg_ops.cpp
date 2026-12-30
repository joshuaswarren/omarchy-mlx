// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT
//
// Wave 7: linear algebra. Cholesky, Inverse, LUF, QRF, Eigh, and SVD
// valued against host double-precision references and reconstruction
// identities computed in this file (L L^T = A, A A^-1 = I, QR = A,
// A V = V diag(w), U diag(S) Vt = A), batched and wide/tall shapes
// included, plus named-error pins for the refusal paths: non-PD
// Cholesky, singular Inverse, singular LUF, complex64, and the Eig
// gate. The eigvalsh, pinv, and svd value tests pin the 2026-09-02
// fixes for the values-only identity clobber, the uninitialized V
// accumulator, and the Jacobi rotation skip that stalled pairs whose
// cosine rounded to 1.0f.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "mlx/backend/gpu/device_info.h"
#include "mlx/backend/omarchy/compute.h"
#include "mlx/backend/omarchy/device.h"
#include "mlx/backend/omarchy/encoder.h"
#include "mlx/device.h"
#include "mlx/linalg.h"
#include "mlx/ops.h"
#include "mlx/stream.h"

using namespace mlx::core;

namespace {

void skip(const char* reason) {
  std::cout << "Skipping: " << reason << "\n";
}

Stream gpu_stream() {
  set_default_device(Device::gpu);
  return new_stream(Device::gpu);
}

bool compute_available() {
  if (!gpu::is_available()) {
    skip(
        "no qualifying Vulkan device (set MLX_OMARCHY_ALLOW_NON_APPLE=1 on"
        " a development machine).");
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

// Element check with a relative-plus-absolute tolerance against the host
// double reference.
void expect_close(
    const std::vector<float>& device,
    const std::vector<double>& expected,
    double tol,
    const std::string& label) {
  REQUIRE_EQ(device.size(), expected.size());
  for (size_t i = 0; i < expected.size(); ++i) {
    double diff = std::abs(static_cast<double>(device[i]) - expected[i]);
    CHECK_MESSAGE(
        diff <= tol + tol * std::abs(expected[i]),
        label,
        " index ",
        i,
        ": device ",
        device[i],
        " vs host ",
        expected[i]);
  }
}

// doctest forbids operator&& inside CHECK expressions, so needle checks
// go through this helper.
bool contains_all(
    const std::string& text,
    std::initializer_list<const char*> needles) {
  for (const char* needle : needles) {
    if (text.find(needle) == std::string::npos) {
      return false;
    }
  }
  return true;
}

void expect_close(
    const std::vector<float>& device,
    const std::vector<float>& expected,
    double tol,
    const std::string& label) {
  expect_close(
      device,
      std::vector<double>(expected.begin(), expected.end()),
      tol,
      label);
}

using HostMatrix = std::vector<double>;

HostMatrix host_matmul(
    const HostMatrix& a,
    const HostMatrix& b,
    int rows_a,
    int cols_a,
    int cols_b) {
  HostMatrix out(rows_a * cols_b, 0.0);
  for (int i = 0; i < rows_a; ++i) {
    for (int j = 0; j < cols_b; ++j) {
      double sum = 0.0;
      for (int l = 0; l < cols_a; ++l) {
        sum += a[i * cols_a + l] * b[l * cols_b + j];
      }
      out[i * cols_b + j] = sum;
    }
  }
  return out;
}

HostMatrix host_transpose(const HostMatrix& a, int rows, int cols) {
  HostMatrix out(rows * cols, 0.0);
  for (int i = 0; i < rows; ++i) {
    for (int j = 0; j < cols; ++j) {
      out[j * rows + i] = a[i * cols + j];
    }
  }
  return out;
}

// Host Cholesky-Banachiewicz, lower triangular.
HostMatrix host_cholesky(const HostMatrix& a, int n) {
  HostMatrix l(n * n, 0.0);
  for (int j = 0; j < n; ++j) {
    double d = a[j * n + j];
    for (int k = 0; k < j; ++k) {
      d -= l[j * n + k] * l[j * n + k];
    }
    l[j * n + j] = std::sqrt(d);
    for (int i = j + 1; i < n; ++i) {
      double s = a[i * n + j];
      for (int k = 0; k < j; ++k) {
        s -= l[i * n + k] * l[j * n + k];
      }
      l[i * n + j] = s / l[j * n + j];
    }
  }
  return l;
}

// A well-conditioned SPD matrix: B^T B + n I from a fixed stream.
HostMatrix host_spd(std::mt19937& gen, int n) {
  std::uniform_real_distribution<double> dist(-1.0, 1.0);
  HostMatrix b(n * n);
  for (auto& value : b) {
    value = dist(gen);
  }
  HostMatrix bt = host_transpose(b, n, n);
  HostMatrix a = host_matmul(bt, b, n, n, n);
  for (int i = 0; i < n; ++i) {
    a[i * n + i] += n;
  }
  return a;
}

// Strictly diagonally dominant, so nonsingular by construction.
HostMatrix host_diag_dominant(std::mt19937& gen, int n) {
  std::uniform_real_distribution<double> dist(-1.0, 1.0);
  HostMatrix a(n * n);
  for (auto& value : a) {
    value = dist(gen);
  }
  for (int i = 0; i < n; ++i) {
    double row_abs = 0.0;
    for (int j = 0; j < n; ++j) {
      row_abs += std::abs(a[i * n + j]);
    }
    a[i * n + i] = row_abs + 1.0;
  }
  return a;
}

// Host cyclic Jacobi for a symmetric matrix in double precision: the
// independent eigenvalue reference for the device kernels. Ascending.
HostMatrix host_sym_eigvals(const HostMatrix& a, int n) {
  HostMatrix w = a;
  for (int sweep = 0; sweep < 100; ++sweep) {
    double off = 0.0;
    for (int p = 0; p < n; ++p) {
      for (int q = p + 1; q < n; ++q) {
        off += w[p * n + q] * w[p * n + q];
      }
    }
    if (off < 1e-26) {
      break;
    }
    for (int p = 0; p < n; ++p) {
      for (int q = p + 1; q < n; ++q) {
        double apq = w[p * n + q];
        if (std::abs(apq) < 1e-15) {
          w[p * n + q] = 0.0;
          w[q * n + p] = 0.0;
          continue;
        }
        double tau = (w[q * n + q] - w[p * n + p]) / (2.0 * apq);
        double t = (tau >= 0.0)
            ? 1.0 / (tau + std::sqrt(1.0 + tau * tau))
            : -1.0 / (-tau + std::sqrt(1.0 + tau * tau));
        double c = 1.0 / std::sqrt(1.0 + t * t);
        double s = t * c;
        for (int i = 0; i < n; ++i) {
          double x = w[i * n + p];
          double y = w[i * n + q];
          w[i * n + p] = c * x - s * y;
          w[i * n + q] = s * x + c * y;
        }
        for (int j = 0; j < n; ++j) {
          double x = w[p * n + j];
          double y = w[q * n + j];
          w[p * n + j] = c * x - s * y;
          w[q * n + j] = s * x + c * y;
        }
      }
    }
  }
  HostMatrix vals(n);
  for (int i = 0; i < n; ++i) {
    vals[i] = w[i * n + i];
  }
  std::sort(vals.begin(), vals.end());
  return vals;
}

HostMatrix host_identity(int n) {
  HostMatrix out(n * n, 0.0);
  for (int i = 0; i < n; ++i) {
    out[i * n + i] = 1.0;
  }
  return out;
}

std::vector<float> to_float(const HostMatrix& a) {
  return std::vector<float>(a.begin(), a.end());
}

array device_matrix(
    const Stream& stream,
    const std::vector<double>& values,
    Shape shape) {
  std::vector<float> flat(values.begin(), values.end());
  array out(flat.begin(), shape, float32);
  return astype(out, float32, stream);
}

HostMatrix reshape(
    const std::vector<float>& flat,
    size_t offset,
    int rows,
    int cols) {
  HostMatrix out(rows * cols);
  for (int i = 0; i < rows * cols; ++i) {
    out[i] = static_cast<double>(flat[offset + i]);
  }
  return out;
}

} // namespace

TEST_CASE("cholesky lower matches host reference") {
  if (!compute_available()) {
    return;
  }
  auto stream = gpu_stream();
  for (int n : {4, 6}) {
    std::mt19937 gen(100 + n);
    HostMatrix a = host_spd(gen, n);
    HostMatrix host_l = host_cholesky(a, n);
    array device = device_matrix(stream, a, Shape{n, n});
    array factor = linalg::cholesky(device, /*upper=*/false, stream);
    expect_close(
        readback_f32(stream, factor),
        host_l,
        2e-5,
        "cholesky lower n=" + std::string(std::to_string(n)));
    // The opposite triangle is exactly zero.
    auto flat = readback_f32(stream, factor);
    for (int i = 0; i < n; ++i) {
      for (int j = i + 1; j < n; ++j) {
        CHECK_EQ(flat[i * n + j], 0.0f);
      }
    }
  }
}

TEST_CASE("cholesky upper is the transposed factor") {
  if (!compute_available()) {
    return;
  }
  auto stream = gpu_stream();
  std::mt19937 gen(42);
  int n = 5;
  HostMatrix a = host_spd(gen, n);
  HostMatrix host_l = host_cholesky(a, n);
  HostMatrix host_u = host_transpose(host_l, n, n);
  array device = device_matrix(stream, a, Shape{n, n});
  array factor = linalg::cholesky(device, /*upper=*/true, stream);
  auto flat = readback_f32(stream, factor);
  expect_close(flat, host_u, 2e-5, "cholesky upper");
  // A = U^T U.
  HostMatrix u(flat.begin(), flat.end());
  HostMatrix ut = host_transpose(u, n, n);
  HostMatrix product = host_matmul(ut, u, n, n, n);
  expect_close(to_float(product), a, 1e-4, "cholesky upper reconstruction");
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < i; ++j) {
      CHECK_EQ(flat[i * n + j], 0.0f);
    }
  }
}

TEST_CASE("cholesky batched") {
  if (!compute_available()) {
    return;
  }
  auto stream = gpu_stream();
  std::mt19937 gen(7);
  int n = 3;
  HostMatrix a0 = host_spd(gen, n);
  HostMatrix a1 = host_spd(gen, n);
  HostMatrix both(a0);
  both.insert(both.end(), a1.begin(), a1.end());
  array device = device_matrix(stream, both, Shape{2, n, n});
  array factor = linalg::cholesky(device, /*upper=*/false, stream);
  auto flat = readback_f32(stream, factor);
  REQUIRE_EQ(flat.size(), static_cast<size_t>(2 * n * n));
  expect_close(
      to_float(reshape(flat, 0, n, n)), host_cholesky(a0, n), 2e-5, "batch 0");
  expect_close(
      to_float(reshape(flat, n * n, n, n)),
      host_cholesky(a1, n),
      2e-5,
      "batch 1");
}

TEST_CASE("cholesky rejects a non-positive-definite matrix") {
  if (!compute_available()) {
    return;
  }
  auto stream = gpu_stream();
  HostMatrix a = {1.0, 2.0, 2.0, 1.0}; // eigenvalues -1 and 3
  array device = device_matrix(stream, a, Shape{2, 2});
  auto error = evaluation_error(linalg::cholesky(device, false, stream));
  CHECK_MESSAGE(
      contains_all(error, {"Cholesky", "positive definite"}),
      "unexpected error: ",
      error);
}

TEST_CASE("cholesky rejects float16 at the API layer") {
  if (!compute_available()) {
    return;
  }
  auto stream = gpu_stream();
  std::mt19937 gen(3);
  HostMatrix a = host_spd(gen, 3);
  array device = device_matrix(stream, a, Shape{3, 3});
  array half = astype(device, float16, stream);
  std::string error;
  try {
    linalg::cholesky(half, false, stream).eval();
  } catch (const std::exception& caught) {
    error = caught.what();
  }
  CHECK_MESSAGE(
      contains_all(error, {"[linalg::cholesky]", "float16"}),
      "unexpected error: ",
      error);
}

TEST_CASE("inverse general satisfies A A^-1 = I") {
  if (!compute_available()) {
    return;
  }
  auto stream = gpu_stream();
  for (int n : {3, 5}) {
    std::mt19937 gen(200 + n);
    HostMatrix a = host_diag_dominant(gen, n);
    array device = device_matrix(stream, a, Shape{n, n});
    array inv = linalg::inv(device, stream);
    auto flat = readback_f32(stream, inv);
    HostMatrix product =
        host_matmul(a, HostMatrix(flat.begin(), flat.end()), n, n, n);
    expect_close(
        to_float(product),
        host_identity(n),
        1e-4,
        "inverse n=" + std::string(std::to_string(n)));
  }
}

TEST_CASE("inverse batched") {
  if (!compute_available()) {
    return;
  }
  auto stream = gpu_stream();
  std::mt19937 gen(11);
  int n = 2;
  HostMatrix a0 = host_diag_dominant(gen, n);
  HostMatrix a1 = host_diag_dominant(gen, n);
  HostMatrix both(a0);
  both.insert(both.end(), a1.begin(), a1.end());
  array device = device_matrix(stream, both, Shape{2, n, n});
  array inv = linalg::inv(device, stream);
  auto flat = readback_f32(stream, inv);
  REQUIRE_EQ(flat.size(), static_cast<size_t>(2 * n * n));
  HostMatrix i0 =
      host_matmul(a0, reshape(flat, 0, n, n), n, n, n);
  HostMatrix i1 =
      host_matmul(a1, reshape(flat, n * n, n, n), n, n, n);
  expect_close(to_float(i0), host_identity(n), 1e-4, "batch 0 inverse");
  expect_close(to_float(i1), host_identity(n), 1e-4, "batch 1 inverse");
}

TEST_CASE("triangular inverse lower and upper") {
  if (!compute_available()) {
    return;
  }
  auto stream = gpu_stream();
  int n = 4;
  std::mt19937 gen(31);
  std::uniform_real_distribution<double> dist(-1.0, 1.0);
  HostMatrix t(n * n, 0.0);
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j <= i; ++j) {
      t[i * n + j] = dist(gen);
    }
    t[i * n + i] += 2.0; // safely away from a zero diagonal
  }
  HostMatrix upper_t = host_transpose(t, n, n);
  for (bool upper : {false, true}) {
    const HostMatrix& src = upper ? upper_t : t;
    array device = device_matrix(stream, src, Shape{n, n});
    array inv = linalg::tri_inv(device, upper, stream);
    auto flat = readback_f32(stream, inv);
    HostMatrix product =
        host_matmul(src, HostMatrix(flat.begin(), flat.end()), n, n, n);
    expect_close(
        to_float(product),
        host_identity(n),
        1e-4,
        upper ? "tri upper inverse" : "tri lower inverse");
  }
}

TEST_CASE("inverse rejects a singular matrix") {
  if (!compute_available()) {
    return;
  }
  auto stream = gpu_stream();
  HostMatrix a = {1.0, 2.0, 2.0, 4.0}; // rank 1
  array device = device_matrix(stream, a, Shape{2, 2});
  auto error = evaluation_error(linalg::inv(device, stream));
  CHECK_MESSAGE(
      contains_all(error, {"Inverse", "singular"}),
      "unexpected error: ",
      error);
}

// Host LU with partial pivoting, first-max ties, 0-based pivots: the
// independent getrf reference for the device kernel.
struct HostLU {
  HostMatrix packed;            // m x n row-major
  std::vector<int> pivots;      // k entries: row swapped with j at step j
  std::vector<int> row_indices; // m entries, upstream scatter convention
};

HostLU host_lu(HostMatrix a, int m, int n) {
  HostLU out;
  int k = std::min(m, n);
  out.packed = std::move(a);
  out.pivots.assign(k, 0);
  for (int j = 0; j < k; ++j) {
    int best = j;
    double best_v = std::abs(out.packed[j * n + j]);
    for (int i = j + 1; i < m; ++i) {
      double v = std::abs(out.packed[i * n + j]);
      if (v > best_v) {
        best_v = v;
        best = i;
      }
    }
    out.pivots[j] = best;
    if (best != j) {
      for (int c = 0; c < n; ++c) {
        std::swap(out.packed[j * n + c], out.packed[best * n + c]);
      }
    }
    if (best_v == 0.0) {
      continue;
    }
    for (int i = j + 1; i < m; ++i) {
      double f = out.packed[i * n + j] / out.packed[j * n + j];
      out.packed[i * n + j] = f;
      for (int c = j + 1; c < n; ++c) {
        out.packed[i * n + c] -= f * out.packed[j * n + c];
      }
    }
  }
  // Upstream replays the swaps in reverse order on the identity, so
  // row_indices[i] is where original row i ended up and P with
  // P[row_indices[i]][i] = 1 satisfies P L U = A.
  out.row_indices.resize(m);
  for (int i = 0; i < m; ++i) {
    out.row_indices[i] = i;
  }
  for (int j = k - 1; j >= 0; --j) {
    std::swap(out.row_indices[out.pivots[j]], out.row_indices[j]);
  }
  return out;
}

// P (L@U) - A for a packed factor under the scatter-permutation
// convention. Residual must be zero.
HostMatrix host_plu_residual(
    const HostMatrix& packed,
    const std::vector<int>& row_indices,
    const HostMatrix& a,
    int m,
    int n) {
  int k = std::min(m, n);
  HostMatrix l(m * k, 0.0);
  HostMatrix u(k * n, 0.0);
  for (int i = 0; i < m; ++i) {
    for (int j = 0; j < k; ++j) {
      l[i * k + j] = j < i ? packed[i * n + j] : (j == i ? 1.0 : 0.0);
    }
  }
  for (int i = 0; i < k; ++i) {
    for (int j = i; j < n; ++j) {
      u[i * n + j] = packed[i * n + j];
    }
  }
  HostMatrix lu_product = host_matmul(l, u, m, k, n);
  HostMatrix residual(m * n, 0.0);
  for (int i = 0; i < m; ++i) {
    int dest = row_indices[i];
    for (int j = 0; j < n; ++j) {
      residual[dest * n + j] = lu_product[dest * n + j] - a[i * n + j];
    }
  }
  return residual;
}

void expect_zero(
    const HostMatrix& values,
    double tol,
    const std::string& label) {
  for (size_t i = 0; i < values.size(); ++i) {
    CHECK_MESSAGE(
        std::abs(values[i]) <= tol,
        label,
        " index ",
        i,
        ": residual ",
        values[i]);
  }
}

HostMatrix host_random_matrix(std::mt19937& gen, int m, int n) {
  std::uniform_real_distribution<double> dist(-1.0, 1.0);
  HostMatrix a(m * n);
  for (auto& value : a) {
    value = dist(gen);
  }
  for (int i = 0; i < std::min(m, n); ++i) {
    a[i * n + i] += static_cast<double>(m + n);
  }
  return a;
}

// Full per-matrix contract: exact pivots against the host reference,
// packed factor within tolerance, and the P L U = A reconstruction.
void expect_luf_matches(
    const Stream& stream,
    const HostMatrix& a,
    int m,
    int n,
    double tol,
    const std::string& label) {
  array device = device_matrix(stream, a, Shape{m, n});
  auto [packed_value, pivots_value] = linalg::lu_factor(device, stream);
  packed_value.eval();
  pivots_value.eval();
  omarchy::get_command_encoder(stream).synchronize();
  const float* packed_data = packed_value.data<float>();
  std::vector<float> packed(packed_data, packed_data + packed_value.size());
  const uint32_t* pivot_data = pivots_value.data<uint32_t>();
  std::vector<float> pivots(pivot_data, pivot_data + pivots_value.size());
  HostLU ref = host_lu(a, m, n);
  REQUIRE_EQ(pivots.size(), ref.pivots.size());
  for (size_t i = 0; i < ref.pivots.size(); ++i) {
    CHECK_MESSAGE(
        static_cast<int>(pivots[i]) == ref.pivots[i],
        label,
        " pivot ",
        i,
        ": device ",
        pivots[i],
        " host ",
        ref.pivots[i]);
  }
  expect_close(packed, ref.packed, tol, label + " packed");
  expect_zero(
      host_plu_residual(reshape(packed, 0, m, n), ref.row_indices, a, m, n),
      tol,
      label + " reconstruction");
}

TEST_CASE("luf packed factor matches host getrf reference") {
  if (!compute_available()) {
    return;
  }
  auto stream = gpu_stream();
  std::mt19937 gen(11);
  struct Case {
    int m;
    int n;
  };
  for (auto [m, n] : {Case{4, 4}, Case{5, 3}, Case{3, 5}, Case{1, 1}}) {
    expect_luf_matches(
        stream,
        host_random_matrix(gen, m, n),
        m,
        n,
        1e-4,
        "luf " + std::to_string(m) + "x" + std::to_string(n));
  }
}

TEST_CASE("luf batched matches host reference per matrix") {
  if (!compute_available()) {
    return;
  }
  auto stream = gpu_stream();
  std::mt19937 gen(23);
  struct Case {
    int batch;
    int m;
    int n;
  };
  for (auto [batch, m, n] : {Case{3, 4, 4}, Case{2, 3, 5}}) {
    HostMatrix all;
    for (int b = 0; b < batch; ++b) {
      HostMatrix matrix = host_random_matrix(gen, m, n);
      all.insert(all.end(), matrix.begin(), matrix.end());
    }
    array device = device_matrix(stream, all, Shape{batch, m, n});
    auto [packed_value, pivots_value] = linalg::lu_factor(device, stream);
    packed_value.eval();
    pivots_value.eval();
    omarchy::get_command_encoder(stream).synchronize();
    const float* packed_data = packed_value.data<float>();
    std::vector<float> packed(
        packed_data, packed_data + packed_value.size());
    const uint32_t* pivot_data = pivots_value.data<uint32_t>();
    std::vector<float> pivots(
        pivot_data, pivot_data + pivots_value.size());
    int k = std::min(m, n);
    for (int b = 0; b < batch; ++b) {
      std::string label =
          "luf batch " + std::to_string(b) + " of " +
          std::to_string(batch);
      HostMatrix matrix(
          all.begin() + b * m * n, all.begin() + (b + 1) * m * n);
      HostLU ref = host_lu(matrix, m, n);
      for (int j = 0; j < k; ++j) {
        CHECK_MESSAGE(
            static_cast<int>(pivots[b * k + j]) == ref.pivots[j],
            label,
            " pivot ",
            j,
            ": device ",
            pivots[b * k + j],
            " host ",
            ref.pivots[j]);
      }
      expect_close(
          std::vector<float>(
              packed.begin() + b * m * n, packed.begin() + (b + 1) * m * n),
          ref.packed,
          1e-4,
          label + " packed");
      expect_zero(
          host_plu_residual(
              reshape(packed, b * m * n, m, n),
              ref.row_indices,
              matrix,
              m,
              n),
          1e-4,
          label + " reconstruction");
    }
  }
}

TEST_CASE("luf is deterministic across repeated evaluation") {
  if (!compute_available()) {
    return;
  }
  auto stream = gpu_stream();
  std::mt19937 gen(31);
  HostMatrix a = host_diag_dominant(gen, 6);
  array device = device_matrix(stream, a, Shape{6, 6});
  std::vector<float> first_packed;
  std::vector<float> first_pivots;
  for (int run = 0; run < 3; ++run) {
    auto [packed_value, pivots_value] = linalg::lu_factor(device, stream);
    packed_value.eval();
    pivots_value.eval();
    omarchy::get_command_encoder(stream).synchronize();
    const float* packed_data = packed_value.data<float>();
    std::vector<float> packed(
        packed_data, packed_data + packed_value.size());
    const uint32_t* pivot_data = pivots_value.data<uint32_t>();
    std::vector<float> pivots(
        pivot_data, pivot_data + pivots_value.size());
    if (run == 0) {
      first_packed = packed;
      first_pivots = pivots;
      continue;
    }
    bool same = packed == first_packed && pivots == first_pivots;
    CHECK_MESSAGE(same, "luf run ", run, " diverged from run 0");
  }
}

TEST_CASE("luf rejects a singular matrix by name") {
  if (!compute_available()) {
    return;
  }
  auto stream = gpu_stream();
  HostMatrix a = {0.0, 0.0, 1.0, 2.0};
  array device = device_matrix(stream, a, Shape{2, 2});
  std::string error;
  try {
    linalg::lu_factor(device, stream).first.eval();
  } catch (const std::exception& caught) {
    error = caught.what();
  }
  CHECK_MESSAGE(
      contains_all(error, {"[LUF::eval_gpu]", "zero pivot"}),
      "unexpected error: ",
      error);
}

TEST_CASE("luf pivot search holds past one workgroup stride") {
  // Before the pivot-search sentinel fix, the thread owning row k kept
  // overwriting its candidate once its stride loop ran twice, so any
  // m > 256 silently lost the true maximum pivot. 300x300 pins the fix.
  if (!compute_available()) {
    return;
  }
  auto stream = gpu_stream();
  std::mt19937 gen(41);
  expect_luf_matches(
      stream, host_diag_dominant(gen, 300), 300, 300, 2e-2, "luf 300");
}

TEST_CASE("composed lu exposes the upstream scatter permutation") {
  if (!compute_available()) {
    return;
  }
  auto stream = gpu_stream();
  std::mt19937 gen(47);
  int n = 5;
  HostMatrix a = host_diag_dominant(gen, n);
  array device = device_matrix(stream, a, Shape{n, n});
  std::vector<array> parts;
  std::string compose_error;
  try {
    parts = linalg::lu(device, stream);
    CHECK_EQ(parts.size(), 3u);
    parts.at(0).eval();
    parts.at(1).eval();
    parts.at(2).eval();
    omarchy::get_command_encoder(stream).synchronize();
  } catch (const std::exception& caught) {
    compose_error = caught.what();
  }
  if (!compose_error.empty()) {
    // Multi-index Scatter (the eye() permutation gather) is implemented
    // now; the composed chain progresses past it and refuses at the
    // next backend gap: tril/triu lower to where(), whose general-layout
    // Select variant is not implemented. Pin that named refusal so the
    // remaining gap stays loud; this case switches to the value checks
    // below the moment Select layout lands.
    CHECK_MESSAGE(
        contains_all(compose_error, {"Select layout", "not implemented"}),
        "unexpected error: ",
        compose_error);
    return;
  }
  array permutation = parts.at(0);
  const uint32_t* row_data = permutation.data<uint32_t>();
  std::vector<float> row_indices(row_data, row_data + permutation.size());
  HostLU ref = host_lu(a, n, n);
  HostMatrix l = reshape(readback_f32(stream, parts.at(1)), 0, n, n);
  HostMatrix u = reshape(readback_f32(stream, parts.at(2)), 0, n, n);
  std::vector<int> device_rows(row_indices.size());
  for (size_t i = 0; i < row_indices.size(); ++i) {
    device_rows[i] = static_cast<int>(row_indices[i]);
  }
  CHECK_MESSAGE(
      device_rows == ref.row_indices,
      "composed lu row_indices differs from the host reference");
  HostMatrix lu_product = host_matmul(l, u, n, n, n);
  HostMatrix residual(n * n, 0.0);
  for (int i = 0; i < n; ++i) {
    int dest = ref.row_indices[i];
    for (int j = 0; j < n; ++j) {
      residual[dest * n + j] = lu_product[dest * n + j] - a[i * n + j];
    }
  }
  expect_zero(residual, 1e-4, "composed lu reconstruction");
}

TEST_CASE("qr reconstruction tall square and wide") {
  if (!compute_available()) {
    return;
  }
  auto stream = gpu_stream();
  std::mt19937 gen(9);
  struct Case {
    int m;
    int n;
  };
  for (auto [m, n] : {Case{4, 3}, Case{3, 3}, Case{3, 4}}) {
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    HostMatrix a(m * n);
    for (auto& value : a) {
      value = dist(gen);
    }
    array device = device_matrix(stream, a, Shape{m, n});
    auto [q, r] = linalg::qr(device, stream);
    int k = std::min(m, n);
    auto q_flat = readback_f32(stream, q);
    auto r_flat = readback_f32(stream, r);
    REQUIRE_EQ(q_flat.size(), static_cast<size_t>(m * k));
    REQUIRE_EQ(r_flat.size(), static_cast<size_t>(k * n));
    // Q^T Q = I.
    HostMatrix qt = host_transpose(
        HostMatrix(q_flat.begin(), q_flat.end()), m, k);
    HostMatrix qtq = host_matmul(qt, HostMatrix(q_flat.begin(), q_flat.end()), k, m, k);
    expect_close(
        to_float(qtq),
        host_identity(k),
        1e-4,
        "q^t q m=" + std::string(std::to_string(m)) + " n=" +
            std::to_string(n));
    // R is upper trapezoid.
    for (int i = 0; i < k; ++i) {
      for (int j = 0; j < std::min(i, n); ++j) {
        CHECK_MESSAGE(
            std::abs(r_flat[i * n + j]) < 1e-5,
            "R lower entry nonzero at ",
            i,
            ",",
            j);
      }
    }
    // Q R = A.
    HostMatrix product =
        host_matmul(
            HostMatrix(q_flat.begin(), q_flat.end()),
            HostMatrix(r_flat.begin(), r_flat.end()),
            m,
            k,
            n);
    expect_close(
        to_float(product),
        a,
        1e-4,
        "qr reconstruction m=" + std::string(std::to_string(m)) + " n=" +
            std::to_string(n));
  }
}

// Q^T Q = I, R upper trapezoid and Q R = A for one batch member.
void check_qr_factors(
    const HostMatrix& q_b,
    const HostMatrix& r_b,
    const HostMatrix& a_b,
    int m,
    int n,
    const std::string& label) {
  int k = std::min(m, n);
  HostMatrix qt = host_transpose(q_b, m, k);
  expect_close(
      to_float(host_matmul(qt, q_b, k, m, k)),
      host_identity(k),
      1e-4,
      "q^t q" + label);
  for (int i = 0; i < k; ++i) {
    for (int j = 0; j < std::min(i, n); ++j) {
      CHECK_MESSAGE(
          std::abs(r_b[i * n + j]) < 1e-5,
          "R lower entry nonzero at ",
          i,
          ",",
          j,
          label);
    }
  }
  expect_close(
      to_float(host_matmul(q_b, r_b, m, k, n)),
      a_b,
      1e-4,
      "qr reconstruction" + label);
}

TEST_CASE("qr batched factors verify per matrix") {
  if (!compute_available()) {
    return;
  }
  auto stream = gpu_stream();
  std::mt19937 gen(13);
  struct Case {
    int batch;
    int m;
    int n;
  };
  for (auto [batch, m, n] :
       {Case{2, 3, 2}, Case{3, 4, 3}, Case{2, 3, 4}, Case{4, 5, 5}}) {
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    HostMatrix a(static_cast<size_t>(batch) * m * n);
    for (auto& value : a) {
      value = dist(gen);
    }
    array device = device_matrix(stream, a, Shape{batch, m, n});
    auto [q, r] = linalg::qr(device, stream);
    int k = std::min(m, n);
    auto q_flat = readback_f32(stream, q);
    auto r_flat = readback_f32(stream, r);
    REQUIRE_EQ(q_flat.size(), static_cast<size_t>(batch) * m * k);
    REQUIRE_EQ(r_flat.size(), static_cast<size_t>(batch) * k * n);
    for (int b = 0; b < batch; ++b) {
      std::string label = " batch " + std::to_string(b) + " of " +
          std::to_string(batch) + " m=" + std::to_string(m) + " n=" +
          std::to_string(n);
      check_qr_factors(
          HostMatrix(
              q_flat.begin() + static_cast<ptrdiff_t>(b) * m * k,
              q_flat.begin() + static_cast<ptrdiff_t>(b + 1) * m * k),
          HostMatrix(
              r_flat.begin() + static_cast<ptrdiff_t>(b) * k * n,
              r_flat.begin() + static_cast<ptrdiff_t>(b + 1) * k * n),
          HostMatrix(
              a.begin() + static_cast<ptrdiff_t>(b) * m * n,
              a.begin() + static_cast<ptrdiff_t>(b + 1) * m * n),
          m,
          n,
          label);
    }
  }
}

TEST_CASE("qr batch past the workgroup clamp reaches every matrix") {
  if (!compute_available()) {
    return;
  }
  auto stream = gpu_stream();
  // One workgroup per matrix; the host chunks the dispatch at the 65535
  // workgroup clamp and the shader adds aux_offset, so the matrices on both
  // sides of the chunk boundary must come out factored.
  constexpr int kBatch = static_cast<int>(omarchy::kMaxComputeGroupCountX) +
      4465;
  constexpr int kM = 2;
  constexpr int kN = 2;
  HostMatrix a(static_cast<size_t>(kBatch) * kM * kN);
  for (int b = 0; b < kBatch; ++b) {
    // Upper triangular and well conditioned: Q is a signed identity and R
    // the input itself, so a wrong matrix index shows as a wrong product.
    const double off = (b % 7) * 0.125;
    const double diag0 = 2.0 + (b % 5) * 0.25;
    const double diag1 = 3.0 - (b % 3) * 0.5;
    a[static_cast<size_t>(b) * 4 + 0] = diag0;
    a[static_cast<size_t>(b) * 4 + 1] = off;
    a[static_cast<size_t>(b) * 4 + 2] = 0.0;
    a[static_cast<size_t>(b) * 4 + 3] = diag1;
  }
  array device = device_matrix(stream, a, Shape{kBatch, kM, kN});
  auto [q, r] = linalg::qr(device, stream);
  auto q_flat = readback_f32(stream, q);
  auto r_flat = readback_f32(stream, r);
  REQUIRE_EQ(q_flat.size(), a.size());
  REQUIRE_EQ(r_flat.size(), a.size());
  for (int b = 0; b < kBatch; ++b) {
    std::string label = " matrix " + std::to_string(b);
    HostMatrix q_b(
        q_flat.begin() + static_cast<ptrdiff_t>(b) * 4,
        q_flat.begin() + static_cast<ptrdiff_t>(b + 1) * 4);
    HostMatrix r_b(
        r_flat.begin() + static_cast<ptrdiff_t>(b) * 4,
        r_flat.begin() + static_cast<ptrdiff_t>(b + 1) * 4);
    HostMatrix a_b(
        a.begin() + static_cast<ptrdiff_t>(b) * 4,
        a.begin() + static_cast<ptrdiff_t>(b + 1) * 4);
    expect_close(
        to_float(host_matmul(q_b, r_b, kM, kM, kN)),
        a_b,
        1e-4,
        "qr reconstruction" + label);
  }
  // Orthogonality on the matrices around the chunk boundary and at the end.
  for (int b : {0,
                static_cast<int>(omarchy::kMaxComputeGroupCountX) - 1,
                static_cast<int>(omarchy::kMaxComputeGroupCountX),
                kBatch - 1}) {
    HostMatrix q_b(
        q_flat.begin() + static_cast<ptrdiff_t>(b) * 4,
        q_flat.begin() + static_cast<ptrdiff_t>(b + 1) * 4);
    expect_close(
        to_float(host_matmul(
            host_transpose(q_b, kM, kM), q_b, kM, kM, kM)),
        host_identity(kM),
        1e-4,
        "q^t q matrix " + std::to_string(b));
  }
}

TEST_CASE("qr handles extreme uniform and mixed column scales") {
  if (!compute_available()) {
    return;
  }
  auto stream = gpu_stream();
  std::mt19937 gen(901);
  std::uniform_real_distribution<double> dist(-1.5, 1.5);

  for (double sc : {1e-30, 1e-20, 1e20, 1e30}) {
    for (auto dims : std::vector<std::pair<int, int>>{{4, 4}, {6, 4}, {4, 6}}) {
      int m = dims.first;
      int n = dims.second;
      int k = std::min(m, n);
      HostMatrix base(m * n);
      HostMatrix a(m * n);
      double max_a = 0.0;
      for (int i = 0; i < m * n; ++i) {
        base[i] = dist(gen);
        a[i] = base[i] * sc;
        max_a = std::max(max_a, std::abs(a[i]));
      }
      array device = device_matrix(stream, a, Shape{m, n});
      auto [q, r] = linalg::qr(device, stream);
      auto q_flat = readback_f32(stream, q);
      auto r_flat = readback_f32(stream, r);
      for (float v : q_flat) {
        REQUIRE(std::isfinite(v));
      }
      for (float v : r_flat) {
        REQUIRE(std::isfinite(v));
      }
      HostMatrix qt = host_transpose(
          HostMatrix(q_flat.begin(), q_flat.end()), m, k);
      HostMatrix qtq = host_matmul(
          qt, HostMatrix(q_flat.begin(), q_flat.end()), k, m, k);
      expect_close(to_float(qtq), host_identity(k), 1e-4, "scaled qr Q^T Q");
      for (int i = 0; i < k; ++i) {
        for (int j = 0; j < std::min(i, n); ++j) {
          CHECK(std::abs(r_flat[i * n + j]) == 0.0f);
        }
      }
      HostMatrix product = host_matmul(
          HostMatrix(q_flat.begin(), q_flat.end()),
          HostMatrix(r_flat.begin(), r_flat.end()),
          m,
          k,
          n);
      double max_err = 0.0;
      for (size_t i = 0; i < a.size(); ++i) {
        max_err = std::max(max_err, std::abs(product[i] - a[i]));
      }
      CHECK_MESSAGE(
          max_err / max_a <= 1e-5,
          "qr scaled reconstruction sc=",
          sc,
          " rel_err=",
          max_err / max_a);
    }
  }

  // Mixed-scale columns in a single matrix: per-column prescaling keeps both
  // 1e20 and 1e-20 reflectors accurate without overflow or underflow.
  {
    const int m = 4;
    const int n = 4;
    const double col_scales[4] = {1e20, 1e-20, 1.0, 1e-18};
    HostMatrix a(m * n);
    for (int i = 0; i < m; ++i) {
      for (int j = 0; j < n; ++j) {
        a[i * n + j] = dist(gen) * col_scales[j];
      }
    }
    array device = device_matrix(stream, a, Shape{m, n});
    auto [q, r] = linalg::qr(device, stream);
    auto q_flat = readback_f32(stream, q);
    auto r_flat = readback_f32(stream, r);
    HostMatrix qt = host_transpose(
        HostMatrix(q_flat.begin(), q_flat.end()), m, m);
    HostMatrix qtq = host_matmul(
        qt, HostMatrix(q_flat.begin(), q_flat.end()), m, m, m);
    expect_close(to_float(qtq), host_identity(m), 1e-4, "mixed qr Q^T Q");
    HostMatrix product = host_matmul(
        HostMatrix(q_flat.begin(), q_flat.end()),
        HostMatrix(r_flat.begin(), r_flat.end()),
        m,
        m,
        n);
    for (int j = 0; j < n; ++j) {
      double col_max = 0.0;
      double col_err = 0.0;
      for (int i = 0; i < m; ++i) {
        col_max = std::max(col_max, std::abs(a[i * n + j]));
        col_err = std::max(col_err, std::abs(product[i * n + j] - a[i * n + j]));
      }
      CHECK_MESSAGE(
          col_err / col_max <= 1e-4,
          "mixed qr col ",
          j,
          " rel_err=",
          col_err / col_max);
    }
  }
}

TEST_CASE("eigh known spectrum and reconstruction") {
  if (!compute_available()) {
    return;
  }
  auto stream = gpu_stream();
  // [[2, 1], [1, 2]] has eigenvalues 1 and 3.
  HostMatrix a = {2.0, 1.0, 1.0, 2.0};
  array device = device_matrix(stream, a, Shape{2, 2});
  auto [w, v] = linalg::eigh(device, "L", stream);
  auto w_flat = readback_f32(stream, w);
  REQUIRE_EQ(w_flat.size(), static_cast<size_t>(2));
  CHECK(doctest::Approx(w_flat[0]).epsilon(1e-5) == 1.0f);
  CHECK(doctest::Approx(w_flat[1]).epsilon(1e-5) == 3.0f);
  auto v_flat = readback_f32(stream, v);
  HostMatrix vm(v_flat.begin(), v_flat.end());
  HostMatrix av = host_matmul(a, vm, 2, 2, 2);
  HostMatrix vd = host_matmul(vm, HostMatrix{w_flat[0], 0.0, 0.0, w_flat[1]}, 2, 2, 2);
  expect_close(to_float(av), vd, 1e-4, "A V = V diag(w)");
}

TEST_CASE("eigh random 4x4 matches the host Jacobi spectrum") {
  if (!compute_available()) {
    return;
  }
  auto stream = gpu_stream();
  std::mt19937 gen(77);
  int n = 4;
  std::uniform_real_distribution<double> dist(-1.0, 1.0);
  HostMatrix full(n * n);
  for (auto& value : full) {
    value = dist(gen);
  }
  HostMatrix symmetric = host_matmul(full, host_transpose(full, n, n), n, n, n);
  array device = device_matrix(stream, symmetric, Shape{n, n});
  // Regression: this shape once tripped the 60-sweep cap because pairs
  // whose cosine rounded to 1.0f skipped their rotation while still far
  // above the pin threshold, stalling between the two thresholds. The
  // convergence now holds, so the spectrum is held to the host Jacobi
  // reference instead of pinning a refusal.
  auto [w, v] = linalg::eigh(device, "L", stream);
  auto w_flat = readback_f32(stream, w);
  auto v_flat = readback_f32(stream, v);
  REQUIRE_EQ(w_flat.size(), static_cast<size_t>(n));
  expect_close(w_flat, host_sym_eigvals(symmetric, n), 1e-4, "eigh spectrum");
  HostMatrix vm = reshape(v_flat, 0, n, n);
  HostMatrix av = host_matmul(symmetric, vm, n, n, n);
  HostMatrix vd(n * n, 0.0);
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) {
      vd[i * n + j] = vm[i * n + j] * w_flat[j];
    }
  }
  expect_close(to_float(av), to_float(vd), 1e-4, "A V = V diag(w)");
  HostMatrix vtv = host_matmul(host_transpose(vm, n, n), vm, n, n, n);
  expect_close(to_float(vtv), to_float(host_identity(n)), 1e-4, "Vt V = I");
}

TEST_CASE("eigh batched and values-only") {
  if (!compute_available()) {
    return;
  }
  auto stream = gpu_stream();
  std::mt19937 gen(21);
  int n = 3;
  HostMatrix a0 = host_spd(gen, n);
  HostMatrix a1 = host_spd(gen, n);
  HostMatrix both(a0);
  both.insert(both.end(), a1.begin(), a1.end());
  array device = device_matrix(stream, both, Shape{2, n, n});
  auto w = linalg::eigvalsh(device, "L", stream);
  auto w_flat = readback_f32(stream, w);
  REQUIRE_EQ(w_flat.size(), static_cast<size_t>(2 * n));
  // Value-checked per batch against the host Jacobi reference, not just
  // positivity: this case once passed with the all-ones spectrum produced
  // by the values-only clobber bug, which positivity and sortedness
  // cannot detect.
  HostMatrix ref0 = host_sym_eigvals(a0, n);
  HostMatrix ref1 = host_sym_eigvals(a1, n);
  for (int i = 0; i < n; ++i) {
    CHECK_MESSAGE(
        std::abs(w_flat[i] - static_cast<float>(ref0[i])) <=
                1e-4 + 1e-4 * std::abs(ref0[i]),
        "batch 0 eigenvalue ",
        i,
        ": device ",
        w_flat[i],
        " vs host ",
        ref0[i]);
    CHECK_MESSAGE(
        std::abs(w_flat[n + i] - static_cast<float>(ref1[i])) <=
                1e-4 + 1e-4 * std::abs(ref1[i]),
        "batch 1 eigenvalue ",
        i,
        ": device ",
        w_flat[n + i],
        " vs host ",
        ref1[i]);
  }
  for (int i = 1; i < n; ++i) {
    CHECK(w_flat[i - 1] <= w_flat[i] + 1e-5f);
  }
}

TEST_CASE("eigh rejects complex64 input") {
  if (!compute_available()) {
    return;
  }
  auto stream = gpu_stream();
  array value = astype(
      array({1.0f, 0.0f, 0.0f, 1.0f}, Shape{2, 2}, float32), float32, stream);
  // Complex storage now has a transport (astype succeeds), so eigh
  // reaches the primitive and the f32-only gate refuses. The contract
  // message names the OUTPUT dtype (R7: name + dtype + shape), so pin
  // the contract shape rather than a dtype that moves as transports
  // land. The invariant that matters: a named refusal, never a value.
  array complex_input = astype(value, complex64, stream);
  auto error =
      evaluation_error(linalg::eigh(complex_input, "L", stream).first);
  CHECK_MESSAGE(
      contains_all(error, {"Eigh", "not implemented", "no silent CPU fallback"}),
      "unexpected error: ",
      error);
}

TEST_CASE("svd full factors reconstruct a random tall 4x3") {
  if (!compute_available()) {
    return;
  }
  auto stream = gpu_stream();
  std::mt19937 gen(15);
  int m = 4;
  int n = 3;
  std::uniform_real_distribution<double> dist(-1.0, 1.0);
  HostMatrix a(m * n);
  for (auto& value : a) {
    value = dist(gen);
  }
  array device = device_matrix(stream, a, Shape{m, n});
  // Regression: one-sided Jacobi once stalled on shapes like this because
  // pairs whose cosine rounded to 1.0f never applied their rotation, so
  // the sweep cap refused by name. With convergence fixed the factors are
  // held to reconstruction and the host singular-value reference.
  auto outs = linalg::svd(device, true, stream);
  auto u_flat = readback_f32(stream, outs[0]);
  auto s_flat = readback_f32(stream, outs[1]);
  auto vt_flat = readback_f32(stream, outs[2]);
  REQUIRE_EQ(u_flat.size(), static_cast<size_t>(m * m));
  REQUIRE_EQ(s_flat.size(), static_cast<size_t>(n));
  REQUIRE_EQ(vt_flat.size(), static_cast<size_t>(n * n));
  // Host reference: singular values are the square roots of the
  // eigenvalues of A^T A, descending.
  HostMatrix at = host_transpose(a, m, n);
  HostMatrix ata = host_matmul(at, a, n, m, n);
  HostMatrix eig = host_sym_eigvals(ata, n);
  HostMatrix ref_s(n);
  for (int i = 0; i < n; ++i) {
    ref_s[i] = std::sqrt(eig[n - 1 - i]);
    CHECK_MESSAGE(
        std::abs(s_flat[i] - static_cast<float>(ref_s[i])) <=
                1e-4 + 1e-4 * ref_s[i],
        "singular value ",
        i,
        ": device ",
        s_flat[i],
        " vs host ",
        ref_s[i]);
  }
  // U diag(S) Vt == A on the returned factors.
  HostMatrix u = reshape(u_flat, 0, m, m);
  HostMatrix vt = reshape(vt_flat, 0, n, n);
  HostMatrix us(m * n, 0.0);
  for (int i = 0; i < m; ++i) {
    for (int j = 0; j < n; ++j) {
      us[i * n + j] = u[i * m + j] * s_flat[j];
    }
  }
  HostMatrix product = host_matmul(us, vt, m, n, n);
  expect_close(to_float(product), to_float(a), 1e-4, "U diag(S) Vt = A");
  HostMatrix utu = host_matmul(host_transpose(u, m, m), u, m, m, m);
  expect_close(to_float(utu), to_float(host_identity(m)), 1e-4, "Ut U = I");
  HostMatrix vvt = host_matmul(host_transpose(vt, n, n), vt, n, n, n);
  expect_close(to_float(vvt), to_float(host_identity(n)), 1e-4, "Vt^T Vt = I");
}

TEST_CASE("svd batched factors reconstruct per matrix") {
  if (!compute_available()) {
    return;
  }
  auto stream = gpu_stream();
  // Upstream's Metal SVD (#5197) runs batched inputs (4096 x 3 x 3 in its
  // table). The batch path here is one workgroup per matrix through
  // dispatch_linalg_batch; the wide case takes the transposed work copy.
  std::mt19937 gen(151);
  struct Case {
    int batch;
    int m;
    int n;
  };
  for (auto [batch, m, n] : {Case{3, 3, 3}, Case{2, 4, 3}, Case{2, 3, 4}}) {
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    int k = std::min(m, n);
    HostMatrix a(static_cast<size_t>(batch) * m * n);
    for (auto& value : a) {
      value = dist(gen);
    }
    array device = device_matrix(stream, a, Shape{batch, m, n});
    auto outs = linalg::svd(device, true, stream);
    auto u_flat = readback_f32(stream, outs[0]);
    auto s_flat = readback_f32(stream, outs[1]);
    auto vt_flat = readback_f32(stream, outs[2]);
    REQUIRE_EQ(u_flat.size(), static_cast<size_t>(batch) * m * m);
    REQUIRE_EQ(s_flat.size(), static_cast<size_t>(batch) * k);
    REQUIRE_EQ(vt_flat.size(), static_cast<size_t>(batch) * n * n);
    for (int b = 0; b < batch; ++b) {
      std::string label = " batch " + std::to_string(b) + " of " +
          std::to_string(batch) + " m=" + std::to_string(m) + " n=" +
          std::to_string(n);
      HostMatrix a_b(
          a.begin() + static_cast<ptrdiff_t>(b) * m * n,
          a.begin() + static_cast<ptrdiff_t>(b + 1) * m * n);
      // Singular values are the square roots of the eigenvalues of A^T A.
      HostMatrix ata = host_matmul(host_transpose(a_b, m, n), a_b, n, m, n);
      HostMatrix eig = host_sym_eigvals(ata, n);
      HostMatrix us(static_cast<size_t>(m) * k, 0.0);
      for (int i = 0; i < m; ++i) {
        for (int j = 0; j < k; ++j) {
          us[static_cast<size_t>(i) * k + j] =
              u_flat[static_cast<size_t>(b) * m * m + i * m + j] *
              s_flat[static_cast<size_t>(b) * k + j];
        }
      }
      for (int j = 0; j < k; ++j) {
        double ref = std::sqrt(eig[n - 1 - j]);
        CHECK_MESSAGE(
            std::abs(s_flat[static_cast<size_t>(b) * k + j] -
                     static_cast<float>(ref)) <= 1e-4 + 1e-4 * ref,
            "singular value ",
            j,
            label,
            ": device ",
            s_flat[static_cast<size_t>(b) * k + j],
            " vs host ",
            ref);
      }
      // U diag(S) Vt == A on the first k rows of Vt.
      HostMatrix vt_top(static_cast<size_t>(k) * n, 0.0);
      for (int i = 0; i < k; ++i) {
        for (int j = 0; j < n; ++j) {
          vt_top[static_cast<size_t>(i) * n + j] =
              vt_flat[static_cast<size_t>(b) * n * n + i * n + j];
        }
      }
      expect_close(
          to_float(host_matmul(us, vt_top, m, k, n)),
          a_b,
          1e-4,
          "U diag(S) Vt = A" + label);
      HostMatrix u(
          u_flat.begin() + static_cast<ptrdiff_t>(b) * m * m,
          u_flat.begin() + static_cast<ptrdiff_t>(b + 1) * m * m);
      expect_close(
          to_float(host_matmul(host_transpose(u, m, m), u, m, m, m)),
          host_identity(m),
          1e-4,
          "Ut U = I" + label);
      HostMatrix vt(
          vt_flat.begin() + static_cast<ptrdiff_t>(b) * n * n,
          vt_flat.begin() + static_cast<ptrdiff_t>(b + 1) * n * n);
      expect_close(
          to_float(host_matmul(host_transpose(vt, n, n), vt, n, n, n)),
          host_identity(n),
          1e-4,
          "Vt^T Vt = I" + label);
    }
  }
}

TEST_CASE("svd values only matches the host singular values") {
  if (!compute_available()) {
    return;
  }
  auto stream = gpu_stream();
  std::mt19937 gen(17);
  int m = 4;
  int n = 3;
  std::uniform_real_distribution<double> dist(-1.0, 1.0);
  HostMatrix a(m * n);
  for (auto& value : a) {
    value = dist(gen);
  }
  array device = device_matrix(stream, a, Shape{m, n});
  auto s_flat = readback_f32(stream, linalg::svd(device, /*compute_uv=*/false, stream).at(0));
  REQUIRE_EQ(s_flat.size(), static_cast<size_t>(n));
  HostMatrix at = host_transpose(a, m, n);
  HostMatrix ata = host_matmul(at, a, n, m, n);
  HostMatrix eig = host_sym_eigvals(ata, n);
  for (int i = 0; i < n; ++i) {
    double ref = std::sqrt(eig[n - 1 - i]);
    CHECK_MESSAGE(
        std::abs(s_flat[i] - static_cast<float>(ref)) <= 1e-4 + 1e-4 * ref,
        "singular value ",
        i,
        ": device ",
        s_flat[i],
        " vs host ",
        ref);
  }
}

TEST_CASE("svd rejects complex64 and float16") {
  if (!compute_available()) {
    return;
  }
  auto stream = gpu_stream();
  array real = array({1.0f, 0.0f, 0.0f, 1.0f}, Shape{2, 2}, float32);
  // Complex storage has no Omarchy transport; the converting copy
  // refuses first, and the backend gate behind it would say the same.
  array complex_input = astype(real, complex64, stream);
  auto error = evaluation_error(linalg::svd(complex_input, true, stream)[0]);
  CHECK_MESSAGE(
      contains_all(error, {"not implemented", "complex64"}),
      "unexpected error: ",
      error);
  // The API dtype check refuses float16 before the backend is reached,
  // matching the upstream CPU contract; the throw happens at the call.
  array half = astype(real, float16, stream);
  std::string half_error;
  try {
    linalg::svd(half, true, stream);
  } catch (const std::exception& caught) {
    half_error = caught.what();
  }
  CHECK_MESSAGE(
      contains_all(half_error, {"[linalg::svd]", "float16"}),
      "unexpected error: ",
      half_error);
}

TEST_CASE("eig values path moved to test_eig_ops.cpp; gate stays dtype-only") {
  if (!compute_available()) {
    return;
  }
  // Eig is implemented for float32 (LinalgEigF32). The remaining refusal
  // is the dtype gate; its value tests live in test_eig_ops.cpp.
  auto stream = gpu_stream();
  array real = astype(
      array({1.0f, 0.0f, 0.0f, 1.0f}, Shape{2, 2}, float32),
      float32,
      stream);
  array complex_input = astype(real, complex64, stream);
  auto error = evaluation_error(linalg::eigvals(complex_input, stream));
  CHECK_MESSAGE(
      contains_all(
          error, {"[omarchy] Eig dtype is not implemented", "no silent CPU fallback"}),
      "unexpected error: ",
      error);
}

TEST_CASE("eigvalsh values-only matches the analytic spectrum") {
  if (!compute_available()) {
    return;
  }
  auto stream = gpu_stream();
  // [[4, 1], [1, 3]]: eigenvalues (7 +/- sqrt(5)) / 2 exactly. Regression:
  // the values-only Eigh path once bound the work buffer into the vectors
  // slot, whose identity init clobbered the matrix and returned [1, 1].
  HostMatrix a = {4.0, 1.0, 1.0, 3.0};
  array device = device_matrix(stream, a, Shape{2, 2});
  auto w = linalg::eigvalsh(device, "L", stream);
  auto w_flat = readback_f32(stream, w);
  REQUIRE_EQ(w_flat.size(), static_cast<size_t>(2));
  const double lo = (7.0 - std::sqrt(5.0)) / 2.0;
  const double hi = (7.0 + std::sqrt(5.0)) / 2.0;
  expect_close(w_flat, HostMatrix{lo, hi}, 1e-5, "eigvalsh analytic spectrum");
}

TEST_CASE("pinv square equals the analytic inverse") {
  if (!compute_available()) {
    return;
  }
  auto stream = gpu_stream();
  // [[4, 1], [2, 3]] is invertible: pinv must equal the exact inverse
  // [[3/10, -1/10], [-1/5, 2/5]]. Regression: the SVD sweep once
  // accumulated V into an uninitialized buffer, and pinv returned zeros
  // or garbage while S and U looked healthy.
  HostMatrix a = {4.0, 1.0, 2.0, 3.0};
  array device = device_matrix(stream, a, Shape{2, 2});
  auto p = linalg::pinv(device, stream);
  auto p_flat = readback_f32(stream, p);
  REQUIRE_EQ(p_flat.size(), static_cast<size_t>(4));
  expect_close(
      p_flat, HostMatrix{0.3, -0.1, -0.2, 0.4}, 1e-5, "pinv square analytic");
}

TEST_CASE("pinv rectangular satisfies the Moore-Penrose identity") {
  if (!compute_available()) {
    return;
  }
  auto stream = gpu_stream();
  // [[1, 2], [3, 4], [5, 6]] has the exact pseudo-inverse
  // (A^T A)^-1 A^T = [[-4/3, -1/3, 2/3], [13/12, 1/3, -5/12]].
  HostMatrix a = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
  array device = device_matrix(stream, a, Shape{3, 2});
  auto p = linalg::pinv(device, stream);
  auto p_flat = readback_f32(stream, p);
  REQUIRE_EQ(p_flat.size(), static_cast<size_t>(6));
  expect_close(
      p_flat,
      HostMatrix{-4.0 / 3.0,
       -1.0 / 3.0,
       2.0 / 3.0,
       13.0 / 12.0,
       1.0 / 3.0,
       -5.0 / 12.0},
      1e-5,
      "pinv rectangular analytic");
  // Penrose identities from the device values against the host reference.
  HostMatrix pm = reshape(p_flat, 0, 2, 3);
  HostMatrix at = host_transpose(a, 3, 2);
  HostMatrix apa = host_matmul(host_matmul(a, pm, 3, 2, 3), a, 3, 3, 2);
  HostMatrix pap = host_matmul(host_matmul(pm, a, 2, 3, 2), pm, 2, 2, 3);
  expect_close(to_float(apa), to_float(a), 1e-4, "A pinv(A) A = A");
  expect_close(to_float(pap), to_float(pm), 1e-4, "pinv(A) A pinv(A) = pinv(A)");
}

TEST_CASE("svd full factors reconstruct the matrix") {
  if (!compute_available()) {
    return;
  }
  auto stream = gpu_stream();
  // Regression: Vt once came back all zeros (uninitialized V accumulator),
  // so U diag(S) Vt silently missed A by exactly A.
  HostMatrix a = {4.0, 1.0, 2.0, 3.0};
  array device = device_matrix(stream, a, Shape{2, 2});
  auto outs = linalg::svd(device, true, stream);
  auto u_flat = readback_f32(stream, outs[0]);
  auto s_flat = readback_f32(stream, outs[1]);
  auto vt_flat = readback_f32(stream, outs[2]);
  REQUIRE_EQ(u_flat.size(), static_cast<size_t>(4));
  REQUIRE_EQ(s_flat.size(), static_cast<size_t>(2));
  REQUIRE_EQ(vt_flat.size(), static_cast<size_t>(4));
  // Analytic singular values sqrt(15 +/- 5 sqrt(5)), descending.
  const double s_hi = std::sqrt(15.0 + 5.0 * std::sqrt(5.0));
  const double s_lo = std::sqrt(15.0 - 5.0 * std::sqrt(5.0));
  expect_close(s_flat, HostMatrix{s_hi, s_lo}, 1e-5, "svd analytic singular values");
  // The zero-Vt regression is caught by plain reconstruction: with Vt = 0
  // the product misses A by max(A) = 4, far above tolerance.
  HostMatrix u = reshape(u_flat, 0, 2, 2);
  HostMatrix vt = reshape(vt_flat, 0, 2, 2);
  HostMatrix sm = {s_flat[0], 0.0, 0.0, s_flat[1]};
  HostMatrix udm = host_matmul(u, sm, 2, 2, 2);
  HostMatrix product = host_matmul(udm, vt, 2, 2, 2);
  expect_close(to_float(product), to_float(a), 1e-4, "U diag(S) Vt = A");
  // Orthonormality of the returned factors.
  HostMatrix utu = host_matmul(
      host_transpose(u, 2, 2), u, 2, 2, 2);
  expect_close(to_float(utu), to_float(host_identity(2)), 1e-4, "Ut U = I");
  HostMatrix vvt = host_matmul(
      host_transpose(vt, 2, 2), vt, 2, 2, 2);
  expect_close(to_float(vvt), to_float(host_identity(2)), 1e-4, "Vt^T Vt = I");
}

TEST_CASE("svd scale invariance across extreme float32 magnitudes") {
  if (!compute_available()) {
    return;
  }
  auto stream = gpu_stream();
  // [[1, 2, 3], [4, 5, 6], [7, 8, 10]]: non-symmetric full-rank 3x3.
  // Regression: sqrt(n2i * n2j) overflowed at ~1e10 (giving defect=0 and
  // skipping all Jacobi rotations) and underflowed at ~1e-10 (stalling past
  // the 60-sweep cap); raw x*x overflowed/underflowed at 1e+-20.
  const HostMatrix base = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0};
  const HostMatrix at = host_transpose(base, 3, 3);
  const HostMatrix ata = host_matmul(at, base, 3, 3, 3);
  const HostMatrix eig = host_sym_eigvals(ata, 3);
  HostMatrix ref_s(3);
  for (int i = 0; i < 3; ++i) {
    ref_s[i] = std::sqrt(eig[2 - i]);
  }
  const double scales[] = {1e-30, 1e-12, 1e-10, 1e10, 1e20, 1e30};
  for (double sc : scales) {
    HostMatrix a(9);
    for (size_t i = 0; i < 9; ++i) {
      a[i] = base[i] * sc;
    }
    array device = device_matrix(stream, a, Shape{3, 3});
    auto outs = linalg::svd(device, /*compute_uv=*/true, stream);
    auto u_flat = readback_f32(stream, outs[0]);
    auto s_flat = readback_f32(stream, outs[1]);
    auto vt_flat = readback_f32(stream, outs[2]);
    auto s_only =
        readback_f32(stream, linalg::svd(device, /*compute_uv=*/false, stream).at(0));
    REQUIRE_EQ(s_flat.size(), static_cast<size_t>(3));
    REQUIRE_EQ(s_only.size(), static_cast<size_t>(3));
    for (int i = 0; i < 3; ++i) {
      const double want = ref_s[i] * sc;
      const double tol = 1e-4 * ref_s[0] * sc;
      CHECK_MESSAGE(
          std::abs(static_cast<double>(s_flat[i]) - want) <= tol,
          "svd full scale=", sc, " s[", i, "]=", s_flat[i], " want=", want);
      CHECK_MESSAGE(
          std::abs(static_cast<double>(s_only[i]) - want) <= tol,
          "svd values-only scale=", sc, " s[", i, "]=", s_only[i], " want=", want);
    }
    HostMatrix u = reshape(u_flat, 0, 3, 3);
    HostMatrix vt = reshape(vt_flat, 0, 3, 3);
    HostMatrix utu = host_matmul(host_transpose(u, 3, 3), u, 3, 3, 3);
    HostMatrix vvt = host_matmul(vt, host_transpose(vt, 3, 3), 3, 3, 3);
    expect_close(to_float(utu), to_float(host_identity(3)), 1e-4, "scaled U^T U = I");
    expect_close(to_float(vvt), to_float(host_identity(3)), 1e-4, "scaled Vt Vt^T = I");
    HostMatrix sm(9, 0.0);
    for (int i = 0; i < 3; ++i) {
      sm[i * 3 + i] = static_cast<double>(s_flat[i]);
    }
    HostMatrix rec = host_matmul(host_matmul(u, sm, 3, 3, 3), vt, 3, 3, 3);
    for (size_t i = 0; i < 9; ++i) {
      CHECK_MESSAGE(
          std::abs(rec[i] - a[i]) <= 1e-4 * ref_s[0] * sc,
          "svd scaled reconstruction scale=", sc, " idx=", i);
    }
  }

  // pinv on [[3, 2], [2, 3]] * 1e10 = [[0.6, -0.4], [-0.4, 0.6]] * 1e-10.
  HostMatrix sym_hi = {3e10, 2e10, 2e10, 3e10};
  auto p_flat = readback_f32(
      stream, linalg::pinv(device_matrix(stream, sym_hi, Shape{2, 2}), stream));
  REQUIRE_EQ(p_flat.size(), static_cast<size_t>(4));
  const HostMatrix p_ref = {6e-11, -4e-11, -4e-11, 6e-11};
  for (int i = 0; i < 4; ++i) {
    CHECK_MESSAGE(
        std::abs(static_cast<double>(p_flat[i]) - p_ref[i]) <= 1e-14,
        "pinv 1e10 idx=", i, " got=", p_flat[i], " want=", p_ref[i]);
  }
}

TEST_CASE("svd rank-deficient and zero matrices stay orthonormal") {
  if (!compute_available()) {
    return;
  }
  auto stream = gpu_stream();
  // Regression:
  // 1) signs[jj] was left uninitialized for zero singular values, leaking
  //    shared-memory garbage into Vt (tall/square) and U (wide).
  // 2) Gram-Schmidt completion initialized column col from e_col, which
  //    collapsed to zero whenever e_col lay in the span of earlier columns
  //    (e.g. [[0, 0], [0, 1]], where u[:, 0] == e_1).
  struct Case {
    const char* label;
    int m;
    int n;
    HostMatrix a;
  };
  std::vector<Case> cases = {
      {"rank1_2x2_e1", 2, 2, {0.0, 0.0, 0.0, 1.0}},
      {"zero_2x2", 2, 2, {0.0, 0.0, 0.0, 0.0}},
      {"rank1_tall_3x2", 3, 2, {0.0, 0.0, 0.0, 0.0, 0.0, 1.0}},
      {"rank1_wide_2x3", 2, 3, {0.0, 0.0, 0.0, 0.0, 0.0, 1.0}},
  };
  // Also cover r > 256 in the parallel basis-vector selection reduction.
  HostMatrix tall300(300 * 4, 0.0);
  tall300[299 * 4 + 3] = 5.0;
  tall300[260 * 4 + 1] = 3.0;
  cases.push_back({"rank2_tall_300x4", 300, 4, std::move(tall300)});

  for (const auto& tc : cases) {
    const int m = tc.m;
    const int n = tc.n;
    const int k = std::min(m, n);
    array device = device_matrix(stream, tc.a, Shape{m, n});
    auto outs = linalg::svd(device, /*compute_uv=*/true, stream);
    auto u_flat = readback_f32(stream, outs[0]);
    auto s_flat = readback_f32(stream, outs[1]);
    auto vt_flat = readback_f32(stream, outs[2]);
    REQUIRE_EQ(u_flat.size(), static_cast<size_t>(m * m));
    REQUIRE_EQ(s_flat.size(), static_cast<size_t>(k));
    REQUIRE_EQ(vt_flat.size(), static_cast<size_t>(n * n));
    for (float v : u_flat) {
      CHECK(std::isfinite(v));
    }
    for (float v : vt_flat) {
      CHECK(std::isfinite(v));
    }
    HostMatrix u(u_flat.begin(), u_flat.end());
    HostMatrix vt(vt_flat.begin(), vt_flat.end());
    HostMatrix utu = host_matmul(host_transpose(u, m, m), u, m, m, m);
    HostMatrix vvt = host_matmul(vt, host_transpose(vt, n, n), n, n, n);
    expect_close(
        to_float(utu),
        to_float(host_identity(m)),
        1e-4,
        std::string(tc.label) + " U^T U = I");
    expect_close(
        to_float(vvt),
        to_float(host_identity(n)),
        1e-4,
        std::string(tc.label) + " Vt Vt^T = I");
    HostMatrix us(m * k, 0.0);
    for (int i = 0; i < m; ++i) {
      for (int j = 0; j < k; ++j) {
        us[i * k + j] = u[i * m + j] * static_cast<double>(s_flat[j]);
      }
    }
    HostMatrix vt_top(vt.begin(), vt.begin() + k * n);
    HostMatrix rec = host_matmul(us, vt_top, m, k, n);
    expect_close(
        to_float(rec),
        to_float(tc.a),
        1e-4,
        std::string(tc.label) + " reconstruction");
  }
}

TEST_CASE("cholesky_inv matches the analytic inverse") {
  if (!compute_available()) {
    return;
  }
  auto stream = gpu_stream();
  // inv([[4, 1], [1, 3]]) = [[3, -1], [-1, 4]] / 11.
  HostMatrix a = {4.0, 1.0, 1.0, 3.0};
  array device = device_matrix(stream, a, Shape{2, 2});
  auto l = linalg::cholesky(device, false, stream);
  auto ci = linalg::cholesky_inv(l, false, stream);
  auto ci_flat = readback_f32(stream, ci);
  REQUIRE_EQ(ci_flat.size(), static_cast<size_t>(4));
  expect_close(
      ci_flat,
      HostMatrix{3.0 / 11.0, -1.0 / 11.0, -1.0 / 11.0, 4.0 / 11.0},
      1e-5,
      "cholesky_inv analytic inverse");
}



TEST_CASE("batched linalg writes every matrix past the one-dispatch clamp") {
  // The linalg kernels run one workgroup per batch matrix
  // (matrix = gl_WorkGroupID.x, no grid-stride loop) and the host passes
  // the batch count as the group count, which clamps at 65535: batched
  // calls above 65,535 matrices left the tail uncomputed. 66000 x 3x3
  // exceeds it; the sampled set brackets 65534..65536.
  if (!compute_available()) {
    return;
  }
  auto stream = gpu_stream();
  const int batch = 66000;
  const int n = 3;
  std::mt19937 gen(23);
  std::vector<double> flat(static_cast<size_t>(batch) * n * n);
  std::vector<HostMatrix> refs(batch);
  for (int b = 0; b < batch; ++b) {
    refs[b] = host_spd(gen, n);
    std::copy(
        refs[b].begin(), refs[b].end(), flat.begin() + static_cast<size_t>(b) * n * n);
  }
  array device = device_matrix(stream, flat, Shape{batch, n, n});
  const std::vector<int> sampled = {0, 65534, 65535, 65536, batch - 1};

  {
    array factor = linalg::cholesky(device, /*upper=*/false, stream);
    auto got = readback_f32(stream, factor);
    for (int b : sampled) {
      expect_close(
          to_float(reshape(got, b * n * n, n, n)),
          host_cholesky(refs[b], n),
          2e-5,
          ("cholesky batch " + std::to_string(b)).c_str());
    }
  }
  {
    auto s_flat =
        readback_f32(stream, linalg::svd(device, /*compute_uv=*/false, stream).at(0));
    for (int b : sampled) {
      HostMatrix at = host_transpose(refs[b], n, n);
      HostMatrix ata = host_matmul(at, refs[b], n, n, n);
      HostMatrix eig = host_sym_eigvals(ata, n);
      for (int i = 0; i < n; ++i) {
        double ref = std::sqrt(eig[n - 1 - i]);
        float value = s_flat[static_cast<size_t>(b) * n + i];
        CHECK_MESSAGE(
            std::abs(value - static_cast<float>(ref)) <=
                1e-4 + 1e-4 * ref,
            "svd batch ",
            b,
            " singular value ",
            i,
            ": got ",
            value,
            " want ",
            ref);
      }
    }
  }
}

TEST_CASE("eigh and eigvalsh handle zero-diagonal and large-magnitude symmetric matrices") {
  if (!compute_available()) {
    return;
  }
  auto stream = gpu_stream();

  // 2x2 hollow symmetric [[0, 1], [1, 0]] has eigenvalues {-1, 1}. Put
  // distinct garbage (99.0) in the ignored triangle to verify uplo mirroring.
  {
    HostMatrix sym = {0.0, 1.0, 1.0, 0.0};
    for (const char* uplo : {"L", "U"}) {
      HostMatrix a = (std::string(uplo) == "L")
          ? HostMatrix{0.0, 99.0, 1.0, 0.0}
          : HostMatrix{0.0, 1.0, 99.0, 0.0};
      array device = device_matrix(stream, a, Shape{2, 2});
      auto vals = readback_f32(stream, linalg::eigvalsh(device, uplo, stream));
      expect_close(vals, HostMatrix{-1.0, 1.0}, 1e-5, std::string("eigvalsh hollow ") + uplo);

      auto [w, v] = linalg::eigh(device, uplo, stream);
      auto w_flat = readback_f32(stream, w);
      auto v_flat = readback_f32(stream, v);
      expect_close(w_flat, HostMatrix{-1.0, 1.0}, 1e-5, std::string("eigh hollow w ") + uplo);
      HostMatrix vm = reshape(v_flat, 0, 2, 2);
      HostMatrix av = host_matmul(sym, vm, 2, 2, 2);
      HostMatrix vd = host_matmul(vm, HostMatrix{w_flat[0], 0.0, 0.0, w_flat[1]}, 2, 2, 2);
      expect_close(to_float(av), vd, 1e-5, std::string("eigh hollow AV=VD ") + uplo);
      HostMatrix vtv = host_matmul(host_transpose(vm, 2, 2), vm, 2, 2, 2);
      expect_close(to_float(vtv), host_identity(2), 1e-5, std::string("eigh hollow VtV=I ") + uplo);
    }
  }

  // Scaled hollow 2x2 across extreme magnitudes (normalized so 0.0 cannot
  // slip under an absolute tolerance), plus large nonzero diagonals whose
  // naive sum |app| + |aqq| = 4e38 would overflow float32.
  for (double s : {1e-10, 1e37}) {
    HostMatrix a = {0.0, s, s, 0.0};
    array device = device_matrix(stream, a, Shape{2, 2});
    auto vals = readback_f32(stream, linalg::eigvalsh(device, "L", stream));
    std::vector<float> norm_vals = {
        static_cast<float>(static_cast<double>(vals[0]) / s),
        static_cast<float>(static_cast<double>(vals[1]) / s)};
    expect_close(norm_vals, HostMatrix{-1.0, 1.0}, 1e-5, "eigvalsh scaled hollow");
  }
  {
    const double s = 1e38;
    HostMatrix a = {2.0 * s, s, s, 2.0 * s};
    array device = device_matrix(stream, a, Shape{2, 2});
    auto vals = readback_f32(stream, linalg::eigvalsh(device, "L", stream));
    std::vector<float> norm_vals = {
        static_cast<float>(static_cast<double>(vals[0]) / s),
        static_cast<float>(static_cast<double>(vals[1]) / s)};
    expect_close(norm_vals, HostMatrix{1.0, 3.0}, 1e-4, "eigvalsh large-diag overflow guard");

    HostMatrix opp = {2.0 * s, s, s, -2.0 * s};
    array dev_opp = device_matrix(stream, opp, Shape{2, 2});
    auto vals_opp = readback_f32(stream, linalg::eigvalsh(dev_opp, "L", stream));
    std::vector<float> norm_opp = {
        static_cast<float>(static_cast<double>(vals_opp[0]) / s),
        static_cast<float>(static_cast<double>(vals_opp[1]) / s)};
    const double rt5 = std::sqrt(5.0);
    expect_close(norm_opp, HostMatrix{-rt5, rt5}, 1e-4, "eigvalsh opposite-sign large-diag");
  }

  // 4x4 hollow symmetric matrix with zero diagonal.
  {
    const int n = 4;
    HostMatrix a = {
        0.0, 1.0, 2.0, 3.0,
        1.0, 0.0, 4.0, 5.0,
        2.0, 4.0, 0.0, 6.0,
        3.0, 5.0, 6.0, 0.0};
    array device = device_matrix(stream, a, Shape{n, n});
    auto [w, v] = linalg::eigh(device, "L", stream);
    auto w_flat = readback_f32(stream, w);
    auto v_flat = readback_f32(stream, v);
    expect_close(w_flat, host_sym_eigvals(a, n), 1e-4, "eigh 4x4 hollow spectrum");
    HostMatrix vm = reshape(v_flat, 0, n, n);
    HostMatrix av = host_matmul(a, vm, n, n, n);
    HostMatrix vd(n * n, 0.0);
    for (int i = 0; i < n; ++i) {
      for (int j = 0; j < n; ++j) {
        vd[i * n + j] = vm[i * n + j] * w_flat[j];
      }
    }
    expect_close(to_float(av), to_float(vd), 1e-4, "eigh 4x4 hollow AV=VD");
    HostMatrix vtv = host_matmul(host_transpose(vm, n, n), vm, n, n, n);
    expect_close(to_float(vtv), host_identity(n), 1e-4, "eigh 4x4 hollow VtV=I");
  }
}

// Exactly rank-deficient inputs. Inside the zero eigenspace every entry is
// rounding noise, so the pair-relative Jacobi convergence test never fires
// there; before the matrix-scale test in linalg_eigh.comp these hit the
// 60-sweep cap ("[Eigh::eval_gpu] Jacobi sweep limit (60) exceeded without
// convergence") although the matrix was diagonal to below 1e-8 of its scale.
TEST_CASE("eigh handles exactly rank-deficient symmetric matrices") {
  if (!compute_available()) {
    return;
  }
  auto stream = gpu_stream();

  // 4x4 rank-1 symmetric matrix v v^T (repeated zero eigenvalues: {0, 0, 0, 30}).
  {
    const int n = 4;
    const double vec[4] = {1.0, 2.0, 3.0, 4.0};
    HostMatrix a(n * n, 0.0);
    for (int i = 0; i < n; ++i) {
      for (int j = 0; j < n; ++j) {
        a[i * n + j] = vec[i] * vec[j];
      }
    }
    array device = device_matrix(stream, a, Shape{n, n});
    auto [w, v] = linalg::eigh(device, "L", stream);
    auto w_flat = readback_f32(stream, w);
    auto v_flat = readback_f32(stream, v);
    expect_close(w_flat, HostMatrix{0.0, 0.0, 0.0, 30.0}, 1e-4, "eigh 4x4 rank-1 spectrum");
    HostMatrix vm = reshape(v_flat, 0, n, n);
    HostMatrix av = host_matmul(a, vm, n, n, n);
    HostMatrix vd(n * n, 0.0);
    for (int i = 0; i < n; ++i) {
      for (int j = 0; j < n; ++j) {
        vd[i * n + j] = vm[i * n + j] * w_flat[j];
      }
    }
    expect_close(to_float(av), to_float(vd), 1e-4, "eigh 4x4 rank-1 AV=VD");
    HostMatrix vtv = host_matmul(host_transpose(vm, n, n), vm, n, n, n);
    expect_close(to_float(vtv), host_identity(n), 1e-4, "eigh 4x4 rank-1 VtV=I");
  }

  // 6x6 rank-2: u1 u1^T + u2 u2^T with integer u (exact in float32), so the
  // spectrum is {0, 0, 0, 0, |u1|^2 = 6, |u2|^2 = 14} exactly.
  {
    const int n = 6;
    const double u1[6] = {1.0, 2.0, 0.0, 0.0, 1.0, 0.0};
    const double u2[6] = {0.0, 0.0, 3.0, 1.0, 0.0, 2.0};
    HostMatrix a(n * n, 0.0);
    for (int i = 0; i < n; ++i) {
      for (int j = 0; j < n; ++j) {
        a[i * n + j] = u1[i] * u1[j] + u2[i] * u2[j];
      }
    }
    array device = device_matrix(stream, a, Shape{n, n});
    auto [w, v] = linalg::eigh(device, "L", stream);
    auto w_flat = readback_f32(stream, w);
    auto v_flat = readback_f32(stream, v);
    expect_close(w_flat, HostMatrix{0.0, 0.0, 0.0, 0.0, 6.0, 14.0}, 1e-4, "eigh 6x6 rank-2 spectrum");
    HostMatrix vm = reshape(v_flat, 0, n, n);
    HostMatrix av = host_matmul(a, vm, n, n, n);
    HostMatrix vd(n * n, 0.0);
    for (int i = 0; i < n; ++i) {
      for (int j = 0; j < n; ++j) {
        vd[i * n + j] = vm[i * n + j] * w_flat[j];
      }
    }
    expect_close(to_float(av), to_float(vd), 1e-4, "eigh 6x6 rank-2 AV=VD");
    HostMatrix vtv = host_matmul(host_transpose(vm, n, n), vm, n, n, n);
    expect_close(to_float(vtv), host_identity(n), 1e-4, "eigh 6x6 rank-2 VtV=I");
  }

  // Values only takes the same path through the sweep.
  {
    const double vec[5] = {1.0, -2.0, 3.0, 0.5, 4.0};
    const int n = 5;
    double norm = 0.0;
    for (double x : vec) {
      norm += x * x;
    }
    HostMatrix a(n * n, 0.0);
    for (int i = 0; i < n; ++i) {
      for (int j = 0; j < n; ++j) {
        a[i * n + j] = vec[i] * vec[j];
      }
    }
    array device = device_matrix(stream, a, Shape{n, n});
    auto vals = readback_f32(stream, linalg::eigvalsh(device, "L", stream));
    expect_close(vals, HostMatrix{0.0, 0.0, 0.0, 0.0, norm}, 1e-4, "eigvalsh 5x5 rank-1 spectrum");
  }
}

// A well-scaled block beside one entry many orders of magnitude larger
// (Kilo / w7C on #2697). A sweep-level stop that compares the off-diagonals
// with the largest entry of the matrix ends the sweeps while this block
// still has off-diagonals of its own size: with a 1e6 entry the bound is
// about 1.9 and the block's 2 - sqrt(2) and 2 + sqrt(2) came back as
// 0.633974552 and 3.38644552. The block's eigenvalues are 2 - sqrt(2),
// 2 and 2 + sqrt(2).
TEST_CASE("eigh keeps a well-scaled block exact beside a large entry") {
  if (!compute_available()) {
    return;
  }
  auto stream = gpu_stream();
  const double rt2 = std::sqrt(2.0);
  for (double big : {1.0e6, 1.0e20, 1.0e-20}) {
    const int n = 4;
    HostMatrix a(n * n, 0.0);
    a[0] = big;
    a[1 * n + 1] = 2.0;
    a[1 * n + 2] = 1.0;
    a[2 * n + 1] = 1.0;
    a[2 * n + 2] = 2.0;
    a[2 * n + 3] = 1.0;
    a[3 * n + 2] = 1.0;
    a[3 * n + 3] = 2.0;
    std::string label = " big " + std::to_string(big);
    array device = device_matrix(stream, a, Shape{n, n});
    auto [w, v] = linalg::eigh(device, "L", stream);
    auto w_flat = readback_f32(stream, w);
    auto v_flat = readback_f32(stream, v);
    // The block's three eigenvalues to 1e-5 whatever the large entry is;
    // the large one relative to itself (float32 holds 1e20 to 1e-7).
    HostMatrix block_ref = {2.0 - rt2, 2.0, 2.0 + rt2};
    int first = 0;
    if (big > 1.0) {
      // Ascending order puts the large entry last.
      CHECK_MESSAGE(
          std::abs(static_cast<double>(w_flat[3]) - big) <= 1e-5 * big,
          "large eigenvalue ",
          label,
          ": device ",
          w_flat[3],
          " vs host ",
          big);
    } else {
      // Ascending order puts the small entry first.
      CHECK_MESSAGE(
          std::abs(static_cast<double>(w_flat[0]) - big) <= 1e-5 * big,
          "small eigenvalue ",
          label,
          ": device ",
          w_flat[0],
          " vs host ",
          big);
      first = 1;
    }
    std::vector<float> block_vals(w_flat.begin() + first, w_flat.begin() + first + 3);
    expect_close(block_vals, block_ref, 1e-5, "block spectrum" + label);
    HostMatrix vm = reshape(v_flat, 0, n, n);
    HostMatrix vtv = host_matmul(host_transpose(vm, n, n), vm, n, n, n);
    expect_close(to_float(vtv), host_identity(n), 1e-4, "VtV=I" + label);
    // The residual of every pair, the small one especially — a sweep that
    // stops on a matrix-scale bound leaves the block's small eigenvalue
    // with a residual of the block's own size.
    // r_i = max_j |(A v_i)_j - lambda_i v_i_j| in double precision on the
    // host, against the pair's own scale (the large pair against itself,
    // the block pairs against the block).
    for (int i = 0; i < n; ++i) {
      double lambda_i = static_cast<double>(w_flat[i]);
      double residual = 0.0;
      for (int j = 0; j < n; ++j) {
        double av_j = 0.0;
        for (int k = 0; k < n; ++k) {
          av_j += a[j * n + k] * static_cast<double>(v_flat[k * n + i]);
        }
        residual = std::max(residual,
                            std::abs(av_j - lambda_i * static_cast<double>(v_flat[j * n + i])));
      }
      double bound = 1e-5 * std::max(1.0, std::abs(lambda_i));
      CHECK_MESSAGE(
          residual <= bound,
          "residual pair ",
          i,
          label,
          ": device ",
          residual,
          " vs bound ",
          bound);
    }
  }
}

TEST_CASE("inverse pivot search holds past one workgroup stride") {
  if (!compute_available()) {
    return;
  }
  auto stream = gpu_stream();

  // 257x257 identity: before the -1.0 pivot sentinel fix, tid=0 overwrote
  // row 0's pivot (1.0) with row 256's entry (0.0) and reported singular.
  {
    const int n = 257;
    HostMatrix eye = host_identity(n);
    array device = device_matrix(stream, eye, Shape{n, n});
    auto flat = readback_f32(stream, linalg::inv(device, stream));
    REQUIRE_EQ(flat.size(), static_cast<size_t>(n * n));
    for (int i = 0; i < n; ++i) {
      for (int j = 0; j < n; ++j) {
        float want = (i == j) ? 1.0f : 0.0f;
        CHECK_LE(std::abs(flat[static_cast<size_t>(i) * n + j] - want), 1e-5f);
      }
    }
  }

  // 257x257 row-permuted identity swapping rows 0 and 256: column 0's only
  // nonzero pivot sits at row 256 (later stride for both WG=128 and WG=256),
  // requiring the later-stride candidate to win the reduction.
  {
    const int n = 257;
    HostMatrix perm = host_identity(n);
    for (int j = 0; j < n; ++j) {
      std::swap(perm[0 * n + j], perm[256 * n + j]);
    }
    array device = device_matrix(stream, perm, Shape{n, n});
    auto flat = readback_f32(stream, linalg::inv(device, stream));
    REQUIRE_EQ(flat.size(), static_cast<size_t>(n * n));
    for (int i = 0; i < n; ++i) {
      for (int j = 0; j < n; ++j) {
        float want = static_cast<float>(perm[static_cast<size_t>(i) * n + j]);
        CHECK_LE(std::abs(flat[static_cast<size_t>(i) * n + j] - want), 1e-5f);
      }
    }
  }

  // 300x300 diagonally dominant general inverse past LINALG_WG (128 / 256).
  {
    const int n = 300;
    std::mt19937 gen(43);
    HostMatrix a = host_diag_dominant(gen, n);
    array device = device_matrix(stream, a, Shape{n, n});
    auto flat = readback_f32(stream, linalg::inv(device, stream));
    HostMatrix product =
        host_matmul(a, HostMatrix(flat.begin(), flat.end()), n, n, n);
    expect_close(to_float(product), host_identity(n), 2e-2, "inverse 300");
  }
}

TEST_CASE("batched inverse and tri_inv past the one-dispatch clamp") {
  if (!compute_available()) {
    return;
  }
  auto stream = gpu_stream();
  const int batch = 66000;
  const int n = 2;
  const std::vector<int> sampled = {0, 1, 65534, 65535, 65536, batch - 1};

  // Distinct invertible 2x2 matrices: [[a, b], [0, d]] (upper) and transpose (lower).
  std::vector<double> upper_flat(static_cast<size_t>(batch) * n * n);
  std::vector<double> lower_flat(static_cast<size_t>(batch) * n * n);
  for (int b = 0; b < batch; ++b) {
    double a = 1.0 + double((b % 13) + 1) * 0.25;
    double c = double((b % 7) - 3) * 0.2;
    double d = 1.5 + double((b % 11) + 1) * 0.25;
    size_t off = static_cast<size_t>(b) * 4u;
    upper_flat[off + 0] = a;
    upper_flat[off + 1] = c;
    upper_flat[off + 2] = 0.0;
    upper_flat[off + 3] = d;
    lower_flat[off + 0] = a;
    lower_flat[off + 1] = 0.0;
    lower_flat[off + 2] = c;
    lower_flat[off + 3] = d;
  }

  array dev_upper = device_matrix(stream, upper_flat, Shape{batch, n, n});
  array dev_lower = device_matrix(stream, lower_flat, Shape{batch, n, n});

  // 1. General inverse across chunk boundary (head 0 and tail 65535+).
  {
    auto got = readback_f32(stream, linalg::inv(dev_upper, stream));
    for (int b : sampled) {
      HostMatrix mat(
          upper_flat.begin() + static_cast<size_t>(b) * 4u,
          upper_flat.begin() + static_cast<size_t>(b + 1) * 4u);
      HostMatrix prod = host_matmul(mat, reshape(got, static_cast<size_t>(b) * 4u, n, n), n, n, n);
      expect_close(to_float(prod), host_identity(n), 1e-4, "inv batch " + std::to_string(b));
    }
  }

  // 2. Triangular inverse (upper and lower) across chunk boundary.
  for (bool upper : {true, false}) {
    const auto& src_flat = upper ? upper_flat : lower_flat;
    const array& dev = upper ? dev_upper : dev_lower;
    auto got = readback_f32(stream, linalg::tri_inv(dev, upper, stream));
    for (int b : sampled) {
      HostMatrix mat(
          src_flat.begin() + static_cast<size_t>(b) * 4u,
          src_flat.begin() + static_cast<size_t>(b + 1) * 4u);
      HostMatrix prod = host_matmul(mat, reshape(got, static_cast<size_t>(b) * 4u, n, n), n, n, n);
      expect_close(
          to_float(prod),
          host_identity(n),
          1e-4,
          std::string(upper ? "tri_inv upper batch " : "tri_inv lower batch ") +
              std::to_string(b));
    }
  }

  // 3. Singular matrix in the second dispatch chunk (index 65537) must report
  //    to status[65537] and raise the named error for both general and tri_inv.
  {
    std::vector<double> sing_flat(static_cast<size_t>(batch) * n * n, 0.0);
    for (int b = 0; b < batch; ++b) {
      if (b != 65537) {
        sing_flat[static_cast<size_t>(b) * 4u + 0] = 1.0;
        sing_flat[static_cast<size_t>(b) * 4u + 3] = 1.0;
      }
    }
    array dev_sing = device_matrix(stream, sing_flat, Shape{batch, n, n});
    auto err_inv = evaluation_error(linalg::inv(dev_sing, stream));
    CHECK_MESSAGE(
        contains_all(err_inv, {"Inverse", "singular"}),
        "unexpected inv error: ",
        err_inv);
    for (bool upper : {false, true}) {
      auto err_tri = evaluation_error(linalg::tri_inv(dev_sing, upper, stream));
      CHECK_MESSAGE(
          contains_all(err_tri, {"Inverse", "nonzero diagonal"}),
          "unexpected tri_inv error: ",
          err_tri);
    }
  }
}

// The cases below cross the block sizes of the multi-workgroup kernels
// (32-wide Cholesky tiles and QR panels, k > 64 for the bidiagonal SVD).
// Every other case in this file stays inside one block.
namespace {

HostMatrix host_uniform(std::mt19937& gen, size_t count) {
  std::uniform_real_distribution<double> dist(-1.0, 1.0);
  HostMatrix a(count);
  for (auto& value : a) {
    value = dist(gen);
  }
  return a;
}

double max_abs_diff(const HostMatrix& a, const HostMatrix& b) {
  REQUIRE_EQ(a.size(), b.size());
  double worst = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    double diff = std::abs(a[i] - b[i]);
    // Negated so a NaN counts as the worst value.
    if (!(diff <= worst)) {
      worst = diff;
    }
  }
  return worst;
}

// Largest entry of |X^T X - I| for the leading columns of X.
double orthogonality_error(const HostMatrix& x, int rows, int cols) {
  return max_abs_diff(
      host_matmul(host_transpose(x, rows, cols), x, cols, rows, cols),
      host_identity(cols));
}

// Full factors and the values-only route against the host spectrum. Errors
// are relative to the largest singular value.
void check_svd(
    const Stream& stream,
    const HostMatrix& a,
    int batch,
    int m,
    int n,
    const std::string& label) {
  const int k = std::min(m, n);
  array device = device_matrix(stream, a, Shape{batch, m, n});
  auto outs = linalg::svd(device, /*compute_uv=*/true, stream);
  auto u_flat = readback_f32(stream, outs[0]);
  auto s_flat = readback_f32(stream, outs[1]);
  auto vt_flat = readback_f32(stream, outs[2]);
  auto s_only = readback_f32(
      stream, linalg::svd(device, /*compute_uv=*/false, stream).at(0));
  REQUIRE_EQ(u_flat.size(), static_cast<size_t>(batch) * m * m);
  REQUIRE_EQ(s_flat.size(), static_cast<size_t>(batch) * k);
  REQUIRE_EQ(vt_flat.size(), static_cast<size_t>(batch) * n * n);
  REQUIRE_EQ(s_only.size(), s_flat.size());
  for (int b = 0; b < batch; ++b) {
    const std::string where = label + " batch " + std::to_string(b);
    CAPTURE(where);
    HostMatrix a_b(
        a.begin() + static_cast<ptrdiff_t>(b) * m * n,
        a.begin() + static_cast<ptrdiff_t>(b + 1) * m * n);
    // host_sym_eigvals stops at absolute cutoffs, so it gets unit entries.
    double unit = 0.0;
    for (double value : a_b) {
      unit = std::max(unit, std::abs(value));
    }
    unit = unit > 0.0 ? unit : 1.0;
    HostMatrix norm = a_b;
    for (auto& value : norm) {
      value /= unit;
    }
    HostMatrix at = host_transpose(norm, m, n);
    HostMatrix eig = m >= n
        ? host_sym_eigvals(host_matmul(at, norm, n, m, n), n)
        : host_sym_eigvals(host_matmul(norm, at, m, n, m), m);
    HostMatrix ref(k);
    for (int i = 0; i < k; ++i) {
      ref[i] = unit * std::sqrt(std::max(eig[k - 1 - i], 0.0));
    }
    const double scale = ref[0] > 0.0 ? ref[0] : 1.0;
    const size_t s0 = static_cast<size_t>(b) * k;
    CHECK(max_abs_diff(reshape(s_flat, s0, 1, k), ref) <= 1e-5 * scale);
    CHECK(max_abs_diff(reshape(s_only, s0, 1, k), ref) <= 1e-5 * scale);
    HostMatrix u = reshape(u_flat, static_cast<size_t>(b) * m * m, m, m);
    HostMatrix vt = reshape(vt_flat, static_cast<size_t>(b) * n * n, n, n);
    CHECK(orthogonality_error(u, m, m) <= 2e-5);
    CHECK(orthogonality_error(vt, n, n) <= 2e-5);
    HostMatrix us(static_cast<size_t>(m) * k);
    for (int i = 0; i < m; ++i) {
      for (int j = 0; j < k; ++j) {
        us[static_cast<size_t>(i) * k + j] =
            u[static_cast<size_t>(i) * m + j] * s_flat[s0 + j];
      }
    }
    HostMatrix vt_top(vt.begin(), vt.begin() + static_cast<ptrdiff_t>(k) * n);
    CHECK(
        max_abs_diff(host_matmul(us, vt_top, m, k, n), a_b) <= 1e-5 * scale);
  }
}

} // namespace

TEST_CASE("blocked cholesky matches the host factor across tiles") {
  if (!compute_available()) {
    return;
  }
  auto stream = gpu_stream();
  std::mt19937 gen(2716);
  // 100 = three full tiles and a 4-wide tail.
  const int n = 100;
  const int batch = 2;
  HostMatrix flat;
  std::vector<HostMatrix> refs;
  for (int b = 0; b < batch; ++b) {
    HostMatrix a = host_spd(gen, n);
    refs.push_back(host_cholesky(a, n));
    flat.insert(flat.end(), a.begin(), a.end());
  }
  array device = device_matrix(stream, flat, Shape{batch, n, n});
  auto lower = readback_f32(stream, linalg::cholesky(device, false, stream));
  auto upper = readback_f32(stream, linalg::cholesky(device, true, stream));
  for (int b = 0; b < batch; ++b) {
    CAPTURE(b);
    const size_t at = static_cast<size_t>(b) * n * n;
    CHECK(max_abs_diff(reshape(lower, at, n, n), refs[b]) <= 2e-5);
    CHECK(
        max_abs_diff(
            reshape(upper, at, n, n), host_transpose(refs[b], n, n)) <= 2e-5);
  }
}

TEST_CASE("blocked qr reconstructs across panels") {
  if (!compute_available()) {
    return;
  }
  auto stream = gpu_stream();
  std::mt19937 gen(2717);
  auto check = [&](const HostMatrix& a, int m, int n, const std::string& label) {
    CAPTURE(label);
    const int k = std::min(m, n);
    auto [q, r] = linalg::qr(device_matrix(stream, a, Shape{m, n}), stream);
    HostMatrix qh = reshape(readback_f32(stream, q), 0, m, k);
    HostMatrix rh = reshape(readback_f32(stream, r), 0, k, n);
    CHECK(orthogonality_error(qh, m, k) <= 1e-5);
    CHECK(max_abs_diff(host_matmul(qh, rh, m, k, n), a) <= 1e-5);
  };
  for (auto [m, n] :
       {std::pair{80, 80}, std::pair{90, 50}, std::pair{50, 90}}) {
    check(
        host_uniform(gen, static_cast<size_t>(m) * n),
        m,
        n,
        "uniform " + std::to_string(m) + "x" + std::to_string(n));
  }
  // Columns whose tail is far below the pivot: the squared tail vanishes
  // against the squared pivot in f32, and the panel phase and the T rebuild
  // must still agree on the reflector.
  const int n = 40;
  HostMatrix near_identity = host_uniform(gen, n * n);
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) {
      near_identity[i * n + j] =
          near_identity[i * n + j] * 1e-5 + (i == j ? 1.0 : 0.0);
    }
  }
  check(near_identity, n, n, "near identity");
}

TEST_CASE("bidiagonal svd matches the host spectrum above the Jacobi cutoff") {
  if (!compute_available()) {
    return;
  }
  auto stream = gpu_stream();
  std::mt19937 gen(2718);
  for (auto [m, n] :
       {std::pair{65, 65}, std::pair{100, 70}, std::pair{70, 100}}) {
    const int batch = 2;
    check_svd(
        stream,
        host_uniform(gen, static_cast<size_t>(batch) * m * n),
        batch,
        m,
        n,
        "uniform " + std::to_string(m) + "x" + std::to_string(n));
  }
  // Spectra that stall a bidiagonal QR iteration without care: clustered,
  // exactly rank-deficient, zero, and entries that need the prescale.
  const int n = 80;
  const size_t cells = static_cast<size_t>(n) * n;
  HostMatrix noise = host_uniform(gen, cells);
  HostMatrix clustered(cells), duplicated(cells), rank_one(cells, 1.0);
  HostMatrix large(cells), small(cells);
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) {
      const size_t at = static_cast<size_t>(i) * n + j;
      clustered[at] = noise[at] * 1e-5 + (i == j ? 1.0 : 0.0);
      duplicated[at] = noise[static_cast<size_t>(i) * n + j / 2 * 2];
      large[at] = noise[at] * 1e12;
      small[at] = noise[at] * 1e-12;
    }
  }
  check_svd(stream, clustered, 1, n, n, "clustered");
  check_svd(stream, duplicated, 1, n, n, "duplicated columns");
  check_svd(stream, rank_one, 1, n, n, "rank one");
  check_svd(stream, HostMatrix(cells, 0.0), 1, n, n, "zero");
  check_svd(stream, large, 1, n, n, "scaled 1e12");
  check_svd(stream, small, 1, n, n, "scaled 1e-12");
}

TEST_CASE("bidiagonal svd batch larger than one scratch slice") {
  if (!compute_available()) {
    return;
  }
  auto stream = gpu_stream();
  // Each 65x65 matrix takes 175,712 bytes of rotation scratch, so a device
  // with a 128 MiB maxStorageBufferRange holds 763 of them per slice.
  const int batch = 770;
  const int n = 65;
  std::mt19937 gen(2719);
  HostMatrix a = host_uniform(gen, static_cast<size_t>(batch) * n * n);
  auto s_flat = readback_f32(
      stream,
      linalg::svd(
          device_matrix(stream, a, Shape{batch, n, n}),
          /*compute_uv=*/false,
          stream)
          .at(0));
  REQUIRE_EQ(s_flat.size(), static_cast<size_t>(batch) * n);
  for (int b : {0, 1, 762, 763, 764, batch - 1}) {
    CAPTURE(b);
    HostMatrix a_b(
        a.begin() + static_cast<ptrdiff_t>(b) * n * n,
        a.begin() + static_cast<ptrdiff_t>(b + 1) * n * n);
    HostMatrix eig = host_sym_eigvals(
        host_matmul(host_transpose(a_b, n, n), a_b, n, n, n), n);
    HostMatrix ref(n);
    for (int i = 0; i < n; ++i) {
      ref[i] = std::sqrt(std::max(eig[n - 1 - i], 0.0));
    }
    CHECK(
        max_abs_diff(reshape(s_flat, static_cast<size_t>(b) * n, 1, n), ref) <=
        1e-5 * ref[0]);
  }
}
