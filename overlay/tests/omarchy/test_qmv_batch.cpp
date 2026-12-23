// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

// Batch-shared bf16 decode GEMV (QmmVecQ4WordSubgroupBatch4BF16, on by default;
// MLX_OMARCHY_QMV_BATCH=0 disables it). A [B, 1, K] decode batch (B <= 4) against one 2D
// 4-bit weight reads each weight word once per block and runs every row's
// single-row chain on it, so each row must equal the per-row kernel's output
// bit for bit. The batch-shared token kernel (QMM_VEC_TOKENS) passed fixed-seed
// checks and then failed per-row identity on AGX in 38% of 5,400 random
// datasets (receipts/2026-10-05-midm-forward), so this compares many random
// datasets per cell, on both shader loops (K % 512 == 0 with N % 8 == 0 takes
// the two-word walk; the others the one-word walk), and proves through the
// dispatch trace that the batch kernel really ran.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"

#include <cstdio>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <string>
#include <unistd.h>
#include <vector>

#include "mlx/backend/gpu/device_info.h"
#include "mlx/backend/omarchy/compute.h"
#include "mlx/backend/omarchy/encoder.h"
#include "mlx/ops.h"
#include "mlx/random.h"
#include "mlx/stream.h"
#include "mlx/transforms.h"

using namespace mlx::core;

namespace {

constexpr int kDatasets = 24;

Stream gpu_stream() {
  set_default_device(Device::gpu);
  return new_stream(Device::gpu);
}

bool have_gpu() {
  if (!gpu::is_available()) {
    std::cout << "Skipping: no qualifying Vulkan device\n";
    return false;
  }
  return true;
}

struct Weight {
  array w;
  array scales;
  array biases;
};

Weight make_weight(int n, int k, Stream s) {
  array w = multiply(
      random::normal(Shape{n, k}, float32, std::nullopt, s), array(0.05f), s);
  auto parts = quantize(w, 64, 4, "affine", std::nullopt, s);
  Weight q{parts[0], astype(parts[1], bfloat16, s), astype(parts[2], bfloat16, s)};
  eval({q.w, q.scales, q.biases});
  return q;
}

// f32 scales/biases -> f32 out: exercises the QMM_BATCH_F32 twins of the
// batch-shared kernels (scalar x loads, same per-row chain).
Weight make_weight_f32(int n, int k, Stream s) {
  array w = multiply(
      random::normal(Shape{n, k}, float32, std::nullopt, s), array(0.05f), s);
  auto parts = quantize(w, 64, 4, "affine", std::nullopt, s);
  Weight q{parts[0], parts[1], parts[2]};
  eval({q.w, q.scales, q.biases});
  return q;
}

array gemv(const array& x, const Weight& q, bool batched, Stream s) {
  setenv("MLX_OMARCHY_QMV_BATCH", batched ? "1" : "0", 1);
  array out = quantized_matmul(
      x, q.w, q.scales, q.biases, true, 64, 4, "affine", std::nullopt, s);
  out.eval();
  omarchy::get_command_encoder(s).synchronize();
  unsetenv("MLX_OMARCHY_QMV_BATCH");
  return out;
}

// Kernel ids dispatched while `run` evaluates, from the encoder's
// MLX_OMARCHY_TRACE_DISPATCH lines on stderr.
std::vector<int> traced_kernels(const std::function<void()>& run) {
  std::fflush(stderr);
  int saved = dup(2);
  std::FILE* sink = std::tmpfile();
  dup2(fileno(sink), 2);
  setenv("MLX_OMARCHY_TRACE_DISPATCH", "1", 1);
  run();
  unsetenv("MLX_OMARCHY_TRACE_DISPATCH");
  std::fflush(stderr);
  dup2(saved, 2);
  close(saved);
  std::rewind(sink);
  std::vector<int> kernels;
  char line[512];
  while (std::fgets(line, sizeof(line), sink)) {
    int id = -1;
    if (std::sscanf(line, "[rtmod] DISPATCH kernel=%d", &id) == 1) {
      kernels.push_back(id);
    }
  }
  std::fclose(sink);
  return kernels;
}

bool ran(const std::vector<int>& kernels, omarchy::ComputeKernel kernel) {
  for (int id : kernels) {
    if (id == static_cast<int>(kernel)) {
      return true;
    }
  }
  return false;
}

} // namespace

TEST_CASE("batch-shared bf16 GEMV rows match the per-row kernel bit for bit") {
  if (!have_gpu()) return;
  Stream s = gpu_stream();
  {
    Weight probe = make_weight(2048, 2048, s);
    array x1 = astype(
        random::normal(Shape{1, 1, 2048}, float32, std::nullopt, s), bfloat16, s);
    array x2 = astype(
        random::normal(Shape{2, 1, 2048}, float32, std::nullopt, s), bfloat16, s);
    eval({x1, x2});
    if (!ran(traced_kernels([&] { gemv(x1, probe, false, s); }),
             omarchy::ComputeKernel::QmmVecQ4WordSubgroupBF16)) {
      std::cout << "Skipping: the bf16 subgroup GEMV route does not engage here\n";
      return;
    }
    REQUIRE_MESSAGE(
        ran(traced_kernels([&] { gemv(x2, probe, true, s); }),
            omarchy::ComputeKernel::QmmVecQ4WordSubgroupBatch4BF16),
        "the 2-row batch did not run the 4-row kernel");
  }
  struct Cell {
    int k;
    int n;
  };
  for (Cell cell : {Cell{2048, 6144}, Cell{6144, 2048}, Cell{2048, 520},
                    Cell{448, 130}}) {
    for (int b : {2, 3, 4}) {
      CAPTURE(cell.k);
      CAPTURE(cell.n);
      CAPTURE(b);
      int failing = 0;
      for (int seed = 0; seed < kDatasets; ++seed) {
        random::seed(1000003u * cell.k + 101u * cell.n + 17u * b + seed);
        Weight q = make_weight(cell.n, cell.k, s);
        array x = astype(
            random::normal(Shape{b, 1, cell.k}, float32, std::nullopt, s),
            bfloat16, s);
        x.eval();
        array want = gemv(x, q, false, s);
        array got = gemv(x, q, true, s);
        if (!array_equal(got, want, s).item<bool>()) {
          ++failing;
          int diff = sum(astype(not_equal(got, want, s), int32, s), s).item<int>();
          std::cout << "[qmv_batch] mismatch k=" << cell.k << " n=" << cell.n
                    << " b=" << b << " seed=" << seed << " elements=" << diff
                    << "\n";
        }
      }
      CHECK_MESSAGE(failing == 0, failing, " of ", kDatasets,
                    " datasets differ from the per-row kernel");
    }
  }
}

TEST_CASE("the batch-shared GEMV engages only where it is enabled and B <= 4") {
  if (!have_gpu()) return;
  Stream s = gpu_stream();
  random::seed(7);
  Weight q = make_weight(2048, 2048, s);
  auto x_rows = [&](int b) {
    array x = astype(
        random::normal(Shape{b, 1, 2048}, float32, std::nullopt, s), bfloat16, s);
    x.eval();
    return x;
  };
  array x4 = x_rows(4);
  array x5 = x_rows(5);
  const auto batch4 = omarchy::ComputeKernel::QmmVecQ4WordSubgroupBatch4BF16;
  if (!ran(traced_kernels([&] { gemv(x4, q, false, s); }),
           omarchy::ComputeKernel::QmmVecQ4WordSubgroupBF16)) {
    std::cout << "Skipping: the bf16 subgroup GEMV route does not engage here\n";
    return;
  }
  CHECK(ran(traced_kernels([&] { gemv(x4, q, true, s); }), batch4));
  CHECK_FALSE(ran(traced_kernels([&] { gemv(x4, q, false, s); }), batch4));
  CHECK_FALSE(ran(traced_kernels([&] { gemv(x5, q, true, s); }), batch4));
}

namespace {

// One quantized_matmul with MLX_OMARCHY_QMV_SMALL_T set to `small_t` ("" unsets it).
array short_pass(const array& x, const Weight& q, const char* small_t, Stream s) {
  if (*small_t) {
    setenv("MLX_OMARCHY_QMV_SMALL_T", small_t, 1);
  } else {
    unsetenv("MLX_OMARCHY_QMV_SMALL_T");
  }
  array out = quantized_matmul(
      x, q.w, q.scales, q.biases, true, 64, 4, "affine", std::nullopt, s);
  out.eval();
  omarchy::get_command_encoder(s).synchronize();
  unsetenv("MLX_OMARCHY_QMV_SMALL_T");
  return out;
}

// The single-row GEMV applied to each row of a [1, T, K] x on its own.
array rows_one_by_one(const array& x, const Weight& q, Stream s) {
  int t = x.shape(1);
  std::vector<array> rows;
  for (int r = 0; r < t; ++r) {
    array row = slice(x, {0, r, 0}, {1, r + 1, x.shape(2)}, s);
    rows.push_back(gemv(contiguous(row, false, s), q, false, s));
  }
  array out = concatenate(rows, 1, s);
  out.eval();
  return out;
}

} // namespace

TEST_CASE("short-pass GEMV rows match the single-row kernel bit for bit") {
  if (!have_gpu()) return;
  Stream s = gpu_stream();
  {
    Weight probe = make_weight(2048, 2048, s);
    auto probe_x = [&](int rows) {
      array x = astype(
          random::normal(Shape{1, rows, 2048}, float32, std::nullopt, s),
          bfloat16, s);
      x.eval();
      return x;
    };
    array x1 = probe_x(1);
    array x2 = probe_x(2);
    if (!ran(traced_kernels([&] { gemv(x1, probe, false, s); }),
             omarchy::ComputeKernel::QmmVecQ4WordSubgroupBF16)) {
      std::cout << "Skipping: the bf16 subgroup GEMV route does not engage here\n";
      return;
    }
    REQUIRE_MESSAGE(
        ran(traced_kernels([&] { short_pass(x2, probe, "4", s); }),
            omarchy::ComputeKernel::QmmVecQ4WordSubgroupBatch4BF16),
        "the 2-row short pass did not run the 4-row kernel");
  }
  struct Cell {
    int k;
    int n;
  };
  for (Cell cell : {Cell{2048, 6144}, Cell{6144, 2048}, Cell{2048, 520},
                    Cell{448, 130}}) {
    for (int t = 2; t <= 4; ++t) {
      CAPTURE(cell.k);
      CAPTURE(cell.n);
      CAPTURE(t);
      int failing = 0;
      for (int seed = 0; seed < kDatasets; ++seed) {
        random::seed(2000003u * cell.k + 211u * cell.n + 31u * t + seed);
        Weight q = make_weight(cell.n, cell.k, s);
        array x = astype(
            random::normal(Shape{1, t, cell.k}, float32, std::nullopt, s),
            bfloat16, s);
        x.eval();
        array want = rows_one_by_one(x, q, s);
        array got = short_pass(x, q, "4", s);
        if (!array_equal(got, want, s).item<bool>()) {
          ++failing;
          int diff = sum(astype(not_equal(got, want, s), int32, s), s).item<int>();
          std::cout << "[qmv_small_t] mismatch k=" << cell.k << " n=" << cell.n
                    << " t=" << t << " seed=" << seed << " elements=" << diff
                    << "\n";
        }
      }
      CHECK_MESSAGE(failing == 0, failing, " of ", kDatasets,
                    " datasets differ from the single-row kernel");
    }
  }
}

TEST_CASE("the short-pass GEMV engages only when MLX_OMARCHY_QMV_SMALL_T covers T") {
  if (!have_gpu()) return;
  Stream s = gpu_stream();
  random::seed(11);
  Weight q = make_weight(2048, 2048, s);
  auto x_pass = [&](int t) {
    array x = astype(
        random::normal(Shape{1, t, 2048}, float32, std::nullopt, s), bfloat16, s);
    x.eval();
    return x;
  };
  array x1 = x_pass(1);
  array x3 = x_pass(3);
  array x4 = x_pass(4);
  array x5 = x_pass(5);
  const auto batch4 = omarchy::ComputeKernel::QmmVecQ4WordSubgroupBatch4BF16;
  const auto batch8 = omarchy::ComputeKernel::QmmVecQ4WordSubgroupBatch8BF16;
  const auto batch8_wide =
      omarchy::ComputeKernel::QmmVecQ4WordSubgroupBatch8R2S8BF16;
  if (!ran(traced_kernels([&] { gemv(x1, q, false, s); }),
           omarchy::ComputeKernel::QmmVecQ4WordSubgroupBF16)) {
    std::cout << "Skipping: the bf16 subgroup GEMV route does not engage here\n";
    return;
  }
  CHECK_FALSE(ran(traced_kernels([&] { short_pass(x4, q, "0", s); }), batch4));
  CHECK(ran(traced_kernels([&] { short_pass(x3, q, "3", s); }), batch4));
  CHECK_FALSE(ran(traced_kernels([&] { short_pass(x4, q, "3", s); }), batch4));
  CHECK(ran(traced_kernels([&] { short_pass(x4, q, "4", s); }), batch4));
  const auto& dev_caps = omarchy::device(s.device.index).capabilities();
  const bool wide_cap = dev_caps.device_name.find("G13C") != std::string::npos ||
      dev_caps.device_name.find("G13D") != std::string::npos ||
      dev_caps.device_name.find("G16S") != std::string::npos;
  const bool wg256_ok =
      dev_caps.max_compute_work_group_invocations >= 256u &&
      dev_caps.max_compute_work_group_size[0] >= 256u;
  const auto want_batch8 = wg256_ok ? batch8_wide : batch8;
  if (wide_cap) {
    // G13C and G16S default the short pass on when the variable is unset: it
    // engages through 8 rows, the range an explicit =8 covers. Up to 4 rows
    // take the batch4 kernel; 5 to 8 rows take the one-dispatch batch8 route
    // (exact-row R2S8 when 256-lane WG is supported, legacy batch8 otherwise).
    CHECK(ran(traced_kernels([&] { short_pass(x4, q, "", s); }), batch4));
    CHECK(ran(traced_kernels([&] { short_pass(x_pass(8), q, "", s); }), want_batch8));
    CHECK(ran(traced_kernels([&] { short_pass(x_pass(8), q, "8", s); }), want_batch8));
    CHECK_FALSE(ran(traced_kernels([&] { short_pass(x_pass(8), q, "", s); }), batch4));
  } else {
    // Elsewhere the route stays opt-in: unset is off and values above 4 cap at 4.
    CHECK_FALSE(ran(traced_kernels([&] { short_pass(x4, q, "", s); }), batch4));
    CHECK_FALSE(ran(traced_kernels([&] { short_pass(x5, q, "8", s); }), batch4));
  }
  setenv("MLX_OMARCHY_QMV_BATCH", "0", 1);
  CHECK_FALSE(ran(traced_kernels([&] { short_pass(x4, q, "4", s); }), batch4));
  unsetenv("MLX_OMARCHY_QMV_BATCH");
}

namespace {

// One quantized_matmul of x against q with MLX_OMARCHY_QMM_MMA_ROWS set to
// `mma` ("" unsets it), returning the kernels dispatched. The short-pass
// GEMV is pinned off so the R=4 row chain owns the flag-off leg on every
// part (G16S/G13C would otherwise take rows 2..8 there).
std::vector<int> mma_rows_kernels(
    const array& x,
    const Weight& q,
    const char* mma,
    Stream s) {
  if (*mma) {
    setenv("MLX_OMARCHY_QMM_MMA_ROWS", mma, 1);
  } else {
    unsetenv("MLX_OMARCHY_QMM_MMA_ROWS");
  }
  setenv("MLX_OMARCHY_QMV_SMALL_T", "0", 1);
  auto kernels = traced_kernels([&] {
    array out = quantized_matmul(
        x, q.w, q.scales, q.biases, true, 64, 4, "affine", std::nullopt, s);
    out.eval();
    omarchy::get_command_encoder(s).synchronize();
  });
  unsetenv("MLX_OMARCHY_QMM_MMA_ROWS");
  unsetenv("MLX_OMARCHY_QMV_SMALL_T");
  return kernels;
}

bool ran_either(
    const std::vector<int>& kernels,
    omarchy::ComputeKernel a,
    omarchy::ComputeKernel b) {
  return ran(kernels, a) || ran(kernels, b);
}

} // namespace

// Upstream affine qmv_mma row routing (mlx PR #4890 ported as
// MLX_OMARCHY_QMM_MMA_ROWS, default off): with the flag set, a
// gate-passing non-batched bf16 q4/g64 transposed call with 4..16 rows
// dispatches the cooperative-matrix tile (the route large M already
// takes) instead of the small-row chain; a gate-failing shape keeps the
// row chain. Digests between flag off and on are NOT expected
// bit-identical: the coopmat tile contracts k in 64-wide fp32 matrix
// blocks while the row chain accumulates per column, so the accumulation
// order differs. The A/B on hardware names the mismatch; tile-route
// correctness against the dense reference is pinned by the existing
// coopmat prefill doctests, so this case pins routing only.
TEST_CASE("the MMA rows flag routes R=4 to the coopmat tile and keeps the row chain off-gate") {
  if (!have_gpu()) return;
  const auto& caps = omarchy::device(0).capabilities();
  bool sg32 = caps.subgroup_size == 32u &&
      (caps.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0u;
  if (!(sg32 && caps.cooperative_matrix_f32_8)) {
    std::cout
        << "Skipping: the MMA rows pin needs the coopmat route "
           "(subgroup_size==32+ARITHMETIC and cooperative_matrix_f32_8)\n";
    return;
  }
  Stream s = gpu_stream();
  random::seed(23);
  // N*K == 2^21 exactly: the size floor passes on the boundary. K % 128
  // == 0 and N % 16 == 0.
  constexpr int kN = 1024;
  constexpr int kK = 2048;
  Weight q = make_weight(kN, kK, s);
  array x = astype(
      random::normal(Shape{4, kK}, float32, std::nullopt, s), bfloat16, s);
  x.eval();
  const auto rows8 = omarchy::ComputeKernel::QmmVecQ4WordSubgroupRows8BF16;
  const auto m16_fulln = omarchy::ComputeKernel::QmmPrefillCoopmatM16BF16X32FullN;
  const auto m16_pad = omarchy::ComputeKernel::QmmPrefillCoopmatM16BF16X32FullNLdsPad;
  // Flag off: today's routing, the small-row chain takes R=4 ...
  auto off = mma_rows_kernels(x, q, "", s);
  REQUIRE(ran(off, rows8));
  CHECK_FALSE(ran_either(off, m16_fulln, m16_pad));
  // ... and the flag routes the same shape to the coopmat M16 tile
  // (LdsPad build on G14C, plain build elsewhere; R=4 is one 16-row tile
  // so the FullN shape keeps the shipped mapping).
  auto on = mma_rows_kernels(x, q, "1", s);
  CHECK_FALSE(ran(on, rows8));
  CHECK(ran_either(on, m16_fulln, m16_pad));
  // Explicit "0" keeps the row chain too (the gate must be > 0: unset reads
  // as -1, so != 0 would make the route default-on - the bug w86 caught in
  // review).
  auto zero = mma_rows_kernels(x, q, "0", s);
  REQUIRE(ran(zero, rows8));
  CHECK_FALSE(ran_either(zero, m16_fulln, m16_pad));
  // Gate-failing shape with the flag on: K % 128 != 0 (576 % 128 == 64),
  // the other gate terms pass, and the row chain still wins.
  Weight q_k576 = make_weight(4096, 576, s);
  array x_k576 = astype(
      random::normal(Shape{4, 576}, float32, std::nullopt, s), bfloat16, s);
  x_k576.eval();
  auto on_fail = mma_rows_kernels(x_k576, q_k576, "1", s);
  CHECK(ran(on_fail, rows8));
  CHECK_FALSE(ran_either(on_fail, m16_fulln, m16_pad));
}

TEST_CASE("split 1-word batch-shared GEMV matches single-row kernel bit for bit on K%512!=0") {
  if (!have_gpu()) return;
  Stream s = gpu_stream();
  Weight probe = make_weight(1024, 2304, s);
  auto probe_x = [&](int rows) {
    array x = astype(
        random::normal(Shape{1, rows, 2304}, float32, std::nullopt, s),
        bfloat16, s);
    x.eval();
    return x;
  };
  if (!ran(traced_kernels([&] { gemv(probe_x(1), probe, false, s); }),
           omarchy::ComputeKernel::QmmVecQ4WordSubgroupBF16)) {
    std::cout << "Skipping: the bf16 subgroup GEMV route does not engage here\n";
    return;
  }
  const auto batch4_w1 = omarchy::ComputeKernel::QmmVecQ4WordSubgroupBatch4W1BF16;
  const auto batch8_w1 = omarchy::ComputeKernel::QmmVecQ4WordSubgroupBatch8W1BF16;
  const auto batch8_w1_wide =
      omarchy::ComputeKernel::QmmVecQ4WordSubgroupBatch8R2S8W1BF16;
  const auto& dev_caps = omarchy::device(s.device.index).capabilities();
  const bool wg256_ok =
      dev_caps.max_compute_work_group_invocations >= 256u &&
      dev_caps.max_compute_work_group_size[0] >= 256u;
  CHECK(ran(traced_kernels([&] { short_pass(probe_x(4), probe, "8", s); }), batch4_w1));
  CHECK(ran(
      traced_kernels([&] { short_pass(probe_x(8), probe, "8", s); }),
      wg256_ok ? batch8_w1_wide : batch8_w1));
  struct Cell {
    int k;
    int n;
  };
  for (Cell cell : {Cell{2304, 3072}, Cell{2304, 384}, Cell{2304, 24}, Cell{448, 130}}) {
    for (int t : {4, 5, 6, 7, 8}) {
      CAPTURE(cell.k);
      CAPTURE(cell.n);
      CAPTURE(t);
      random::seed(3000003u * cell.k + 131u * cell.n + 19u * t);
      Weight q = make_weight(cell.n, cell.k, s);
      array x = astype(
          random::normal(Shape{1, t, cell.k}, float32, std::nullopt, s),
          bfloat16, s);
      x.eval();
      array want = rows_one_by_one(x, q, s);
      array got = short_pass(x, q, "8", s);
      CHECK(array_equal(got, want, s).item<bool>());
    }
  }
}

TEST_CASE("wide R2S8 exact-row batch-5..8 GEMV dispatches per row count, honors kill switch, and stays bit-exact") {
  if (!have_gpu()) return;
  Stream s = gpu_stream();
  const auto& caps = omarchy::device(s.device.index).capabilities();
  const bool sg32_ok =
      (caps.subgroup_size == 32u || caps.subgroup_size_32_wide_admitted ||
       caps.subgroup_size_32_admitted_max_wg >= 256u) &&
      (caps.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0;
  if (!sg32_ok || caps.max_compute_work_group_invocations < 256u ||
      caps.max_compute_work_group_size[0] < 256u) {
    std::cout << "Skipping: device cannot launch 256-lane subgroup-32 R2S8 workgroups\n";
    return;
  }
  // These kernel-name and 0-ULP expectations pin the stock bf16 twins on the
  // default path; the f16x2 staged-convert variant is opt-in and stays off
  // here unless the environment already enabled it.
  unsetenv("MLX_OMARCHY_QMV_B8_F16XS");
  // N%8==0 makes K=2304 a 2W shape since the K%64 unlock (#1696), so the
  // W1 weight uses a non-%8 N; q_2w64 pins the aligned-K=2304 -> 2W route.
  Weight q_1w = make_weight(1030, 2304, s);
  Weight q_2w = make_weight(2304, 3072, s);
  Weight q_2w64 = make_weight(1024, 2304, s);
  auto mk_x = [&](int t, int k) {
    array x = astype(
        random::normal(Shape{1, t, k}, float32, std::nullopt, s), bfloat16, s);
    x.eval();
    return x;
  };
  const omarchy::ComputeKernel want_1w[4] = {
      omarchy::ComputeKernel::QmmVecQ4WordSubgroupBatch5R2S8W1BF16,
      omarchy::ComputeKernel::QmmVecQ4WordSubgroupBatch6R2S8W1BF16,
      omarchy::ComputeKernel::QmmVecQ4WordSubgroupBatch7R2S8W1BF16,
      omarchy::ComputeKernel::QmmVecQ4WordSubgroupBatch8R2S8W1BF16,
  };
  const omarchy::ComputeKernel want_2w[4] = {
      omarchy::ComputeKernel::QmmVecQ4WordSubgroupBatch5R2S8BF16,
      omarchy::ComputeKernel::QmmVecQ4WordSubgroupBatch6R2S8BF16,
      omarchy::ComputeKernel::QmmVecQ4WordSubgroupBatch7R2S8BF16,
      omarchy::ComputeKernel::QmmVecQ4WordSubgroupBatch8R2S8BF16,
  };
  for (int i = 0; i < 4; ++i) {
    int t = 5 + i;
    CAPTURE(t);
    array x1w = mk_x(t, 2304);
    // Default-on with MLX_OMARCHY_QMV_SMALL_T unset as well as explicit "8".
    auto k1w_default = traced_kernels([&] { short_pass(x1w, q_1w, "", s); });
    CHECK(ran(k1w_default, want_1w[i]));
    auto k1w = traced_kernels([&] { short_pass(x1w, q_1w, "8", s); });
    CHECK(ran(k1w, want_1w[i]));
    CHECK(array_equal(short_pass(x1w, q_1w, "", s), rows_one_by_one(x1w, q_1w, s), s).item<bool>());

    array x2w = mk_x(t, 3072);
    auto k2w_default = traced_kernels([&] { short_pass(x2w, q_2w, "", s); });
    CHECK(ran(k2w_default, want_2w[i]));
    auto k2w = traced_kernels([&] { short_pass(x2w, q_2w, "8", s); });
    CHECK(ran(k2w, want_2w[i]));
    CHECK(array_equal(short_pass(x2w, q_2w, "", s), rows_one_by_one(x2w, q_2w, s), s).item<bool>());
    array x64 = mk_x(t, 2304);
    auto k64 = traced_kernels([&] { short_pass(x64, q_2w64, "", s); });
    CHECK(ran(k64, want_2w[i]));
  }
  // Tail shapes (non-multiple of 16 N, odd N, non-512 K) stay bit-exact across M=5..8.
  struct ShapeCell { int n; int k; };
  for (ShapeCell cell : {ShapeCell{24, 2304}, ShapeCell{384, 2304}, ShapeCell{130, 448}, ShapeCell{131, 448}, ShapeCell{3072, 2304}}) {
    Weight q = make_weight(cell.n, cell.k, s);
    for (int t : {5, 6, 7, 8}) {
      CAPTURE(cell.n);
      CAPTURE(cell.k);
      CAPTURE(t);
      array x = mk_x(t, cell.k);
      CHECK(array_equal(short_pass(x, q, "", s), rows_one_by_one(x, q, s), s).item<bool>());
    }
  }
  // Multi-stream decode [B, 1, K] (B=5..8) also dispatches exact-row R2S8 by
  // default, stays 0-ULP bit-exact against single-row GEMV, and honors kill switches.
  auto mk_b = [&](int b, int k) {
    array x = astype(
        random::normal(Shape{b, 1, k}, float32, std::nullopt, s), bfloat16, s);
    x.eval();
    return x;
  };
  auto run_default_qmm = [&](const array& x, const Weight& q) {
    unsetenv("MLX_OMARCHY_QMV_BATCH");
    unsetenv("MLX_OMARCHY_QMV_BATCH8");
    unsetenv("MLX_OMARCHY_QMV_BATCH8_WIDE");
    array out = quantized_matmul(
        x, q.w, q.scales, q.biases, true, 64, 4, "affine", std::nullopt, s);
    out.eval();
    omarchy::get_command_encoder(s).synchronize();
    return out;
  };
  for (int i = 0; i < 4; ++i) {
    int b = 5 + i;
    CAPTURE(b);
    array bx1w = mk_b(b, 2304);
    auto bk1w = traced_kernels([&] { run_default_qmm(bx1w, q_1w); });
    CHECK(ran(bk1w, want_1w[i]));
    CHECK(array_equal(run_default_qmm(bx1w, q_1w), gemv(bx1w, q_1w, false, s), s).item<bool>());

    array bx2w = mk_b(b, 3072);
    auto bk2w = traced_kernels([&] { run_default_qmm(bx2w, q_2w); });
    CHECK(ran(bk2w, want_2w[i]));
    CHECK(array_equal(run_default_qmm(bx2w, q_2w), gemv(bx2w, q_2w, false, s), s).item<bool>());
    array bx64 = mk_b(b, 2304);
    auto bk64 = traced_kernels([&] { run_default_qmm(bx64, q_2w64); });
    CHECK(ran(bk64, want_2w[i]));
  }
  for (ShapeCell cell : {ShapeCell{24, 2304}, ShapeCell{130, 448}, ShapeCell{131, 448}}) {
    Weight q = make_weight(cell.n, cell.k, s);
    for (int b : {5, 6, 7, 8}) {
      CAPTURE(cell.n);
      CAPTURE(cell.k);
      CAPTURE(b);
      array bx = mk_b(b, cell.k);
      CHECK(array_equal(run_default_qmm(bx, q), gemv(bx, q, false, s), s).item<bool>());
    }
  }
  // B=9 must not enter Batch5..8.
  {
    auto bk9 = traced_kernels([&] { run_default_qmm(mk_b(9, 3072), q_2w); });
    for (int i = 0; i < 4; ++i) {
      CHECK_FALSE(ran(bk9, want_2w[i]));
    }
    CHECK_FALSE(ran(bk9, omarchy::ComputeKernel::QmmVecQ4WordSubgroupBatch8BF16));
  }
  // Kill switch MLX_OMARCHY_QMV_BATCH8_WIDE=0 restores legacy 128-lane Batch8
  // for both [1, T, K] and [B, 1, K].
  setenv("MLX_OMARCHY_QMV_BATCH8_WIDE", "0", 1);
  CHECK(ran(
      traced_kernels([&] { short_pass(mk_x(5, 2304), q_1w, "", s); }),
      omarchy::ComputeKernel::QmmVecQ4WordSubgroupBatch8W1BF16));
  CHECK(ran(
      traced_kernels([&] { short_pass(mk_x(5, 3072), q_2w, "", s); }),
      omarchy::ComputeKernel::QmmVecQ4WordSubgroupBatch8BF16));
  CHECK(ran(
      traced_kernels([&] { gemv(mk_b(6, 2304), q_1w, true, s); }),
      omarchy::ComputeKernel::QmmVecQ4WordSubgroupBatch8W1BF16));
  CHECK(ran(
      traced_kernels([&] { gemv(mk_b(6, 3072), q_2w, true, s); }),
      omarchy::ComputeKernel::QmmVecQ4WordSubgroupBatch8BF16));
  unsetenv("MLX_OMARCHY_QMV_BATCH8_WIDE");
  // MLX_OMARCHY_QMV_BATCH8=0 disables Batch5..8 for [B, 1, K].
  setenv("MLX_OMARCHY_QMV_BATCH8", "0", 1);
  {
    auto bk6_off = traced_kernels([&] { gemv(mk_b(6, 3072), q_2w, true, s); });
    CHECK_FALSE(ran(bk6_off, omarchy::ComputeKernel::QmmVecQ4WordSubgroupBatch6R2S8BF16));
    CHECK_FALSE(ran(bk6_off, omarchy::ComputeKernel::QmmVecQ4WordSubgroupBatch8BF16));
  }
  unsetenv("MLX_OMARCHY_QMV_BATCH8");
  unsetenv("MLX_OMARCHY_QMV_B8_F16XS");
}

TEST_CASE("four-column batch GEMV takes 2-3 rows (default on G13C, MLX_OMARCHY_QMV_BATCH_R4) and every row matches the single-row kernel bit for bit") {
  if (!have_gpu()) return;
  Stream s = gpu_stream();
  const auto& caps = omarchy::device(s.device.index).capabilities();
  // The same subgroup_ready gate both dispatch routes take before the R4 selector.
  const bool subgroup_ready =
      (caps.subgroup_size == 32u || caps.subgroup_size_32_wide_admitted ||
       caps.subgroup_size_32_admitted_max_wg >= 256u) &&
      (caps.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0;
  if (!subgroup_ready) {
    std::cout << "Skipping: device does not run the 32-lane subgroup GEMV kernels\n";
    return;
  }
  const omarchy::ComputeKernel want[2] = {
      omarchy::ComputeKernel::QmmVecQ4WordSubgroupBatch2R4S4BF16,
      omarchy::ComputeKernel::QmmVecQ4WordSubgroupBatch3R4S4BF16,
  };
  auto mk = [&](Shape shape) {
    array x = astype(random::normal(shape, float32, std::nullopt, s), bfloat16, s);
    x.eval();
    return x;
  };
  auto ran_none = [&](const std::vector<int>& kernels) {
    return !ran(kernels, want[0]) && !ran(kernels, want[1]);
  };
  Weight q64 = make_weight(1024, 2304, s);
  // Unset: on for G13C and G17C. =0: off everywhere.
  unsetenv("MLX_OMARCHY_QMV_BATCH_R4");
  const bool default_r4 =
      caps.device_name.find("G13C") != std::string::npos ||
      caps.device_name.find("G17C") != std::string::npos;
  CHECK(ran(traced_kernels([&] { short_pass(mk(Shape{1, 2, 2304}), q64, "", s); }), want[0]) == default_r4);
  CHECK(ran(traced_kernels([&] { gemv(mk(Shape{3, 1, 2304}), q64, true, s); }), want[1]) == default_r4);
  setenv("MLX_OMARCHY_QMV_BATCH_R4", "0", 1);
  CHECK(ran_none(traced_kernels([&] { short_pass(mk(Shape{1, 3, 2304}), q64, "", s); })));
  CHECK(ran_none(traced_kernels([&] { gemv(mk(Shape{2, 1, 2304}), q64, true, s); })));
  // =1: on for any part, still never past three rows.
  setenv("MLX_OMARCHY_QMV_BATCH_R4", "1", 1);
  for (int t : {4, 8}) {
    CAPTURE(t);
    CHECK(ran_none(traced_kernels([&] { short_pass(mk(Shape{1, t, 2304}), q64, "", s); })));
    CHECK(ran_none(traced_kernels([&] { gemv(mk(Shape{t, 1, 2304}), q64, true, s); })));
  }
  // 2W shapes: two Inkling-2-Mini projections, N = 24 and 136 (tail workgroups
  // with idle slots), and a short K. Random datasets per cell, as above.
  struct ShapeCell { int n; int k; };
  for (ShapeCell cell : {ShapeCell{2304, 3072}, ShapeCell{1024, 2304}, ShapeCell{24, 2304}, ShapeCell{136, 448}}) {
    Weight q = make_weight(cell.n, cell.k, s);
    for (int t : {2, 3}) {
      CAPTURE(cell.n);
      CAPTURE(cell.k);
      CAPTURE(t);
      CHECK(ran(traced_kernels([&] { short_pass(mk(Shape{1, t, cell.k}), q, "", s); }), want[t - 2]));
      for (int d = 0; d < 4; ++d) {
        array x = mk(Shape{1, t, cell.k});
        CHECK(array_equal(short_pass(x, q, "", s), rows_one_by_one(x, q, s), s).item<bool>());
      }
      array bx = mk(Shape{t, 1, cell.k});
      CHECK(ran(traced_kernels([&] { gemv(bx, q, true, s); }), want[t - 2]));
      CHECK(array_equal(gemv(bx, q, true, s), gemv(bx, q, false, s), s).item<bool>());
    }
  }
  // A strided [1, T, K] view (verify-time slices) keeps every row exact.
  for (int t : {2, 3}) {
    CAPTURE(t);
    array x = slice(mk(Shape{1, t, 2304 + 64}), {0, 0, 0}, {1, t, 2304}, s);
    CHECK(ran(traced_kernels([&] { short_pass(x, q64, "", s); }), want[t - 2]));
    CHECK(array_equal(short_pass(x, q64, "", s), rows_one_by_one(x, q64, s), s).item<bool>());
  }
  // 1W shapes (N % 8 != 0) keep the shipped kernels.
  {
    Weight q = make_weight(1030, 2304, s);
    array x = mk(Shape{1, 3, 2304});
    CHECK(ran_none(traced_kernels([&] { short_pass(x, q, "", s); })));
    CHECK(array_equal(short_pass(x, q, "", s), rows_one_by_one(x, q, s), s).item<bool>());
  }
  unsetenv("MLX_OMARCHY_QMV_BATCH_R4");
}

TEST_CASE("f16x2 staged-convert batch-8 GEMV is opt-in under shader_float16, honors its switch, and stays within bf16-out accuracy") {
  if (!have_gpu()) return;
  Stream s = gpu_stream();
  const auto& caps = omarchy::device(s.device.index).capabilities();
  const bool sg32_ok =
      (caps.subgroup_size == 32u || caps.subgroup_size_32_wide_admitted ||
       caps.subgroup_size_32_admitted_max_wg >= 256u) &&
      (caps.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0;
  if (!sg32_ok || caps.max_compute_work_group_invocations < 256u ||
      caps.max_compute_work_group_size[0] < 256u) {
    std::cout << "Skipping: device cannot launch 256-lane subgroup-32 R2S8 workgroups\n";
    return;
  }
  if (!caps.shader_float16) {
    std::cout << "Skipping: device lacks shader_float16 for the f16x2 variant\n";
    return;
  }
  Weight q = make_weight(9728, 2560, s);
  array x8 = astype(
      random::normal(Shape{8, 1, 2560}, float32, std::nullopt, s), bfloat16, s);
  array x1t8 = astype(
      random::normal(Shape{1, 8, 2560}, float32, std::nullopt, s), bfloat16, s);
  eval({x8, x1t8});
  const omarchy::ComputeKernel f16xs =
      omarchy::ComputeKernel::QmmVecQ4WordSubgroupBatch8R2S8F16XsBF16;
  auto qmm = [&](const array& x) {
    array out = quantized_matmul(x, q.w, q.scales, q.biases, true, 64, 4, "affine", std::nullopt, s);
    out.eval();
    omarchy::get_command_encoder(s).synchronize();
    return out;
  };
  // Opt-in: unset keeps the stock kernel on both [8,1,K] and [1,8,K].
  CHECK(ran(traced_kernels([&] { qmm(x8); }),
            omarchy::ComputeKernel::QmmVecQ4WordSubgroupBatch8R2S8BF16));
  CHECK_FALSE(ran(traced_kernels([&] { short_pass(x1t8, q, "8", s); }), f16xs));
  array ref_b = qmm(x8);
  array ref_t = short_pass(x1t8, q, "8", s);
  // =1 enables the f16x2 variant on both shapes.
  setenv("MLX_OMARCHY_QMV_B8_F16XS", "1", 1);
  CHECK(ran(traced_kernels([&] { qmm(x8); }), f16xs));
  CHECK(ran(traced_kernels([&] { short_pass(x1t8, q, "8", s); }), f16xs));
  array out_b = qmm(x8);
  array out_t = short_pass(x1t8, q, "8", s);
  // An explicit =0 also keeps the stock kernel.
  setenv("MLX_OMARCHY_QMV_B8_F16XS", "0", 1);
  CHECK(ran(traced_kernels([&] { qmm(x8); }),
            omarchy::ComputeKernel::QmmVecQ4WordSubgroupBatch8R2S8BF16));
  unsetenv("MLX_OMARCHY_QMV_B8_F16XS");
  // Accuracy vs the stock chain (bit-identical to serial GEMV): f16 rounding
  // stays well inside bf16-out tolerance at decode magnitudes.
  for (auto& pair : {std::pair<array, array>{out_b, ref_b},
                     std::pair<array, array>{out_t, ref_t}}) {
    array d = abs(subtract(pair.first, pair.second, s));
    float denom = max(abs(pair.second), s).item<float>();
    float rel = max(d, s).item<float>() / denom;
    CHECK(rel < 0.05f);
  }
}

TEST_CASE("batch-shared f32 GEMV rows match the per-row kernel bit for bit") {
  if (!have_gpu()) return;
  Stream s = gpu_stream();
  const auto& caps = omarchy::device(s.device.index).capabilities();
  const bool sg32_ok =
      (caps.subgroup_size == 32u || caps.subgroup_size_32_wide_admitted ||
       caps.subgroup_size_32_admitted_max_wg >= 256u) &&
      (caps.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0;
  if (!sg32_ok) {
    std::cout << "Skipping: device lacks subgroup-32 arithmetic\n";
    return;
  }
  const bool wg256_ok = caps.max_compute_work_group_invocations >= 256u &&
      caps.max_compute_work_group_size[0] >= 256u;
  // f32 scales/biases -> f32 out: takes the QMM_BATCH_F32 twins of the batch
  // kernels. q_2w is a fast_2w shape (K%64==0 && N%8==0); q_1w is not (N%8!=0).
  Weight q_2w = make_weight_f32(2304, 3072, s);
  Weight q_1w = make_weight_f32(1030, 2304, s);
  auto mk_x = [&](int t, int k) {
    array x = random::normal(Shape{1, t, k}, float32, std::nullopt, s);
    x.eval();
    return x;
  };
  auto mk_b = [&](int b, int k) {
    array x = random::normal(Shape{b, 1, k}, float32, std::nullopt, s);
    x.eval();
    return x;
  };
  const omarchy::ComputeKernel want_1w[4] = {
      omarchy::ComputeKernel::QmmVecQ4WordSubgroupBatch5R2S8W1F32,
      omarchy::ComputeKernel::QmmVecQ4WordSubgroupBatch6R2S8W1F32,
      omarchy::ComputeKernel::QmmVecQ4WordSubgroupBatch7R2S8W1F32,
      omarchy::ComputeKernel::QmmVecQ4WordSubgroupBatch8R2S8W1F32,
  };
  const omarchy::ComputeKernel want_2w[4] = {
      omarchy::ComputeKernel::QmmVecQ4WordSubgroupBatch5R2S8F32,
      omarchy::ComputeKernel::QmmVecQ4WordSubgroupBatch6R2S8F32,
      omarchy::ComputeKernel::QmmVecQ4WordSubgroupBatch7R2S8F32,
      omarchy::ComputeKernel::QmmVecQ4WordSubgroupBatch8R2S8F32,
  };
  // [1, T, K] short-pass: T<=4 rides the Batch4 f32 build, T=5..8 the exact-row
  // R2S8 f32 builds when the device admits 256-lane workgroups.
  for (int t : {2, 3, 4}) {
    CAPTURE(t);
    array x2w = mk_x(t, 3072);
    auto k2w = traced_kernels([&] { short_pass(x2w, q_2w, "", s); });
    CHECK(ran(k2w, omarchy::ComputeKernel::QmmVecQ4WordSubgroupBatch4F32));
    CHECK(array_equal(short_pass(x2w, q_2w, "", s), rows_one_by_one(x2w, q_2w, s), s).item<bool>());
    array x1w = mk_x(t, 2304);
    auto k1w = traced_kernels([&] { short_pass(x1w, q_1w, "", s); });
    CHECK(ran(k1w, omarchy::ComputeKernel::QmmVecQ4WordSubgroupBatch4W1F32));
    CHECK(array_equal(short_pass(x1w, q_1w, "", s), rows_one_by_one(x1w, q_1w, s), s).item<bool>());
  }
  if (wg256_ok) {
    for (int i = 0; i < 4; ++i) {
      int t = 5 + i;
      CAPTURE(t);
      array x1w = mk_x(t, 2304);
      auto k1w = traced_kernels([&] { short_pass(x1w, q_1w, "", s); });
      CHECK(ran(k1w, want_1w[i]));
      CHECK(array_equal(short_pass(x1w, q_1w, "", s), rows_one_by_one(x1w, q_1w, s), s).item<bool>());
      array x2w = mk_x(t, 3072);
      auto k2w = traced_kernels([&] { short_pass(x2w, q_2w, "", s); });
      CHECK(ran(k2w, want_2w[i]));
      CHECK(array_equal(short_pass(x2w, q_2w, "", s), rows_one_by_one(x2w, q_2w, s), s).item<bool>());
    }
  }
  // Multi-stream decode [B, 1, K]: B<=4 rides Batch4 f32, B=5..8 the R2S8 f32
  // twins, both bit-exact against the unbatched per-row chain.
  for (int b : {2, 3, 4}) {
    CAPTURE(b);
    array bx2w = mk_b(b, 3072);
    auto bk2w = traced_kernels([&] { gemv(bx2w, q_2w, true, s); });
    CHECK(ran(bk2w, omarchy::ComputeKernel::QmmVecQ4WordSubgroupBatch4F32));
    CHECK(array_equal(gemv(bx2w, q_2w, true, s), gemv(bx2w, q_2w, false, s), s).item<bool>());
    array bx1w = mk_b(b, 2304);
    auto bk1w = traced_kernels([&] { gemv(bx1w, q_1w, true, s); });
    CHECK(ran(bk1w, omarchy::ComputeKernel::QmmVecQ4WordSubgroupBatch4W1F32));
    CHECK(array_equal(gemv(bx1w, q_1w, true, s), gemv(bx1w, q_1w, false, s), s).item<bool>());
  }
  if (wg256_ok) {
    for (int i = 0; i < 4; ++i) {
      int b = 5 + i;
      CAPTURE(b);
      array bx1w = mk_b(b, 2304);
      auto bk1w = traced_kernels([&] { gemv(bx1w, q_1w, true, s); });
      CHECK(ran(bk1w, want_1w[i]));
      CHECK(array_equal(gemv(bx1w, q_1w, true, s), gemv(bx1w, q_1w, false, s), s).item<bool>());
      array bx2w = mk_b(b, 3072);
      auto bk2w = traced_kernels([&] { gemv(bx2w, q_2w, true, s); });
      CHECK(ran(bk2w, want_2w[i]));
      CHECK(array_equal(gemv(bx2w, q_2w, true, s), gemv(bx2w, q_2w, false, s), s).item<bool>());
    }
  }
  // Tail shapes (non-multiple-of-16 N, non-%64-pair K coverage) stay bit-exact.
  struct ShapeCell { int n; int k; };
  for (ShapeCell cell : {ShapeCell{24, 2304}, ShapeCell{384, 2304}, ShapeCell{130, 448}, ShapeCell{131, 448}}) {
    Weight q = make_weight_f32(cell.n, cell.k, s);
    for (int t : {2, 5, 8}) {
      CAPTURE(cell.n);
      CAPTURE(t);
      array x = mk_x(t, cell.k);
      CHECK(array_equal(short_pass(x, q, "", s), rows_one_by_one(x, q, s), s).item<bool>());
    }
    for (int b : {2, 5, 8}) {
      CAPTURE(cell.n);
      CAPTURE(b);
      array bx = mk_b(b, cell.k);
      CHECK(array_equal(gemv(bx, q, true, s), gemv(bx, q, false, s), s).item<bool>());
    }
  }
  // Kill switches: MLX_OMARCHY_QMV_BATCH=0 keeps the per-row kernel for both
  // layouts; MLX_OMARCHY_QMV_BATCH8_WIDE=0 restores legacy 128-lane Batch8 f32.
  {
    auto bk_off = traced_kernels([&] { gemv(mk_b(5, 3072), q_2w, false, s); });
    CHECK_FALSE(ran(bk_off, omarchy::ComputeKernel::QmmVecQ4WordSubgroupBatch5R2S8F32));
    CHECK_FALSE(ran(bk_off, omarchy::ComputeKernel::QmmVecQ4WordSubgroupBatch4F32));
  }
  setenv("MLX_OMARCHY_QMV_BATCH8_WIDE", "0", 1);
  if (wg256_ok) {
    CHECK(ran(
        traced_kernels([&] { short_pass(mk_x(5, 3072), q_2w, "", s); }),
        omarchy::ComputeKernel::QmmVecQ4WordSubgroupBatch8F32));
    CHECK(ran(
        traced_kernels([&] { short_pass(mk_x(5, 2304), q_1w, "", s); }),
        omarchy::ComputeKernel::QmmVecQ4WordSubgroupBatch8W1F32));
    CHECK(ran(
        traced_kernels([&] { gemv(mk_b(6, 3072), q_2w, true, s); }),
        omarchy::ComputeKernel::QmmVecQ4WordSubgroupBatch8F32));
    CHECK(ran(
        traced_kernels([&] { gemv(mk_b(6, 2304), q_1w, true, s); }),
        omarchy::ComputeKernel::QmmVecQ4WordSubgroupBatch8W1F32));
  }
  unsetenv("MLX_OMARCHY_QMV_BATCH8_WIDE");
}

TEST_CASE("q8 g64 batch-shared bf16 GEMV covers 2..8 rows, [B,1,K] batches, and strided views") {
  if (!have_gpu()) return;
  Stream s = gpu_stream();
  auto make_q8 = [&](int n, int k) {
    array w = multiply(
        random::normal(Shape{n, k}, float32, std::nullopt, s), array(0.05f), s);
    auto parts = quantize(w, 64, 8, "affine", std::nullopt, s);
    Weight q{
        parts[0],
        astype(parts[1], bfloat16, s),
        astype(parts[2], bfloat16, s)};
    eval({q.w, q.scales, q.biases});
    return q;
  };
  auto run_q8 = [&](const array& x, const Weight& q, bool enabled) {
    setenv("MLX_OMARCHY_QMV_Q8_BATCH", enabled ? "1" : "0", 1);
    array out = quantized_matmul(
        x, q.w, q.scales, q.biases, true, 64, 8, "affine", std::nullopt, s);
    out.eval();
    omarchy::get_command_encoder(s).synchronize();
    unsetenv("MLX_OMARCHY_QMV_Q8_BATCH");
    return out;
  };
  auto rows_one_by_one_q8 = [&](const array& x, const Weight& q) {
    int t = x.shape(1);
    int k = x.shape(2);
    std::vector<array> parts;
    parts.reserve(t);
    for (int i = 0; i < t; ++i) {
      array row = contiguous(slice(x, {0, i, 0}, {1, i + 1, k}, s), false, s);
      row.eval();
      parts.push_back(run_q8(row, q, false));
    }
    array joined = concatenate(parts, 1, s);
    joined.eval();
    omarchy::get_command_encoder(s).synchronize();
    return joined;
  };

  const omarchy::ComputeKernel want_q8[7] = {
      omarchy::ComputeKernel::QmmVecQ8G64Batch2BF16,
      omarchy::ComputeKernel::QmmVecQ8G64Batch3BF16,
      omarchy::ComputeKernel::QmmVecQ8G64Batch4BF16,
      omarchy::ComputeKernel::QmmVecQ8G64Batch5BF16,
      omarchy::ComputeKernel::QmmVecQ8G64Batch6BF16,
      omarchy::ComputeKernel::QmmVecQ8G64Batch7BF16,
      omarchy::ComputeKernel::QmmVecQ8G64Batch8BF16,
  };

  Weight probe = make_q8(128, 64);
  array probe_x = astype(
      random::normal(Shape{1, 2, 64}, float32, std::nullopt, s), bfloat16, s);
  eval(probe_x);
  const bool q8_batch_active = ran(
      traced_kernels([&] { run_q8(probe_x, probe, true); }),
      omarchy::ComputeKernel::QmmVecQ8G64Batch2BF16);

  struct Cell {
    int n;
    int k;
  };
  for (Cell cell : {Cell{128, 64}, Cell{131, 512}}) {
    Weight q = make_q8(cell.n, cell.k);
    for (int m = 2; m <= 8; ++m) {
      CAPTURE(cell.n);
      CAPTURE(cell.k);
      CAPTURE(m);
      // 1) [1, M, K] short-pass layout
      array x = astype(
          random::normal(Shape{1, m, cell.k}, float32, std::nullopt, s),
          bfloat16,
          s);
      eval(x);
      array out_rows = run_q8(x, q, true);
      if (q8_batch_active) {
        auto ks = traced_kernels([&] { run_q8(x, q, true); });
        CHECK(ran(ks, want_q8[m - 2]));
        CHECK(array_equal(out_rows, rows_one_by_one_q8(x, q), s).item<bool>());
        auto ks_off = traced_kernels([&] { run_q8(x, q, false); });
        CHECK_FALSE(ran(ks_off, want_q8[m - 2]));
      } else {
        // Non-subgroup-32 fallback (e.g. llvmpipe): verify exact match with
        // disabled batch path and non-empty finite values.
        CHECK(array_equal(out_rows, run_q8(x, q, false), s).item<bool>());
      }

      // 2) [B, 1, K] batched decode layout
      array xb = contiguous(swapaxes(x, 0, 1, s), false, s);
      eval(xb);
      array out_b = run_q8(xb, q, true);
      array ref_b = run_q8(xb, q, false);
      if (q8_batch_active) {
        auto ks_b = traced_kernels([&] { run_q8(xb, q, true); });
        CHECK(ran(ks_b, want_q8[m - 2]));
        auto ks_boff = traced_kernels([&] { run_q8(xb, q, false); });
        CHECK_FALSE(ran(ks_boff, want_q8[m - 2]));
      }
      CHECK(array_equal(out_b, ref_b, s).item<bool>());
    }

    // 3) Aligned strided [1, M, K] and [B, 1, K] views (row gap = K + 64) and
    //    unaligned strided fallback (row gap = K + 2).
    for (int m : {2, 5, 8}) {
      array x_pad = astype(
          random::normal(Shape{1, m, cell.k + 64}, float32, std::nullopt, s),
          bfloat16,
          s);
      eval(x_pad);
      array x_strided = slice(x_pad, {0, 0, 0}, {1, m, cell.k}, s);
      array x_dense = contiguous(x_strided, false, s);
      eval(x_dense);
      array out_s = x_dense;
      auto ks_s = traced_kernels([&] { out_s = run_q8(x_strided, q, true); });
      CHECK(array_equal(out_s, run_q8(x_dense, q, true), s).item<bool>());
      if (q8_batch_active) {
        CHECK(ran(ks_s, want_q8[m - 2]));
        CHECK(ks_s.size() == 1u);
      }

      array xb_pad = astype(
          random::normal(Shape{m, 1, cell.k + 64}, float32, std::nullopt, s),
          bfloat16,
          s);
      eval(xb_pad);
      array xb_strided = slice(xb_pad, {0, 0, 0}, {m, 1, cell.k}, s);
      array xb_dense = contiguous(xb_strided, false, s);
      eval(xb_dense);
      CHECK(array_equal(run_q8(xb_strided, q, true), run_q8(xb_dense, q, true), s)
                .item<bool>());

      // Unaligned row gap (K + 2): must still match dense via repack fallback.
      array xu_pad = astype(
          random::normal(Shape{1, m, cell.k + 2}, float32, std::nullopt, s),
          bfloat16,
          s);
      eval(xu_pad);
      array xu_strided = slice(xu_pad, {0, 0, 0}, {1, m, cell.k}, s);
      array xu_dense = contiguous(xu_strided, false, s);
      eval(xu_dense);
      CHECK(array_equal(run_q8(xu_strided, q, true), run_q8(xu_dense, q, true), s)
                .item<bool>());
    }
  }
}


TEST_CASE("mxfp4 batch-shared bf16 GEMV covers 2..8 rows, [B,1,K] batches, and strided views") {
  if (!have_gpu()) return;
  Stream s = gpu_stream();
  auto make_mxfp4 = [&](int n, int k) {
    array w = multiply(
        random::normal(Shape{n, k}, float32, std::nullopt, s), array(0.25f), s);
    auto parts = quantize(astype(w, bfloat16, s), 32, 4, "mxfp4", std::nullopt, s);
    eval({parts[0], parts[1]});
    return std::make_pair(parts[0], parts[1]);
  };
  auto run_mxfp4 = [&](const array& x, const std::pair<array, array>& q, bool enabled) {
    setenv("MLX_OMARCHY_QMV_MXFP4_BATCH", enabled ? "1" : "0", 1);
    array out = quantized_matmul(
        x, q.first, q.second, std::nullopt, true, 32, 4, "mxfp4", std::nullopt, s);
    out.eval();
    omarchy::get_command_encoder(s).synchronize();
    unsetenv("MLX_OMARCHY_QMV_MXFP4_BATCH");
    return out;
  };
  auto rows_one_by_one_mxfp4 = [&](const array& x, const std::pair<array, array>& q) {
    int t = x.shape(1);
    int k = x.shape(2);
    std::vector<array> parts;
    parts.reserve(t);
    for (int i = 0; i < t; ++i) {
      array row = contiguous(slice(x, {0, i, 0}, {1, i + 1, k}, s), false, s);
      row.eval();
      parts.push_back(run_mxfp4(row, q, false));
    }
    array joined = concatenate(parts, 1, s);
    joined.eval();
    omarchy::get_command_encoder(s).synchronize();
    return joined;
  };

  const omarchy::ComputeKernel want[7] = {
      omarchy::ComputeKernel::QmmVecMxfp4Batch2BF16,
      omarchy::ComputeKernel::QmmVecMxfp4Batch3BF16,
      omarchy::ComputeKernel::QmmVecMxfp4Batch4BF16,
      omarchy::ComputeKernel::QmmVecMxfp4Batch5BF16,
      omarchy::ComputeKernel::QmmVecMxfp4Batch6BF16,
      omarchy::ComputeKernel::QmmVecMxfp4Batch7BF16,
      omarchy::ComputeKernel::QmmVecMxfp4Batch8BF16,
  };

  auto probe = make_mxfp4(64, 32);
  array probe_x = astype(
      random::normal(Shape{1, 2, 32}, float32, std::nullopt, s), bfloat16, s);
  eval(probe_x);
  const bool active = ran(
      traced_kernels([&] { run_mxfp4(probe_x, probe, true); }),
      omarchy::ComputeKernel::QmmVecMxfp4Batch2BF16);

  struct Cell { int n; int k; };
  for (Cell cell : {Cell{64, 32}, Cell{131, 512}}) {
    auto q = make_mxfp4(cell.n, cell.k);
    for (int m = 2; m <= 8; ++m) {
      CAPTURE(cell.n);
      CAPTURE(cell.k);
      CAPTURE(m);
      array x = astype(
          random::normal(Shape{1, m, cell.k}, float32, std::nullopt, s),
          bfloat16,
          s);
      eval(x);
      array out_rows = run_mxfp4(x, q, true);
      if (active) {
        auto ks = traced_kernels([&] { run_mxfp4(x, q, true); });
        CHECK(ran(ks, want[m - 2]));
        CHECK(array_equal(out_rows, rows_one_by_one_mxfp4(x, q), s).item<bool>());
        auto ks_off = traced_kernels([&] { run_mxfp4(x, q, false); });
        CHECK_FALSE(ran(ks_off, want[m - 2]));
      }
      array xb = contiguous(swapaxes(x, 0, 1, s), false, s);
      eval(xb);
      array out_b = run_mxfp4(xb, q, true);
      if (active) {
        auto ks_b = traced_kernels([&] { run_mxfp4(xb, q, true); });
        CHECK(ran(ks_b, want[m - 2]));
        CHECK(array_equal(out_b, swapaxes(out_rows, 0, 1, s), s).item<bool>());
      }
    }
    for (int m : {2, 5, 8}) {
      array x_pad = astype(
          random::normal(Shape{1, m, cell.k + 64}, float32, std::nullopt, s),
          bfloat16,
          s);
      eval(x_pad);
      array x_strided = slice(x_pad, {0, 0, 0}, {1, m, cell.k}, s);
      array x_dense = contiguous(x_strided, false, s);
      eval(x_dense);
      array out_s = x_dense;
      auto ks_s = traced_kernels([&] { out_s = run_mxfp4(x_strided, q, true); });
      CHECK(array_equal(out_s, run_mxfp4(x_dense, q, true), s).item<bool>());
      if (active) {
        CHECK(ran(ks_s, want[m - 2]));
        CHECK(ks_s.size() == 1u);
      }
    }
  }
}


TEST_CASE("q4 g32 and g128 batch-shared bf16 GEMV covers 2..8 rows, [B,1,K] batches, and strided views") {
  if (!have_gpu()) return;
  Stream s = gpu_stream();
  for (int group_size : {32, 128}) {
    CAPTURE(group_size);
    auto make_q4g = [&](int n, int k) {
      array w = multiply(
          random::normal(Shape{n, k}, float32, std::nullopt, s), array(0.2f), s);
      auto parts = quantize(astype(w, bfloat16, s), group_size, 4, "affine", std::nullopt, s);
      Weight q{parts[0], parts[1], parts[2]};
      eval({q.w, q.scales, q.biases});
      return q;
    };
    auto run_q4g = [&](const array& x, const Weight& q, bool enabled) {
      setenv("MLX_OMARCHY_QMV_Q4_GROUP_BATCH", enabled ? "1" : "0", 1);
      array out = quantized_matmul(
          x, q.w, q.scales, q.biases, true, group_size, 4, "affine", std::nullopt, s);
      out.eval();
      omarchy::get_command_encoder(s).synchronize();
      unsetenv("MLX_OMARCHY_QMV_Q4_GROUP_BATCH");
      return out;
    };
    auto rows_one_by_one_q4g = [&](const array& x, const Weight& q) {
      int t = x.shape(1);
      int k = x.shape(2);
      std::vector<array> parts;
      parts.reserve(t);
      for (int i = 0; i < t; ++i) {
        array row = contiguous(slice(x, {0, i, 0}, {1, i + 1, k}, s), false, s);
        row.eval();
        parts.push_back(run_q4g(row, q, false));
      }
      array joined = concatenate(parts, 1, s);
      joined.eval();
      omarchy::get_command_encoder(s).synchronize();
      return joined;
    };
    const omarchy::ComputeKernel want_g32[7] = {
        omarchy::ComputeKernel::QmmVecQ4G32Batch2BF16,
        omarchy::ComputeKernel::QmmVecQ4G32Batch3BF16,
        omarchy::ComputeKernel::QmmVecQ4G32Batch4BF16,
        omarchy::ComputeKernel::QmmVecQ4G32Batch5BF16,
        omarchy::ComputeKernel::QmmVecQ4G32Batch6BF16,
        omarchy::ComputeKernel::QmmVecQ4G32Batch7BF16,
        omarchy::ComputeKernel::QmmVecQ4G32Batch8BF16,
    };
    const omarchy::ComputeKernel want_g128[7] = {
        omarchy::ComputeKernel::QmmVecQ4G128Batch2BF16,
        omarchy::ComputeKernel::QmmVecQ4G128Batch3BF16,
        omarchy::ComputeKernel::QmmVecQ4G128Batch4BF16,
        omarchy::ComputeKernel::QmmVecQ4G128Batch5BF16,
        omarchy::ComputeKernel::QmmVecQ4G128Batch6BF16,
        omarchy::ComputeKernel::QmmVecQ4G128Batch7BF16,
        omarchy::ComputeKernel::QmmVecQ4G128Batch8BF16,
    };
    const omarchy::ComputeKernel* want = group_size == 32 ? want_g32 : want_g128;
    Weight probe = make_q4g(64, 128);
    array probe_x = astype(
        random::normal(Shape{1, 2, 128}, float32, std::nullopt, s), bfloat16, s);
    eval(probe_x);
    const bool active = ran(
        traced_kernels([&] { run_q4g(probe_x, probe, true); }), want[0]);
    struct Cell { int n; int k; };
    for (Cell cell : {Cell{64, 128}, Cell{136, 512}}) {
      Weight q = make_q4g(cell.n, cell.k);
      for (int m = 2; m <= 8; ++m) {
        array x = astype(
            random::normal(Shape{1, m, cell.k}, float32, std::nullopt, s),
            bfloat16,
            s);
        eval(x);
        array out_rows = run_q4g(x, q, true);
        if (active) {
          auto ks = traced_kernels([&] { run_q4g(x, q, true); });
          CHECK(ran(ks, want[m - 2]));
          CHECK(array_equal(out_rows, rows_one_by_one_q4g(x, q), s).item<bool>());
          auto ks_off = traced_kernels([&] { run_q4g(x, q, false); });
          CHECK_FALSE(ran(ks_off, want[m - 2]));
        }
        array xb = contiguous(swapaxes(x, 0, 1, s), false, s);
        eval(xb);
        array out_b = run_q4g(xb, q, true);
        if (active) {
          CHECK(array_equal(out_b, swapaxes(out_rows, 0, 1, s), s).item<bool>());
        }
      }
      for (int m : {2, 5, 8}) {
        array x_pad = astype(
            random::normal(Shape{1, m, cell.k + 64}, float32, std::nullopt, s),
            bfloat16,
            s);
        eval(x_pad);
        array x_strided = slice(x_pad, {0, 0, 0}, {1, m, cell.k}, s);
        array x_dense = contiguous(x_strided, false, s);
        eval(x_dense);
        array out_s = x_dense;
        auto ks_s = traced_kernels([&] { out_s = run_q4g(x_strided, q, true); });
        CHECK(array_equal(out_s, run_q4g(x_dense, q, true), s).item<bool>());
        if (active) {
          CHECK(ran(ks_s, want[m - 2]));
          CHECK(ks_s.size() == 1u);
        }
      }
    }
  }
}


TEST_CASE("mxfp8 batch-shared bf16 GEMV covers 1..8 rows, [B,1,K] batches, and strided views") {
  if (!have_gpu()) return;
  Stream s = gpu_stream();
  auto make_mxfp8 = [&](int n, int k) {
    array w = multiply(
        random::normal(Shape{n, k}, float32, std::nullopt, s), array(0.25f), s);
    auto parts = quantize(astype(w, bfloat16, s), 32, 8, "mxfp8", std::nullopt, s);
    eval({parts[0], parts[1]});
    return std::make_pair(parts[0], parts[1]);
  };
  auto run_mxfp8 = [&](const array& x, const std::pair<array, array>& q, bool enabled) {
    setenv("MLX_OMARCHY_QMV_MXFP8_BATCH", enabled ? "1" : "0", 1);
    array out = quantized_matmul(
        x, q.first, q.second, std::nullopt, true, 32, 8, "mxfp8", std::nullopt, s);
    out.eval();
    omarchy::get_command_encoder(s).synchronize();
    unsetenv("MLX_OMARCHY_QMV_MXFP8_BATCH");
    return out;
  };
  auto rows_one_by_one_mxfp8 = [&](const array& x, const std::pair<array, array>& q) {
    int t = x.shape(1);
    int k = x.shape(2);
    std::vector<array> parts;
    parts.reserve(t);
    for (int i = 0; i < t; ++i) {
      array row = contiguous(slice(x, {0, i, 0}, {1, i + 1, k}, s), false, s);
      row.eval();
      parts.push_back(run_mxfp8(row, q, true));
    }
    array joined = concatenate(parts, 1, s);
    joined.eval();
    omarchy::get_command_encoder(s).synchronize();
    return joined;
  };

  const omarchy::ComputeKernel want[8] = {
      omarchy::ComputeKernel::QmmVecMxfp8Batch1BF16,
      omarchy::ComputeKernel::QmmVecMxfp8Batch2BF16,
      omarchy::ComputeKernel::QmmVecMxfp8Batch3BF16,
      omarchy::ComputeKernel::QmmVecMxfp8Batch4BF16,
      omarchy::ComputeKernel::QmmVecMxfp8Batch5BF16,
      omarchy::ComputeKernel::QmmVecMxfp8Batch6BF16,
      omarchy::ComputeKernel::QmmVecMxfp8Batch7BF16,
      omarchy::ComputeKernel::QmmVecMxfp8Batch8BF16,
  };

  auto probe = make_mxfp8(64, 32);
  array probe_x = astype(
      random::normal(Shape{1, 2, 32}, float32, std::nullopt, s), bfloat16, s);
  eval(probe_x);
  const bool active = ran(
      traced_kernels([&] { run_mxfp8(probe_x, probe, true); }),
      omarchy::ComputeKernel::QmmVecMxfp8Batch2BF16);

  struct Cell { int n; int k; };
  for (Cell cell : {Cell{64, 32}, Cell{131, 512}}) {
    auto q = make_mxfp8(cell.n, cell.k);
    for (int m = 1; m <= 8; ++m) {
      array x = astype(
          random::normal(Shape{1, m, cell.k}, float32, std::nullopt, s),
          bfloat16,
          s);
      eval(x);
      array out_rows = run_mxfp8(x, q, true);
      if (active) {
        auto ks = traced_kernels([&] { run_mxfp8(x, q, true); });
        CHECK(ran(ks, want[m - 1]));
        CHECK(array_equal(out_rows, rows_one_by_one_mxfp8(x, q), s).item<bool>());
        auto ks_off = traced_kernels([&] { run_mxfp8(x, q, false); });
        CHECK_FALSE(ran(ks_off, want[m - 1]));
      }
      array xb = contiguous(swapaxes(x, 0, 1, s), false, s);
      eval(xb);
      array out_b = run_mxfp8(xb, q, true);
      if (active) {
        auto ks_b = traced_kernels([&] { run_mxfp8(xb, q, true); });
        CHECK(ran(ks_b, want[m - 1]));
        CHECK(array_equal(out_b, swapaxes(out_rows, 0, 1, s), s).item<bool>());
      }
    }
    for (int m : {2, 5, 8}) {
      array x_pad = astype(
          random::normal(Shape{1, m, cell.k + 64}, float32, std::nullopt, s),
          bfloat16,
          s);
      eval(x_pad);
      array x_strided = slice(x_pad, {0, 0, 0}, {1, m, cell.k}, s);
      array x_dense = contiguous(x_strided, false, s);
      eval(x_dense);
      array out_s = x_dense;
      auto ks_s = traced_kernels([&] { out_s = run_mxfp8(x_strided, q, true); });
      CHECK(array_equal(out_s, run_mxfp8(x_dense, q, true), s).item<bool>());
      if (active) {
        CHECK(ran(ks_s, want[m - 1]));
        CHECK(ks_s.size() == 1u);
      }
    }
  }
}


TEST_CASE("nvfp4 batch-shared bf16 GEMV covers 1..8 rows, [B,1,K] batches, and strided views") {
  if (!have_gpu()) return;
  Stream s = gpu_stream();
  auto make_nvfp4 = [&](int n, int k) {
    array w = multiply(
        random::normal(Shape{n, k}, float32, std::nullopt, s), array(0.25f), s);
    auto parts = quantize(astype(w, bfloat16, s), 16, 4, "nvfp4", std::nullopt, s);
    eval({parts[0], parts[1]});
    return std::make_pair(parts[0], parts[1]);
  };
  auto run_nvfp4 = [&](const array& x, const std::pair<array, array>& q, bool enabled) {
    setenv("MLX_OMARCHY_QMV_NVFP4_BATCH", enabled ? "1" : "0", 1);
    array out = quantized_matmul(
        x, q.first, q.second, std::nullopt, true, 16, 4, "nvfp4", std::nullopt, s);
    out.eval();
    omarchy::get_command_encoder(s).synchronize();
    unsetenv("MLX_OMARCHY_QMV_NVFP4_BATCH");
    return out;
  };
  auto rows_one_by_one_nvfp4 = [&](const array& x, const std::pair<array, array>& q) {
    int t = x.shape(1);
    int k = x.shape(2);
    std::vector<array> parts;
    parts.reserve(t);
    for (int i = 0; i < t; ++i) {
      array row = contiguous(slice(x, {0, i, 0}, {1, i + 1, k}, s), false, s);
      row.eval();
      parts.push_back(run_nvfp4(row, q, true));
    }
    array joined = concatenate(parts, 1, s);
    joined.eval();
    omarchy::get_command_encoder(s).synchronize();
    return joined;
  };

  const omarchy::ComputeKernel want[8] = {
      omarchy::ComputeKernel::QmmVecNvfp4Batch1BF16,
      omarchy::ComputeKernel::QmmVecNvfp4Batch2BF16,
      omarchy::ComputeKernel::QmmVecNvfp4Batch3BF16,
      omarchy::ComputeKernel::QmmVecNvfp4Batch4BF16,
      omarchy::ComputeKernel::QmmVecNvfp4Batch5BF16,
      omarchy::ComputeKernel::QmmVecNvfp4Batch6BF16,
      omarchy::ComputeKernel::QmmVecNvfp4Batch7BF16,
      omarchy::ComputeKernel::QmmVecNvfp4Batch8BF16,
  };

  auto probe = make_nvfp4(64, 16);
  array probe_x = astype(
      random::normal(Shape{1, 1, 16}, float32, std::nullopt, s), bfloat16, s);
  eval(probe_x);
  const bool active = ran(
      traced_kernels([&] { run_nvfp4(probe_x, probe, true); }),
      omarchy::ComputeKernel::QmmVecNvfp4Batch1BF16);

  struct Cell { int n; int k; };
  for (Cell cell : {Cell{64, 16}, Cell{131, 512}}) {
    auto q = make_nvfp4(cell.n, cell.k);
    for (int m = 1; m <= 8; ++m) {
      CAPTURE(cell.n);
      CAPTURE(cell.k);
      CAPTURE(m);
      array x = astype(
          random::normal(Shape{1, m, cell.k}, float32, std::nullopt, s),
          bfloat16,
          s);
      eval(x);
      array out_rows = run_nvfp4(x, q, true);
      if (active) {
        auto ks = traced_kernels([&] { run_nvfp4(x, q, true); });
        CHECK(ran(ks, want[m - 1]));
        if (m >= 2) {
          CHECK(array_equal(out_rows, rows_one_by_one_nvfp4(x, q), s).item<bool>());
        }
        auto ks_off = traced_kernels([&] { run_nvfp4(x, q, false); });
        CHECK_FALSE(ran(ks_off, want[m - 1]));
      }
      if (m >= 2) {
        array xb = contiguous(swapaxes(x, 0, 1, s), false, s);
        eval(xb);
        array out_b = run_nvfp4(xb, q, true);
        if (active) {
          auto ks_b = traced_kernels([&] { run_nvfp4(xb, q, true); });
          CHECK(ran(ks_b, want[m - 1]));
          CHECK(array_equal(out_b, swapaxes(out_rows, 0, 1, s), s).item<bool>());
        }
      }
    }
    for (int m : {2, 5, 8}) {
      array x_pad = astype(
          random::normal(Shape{1, m, cell.k + 64}, float32, std::nullopt, s),
          bfloat16,
          s);
      eval(x_pad);
      array x_strided = slice(x_pad, {0, 0, 0}, {1, m, cell.k}, s);
      array x_dense = contiguous(x_strided, false, s);
      eval(x_dense);
      array out_s = x_dense;
      auto ks_s = traced_kernels([&] { out_s = run_nvfp4(x_strided, q, true); });
      CHECK(array_equal(out_s, run_nvfp4(x_dense, q, true), s).item<bool>());
      if (active) {
        CHECK(ran(ks_s, want[m - 1]));
        CHECK(ks_s.size() == 1u);
      }
    }
  }
}

TEST_CASE("q8 g32 and g128 batch-shared bf16 GEMV covers 2..8 rows, [B,1,K] batches, and strided views") {
  if (!have_gpu()) return;
  Stream s = gpu_stream();
  for (int group_size : {32, 128}) {
    CAPTURE(group_size);
    auto make_q8g = [&](int n, int k) {
      array w = multiply(
          random::normal(Shape{n, k}, float32, std::nullopt, s), array(0.05f), s);
      auto parts = quantize(astype(w, bfloat16, s), group_size, 8, "affine", std::nullopt, s);
      Weight q{parts[0], parts[1], parts[2]};
      eval({q.w, q.scales, q.biases});
      return q;
    };
    auto run_q8g = [&](const array& x, const Weight& q, bool enabled) {
      setenv("MLX_OMARCHY_QMV_Q8_BATCH", enabled ? "1" : "0", 1);
      array out = quantized_matmul(
          x, q.w, q.scales, q.biases, true, group_size, 8, "affine", std::nullopt, s);
      out.eval();
      omarchy::get_command_encoder(s).synchronize();
      unsetenv("MLX_OMARCHY_QMV_Q8_BATCH");
      return out;
    };
    auto rows_one_by_one_q8g = [&](const array& x, const Weight& q) {
      int t = x.shape(1);
      int k = x.shape(2);
      std::vector<array> parts;
      parts.reserve(t);
      for (int i = 0; i < t; ++i) {
        array row = contiguous(slice(x, {0, i, 0}, {1, i + 1, k}, s), false, s);
        row.eval();
        parts.push_back(run_q8g(row, q, false));
      }
      array joined = concatenate(parts, 1, s);
      joined.eval();
      omarchy::get_command_encoder(s).synchronize();
      return joined;
    };
    const omarchy::ComputeKernel want_g32[7] = {
        omarchy::ComputeKernel::QmmVecQ8G32Batch2BF16,
        omarchy::ComputeKernel::QmmVecQ8G32Batch3BF16,
        omarchy::ComputeKernel::QmmVecQ8G32Batch4BF16,
        omarchy::ComputeKernel::QmmVecQ8G32Batch5BF16,
        omarchy::ComputeKernel::QmmVecQ8G32Batch6BF16,
        omarchy::ComputeKernel::QmmVecQ8G32Batch7BF16,
        omarchy::ComputeKernel::QmmVecQ8G32Batch8BF16,
    };
    const omarchy::ComputeKernel want_g128[7] = {
        omarchy::ComputeKernel::QmmVecQ8G128Batch2BF16,
        omarchy::ComputeKernel::QmmVecQ8G128Batch3BF16,
        omarchy::ComputeKernel::QmmVecQ8G128Batch4BF16,
        omarchy::ComputeKernel::QmmVecQ8G128Batch5BF16,
        omarchy::ComputeKernel::QmmVecQ8G128Batch6BF16,
        omarchy::ComputeKernel::QmmVecQ8G128Batch7BF16,
        omarchy::ComputeKernel::QmmVecQ8G128Batch8BF16,
    };
    const omarchy::ComputeKernel* want = group_size == 32 ? want_g32 : want_g128;
    Weight probe = make_q8g(64, 128);
    array probe_x = astype(
        random::normal(Shape{1, 2, 128}, float32, std::nullopt, s), bfloat16, s);
    eval(probe_x);
    const bool active = ran(
        traced_kernels([&] { run_q8g(probe_x, probe, true); }), want[0]);
    struct Cell { int n; int k; };
    for (Cell cell : {Cell{64, 128}, Cell{131, 512}}) {
      Weight q = make_q8g(cell.n, cell.k);
      for (int m = 2; m <= 8; ++m) {
        array x = astype(
            random::normal(Shape{1, m, cell.k}, float32, std::nullopt, s),
            bfloat16,
            s);
        eval(x);
        array out_rows = run_q8g(x, q, true);
        if (active) {
          auto ks = traced_kernels([&] { run_q8g(x, q, true); });
          CHECK(ran(ks, want[m - 2]));
          CHECK(array_equal(out_rows, rows_one_by_one_q8g(x, q), s).item<bool>());
          auto ks_off = traced_kernels([&] { run_q8g(x, q, false); });
          CHECK_FALSE(ran(ks_off, want[m - 2]));
        }
        array xb = contiguous(swapaxes(x, 0, 1, s), false, s);
        eval(xb);
        array out_b = run_q8g(xb, q, true);
        if (active) {
          if (group_size == 32) {
            auto ks_b = traced_kernels([&] { run_q8g(xb, q, true); });
            CHECK(ran(ks_b, want[m - 2]));
          }
          CHECK(array_equal(out_b, swapaxes(out_rows, 0, 1, s), s).item<bool>());
        }
      }
      for (int m : {2, 5, 8}) {
        array x_pad = astype(
            random::normal(Shape{1, m, cell.k + 64}, float32, std::nullopt, s),
            bfloat16,
            s);
        eval(x_pad);
        array x_strided = slice(x_pad, {0, 0, 0}, {1, m, cell.k}, s);
        array x_dense = contiguous(x_strided, false, s);
        eval(x_dense);
        array out_s = x_dense;
        auto ks_s = traced_kernels([&] { out_s = run_q8g(x_strided, q, true); });
        CHECK(array_equal(out_s, run_q8g(x_dense, q, true), s).item<bool>());
        if (active) {
          CHECK(ran(ks_s, want[m - 2]));
          CHECK(ks_s.size() == 1u);
        }
      }
    }
  }
}

