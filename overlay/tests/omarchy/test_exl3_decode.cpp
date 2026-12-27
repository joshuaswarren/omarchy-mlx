// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

// EXL3 trellis decode tests (M3a): the GPU kernel against the op's CPU
// reference (the bit-exact expert_exl3.zig mirror in mlx/fast.cpp), then
// the M3a acceptance GEMV gate. Reference lineage: the M1 lavapipe oracle
// (sushi fork exl3-vk-decode 94715e0) proved the algorithm bit-exact
// against the Zig reference on 294912/294912 elements; this test pins the
// omarchy port to that same reference.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <optional>
#include <random>
#include <vector>

#include "mlx/backend/gpu/device_info.h"
#include "mlx/backend/omarchy/compute.h"
#include "mlx/backend/omarchy/env.h"
#include "mlx/backend/omarchy/exl3_kslab.h"
#include "mlx/backend/omarchy/trace.h"
#include "mlx/device.h"
#include "mlx/fast.h"
#include "mlx/ops.h"
#include "mlx/stream.h"
#include "mlx/transforms.h"

using namespace mlx::core;

namespace {

void skip(const char* reason) {
  std::cout << "Skipping: " << reason << "\n";
}

struct Case {
  int in_f;
  int out_f;
  int bits;
  int window;
};

// Full-range trellis words: every codeword pattern, masked in the decoder.
std::vector<uint16_t> gen_trellis(size_t n, std::mt19937& rng) {
  std::vector<uint16_t> v(n);
  for (auto& x : v) {
    x = static_cast<uint16_t>(rng() & 0xFFFF);
  }
  return v;
}

// Edge scales first (+-0, min subnormal, max subnormal, min normal, +-1,
// +-2, max finite), then arbitrary normals.
std::vector<uint16_t> gen_scales(size_t n, std::mt19937& rng) {
  static const uint16_t edges[] = {
      0x0000, 0x8000, 0x0001, 0x03FF, 0x8400, 0x3C00, 0xBC00, 0x4000,
      0x7BFF, 0x3555};
  std::vector<uint16_t> v(n);
  for (size_t i = 0; i < n; i++) {
    v[i] = (i < sizeof(edges) / sizeof(edges[0]))
        ? edges[i]
        : static_cast<uint16_t>(0x3800 | (rng() & 0x3FF) |
                                ((rng() & 1) << 15));
  }
  return v;
}

// Scales for the GEMV route, which decodes to f16: magnitudes in [0.5, 1) so no decoded weight leaves the f16 range
// (gen_scales deliberately includes max-finite and subnormal edge scales; those are covered by the decode
// comparisons, where both sides round the same way). Mixed f16/f32 paths would turn an overflow into rel = inf.
std::vector<uint16_t> tame_scales(size_t n, std::mt19937& rng) {
  std::vector<uint16_t> v(n);
  for (size_t i = 0; i < n; i++) {
    v[i] = static_cast<uint16_t>(0x3800 | (rng() & 0x3FF) | ((rng() & 1) << 15));
  }
  return v;
}

// GPU-comparison gate: the kernel is shift-heavy integer decode, the exact
// class stock Mesa (< 26.2.4) miscompiles (the backend records a
// stock-driver warning at init). Skip the GPU legs where the warning is
// recorded; they run on Honeykrisp devices and are exercised on old
// llvmpipe only through the raw-Vulkan oracle harness.
bool qualifying_gpu() {
  if (!gpu::is_available()) {
    skip("no omarchy GPU device");
    return false;
  }
  auto info = gpu::device_info(0);
  auto warn = info.find("stock_driver_warning");
  if (warn != info.end()) {
    if (auto* w = std::get_if<std::string>(&warn->second); w && !w->empty()) {
      skip(w->c_str());
      return false;
    }
  }
  return true;
}

} // namespace

// Debug bisect companion (MLX_OMARCHY_EXL3_DEBUG_DUMP=<dir>): the GPU side
// dumps dec16/tmp/out inside Exl3Decode::eval_gpu. For every GPU call this
// writes the matching CPU reference stages — dec16 (f16-bit tile decode,
// uint32 words), tmp (row H128 + suh), out (f32) — plus a manifest line.
// exl3_dump_compare.py pairs call= and ref= entries by (dims, rate, dtype)
// and prints per-stage first-mismatch indices.
void dump_reference_stages(
    const std::vector<uint16_t>& tv,
    const std::vector<uint16_t>& su,
    const std::vector<uint16_t>& sv,
    int in_f,
    int out_f,
    int bits,
    int window,
    Dtype dt) {
  const char* dir = std::getenv("MLX_OMARCHY_EXL3_DEBUG_DUMP");
  if (dir == nullptr || dir[0] == '\0') {
    return;
  }
  static uint32_t ref_index = 0;
  uint32_t idx = ref_index++;
  size_t blocks =
      static_cast<size_t>(in_f / 128) * static_cast<size_t>(out_f / 128);
  std::vector<float> w(static_cast<size_t>(in_f) * out_f);
  std::vector<uint32_t> dec16(blocks * 16384);
  std::vector<float> mid(blocks * 16384);
  fast::exl3_reconstruct_stages(
      tv.data(), su.data(), sv.data(), in_f, out_f, bits, window, w.data(),
      dec16.data(), mid.data());
  const char* dtype_tag =
      (dt == float32) ? "f32" : (dt == float16) ? "f16" : "bf16";
  auto write_all = [&](const std::string& path, const void* data,
                       size_t bytes) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
  };
  std::string base = std::string(dir) + "/ref" + std::to_string(idx);
  write_all(base + "_dec16_u32.bin", dec16.data(), dec16.size() * 4);
  write_all(base + "_tmp_f32.bin", mid.data(), mid.size() * 4);
  write_all(base + "_out_f32.bin", w.data(), w.size() * 4);
  std::ofstream manifest(std::string(dir) + "/manifest.txt", std::ios::app);
  manifest << "ref=" << idx << " in=" << in_f << " out=" << out_f
           << " bits=" << bits << " window=" << window
           << " dtype=" << dtype_tag << "\n";
}

TEST_CASE("exl3 decode gpu vs cpu reference") {
  if (!qualifying_gpu()) {
    return;
  }
  Stream gs = new_stream(Device::gpu);
  Stream cs = new_stream(Device::cpu);
  std::mt19937 rng(20261010);
  // Rates cover the uniform windows (n = 32, 64, 128), a non-uniform
  // fresh-bits rate (n = 48: 3 fresh bits per weight), n = 96, and the
  // legacy unmasked window 16.
  std::vector<Case> cases{
      {128, 128, 2, 15},
      {256, 128, 3, 15},
      {128, 256, 4, 15},
      {256, 256, 6, 15},
      {384, 256, 8, 15},
      {256, 128, 4, 16}};
  for (const auto& c : cases) {
    INFO("case ", c.in_f, "x", c.out_f, " bits=", c.bits,
         " window=", c.window);
    size_t tiles =
        static_cast<size_t>(c.in_f / 128) * (c.out_f / 128) * 64;
    size_t tlen = tiles * static_cast<size_t>(c.bits) * 16;
    auto tv = gen_trellis(tlen, rng);
    auto su = gen_scales(static_cast<size_t>(c.in_f), rng);
    auto sv = gen_scales(static_cast<size_t>(c.out_f), rng);
    Shape tshape{static_cast<int>(tlen)};
    array trellis(tv.data(), tshape, uint16);
    array suh(su.data(), Shape{c.in_f}, uint16);
    array svh(sv.data(), Shape{c.out_f}, uint16);

    for (Dtype dt : {float32, float16, bfloat16}) {
      array g = fast::exl3_decode(
          trellis, suh, svh, c.in_f, c.out_f, c.bits, c.window, dt, gs);
      eval(g);
      dump_reference_stages(
          tv, su, sv, c.in_f, c.out_f, c.bits, c.window, dt);
      array r = fast::exl3_decode(
          trellis, suh, svh, c.in_f, c.out_f, c.bits, c.window, dt, cs);
      eval(r);
      CHECK(g.shape() == Shape{c.in_f, c.out_f});
      size_t n = g.size();
      if (dt == float32) {
        auto* gp = g.data<float>();
        auto* rp = r.data<float>();
        double max_rel = 0.0;
        size_t bit_diffs = 0;
        for (size_t i = 0; i < n; i++) {
          if (std::memcmp(&gp[i], &rp[i], 4) != 0) {
            bit_diffs++;
            double diff = std::fabs(static_cast<double>(gp[i]) - rp[i]);
            double denom = std::fabs(static_cast<double>(rp[i]));
            if (denom > 0 && diff / denom > max_rel) {
              max_rel = diff / denom;
            }
          }
        }
        CHECK_EQ(bit_diffs, 0);
        CHECK_LT(max_rel, 1e-6);
        if (bit_diffs != 0) {
          std::cout << "  f32 bit_diffs=" << bit_diffs << "/"
                    << n << " max_rel=" << max_rel << "\n";
        }
      } else {
        auto* gp = g.data<uint16_t>();
        auto* rp = r.data<uint16_t>();
        size_t diffs = 0;
        for (size_t i = 0; i < n; i++) {
          if (gp[i] != rp[i]) {
            diffs++;
          }
        }
        CHECK_EQ(diffs, 0);
        if (diffs != 0) {
          std::cout << "  bits bit_diffs=" << diffs << "/" << n << "\n";
        }
      }
    }
  }
}

TEST_CASE("exl3 decode gpu with forced non-zero scratch offsets") {
  // Regression for the swapped scratch-offset transport: the shader read
  // dec16's offset from aux_size and tmp's from lhs_size, which only
  // worked while both offsets were 0. MLX_OMARCHY_EXL3_SCRATCH_PAD forces
  // non-zero, different scratch element offsets end to end, so any swap
  // or scaling error in the transport corrupts the decode here.
  if (!qualifying_gpu()) {
    return;
  }
  Stream gs = new_stream(Device::gpu);
  Stream cs = new_stream(Device::cpu);
  std::mt19937 rng(20261012);
  // One block and multi-block, f32 and bf16 outputs.
  std::vector<Case> cases{{128, 128, 4, 15}, {256, 256, 4, 15}};
  for (const auto& c : cases) {
    INFO("case ", c.in_f, "x", c.out_f, " bits=", c.bits,
         " window=", c.window);
    size_t tiles =
        static_cast<size_t>(c.in_f / 128) * (c.out_f / 128) * 64;
    size_t tlen = tiles * static_cast<size_t>(c.bits) * 16;
    auto tv = gen_trellis(tlen, rng);
    auto su = gen_scales(static_cast<size_t>(c.in_f), rng);
    auto sv = gen_scales(static_cast<size_t>(c.out_f), rng);
    array trellis(tv.data(), Shape{static_cast<int>(tlen)}, uint16);
    array suh(su.data(), Shape{c.in_f}, uint16);
    array svh(sv.data(), Shape{c.out_f}, uint16);

    for (Dtype dt : {float32, bfloat16}) {
      REQUIRE(setenv("MLX_OMARCHY_EXL3_SCRATCH_PAD", "7", 1) == 0);
      std::optional<array> g;
      try {
        g = fast::exl3_decode(
            trellis, suh, svh, c.in_f, c.out_f, c.bits, c.window, dt, gs);
        eval(*g);
      } catch (...) {
        unsetenv("MLX_OMARCHY_EXL3_SCRATCH_PAD");
        throw;
      }
      REQUIRE(unsetenv("MLX_OMARCHY_EXL3_SCRATCH_PAD") == 0);
      array r = fast::exl3_decode(
          trellis, suh, svh, c.in_f, c.out_f, c.bits, c.window, dt, cs);
      eval(r);
      size_t n = g->size();
      if (dt == float32) {
        auto* gp = g->data<float>();
        auto* rp = r.data<float>();
        size_t bit_diffs = 0;
        for (size_t i = 0; i < n; i++) {
          if (std::memcmp(&gp[i], &rp[i], 4) != 0) {
            bit_diffs++;
          }
        }
        CHECK_EQ(bit_diffs, 0);
      } else {
        auto* gp = g->data<uint16_t>();
        auto* rp = r.data<uint16_t>();
        size_t diffs = 0;
        for (size_t i = 0; i < n; i++) {
          if (gp[i] != rp[i]) {
            diffs++;
          }
        }
        CHECK_EQ(diffs, 0);
      }
    }
  }
}

TEST_CASE("exl3 decode gemv vs host reference") {
  if (!qualifying_gpu()) {
    return;
  }
  Stream gs = new_stream(Device::gpu);
  Stream cs = new_stream(Device::cpu);
  std::mt19937 rng(20261011);
  const int in_f = 256;
  const int out_f = 128;
  const int bits = 4;
  const int window = 15;
  size_t tlen =
      static_cast<size_t>(in_f / 128) * (out_f / 128) * 64 * bits * 16;
  auto tv = gen_trellis(tlen, rng);
  auto su = tame_scales(static_cast<size_t>(in_f), rng);
  auto sv = tame_scales(static_cast<size_t>(out_f), rng);
  array trellis(tv.data(), Shape{static_cast<int>(tlen)}, uint16);
  array suh(su.data(), Shape{in_f}, uint16);
  array svh(sv.data(), Shape{out_f}, uint16);

  // Production route: f16 weights on the GPU stream, x in f32.
  array w16 = fast::exl3_decode(
      trellis, suh, svh, in_f, out_f, bits, window, float16, gs);
  eval(w16);

  const int rows = 8;
  std::vector<float> xv(static_cast<size_t>(rows) * in_f);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
  for (auto& v : xv) {
    v = dist(rng);
  }
  array x(xv.data(), Shape{rows, in_f}, float32);
  array y = matmul(x, astype(w16, float32, gs), gs);
  eval(y);
  auto* yp = y.data<float>();

  // Host reference in double over the CPU reference decode.
  // The reference uses the SAME f16-rounded weights the production route multiplies by (CPU decode to f16, widened),
  // so the comparison isolates the matmul. Error is measured against the sum of absolute terms, the standard bound
  // for a dot product: a relative error against |acc| alone blows up wherever the sum cancels.
  array r16 = fast::exl3_decode(
      trellis, suh, svh, in_f, out_f, bits, window, float16, cs);
  array r = astype(r16, float32, cs);
  eval(r);
  auto* rp = r.data<float>();
  double max_rel = 0.0;
  for (int i = 0; i < rows; i++) {
    for (int j = 0; j < out_f; j++) {
      double acc = 0.0;
      double mag = 0.0;
      for (int k = 0; k < in_f; k++) {
        double term = static_cast<double>(xv[static_cast<size_t>(i) * in_f + k]) *
            static_cast<double>(rp[static_cast<size_t>(k) * out_f + j]);
        acc += term;
        mag += std::fabs(term);
      }
      double got = yp[static_cast<size_t>(i) * out_f + j];
      double rel = std::fabs(got - acc) / (mag > 1e-9 ? mag : 1.0);
      if (rel > max_rel) {
        max_rel = rel;
      }
    }
  }
  std::cout << "GEMV max_rel (vs sum |terms|) = " << max_rel << "\n";
  CHECK_LT(max_rel, 1e-5);
}

TEST_CASE("exl3 gemv mr fused vs host reference") {
  if (!qualifying_gpu()) {
    return;
  }
  Stream gs = new_stream(Device::gpu);
  Stream cs = new_stream(Device::cpu);
  std::mt19937 rng(20261212);
  const int in_f = 256;
  const int out_f = 128;
  const int bits = 4;
  const int window = 15;
  size_t tlen =
      static_cast<size_t>(in_f / 128) * (out_f / 128) * 64 * bits * 16;
  auto tv = gen_trellis(tlen, rng);
  auto su = tame_scales(static_cast<size_t>(in_f), rng);
  auto sv = tame_scales(static_cast<size_t>(out_f), rng);
  array trellis(tv.data(), Shape{static_cast<int>(tlen)}, uint16);
  array suh(su.data(), Shape{in_f}, uint16);
  array svh(sv.data(), Shape{out_f}, uint16);

  // Host reference: the CPU decode (same bit-exact reconstruction the
  // shader mirrors) widened into a double-precision matvec.
  array r = fast::exl3_decode(
      trellis, suh, svh, in_f, out_f, bits, window, float32, cs);
  eval(r);
  auto* rp = r.data<float>();

  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
  for (int rows = 1; rows <= 4; rows++) {
    std::vector<float> xv(static_cast<size_t>(rows) * in_f);
    for (auto& v : xv) {
      v = dist(rng);
    }
    array x(xv.data(), Shape{rows, in_f}, float32);
    array y = fast::exl3_gemv_mr(
        x, trellis, suh, svh, in_f, out_f, bits, window, gs);
    eval(y);
    CHECK_EQ(y.shape(0), rows);
    CHECK_EQ(y.shape(1), out_f);
    auto* yp = y.data<float>();

    double max_rel = 0.0;
    for (int i = 0; i < rows; i++) {
      for (int j = 0; j < out_f; j++) {
        double acc = 0.0;
        double mag = 0.0;
        for (int k = 0; k < in_f; k++) {
          double term =
              static_cast<double>(xv[static_cast<size_t>(i) * in_f + k]) *
              static_cast<double>(rp[static_cast<size_t>(k) * out_f + j]);
          acc += term;
          mag += std::fabs(term);
        }
        double got = yp[static_cast<size_t>(i) * out_f + j];
        double rel = std::fabs(got - acc) / (mag > 1e-9 ? mag : 1.0);
        if (rel > max_rel) {
          max_rel = rel;
        }
      }
    }
    std::cout << "gemv_mr rows=" << rows << " max_rel (vs sum |terms|) = "
              << max_rel << "\n";
    CHECK_LT(max_rel, 1e-5);
  }
}

TEST_CASE("exl3 gemv mr ksplit vs host reference") {
  if (!qualifying_gpu()) {
    return;
  }
  Stream gs = new_stream(Device::gpu);
  Stream cs = new_stream(Device::cpu);
  std::mt19937 rng(20261212);
  const int out_f = 128;
  const int bits = 4;
  const int window = 15;
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

  // (in_f, ksplit) arms. in_blocks = in_f/128:
  //   (256, "")  -> single-pass default arm
  //   (256, 2)   -> even 2-way split
  //   (384, 2)   -> uneven partition: chunk=2 gives splits [0,2) [2,3)
  //   (640, 4)   -> chunk=2 gives [0,2) [2,4) [4,5) and an EMPTY final
  //                 split (rb_lo=6 > rb_hi=5): must contribute zeros
  const std::pair<int, const char*> arms[] = {
      {256, ""}, {256, "2"}, {384, "2"}, {640, "4"}};
  for (const auto& arm : arms) {
    const int in_f = arm.first;
    const char* ksplit = arm.second;
    size_t tlen =
        static_cast<size_t>(in_f / 128) * (out_f / 128) * 64 * bits * 16;
    auto tv = gen_trellis(tlen, rng);
    auto su = tame_scales(static_cast<size_t>(in_f), rng);
    auto sv = tame_scales(static_cast<size_t>(out_f), rng);
    array trellis(tv.data(), Shape{static_cast<int>(tlen)}, uint16);
    array suh(su.data(), Shape{in_f}, uint16);
    array svh(sv.data(), Shape{out_f}, uint16);

    array r = fast::exl3_decode(
        trellis, suh, svh, in_f, out_f, bits, window, float32, cs);
    eval(r);
    auto* rp = r.data<float>();

    if (ksplit[0] == '\0') {
      REQUIRE(unsetenv("MLX_OMARCHY_EXL3_MR_KSPLIT") == 0);
    } else {
      REQUIRE(setenv("MLX_OMARCHY_EXL3_MR_KSPLIT", ksplit, 1) == 0);
    }
    for (int rows = 1; rows <= 4; rows++) {
      std::vector<float> xv(static_cast<size_t>(rows) * in_f);
      for (auto& v : xv) {
        v = dist(rng);
      }
      array x(xv.data(), Shape{rows, in_f}, float32);
      array y = fast::exl3_gemv_mr(
          x, trellis, suh, svh, in_f, out_f, bits, window, gs);
      eval(y);
      CHECK_EQ(y.shape(0), rows);
      CHECK_EQ(y.shape(1), out_f);
      auto* yp = y.data<float>();

      double max_rel = 0.0;
      for (int i = 0; i < rows; i++) {
        for (int j = 0; j < out_f; j++) {
          double acc = 0.0;
          double mag = 0.0;
          for (int k = 0; k < in_f; k++) {
            double term =
                static_cast<double>(xv[static_cast<size_t>(i) * in_f + k]) *
                static_cast<double>(rp[static_cast<size_t>(k) * out_f + j]);
            acc += term;
            mag += std::fabs(term);
          }
          double got = yp[static_cast<size_t>(i) * out_f + j];
          double rel = std::fabs(got - acc) / (mag > 1e-9 ? mag : 1.0);
          if (rel > max_rel) {
            max_rel = rel;
          }
        }
      }
      std::cout << "gemv_mr ksplit="
                << (ksplit[0] == '\0' ? "default" : ksplit)
                << " in_f=" << in_f << " rows=" << rows
                << " max_rel = " << max_rel << "\n";
      CHECK_LT(max_rel, 1e-5);
    }
  }
  REQUIRE(unsetenv("MLX_OMARCHY_EXL3_MR_KSPLIT") == 0);
}

TEST_CASE("exl3 kslab plan covers the input range and bounds every slab") {
  using omarchy::exl3_kslab_plan_from_env;
  constexpr size_t mib = size_t{1} << 20;
  auto trellis_bytes = [](size_t in_f, size_t out_f, size_t bits) {
    return in_f * out_f * bits / 8;
  };
  // Shapes and sizes from the RDNA4 lm_head sweep in exllamav3#813.
  struct Row {
    size_t in_f, out_f, bits;
    uint32_t slabs;
  };
  const Row rows[] = {
      {2560, 248320, 4, 1}, // 303 MiB
      {2560, 248320, 7, 1}, // 530 MiB
      {4096, 151936, 8, 1}, // 594 MiB
      {2560, 245760, 8, 1}, // exactly 600 MiB: not above the trigger
      {2560, 248320, 8, 2}, // 606 MiB
      {4096, 248320, 6, 2}, // 728 MiB
      {4096, 248320, 8, 2}, // 970 MiB
      {8192, 248320, 8, 4}, // 1940 MiB
  };
  for (const auto& row : rows) {
    const size_t bytes = trellis_bytes(row.in_f, row.out_f, row.bits);
    const uint32_t blocks = static_cast<uint32_t>(row.in_f / 128);
    INFO("K_in=", row.in_f, " N=", row.out_f, " bits=", row.bits);
    auto plan = exl3_kslab_plan_from_env("auto", bytes, blocks);
    CHECK_EQ(plan.slabs, row.slabs);
    if (plan.slabs > 1) {
      CHECK_LE(bytes / blocks * plan.blocks_per_slab, 512 * mib);
      CHECK_LT((plan.slabs - 1) * plan.blocks_per_slab, blocks);
      CHECK_GE(plan.slabs * plan.blocks_per_slab, blocks);
    }
  }
  // Every slab is non-empty and the slabs tile the range, for any size.
  for (uint32_t blocks = 1; blocks <= 64; ++blocks) {
    for (size_t slab_mb = 1; slab_mb <= 70; ++slab_mb) {
      auto plan = omarchy::exl3_kslab_plan(
          blocks * mib, blocks, slab_mb * mib, slab_mb * mib);
      REQUIRE_GE(plan.slabs, 1u);
      REQUIRE_GE(plan.slabs * plan.blocks_per_slab, blocks);
      REQUIRE_LT((plan.slabs - 1) * plan.blocks_per_slab, blocks);
      if (blocks > slab_mb) {
        REQUIRE_LE(plan.blocks_per_slab, slab_mb);
      } else {
        REQUIRE_EQ(plan.slabs, 1u);
      }
    }
  }
  // Off unless asked for, and a malformed value does not ask.
  const size_t big = trellis_bytes(2560, 248320, 8);
  CHECK_EQ(exl3_kslab_plan_from_env(nullptr, big, 20).slabs, 1u);
  for (const char* off : {"0", "", "abc", "-5", "12x", " 1", "autox"}) {
    CHECK_EQ(exl3_kslab_plan_from_env(off, big, 20).slabs, 1u);
  }
  CHECK_EQ(exl3_kslab_plan_from_env("303", big, 20).slabs, 3u);
}

TEST_CASE("exl3 gemv mr kslab is bit-exact against the single pass") {
  if (!qualifying_gpu()) {
    return;
  }
  Stream gs = new_stream(Device::gpu);
  std::mt19937 rng(20261223);
  const int window = 15;
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
  auto dispatches = [] {
    return omarchy::trace::counters().vk_compute_dispatches.load();
  };
  auto last_kernel = [] {
    return omarchy::trace::counters().last_dispatched_kernel.load();
  };
  // 1 MiB slabs. The plans give 2, 3, 5 and 8 slabs; 2560x1024 at 8 bits
  // ends in a short slab (7 + 7 + 6 input blocks).
  struct Arm {
    int in_f, out_f, bits;
    uint64_t slabs;
  };
  const Arm arms[] = {
      {2560, 1024, 4, 2}, {2560, 1024, 8, 3}, {1920, 3072, 7, 5}, {1024, 8192, 8, 8}};
  for (const auto& arm : arms) {
    INFO("in=", arm.in_f, " out=", arm.out_f, " bits=", arm.bits);
    const size_t tlen = static_cast<size_t>(arm.in_f / 128) *
        (arm.out_f / 128) * 64 * arm.bits * 16;
    auto tv = gen_trellis(tlen, rng);
    auto su = tame_scales(static_cast<size_t>(arm.in_f), rng);
    auto sv = tame_scales(static_cast<size_t>(arm.out_f), rng);
    array trellis(tv.data(), Shape{static_cast<int>(tlen)}, uint16);
    array suh(su.data(), Shape{arm.in_f}, uint16);
    array svh(sv.data(), Shape{arm.out_f}, uint16);
    for (int rows = 1; rows <= 4; rows++) {
      std::vector<float> xv(static_cast<size_t>(rows) * arm.in_f);
      for (auto& v : xv) {
        v = dist(rng);
      }
      array x(xv.data(), Shape{rows, arm.in_f}, float32);
      auto run = [&](const char* mb, omarchy::ComputeKernel kernel, uint64_t n) {
        REQUIRE(setenv("MLX_OMARCHY_EXL3_KSLAB_MB", mb, 1) == 0);
        omarchy::env_note_eval();
        const uint64_t before = dispatches();
        array y = fast::exl3_gemv_mr(
            x, trellis, suh, svh, arm.in_f, arm.out_f, arm.bits, window, gs);
        eval(y);
        CHECK_EQ(dispatches() - before, n);
        CHECK_EQ(last_kernel(), static_cast<int64_t>(kernel));
        const uint32_t* p = y.data<uint32_t>();
        return std::vector<uint32_t>(p, p + y.size());
      };
      auto single = run("0", omarchy::ComputeKernel::Exl3GemvMrF32, 1);
      auto slabbed = run("1", omarchy::ComputeKernel::Exl3GemvMrKslabF32, arm.slabs);
      size_t diffs = 0;
      size_t nonzero = 0;
      REQUIRE_EQ(single.size(), slabbed.size());
      for (size_t i = 0; i < single.size(); ++i) {
        diffs += single[i] != slabbed[i];
        nonzero += (single[i] & 0x7FFFFFFFu) != 0u;
      }
      CHECK_EQ(diffs, 0);
      CHECK_GT(nonzero, single.size() / 2);
    }
  }
  REQUIRE(unsetenv("MLX_OMARCHY_EXL3_KSLAB_MB") == 0);
  omarchy::env_note_eval();
}

TEST_CASE("STQ validates the pack and does not fall back to MCG") {
  Stream cs = new_stream(Device::cpu);
  std::vector<uint16_t> tv(64 * 64, 0);
  std::vector<uint16_t> sv(128, 0x3C00);
  array t(tv.data(), Shape{4096}, uint16);
  array scale(sv.data(), Shape{128}, uint16);
  CHECK_THROWS_AS(
      fast::stq_decode(t, scale, scale, 128, 128, 4, "spec1-w16", float32, cs),
      std::invalid_argument);
  CHECK_THROWS_AS(
      fast::stq_decode(t, scale, scale, 128, 128, 4, "pair1-w18-v3", float32, cs),
      std::invalid_argument);
  CHECK_THROWS_AS(
      fast::stq_decode(t, scale, scale, 128, 128, 3, "pair1-w16-v1", float32, cs),
      std::invalid_argument);
  CHECK_THROWS_AS(
      fast::stq_decode(t, scale, scale, 128, 128, 4, "pair1-w16-v1", float32, cs),
      std::runtime_error);
  if (!qualifying_gpu()) {
    return;
  }

  // Codeword zero maps to zero for PAIR1, but a nonzero half pair for
  // MCG. Identical tensors, bit rates and windows must not alias.
  Stream gs = new_stream(Device::gpu);
  auto stq = fast::stq_decode(
      t, scale, scale, 128, 128, 4, "pair1-w16-v1", float32, gs);
  auto mcg = fast::exl3_decode(t, scale, scale, 128, 128, 4, 16, float32, gs);
  eval(stq, mcg);
  CHECK_NE(mcg.data<float>()[0], 0.0f);
  for (size_t i = 0; i < stq.size(); ++i) {
    REQUIRE_EQ(stq.data<float>()[i], 0.0f);
  }

  // With all bits set, every window is the table's maximum codeword.
  // Alternating rows decode to the same pair (a,b); H128 on both axes
  // leaves only [0,0] = 64*(a+b) and [1,0] = 64*(a-b). SPEC1 has a=b.
  struct Golden {
    int bits;
    const char* table;
    float sum;
    float diff;
  };
  for (auto g : {Golden{3, "pair1-w16-v1", -30.28125f, -127.71875f},
                 Golden{4, "pair1-w16-v1", 121.25f, -8.25f},
                 Golden{6, "spec1-w15", 197.5f, 0.0f},
                 Golden{6, "spec1-w16", 75.5f, 0.0f}}) {
    CAPTURE(g.table);
    CAPTURE(g.bits);
    std::vector<uint16_t> ones(1024 * g.bits, 0xFFFF);
    array bank(ones.data(), Shape{1024 * g.bits}, uint16);
    auto decoded = fast::stq_decode(
        bank, scale, scale, 128, 128, g.bits, g.table, float32, gs);
    eval(decoded);
    const float* values = decoded.data<float>();
    for (size_t i = 0; i < decoded.size(); ++i) {
      const float expected = (i == 0 ? g.sum : (i == 128 ? g.diff : 0.0f));
      REQUIRE_LT(std::abs(values[i] - expected), 0.0005f);
    }
  }
}

TEST_CASE("exl3 decode rejects malformed inputs") {
  Stream cs = new_stream(Device::cpu);
  std::vector<uint16_t> tv(64 * 32);
  std::vector<uint16_t> sv(128, 0x3C00);
  array trellis(tv.data(), Shape{static_cast<int>(tv.size())}, uint16);
  array suh(sv.data(), Shape{128}, uint16);
  array svh(sv.data(), Shape{128}, uint16);
  CHECK_THROWS(fast::exl3_decode(
      trellis, suh, svh, 100, 128, 2, 15, float32, cs)); // not %128
  CHECK_THROWS(fast::exl3_decode(
      trellis, suh, svh, 128, 128, 0, 15, float32, cs)); // rate < 16
  CHECK_THROWS(fast::exl3_decode(
      trellis, suh, svh, 128, 128, 2, 7, float32, cs)); // window < 8
  if (!qualifying_gpu()) {
    return;
  }
  Stream gs = new_stream(Device::gpu);
  std::vector<float> xv100(100);
  std::vector<float> xv128(128);
  array x100(xv100.data(), Shape{1, 100}, float32);
  array x128(xv128.data(), Shape{1, 128}, float32);
  // Non-128 feature dims are refused by name rather than truncated.
  CHECK_THROWS(fast::exl3_gemv_mr(
      x100, trellis, suh, svh, 100, 128, 2, 15, gs)); // in % 128
  CHECK_THROWS(fast::exl3_gemv_mr(
      x128, trellis, suh, svh, 128, 100, 2, 15, gs)); // out % 128
}
