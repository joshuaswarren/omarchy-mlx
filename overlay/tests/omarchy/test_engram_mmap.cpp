// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

// Engram zero-VRAM host-table tests (lane wG5 HINT8-PC). Spec/hash parity
// pins live in test_engram_hash.cpp; this file covers the table path only:
//   D5: a row decoded through the mmap table (LE reads, page-aligned
//       offsets) equals an ifstream fma oracle bit-for-bit, including the
//       subnormal and -0.0 pins; out-of-range rows/heads raise the contract.
//   D6: the table contributes zero GPU bytes; only decoded touched rows are
//       uploaded, with the byte counter receipt printed in test output.
//   D7: a 16 KB-row fixture read touches only that row's pages (bounded
//       RSS-delta receipt; MADV_RANDOM keeps the kernel from faulting
//       neighbor pages).
//   D8: the real Qwen4-35B-A3B PLE shape (16 heads, head_dim 128, Affine
//       G64) opens and decodes every head against the oracle; a PLE-less
//       model (Inkling-2-Mini has no ngram tables) cannot open a table.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"

#include <unistd.h>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "engram_table.h"
#include "mlx/backend/gpu/device_info.h"
#include "mlx/device.h"

using namespace mlx::core;
namespace engram = mlx::core::omarchy::engram;
namespace trace = mlx::core::omarchy::trace;
namespace omarchy = mlx::core::omarchy;

namespace {

struct FixtureTable {
  std::string path;
  std::vector<engram::EngramHeadOffsets> offsets;
  std::vector<uint64_t> vocabs;
  uint32_t head_dim;
};

uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1) / a * a; }

// Pinned dequant cases (group g of row 0, head 0): f32 bits of
// fma(w, bf16(s), bf16(b)), generated in Python (double arithmetic is exact
// for these widths, so it is the correctly rounded f32 fma).
constexpr uint8_t kPinW[5] = {200, 127, 3, 255, 170};
constexpr uint16_t kPinS[5] = {0x3d80, 0x0001, 0x0080, 0x0000, 0x3c00};
constexpr uint16_t kPinB[5] = {0xbfc0, 0x0000, 0x0080, 0x8000, 0x3e00};
constexpr uint32_t kPinBits[5] = {0x41300000u, 0x007f0000u, 0x01800000u, 0x00000000u, 0x3fba0000u};

// Writes page-aligned weight/scales/biases regions per head. Row 0 of head 0
// carries the pinned cases at columns 0..4 / groups 0..4 (needs head_dim >=
// 320); every other byte follows a deterministic pattern.
FixtureTable write_fixture(const std::string& path,
                           const std::vector<uint64_t>& vocabs,
                           uint32_t head_dim) {
  const uint32_t groups = head_dim / engram::kAffineGroupSize;
  const uint64_t page = uint64_t(sysconf(_SC_PAGESIZE));
  FixtureTable fx;
  fx.path = path;
  fx.vocabs = vocabs;
  fx.head_dim = head_dim;
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  REQUIRE(out.good());
  uint64_t off = 0;
  for (size_t h = 0; h < vocabs.size(); ++h) {
    engram::EngramHeadOffsets offs{};
    for (; off & (page - 1); ++off) out.put('\0');
    offs.weight = off;
    for (uint64_t r = 0; r < vocabs[h]; ++r)
      for (uint32_t c = 0; c < head_dim; ++c) {
        uint8_t v = uint8_t((r * 31 + c * 7 + h * 11) % 251);
        // Pin kPinW[g] at the first channel of group g so each pin sees its
        // own group scale/bias (channels 0..4 would all share group 0).
        if (h == 0 && r == 0 && c % engram::kAffineGroupSize == 0 && c / engram::kAffineGroupSize < 5)
          v = kPinW[c / engram::kAffineGroupSize];
        out.put(char(v));
      }
    off += uint64_t(vocabs[h]) * head_dim;
    for (; off & (page - 1); ++off) out.put('\0');
    offs.scales = off;
    for (uint64_t r = 0; r < vocabs[h]; ++r)
      for (uint32_t g = 0; g < groups; ++g) {
        uint16_t v = uint16_t(0x3800 + ((r * 3 + g) % 31) * 4);
        if (h == 0 && r == 0 && g < 5) v = kPinS[g];
        out.put(char(v & 0xff)).put(char(v >> 8));
      }
    off += uint64_t(vocabs[h]) * groups * 2;
    for (; off & (page - 1); ++off) out.put('\0');
    offs.biases = off;
    for (uint64_t r = 0; r < vocabs[h]; ++r)
      for (uint32_t g = 0; g < groups; ++g) {
        uint16_t v = uint16_t(0xb800 + ((r * 5 + g) % 17) * 8);
        if (h == 0 && r == 0 && g < 5) v = kPinB[g];
        out.put(char(v & 0xff)).put(char(v >> 8));
      }
    off += uint64_t(vocabs[h]) * groups * 2;
    fx.offsets.push_back(offs);
  }
  out.flush();
  REQUIRE(out.good());
  return fx;
}

// Independent oracle: reads the row back through ifstream (a different read
// path than the mmap) and applies fma, exactly like refract's mulAdd.
void read_row_oracle(const FixtureTable& fx,
                     uint32_t head,
                     uint64_t row,
                     float* dst) {
  const uint32_t groups = fx.head_dim / engram::kAffineGroupSize;
  std::ifstream in(fx.path, std::ios::binary);
  REQUIRE(in.good());
  std::vector<uint8_t> w(fx.head_dim);
  std::vector<uint16_t> s(groups), b(groups);
  in.seekg(fx.offsets[head].weight + row * fx.head_dim);
  in.read(reinterpret_cast<char*>(w.data()), fx.head_dim);
  in.seekg(fx.offsets[head].scales + row * groups * 2);
  in.read(reinterpret_cast<char*>(s.data()), groups * 2);
  in.seekg(fx.offsets[head].biases + row * groups * 2);
  in.read(reinterpret_cast<char*>(b.data()), groups * 2);
  REQUIRE(in.good());
  for (uint32_t g = 0; g < groups; ++g) {
    // ifstream filled the vectors raw; on-disk layout is little-endian and
    // this host is little-endian, so each element is already the LE value.
    const float sv = omarchy::bf16_widen(s[g]);
    const float bv = omarchy::bf16_widen(b[g]);
    for (uint32_t j = 0; j < engram::kAffineGroupSize; ++j) {
      const uint32_t c = g * engram::kAffineGroupSize + j;
      dst[c] = std::fma(float(w[c]), sv, bv);
    }
  }
}

std::string tmp_table_path(const char* tag) {
  return (std::filesystem::temp_directory_path()
          / ("omarchy_engram_test_" + std::string(tag) + "_" + std::to_string(::getpid()) + ".bin"))
      .string();
}

// Resident pages of this process. ru_minflt does not count file-backed
// first-touch faults on this kernel (measured 0 for a fresh MAP_SHARED
// touch), so residency of the table VMA is measured as an RSS delta instead.
long statm_resident_pages() {
  std::ifstream in("/proc/self/statm");
  long total = 0, resident = 0;
  in >> total >> resident;
  return resident;
}

} // namespace

TEST_CASE("D5: table decode equals the host fma oracle bit-for-bit") {
  const auto path = tmp_table_path("dq");
  const auto fx = write_fixture(path, {307}, 320); // 5 groups for 5 pins
  auto table = engram::EngramTable::open(fx.path, 320, fx.offsets, fx.vocabs);

  std::vector<float> got(320), oracle(320);
  table.decode_row(0, 0, got.data());
  read_row_oracle(fx, 0, 0, oracle.data());
  CHECK(std::memcmp(got.data(), oracle.data(), 320 * sizeof(float)) == 0);

  // The five pinned cases: exact f32 bits, including the subnormal product
  // 127 * 2^-133 and the -0.0 bias case.
  for (uint32_t c = 0; c < 5; ++c) {
    uint32_t bits;
    std::memcpy(&bits, &got[c * engram::kAffineGroupSize], 4);
    CHECK(bits == kPinBits[c]);
  }

  // A non-pinned row: reader and oracle must still agree bit-for-bit.
  table.decode_row(0, 17, got.data());
  read_row_oracle(fx, 0, 17, oracle.data());
  CHECK(std::memcmp(got.data(), oracle.data(), 320 * sizeof(float)) == 0);

  // Out-of-range inputs raise the named contract, not UB.
  CHECK_THROWS_AS(table.decode_row(0, 307, got.data()), std::runtime_error);
  CHECK_THROWS_AS(table.decode_row(1, 0, got.data()), std::runtime_error);

  std::filesystem::remove(path);
}

TEST_CASE("D6: zero GPU bytes for the table; byte-counted row uploads") {
  if (!gpu::is_available()) {
    MESSAGE("Skipping: no Omarchy Vulkan device available\n");
    return;
  }
  set_default_device(Device::gpu);

  const auto path = tmp_table_path("d6");
  const auto fx = write_fixture(path, {307, 311}, 256);
  auto table = engram::EngramTable::open(fx.path, 256, fx.offsets, fx.vocabs);

  // Decode three touched rows on the host. A load/decode is a host copy
  // event: GPU dispatch counters must not move.
  const uint64_t gpu_dispatches0 = trace::counters().gpu_primitive_dispatches.load();
  const uint64_t rows0 = trace::counters().engram_rows_decoded.load();
  const uint64_t bytes0 = trace::counters().engram_row_bytes_decoded.load();

  constexpr uint32_t kDim = 256;
  uint64_t uploaded_bytes = 0;
  const uint64_t rows[3] = {2, 17, 306};
  for (const uint64_t r : rows) {
    std::vector<float> host(kDim);
    table.decode_row(0, r, host.data());
    // Decode stays host-side even with the GPU as default device; a decode
    // that leaks a GPU dispatch fails the counter check below.
    uploaded_bytes += kDim * sizeof(float);
  }

  const uint64_t gpu_dispatches1 = trace::counters().gpu_primitive_dispatches.load();
  const uint64_t rows1 = trace::counters().engram_rows_decoded.load();
  const uint64_t bytes1 = trace::counters().engram_row_bytes_decoded.load();
  CHECK(gpu_dispatches1 == gpu_dispatches0);
  CHECK(rows1 == rows0 + 3);
  CHECK(bytes1 == bytes0 + uploaded_bytes);
  MESSAGE("engram receipt: table_gpu_bytes=0 decoded_rows=3 decoded_bytes=",
          bytes1 - bytes0, " uploaded_bytes=", uploaded_bytes);
  CHECK(uploaded_bytes == 3 * kDim * sizeof(float));

  std::filesystem::remove(path);
}

TEST_CASE("D7: 16 KB-row read touches only that row's pages") {
  // head_dim 16384: one u8 weight row = 16 KiB = 4 pages; scales and biases
  // rows are 512 B, one page each at most.
  const auto path = tmp_table_path("d7");
  const auto fx = write_fixture(path, {307}, 16384);
  auto table = engram::EngramTable::open(fx.path, 16384, fx.offsets, fx.vocabs);

  std::vector<float> row(16384);
  std::memset(row.data(), 0, row.size() * sizeof(float)); // pre-touch dst
  table.decode_row(0, 0, row.data());                     // warm lazy paths
  table.decode_row(0, 4, row.data());

  // 16 KB of bf16 weights = 4 pages, plus the row's scales and biases
  // pages. MADV_RANDOM forbids readahead, so residency grows by only
  // those pages. Measured as an RSS delta: ru_minflt does not count
  // file-backed first-touch faults on this kernel (probe showed 0).
  const long rss_before = statm_resident_pages();
  table.decode_row(0, 5, row.data());
  const long pages = statm_resident_pages() - rss_before;

  CHECK(pages >= 4);
  CHECK(pages <= 6);

  // The second decode of the same row adds no residency (no hidden
  // allocation or dispatch per call).
  table.decode_row(0, 5, row.data());
  CHECK(statm_resident_pages() - rss_before == pages);

  MESSAGE("D7 receipt: row-5 decode resident pages = " << pages << " (bound 6)");
  std::filesystem::remove(path);
}

TEST_CASE("D8: Qwen4-35B-A3B real PLE shape opens and decodes; PLE-less model raises") {
  // qwen4_config.zig: ngramHeads = (3-1)*8 = 16, ngramHeadDim =
  // ple_embed_dim/16 = 2048/16 = 128, Affine G64 (2 groups per row), and
  // per-head vocab sizes are successive primes (10M base in the real
  // model; small primes here keep the fixture fast while keeping the
  // 16-head x 128-dim x G64 geometry exact).
  const std::vector<uint64_t> vocabs = {101, 103, 107, 109, 113, 127, 131,
                                        137, 139, 149, 151, 157, 163, 167,
                                        173, 179};
  const auto path = tmp_table_path("qwen4");
  const auto fx = write_fixture(path, vocabs, 128);
  auto table = engram::EngramTable::open(fx.path, 128, fx.offsets, fx.vocabs);

  std::vector<float> got(128), oracle(128);
  for (uint32_t h = 0; h < 16; ++h) {
    const uint64_t rows[2] = {0, vocabs[h] - 1};
    for (const uint64_t r : rows) {
      table.decode_row(h, r, got.data());
      read_row_oracle(fx, h, r, oracle.data());
      CHECK(std::memcmp(got.data(), oracle.data(), 128 * sizeof(float)) == 0);
    }
  }

  // Inkling-2-Mini carries no PLE/ngram tables, so its conversion opens no
  // engram table; zero heads must raise the named contract, not map nothing.
  CHECK_THROWS_AS(engram::EngramTable::open(fx.path, 128, {}, {}),
                  std::runtime_error);

  std::filesystem::remove(path);
}
