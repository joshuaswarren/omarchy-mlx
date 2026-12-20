// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

#include "engram_hash.h"
#include "trace.h"
#include "device.h"

// Host-side zero-VRAM Engram N-gram table path (lane wG5, HINT8-PC). This is
// a copy/load path, not a tensor primitive: CPU code may copy and serve, and
// the table itself never enters GPU allocation — only decoded touched rows
// are uploaded, by the caller. Per-head tensor offsets come from the
// container adapter (the refract Q4 directory parser lives in the serving
// layer, not here).
//
// Container semantics mirrored from refract (rfrt_io.zig, qwen4_config.zig):
//   - per head h: u8 weight row [head_vocab, head_dim], bf16 scales and
//     biases [head_vocab, head_dim/64], all little-endian,
//   - dequant is f32 fma(w, s, b), matching refract's mulAdd (@floatFromInt
//     of the u8 byte, zero-extend),
//   - mmap with MADV_RANDOM so random row reads do not fault neighbors.
//
// Row hashing (splitmix64 multipliers, prime head vocabs, eos-seeded
// history shift) lives in engram_hash.h (mlx::core::omarchy::EngramHashSpec);
// this table consumes its head_vocab_sizes as the per-head row bounds.

namespace mlx::core::omarchy::engram {

constexpr uint32_t kAffineGroupSize = 64;

struct EngramHeadOffsets {
  uint64_t weight; // u8 [head_vocab, head_dim]
  uint64_t scales; // bf16 LE [head_vocab, head_dim/64]
  uint64_t biases; // bf16 LE [head_vocab, head_dim/64]
};

// Read-only mmap view over one table zone. Throws std::runtime_error with
// the "[omarchy] engram" prefix on bad inputs, matching the backend error
// contract. A load or decode is a host copy event: it must never move the
// GPU dispatch counters; trace.engram_* carries the receipt instead.
class EngramTable {
 public:
  EngramTable() = default;
  EngramTable(const EngramTable&) = delete;
  EngramTable& operator=(const EngramTable&) = delete;
  EngramTable(EngramTable&& o) noexcept { steal(o); }
  EngramTable& operator=(EngramTable&& o) noexcept {
    if (this != &o) {
      release();
      steal(o);
    }
    return *this;
  }
  ~EngramTable() { release(); }

  static EngramTable open(const std::string& path,
                          uint32_t head_dim,
                          const std::vector<EngramHeadOffsets>& offsets,
                          const std::vector<uint64_t>& head_vocab_sizes) {
    if (head_dim == 0 || head_dim % kAffineGroupSize != 0)
      throw std::runtime_error("[omarchy] engram head_dim must be a positive multiple of 64");
    if (offsets.empty() || offsets.size() != head_vocab_sizes.size())
      throw std::runtime_error("[omarchy] engram offsets/vocab sizes mismatch");

    const uint64_t groups = head_dim / kAffineGroupSize;
    uint64_t min_off = ~0ULL;
    uint64_t max_end = 0;
    for (size_t h = 0; h < offsets.size(); ++h) {
      if ((offsets[h].scales & 1) || (offsets[h].biases & 1))
        throw std::runtime_error("[omarchy] engram scales/biases offset misaligned");
      const uint64_t wbytes = head_vocab_sizes[h] * head_dim;
      const uint64_t sbytes = head_vocab_sizes[h] * groups * 2;
      min_off = std::min(min_off, std::min(offsets[h].weight, std::min(offsets[h].scales, offsets[h].biases)));
      max_end = std::max(max_end, std::max(offsets[h].weight + wbytes,
                                           std::max(offsets[h].scales + sbytes, offsets[h].biases + sbytes)));
    }
    struct stat st{};
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0)
      throw std::runtime_error("[omarchy] engram open failed: " + path);
    if (::fstat(fd, &st) != 0 || uint64_t(st.st_size) < max_end) {
      ::close(fd);
      throw std::runtime_error("[omarchy] engram offsets exceed file size: " + path);
    }

    const long page = ::sysconf(_SC_PAGESIZE);
    if (page <= 0) {
      ::close(fd);
      throw std::runtime_error("[omarchy] engram mmap: sysconf(_SC_PAGESIZE) failed: " + path);
    }
    const uint64_t base = min_off & ~(uint64_t(page) - 1);
    const size_t len = size_t(max_end - base);
    void* raw = ::mmap(nullptr, len, PROT_READ, MAP_SHARED, fd, off_t(base));
    if (raw == MAP_FAILED) {
      ::close(fd);
      throw std::runtime_error("[omarchy] engram mmap failed: " + path);
    }
    // Random row access: keep the kernel from faulting neighbor pages.
    if (::madvise(raw, len, MADV_RANDOM) != 0 && omarchy::env_str("MLX_OMARCHY_DEBUG")) {
      std::fprintf(stderr, "[omarchy] engram madvise(MADV_RANDOM) failed on %s: %s\n",
                   path.c_str(), std::strerror(errno));
    }

    EngramTable t;
    t.map_ = static_cast<const uint8_t*>(raw);
    t.base_ = base;
    t.len_ = len;
    t.fd_ = fd;
    t.head_dim_ = head_dim;
    t.groups_ = uint32_t(groups);
    t.rel_.reserve(offsets.size());
    for (const auto& off : offsets)
      t.rel_.push_back(EngramHeadOffsets{off.weight - base, off.scales - base, off.biases - base});
    t.vocabs_ = head_vocab_sizes;
    trace::counters().engram_table_loads.fetch_add(1, std::memory_order_relaxed);
    return t;
  }

  uint32_t head_dim() const { return head_dim_; }
  uint32_t groups_per_row() const { return groups_; }
  size_t head_count() const { return rel_.size(); }
  uint64_t head_vocab_size(uint32_t head) const { return vocabs_.at(head); }

  // Decodes one row of one head into dst (head_dim f32 values):
  // dst[g*64+j] = fma(float(w), scale[g], bias[g]). Host oracle: refract's
  // mulAdd(W, S, B) on the same bytes.
  void decode_row(uint32_t head, uint64_t row, float* dst) const {
    if (head >= rel_.size())
      throw std::runtime_error("[omarchy] engram head out of range");
    if (row >= vocabs_[head])
      throw std::runtime_error("[omarchy] engram row out of range");
    const uint8_t* w = map_ + rel_[head].weight + row * head_dim_;
    const uint8_t* s = map_ + rel_[head].scales + row * groups_ * 2;
    const uint8_t* b = map_ + rel_[head].biases + row * groups_ * 2;
    for (uint32_t g = 0; g < groups_; ++g) {
      uint16_t su, bu;
      std::memcpy(&su, s + g * 2, 2);
      std::memcpy(&bu, b + g * 2, 2);
      const float sv = bf16_widen(su);
      const float bv = bf16_widen(bu);
      const uint32_t base = g * kAffineGroupSize;
      for (uint32_t j = 0; j < kAffineGroupSize; ++j)
        dst[base + j] = std::fma(float(w[base + j]), sv, bv);
    }
    trace::counters().engram_rows_decoded.fetch_add(1, std::memory_order_relaxed);
    trace::counters().engram_row_bytes_decoded.fetch_add(uint64_t(head_dim_) * 4, std::memory_order_relaxed);
  }

 private:
  void steal(EngramTable& o) noexcept {
    map_ = o.map_;
    base_ = o.base_;
    len_ = o.len_;
    fd_ = o.fd_;
    head_dim_ = o.head_dim_;
    groups_ = o.groups_;
    rel_ = std::move(o.rel_);
    vocabs_ = std::move(o.vocabs_);
    o.map_ = nullptr;
    o.fd_ = -1;
  }
  void release() noexcept {
    if (map_) {
      ::munmap(const_cast<uint8_t*>(map_), len_);
      map_ = nullptr;
    }
    if (fd_ >= 0) {
      ::close(fd_);
      fd_ = -1;
    }
  }

  const uint8_t* map_ = nullptr;
  uint64_t base_ = 0;
  size_t len_ = 0;
  int fd_ = -1;
  uint32_t head_dim_ = 0;
  uint32_t groups_ = 0;
  std::vector<EngramHeadOffsets> rel_;
  std::vector<uint64_t> vocabs_;
};

} // namespace mlx::core::omarchy::engram
