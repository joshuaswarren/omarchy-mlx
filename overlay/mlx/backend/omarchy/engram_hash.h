// HINT8-PC lane port: PLE/Engram row-hash spec + CPU-mmap table (zero GPU bytes).
// Transcribed bit-exact from refract qwen4_config.zig (splitmix64/isPrime/
// nthPrimeAfter/init/hashStep) and rfrt_io.zig (row dequant, host_mmap zone).
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>
#include "mlx/dtype.h"

namespace mlx { namespace core { namespace omarchy {

inline uint64_t splitmix64(uint64_t v) {
  v += 0x9E3779B97F4A7C15ULL;
  v = (v ^ (v >> 30)) * 0xBF58476D1CE4E5B9ULL;
  v = (v ^ (v >> 27)) * 0x94D049BB133111EBULL;
  return v ^ (v >> 31);
}

inline bool is_prime(uint64_t v) {
  if (v < 2) return false;
  if (v == 2) return true;
  if (v % 2 == 0) return false;
  for (uint64_t d = 3; d * d <= v; d += 2) if (v % d == 0) return false;
  return true;
}

inline uint64_t nth_prime_after(uint64_t start, size_t count) {
  uint64_t p = start;
  for (size_t remaining = count; remaining > 0; --remaining) {
    ++p;
    while (!is_prime(p)) ++p;
  }
  return p;
}

// PLE row-hash spec: per-layer multiplier set + per-head vocab sizes.
struct EngramHashSpec {
  size_t ngram_size = 0;
  size_t ngram_heads = 0;
  size_t heads_per_ngram = 0;
  std::vector<uint64_t> multipliers;
  std::vector<uint64_t> head_vocab_sizes;

  // Upstream contract (refract qwen4_config.zig): n_heads = (ngram_size-1) *
  // heads_per_ngram; NgramHash rejects ngram_size < 2.
  void init(size_t vocab_size, size_t ngram_size_, size_t ngram_heads_,
            size_t heads_per_ngram_, uint64_t ple_seed, size_t layer_index,
            size_t ngram_vocab_size_base) {
    if (ngram_size_ < 2 ||
        ngram_heads_ != (ngram_size_ - 1) * heads_per_ngram_) {
      throw std::invalid_argument(
          "EngramHashSpec: need ngram_size >= 2 and ngram_heads == "
          "(ngram_size-1)*heads_per_ngram");
    }
    const uint64_t k_ple_layer_prime = 10007ULL;
    ngram_size = ngram_size_;
    ngram_heads = ngram_heads_;
    this->heads_per_ngram = heads_per_ngram_;
    const uint64_t max_i64 = (1ULL << 63) - 1;
    uint64_t half = max_i64 / std::max<size_t>(1, vocab_size);
    half = std::max<uint64_t>(1, half / 2);
    const uint64_t layer_seed = ple_seed + k_ple_layer_prime * layer_index;
    multipliers.resize(ngram_size);
    for (size_t i = 0; i < ngram_size; ++i) {
      const uint64_t h = splitmix64(layer_seed + 0x9E3779B97F4A7C15ULL * (i + 1));
      multipliers[i] = 2 * (h % half) + 1;
    }
    head_vocab_sizes.clear();
    uint64_t p = ngram_vocab_size_base > 0 ? ngram_vocab_size_base - 1 : 0;
    const size_t skip = layer_index * ngram_heads;
    if (skip > 0) p = nth_prime_after(p, skip);
    for (size_t h = 0; h < ngram_heads; ++h) {
      p = nth_prime_after(p, 1);
      head_vocab_sizes.push_back(p);
    }
  }

  // prev: running ngram_size-1 token ids; cur: current token;
  // out_rows: (ngram_size-1)*heads_per_ngram rows.
  void hash_step(const std::vector<uint32_t>& prev, uint32_t cur, uint32_t eos,
                 std::vector<uint64_t>& out_rows) const {
    if (out_rows.size() < ngram_heads) {
      throw std::invalid_argument("EngramHashSpec::hash_step: out_rows smaller than ngram_heads");
    }
    std::vector<uint32_t> shifted(ngram_size, 0);
    shifted[0] = cur;
    shifted[1] = prev[ngram_size - 2];
    for (size_t s = 2; s < ngram_size; ++s) {
      const uint32_t older = prev[ngram_size - 1 - s];
      shifted[s] = (shifted[s - 1] == eos) ? eos : older;
    }
    uint64_t mixed = shifted[0];
    mixed *= multipliers[0];
    for (size_t order = 1; order < ngram_size; ++order) {
      mixed ^= shifted[order] * multipliers[order];
      const size_t lo = (order - 1) * heads_per_ngram;
      for (size_t j = 0; j < heads_per_ngram; ++j) {
        out_rows[lo + j] = mixed % head_vocab_sizes[lo + j];
      }
    }
  }
};

// bf16 bits widen to f32 exactly by << 16 (same idiom as the shader-side
// bf16_load); bit-cast, no value conversion.
inline float bf16_widen(uint16_t bits) {
  const uint32_t wide = uint32_t(bits) << 16;
  float out;
  std::memcpy(&out, &wide, sizeof(out));
  return out;
}

// Dequant one PLE row: per group of 64, dst = w * scale + bias (u8 weights,
// bf16 scales/biases, little-endian). Same contract as refract
// dequantizeTokenRows.
inline void dequant_ple_row(const uint8_t* w, const uint16_t* scales,
                            const uint16_t* biases, size_t groups, float* dst) {
  for (size_t g = 0; g < groups; ++g) {
    const float s = bf16_widen(scales[g]);
    const float b = bf16_widen(biases[g]);
    for (size_t e = 0; e < 64; ++e) {
      dst[g * 64 + e] = float(w[g * 64 + e]) * s + b;
    }
  }
}

}}} // namespace mlx::core::omarchy
