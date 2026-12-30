// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT
//
// EngramHashSpec row-hash + PLE row dequant parity (D5): the C++ twin must
// reproduce the Python reference (engram_hash_ref.py) bit-exact on the
// fixtures embedded below. Fixtures were generated once by the reference:
//   init(vocab_size=101, ngram_size=4, ngram_heads=6, heads_per_ngram=2,
//        ple_seed=0x1234, layer_index=1, ngram_vocab_size_base=0)
//   hash_step(prev=[7,13,29], cur=41, eos=0)
//   dequant w[i]=(i*37+11)%255 (u8, refract @floatFromInt(Vec8U8)),
//   scales=[0x3b04,0x3c3d], biases=[0x3b0b,0xbbe5]

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"

#include <cstdint>
#include <stdexcept>
#include <vector>

#include "engram_hash.h"

namespace {

using mlx::core::omarchy::EngramHashSpec;

constexpr uint64_t kExpectedMults[4] = {
    0xaa6117424c641fULL, 0xc651df82364a9dULL,
    0x108686c64242a0bULL, 0x135e352e7039615ULL,
};
constexpr size_t kExpectedHvoc[6] = {17, 19, 23, 29, 31, 37};
constexpr size_t kExpectedRows[6] = {15, 0, 0, 20, 12, 22};

constexpr uint32_t kExpectedOutBits[128] = {
    0x3cc6e000, 0x3dca5800, 0x3e317c00, 0x3e7dcc00, 0x3ea50e00, 0x3ecb3600,
    0x3ef15e00, 0x3d047000, 0x3ddad800, 0x3e39bc00, 0x3e830600, 0x3ea92e00,
    0x3ecf5600, 0x3ef57e00, 0x3d257000, 0x3deb5800, 0x3e41fc00, 0x3e872600,
    0x3ead4e00, 0x3ed37600, 0x3ef99e00, 0x3d467000, 0x3dfbd800, 0x3e4a3c00,
    0x3e8b4600, 0x3eb16e00, 0x3ed79600, 0x3efdbe00, 0x3d677000, 0x3e062c00,
    0x3e527c00, 0x3e8f6600, 0x3eb58e00, 0x3edbb600, 0x3f00ef00, 0x3d843800,
    0x3e0e6c00, 0x3e5abc00, 0x3e938600, 0x3eb9ae00, 0x3edfd600, 0x3f02ff00,
    0x3d94b800, 0x3e16ac00, 0x3e62fc00, 0x3e97a600, 0x3ebdce00, 0x3ee3f600,
    0x3bc98000, 0x3da53800, 0x3e1eec00, 0x3e6b3c00, 0x3e9bc600, 0x3ec1ee00,
    0x3ee81600, 0x3c68c000, 0x3db5b800, 0x3e272c00, 0x3e737c00, 0x3e9fe600,
    0x3ec60e00, 0x3eec3600, 0x3cb66000, 0x3dc63800, 0x3f764600, 0x3fb1c500,
    0x3fe86700, 0x400f8480, 0x402ad580, 0x3e1e3800, 0x3f14d200, 0x3f810b00,
    0x3fb7ad00, 0x3fee4f00, 0x40127880, 0x402dc980, 0x3e4d7800, 0x3f20a200,
    0x3f86f300, 0x3fbd9500, 0x3ff43700, 0x40156c80, 0x4030bd80, 0x3e7cb800,
    0x3f2c7200, 0x3f8cdb00, 0x3fc37d00, 0x3ffa1f00, 0x40186080, 0x4033b180,
    0x3e95fc00, 0x3f384200, 0x3f92c300, 0x3fc96500, 0x40000380, 0x401b5480,
    0x4036a580, 0x3ead9c00, 0x3f441200, 0x3f98ab00, 0x3fcf4d00, 0x4002f780,
    0x401e4880, 0x40399980, 0x3ec53c00, 0x3f4fe200, 0x3f9e9300, 0x3fd53500,
    0x4005eb80, 0x40213c80, 0x3b950000, 0x3edcdc00, 0x3f5bb200, 0x3fa47b00,
    0x3fdb1d00, 0x4008df80, 0x40243080, 0x3d4fa000, 0x3ef47c00, 0x3f678200,
    0x3faa6300, 0x3fe10500, 0x400bd380, 0x40272480, 0x3dc65000, 0x3f060e00,
    0x3f735200, 0x3fb04b00,
};

uint32_t bits_of(float x) {
  uint32_t out;
  std::memcpy(&out, &x, sizeof(out));
  return out;
}

TEST_CASE("engram hash: init reproduces the reference multiplier set and head vocab sizes") {
  EngramHashSpec spec;
  spec.init(101, 4, 6, 2, 0x1234ULL, 1, 0);
  CHECK(spec.multipliers.size() == 4);
  for (size_t i = 0; i < 4; ++i) CHECK(spec.multipliers[i] == kExpectedMults[i]);
  CHECK(spec.head_vocab_sizes.size() == 6);
  for (size_t i = 0; i < 6; ++i) {
    CHECK(spec.head_vocab_sizes[i] == kExpectedHvoc[i]);
  }
}

TEST_CASE("engram hash: init rejects ngram_size<2 and head-count drift") {
  EngramHashSpec spec;
  CHECK_THROWS_AS(spec.init(101, 1, 0, 4, 0x1234ULL, 1, 0),
                  std::invalid_argument);
  CHECK_THROWS_AS(spec.init(101, 4, 8, 2, 0x1234ULL, 1, 0),
                  std::invalid_argument);
}

TEST_CASE("engram hash: hash_step rejects an undersized out_rows buffer") {
  EngramHashSpec spec;
  spec.init(101, 4, 6, 2, 0x1234ULL, 1, 0);
  std::vector<uint64_t> rows(5, 0);
  CHECK_THROWS_AS(spec.hash_step({7, 13, 29}, 41, 0, rows), std::invalid_argument);
}

TEST_CASE("engram hash: hash_step reproduces the reference row hashes") {
  EngramHashSpec spec;
  spec.init(101, 4, 6, 2, 0x1234ULL, 1, 0);
  const std::vector<uint32_t> prev = {7, 13, 29};
  std::vector<uint64_t> rows(6, 0);
  spec.hash_step(prev, 41, 0, rows);
  for (size_t i = 0; i < 6; ++i) CHECK(rows[i] == kExpectedRows[i]);
}

// Hy4.1-Flash (tencent/Hy4.1-flash, hy_v4_flash): the released config.json's
// engram_layer_head_vocab_sizes are EngramHashSpec::init's nth_prime_after
// chain verbatim — 16 heads ((3-1)*8) per engram layer, ordinal-indexed from
// engram_vocab_size base 10312000, ple_seed 0, one-based layer ids
// {2,12,22,32}. This pins the spec the table consumer must be built with.
constexpr uint64_t kHy4HeadVocabs[4][16] = {
    {
        10312007, 10312021, 10312039, 10312069, 10312091, 10312121, 10312123,
        10312147, 10312177, 10312187, 10312207, 10312213, 10312229, 10312241,
        10312249, 10312259,
    },
    {
        10312277, 10312283, 10312301, 10312343, 10312373, 10312397, 10312409,
        10312453, 10312457, 10312483, 10312507, 10312513, 10312531, 10312543,
        10312567, 10312571,
    },
    {
        10312613, 10312619, 10312633, 10312657, 10312681, 10312699, 10312723,
        10312747, 10312759, 10312789, 10312811, 10312823, 10312867, 10312873,
        10312889, 10312903,
    },
    {
        10312909, 10312919, 10312927, 10312957, 10312979, 10313011, 10313021,
        10313057, 10313063, 10313117, 10313123, 10313129, 10313161, 10313179,
        10313189, 10313201,
    },
};

TEST_CASE("engram hash: init reproduces the Hy4.1-flash released engram vocab tables") {
  for (size_t ordinal = 0; ordinal < 4; ++ordinal) {
    EngramHashSpec spec;
    spec.init(120832, 3, 16, 8, 0, ordinal, 10312000);
    CAPTURE(ordinal);
    CHECK(spec.head_vocab_sizes.size() == 16);
    for (size_t h = 0; h < 16; ++h) {
      CHECK(spec.head_vocab_sizes[h] == kHy4HeadVocabs[ordinal][h]);
    }
  }
}

TEST_CASE("engram hash: dequant_ple_row reproduces the reference output bits bit-exact") {
  std::vector<uint8_t> w(128);
  for (size_t i = 0; i < 128; ++i) {
    w[i] = static_cast<uint8_t>((i * 37 + 11) % 255);
  }
  const uint16_t scales[2] = {0x3b04, 0x3c3d};
  const uint16_t biases[2] = {0x3b0b, 0xbbe5};
  std::vector<float> dst(128, 0.0f);
  mlx::core::omarchy::dequant_ple_row(w.data(), scales, biases, 2, dst.data());
  for (size_t i = 0; i < 128; ++i) CHECK(bits_of(dst[i]) == kExpectedOutBits[i]);
}

} // namespace