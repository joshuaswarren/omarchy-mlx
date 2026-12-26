// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT
//
// HINT8-PC host-side pack parity (D1/D2): pack_hint8_pc must reproduce the
// canonical Python reference (hint8_pack_ref.py) byte-for-byte on a seeded
// fixture, and fwht256_in_place must match a naive O(n^2) Walsh-Hadamard
// oracle within a pinned ULP bound (butterfly vs sequential sum order).
//
// Fixture i8 bytes were generated once by overlay/tests/omarchy/hint8_pack_ref.py
// (seed 0x52454652, rows 3, cols 512, src f(i,j)=0.01*((i*7+j*13)%199)-1.0)
// and embedded below as hex literals.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"

#include <cfenv>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "hint8_pack.h"

namespace {


constexpr uint32_t kRows = 3u;
constexpr uint32_t kCols = 512u;
constexpr uint32_t kSeed = 0x52454652u;

const char *const kExpectedHex[] = {
    "e80024ef039ffb39f4ee13d3121d920f1f20fe2441072ac7ddcbf4e2e61fd7d6fcf233020c1a2a09edfbd406ec32d01deb1cec3ff621f40138063ae5320a02d4f626ea04f9eb3817cbbfbc1107f327cee8072bdf201323f162e4deff3cf2404215062f01f831bbfd4cbfde254617f9d4e7ed81fb233124f55213441cefd30c1811259efefaf138e9cecc0007c73f2b075518d9d130b8ebf0eeea2d00ff2e16fa0c091109fbd7cc09381eef0e5313f612201726d9f5fff5f5f9eddce33c0b033229f3faca25dea819f5a65316ec3212f7e11871ea02f4ebee440d1b0b3e0a120826fd06ce11e0fb46f421d11304e74b2724111e0642363cebf5191618da0ab50ff04757fcdeed2d103302df17025e163ac2dad817d5205817f3f011c3e4cf1b21d516d5e91c1809f4242be22f2a17f71102294b002037fdd7f4180f1ebb343a36",
    "e8f5ad1d1ed322da21fd56e7cc1c21dd42dd15e0204116e1eb04f2e30fe45813ec5ef0120529c4c7d601e0130cbabf092ff4fb36dcde19e20c01e0c925f93d241dea1de70400e612efecf10cc5f16b04e6cff6dfbbe925f3afd5d102c5110e152d08f30a4be1fe3ee3f9050c420d2fe3c4f51703d92130142725f0f5ebe668f1ece94ed00fee26dcf209e41505c62dfddb0902b223f009291df0d3e7132a22befbe4b02e04c40fe00336034c2530ca0e01e7c8c70cc0411110d05f11f9f2c6dee6f714e0fbceed28f6ea31f52af99b0e0e0eef192cf954bdf8eef4ece41ec3fbe9de283213293817e6f7f7e8fb35b4f8170bdb2d0330060f152137ee10e906d60819db1ad0dd2324cbe6c5f024f144d3f4fb0cec28fe13c93ce0fc003c17396226361a0fea40d3e644a9e4043df8faeffaddba080e3731e23306161c0ad2f315",
    "3021a7dcf70f52eabfeaee11bd101917311ae2f731d810e9feda35f10917e5ef08eaf20400aef206434df8023f1fe42117f3fcdaf820d6fbeffc11ee41fc101e4dd817ef1ce3ae11cdba3f08f840fce700364704faf5e6e730012cd625fb17201b0204d102dfff01de0ee62415f9395522151a02fb373ae90929090e09facd1f075d66f3f2f809103c0f010f07584803d5d2fd33f5de5b2213ee20d7d8dd181ef8f9e9dd090608d7fa3403320ffd0aff121032232115ebc713121debd01b1419e9f2c210f1e81cc2172533e7cf1df7ce2ff0f400fc3b01d2ebe203f7f5b6382dcd7f1e22da3ad3ede108e32a0abbccff3a27f83201df13d425fad5f911111d3b1f1552df18ee02f41ffaed0bd2145af5f2dd1bdfc4ea14fed6bde92fdbe22a120a09031d0edb1a23f7f228ea34f71cd1f4ea12e1e2201fe72927e003feb446f4",
    "ee0c19e502fa03c4e2180aeddecc19eeecd006d6ffd1f735f512cdfb040e06c802ffc63111b913e0f5451e60df53db1d0cf6d5f10ac50d4031f84f1d0a06c5c0f9d3ffd60dbaf624ef0f09fd1e00d319293b080927e072c2d606d90ee6f5aff5edcd3d2d1402230ef51d11cfdd49a8202e17cc18f63d431720f422ecf900f1ec13f7031abbf40afadcefbd1b1bf640da08e51acb3f020ff805ce00f84e372165f0332306153edcb13eb2dd0f5803f20f14e1ac2f26194fc323f1163aeae4e0e93d19cef2fc271902aefc03f3b2fd13ff2c05dfdf0efa0de806ac3c0c2e2eecebece1d83b31b6fdfd3e3ae6ee3d27f909e51aebdff209cae6fbf241006af4f4183ff31fe721fdb125c8bc19f10c0b10ed17431f05c5dbd5e53e213be92bf43a011c220be8d9f30cf80ff5dd0fece038651d25efe4ee253710172639ed0e14d43c",
    "1f5e73d7d1f008f01b0cdf092f5f2f00f3d5223515db3721130b00d3d7f83c1fe6c9d7f0f716f8e7f244132a07d11eee021b55191629f8f423fd2f1cdf062511e610e016f40bf8c3432017e2ee2221c956f0d0fed63ddbcdc5df03d70db04207db7f2e15ef31ed22c610f459f8c4d2f52bf90523f4ed32bf0f03c40600e7134a25221ae41feafcf720f609e9d81845d3c9f722dae70b17f819beec31dbe22912f9fb1334f6cf28fce7ea1ed61cf00dfcfffe22eff7f035fb201ded10eede6207ee0e1be54cf502c6013b10e4b1ed19eee9c4e9b1fcce1816ef15d0fd0705c7caf82bd43bfda32bec08192b70ea70e731f7e1cc29f8b0fd3426ea6ce7fbf9cdcc",
};

std::vector<int8_t> parse_hex(const std::string &hex) {
  std::vector<int8_t> out;
  out.reserve(hex.size() / 2);
  auto nib = [](char c) -> int {
    if (c >= '0' && c <= '9') return c - '0';
    return c - 'a' + 10;
  };
  for (size_t i = 0; i + 1 < hex.size(); i += 2) {
    out.push_back(static_cast<int8_t>((nib(hex[i]) << 4) | nib(hex[i + 1])));
  }
  return out;
}

uint32_t f32_bits(float x) {
  uint32_t bits;
  std::memcpy(&bits, &x, sizeof(bits));
  return bits;
}

TEST_CASE("hint8 pack: D1 i8 bytes and scale bits match the Python reference") {
  std::string hex;
  for (const char *chunk : kExpectedHex) hex += chunk;
  const auto expected = parse_hex(hex);
  CHECK(expected.size() == kRows * kCols);

  std::vector<float> src(kRows * kCols);
  for (uint32_t i = 0; i < kRows; i++) {
    for (uint32_t j = 0; j < kCols; j++) {
      src[i * kCols + j] = static_cast<float>(0.01 * static_cast<double>((i * 7u + j * 13u) % 199u) - 1.0);
    }
  }

  std::vector<int8_t> got_i8;
  std::vector<float> got_scales;
  mlx::core::omarchy::pack_hint8_pc(src.data(), kRows, kCols, kSeed, got_i8, got_scales);

  CHECK(got_i8.size() == expected.size());
  bool bytes_equal = got_i8.size() == expected.size();
  for (size_t i = 0; bytes_equal && i < expected.size(); i++) {
    bytes_equal = got_i8[i] == expected[i];
  }
  CHECK(bytes_equal);

  const uint32_t expected_scale_bits[3] = {0x3c6e42ecu, 0x3c7e2541u, 0x3c6b99c3u};
  for (uint32_t r = 0; r < kRows; r++) {
    CHECK(f32_bits(got_scales[r]) == expected_scale_bits[r]);
  }
}

TEST_CASE("hint8 pack: D2 fwht256 matches the naive scalar oracle within 12 ULP") {
  // Deterministic pseudo-random input (LCG), same across runs.
  uint32_t state = 0x12345678u;
  auto next = [&state]() {
    state = state * 1664525u + 1013904223u;
    return state;
  };
  std::vector<float> x(256);
  for (float &v : x) v = static_cast<float>(static_cast<int32_t>(next()) % 2001) / 1000.0f - 1.0f;

  std::vector<float> got = x;
  mlx::core::omarchy::fwht256_in_place(got.data());

  // Naive oracle: y[i] = 0.0625 * sum_j x[j] * (-1)^popcount(i&j), sequential
  // (canonical scale, quant.zig:406).
  std::vector<float> ref(256, 0.0f);
  for (uint32_t i = 0; i < 256; i++) {
    float acc = 0.0f;
    for (uint32_t j = 0; j < 256; j++) {
      const float sign = (__builtin_parity(i & j) == 0) ? 1.0f : -1.0f;
      acc += x[j] * sign;
    }
    ref[i] = acc * 0.0625f;
  }

  // Bound: butterfly vs sequential sum order. Rounding error per addition is
  // <= half-ulp of the running sum, and running sums exceed the final value
  // where terms cancel, so a pure value-relative bound collapses at
  // near-zero outputs. Measured on this exact fixture: max diff 4.77e-6
  // (40 ulp of 1.0) at |ref|=15.8, and max diff/(ulp*(|ref|+1)) = 8.52.
  // Pin at 12 with margin; do not lower below measured.
  const float ulp = 1.1920929e-7f; // 2^-23
  for (uint32_t i = 0; i < 256; i++) {
    const float diff = std::fabs(got[i] - ref[i]);
    CHECK(diff <= 12.0f * ulp * (std::fabs(ref[i]) + 1.0f));
  }
}

TEST_CASE("hint8 pack: D8 Inkling-2-Mini hidden-2304 parity and 1152-col contract") {
  // Inkling-2-Mini (ddalcu/Inkling-2-Mini-MLX-8bit) hidden_size 2304 = 9
  // HINT8 blocks; its MoE down-proj is 1152 cols = 4.5 blocks, which
  // validateHint8Dims rejects (error.InvalidShape) and pack_hint8_pc must
  // refuse, not overflow. Fixture bytes generated once by hint8_pack_ref.py
  // (seed 0x52454652, rows 1, cols 2304, src f(0,j)=0.01*((j*13)%199)-1.0).
  constexpr uint32_t kRows8 = 1u;
  constexpr uint32_t kCols8 = 2304u;
  const char *const kInklingHex[] = {
    "eb0020f003a9fb34f5f011d8101a9d0d1c1cff203b0725cde1d1f5e5e91cdbdafcf42e020b182608effbd805ee2dd51aed19ee39f71ef601320534e82d0902d8"
    "f722ec04f9ed3315d0c5c20f06f523d3ea0726e21d111ff258e7e1ff36f33a3c13052a01f82cc2fe44c6e1213f14fad9eaef8efc202c21f64a113d19f0d80b16"
    "0f21a7fefaf233ecd3d10006cc3927064d16ddd52bbfedf1f0ec2800ff2913fa0b080f09fbdbd108331bf10d4a11f7101d1522dcf6fff6f7faefdfe6360a032d"
    "25f5facf21e1b016f6af4b14ee2d10f8e41666ec02f5edf03d0b180a3809100822fd05d30fe3fb3ff51dd61104ea4323210f1b063b3136edf6171415de09bc0e"
    "f2404efde1ef280e2e02e31502551435c8dedc15d91c5014f4f20fc9e7d3181dda14d9eb191608f52027e52a2614f80f022543001c31fddbf5150d1bc22f3530"
    "ebf6b51b1bd81ede1dfd4eead11a1ee03be013e41d3b14e4ed03f3e60de74f11ee55f2100425cacdda01e4110bc1c5082bf5fc31dfe217e50b01e3ce21fa3720"
    "1aec1ae90300e810f1eef20bcbf26104e9d4f7e3c2eb22f4b7d9d602cb0f0c132807f40944e4fe38e6fa050b3c0c2ae6caf61502dd1d2b122321f1f6ede95ef3"
    "eeeb46d50def23e0f309e71305cc28fddf0802b920f208251af1d8ea11251fc5fbe6b82904ca0ee303310345212bcf0d01e9cdcd0bc63b100ed5560ff9f3cce1"
    "15f6d1d1bbf116d3fb2002cfd4032021e6e10404d114ef1007a6e111061a1b14f8ebd4ef121db1280dee02f04cdefc13e0fc25171741c2f21dc9e6bad110d900"
    "e40a16ccff1df6d0f9022c26c0161ee6da222802efd8b6090ff8342beaf7fbeae1034febfd07f60be5192e0d22372429f3b01feb0dfa2ee5f8d31b0e69a32dd1"
    "1d3efcedfbdaf9ec1f1e032adcbf15190cd8e7f8092dec0420f9eecc234c0ffad7202e251bcfe01921f11c2326e30221393601e8c3310e3cf1e3e7222ceebfd5"
    "30fa041919dad4ecfc130b2b1cf9fe253e13f8fbec2fbae60e1322e4400bcf36cdf5c6e214f3d9d4dc1619d5f9d5c7e4ce41004101f0f5f6f40deb28eef02524"
    "020610e6ebd410471f4127cd3bf9d2251c251206faf9fbfb0dd6e11ae418150ec9ccf916e6ec35409a1d3beff93c23fd0bd324f50814e81affe417ff630ae214"
    "271136d3fdc624b8a31fda11d504e204ff341ce1020b0af0d21dced714f7464145f30804d9dc3f023608c6e6f9e90df133d839f3d63f1a290fda08f913fef1db"
    "b7fef028dbf838eb05eedf140dfdd5ba09101913fd1f02e115e3feecfaf0181f33e7d10416f5e2f828253b2837250ab8f62c14e4d0c813e80847fc28190128ef"
    "36d70ae60e4c3004e8b4d710f309e136080a0a04eed5afcd17ec13364e03231af60fe626cd1903f8faeb1e0ef006042a06d90eefea151ffcec1cf21b3ae70df6"
    "44e903d7d7031319f115053f16cd3f25201f160c00ad20e7fef0e0d40520da03e3fec5fb07efcc0e0a0308c526c018f32010bf222a0ec2efdc190732e5f9e4f9"
    "15e3fd1adb0207faee34e4d1f6d9edeae32b08e93035d1251f00fd0ee1c5d2a806f9d809f108d70efad20ed9b446ebb6f618befa320de6fc20f2d41be3f81621"
    "1804251817e92536f1ef29182a0eece90b35f734cbe511fc2ae522132d1fddd507fe1ce6e3000bea02d1e40ddff8e7d70d10d72ef8ccb22ae648ceef25320f11"
    "e314d3e0dd0701e2dbf31befeafaf2340b05e0d50eeeecf51e2ffb38e1281216cc4ce3a02aa00dddf7f9c91a1604b51dd33542591aeddaf319dfa2e6f819e620"
    "cc3c35d1fb28e0eedb36031bbf0f21942b3642290efe25001ee9002a0c43140505e446fd1d0620fb25d60df4d1ba3a0329de0817ee05eccf3533d6e0f0d827b9"
    "e712d6e127ff2b1afb0cf5191d3f00b6dbcd1521012917fa057cf7304fd4f301f71af715161ee7eaf8e4f3e00d3aad04282e19ea14f325c42c08d83ff0f6e6f9"
    "fc211e37dd1727ab040b1fc20efef5f8d8ebdc110215163ff9051f3dec35e7091ce40df903fb1624ecea19f1f701d2eb0330f909f0eb20dc17f8e243d40cd915"
    "ddd70b141809e5e9efd9f5ee37ee0426e006d717e6df0ddd81cddb05f5d9ec0a320705f31b43bd0cda0cd6290137dbe707fcdc2de1d20003101e03f6e90f0eb8"
    "c0fb01d9c61145e503ec1d07f2382635f2f305006b1cfa0ee9face3b47dd2a1f1bc017eb012edfc921e7e2fbf2fc1ce40beceb0bf215fefd99271722f8de1543"
    "031619cbf2dae20e2aeb13dd18cdec18420d01e7e8dfd005430be19e08121d1eedf6fd16e03b4b37d3c010f1f31d2cee10213bd70ff5f4b5d1fdfb12b6eef2eb"
    "07fbefc2d1f4f9ba3c27e53716f70011ef1b282027f5f19fa5ddfc0e1ffc02c1022bf80efff40df20d30fb3e2128e319ffef20984b02d0ec1ee0fb0aef231502"
    "e24d061e10d2de1a1d31202738f1ec2cd2151226cfeded27de0df8201104fc1303e105152a0ed6f0fb04e9000cdbf9f92ce31cf63f05fb03e008f01b16fefd40"
    "03292cf0bdfe1b23e9021bcde8dce00d34dccb0418f52f18cbfb21e91b3cef0fe62fe71bfef0f6f52bcaf703ca080e4a11d20f170adf21eee6f923f10e1ffa09"
    "072cf8405de1ce0fd2132cedf9dbf4fcd7fdff561b330451271162342fe1ff8fd91df5250503fffaf3e1f50f1b1eec0711e405e7df14ef230e3adfe4e029f32a"
    "f9b9020bfbea121901f7cb2e44f8e123293aebe8ead92bf2e716413a15dcea2af444ecf74c1306dce6fa1423dbeed3271c1abb030a2008e8ddd404fbeaf905fa"
    "189aca08d8e613ecf9271e20d8374d2425ffcadb0c4b465c220bed06f401f0ecedf3dde1effcfdf41cedf62fc826f029e9f8010d0be110f6e542140d41f521ff"
    "ccd408de05d41b45d536e83ad9cfcbfa13daff08eb1ef0000b0833eef9f93612e13ef3d83716120100fae40fdffde206b5cef3134de110e7f8c1d5d609e8f1fb"
    "c9e9e935fe15e90a1d34fa11dffd4327f02ef2e6ea1fc132f0e0a436f9fdfbeb05265010da0b0f38132abe246303f419fedbe5ed27d6f5123616daee09f8fc21"
    "0211d82a88d31c07fbbc180412e73504f905fbfdf8107004e6f223033af3c614ccfdf71b20d2e10810370cf7ff3a2f02fefcd9fffbfe23ffffdbfef930ea3028"
    "00250c112bd614d8dc0d10d1cdf8215a1503fc01d6d5b525f81fedfee948e403ea3cfe233af6e91816f52629d901411d28dbdd0e4f2f03311af10c1c30defaf8",
  };
  std::string hex8;
  for (const char *chunk : kInklingHex) hex8 += chunk;
  const auto expected = parse_hex(hex8);
  REQUIRE(expected.size() == size_t(kRows8) * kCols8);

  std::vector<float> src(kRows8 * kCols8);
  for (uint32_t j = 0; j < kCols8; j++) {
    src[j] = static_cast<float>(0.01 * static_cast<double>((j * 13u) % 199u) - 1.0);
  }
  std::vector<int8_t> got_i8;
  std::vector<float> got_scales;
  mlx::core::omarchy::pack_hint8_pc(src.data(), kRows8, kCols8, kSeed, got_i8, got_scales);

  REQUIRE(got_i8.size() == expected.size());
  bool bytes_equal = true;
  for (size_t i = 0; bytes_equal && i < expected.size(); i++) {
    bytes_equal = got_i8[i] == expected[i];
  }
  CHECK(bytes_equal);
  CHECK(f32_bits(got_scales[0]) == 0x3c8445fdu);

  // Inkling's down-proj width and degenerate shapes raise the upstream
  // contract instead of writing past the rotation buffer.
  std::vector<int8_t> sink_i8;
  std::vector<float> sink_scales;
  std::vector<float> bad(size_t(2) * 1152);
  CHECK_THROWS_AS(mlx::core::omarchy::pack_hint8_pc(bad.data(), 2, 1152, kSeed,
                                                    sink_i8, sink_scales),
                  std::runtime_error);
  CHECK_THROWS_AS(mlx::core::omarchy::pack_hint8_pc(src.data(), 1, 0, kSeed,
                                                    sink_i8, sink_scales),
                  std::runtime_error);
}

TEST_CASE("hint8 pack: fwht256 radix-16 and rotate_hint8_block_forward are 0-ULP bit-exact") {
  auto ref_fwht256 = [](std::vector<float> &buf) {
    for (uint32_t half = 1; half < 256; half <<= 1) {
      for (uint32_t base = 0; base < 256; base += half << 1) {
        for (uint32_t j = 0; j < half; ++j) {
          float a = buf[base + j], b = buf[base + j + half];
          buf[base + j] = a + b;
          buf[base + j + half] = a - b;
        }
      }
    }
    for (uint32_t i = 0; i < 256; ++i) buf[i] *= 0.0625f;
  };

  uint32_t state = 0x9e3779b9u;
  auto next_f = [&state]() {
    state = state * 1664525u + 1013904223u;
    return static_cast<float>(static_cast<int32_t>(state >> 8)) / 8388608.0f;
  };

  for (int trial = 0; trial < 8; ++trial) {
    std::vector<float> ref(256);
    for (float &v : ref) v = next_f();
    std::vector<float> got = ref;
    ref_fwht256(ref);
    mlx::core::omarchy::fwht256_in_place(got.data());
    for (size_t i = 0; i < 256; ++i) {
      CHECK(f32_bits(got[i]) == f32_bits(ref[i]));
    }
  }

  // rotate_hint8_block_forward out-of-place (non-zero col_base) and in-place (src == dst).
  std::vector<float> src(512);
  for (float &v : src) v = next_f();
  for (uint32_t col_base : {0u, 256u}) {
    std::vector<float> ref(256);
    for (uint32_t c = 0; c < 256; ++c) {
      ref[c] = src[col_base + c] * mlx::core::omarchy::hint8_hadamard_sign(col_base + c, kSeed);
    }
    ref_fwht256(ref);
    std::vector<float> got(256);
    mlx::core::omarchy::rotate_hint8_block_forward(src.data(), got.data(), col_base, kSeed);
    for (size_t i = 0; i < 256; ++i) {
      CHECK(f32_bits(got[i]) == f32_bits(ref[i]));
    }
  }
  std::vector<float> inplace(src.begin(), src.begin() + 256);
  std::vector<float> outofplace(256);
  mlx::core::omarchy::rotate_hint8_block_forward(src.data(), outofplace.data(), 0u, kSeed);
  mlx::core::omarchy::rotate_hint8_block_forward(inplace.data(), inplace.data(), 0u, kSeed);
  for (size_t i = 0; i < 256; ++i) {
    CHECK(f32_bits(inplace[i]) == f32_bits(outofplace[i]));
  }
}

TEST_CASE("hint8 pack: RNE rounding-mode independence and adversarial NaN/Inf/zero rows") {
  auto ref_rne = [](float x) -> int8_t {
    if (!std::isfinite(x)) return 0;
    float clamped = x > 127.0f ? 127.0f : (x < -127.0f ? -127.0f : x);
    float floor_v = std::floor(clamped);
    float frac = clamped - floor_v;
    float v;
    if (frac > 0.5f) v = floor_v + 1.0f;
    else if (frac < 0.5f) v = floor_v;
    else {
      int32_t fi = static_cast<int32_t>(floor_v);
      v = (std::abs(fi) & 1) ? floor_v + 1.0f : floor_v;
    }
    v = v > 127.0f ? 127.0f : (v < -127.0f ? -127.0f : v);
    return static_cast<int8_t>(v);
  };

  std::vector<float> edge_vals = {
      0.0f, -0.0f, std::numeric_limits<float>::denorm_min(),
      -std::numeric_limits<float>::denorm_min(),
      std::nextafter(0.5f, 0.0f), 0.5f, std::nextafter(0.5f, 1.0f),
      std::nextafter(-0.5f, 0.0f), -0.5f, std::nextafter(-0.5f, -1.0f),
      1.5f, -1.5f, 2.5f, -2.5f, 126.5f, -126.5f, 127.0f, -127.0f,
      127.5f, -127.5f, 128.0f, -128.0f, 1e20f, -1e20f,
      std::numeric_limits<float>::infinity(),
      -std::numeric_limits<float>::infinity(),
      std::numeric_limits<float>::quiet_NaN(),
  };
  for (int i = -127; i <= 126; ++i) {
    edge_vals.push_back(static_cast<float>(i) + 0.5f);
  }

  const int saved_round = std::fegetround();
  std::fesetround(FE_TONEAREST);
  std::vector<int8_t> expected_rne;
  expected_rne.reserve(edge_vals.size());
  for (float x : edge_vals) expected_rne.push_back(ref_rne(x));

  for (int mode : {FE_TONEAREST, FE_DOWNWARD, FE_UPWARD, FE_TOWARDZERO}) {
    std::fesetround(mode);
    for (size_t i = 0; i < edge_vals.size(); ++i) {
      CHECK(mlx::core::omarchy::round_to_nearest_even_i8(edge_vals[i]) == expected_rne[i]);
    }
  }
  std::fesetround(saved_round);

  // Adversarial rows in pack_hint8_pc: +0, -0, sub-floor, +Inf, -Inf, mixed NaN, all NaN, overflow.
  constexpr uint32_t kAdvRows = 8u;
  constexpr uint32_t kAdvCols = 512u;
  std::vector<float> adv(kAdvRows * kAdvCols, 0.0f);
  std::fill(adv.begin() + 1 * kAdvCols, adv.begin() + 2 * kAdvCols, -0.0f);
  std::fill(adv.begin() + 2 * kAdvCols, adv.begin() + 3 * kAdvCols, 1e-30f);
  adv[3 * kAdvCols + 7] = std::numeric_limits<float>::infinity();
  adv[4 * kAdvCols + 300] = -std::numeric_limits<float>::infinity();
  // Row 5: qNaN in block 0, finite values in block 1 -> block 1 defines scale, block 0 quantizes to 0.
  adv[5 * kAdvCols + 3] = std::numeric_limits<float>::quiet_NaN();
  for (uint32_t c = 256; c < kAdvCols; ++c) {
    adv[5 * kAdvCols + c] = static_cast<float>(static_cast<int32_t>(c) - 384) * 0.01f;
  }
  std::fill(adv.begin() + 6 * kAdvCols, adv.begin() + 7 * kAdvCols,
            std::numeric_limits<float>::quiet_NaN());
  std::fill(adv.begin() + 7 * kAdvCols, adv.begin() + 8 * kAdvCols, 1e38f);

  std::vector<int8_t> got_i8;
  std::vector<float> got_scales;
  mlx::core::omarchy::pack_hint8_pc(adv.data(), kAdvRows, kAdvCols, kSeed, got_i8, got_scales);

  // Rows 0, 1, 3, 4, 6, 7 must produce scale 0 and all-zero i8 output.
  for (uint32_t r : {0u, 1u, 3u, 4u, 6u, 7u}) {
    CHECK(f32_bits(got_scales[r]) == 0u);
    for (uint32_t c = 0; c < kAdvCols; ++c) {
      CHECK(got_i8[r * kAdvCols + c] == 0);
    }
  }
  // Row 2 (sub-floor): finite tiny scale > 0, all-zero i8 output.
  CHECK(got_scales[2] > 0.0f);
  CHECK(std::isfinite(got_scales[2]));
  for (uint32_t c = 0; c < kAdvCols; ++c) CHECK(got_i8[2 * kAdvCols + c] == 0);
  // Row 5 (mixed NaN in block 0, finite in block 1): finite scale from block 1, block 0 all zero, block 1 non-zero.
  CHECK(got_scales[5] > 0.0f);
  CHECK(std::isfinite(got_scales[5]));
  for (uint32_t c = 0; c < 256; ++c) CHECK(got_i8[5 * kAdvCols + c] == 0);
  bool any_nonzero = false;
  for (uint32_t c = 256; c < kAdvCols; ++c) any_nonzero |= (got_i8[5 * kAdvCols + c] != 0);
  CHECK(any_nonzero);
}

} // namespace