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

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "hint8_pack.h"

namespace {


constexpr uint32_t kRows = 3u;
constexpr uint32_t kCols = 512u;
constexpr uint32_t kSeed = 0x52454652u;

const char *const kExpectedHex[] = {
    "e80024ef039ffb39f4ee13d3121d920f1f20fe2441072ac7ddcbf4e2e61fd7d6fcf233020c1a2a09edfbd406ec32d01deb1cec3ff621f40138063ae5320a02d4"
    "f626ea04f9eb3817cbbfbc1107f327cee8072bdf201323f162e4deff3cf2404215062f01f831bbfd4cbfde254617f9d4e7ed81fb233124f55213441cefd30c18"
    "11259efefaf138e9cecc0007c73f2b075518d9d130b8ebf0eeea2d00ff2e16fa0c091109fbd7cc09381eef0e5313f612201726d9f5fff5f5f9eddce33c0b0332"
    "29f3faca25dea819f5a65316ec3212f7e11871ea02f4ebee440d1b0b3e0a120826fd06ce11e0fb46f421d11304e74b2724111e0642363cebf5191618da0ab50f"
    "160f15f2094cf512ff33edf1d6231dbd01012511e8469fc2120cf0d7fff0071cd803f5eeb1fcc7fd09cf2de5bcf6fde8fc162ff520e1f8d32afc2d06f9e4fbf3"
    "df0bc4c81944f9d8b01645d005f1ef0de8defc68c3e7e012bb2108e1dfd9fac339f91328e1b3f832e3d8e8fde62adb24fc154114cc21dc26c018d01609fdd70c"
    "d03b3af21aeff2f722f232062f7340f915090a28170df436ea2ae80be624e60b4e0350d694f523fdd711e9fdf7dee3ecfff328082abf1b3a2df245ece8f4f0c8"
    "ecec091aea2445dd2702f1c31f2c0004ab37f7fcdac4390be1a62e79e8059e0efdece9e31833f4433ae9540e08c9f709b00001fd2fc8befadccffe1ec0eceaf1"
    "e2f617dcfbc8ea2df5e838f430f88f101010ed1c32f85fb4f7ecf3eae022bcfbe6da2d38162f3f19e3f6f6e5fa3cabf71a0dd6330436061117263eec12e607d1"
    "091dd61ecad82728c4e2bdee28f04ccef3fa0ee92dfd16c244dbfc004419416f2b3d1e11e748cde34d9ee00545f7f9ecf9d8b108103e38df3907191f0bccf117"
    "36259bd8f6115de7b6e7eb13b4121c1a371ddff537d212e6fed63cef0a1ae1ed09e7f00400a4f0074c57f7034723e0251af1fcd6f724d0fbecfc13ec4afb1222"
    "56d31aed20dfa313c6b14709f749fbe4003d5004f9f4e3e4370132d12afb1a251e0204cc02daff01d910e22917f9406027181e02fa3e41e60a2f0a100afac623"
    "25f4e304015ad239cb1eebf0cdfe34cceff0031ae64ca8aee730dca8e826ee21f6feebdad90fa11feed90d0bc62011f5c02b2e1b1de00a052df742fde81823f1"
    "dfeff6b935371bf8b9092af226ed0022ce17ef44dd05f409dcf716cef4ed1bc440d50017cfc3fc2df0cbc7db290bc70aeb0245ecc61b10ef9fe8d407f1e6dd2f"
    "aa192e0206d812f50feb0d01357f0e30051fef0af951e61ec42ccffcef10e5112b2944e0a6fa291f0901ba031dfdccfce50146e42fe02f5511f03a1acd0710e8"
    "f2eff42f18174af943ca14c21b303116b52718d0f2c24714e0cb226af33db1f518ccb0d04021f72223d55bec09c6e81c9ad000f80ac9ce08bace14f3c9d910cc"
    "f8ceffd10eb2f428ed100bfc2200ce1c2e42090a2bdc7fbad107d410e3f4a6f4ebc744321702270ff32113c9d9519d24331ac61bf5444b1a23f326eaf800efea"
    "16f6031db2f30bf9d8edb51e1ef547d609e21dc5460211f706c800f7573d2571ee3827061745d8a845a9d9116203f01116dda2352b1c58bc28f01940e7e1dce7"
    "441cc8f0fc2b1c02a4fc03f2a9fd15ff3205dcdb0ff90fe507a2430d3334e9e8eaded44237aefcfc4541e3ec442cf80ae21de9dcf00ac4e3fbf0480076f3f31a"
    "47f222e424fda72ac2b41cf00e0c11eb194a2205bed7d0e1452442e630f3410120250ce6d4f20df711f3d910e9dc3e712129ede1ec2a3e111a2a40eb1017cf43"
    "36fce4530c58d13fca1a10c8c2fc61f0c8160425bd2d9faadce6d9ace229f927060be1c3df24d50cf6e52123e53ddb04a21d1a0b55cbf9f0440534f2af2c17dc"
    "dff5f5bc41ee1bf689e633f2ff0fff26c51d0669d3011decdaef12cbf7f119120de6ea03e1d4ed1426bbb4c714fcb1edfd1411f9d22723fdb3ec00f6fbf3d01d"
    "a5f25b0003f937f40c1d0b223c67105b06fef7e7fd29e93e992ec524c00ce4f2654237eb93001b33f515bff65b0cd9e8c71155ce23f2f94e2bd90701d4f621d2"
    "d2f3f00eeb1c5017519d17e8170f2ef0ad0216eae7e54431dff44e6cec1dc7fe22bcbcba460cc21009e529daf7d6fd0bcee611e0f4dee0f2a7e0070ffbeb02dd",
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

  const uint32_t expected_scale_bits[3] = {0x3c6e42ecu, 0x3c6147adu, 0x3c5316d2u};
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
    "e90023ef03a2fb38f4ef13d4111c950e1e1fff233f0728c9decdf4e3e71ed9d7fcf332020c1a2908eefbd505ed31d11cec1bed3df721f501360538e6300a02d5"
    "f624eb04f9eb3616cdc1be1007f425d0e80729e01f1222f15fe5dfff3af23e4014062e01f82fbdfd4ac1df244416f9d6e8ee85fb222f23f54f13421befd50c17"
    "1024a0fefaf137ead0cd0006c83d2a075318dad22ebaebf0eeea2b00ff2c15fa0b091009fbd8cd08371df00e5012f7121f1725daf5fff5f6f9eddde33a0a0331"
    "28f4facc24dfaa18f5a95116ed3011f7e2186eea02f4ecef420c1a0b3c0a120824fd06cf10e0fb44f520d21304e8492623111d0640353aebf5191617db0ab70f"
    "160f14f3094af511ff31eef2d8221cbf01012311e844a1c3120cf0d8fff0071bd903f5eeb3fcc9fd09d02ce6bef6fde8fc152df51fe2f8d429fc2b06f9e5fbf3"
    "e00bc6c91942f9d9b31643d105f2f00de8dffd65c5e8e111bd2007e2e0dafac537f91227e2b6f831e4d9e8fde729dc23fc143f13cd20dd25c118d11609fdd80c"
    "d13a38f319eff2f721f330062e6f3ffa14090a27170df534eb29e90be723e70b4c034dd797f522fdd911eafdf8dfe4edfff3260829c11a382cf343ece9f4f0c9"
    "edec0919ea2343de2602f1c41e2b0004ae35f8fcdbc6370ae2a92d76e905a10efdeceae41732f44139ea520d08caf809b30001fd2dcac0faddd1fe1dc1edebf1"
    "e737dcfff62209d1453935071b0e050e1dec30f6cce30c5c2c214818fefc4f0432fbc11419e7390b0ce0f6127fd464de15e602d7cbdd15f3f3fbc3fcdae91d08"
    "f30a1db8ddc9b42a583109eefa1905ff0122f91ac5080d07ea10060fd01ecfb5cdd32024060c1ad7ea2c4d00b4cf1af3f8f04b12e4e8f21af3040ee7d82e11f9"
    "dde400f0ddc4c70c27ff051f28c119c3cde1df10d504070c32fce0dcf8f014249ce5aa22353cfbeae6dadc16a7062df12a0abc3e01ff36fe1343e90ef3290700"
    "fdfeee0bdbfb0d110b411ef026cad74b18d6ab28302506fcee05b2df23f710daef481911d327d4d1df102310144be1b133c6fefc23fd051121f5eef924f906ec"
    "e2f310e12ef225ccecf7ff3503f2f6f0ef00f1050b104cf3db1dd01e16ef09f6ffd9092113dafadf063a1b24ecfdda40363421f3e33419e8e6f2e80b28e60536"
    "0f9ef945cb0fdbed1ddfd7451a1723e933c80fb643eeee06ee08fd231c272054e0f825e7004913e94c01e2a81f460deefce5db2ae2e9efc52ce8f11334d131fe"
    "552cf1c40d36073ad203e2cca5b1da4c24040f01ef04efec2ed7331922e7f7c0cbcfe7f06706ecdf0d1008f516360a1f1b1921e7e234d6bce1c4da0747f2052e"
    "15291ed415eddf1ad81511d1f4e619e437041dd6f908ccf6f24718d6f1f13411fa061e68ebc20f10011dca1bf7ca0408372a04149c4911fe2a1008ee2b1e2922"
    "17c8e830d8fbe511de41e2d6f300002efb0cdc1dff13efb317bef6b8f32ddcdf16e107e3f539d4edd6e6e43fd53fdc25b9e4d40645edd217134415e0c7fbd5a5"
    "e032fd12352c2b1ca7b801edffdbd40dd70c0c00330ef80c3c090ced2ed547021c47bfe503e8c13521ae051f1e0de7f00803a4f70a1404edfae4fc05c013d40c"
    "edf7fb35032cfdfcb7ff09e4021d07374130f5c933caf0e6beece8fa0118e10b14352c08a9e9e6401b2ca7ed6ce9de03e3fe0abadb1fc1071cd1c4f7fee4fbf0"
    "f3d7c0f8f5e60cf942e02e1dfc3c212bfbf866e00cf3100930fd01381a26feee1edceade1bd910570bf0ee1e0339dcf3ce4312f1f5e6e2d3d8d1d7fd1a08bf0d"
    "3c32f22b18f5d7c103f6f80d14fd1bd6180819020305c32a20f42c09031802fab83c36f8c503e00b3c06e007cfeb32d8f3081d0912d8ff14eddf1108fc00f72f"
    "b142bf011b061808f9362b1a0524c8ef000d082abf0d02f2c32b1cf9fde7c98f16effe0306ebf43fb3210611b9f625f2144356e5103ff836c724e6f75654fcf8"
    "d8d316112ace03f0530b202f4fd203ade9e72d480225e0320512cf0ef2f5fe464c27fdefc2fd32eab4173ef6c9f006d6dcb1032207d82042e2f021f7e7c5e005"
    "f30a093df523f7d9e530c60626eb290ebf0de82cfedd10dac8d30b16e0f7c7ebdd17f7fbe81132d615e434bd30e2d6ffa8d8fecf70e7d4eaead4e9c8e7f3fbd6"
    "cbf6ecc3050f1cf605dd0d11f40bf414e103042a18d6ca5f093b204934d107254323bfdb5dfe0df70d26ecf03eda35102db7e1dae0160b00d8fffb0f20250955"
    "39cd38eff0e015164b1ff116eaf920235bedf5efe10cfc3b12d80af4cc09cff4cdeafcf02a1f27d5b9311703c9011016fecc20e4f5b4ece92aff03ead21156e5"
    "260210fe0f28e8f51718051606caedebb31302eef2eb13c7f9164bdf35d32bb9ced7df192e12eaf7d3d0303089e50c1d07eaec0601f5eab50b1ff92af13d29e9"
    "132ceeedf6ea03eadc3ed211dbdebdf229f1cd04115e111ff50ec2b1d70b47e9120f37172907e0badd091534f920f1d95bf1b932d00919011d4bfb2a17101614"
    "00dc07e013c6fe2ae70601f516f8cc0f1f3000ff1dd965bce10ee214f0feb9fef7d842331d0a2a16ee1408c8d43da317240dc60fef32380e27fe29f40209f9f6"
    "1bff0b21c5fd1202d6e7b71112ee35d300dd13c635fa06ef0dd90900523c2869f8392b0e1c43e5bd34acd6064dfaea080adaa7261d1143be29fc1f3ff4eee8f3"
    "3210c7eaf51d10faba030cfdbd051b08330ce8e8150314f3fea732032525e4e2e5dad13126b3f4f54440f0f6432e0211f022f6e9fa11d5eff3ea35f95eeced0e"
    "34eb16df18f5ab1dd2c720fa151218f61f48260ed1e5e0ef331630e222ec31f7141702e1d4ec03f018fde616f5e93e6a242bf9eef82c3d180d1c2ee5060bcd31"
    "2404f03f1144cf3ed90e05d8c3055bead80bfb27be2fb5aedaf2e7aeef1bf029fd12ecc3ee16d21301e11426df3ce8fcb8100f1241db02ea330d35eac21e0be9"
    "ecedeecd2ff920ef92f234eb0705f729c6210f53e2f910f6e7ea08dbf0fb1e0613e1e50bdde2f70a19ccc6c61af4b3faf51917f3e11b1606c5e8f900f5fede11"
    "a9fc56f80bf227fe130f01262b6016460df5eff2f52df42e9f30d716d203e0fc4f4138e6a9f90f34ff09c1ff4613e7e3d80742dd15fc023a1ce70ef9e3ef15e1"
    "e0ecea14e7204d0d3cb41ce31d0420fbb10a1ce6f4e03334eced3a66e721d9f527bcbdcc3613d20501f12bd601d4f512cdf117dcfedadcfdbbdcfd14f4f609d9",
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
  CHECK(f32_bits(got_scales[0]) == 0x3c7546b6u);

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

} // namespace