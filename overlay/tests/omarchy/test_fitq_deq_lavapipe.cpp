// The FITQ 16x16 tile layer under Vulkan: decode + fused GEMV prototype
// for all seven code types. The host reference below and the test
// vectors are the normative FITQ material from Morrowmake/fitq
// FORMAT.md §6.6/§6.8 (spec text CC BY 4.0, code Apache-2.0).
//   * bit-exact host check: the reference port reproduces every §6.8
//     vector (q values, sum, check, w[0:8] fp32 bits)
//   * Vulkan check: the same tile decode on-device matches the vectors
//     bit-for-bit, and the fused GEMV partials match the host
//     accumulation under the scaled-error gate (driver may contract
//     the multiply-add; same reasoning as the qtip325 fused arms)
//   * QTIP_BENCH=1: ABBA-interleaved decode + fused arms across all
//     seven code types
// QTIP_DEV picks the compute device by name substring (default: the
// first non-CPU device).

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include <vulkan/vulkan.h>

#include "fitq_deq.h"

namespace shaders = mlx::core::omarchy::shaders;
using shaders::fitq_deq;
using shaders::fitq_deq_size;

namespace {

// ---- The code-type table (FORMAT.md §6.1 table) ----

struct CodeType {
  const char* name;
  uint32_t L, kS, kS_c, f_bits, is_q2, sc, delta, centre256, W, Wc;
  uint32_t unit_bits;  // the e=1 unit of §6.7, fp32 bits
};

const CodeType kCodes[7] = {
    {"t2",   32u,  8u, 0u, 0u, 0u, 0u, 0u, 32347u, 16u,  0u, 0x3C99E99Bu},
    {"t2p5", 32u, 10u, 0u, 0u, 0u, 0u, 0u, 32347u, 20u,  0u, 0x3CA84241u},
    {"t3",   32u, 12u, 0u, 0u, 0u, 0u, 0u, 32347u, 24u,  0u, 0x3CAB35F1u},
    {"t3p5", 24u,  0u, 6u, 2u, 1u, 1u, 4u,  5376u, 28u, 12u, 0x3E14F4B8u},
    {"t4",   32u,  0u, 8u, 2u, 0u, 1u, 4u,  7296u, 32u, 16u, 0x3DF62ACFu},
    {"t5",   32u,  0u, 8u, 3u, 0u, 4u, 7u, 29312u, 40u, 16u, 0x3D073D59u},
    {"t6",   32u,  0u, 8u, 4u, 0u, 4u, 3u, 28800u, 48u, 16u, 0x3D16A4F8u},
};

const char* kCodeNames[7] = {"t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6"};

uint32_t f32_to_bits(float f) {
  uint32_t b;
  std::memcpy(&b, &f, 4u);
  return b;
}

float f16_to_f32(uint16_t h) {
  uint32_t sign = (h & 0x8000u) ? 0x80000000u : 0u;
  uint32_t e = (h >> 10u) & 0x1Fu;
  uint32_t man = h & 0x3FFu;
  float f;
  if (e == 0) {
    f = std::ldexp(static_cast<float>(man), -24);
  } else if (e == 31) {
    f = man ? std::numeric_limits<float>::quiet_NaN()
            : std::numeric_limits<float>::infinity();
  } else {
    f = std::ldexp(1024.0f + static_cast<float>(man),
                   static_cast<int>(e) - 25);
  }
  uint32_t bits;
  std::memcpy(&bits, &f, 4u);
  bits |= sign;
  std::memcpy(&f, &bits, 4u);
  return f;
}

uint16_t f32_to_f16(float f) {
  uint32_t b;
  std::memcpy(&b, &f, 4u);
  const uint32_t sign = (b >> 16u) & 0x8000u;
  const int e = static_cast<int>((b >> 23u) & 0xFFu) - 112;
  if (e <= 0) return static_cast<uint16_t>(sign);
  if (e >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(e) << 10u) |
                               ((b >> 13u) & 0x3FFu));
}

// ---- The normative decoder (FORMAT.md §6.6, ported verbatim) ----

uint32_t stream_bit(const uint32_t* w, long B, long x) {
  x %= B;
  if (x < 0) x += B;
  return (w[x >> 5] >> (31 - (x & 31))) & 1u;
}

uint32_t ref_window(const uint32_t* w, long B, long e, int L) {
  uint32_t s = 0;
  for (int i = 0; i < L; i++) s = (s << 1) | stream_bit(w, B, e - L + i);
  return s;
}

uint32_t word_syav(uint32_t x, int t) {
  static const uint32_t K[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u,
                                0xEF93FDEDu};
  uint32_t r1 = x * K[t & 3];
  return (r1 & 0x87878787u) * 0x11u + r1;
}

const uint32_t FITQ_K0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du,
                             0xED744423u};
const uint32_t FITQ_K1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u,
                             0x6764AA37u};

uint32_t fitq_coarse_q2(uint32_t x, int phase) {
  uint32_t A = x * FITQ_K0[phase & 3];
  return (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
}

uint32_t fitq_coarse_q3(uint32_t x, int phase) {
  uint32_t A = x * FITQ_K0[phase & 3], B = x * FITQ_K1[phase & 3];
  return (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
}

uint32_t fitq_fine_word(const uint32_t* wf, int t, int f_bits) {
  if (f_bits == 2) return (wf[t >> 2] >> (2 * (t & 3))) & 0x03030303u;
  if (f_bits == 3) {
    int g = t >> 3, s = t & 7;
    switch (s) {
      case 0: return wf[3 * g + 0] & 0x07070707u;
      case 1: return (wf[3 * g + 0] >> 3) & 0x07070707u;
      case 2: return wf[3 * g + 1] & 0x07070707u;
      case 3: return (wf[3 * g + 1] >> 3) & 0x07070707u;
      case 4: return wf[3 * g + 2] & 0x07070707u;
      case 5: return (wf[3 * g + 2] >> 3) & 0x07070707u;
      case 6:
        return ((wf[3 * g + 0] >> 6) & 0x03030303u) |
               ((wf[3 * g + 1] >> 4) & 0x04040404u);
      default:
        return ((wf[3 * g + 1] >> 7) & 0x01010101u) |
               ((wf[3 * g + 2] >> 5) & 0x06060606u);
    }
  }
  if (f_bits == 4) {
    uint32_t u = wf[t >> 1];
    return (t & 1) ? ((u >> 4) & 0x0F0F0F0Fu) : (u & 0x0F0F0F0Fu);
  }
  return 0u;
}

void decode_ring(const CodeType& c, const uint32_t* w, int nvals,
                 uint8_t* q) {
  int n_steps = nvals / 4;
  if (c.f_bits) {
    long B_c = (long)n_steps * (long)c.kS_c;
    int W_c = (int)((B_c + 31L) / 32L);
    const uint32_t* wf = w + W_c;
    for (int t = 0; t < n_steps; t++) {
      uint32_t x = ref_window(w, B_c, (long)(t + 1) * c.kS_c, (int)c.L);
      uint32_t cv = c.is_q2 ? fitq_coarse_q2(x, t) : fitq_coarse_q3(x, t);
      uint32_t fv = fitq_fine_word(wf, t, (int)c.f_bits);
      uint32_t r = c.sc * cv + c.delta * fv;
      for (int v = 0; v < 4; v++) q[4 * t + v] = (uint8_t)(r >> (8 * v));
    }
    return;
  }
  long B = (long)n_steps * (long)c.kS;
  for (int t = 0; t < n_steps; t++) {
    uint32_t x = ref_window(w, B, (long)(t + 1) * c.kS, (int)c.L);
    uint32_t r = word_syav(x, t);
    for (int v = 0; v < 4; v++) q[t * 4 + v] = (uint8_t)(r >> (8 * v));
  }
}

// Rotated-basis weight (§6.7): fl32(fl32(fl32(q) - c) * unit) * s_row.
float packed_weight(const CodeType& c, uint8_t q, float unit, float s_row) {
  float v = ((float)q - (float)(c.centre256 / 256.0)) * unit;
  return v * s_row;
}

uint32_t ulp_diff(float a, float b) {
  uint32_t ba, bb;
  std::memcpy(&ba, &a, 4u);
  std::memcpy(&bb, &b, 4u);
  const int64_t ia = (ba & 0x80000000u) ? int64_t(0x80000000u) - (ba & 0x7FFFFFFFu)
                                        : int64_t(ba);
  const int64_t ib = (bb & 0x80000000u) ? int64_t(0x80000000u) - (bb & 0x7FFFFFFFu)
                                        : int64_t(bb);
  const int64_t d = ia - ib;
  return static_cast<uint32_t>(d < 0 ? -d : d);
}

// ---- The §6.8 vectors, verbatim from FORMAT.md ----

const char* kVectors = R"vec(

code t2
unit f32:3C99E99B
srow 3555
words 87985AA5 155B24A3 4820F4C4 81B3AC98 703A0788 29A8E24D 89CA4F1D C5186E29
words D37862A7 3AB14B11 69BF3DF8 4E0F25F8 FCBE64A0 3565EA15 8CC6CEC6 F6DAAD69
q[0:64]  18 167 117 147  24 207 108  84  92  96 125 129  82 183 223  66
q[0:64]  54  76  73  41 142 204 104 135 168 135  16  89 222  27 166 134
q[0:64] 120 120  85 160  32  40 111  57 120 105  44  59 184 162 184 105
q[0:64] 174   0  65 115 102 133  77 121 176  99  91 170  56   9  66  40
sum 32953
check 0043D88E
w[0:8] BF2DADD8 3E824B99 BD6FEDC0 3E045C8C BF240FD8 3F014321 BDEB5EDD BE87C7B6

code t2p5
unit f32:3CA84241
srow 3555
words 87985AA5 155B24A3 4820F4C4 81B3AC98 703A0788 29A8E24D 89CA4F1D C5186E29
words D37862A7 3AB14B11 69BF3DF8 4E0F25F8 FCBE64A0 3565EA15 8CC6CEC6 F6DAAD69
words CD8C4692 EE9AA39D E7C283C9 40C4FA94
q[0:64] 148  86 115 106  90  81 219 165 106  71  83 228 130 106 159 126
q[0:64] 120 112  72  65 108  16 148  83  84 174 128 106  32 195  98  79
q[0:64] 170 143 121  73  72 104 148 220 112 229 148 222 128 116 104 124
q[0:64] 206  62 121 104  54  80  63 122  66   0 246 183 104 105 100  44
sum 31815
check 003F11F1
w[0:8] 3E17B545 BE8D6D5D BD9F2EBE BE0EAC46 BE7ED16F BE9EF32B 3F22568A 3E876E60

code t2p5 ring 160
words F41BFF65 F514495E FBC95F61 D487F913 5F1414E1 6C831E85 E5249CAC A095D974
words 6CD1C189 C8F9B4D9 323F96E8 DCBC25B9 596E0000
q[0:64]  48  91 215 128 182 173  77 129  26 220 116 159  98  81 159  51
q[0:64] 222 171 126  67 106 127 127   9 196 120  94 152 106 164 175 126
q[0:64] 142 120 135  54 114  98 126 135  98  97  63 133  90 229 123 158
q[0:64]  62  78 133  89 130  81  65 165 202 106  81 142 162  66 185 140
sum 20388
check 00199276

code t2p5 ring 32
words 87985AA5 155B24A3 48200000
q[0:32] 148 166 115 121  90  81 155  79 106  71  83 228 130 106 159 126
q[0:32] 120 112  72  65 108  16 148  83  84 174 128 106  32 195  98  79
sum 3584
check 0000DE96

code t3
unit f32:3CAB35F1
srow 3555
words 87985AA5 155B24A3 4820F4C4 81B3AC98 703A0788 29A8E24D 89CA4F1D C5186E29
words D37862A7 3AB14B11 69BF3DF8 4E0F25F8 FCBE64A0 3565EA15 8CC6CEC6 F6DAAD69
words CD8C4692 EE9AA39D E7C283C9 40C4FA94 2D54BEBF EAE37C3E 29FB2F0C CF4BA921
q[0:64] 246 172 230 149 124 140 148 104  18  62  26 238 182 120  57  90
q[0:64] 204 109 185 117  72 174 144 199 214  54 122 117 184 162 184 105
q[0:64] 162 150 128  88 112 183  35 139 206 122  24 166  84 183 206 126
q[0:64]  72 211 110 115  58 118 135 102 148 156 155 117  90  60 165 180
sum 33981
check 0040FF36
w[0:8] 3F5553CD 3EA2C4EE 3F38CC96 3E21806D BC8664F3 3DC2A06B 3E1A5E9F BE1F70A7

code t3 ring 160
words ECDB3505 C501D738 0333B1AB D5DB8E28 27C558C7 17622B89 10777280 3AC6BFF3
words 4A2D848F AD3F23F1 6165CD71 C1BBA394 0CE65770 070EBAF4 DA5A095C
q[0:64]  62 137 138  56 138  92 110 153  96  71 164 148 194 205  96  97
q[0:64] 138 122 145 156  54  18 177 221 126 189 104 203 198 156  68 183
q[0:64] 174 154 120 161 116  99 114  50 132 107  96  72 114  36  51  71
q[0:64]  88 126 187 141 142 144 220 159  36 191  81  41 170  93  79  43
sum 20040
check 0018BCCD

code t3 ring 32
words 87985AA5 155B24A3 4820F4C4
q[0:32] 246 124 135 107 124 140 148 190  18  62  26 238 182 120  57  90
q[0:32] 204 109 185 117  72 174 144 199 214  54 122 117 184 162 184 105
sum 4353
check 00011CC9

code t3p5
unit f32:3E14F4B8
srow 3555
words 87985AA5 155B24A3 4820F4C4 81B3AC98 703A0788 29A8E24D 89CA4F1D C5186E29
words D37862A7 3AB14B11 69BF3DF8 4E0F25F8 FCBE64A0 3565EA15 8CC6CEC6 F6DAAD69
words CD8C4692 EE9AA39D E7C283C9 40C4FA94 2D54BEBF EAE37C3E 29FB2F0C CF4BA921
words F79556D6 F4B8B651 AC2E0A68 C104A7F9
q[0:64]   6  14  24  21  13  13  39  31  21  26  26  18  26  27  29  20
q[0:64]  19  25  33  13  21  31  15  29  20  23  26  20   8  20  21  25
q[0:64]  29  17  21  28  26  39  20  27  21  17  13   9  33  21  13  19
q[0:64]  21  17  24  20  24  31  24  27  16  15  25  27  28  22  22  16
sum 5395
check 000A6906
w[0:8] BF3A2642 BEADBD4F 3E14EB69 00000000 BEC68F36 BEC68F36 3F5F611D 3EF83304

code t3p5 ring 160
words 87985AA5 155B24A3 4820F4C4 81B3AC98 703A0788 29A8E24D 89CA4F1D C5180000
words D37862A7 3AB14B11 69BF3DF8 4E0F25F8 FCBE64A0 3565EA15 8CC6CEC6 F6DAAD69
words CD8C4692 EE9AA39D
q[0:64]  18  27  15  23  17   9  14   2  21  26  34  17  26  27  25  20
q[0:64]  19  29  33  17  17  31  11  33  20  15  30  20   8  12  25  25
q[0:64]  21  13  25  32  30  39  28  23  33  29  25  17  33   9   9  15
q[0:64]  17  17  28  20  24  23  28  35  20  15  21  15  36  14  10   8
sum 3394
check 00042672

code t3p5 ring 32
words 87985AA5 155B0000 4820F4C4 81B3AC98
q[0:32]  10  14   5  20  17  14   4  33  13  30  12  10  30  35  21  12
q[0:32]  15  17  41  13  25  35  11  25  20  23  30   8  16  16  25  33
sum 633
check 00002C29

code t4
unit f32:3DF62ACF
srow 3555
words 87985AA5 155B24A3 4820F4C4 81B3AC98 703A0788 29A8E24D 89CA4F1D C5186E29
words D37862A7 3AB14B11 69BF3DF8 4E0F25F8 FCBE64A0 3565EA15 8CC6CEC6 F6DAAD69
words CD8C4692 EE9AA39D E7C283C9 40C4FA94 2D54BEBF EAE37C3E 29FB2F0C CF4BA921
words F79556D6 F4B8B651 AC2E0A68 C104A7F9 EA8E0D84 4CED9B7B 0FD213FA F803D0AC
q[0:64]  32  31  20  36  16  31  45  43  21  28  22  14  34  26  31  39
q[0:64]  36  29  31  33  37  17  30  40  17  39  31  23  26  39  26  25
q[0:64]  25  39  42  34  14  12  24  22  22  26  25  23  48  36  36  47
q[0:64]  17  25  20  27  18  30  11  20  31  52  29  33  36  39  31  13
sum 7444
check 000E8E63
w[0:8] 3E0F8FFF 3DCD16DA BEAE536D 3E99D124 BF002E49 3DCD16DA 3F2932DA 3F14B092

code t4 ring 160
words 87985AA5 155B24A3 4820F4C4 81B3AC98 703A0788 29A8E24D 89CA4F1D C5186E29
words D37862A7 3AB14B11 69BF3DF8 4E0F25F8 FCBE64A0 3565EA15 8CC6CEC6 F6DAAD69
words CD8C4692 EE9AA39D E7C283C9 40C4FA94
q[0:64]  24  19  34  17  24  39  41  35  29  40  34  30  38  22  31  31
q[0:64]  32  21  35  33  33  21  34  40  25  39  27  15  30  31  18  17
q[0:64]  21  27  42  22   6  16  36  30  30  34  37  27  44  32  32  47
q[0:64]  21  25  24  31  18  30  11  24  31  48  37  45  28  39  23   9
sum 4656
check 0005B47D

code t4 ring 32
words 87985AA5 155B24A3 4820F4C4 81B3AC98
q[0:32]  24  12  13  37  20  31  35  26  17  40  30  21  38  34  23  31
q[0:32]  32  17  35  29  33  29  22  28  17  39  39  15  26  39  26  21
sum 879
check 000039F6

code t5
unit f32:3D073D59
srow 3555
words 87985AA5 155B24A3 4820F4C4 81B3AC98 703A0788 29A8E24D 89CA4F1D C5186E29
words D37862A7 3AB14B11 69BF3DF8 4E0F25F8 FCBE64A0 3565EA15 8CC6CEC6 F6DAAD69
words CD8C4692 EE9AA39D E7C283C9 40C4FA94 2D54BEBF EAE37C3E 29FB2F0C CF4BA921
words F79556D6 F4B8B651 AC2E0A68 C104A7F9 EA8E0D84 4CED9B7B 0FD213FA F803D0AC
words C0D42547 CBE00859 9782E8AC 9876B107 8498B3AC CF42219A E555A062 7A60D10E
q[0:64] 110 134 108 163  78 108 139 131 103 133 102  98 125 116 113 143
q[0:64] 135  89 106 149 107  68  88 140  66 131 122 109 121 159 121 101
q[0:64] 112 122 164  88  38  97  96  72 137 146 128  95 193 161 110 175
q[0:64] 110  96 101 122 105 137  56 115 122 181 165 139 119 129 118  78
sum 29464
check 00395CEA
w[0:8] BD4ACF58 3E5BB5F4 BD92794E 3F089D72 BECDA073 BD92794E 3E8A05FF 3E39E8BB

code t5 ring 160
words 87985AA5 155B24A3 4820F4C4 81B3AC98 703A0788 29A8E24D 89CA4F1D C5186E29
words D37862A7 3AB14B11 69BF3DF8 4E0F25F8 FCBE64A0 3565EA15 8CC6CEC6 F6DAAD69
words CD8C4692 EE9AA39D E7C283C9 40C4FA94 2D54BEBF EAE37C3E 29FB2F0C CF4BA921
words F79556D6
q[0:64]  96  95 137  59 113 157 165 143  68 147 137 130 153 116  99 115
q[0:64] 128  96 134 128 128  96 137 161 101 124 122  95 107 138 100  94
q[0:64] 119 122 171 123  38  83 124 114 130 146 142  88 144 119  96 147
q[0:64]  75 103  94 150  91 123  49 122 136 209 151 132 133 143 125  85
sum 18894
check 00173B1B

code t5 ring 32
words 87985AA5 155B24A3 4820F4C4 81B3AC98 703A0788
q[0:32] 124  76  52 148  64 150 168  79  68 140 109  91 125 123 134 108
q[0:32] 128 117 106 100 107  68 137 154  73 145 108  67 107 131  79  73
sum 3459
check 0000DCD3

code t6
unit f32:3D16A4F8
srow 3555
words 87985AA5 155B24A3 4820F4C4 81B3AC98 703A0788 29A8E24D 89CA4F1D C5186E29
words D37862A7 3AB14B11 69BF3DF8 4E0F25F8 FCBE64A0 3565EA15 8CC6CEC6 F6DAAD69
words CD8C4692 EE9AA39D E7C283C9 40C4FA94 2D54BEBF EAE37C3E 29FB2F0C CF4BA921
words F79556D6 F4B8B651 AC2E0A68 C104A7F9 EA8E0D84 4CED9B7B 0FD213FA F803D0AC
words C0D42547 CBE00859 9782E8AC 9876B107 8498B3AC CF42219A E555A062 7A60D10E
words 686504EE D7ECB2D2 776C9329 4431F40D 2CBD43F5 1CB79314 3479EBBE 28CBC819
q[0:64] 102 110 116 167  91 120 156 160 107 121 118  98 131 118 119 150
q[0:64] 155  77  98 121 136  92 124 154  64 154 120  60  99 169 108  64
q[0:64] 129 150 148 127  57  81 111  78 130 140 109  90 153 133 138 182
q[0:64] 104 113 113 135  56  94  73  86 111 187 149 177 118 138  88  72
sum 29236
check 0038D490
w[0:8] BE03C81C BCFB0341 3D2FB57B 3F2B009E BE86EB59 3DBC4270 3F087CF8 3F1509EF

code t6 ring 160
words 87985AA5 155B24A3 4820F4C4 81B3AC98 703A0788 29A8E24D 89CA4F1D C5186E29
words D37862A7 3AB14B11 69BF3DF8 4E0F25F8 FCBE64A0 3565EA15 8CC6CEC6 F6DAAD69
words CD8C4692 EE9AA39D E7C283C9 40C4FA94 2D54BEBF EAE37C3E 29FB2F0C CF4BA921
words F79556D6 F4B8B651 AC2E0A68 C104A7F9 EA8E0D84 4CED9B7B
q[0:64] 120  99 133  79 109 117 149 126  92 127 133 130 149  94  92 120
q[0:64] 128  80 134 136 130  86 121 157  67 154 123  75  75 166  90  61
q[0:64] 102 150 154 124  60  84 132  96 115 143 130  78 162 142 135 185
q[0:64]  74  86 116 147  83 100  52 116 147 169 146 174 139 138 103  78
sum 18658
check 0016F249

code t6 ring 32
words 87985AA5 155B24A3 4820F4C4 81B3AC98 703A0788 29A8E24D
q[0:32] 108  60  52 172 100 153 146  84  92 148  97  87 131 118 125 132
q[0:32] 152  89 122 100 124  68  97 133  91 130 132  87  84 166 102  58
sum 3540
check 0000E2CD
)vec";

struct Vector {
  std::string code;
  uint32_t ring = 256u;
  bool has_unit = false;
  uint32_t unit_bits = 0u, srow = 0u, sum = 0u, check = 0u;
  std::vector<uint32_t> words, wbits;
  std::vector<uint32_t> q;
};

std::vector<Vector> parse_vectors() {
  std::vector<Vector> out;
  std::istringstream in(kVectors);
  std::string line;
  Vector* cur = nullptr;
  auto hexv = [](const std::string& s) -> uint32_t {
    return static_cast<uint32_t>(std::stoul(s, nullptr, 16));
  };
  while (std::getline(in, line)) {
    std::istringstream ls(line);
    std::string tag;
    if (!(ls >> tag)) continue;
    if (tag == "code") {
      out.push_back(Vector());
      cur = &out.back();
      ls >> cur->code;
      std::string ring;
      if (ls >> ring) {
        ls >> cur->ring;
      }
    } else if (tag == "unit") {
      std::string f;
      ls >> f;
      cur->has_unit = true;
      cur->unit_bits = hexv(f.substr(4));
    } else if (tag == "srow") {
      ls >> tag;
      cur->srow = hexv(tag);
    } else if (tag == "words") {
      std::string h;
      while (ls >> h) cur->words.push_back(hexv(h));
    } else if (tag == "sum") {
      ls >> cur->sum;
    } else if (tag == "check") {
      ls >> tag;
      cur->check = hexv(tag);
    } else if (tag == "w[0:8]") {
      std::string h;
      while (ls >> h) cur->wbits.push_back(hexv(h));
    } else if (tag.rfind("q[", 0) == 0) {
      int v;
      while (ls >> v) cur->q.push_back(static_cast<uint32_t>(v));
    }
  }
  return out;
}

// ---- The Vulkan rig ----

struct VkRig {
  VkInstance instance = nullptr;
  VkPhysicalDevice phy = nullptr;
  VkDevice device = nullptr;
  VkQueue queue = nullptr;
  uint32_t qf = 0u;
  VkShaderModule module = nullptr;
  VkDescriptorPool pool = nullptr;
  VkDescriptorSetLayout set_layout = nullptr;
  VkDescriptorSet dset = nullptr;
  VkPipelineLayout pipeline_layout = nullptr;
  VkPipeline pipeline = nullptr;
  VkCommandPool cmd_pool = nullptr;
  VkCommandBuffer cmd = nullptr;
  bool ok = false;
};

bool vk_init(VkRig& v) {
  VkInstanceCreateInfo ii{};
  ii.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
  if (vkCreateInstance(&ii, nullptr, &v.instance) != VK_SUCCESS) {
    MESSAGE("SKIP: no Vulkan instance");
    return false;
  }
  uint32_t ndev = 0u;
  vkEnumeratePhysicalDevices(v.instance, &ndev, nullptr);
  if (ndev == 0u) {
    MESSAGE("SKIP: no Vulkan physical device");
    return false;
  }
  std::vector<VkPhysicalDevice> pdevs(ndev);
  vkEnumeratePhysicalDevices(v.instance, &ndev, pdevs.data());
  const char* want = std::getenv("QTIP_DEV");
  for (auto pd : pdevs) {
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(pd, &props);
    if (want != nullptr && std::strstr(props.deviceName, want) != nullptr) {
      v.phy = pd;
      break;
    }
    if (want == nullptr && v.phy == nullptr &&
        (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ||
         props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU)) {
      v.phy = pd;
    }
  }
  if (v.phy == nullptr) {
    v.phy = pdevs[0];
  }
  VkPhysicalDeviceProperties phy_props{};
  vkGetPhysicalDeviceProperties(v.phy, &phy_props);
  MESSAGE("the compute device: ", phy_props.deviceName);

  uint32_t nqf = 0u;
  vkGetPhysicalDeviceQueueFamilyProperties(v.phy, &nqf, nullptr);
  std::vector<VkQueueFamilyProperties> qfs(nqf);
  vkGetPhysicalDeviceQueueFamilyProperties(v.phy, &nqf, qfs.data());
  v.qf = nqf;
  for (uint32_t i = 0u; i < nqf; ++i) {
    if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
      v.qf = i;
      break;
    }
  }
  REQUIRE(v.qf < nqf);
  const float prio = 1.0f;
  VkDeviceQueueCreateInfo qc{};
  qc.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
  qc.queueFamilyIndex = v.qf;
  qc.queueCount = 1u;
  qc.pQueuePriorities = &prio;
  VkDeviceCreateInfo dc{};
  dc.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
  dc.queueCreateInfoCount = 1u;
  dc.pQueueCreateInfos = &qc;
  REQUIRE(vkCreateDevice(v.phy, &dc, nullptr, &v.device) == VK_SUCCESS);
  vkGetDeviceQueue(v.device, v.qf, 0u, &v.queue);

  VkShaderModuleCreateInfo smi{};
  smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
  smi.codeSize = fitq_deq_size;
  smi.pCode = reinterpret_cast<const uint32_t*>(fitq_deq);
  REQUIRE(vkCreateShaderModule(v.device, &smi, nullptr, &v.module) ==
          VK_SUCCESS);

  VkDescriptorPoolSize ps[4]{};
  for (auto& p : ps) {
    p.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    p.descriptorCount = 1u;
  }
  VkDescriptorPoolCreateInfo pi{};
  pi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
  pi.maxSets = 1u;
  pi.poolSizeCount = 4u;
  pi.pPoolSizes = ps;
  REQUIRE(vkCreateDescriptorPool(v.device, &pi, nullptr, &v.pool) ==
          VK_SUCCESS);
  VkDescriptorSetLayoutBinding lb[4]{};
  for (uint32_t i = 0u; i < 4u; ++i) {
    lb[i].binding = i;
    lb[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    lb[i].descriptorCount = 1u;
    lb[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  }
  VkDescriptorSetLayoutCreateInfo li{};
  li.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  li.bindingCount = 4u;
  li.pBindings = lb;
  REQUIRE(vkCreateDescriptorSetLayout(v.device, &li, nullptr,
                                    &v.set_layout) == VK_SUCCESS);
  VkPushConstantRange pcr{};
  pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  pcr.offset = 0u;
  pcr.size = 4u * 4u;
  VkPipelineLayoutCreateInfo pli{};
  pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  pli.setLayoutCount = 1u;
  pli.pSetLayouts = &v.set_layout;
  pli.pushConstantRangeCount = 1u;
  pli.pPushConstantRanges = &pcr;
  REQUIRE(vkCreatePipelineLayout(v.device, &pli, nullptr,
                               &v.pipeline_layout) == VK_SUCCESS);
  VkComputePipelineCreateInfo cpi{};
  cpi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
  cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  cpi.stage.module = v.module;
  cpi.stage.pName = "main";
  cpi.layout = v.pipeline_layout;
  REQUIRE(vkCreateComputePipelines(v.device, nullptr, 1u, &cpi, nullptr,
                                 &v.pipeline) == VK_SUCCESS);
  VkDescriptorSetAllocateInfo dai{};
  dai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
  dai.descriptorPool = v.pool;
  dai.descriptorSetCount = 1u;
  dai.pSetLayouts = &v.set_layout;
  REQUIRE(vkAllocateDescriptorSets(v.device, &dai, &v.dset) == VK_SUCCESS);
  VkCommandPoolCreateInfo cpi2{};
  cpi2.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
  cpi2.queueFamilyIndex = v.qf;
  REQUIRE(vkCreateCommandPool(v.device, &cpi2, nullptr, &v.cmd_pool) ==
          VK_SUCCESS);
  VkCommandBufferAllocateInfo cbi{};
  cbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
  cbi.commandPool = v.cmd_pool;
  cbi.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  cbi.commandBufferCount = 1u;
  REQUIRE(vkAllocateCommandBuffers(v.device, &cbi, &v.cmd) == VK_SUCCESS);
  v.ok = true;
  return true;
}

struct VkBuf {
  VkBuffer buf = nullptr;
  VkDeviceMemory mem = nullptr;
  void* map = nullptr;
  VkDeviceSize bytes = 0;
};

void vk_make_buffer(const VkRig& v, VkDeviceSize bytes, VkBuf& b,
                    bool device_local = false) {
  VkBufferCreateInfo bi{};
  bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  bi.size = bytes;
  bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
             VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  REQUIRE(vkCreateBuffer(v.device, &bi, nullptr, &b.buf) == VK_SUCCESS);
  VkMemoryRequirements mr{};
  vkGetBufferMemoryRequirements(v.device, b.buf, &mr);
  VkPhysicalDeviceMemoryProperties mp{};
  vkGetPhysicalDeviceMemoryProperties(v.phy, &mp);
  uint32_t mi = mp.memoryTypeCount;
  for (uint32_t i = 0u; i < mp.memoryTypeCount; ++i) {
    const VkMemoryPropertyFlags want =
        device_local ? VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
                     : (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if ((mr.memoryTypeBits & (1u << i)) &&
        (mp.memoryTypes[i].propertyFlags & want) == want) {
      mi = i;
      break;
    }
  }
  REQUIRE(mi < mp.memoryTypeCount);
  VkMemoryAllocateInfo ai{};
  ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
  ai.allocationSize = mr.size;
  ai.memoryTypeIndex = mi;
  REQUIRE(vkAllocateMemory(v.device, &ai, nullptr, &b.mem) == VK_SUCCESS);
  REQUIRE(vkBindBufferMemory(v.device, b.buf, b.mem, 0) == VK_SUCCESS);
  if (!device_local) {
    REQUIRE(vkMapMemory(v.device, b.mem, 0, bytes, 0, &b.map) == VK_SUCCESS);
  }
  b.bytes = bytes;
}

// One submit that copies one buffer into another.
void vk_copy(const VkRig& v, const VkBuf& from, const VkBuf& to,
             VkDeviceSize bytes) {
  VkCommandBufferBeginInfo bi{};
  bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  REQUIRE(vkBeginCommandBuffer(v.cmd, &bi) == VK_SUCCESS);
  VkBufferCopy rc{0, 0, bytes};
  vkCmdCopyBuffer(v.cmd, from.buf, to.buf, 1u, &rc);
  REQUIRE(vkEndCommandBuffer(v.cmd) == VK_SUCCESS);
  VkSubmitInfo si{};
  si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  si.commandBufferCount = 1u;
  si.pCommandBuffers = &v.cmd;
  REQUIRE(vkQueueSubmit(v.queue, 1u, &si, nullptr) == VK_SUCCESS);
  REQUIRE(vkQueueWaitIdle(v.queue) == VK_SUCCESS);
}

// One submit that copies every host buffer into its device-local twin.
void vk_upload(const VkRig& v, const VkBuf* host, VkBuf* dev, uint32_t n) {
  VkCommandBufferBeginInfo bi{};
  bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  REQUIRE(vkBeginCommandBuffer(v.cmd, &bi) == VK_SUCCESS);
  for (uint32_t i = 0u; i < n; ++i) {
    VkBufferCopy rc{0, 0, host[i].bytes};
    vkCmdCopyBuffer(v.cmd, host[i].buf, dev[i].buf, 1u, &rc);
  }
  REQUIRE(vkEndCommandBuffer(v.cmd) == VK_SUCCESS);
  VkSubmitInfo si{};
  si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  si.commandBufferCount = 1u;
  si.pCommandBuffers = &v.cmd;
  REQUIRE(vkQueueSubmit(v.queue, 1u, &si, nullptr) == VK_SUCCESS);
  REQUIRE(vkQueueWaitIdle(v.queue) == VK_SUCCESS);
}

void vk_bind_buffers(const VkRig& v, const VkBuf* bufs, uint32_t n) {
  VkDescriptorBufferInfo dbi[4]{};
  VkWriteDescriptorSet writes[4]{};
  for (uint32_t i = 0u; i < n; ++i) {
    dbi[i] = {bufs[i].buf, 0, VK_WHOLE_SIZE};
    writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[i].dstSet = v.dset;
    writes[i].dstBinding = i;
    writes[i].descriptorCount = 1u;
    writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[i].pBufferInfo = &dbi[i];
  }
  vkUpdateDescriptorSets(v.device, n, writes, 0u, nullptr);
}

// One dispatch. decode modes (0-6): grid (1, ntiles) — one workgroup of
// 64 lanes per tile. fused modes (7-13): grid (ceil(ntc/64), n_rows).
// `repeats` records the dispatch inside one submit — the bench's loop.
void vk_dispatch(const VkRig& v, uint32_t n_rows, uint32_t n_cols,
                 uint32_t mode, uint32_t unit_bits, uint32_t repeats = 1u) {
  VkCommandBufferBeginInfo bi{};
  bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  REQUIRE(vkBeginCommandBuffer(v.cmd, &bi) == VK_SUCCESS);
  vkCmdBindPipeline(v.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, v.pipeline);
  vkCmdBindDescriptorSets(v.cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                          v.pipeline_layout, 0u, 1u, &v.dset, 0u, nullptr);
  const uint32_t push[4] = {n_rows, n_cols, mode, unit_bits};
  vkCmdPushConstants(v.cmd, v.pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                     0u, sizeof(push), push);
  const uint32_t ntc = n_cols / 16u;
  const uint32_t ntiles = (n_rows / 16u) * ntc;
  for (uint32_t i = 0u; i < repeats; ++i) {
    if (mode < 7u || mode >= 14u) {
      vkCmdDispatch(v.cmd, 1u, ntiles, 1u);
    } else {
      vkCmdDispatch(v.cmd, (ntc + 63u) / 64u, n_rows, 1u);
    }
  }
  REQUIRE(vkEndCommandBuffer(v.cmd) == VK_SUCCESS);
  VkSubmitInfo si{};
  si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  si.commandBufferCount = 1u;
  si.pCommandBuffers = &v.cmd;
  REQUIRE(vkQueueSubmit(v.queue, 1u, &si, nullptr) == VK_SUCCESS);
  REQUIRE(vkQueueWaitIdle(v.queue) == VK_SUCCESS);
}

// ---- Payload: random tile streams + deterministic s_row + x ----

struct Payload {
  std::vector<uint32_t> idx, scales, out;
  std::vector<float> x;
  uint32_t ntiles, ntc;
};

Payload make_payload(uint32_t n_rows, uint32_t n_cols, uint32_t ct,
                     std::mt19937& rng) {
  Payload p;
  p.ntc = n_cols / 16u;
  p.ntiles = (n_rows / 16u) * p.ntc;
  const uint32_t W = kCodes[ct].W;
  p.idx.assign(static_cast<size_t>(p.ntiles) * W, 0u);
  for (auto& w : p.idx) {
    w = rng();
  }
  p.scales.assign(n_rows / 2u, 0u);
  for (uint32_t r = 0u; r < n_rows; ++r) {
    const uint16_t h = f32_to_f16(0.25f + float(r % 8u) * 0.125f);
    p.scales[r >> 1u] |= static_cast<uint32_t>(h) << ((r & 1u) * 16u);
  }
  p.out.assign(static_cast<size_t>(n_rows) * n_cols, 0xDEADBEEFu);
  p.x.assign(n_cols, 0.0f);
  for (uint32_t i = 0u; i < n_cols; ++i) {
    p.x[i] = static_cast<float>(static_cast<int>(i % 17u) - 8) * 0.125f;
  }
  return p;
}

// Host-decode the payload matrix into w~ (rotated basis).
void host_decode_matrix(const Payload& p, uint32_t n_rows, uint32_t n_cols,
                        uint32_t ct, float unit, float* w) {
  const CodeType& c = kCodes[ct];
  std::vector<uint8_t> q(256);
  for (uint32_t tile = 0u; tile < p.ntiles; ++tile) {
    decode_ring(c, p.idx.data() + tile * c.W, 256, q.data());
    const uint32_t ti = tile / p.ntc, tj = tile % p.ntc;
    for (uint32_t pv = 0u; pv < 256u; ++pv) {
      const uint32_t gr = ti * 16u + pv / 16u;
      const uint32_t gc = tj * 16u + pv % 16u;
      const float s = f16_to_f32(
          static_cast<uint16_t>(p.scales[gr >> 1u] >> ((gr & 1u) * 16u)));
      w[gr * n_cols + gc] = packed_weight(c, q[pv], unit, s);
    }
  }
}

bool fused_mode(uint32_t mode) { return mode >= 7u; }

}  // namespace

TEST_CASE("fitq reference: the host port reproduces all 19 FORMAT.md 6.8 vectors") {
  auto vecs = parse_vectors();
  REQUIRE(vecs.size() == 19u);
  for (const auto& vec : vecs) {
    const CodeType* c = nullptr;
    for (const auto& k : kCodes) {
      if (vec.code == k.name) c = &k;
    }
    REQUIRE(c != nullptr);
    std::vector<uint8_t> q(vec.ring);
    decode_ring(*c, vec.words.data(), (int)vec.ring, q.data());
    for (uint32_t i = 0u; i < vec.q.size(); ++i) {
      CHECK(q[i] == vec.q[i]);
    }
    uint64_t sum = 0u;
    uint32_t check = 0u;
    for (uint32_t p = 0u; p < vec.ring; ++p) {
      sum += q[p];
      check += (p + 1u) * q[p];
    }
    CHECK(sum == vec.sum);
    CHECK(check == vec.check);
    if (vec.has_unit) {
      float unit, s;
      std::memcpy(&unit, &vec.unit_bits, 4u);
      s = f16_to_f32(static_cast<uint16_t>(vec.srow));
      for (uint32_t p = 0u; p < 8u; ++p) {
        CHECK(f32_to_bits(packed_weight(*c, q[p], unit, s)) == vec.wbits[p]);
      }
    }
    MESSAGE(vec.code, " ring ", vec.ring, ": sum ", sum, " check ok");
  }
}

TEST_CASE("fitq_deq: the Vulkan tile decode is bit-exact vs the 6.8 vectors") {
  VkRig v;
  if (!vk_init(v)) {
    return;
  }
  auto vecs = parse_vectors();
  VkBuf bufs[4];
  const VkDeviceSize szs[4] = {48u * 4u, 16u * 4u, 16u * 16u * 4u, 16u * 4u};
  for (uint32_t i = 0u; i < 4u; ++i) {
    vk_make_buffer(v, szs[i], bufs[i]);
  }
  vk_bind_buffers(v, bufs, 4u);

  uint32_t n_tile_vecs = 0u;
  for (const auto& vec : vecs) {
    if (vec.ring != 256u || !vec.has_unit) continue;
    uint32_t ct = 8u;
    for (uint32_t k = 0u; k < 7u; ++k) {
      if (vec.code == kCodes[k].name) ct = k;
    }
    REQUIRE(ct < 7u);
    const CodeType& c = kCodes[ct];
    std::memcpy(bufs[0].map, vec.words.data(), c.W * 4u);
    uint32_t spair = static_cast<uint32_t>(vec.srow) |
                     (static_cast<uint32_t>(vec.srow) << 16u);
    for (uint32_t i = 0u; i < 8u; ++i) {
      reinterpret_cast<uint32_t*>(bufs[1].map)[i] = spair;
    }
    std::memset(bufs[2].map, 0xEE, bufs[2].bytes);

    vk_dispatch(v, 16u, 16u, ct, vec.unit_bits);

    const uint32_t* got = reinterpret_cast<const uint32_t*>(bufs[2].map);
    float unit;
    std::memcpy(&unit, &vec.unit_bits, 4u);
    const float s = f16_to_f32(static_cast<uint16_t>(vec.srow));
    std::vector<uint8_t> q(256);
    decode_ring(c, vec.words.data(), 256, q.data());
    uint32_t mismatches = 0u;
    for (uint32_t p = 0u; p < 256u; ++p) {
      const uint32_t expect =
          f32_to_bits(packed_weight(c, q[p], unit, s));
      if (got[p] != expect) ++mismatches;
      if (p < 8u) {
        CHECK(got[p] == vec.wbits[p]);
      }
    }
    CHECK(mismatches == 0u);
    MESSAGE(vec.code, " tile: 256 rotated weights bit-exact (",
            mismatches, " mismatches)");
    ++n_tile_vecs;
  }
  CHECK(n_tile_vecs == 7u);
}

TEST_CASE("fitq_deq: decode + fused GEMV vs host on random matrices") {
  VkRig v;
  if (!vk_init(v)) {
    return;
  }
  constexpr uint32_t kN = 64u, kK = 256u;  // rows, cols
  std::mt19937 rng(0xF17u);

  VkBuf bufs[4];
  const uint32_t max_tiles = (kN / 16u) * (kK / 16u);
  const VkDeviceSize szs[4] = {max_tiles * 48u * 4u, (kN / 2u) * 4u,
                               kN * kK * 4u, kK * 4u};
  for (uint32_t i = 0u; i < 4u; ++i) {
    vk_make_buffer(v, szs[i], bufs[i]);
  }
  vk_bind_buffers(v, bufs, 4u);

  std::vector<float> wref(kN * kK);
  for (uint32_t mode = 0u; mode < 14u; ++mode) {
    const uint32_t ct = mode % 7u;
    const CodeType& c = kCodes[ct];
    auto p = make_payload(kN, kK, ct, rng);
    std::memcpy(bufs[0].map, p.idx.data(), p.idx.size() * 4u);
    std::memcpy(bufs[1].map, p.scales.data(), p.scales.size() * 4u);
    std::memcpy(bufs[3].map, p.x.data(), p.x.size() * 4u);
    std::memset(bufs[2].map, 0xEE, bufs[2].bytes);
    float unit;
    std::memcpy(&unit, &c.unit_bits, 4u);
    host_decode_matrix(p, kN, kK, ct, unit, wref.data());

    vk_dispatch(v, kN, kK, mode, c.unit_bits);

    const uint32_t ntc = p.ntc;
    const uint32_t ncols_out = fused_mode(mode) ? ntc : kK;
    uint32_t mismatches = 0u, max_ulp = 0u;
    float max_rel = 0.0f;
    for (uint32_t r = 0u; r < kN; ++r) {
      for (uint32_t col = 0u; col < ncols_out; ++col) {
        float ref;
        float sabs = 0.0f;
        if (fused_mode(mode)) {
          float acc = 0.0f;
          for (uint32_t i = 0u; i < 16u; ++i) {
            const float t = p.x[col * 16u + i] * wref[r * kK + col * 16u + i];
            acc += t;
            sabs += std::fabs(t);
          }
          ref = acc;
        } else {
          ref = wref[r * kK + col];
        }
        float g;
        const uint32_t oi = r * ncols_out + col;
        std::memcpy(&g, reinterpret_cast<const uint32_t*>(bufs[2].map) + oi,
                    4u);
        const uint32_t u = ulp_diff(g, ref);
        if (u > max_ulp) max_ulp = u;
        if (fused_mode(mode)) {
          const float rel = std::fabs(g - ref) / (sabs + 1e-30f);
          if (rel > max_rel) max_rel = rel;
          if (rel > 1e-5f) ++mismatches;
        } else if (u > 4u) {
          ++mismatches;
        }
      }
    }
    CHECK(mismatches == 0u);
    MESSAGE("mode ", mode, " (", c.name, fused_mode(mode) ? " fused" : "",
            "): compared ", kN * ncols_out,
            " max ulp ", max_ulp, " max scaled err ", max_rel);
  }
}

TEST_CASE("fitq_deq: raw value words r_t match the host codebook decode") {
  VkRig v;
  if (!vk_init(v)) {
    return;
  }
  constexpr uint32_t kN = 16u, kK = 16u;  // one tile
  std::mt19937 rng(0xDEEC0DEu);

  VkBuf bufs[4];
  const VkDeviceSize szs[4] = {48u * 4u, (kN / 2u) * 4u, 64u * 4u, kK * 4u};
  for (uint32_t i = 0u; i < 4u; ++i) {
    vk_make_buffer(v, szs[i], bufs[i]);
  }
  vk_bind_buffers(v, bufs, 4u);

  for (uint32_t ct = 0u; ct < 7u; ++ct) {
    const CodeType& c = kCodes[ct];
    auto p = make_payload(kN, kK, ct, rng);
    std::memcpy(bufs[0].map, p.idx.data(), p.idx.size() * 4u);
    std::memset(bufs[2].map, 0xEE, bufs[2].bytes);

    // mode 14+ct: the shader dumps raw r_t per step
    vk_dispatch(v, kN, kK, 14u + ct, c.unit_bits);

    std::vector<uint8_t> q(256);
    decode_ring(c, p.idx.data(), 256, q.data());
    const uint32_t* got = reinterpret_cast<const uint32_t*>(bufs[2].map);
    uint32_t bad = 0u;
    for (uint32_t t = 0u; t < 64u; ++t) {
      const uint32_t expect = q[4u * t] | (q[4u * t + 1u] << 8u) |
                              (q[4u * t + 2u] << 16u) |
                              (q[4u * t + 3u] << 24u);
      if (got[t] != expect) {
        ++bad;
        if (bad < 5u) {
          MESSAGE("ct", ct, " step ", t, ": got r=0x", std::hex, got[t],
                  std::dec, " expect 0x", std::hex, expect, std::dec);
        }
      }
    }
    CHECK(bad == 0u);

    // split codes only: coarse window x (mode 21+ct) and fine word
    // (mode 28+ct) per step.
    if (c.f_bits == 0u) continue;
    const uint32_t wc = c.Wc;
    vk_dispatch(v, kN, kK, 21u + ct, c.unit_bits);
    std::memset(bufs[2].map, 0, 0);
    uint32_t bx = 0u;
    for (uint32_t t = 0u; t < 64u; ++t) {
      const uint32_t expect =
          ref_window(p.idx.data(), 64u * c.kS_c, (t + 1u) * c.kS_c,
                     (int)c.L);
      if (got[t] != expect) {
        ++bx;
        if (bx < 5u) {
          MESSAGE("ct", ct, " step ", t, " x: got 0x", std::hex, got[t],
                  " expect 0x", expect, std::dec);
        }
      }
    }
    MESSAGE("ct", ct, " coarse window mismatches: ", bx);
    vk_dispatch(v, kN, kK, 28u + ct, c.unit_bits);
    uint32_t bf = 0u;
    for (uint32_t t = 0u; t < 64u; ++t) {
      const uint32_t expect =
          fitq_fine_word(p.idx.data() + wc, (int)t, (int)c.f_bits);
      if (got[t] != expect) {
        ++bf;
        if (bf < 5u) {
          MESSAGE("ct", ct, " step ", t, " fv: got 0x", std::hex, got[t],
                  " expect 0x", expect, std::dec);
        }
      }
    }
    MESSAGE("ct", ct, " fine word mismatches: ", bf);
  }
}

TEST_CASE("fitq bench: tile decode + fused arms per code type") {
  if (!std::getenv("QTIP_BENCH")) {
    MESSAGE("SKIP: set QTIP_BENCH=1 for the timed arm comparison");
    return;
  }
  VkRig v;
  if (!vk_init(v)) {
    return;
  }
  constexpr uint32_t kN = 256u, kK = 4096u, kIters = 100u;
  std::mt19937 rng(0xB60u);

  // Device-local buffers keep the timed dispatches off the PCIe path:
  // host-visible memory on the B60 is ~1000x slower for the write
  // stream. Payloads stage through host buffers once per arm.
  VkBuf staging[4], bufs[4];
  const uint32_t max_tiles = (kN / 16u) * (kK / 16u);
  const VkDeviceSize szs[4] = {max_tiles * 48u * 4u, (kN / 2u) * 4u,
                               kN * kK * 4u, kK * 4u};
  for (uint32_t i = 0u; i < 4u; ++i) {
    vk_make_buffer(v, szs[i], staging[i]);
    vk_make_buffer(v, szs[i], bufs[i], true);
  }
  vk_bind_buffers(v, bufs, 4u);

  const uint32_t order[14] = {0, 3, 6, 7, 10, 13, 13, 10, 7, 6, 3, 0, 2, 12};
  double us_sum[14] = {};
  uint32_t arm_n[14] = {};
  for (uint32_t mode : order) {
    const uint32_t ct = mode % 7u;
    const CodeType& c = kCodes[ct];
    auto p = make_payload(kN, kK, ct, rng);
    std::memcpy(staging[0].map, p.idx.data(), p.idx.size() * 4u);
    std::memcpy(staging[1].map, p.scales.data(), p.scales.size() * 4u);
    std::memcpy(staging[3].map, p.x.data(), p.x.size() * 4u);
    vk_upload(v, staging, bufs, 4u);

    vk_dispatch(v, kN, kK, mode, c.unit_bits);  // warm
    const auto t0 = std::chrono::steady_clock::now();
    vk_dispatch(v, kN, kK, mode, c.unit_bits, kIters);
    const auto t1 = std::chrono::steady_clock::now();
    const double us =
        std::chrono::duration<double, std::micro>(t1 - t0).count() / kIters;
    const uint64_t fetch =
        uint64_t(p.ntiles) * c.W * 4u + uint64_t(kN) * 2u +
        (fused_mode(mode) ? uint64_t(kK) * 4u : 0u);
    const double gbps = double(fetch) / (us * 1e3);
    const double mwps = double(kN) * kK / us;
    us_sum[mode] += us;
    arm_n[mode]++;
    MESSAGE("mode ", mode, " (", c.name, fused_mode(mode) ? " fused" : "",
            "): ", us, " us/dispatch, ", gbps, " GB/s fetched, ", mwps,
            " Mweights/s");
  }
  for (uint32_t mode = 0u; mode < 14u; ++mode) {
    if (arm_n[mode]) {
      MESSAGE("ABBA mean mode ", mode, " (", kCodes[mode % 7u].name,
              fused_mode(mode) ? " fused" : "",
              "): ", us_sum[mode] / arm_n[mode], " us/dispatch");
    }
  }
}
