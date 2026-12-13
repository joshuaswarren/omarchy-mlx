// Copyright 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT
//
// FITQ container end-to-end gate: reads real .fitq files (the pinned
// Morrowmake/fitq conformance fixtures, Apache-2.0), verifies the full
// reader contract (header JSON, payload layout, meta.tensor_sha256,
// meta.signature, meta.weights_sha256), decodes every record, and runs
// the GPU pipeline on B60/lavapipe:
//   packed record -> fitq_deq tile decode -> W~ (rotated basis)
//   -> host fp64 unrotate -> W (original basis)   [golden-checked]
//   -> fitq_rot R_in(x) -> fused GEMV -> R_out^-1 -> y = Wx
// Golden values come from the trimmed conformance EXPECTED.json
// (fixtures/fitq/golden.json): rotated/original f32 sha256 + first16.
// The bench (QTIP_BENCH=1) times the fused arms + rotations at model
// layer dims for a per-token weight-GEMV cost.

#include <vulkan/vulkan.h>

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include <json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <random>
#include <string>
#include <vector>

#include "fitq_deq.h"
#include "fitq_rot.h"

namespace shaders = mlx::core::omarchy::shaders;
using shaders::fitq_deq;
using shaders::fitq_deq_size;
using shaders::fitq_rot;
using shaders::fitq_rot_size;

namespace {

// ---- sha256 (FIPS 180-4) --------------------------------------------------

struct Sha256 {
  uint32_t h[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                   0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
  uint8_t buf[64]{};
  uint64_t len = 0;
  uint32_t nb = 0;

  static uint32_t rr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

  void block(const uint8_t* p) {
    static const uint32_t K[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu,
        0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u,
        0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u,
        0xc19bf174u, 0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
        0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau, 0x983e5152u,
        0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
        0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu,
        0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u,
        0xd6990624u, 0xf40e3585u, 0x106aa070u, 0x19a4c116u, 0x1e376c08u,
        0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu,
        0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
        0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
    uint32_t w[64];
    for (int i = 0; i < 16; ++i)
      w[i] = (uint32_t(p[4 * i]) << 24) | (uint32_t(p[4 * i + 1]) << 16) |
             (uint32_t(p[4 * i + 2]) << 8) | uint32_t(p[4 * i + 3]);
    for (int i = 16; i < 64; ++i) {
      const uint32_t s0 = rr(w[i - 15], 7) ^ rr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      const uint32_t s1 = rr(w[i - 2], 17) ^ rr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5],
             g = h[6], hh = h[7];
    for (int i = 0; i < 64; ++i) {
      const uint32_t S1 = rr(e, 6) ^ rr(e, 11) ^ rr(e, 25);
      const uint32_t ch = (e & f) ^ (~e & g);
      const uint32_t t1 = hh + S1 + ch + K[i] + w[i];
      const uint32_t S0 = rr(a, 2) ^ rr(a, 13) ^ rr(a, 22);
      const uint32_t mj = (a & b) ^ (a & c) ^ (b & c);
      const uint32_t t2 = S0 + mj;
      hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d;
    h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
  }

  void update(const void* data, size_t n) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    len += n;
    while (n > 0) {
      const size_t take = std::min(n, 64 - size_t(nb));
      std::memcpy(buf + nb, p, take);
      nb += uint32_t(take);
      p += take;
      n -= take;
      if (nb == 64) {
        block(buf);
        nb = 0;
      }
    }
  }

  std::string hex() {
    const uint64_t bits = len * 8;
    uint8_t pad = 0x80;
    update(&pad, 1);
    uint8_t z = 0;
    while (nb != 56) update(&z, 1);
    for (int i = 7; i >= 0; --i) {
      uint8_t b = uint8_t(bits >> (8 * i));
      update(&b, 1);
    }
    char out[65];
    for (int i = 0; i < 8; ++i) std::snprintf(out + 8 * i, 9, "%08x", h[i]);
    return std::string(out, 64);
  }
};

std::string sha256_hex(const void* data, size_t n) {
  Sha256 s;
  s.update(data, n);
  return s.hex();
}

uint32_t f32_to_bits(float f) {
  uint32_t b;
  std::memcpy(&b, &f, 4u);
  return b;
}

// ---- fp16 <-> fp32 ----------------------------------------------------------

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
    f = std::ldexp(1024.0f + static_cast<float>(man), int(e) - 25);
  }
  uint32_t bits;
  std::memcpy(&bits, &f, 4u);
  bits |= sign;
  std::memcpy(&f, &bits, 4u);
  return f;
}

// ---- the FITQ code-type table (FORMAT.md 6.1) + normative decoder ----------

struct CodeType {
  const char* name;
  uint32_t L, kS, kS_c, f_bits, is_q2, sc, delta, centre256, W, Wc;
};

const CodeType kCodes[7] = {
    {"t2",   32u, 8u,  0u, 0u, 0u, 0u, 0u, 32347u, 16u, 0u},
    {"t2p5", 32u, 10u, 0u, 0u, 0u, 0u, 0u, 32347u, 20u, 0u},
    {"t3",   32u, 12u, 0u, 0u, 0u, 0u, 0u, 32347u, 24u, 0u},
    {"t3p5", 24u, 0u,  6u, 2u, 1u, 1u, 4u, 5376u,  28u, 12u},
    {"t4",   32u, 0u,  8u, 2u, 0u, 1u, 4u, 7296u,  32u, 16u},
    {"t5",   32u, 0u,  8u, 3u, 0u, 4u, 7u, 29312u, 40u, 16u},
    {"t6",   32u, 0u,  8u, 4u, 0u, 4u, 3u, 28800u, 48u, 16u},
};

int code_index(const std::string& name) {
  for (int i = 0; i < 7; ++i)
    if (name == kCodes[i].name) return i;
  return -1;
}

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

// One ring of nvals values (a 256-value tile or a packedrow piece).
void decode_ring(const CodeType& c, const uint32_t* w, int nvals,
                 uint8_t* q) {
  int n_steps = nvals / 4;
  if (c.f_bits) {
    long B_c = (long)n_steps * (long)c.kS_c;
    int W_c = (int)((B_c + 31L) / 32L);
    const uint32_t* wf = w + W_c;
    for (int t = 0; t < n_steps; t++) {
      uint32_t x = ref_window(w, B_c, (long)(t + 1) * c.kS_c, (int)c.L);
      uint32_t A = x * FITQ_K0[t & 3];
      uint32_t cv = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
      if (!c.is_q2) {
        uint32_t Bq = x * FITQ_K1[t & 3];
        cv += Bq & 0x0F0F0F0Fu;
      }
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

// words per packedrow row for row length d (5.6).
uint32_t row_words(uint32_t d, const CodeType& c) {
  const uint32_t ks_tot = c.f_bits ? c.kS_c + 4u * c.f_bits : c.kS;
  const uint32_t full = d / 256u, r = d % 256u;
  const uint32_t n = r / 4u;
  const uint32_t wt = (n * ks_tot + 31u) / 32u;
  return full * c.W + (r ? wt : 0u);
}

// ---- the container reader --------------------------------------------------

struct TensorRec {
  nlohmann::json rec;
  std::string name;
  const uint8_t* bytes = nullptr;  // -> payload
};

struct FitqFile {
  std::vector<uint8_t> data;
  std::string header_text;
  nlohmann::json header;
  uint64_t payload_off = 0;
  std::map<std::string, TensorRec> tensors;

  const uint8_t* part(const TensorRec& t, const char* part_name,
                      uint64_t* nbytes = nullptr) const {
    const auto& pr = t.rec.at("parts").at(part_name);
    const uint64_t off = pr[0].get<uint64_t>();
    if (nbytes) *nbytes = pr[1].get<uint64_t>();
    return data.data() + payload_off + off;
  }
};

// Span of a JSON value starting at s[i] ('{', '[', '"', or a literal).
size_t json_value_end(const std::string& s, size_t i) {
  if (s[i] == '{') {
    int depth = 0;
    bool in_str = false, esc = false;
    for (; i < s.size(); ++i) {
      char c = s[i];
      if (esc) { esc = false; continue; }
      if (c == '\\' && in_str) { esc = true; continue; }
      if (c == '"') in_str = !in_str;
      if (in_str) continue;
      if (c == '{') ++depth;
      if (c == '}' && --depth == 0) return i + 1;
    }
    return std::string::npos;
  }
  if (s[i] == '"') {
    for (size_t j = i + 1; j < s.size(); ++j) {
      if (s[j] == '\\') { ++j; continue; }
      if (s[j] == '"') return j + 1;
    }
    return std::string::npos;
  }
  return s.find_first_of(",}] \t", i);
}

// The raw stored text of the value for `key` in the object starting at
// obj_start (index of its '{').
std::string json_field_text(const std::string& s, size_t obj_start,
                            const std::string& key) {
  const std::string needle = "\"" + key + "\":";
  size_t i = s.find(needle, obj_start);
  REQUIRE(i != std::string::npos);
  i += needle.size();
  const size_t end = json_value_end(s, i);
  REQUIRE(end != std::string::npos);
  return s.substr(i, end - i);
}

FitqFile fitq_open(const std::string& path) {
  FitqFile f;
  FILE* fp = std::fopen(path.c_str(), "rb");
  REQUIRE(fp != nullptr);
  std::fseek(fp, 0, SEEK_END);
  const long sz = std::ftell(fp);
  std::fseek(fp, 0, SEEK_SET);
  f.data.resize(sz);
  REQUIRE(std::fread(f.data.data(), 1, sz, fp) == size_t(sz));
  std::fclose(fp);

  REQUIRE(sz >= 16);
  REQUIRE(std::memcmp(f.data.data(), "FITQ", 4) == 0);
  uint32_t ver;
  std::memcpy(&ver, f.data.data() + 4, 4);
  REQUIRE(ver == 1u);
  uint64_t H;
  std::memcpy(&H, f.data.data() + 8, 8);
  REQUIRE(16 + H <= uint64_t(sz));
  REQUIRE((16 + H) % 64 == 0);
  f.payload_off = 16 + H;
  // Header text = H bytes minus the trailing 0x20 padding.
  size_t hl = size_t(H);
  while (hl > 0 && f.data[16 + hl - 1] == 0x20) --hl;
  f.header_text.assign(reinterpret_cast<const char*>(f.data.data() + 16), hl);
  f.header = nlohmann::json::parse(f.header_text);

  REQUIRE(f.header.value("format", "") == "FITQ");
  REQUIRE(f.header.value("version", 0) == 1);
  const auto& names = f.header.at("meta").at("names");
  REQUIRE(names.size() == 4u);
  for (const char* k : {"embedding", "experts", "head", "layers"}) {
    REQUIRE(names.contains(k));
    REQUIRE(names[k].get<std::string>().size() > 0u);
  }

  for (const auto& [name, rec] : f.header.at("tensors").items()) {
    TensorRec t;
    t.rec = rec;
    t.name = name;
    t.bytes = f.data.data() + f.payload_off;
    f.tensors[name] = t;
  }

  // Layout rule (3.3): parts in code-point order of tensor then part
  // names, first part at payload 0, each later part at the first
  // multiple of 64 after the previous, gap bytes zero, EOF = last end.
  uint64_t expect = 0;
  for (const auto& [name, t] : f.tensors) {
    for (const auto& [pn, pr] : t.rec.at("parts").items()) {
      const uint64_t off = pr[0].get<uint64_t>();
      const uint64_t nb = pr[1].get<uint64_t>();
      REQUIRE(nb > 0u);
      REQUIRE(off >= expect);
      REQUIRE(off % 64u == 0u);
      for (uint64_t g = expect; g < off; ++g)
        REQUIRE(f.data[f.payload_off + g] == 0u);
      expect = off + nb;
    }
  }
  REQUIRE(f.payload_off + expect == uint64_t(sz));
  return f;
}

// 4.2.1: every record's tensor_sha256 = sha256 of its parts' bytes
// concatenated in code-point order of part names.
void check_integrity(const FitqFile& f) {
  const auto& meta = f.header.at("meta");
  const auto& tsha = meta.at("tensor_sha256");
  REQUIRE(tsha.size() == f.tensors.size());
  for (const auto& [name, t] : f.tensors) {
    Sha256 s;
    for (const auto& [pn, pr] : t.rec.at("parts").items()) {
      const uint64_t off = pr[0].get<uint64_t>();
      const uint64_t nb = pr[1].get<uint64_t>();
      s.update(f.data.data() + f.payload_off + off, nb);
    }
    REQUIRE(s.hex() == tsha.at(name).get<std::string>());
  }
  // signature: sha256 of the header text with the stored 64-hex value
  // of meta.signature replaced by '0' bytes.
  {
    const std::string needle = "\"signature\":\"";
    const size_t i = f.header_text.find(needle);
    REQUIRE(i != std::string::npos);
    REQUIRE(f.header_text.find(needle, i + 1) == std::string::npos);
    std::string sig_text = f.header_text;
    std::fill(sig_text.begin() + i + needle.size(),
              sig_text.begin() + i + needle.size() + 64, '0');
    REQUIRE(sha256_hex(sig_text.data(), sig_text.size()) ==
            meta.at("signature").get<std::string>());
  }
  // weights_sha256 covers {"tensor_sha256":T,"tensors":R} with T, R the
  // stored header text of those two values.
  {
    const size_t meta_obj = f.header_text.find("\"meta\":");
    REQUIRE(meta_obj != std::string::npos);
    const size_t meta_open = f.header_text.find('{', meta_obj + 7);
    const std::string T =
        json_field_text(f.header_text, meta_open, "tensor_sha256");
    const std::string R = json_field_text(f.header_text, 0, "tensors");
    const std::string blob =
        "{\"tensor_sha256\":" + T + ",\"tensors\":" + R + "}";
    REQUIRE(sha256_hex(blob.data(), blob.size()) ==
            meta.at("weights_sha256").get<std::string>());
  }
}

// ---- host decode of every kind ---------------------------------------------

std::vector<uint8_t> sign_bits_host(const uint8_t* bits, uint32_t n) {
  std::vector<uint8_t> s(n);
  const uint32_t* w = reinterpret_cast<const uint32_t*>(bits);
  for (uint32_t i = 0; i < n; ++i) s[i] = (w[i >> 5] >> (i & 31)) & 1u;
  return s;
}

// packed record -> rotated-basis W~ (row-major N x K), spec 6.7 order.
void decode_packed(const FitqFile& f, const TensorRec& t, float* w) {
  const auto& rec = t.rec;
  const uint32_t N = rec.at("shape")[0].get<uint32_t>(),
                         K = rec.at("shape")[1].get<uint32_t>();
  const int ct = code_index(rec.at("code").get<std::string>());
  REQUIRE(ct >= 0);
  const CodeType& c = kCodes[ct];
  const float unit = float(rec.at("unit").get<double>());
  const uint32_t ntc = K / 16u, ntr = N / 16u;
  const uint32_t* streams =
      reinterpret_cast<const uint32_t*>(f.part(t, "streams"));
  const uint16_t* srow =
      reinterpret_cast<const uint16_t*>(f.part(t, "s_row"));
  std::vector<uint8_t> q(256);
  for (uint32_t tile = 0; tile < ntr * ntc; ++tile) {
    decode_ring(c, streams + tile * c.W, 256, q.data());
    const uint32_t ti = tile / ntc, tj = tile % ntc;
    for (uint32_t pv = 0; pv < 256; ++pv) {
      const uint32_t gr = ti * 16u + pv / 16u;
      const uint32_t gc = tj * 16u + pv % 16u;
      const float wq = ((float)q[pv] - float(c.centre256) / 256.0f) * unit;
      w[gr * K + gc] = wq * f16_to_f32(srow[gr]);
    }
  }
}

// packedrow record -> values [R, d], spec 5.6.
void decode_packedrow(const FitqFile& f, const TensorRec& t, float* v) {
  const auto& rec = t.rec;
  const uint32_t R = rec.at("shape")[0].get<uint32_t>(),
                         d = rec.at("shape")[1].get<uint32_t>();
  const int ct = code_index(rec.at("code").get<std::string>());
  REQUIRE(ct >= 0);
  const CodeType& c = kCodes[ct];
  const float unit = float(rec.at("unit").get<double>());
  const uint32_t* streams =
      reinterpret_cast<const uint32_t*>(f.part(t, "streams"));
  const uint16_t* scale =
      reinterpret_cast<const uint16_t*>(f.part(t, "scale"));
  const uint32_t S = row_words(d, c);
  const uint32_t full = d / 256u, r = d % 256u;
  const uint32_t wt = S - full * c.W;
  std::vector<uint8_t> q(256);
  for (uint32_t row = 0; row < R; ++row) {
    const uint32_t* base = streams + row * S;
    const float s = f16_to_f32(scale[row]);
    for (uint32_t pc = 0; pc < full; ++pc) {
      decode_ring(c, base + pc * c.W, 256, q.data());
      for (int i = 0; i < 256; ++i)
        v[row * d + pc * 256 + i] =
            ((float)q[i] - float(c.centre256) / 256.0f) * unit * s;
    }
    if (r) {
      decode_ring(c, base + full * c.W, (int)r, q.data());
      (void)wt;
      for (uint32_t i = 0; i < r; ++i)
        v[row * d + full * 256 + i] =
            ((float)q[i] - float(c.centre256) / 256.0f) * unit * s;
    }
  }
}

// plain8 / int8row / exact -> fp32 values.
void decode_plain8(const FitqFile& f, const TensorRec& t, float* v) {
  const auto& rec = t.rec;
  const uint32_t N = rec.at("shape")[0].get<uint32_t>(),
                         K = rec.at("shape")[1].get<uint32_t>();
  const uint8_t* u = f.part(t, "u8");
  const uint16_t* srow =
      reinterpret_cast<const uint16_t*>(f.part(t, "s_row"));
  for (uint32_t r = 0; r < N; ++r) {
    const float s = f16_to_f32(srow[r]);
    for (uint32_t c = 0; c < K; ++c)
      v[r * K + c] = s * (float(u[r * K + c]) - 128.0f);
  }
}

void decode_int8row(const FitqFile& f, const TensorRec& t, float* v) {
  const auto& rec = t.rec;
  const uint32_t R = rec.at("shape")[0].get<uint32_t>(),
                         d = rec.at("shape")[1].get<uint32_t>();
  const uint8_t* u = f.part(t, "u8");
  const uint16_t* scale =
      reinterpret_cast<const uint16_t*>(f.part(t, "scale"));
  for (uint32_t r = 0; r < R; ++r) {
    const float s = f16_to_f32(scale[r]);
    for (uint32_t c = 0; c < d; ++c)
      v[r * d + c] = s * (float(u[r * d + c]) - 128.0f);
  }
}

void decode_exact(const FitqFile& f, const TensorRec& t, float* v) {
  const auto& rec = t.rec;
  const std::string dt = rec.at("dtype").get<std::string>();
  uint64_t n = 1;
  for (const auto& d : rec.at("shape")) n *= d.get<uint64_t>();
  uint64_t nb;
  const uint8_t* p = f.part(t, "data", &nb);
  if (dt == "F32") {
    std::memcpy(v, p, n * 4);
  } else if (dt == "F16") {
    const uint16_t* h = reinterpret_cast<const uint16_t*>(p);
    for (uint64_t i = 0; i < n; ++i) v[i] = f16_to_f32(h[i]);
  } else if (dt == "BF16") {
    const uint16_t* h = reinterpret_cast<const uint16_t*>(p);
    for (uint64_t i = 0; i < n; ++i) {
      uint32_t b = uint32_t(h[i]) << 16;
      std::memcpy(&v[i], &b, 4);
    }
  } else {
    FAIL("unhandled exact dtype ", dt);
  }
}

// ---- rotation (7.1/7.2): fp64 FWHT, spec order -----------------------------

void fwht_f64(double* x, uint32_t n, uint32_t b) {
  for (uint32_t base = 0; base < n; base += b) {
    for (uint32_t h = 1; h < b; h <<= 1) {
      for (uint32_t i = 0; i < b; i += 2 * h) {
        for (uint32_t k = 0; k < h; ++k) {
          const double a = x[base + i + k], c = x[base + i + h + k];
          x[base + i + k] = a + c;
          x[base + i + h + k] = a - c;
        }
      }
    }
    const double sq = std::sqrt(double(b));
    for (uint32_t i = 0; i < b; ++i) x[base + i] /= sq;
  }
}

// Original basis W = diag(s_out) had_out W~ had_in diag(s_in), fp64 ->
// fp32 once (7.4). Same butterfly order as the reference reader.
void unrotate(const float* wt, uint32_t N, uint32_t K,
              const uint8_t* sig_in, uint32_t rot_in,
              const uint8_t* sig_out, uint32_t rot_out, float* w) {
  std::vector<double> x(wt, wt + size_t(N) * K);
  if (rot_in > 1) {
    for (uint32_t r = 0; r < N; ++r) {
      fwht_f64(x.data() + r * K, K, rot_in);
      for (uint32_t c = 0; c < K; ++c)
        if (sig_in[c]) x[r * K + c] = -x[r * K + c];
    }
  }
  if (rot_out > 1) {
    std::vector<double> xt(size_t(N) * K);
    for (uint32_t r = 0; r < N; ++r)
      for (uint32_t c = 0; c < K; ++c) xt[c * N + r] = x[r * K + c];
    for (uint32_t c = 0; c < K; ++c) {
      fwht_f64(xt.data() + c * N, N, rot_out);
      for (uint32_t r = 0; r < N; ++r)
        if (sig_out[r]) xt[c * N + r] = -xt[c * N + r];
    }
    for (uint32_t r = 0; r < N; ++r)
      for (uint32_t c = 0; c < K; ++c) x[r * K + c] = xt[c * N + r];
  }
  for (size_t i = 0; i < size_t(N) * K; ++i) w[i] = float(x[i]);
}

// f32 FWHT (matches fitq_rot.comp).
void fwht_f32(float* x, uint32_t n, uint32_t b) {
  for (uint32_t base = 0; base < n; base += b) {
    for (uint32_t h = 1; h < b; h <<= 1) {
      for (uint32_t i = 0; i < b; i += 2 * h) {
        for (uint32_t k = 0; k < h; ++k) {
          const float a = x[base + i + k], c = x[base + i + h + k];
          x[base + i + k] = a + c;
          x[base + i + h + k] = a - c;
        }
      }
    }
    const float isq = float(1.0 / std::sqrt(double(b)));
    for (uint32_t i = 0; i < b; ++i) x[base + i] *= isq;
  }
}

// ---- the Vulkan rig (two pipelines on one 4-buffer set layout) -------------

struct VkRig {
  VkInstance instance = nullptr;
  VkPhysicalDevice phy = nullptr;
  VkDevice device = nullptr;
  VkQueue queue = nullptr;
  uint32_t qf = 0;
  VkShaderModule mod_deq = nullptr, mod_rot = nullptr;
  VkDescriptorPool pool = nullptr;
  VkDescriptorSetLayout set_layout = nullptr;
  VkDescriptorSet dset = nullptr;
  VkPipelineLayout pipeline_layout = nullptr;
  VkPipeline pipe_deq = nullptr, pipe_rot = nullptr;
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
  uint32_t ndev = 0;
  vkEnumeratePhysicalDevices(v.instance, &ndev, nullptr);
  if (ndev == 0) {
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
  if (v.phy == nullptr) v.phy = pdevs[0];
  VkPhysicalDeviceProperties phy_props{};
  vkGetPhysicalDeviceProperties(v.phy, &phy_props);
  MESSAGE("the compute device: ", phy_props.deviceName);

  uint32_t nqf = 0;
  vkGetPhysicalDeviceQueueFamilyProperties(v.phy, &nqf, nullptr);
  std::vector<VkQueueFamilyProperties> qfs(nqf);
  vkGetPhysicalDeviceQueueFamilyProperties(v.phy, &nqf, qfs.data());
  v.qf = nqf;
  for (uint32_t i = 0; i < nqf; ++i)
    if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { v.qf = i; break; }
  REQUIRE(v.qf < nqf);
  const float prio = 1.0f;
  VkDeviceQueueCreateInfo qc{};
  qc.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
  qc.queueFamilyIndex = v.qf;
  qc.queueCount = 1;
  qc.pQueuePriorities = &prio;
  VkDeviceCreateInfo dc{};
  dc.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
  dc.queueCreateInfoCount = 1;
  dc.pQueueCreateInfos = &qc;
  REQUIRE(vkCreateDevice(v.phy, &dc, nullptr, &v.device) == VK_SUCCESS);
  vkGetDeviceQueue(v.device, v.qf, 0, &v.queue);

  VkShaderModuleCreateInfo smi{};
  smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
  smi.codeSize = fitq_deq_size;
  smi.pCode = reinterpret_cast<const uint32_t*>(fitq_deq);
  REQUIRE(vkCreateShaderModule(v.device, &smi, nullptr, &v.mod_deq) ==
          VK_SUCCESS);
  smi.codeSize = fitq_rot_size;
  smi.pCode = reinterpret_cast<const uint32_t*>(fitq_rot);
  REQUIRE(vkCreateShaderModule(v.device, &smi, nullptr, &v.mod_rot) ==
          VK_SUCCESS);

  VkDescriptorPoolSize ps[4]{};
  for (auto& p : ps) {
    p.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    p.descriptorCount = 1;
  }
  VkDescriptorPoolCreateInfo pi{};
  pi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
  pi.maxSets = 1;
  pi.poolSizeCount = 4;
  pi.pPoolSizes = ps;
  REQUIRE(vkCreateDescriptorPool(v.device, &pi, nullptr, &v.pool) ==
          VK_SUCCESS);
  VkDescriptorSetLayoutBinding lb[4]{};
  for (uint32_t i = 0; i < 4; ++i) {
    lb[i].binding = i;
    lb[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    lb[i].descriptorCount = 1;
    lb[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  }
  VkDescriptorSetLayoutCreateInfo li{};
  li.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  li.bindingCount = 4;
  li.pBindings = lb;
  REQUIRE(vkCreateDescriptorSetLayout(v.device, &li, nullptr,
                                    &v.set_layout) == VK_SUCCESS);
  VkPushConstantRange pcr{};
  pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  pcr.offset = 0;
  pcr.size = 16;
  VkPipelineLayoutCreateInfo pli{};
  pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  pli.setLayoutCount = 1;
  pli.pSetLayouts = &v.set_layout;
  pli.pushConstantRangeCount = 1;
  pli.pPushConstantRanges = &pcr;
  REQUIRE(vkCreatePipelineLayout(v.device, &pli, nullptr,
                               &v.pipeline_layout) == VK_SUCCESS);
  VkComputePipelineCreateInfo cpi[2]{};
  for (int i = 0; i < 2; ++i) {
    cpi[i].sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpi[i].stage.sType =
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi[i].stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpi[i].stage.module = i ? v.mod_rot : v.mod_deq;
    cpi[i].stage.pName = "main";
    cpi[i].layout = v.pipeline_layout;
  }
  VkPipeline pipes[2];
  REQUIRE(vkCreateComputePipelines(v.device, nullptr, 2, cpi, nullptr,
                                 pipes) == VK_SUCCESS);
  v.pipe_deq = pipes[0];
  v.pipe_rot = pipes[1];
  VkDescriptorSetAllocateInfo dai{};
  dai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
  dai.descriptorPool = v.pool;
  dai.descriptorSetCount = 1;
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
  cbi.commandBufferCount = 1;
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
  for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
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

void vk_bind_buffers(const VkRig& v, const VkBuf* bufs, uint32_t n) {
  VkDescriptorBufferInfo dbi[4]{};
  VkWriteDescriptorSet writes[4]{};
  for (uint32_t i = 0; i < n; ++i) {
    dbi[i] = {bufs[i].buf, 0, VK_WHOLE_SIZE};
    writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[i].dstSet = v.dset;
    writes[i].dstBinding = i;
    writes[i].descriptorCount = 1;
    writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[i].pBufferInfo = &dbi[i];
  }
  vkUpdateDescriptorSets(v.device, n, writes, 0, nullptr);
}

double vk_submit_timed(const VkRig& v, VkPipeline pipe,
                       const uint32_t push[4], uint32_t gx, uint32_t gy,
                       uint32_t repeats = 1) {
  const auto t0 = std::chrono::steady_clock::now();
  VkCommandBufferBeginInfo bi{};
  bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  REQUIRE(vkBeginCommandBuffer(v.cmd, &bi) == VK_SUCCESS);
  vkCmdBindPipeline(v.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
  vkCmdBindDescriptorSets(v.cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                          v.pipeline_layout, 0, 1, &v.dset, 0, nullptr);
  vkCmdPushConstants(v.cmd, v.pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                     0, 16, push);
  for (uint32_t i = 0; i < repeats; ++i) vkCmdDispatch(v.cmd, gx, gy, 1);
  REQUIRE(vkEndCommandBuffer(v.cmd) == VK_SUCCESS);
  VkSubmitInfo si{};
  si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  si.commandBufferCount = 1;
  si.pCommandBuffers = &v.cmd;
  REQUIRE(vkQueueSubmit(v.queue, 1, &si, nullptr) == VK_SUCCESS);
  REQUIRE(vkQueueWaitIdle(v.queue) == VK_SUCCESS);
  return std::chrono::duration<double, std::micro>(
             std::chrono::steady_clock::now() - t0)
      .count();
}

void vk_dispatch_deq(const VkRig& v, uint32_t n_rows, uint32_t n_cols,
                     uint32_t mode, float unit) {
  uint32_t ub;
  std::memcpy(&ub, &unit, 4);
  const uint32_t push[4] = {n_rows, n_cols, mode, ub};
  const uint32_t ntc = n_cols / 16u;
  const uint32_t ntiles = (n_rows / 16u) * ntc;
  if (mode < 7u) {
    vk_submit_timed(v, v.pipe_deq, push, 1, ntiles);
  } else {
    vk_submit_timed(v, v.pipe_deq, push, (ntc + 63u) / 64u, n_rows);
  }
}

double vk_dispatch_rot(const VkRig& v, uint32_t n, uint32_t block,
                       uint32_t inverse, uint32_t repeats = 1) {
  const uint32_t push[4] = {n, block, inverse, 0u};
  return vk_submit_timed(v, v.pipe_rot, push, n / block, 1, repeats);
}

// ---- golden access ---------------------------------------------------------

const nlohmann::json& golden_for(const nlohmann::json& g,
                                 const std::string& file,
                                 const std::string& tensor) {
  return g.at("files").at(file).at("tensors").at(tensor);
}

std::string sha256_f32(const float* v, size_t n) {
  return sha256_hex(v, n * 4);
}

std::vector<float> first_of(const nlohmann::json& g, const char* key) {
  std::vector<float> out;
  for (const auto& x : g.at(key)) {
    if (x.is_string()) {
      const std::string s = x.get<std::string>();
      if (s == "nan") { out.push_back(NAN); continue; }
      if (s == "inf") { out.push_back(INFINITY); continue; }
      if (s == "-inf") { out.push_back(-INFINITY); continue; }
    }
    out.push_back(float(x.get<double>()));
  }
  return out;
}

void check_first16(const float* v, const std::vector<float>& want,
                   const char* what) {
  CAPTURE(what);
  REQUIRE(want.size() <= 16u);
  for (size_t i = 0; i < want.size(); ++i) {
    if (std::isnan(want[i])) {
      CHECK(std::isnan(v[i]));
    } else {
      CHECK(f32_to_bits(v[i]) == f32_to_bits(want[i]));
    }
  }
}

}  // namespace

TEST_CASE("fitq reader: header, layout and integrity on the golden files") {
  REQUIRE(sha256_hex("abc", 3) ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
  for (const char* fn : {"rows.fitq", "ends.fitq", "drafter.fitq"}) {
    CAPTURE(fn);
    const FitqFile f = fitq_open(std::string(FITQ_FIXTURES_DIR) + "/" + fn);
    check_integrity(f);
  }
}

TEST_CASE("fitq container: every record decodes to the golden values") {
  const std::string dir = std::string(FITQ_FIXTURES_DIR);
  std::ifstream golden_ifs(dir + "/golden.json");
  const nlohmann::json golden = nlohmann::json::parse(golden_ifs);

  for (const char* fn : {"rows.fitq", "ends.fitq", "drafter.fitq"}) {
    CAPTURE(fn);
    const FitqFile f = fitq_open(dir + "/" + fn);
    for (const auto& [name, t] : f.tensors) {
      const auto& g = golden_for(golden, fn, name);
      const std::string kind = t.rec.at("kind").get<std::string>();
      CAPTURE(name);
      CAPTURE(kind);
      if (kind == "signs") {
        const uint32_t n = t.rec.at("n").get<uint32_t>();
        const auto s = sign_bits_host(f.part(t, "bits"), n);
        Sha256 h;
        h.update(s.data(), s.size());
        CHECK(h.hex() == g.at("neg_sha256").get<std::string>());
        for (size_t i = 0; i < 16 && i < n; ++i)
          CHECK(int(s[i]) == g.at("first16_neg")[i].get<int>());
        continue;
      }
      const auto& shp = t.rec.at("shape");
      uint64_t n = 1;
      for (const auto& d : shp) n *= d.get<uint64_t>();
      std::vector<float> v(n);
      if (kind == "packed") decode_packed(f, t, v.data());
      else if (kind == "packedrow") decode_packedrow(f, t, v.data());
      else if (kind == "plain8") decode_plain8(f, t, v.data());
      else if (kind == "int8row") decode_int8row(f, t, v.data());
      else if (kind == "exact") decode_exact(f, t, v.data());
      else FAIL("unknown kind ", kind);
      if (kind == "packed" || kind == "plain8") {
        CHECK(sha256_f32(v.data(), n) ==
              g.at("rotated_f32_sha256").get<std::string>());
        check_first16(v.data(), first_of(g, "first16_rotated"), "rotated");
      } else if (kind == "exact") {
        uint64_t nb;
        const uint8_t* raw = f.part(t, "data", &nb);
        CHECK(sha256_hex(raw, nb) == g.at("raw_sha256").get<std::string>());
        continue;
      } else {
        CHECK(sha256_f32(v.data(), n) ==
              g.at("values_f32_sha256").get<std::string>());
        check_first16(v.data(), first_of(g, "first16"), "values");
      }
    }
  }
}

TEST_CASE("fitq_deq GPU: packed records decode bit-exact vs host + golden") {
  VkRig v;
  if (!vk_init(v)) return;
  const std::string dir = std::string(FITQ_FIXTURES_DIR);
  std::ifstream golden_ifs(dir + "/golden.json");
  const nlohmann::json golden = nlohmann::json::parse(golden_ifs);

  for (const char* fn : {"ends.fitq", "drafter.fitq"}) {
    CAPTURE(fn);
    const FitqFile f = fitq_open(dir + "/" + fn);
    for (const auto& [name, t] : f.tensors) {
      if (t.rec.at("kind").get<std::string>() != "packed") continue;
      CAPTURE(name);
      const uint32_t N = t.rec.at("shape")[0].get<uint32_t>(),
                         K = t.rec.at("shape")[1].get<uint32_t>();
      const int ct = code_index(t.rec.at("code").get<std::string>());
      const float unit = float(t.rec.at("unit").get<double>());
      const uint32_t ntiles = (N / 16u) * (K / 16u);
      uint64_t nb;
      const uint8_t* streams = f.part(t, "streams", &nb);
      const uint8_t* srow = f.part(t, "s_row");

      VkBuf b_idx, b_sc, b_out, b_x;
      vk_make_buffer(v, nb, b_idx);
      vk_make_buffer(v, 2 * N, b_sc);
      vk_make_buffer(v, 4ull * N * K, b_out);
      vk_make_buffer(v, 4 * K, b_x);
      std::memcpy(b_idx.map, streams, nb);
      std::memcpy(b_sc.map, srow, 2 * N);
      const VkBuf bufs[4] = {b_idx, b_sc, b_out, b_x};
      vk_bind_buffers(v, bufs, 4);
      vk_dispatch_deq(v, N, K, uint32_t(ct), unit);

      const float* got = static_cast<const float*>(b_out.map);
      const auto& g = golden_for(golden, fn, name);
      CHECK(sha256_f32(got, size_t(N) * K) ==
            g.at("rotated_f32_sha256").get<std::string>());
      check_first16(got, first_of(g, "first16_rotated"), "rotated");

      std::vector<float> wh(size_t(N) * K);
      decode_packed(f, t, wh.data());
      CHECK(std::memcmp(got, wh.data(), 4ull * N * K) == 0);
      (void)ntiles;
      vkDestroyBuffer(v.device, b_idx.buf, nullptr);
      vkDestroyBuffer(v.device, b_sc.buf, nullptr);
      vkDestroyBuffer(v.device, b_out.buf, nullptr);
      vkDestroyBuffer(v.device, b_x.buf, nullptr);
      vkFreeMemory(v.device, b_idx.mem, nullptr);
      vkFreeMemory(v.device, b_sc.mem, nullptr);
      vkFreeMemory(v.device, b_out.mem, nullptr);
      vkFreeMemory(v.device, b_x.mem, nullptr);
    }
  }
}

TEST_CASE("fitq unrotate: original basis matches the golden fp32 sha256") {
  const std::string dir = std::string(FITQ_FIXTURES_DIR);
  std::ifstream golden_ifs(dir + "/golden.json");
  const nlohmann::json golden = nlohmann::json::parse(golden_ifs);

  for (const char* fn : {"ends.fitq", "drafter.fitq"}) {
    CAPTURE(fn);
    const FitqFile f = fitq_open(dir + "/" + fn);
    for (const auto& [name, t] : f.tensors) {
      const std::string kind = t.rec.at("kind").get<std::string>();
      if (kind != "packed" && kind != "plain8") continue;
      CAPTURE(name);
      const uint32_t N = t.rec.at("shape")[0].get<uint32_t>(),
                         K = t.rec.at("shape")[1].get<uint32_t>();
      const uint32_t rot_in = t.rec.value("rot_in", 1);
      const uint32_t rot_out = t.rec.value("rot_out", 1);

      std::vector<float> wt(size_t(N) * K), w(size_t(N) * K);
      if (kind == "packed") decode_packed(f, t, wt.data());
      else decode_plain8(f, t, wt.data());

      std::vector<uint8_t> sig_in(K, 0), sig_out(N, 0);
      if (rot_in > 1) {
        const auto& sn = t.rec.at("sign_in").get<std::string>();
        sig_in = sign_bits_host(f.part(f.tensors.at(sn), "bits"), K);
      }
      if (rot_out > 1)
        sig_out = sign_bits_host(f.part(t, "out_signs"), N);

      unrotate(wt.data(), N, K, sig_in.data(), rot_in, sig_out.data(),
               rot_out, w.data());
      const auto& g = golden_for(golden, fn, name);
      // 7.4 conformance is rowwise |mine - ref| <= 2^-22 * max|ref row|,
      // not bit equality: the golden blobs come from a different fp64
      // summation order, and fp64 cancellation residue differs at ~1e-18.
      const std::string blob_path = dir + "/orig/" +
          std::string(fn).substr(0, std::string(fn).size() - 5) + "__" + name +
          ".f32";
      std::ifstream blob_ifs(blob_path, std::ios::binary);
      REQUIRE(blob_ifs.good());
      std::vector<float> ref(size_t(N) * K);
      blob_ifs.read(reinterpret_cast<char*>(ref.data()),
                    std::streamsize(ref.size() * 4));
      // The blob is bound to the golden manifest by its own sha.
      CHECK(sha256_f32(ref.data(), ref.size()) ==
            g.at("orig_f32_sha256").get<std::string>());
      for (uint32_t r = 0; r < N; ++r) {
        double max_err = 0, max_ref = 0;
        for (uint32_t c = 0; c < K; ++c) {
          max_err =
              std::max(max_err, std::abs(double(w[size_t(r) * K + c]) -
                                       double(ref[size_t(r) * K + c])));
          max_ref = std::max(max_ref,
                             std::abs(double(ref[size_t(r) * K + c])));
        }
        CAPTURE(r);
        CHECK(max_err <= 0x1p-22 * max_ref);
      }
      check_first16(w.data(), first_of(g, "first16_orig"), "orig");
    }
  }
}

TEST_CASE("fitq end-to-end: R_in -> fused GEMV -> R_out^-1 vs host Wx") {
  VkRig v;
  if (!vk_init(v)) return;
  const std::string dir = std::string(FITQ_FIXTURES_DIR);
  const FitqFile f = fitq_open(dir + "/ends.fitq");
  std::mt19937 rng(0xF17u);

  for (const auto& [name, t] : f.tensors) {
    if (t.rec.at("kind").get<std::string>() != "packed") continue;
    CAPTURE(name);
    const uint32_t N = t.rec.at("shape")[0].get<uint32_t>(),
                         K = t.rec.at("shape")[1].get<uint32_t>();
    const int ct = code_index(t.rec.at("code").get<std::string>());
    const float unit = float(t.rec.at("unit").get<double>());
    const uint32_t ntc = K / 16u;
    const uint32_t rot_in = t.rec.value("rot_in", 1);
    const uint32_t rot_out = t.rec.value("rot_out", 1);

    std::vector<uint8_t> sig_in(K, 0), sig_out(N, 0);
    if (rot_in > 1) {
      const auto& sn = t.rec.at("sign_in").get<std::string>();
      sig_in = sign_bits_host(f.part(f.tensors.at(sn), "bits"), K);
    }
    if (rot_out > 1)
      sig_out = sign_bits_host(f.part(t, "out_signs"), N);

    // input activation
    std::vector<float> x(K);
    for (auto& xi : x) xi = float(rng() % 33 - 16) * 0.0625f;

    // --- GPU path: x~ = R_in(x); partials = W~ x~; y = R_out^-1(sum)
    std::vector<float> xr = x;
    VkBuf b_x, b_sg, b_xr, b_out;
    vk_make_buffer(v, 4 * K, b_x);
    vk_make_buffer(v, 4 * ((K + 31) / 32), b_sg);
    vk_make_buffer(v, 4 * K, b_xr);
    std::memcpy(b_x.map, x.data(), 4 * K);
    std::memset(b_sg.map, 0, b_sg.bytes);
    if (rot_in > 1)
      for (uint32_t i = 0; i < K; ++i)
        if (sig_in[i])
          static_cast<uint32_t*>(b_sg.map)[i >> 5] |= 1u << (i & 31);
    VkBuf rot_bufs[4] = {b_x, b_sg, b_xr, b_x};
    vk_bind_buffers(v, rot_bufs, 4);
    if (rot_in > 1) {
      vk_dispatch_rot(v, K, rot_in, 0);
      xr.assign(static_cast<float*>(b_xr.map),
                static_cast<float*>(b_xr.map) + K);
    }

    uint64_t nb;
    const uint8_t* streams = f.part(t, "streams", &nb);
    const uint8_t* srow = f.part(t, "s_row");
    VkBuf b_idx, b_sc, b_part;
    vk_make_buffer(v, nb, b_idx);
    vk_make_buffer(v, 2 * N, b_sc);
    vk_make_buffer(v, 4ull * N * ntc, b_part);
    std::memcpy(b_idx.map, streams, nb);
    std::memcpy(b_sc.map, srow, 2 * N);
    std::memcpy(b_x.map, xr.data(), 4 * K);
    VkBuf deq_bufs[4] = {b_idx, b_sc, b_part, b_x};
    vk_bind_buffers(v, deq_bufs, 4);
    vk_dispatch_deq(v, N, K, uint32_t(7 + ct), unit);

    std::vector<float> yr(N);
    const float* partial = static_cast<const float*>(b_part.map);
    for (uint32_t r = 0; r < N; ++r) {
      float a = 0;
      for (uint32_t j = 0; j < ntc; ++j) a += partial[r * ntc + j];
      yr[r] = a;
    }

    std::vector<float> y = yr;
    if (rot_out > 1) {
      VkBuf b_yi, b_sgo, b_yo;
      vk_make_buffer(v, 4 * N, b_yi);
      vk_make_buffer(v, 4 * ((N + 31) / 32), b_sgo);
      vk_make_buffer(v, 4 * N, b_yo);
      std::memcpy(b_yi.map, yr.data(), 4 * N);
      std::memset(b_sgo.map, 0, b_sgo.bytes);
      for (uint32_t i = 0; i < N; ++i)
        if (sig_out[i])
          static_cast<uint32_t*>(b_sgo.map)[i >> 5] |= 1u << (i & 31);
      VkBuf rb[4] = {b_yi, b_sgo, b_yo, b_yi};
      vk_bind_buffers(v, rb, 4);
      vk_dispatch_rot(v, N, rot_out, 1);
      y.assign(static_cast<float*>(b_yo.map),
               static_cast<float*>(b_yo.map) + N);
      vkDestroyBuffer(v.device, b_yi.buf, nullptr);
      vkDestroyBuffer(v.device, b_sgo.buf, nullptr);
      vkDestroyBuffer(v.device, b_yo.buf, nullptr);
      vkFreeMemory(v.device, b_yi.mem, nullptr);
      vkFreeMemory(v.device, b_sgo.mem, nullptr);
      vkFreeMemory(v.device, b_yo.mem, nullptr);
    }

    // --- host reference: W (fp64 unrotate) x, fp32 per spec margins
    std::vector<float> wt(size_t(N) * K), w(size_t(N) * K);
    decode_packed(f, t, wt.data());
    unrotate(wt.data(), N, K, sig_in.data(), rot_in, sig_out.data(),
             rot_out, w.data());
    double max_err = 0, max_sabs = 0;
    for (uint32_t r = 0; r < N; ++r) {
      double acc = 0, sabs = 0;
      for (uint32_t c = 0; c < K; ++c) {
        acc += double(x[c]) * w[r * K + c];
        sabs += std::abs(double(x[c]) * w[r * K + c]);
      }
      max_err = std::max(max_err, std::abs(acc - double(y[r])));
      max_sabs = std::max(max_sabs, sabs);
      CHECK(std::abs(acc - double(y[r])) <= 1e-5 * sabs + 1e-12);
    }
    MESSAGE(name, ": e2e max|err| ", max_err, " vs 1e-5*max_sabs ",
            1e-5 * max_sabs);

    vkDestroyBuffer(v.device, b_x.buf, nullptr);
    vkDestroyBuffer(v.device, b_sg.buf, nullptr);
    vkDestroyBuffer(v.device, b_xr.buf, nullptr);
    vkDestroyBuffer(v.device, b_idx.buf, nullptr);
    vkDestroyBuffer(v.device, b_sc.buf, nullptr);
    vkDestroyBuffer(v.device, b_part.buf, nullptr);
    vkFreeMemory(v.device, b_x.mem, nullptr);
    vkFreeMemory(v.device, b_sg.mem, nullptr);
    vkFreeMemory(v.device, b_xr.mem, nullptr);
    vkFreeMemory(v.device, b_idx.mem, nullptr);
    vkFreeMemory(v.device, b_sc.mem, nullptr);
    vkFreeMemory(v.device, b_part.mem, nullptr);
  }
}

TEST_CASE("fitq rot shader: bit-exact vs host f32 FWHT on all block sizes") {
  VkRig v;
  if (!vk_init(v)) return;
  std::mt19937 rng(0xB60u);
  for (uint32_t n : {64u, 128u, 256u, 512u, 1024u, 2048u, 4096u}) {
    for (uint32_t b = 1; b <= n && b <= 4096; b <<= 1) {
      if (b == 1) continue;
      CAPTURE(n);
      CAPTURE(b);
      std::vector<float> x(n);
      for (auto& xi : x) xi = float(rng() % 129 - 64) * 0.03125f;
      std::vector<uint32_t> bits((n + 31) / 32, 0);
      for (uint32_t i = 0; i < n; ++i)
        if (rng() & 1) bits[i >> 5] |= 1u << (i & 31);
      std::vector<uint8_t> s(n);
      for (uint32_t i = 0; i < n; ++i) s[i] = (bits[i >> 5] >> (i & 31)) & 1;

      for (uint32_t inv = 0; inv < 2; ++inv) {
        CAPTURE(inv);
        VkBuf bi, bs, bo, bd;
        vk_make_buffer(v, 4 * n, bi);
        vk_make_buffer(v, 4 * bits.size(), bs);
        vk_make_buffer(v, 4 * n, bo);
        vk_make_buffer(v, 4, bd);
        std::memcpy(bi.map, x.data(), 4 * n);
        std::memcpy(bs.map, bits.data(), 4 * bits.size());
        VkBuf bb[4] = {bi, bs, bo, bd};
        vk_bind_buffers(v, bb, 4);
        vk_dispatch_rot(v, n, b, inv);

        std::vector<float> ref = x;
        if (!inv)
          for (uint32_t i = 0; i < n; ++i) if (s[i]) ref[i] = -ref[i];
        fwht_f32(ref.data(), n, b);
        if (inv)
          for (uint32_t i = 0; i < n; ++i) if (s[i]) ref[i] = -ref[i];
        CHECK(std::memcmp(bo.map, ref.data(), 4 * n) == 0);

        vkDestroyBuffer(v.device, bi.buf, nullptr);
        vkDestroyBuffer(v.device, bs.buf, nullptr);
        vkDestroyBuffer(v.device, bo.buf, nullptr);
        vkDestroyBuffer(v.device, bd.buf, nullptr);
        vkFreeMemory(v.device, bi.mem, nullptr);
        vkFreeMemory(v.device, bs.mem, nullptr);
        vkFreeMemory(v.device, bo.mem, nullptr);
        vkFreeMemory(v.device, bd.mem, nullptr);
      }
    }
  }
}

TEST_CASE("fitq bench: fused GEMV + rotations at model layer dims") {
  if (!std::getenv("QTIP_BENCH")) return;
  VkRig v;
  if (!vk_init(v)) return;
  std::mt19937 rng(0xBEEFu);

  // (N, K) at real model-layer shapes: Qwen-class 2048 attn/ffn, a
  // 4096-scale ffn, an lm_head-scale row, plus 256x4096 for direct
  // comparability with the #2315 q4 arm (12.2us, 53 GB/s).
  const struct {
    uint32_t N, K;
  } dims[] = {{256, 4096}, {2048, 2048}, {4096, 4096}, {14336, 4096},
              {4096, 14336}, {2048, 768}};

  for (uint32_t ct : {3u, 4u, 6u}) {  // t3p5, t4, t6
    for (const auto& d : dims) {
      const uint32_t N = d.N, K = d.K;
      const CodeType& c = kCodes[ct];
      const uint32_t ntc = K / 16u;
      const size_t nwords = size_t(N / 16) * ntc * c.W;
      std::vector<uint32_t> idx(nwords);
      for (auto& w : idx) w = rng();
      std::vector<uint32_t> scales(N / 2);
      for (uint32_t r = 0; r < N; ++r) {
        uint16_t h = 0x3400u;  // fp16 0.75
        scales[r >> 1] |= uint32_t(h) << ((r & 1) * 16);
      }
      std::vector<float> x(K, 0.25f);
      std::vector<uint32_t> sgbits((std::max(N, K) + 31) / 32, 0);
      for (uint32_t i = 0; i < std::max(N, K); ++i)
        if (rng() & 1) sgbits[i >> 5] |= 1u << (i & 31);

      VkBuf st_idx, st_sc, st_x, st_sg, st_out, st_xr;
      VkBuf d_idx, d_sc, d_x, d_sg, d_out, d_xr;
      vk_make_buffer(v, 4 * nwords, st_idx);
      vk_make_buffer(v, 2 * N, st_sc);
      vk_make_buffer(v, 4 * K, st_x);
      vk_make_buffer(v, 4 * sgbits.size(), st_sg);
      vk_make_buffer(v, 4ull * N * ntc, st_out);
      vk_make_buffer(v, 4 * K, st_xr);
      vk_make_buffer(v, 4 * nwords, d_idx, true);
      vk_make_buffer(v, 2 * N, d_sc, true);
      vk_make_buffer(v, 4 * K, d_x, true);
      vk_make_buffer(v, 4 * sgbits.size(), d_sg, true);
      vk_make_buffer(v, 4ull * N * ntc, d_out, true);
      vk_make_buffer(v, 4 * K, d_xr, true);
      std::memcpy(st_idx.map, idx.data(), 4 * nwords);
      std::memcpy(st_sc.map, scales.data(), 2 * N);
      std::memcpy(st_x.map, x.data(), 4 * K);
      std::memcpy(st_sg.map, sgbits.data(), 4 * sgbits.size());
      auto up = [&](VkBuf& a, VkBuf& b) {
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        REQUIRE(vkBeginCommandBuffer(v.cmd, &bi) == VK_SUCCESS);
        VkBufferCopy rc{0, 0, a.bytes};
        vkCmdCopyBuffer(v.cmd, a.buf, b.buf, 1, &rc);
        REQUIRE(vkEndCommandBuffer(v.cmd) == VK_SUCCESS);
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &v.cmd;
        REQUIRE(vkQueueSubmit(v.queue, 1, &si, nullptr) == VK_SUCCESS);
        REQUIRE(vkQueueWaitIdle(v.queue) == VK_SUCCESS);
      };
      up(st_idx, d_idx);
      up(st_sc, d_sc);
      up(st_x, d_x);
      up(st_sg, d_sg);

      // fused GEMV, ABBA 100 iters
      VkBuf deq_bufs[4] = {d_idx, d_sc, d_out, d_x};
      vk_bind_buffers(v, deq_bufs, 4);
      const float unit = 0.02f;
      uint32_t ub;
      std::memcpy(&ub, &unit, 4);
      const uint32_t push[4] = {N, K, 7u + ct, ub};
      double t_fused = vk_submit_timed(v, v.pipe_deq, push,
                                     (ntc + 63u) / 64u, N, 100) / 100.0;
      // input rotation at K, block = the largest pow2 dividing K
      VkBuf rot_in_bufs[4] = {d_x, d_sg, d_xr, d_x};
      vk_bind_buffers(v, rot_in_bufs, 4);
      const uint32_t rb = std::min(4096u, K & (~K + 1u));
      double t_rot_in = vk_dispatch_rot(v, K, rb, 0, 100) / 100.0;
      // output rotation at N, block = min(128, largest pow2 | N)
      VkBuf rot_out_bufs[4] = {d_x, d_sg, d_xr, d_x};
      vk_bind_buffers(v, rot_out_bufs, 4);
      const uint32_t ob = std::min(128u, N & (~N + 1u));
      double t_rot_out = vk_dispatch_rot(v, N, ob, 1, 100) / 100.0;

      const double fetched = double(nwords) * 4.0 + 2.0 * N + 4.0 * K;
      MESSAGE("fused ", std::string(kCodes[ct].name), " ", N, "x", K, ": ",
              t_fused, " us/dispatch (", fetched / t_fused / 1e3,
              " GB/s), rot_in ", t_rot_in, " us, rot_out ", t_rot_out, " us");

      VkBuf* all[] = {&st_idx, &st_sc, &st_x, &st_sg, &st_out, &st_xr,
                      &d_idx, &d_sc, &d_x, &d_sg, &d_out, &d_xr};
      for (auto* b : all) {
        vkDestroyBuffer(v.device, b->buf, nullptr);
        vkFreeMemory(v.device, b->mem, nullptr);
      }
    }
  }
}
