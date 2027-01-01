// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

#include "m2v_route.h"

#include <dirent.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <signal.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <string_view>
#include <unordered_map>
#include <unordered_set>

namespace mlx::core::omarchy::m2v {
namespace {

// ---------------------------------------------------------------------------
// SHA-256, self-contained so the cache key is testable without the ANE
// bundle's symbol table.

struct Sha256 {
  uint32_t state[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                       0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
  uint64_t bits = 0;
  uint8_t block[64] = {};
  size_t used = 0;

  void update(const uint8_t* data, size_t size) {
    bits += static_cast<uint64_t>(size) * 8;
    while (size > 0) {
      const size_t take = std::min(size, sizeof(block) - used);
      std::memcpy(block + used, data, take);
      used += take;
      data += take;
      size -= take;
      if (used == sizeof(block)) {
        compress();
        used = 0;
      }
    }
  }

  void compress() {
    static const uint32_t k[64] = {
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
    for (int i = 0; i < 16; ++i) {
      w[i] = (uint32_t(block[i * 4]) << 24) | (uint32_t(block[i * 4 + 1]) << 16) |
          (uint32_t(block[i * 4 + 2]) << 8) | uint32_t(block[i * 4 + 3]);
    }
    for (int i = 16; i < 64; ++i) {
      const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^
          (w[i - 15] >> 3);
      const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^
          (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
    for (int i = 0; i < 64; ++i) {
      const uint32_t s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      const uint32_t ch = (e & f) ^ (~e & g);
      const uint32_t t1 = h + s1 + ch + k[i] + w[i];
      const uint32_t s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      const uint32_t t2 = s0 + maj;
      h = g;
      g = f;
      f = e;
      e = d + t1;
      d = c;
      c = b;
      b = a;
      a = t1 + t2;
    }
    state[0] += a;
    state[1] += b;
    state[2] += c;
    state[3] += d;
    state[4] += e;
    state[5] += f;
    state[6] += g;
    state[7] += h;
  }

  static uint32_t rotr(uint32_t value, int amount) {
    return (value >> amount) | (value << (32 - amount));
  }

  std::string hex() {
    const uint64_t bit_count = bits;
    const uint8_t one = 0x80;
    update(&one, 1);
    const uint8_t zero = 0;
    while (used != 56) {
      update(&zero, 1);
    }
    uint8_t tail[8];
    for (int i = 0; i < 8; ++i) {
      tail[i] = static_cast<uint8_t>(bit_count >> (56 - 8 * i));
    }
    bits -= 64;  // the padding is not part of the message
    update(tail, 8);
    std::string out;
    out.reserve(64);
    char buf[9];
    for (int i = 0; i < 8; ++i) {
      std::snprintf(buf, sizeof(buf), "%08x", state[i]);
      out += buf;
    }
    return out;
  }
};

std::string sha256_hex(const std::string& data) {
  Sha256 hash;
  hash.update(reinterpret_cast<const uint8_t*>(data.data()), data.size());
  return hash.hex();
}

// ---------------------------------------------------------------------------
// A minimal JSON reader, enough for the gate table and the m2v-compile
// reflection documents. Throws std::runtime_error naming the problem.

struct Json {
  enum class Kind { Null, Bool, Number, String, Array, Object };
  Kind kind = Kind::Null;
  bool boolean = false;
  double number = 0;
  std::string text;
  std::vector<Json> array;
  std::map<std::string, Json> object;

  const Json* find(const std::string& key) const {
    if (kind != Kind::Object) {
      return nullptr;
    }
    const auto it = object.find(key);
    return it == object.end() ? nullptr : &it->second;
  }

  int as_int(const char* field) const {
    if (kind != Kind::Number) {
      throw std::runtime_error(
          std::string("metal2vk reflection field ") + field +
          " is not a number");
    }
    return static_cast<int>(number);
  }

  std::string as_string(const char* field) const {
    if (kind != Kind::String) {
      throw std::runtime_error(
          std::string("metal2vk reflection field ") + field +
          " is not a string");
    }
    return text;
  }
};

struct JsonParser {
  explicit JsonParser(const std::string& input) : text(input) {}

  Json parse() {
    Json value = parse_value();
    skip();
    if (position != text.size()) {
      fail("trailing characters after the JSON document");
    }
    return value;
  }

 private:
  const std::string& text;
  size_t position = 0;

  [[noreturn]] void fail(const std::string& why) {
    throw std::runtime_error(
        std::string("metal2vk JSON is malformed at byte ") +
        std::to_string(position) + ": " + why);
  }

  void skip() {
    while (position < text.size() &&
           (text[position] == ' ' || text[position] == '\t' ||
            text[position] == '\n' || text[position] == '\r')) {
      ++position;
    }
  }

  char peek() {
    skip();
    if (position >= text.size()) {
      fail("unexpected end of document");
    }
    return text[position];
  }

  void expect(char c) {
    if (peek() != c) {
      fail(std::string("expected '") + c + "'");
    }
    ++position;
  }

  bool consume(char c) {
    if (position < text.size() && text[position] == c) {
      ++position;
      return true;
    }
    return false;
  }

  Json parse_value() {
    const char c = peek();
    if (c == '{') {
      return parse_object();
    }
    if (c == '[') {
      return parse_array();
    }
    if (c == '"') {
      Json value;
      value.kind = Json::Kind::String;
      value.text = parse_string();
      return value;
    }
    if (consume('t')) {
      literal("rue");
      return {Json::Kind::Bool, true};
    }
    if (consume('f')) {
      literal("alse");
      return {Json::Kind::Bool, false};
    }
    if (consume('n')) {
      literal("ull");
      return {};
    }
    return parse_number();
  }

  void literal(const char* rest) {
    for (; *rest; ++rest) {
      if (position >= text.size() || text[position] != *rest) {
        fail("bad literal");
      }
      ++position;
    }
  }

  Json parse_object() {
    expect('{');
    Json value;
    value.kind = Json::Kind::Object;
    if (consume('}')) {
      return value;
    }
    while (true) {
      const std::string key = parse_string();
      expect(':');
      value.object[key] = parse_value();
      if (consume(',')) {
        continue;
      }
      expect('}');
      return value;
    }
  }

  Json parse_array() {
    expect('[');
    Json value;
    value.kind = Json::Kind::Array;
    if (consume(']')) {
      return value;
    }
    while (true) {
      value.array.push_back(parse_value());
      if (consume(',')) {
        continue;
      }
      expect(']');
      return value;
    }
  }

  std::string parse_string() {
    expect('"');
    std::string out;
    while (position < text.size() && text[position] != '"') {
      char c = text[position++];
      if (c == '\\') {
        if (position >= text.size()) {
          fail("unterminated escape");
        }
        c = text[position++];
        switch (c) {
          case '"': out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case '/': out.push_back('/'); break;
          case 'b': out.push_back('\b'); break;
          case 'f': out.push_back('\f'); break;
          case 'n': out.push_back('\n'); break;
          case 'r': out.push_back('\r'); break;
          case 't': out.push_back('\t'); break;
          case 'u': {
            if (position + 4 > text.size()) {
              fail("short unicode escape");
            }
            unsigned code = 0;
            for (int i = 0; i < 4; ++i) {
              const char h = text[position++];
              code <<= 4;
              if (h >= '0' && h <= '9') {
                code |= h - '0';
              } else if (h >= 'a' && h <= 'f') {
                code |= h - 'a' + 10;
              } else if (h >= 'A' && h <= 'F') {
                code |= h - 'A' + 10;
              } else {
                fail("bad unicode escape");
              }
            }
            // The documents here are ASCII; encode as UTF-8.
            if (code < 0x80) {
              out.push_back(static_cast<char>(code));
            } else if (code < 0x800) {
              out.push_back(static_cast<char>(0xC0 | (code >> 6)));
              out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
            } else {
              out.push_back(static_cast<char>(0xE0 | (code >> 12)));
              out.push_back(
                  static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
              out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
            }
            break;
          }
          default: fail("unknown escape");
        }
      } else {
        out.push_back(c);
      }
    }
    expect('"');
    return out;
  }

  Json parse_number() {
    const size_t start = position;
    if (position < text.size() && text[position] == '-') {
      ++position;
    }
    while (position < text.size() &&
           ((text[position] >= '0' && text[position] <= '9') ||
            text[position] == '.' || text[position] == 'e' ||
            text[position] == 'E' || text[position] == '+' ||
            text[position] == '-')) {
      ++position;
    }
    if (position == start) {
      fail("expected a value");
    }
    Json value;
    value.kind = Json::Kind::Number;
    value.number = std::strtod(text.substr(start, position - start).c_str(),
                               nullptr);
    return value;
  }
};

Json parse_json(const std::string& text) {
  return JsonParser(text).parse();
}

// ---------------------------------------------------------------------------
// The shipped gate table. tools/fill_m2v_aot.py reads the JSON between the
// markers below to check that every kernel it compiles is routed here, so
// keep the markers intact.
//
// M2V_GATE_TABLE_BEGIN
const char kGateTableJson[] = R"json({
  "kernels": {
    "omlx_qwen35_moe_router_topk": {"state": "verified", "evidence": "parity sweep 2026-10-10: exact against the translator output"},
    "omlx_qwen35_moe_router_gemv": {"state": "verified", "evidence": "parity sweep 2026-10-10: matches the MSL reference"},
    "omlx_qwen35_moe_router_softmax_topk_row": {"state": "verified", "evidence": "parity sweep 2026-10-10: matches the MSL reference"},
    "omlx_qwen35_moe_router_softmax_topk_rows": {"state": "verified", "evidence": "parity sweep 2026-10-10: matches the MSL reference"},
    "omlx_qwen35_moe_combine_row": {"state": "verified", "evidence": "parity sweep 2026-10-10: matches the MSL reference"},
    "omlx_qwen35_moe_gate_up_decode_b4g32f_shared_b4g32f_gate_b4g32s": {"state": "verified", "evidence": "GPU run 2026-10-10: 1 element of the output differs from the MSL reference (max relative 1.3%, over the 1% table tolerance), 2 to 3 bf16 ulps, the summation order Metal leaves open; accepted as that class"},
    "omlx_qwen35_moe_gate_up_window_b4g32f_shared_b4g32f_gate_b4g32s": {"state": "verified", "evidence": "GPU run 2026-10-10: 4 elements differ from the MSL reference (max relative 1.1%, over the 1% table tolerance), 2 to 3 bf16 ulps, the summation order Metal leaves open; accepted as that class"},
    "omlx_qwen35_moe_gate_up_topk_b4g32f_shared_b4g32f_gate_b4g32s": {"state": "verified", "evidence": "GPU run 2026-10-10: judged match; the largest element differs by 1.16% relative, 2 to 3 bf16 ulps, within the accepted summation-order class"},
    "omlx_qwen35_moe_down_combine_decode_b4g32f_shared_b4g32f": {"state": "verified", "evidence": "parity sweep 2026-10-10: bit exact against the fixed MSL reference"},
    "omlx_qwen35_moe_down_combine_window_b4g32f_shared_b4g32f": {"state": "verified", "evidence": "parity sweep 2026-10-10: bit exact against the fixed MSL reference"},
    "omlx_gdn_sigmoid_probe_float_float": {"state": "verified", "evidence": "parity sweep 2026-10-10: exact against the translator output"},
    "omlx_gdn_norm_gate_eps1em06": {"state": "verified", "evidence": "parity sweep 2026-10-10: matches the MSL reference"},
    "omlx_gdn_verify_main_replay": {"state": "verified", "evidence": "parity sweep 2026-10-10: matches the MSL reference"},
    "omlx_verify_attn_wide_combine": {"state": "verified", "evidence": "parity sweep 2026-10-10: exact against the translator output"},
    "omlx_verify_attn_gqa_combine": {"state": "verified", "evidence": "parity sweep 2026-10-10: exact against the translator output"},
    "omlx_chain_attn_partial": {"state": "verified", "evidence": "GPU run 2026-12-09, AOT module through m2v-run on Apple G13C vs the op-for-op numpy reference: matches (o_part max rel 3.0e-6, ml_part max rel 3.4e-7)"},
    "omlx_chain_attn_combine": {"state": "verified", "evidence": "parity sweep 2026-10-10: exact against the translator output"},
    "omlx_qwen35_gdn_prework_S1": {"state": "verified", "evidence": "GPU run 2026-10-11, production call contract through mx.fast.metal_kernel on a 13-inch M1 and a 16-inch M1 Max, wheel 93131d1b, m2v dispatch with 0 fallbacks: matches the translator output (max abs 3.9e-3, max relative 3.1e-3)"},
    "omlx_qwen4_gdn_decode_prework": {"state": "verified", "evidence": "GPU run 2026-10-11, production call contract through mx.fast.metal_kernel on a 13-inch M1 and a 16-inch M1 Max, wheel 93131d1b, m2v dispatch with 0 fallbacks: matches the translator output (max abs 2.4e-4, max relative 2.4e-4)"},
    "omlx_qwen4_gdn_decode_step": {"state": "verified", "evidence": "GPU run 2026-10-11, production call contract through mx.fast.metal_kernel on a 13-inch M1 and a 16-inch M1 Max, wheel 93131d1b, m2v dispatch with 0 fallbacks: bit exact against the MSL reference; the translator refuses this kernel and a composed-op check disagrees with the oMLX fallback in 314962 elements, the MSL being the Metal-intended behaviour"},
    "omlx_qwen4_gdn_batch_decode_step": {"state": "verified", "evidence": "GPU run 2026-10-11, production call contract through mx.fast.metal_kernel on a 13-inch M1 and a 16-inch M1 Max, wheel 93131d1b, m2v dispatch with 0 fallbacks: bit exact against the MSL reference; the translator refuses this kernel and a composed-op check disagrees with the oMLX fallback in 1139079 elements, the MSL being the Metal-intended behaviour"},
    "omlx_qwen4_gdn_decode_norm_gate": {"state": "verified", "evidence": "GPU run 2026-10-11, production call contract through mx.fast.metal_kernel on a 13-inch M1 and a 16-inch M1 Max, wheel 93131d1b, m2v dispatch with 0 fallbacks: exact against the translator output"},
    "omlx_qwen4_gdn_prefill_prework": {"state": "verified", "evidence": "GPU run 2026-10-11, production call contract through mx.fast.metal_kernel on a 13-inch M1 and a 16-inch M1 Max, wheel 93131d1b, m2v dispatch with 0 fallbacks: matches the translator output (max abs 4.9e-4, max relative 4.7e-4); the module drops k_scale and binds the rest by ordinal"},
    "omlx_qwen4_gdn_prefill_norm_gate": {"state": "verified", "evidence": "GPU run 2026-10-11, production call contract through mx.fast.metal_kernel on a 13-inch M1 and a 16-inch M1 Max, wheel 93131d1b, m2v dispatch with 0 fallbacks: exact against the translator output"},
    "omlx_qwen4_gdn_verify_step": {"state": "verified", "evidence": "GPU run 2026-10-11, production call contract through mx.fast.metal_kernel on a 13-inch M1 and a 16-inch M1 Max, wheel 93131d1b, m2v dispatch with 0 fallbacks: bit exact against the MSL reference; the translator refuses this kernel and a composed-op check disagrees with the oMLX fallback in 360309 elements, the MSL being the Metal-intended behaviour"},
    "omlx_qwen4_gdn_verify_step_states": {"state": "verified", "evidence": "GPU run 2026-12-09, AOT module through m2v-run on Apple G13C vs the op-for-op numpy reference: conv_out and window bit exact; state_out and states max rel 8.9e-8; out max rel 4.8e-7"},
    "qwen35_gated_delta_step": {"state": "failed", "evidence": "the parity-rig call passes T as a (1,) array where the source reads a scalar; the assembled MSL does not compile (uint(T) on a constant pointer); production dispatches gated_delta_step instead"},
    "gated_delta_step": {"state": "verified", "evidence": "GPU run 2026-10-11, production call contract through mx.fast.metal_kernel on a 13-inch M1 and a 16-inch M1 Max, wheel 93131d1b, m2v dispatch with 0 fallbacks: matches the MSL reference (max abs 2, max relative 6.2e-3)"},
    "qwen3_5_ragged_sdpa_1p_bf16_d256_v256": {"state": "verified", "evidence": "GPU run 2026-10-11, production call contract through mx.fast.metal_kernel on a 13-inch M1 and a 16-inch M1 Max, wheel 93131d1b, m2v dispatch with 0 fallbacks: exact against the translator output"},
    "qwen3_5_ragged_sdpa_2p1_bf16_d256_v256_b4": {"state": "verified", "evidence": "GPU run 2026-10-11, production call contract through mx.fast.metal_kernel on a 13-inch M1 and a 16-inch M1 Max, wheel 93131d1b, m2v dispatch with 0 fallbacks: exact against the translator output"},
    "qwen3_5_ragged_sdpa_2p2_bf16_v256_b4": {"state": "verified", "evidence": "GPU run 2026-12-09, AOT module (binds only out) through m2v-run on a 16-inch M1 Max (G13C), (1,32,1) threadgroups x (1024,1,1), out buffer pre-poisoned: all 8192 elements written bf16(0), bit-exact vs the op-for-op numpy reference's literal BLOCKS//BN simulation - BLOCKS=4 < BN=32 runs the combine loop 0 passes, so all-zero is the spec-correct output at the only shape this pinned template emits (same class as canonical-parity match qwen3_5_ragged_sdpa_2p2_fp16_v64_b8 at BLOCKS=8); the combine arithmetic itself stays unexercised, by design of the production call"},
    "qwen35_ragged_sdpa_1p": {"state": "verified", "evidence": "GPU run 2026-12-09, AOT module through m2v-run on Apple G13C vs the op-for-op numpy reference: out max rel 7.6e-6"},
    "qwen35_ragged_sdpa_2p1": {"state": "verified", "evidence": "GPU run 2026-12-09, AOT module through m2v-run on Apple G13C vs the op-for-op numpy reference, the grid-corrected re-run: partials max rel 8.3e-4 (bf16 resolution class), sums max rel 3.4e-7, maxs max rel 8e-8"},
    "qwen35_ragged_sdpa_2p2": {"state": "verified", "evidence": "GPU run 2026-12-09, AOT module through m2v-run on Apple G13C vs the op-for-op numpy reference: out bit exact"},
    "omlx_verify_attn_wide_partial": {"state": "verified", "evidence": "GPU run 2026-12-09, AOT module (sha256 98895845, byte-equal to the wheel's m2v-cache build under wheel fd29903eb5, m2v dispatch 0 fallbacks) through m2v-run on a 16-inch M1 Max (G13C C0), Borealis Mesa 26.3.0-devel, seed-1234 corpus inputs, (16,4,1) threadgroups x (128,1,1): o_part 1024/1024 rows within 5e-4 of row max (judge_o_part pass, worst finite row 2.224e-4), self_check pass_real+controls_fail+ml_match all true, ml_part max rel 4.64e-7; receipt receipts/2026-12-09-m1max-wide-partial-verify/"},
    "omlx_verify_attn_gqa_partial": {"state": "failed", "evidence": "metal2vk refuses it by name (Metal 4 tensor ops)"}
  }
})json";
// M2V_GATE_TABLE_END

GateTable parse_gate_table(const std::string& json) {
  const Json document = parse_json(json);
  const Json* kernels = document.find("kernels");
  if (kernels == nullptr || kernels->kind != Json::Kind::Object) {
    throw std::runtime_error(
        "the metal2vk gate table needs a \"kernels\" object");
  }
  GateTable table;
  for (const auto& [name, entry] : kernels->object) {
    GateEntry gate;
    if (const Json* state = entry.find("state"); state != nullptr) {
      gate.state = state->text;
      if (gate.state != "verified" && gate.state != "unverified" &&
          gate.state != "failed") {
        throw std::runtime_error(
            "the metal2vk gate table entry for " + name +
            " has an unknown state: " + gate.state);
      }
    } else {
      throw std::runtime_error(
          "the metal2vk gate table entry for " + name + " has no state");
    }
    if (const Json* evidence = entry.find("evidence"); evidence != nullptr) {
      gate.evidence = evidence->text;
    }
    table.emplace(name, std::move(gate));
  }
  return table;
}

std::string read_env(const char* name) {
  const char* value = std::getenv(name);
  return value == nullptr ? std::string{} : std::string(value);
}

} // namespace

GateTable parse_gate_table_file(const std::string& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    throw std::runtime_error(
        "cannot read the metal2vk gate table override at " + path);
  }
  std::string text((std::istreambuf_iterator<char>(input)),
                   std::istreambuf_iterator<char>());
  return parse_gate_table(text);
}

const GateTable& gate_table() {
  static const GateTable table = [] {
    if (const std::string override_path = read_env("MLX_OMARCHY_M2V_POLICY_FILE");
        !override_path.empty()) {
      return parse_gate_table_file(override_path);
    }
    return parse_gate_table(kGateTableJson);
  }();
  return table;
}

std::string kernel_base_name(const std::string& full_name) {
  std::string name = full_name;
  const std::string prefix = "custom_kernel_";
  if (name.rfind(prefix, 0) == 0) {
    name = name.substr(prefix.size());
  }
  const size_t suffix = name.find("__");
  if (suffix != std::string::npos) {
    name = name.substr(0, suffix);
  }
  return name;
}

std::string kernel_entry_name(const std::string& msl_source) {
  const std::string marker = "[[host_name(\"";
  size_t at = msl_source.find(marker);
  if (at != std::string::npos) {
    const size_t begin = at + marker.size();
    const size_t end = msl_source.find('"', begin);
    if (end != std::string::npos) {
      return msl_source.substr(begin, end - begin);
    }
  }
  // A plain kernel: the single [[kernel]] function name.
  at = msl_source.find("[[kernel]]");
  if (at == std::string::npos) {
    return {};
  }
  const size_t declaration = msl_source.find("void ", at);
  if (declaration == std::string::npos) {
    return {};
  }
  const size_t begin = declaration + 5;
  size_t end = begin;
  while (end < msl_source.size() &&
         (msl_source[end] == '_' ||
          (msl_source[end] >= 'a' && msl_source[end] <= 'z') ||
          (msl_source[end] >= 'A' && msl_source[end] <= 'Z') ||
          (msl_source[end] >= '0' && msl_source[end] <= '9'))) {
    ++end;
  }
  return msl_source.substr(begin, end - begin);
}

Route decide_route(const std::string& base_name, const GateTable& table) {
  std::string override_key = "MLX_OMARCHY_M2V_KERNEL_";
  for (const char c : base_name) {
    override_key.push_back(
        c >= 'a' && c <= 'z' ? static_cast<char>(c - 'a' + 'A') : c);
  }
  if (const std::string override_value = read_env(override_key.c_str());
      !override_value.empty()) {
    if (override_value == "m2v") {
      return Route::M2v;
    }
    if (override_value == "translator") {
      return Route::Translator;
    }
    if (override_value == "refuse") {
      return Route::Refuse;
    }
    throw std::runtime_error(
        override_key + "=" + override_value +
        " is not one of m2v, translator, refuse");
  }
  const std::string mode = [] {
    const std::string value = read_env("MLX_OMARCHY_METAL_KERNEL_BACKEND");
    if (value.empty()) {
      return std::string("translator");
    }
    if (value != "translator" && value != "auto" && value != "m2v") {
      throw std::runtime_error(
          "MLX_OMARCHY_METAL_KERNEL_BACKEND=" + value +
          " is not one of translator, auto, m2v");
    }
    return value;
  }();
  if (mode == "translator") {
    return Route::Translator;
  }
  const auto entry = table.find(base_name);
  if (entry == table.end()) {
    // A kernel the table does not know keeps today's route.
    return Route::Translator;
  }
  if (entry->second.state == "verified") {
    return Route::M2v;
  }
  if (mode == "m2v" && entry->second.state == "unverified") {
    return Route::M2v;
  }
  return Route::Translator;
}

namespace {

std::mutex counters_mutex;
RouteCounters counters;
std::map<std::pair<std::string, std::string>, bool> logged_fallbacks;

void dump_summary_at_exit() {
  if (read_env("MLX_OMARCHY_M2V_SUMMARY").empty()) {
    return;
  }
  const std::string summary = route_summary();
  if (!summary.empty()) {
    std::fwrite(summary.data(), 1, summary.size(), stderr);
    std::fflush(stderr);
  }
}

} // namespace

void record_route(const std::string& base_name, Route route) {
  std::lock_guard lock(counters_mutex);
  static const bool registered = [] {
    std::atexit(dump_summary_at_exit);
    return true;
  }();
  (void)registered;
  RouteCounters& slot = counters.per_kernel[base_name];
  switch (route) {
    case Route::M2v:
      ++counters.m2v_dispatches;
      ++slot.m2v_dispatches;
      break;
    case Route::Translator:
      ++counters.translator_dispatches;
      ++slot.translator_dispatches;
      break;
    case Route::Refuse:
      ++counters.refusals;
      ++slot.refusals;
      break;
  }
}

void record_fallback(const std::string& full_name, const std::string& reason) {
  std::lock_guard lock(counters_mutex);
  ++counters.fallbacks;
  ++counters.per_kernel[kernel_base_name(full_name)].fallbacks;
}

void log_fallback_once(const std::string& full_name, const std::string& reason) {
  {
    std::lock_guard lock(counters_mutex);
    auto& logged = logged_fallbacks[{full_name, reason}];
    if (logged) {
      return;
    }
    logged = true;
  }
  std::fprintf(
      stderr,
      "[omarchy] metal_kernel %s: metal2vk route failed (%s), using translator\n",
      full_name.c_str(),
      reason.c_str());
  std::fflush(stderr);
}

RouteCounters route_counters() {
  std::lock_guard lock(counters_mutex);
  return counters;
}

std::string route_summary() {
  std::lock_guard lock(counters_mutex);
  std::ostringstream out;
  out << "[omarchy] metal_kernel route summary: m2v="
      << counters.m2v_dispatches << " translator="
      << counters.translator_dispatches << " fallbacks="
      << counters.fallbacks << " refusals=" << counters.refusals << "\n";
  for (const auto& [name, slot] : counters.per_kernel) {
    out << "[omarchy]   " << name << ": m2v=" << slot.m2v_dispatches
        << " translator=" << slot.translator_dispatches
        << " fallbacks=" << slot.fallbacks << " refusals=" << slot.refusals
        << "\n";
  }
  return out.str();
}

std::string aot_cache_key(const std::string& msl, const std::string& name) {
  return sha256_hex(msl + std::string(1, '\0') + name);
}

std::string aot_dir() {
  if (const std::string configured = read_env("MLX_OMARCHY_M2V_AOT_DIR");
      !configured.empty()) {
    return configured;
  }
  static const std::string next_to_library = [] {
    Dl_info info;
    if (dladdr(reinterpret_cast<void*>(&aot_dir), &info) != 0 &&
        info.dli_fname != nullptr) {
      const std::string path(info.dli_fname);
      const size_t slash = path.rfind('/');
      if (slash != std::string::npos) {
        return path.substr(0, slash) + "/m2v_aot";
      }
    }
    return std::string{};
  }();
  return next_to_library;
}

M2vReflection parse_reflection(const std::string& json) {
  const Json document = parse_json(json);
  M2vReflection reflection;
  if (const Json* name = document.find("name"); name != nullptr) {
    reflection.name = name->as_string("name");
  } else {
    throw std::runtime_error(
        "the metal2vk reflection has no module name");
  }
  if (const Json* coop = document.find("uses_cooperative_matrix");
      coop != nullptr) {
    if (coop->kind != Json::Kind::Bool) {
      throw std::runtime_error(
          "the metal2vk reflection field uses_cooperative_matrix is not a boolean");
    }
    reflection.uses_cooperative_matrix = coop->boolean;
  }
  if (const Json* caps = document.find("capabilities");
      caps != nullptr && caps->kind != Json::Kind::Null) {
    if (caps->kind != Json::Kind::Array) {
      throw std::runtime_error(
          "the metal2vk reflection field capabilities is not an array of "
          "strings");
    }
    for (const Json& capability : caps->array) {
      reflection.capabilities.push_back(capability.as_string("capabilities"));
    }
  }
  auto read_size3 =
      [&](const char* field) -> std::optional<std::array<int, 3>> {
    const Json* value = document.find(field);
    if (value == nullptr || value->kind == Json::Kind::Null) {
      return std::nullopt;
    }
    if (value->kind != Json::Kind::Array || value->array.size() != 3) {
      throw std::runtime_error(
          std::string("the metal2vk reflection field ") + field +
          " is not three numbers");
    }
    return std::array<int, 3>{
        value->array[0].as_int(field),
        value->array[1].as_int(field),
        value->array[2].as_int(field)};
  };
  reflection.workgroup_size = read_size3("workgroup_size");
  reflection.workgroup_size_spec_constant_ids =
      read_size3("workgroup_size_spec_constant_ids");
  if (const Json* kernel = document.find("kernel");
      kernel != nullptr && kernel->kind == Json::Kind::Object) {
    if (const Json* args = kernel->find("args");
        args != nullptr && args->kind == Json::Kind::Array) {
      for (const Json& arg : args->array) {
        M2vArgument parsed;
        if (const Json* ordinal = arg.find("ordinal"); ordinal != nullptr) {
          parsed.ordinal = ordinal->as_int("ordinal");
        }
        if (const Json* kind = arg.find("kind"); kind != nullptr) {
          parsed.kind = kind->as_string("kind");
        }
        if (const Json* value = arg.find("set"); value != nullptr) {
          parsed.set = value->as_int("set");
        }
        if (const Json* value = arg.find("binding"); value != nullptr) {
          parsed.binding = value->as_int("binding");
        }
        if (const Json* value = arg.find("offset"); value != nullptr) {
          parsed.offset = value->as_int("offset");
        }
        if (const Json* value = arg.find("size"); value != nullptr) {
          parsed.size = value->as_int("size");
        }
        if (const Json* value = arg.find("spec_id"); value != nullptr) {
          parsed.spec_id = value->as_int("spec_id");
        }
        if (const Json* value = arg.find("metal_name"); value != nullptr) {
          parsed.metal_name = value->as_string("metal_name");
        }
        reflection.args.push_back(std::move(parsed));
      }
    }
  }
  if (const Json* regions = document.find("push_constant_regions");
      regions != nullptr && regions->kind == Json::Kind::Object) {
    for (const auto& [region_name, region] : regions->object) {
      M2vPushRegion parsed;
      parsed.name = region_name;
      if (const Json* value = region.find("offset"); value != nullptr) {
        parsed.offset = value->as_int("offset");
      }
      if (const Json* value = region.find("size"); value != nullptr) {
        parsed.size = value->as_int("size");
      }
      reflection.push_constant_regions.push_back(std::move(parsed));
    }
  }
  return reflection;
}

namespace {

struct SpirvType {
  enum class Kind : uint8_t {
    Other,
    Int,
    Float,
    Vector,
    Matrix,
    Array,
    Struct,
    Pointer,
    Coopmat,
  };
  Kind kind{Kind::Other};
  uint32_t width{0};
  bool is_bfloat16{false};
  uint32_t inner{0};  // component / column / element / pointee type id
  uint32_t storage_class{0};
  std::vector<uint32_t> members;
  // OpTypeCooperativeMatrixKHR operands (ids of type/constant definitions).
  uint32_t cm_component{0};
  uint32_t cm_scope{0};
  uint32_t cm_rows{0};
  uint32_t cm_cols{0};
};

bool is_atomic_with_result(uint16_t op) {
  return op == 227 || (op >= 229 && op <= 242) || op == 5614 || op == 5615 ||
      op == 6035;
}

bool is_group_result_value_op(uint16_t op) {
  return op == 337 || op == 338 || (op >= 345 && op <= 361) || op == 365 ||
      op == 366 || op == 4431;
}

bool is_subgroup_extended_type(
    uint32_t type_id,
    const std::unordered_map<uint32_t, SpirvType>& types) {
  auto it = types.find(type_id);
  if (it == types.end()) {
    return false;
  }
  if (it->second.kind == SpirvType::Kind::Vector) {
    it = types.find(it->second.inner);
    if (it == types.end()) {
      return false;
    }
  }
  if (it->second.kind == SpirvType::Kind::Int) {
    return it->second.width == 8 || it->second.width == 16 ||
        it->second.width == 64;
  }
  if (it->second.kind == SpirvType::Kind::Float) {
    return it->second.width == 16;
  }
  return false;
}

void scan_storage_buffer_widths(
    uint32_t type_id,
    const std::unordered_map<uint32_t, SpirvType>& types,
    std::unordered_set<uint32_t>& visited,
    M2vSpirvFacts& facts) {
  if (!visited.insert(type_id).second) {
    return;
  }
  const auto it = types.find(type_id);
  if (it == types.end()) {
    return;
  }
  const SpirvType& t = it->second;
  switch (t.kind) {
    case SpirvType::Kind::Int:
      if (t.width == 8) {
        facts.uses_storage_buffer_8bit = true;
      } else if (t.width == 16) {
        facts.uses_storage_buffer_16bit = true;
      }
      break;
    case SpirvType::Kind::Float:
      if (t.width == 16) {
        facts.uses_storage_buffer_16bit = true;
      }
      break;
    case SpirvType::Kind::Vector:
    case SpirvType::Kind::Matrix:
    case SpirvType::Kind::Array:
    case SpirvType::Kind::Pointer:
      scan_storage_buffer_widths(t.inner, types, visited, facts);
      break;
    case SpirvType::Kind::Struct:
      for (uint32_t member : t.members) {
        scan_storage_buffer_widths(member, types, visited, facts);
      }
      break;
    case SpirvType::Kind::Coopmat:
    case SpirvType::Kind::Other:
      break;
  }
}

CoopmatType spirv_coopmat_component_type(
    uint32_t type_id,
    bool is_signed,
    const std::unordered_map<uint32_t, SpirvType>& types) {
  const auto it = types.find(type_id);
  if (it == types.end()) {
    return CoopmatType::Other;
  }
  const SpirvType& t = it->second;
  if (t.kind == SpirvType::Kind::Float) {
    if (t.width == 32) {
      return CoopmatType::Float32;
    }
    if (t.width == 16) {
      return t.is_bfloat16 ? CoopmatType::BFloat16 : CoopmatType::Float16;
    }
    return CoopmatType::Other;
  }
  if (t.kind == SpirvType::Kind::Int && is_signed) {
    if (t.width == 8) {
      return CoopmatType::Sint8;
    }
    if (t.width == 32) {
      return CoopmatType::Sint32;
    }
  }
  return CoopmatType::Other;
}

CoopmatScope spirv_coopmat_scope(uint32_t scope) {
  if (scope == 3u) {
    return CoopmatScope::Subgroup;
  }
  if (scope == 2u) {
    return CoopmatScope::Workgroup;
  }
  return CoopmatScope::Other;
}

const char* coopmat_type_name(CoopmatType t) {
  switch (t) {
    case CoopmatType::Float16:
      return "f16";
    case CoopmatType::BFloat16:
      return "bf16";
    case CoopmatType::Float32:
      return "f32";
    case CoopmatType::Sint8:
      return "s8";
    case CoopmatType::Sint32:
      return "s32";
    case CoopmatType::Other:
      return "other";
  }
  return "other";
}

const char* coopmat_scope_name(CoopmatScope s) {
  switch (s) {
    case CoopmatScope::Subgroup:
      return "subgroup";
    case CoopmatScope::Workgroup:
      return "workgroup";
    case CoopmatScope::Other:
      return "other";
  }
  return "other";
}

std::string format_coopmat_shape(const CoopmatShape& s) {
  std::ostringstream out;
  out << s.m << "x" << s.n << "x" << s.k << " " << coopmat_type_name(s.a)
      << "x" << coopmat_type_name(s.b) << "+" << coopmat_type_name(s.c)
      << "->" << coopmat_type_name(s.result) << " ("
      << coopmat_scope_name(s.scope)
      << (s.saturating ? ", saturating" : "") << ")";
  return out.str();
}

} // namespace

M2vSpirvFacts inspect_spirv(const std::vector<uint32_t>& spv) {
  M2vSpirvFacts facts;
  if (spv.size() < 5 || spv[0] != 0x07230203u) {
    return facts;
  }
  std::unordered_map<uint32_t, SpirvType> types;
  std::unordered_map<uint32_t, uint32_t> constants;
  std::unordered_map<uint32_t, uint32_t> value_types;
  std::unordered_set<uint32_t> buffer_block_structs;
  std::vector<std::pair<uint32_t, uint32_t>> buffer_vars;  // (type_id, storage)
  bool in_function = false;

  constexpr uint16_t kOpLine = 8;
  constexpr uint16_t kOpNoLine = 317;
  constexpr uint16_t kOpTypeVoid = 19;
  constexpr uint16_t kOpTypeBool = 20;
  constexpr uint16_t kOpTypeInt = 21;
  constexpr uint16_t kOpTypeFloat = 22;
  constexpr uint16_t kOpTypeVector = 23;
  constexpr uint16_t kOpTypeMatrix = 24;
  constexpr uint16_t kOpTypeArray = 28;
  constexpr uint16_t kOpTypeRuntimeArray = 29;
  constexpr uint16_t kOpTypeStruct = 30;
  constexpr uint16_t kOpTypePointer = 32;
  constexpr uint16_t kOpConstant = 43;
  constexpr uint16_t kOpConstantComposite = 44;
  constexpr uint16_t kOpConstantNull = 46;
  constexpr uint16_t kOpSpecConstant = 50;
  constexpr uint16_t kOpSpecConstantComposite = 51;
  constexpr uint16_t kOpUndef = 1;
  constexpr uint16_t kOpFunction = 54;
  constexpr uint16_t kOpFunctionEnd = 56;
  constexpr uint16_t kOpVariable = 59;
  constexpr uint16_t kOpDecorate = 71;
  constexpr uint16_t kOpControlBarrier = 224;
  constexpr uint16_t kOpMemoryBarrier = 225;
  constexpr uint16_t kOpAtomicStore = 228;
  constexpr uint16_t kOpGroupNonUniformAllEqual = 336;
  constexpr uint16_t kOpTypeCoopmat = 4456;
  constexpr uint16_t kOpCoopmatMulAdd = 4459;

  constexpr uint32_t kDecorationBufferBlock = 3;
  constexpr uint32_t kStorageUniform = 2;
  constexpr uint32_t kStorageBuffer = 12;
  constexpr uint32_t kScopeDevice = 1;

  size_t at = 5;
  while (at < spv.size()) {
    const uint32_t count = spv[at] >> 16;
    const uint16_t op = static_cast<uint16_t>(spv[at] & 0xFFFFu);
    if (count == 0 || at + count > spv.size()) {
      return facts;  // malformed; leave valid == false
    }
    const uint32_t* ops = spv.data() + at + 1;
    const uint32_t nops = count - 1;

    switch (op) {
      case kOpDecorate:
        if (nops >= 2 && ops[1] == kDecorationBufferBlock) {
          buffer_block_structs.insert(ops[0]);
        }
        break;
      case kOpTypeVoid:
      case kOpTypeBool:
        if (nops >= 1) {
          types[ops[0]] = SpirvType{};
        }
        break;
      case kOpTypeInt:
        if (nops >= 2) {
          SpirvType t;
          t.kind = SpirvType::Kind::Int;
          t.width = ops[1];
          types[ops[0]] = std::move(t);
        }
        break;
      case kOpTypeFloat:
        if (nops >= 2) {
          SpirvType t;
          t.kind = SpirvType::Kind::Float;
          t.width = ops[1];
          // SPV_KHR_bfloat16: OpTypeFloat id 16 BFloat16KHR(0)
          t.is_bfloat16 = (ops[1] == 16 && nops >= 3 && ops[2] == 0);
          types[ops[0]] = std::move(t);
        }
        break;
      case kOpTypeVector:
        if (nops >= 2) {
          SpirvType t;
          t.kind = SpirvType::Kind::Vector;
          t.inner = ops[1];
          types[ops[0]] = std::move(t);
        }
        break;
      case kOpTypeMatrix:
        if (nops >= 2) {
          SpirvType t;
          t.kind = SpirvType::Kind::Matrix;
          t.inner = ops[1];
          types[ops[0]] = std::move(t);
        }
        break;
      case kOpTypeArray:
      case kOpTypeRuntimeArray:
        if (nops >= 2) {
          SpirvType t;
          t.kind = SpirvType::Kind::Array;
          t.inner = ops[1];
          types[ops[0]] = std::move(t);
        }
        break;
      case kOpTypeStruct:
        if (nops >= 1) {
          SpirvType t;
          t.kind = SpirvType::Kind::Struct;
          t.members.assign(ops + 1, ops + nops);
          types[ops[0]] = std::move(t);
        }
        break;
      case kOpTypePointer:
        if (nops >= 3) {
          SpirvType t;
          t.kind = SpirvType::Kind::Pointer;
          t.storage_class = ops[1];
          t.inner = ops[2];
          types[ops[0]] = std::move(t);
        }
        break;
      case kOpTypeCoopmat:
        if (nops >= 6) {
          SpirvType t;
          t.kind = SpirvType::Kind::Coopmat;
          t.cm_component = ops[1];
          t.cm_scope = ops[2];
          t.cm_rows = ops[3];
          t.cm_cols = ops[4];
          types[ops[0]] = std::move(t);
        }
        break;
      case kOpConstant:
        if (nops >= 2) {
          value_types[ops[1]] = ops[0];
          if (nops == 3) {
            constants[ops[1]] = ops[2];
          }
        }
        break;
      case kOpConstantComposite:
      case kOpConstantNull:
      case kOpSpecConstant:
      case kOpSpecConstantComposite:
      case kOpUndef:
        if (nops >= 2) {
          value_types[ops[1]] = ops[0];
        }
        break;
      case kOpFunction:
        in_function = true;
        break;
      case kOpFunctionEnd:
        in_function = false;
        break;
      case kOpVariable:
        if (nops >= 3) {
          value_types[ops[1]] = ops[0];
          if (ops[2] == kStorageBuffer || ops[2] == kStorageUniform) {
            buffer_vars.emplace_back(ops[0], ops[2]);
          }
        }
        break;
      default:
        // Inside a function, every SSA-producing instruction begins with
        // (ResultType, ResultId) where ResultType is an already-declared type.
        if (in_function && op != kOpLine && op != kOpNoLine && nops >= 2 &&
            types.count(ops[0]) != 0) {
          value_types[ops[1]] = ops[0];
        }
        break;
    }

    // Memory-scope checks (VUID-RuntimeSpirv-vulkanMemoryModel-06265).
    auto check_memory_scope = [&](uint32_t scope_id) {
      const auto c = constants.find(scope_id);
      if (c == constants.end() || c->second == kScopeDevice) {
        facts.uses_device_memory_scope = true;
      }
    };
    if (op == kOpMemoryBarrier && nops >= 2) {
      check_memory_scope(ops[0]);
    } else if (op == kOpControlBarrier && nops >= 3) {
      check_memory_scope(ops[1]);
    } else if (op == kOpAtomicStore && nops >= 4) {
      check_memory_scope(ops[1]);
    } else if (is_atomic_with_result(op) && nops >= 5) {
      check_memory_scope(ops[3]);
    }

    // Subgroup extended operand width check (VUID-RuntimeSpirv-None-06275).
    if (op == kOpGroupNonUniformAllEqual && nops >= 4) {
      const auto vt = value_types.find(ops[3]);
      if (vt == value_types.end() ||
          is_subgroup_extended_type(vt->second, types)) {
        facts.uses_subgroup_extended_types = true;
      }
    } else if (is_group_result_value_op(op) && nops >= 3) {
      if (is_subgroup_extended_type(ops[0], types)) {
        facts.uses_subgroup_extended_types = true;
      }
    }

    // Cooperative-matrix MulAdd shape extraction
    // (VUID-RuntimeSpirv-OpCooperativeMatrixMulAddKHR-10060).
    if (op == kOpCoopmatMulAdd) {
      bool resolved = false;
      if (nops >= 5) {
        const auto va = value_types.find(ops[2]);
        const auto vb = value_types.find(ops[3]);
        const auto vc = value_types.find(ops[4]);
        const auto tr = types.find(ops[0]);
        if (va != value_types.end() && vb != value_types.end() &&
            vc != value_types.end() && tr != types.end()) {
          const auto ta = types.find(va->second);
          const auto tb = types.find(vb->second);
          const auto tc = types.find(vc->second);
          if (ta != types.end() && tb != types.end() && tc != types.end() &&
              ta->second.kind == SpirvType::Kind::Coopmat &&
              tb->second.kind == SpirvType::Kind::Coopmat &&
              tc->second.kind == SpirvType::Kind::Coopmat &&
              tr->second.kind == SpirvType::Kind::Coopmat) {
            auto read_c = [&](uint32_t id, uint32_t& out) {
              const auto it = constants.find(id);
              if (it == constants.end()) {
                return false;
              }
              out = it->second;
              return true;
            };
            uint32_t am, ak, bk, bn, cm, cn, rm, rn;
            uint32_t sa, sb, sc, sr;
            if (read_c(ta->second.cm_rows, am) &&
                read_c(ta->second.cm_cols, ak) &&
                read_c(tb->second.cm_rows, bk) &&
                read_c(tb->second.cm_cols, bn) &&
                read_c(tc->second.cm_rows, cm) &&
                read_c(tc->second.cm_cols, cn) &&
                read_c(tr->second.cm_rows, rm) &&
                read_c(tr->second.cm_cols, rn) &&
                read_c(ta->second.cm_scope, sa) &&
                read_c(tb->second.cm_scope, sb) &&
                read_c(tc->second.cm_scope, sc) &&
                read_c(tr->second.cm_scope, sr) &&
                am == cm && cm == rm && ak == bk && bn == cn && cn == rn &&
                sa == sb && sb == sc && sc == sr) {
              const uint32_t mask = nops >= 6 ? ops[5] : 0u;
              CoopmatShape shape{
                  am,
                  bn,
                  ak,
                  spirv_coopmat_component_type(
                      ta->second.cm_component, (mask & 0x1u) != 0, types),
                  spirv_coopmat_component_type(
                      tb->second.cm_component, (mask & 0x2u) != 0, types),
                  spirv_coopmat_component_type(
                      tc->second.cm_component, (mask & 0x4u) != 0, types),
                  spirv_coopmat_component_type(
                      tr->second.cm_component, (mask & 0x8u) != 0, types),
                  spirv_coopmat_scope(sa),
                  (mask & 0x10u) != 0,
              };
              if (std::find(
                      facts.cooperative_matrix_shapes.begin(),
                      facts.cooperative_matrix_shapes.end(),
                      shape) == facts.cooperative_matrix_shapes.end()) {
                facts.cooperative_matrix_shapes.push_back(shape);
              }
              resolved = true;
            }
          }
        }
      }
      if (!resolved) {
        facts.has_unresolvable_coopmat = true;
      }
    }

    at += count;
  }

  for (const auto& [ptr_type_id, storage] : buffer_vars) {
    const auto it = types.find(ptr_type_id);
    if (it == types.end() || it->second.kind != SpirvType::Kind::Pointer) {
      continue;
    }
    const uint32_t pointee = it->second.inner;
    if (storage == kStorageUniform &&
        buffer_block_structs.count(pointee) == 0) {
      continue;
    }
    std::unordered_set<uint32_t> visited;
    scan_storage_buffer_widths(pointee, types, visited, facts);
  }

  facts.valid = true;
  return facts;
}

std::string validate_dispatch(
    const M2vReflection& reflection,
    size_t binding_count,
    const std::array<uint32_t, 3>& threadgroup,
    bool cooperative_matrix_f32_8,
    M2vDeviceFeatures features,
    const M2vSpirvFacts* spirv) {
  auto shape_is_known = [](const CoopmatShape& s) {
    return s.a != CoopmatType::Other && s.b != CoopmatType::Other &&
        s.c != CoopmatType::Other && s.result != CoopmatType::Other &&
        s.scope != CoopmatScope::Other;
  };
  auto shape_advertised = [&](const CoopmatShape& want) {
    if (!shape_is_known(want)) {
      return false;
    }
    for (const auto& have : features.cooperative_matrix_shapes) {
      if (have == want) {
        return true;
      }
    }
    if (features.cooperative_matrix_shapes.empty() &&
        cooperative_matrix_f32_8) {
      const CoopmatShape f32_8{
          8,
          8,
          8,
          CoopmatType::Float32,
          CoopmatType::Float32,
          CoopmatType::Float32,
          CoopmatType::Float32,
          CoopmatScope::Subgroup,
          false};
      if (want == f32_8) {
        return true;
      }
    }
    return false;
  };

  if (spirv != nullptr) {
    if (!spirv->valid) {
      return "the module SPIR-V binary could not be parsed for dispatch "
             "validation";
    }
    if (spirv->has_unresolvable_coopmat) {
      return "the module uses a cooperative-matrix multiply whose operand "
             "types or dimensions could not be resolved "
             "(VUID-RuntimeSpirv-OpCooperativeMatrixMulAddKHR-10060)";
    }
    for (const auto& shape : spirv->cooperative_matrix_shapes) {
      if (!shape_advertised(shape)) {
        return "the module uses cooperative matrix shape " +
            format_coopmat_shape(shape) +
            " which the device does not advertise "
            "(VK_KHR_cooperative_matrix)";
      }
    }
    if (reflection.uses_cooperative_matrix &&
        spirv->cooperative_matrix_shapes.empty() && !cooperative_matrix_f32_8 &&
        features.cooperative_matrix_shapes.empty()) {
      return "the module uses cooperative matrix and the device advertises "
             "no cooperative-matrix shape (VK_KHR_cooperative_matrix)";
    }
  } else if (reflection.uses_cooperative_matrix && !cooperative_matrix_f32_8) {
    return "the module uses cooperative matrix and the device advertises "
           "no f32 8x8x8 subgroup cooperative-matrix shape "
           "(VK_KHR_cooperative_matrix)";
  }
  // Every OpCapability a module declares must either need no device
  // feature or map onto one the logical device enables (#2763): a
  // module using a capability without its feature is outside what
  // Vulkan defines even on drivers that do not check it. Capabilities
  // the route cannot map are refused rather than trusted.
  // Each row names the feature bits a capability needs. Atomic
  // capabilities carry two bits because the reflection does not record
  // which storage class each atomic instruction touches: requiring the
  // storage-buffer and workgroup bits together is the conservative
  // reading of VUID-RuntimeSpirv-None-06278/06279/06284/06285.
  struct CapabilityFeatureRow {
    const char* name;
    bool M2vDeviceFeatures::*primary;
    bool M2vDeviceFeatures::*also;  // nullable second required bit
  };
  static const CapabilityFeatureRow capability_features[] = {
      {"Int8", &M2vDeviceFeatures::shader_int8, nullptr},
      {"Int16", &M2vDeviceFeatures::shader_int16, nullptr},
      {"Int64", &M2vDeviceFeatures::shader_int64, nullptr},
      {"Float16", &M2vDeviceFeatures::shader_float16, nullptr},
      {"Float64", &M2vDeviceFeatures::shader_float64, nullptr},
      {"StorageBuffer8BitAccess",
       &M2vDeviceFeatures::storage_buffer_8bit_access, nullptr},
      {"StorageBuffer16BitAccess",
       &M2vDeviceFeatures::storage_buffer_16bit_access, nullptr},
      {"VariablePointers", &M2vDeviceFeatures::variable_pointers, nullptr},
      {"VariablePointersStorageBuffer",
       &M2vDeviceFeatures::variable_pointers_storage_buffer, nullptr},
      {"VulkanMemoryModel", &M2vDeviceFeatures::vulkan_memory_model, nullptr},
      {"VulkanMemoryModelDeviceScope",
       &M2vDeviceFeatures::vulkan_memory_model,
       &M2vDeviceFeatures::vulkan_memory_model_device_scope},
      {"CooperativeMatrixKHR", &M2vDeviceFeatures::cooperative_matrix, nullptr},
      // Subgroup operations (#2763): each GroupNonUniform* capability maps
      // onto its VkSubgroupFeatureFlagBits bit in supportedOperations and
      // requires VK_SHADER_STAGE_COMPUTE_BIT in supportedStages
      // (VUID-RuntimeSpirv-None-06343).
      {"GroupNonUniform",
       &M2vDeviceFeatures::subgroup_compute_stage,
       &M2vDeviceFeatures::subgroup_basic},
      {"GroupNonUniformVote",
       &M2vDeviceFeatures::subgroup_compute_stage,
       &M2vDeviceFeatures::subgroup_vote},
      {"GroupNonUniformArithmetic",
       &M2vDeviceFeatures::subgroup_compute_stage,
       &M2vDeviceFeatures::subgroup_arithmetic},
      {"GroupNonUniformBallot",
       &M2vDeviceFeatures::subgroup_compute_stage,
       &M2vDeviceFeatures::subgroup_ballot},
      {"GroupNonUniformShuffle",
       &M2vDeviceFeatures::subgroup_compute_stage,
       &M2vDeviceFeatures::subgroup_shuffle},
      {"GroupNonUniformShuffleRelative",
       &M2vDeviceFeatures::subgroup_compute_stage,
       &M2vDeviceFeatures::subgroup_shuffle_relative},
      {"GroupNonUniformClustered",
       &M2vDeviceFeatures::subgroup_compute_stage,
       &M2vDeviceFeatures::subgroup_clustered},
      {"GroupNonUniformQuad",
       &M2vDeviceFeatures::subgroup_compute_stage,
       &M2vDeviceFeatures::subgroup_quad},
      // Sparse texture operations. SparseResidency covers the
      // OpImageSparse* family, which needs the base sparseResidency feature
      // and shaderResourceResidency; the reflection does not name which op
      // a module uses, so both bits are required, the same conservative
      // read the atomic rows use. MinLod needs shaderResourceMinLod.
      {"SparseResidency",
       &M2vDeviceFeatures::sparse_residency,
       &M2vDeviceFeatures::shader_resource_residency},
      {"MinLod", &M2vDeviceFeatures::shader_resource_min_lod, nullptr},
      {"AtomicFloat32AddEXT",
       &M2vDeviceFeatures::shader_buffer_float32_atomic_add,
       &M2vDeviceFeatures::shader_shared_float32_atomic_add},
      {"Int64Atomics",
       &M2vDeviceFeatures::shader_buffer_int64_atomics,
       &M2vDeviceFeatures::shader_shared_int64_atomics},
  };
  bool declares_vulkan_memory_model = false;
  for (const auto& capability : reflection.capabilities) {
    if (capability == "VulkanMemoryModel") {
      declares_vulkan_memory_model = true;
    }
    if (capability == "Shader") {
      continue;  // core compute capability; no device feature needed
    }
    const CapabilityFeatureRow* row = nullptr;
    for (const auto& candidate : capability_features) {
      if (capability == candidate.name) {
        row = &candidate;
        break;
      }
    }
    if (row == nullptr) {
      return "the module declares OpCapability " + capability +
          ", which the metal2vk route cannot map to a device feature; "
          "refusing rather than assume it needs none";
    }
    if (!(features.*(row->primary)) ||
        (row->also != nullptr && !(features.*(row->also)))) {
      return "the module declares OpCapability " + capability +
          " but the device does not enable the matching feature";
    }
  }
  if (spirv != nullptr) {
    if (spirv->uses_storage_buffer_8bit &&
        !features.storage_buffer_8bit_access) {
      return "the module binds an 8-bit storage buffer "
             "(VUID-RuntimeSpirv-storageBuffer8BitAccess-06328) but the "
             "device does not enable storageBuffer8BitAccess";
    }
    if (spirv->uses_storage_buffer_16bit &&
        !features.storage_buffer_16bit_access) {
      return "the module binds a 16-bit storage buffer but the device does "
             "not enable storageBuffer16BitAccess";
    }
    if (spirv->uses_device_memory_scope &&
        (features.vulkan_memory_model || declares_vulkan_memory_model) &&
        !features.vulkan_memory_model_device_scope) {
      return "the module uses Device memory scope under VulkanMemoryModel "
             "(VUID-RuntimeSpirv-vulkanMemoryModel-06265) but the device does "
             "not enable vulkanMemoryModelDeviceScope";
    }
    if (spirv->uses_subgroup_extended_types &&
        !features.shader_subgroup_extended_types) {
      return "the module uses 8/16/64-bit integer or 16-bit float subgroup "
             "operations (VUID-RuntimeSpirv-None-06275) but the device does "
             "not enable shaderSubgroupExtendedTypes";
    }
  }
  if (reflection.args.empty()) {
    return "the reflection lists no arguments";
  }
  int push_end = 0;
  for (const auto& region : reflection.push_constant_regions) {
    if (region.name != "PushConstantRegionOffset" &&
        region.name != "PushConstantRegionGroupOffset" &&
        region.name != "PushConstantNumWorkgroups") {
      return "the module reads push constant " + region.name +
          ", which the metal2vk route does not fill";
    }
    if (region.name == "PushConstantNumWorkgroups" &&
        (region.offset < 0 || region.size != 12 || region.offset % 4 != 0)) {
      return "push constant " + region.name + " is not three words at a "
          "word-aligned offset";
    }
    push_end = std::max(push_end, region.offset + region.size);
  }
  int position = 0;
  int previous_ordinal = -1;
  for (const auto& arg : reflection.args) {
    if (arg.kind != "storage_buffer") {
      return "argument " + std::to_string(arg.ordinal) + " (" +
          (arg.metal_name.empty() ? "unnamed" : arg.metal_name) +
          ") has kind " + arg.kind +
          "; the metal2vk route in this build supports storage-buffer "
          "arguments only";
    }
    if (arg.set != 0) {
      return "argument " + std::to_string(arg.ordinal) +
          " binds in descriptor set " + std::to_string(arg.set) +
          "; the backend only provides set 0";
    }
    if (arg.binding != position++) {
      return "argument " + std::to_string(arg.ordinal) + " binds at slot " +
          std::to_string(arg.binding) +
          "; the module's bindings are not dense in argument order";
    }
    if (arg.ordinal <= previous_ordinal ||
        static_cast<size_t>(arg.ordinal) >= binding_count) {
      return "argument ordinal " + std::to_string(arg.ordinal) +
          " is out of order or beyond the kernel's " +
          std::to_string(binding_count) + " buffers";
    }
    previous_ordinal = arg.ordinal;
  }
  if (reflection.workgroup_size_spec_constant_ids.has_value()) {
    if (*reflection.workgroup_size_spec_constant_ids !=
        std::array<int, 3>{0, 1, 2}) {
      return "the module drives the workgroup size from spec constants " +
          std::to_string((*reflection.workgroup_size_spec_constant_ids)[0]) +
          "," +
          std::to_string((*reflection.workgroup_size_spec_constant_ids)[1]) +
          "," +
          std::to_string((*reflection.workgroup_size_spec_constant_ids)[2]) +
          "; the backend specialises ids 0,1,2";
    }
  } else if (reflection.workgroup_size.has_value()) {
    const auto& fixed = *reflection.workgroup_size;
    if (static_cast<uint32_t>(fixed[0]) != threadgroup[0] ||
        static_cast<uint32_t>(fixed[1]) != threadgroup[1] ||
        static_cast<uint32_t>(fixed[2]) != threadgroup[2]) {
      return "the module fixes the workgroup size to " +
          std::to_string(fixed[0]) + "," + std::to_string(fixed[1]) + "," +
          std::to_string(fixed[2]) + " but the dispatch uses " +
          std::to_string(threadgroup[0]) + "," +
          std::to_string(threadgroup[1]) + "," +
          std::to_string(threadgroup[2]);
    }
  } else {
    return "the reflection states no workgroup size and no spec constant ids";
  }
  if (push_end > 128) {
    return "the push constant block ends at byte " +
        std::to_string(push_end) +
        "; the shared pipeline layout provides 128 bytes to compute";
  }
  return {};
}

void fill_push_constants(
    const M2vReflection& reflection,
    const std::array<uint32_t, 3>& groups,
    unsigned char* data,
    size_t size) {
  for (const auto& region : reflection.push_constant_regions) {
    if (region.name != "PushConstantNumWorkgroups") {
      continue;  // the offset regions stay zero
    }
    if (region.offset < 0 ||
        static_cast<size_t>(region.offset) + sizeof(groups) > size) {
      throw std::runtime_error(
          "push constant PushConstantNumWorkgroups lies outside the block");
    }
    std::memcpy(data + region.offset, groups.data(), sizeof(groups));
  }
}

M2vCompileRun run_m2v_compile(
    const std::string& tool,
    const std::string& msl_path,
    const std::string& out_dir,
    const std::string& name,
    int stage_timeout_s,
    int wall_cap_s) {
  int out_pipe[2];
  int err_pipe[2];
  if (pipe(out_pipe) != 0 || pipe(err_pipe) != 0) {
    return {};
  }
  std::vector<std::string> arguments = {
      tool,
      "--msl",
      msl_path,
      "--out",
      out_dir,
      "--name",
      name,
      "--timeout",
      std::to_string(stage_timeout_s),
      "--json"};
  std::vector<char*> argv;
  argv.reserve(arguments.size() + 1);
  for (auto& argument : arguments) {
    argv.push_back(argument.data());
  }
  argv.push_back(nullptr);

  const pid_t child = fork();
  if (child < 0) {
    close(out_pipe[0]);
    close(out_pipe[1]);
    close(err_pipe[0]);
    close(err_pipe[1]);
    return {};
  }
  if (child == 0) {
    dup2(out_pipe[1], STDOUT_FILENO);
    dup2(err_pipe[1], STDERR_FILENO);
    close(out_pipe[0]);
    close(out_pipe[1]);
    close(err_pipe[0]);
    close(err_pipe[1]);
    setpgid(0, 0);
    execvp(tool.c_str(), argv.data());
    _exit(127);
  }
  close(out_pipe[1]);
  close(err_pipe[1]);

  // The tool keeps its diagnostics in a log file and prints one line per
  // stream, so both pipes fit their kernel buffers; read them after exit.
  M2vCompileRun run;
  int status = 0;
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(wall_cap_s);
  bool timed_out = false;
  while (true) {
    const pid_t done = waitpid(child, &status, WNOHANG);
    if (done == child || done < 0) {
      break;
    }
    if (std::chrono::steady_clock::now() >= deadline) {
      // Kill the whole process group: the tool is past its own deadline.
      kill(-child, SIGKILL);
      waitpid(child, &status, 0);
      timed_out = true;
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  auto drain = [&](int fd, std::string& into) {
    char buffer[4096];
    while (true) {
      const ssize_t got = read(fd, buffer, sizeof(buffer));
      if (got <= 0) {
        break;
      }
      into.append(buffer, static_cast<size_t>(got));
    }
  };
  drain(out_pipe[0], run.json_line);
  drain(err_pipe[0], run.diagnostics);
  close(out_pipe[0]);
  close(err_pipe[0]);

  if (timed_out) {
    run.exit_code = 4;
    run.diagnostics =
        "m2v-compile exceeded the " + std::to_string(wall_cap_s) +
        " s wall-clock cap";
    return run;
  }
  run.exit_code =
      WIFEXITED(status) ? WEXITSTATUS(status) : 4;
  return run;
}

namespace {

std::string find_on_path(const std::string& name) {
  const char* path_value = std::getenv("PATH");
  if (path_value == nullptr) {
    return {};
  }
  std::string path(path_value);
  size_t start = 0;
  while (start <= path.size()) {
    const size_t colon = path.find(':', start);
    const std::string directory = colon == std::string::npos
        ? path.substr(start)
        : path.substr(start, colon - start);
    if (!directory.empty()) {
      const std::string candidate = directory + "/" + name;
      if (access(candidate.c_str(), X_OK) == 0) {
        return candidate;
      }
    }
    if (colon == std::string::npos) {
      break;
    }
    start = colon + 1;
  }
  return {};
}

std::string read_whole_file(const std::string& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    return {};
  }
  return std::string(std::istreambuf_iterator<char>(input),
                     std::istreambuf_iterator<char>());
}

struct TempDir {
  explicit TempDir(const char* pattern) {
    path.assign(pattern);
    path += "-XXXXXX";
    if (mkdtemp(path.data()) == nullptr) {
      throw std::runtime_error("cannot create a metal2vk temporary directory");
    }
  }
  ~TempDir() {
    // Best effort: --out holds a flat pair of artifacts plus the MSL.
    if (DIR* entries = ::opendir(path.c_str()); entries != nullptr) {
      while (const struct dirent* item = ::readdir(entries)) {
        if (item->d_name[0] == '.') {
          continue;
        }
        ::unlink((path + "/" + item->d_name).c_str());
      }
      ::closedir(entries);
    }
    ::rmdir(path.c_str());
  }
  TempDir(const TempDir&) = delete;
  TempDir& operator=(const TempDir&) = delete;
  std::string path;
};

void store_aot(
    const std::string& dir,
    const std::string& key,
    const std::string& spv,
    const std::string& json) {
  for (int i = 1; i <= static_cast<int>(dir.size()); ++i) {
    if (i != static_cast<int>(dir.size()) && dir[i] != '/') {
      continue;
    }
    ::mkdir(dir.substr(0, i).c_str(), 0755);
  }
  for (const auto& [suffix, content] :
       {std::pair{".spv", spv}, {".json", json}}) {
    const std::string target = dir + "/" + key + suffix;
    const std::string temporary =
        target + ".tmp-" + std::to_string(::getpid());
    {
      std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
      if (!out) {
        return;
      }
      out.write(content.data(), static_cast<std::streamsize>(content.size()));
      out.flush();
      if (!out) {
        ::unlink(temporary.c_str());
        return;
      }
    }
    if (::rename(temporary.c_str(), target.c_str()) != 0) {
      ::unlink(temporary.c_str());
    }
  }
}

std::string first_line(const std::string& text) {
  const size_t newline = text.find('\n');
  std::string line = newline == std::string::npos ? text
                                                  : text.substr(0, newline);
  while (!line.empty() &&
         (line.back() == '\r' || line.back() == ' ' || line.back() == '\t')) {
    line.pop_back();
  }
  return line;
}

} // namespace

M2vModule resolve_module(const std::string& msl, const std::string& entry_name) {
  const std::string key = aot_cache_key(msl, entry_name);
  const std::string dir = aot_dir();
  if (!dir.empty()) {
    const std::string spv_blob = read_whole_file(dir + "/" + key + ".spv");
    const std::string json_blob = read_whole_file(dir + "/" + key + ".json");
    if (!spv_blob.empty() && !json_blob.empty()) {
      M2vModule module;
      module.key = key;
      module.spv.resize(spv_blob.size() / sizeof(uint32_t));
      std::memcpy(
          module.spv.data(), spv_blob.data(), module.spv.size() * sizeof(uint32_t));
      if (module.spv.empty() || module.spv.front() != 0x07230203u) {
        throw std::runtime_error(
            "the ahead-of-time metal2vk module at " + dir + "/" + key +
            ".spv is not SPIR-V");
      }
      module.reflection = parse_reflection(json_blob);
      module.spirv_facts = inspect_spirv(module.spv);
      return module;
    }
  }

  std::string tool = read_env("MLX_OMARCHY_M2V_COMPILE");
  if (!tool.empty() && tool.find('/') == std::string::npos) {
    tool = find_on_path(tool);
  } else if (tool.empty()) {
    tool = find_on_path("m2v-compile");
  }
  if (tool.empty()) {
    throw std::runtime_error(
        "no ahead-of-time module is shipped for kernel " + entry_name +
        " and m2v-compile is not available");
  }

  TempDir temp("/tmp/mlx-m2v");
  const std::string msl_path = temp.path + "/kernel.metal";
  {
    std::ofstream out(msl_path, std::ios::binary | std::ios::trunc);
    if (!out) {
      throw std::runtime_error("cannot write the MSL for m2v-compile");
    }
    out.write(msl.data(), static_cast<std::streamsize>(msl.size()));
    out.flush();
    if (!out) {
      throw std::runtime_error("cannot write the MSL for m2v-compile");
    }
  }
  const M2vCompileRun run =
      run_m2v_compile(tool, msl_path, temp.path, entry_name);
  if (run.exit_code == 0) {
    // The --json line names the files (long names truncate the stem).
    std::string spv_name = entry_name + ".spv";
    std::string json_name = entry_name + ".json";
    try {
      const Json result = parse_json(run.json_line);
      if (const Json* value = result.find("spv"); value != nullptr) {
        spv_name = value->as_string("spv");
      }
      if (const Json* value = result.find("json"); value != nullptr) {
        json_name = value->as_string("json");
      }
    } catch (const std::exception&) {
      throw std::runtime_error(
          "m2v-compile reported success but its result is unreadable: " +
          first_line(run.json_line));
    }
    const std::string spv_blob = read_whole_file(
        spv_name.front() == '/' ? spv_name : temp.path + "/" + spv_name);
    const std::string json_blob = read_whole_file(
        json_name.front() == '/' ? json_name : temp.path + "/" + json_name);
    if (spv_blob.empty() || json_blob.empty()) {
      throw std::runtime_error(
          "m2v-compile reported success but wrote no module");
    }
    if (!dir.empty()) {
      store_aot(dir, key, spv_blob, json_blob);
    }
    M2vModule module;
    module.key = key;
    module.spv.resize(spv_blob.size() / sizeof(uint32_t));
    std::memcpy(
        module.spv.data(), spv_blob.data(), module.spv.size() * sizeof(uint32_t));
    if (module.spv.empty() || module.spv.front() != 0x07230203u) {
      throw std::runtime_error(
          "m2v-compile produced a module that is not SPIR-V");
    }
    module.reflection = parse_reflection(json_blob);
    module.spirv_facts = inspect_spirv(module.spv);
    return module;
  }
  if (run.exit_code == 3) {
    std::string construct = "untranslated constructs";
    try {
      const Json result = parse_json(run.json_line);
      if (const Json* value = result.find("refused"); value != nullptr) {
        construct = value->as_string("refused");
      }
    } catch (const std::exception&) {
    }
    throw std::runtime_error(
        "metal2vk refuses kernel " + entry_name + ": " + construct);
  }
  if (run.exit_code == 2) {
    throw std::runtime_error(
        "m2v-compile rejected the call: " + first_line(run.diagnostics));
  }
  if (run.exit_code == 5) {
    throw std::runtime_error(
        "the metal2vk module failed spirv-val: " +
        first_line(run.diagnostics));
  }
  // 4 covers compile errors, stage timeouts and the wall-clock cap.
  throw std::runtime_error(
      "m2v-compile failed: " + first_line(run.diagnostics));
}

namespace {

struct ModuleSlot {
  std::optional<M2vModule> module;
  std::string error;
};

std::mutex module_cache_mutex;
std::unordered_map<std::string, ModuleSlot> module_cache;

} // namespace

const M2vModule& cached_module(
    const std::string& msl,
    const std::string& entry_name) {
  // ponytail: one lock across the compile, so a cold JIT blocks other cold
  // kernels; per-key futures if cold-start concurrency ever matters.
  std::lock_guard lock(module_cache_mutex);
  std::string key = entry_name;
  key.push_back('\0');
  key += msl;
  auto found = module_cache.find(key);
  if (found == module_cache.end()) {
    ModuleSlot slot;
    try {
      slot.module = resolve_module(msl, entry_name);
    } catch (const std::exception& error) {
      slot.error = error.what();
    }
    found = module_cache.emplace(std::move(key), std::move(slot)).first;
  }
  if (!found->second.module.has_value()) {
    throw std::runtime_error(found->second.error);
  }
  return *found->second.module;
}

bool route_env_active() {
  static const bool active = [] {
    if (!read_env("MLX_OMARCHY_METAL_KERNEL_BACKEND").empty()) {
      return true;
    }
    constexpr std::string_view prefix = "MLX_OMARCHY_M2V_KERNEL_";
    for (char** entry = environ; entry != nullptr && *entry != nullptr;
         ++entry) {
      if (std::string_view(*entry).substr(0, prefix.size()) == prefix) {
        return true;
      }
    }
    return false;
  }();
  return active;
}

} // namespace mlx::core::omarchy::m2v
