// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include "mlx/backend/gpu/device_info.h"
#include "mlx/backend/omarchy/compute.h"
#include "mlx/backend/omarchy/encoder.h"
#include "mlx/backend/omarchy/trace.h"
#include "mlx/fast.h"
#include "mlx/ops.h"
#include "mlx/stream.h"
#include "mlx/transforms.h"

using namespace mlx::core;

namespace {

constexpr int kHk = 16;
constexpr int kD = 128;

Stream gpu_stream() {
  set_default_device(Device::gpu);
  return new_stream(Device::gpu);
}

bool compute_available() {
  if (gpu::is_available()) return true;
  std::cout << "Skipping: no qualifying Vulkan device\n";
  return false;
}

std::vector<float> values(size_t n, uint32_t seed, float scale) {
  std::vector<float> out(n);
  for (float& value : out) {
    seed = seed * 1664525u + 1013904223u;
    value = (static_cast<float>(seed % 20001u) / 10000.0f - 1.0f) * scale;
  }
  return out;
}

void round_bf16(std::vector<float>& data) {
  for (float& value : data) {
    uint32_t bits = std::bit_cast<uint32_t>(value);
    bits = (bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u;
    value = std::bit_cast<float>(bits);
  }
}

std::vector<float> materialize_f32(const array& value, Stream stream) {
  array copy = astype(value, float32, stream);
  copy.eval();
  omarchy::get_command_encoder(stream).synchronize("gdn_maskless_readback");
  const float* data = copy.data<float>();
  return {data, data + copy.size()};
}

struct Reference {
  std::vector<double> y;
  std::vector<double> state;
};

Reference reference(
    const std::vector<float>& q,
    const std::vector<float>& k,
    const std::vector<float>& v,
    const std::vector<float>& g,
    const std::vector<float>& beta,
    int T,
    int Hv,
    const std::vector<float>& h0_data = {}) {
  std::vector<double> initial(
      static_cast<size_t>(Hv) * kD * kD, 0.0);
  if (!h0_data.empty()) {
    for (size_t i = 0; i < initial.size(); ++i) {
      initial[i] = h0_data[i];
    }
  }
  Reference result{
      std::vector<double>(static_cast<size_t>(T) * Hv * kD),
      std::move(initial)};
  std::vector<double> next(result.state.size());
  for (int t = 0; t < T; ++t) {
    for (int h = 0; h < Hv; ++h) {
      const size_t row = (static_cast<size_t>(t) * Hv + h) * kD;
      const size_t state_row = static_cast<size_t>(h) * kD * kD;
      const double gate = g[static_cast<size_t>(t) * Hv + h];
      const double rate = beta[static_cast<size_t>(t) * Hv + h];
      for (int dv = 0; dv < kD; ++dv) {
        const size_t state_offset = state_row + static_cast<size_t>(dv) * kD;
        double kv = 0.0;
        for (int dk = 0; dk < kD; ++dk) {
          kv += result.state[state_offset + dk] * gate * k[row + dk];
        }
        const double delta = (v[row + dv] - kv) * rate;
        double output = 0.0;
        for (int dk = 0; dk < kD; ++dk) {
          const size_t index = state_offset + dk;
          const double updated = result.state[index] * gate + delta * k[row + dk];
          next[index] = updated;
          output += updated * q[row + dk];
        }
        result.y[row + dv] = output;
      }
    }
    result.state.swap(next);
  }
  return result;
}

void check_close(
    const std::vector<float>& got,
    const std::vector<double>& want,
    double tolerance,
    const std::string& label) {
  REQUIRE_EQ(got.size(), want.size());
  double max_error = 0.0;
  for (size_t i = 0; i < got.size(); ++i) {
    max_error = std::max(max_error, std::abs(static_cast<double>(got[i]) - want[i]));
  }
  CHECK_MESSAGE(max_error <= tolerance, label, " max_abs=", max_error);
}

void check_case(int T, int rep, Stream stream) {
  const int Hv = kHk * rep;
  const size_t token_heads = static_cast<size_t>(T) * Hv;
  const size_t activation_size = token_heads * kD;
  auto q_data = values(activation_size, 0x10203040u + T + rep, 0.25f);
  auto k_data = values(activation_size, 0x50607080u + T + rep, 0.25f);
  auto v_data = values(activation_size, 0x90a0b0c0u + T + rep, 0.25f);
  auto g_data = values(token_heads, 0xd0e0f000u + T + rep, 0.07f);
  auto beta_data = values(token_heads, 0x12345678u + T + rep, 0.2f);
  for (float& gate : g_data) gate = 0.92f + std::abs(gate);
  for (float& rate : beta_data) rate = 0.3f + rate;
  round_bf16(q_data);
  round_bf16(k_data);
  round_bf16(v_data);
  round_bf16(beta_data);
  const Reference ref = reference(q_data, k_data, v_data, g_data, beta_data, T, Hv);

  array q = astype(array(q_data.begin(), Shape{1, T, Hv, kD}, float32), bfloat16, stream);
  array k = astype(array(k_data.begin(), Shape{1, T, Hv, kD}, float32), bfloat16, stream);
  array v = astype(array(v_data.begin(), Shape{1, T, Hv, kD}, float32), bfloat16, stream);
  array g = array(g_data.begin(), Shape{1, T, Hv}, float32);
  array beta = astype(array(beta_data.begin(), Shape{1, T, Hv}, float32), bfloat16, stream);
  array h0 = zeros({1, Hv, kD, kD}, float32, stream);
  array mask = ones({1, T}, bool_, stream);
  q.eval(); k.eval(); v.eval(); g.eval(); beta.eval(); h0.eval(); mask.eval();
  omarchy::get_command_encoder(stream).synchronize("gdn_maskless_inputs");

  auto maskless = fast::gated_delta_update(q, k, v, g, beta, h0, std::nullopt, std::nullopt, false, stream);
  auto masked = fast::gated_delta_update(q, k, v, g, beta, h0, mask, std::nullopt, false, stream);
  const std::string label = "GDN T=" + std::to_string(T) + " rep=" + std::to_string(rep);
  check_close(materialize_f32(maskless[0], stream), ref.y, 0.02, label + " maskless y vs fp64");
  check_close(materialize_f32(maskless[1], stream), ref.state, 2e-4, label + " maskless state vs fp64");
  check_close(materialize_f32(masked[0], stream), ref.y, 0.02, label + " masked y vs fp64");
  check_close(materialize_f32(masked[1], stream), ref.state, 2e-4, label + " masked state vs fp64");
}


void check_case_nonzero_state(int T, int rep, Stream stream) {
  const int Hv = kHk * rep;
  const size_t token_heads = static_cast<size_t>(T) * Hv;
  const size_t activation_size = token_heads * kD;
  auto q_data = values(activation_size, 0x10203040u + T + rep, 0.25f);
  auto k_data = values(activation_size, 0x50607080u + T + rep, 0.25f);
  auto v_data = values(activation_size, 0x90a0b0c0u + T + rep, 0.25f);
  auto g_data = values(token_heads, 0xd0e0f000u + T + rep, 0.07f);
  auto beta_data = values(token_heads, 0x12345678u + T + rep, 0.2f);
  for (float& gate : g_data) gate = 0.92f + std::abs(gate);
  for (float& rate : beta_data) rate = 0.3f + rate;
  round_bf16(q_data);
  round_bf16(k_data);
  round_bf16(v_data);
  round_bf16(beta_data);
  // Production starts from zeros, but the recurrence is state-dependent:
  // a non-zero initial state exercises the state path both routes carry.
  auto h0_data = values(static_cast<size_t>(Hv) * kD * kD, 0xbeef1234u + T + rep, 0.1f);
  const Reference ref = reference(q_data, k_data, v_data, g_data, beta_data, T, Hv, h0_data);

  array q = astype(array(q_data.begin(), Shape{1, T, Hv, kD}, float32), bfloat16, stream);
  array k = astype(array(k_data.begin(), Shape{1, T, Hv, kD}, float32), bfloat16, stream);
  array v = astype(array(v_data.begin(), Shape{1, T, Hv, kD}, float32), bfloat16, stream);
  array g = array(g_data.begin(), Shape{1, T, Hv}, float32);
  array beta = astype(array(beta_data.begin(), Shape{1, T, Hv}, float32), bfloat16, stream);
  array h0 = array(h0_data.begin(), Shape{1, Hv, kD, kD}, float32);
  q.eval(); k.eval(); v.eval(); g.eval(); beta.eval(); h0.eval();
  omarchy::get_command_encoder(stream).synchronize("gdn_maskless_inputs_nz");

  auto out = fast::gated_delta_update(q, k, v, g, beta, h0, std::nullopt, std::nullopt, false, stream);
  const std::string label =
      "GDN nz-state T=" + std::to_string(T) + " rep=" + std::to_string(rep);
  check_close(materialize_f32(out[0], stream), ref.y, 0.02, label + " y vs fp64");
  check_close(materialize_f32(out[1], stream), ref.state, 2e-4, label + " state vs fp64");
}

} // namespace

TEST_CASE("GDN prefill carries a non-zero initial state across the hoist boundary") {
  if (!compute_available()) return;
  Stream stream = gpu_stream();
  for (int rep : {1, 2}) {
    for (int T : {512, 519}) {
      check_case_nonzero_state(T, rep, stream);
    }
  }
}


TEST_CASE("GDN maskless prefill preserves fp64 final state across route boundary") {
  if (!compute_available()) return;
  Stream stream = gpu_stream();
  for (int rep : {1, 2, 3}) {
    // 512/519 cross the kkt/qkt-hoist boundary (default ON for T >= 512;
    // MLX_OMARCHY_GDN_HOIST=0 restores the single-dispatch route).
    for (int T : {63, 64, 65, 96, 352, 512, 519}) {
      CAPTURE(T);
      CAPTURE(rep);
      check_case(T, rep, stream);
    }
  }
}

// Real captured Qwen3.5-27B prefill operands (two-head subset: the NaN head
// 29 plus a control head), checked in under fixtures/gdn_coopmat. These are
// the exact operands of the 2026-10-03 defect captures: layer0 exercises
// large-v / small-g ranges, layer12 carries g down to 5.9e-11 (below the
// old 1e-6 gate floor) in head 29. The fused coopmat route must match the
// fp64 per-token reference at the same tolerance the scan route achieves.
#ifndef GDN_FIXTURE_DIR
#define GDN_FIXTURE_DIR "fixtures/gdn_coopmat"
#endif

namespace {

struct FixtureTensors {
  std::vector<float> q, k, v, g, beta;  // token-major [T * Hv * kD] / [T * Hv]
};

std::vector<float> load_bf16_bits(
    const std::string& path, const std::vector<int>& shape) {
  std::ifstream in(path, std::ios::binary);
  REQUIRE(in.good());
  size_t count = 1;
  for (int d : shape) count *= d;
  std::vector<uint16_t> bits(count);
  in.read(reinterpret_cast<char*>(bits.data()), count * sizeof(uint16_t));
  REQUIRE_EQ(static_cast<size_t>(in.gcount()), count * sizeof(uint16_t));
  std::vector<float> out(count);
  for (size_t i = 0; i < count; ++i) {
    uint32_t wide = static_cast<uint32_t>(bits[i]) << 16;
    out[i] = std::bit_cast<float>(wide);
  }
  return out;
}

std::vector<float> load_f32(
    const std::string& path, const std::vector<int>& shape) {
  std::ifstream in(path, std::ios::binary);
  REQUIRE(in.good());
  size_t count = 1;
  for (int d : shape) count *= d;
  std::vector<float> out(count);
  in.read(reinterpret_cast<char*>(out.data()), count * sizeof(float));
  REQUIRE_EQ(static_cast<size_t>(in.gcount()), count * sizeof(float));
  return out;
}

// [H, T, D] fixture files -> token-major [T * H * D] vectors.
FixtureTensors load_fixture(const std::string& tag) {
  // GDN_FIXTURE_DIR in the environment overrides the build-tree path baked
  // in by CMake, for a binary run on a host without that tree.
  const char* env_dir = std::getenv("GDN_FIXTURE_DIR");
  const std::string dir = env_dir != nullptr ? env_dir : GDN_FIXTURE_DIR;
  std::vector<int> qkv_shape = {2, 351, kD};
  std::vector<int> gate_shape = {2, 351};
  FixtureTensors fx;
  auto heads_first = [](std::vector<float> data, int heads, int tokens, int dim) {
    std::vector<float> out(data.size());
    for (int h = 0; h < heads; ++h)
      for (int t = 0; t < tokens; ++t)
        for (int d = 0; d < dim; ++d)
          out[(static_cast<size_t>(t) * heads + h) * dim + d] =
              data[(static_cast<size_t>(h) * tokens + t) * dim + d];
    return out;
  };
  fx.q = heads_first(load_bf16_bits(dir + "/" + tag + ".q.bf16", qkv_shape), 2, 351, kD);
  fx.k = heads_first(load_bf16_bits(dir + "/" + tag + ".k.bf16", qkv_shape), 2, 351, kD);
  fx.v = heads_first(load_bf16_bits(dir + "/" + tag + ".v.bf16", qkv_shape), 2, 351, kD);
  fx.beta = heads_first(load_bf16_bits(dir + "/" + tag + ".beta.bf16", gate_shape), 2, 351, 1);
  fx.g = heads_first(load_f32(dir + "/" + tag + ".g.f32", gate_shape), 2, 351, 1);
  return fx;
}

void check_fixture(const std::string& tag, double state_tol, Stream stream) {
  const FixtureTensors fx = load_fixture(tag);
  const int T = 351;
  const int Hv = 2;
  const Reference ref = reference(fx.q, fx.k, fx.v, fx.g, fx.beta, T, Hv);

  auto mk = [&](const std::vector<float>& data, Shape shape, bool bf) {
    array a = array(data.begin(), shape, float32);
    return bf ? astype(a, bfloat16, stream) : a;
  };
  array q = mk(fx.q, Shape{1, T, Hv, kD}, true);
  array k = mk(fx.k, Shape{1, T, Hv, kD}, true);
  array v = mk(fx.v, Shape{1, T, Hv, kD}, true);
  array g = mk(fx.g, Shape{1, T, Hv}, false);
  array beta = mk(fx.beta, Shape{1, T, Hv}, true);
  array h0 = zeros({1, Hv, kD, kD}, float32, stream);
  array mask = ones({1, T}, bool_, stream);
  q.eval(); k.eval(); v.eval(); g.eval(); beta.eval(); h0.eval(); mask.eval();
  omarchy::get_command_encoder(stream).synchronize("gdn_fixture_inputs");

  const std::string label = "GDN fixture " + tag;
  for (bool with_mask : {false, true}) {
    auto out = with_mask
        ? fast::gated_delta_update(q, k, v, g, beta, h0, mask, std::nullopt, false, stream)
        : fast::gated_delta_update(q, k, v, g, beta, h0, std::nullopt, std::nullopt, false, stream);
    const std::string arm = with_mask ? " masked" : " maskless";
    std::vector<float> y = materialize_f32(out[0], stream);
    std::vector<float> st = materialize_f32(out[1], stream);
    double nan_count = 0;
    double state_err = 0;
    for (size_t i = 0; i < st.size(); ++i) {
      if (!std::isfinite(st[i]) || !std::isfinite(y[i])) nan_count += 1;
    }
    CHECK_MESSAGE(nan_count == 0, label << arm << " NaN/inf count=" << nan_count);
    for (size_t i = 0; i < st.size(); ++i) {
      state_err = std::max(state_err, std::abs(static_cast<double>(st[i]) - ref.state[i]));
    }
    CHECK_MESSAGE(state_err <= state_tol, label << arm << " state max_abs=" << state_err << " tol=" << state_tol);
    // y is bf16 output on O(1..10^2) values: 8 bf16 quanta of the reference.
    double y_err = 0;
    double y_bad = 0;
    for (size_t i = 0; i < y.size(); ++i) {
      double quantum = std::max(std::abs(ref.y[i]) * 0x1p-8, 0x1p-10);
      double err = std::abs(static_cast<double>(y[i]) - ref.y[i]);
      y_err = std::max(y_err, err);
      if (err > 8 * quantum) y_bad += 1;
    }
    CHECK_MESSAGE(y_bad == 0, label << arm << " y over-quanta count=" << y_bad << " max_abs=" << y_err);
  }
}

} // namespace

TEST_CASE("GDN coopmat prefill matches fp64 on captured 27B operands") {
  if (!compute_available()) return;
  Stream stream = gpu_stream();
  check_fixture("layer0", 5e-5, stream);
  check_fixture("layer12", 1e-5, stream);
}

namespace {

// Route selection reads MLX_OMARCHY_GDN_RECUR32 per call (primitives.cpp),
// so the env set here redirects only the maskless T >= 64 arms of this
// case to the recur32 kernel - even when the whole battery runs as one
// process. The RAII guard restores the default routes for later cases.
struct EnvGuard {
  EnvGuard(const char* name, const char* value) : name_(name) {
    setenv(name, value, 1);
  }
  ~EnvGuard() {
    unsetenv(name_);
  }
  const char* name_;
};

} // namespace

TEST_CASE("GDN recur32 per-token route matches fp64 reference") {
  if (!compute_available()) return;
  EnvGuard guard("MLX_OMARCHY_GDN_RECUR32", "1");
  Stream stream = gpu_stream();
  // Same sweep as the maskless case above: 63/65 straddle the T >= 64
  // route boundary (63 keeps the exact scan), 512/519 cover the hoist
  // Ts the recur32 route now intercepts, and rep varies Hv.
  for (int rep : {1, 2, 3}) {
    for (int T : {63, 64, 65, 96, 352, 512, 519}) {
      CAPTURE(T);
      CAPTURE(rep);
      check_case(T, rep, stream);
    }
  }
  for (int rep : {1, 2}) {
    for (int T : {512, 519}) {
      check_case_nonzero_state(T, rep, stream);
    }
  }
}

TEST_CASE("GDN recur32 mode 2 covers short prefill TTFT shapes") {
  if (!compute_available()) return;
  EnvGuard guard("MLX_OMARCHY_GDN_RECUR32", "2");
  Stream stream = gpu_stream();
  // Route minimum is T >= 2 in this mode (T=1 is the decode kernel's);
  // every T here takes the recur32 route maskless, while the masked arm
  // of check_case keeps the exact scan route. Non-zero h0 covers
  // mid-conversation prefill, the state-carrying TTFT case.
  for (int rep : {1, 2, 3}) {
    for (int T : {2, 3, 5, 11, 16, 31, 32, 33, 63}) {
      CAPTURE(T);
      CAPTURE(rep);
      check_case(T, rep, stream);
    }
  }
  for (int rep : {1, 2}) {
    for (int T : {11, 63}) {
      check_case_nonzero_state(T, rep, stream);
    }
  }
}

namespace {

// Left padding (the first T/3 tokens) plus every 7th token after it masked
// out, non-zero initial state. A masked token leaves the state alone and
// writes zero, so the fp64 reference is the recurrence over the valid tokens
// only, scattered back to their positions.
void check_case_partial_mask(int T, int rep, Stream stream) {
  const int Hv = kHk * rep;
  std::vector<int> valid;
  std::vector<bool> bits(T);
  for (int t = 0; t < T; ++t) {
    bits[t] = t >= T / 3 && (t - T / 3) % 7 != 6;
    if (bits[t]) valid.push_back(t);
  }
  const int V = static_cast<int>(valid.size());
  const size_t token_heads = static_cast<size_t>(T) * Hv;
  auto q_data = values(token_heads * kD, 0x1a2b3c4du + T + rep, 0.25f);
  auto k_data = values(token_heads * kD, 0x5e6f7a8bu + T + rep, 0.25f);
  auto v_data = values(token_heads * kD, 0x9c0d1e2fu + T + rep, 0.25f);
  auto g_data = values(token_heads, 0x31415926u + T + rep, 0.07f);
  auto beta_data = values(token_heads, 0x27182818u + T + rep, 0.2f);
  for (float& gate : g_data) gate = 0.92f + std::abs(gate);
  for (float& rate : beta_data) rate = 0.3f + rate;
  round_bf16(q_data);
  round_bf16(k_data);
  round_bf16(v_data);
  round_bf16(beta_data);
  auto h0_data = values(static_cast<size_t>(Hv) * kD * kD, 0xfeed5678u + T + rep, 0.1f);

  std::vector<float> qv, kv, vv, gv, bv;
  for (int t : valid) {
    const size_t th = static_cast<size_t>(t) * Hv;
    qv.insert(qv.end(), q_data.begin() + th * kD, q_data.begin() + (th + Hv) * kD);
    kv.insert(kv.end(), k_data.begin() + th * kD, k_data.begin() + (th + Hv) * kD);
    vv.insert(vv.end(), v_data.begin() + th * kD, v_data.begin() + (th + Hv) * kD);
    gv.insert(gv.end(), g_data.begin() + th, g_data.begin() + th + Hv);
    bv.insert(bv.end(), beta_data.begin() + th, beta_data.begin() + th + Hv);
  }
  const Reference ref = reference(qv, kv, vv, gv, bv, V, Hv, h0_data);
  std::vector<double> want_y(token_heads * kD, 0.0);
  for (int i = 0; i < V; ++i) {
    std::copy(
        ref.y.begin() + static_cast<size_t>(i) * Hv * kD,
        ref.y.begin() + static_cast<size_t>(i + 1) * Hv * kD,
        want_y.begin() + static_cast<size_t>(valid[i]) * Hv * kD);
  }

  array q = astype(array(q_data.begin(), Shape{1, T, Hv, kD}, float32), bfloat16, stream);
  array k = astype(array(k_data.begin(), Shape{1, T, Hv, kD}, float32), bfloat16, stream);
  array v = astype(array(v_data.begin(), Shape{1, T, Hv, kD}, float32), bfloat16, stream);
  array g = array(g_data.begin(), Shape{1, T, Hv}, float32);
  array beta = astype(array(beta_data.begin(), Shape{1, T, Hv}, float32), bfloat16, stream);
  array h0 = array(h0_data.begin(), Shape{1, Hv, kD, kD}, float32);
  array mask = array(bits.begin(), Shape{1, T}, bool_);
  q.eval(); k.eval(); v.eval(); g.eval(); beta.eval(); h0.eval(); mask.eval();
  omarchy::get_command_encoder(stream).synchronize("gdn_partial_mask_inputs");

  auto out = fast::gated_delta_update(q, k, v, g, beta, h0, mask, std::nullopt, false, stream);
  const std::string label =
      "GDN partial mask T=" + std::to_string(T) + " rep=" + std::to_string(rep);
  auto y = materialize_f32(out[0], stream);
  check_close(y, want_y, 0.02, label + " y vs fp64");
  for (int t = 0; t < T; ++t) {
    if (bits[t]) continue;
    const size_t base = static_cast<size_t>(t) * Hv * kD;
    float peak = 0.0f;
    for (size_t i = 0; i < static_cast<size_t>(Hv) * kD; ++i) {
      peak = std::max(peak, std::abs(y[base + i]));
    }
    CHECK_MESSAGE(peak == 0.0f, label, " masked token ", t, " wrote ", peak);
  }
  check_close(materialize_f32(out[1], stream), ref.state, 2e-4, label + " state vs fp64");
}

} // namespace

TEST_CASE("GDN recur32 masked prefill skips masked tokens (left padding and holes)") {
  if (!compute_available()) return;
  EnvGuard guard("MLX_OMARCHY_GDN_RECUR32", "2");
  Stream stream = gpu_stream();
  for (int rep : {1, 2}) {
    for (int T : {2, 3, 11, 33, 64, 65, 128, 519}) {
      CAPTURE(T);
      CAPTURE(rep);
      check_case_partial_mask(T, rep, stream);
    }
  }
}

TEST_CASE("GDN recur8 lanes_8 route matches fp64 reference") {
  if (!compute_available()) return;
  // The recur8 kernel (llama.cpp#33645 lanes_8 port) runs inside the
  // recur32 route for the maskless T >= 128 shape; RECUR8=1 makes the
  // selection explicit in case a build defaults it off. T=127 keeps the
  // recur32 kernel - the fallback leg of the same gate.
  EnvGuard guard32("MLX_OMARCHY_GDN_RECUR32", "1");
  EnvGuard guard8("MLX_OMARCHY_GDN_RECUR8", "1");
  Stream stream = gpu_stream();
  for (int rep : {1, 2, 3}) {
    for (int T : {127, 128, 129, 192, 352, 512, 519}) {
      CAPTURE(T);
      CAPTURE(rep);
      check_case(T, rep, stream);
    }
  }
  for (int rep : {1, 2}) {
    for (int T : {128, 512, 519}) {
      check_case_nonzero_state(T, rep, stream);
    }
  }
}

TEST_CASE("GDN recur8 disabled falls back to recur32 unchanged") {
  if (!compute_available()) return;
  // RECUR8=0 restores the 32-lane recur32 kernel for the same shapes;
  // the sweep must still meet the fp64 tolerance.
  EnvGuard guard32("MLX_OMARCHY_GDN_RECUR32", "1");
  EnvGuard guard8("MLX_OMARCHY_GDN_RECUR8", "0");
  Stream stream = gpu_stream();
  for (int rep : {1, 2}) {
    for (int T : {128, 352, 512}) {
      CAPTURE(T);
      CAPTURE(rep);
      check_case(T, rep, stream);
    }
  }
}

TEST_CASE("GDN coopmat split pair is bit-identical to the batch kernel") {
  if (!compute_available()) return;
  Stream stream = gpu_stream();
  const int64_t batch_kernel = static_cast<int64_t>(
      omarchy::ComputeKernel::GatedDeltaPrefillCoopmatBatchBF16);
  const int64_t walk_kernel = static_cast<int64_t>(
      omarchy::ComputeKernel::GatedDeltaPrefillCoopmatSplitWalkBF16);
  for (int rep : {1, 2}) {
    const int Hv = kHk * rep;
    // T >= 64 takes the coopmat batch route; T < 512 stays under the
    // kkt/qkt hoist boundary so the split pair is the only difference.
    for (int T : {96, 100, 352}) {
      CAPTURE(T);
      CAPTURE(rep);
      const size_t token_heads = static_cast<size_t>(T) * Hv;
      const size_t activation_size = token_heads * kD;
      auto q_data = values(activation_size, 0x10203040u + T + rep, 0.25f);
      auto k_data = values(activation_size, 0x50607080u + T + rep, 0.25f);
      auto v_data = values(activation_size, 0x90a0b0c0u + T + rep, 0.25f);
      auto g_data = values(token_heads, 0xd0e0f000u + T + rep, 0.07f);
      auto beta_data = values(token_heads, 0x12345678u + T + rep, 0.2f);
      for (float& gate : g_data) gate = 0.92f + std::abs(gate);
      for (float& rate : beta_data) rate = 0.3f + rate;
      round_bf16(q_data);
      round_bf16(k_data);
      round_bf16(v_data);
      round_bf16(beta_data);
      auto h0_data = values(
          static_cast<size_t>(Hv) * kD * kD, 0xbeef1234u + T + rep, 0.1f);

      array q = astype(array(q_data.begin(), Shape{1, T, Hv, kD}, float32), bfloat16, stream);
      array k = astype(array(k_data.begin(), Shape{1, T, Hv, kD}, float32), bfloat16, stream);
      array v = astype(array(v_data.begin(), Shape{1, T, Hv, kD}, float32), bfloat16, stream);
      array g = array(g_data.begin(), Shape{1, T, Hv}, float32);
      array beta = astype(array(beta_data.begin(), Shape{1, T, Hv}, float32), bfloat16, stream);
      array h0 = array(h0_data.begin(), Shape{1, Hv, kD, kD}, float32);
      q.eval(); k.eval(); v.eval(); g.eval(); beta.eval(); h0.eval();
      omarchy::get_command_encoder(stream).synchronize("gdn_split_inputs");

      setenv("MLX_OMARCHY_GDN_SPLIT", "0", 1);
      auto want = fast::gated_delta_update(
          q, k, v, g, beta, h0, std::nullopt, std::nullopt, false, stream);
      want[0].eval();
      want[1].eval();
      const int64_t want_kernel =
          omarchy::trace::counters().last_dispatched_kernel.load();
      const std::vector<float> want_y = materialize_f32(want[0], stream);
      const std::vector<float> want_state = materialize_f32(want[1], stream);

      setenv("MLX_OMARCHY_GDN_SPLIT", "1", 1);
      auto got = fast::gated_delta_update(
          q, k, v, g, beta, h0, std::nullopt, std::nullopt, false, stream);
      got[0].eval();
      got[1].eval();
      const int64_t got_kernel =
          omarchy::trace::counters().last_dispatched_kernel.load();
      unsetenv("MLX_OMARCHY_GDN_SPLIT");
      std::cout << "[gdn_split] T=" << T << " rep=" << rep
                << " batch=" << want_kernel << " split=" << got_kernel
                << "\n";
      // The pair replaces only the batch route: boards whose caps pick
      // the base coopmat, the fallback, or the Coopmat16Nax build keep
      // that kernel under either env value (outputs stay byte-equal).
      if (want_kernel == batch_kernel) {
        CHECK_EQ(got_kernel, walk_kernel);
      } else {
        CHECK_EQ(got_kernel, want_kernel);
      }
      const std::vector<float> got_y = materialize_f32(got[0], stream);
      const std::vector<float> got_state = materialize_f32(got[1], stream);

      CHECK_MESSAGE(want_y == got_y, "y not bit-identical T=", T, " rep=", rep);
      CHECK_MESSAGE(
          want_state == got_state,
          "state not bit-identical T=", T, " rep=", rep);
    }
  }
}

TEST_CASE("GDN recur8 staged route matches fp64 reference") {
  if (!compute_available()) return;
  // The staged kernel (aurora-lily#94 TBLK=16 shared blocking) replaces
  // recur8 inside the same maskless scalar-g route;
  // RECUR8_STAGED=1 makes the selection explicit in case a build
  // defaults it off. RECUR8_R2=0 pins the 128-thread recur8 family:
  // r2 is default-on on G16S and wins dispatch over staged where its
  // stricter offsets hold, which would silently skip the staged shader.
  // T=129/143 straddle the 16-token block boundary.
  EnvGuard guard32("MLX_OMARCHY_GDN_RECUR32", "1");
  EnvGuard guard8("MLX_OMARCHY_GDN_RECUR8", "1");
  EnvGuard g8r2("MLX_OMARCHY_GDN_RECUR8_R2", "0");
  EnvGuard staged("MLX_OMARCHY_GDN_RECUR8_STAGED", "1");
  Stream stream = gpu_stream();
  for (int rep : {1, 2, 3}) {
    for (int T : {128, 129, 143, 144, 352, 512, 519}) {
      CAPTURE(T);
      CAPTURE(rep);
      check_case(T, rep, stream);
    }
  }
  for (int rep : {1, 2}) {
    for (int T : {128, 129, 512}) {
      check_case_nonzero_state(T, rep, stream);
    }
  }
}

TEST_CASE("GDN recur8 staged is bit-identical to recur8") {
  if (!compute_available()) return;
  // Staging changes where the token bytes are read from, not the
  // arithmetic: same inputs under STAGED=1 (shared-memory blocks) and
  // STAGED=0 (direct global loads) must produce the same y and state
  // bit for bit. RECUR8_R2=0 keeps the comparison inside the recur8
  // family — r2 is default-on on G16S and would otherwise replace both
  // arms, making the equality check vacuous.
  EnvGuard guard32("MLX_OMARCHY_GDN_RECUR32", "1");
  EnvGuard guard8("MLX_OMARCHY_GDN_RECUR8", "1");
  EnvGuard g8r2("MLX_OMARCHY_GDN_RECUR8_R2", "0");
  Stream stream = gpu_stream();
  auto run_case = [&](int T, int rep) {
    const int Hv = kHk * rep;
    const size_t token_heads = static_cast<size_t>(T) * Hv;
    const size_t activation_size = token_heads * kD;
    auto q_data = values(activation_size, 0x10203040u + T + rep, 0.25f);
    auto k_data = values(activation_size, 0x50607080u + T + rep, 0.25f);
    auto v_data = values(activation_size, 0x90a0b0c0u + T + rep, 0.25f);
    auto g_data = values(token_heads, 0xd0e0f000u + T + rep, 0.07f);
    auto beta_data = values(token_heads, 0x12345678u + T + rep, 0.2f);
    for (float& gate : g_data) gate = 0.92f + std::abs(gate);
    for (float& rate : beta_data) rate = 0.3f + rate;
    round_bf16(q_data);
    round_bf16(k_data);
    round_bf16(v_data);
    round_bf16(beta_data);
    auto h0_data =
        values(static_cast<size_t>(Hv) * kD * kD, 0xbeef1234u + T + rep, 0.1f);

    array q = astype(array(q_data.begin(), Shape{1, T, Hv, kD}, float32), bfloat16, stream);
    array k = astype(array(k_data.begin(), Shape{1, T, Hv, kD}, float32), bfloat16, stream);
    array v = astype(array(v_data.begin(), Shape{1, T, Hv, kD}, float32), bfloat16, stream);
    array g = array(g_data.begin(), Shape{1, T, Hv}, float32);
    array beta = astype(array(beta_data.begin(), Shape{1, T, Hv}, float32), bfloat16, stream);
    array h0 = array(h0_data.begin(), Shape{1, Hv, kD, kD}, float32);
    q.eval(); k.eval(); v.eval(); g.eval(); beta.eval(); h0.eval();
    omarchy::get_command_encoder(stream).synchronize("gdn_staged_inputs");

    auto out = fast::gated_delta_update(q, k, v, g, beta, h0, std::nullopt, std::nullopt, false, stream);
    out[0].eval();
    out[1].eval();
    omarchy::get_command_encoder(stream).synchronize("gdn_staged_eval");
    // The scan kernel is the terminal dispatch inside the update;
    // snapshot it before materialize_f32's own copies overwrite the
    // counter.
    const int64_t dispatched =
        omarchy::trace::counters().last_dispatched_kernel.load();
    return std::tuple{
        materialize_f32(out[0], stream),
        materialize_f32(out[1], stream),
        dispatched};
  };
  for (int rep : {1, 2}) {
    for (int T : {128, 129, 144, 512, 519}) {
      CAPTURE(T);
      CAPTURE(rep);
      std::tuple<std::vector<float>, std::vector<float>, int64_t> direct,
          staged;
      {
        EnvGuard off("MLX_OMARCHY_GDN_RECUR8_STAGED", "0");
        direct = run_case(T, rep);
      }
      {
        EnvGuard on("MLX_OMARCHY_GDN_RECUR8_STAGED", "1");
        staged = run_case(T, rep);
      }
      CHECK(
          std::get<2>(direct) ==
          static_cast<int64_t>(
              omarchy::ComputeKernel::GatedDeltaPrefillRecur8BF16));
      CHECK(
          std::get<2>(staged) ==
          static_cast<int64_t>(
              omarchy::ComputeKernel::GatedDeltaPrefillRecur8StagedBF16));
      CHECK(std::get<0>(direct) == std::get<0>(staged));
      CHECK(std::get<1>(direct) == std::get<1>(staged));
    }
  }
}

namespace {

struct ProductShape {
  int B, T, R, Hk, Hv, Dk, Dv;
};

struct ProductInputs {
  std::vector<float> q, k, v, g, beta, h0;
};

ProductInputs product_inputs(const ProductShape& s) {
  const size_t tokens = static_cast<size_t>(s.B) * s.T;
  const size_t steps = tokens * s.R;
  ProductInputs in{
      values(tokens * s.Hk * s.Dk, 411, 0.1f),
      values(steps * s.Hk * s.Dk, 419, 0.1f),
      values(steps * s.Hv * s.Dv, 421, 1.0f),
      values(tokens * s.Hv, 431, 0.05f),
      values(steps * s.Hv, 433, 0.5f),
      values(static_cast<size_t>(s.B) * s.Hv * s.Dv * s.Dk, 439, 0.3f)};
  for (float& x : in.g) x += 0.95f;
  for (float& x : in.beta) x += 0.5f;
  round_bf16(in.q);
  round_bf16(in.k);
  round_bf16(in.v);
  return in;
}

// Gated DeltaProduct on the host in f32: R (k, v, beta) steps per query token, one decay before a token's first
// step, one readout after its last. Dot products are ascending-Dk chains of separately rounded products. The shader's
// state update is fma(), which Vulkan lets a device round once (Apple, `fused`) or twice (lavapipe). volatile keeps
// the host compiler from fusing the rest.
void product_reference(
    const ProductShape& s, const ProductInputs& in, bool fused, std::vector<float>& y, std::vector<float>& state) {
  y.assign(static_cast<size_t>(s.B) * s.T * s.Hv * s.Dv, 0.0f);
  state = in.h0;
  auto dot = [&](const float* a, const float* b) {
    float acc = 0.0f;
    for (int i = 0; i < s.Dk; ++i) {
      volatile float product = a[i] * b[i];
      acc += product;
    }
    return acc;
  };
  for (int b = 0; b < s.B; ++b) {
    for (int h = 0; h < s.Hv; ++h) {
      const int key_head = h / (s.Hv / s.Hk);
      for (int dv = 0; dv < s.Dv; ++dv) {
        float* st = &state[((static_cast<size_t>(b) * s.Hv + h) * s.Dv + dv) * s.Dk];
        for (int t = 0; t < s.T; ++t) {
          const size_t token = static_cast<size_t>(b) * s.T + t;
          for (int i = 0; i < s.Dk; ++i) st[i] *= in.g[token * s.Hv + h];
          for (int r = 0; r < s.R; ++r) {
            const size_t step = token * s.R + r;
            const float* key = &in.k[(step * s.Hk + key_head) * s.Dk];
            const float delta = (in.v[(step * s.Hv + h) * s.Dv + dv] - dot(st, key)) * in.beta[step * s.Hv + h];
            for (int i = 0; i < s.Dk; ++i) {
              volatile float product = delta * key[i];
              st[i] = fused ? std::fma(delta, key[i], st[i]) : st[i] + product;
            }
          }
          y[(token * s.Hv + h) * s.Dv + dv] = dot(st, &in.q[(token * s.Hk + key_head) * s.Dk]);
        }
      }
    }
  }
  round_bf16(y);
}

std::vector<array> product_arrays(const ProductShape& s, const ProductInputs& in, Stream stream) {
  auto bf16 = [&](const std::vector<float>& data, Shape shape) {
    return astype(array(data.data(), std::move(shape), float32), bfloat16, stream);
  };
  return {
      bf16(in.q, {s.B, s.T, s.Hk, s.Dk}),
      bf16(in.k, {s.B, s.T * s.R, s.Hk, s.Dk}),
      bf16(in.v, {s.B, s.T * s.R, s.Hv, s.Dv}),
      array(in.g.data(), {s.B, s.T, s.Hv}, float32),
      array(in.beta.data(), {s.B, s.T * s.R, s.Hv}, float32),
      array(in.h0.data(), {s.B, s.Hv, s.Dv, s.Dk}, float32)};
}

size_t bits_differing(const std::vector<float>& got, const std::vector<float>& want) {
  REQUIRE_EQ(got.size(), want.size());
  size_t n = 0;
  for (size_t i = 0; i < got.size(); ++i) {
    n += std::bit_cast<uint32_t>(got[i]) != std::bit_cast<uint32_t>(want[i]);
  }
  return n;
}

} // namespace

TEST_CASE("gated delta product is bit-identical to the host reference") {
  if (!compute_available()) return;
  Stream stream = gpu_stream();
  // {B, T, R, Hk, Hv, Dk, Dv}. R=3 at 128 x 64 (NemoChonk) and 64 x 32 (Dory 2.0): one token, a short prompt, and one
  // past the T >= 64 coopmat and recur32 gates. Then 128 x 128 (which those gates take at R=1), R=2, shared key heads,
  // rectangular one-step GDN, and batches of a prompt and of one token.
  for (const ProductShape& s : {ProductShape{1, 1, 3, 4, 4, 128, 64}, ProductShape{1, 5, 3, 4, 4, 128, 64},
                                ProductShape{1, 70, 3, 4, 4, 128, 64}, ProductShape{1, 1, 3, 6, 6, 64, 32},
                                ProductShape{1, 70, 3, 6, 6, 64, 32}, ProductShape{1, 70, 3, 2, 2, 128, 128},
                                ProductShape{1, 4, 2, 2, 2, 64, 64}, ProductShape{1, 5, 3, 2, 4, 128, 64},
                                ProductShape{1, 1, 1, 4, 4, 64, 32}, ProductShape{1, 70, 1, 4, 4, 64, 32},
                                ProductShape{2, 5, 3, 2, 2, 128, 64}, ProductShape{2, 1, 1, 2, 4, 64, 32}}) {
    CAPTURE(s.B);
    CAPTURE(s.T);
    CAPTURE(s.R);
    CAPTURE(s.Hk);
    CAPTURE(s.Hv);
    CAPTURE(s.Dk);
    CAPTURE(s.Dv);
    const ProductInputs in = product_inputs(s);
    std::vector<float> want_y, want_state, split_y, split_state;
    product_reference(s, in, true, want_y, want_state);
    product_reference(s, in, false, split_y, split_state);
    auto a = product_arrays(s, in, stream);
    eval(a);
    auto out = fast::gated_delta_update(
        a[0], a[1], a[2], a[3], a[4], a[5], std::nullopt, std::nullopt, false, stream);
    CHECK_EQ(out[0].shape(), Shape{s.B, s.T, s.Hv, s.Dv});
    eval(out);
    if (s.B == 1) {
      CHECK_EQ(omarchy::trace::counters().last_dispatched_kernel.load(),
               static_cast<int64_t>(s.Dk == 64 ? omarchy::ComputeKernel::GatedDeltaProductK64BF16
                                               : omarchy::ComputeKernel::GatedDeltaProductBF16));
    }
    const auto got_y = materialize_f32(out[0], stream);
    const auto got_state = materialize_f32(out[1], stream);
    const size_t fused_diff = bits_differing(got_y, want_y) + bits_differing(got_state, want_state);
    const size_t split_diff = bits_differing(got_y, split_y) + bits_differing(got_state, split_state);
    CHECK_EQ(std::min(fused_diff, split_diff), 0);

    // A mask keeps the composed ops; an all-true one must give the same recurrence.
    auto composed = fast::gated_delta_update(
        a[0], a[1], a[2], a[3], a[4], a[5], ones({s.B, s.T}, bool_, stream), std::nullopt, false, stream);
    const auto y = materialize_f32(composed[0], stream);
    const auto state = materialize_f32(composed[1], stream);
    check_close(y, std::vector<double>(want_y.begin(), want_y.end()), 0.02, "composed product y");
    check_close(state, std::vector<double>(want_state.begin(), want_state.end()), 2e-4, "composed product state");
  }
}

TEST_CASE("packed delta product decode is bit-exact with row-by-row decode") {
  if (!compute_available()) return;
  Stream stream = gpu_stream();
  constexpr auto flag = "MLX_OMARCHY_GDP_PACK_DECODE";
  struct RestoreEnv {
    const char* name;
    std::optional<std::string> old;
    ~RestoreEnv() {
      if (old) {
        setenv(name, old->c_str(), 1);
      } else {
        unsetenv(name);
      }
    }
  };
  const char* old = std::getenv(flag);
  RestoreEnv restore{flag, old ? std::optional<std::string>(old) : std::nullopt};

  // A dense R=1 batch needs no repack and must use exactly one GPU
  // dispatch per token. The other shapes exercise step-major repacking,
  // grouped key heads, offset views and the zero-initialized FP32 state.
  for (const auto& s : {ProductShape{2, 1, 1, 4, 4, 64, 32},
                       ProductShape{4, 1, 3, 3, 6, 64, 32},
                       ProductShape{3, 1, 2, 4, 4, 128, 64}}) {
    CAPTURE(s.B);
    CAPTURE(s.R);
    CAPTURE(s.Dk);
    auto a = product_arrays(s, product_inputs(s), stream);
    if (s.Hk != s.Hv) {
      auto offset_view = [&](const array& x) {
        auto doubled = concatenate({zeros_like(x, stream), x}, -1, stream);
        Shape start(x.ndim(), 0), stop = doubled.shape();
        start.back() = x.shape().back();
        return slice(doubled, start, stop, stream);
      };
      a[0] = offset_view(a[0]);
      a[1] = offset_view(a[1]);
    }
    eval(a);

    auto run = [&](const char* value) {
      setenv(flag, value, 1);
      auto& counters = omarchy::trace::counters();
      const auto before = counters.vk_compute_dispatches.load();
      std::optional<array> state;
      if (s.Dk == 64) {
        state = a[5];
      }
      std::vector<array> out;
      for (int token = 0; token < 2; ++token) {
        auto r = fast::gated_delta_update(
            a[0], a[1], a[2], a[3], a[4], state, std::nullopt, std::nullopt, false, stream);
        eval(r);
        CHECK_EQ(r[0].shape(), Shape{s.B, 1, s.Hv, s.Dv});
        CHECK_EQ(r[1].shape(), Shape{s.B, s.Hv, s.Dv, s.Dk});
        CHECK_EQ(r[1].dtype(), float32);
        state = r[1];
        out.insert(out.end(), r.begin(), r.end());
      }
      return std::make_tuple(
          std::move(out),
          counters.vk_compute_dispatches.load() - before,
          counters.last_dispatched_kernel.load());
    };

    const auto [rows, row_dispatches, row_last] = run("0");
    const auto [packed, packed_dispatches, packed_last] = run("1");
    CHECK_EQ(packed_last, static_cast<int64_t>(
        s.Dk == 64 ? omarchy::ComputeKernel::GatedDeltaProductK64BF16
                   : omarchy::ComputeKernel::GatedDeltaProductBF16));
    if (s.R == 1) {
      CHECK_EQ(packed_dispatches, 2u);
      CHECK_GE(row_dispatches, 2u * s.B);
    }
    for (size_t i = 0; i < packed.size(); ++i) {
      CAPTURE(i);
      CHECK_EQ(bits_differing(materialize_f32(packed[i], stream),
                              materialize_f32(rows[i], stream)), 0u);
    }
  }
}

TEST_CASE("gated delta product: gradient, raw gates and step-count check") {
  if (!compute_available()) return;
  Stream stream = gpu_stream();
  const ProductShape s{1, 1, 3, 2, 2, 128, 128};
  const ProductInputs in = product_inputs(s);
  auto a = product_arrays(s, in, stream);
  auto run = [&](const array& q) {
    return fast::gated_delta_update(q, a[1], a[2], a[3], a[4], a[5], std::nullopt, std::nullopt, false, stream);
  };
  // One token: y = S q, so the gradient of sum(y) in q is the final state summed over Dv. Dv = 128 is the shape the
  // one-step fused backward would otherwise claim.
  auto grad = vjp([&](const std::vector<array>& x) { return std::vector<array>{run(x[0])[0]}; }, {a[0]},
                  {ones({1, 1, s.Hv, s.Dv}, bfloat16, stream)}).second[0];
  const auto want = materialize_f32(sum(run(a[0])[1], 2, false, stream), stream);
  check_close(materialize_f32(grad, stream), std::vector<double>(want.begin(), want.end()), 0.05, "product dq");

  // Raw gates: the decay and beta the op derives must match the caller's own.
  array decay = array(in.beta.data(), {1, 1, s.Hv}, float32);
  array rate = array(in.g.data(), {1, 1, s.Hv}, float32);
  array b = concatenate({rate, negative(rate, stream), rate}, 1, stream);
  array a_log = zeros({s.Hv}, float32, stream);
  array dt_bias = zeros({s.Hv}, float32, stream);
  auto raw = fast::gated_delta_update_raw(
      a[0], a[1], a[2], decay, b, a_log, dt_bias, a[5], std::nullopt, stream);
  auto gates = exp(negative(logaddexp(array(0.0f), decay, stream), stream), stream);
  auto derived = fast::gated_delta_update(
      a[0], a[1], a[2], gates, sigmoid(b, stream), a[5], std::nullopt, std::nullopt, false, stream);
  CHECK_EQ(bits_differing(materialize_f32(raw[0], stream), materialize_f32(derived[0], stream)), 0);

  // Four key steps for three tokens is not a whole number of steps per token.
  CHECK_THROWS_AS(
      fast::gated_delta_update(
          zeros({1, 3, 2, kD}, bfloat16, stream), zeros({1, 4, 2, kD}, bfloat16, stream),
          zeros({1, 4, 2, 64}, bfloat16, stream), zeros({1, 3, 2}, float32, stream),
          zeros({1, 4, 2}, float32, stream), std::nullopt, std::nullopt, std::nullopt, false, stream),
      std::invalid_argument);
}
