// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

// G18G GDN ops-route guard. On an Apple M6 (G18G) part the fused update
// (prefill, forward, gated decode) routes must compose: the fused kernels
// miscompute there (PAR-35, 2026-11-24: per-layer teacher-forced dumps
// diverge from layer 1 prefill on; the ops path is bit-identical to the
// reference). The raw-gates decode route is admitted on driver builds
// whose decode kernels are verified bit-exact
// (gdn_g18g_decode_fused_default_part).
//
// main() pins MLX_OMARCHY_CAPS_SIM=m6-g18g before the backend initializes,
// so the routing runs on any host device. Each case compares the dispatch
// count of the head-dim 128 call, fused on qualified parts, against the
// head-dim 64 call of the same shape, which always composes
// (GatedDeltaUpdate::use_fallback refuses Dk != 128 || Dv != 128). Composed
// counts track each other; a fused D=128 call lands far below.

#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest/doctest.h"

#include <cstdint>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <string>
#include <variant>
#include <vector>

#include "mlx/backend/gpu/device_info.h"
#include "mlx/backend/omarchy/device.h"
#include "mlx/backend/omarchy/encoder.h"
#include "mlx/backend/omarchy/trace.h"
#include "mlx/fast.h"
#include "mlx/fast_primitives.h"
#include "mlx/memory.h"
#include "mlx/ops.h"
#include "mlx/stream.h"
#include "mlx/transforms.h"
#include "mlx/version.h"
#include "source_commit.h"

using namespace mlx::core;
using mlx::core::omarchy::trace::counters;

namespace {

constexpr const char* kProfile = "m6-g18g";

Stream gpu_stream() {
  set_default_device(Device::gpu);
  return new_stream(Device::gpu);
}

std::vector<float> pattern(size_t count, uint32_t seed, float scale) {
  std::vector<float> v;
  v.reserve(count);
  uint32_t s = seed;
  for (size_t i = 0; i < count; ++i) {
    s = s * 1664525u + 1013904223u;
    v.push_back(
        scale *
        (static_cast<float>(static_cast<double>(s % 20000u) / 10000.0) -
         1.0f));
  }
  return v;
}

array bf16(Shape shape, uint32_t seed, float scale, Stream s) {
  size_t n = 1;
  for (auto d : shape) {
    n *= static_cast<size_t>(d);
  }
  auto data = pattern(n, seed, scale);
  return astype(array(data.data(), shape, float32), bfloat16, s);
}

// Dispatches issued evaluating `run`'s outputs, inputs already resident.
uint64_t dispatches(Stream s, const std::vector<array>& inputs,
                    const std::function<std::vector<array>()>& run) {
  for (auto a : inputs) {
    a.eval();
  }
  auto& enc = omarchy::get_command_encoder(s);
  enc.synchronize("gdn_g18g_inputs");
  uint64_t before = counters().vk_compute_dispatches.load();
  auto outs = run();
  for (auto& o : outs) {
    o.eval();
  }
  enc.synchronize("gdn_g18g_outputs");
  return counters().vk_compute_dispatches.load() - before;
}

struct Pair {
  uint64_t d128;
  uint64_t d64;
};

// A fused D=128 call lands at or below the fused-dispatch cap while the
// always-composed D=64 call stays far above it.
void check_fused(const char* what, Pair p, uint64_t fused_cap) {
  std::cout << "[gdn_g18g_ops_route] " << what << ": D=128 " << p.d128
            << " dispatches, D=64 " << p.d64 << "\n";
  CHECK_MESSAGE(p.d128 <= fused_cap, what, ": D=128 took ", p.d128,
                " dispatches on a driver whose decode kernels are "
                "whitelisted; the fused kernel takes at most ", fused_cap,
                ".");
  CHECK_MESSAGE(p.d64 > fused_cap, what,
                ": D=64 (", p.d64, ") did not exceed the fused cap (",
                fused_cap, "); this case cannot tell the fused route "
                "from composed.");
}

// On G18G both head dims compose, so the two counts stay within a narrow
// band of each other and both sit far above the fused cap.
void check_composed(const char* what, Pair p, uint64_t fused_cap) {
  std::cout << "[gdn_g18g_ops_route] " << what << ": D=128 " << p.d128
            << " dispatches, D=64 " << p.d64 << "\n";
  CHECK_MESSAGE(p.d128 > fused_cap, what, ": D=128 took ", p.d128,
                " dispatches on a simulated G18G part, at most ", fused_cap,
                " for the fused kernel; the ops route it should take "
                "composes far more.");
  CHECK_MESSAGE(p.d128 * 4 >= p.d64, what,
                ": D=128 (", p.d128, ") ran far below D=64 (", p.d64,
                ") on a simulated G18G part; both should compose, so this "
                "case cannot tell the ops route from fused.");
  CHECK_MESSAGE(p.d64 * 4 >= p.d128, what,
                ": D=64 (", p.d64, ") ran far below D=128 (", p.d128,
                ") on a simulated G18G part; the composed reference should "
                "not undercut the routed call.");
}

// Raw-gate decode (T = 1): the mx.fast.gated_delta_update_raw entry.
Pair raw_decode(Stream s) {
  const int H = 16;
  auto run_shape = [&](int D) {
    array q = bf16({1, 1, H, D}, 1, 0.1f, s);
    array k = bf16({1, 1, H, D}, 2, 0.1f, s);
    array v = bf16({1, 1, H, D}, 3, 1.0f, s);
    array a = bf16({1, 1, H}, 4, 1.0f, s);
    array b = bf16({1, 1, H}, 5, 1.0f, s);
    array a_log = bf16({H}, 6, 1.0f, s);
    array dt = bf16({H}, 7, 1.0f, s);
    array h0 = zeros({1, H, D, D}, float32, s);
    return dispatches(s, {q, k, v, a, b, a_log, dt, h0}, [&] {
      return fast::gated_delta_update_raw(q, k, v, a, b, a_log, dt, h0);
    });
  };
  return {run_shape(128), run_shape(64)};
}

// Precomputed-gate GDN through mx.fast.gated_delta_update: decode (T = 1)
// and prefill (T > 1).
Pair gated(Stream s, int T) {
  const int H = 16;
  auto run_shape = [&](int D) {
    array q = bf16({1, T, H, D}, 11, 0.1f, s);
    array k = bf16({1, T, H, D}, 12, 0.1f, s);
    array v = bf16({1, T, H, D}, 13, 1.0f, s);
    array g = astype(add(bf16({1, T, H}, 14, 0.05f, s), array(0.9f), s),
                     bfloat16, s);
    array beta = astype(add(bf16({1, T, H}, 15, 0.25f, s), array(0.5f), s),
                        bfloat16, s);
    array h0 = zeros({1, H, D, D}, float32, s);
    return dispatches(s, {q, k, v, g, beta, h0}, [&] {
      return fast::gated_delta_update(q, k, v, g, beta, h0);
    });
  };
  return {run_shape(128), run_shape(64)};
}

bool simulated_g18g() {
  if (!gpu::is_available()) {
    std::cout << "Skipping: no qualifying Vulkan device\n";
    return false;
  }
  const auto& info = gpu::device_info(0);
  auto it = info.find("device_name");
  REQUIRE(it != info.end());
  const auto& name = std::get<std::string>(it->second);
  const bool g18g = name.find("G18G") != std::string::npos;
  REQUIRE_MESSAGE(g18g,
                  "capability simulation did not apply the G18G device "
                  "name; got '", name, "'");
  return true;
}

} // namespace

// The raw-gates decode route answers through
// gdn_g18g_decode_fused_default_part: fused on a whitelisted driver sha,
// composed on anything else. The sim carries the host's real driver_sha,
// so the expected arm follows the host build.
TEST_CASE("G18G: Hk==Hv raw-gate decode follows the driver whitelist") {
  if (!simulated_g18g()) return;
  const auto& caps = omarchy::device(0).capabilities();
  const auto& host_sha = caps.driver_sha;
  const bool admitted = omarchy::gdn_g18g_decode_fused_default_part(
      "Apple M6 (G18G B1)", host_sha);
  std::cout << "[gdn_g18g_ops_route] raw decode: host driver_sha="
            << host_sha << " -> " << (admitted ? "fused" : "composed")
            << "\n";
  if (admitted) {
    check_fused("raw decode T=1", raw_decode(gpu_stream()), 4);
  } else {
    check_composed("raw decode T=1", raw_decode(gpu_stream()), 4);
  }
}

TEST_CASE("G18G: Hk==Hv gated decode composes") {
  if (!simulated_g18g()) return;
  check_composed("gated decode T=1", gated(gpu_stream(), 1), 4);
}

TEST_CASE("G18G: Hk==Hv prefill composes") {
  if (!simulated_g18g()) return;
  check_composed("prefill T=32", gated(gpu_stream(), 32), 16);
}

// The route's pure gate, over parts and env values: G18G composes unless
// MLX_OMARCHY_GDN_G18G_FUSED=1, and no env value moves a non-G18G part.
TEST_CASE("gdn_g18g_composed_default: part x env matrix") {
  using omarchy::gdn_g18g_composed_default;
  const char* kG18 = "Apple M6 (G18G B1)";
  const char* kG13 = "Apple M1 (G13G B1)";
  const char* kG16 = "Apple M4 Pro (G16S)";
  const char* kVar = "MLX_OMARCHY_GDN_G18G_FUSED";

  unsetenv(kVar);
  CHECK(gdn_g18g_composed_default(kG18));
  CHECK(!gdn_g18g_composed_default(kG13));
  CHECK(!gdn_g18g_composed_default(kG16));

  setenv(kVar, "0", 1);
  CHECK(gdn_g18g_composed_default(kG18));
  CHECK(!gdn_g18g_composed_default(kG13));
  CHECK(!gdn_g18g_composed_default(kG16));

  setenv(kVar, "", 1);
  CHECK(gdn_g18g_composed_default(kG18));
  CHECK(!gdn_g18g_composed_default(kG13));

  setenv(kVar, "1", 1);
  CHECK(!gdn_g18g_composed_default(kG18));
  CHECK(!gdn_g18g_composed_default(kG13));
  CHECK(!gdn_g18g_composed_default(kG16));

  unsetenv(kVar);
}

// The raw-decode admission gate: non-G18G parts fuse unconditionally;
// G18G follows the env override first, then the driver-sha whitelist.
TEST_CASE("gdn_g18g_decode_fused_default_part: part x env x sha matrix") {
  using omarchy::gdn_g18g_decode_fused_default_part;
  using omarchy::gdn_g18g_decode_fused_driver_fixed;
  const char* kG18 = "Apple M6 (G18G B1)";
  const char* kG13 = "Apple M1 (G13G B1)";
  const char* kFixed = "3f330c9770abcd"; // union+ build, whitelisted prefix
  const char* kOther = "0000000000beef";
  const char* kVar = "MLX_OMARCHY_GDN_G18G_FUSED";

  CHECK(gdn_g18g_decode_fused_driver_fixed("6f9c4c547a"));
  CHECK(gdn_g18g_decode_fused_driver_fixed("3f330c9770abcd"));
  CHECK(!gdn_g18g_decode_fused_driver_fixed(""));
  CHECK(!gdn_g18g_decode_fused_driver_fixed(kOther));

  unsetenv(kVar);
  CHECK(gdn_g18g_decode_fused_default_part(kG18, kFixed));
  CHECK(!gdn_g18g_decode_fused_default_part(kG18, kOther));
  CHECK(!gdn_g18g_decode_fused_default_part(kG18, ""));
  // An unlisted sha fails closed; the env only governs G18G.
  CHECK(gdn_g18g_decode_fused_default_part(kG13, kOther));
  CHECK(gdn_g18g_decode_fused_default_part(kG13, ""));

  setenv(kVar, "1", 1);
  CHECK(gdn_g18g_decode_fused_default_part(kG18, kOther));
  CHECK(gdn_g18g_decode_fused_default_part(kG13, kOther));

  setenv(kVar, "0", 1);
  CHECK(!gdn_g18g_decode_fused_default_part(kG18, kFixed));
  CHECK(gdn_g18g_decode_fused_default_part(kG13, kOther));

  setenv(kVar, "", 1);
  CHECK(!gdn_g18g_decode_fused_default_part(kG18, kFixed));

  unsetenv(kVar);
}

TEST_CASE("G18G: GatedDeltaUpdateVJP::use_fallback composes") {
  if (!simulated_g18g()) return;
  Stream s = gpu_stream();
  CHECK(fast::GatedDeltaUpdateVJP::use_fallback(16, 128, 16, 128, s));
}

// Composed B = 8 prefill (Qwen3.5 batch8 on G18G): each token's output must
// run before the next update, so one [B,H,Dv,Dk] f32 state is live at a
// time. Without that order the tape kept all T states (16 MiB each here),
// and a 4B model reached the kernel's per-client cap at about 15 GB.
TEST_CASE("G18G: composed B=8 prefill keeps a bounded number of states") {
  if (!simulated_g18g()) return;
  Stream s = gpu_stream();
  const int B = 8, T = 64, H = 32, D = 128;
  const size_t state_bytes = size_t{B} * H * D * D * sizeof(float);
  array q = bf16({B, T, H, D}, 21, 0.1f, s);
  array k = bf16({B, T, H, D}, 22, 0.1f, s);
  array v = bf16({B, T, H, D}, 23, 1.0f, s);
  array g = astype(add(bf16({B, T, H}, 24, 0.05f, s), array(0.9f), s),
                   bfloat16, s);
  array beta = astype(add(bf16({B, T, H}, 25, 0.25f, s), array(0.5f), s),
                      bfloat16, s);
  array h0 = zeros({B, H, D, D}, float32, s);
  eval({q, k, v, g, beta, h0});
  synchronize(s);

  const size_t base = get_active_memory();
  reset_peak_memory();
  auto outs = fast::gated_delta_update(q, k, v, g, beta, h0);
  eval(outs);
  synchronize(s);
  const size_t peak = get_peak_memory() - base;
  const auto& info = gpu::device_info(0);
  std::cout << "[provenance] gdn_g18g_ops_route mlx=" << version()
            << " source=" << MLX_OMARCHY_SOURCE_COMMIT << " device="
            << std::get<std::string>(info.at("device_name")) << " caps_sim="
            << kProfile << "\n"
            << "[gdn_g18g_ops_route] B=8 T=64 composed prefill peak "
            << peak << " bytes = " << double(peak) / double(state_bytes)
            << " states\n";
  CHECK_MESSAGE(peak < 16 * state_bytes,
                "composed B=8 T=64 prefill peaked at ", peak, " bytes (",
                double(peak) / double(state_bytes), " states of ",
                state_bytes, " bytes); the token order should keep it "
                "under 16 states");

  // The order edge changes nothing numerically: a batch row equals the
  // same row run alone.
  auto row = [&](const array& a) {
    Shape start(a.ndim(), 0), stop = a.shape();
    start[0] = 3;
    stop[0] = 4;
    return slice(a, start, stop, s);
  };
  auto one = fast::gated_delta_update(
      row(q), row(k), row(v), row(g), row(beta), row(h0));
  CHECK(array_equal(row(outs[0]), one[0], s).item<bool>());
  CHECK(array_equal(row(outs[1]), one[1], s).item<bool>());
}

int main(int argc, char** argv) {
  // An inherited measurement env must not flip the route under test.
  unsetenv("MLX_OMARCHY_GDN_G18G_FUSED");
  setenv("MLX_OMARCHY_CAPS_SIM", kProfile, 1);
  doctest::Context context(argc, argv);
  return context.run();
}
