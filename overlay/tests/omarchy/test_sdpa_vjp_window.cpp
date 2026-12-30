// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

// Sliding-window scaled_dot_product_attention and its tiled backward
// (upstream ml-explore/mlx #5214 and #5223).
//
// Two references. The double-precision host attention checks the values. The
// 0-ULP cases compare two device runs that must agree in every stored word:
// skipping a hidden tile or computing it, a window that hides nothing or no
// window, a view into a larger buffer or a copy of it.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "mlx/backend/gpu/device_info.h"
#include "mlx/backend/omarchy/encoder.h"
#include "mlx/backend/omarchy/sdpa_vjp_tiles.h"
#include "mlx/backend/omarchy/trace.h"
#include "mlx/compile.h"
#include "mlx/config.h"
#include "mlx/dtype_utils.h"
#include "mlx/fast.h"
#include "mlx/ops.h"
#include "mlx/stream.h"
#include "mlx/transforms.h"

using namespace mlx::core;

namespace {

Stream gpu_stream() {
  set_default_device(Device::gpu);
  return new_stream(Device::gpu);
}

bool compute_available() {
  if (!gpu::is_available()) {
    std::cout << "Skipping: no qualifying Vulkan device (set "
                 "MLX_OMARCHY_ALLOW_NON_APPLE=1 on a development machine).\n";
    return false;
  }
  return true;
}

// Deterministic values in [-1, 1).
std::vector<float> pattern(size_t count, uint32_t seed) {
  std::vector<float> values;
  values.reserve(count);
  uint32_t state = seed;
  for (size_t i = 0; i < count; ++i) {
    state = state * 1664525u + 1013904223u;
    values.push_back(static_cast<float>((state >> 8) % 20000u) / 10000.0f - 1.0f);
  }
  return values;
}

std::vector<float> flat(const array& value, Stream stream) {
  array copy = contiguous(astype(value, float32, stream), false, stream);
  copy.eval();
  omarchy::get_command_encoder(stream).synchronize();
  return std::vector<float>(copy.data<float>(), copy.data<float>() + copy.size());
}

// Distance in representable float32 values; +0 and -0 are the same value.
// The f16 and bf16 results widen to float32 exactly, so 0 here is 0 there.
int64_t ulp_distance(float a, float b) {
  if (std::isnan(a) || std::isnan(b)) {
    return std::isnan(a) && std::isnan(b) ? 0 : std::numeric_limits<int64_t>::max();
  }
  auto ordered = [](float x) {
    int32_t bits;
    std::memcpy(&bits, &x, sizeof(bits));
    return bits < 0 ? -static_cast<int64_t>(bits & 0x7fffffff)
                    : static_cast<int64_t>(bits);
  };
  return std::abs(ordered(a) - ordered(b));
}

struct Case {
  int B, H, qL, kL, D, window;
  bool causal;
  Dtype dtype;
  int value_dim = 0; // width of v and of the output; 0 means D

  int Dv() const {
    return value_dim > 0 ? value_dim : D;
  }

  std::string label() const {
    return "B" + std::to_string(B) + " H" + std::to_string(H) + " q" +
        std::to_string(qL) + " k" + std::to_string(kL) + " D" +
        std::to_string(D) + " v" + std::to_string(Dv()) + " w" +
        std::to_string(window) +
        (causal ? " causal " : " ") + dtype_to_string(dtype);
  }
};

struct Operands {
  array q, k, v, cot;
};

Operands operands(const Case& c, Stream s) {
  auto make = [&](int len, int dim, uint32_t seed) {
    auto data = pattern(static_cast<size_t>(c.B) * c.H * len * dim, seed + len);
    array x = astype(
        array(data.begin(), Shape{c.B, c.H, len, dim}, float32), c.dtype, s);
    x.eval();
    return x;
  };
  return {
      make(c.qL, c.D, 0x710), make(c.kL, c.D, 0x720),
      make(c.kL, c.Dv(), 0x730), make(c.qL, c.Dv(), 0x740)};
}

array attend(const Case& c, const array& q, const array& k, const array& v, Stream s) {
  return fast::scaled_dot_product_attention(
      q, k, v, 1.0f / std::sqrt(float(c.D)), c.window, c.causal ? "causal" : "",
      {}, std::nullopt, false, s);
}

// {out, dq, dk, dv} under the given MLX configs.
std::vector<std::vector<float>> run_vjp(
    const Case& c, const Operands& x, Stream s, config::ConfigDict configs = {}) {
  auto scope = config::scoped_update(std::move(configs));
  auto fun = [&](const std::vector<array>& in) {
    return std::vector<array>{attend(c, in[0], in[1], in[2], s)};
  };
  auto [outs, grads] = vjp(fun, {x.q, x.k, x.v}, {x.cot});
  eval({outs[0], grads[0], grads[1], grads[2]});
  return {flat(outs[0], s), flat(grads[0], s), flat(grads[1], s), flat(grads[2], s)};
}

void require_zero_ulp(
    const std::vector<std::vector<float>>& got,
    const std::vector<std::vector<float>>& want,
    const std::string& label) {
  const char* names[] = {"out", "dq", "dk", "dv"};
  REQUIRE_EQ(got.size(), want.size());
  for (size_t t = 0; t < got.size(); ++t) {
    REQUIRE_EQ(got[t].size(), want[t].size());
    int64_t worst = 0;
    for (size_t i = 0; i < got[t].size(); ++i) {
      worst = std::max(worst, ulp_distance(got[t][i], want[t][i]));
    }
    INFO(label << " " << names[t]);
    CHECK_EQ(worst, 0);
  }
}

bool visible(const Case& c, int i, int j) {
  const int dist = i + (c.kL - c.qL) - j;
  if (c.causal && dist < 0) {
    return false;
  }
  return c.window <= 0 || std::abs(dist) < c.window;
}

// {out, dq, dk, dv} in double over the stored operand values.
std::vector<std::vector<double>> host_vjp(const Case& c, const Operands& x, Stream s) {
  auto q = flat(x.q, s), k = flat(x.k, s), v = flat(x.v, s), g = flat(x.cot, s);
  const double scale = 1.0f / std::sqrt(float(c.D));
  const int D = c.D;
  const int W = c.Dv();
  std::vector<double> out(g.size()), dq(q.size()), dk(k.size()), dv(v.size());
  std::vector<double> p(c.kL);
  for (int bh = 0; bh < c.B * c.H; ++bh) {
    for (int i = 0; i < c.qL; ++i) {
      const size_t row = static_cast<size_t>(bh) * c.qL + i;
      const size_t qi = row * D, oi = row * W;
      auto kj = [&](int j) { return (static_cast<size_t>(bh) * c.kL + j) * D; };
      auto vj = [&](int j) { return (static_cast<size_t>(bh) * c.kL + j) * W; };
      double peak = -INFINITY, total = 0.0, delta = 0.0;
      for (int j = 0; j < c.kL; ++j) {
        p[j] = -INFINITY;
        if (visible(c, i, j)) {
          p[j] = 0.0;
          for (int d = 0; d < D; ++d) {
            p[j] += double(q[qi + d]) * k[kj(j) + d];
          }
          p[j] *= scale;
          peak = std::max(peak, p[j]);
        }
      }
      if (peak == -INFINITY) {
        continue; // no visible key: a zero output and no gradient
      }
      for (double& w : p) {
        w = std::exp(w - peak);
        total += w;
      }
      for (int j = 0; j < c.kL; ++j) {
        p[j] /= total;
        for (int d = 0; d < W; ++d) {
          out[oi + d] += p[j] * v[vj(j) + d];
        }
      }
      for (int d = 0; d < W; ++d) {
        delta += out[oi + d] * g[oi + d];
      }
      for (int j = 0; j < c.kL; ++j) {
        double dp = 0.0;
        for (int d = 0; d < W; ++d) {
          dp += double(g[oi + d]) * v[vj(j) + d];
          dv[vj(j) + d] += p[j] * g[oi + d];
        }
        const double ds = p[j] * (dp - delta) * scale;
        for (int d = 0; d < D; ++d) {
          dq[qi + d] += ds * k[kj(j) + d];
          dk[kj(j) + d] += ds * q[qi + d];
        }
      }
    }
  }
  return {out, dq, dk, dv};
}

void require_host_match(
    const std::vector<std::vector<float>>& got,
    const std::vector<std::vector<double>>& want,
    double tol,
    const std::string& label) {
  const char* names[] = {"out", "dq", "dk", "dv"};
  for (size_t t = 0; t < got.size(); ++t) {
    REQUIRE_EQ(got[t].size(), want[t].size());
    double worst = 0.0, peak = 0.0;
    for (size_t i = 0; i < got[t].size(); ++i) {
      worst = std::max(worst, std::abs(got[t][i] - want[t][i]));
      peak = std::max(peak, std::abs(want[t][i]));
    }
    INFO(label << " " << names[t] << " worst " << worst << " peak " << peak);
    CHECK(worst <= tol * std::max(peak, 1.0));
  }
}

config::ConfigDict tiles(int bq, int bk, bool skip = true) {
  return {
      {"MLX_SDPA_VJP_BQ", bq},
      {"MLX_SDPA_VJP_BK", bk},
      {"MLX_OMARCHY_SDPA_VJP_NO_TILE_SKIP", skip ? 0 : 1}};
}

double tolerance(Dtype dt) {
  return dt == float32 ? 1e-5 : dt == float16 ? 5e-3 : 3e-2;
}

} // namespace

TEST_CASE("sdpa vjp hidden-tile test agrees with every element of the tile") {
  for (auto [qL, kL] :
       {std::pair{7, 7}, {5, 11}, {12, 12}, {3, 9}, {12, 7}, {9, 1}}) {
    for (int window = 0; window <= std::max(qL, kL) + 1; ++window) {
      for (bool causal : {false, true}) {
        Case c{1, 1, qL, kL, 1, window, causal, float32};
        bool hides = false;
        for (int i = 0; i < qL; ++i) {
          for (int j = 0; j < kL; ++j) {
            hides |= !visible(c, i, j) && !(causal && j > i + kL - qL);
          }
        }
        CHECK_EQ(omarchy::sdpa_window_active(window, qL, kL, causal), hides);
        for (int bq : {1, 3, 4}) {
          for (int bk : {1, 2, 5}) {
            for (int i0 = 0; i0 < qL; i0 += bq) {
              for (int j0 = 0; j0 < kL; j0 += bk) {
                const int rows = std::min(bq, qL - i0);
                const int cols = std::min(bk, kL - j0);
                bool any = false;
                for (int i = i0; i < i0 + rows; ++i) {
                  for (int j = j0; j < j0 + cols; ++j) {
                    any |= visible(c, i, j);
                  }
                }
                CHECK_EQ(
                    omarchy::sdpa_vjp_tile_hidden(
                        i0, rows, j0, cols, kL - qL, window, causal),
                    !any);
              }
            }
          }
        }
      }
    }
  }
}

TEST_CASE("sdpa vjp tile extents") {
  using omarchy::sdpa_vjp_blocks;
  using P = std::pair<int, int>;
  // One tile without a window; a window picks 256 to 1024.
  CHECK(sdpa_vjp_blocks(4096, 8192, 0, 0, 0, 0) == P{4096, 8192});
  CHECK(sdpa_vjp_blocks(8192, 8192, 512, 0, 0, 0) == P{256, 256});
  CHECK(sdpa_vjp_blocks(8192, 8192, 1024, 0, 0, 0) == P{512, 512});
  CHECK(sdpa_vjp_blocks(8192, 8192, 4096, 0, 0, 0) == P{1024, 1024});
  CHECK(sdpa_vjp_blocks(100, 300, 16, 0, 0, 0) == P{100, 256});
  // Overrides, clamped to the plane.
  CHECK(sdpa_vjp_blocks(4096, 4096, 0, 1024, 0, 0) == P{1024, 1024});
  CHECK(sdpa_vjp_blocks(64, 96, 8, 0, 16, 128) == P{16, 96});
}

TEST_CASE("sdpa vjp row chunks are whole heads that fit one dispatch") {
  using omarchy::sdpa_vjp_row_chunk;
  CHECK_EQ(sdpa_vjp_row_chunk(2048, 65535), 31u * 2048u);
  CHECK_EQ(sdpa_vjp_row_chunk(1, 65535), 65535u);
  CHECK_EQ(sdpa_vjp_row_chunk(65535, 65535), 65535u);
  // Not cut: the encoder refuses the dispatch by name.
  CHECK_EQ(sdpa_vjp_row_chunk(65536, 65535), 65536u);
}

TEST_CASE("sdpa window inference matches the host reference") {
  if (!compute_available()) {
    return;
  }
  Stream s = gpu_stream();
  for (Dtype dt : {float32, float16, bfloat16}) {
    for (bool causal : {false, true}) {
      for (Case c :
           {Case{2, 2, 24, 24, 32, 5, causal, dt},
            Case{1, 2, 16, 40, 64, 9, causal, dt},
            Case{1, 2, 1, 40, 64, 8, causal, dt},
            // The first queries precede every key and some see none.
            Case{1, 2, 40, 24, 32, 6, causal, dt}}) {
        Operands x = operands(c, s);
        require_host_match(
            {flat(attend(c, x.q, x.k, x.v, s), s)},
            {host_vjp(c, x, s)[0]},
            tolerance(dt),
            "inference " + c.label());
      }
    }
  }
}

TEST_CASE("sdpa shapeless replay refuses keys that outgrow the window") {
  // Traced while the window hides nothing, the call is the fused primitive,
  // and no inference kernel applies a window.
  if (!compute_available()) {
    return;
  }
  Stream s = gpu_stream();
  const Case traced{1, 2, 8, 8, 32, 8, true, float32};
  // compile() returns the function as it is without this switch, and an eager
  // call takes the composed graph. The count shows that the calls are replays.
  int traces = 0;
  REQUIRE(setenv("MLX_OMARCHY_ENABLE_COMPILE", "1", 1) == 0);
  auto replay = compile(
      [&](const std::vector<array>& in) {
        ++traces;
        return std::vector<array>{attend(traced, in[0], in[1], in[2], s)};
      },
      /*shapeless=*/true);
  REQUIRE(unsetenv("MLX_OMARCHY_ENABLE_COMPILE") == 0);
  Operands fits = operands(traced, s);
  require_zero_ulp(
      {flat(replay({fits.q, fits.k, fits.v})[0], s)},
      {flat(attend(traced, fits.q, fits.k, fits.v, s), s)},
      "replay " + traced.label());

  // One more token than the window holds, as a growing cache brings it.
  Operands longer = operands(Case{1, 2, 1, 9, 32, 8, true, float32}, s);
  std::string refusal;
  try {
    eval(replay({longer.q, longer.k, longer.v}));
  } catch (const std::exception& e) {
    refusal = e.what();
  }
  CHECK_MESSAGE(
      refusal.find("sliding window") != std::string::npos,
      "refusal: '", refusal, "'");
  CHECK_EQ(traces, 1);
}

TEST_CASE("sdpa vjp window gradients match the host reference") {
  if (!compute_available()) {
    return;
  }
  Stream s = gpu_stream();
  for (Dtype dt : {float32, float16, bfloat16}) {
    for (bool causal : {false, true}) {
      for (Case c :
           {Case{2, 2, 48, 48, 32, 1, causal, dt},
            Case{2, 2, 48, 48, 32, 11, causal, dt},
            Case{1, 3, 40, 70, 64, 20, causal, dt},
            Case{1, 2, 33, 65, 16, 7, causal, dt},
            // A query longer than its keys trains through the composed graph.
            Case{1, 2, 40, 24, 32, 6, causal, dt},
            // Default extents (256): two tiles each way, one of them hidden.
            Case{1, 1, 300, 520, 16, 16, causal, dt}}) {
        Operands x = operands(c, s);
        auto want = host_vjp(c, x, s);
        require_host_match(
            run_vjp(c, x, s), want, tolerance(dt), "default " + c.label());
        require_host_match(
            run_vjp(c, x, s, tiles(16, 16)), want, tolerance(dt),
            "16x16 " + c.label());
      }
    }
  }
}

TEST_CASE("sdpa vjp tiles match the host reference at edge shapes") {
  if (!compute_available()) {
    return;
  }
  Stream s = gpu_stream();
  auto check = [&](const Case& c, int bq, int bk) {
    Operands x = operands(c, s);
    const std::string label =
        std::to_string(bq) + "x" + std::to_string(bk) + " " + c.label();
    auto skipped = run_vjp(c, x, s, tiles(bq, bk));
    require_host_match(skipped, host_vjp(c, x, s), tolerance(c.dtype), label);
    require_zero_ulp(skipped, run_vjp(c, x, s, tiles(bq, bk, false)), label);
  };
  for (Dtype dt : {float32, float16, bfloat16}) {
    for (bool causal : {false, true}) {
      // Tiles without a window: only MLX_SDPA_VJP_BLOCK / _BQ / _BK give them.
      check({2, 2, 48, 48, 32, -1, causal, dt}, 16, 16);
      check({1, 2, 33, 70, 32, -1, causal, dt}, 16, 32);
      // Values wider and narrower than the keys.
      for (int value_dim : {48, 16}) {
        for (int window : {-1, 9}) {
          Case c{1, 2, 24, 40, 32, window, causal, dt, value_dim};
          check(c, 24, 40);
          check(c, 16, 16);
        }
      }
      // One-row, one-column and one-element tiles.
      Case small{1, 2, 5, 7, 8, 2, causal, dt};
      check(small, 1, 7);
      check(small, 5, 1);
      check(small, 1, 1);
    }
  }
}

TEST_CASE("sdpa vjp skipped tiles are 0 ULP from computed tiles") {
  if (!compute_available()) {
    return;
  }
  Stream s = gpu_stream();
  auto dispatches = [&](const Case& c, const Operands& x, bool skip) {
    auto& counter = omarchy::trace::counters().vk_compute_dispatches;
    const uint64_t before = counter.load();
    auto got = run_vjp(c, x, s, tiles(16, 16, skip));
    return std::pair{std::move(got), counter.load() - before};
  };
  for (Dtype dt : {float32, float16, bfloat16}) {
    for (bool causal : {false, true}) {
      for (int window : {1, 5, 16, 20, 30}) {
        for (auto [qL, kL] : {std::pair{64, 64}, {40, 70}, {33, 97}}) {
          Case c{2, 2, qL, kL, 32, window, causal, dt};
          Operands x = operands(c, s);
          auto [skipped, few] = dispatches(c, x, true);
          auto [computed, all] = dispatches(c, x, false);
          require_zero_ulp(skipped, computed, "skip " + c.label());
          // The control: the two arms did different work.
          CHECK_LT(few, all);
        }
      }
    }
  }
  // The causal mask alone hides tiles too.
  Case c{1, 2, 64, 64, 32, -1, true, float32};
  Operands x = operands(c, s);
  auto [skipped, few] = dispatches(c, x, true);
  auto [computed, all] = dispatches(c, x, false);
  require_zero_ulp(skipped, computed, "skip " + c.label());
  CHECK_LT(few, all);
}

TEST_CASE("sdpa vjp window gradients past 65535 score rows") {
  // The lse and delta passes give every row a workgroup, and one dispatch
  // holds 65535 of them. These shapes trained through the composed graph.
  if (!compute_available()) {
    return;
  }
  Stream s = gpu_stream();
  auto& counter = omarchy::trace::counters().vk_compute_dispatches;
  for (auto [dt, causal] : {std::pair{float32, true}, {bfloat16, false}}) {
    Case c{2, 512, 65, 65, 8, 9, causal, dt};
    REQUIRE(c.B * c.H * c.qL > 65535);
    Operands x = operands(c, s);
    const uint64_t start = counter.load();
    auto skipped = run_vjp(c, x, s, tiles(16, 16));
    const uint64_t middle = counter.load();
    auto computed = run_vjp(c, x, s, tiles(16, 16, false));
    const uint64_t end = counter.load();
    require_host_match(skipped, host_vjp(c, x, s), tolerance(dt), c.label());
    require_zero_ulp(skipped, computed, "skip " + c.label());
    // The composed graph has no tiles, so the two runs would be equal there.
    CHECK_LT(middle - start, end - middle);
  }
}

TEST_CASE("sdpa vjp with a window that hides nothing is 0 ULP from no window") {
  if (!compute_available()) {
    return;
  }
  Stream s = gpu_stream();
  for (Dtype dt : {float32, float16, bfloat16}) {
    for (bool causal : {false, true}) {
      Case open{2, 2, 40, 56, 32, -1, causal, dt};
      Case wide = open;
      wide.window = 56;
      Operands x = operands(open, s);
      require_zero_ulp(
          run_vjp(wide, x, s), run_vjp(open, x, s), "one tile " + wide.label());
      require_zero_ulp(
          run_vjp(wide, x, s, tiles(16, 16)),
          run_vjp(open, x, s, tiles(16, 16)),
          "16x16 " + wide.label());
    }
  }
}

TEST_CASE("sdpa vjp of buffer views is 0 ULP from copies") {
  // Upstream #5223: a batch slice whose offset was applied twice.
  if (!compute_available()) {
    return;
  }
  Stream s = gpu_stream();
  for (Dtype dt : {float32, float16, bfloat16}) {
    for (int window : {-1, 9}) {
      Case c{2, 2, 24, 28, 64, window, true, dt};
      Case big = c;
      big.B = 4;
      Operands whole = operands(big, s);
      auto batches = [&](const array& a) {
        return slice(a, {1, 0, 0, 0}, {3, a.shape(1), a.shape(2), a.shape(3)}, s);
      };
      auto copied = [&](const array& a) {
        auto data = flat(batches(a), s);
        array x = astype(
            array(data.begin(), Shape{2, a.shape(1), a.shape(2), a.shape(3)}, float32),
            dt, s);
        x.eval();
        return x;
      };
      Operands view{
          batches(whole.q), batches(whole.k), batches(whole.v), batches(whole.cot)};
      eval({view.q, view.k, view.v, view.cot});
      Operands copy{
          copied(whole.q), copied(whole.k), copied(whole.v), copied(whole.cot)};
      CHECK(view.q.offset() != 0);
      require_zero_ulp(
          run_vjp(c, view, s, tiles(16, 16)),
          run_vjp(c, copy, s, tiles(16, 16)),
          "view " + c.label());
    }
  }
}

TEST_CASE("sdpa vjp gives keys no query can see a zero gradient") {
  if (!compute_available()) {
    return;
  }
  Stream s = gpu_stream();
  // Query 0 sits at key 80, so keys 0 to 72 are outside every window; the
  // first four 16-key blocks have no computed tile at all.
  Case c{1, 2, 16, 96, 32, 8, true, float32};
  auto got = run_vjp(c, operands(c, s), s, tiles(16, 16));
  for (int t : {2, 3}) {
    int nonzero_hidden = 0;
    int nonzero_seen = 0;
    for (int h = 0; h < c.H; ++h) {
      for (int j = 0; j < c.kL; ++j) {
        for (int d = 0; d < c.D; ++d) {
          const bool nonzero = got[t][(size_t(h) * c.kL + j) * c.D + d] != 0.0f;
          (j <= 72 ? nonzero_hidden : nonzero_seen) += nonzero;
        }
      }
    }
    CHECK_EQ(nonzero_hidden, 0);
    CHECK(nonzero_seen > 0);
  }
}

TEST_CASE("hypot matches the host reference") {
  if (!compute_available()) {
    return;
  }
  Stream s = gpu_stream();
  const float inf = std::numeric_limits<float>::infinity();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  std::vector<float> x = {3, -3, 0, 0, 1e30f, 1e-30f, 5, inf, nan, nan, 1};
  std::vector<float> y = {4, 4, 0, -2, 1e30f, 1e-30f, 0, nan, -inf, 1, 1e-4f};
  const int n = static_cast<int>(x.size());
  auto got = flat(hypot(array(x.begin(), {n}), array(y.begin(), {n}), s), s);
  for (int i = 0; i < n; ++i) {
    const float want = std::hypot(x[i], y[i]);
    INFO("hypot(" << x[i] << ", " << y[i] << ") = " << got[i]);
    CHECK(ulp_distance(got[i], want) <= 4);
  }
  // Broadcasting and the 16-bit storage types.
  for (Dtype dt : {float16, bfloat16}) {
    auto half = flat(
        hypot(
            astype(array({3.0f, 6.0f}, {2, 1}), dt, s),
            astype(array({4.0f, 8.0f}, {1, 2}), dt, s),
            s),
        s);
    CHECK_EQ(half[0], 5.0f);
    CHECK(std::abs(half[1] - std::hypot(3.0f, 8.0f)) < 0.05f);
    CHECK(std::abs(half[2] - std::hypot(6.0f, 4.0f)) < 0.05f);
    CHECK_EQ(half[3], 10.0f);
  }
}
