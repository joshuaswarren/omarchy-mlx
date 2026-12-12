// chain_smoke.cpp — local correctness probe for ImportedFunction::call_chain.
// Runs on llvmpipe (VK_ICD_FILENAMES + MLX_OMARCHY_ALLOW_NON_APPLE=1); no
// GPU ticket needed. Builds a pick-graph-shaped imported function (token
// feedback + slice_update state carry), captures the recipe with two
// warmup call()s, then checks a K-step call_chain against K sequential
// call() replays for bit-identical outputs.
// Build: c++ -O2 -std=c++20 chain_smoke.cpp -o chain_smoke -I$MLX_INC \
//        $MLX_LIB/libmlx.a $MLX_LIB/mlx/io/libgguflib.a -lvulkan -lopenblas -lpthread -ldl
#include <mlx/mlx.h>
#include <cstdio>
#include <vector>

namespace mx = mlx::core;

static int failures = 0;
#define CHECK(cond, msg)                                   \
  do {                                                     \
    if (!(cond)) {                                         \
      std::fprintf(stderr, "FAIL %s:%d  %s\n", __FILE__, __LINE__, msg); \
      ++failures;                                          \
    }                                                      \
  } while (0)

// f(tok [1] i32, pos [1] i32, st [8] f32) -> {nt [1] i32, st' [8] f32}
// nt  = tok + pos           — deterministic stand-in for the greedy pick
// st' = st with slot [pos] := nt — dynamic-index slice_update like the
// pick graph's KV write. The output lands in a fresh buffer (imported-
// graph inputs are tape leaves, never donatable) — call_chain must
// thread it through the held-output rebind.
static std::vector<mx::array> pick_like(const mx::Args& ins) {
  mx::array nt = mx::astype(mx::add(ins[0], ins[1]), mx::int32);
  mx::array upd = mx::astype(nt, mx::float32);  // [1] write row
  mx::array st2 = mx::slice_update(ins[2], upd, ins[1], {0});
  return {nt, st2};
}

static mx::array i32v(int32_t v) {
  return mx::array(&v, {1}, mx::int32);
}

int main() {
  mx::set_default_device(mx::Device::gpu);

  const char* path = "/tmp/chain_smoke.mlxfn";
  mx::export_function(path, pick_like, {i32v(3), i32v(3), mx::zeros({8}, mx::float32)}, true);
  auto fn = mx::import_function(path);

  auto mat = [](mx::array a) { mx::eval(a); return a; };

  // Miss path: no captured recipe yet -> empty.
  {
    auto outs = fn.call_chain(
        {i32v(3), i32v(3), mat(mx::zeros({8}, mx::float32))}, 0, 1, 0, 4);
    CHECK(outs.empty(), "call_chain before capture should return {}");
  }
  // chain_len < 2 declines even before capture machinery engages.
  {
    mx::array st = mx::zeros({8}, mx::float32);
    mx::eval(fn({i32v(3), i32v(3), st}));
    auto outs = fn.call_chain({i32v(3), i32v(3), st}, 0, 1, 0, 1);
    CHECK(outs.empty(), "call_chain(chain_len=1) should return {}");
  }

  // Warmup: two call()s with matching signature capture the recipe.
  {
    mx::array st = mx::zeros({8}, mx::float32);
    for (int i = 0; i < 2; ++i) {
      mx::eval(fn({i32v(3), i32v(3), st}));
    }
  }

  const int K = 4;
  const int32_t t0 = 3, p0 = 1;

  // Baseline: K sequential call() replays, threading the state output.
  std::vector<int32_t> seq_toks;
  std::vector<float> seq_state(8, 0.f);
  {
    mx::array cur_tok = i32v(t0);
    mx::array st = mx::zeros({8}, mx::float32);
    for (int k = 0; k < K; ++k) {
      auto outs = fn({cur_tok, i32v(p0 + k), st});
      mx::eval(outs);
      seq_toks.push_back(outs[0].item<int32_t>());
      st = outs[1];
      cur_tok = outs[0];
    }
    float* d = st.data<float>();
    for (int j = 0; j < 8; ++j) seq_state[j] = d[j];
  }

  // Chained: one call_chain from identical seed — inputs must be
  // materialized (call_chain refuses lazy leaves).
  mx::array st_ch = mat(mx::zeros({8}, mx::float32));
  auto outs = fn.call_chain({i32v(t0), i32v(p0), st_ch}, 0, 1, 0, K);
  CHECK(outs.size() == static_cast<size_t>(K + 2),
        "call_chain should return K toks + 2 tail outputs");
  if (outs.empty()) {
    std::fprintf(stderr, "call_chain returned {} — recipe not captured?\n");
    return 1;
  }
  mx::eval(outs);

  for (int k = 0; k < K; ++k) {
    int32_t got = outs[k].item<int32_t>();
    if (got != seq_toks[k]) {
      std::fprintf(stderr, "tok[%d]: chain=%d seq=%d\n", k, got, seq_toks[k]);
      ++failures;
    }
  }
  // tail[0] is the last chained token again (call() convention slot).
  CHECK(outs[K].item<int32_t>() == seq_toks.back(),
        "tail[0] should equal last token");
  {
    float* d = outs[K + 1].data<float>();
    for (int j = 0; j < 8; ++j) {
      if (d[j] != seq_state[j]) {
        std::fprintf(stderr, "tail state[%d]: chain=%f seq=%f\n", j, d[j], seq_state[j]);
        ++failures;
      }
    }
  }
  // Diagnostic: did the caller's st_ch buffer get mutated in place?
  {
    float* d = st_ch.data<float>();
    std::fprintf(stderr, "st_ch buffer after chain:");
    for (int j = 0; j < 8; ++j) std::fprintf(stderr, " %.1f", d[j]);
    std::fprintf(stderr, "\n");
  }

  if (failures == 0) {
    std::printf("chain_smoke PASS: K=%d toks+state identical to sequential replay\n", K);
    std::printf("  toks:");
    for (auto t : seq_toks) std::printf(" %d", t);
    std::printf("\n  state:");
    for (auto s : seq_state) std::printf(" %.1f", s);
    std::printf("\n");
  }
  return failures == 0 ? 0 : 1;
}
