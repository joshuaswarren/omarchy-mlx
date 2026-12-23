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
#include <functional>
#include <string>
#include <unistd.h>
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

// g(tok, pos, st) -> {nt, st'} with st' = st*2 + nt written by a fused
// elementwise op — no "out = in" copy edge exists, so the in_state
// detection misses it and call_chain must pair the state slot
// positionally (held output i-1, same shape/dtype).
static std::vector<mx::array> fused_state(const mx::Args& ins) {
  mx::array nt = mx::astype(mx::add(ins[0], ins[1]), mx::int32);
  mx::array st2 = mx::add(
      mx::multiply(ins[2], mx::array(2.0f)),
      mx::astype(nt, mx::float32));
  return {nt, st2};
}

// h(tok, pos, st) -> {nt, st'} where st' transitions f32 -> i32: the
// positional partner cannot carry input st, so call_chain must decline
// (return {}) rather than replay every copy against the frozen input.
// rb(tok, pos, st) -> {nt, st2} with st2 = take(st, perm): one gather
// dispatch that reads the carried st leaf AND writes the held output
// that leaf feeds back to. On copy k>=1 the leaf rebind would make the
// node read rows its own workgroups overwrite — the cross-workgroup
// alias (conv_state shift + split4 s_out) the carried-input bounce
// exists to prevent.
static std::vector<mx::array> bounce_state(const mx::Args& ins) {
  mx::array nt = mx::astype(mx::add(ins[0], ins[1]), mx::int32);
  int32_t perm_data[8] = {1, 2, 3, 4, 5, 6, 7, 0};
  mx::array st2 = mx::take(ins[2], mx::array(perm_data, {8}, mx::int32), 0);
  return {nt, st2};
}

// Runs fn with stderr redirected into a temp file and returns the
// captured text — lets the bounce case assert the [chain_bounce]
// probe fired inside call_chain.
static std::string capture_stderr(const std::function<void()>& fn) {
  std::fflush(stderr);
  int save = dup(STDERR_FILENO);
  FILE* tmp = std::tmpfile();
  dup2(fileno(tmp), STDERR_FILENO);
  fn();
  std::fflush(stderr);
  dup2(save, STDERR_FILENO);
  close(save);
  std::rewind(tmp);
  std::string out;
  char buf[4096];
  size_t n;
  while ((n = std::fread(buf, 1, sizeof buf, tmp)) > 0) {
    out.append(buf, n);
  }
  std::fclose(tmp);
  return out;
}

// MLX_OMARCHY_CHAIN_KICK=N commits after every N copies. Unset or 0, these
// graphs stay under the flush budget and keep one submission.
static void check_kicks(const std::string& trace, int chain_len) {
  int kicks = 0;
  for (size_t at = trace.find("[chain_kick]"); at != std::string::npos;
       at = trace.find("[chain_kick]", at + 1)) {
    ++kicks;
  }
  const char* every = std::getenv("MLX_OMARCHY_CHAIN_KICK");
  const int n = every != nullptr ? std::atoi(every) : 0;
  CHECK(kicks == (n > 0 ? (chain_len - 1) / n : 0),
        "[chain_kick] count does not match MLX_OMARCHY_CHAIN_KICK");
}

// sh(tok, pos, st, idx) -> {nt, st', idx}: the slice index is a caller
// input that every copy shares. A kick would leave its buffer in flight
// for the next copy's patch read, so this chain must not kick.
static std::vector<mx::array> shared_index(const mx::Args& ins) {
  mx::array nt = mx::astype(mx::add(ins[0], ins[1]), mx::int32);
  mx::array st2 =
      mx::slice_update(ins[2], mx::astype(nt, mx::float32), ins[3], {0});
  return {nt, st2, ins[3]};
}

static std::vector<mx::array> dtype_transition(const mx::Args& ins) {
  mx::array nt = mx::astype(mx::add(ins[0], ins[1]), mx::int32);
  mx::array st2 = mx::astype(mx::add(ins[2], mx::array(1.0f)), mx::int32);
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

  const int K = 8;
  const int32_t t0 = 3, p0 = 0;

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
  std::vector<mx::array> outs;
  setenv("MLX_OMARCHY_REPLAY_DEBUG", "1", 1);
  check_kicks(
      capture_stderr([&] {
        outs = fn.call_chain({i32v(t0), i32v(p0), st_ch}, 0, 1, 0, K);
      }),
      K);
  unsetenv("MLX_OMARCHY_REPLAY_DEBUG");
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

  // Fused-op state carry: no copy edge, positional pairing must thread
  // it — compare a K-step chain against K sequential call() replays.
  {
    mx::export_function(
        "/tmp/chain_smoke_fused.mlxfn", fused_state,
        {i32v(3), i32v(3), mx::zeros({8}, mx::float32)}, true);
    auto fn2 = mx::import_function("/tmp/chain_smoke_fused.mlxfn");
    {
      mx::array st = mx::zeros({8}, mx::float32);
      for (int i = 0; i < 2; ++i) {
        mx::eval(fn2({i32v(3), i32v(3), st}));
      }
    }
    std::vector<int32_t> seq2_toks;
    std::vector<float> seq2_state(8, 0.f);
    {
      mx::array cur_tok = i32v(t0);
      mx::array st = mx::zeros({8}, mx::float32);
      for (int k = 0; k < K; ++k) {
        auto o = fn2({cur_tok, i32v(p0 + k), st});
        mx::eval(o);
        seq2_toks.push_back(o[0].item<int32_t>());
        st = o[1];
        cur_tok = o[0];
      }
      float* d = st.data<float>();
      for (int j = 0; j < 8; ++j) seq2_state[j] = d[j];
    }
    auto outs2 = fn2.call_chain(
        {i32v(t0), i32v(p0), mat(mx::zeros({8}, mx::float32))}, 0, 1, 0, K);
    CHECK(!outs2.empty(),
          "fused-state call_chain should chain via positional pairing");
    if (!outs2.empty()) {
      mx::eval(outs2);
      for (int k = 0; k < K; ++k) {
        if (outs2[k].item<int32_t>() != seq2_toks[k]) {
          std::fprintf(
              stderr, "fused tok[%d]: chain=%d seq=%d\n", k,
              outs2[k].item<int32_t>(), seq2_toks[k]);
          ++failures;
        }
      }
      float* d = outs2[K + 1].data<float>();
      for (int j = 0; j < 8; ++j) {
        if (d[j] != seq2_state[j]) {
          std::fprintf(
              stderr, "fused tail state[%d]: chain=%f seq=%f\n", j, d[j],
              seq2_state[j]);
          ++failures;
        }
      }
    }
  }

  // Dtype transition: held output i32 cannot carry an f32 input —
  // call_chain must decline rather than replay a frozen input.
  {
    mx::export_function(
        "/tmp/chain_smoke_dtype.mlxfn", dtype_transition,
        {i32v(3), i32v(3), mx::zeros({8}, mx::float32)}, true);
    auto fn3 = mx::import_function("/tmp/chain_smoke_dtype.mlxfn");
    mx::array st = mx::zeros({8}, mx::float32);
    for (int i = 0; i < 2; ++i) {
      mx::eval(fn3({i32v(3), i32v(3), st}));
    }
    auto outs3 = fn3.call_chain(
        {i32v(t0), i32v(p0), mat(mx::zeros({8}, mx::float32))}, 0, 1, 0, K);
    CHECK(outs3.empty(),
          "dtype-transition call_chain must return {} (unresolvable "
          "state edge)");
  }

  // Carried-input bounce: the carried st leaf is read by the same
  // dispatch that writes the held output it feeds back to. Without
  // staging, copy k>=1 would read rows mid-overwrite. Assert the
  // [chain_bounce] copy is emitted, then compare the chain against
  // sequential eager calls bitwise.
  {
    mx::export_function(
        "/tmp/chain_smoke_bounce.mlxfn", bounce_state,
        {i32v(3), i32v(3), mx::zeros({8}, mx::float32)}, true);
    auto fn4 = mx::import_function("/tmp/chain_smoke_bounce.mlxfn");
    {
      mx::array st = mx::zeros({8}, mx::float32);
      for (int i = 0; i < 2; ++i) {
        mx::eval(fn4({i32v(3), i32v(3), st}));
      }
    }
    std::vector<int32_t> seq4_toks;
    std::vector<float> seq4_state(8, 0.f);
    {
      mx::array cur_tok = i32v(t0);
      mx::array st = mx::zeros({8}, mx::float32);
      for (int k = 0; k < K; ++k) {
        auto o = fn4({cur_tok, i32v(p0 + k), st});
        mx::eval(o);
        seq4_toks.push_back(o[0].item<int32_t>());
        st = o[1];
        cur_tok = o[0];
      }
      float* d = st.data<float>();
      for (int j = 0; j < 8; ++j) seq4_state[j] = d[j];
    }
    std::vector<mx::array> outs4;
    setenv("MLX_OMARCHY_REPLAY_DEBUG", "1", 1);
    std::string trace = capture_stderr([&] {
      outs4 = fn4.call_chain(
          {i32v(t0), i32v(p0), mat(mx::zeros({8}, mx::float32))},
          0, 1, 0, K);
    });
    unsetenv("MLX_OMARCHY_REPLAY_DEBUG");
    CHECK(!outs4.empty(),
          "bounce-graph call_chain should not decline");
    CHECK(trace.find("[chain_bounce]") != std::string::npos,
          "call_chain should stage the aliased carried input through a "
          "bounce copy ([chain_bounce] probe missing)");
    check_kicks(trace, K);
    if (!outs4.empty()) {
      mx::eval(outs4);
      for (int k = 0; k < K; ++k) {
        if (outs4[k].item<int32_t>() != seq4_toks[k]) {
          std::fprintf(
              stderr, "bounce tok[%d]: chain=%d seq=%d\n", k,
              outs4[k].item<int32_t>(), seq4_toks[k]);
          ++failures;
        }
      }
      float* d = outs4[K + 1].data<float>();
      for (int j = 0; j < 8; ++j) {
        if (d[j] != seq4_state[j]) {
          std::fprintf(
              stderr, "bounce tail state[%d]: chain=%f seq=%f\n", j, d[j],
              seq4_state[j]);
          ++failures;
        }
      }
    }
  }

  // Shared index input: the chain must refuse to kick at any setting and
  // still match sequential calls.
  {
    mx::export_function(
        "/tmp/chain_smoke_shared.mlxfn", shared_index,
        {i32v(3), i32v(3), mx::zeros({8}, mx::float32), i32v(5)}, true);
    auto fn5 = mx::import_function("/tmp/chain_smoke_shared.mlxfn");
    mx::array idx = mat(i32v(5));
    {
      mx::array st = mx::zeros({8}, mx::float32);
      for (int i = 0; i < 2; ++i) {
        mx::eval(fn5({i32v(3), i32v(3), st, idx}));
      }
    }
    std::vector<int32_t> seq5_toks;
    std::vector<float> seq5_state(8, 0.f);
    {
      mx::array cur_tok = i32v(t0);
      mx::array st = mx::zeros({8}, mx::float32);
      for (int k = 0; k < K; ++k) {
        auto o = fn5({cur_tok, i32v(p0 + k), st, idx});
        mx::eval(o);
        seq5_toks.push_back(o[0].item<int32_t>());
        st = o[1];
        cur_tok = o[0];
      }
      float* d = st.data<float>();
      for (int j = 0; j < 8; ++j) seq5_state[j] = d[j];
    }
    std::vector<mx::array> outs5;
    setenv("MLX_OMARCHY_REPLAY_DEBUG", "1", 1);
    std::string trace = capture_stderr([&] {
      outs5 = fn5.call_chain(
          {i32v(t0), i32v(p0), mat(mx::zeros({8}, mx::float32)), idx},
          0, 1, 0, K);
    });
    unsetenv("MLX_OMARCHY_REPLAY_DEBUG");
    CHECK(!outs5.empty(), "shared-index call_chain should not decline");
    CHECK(trace.find("[chain_kick]") == std::string::npos,
          "a chain whose patch reads a shared index input must not kick");
    if (!outs5.empty()) {
      mx::eval(outs5);
      for (int k = 0; k < K; ++k) {
        if (outs5[k].item<int32_t>() != seq5_toks[k]) {
          std::fprintf(
              stderr, "shared tok[%d]: chain=%d seq=%d\n", k,
              outs5[k].item<int32_t>(), seq5_toks[k]);
          ++failures;
        }
      }
      float* d = outs5[K + 1].data<float>();
      for (int j = 0; j < 8; ++j) {
        if (d[j] != seq5_state[j]) {
          std::fprintf(
              stderr, "shared tail state[%d]: chain=%f seq=%f\n", j, d[j],
              seq5_state[j]);
          ++failures;
        }
      }
    }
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
