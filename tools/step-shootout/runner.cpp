// C++ step runner — drives imported prefill+step .mlxfn graphs, zero Python.
// Usage: step_cpp <prefill.mlxfn> <step.mlxfn> <prompt_ids.txt> <n> [out.ndjson] [chain_k]
// chain_k > 1 expects a step_pick graph (outs = next_tok, *state) and runs
// ImportedFunction::call_chain: K recipe copies per call, token fed
// back on-device, one host read per K tokens.
#include <mlx/mlx.h>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace mx = mlx::core;
using clk = std::chrono::steady_clock;

// Mirror of MlxOmarchyTraceSnapshot (backend/omarchy/trace.h), read through
// libmlx's C ABI; main() checks the size before trusting the layout.
struct TraceSnapshot {
  uint64_t gpu_primitive_dispatches, vk_submissions, vk_buffer_copies,
      vk_buffer_fills, vk_compute_dispatches, omarchy_finalize_calls,
      commit_calls_with_work, commit_calls_noop, barriers_emitted,
      barriers_skipped, barriers_compute_scoped;
};
extern "C" void mlx_omarchy_trace_snapshot(TraceSnapshot* out);
extern "C" uint64_t mlx_omarchy_trace_snapshot_abi_size(void);

static double ms(clk::time_point a, clk::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}

int main(int argc, char** argv) {
  if (argc < 5) {
    std::fprintf(stderr, "usage: step_cpp <prefill> <step> <ids.txt> <n> [out.ndjson]\n");
    return 2;
  }
  int n = std::atoi(argv[4]);
  int chain_k = argc > 6 ? std::atoi(argv[6]) : 0;
  std::ofstream out(argc > 5 ? argv[5] : "/dev/null");

  std::vector<int> ids;
  { std::ifstream f(argv[3]); int x; while (f >> x) ids.push_back(x); }

  auto t0 = clk::now();
  auto prefill = mx::import_function(argv[1]);
  auto step = mx::import_function(argv[2]);
  double load_ms = ms(t0, clk::now());

  auto p0 = clk::now();
  auto outs = prefill({mx::array(ids.data(), {1, (int)ids.size()}, mx::int32)});
  auto logits = outs.at(0);
  std::vector<mx::array> state(outs.begin() + 1, outs.end());
  { std::vector<mx::array> ev(state); ev.push_back(logits); mx::eval(std::move(ev)); }
  double prefill_ms = ms(p0, clk::now());

  std::vector<int32_t> gen;
  gen.reserve(n);
  double wall = 0.0, host = 0.0;
  int32_t pos = (int32_t)ids.size();

  if (chain_k > 0) {
    // step_pick graph: outs = (next_tok, *state). call_chain replays the
    // captured recipe K times with no host round trip — copy k reads the token
    // copy k-1 wrote on-device; one host sync per K tokens. chain_k=1 is
    // the per-token control: call_chain(1) declines and every token takes
    // the operator() path (single-copy replay when captured).
    auto nxt = mx::astype(mx::argmax(logits, -1), mx::int32);
    mx::eval(nxt);
    mx::array tok_arr = nxt;
    gen.push_back(nxt.item<int32_t>());
    out << "{\"runner\":\"cpp\",\"i\":0,\"id\":" << gen.back()
        << ",\"wall_ms\":0,\"host_ms\":0}\n";
    // Barrier, compute-scoped barrier and submission counts summed over
    // the chained calls only (capture and per-token fallback excluded).
    const bool traced =
        mlx_omarchy_trace_snapshot_abi_size() == sizeof(TraceSnapshot);
    uint64_t chain_calls = 0, chain_barriers = 0, chain_scoped = 0,
             chain_submits = 0, chain_dispatches = 0;
    int i = 1;
    while (i < n) {
      int K = std::min(chain_k, n - i);
      TraceSnapshot before{};
      if (traced) {
        mlx_omarchy_trace_snapshot(&before);
      }
      mx::Args args;
      args.push_back(tok_arr);
      // [1], not scalar: the DSU index readiness gate requires ndim==1.
      args.push_back(mx::array({pos}, mx::int32));
      args.insert(args.end(), state.begin(), state.end());
      auto a = clk::now();
      auto outs = step.call_chain(args, 0, 1, 0, K);
      // Diagnostic: eval this invocation, then replay it on identical
      // inputs — different tokens prove intra-process nondeterminism,
      // identical ones prove a cross-process (layout/frozen) seed.
      if (std::getenv("MLX_OMARCHY_DUP_CHAIN") && !outs.empty()) {
        std::vector<mx::array> t1(outs.begin(), outs.begin() + K);
        mx::eval(t1);
        auto outs2 = step.call_chain(args, 0, 1, 0, K);
        if (outs2.size() < static_cast<size_t>(K)) {
          std::fprintf(stderr, "[dup] i=%d second call declined (%zu)\n",
              i, outs2.size());
        } else {
          std::vector<mx::array> t2(outs2.begin(), outs2.begin() + K);
          mx::eval(t2);
          for (int k = 0; k < K; k++) {
            int32_t t = t2[k].item<int32_t>();
            std::fprintf(
                stderr, "[dup] i=%d k=%d tok=%d\n", i, k, t);
          }
        }
      }
      if (outs.empty()) {
        // No recipe yet (capture primes on the 2nd operator() call) or
        // preflight declined: run the pick step per-token instead.
        auto o = step(args);
        mx::eval(o.at(0));
        tok_arr = o.at(0);
        int32_t t = o.at(0).item<int32_t>();
        auto c = clk::now();
        state.assign(o.begin() + 1, o.end());
        gen.push_back(t);
        wall += ms(a, c);
        host += ms(a, c);
        out << "{\"runner\":\"cpp\",\"i\":" << i << ",\"id\":" << t
            << ",\"wall_ms\":" << ms(a, c) << ",\"host_ms\":" << ms(a, c)
            << ",\"chained\":false}\n";
        i++;
        pos++;
        continue;
      }
      // outs[0..K) per-copy tokens, outs[K] the last-copy token again,
      // outs[K+1..) the step's declared state tail.
      std::vector<mx::array> toks(outs.begin(), outs.begin() + K);
      mx::eval(toks);
      auto c = clk::now();
      const double wall_chain = ms(a, c);
      if (traced) {
        TraceSnapshot after{};
        mlx_omarchy_trace_snapshot(&after);
        chain_calls++;
        chain_barriers += after.barriers_emitted - before.barriers_emitted;
        chain_scoped +=
            after.barriers_compute_scoped - before.barriers_compute_scoped;
        chain_submits += after.vk_submissions - before.vk_submissions;
        chain_dispatches +=
            after.vk_compute_dispatches - before.vk_compute_dispatches;
      }
      for (int k = 0; k < K; k++) {
        int32_t t = toks[k].item<int32_t>();
        gen.push_back(t);
        out << "{\"runner\":\"cpp\",\"i\":" << (i + k) << ",\"id\":" << t
            << ",\"wall_ms\":" << wall_chain / K << ",\"host_ms\":0"
            << ",\"chained\":true}\n";
      }
      tok_arr = outs[K - 1];
      state.assign(outs.begin() + K + 1, outs.end());
      wall += wall_chain;
      i += K;
      pos += K;
    }
    std::fprintf(stderr,
        "cpp-chain: K=%d load=%.1fms prefill=%.1fms(%zu) n=%d wall=%.3fms/tok tok/s=%.1f\n",
        chain_k, load_ms, prefill_ms, ids.size(), n, wall / n,
        1000.0 * n / wall);
    if (chain_calls > 0) {
      std::fprintf(
          stderr,
          "cpp-chain-trace: calls=%llu dispatches=%llu barriers=%llu "
          "compute_scoped=%llu submissions=%llu barriers/call=%.2f\n",
          static_cast<unsigned long long>(chain_calls),
          static_cast<unsigned long long>(chain_dispatches),
          static_cast<unsigned long long>(chain_barriers),
          static_cast<unsigned long long>(chain_scoped),
          static_cast<unsigned long long>(chain_submits),
          static_cast<double>(chain_barriers) / chain_calls);
    }
    return 0;
  }

  int32_t next = -1;
  for (int i = 0; i < n; i++) {
    auto a = clk::now();
    if (next >= 0) {
      mx::Args args;
      args.push_back(mx::array(next, mx::int32));
      args.push_back(mx::array(pos++, mx::int32));
      args.insert(args.end(), state.begin(), state.end());
      auto o = step(args);
      logits = o.at(0);
      state.assign(o.begin() + 1, o.end());
    }
    auto nxt = mx::argmax(logits, -1);
    auto b = clk::now();
    mx::eval(nxt);
    next = nxt.item<int32_t>();
    auto c = clk::now();
    gen.push_back(next);
    wall += ms(a, c);
    host += ms(b, c);
    out << "{\"runner\":\"cpp\",\"i\":" << i << ",\"id\":" << next
        << ",\"wall_ms\":" << ms(a, c) << ",\"host_ms\":" << ms(b, c) << "}\n";
  }
  std::fprintf(stderr,
      "cpp: load=%.1fms prefill=%.1fms(%zu) n=%d wall=%.3fms/tok host=%.3fms/tok tok/s=%.1f\n",
      load_ms, prefill_ms, ids.size(), n, wall / n, host / n,
      1000.0 * n / wall);
  return 0;
}
