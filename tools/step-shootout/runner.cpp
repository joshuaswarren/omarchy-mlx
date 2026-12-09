// C++ step runner — drives imported prefill+step .mlxfn graphs, zero Python.
// Usage: step_cpp <prefill.mlxfn> <step.mlxfn> <prompt_ids.txt> <n> <out.ndjson>
#include <mlx/mlx.h>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace mx = mlx::core;
using clk = std::chrono::steady_clock;

static double ms(clk::time_point a, clk::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}

int main(int argc, char** argv) {
  if (argc < 5) {
    std::fprintf(stderr, "usage: step_cpp <prefill> <step> <ids.txt> <n> [out.ndjson]\n");
    return 2;
  }
  int n = std::atoi(argv[4]);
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
  int32_t next = -1;
  int32_t pos = (int32_t)ids.size();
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
