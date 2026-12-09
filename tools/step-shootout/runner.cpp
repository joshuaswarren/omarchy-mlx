// C++ step runner — drives an imported .mlxfn step graph with zero Python.
// Usage: step_cpp <step.mlxfn> <n_tokens> <out.ndjson> [first_token]
#include <mlx/mlx.h>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

namespace mx = mlx::core;
using clk = std::chrono::steady_clock;

static double ms(clk::time_point a, clk::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: step_cpp <step.mlxfn> <n> <out.ndjson> [first_token]\n");
    return 2;
  }
  const char* path = argv[1];
  int n = std::atoi(argv[2]);
  std::ofstream out(argv[3]);
  int32_t tok = argc > 4 ? std::atoi(argv[4]) : 0;

  auto t0 = clk::now();
  auto fn = mx::import_function(path);
  double load_ms = ms(t0, clk::now());

  std::vector<int32_t> ids;
  ids.reserve(n);
  double wall = 0.0, host = 0.0;  // host = eval+argmax readback slice
  for (int i = 0; i < n; i++) {
    auto a = clk::now();
    auto outs = fn({mx::array(tok, mx::int32), mx::array((int64_t)i, mx::int64)});
    auto logits = outs.at(0);
    auto nxt = mx::argmax(logits, -1);
    auto b = clk::now();
    mx::eval(nxt);              // force: includes any lazy tail work
    tok = nxt.item<int32_t>();  // sync readback
    auto c = clk::now();
    ids.push_back(tok);
    wall += ms(a, c);
    host += ms(b, c);
    out << "{\"runner\":\"cpp\",\"i\":" << i << ",\"id\":" << tok
        << ",\"wall_ms\":" << ms(a, c) << ",\"host_ms\":" << ms(b, c) << "}\n";
  }
  std::fprintf(stderr,
      "cpp: load=%.2fms n=%d wall=%.3fms/tok host=%.3fms/tok tok/s=%.1f\n",
      load_ms, n, wall / n, host / n, 1000.0 * n / wall);
  out.flush();
  return 0;
}
