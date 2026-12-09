// C ABI shim: wraps mx::core::import_function so Zig/Rust can drive the
// same serialized step graph without C++ interop.
#include "mlx_step.h"
#include <mlx/mlx.h>
#include <fstream>
#include <optional>
#include <string>
#include <vector>

namespace mx = mlx::core;

static thread_local std::string g_err;

struct mlx_step {
  std::optional<mx::ImportedFunction> step;
  std::vector<mx::array> state;  // recurrent state arrays, updated per token
  std::optional<mx::array> logits;
  int32_t next = -1;
  int32_t pos = 0;
  bool seeded = false;
};

mlx_step_t* mlx_step_open(const char* prefill_path, const char* step_path,
                          const char* prompt_ids_path) {
  try {
    std::vector<int> ids;
    { std::ifstream f(prompt_ids_path); int x; while (f >> x) ids.push_back(x); }
    if (ids.empty()) { g_err = "empty prompt"; return nullptr; }
    auto* s = new mlx_step;
    auto prefill = mx::import_function(prefill_path);
    s->step.emplace(mx::import_function(step_path));
    s->pos = (int32_t)ids.size();
    auto out = prefill({mx::array(ids.data(), {1, (int)ids.size()}, mx::int32)});
    s->logits.emplace(out.at(0));
    s->state.assign(out.begin() + 1, out.end());
    std::vector<mx::array> ev(s->state);
    ev.push_back(*s->logits);
    mx::eval(std::move(ev));
    s->seeded = true;
    return s;
  } catch (const std::exception& e) {
    g_err = e.what();
    return nullptr;
  }
}

int mlx_step_token(mlx_step_t* s, int32_t* next_id) {
  try {
    if (!s->seeded) {
      g_err = "not seeded";
      return -1;
    }
    // first token comes from prefill logits; then step on the last token
    if (s->next >= 0) {
      mx::Args args;
      args.push_back(mx::array(s->next, mx::int32));
      args.push_back(mx::array(s->pos, mx::int32));
      args.insert(args.end(), s->state.begin(), s->state.end());
      auto outs = (*s->step)(args);
      s->pos++;
      s->logits.emplace(outs.at(0));
      s->state.assign(outs.begin() + 1, outs.end());
    }
    auto nxt = mx::argmax(*s->logits, -1);
    mx::eval(nxt);
    s->next = nxt.item<int32_t>();
    *next_id = s->next;
    return 0;
  } catch (const std::exception& e) {
    g_err = e.what();
    return -1;
  }
}

void mlx_step_close(mlx_step_t* s) { delete s; }
const char* mlx_step_err(void) { return g_err.c_str(); }
