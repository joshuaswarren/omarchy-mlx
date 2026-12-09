// C ABI shim: wraps mx::core::import_function so Zig/Rust can drive the
// same serialized step graph without C++ interop.
#include "mlx_step.h"
#include <mlx/mlx.h>
#include <optional>
#include <string>

namespace mx = mlx::core;

static thread_local std::string g_err;

struct mlx_step {
  std::optional<mx::ImportedFunction> fn;  // the whole compiled decode step
  // KV-cache / recurrent state arrays owned between calls, updated per step.
};

mlx_step_t* mlx_step_open(const char* path) {
  try {
    auto* s = new mlx_step;
    s->fn.emplace(mx::import_function(path));
    return s;
  } catch (const std::exception& e) {
    g_err = e.what();
    return nullptr;
  }
}

int mlx_step_token(mlx_step_t* s, int32_t token_id, int64_t pos,
                   int32_t* next_id) {
  try {
    auto tok = mx::array(token_id, mx::int32);
    auto p = mx::array(pos, mx::int64);
    auto out = (*s->fn)({tok, p});
    auto logits = out.at(0);
    auto nxt = mx::argmax(logits, -1);
    mx::eval(nxt);
    *next_id = nxt.item<int32_t>();
    // TODO(m2): thread recurrent state arrays out[i>0] back into the struct.
    return 0;
  } catch (const std::exception& e) {
    g_err = e.what();
    return -1;
  }
}

void mlx_step_close(mlx_step_t* s) { delete s; }
const char* mlx_step_err(void) { return g_err.c_str(); }
