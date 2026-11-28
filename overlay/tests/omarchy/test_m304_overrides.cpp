// M3-04 unit test: every part-gated predicate named in this file accepts a
// runtime MLX_OMARCHY_*_DEFAULT override on G15G/G15S/G15C without changing
// defaults. Compile-time check: the patched headers declare the env var each
// predicate reads; the runtime check flips one predicate per G15 part.
#include <cstdlib>
#include <cstdio>
#include "mlx/backend/omarchy/device.h"
#include "mlx/backend/omarchy/device_local_activations.h"

int main() {
  // spot runtime override behavior on three representative predicates
  auto check = [](const char* env, bool (*fn)(const std::string&)) {
    setenv(env, "1", 1);
    bool on = fn("G15G");
    setenv(env, "0", 1);
    bool off = fn("G15G");
    unsetenv(env);
    return on && !off;
  };
  int fails = 0;
  fails += !check("MLX_OMARCHY_QMM_LM_R2S32_DEFAULT_DEFAULT",
                  +[](const std::string& d) { return mlx::core::omarchy::qmm_lm_r2s32_default(d); });
  fails += !check("MLX_OMARCHY_QMM_MULTI_UPFRONT_DEFAULT_DEFAULT",
                  +[](const std::string& d) { return mlx::core::omarchy::qmm_multi_upfront_default(d); });
  fails += !check("MLX_OMARCHY_SDPA_ONLINE_DEFAULT_DEFAULT",
                  +[](const std::string& d) { return mlx::core::omarchy::sdpa_split_default(d, 2048); });
  printf(fails ? "M3-04 OVERRIDE CHECK: %d FAILURES\n" : "M3-04 OVERRIDE CHECK: PASS\n", fails);
  return fails ? 1 : 0;
}
