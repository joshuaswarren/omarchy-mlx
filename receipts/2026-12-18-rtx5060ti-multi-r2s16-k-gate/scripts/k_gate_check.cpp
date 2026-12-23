// Standalone driver for the width-scoped R2S16 gate. Compiles against the real device.h plus the mlx headers shipped in
// the wheel; no GPU and no mlx build. The same checks live in overlay/tests/omarchy/test_capability_simulation.cpp
// ("capsim rtx 5060 ti multi r2s16 width gate"). Exit 0 when every check holds.
#include <cstdio>
#include <cstdlib>
#include <string>

#include "mlx/backend/omarchy/device.h"

using namespace mlx::core::omarchy;

static int fails = 0;
static int checks = 0;
#define CHECK(c)                                                  \
  do {                                                            \
    ++checks;                                                     \
    if (!(c)) {                                                   \
      std::printf("FAIL line %d: %s\n", __LINE__, #c);            \
      ++fails;                                                    \
    }                                                             \
  } while (0)

int main() {
  const std::string nv = "NVIDIA GeForce RTX 5060 Ti";
  const std::string nv_other = "NVIDIA GeForce RTX 4090";
  const std::string g14c = "Apple M2 Max (G14C B1)";
  const std::string g13c = "Apple M1 Max (G13C C0)";
  const std::string g15g = "Apple M2 (G15G)";
  const std::string rdna4 = "AMD Radeon RX 9070 (RADV GFX1201)";
  unsetenv("MLX_OMARCHY_MULTI_R2S16");

  // Measured: the generic R2S8W2 3w tile beats R2S16 at hidden width 2048 (Qwen3.5-2B) and 2560 (Qwen3-4B).
  CHECK(!qmm_g14c_multi_r2s16_default_part(nv, 2048u));
  CHECK(!qmm_g14c_multi_r2s16_default_part(nv, 2560u));
  // Measured: R2S16 beats it at 4096 (Qwen3.8-9B). Unmeasured widths and an unknown width keep today's default.
  CHECK(qmm_g14c_multi_r2s16_default_part(nv, 4096u));
  CHECK(qmm_g14c_multi_r2s16_default_part(nv, 3072u));
  CHECK(qmm_g14c_multi_r2s16_default_part(nv, 1024u));
  CHECK(qmm_g14c_multi_r2s16_default_part(nv, 0u));
  CHECK(qmm_g14c_multi_r2s16_default_part(nv));
  // The one-argument form is unchanged for every part.
  CHECK(qmm_g14c_multi_r2s16_default_part(g14c));
  CHECK(qmm_g14c_multi_r2s16_default_part(g13c));
  CHECK(qmm_g14c_multi_r2s16_default_part(rdna4));
  CHECK(!qmm_g14c_multi_r2s16_default_part(g15g));
  CHECK(!qmm_g14c_multi_r2s16_default_part(nv_other));
  // Other parts ignore the width: nothing outside the 5060 Ti changes.
  CHECK(qmm_g14c_multi_r2s16_default_part(g14c, 2560u));
  CHECK(qmm_g14c_multi_r2s16_default_part(g14c, 2048u));
  CHECK(qmm_g14c_multi_r2s16_default_part(g13c, 2560u));
  CHECK(qmm_g14c_multi_r2s16_default_part(rdna4, 2560u));
  CHECK(!qmm_g14c_multi_r2s16_default_part(g15g, 4096u));
  CHECK(!qmm_g14c_multi_r2s16_default_part(nv_other, 4096u));
  CHECK(!qmm_g14c_multi_r2s16_default_part(nv_other, 2560u));

  // The environment override wins over the width rule in both directions, on every part.
  setenv("MLX_OMARCHY_MULTI_R2S16", "1", 1);
  CHECK(qmm_g14c_multi_r2s16_default_part(nv, 2560u));
  CHECK(qmm_g14c_multi_r2s16_default_part(nv, 2048u));
  CHECK(qmm_g14c_multi_r2s16_default_part(nv_other, 2560u));
  setenv("MLX_OMARCHY_MULTI_R2S16", "0", 1);
  CHECK(!qmm_g14c_multi_r2s16_default_part(nv, 4096u));
  CHECK(!qmm_g14c_multi_r2s16_default_part(nv, 0u));
  CHECK(!qmm_g14c_multi_r2s16_default_part(g14c, 2560u));
  setenv("MLX_OMARCHY_MULTI_R2S16", "", 1);
  CHECK(!qmm_g14c_multi_r2s16_default_part(nv, 4096u));
  unsetenv("MLX_OMARCHY_MULTI_R2S16");

  std::printf("k_gate_check: %d checks, %d failed\n", checks, fails);
  return fails == 0 ? 0 : 1;
}
