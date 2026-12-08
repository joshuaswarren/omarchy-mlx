// SPDX-License-Identifier: MIT

// Pure selection test for sg8_swiglu_enabled() (qmm_prefill_select.h): the
// G14C ragged default band rows [1023, 4096] except 4095 on the Qwen3-4B FFN
// shape (n 9728, k 2560), env override semantics, and M1 preservation.
// Review of #1968.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"

#include <cstdlib>
#include <string>

#include "mlx/backend/omarchy/compute.h"
#include "mlx/backend/omarchy/qmm_prefill_select.h"

using mlx::core::omarchy::kSg8SwigluFlag;
using mlx::core::omarchy::kSg8SwigluM1;
using mlx::core::omarchy::kSg8SwigluM2Max;
using mlx::core::omarchy::sg8_swiglu_enabled;

namespace {

struct FlagGuard {
  FlagGuard() { unsetenv(kSg8SwigluFlag); }
  ~FlagGuard() { unsetenv(kSg8SwigluFlag); }
};

constexpr char kOtherPart[] = "Apple M1 Max (G13C C0)";

} // namespace

TEST_CASE("sg8_swiglu_enabled: G14C default band boundaries") {
  FlagGuard g;
  // Below the band: the 1K-prompt M is 1023 (prompt_len - 1), the lower bound.
  CHECK_FALSE(sg8_swiglu_enabled(kSg8SwigluM2Max, 1022, 9728, 2560));
  CHECK(sg8_swiglu_enabled(kSg8SwigluM2Max, 1023, 9728, 2560));
  CHECK(sg8_swiglu_enabled(kSg8SwigluM2Max, 1024, 9728, 2560));
  CHECK(sg8_swiglu_enabled(kSg8SwigluM2Max, 2047, 9728, 2560));
  // Ragged 4095 stays opt-in (one ABBA pair regressed); 4096 stays default-on.
  CHECK_FALSE(sg8_swiglu_enabled(kSg8SwigluM2Max, 4095, 9728, 2560));
  CHECK(sg8_swiglu_enabled(kSg8SwigluM2Max, 4096, 9728, 2560));
  // Above the measured band rows stay opt-in.
  CHECK_FALSE(sg8_swiglu_enabled(kSg8SwigluM2Max, 4097, 9728, 2560));
  CHECK_FALSE(sg8_swiglu_enabled(kSg8SwigluM2Max, 8192, 9728, 2560));
  // Wrong shape stays opt-in even inside the row band.
  CHECK_FALSE(sg8_swiglu_enabled(kSg8SwigluM2Max, 2048, 2560, 9728));
  CHECK_FALSE(sg8_swiglu_enabled(kSg8SwigluM2Max, 2048, 9728, 9728));
  // Below the tile floor is ineligible even inside the band shape.
  CHECK_FALSE(sg8_swiglu_enabled(kSg8SwigluM2Max, 127, 9728, 2560));
}

TEST_CASE("sg8_swiglu_enabled: env override semantics on G14C") {
  // =1 admits any eligible rows/shape; =0 (or other values) turns it off.
  setenv(kSg8SwigluFlag, "1", 1);
  CHECK(sg8_swiglu_enabled(kSg8SwigluM2Max, 128, 9728, 2560));
  CHECK(sg8_swiglu_enabled(kSg8SwigluM2Max, 4095, 9728, 2560));
  CHECK(sg8_swiglu_enabled(kSg8SwigluM2Max, 4097, 9728, 2560));
  CHECK(sg8_swiglu_enabled(kSg8SwigluM2Max, 256, 128, 256));
  // Ineligible shapes stay off even with =1.
  CHECK_FALSE(sg8_swiglu_enabled(kSg8SwigluM2Max, 127, 9728, 2560));
  CHECK_FALSE(sg8_swiglu_enabled(kSg8SwigluM2Max, 256, 97, 256));
  CHECK_FALSE(sg8_swiglu_enabled(kSg8SwigluM2Max, 256, 128, 96));
  setenv(kSg8SwigluFlag, "0", 1);
  CHECK_FALSE(sg8_swiglu_enabled(kSg8SwigluM2Max, 1023, 9728, 2560));
  CHECK_FALSE(sg8_swiglu_enabled(kSg8SwigluM2Max, 2048, 9728, 2560));
  setenv(kSg8SwigluFlag, "yes", 1);
  CHECK_FALSE(sg8_swiglu_enabled(kSg8SwigluM2Max, 2048, 9728, 2560));
}

TEST_CASE("sg8_swiglu_enabled: M1 default-on preserved at every eligible shape") {
  FlagGuard g;
  CHECK(sg8_swiglu_enabled(kSg8SwigluM1, 128, 128, 256));
  CHECK(sg8_swiglu_enabled(kSg8SwigluM1, 1023, 9728, 2560));
  CHECK(sg8_swiglu_enabled(kSg8SwigluM1, 4095, 9728, 2560));
  CHECK(sg8_swiglu_enabled(kSg8SwigluM1, 8192, 4096, 4096));
  // The M1 default respects the env override too.
  setenv(kSg8SwigluFlag, "0", 1);
  CHECK_FALSE(sg8_swiglu_enabled(kSg8SwigluM1, 2048, 9728, 2560));
}

TEST_CASE("sg8_swiglu_enabled: unlisted parts keep the fold off") {
  FlagGuard g;
  CHECK_FALSE(sg8_swiglu_enabled(kOtherPart, 2048, 9728, 2560));
  setenv(kSg8SwigluFlag, "1", 1);
  CHECK_FALSE(sg8_swiglu_enabled(kOtherPart, 2048, 9728, 2560));
}
