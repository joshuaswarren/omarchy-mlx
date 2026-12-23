// Standalone run of the policy checks that go into test_runtime.cpp, against the real device.h.
#include <cstdio>
#include <cstdlib>
#include <string>

#include "gather_tile_policy.h"

namespace omarchy = mlx::core::omarchy;
static int failures = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++failures; } } while (0)

int main() {
  unsetenv("MLX_OMARCHY_NORM_APPLE_ALL_ROWS");
  // G18G (Apple M6): the 4096-wide Apple norm keeps its row-reduction order at every row count, so a 256-row prefill chunk
  // reduces like a 64-row chunk and like decode. Only the measured width is admitted.
  CHECK(omarchy::norm_apple_all_rows_part("Apple M6 (G18G B1)", 4096u));
  CHECK(omarchy::norm_apple_all_rows_part("Apple M6 (G18G B1)", 2560u));  // Qwen3-4B: measured, same cause as 4096
  CHECK(omarchy::norm_apple_all_rows_part("Apple M6 (G18G B1)", 2048u));  // Qwen3.8-2B: measured, same cause as 4096 and 2560
  CHECK(!omarchy::norm_apple_all_rows_part("Apple M6 (G18G B1)", 5120u));
  CHECK(!omarchy::norm_apple_all_rows_part("Apple M6 (G18G B1)", 256u));
  CHECK(!omarchy::norm_apple_all_rows_part("Apple M5 Max (G17C B1)", 4096u));
  CHECK(!omarchy::norm_apple_all_rows_part("Apple M5 Max (G17C B1)", 2560u));
  CHECK(!omarchy::norm_apple_all_rows_part("Apple M5 Max (G17C B1)", 2048u));
  CHECK(!omarchy::norm_apple_all_rows_part("Apple M1 Max (G13C C0)", 2048u));
  CHECK(!omarchy::norm_apple_all_rows_part("Apple M6 Pro (G18P B1)", 2048u));
  CHECK(!omarchy::norm_apple_all_rows_part("Apple M1 Max (G13C C0)", 4096u));
  CHECK(!omarchy::norm_apple_all_rows_part("Apple M6 Pro (G18P B1)", 4096u));
  // The env pin overrides on any part and any width: 1 on, 0 off.
  setenv("MLX_OMARCHY_NORM_APPLE_ALL_ROWS", "1", 1);
  CHECK(omarchy::norm_apple_all_rows_part("Apple M2 Max (G14C)", 4096u));
  CHECK(omarchy::norm_apple_all_rows_part("Apple M2 Max (G14C)", 2560u));
  CHECK(omarchy::norm_apple_all_rows_part("Apple M2 Max (G14C)", 5120u));  // the pin is width-blind; the shape predicate refuses 5120
  setenv("MLX_OMARCHY_NORM_APPLE_ALL_ROWS", "0", 1);
  CHECK(!omarchy::norm_apple_all_rows_part("Apple M6 (G18G B1)", 4096u));
  setenv("MLX_OMARCHY_NORM_APPLE_ALL_ROWS", "", 1);
  CHECK(omarchy::norm_apple_all_rows_part("Apple M6 (G18G B1)", 4096u));  // empty is unset
  // The shape predicate: at 4096 wide the default stops at 64 rows, the all-rows rule lifts that cap.
  unsetenv("MLX_OMARCHY_NORM_APPLE_ALL_ROWS");
  CHECK(omarchy::norm_apple_shape_selected(4096u, 64u, false));
  CHECK(!omarchy::norm_apple_shape_selected(4096u, 65u, false));
  CHECK(omarchy::norm_apple_shape_selected(4096u, 2048u, true));
  CHECK(omarchy::norm_apple_shape_selected(2048u, 64u, false));
  CHECK(!omarchy::norm_apple_shape_selected(2048u, 65u, false));
  CHECK(omarchy::norm_apple_shape_selected(2048u, 256u, true));
  CHECK(omarchy::norm_apple_shape_selected(256u, 100000u, false));    // narrow widths never had the cap
  CHECK(!omarchy::norm_apple_shape_selected(5120u, 8u, true));         // unlisted widths are not served at all
  CHECK(!omarchy::norm_apple_shape_selected(128u, 8u, true));
  std::printf(failures ? "%d FAILED\n" : "all norm policy checks passed\n", failures);
  return failures != 0;
}
