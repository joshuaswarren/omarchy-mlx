"""Row tiles of the quantized matmul routes whose shader needs whole 16-row tiles.

An output too large for one binding is split by rows. A piece whose row count is not a multiple of 16
ends in a partial tile, and these two shaders then read activations past the end of the buffer. The
route has to decline such a split, for one matrix and for a batch that shares its weights.

This compiles the real route code, the real split and the shaders' own load address for the CPU, and
follows every row. Needs Python and a C++ compiler. No MLX build, no Vulkan, no GPU.
"""

import re

import pytest

from tests.test_prefill_decode_kernel_contracts import (
    CMAKE,
    OMARCHY,
    PRIMITIVES,
    between,
    block,
    edit,
    needs_cxx,
    run_cxx,
    wiring,
)

DEVICE_H = (OMARCHY / "device.h").read_text(encoding="utf-8")
INTEL_F16_SHADER = (OMARCHY / "shaders/qmm_intel_f16.comp").read_text(encoding="utf-8")
BF16X16_SHADER = (OMARCHY / "shaders/qmm_coopmat16_bf16.comp").read_text(encoding="utf-8")
INTEL_BF16_BIG_SHADER = (OMARCHY / "shaders/qmm_intel_bf16_big.comp").read_text(encoding="utf-8")
COOPMAT_SHADER = (OMARCHY / "shaders/qmm_coopmat.comp").read_text(encoding="utf-8")

ROUTES = ("intel_f16", "bf16x16")
N, K = 32, 64
ROW_BYTES = N * 2
# (batch, weights per batch, rows per matrix, rows that fit one binding)
CASES = [
    (batch, per_batch, m, fit)
    for batch, per_batch in ((1, 0), (2, 0), (3, 0), (5, 0), (3, 1))
    for m in (16, 32, 64, 80, 160)
    for fit in (16, 24, 40, 64, 75, 100, 2**24)
]

PROBE = """
#include <algorithm>
#include <cstdio>
#include <span>
#include <string>
#include <vector>
#include "mlx/backend/omarchy/qmm_out_rows.h"
using uint = uint32_t;
constexpr uint32_t VK_DRIVER_ID_INTEL_OPEN_SOURCE_MESA = 6;
enum Dtype { float16, bfloat16 };
struct Matrix {
  int rows;
  int ndim() const { return 2; }
  int shape(int) const { return rows; }
};
struct array {
  Dtype type;
  Dtype dtype() const { return type; }
  size_t itemsize() const { return 2; }
};
namespace omarchy {
using namespace mlx::core::omarchy;
constexpr uint32_t kMaxComputeGroupCountX = 65535;
struct ComputeBinding { int buffer; uint64_t offset, range; const void* owner; };
struct ComputeParams {
  uint32_t count, output_size, lhs_offset, output_offset, matrix_m, matrix_n, matrix_k;
  uint32_t shape[4];
};
enum class CoopmatType { BFloat16, Float16, Float32 };
enum class CoopmatScope { Subgroup };
struct CoopmatShape {
  uint32_t m, n, k;
  CoopmatType a, b, c, result;
  CoopmatScope scope;
  bool saturating;
};
struct CapabilityReport {
  uint64_t min_storage_buffer_offset_alignment, max_storage_buffer_range;
  uint32_t vendor_id = 0x8086, device_id = 0xe211, driver_id = VK_DRIVER_ID_INTEL_OPEN_SOURCE_MESA;
  uint32_t subgroup_size = 32, max_compute_shared_memory_size = 32768;
  bool subgroup_size_64_admitted = true, cooperative_matrix_bf16 = true;
  uint32_t subgroup_size_32_admitted_max_wg = 0;
  std::vector<CoopmatShape> cooperative_matrix_shapes;
  std::string device_name;
};
enum class ComputeKernel { QmmPrefillIntelF16, QmmPrefillIntelF16M32, QmmPrefillCoopmatBF16x16 };
struct Device {
  CapabilityReport caps;
  const CapabilityReport& capabilities() const { return caps; }
  const CapabilityReport& hardware_capabilities() const { return caps; }
};
struct Fired { ComputeKernel kernel; ComputeBinding out; ComputeParams params; uint32_t groups_y; };
struct CommandEncoder {
  Device dev;
  std::vector<Fired> fired;
  Device& device() { return dev; }
  void dispatch_compute(ComputeKernel kernel, std::span<const ComputeBinding> bindings,
      const ComputeParams& params, uint32_t, uint32_t y, uint32_t) {
    fired.push_back({kernel, bindings.back(), params, y});
  }
};
inline bool cooperative_matrix_advertises(const std::vector<CoopmatShape>&, const CoopmatShape&) { return true; }
inline CoopmatShape qmm_prefill_coopmat16_bf16_shape() { return {}; }
inline CoopmatShape qmm_prefill_coopmat_shape_f16x16() { return {}; }
inline bool qmm_intel_default_part(const std::string&) { return true; }
inline const char* env_str(const char*) { return nullptr; }
namespace capsim {
template <typename... Args> void require_backed(Args&&...) {}
}
@TILE_ROWS@
}
@SPLIT@
const bool rb_enabled = true, coopmat_disabled = false, coopmat_reachable = false, q4_g64_transpose = true;
void intel_f16(omarchy::CommandEncoder& encoder, const array& out, const Matrix& x,
    const std::vector<omarchy::ComputeBinding>& bindings, const omarchy::ComputeParams& params) {
  const auto& coopmat_caps = encoder.device().capabilities();
  @INTEL_F16@
}
void bf16x16(omarchy::CommandEncoder& encoder, const array& out, const Matrix& x,
    const std::vector<omarchy::ComputeBinding>& bindings, const omarchy::ComputeParams& params) {
  @BF16X16@
}
uint min(uint a, uint b) { return a < b ? a : b; }
// First x row, inside the piece, that one 8 or 16-row block of a tile loads.
uint load_row_f16(const omarchy::ComputeParams& params, uint row_base, uint g_sub_rb) {
  const uint MAT_M = 8u;
  @LOAD_F16@
  return row;
}
uint load_row_bf16x16(const omarchy::ComputeParams& params, uint row_base) {
  @LOAD_BF16X16@
  return row;
}
int main() {
  const uint32_t cases[][4] = {@CASES@};
  for (const bool f16 : {true, false}) {
    for (const auto& [batch, own, m, fit] : cases) {
      const uint32_t n = @N@, k = @K@, rows = batch * m;
      omarchy::CommandEncoder encoder{{{16, uint64_t(fit) * n * 2}}, {}};
      const omarchy::ComputeParams params{rows * n, rows * n, 0, 0, m, n, k, {batch, own, own, 0}};
      const std::vector<omarchy::ComputeBinding> bindings{{0, 0, uint64_t(rows) * n * 2, nullptr}};
      (f16 ? intel_f16 : bf16x16)(encoder, array{f16 ? float16 : bfloat16}, Matrix{int(m)}, bindings, params);
      std::vector<int> writes(rows, 0);
      int past_end = 0;
      for (const auto& [kernel, out, p, groups] : encoder.fired) {
        const uint tile = kernel == omarchy::ComputeKernel::QmmPrefillIntelF16M32 ? 32u : 16u;
        const uint lanes = f16 ? 8u : 16u;
        const uint tiles = (p.matrix_m + tile - 1u) / tile;
        for (uint b = 0; b < p.shape[0]; ++b) {
          const uint x0 = p.lhs_offset / k + b * p.matrix_m;
          const uint y0 = uint(out.offset / (n * 2)) + p.output_offset / n + b * p.matrix_m;
          // The shaders walk the tiles in strides of the group count. No groups, no tiles.
          for (uint group = 0; group < groups; ++group) {
            for (uint t = group; t < tiles; t += groups) {
              for (uint block = 0; block < tile / lanes; ++block) {
                const uint row = tile == 32u ? t * tile + block * lanes
                    : f16 ? load_row_f16(p, t * tile, block) : load_row_bf16x16(p, t * tile);
                past_end = std::max(past_end, int(x0 + row + lanes) - int(rows));
              }
              for (uint r = t * tile; r < min((t + 1u) * tile, p.matrix_m); ++r) {
                ++writes.at(y0 + r);
              }
            }
          }
        }
      }
      const int taken = !encoder.fired.empty();
      int not_once = 0;
      for (int w : writes) not_once += taken && w != 1;
      std::printf("%d %d %d %d\\n", taken, int(encoder.fired.size()), not_once, past_end);
    }
  }
}
"""


def replay(tmp_path, primitives):
    """Per route and case: (route taken, pieces, rows not written once, x rows read past the end)."""
    bf16 = block(
        primitives,
        "    if (rb_enabled && out.dtype() == bfloat16 &&\n        !coopmat_disabled && q4_g64_transpose &&\n"
        '        x.ndim() >= 2 && x.shape(-2) > 1 &&\n        omarchy::env_str("MLX_OMARCHY_NO_COOPMAT16")',
    )
    # The fp16-operand arm in the same block serves any row count: see the last test.
    bf16 = bf16.replace(block(bf16, "      if (coopmat16_f16x_reachable &&"), "")
    source = PROBE
    for name, text in {
        "@TILE_ROWS@": block(DEVICE_H, "inline uint32_t qmm_intel_f16_tile_rows("),
        "@SPLIT@": between(
            primitives, "inline omarchy::ComputeParams qmm_pack_batch_rows(", "template <typename Fire>"
        )
        + block(primitives, "\nvoid dispatch_qmm_out_rows("),
        "@INTEL_F16@": block(
            primitives,
            "    if (rb_enabled && out.dtype() == float16 &&\n        omarchy::qmm_intel_default_part(",
        ),
        "@BF16X16@": bf16,
        "@LOAD_F16@": between(
            INTEL_F16_SHADER, "uint row = row_base + g_sub_rb * MAT_M;", "row = min(row, params.matrix_m - 1u);"
        ),
        "@LOAD_BF16X16@": between(BF16X16_SHADER, "uint row = min(row_base,", ";"),
        "@CASES@": ", ".join("{" + ", ".join(f"{v}u" for v in case) + "}" for case in CASES),
        "@N@": str(N),
        "@K@": str(K),
    }.items():
        source = source.replace(name, text)
    lines = [tuple(map(int, line.split())) for line in run_cxx(tmp_path, source).splitlines()]
    assert len(lines) == len(ROUTES) * len(CASES)
    return {(route, case): lines[i * len(CASES) + j] for i, route in enumerate(ROUTES) for j, case in enumerate(CASES)}


def splits_mid_tile(case):
    batch, per_batch, m, fit = case
    return not per_batch and batch * m > fit and fit % 16 != 0


@needs_cxx
def test_whole_tile_routes_take_only_whole_tiles(tmp_path):
    seen = replay(tmp_path, PRIMITIVES)
    for (route, case), (taken, _, not_once, past_end) in seen.items():
        assert (not_once, past_end) == (0, 0), f"{route} {case}: {not_once} rows not written once, {past_end} past the end"
        # The route is declined for a split inside a tile, and for nothing else.
        assert bool(taken) == (not splits_mid_tile(case)), f"{route} {case}"
    # A batch with shared weights must really be split by some of the accepted cases.
    assert any(taken and pieces > 1 and case[0] > 1 for (_, case), (taken, pieces, _, _) in seen.items())


@needs_cxx
@pytest.mark.parametrize("round_down", [False, True])
def test_check_sees_a_batch_let_through(tmp_path, round_down):
    guard = "          (rows_per == 0u || (rows_per % 16u) == 0u) &&\n"
    assert PRIMITIVES.count(guard) == len(ROUTES)
    broken = edit(PRIMITIVES, guard, guard.replace("(rows_per == 0u", "(params.shape[0] > 1u || rows_per == 0u"))
    if round_down:
        broken = edit(broken, "std::min((cp.matrix_m + tile_rows - 1u) / tile_rows,", "std::min(cp.matrix_m / tile_rows,")
    seen = replay(tmp_path, broken)
    wrong = {key for key, (_, _, not_once, past_end) in seen.items() if not_once or past_end}
    assert {route for route, _ in wrong} == set(ROUTES)
    assert all(case[0] > 1 and splits_mid_tile(case) for _, case in wrong)
    # Rounded down, a last piece of fewer than 16 rows gets no workgroup and is never written.
    unwritten = {route for (route, _), (_, _, not_once, _) in seen.items() if not_once}
    assert unwritten == ({"intel_f16"} if round_down else set())


def test_shader_tiles_are_the_ones_replayed():
    assert re.search(r"const uint MAT_M = 8u;", INTEL_F16_SHADER)
    assert re.search(r"const uint MAT_M = 16u;", BF16X16_SHADER)
    assert re.search(r"const uint TILE_M = 16u;", BF16X16_SHADER)
    for shader in (INTEL_F16_SHADER, BF16X16_SHADER):
        assert "tile_row += gl_NumWorkGroups.y" in shader
        assert "uint m_tiles = (params.matrix_m + TILE_M - 1u) / TILE_M;" in shader
        assert "if (out_row < params.matrix_m && out_col < params.matrix_n)" in shader


def test_routes_that_split_a_batch_anywhere_bound_every_activation_row():
    """Two routes still take a batch split inside a tile. Their shaders must check each row they load."""
    bypass = "(params.shape[0] > 1u || rows_per == 0u ||"
    intel_bf16 = between(PRIMITIVES, "const bool intel_reachable =", ";")
    fp16_operand = between(PRIMITIVES, "const bool coopmat16_f16x_reachable =", ";")
    assert bypass in intel_bf16 and bypass in fp16_operand
    assert PRIMITIVES.count(bypass) == 2, "another route takes a batch split inside a tile: check its shader too"

    # Intel bf16, ragged pieces: the row is clamped to the last one.
    assert "uint a_row = min(row_base + lid / 8u + i * (LANES / 8u), params.matrix_m - 1u);" in INTEL_BF16_BIG_SHADER
    # fp16 operands: a row past the last one is staged as zero. That is the X_BF16 path, so every build needs the flag.
    staged = between(COOPMAT_SHADER, "x_words[j] = row < params.matrix_m", ";")
    assert re.fullmatch(r"x_words\[j\] = row < params\.matrix_m\s*\? input_x\.values\[.*\]\s*: 0u;", staged, re.S)
    assert COOPMAT_SHADER.count("x_words[j] =") == 1
    builds = {
        name: args.split()
        for name, args in wiring.parse_shader_targets(CMAKE).items()
        if name.startswith("qmm_coopmat_c16_")
    }
    assert builds
    for name, (source, *flags) in builds.items():
        assert source.endswith("shaders/qmm_coopmat.comp"), name
        assert {"-DX_BF16=1", "-DCMAT16=1"} <= set(flags), name
