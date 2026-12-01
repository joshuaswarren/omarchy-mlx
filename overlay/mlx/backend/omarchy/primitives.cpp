// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

#include <unistd.h>
#include <sys/syscall.h>
#include "mlx/backend/omarchy/unsupported.h"
#include "mlx/transforms.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string_view>
#include <initializer_list>
#include <optional>
#include <unordered_set>
#include <numeric>
#include <string>
#include <typeinfo>
#include <utility>

#include "mlx/backend/common/binary.h"
#include "mlx/backend/common/matmul.h"
#include "mlx/backend/common/slicing.h"
#include "mlx/backend/common/unary.h"
#include "mlx/backend/omarchy/allocator.h"
#include "mlx/backend/omarchy/capability_sim.h"
#include "mlx/backend/omarchy/compute.h"
#include "mlx/backend/omarchy/compiled.h"
#include "mlx/backend/omarchy/qmm_prefill_select.h"
#include "mlx/backend/omarchy/device.h"
#include "mlx/backend/omarchy/device_local_activations.h"
#include "mlx/backend/omarchy/encoder.h"
#include "mlx/backend/omarchy/inference_weights.h"
#include "mlx/backend/omarchy/sdpa_prefill_select.h"
// Per-operation i64/u64 elementwise blobs for the G18G packer
// fallback in dispatch_int_elementwise_to (aurora-silicon/mesa#739).
#include "elementwise_i64_g18_op0.h"
#include "elementwise_i64_g18_op1.h"
#include "elementwise_i64_g18_op2.h"
#include "elementwise_i64_g18_op3.h"
#include "elementwise_i64_g18_op4.h"
#include "elementwise_i64_g18_op5.h"
#include "elementwise_i64_g18_op6.h"
#include "elementwise_i64_g18_op7.h"
#include "elementwise_i64_g18_op8.h"
#include "elementwise_i64_g18_op9.h"
#include "elementwise_i64_g18_op10.h"
#include "elementwise_i64_g18_op11.h"
#include "elementwise_i64_g18_op12.h"
#include "elementwise_i64_g18_op13.h"
#include "elementwise_i64_g18_op14.h"
#include "elementwise_i64_g18_op15.h"
#include "elementwise_i64_g18_op16.h"
#include "elementwise_i64_g18_op17.h"
#include "elementwise_i64_g18_op18.h"
#include "elementwise_u64_g18_op0.h"
#include "elementwise_u64_g18_op1.h"
#include "elementwise_u64_g18_op2.h"
#include "elementwise_u64_g18_op3.h"
#include "elementwise_u64_g18_op4.h"
#include "elementwise_u64_g18_op5.h"
#include "elementwise_u64_g18_op6.h"
#include "elementwise_u64_g18_op7.h"
#include "elementwise_u64_g18_op8.h"
#include "elementwise_u64_g18_op9.h"
#include "elementwise_u64_g18_op10.h"
#include "elementwise_u64_g18_op11.h"
#include "elementwise_u64_g18_op12.h"
#include "elementwise_u64_g18_op13.h"
#include "elementwise_u64_g18_op14.h"
#include "elementwise_u64_g18_op15.h"
#include "elementwise_u64_g18_op16.h"
#include "elementwise_u64_g18_op17.h"
#include "elementwise_u64_g18_op18.h"

#include "mlx/backend/omarchy/fused_chain.h"
#include "mlx/backend/omarchy/matmul_direct_select.h"
#include "mlx/backend/omarchy/qmm_out_rows.h"
#include "mlx/backend/omarchy/sdpa_decode_mask_layout.h"
#include "mlx/distributed/primitives.h"
#include "mlx/fast_primitives.h"
#include "mlx/backend/gpu/copy.h"
#include "mlx/backend/gpu/eval.h"
#include "mlx/backend/cpu/eval.h"
#include "mlx/primitives.h"
#include "mlx/ops.h"

#define OMARCHY_UNSUPPORTED(func)                                     \
  void func::eval_gpu(const std::vector<array>& inputs, array& out) { \
    omarchy::unsupported(#func, out);                                 \
  }

#define OMARCHY_UNSUPPORTED_MULTI(func)                                \
  void func::eval_gpu(                                                 \
      const std::vector<array>& inputs, std::vector<array>& outputs) { \
    omarchy::unsupported(#func, outputs.at(0));                        \
  }

#define OMARCHY_USE_FALLBACK(func)    \
  bool func::use_fallback(Stream s) { \
    return true;                      \
  }                                   \
  OMARCHY_UNSUPPORTED_MULTI(func)

// The RoPE fusion trig envelope gate; defined beside RoPE::eval_gpu.
// Declared at file scope: a qualified namespace definition inside
// mlx::core::omarchy would open mlx::core::omarchy::mlx::... and poison
// every later mlx::core::fast:: qualified lookup in this namespace.
namespace mlx::core::fast {
void rope_trig_gate(
    const std::string& name,
    const array& in,
    const array& offset,
    const array* freqs,
    int dims,
    float base,
    float scale,
    const array& out);
} // namespace mlx::core::fast

namespace mlx::core {

namespace {

// Width/rows dispatch guard for the Apple row reduction, measured on a 16-inch M1 Max
// (G13C, paired interleaved same-binary A/B, notebook lane NormApple3):
// - width 128 loses 13-31% on the gated/scaled kernels and ~9% on the GDN
//   decode epilogue, so 128 stays on the deployed kernels — except at the
//   fused rope+norm dispatch, which has its own part gate
//   (apple_norm_128_allowed / norm_apple_128_default_part);
// - widths 256 and 2048 win at decode row counts (direct rms_norm up to
//   -43%, fused rope+norm at the model's 8x256 q/k shape -20%);
// - width 2048 loses from 128 rows up (rms_norm 1.00x at 128, 1.34x at 256,
//   gated 1.20x at 128, 1.91x at 256, 2.06x at 512) while winning below
//   (0.58-0.87x through 64 rows), so 2048 keeps the Apple reduction only
//   at <= 64 rows;
// - width 2560 (Qwen3-4B hidden size, decode rms_norm 19.4 -> 10.3 us per op
//   in a bf16 microbench) wins on G13C with the same 64-row cutoff copied from
//   2048. It is on by default on G13C and on G14C (a 14-inch M2 Max: Qwen3-4B
//   decode at 519 tokens, 14.37 -> 13.94 ms/token, 3 paired ABBA blocks, ids
//   identical); every other chip, G13G included, keeps the deployed kernel
//   until its paired A/B lands;
//   MLX_OMARCHY_NORM_APPLE_2560=1 forces it on and =0 forces it off on any chip.
// Every norm selection (direct, scaled, gated, fused rope+norm, GDN
// epilogue) shares this one predicate, so the fused kernel and the
// composed fallback chain always pick the same row-reduction order and
// stay bit-identical at every shape — apart from the 128-wide fused
// rope+norm carve-out above, where the fused subgroup order is measured
// against the composed tree by the bit checks instead.
bool apple_norm_shape_selected(size_t row_length, size_t rows) {
  if (row_length != 256u && row_length != 2048u && row_length != 2560u &&
      row_length != 4096u) {
    return false;
  }
  return row_length < 2048u || rows <= 64u;
}

// Decode Qmm column geometry (MLX_OMARCHY_QMM_GEOM=<rows>x<slots>, read
// once): the bf16 subgroup Q4 word and multi kernels run <rows> columns per
// slot and <slots> 32-lane slots per workgroup. Every default-eligible
// geometry (2x4, 2x4w2, 2x8w2, 2x16, 2x16w2) keeps the same strided per-lane
// chain, so outputs are bit-identical to 2x4; only the columns and threads per
// workgroup change. Unset: 2x8w2 on G13G, G13C and G14C and on non-BMG
// discrete GPUs that meet the capability probe (DEC-18), 2x16w2 on BMG, 2x16
// on other parts that pass the 512-thread probe, and 2x4 elsewhere.
// Experimental overrides 2x16kcont and 2x16kcs16 are NOT bit-identical to 2x4
// at K >= 1024 (per-lane FP32 reassociation -> +/-1 bf16 ULP) and are excluded
// from every default path.
// The accepted overrides are 2x4, 2x4w2, 2x8w2, 1x8w2 (DEC-04 screen,
// word path only, matrix_n <= 2560), 2x16, 2x16w2, 2x16kcont, and
// 2x16kcs16.
struct QmmGeometry {
  uint32_t columns;
  omarchy::ComputeKernel word;
  omarchy::ComputeKernel multi;
  const char* name;
  bool word_w2{false};
  bool dedicated_swiglu{false};
  uint32_t swiglu_columns{0u};
  omarchy::ComputeKernel swiglu{omarchy::ComputeKernel::Count};
  uint32_t resnorm_columns{32u};
  omarchy::ComputeKernel resnorm{omarchy::ComputeKernel::QmmVecQ4ResNormBF16};
  uint32_t outgate_resnorm_columns{16u};
  omarchy::ComputeKernel outgate_resnorm{
      omarchy::ComputeKernel::QmmVecQ4OutgateResNormBF16};
  // Split-width geometries (1x8w2): the multi kernel keeps its own
  // columns-per-workgroup when it differs from the word path.
  uint32_t multi_columns{0u};
  // word_n_max != 0 scopes the word kernel to matrix_n <= word_n_max;
  // wider n falls back to word_wide at wide_columns.
  uint32_t word_n_max{0u};
  omarchy::ComputeKernel word_wide{omarchy::ComputeKernel::Count};
  uint32_t wide_columns{0u};
};
const QmmGeometry& qmm_geometry() {
  static const QmmGeometry geometry = [] {
    using K = omarchy::ComputeKernel;
    auto make_2x8w2 = [] {
      return QmmGeometry{
          16u,
          K::QmmVecQ4WordSubgroupBF16R2S8W2,
          K::QmmVecQ4MultiSubgroupBF16R2S8W2,
          "2x8w2",
          true,
          true,
          16u,
          K::QmmVecQ4SwigluBF16R2S8W2,
          16u,
          K::QmmVecQ4ResNormBF16R2S8W2,
          16u,
          K::QmmVecQ4OutgateResNormBF16R2S8W2};
    };
    const char* env = omarchy::env_str("MLX_OMARCHY_QMM_GEOM");
    const std::string v = env == nullptr ? std::string() : std::string(env);
    if (v.empty()) {
      const auto& dev = omarchy::device();
      const auto& caps = dev.capabilities();
      const omarchy::QmmWideCaps wide_caps{
          caps.subgroup_size,
          caps.subgroup_operations,
          caps.max_compute_work_group_invocations,
          caps.max_compute_work_group_size[0],
          caps.subgroup_size_32_wide_admitted,
          caps.subgroup_size_32_admitted_max_wg};
      const std::string_view chosen = omarchy::select_default_qmm_geometry_name(
          caps.device_name,
          dev.physical_type(),
          wide_caps,
          omarchy::device_local_activations_enabled());
      if (chosen == "2x8w2") {
        return make_2x8w2();
      }
      if (chosen == "2x16w2") {
        return QmmGeometry{
            32u, K::QmmVecQ4WordSubgroupBF16R2S16,
            K::QmmVecQ4MultiSubgroupBF16R2S16W2, "2x16w2"};
      }
      if (chosen == "2x16") {
        return QmmGeometry{
            32u, K::QmmVecQ4WordSubgroupBF16R2S16,
            K::QmmVecQ4MultiSubgroupBF16R2S16, "2x16"};
      }
      return QmmGeometry{
          8u, K::QmmVecQ4WordSubgroupBF16, K::QmmVecQ4MultiSubgroupBF16,
          "2x4"};
    }
    if (v == "2x8w2") {
      return make_2x8w2();
    }
    if (v == "1x8w2") {
      // DEC-04 screen geometry (opt-in only, never a default): single-row
      // 8-col 256-thread word QMV for matrix_n <= 2560, doubling workgroup
      // count vs 2x8w2 to fill the tail wave on G14C (256 WGs at N=2048 =
      // 6.74 waves, tail 28/38 cores). Same strided per-lane chain as 2x4,
      // 0-ULP bit-identical. N > 2560 keeps the 2x8w2 word kernel so the
      // wr2s4/midsb routing downstream is unchanged there.
      auto g = make_2x8w2();
      g.columns = 8u;
      g.word = K::QmmVecQ4WordSubgroupBF16R1S8W2;
      g.multi_columns = 16u;
      g.word_n_max = 2560u;
      g.word_wide = K::QmmVecQ4WordSubgroupBF16R2S8W2;
      g.wide_columns = 16u;
      g.name = "1x8w2";
      return g;
    }
    if (v == "2x16") {
      return QmmGeometry{
          32u, K::QmmVecQ4WordSubgroupBF16R2S16,
          K::QmmVecQ4MultiSubgroupBF16R2S16, "2x16"};
    }
    if (v == "2x16w2") {
      // Bit-identical strided uvec2 weight loads in the R2S16 fast tile.
      return QmmGeometry{
          32u, K::QmmVecQ4WordSubgroupBF16R2S16,
          K::QmmVecQ4MultiSubgroupBF16R2S16W2, "2x16w2"};
    }
    if (v == "2x16kcont") {
      // Experimental opt-in only (excluded from every default path):
      // contiguous K-chunk per lane reassociates FP32 sums at K >= 1024
      // (+/-1 bf16 ULP vs 2x4; NOT bit-identical).
      return QmmGeometry{
          32u, K::QmmVecQ4WordSubgroupBF16R2S16,
          K::QmmVecQ4MultiSubgroupBF16R2S16KCONT, "2x16kcont"};
    }
    if (v == "2x16kcs16") {
      // Experimental opt-in only (excluded from every default path):
      // 16-lane kcont build (NOT bit-identical to 2x4 at K >= 1024). Only on
      // hardware that can legally pin requiredSubgroupSize = 16 for a
      // 256-lane workgroup; elsewhere the kcont route stands. Hardware
      // truth, not the (possibly simulated) dispatch report.
      const auto& hw = omarchy::device().hardware_capabilities();
      if (hw.subgroup_size_16_admitted) {
        return QmmGeometry{
            32u, K::QmmVecQ4WordSubgroupBF16R2S16,
            K::QmmVecQ4MultiSubgroupBF16R2S16KCONTS16, "2x16kcs16"};
      }
      return QmmGeometry{
          32u, K::QmmVecQ4WordSubgroupBF16R2S16,
          K::QmmVecQ4MultiSubgroupBF16R2S16KCONT, "2x16kcont"};
    }
    if (v == "2x4") {
      return QmmGeometry{
          8u, K::QmmVecQ4WordSubgroupBF16, K::QmmVecQ4MultiSubgroupBF16,
          "2x4"};
    }
    if (v == "2x4w2") {
      return QmmGeometry{
          8u, K::QmmVecQ4WordSubgroupBF16,
          K::QmmVecQ4MultiSubgroupBF16R2S4W2, "2x4w2"};
    }
    throw std::invalid_argument(
        "[mlx-omarchy] MLX_OMARCHY_QMM_GEOM must be one of 2x4 2x4w2 2x8w2 1x8w2 2x16 2x16w2 2x16kcont 2x16kcs16");
  }();
  return geometry;
}

bool apple_norm_2560_allowed(const omarchy::Device& device) {
  if (omarchy::env_str("MLX_OMARCHY_NORM_APPLE_2560") != nullptr) {
    return omarchy::env_flag("MLX_OMARCHY_NORM_APPLE_2560");
  }
  (void)device;
  // No-gating default (2026-11-25): the 2560 subgroup-tree norm is
  // allowed on every part; the subgroup-32 probe in apple_norm_enabled
  // still confines dispatch, and no part measured a loss.
  return true;
}

// The width-4096 subgroup-tree norm (sixteen contiguous values per lane of the
// 256-thread workgroup) is measured on G16S (receipts/2026-11-17-m4-pro-g16s-norm-4096)
// and G14C (5-pair ABBA Qwen3.8-9B decode +1.69% at ctx 512, and +3.06% at ctx 512 /
// +2.94% at ctx 2048 combined with 2x4w2, bit-identical tokens);
// MLX_OMARCHY_NORM_APPLE_4096=1 forces it on and =0 forces it off on any chip.
bool apple_norm_4096_allowed(const omarchy::Device& device) {
  if (omarchy::env_str("MLX_OMARCHY_NORM_APPLE_4096") != nullptr) {
    return omarchy::env_flag("MLX_OMARCHY_NORM_APPLE_4096");
  }
  (void)device;
  // No-gating default (2026-11-25): the 4096 subgroup-tree norm is
  // allowed on every part; the subgroup-32 probe in apple_norm_enabled
  // still confines dispatch, and no part measured a loss.
  return true;
}

// The global kill switch plus the 32-lane subgroup arithmetic probe (and
// the capsim refusal when a profile claims what the hardware cannot
// back), shared by apple_norm_enabled and the rope-site 128 clause.
bool apple_norm_subgroup_ready(const omarchy::Device& device) {
  if (omarchy::env_str("MLX_OMARCHY_NORM_APPLE") != nullptr &&
      !omarchy::env_flag("MLX_OMARCHY_NORM_APPLE")) {
    return false;
  }
  const auto& caps = device.capabilities();
  bool subgroup_ready =
      (caps.subgroup_size == 32u || caps.subgroup_size_32_wide_admitted ||
       caps.subgroup_size_32_admitted_max_wg >= 256u) &&
      (caps.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0;
  omarchy::capsim::require_backed(
      device,
      caps,
      subgroup_ready,
      "*NormApple*",
      "subgroup_size==32||32-wide-pin||pin32_wg>=256 + subgroup_ops_mask[ARITHMETIC]",
      ((device.hardware_capabilities().subgroup_size == 32u ||
        device.hardware_capabilities().subgroup_size_32_wide_admitted ||
        device.hardware_capabilities()
                .subgroup_size_32_admitted_max_wg >= 256u) &&
       (device.hardware_capabilities().subgroup_operations &
        VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0));
  return subgroup_ready;
}

// The 128-wide subgroup-tree norm serves only the fused rope+norm
// dispatch (FastRopeNormAppleBF16), and only on the parts of
// omarchy::norm_apple_128_default_part: the gated/scaled kernels and the
// GDN epilogue measured slower at 128 on G13C (NormApple3; the note at
// apple_norm_shape_selected), so 128 is not admitted to the shared shape
// guard. MLX_OMARCHY_NORM_APPLE_128=1 forces the part rule on and =0
// off on any chip; the 64-row bound and the subgroup probe sit at the
// call site.
bool apple_norm_128_allowed(const omarchy::Device& device) {
  if (omarchy::env_str("MLX_OMARCHY_NORM_APPLE_128") != nullptr) {
    return omarchy::env_flag("MLX_OMARCHY_NORM_APPLE_128");
  }
  return omarchy::norm_apple_128_default_part(
      device.capabilities().device_name, device.physical_type());
}

bool apple_norm_enabled(
    const omarchy::Device& device,
    size_t row_length,
    size_t rows) {
  if (row_length == 2560u && !apple_norm_2560_allowed(device)) {
    return false;
  }
  if (row_length == 4096u && !apple_norm_4096_allowed(device)) {
    return false;
  }
  return apple_norm_subgroup_ready(device) &&
      apple_norm_shape_selected(row_length, rows);
}

// Keep in lockstep with the switch in shaders/elementwise.comp.
enum ElementwiseOperation : uint32_t {
  AddOperation,
  MultiplyOperation,
  DivideOperation,
  MaximumOperation,
  ExpOperation,
  SigmoidOperation,
  SquareOperation,
  SqrtOperation,
  RsqrtOperation,
  SubtractOperation,
  NegativeOperation,
  CosOperation,
  SinOperation,
  LogOperation,
  MinimumOperation,
  Log2Operation,
  Log10Operation,
  ArcCosOperation,
  ArcCoshOperation,
  ArcSinOperation,
  ArcSinhOperation,
  ArcTanOperation,
  ArcTan2Operation,
  ArcTanhOperation,
  CoshOperation,
  SinhOperation,
  TanOperation,
  TanhOperation,
  ErfOperation,
  ErfInvOperation,
  Expm1Operation,
  Log1pOperation,
  LogAddExpOperation,
  CeilOperation,
  FloorOperation,
  RoundOperation,
  // Wave-2 float ops. The codes continue the wave-3 block and match
  // elementwise.comp cases 36-41.
  RemainderFloatOperation,
  PowerFloatOperation,
  SignFloatOperation,
  AbsFloatOperation,
  DivQuotientFloatOperation,
  FloorDivideFloatOperation,
};
static_assert(PowerFloatOperation == omarchy::kFloatPowerOperation);

allocator::Buffer allocate_omarchy(size_t size) {
  return omarchy::allocator().malloc(size);
}

uint32_t checked_u32(size_t value, const std::string& name, const array& out) {
  if (value > std::numeric_limits<uint32_t>::max()) {
    omarchy::unsupported(name + " with more than UINT32_MAX elements", out);
  }
  return static_cast<uint32_t>(value);
}

uint64_t integer_arange_bits(double value, const array& out) {
  if (!std::isfinite(value)) {
    omarchy::unsupported("Arange integer parameter", out);
  }

  constexpr double kWord = 4294967296.0;
  constexpr double kRange = kWord * kWord;
  double magnitude = std::fmod(std::trunc(std::abs(value)), kRange);
  auto high = static_cast<uint64_t>(std::floor(magnitude / kWord));
  auto low = static_cast<uint64_t>(magnitude - high * kWord);
  uint64_t bits = (high << 32) | low;
  return std::signbit(value) ? uint64_t{0} - bits : bits;
}

void require_float_dtype(
    const std::string& name,
    const array& input,
    const array& out,
    omarchy::CommandEncoder& encoder) {
  if ((input.dtype() != float16 && input.dtype() != float32 &&
       input.dtype() != bfloat16) ||
      input.dtype() != out.dtype()) {
    omarchy::unsupported(name + " dtype", out);
  }
  const auto& capabilities = encoder.device().capabilities();
  if (input.dtype() == float16 &&
      (!capabilities.shader_float16 ||
       !capabilities.storage_buffer_16bit_access)) {
    omarchy::unsupported(name + " float16 capability", out);
  }
  if (input.dtype() == bfloat16 &&
      (!capabilities.storage_buffer_16bit_access ||
       !capabilities.shader_int16)) {
    omarchy::unsupported(name + " bfloat16 capability", out);
  }
  if ((input.dtype() == int16 || input.dtype() == uint16) &&
      (!capabilities.storage_buffer_16bit_access ||
       !capabilities.shader_int16)) {
    omarchy::unsupported(name + " 16-bit capability", out);
  }
}

omarchy::ComputeKernel select_float_kernel(
    Dtype dtype,
    omarchy::ComputeKernel f32_kernel,
    omarchy::ComputeKernel f16_kernel,
    omarchy::ComputeKernel bf16_kernel) {
  if (dtype == float16) {
    return f16_kernel;
  }
  if (dtype == bfloat16) {
    return bf16_kernel;
  }
  return f32_kernel;
}

uint32_t checked_item_offset(
    const array& value,
    size_t count,
    const std::string& name,
    const array& out) {
  if (value.offset() % value.itemsize() != 0) {
    omarchy::unsupported(name + " byte offset", out);
  }
  uint64_t offset = value.offset() / value.itemsize();
  if (!omarchy::compute_index_span_fits(offset, count)) {
    omarchy::unsupported(name + " index span", out);
  }
  return static_cast<uint32_t>(offset);
}

using omarchy::binding;

// Consumer-boundary dense normalization. Returns |value| itself when
// |dense_enough| holds, so a dense operand takes the caller's existing
// path with no allocation, no header copy, and no rebind. Otherwise the
// general strided-copy engine materializes one dense same-dtype temp;
// the caller owns |temp| across its dispatches and the encoder keeps
// the buffer alive until the committed work completes.
const array& ensure_dense(
    const array& value,
    bool dense_enough,
    std::optional<array>& temp,
    omarchy::CommandEncoder& encoder,
    const Stream& s) {
  if (dense_enough) {
    return value;
  }
  temp = contiguous_copy_gpu(value, s);
  encoder.add_temporary(*temp);
  return *temp;
}

bool is_trailing_broadcast(const array& input, const array& out) {
  if (input.data_size() == 1) {
    return true;
  }
  if (input.ndim() == out.ndim() && input.shape() == out.shape()) {
    size_t expected_stride = 1;
    int axis = input.ndim() - 1;
    for (; axis >= 0 && input.strides()[axis] != 0; --axis) {
      if (input.strides()[axis] != expected_stride) {
        return false;
      }
      expected_stride *= input.shape(axis);
    }
    for (; axis >= 0; --axis) {
      if (input.strides()[axis] != 0) {
        return false;
      }
    }
    return expected_stride == input.data_size();
  }
  if (!input.flags().row_contiguous) {
    return false;
  }
  int first_axis = 0;
  while (first_axis < input.ndim() && input.shape(first_axis) == 1) {
    first_axis++;
  }
  int rank = input.ndim() - first_axis;
  if (rank > out.ndim()) {
    return false;
  }
  for (int axis = 0; axis < rank; ++axis) {
    if (input.shape(first_axis + axis) != out.shape(out.ndim() - rank + axis)) {
      return false;
    }
  }
  return true;
}

// The omarchy elementwise shaders write output linearly, so a donated
// output buffer must be row-contiguous. get_binary_op_type routes two
// col-contiguous views (gapless transposes) to VectorVector, whose
// donation would attach the donor's transposed strides to a linearly
// written output: correct values at scrambled positions. Force the
// General path there: dense fresh output, stride-aware operand reads.
BinaryOpType omp_binary_op_type(const array& lhs, const array& rhs) {
  auto bopt = get_binary_op_type(lhs, rhs);
  if (bopt == BinaryOpType::VectorVector &&
      (!lhs.flags().row_contiguous || !rhs.flags().row_contiguous)) {
    bopt = BinaryOpType::General;
  }
  return bopt;
}

uint32_t matrix_group_count(uint32_t dimension, uint32_t tile_size = 16) {
  uint32_t groups = dimension / tile_size + (dimension % tile_size != 0);
  return std::min(groups, omarchy::kMaxComputeGroupCountX);
}

// Byte-swap scalars in place for big-endian source files. Mirrors the
// shared and CUDA Load implementations.
template <const uint8_t scalar_size>
void swap_endianness(uint8_t* data_bytes, size_t n) {
  struct Elem {
    uint8_t bytes[scalar_size];
  };

  Elem* data = reinterpret_cast<Elem*>(data_bytes);
  for (size_t i = 0; i < n; i++) {
    for (size_t j = 0; j < (scalar_size / 2); j++) {
      std::swap(data[i].bytes[j], data[i].bytes[scalar_size - j - 1]);
    }
  }
}


// Materializes a matmul operand whose inner 2-D layout fits neither the
// row-major nor the column-major gap form; concatenate results compose
// this way. The general strided-copy engine writes a standard row-major
// batch, and the encoder keeps the temp alive until the committed work
// completes. Index-span overflow keeps its named error.
array materialize_batched_matrix(
    const array& value,
    const std::string& name,
    array& out,
    const Stream& s) {
  auto& encoder = omarchy::get_command_encoder(s);
  Shape shape = value.shape();
  Strides strides(shape.size(), 1);
  for (int axis = static_cast<int>(shape.size()) - 2; axis >= 0; --axis) {
    strides[axis] = strides[axis + 1] * shape[axis + 1];
  }
  array materialized(shape, value.dtype(), nullptr, {});
  array::Flags flags;
  flags.contiguous = true;
  flags.row_contiguous = true;
  auto max_dim = std::max_element(shape.begin(), shape.end());
  flags.col_contiguous = materialized.size() <= 1 ||
      materialized.size() == *max_dim;
  materialized.set_data(
      omarchy::allocator().malloc(materialized.nbytes()),
      materialized.size(),
      strides,
      flags,
      0);
  if (omarchy::env_str("MLX_OMARCHY_TRACE_MATERIALIZE")) {
    std::fprintf(
        stderr,
        "[materialize] %s shape=[", name.c_str());
    for (int i = 0; i < value.ndim(); ++i) {
      std::fprintf(stderr, "%s%d", i ? "," : "", value.shape(i));
    }
    std::fprintf(stderr, "] strides=[");
    for (int i = 0; i < value.ndim(); ++i) {
      std::fprintf(stderr, "%s%lld", i ? "," : "",
          static_cast<long long>(value.strides()[i]));
    }
    std::fprintf(stderr, "]\n");
  }
  copy_gpu_inplace(
      value,
      materialized,
      shape,
      value.strides(),
      strides,
      /*i_offset=*/0,
      /*o_offset=*/0,
      CopyType::General,
      out.primitive().stream());
  encoder.add_temporary(materialized);
  return materialized;
}

// Classifies a matmul operand's inner 2-D layout: row-major (column
// stride 1, row gap = the axis -2 stride) or column-major (row stride
// 1, column gap = the axis -1 stride). A size-1 inner axis never
// dereferences its stride. Batch axes ride their actual strides - the
// shader unravels workgroup z over them, and a stride-0 batch axis
// broadcasts - so nothing materializes for batch strides alone. Gaps
// are in elements and must fit uint32; strides outside that, or an
// inner layout fitting neither form, materialize to a dense row-major
// batch first.
void classify_matmul_operand(
    const array& value,
    bool& transposed,
    uint32_t& gap,
    std::optional<array>& materialized,
    const std::string& name,
    array& out,
    const Stream& s) {
  int rank = value.ndim();
  int64_t s_prev = value.strides()[rank - 2];
  int64_t s_last = value.strides()[rank - 1];
  constexpr int64_t kMaxGap = std::numeric_limits<uint32_t>::max();
  if ((s_last == 1 || value.shape(rank - 1) == 1) && s_prev >= 0 &&
      s_prev <= kMaxGap) {
    transposed = false;
    gap = static_cast<uint32_t>(s_prev);
  } else if ((s_prev == 1 || value.shape(rank - 2) == 1) && s_last >= 0 &&
             s_last <= kMaxGap) {
    transposed = true;
    gap = static_cast<uint32_t>(s_last);
  } else {
    materialized = materialize_batched_matrix(value, name, out, s);
    transposed = false;
    gap = static_cast<uint32_t>(value.shape(rank - 1));
  }
}

std::tuple<Shape, std::vector<Strides>> collapse_matmul_batches(
    const array& out,
    std::initializer_list<const array*> operands) {
  const int batch_rank = static_cast<int>(out.ndim()) - 2;
  Shape batch_shape(out.shape().begin(), out.shape().end() - 2);
  std::vector<Strides> batch_strides;
  batch_strides.reserve(operands.size());
  for (const array* operand : operands) {
    const int operand_batch_rank =
        std::max(static_cast<int>(operand->ndim()) - 2, 0);
    const int axis_offset = batch_rank - operand_batch_rank;
    Strides strides(batch_rank, 0);
    for (int axis = std::max(axis_offset, 0); axis < batch_rank; ++axis) {
      const int operand_axis = axis - axis_offset;
      if (operand->shape(operand_axis) != 1) {
        strides[axis] = operand->strides()[operand_axis];
      }
    }
    batch_strides.push_back(std::move(strides));
  }
  auto collapsed = collapse_contiguous_dims(batch_shape, batch_strides);
  auto& collapsed_shape = std::get<0>(collapsed);
  auto& collapsed_strides = std::get<1>(collapsed);
  if (collapsed_shape.empty()) {
    collapsed_shape.push_back(1);
    for (auto& strides : collapsed_strides) {
      strides.push_back(0);
    }
  }
  return collapsed;
}

// causal: attention shortcut for the register-blocked f16 tile
// (shaders/matmul_rb.comp flags 8 / 16) and the f32 coopmat tile
// (shaders/matmul_coopmat.comp, same flags), a (key length - query
// length, skip mode) pair; the other kernels ignore it. Only meaningful
// when the consumer never reads the masked output (the causal softmax).
// sdpa_kernel: one of the MatmulF32Coopmat attention builds (bf16
// operands and/or bf16 output, see matmul_coopmat.comp); the caller has
// gated on the device conditions under which the f32 composition takes
// MatmulF32Coopmat. Count selects by dtype as usual.
enum class CausalSkip { None, Columns, K };
void dispatch_matmul(
    const std::string& name,
    const std::vector<array>& inputs,
    array& out,
    float alpha,
    float beta,
    bool use_c,
    const Stream& s,
    std::pair<uint32_t, CausalSkip> causal = {0u, CausalSkip::None},
    omarchy::ComputeKernel sdpa_kernel = omarchy::ComputeKernel::Count) {
  const array& a_in = inputs.at(0);
  const array& b_in = inputs.at(1);
  const array& c_in = use_c ? inputs.at(2) : out;
  auto& encoder = omarchy::get_command_encoder(s);
  const bool sdpa = sdpa_kernel != omarchy::ComputeKernel::Count;
  if (out.dtype() == complex64) {
    if (a_in.dtype() != complex64 || b_in.dtype() != complex64 ||
        (use_c && c_in.dtype() != complex64)) {
      omarchy::unsupported(name + " dtype", out);
    }
  } else if (sdpa) {
    // Mixed operand dtypes by construction; capability checks per operand.
    require_float_dtype(name, a_in, a_in, encoder);
    require_float_dtype(name, b_in, b_in, encoder);
    require_float_dtype(name, out, out, encoder);
  } else {
    require_float_dtype(name, a_in, out, encoder);
    require_float_dtype(name, b_in, out, encoder);
    if (use_c) {
      require_float_dtype(name, c_in, out, encoder);
    }
  }

  if (a_in.ndim() < 2 || a_in.ndim() != b_in.ndim()) {
    omarchy::unsupported("matrix rank " + name, out);
  }
  std::optional<array> a_materialized;
  std::optional<array> b_materialized;
  std::optional<array> c_materialized;
  uint32_t a_gap = 0;
  uint32_t b_gap = 0;
  bool a_transposed = false;
  bool b_transposed = false;
  classify_matmul_operand(
      a_in, a_transposed, a_gap, a_materialized, name, out, s);
  classify_matmul_operand(
      b_in, b_transposed, b_gap, b_materialized, name, out, s);
  if (const char* mm_dbg = omarchy::env_str("MLX_OMARCHY_MATMUL_DEBUG");
      mm_dbg != nullptr && mm_dbg[0] != '0') {
    std::fprintf(stderr,
        "[mm-dbg] %s a shape=[", name.c_str());
    for (auto d : a_in.shape()) std::fprintf(stderr, "%d,", (int)d);
    std::fprintf(stderr, "] strides=[");
    for (auto st : a_in.strides()) std::fprintf(stderr, "%d,", (int)st);
    std::fprintf(stderr, "] aT=%d agap=%u | b shape=[", a_transposed, a_gap);
    for (auto d : b_in.shape()) std::fprintf(stderr, "%d,", (int)d);
    std::fprintf(stderr, "] strides=[");
    for (auto st : b_in.strides()) std::fprintf(stderr, "%d,", (int)st);
    std::fprintf(stderr, "] bT=%d bgap=%u | out shape=[", b_transposed, b_gap);
    for (auto d : out.shape()) std::fprintf(stderr, "%d,", (int)d);
    std::fprintf(stderr, "] dtype=%s\n", dtype_to_string(out.dtype()));
  }
  const array* a = a_materialized ? &*a_materialized : &a_in;
  const array* b = b_materialized ? &*b_materialized : &b_in;
  if (use_c && !is_trailing_broadcast(c_in, out)) {
    c_materialized = materialize_batched_matrix(c_in, name, out, s);
  }
  const array* c = c_materialized ? &*c_materialized : &c_in;

  size_t k = a->shape(-1);
  size_t n = b->shape(-1);
  if (b->shape(-2) != k) {
    omarchy::unsupported("matrix dimensions " + name, out);
  }

  Shape batch_shape;
  Strides a_batch_strides;
  Strides b_batch_strides;
  Strides c_batch_strides;
  auto collapse = [&]() {
    auto [shape, strides] = use_c
        ? collapse_matmul_batches(out, {a, b, c})
        : collapse_matmul_batches(out, {a, b});
    batch_shape = std::move(shape);
    a_batch_strides = std::move(strides[0]);
    b_batch_strides = std::move(strides[1]);
    if (use_c) {
      c_batch_strides = std::move(strides[2]);
    }
  };
  collapse();
  if (batch_shape.size() > 4) {
    if (!a_materialized) {
      a_materialized = materialize_batched_matrix(*a, name, out, s);
    }
    if (!b_materialized) {
      b_materialized = materialize_batched_matrix(*b, name, out, s);
    }
    if (use_c && !c_materialized) {
      c_materialized = materialize_batched_matrix(*c, name, out, s);
    }
    a = &*a_materialized;
    b = &*b_materialized;
    c = use_c ? &*c_materialized : &c_in;
    a_transposed = false;
    b_transposed = false;
    a_gap = checked_u32(a->shape(-1), name, out);
    b_gap = checked_u32(b->shape(-1), name, out);
    collapse();
  }
  if (batch_shape.size() > 4) {
    omarchy::unsupported("matrix batch rank " + name, out);
  }

  // A caller may pass an output that already carries storage: the chunked
  // SDPA's PV writes land in a shared-buffer view of the real output
  // array, and the fused SDPA VJP hands pre-allocated tile buffers here.
  // Allocating unconditionally detaches that view from the output's
  // buffer, so kernel stores land in detached scratch while the output
  // keeps its stale fill (the LongSdpaCoop3 all-zero composed outputs
  // 2026-10-06; the fused VJP dk carrying dq words 2026-10-07, receipts/
  // 2026-10-07-sdpa-vjp-fused-off). The guard existed (0386e451/84d7598e)
  // and was dropped by a later full-file overwrite; data_shared_ptr() is
  // null exactly when set_data has never run — buffer() must not be
  // called here (array.h derefs the null Data).
  if (out.data_shared_ptr() == nullptr) {
    out.set_data(allocate_omarchy(out.nbytes()));
  }
  if (out.size() == 0) {
    return;
  }
  size_t m = a->shape(-2);
  size_t batch_count = out.size() / (m * n);
  if (batch_count > omarchy::kMaxComputeGroupCountX) {
    omarchy::unsupported("batch count " + name, out);
  }

  uint32_t output_size = checked_u32(out.size(), name, out);
  omarchy::ComputeParams params;
  params.count = output_size;
  params.lhs_size = checked_u32(a->size(), name, out);
  params.rhs_size = checked_u32(b->size(), name, out);
  params.reduce_size = checked_u32(k, name, out);
  params.output_size = output_size;
  params.aux_size = use_c ? checked_u32(c->data_size(), name, out) : 0;
  params.matrix_m = checked_u32(m, name, out);
  params.matrix_n = checked_u32(n, name, out);
  params.matrix_k = params.reduce_size;
  params.alpha = alpha;
  params.beta = beta;
  params.flags = (b_transposed ? 1u : 0u) | (use_c ? 2u : 0u) |
      (a_transposed ? 4u : 0u);
  params.lhs_gap = a_gap;
  params.rhs_gap = b_gap;
  params.dims = static_cast<uint32_t>(batch_shape.size());
  uint64_t a_span = 0;
  uint64_t b_span = 0;
  for (size_t axis = 0; axis < batch_shape.size(); ++axis) {
    int64_t a_stride = a_batch_strides[axis];
    int64_t b_stride = b_batch_strides[axis];
    if (a_stride < 0 || b_stride < 0 ||
        static_cast<uint64_t>(a_stride) > std::numeric_limits<uint32_t>::max() ||
        static_cast<uint64_t>(b_stride) > std::numeric_limits<uint32_t>::max()) {
      omarchy::unsupported(name + " batch stride", out);
    }
    uint32_t extent = checked_u32(batch_shape[axis], name, out);
    params.shape[axis] = extent;
    params.in_strides[axis] = static_cast<uint32_t>(a_stride);
    params.out_strides[axis] = static_cast<uint32_t>(b_stride);
    a_span += static_cast<uint64_t>(extent - 1u) * params.in_strides[axis];
    b_span += static_cast<uint64_t>(extent - 1u) * params.out_strides[axis];
  }
  const array& bound_a = a->size() == 0 ? out : *a;
  const array& bound_b = b->size() == 0 ? out : *b;
  const array& bound_c = use_c ? *c : out;
  params.lhs_offset = checked_item_offset(bound_a, bound_a.size(), name, out);
  params.rhs_offset = checked_item_offset(bound_b, bound_b.size(), name, out);
  params.aux_offset = checked_item_offset(
      bound_c, use_c ? params.aux_size : out.size(), name, out);
  params.output_offset = checked_item_offset(out, out.size(), name, out);

  uint64_t a_inner = params.matrix_m == 0u || params.matrix_k == 0u
      ? 0u
      : (a_transposed
            ? static_cast<uint64_t>(params.matrix_k - 1) * a_gap +
                params.matrix_m
            : static_cast<uint64_t>(params.matrix_m - 1) * a_gap +
                params.matrix_k);
  uint64_t b_inner = params.matrix_k == 0u || params.matrix_n == 0u
      ? 0u
      : (b_transposed
            ? static_cast<uint64_t>(params.matrix_n - 1) * b_gap +
                params.matrix_k
            : static_cast<uint64_t>(params.matrix_k - 1) * b_gap +
                params.matrix_n);
  if (!omarchy::compute_index_span_fits(
          params.lhs_offset, a_span + a_inner) ||
      !omarchy::compute_index_span_fits(
          params.rhs_offset, b_span + b_inner)) {
    omarchy::unsupported(name + " index span", out);
  }

  if (!use_c && !sdpa && causal.second == CausalSkip::None && alpha == 1.0f &&
      out.dtype() == bfloat16 && !a_transposed && b_transposed &&
      a->ndim() == 2 && !a_materialized && !b_materialized &&
      a_gap == k && b_gap == k && k != 0 && k % 16u == 0u &&
      m % 32u == 0u && n % 64u == 0u &&
      m / 32u <= omarchy::kMaxComputeGroupCountX &&
      n / 64u <= omarchy::kMaxComputeGroupCountX &&
      ((params.lhs_offset | params.rhs_offset | params.output_offset) & 1u) ==
          0u &&
      omarchy::env_flag("MLX_OMARCHY_MATMUL_BM32")) {
    const std::array<omarchy::ComputeBinding, 3> bindings{
        binding(bound_a), binding(bound_b), binding(out)};
    encoder.dispatch_compute(
        omarchy::ComputeKernel::MatmulBf16Bm32,
        bindings,
        params,
        params.matrix_n / 64u,
        params.matrix_m / 32u);
    return;
  }

  std::array<omarchy::ComputeBinding, 4> bindings{
      binding(bound_a), binding(bound_b), binding(bound_c), binding(out)};
  auto kernel = out.dtype() == complex64
      ? omarchy::ComputeKernel::MatmulComplex64
      : select_float_kernel(
            out.dtype(),
            omarchy::ComputeKernel::MatmulF32,
            omarchy::ComputeKernel::MatmulF16,
            omarchy::ComputeKernel::MatmulBF16);
  const omarchy::ComputeKernel dtype_kernel = kernel;
  static const bool coopmat_disabled =
      omarchy::env_flag("MLX_OMARCHY_NO_COOPMAT");
  const auto& caps = encoder.device().capabilities();
  const bool coopmat_base = caps.cooperative_matrix_f32_8 &&
      caps.subgroup_size == 32 && !coopmat_disabled &&
      params.matrix_m > 1u && params.matrix_k > 0u && !use_c;
  // matmul_coopmat.comp never reads alpha (MatmulF32Coopmat stays gated
  // on alpha == 1); matmul_coopmat_bf16.comp scales its f32 accumulator
  // by alpha at the drain, so MatmulBF16Coopmat may take any alpha -
  // that is the attention-scores shape (alpha = 1/sqrt(head_dim)).
  const bool coopmat_alpha = alpha == 1.0f ||
      kernel == omarchy::ComputeKernel::MatmulBF16;
  bool bf16_aligned = ((params.lhs_offset | params.rhs_offset |
      params.output_offset | a_gap | b_gap | params.matrix_n) & 1u) == 0u;
  for (uint32_t axis = 0; bf16_aligned && axis < params.dims; ++axis) {
    bf16_aligned = ((params.in_strides[axis] |
        params.out_strides[axis]) & 1u) == 0u;
  }
  // Scalar-FMA bf16 route (shaders/matmul_fma_bf16.comp): the
  // linear-layer orientation (row-major lhs, column-major rhs, alpha 1)
  // leaves the 8x8x8 matrix unit. uvec4 operand reads need 8-byte
  // offsets/strides; word-pair bf16 stores need an even output row.
  // Reserved for drivers without the cooperative matrix (the gate below);
  // MLX_OMARCHY_NO_MATMUL_FMA=1 falls back to the shipped pick for A/B.
  static const bool matmul_fma_disabled =
      omarchy::env_flag("MLX_OMARCHY_NO_MATMUL_FMA");
  bool bf16_fma_aligned = ((params.lhs_offset | params.rhs_offset |
      params.output_offset | a_gap | b_gap) % 8u) == 0u;
  for (uint32_t axis = 0; bf16_fma_aligned && axis < params.dims; ++axis) {
    bf16_fma_aligned = ((params.in_strides[axis] |
        params.out_strides[axis]) % 8u) == 0u;
  }
  bool bf16_fma = !matmul_fma_disabled &&
      kernel == omarchy::ComputeKernel::MatmulBF16 && alpha == 1.0f &&
      b_transposed && !a_transposed && !use_c &&
      params.matrix_m >= 32u && (params.matrix_k % 8u) == 0u &&
      (params.matrix_n & 1u) == 0u && bf16_fma_aligned;
  // The staged bf16 tile shares qmm_coopmat's 4 KiB staging footprint
  // (a 32x16 A patch and a 16x32 B patch); gate on the device limit the
  // same way the qmm route does instead of assuming it.
  constexpr uint32_t kMatmulCoopmatBf16SharedBytes =
      (32u * 16u + 16u * 32u) * sizeof(float);
  bool coopmat = !sdpa && coopmat_base && coopmat_alpha &&
      (kernel == omarchy::ComputeKernel::MatmulF32 ||
       (kernel == omarchy::ComputeKernel::MatmulBF16 && bf16_aligned &&
        (params.matrix_k % 8u) == 0u && params.matrix_m >= 32u &&
        kMatmulCoopmatBf16SharedBytes <= caps.max_compute_shared_memory_size));
  // Driver split, measured (receipts/2026-09-12-prefill-fma-qualify):
  // where the bf16 cooperative-matrix route exists (fork) it beats the
  // scalar-FMA kernel (783.7 vs 629.9 GFLOP/s at the dominant gate_up
  // cell); where it does not (stock Mesa) the FMA kernel triples the
  // shipped staged-tile fallback (645.2 vs 195.0). The FMA pick is
  // therefore reserved for drivers without the cooperative matrix, except
  // on the parts of omarchy::matmul_bf16_fma_over_coopmat_part (G16G),
  // where the FMA kernel beats the cooperative-matrix tile in every
  // linear-layer cell measured and keeps the linear-layer orientation.
  // Per call, for the device this encoder executes on.
  const bool bf16_fma_over_coopmat =
      omarchy::matmul_bf16_fma_over_coopmat_part(caps.device_name);
  if (bf16_fma && coopmat && bf16_fma_over_coopmat) {
    coopmat = false;
  }
  bf16_fma = bf16_fma && !coopmat && !sdpa;
  // Bit 8 tells matmul_coopmat_bf16.comp its operands are 8-byte
  // aligned, so the two word-adjacent orientations stage with uvec2
  // pair loads (one load per two bf16 pairs) instead of scalar words.
  // Pure transport: staged values are identical either way.
  if (coopmat && kernel == omarchy::ComputeKernel::MatmulBF16 &&
      ((params.lhs_offset | params.rhs_offset | a_gap | b_gap) & 3u) == 0u) {
    bool pair_strides = true;
    for (uint32_t axis = 0; pair_strides && axis < params.dims; ++axis) {
      pair_strides = ((params.in_strides[axis] |
          params.out_strides[axis]) & 3u) == 0u;
    }
    if (pair_strides) {
      params.flags |= 8u;
    }
  }
  if (coopmat) {
    kernel = kernel == omarchy::ComputeKernel::MatmulF32
        ? omarchy::ComputeKernel::MatmulF32Coopmat
        : omarchy::ComputeKernel::MatmulBF16Coopmat;
    omarchy::capsim::require_backed(
        encoder.device(),
        caps,
        coopmat,
        "MatmulF32Coopmat/MatmulBF16Coopmat",
        "cooperative_matrix_fp32_8x8x8",
        encoder.device().hardware_capabilities().cooperative_matrix_f32_8);
  }
#ifdef MLX_OMARCHY_BF16_DIRECT
  // Intel/ANV-shaped dense coopmat (shaders/matmul_coopmat_xe16.comp):
  // bf16 operands on the 8x16x16 bf16 x bf16 -> f32 subgroup shape ANV
  // advertises on Xe2 (BMG), the same shape the qmm_intel_bf16 route
  // uses. Selected only when the fp32 8x8x8 staged route is absent, so
  // Apple/NVIDIA paths are unchanged. The kernel stages all four
  // orientations through shared memory with element-granularity loads,
  // so no alignment or k-multiple constraint applies; m, n and k tails
  // are masked. Its 32-row tile stays under the 64-row bound the Xe2
  // tile-wedge receipt requires. The 64-lane two-subgroup workgroup
  // needs 32-lane subgroups; on size-control devices the global
  // requiredSubgroupSize pin supplies it. Stored bits differ from the
  // FMA route only in accumulation order (bf16 operands, f32
  // accumulator) - the ABBA's identical-ids contract covers parity.
  // MLX_OMARCHY_NO_MATMUL_XE16=1 keeps the shipped pick for A/B.
  static const bool matmul_xe16_disabled =
      omarchy::env_flag("MLX_OMARCHY_NO_MATMUL_XE16");
  const bool xe16_shape_advertised = omarchy::cooperative_matrix_advertises(
      caps.cooperative_matrix_shapes, omarchy::matmul_xe16_bf16_shape());
  constexpr uint32_t kMatmulXe16SharedBytes =
      (32u * 16u + 16u * 32u) * 2u + 2u * 8u * 16u * 4u;
  const bool xe16 = !matmul_xe16_disabled && !sdpa && !coopmat && !use_c &&
      kernel == omarchy::ComputeKernel::MatmulBF16 &&
      caps.cooperative_matrix_bf16 && xe16_shape_advertised &&
      caps.subgroup_size == 32u &&
      caps.max_compute_work_group_invocations >= 64u &&
      caps.max_compute_work_group_size[0] >= 64u &&
      !coopmat_disabled && params.matrix_m > 1u && params.matrix_k > 0u &&
      kMatmulXe16SharedBytes <= caps.max_compute_shared_memory_size;
  if (xe16) {
    kernel = omarchy::ComputeKernel::MatmulBF16CoopmatXe16;
    omarchy::capsim::require_backed(
        encoder.device(),
        caps,
        xe16,
        "MatmulBF16CoopmatXe16",
        "cooperative_matrix_bf16+cooperative_matrix_bf16_8x16x16+subgroup_size==32",
        encoder.device().hardware_capabilities().cooperative_matrix_bf16 &&
            omarchy::cooperative_matrix_advertises(
                encoder.device()
                    .hardware_capabilities()
                    .cooperative_matrix_shapes,
                omarchy::matmul_xe16_bf16_shape()) &&
            encoder.device().hardware_capabilities().subgroup_size == 32u &&
            encoder.device()
                    .hardware_capabilities()
                    .max_compute_work_group_invocations >= 64u &&
            encoder.device()
                    .hardware_capabilities()
                    .max_compute_work_group_size[0] >= 64u);
  }
  bf16_fma = bf16_fma && !xe16;
#else
  const bool xe16 = false;
#endif
  // Register-blocked f16 tile for prefill-sized matrices (the
  // attention scores and probs matmuls): same per-output arithmetic as
  // matmul.comp, 64x64 tile. Decode (matrix_m == 1) keeps the 16x16
  // tile and the GEMV paths untouched.
  // The f32 build of the same tile (MatmulRbF32) serves the f32 matmuls
  // that neither cooperative-matrix route takes: on a driver without
  // VK_KHR_cooperative_matrix every f32 product used to run the 16x16
  // one-output-per-thread tile. Same arithmetic as MatmulF32, so the
  // stored bits are unchanged; MLX_OMARCHY_NO_MATMUL_RB_F32=1 keeps the
  // 16x16 tile for A/B runs.
  static const bool rb_f32_disabled =
      omarchy::env_flag("MLX_OMARCHY_NO_MATMUL_RB_F32");
  const bool rb_f32 = !rb_f32_disabled && !sdpa && !coopmat &&
      dtype_kernel == omarchy::ComputeKernel::MatmulF32 &&
      params.matrix_m >= 32u && !use_c;
  const bool rb = (dtype_kernel == omarchy::ComputeKernel::MatmulF16 &&
      params.matrix_m >= 32u && !use_c) || rb_f32;
  // Direct cooperative-matrix route (shaders/matmul_coopmat_direct.comp):
  // 8x8x8 operand tiles loaded straight from the buffers, no shared
  // staging; f16 on the fp16-operand shape, f32 on the fp32 shape, bf16
  // on the bf16-operand shape (cooperative_matrix_bf16_8: a driver with
  // VK_KHR_shader_bfloat16 cooperative matrices and a build with
  // GL_EXT_bfloat16). Stored bits equal the staged kernels; on the M1
  // 4096^3 runs 1.72 / 1.11 / 1.72 TFLOP/s for f16 / f32 / bf16 against
  // 0.60 / 0.49 / 0.60 (receipts/2026-10-06-dense-f16-gemm-direct,
  // receipts/2026-10-07-bf16-direct-gemm). Without the bf16 shape, bf16
  // keeps MatmulBF16Coopmat. Every lane moves element pairs along the
  // contiguous axis, so offsets, gaps, and batch strides must be even, as
  // must n (and m for a column-major lhs: the edge tile shifts back to
  // m - 32). The causal attention shortcuts stay on the kernels that
  // implement them.
  bool direct_aligned = ((params.lhs_offset | params.rhs_offset |
      params.output_offset | a_gap | b_gap) & 1u) == 0u;
  for (uint32_t axis = 0; direct_aligned && axis < params.dims; ++axis) {
    direct_aligned = ((params.in_strides[axis] |
        params.out_strides[axis]) & 1u) == 0u;
  }
  const Dtype direct_dtype =
      dtype_kernel == omarchy::ComputeKernel::MatmulF16 ? float16
      : dtype_kernel == omarchy::ComputeKernel::MatmulBF16 ? bfloat16
                                                           : float32;
  // bf16 with a transposed rhs takes the direct route only through a route
  // row: the k1 direct kernel lost to MatmulBF16Coopmat for a @ b.T on the
  // M1 Max (MatmulGap H13).
  const bool direct_bf16_nt_row = direct_dtype != bfloat16 || !b_transposed ||
      omarchy::select_direct_matmul_route(
          omarchy::kDirectMatmulRows, caps.device_name, bfloat16, a_transposed,
          true, params.matrix_m, params.matrix_n,
          {omarchy::ComputeKernel::Count, 0u})
              .kernel != omarchy::ComputeKernel::Count;
  const bool direct_shape = direct_dtype == float16
      ? caps.cooperative_matrix_f16_8
      : direct_dtype == bfloat16
      ? caps.cooperative_matrix_bf16_8 && direct_bf16_nt_row
      : dtype_kernel == omarchy::ComputeKernel::MatmulF32;
  const bool direct = !sdpa && !use_c &&
      causal.second == CausalSkip::None && caps.cooperative_matrix_f32_8 &&
      caps.subgroup_size == 32u && !coopmat_disabled &&
      params.matrix_m >= 32u && params.matrix_n >= 32u &&
      params.matrix_k > 0u && (params.matrix_k % 8u) == 0u &&
      (params.matrix_n & 1u) == 0u &&
      (!a_transposed || (params.matrix_m & 1u) == 0u) && direct_aligned &&
      direct_shape;
  // 16x16x16 dense direct route (matmul_coopmat_direct.comp -DCMAT16):
  // the same tile geometry on the 16x16x16 shape for drivers whose
  // coopmat list has no fp32 8x8x8 shape (NVIDIA, ANV, RADV) and so can
  // never take the direct route above. The workgroup assumes 32-lane
  // subgroups: a driver reporting a different native size (ANV 16, RADV
  // 64) reaches the route only when the hardware report admitted a
  // requiredSubgroupSize 32 pin for a 128-lane workgroup, and
  // create_pipeline pins it. Each dtype needs its exact operand shape
  // advertised; the bf16 arm additionally requires the bf16 extension
  // gate (cooperative_matrix_bf16) that device creation chained the
  // cooperative-matrix feature on for an f32_8-less driver.
  const bool c16_subgroup = caps.subgroup_size == 32u ||
      caps.subgroup_size_32_admitted_max_wg >= 128u;
  bool direct16_shape = direct_dtype == float16 &&
      omarchy::cooperative_matrix_advertises(
          caps.cooperative_matrix_shapes,
          omarchy::matmul_direct_coopmat_shape_c16(
              omarchy::CoopmatType::Float16));
#ifdef MLX_OMARCHY_BF16_DIRECT
  if (direct_dtype == bfloat16 && caps.cooperative_matrix_bf16) {
    direct16_shape = omarchy::cooperative_matrix_advertises(
        caps.cooperative_matrix_shapes,
        omarchy::matmul_direct_coopmat_shape_c16(
            omarchy::CoopmatType::BFloat16));
  }
#endif
  const bool direct16 = !sdpa && !use_c &&
      causal.second == CausalSkip::None && !direct && !coopmat &&
      !coopmat_disabled &&
      c16_subgroup && params.matrix_m >= 32u && params.matrix_n >= 32u &&
      params.matrix_k > 0u && (params.matrix_k % 16u) == 0u &&
      (params.matrix_n & 1u) == 0u &&
      (!a_transposed || (params.matrix_m & 1u) == 0u) && direct_aligned &&
      direct16_shape;
  bf16_fma = bf16_fma && !direct && !direct16;
  uint32_t direct_tile_n = 64u;
  if (direct16) {
    static constexpr omarchy::ComputeKernel kDirectC16[2][4] = {
        {omarchy::ComputeKernel::MatmulDirectF16C16Nn,
         omarchy::ComputeKernel::MatmulDirectF16C16Nt,
         omarchy::ComputeKernel::MatmulDirectF16C16Tn,
         omarchy::ComputeKernel::MatmulDirectF16C16Tt},
        {omarchy::ComputeKernel::MatmulDirectBF16C16Nn,
         omarchy::ComputeKernel::MatmulDirectBF16C16Nt,
         omarchy::ComputeKernel::MatmulDirectBF16C16Tn,
         omarchy::ComputeKernel::MatmulDirectBF16C16Tt}};
    kernel = kDirectC16[direct_dtype == bfloat16]
                       [(a_transposed ? 2 : 0) + (b_transposed ? 1 : 0)];
    const auto& c16_hw = encoder.device().hardware_capabilities();
    omarchy::capsim::require_backed(
        encoder.device(),
        caps,
        direct16,
        "MatmulDirectC16",
        direct_dtype == bfloat16
            ? "cooperative_matrix_bf16_16x16x16"
            : "cooperative_matrix_fp16_16x16x16",
        omarchy::cooperative_matrix_advertises(
            c16_hw.cooperative_matrix_shapes,
            omarchy::matmul_direct_coopmat_shape_c16(
                direct_dtype == bfloat16 ? omarchy::CoopmatType::BFloat16
                                         : omarchy::CoopmatType::Float16)));
  }
  if (direct) {
    static constexpr omarchy::ComputeKernel kDirect[3][4] = {
        {omarchy::ComputeKernel::MatmulDirectF16Nn,
         omarchy::ComputeKernel::MatmulDirectF16Nt,
         omarchy::ComputeKernel::MatmulDirectF16Tn,
         omarchy::ComputeKernel::MatmulDirectF16Tt},
        {omarchy::ComputeKernel::MatmulDirectF32Nn,
         omarchy::ComputeKernel::MatmulDirectF32Nt,
         omarchy::ComputeKernel::MatmulDirectF32Tn,
         omarchy::ComputeKernel::MatmulDirectF32Tt},
        {omarchy::ComputeKernel::MatmulDirectBF16Nn,
         omarchy::ComputeKernel::MatmulDirectBF16Nt,
         omarchy::ComputeKernel::MatmulDirectBF16Tn,
         omarchy::ComputeKernel::MatmulDirectBF16Tt}};
    kernel = kDirect[direct_dtype == float16 ? 0 : direct_dtype == float32 ? 1 : 2]
                    [(a_transposed ? 2 : 0) + (b_transposed ? 1 : 0)];
    const omarchy::DirectMatmulRoute route =
        omarchy::select_direct_matmul_route(
            omarchy::kDirectMatmulRows, caps.device_name, direct_dtype,
            a_transposed, b_transposed, params.matrix_m, params.matrix_n,
            {kernel, 64u});
    kernel = route.kernel;
    direct_tile_n = route.tile_n;
    const auto& hw = encoder.device().hardware_capabilities();
    omarchy::capsim::require_backed(
        encoder.device(),
        caps,
        direct,
        "MatmulDirect",
        direct_dtype == float16
            ? "cooperative_matrix_fp32_8x8x8+cooperative_matrix_fp16_8x8x8"
            : direct_dtype == bfloat16
            ? "cooperative_matrix_fp32_8x8x8+cooperative_matrix_bf16_8x8x8"
            : "cooperative_matrix_fp32_8x8x8",
        hw.cooperative_matrix_f32_8 &&
            (direct_dtype != float16 || hw.cooperative_matrix_f16_8) &&
            (direct_dtype != bfloat16 || hw.cooperative_matrix_bf16_8));
  } else if (rb && !direct16) {
    kernel = rb_f32 ? omarchy::ComputeKernel::MatmulRbF32
                    : omarchy::ComputeKernel::MatmulRbF16;
  }
  if (sdpa) {
    kernel = sdpa_kernel;
  }
  if (causal.second != CausalSkip::None &&
      (rb || sdpa || kernel == omarchy::ComputeKernel::MatmulF32Coopmat)) {
    params.aux_size = causal.first;
    params.flags |= causal.second == CausalSkip::Columns ? 8u : 16u;
  }
  const uint32_t tile =
      (direct || direct16) ? 64u
                           : ((coopmat || sdpa || xe16) ? 32u
                                                        : (rb ? 64u : 16u));
  bool bf16_vec_aligned = ((params.lhs_offset | params.rhs_offset |
      params.rhs_gap) & 3u) == 0u;
  for (uint32_t axis = 0; bf16_vec_aligned && axis < params.dims; ++axis) {
    bf16_vec_aligned = ((params.in_strides[axis] |
        params.out_strides[axis]) & 3u) == 0u;
  }
  const bool bf16_vec = !sdpa && out.dtype() == bfloat16 &&
      params.matrix_m == 1u &&
      b_transposed && !a_transposed && !use_c && alpha == 1.0f &&
      (params.matrix_k % 128u) == 0u && (params.matrix_n % 4u) == 0u &&
      (caps.subgroup_size == 32u ||
       caps.subgroup_size_32_admitted_max_wg >= 32u) &&
      (caps.subgroup_operations & VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT) != 0 &&
      bf16_vec_aligned;
  if (bf16_vec) {
    omarchy::capsim::require_backed(
        encoder.device(),
        caps,
        bf16_vec,
        "MatmulVecBF16",
        "subgroup_size==32||pin32_wg>=32+subgroup_ops_mask[SHUFFLE_RELATIVE]",
        ((encoder.device().hardware_capabilities().subgroup_size == 32u ||
          encoder.device()
                  .hardware_capabilities()
                  .subgroup_size_32_admitted_max_wg >= 32u) &&
         (encoder.device().hardware_capabilities().subgroup_operations &
          VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT) != 0));
    encoder.dispatch_compute(
        omarchy::ComputeKernel::MatmulVecBF16,
        bindings,
        params,
        matrix_group_count(params.matrix_n, 4u),
        1u,
        checked_u32(batch_count, name, out));
    return;
  }
  if (bf16_fma) {
    omarchy::ComputeKernel fma_kernel = omarchy::ComputeKernel::MatmulBf16Fma;
    encoder.dispatch_compute(
        fma_kernel,
        bindings,
        params,
        matrix_group_count(params.matrix_n, 128u),
        matrix_group_count(params.matrix_m, 32u),
        checked_u32(batch_count, name, out));
    return;
  }
  encoder.dispatch_compute(
      kernel,
      bindings,
      params,
      matrix_group_count(params.matrix_n, direct ? direct_tile_n : tile),
      matrix_group_count(params.matrix_m, tile),
      checked_u32(batch_count, name, out));
}

// Fills the general broadcast transport (dims/shape/strides) shared by
// the elementwise-style kernels. Broadcast views keep the output shape
// with stride-0 axes, so the view strides index the sources directly;
// collapse_contiguous_dims merges the linear runs, and a stride of 0
// breaks every merge around a broadcast axis. Up to four collapsed axes
// ride the inline push-constant arrays. Higher ranks carry [extents | lhs
// strides | rhs strides] in an axis-metadata storage buffer - the
// reduce_general.comp binding-3 word order - and set matrix_k to the
// collapsed rank; the shader routes its unravel through the metadata
// whenever matrix_k is nonzero. Callers set the
// offsets before calling, because the span check uses them, and bind
// the returned metadata array in the kernel's metadata slot (or a
// placeholder buffer when it is empty: the slot must hold a valid
// descriptor even while the shader never reads it).
std::optional<array> fill_broadcast_transport(
    const std::string& error_name,
    omarchy::ComputeParams& params,
    const array& lhs,
    const array& rhs,
    const array& out,
    omarchy::CommandEncoder& encoder) {
  if (lhs.shape() != out.shape() || rhs.shape() != out.shape()) {
    omarchy::unsupported("broadcast " + error_name, out);
  }
  auto [collapsed_shape, collapsed_strides] = collapse_contiguous_dims(
      out.shape(), std::vector<Strides>{lhs.strides(), rhs.strides()});
  params.dims = static_cast<uint32_t>(collapsed_shape.size());
  uint64_t lhs_span = 0;
  uint64_t rhs_span = 0;
  if (collapsed_shape.size() <= 4) {
    for (size_t axis = 0; axis < collapsed_shape.size(); ++axis) {
      params.shape[axis] = static_cast<uint32_t>(collapsed_shape[axis]);
      params.in_strides[axis] =
          static_cast<uint32_t>(collapsed_strides[0][axis]);
      params.out_strides[axis] =
          static_cast<uint32_t>(collapsed_strides[1][axis]);
      uint64_t extent = params.shape[axis] - 1u;
      lhs_span += extent * params.in_strides[axis];
      rhs_span += extent * params.out_strides[axis];
    }
    if (!omarchy::compute_index_span_fits(params.lhs_offset, lhs_span + 1) ||
        !omarchy::compute_index_span_fits(params.rhs_offset, rhs_span + 1)) {
      omarchy::unsupported(error_name + " index span", out);
    }
    return std::nullopt;
  }
  size_t rank = collapsed_shape.size();
  std::vector<uint32_t> in_strides(rank);
  std::vector<uint32_t> out_strides(rank);
  for (size_t axis = 0; axis < rank; ++axis) {
    uint32_t extent = static_cast<uint32_t>(collapsed_shape[axis]);
    in_strides[axis] = static_cast<uint32_t>(collapsed_strides[0][axis]);
    out_strides[axis] = static_cast<uint32_t>(collapsed_strides[1][axis]);
    lhs_span += static_cast<uint64_t>(extent - 1u) * in_strides[axis];
    rhs_span += static_cast<uint64_t>(extent - 1u) * out_strides[axis];
  }
  if (!omarchy::compute_index_span_fits(params.lhs_offset, lhs_span + 1) ||
      !omarchy::compute_index_span_fits(params.rhs_offset, rhs_span + 1)) {
    omarchy::unsupported(error_name + " index span", out);
  }
  std::vector<uint32_t> words;
  words.reserve(3 * rank);
  for (size_t axis = 0; axis < rank; ++axis) {
    words.push_back(static_cast<uint32_t>(collapsed_shape[axis]));
  }
  words.insert(words.end(), in_strides.begin(), in_strides.end());
  words.insert(words.end(), out_strides.begin(), out_strides.end());
  array metadata(Shape{static_cast<int>(words.size())}, uint32, nullptr, {});
  array::Flags flags;
  flags.contiguous = true;
  flags.row_contiguous = true;
  flags.col_contiguous = true;
  metadata.set_data(
      allocate_omarchy(metadata.nbytes()),
      metadata.size(),
      Strides{1},
      flags,
      0);
  std::memcpy(metadata.buffer().raw_ptr(), words.data(), metadata.nbytes());
  encoder.add_temporary(metadata);
  params.matrix_k = static_cast<uint32_t>(rank);
  return metadata;
}

// The params fill and dispatch behind dispatch_elementwise, callable
// with a caller-allocated output so multi-output primitives (DivMod)
// can target each output in turn.
void dispatch_float_elementwise_to(
    const std::string& name,
    uint32_t operation,
    const array& lhs,
    const array& rhs,
    array& out,
    bool general_broadcast,
    omarchy::CommandEncoder& encoder) {
  uint32_t count = checked_u32(out.size(), name, out);
  if (omarchy::env_str("MLX_OMARCHY_TRACE_DISPATCH") != nullptr) {
    fprintf(stderr, "[rtmod] FEW name=%s count=%u\n", name.c_str(), count);
    fflush(stderr);
  }
  omarchy::ComputeParams params;
  params.count = count;
  params.operation = operation;
  params.lhs_size = checked_u32(lhs.data_size(), name, out);
  params.rhs_size = checked_u32(rhs.data_size(), name, out);
  params.output_size = count;
  params.lhs_offset = checked_item_offset(lhs, params.lhs_size, name, out);
  params.rhs_offset = checked_item_offset(rhs, params.rhs_size, name, out);
  params.output_offset = checked_item_offset(out, count, name, out);
  std::optional<array> axis_metadata;
  if (general_broadcast) {
    axis_metadata = fill_broadcast_transport(name, params, lhs, rhs, out, encoder);
  }
  std::array<omarchy::ComputeBinding, 4> bindings{
      binding(lhs),
      binding(rhs),
      binding(out),
      binding(axis_metadata ? *axis_metadata : out)};
  // Four-wide fast path (shaders/binary_vec.comp) for the hot binary
  // ops on 16-bit storage: same math and modulo addressing as
  // elementwise.comp, 8-byte vector loads. Sigmoid takes the same
  // alignment gate through shaders/unary_vec.comp. Everything else,
  // including a one-element scalar operand, keeps the general kernel.
  const bool vec_op = operation == AddOperation ||
      operation == MultiplyOperation || operation == DivideOperation ||
      operation == SubtractOperation || operation == SigmoidOperation;
  if (vec_op && !general_broadcast && out.dtype() != float32 &&
      ((count | params.lhs_size | params.rhs_size | params.lhs_offset |
        params.rhs_offset | params.output_offset) & 3u) == 0u) {
    auto kernel = operation == SigmoidOperation
        ? (out.dtype() == float16 ? omarchy::ComputeKernel::UnaryVecF16
                                  : omarchy::ComputeKernel::UnaryVecBF16)
        : out.dtype() == float16 ? omarchy::ComputeKernel::BinaryVecF16
                                 : omarchy::ComputeKernel::BinaryVecBF16;
    encoder.dispatch_compute(
        kernel,
        bindings,
        params,
        omarchy::compute_dispatch_group_count(count / 4u));
    return;
  }
  const bool simple_binary_op = operation == AddOperation ||
      operation == MultiplyOperation || operation == DivideOperation ||
      operation == SubtractOperation;
  if (simple_binary_op && !general_broadcast &&
      (params.lhs_size == count || params.lhs_size == 1u) &&
      (params.rhs_size == count || params.rhs_size == 1u)) {
    auto kernel = select_float_kernel(
        out.dtype(),
        omarchy::ComputeKernel::BinarySimpleF32,
        omarchy::ComputeKernel::BinarySimpleF16,
        omarchy::ComputeKernel::BinarySimpleBF16);
    encoder.dispatch_compute(
        kernel,
        std::span<const omarchy::ComputeBinding>(bindings.data(), 3),
        params,
        omarchy::compute_dispatch_group_count(count));
    return;
  }
  const bool lite_op = operation <= NegativeOperation;  // ops 0-10 exist in the -DLITE builds
  auto kernel = select_float_kernel(
      out.dtype(),
      lite_op ? omarchy::ComputeKernel::ElementwiseLiteF32
              : omarchy::ComputeKernel::ElementwiseF32,
      lite_op ? omarchy::ComputeKernel::ElementwiseLiteF16
              : omarchy::ComputeKernel::ElementwiseF16,
      lite_op ? omarchy::ComputeKernel::ElementwiseLiteBF16
              : omarchy::ComputeKernel::ElementwiseBF16);
  if (operation == PowerFloatOperation &&
      encoder.device().float_power_needs_lowering()) {
    kernel = select_float_kernel(
        out.dtype(),
        omarchy::ComputeKernel::ElementwisePowerF32,
        omarchy::ComputeKernel::ElementwisePowerF16,
        omarchy::ComputeKernel::ElementwisePowerBF16);
  }
  encoder.dispatch_compute(
      kernel, bindings, params, omarchy::compute_dispatch_group_count(count));
}

void dispatch_elementwise(
    const std::string& name,
    uint32_t operation,
    const std::vector<array>& inputs,
    array& out,
    const Stream& s) {
  const array& in_lhs = inputs.at(0);
  const bool binary = inputs.size() == 2;
  const array& in_rhs = binary ? inputs.at(1) : in_lhs;
  auto& encoder = omarchy::get_command_encoder(s);
  require_float_dtype(name, in_lhs, out, encoder);
  require_float_dtype(name, in_rhs, out, encoder);

  std::optional<array> lhs_temp;
  std::optional<array> rhs_temp;
  const array& lhs =
      ensure_dense(in_lhs, in_lhs.flags().contiguous, lhs_temp, encoder, s);
  const array& rhs = binary
      ? ensure_dense(in_rhs, in_rhs.flags().contiguous, rhs_temp, encoder, s)
      : lhs;


  // Scalar, suffix-aligned, and full-overlap operands keep the cheap
  // modulo indexing in the shader; anything else needs shape-aware
  // stride indexing. Gapless strided views (transposes) keep
  // flags().contiguous, so unary ops route through the stride path the
  // same way binary broadcasts do.
  bool general_broadcast = binary
      ? (!is_trailing_broadcast(lhs, out) || !is_trailing_broadcast(rhs, out))
      : !is_trailing_broadcast(lhs, out);

  if (binary) {
    auto binary_type = omp_binary_op_type(lhs, rhs);
    // Broadcast views inherit contiguous=true while data_size < size, so
    // the Scalar/Vector output branches mirror the view's undersized
    // buffer or donate it. General always allocates dense output storage
    // and never donates a non-row-contiguous view.
    if (lhs.data_size() != lhs.size() || rhs.data_size() != rhs.size()) {
      binary_type = BinaryOpType::General;
    }
    set_binary_op_output_data(
        lhs, rhs, out, binary_type, allocate_omarchy);
  } else if (general_broadcast) {
    // The stride gather must not donate: it reads and writes the same
    // buffer at different indices.
    out.set_data(allocate_omarchy(out.nbytes()));
  } else if (lhs.data_size() != lhs.size()) {
    // A scalar broadcast view passes is_trailing_broadcast, but
    // set_unary_output_data would mirror its one-element buffer; the
    // output needs dense storage for all count writes.
    out.set_data(allocate_omarchy(out.nbytes()));
  } else {
    set_unary_output_data(lhs, out, allocate_omarchy);
  }

  if (out.size() == 0) {
    return;
  }
  dispatch_float_elementwise_to(
      name, operation, lhs, rhs, out, general_broadcast, encoder);
}

// The comparison family shares one shape: a bool output from two
// broadcast views of one input dtype, word-packed through the 32-bit
// bool transport. The codes match the selector in compare.comp.
// Equal serves the categorical sampler chain (isinf,
// mx.random.categorical); GreaterEqual keeps its int32 causal-mask
// contract.
enum ComparisonOperation : uint32_t {
  CompareEqual,
  CompareGreaterEqual,
  CompareGreater,
  CompareLess,
  CompareLessEqual,
  CompareNotEqual,
};

// Forward declaration: dispatch_logical is defined after this function but
// must be callable from the bool-input branch below.
void dispatch_logical(
    const std::string& name,
    uint32_t operation,
    const std::vector<array>& inputs,
    array& out);

// The params fill and dispatch behind the bool-input comparisons and
// the bool Power op: two bool inputs, a word-packed bool output. It
// uses a plain word store (no atomicOr, no zero-fill requirement) and
// a 7-op selector, avoiding both the Honeykrisp wide-selector
// store-coalescing miscompile and the shared-accumulator hazard a
// logical_or.comp extension would carry. The masked C++ cases (test
// array basics, test array types, gguf metadata, is close, random
// split, vmap comparison ops) route here, as does Power over bool.
void dispatch_compare_bool_to(
    const std::string& name,
    uint32_t bool_op,
    const array& lhs,
    const array& rhs,
    array& out,
    omarchy::CommandEncoder& encoder) {
  out.set_data(allocate_omarchy(out.nbytes()));
  if (out.size() == 0) {
    return;
  }
  uint32_t count = checked_u32(out.size(), name, out);
  uint32_t word_count = checked_u32(
      (static_cast<uint64_t>(count) + 3) / 4, name, out);
  omarchy::ComputeParams params;
  params.count = count;
  params.operation = bool_op;
  params.lhs_size = checked_u32(lhs.data_size(), name, out);
  params.rhs_size = checked_u32(rhs.data_size(), name, out);
  params.output_size = count;
  params.lhs_offset = checked_item_offset(lhs, params.lhs_size, name, out);
  params.rhs_offset = checked_item_offset(rhs, params.rhs_size, name, out);
  params.output_offset = checked_item_offset(out, count, name, out);
  bool general_broadcast =
      !is_trailing_broadcast(lhs, out) || !is_trailing_broadcast(rhs, out);
  std::optional<array> axis_metadata;
  if (general_broadcast) {
    axis_metadata = fill_broadcast_transport(name, params, lhs, rhs, out, encoder);
  }
  std::array<omarchy::ComputeBinding, 4> bindings{
      binding(lhs),
      binding(rhs),
      binding(out),
      binding(axis_metadata ? *axis_metadata : out)};
  encoder.dispatch_compute(
      omarchy::ComputeKernel::CompareBool,
      bindings,
      params,
      omarchy::compute_dispatch_group_count(word_count));
}

void dispatch_comparison(
    const std::string& name,
    uint32_t operation,
    const std::vector<array>& inputs,
    array& out,
    uint32_t flags = 0) {
  const array& in_lhs = inputs.at(0);
  const array& in_rhs = inputs.at(1);
  auto& encoder = omarchy::get_command_encoder(out.primitive().stream());
  if (out.dtype() != bool_) {
    omarchy::unsupported(name + " output dtype", out);
  }
  // Views with gaps or negative strides (flip, as_strided) materialize
  // through the strided-copy engine first: the transport strides are
  // unsigned, so a negative stride would wrap the span computation and
  // the kernel would read the wrong elements. Dense inputs, broadcast
  // views, and transposes keep the zero-copy path.
  std::optional<array> lhs_temp;
  std::optional<array> rhs_temp;
  const array& lhs = ensure_dense(
      in_lhs,
      in_lhs.flags().contiguous,
      lhs_temp,
      encoder,
      out.primitive().stream());
  const array& rhs = ensure_dense(
      in_rhs,
      in_rhs.flags().contiguous,
      rhs_temp,
      encoder,
      out.primitive().stream());
  if (lhs.dtype() == bool_) {
    // Map ComparisonOperation onto compare_bool selector codes.
    // ComparisonOperation: Equal=0, GreaterEqual=1, Greater=2, Less=3,
    // LessEqual=4, NotEqual=5. compare_bool: Equal=0, NotEqual=1,
    // Greater=2, Less=3, GreaterEqual=4, LessEqual=5, Power=6.
    uint bool_op;
    switch (operation) {
      case CompareEqual:        bool_op = 0u; break;
      case CompareNotEqual:     bool_op = 1u; break;
      case CompareGreater:      bool_op = 2u; break;
      case CompareLess:         bool_op = 3u; break;
      case CompareGreaterEqual: bool_op = 4u; break;
      case CompareLessEqual:    bool_op = 5u; break;
      default: omarchy::unsupported(name + " bool selector", out);
    }
    dispatch_compare_bool_to(name, bool_op, lhs, rhs, out, encoder);
    return;
  }
  // uint64 rides the shaderInt64-capable CompareU64 blob (value-tested
  // against the CPU stream); the narrow int family uses the word-lane
  // variants.
  if (lhs.dtype() != rhs.dtype() ||
      (lhs.dtype() != float32 && lhs.dtype() != float16 &&
       lhs.dtype() != bfloat16 && lhs.dtype() != int32 &&
       lhs.dtype() != uint32 && lhs.dtype() != int64 &&
       lhs.dtype() != uint64 &&
       lhs.dtype() != int8 && lhs.dtype() != uint8 &&
       lhs.dtype() != int16 && lhs.dtype() != uint16 &&
       lhs.dtype() != complex64)) {
    omarchy::unsupported(name + " dtype", out);
  }
  // The 8-bit variants decode packed byte lanes from uint32 words; the
  // 16-bit variants need 16-bit storage.
  if ((lhs.dtype() == int16 || lhs.dtype() == uint16) &&
      (!encoder.device().capabilities().storage_buffer_16bit_access ||
       !encoder.device().capabilities().shader_int16)) {
    omarchy::unsupported(name + " 16-bit capability", out);
  }
  const auto& capabilities = encoder.device().capabilities();
  if (lhs.dtype() == float16 &&
      (!capabilities.shader_float16 ||
       !capabilities.storage_buffer_16bit_access)) {
    omarchy::unsupported(name + " float16 capability", out);
  }
  if (lhs.dtype() == bfloat16 &&
      (!capabilities.storage_buffer_16bit_access ||
       !capabilities.shader_int16)) {
    omarchy::unsupported(name + " bfloat16 capability", out);
  }
  // 64-bit loads and compares need the device feature; the compare
  // shader uses int64_t/uint64_t storage directly.
  if ((lhs.dtype() == int64 || lhs.dtype() == uint64) &&
      !capabilities.shader_int64) {
    omarchy::unsupported(name + " int64 capability", out);
  }

  out.set_data(allocate_omarchy(out.nbytes()));
  if (out.size() == 0) {
    return;
  }
  uint32_t count = checked_u32(out.size(), name, out);
  uint32_t word_count = checked_u32(
      (static_cast<uint64_t>(count) + 3) / 4, name, out);
  omarchy::ComputeParams params;
  params.count = count;
  params.operation = operation;
  params.flags = flags;
  params.lhs_size = checked_u32(lhs.data_size(), name, out);
  params.rhs_size = checked_u32(rhs.data_size(), name, out);
  params.output_size = count;
  params.lhs_offset = checked_item_offset(lhs, params.lhs_size, name, out);
  params.rhs_offset = checked_item_offset(rhs, params.rhs_size, name, out);
  params.output_offset = checked_item_offset(out, count, name, out);
  bool general_broadcast =
      !is_trailing_broadcast(lhs, out) || !is_trailing_broadcast(rhs, out);
  std::optional<array> axis_metadata;
  if (general_broadcast) {
    axis_metadata = fill_broadcast_transport(name, params, lhs, rhs, out, encoder);
  }
  std::array<omarchy::ComputeBinding, 4> bindings{
      binding(lhs),
      binding(rhs),
      binding(out),
      binding(axis_metadata ? *axis_metadata : out)};
  // Every admitted dtype names its kernel; a dtype with no entry refuses
  // rather than reaching a kernel that reads the wrong element width
  // (int8 once fell through to CompareF32 and overread 4x).
  omarchy::ComputeKernel kernel;
  if (lhs.dtype() == float32) {
    kernel = omarchy::ComputeKernel::CompareF32;
  } else if (lhs.dtype() == float16) {
    kernel = omarchy::ComputeKernel::CompareF16;
  } else if (lhs.dtype() == bfloat16) {
    kernel = omarchy::ComputeKernel::CompareBF16;
  } else if (lhs.dtype() == int32) {
    kernel = omarchy::ComputeKernel::CompareI32;
  } else if (lhs.dtype() == uint32) {
    kernel = omarchy::ComputeKernel::CompareU32;
  } else if (lhs.dtype() == int64) {
    kernel = omarchy::ComputeKernel::CompareI64;
  } else if (lhs.dtype() == uint64) {
    kernel = omarchy::ComputeKernel::CompareU64;
  } else if (lhs.dtype() == int8) {
    kernel = omarchy::ComputeKernel::CompareI8;
  } else if (lhs.dtype() == uint8) {
    kernel = omarchy::ComputeKernel::CompareU8;
  } else if (lhs.dtype() == int16) {
    kernel = omarchy::ComputeKernel::CompareI16;
  } else if (lhs.dtype() == uint16) {
    kernel = omarchy::ComputeKernel::CompareU16;
  } else if (lhs.dtype() == complex64) {
    kernel = omarchy::ComputeKernel::CompareComplex;
  } else {
    omarchy::unsupported(name + " dtype", out);
  }
  encoder.dispatch_compute(
      kernel,
      bindings,
      params,
      omarchy::compute_dispatch_group_count(word_count));
}

// logical_or.comp runs one invocation per output element with no
// grid-stride loop (its atomicOr byte store is the Honeykrisp-safe
// form), so an output past kMaxComputeGroupCountX * 256 elements
// dispatches in back-to-back chunks with the chunk's first element in
// matrix_m; every other parameter, including count, stays global.
// Before this loop the single capped dispatch silently left every
// element from 16,776,960 on unwritten (the zero-filled destination
// read as false): mx.where over a broadcast [2048, 2048] mask against
// eight heads lost its last four heads.
void dispatch_logical_chunked(
    omarchy::CommandEncoder& encoder,
    const std::array<omarchy::ComputeBinding, 4>& bindings,
    omarchy::ComputeParams params) {
  for (uint32_t first = 0; first < params.count;) {
    const uint32_t end = omarchy::next_logical_chunk_end(first, params.count);
    params.matrix_m = first;
    encoder.dispatch_compute(
        omarchy::ComputeKernel::LogicalOrBool,
        bindings,
        params,
        omarchy::compute_dispatch_group_count(end - first));
    first = end;
  }
}

// The logical family serves the isinf composition (Or) and now And and
// Not: bool inputs, a bool output, and the same 32-bit word transport
// the comparisons use. The operation selector matches logical_or.comp;
// Not is unary and binds its single input to both operand slots.
enum LogicalOperation : uint32_t {
  LogicalOrOperation,
  LogicalAndOperation,
  LogicalNotOperation,
};

void dispatch_logical(
    const std::string& name,
    uint32_t operation,
    const std::vector<array>& inputs,
    array& out) {
  const array& lhs = inputs.at(0);
  const bool binary = inputs.size() == 2;
  const array& rhs = binary ? inputs.at(1) : lhs;
  auto& encoder = omarchy::get_command_encoder(out.primitive().stream());
  if (lhs.dtype() != bool_ || rhs.dtype() != bool_ || out.dtype() != bool_) {
    omarchy::unsupported(name + " dtype", out);
  }
  out.set_data(allocate_omarchy(out.nbytes()));
  if (out.size() == 0) {
    return;
  }
  // The logical kernel accumulates each canonical output byte with
  // atomicOr, so the destination must start zeroed - a fresh
  // allocation holds whatever the allocator recycled. Probe-proven on
  // llvmpipe: isinf([0, 1, NaN]) returned [0, 0, 128] with a stale
  // 0x80 byte, poisoning the composed isclose chain. Same pattern as
  // the scatter bool materialization path.
  {
    uint32_t zero_words = checked_u32(
        (static_cast<uint64_t>(out.size()) + 3) / 4, name, out);
    omarchy::ComputeParams clear_params;
    clear_params.count = zero_words;
    std::array<omarchy::ComputeBinding, 1> clear_bindings{binding(out)};
    encoder.dispatch_compute(
        omarchy::ComputeKernel::ClearU32,
        clear_bindings,
        clear_params,
        omarchy::compute_dispatch_group_count(zero_words));
  }
  // One invocation per output byte: the shader's index gate is
  // params.count, in elements, and its atomicOr store exists because
  // Honeykrisp coalesces adjacent word stores and drops the inner
  // three lanes' values - atomicOr on the output word bypasses that
  // path. The grid must therefore cover the element count; a
  // word-sized grid leaves every element past word_count unwritten.
  uint32_t count = checked_u32(out.size(), name, out);
  omarchy::ComputeParams params;
  params.count = count;
  params.operation = operation;
  params.lhs_size = checked_u32(lhs.data_size(), name, out);
  params.rhs_size = checked_u32(rhs.data_size(), name, out);
  params.output_size = count;
  params.lhs_offset = checked_item_offset(lhs, params.lhs_size, name, out);
  params.rhs_offset = checked_item_offset(rhs, params.rhs_size, name, out);
  params.output_offset = checked_item_offset(out, count, name, out);
  bool general_broadcast =
      !is_trailing_broadcast(lhs, out) || !is_trailing_broadcast(rhs, out);
  std::optional<array> axis_metadata;
  if (general_broadcast) {
    axis_metadata = fill_broadcast_transport(name, params, lhs, rhs, out, encoder);
  }
  std::array<omarchy::ComputeBinding, 4> bindings{
      binding(lhs),
      binding(rhs),
      binding(out),
      binding(axis_metadata ? *axis_metadata : out)};
  dispatch_logical_chunked(encoder, bindings, params);
}

// Integer twin of the binary elementwise path. The shader carries the
enum IntElementwiseOperation : uint32_t {
  IntSubtractOperation,
  IntBitwiseAndOperation,
  IntBitwiseOrOperation,
  IntBitwiseXorOperation,
  IntLeftShiftOperation,
  IntRightShiftOperation,
  IntInvertOperation,
  IntDivModQuotientOperation,
  IntModuloOperation,
  IntPowerOperation,
  IntSignOperation,
  IntAbsOperation,
  IntAddOperation,
  IntMultiplyOperation,
  IntSquareOperation,
  IntMinimumOperation,
  IntMaximumOperation,
  IntFloorDivideOperation,
  IntNegateOperation,
};

// Every integer dtype the elementwise family serves. Bool rides the
// byte lanes too, but only for the logical ops (the call sites gate
// that subset), so it stays out of this check.
bool is_int_elementwise_dtype(Dtype dtype) {
  return dtype == int8 || dtype == uint8 || dtype == int16 ||
      dtype == uint16 || dtype == int32 || dtype == uint32 ||
      dtype == int64 || dtype == uint64;
}

// The int elementwise blob per output dtype: every variant carries the
// full op set - the 32-bit word kernels inline, the 8/16/64-bit
// widened kernels through the shared INT_ARITH_CASES block.
omarchy::ComputeKernel elementwise_kernel(Dtype dtype) {
  switch (dtype) {
    case int8:
      return omarchy::ComputeKernel::ElementwiseI8;
    case uint8:
    case bool_:
      // Bool arrays are one byte per element, so the unsigned byte
      // lanes serve them; values are 0/1 and only the call-site-gated
      // logical ops reach this kernel.
      return omarchy::ComputeKernel::ElementwiseU8;
    case int16:
      return omarchy::ComputeKernel::ElementwiseI16;
    case uint16:
      return omarchy::ComputeKernel::ElementwiseU16;
    case int64:
      return omarchy::ComputeKernel::ElementwiseI64;
    case uint64:
      return omarchy::ComputeKernel::ElementwiseU64;
    case uint32:
      return omarchy::ComputeKernel::ElementwiseU32;
    default:
      return omarchy::ComputeKernel::ElementwiseI32;
  }
}

// G18G AGX3 packer fallback (aurora-silicon/mesa#739, omarchy-mlx#662):
// the combined i64/u64 elementwise switch drives the register allocator
// into emitting icmpsel on 16-bit register halves, which the packer
// refuses, so vkCreateComputePipelines fails. The G18_OP_ONLY build
// variants paste one operation's body into the switch so the packer sees
// a single-case shader. Engaged lazily per dtype: the first combined-blob
// creation that fails turns the fallback on for the process, so a driver
// with the fix never pays for it.
struct IntElementwiseG18OpBlobs {
  std::array<std::pair<const unsigned char*, size_t>, 19> ops;
};

const IntElementwiseG18OpBlobs& int_elementwise_g18_blobs(Dtype dtype) {
  static const IntElementwiseG18OpBlobs i64_ops{{{
      {omarchy::shaders::elementwise_i64_g18_op0,
       omarchy::shaders::elementwise_i64_g18_op0_size},
      {omarchy::shaders::elementwise_i64_g18_op1,
       omarchy::shaders::elementwise_i64_g18_op1_size},
      {omarchy::shaders::elementwise_i64_g18_op2,
       omarchy::shaders::elementwise_i64_g18_op2_size},
      {omarchy::shaders::elementwise_i64_g18_op3,
       omarchy::shaders::elementwise_i64_g18_op3_size},
      {omarchy::shaders::elementwise_i64_g18_op4,
       omarchy::shaders::elementwise_i64_g18_op4_size},
      {omarchy::shaders::elementwise_i64_g18_op5,
       omarchy::shaders::elementwise_i64_g18_op5_size},
      {omarchy::shaders::elementwise_i64_g18_op6,
       omarchy::shaders::elementwise_i64_g18_op6_size},
      {omarchy::shaders::elementwise_i64_g18_op7,
       omarchy::shaders::elementwise_i64_g18_op7_size},
      {omarchy::shaders::elementwise_i64_g18_op8,
       omarchy::shaders::elementwise_i64_g18_op8_size},
      {omarchy::shaders::elementwise_i64_g18_op9,
       omarchy::shaders::elementwise_i64_g18_op9_size},
      {omarchy::shaders::elementwise_i64_g18_op10,
       omarchy::shaders::elementwise_i64_g18_op10_size},
      {omarchy::shaders::elementwise_i64_g18_op11,
       omarchy::shaders::elementwise_i64_g18_op11_size},
      {omarchy::shaders::elementwise_i64_g18_op12,
       omarchy::shaders::elementwise_i64_g18_op12_size},
      {omarchy::shaders::elementwise_i64_g18_op13,
       omarchy::shaders::elementwise_i64_g18_op13_size},
      {omarchy::shaders::elementwise_i64_g18_op14,
       omarchy::shaders::elementwise_i64_g18_op14_size},
      {omarchy::shaders::elementwise_i64_g18_op15,
       omarchy::shaders::elementwise_i64_g18_op15_size},
      {omarchy::shaders::elementwise_i64_g18_op16,
       omarchy::shaders::elementwise_i64_g18_op16_size},
      {omarchy::shaders::elementwise_i64_g18_op17,
       omarchy::shaders::elementwise_i64_g18_op17_size},
      {omarchy::shaders::elementwise_i64_g18_op18,
       omarchy::shaders::elementwise_i64_g18_op18_size},
  }}};
  static const IntElementwiseG18OpBlobs u64_ops{{{
      {omarchy::shaders::elementwise_u64_g18_op0,
       omarchy::shaders::elementwise_u64_g18_op0_size},
      {omarchy::shaders::elementwise_u64_g18_op1,
       omarchy::shaders::elementwise_u64_g18_op1_size},
      {omarchy::shaders::elementwise_u64_g18_op2,
       omarchy::shaders::elementwise_u64_g18_op2_size},
      {omarchy::shaders::elementwise_u64_g18_op3,
       omarchy::shaders::elementwise_u64_g18_op3_size},
      {omarchy::shaders::elementwise_u64_g18_op4,
       omarchy::shaders::elementwise_u64_g18_op4_size},
      {omarchy::shaders::elementwise_u64_g18_op5,
       omarchy::shaders::elementwise_u64_g18_op5_size},
      {omarchy::shaders::elementwise_u64_g18_op6,
       omarchy::shaders::elementwise_u64_g18_op6_size},
      {omarchy::shaders::elementwise_u64_g18_op7,
       omarchy::shaders::elementwise_u64_g18_op7_size},
      {omarchy::shaders::elementwise_u64_g18_op8,
       omarchy::shaders::elementwise_u64_g18_op8_size},
      {omarchy::shaders::elementwise_u64_g18_op9,
       omarchy::shaders::elementwise_u64_g18_op9_size},
      {omarchy::shaders::elementwise_u64_g18_op10,
       omarchy::shaders::elementwise_u64_g18_op10_size},
      {omarchy::shaders::elementwise_u64_g18_op11,
       omarchy::shaders::elementwise_u64_g18_op11_size},
      {omarchy::shaders::elementwise_u64_g18_op12,
       omarchy::shaders::elementwise_u64_g18_op12_size},
      {omarchy::shaders::elementwise_u64_g18_op13,
       omarchy::shaders::elementwise_u64_g18_op13_size},
      {omarchy::shaders::elementwise_u64_g18_op14,
       omarchy::shaders::elementwise_u64_g18_op14_size},
      {omarchy::shaders::elementwise_u64_g18_op15,
       omarchy::shaders::elementwise_u64_g18_op15_size},
      {omarchy::shaders::elementwise_u64_g18_op16,
       omarchy::shaders::elementwise_u64_g18_op16_size},
      {omarchy::shaders::elementwise_u64_g18_op17,
       omarchy::shaders::elementwise_u64_g18_op17_size},
      {omarchy::shaders::elementwise_u64_g18_op18,
       omarchy::shaders::elementwise_u64_g18_op18_size},
  }}};
  return dtype == uint64 ? u64_ops : i64_ops;
}

void dispatch_int_elementwise64(
    omarchy::CommandEncoder& encoder,
    Dtype dtype,
    const omarchy::ComputeParams& params,
    std::span<const omarchy::ComputeBinding> bindings,
    omarchy::ComputeKernel kernel,
    uint32_t count) {
  const uint32_t groups = omarchy::compute_dispatch_group_count(count);
  if (groups == 0) {
    return;
  }
  static std::atomic<bool> split_i64{false};
  static std::atomic<bool> split_u64{false};
  auto& split = dtype == uint64 ? split_u64 : split_i64;
  bool use_split = split.load(std::memory_order_relaxed);
  if (!use_split) {
    // Probe only the pipeline creation inside the try: dispatch_compute
    // mutates encoder state before later throw sites (descriptor sets,
    // batch work, device loss), and catching those here would rerun the
    // dispatch on faulted state and hide the real error.
    try {
      (void)encoder.device().compute().pipeline(kernel);
    } catch (const std::runtime_error&) {
      split.store(true, std::memory_order_relaxed);
      use_split = true;
    }
  }
  if (!use_split) {
    encoder.dispatch_compute(kernel, bindings, params, groups);
    return;
  }
  const auto& [bytes, size] = int_elementwise_g18_blobs(dtype).ops.at(
      params.operation);
  encoder.dispatch_compute(
      "elementwise_" + std::string(dtype == uint64 ? "u64" : "i64") +
          "_g18_op" + std::to_string(params.operation),
      std::span<const uint32_t>{
          reinterpret_cast<const uint32_t*>(bytes),
          size / sizeof(uint32_t)},
      bindings,
      params,
      groups);
}

// The params fill and dispatch behind dispatch_int_elementwise,
// callable with a caller-allocated output so the two-output DivMod can
// target quotient and remainder in turn.
void dispatch_int_elementwise_to(
    const std::string& name,
    uint32_t operation,
    const array& lhs,
    const array& rhs,
    array& out) {
  auto& encoder = omarchy::get_command_encoder(out.primitive().stream());
  uint32_t count = checked_u32(out.size(), name, out);
  omarchy::ComputeParams params;
  params.count = count;
  params.operation = operation;
  params.lhs_size = checked_u32(lhs.data_size(), name, out);
  params.rhs_size = checked_u32(rhs.data_size(), name, out);
  params.output_size = count;
  params.lhs_offset = checked_item_offset(lhs, params.lhs_size, name, out);
  params.rhs_offset = checked_item_offset(rhs, params.rhs_size, name, out);
  params.output_offset = checked_item_offset(out, count, name, out);
  std::optional<array> axis_metadata;
  if (!is_trailing_broadcast(lhs, out) || !is_trailing_broadcast(rhs, out)) {
    axis_metadata = fill_broadcast_transport(name, params, lhs, rhs, out, encoder);
  }
  std::array<omarchy::ComputeBinding, 4> bindings{
      binding(lhs),
      binding(rhs),
      binding(out),
      binding(axis_metadata ? *axis_metadata : out)};
  // Signed and unsigned run separate SPIR-V variants: `>>` arithmetic
  // versus logical, and the sign fixups compare against a signed zero.
  // The widened variants serve the 8/16/64-bit integer family with the
  // widened-word bitwise ops only.
  auto kernel = elementwise_kernel(out.dtype());
  if (out.dtype() == int64 || out.dtype() == uint64) {
    dispatch_int_elementwise64(encoder, out.dtype(), params, bindings,
                             kernel, count);
    return;
  }
  encoder.dispatch_compute(
      kernel,
      bindings,
      params,
      omarchy::compute_dispatch_group_count(count));
}

void dispatch_int_elementwise(
    const std::string& name,
    uint32_t operation,
    const std::vector<array>& inputs,
    array& out) {
  const array& in_lhs = inputs.at(0);
  const bool binary = inputs.size() == 2;
  const array& in_rhs = binary ? inputs.at(1) : in_lhs;
  auto is_word_dtype = [](Dtype dtype) {
    return dtype == int32 || dtype == uint32;
  };
  // The 8/16/64-bit family runs the full operation set on the widened
  // variants; the inputs must already share the output dtype (upstream
  // astype's both operands to the result type), and anything mixed
  // keeps the named refusal.
  auto is_widened_dtype = [](Dtype dtype) {
    return dtype == int8 || dtype == uint8 || dtype == int16 ||
        dtype == uint16 || dtype == int64 || dtype == uint64;
  };
  // Bool rides the unsigned byte lanes (values are 0/1); only the
  // logical ops compute: BitwiseAnd/Or/Xor, Add as the logical or,
  // Maximum/Minimum, FloorDivide (upstream a / b on bool, so a && b),
  // plus Abs and Sign (upstream identity and x != 0, both the byte
  // itself). Everything else keeps the named refusal.
  if (out.dtype() == bool_) {
    switch (operation) {
      case IntBitwiseAndOperation:
      case IntBitwiseOrOperation:
      case IntBitwiseXorOperation:
      case IntAddOperation:
      case IntMaximumOperation:
      case IntMinimumOperation:
      case IntFloorDivideOperation:
      case IntAbsOperation:
      case IntSignOperation:
        break;
      default:
        omarchy::unsupported(name + " dtype", out);
    }
    if (in_lhs.dtype() != bool_ ||
        (binary && in_rhs.dtype() != bool_)) {
      omarchy::unsupported(name + " dtype", out);
    }
  } else if (is_widened_dtype(in_lhs.dtype()) ||
             is_widened_dtype(in_rhs.dtype()) ||
             is_widened_dtype(out.dtype())) {
    if (in_lhs.dtype() != out.dtype() ||
        (binary && in_rhs.dtype() != out.dtype())) {
      omarchy::unsupported(name + " dtype", out);
    }
  } else if (!is_word_dtype(in_lhs.dtype()) ||
             !is_word_dtype(in_rhs.dtype()) ||
             !is_word_dtype(out.dtype())) {
    omarchy::unsupported(name + " dtype", out);
  }
  auto& encoder = omarchy::get_command_encoder(out.primitive().stream());
  if (out.dtype() == int16 || out.dtype() == uint16) {
    const auto& capabilities = encoder.device().capabilities();
    if (!capabilities.storage_buffer_16bit_access ||
        !capabilities.shader_int16) {
      omarchy::unsupported(name + " 16-bit capability", out);
    }
  }
  if ((out.dtype() == int64 || out.dtype() == uint64) &&
      !encoder.device().capabilities().shader_int64) {
    omarchy::unsupported(name + " int64 capability", out);
  }
  std::optional<array> lhs_temp;
  std::optional<array> rhs_temp;
  const array& lhs = ensure_dense(
      in_lhs,
      in_lhs.flags().contiguous,
      lhs_temp,
      encoder,
      out.primitive().stream());
  const array& rhs = binary
      ? ensure_dense(
            in_rhs,
            in_rhs.flags().contiguous,
            rhs_temp,
            encoder,
            out.primitive().stream())
      : lhs;
  auto binary_type = omp_binary_op_type(lhs, rhs);
  // Broadcast views inherit contiguous=true while data_size < size; the
  // Scalar/Vector output branches would mirror the view's undersized
  // buffer or donate it. General always allocates dense output storage.
  if (lhs.data_size() != lhs.size() || rhs.data_size() != rhs.size()) {
    binary_type = BinaryOpType::General;
  }
  set_binary_op_output_data(lhs, rhs, out, binary_type, allocate_omarchy);
  if (out.size() == 0) {
    return;
  }
  dispatch_int_elementwise_to(name, operation, lhs, rhs, out);
}

// Sort and ArgSort accept float32/float16/bfloat16/complex64 plus the
// 8/16/32-bit integer family; the 64-bit sorts keep the named refusal.
// ArgSort and ArgPartition emit uint32 indices, so the output must be uint32 and
// the dtype checks apply to the input only, the way ArgReduce checks
// its input. The value variants Sort and Partition keep the input
// dtype in the output.
void require_sort_dtype(
    const std::string& name,
    const array& input,
    const array& out,
    bool argsort,
    omarchy::CommandEncoder& encoder) {
  bool sortable_int =
      input.dtype() == int8 || input.dtype() == uint8 ||
      input.dtype() == int16 || input.dtype() == uint16 ||
      input.dtype() == int32 || input.dtype() == uint32;
  if (input.dtype() != float16 && input.dtype() != float32 &&
      input.dtype() != bfloat16 && input.dtype() != complex64 &&
      !sortable_int) {
    omarchy::unsupported(name + " dtype", out);
  }
  const auto& capabilities = encoder.device().capabilities();
  if (input.dtype() == float16 &&
      (!capabilities.shader_float16 ||
       !capabilities.storage_buffer_16bit_access)) {
    omarchy::unsupported(name + " float16 capability", out);
  }
  if (input.dtype() == bfloat16 &&
      (!capabilities.storage_buffer_16bit_access ||
       !capabilities.shader_int16)) {
    omarchy::unsupported(name + " bfloat16 capability", out);
  }
  if ((input.dtype() == int16 || input.dtype() == uint16) &&
      (!capabilities.storage_buffer_16bit_access ||
       !capabilities.shader_int16)) {
    omarchy::unsupported(name + " 16-bit capability", out);
  }
  if (argsort) {
    if (out.dtype() != uint32) {
      omarchy::unsupported(name + " output dtype", out);
    }
  } else if (input.dtype() != out.dtype()) {
    omarchy::unsupported(name + " dtype", out);
  }
}

// One workgroup bitonic-sorts one row of up to 1024 elements, and the
// wide-row stage below sorts longer rows by slicing each padded row into
// 1024-element chunks. Partition and ArgPartition route here too: a full
// sort satisfies the partition contract, the same redirect the upstream
// Metal backend makes.
constexpr size_t kSortMaxRowLength = 1024;

void dispatch_sort_wide(
    const std::string& name,
    const array& src,
    array& out,
    bool argsort,
    int kth,
    omarchy::CommandEncoder& encoder,
    const Stream& s);
void dispatch_sort(
    const std::string& name,
    const array& input,
    array& out,
    bool argsort,
    int kth,
    omarchy::CommandEncoder& encoder,
    const Stream& s) {
  // |s| comes from the caller's primitive-bearing output array. The
  // any-axis wrapper dispatches on temps built with no primitive, so
  // out.primitive().stream() is not a legal way to recover the stream
  // down here.
  std::optional<array> dense_temp;
  const array& src = ensure_dense(
      input,
      input.flags().row_contiguous,
      dense_temp,
      encoder,
      s);
  size_t row_length = src.shape(-1);
  if (row_length > kSortMaxRowLength) {
    dispatch_sort_wide(name, src, out, argsort, kth, encoder, s);
    return;
  }
  out.set_data(allocate_omarchy(out.nbytes()));
  if (out.size() == 0) {
    return;
  }
  size_t rows = src.size() / row_length;
  uint32_t output_size = checked_u32(rows, name, out);
  omarchy::ComputeParams params;
  params.count = checked_u32(out.size(), name, out);
  params.reduce_size = checked_u32(row_length, name, out);
  params.output_size = output_size;
  params.lhs_offset = checked_item_offset(src, src.size(), name, out);
  params.output_offset = checked_item_offset(out, out.size(), name, out);
  std::array<omarchy::ComputeBinding, 3> bindings{
      binding(src), binding(src), binding(out)};
  omarchy::ComputeKernel kernel;
  switch (input.dtype()) {
    case int32:
      kernel = argsort ? omarchy::ComputeKernel::ArgSortI32
                       : omarchy::ComputeKernel::SortI32;
      break;
    case uint32:
      kernel = argsort ? omarchy::ComputeKernel::ArgSortU32
                       : omarchy::ComputeKernel::SortU32;
      break;
    case complex64:
      kernel = argsort ? omarchy::ComputeKernel::ArgSortC64
                       : omarchy::ComputeKernel::SortC64;
      break;
    case int8:
      // Byte rows ride uint32 words with the sign-bit-flip key map.
      kernel = argsort ? omarchy::ComputeKernel::ArgSortI8
                       : omarchy::ComputeKernel::SortI8;
      break;
    case uint8:
      kernel = argsort ? omarchy::ComputeKernel::ArgSortU8
                       : omarchy::ComputeKernel::SortU8;
      break;
    case int16:
      kernel = argsort ? omarchy::ComputeKernel::ArgSortI16
                       : omarchy::ComputeKernel::SortI16;
      break;
    case uint16:
      kernel = argsort ? omarchy::ComputeKernel::ArgSortU16
                       : omarchy::ComputeKernel::SortU16;
      break;
    default:
      kernel = argsort ? select_float_kernel(
                             input.dtype(),
                             omarchy::ComputeKernel::ArgSortF32,
                             omarchy::ComputeKernel::ArgSortF16,
                             omarchy::ComputeKernel::ArgSortBF16)
                       : select_float_kernel(
                             input.dtype(),
                             omarchy::ComputeKernel::SortF32,
                             omarchy::ComputeKernel::SortF16,
                             omarchy::ComputeKernel::SortBF16);
      break;
  }
  encoder.dispatch_compute(
      kernel,
      bindings,
      params,
      std::min(output_size, omarchy::kMaxComputeGroupCountX));
}

// Wide-row sort: the multi-block continuation of the suffix kernel. Each
// padded row is a power-of-two length P with the PAD sentinel in
// [row_length, P), sliced into 1024-element chunks that the suffix
// kernel sorts. Chunk mode runs the chunk-local bitonic network with the
// final k stage directed by chunk parity, which is exactly the state the
// k <= 1024 stages of the full bitonic network leave behind: even chunks
// ascending, odd chunks descending. One merge dispatch per network stage
// (block k, sub-stage j) then sorts each padded row in place over global
// memory - a compare-exchange stage touches disjoint pairs, so no
// ping-pong buffer is needed - and the real prefix is copied out. Any
// row length sorts; the hard ceilings are the backend-wide u32
// element-count and index-span limits plus the int-typed Shape dims, so
// a padded element count over INT32_MAX refuses by name instead of
// wrapping.
void dispatch_sort_wide(
    const std::string& name,
    const array& src,
    array& out,
    bool argsort,
    int kth,
    omarchy::CommandEncoder& encoder,
    const Stream& s) {
  size_t row_length = src.shape(-1);
  size_t rows = src.size() / row_length;
  // Attn128: value Partition with a small k on long rows is a selection,
  // not a sort. mx.topk lowers to partition(a, -k) plus a tail slice, so
  // only the tail k values are observable (upstream leaves the rest of the
  // partitioned row unspecified beyond the partition property); the sort
  // path answers that with a pad-and-copy, a chunk sort and one merge
  // dispatch per bitonic stage - about ten dispatches for a 152k row. The
  // selection kernel does it in one. ArgPartition keeps the full sort: its
  // index output is pinned to the sorted order, and the small rows and
  // integer/complex dtypes keep it too. kth < 0 (callers without a kth,
  // like ArgSort) also keeps the sort.
  const int64_t topk =
      kth >= 0 ? static_cast<int64_t>(row_length) - kth : -1;
  // 16-bit (f16/bf16) rows take the same selection route as float32 on
  // every chip: doctest bit-exact against device-held input words on the
  // M2 Max (G14, 2026-10-01, attn128 receipt) and on the M1 Max (T6001,
  // G13C, one-dispatch asserts active), 2.5-3.2x faster than the sort
  // route on 1 x 151936 rows, identical sampler ids.
  const bool selection_dtype = src.dtype() == float32 ||
      src.dtype() == float16 || src.dtype() == bfloat16;
  if (!argsort && kth >= 0 && kth < static_cast<int>(row_length) &&
      selection_dtype &&
      rows >= 1 && rows <= 256 && topk >= 1 && topk <= 256) {
    out.set_data(allocate_omarchy(out.nbytes()));
    omarchy::ComputeParams params;
    params.count = checked_u32(out.size(), name, out);
    params.matrix_m = checked_u32(static_cast<uint32_t>(kth), name, out);
    params.matrix_n = checked_u32(static_cast<uint32_t>(topk), name, out);
    params.matrix_k = checked_u32(row_length, name, out);
    params.lhs_offset = checked_item_offset(src, src.size(), name, out);
    params.output_offset = checked_item_offset(out, out.size(), name, out);
    std::array<omarchy::ComputeBinding, 2> bindings{
        binding(src), binding(out)};
    omarchy::ComputeKernel kernel = select_float_kernel(
        src.dtype(),
        omarchy::ComputeKernel::PartitionSmallKF32,
        omarchy::ComputeKernel::PartitionSmallKF16,
        omarchy::ComputeKernel::PartitionSmallKBF16);
    encoder.dispatch_compute(
        kernel,
        bindings,
        params,
        checked_u32(rows, name, out));
    return;
  }
  size_t padded = 1;
  while (padded < row_length) {
    padded <<= 1;
  }
  constexpr size_t chunk = kSortMaxRowLength;
  size_t chunks_per_row = padded / chunk;
  if (rows * padded >
      static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
    omarchy::unsupported(name + " row element count", out);
  }
  uint32_t padded_elems = checked_u32(rows * padded, name, out);
  uint32_t chunk_count = checked_u32(rows * chunks_per_row, name, out);

  out.set_data(allocate_omarchy(out.nbytes()));
  if (out.size() == 0) {
    return;
  }

  // The chunk stage always sorts a value pipeline. ArgSort adds an index
  // pipeline; complex value sort also keeps it because distinct NaNs are
  // equivalent keys whose source order remains observable in the output.
  omarchy::ComputeKernel value_kernel;
  omarchy::ComputeKernel arg_kernel;
  omarchy::ComputeKernel merge_kernel;
  if (src.dtype() == int32 || src.dtype() == uint32) {
    value_kernel = src.dtype() == int32 ? omarchy::ComputeKernel::SortI32
                                        : omarchy::ComputeKernel::SortU32;
    arg_kernel = src.dtype() == int32 ? omarchy::ComputeKernel::ArgSortI32
                                      : omarchy::ComputeKernel::ArgSortU32;
    merge_kernel = argsort
        ? (src.dtype() == int32 ? omarchy::ComputeKernel::ArgSortMergeI32
                                : omarchy::ComputeKernel::ArgSortMergeU32)
        : (src.dtype() == int32 ? omarchy::ComputeKernel::SortMergeI32
                                : omarchy::ComputeKernel::SortMergeU32);
  } else if (src.dtype() == complex64) {
    value_kernel = omarchy::ComputeKernel::SortC64;
    arg_kernel = omarchy::ComputeKernel::ArgSortC64;
    merge_kernel = omarchy::ComputeKernel::ArgSortMergeC64;
  } else {
    value_kernel = select_float_kernel(
        src.dtype(),
        omarchy::ComputeKernel::SortF32,
        omarchy::ComputeKernel::SortF16,
        omarchy::ComputeKernel::SortBF16);
    arg_kernel = select_float_kernel(
        src.dtype(),
        omarchy::ComputeKernel::ArgSortF32,
        omarchy::ComputeKernel::ArgSortF16,
        omarchy::ComputeKernel::ArgSortBF16);
    merge_kernel = argsort
        ? select_float_kernel(
              src.dtype(),
              omarchy::ComputeKernel::ArgSortMergeF32,
              omarchy::ComputeKernel::ArgSortMergeF16,
              omarchy::ComputeKernel::ArgSortMergeBF16)
        : select_float_kernel(
              src.dtype(),
              omarchy::ComputeKernel::SortMergeF32,
              omarchy::ComputeKernel::SortMergeF16,
              omarchy::ComputeKernel::SortMergeBF16);
  }

  // The chunk stage reads the source copy and writes the sorted keys
  // (plus source indices when the merge must preserve them). The
  // sentinel word pads every dtype: float words become NaN keys, both
  // complex components become NaN, int32 reads 0x7fffffff whose sign-flip
  // mapping is the largest key, and unsigned words are already maximal.
  // The suffix kernel binds its input read-only and its output
  // write-only, so the chunk stage needs a second padded buffer: the
  // pad-and-copy lands in |padded_src| and the sorted chunks land in
  // |keys|, where the merge stages then run in place.
  array padded_src(
      Shape{static_cast<int>(rows), static_cast<int>(padded)},
      src.dtype(),
      nullptr,
      {});
  array keys(
      Shape{static_cast<int>(rows), static_cast<int>(padded)},
      src.dtype(),
      nullptr,
      {});
  padded_src.set_data(allocate_omarchy(padded_src.nbytes()));
  keys.set_data(allocate_omarchy(keys.nbytes()));
  encoder.add_temporary(padded_src);
  encoder.add_temporary(keys);
  uint32_t pad_word = src.dtype() == int32 ? 0x7fffffffu : 0xffffffffu;
  auto* src_storage =
      static_cast<omarchy::VulkanBuffer*>(padded_src.buffer().ptr());
  encoder.fill_buffer(src_storage->buffer, pad_word, padded_src.nbytes(), 0);
  copy_gpu_inplace(
      src,
      padded_src,
      Shape{static_cast<int>(rows), static_cast<int>(row_length)},
      Strides{static_cast<int>(row_length), 1},
      Strides{static_cast<int>(padded), 1},
      /* i_offset = */ 0,
      /* o_offset = */ 0,
      CopyType::GeneralGeneral,
      s);
  bool track_indices = argsort || src.dtype() == complex64;
  array idx = array(Shape{0}, uint32, nullptr, {});
  if (track_indices) {
    idx = array(
        Shape{static_cast<int>(rows), static_cast<int>(padded)},
        uint32,
        nullptr,
        {});
    idx.set_data(allocate_omarchy(idx.nbytes()));
    encoder.add_temporary(idx);
  }

  // In-block stage: one suffix dispatch sorts every 1024-element chunk.
  // rhs_size carries the chunks-per-row count that directs each chunk's
  // final stage and, for argsort, turns chunk-local positions into row
  // positions.
  omarchy::ComputeParams params;
  params.count = padded_elems;
  params.reduce_size = static_cast<uint32_t>(chunk);
  params.rhs_size = checked_u32(chunks_per_row, name, out);
  params.output_size = chunk_count;
  std::array<omarchy::ComputeBinding, 3> sort_bindings{
      binding(padded_src), binding(padded_src), binding(keys)};
  encoder.dispatch_compute(
      value_kernel,
      sort_bindings,
      params,
      std::min(chunk_count, omarchy::kMaxComputeGroupCountX));
  if (track_indices) {
    std::array<omarchy::ComputeBinding, 3> arg_bindings{
        binding(padded_src), binding(padded_src), binding(idx)};
    encoder.dispatch_compute(
        arg_kernel,
        arg_bindings,
        params,
        std::min(chunk_count, omarchy::kMaxComputeGroupCountX));
  }

  // Merge stages: one in-place dispatch per (k, j) pair, with the index
  // buffer in lockstep when stable source order remains observable.
  omarchy::ComputeParams merge_params;
  merge_params.count = padded_elems;
  merge_params.reduce_size = checked_u32(padded, name, out);
  for (uint64_t k = 2 * chunk; k <= padded; k <<= 1) {
    for (uint64_t j = k >> 1; j >= 1; j >>= 1) {
      merge_params.lhs_size = static_cast<uint32_t>(k);
      merge_params.rhs_size = static_cast<uint32_t>(j);
      if (track_indices) {
        std::array<omarchy::ComputeBinding, 2> merge_bindings{
            binding(keys), binding(idx)};
        encoder.dispatch_compute(
            merge_kernel,
            merge_bindings,
            merge_params,
            omarchy::compute_dispatch_group_count(padded_elems));
      } else {
        std::array<omarchy::ComputeBinding, 1> merge_bindings{binding(keys)};
        encoder.dispatch_compute(
            merge_kernel,
            merge_bindings,
            merge_params,
            omarchy::compute_dispatch_group_count(padded_elems));
      }
    }
  }

  // The first row_length positions of each padded row are the sorted
  // row: values for the value variant, source indices for argsort.
  const array& result = argsort ? idx : keys;
  copy_gpu_inplace(
      result,
      out,
      Shape{static_cast<int>(rows), static_cast<int>(row_length)},
      Strides{static_cast<int>(padded), 1},
      Strides{static_cast<int>(row_length), 1},
      /* i_offset = */ 0,
      /* o_offset = */ 0,
      CopyType::GeneralGeneral,
      s);
}
// Any-axis sort family. The suffix kernel sorts one row-contiguous row
// per workgroup, so a non-suffix axis rides the general strided-copy
// engine: move the sorted axis to the end (the same materialization a
// Transpose node takes), run the suffix kernel, and write the result
// back through the inverse permutation. Values keep the input dtype;
// argsort writes uint32 indices.
struct AxisMoveTables {
  Shape shape;
  Strides in_strides;
  Strides moved_strides;
};

// Shape tables that move `axis` of `input` to the end: the moved shape,
// the input strides read in moved order, and the moved shape's
// row-major strides for the dense temp.
AxisMoveTables axis_move_tables(const array& input, int axis) {
  AxisMoveTables tables;
  for (int i = 0; i < input.ndim(); ++i) {
    if (i == axis) {
      continue;
    }
    tables.shape.push_back(input.shape(i));
    tables.in_strides.push_back(input.strides()[i]);
  }
  tables.shape.push_back(input.shape(axis));
  tables.in_strides.push_back(input.strides()[axis]);
  // The dense temp is read as row-major rows by the suffix kernel, so
  // its strides run from the last moved dim backwards.
  tables.moved_strides = Strides(tables.shape.size(), 1);
  for (int i = static_cast<int>(tables.shape.size()) - 2; i >= 0; --i) {
    tables.moved_strides[i] =
        tables.moved_strides[i + 1] * tables.shape[i + 1];
  }
  return tables;
}

// The output strides that undo an axis move: the kept dims in original
// order, then the moved axis, matching the moved dim order.
Strides permuted_out_strides(const array& out, int axis) {
  Strides strides;
  for (int i = 0; i < out.ndim(); ++i) {
    if (i != axis) {
      strides.push_back(out.strides()[i]);
    }
  }
  strides.push_back(out.strides()[axis]);
  return strides;
}

void dispatch_sort_any_axis(
    const std::string& name,
    const array& input,
    array& out,
    int axis,
    bool argsort,
    int kth,
    omarchy::CommandEncoder& encoder) {
  // |out| carries the Sort/ArgSort/Partition primitive here, so its
  // stream is the authoritative one for every temp and sub-dispatch.
  auto& s = out.primitive().stream();
  if (axis == input.ndim() - 1) {
    dispatch_sort(name, input, out, argsort, kth, encoder, s);
    return;
  }
  AxisMoveTables tables = axis_move_tables(input, axis);
  out.set_data(allocate_omarchy(out.nbytes()));
  array moved(tables.shape, input.dtype(), nullptr, {});
  moved.set_data(allocate_omarchy(moved.nbytes()));
  array sorted(tables.shape, out.dtype(), nullptr, {});
  if (out.size() != 0) {
    copy_gpu_inplace(
        input,
        moved,
        tables.shape,
        tables.in_strides,
        tables.moved_strides,
        /* i_offset = */ 0,
        /* o_offset = */ 0,
        CopyType::GeneralGeneral,
        s);
    dispatch_sort(name, moved, sorted, argsort, kth, encoder, s);
    copy_gpu_inplace(
        sorted,
        out,
        tables.shape,
        tables.moved_strides,
        permuted_out_strides(out, axis),
        /* i_offset = */ 0,
        /* o_offset = */ 0,
        CopyType::GeneralGeneral,
        s);
  }
  encoder.add_temporary(moved);
  encoder.add_temporary(sorted);
}
// Last-axis softmax. The Softmax primitive is only constructed for a
// last-axis reduction (mlx/ops.cpp softmax), so no suffix-axis check is
// needed here. The shader accumulates in float32 for every dtype, which
// also covers the precise flag. ScaledDotProductAttention shares this
// dispatch for its float32 score normalization.
// causal=true selects the shader's causal mode; causal_offset is the key
// length minus query length and may be negative when the query outgrew
// the key (a ragged causal decode tail), so it can not double as the
// mode sentinel.
void dispatch_softmax(
    const std::string& name,
    const array& input,
    array& out,
    const Stream& s,
    const array* sinks = nullptr,
    int q_len = 0,
    bool causal = false,
    int causal_offset = 0) {
  auto& encoder = omarchy::get_command_encoder(s);
  require_float_dtype(name, input, out, encoder);
  std::optional<array> dense_temp;
  const array& src =
      ensure_dense(input, input.flags().row_contiguous, dense_temp, encoder, s);
  size_t row_length = src.shape(-1);
  size_t rows = src.size() / row_length;
  // Same shared-buffer-view guard as dispatch_matmul (see there): a
  // destination with existing storage keeps it; reallocating detaches the
  // view and the softmax lands in detached scratch (2026-10-07).
  if (out.data_shared_ptr() == nullptr) {
    out.set_data(allocate_omarchy(out.nbytes()));
  }
  if (out.size() == 0) {
    return;
  }
  uint32_t output_size = checked_u32(rows, name, out);
  omarchy::ComputeParams params;
  params.count = checked_u32(out.size(), name, out);
  params.reduce_size = checked_u32(row_length, name, out);
  params.output_size = output_size;
  params.lhs_offset = checked_item_offset(src, src.size(), name, out);
  params.output_offset = checked_item_offset(out, out.size(), name, out);
  std::optional<array> dense_sinks;
  if (sinks != nullptr) {
    sinks = &ensure_dense(
        *sinks, sinks->flags().row_contiguous, dense_sinks, encoder, s);
    params.operation = 1u;
    params.rhs_offset = checked_item_offset(*sinks, sinks->size(), name, out);
    params.matrix_m = checked_u32(q_len, name, out);
    params.matrix_n = checked_u32(sinks->size(), name, out);
  }
  if (causal) {
    params.flags = 1u;
    params.aux_size = checked_u32(q_len, name, out);
    // Two's complement on purpose: negative offsets ride the same u32
    // and the shader recovers the signed value per row.
    params.aux_offset = static_cast<uint32_t>(causal_offset);
  }
  std::array<omarchy::ComputeBinding, 3> bindings{
      binding(src),
      sinks != nullptr ? binding(*sinks) : binding(src),
      binding(out)};
  auto kernel = select_float_kernel(
      out.dtype(),
      omarchy::ComputeKernel::SoftmaxF32,
      omarchy::ComputeKernel::SoftmaxF16,
      omarchy::ComputeKernel::SoftmaxBF16);
  encoder.dispatch_compute(
      kernel,
      bindings,
      params,
      std::min(output_size, omarchy::kMaxComputeGroupCountX));
}

// The general-axis reduction family: integer dtypes, Any/All, and every
// non-suffix axis position. The selector matches the switch in
// shaders/reduce_general.comp.
enum ReduceOperation : uint32_t {
  ReduceSumOperation,
  ReduceProdOperation,
  ReduceMinOperation,
  ReduceMaxOperation,
  ReduceAnyOperation,
  ReduceAllOperation,
};

// Capability gate for a float input whose output is a different dtype;
// Any/All produce bool from float input, so require_float_dtype's
// input-equals-output rule does not apply.
void require_float_input(
    const std::string& name,
    const array& input,
    const array& out,
    omarchy::CommandEncoder& encoder) {
  const auto& capabilities = encoder.device().capabilities();
  if (input.dtype() == float16 &&
      (!capabilities.shader_float16 ||
       !capabilities.storage_buffer_16bit_access)) {
    omarchy::unsupported(name + " float16 capability", out);
  }
  if (input.dtype() == bfloat16 &&
      (!capabilities.storage_buffer_16bit_access ||
       !capabilities.shader_int16)) {
    omarchy::unsupported(name + " bfloat16 capability", out);
  }
  if ((input.dtype() == int16 || input.dtype() == uint16) &&
      (!capabilities.storage_buffer_16bit_access ||
       !capabilities.shader_int16)) {
    omarchy::unsupported(name + " 16-bit capability", out);
  }
}

omarchy::ComputeKernel select_anyall_kernel(Dtype input_dtype) {
  switch (input_dtype) {
    case bool_:
      return omarchy::ComputeKernel::AnyAllBool;
    case int32:
      return omarchy::ComputeKernel::AnyAllI32;
    case uint32:
      return omarchy::ComputeKernel::AnyAllU32;
    case float16:
      return omarchy::ComputeKernel::AnyAllF16;
    case bfloat16:
      return omarchy::ComputeKernel::AnyAllBF16;
    default:
      return omarchy::ComputeKernel::AnyAllF32;
  }
}

omarchy::ComputeKernel select_reduce_general_kernel(Dtype dtype) {
  switch (dtype) {
    case bool_:
      return omarchy::ComputeKernel::ReduceGeneralBool;
    case int8:
      return omarchy::ComputeKernel::ReduceGeneralI8;
    case uint8:
      return omarchy::ComputeKernel::ReduceGeneralU8;
    case int16:
      return omarchy::ComputeKernel::ReduceGeneralI16;
    case uint16:
      return omarchy::ComputeKernel::ReduceGeneralU16;
    case int32:
      return omarchy::ComputeKernel::ReduceGeneralI32;
    case uint32:
      return omarchy::ComputeKernel::ReduceGeneralU32;
    case int64:
      return omarchy::ComputeKernel::ReduceGeneralI64;
    case uint64:
      return omarchy::ComputeKernel::ReduceGeneralU64;
    case complex64:
      return omarchy::ComputeKernel::ReduceGeneralComplex;
    case float16:
      return omarchy::ComputeKernel::ReduceGeneralF16;
    case bfloat16:
      return omarchy::ComputeKernel::ReduceGeneralBF16;
    default:
      return omarchy::ComputeKernel::ReduceGeneralF32;
  }
}

struct ReductionAxis {
  uint32_t extent;
  uint32_t stride;
  bool reduced;
};

std::vector<ReductionAxis> collapse_reduction_axes(
    const std::string& operation_name,
    const array& input,
    const array& out,
    const std::vector<int>& axes) {
  std::vector<bool> reduction_mask(input.ndim(), false);
  for (int axis : axes) {
    if (axis < 0 || axis >= input.ndim()) {
      omarchy::unsupported(operation_name + " axes", out);
    }
    reduction_mask[axis] = true;
  }

  std::vector<ReductionAxis> collapsed;
  collapsed.reserve(input.ndim());
  for (int axis = 0; axis < input.ndim(); ++axis) {
    int extent = input.shape(axis);
    if (extent == 1) {
      continue;
    }
    int64_t raw_stride = extent == 0 ? 0 : input.strides()[axis];
    if (raw_stride < 0 ||
        static_cast<uint64_t>(raw_stride) >
            std::numeric_limits<uint32_t>::max()) {
      omarchy::unsupported(operation_name + " stride", out);
    }
    uint32_t axis_extent = checked_u32(
        static_cast<size_t>(extent), operation_name + " shape", out);
    uint32_t axis_stride = static_cast<uint32_t>(raw_stride);
    bool reduced = reduction_mask[axis];
    bool merge = !collapsed.empty() && collapsed.back().reduced == reduced &&
        axis_extent != 0 &&
        ((collapsed.back().stride == 0 && axis_stride == 0) ||
         static_cast<uint64_t>(axis_stride) * axis_extent ==
             collapsed.back().stride);
    if (!merge) {
      collapsed.push_back({axis_extent, axis_stride, reduced});
      continue;
    }
    uint64_t merged_extent =
        static_cast<uint64_t>(collapsed.back().extent) * axis_extent;
    if (merged_extent > std::numeric_limits<uint32_t>::max()) {
      omarchy::unsupported(operation_name + " shape", out);
    }
    collapsed.back().extent = static_cast<uint32_t>(merged_extent);
    collapsed.back().stride = axis_stride;
  }
  return collapsed;
}

void dispatch_reduce_general(
    const std::string& operation_name,
    uint32_t operation,
    const array& input,
    array& out,
    const std::vector<int>& axes,
    omarchy::CommandEncoder& encoder,
    omarchy::ComputeKernel kernel) {
  // Flip-style views carry negative strides; the kernel walk uses
  // unsigned offsets from the base pointer, so materialize a dense copy
  // first. Other strided views reduce in place as before.
  bool negative_strides = false;
  for (int axis = 0; axis < input.ndim(); ++axis) {
    negative_strides = negative_strides || input.strides()[axis] < 0;
  }
  std::optional<array> dense_temp;
  const array& src = ensure_dense(
      input,
      !negative_strides,
      dense_temp,
      encoder,
      out.primitive().stream());
  auto collapsed =
      collapse_reduction_axes(operation_name, src, out, axes);
  std::vector<ReductionAxis> kept;
  std::vector<ReductionAxis> reduced;
  kept.reserve(collapsed.size());
  reduced.reserve(collapsed.size());
  for (const auto& axis : collapsed) {
    (axis.reduced ? reduced : kept).push_back(axis);
  }

  uint64_t reduce_size = 1;
  for (const auto& axis : reduced) {
    reduce_size *= axis.extent;
    if (reduce_size > std::numeric_limits<uint32_t>::max()) {
      omarchy::unsupported(operation_name + " reduction size", out);
    }
  }
  out.set_data(allocate_omarchy(out.nbytes()));
  if (out.size() == 0) {
    return;
  }
  uint32_t output_size = checked_u32(out.size(), operation_name, out);
  uint32_t reduce_size_u32 = static_cast<uint32_t>(reduce_size);
  const array& bound_input = src.size() == 0 ? out : src;
  constexpr uint32_t kReduceGeneralChunkTrips = 4096;
  uint32_t chunks = reduce_size_u32 == 0
      ? 1u
      : (reduce_size_u32 + kReduceGeneralChunkTrips - 1u) /
          kReduceGeneralChunkTrips;
  if (chunks == 0) {
    chunks = 1;
  }
  bool bool_out = out.dtype() == bool_;
  // The scratch width follows the shader accumulator, not the output:
  // narrow integers accumulate in 32 bits, complex64 keeps two float
  Dtype scratch_dtype = float32;
  uint64_t words_per_partial = 1;
  switch (src.dtype()) {
    case bool_:
    case int8:
    case int16:
    case int32:
      scratch_dtype = int32;
      break;
    case uint8:
    case uint16:
    case uint32:
      scratch_dtype = uint32;
      break;
    case int64:
      scratch_dtype = int64;
      break;
    case uint64:
      scratch_dtype = uint64;
      break;
    case complex64:
      scratch_dtype = float32;
      words_per_partial = 2;
      break;
    default:
      scratch_dtype = float32;
      break;
  }
  if (bool_out) {
    scratch_dtype = uint32;
  }
  uint64_t scratch_elems =
      static_cast<uint64_t>(output_size) * chunks * words_per_partial;
  uint64_t partial_pairs = static_cast<uint64_t>(output_size) * chunks;
  if (partial_pairs > (1ull << 25)) {
    omarchy::unsupported(
        operation_name + " reduction split exceeds scratch budget", out);
  }
  array scratch(
      Shape{static_cast<int>(scratch_elems)}, scratch_dtype, nullptr, {});
  scratch.set_data(allocate_omarchy(scratch.nbytes()));
  encoder.add_temporary(scratch);

  omarchy::ComputeParams params;
  params.count = output_size;
  params.operation = operation;
  params.reduce_size = reduce_size_u32;
  params.output_size = output_size;
  params.lhs_offset = checked_item_offset(
      bound_input, src.size(), operation_name, out);
  params.output_offset = checked_item_offset(
      out, out.size(), operation_name, out);
  params.dims = checked_u32(kept.size(), operation_name + " rank", out);
  params.matrix_m =
      checked_u32(reduced.size(), operation_name + " rank", out);
  params.matrix_n = chunks;

  uint64_t input_span = 0;
  if (reduce_size_u32 != 0) {
    for (const auto& axis : collapsed) {
      uint64_t term =
          static_cast<uint64_t>(axis.extent - 1u) * axis.stride;
      if (term > std::numeric_limits<uint32_t>::max() - input_span) {
        omarchy::unsupported(operation_name + " index span", out);
      }
      input_span += term;
    }
    if (!omarchy::compute_index_span_fits(
            params.lhs_offset, input_span + 1)) {
      omarchy::unsupported(operation_name + " index span", out);
    }
    uint64_t input_bytes =
        (static_cast<uint64_t>(params.lhs_offset) + input_span + 1) *
        src.itemsize();
    if (input_bytes > binding(src).range) {
      omarchy::unsupported(operation_name + " input allocation", out);
    }
  }

  std::optional<array> axis_metadata;
  size_t collapsed_rank = kept.size() + reduced.size();
  if (collapsed_rank <= 4) {
    for (size_t index = 0; index < kept.size(); ++index) {
      params.shape[index] = kept[index].extent;
      params.in_strides[index] = kept[index].stride;
    }
    for (size_t index = 0; index < reduced.size(); ++index) {
      params.shape[kept.size() + index] = reduced[index].extent;
      params.out_strides[index] = reduced[index].stride;
    }
  } else {
    // reduce_general.comp stages the 2 * rank metadata words in a
    // 512-word shared array, so the packed rank is capped at 256.
    if (collapsed_rank > 256) {
      omarchy::unsupported(operation_name + " rank", out);
    }
    std::vector<uint32_t> words;
    words.reserve(2 * collapsed_rank);
    for (const auto& axis : kept) {
      words.push_back(axis.extent);
    }
    for (const auto& axis : reduced) {
      words.push_back(axis.extent);
    }
    for (const auto& axis : kept) {
      words.push_back(axis.stride);
    }
    for (const auto& axis : reduced) {
      words.push_back(axis.stride);
    }
    axis_metadata.emplace(
        Shape{static_cast<int>(words.size())},
        uint32,
        nullptr,
        std::vector<array>{});
    array::Flags flags;
    flags.contiguous = true;
    flags.row_contiguous = true;
    flags.col_contiguous = true;
    axis_metadata->set_data(
        allocate_omarchy(axis_metadata->nbytes()),
        axis_metadata->size(),
        Strides{1},
        flags,
        0);
    std::memcpy(
        axis_metadata->buffer().raw_ptr(), words.data(), axis_metadata->nbytes());
    encoder.add_temporary(*axis_metadata);
    params.matrix_k = static_cast<uint32_t>(collapsed_rank);
  }

  auto run_phase = [&](uint32_t flags, uint32_t dispatch_count) {
    params.flags = flags;
    const array& metadata = axis_metadata ? *axis_metadata : scratch;
    std::array<omarchy::ComputeBinding, 4> bindings{
        binding(bound_input), binding(scratch), binding(out), binding(metadata)};
    encoder.dispatch_compute(
        kernel,
        bindings,
        params,
        omarchy::compute_dispatch_group_count(dispatch_count));
  };

  if (bool_out) {
    uint32_t word_count = checked_u32(
        (static_cast<uint64_t>(output_size) + 3) / 4,
        operation_name,
        out);
    if (chunks == 1) {
      run_phase(0u | 2u, word_count);
    } else {
      run_phase(0u, checked_u32(partial_pairs, operation_name, out));
      run_phase(1u, word_count);
    }
  } else if (chunks == 1) {
    run_phase(0u | 2u, output_size);
  } else {
    run_phase(0u, checked_u32(partial_pairs, operation_name, out));
    run_phase(1u, output_size);
  }
}
// ---------------------------------------------------------------------------
// Wave 5: indexing and scatter. Shared helpers live in this block; the
// eval functions sit at their alphabetical primitive sites below.
// ---------------------------------------------------------------------------

// Scatter index words: 0 = int32, 1 = uint32, 2 = int64 read as two
// little-endian words (the same encoding the gather kernels use).
uint32_t scatter_index_mode(
    const array& indices,
    const array& out,
    const std::string& name) {
  if (indices.dtype() == int32) {
    return 0;
  }
  if (indices.dtype() == uint32) {
    return 1;
  }
  if (indices.dtype() == int64) {
    return 2;
  }
  omarchy::unsupported(name + " index dtype", out);
}

uint32_t scatter_index_offset(
    const array& indices,
    const array& out,
    const std::string& name) {
  uint32_t offset = checked_item_offset(indices, indices.size(), name, out);
  if (indices.dtype() == int64) {
    if (offset > std::numeric_limits<uint32_t>::max() / 2) {
      omarchy::unsupported(name + " index span", out);
    }
    return offset * 2;
  }
  return offset;
}

// Rank/sentinel scratch must outlive the queued commands, so it rides
// the encoder temporaries.
array make_u32_scratch(size_t count, omarchy::CommandEncoder& encoder) {
  Shape shape{static_cast<int>(count)};
  array scratch(std::move(shape), uint32, nullptr, {});
  scratch.set_data(allocate_omarchy(scratch.nbytes()));
  encoder.add_temporary(scratch);
  return scratch;
}

void dispatch_clear_u32(
    array& scratch,
    uint32_t value,
    omarchy::CommandEncoder& encoder) {
  omarchy::ComputeParams params;
  params.count = checked_u32(scratch.size(), "Scatter scratch", scratch);
  params.operation = value;
  std::array<omarchy::ComputeBinding, 1> bindings{binding(scratch)};
  encoder.dispatch_compute(
      omarchy::ComputeKernel::ClearU32,
      bindings,
      params,
      omarchy::compute_dispatch_group_count(params.count));
}

// --- Wave 6: matmul family --------------------------------------------

// True when walking the strides from the last axis meets either the
// packed row-major stride or a broadcast 0 at every non-singleton axis,
// so the buffer's first data_size entries are the logical values in
// order. Bool masks need this property for the flat bool-to-float cast.
bool is_flat_readable(const array& value) {
  const auto& strides = value.strides();
  int64_t expected = 1;
  for (int axis = value.ndim() - 1; axis >= 0; --axis) {
    if (value.shape(axis) == 1) {
      continue;
    }
    if (strides[axis] != expected && strides[axis] != 0) {
      return false;
    }
    if (strides[axis] != 0) {
      expected *= value.shape(axis);
    }
  }
  return true;
}

// True when a batched matrix stack is dense: the gathered base offsets
// are index * matrix_size, which only addresses a packed stack (a
// uniform transposition inside each matrix is still packed).
bool is_dense_batched_matrix(const array& value, bool transposed) {
  int rank = value.ndim();
  if (rank < 2) {
    return false;
  }
  const auto& strides = value.strides();
  int64_t row_stride =
      transposed ? 1 : static_cast<int64_t>(value.shape(rank - 1));
  int64_t column_stride =
      transposed ? static_cast<int64_t>(value.shape(rank - 2)) : 1;
  if (strides[rank - 2] != row_stride || strides[rank - 1] != column_stride) {
    return false;
  }
  int64_t expected =
      static_cast<int64_t>(value.shape(rank - 2)) * value.shape(rank - 1);
  for (int axis = rank - 3; axis >= 0; --axis) {
    if (value.shape(axis) == 1) {
      continue;
    }
    if (strides[axis] != expected) {
      return false;
    }
    expected *= value.shape(axis);
  }
  return true;
}

array make_dense_temp(
    const array& src,
    const std::string& tag,
    array& out,
    omarchy::CommandEncoder& encoder) {
  array temp(src.shape(), src.dtype(), nullptr, {});
  array::Flags flags;
  flags.contiguous = true;
  flags.row_contiguous = true;
  auto max_dim = std::max_element(src.shape().begin(), src.shape().end());
  flags.col_contiguous = temp.size() <= 1 || temp.size() == *max_dim;
  Strides strides(src.ndim(), 1);
  for (int axis = static_cast<int>(src.ndim()) - 2; axis >= 0; --axis) {
    strides[axis] = strides[axis + 1] * src.shape(axis + 1);
  }
  temp.set_data(
      allocate_omarchy(temp.nbytes()), temp.size(), strides, flags, 0);
  encoder.add_temporary(temp);
  return temp;
}

// Casts a flat-readable bool mask to packed float32 values through the
// word-per-four-elements CastBoolF32 kernel.
array cast_bool_mask(
    const array& mask,
    const std::string& tag,
    array& out,
    omarchy::CommandEncoder& encoder) {
  array temp(
      Shape{static_cast<int>(mask.data_size())}, float32, nullptr, {});
  array::Flags flags;
  flags.contiguous = true;
  flags.row_contiguous = true;
  flags.col_contiguous = temp.size() <= 1;
  temp.set_data(
      allocate_omarchy(temp.nbytes()), temp.size(), Strides{1}, flags, 0);
  encoder.add_temporary(temp);
  uint32_t count = checked_u32(mask.data_size(), tag, out);
  if (count == 0) {
    return temp;
  }
  omarchy::ComputeParams params;
  params.count = count;
  params.lhs_size = count;
  params.rhs_size = count;
  params.output_size = count;
  params.lhs_offset =
      checked_item_offset(mask, mask.data_size(), tag, out);
  params.output_offset = 0;
  std::array<omarchy::ComputeBinding, 3> bindings{
      binding(mask), binding(mask), binding(temp)};
  encoder.dispatch_compute(
      omarchy::ComputeKernel::CastBoolF32,
      bindings,
      params,
      omarchy::compute_dispatch_group_count((count + 3) / 4));
  return temp;
}

// Applies one block mask into the dense destination stack. The data side
// reads through its own batch strides (0 = broadcast axis) and matrix
// strides, so one dispatch both materializes a broadcast operand and
// applies the mask; with data and dst sharing a buffer the kernel is a
// per-element map, so in-place masking is safe. The mask is float32
// (bool pre-cast) indexed by its own grid strides.
void dispatch_block_mask(
    const array& data,
    const array& mask,
    const array& mask_logical,
    array& dst,
    int rows,
    int cols,
    int block_size,
    const std::string& tag,
    array& out) {
  auto& encoder = omarchy::get_command_encoder(out.primitive().stream());
  int batch_axes = data.ndim() - 2;
  if (batch_axes > 4) {
    omarchy::unsupported(tag + " mask batch rank", out);
  }
  size_t batch = 1;
  for (int axis = 0; axis < batch_axes; ++axis) {
    batch *= data.shape(axis);
  }
  size_t count = batch * static_cast<size_t>(rows) * cols;
  if (count == 0 || mask.size() == 0) {
    return;
  }
  omarchy::ComputeParams params;
  params.count = checked_u32(count, tag, out);
  // Mask grid strides come from the logical mask (the bound values may
  // be a flat cast temp): the last two axes are (block rows, block
  // columns); higher axes ride out_strides, 0 = broadcast batch axis.
  params.lhs_size = checked_u32(
      mask_logical.strides()[mask_logical.ndim() - 2], tag, out);
  params.rhs_size = checked_u32(
      mask_logical.strides()[mask_logical.ndim() - 1], tag, out);
  params.lhs_offset = checked_item_offset(data, data.size(), tag, out);
  params.rhs_offset = checked_item_offset(mask, mask.size(), tag, out);
  params.output_offset = checked_item_offset(dst, dst.size(), tag, out);
  // Data matrix strides for the (row, column) decode.
  params.aux_size =
      checked_u32(data.strides()[data.ndim() - 2], tag, out);
  params.aux_offset =
      checked_u32(data.strides()[data.ndim() - 1], tag, out);
  params.matrix_m = checked_u32(rows, tag, out);
  params.matrix_n = checked_u32(cols, tag, out);
  params.matrix_k = checked_u32(block_size, tag, out);
  params.dims = static_cast<uint32_t>(batch_axes);
  uint64_t data_span = 0;
  uint64_t mask_span = 0;
  for (int axis = 0; axis < batch_axes; ++axis) {
    uint32_t extent = static_cast<uint32_t>(data.shape(axis));
    uint32_t d_stride =
        static_cast<uint32_t>(data.strides()[axis]);
    uint32_t m_stride =
        static_cast<uint32_t>(mask_logical.strides()[axis]);
    params.shape[axis] = extent;
    params.in_strides[axis] = d_stride;
    params.out_strides[axis] = m_stride;
    data_span += (extent - 1u) * d_stride;
    mask_span += (extent - 1u) * m_stride;
  }
  data_span += (rows - 1) * params.aux_size + (cols - 1) * params.aux_offset;
  mask_span += (params.lhs_size + params.rhs_size) *
      static_cast<uint64_t>(((rows + block_size - 1) / block_size) *
                            ((cols + block_size - 1) / block_size));
  if (!omarchy::compute_index_span_fits(params.lhs_offset, data_span + 1) ||
      !omarchy::compute_index_span_fits(params.rhs_offset, mask_span + 1)) {
    omarchy::unsupported(tag + " mask index span", out);
  }
  std::array<omarchy::ComputeBinding, 3> bindings{
      binding(data), binding(mask), binding(dst)};
  encoder.dispatch_compute(
      omarchy::ComputeKernel::BlockMaskF32,
      bindings,
      params,
      omarchy::compute_dispatch_group_count(params.count));
}

// Non-affine fp-mode quantize direction shared by fast::Quantize and
// the qqmm activation/float-weight paths: fp4 e2m1 or fp8 e4m3 element
// bytes packed little-endian into uint32 words plus one uint8 scale
// byte per group (round-up e8m0 at group 32, e4m3 at group 16 with the
// optional nvfp4 float32 global scale folded into the stored bytes).
// Conversions mirror the pinned Metal fp4.h / fp8.h helpers bit for
// bit. |packed| and |scales| arrive with the caller-allocated shapes:
// packed = in_w.shape with last dim * bits / 32, scales = in_w.shape
// with last dim / group_size. |out| is the error-reporting array.
void dispatch_fp_quantize(
    const std::string& tag,
    const array& in_w,
    array& packed,
    array& scales,
    const std::optional<array>& global_scale,
    int bits,
    int group_size,
    array& out,
    const Stream& s) {
  // The quantize input is a floating matrix; the 16-bit paths need
  // the matching storage capabilities.
  if (
      in_w.dtype() != float16 && in_w.dtype() != bfloat16 &&
      in_w.dtype() != float32) {
    omarchy::unsupported(tag + " input dtype", out);
  }
  auto& encoder = omarchy::get_command_encoder(s);
  const auto& fp_caps = encoder.device().capabilities();
  if (in_w.dtype() == float16 &&
      (!fp_caps.shader_float16 ||
       !fp_caps.storage_buffer_16bit_access)) {
    omarchy::unsupported(tag + " float16 capability", out);
  }
  if (in_w.dtype() == bfloat16 &&
      (!fp_caps.storage_buffer_16bit_access ||
       !fp_caps.shader_int16)) {
    omarchy::unsupported(tag + " bfloat16 capability", out);
  }
  Shape packed_shape = in_w.shape();
  packed_shape.back() = packed_shape.back() * bits / 32;
  Shape parameter_shape = in_w.shape();
  parameter_shape.back() /= group_size;
  if (
      packed.dtype() != uint32 || packed.shape() != packed_shape ||
      scales.dtype() != uint8 || scales.shape() != parameter_shape) {
    omarchy::unsupported(tag + " shape", out);
  }
  std::optional<array> w_temp;
  const array& w =
      ensure_dense(in_w, in_w.flags().row_contiguous, w_temp, encoder, s);
  packed.set_data(allocate_omarchy(packed.nbytes()));
  scales.set_data(allocate_omarchy(scales.nbytes()));
  if (w.size() == 0) {
    return;
  }
  omarchy::ComputeParams params;
  params.count = checked_u32(w.size() / group_size, tag, out);
  params.operation = static_cast<uint32_t>(bits);
  params.reduce_size = static_cast<uint32_t>(group_size);
  params.lhs_offset = checked_item_offset(w, w.size(), tag, out);
  params.rhs_offset =
      checked_item_offset(scales, scales.size(), tag, out);
  params.output_offset =
      checked_item_offset(packed, packed.size(), tag, out);
  if (global_scale) {
    params.flags = 2u; // bit 1: bound global scale
    params.aux_size = checked_item_offset(*global_scale, 1, tag, out);
  }
  std::array<omarchy::ComputeBinding, 4> bindings{
      binding(w),
      binding(packed),
      binding(scales),
      global_scale ? binding(*global_scale) : binding(scales)};
  auto kernel = select_float_kernel(
      in_w.dtype(),
      omarchy::ComputeKernel::QuantizeFpF32,
      omarchy::ComputeKernel::QuantizeFpF16,
      omarchy::ComputeKernel::QuantizeFpBF16);
  encoder.dispatch_compute(
      kernel,
      bindings,
      params,
      omarchy::compute_dispatch_group_count(params.count));
}

// Non-affine fp-mode dequantize direction: packed codes plus uint8
// scale bytes back to the floating storage dtype. fast::Quantize's
// dequantize mode and the qqmm activation fake-quantization share the
// kernel parameterization; for qqmm the output is the fake-quantized
// activation the matmul consumes. A bound global scale divides the
// decoded scale by the 2688 encode factor, mirroring dequant.comp.
void dispatch_fp_dequantize(
    const std::string& tag,
    const array& in_packed,
    const array& in_scales,
    array& out,
    const std::optional<array>& global_scale,
    int bits,
    int group_size,
    const Stream& s) {
  if (in_packed.dtype() != uint32 || in_scales.dtype() != uint8) {
    omarchy::unsupported(tag + " weight dtype", out);
  }
  if (
      out.dtype() != float16 && out.dtype() != bfloat16 &&
      out.dtype() != float32) {
    omarchy::unsupported(tag + " scales dtype", out);
  }
  auto& encoder = omarchy::get_command_encoder(s);
  {
    // The 16-bit outputs need the matching storage capabilities.
    const auto& fp_caps = encoder.device().capabilities();
    if (out.dtype() == float16 &&
        (!fp_caps.shader_float16 ||
         !fp_caps.storage_buffer_16bit_access)) {
      omarchy::unsupported(tag + " float16 capability", out);
    }
    if (out.dtype() == bfloat16 &&
        (!fp_caps.storage_buffer_16bit_access ||
         !fp_caps.shader_int16)) {
      omarchy::unsupported(tag + " bfloat16 capability", out);
    }
  }
  if (
      in_packed.shape().size() != in_scales.shape().size() ||
      in_scales.shape(-1) * static_cast<uint64_t>(group_size) !=
          static_cast<uint64_t>(in_packed.shape(-1)) * 32u / bits) {
    omarchy::unsupported(tag + " shape", out);
  }
  if (!std::equal(
          in_packed.shape().begin(),
          in_packed.shape().end() - 1,
          in_scales.shape().begin())) {
    omarchy::unsupported(tag + " shape", out);
  }
  std::optional<array> packed_temp;
  std::optional<array> scales_temp;
  const array& w = ensure_dense(
      in_packed, in_packed.flags().row_contiguous, packed_temp, encoder, s);
  const array& scales_d = ensure_dense(
      in_scales,
      in_scales.flags().row_contiguous,
      scales_temp,
      encoder,
      s);
  out.set_data(allocate_omarchy(out.nbytes()));
  if (out.size() == 0 || w.size() == 0) {
    return;
  }
  // One thread per byte pack: fp4 pairs two elements per byte, fp8
  // is one byte per element.
  uint32_t pack_factor = (bits == 8) ? 1u : 2u;
  uint64_t bytes_per_row =
      static_cast<uint64_t>(in_packed.shape(-1)) * 4u;
  omarchy::ComputeParams params;
  params.count = checked_u32(w.size() * 4u, tag, out);
  params.operation = static_cast<uint32_t>(bits);
  params.reduce_size = static_cast<uint32_t>(group_size);
  params.lhs_offset = checked_item_offset(w, w.size(), tag, out);
  params.aux_offset =
      checked_item_offset(scales_d, scales_d.size(), tag, out);
  params.rhs_size =
      global_scale ? checked_item_offset(*global_scale, 1, tag, out) : 0;
  params.output_offset = checked_item_offset(out, out.size(), tag, out);
  params.matrix_n = checked_u32(bytes_per_row, tag, out);
  params.matrix_k = checked_u32(
      static_cast<uint64_t>(in_scales.shape(-1)), tag, out);
  params.flags = global_scale ? 2u : 0u;
  std::array<omarchy::ComputeBinding, 4> bindings{
      binding(w),
      binding(scales_d),
      global_scale ? binding(*global_scale) : binding(w),
      binding(out)};
  auto kernel = select_float_kernel(
      out.dtype(),
      omarchy::ComputeKernel::DequantFpF32,
      omarchy::ComputeKernel::DequantFpF16,
      omarchy::ComputeKernel::DequantFpBF16);
  encoder.dispatch_compute(
      kernel,
      bindings,
      params,
      omarchy::compute_dispatch_group_count(params.count));
}

// Affine dequantize dispatch: packed uint32 words plus per-group
// floating scales/biases to a dense floating output. Shared by
// fast::Quantize's dequantize direction and the QuantizedMatmul
// composed route; both callers validate dtypes and shapes first.
void dispatch_affine_dequantize(
    const std::string& tag,
    const array& in_w,
    const array& in_scales,
    const array& in_biases,
    array& out,
    int bits,
    int group_size,
    const Stream& s) {
  auto& encoder = omarchy::get_command_encoder(s);
  std::optional<array> w_temp;
  std::optional<array> scales_temp;
  std::optional<array> biases_temp;
  const array& w =
      ensure_dense(in_w, in_w.flags().row_contiguous, w_temp, encoder, s);
  const array& scales = ensure_dense(
      in_scales, in_scales.flags().row_contiguous, scales_temp, encoder, s);
  const array& biases = ensure_dense(
      in_biases, in_biases.flags().row_contiguous, biases_temp, encoder, s);
  out.set_data(allocate_omarchy(out.nbytes()));
  if (out.size() == 0 || w.size() == 0) {
    return;
  }
  // One thread owns one packed unit: a uint32 word for bits 2/4/8, or
  // one byte pack (3 bytes for bits 3/6, 5 bytes for bits 5) inside the
  // little-endian byte stream. Every unit in a row-contiguous weight
  // maps to a unique output span, so the unit load is linear in the
  // thread index and the group parameters reuse one address for the
  // whole unit.
  bool byte_bits = (bits == 3 || bits == 5 || bits == 6);
  uint32_t bytes_per_pack = byte_bits ? ((bits == 5) ? 5u : 3u) : 4u;
  size_t words_per_row = w.shape(-1);
  uint64_t groups_per_row = static_cast<uint64_t>(scales.shape(-1));
  omarchy::ComputeParams params;
  params.count =
      checked_u32(w.size() * 4u / bytes_per_pack, tag, out);
  params.operation = static_cast<uint32_t>(bits);
  params.lhs_size = params.count;
  params.rhs_size = checked_u32(scales.size(), tag, out);
  params.reduce_size = static_cast<uint32_t>(group_size);
  params.output_size = checked_u32(out.size(), tag, out);
  params.lhs_offset = checked_item_offset(w, w.size(), tag, out);
  params.rhs_offset = checked_item_offset(scales, scales.size(), tag, out);
  params.aux_size = checked_u32(biases.size(), tag, out);
  params.aux_offset = checked_item_offset(biases, biases.size(), tag, out);
  params.output_offset = checked_item_offset(out, out.size(), tag, out);
  params.matrix_n =
      checked_u32(static_cast<uint64_t>(words_per_row) * 4u / bytes_per_pack,
          tag,
          out);
  params.matrix_k = checked_u32(groups_per_row, tag, out);
  std::array<omarchy::ComputeBinding, 4> bindings{
      binding(w), binding(scales), binding(biases), binding(out)};
  auto kernel = select_float_kernel(
      out.dtype(),
      omarchy::ComputeKernel::DequantF32,
      omarchy::ComputeKernel::DequantF16,
      omarchy::ComputeKernel::DequantBF16);
  encoder.dispatch_compute(
      kernel,
      bindings,
      params,
      omarchy::compute_dispatch_group_count(params.count));
}

// Fake-quantize a floating activation for the fp-mode qqmm paths:
// quantize into packed codes plus scale bytes, then dequantize back to
// the storage dtype, yielding dequant(quant(x)) exactly. The nvfp4
// global scale folds in and back out across the two dispatches, so the
// matmul contracts x_hat against dequantized w the way the pinned
// Metal qqmm path fake-quantizes x before its qmv dispatch. The
// returned array is an encoder temporary.
array fake_quantize_fp_activation(
    const std::string& tag,
    const array& x,
    const std::optional<array>& global_scale,
    int bits,
    int group_size,
    array& out,
    const Stream& s) {
  auto& encoder = omarchy::get_command_encoder(s);
  Shape packed_shape = x.shape();
  packed_shape.back() = packed_shape.back() * bits / 32;
  Shape parameter_shape = x.shape();
  parameter_shape.back() /= group_size;
  array codes(std::move(packed_shape), uint32, nullptr, {});
  array scale_bytes(std::move(parameter_shape), uint8, nullptr, {});
  dispatch_fp_quantize(
      tag, x, codes, scale_bytes, global_scale, bits, group_size, out, s);
  encoder.add_temporary(codes);
  encoder.add_temporary(scale_bytes);
  array x_hat(x.shape(), x.dtype(), nullptr, {});
  dispatch_fp_dequantize(
      tag, codes, scale_bytes, x_hat, global_scale, bits, group_size, s);
  encoder.add_temporary(x_hat);
  return x_hat;
}

// Shared body for the gathered quantized matmuls: GatherQMM (scale +
// bias), GatherQQMM and the quantized-weight QQMatmul path (scale
// only, no_bias) in the affine modes, and GatherQMM / GatherQQMM in
// the non-affine modes (fp_mode: mxfp4 / nvfp4 / mxfp8, always
// no-bias, one uint8 scale byte per group). lhs/rhs with a single
// zero index serve the un-gathered case. The packed word buffer
// carries [scales bytes | (bias bytes) | lhs index words | rhs index
// words]; every region sits on a 4-byte boundary and padding stays
// zeroed, so 16-bit parameters decode from whole words with no
// 16-bit storage reads. transpose selects the packed weight layout
// (transposed rows [batch, N, Kp] or non-transposed columns
// [batch, Kp, N]) routed to the kernel through flags bit 0; x accepts
// any rank >= 2 and w/scales any equal batch rank, because lhs/rhs
// indices index x/w batch slices flat. In fp_mode, an optional
// out_global_scale (nvfp4 float32 global_scale_w) rides in binding 4
// through the HGS kernel variants, which multiply the finished dot by
// global_scale_w / 2688 - the packed w scale bytes keep the encode
// factor the quantize direction folded in.
void dispatch_gather_qmm(
    const std::string& tag,
    const array& x,
    const array& w,
    const array& scales,
    const std::optional<array>& biases,
    const array& lhs,
    const array& rhs,
    int group_size,
    int bits,
    bool transpose,
    bool fp_mode,
    const std::optional<array>& out_global_scale,
    array& out,
    const Stream& s,
    bool right_sorted = false) {
  auto& encoder = omarchy::get_command_encoder(s);
  require_float_dtype(tag, x, out, encoder);
  // 2- and 3-bit are the biased affine transposed layout only (the scale-only GatherQQMM and
  // QQMatmul routes keep the named refusal). 2-bit packs 16 codes per word (no code straddles
  // a word, the generic pack-factor path of the scalar kernel decodes it); 3-bit reads the
  // K * 3 / 32 words per row as a bit stream. The sub and tile kernels stay 4-bit.
  if ((bits != 4 && bits != 8) &&
      !((bits == 2 || bits == 3) && transpose && !fp_mode && biases.has_value() &&
        x.shape(-1) % 32 == 0)) {
    omarchy::unsupported(tag + " bits", out);
  }
  if (group_size != 32 && group_size != 64 && group_size != 128 &&
      !(fp_mode && group_size == 16)) {
    omarchy::unsupported(tag + " group size", out);
  }
  if (fp_mode && out_global_scale &&
      encoder.device().compute().binding_limit() < 5) {
    omarchy::unsupported(tag + " binding budget", out);
  }
  if (w.dtype() != uint32) {
    omarchy::unsupported(tag + " weight dtype", out);
  }
  if (scales.dtype() != (fp_mode ? uint8 : out.dtype()) ||
      (biases && biases->dtype() != out.dtype())) {
    // ops.cpp promotes affine scales and biases to the output dtype;
    // fp modes keep one uint8 scale byte per group.
    omarchy::unsupported(tag + " scales dtype", out);
  }
  if (x.ndim() < 2 || w.ndim() < 2 || scales.ndim() != w.ndim()) {
    omarchy::unsupported(tag + " rank", out);
  }
  int k = x.shape(-1);
  int m = x.shape(-2);
  // mx.quantize packs along the dequantized last axis: transposed w
  // is [batch, N, Kp] with scales [batch, N, K / group_size];
  // non-transposed w is [batch, K, Np] with scales
  // [batch, K, N / group_size]; Np = N * bits / 32.
  int n = transpose ? w.shape(-2) : w.shape(-1) * 32 / bits;
  int packed_inner = transpose ? w.shape(-1) * 32 / bits : w.shape(-2);
  if (packed_inner != k ||
      scales.shape(-2) != (transpose ? n : k) ||
      scales.shape(-1) * group_size != (transpose ? k : n) ||
      !std::equal(
          w.shape().begin(),
          w.shape().end() - 2,
          scales.shape().begin())) {
    omarchy::unsupported(tag + " shape", out);
  }
  if (biases && biases->shape() != scales.shape()) {
    omarchy::unsupported(tag + " scales shape", out);
  }
  if (lhs.dtype() != uint32 || rhs.dtype() != uint32) {
    omarchy::unsupported(tag + " index dtype", out);
  }
  if (lhs.shape() != rhs.shape()) {
    omarchy::unsupported(tag + " index shape", out);
  }
  // The ops.cpp nvfp4 path validates the scale as float32 with one
  // entry per expert, but the qqmm callers reach here without that
  // validation: a narrower dtype would make the staged copy read past
  // the source buffer, and an empty scale would leave the kernel
  // indexing words the packed buffer never held.
  if (out_global_scale &&
      (out_global_scale->dtype() != float32 ||
       out_global_scale->size() == 0)) {
    omarchy::unsupported(tag + " global scale", out);
  }
  std::optional<array> x_temp;
  std::optional<array> w_temp;
  std::optional<array> scales_temp;
  std::optional<array> lhs_temp;
  std::optional<array> rhs_temp;
  std::optional<array> bias_temp;
  std::optional<array> gs_temp;
  const array& x_d =
      ensure_dense(x, x.flags().row_contiguous, x_temp, encoder, s);
  const array& w_d =
      ensure_dense(w, w.flags().row_contiguous, w_temp, encoder, s);
  const array& scales_d = ensure_dense(
      scales, scales.flags().row_contiguous, scales_temp, encoder, s);
  const array* biases_d = biases.has_value()
      ? &ensure_dense(
              *biases,
              biases->flags().row_contiguous,
              bias_temp,
              encoder,
              s)
      : nullptr;
  const array& lhs_d =
      ensure_dense(lhs, lhs.flags().row_contiguous, lhs_temp, encoder, s);
  const array& rhs_d =
      ensure_dense(rhs, rhs.flags().row_contiguous, rhs_temp, encoder, s);
  const array* gs_d = out_global_scale.has_value()
      ? &ensure_dense(
            *out_global_scale,
            out_global_scale->flags().row_contiguous,
            gs_temp,
            encoder,
            s)
      : nullptr;

  out.set_data(allocate_omarchy(out.nbytes()));
  if (out.size() == 0) {
    return;
  }
  size_t index_count = lhs_d.size();
  if (scales_d.offset() % 4 != 0 ||
      (biases_d && biases_d->offset() % 4 != 0) ||
      (gs_d && gs_d->offset() % 4 != 0) ||
      lhs_d.offset() % 4 != 0 || rhs_d.offset() % 4 != 0) {
    omarchy::unsupported(tag + " byte offset", out);
  }
  bool no_bias = !biases.has_value();
  // Subgroup path (affine, decode shape): one workgroup per output
  // element with the K loop split across lanes. The scalar kernel's
  // one-thread-per-output mapping launches only 33-48 workgroups at
  // m == 1 and runs latency-bound serial K loops (measured 4.2 ms per
  // dispatch on the M2: 80% of a DeepSeek MoE decode step). Requires
  // subgroup arithmetic and an unclamped one-workgroup-per-output
  // dispatch (counts above 65535 workgroups are z-chunked), so it is
  // gated to m == 1.
  bool use_sub = false;
  if (!fp_mode && m == 1) {
    // MLX_OMARCHY_GATHER_QMM_SUB=0 forces the scalar kernel. Selector is
    // restricted to the layout class proven correct end to end (bf16 and
    // f16, 4-bit, group-64, transposed affine - the MoE decode cases;
    // f16 added by MatmulGap H45); every other layout stays on the scalar kernel until its
    // parity is proven per layout (M1 and M1 Max suite history: f32-T and
    // bits=8/g32 f32 variants failed here before the PARAM_BYTES fix,
    // and untested layouts must not ride an unproven kernel). Counts
    // above 65535 workgroups (large-batch routed decode) are handled by
    // the kernel's x/z grid split, not by this gate.
    const auto& sub_caps = encoder.device().capabilities();
    // gather_qmm_sub_default_part reads MLX_OMARCHY_GATHER_QMM_SUB and
    // defaults the route off on G18G (mesa#737 uniform-load defect).
    use_sub = omarchy::gather_qmm_sub_default_part(sub_caps.device_name) &&
        transpose &&
        ((bits == 4u && group_size == 64u) ||
         // 2-bit codes never straddle a word, so the generic decode of the subgroup
         // kernels applies unchanged (group 64 and 128; shipped with a device check).
         (bits == 2u && (group_size == 64u || group_size == 128u))) &&
        (out.dtype() == bfloat16 || (out.dtype() == float16 && !no_bias)) &&
        (sub_caps.subgroup_size == 32u ||
         sub_caps.subgroup_size_32_admitted_max_wg >= 256u) &&
        (sub_caps.subgroup_operations &
         VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0u &&
        sub_caps.storage_buffer_16bit_access;
  }
  // 3-bit decode (the Muse routed-expert layout): the direct 8-output subgroup kernel with the
  // bit-stream decode (BITS3 variant of gather_qmm_sub.comp). f16, transposed, biases present,
  // group 64, N a multiple of 8, m == 1. Everything else at 3 bits stays on the scalar kernel.
  const auto& q3_caps = encoder.device().capabilities();
  const bool use_sub_q3 = bits == 3 && transpose && !fp_mode && m == 1 &&
      group_size == 64 && !no_bias && out.dtype() == float16 && (n % 8) == 0 &&
      omarchy::gather_qmm_sub_default_part(q3_caps.device_name) &&
      (q3_caps.subgroup_size == 32u ||
       q3_caps.subgroup_size_32_admitted_max_wg >= 256u) &&
      (q3_caps.subgroup_operations &
       VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0u &&
      q3_caps.storage_buffer_16bit_access;
  // mxfp4 subgroup decode (gather_qmm_sub.comp -DFP_MODE): the routed experts of gpt-oss-20b are mxfp4
  // (bits 4, group 32, e8m0 scale byte, e2m1 nibbles, transposed, no output global scale). Until this route they
  // took only the scalar one-thread-per-output kernel. Same gate class as the affine subgroup kernel above;
  // MLX_OMARCHY_GATHER_QMM_SUB=0 turns it off too. nvfp4 (bits 4, group 16, e4m3 scale byte) and mxfp8
  // (bits 8, group 32, e8m0 scale byte) joined the route with Inkling-2-Mini: the shader picks the group-16
  // two-window scale read and the fp8 element decode off the layout params, and a bound output global scale
  // routes to the USE_OUT_GLOBAL_SCALE (HGS) variants.
  bool use_sub_fp = false;
  bool use_fp_word_caps = false;
  const bool fp_layout_ok =
      (bits == 4u && group_size == 32u && !out_global_scale) || // mxfp4
      (bits == 4u && group_size == 16u) || // nvfp4, scale bound or not
      (bits == 8u && group_size == 32u && !out_global_scale); // mxfp8
  if (fp_mode && m == 1 && transpose && fp_layout_ok) {
    const auto& fp_caps = encoder.device().capabilities();
    const auto& fp_hw = encoder.device().hardware_capabilities();
    const bool fp_common =
        omarchy::gather_qmm_sub_fp_default_part(fp_caps.device_name) &&
        (fp_caps.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0u &&
        fp_caps.storage_buffer_16bit_access;
    use_sub_fp = fp_common &&
        (fp_caps.subgroup_size == 32u ||
         fp_caps.subgroup_size_32_admitted_max_wg >= 256u);
    use_fp_word_caps = fp_common &&
        (fp_caps.subgroup_size == 32u ||
         fp_caps.subgroup_size_32_admitted_max_wg >= 128u);
    omarchy::capsim::require_backed(
        encoder.device(),
        fp_caps,
        use_sub_fp,
        "GatherQmmNbSubFp*",
        "subgroup_size==32||pin32_wg>=256+subgroup_ops_mask[ARITHMETIC]",
        ((fp_hw.subgroup_size == 32u ||
          fp_hw.subgroup_size_32_admitted_max_wg >= 256u) &&
         (fp_hw.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0u));
  }
  // Tiled route (sorted-expert prefill): MoE SwitchLinear at N*k >= 64 rows
  // passes x as [B, 1, K] with the expert id per row sorted, so m == 1 and
  // every row of a run re-reads the same expert's weights in the kernels
  // above. gather_qmm_tile.comp dequantizes a weight tile once per run of
  // up to 32 rows. Gated to the proven layout class of the subgroup kernel
  // plus K, N multiples of 64; MLX_OMARCHY_GATHER_QMM_TILE=0 turns it off.
  // Correct for any index order; only a sorted promise makes it fast.
  // sX 64 x 34 floats + sW 64 x 64 floats + sLhs 32 words (shaders/gather_qmm_tile.comp);
  // the Vulkan minimum maxComputeSharedMemorySize is 16384, so a small-limit
  // driver falls through to the per-row kernels instead of failing pipeline creation.
  constexpr uint32_t kGatherQmmTileSharedBytes = (64u * 34u + 64u * 64u + 32u) * 4u;
  const char* tile_env = omarchy::env_str("MLX_OMARCHY_GATHER_QMM_TILE");
  const uint32_t tile_row_groups = static_cast<uint32_t>((index_count + 31u) / 32u);
  const auto& tile_caps = encoder.device().capabilities();
  // Affine 4-bit group 64 always carries biases (ops.cpp refuses affine without them),
  // so only the biased kernels exist.
  // Average rows per expert (rows over the leading weight batch) of at least 4: measured on
  // M1 Max, Qwen3-30B-A3B, the route loses at 1 row per expert (0.55x) and 2 (0.81x) and wins
  // at 4 (1.36x) and 8 (2.06x) (notebook H71). 3 is unmeasured and stays on the per-row route.
  // Real routing is not uniform, so this average is a proxy for run length.
  size_t tile_experts = 1;
  for (int axis = 0; axis + 2 < w.ndim(); ++axis) {
    tile_experts *= static_cast<size_t>(w.shape(axis));
  }
  const bool use_tile = right_sorted && !fp_mode && !no_bias && m == 1 && index_count >= 64 &&
      index_count >= 4 * tile_experts &&
      (tile_env == nullptr || tile_env[0] != '0') && transpose && bits == 4 &&
      group_size == 64 && k % 64 == 0 && n % 64 == 0 &&
      (out.dtype() == bfloat16 || out.dtype() == float16) &&
      tile_caps.storage_buffer_16bit_access &&
      kGatherQmmTileSharedBytes <= tile_caps.max_compute_shared_memory_size &&
      // The row groups ride the y dimension; this guards the one limit the grid uses.
      tile_row_groups <= omarchy::kMaxComputeGroupCountX;
  omarchy::ComputeParams params;
  params.count = checked_u32(out.size(), tag, out);
  params.lhs_size = checked_u32(x.size(), tag, out);
  params.rhs_size = checked_u32(w.size(), tag, out);
  params.reduce_size = static_cast<uint32_t>(group_size);
  params.output_size = params.count;
  params.lhs_offset = checked_item_offset(x_d, x_d.size(), tag, out);
  params.rhs_offset = checked_item_offset(w_d, w_d.size(), tag, out);
  params.output_offset = checked_item_offset(out, out.size(), tag, out);
  params.aux_offset = 0;
  params.matrix_m = checked_u32(m, tag, out);
  params.matrix_n = checked_u32(n, tag, out);
  params.matrix_k = checked_u32(k, tag, out);
  params.operation = static_cast<uint32_t>(bits);
  // shape[0] is the per-half index count; flags bit 0 the non-transposed
  // weight layout. Staged layout: shape[1] the bias region's byte base,
  // in_strides[0]/out_strides[0] the lhs/rhs word offsets in the packed
  // buffer. Direct layout: shape[2]/shape[3] the scales/biases word
  // offsets, in_strides[0]/out_strides[0] the lhs/rhs word offsets.
  params.shape[0] = checked_u32(index_count, tag, out);
  params.flags = transpose ? 0u : 1u;
  if (!omarchy::compute_index_span_fits(params.lhs_offset, x.size()) ||
      !omarchy::compute_index_span_fits(params.rhs_offset, w.size())) {
    omarchy::unsupported(tag + " index span", out);
  }
  // Decode route: bind the scales, biases and index arrays in place. The
  // staged route below copies every scale and bias of every expert
  // (15.9 MB per call at 128 experts) to select a few, which is 212 of
  // 493 us per call on the M2 (notebook H86).
  const char* direct_env = omarchy::env_str("MLX_OMARCHY_GATHER_QMM_DIRECT");
  if ((use_sub || use_sub_q3) && !use_tile && !no_bias &&
      (direct_env == nullptr || direct_env[0] != '0') &&
      encoder.device().compute().binding_limit() >= 7) {
    params.shape[2] = static_cast<uint32_t>(scales_d.offset() / 4);
    params.shape[3] = static_cast<uint32_t>(biases_d->offset() / 4);
    params.in_strides[0] = static_cast<uint32_t>(lhs_d.offset() / 4);
    params.out_strides[0] = static_cast<uint32_t>(rhs_d.offset() / 4);
    std::array<omarchy::ComputeBinding, 7> direct_bindings{
        binding(x_d),
        binding(scales_d),
        binding(w_d),
        binding(out),
        binding(*biases_d),
        binding(lhs_d),
        binding(rhs_d)};
    // Word-per-lane kernel (shaders/gather_qmm_word.comp): bf16, 4-bit group 64 or
    // 2-bit group 64 or 128. One 32-lane slot per output element, scales and biases
    // addressed in 16-bit elements, x read as uvec4 (x element offset a multiple of
    // 8). The 4-bit form runs the dense qmv's per-word arithmetic, so each output
    // equals quantized_matmul on the selected expert's slice bit for bit; the 2-bit
    // form has no dense twin and is gated against fp64. Both are opt-in developer
    // switches, off by default, so the 8-output element kernel below stays the route:
    // MLX_OMARCHY_GATHER_QMM_WORD=1 (4-bit; its teacher-forced NLL gate gave verdict
    // numerics verdict REJECT) and MLX_OMARCHY_GATHER_QMM_WORD2=1 (2-bit; its
    // hidden-state fidelity gate gave verdict WIDER).
    const char* word_env = omarchy::env_str("MLX_OMARCHY_GATHER_QMM_WORD");
    const char* word2_env = omarchy::env_str("MLX_OMARCHY_GATHER_QMM_WORD2");
    const bool word4 = bits == 4 && group_size == 64 &&
        word_env != nullptr && word_env[0] == '1';
    const bool word2 = bits == 2 && (group_size == 64 || group_size == 128) &&
        word2_env != nullptr && word2_env[0] == '1';
    if (!use_sub_q3 && (word4 || word2) && out.dtype() == bfloat16 &&
        params.lhs_offset % 8 == 0) {
      const auto& word_caps = encoder.device().capabilities();
      omarchy::capsim::require_backed(
          encoder.device(),
          word_caps,
          (word_caps.subgroup_size == 32u ||
           word_caps.subgroup_size_32_admitted_max_wg >= 128u) &&
              (word_caps.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0u,
          "GatherQmmWord*",
          "subgroup_size==32||pin32_wg>=128+subgroup_ops_mask[ARITHMETIC]",
          ((encoder.device().hardware_capabilities().subgroup_size == 32u ||
            encoder.device().hardware_capabilities()
                    .subgroup_size_32_admitted_max_wg >= 128u) &&
           (encoder.device().hardware_capabilities().subgroup_operations &
            VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0));
      params.shape[2] = static_cast<uint32_t>(scales_d.offset() / 2);
      params.shape[3] = static_cast<uint32_t>(biases_d->offset() / 2);
      const uint32_t word_groups = (params.count + 3u) / 4u;
      encoder.dispatch_compute(
          word2 ? omarchy::ComputeKernel::GatherQmmWord2BF16
                : omarchy::ComputeKernel::GatherQmmWordBF16,
          direct_bindings,
          params,
          std::min(word_groups, omarchy::kMaxComputeGroupCountX),
          1u,
          (word_groups + omarchy::kMaxComputeGroupCountX - 1) /
              omarchy::kMaxComputeGroupCountX);
      return;
    }
    // Multi-output form: ROWS outputs per workgroup, bit-identical per output
    // (shaders/gather_qmm_sub.comp ROWS_PER_WG). Transposed layout only, and N a
    // multiple of ROWS so a group never crosses a row, a batch or an expert.
    // MLX_OMARCHY_GATHER_QMM_ROWS = 0 (one output per workgroup), 4 or 8; default 8.
    uint32_t rows_per_wg = 8u;
    if (const char* rows_env = omarchy::env_str("MLX_OMARCHY_GATHER_QMM_ROWS")) {
      rows_per_wg = std::strcmp(rows_env, "4") == 0 ? 4u
          : std::strcmp(rows_env, "8") == 0 ? 8u : 0u;
    }
    if (rows_per_wg != 0u &&
        (!transpose || (static_cast<uint32_t>(n) % rows_per_wg) != 0u)) {
      rows_per_wg = 0u;
    }
    if (use_sub_q3) {
      rows_per_wg = 8u;
    }
    const bool bf16_out = out.dtype() != float16;
    const omarchy::ComputeKernel direct_kernel = use_sub_q3
        ? omarchy::ComputeKernel::GatherQmmSubDirectR8Q3F16
        : rows_per_wg == 8u
        ? (bf16_out ? omarchy::ComputeKernel::GatherQmmSubDirectR8BF16
                    : omarchy::ComputeKernel::GatherQmmSubDirectR8F16)
        : rows_per_wg == 4u
        ? (bf16_out ? omarchy::ComputeKernel::GatherQmmSubDirectR4BF16
                    : omarchy::ComputeKernel::GatherQmmSubDirectR4F16)
        : (bf16_out ? omarchy::ComputeKernel::GatherQmmSubDirectBF16
                    : omarchy::ComputeKernel::GatherQmmSubDirectF16);
    const uint32_t direct_groups =
        rows_per_wg == 0u ? params.count : params.count / rows_per_wg;
    encoder.dispatch_compute(
        direct_kernel,
        direct_bindings,
        params,
        std::min(direct_groups, omarchy::kMaxComputeGroupCountX),
        1u,
        (direct_groups + omarchy::kMaxComputeGroupCountX - 1) /
            omarchy::kMaxComputeGroupCountX);
    return;
  }
  // Direct word-per-lane multi-row FP decode route (shaders/gather_qmm_fp_word.comp):
  // nvfp4 (group 16, with or without output global scale), mxfp4 (group 32),
  // mxfp8 (group 32). Binds scales, indices, and optional out_global_scale in
  // place (eliminating the per-call full-expert scale copy_buffer + fill_buffer),
  // processes 16 elements per lane step and 4 consecutive outputs per 32-lane
  // subgroup with zero shared memory or barriers. MLX_OMARCHY_GATHER_QMM_DIRECT=0
  // falls back to the staged GatherQmmNbSubFp* route; MLX_OMARCHY_GATHER_QMM_SUB=0
  // disables both (falling back to scalar).
  const uint32_t fp_x_align = out.dtype() == float32 ? 4u : 8u;
  if (use_fp_word_caps &&
      (direct_env == nullptr || direct_env[0] != '0') &&
      encoder.device().compute().binding_limit() >= 7 &&
      (params.lhs_offset % fp_x_align) == 0u &&
      (params.rhs_offset % 2u) == 0u &&
      scales_d.size() <= std::numeric_limits<uint32_t>::max()) {
    const auto& fp_caps = encoder.device().capabilities();
    const auto& fp_hw = encoder.device().hardware_capabilities();
    omarchy::capsim::require_backed(
        encoder.device(),
        fp_caps,
        true,
        "GatherQmmFpWord*",
        "subgroup_size==32||pin32_wg>=128+subgroup_ops_mask[ARITHMETIC]",
        ((fp_hw.subgroup_size == 32u ||
          fp_hw.subgroup_size_32_admitted_max_wg >= 128u) &&
         (fp_hw.subgroup_operations &
          VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0u));
    if (gs_d) {
      if (gs_d->size() > 1) {
        size_t experts = 1;
        for (int axis = 0; axis + 2 < w.ndim(); ++axis) {
          experts *= static_cast<size_t>(w.shape(axis));
        }
        if (gs_d->size() < experts) {
          omarchy::unsupported(tag + " global scale size", out);
        }
        params.flags |= 2u;
      }
      params.flags |= 4u;
      params.aux_size = checked_u32(gs_d->offset() / 4, tag, out);
    }
    params.shape[2] = checked_u32(scales_d.offset() / 4, tag, out);
    params.in_strides[0] = checked_u32(lhs_d.offset() / 4, tag, out);
    params.out_strides[0] = checked_u32(rhs_d.offset() / 4, tag, out);
    std::array<omarchy::ComputeBinding, 7> fp_direct_bindings{
        binding(x_d),
        binding(scales_d),
        binding(w_d),
        binding(out),
        binding(lhs_d),
        binding(rhs_d),
        gs_d ? binding(*gs_d) : binding(rhs_d)};
    const char* run_env = omarchy::env_str("MLX_OMARCHY_GATHER_QMM_RUN");
    const bool use_sorted_run =
        right_sorted && index_count >= 32u &&
        (run_env == nullptr || run_env[0] != '0');
    if (use_sorted_run) {
      params.flags |= 8u;
    }
    const omarchy::ComputeKernel fp_word_kernel =
        out.dtype() == float32 ? omarchy::ComputeKernel::GatherQmmFpWordF32
        : out.dtype() == float16 ? omarchy::ComputeKernel::GatherQmmFpWordF16
                                 : omarchy::ComputeKernel::GatherQmmFpWordBF16;
    const uint64_t sg_per_batch = (static_cast<uint64_t>(n) + 3u) / 4u;
    const uint64_t batch_units = use_sorted_run
        ? (static_cast<uint64_t>(index_count) + 3u) / 4u
        : static_cast<uint64_t>(index_count);
    const uint64_t total_sgs = batch_units * sg_per_batch;
    const uint64_t total_wgs64 = (total_sgs + 3u) / 4u;
    const uint32_t total_wgs = checked_u32(total_wgs64, tag, out);
    const uint32_t gx = std::min(total_wgs, omarchy::kMaxComputeGroupCountX);
    const uint32_t gz =
        (total_wgs + omarchy::kMaxComputeGroupCountX - 1u) /
        omarchy::kMaxComputeGroupCountX;
    encoder.dispatch_compute(
        fp_word_kernel, fp_direct_bindings, params, gx, 1u, gz);
    return;
  }
  size_t scale_bytes = scales.nbytes();
  size_t bias_bytes = biases ? biases->nbytes() : 0;
  auto align4 = [](size_t value) { return (value + 3) & ~size_t(3); };
  size_t bias_base = align4(scale_bytes);
  size_t index_base = align4(bias_base + bias_bytes);
  // The nvfp4 output global scale (one float32 word per expert) stages
  // after the index regions so the kernel reads it through the packed
  // buffer like the indices - a bound buffer word read per output row is
  // the access pattern that returns 0 on G18G.
  size_t gs_bytes = gs_d ? gs_d->size() * 4 : 0;
  size_t gs_base = index_base + 2 * index_count * 4;
  size_t packed_bytes = gs_base + gs_bytes;
  array packed(Shape{static_cast<int>(packed_bytes / 4)}, uint32, nullptr, {});
  array::Flags packed_flags;
  packed_flags.contiguous = true;
  packed_flags.row_contiguous = true;
  packed_flags.col_contiguous = true;
  packed.set_data(
      allocate_omarchy(packed.nbytes()),
      packed.size(),
      Strides{1},
      packed_flags,
      0);
  encoder.add_temporary(packed);
  encoder.fill_buffer(binding(packed).buffer, 0, packed_bytes, 0);
  encoder.add_temporary(scales_d);
  encoder.add_temporary(packed);
  encoder.copy_buffer(
      binding(scales_d).buffer,
      binding(packed).buffer,
      scale_bytes,
      static_cast<VkDeviceSize>(scales_d.offset()),
      0);
  if (biases_d) {
    encoder.add_temporary(*biases_d);
    encoder.add_temporary(packed);
    encoder.copy_buffer(
        binding(*biases_d).buffer,
        binding(packed).buffer,
        bias_bytes,
        static_cast<VkDeviceSize>(biases_d->offset()),
        static_cast<VkDeviceSize>(bias_base));
  }
  encoder.add_temporary(lhs_d);
  encoder.add_temporary(packed);
  encoder.copy_buffer(
      binding(lhs_d).buffer,
      binding(packed).buffer,
      index_count * 4,
      static_cast<VkDeviceSize>(lhs_d.offset()),
      static_cast<VkDeviceSize>(index_base));
  encoder.add_temporary(rhs_d);
  encoder.add_temporary(packed);
  encoder.copy_buffer(
      binding(rhs_d).buffer,
      binding(packed).buffer,
      index_count * 4,
      static_cast<VkDeviceSize>(rhs_d.offset()),
      static_cast<VkDeviceSize>(index_base + index_count * 4));
  if (gs_d) {
    encoder.add_temporary(*gs_d);
    encoder.add_temporary(packed);
    encoder.copy_buffer(
        binding(*gs_d).buffer,
        binding(packed).buffer,
        gs_bytes,
        static_cast<VkDeviceSize>(gs_d->offset()),
        static_cast<VkDeviceSize>(gs_base));
  }

  params.shape[1] = static_cast<uint32_t>(bias_base);
  params.in_strides[0] = static_cast<uint32_t>(index_base / 4);
  params.out_strides[0] =
      static_cast<uint32_t>(index_base / 4 + index_count);
  // fp modes have no bias term; their kernels are the FP_MODE
  // no-bias variants. The bound global scale routes to the HGS
  // variants, whose fifth binding carries one float32 entry per expert.
  if (fp_mode && out_global_scale) {
    std::array<omarchy::ComputeBinding, 5> hgs_bindings{
        binding(x_d),
        binding(packed),
        binding(w_d),
        binding(out),
        binding(*gs_d)};
    // The staged scale region's word base inside the packed buffer rides
    // in aux_size; the kernel adds the row's expert index to it - the
    // same per-expert multiply the pinned Metal _hgs variants perform.
    // flags bit 1 selects per-expert indexing; a scalar scale (the qqmm
    // path accepts one) applies to every row.
    params.aux_size = checked_u32(gs_base / 4, tag, out);
    if (gs_d->size() > 1) {
      size_t experts = 1;
      for (int axis = 0; axis + 2 < w.ndim(); ++axis) {
        experts *= static_cast<size_t>(w.shape(axis));
      }
      if (gs_d->size() < experts) {
        omarchy::unsupported(tag + " global scale size", out);
      }
      params.flags |= 2u;
    }
    omarchy::ComputeKernel hgs_kernel;
    if (out.dtype() == float32) {
      hgs_kernel = use_sub_fp ? omarchy::ComputeKernel::GatherQmmNbSubFpHgsF32
                              : omarchy::ComputeKernel::GatherQmmNbFpHgsF32;
    } else if (out.dtype() == float16) {
      hgs_kernel = use_sub_fp ? omarchy::ComputeKernel::GatherQmmNbSubFpHgsF16
                              : omarchy::ComputeKernel::GatherQmmNbFpHgsF16;
    } else {
      hgs_kernel = use_sub_fp ? omarchy::ComputeKernel::GatherQmmNbSubFpHgsBF16
                              : omarchy::ComputeKernel::GatherQmmNbFpHgsBF16;
    }
    encoder.dispatch_compute(
        hgs_kernel,
        hgs_bindings,
        params,
        use_sub_fp ? std::min(params.count, omarchy::kMaxComputeGroupCountX)
                   : omarchy::compute_dispatch_group_count(params.count),
        1u,
        use_sub_fp ? (params.count + omarchy::kMaxComputeGroupCountX - 1) /
                         omarchy::kMaxComputeGroupCountX
                   : 1u);
    return;
  }
  std::array<omarchy::ComputeBinding, 4> bindings{
      binding(x_d), binding(packed), binding(w_d), binding(out)};
  omarchy::ComputeKernel kernel;
  if (use_tile) {
    const omarchy::ComputeKernel tile_kernel = out.dtype() == float16
        ? omarchy::ComputeKernel::GatherQmmTileF16
        : omarchy::ComputeKernel::GatherQmmTileBF16;
    encoder.dispatch_compute(
        tile_kernel,
        bindings,
        params,
        static_cast<uint32_t>(n / 64),
        tile_row_groups,
        1u);
    return;
  }
  if (fp_mode) {
    if (out.dtype() == float32) {
      kernel = use_sub_fp ? omarchy::ComputeKernel::GatherQmmNbSubFpF32
                          : omarchy::ComputeKernel::GatherQmmNbFpF32;
    } else if (out.dtype() == float16) {
      kernel = use_sub_fp ? omarchy::ComputeKernel::GatherQmmNbSubFpF16
                          : omarchy::ComputeKernel::GatherQmmNbFpF16;
    } else {
      kernel = use_sub_fp ? omarchy::ComputeKernel::GatherQmmNbSubFpBF16
                          : omarchy::ComputeKernel::GatherQmmNbFpBF16;
    }
  } else if (out.dtype() == float32) {
    kernel = no_bias
        ? (use_sub ? omarchy::ComputeKernel::GatherQmmNbSubF32
                   : omarchy::ComputeKernel::GatherQmmNbF32)
        : (use_sub ? omarchy::ComputeKernel::GatherQmmSubF32
                   : omarchy::ComputeKernel::GatherQmmF32);
  } else if (out.dtype() == float16) {
    kernel = no_bias
        ? (use_sub ? omarchy::ComputeKernel::GatherQmmNbSubF16
                   : omarchy::ComputeKernel::GatherQmmNbF16)
        : (use_sub ? omarchy::ComputeKernel::GatherQmmSubF16
                   : omarchy::ComputeKernel::GatherQmmF16);
  } else {
    kernel = no_bias
        ? (use_sub ? omarchy::ComputeKernel::GatherQmmNbSubBF16
                   : omarchy::ComputeKernel::GatherQmmNbBF16)
        : (use_sub ? omarchy::ComputeKernel::GatherQmmSubBF16
                   : omarchy::ComputeKernel::GatherQmmBF16);
  }
  encoder.dispatch_compute(
      kernel,
      bindings,
      params,
      (use_sub || use_sub_fp) ? std::min(params.count, omarchy::kMaxComputeGroupCountX)
                              : omarchy::compute_dispatch_group_count(params.count),
      1u,
      (use_sub || use_sub_fp) ? (params.count + omarchy::kMaxComputeGroupCountX - 1) /
                                    omarchy::kMaxComputeGroupCountX
                              : 1u);
}

// Complex64Transport. Keep in lockstep with the switch in
// shaders/complex_elementwise.comp.
enum ComplexOperation : uint32_t {
  ComplexConjugate,
  ComplexAdd,
  ComplexSubtract,
  ComplexMultiply,
  ComplexDivide,
  ComplexNegative,
  ComplexLogAddExp,
  ComplexPower,
  ComplexExp,
  ComplexSin,
  ComplexCos,
  ComplexMaximum,
  ComplexSinh,
  ComplexCosh,
  ComplexTan,
  ComplexTanh,
  ComplexLog1p,
  ComplexSign,
  ComplexArcCos,
  ComplexArcSin,
  ComplexArcTan,
  ComplexSqrt,
  ComplexRsqrt,
  ComplexLog,
  ComplexLog2,
  ComplexLog10,
  ComplexRound,
};

// The params fill and dispatch behind the complex64 elementwise
// kernel, mirroring dispatch_float_elementwise_to: a vec2 element per
// item, the same broadcast transport, and the same contiguity rule.
// Unary callers alias lhs and rhs; the shader's lhs_size/rhs_size
// handling then keeps the modulo fast path honest.
void dispatch_complex_elementwise_to(
    const std::string& name,
    uint32_t operation,
    const array& lhs,
    const array& rhs,
    array& out,
    bool general_broadcast,
    omarchy::CommandEncoder& encoder) {
  uint32_t count = checked_u32(out.size(), name, out);
  omarchy::ComputeParams params;
  params.count = count;
  params.operation = operation;
  params.lhs_size = checked_u32(lhs.data_size(), name, out);
  params.rhs_size = checked_u32(rhs.data_size(), name, out);
  params.output_size = count;
  params.lhs_offset = checked_item_offset(lhs, params.lhs_size, name, out);
  params.rhs_offset = checked_item_offset(rhs, params.rhs_size, name, out);
  params.output_offset = checked_item_offset(out, count, name, out);
  std::optional<array> axis_metadata;
  if (general_broadcast) {
    axis_metadata = fill_broadcast_transport(name, params, lhs, rhs, out, encoder);
  }
  std::array<omarchy::ComputeBinding, 4> bindings{
      binding(lhs),
      binding(rhs),
      binding(out),
      binding(axis_metadata ? *axis_metadata : out)};
  encoder.dispatch_compute(
      omarchy::ComputeKernel::ComplexElementwise,
      bindings,
      params,
      omarchy::compute_dispatch_group_count(count));
}

void dispatch_complex(
    const std::string& name,
    uint32_t operation,
    const std::vector<array>& inputs,
    array& out,
    const Stream& s) {
  const array& in_lhs = inputs.at(0);
  const bool binary = inputs.size() == 2;
  const array& in_rhs = binary ? inputs.at(1) : in_lhs;
  auto& encoder = omarchy::get_command_encoder(s);
  if (in_lhs.dtype() != complex64 || in_rhs.dtype() != complex64 ||
      out.dtype() != complex64) {
    omarchy::unsupported(name + " complex64 dtype", out);
  }
  std::optional<array> lhs_temp;
  std::optional<array> rhs_temp;
  const array& lhs =
      ensure_dense(in_lhs, in_lhs.flags().contiguous, lhs_temp, encoder, s);
  const array& rhs = binary
      ? ensure_dense(in_rhs, in_rhs.flags().contiguous, rhs_temp, encoder, s)
      : lhs;
  bool general_broadcast = binary
      ? (!is_trailing_broadcast(lhs, out) || !is_trailing_broadcast(rhs, out))
      : !is_trailing_broadcast(lhs, out);
  if (binary) {
    auto binary_type = omp_binary_op_type(lhs, rhs);
    if (lhs.data_size() != lhs.size() || rhs.data_size() != rhs.size()) {
      binary_type = BinaryOpType::General;
    }
    set_binary_op_output_data(
        lhs, rhs, out, binary_type, allocate_omarchy);
  } else if (general_broadcast) {
    out.set_data(allocate_omarchy(out.nbytes()));
  } else if (lhs.data_size() != lhs.size()) {
    out.set_data(allocate_omarchy(out.nbytes()));
  } else {
    set_unary_output_data(lhs, out, allocate_omarchy);
  }
  if (out.size() == 0) {
    return;
  }
  dispatch_complex_elementwise_to(
      name, operation, lhs, rhs, out, general_broadcast, encoder);
}
// Complex64 component extraction and magnitude to float32: operation
// 0 takes the real part (ComplexReal), 1 the imaginary part
// (ComplexImag), 2 the magnitude |z| with overflow-safe hypot
// (ComplexAbs). Operations 0 and 1 mirror the upstream real()/imag()
// semantics on a complex64 array (mlx/backend/cpu/unary.cpp routes
// both through unary_complex_to_float); operation 2 mirrors cabsf /
// std::abs so upstream allclose can take the absolute value of a
// complex difference. The input offset is a complex64 item offset
// and the output offset a float32 item offset, which is what the
// per-array checked_item_offset calls already produce.
void dispatch_complex_extract(
    const std::string& name,
    uint32_t operation,
    const std::vector<array>& inputs,
    array& out,
    const Stream& s) {
  const array& in_raw = inputs.at(0);
  auto& encoder = omarchy::get_command_encoder(s);
  if (in_raw.dtype() != complex64) {
    omarchy::unsupported(name + " dtype", out);
  }
  // Operations 0 and 1 (real/imag) target float32 out; operation 2
  // (abs) can target either float32 (direct) or complex64 (the
  // intermediate path Abs::eval_gpu takes when out is the primary
  // complex64 buffer the ops layer allocated).
  if (operation < 2u && out.dtype() != float32) {
    omarchy::unsupported(name + " dtype", out);
  }
  if (operation == 2u && out.dtype() != float32 &&
      out.dtype() != complex64) {
    omarchy::unsupported(name + " dtype", out);
  }
  // The flat count/offset binding below reads the input as dense
  // row-major storage. Upstream keeps the no-gaps `contiguous` flag
  // set across broadcast (stride-0) and transposed views, so
  // row_contiguous is what separates a flat read from a re-read in a
  // different order; anything else is materialized once through the
  // same strided-copy engine dispatch_complex uses. Abs, Real, and
  // Imag all route here, so the layout transport is fixed once.
  std::optional<array> in_temp;
  const array& in = ensure_dense(
      in_raw,
      in_raw.flags().contiguous && in_raw.flags().row_contiguous,
      in_temp,
      encoder,
      s);
  uint32_t count = checked_u32(out.size(), name, out);
  omarchy::ComputeParams params;
  params.count = count;
  params.operation = operation;
  params.output_size = count;
  params.lhs_offset = checked_item_offset(in, in.data_size(), name, out);
  params.output_offset = checked_item_offset(out, count, name, out);
  if (out.size() == 0) {
    return;
  }
  out.set_data(allocate_omarchy(out.nbytes()));
  std::array<omarchy::ComputeBinding, 3> bindings{
      binding(in), binding(in), binding(out)};
  auto kernel = operation == 0
      ? omarchy::ComputeKernel::ComplexReal
      : operation == 1
      ? omarchy::ComputeKernel::ComplexImag
      : out.dtype() == complex64
      ? omarchy::ComputeKernel::ComplexAbsAsComplex
      : omarchy::ComputeKernel::ComplexAbs;
  encoder.dispatch_compute(
      kernel, bindings, params, omarchy::compute_dispatch_group_count(count));
}

} // namespace
#define OMARCHY_BINARY(func, operation)                               \
  void func::eval_gpu(const std::vector<array>& inputs, array& out) { \
    dispatch_elementwise(                                             \
        #func, operation, inputs, out, out.primitive().stream());     \
  }
#define OMARCHY_UNARY(func, operation)                                \
  void func::eval_gpu(const std::vector<array>& inputs, array& out) { \
    dispatch_elementwise(                                             \
        #func, operation, inputs, out, out.primitive().stream());     \
  }
void Abs::eval_gpu(const std::vector<array>& inputs, array& out) {
  if (inputs.at(0).dtype() == bool_ && out.dtype() == bool_) {
    // Upstream abs on bool is the identity; sign and abs of 0/1
    // bytes are the byte itself.
    dispatch_int_elementwise(name(), IntAbsOperation, inputs, out);
    return;
  }
  const array& in = inputs.at(0);
  if (in.dtype() == complex64) {
    // ops.cpp builds the primary array with the input dtype (so out
    // starts as complex64) and applies astype(complex64 -> float32)
    // as a separate Cast downstream; dispatch_complex_extract
    // detects that out is complex64 and routes to ComplexAbsAsComplex
    // (magnitude into .x, 0 into .y) so the downstream Cast reads
    // real() and gets the right value. The direct float32-out path
    // also works (one scalar per element).
    dispatch_complex_extract(name(), 2, inputs, out, out.primitive().stream());
    return;
  }
  if (is_int_elementwise_dtype(out.dtype())) {
    dispatch_int_elementwise(name(), IntAbsOperation, inputs, out);
    return;
  }
  dispatch_elementwise(
      name(), AbsFloatOperation, inputs, out, out.primitive().stream());
}
void Add::eval_gpu(const std::vector<array>& inputs, array& out) {
  if (out.dtype() == complex64) {
    dispatch_complex(
        name(), ComplexAdd, inputs, out, out.primitive().stream());
    return;
  }
  if (out.dtype() == bool_) {
    // Upstream bool add is the logical or over {0,1}: bitwise or on the
    // byte lanes is exact and cannot leave a non-0/1 byte behind.
    dispatch_int_elementwise(name(), IntBitwiseOrOperation, inputs, out);
    return;
  }
  if (is_int_elementwise_dtype(out.dtype())) {
    dispatch_int_elementwise(name(), IntAddOperation, inputs, out);
    return;
  }
  dispatch_elementwise(
      name(), AddOperation, inputs, out, out.primitive().stream());
}
void AddMM::eval_gpu(const std::vector<array>& inputs, array& out) {
  auto [alpha, beta] = state();
  dispatch_matmul(name(), inputs, out, alpha, beta, true, out.primitive().stream());
}
void Arange::eval_gpu(const std::vector<array>& inputs, array& out) {
  auto& encoder = omarchy::get_command_encoder(out.primitive().stream());
  bool is_int32 = out.dtype() == int32;
  bool is_uint32 = out.dtype() == uint32;
  bool is_int64 = out.dtype() == int64;
  bool is_uint64 = out.dtype() == uint64;
  bool is_int_arange = is_int32 || is_uint32 || is_int64 || is_uint64;
  if (!is_int_arange) {
    require_float_dtype("Arange", out, out, encoder);
  }
  if ((is_int64 || is_uint64) &&
      !encoder.device().capabilities().shader_int64) {
    omarchy::unsupported("Arange int64 capability", out);
  }
  out.set_data(allocate_omarchy(out.nbytes()));
  if (out.size() == 0) {
    return;
  }
  uint32_t count = checked_u32(out.size(), "Arange", out);
  omarchy::ComputeParams params;
  params.count = count;
  params.output_size = count;
  params.output_offset = checked_item_offset(out, count, "Arange", out);
  if (is_int_arange) {
    uint64_t start_bits = integer_arange_bits(start_, out);
    uint64_t next_bits = integer_arange_bits(start_ + step_, out);
    if (is_int32 || is_uint32) {
      uint32_t start = static_cast<uint32_t>(start_bits);
      uint32_t next = static_cast<uint32_t>(next_bits);
      params.lhs_size = start;
      params.reduce_size = next - start;
    } else {
      uint64_t step_bits = next_bits - start_bits;
      params.lhs_size = static_cast<uint32_t>(start_bits);
      params.rhs_size = static_cast<uint32_t>(start_bits >> 32);
      params.reduce_size = static_cast<uint32_t>(step_bits);
      params.aux_size = static_cast<uint32_t>(step_bits >> 32);
    }
  } else {
    params.alpha = static_cast<float>(start_);
    params.beta = static_cast<float>(step_);
  }
  std::array<omarchy::ComputeBinding, 1> bindings{binding(out)};
  auto kernel = is_int32
      ? omarchy::ComputeKernel::ArangeI32
      : is_uint32
      ? omarchy::ComputeKernel::ArangeU32
      : is_int64
      ? omarchy::ComputeKernel::ArangeI64
      : is_uint64
      ? omarchy::ComputeKernel::ArangeU64
      : select_float_kernel(
            out.dtype(),
            omarchy::ComputeKernel::ArangeF32,
            omarchy::ComputeKernel::ArangeF16,
            omarchy::ComputeKernel::ArangeBF16);
  encoder.dispatch_compute(
      kernel, bindings, params, omarchy::compute_dispatch_group_count(count));
}
void ArcCos::eval_gpu(const std::vector<array>& inputs, array& out) {
  if (out.dtype() == complex64) {
    dispatch_complex(name(), ComplexArcCos, inputs, out, stream());
    return;
  }
  dispatch_elementwise(name(), ArcCosOperation, inputs, out, stream());
}
OMARCHY_UNARY(ArcCosh, ArcCoshOperation)
void ArcSin::eval_gpu(const std::vector<array>& inputs, array& out) {
  if (out.dtype() == complex64) {
    dispatch_complex(name(), ComplexArcSin, inputs, out, stream());
    return;
  }
  dispatch_elementwise(name(), ArcSinOperation, inputs, out, stream());
}
OMARCHY_UNARY(ArcSinh, ArcSinhOperation)
void ArcTan::eval_gpu(const std::vector<array>& inputs, array& out) {
  if (out.dtype() == complex64) {
    dispatch_complex(name(), ComplexArcTan, inputs, out, stream());
    return;
  }
  dispatch_elementwise(name(), ArcTanOperation, inputs, out, stream());
}
OMARCHY_BINARY(ArcTan2, ArcTan2Operation)
OMARCHY_UNARY(ArcTanh, ArcTanhOperation)
void ArgPartition::eval_gpu(const std::vector<array>& inputs, array& out) {
  const array& input = inputs.at(0);
  auto [kth, axis] = state();
  auto& encoder = omarchy::get_command_encoder(out.primitive().stream());
  require_sort_dtype("ArgPartition", input, out, true, encoder);
  // Ops layer (mlx/ops.cpp argpartition) already validated kth in
  // [0, axis_size) so the row axis is non-empty. The full-sort redirect
  // covers any row length: the wide-row sort path sorts the row and the
  // argsort indices are the partition order.
  dispatch_sort_any_axis("ArgPartition", input, out, axis, true, kth, encoder);
}
// One thread per output row sweeps the row-contiguous suffix row of
// `src`; the uint32 index output drops the reduced axis, so `out` is
// dense with the input's non-axis dims.
// Chip-keyed decode-path defaults (2026-09-29): the staged GDN state
// tile and the 16-step LSE/argreduce walk prefetch gained +3.1..3.9%
// decode on G13C (T6001) and lost ~3.8% on G13G (T8103). G13 parts other
// than G13C default to the legacy paths; the env overrides (0/1) force
// either arm for A/B runs and for unmeasured parts.
static int decode_path_override(const char* name) {
  const char* v = omarchy::env_str(name);
  if (v == nullptr || *v == '\0') {
    return -1;
  }
  return (v[0] == '0' && v[1] == '\0') ? 0 : 1;
}

// Short-pass GEMV route for 4-bit group-64 qmm (MLX_OMARCHY_QMV_SMALL_T, read
// live): the largest pass length T whose [1, T, K] bf16 x runs as batch-shared
// decode GEMV (one dispatch per block of 4 rows) instead of the coopmat prefill
// tile. The cap is 4 on every part but G13C and G16S, where it is 8
// (qmv_small_t_device_cap):
// above 4 a second GEMV block costs more than the tile on G13G (PR #296). The
// request is clamped to 8 here and to the part's cap at the call site. Unset,
// empty or 0 keeps the shipped route. Each row is
// bit-identical to the single-row GEMV, not to the coopmat chain, so the
// route is opt-in until a numerics decision
// (receipts/2026-09-29-jwm1-qmm-small-m-negative.md).
static int qmv_small_t_max_rows() {
  // Unset -> -1 (caller applies the per-part default); an explicit value < 2
  // (e.g. MLX_OMARCHY_QMV_SMALL_T=0) forces the route off; >=2 is clamped to 8.
  const char* v = omarchy::env_str("MLX_OMARCHY_QMV_SMALL_T");
  if (v == nullptr || *v == '\0') {
    return -1;
  }
  int rows = std::atoi(v);
  if (rows < 2) {
    return 0;
  }
  return std::min(rows, 8);
}

static int qmv_small_t_device_cap(omarchy::CommandEncoder& encoder, int requested_max) {
  if (requested_max < 2) return 0;
  if (const char* env = omarchy::env_str("MLX_OMARCHY_QMV_SMALL_T_CAP")) {
    return std::min(requested_max, static_cast<int>(std::strtol(env, nullptr, 10)));
  }
  // No-gating default (2026-11-25): the batch-8 dispatch is a
  // measured win at M=5..8 on every part it ran on (G16S/G13C
  // long-standing; G13G/G14C 2026-11-24, receipts/2026-11-24-
  // qmv-small-t-g13g.md: +4..56% vs the tile at M=8, bit-identical);
  // no part measured a loss, so every part caps at 8.
  return std::min(requested_max, 8);
}

static bool g13_legacy_part(omarchy::CommandEncoder& encoder) {
  const std::string& name = encoder.device().capabilities().device_name;
  return name.find("G13") != std::string::npos &&
      name.find("G13C") == std::string::npos;
}


static bool gdn_decode_tile_enabled(omarchy::CommandEncoder& encoder) {
  int override_value = decode_path_override("MLX_OMARCHY_GDN_DECODE_TILE");
  return override_value >= 0 ? override_value != 0
                             : !g13_legacy_part(encoder);
}

// Walk-prefetch shaders read this as push-constant flag bit 31 (the
// legacy walk: one load per element per round trip, arithmetic order
// unchanged).
static constexpr uint32_t kWalkLegacyFlag = 0x80000000u;

static bool walk_prefetch_enabled(omarchy::CommandEncoder& encoder) {
  int override_value =
      decode_path_override("MLX_OMARCHY_LSE_ARGREDUCE_PREFETCH");
  return override_value >= 0 ? override_value != 0
                             : !g13_legacy_part(encoder);
}

// Chunked routes for long rows (argreduce_chunk.comp + argreduce_combine.comp,
// logsumexp_chunk.comp + logsumexp_combine.comp): the row is cut into
// kChunkedRowChunk-element chunks, one workgroup each, and a second dispatch
// merges the per-chunk pairs. Each route follows its flag when the flag is set ("1" on, any other value off) and the part's default
// (vocab_tail_chunked_default) when it is unset; the flag is read live on every call.
static constexpr size_t kChunkedRowChunk = 4096;
static constexpr size_t kChunkedRowMin = 8192;
static constexpr size_t kChunkedRowMaxChunks = 256;

static bool chunked_flag_enabled(const char* name, bool default_on) {
  const char* value = omarchy::env_str(name);
  if (value == nullptr) {
    return default_on;
  }
  return std::string(value) == "1";
}

// Chunks per row for the chunked routes, or 0 when the row keeps the
// single-workgroup kernel (short rows, rows past 256 chunks, or a grid that
// would pass the group-count limit).
static uint32_t chunked_row_chunks(size_t row_length, size_t rows) {
  if (row_length < kChunkedRowMin ||
      row_length > kChunkedRowChunk * kChunkedRowMaxChunks) {
    return 0;
  }
  size_t chunks = (row_length + kChunkedRowChunk - 1) / kChunkedRowChunk;
  return rows * chunks <= omarchy::kMaxComputeGroupCountX
      ? static_cast<uint32_t>(chunks)
      : 0;
}

void dispatch_arg_reduce_suffix(
    const std::string& operation_name,
    bool is_max,
    const array& src,
    array& out,
    omarchy::CommandEncoder& encoder) {
  out.set_data(allocate_omarchy(out.nbytes()));
  if (out.size() == 0) {
    return;
  }
  size_t row_length = src.shape(-1);
  size_t rows = src.size() / row_length;
  uint32_t output_size = checked_u32(rows, operation_name, out);
  omarchy::ComputeParams params;
  params.count = output_size;
  params.operation = is_max ? 1u : 0u;
  params.reduce_size = checked_u32(row_length, operation_name, out);
  params.output_size = output_size;
  params.lhs_offset = checked_item_offset(
      src, src.size(), operation_name, out);
  params.output_offset = checked_item_offset(out, out.size(), operation_name, out);
  if (!walk_prefetch_enabled(encoder)) {
    params.flags |= kWalkLegacyFlag;
  }
  bool float_row = src.dtype() == float32 || src.dtype() == float16 ||
      src.dtype() == bfloat16;
  uint32_t chunks = float_row &&
          chunked_flag_enabled(
              "MLX_OMARCHY_ARGREDUCE_CHUNKED",
              omarchy::vocab_tail_chunked_default(encoder.device().capabilities().device_name))
      ? chunked_row_chunks(row_length, rows)
      : 0;
  if (chunks != 0) {
    // Phase 1: one (value, index) pair per (row, chunk); phase 2: one
    // workgroup per row picks the pair the single-workgroup kernel would.
    array partials(
        Shape{static_cast<int>(rows * chunks * 2)}, uint32, nullptr, {});
    partials.set_data(allocate_omarchy(partials.nbytes()));
    omarchy::ComputeParams chunk_params = params;
    chunk_params.flags = 0;
    chunk_params.matrix_m = static_cast<uint32_t>(kChunkedRowChunk);
    chunk_params.matrix_n = chunks;
    std::array<omarchy::ComputeBinding, 2> chunk_bindings{
        binding(src), binding(partials)};
    encoder.dispatch_compute(
        src.dtype() == float16
            ? omarchy::ComputeKernel::ArgReduceChunkF16
            : src.dtype() == bfloat16
                ? omarchy::ComputeKernel::ArgReduceChunkBF16
                : omarchy::ComputeKernel::ArgReduceChunkF32,
        chunk_bindings,
        chunk_params,
        static_cast<uint32_t>(rows * chunks));
    std::array<omarchy::ComputeBinding, 2> combine_bindings{
        binding(partials), binding(out)};
    encoder.dispatch_compute(
        omarchy::ComputeKernel::ArgReduceCombine,
        combine_bindings,
        chunk_params,
        output_size);
    encoder.add_temporary(partials);
    return;
  }
  std::array<omarchy::ComputeBinding, 3> bindings{
      binding(src), binding(src), binding(out)};
  omarchy::ComputeKernel kernel;
  switch (src.dtype()) {
    case int8:
      kernel = omarchy::ComputeKernel::ArgReduceI8;
      break;
    case uint8:
      kernel = omarchy::ComputeKernel::ArgReduceU8;
      break;
    case int16:
      kernel = omarchy::ComputeKernel::ArgReduceI16;
      break;
    case uint16:
      kernel = omarchy::ComputeKernel::ArgReduceU16;
      break;
    case int32:
      kernel = omarchy::ComputeKernel::ArgReduceI32;
      break;
    case uint32:
      kernel = omarchy::ComputeKernel::ArgReduceU32;
      break;
    case int64:
      kernel = omarchy::ComputeKernel::ArgReduceI64;
      break;
    case uint64:
      kernel = omarchy::ComputeKernel::ArgReduceU64;
      break;
    case float16:
      kernel = omarchy::ComputeKernel::ArgReduceF16;
      break;
    case bfloat16:
      kernel = omarchy::ComputeKernel::ArgReduceBF16;
      break;
    default:
      kernel = omarchy::ComputeKernel::ArgReduceF32;
      break;
  }
  encoder.dispatch_compute(
      kernel,
      bindings,
      params,
      std::min(output_size, omarchy::kMaxComputeGroupCountX));
}
void ArgReduce::eval_gpu(const std::vector<array>& inputs, array& out) {
  const array& input = inputs.at(0);
  auto [reduce_type, axis] = state();
  // ArgReduce::name() is "ArgReduce"; errors name the concrete operation
  // the way the upstream Reduce primitive names Sum and Max.
  std::string operation_name =
      reduce_type == ArgReduce::ArgMax ? "ArgMax" : "ArgMin";
  auto& encoder = omarchy::get_command_encoder(out.primitive().stream());

  // The output carries indices, so the float checks apply to the input
  // only and the output must be uint32.
  switch (input.dtype()) {
    case float16:
    case bfloat16:
    case float32:
    case int8:
    case uint8:
    case int16:
    case uint16:
    case int32:
    case uint32:
    case int64:
    case uint64:
      break;
    default:
      omarchy::unsupported(operation_name + " dtype", out);
  }
  if ((input.dtype() == int64 || input.dtype() == uint64) &&
      !encoder.device().capabilities().shader_int64) {
    omarchy::unsupported(operation_name + " int64 capability", out);
  }
  const auto& capabilities = encoder.device().capabilities();
  if (input.dtype() == float16 &&
      (!capabilities.shader_float16 ||
       !capabilities.storage_buffer_16bit_access)) {
    omarchy::unsupported(operation_name + " float16 capability", out);
  }
  if (input.dtype() == bfloat16 &&
      (!capabilities.storage_buffer_16bit_access ||
       !capabilities.shader_int16)) {
    omarchy::unsupported(operation_name + " bfloat16 capability", out);
  }
  if (out.dtype() != uint32) {
    omarchy::unsupported(operation_name + " output dtype", out);
  }
  bool is_max = reduce_type == ArgReduce::ArgMax;
  if (axis == input.ndim() - 1) {
    std::optional<array> dense_temp;
    const array& src = ensure_dense(
        input,
        input.flags().row_contiguous,
        dense_temp,
        encoder,
        out.primitive().stream());
    dispatch_arg_reduce_suffix(operation_name, is_max, src, out, encoder);
    return;
  }
  // Non-suffix axis: move the reduced axis to the end through the
  // strided-copy engine. The uint32 output drops the axis, so it is
  // already the dense rows the suffix kernel writes and needs no
  // backward permutation.
  AxisMoveTables tables = axis_move_tables(input, axis);
  array moved(tables.shape, input.dtype(), nullptr, {});
  moved.set_data(allocate_omarchy(moved.nbytes()));
  if (out.size() != 0) {
    copy_gpu_inplace(
        input,
        moved,
        tables.shape,
        tables.in_strides,
        tables.moved_strides,
        /* i_offset = */ 0,
        /* o_offset = */ 0,
        CopyType::GeneralGeneral,
        out.primitive().stream());
  }
  dispatch_arg_reduce_suffix(operation_name, is_max, moved, out, encoder);
  encoder.add_temporary(moved);
}
void ArgSort::eval_gpu(const std::vector<array>& inputs, array& out) {
  const array& input = inputs.at(0);
  auto& encoder = omarchy::get_command_encoder(out.primitive().stream());
  // Same empty short-circuit as Sort (see there).
  if (out.size() == 0) {
    out.set_data(allocate_omarchy(0));
    return;
  }
  require_sort_dtype("ArgSort", input, out, true, encoder);
  dispatch_sort_any_axis("ArgSort", input, out, state(), true, -1, encoder);
}
// BitwiseBinary carries the upstream op enum (and/or/xor and both
// shifts). int32 and uint32 run through the integer kernel, where `>>`
// follows the operand signedness the way the upstream C++ operators
// do; other widths keep the named rejection.
void BitwiseBinary::eval_gpu(const std::vector<array>& inputs, array& out) {
  uint32_t operation;
  switch (state()) {
    case BitwiseBinary::And:
      operation = IntBitwiseAndOperation;
      break;
    case BitwiseBinary::Or:
      operation = IntBitwiseOrOperation;
      break;
    case BitwiseBinary::Xor:
      operation = IntBitwiseXorOperation;
      break;
    case BitwiseBinary::LeftShift:
      operation = IntLeftShiftOperation;
      break;
    default:
      operation = IntRightShiftOperation;
      break;
  }
  dispatch_int_elementwise(name(), operation, inputs, out);
}
void BitwiseInvert::eval_gpu(const std::vector<array>& inputs, array& out) {
  dispatch_int_elementwise(name(), IntInvertOperation, inputs, out);
}
void BlockMaskedMM::eval_gpu(const std::vector<array>& inputs, array& out) {
  const std::string tag = name();
  // Upstream restricts BlockMaskedMM to float32.
  if (out.dtype() != float32) {
    omarchy::unsupported(tag + " dtype", out);
  }
  const Stream& s = out.primitive().stream();
  auto& encoder = omarchy::get_command_encoder(s);
  const array& a_in = inputs[0];
  const array& b_in = inputs[1];
  require_float_dtype(tag, a_in, out, encoder);
  require_float_dtype(tag, b_in, out, encoder);
  size_t count = inputs.size();
  if (count < 3 || count > 5) {
    omarchy::unsupported(tag + " mask arity", out);
  }
  // Allocate the output before size checks so a too-large out surfaces
  // as the named UNSUPPORTED error before we burn cycles on temp mask
  // copies or temporary array allocations.
  out.set_data(allocate_omarchy(out.nbytes()));
  if (out.size() == 0) {
    return;
  }

  bool has_out_mask = count == 3 || count == 5;
  bool has_op_mask = count >= 4;
  const array& out_mask = inputs[2];
  const array& lhs_mask = inputs[count - 2];
  const array& rhs_mask = inputs[count - 1];

  // Bool casts read packed words in physical order. Preserve the zero-copy
  // path for dense and broadcast masks; materialize transposed layouts first
  // so the cast values and the strides used by the block-mask kernel describe
  // the same logical order.
  std::optional<array> lhs_dense;
  std::optional<array> rhs_dense;
  std::optional<array> out_dense;
  std::optional<array> lhs_values;
  std::optional<array> rhs_values;
  std::optional<array> out_values;
  const array* lhs_logical = &lhs_mask;
  const array* rhs_logical = &rhs_mask;
  const array* out_logical = &out_mask;
  auto resolve_mask = [&](
                          const array& mask,
                          std::optional<array>& dense,
                          std::optional<array>& values,
                          const array*& logical) {
    if (mask.dtype() == bool_) {
      logical = &ensure_dense(
          mask, is_flat_readable(mask), dense, encoder, s);
      values = cast_bool_mask(*logical, tag, out, encoder);
    } else if (mask.dtype() != float32) {
      omarchy::unsupported(tag + " mask dtype", out);
    }
  };
  if (has_op_mask) {
    resolve_mask(lhs_mask, lhs_dense, lhs_values, lhs_logical);
    resolve_mask(rhs_mask, rhs_dense, rhs_values, rhs_logical);
  }
  if (has_out_mask) {
    resolve_mask(out_mask, out_dense, out_values, out_logical);
  }
  const array& lhs_values_ref = lhs_values ? *lhs_values : lhs_mask;
  const array& rhs_values_ref = rhs_values ? *rhs_values : rhs_mask;
  const array& out_values_ref = out_values ? *out_values : out_mask;

  int m = a_in.shape(-2);
  int k = a_in.shape(-1);
  int n = b_in.shape(-1);

  // Masked operands: one dispatch materializes the operand into a dense
  // temp while applying the block mask; the plain tiled matmul then runs
  // on the temps. Without operand masks the matmul dispatch handles
  // layouts directly, and masked blocks contribute exactly zero to every
  // output element, so skipping their arithmetic is unnecessary for the
  // contract.
  array a_masked = a_in;
  array b_masked = b_in;
  if (has_op_mask) {
    a_masked = make_dense_temp(a_in, tag, out, encoder);
    dispatch_block_mask(
        a_in,
        lhs_values_ref,
        *lhs_logical,
        a_masked,
        m,
        k,
        block_size_,
        tag,
        out);
    b_masked = make_dense_temp(b_in, tag, out, encoder);
    dispatch_block_mask(
        b_in,
        rhs_values_ref,
        *rhs_logical,
        b_masked,
        k,
        n,
        block_size_,
        tag,
        out);
  }
  dispatch_matmul(tag, {a_masked, b_masked}, out, 1.0f, 0.0f, false, s);
  if (has_out_mask) {
    dispatch_block_mask(
        out, out_values_ref, *out_logical, out, m, n, block_size_, tag, out);
  }
}

void GatherMM::eval_gpu(const std::vector<array>& inputs, array& out) {
  const std::string tag = name();
  const Stream& s = out.primitive().stream();
  auto& encoder = omarchy::get_command_encoder(s);
  const array& a_in = inputs[0];
  const array& b_in = inputs[1];
  const array& lhs = inputs[2];
  const array& rhs = inputs[3];
  require_float_dtype(tag, a_in, out, encoder);
  require_float_dtype(tag, b_in, out, encoder);
  if (lhs.dtype() != uint32 || rhs.dtype() != uint32) {
    omarchy::unsupported(tag + " index dtype", out);
  }
  if (lhs.shape() != rhs.shape()) {
    omarchy::unsupported(tag + " index shape", out);
  }
  std::optional<array> lhs_temp;
  std::optional<array> rhs_temp;
  const array& lhs_d =
      ensure_dense(lhs, lhs.flags().row_contiguous, lhs_temp, encoder, s);
  const array& rhs_d =
      ensure_dense(rhs, rhs.flags().row_contiguous, rhs_temp, encoder, s);

  // The gathered base offsets are index * matrix_size, so both operands
  // must be dense batched stacks; a uniform in-matrix transposition keeps
  // its zero-copy path, anything else materializes first.
  bool a_transposed = is_dense_batched_matrix(a_in, true);
  std::optional<array> a_materialized;
  if (!a_transposed && !is_dense_batched_matrix(a_in, false)) {
    a_materialized = materialize_batched_matrix(a_in, tag, out, s);
  }
  const array& a = a_materialized ? *a_materialized : a_in;
  bool b_transposed = is_dense_batched_matrix(b_in, true);
  std::optional<array> b_materialized;
  if (!b_transposed && !is_dense_batched_matrix(b_in, false)) {
    b_materialized = materialize_batched_matrix(b_in, tag, out, s);
  }
  const array& b = b_materialized ? *b_materialized : b_in;
  if (a.shape(-1) != b.shape(-2)) {
    omarchy::unsupported(tag + " matrix dimensions", out);
  }

  out.set_data(allocate_omarchy(out.nbytes()));
  int m = a.shape(-2);
  int k = a.shape(-1);
  int n = b.shape(-1);
  size_t batch_count = lhs_d.size();
  if (out.size() == 0) {
    return;
  }
  if (batch_count > omarchy::kMaxComputeGroupCountX) {
    omarchy::unsupported(tag + " batch count", out);
  }

  // Binding 2 packs the index words [all lhs | all rhs]; GatherMM has no
  // C operand, so its binding slot is free.
  if (lhs_d.offset() % 4 != 0 || rhs_d.offset() % 4 != 0) {
    omarchy::unsupported(tag + " index byte offset", out);
  }
  array indices(
      Shape{static_cast<int>(2 * batch_count)}, uint32, nullptr, {});
  array::Flags index_flags;
  index_flags.contiguous = true;
  index_flags.row_contiguous = true;
  index_flags.col_contiguous = true;
  indices.set_data(
      allocate_omarchy(indices.nbytes()),
      indices.size(),
      Strides{1},
      index_flags,
      0);
  encoder.add_temporary(indices);
  encoder.add_temporary(lhs_d);
  encoder.add_temporary(rhs_d);
  encoder.copy_buffer(
      binding(lhs_d).buffer,
      binding(indices).buffer,
      lhs_d.nbytes(),
      static_cast<VkDeviceSize>(lhs_d.offset()),
      0);
  encoder.copy_buffer(
      binding(rhs_d).buffer,
      binding(indices).buffer,
      rhs_d.nbytes(),
      static_cast<VkDeviceSize>(rhs_d.offset()),
      static_cast<VkDeviceSize>(lhs_d.nbytes()));

  omarchy::ComputeParams params;
  params.count = checked_u32(out.size(), tag, out);
  params.lhs_size = checked_u32(a.size(), tag, out);
  params.rhs_size = checked_u32(b.size(), tag, out);
  params.reduce_size = checked_u32(k, tag, out);
  params.output_size = params.count;
  params.lhs_offset = checked_item_offset(a, a.size(), tag, out);
  params.rhs_offset = checked_item_offset(b, b.size(), tag, out);
  params.output_offset = checked_item_offset(out, out.size(), tag, out);
  params.aux_size = checked_u32(batch_count, tag, out);
  params.aux_offset = 0;
  params.matrix_m = checked_u32(m, tag, out);
  params.matrix_n = checked_u32(n, tag, out);
  params.matrix_k = checked_u32(k, tag, out);
  params.flags = (b_transposed ? 1u : 0u) | (a_transposed ? 4u : 0u);
  if (!omarchy::compute_index_span_fits(params.lhs_offset, a.size()) ||
      !omarchy::compute_index_span_fits(params.rhs_offset, b.size())) {
    omarchy::unsupported(tag + " index span", out);
  }
  std::array<omarchy::ComputeBinding, 4> bindings{
      binding(a), binding(b), binding(indices), binding(out)};
  auto kernel = select_float_kernel(
      out.dtype(),
      omarchy::ComputeKernel::GatherMmF32,
      omarchy::ComputeKernel::GatherMmF16,
      omarchy::ComputeKernel::GatherMmBF16);
  encoder.dispatch_compute(
      kernel,
      bindings,
      params,
      matrix_group_count(params.matrix_n),
      matrix_group_count(params.matrix_m),
      checked_u32(batch_count, tag, out));
}

void SegmentedMM::eval_gpu(const std::vector<array>& inputs, array& out) {
  const std::string tag = name();
  const Stream& s = out.primitive().stream();
  auto& encoder = omarchy::get_command_encoder(s);
  const array& a_in = inputs[0];
  const array& b_in = inputs[1];
  const array& segments = inputs[2];
  require_float_dtype(tag, a_in, out, encoder);
  require_float_dtype(tag, b_in, out, encoder);
  if (segments.dtype() != uint32) {
    omarchy::unsupported(tag + " segments dtype", out);
  }
  if (a_in.ndim() != 2 || b_in.ndim() != 2 || a_in.shape(1) != b_in.shape(0)) {
    omarchy::unsupported(tag + " matrix dimensions", out);
  }
  // The segmented shader indexes rows by matrix_k, so only the natural
  // gaps pass through; anything else materializes first.
  std::optional<array> a_materialized;
  uint32_t a_gap = 0;
  bool a_transposed = false;
  classify_matmul_operand(
      a_in, a_transposed, a_gap, a_materialized, tag, out, s);
  uint32_t a_natural = a_transposed ? a_in.shape(0) : a_in.shape(1);
  if (!a_materialized && a_gap != a_natural) {
    a_materialized = materialize_batched_matrix(a_in, tag, out, s);
    a_transposed = false;
  }
  const array& a = a_materialized ? *a_materialized : a_in;
  std::optional<array> b_materialized;
  uint32_t b_gap = 0;
  bool b_transposed = false;
  classify_matmul_operand(
      b_in, b_transposed, b_gap, b_materialized, tag, out, s);
  uint32_t b_natural = b_transposed ? b_in.shape(0) : b_in.shape(1);
  if (!b_materialized && b_gap != b_natural) {
    b_materialized = materialize_batched_matrix(b_in, tag, out, s);
    b_transposed = false;
  }
  const array& b = b_materialized ? *b_materialized : b_in;
  std::optional<array> segments_temp;
  const array& segments_d = ensure_dense(
      segments, segments.flags().row_contiguous, segments_temp, encoder, s);

  out.set_data(allocate_omarchy(out.nbytes()));
  if (out.size() == 0) {
    return;
  }
  int m = a.shape(0);
  int k = a.shape(1);
  int n = b.shape(1);
  size_t num_segments = segments_d.size() / 2;
  if (num_segments * static_cast<size_t>(m) * n != out.size()) {
    omarchy::unsupported(tag + " segment count", out);
  }
  if (num_segments > omarchy::kMaxComputeGroupCountX) {
    omarchy::unsupported(tag + " segment count", out);
  }
  omarchy::ComputeParams params;
  params.count = checked_u32(out.size(), tag, out);
  params.lhs_size = checked_u32(a.size(), tag, out);
  params.rhs_size = checked_u32(b.size(), tag, out);
  params.reduce_size = checked_u32(k, tag, out);
  params.output_size = params.count;
  params.lhs_offset = checked_item_offset(a, a.size(), tag, out);
  params.rhs_offset = checked_item_offset(b, b.size(), tag, out);
  params.output_offset = checked_item_offset(out, out.size(), tag, out);
  params.aux_offset =
      checked_item_offset(segments_d, segments_d.size(), tag, out);
  params.matrix_m = checked_u32(m, tag, out);
  params.matrix_n = checked_u32(n, tag, out);
  params.matrix_k = checked_u32(k, tag, out);
  params.flags = (b_transposed ? 1u : 0u) | (a_transposed ? 4u : 0u);
  if (!omarchy::compute_index_span_fits(params.lhs_offset, a.size()) ||
      !omarchy::compute_index_span_fits(params.rhs_offset, b.size())) {
    omarchy::unsupported(tag + " index span", out);
  }
  std::array<omarchy::ComputeBinding, 4> bindings{
      binding(a), binding(b), binding(segments_d), binding(out)};
  auto kernel = select_float_kernel(
      out.dtype(),
      omarchy::ComputeKernel::SegmentedMmF32,
      omarchy::ComputeKernel::SegmentedMmF16,
      omarchy::ComputeKernel::SegmentedMmBF16);
  encoder.dispatch_compute(
      kernel,
      bindings,
      params,
      matrix_group_count(params.matrix_n),
      matrix_group_count(params.matrix_m),
      checked_u32(num_segments, tag, out));
}

OMARCHY_UNARY(Ceil, CeilOperation)
namespace {

// Wave 7: linear algebra. Every factorization primitive runs one
// workgroup per batch matrix in float32 only, matching the upstream CPU
// dtype contract (float32/float64; float64 has no Omarchy transport).
// Iterative kernels report failure through a u32 status word that the
// host checks behind a synchronize, so a degenerate input raises a named
// error instead of returning a silently wrong factorization.

size_t linalg_batch_count(const Shape& shape) {
  size_t batch = 1;
  int batch_rank = static_cast<int>(shape.size()) - 2;
  for (int axis = 0; axis < batch_rank; ++axis) {
    batch *= static_cast<size_t>(shape[axis]);
  }
  return batch;
}

// G18G runs the latency-bound float linalg workgroups at 128 lanes (M6X-08);
// every other part keeps the 256-lane kernel.
omarchy::ComputeKernel linalg_g18_kernel(
    omarchy::CommandEncoder& encoder,
    omarchy::ComputeKernel kernel) {
  if (encoder.device().capabilities().device_name.find("G18G") ==
      std::string::npos) {
    return kernel;
  }
  switch (kernel) {
    case omarchy::ComputeKernel::LinalgInverseF32:
      return omarchy::ComputeKernel::LinalgInverseF32G18;
    case omarchy::ComputeKernel::LinalgQrF32:
      return omarchy::ComputeKernel::LinalgQrF32G18;
    case omarchy::ComputeKernel::LinalgEigF32:
      return omarchy::ComputeKernel::LinalgEigF32G18;
    default:
      return kernel;
  }
}

// Every linalg kernel runs one workgroup per batch matrix and reads
// matrix = aux_offset + gl_WorkGroupID.x with no grid-stride loop, so the
// host chunks the batch: no dispatch requests more than the 65535
// workgroup clamp, and each chunk carries its first matrix index in
// aux_offset (the field is unused by every linalg shader). Batch <= 65535
// stays a single dispatch with aux_offset == 0, identical to the old path.
void dispatch_linalg_batch(
    omarchy::CommandEncoder& encoder,
    omarchy::ComputeKernel kernel,
    std::span<const omarchy::ComputeBinding> bindings,
    omarchy::ComputeParams& params,
    uint32_t batch) {
  for (uint32_t first = 0; first < batch;) {
    const uint32_t groups =
        std::min(batch - first, omarchy::kMaxComputeGroupCountX);
    params.aux_offset = first;
    encoder.dispatch_compute(kernel, bindings, params, groups);
    first += groups;
  }
}

void linalg_require_f32(
    const std::string& name,
    const array& in,
    const array& out) {
  if (in.dtype() != float32) {
    omarchy::unsupported(name + " dtype", out);
  }
}

void linalg_copy_dense(
    const array& in,
    array& work,
    Stream stream) {
  copy_gpu_inplace(
      in,
      work,
      in.shape(),
      in.strides(),
      work.strides(),
      0,
      0,
      in.flags().row_contiguous ? CopyType::Vector : CopyType::General,
      stream);
}

// Join pending work and turn any kernel-pinned status word into the
// named failure for this primitive.
void linalg_check_status(
    array& scratch,
    omarchy::CommandEncoder& encoder,
    const char* message,
    const array& out) {
  encoder.synchronize();
  const uint32_t* words = scratch.data<uint32_t>();
  for (size_t i = 0; i < scratch.size(); ++i) {
    if (words[i] != 0) {
      throw std::runtime_error(message);
    }
  }
}

} // namespace

void Cholesky::eval_gpu(const std::vector<array>& inputs, array& out) {
  const array& in = inputs.at(0);
  auto& encoder = omarchy::get_command_encoder(out.primitive().stream());
  linalg_require_f32(name(), in, out);
  if (in.shape(-1) != in.shape(-2)) {
    omarchy::unsupported(std::string("non-square ") + name(), out);
  }
  const uint32_t n = checked_u32(in.shape(-1), name(), out);
  const uint32_t batch =
      checked_u32(linalg_batch_count(in.shape()), name(), out);
  out.set_data(allocate_omarchy(out.nbytes()));
  if (out.size() == 0) {
    return;
  }
  linalg_copy_dense(in, out, out.primitive().stream());
  auto scratch = make_u32_scratch(std::max<size_t>(batch, 1u), encoder);
  dispatch_clear_u32(scratch, 0, encoder);
  omarchy::ComputeParams params;
  params.matrix_n = n;
  params.output_size = batch;
  params.flags = state() ? 1u : 0u;
  std::array<omarchy::ComputeBinding, 2> bindings{
      binding(out), binding(scratch)};
  dispatch_linalg_batch(
      encoder, omarchy::ComputeKernel::LinalgCholeskyF32, bindings, params, batch);
  linalg_check_status(
      scratch,
      encoder,
      "[Cholesky::eval_gpu] Cholesky decomposition requires a positive"
      " definite matrix.",
      out);
}
void Compiled::eval_gpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  omarchy::eval_compiled_tape(
      tape_, inputs_, outputs_, inputs, outputs, stream());
}
void Conjugate::eval_gpu(const std::vector<array>& inputs, array& out) {
  // Upstream conjugate() returns real input unchanged before a
  // primitive is built (mlx/ops.cpp), so eval only ever sees
  // complex64 here. The op negates the imaginary component.
  dispatch_complex(
      name(),
      ComplexConjugate,
      inputs,
      out,
      out.primitive().stream());
}
// General direct convolution for the channels-last layouts upstream
// hands this primitive: input [N, (D,) (H,) W, C] and weight
// [O, (kD,) (kH,) kW, C_per_group], both row-major. Grouped convolutions
// run one thread per output element; large windows split into
// bounded per-output chunks and a float32 scratch reduction so shader
// trip limits cannot truncate the result. Convolutions with groups == 1
// build an im2col matrix and run the matmul instead (below). Index guards
// contribute zero for padding. The direct kernel covers
// every combination the public ops build: groups including the
// depthwise case, the flip that conv_transpose uses, input dilation,
// kernel dilation, strides, and asymmetric padding, over 1D, 2D, and
// 3D spatial ranks. Lower ranks ride the same kernel with degenerate
// extent-one outer axes, matching the upstream CPU reference where
// slow_conv_1D is slow_conv_2D with an extent-one height axis.
void Convolution::eval_gpu(const std::vector<array>& inputs, array& out) {
  const array& in = inputs.at(0);
  const array& wt = inputs.at(1);
  auto& encoder = omarchy::get_command_encoder(out.primitive().stream());
  require_float_dtype("Convolution", in, out, encoder);
  require_float_dtype("Convolution", wt, out, encoder);
  const int spatial = in.ndim() - 2;
  if (spatial < 1 || spatial > 3 || in.ndim() != wt.ndim()) {
    omarchy::unsupported("Convolution shapes", out);
  }
  // Materialize operands whose strides are not the standard
  // channels-last and O(HKW) row-major layouts; cache slices and
  // transposes compose that way. The engine keeps each temp alive
  // until the submission lands.
  std::optional<array> in_materialized;
  std::optional<array> wt_materialized;
  if (!in.flags().row_contiguous) {
    in_materialized = materialize_batched_matrix(
        in, "Convolution", out, out.primitive().stream());
  }
  if (!wt.flags().row_contiguous) {
    wt_materialized = materialize_batched_matrix(
        wt, "Convolution", out, out.primitive().stream());
  }
  const array& x = in_materialized ? *in_materialized : in;
  const array& w = wt_materialized ? *wt_materialized : wt;

  auto axis_extent =
      [](const array& a, int axis) { return a.shape(1 + axis); };
  const int batch = x.shape(0);
  const int in_channels = x.shape(x.ndim() - 1);
  const int out_channels = w.shape(0);
  const int in_channels_per_group = w.shape(w.ndim() - 1);
  // Per-axis extents outermost-first with extent-one fill.
  std::vector<int> in_ext(spatial), kern_ext(spatial);
  for (int axis = 0; axis < spatial; ++axis) {
    in_ext[axis] = axis_extent(x, axis);
    kern_ext[axis] = axis_extent(w, axis);
  }
  if (groups_ <= 0 || in_channels_per_group * groups_ != in_channels ||
      out_channels % groups_ != 0 || out.shape(0) != batch ||
      out.shape(out.ndim() - 1) != out_channels) {
    omarchy::unsupported("Convolution shapes", out);
  }

  out.set_data(allocate_omarchy(out.nbytes()));
  if (out.size() == 0) {
    return;
  }
  uint32_t total = checked_u32(out.size(), "Convolution", out);
  omarchy::ComputeParams params;
  // Push-constant routing mirrors shaders/conv.comp: spatial extents,
  // kernel window, and the conv parameters ride the generic dims
  // fields because the fixed ComputeParams layout has no conv block.
  // Axes are packed outermost-first (depth, height, width); absent
  // axes read back as extent one and unit parameters. The shader
  // comment carries the full table.
  auto axis_or_one = [&](const std::vector<int>& values, int axis) {
    return static_cast<uint32_t>(axis < spatial ? values[axis] : 1);
  };
  auto pad_lo_axis = [&](int axis) {
    return axis_or_one(padding_lo_, axis);
  };
  // MLX_OMARCHY_CONV_DIRECT_MM=1 gates the faster conv routes in this
  // function: the unit-window implicit GEMM rides the cooperative-matrix
  // direct matmul kernel dispatch_matmul picks for the identical
  // A @ B^T shape (instead of the 16x16 one-output-per-thread tile), and
  // symmetric-pad depthwise 1-D convs run the straight-line ConvDw1d
  // kernel over a zero-padded copy. Flag-unset paths are byte-identical
  // (VS-3).
  static const bool conv_direct_mm =
      omarchy::env_flag("MLX_OMARCHY_CONV_DIRECT_MM");
  bool unit_window = !flip_ && groups_ == 1;
  for (int axis = 0; axis < spatial; ++axis) {
    if (kern_ext[axis] != 1 || in_ext[axis] != out.shape(1 + axis) ||
        axis_or_one(kernel_strides_, axis) != 1u ||
        pad_lo_axis(axis) != 0u ||
        axis_or_one(kernel_dilation_, axis) != 1u ||
        axis_or_one(input_dilation_, axis) != 1u) {
      unit_window = false;
    }
  }
  if (unit_window) {
    const uint32_t matrix_n =
        checked_u32(out_channels, "Convolution", out);
    const uint32_t matrix_k =
        checked_u32(in_channels, "Convolution", out);
    const uint32_t matrix_m = total / matrix_n;
    omarchy::ComputeParams gemm;
    gemm.count = total;
    gemm.reduce_size = matrix_k;
    gemm.output_size = total;
    gemm.matrix_m = matrix_m;
    gemm.matrix_n = matrix_n;
    gemm.matrix_k = matrix_k;
    gemm.flags = 1u;
    gemm.lhs_gap = matrix_k;
    gemm.rhs_gap = matrix_k;
    gemm.lhs_offset = checked_item_offset(x, x.size(), "Convolution", out);
    gemm.rhs_offset = checked_item_offset(w, w.size(), "Convolution", out);
    gemm.output_offset =
        checked_item_offset(out, out.size(), "Convolution", out);
    gemm.lhs_size = checked_u32(x.size(), "Convolution", out);
    gemm.rhs_size = checked_u32(w.size(), "Convolution", out);
    std::array<omarchy::ComputeBinding, 4> bindings{
        binding(x), binding(w), binding(out), binding(out)};
    auto gemm_kernel = select_float_kernel(
        out.dtype(),
        omarchy::ComputeKernel::MatmulF32,
        omarchy::ComputeKernel::MatmulF16,
        omarchy::ComputeKernel::MatmulBF16);
    uint32_t gemm_tile_n = 16u;
    uint32_t gemm_tile_m = 16u;
    if (conv_direct_mm) {
      static const bool coopmat_disabled =
          omarchy::env_flag("MLX_OMARCHY_NO_COOPMAT");
      const auto& caps = encoder.device().capabilities();
      const bool direct_aligned =
          ((gemm.lhs_offset | gemm.rhs_offset | gemm.output_offset |
            gemm.lhs_gap | gemm.rhs_gap) &
           1u) == 0u;
      const Dtype direct_dtype = out.dtype() == float16
          ? float16
          : out.dtype() == bfloat16 ? bfloat16 : float32;
      const bool direct_shape = direct_dtype == float16
          ? caps.cooperative_matrix_f16_8
          : direct_dtype == bfloat16 ? caps.cooperative_matrix_bf16_8
                                     : true;
      const bool direct = caps.cooperative_matrix_f32_8 &&
          caps.subgroup_size == 32u && !coopmat_disabled &&
          matrix_m >= 32u && matrix_n >= 32u &&
          (matrix_k % 8u) == 0u && (matrix_n & 1u) == 0u &&
          direct_aligned && direct_shape;
      if (direct) {
        const omarchy::ComputeKernel pick =
            direct_dtype == float16 ? omarchy::ComputeKernel::MatmulDirectF16Nt
            : direct_dtype == bfloat16
                ? omarchy::ComputeKernel::MatmulDirectBF16Nt
                : omarchy::ComputeKernel::MatmulDirectF32Nt;
        const omarchy::DirectMatmulRoute route =
            omarchy::select_direct_matmul_route(
                omarchy::kDirectMatmulRows,
                caps.device_name,
                direct_dtype,
                false,
                true,
                matrix_m,
                matrix_n,
                {pick, 64u});
        gemm_kernel = route.kernel;
        gemm_tile_n = route.tile_n;
        gemm_tile_m = 64u;
        omarchy::capsim::require_backed(
            encoder.device(),
            caps,
            direct,
            "Convolution MatmulDirect",
            direct_dtype == float16
                ? "cooperative_matrix_fp32_8x8x8+cooperative_matrix_fp16_8x8x8"
            : direct_dtype == bfloat16
                ? "cooperative_matrix_fp32_8x8x8+cooperative_matrix_bf16_8x8x8"
                : "cooperative_matrix_fp32_8x8x8",
            encoder.device().hardware_capabilities().cooperative_matrix_f32_8);
      }
    }
    encoder.dispatch_compute(
        gemm_kernel,
        bindings,
        gemm,
        matrix_group_count(matrix_n, gemm_tile_n),
        matrix_group_count(matrix_m, gemm_tile_m),
        1u);
    return;
  }

  // Depthwise 1-D (GatedDeltaNet prefill conv): straight-line kernel, bit-exact
  // to the general conv.comp path (same ascending-tap accumulation and store).
  if (spatial == 1 && groups_ == in_channels && out_channels == in_channels &&
      in_channels_per_group == 1 && !flip_ &&
      axis_or_one(kernel_strides_, 0) == 1u && pad_lo_axis(0) == 0u &&
      axis_or_one(kernel_dilation_, 0) == 1u &&
      axis_or_one(input_dilation_, 0) == 1u &&
      out.shape(1) == in_ext[0] - kern_ext[0] + 1) {
    omarchy::ComputeParams dw;
    dw.count = total;
    dw.operation = checked_u32(kern_ext[0], "Convolution", out);
    dw.lhs_size = checked_u32(in_ext[0], "Convolution", out);
    dw.rhs_size = checked_u32(out.shape(1), "Convolution", out);
    dw.reduce_size = checked_u32(in_channels, "Convolution", out);
    dw.output_size = total;
    dw.lhs_offset = checked_item_offset(x, x.size(), "Convolution", out);
    dw.rhs_offset = checked_item_offset(w, w.size(), "Convolution", out);
    dw.output_offset = checked_item_offset(out, out.size(), "Convolution", out);
    std::array<omarchy::ComputeBinding, 3> dw_bindings{
        binding(x), binding(w), binding(out)};
    encoder.dispatch_compute(
        select_float_kernel(
            out.dtype(),
            omarchy::ComputeKernel::ConvDw1dF32,
            omarchy::ComputeKernel::ConvDw1dF16,
            omarchy::ComputeKernel::ConvDw1dBF16),
        dw_bindings,
        dw,
        omarchy::compute_dispatch_group_count(total));
    return;
  }

  // Same depthwise kernel over a zero-padded copy when padding is
  // symmetric (Parakeet conformer conv1d, k=9 pad=4): the pad taps read
  // the zeroed region and contribute +0.0*w terms where conv.comp's
  // index guards skip the tap entirely. That is bit-identical except
  // one corner: a window accumulating exactly -0.0 flips to +0.0 when a
  // skipped tap's weight is positive. Accepted because the measured
  // encoder outputs were bit-identical across the ABBA corpus, and a
  // per-tap bound check would cost the straight-line win this route
  // exists for. Batch 1, contiguous input only; flagged with the
  // unit-window direct-GEMM route above (VS-3).
  if (conv_direct_mm && spatial == 1 && groups_ == in_channels &&
      out_channels == in_channels && in_channels_per_group == 1 &&
      !flip_ && batch == 1 && x.flags().row_contiguous &&
      axis_or_one(kernel_strides_, 0) == 1u && pad_lo_axis(0) > 0u &&
      axis_or_one(padding_hi_, 0) == pad_lo_axis(0) &&
      axis_or_one(kernel_dilation_, 0) == 1u &&
      axis_or_one(input_dilation_, 0) == 1u &&
      out.shape(1) ==
          in_ext[0] - kern_ext[0] + 1 + 2 * static_cast<int>(pad_lo_axis(0))) {
    const uint32_t pad = pad_lo_axis(0);
    array xpad(
        Shape{1, in_ext[0] + 2 * static_cast<int>(pad), in_channels},
        x.dtype(),
        nullptr,
        {});
    xpad.set_data(allocate_omarchy(xpad.nbytes()));
    encoder.add_temporary(xpad);
    encoder.fill_buffer(binding(xpad).buffer, 0u, xpad.nbytes(), 0);
    copy_gpu_inplace(
        x,
        xpad,
        Shape{static_cast<int>(static_cast<int64_t>(in_ext[0]) *
                               in_channels)},
        Strides{1},
        Strides{1},
        /*i_offset=*/0,
        /*o_offset=*/static_cast<int64_t>(pad) * in_channels,
        CopyType::General,
        out.primitive().stream());
    omarchy::ComputeParams dw;
    dw.count = total;
    dw.operation = checked_u32(kern_ext[0], "Convolution", out);
    dw.lhs_size = checked_u32(in_ext[0] + 2 * pad, "Convolution", out);
    dw.rhs_size = checked_u32(out.shape(1), "Convolution", out);
    dw.reduce_size = checked_u32(in_channels, "Convolution", out);
    dw.output_size = total;
    dw.lhs_offset = checked_item_offset(xpad, xpad.size(), "Convolution", out);
    dw.rhs_offset = checked_item_offset(w, w.size(), "Convolution", out);
    dw.output_offset = checked_item_offset(out, out.size(), "Convolution", out);
    std::array<omarchy::ComputeBinding, 3> dw_bindings{
        binding(xpad), binding(w), binding(out)};
    encoder.dispatch_compute(
        select_float_kernel(
            out.dtype(),
            omarchy::ComputeKernel::ConvDw1dF32,
            omarchy::ComputeKernel::ConvDw1dF16,
            omarchy::ComputeKernel::ConvDw1dBF16),
        dw_bindings,
        dw,
        omarchy::compute_dispatch_group_count(total));
    return;
  }

  // Depthwise 2-D (Parakeet frontend convs): same straight-line approach
  // as ConvDw1d, with stride/pad/dilation carried in params and the pad
  // taps skipped by bounds guards — the same +0.0 terms conv.comp's
  // guards add, so the stored bits are identical. The shader indexes x
  // channels-last linearly, so this is contiguous input only (the same
  // gate the padded dw1d route carries). Flagged with the unit-window
  // direct-GEMM route above (VS-3 residual).
  if (conv_direct_mm && spatial == 2 && groups_ == in_channels &&
      out_channels == in_channels && in_channels_per_group == 1 &&
      !flip_ && x.flags().row_contiguous &&
      axis_or_one(input_dilation_, 0) == 1u &&
      axis_or_one(input_dilation_, 1) == 1u) {
    omarchy::ComputeParams dw;
    dw.count = total;
    dw.operation = checked_u32(kern_ext[1], "Convolution", out);
    dw.lhs_size = checked_u32(in_ext[0], "Convolution", out);
    dw.rhs_size = checked_u32(in_ext[1], "Convolution", out);
    dw.reduce_size = checked_u32(in_channels, "Convolution", out);
    dw.output_size = checked_u32(out.shape(1), "Convolution", out);
    dw.matrix_m = checked_u32(out.shape(2), "Convolution", out);
    dw.aux_offset = checked_u32(kern_ext[0], "Convolution", out);
    dw.in_strides[0] = axis_or_one(kernel_strides_, 0);
    dw.in_strides[1] = axis_or_one(kernel_strides_, 1);
    dw.out_strides[0] = pad_lo_axis(0);
    dw.out_strides[1] = pad_lo_axis(1);
    dw.out_strides[2] = axis_or_one(kernel_dilation_, 0);
    dw.out_strides[3] = axis_or_one(kernel_dilation_, 1);
    dw.lhs_offset = checked_item_offset(x, x.size(), "Convolution", out);
    dw.rhs_offset = checked_item_offset(w, w.size(), "Convolution", out);
    dw.output_offset = checked_item_offset(out, out.size(), "Convolution", out);
    std::array<omarchy::ComputeBinding, 3> dw2d_bindings{
        binding(x), binding(w), binding(out)};
    encoder.dispatch_compute(
        select_float_kernel(
            out.dtype(),
            omarchy::ComputeKernel::ConvDw2dF32,
            omarchy::ComputeKernel::ConvDw2dF16,
            omarchy::ComputeKernel::ConvDw2dBF16),
        dw2d_bindings,
        dw,
        omarchy::compute_dispatch_group_count(total));
    return;
  }

  // 1-D k-tap GEMM decomposition (2026-10-01 OpCost receipt): the direct
  // conv.comp kernel is memory-bound per output element and measured
  // 22-121 ms on the Kokoro vocoder shapes while the same convolution as
  // k shifted (L_out x C_in) @ (C_in x C_out) matmuls measures 1.7-9.3 ms
  // (13x) with max_abs_err ~1e-5 at fp32. Rank-1, groups=1, unit stride,
  // unit kernel and input dilation, no kernel flip, fp32, batch 1:
  // out[l, o] = sum_j x[l + j - pad, :] @ w[:, j, :]^T.
  //
  // Built as plain graph ops (slice/reshape/transpose/matmul/
  // concatenate/add — the validated python prototype's graph) and driven
  // with a host join per conv, so the per-tap matmuls ride the standard
  // dispatch_matmul path instead of hand-set params. Edge rows keep
  // fewer taps via per-tap slice bounds; the zero pads are raw
  // allocate+fill_buffer because mx::zeros inside eval_gpu hits the
  // GPU-in-flight scalar-fill guard. Anything else (2-D/3-D, flip,
  // strides, dilations, non-f32) takes the im2col route below, and groups
  // other than 1 the direct kernel.
  if (spatial == 1 && groups_ == 1 && !flip_ && out.dtype() == float32 &&
      batch == 1 && axis_or_one(kernel_strides_, 0) == 1u &&
      axis_or_one(kernel_dilation_, 0) == 1u &&
      axis_or_one(input_dilation_, 0) == 1u && kern_ext[0] >= 2) {
    const int L_in = in_ext[0];
    const int L_out = out.shape(1);
    const int k = kern_ext[0];
    const int pad = pad_lo_axis(0);
    const int ci = in_channels;
    const int co = out_channels;
    // Scratch cap: the k planes cost k * L_out * co * 4 bytes live at
    // once. Above the cap (MLX_OMARCHY_CONV_GEMM_MAX_SCRATCH_BYTES,
    // default 1 GiB) fall back to the im2col route instead of
    // stressing the allocator on very long inputs.
    const int64_t scratch_bytes =
        static_cast<int64_t>(k) * L_out * co * static_cast<int64_t>(4);
    int64_t cap = 1ll << 30;
    if (const char* v = omarchy::env_str("MLX_OMARCHY_CONV_GEMM_MAX_SCRATCH_BYTES")) {
      cap = std::atoll(v);
    }
    if (scratch_bytes > cap) {
      // Fall through to the im2col route below.
    } else {
    const int64_t plane = static_cast<int64_t>(L_out) * co;
    // Scratch planes: tap j occupies scratch[j, lo_j : hi_j, :]; the
    // rest stays zero so the plane reduce needs no per-row masks.
    // Per tap: one (rows, ci) @ (ci, co) matmul into a compact temp
    // (output_offset 0 — the only layout the matmul kernel's own
    // dispatch_matmul ever uses), then a strided copy into the plane.
    // lhs reads x rows [lo + off, lo + off + rows) — INPUT coordinates
    // (lo/hi are output coordinates; off = j - pad shifts the window).
    array scratch(
        Shape{k, L_out, co}, float32, nullptr, {});
    scratch.set_data(allocate_omarchy(scratch.nbytes()));
    encoder.add_temporary(scratch);
    encoder.fill_buffer(binding(scratch).buffer, 0u, scratch.nbytes(), 0);

    auto matmul_kernel = omarchy::ComputeKernel::MatmulF32;
    for (int j = 0; j < k; ++j) {
      const int off = j - pad;
      const int lo = std::max(-off, 0);
      const int hi = std::min(L_out, L_in - off);
      const int rows = hi - lo;
      if (rows <= 0) {
        continue;
      }
      const int x_lo = lo + off;  // input-coordinate row start
      array tmp(
          Shape{rows, co}, float32, nullptr, {});
      tmp.set_data(allocate_omarchy(tmp.nbytes()));
      encoder.add_temporary(tmp);
      omarchy::ComputeParams mm;
      mm.count = checked_u32(
          static_cast<int64_t>(rows) * co, "Convolution", out);
      mm.output_size = mm.count;
      mm.reduce_size = checked_u32(ci, "Convolution", out);
      mm.matrix_m = checked_u32(rows, "Convolution", out);
      mm.matrix_n = checked_u32(co, "Convolution", out);
      mm.matrix_k = mm.reduce_size;
      mm.flags = 1u;
      // lhs: x[0, x_lo : x_lo + rows, :] — (rows, ci) row-major.
      mm.lhs_gap = mm.matrix_k;
      // rhs: w[:, j, :] — (co, ci) rows at stride k * ci; the kernel
      // reads B[n, k_idx] = rhs[n * rhs_gap + k_idx], i.e. A @ B^T.
      mm.rhs_gap = checked_u32(static_cast<int64_t>(k) * ci, "Convolution", out);
      mm.lhs_offset =
          checked_item_offset(x, x.size(), "Convolution", out) +
          static_cast<uint32_t>(static_cast<int64_t>(x_lo) * ci);
      mm.rhs_offset =
          checked_item_offset(w, w.size(), "Convolution", out) +
          static_cast<uint32_t>(static_cast<int64_t>(j) * ci);
      mm.output_offset =
          checked_item_offset(tmp, tmp.size(), "Convolution", out);
      mm.lhs_size = checked_u32(x.size(), "Convolution", out);
      mm.rhs_size = checked_u32(w.size(), "Convolution", out);
      std::array<omarchy::ComputeBinding, 4> bindings{
          binding(x), binding(w), binding(tmp), binding(tmp)};
      encoder.dispatch_compute(
          matmul_kernel,
          bindings,
          mm,
          matrix_group_count(mm.matrix_n),
          matrix_group_count(mm.matrix_m),
          1u);
      // Move the compact result into its plane rows.
      copy_gpu_inplace(
          tmp,
          scratch,
          Shape{rows, co},
          Strides{co, 1},
          Strides{co, 1},
          0,
          static_cast<int64_t>(j) * plane + static_cast<int64_t>(lo) * co,
          CopyType::General,
          out.primitive().stream());
    }

    // Reduce the k planes into out with elementwise adds. Plane views
    // share the scratch storage; the chain allocates each partial.
    auto make_plane = [&](int j) {
      array plane_arr(Shape{L_out, co}, float32, nullptr, {});
      plane_arr.copy_shared_buffer(
          scratch,
          Strides{co, 1},
          {true, true, false},
          static_cast<size_t>(plane),
          static_cast<size_t>(j) * plane);
      encoder.add_temporary(plane_arr);
      return plane_arr;
    };
    array acc = make_plane(0);
    for (int j = 1; j < k; ++j) {
      array next(Shape{L_out, co}, float32, nullptr, {});
      dispatch_elementwise(
          name(),
          AddOperation,
          {acc, make_plane(j)},
          next,
          out.primitive().stream());
      acc = next;
    }
    // acc is (L_out, co) row-major; out is (1, L_out, co) row-major.
    out.set_data(allocate_omarchy(out.nbytes()));
    copy_gpu_inplace(
        acc,
        out,
        Shape{L_out, co},
        Strides{co, 1},
        Strides{co, 1},
        0,
        0,
        CopyType::General,
        out.primitive().stream());
    return;
    }  // scratch cap else
  }

  params.count = total;
  params.reduce_size = checked_u32(in_channels_per_group, "Convolution", out);
  params.lhs_offset = checked_item_offset(x, x.size(), "Convolution", out);
  params.rhs_offset = checked_item_offset(w, w.size(), "Convolution", out);
  params.output_offset =
      checked_item_offset(out, out.size(), "Convolution", out);
  params.matrix_m =
      checked_u32(out.shape(out.ndim() - 2), "Convolution", out);
  params.matrix_n = checked_u32(out_channels, "Convolution", out);
  params.rhs_gap = checked_u32(groups_, "Convolution", out);
  params.flags = flip_ ? 1u : 0u;
  params.dims = checked_u32(spatial, "Convolution", out);
  params.lhs_size = axis_or_one(input_dilation_, 0);
  params.rhs_size = axis_or_one(input_dilation_, 1);
  uint32_t input_dilation_axis_2 = axis_or_one(input_dilation_, 2);
  std::memcpy(
      &params.alpha, &input_dilation_axis_2, sizeof(input_dilation_axis_2));
  // Input extents: depth, height, width.
  params.output_size =
      checked_u32(spatial == 3 ? in_ext[0] : 1, "Convolution", out);
  params.matrix_k =
      checked_u32(spatial >= 2 ? in_ext[spatial - 2] : 1, "Convolution", out);
  params.aux_size =
      checked_u32(in_ext[spatial - 1], "Convolution", out);
  // Kernel extents: depth, height, width.
  params.lhs_gap =
      checked_u32(spatial == 3 ? kern_ext[0] : 1, "Convolution", out);
  params.aux_offset =
      checked_u32(spatial >= 2 ? kern_ext[spatial - 2] : 1, "Convolution", out);
  params.operation =
      checked_u32(kern_ext[spatial - 1], "Convolution", out);
  // Output extents outermost-first. The innermost axis rides
  // matrix_m; shape[0..1] carry depth/height when present.
  params.shape[0] =
      checked_u32(spatial >= 2 ? out.shape(1) : 1, "Convolution", out);
  params.shape[1] =
      checked_u32(spatial == 3 ? out.shape(2) : 1, "Convolution", out);
  // Kernel stride and low padding remain independent of kernel flip.
  for (int axis = 0; axis < 3; ++axis) {
    params.in_strides[axis] = axis_or_one(kernel_strides_, axis);
    params.out_strides[axis] = pad_lo_axis(axis);
  }
  // Kernel dilation: depth, height, width.
  params.shape[2] = axis_or_one(kernel_dilation_, spatial == 3 ? 0 : 3);
  params.shape[3] =
      axis_or_one(kernel_dilation_, spatial >= 2 ? spatial - 2 : 3);
  params.out_strides[3] = axis_or_one(kernel_dilation_, spatial - 1);
  auto kernel = select_float_kernel(
      out.dtype(),
      omarchy::ComputeKernel::ConvF32,
      omarchy::ComputeKernel::ConvF16,
      omarchy::ComputeKernel::ConvBF16);
  constexpr uint32_t kConvChunkProducts = 4096;
  uint32_t kernel_products = checked_u32(
      w.size() / static_cast<size_t>(out_channels), "Convolution", out);
  // im2col + GEMM for every groups == 1 convolution that reaches here: the
  // direct kernel is a scalar per-output loop (55-73x the matmul cost per
  // MAC on M1, M1 Max and M2 Max, H73/H75), so build A[rows, K] once (one
  // thread per element, conv.comp flag 16) and run the standard matmul
  // against W[O, K]. Row blocks keep A under
  // MLX_OMARCHY_CONV_IM2COL_MAX_SCRATCH_BYTES (default 1 GiB; a value that
  // is not a positive integer is ignored). Grouped convolutions keep the
  // direct kernel, including its chunked partial-reduction path.
  if (groups_ == 1 && kernel_products > 0) {
    int64_t cap = 1ll << 30;
    if (const char* v = omarchy::env_str("MLX_OMARCHY_CONV_IM2COL_MAX_SCRATCH_BYTES")) {
      char* end = nullptr;
      const long long parsed = std::strtoll(v, &end, 10);
      if (end != v && *end == '\0' && parsed > 0) {
        cap = parsed;
      }
    }
    const uint32_t out_cols = checked_u32(out_channels, "Convolution", out);
    const uint32_t rows = total / out_cols;
    const int64_t row_bytes =
        static_cast<int64_t>(kernel_products) * static_cast<int64_t>(out.itemsize());
    const uint32_t block_rows = static_cast<uint32_t>(
        std::min<int64_t>(rows, std::max<int64_t>(1, cap / row_bytes)));
    array patches(
        Shape{static_cast<int>(
            checked_u32(static_cast<size_t>(block_rows) * kernel_products, "Convolution", out))},
        out.dtype(),
        nullptr,
        {});
    patches.set_data(allocate_omarchy(patches.nbytes()));
    encoder.add_temporary(patches);
    auto gemm_kernel = select_float_kernel(
        out.dtype(),
        omarchy::ComputeKernel::MatmulF32,
        omarchy::ComputeKernel::MatmulF16,
        omarchy::ComputeKernel::MatmulBF16);
    uint32_t gemm_tile_n = 16u;
    uint32_t gemm_tile_m = 16u;
    // Flag-on (VS-3 residual): run the im2col GEMM on the direct Nt
    // kernel. When kernel_products is not a multiple of 8 (Parakeet
    // frontend 3x3, K=9), gather stays compact and a strided copy into a
    // zero-filled padded buffer adds the extra K columns as +0.0 terms —
    // the same contributions the unpadded GEMM never evaluates, so the
    // accumulator bits are unchanged except the one corner named for the
    // padded dw1d route above: an accumulation at exactly -0.0 flips to
    // +0.0 when a padded tap contributes +0.0.
    const auto& caps = encoder.device().capabilities();
    static const bool coopmat_disabled =
        omarchy::env_flag("MLX_OMARCHY_NO_COOPMAT");
    const Dtype im2col_dtype = out.dtype() == float16
        ? float16
        : out.dtype() == bfloat16 ? bfloat16 : float32;
    const bool im2col_direct =
        conv_direct_mm && caps.cooperative_matrix_f32_8 &&
        caps.subgroup_size == 32u && !coopmat_disabled &&
        out_cols >= 32u && (out_cols & 1u) == 0u &&
        (im2col_dtype == float32 ||
         (im2col_dtype == float16 && caps.cooperative_matrix_f16_8) ||
         (im2col_dtype == bfloat16 && caps.cooperative_matrix_bf16_8));
    const uint32_t k_eff = (kernel_products + 7u) / 8u * 8u;
    auto run_rows = [&](array* lhs_p, array* rhs_p, bool use_direct) {
      const auto base_params = params;
      for (uint32_t row_base = 0; row_base < rows; row_base += block_rows) {
        const uint32_t block = std::min(block_rows, rows - row_base);
        params = base_params;
        params.flags = (flip_ ? 1u : 0u) | 16u;
        params.in_strides[3] = row_base;
        params.count = block * kernel_products;
        std::array<omarchy::ComputeBinding, 4> gather_bindings{
            binding(x), binding(w), binding(x), binding(patches)};
        encoder.dispatch_compute(
            kernel,
            gather_bindings,
            params,
            omarchy::compute_dispatch_group_count(params.count));
        omarchy::ComputeParams gemm;
        gemm.count = block * out_cols;
        gemm.reduce_size = kernel_products;
        gemm.output_size = gemm.count;
        gemm.matrix_m = block;
        gemm.matrix_n = out_cols;
        gemm.matrix_k = kernel_products;
        gemm.flags = 1u;
        gemm.lhs_gap = kernel_products;
        gemm.rhs_gap = kernel_products;
        gemm.lhs_offset = 0;
        gemm.rhs_offset = base_params.rhs_offset;
        gemm.output_offset = base_params.output_offset + row_base * out_cols;
        gemm.lhs_size = params.count;
        gemm.rhs_size = checked_u32(w.size(), "Convolution", out);
        std::array<omarchy::ComputeBinding, 4> gemm_bindings{
            binding(patches), binding(w), binding(out), binding(out)};
        auto pick_kernel = gemm_kernel;
        uint32_t pick_tile_n = gemm_tile_n;
        uint32_t pick_tile_m = gemm_tile_m;
        // The padded path binds zero-based temporaries with k_eff gaps
        // (even by construction); only the output offset can be odd.
        const bool direct_aligned = rhs_p != nullptr
            ? (gemm.output_offset & 1u) == 0u
            : ((gemm.lhs_offset | gemm.rhs_offset | gemm.output_offset |
                gemm.lhs_gap | gemm.rhs_gap) &
               1u) == 0u;
        if (use_direct && block >= 32u && direct_aligned) {
          const omarchy::ComputeKernel direct_pick =
              im2col_dtype == float16
              ? omarchy::ComputeKernel::MatmulDirectF16Nt
              : im2col_dtype == bfloat16
                  ? omarchy::ComputeKernel::MatmulDirectBF16Nt
                  : omarchy::ComputeKernel::MatmulDirectF32Nt;
          const omarchy::DirectMatmulRoute route =
              omarchy::select_direct_matmul_route(
                  omarchy::kDirectMatmulRows,
                  caps.device_name,
                  im2col_dtype,
                  false,
                  true,
                  block,
                  out_cols,
                  {direct_pick, 64u});
          pick_kernel = route.kernel;
          pick_tile_n = route.tile_n;
          pick_tile_m = 64u;
          if (rhs_p != nullptr) {
            encoder.fill_buffer(
                binding(*lhs_p).buffer,
                0u,
                static_cast<uint64_t>(block) * k_eff * out.itemsize(),
                0);
            copy_gpu_inplace(
                patches,
                *lhs_p,
                Shape{static_cast<int>(block),
                      static_cast<int>(kernel_products)},
                Strides{static_cast<int64_t>(kernel_products), 1},
                Strides{static_cast<int64_t>(k_eff), 1},
                0,
                0,
                CopyType::General,
                out.primitive().stream());
            gemm.matrix_k = k_eff;
            gemm.reduce_size = k_eff;
            gemm.lhs_gap = k_eff;
            gemm.rhs_gap = k_eff;
            gemm.rhs_offset = 0;
            gemm.lhs_size = checked_u32(
                static_cast<uint64_t>(block) * k_eff, "Convolution", out);
            gemm.rhs_size = checked_u32(
                static_cast<uint64_t>(out_cols) * k_eff, "Convolution", out);
            gemm_bindings = std::array<omarchy::ComputeBinding, 4>{
                binding(*lhs_p),
                binding(*rhs_p),
                binding(out),
                binding(out)};
          }
        }
        encoder.dispatch_compute(
            pick_kernel,
            gemm_bindings,
            gemm,
            matrix_group_count(out_cols, pick_tile_n),
            matrix_group_count(block, pick_tile_m),
            1u);
      }
    };
    if (im2col_direct && k_eff != kernel_products) {
      array apad(
          Shape{static_cast<int>(block_rows), static_cast<int>(k_eff)},
          out.dtype(),
          nullptr,
          {});
      apad.set_data(allocate_omarchy(apad.nbytes()));
      encoder.add_temporary(apad);
      array wpad(
          Shape{static_cast<int>(out_cols), static_cast<int>(k_eff)},
          out.dtype(),
          nullptr,
          {});
      wpad.set_data(allocate_omarchy(wpad.nbytes()));
      encoder.add_temporary(wpad);
      encoder.fill_buffer(binding(wpad).buffer, 0u, wpad.nbytes(), 0);
      copy_gpu_inplace(
          w,
          wpad,
          Shape{static_cast<int>(out_cols),
                static_cast<int>(kernel_products)},
          Strides{static_cast<int64_t>(kernel_products), 1},
          Strides{static_cast<int64_t>(k_eff), 1},
          0,
          0,
          CopyType::General,
          out.primitive().stream());
      run_rows(&apad, &wpad, true);
    } else {
      run_rows(nullptr, nullptr, im2col_direct);
    }
    return;
  }
  uint32_t chunks = kernel_products == 0
      ? 1u
      : 1u + (kernel_products - 1u) / kConvChunkProducts;
  if (chunks == 1) {
    std::array<omarchy::ComputeBinding, 4> bindings{
        binding(x), binding(w), binding(x), binding(out)};
    encoder.dispatch_compute(
        kernel,
        bindings,
        params,
        omarchy::compute_dispatch_group_count(total));
    return;
  }

  constexpr uint32_t kConvScratchElements = 1u << 20;
  uint32_t output_tile = std::min(
      total, std::max(1u, kConvScratchElements / chunks));
  uint32_t scratch_elements = output_tile * chunks;
  uint32_t second_level_chunks =
      1u + (chunks - 1u) / kConvChunkProducts;
  uint32_t secondary_elements = chunks > kConvChunkProducts
      ? output_tile * second_level_chunks
      : 0u;
  array partials(
      Shape{static_cast<int>(scratch_elements + secondary_elements)},
      float32,
      nullptr,
      {});
  partials.set_data(allocate_omarchy(partials.nbytes()));
  encoder.add_temporary(partials);
  std::array<omarchy::ComputeBinding, 4> bindings{
      binding(x), binding(w), binding(partials), binding(out)};
  const auto base_params = params;
  for (uint32_t output_base = 0; output_base < total;) {
    uint32_t tile_count = std::min(output_tile, total - output_base);
    params = base_params;
    params.flags = (flip_ ? 1u : 0u) | 2u;
    params.in_strides[3] = output_base;
    params.beta = static_cast<float>(kConvChunkProducts);
    params.count = tile_count * chunks;
    encoder.dispatch_compute(
        kernel,
        bindings,
        params,
        omarchy::compute_dispatch_group_count(params.count));

    uint32_t source_chunks = chunks;
    uint32_t source_offset = 0;
    uint32_t destination_offset = scratch_elements;
    while (source_chunks > 1u) {
      uint32_t next_chunks =
          1u + (source_chunks - 1u) / kConvChunkProducts;
      params.flags = 4u | (next_chunks == 1u ? 8u : 0u);
      params.lhs_size = source_chunks;
      params.rhs_size = source_offset;
      params.output_size = destination_offset;
      params.matrix_m = tile_count;
      params.count = tile_count * next_chunks;
      encoder.dispatch_compute(
          kernel,
          bindings,
          params,
          omarchy::compute_dispatch_group_count(params.count));
      source_chunks = next_chunks;
      std::swap(source_offset, destination_offset);
    }
    output_base += tile_count;
  }
}
// The GLSL built-in sin/cos/tan keep upstream-grade accuracy only for
// arguments the driver's range reduction survives. Measured on the M1
// Honeykrisp (scalar sweep, 2026-09-02): built-in error 2.8e-5 at 1e3,
// 4.5e-4 at 12345, 4.8e-3 at 123457, then 1e-2 and worse toward 1e6
// and total collapse from there; llvmpipe stays accurate far higher,
// but the limit is one device-independent contract. Since OpCost's
// 6cbf55d8f the eager Sin/Cos/Tan paths and every fused path that
// evaluates trig reduce arguments in-shader (shaders/omarchy_trig.h,
// Cody-Waite with C1 = 6.28125): accurate vs float64 to
// kTrigArgumentLimit and NaN above it, so the constant is now the
// reduction's proven envelope - k * C1 is exact in float32 for every
// |k| <= 83468, i.e. every argument up to 524447, rounded down to 5e5
// with margin - not the raw built-in's. fast::RoPE still refuses at
// this bound on the host (a one-time check of the offset/freqs
// factors, no per-call readback) because its fused kernels compute
// theta from positions and would rather error loudly than hand a
// magnitude above the envelope to the reduction. The previous
// trig_argument_gate (a full GPU sync + host read per sin/cos call,
// removed by 6cbf55d8f) stayed dead until this change deleted it; its
// accuracy history lives in the git history of the retired defect ledger.
constexpr float kTrigArgumentLimit = 5.0e5f;

void Cos::eval_gpu(const std::vector<array>& inputs, array& out) {
  if (out.dtype() == complex64) {
    // Upstream std::cos(complex) goes through glibc ccosf, which is
    // (cos a cosh b, -sin a sinh b) for normal-range inputs. The
    // complex shader mirrors that formula and takes the same shared
    // omarchy_trig_* reduction for its real-part sin/cos, so the
    // accuracy contract is identical to the float path.
    dispatch_complex(
        name(), ComplexCos, inputs, out, out.primitive().stream());
    return;
  }
  // The in-shader Cody-Waite reduction handles large arguments
  // (see the Sin::eval_gpu comment).
  dispatch_elementwise(
      name(), CosOperation, inputs, out, out.primitive().stream());
}
void Cosh::eval_gpu(const std::vector<array>& inputs, array& out) {
  if (out.dtype() == complex64) {
    dispatch_complex(
        name(), ComplexCosh, inputs, out, out.primitive().stream());
    return;
  }
  dispatch_elementwise(
      name(), CoshOperation, inputs, out, out.primitive().stream());
}
void Divide::eval_gpu(const std::vector<array>& inputs, array& out) {
  if (out.dtype() == complex64) {
    dispatch_complex(
        name(), ComplexDivide, inputs, out, out.primitive().stream());
    return;
  }
  dispatch_elementwise(
      name(), DivideOperation, inputs, out, out.primitive().stream());
}
// Upstream floor_divide emits FloorDivide for every dtype that is not
// complex. Integer and bool: Python semantics, the quotient rounds toward
// minus infinity and a zero divisor gives 0 like the CPU reference.
// Float: floor(divide(a, b)) with the quotient rounded to the storage
// type first, so f16 and bf16 match the CPU and Metal rounding. f16 runs
// as a Divide into an f16 temporary and then a Floor, so the rounding
// happens in the f16 storage buffer rather than inside one kernel.
void FloorDivide::eval_gpu(const std::vector<array>& inputs, array& out) {
  if (is_int_elementwise_dtype(out.dtype()) || out.dtype() == bool_) {
    dispatch_int_elementwise(name(), IntFloorDivideOperation, inputs, out);
    return;
  }
  if (out.dtype() == float16) {
    const Stream& s = out.primitive().stream();
    array quotient(out.shape(), float16, nullptr, {});
    dispatch_elementwise(name(), DivideOperation, inputs, quotient, s);
    dispatch_elementwise(name(), FloorOperation, {quotient}, out, s);
    omarchy::get_command_encoder(s).add_temporary(quotient);
    return;
  }
  dispatch_elementwise(
      name(), FloorDivideFloatOperation, inputs, out, out.primitive().stream());
}
// DivMod produces the Python floor-division quotient and remainder as
// two same-shaped outputs (upstream DivMod: integral_op applies the
// floor fixup to the truncating quotient, float_op pairs floor(x/y)
// with the adjusted fmod). One kernel dispatch per output; the
// per-element index mapping is 1:1, so a donated input buffer stays
// safe to read and write within one invocation.
void DivMod::eval_gpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  const array& in_lhs = inputs.at(0);
  const array& in_rhs = inputs.at(1);
  array& quotient = outputs.at(0);
  array& remainder = outputs.at(1);
  auto& encoder = omarchy::get_command_encoder(quotient.primitive().stream());
  std::optional<array> lhs_temp;
  std::optional<array> rhs_temp;
  const array& lhs = ensure_dense(
      in_lhs,
      in_lhs.flags().contiguous,
      lhs_temp,
      encoder,
      quotient.primitive().stream());
  const array& rhs = ensure_dense(
      in_rhs,
      in_rhs.flags().contiguous,
      rhs_temp,
      encoder,
      quotient.primitive().stream());
  auto is_int_dtype = is_int_elementwise_dtype;
  if (is_int_dtype(lhs.dtype()) && is_int_dtype(rhs.dtype()) &&
      is_int_dtype(quotient.dtype()) && is_int_dtype(remainder.dtype())) {
    auto binary_type = omp_binary_op_type(lhs, rhs);
    if (lhs.data_size() != lhs.size() || rhs.data_size() != rhs.size()) {
      binary_type = BinaryOpType::General;
    }
    set_binary_op_output_data(lhs, rhs, quotient, binary_type, allocate_omarchy);
    set_binary_op_output_data(
        lhs, rhs, remainder, binary_type, allocate_omarchy);
    if (quotient.size() == 0) {
      return;
    }
    dispatch_int_elementwise_to(
        "DivMod", IntDivModQuotientOperation, lhs, rhs, quotient);
    dispatch_int_elementwise_to(
        "DivMod", IntModuloOperation, lhs, rhs, remainder);
    return;
  }
  require_float_dtype("DivMod", lhs, quotient, encoder);
  require_float_dtype("DivMod", rhs, quotient, encoder);
  bool general_broadcast =
      !is_trailing_broadcast(lhs, quotient) ||
      !is_trailing_broadcast(rhs, quotient);
  auto binary_type = omp_binary_op_type(lhs, rhs);
  if (lhs.data_size() != lhs.size() || rhs.data_size() != rhs.size()) {
    binary_type = BinaryOpType::General;
  }
  set_binary_op_output_data(lhs, rhs, quotient, binary_type, allocate_omarchy);
  set_binary_op_output_data(
      lhs, rhs, remainder, binary_type, allocate_omarchy);
  if (quotient.size() == 0) {
    return;
  }
  dispatch_float_elementwise_to(
      "DivMod",
      DivQuotientFloatOperation,
      lhs,
      rhs,
      quotient,
      general_broadcast,
      encoder);
  dispatch_float_elementwise_to(
      "DivMod",
      RemainderFloatOperation,
      lhs,
      rhs,
      remainder,
      general_broadcast,
      encoder);
}
void Equal::eval_gpu(const std::vector<array>& inputs, array& out) {
  // equal_nan_ lives on the Equal primitive; ops.cpp sets it from
  // mx.array_equal(..., equal_nan=True) and mx.allclose(..., equal_nan=True),
  // and clears it whenever the dtype is not inexact. The kernel honors
  // params.flags bit 0 in compare.comp.
  dispatch_comparison(name(), CompareEqual, inputs, out, equal_nan_ ? 1u : 0u);
}
OMARCHY_UNARY(Erf, ErfOperation)
OMARCHY_UNARY(ErfInv, ErfInvOperation)
// complex64 exp matches std::exp(complex<float>) / glibc cexpf:
// exp(a)*(cos b, sin b); the unary dispatch aliases rhs to lhs so
// the existing complex elementwise transport carries it without a
// new shader variant. The float/int/bool paths keep the standard
// elementwise dispatch the macro would have produced.
void Exp::eval_gpu(const std::vector<array>& inputs, array& out) {
  if (out.dtype() == complex64) {
    dispatch_complex(
        name(), ComplexExp, inputs, out, out.primitive().stream());
    return;
  }
  dispatch_elementwise(
      name(), ExpOperation, inputs, out, out.primitive().stream());
}
OMARCHY_UNARY(Expm1, Expm1Operation)
namespace {

// Wave 8 FFT, extended to general lengths. The FftF32 kernel runs a radix-2
// Cooley-Tukey decimation-in-time pass over shared memory: one workgroup
// computes one 1-D transform of a power-of-two length up to 2048 (16 KiB of
// shared state, the Vulkan minimum guarantee). Longer and non-power-of-two
// lengths decompose at the C++ level:
//   - a composite n factors into stages of the radix-2 pass, Cooley-Tukey
//     style (strided pass, twiddle multiply, recurse), which lifts the old
//     shared-memory cap without any larger footprint; and
//   - a length with no divisor in 2..2048 (a prime, in practice) embeds in a
//     power-of-two circular convolution, Bluestein's chirp-z transform,
//     built from the same radix-2 pass plus elementwise stage kernels.
// Pass flags mirror what the CPU primitive does per call
// (mlx/backend/cpu/fft.cpp): every inverse pass divides by its own axis
// length, so a multi-axis inverse accumulates 1/(n0*n1*...) exactly like the
// upstream scale = 1/nelem.
constexpr uint32_t kFftFlagInverse = 1u;
constexpr uint32_t kFftFlagInputReal = 2u;
constexpr uint32_t kFftFlagInputHalf = 4u;
constexpr uint32_t kFftFlagOutputHalf = 8u;
// Longest single radix-2 pass: bounded by the 16 KiB shared-memory floor,
// not by workgroup size (the kernel strides threads over any length).
constexpr uint32_t kFftMaxDirectLength = 2048;
// Longest Bluestein length: the chirp reduces k*k mod 2n in u32, which
// stays exact only while k < 65536, i.e. while the padded convolution
// length next_pow2(2n-1) stays at or under 65536.
constexpr uint32_t kFftMaxBluesteinLength = 32768;
// Longest decomposed length: Cooley-Tukey twiddle phases are products
// m0*T < n, which must stay exactly representable in float32.
constexpr uint64_t kFftMaxTotalLength = 1ull << 24;

// (sample stride, transform count) of one axis pass over a dense
// row-major buffer of the given shape.
std::pair<uint32_t, uint32_t> fft_pass_geometry(
    const Shape& shape,
    int axis,
    uint32_t length,
    const std::string& name,
    array& out) {
  uint64_t total = 1;
  uint64_t stride = 1;
  for (int i = static_cast<int>(shape.size()) - 1; i >= 0; --i) {
    total *= shape[i];
    if (i > axis) {
      stride *= shape[i];
    }
  }
  uint64_t count = total / length;
  if (stride > 0xffffffffull || count > 0xffffffffull) {
    omarchy::unsupported(name + " transform geometry", out);
  }
  return {static_cast<uint32_t>(stride), static_cast<uint32_t>(count)};
}

// Fresh dense row-major buffer for intermediate spectra.
array make_fft_temp(Shape shape, Dtype dtype, const Stream& s) {
  auto& encoder = omarchy::get_command_encoder(s);
  Strides strides(shape.size(), 1);
  for (int axis = static_cast<int>(shape.size()) - 2; axis >= 0; --axis) {
    strides[axis] = strides[axis + 1] * shape[axis + 1];
  }
  array temp(std::move(shape), dtype, nullptr, {});
  array::Flags flags;
  flags.contiguous = true;
  flags.row_contiguous = true;
  auto max_dim = std::max_element(temp.shape().begin(), temp.shape().end());
  flags.col_contiguous = temp.size() <= 1 || temp.size() == *max_dim;
  temp.set_data(
      omarchy::allocator().malloc(temp.nbytes()),
      temp.size(),
      strides,
      flags,
      0);
  encoder.add_temporary(temp);
  return temp;
}

// Dense row-major copy of a float32 FFT input (sliced or transposed
// views). complex64 views keep their named error: the strided copy engine
// has no complex64 path.
array make_fft_input_dense(
    const array& src,
    const std::string& name,
    array& out,
    const Stream& s) {
  auto& encoder = omarchy::get_command_encoder(s);
  Shape shape = src.shape();
  Strides strides(shape.size(), 1);
  for (int axis = static_cast<int>(shape.size()) - 2; axis >= 0; --axis) {
    strides[axis] = strides[axis + 1] * shape[axis + 1];
  }
  array dense(shape, src.dtype(), nullptr, {});
  array::Flags flags;
  flags.contiguous = true;
  flags.row_contiguous = true;
  auto max_dim = std::max_element(shape.begin(), shape.end());
  flags.col_contiguous = dense.size() <= 1 || dense.size() == *max_dim;
  dense.set_data(
      omarchy::allocator().malloc(dense.nbytes()),
      dense.size(),
      strides,
      flags,
      0);
  copy_gpu_inplace(
      src,
      dense,
      shape,
      src.strides(),
      strides,
      /*i_offset=*/0,
      /*o_offset=*/0,
      CopyType::General,
      s);
  encoder.add_temporary(dense);
  return dense;
}

// One radix-2 pass: transform_count workgroups, each transforming
// `length` samples spaced `stride` elements apart inside a dense buffer.
void dispatch_fft_pass(
    const array& src,
    array& dst,
    uint32_t length,
    uint32_t stride,
    uint32_t transform_count,
    uint32_t flags,
    const std::string& name,
    array& out,
    const Stream& s) {
  auto& encoder = omarchy::get_command_encoder(s);
  omarchy::ComputeParams params;
  params.count = transform_count;
  params.operation = flags;
  params.lhs_size = length;
  params.rhs_size = stride;
  params.lhs_offset = checked_item_offset(src, 0, name, out);
  params.output_offset = checked_item_offset(dst, 0, name, out);
  uint32_t group_x =
      std::min<uint32_t>(transform_count, omarchy::kMaxComputeGroupCountX);
  uint32_t remaining = (transform_count + group_x - 1) / group_x;
  uint32_t group_y =
      std::min<uint32_t>(remaining, omarchy::kMaxComputeGroupCountX);
  uint32_t group_z = (remaining + group_y - 1) / group_y;
  if (group_z > omarchy::kMaxComputeGroupCountX) {
    omarchy::unsupported(name + " transform count", out);
  }
  std::array<omarchy::ComputeBinding, 4> bindings{
      binding(src),
      omarchy::ComputeBinding{},
      binding(dst),
      omarchy::ComputeBinding{}};
  encoder.dispatch_compute(
      omarchy::ComputeKernel::FftF32,
      bindings,
      params,
      group_x,
      group_y,
      group_z);
}

struct FftStage {
  enum class Kind : uint8_t {
    Pass,     // radix-2 pass of `length` points on samples spaced
              // axis_stride * stride_mul apart
    Twiddle,  // pointwise w_n^(m0*T) multiply for the split n = (above)*inner
    Bluestein,// whole-length chirp-z convolution for a prime-class length
    Permute   // undo the level's factor transpose: slot j1 + inner*k0 holds
              // the bin for k0 + (length/inner)*j1
  };
  Kind kind;
  uint32_t length;     // Pass/Bluestein/Permute: transform length; Twiddle: n
  uint32_t inner;      // Twiddle/Permute: inner extent M of the split
  uint32_t stride_mul; // Pass/Twiddle/Permute: multiplier on the axis stride
};

// Modes of the fft_stage_f32 elementwise kernel (reduce_size push constant).
constexpr uint32_t kFftStageTwiddle = 0;
constexpr uint32_t kFftStageBluesteinA = 1;
constexpr uint32_t kFftStageBluesteinB = 2;
constexpr uint32_t kFftStageMultiply = 3;
constexpr uint32_t kFftStageBluesteinY = 4;
constexpr uint32_t kFftStagePermute = 5;
constexpr uint32_t kFftStageRealEdge = 6;
// Append the stage list for one n-point transform whose samples sit at
// axis_stride * stride_mul apart. Refuses by name any length the two
// mechanisms cannot carry.
void plan_fft_stages(
    uint64_t n,
    uint32_t stride_mul,
    std::vector<FftStage>& stages,
    const std::string& name,
    array& out) {
  if (n <= kFftMaxDirectLength && (n & (n - 1)) == 0) {
    stages.push_back(
        {FftStage::Kind::Pass,
         static_cast<uint32_t>(n),
         0,
         stride_mul});
    return;
  }
  // Largest factor that splits n into two strictly smaller transforms.
  uint64_t factor = 0;
  uint64_t limit = std::min<uint64_t>(kFftMaxDirectLength, n / 2);
  for (uint64_t d = limit; d >= 2; --d) {
    if (n % d == 0) {
      factor = d;
      break;
    }
  }
  if (factor != 0) {
    uint64_t rest = n / factor;
    // Outer factor first: transform along it, twiddle, then the rest.
    // The twiddle addresses this level's transform-local elements, whose
    // dense spacing carries this level's stride multiplier. The level
    // leaves its output transposed (slot j1 + rest*k0 holds the bin for
    // k0 + factor*j1), so it ends with its own permute stage.
    plan_fft_stages(factor, stride_mul * rest, stages, name, out);
    stages.push_back(
        {FftStage::Kind::Twiddle,
         static_cast<uint32_t>(n),
         static_cast<uint32_t>(rest),
         stride_mul});
    plan_fft_stages(rest, stride_mul, stages, name, out);
    stages.push_back(
        {FftStage::Kind::Permute,
         static_cast<uint32_t>(n),
         static_cast<uint32_t>(rest),
         stride_mul});
    return;
  }
  if (n <= kFftMaxBluesteinLength) {
    stages.push_back(
        {FftStage::Kind::Bluestein,
         static_cast<uint32_t>(n),
         0,
         stride_mul});
    return;
  }
  omarchy::unsupported(
      name + " transform length " + std::to_string(n) +
          " (composite lengths to 2^24 decompose into radix-2 passes;"
          " prime-class lengths to 32768 embed in a Bluestein chirp-z"
          " convolution; this length has neither a divisor in 2..2048 nor"
          " Bluestein chirp headroom)",
      out);
}

std::vector<FftStage> plan_fft_axis(uint64_t n, const std::string& name, array& out) {
  std::vector<FftStage> stages;
  if (n == 0) {
    return stages;
  }
  if (n > kFftMaxTotalLength) {
    omarchy::unsupported(
        name + " transform length " + std::to_string(n) +
            " (decomposed Cooley-Tukey twiddle phases need lengths of at"
            " most 2^24 to stay exact in float32)",
        out);
  }
  plan_fft_stages(n, 1, stages, name, out);
  return stages;
}

// One elementwise fft_stage_f32 dispatch: one thread per element. The
// shader grid-strides over params.count, so one x dimension capped at
// the guaranteed group limit covers any element count (n = 2^24 needs
// 65,536 workgroups of 256, one past that limit).
void dispatch_fft_stage(
    const array& src,
    array& dst,
    uint64_t elements,
    uint32_t mode,
    uint32_t flags,
    uint32_t n,
    uint32_t aux,
    uint32_t stride,
    const std::string& name,
    array& out,
    const Stream& s) {
  auto& encoder = omarchy::get_command_encoder(s);
  omarchy::ComputeParams params;
  params.count = checked_u32(elements, name, out);
  params.operation = flags;
  params.lhs_size = n;
  params.rhs_size = stride;
  params.reduce_size = mode;
  params.output_size = aux;
  params.lhs_offset = checked_item_offset(src, 0, name, out);
  params.output_offset = checked_item_offset(dst, 0, name, out);
  std::array<omarchy::ComputeBinding, 4> bindings{
      binding(src),
      omarchy::ComputeBinding{},
      binding(dst),
      omarchy::ComputeBinding{}};
  encoder.dispatch_compute(
      omarchy::ComputeKernel::FftStageF32,
      bindings,
      params,
      omarchy::compute_dispatch_group_count(params.count),
      1u,
      1u);
}

// Bluestein chirp-z: embeds the n-point transform in a circular
// convolution of power-of-two length m = next_pow2(2n-1) built from the
// radix-2 pass. X = w * IDFT(DFT(a) * DFT(b)) with a = x*w and b the
// conjugate chirp; the epilogue applies w and the direction scale. The
// convolution buffers are packed, one m-row per transform.
void run_fft_bluestein(
    const array& src,
    array& dst,
    uint32_t n,
    uint32_t stride,
    uint32_t base_flags,
    uint32_t first_extra,
    uint32_t last_extra,
    uint64_t full_elements,
    const std::string& name,
    array& out,
    const Stream& s) {
  uint64_t transforms = full_elements / n;
  uint64_t m = 1;
  while (m < 2 * uint64_t(n) - 1) {
    m <<= 1;
  }
  uint64_t conv_elements = transforms * m;
  // Shape is int-backed, so refuse batches whose padding outgrows it.
  if (conv_elements > 0x7ffffffull) {
    omarchy::unsupported(name + " Bluestein batch", out);
  }
  Shape conv_shape{static_cast<int>(conv_elements)};
  std::vector<FftStage> conv_plan;
  plan_fft_stages(m, 1, conv_plan, name, out);

  array chirped = make_fft_temp(conv_shape, complex64, s);
  array chirp_kernel = make_fft_temp(conv_shape, complex64, s);
  array spectrum = make_fft_temp(conv_shape, complex64, s);
  array conv = make_fft_temp(conv_shape, complex64, s);

  // One full m-point pipeline (pass/twiddle stages on a packed buffer,
  // axis stride 1) from `from` into `to` under `flags`.
  auto run_conv_pipeline = [&](const array& from, array& to, uint32_t flags) {
    const array* cur = &from;
    std::optional<array> ping;
    for (size_t i = 0; i < conv_plan.size(); ++i) {
      const FftStage& stage = conv_plan[i];
      bool last = i + 1 == conv_plan.size();
      array* target;
      if (last) {
        target = &to;
      } else {
        if (!ping) {
          ping = make_fft_temp(conv_shape, complex64, s);
        }
        target = &*ping;
      }
      if (stage.kind == FftStage::Kind::Pass) {
        dispatch_fft_pass(
            *cur,
            *target,
            stage.length,
            stage.stride_mul,
            checked_u32(conv_elements / stage.length, name, out),
            flags,
            name,
            out,
            s);
      } else if (stage.kind == FftStage::Kind::Twiddle) {
        dispatch_fft_stage(
            *cur,
            *target,
            conv_elements,
            kFftStageTwiddle,
            flags,
            stage.length,
            stage.inner,
            stage.stride_mul,
            name,
            out,
            s);
      } else {
        dispatch_fft_stage(
            *cur,
            *target,
            conv_elements,
            kFftStagePermute,
            flags,
            stage.length,
            stage.inner,
            stage.stride_mul,
            name,
            out,
            s);
      }
      cur = target;
    }
  };

  dispatch_fft_stage(
      src,
      chirped,
      conv_elements,
      kFftStageBluesteinA,
      base_flags | first_extra,
      n,
      static_cast<uint32_t>(m),
      stride,
      name,
      out,
      s);
  dispatch_fft_stage(
      chirped,
      chirp_kernel,
      conv_elements,
      kFftStageBluesteinB,
      base_flags,
      n,
      static_cast<uint32_t>(m),
      stride,
      name,
      out,
      s);
  run_conv_pipeline(chirped, spectrum, base_flags);
  run_conv_pipeline(chirp_kernel, chirped, base_flags);
  // Multiply the spectra in place (per-element read-then-write): the
  // product lands in `chirped`.
  dispatch_fft_stage(
      spectrum,
      chirped,
      conv_elements,
      kFftStageMultiply,
      base_flags,
      n,
      static_cast<uint32_t>(m),
      stride,
      name,
      out,
      s);
  // Inverse of the transform direction: flip the direction/scale bit.
  // Forward pipelines need the scaled inverse pass (total 1/m); inverse
  // pipelines need the unscaled forward pass, with the m/n folding left
  // for the epilogue.
  run_conv_pipeline(chirped, conv, base_flags ^ kFftFlagInverse);
  dispatch_fft_stage(
      conv,
      dst,
      transforms * n,
      kFftStageBluesteinY,
      base_flags | last_extra,
      n,
      static_cast<uint32_t>(m),
      stride,
      name,
      out,
      s);
}

// Run one planned axis pipeline from src into dst. first_extra flags the
// pipeline's first dispatch (a real or half-spectrum input side), last_extra
// its last (a packed half-spectrum output side). full_elements is the dense
// geometry the stages address; scratch ping buffers take scratch_shape.
void run_fft_axis(
    const array& src,
    array& dst,
    const std::vector<FftStage>& stages,
    uint32_t n,
    uint32_t stride,
    uint32_t base_flags,
    uint32_t first_extra,
    uint32_t last_extra,
    uint64_t full_elements,
    const Shape& scratch_shape,
    const std::string& name,
    array& out,
    const Stream& s) {
  const array* cur = &src;
  std::optional<array> ping[2];
  for (size_t i = 0; i < stages.size(); ++i) {
    const FftStage& stage = stages[i];
    bool first = i == 0;
    bool last = i + 1 == stages.size();
    array* target;
    if (last) {
      target = &dst;
    } else {
      auto& slot = ping[i % 2];
      if (!slot) {
        slot = make_fft_temp(scratch_shape, complex64, s);
      }
      target = &*slot;
    }
    switch (stage.kind) {
      case FftStage::Kind::Pass: {
        uint32_t flags = base_flags;
        if (first) {
          flags |= first_extra;
        }
        if (last) {
          flags |= last_extra;
        }
        // Transforms tile the buffer exactly once (the pass kernel's base
        // formula interleaves them across the sample spacing), so the
        // count is elements over transform length regardless of stride.
        uint64_t count = full_elements / stage.length;
        dispatch_fft_pass(
            *cur,
            *target,
            stage.length,
            stride * stage.stride_mul,
            checked_u32(count, name, out),
            flags,
            name,
            out,
            s);
        break;
      }
      case FftStage::Kind::Twiddle:
        dispatch_fft_stage(
            *cur,
            *target,
            full_elements,
            kFftStageTwiddle,
            base_flags,
            stage.length,
            stage.inner,
            stride * stage.stride_mul,
            name,
            out,
            s);
        break;
      case FftStage::Kind::Bluestein:
        run_fft_bluestein(
            *cur,
            *target,
            stage.length,
            stride * stage.stride_mul,
            base_flags,
            first ? first_extra : 0u,
            last ? last_extra : 0u,
            full_elements,
            name,
            out,
            s);
        break;
      case FftStage::Kind::Permute: {
        uint32_t flags = base_flags;
        if (last) {
          flags |= last_extra;
        }
        // A packed half-spectrum destination gathers only bins 0..n/2
        // per transform; otherwise every element moves exactly once.
        uint64_t elements = full_elements;
        if (last && (last_extra & kFftFlagOutputHalf) != 0u) {
          elements = full_elements / stage.length * (stage.length / 2u + 1u);
        }
        dispatch_fft_stage(
            *cur,
            *target,
            elements,
            kFftStagePermute,
            flags,
            stage.length,
            stage.inner,
            stride * stage.stride_mul,
            name,
            out,
            s);
        break;
      }
    }
    cur = target;
  }
}

} // namespace

void FFT::eval_gpu(const std::vector<array>& inputs, array& out) {
  const array& in = inputs.at(0);
  const std::string tag = name();
  Stream s = out.primitive().stream();

  // The op layer (mlx/fft.cpp fft_impl) builds exactly three dtype
  // combinations; anything else keeps the named error.
  Dtype in_type = real_ && !inverse_ ? float32 : complex64;
  Dtype out_type = real_ && inverse_ ? float32 : complex64;
  if (in.dtype() != in_type || out.dtype() != out_type) {
    omarchy::unsupported(tag + " dtype combination", out);
  }

  checked_u32(in.size(), tag, out);
  checked_u32(out.size(), tag, out);

  int rank = in.ndim();
  for (size_t axis : axes_) {
    if (static_cast<int>(axis) >= rank) {
      omarchy::unsupported(tag + " axis out of range", out);
    }
  }

  // Transform length per axis. For the real variants the trailing axis of
  // the axes list is special: rfft reads n samples and writes n/2+1 bins,
  // irfft reads n/2+1 bins and writes n samples. The other axes carry the
  // same length on both sides (the op layer guarantees it; the checks
  // keep a caller bug from turning into silent garbage).
  std::vector<uint32_t> lengths;
  lengths.reserve(axes_.size());
  for (size_t i = 0; i < axes_.size(); ++i) {
    size_t axis = axes_[i];
    bool real_axis = real_ && i + 1 == axes_.size();
    if (!real_axis) {
      if (in.shape(axis) != out.shape(axis)) {
        omarchy::unsupported(tag + " shape mismatch", out);
      }
      lengths.push_back(static_cast<uint32_t>(in.shape(axis)));
    } else if (!inverse_) {
      lengths.push_back(static_cast<uint32_t>(in.shape(axis)));
      if (out.shape(axis) != lengths.back() / 2 + 1) {
        omarchy::unsupported(tag + " rfft output shape", out);
      }
    } else {
      lengths.push_back(static_cast<uint32_t>(out.shape(axis)));
      if (in.shape(axis) != lengths.back() / 2 + 1) {
        omarchy::unsupported(tag + " irfft input shape", out);
      }
    }
  }
  // Plan every axis before touching memory: a length class this backend
  // refuses must fail here, by name, before any allocation.
  std::vector<std::vector<FftStage>> plans;
  plans.reserve(lengths.size());
  for (uint32_t length : lengths) {
    plans.push_back(plan_fft_axis(length, tag, out));
  }

  out.set_data(allocate_omarchy(out.nbytes()));
  if (out.size() == 0) {
    return;
  }

  // The kernels address dense row-major buffers. Sliced or transposed
  // inputs of either dtype materialize through the strided copy
  // engine, which now carries complex64 (Complex64Transport).
  const array* src = &in;
  std::optional<array> dense_input;
  if (!(in.flags().row_contiguous && in.data_size() == in.size())) {
    dense_input = make_fft_input_dense(in, tag, out, s);
    src = &*dense_input;
  }

  if (!real_) {
    // Complex-to-complex: one planned pipeline per axis, with the last
    // pipeline landing in the output.
    const array* cur = src;
    std::optional<array> temps[2];
    for (size_t i = 0; i < axes_.size(); ++i) {
      size_t axis = axes_[i];
      auto [stride, count] =
          fft_pass_geometry(in.shape(), axis, lengths[i], tag, out);
      (void)count;
      array* dst;
      if (i + 1 == axes_.size()) {
        dst = &out;
      } else {
        auto& slot = temps[i % 2];
        if (!slot) {
          slot = make_fft_temp(Shape(in.shape()), complex64, s);
        }
        dst = &*slot;
      }
      run_fft_axis(
          *cur,
          *dst,
          plans[i],
          lengths[i],
          stride,
          inverse_ ? kFftFlagInverse : 0u,
          0,
          0,
          in.size(),
          Shape(in.shape()),
          tag,
          out,
          s);
      cur = dst;
    }
  } else if (!inverse_) {
    // Real-to-complex: promote-and-forward on the real axis (kept to
    // bins 0..n/2), then forward pipelines over the remaining axes of
    // the half-spectrum. A single radix-2 pass carries the real-promote
    // and packed-half store in-flight; a multi-stage pipeline promotes
    // up front with an edge kernel, runs plain complex, and truncates
    // with a second edge kernel, because the packed half-spectrum only
    // aligns with the pass layout for a natural-ordered single pass.
    size_t real_axis = axes_.back();
    auto [real_stride, _] = fft_pass_geometry(
        in.shape(), real_axis, lengths.back(), tag, out);
    const std::vector<FftStage>& real_plan = plans.back();
    bool single_pass_real = real_plan.size() == 1 &&
        real_plan.front().kind == FftStage::Kind::Pass;
    array real_owned = make_fft_temp(Shape(out.shape()), complex64, s);
    array& real_dst = axes_.size() == 1 ? out : real_owned;
    if (single_pass_real) {
      run_fft_axis(
          *src,
          real_dst,
          real_plan,
          lengths.back(),
          real_stride,
          0,
          kFftFlagInputReal,
          kFftFlagOutputHalf,
          in.size(),
          Shape(in.shape()),
          tag,
          out,
          s);
    } else {
      array promoted = make_fft_temp(Shape(in.shape()), complex64, s);
      dispatch_fft_stage(
          *src,
          promoted,
          in.size(),
          kFftStageRealEdge,
          kFftFlagInputReal,
          lengths.back(),
          0,
          real_stride,
          tag,
          out,
          s);
      array real_full = make_fft_temp(Shape(in.shape()), complex64, s);
      run_fft_axis(
          promoted,
          real_full,
          real_plan,
          lengths.back(),
          real_stride,
          0,
          0,
          0,
          in.size(),
          Shape(in.shape()),
          tag,
          out,
          s);
      dispatch_fft_stage(
          real_full,
          real_dst,
          out.size(),
          kFftStageRealEdge,
          0,
          lengths.back(),
          0,
          real_stride,
          tag,
          out,
          s);
    }
    const array* cur = &real_dst;
    if (axes_.size() > 1) {
      std::optional<array> temps[2];
      for (size_t i = 0; i + 1 < axes_.size(); ++i) {
        size_t axis = axes_[i];
        auto [stride, count] =
            fft_pass_geometry(out.shape(), axis, lengths[i], tag, out);
        (void)count;
        array* dst;
        bool final_axis = i + 2 == axes_.size();
        if (final_axis) {
          dst = &out;
        } else {
          auto& slot = temps[i % 2];
          if (!slot) {
            slot = make_fft_temp(Shape(out.shape()), complex64, s);
          }
          dst = &*slot;
        }
        run_fft_axis(
            *cur,
            *dst,
            plans[i],
            lengths[i],
            stride,
            0,
            0,
            0,
            out.size(),
            Shape(out.shape()),
            tag,
            out,
            s);
        cur = dst;
      }
    }
  } else {
    // Complex-to-real: inverse pipelines on the non-real axes over the
    // half-spectrum shape, then the real-axis pipeline synthesizes the
    // full Hermitian spectrum (INPUT_HALF) and inverts it; the real
    // part of the result is extracted to the float32 output.
    const array* cur = src;
    std::optional<array> temps[2];
    for (size_t i = 0; i + 1 < axes_.size(); ++i) {
      size_t axis = axes_[i];
      auto [stride, count] =
          fft_pass_geometry(in.shape(), axis, lengths[i], tag, out);
      (void)count;
      auto& slot = temps[i % 2];
      if (!slot) {
        slot = make_fft_temp(Shape(in.shape()), complex64, s);
      }
      run_fft_axis(
          *cur,
          *slot,
          plans[i],
          lengths[i],
          stride,
          kFftFlagInverse,
          0,
          0,
          in.size(),
          Shape(in.shape()),
          tag,
          out,
          s);
      cur = &*slot;
    }
    size_t real_axis = axes_.back();
    auto [real_stride, _] =
        fft_pass_geometry(out.shape(), real_axis, lengths.back(), tag, out);
    array full = make_fft_temp(Shape(out.shape()), complex64, s);
    const std::vector<FftStage>& real_plan = plans.back();
    if (real_plan.size() == 1 && real_plan.front().kind == FftStage::Kind::Pass) {
      // Single radix-2 pass: the packed half-spectrum input synthesizes
      // to the full Hermitian spectrum in-flight at load.
      run_fft_axis(
          *cur,
          full,
          real_plan,
          lengths.back(),
          real_stride,
          kFftFlagInverse,
          kFftFlagInputHalf,
          0,
          out.size(),
          Shape(out.shape()),
          tag,
          out,
          s);
    } else {
      // Multi-stage pipeline: expand the packed half spectrum to the
      // full Hermitian spectrum with an edge kernel, then run plain
      // complex. The edge kernel writes every full slot exactly once.
      array herm = make_fft_temp(Shape(out.shape()), complex64, s);
      dispatch_fft_stage(
          *cur,
          herm,
          out.size(),
          kFftStageRealEdge,
          kFftFlagInputHalf,
          lengths.back(),
          0,
          real_stride,
          tag,
          out,
          s);
      run_fft_axis(
          herm,
          full,
          real_plan,
          lengths.back(),
          real_stride,
          kFftFlagInverse,
          0,
          0,
          out.size(),
          Shape(out.shape()),
          tag,
          out,
          s);
    }
    omarchy::ComputeParams extract_params;
    extract_params.count = checked_u32(out.size(), tag, out);
    extract_params.lhs_offset = checked_item_offset(full, 0, tag, out);
    extract_params.output_offset = checked_item_offset(out, 0, tag, out);
    std::array<omarchy::ComputeBinding, 4> extract_bindings{
        binding(full),
        omarchy::ComputeBinding{},
        binding(out),
        omarchy::ComputeBinding{}};
    auto& encoder = omarchy::get_command_encoder(s);
    encoder.dispatch_compute(
        omarchy::ComputeKernel::FftRealF32,
        extract_bindings,
        extract_params,
        omarchy::compute_dispatch_group_count(extract_params.count));
  }
}
OMARCHY_UNARY(Floor, FloorOperation)
void Gather::eval_gpu(const std::vector<array>& inputs, array& out) {
  const array& table = inputs.at(0);
  auto [axes, slice_sizes] = state();
  auto& encoder = omarchy::get_command_encoder(out.primitive().stream());
  bool raw_word_table = table.dtype() == uint32 || table.dtype() == int32;
  bool raw_half_table = table.dtype() == uint16 || table.dtype() == int16;
  bool raw_i64_table = table.dtype() == int64 || table.dtype() == uint64;
  bool complex_table = table.dtype() == complex64;
  bool bool_table = table.dtype() == bool_;
  bool byte_table = table.dtype() == uint8 || table.dtype() == int8;
  if (raw_word_table || raw_half_table || raw_i64_table || complex_table ||
      bool_table || byte_table) {
    if (out.dtype() != table.dtype()) {
      omarchy::unsupported("Take dtype", out);
    }
    if (raw_half_table &&
        (!encoder.device().capabilities().storage_buffer_16bit_access ||
         !encoder.device().capabilities().shader_int16)) {
      omarchy::unsupported("Take 16-bit capability", out);
    }
  } else {
    require_float_dtype("Take", table, out, encoder);
  }
  size_t nidx = inputs.size() - 1;
  if (table.ndim() != slice_sizes.size()) {
    omarchy::unsupported("Take rank", out);
  }
  if (table.ndim() > 4 && nidx != 1) {
    // Single-index takes collapse the dense table below; the
    // zero-index copy and the multi-index metadata transport stay at
    // four dims.
    omarchy::unsupported("Take rank", out);
  }
  if (nidx == 0) {
    copy_gpu(table, out, CopyType::General, out.primitive().stream());
    return;
  }
  if (nidx != axes.size()) {
    omarchy::unsupported("Take index arity", out);
  }
  uint32_t index_mode;
  switch (inputs.at(1).dtype()) {
    case int32:
      index_mode = 0;
      break;
    case uint32:
      index_mode = 1;
      break;
    case int64:
      index_mode = 2;
      break;
    case uint8:
      index_mode = 3;
      break;
    case int8:
      index_mode = 4;
      break;
    case uint16:
      index_mode = 5;
      break;
    case int16:
      index_mode = 6;
      break;
    default:
      omarchy::unsupported("indexed Take dtype", out);
  }
  const array& idx0 = inputs.at(1);
  if (idx0.ndim() > 4) {
    omarchy::unsupported("Take index rank", out);
  }
  for (size_t i = 1; i < nidx; ++i) {
    const array& idx = inputs.at(i + 1);
    if (idx.dtype() != idx0.dtype()) {
      omarchy::unsupported("Take index dtype", out);
    }
    if (idx.shape() != idx0.shape()) {
      omarchy::unsupported("Take index shape", out);
    }
  }
  std::optional<array> table_temp;
  const array& table_d = ensure_dense(
      table, table.flags().row_contiguous, table_temp, encoder, stream());
  // Rank collapse for single-index takes: a dense row-contiguous
  // table reduces exactly to three dims - the dims before the
  // gathered axis fold into one flat prefix extent with the last
  // prefix stride, the dims after it fold into one flat suffix
  // extent with stride 1 - so a rank-5+ take reuses the shipped
  // four-dim shader walk unchanged. Upstream MLX permits any rank;
  // Qwen2-VL gathers a [1,1,T,16,80] f16 table along axis 2.
  int take_rank = table_d.ndim();
  Shape take_slices(slice_sizes.begin(), slice_sizes.end());
  Shape take_strides;
  for (int64_t stride : table_d.strides()) {
    take_strides.push_back(static_cast<int>(stride));
  }
  if (take_rank > 4) {
    if (!table_d.flags().row_contiguous) {
      omarchy::unsupported("Take rank", out);
    }
    const int a = axes[0];
    size_t prefix = 1;
    size_t suffix = 1;
    for (int i = 0; i < a; ++i) {
      prefix *= static_cast<size_t>(table_d.shape(i));
    }
    for (int i = a + 1; i < take_rank; ++i) {
      suffix *= static_cast<size_t>(table_d.shape(i));
    }
    if (prefix > std::numeric_limits<int>::max() ||
        suffix > std::numeric_limits<int>::max()) {
      omarchy::unsupported("Take rank", out);
    }
    // The shader's window walk reads slice_sizes[axis] == 1 for the
    // gathered dim (its offset comes from index * stride), so the
    // collapsed window is [prefix, 1, suffix] over strides
    // [last-prefix-stride, unused, 1].
    take_slices = Shape{static_cast<int>(prefix),
                        1,
                        static_cast<int>(suffix)};
    take_strides = Shape{a > 0 ? static_cast<int>(table_d.strides()[a - 1])
                               : 0,
                         0,
                         1};
    take_rank = 3;
  }
  const array* indices = &idx0;
  std::optional<array> single_index;
  std::optional<array> packed_indices;
  std::optional<array> axis_metadata;
  if (nidx == 1) {
    if (!idx0.flags().row_contiguous || idx0.data_size() != idx0.size() ||
        idx0.offset() % 4 != 0) {
      single_index = array(idx0.shape(), idx0.dtype(), nullptr, {});
      copy_gpu(idx0, *single_index, CopyType::General, out.primitive().stream());
      encoder.add_temporary(*single_index);
      indices = &*single_index;
    }
  } else {
    size_t segment_bytes = (idx0.nbytes() + 3u) & ~size_t{3};
    size_t segment_items = segment_bytes / idx0.itemsize();
    size_t packed_items = segment_items * nidx;
    packed_indices.emplace(
        Shape{static_cast<int>(packed_items)},
        idx0.dtype(),
        nullptr,
        std::vector<array>{});
    array::Flags flags;
    flags.contiguous = true;
    flags.row_contiguous = true;
    flags.col_contiguous = true;
    packed_indices->set_data(
        allocate_omarchy(packed_indices->nbytes()),
        packed_indices->size(),
        Strides{1},
        flags,
        0);
    encoder.add_temporary(*packed_indices);
    Strides dense_strides(idx0.ndim(), 1);
    for (int axis = idx0.ndim() - 2; axis >= 0; --axis) {
      dense_strides[axis] = dense_strides[axis + 1] * idx0.shape(axis + 1);
    }
    for (size_t i = 0; i < nidx; ++i) {
      const array& idx = inputs.at(i + 1);
      copy_gpu_inplace(
          idx,
          *packed_indices,
          idx.shape(),
          idx.strides(),
          dense_strides,
          0,
          i * segment_items,
          CopyType::GeneralGeneral,
          out.primitive().stream());
    }
    indices = &*packed_indices;
    std::vector<uint32_t> words;
    words.reserve(3 * nidx);
    for (size_t i = 0; i < nidx; ++i) {
      words.push_back(checked_u32(table_d.shape(axes[i]), "Take", out));
    }
    for (size_t i = 0; i < nidx; ++i) {
      words.push_back(checked_u32(table_d.strides()[axes[i]], "Take", out));
    }
    for (size_t i = 0; i < nidx; ++i) {
      words.push_back(checked_u32(i * segment_bytes / 4, "Take", out));
    }
    axis_metadata.emplace(
        Shape{static_cast<int>(words.size())},
        uint32,
        nullptr,
        std::vector<array>{});
    axis_metadata->set_data(
        allocate_omarchy(axis_metadata->nbytes()),
        axis_metadata->size(),
        Strides{1},
        flags,
        0);
    std::memcpy(
        axis_metadata->buffer().raw_ptr(), words.data(), axis_metadata->nbytes());
    encoder.add_temporary(*axis_metadata);
  }
  size_t slice_total = 1;
  for (int dim : slice_sizes) {
    slice_total *= static_cast<size_t>(dim);
  }
  if (out.size() != idx0.size() * slice_total) {
    omarchy::unsupported("Take index shape", out);
  }
  out.set_data(allocate_omarchy(out.nbytes()));
  if (out.size() == 0) {
    return;
  }
  // Packed-bool and raw-byte outputs merge through atomicOr, so the
  // uninitialized allocation must start at zero or stale lanes survive
  // an OR of 0.
  if (bool_table || byte_table) {
    size_t zero_bytes = (out.nbytes() + 3u) & ~size_t{3u};
    encoder.fill_buffer(binding(out).buffer, 0u, zero_bytes, 0);
  }
  uint32_t count = checked_u32(out.size(), "Take", out);
  omarchy::ComputeParams params;
  params.count = count;
  params.operation = index_mode;
  params.reduce_size = checked_u32(table_d.shape(axes[0]), "Take", out);
  params.matrix_m = checked_u32(table_d.strides()[axes[0]], "Take", out);
  params.lhs_offset = checked_item_offset(table_d, table_d.size(), "Take", out);
  params.rhs_offset = nidx == 1
      ? checked_u32(
            checked_item_offset(*indices, indices->size(), "Take", out) *
                indices->itemsize() / 4,
            "Take",
            out)
      : 0u;
  params.output_offset = checked_item_offset(out, out.size(), "Take", out);
  params.flags = checked_u32(take_rank, "Take", out);
  for (int i = 0; i < take_rank; ++i) {
    params.shape[i] =
        checked_u32(static_cast<size_t>(take_slices[i]), "Take", out);
    params.in_strides[i] = checked_u32(take_strides[i], "Take", out);
  }
  params.dims = checked_u32(idx0.ndim(), "Take", out);
  for (int i = 0; i < idx0.ndim(); ++i) {
    params.out_strides[i] = checked_u32(idx0.shape(i), "Take", out);
  }
  params.aux_size = checked_u32(nidx, "Take", out);
  std::array<omarchy::ComputeBinding, 4> bindings{
      binding(table_d), binding(*indices), binding(out), binding(out)};
  if (nidx > 1) {
    bindings[2] = binding(*axis_metadata);
  }
  auto kernel = complex_table
      ? (nidx > 1 ? omarchy::ComputeKernel::TakeMultiComplex64
                  : omarchy::ComputeKernel::TakeComplex64)
      : bool_table
      ? (nidx > 1 ? omarchy::ComputeKernel::TakeMultiBool
                  : omarchy::ComputeKernel::TakeBool)
      : byte_table
      ? (nidx > 1 ? omarchy::ComputeKernel::TakeMultiU8
                  : omarchy::ComputeKernel::TakeU8)
      : raw_word_table
      ? (nidx > 1 ? omarchy::ComputeKernel::TakeMultiU32
                  : omarchy::ComputeKernel::TakeU32)
      : raw_half_table
      ? (nidx > 1 ? omarchy::ComputeKernel::TakeMultiU16
                  : omarchy::ComputeKernel::TakeU16)
      : raw_i64_table
      ? (nidx > 1 ? omarchy::ComputeKernel::TakeMultiI64
                  : omarchy::ComputeKernel::TakeI64)
      : select_float_kernel(
            out.dtype(),
            nidx > 1 ? omarchy::ComputeKernel::TakeMultiF32
                     : omarchy::ComputeKernel::TakeF32,
            nidx > 1 ? omarchy::ComputeKernel::TakeMultiF16
                     : omarchy::ComputeKernel::TakeF16,
            nidx > 1 ? omarchy::ComputeKernel::TakeMultiBF16
                     : omarchy::ComputeKernel::TakeBF16);
  uint32_t bound = nidx > 1 ? 4u : 3u;
  encoder.dispatch_compute(
      kernel,
      std::span<const omarchy::ComputeBinding>(bindings.data(), bound),
      params,
      omarchy::compute_dispatch_group_count(count));
}
void GatherAxis::eval_gpu(const std::vector<array>& inputs, array& out) {
  const array& src = inputs.at(0);
  const array& indices = inputs.at(1);
  int axis = axis_;
  auto& encoder = omarchy::get_command_encoder(out.primitive().stream());
  bool raw_word = src.dtype() == uint32 || src.dtype() == int32 ||
      src.dtype() == float32;
  bool raw_i64 = src.dtype() == int64 || src.dtype() == uint64;
  bool complex = src.dtype() == complex64;
  bool bool_src = src.dtype() == bool_;
  if (raw_word || raw_i64 || complex || bool_src) {
    if (out.dtype() != src.dtype()) {
      omarchy::unsupported("Take dtype", out);
    }
  } else {
    require_float_dtype("Take", src, out, encoder);
  }
  uint32_t index_mode;
  uint64_t index_words;
  switch (indices.dtype()) {
    case int32:
      index_mode = 0;
      index_words = indices.size();
      break;
    case uint32:
      index_mode = 1;
      index_words = indices.size();
      break;
    case int64:
      index_mode = 2;
      index_words = indices.size() * 2;
      break;
    default:
      omarchy::unsupported("indexed Take dtype", out);
  }
  std::optional<array> indices_temp;
  const array& indices_d = ensure_dense(
      indices,
      indices.flags().row_contiguous && indices.data_size() == indices.size(),
      indices_temp,
      encoder,
      out.primitive().stream());
  int non_axis = out.ndim() - 1;
  if (non_axis > 4) {
    // shape[] and in_strides[] cap at four slots for the non-axis walk.
    omarchy::unsupported("Take layout", out);
  }
  size_t post_size = 1;
  for (int i = axis + 1; i < out.ndim(); ++i) {
    post_size *= out.shape(i);
  }
  out.set_data(allocate_omarchy(out.nbytes()));
  if (out.size() == 0) {
    return;
  }
  // Packed-bool output merges through atomicOr; zero first.
  if (bool_src) {
    size_t zero_bytes = (out.nbytes() + 3u) & ~size_t{3u};
    encoder.fill_buffer(binding(out).buffer, 0u, zero_bytes, 0);
  }
  uint32_t count = checked_u32(out.size(), "Take", out);
  omarchy::ComputeParams params;
  params.count = count;
  params.operation = index_mode;
  params.lhs_size = checked_u32(src.size(), "Take", out);
  params.rhs_size = checked_u32(index_words, "Take", out);
  params.reduce_size = checked_u32(src.shape(axis), "Take", out);
  params.output_size = checked_u32(post_size, "Take", out);
  params.aux_size = checked_u32(indices.shape(axis), "Take", out);
  params.lhs_offset = checked_item_offset(src, src.size(), "Take", out);
  uint32_t index_offset =
      checked_item_offset(indices_d, indices_d.size(), "Take", out);
  if (index_mode == 2) {
    if (index_offset > std::numeric_limits<uint32_t>::max() / 2) {
      omarchy::unsupported("Take index span", out);
    }
    index_offset *= 2;
  }
  params.rhs_offset = index_offset;
  params.output_offset = checked_item_offset(out, out.size(), "Take", out);
  params.matrix_m = checked_u32(axis, "Take", out);
  params.matrix_n = checked_u32(src.strides(axis), "Take", out);
  params.flags = checked_u32(non_axis, "Take", out);
  for (int i = 0, d = 0; i < out.ndim(); ++i) {
    if (i == axis) {
      continue;
    }
    params.shape[d] = checked_u32(out.shape(i), "Take", out);
    params.in_strides[d] = checked_u32(src.strides(i), "Take", out);
    ++d;
  }
  std::array<omarchy::ComputeBinding, 3> bindings{
      binding(src), binding(indices_d), binding(out)};
  auto kernel = complex ? omarchy::ComputeKernel::GatherAxisComplex64
      : bool_src ? omarchy::ComputeKernel::GatherAxisBool
      : raw_i64 ? omarchy::ComputeKernel::GatherAxisI64
      : src.dtype() == float16 ? omarchy::ComputeKernel::GatherAxisF16
      : src.dtype() == bfloat16 ? omarchy::ComputeKernel::GatherAxisBF16
                                : omarchy::ComputeKernel::GatherAxisU32;
  encoder.dispatch_compute(
      kernel,
      bindings,
      params,
      omarchy::compute_dispatch_group_count(count));
}


void GatherQMM::eval_gpu(const std::vector<array>& inputs, array& out) {
  const std::string tag = name();
  if (mode_ == QuantizationMode::Affine) {
    // Affine inputs: [x, w, scales, biases, lhs, rhs]. Both transpose
    // layouts are first-class.
    dispatch_gather_qmm(
        tag,
        inputs[0],
        inputs[1],
        inputs[2],
        inputs[3],
        inputs[4],
        inputs[5],
        group_size_,
        bits_,
        transpose_,
        /* fp_mode = */ false,
        /* out global scale = */ std::nullopt,
        out,
        out.primitive().stream(),
        right_sorted_);
    return;
  }
  // Non-affine inputs: [x, w, scales(uint8), (global_scale), lhs, rhs];
  // no bias. ops.cpp inserts the optional nvfp4 output global scale
  // ahead of the index pair, so the index slots shift by one when it is
  // present.
  const bool has_gs =
      mode_ == QuantizationMode::Nvfp4 && inputs.size() == 6;
  if (inputs.size() != 5 && !has_gs) {
    omarchy::unsupported(tag + " operand count", out);
  }
  dispatch_gather_qmm(
      tag,
      inputs[0],
      inputs[1],
      inputs[2],
      std::nullopt,
      inputs[3 + (has_gs ? 1 : 0)],
      inputs[4 + (has_gs ? 1 : 0)],
      group_size_,
      bits_,
      transpose_,
      /* fp_mode = */ true,
      has_gs ? std::optional<array>(inputs[3]) : std::nullopt,
      out,
      out.primitive().stream());
}


namespace {

// Weight side shared by the fp-mode qqmm paths: a float w is packed
// here with the same kernels that back mx.quantize (the nvfp4 global
// scale folds into the stored scale bytes); an already-quantized w
// keeps its packed words and uint8 scale bytes. The returned pair is
// what dispatch_gather_qmm consumes in fp_mode.
std::pair<array, array> fp_qqmm_weight(
    const std::string& tag,
    const std::vector<array>& inputs,
    bool w_quantized,
    size_t scales_index,
    const std::optional<array>& global_scale_w,
    int bits,
    int group_size,
    array& out,
    const Stream& s) {
  if (w_quantized) {
    return {inputs[1], inputs[scales_index]};
  }
  const array& w = inputs[1];
  auto& encoder = omarchy::get_command_encoder(s);
  Shape packed_shape = w.shape();
  packed_shape.back() = packed_shape.back() * bits / 32;
  Shape parameter_shape = w.shape();
  parameter_shape.back() /= group_size;
  array packed(std::move(packed_shape), uint32, nullptr, {});
  array scales(std::move(parameter_shape), uint8, nullptr, {});
  dispatch_fp_quantize(
      tag, w, packed, scales, global_scale_w, bits, group_size, out, s);
  encoder.add_temporary(packed);
  encoder.add_temporary(scales);
  return {packed, scales};
}

// Identity-gather index pair (S = 1, both indices zero) that reuses
// the gathered kernel for the un-gathered product.
array zero_gather_index(omarchy::CommandEncoder& encoder) {
  array zero_index(Shape{1}, uint32, nullptr, {});
  array::Flags zero_flags;
  zero_flags.contiguous = true;
  zero_flags.row_contiguous = true;
  zero_flags.col_contiguous = true;
  zero_index.set_data(
      allocate_omarchy(zero_index.nbytes()),
      zero_index.size(),
      Strides{1},
      zero_flags,
      0);
  encoder.add_temporary(zero_index);
  encoder.fill_buffer(binding(zero_index).buffer, 0, 4, 0);
  return zero_index;
}


} // namespace

void GatherQQMM::eval_gpu(const std::vector<array>& inputs, array& out) {
  const std::string tag = name();
  if (mode_ == QuantizationMode::Affine) {
    // Affine inputs: [x, w(u32), lhs, rhs, scales_w]. A float w keeps
    // its named rejection; the affine contract never binds a global
    // scale.
    if (inputs.size() > 5) {
      omarchy::unsupported(tag + " global scale", out);
    }
    if (inputs[1].dtype() != uint32) {
      omarchy::unsupported(tag + " weight dtype", out);
    }
    dispatch_gather_qmm(
        tag,
        inputs[0],
        inputs[1],
        inputs[4],
        std::nullopt,
        inputs[2],
        inputs[3],
        group_size_,
        bits_,
        true,
        /* fp_mode = */ false,
        /* out global scale = */ std::nullopt,
        out,
        out.primitive().stream());
    return;
  }
  // Non-affine inputs: [x, w(float)] or [x, w(u32), lhs, rhs,
  // scales_w(u8)], plus the nvfp4 {global_scale_x, global_scale_w}
  // pair. qqmm quantizes the x operand as well as w, so the activation
  // is fake-quantized with the mx.quantize / mx.dequantize kernels and
  // the gathered product contracts quantized-x codes against
  // quantized-w codes; raw-float x against dequantized w would return
  // silently wrong values.
  const Stream& s = out.primitive().stream();
  if (bits_ != 4 && bits_ != 8) {
    omarchy::unsupported(tag + " bits", out);
  }
  if (group_size_ != 16 && group_size_ != 32) {
    omarchy::unsupported(tag + " group size", out);
  }
  // The scale-byte encoding is mode-fixed, so a noncanonical
  // mode/group/bits combo silently misreads the stream: nvfp4 is
  // (16, 4), mxfp4 is (32, 4), mxfp8 is (32, 8).
  bool canonical_combo =
      (mode_ == QuantizationMode::Nvfp4 && group_size_ == 16 &&
       bits_ == 4) ||
      (mode_ == QuantizationMode::Mxfp4 && group_size_ == 32 && bits_ == 4) ||
      (mode_ == QuantizationMode::Mxfp8 && group_size_ == 32 && bits_ == 8);
  if (!canonical_combo) {
    omarchy::unsupported(tag + " mode", out);
  }
  bool w_quantized = inputs[1].dtype() == uint32;
  size_t base_size = w_quantized ? 5 : 4;
  bool has_global_scales =
      mode_ == QuantizationMode::Nvfp4 && inputs.size() == base_size + 2;
  if (inputs.size() != base_size && !has_global_scales) {
    omarchy::unsupported(tag + " operand count", out);
  }
  auto& encoder = omarchy::get_command_encoder(s);
  require_float_dtype(tag, inputs[0], out, encoder);
  std::optional<array> global_scale_x;
  std::optional<array> global_scale_w;
  if (has_global_scales) {
    global_scale_x = inputs[base_size];
    global_scale_w = inputs[base_size + 1];
  }
  auto [w_q, w_scales] = fp_qqmm_weight(
      tag, inputs, w_quantized, 4, global_scale_w, bits_, group_size_, out, s);
  array x_hat = fake_quantize_fp_activation(
      tag, inputs[0], global_scale_x, bits_, group_size_, out, s);
  dispatch_gather_qmm(
      tag,
      x_hat,
      w_q,
      w_scales,
      std::nullopt,
      inputs[2],
      inputs[3],
      group_size_,
      bits_,
      true,
      /* fp_mode = */ true,
      global_scale_w,
      out,
      s);
}

void QQMatmul::eval_gpu(const std::vector<array>& inputs, array& out) {
  const std::string tag = name();
  const Stream& s = out.primitive().stream();
  if (mode_ != QuantizationMode::Affine) {
    // Non-affine inputs: [x, w(float)] or [x, w(u32), scales_w(u8)],
    // plus the nvfp4 {global_scale_x, global_scale_w} pair. The
    // activation is fake-quantized (dequant(quant(x)) through the
    // mx.quantize kernels) and the product with identity gather (S = 1,
    // both indices zero) contracts those codes against the quantized-w
    // codes; raw-float x against dequantized w would return silently
    // wrong values.
    if (bits_ != 4 && bits_ != 8) {
      omarchy::unsupported(tag + " bits", out);
    }
    if (group_size_ != 16 && group_size_ != 32) {
      omarchy::unsupported(tag + " group size", out);
    }
    // The scale-byte encoding is mode-fixed, so a noncanonical
    // mode/group/bits combo silently misreads the stream: nvfp4 is
    // (16, 4), mxfp4 is (32, 4), mxfp8 is (32, 8).
    bool canonical_combo =
        (mode_ == QuantizationMode::Nvfp4 && group_size_ == 16 &&
         bits_ == 4) ||
        (mode_ == QuantizationMode::Mxfp4 && group_size_ == 32 &&
         bits_ == 4) ||
        (mode_ == QuantizationMode::Mxfp8 && group_size_ == 32 &&
         bits_ == 8);
    if (!canonical_combo) {
      omarchy::unsupported(tag + " mode", out);
    }
    bool w_quantized = inputs[1].dtype() == uint32;
    size_t base_size = w_quantized ? 3 : 2;
    bool has_global_scales =
        mode_ == QuantizationMode::Nvfp4 && inputs.size() == base_size + 2;
    if (inputs.size() != base_size && !has_global_scales) {
      omarchy::unsupported(tag + " operand count", out);
    }
    auto& encoder = omarchy::get_command_encoder(s);
    require_float_dtype(tag, inputs[0], out, encoder);
    if (inputs[0].ndim() != 2) {
      omarchy::unsupported(tag + " rank", out);
    }
    std::optional<array> global_scale_x;
    std::optional<array> global_scale_w;
    if (has_global_scales) {
      global_scale_x = inputs[base_size];
      global_scale_w = inputs[base_size + 1];
    }
    auto [w_q, w_scales] = fp_qqmm_weight(
        tag, inputs, w_quantized, 2, global_scale_w, bits_, group_size_, out, s);
    array x_hat = fake_quantize_fp_activation(
        tag, inputs[0], global_scale_x, bits_, group_size_, out, s);
    array zero_index = zero_gather_index(encoder);
    dispatch_gather_qmm(
        tag,
        x_hat,
        w_q,
        w_scales,
        std::nullopt,
        zero_index,
        zero_index,
        group_size_,
        bits_,
        true,
        /* fp_mode = */ true,
        global_scale_w,
        out,
        s);
    return;
  }
  if (inputs.size() == 2) {
    // Unquantized w needs x @ w.T; this primitive receives w as (N, K)
    // and the tiled matmul path cannot build the transposed view inside
    // an eval, so the affine float-weight form keeps a named rejection.
    // The quantized-weight form below is the contract deliverable.
    omarchy::unsupported(tag + " weight dtype", out);
    return;
  }
  // [x, w(u32), scales_w]: the scale-only dequantized product with
  // identity gather (S = 1, both indices zero).
  auto& encoder = omarchy::get_command_encoder(s);
  if (inputs[0].ndim() != 2) {
    omarchy::unsupported(tag + " rank", out);
  }
  array zero_index = zero_gather_index(encoder);
  dispatch_gather_qmm(
      tag,
      inputs[0],
      inputs[1],
      inputs[2],
      std::nullopt,
      zero_index,
      zero_index,
      group_size_,
      bits_,
      true,
      /* fp_mode = */ false,
      /* out global scale = */ std::nullopt,
      out,
      s);
}



void Greater::eval_gpu(const std::vector<array>& inputs, array& out) {
  dispatch_comparison(name(), CompareGreater, inputs, out);
}
// GreaterEqual serves the composed causal mask (two int32 index arrays
// with stride-0 axes produce a bool mask) and the rest of the
// comparison dtype table: the dispatch decides which dtypes run and
// which refuse by name. The comparison kernel packs the bytes into
// 32-bit words, so the dispatch covers words.
void GreaterEqual::eval_gpu(
    const std::vector<array>& inputs,
    array& out) {
  dispatch_comparison(name(), CompareGreaterEqual, inputs, out);
}
// Hadamard runs the fast Walsh-Hadamard transform over the last axis.
// Separate stage dispatches expose every butterfly pair to the GPU while the
// encoder barriers preserve the in-place dependency between stages.
void Hadamard::eval_gpu(const std::vector<array>& inputs, array& out) {
  const array& input = inputs.at(0);
  auto& encoder = omarchy::get_command_encoder(out.primitive().stream());
  require_float_dtype("Hadamard", input, out, encoder);
  std::optional<array> dense_temp;
  const array& src = ensure_dense(
      input,
      input.flags().row_contiguous,
      dense_temp,
      encoder,
      out.primitive().stream());
  if (out.ndim() == 0) {
    omarchy::unsupported("Hadamard rank", out);
  }
  int n = out.shape(-1);
  int m = 1;
  if ((n & (n - 1)) != 0) {
    for (int factor : {12, 20, 28}) {
      if (n % factor == 0) {
        m = factor;
        n /= factor;
        break;
      }
    }
    if (m == 1) {
      omarchy::unsupported("Hadamard size", out);
    }
  }
  if (n > (1 << 16)) {
    omarchy::unsupported("Hadamard size", out);
  }
  size_t row_length = static_cast<size_t>(n) * static_cast<size_t>(m);
  size_t rows = row_length == 0 ? 0 : out.size() / row_length;
  out.set_data(allocate_omarchy(out.nbytes()));
  if (out.size() == 0) {
    return;
  }
  encoder.add_temporary(src);
  encoder.add_temporary(out);
  encoder.copy_buffer(
      binding(src).buffer,
      binding(out).buffer,
      static_cast<VkDeviceSize>(src.nbytes()),
      static_cast<VkDeviceSize>(src.offset()),
      static_cast<VkDeviceSize>(out.offset()));

  uint32_t element_count = checked_u32(out.size(), "Hadamard", out);
  omarchy::ComputeParams params;
  params.reduce_size = static_cast<uint32_t>(n);
  params.output_size = checked_u32(rows, "Hadamard", out);
  params.matrix_m = static_cast<uint32_t>(m);
  params.alpha = scale_;
  std::array<omarchy::ComputeBinding, 1> bindings{binding(out)};
  auto kernel = select_float_kernel(
      out.dtype(),
      omarchy::ComputeKernel::HadamardF32,
      omarchy::ComputeKernel::HadamardF16,
      omarchy::ComputeKernel::HadamardBF16);
  auto dispatch = [&](size_t count, uint32_t operation, uint32_t stage) {
    params.count = checked_u32(count, "Hadamard", out);
    params.operation = operation;
    params.aux_size = stage;
    encoder.dispatch_compute(
        kernel,
        bindings,
        params,
        omarchy::compute_dispatch_group_count(params.count));
  };

  if (n > 1) {
    uint32_t pair_count = element_count / 2;
    for (uint32_t h = 1; h < static_cast<uint32_t>(n); h <<= 1) {
      dispatch(pair_count, 0, h);
    }
  }
  if (m > 1) {
    dispatch(rows * static_cast<size_t>(n), 1, 0);
  }
}
void Imag::eval_gpu(const std::vector<array>& inputs, array& out) {
  // Upstream imag() returns zeros_like for real input before a
  // primitive is built (mlx/ops.cpp), so eval only ever sees
  // complex64 here; the op extracts the imaginary component.
  dispatch_complex_extract(name(), 1, inputs, out, out.primitive().stream());
}
void Inverse::eval_gpu(const std::vector<array>& inputs, array& out) {
  const array& in = inputs.at(0);
  auto& encoder = omarchy::get_command_encoder(out.primitive().stream());
  linalg_require_f32(name(), in, out);
  if (in.shape(-1) != in.shape(-2)) {
    omarchy::unsupported(std::string("non-square ") + name(), out);
  }
  const uint32_t n = checked_u32(in.shape(-1), name(), out);
  const uint32_t batch =
      checked_u32(linalg_batch_count(in.shape()), name(), out);
  out.set_data(allocate_omarchy(out.nbytes()));
  if (out.size() == 0) {
    return;
  }
  // The kernel consumes a dense copy of A in a scratch and builds the
  // inverse in `out` starting from identity.
  array work(in.shape(), in.dtype(), nullptr, {});
  work.set_data(allocate_omarchy(work.nbytes()));
  encoder.add_temporary(work);
  linalg_copy_dense(in, work, out.primitive().stream());
  auto scratch = make_u32_scratch(std::max<size_t>(batch, 1u), encoder);
  dispatch_clear_u32(scratch, 0, encoder);
  auto [tri, upper] = state();
  omarchy::ComputeParams params;
  params.operation = tri ? 1u : 0u;
  params.matrix_n = n;
  params.output_size = batch;
  params.flags = upper ? 1u : 0u;
  std::array<omarchy::ComputeBinding, 3> bindings{
      binding(work), binding(out), binding(scratch)};
  dispatch_linalg_batch(
      encoder,
      linalg_g18_kernel(encoder, omarchy::ComputeKernel::LinalgInverseF32),
      bindings,
      params,
      batch);
  linalg_check_status(
      scratch,
      encoder,
      tri
          ? "[Inverse::eval_gpu] triangular inverse requires a nonzero"
            " diagonal."
          : "[Inverse::eval_gpu] matrix is singular to working precision.",
      out);
}
void Less::eval_gpu(const std::vector<array>& inputs, array& out) {
  dispatch_comparison(name(), CompareLess, inputs, out);
}
void LessEqual::eval_gpu(const std::vector<array>& inputs, array& out) {
  dispatch_comparison(name(), CompareLessEqual, inputs, out);
}
void Load::eval_gpu(const std::vector<array>& inputs, array& out) {
  omarchy::require_card_memory_upload(inference_weight_, swap_endianness_);
  if (inference_weight_ && out.nbytes() != 0) {
    auto& encoder = omarchy::get_command_encoder(stream());
    auto& dev = encoder.device();
    if (omarchy::weight_memory_type_for_size(
            dev.physical_type(),
            dev.memory_properties(),
            UINT32_MAX,
            out.nbytes(),
            omarchy::allocator().weight_memory_bytes()) != UINT32_MAX) {
      if (&dev != &omarchy::device()) {
        throw std::runtime_error(
            "[omarchy] inference weights require the selected Vulkan device");
      }
      // The gate uses all memory types, but this buffer's alignment can
      // exclude the chosen type; a failed card allocation falls back to
      // the mapped path instead of failing the whole load. Only the
      // allocation is guarded: an upload or I/O error must propagate.
      allocator::Buffer buffer(nullptr);
      try {
        buffer = omarchy::allocator().malloc_weight(out.nbytes());
      } catch (const std::runtime_error&) {
        if (omarchy::env_flag("MLX_OMARCHY_VRAM_WEIGHTS_LOG")) {
          std::fputs("[omarchy-weights] card placement unavailable;"
                     " falling back to mapped\n",
                     stderr);
        }
      }
      if (buffer.ptr() != nullptr) {
        out.set_data(buffer);
        out.data_shared_ptr()->donatable = false;
        auto* weight = static_cast<omarchy::VulkanBuffer*>(buffer.ptr());
        dev.upload_weights(encoder, weight->buffer, out.nbytes(), *reader_, offset_);
        return;
      }
    }
    if (omarchy::env_flag("MLX_OMARCHY_VRAM_WEIGHTS_LOG")) {
      static const int logged =
          std::fputs("[omarchy-weights] placement=mapped copies=0\n", stderr);
      (void)logged;
    }
  }
  out.set_data(allocate_omarchy(out.nbytes()));
  // The allocator is host-visible (coherent where the memory type allows),
  // so the reader fills the output buffer directly and the data is ready
  // when this function returns. This mirrors the CUDA Load::eval_gpu, which
  // also reads synchronously on the calling thread.
  auto* out_ptr = out.data<char>();
  reader_->read(out_ptr, out.nbytes(), offset_);
  if (swap_endianness_) {
    switch (out.itemsize()) {
      case 2:
        swap_endianness<2>(reinterpret_cast<uint8_t*>(out_ptr), out.size());
        break;
      case 4:
        swap_endianness<4>(reinterpret_cast<uint8_t*>(out_ptr), out.size());
        break;
      case 8:
        swap_endianness<8>(reinterpret_cast<uint8_t*>(out_ptr), out.size());
        break;
    }
  }
}

void Log::eval_gpu(const std::vector<array>& inputs, array& out) {
  uint32_t real_operation;
  uint32_t complex_operation;
  switch (state()) {
    case Log::Base::two:
      real_operation = Log2Operation;
      complex_operation = ComplexLog2;
      break;
    case Log::Base::ten:
      real_operation = Log10Operation;
      complex_operation = ComplexLog10;
      break;
    default:
      real_operation = LogOperation;
      complex_operation = ComplexLog;
      break;
  }
  if (out.dtype() == complex64) {
    dispatch_complex(name(), complex_operation, inputs, out, stream());
    return;
  }
  dispatch_elementwise(name(), real_operation, inputs, out, stream());
}
void Log1p::eval_gpu(const std::vector<array>& inputs, array& out) {
  if (out.dtype() == complex64) {
    dispatch_complex(
        name(), ComplexLog1p, inputs, out, out.primitive().stream());
    return;
  }
  dispatch_elementwise(
      name(), Log1pOperation, inputs, out, out.primitive().stream());
}
void LogicalAnd::eval_gpu(const std::vector<array>& inputs, array& out) {
  dispatch_logical(name(), LogicalAndOperation, inputs, out);
}
void LogicalNot::eval_gpu(const std::vector<array>& inputs, array& out) {
  dispatch_logical(name(), LogicalNotOperation, inputs, out);
}
void LogicalOr::eval_gpu(const std::vector<array>& inputs, array& out) {
  dispatch_logical(name(), LogicalOrOperation, inputs, out);
}
void LogAddExp::eval_gpu(const std::vector<array>& inputs, array& out) {
  if (out.dtype() == complex64) {
    // Upstream evaluates complex logaddexp through the same binary
    // primitive; the kernel mirrors the CPU formula including the
    // -inf selects.
    dispatch_complex(
        name(), ComplexLogAddExp, inputs, out, out.primitive().stream());
    return;
  }
  dispatch_elementwise(
      name(), LogAddExpOperation, inputs, out, out.primitive().stream());
}
void LogSumExp::eval_gpu(const std::vector<array>& inputs, array& out) {
  const array& input = inputs.at(0);
  auto& encoder = omarchy::get_command_encoder(out.primitive().stream());
  require_float_dtype("LogSumExp", input, out, encoder);
  std::optional<array> dense_temp;
  const array& src = ensure_dense(
      input,
      input.flags().row_contiguous,
      dense_temp,
      encoder,
      out.primitive().stream());


  // Upstream mlx/ops.cpp logsumexp builds the LogSumExp primitive only
  // for a suffix reduce and keeps the reduced axis at size 1 (the
  // keepdims=False form squeezes on top of this output), so no
  // suffix-axis check is needed here. The shader accumulates in float32
  // for every dtype and keeps an infinite row max, matching the
  // upstream CPU rule.
  size_t row_length = src.shape(-1);
  size_t rows = src.size() / row_length;
  out.set_data(allocate_omarchy(out.nbytes()));
  if (out.size() == 0) {
    return;
  }
  uint32_t output_size = checked_u32(rows, "LogSumExp", out);
  omarchy::ComputeParams params;
  params.count = checked_u32(out.size(), "LogSumExp", out);
  params.reduce_size = checked_u32(row_length, "LogSumExp", out);
  params.output_size = output_size;
  params.lhs_offset = checked_item_offset(
      src, src.size(), "LogSumExp", out);
  params.output_offset = checked_item_offset(
      out, out.size(), "LogSumExp", out);
  if (!walk_prefetch_enabled(encoder)) {
    params.flags |= kWalkLegacyFlag;
  }
  uint32_t chunks = chunked_flag_enabled(
                        "MLX_OMARCHY_LSE_CHUNKED",
                        omarchy::vocab_tail_chunked_default(encoder.device().capabilities().device_name))
      ? chunked_row_chunks(row_length, rows)
      : 0;
  if (chunks != 0) {
    // Phase 1: one (max, sum of exp) pair per (row, chunk); phase 2 merges
    // the pairs of each row.
    array partials(
        Shape{static_cast<int>(rows * chunks * 2)}, float32, nullptr, {});
    partials.set_data(allocate_omarchy(partials.nbytes()));
    omarchy::ComputeParams chunk_params = params;
    chunk_params.flags = 0;
    chunk_params.matrix_m = static_cast<uint32_t>(kChunkedRowChunk);
    chunk_params.matrix_n = chunks;
    std::array<omarchy::ComputeBinding, 2> chunk_bindings{
        binding(src), binding(partials)};
    encoder.dispatch_compute(
        select_float_kernel(
            out.dtype(),
            omarchy::ComputeKernel::LogSumExpChunkF32,
            omarchy::ComputeKernel::LogSumExpChunkF16,
            omarchy::ComputeKernel::LogSumExpChunkBF16),
        chunk_bindings,
        chunk_params,
        static_cast<uint32_t>(rows * chunks));
    std::array<omarchy::ComputeBinding, 2> combine_bindings{
        binding(partials), binding(out)};
    encoder.dispatch_compute(
        select_float_kernel(
            out.dtype(),
            omarchy::ComputeKernel::LogSumExpCombineF32,
            omarchy::ComputeKernel::LogSumExpCombineF16,
            omarchy::ComputeKernel::LogSumExpCombineBF16),
        combine_bindings,
        chunk_params,
        output_size);
    encoder.add_temporary(partials);
    return;
  }
  std::array<omarchy::ComputeBinding, 3> bindings{
      binding(src), binding(src), binding(out)};
  auto kernel = select_float_kernel(
      out.dtype(),
      omarchy::ComputeKernel::LogSumExpF32,
      omarchy::ComputeKernel::LogSumExpF16,
      omarchy::ComputeKernel::LogSumExpBF16);
  encoder.dispatch_compute(
      kernel,
      bindings,
      params,
      std::min(output_size, omarchy::kMaxComputeGroupCountX));
}
void LUF::eval_gpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  const array& in = inputs.at(0);
  auto& lu = outputs.at(0);
  auto& pivots = outputs.at(1);
  auto& row_indices = outputs.at(2);
  auto& encoder = omarchy::get_command_encoder(lu.primitive().stream());
  linalg_require_f32(name(), in, lu);
  const int m = in.shape(-2);
  const int n = in.shape(-1);
  const int k_count = std::min(m, n);
  const uint32_t batch =
      checked_u32(linalg_batch_count(in.shape()), name(), lu);
  lu.set_data(allocate_omarchy(lu.nbytes()));
  pivots.set_data(allocate_omarchy(pivots.nbytes()));
  row_indices.set_data(allocate_omarchy(row_indices.nbytes()));
  if (m == 0 || n == 0 || batch == 0) {
    // Nothing to factorize; upstream leaves the empty outputs.
    return;
  }
  // Factorize in place: the packed-LU output starts as a dense copy of
  // A, exactly like the CPU path copies A into lu before getrf.
  linalg_copy_dense(in, lu, lu.primitive().stream());
  auto scratch = make_u32_scratch(std::max<size_t>(batch, 1u), encoder);
  dispatch_clear_u32(scratch, 0, encoder);
  omarchy::ComputeParams params;
  params.matrix_m = checked_u32(m, name(), lu);
  params.matrix_n = checked_u32(n, name(), lu);
  params.matrix_k = checked_u32(k_count, name(), lu);
  params.output_size = batch;
  // Kernel binding order: 0 packed LU, 1 pivots, 2 row_indices, 3 status.
  std::array<omarchy::ComputeBinding, 4> bindings{
      binding(lu),
      binding(pivots),
      binding(row_indices),
      binding(scratch)};
  dispatch_linalg_batch(
      encoder, omarchy::ComputeKernel::LinalgLuF32, bindings, params, batch);
  linalg_check_status(
      scratch,
      encoder,
      "[LUF::eval_gpu] LU factorization encountered a zero pivot"
      " (singular matrix); refusing rather than returning a partial"
      " factorization.",
      lu);
}
void Matmul::eval_gpu(const std::vector<array>& inputs, array& out) {
  dispatch_matmul(
      name(), inputs, out, 1.0f, 0.0f, false, out.primitive().stream());
}
void Maximum::eval_gpu(const std::vector<array>& inputs, array& out) {
  if (out.dtype() == complex64) {
    // Lexicographic (real, then imaginary) maximum, exactly the
    // upstream complex64_t ordering that compare_complex encodes for
    // Equal/Greater; ties favor the left operand so max(a, b) == a.
    dispatch_complex(
        name(), ComplexMaximum, inputs, out, out.primitive().stream());
    return;
  }
  if (out.dtype() == bool_) {
    // Bool maximum is the logical or over {0,1}; min/max on the byte
    // lanes stays within 0/1.
    dispatch_int_elementwise(name(), IntMaximumOperation, inputs, out);
    return;
  }
  if (is_int_elementwise_dtype(out.dtype())) {
    dispatch_int_elementwise(name(), IntMaximumOperation, inputs, out);
    return;
  }
  dispatch_elementwise(
      name(), MaximumOperation, inputs, out, out.primitive().stream());
}
void MaskedScatter::eval_gpu(const std::vector<array>& inputs, array& out) {
  const array& dst = inputs.at(0);
  const array& mask = inputs.at(1);
  const array& src = inputs.at(2);
  auto& encoder = omarchy::get_command_encoder(out.primitive().stream());
  if (out.dtype() == bool_) {
    // Bool scatter rides the packed-byte transport: whole uint32 words
    // carry four bool bytes each, so every buffer the kernel touches is
    // allocated WORD-PADDED (the last partial word at this size would
    // otherwise fall outside the allocation and the descriptor range).
    // dst copies into out as packed words (CopyGeneralBool), the mask
    // keeps its packed-word read, and the value lanes write with the
    // commuting atomicAnd/atomicOr byte pair (masked_scatter_bool.comp).
    auto word_pad = [](size_t bytes) {
      return (bytes + 3u) & ~size_t(3u);
    };
    // An empty mask or source leaves out == dst (an empty operand also
    // has no buffer to bind).
    const bool scatters = mask.size() != 0 && src.size() != 0;
    const bool mask_dense =
        mask.flags().row_contiguous && mask.data_size() == mask.size();
    const bool src_dense =
        src.flags().row_contiguous && src.data_size() == src.size();
    // Every refusal runs before out is allocated or any work is recorded.
    omarchy::ComputeParams params;
    size_t out_range = 0;
    size_t mask_range = 0;
    size_t src_range = 0;
    if (scatters) {
      // One invocation per mask byte, in one dispatch.
      if (mask.size() > omarchy::kLogicalChunkElements) {
        omarchy::unsupported("MaskedScatter bool element count", out);
      }
      size_t rows = mask.ndim() == 0 ? 1 : mask.shape(0);
      size_t row_length = mask.size() / rows;
      // Each true byte counts the trues before it in its row, so one
      // dispatch's rank reads grow with mask.size() * row_length. At the
      // 2^34 bound (a single all-true 131072-byte row) the scatter takes
      // about 80 ms on an M3 Pro; the GPU firmware stops a submission
      // after one second.
      constexpr uint64_t kMaxRankReads = uint64_t{1} << 34;
      if (static_cast<uint64_t>(mask.size()) * row_length > kMaxRankReads) {
        omarchy::unsupported("MaskedScatter bool row length", out);
      }
      // A dense operand binds in place, possibly as a view at a byte
      // offset in a larger allocation; any other operand is materialized
      // into a fresh buffer at offset 0. The kernel reads whole words, so
      // each binding starts at its allocation and reaches the word-padded
      // end of the operand (the allocation is page-rounded, so the tail
      // bytes exist), which must fit one storage-buffer range.
      const size_t range_limit =
          encoder.device().capabilities().max_storage_buffer_range;
      auto checked_range = [&](size_t offset, size_t bytes) {
        size_t end = word_pad(offset + bytes);
        if (end > range_limit) {
          omarchy::unsupported("MaskedScatter binding range", out);
        }
        return end;
      };
      auto operand_offset = [&](const array& a, bool dense, size_t& range) {
        if (dense) {
          uint32_t offset =
              checked_item_offset(a, a.size(), "MaskedScatter", out);
          range = checked_range(offset, a.nbytes());
          return offset;
        }
        if (!omarchy::compute_index_span_fits(0, a.size())) {
          omarchy::unsupported("MaskedScatter index span", out);
        }
        range = checked_range(0, a.nbytes());
        return uint32_t{0};
      };
      params.count = static_cast<uint32_t>(mask.size());
      params.reduce_size = static_cast<uint32_t>(row_length);
      params.aux_size = checked_u32(src.size() / rows, "MaskedScatter", out);
      params.rhs_offset = operand_offset(mask, mask_dense, mask_range);
      params.lhs_offset = operand_offset(src, src_dense, src_range);
      params.output_offset = 0;
      out_range = checked_range(0, out.nbytes());
    }

    size_t out_bytes = word_pad(out.nbytes());
    // A fresh output carries no strides yet (empty SmallVector — the
    // SdpaVjpFix class); build the row-major strides for its shape.
    Strides out_strides(out.ndim(), 1);
    for (int axis = static_cast<int>(out.ndim()) - 2; axis >= 0; --axis) {
      out_strides[axis] = out_strides[axis + 1] * out.shape(axis + 1);
    }
    array::Flags out_flags;
    out_flags.contiguous = true;
    out_flags.row_contiguous = out.size() <= 1 ||
        out.size() == *std::max_element(out.shape().begin(), out.shape().end());
    out_flags.col_contiguous = false;
    out.set_data(
        allocate_omarchy(out_bytes), out.size(), out_strides, out_flags);
    CopyType copy_type = dst.data_size() == 1 ? CopyType::Scalar
        : (dst.flags().row_contiguous && dst.data_size() == dst.size())
        ? CopyType::Vector
        : CopyType::General;
    copy_gpu(dst, out, copy_type, out.primitive().stream());
    if (!scatters) {
      return;
    }

    std::optional<array> mask_temp;
    const array& mask_d = ensure_dense(
        mask, mask_dense, mask_temp, encoder, out.primitive().stream());
    std::optional<array> src_temp;
    const array& src_d = ensure_dense(
        src, src_dense, src_temp, encoder, out.primitive().stream());
    auto extended = [](const array& a, size_t range) {
      auto* buf = static_cast<const omarchy::VulkanBuffer*>(a.buffer().ptr());
      return omarchy::ComputeBinding{buf->buffer,
          0,
          static_cast<VkDeviceSize>(std::min(range, size_t(buf->size))),
          buf};
    };
    std::array<omarchy::ComputeBinding, 3> bindings{
        extended(out, out_range),
        extended(mask_d, mask_range),
        extended(src_d, src_range)};
    encoder.dispatch_compute(
        omarchy::ComputeKernel::MaskedScatterBool, bindings, params,
        omarchy::compute_dispatch_group_count(params.count));
    return;
  }
  if (out.dtype() == float16 || out.dtype() == bfloat16) {
    require_float_dtype("MaskedScatter", dst, out, encoder);
  } else if (out.dtype() != float32 && out.dtype() != int32 &&
             out.dtype() != uint32) {
    omarchy::unsupported("MaskedScatter dtype", out);
  }
  auto kernel = out.dtype() == float16
      ? omarchy::ComputeKernel::MaskedScatterF16
      : out.dtype() == bfloat16 ? omarchy::ComputeKernel::MaskedScatterBF16
                                : omarchy::ComputeKernel::MaskedScatterU32;
  CopyType copy_type = dst.data_size() == 1 ? CopyType::Scalar
      : (dst.flags().row_contiguous && dst.data_size() == dst.size())
      ? CopyType::Vector
      : CopyType::General;
  copy_gpu(dst, out, copy_type, out.primitive().stream());
  if (mask.size() == 0 || src.size() == 0) {
    return;
  }
  size_t rows = mask.shape(0);
  size_t row_length = mask.size() / rows;
  size_t src_length = src.size() / rows;
  std::optional<array> mask_temp;
  const array& mask_d = ensure_dense(
      mask,
      mask.flags().row_contiguous && mask.data_size() == mask.size(),
      mask_temp,
      encoder,
      out.primitive().stream());
  if (rows > omarchy::kMaxComputeGroupCountX) {
    omarchy::unsupported("MaskedScatter row count", out);
  }
  uint32_t mask_word_offset =
      checked_item_offset(mask_d, mask_d.size(), "MaskedScatter", out);
  if (mask_word_offset % 4 != 0) {
    omarchy::unsupported("MaskedScatter mask alignment", out);
  }
  const array* src_dense = &src;
  std::optional<array> materialized;
  if (src.data_size() != src.size() || !src.flags().row_contiguous) {
    materialized = array(src.shape(), src.dtype(), nullptr, {});
    copy_gpu(src, *materialized, CopyType::General, out.primitive().stream());
    encoder.add_temporary(*materialized);
    src_dense = &*materialized;
  }
  uint32_t count = checked_u32(mask.size(), "MaskedScatter", out);
  omarchy::ComputeParams params;
  params.count = count;
  params.reduce_size = checked_u32(row_length, "MaskedScatter", out);
  params.aux_size = checked_u32(src_length, "MaskedScatter", out);
  params.lhs_offset = checked_item_offset(
      *src_dense, src_dense->size(), "MaskedScatter", out);
  params.rhs_offset = mask_word_offset / 4;
  params.output_offset =
      checked_item_offset(out, out.size(), "MaskedScatter", out);
  std::array<omarchy::ComputeBinding, 3> bindings{
      binding(out), binding(mask_d), binding(*src_dense)};
  encoder.dispatch_compute(
      kernel, bindings, params, checked_u32(rows, "MaskedScatter", out));
}
void Minimum::eval_gpu(const std::vector<array>& inputs, array& out) {
  if (out.dtype() == bool_) {
    // Bool minimum is the logical and over {0,1}.
    dispatch_int_elementwise(name(), IntMinimumOperation, inputs, out);
    return;
  }
  if (is_int_elementwise_dtype(out.dtype())) {
    dispatch_int_elementwise(name(), IntMinimumOperation, inputs, out);
    return;
  }
  dispatch_elementwise(
      name(), MinimumOperation, inputs, out, out.primitive().stream());
}
void Multiply::eval_gpu(const std::vector<array>& inputs, array& out) {
  if (out.dtype() == complex64) {
    dispatch_complex(
        name(), ComplexMultiply, inputs, out, out.primitive().stream());
    return;
  }
  if (is_int_elementwise_dtype(out.dtype())) {
    dispatch_int_elementwise(name(), IntMultiplyOperation, inputs, out);
    return;
  }
  dispatch_elementwise(
      name(), MultiplyOperation, inputs, out, out.primitive().stream());
}
void Negative::eval_gpu(const std::vector<array>& inputs, array& out) {
  if (out.dtype() == complex64) {
    dispatch_complex(
        name(), ComplexNegative, inputs, out, out.primitive().stream());
    return;
  }
  if (is_int_elementwise_dtype(out.dtype())) {
    // Wraparound negation on the widened variants, op 18 in the
    // shader; INT_MIN stays itself the way upstream's C++ unary minus
    // does on this platform.
    dispatch_int_elementwise(name(), IntNegateOperation, inputs, out);
    return;
  }
  dispatch_elementwise(
      name(), NegativeOperation, inputs, out, out.primitive().stream());
}
void NotEqual::eval_gpu(const std::vector<array>& inputs, array& out) {
  dispatch_comparison(name(), CompareNotEqual, inputs, out);
}
void Partition::eval_gpu(const std::vector<array>& inputs, array& out) {
  const array& input = inputs.at(0);
  auto& encoder = omarchy::get_command_encoder(out.primitive().stream());
  require_sort_dtype("Partition", input, out, false, encoder);
  dispatch_sort_any_axis(
      "Partition", input, out, state().second, false, state().first, encoder);
}
// Power promotes base and exponent to one dtype upstream, so a float
// dtype runs the float pow and an integer dtype runs the upstream
// exponentiation-by-squaring (negative signed exponent yields 0).
// Float bases below zero need the sign handling GLSL's pow refuses:
// non-integer exponents produce NaN, odd integer exponents negate.
// complex64 power routes through the principal branch
// exp(y * clog(x)) matching std::pow(complex<float>), with the
// zero-base special cases the comparisons cluster deliberately
// skipped; the test power expected values are std::pow(complex<float>)
// on the host, and the tolerance is 1e-7 absolute for the small-
// magnitude test case so the formula mirrors glibc cpowf exactly
// (log(length) + atan2 for the principal log, exp * cos/sin for the
// exp).
void Power::eval_gpu(const std::vector<array>& inputs, array& out) {
  if (out.dtype() == complex64) {
    dispatch_complex(
        name(), ComplexPower, inputs, out, out.primitive().stream());
    return;
  }
  if (out.dtype() == bool_) {
    // Upstream power promotes bool to bool (promote_types of two bools)
    // and evaluates pow over {0, 1}: x^y is x || !y. The bool kernel's
    // selector code 6 carries it.
    auto& encoder = omarchy::get_command_encoder(out.primitive().stream());
    const array& lhs = inputs.at(0);
    const array& rhs = inputs.at(1);
    if (lhs.dtype() != bool_ || rhs.dtype() != bool_) {
      omarchy::unsupported(std::string(name()) + " dtype", out);
    }
    dispatch_compare_bool_to(name(), 6u, lhs, rhs, out, encoder);
    return;
  }
  if (is_int_elementwise_dtype(out.dtype())) {
    dispatch_int_elementwise(name(), IntPowerOperation, inputs, out);
    return;
  }
  dispatch_elementwise(
      name(), PowerFloatOperation, inputs, out, out.primitive().stream());
}
void QRF::eval_gpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  const array& in = inputs.at(0);
  auto& q = outputs.at(0);
  // Batched inputs are gated: single-matrix factors verify against
  // Q^T Q = I and QR = A, but the batch>1 path returns garbage whose
  // root cause is not yet identified. Refuse by name instead.
  if (linalg_batch_count(in.shape()) != 1) {
    omarchy::unsupported(
        "[QRF] batched input gated pending numeric verification", q);
  }
  auto& r = outputs.at(1);
  auto& encoder = omarchy::get_command_encoder(q.primitive().stream());
  linalg_require_f32(name(), in, q);
  const int m = in.shape(-2);
  const int n = in.shape(-1);
  const int k = std::min(m, n);
  const uint32_t batch =
      checked_u32(linalg_batch_count(in.shape()), name(), q);
  q.set_data(allocate_omarchy(q.nbytes()));
  r.set_data(allocate_omarchy(r.nbytes()));
  if (m == 0 || n == 0 || batch == 0) {
    // Nothing to factorize; upstream leaves the empty outputs.
    return;
  }
  array work(in.shape(), in.dtype(), nullptr, {});
  work.set_data(allocate_omarchy(work.nbytes()));
  encoder.add_temporary(work);
  linalg_copy_dense(in, work, q.primitive().stream());
  omarchy::ComputeParams params;
  params.matrix_m = checked_u32(m, name(), q);
  params.matrix_n = checked_u32(n, name(), q);
  params.matrix_k = checked_u32(k, name(), q);
  params.output_size = batch;
  std::array<omarchy::ComputeBinding, 3> bindings{
      binding(work), binding(q), binding(r)};
  encoder.dispatch_compute(
      linalg_g18_kernel(encoder, omarchy::ComputeKernel::LinalgQrF32),
      bindings,
      params,
      batch);
}
namespace {

// Default coopmat prefill routes of the affine formats beyond the shipped
// 4-bit group 64 (QBITS/QGROUP builds of shaders/qmm_coopmat.comp).
enum class QmmCoopmatRoute {
  F16,
  M16F16,
  X32,
  M16X32,
  X32FullN,
  M16X32FullN,
  X32FullNLdsPad,
};

omarchy::ComputeKernel qmm_coopmat_format_kernel(
    QmmCoopmatRoute route,
    int bits,
    int group_size) {
  using K = omarchy::ComputeKernel;
  static constexpr K q4g32[] = {
      K::QmmPrefillCoopmatF16Q4G32,
      K::QmmPrefillCoopmatM16F16Q4G32,
      K::QmmPrefillCoopmatBF16X32Q4G32,
      K::QmmPrefillCoopmatM16BF16X32Q4G32,
      K::QmmPrefillCoopmatBF16X32FullNQ4G32,
      K::QmmPrefillCoopmatM16BF16X32FullNQ4G32,
      K::QmmPrefillCoopmatBF16X32FullNLdsPadQ4G32};
  static constexpr K q8g64[] = {
      K::QmmPrefillCoopmatF16Q8G64,
      K::QmmPrefillCoopmatM16F16Q8G64,
      K::QmmPrefillCoopmatBF16X32Q8G64,
      K::QmmPrefillCoopmatM16BF16X32Q8G64,
      K::QmmPrefillCoopmatBF16X32FullNQ8G64,
      K::QmmPrefillCoopmatM16BF16X32FullNQ8G64,
      K::QmmPrefillCoopmatBF16X32FullNLdsPadQ8G64};
  static constexpr K q8g32[] = {
      K::QmmPrefillCoopmatF16Q8G32,
      K::QmmPrefillCoopmatM16F16Q8G32,
      K::QmmPrefillCoopmatBF16X32Q8G32,
      K::QmmPrefillCoopmatM16BF16X32Q8G32,
      K::QmmPrefillCoopmatBF16X32FullNQ8G32,
      K::QmmPrefillCoopmatM16BF16X32FullNQ8G32,
      K::QmmPrefillCoopmatBF16X32FullNLdsPadQ8G32};
  const K* table =
      bits == 8 ? (group_size == 32 ? q8g32 : q8g64) : q4g32;
  return table[static_cast<int>(route)];
}

// Multi-row word decode kernel (m == 1, subgroup) of the same formats.
omarchy::ComputeKernel qmm_vec_word_format_kernel(
    bool bf16,
    int bits,
    int group_size) {
  using K = omarchy::ComputeKernel;
  if (bits == 4) {
    return bf16 ? K::QmmVecWordSubgroupBF16Q4G32
                : K::QmmVecWordSubgroupF16Q4G32;
  }
  if (group_size == 32) {
    return bf16 ? K::QmmVecWordSubgroupBF16Q8G32
                : K::QmmVecWordSubgroupF16Q8G32;
  }
  return bf16 ? K::QmmVecWordSubgroupBF16Q8G64
              : K::QmmVecWordSubgroupF16Q8G64;
}

// Tile columns per piece for one scalar-tile QMM dispatch of n_groups x m_groups work-groups under a work budget (0 = no budget).
// Whole dispatch when it fits, else as many whole tile columns as fit, at least one.
uint32_t qmm_tile_columns_per_piece(
    uint32_t n_groups,
    uint32_t m_groups,
    uint64_t budget) {
  if (budget == 0u || n_groups == 0u) {
    return n_groups;
  }
  const uint64_t rows = std::max<uint32_t>(m_groups, 1u);
  if (static_cast<uint64_t>(n_groups) * rows <= budget) {
    return n_groups;
  }
  return static_cast<uint32_t>(std::max<uint64_t>(1u, budget / rows));
}

// Issue 202: the work budget only separates submissions BETWEEN dispatches, so on a slow device one full-logit QMM (a prefill
// lm_head: thousands of tile columns) can outlast the 2 s GPU job watchdog. A dispatch over the budget is issued as pieces of
// whole tile columns and the submission is committed between pieces. qmm_tile.comp reads the window from lhs_size (first tile
// column) and rhs_size (tile-column count) and keeps every stride on the full matrix_n, so each output is computed exactly as
// in the unsplit dispatch (bit-identical). Not split while a tape records (commit() is not valid there); a budget of 0 or a
// dispatch within budget issues the single dispatch it always did, with lhs_size and rhs_size left at 0.
// Issue #560: when the out binding's byte range would exceed
// maxStorageBufferRange (a vocab-wide lm_head over a long context), emit
// one dispatch per out-row chunk. Each chunk binds the same buffer at an
// offset-aligned disjoint byte range via the last binding, advances
// lhs_offset by the chunk's x rows, and zeroes output_offset because
// the bound range starts at the chunk's first out byte. |fire|
// re-derives the
// grid from the chunk params, so m-dependent grids keep their shape.
// Anything the split cannot serve (a single out row over the limit, or
// a batched-params dispatch whose weight offsets differ per row) keeps
// the unchunked call and its exact refusal.
template <typename Fire>
void dispatch_qmm_out_rows(
    omarchy::CommandEncoder& encoder,
    const array& out,
    std::span<const omarchy::ComputeBinding> bindings,
    const omarchy::ComputeParams& params,
    Fire&& fire) {
  const auto& caps = encoder.device().capabilities();
  const uint64_t align = std::max<uint64_t>(
      16ull, caps.min_storage_buffer_offset_alignment);
  const uint64_t row_bytes = uint64_t(params.matrix_n) * out.itemsize();
  const uint64_t out_byte_start =
      bindings.empty()
          ? 0u
          : bindings.back().offset + uint64_t(params.output_offset) * out.itemsize();
  const uint32_t rows_per = omarchy::qmm_out_row_split(
      params.matrix_m,
      row_bytes,
      out_byte_start,
      caps.max_storage_buffer_range,
      align);
  // Batched calls (shape[0] > 1) address output by batch strides, not rows, so row
  // chunking cannot apply; they fall through to the unsplit dispatch below.
  if (rows_per == 0u || params.shape[0] > 1u || bindings.empty()) {
    fire(bindings, params);
    return;
  }
  std::vector<omarchy::ComputeBinding> chunk_bindings(
      bindings.begin(), bindings.end());
  for (uint32_t r0 = 0u; r0 < params.matrix_m; r0 += rows_per) {
    const uint32_t rows = std::min(rows_per, params.matrix_m - r0);
    const omarchy::QmmOutChunk c = omarchy::qmm_out_chunk(
        r0,
        rows,
        row_bytes,
        out_byte_start,
        params.matrix_n,
        params.matrix_k,
        caps.max_storage_buffer_range);
    omarchy::ComputeParams pc = params;
    pc.matrix_m = c.rows;
    pc.count = c.count;
    pc.output_size = c.count;
    pc.lhs_offset = params.lhs_offset + c.lhs_offset_add;
    // The bound range begins at the chunk's first out byte, so the
    // shader's element index starts at 0 there.
    pc.output_offset = 0u;
    chunk_bindings.back() = {
        bindings.back().buffer,
        c.binding_offset,
        c.binding_range,
        bindings.back().owner};
    fire(std::span<const omarchy::ComputeBinding>(chunk_bindings), pc);
  }
}

void dispatch_qmm_tile(
    omarchy::CommandEncoder& encoder,
    const array& out,
    omarchy::ComputeKernel kernel,
    std::span<const omarchy::ComputeBinding> bindings,
    const omarchy::ComputeParams& params,
    uint32_t n_groups,
    uint32_t m_tile_rows) {
  const uint64_t budget = encoder.in_tape_recording
      ? 0u
      : omarchy::batch_work_budget(
            encoder.device().hardware_capabilities().device_name,
            /*has_prefill=*/true);
  const uint32_t m_groups =
      (params.matrix_m + m_tile_rows - 1u) / m_tile_rows;
  const uint32_t piece = qmm_tile_columns_per_piece(n_groups, m_groups, budget);
  dispatch_qmm_out_rows(
      encoder,
      out,
      bindings,
      params,
      [&](std::span<const omarchy::ComputeBinding> cb,
          const omarchy::ComputeParams& cp) {
        const uint32_t chunk_m_groups =
            (cp.matrix_m + m_tile_rows - 1u) / m_tile_rows;
        if (piece >= n_groups) {
          encoder.dispatch_compute(
              kernel,
              cb,
              cp,
              std::min(n_groups, omarchy::kMaxComputeGroupCountX),
              std::min(chunk_m_groups, omarchy::kMaxComputeGroupCountX),
              1u);
          return;
        }
        for (uint32_t begin = 0u; begin < n_groups; begin += piece) {
          const uint32_t count = std::min(piece, n_groups - begin);
          omarchy::ComputeParams piece_params = cp;
          piece_params.lhs_size = begin;
          piece_params.rhs_size = count;
          encoder.dispatch_compute(
              kernel,
              cb,
              piece_params,
              std::min(count, omarchy::kMaxComputeGroupCountX),
              std::min(chunk_m_groups, omarchy::kMaxComputeGroupCountX),
              1u);
          if (begin + count < n_groups) {
            encoder.commit("group_chunk_budget");
          }
        }
      });
}

} // namespace

void QuantizedMatmul::eval_gpu(const std::vector<array>& inputs, array& out) {
  const std::string tag = name();
  // Non-affine modes pass three inputs, so the mode check must land
  // before the biases operand is bound.
  if (mode_ != QuantizationMode::Affine) {
    // Non-affine modes: one scale byte per group (round-up e8m0 for
    // mxfp4/mxfp8 at group 32, e4m3 for nvfp4 at group 16) and fp4
    // e2m1 or fp8 e4m3 element bytes packed little-endian into the
    // uint32 words, no bias term. Inputs {x, packed words, scale
    // bytes}; the output dtype is x's dtype (ops.cpp).
    const array& x = inputs[0];
    const array& w = inputs[1];
    const array& scales = inputs[2];
    if (bits_ != 4 && bits_ != 8) {
      omarchy::unsupported(tag + " bits", out);
    }
    if (group_size_ != 16 && group_size_ != 32) {
      omarchy::unsupported(tag + " group size", out);
    }
    auto& fp_encoder = omarchy::get_command_encoder(stream());
    require_float_dtype(tag, x, out, fp_encoder);
    if (
        w.dtype() != uint32 || w.ndim() < 2 || w.ndim() > 3 ||
        scales.dtype() != uint8 || scales.ndim() != w.ndim() ||
        scales.shape(0) != w.shape(0)) {
      omarchy::unsupported(tag + " weight layout", out);
    }
    std::optional<array> x_temp;
    std::optional<array> w_temp;
    std::optional<array> scales_temp;
    const array& x_d = ensure_dense(
        x, x.flags().row_contiguous, x_temp, fp_encoder, stream());
    const array& w_d = ensure_dense(
        w, w.flags().row_contiguous, w_temp, fp_encoder, stream());
    const array& scales_d = ensure_dense(
        scales,
        scales.flags().row_contiguous,
        scales_temp,
        fp_encoder,
        stream());
    int k = x_d.shape(-1);
    int n = out.shape(-1);
    size_t x_rows = x_d.size() / k;
    // mx.quantize packs along the dequantized last axis: transposed w
    // is [N, Kp] with scales [N, K / group_size]; non-transposed w is
    // [K, Np] with scales [K, N / group_size]; Np = N * bits / 32.
    // Both layouts are first-class; the shaders route on flags bit 0.
    // Slice dims read from the trailing axes so a 3D weight batch
    // checks one slice at a time.
    uint64_t packed_outer =
        static_cast<uint64_t>(w_d.shape(-1)) * 32u / bits_;
    uint64_t scale_outer =
        static_cast<uint64_t>(scales_d.shape(-1)) * group_size_;
    bool shape_ok = transpose_
        ? (w_d.shape(-2) == static_cast<uint32_t>(n) &&
              packed_outer == static_cast<uint64_t>(k) &&
              scale_outer == static_cast<uint64_t>(k))
        : (w_d.shape(-2) == static_cast<uint32_t>(k) &&
              packed_outer == static_cast<uint64_t>(n) &&
              scale_outer == static_cast<uint64_t>(n));
    if (!shape_ok) {
      omarchy::unsupported(tag + " shape", out);
    }
    // A 3D weight batch pairs one packed matrix per batch index: x
    // either carries the matching leading batch (out holds one slice
    // product per x slice) or broadcasts one shared x across every
    // slice, decided by the ops-shaped output size. A 2D weight keeps
    // the flat single-weight contract (batch = 1).
    size_t batch = 1;
    size_t m = x_rows;
    size_t x_step_rows = 0;
    if (w_d.ndim() == 3) {
      batch = w_d.shape(0);
      if (out.size() == x_rows * static_cast<size_t>(n)) {
        if (batch == 0 || x_rows % batch != 0) {
          omarchy::unsupported(tag + " shape", out);
        }
        m = x_rows / batch;
        x_step_rows = m;
      } else if (out.size() != batch * x_rows * static_cast<size_t>(n)) {
        omarchy::unsupported(tag + " shape", out);
      }
    }
    out.set_data(allocate_omarchy(out.nbytes()));
    if (out.size() == 0) {
      return;
    }
    omarchy::ComputeParams params;
    params.count = checked_u32(m * n, tag, out);
    params.operation = static_cast<uint32_t>(bits_);
    params.reduce_size = static_cast<uint32_t>(group_size_);
    params.output_size = params.count;
    params.lhs_offset = checked_item_offset(x_d, x_d.size(), tag, out);
    params.rhs_offset = checked_item_offset(w_d, w_d.size(), tag, out);
    // The scale stream is bytes; the shader reads it through the word
    // view with the constant-shift select chain, so the byte offset
    // rides in aux_offset.
    params.aux_offset =
        checked_item_offset(scales_d, scales_d.size(), tag, out);
    params.flags = transpose_ ? 0u : 1u;
    params.matrix_m = checked_u32(m, tag, out);
    params.matrix_n = checked_u32(n, tag, out);
    params.matrix_k = checked_u32(k, tag, out);
    params.output_offset = checked_item_offset(out, out.size(), tag, out);
    std::array<omarchy::ComputeBinding, 4> bindings{
        binding(x_d), binding(w_d), binding(scales_d), binding(out)};
    // Batched weights ride one dispatch per slice: the offsets advance
    // by whole slices (x only when it pairs the batch, not when it
    // broadcasts) and every slice sees the same single-batch shader
    // contract the 2D path has always served.
    uint32_t lhs_step =
        checked_u32(x_step_rows * static_cast<size_t>(k), tag, out);
    uint32_t rhs_step = checked_u32(w_d.size() / batch, tag, out);
    uint32_t aux_step = checked_u32(scales_d.size() / batch, tag, out);
    uint32_t out_step = checked_u32(
        static_cast<size_t>(m) * static_cast<size_t>(n), tag, out);
    constexpr uint32_t kFpGemvColumnsPerGroup = 8u;
    auto fp_vec_groups = (params.matrix_n + kFpGemvColumnsPerGroup - 1u) /
        kFpGemvColumnsPerGroup;
    if (params.matrix_m == 1u) {
      const auto& caps = fp_encoder.device().capabilities();
      bool subgroup_ready =
          (caps.subgroup_size == 32u ||
           caps.subgroup_size_32_admitted_max_wg >= 256u) &&
          (caps.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0;
      omarchy::capsim::require_backed(
          fp_encoder.device(),
          caps,
          subgroup_ready,
          "QmmVecSubgroupFp*",
          "subgroup_size==32||pin32_wg>=256+subgroup_ops_mask[ARITHMETIC]",
          ((fp_encoder.device().hardware_capabilities().subgroup_size ==
                  32u ||
            fp_encoder.device().hardware_capabilities()
                    .subgroup_size_32_admitted_max_wg >= 256u) &&
              (fp_encoder.device().hardware_capabilities()
                       .subgroup_operations &
                  VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0));
      auto vec_kernel = subgroup_ready
          ? select_float_kernel(
                out.dtype(),
                omarchy::ComputeKernel::QmmVecSubgroupFpF32,
                omarchy::ComputeKernel::QmmVecSubgroupFpF16,
                omarchy::ComputeKernel::QmmVecSubgroupFpBF16)
          : select_float_kernel(
                out.dtype(),
                omarchy::ComputeKernel::QmmVecFpF32,
                omarchy::ComputeKernel::QmmVecFpF16,
                omarchy::ComputeKernel::QmmVecFpBF16);
      for (size_t slice = 0; slice < batch; ++slice) {
        params.lhs_offset += slice == 0 ? 0u : lhs_step;
        params.rhs_offset += slice == 0 ? 0u : rhs_step;
        params.aux_offset += slice == 0 ? 0u : aux_step;
        params.output_offset += slice == 0 ? 0u : out_step;
        fp_encoder.dispatch_compute(
            vec_kernel,
            bindings,
            params,
            std::min(fp_vec_groups, omarchy::kMaxComputeGroupCountX),
            1u,
            1u);
      }
      return;
    }
    if (const char* tile_env = omarchy::env_str("MLX_OMARCHY_QMM_TILE");
        tile_env == nullptr || std::strcmp(tile_env, "0") != 0) {
      auto tile_kernel = select_float_kernel(
          out.dtype(),
          omarchy::ComputeKernel::QmmTileFpF32,
          omarchy::ComputeKernel::QmmTileFpF16,
          omarchy::ComputeKernel::QmmTileFpBF16);
      uint32_t m_groups = (params.matrix_m + 15u) / 16u;
      uint32_t n_groups = (params.matrix_n + 15u) / 16u;
      for (size_t slice = 0; slice < batch; ++slice) {
        params.lhs_offset += slice == 0 ? 0u : lhs_step;
        params.rhs_offset += slice == 0 ? 0u : rhs_step;
        params.aux_offset += slice == 0 ? 0u : aux_step;
        params.output_offset += slice == 0 ? 0u : out_step;
        dispatch_qmm_out_rows(
            fp_encoder,
            out,
            bindings,
            params,
            [&](std::span<const omarchy::ComputeBinding> cb,
                const omarchy::ComputeParams& cp) {
              const uint32_t cm = (cp.matrix_m + 15u) / 16u;
              fp_encoder.dispatch_compute(
                  tile_kernel,
                  cb,
                  cp,
                  std::min(n_groups, omarchy::kMaxComputeGroupCountX),
                  std::min(cm, omarchy::kMaxComputeGroupCountX),
                  1u);
            });
      }
      return;
    }
    auto fp_kernel = select_float_kernel(
        out.dtype(),
        omarchy::ComputeKernel::QmmFpF32,
        omarchy::ComputeKernel::QmmFpF16,
        omarchy::ComputeKernel::QmmFpBF16);
    for (size_t slice = 0; slice < batch; ++slice) {
      params.lhs_offset += slice == 0 ? 0u : lhs_step;
      params.rhs_offset += slice == 0 ? 0u : rhs_step;
      params.aux_offset += slice == 0 ? 0u : aux_step;
      params.output_offset += slice == 0 ? 0u : out_step;
      dispatch_qmm_out_rows(
          fp_encoder,
          out,
          bindings,
          params,
          [&](std::span<const omarchy::ComputeBinding> cb,
              const omarchy::ComputeParams& cp) {
            fp_encoder.dispatch_compute(
                fp_kernel,
                cb,
                cp,
                omarchy::compute_dispatch_group_count(cp.count));
          });
    }
    return;
  }
  const array& x = inputs[0];
  const array& w = inputs[1];
  const array& scales = inputs[2];
  const array& biases = inputs[3];
  // Both affine layouts are first-class: transpose=true reads the
  // packed w rows [batch, N, K * bits / 32] and computes x @ w.T;
  // transpose=false reads w columns [batch, K * bits / 32, N] and
  // computes x @ w. Batched weights (3D) arrive broadcast-materialized
  // from ops.cpp, so every batch slice is contiguous and pairs with an
  // x batch slice of matrix_m rows.
  if (bits_ != 2 && bits_ != 3 && bits_ != 4 && bits_ != 5 && bits_ != 6 &&
      bits_ != 8) {
    omarchy::unsupported(tag + " bits", out);
  }
  if (group_size_ != 32 && group_size_ != 64 && group_size_ != 128) {
    omarchy::unsupported(tag + " group size", out);
  }
  auto& encoder = omarchy::get_command_encoder(stream());
  require_float_dtype(tag, x, out, encoder);
  if (w.dtype() != uint32 || w.ndim() < 2 || w.ndim() > 3) {
    omarchy::unsupported(tag + " weight layout", out);
  }
  if (scales.dtype() != out.dtype() || biases.dtype() != out.dtype()) {
    // ops.cpp promotes x, scales, and biases to one affine dtype.
    omarchy::unsupported(tag + " scales dtype", out);
  }
  // mx.quantize always packs along the dequantized last axis, so the
  // two layouts derive shapes differently: transposed w is
  // [batch, N, Kp] with scales [batch, N, K / group_size];
  // non-transposed w is [batch, K, Np] with scales
  // [batch, K, N / group_size]; Np = N * bits / 32.
  int packed_cols = transpose_ ? w.shape(-1) : w.shape(-2);
  int n = transpose_ ? w.shape(-2) : w.shape(-1) * 32 / bits_;
  int scale_cols = scales.shape(-1);
  int scale_rows = scales.shape(-2);
  if (scales.ndim() != w.ndim() || scales.shape() != biases.shape()) {
    omarchy::unsupported(tag + " scales shape", out);
  }
  const char* q4_word_env = omarchy::env_str("MLX_OMARCHY_QMM_VEC_Q4_WORD");
  bool q4_g64_transpose = transpose_ && bits_ == 4 && group_size_ == 64;
  // Coopmat prefill formats: the shipped 4-bit group 64, plus 4-bit
  // group 32 and 8-bit groups 64 and 32 on the default routes
  // (qmm_coopmat_format_kernel). The shader walks k in 64-wide chunks,
  // so the group-32 formats need k % 64 == 0 (group 64 implies it).
  bool coopmat_format = q4_g64_transpose ||
      (transpose_ &&
       ((bits_ == 4 && group_size_ == 32) ||
        (bits_ == 8 && (group_size_ == 64 || group_size_ == 32))) &&
       x.shape(-1) % 64 == 0);
  bool use_q4_word =
      (q4_word_env == nullptr || std::strcmp(q4_word_env, "1") == 0) &&
      q4_g64_transpose;
  // The other transposed formats' word decode kernel (f16/bf16 subgroup
  // builds only) reads x through the same packed uvec4 view.
  bool use_word_format =
      (q4_word_env == nullptr || std::strcmp(q4_word_env, "1") == 0) &&
      transpose_ && !q4_g64_transpose &&
      ((bits_ == 4 && (group_size_ == 32 || group_size_ == 128)) ||
       (bits_ == 8 && (group_size_ == 64 || group_size_ == 32)));
  // Prefill coopmat eligibility, resolved before operand normalization so
  // a row-contiguous x view at an odd f16-element offset is materialized
  // into an aligned buffer instead of silently rerouting to the tile
  // kernel: the coopmat shader reads x as 32-bit word pairs
  // (x_slice = lhs_offset / 2), and the tile kernel's different
  // accumulation order changes generated tokens, so the route must not
  // depend on where the allocator placed the activation. Costs a few
  // integer ops on the aligned fast path; the copy fires only on the rare
  // unaligned view.
  static const bool coopmat_disabled =
      omarchy::env_flag("MLX_OMARCHY_NO_COOPMAT");
  // Scalar-FMA prefill route (shaders/qmm_fma.comp): no matrix unit, no
  // shared memory. Reserved for drivers whose cooperative-matrix route is
  // absent (gate at qmm_fma_reachable below); MLX_OMARCHY_NO_QMM_FMA=1
  // falls back to the shipped pick for A/B measurement.
  static const bool qmm_fma_disabled =
      omarchy::env_flag("MLX_OMARCHY_NO_QMM_FMA");
  // bf16 activations take the same kernel's bf16 build
  // (QmmPrefillFmaBF16) instead of the scalar 16x16 tile kernel;
  // MLX_OMARCHY_NO_QMM_FMA_BF16=1 restores the tile route for A/B.
  static const bool qmm_fma_bf16_disabled =
      omarchy::env_flag("MLX_OMARCHY_NO_QMM_FMA_BF16");
  const char* tile_env = omarchy::env_str("MLX_OMARCHY_QMM_TILE");
  bool tile_path = tile_env == nullptr || std::strcmp(tile_env, "0") != 0;
  const char* rb_env = omarchy::env_str("MLX_OMARCHY_QMM_TILE_RB");
  bool rb_enabled = rb_env == nullptr || std::strcmp(rb_env, "0") != 0;
  constexpr uint32_t kQmmCoopmatSharedBytes =
      (32u * 16u + 16u * 32u) * sizeof(float);
  const auto& coopmat_caps = encoder.device().capabilities();
  // The prefill coopmat shader emits an 8x8x8 fp32xfp32 matmad for both
  // output dtypes: the dequantized weights (B) are fp32 and the activations
  // (A) are widened to fp32 first. Take the route only when the device
  // advertised that exact shape (omarchy::qmm_prefill_coopmat_shape);
  // otherwise fall back to the register-blocked tile kernel below instead of
  // failing pipeline creation with VK_ERROR_UNKNOWN.
  const bool coopmat_shape_advertised = omarchy::cooperative_matrix_advertises(
      coopmat_caps.cooperative_matrix_shapes,
      omarchy::qmm_prefill_coopmat_shape());
  bool coopmat_reachable =
      tile_path && rb_enabled && coopmat_format &&
      (out.dtype() == float16 || out.dtype() == bfloat16) &&
      x.ndim() >= 2 && x.shape(-2) > 1 &&
      coopmat_caps.cooperative_matrix_f32_8 && coopmat_shape_advertised &&
      coopmat_caps.subgroup_size == 32u && !coopmat_disabled &&
      kQmmCoopmatSharedBytes <= coopmat_caps.max_compute_shared_memory_size;
  // 16x16x16 fp16-operand twin (shaders/qmm_coopmat.comp -DCMAT16): the
  // route for devices whose coopmat list has no fp32 8x8x8 shape but
  // lists the subgroup 16x16x16 fp16 x fp16 -> fp32 entry (what NVIDIA's
  // driver advertises). bf16-hybrid 4-bit group-64 transposed only: bf16
  // x stages as fp16 in shared and the dequantized B stores fp16, so the
  // output is not bit-equal to the fp32 routes - generated ids are the
  // measured contract. Device creation chains the cooperative-matrix
  // feature behind an advertised bf16 subgroup shape, so
  // cooperative_matrix_bf16 is the extension-enabled gate here.
  constexpr uint32_t kQmmCoopmat16SharedBytes =
      (32u * 16u + 16u * 32u) * 2u + 2u * 16u * 16u * 4u;
  const bool coopmat16_shape_advertised =
      omarchy::cooperative_matrix_advertises(
          coopmat_caps.cooperative_matrix_shapes,
          omarchy::qmm_prefill_coopmat_shape_f16x16());
  bool coopmat16_reachable =
      !coopmat_reachable && tile_path && rb_enabled && q4_g64_transpose &&
      out.dtype() == bfloat16 && x.ndim() >= 2 && x.shape(-2) > 1 &&
      coopmat_caps.cooperative_matrix_bf16 && coopmat16_shape_advertised &&
      (coopmat_caps.subgroup_size == 32u ||
       coopmat_caps.subgroup_size_32_admitted_max_wg >= 64u) &&
      !coopmat_disabled &&
      kQmmCoopmat16SharedBytes <= coopmat_caps.max_compute_shared_memory_size;
  // Intel/ANV-shaped coopmat16 twin (shaders/qmm_coopmat16_xe.comp):
  // same bf16-operand contract as QmmPrefillIntelBF16 on the 8x16x16
  // bf16 x bf16 -> f32 shape ANV advertises on Xe2 (BMG). x stages
  // through shared, so unlike QmmPrefillIntelBF16 the tile height needs
  // no m alignment - this variant covers the matrix_m shapes the Intel
  // gate rejects, on top of being the literal "QmmPrefillCoopmat16"
  // route for a driver whose
  // shape list has no M16 entry. Ordered after both the Intel direct
  // route (returns above) and the NVIDIA CMAT16 route so parts
  // advertising more than one 16-family shape keep the measured pick.
  bool qmm_xe16_reachable = false;
#ifdef MLX_OMARCHY_BF16_DIRECT
  // MLX_OMARCHY_NO_QMM_XE16=1 restores the shipped pick for A/B.
  static const bool qmm_xe16_disabled =
      omarchy::env_flag("MLX_OMARCHY_NO_QMM_XE16");
  constexpr uint32_t kQmmCoopmat16XeSharedBytes =
      (16u * 16u + 16u * 32u) * 2u + 2u * 8u * 16u * 4u;
  const bool qmm_xe16_shape_advertised =
      omarchy::cooperative_matrix_advertises(
          coopmat_caps.cooperative_matrix_shapes,
          omarchy::qmm_prefill_coopmat16_xe_shape());
  qmm_xe16_reachable =
      !qmm_xe16_disabled &&
      !coopmat_reachable && !coopmat16_reachable && tile_path &&
      rb_enabled && q4_g64_transpose && out.dtype() == bfloat16 &&
      x.ndim() >= 2 && x.shape(-2) > 1 &&
      x.shape(-1) % 64 == 0 &&
      coopmat_caps.cooperative_matrix_bf16 && qmm_xe16_shape_advertised &&
      coopmat_caps.subgroup_size == 32u &&
      coopmat_caps.max_compute_work_group_invocations >= 64u &&
      coopmat_caps.max_compute_work_group_size[0] >= 64u &&
      !coopmat_disabled &&
      kQmmCoopmat16XeSharedBytes <=
          coopmat_caps.max_compute_shared_memory_size;
#endif
  bool qmm_fma_reachable = false;
  // Driver split, measured (receipts/2026-09-12-prefill-fma-qualify): the
  // scalar-FMA kernel loses to the 8x8x8 cooperative-matrix route wherever
  // that route exists (fork: 545.6 vs 1034.6 GFLOP/s at the dominant
  // gate_up cell) and doubles the shipped tile fallback where it does not
  // (stock Mesa has no cooperative-matrix extension: 545.5 vs 275.6). The
  // FMA route is therefore only the non-coopmat driver's prefill path; on
  // a coopmat-capable driver the dispatch falls through to the shipped
  // cooperative-matrix pick by name and the FMA kernels stay reserved.
  if (!qmm_fma_disabled && !coopmat_reachable && !coopmat16_reachable &&
      !qmm_xe16_reachable &&
      tile_path && rb_enabled && q4_g64_transpose &&
      (out.dtype() == float16 ||
       (out.dtype() == bfloat16 && !qmm_fma_bf16_disabled)) &&
      x.ndim() >= 2 && x.shape(-2) > 1) {
    int fma_k = x.shape(-1);
    int fma_n = transpose_ ? w.shape(-2) : w.shape(-1) * 32 / bits_;
    qmm_fma_reachable = (fma_k % 8 == 0) && (fma_n % 2 == 0);
  }
  // Short-pass GEMV candidate (MLX_OMARCHY_QMV_SMALL_T): a batch-1 bf16
  // [1, T, K] x with 2 <= T <= the env limit against one 2D 4-bit group-64
  // transposed weight. Resolved before normalization because the GEMV reads
  // x through the same 16-byte uvec4 view as the single-row route.
  int small_t_requested = qmv_small_t_max_rows();
  if (small_t_requested < 0) {
    // Unset: per-part default (omarchy::qmv_small_t_default_part, device.h).
    small_t_requested = omarchy::qmv_small_t_default_part(
        encoder.device().capabilities().device_name);
  }
  const int small_t_max = qmv_small_t_device_cap(encoder, small_t_requested);
  const int small_t_rows = x.ndim() >= 2 ? x.shape(-2) : 1;
  bool small_t_candidate = small_t_max >= 2 && use_q4_word &&
      out.dtype() == bfloat16 && small_t_rows >= 2 &&
      small_t_rows <= small_t_max &&
      x.size() == static_cast<size_t>(small_t_rows) * x.shape(-1) &&
      w.ndim() == 2 && scales.ndim() == 2 && biases.ndim() == 2 &&
      decode_path_override("MLX_OMARCHY_QMV_BATCH") != 0;
  // The f16 Q4 shader reads eight halves as one uvec4. Materialize only the
  // rare row-contiguous view whose element offset is not 16-byte aligned;
  // the coopmat word-pair reader extends the same rule to a 2-byte
  // alignment (an even f16 element offset).
  bool packed_q4_x = (use_q4_word || use_word_format) &&
      (out.dtype() == float16 || out.dtype() == bfloat16) &&
      (x.ndim() < 2 || x.shape(-2) == 1 || small_t_candidate);
  // 6-bit streaming decode (shaders/qmm_vec6.comp): transposed f16 or bf16
  // weights read x through uvec4 loads, so a view must start 16-byte aligned.
  static const bool qmm6_stream_disabled =
      omarchy::env_flag("MLX_OMARCHY_NO_QMM6_STREAM");
  bool qmm6_stream = !qmm6_stream_disabled && bits_ == 6 && transpose_ &&
      (out.dtype() == float16 || out.dtype() == bfloat16);
  bool x_dense = x.flags().row_contiguous &&
      (!packed_q4_x || x.offset() % (8 * x.itemsize()) == 0) &&
      (!qmm6_stream || x.offset() % (8 * x.itemsize()) == 0) &&
      (!coopmat_reachable || x.offset() % (2 * x.itemsize()) == 0) &&
      (!coopmat16_reachable || x.offset() % (2 * x.itemsize()) == 0) &&
      (!qmm_fma_reachable || x.offset() % (8 * x.itemsize()) == 0);
  std::optional<array> x_temp;
  std::optional<array> w_temp;
  std::optional<array> scales_temp;
  std::optional<array> biases_temp;
  const array& x_d = ensure_dense(x, x_dense, x_temp, encoder, stream());

  const array& w_d =
      ensure_dense(w, w.flags().row_contiguous, w_temp, encoder, stream());
  const array& scales_d = ensure_dense(
      scales, scales.flags().row_contiguous, scales_temp, encoder, stream());
  const array& biases_d = ensure_dense(
      biases, biases.flags().row_contiguous, biases_temp, encoder, stream());
  // A rank-1 x is the 1D qvm form: one row against the whole weight,
  // and the flat [n] output writes exactly like the [1, n] dispatch.
  int k = x.shape(-1);
  int m = x.ndim() >= 2 ? x.shape(-2) : 1;
  size_t batch = x.size() / (static_cast<int64_t>(m) * k);
  // out is x-shaped with the last axis replaced by n; a 2D w (or 2D
  // scales) is shared across the x batch, 3D operands pair one slice
  // per batch index. The w words per slice are shape(-2) * shape(-1)
  // in both layouts, so only the derived inner/outer pairings and the
  // output size need checking.
  int packed_inner =
      transpose_ ? w.shape(-1) * 32 / bits_ : w.shape(-2);
  if (packed_inner != k ||
      scale_cols * group_size_ != (transpose_ ? k : n) ||
      scale_rows != (transpose_ ? n : k) ||
      out.size() != batch * static_cast<size_t>(m) *
              static_cast<size_t>(n)) {
    omarchy::unsupported(tag + " shape", out);
  }
  // The bf16 non-transposed tile routes diverge from the dense bf16
  // matmul reference by one output ULP (2^-9 at the relevant magnitude;
  // upstream tolerance 1.5e-3) on the K <= 128 shapes (up to two 64-wide
  // reduction blocks; K = 256 and K >= 512 pass, as do the m == 1 vec
  // route and bits 2). Those shapes are the backward-of-quantized-linear
  // (dx) leg of LoRA fine-tuning on small-out projections, so they are
  // served by composing the existing GPU kernels: the affine Dequant
  // kernel materializes w and the dense matmul kernel contracts dy
  // against it, making the accumulation order the dense reference the
  // sweep pins. MLX_OMARCHY_NO_QMM_NT_COMPOSED=1 restores the named
  // refusal for A/B measurement.
  if (out.dtype() == bfloat16 && !transpose_ && m > 1 && bits_ != 2 &&
      k <= 128) {
    static const bool qmm_nt_composed_disabled =
        omarchy::env_flag("MLX_OMARCHY_NO_QMM_NT_COMPOSED");
    if (qmm_nt_composed_disabled) {
      omarchy::unsupported(tag + " bf16 non-transposed tile", out);
    }
    if (out.size() == 0) {
      out.set_data(allocate_omarchy(out.nbytes()));
      return;
    }
    Shape deq_shape = w_d.shape();
    deq_shape.back() = n;
    if (x_d.ndim() != w_d.ndim()) {
      // A rank-3 x with a shared 2D weight broadcasts one dequantized
      // matrix across the batch.
      deq_shape.insert(deq_shape.begin(), 1);
    }
    array deq(std::move(deq_shape), out.dtype(), nullptr, {});
    dispatch_affine_dequantize(
        tag, w_d, scales_d, biases_d, deq, bits_, group_size_, stream());
    encoder.add_temporary(deq);
    dispatch_matmul(tag, {x_d, deq}, out, 1.0f, 0.0f, false, stream());
    return;
  }

  // Two-pass bf16 prefill (MLX_OMARCHY_QMM_BF16W, read live): a bf16
  // 4-bit/group-64 transposed product with enough rows
  // (omarchy::qmm_bf16w_rows_ok) against one 2D weight dequantizes the
  // weight to bf16 with the affine Dequant kernel and contracts x with it
  // through the dense bf16 matmul. The weight is rounded to bf16 before the
  // product, as the Metal backend does (QuantizedBlockLoader stores T tiles
  // for the MMA), so the output is not bit-equal to the single-kernel route,
  // which keeps the dequantized weight in float32. The dequantized weight is
  // an encoder temporary: its buffer returns to the allocator cache when the
  // batch completes, and the next call of the same shape reuses it. Unset
  // follows omarchy::qmm_bf16w_default_part, 0 keeps the single-kernel
  // route, any other non-empty value selects the two-pass route where it
  // applies. Only where the cooperative-matrix qmm route is reachable, so
  // the dense product has its cooperative-matrix kernel.
  if (coopmat_reachable && transpose_ && bits_ == 4 && group_size_ == 64 &&
      out.dtype() == bfloat16 && x_d.dtype() == bfloat16 &&
      w_d.ndim() == 2 && scales_d.ndim() == 2 && biases_d.ndim() == 2 &&
      x_d.ndim() >= 2 && out.size() > 0 &&
      omarchy::qmm_bf16w_rows_ok(batch * static_cast<size_t>(m),
          static_cast<size_t>(n), static_cast<size_t>(k))) {
    const int bf16w_env = decode_path_override("MLX_OMARCHY_QMM_BF16W");
    if (bf16w_env > 0 ||
        (bf16w_env < 0 &&
            omarchy::qmm_bf16w_default_part(coopmat_caps))) {
      array deq(Shape{n, k}, bfloat16, nullptr, {});
      dispatch_affine_dequantize(
          tag, w_d, scales_d, biases_d, deq, bits_, group_size_, stream());
      encoder.add_temporary(deq);
      // [.., K, N] column-major view of the [N, K] weight, leading size-1
      // axes to match x's rank; the matmul broadcasts them over x's batch.
      Shape view_shape(x_d.ndim(), 1);
      Strides view_strides(x_d.ndim(), static_cast<int64_t>(n) * k);
      view_shape[x_d.ndim() - 2] = k;
      view_shape[x_d.ndim() - 1] = n;
      view_strides[x_d.ndim() - 2] = 1;
      view_strides[x_d.ndim() - 1] = k;
      array deq_t(std::move(view_shape), bfloat16, nullptr, {});
      deq_t.copy_shared_buffer(
          deq, view_strides, {true, false, true}, deq.size(), 0);
      encoder.add_temporary(deq_t);
      dispatch_matmul(tag, {x_d, deq_t}, out, 1.0f, 0.0f, false, stream());
      return;
    }
  }

  out.set_data(allocate_omarchy(out.nbytes()));
  if (out.size() == 0) {
    return;
  }


  // Push-constant routing for the qmm shaders: operation carries bits,
  // reduce_size the group size, shape[0] the batch count, flags bit 0
  // the non-transposed weight layout (see shaders/qmm.comp).
  uint64_t total =
      static_cast<uint64_t>(batch) * static_cast<uint64_t>(m) *
      static_cast<uint64_t>(n);
  omarchy::ComputeParams params;
  params.count = checked_u32(total, tag, out);
  params.operation = static_cast<uint32_t>(bits_);
  params.reduce_size = static_cast<uint32_t>(group_size_);
  params.output_size = params.count;
  params.lhs_offset = checked_item_offset(x_d, x_d.size(), tag, out);
  params.rhs_offset = checked_item_offset(w_d, w_d.size(), tag, out);
  params.aux_offset = checked_item_offset(scales_d, scales_d.size(), tag, out);
  params.aux_size = checked_item_offset(biases_d, biases_d.size(), tag, out);
  params.matrix_m = checked_u32(m, tag, out);
  params.matrix_n = checked_u32(n, tag, out);
  params.matrix_k = checked_u32(k, tag, out);
  params.output_offset = checked_item_offset(out, out.size(), tag, out);
  params.shape[0] = checked_u32(batch, tag, out);
  // A 2D w or 2D scales is shared across the x batch (stride 0);
  // broadcast 3D operands pair one slice per batch index.
  params.shape[1] =
      checked_u32(w.ndim() == 3 ? w_d.size() / batch : 0, tag, out);
  params.shape[2] =
      checked_u32(scales.ndim() == 3 ? scales_d.size() / batch : 0, tag, out);
  params.flags = transpose_ ? 0u : 1u;
  std::array<omarchy::ComputeBinding, 5> bindings{
      binding(x_d),
      binding(w_d),
      binding(scales_d),
      binding(biases_d),
      binding(out)};
  // DecodeGemv dispatch: when lhs has a single row, the per-row GEMV
  // path replaces the 16x16 tile. The subgroup-reduction variant is
  // picked when the device reports subgroupSize == 32 AND the ARITHMETIC
  // subgroup feature bit is set, both queried at device init and held
  // on the capability report. The default fall-through path is the
  // general Qmm kernel (unaffected by this addition).
  //
  // The subgroup variant replaces the five-round workgroup-shared
  // tree with one subgroupAdd per 32-lane slot. The microbenchmark
  // tools/subgroup-bench decides whether the trade pays; if the
  // device lacks subgroup support, this gate is a no-op and the
  // general path runs unchanged. See PROTOCOL.md for the keep rule.
  //
  // Gemv group count: COLUMNS_PER_GROUP output columns per workgroup,
  // matching the lane split in shaders/qmm_vec.comp.
  constexpr uint32_t kGemvColumnsPerGroup = 8u;
  auto n_groups_qmm_vec = (params.matrix_n + kGemvColumnsPerGroup - 1u) /
      kGemvColumnsPerGroup;
  // The 8-row kernel re-reads the weights once per 8-row block, so beyond 32
  // rows the coopmat and tile prefill routes below keep the work.
  if (qmm6_stream && batch == 1u && w.ndim() == 2 && scales.ndim() == 2 &&
      biases.ndim() == 2 && params.matrix_m <= 32u) {
    const auto& caps6 = encoder.device().capabilities();
    bool sg32 =
        (caps6.subgroup_size == 32u ||
         caps6.subgroup_size_32_admitted_max_wg >= 256u) &&
        (caps6.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0;
    omarchy::capsim::require_backed(
        encoder.device(),
        caps6,
        sg32,
        "QmmVec6*",
        "subgroup_size==32||pin32_wg>=256 + subgroup_ops_mask[ARITHMETIC]",
        ((encoder.device().hardware_capabilities().subgroup_size == 32u ||
          encoder.device()
                  .hardware_capabilities()
                  .subgroup_size_32_admitted_max_wg >= 256u) &&
         (encoder.device().hardware_capabilities().subgroup_operations &
          VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0));
    if (sg32) {
      bool one_row = params.matrix_m == 1u;
      bool bf16 = out.dtype() == bfloat16;
      auto stream_kernel = one_row
          ? (bf16 ? omarchy::ComputeKernel::QmmVec6C4R1BF16
                  : omarchy::ComputeKernel::QmmVec6C4R1F16)
          : (bf16 ? omarchy::ComputeKernel::QmmVec6C1R8BF16
                  : omarchy::ComputeKernel::QmmVec6C1R8F16);
      uint32_t cols_per_group = one_row ? 32u : 8u;
      uint32_t rows_per_group = one_row ? 1u : 8u;
      uint32_t column_groups =
          (params.matrix_n + cols_per_group - 1u) / cols_per_group;
      if (column_groups <= omarchy::kMaxComputeGroupCountX) {
        dispatch_qmm_out_rows(
            encoder,
            out,
            bindings,
            params,
            [&](std::span<const omarchy::ComputeBinding> cb,
                const omarchy::ComputeParams& cp) {
              encoder.dispatch_compute(
                  stream_kernel,
                  cb,
                  cp,
                  column_groups,
                  (cp.matrix_m + rows_per_group - 1u) / rows_per_group,
                  1u);
            });
        return;
      }
    }
  }
  if (params.matrix_m == 1u) {
    const auto& caps = encoder.device().capabilities();
    // DEC-45: the subgroup word kernels assume 32-lane subgroups; a
    // device reporting another native size takes them only under the
    // requiredSubgroupSize = 32 pin (create_pipeline), admitted for the
    // family's 256-lane workgroups here.
    bool subgroup_ready =
        (caps.subgroup_size == 32u ||
         caps.subgroup_size_32_wide_admitted ||
         caps.subgroup_size_32_admitted_max_wg >= 256u) &&
        (caps.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0;
    omarchy::capsim::require_backed(
        encoder.device(),
        caps,
        subgroup_ready,
        "QmmVec*Subgroup*",
        "subgroup_size==32||32-wide||pin32_wg>=256+subgroup_ops_mask[ARITHMETIC]",
        ((encoder.device().hardware_capabilities().subgroup_size == 32u ||
          encoder.device().hardware_capabilities()
              .subgroup_size_32_wide_admitted ||
          encoder.device()
                  .hardware_capabilities()
                  .subgroup_size_32_admitted_max_wg >= 256u) &&
         (encoder.device().hardware_capabilities().subgroup_operations &
          VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0));
    // 4-bit group-128 decode GEMV: the shipped word-format fast path only
    // covers group 64/32, so group-128 fell to the generic affine vec
    // kernel (runtime shift/mask unpack), ~6x slower (18 vs ~110 GB/s on
    // G16S). Route it to the same constant-shift word kernel built with
    // QGROUP=128 (scale/bias stride K/128); bindings and params are the
    // group-64 path's.
    // The documented MLX_OMARCHY_QMM_VEC_Q4_WORD=0 off-switch must reach the
    // group-128 route too, so the gate checks use_word_format like the
    // group-64 selection below.
    if (use_word_format && subgroup_ready && transpose_ && bits_ == 4 &&
        group_size_ == 128 &&
        out.dtype() == bfloat16 && w.ndim() == 2 && scales.ndim() == 2 &&
        biases.ndim() == 2 && params.matrix_k % 128u == 0u &&
        n_groups_qmm_vec <= omarchy::kMaxComputeGroupCountX) {
      if (omarchy::env_str("MLX_OMARCHY_TRACE_QMM_VEC")) {
        std::fprintf(
            stderr, "[qmm_vec] QmmVecQ4WordSubgroupBF16G128 dispatched\n");
      }
      encoder.dispatch_compute(
          omarchy::ComputeKernel::QmmVecQ4WordSubgroupBF16G128,
          bindings,
          params,
          n_groups_qmm_vec,
          1u,
          1u);
      return;
    }
    // Eligibility was computed before dense normalization because the packed
    // f16 input view also requires a 16-byte-aligned x row.
    auto vec_kernel = subgroup_ready
        ? select_float_kernel(
              out.dtype(),
              use_q4_word
                  ? omarchy::ComputeKernel::QmmVecQ4WordSubgroupF32
                  : omarchy::ComputeKernel::QmmVecSubgroupF32,
              use_q4_word
                  ? omarchy::ComputeKernel::QmmVecQ4WordSubgroupF16
                  : omarchy::ComputeKernel::QmmVecSubgroupF16,
              use_q4_word
                  ? omarchy::ComputeKernel::QmmVecQ4WordSubgroupBF16
                  : omarchy::ComputeKernel::QmmVecSubgroupBF16)
        : select_float_kernel(
              out.dtype(),
              use_q4_word ? omarchy::ComputeKernel::QmmVecQ4WordF32
                          : omarchy::ComputeKernel::QmmVecF32,
              use_q4_word ? omarchy::ComputeKernel::QmmVecQ4WordF16
                          : omarchy::ComputeKernel::QmmVecF16,
              use_q4_word ? omarchy::ComputeKernel::QmmVecQ4WordBF16
                          : omarchy::ComputeKernel::QmmVecBF16);
    if (use_word_format && subgroup_ready &&
        (out.dtype() == float16 || out.dtype() == bfloat16) &&
        !(bits_ == 4 && group_size_ == 128)) {
      // Group 128 never reaches this override: bf16 took the dedicated
      // QmmVecQ4WordSubgroupBF16G128 route above and returned, and f16 has
      // no group-128 word build, so it must keep the generic subgroup vec
      // kernel instead of the group-32 word kernels selected here.
      vec_kernel = qmm_vec_word_format_kernel(
          out.dtype() == bfloat16, bits_, group_size_);
    }
    // Batch-shared GEMV: a [B, 1, K] decode batch (B <= 4) against one 2D
    // weight reads each weight word once per block instead of once per row;
    // every row keeps the single-row chain. On by default since 2026-10-07
    // (16-inch M1 Max: BatchGenerator B=4 27.4 -> 25.6 ms/step, oMLX c4 +3.3%, row
    // digests unchanged); MLX_OMARCHY_QMV_BATCH=0 (read live) restores the
    // per-row kernel.
    if (decode_path_override("MLX_OMARCHY_QMV_BATCH") != 0 &&
        vec_kernel == omarchy::ComputeKernel::QmmVecQ4WordSubgroupBF16 &&
        batch >= 2u && batch <= 4u && transpose_ && w.ndim() == 2 &&
        scales.ndim() == 2 && biases.ndim() == 2) {
      vec_kernel = omarchy::ComputeKernel::QmmVecQ4WordSubgroupBatch4BF16;
    }
    uint32_t qmm_groups = n_groups_qmm_vec;
    if (vec_kernel == omarchy::ComputeKernel::QmmVecQ4WordSubgroupBF16) {
      const auto& geometry = qmm_geometry();
      if (!geometry.word_w2 || (params.rhs_offset % 2u == 0u &&
          (params.shape[1] % 2u == 0u))) {
        if (geometry.word_n_max != 0u &&
            params.matrix_n > geometry.word_n_max &&
            geometry.word_wide != omarchy::ComputeKernel::Count) {
          vec_kernel = geometry.word_wide;
          qmm_groups =
              (params.matrix_n + geometry.wide_columns - 1u) / geometry.wide_columns;
        } else {
          vec_kernel = geometry.word;
          qmm_groups = (params.matrix_n + geometry.columns - 1u) / geometry.columns;
        }
        if (params.rhs_offset % 2u == 0u && (params.shape[1] % 2u == 0u) &&
            (params.matrix_n >= 2048u ||
             (params.matrix_n <= 64u && (params.matrix_k % 512u == 0u) &&
              (params.matrix_n % 8u == 0u) &&
              omarchy::qmm_g14c_fast_only_default_part(
                  encoder.device().capabilities().device_name)))) {
          const auto& w_caps = encoder.device().capabilities();
          const char* wr2s4_env = omarchy::env_str("MLX_OMARCHY_WORD_R2S4");
          const bool wr2s4_want =
              (wr2s4_env != nullptr && wr2s4_env[0] != '\0')
                  ? (std::strcmp(wr2s4_env, "0") != 0)
                  : omarchy::qmm_word_r2s4_default(w_caps.device_name);
          if (wr2s4_want &&
              vec_kernel !=
                  omarchy::ComputeKernel::QmmVecQ4WordSubgroupBF16R1S8W2 &&
              w_caps.max_compute_work_group_invocations >= 128u &&
              w_caps.max_compute_work_group_size[0] >= 128u) {
            const bool fo = (params.matrix_k % 512u == 0u) &&
                (params.matrix_n % 8u == 0u) &&
                omarchy::qmm_g14c_fast_only_default_part(w_caps.device_name);
            const char* wb1_env = omarchy::env_str("MLX_OMARCHY_WORD_B1");
            const bool wb1_allow =
                (wb1_env == nullptr || wb1_env[0] == '\0' ||
                 std::strcmp(wb1_env, "0") != 0);
            if (fo && batch == 1u && wb1_allow) {
              vec_kernel = omarchy::ComputeKernel::
                  QmmVecQ4WordSubgroupBF16R2S4W2FastB1;
            } else {
              vec_kernel = fo
                  ? omarchy::ComputeKernel::QmmVecQ4WordSubgroupBF16R2S4W2Fast
                  : omarchy::ComputeKernel::QmmVecQ4WordSubgroupBF16R2S4W2;
            }
            qmm_groups = (params.matrix_n + 7u) / 8u;
          }
        }
        if (vec_kernel ==
                omarchy::ComputeKernel::QmmVecQ4WordSubgroupBF16R1S8W2 &&
            params.matrix_k % 512u == 0u && params.matrix_n % 8u == 0u &&
            (params.rhs_offset & 1u) == 0u && (params.shape[1] & 1u) == 0u &&
            omarchy::qmm_g14c_fast_only_default_part(
                encoder.device().capabilities().device_name)) {
          const char* wb1_env = omarchy::env_str("MLX_OMARCHY_WORD_B1");
          const bool wb1_allow =
              (wb1_env == nullptr || wb1_env[0] == 0 ||
               std::strcmp(wb1_env, "0") != 0);
          vec_kernel = (batch == 1u && wb1_allow)
              ? omarchy::ComputeKernel::QmmVecQ4WordSubgroupBF16R1S8W2FastB1
              : omarchy::ComputeKernel::QmmVecQ4WordSubgroupBF16R1S8W2Fast;
        }
        if (vec_kernel ==
                omarchy::ComputeKernel::QmmVecQ4WordSubgroupBF16R2S8W2 &&
            params.matrix_k % 512u == 0u && params.matrix_n % 8u == 0u &&
            (params.rhs_offset & 1u) == 0u && (params.shape[1] & 1u) == 0u &&
            omarchy::qmm_fast_only_default_part(
                encoder.device().capabilities().device_name)) {
          vec_kernel =
              omarchy::ComputeKernel::QmmVecQ4WordSubgroupBF16R2S8W2Fast;
          if (batch == 1u && params.matrix_n >= 65536u &&
              params.matrix_k >= 4096u &&
              caps.max_compute_work_group_invocations >= 512u &&
              caps.max_compute_work_group_size[0] >= 512u &&
              omarchy::qmm_lm_r2s16_midsb_default_part(caps.device_name)) {
            vec_kernel = omarchy::ComputeKernel::
                QmmVecQ4WordSubgroupBF16R2S16W2FastMidsbB1;
            qmm_groups = (params.matrix_n + 31u) / 32u;
          }
        }
      }
    }
    encoder.dispatch_compute(
        vec_kernel,
        bindings,
        params,
        std::min(qmm_groups, omarchy::kMaxComputeGroupCountX),
        1u,
        1u);
    return;
  }
  // Tensor/MMA row routing (MLX_OMARCHY_QMM_MMA_ROWS, default off, read
  // live): the upstream affine qmv_mma dispatch (mlx PR #4890) sends
  // multi-row quantized matvecs to the tensor-core kernel instead of the
  // per-row chain once the tile's fixed dispatch cost is amortized. Our
  // analog: with the flag set, a non-batched bf16 4-bit group-64
  // transposed product with 4..16 activation rows passing the
  // upstream-shaped gate (K >= 512 and K % 128 == 0, N >= 512 and
  // N % 16 == 0, N*K >= 2^21) skips the short-pass GEMV and the small-row
  // chain and falls straight into the tile path, where the
  // cooperative-matrix route with its alignment and capsim checks applies
  // exactly as it does for large M. The gate requires coopmat_reachable,
  // so a device without the 8x8x8 route keeps today's routing. The tile's
  // accumulation order differs from the row chain, so outputs are not
  // bit-identical across the flag; the flag exists to arm that A/B.
  const bool qmm_mma_rows =
      decode_path_override("MLX_OMARCHY_QMM_MMA_ROWS") > 0 &&
      use_q4_word && transpose_ && out.dtype() == bfloat16 &&
      batch == 1u && w.ndim() == 2 && scales.ndim() == 2 &&
      biases.ndim() == 2 && coopmat_reachable &&
      params.matrix_m >= 4u && params.matrix_m <= 16u &&
      params.matrix_k >= 512u && (params.matrix_k % 128u) == 0u &&
      params.matrix_n >= 512u && (params.matrix_n % 16u) == 0u &&
      static_cast<uint64_t>(params.matrix_n) * params.matrix_k >=
          (uint64_t{1} << 21);
  // Short-pass GEMV (MLX_OMARCHY_QMV_SMALL_T, default off): the rows of a
  // batch-1 [1, T, K] x sit at the same strides as a [T, 1, K] decode batch,
  // so the pass runs as one batch-shared GEMV of T <= 4 rows. Each row keeps
  // the single-row chain bit for bit (tests/omarchy/test_qmv_batch.cpp).
  if (!qmm_mma_rows && small_t_candidate && batch == 1u && transpose_ &&
      params.matrix_n <= omarchy::kMaxComputeGroupCountX * kGemvColumnsPerGroup) {
    const auto& caps = encoder.device().capabilities();
    bool subgroup_ready =
        (caps.subgroup_size == 32u ||
         caps.subgroup_size_32_wide_admitted ||
         caps.subgroup_size_32_admitted_max_wg >= 256u) &&
        (caps.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0;
    omarchy::capsim::require_backed(
        encoder.device(),
        caps,
        subgroup_ready,
        "QmmVec*Subgroup*",
        "subgroup_size==32||32-wide||pin32_wg>=256+subgroup_ops_mask[ARITHMETIC]",
        ((encoder.device().hardware_capabilities().subgroup_size == 32u ||
          encoder.device().hardware_capabilities()
              .subgroup_size_32_wide_admitted ||
          encoder.device()
                  .hardware_capabilities()
                  .subgroup_size_32_admitted_max_wg >= 256u) &&
         (encoder.device().hardware_capabilities().subgroup_operations &
          VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0));
    if (subgroup_ready) {
      // A 5-to-8-row pass fits one 8-row dispatch on a part whose cap is 8,
      // which reads the weight stream once instead of twice (two 4-row
      // blocks). Each row still matches the single-row chain, because the
      // batch-8 shader runs the same per-row chain as the batch-4 shader.
      // MLX_OMARCHY_QMV_BATCH8=0 keeps 4-row blocks.
      const bool batch8 = params.matrix_m > 4u &&
          qmv_small_t_device_cap(encoder, 8) >= 8 &&
          decode_path_override("MLX_OMARCHY_QMV_BATCH8") != 0;
      const uint32_t kBlockRows = batch8 ? 8u : 4u;
      const omarchy::ComputeKernel block_kernel = batch8
          ? omarchy::ComputeKernel::QmmVecQ4WordSubgroupBatch8BF16
          : omarchy::ComputeKernel::QmmVecQ4WordSubgroupBatch4BF16;
      for (uint32_t row = 0u; row < params.matrix_m; row += kBlockRows) {
        uint32_t rows = std::min(kBlockRows, params.matrix_m - row);
        omarchy::ComputeParams block = params;
        block.count = rows * params.matrix_n;
        block.matrix_m = 1u;
        block.shape[0] = rows;
        block.lhs_offset = params.lhs_offset + row * params.matrix_k;
        block.output_offset = params.output_offset + row * params.matrix_n;
        encoder.dispatch_compute(
            block_kernel,
            bindings,
            block,
            n_groups_qmm_vec,
            1u,
            1u);
      }
      return;
    }
  }
  // Small-row decode: an [R, K] activation with 2 <= R <= 4 against one 2D
  // weight reads each weight word once per block instead of once per row;
  // every row keeps the single-row chain (same pattern as the batch-shared
  // GEMV above, rows strided by K in one activation instead of batch
  // slices). Narrowed to R <= 4 (measured 2026-11-15, jwm1 G13G): the
  // scalar-FMA row chain loses to the coopmat tile at R >= 8, so wider
  // rows keep the tile path. On by default; MLX_OMARCHY_QMM_ROWS=0
  // (read live) restores the tile path. Bit-identity with the single-row
  // kernel is pinned by the rowbatch doctest; the failing-first benchmark
  // is spike-qmv-target.py (line 892). Alignment: every row's uvec4 x loads
  // need a 16-byte-aligned row base, so the base sits on an 8-element
  // boundary and K is a multiple of 8 (the single-row kernel shares the K
  // rule through words_per_row; the base rule is new because rows stride by
  // K here). Unaligned views fall through to the tile path.
  if (!qmm_mma_rows &&
      decode_path_override("MLX_OMARCHY_QMM_ROWS") != 0 && use_q4_word &&
      out.dtype() == bfloat16 && transpose_ && batch == 1u &&
      w.ndim() == 2 && scales.ndim() == 2 && biases.ndim() == 2 &&
      params.matrix_m >= 2u && params.matrix_m <= 4u &&
      (params.matrix_k % 8u) == 0u && (params.lhs_offset % 8u) == 0u) {
    const auto& caps_rows = encoder.device().capabilities();
    bool sg32_rows =
        (caps_rows.subgroup_size == 32u ||
         caps_rows.subgroup_size_32_admitted_max_wg >= 128u) &&
        (caps_rows.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0;
    if (sg32_rows) {
      omarchy::capsim::require_backed(
          encoder.device(),
          caps_rows,
          sg32_rows,
          "QmmVecRows8SubgroupBF16",
          "subgroup_size==32||pin32_wg>=128 + subgroup_ops_mask[ARITHMETIC]",
          ((encoder.device().hardware_capabilities().subgroup_size == 32u ||
            encoder.device()
                    .hardware_capabilities()
                    .subgroup_size_32_admitted_max_wg >= 128u) &&
           (encoder.device().hardware_capabilities().subgroup_operations &
            VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0));
      auto rows_params = params;
      encoder.dispatch_compute(
          omarchy::ComputeKernel::QmmVecQ4WordSubgroupRows8BF16,
          bindings,
          rows_params,
          std::min(n_groups_qmm_vec, omarchy::kMaxComputeGroupCountX),
          1u,
          1u);
      return;
    }
  }
  if (tile_path) {
    // bf16-activation scalar-FMA prefill: the bf16 build of the f16 FMA
    // kernel, wherever the cooperative route is not reachable for this
    // call (qmm_fma_reachable above requires !coopmat_reachable, which
    // also covers a cooperative-matrix device whose subgroup size, shared
    // memory or MLX_OMARCHY_NO_COOPMAT rules the route out), so the
    // coopmat block below is unaffected. Same alignment, grid and
    // contraction-class split as the f16 route.
#ifdef MLX_OMARCHY_BF16_DIRECT
    // The kernel's global A-tile loads read whole 16-row blocks, so the
    // route only takes calls whose matrix_m is a multiple of the tile
    // height; other rows keep the FMA path below. !coopmat_disabled
    // keeps MLX_OMARCHY_NO_COOPMAT a kill switch for this route too.
    // qmm_intel_default_part is default-on for the measured Intel Arc
    // parts only, so Apple and NVIDIA paths are unchanged; the
    // shape/subgroup gate below still confines actual dispatch.
    if (rb_enabled && out.dtype() == bfloat16 &&
        omarchy::qmm_intel_default_part(coopmat_caps.device_name) &&
        !coopmat_disabled && !coopmat_reachable && q4_g64_transpose &&
        x.ndim() >= 2 && x.shape(-2) > 1 && (params.matrix_k % 64u) == 0u &&
        (params.matrix_m % 16u) == 0u) {
      const auto& icaps = encoder.device().capabilities();
      omarchy::CoopmatShape intel_shape;
      intel_shape.m = 8u;
      intel_shape.n = 16u;
      intel_shape.k = 16u;
      intel_shape.a = omarchy::CoopmatType::BFloat16;
      intel_shape.b = omarchy::CoopmatType::BFloat16;
      intel_shape.c = omarchy::CoopmatType::Float32;
      intel_shape.result = omarchy::CoopmatType::Float32;
      intel_shape.scope = omarchy::CoopmatScope::Subgroup;
      intel_shape.saturating = false;
      // dispatch_qmm_out_rows below can split a large call into
      // rows_per-row chunks whose tail keeps the remainder, so the
      // per-chunk matrix_m can stop being a multiple of the 16-row
      // tile even when the call's is. The route is safe only when no
      // split applies or every chunk stays a whole number of tiles
      // (batched calls never split).
      const uint64_t out_align = std::max<uint64_t>(
          16ull, icaps.min_storage_buffer_offset_alignment);
      const uint64_t out_byte_start =
          bindings.empty()
              ? 0u
              : bindings.back().offset +
                    uint64_t(params.output_offset) * out.itemsize();
      const uint32_t rows_per = omarchy::qmm_out_row_split(
          params.matrix_m,
          uint64_t(params.matrix_n) * out.itemsize(),
          out_byte_start,
          icaps.max_storage_buffer_range,
          out_align);
      const bool intel_reachable =
          icaps.cooperative_matrix_bf16 && icaps.subgroup_size == 32u &&
          omarchy::cooperative_matrix_advertises(
              icaps.cooperative_matrix_shapes, intel_shape) &&
          (params.shape[0] > 1u || rows_per == 0u ||
           (rows_per % 16u) == 0u) &&
          // w_s 16x32 bf16 dequant tile + one 8x16 f32 drain block.
          (16u * 32u * 2u + 8u * 16u * 4u) <=
              icaps.max_compute_shared_memory_size &&
          (params.lhs_offset & 7u) == 0u &&
          (params.output_offset & 1u) == 0u;
      if (intel_reachable) {
        dispatch_qmm_out_rows(
            encoder,
            out,
            bindings,
            params,
            [&](std::span<const omarchy::ComputeBinding> cb,
                const omarchy::ComputeParams& cp) {
              encoder.dispatch_compute(
                  omarchy::ComputeKernel::QmmPrefillIntelBF16,
                  cb,
                  cp,
                  std::min((cp.matrix_n + 31u) / 32u,
                           omarchy::kMaxComputeGroupCountX),
                  std::min((cp.matrix_m + 15u) / 16u,
                           omarchy::kMaxComputeGroupCountX),
                  1u);
            });
        return;
      }
    }
    // 16x16x16 bf16 coopmat qmm prefill (RADV/RDNA WMMA shape): serves
    // the same q4-g64-transposed bf16 call whenever the device advertises
    // the shape and can run a 64-lane subgroup — natively (wave64) or by
    // legally pinning requiredSubgroupSize = 64 (wave32 + size control).
    // The workgroup is one 64-lane subgroup owning a 16-row tile, so
    // matrix_m must be a multiple of 16 (a partial tail tile would read
    // past the activation buffer); matrix_k must fill whole 64-wide
    // chunks. Anything else keeps the FMA path below.
    if (rb_enabled && out.dtype() == bfloat16 &&
        !coopmat_disabled && q4_g64_transpose &&
        x.ndim() >= 2 && x.shape(-2) > 1 &&
        (params.matrix_k % 64u) == 0u &&
        (params.matrix_m % 16u) == 0u &&
        omarchy::env_str("MLX_OMARCHY_NO_COOPMAT16") == nullptr) {
      const auto& rcaps = encoder.device().capabilities();
      const uint64_t out_align = std::max<uint64_t>(
          16ull, rcaps.min_storage_buffer_offset_alignment);
      const uint64_t out_byte_start =
          bindings.empty()
              ? 0u
              : bindings.back().offset +
                    uint64_t(params.output_offset) * out.itemsize();
      const uint32_t rows_per = omarchy::qmm_out_row_split(
          params.matrix_m,
          uint64_t(params.matrix_n) * out.itemsize(),
          out_byte_start,
          rcaps.max_storage_buffer_range,
          out_align);
      const bool wave64_capable =
          rcaps.subgroup_size == 64u || rcaps.subgroup_size_64_admitted;
      const bool coopmat16_shape = omarchy::cooperative_matrix_advertises(
          rcaps.cooperative_matrix_shapes,
          omarchy::qmm_prefill_coopmat16_bf16_shape());
      const bool coopmat16_reachable =
          wave64_capable && coopmat16_shape &&
          (params.shape[0] > 1u || rows_per == 0u ||
           (rows_per % 16u) == 0u) &&
          // w_s 16x32 bf16 dequant tile + one 16x16 f32 drain block.
          (16u * 32u * 2u + 16u * 16u * 4u) <=
              rcaps.max_compute_shared_memory_size &&
          (params.lhs_offset & 7u) == 0u &&
          (params.output_offset & 1u) == 0u;
      if (coopmat16_reachable) {
        const auto& hw = encoder.device().hardware_capabilities();
        omarchy::capsim::require_backed(
            encoder.device(),
            rcaps,
            coopmat16_reachable,
            "QmmPrefillCoopmatBF16x16",
            "cooperative_matrix_bf16_16x16x16_wave64",
            omarchy::cooperative_matrix_advertises(
                hw.cooperative_matrix_shapes,
                omarchy::qmm_prefill_coopmat16_bf16_shape()) &&
                (hw.subgroup_size == 64u || hw.subgroup_size_64_admitted));
        dispatch_qmm_out_rows(
            encoder,
            out,
            bindings,
            params,
            [&](std::span<const omarchy::ComputeBinding> cb,
                const omarchy::ComputeParams& cp) {
              encoder.dispatch_compute(
                  omarchy::ComputeKernel::QmmPrefillCoopmatBF16x16,
                  cb,
                  cp,
                  std::min((cp.matrix_n + 31u) / 32u,
                           omarchy::kMaxComputeGroupCountX),
                  std::min((cp.matrix_m + 15u) / 16u,
                           omarchy::kMaxComputeGroupCountX),
                  1u);
            });
        return;
      }
    }
#endif
    // 16x16x16 fp16-operand coopmat prefill (shaders/qmm_coopmat.comp
    // -DCMAT16): the staged-x build on devices whose coopmat list lacks
    // the fp32 8x8x8 shape (NVIDIA advertises only 16-wide f16/bf16
    // entries). bf16 x stages straight into shared as fp16 and the
    // dequantized B stores fp16; the accumulator stays fp32. The x_s
    // staging zero-fills rows past matrix_m, so unlike the Intel direct
    // route above the tile height needs no m alignment. Selected ahead
    // of the scalar-FMA route below (qmm_fma_reachable excludes it); the
    // tile path stays for the formats it does not cover.
    if (rb_enabled && out.dtype() == bfloat16 && coopmat16_reachable) {
      if ((params.lhs_offset | params.output_offset) & 1u) {
        omarchy::unsupported(tag + " coopmat16 operand alignment", out);
      }
      const auto& c16_hw = encoder.device().hardware_capabilities();
      omarchy::capsim::require_backed(
          encoder.device(),
          coopmat_caps,
          coopmat16_reachable,
          "QmmPrefillCoopmat16BF16",
          "cooperative_matrix_fp16_16x16x16+subgroup_size==32||pin32_wg>=64",
          omarchy::cooperative_matrix_advertises(
              c16_hw.cooperative_matrix_shapes,
              omarchy::qmm_prefill_coopmat_shape_f16x16()) &&
              (c16_hw.subgroup_size == 32u ||
               c16_hw.subgroup_size_32_admitted_max_wg >= 64u));
      // DEC-20 staging variants (env-gated A/B arms of the shipped
      // 32-row K16 kernel; same per-output ascending-k f32 chain, same
      // fp16 staged values, so bit-identical by construction):
      // MLX_OMARCHY_QMM_CMAT16_ROWS=64|128 picks the SG4/SG8 wide tiles,
      // MLX_OMARCHY_QMM_CMAT16_STEPK=32|64 the deeper K staging. A
      // request the device cannot back (128/256-lane workgroup, or a
      // staging tile over the shared-memory cap) keeps the shipped
      // kernel instead of failing pipeline creation.
      uint32_t c16_rows = omarchy::qmm_cmat16_rows_requested();
      uint32_t c16_step_k = omarchy::qmm_cmat16_stepk_requested();
      const uint32_t c16_lanes = omarchy::qmm_cmat16_lanes(c16_rows);
      if (c16_lanes > coopmat_caps.max_compute_work_group_invocations ||
          c16_lanes > coopmat_caps.max_compute_work_group_size[0] ||
          omarchy::qmm_cmat16_shared_bytes(c16_rows, c16_step_k) >
              coopmat_caps.max_compute_shared_memory_size) {
        c16_rows = 32u;
        c16_step_k = 16u;
      }
      const omarchy::ComputeKernel c16_kernel =
          omarchy::qmm_cmat16_kernel(c16_rows, c16_step_k);
      dispatch_qmm_out_rows(
          encoder,
          out,
          bindings,
          params,
          [&, c16_kernel, c16_rows](
              std::span<const omarchy::ComputeBinding> cb,
              const omarchy::ComputeParams& cp) {
            encoder.dispatch_compute(
                c16_kernel,
                cb,
                cp,
                std::min((cp.matrix_n + 31u) / 32u,
                         omarchy::kMaxComputeGroupCountX),
                std::min((cp.matrix_m + c16_rows - 1u) / c16_rows,
                         omarchy::kMaxComputeGroupCountX),
                1u);
          });
      return;
    }
#ifdef MLX_OMARCHY_BF16_DIRECT
    if (rb_enabled && out.dtype() == bfloat16 && qmm_xe16_reachable) {
      const auto& xe16_hw = encoder.device().hardware_capabilities();
      omarchy::capsim::require_backed(
          encoder.device(),
          coopmat_caps,
          qmm_xe16_reachable,
          "QmmPrefillCoopmat16XeBF16",
          "cooperative_matrix_bf16+cooperative_matrix_bf16_8x16x16+subgroup_size==32",
          xe16_hw.cooperative_matrix_bf16 &&
              omarchy::cooperative_matrix_advertises(
                  xe16_hw.cooperative_matrix_shapes,
                  omarchy::qmm_prefill_coopmat16_xe_shape()) &&
              xe16_hw.subgroup_size == 32u &&
              xe16_hw.max_compute_work_group_invocations >= 64u &&
              xe16_hw.max_compute_work_group_size[0] >= 64u);
      dispatch_qmm_out_rows(
          encoder,
          out,
          bindings,
          params,
          [&](std::span<const omarchy::ComputeBinding> cb,
              const omarchy::ComputeParams& cp) {
            encoder.dispatch_compute(
                omarchy::ComputeKernel::QmmPrefillCoopmat16XeBF16,
                cb,
                cp,
                std::min((cp.matrix_n + 31u) / 32u,
                         omarchy::kMaxComputeGroupCountX),
                std::min((cp.matrix_m + 15u) / 16u,
                         omarchy::kMaxComputeGroupCountX),
                1u);
          });
      return;
    }
#endif
    if (rb_enabled && out.dtype() == bfloat16 && qmm_fma_reachable) {
      if ((params.lhs_offset & 7u) != 0u ||
          (params.output_offset & 1u) != 0u) {
        omarchy::unsupported(tag + " fma operand alignment", out);
      }
      omarchy::ComputeKernel fma_kernel =
          params.matrix_m >= 1024u
              ? omarchy::ComputeKernel::QmmPrefillFmaPreciseBF16
              : omarchy::ComputeKernel::QmmPrefillFmaBF16;
      dispatch_qmm_out_rows(
          encoder,
          out,
          bindings,
          params,
          [&](std::span<const omarchy::ComputeBinding> cb,
              const omarchy::ComputeParams& cp) {
            encoder.dispatch_compute(
                fma_kernel,
                cb,
                cp,
                std::min((cp.matrix_n + 63u) / 64u,
                         omarchy::kMaxComputeGroupCountX),
                std::min((cp.matrix_m + 63u) / 64u,
                         omarchy::kMaxComputeGroupCountX),
                1u);
          });
      return;
    }
    // bf16-activation coopmat prefill: the pinned mlx-community Qwen3.8
    // 4-bit snapshots are bf16-hybrid, so without this route their
    // prefill falls to the scalar 16x16 QmmTileBF16 baseline. Where the
    // cooperative route is not reachable for this call (no fp32 8x8x8
    // matrix, subgroup size other than 32, too little shared memory or
    // MLX_OMARCHY_NO_COOPMAT=1), 4-bit group-64 transposed bf16 took the
    // scalar-FMA build above unless MLX_OMARCHY_NO_QMM_FMA(_BF16)=1 or
    // its alignment refused; the other formats and those cases keep the
    // tile path (the block below declines by not dispatching).
    if (rb_enabled && out.dtype() == bfloat16 && coopmat_reachable) {
      if ((params.lhs_offset | params.output_offset) & 1u) {
        omarchy::unsupported(tag + " coopmat operand alignment", out);
      }
      omarchy::capsim::require_backed(
          encoder.device(),
          coopmat_caps,
          coopmat_reachable,
          "QmmPrefillCoopmatBF16",
          "cooperative_matrix_fp32_8x8x8",
          encoder.device().hardware_capabilities()
              .cooperative_matrix_f32_8);
      uint32_t n_groups = (params.matrix_n + 31u) / 32u;
      // The 64-row default is a q4-g64-transposed FullN route only; other
      // formats and non-FullN shapes keep the 32-row tile so the route
      // table below never sees coopmat_rows == 64 (review of #508).
      const bool full_n = (params.matrix_n % 32u) == 0u &&
          omarchy::env_str("MLX_OMARCHY_QMM_NO_FULLN") == nullptr;
      const char* qmm_pad_env_pre = omarchy::env_str("MLX_OMARCHY_QMM_LDSPAD");
      const char* qmm_chunk_env_pre = omarchy::env_str("MLX_OMARCHY_QMM_CHUNK");
      const bool g4_pad_eligible =
          omarchy::env_str("MLX_OMARCHY_QMM_NO_RASTER") == nullptr &&
          omarchy::env_str("MLX_OMARCHY_QMM_RASTER") == nullptr &&
          omarchy::env_str("MLX_OMARCHY_QMM_TWON") == nullptr &&
          !(qmm_pad_env_pre != nullptr && qmm_pad_env_pre[0] == '0') &&
          !(qmm_chunk_env_pre != nullptr && qmm_chunk_env_pre[0] == '1');
      constexpr uint32_t kSg8K64SharedBytes = (64u * 36u + 64u) * 4u;
      const bool allow_rows128 = g4_pad_eligible &&
          coopmat_caps.max_compute_work_group_invocations >= 256u &&
          coopmat_caps.max_compute_work_group_size[0] >= 256u &&
          kSg8K64SharedBytes <= coopmat_caps.max_compute_shared_memory_size;
      uint32_t coopmat_rows = omarchy::coopmat_tile_rows(
          params.matrix_m,
          n_groups,
          coopmat_caps,
          omarchy::qmm_prefill_allow_rows64(q4_g64_transpose, full_n) &&
              g4_pad_eligible,
          allow_rows128);
      uint32_t m_groups =
          (params.matrix_m + coopmat_rows - 1u) / coopmat_rows;
      array x_f32(x_d.shape(), float32, nullptr, {});
      {
        // Direct-global-load A: widen bf16 x to f32 once (the widening
        // is exact, so the kernel k chain is bit-identical to the
        // staged path), then the shader coopMatLoads A tiles straight
        // from the f32 buffer - the x_s shared tile, its per-lane
        // staging stores and address math never run.
        // PAR-96: consecutive QMMs of a layer widen the same activation,
        // so the widen is shared per (x buffer, element offset, element
        // count) through the encoder's widen cache; sibling QMMs bound
        // on it read-after-read and launch barrier-free behind the
        // first coopmat dispatch instead of each paying the boundary.
        // MLX_OMARCHY_QMM_XF32_DEDUP=0 restores one widen per call.
        static const bool dedup_widen = [] {
          const char* e = std::getenv("MLX_OMARCHY_QMM_XF32_DEDUP");
          return e == nullptr || e[0] != '0';
        }();
        const uint32_t x_elem_off =
            checked_item_offset(x_d, x_d.size(), tag, out);
        const omarchy::ComputeBinding x_src = binding(x_d);
        const array* shared_x = dedup_widen ? encoder.find_widened_x_f32(
            x_src.buffer, x_elem_off, x_d.size()) : nullptr;
        if (shared_x != nullptr) {
          x_f32 = *shared_x;
        } else {
        array::Flags xf_flags;
        xf_flags.contiguous = true;
        xf_flags.row_contiguous = true;
        xf_flags.col_contiguous = x_f32.size() <= 1;
        x_f32.set_data(
            allocate_omarchy(x_f32.nbytes()),
            x_f32.size(),
            Strides{1},
            xf_flags,
            0);
        encoder.add_temporary(x_f32);
        {
          omarchy::ComputeParams cparams;
          cparams.count = checked_u32(x_d.size(), tag, out);
          cparams.lhs_offset = x_elem_off;
          cparams.output_offset = 0;
          std::array<omarchy::ComputeBinding, 3> cbindings{
              binding(x_d), binding(x_d), binding(x_f32)};
          encoder.dispatch_compute(
              omarchy::ComputeKernel::CastBF16F32,
              cbindings,
              cparams,
              omarchy::compute_dispatch_group_count(cparams.count));
        }
        if (dedup_widen) {
          encoder.note_widened_x_f32(
              x_src.buffer, x_elem_off, x_d.size(), x_f32);
        }
        }
        // The cast writes a fresh buffer: offset 0 in f32 elements, and
        // every x offset the shader could see is even by construction.
        params.lhs_offset = 0;
      }
      auto qmm_bindings = bindings;
      qmm_bindings[0] = binding(x_f32);
      // Prefill-axes experiments (receipts/2026-10-03-prefill-axes): env-
      // selected rasterization-order / issue-quality twins of the 32-row
      // FullN route. Every twin keeps the per-output ascending-k chain,
      // so all arms are digest-identical to the shipped kernel; the M16
      // twins (small low-occupancy grids, raster order irrelevant) and
      // the non-FullN builds are out of scope and ignore the envs.
      //   MLX_OMARCHY_QMM_RASTER=swap|2|4|8  explicit rasterization order
      //   MLX_OMARCHY_QMM_TWON=1            two column tiles per A load
      //   MLX_OMARCHY_QMM_PERSIST=<rows>    cap m-axis launch extent
      //   MLX_OMARCHY_QMM_NO_RASTER=1       shipped raster (opt-out)
      // Landed default (receipts/2026-10-03-prefill-axes): group-of-GM=4
      // rasterization for multi-row-tile grids - G13C A/B +2.4% (2B
      // pf1024), +4.4% (9B pf512), +3.7% (9B pf1024) wall prefill with
      // bit-exact digests; G13G confirmation in the same receipt. The
      // single-row-tile case keeps the shipped mapping (nothing to
      // regroup).
      dispatch_qmm_out_rows(
          encoder,
          out,
          qmm_bindings,
          params,
          [&](std::span<const omarchy::ComputeBinding> cb,
              const omarchy::ComputeParams& cp) {
        const uint32_t m_groups =
            (cp.matrix_m + coopmat_rows - 1u) / coopmat_rows;
      if (!q4_g64_transpose) {
        // Other formats: the default route of each shape only (32-row
        // g4 raster with the padded B tile, else the shipped mappings);
        // the env-selected twins are 4-bit group-64 builds.
        constexpr uint32_t pad_bytes = (32u * 16u + 16u * 36u) * 4u;
        const bool g4_pad = coopmat_rows == 32u && full_n &&
            params.matrix_m > 32u &&
            pad_bytes <= coopmat_caps.max_compute_shared_memory_size;
        const QmmCoopmatRoute route = g4_pad
            ? QmmCoopmatRoute::X32FullNLdsPad
            : coopmat_rows == 16u
            ? (full_n ? QmmCoopmatRoute::M16X32FullN : QmmCoopmatRoute::M16X32)
            : (full_n ? QmmCoopmatRoute::X32FullN : QmmCoopmatRoute::X32);
        uint32_t fmt_grid_x = n_groups;
        uint32_t fmt_grid_y = m_groups;
        if (g4_pad) {
          constexpr uint32_t gm = 4u;
          fmt_grid_x = n_groups * gm * ((m_groups + gm - 1u) / gm);
          fmt_grid_y = 1u;
        }
        encoder.dispatch_compute(
            qmm_coopmat_format_kernel(route, bits_, group_size_),
            cb,
            cp,
            std::min(fmt_grid_x, omarchy::kMaxComputeGroupCountX),
            std::min(fmt_grid_y, omarchy::kMaxComputeGroupCountX),
            1u);
        return;
      }
      omarchy::ComputeKernel qmm_kernel;
      uint32_t grid_x = n_groups;
      uint32_t grid_y = m_groups;
      bool m_axis_x = false;
      bool env_routed = false;
      const char* twon_env = omarchy::env_str("MLX_OMARCHY_QMM_TWON");
      const char* raster_env = omarchy::env_str("MLX_OMARCHY_QMM_RASTER");
      const bool default_g4 =
          (coopmat_rows == 32u || coopmat_rows == 64u ||
           coopmat_rows == 128u) &&
          full_n &&
          (coopmat_rows == 128u ? params.matrix_m >= 128u
                                : params.matrix_m > coopmat_rows) &&
          omarchy::env_str("MLX_OMARCHY_QMM_NO_RASTER") == nullptr;
      if ((coopmat_rows == 32u || coopmat_rows == 64u ||
           coopmat_rows == 128u) && full_n) {
        if (coopmat_rows == 32u && twon_env != nullptr &&
            twon_env[0] == '1' && (cp.matrix_n % 64u) == 0u) {
          qmm_kernel =
              omarchy::ComputeKernel::QmmPrefillCoopmatBF16X32FullNTwoN;
          grid_x = n_groups / 2u;
          env_routed = true;
        } else if (
            coopmat_rows == 32u && raster_env != nullptr &&
            raster_env[0] != '\0') {
          const std::string_view raster{raster_env};
          if (raster == "swap") {
            qmm_kernel =
                omarchy::ComputeKernel::QmmPrefillCoopmatBF16X32FullNRasterSwap;
            std::swap(grid_x, grid_y);
            m_axis_x = true;
            env_routed = true;
          } else if (raster == "2" || raster == "4" || raster == "8") {
            const uint32_t gm = uint32_t(raster[0] - '0');
            qmm_kernel = raster == "2"
                ? omarchy::ComputeKernel::QmmPrefillCoopmatBF16X32FullNRasterG2
                : raster == "4"
                ? omarchy::ComputeKernel::QmmPrefillCoopmatBF16X32FullNRasterG4
                : omarchy::ComputeKernel::QmmPrefillCoopmatBF16X32FullNRasterG8;
            grid_x = n_groups * gm * ((m_groups + gm - 1u) / gm);
            grid_y = 1u;
            env_routed = true;
          }
        } else if (default_g4 && coopmat_rows == 32u) {
          constexpr uint32_t gm = 4u;
          qmm_kernel =
              omarchy::ComputeKernel::QmmPrefillCoopmatBF16X32FullNRasterG4;
          grid_x = n_groups * gm * ((m_groups + gm - 1u) / gm);
          grid_y = 1u;
          env_routed = true;
        }
        // QmmPeak twins (receipts/2026-10-04-qmm-roofline), evaluated
        // only where the landed g4 default applies so each arm changes
        // exactly one thing vs ctl: MLX_OMARCHY_QMM_CHUNK=1 dequantizes
        // the whole 64-wide group behind one fence; the shared B-tile
        // row stride is padded by default (bank-conflict fix, bit-exact
        // doctest-pinned, +2-3% G14C / +0.9% G13G model prefill) and
        // MLX_OMARCHY_QMM_LDSPAD=0 is the kill switch back to the
        // unpadded stride. An unpadded chunk arm needs LDSPAD=0 too.
        const char* chunk_env = omarchy::env_str("MLX_OMARCHY_QMM_CHUNK");
        const char* pad_env = omarchy::env_str("MLX_OMARCHY_QMM_LDSPAD");
        const bool chunk_on = chunk_env != nullptr && chunk_env[0] == '1';
        const bool pad_on = !(pad_env != nullptr && pad_env[0] == '0');
        if ((chunk_on || pad_on) && default_g4 && raster_env == nullptr &&
            twon_env == nullptr) {
          constexpr uint32_t gm = 4u;
          const uint32_t chunk_bytes = (32u * 16u + 64u * 32u) * 4u;
          const uint32_t pad_bytes = (32u * 16u + 16u * 36u) * 4u;
          const uint32_t chunk_pad_bytes = (32u * 16u + 64u * 36u) * 4u;
          const uint32_t need = chunk_on
              ? (pad_on ? chunk_pad_bytes : chunk_bytes)
              : pad_bytes;
          // STEP_K=32 doubles the B-tile (32 x 36 f32); still well
          // under typical max shared. CHUNK stays the 32-row path only.
          const bool use_sg4 =
              omarchy::qmm_coopmat_sg4_requested(coopmat_caps);
          const uint32_t step_k = omarchy::qmm_coopmat_stepk_requested(
              coopmat_caps, coopmat_rows, use_sg4);
          const uint32_t ratio_bytes =
              (step_k * 36u + (step_k == 64u ? 64u : 0u)) * 4u;
          const uint32_t need_ratio =
              need > ratio_bytes ? need : ratio_bytes;
          if (need_ratio <= coopmat_caps.max_compute_shared_memory_size) {
            if (chunk_on && coopmat_rows == 32u) {
              qmm_kernel = pad_on
                  ? omarchy::ComputeKernel::
                        QmmPrefillCoopmatBF16X32FullNChunkPad
                  : omarchy::ComputeKernel::
                        QmmPrefillCoopmatBF16X32FullNChunk;
            } else {
              // 64-row (and the 32-row ratio twins) always use a pad
              // twin; CHUNK is 32-row-only.
              qmm_kernel = omarchy::qmm_g4_pad_ratio_kernel(
                  coopmat_rows,
                  use_sg4,
                  step_k,
                  omarchy::qmm_cheap_deq_env(),
                  (cp.matrix_m % coopmat_rows) == 0u,
                  omarchy::qmm_shift_m_eligible(cp.matrix_m, coopmat_rows));
            }
            grid_x = n_groups * gm * ((m_groups + gm - 1u) / gm);
            grid_y = 1u;
            env_routed = true;
          }
        }
      }
      if (!env_routed) {
        // M16 route: LDS_PAD (bank-conflict fix) is default on G14C
        // (M2 Max; measured -11% q16 verify), unpadded on G13C and
        // other parts (measured +1.1% marginal regression on G13C).
        // Chip-conditional by device_name; env overrides for A/B.
        // Digest-equal on both parts.
        const bool m16_fulln = full_n && coopmat_rows == 16u;
        const std::string m16_dev_name =
            encoder.device().capabilities().device_name;
        const bool is_g14c =
            m16_dev_name.find("G14C") != std::string::npos;
        const bool default_pad = is_g14c;
        const char* m16_no_pad = m16_fulln
            ? omarchy::env_str("MLX_OMARCHY_QMM_M16_NO_LDSPAD") : nullptr;
        const char* m16_force_pad = m16_fulln
            ? omarchy::env_str("MLX_OMARCHY_QMM_M16_LDSPAD") : nullptr;
        const char* m16_chunk = m16_fulln
            ? omarchy::env_str("MLX_OMARCHY_QMM_M16_CHUNK") : nullptr;
        bool m16_use_pad = default_pad;
        if (m16_no_pad != nullptr && m16_no_pad[0] == '1') {
          m16_use_pad = false;
        }
        if (m16_force_pad != nullptr && m16_force_pad[0] == '1') {
          m16_use_pad = true;
        }
        const bool m16_use_chunk = m16_chunk != nullptr &&
            m16_chunk[0] == '1';
        if (m16_fulln && m16_use_pad && m16_use_chunk) {
          qmm_kernel = omarchy::ComputeKernel::
              QmmPrefillCoopmatM16BF16X32FullNChunkPad;
          env_routed = true;
        } else if (m16_fulln && m16_use_chunk) {
          qmm_kernel = omarchy::ComputeKernel::
              QmmPrefillCoopmatM16BF16X32FullNChunk;
          env_routed = true;
        } else if (m16_fulln && m16_use_pad) {
          qmm_kernel = omarchy::ComputeKernel::
              QmmPrefillCoopmatM16BF16X32FullNLdsPad;
          env_routed = true;
        }
      }
      if (!env_routed) {
        qmm_kernel = coopmat_rows == 16u
            ? (full_n
                   ? omarchy::ComputeKernel::QmmPrefillCoopmatM16BF16X32FullN
                   : omarchy::ComputeKernel::QmmPrefillCoopmatM16BF16X32)
            : (full_n
                   ? omarchy::ComputeKernel::QmmPrefillCoopmatBF16X32FullN
                   : omarchy::ComputeKernel::QmmPrefillCoopmatBF16X32);
      }
      const char* persist_env = omarchy::env_str("MLX_OMARCHY_QMM_PERSIST");
      if (persist_env != nullptr && persist_env[0] != '\0') {
        // Cap the m-axis launch extent; the shader's grid-stride tile
        // loops cover the remaining tiles (persistent workgroups). The
        // shipped mapping loops rows with stride gl_NumWorkGroups.y, so
        // this works with the shipped kernels too.
        const uint32_t cap = std::strtoul(persist_env, nullptr, 10);
        if (cap != 0u) {
          if (m_axis_x) {
            grid_x = std::min(grid_x, cap);
          } else {
            grid_y = std::min(grid_y, cap);
          }
        }
      }
      encoder.dispatch_compute(
          qmm_kernel,
          cb,
          cp,
          std::min(grid_x, omarchy::kMaxComputeGroupCountX),
          std::min(grid_y, omarchy::kMaxComputeGroupCountX),
          1u);
      return;
          });
      return;
    }
    if (rb_enabled && out.dtype() == float16 &&
        (q4_g64_transpose || coopmat_reachable)) {
      if (qmm_fma_reachable) {
        // Scalar-FMA route: the kernel's per-output arithmetic is the
        // same ascending-k f32 chain the tile and coopmat kernels
        // produce, so the route is digest-preserving by construction
        // and verified per leg. uvec4 x reads need the 16-byte x
        // alignment materialized above; the output is a fresh
        // offset-0 allocation, so the odd-offset tripwire below
        // mirrors the coopmat one.
        if ((params.lhs_offset & 7u) != 0u ||
            (params.output_offset & 1u) != 0u) {
          omarchy::unsupported(tag + " fma operand alignment", out);
        }
        // The accumulator contraction class follows the shipped tile
        // boundary: fused below m=1024, precise (NoContraction) at and
        // above - the classes the composed tree's digests were pinned
        // against on both drivers (window1/window1c screens).
        omarchy::ComputeKernel fma_kernel =
            params.matrix_m >= 1024u
                ? omarchy::ComputeKernel::QmmPrefillFmaPreciseF16
                : omarchy::ComputeKernel::QmmPrefillFmaF16;
        dispatch_qmm_out_rows(
            encoder,
            out,
            bindings,
            params,
            [&](std::span<const omarchy::ComputeBinding> cb,
                const omarchy::ComputeParams& cp) {
              encoder.dispatch_compute(
                  fma_kernel,
                  cb,
                  cp,
                  std::min((cp.matrix_n + 63u) / 64u,
                           omarchy::kMaxComputeGroupCountX),
                  std::min((cp.matrix_m + 63u) / 64u,
                           omarchy::kMaxComputeGroupCountX),
                  1u);
            });
        return;
      }
      // The 8x8x8 fp32 cooperative matrix (shaders/qmm_coopmat.comp)
      // remains the route when the scalar-FMA kernel declines (odd n or
      // unaligned operands): a 32-column output tile per workgroup,
      // 4 KiB shared staging at the shipped 32 rows; x is
      // read as 32-bit word pairs). The materialization above stages any
      // odd-offset x view and out is a fresh offset-0 allocation, so
      // operand alignment holds by construction and coopmat_reachable
      // alone decides the route. If that contract ever broke, refusing
      // by name beats silently rerouting to the tile kernel, whose
      // different accumulation order shifts generated ids.
      // MLX_OMARCHY_NO_COOPMAT=1 forces the register-blocked tile.
      bool coopmat = coopmat_reachable;
      if (coopmat &&
          ((params.lhs_offset | params.output_offset) & 1u) != 0u) {
        omarchy::unsupported(tag + " coopmat operand alignment", out);
      }
      omarchy::capsim::require_backed(
          encoder.device(),
          coopmat_caps,
          coopmat,
          "QmmPrefillCoopmatF16",
          "cooperative_matrix_fp32_8x8x8",
          encoder.device().hardware_capabilities()
              .cooperative_matrix_f32_8);
      // Coopmat row tile: the shipped 32 unless the shape-derived grid
      // cannot fill this part, in which case the 16-row twin trades
      // weight-tile reuse for workgroups. The device width comes from
      // hardware truth, not a simulated capability profile: the pick is
      // a property of the silicon, not of a capability bit. The
      // register-blocked fallback keeps its own 32-row tile.
      uint32_t n_groups = coopmat ? (params.matrix_n + 31u) / 32u
                                  : (params.matrix_n + 15u) / 16u;
      uint32_t coopmat_rows = coopmat
          ? omarchy::coopmat_tile_rows(
                params.matrix_m,
                n_groups,
                coopmat_caps)
          : 32u;
      uint32_t m_groups =
          (params.matrix_m + coopmat_rows - 1u) / coopmat_rows;
      omarchy::ComputeKernel qmm_kernel = !coopmat
          ? (params.matrix_m >= 1024u
                 ? omarchy::ComputeKernel::QmmTileRbPreciseF16
                 : omarchy::ComputeKernel::QmmTileRbF16)
          : !q4_g64_transpose
          ? qmm_coopmat_format_kernel(
                coopmat_rows == 16u ? QmmCoopmatRoute::M16F16
                                    : QmmCoopmatRoute::F16,
                bits_,
                group_size_)
          : coopmat_rows == 16u
          ? omarchy::ComputeKernel::QmmPrefillCoopmatM16F16
          : omarchy::ComputeKernel::QmmPrefillCoopmatF16;
      if (!coopmat) {
        // Register-blocked scalar tile: the same shader as the fallback below, so it takes the same budget split (issue 202).
        // The coopmat kernels are other shaders and are dispatched whole.
        dispatch_qmm_tile(
            encoder,
            out,
            qmm_kernel,
            bindings,
            params,
            n_groups,
            coopmat_rows);
        return;
      }
      dispatch_qmm_out_rows(
          encoder,
          out,
          bindings,
          params,
          [&](std::span<const omarchy::ComputeBinding> cb,
              const omarchy::ComputeParams& cp) {
            const uint32_t chunk_m_groups =
                (cp.matrix_m + coopmat_rows - 1u) / coopmat_rows;
            encoder.dispatch_compute(
                qmm_kernel,
                cb,
                cp,
                std::min(n_groups, omarchy::kMaxComputeGroupCountX),
                std::min(chunk_m_groups, omarchy::kMaxComputeGroupCountX),
                1u);
          });
      return;
    }
    auto tile_kernel = select_float_kernel(
        out.dtype(),
        omarchy::ComputeKernel::QmmTileF32,
        omarchy::ComputeKernel::QmmTileF16,
        omarchy::ComputeKernel::QmmTileBF16);
    uint32_t m_groups = (params.matrix_m + 15u) / 16u;
    uint32_t n_groups = (params.matrix_n + 15u) / 16u;
    // Scalar tile fallback (a device without cooperative matrix): split by output columns when the dispatch exceeds the work
    // budget, so one full-logit QMM cannot outlast the GPU job watchdog (issue 202).
    dispatch_qmm_tile(
        encoder, out, tile_kernel, bindings, params, n_groups, 16u);
    return;
  }
  auto kernel = select_float_kernel(
      out.dtype(),
      omarchy::ComputeKernel::QmmF32,
      omarchy::ComputeKernel::QmmF16,
      omarchy::ComputeKernel::QmmBF16);
  dispatch_qmm_out_rows(
      encoder,
      out,
      bindings,
      params,
      [&](std::span<const omarchy::ComputeBinding> cb,
          const omarchy::ComputeParams& cp) {
        encoder.dispatch_compute(
            kernel,
            cb,
            cp,
            omarchy::compute_dispatch_group_count(cp.count));
      });
}

namespace omarchy {

namespace {

// The single-row Q4 word kernel's eligibility, mirrored for the fused
// group (QuantizedMatmul::eval_gpu keeps the authoritative copy).
bool q4_word_enabled() {
  const char* env = omarchy::env_str("MLX_OMARCHY_QMM_VEC_Q4_WORD");
  return env == nullptr || std::strcmp(env, "1") == 0;
}

bool float_dtype_supported(Dtype dtype, const CapabilityReport& caps) {
  if (dtype == float32) {
    return true;
  }
  if (dtype == float16) {
    return caps.shader_float16 && caps.storage_buffer_16bit_access;
  }
  if (dtype == bfloat16) {
    return caps.storage_buffer_16bit_access && caps.shader_int16;
  }
  return false;
}

// Whole, dense, unoffset buffer of `count` elements: the multi kernel
// addresses every per-weight stream from element 0.
bool whole_dense(const array& value, size_t count) {
  return value.data_shared_ptr() != nullptr && value.offset() == 0 &&
      value.flags().row_contiguous && value.data_size() == count;
}

// Ready to be read by a dispatch recorded now on `stream`: evaluated,
// and not waiting on another stream's unsignaled event (the eval loop
// performs that wait only ahead of the node's own turn).
bool input_ready(const array& value, const Stream& stream) {
  if (value.status() == array::Status::unscheduled) {
    return false;
  }
  if (value.event().valid() && !value.event().is_signaled() &&
      value.event().stream() != stream) {
    return false;
  }
  return true;
}

} // namespace

const char* qmm_geometry_name() {
  return qmm_geometry().name;
}

bool qmm_vec_q4_word_enabled() {
  return q4_word_enabled();
}

bool dispatch_quantized_gemv_group(
    std::vector<GemvFusionMember>& members,
    array* swiglu_out,
    const Stream& stream,
    OutgatePlan* outgate,
    ResNormPlan* res_norm,
    bool* res_norm_done,
    RopeEpiPlan* rope_epi,
    bool* rope_epi_done) {
  if (res_norm_done) {
    *res_norm_done = false;
  }
  if (rope_epi_done) {
    *rope_epi_done = false;
  }
  if (rope_epi != nullptr &&
      std::getenv("MLX_OMARCHY_ROPE_EPI_TRACE") != nullptr) {
    static int tre = 0;
    if (tre++ < 4) {
      std::fprintf(
          stderr, "[epi-ctr] enter: members=%zu\n", members.size());
    }
  }
  if (members.empty() || members.size() > kQmmVecMultiWeights ||
      !q4_word_enabled()) {
    return false;
  }
  // SwiGLU store epilogue: exactly the gate and up projections, no
  // Add epilogues, f16/bf16 (the shader rounds through the same
  // integer packing swiglu.comp uses; there is no f32 swiglu kernel).
  if (swiglu_out &&
      (members.size() != 2 || members[0].epilogue || members[1].epilogue ||
       members[0].node.dtype() == float32)) {
    return false;
  }
  auto& encoder = get_command_encoder(stream);
  const auto& caps = encoder.device().capabilities();
  if (encoder.device().compute().binding_limit() < kQmmVecMultiBindings) {
    return false;
  }
  const array& x = members[0].node.inputs().at(0);
  const Dtype dtype = members[0].node.dtype();
  // Token rows (verify / small-batch): 2..M_TOKENS route to the
  // multi-token column (bf16; the out-gate prologue and producer-direct
  // KV windows stay single-row contracts). The env is read live so tests
  // can flip it between phases.
  // OFF BY DEFAULT on AGX: the token8 kernel shows a deterministic
  // data-dependent single-element divergence vs the single-token column
  // (tokens=15 k=896 row 4 col 291; llvmpipe passes the same cell) —
  // under bisect. Opt in with MLX_OMARCHY_QMM_VEC_TOKEN_MULTI=1;
  // set to 0 (or leave unset) to compose at rows>1.
  const bool token_multi_disabled =
      []() {
        const char* env = omarchy::env_str("MLX_OMARCHY_QMM_VEC_TOKEN_MULTI");
        return env == nullptr || env[0] == '\0' || std::strcmp(env, "0") == 0;
      }();
  bool token_route = false;
  uint32_t rows = 1;
  if (x.ndim() >= 2 && x.shape(-2) > 1) {
    if (token_multi_disabled || dtype != bfloat16 ||
        x.shape(-2) > 8u) {
      return false;
    }
    token_route = true;
    rows = static_cast<uint32_t>(x.shape(-2));
  }
  bool subgroup_ready =
      (caps.subgroup_size == 32u || caps.subgroup_size_32_wide_admitted ||
       caps.subgroup_size_32_admitted_max_wg >= 256u) &&
      (caps.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0;
  if (outgate != nullptr) {
    // The prologue deletes the Multiply that produced x (it was never
    // evaluated), so x's usual readiness checks do not apply: its
    // shape and dtype still describe the product. Needs the bf16
    // subgroup variant and three more bindings than the plain multi.
    if (encoder.device().compute().binding_limit() <
            kQmmVecMultiBindings + 3 ||
        dtype != bfloat16 || !subgroup_ready) {
      return false;
    }
    const array& gate = outgate->gate;
    const array& out = outgate->out;
    if (!whole_dense(gate, gate.size()) || !whole_dense(out, out.size()) ||
        gate.dtype() != dtype || out.dtype() != dtype ||
        outgate->x.id() != x.id() || !input_ready(gate, stream) ||
        !input_ready(out, stream)) {
      return false;
    }
    if (!float_dtype_supported(dtype, caps) || x.dtype() != dtype ||
        x.ndim() < 2 || x.shape(-2) != 1) {
      return false;
    }
  } else if (!float_dtype_supported(dtype, caps) || x.dtype() != dtype ||
      x.ndim() < 2 || (!token_route && x.shape(-2) != 1) ||
      !input_ready(x, stream) ||
      x.data_shared_ptr() == nullptr || !x.flags().row_contiguous ||
      x.offset() % x.itemsize() != 0) {
    return false;
  }
  if (token_route && outgate != nullptr) {
    return false;
  }
  // Dual-write strided outputs (FUSE-4): any member with a view opts the
  // whole group into the MLX_OMARCHY_QMM_DUAL_OUT contract — single-row
  // groups only, never with the out-gate prologue or the swiglu fold.
  // Unset or "0" refuses and the caller falls back; today's route is
  // byte-for-byte the default.
  bool any_dual_out = false;
  bool any_window = false;
  for (auto& member : members) {
    if (member.out_view) {
      any_dual_out = true;
    }
    if (member.sum_window) {
      any_window = true;
    }
  }
  if (any_dual_out) {
    const char* dual_env = omarchy::env_str("MLX_OMARCHY_QMM_DUAL_OUT");
    bool dual_enabled = dual_env != nullptr && dual_env[0] != '\0' &&
        std::strcmp(dual_env, "0") != 0;
    // dual bits with a KV-window member mix two store contracts in one
    // group; the per-member kernel check catches it, the route refuses it
    // (wAP review of #798)
    if (!dual_enabled || any_window || token_route || outgate != nullptr ||
        swiglu_out != nullptr) {
      return false;
    }
  }
  const int k = x.shape(-1);
  if (k <= 0 || k % 64 != 0 ||
      x.size() != static_cast<size_t>(rows) * static_cast<size_t>(k)) {
    return false;
  }
  // Producer-direct KV windows ride the token column only for a single
  // raw member (no Add epilogue: the token store has no free per-member
  // slot for both the addend row stride and the window row gap) on the
  // single-pass range (rows <= 8: the two-pass row0 slot would collide
  // with the window offset), whose update region's seq stride is the
  // head dim (a row-contiguous cache guarantees it). The token kernel
  // scatters row m to window offset + m * head_dim + (c/head_dim) *
  // row_gap + c % head_dim; aux_offset/matrix_n carry the offset and
  // head dim because out_strides[0]/matrix_m already carry the row0 and
  // token_count contract.
  if (token_route) {
    size_t window_members = 0;
    for (auto& member : members) {
      if (!member.sum_window) {
        continue;
      }
      const auto& window = *member.sum_window;
      ++window_members;
      if (member.epilogue || rows > 8u || window.head_dim == 0u ||
          window.strides[2] != window.head_dim) {
        return false;
      }
    }
    if (window_members > 1) {
      return false;
    }
  }
  bool res_norm_active = false;
  // The residual+norm epilogue rides the token column too: rows 2..4
  // dispatch the single-member group on the token4+resnorm kernel,
  // whose last workgroup norms every live row of the materialized sum
  // (bit-identical to the eager 256-thread-per-row norm). The group's
  // norm output is then (rows, n), not a flat n vector.
  const bool res_norm_token = token_route && rows <= 4u;
  if (res_norm != nullptr && (!token_route || res_norm_token) &&
      !swiglu_out &&
      members.size() == 1 && members[0].epilogue.has_value() &&
      members[0].addend.has_value() && !members[0].sum_window &&
      dtype == bfloat16 && subgroup_ready &&
      members[0].node.inputs().size() == 4) {
    const array& w = members[0].node.inputs()[1];
    const int n_cand = w.ndim() == 2 ? w.shape(0) : 0;
    const size_t expected_out =
        static_cast<size_t>(token_route ? rows : 1u) *
        static_cast<size_t>(n_cand);
    const size_t min_bindings = outgate != nullptr ? 13u
        : token_route                            ? 28u
                                                 : 10u;
    if (n_cand > 0 &&
        encoder.device().compute().binding_limit() >= min_bindings &&
        apple_norm_enabled(
            encoder.device(),
            static_cast<size_t>(n_cand),
            static_cast<size_t>(token_route ? rows : 1u)) &&
        res_norm->out.dtype() == bfloat16 &&
        res_norm->out.size() == expected_out &&
        res_norm->out.ndim() >= 1 && res_norm->out.shape(-1) == n_cand &&
        (!token_route || (res_norm->out.ndim() >= 2 &&
                          res_norm->out.shape(-2) ==
                              static_cast<int>(rows))) &&
        res_norm->out.primitive().stream() == stream &&
        res_norm->out.data_shared_ptr() == nullptr) {
      const array& nw = res_norm->weight;
      if (nw.dtype() == bfloat16 &&
          (nw.size() == 1 || nw.size() == static_cast<size_t>(n_cand)) &&
          whole_dense(nw, nw.size()) && input_ready(nw, stream)) {
        res_norm_active = true;
      }
    }
  }
  // Fused RMSNorm+RoPE epilogue on a token4 group (planner attach in
  // fused_chain.cpp): the last workgroup of the dispatch norms and
  // rotates the two member rows the Q/K fast::RoPE nodes would have
  // read, storing the query rows into the rope's own buffer and the
  // keys rows through the slice pair's producer-direct keys window.
  // The two FastRopeNormBF16 dispatches and their dependent
  // boundaries are deleted. Everything the shader cannot express
  // refuses the whole group, which falls back to ordinary evals.
  bool rope_epi_active = false;
  bool member_route = false;
  int64_t epi_heads[2] = {0, 0};
  int epi_pattern[2] = {0, 0};
  int64_t epi_d = 0;
  if (rope_epi != nullptr && !rope_epi->traditional && token_route &&
      rows <= 4u && outgate == nullptr && swiglu_out == nullptr &&
      res_norm == nullptr && dtype == bfloat16 && subgroup_ready &&
      members.size() <= 3u &&
      encoder.device().compute().binding_limit() >=
          kQmmVecMultiBindings + 1u) {
    rope_epi_active = true;
    const bool epi_ctrace =
        std::getenv("MLX_OMARCHY_ROPE_EPI_TRACE") != nullptr;
    const RopeEpiSide* epi_sides[2] = {&rope_epi->q, &rope_epi->k};
    for (size_t s = 0; s < 2u && rope_epi_active; ++s) {
      const auto& side = *epi_sides[s];
      // The rope input view's LOGICAL layout rides side.view_*:
      // dispatch-time node strides are post-materialization and no
      // longer describe the member storage the epilogue reads.
      const array& view = side.rope.inputs()[0];
      const array& wnorm = side.rope.inputs()[2];
      const int vndim = static_cast<int>(side.view_shape.size());
      const int64_t vd = vndim > 0 ? side.view_shape[vndim - 1] : 0;
      const int64_t vt = vndim > 1 ? side.view_shape[vndim - 2] : 0;
      if (side.member_index >= members.size() ||
          members[side.member_index].out_view ||
          view.dtype() != bfloat16 || vndim < 3 ||
          vt != static_cast<int64_t>(rows) ||
          vd <= 0 || vd > 256 || (vd % 2) != 0 ||
          side.view_strides[vndim - 1] != 1 ||
          wnorm.dtype() != bfloat16 ||
          wnorm.size() != static_cast<size_t>(vd) ||
          !whole_dense(wnorm, wnorm.size()) ||
          !input_ready(wnorm, stream)) {
        if (epi_ctrace) {
          static int trc = 0;
          if (trc++ < 4) {
            std::fprintf(
                stderr,
                "[epi-ctr] side%zu mi=%zu/%zu out_view=%d dtype=%d ndim=%d "
                "t=%lld/%u d=%lld istr=%lld wdtype=%d wsize=%zu dense=%d ready=%d\n",
                s,
                side.member_index,
                members.size(),
                members[side.member_index].out_view.has_value(),
                view.dtype() == bfloat16,
                vndim,
                static_cast<long long>(vt),
                rows,
                static_cast<long long>(vd),
                static_cast<long long>(
                    vndim > 0 ? side.view_strides[vndim - 1] : -1),
                wnorm.dtype() == bfloat16,
                wnorm.size(),
                whole_dense(wnorm, wnorm.size()),
                input_ready(wnorm, stream));
          }
        }
        rope_epi_active = false;
        break;
      }
      if (s == 0) {
        epi_d = vd;
      } else if (vd != epi_d) {
        rope_epi_active = false;
        break;
      }
      // The epilogue re-derives the (mat, t) strides from N/T/D under
      // the two view patterns the shader knows: a transposed [N,T,D]
      // view of the contiguous member rows (head stride D, token
      // stride N*D) or a contiguous [1,N,T,D] view (T*D, D).
      int64_t vn = static_cast<int64_t>(side.view_shape[0]);
      for (int i = 1; i < vndim - 2; ++i) {
        vn *= side.view_shape[i];
      }
      if (vn <= 0 || vn > 4095) {
        rope_epi_active = false;
        break;
      }
      if (side.view_strides[vndim - 3] == vd &&
          side.view_strides[vndim - 2] == vn * vd) {
        epi_pattern[s] = 1;
      } else {
        // The epilogue's per-head ticket election requires the
        // transposed view (each rope head spans one contiguous
        // member-column slice covered by a contiguous workgroup
        // range); any other layout falls back.
        if (epi_ctrace) {
          static int trp = 0;
          if (trp++ < 4) {
            std::fprintf(
                stderr,
                "[epi-ctr] side%zu strides: -3=%lld -2=%lld vn=%lld vt=%lld vd=%lld ndim=%d\n",
                s,
                static_cast<long long>(side.view_strides[vndim - 3]),
                static_cast<long long>(side.view_strides[vndim - 2]),
                static_cast<long long>(vn),
                static_cast<long long>(vt),
                static_cast<long long>(vd),
                vndim);
          }
        }
        rope_epi_active = false;
        break;
      }
      epi_heads[s] = vn;
    }
    if (rope_epi_active &&
        (epi_heads[0] + epi_heads[1] > 64 ||
         epi_d % 8 != 0 ||
         (epi_heads[0] * static_cast<int64_t>(epi_d)) % 8 != 0)) {
      // Ticket slot carries 64 counters; the election needs each head
      // to span a whole number of COLUMNS_PER_GROUP (=8) column tiles.
      rope_epi_active = false;
    }
    if (rope_epi_active) {
      const array& offset = rope_epi->q.rope.inputs()[1];
      const array& k_offset = rope_epi->k.rope.inputs()[1];
      const auto& window = *rope_epi->k.window;
      if (rope_epi->dims <= 0 || rope_epi->dims > epi_d ||
          (rope_epi->dims % 2) != 0 || ((rope_epi->dims / 2) % 2) != 0 ||
          offset.size() != 1 || offset.dtype() != int32 ||
          k_offset.size() != 1 || k_offset.dtype() != int32 ||
          !input_ready(offset, stream) ||
          !input_ready(k_offset, stream) ||
          window.strides[2] != 1u) {
        if (epi_ctrace) {
          static int trw = 0;
          if (trw++ < 4) {
            std::fprintf(
                stderr,
                "[epi-ctr] off: dims=%d/%lld osize=%zu odtype=%d ksize=%zu "
                "kdtype=%d oready=%d kready=%d wstride2=%u\n",
                rope_epi->dims,
                static_cast<long long>(epi_d),
                offset.size(),
                offset.dtype() == int32,
                k_offset.size(),
                k_offset.dtype() == int32,
                input_ready(offset, stream),
                input_ready(k_offset, stream),
                window.strides[2]);
          }
        }
        rope_epi_active = false;
      }
    }
    if (rope_epi_active) {
      // The remaining refusals MUST decide here, inside the contract
      // phase: the member allocation loop and the KV-window commits
      // below run for every member before the dispatch reaches this
      // point, and a return after commit_values_kv_write leaves
      // pair.values_committed set so the fallback skips the values
      // SliceUpdate. All reads are pure, so the window contract and
      // the route election land alongside the rest of the checks.
      const array& q_view = rope_epi->q.rope.inputs()[0];
      const array& k_view = rope_epi->k.rope.inputs()[0];
      array& q_member = members[rope_epi->q.member_index].node;
      array& k_member = members[rope_epi->k.member_index].node;
      const auto& win = *rope_epi->k.window;
      if (win.node.data_shared_ptr() != nullptr ||
          win.base.data_shared_ptr() == nullptr ||
          win.base.dtype() != bfloat16 ||
          !win.base.flags().row_contiguous ||
          win.base.size() != win.base.data_size() ||
          win.base.offset() % win.base.itemsize() != 0 ||
          (win.offset & 1u) != 0u ||
          !input_ready(win.base, stream)) {
        if (std::getenv("MLX_OMARCHY_ROPE_EPI_TRACE") != nullptr) {
          static int trv = 0;
          if (trv++ < 4) {
            std::fprintf(
                stderr,
                "[epi-ctr] view: q_v=%p q_m=%p k_v=%p k_m=%p kn=%p kb=%p "
                "bf16=%d rows=%d den=%d off=%u rdy=%d\n",
                static_cast<void*>(q_view.data_shared_ptr().get()),
                static_cast<void*>(q_member.data_shared_ptr().get()),
                static_cast<void*>(k_view.data_shared_ptr().get()),
                static_cast<void*>(k_member.data_shared_ptr().get()),
                static_cast<void*>(win.node.data_shared_ptr().get()),
                static_cast<void*>(win.base.data_shared_ptr().get()),
                static_cast<int>(win.base.dtype() == bfloat16),
                static_cast<int>(win.base.flags().row_contiguous),
                static_cast<int>(win.base.size() == win.base.data_size()),
                win.offset,
                static_cast<int>(input_ready(win.base, stream)));
          }
        }
        rope_epi_active = false;
      }
    }
    if (rope_epi_active) {
      // Per-member route election, decided here with the rest of the
      // contract: the token4/member choice changes only dispatch
      // layout, but the vd>128 refusal must fire before any member
      // allocation or KV-window commit below. Live read (not cached):
      // the A/B knob is toggled per eval in tests. rows/lhs_offset
      // constraints match the member kernels' PACKED_ROPE_TOKEN
      // dispatch table; lhs_offset is x.offset()/x.itemsize().
      const char* epi_member_env = std::getenv("MLX_OMARCHY_ROPE_EPI_MEMBER");
      const bool epi_member_route = epi_member_env == nullptr ||
          epi_member_env[0] == '\0' || std::strcmp(epi_member_env, "0") != 0;
      member_route = epi_member_route && rows <= 4u &&
          encoder.device().compute().binding_limit() >= 9u &&
          ((x.offset() / x.itemsize()) % 8u) == 0u;
      for (size_t mi = 0; mi < members.size() && member_route; ++mi) {
        const auto& member = members[mi];
        member_route = !member.epilogue && !member.addend &&
            !member.out_view;
        // A rope member with its own KV window can't take the member
        // route: binding 6 is already that rope's epilogue output, so
        // the member window would have no slot (no such group exists
        // today — k's window rides the rope contract, v's is a plain
        // member).
        member_route = member_route &&
            !(member.sum_window &&
              (rope_epi->q.member_index == mi ||
               rope_epi->k.member_index == mi));
      }
      // The token4 mega-dispatch stages each token row's normed values
      // in epi_block at 128 floats per subgroup: head dims above 128
      // overwrite the next row's scratch. The member route covers up
      // to 256; above 128 with no member route the group falls back to
      // ordinary evals.
      if (!member_route && epi_d > 128) {
        rope_epi_active = false;
      }
    }
  } else if (
      rope_epi != nullptr &&
      std::getenv("MLX_OMARCHY_ROPE_EPI_TRACE") != nullptr) {
    static int trg = 0;
    if (trg++ < 4) {
      std::fprintf(
          stderr,
          "[epi-ctr] gate: trad=%d tok=%d rows=%u og=%d sw=%d rn=%d "
          "bf16=%d sg=%d mem=%zu bind=%u\n",
          rope_epi->traditional,
          token_route,
          rows,
          outgate != nullptr,
          swiglu_out != nullptr,
          res_norm != nullptr,
          dtype == bfloat16,
          subgroup_ready,
          members.size(),
          encoder.device().compute().binding_limit());
    }
  }
  {
    static const bool epi_dispatch_off = []() {
      const char* env = std::getenv("MLX_OMARCHY_ROPE_EPI_DISPATCH");
      return env != nullptr && env[0] == '0';
    }();
    if (epi_dispatch_off) {
      rope_epi_active = false;
    }
  }
  if (rope_epi != nullptr && !rope_epi_active) {
    if (std::getenv("MLX_OMARCHY_ROPE_EPI_TRACE") != nullptr) {
      static int trr = 0;
      if (trr++ < 4) {
        std::fprintf(stderr, "[epi-ctr] refuse: contract dead\n");
      }
    }
    // An attached plan whose contract failed anywhere refuses the
    // whole group BEFORE any allocation or KV-window commit below:
    // the ropes and their view chain are skip-role'd, so a plain
    // dispatch here would leave them unmaterialized, and a refusal
    // after the values window commits leaves it unwritten. The
    // failed state replays every node ordinarily.
    return false;
  }
  ComputeParams params;
  uint32_t total_groups = 0;
  const auto& geom = qmm_geometry();
  const std::string& qmm_dev_name =
      encoder.device().capabilities().device_name;
  const bool dedicated_swiglu_active = swiglu_out && !token_route &&
      outgate == nullptr && dtype == bfloat16 && subgroup_ready &&
      geom.dedicated_swiglu && members.size() == 2;
  ComputeKernel swiglu_kernel = geom.swiglu;
  uint32_t swiglu_cols = geom.swiglu_columns;
  if (dedicated_swiglu_active) {
    const char* sw_r1_env = omarchy::env_str("MLX_OMARCHY_SWIGLU_R1");
    const bool sw_r1_on = (sw_r1_env != nullptr && sw_r1_env[0] != '\0')
        ? (std::strcmp(sw_r1_env, "0") != 0)
        : omarchy::qmm_swiglu_r1_default(qmm_dev_name);
    if (sw_r1_on) {
      const char* sw_s4_env = omarchy::env_str("MLX_OMARCHY_SWIGLU_R1S4");
      const bool sw_s4_on = (sw_s4_env != nullptr && sw_s4_env[0] != '\0')
          ? (std::strcmp(sw_s4_env, "0") != 0)
          : omarchy::qmm_swiglu_r1s4_default(qmm_dev_name);
      if (sw_s4_on &&
          encoder.device().capabilities().max_compute_work_group_invocations >= 128u &&
          encoder.device().capabilities().max_compute_work_group_size[0] >= 128u) {
        swiglu_kernel = ComputeKernel::QmmVecQ4SwigluBF16R1S4W2;
        swiglu_cols = 4u;
      } else {
        swiglu_kernel = ComputeKernel::QmmVecQ4SwigluBF16R1S8W2;
        swiglu_cols = 8u;
      }
    } else if (
        swiglu_kernel == ComputeKernel::QmmVecQ4SwigluBF16R2S8W2 &&
        (k % 512 == 0) &&
        encoder.device().capabilities().max_compute_work_group_invocations >= 512u &&
        encoder.device().capabilities().max_compute_work_group_size[0] >= 512u) {
      const uint32_t sw_n =
          static_cast<uint32_t>(members[0].node.shape(-1));
      if ((sw_n % 8u) == 0u &&
          omarchy::qmm_swiglu_r2s16_default_part(qmm_dev_name, sw_n)) {
        swiglu_kernel = ComputeKernel::QmmVecQ4SwigluBF16R2S16W2Fast;
        swiglu_cols = 32u;
      } else if (
          (sw_n % 8u) == 0u &&
          encoder.device().hardware_capabilities().subgroup_size == 32u &&
          encoder.device().capabilities().max_compute_work_group_invocations >= 608u &&
          encoder.device().capabilities().max_compute_work_group_size[0] >= 608u &&
          omarchy::qmm_swiglu_r2s19_default_part(qmm_dev_name, sw_n)) {
        swiglu_kernel = ComputeKernel::QmmVecQ4SwigluBF16R2S19W2Fast;
        swiglu_cols = 38u;
      }
    }
  }
  ComputeKernel resnorm_kernel = geom.resnorm;
  uint32_t resnorm_cols = geom.resnorm_columns;
  bool resnorm_vec4_active = false;
  if (res_norm_active && !token_route && outgate == nullptr &&
      encoder.device().compute().binding_limit() >= 13u &&
      encoder.device().capabilities().max_compute_work_group_invocations >= 512u &&
      encoder.device().capabilities().max_compute_work_group_size[0] >= 512u) {
    const uint32_t rn_width = static_cast<uint32_t>(res_norm->out.shape(-1));
    const char* rn_vec4_env = omarchy::env_str("MLX_OMARCHY_RESNORM_VEC4");
    const bool rn_vec4_on = (rn_vec4_env != nullptr && rn_vec4_env[0] != '\0')
        ? (std::strcmp(rn_vec4_env, "0") != 0)
        : omarchy::qmm_resnorm_vec4_default(qmm_dev_name, rn_width);
    if (rn_vec4_on) {
      const char* rn_s32_env = omarchy::env_str("MLX_OMARCHY_RESNORM_R2S32");
      const bool rn_s32_want = (rn_s32_env != nullptr && rn_s32_env[0] != '\0')
          ? (std::strcmp(rn_s32_env, "0") != 0)
          : omarchy::qmm_resnorm_r2s32_default(qmm_dev_name, rn_width);
      // The R2S32W2 build runs a 1024-lane workgroup, over the 512-lane
      // bound the 32-pin admission was derived at — it stays native-32
      // only even where a requiredSubgroupSize = 32 pin is legal.
      if (rn_s32_want &&
          encoder.device().hardware_capabilities().subgroup_size == 32u &&
          encoder.device().capabilities().max_compute_work_group_invocations >= 1024u &&
          encoder.device().capabilities().max_compute_work_group_size[0] >= 1024u) {
        resnorm_kernel = ComputeKernel::QmmVecQ4ResNormVec4BF16R2S32W2;
        resnorm_cols = 64u;
      } else {
        resnorm_kernel = ComputeKernel::QmmVecQ4ResNormVec4BF16R2S16W2;
        resnorm_cols = 32u;
      }
      resnorm_vec4_active = true;
    }
  }
  // Columns per workgroup of the kernel selected below: the geometry applies
  // to the bf16 subgroup single-token multi, dedicated SwiGLU, and fused
  // resnorm epilogue kernels.
  bool multi_r2s16_active = false;
  bool multi_r2s16_trim3_active = false;
  bool multi_r2s31_trim3_active = false;
  bool multi_r2s32_trim3_active = false;
  bool multi_r2s15_trim4_active = false;
  bool multi_r2s8_trim3_active = false;
  if (!res_norm_active && !dedicated_swiglu_active && !swiglu_out &&
      !token_route && outgate == nullptr && dtype == bfloat16 &&
      subgroup_ready &&
      geom.multi == ComputeKernel::QmmVecQ4MultiSubgroupBF16R2S8W2 &&
      k % 512 == 0) {
    bool all_n8 = true;
    bool all_n64 = true;
    uint64_t total_n = 0u;
    bool any_epi_or_view = false;
    for (const auto& m : members) {
      if (m.epilogue || m.out_view) {
        any_epi_or_view = true;
      }
      if (m.node.inputs().size() != 4 || m.node.inputs()[1].ndim() != 2 ||
          (m.node.inputs()[1].shape(0) % 8) != 0) {
        all_n8 = false;
        all_n64 = false;
        break;
      }
      const auto mn = static_cast<uint64_t>(m.node.inputs()[1].shape(0));
      if ((mn % 64u) != 0u) {
        all_n64 = false;
      }
      total_n += mn;
    }
    if (all_n8) {
      if (encoder.device().capabilities().max_compute_work_group_invocations >= 512u &&
          encoder.device().capabilities().max_compute_work_group_size[0] >= 512u &&
          omarchy::qmm_g14c_multi_r2s16_default_part(qmm_dev_name)) {
        multi_r2s16_active = true;
        multi_r2s16_trim3_active = members.size() <= 3u && !any_epi_or_view;
        if (multi_r2s16_trim3_active && all_n64 && (total_n % 2048u) == 0u &&
            encoder.device().hardware_capabilities().subgroup_size == 32u &&
            encoder.device().capabilities().max_compute_work_group_invocations >= 992u &&
            encoder.device().capabilities().max_compute_work_group_size[0] >= 992u &&
            omarchy::qmm_g14c_multi_3m_r2s31_default_part(qmm_dev_name, total_n)) {
          multi_r2s31_trim3_active = true;
        } else if (multi_r2s16_trim3_active && all_n64 && (total_n % 2048u) == 0u &&
            encoder.device().hardware_capabilities().subgroup_size == 32u &&
            encoder.device().capabilities().max_compute_work_group_invocations >= 1024u &&
            encoder.device().capabilities().max_compute_work_group_size[0] >= 1024u &&
            omarchy::qmm_g13c_multi_3m_r2s32_default_part(qmm_dev_name, total_n)) {
          multi_r2s32_trim3_active = true;
        } else if (members.size() == 4u && !any_epi_or_view) {
          bool any_sum_win = false;
          uint64_t g32 = 0u;
          uint64_t g30 = 0u;
          for (const auto& m : members) {
            if (m.sum_window) {
              any_sum_win = true;
            }
            const auto mn = static_cast<uint64_t>(m.node.inputs()[1].shape(0));
            g32 += (mn + 31u) / 32u;
            g30 += (mn + 29u) / 30u;
          }
          const uint64_t w32 = ((g32 + 31u) / 32u) * 32u;
          const uint64_t w30 = ((g30 + 31u) / 32u) * 30u;
          if (!any_sum_win && w30 < w32 &&
              omarchy::qmm_g13c_multi_4m_r2s15_default_part(qmm_dev_name)) {
            multi_r2s15_trim4_active = true;
          }
        }
      } else if (members.size() <= 3u && !any_epi_or_view) {
        const char* up_env = omarchy::env_str("MLX_OMARCHY_Q4_UPFRONT");
        const bool up_want =
            (up_env != nullptr && up_env[0] != '\0')
                ? (std::strcmp(up_env, "0") != 0)
                : omarchy::qmm_multi_upfront_default(qmm_dev_name);
        const char* m3_env = omarchy::env_str("MLX_OMARCHY_MULTI_3M");
        const bool m3_opt_in =
            (m3_env != nullptr && m3_env[0] != '\0' &&
             std::strcmp(m3_env, "0") != 0);
        if (up_want && m3_opt_in &&
            omarchy::qmm_g14c_fast_only_default_part(qmm_dev_name)) {
          multi_r2s8_trim3_active = true;
        }
      }
    }
  }
  const uint32_t group_columns = res_norm_active
      ? (token_route
             ? 8u
             : (outgate != nullptr ? geom.outgate_resnorm_columns
                                   : resnorm_cols))
      : dedicated_swiglu_active
      ? swiglu_cols
      : ((!token_route && outgate == nullptr && dtype == bfloat16 &&
          subgroup_ready)
             ? (multi_r2s31_trim3_active ? 62u : multi_r2s32_trim3_active ? 64u : multi_r2s15_trim4_active ? 30u : multi_r2s16_active ? 32u : (geom.multi_columns != 0u ? geom.multi_columns : geom.columns))
             : 8u);
  for (size_t i = 0; i < members.size(); ++i) {
    const array& node = members[i].node;
    if (node.inputs().size() != 4 || node.inputs()[0].id() != x.id() ||
        node.dtype() != dtype || node.primitive().stream() != stream ||
        typeid(node.primitive()) != typeid(QuantizedMatmul)) {
      return false;
    }
    auto [group_size, bits, mode, transpose] =
        static_cast<const QuantizedMatmul&>(node.primitive()).state();
    if (mode != QuantizationMode::Affine || !transpose || bits != 4 ||
        group_size != 64) {
      return false;
    }
    const array& w = node.inputs()[1];
    const array& scales = node.inputs()[2];
    const array& biases = node.inputs()[3];
    if (w.dtype() != uint32 || w.ndim() != 2 || scales.dtype() != dtype ||
        biases.dtype() != dtype || scales.shape() != biases.shape() ||
        scales.ndim() != 2) {
      return false;
    }
    const int n = w.shape(0);
    if (n <= 0 || w.shape(1) != k / 8 || scales.shape(0) != n ||
        scales.shape(1) != k / 64 || node.size() != static_cast<size_t>(rows) * static_cast<size_t>(n) ||
        !whole_dense(w, w.size()) || !whole_dense(scales, scales.size()) ||
        !whole_dense(biases, biases.size()) || !input_ready(w, stream) ||
        !input_ready(scales, stream) || !input_ready(biases, stream)) {
      return false;
    }
    if (members[i].epilogue.has_value() != members[i].addend.has_value()) {
      return false;
    }
    if (members[i].out_view) {
      // Dual-write member: raw output only, bounded inside a whole
      // dense parent the binding can alias.
      const auto& view = *members[i].out_view;
      const array& parent = view.parent;
      if (members[i].epilogue || members[i].sum_window ||
          parent.data_shared_ptr() == nullptr ||
          parent.dtype() != dtype || !parent.flags().row_contiguous ||
          parent.size() != parent.data_size() || parent.offset() != 0 ||
          parent.size() > 0xFFFFFFFFull ||
          view.offset + static_cast<uint32_t>(node.size()) >
              parent.size()) {
        return false;
      }
    }
    if (members[i].epilogue) {
      const array& add = *members[i].epilogue;
      const array& addend = *members[i].addend;
      // node.size() is rows * n. Token route: the epilogue spans every
      // token row; the addend is either the full (rows, n) residual or
      // the row-broadcast (n) bias vector (the shader takes the row
      // stride from in_strides).
      const size_t row_size = static_cast<size_t>(n);
      const bool broadcast_addend =
          token_route && addend.size() == row_size;
      size_t addend_expected = broadcast_addend ? row_size : node.size();
      if (add.dtype() != dtype || add.size() != node.size() ||
          add.primitive().stream() != stream || addend.dtype() != dtype ||
          (addend.size() != node.size() && !broadcast_addend) ||
          !whole_dense(addend, addend_expected) ||
          !input_ready(addend, stream)) {
        return false;
      }
      params.flags |= 256u << i;
    }
    params.shape[i] = static_cast<uint32_t>(n);
    total_groups +=
        (static_cast<uint32_t>(n) + group_columns - 1u) / group_columns;
  }
  if (swiglu_out &&
      (params.shape[0] != params.shape[1] || swiglu_out->dtype() != dtype ||
       swiglu_out->size() != members[0].node.size())) {
    return false;
  }
  if (swiglu_out) {
    // Paired epilogue: every workgroup computes the same column slice
    // of both weights, so the gate count is weight 0's alone.
    total_groups = (params.shape[0] + group_columns - 1u) / group_columns;
    params.flags |= 65536u;
  }
  if (total_groups > kMaxComputeGroupCountX) {
    return false;
  }
  params.operation = 4u;
  params.reduce_size = 64u;
  // DEC-44 dispatch-order probe (qmm_vec.comp bit 19): remap the fused
  // multi WG grid to a 64-wide transpose. Bit-identical output; the
  // kernel ignores the flag when the grid is not a multiple of 64.
  static const bool qmm_order_stride =
      omarchy::env_str("MLX_OMARCHY_QMM_ORDER") != nullptr &&
      std::string_view(omarchy::env_str("MLX_OMARCHY_QMM_ORDER")) == "stride";
  if (qmm_order_stride) {
    params.flags |= 524288u;  // bit 19: the DEC-44 permute's own bit
  }
  // Token route: rows 1..4 ride token4, rows 5..8 token8, rows 9..16 TWO
  // token8 passes (the token16 unroll miscompiles on AGX; per-row chains
  // are independent so two halves are bit-identical to one 16-row pass).
  // matrix_m carries the live pass token count; the single-row route
  // keeps 1 (the kv-window block below may still override it).
  const uint32_t pass_rows = token_route ? std::min(rows, 8u) : rows;
  params.matrix_m = token_route ? pass_rows : 1u;
  // Multi-token Add epilogues read the addend with a per-token row
  // stride: n for a full (rows, n) residual, 0 for a broadcast bias.
  if (token_route) {
    for (size_t i = 0; i < members.size(); ++i) {
      if (members[i].epilogue && !members[i].sum_window) {
        params.in_strides[i] = members[i].addend->size() ==
                static_cast<size_t>(params.shape[i])
            ? 0u
            : params.shape[i];
      }
    }
  }
  params.matrix_k = static_cast<uint32_t>(k);
  params.dims = static_cast<uint32_t>(members.size());
  uint64_t x_offset = x.offset() / x.itemsize();
  if (!compute_index_span_fits(x_offset, x.size())) {
    return false;
  }
  params.lhs_offset = static_cast<uint32_t>(x_offset);
  params.count = static_cast<uint32_t>(total_groups);

  // Producer-direct KV windows: a member's Add epilogue may store its
  // sum straight into an updated cache copy (see fused_chain.h), which
  // deletes the merged SliceUpdatePair dispatch for that layer. The
  // base copy of the cache is enqueued here so the rows land in order.
  bool any_kv_window = false;
  for (auto& member : members) {
    if (!member.sum_window) {
      continue;
    }
    auto& window = *member.sum_window;
    // The window may ride a raw member (no Add epilogue: the rounded
    // GEMV output row is stored straight into the window) or an
    // epilogue member (the Add sum is stored). Everything else about
    // the window contract is shared.
    if (window.node.data_shared_ptr() != nullptr ||
        window.base.data_shared_ptr() == nullptr ||
        (window.base.dtype() != float16 &&
         window.base.dtype() != bfloat16) ||
        !window.base.flags().row_contiguous ||
        window.base.size() != window.base.data_size() ||
        window.base.offset() % window.base.itemsize() != 0 ||
        !input_ready(window.base, stream)) {
      // The direct write cannot fire: keep the sum in its own buffer
      // and unwind the pair plan to the merged pair dispatch.
      abort_kv_direct();
      member.sum_window.reset();
      continue;
    }
    any_kv_window = true;
  }
  // Contract satisfied: allocate every output, then bind. Unused
  // weight slots bind the first member's output so every binding the
  // shader declares is a valid buffer.
  if (outgate != nullptr) {
    // The deleted Multiply's output materializes: workgroup 0 of the
    // dispatch writes the product it recomputes, so retained
    // references stay valid.
    outgate->x.set_data(allocator().malloc(outgate->x.nbytes()));
  }
  if (swiglu_out) {
    // The fold stores only the product; both member outputs alias it
    // so their retained references stay valid (their only readers
    // were the swiglu dispatch this fold deletes).
    swiglu_out->set_data(allocator().malloc(swiglu_out->nbytes()));
    Strides fold_strides(members[0].node.ndim(), 1);
    for (int i = members[0].node.ndim() - 2; i >= 0; --i) {
      fold_strides[i] =
          fold_strides[i + 1] * members[0].node.shape(i + 1);
    }
    array::Flags fold_flags;
    fold_flags.contiguous = true;
    fold_flags.row_contiguous = true;
    fold_flags.col_contiguous = false;
    members[0].node.copy_shared_buffer(
        *swiglu_out,
        fold_strides,
        fold_flags,
        members[0].node.size(),
        0);
    members[1].node.copy_shared_buffer(
        *swiglu_out,
        fold_strides,
        fold_flags,
        members[1].node.size(),
        0);
  } else {
    for (auto& member : members) {
      if (member.out_view) {
        // Dual-write: alias the member into the caller's parent at its
        // offset (the swiglu-fold copy_shared_buffer precedent); the
        // kernel stores through out_strides[i]. No fresh allocation.
        const auto& view = *member.out_view;
        Strides view_strides(member.node.ndim(), 1);
        for (int d = member.node.ndim() - 2; d >= 0; --d) {
          view_strides[d] =
              view_strides[d + 1] * member.node.shape(d + 1);
        }
        array::Flags view_flags;
        view_flags.contiguous = true;
        view_flags.row_contiguous = true;
        view_flags.col_contiguous = false;
        member.node.copy_shared_buffer(
            view.parent,
            view_strides,
            view_flags,
            member.node.size(),
            view.offset);
        continue;
      }
      member.node.set_data(allocator().malloc(member.node.nbytes()));
      if (member.epilogue) {
        member.epilogue->set_data(allocator().malloc(member.epilogue->nbytes()));
      }
      if (member.sum_window) {
        auto& window = *member.sum_window;
        bind_kv_window_storage(window, stream);
        commit_values_kv_write(window.node);
      }
    }
  }
  if (any_kv_window) {
    for (size_t i = 0; i < members.size(); ++i) {
      if (!members[i].sum_window) {
        continue;
      }
      const auto& window = *members[i].sum_window;
      params.in_strides[i] = window.row_gap;
      params.flags |= 4096u << i;
      if (token_route) {
        // The token column's out_strides[0]/matrix_m already carry
        // row0/token_count, so the window offset and head dim arrive
        // on spare scalars instead.
        params.aux_offset = window.offset;
        params.matrix_n = window.head_dim;
      } else {
        params.out_strides[i] = window.offset;
        params.matrix_m = window.head_dim;
      }
      if (!members[i].epilogue) {
        // Raw member: the kernel stores the rounded output into the
        // window without reading an addend (shader flags bit 18).
        params.flags |= 262144u;
      }
    }
  }
  if (rope_epi_active) {
    // Every refusal for this group already fired in the contract phase
    // above: the member allocation loop and the values KV-window commit
    // ran before this point, so nothing here may return false.
    const array& offset = rope_epi->q.rope.inputs()[1];
    auto& window = *rope_epi->k.window;
    bind_kv_window_storage(window, stream);
    rope_epi->q.rope.set_data(
        allocator().malloc(rope_epi->q.rope.nbytes()));
    encoder.add_temporary(rope_epi->q.rope);
    encoder.add_temporary(rope_epi->q.rope.inputs()[2]);
    encoder.add_temporary(rope_epi->k.rope.inputs()[2]);
    encoder.add_temporary(offset);
    encoder.add_temporary(rope_epi->k.rope.inputs()[1]);
    if (member_route) {
      const RopeEpiSide* route_sides[2] = {&rope_epi->q, &rope_epi->k};
      for (size_t mi = 0; mi < members.size(); ++mi) {
        auto& member = members[mi];
        const array& mw = member.node.inputs()[1];
        const array& mscales = member.node.inputs()[2];
        const array& mbiases = member.node.inputs()[3];
        const uint32_t m_groups = (params.shape[mi] + 7u) / 8u;
        int route_side = -1;
        for (int s = 0; s < 2; ++s) {
          if (route_sides[s]->member_index == mi) {
            route_side = s;
          }
        }
        ComputeParams mp = params;
        mp.rhs_offset =
            static_cast<uint32_t>(mw.offset() / mw.itemsize());
        mp.aux_offset =
            static_cast<uint32_t>(mscales.offset() / mscales.itemsize());
        mp.aux_size =
            static_cast<uint32_t>(mbiases.offset() / mbiases.itemsize());
        mp.matrix_m = rows;
        mp.matrix_n = params.shape[mi];
        mp.output_offset = static_cast<uint32_t>(
            member.node.offset() / member.node.itemsize());
        mp.flags = 0u;
        mp.in_strides[0] = mp.in_strides[1] = mp.in_strides[2] =
            mp.in_strides[3] = 0u;
        mp.out_strides[0] = mp.out_strides[1] = mp.out_strides[2] =
            mp.out_strides[3] = 0u;
        mp.shape[0] = mp.shape[1] = mp.shape[2] = mp.shape[3] = 0u;
        if (route_side < 0) {
          if (member.sum_window) {
            // Producer-direct KV window member: same kernel with flag
            // bit 4 — the store loop scatters each rounded output into
            // the window at offset + rt*head_dim + (c/head_dim)*row_gap
            // + c%head_dim (out_strides[0]=offset, dims=head_dim,
            // out_strides[1]=row_gap; flag bit 2 keeps the rope tail
            // off). The spare bindings carry fillers; epi_out is the
            // window itself.
            const auto& wnd = *member.sum_window;
            mp.flags = 16u | 4u;
            mp.dims = wnd.head_dim;
            mp.out_strides[0] = wnd.offset;
            mp.out_strides[1] = wnd.row_gap;
            std::array<ComputeBinding, 9> wb{
                binding(x),
                binding(mw),
                binding(mscales),
                binding(mbiases),
                binding(member.node),
                binding(member.node),
                binding(wnd.node),
                binding(member.node),
                encoder.resnorm_ticket_binding()};
            encoder.dispatch_compute(
                ComputeKernel::QmmVecQ4WordSubgroupRows8RopeEpiBF16,
                wb,
                mp,
                m_groups,
                1u,
                1u);
            continue;
          }
          mp.operation = 4u;
          mp.reduce_size = 64u;
          std::array<ComputeBinding, 5> mb{
              binding(x),
              binding(mw),
              binding(mscales),
              binding(mbiases),
              binding(member.node)};
          encoder.dispatch_compute(
              ComputeKernel::QmmVecQ4WordSubgroupRows8BF16,
              mb,
              mp,
              m_groups,
              1u,
              1u);
          continue;
        }
        const auto& eside = *route_sides[route_side];
        const array& eside_off = eside.rope.inputs()[1];
        mp.count = static_cast<uint32_t>(
            eside_off.offset() / eside_off.itemsize());
        mp.operation =
            std::bit_cast<uint32_t>(rope_epi->norm_eps);
        mp.lhs_size = static_cast<uint32_t>(eside.view_offset);
        mp.reduce_size = static_cast<uint32_t>(epi_d);
        mp.dims = static_cast<uint32_t>(rope_epi->dims / 2);
        mp.alpha = rope_epi->scale;
        mp.beta = static_cast<float>(
            std::log(static_cast<double>(rope_epi->base)) /
            (rope_epi->dims / 2));
        mp.shape[3] = static_cast<uint32_t>(epi_heads[route_side]);
        mp.flags = static_cast<uint32_t>(route_side) |
            (static_cast<uint32_t>(epi_pattern[route_side]) << 1u);
        {
          static const bool epi_no_tail =
              std::getenv("MLX_OMARCHY_ROPE_EPI_NOTAIL") != nullptr;
          if (epi_no_tail) {
            mp.flags |= 4u;
          }
          static const bool epi_no_rows =
              std::getenv("MLX_OMARCHY_ROPE_EPI_NOROWS") != nullptr;
          if (epi_no_rows) {
            mp.flags |= 8u;
          }
        }
        if (route_side == 0) {
          mp.output_size = static_cast<uint32_t>(
              rope_epi->q.rope.offset() /
              rope_epi->q.rope.itemsize());
        } else {
          mp.out_strides[0] = window.offset;
          mp.out_strides[1] = window.strides[0];
          mp.out_strides[2] = window.strides[1];
        }
        std::array<ComputeBinding, 9> sb{
            binding(x),
            binding(mw),
            binding(mscales),
            binding(mbiases),
            binding(member.node),
            binding(eside.rope.inputs()[2]),
            binding(route_side == 0 ? rope_epi->q.rope : window.node),
            binding(eside_off),
            encoder.resnorm_ticket_binding()};
        encoder.dispatch_compute(
            ComputeKernel::QmmVecQ4WordSubgroupRows8RopeEpiBF16,
            sb,
            mp,
            m_groups,
            1u,
            1u);
      }
    } else {
    // Params mirror the FastRopeNormBF16 contract on fields the token
    // member-dot code never reads; q rides the lhs_* names, k rhs_*.
    // The shader's push-constant struct ends at out_strides, so the
    // view (mat, t) strides are re-derived in the shader from the head
    // count and row length under the two contract patterns — flag
    // bit s picks each side's pattern — and the member indices and
    // head counts pack into the unused fourth member's shape slot.
    params.operation = std::bit_cast<uint32_t>(rope_epi->norm_eps);
    params.alpha = rope_epi->scale;
    params.beta = static_cast<float>(
        std::log(static_cast<double>(rope_epi->base)) /
        (rope_epi->dims / 2));
    params.reduce_size = static_cast<uint32_t>(epi_d);
    params.aux_size = static_cast<uint32_t>(rope_epi->dims / 2);
    params.lhs_size = static_cast<uint32_t>(rope_epi->q.view_offset);
    params.rhs_size = static_cast<uint32_t>(rope_epi->k.view_offset);
    params.output_size = static_cast<uint32_t>(
        rope_epi->q.rope.offset() / rope_epi->q.rope.itemsize());
    params.output_offset = window.offset;
    params.out_strides[1] = window.strides[0];
    params.out_strides[2] = window.strides[1];
    params.out_strides[3] = window.strides[2];
    params.rhs_offset = static_cast<uint32_t>(
        offset.offset() / offset.itemsize());
    // The keys offset rides the u16 addend3 slot; its element index is
    // the byte offset in u16 units (int32 storage is always u16-aligned).
    // params.count is unread by every qmm_vec leg.
    params.count = static_cast<uint32_t>(
        rope_epi->k.rope.inputs()[1].offset() / 2);
    params.shape[3] =
        static_cast<uint32_t>(rope_epi->q.member_index) |
        (static_cast<uint32_t>(rope_epi->k.member_index) << 2u) |
        (static_cast<uint32_t>(epi_heads[0]) << 4u) |
        (static_cast<uint32_t>(epi_heads[1]) << 16u);
    params.flags |= (epi_pattern[0] != 0 ? 1u : 0u) |
        (epi_pattern[1] != 0 ? 2u : 0u);
    {
      static const bool epi_no_tail =
          std::getenv("MLX_OMARCHY_ROPE_EPI_NOTAIL") != nullptr;
      if (epi_no_tail) {
        params.flags |= 4u;
      }
      static const bool epi_no_rows =
          std::getenv("MLX_OMARCHY_ROPE_EPI_NOROWS") != nullptr;
      if (epi_no_rows) {
        params.flags |= 8u;
      }
    }
    // Standard multi layout; the shader repurposes member 3's declared
    // slots: input_w3 = scalar position offset, scales3/biases3 =
    // per-side norm weights, output3 = query rope output, addend3
    // unused, sum3 = keys window. The ticket rides binding 25.
    std::array<ComputeBinding, kQmmVecMultiBindings + 1> epi_bindings{};
    epi_bindings[0] = binding(x);
    const ComputeBinding epi_filler = binding(members[0].node);
    for (uint32_t i = 0; i < kQmmVecMultiWeights; ++i) {
      const uint32_t base = 1 + i * kQmmVecMultiBindingsPerWeight;
      if (i < members.size()) {
        const auto& member = members[i];
        epi_bindings[base] = binding(member.node.inputs()[1]);
        epi_bindings[base + 1] = binding(member.node.inputs()[2]);
        epi_bindings[base + 2] = binding(member.node.inputs()[3]);
        epi_bindings[base + 3] = binding(member.node);
        epi_bindings[base + 4] = member.addend
            ? binding(*member.addend)
            : binding(member.node);
        epi_bindings[base + 5] = member.sum_window
            ? binding(member.sum_window->node)
            : (member.epilogue ? binding(*member.epilogue)
                               : binding(member.node));
      } else {
        for (uint32_t j = 0; j < kQmmVecMultiBindingsPerWeight; ++j) {
          epi_bindings[base + j] = epi_filler;
        }
      }
    }
    epi_bindings[19] = binding(offset);
    epi_bindings[20] = binding(rope_epi->q.rope.inputs()[2]);
    epi_bindings[21] = binding(rope_epi->k.rope.inputs()[2]);
    epi_bindings[22] = binding(rope_epi->q.rope);
    epi_bindings[23] = binding(rope_epi->k.rope.inputs()[1]);
    epi_bindings[24] = binding(window.node);
    epi_bindings[kQmmVecMultiBindings] =
        encoder.resnorm_ticket_binding();
    if (std::getenv("MLX_OMARCHY_ROPE_EPI_TRACE") != nullptr) {
      static int trd = 0;
      if (trd++ < 4) {
        std::fprintf(
            stderr,
            "[epi-ctr] dispatch: groups=%u bindings=%zu\n",
            total_groups,
            epi_bindings.size());
      }
    }
    encoder.dispatch_compute(
        ComputeKernel::QmmVecQ4MultiToken4RopeEpiSubgroupBF16,
        epi_bindings,
        params,
        total_groups,
        1u,
        1u);
    }
    commit_rope_kv_redirect(rope_epi->k.rope);
    if (rope_epi_done) {
      *rope_epi_done = true;
    }
    return true;
  }
  if (res_norm_active) {
    res_norm->out.set_data(allocator().malloc(res_norm->out.nbytes()));
    encoder.add_temporary(res_norm->weight);
    encoder.add_temporary(res_norm->out);
    params.alpha = res_norm->eps;
    params.lhs_size = static_cast<uint32_t>(res_norm->weight.size());
    params.rhs_offset = static_cast<uint32_t>(
        res_norm->weight.offset() / res_norm->weight.itemsize());
    if (outgate != nullptr) {
      params.flags |= 131072u;
      std::array<ComputeBinding, 13> rn_bindings{
          binding(outgate->x),
          binding(members[0].node.inputs()[1]),
          binding(members[0].node.inputs()[2]),
          binding(members[0].node.inputs()[3]),
          binding(members[0].node),
          binding(*members[0].addend),
          binding(*members[0].epilogue),
          binding(res_norm->weight),
          binding(res_norm->out),
          encoder.resnorm_ticket_binding(),
          binding(outgate->out),
          binding(outgate->gate),
          binding(outgate->x)};
      encoder.dispatch_compute(
          geom.outgate_resnorm,
          rn_bindings,
          params,
          total_groups,
          1u,
          1u);
    } else if (token_route) {
      // Token column resnorm: the multi binding layout (x + four
      // weight slots, unused slots filler-bound like the plain group
      // dispatch) with the norm weight/output and the ticket on the
      // free slots above binding 24.
      std::array<ComputeBinding, kQmmVecMultiBindings + 3> rn_bindings{};
      rn_bindings[0] = binding(x);
      rn_bindings[1] = binding(members[0].node.inputs()[1]);
      rn_bindings[2] = binding(members[0].node.inputs()[2]);
      rn_bindings[3] = binding(members[0].node.inputs()[3]);
      rn_bindings[4] = binding(members[0].node);
      rn_bindings[5] = binding(*members[0].addend);
      rn_bindings[6] = binding(*members[0].epilogue);
      const ComputeBinding rn_filler = binding(members[0].node);
      for (uint32_t b = 7u; b < kQmmVecMultiBindings; ++b) {
        rn_bindings[b] = rn_filler;
      }
      rn_bindings[kQmmVecMultiBindings] = binding(res_norm->weight);
      rn_bindings[kQmmVecMultiBindings + 1] = binding(res_norm->out);
      rn_bindings[kQmmVecMultiBindings + 2] =
          encoder.resnorm_ticket_binding();
      encoder.dispatch_compute(
          ComputeKernel::QmmVecQ4MultiToken4ResNormSubgroupBF16,
          rn_bindings,
          params,
          total_groups,
          1u,
          1u);
    } else if (resnorm_vec4_active) {
      std::array<ComputeBinding, 13> rn_bindings{
          binding(x),
          binding(members[0].node.inputs()[1]),
          binding(members[0].node.inputs()[2]),
          binding(members[0].node.inputs()[3]),
          binding(members[0].node),
          binding(*members[0].addend),
          binding(*members[0].epilogue),
          binding(res_norm->weight),
          binding(res_norm->out),
          encoder.resnorm_ticket_binding(),
          binding(*members[0].epilogue),
          binding(res_norm->weight),
          binding(res_norm->out)};
      if ((resnorm_kernel == ComputeKernel::QmmVecQ4ResNormVec4BF16R2S32W2 ||
           resnorm_kernel == ComputeKernel::QmmVecQ4ResNormVec4BF16R2S16W2) &&
          params.matrix_k % 512u == 0u &&
          (params.shape[0] == 2048u || params.shape[0] == 4096u) &&
          params.lhs_size != 1u && (params.rhs_offset & 7u) == 0u &&
          (members[0].node.offset() & 3u) == 0u &&
          (members[0].addend->offset() & 3u) == 0u &&
          (members[0].epilogue->offset() & 15u) == 0u &&
          (res_norm->out.offset() & 15u) == 0u &&
          omarchy::qmm_g14c_fast_only_default_part(
              encoder.device().capabilities().device_name)) {
        const char* spec_env = omarchy::env_str("MLX_OMARCHY_RESNORM_SPEC");
        if (resnorm_kernel == ComputeKernel::QmmVecQ4ResNormVec4BF16R2S32W2) {
          const bool spec_allow =
              (spec_env == nullptr || spec_env[0] == '\0' ||
               std::strcmp(spec_env, "0") != 0);
          if (spec_allow) {
            const auto& rn4_caps = encoder.device().capabilities();
            if (params.shape[0] == 2048u) {
              resnorm_kernel =
                  ComputeKernel::QmmVecQ4ResNormVec4BF16R2S32W2FastD2048;
            } else if (
                encoder.device().hardware_capabilities().subgroup_size == 32u &&
                rn4_caps.max_compute_work_group_invocations >= 992u &&
                rn4_caps.max_compute_work_group_size[0] >= 992u &&
                omarchy::qmm_g14c_resnorm_d4096_r2s31_t512_default_part(
                    rn4_caps.device_name)) {
              resnorm_kernel =
                  ComputeKernel::QmmVecQ4ResNormVec4BF16R2S31W2FastD4096T512;
            } else {
              resnorm_kernel =
                  ComputeKernel::QmmVecQ4ResNormVec4BF16R2S32W2FastD4096;
            }
          } else {
            resnorm_kernel = ComputeKernel::QmmVecQ4ResNormVec4BF16R2S32W2Fast;
          }
        } else {
          const bool spec_opt_in =
              (spec_env != nullptr && spec_env[0] != '\0' &&
               std::strcmp(spec_env, "0") != 0);
          if (spec_opt_in) {
            resnorm_kernel = (params.shape[0] == 2048u)
                ? ComputeKernel::QmmVecQ4ResNormVec4BF16R2S16W2FastD2048
                : ComputeKernel::QmmVecQ4ResNormVec4BF16R2S16W2FastD4096;
          } else {
            resnorm_kernel = ComputeKernel::QmmVecQ4ResNormVec4BF16R2S16W2Fast;
          }
        }
        if (res_norm->dead_qmm_out) {
          params.flags |= 0x1000000u;
        }
      } else if (
          resnorm_kernel == ComputeKernel::QmmVecQ4ResNormVec4BF16R2S32W2 &&
          params.matrix_k % 512u == 0u && params.shape[0] == 4096u &&
          params.lhs_size != 1u && (params.rhs_offset & 7u) == 0u &&
          (members[0].node.offset() & 3u) == 0u &&
          (members[0].addend->offset() & 3u) == 0u &&
          (members[0].epilogue->offset() & 15u) == 0u &&
          (res_norm->out.offset() & 15u) == 0u &&
          omarchy::qmm_resnorm_d4096_midsb_default_part(
              encoder.device().capabilities().device_name)) {
        const char* spec_env = omarchy::env_str("MLX_OMARCHY_RESNORM_SPEC");
        const bool spec_allow =
            (spec_env == nullptr || spec_env[0] == '\0' ||
             std::strcmp(spec_env, "0") != 0);
        if (spec_allow) {
          resnorm_kernel =
              ComputeKernel::QmmVecQ4ResNormVec4BF16R2S32W2FastD4096Midsb;
          if (res_norm->dead_qmm_out) {
            params.flags |= 0x1000000u;
          }
        }
      }
      const uint32_t rn4_groups =
          (resnorm_kernel ==
           ComputeKernel::QmmVecQ4ResNormVec4BF16R2S31W2FastD4096T512)
              ? omarchy::qmm_r2s31_groups(params.shape[0])
              : total_groups;
      encoder.dispatch_compute(
          resnorm_kernel,
          rn_bindings,
          params,
          rn4_groups,
          1u,
          1u);
    } else {
      const bool resnorm_vec =
          geom.resnorm == ComputeKernel::QmmVecQ4ResNormBF16R2S8W2 &&
          encoder.device().compute().binding_limit() >= 12u &&
          (params.shape[0] == 2048u || params.shape[0] == 2560u ||
           params.shape[0] == 4096u) &&
          omarchy::resnorm_vec_default_part(
              encoder.device().capabilities().device_name);
      if (resnorm_vec) {
        std::array<ComputeBinding, 12> rn_bindings{
            binding(x),
            binding(members[0].node.inputs()[1]),
            binding(members[0].node.inputs()[2]),
            binding(members[0].node.inputs()[3]),
            binding(members[0].node),
            binding(*members[0].addend),
            binding(*members[0].epilogue),
            binding(res_norm->weight),
            binding(res_norm->out),
            encoder.resnorm_ticket_binding(),
            binding(*members[0].epilogue),
            binding(res_norm->out)};
        auto rn_k = ComputeKernel::QmmVecQ4ResNormBF16R2S8W2Vec;
        if (params.matrix_k % 512u == 0u &&
            params.lhs_size != 1u && (params.rhs_offset & 7u) == 0u &&
            (members[0].node.offset() & 3u) == 0u &&
            (members[0].addend->offset() & 3u) == 0u &&
            (members[0].epilogue->offset() & 15u) == 0u &&
            (res_norm->weight.offset() & 15u) == 0u &&
            (res_norm->out.offset() & 15u) == 0u &&
            (omarchy::qmm_fast_only_default_part(
                 encoder.device().capabilities().device_name) ||
             (encoder.device().capabilities().device_name.find("G14C") !=
                  std::string::npos &&
              omarchy::qmm_g14c_fast_only_default_part(
                  encoder.device().capabilities().device_name)))) {
          const auto& rn_caps = encoder.device().capabilities();
          if (params.shape[0] == 2560u &&
              encoder.device().hardware_capabilities().subgroup_size == 32u &&
              rn_caps.max_compute_work_group_invocations >= 608u &&
              rn_caps.max_compute_work_group_size[0] >= 608u &&
              omarchy::qmm_resnorm_d2560_r2s19_up_default_part(
                  rn_caps.device_name)) {
            rn_k = ComputeKernel::QmmVecQ4ResNormBF16R2S19W2VecUpFast;
          } else if (params.shape[0] == 2560u &&
              encoder.device().hardware_capabilities().subgroup_size == 32u &&
              rn_caps.max_compute_work_group_invocations >= 640u &&
              rn_caps.max_compute_work_group_size[0] >= 640u &&
              omarchy::qmm_resnorm_d2560_r2s20_up_default_part(
                  rn_caps.device_name)) {
            rn_k = ComputeKernel::QmmVecQ4ResNormBF16R2S20W2VecUpFast;
          } else if (params.shape[0] == 2560u &&
              omarchy::qmm_resnorm_d2560_r2s10_default_part(
                  rn_caps.device_name)) {
            rn_k = ComputeKernel::QmmVecQ4ResNormBF16R2S10W2VecFast;
          } else {
            rn_k = ComputeKernel::QmmVecQ4ResNormBF16R2S8W2VecFast;
          }
          if (res_norm->dead_qmm_out) {
            params.flags |= 0x1000000u;
          }
        }
        const uint32_t rn_groups =
            (rn_k == ComputeKernel::QmmVecQ4ResNormBF16R2S19W2VecUpFast)
                ? omarchy::qmm_resnorm_d2560_r2s19_groups(params.shape[0])
                : ((rn_k == ComputeKernel::QmmVecQ4ResNormBF16R2S20W2VecUpFast)
                       ? (params.shape[0] / 40u)
                       : ((rn_k == ComputeKernel::QmmVecQ4ResNormBF16R2S10W2VecFast)
                              ? (params.shape[0] / 20u)
                              : total_groups));
        encoder.dispatch_compute(
            rn_k,
            rn_bindings,
            params,
            rn_groups,
            1u,
            1u);
      } else {
        std::array<ComputeBinding, 10> rn_bindings{
            binding(x),
            binding(members[0].node.inputs()[1]),
            binding(members[0].node.inputs()[2]),
            binding(members[0].node.inputs()[3]),
            binding(members[0].node),
            binding(*members[0].addend),
            binding(*members[0].epilogue),
            binding(res_norm->weight),
            binding(res_norm->out),
            encoder.resnorm_ticket_binding()};
        encoder.dispatch_compute(
            geom.resnorm,
            rn_bindings,
            params,
            total_groups,
            1u,
            1u);
      }
    }
    if (res_norm_done) {
      *res_norm_done = true;
    }
    return true;
  }
  if (dedicated_swiglu_active) {
    std::array<ComputeBinding, 8> sw_bindings{
        binding(x),
        binding(members[0].node.inputs()[1]),
        binding(members[0].node.inputs()[2]),
        binding(members[0].node.inputs()[3]),
        binding(members[1].node.inputs()[1]),
        binding(members[1].node.inputs()[2]),
        binding(members[1].node.inputs()[3]),
        binding(*swiglu_out)};
    auto sw_k = swiglu_kernel;
    if (sw_k == ComputeKernel::QmmVecQ4SwigluBF16R2S8W2 &&
        params.matrix_k % 512u == 0u && params.shape[0] % 8u == 0u &&
        omarchy::qmm_fast_only_default_part(
            encoder.device().capabilities().device_name)) {
      sw_k = ComputeKernel::QmmVecQ4SwigluBF16R2S8W2Fast;
    } else if (sw_k == ComputeKernel::QmmVecQ4SwigluBF16R1S4W2 &&
        params.matrix_k % 512u == 0u && params.shape[0] % 8u == 0u &&
        omarchy::qmm_g14c_fast_only_default_part(
            encoder.device().capabilities().device_name)) {
      sw_k = ComputeKernel::QmmVecQ4SwigluBF16R1S4W2Fast;
    } else if (sw_k == ComputeKernel::QmmVecQ4SwigluBF16R1S8W2 &&
        params.matrix_k % 512u == 0u && params.shape[0] % 8u == 0u &&
        omarchy::qmm_g14c_fast_only_default_part(
            encoder.device().capabilities().device_name)) {
      sw_k = ComputeKernel::QmmVecQ4SwigluBF16R1S8W2Fast;
    }
    encoder.dispatch_compute(
        sw_k,
        sw_bindings,
        params,
        total_groups,
        1u,
        1u);
    return true;
  }
  if (multi_r2s15_trim4_active) {
    std::array<ComputeBinding, 17> bindings4m{};
    bindings4m[0] = binding(x);
    for (uint32_t i = 0; i < 4u; ++i) {
      const uint32_t base = 1u + i * 4u;
      const auto& member = members[i];
      bindings4m[base] = binding(member.node.inputs()[1]);
      bindings4m[base + 1] = binding(member.node.inputs()[2]);
      bindings4m[base + 2] = binding(member.node.inputs()[3]);
      bindings4m[base + 3] = binding(member.node);
    }
    encoder.dispatch_compute(
        ComputeKernel::QmmVecQ4MultiSubgroupBF16R2S15W2UpfrontFast4M,
        bindings4m,
        params,
        total_groups,
        1u,
        1u);
    return true;
  }
  if (multi_r2s16_trim3_active || multi_r2s8_trim3_active) {
    std::array<ComputeBinding, 16> bindings3m{};
    bindings3m[0] = binding(x);
    const ComputeBinding filler3m = binding(members[0].node);
    for (uint32_t i = 0; i < 3u; ++i) {
      const uint32_t base = 1u + i * 5u;
      if (i < members.size()) {
        const auto& member = members[i];
        bindings3m[base] = binding(member.node.inputs()[1]);
        bindings3m[base + 1] = binding(member.node.inputs()[2]);
        bindings3m[base + 2] = binding(member.node.inputs()[3]);
        bindings3m[base + 3] = binding(member.node);
        bindings3m[base + 4] = member.sum_window
            ? binding(member.sum_window->node)
            : binding(member.node);
      } else {
        for (uint32_t j = 0; j < 5u; ++j) {
          bindings3m[base + j] = filler3m;
        }
      }
    }
    encoder.dispatch_compute(
        multi_r2s31_trim3_active
            ? ComputeKernel::QmmVecQ4MultiSubgroupBF16R2S31W2UpfrontFast3M
            : (multi_r2s32_trim3_active
                   ? ComputeKernel::QmmVecQ4MultiSubgroupBF16R2S32W2UpfrontFast3M
                   : (multi_r2s16_trim3_active
                          ? ComputeKernel::
                                QmmVecQ4MultiSubgroupBF16R2S16W2UpfrontFast3M
                          : ComputeKernel::
                                QmmVecQ4MultiSubgroupBF16R2S8W2UpfrontFast3M)),
        bindings3m,
        params,
        total_groups,
        1u,
        1u);
    return true;
  }
  for (size_t i = 0; i < members.size(); ++i) {
    if (!members[i].out_view) {
      continue;
    }
    // Dual-write strided store: bits 20..23 pick out_strides[i] + column.
    // A res_norm group returns above, so this loop only sees raw
    // dual-write members (the route refuses epilogue+view mixing).
    params.out_strides[i] = members[i].out_view->offset;
    params.flags |= 1048576u << i;
  }
  std::array<ComputeBinding, kQmmVecMultiBindings + 3> bindings{};
  bindings[0] = binding(outgate != nullptr ? outgate->x : x);
  const ComputeBinding filler = binding(members[0].node);
  for (uint32_t i = 0; i < kQmmVecMultiWeights; ++i) {
    uint32_t base = 1 + i * kQmmVecMultiBindingsPerWeight;
    if (i < members.size()) {
      const auto& member = members[i];
      bindings[base] = binding(member.node.inputs()[1]);
      bindings[base + 1] = binding(member.node.inputs()[2]);
      bindings[base + 2] = binding(member.node.inputs()[3]);
      bindings[base + 3] = binding(member.node);
      bindings[base + 4] =
          member.addend ? binding(*member.addend) : binding(member.node);
      bindings[base + 5] = member.sum_window
          ? binding(member.sum_window->node)
          : (member.epilogue ? binding(*member.epilogue)
                             : binding(member.node));
    } else {
      for (uint32_t j = 0; j < kQmmVecMultiBindingsPerWeight; ++j) {
        bindings[base + j] = filler;
      }
    }
  }
  if (swiglu_out) {
    bindings[1 + 3] = binding(*swiglu_out);
  }
  if (outgate != nullptr) {
    params.flags |= 131072u;  // flags bit 17, the out-gate prologue
    bindings[kQmmVecMultiBindings] = binding(outgate->out);
    bindings[kQmmVecMultiBindings + 1] = binding(outgate->gate);
    bindings[kQmmVecMultiBindings + 2] = binding(outgate->x);
  }
  auto kernel = outgate != nullptr
      ? ComputeKernel::QmmVecQ4MultiOutgateBF16
      : token_route
      ? (rows > 4
            ? (subgroup_ready
                  ? ComputeKernel::QmmVecQ4MultiToken8SubgroupBF16
                  : ComputeKernel::QmmVecQ4MultiToken8BF16)
            : (subgroup_ready
                  ? ComputeKernel::QmmVecQ4MultiToken4SubgroupBF16
                  : ComputeKernel::QmmVecQ4MultiToken4BF16))
      : subgroup_ready
      ? select_float_kernel(
            dtype,
            ComputeKernel::QmmVecQ4MultiSubgroupF32,
            ComputeKernel::QmmVecQ4MultiSubgroupF16,
            [&]() {
              // R2S16W2UpfrontFast is controlled directly by MLX_OMARCHY_MULTI_R2S16
              // (independently of MLX_OMARCHY_Q4_UPFRONT for R2S8W2).
              if (multi_r2s16_active) {
                return ComputeKernel::QmmVecQ4MultiSubgroupBF16R2S16W2UpfrontFast;
              }
              auto mk = qmm_geometry().multi;
              if (mk == ComputeKernel::QmmVecQ4MultiSubgroupBF16R2S8W2) {
                const char* up_env = omarchy::env_str("MLX_OMARCHY_Q4_UPFRONT");
                const bool up_want =
                    (up_env != nullptr && up_env[0] != '\0')
                        ? (std::strcmp(up_env, "0") != 0)
                        : omarchy::qmm_multi_upfront_default(qmm_dev_name);
                if (up_want) {
                  return ComputeKernel::QmmVecQ4MultiSubgroupBF16R2S8W2Upfront;
                }
              }
              return mk;
            }())
      : select_float_kernel(
            dtype,
            ComputeKernel::QmmVecQ4MultiF32,
            ComputeKernel::QmmVecQ4MultiF16,
            ComputeKernel::QmmVecQ4MultiBF16);
  if ((kernel == ComputeKernel::QmmVecQ4MultiSubgroupBF16R2S8W2 ||
       kernel == ComputeKernel::QmmVecQ4MultiSubgroupBF16R2S8W2Upfront) &&
      params.matrix_k % 512u == 0u) {
    bool all_n8 = true;
    for (size_t i = 0; i < members.size(); ++i) {
      if ((params.shape[i] % 8u) != 0u) {
        all_n8 = false;
        break;
      }
    }
    if (all_n8) {
      if (kernel == ComputeKernel::QmmVecQ4MultiSubgroupBF16R2S8W2 &&
          omarchy::qmm_fast_only_default_part(
              encoder.device().capabilities().device_name)) {
        kernel = (members.size() <= 3u)
            ? ComputeKernel::QmmVecQ4MultiSubgroupBF16R2S8W2Fast3w
            : ComputeKernel::QmmVecQ4MultiSubgroupBF16R2S8W2Fast;
      } else if (kernel ==
                     ComputeKernel::QmmVecQ4MultiSubgroupBF16R2S8W2Upfront &&
          omarchy::qmm_g14c_fast_only_default_part(
              encoder.device().capabilities().device_name)) {
        kernel = ComputeKernel::QmmVecQ4MultiSubgroupBF16R2S8W2UpfrontFast;
      }
    }
  }
  if (token_route && rows > 8u) {
    // Pass 1: rows 0..7; pass 2: rows 8..rows-1 via lhs_offset += 8*k,
    // out_strides[0] = 8, and matrix_m = rows - 8 (the shader's
    // token_count guard bounds pass-2 writes to the real tail; without
    // it a 9-row group would write rows 8..15 into a 9-row buffer).
    // The addend row-stride contract has no row base, so a folded
    // two-pass group composes instead (the fold is off at rows>1 by
    // default).
    for (auto& member : members) {
      if (member.epilogue) {
        return false;
      }
    }
    encoder.dispatch_compute(kernel, bindings, params, total_groups, 1u, 1u);
    const uint32_t tail_rows = rows - pass_rows;
    params.lhs_offset += pass_rows * static_cast<uint32_t>(k);
    params.out_strides[0] = pass_rows;
    params.matrix_m = tail_rows;
    encoder.dispatch_compute(kernel, bindings, params, total_groups, 1u, 1u);
    return true;
  }
  encoder.dispatch_compute(kernel, bindings, params, total_groups, 1u, 1u);
  return true;
}

bool dispatch_dense_gemv_group(
    std::vector<array>& nodes,
    const array& x,
    std::optional<KvDirectWindow>* sum_windows,
    const Stream& stream) {
  if (nodes.size() < 2 || nodes.size() > kDenseVecMultiWeights) {
    return false;
  }
  auto& encoder = get_command_encoder(stream);
  const auto& caps = encoder.device().capabilities();
  if (encoder.device().compute().binding_limit() < kDenseVecMultiBindings ||
      !caps.storage_buffer_16bit_access || !caps.shader_int16 ||
      (caps.subgroup_size != 32u &&
       caps.subgroup_size_32_admitted_max_wg < 32u) ||
      (caps.subgroup_operations &
       VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT) == 0u) {
    return false;
  }
  const array& x_view = nodes[0].inputs().at(0);
  if (x_view.dtype() != bfloat16 || x_view.ndim() < 2 ||
      x_view.shape(-2) != 1 ||
      x_view.size() != static_cast<size_t>(x_view.shape(-1)) ||
      x.dtype() != bfloat16 || x.size() != x_view.size() ||
      x.data_shared_ptr() == nullptr || !x.flags().row_contiguous ||
      x.strides().back() != 1 || !input_ready(x, stream) ||
      x.offset() % x.itemsize() != 0) {
    return false;
  }
  const int k = x_view.shape(-1);
  const uint64_t x_offset = x.offset() / x.itemsize();
  if (k <= 0 || k % 128 != 0 || (x_offset & 3u) != 0u ||
      !compute_index_span_fits(x_offset, x.size())) {
    return false;
  }

  ComputeParams params;
  params.lhs_offset = static_cast<uint32_t>(x_offset);
  params.matrix_k = static_cast<uint32_t>(k);
  params.dims = static_cast<uint32_t>(nodes.size());
  uint32_t total_groups = 0;
  for (size_t i = 0; i < nodes.size(); ++i) {
    const array& node = nodes[i];
    if (node.inputs().size() != 2 || node.dtype() != bfloat16 ||
        node.primitive().stream() != stream ||
        typeid(node.primitive()) != typeid(Matmul)) {
      return false;
    }
    const array& node_x = node.inputs()[0];
    const bool direct_input = node_x.id() == x.id();
    const bool aliased_input = node_x.dtype() == x.dtype() &&
        node_x.size() == x.size() && node_x.data_shared_ptr() != nullptr &&
        node_x.data_shared_ptr() == x.data_shared_ptr() &&
        node_x.offset() == x.offset() && node_x.flags().row_contiguous &&
        node_x.strides().back() == 1;
    if ((!direct_input && !aliased_input) || node_x.shape() != x_view.shape()) {
      return false;
    }
    const array& weight = node.inputs()[1];
    if (weight.dtype() != bfloat16 || weight.ndim() != node_x.ndim() ||
        weight.shape(-2) != k || weight.shape(-1) <= 0 ||
        weight.strides()[weight.ndim() - 2] != 1 ||
        weight.strides().back() != k ||
        weight.data_shared_ptr() == nullptr || !input_ready(weight, stream) ||
        weight.offset() % weight.itemsize() != 0) {
      return false;
    }
    const uint32_t n = static_cast<uint32_t>(weight.shape(-1));
    const uint64_t weight_offset = weight.offset() / weight.itemsize();
    const uint64_t weight_count = static_cast<uint64_t>(n) * k;
    if ((n & 3u) != 0u || node.size() != n ||
        (weight_offset & 3u) != 0u ||
        !compute_index_span_fits(weight_offset, weight_count)) {
      return false;
    }
    params.shape[i] = n;
    params.in_strides[i] = static_cast<uint32_t>(weight_offset);
    total_groups += n / 4u;
    if (total_groups > kMaxComputeGroupCountX) {
      return false;
    }
  }

  bool any_window = false;
  for (size_t i = 0; i < nodes.size(); ++i) {
    if (sum_windows && sum_windows[i]) {
      // All dispatch checks passed: install the KV window storage now so a
      // capability/shape refusal above never commits a direct write.
      bind_kv_window_storage(*sum_windows[i], stream);
      commit_values_kv_write(sum_windows[i]->node);
      any_window = true;
      continue;
    }
    nodes[i].set_data(allocator().malloc(nodes[i].nbytes()));
  }
  std::array<ComputeBinding, kDenseVecMultiBindings> bindings{};
  bindings[0] = binding(x);
  const ComputeBinding filler = binding(x);
  for (uint32_t i = 0; i < kDenseVecMultiWeights; ++i) {
    const uint32_t base = 1 + i * kDenseVecMultiBindingsPerWeight;
    if (i < nodes.size()) {
      bindings[base] = binding(nodes[i].inputs()[1]);
      bindings[base + 1] = (sum_windows && sum_windows[i])
          ? binding(sum_windows[i]->node)
          : binding(nodes[i]);
    } else {
      bindings[base] = filler;
      bindings[base + 1] = filler;
    }
  }
  capsim::require_backed(
      encoder.device(),
      caps,
      true,
      "MatmulVecMultiBF16",
      "subgroup_size==32||pin32_wg>=32+subgroup_ops_mask[SHUFFLE_RELATIVE]",
      (encoder.device().hardware_capabilities().subgroup_size == 32u ||
       encoder.device().hardware_capabilities()
               .subgroup_size_32_admitted_max_wg >= 32u) &&
          (encoder.device().hardware_capabilities().subgroup_operations &
           VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT) != 0u);
  if (any_window) {
    for (size_t i = 0; i < nodes.size(); ++i) {
      if (sum_windows && sum_windows[i]) {
        const auto& w = *sum_windows[i];
        params.flags |= 4096u << i;
        params.out_strides[i] = w.offset;
        params.matrix_n = w.row_gap;
        params.matrix_m = w.head_dim;
      }
    }
  }
  encoder.dispatch_compute(
      ComputeKernel::MatmulVecMultiBF16,
      bindings,
      params,
      total_groups,
      1u,
      1u);
  return true;
}
bool dispatch_rope_pair(
    std::array<array, 2>& nodes,
    const std::array<const RopePairNorm*, 2>& norms,
    const Stream& stream) {
  auto& encoder = get_command_encoder(stream);
  const auto& caps = encoder.device().capabilities();
  if (encoder.device().compute().binding_limit() < 8 ||
      !caps.shader_float16 || !caps.storage_buffer_16bit_access) {
    return false;
  }
  static int trio_refuse_trace = 0;
  bool trace_refusals =
      omarchy::env_str("MLX_OMARCHY_TRIO_TRACE") != nullptr &&
      trio_refuse_trace < 8;
  auto refuse = [&](const char* why) {
    if (trace_refusals) {
      ++trio_refuse_trace;
      std::fprintf(stderr, "[trio-pair] refuse: %s\n", why);
    }
    return false;
  };
  array& q_node = nodes[0];
  array& k_node = nodes[1];
  const auto& rope =
      static_cast<const mlx::core::fast::RoPE&>(q_node.primitive());
  const auto& rope_k =
      static_cast<const mlx::core::fast::RoPE&>(k_node.primitive());
  // Norm payload: the planner passes each side's fold-stashed pre-norm
  // input, weight and eps; a 3-input rope_rms_norm primitive carries the
  // same payload inline. Either way the pair kernel folds the RMSNorm
  // inside the launch, so the side input is the PRE-NORM tensor (for a
  // fold pair the rope's own inputs()[0] is the norm output the claimed
  // norm node never materialized).
  std::optional<RopePairNorm> prim_norms[2];
  const RopePairNorm* side_norms[2]{norms[0], norms[1]};
  if (side_norms[0] == nullptr && q_node.inputs().size() == 3 &&
      rope.has_norm() && k_node.inputs().size() == 3 &&
      rope_k.has_norm()) {
    prim_norms[0].emplace(RopePairNorm{
        q_node.inputs()[0], q_node.inputs()[2], rope.norm_eps()});
    prim_norms[1].emplace(RopePairNorm{
        k_node.inputs()[0], k_node.inputs()[2], rope_k.norm_eps()});
    side_norms[0] = &*prim_norms[0];
    side_norms[1] = &*prim_norms[1];
  }
  if ((side_norms[0] != nullptr) != (side_norms[1] != nullptr)) {
    return refuse("one-sided norm pair");
  }
  // The settle roots are the raw side inputs: the pre-norm x for a
  // fold side, the rope's own input otherwise. A fold view replays on
  // top after its x is resident (below).
  const array& q_in_raw =
      side_norms[0] != nullptr ? side_norms[0]->x : q_node.inputs()[0];
  const array& k_in_raw =
      side_norms[1] != nullptr ? side_norms[1]->x : k_node.inputs()[0];
  const array& offset = q_node.inputs()[1];
  auto settled = [](const array& a) {
    return a.data_shared_ptr() != nullptr;
  };
  if (!settled(q_in_raw) || !settled(k_in_raw)) {
    // Pre-settle the unsettled producer chains: the pair fires at the
    // first member while bfs_max_width tape segments can leave that
    // member's own producers unscheduled. The single path tolerates
    // that only because its eval comes later; the pair must bind both
    // inputs now. The offset is a host constant (checked by the
    // shared-offset contract), so only the two input chains need
    // settling.
    //
    // The chains are linear and short (Transpose <- Reshape <- bias-Add
    // <- GEMV group), and every deeper ancestor is already evaluated by
    // the outer tape, so record only the unsettled run, producer-first,
    // with the same per-node work the tape loop performs (gpu::eval +
    // status marking; no finalize - the enclosing frame owns the open
    // command buffer). settle() schedules exactly these nodes too, but
    // its degree pass also walks the chain's evaluated ancestors - the
    // residual stream makes every earlier layer one - which is O(graph)
    // host work per pair and O(graph^2) per token: the measured ctx1053
    // bottleneck. Any chain that is not a linear same-stream run
    // (fan-in, tracer, odd status) falls back to the bounded ancestor
    // eval below, which produces the identical dispatch schedule.
    std::vector<array> chain;
    bool linear = true;
    for (const array* leaf : {&q_in_raw, &k_in_raw}) {
      array cur = *leaf;
      while (linear && cur.data_shared_ptr() == nullptr) {
        if (chain.size() >= 64 || cur.is_tracer() || !cur.has_primitive() ||
            cur.status() != array::Status::unscheduled ||
            cur.primitive().stream() != q_node.primitive().stream()) {
          linear = false;
          break;
        }
        chain.push_back(cur);
        std::optional<array> next;
        for (const auto& in : cur.inputs()) {
          if (in.data_shared_ptr() != nullptr) {
            continue;
          }
          if (next) {
            linear = false; // fan-in: not a linear chain
            break;
          }
          next = in;
        }
        if (!linear) {
          break;
        }
        if (!next) {
          break; // chain head: every producer is resident
        }
        cur = std::move(*next);
      }
      if (!linear) {
        break;
      }
    }
    if (linear) {
      for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
        // The two leaves can share an ancestor (a fused QKV projection
        // feeding both sides through different views): the first eval
        // detaches it, so a second gpu::eval would dispatch a detached
        // node. Skip anything that came resident between the walk and
        // this pass, or already produced by an earlier chain member.
        if (it->data_shared_ptr() != nullptr) {
          continue;
        }
        gpu::eval(*it);
        it->set_status(array::Status::evaluated);
        for (auto& sib : it->siblings()) {
          sib.set_status(array::Status::evaluated);
        }
      }
    } else {
      // Non-linear roots (shared QKV producer, residual fan-in).
      // settle() runs a fresh eval_impl whose nested fusion scope
      // re-plans roles on a partial tape window: an ancestor rope the
      // outer scope pairs or folds can land there uncovered and reach
      // eval_gpu with its claimed-norm input never materialized.
      // Evaluate the unsettled ancestors directly in dependency order
      // instead; every gpu::eval resolves through this scope's roles
      // exactly as the outer tape loop resolves it.
      std::vector<array> order;
      bool same_stream = true;
      {
        std::unordered_set<uintptr_t> seen;
        std::vector<std::pair<array, size_t>> stack;
        stack.emplace_back(q_in_raw, 0);
        stack.emplace_back(k_in_raw, 0);
        while (!stack.empty() && same_stream) {
          auto& [cur, idx] = stack.back();
          if (idx == 0 &&
              (!seen.insert(cur.id()).second || !cur.has_primitive() ||
               cur.data_shared_ptr() != nullptr ||
               cur.status() != array::Status::unscheduled)) {
            stack.pop_back();
            continue;
          }
          if (idx == 0 && cur.primitive().stream() != stream) {
            same_stream = false;
            break;
          }
          if (idx < cur.inputs().size()) {
            array in = cur.inputs()[idx];
            ++idx;
            stack.emplace_back(std::move(in), 0);
            continue;
          }
          order.push_back(std::move(cur));
          stack.pop_back();
        }
      }
      if (!same_stream) {
        // A cross-stream ancestor needs eval_impl's fence pass. The
        // stream mix has never shipped an uncovered rope ancestor, so
        // keep the historical settle() fallback for it.
        std::vector<array> chains;
        if (!settled(q_in_raw)) {
          chains.push_back(q_in_raw);
        }
        if (!settled(k_in_raw)) {
          chains.push_back(k_in_raw);
        }
        settle(chains);
      } else {
        for (auto& n : order) {
          if (n.data_shared_ptr() != nullptr ||
              n.status() != array::Status::unscheduled ||
              !n.has_primitive()) {
            continue;
          }
          if (n.primitive().device() == mlx::core::Device::gpu) {
            gpu::eval(n);
          } else {
            cpu::eval(n);
          }
          n.set_status(array::Status::evaluated);
          for (auto& sib : n.siblings()) {
            sib.set_status(array::Status::evaluated);
          }
        }
      }
    }
  }
  if (!settled(q_in_raw) || !settled(k_in_raw) || !settled(offset)) {
    auto dump_settled = [](const array& in, const char* side) {
      array cur = in;
      for (int hop = 0; hop < 5 && cur.has_primitive(); ++hop) {
        std::fprintf(
            stderr,
            "[trio-settle] %s hop%d %s settled=%d status=%d size=%zu\n",
            side,
            hop,
            cur.primitive().name(),
            static_cast<int>(cur.data_shared_ptr() != nullptr),
            static_cast<int>(cur.status()),
            cur.size());
        if (cur.inputs().empty()) {
          break;
        }
        cur = cur.inputs()[0];
      }
    };
    std::fprintf(
        stderr,
        "[trio-pair] unsettled: q=%d k=%d off=%d\n",
        static_cast<int>(settled(q_in_raw)),
        static_cast<int>(settled(k_in_raw)),
        static_cast<int>(settled(offset)));
    if (!settled(q_in_raw)) {
      dump_settled(q_in_raw, "q");
    }
    if (!settled(k_in_raw)) {
      dump_settled(k_in_raw, "k");
    }
    return refuse("partner input not settled");
  }
  if (settled(q_node) || settled(k_node)) {
    // The settle's nested evals can reach a member through an ancestor
    // chain: the fold fallback materializes it without its partner, and
    // this dispatch would set_data over the live buffer and write it a
    // second time.
    return refuse("pair member materialized during settle");
  }
  // A fold side whose rope read the norm through a view replays that
  // view over the contiguous pre-norm buffer, exactly like
  // dispatch_rope_norm_fold: per-row norm and the view commute, so the
  // kernel addresses x with the view's layout.
  auto contiguous_strides = [](const Shape& shape) {
    Strides strides(shape.size(), 0);
    strides.back() = 1;
    for (int ax = static_cast<int>(shape.size()) - 2; ax >= 0; --ax) {
      strides[ax] = strides[ax + 1] * shape[ax + 1];
    }
    return strides;
  };
  std::optional<array> side_views[2];
  if (side_norms[0] != nullptr) {
    for (int s = 0; s < 2; ++s) {
      if (!side_norms[s]->view.has_value()) {
        continue;
      }
      const array& xv = side_norms[s]->x;
      const array& view = *side_norms[s]->view;
      Strides src_strides;
      if (typeid(*side_norms[s]->view_prim) == typeid(Transpose)) {
        const auto& axes =
            static_cast<const Transpose&>(*side_norms[s]->view_prim)
                .state();
        Strides parent = contiguous_strides(xv.shape());
        if (axes.size() != static_cast<size_t>(view.ndim())) {
          return refuse("norm pair view axes");
        }
        src_strides = Strides(axes.size(), 0);
        for (size_t ax = 0; ax < axes.size(); ++ax) {
          if (axes[ax] < 0 ||
              static_cast<size_t>(axes[ax]) >= parent.size()) {
            return refuse("norm pair view axes");
          }
          src_strides[ax] = parent[axes[ax]];
        }
      } else {
        src_strides = contiguous_strides(view.shape());
      }
      if (src_strides.back() != 1 || !xv.flags().row_contiguous ||
          xv.size() != xv.data_size() ||
          view.offset() % view.itemsize() != 0 ||
          view.shape(-1) != xv.shape(-1)) {
        return refuse("norm pair view contract");
      }
      array vx(view.shape(), xv.dtype(), nullptr, {});
      array::Flags vflags{};
      vflags.contiguous = true;
      vflags.row_contiguous = true;
      vflags.col_contiguous = true;
      int64_t f_stride = 1;
      int64_t b_stride = 1;
      for (int i = 0, ri = view.ndim() - 1; i < view.ndim(); ++i, --ri) {
        vflags.col_contiguous &=
            (src_strides[i] == f_stride || view.shape(i) == 1);
        f_stride *= view.shape(i);
        vflags.row_contiguous &=
            (src_strides[ri] == b_stride || view.shape(ri) == 1);
        b_stride *= view.shape(ri);
      }
      vx.copy_shared_buffer(
          xv,
          src_strides,
          vflags,
          xv.data_size(),
          view.offset() / view.itemsize());
      vx.set_status(array::Status::available);
      side_views[s] = std::move(vx);
    }
  }
  const array& q_in = side_views[0] ? *side_views[0] : q_in_raw;
  const array& k_in = side_views[1] ? *side_views[1] : k_in_raw;
  // Two pairable forms: the f16 elementwise pair (FastTrioRopePairF16,
  // 2-input ropes) and the bf16 norm-carrying pair (FastRopeNormPair*
  // kernels). The norm payload is the planner's fold stash (pre-norm
  // input + RMSNorm weight + eps) or a 3-input rope_rms_norm primitive;
  // either way the pair reproduces each side's fused norm+rope dispatch
  // bit for bit, so one launch replaces the two per-layer norm+rope
  // launches of the decode step.
  const bool norm_pair = side_norms[0] != nullptr;
  const Dtype pair_dtype = norm_pair ? bfloat16 : float16;
  if (q_node.inputs().size() != k_node.inputs().size() ||
      (!norm_pair && q_node.inputs().size() != 2) ||
      q_node.dtype() != pair_dtype || k_node.dtype() != pair_dtype ||
      q_in.dtype() != pair_dtype || k_in.dtype() != pair_dtype ||
      (norm_pair && side_norms[0]->eps != side_norms[1]->eps)) {
    return refuse("dtype or rope form mismatch");
  }
  if (norm_pair) {
    const array& w_q = side_norms[0]->w;
    const array& w_k = side_norms[1]->w;
    if (std::get<2>(rope.state()) ||
        fast::RoPE::use_fallback(q_node.primitive().stream()) ||
        w_q.dtype() != bfloat16 || w_k.dtype() != bfloat16 ||
        w_q.size() != w_k.size() ||
        !settled(w_q) || !settled(w_k) ||
        w_q.offset() % w_q.itemsize() != 0 ||
        w_k.offset() % w_k.itemsize() != 0 ||
        ((w_q.offset() / w_q.itemsize()) |
         (w_k.offset() / w_k.itemsize()) |
         (q_in.offset() / q_in.itemsize()) |
         (k_in.offset() / k_in.itemsize())) % 2 != 0) {
      return refuse("norm pair contract mismatch");
    }
    // The packed word store covers a word only when both lanes are
    // written: the rotation half must be even (RoPE::eval_gpu's
    // "bf16 odd rotation pair" contract), and the weight covers the row.
    if (w_q.size() != static_cast<size_t>(q_in.shape(-1)) ||
        (std::get<1>(rope.state()) / 2) % 2 != 0) {
      return refuse("norm pair weight or rotation size");
    }
  }
  if (rope.state() != rope_k.state() ||
      k_node.inputs().size() != q_node.inputs().size()) {
    return refuse("rope state mismatch");
  }
  if (offset.size() != 1) {
    return refuse("offset not scalar");
  }
  if (!(offset.id() == k_node.inputs()[1].id() ||
        (offset.size() == 1 && k_node.inputs()[1].size() == 1 &&
         offset.dtype() == int32 && k_node.inputs()[1].dtype() == int32 &&
         offset.status() == array::Status::available &&
         !offset.has_primitive() &&
         k_node.inputs()[1].status() == array::Status::available &&
         !k_node.inputs()[1].has_primitive() &&
         offset.item<int>() == k_node.inputs()[1].item<int>()))) {
    return refuse("offset not shared host-constant");
  }
  // Input readiness is the evaluator tape contract, exactly as for the
  // single RoPE dispatch: data_shared_ptr() can read as null for a
  // lazily-installed producer buffer at this point while the binding is
  // still valid (measured on a 16-inch M1 Max - the null checks refused every pair
  // while the ordinary path produced pinned digests from the same
  // arrays), so no null or input_ready probe happens here.
  if (q_in.offset() % q_in.itemsize() != 0 ||
      k_in.offset() % k_in.itemsize() != 0) {
    return refuse("input offset unaligned");
  }
  const int dims = std::get<1>(rope.state());
  const bool traditional = std::get<2>(rope.state());
  const float base = std::get<3>(rope.state());
  const float scale = std::get<4>(rope.state());
  const int D = q_in.shape(-1);
  const int T = q_in.shape(-2);
  // Per-side input layout: the two layouts the single RoPE kernel
  // serves without a copy - row contiguous, or the regular 4D
  // head/seq transposed view - resolved to (matrix, time) strides with
  // an implicit feature stride of 1. Anything else (the single path
  // makes a contiguous temporary there) refuses the pair.
  auto side_layout = [&](const array& in) -> std::optional<
      std::pair<uint32_t, uint32_t>> {
    if (in.flags().row_contiguous) {
      return std::make_pair(
          static_cast<uint32_t>(T * D), static_cast<uint32_t>(D));
    }
    if (in.ndim() == 4) {
      const int64_t n = in.shape(1);
      if (in.strides()[0] == static_cast<int64_t>(T) * n * D &&
          in.strides()[1] == D &&
          in.strides()[2] == static_cast<int64_t>(n) * D &&
          in.strides()[3] == 1) {
        return std::make_pair(
            static_cast<uint32_t>(D), static_cast<uint32_t>(n) * D);
      }
      // Transposed slice of a wider row-contiguous [B,T,W,D] producer
      // buffer (a fused GEMV output): per-head stride D, per-time
      // stride W*D, batch stride T*W*D. The kernel addresses each side
      // through (matrix, time) strides only, so any W works; the
      // feature stride must stay 1. Row-contiguous inputs never reach
      // this branch (resolved above).
      if (in.strides()[1] == D && in.strides()[3] == 1 &&
          in.strides()[2] % D == 0 &&
          (in.shape(0) == 1 ||
           in.strides()[0] ==
               static_cast<int64_t>(T) * in.strides()[2])) {
        return std::make_pair(
            static_cast<uint32_t>(D),
            static_cast<uint32_t>(in.strides()[2]));
      }
    }
    return std::nullopt;
  };
  auto q_layout = side_layout(q_in);
  auto k_layout = side_layout(k_in);
  if (!q_layout || !k_layout) {
    if (trace_refusals) {
      auto stride_at = [](const array& a, int i) {
        return i < a.ndim() ? a.strides()[i] : int64_t(-1);
      };
      std::fprintf(
          stderr,
          "[trio-pair] layout: q ndim=%d rowc=%d strides=%lld,%lld,%lld,%lld"
          " k ndim=%d rowc=%d strides=%lld,%lld,%lld,%lld\n",
          static_cast<int>(q_in.ndim()),
          static_cast<int>(q_in.flags().row_contiguous),
          static_cast<long long>(stride_at(q_in, 0)),
          static_cast<long long>(stride_at(q_in, 1)),
          static_cast<long long>(stride_at(q_in, 2)),
          static_cast<long long>(stride_at(q_in, 3)),
          static_cast<int>(k_in.ndim()),
          static_cast<int>(k_in.flags().row_contiguous),
          static_cast<long long>(stride_at(k_in, 0)),
          static_cast<long long>(stride_at(k_in, 1)),
          static_cast<long long>(stride_at(k_in, 2)),
          static_cast<long long>(stride_at(k_in, 3)));
    }
    return refuse("input layout unsupported");
  }
  const bool q_transposed = !q_in.flags().row_contiguous;
  const bool k_transposed = !k_in.flags().row_contiguous;
  if (q_in.ndim() != k_in.ndim() || k_in.shape(-1) != D ||
      k_in.shape(-2) != T || D != dims || dims % 2 != 0) {
    return refuse("shape mismatch");
  }
  int64_t heads_q = 1;
  for (int i = 1; i < q_in.ndim() - 2; ++i) {
    heads_q *= q_in.shape(i);
  }
  int64_t heads_k = 1;
  for (int i = 1; i < k_in.ndim() - 2; ++i) {
    heads_k *= k_in.shape(i);
  }
  const uint32_t half = static_cast<uint32_t>(dims / 2);
  const uint64_t cnt_q =
      static_cast<uint64_t>(q_in.shape(0)) * heads_q * T * half;
  const uint64_t cnt_k =
      static_cast<uint64_t>(k_in.shape(0)) * heads_k * T * half;
  const uint64_t total = cnt_q + cnt_k;
  if (cnt_q == 0 || cnt_k == 0 ||
      q_node.size() != static_cast<size_t>(2 * cnt_q) ||
      k_node.size() != static_cast<size_t>(2 * cnt_k) ||
      total > std::numeric_limits<uint32_t>::max() ||
      (total + 255u) / 256u > kMaxComputeGroupCountX) {
    return refuse("count or size consistency");
  }
  const uint64_t q_off = q_in.offset() / q_in.itemsize();
  const uint64_t k_off = k_in.offset() / k_in.itemsize();
  const uint64_t off_off = offset.offset() / offset.itemsize();
  if (!compute_index_span_fits(q_off, q_in.size()) ||
      !compute_index_span_fits(k_off, k_in.size()) ||
      !compute_index_span_fits(off_off, offset.size())) {
    return refuse("offset span does not fit");
  }
  // The producer-direct KV window re-check mirrors RoPE::eval_gpu:
  // find_rope_kv_redirect only fires once the values side committed,
  // and a committed-but-undispatchable window refuses there; un-plan
  // here so the ordinary path raises the same contract error.
  KvDirectWindow* kv_window = find_rope_kv_redirect(k_node);
  if (kv_window) {
    auto& window = *kv_window;
    if (window.node.data_shared_ptr() != nullptr ||
        window.base.data_shared_ptr() == nullptr ||
        window.base.dtype() != k_node.dtype() ||
        !window.base.flags().row_contiguous ||
        window.base.size() != window.base.data_size() ||
        window.base.offset() % window.base.itemsize() != 0 ||
        !input_ready(window.base, stream)) {
      return refuse("kv window not dispatchable");
    }
  }
  // One gate call covers both sides: the shared offset, T, dims, base,
  // and scale make the theta bound identical.
  fast::rope_trig_gate(
      "rope_pair", q_in, offset, nullptr, dims, base, scale, q_node);
  if (norm_pair) {
    // Refuse before any buffer is bound or allocated below: the pair
    // kernel carries the weight element offsets and the kv-window word
    // parity in 32-bit fields.
    if (!compute_index_span_fits(
            side_norms[0]->w.offset() / side_norms[0]->w.itemsize(),
            side_norms[0]->w.size()) ||
        !compute_index_span_fits(
            side_norms[1]->w.offset() / side_norms[1]->w.itemsize(),
            side_norms[1]->w.size()) ||
        (kv_window &&
         ((kv_window->offset | kv_window->strides[0] |
           kv_window->strides[1]) &
          1u) != 0u)) {
      return refuse("norm pair offsets do not fit");
    }
    // The kernel stages each norm row through shared rounded[256] and
    // block_values[256] (shaders/fast_rope_norm_pair.comp); the single
    // fused-norm route carries the same D <= 256 host guard.
    if (D > 256) {
      return refuse("norm pair row over shared bound");
    }
  }
  if (kv_window) {
    auto& window = *kv_window;
    bind_kv_window_storage(window, stream);
  } else {
    k_node.set_data(allocator().malloc(k_node.nbytes()));
  }
  q_node.set_data(allocator().malloc(q_node.nbytes()));
  array& k_out = kv_window ? kv_window->node : k_node;
  if (norm_pair) {
    // One workgroup per rotation row per side. The fields carry the
    // fast_rope_norm.comp contract doubled per side; see
    // shaders/fast_rope_norm_pair.comp for the mapping. The query side
    // writes a fresh row-contiguous output; the keys side writes the
    // same or the producer-direct KV window when one is planned.
    const array& w_q = side_norms[0]->w;
    const array& w_k = side_norms[1]->w;
    const uint64_t wq_off = w_q.offset() / w_q.itemsize();
    const uint64_t wk_off = w_k.offset() / w_k.itemsize();
    const uint32_t rows_q = static_cast<uint32_t>(
        q_in.shape(0) * static_cast<int64_t>(heads_q) * T);
    const uint32_t rows_k = static_cast<uint32_t>(
        k_in.shape(0) * static_cast<int64_t>(heads_k) * T);
    ComputeParams params;
    params.count = rows_q + rows_k;
    params.lhs_size = rows_q;
    params.rhs_size = rows_k;
    params.operation = std::bit_cast<uint32_t>(side_norms[0]->eps);
    params.reduce_size = static_cast<uint32_t>(D);
    params.lhs_offset = static_cast<uint32_t>(q_off);
    params.rhs_offset = static_cast<uint32_t>(k_off);
    params.output_offset = 0u;
    params.aux_size = kv_window ? kv_window->offset : 0u;
    params.aux_offset = static_cast<uint32_t>(off_off);
    // Same offset-stride contract as the single norm dispatch: a scalar
    // offset broadcasts to every batch row, anything else strides by row.
    params.matrix_m = static_cast<uint32_t>(
        offset.size() == 1 || offset.ndim() == 0 ? 0 : offset.strides()[0]);
    params.matrix_n = static_cast<uint32_t>(wq_off);
    params.matrix_k = static_cast<uint32_t>(wk_off);
    params.flags = 1u | (q_transposed ? 4u : 0u) | (k_transposed ? 8u : 0u);
    params.alpha = scale;
    params.beta = static_cast<float>(std::log(base) / half);
    params.dims = half;
    params.shape[0] = static_cast<uint32_t>(heads_q);
    params.shape[1] = static_cast<uint32_t>(heads_k);
    params.shape[2] = static_cast<uint32_t>(T);
    params.shape[3] = static_cast<uint32_t>(D);
    params.in_strides[0] = q_layout->first;
    params.in_strides[1] = q_layout->second;
    params.in_strides[2] = k_layout->first;
    params.in_strides[3] = k_layout->second;
    params.out_strides[0] = static_cast<uint32_t>(T * D);
    params.out_strides[1] = static_cast<uint32_t>(D);
    params.out_strides[2] = kv_window ? kv_window->strides[0]
                                      : static_cast<uint32_t>(T * D);
    params.out_strides[3] = kv_window ? kv_window->strides[1]
                                      : static_cast<uint32_t>(D);
    const ComputeBinding filler = binding(q_in);
    std::array<ComputeBinding, 8> bindings{
        binding(q_in),
        binding(k_in),
        binding(q_node),
        binding(k_out),
        binding(w_q),
        binding(w_k),
        binding(offset),
        filler};
    // Same D=128 carve-out as the solo fused dispatch (RoPE::eval_gpu):
    // the shared shape guard never serves 128, so the pair kernel takes
    // the subgroup-tree build at decode row counts on the parts of
    // norm_apple_128_default_part. lhs_size/rhs_size are the per-side row
    // counts (q then k); the solo site's 64-row bound applies per side.
    // The fused == composed bit checks bound the rounding order delta.
    const bool apple_pair =
        params.reduce_size == 128u
            ? params.lhs_size <= 64u && params.rhs_size <= 64u &&
                    apple_norm_128_allowed(encoder.device()) &&
                    apple_norm_subgroup_ready(encoder.device())
            : apple_norm_enabled(
                  encoder.device(),
                  static_cast<size_t>(params.reduce_size),
                  static_cast<size_t>(params.count));
    // D <= 128 rows run the 64-thread two-elements-per-thread build (M2D-3)
    // when the Apple norm path is not selected: the composed chain selects
    // the shared-tree norm at these widths, so the W64 tree over
    // ROW_CAP=128 keeps the identical association.
    const bool pair_w64 =
        !apple_pair && static_cast<size_t>(params.reduce_size) <= 128u;
    encoder.dispatch_compute(
        apple_pair ? ComputeKernel::FastRopeNormPairAppleBF16
                   : (pair_w64 ? ComputeKernel::FastRopeNormPairBF16W64
                               : ComputeKernel::FastRopeNormPairBF16),
        bindings,
        params,
        std::min(params.count, omarchy::kMaxComputeGroupCountX));
    if (kv_window) {
      commit_rope_kv_redirect(k_node);
    }
    return true;
  }
  ComputeParams params;
  params.count = static_cast<uint32_t>(total);
  params.lhs_size = static_cast<uint32_t>(cnt_q);
  params.rhs_size = static_cast<uint32_t>(cnt_k);
  params.lhs_offset = static_cast<uint32_t>(q_off);
  params.rhs_offset = static_cast<uint32_t>(k_off);
  params.output_offset = kv_window ? kv_window->offset : 0u;
  params.aux_offset = static_cast<uint32_t>(off_off);
  params.matrix_m = 0u;
  params.flags = 1u | (traditional ? 2u : 0u) |
      (q_transposed ? 4u : 0u) | (k_transposed ? 8u : 0u);
  params.alpha = scale;
  params.beta = static_cast<float>(std::log(base) / half);
  params.dims = half;
  params.shape[0] = static_cast<uint32_t>(heads_q);
  params.shape[1] = static_cast<uint32_t>(heads_k);
  params.shape[2] = static_cast<uint32_t>(T);
  params.shape[3] = static_cast<uint32_t>(D);
  params.out_strides[0] = kv_window ? kv_window->strides[0]
                                    : static_cast<uint32_t>(T * D);
  params.out_strides[1] = kv_window ? kv_window->strides[1]
                                    : static_cast<uint32_t>(D);
  params.in_strides[0] = q_layout->first;
  params.in_strides[1] = q_layout->second;
  params.in_strides[2] = k_layout->first;
  params.in_strides[3] = k_layout->second;
  params.out_strides[2] = static_cast<uint32_t>(T * D);
  params.out_strides[3] = static_cast<uint32_t>(D);
  const ComputeBinding ro_filler = binding(q_in);
  const ComputeBinding wo_filler = binding(q_node);
  std::array<ComputeBinding, 8> bindings{
      binding(q_in),
      ro_filler,
      binding(k_in),
      binding(q_node),
      binding(k_out),
      wo_filler,
      wo_filler,
      binding(offset)};
  encoder.dispatch_compute(
      ComputeKernel::FastTrioRopePairF16,
      bindings,
      params,
      compute_dispatch_group_count(params.count));
  if (kv_window) {
    commit_rope_kv_redirect(k_node);
  }
  return true;
}

bool dispatch_rope_pair(std::array<array, 2>& nodes, const Stream& stream) {
  // The plain-pair route: neither member carries an absorbed norm fold,
  // so the pair dispatch reads the norm payload from the rope primitives
  // themselves (the norms form's inline derivation covers the 3-input
  // rope_rms_norm case; the plain 2-input rope case flows through
  // without a norm payload). Declared in fused_chain.h; without this
  // definition the planner's plain-pair arm carries an undefined symbol
  // that only surfaces when something links against it (Q-24).
  constexpr std::array<const RopePairNorm*, 2> no_norms{nullptr, nullptr};
  return dispatch_rope_pair(nodes, no_norms, stream);
}

bool dispatch_add_norm_pair(
    std::array<array, 2>& nodes,
    const Stream& stream) {
  // nodes[0] = the residual Add, nodes[1] = the RMSNorm that reads it.
  // Contract mirrors the plan-time guards; any refusal leaves both
  // arrays unallocated so their ordinary primitives run unchanged.
  auto& encoder = get_command_encoder(stream);
  const auto& caps = encoder.device().capabilities();
  if (encoder.device().compute().binding_limit() < 5 ||
      !caps.storage_buffer_16bit_access) {
    return false;
  }
  array& add_node = nodes[0];
  array& norm_node = nodes[1];
  if (add_node.dtype() != bfloat16 || norm_node.dtype() != bfloat16 ||
      add_node.shape() != norm_node.shape() ||
      add_node.primitive().stream() != norm_node.primitive().stream()) {
    return false;
  }
  const auto& add_in = add_node.inputs();
  const auto& norm_in = norm_node.inputs();
  if (add_in.size() != 2 || norm_in.size() != 2 ||
      add_in[0].dtype() != bfloat16 || add_in[1].dtype() != bfloat16 ||
      add_in[0].shape() != add_node.shape() ||
      add_in[1].shape() != add_node.shape()) {
    return false;
  }
  const auto& norm_prim =
      static_cast<const mlx::core::fast::RMSNorm&>(norm_node.primitive());
  const float eps = norm_prim.state().second;
  if (norm_node.ndim() == 0 || add_node.ndim() == 0) {
    return false;
  }
  size_t row_length = norm_node.shape(-1);
  if (row_length == 0) {
    return false;
  }
  size_t rows = norm_node.size() / row_length;
  if (rows == 0 ||
      !apple_norm_enabled(encoder.device(), row_length, rows)) {
    return false;
  }
  // Dense row-contiguous INPUTS only (#944 review): the raw std430
  // bindings read the flat row layout; a transposed or broadcast addend
  // would corrupt the outputs or read out of bounds. Output arrays are
  // unallocated at this point, so their flags are meaningless here.
  // The composed path handles any layout, so refuse and let it run.
  const array& w = norm_in[1];
  if (w.dtype() != bfloat16 ||
      (w.size() != 1 && w.size() != row_length) ||
      !whole_dense(w, w.size()) ||
      !whole_dense(add_in[0], add_in[0].size()) ||
      !whole_dense(add_in[1], add_in[1].size()) ||
      !input_ready(add_in[0], stream) || !input_ready(add_in[1], stream) ||
      !input_ready(w, stream)) {
    return false;
  }
  const std::string tag = "add_rms_norm_pair";
  add_node.set_data(allocate_omarchy(add_node.nbytes()));
  norm_node.set_data(allocate_omarchy(norm_node.nbytes()));
  omarchy::ComputeParams params;
  params.count = checked_u32(add_node.size(), tag, norm_node);
  params.reduce_size = checked_u32(row_length, tag, norm_node);
  params.output_size = checked_u32(rows, tag, norm_node);
  params.lhs_offset =
      checked_item_offset(add_in[0], add_in[0].size(), tag, norm_node);
  params.alpha = eps;
  params.rhs_offset = checked_item_offset(w, w.size(), tag, norm_node);
  params.output_offset =
      checked_item_offset(norm_node, norm_node.size(), tag, norm_node);
  params.lhs_size = checked_u32(w.size(), tag, norm_node);
  params.aux_offset =
      checked_item_offset(add_in[1], add_in[1].size(), tag, norm_node);
  params.matrix_m = checked_item_offset(add_node, add_node.size(), tag, norm_node);
  std::array<omarchy::ComputeBinding, 5> bindings{
      binding(add_in[0]),
      binding(w),
      binding(add_in[1]),
      binding(add_node),
      binding(norm_node)};
  encoder.dispatch_compute(
      omarchy::ComputeKernel::FastAddRmsNormAppleBF16,
      bindings,
      params,
      std::min(params.output_size, omarchy::kMaxComputeGroupCountX));
  return true;
}

// Paired RMSNorm dispatch (DEC-29): nodes = two same-shape same-eps
// bf16 RMSNorm nodes with row_length <= 128. One
// FastRmsNormPair128BF16 workgroup normalizes row r of nodes[0] on
// lanes 0-127 and row r of nodes[1] on lanes 128-255 — bit-identical to
// the two FastRmsNormBF16 dispatches it replaces (see the shader).
// Contract mirrors the plan-time guards; any refusal leaves both
// arrays unallocated so their ordinary primitives run unchanged.
bool dispatch_norm_norm_pair(
    std::array<array, 2>& nodes,
    const Stream& stream) {
  auto& encoder = get_command_encoder(stream);
  const auto& caps = encoder.device().capabilities();
  if (encoder.device().compute().binding_limit() < 6 ||
      !caps.storage_buffer_16bit_access) {
    return false;
  }
  array& first = nodes[0];
  array& second = nodes[1];
  if (first.dtype() != bfloat16 || second.dtype() != bfloat16 ||
      first.shape() != second.shape() ||
      first.primitive().stream() != second.primitive().stream() ||
      first.ndim() == 0) {
    return false;
  }
  const auto& first_in = first.inputs();
  const auto& second_in = second.inputs();
  if (first_in.size() != 2 || second_in.size() != 2) {
    return false;
  }
  const float first_eps =
      static_cast<const mlx::core::fast::RMSNorm&>(first.primitive())
          .state()
          .second;
  const float second_eps =
      static_cast<const mlx::core::fast::RMSNorm&>(second.primitive())
          .state()
          .second;
  if (first_eps != second_eps) {
    return false;
  }
  const size_t row_length = first.shape(-1);
  if (row_length == 0 || row_length > 128 ||
      first.size() % row_length != 0) {
    return false;
  }
  const size_t rows = first.size() / row_length;
  if (rows == 0) {
    return false;
  }
  const array& w1 = first_in[1];
  const array& w2 = second_in[1];
  if (w1.dtype() != bfloat16 || w2.dtype() != bfloat16 ||
      (w1.size() != 1 && w1.size() != row_length) ||
      (w2.size() != 1 && w2.size() != row_length)) {
    return false;
  }
  // Row-contiguous inputs only: the raw std430 bindings read the flat
  // row layout at the element offset, so a contiguous view passes at
  // its offset like the solo dispatch, and ensure_dense materializes a
  // dense temp for anything strided or broadcast. Output arrays are
  // unallocated at this point, so their flags are meaningless here.
  if (!input_ready(first_in[0], stream) ||
      !input_ready(second_in[0], stream) ||
      !input_ready(w1, stream) || !input_ready(w2, stream)) {
    return false;
  }
  std::optional<array> x1_temp, x2_temp, w1_temp, w2_temp;
  const array& x1 = ensure_dense(
      first_in[0], first_in[0].flags().row_contiguous, x1_temp, encoder,
      stream);
  const array& x2 = ensure_dense(
      second_in[0], second_in[0].flags().row_contiguous, x2_temp, encoder,
      stream);
  const array& w1d = ensure_dense(
      w1, w1.flags().row_contiguous, w1_temp, encoder, stream);
  const array& w2d = ensure_dense(
      w2, w2.flags().row_contiguous, w2_temp, encoder, stream);
  const std::string tag = "rms_norm_pair128";
  first.set_data(allocate_omarchy(first.nbytes()));
  second.set_data(allocate_omarchy(second.nbytes()));
  omarchy::ComputeParams params;
  params.count = checked_u32(first.size(), tag, second);
  params.reduce_size = checked_u32(row_length, tag, second);
  params.output_size = checked_u32(rows, tag, second);
  params.alpha = first_eps;
  params.lhs_offset = checked_item_offset(x1, x1.size(), tag, second);
  params.rhs_offset = checked_item_offset(w1d, w1d.size(), tag, second);
  params.output_offset =
      checked_item_offset(first, first.size(), tag, second);
  params.lhs_size = checked_u32(w1d.size(), tag, second);
  params.rhs_size = checked_u32(w2d.size(), tag, second);
  params.aux_offset = checked_item_offset(x2, x2.size(), tag, second);
  params.matrix_m = checked_item_offset(w2d, w2d.size(), tag, second);
  params.matrix_n =
      checked_item_offset(second, second.size(), tag, second);
  std::array<omarchy::ComputeBinding, 6> bindings{
      binding(x1),
      binding(w1d),
      binding(x2),
      binding(w2d),
      binding(first),
      binding(second)};
  encoder.dispatch_compute(
      omarchy::ComputeKernel::FastRmsNormPair128BF16,
      bindings,
      params,
      std::min(params.output_size, omarchy::kMaxComputeGroupCountX));
  return true;
}

SliceUpdatePairDispatch dispatch_slice_update_pair(
    std::array<array, 2>& nodes,
    const Stream& stream) {
  auto& encoder = get_command_encoder(stream);
  const auto& caps = encoder.device().capabilities();
  const bool bf16_pair = nodes[0].dtype() == bfloat16;
  if (encoder.device().compute().binding_limit() < 4 ||
      !caps.storage_buffer_16bit_access ||
      (bf16_pair ? !caps.shader_int16 : !caps.shader_float16)) {
    return SliceUpdatePairDispatch::unsupported;
  }

  const auto& first_primitive =
      static_cast<const SliceUpdate&>(nodes[0].primitive());
  const auto first_state = first_primitive.state();
  const auto& starts = std::get<1>(first_state);
  const auto& slice_strides = std::get<3>(first_state);
  if (std::get<0>(first_state) != SliceUpdate::None ||
      nodes[0].inputs().size() != 2 || nodes[1].inputs().size() != 2 ||
      static_cast<const SliceUpdate&>(nodes[1].primitive()).state() !=
          first_primitive.state()) {
    return SliceUpdatePairDispatch::unsupported;
  }

  const array& first_update = nodes[0].inputs()[1];
  if ((nodes[0].dtype() != float16 && nodes[0].dtype() != bfloat16) ||
      nodes[1].dtype() != nodes[0].dtype() ||
      nodes[0].shape() != nodes[1].shape() || first_update.size() == 0 ||
      first_update.ndim() == 0 || first_update.ndim() > 4 ||
      first_update.ndim() != nodes[0].ndim() ||
      first_update.size() > std::numeric_limits<uint32_t>::max()) {
    return SliceUpdatePairDispatch::unsupported;
  }

  auto [output_offset, output_strides] =
      prepare_slice(nodes[0], starts, slice_strides);
  auto [second_output_offset, second_output_strides] =
      prepare_slice(nodes[1], starts, slice_strides);
  if (output_offset != second_output_offset ||
      output_strides != second_output_strides) {
    return SliceUpdatePairDispatch::unsupported;
  }

  ComputeParams params;
  params.dims = static_cast<uint32_t>(first_update.ndim());
  params.count = static_cast<uint32_t>(first_update.size());
  params.output_offset = static_cast<uint32_t>(output_offset);
  uint64_t input_span = 0;
  uint64_t output_span = output_offset;
  for (int axis = 0; axis < first_update.ndim(); ++axis) {
    if (first_update.shape(axis) <= 0 || first_update.strides()[axis] < 0 ||
        output_strides[axis] < 0 ||
        static_cast<uint64_t>(first_update.shape(axis)) >
            std::numeric_limits<uint32_t>::max() ||
        static_cast<uint64_t>(first_update.strides()[axis]) >
            std::numeric_limits<uint32_t>::max() ||
        static_cast<uint64_t>(output_strides[axis]) >
            std::numeric_limits<uint32_t>::max()) {
      return SliceUpdatePairDispatch::unsupported;
    }
    params.shape[axis] = static_cast<uint32_t>(first_update.shape(axis));
    params.in_strides[axis] =
        static_cast<uint32_t>(first_update.strides()[axis]);
    params.out_strides[axis] = static_cast<uint32_t>(output_strides[axis]);
    uint64_t distance = static_cast<uint64_t>(first_update.shape(axis) - 1);
    input_span += distance * params.in_strides[axis];
    output_span += distance * params.out_strides[axis];
  }
  if (output_offset > std::numeric_limits<uint32_t>::max() ||
      output_span >= nodes[0].size()) {
    return SliceUpdatePairDispatch::unsupported;
  }

  for (size_t i = 0; i < nodes.size(); ++i) {
    const array& base = nodes[i].inputs()[0];
    const array& update = nodes[i].inputs()[1];
    if (nodes[i].primitive().stream() != stream ||
        base.dtype() != nodes[i].dtype() || update.dtype() != nodes[i].dtype() ||
        base.shape() != nodes[i].shape() ||
        update.shape() != first_update.shape() ||
        !base.flags().row_contiguous || base.size() != base.data_size() ||
        update.offset() % update.itemsize() != 0) {
      return SliceUpdatePairDispatch::unsupported;
    }
    if (!input_ready(base, stream) || !input_ready(update, stream)) {
      return SliceUpdatePairDispatch::not_ready;
    }
    if (base.data_shared_ptr() == nullptr || update.data_shared_ptr() == nullptr) {
      return SliceUpdatePairDispatch::unsupported;
    }
    uint64_t span = input_span;
    if (i == 1) {
      span = 0;
      for (int axis = 0; axis < update.ndim(); ++axis) {
        if (update.strides()[axis] < 0 ||
            static_cast<uint64_t>(update.strides()[axis]) >
                std::numeric_limits<uint32_t>::max()) {
          return SliceUpdatePairDispatch::unsupported;
        }
        uint32_t stride = static_cast<uint32_t>(update.strides()[axis]);
        span += static_cast<uint64_t>(update.shape(axis) - 1) * stride;
        switch (axis) {
          case 0: params.operation = stride; break;
          case 1: params.lhs_size = stride; break;
          case 2: params.rhs_size = stride; break;
          case 3: params.reduce_size = stride; break;
        }
      }
    }
    uint64_t offset = update.offset() / update.itemsize();
    if (offset > std::numeric_limits<uint32_t>::max() ||
        span > std::numeric_limits<uint32_t>::max() - offset) {
      return SliceUpdatePairDispatch::unsupported;
    }
    if (i == 0) {
      params.lhs_offset = static_cast<uint32_t>(offset);
    } else {
      params.rhs_offset = static_cast<uint32_t>(offset);
    }
  }

  for (auto& node : nodes) {
    copy_gpu(node.inputs()[0], node, CopyType::Vector, stream);
  }
  std::array<ComputeBinding, 4> bindings{
      binding(nodes[0].inputs()[1]),
      binding(nodes[1].inputs()[1]),
      binding(nodes[0]),
      binding(nodes[1])};
  encoder.dispatch_compute(
      nodes[0].dtype() == bfloat16 ? ComputeKernel::SliceUpdatePairBF16
                                   : ComputeKernel::SliceUpdatePairF16,
      bindings,
      params,
      compute_dispatch_group_count(params.count));
  return SliceUpdatePairDispatch::done;
}

} // namespace omarchy

void RandomBits::eval_gpu(const std::vector<array>& inputs, array& out) {
  const array& keys = inputs.at(0);
  auto& encoder = omarchy::get_command_encoder(out.primitive().stream());
  // Upstream random::bits maps width 4/2/1 to uint32/uint16/uint8
  // (mlx/random.cpp). One threefry word stream fills the output in all
  // three cases; the shader assembles each output word from the
  // elements that own its bytes, so per-key regions that end mid-word
  // stay byte-exact with eval_cpu's copy_remaining. A word-granular
  // layout (words_per_key whole words per key) was wrong for width 2
  // and 1 with several keys: key i's masked tail word zeroed key
  // i+1's leading bytes and shifted every later element by one slot
  // (the vmap take(out, array(1), 0) mismatch, 2026-09-06).
  if (!((width_ == 4 && out.dtype() == uint32) ||
        (width_ == 2 && out.dtype() == uint16) ||
        (width_ == 1 && out.dtype() == uint8))) {
    omarchy::unsupported("RandomBits width", out);
  }
  if (keys.dtype() != uint32) {
    omarchy::unsupported("RandomBits key dtype", out);
  }
  std::optional<array> keys_temp;
  const array& keys_d = ensure_dense(
      keys, keys.flags().row_contiguous, keys_temp, encoder, stream());
  out.set_data(allocate_omarchy(out.nbytes()));
  if (out.size() == 0 || keys.size() == 0) {
    return;
  }
  // Upstream layout: keys (N1, ..., NK, 2) and out
  // (N1, ..., NK, M1, M2, ...), so every key owns an equal number of
  // output elements.
  size_t num_keys = keys.size() / 2;
  if (keys.size() % 2 != 0 || out.size() % num_keys != 0) {
    omarchy::unsupported("RandomBits shape", out);
  }
  uint32_t count =
      checked_u32((out.nbytes() + 3) / 4, "RandomBits", out);
  omarchy::ComputeParams params;
  params.count = count;
  params.operation = static_cast<uint32_t>(width_);
  params.reduce_size = checked_u32(out.size() / num_keys, "RandomBits", out);
  params.output_size = checked_u32(num_keys, "RandomBits", out);
  params.lhs_offset = checked_item_offset(keys_d, keys_d.size(), "RandomBits", out);
  params.output_offset = checked_item_offset(out, out.size(), "RandomBits", out) *
      static_cast<uint32_t>(width_) / 4u;
  std::array<omarchy::ComputeBinding, 2> bindings{
      binding(keys_d), binding(out)};
  encoder.dispatch_compute(
      omarchy::ComputeKernel::RandomBitsU32,
      bindings,
      params,
      omarchy::compute_dispatch_group_count(count));
}
void Real::eval_gpu(const std::vector<array>& inputs, array& out) {
  // Upstream real() returns its input for real dtypes before a
  // primitive is built (mlx/ops.cpp), so eval only ever sees
  // complex64 here; the op extracts the real component, matching
  // complex64_t::operator float().
  dispatch_complex_extract(name(), 0, inputs, out, out.primitive().stream());
}

// The workgroup-per-row suffix reduction is on unless MLX_OMARCHY_ROW_REDUCE=0
// (read on every call).
bool omarchy_row_reduce_enabled() {
  const char* value = omarchy::env_str("MLX_OMARCHY_ROW_REDUCE");
  return value == nullptr || std::string(value) != "0";
}

void Reduce::eval_gpu(const std::vector<array>& inputs, array& out) {
  const array& input = inputs.at(0);
  auto [reduce_type, axes] = state();
  std::string operation_name = name();
  auto& encoder = omarchy::get_command_encoder(out.primitive().stream());
  if (axes.empty()) {
    omarchy::unsupported(operation_name + " axes", out);
  }

  // mx.all / mx.any: ReduceType::And / Or produce a bool output from any
  // input dtype; float inputs keep their float capability gate.
  if (reduce_type == Reduce::And || reduce_type == Reduce::Or) {
    if (out.dtype() != bool_) {
      omarchy::unsupported(operation_name + " output dtype", out);
    }
    switch (input.dtype()) {
      case bool_:
      case int32:
      case uint32:
      case float32:
        break;
      case float16:
      case bfloat16:
        require_float_input(operation_name, input, out, encoder);
        break;
      default:
        omarchy::unsupported(operation_name + " dtype", out);
    }
    uint32_t operation =
        reduce_type == Reduce::Or ? ReduceAnyOperation : ReduceAllOperation;
    dispatch_reduce_general(
        operation_name,
        operation,
        input,
        out,
        axes,
        encoder,
        select_anyall_kernel(input.dtype()));
    return;
  }

  // Upstream bool Min/Max/Prod map onto the logical reductions
  // (mlx/backend/metal/reduce.cpp remap_reduce_types): max = any,
  // min = all, prod = all, each returning bool.
  if (input.dtype() == bool_ && out.dtype() == bool_ &&
      (reduce_type == Reduce::Max || reduce_type == Reduce::Min ||
       reduce_type == Reduce::Prod)) {
    dispatch_reduce_general(
        operation_name,
        reduce_type == Reduce::Max ? ReduceAnyOperation
                                   : ReduceAllOperation,
        input,
        out,
        axes,
        encoder,
        select_anyall_kernel(bool_));
    return;
  }

  if (reduce_type != Reduce::Sum && reduce_type != Reduce::Prod &&
      reduce_type != Reduce::Min && reduce_type != Reduce::Max) {
    omarchy::unsupported(operation_name, out);
  }

  // Float Sum and Max over a row-contiguous suffix keep the dedicated
  // suffix kernel; every empty reduction routes to the general kernel,
  // whose accumulator seed supplies the upstream identity value.
  bool float_dtype = input.dtype() == float32 || input.dtype() == float16 ||
      input.dtype() == bfloat16;
  bool suffix_fast_path = false;
  size_t reduce_size = 1;
  if (float_dtype && out.dtype() == input.dtype() &&
      (reduce_type == Reduce::Sum || reduce_type == Reduce::Max) &&
      input.flags().row_contiguous) {
    int first_axis = input.ndim() - static_cast<int>(axes.size());
    suffix_fast_path = true;
    for (int index = 0; index < static_cast<int>(axes.size()); ++index) {
      if (axes[index] != first_axis + index) {
        suffix_fast_path = false;
        break;
      }
    }
    for (int axis : axes) {
      reduce_size *= input.shape(axis);
    }
    if (reduce_size == 0) {
      suffix_fast_path = false;
    }
  }

  // Workgroup-per-row route (reduce_row.comp): a float Sum over a
  // row-contiguous suffix with one 256-wide workgroup per output row and a
  // fixed shared-memory tree. The serial kernels below give one invocation a
  // whole row, which costs about 0.9 ms for one row of 8192 float32 values
  // (every batch 1 decode norm, mean and variance over the last axis). Rows
  // shorter than 256 keep the serial kernels, which waste fewer invocations.
  // Max and Min stay on the serial kernels: the tree combines equal values
  // in a different order, so a tie between +0 and -0 could return the other
  // zero. Default on since this change; MLX_OMARCHY_ROW_REDUCE=0 restores the
  // serial kernels.
  if (omarchy_row_reduce_enabled() && float_dtype &&
      out.dtype() == input.dtype() && input.flags().row_contiguous &&
      reduce_type == Reduce::Sum) {
    int first_row_axis = input.ndim() - static_cast<int>(axes.size());
    bool row_suffix = first_row_axis >= 0;
    size_t row_reduce_size = 1;
    for (int index = 0; index < static_cast<int>(axes.size()); ++index) {
      if (axes[index] != first_row_axis + index) {
        row_suffix = false;
        break;
      }
      row_reduce_size *= input.shape(axes[index]);
    }
    if (row_suffix && row_reduce_size >= 256 &&
        row_reduce_size <= (size_t(1) << 30) && out.size() > 0 &&
        input.size() > 0) {
      // The same float capability gate the general path applies below.
      require_float_input(operation_name, input, out, encoder);
      out.set_data(allocate_omarchy(out.nbytes()));
      uint32_t output_size = checked_u32(out.size(), operation_name, out);
      omarchy::ComputeParams params;
      params.count = output_size;
      params.operation = 0u;
      params.reduce_size = static_cast<uint32_t>(row_reduce_size);
      params.output_size = output_size;
      params.lhs_offset =
          checked_item_offset(input, input.size(), operation_name, out);
      params.output_offset =
          checked_item_offset(out, out.size(), operation_name, out);
      auto kernel = select_float_kernel(
          out.dtype(),
          omarchy::ComputeKernel::ReduceRowF32,
          omarchy::ComputeKernel::ReduceRowF16,
          omarchy::ComputeKernel::ReduceRowBF16);
      std::array<omarchy::ComputeBinding, 2> bindings{
          binding(input), binding(out)};
      encoder.dispatch_compute(
          kernel,
          bindings,
          params,
          std::min(output_size, omarchy::kMaxComputeGroupCountX));
      return;
    }
  }

  // RTMOD-BISECT: scalar-output reduces (out.size()==1) suspected in the
  // F1 first-submit stall; route them to the general reduce kernel.
  if (suffix_fast_path && out.size() > 1) {
    out.set_data(allocate_omarchy(out.nbytes()));
    if (out.size() == 0) {
      return;
    }
    uint32_t output_size = checked_u32(out.size(), operation_name, out);
    uint32_t reduce_size_u32 =
        checked_u32(reduce_size, operation_name, out);
    const array& bound_input = input.size() == 0 ? out : input;
    // The suffix kernel runs the reduction as a single per-invocation
    // serial loop; the driver caps that loop at a few thousand trips
    // (roughly 2^16 on lavapipe for local_size_x = 256), so reduce_size
    // is split across chunks when it exceeds the chunk-trip threshold.
    constexpr uint32_t kReduceSuffixChunkTrips = 4096;
    uint32_t chunks = reduce_size_u32 == 0
        ? 1u
        : (reduce_size_u32 + kReduceSuffixChunkTrips - 1u) /
            kReduceSuffixChunkTrips;
    if (chunks == 0) {
      chunks = 1;
    }
    Dtype scratch_dtype = float32;
    array scratch(
        Shape{static_cast<int>(static_cast<uint64_t>(output_size) * chunks)},
        scratch_dtype,
        nullptr,
        {});
    scratch.set_data(allocate_omarchy(scratch.nbytes()));
    encoder.add_temporary(scratch);
    omarchy::ComputeParams params;
    params.count = output_size;
    params.operation = reduce_type == Reduce::Sum ? 0u : 3u;
    params.reduce_size = reduce_size_u32;
    params.output_size = output_size;
    params.lhs_offset = checked_item_offset(
        bound_input, input.size(), operation_name, out);
    params.output_offset =
        checked_item_offset(out, out.size(), operation_name, out);
    params.matrix_n = chunks;
    auto kernel = select_float_kernel(
        out.dtype(),
        omarchy::ComputeKernel::ReduceF32,
        omarchy::ComputeKernel::ReduceF16,
        omarchy::ComputeKernel::ReduceBF16);
    std::array<omarchy::ComputeBinding, 3> bindings{
        binding(bound_input), binding(scratch), binding(out)};
    auto run_phase = [&](uint32_t flags, uint32_t dispatch_count) {
      params.flags = flags;
      encoder.dispatch_compute(
          kernel,
          bindings,
          params,
          omarchy::compute_dispatch_group_count(dispatch_count));
    };
    if (chunks == 1) {
      run_phase(0u | 2u, output_size);
    } else {
      run_phase(
          0u,
          checked_u32(
              static_cast<uint64_t>(output_size) * chunks,
              operation_name,
              out));
      run_phase(1u, output_size);
    }
    return;
  }

  Dtype in_dtype = input.dtype();
  bool is_sum_prod =
      reduce_type == Reduce::Sum || reduce_type == Reduce::Prod;
  bool bool_numeric = in_dtype == bool_ && out.dtype() == int32 && is_sum_prod;
  // The upstream remap_reduce_types contract (mlx/backend/metal/reduce.cpp):
  // narrow integers promote Sum/Prod outputs to int32/uint32 and keep
  // Min/Max in the input width; floats, 32/64-bit integers, and complex64
  // reduce in their own width.
  bool promoted_narrow = is_sum_prod &&
      ((in_dtype == int8 || in_dtype == int16) && out.dtype() == int32 ||
       (in_dtype == uint8 || in_dtype == uint16) && out.dtype() == uint32);
  bool exact_width = out.dtype() == in_dtype &&
      (float_dtype || in_dtype == int8 || in_dtype == uint8 ||
          in_dtype == int16 || in_dtype == uint16 || in_dtype == int32 ||
          in_dtype == uint32 || in_dtype == int64 || in_dtype == uint64 ||
          in_dtype == complex64);
  if (!bool_numeric && !promoted_narrow && !exact_width) {
    omarchy::unsupported(operation_name + " dtype", out);
  }
  if ((in_dtype == int64 || in_dtype == uint64) &&
      !encoder.device().capabilities().shader_int64) {
    omarchy::unsupported(operation_name + " int64 capability", out);
  }
  if (float_dtype) {
    require_float_input(operation_name, input, out, encoder);
  }
  uint32_t operation;
  switch (reduce_type) {
    case Reduce::Sum:
      operation = ReduceSumOperation;
      break;
    case Reduce::Prod:
      operation = ReduceProdOperation;
      break;
    case Reduce::Min:
      operation = ReduceMinOperation;
      break;
    default:
      operation = ReduceMaxOperation;
      break;
  }
  dispatch_reduce_general(
      operation_name,
      operation,
      input,
      out,
      axes,
      encoder,
      select_reduce_general_kernel(input.dtype()));
}

// Remainder is the Python-style modulo: the truncating remainder
// adjusted by one divisor when its sign differs from the divisor's.
// The integer kernel and the float kernel carry the same fixup, which
// reproduces the upstream integral_op / remainder value contract
// (result takes the divisor's sign) for both operand orders.
void Remainder::eval_gpu(const std::vector<array>& inputs, array& out) {
  if (is_int_elementwise_dtype(out.dtype())) {
    dispatch_int_elementwise(name(), IntModuloOperation, inputs, out);
    return;
  }
  dispatch_elementwise(
      name(), RemainderFloatOperation, inputs, out, out.primitive().stream());
}
void Round::eval_gpu(const std::vector<array>& inputs, array& out) {
  if (out.dtype() == complex64) {
    dispatch_complex(name(), ComplexRound, inputs, out, stream());
    return;
  }
  if (!issubdtype(out.dtype(), inexact)) {
    out.copy_shared_buffer(inputs.at(0));
    return;
  }
  dispatch_elementwise(name(), RoundOperation, inputs, out, stream());
}

// Scan serves cumsum, cumprod, cummax, and cummin over any axis, direction,
// and inclusivity: one invocation owns one line along the scan axis and
// walks it serially, which keeps the shared-buffer transport simple. The
// accumulator stays float32 for every float dtype; int32 and uint32 scan in
// their own width with wrapping arithmetic. The suffix float kernel keeps
// Sum so the categorical sampler path is byte-for-byte unchanged.
void Scan::eval_gpu(const std::vector<array>& inputs, array& out) {
  auto [reduce_type, axis, reverse, inclusive] = state();
  const array& input = inputs.at(0);
  auto& encoder = omarchy::get_command_encoder(out.primitive().stream());
  // Floats and complex64 scan through require_float_dtype; integers scan
  // in their own width (narrow wraps match the upstream narrow kernels);
  // bool cumsum produces the upstream int32 output. LogAddExp runs on the
  // float family and complex64.
  bool scan_float = input.dtype() == float32 || input.dtype() == float16 ||
      input.dtype() == bfloat16;
  bool scan_complex =
      input.dtype() == complex64 && out.dtype() == complex64;
  bool scan_int = out.dtype() == input.dtype() &&
      (input.dtype() == int8 || input.dtype() == uint8 ||
          input.dtype() == int16 || input.dtype() == uint16 ||
          input.dtype() == int32 || input.dtype() == uint32 ||
          input.dtype() == int64 || input.dtype() == uint64);
  bool scan_bool = input.dtype() == bool_ &&
      ((reduce_type == Scan::Sum && out.dtype() == int32) ||
       (reduce_type != Scan::Sum && reduce_type != Scan::LogAddExp &&
           out.dtype() == bool_));
  if (scan_float) {
    require_float_dtype("Scan", input, out, encoder);
  } else if (scan_complex) {
    // complex64 scans in its own width; out == in is checked above.
  } else if (scan_int || scan_bool) {
    // Supported.
  } else {
    omarchy::unsupported("Scan dtype", out);
  }
  if ((input.dtype() == int64 || input.dtype() == uint64) &&
      !encoder.device().capabilities().shader_int64) {
    omarchy::unsupported("Scan int64 capability", out);
  }
  if (input.ndim() == 0 || input.ndim() > 4 || axis < 0 ||
      axis >= input.ndim()) {
    omarchy::unsupported("Scan rank", out);
  }

  bool suffix_float_sum = reduce_type == Scan::Sum && !reverse &&
      scan_float && input.flags().row_contiguous &&
      axis == input.ndim() - 1;
  if (suffix_float_sum) {
    size_t row_length = input.shape(-1);
    size_t rows = row_length == 0 ? 0 : input.size() / row_length;
    // Same shared-buffer-view guard as dispatch_matmul (see there): a
    // caller-composed output keeps its storage; reallocating detaches the
    // view and the scan lands in detached scratch while the output stays
    // zero-filled.
    if (out.data_shared_ptr() == nullptr) {
      out.set_data(allocate_omarchy(out.nbytes()));
    }
    if (out.size() == 0) {
      return;
    }
    uint32_t output_size = checked_u32(rows, "Scan", out);
    if (output_size > omarchy::kMaxComputeGroupCountX) {
      omarchy::unsupported("Scan row count", out);
    }
    omarchy::ComputeParams params;
    params.count = checked_u32(out.size(), "Scan", out);
    params.operation = inclusive ? 0u : 1u;
    params.reduce_size = checked_u32(row_length, "Scan", out);
    params.output_size = output_size;
    params.lhs_offset = checked_item_offset(input, input.size(), "Scan", out);
    params.output_offset = checked_item_offset(out, out.size(), "Scan", out);
    std::array<omarchy::ComputeBinding, 3> bindings{
        binding(input), binding(input), binding(out)};
    auto kernel = select_float_kernel(
        out.dtype(),
        omarchy::ComputeKernel::ScanF32,
        omarchy::ComputeKernel::ScanF16,
        omarchy::ComputeKernel::ScanBF16);
    encoder.dispatch_compute(kernel, bindings, params, output_size);
    return;
  }

  // The general stride-walking scan. Push-constant routing mirrors
  // shaders/scan_general.comp: matrix_m carries the scan axis, flags bit 0
  // the reverse flag, reduce_size the operation selector, shape[] the
  // extents, in_strides[] the input strides, and out_strides[] the output
  // strides of the fresh row-contiguous output.
  uint32_t operation_selector;
  switch (reduce_type) {
    case Scan::Sum:
      operation_selector = 0u;
      break;
    case Scan::Prod:
      operation_selector = 1u;
      break;
    case Scan::Min:
      operation_selector = 2u;
      break;
    case Scan::Max:
      operation_selector = 3u;
      break;
    default:
      operation_selector = 4u;
      break;
  }
  // Same shared-buffer-view guard as dispatch_matmul (see there).
  if (out.data_shared_ptr() == nullptr) {
    out.set_data(allocate_omarchy(out.nbytes()));
  }
  if (out.size() == 0) {
    return;
  }
  size_t axis_length = input.shape(axis);
  size_t lines = out.size() / axis_length;
  uint32_t output_size = checked_u32(lines, "Scan", out);
  if (output_size > omarchy::kMaxComputeGroupCountX) {
    omarchy::unsupported("Scan row count", out);
  }
  omarchy::ComputeParams params;
  params.count = checked_u32(out.size(), "Scan", out);
  params.operation = inclusive ? 0u : 1u;
  params.reduce_size = operation_selector;
  params.output_size = output_size;
  params.lhs_offset = checked_item_offset(input, input.size(), "Scan", out);
  params.output_offset = checked_item_offset(out, out.size(), "Scan", out);
  params.matrix_m = static_cast<uint32_t>(axis);
  params.flags = reverse ? 1u : 0u;
  params.dims = static_cast<uint32_t>(input.ndim());
  uint32_t output_stride = 1;
  for (int dim = input.ndim() - 1; dim >= 0; --dim) {
    params.shape[dim] = static_cast<uint32_t>(input.shape(dim));
    params.in_strides[dim] =
        static_cast<uint32_t>(input.strides()[dim]);
    params.out_strides[dim] = output_stride;
    output_stride *= static_cast<uint32_t>(input.shape(dim));
  }
  std::array<omarchy::ComputeBinding, 3> bindings{
      binding(input), binding(input), binding(out)};
  omarchy::ComputeKernel kernel;
  switch (input.dtype()) {
    case bool_:
      kernel = omarchy::ComputeKernel::ScanGeneralBool;
      break;
    case int8:
      kernel = omarchy::ComputeKernel::ScanGeneralI8;
      break;
    case uint8:
      kernel = omarchy::ComputeKernel::ScanGeneralU8;
      break;
    case int16:
      kernel = omarchy::ComputeKernel::ScanGeneralI16;
      break;
    case uint16:
      kernel = omarchy::ComputeKernel::ScanGeneralU16;
      break;
    case int32:
      kernel = omarchy::ComputeKernel::ScanGeneralI32;
      break;
    case uint32:
      kernel = omarchy::ComputeKernel::ScanGeneralU32;
      break;
    case int64:
      kernel = omarchy::ComputeKernel::ScanGeneralI64;
      break;
    case uint64:
      kernel = omarchy::ComputeKernel::ScanGeneralU64;
      break;
    case complex64:
      kernel = omarchy::ComputeKernel::ScanGeneralComplex;
      break;
    case float16:
      kernel = omarchy::ComputeKernel::ScanGeneralF16;
      break;
    case bfloat16:
      kernel = omarchy::ComputeKernel::ScanGeneralBF16;
      break;
    default:
      kernel = omarchy::ComputeKernel::ScanGeneralF32;
      break;
  }
  encoder.dispatch_compute(kernel, bindings, params, output_size);
}
// The word-transport kernel family (raw None phases, keys, integer
// Sum/Prod) tracks the index-array count so each array gets its own
// storage-buffer slot: U32 for float32/int32/uint32 words, packed
// 16-bit and bool variants for the rest.
omarchy::ComputeKernel scatter_word_kernel(
    bool multi_index, bool triple_index, Dtype dtype) {
  if (triple_index) {
    switch (dtype) {
      case float16:
        return omarchy::ComputeKernel::ScatterTripleF16;
      case bfloat16:
        return omarchy::ComputeKernel::ScatterTripleBF16;
      case bool_:
        return omarchy::ComputeKernel::ScatterBoolTriple;
      case uint8:
        return omarchy::ComputeKernel::ScatterTripleU8;
      case int8:
        return omarchy::ComputeKernel::ScatterTripleI8;
      case uint16:
        return omarchy::ComputeKernel::ScatterTripleU16;
      case int16:
        return omarchy::ComputeKernel::ScatterTripleI16;
      default:
        return omarchy::ComputeKernel::ScatterTripleU32;
    }
  }
  if (multi_index) {
    switch (dtype) {
      case float16:
        return omarchy::ComputeKernel::ScatterMultiF16;
      case bfloat16:
        return omarchy::ComputeKernel::ScatterMultiBF16;
      case bool_:
        return omarchy::ComputeKernel::ScatterBoolMulti;
      case uint8:
        return omarchy::ComputeKernel::ScatterMultiU8;
      case int8:
        return omarchy::ComputeKernel::ScatterMultiI8;
      case uint16:
        return omarchy::ComputeKernel::ScatterMultiU16;
      case int16:
        return omarchy::ComputeKernel::ScatterMultiI16;
      default:
        return omarchy::ComputeKernel::ScatterMultiU32;
    }
  }
  switch (dtype) {
    case float16:
      return omarchy::ComputeKernel::ScatterF16;
    case bfloat16:
      return omarchy::ComputeKernel::ScatterBF16;
    case bool_:
      return omarchy::ComputeKernel::ScatterBool;
    case uint8:
      return omarchy::ComputeKernel::ScatterU8;
    case int8:
      return omarchy::ComputeKernel::ScatterI8;
    case uint16:
      return omarchy::ComputeKernel::ScatterU16;
    case int16:
      return omarchy::ComputeKernel::ScatterI16;
    default:
      return omarchy::ComputeKernel::ScatterU32;
  }
}
void Scatter::eval_gpu(const std::vector<array>& inputs, array& out) {
  auto [reduce_type, axes] = state();
  const bool no_index = axes.empty();
  const array& src = inputs.at(0);
  const array& indices = inputs.at(1);
  const array& updates = inputs.back();
  auto& encoder = omarchy::get_command_encoder(out.primitive().stream());
  const bool multi_index = axes.size() >= 2;
  const bool triple_index = axes.size() == 3;
  const bool general_index = axes.size() > 3;
  bool is_sum = reduce_type == Scatter::Sum;
  bool is_prod = reduce_type == Scatter::Prod;
  const bool float_reduce =
      out.dtype() == float32 || out.dtype() == float16 ||
      out.dtype() == bfloat16;
  const bool complex_reduce = out.dtype() == complex64;
  if (multi_index) {
    // The multi-index kernel binds out, updates, one index array per
    // axis, and - except for integer Sum - the rank/key or accumulation
    // scratch: three to six slots against the budget the device
    // reported at initialization.
    uint32_t base = triple_index ? 5u : (multi_index ? 4u : 3u);
    uint32_t needed = general_index ? 5u
        : (is_sum && !float_reduce && out.dtype() != bool_) ? base
                                                            : base + 1u;
    uint32_t allowed = encoder.device().compute().binding_limit();
    if (needed > allowed) {
      omarchy::unsupported(
          "multi-index Scatter needs " + std::to_string(needed) +
              " storage-buffer bindings; this device allows " +
              std::to_string(allowed),
          out);
    }
  }
  // Upstream grounds the float Sum/Prod path: the Metal backend
  // scatters float32 through native float atomics (is_metal_atomic
  // includes float) and float16/bfloat16 through a packed CAS loop, so
  // duplicate-index accumulation order is nondeterministic upstream
  // too and no ordering contract exists to preserve. Hardware fp32
  // atomicAdd (op 11) needs shaderBufferFloat32AtomicAdd: llvmpipe
  // reports it, the M1 Honeykrisp does not advertise the extension at
  // all, so devices without it run the FCAS kernel variants whose
  // op-17 compare-exchange add is the exact-arithmetic twin of op 11.
  // Prod's op-13 CAS multiply never needed the extension.
  const bool hw_atomic_add =
      encoder.device().capabilities().shader_atomic_float_add;
  if (multi_index && (is_sum || is_prod) &&
      (out.dtype() == float16 || out.dtype() == bfloat16)) {
    // Only fp32 has a multi-index FADD blob; fp16/bf16 accumulation
    // rides the single-index kernel.
    omarchy::unsupported(
        "multi-index Scatter float16/bfloat16 Sum/Prod dtype",
        out);
  }
  // The second and third index arrays in the multi-index case;
  // upstream's op layer broadcasts and dtype-promotes every index
  // array to one shape.
  const array& indices_b = multi_index ? inputs.at(2) : indices;
  const array& indices_c = triple_index ? inputs.at(3) : indices;
  if (complex_reduce &&
      (multi_index || (!is_sum && reduce_type != Scatter::None))) {
    omarchy::unsupported("Scatter complex reduction", out);
  }
  if (out.dtype() == float16 || out.dtype() == bfloat16) {
    require_float_dtype("Scatter", src, out, encoder);
  }
  uint32_t map_code;
  omarchy::ComputeKernel kernel;
  switch (out.dtype()) {
    case float32:
      map_code = 0;
      if (is_sum || is_prod) {
        kernel = general_index
            ? (hw_atomic_add ? omarchy::ComputeKernel::ScatterFAddGeneralF32
                             : omarchy::ComputeKernel::ScatterFCasGeneralF32)
            : triple_index
            ? (hw_atomic_add ? omarchy::ComputeKernel::ScatterFAddTripleF32
                             : omarchy::ComputeKernel::ScatterFCasTripleF32)
            : multi_index
            ? (hw_atomic_add ? omarchy::ComputeKernel::ScatterFAddMultiF32
                             : omarchy::ComputeKernel::ScatterFCasMultiF32)
            : (hw_atomic_add ? omarchy::ComputeKernel::ScatterFAddF32
                             : omarchy::ComputeKernel::ScatterFCasF32);
      } else {
        kernel = general_index ? omarchy::ComputeKernel::ScatterGeneralU32
                               : scatter_word_kernel(multi_index, triple_index, out.dtype());
      }
      break;
    case int32:
      map_code = 1;
      kernel = general_index ? omarchy::ComputeKernel::ScatterGeneralU32
                             : scatter_word_kernel(multi_index, triple_index, out.dtype());
      break;
    case uint32:
      map_code = 2;
      kernel = general_index ? omarchy::ComputeKernel::ScatterGeneralU32
                             : scatter_word_kernel(multi_index, triple_index, out.dtype());
      break;
    case float16:
      map_code = 0;
      if (is_sum || is_prod) {
        kernel = hw_atomic_add ? omarchy::ComputeKernel::ScatterFAddF16
                               : omarchy::ComputeKernel::ScatterFCasF16;
      } else {
        kernel = general_index ? omarchy::ComputeKernel::ScatterGeneralF16
                               : scatter_word_kernel(multi_index, triple_index, out.dtype());
      }
      break;
    case bfloat16:
      map_code = 0;
      if (is_sum || is_prod) {
        kernel = hw_atomic_add ? omarchy::ComputeKernel::ScatterFAddBF16
                               : omarchy::ComputeKernel::ScatterFCasBF16;
      } else {
        kernel = general_index ? omarchy::ComputeKernel::ScatterGeneralBF16
                               : scatter_word_kernel(multi_index, triple_index, out.dtype());
      }
      break;
    case bool_:
      map_code = 1;
      kernel = general_index ? omarchy::ComputeKernel::ScatterGeneralBool
                             : scatter_word_kernel(multi_index, triple_index, out.dtype());
      break;
    case complex64:
      map_code = 0;
      kernel = omarchy::ComputeKernel::ScatterComplex64;
      break;
    case uint8:
    case int8:
    case uint16:
    case int16: {
      // The narrow variants implement the rank-slot NONE path only;
      // Max/Min would need widened key scratch and Sum/Prod a widened
      // accumulation, so those reductions keep the named refusal.
      if (!no_index && reduce_type != Scatter::None) {
        omarchy::unsupported("Scatter dtype", out);
      }
      if (out.dtype() == uint16 || out.dtype() == int16) {
        const auto& caps = encoder.device().capabilities();
        if (!caps.storage_buffer_16bit_access || !caps.shader_int16) {
          omarchy::unsupported("Scatter 16-bit capability", out);
        }
      }
      map_code = (out.dtype() == int8 || out.dtype() == int16) ? 1 : 2;
      if (general_index) {
        kernel = out.dtype() == uint8 ? omarchy::ComputeKernel::ScatterGeneralU8
            : out.dtype() == int8 ? omarchy::ComputeKernel::ScatterGeneralI8
            : out.dtype() == uint16 ? omarchy::ComputeKernel::ScatterGeneralU16
                                    : omarchy::ComputeKernel::ScatterGeneralI16;
      } else {
        kernel = scatter_word_kernel(multi_index, triple_index, out.dtype());
      }
      break;
    }
    default:
      omarchy::unsupported("Scatter dtype", out);
  }
  CopyType copy_type = src.data_size() == 1 ? CopyType::Scalar
      : (src.flags().row_contiguous && src.data_size() == src.size())
      ? CopyType::Vector
      : CopyType::General;
  copy_gpu(src, out, copy_type, out.primitive().stream());
  if (updates.size() == 0 || (!no_index && indices.size() == 0)) {
    return;
  }
  if (!no_index && indices.size() > (size_t{1} << 31)) {
    omarchy::unsupported("Scatter slot count", out);
  }
  // Materialize non-dense index and update views. Test data_size
  // against size rather than trusting the flags: a broadcast view can
  // carry a contiguous flag while holding fewer elements than the
  // shape names (the lying-contiguous-flag defect family).
  const array* idx = &indices;
  std::optional<array> idx_mat;
  if (!no_index && (!indices.flags().row_contiguous ||
      indices.data_size() != indices.size())) {
    idx_mat = array(indices.shape(), indices.dtype(), nullptr, {});
    copy_gpu(indices, *idx_mat, CopyType::General, out.primitive().stream());
    encoder.add_temporary(*idx_mat);
    idx = &*idx_mat;
  }
  if (multi_index) {
    // Upstream promotes all index arrays together before the primitive
    // sees them, so the later arrays share the first's dtype and
    // shape; their layouts materialize like the first.
    if (indices_b.size() != indices.size()) {
      omarchy::unsupported("Scatter index shape", out);
    }
    if (indices_b.dtype() != indices.dtype()) {
      omarchy::unsupported("Scatter index dtype", out);
    }
  }
  if (general_index) {
    for (size_t i = 1; i < axes.size(); ++i) {
      const array& current = inputs.at(i + 1);
      if (current.size() != indices.size()) {
        omarchy::unsupported("Scatter index shape", out);
      }
      if (current.dtype() != indices.dtype()) {
        omarchy::unsupported("Scatter index dtype", out);
      }
    }
  }
  if (triple_index) {
    if (indices_c.size() != indices.size()) {
      omarchy::unsupported("Scatter index shape", out);
    }
    if (indices_c.dtype() != indices.dtype()) {
      omarchy::unsupported("Scatter index dtype", out);
    }
  }
  const array* idx_b = &indices_b;
  std::optional<array> idx_b_mat;
  if (multi_index && !general_index &&
      (!indices_b.flags().row_contiguous ||
       indices_b.data_size() != indices_b.size())) {
    idx_b_mat =
        array(indices_b.shape(), indices_b.dtype(), nullptr, {});
    copy_gpu(
        indices_b, *idx_b_mat, CopyType::General, out.primitive().stream());
    encoder.add_temporary(*idx_b_mat);
    idx_b = &*idx_b_mat;
  }
  const array* idx_c = &indices_c;
  std::optional<array> idx_c_mat;
  if (triple_index &&
      (!indices_c.flags().row_contiguous ||
       indices_c.data_size() != indices_c.size())) {
    idx_c_mat =
        array(indices_c.shape(), indices_c.dtype(), nullptr, {});
    copy_gpu(
        indices_c, *idx_c_mat, CopyType::General, out.primitive().stream());
    encoder.add_temporary(*idx_c_mat);
    idx_c = &*idx_c_mat;
  }
  const array* upd = &updates;
  std::optional<array> upd_mat;
  if (updates.data_size() != updates.size()) {
    // Broadcast update: Scalar for the single-source form, General for
    // the strided multi-source form; Vector would flat-copy past the
    // source elements.
    upd_mat = array(updates.shape(), updates.dtype(), nullptr, {});
    copy_gpu(
        updates,
        *upd_mat,
        updates.data_size() == 1 ? CopyType::Scalar : CopyType::General,
        out.primitive().stream());
    encoder.add_temporary(*upd_mat);
    upd = &*upd_mat;
  } else if (!updates.flags().row_contiguous) {
    upd_mat = array(updates.shape(), updates.dtype(), nullptr, {});
    copy_gpu(updates, *upd_mat, CopyType::Vector, out.primitive().stream());
    encoder.add_temporary(*upd_mat);
    upd = &*upd_mat;
  }
  if (no_index) {
    idx = upd;
  }
  std::optional<array> packed_indices;
  std::optional<array> axis_metadata;
  if (general_index) {
    size_t segment_bytes = (indices.nbytes() + 3u) & ~size_t{3};
    size_t segment_items = segment_bytes / indices.itemsize();
    packed_indices.emplace(
        Shape{static_cast<int>(segment_items * axes.size())},
        indices.dtype(),
        nullptr,
        std::vector<array>{});
    array::Flags flags;
    flags.contiguous = true;
    flags.row_contiguous = true;
    flags.col_contiguous = true;
    packed_indices->set_data(
        allocate_omarchy(packed_indices->nbytes()),
        packed_indices->size(),
        Strides{1},
        flags,
        0);
    encoder.add_temporary(*packed_indices);
    Strides dense_strides(indices.ndim(), 1);
    for (int axis = indices.ndim() - 2; axis >= 0; --axis) {
      dense_strides[axis] =
          dense_strides[axis + 1] * indices.shape(axis + 1);
    }
    for (size_t i = 0; i < axes.size(); ++i) {
      const array& current = inputs.at(i + 1);
      copy_gpu_inplace(
          current,
          *packed_indices,
          current.shape(),
          current.strides(),
          dense_strides,
          0,
          i * segment_items,
          CopyType::GeneralGeneral,
          out.primitive().stream());
    }
    std::vector<uint32_t> words;
    words.reserve(3 * axes.size());
    for (size_t axis : axes) {
      words.push_back(checked_u32(out.shape(axis), "Scatter", out));
    }
    for (size_t axis : axes) {
      words.push_back(checked_u32(out.strides(axis), "Scatter", out));
    }
    for (size_t i = 0; i < axes.size(); ++i) {
      words.push_back(checked_u32(i * segment_bytes / 4, "Scatter", out));
    }
    axis_metadata.emplace(
        Shape{static_cast<int>(words.size())},
        uint32,
        nullptr,
        std::vector<array>{});
    axis_metadata->set_data(
        allocate_omarchy(axis_metadata->nbytes()),
        axis_metadata->size(),
        Strides{1},
        flags,
        0);
    std::memcpy(
        axis_metadata->buffer().raw_ptr(), words.data(), axis_metadata->nbytes());
    encoder.add_temporary(*axis_metadata);
    idx = &*packed_indices;
  }
  uint32_t index_mode = no_index ? 0u : scatter_index_mode(*idx, out, "Scatter");
  size_t index_ndim = no_index ? 0u : indices.ndim();
  size_t update_ndim = updates.ndim() - index_ndim;
  if (update_ndim > 4) {
    omarchy::unsupported("Scatter update rank", out);
  }
  uint32_t count = no_index ? 1u : checked_u32(indices.size(), "Scatter", out);
  omarchy::ComputeParams params;
  // Output element bound for the shader's target guard: update blocks
  // whose trailing dims overflow the output are skipped instead of
  // writing out of range (upstream leaves that undefined).
  params.dims = checked_u32(out.size(), "Scatter", out);
  params.rhs_size = no_index ? 1u : 0u;
  params.reduce_size = no_index ? 1u : checked_u32(out.shape(axes[0]), "Scatter", out);
  params.output_size = checked_u32(updates.size() / count, "Scatter", out);
  if (multi_index && !general_index) {
    // Axis-1 addressing rides fields the single-index kernel never
    // reads: the axis dim in matrix_n, the axis stride in matrix_k,
    // and the second array's word offset in lhs_size.
    params.matrix_n = checked_u32(out.shape(axes[1]), "Scatter", out);
    params.matrix_k = checked_u32(out.strides(axes[1]), "Scatter", out);
    params.lhs_size = scatter_index_offset(*idx_b, out, "Scatter");
  }
  if (triple_index) {
    // Axis-2 rides the fields the narrower kernels never read: the
    // axis dim in lhs_gap, the axis stride in rhs_gap, and the third
    // array's word offset in out_strides[0]. rhs_size stays the
    // no-index flag the first axis checks and must not be reused.
    params.lhs_gap = checked_u32(out.shape(axes[2]), "Scatter", out);
    params.rhs_gap = checked_u32(out.strides(axes[2]), "Scatter", out);
    params.out_strides[0] = scatter_index_offset(*idx_c, out, "Scatter");
  }
  params.matrix_m = no_index ? 0u : checked_u32(out.strides(axes[0]), "Scatter", out);
  params.rhs_offset = no_index || general_index
      ? 0u
      : scatter_index_offset(*idx, out, "Scatter");
  if (general_index) {
    params.matrix_n = checked_u32(axes.size(), "Scatter", out);
  }
  params.output_offset = checked_item_offset(out, out.size(), "Scatter", out);
  params.aux_size = index_mode;
  params.aux_offset = map_code;
  params.flags = checked_u32(update_ndim, "Scatter", out);
  for (size_t i = 0; i < update_ndim; ++i) {
    params.shape[i] = checked_u32(
        updates.shape(index_ndim + i), "Scatter", out);
    params.in_strides[i] = checked_u32(out.strides(i), "Scatter", out);
  }
  // The kernel walks update elements: slot = t / output_size. The
  // update base offset matters for sliced views.
  params.lhs_offset =
      checked_item_offset(*upd, upd->size(), "Scatter", out);
  if (static_cast<uint64_t>(count) * params.output_size > 0xFFFFFFFFull) {
    omarchy::unsupported("Scatter update span", out);
  }
  uint32_t elements = checked_u32(
      static_cast<uint64_t>(count) * params.output_size, "Scatter", out);
  // The kernel loop bound is the update element count, not the slot
  // count: with multi-element update blocks, slot-count would drop
  // every element past the first block.
  params.count = elements;
  if (is_sum && (out.dtype() == int32 || out.dtype() == uint32)) {
    // Phase 6: integer atomicAdd. Integer addition is associative, so
    // the result is deterministic even under duplicate indices. The
    // multi-index kernel binds every index array; unused slots of the
    // array stay unbound for the narrower paths.
    std::array<omarchy::ComputeBinding, 5> bindings{
        binding(out), binding(*upd), binding(*idx), binding(*idx_b)};
    uint32_t bound;
    if (general_index) {
      bindings[3] = binding(out);
      bindings[4] = binding(*axis_metadata);
      bound = 5;
    } else {
      if (triple_index) {
        bindings[4] = binding(*idx_c);
      }
      bound = triple_index ? 5u : (multi_index ? 4u : 3u);
    }
    params.operation = 6;
    encoder.dispatch_compute(
        kernel,
        std::span<const omarchy::ComputeBinding>(bindings.data(), bound),
        params,
        omarchy::compute_dispatch_group_count(elements));
    return;
  }
  const bool bool_word = out.dtype() == bool_;
  if ((float_reduce && (is_sum || is_prod)) ||
      (complex_reduce && is_sum) ||
      (bool_word &&
       (is_sum || is_prod || reduce_type == Scatter::Max ||
        reduce_type == Scatter::Min))) {
    // Scratch accumulation paths: float Sum/Prod and bool Sum/Prod/
    // Max/Min. Float Sum runs op 11 (fp32 hardware atomicAdd) or the
    // FCAS op 17 (compare-exchange add) and stores at op 12; float
    // Prod runs op 13 (CAS fp32 multiply) and multiplies into the
    // copied src at op 16. Bool Sum/Max OR the canonical update bit
    // (op 6) and byte-write at op 14; Prod/Min AND (op 7) and
    // byte-write at op 15.
    bool float_sum = float_reduce && is_sum;
    bool float_prod = float_reduce && is_prod;
    bool bool_or = bool_word && (is_sum || reduce_type == Scatter::Max);
    bool bool_and = bool_word && (is_prod || reduce_type == Scatter::Min);
    uint32_t clear_value = float_prod ? 0x3F800000u
        : bool_and ? 0xFFFFFFFFu
        : 0u;
    size_t scratch_size = complex_reduce ? 2 * out.size() : out.size();
    array scratch = make_u32_scratch(scratch_size, encoder);
    dispatch_clear_u32(scratch, clear_value, encoder);
    std::array<omarchy::ComputeBinding, 6> bindings{
        binding(out),
        binding(*upd),
        binding(*idx),
        binding(*idx_b),
        binding(*idx_c),
        binding(scratch)};
    uint32_t bound;
    if (general_index) {
      bindings[3] = binding(scratch);
      bindings[4] = binding(*axis_metadata);
      bound = 5;
    } else {
      if (!multi_index) {
        bindings[3] = binding(scratch);
      } else if (!triple_index) {
        bindings[4] = binding(scratch);
      }
      bound = triple_index ? 6u : (multi_index ? 5u : 4u);
    }
    uint32_t accumulate;
    uint32_t finalize;
    if (complex_reduce) {
      accumulate = 18;
      finalize = 19;
    } else if (float_sum) {
      accumulate = hw_atomic_add ? 11u : 17u;
      finalize = 12;
    } else if (float_prod) {
      accumulate = 13;
      finalize = 16;
    } else if (bool_or) {
      accumulate = 6;
      finalize = 14;
    } else {
      accumulate = 7;
      finalize = 15;
    }
    params.operation = accumulate;
    encoder.dispatch_compute(
        kernel,
        std::span<const omarchy::ComputeBinding>(bindings.data(), bound),
        params,
        omarchy::compute_dispatch_group_count(elements));
    params.count = checked_u32(out.size(), "Scatter", out);
    params.operation = finalize;
    encoder.dispatch_compute(
        kernel,
        std::span<const omarchy::ComputeBinding>(bindings.data(), bound),
        params,
        omarchy::compute_dispatch_group_count(params.count));
    return;
  }
  uint32_t phase1 = 0;
  uint32_t phase2 = 0;
  uint32_t clear_value = 0;
  if (reduce_type == Scatter::None) {
    phase1 = 0;
    phase2 = 1;
  } else if (reduce_type == Scatter::Max) {
    phase1 = 2;
    phase2 = 4;
  } else if (reduce_type == Scatter::Prod) {
    phase1 = 7;
    phase2 = 8;
    clear_value = 1;
  } else {
    phase1 = 3;
    phase2 = 5;
    clear_value = 0xFFFFFFFFu;
  }
  array scratch = make_u32_scratch(out.size(), encoder);
  dispatch_clear_u32(scratch, clear_value, encoder);
  // The multi-index kernel moves scratch to binding 4 and binds the
  // second index array at binding 3; the span width follows the case.
  std::array<omarchy::ComputeBinding, 6> bindings{
      binding(out),
      binding(*upd),
      binding(*idx),
      binding(*idx_b),
      binding(*idx_c),
      binding(scratch)};
  uint32_t bound;
  if (general_index) {
    bindings[3] = binding(scratch);
    bindings[4] = binding(*axis_metadata);
    bound = 5;
  } else {
    if (!multi_index) {
      bindings[3] = binding(scratch);
    } else if (!triple_index) {
      bindings[4] = binding(scratch);
    }
    bound = triple_index ? 6u : (multi_index ? 5u : 4u);
  }
  params.operation = phase1;
  encoder.dispatch_compute(
      kernel,
      std::span<const omarchy::ComputeBinding>(bindings.data(), bound),
      params,
      omarchy::compute_dispatch_group_count(elements));
  // None pass 2 walks update elements; Max/Min finalize walks output
  // elements.
  if (reduce_type == Scatter::None) {
    params.count = elements;
  } else {
    params.count = checked_u32(out.size(), "Scatter", out);
  }
  params.operation = phase2;
  encoder.dispatch_compute(
      kernel,
      std::span<const omarchy::ComputeBinding>(bindings.data(), bound),
      params,
      omarchy::compute_dispatch_group_count(params.count));
}
void ScatterAxis::eval_gpu(const std::vector<array>& inputs, array& out) {
  auto [reduce_type, axis] = state();
  const array& src = inputs.at(0);
  const array& indices = inputs.at(1);
  const array& updates = inputs.at(2);
  auto& encoder = omarchy::get_command_encoder(out.primitive().stream());
  bool is_sum = reduce_type == ScatterAxis::Sum;
  if (out.dtype() == float16 || out.dtype() == bfloat16) {
    require_float_dtype("ScatterAxis", src, out, encoder);
  }
  const bool float_reduce =
      out.dtype() == float32 || out.dtype() == float16 ||
      out.dtype() == bfloat16;
  const bool complex_reduce = out.dtype() == complex64;
  // Same upstream grounding as general Scatter: Metal's float axis
  // scatter add is a native atomic fetch add, so duplicate order is
  // nondeterministic upstream and no ordering contract exists to
  // preserve. Devices without shaderBufferFloat32AtomicAdd run the
  // FCAS axis variants (op 17 compare-exchange add) instead of
  // refusing: the M1 Honeykrisp does not advertise
  // VK_EXT_shader_atomic_float at all.
  const bool hw_atomic_add =
      encoder.device().capabilities().shader_atomic_float_add;
  omarchy::ComputeKernel kernel;
  switch (out.dtype()) {
    case float32:
      kernel = !is_sum ? omarchy::ComputeKernel::ScatterAxisU32
          : hw_atomic_add ? omarchy::ComputeKernel::ScatterAxisFAddF32
                          : omarchy::ComputeKernel::ScatterAxisFCasF32;
      break;
    case int32:
    case uint32:
      kernel = omarchy::ComputeKernel::ScatterAxisU32;
      break;
    case float16:
      kernel = !is_sum ? omarchy::ComputeKernel::ScatterAxisF16
          : hw_atomic_add ? omarchy::ComputeKernel::ScatterAxisFAddF16
                          : omarchy::ComputeKernel::ScatterAxisFCasF16;
      break;
    case bfloat16:
      kernel = !is_sum ? omarchy::ComputeKernel::ScatterAxisBF16
          : hw_atomic_add ? omarchy::ComputeKernel::ScatterAxisFAddBF16
                          : omarchy::ComputeKernel::ScatterAxisFCasBF16;
      break;
    case bool_:
      kernel = omarchy::ComputeKernel::ScatterAxisBool;
      break;
    case complex64:
      kernel = omarchy::ComputeKernel::ScatterAxisComplex64;
      break;
    default:
      omarchy::unsupported("ScatterAxis dtype", out);
  }
  omarchy::capsim::require_backed(
      encoder.device(),
      encoder.device().capabilities(),
      hw_atomic_add && is_sum,
      "ScatterAxisFAdd*",
      "atomic_float_add",
      encoder.device().hardware_capabilities().shader_atomic_float_add);
  CopyType copy_type = src.data_size() == 1 ? CopyType::Scalar
      : (src.flags().row_contiguous && src.data_size() == src.size())
      ? CopyType::Vector
      : CopyType::General;
  copy_gpu(src, out, copy_type, out.primitive().stream());
  if (indices.size() == 0) {
    return;
  }
  if (indices.size() > (size_t{1} << 31)) {
    omarchy::unsupported("ScatterAxis slot count", out);
  }
  // Materialize non-dense index views; test data_size against size
  // rather than trusting the flags (lying-contiguous-flag family).
  const array* idx = &indices;
  std::optional<array> idx_mat;
  if (!indices.flags().row_contiguous ||
      indices.data_size() != indices.size()) {
    idx_mat = array(indices.shape(), indices.dtype(), nullptr, {});
    copy_gpu(indices, *idx_mat, CopyType::General, out.primitive().stream());
    encoder.add_temporary(*idx_mat);
    idx = &*idx_mat;
  }
  // A negative axis-stride on src or updates used to be passed into
  // checked_u32(size_t, ...) unchecked, where the int64_t-to-size_t
  // cast turned -8 into 0xFFFFFFFFFFFFFFF8 and tripped the
  // "with more than UINT32_MAX elements" refusal. Materialize the
  // operand to a dense contiguous buffer so the downstream check sees
  // a non-negative stride; out is always dense because the upstream
  // Primitive::eval_gpu allocates a fresh output. The optional owns
  // the buffer for the rest of the eval; the pointer is taken from
  // the optional (never from a local), matching the idx_mat pattern
  // above.
  const array* src_ptr = &src;
  std::optional<array> src_mat;
  const array* upd_ptr = &updates;
  std::optional<array> upd_mat;
  if (src.strides(axis) < 0) {
    src_mat = array(src.shape(), src.dtype(), nullptr, {});
    copy_gpu(src, *src_mat, CopyType::General, out.primitive().stream());
    encoder.add_temporary(*src_mat);
    src_ptr = &*src_mat;
  }
  if (updates.strides(axis) < 0) {
    upd_mat = array(updates.shape(), updates.dtype(), nullptr, {});
    copy_gpu(updates, *upd_mat, CopyType::General, out.primitive().stream());
    encoder.add_temporary(*upd_mat);
    upd_ptr = &*upd_mat;
  }
  int non_axis = out.ndim() - 1;
  if (non_axis > 4) {
    omarchy::unsupported("ScatterAxis rank", out);
  }
  size_t post_size = 1;
  for (int i = axis + 1; i < out.ndim(); ++i) {
    post_size *= out.shape(i);
  }
  uint32_t count = checked_u32(indices.size(), "ScatterAxis", out);
  omarchy::ComputeParams params;
  params.count = count;
  params.reduce_size = checked_u32(src_ptr->shape(axis), "ScatterAxis", out);
  params.output_size = checked_u32(post_size, "ScatterAxis", out);
  params.aux_size = checked_u32(indices.shape(axis), "ScatterAxis", out);
  params.aux_offset = scatter_index_mode(*idx, out, "ScatterAxis");
  // lhs_offset carries the update base element offset; the shader
  // walks update addresses through out_strides plus matrix_n.
  params.lhs_offset =
      checked_item_offset(*upd_ptr, upd_ptr->size(), "ScatterAxis", out);
  params.rhs_offset = scatter_index_offset(*idx, out, "ScatterAxis");
  params.output_offset = checked_item_offset(out, out.size(), "ScatterAxis", out);
  params.matrix_m = checked_u32(src_ptr->strides(axis), "ScatterAxis", out);
  params.matrix_n = checked_u32(upd_ptr->strides(axis), "ScatterAxis", out);
  params.matrix_k = checked_u32(axis, "ScatterAxis", out);
  params.flags = checked_u32(non_axis, "ScatterAxis", out);
  for (int i = 0, d = 0; i < out.ndim(); ++i) {
    if (i == axis) {
      continue;
    }
    params.shape[d] = checked_u32(out.shape(i), "ScatterAxis", out);
    params.in_strides[d] = checked_u32(src_ptr->strides(i), "ScatterAxis", out);
    params.out_strides[d] = checked_u32(upd_ptr->strides(i), "ScatterAxis", out);
    ++d;
  }
  // Sum: int rides the direct atomicAdd (op 6); float accumulates in
  // the fp32 scratch (op 11, or the FCAS op-17 compare-exchange add
  // without hardware float atomics) and stores once (op 12); bool
  // ORs the canonical bit (op 6) and byte-writes (op 14). Duplicate
  // order matches upstream GPU semantics.
  if (is_sum) {
    bool int_sum = out.dtype() == int32 || out.dtype() == uint32;
    std::optional<array> scratch;
    if (!int_sum) {
      scratch = make_u32_scratch(
          complex_reduce ? 2 * out.size() : out.size(), encoder);
      dispatch_clear_u32(*scratch, 0, encoder);
    }
    std::array<omarchy::ComputeBinding, 4> bindings{
        binding(out),
        binding(*idx),
        binding(*upd_ptr),
        int_sum ? binding(out) : binding(*scratch)};
    uint32_t bound = int_sum ? 3u : 4u;
    params.operation = int_sum || out.dtype() == bool_ ? 6u
        : complex_reduce ? 18u
        : hw_atomic_add ? 11u
        : 17u;
    encoder.dispatch_compute(
        kernel,
        std::span<const omarchy::ComputeBinding>(bindings.data(), bound),
        params,
        omarchy::compute_dispatch_group_count(count));
    if (!int_sum) {
      params.count = checked_u32(out.size(), "ScatterAxis", out);
      params.operation = out.dtype() == bool_ ? 14u
          : complex_reduce ? 19u
          : 12u;
      encoder.dispatch_compute(
          kernel,
          std::span<const omarchy::ComputeBinding>(bindings.data(), bound),
          params,
          omarchy::compute_dispatch_group_count(params.count));
    }
    return;
  }
  // None: rank-max scratch, then the winning slot rewrites the target
  // byte/word, which reproduces the CPU's sequential last-write-wins
  // order.
  array scratch = make_u32_scratch(out.size(), encoder);
  dispatch_clear_u32(scratch, 0, encoder);
  std::array<omarchy::ComputeBinding, 4> bindings{
      binding(out), binding(*idx), binding(*upd_ptr), binding(scratch)};
  params.operation = 0;
  encoder.dispatch_compute(
      kernel,
      std::span<const omarchy::ComputeBinding>(bindings.data(), 4u),
      params,
      omarchy::compute_dispatch_group_count(count));
  params.operation = 1;
  encoder.dispatch_compute(
      kernel,
      std::span<const omarchy::ComputeBinding>(bindings.data(), 4u),
      params,
      omarchy::compute_dispatch_group_count(count));
}
// SearchSorted serves the categorical sampler: one binary search over
// a sorted 1-D row per value, with both operands already promoted to
// the same dtype by the op layer. The right flag picks between the
// first index at or after the value (left) and the first index after
// it (right), matching the upstream CPU comparator.
void SearchSorted::eval_gpu(const std::vector<array>& inputs, array& out) {
  const array& sequence = inputs.at(0);
  const array& values = inputs.at(1);
  bool right = state();
  auto& encoder = omarchy::get_command_encoder(out.primitive().stream());
  if (out.dtype() != uint32 || sequence.dtype() != values.dtype()) {
    omarchy::unsupported("SearchSorted dtype", out);
  }
  if (sequence.dtype() != float32 && sequence.dtype() != float16 &&
      sequence.dtype() != bfloat16 && sequence.dtype() != int32 &&
      sequence.dtype() != uint32) {
    omarchy::unsupported("SearchSorted dtype", out);
  }
  const auto& capabilities = encoder.device().capabilities();
  if (sequence.dtype() == float16 &&
      (!capabilities.shader_float16 ||
       !capabilities.storage_buffer_16bit_access)) {
    omarchy::unsupported("SearchSorted float16 capability", out);
  }
  if (sequence.dtype() == bfloat16 &&
      (!capabilities.storage_buffer_16bit_access ||
       !capabilities.shader_int16)) {
    omarchy::unsupported("SearchSorted bfloat16 capability", out);
  }
  if (sequence.ndim() != 1) {
    omarchy::unsupported("non-1-D SearchSorted", out);
  }
  std::optional<array> sequence_temp;
  std::optional<array> values_temp;
  const array& sequence_d = ensure_dense(
      sequence,
      sequence.flags().row_contiguous,
      sequence_temp,
      encoder,
      stream());
  const array& values_d = ensure_dense(
      values, values.flags().row_contiguous, values_temp, encoder, stream());
  out.set_data(allocate_omarchy(out.nbytes()));
  if (out.size() == 0) {
    return;
  }
  omarchy::ComputeParams params;
  params.count = checked_u32(values.size(), "SearchSorted", out);
  params.operation = right ? 1u : 0u;
  params.reduce_size = checked_u32(sequence.size(), "SearchSorted", out);
  params.output_size = params.count;
  params.lhs_offset = checked_item_offset(
      sequence_d, sequence_d.size(), "SearchSorted", out);
  params.rhs_offset = checked_item_offset(
      values_d, values_d.size(), "SearchSorted", out);
  params.output_offset = checked_item_offset(out, out.size(), "SearchSorted", out);
  std::array<omarchy::ComputeBinding, 3> bindings{
      binding(sequence_d), binding(values_d), binding(out)};
  auto kernel = sequence.dtype() == float16
      ? omarchy::ComputeKernel::SearchSortedF16
      : sequence.dtype() == bfloat16
      ? omarchy::ComputeKernel::SearchSortedBF16
      : sequence.dtype() == int32 ? omarchy::ComputeKernel::SearchSortedI32
                                  : sequence.dtype() == uint32
          ? omarchy::ComputeKernel::SearchSortedU32
          : omarchy::ComputeKernel::SearchSortedF32;
  encoder.dispatch_compute(
      kernel,
      bindings,
      params,
      omarchy::compute_dispatch_group_count(params.count));
}

// Select serves tril/triu (the where() pair behind composed lu), the
// sampler chain's scalar selects, and the composed causal mask. Value
// dtypes are float32, float16, bfloat16, int32, uint32, bool, complex64,
// int64, and uint64 (the last three ride two-raw-words or word-identity
// variants), and
// every operand layout routes through one of two transports in
// select.comp. The flat transport keeps the modulo fast path for dense
// operands. The general transport unravels the output coordinate over
// the collapsed broadcast shape and indexes the true and false operands
// through their own strides, where a stride of 0 broadcasts an axis -
// the same transport the compare and elementwise kernels use. Layout
// gates consult data_size and strides directly and never the contiguous
// flags: this session found five arrays whose flags claimed dense while
// data_size was smaller than size, so a flag-trusting gate would read
// out of bounds.
void Select::eval_gpu(const std::vector<array>& inputs, array& out) {
  const array& condition = inputs.at(0);
  const array& truthy = inputs.at(1);
  const array& falsy = inputs.at(2);
  auto& encoder = omarchy::get_command_encoder(out.primitive().stream());
  if (condition.dtype() != bool_ || truthy.dtype() != out.dtype() ||
      falsy.dtype() != out.dtype()) {
    omarchy::unsupported("Select dtype", out);
  }
  omarchy::ComputeKernel kernel;
  switch (out.dtype()) {
    case float32:
      kernel = omarchy::ComputeKernel::SelectF32;
      break;
    case float16:
      kernel = omarchy::ComputeKernel::SelectF16;
      break;
    case bfloat16:
      kernel = omarchy::ComputeKernel::SelectBF16;
      break;
    case int32:
    case uint32:
      kernel = omarchy::ComputeKernel::SelectI32;
      break;
    case bool_:
      kernel = omarchy::ComputeKernel::SelectBool;
      break;
    case complex64:
      // complex64 select rides the per-element uvec2 variant: the
      // value buffers carry two raw 32-bit words per element, the
      // condition stays a packed-bool byte stream, and the word
      // count math is unchanged because the per-thread lane loop
      // already counts condition elements, not value words.
      kernel = omarchy::ComputeKernel::SelectComplex64;
      break;
    case int64:
    case uint64:
      // Same two-raw-words bit-copy variant as complex64; a select
      // does not interpret the payload, and int64 elements are exactly
      // a uvec2. Serves the gated-delta chunked path (qwen3_5 GDN).
      kernel = omarchy::ComputeKernel::SelectI64;
      break;
    default:
      omarchy::unsupported("Select dtype", out);
  }
  // The value-variant kernels statically read the axis-metadata buffer
  // at binding 4 (their rank>4 broadcast transport), so every non-bool
  // Select dispatch carries five bindings; the packed-bool variant
  // keeps its dense-only four-binding interface. The spec floor is
  // four slots, so devices at the floor cannot run the value variants
  // and must refuse by name.
  if (out.dtype() != bool_ &&
      encoder.device().compute().binding_limit() < 5) {
    omarchy::unsupported(
        "Select needs 5 storage-buffer bindings; this device allows " +
            std::to_string(encoder.device().compute().binding_limit()) +
        ".",
        out);
  }
  // Dense row-major means the flat element index is the memory index:
  // data_size equals size and the strides are the exact suffix products.
  // Broadcast views carry a stride of 0 and transposed or sliced views
  // permute the strides, so all of them fail this check and route to
  // the general transport or a materialization.
  auto dense_row_major = [](const array& value) {
    if (value.data_size() != value.size()) {
      return false;
    }
    int64_t expected = 1;
    for (int axis = value.ndim() - 1; axis >= 0; --axis) {
      if (value.strides()[axis] != expected) {
        return false;
      }
      expected *= static_cast<int64_t>(value.shape(axis));
    }
    return true;
  };
  auto is_suffix_shape = [](const Shape& small, const Shape& big) {
    if (small.size() > big.size()) {
      return false;
    }
    size_t offset = big.size() - small.size();
    for (size_t axis = 0; axis < small.size(); ++axis) {
      if (small[axis] != big[offset + axis]) {
        return false;
      }
    }
    return true;
  };
  bool condition_flat =
      dense_row_major(condition) && condition.data_size() == out.size();
  bool truthy_flat = dense_row_major(truthy) && truthy.shape() == out.shape();
  bool falsy_scalar = falsy.data_size() == 1;
  bool falsy_flat = falsy_scalar ||
      (dense_row_major(falsy) &&
       (falsy.shape() == out.shape() ||
        is_suffix_shape(falsy.shape(), out.shape())));
  // The Honeykrisp bool word read only executes correctly in the
  // straight-line select.comp form, whose condition address requires a
  // flat condition. A broadcast or strided condition view is
  // materialized through the logical_or pipeline, whose dual-buffer
  // word reads are correct on that driver; binding the same buffer as
  // both inputs makes the OR an identity copy. The packed-bool output
  // kernel keeps every bool word load in that same straight-line form,
  // so it additionally requires its value operands dense over the full
  // output count and word-aligned; anything else is materialized the
  // same way. The encoder keeps the temporaries alive until the
  // committed work completes.
  auto materialize_bool_operand = [&](const array& value) {
    array dense(value.shape(), bool_, nullptr, {});
    dense.set_data(allocate_omarchy(dense.nbytes()));
    uint32_t material_count = checked_u32(dense.size(), name(), out);
    uint32_t material_words = checked_u32(
        (static_cast<uint64_t>(material_count) + 3) / 4, name(), out);
    // The logical_or kernel accumulates each canonical output byte with
    // atomicOr, so the destination must start zeroed - a fresh
    // allocation holds whatever the allocator recycled.
    omarchy::ComputeParams clear_params;
    clear_params.count = material_words;
    std::array<omarchy::ComputeBinding, 1> clear_bindings{binding(dense)};
    encoder.dispatch_compute(
        omarchy::ComputeKernel::ClearU32,
        clear_bindings,
        clear_params,
        omarchy::compute_dispatch_group_count(material_words));
    omarchy::ComputeParams material_params;
    material_params.count = material_count;
    material_params.lhs_size = checked_u32(value.data_size(), name(), out);
    material_params.rhs_size = material_params.lhs_size;
    material_params.output_size = material_count;
    material_params.lhs_offset = checked_item_offset(
        value, material_params.lhs_size, name(), out);
    material_params.rhs_offset = material_params.lhs_offset;
    material_params.output_offset = checked_item_offset(
        dense, material_count, name(), out);
    std::optional<array> axis_metadata = fill_broadcast_transport(
        name(), material_params, value, value, dense, encoder);
    std::array<omarchy::ComputeBinding, 4> material_bindings{
        binding(value),
        binding(value),
        binding(dense),
        binding(axis_metadata ? *axis_metadata : dense)};
    dispatch_logical_chunked(encoder, material_bindings, material_params);
    encoder.add_temporary(dense);
    return dense;
  };
  auto word_aligned = [](const array& value) {
    return value.offset() % value.itemsize() == 0 &&
        (value.offset() / value.itemsize()) % 4 == 0;
  };
  auto bool_kernel_ready = [&](const array& value) {
    return dense_row_major(value) && value.data_size() == out.size() &&
        word_aligned(value);
  };
  out.set_data(allocate_omarchy(out.nbytes()));
  if (out.size() == 0) {
    return;
  }
  std::vector<array> materialized;
  // Up to three operand materializations (bool output); reserving keeps
  // the .back() pointers below valid across pushes.
  materialized.reserve(3);
  const array* condition_ptr = &condition;
  const array* truthy_ptr = &truthy;
  const array* falsy_ptr = &falsy;
  bool general = false;
  if (out.dtype() == bool_) {
    if (truthy.shape() != out.shape() || falsy.shape() != out.shape()) {
      omarchy::unsupported("Select layout", out);
    }
    if (!condition_flat || !word_aligned(condition)) {
      materialized.push_back(materialize_bool_operand(condition));
      condition_ptr = &materialized.back();
    }
    if (!bool_kernel_ready(truthy)) {
      materialized.push_back(materialize_bool_operand(truthy));
      truthy_ptr = &materialized.back();
    }
    if (!bool_kernel_ready(falsy)) {
      materialized.push_back(materialize_bool_operand(falsy));
      falsy_ptr = &materialized.back();
    }
  } else {
    if (!condition_flat) {
      materialized.push_back(materialize_bool_operand(condition));
      condition_ptr = &materialized.back();
    }
    general = !truthy_flat || !falsy_flat;
    if (general &&
        (truthy.shape() != out.shape() || falsy.shape() != out.shape())) {
      omarchy::unsupported("Select layout", out);
    }
  }
  uint32_t count = checked_u32(out.size(), name(), out);
  uint32_t lhs_offset = checked_item_offset(
      *condition_ptr, condition_ptr->data_size(), name(), out);
  // A byte-misaligned flat condition shifts the per-word element window
  // by lhs_offset % 4, so the final word covers tail elements and the
  // dispatch must grow by the same amount (matching the shader's word
  // count). The materialized or aligned flat path has mis 0.
  uint32_t condition_mis = lhs_offset & 3;
  uint32_t word_count = checked_u32(
      (static_cast<uint64_t>(count) + condition_mis + 3) / 4, name(), out);
  omarchy::ComputeParams params;
  params.count = count;
  params.output_size = count;
  params.lhs_size = checked_u32(condition_ptr->data_size(), name(), out);
  params.rhs_size = checked_u32(truthy_ptr->data_size(), name(), out);
  params.aux_size = checked_u32(falsy_ptr->data_size(), name(), out);
  params.lhs_offset = lhs_offset;
  params.rhs_offset = checked_item_offset(
      *truthy_ptr, params.rhs_size, name(), out);
  params.aux_offset = checked_item_offset(
      *falsy_ptr, params.aux_size, name(), out);
  params.output_offset = checked_item_offset(out, count, name(), out);
  std::optional<array> axis_metadata;
  if (general) {
    // Collapse contiguous runs once for both strided operands; a stride
    // of 0 breaks every merge around a broadcast axis. Up to four
    // collapsed axes ride the inline push-constant arrays exactly like
    // the elementwise kernels; ranks 5 through 8 carry
    // [extents | in_strides | out_strides] in an axis-metadata storage
    // buffer (the false operand rides in_strides, the true operand
    // out_strides, matching the shader accessors), and above 8 the
    // primitive is refused by name with the limit in the message.
    auto [collapsed_shape, collapsed_strides] = collapse_contiguous_dims(
        out.shape(),
        std::vector<Strides>{truthy_ptr->strides(), falsy_ptr->strides()});
    if (collapsed_shape.size() > 8) {
      omarchy::unsupported(
          std::string("broadcast rank ") + name() +
              " exceeds the 8-axis transport limit",
          out);
    }
    params.dims = static_cast<uint32_t>(collapsed_shape.size());
    uint64_t true_span = 0;
    uint64_t false_span = 0;
    if (collapsed_shape.size() <= 4) {
      for (size_t axis = 0; axis < collapsed_shape.size(); ++axis) {
        params.shape[axis] = static_cast<uint32_t>(collapsed_shape[axis]);
        params.out_strides[axis] =
            static_cast<uint32_t>(collapsed_strides[0][axis]);
        params.in_strides[axis] =
            static_cast<uint32_t>(collapsed_strides[1][axis]);
        uint64_t extent = params.shape[axis] - 1u;
        true_span += extent * params.out_strides[axis];
        false_span += extent * params.in_strides[axis];
      }
    } else {
      size_t rank = collapsed_shape.size();
      std::vector<uint32_t> in_strides(rank);
      std::vector<uint32_t> out_strides(rank);
      for (size_t axis = 0; axis < rank; ++axis) {
        uint32_t extent = static_cast<uint32_t>(collapsed_shape[axis]);
        out_strides[axis] = static_cast<uint32_t>(collapsed_strides[0][axis]);
        in_strides[axis] = static_cast<uint32_t>(collapsed_strides[1][axis]);
        true_span += static_cast<uint64_t>(extent - 1u) * out_strides[axis];
        false_span += static_cast<uint64_t>(extent - 1u) * in_strides[axis];
      }
      std::vector<uint32_t> words;
      words.reserve(3 * rank);
      for (size_t axis = 0; axis < rank; ++axis) {
        words.push_back(static_cast<uint32_t>(collapsed_shape[axis]));
      }
      words.insert(words.end(), in_strides.begin(), in_strides.end());
      words.insert(words.end(), out_strides.begin(), out_strides.end());
      array metadata(
          Shape{static_cast<int>(words.size())}, uint32, nullptr, {});
      array::Flags flags;
      flags.contiguous = true;
      flags.row_contiguous = true;
      flags.col_contiguous = true;
      metadata.set_data(
          allocate_omarchy(metadata.nbytes()),
          metadata.size(),
          Strides{1},
          flags,
          0);
      std::memcpy(metadata.buffer().raw_ptr(), words.data(), metadata.nbytes());
      encoder.add_temporary(metadata);
      axis_metadata = std::move(metadata);
      params.matrix_k = static_cast<uint32_t>(rank);
    }
    if (!omarchy::compute_index_span_fits(params.rhs_offset, true_span + 1) ||
        !omarchy::compute_index_span_fits(
            params.aux_offset, false_span + 1)) {
      omarchy::unsupported("Select index span", out);
    }
  }
  std::array<omarchy::ComputeBinding, 5> bindings{
      binding(*condition_ptr),
      binding(*truthy_ptr),
      binding(*falsy_ptr),
      binding(out),
      binding(axis_metadata ? *axis_metadata : out)};
  // The kernel processes one output word (four elements) per thread
  // with no grid-stride loop, so very large outputs dispatch in
  // back-to-back offset chunks.
  constexpr uint64_t kMaxWordsPerDispatch =
      static_cast<uint64_t>(omarchy::kMaxComputeGroupCountX) *
      omarchy::kComputeThreadsPerGroup;
  uint32_t lhs_base = params.lhs_offset;
  uint32_t rhs_base = params.rhs_offset;
  uint32_t aux_base = params.aux_offset;
  uint32_t output_base = params.output_offset;
  uint64_t words_done = 0;
  while (words_done < word_count) {
    uint32_t chunk_words = static_cast<uint32_t>(
        std::min<uint64_t>(word_count - words_done, kMaxWordsPerDispatch));
    uint64_t chunk_elements = 4ull * words_done;
    // Condition and output stay flat across chunks. In the flat
    // transport the true operand advances linearly with them and the
    // false operand does too whenever it covers the full count; a
    // scalar false operand reads one absolute element. In the general
    // transport the strided operands were span-checked once above, and
    // the shader receives the chunk's first output element in matrix_m.
    if (!omarchy::compute_index_span_fits(
            lhs_base + chunk_elements, 4ull * chunk_words) ||
        !omarchy::compute_index_span_fits(
            output_base + chunk_elements, 4ull * chunk_words) ||
        (!general &&
            (!omarchy::compute_index_span_fits(
                 rhs_base + chunk_elements, 4ull * chunk_words) ||
             (params.aux_size == count &&
              !omarchy::compute_index_span_fits(
                  aux_base + chunk_elements, 4ull * chunk_words))))) {
      omarchy::unsupported("Select index span", out);
    }
    params.lhs_offset = checked_u32(lhs_base + chunk_elements, name(), out);
    params.output_offset =
        checked_u32(output_base + chunk_elements, name(), out);
    if (general) {
      params.matrix_m = checked_u32(chunk_elements, name(), out);
    } else {
      params.rhs_offset = checked_u32(rhs_base + chunk_elements, name(), out);
      if (params.aux_size == count) {
        params.aux_offset =
            checked_u32(aux_base + chunk_elements, name(), out);
      }
    }
    encoder.dispatch_compute(
        kernel,
        bindings,
        params,
        omarchy::compute_dispatch_group_count(chunk_words));
    words_done += chunk_words;
  }
}

OMARCHY_UNARY(Sigmoid, SigmoidOperation)
// Sign keeps the upstream three-way rule (-1, 0, 1 by comparison with
// zero, NaN mapping to 0) for float dtypes, the complex64 rule z/|z|
// with the zero element mapping to itself, and the integer rule
// (unsigned 0/1) through the integer kernel. Everything else keeps the
// named float-dtype rejection from dispatch_elementwise.
void Sign::eval_gpu(const std::vector<array>& inputs, array& out) {
  if (out.dtype() == complex64) {
    dispatch_complex(
        name(), ComplexSign, inputs, out, out.primitive().stream());
    return;
  }
  if (inputs.at(0).dtype() == bool_ && out.dtype() == bool_) {
    // Upstream sign on bool is x != 0, which is the value itself for
    // the 0/1 byte lanes.
    dispatch_int_elementwise(name(), IntSignOperation, inputs, out);
    return;
  }
  if (is_int_elementwise_dtype(out.dtype())) {
    dispatch_int_elementwise(name(), IntSignOperation, inputs, out);
    return;
  }
  dispatch_elementwise(
      name(), SignFloatOperation, inputs, out, out.primitive().stream());
}
void Sin::eval_gpu(const std::vector<array>& inputs, array& out) {
  if (out.dtype() == complex64) {
    // Upstream std::sin(complex) goes through glibc csinf, which is
    // (sin a cosh b, cos a sinh b) for normal-range inputs; the float
    // trig argument gate does not apply to the complex path because
    // the accuracy loss it guards against lives in the float range
    // reduction, not in the complex extension.
    dispatch_complex(
        name(), ComplexSin, inputs, out, out.primitive().stream());
    return;
  }
  // The shared in-shader Cody-Waite reduction (shaders/omarchy_trig.h)
  // handles large arguments: accurate vs float64 up to kTrigArgumentLimit
  // and NaN above it. The old trig_argument_gate (a full GPU sync +
  // host read per sin/cos call) is gone; its history and the owner's
  // perf-tradeoff note is dated 2026-10-03.
  dispatch_elementwise(
      name(), SinOperation, inputs, out, out.primitive().stream());
}
void Sinh::eval_gpu(const std::vector<array>& inputs, array& out) {
  if (out.dtype() == complex64) {
    dispatch_complex(
        name(), ComplexSinh, inputs, out, out.primitive().stream());
    return;
  }
  dispatch_elementwise(
      name(), SinhOperation, inputs, out, out.primitive().stream());
}
void Softmax::eval_gpu(const std::vector<array>& inputs, array& out) {
  dispatch_softmax(name(), inputs.at(0), out, stream());
}
// Read-modify-write fold of `upd` into the slice window of `out` that
// prepare_slice named. Each window position is written at most once, so
// the fold needs no atomics and stays deterministic. The collapsed
// window rank caps at four entries; negative strides and dtypes beyond
// the float/32-bit-int set keep the named refusal, the same boundary
// the strided-copy engine draws.
void dispatch_slice_update_reduce(
    SliceUpdate::ReduceType reduce_type,
    const array& upd,
    array& out,
    int64_t data_offset,
    const Strides& window_strides) {
  if (out.dtype() != float32 && out.dtype() != float16 &&
      out.dtype() != bfloat16 && out.dtype() != int32 &&
      out.dtype() != uint32) {
    omarchy::unsupported("SliceUpdate reduce dtype", out);
  }
  auto& encoder = omarchy::get_command_encoder(out.primitive().stream());
  const auto& capabilities = encoder.device().capabilities();
  if (out.dtype() == float16 &&
      (!capabilities.shader_float16 ||
       !capabilities.storage_buffer_16bit_access)) {
    omarchy::unsupported("SliceUpdate reduce float16 capability", out);
  }
  if (out.dtype() == bfloat16 &&
      (!capabilities.storage_buffer_16bit_access ||
       !capabilities.shader_int16)) {
    omarchy::unsupported("SliceUpdate reduce bfloat16 capability", out);
  }
  uint32_t operation;
  switch (reduce_type) {
    case SliceUpdate::Sum:
      operation = 0;
      break;
    case SliceUpdate::Prod:
      operation = 1;
      break;
    case SliceUpdate::Max:
      operation = 2;
      break;
    default:
      operation = 3;
      break;
  }
  // A scalar update strides zero across the window; otherwise the
  // update walks its own layout.
  bool upd_scalar = upd.data_size() == 1;
  Strides upd_strides(upd.ndim(), 0);
  if (!upd_scalar) {
    upd_strides = upd.strides();
  }
  auto [collapsed_shape, collapsed_strides] = collapse_contiguous_dims(
      upd.shape(), std::vector<Strides>{upd_strides, window_strides});
  size_t rank = collapsed_shape.size();
  if (rank > 4) {
    omarchy::unsupported("SliceUpdate reduce rank", out);
  }
  uint32_t count = checked_u32(upd.size(), "SliceUpdate reduce", out);
  omarchy::ComputeParams params;
  params.count = count;
  params.operation = operation;
  params.dims = static_cast<uint32_t>(rank);
  params.aux_offset = out.dtype() == int32 ? 1u
      : out.dtype() == uint32              ? 2u
                                           : 0u;
  for (size_t axis = 0; axis < rank; ++axis) {
    params.shape[axis] = checked_u32(
        static_cast<size_t>(collapsed_shape[axis]),
        "SliceUpdate reduce",
        out);
    int64_t in_stride = collapsed_strides[0][axis];
    int64_t out_stride = collapsed_strides[1][axis];
    if (in_stride < 0 || out_stride < 0) {
      omarchy::unsupported("negative stride copy", out);
    }
    params.in_strides[axis] = static_cast<uint32_t>(in_stride);
    params.out_strides[axis] = static_cast<uint32_t>(out_stride);
  }
  params.lhs_offset =
      checked_item_offset(upd, upd.size(), "SliceUpdate reduce", out);
  uint32_t base =
      checked_item_offset(out, out.size(), "SliceUpdate reduce", out);
  if (data_offset < 0) {
    omarchy::unsupported("SliceUpdate reduce window", out);
  }
  uint64_t window_base =
      static_cast<uint64_t>(base) + static_cast<uint64_t>(data_offset);
  if (!omarchy::compute_index_span_fits(window_base, count)) {
    omarchy::unsupported("SliceUpdate reduce index span", out);
  }
  params.output_offset = static_cast<uint32_t>(window_base);
  auto kernel = out.dtype() == int32 || out.dtype() == uint32
      ? omarchy::ComputeKernel::SliceUpdateReduceU32
      : select_float_kernel(
            out.dtype(),
            omarchy::ComputeKernel::SliceUpdateReduceF32,
            omarchy::ComputeKernel::SliceUpdateReduceF16,
            omarchy::ComputeKernel::SliceUpdateReduceBF16);
  std::array<omarchy::ComputeBinding, 2> bindings{
      binding(upd), binding(out)};
  encoder.dispatch_compute(
      kernel,
      bindings,
      params,
      omarchy::compute_dispatch_group_count(count));
}
void SliceUpdate::eval_gpu(const std::vector<array>& inputs, array& out) {
  if (out.size() == 0) {
    return;
  }

  const auto& in = inputs[0];
  const auto& upd = inputs[1];

  if (upd.size() == 0) {
    out.copy_shared_buffer(in);
    return;
  }

  // In-place append: a SliceUpdate holding the last handle to a dense
  // base pastes the update rows into that buffer instead of copying the
  // whole base first. This is the eager form of the producer-direct KV
  // window: the compiled tape's pair planner only exists inside a tape
  // eval, so eager eval (MLX_DISABLE_COMPILE=1) otherwise pays a
  // full-cache copy per member per token. Same donation rule as
  // kv_window_in_place; MLX_OMARCHY_KV_INPLACE=0 forces the copy.
  if (reduce_type_ == SliceUpdate::None && inputs.size() == 2 &&
      (std::getenv("MLX_OMARCHY_KV_INPLACE") == nullptr ||
       omarchy::env_flag("MLX_OMARCHY_KV_INPLACE")) &&
      in.is_donatable() && in.flags().row_contiguous &&
      in.size() == in.data_size() && in.offset() % in.itemsize() == 0 &&
      upd.data_shared_ptr() != in.data_shared_ptr()) {
    out.copy_shared_buffer(in);
    auto [data_offset, out_strides] =
        prepare_slice(out, start_indices_, strides_);
    copy_gpu_inplace(
        upd,
        out,
        upd.shape(),
        upd.strides(),
        out_strides,
        /* i_offset = */ 0,
        /* o_offset = */ data_offset,
        CopyType::GeneralGeneral,
        stream());
    return;
  }

  // A plain paste rides the strided-copy engine; the reduce modes run
  // the read-modify-write shader against the copied window.
  auto ctype = in.flags().contiguous && in.size() == in.data_size()
      ? CopyType::Vector
      : CopyType::General;
  copy_gpu(in, out, in.data_size() == 1 ? CopyType::Scalar : ctype, stream());

  auto [data_offset, out_strides] =
      prepare_slice(out, start_indices_, strides_);

  if (reduce_type_ != SliceUpdate::None) {
    dispatch_slice_update_reduce(
        reduce_type_, upd, out, data_offset, out_strides);
    return;
  }

  copy_gpu_inplace(
      upd,
      out,
      upd.shape(),
      upd.strides(),
      out_strides,
      /* i_offset = */ 0,
      /* o_offset = */ data_offset,
      CopyType::GeneralGeneral,
      stream());
}
void Sort::eval_gpu(const std::vector<array>& inputs, array& out) {
  const array& input = inputs.at(0);
  auto& encoder = omarchy::get_command_encoder(out.primitive().stream());
  // An empty array sorts to itself in zero work: return before the dtype
  // refusal so the upstream "test sort and scan on empty arrays" case runs
  // its no-kernel-needed path (upstream ops_tests.cpp:2992).
  if (out.size() == 0) {
    out.set_data(allocate_omarchy(0));
    return;
  }
  require_sort_dtype("Sort", input, out, false, encoder);
  dispatch_sort_any_axis("Sort", input, out, state(), false, -1, encoder);
}
void Square::eval_gpu(const std::vector<array>& inputs, array& out) {
  if (out.dtype() == complex64) {
    // z*z through the complex multiply kernel; the unary dispatch
    // binds the single input to both operand slots.
    dispatch_complex(
        name(), ComplexMultiply, inputs, out, out.primitive().stream());
    return;
  }
  if (out.dtype() == int32 || out.dtype() == uint32) {
    dispatch_int_elementwise(name(), IntSquareOperation, inputs, out);
    return;
  }
  dispatch_elementwise(
      name(), SquareOperation, inputs, out, out.primitive().stream());
}
void Sqrt::eval_gpu(const std::vector<array>& inputs, array& out) {
  if (out.dtype() == complex64) {
    dispatch_complex(
        name(), state() ? ComplexRsqrt : ComplexSqrt, inputs, out, stream());
    return;
  }
  dispatch_elementwise(
      name(), state() ? RsqrtOperation : SqrtOperation, inputs, out, stream());
}
void Subtract::eval_gpu(const std::vector<array>& inputs, array& out) {
  if (out.dtype() == complex64) {
    dispatch_complex(
        name(), ComplexSubtract, inputs, out, out.primitive().stream());
    return;
  }
  if (is_int_elementwise_dtype(out.dtype())) {
    dispatch_int_elementwise(name(), IntSubtractOperation, inputs, out);
    return;
  }
  dispatch_elementwise(
      name(), SubtractOperation, inputs, out, out.primitive().stream());
}
void SVD::eval_gpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  const array& in = inputs.at(0);
  auto& encoder =
      omarchy::get_command_encoder(outputs.at(0).primitive().stream());
  linalg_require_f32(name(), in, outputs.at(0));
  const int m = in.shape(-2);
  const int n = in.shape(-1);
  const int k = std::min(m, n);
  if (k > 1024) {
    omarchy::unsupported(std::string(name()) + " matrix size", outputs.at(0));
  }
  const uint32_t batch =
      checked_u32(linalg_batch_count(in.shape()), name(), outputs.at(0));
  const bool wide = m < n;
  const bool compute_uv = state();
  // The sweeps always run on an R x C copy with R >= C: tall inputs use
  // A itself, wide inputs use a dense transposed copy.
  Shape work_shape = in.shape();
  if (wide) {
    work_shape[work_shape.size() - 2] = n;
    work_shape[work_shape.size() - 1] = m;
  }
  array work(work_shape, in.dtype(), nullptr, {});
  work.set_data(allocate_omarchy(work.nbytes()));
  encoder.add_temporary(work);
  if (wide) {
    auto strides = in.strides();
    std::swap(strides[strides.size() - 2], strides[strides.size() - 1]);
    copy_gpu_inplace(
        in,
        work,
        // The walk shape must be the transposed (R x C) work shape. With
        // in.shape() here the kernel walks the source as (m, n) over
        // transposed strides and reads n - m rows past the input buffer;
        // those recycled-page values land in work rows >= k and made
        // every wide SVD (and pinv) silently wrong, varying run to run.
        work.shape(),
        strides,
        work.strides(),
        0,
        0,
        CopyType::GeneralGeneral,
        outputs.at(0).primitive().stream());
  } else {
    linalg_copy_dense(in, work, outputs.at(0).primitive().stream());
  }
  omarchy::ComputeParams params;
  params.matrix_m = checked_u32(wide ? n : m, name(), outputs.at(0));
  params.matrix_n = checked_u32(k, name(), outputs.at(0));
  params.matrix_k = checked_u32(k, name(), outputs.at(0));
  params.output_size = batch;
  params.flags = wide ? 1u : 0u;
  if (compute_uv) {
    auto& u = outputs.at(0);
    auto& s = outputs.at(1);
    auto& vt = outputs.at(2);
    u.set_data(allocate_omarchy(u.nbytes()));
    s.set_data(allocate_omarchy(s.nbytes()));
    vt.set_data(allocate_omarchy(vt.nbytes()));
    if (batch == 0) {
      return;
    }
    auto scratch = make_u32_scratch(batch, encoder);
    dispatch_clear_u32(scratch, 0, encoder);
    params.operation = 0u;
    std::array<omarchy::ComputeBinding, 4> sweep_bindings{
        binding(work), binding(u), binding(work), binding(scratch)};
    dispatch_linalg_batch(
        encoder,
        omarchy::ComputeKernel::LinalgSvdF32,
        sweep_bindings,
        params,
        batch);
    linalg_check_status(
        scratch,
        encoder,
        "[SVD::eval_gpu] one-sided Jacobi sweep limit (60) exceeded"
        " without convergence.",
        u);
    params.operation = 2u;
    std::array<omarchy::ComputeBinding, 4> final_bindings{
        binding(work), binding(u), binding(vt), binding(s)};
    dispatch_linalg_batch(
        encoder,
        omarchy::ComputeKernel::LinalgSvdFinalizeF32,
        final_bindings,
        params,
        batch);
  } else {
    auto& s = outputs.at(0);
    s.set_data(allocate_omarchy(s.nbytes()));
    if (batch == 0 || s.size() == 0) {
      return;
    }
    auto scratch = make_u32_scratch(batch, encoder);
    dispatch_clear_u32(scratch, 0, encoder);
    params.operation = 1u;
    std::array<omarchy::ComputeBinding, 4> bindings{
        binding(work), binding(work), binding(s), binding(scratch)};
    dispatch_linalg_batch(
        encoder, omarchy::ComputeKernel::LinalgSvdF32, bindings, params, batch);
    linalg_check_status(
        scratch,
        encoder,
        "[SVD::eval_gpu] one-sided Jacobi sweep limit (60) exceeded"
        " without convergence.",
        s);
  }
}
void Tan::eval_gpu(const std::vector<array>& inputs, array& out) {
  if (out.dtype() == complex64) {
    dispatch_complex(
        name(), ComplexTan, inputs, out, out.primitive().stream());
    return;
  }
  dispatch_elementwise(
      name(), TanOperation, inputs, out, out.primitive().stream());
}
void Tanh::eval_gpu(const std::vector<array>& inputs, array& out) {
  if (out.dtype() == complex64) {
    dispatch_complex(
        name(), ComplexTanh, inputs, out, out.primitive().stream());
    return;
  }
  dispatch_elementwise(
      name(), TanhOperation, inputs, out, out.primitive().stream());
}
void Eig::eval_gpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  const array& in = inputs.at(0);
  auto& encoder =
      omarchy::get_command_encoder(outputs.at(0).primitive().stream());
  linalg_require_f32(name(), in, outputs.at(0));
  const int n = in.shape(-1);
  if (in.shape(-2) != n) {
    omarchy::unsupported(std::string("non-square ") + name(), outputs.at(0));
  }
  if (n > 1024) {
    omarchy::unsupported(std::string(name()) + " matrix size", outputs.at(0));
  }
  const uint32_t batch =
      checked_u32(linalg_batch_count(in.shape()), name(), outputs.at(0));
  auto& values = outputs.at(0);
  values.set_data(allocate_omarchy(values.nbytes()));
  if (values.size() == 0) {
    return;
  }
  array work(in.shape(), in.dtype(), nullptr, {});
  work.set_data(allocate_omarchy(work.nbytes()));
  encoder.add_temporary(work);
  linalg_copy_dense(in, work, outputs.at(0).primitive().stream());
  const bool compute_ev = state();
  if (compute_ev) {
    auto& vectors = outputs.at(1);
    vectors.set_data(allocate_omarchy(vectors.nbytes()));
  }
  // Dense per-matrix accumulation matrix V. The complex64 vectors output
  // spans twice the floats of a dense n*n matrix, so it cannot double as
  // the accumulator; the kernel writes it once in the final interleave.
  // Values-only mode leaves it unused and binds `work` as the dummy.
  array vacc(
      Shape{static_cast<int>(compute_ev ? n * n * batch : 1)},
      float32,
      nullptr,
      {});
  vacc.set_data(allocate_omarchy(vacc.nbytes()));
  if (compute_ev) {
    encoder.add_temporary(vacc);
  }
  auto scratch = make_u32_scratch(std::max<size_t>(batch, 1u), encoder);
  dispatch_clear_u32(scratch, 0, encoder);
  omarchy::ComputeParams params;
  params.operation = compute_ev ? 1u : 0u;
  params.matrix_n = checked_u32(n, name(), values);
  params.output_size = batch;
  // Kernel binding order: 0 work H, 1 vectors output, 2 values output,
  // 3 status, 4 dense V accumulator. Values-only mode binds `work` as
  // the dummy for the unwritten slots.
  std::array<omarchy::ComputeBinding, 5> bindings{
      binding(work),
      compute_ev ? binding(outputs.at(1)) : binding(work),
      binding(values),
      binding(scratch),
      compute_ev ? binding(vacc) : binding(work)};
  dispatch_linalg_batch(
      encoder,
      linalg_g18_kernel(encoder, omarchy::ComputeKernel::LinalgEigF32),
      bindings,
      params,
      batch);
  linalg_check_status(
      scratch,
      encoder,
      "[Eig::eval_gpu] QR iteration limit (40) exceeded without"
      " convergence.",
      values);
}

void Eigh::eval_gpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  const array& in = inputs.at(0);
  auto& encoder =
      omarchy::get_command_encoder(outputs.at(0).primitive().stream());
  linalg_require_f32(name(), in, outputs.at(0));
  const int n = in.shape(-1);
  if (in.shape(-2) != n) {
    omarchy::unsupported(std::string("non-square ") + name(), outputs.at(0));
  }
  if (n > 1024) {
    omarchy::unsupported(std::string(name()) + " matrix size", outputs.at(0));
  }
  const uint32_t batch =
      checked_u32(linalg_batch_count(in.shape()), name(), outputs.at(0));
  auto [uplo, compute_ev] = state();
  const bool upper = (uplo == "U" || uplo == "upper");
  auto& values = outputs.at(0);
  values.set_data(allocate_omarchy(values.nbytes()));
  if (values.size() == 0) {
    return;
  }
  array work(in.shape(), in.dtype(), nullptr, {});
  work.set_data(allocate_omarchy(work.nbytes()));
  encoder.add_temporary(work);
  linalg_copy_dense(in, work, outputs.at(0).primitive().stream());
  if (compute_ev) {
    auto& vectors = outputs.at(1);
    vectors.set_data(allocate_omarchy(vectors.nbytes()));
  }
  auto scratch = make_u32_scratch(std::max<size_t>(batch, 1u), encoder);
  dispatch_clear_u32(scratch, 0, encoder);
  omarchy::ComputeParams params;
  params.operation = compute_ev ? 1u : 0u;
  params.matrix_n = checked_u32(n, name(), values);
  params.output_size = batch;
  params.flags = upper ? 1u : 0u;
  std::array<omarchy::ComputeBinding, 4> bindings{
      binding(work),
      compute_ev ? binding(outputs.at(1)) : binding(work),
      binding(values),
      binding(scratch)};
  dispatch_linalg_batch(
      encoder, omarchy::ComputeKernel::LinalgEighF32, bindings, params, batch);
  linalg_check_status(
      scratch,
      encoder,
      "[Eigh::eval_gpu] Jacobi sweep limit (60) exceeded without"
      " convergence.",
      values);
}

namespace fast {

bool ScaledDotProductAttention::use_fallback(
    const array& q,
    const array& k,
    const array& v,
    bool has_mask,
    bool has_arr_mask,
    bool do_causal,
    bool has_sinks,
    bool is_training,
    bool output_logsumexp,
    bool force_fused,
    Stream s) {
  if (force_fused) {
    throw std::invalid_argument(
        "[scaled_dot_product_attention] force_fused=True but no fused "
        "kernel is available in the Omarchy backend.");
  }
  // Issue 1023: on a CPU stream the fused path is unreachable (bare NYI);
  // the composed graph runs on CPU, so take it.
  if (s.device == Device::cpu) {
    return true;
  }
  (void)has_sinks;
  (void)has_mask;
  (void)is_training;
  if (!output_logsumexp) {
    return false;
  }
  // Training: the fused VJP (SdpaVjp*) serves causal maskless attention on
  // the float dtypes. The backward rebuilds S = Q K^T in float32 from the
  // same operands the forward scaled composition used, so P = exp(scale*S
  // - lse) sees identical score words on both sides. Everything else -
  // array masks, sinks, prefix-query causal (rows with zero admissible
  // keys normalize differently under the composed path) - keeps the
  // composed graph, whose autograd is the reference the fused gradients
  // are tolerance-checked against. MLX_OMARCHY_NO_FUSED_VJP=1 keeps the
  // composed graph everywhere.
  // Training routes to the fused VJP at rep=1 on the float dtypes
  // (dk fd-proven on hardware; dv verified by the fd legs); GQA
  // (rep > 1) stays composed until the reduce/matmul shortfall is
  // fixed. Masks, sinks, prefix-query causal, and grid overflow keep
  // the composed graph.
  static const bool disabled = omarchy::env_flag("MLX_OMARCHY_NO_FUSED_VJP");
  if (disabled || has_arr_mask || has_sinks) {
    return true;
  }
  auto dt = q.dtype();
  if (dt != float32 && dt != float16 && dt != bfloat16) {
    return true;
  }
  int64_t heads = q.shape(1);
  int64_t kv_heads = k.shape(1);
  if (kv_heads <= 0 || heads % kv_heads != 0) {
    return true;
  }
  if (heads != kv_heads) {
    return true;
  }
  if (do_causal && k.shape(2) < q.shape(2)) {
    return true;
  }
  int64_t bh = q.shape(0) * heads;
  if (bh > 65535 || bh * q.shape(2) > 65535) {
    return true;
  }
  return false;
}

bool ScaledDotProductAttentionVJP::use_fallback(const array& q, Stream s) {
  // rep=1 only: the fused dk is fd-proven on M2 G14X real hardware
  // (three-way with the exact doctest seeds), and the dv operand fix
  // plus the lhs materialization are in. rep>1 stays composed until
  // the GQA reduce/matmul shortfall (~0.7x) is fixed. The composed
  // path has its own known dk defect at rep=1 shapes 5x7/4x4/6x9
  // (documented in docs/compatibility.md and the may_fail fd legs) -
  // it is the fallback for rep>1 only.
  if (s.device == Device::cpu) {
    return true;
  }
  static const bool disabled = omarchy::env_flag("MLX_OMARCHY_NO_FUSED_VJP");
  if (disabled) {
    return true;
  }
  auto dt = q.dtype();
  return !(dt == float32 || dt == float16 || dt == bfloat16);
}

bool ScaledDotProductAttention::supports_bool_mask() {
  return false;
}

// Shared bytes of the coopmat prefill kernel (s_state 16 KiB + tile
// staging and round trips): the dispatch gate checks the device limit
// before selecting it.
inline constexpr size_t kGdnCoopmatSharedBytes = 24832;

// Shared bytes of the round-trip-diet variant: the base layout plus
// double-buffered chunk staging (8 KiB) and a 4-slice wave array (4 KiB),
// with the old per-step K slice removed.
inline constexpr size_t kGdnCoopmatBatchSharedBytes = 32000;

// Gated delta nets (upstream 0.32.3): the fused kernels serve bf16
// activations with f32 state at head dim 128, with Hv a multiple of Hk
// (Qwen3.5-9B: 16 key heads, 32 value heads). eval_gpu expands q and k to Hv
// heads on the device before the kernels, so a model that passes the
// un-repeated q and k reaches the fused path. Everything else - masks that
// the kernels do not take, f16/f32 activations, ragged head layouts - keeps
// the composed fallback, which is the arithmetic reference these kernels were
// equivalence-checked against.
bool GatedDeltaUpdate::use_fallback(
    const int Hk,
    const int Dk,
    const int Hv,
    const int Dv,
    const bool has_mask,
    Stream s) {
  // The mask rides into the primitive (scalar per-token validity): the
  // fused kernels apply load+skip, so a mask no longer forces the
  // composed fallback on its own.
  (void)has_mask;
  if (Dk != 128 || Dv != 128 || Hk <= 0 || Hv % Hk != 0) {
    return true;
  }
  // G18G (Apple M6): the fused forward miscomputes there
  // (gdn_g18g_composed_default): compose until the kernels match.
  if (s.device == Device::gpu && omarchy::is_available() &&
      omarchy::gdn_g18g_composed_default(
          omarchy::device(s.device.index).capabilities().device_name)) {
    return true;
  }
  return false;
}

// Gradient of the gated delta update (upstream #4565): the fused backward
// runs as two Vulkan dispatches - a state-recall scan that snapshots the
// chunk-entry states (every 16 tokens, h0 included) and the backward walk
// itself (32 lanes per Dv row, 4 state columns per lane, checkpoints
// replayed in registers). Serves bf16 activations, scalar g (bf16 or the
// f32 gates compute_g produces for prefill), f32 state, Dk=Dv=128 and equal
// head counts. Everything else - per-channel decay, 16-bit/32-bit
// activations, ragged head dims, and Hk != Hv (GQA) - keeps the composed
// fallback, which is the arithmetic reference the kernel was
// equivalence-checked against. GQA is composed by default because the forward
// primitive now exists at Hk != Hv (the backend expands q and k itself), so
// autograd reaches this kernel at GQA shapes, where the former GQA doctest
// (raw pattern() values as the decay, which compound over T) disagreed with
// the composed reference on M1 Max (Hk=4 Hv=16 T=17). MLX_OMARCHY_FUSED_VJP_GQA=1
// selects the fused backward at GQA shapes; the conditioned-input doctests
// measure it (receipt 2026-10-09-gdn-hk-neq-hv-native).
// MLX_OMARCHY_NO_FUSED_VJP=1 is the kill switch.
bool GatedDeltaUpdateVJP::use_fallback(
    const int Hk,
    const int Dk,
    const int Hv,
    const int Dv,
    Stream s) {
  if (s.device == Device::cpu) {
    return true;
  }
  static const bool disabled = omarchy::env_flag("MLX_OMARCHY_NO_FUSED_VJP");
  if (disabled) {
    return true;
  }
  if (Dk != 128 || Dv != 128 || Hk <= 0 || Hv <= 0) {
    return true;
  }
  // G18G (Apple M6): the forward's fused kernels miscompute there
  // (gdn_g18g_composed_default); the backward is the same kernel family,
  // so the part composes until they match.
  if (omarchy::is_available() &&
      omarchy::gdn_g18g_composed_default(
          omarchy::device(s.device.index).capabilities().device_name)) {
    return true;
  }
  if (Hk == Hv) {
    return false;
  }
  return !omarchy::env_flag("MLX_OMARCHY_FUSED_VJP_GQA") || Hv % Hk != 0;
}

void GatedDeltaUpdateVJP::eval_gpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  const std::string tag = name();
  auto s = stream();
  auto& encoder = omarchy::get_command_encoder(s);
  // Inputs: q, k, v, g, beta, h0, cot_o, cot_h. Outputs: dq, dk, dv, dg,
  // db, dh (the dh dtype is float32 by the fast.cpp vjp contract).
  array q = inputs.at(0);
  array k = inputs.at(1);
  array v = inputs.at(2);
  array g = inputs.at(3);
  array beta = inputs.at(4);
  array h0 = inputs.at(5);
  array cot_o = inputs.at(6);
  array cot_h = inputs.at(7);

  int B = q.shape(0);
  int T = q.shape(1);
  int Hk = q.shape(2);
  int Dk = q.shape(3);
  int Hv = v.shape(2);
  int Dv = v.shape(3);
  const uint32_t gqa = static_cast<uint32_t>(Hv / Hk);
  const uint32_t n_ckpt = static_cast<uint32_t>((T + 15) / 16);

  // The kernel body carries bf16 loads and an f32 state contract; g rides
  // bf16 (decode) or f32 (prefill keeps compute_g's float32 gates), scalar
  // per (b, t, head) only. dg keeps g's dtype (the fast.cpp vjp builds it
  // that way), so the f32 form accumulates straight into dg.
  const bool g_f32 = g.dtype() == float32;
  bool supported = Dk == 128 && Dv == 128 && Hv % Hk == 0 &&
      q.dtype() == bfloat16 && k.dtype() == bfloat16 &&
      v.dtype() == bfloat16 && cot_o.dtype() == bfloat16 &&
      beta.dtype() == bfloat16 && h0.dtype() == float32 &&
      cot_h.dtype() == float32 && g.ndim() == 3 &&
      (g.dtype() == bfloat16 || g_f32) &&
      encoder.device().compute().binding_limit() >= 15;
  if (!supported) {
    auto result = fallback_(inputs);
    settle(result);
    encoder.synchronize("gated_delta_vjp_fallback");
    for (int i = 0; i < 6; ++i) {
      outputs.at(i).copy_shared_buffer(result.at(i));
    }
    return;
  }

  // Dense temporaries for strided inputs (the GatedDeltaUpdate pattern);
  // nonzero offsets ride along because the kernel indexes from the array
  // start, not the storage start.
  {
    bool any_strided = false;
    for (const auto& x : inputs) {
      any_strided =
          any_strided || !x.flags().row_contiguous || x.offset() != 0;
    }
    if (any_strided) {
      std::vector<array> dense;
      dense.reserve(inputs.size());
      for (const auto& x : inputs) {
        if (x.flags().row_contiguous && x.offset() == 0) {
          dense.push_back(x);
        } else {
          dense.push_back(contiguous_copy_gpu(x, s));
          encoder.add_temporary(dense.back());
        }
      }
      q = dense[0];
      k = dense[1];
      v = dense[2];
      g = dense[3];
      beta = dense[4];
      h0 = dense[5];
      cot_o = dense[6];
      cot_h = dense[7];
    }
  }

  auto& dq = outputs.at(0);
  auto& dk = outputs.at(1);
  auto& dv = outputs.at(2);
  auto& dg = outputs.at(3);
  auto& db = outputs.at(4);
  auto& dh = outputs.at(5);
  dq.set_data(allocate_omarchy(dq.nbytes()));
  dk.set_data(allocate_omarchy(dk.nbytes()));
  dv.set_data(allocate_omarchy(dv.nbytes()));
  dg.set_data(allocate_omarchy(dg.nbytes()));
  db.set_data(allocate_omarchy(db.nbytes()));
  dh.set_data(allocate_omarchy(dh.nbytes()));

  // The kernel accumulates dq/dk/db (and dg under bf16 gates) through
  // compare-exchange float adds, so those stage in float32 and cast once.
  // dv is written exactly once per element (bf16 store); dh is float32.
  auto stage_f32 = [&](const array& like) {
    array acc(like.shape(), float32, nullptr, {});
    acc.set_data(allocate_omarchy(acc.nbytes()));
    encoder.add_temporary(acc);
    return acc;
  };
  array dq_acc = stage_f32(dq);
  array dk_acc = stage_f32(dk);
  array db_acc = stage_f32(db);
  array dg_acc = g_f32 ? dg : stage_f32(dg);
  // Fresh allocations hold undefined bytes: the accumulators must start
  // at zero before the first compare-exchange add lands.
  encoder.fill_buffer(binding(dq_acc).buffer, 0u, dq_acc.nbytes(), 0);
  encoder.fill_buffer(binding(dk_acc).buffer, 0u, dk_acc.nbytes(), 0);
  encoder.fill_buffer(binding(db_acc).buffer, 0u, db_acc.nbytes(), 0);
  if (!g_f32) {
    encoder.fill_buffer(binding(dg_acc).buffer, 0u, dg_acc.nbytes(), 0);
  }

  // State recall: [B, Hv, n_ckpt, Dv, Dk] float32, written fully by the
  // save pass (slot t/16 at every t % 16 == 0, including h0 at slot 0).
  array state_cache(Shape{B, Hv, static_cast<int>(n_ckpt), Dv, Dk}, float32, nullptr, {});
  state_cache.set_data(allocate_omarchy(state_cache.nbytes()));
  encoder.add_temporary(state_cache);

  // Save pass: one 128-thread workgroup per (head, 32-row block, batch).
  {
    omarchy::ComputeParams params;
    params.count = checked_u32(Dv, tag, dq);
    params.matrix_m = checked_u32(Dk, tag, dq);
    params.matrix_n = checked_u32(Dv, tag, dq);
    params.matrix_k = checked_u32(Hv, tag, dq);
    params.dims = checked_u32(T, tag, dq);
    params.lhs_offset = checked_item_offset(q, q.size(), tag, dq);
    params.rhs_offset = checked_item_offset(k, k.size(), tag, dq);
    params.aux_size = checked_item_offset(v, v.size(), tag, dq);
    params.aux_offset = checked_item_offset(beta, beta.size(), tag, dq);
    params.output_offset = checked_item_offset(
        state_cache, state_cache.size(), tag, dq);
    params.shape[0] = checked_item_offset(g, g.size(), tag, dq);
    params.in_strides[0] = n_ckpt;
    params.out_strides[1] = gqa;
    params.flags = g_f32 ? 1u : 0u;
    std::array<omarchy::ComputeBinding, 8> bindings{
        binding(q),            // 0 QBuf
        binding(k),            // 1 KBuf
        binding(v),            // 2 VBuf
        binding(g),            // 3 GBuf (bf16 view)
        binding(beta),         // 4 BBuf
        binding(h0),           // 5 H0Buf
        binding(state_cache),  // 6 Cache
        binding(g)};           // 7 GBufF (f32 view; placeholder when bf16)
    encoder.dispatch_compute(
        omarchy::ComputeKernel::GdnVjpSaveBF16,
        bindings,
        params,
        static_cast<uint32_t>(Hv),
        static_cast<uint32_t>(Dv / 32),
        static_cast<uint32_t>(B));
  }

  // Backward pass: one 128-thread workgroup per (32-row block, b*Hv+head).
  {
    omarchy::ComputeParams params;
    params.count = checked_u32(Dv, tag, dq);
    params.matrix_m = checked_u32(Dk, tag, dq);
    params.matrix_n = checked_u32(Dv, tag, dq);
    params.matrix_k = checked_u32(Hv, tag, dq);
    params.dims = checked_u32(T, tag, dq);
    params.lhs_offset = checked_item_offset(q, q.size(), tag, dq);
    params.rhs_offset = checked_item_offset(k, k.size(), tag, dq);
    params.aux_size = checked_item_offset(v, v.size(), tag, dq);
    params.aux_offset = checked_item_offset(beta, beta.size(), tag, dq);
    params.output_offset = checked_item_offset(cot_o, cot_o.size(), tag, dq);
    params.shape[0] = checked_item_offset(g, g.size(), tag, dq);
    params.shape[1] = checked_item_offset(
        state_cache, state_cache.size(), tag, dq);
    params.shape[2] = checked_item_offset(cot_h, cot_h.size(), tag, dq);
    params.shape[3] = checked_item_offset(dq_acc, dq_acc.size(), tag, dq);
    params.in_strides[0] = checked_item_offset(dk_acc, dk_acc.size(), tag, dq);
    params.in_strides[1] = checked_item_offset(dv, dv.size(), tag, dq);
    params.in_strides[2] = checked_item_offset(dg_acc, dg_acc.size(), tag, dq);
    params.in_strides[3] = checked_item_offset(db_acc, db_acc.size(), tag, dq);
    params.out_strides[0] = checked_item_offset(dh, dh.size(), tag, dq);
    params.out_strides[1] = gqa;
    params.out_strides[2] = n_ckpt;
    params.flags = g_f32 ? 1u : 0u;
    std::array<omarchy::ComputeBinding, 15> bindings{
        binding(q),            // 0 QBuf
        binding(k),            // 1 KBuf
        binding(v),            // 2 VBuf
        binding(g),            // 3 GBuf (bf16 view)
        binding(beta),         // 4 BBuf
        binding(cot_o),        // 5 CotO
        binding(cot_h),        // 6 CotH
        binding(state_cache),  // 7 Cache
        binding(dq_acc),       // 8 DqAcc (uint view)
        binding(dk_acc),       // 9 DkAcc
        binding(dv),           // 10 DvOut (bf16)
        binding(dg_acc),       // 11 DgAcc
        binding(db_acc),       // 12 DbAcc
        binding(dh),           // 13 DhOut (f32)
        binding(g)};           // 14 GBufF (f32 view; placeholder when bf16)
    // gated_delta_vjp.comp reads the (b, head) pair from
    // gl_WorkGroupID.z with no stride loop, so a z extent above the
    // 65535 clamp would silently drop the tail. No current GDN training
    // shape reaches B*Hv = 65536; refuse by name if one ever does.
    if (static_cast<uint64_t>(B) * Hv > omarchy::kMaxComputeGroupCountX) {
      omarchy::unsupported(
          tag + " with batch*heads above " +
              std::to_string(omarchy::kMaxComputeGroupCountX),
          dq);
    }
    encoder.dispatch_compute(
        omarchy::ComputeKernel::GdnVjpBF16,
        bindings,
        params,
        1u,
        static_cast<uint32_t>(Dv / 4),
        checked_u32(static_cast<size_t>(B) * Hv, tag, dq));
  }

  // Single cast pass per staged accumulator (Vector copies, contiguous
  // both sides). dg is skipped when the gates are f32: it accumulated
  // directly in the output.
  copy_gpu(dq_acc, dq, CopyType::Vector, s);
  copy_gpu(dk_acc, dk, CopyType::Vector, s);
  copy_gpu(db_acc, db, CopyType::Vector, s);
  if (!g_f32) {
    copy_gpu(dg_acc, dg, CopyType::Vector, s);
  }
}

void GatedDeltaUpdate::eval_gpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  const std::string tag = name();
  auto s = stream();
  auto& encoder = omarchy::get_command_encoder(s);
  // Shallow copies (shared buffers): rebound to dense temporaries below
  // when a fused-path input arrives strided.
  array q = inputs.at(0);
  array k = inputs.at(1);
  array v = inputs.at(2);
  // Raw-gates mode: (q, k, v, a, b, A_log, dt_bias, state[, mask]); the
  // gate chain is computed in the decode kernel's prologue.
  // Precomputed-gates mode: (q, k, v, g, beta, state[, mask]).
  const bool raw_gates_mode = raw_gates();
  // Placeholder-initialized (never dereferenced in the unused mode).
  array a_in = array(false);
  array b_in = array(false);
  array A_log = array(false);
  array dt_bias = array(false);
  array g = array(false);
  array beta = array(false);
  array h0 = array(false);
  std::optional<array> mask_storage;
  const array* mask = nullptr;
  bool has_mask = false;
  if (raw_gates_mode) {
    a_in = inputs.at(3);
    b_in = inputs.at(4);
    A_log = inputs.at(5);
    dt_bias = inputs.at(6);
    h0 = inputs.at(7);
    has_mask = inputs.size() > 8;
    if (has_mask) {
      mask_storage = inputs.at(8);
    }
  } else {
    g = inputs.at(3);
    beta = inputs.at(4);
    h0 = inputs.at(5);
    has_mask = inputs.size() > 6;
    if (has_mask) {
      mask_storage = inputs.at(6);
    }
  }
  mask = has_mask ? &*mask_storage : nullptr;

  int B = q.shape(0);
  int T = q.shape(1);
  int Hk = q.shape(2);
  int Dk = q.shape(3);
  int Hv = v.shape(2);
  int Dv = v.shape(3);

  // Batched decode (T == 1, no padding mask) runs the fused decode kernel
  // over B * Hv heads; every per-sequence input is [B, 1, Hv, .]. Masked
  // batches and B > 1 prefill keep the composed fallback.
  // MLX_OMARCHY_GDN_DECODE_BATCH=0 restores the B == 1 gate.
  static const bool gdn_decode_batch =
      decode_path_override("MLX_OMARCHY_GDN_DECODE_BATCH") != 0;
  bool fused_ready =
      (B == 1 || (gdn_decode_batch && T == 1 && !has_mask)) && Hk > 0 &&
      Hv % Hk == 0 &&
      Dk == 128 && Dv == 128 &&
      q.dtype() == bfloat16 && k.dtype() == bfloat16 &&
      v.dtype() == bfloat16 &&
      ((h0.dtype() == float32 && outputs.at(1).dtype() == float32) ||
       (h0.dtype() == bfloat16 && outputs.at(1).dtype() == bfloat16)) &&
      outputs.at(0).dtype() == bfloat16;
  if (raw_gates_mode) {
    // Raw-gates contract: a/b/dt_bias bf16 (the Qwen3.8 checkpoint);
    // A_log bf16 or f32 (the Qwen3.5-9B conversion stores it f32 - the
    // eager chain's astype(f32) makes the f32 word the exact same value
    // the kernel reads); decode only (the fast.cpp caller routes
    // T > 1 to the precomputed-gates scan).
    fused_ready = fused_ready && T == 1 && a_in.dtype() == bfloat16 &&
        b_in.dtype() == bfloat16 &&
        (A_log.dtype() == bfloat16 || A_log.dtype() == float32) &&
        dt_bias.dtype() == bfloat16;
  } else {
    fused_ready = fused_ready && beta.dtype() == bfloat16;
  }
  bool decode_shape = fused_ready && T == 1 &&
      (raw_gates_mode || g.dtype() == bfloat16);
  // compute_g produces float32 gates (exp of f32), so the fused path
  // takes g in f32 or bf16; the shader selects by flag bit2. Raw-gates
  // mode carries no precomputed g.
  if (!raw_gates_mode) {
    bool g_ok = g.dtype() == bfloat16 || g.dtype() == float32;
    fused_ready = fused_ready && g_ok;
  }
  // Prefill scan: same contract as the decode kernel extended over the
  // token axis (one workgroup per head, sequential scan; state rides hf).
  // g is [B,T,H] (scalar decay) or [B,T,H,Dk] (per-channel decay; the
  // kernel takes a push-constant flag).
  bool prefill_shape = !raw_gates_mode && fused_ready && T > 1 &&
      (g.ndim() == 3 || g.ndim() == 4) &&
      outputs.at(0).shape() == v.shape();
  if (decode_shape || prefill_shape) {
    // Strided inputs (in-model callers pass v sliced from a fused qkv
    // projection) are materialized below into dense temporaries recorded
    // on the encoder - a plain device copy, no host sync. Requiring
    // row_contiguous here instead silently routed every in-model call to
    // the per-token composed fallback plus a full encoder synchronize.
  } else {
    fused_ready = false;
  }
  if (!fused_ready) {
    if (omarchy::env_str("GDN_FALLBACK_DEBUG") != nullptr) {
      std::fprintf(
          stderr,
          "GDN-FALLBACK T=%d q=%d/%d k=%d v=%d beta=%d h0=%d "
          "gsize=%d out=%d rc=%d/%d/%d/%d/%d/%d/%d outshape_eq=%d\n",
          T,
          int(q.dtype().size()),
          Dk,
          int(k.dtype().size()),
          int(v.dtype().size()),
          int(beta.dtype().size()),
          int(h0.dtype().size()),
          int(g.ndim()),
          int(outputs.at(0).dtype().size()),
          int(q.flags().row_contiguous),
          int(k.flags().row_contiguous),
          int(v.flags().row_contiguous),
          int(g.flags().row_contiguous),
          int(beta.flags().row_contiguous),
          int(h0.flags().row_contiguous),
          int(has_mask ? mask->flags().row_contiguous : 1),
          int(outputs.at(0).shape() == q.shape()));
    }
    auto result = fallback_(inputs);
    // Record-only settle: fallback nodes join the open batch, and the
    // synchronize below submits and orders the buffer handoff (the RoPE
    // fallback pattern).
    settle(result);
    encoder.synchronize("gated_delta_fallback");
    outputs.at(0).copy_shared_buffer(result.at(0));
    outputs.at(1).copy_shared_buffer(result.at(1));
    return;
  }

  array& out = outputs.at(0);
  array& hf = outputs.at(1);

  // Materialize any strided fused-path input into a same-shape dense
  // temporary (device copy recorded on this encoder, kept alive via
  // add_temporary) and rebind the handles above.
  if (fused_ready) {
    bool any_strided = false;
    for (const auto& x : inputs) {
      // Non-row-contiguous inputs need a dense copy; so does any input
      // with a nonzero storage offset - the strided T-slice views mlx-lm
      // feeds the T=1 decode shape are still flagged row_contiguous, and
      // the decode kernel reads garbage (NaN state) for offset != 0.
      any_strided =
          any_strided || !x.flags().row_contiguous || x.offset() != 0;
    }
    if (any_strided) {
      std::vector<array> dense;
      dense.reserve(inputs.size());
      for (const auto& x : inputs) {
        if (x.flags().row_contiguous) {
          dense.push_back(x);
        } else {
          dense.push_back(contiguous_copy_gpu(x, s));
          encoder.add_temporary(dense.back());
        }
      }
      q = dense[0];
      k = dense[1];
      v = dense[2];
      if (raw_gates_mode) {
        a_in = dense[3];
        b_in = dense[4];
        A_log = dense[5];
        dt_bias = dense[6];
        h0 = dense[7];
        if (has_mask) {
          mask_storage = dense[8];
        }
      } else {
        g = dense[3];
        beta = dense[4];
        h0 = dense[5];
        if (has_mask) {
          mask_storage = dense[6];
        }
      }
    }
  }

  // Expand q and k from Hk to Hv key heads on the device so every kernel
  // below sees equal head counts. Value head j reads key head j / rep, the
  // order of mx.repeat on the head axis (the upstream fallback and the
  // mlx-lm repeat patch). q and k are dense here (any strided input was
  // copied above); the copy adds each array's own buffer offset.
  // Native GQA decode: the composed-order tiled decode kernel (the f32
  // A_log raw route, Qwen3.5-9B) reads key head j / (Hv / Hk) itself, so
  // q and k keep their Hk heads and the two expansion copies per linear
  // layer per token are not recorded. Every other route expands here.
  // MLX_OMARCHY_GDN_GQA_DECODE=0 restores the expansion.
  static const bool gdn_gqa_decode =
      decode_path_override("MLX_OMARCHY_GDN_GQA_DECODE") != 0;
  // MLX_OMARCHY_GDN_PF=0 restores the scalar untiled kernel (read live, so a test can flip it between routes); the untiled prefetch
  // kernel needs the state offsets to be multiples of 4 (checked again at dispatch).
  const bool gdn_pf_env =
      decode_path_override("MLX_OMARCHY_GDN_PF") != 0;
  const bool f32_gqa_route = decode_shape && raw_gates_mode && Hk != Hv && A_log.dtype() == float32;
  // The f32-A_log route (Qwen3.5-9B) with Hk != Hv: the untiled prefetch kernel with native GQA
  // (GatedDeltaDecodeBF16PfComposedGqa) is the default on the parts where it was measured bit-equal to the
  // tiled one and faster (gdn_pf_gqa_default_part: G14C, G13C and G16S), unless MLX_OMARCHY_GDN_DECODE_TILE is set
  // (1 keeps the tiled kernel, 0 the untiled one with the expansion), MLX_OMARCHY_GDN_PF_GQA=0, MLX_OMARCHY_GDN_PF=0
  // or MLX_OMARCHY_GDN_GQA_DECODE=0. MLX_OMARCHY_GDN_PF_GQA=1 (read live) also turns it on where the tile is
  // off (the tiled route has its own native GQA, gqa_native). q and k keep their Hk heads, so the two expansion
  // copies per linear layer per token are not recorded. It needs the prefetch kernel's alignment (the h0 and
  // hf offsets multiples of 4); outside that the route keeps the previous default. Models with a bf16 A_log
  // (the Qwen3.8 family) never take it: their route is gqa_bf16a below.
  const bool tile_on = gdn_decode_tile_enabled(encoder);
  const char* pf_gqa_env = omarchy::env_str("MLX_OMARCHY_GDN_PF_GQA");
  const bool pf_gqa_off = pf_gqa_env != nullptr && pf_gqa_env[0] == '0' && pf_gqa_env[1] == '\0';
  const bool pf_gqa_opt_in = pf_gqa_env != nullptr && pf_gqa_env[0] == '1' && !tile_on;
  const bool pf_gqa_default = !pf_gqa_off && gdn_gqa_decode &&
      decode_path_override("MLX_OMARCHY_GDN_DECODE_TILE") < 0 &&
      omarchy::gdn_pf_gqa_default_part(encoder.device().capabilities().device_name);
  const bool pf_gqa = f32_gqa_route && gdn_gqa_decode && gdn_pf_env && (pf_gqa_opt_in || pf_gqa_default) &&
      (checked_item_offset(h0, h0.size(), tag, out) % 4u) == 0u &&
      (checked_item_offset(hf, hf.size(), tag, out) % 4u) == 0u;
  const bool gqa_native = gdn_gqa_decode && f32_gqa_route && tile_on && !pf_gqa;
  // MLX_OMARCHY_GDN_GQA_BF16A=1 (read live, default off): the same native GQA
  // decode for bf16-A_log models (the Qwen3.8 family), through
  // GatedDeltaDecodeBF16Gqa, the default-order kernel with the key-head index
  // of the composed one. q and k keep their Hk heads, so the two expansion
  // copies per linear layer per token are not recorded.
  const char* gqa_bf16a_env = omarchy::env_str("MLX_OMARCHY_GDN_GQA_BF16A");
  const bool gqa_bf16a = gqa_bf16a_env != nullptr && gqa_bf16a_env[0] == '1' &&
      decode_shape && raw_gates_mode && Hk != Hv && A_log.dtype() == bfloat16 &&
      gdn_decode_tile_enabled(encoder);
  // bf16 A_log: the untiled prefetch kernel is the default on the (part, head ratio) pairs of
  // gdn_bf16a_untiled_default (G13C at Hv == 2 * Hk or 3 * Hk, G14C at Hv == 3 * Hk or Hv == Hk), unless
  // MLX_OMARCHY_GDN_DECODE_TILE is set (1 keeps the tiled kernel), MLX_OMARCHY_GDN_PF=0
  // or MLX_OMARCHY_GDN_GQA_BF16A=1 (the tiled native-GQA opt-in). The expansion copies run as on the tiled route
  // (equal head counts need none).
  const bool bf16a_untiled_default = decode_shape && raw_gates_mode &&
      A_log.dtype() == bfloat16 && !gqa_bf16a && decode_path_override("MLX_OMARCHY_GDN_DECODE_TILE") < 0 &&
      omarchy::gdn_bf16a_untiled_default(encoder.device().capabilities().device_name, Hk, Hv);
  // Read before the q and k expansion below, which sets Hk to Hv: the wide default is keyed on the model's own head counts.
  const bool wide_default = bf16a_untiled_default &&
      omarchy::gdn_pf_wide_default(encoder.device().capabilities().device_name, Hk, Hv);
  if (fused_ready && Hk != Hv && !gqa_native && !gqa_bf16a && !pf_gqa) {
    const int rep = Hv / Hk;
    auto expand = [&](const array& x) {
      array wide(Shape{B, T, Hv, Dk}, x.dtype(), nullptr, {});
      wide.set_data(allocate_omarchy(wide.nbytes()));
      copy_gpu_inplace(
          x,
          wide,
          Shape{B * T, Hk, rep, Dk},
          Strides{static_cast<int64_t>(Hk) * Dk, Dk, 0, 1},
          Strides{static_cast<int64_t>(Hv) * Dk, static_cast<int64_t>(rep) * Dk, Dk, 1},
          /*i_offset=*/0,
          /*o_offset=*/0,
          CopyType::General,
          s);
      encoder.add_temporary(wide);
      return wide;
    };
    q = expand(q);
    k = expand(k);
    Hk = Hv;
  }

  // Decode kernel and prefill scan: LANES=4 threads per Dv row, 128-thread
  // workgroups over 32 rows, so a head takes Dv / 32 = 4 workgroups
  // (shader constants).
  constexpr uint32_t kGdnWorkgroupsPerHead = 4;
  // Decode (T=1): the single-token kernel over B * Hv heads.
  if (decode_shape) {
    out.set_data(allocate_omarchy(out.nbytes()));
    hf.set_data(allocate_omarchy(hf.nbytes()));
    omarchy::ComputeParams params;
    params.count = Dv;
    params.lhs_size = checked_u32(q.data_size(), tag, out);
    params.rhs_size = checked_u32(h0.data_size(), tag, out);
    params.output_size = checked_u32(hf.data_size(), tag, out);
    params.matrix_m = checked_u32(Dk, tag, out);
    params.matrix_n = checked_u32(Dv, tag, out);
    params.matrix_k = checked_u32(B * Hv, tag, out);
    params.lhs_offset = checked_item_offset(q, q.size(), tag, out);
    params.rhs_offset = checked_item_offset(k, k.size(), tag, out);
    params.aux_size = checked_item_offset(v, v.size(), tag, out);
    params.output_offset = checked_item_offset(out, out.size(), tag, out);
    params.shape[1] = checked_item_offset(h0, h0.size(), tag, out);
    params.shape[2] = checked_item_offset(hf, hf.size(), tag, out);
    params.dims = static_cast<uint32_t>(T);
    // A_log and dt_bias are per model head: the shader reads head % Hv.
    params.in_strides[2] = checked_u32(Hv, tag, out);
    // Native GQA: q and k carry Hk heads; the composed-order tiled shader
    // maps value head j to key head j / (Hv / Hk). 0 means equal head counts.
    params.in_strides[3] =
        (gqa_native || gqa_bf16a || pf_gqa) ? checked_u32(Hk, tag, out) : 0u;
    std::array<omarchy::ComputeBinding, 10> bindings{
        binding(q),    // 0 QBuf
        binding(k),    // 1 KBuf
        binding(v),    // 2 VBuf
        binding(q),    // 3 GBuf/ABuf - overridden below (g | a)
        binding(k),    // 4 BBuf - overridden below (beta | b)
        binding(h0),   // 5 SIn
        binding(out),  // 6 YBuf
        binding(hf),   // 7 SOut
        binding(q),    // 8 ALogBuf - overridden in raw-gates mode
        binding(k)};   // 9 DtBuf - overridden in raw-gates mode
    if (raw_gates_mode) {
      // Shader slots: 3 = a, 4 = b, 5 = state in, 6 = out, 7 = state out,
      // 8 = A_log, 9 = dt_bias. A_log/dt_bias item offsets ride
      // in_strides[0..1]; flag bit 8 selects the raw-gates prologue.
      params.aux_offset = checked_item_offset(b_in, b_in.size(), tag, out);
      params.shape[0] = checked_item_offset(a_in, a_in.size(), tag, out);
      // A_log f32 rides flag bit 9; the shader indexes u16 words, so the
      // item offset doubles for an f32 A_log.
      params.in_strides[0] = checked_item_offset(A_log, A_log.size(), tag, out);
      if (A_log.dtype() == float32) {
        params.in_strides[0] *= 2u;
        params.flags |= 512u;
      }
      params.in_strides[1] =
          checked_item_offset(dt_bias, dt_bias.size(), tag, out);
      params.flags |= 8u;
      bindings[3] = binding(a_in);
      bindings[4] = binding(b_in);
      bindings[8] = binding(A_log);
      bindings[9] = binding(dt_bias);
    } else {
      params.aux_offset = checked_item_offset(beta, beta.size(), tag, out);
      params.shape[0] = checked_item_offset(g, g.size(), tag, out);
      bindings[3] = binding(g);
      bindings[4] = binding(beta);
    }
    // Vec4 prefetching walks for the untiled (legacy G13 part) kernel:
    // bit-exact, +3.4% decode on the 13-inch M1. MLX_OMARCHY_GDN_PF=0 restores
    // the scalar kernel.
    const bool gdn_pf = gdn_pf_env && (params.shape[1] % 4u) == 0u &&
        (params.shape[2] % 4u) == 0u;
    // 32 Dv rows per workgroup (shader ROWS), Dv / 32 workgroups per head;
    // the legacy per-row variant runs one workgroup per head. The bf16 A_log
    // default (bf16a_untiled_default) takes the untiled prefetch kernel only
    // when the prefetch alignment holds, so it never lands on the scalar kernel.
    bool decode_tile = tile_on && !pf_gqa && !(bf16a_untiled_default && gdn_pf);
    // Flag bit 9 (A_log f32) takes the composed-order specializations; the
    // default kernels stay the v0.7.26 binaries for every other model.
    const bool composed = (params.flags & 512u) != 0u;
    // The untiled prefetch kernel with thirty-two state words in flight per round trip (default order only, Dk a multiple of 32).
    // MLX_OMARCHY_GDN_PF_WIDE (read live): 1 selects it, any other set value selects the plain prefetch kernel; unset, it is the
    // default on the (part, head ratio) pairs of gdn_pf_wide_default (equal head counts on G14C and G13C). Other shapes keep the plain kernel.
    const char* pf_wide_env = omarchy::env_str("MLX_OMARCHY_GDN_PF_WIDE");
    const bool pf_wide_want = pf_wide_env != nullptr ? (pf_wide_env[0] == '1' && pf_wide_env[1] == '\0')
                                                      : wide_default;
    const bool pf_wide = pf_wide_want && !composed && gdn_pf && (params.matrix_m % 32u) == 0u;
    // The bf16 recurrent state swaps the variant inside the selected route:
    // every route keeps its own head indexing, binding order and prefetch
    // shape, so the f32-A_log native GQA mapping and the tile / prefetch /
    // untiled opt-outs keep working with a bf16 state.
    const omarchy::ComputeKernel base = decode_tile
        ? (composed ? omarchy::ComputeKernel::GatedDeltaDecodeBF16Composed
                    : gqa_bf16a ? omarchy::ComputeKernel::GatedDeltaDecodeBF16Gqa
                                : omarchy::ComputeKernel::GatedDeltaDecodeBF16)
        : gdn_pf
        ? (composed ? (pf_gqa ? omarchy::ComputeKernel::GatedDeltaDecodeBF16PfComposedGqa
                              : omarchy::ComputeKernel::GatedDeltaDecodeBF16PfComposed)
                    : pf_wide ? omarchy::ComputeKernel::GatedDeltaDecodeBF16PfWide
                              : omarchy::ComputeKernel::GatedDeltaDecodeBF16Pf)
        : (composed ? omarchy::ComputeKernel::GatedDeltaDecodeBF16UntiledComposed
                    : omarchy::ComputeKernel::GatedDeltaDecodeBF16Untiled);
    omarchy::ComputeKernel kernel = base;
    if (h0.dtype() == bfloat16) {
      switch (base) {
        case omarchy::ComputeKernel::GatedDeltaDecodeBF16:
          kernel = omarchy::ComputeKernel::GatedDeltaDecodeStateBF16;
          break;
        case omarchy::ComputeKernel::GatedDeltaDecodeBF16Gqa:
          kernel = omarchy::ComputeKernel::GatedDeltaDecodeGqaStateBF16;
          break;
        case omarchy::ComputeKernel::GatedDeltaDecodeBF16Composed:
          kernel = omarchy::ComputeKernel::GatedDeltaDecodeComposedStateBF16;
          break;
        case omarchy::ComputeKernel::GatedDeltaDecodeBF16Untiled:
          kernel = omarchy::ComputeKernel::GatedDeltaDecodeUntiledStateBF16;
          break;
        case omarchy::ComputeKernel::GatedDeltaDecodeBF16UntiledComposed:
          kernel = omarchy::ComputeKernel::GatedDeltaDecodeUntiledComposedStateBF16;
          break;
        case omarchy::ComputeKernel::GatedDeltaDecodeBF16Pf:
          kernel = omarchy::ComputeKernel::GatedDeltaDecodePfStateBF16;
          break;
        case omarchy::ComputeKernel::GatedDeltaDecodeBF16PfWide:
          kernel = omarchy::ComputeKernel::GatedDeltaDecodePfWideStateBF16;
          break;
        case omarchy::ComputeKernel::GatedDeltaDecodeBF16PfComposed:
          kernel = omarchy::ComputeKernel::GatedDeltaDecodePfComposedStateBF16;
          break;
        case omarchy::ComputeKernel::GatedDeltaDecodeBF16PfComposedGqa:
          kernel = omarchy::ComputeKernel::GatedDeltaDecodePfComposedGqaStateBF16;
          break;
        default:
          break;
      }
    }
    uint32_t gdn_grid_y = decode_tile ? static_cast<uint32_t>(Dv / 32) : 1u;
    const char* gdn_dec_coal_env =
        omarchy::env_str("MLX_OMARCHY_GDN_DECODE_COALESCED");
    const bool gdn_dec_coal_set =
        gdn_dec_coal_env != nullptr && gdn_dec_coal_env[0] != '\0';
    const bool gdn_dec_coal_on = gdn_dec_coal_set
        ? (std::strcmp(gdn_dec_coal_env, "0") != 0)
        : (pf_gqa &&
           decode_path_override("MLX_OMARCHY_GDN_DECODE_TILE") < 0 &&
           !pf_gqa_off &&
           omarchy::gdn_decode_coalesced_default(
               encoder.device().capabilities().device_name, Hk, Hv));
    const bool gdn_dec_coal_gates_ok =
        raw_gates_mode || (g.dtype() == bfloat16 && beta.dtype() == bfloat16);
    if (gdn_dec_coal_on && gdn_dec_coal_gates_ok && h0.dtype() == float32 &&
        Dk == 128 && Dv == 128 && (params.shape[1] % 4u) == 0u &&
        (params.shape[2] % 4u) == 0u) {
      const auto& gdn_caps = encoder.device().capabilities();
      constexpr VkSubgroupFeatureFlags kGdnSgFeatures =
          VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;
      if ((gdn_caps.subgroup_size == 32u ||
           gdn_caps.subgroup_size_32_admitted_max_wg >= 1024u) &&
          (gdn_caps.subgroup_operations & kGdnSgFeatures) == kGdnSgFeatures &&
          gdn_caps.max_compute_work_group_invocations >= 1024u &&
          gdn_caps.max_compute_work_group_size[0] >= 1024u) {
        kernel = omarchy::ComputeKernel::GatedDeltaDecodeBF16Sg32;
        gdn_grid_y = 1u;
      }
    }
    encoder.dispatch_compute(
        kernel,
        bindings,
        params,
        static_cast<uint32_t>(B * Hv),
        gdn_grid_y,
        1);
    return;
  }

  out.set_data(allocate_omarchy(out.nbytes()));
  hf.set_data(allocate_omarchy(hf.nbytes()));

  // Single-pass chunked cooperative-matrix scan (Metal
  // gated_delta_fused_chunk shape at C=8): 128-thread workgroups over
  // (head, Dv/32 slice), four simdgroups each holding an 8-row state
  // slice as sixteen 8x8 f32 coopmat tiles, so the state never reaches
  // scratch. Gated to the square bf16 maskless scalar-g shape on coopmat
  // devices with T >= kGdnCoopmatMinTokens: the chunk walk has fixed
  // per-chunk cost that loses to the scan on short prefills (ttft
  // prompts are ~12 tokens; 512-token prefill wins ~2.8x). Metal makes
  // the same trade with its GATED_DELTA_THRESH default. Everything else
  // keeps the two-pass scan below. The kill switch (and A/B lever) is
  // MLX_OMARCHY_NO_COOPMAT_GDN=1.
  constexpr uint32_t kGdnCoopmatMinTokens = 64;
  static const bool coopmat_gdn_disabled =
      omarchy::env_flag("MLX_OMARCHY_NO_COOPMAT_GDN");
  // Round-trip-diet batch variant of the coopmat GDN prefill kernel
  // (default ON; MLX_OMARCHY_GDN_BATCH=0 is the kill switch back to the
  // deployed kernel): restructures staging/barriers only; per-element
  // arithmetic is identical, so kernel_bits hashes must not move.
  static const bool gdn_batch_env =
      omarchy::env_str("MLX_OMARCHY_GDN_BATCH") == nullptr ||
      omarchy::env_flag("MLX_OMARCHY_GDN_BATCH");
  // kkt/qkt hoist (GdnPrefill2, receipts/2026-10-05-gdn-prefill): pass A
  // computes the state-independent K.K^T / Q.K^T tiles for every chunk in
  // parallel (bit-identical loop-1 sequence); pass B runs the recurrence
  // off the f32 tiles on the state-wave body. DEFAULT ON for T >= 512 (M2
  // pf1145 e2e +1.84%, 5/5 disjoint pairs; kernel-only -12.3%/-13.7% on
  // G13G and -13.6%/-15.2% on G14C at T=512/1024; digests equal at every
  // depth; captured-operand doctests bit-identical incl. a non-zero
  // initial state; the 13-inch M1 pins exact). Kill switch MLX_OMARCHY_GDN_HOIST=0
  // restores the shipped single-dispatch route exactly.
  static const bool gdn_hoist_env =
      omarchy::env_str("MLX_OMARCHY_GDN_HOIST") == nullptr ||
      omarchy::env_flag("MLX_OMARCHY_GDN_HOIST");
  const auto& gdn_caps = encoder.device().capabilities();
  // macOS-shape per-token recurrence (GdnRecur32): one 32-lane subgroup
  // per (hv, dv) row, Dk/32 = 4 f32 state elements per lane in registers,
  // plain sequential token loop - the Metal gated_delta_step shape. Read
  // per call (not a static): the correctness battery toggles this env per
  // test case in-process. DEFAULT (env unset): mode 2 for a MASKED prefill
  // on every G13 part (the padded rows of a batched prefill; G13C measured: a
  // masked row on the two-pass snapshot scan made a padded batch 1.63x of
  // sequential, recur32 makes it 1.02x), and mode 0 everywhere else,
  // including a maskless prefill on G13G. MLX_OMARCHY_GDN_RECUR32 selects
  // (the 1 and 2 modes cover masked rows too):
  //   0 (or 0/off/false/no): off - the exact scan (T<64) and chunked
  //     coopmat/hoist routes.
  //   1 (or 1/on/true/yes): T >= 64 - the chunked coopmat kernel's
  //     territory (measured on a 13-inch M1, G13G: 4.08 vs 6.87 ms/call at T=512).
  //   2: T >= 2 - every prefill shape the contract allows, the TTFT
  //     lever for short prompts (the exact 4-lane scan costs 58-94
  //     us/token there; T=11 is 748 us per call, 18 calls in a pf).
  // Why maskless G13G is mode 0: mode 2 there ran pf512 +3.2 % faster but
  // changed the greedy tokens of Qwen3.5-9B against macOS (output digest
  // 83043aa001f15d1b with mode 2, 80274aa790426468 with mode 0, which is
  // also the macOS digest and the G13C default; H392, 2026-10-09). Token
  // parity with macOS ranks above 3.2 % prefill, so mode 2 is opt-in. Its
  // outputs are NOT bit-identical to the scan (subgroup reduction trees), so
  // the env is the A/B lever and the fp64 tolerance test is the numerics
  // gate. T=1 stays on the decode kernel (decode_shape returns above).
  const char* recur32_env = omarchy::env_str("MLX_OMARCHY_GDN_RECUR32");
  const int gdn_recur32_default = omarchy::gdn_recur32_default_mode(
      gdn_caps.device_name,
      has_mask,
      omarchy::env_flag("MLX_OMARCHY_NO_COOPMAT_GDN"));
  const int gdn_recur32_mode = recur32_env == nullptr
      ? gdn_recur32_default
      : ((recur32_env[0] == '2' && recur32_env[1] == '\0')
             ? 2
             : (omarchy::env_flag("MLX_OMARCHY_GDN_RECUR32") ? 1 : 0));
  const uint32_t gdn_recur32_min_t = gdn_recur32_mode == 2 ? 2u : 64u;
  const bool gdn_recur32 = gdn_recur32_mode != 0 &&
      g.ndim() == 3 && static_cast<uint32_t>(T) >= gdn_recur32_min_t &&
      (gdn_caps.subgroup_size == 32u ||
       gdn_caps.subgroup_size_32_admitted_max_wg >= 128u);
  if (gdn_recur32) {
    omarchy::ComputeParams params;
    params.count = Dv;
    params.lhs_size = checked_u32(q.data_size(), tag, out);
    params.rhs_size = checked_u32(h0.data_size(), tag, out);
    params.output_size = checked_u32(hf.data_size(), tag, out);
    params.matrix_m = checked_u32(Dk, tag, out);
    params.matrix_n = checked_u32(Dv, tag, out);
    params.matrix_k = checked_u32(Hv, tag, out);
    params.lhs_offset = checked_item_offset(q, q.size(), tag, out);
    params.rhs_offset = checked_item_offset(k, k.size(), tag, out);
    params.aux_size = checked_item_offset(v, v.size(), tag, out);
    params.aux_offset = checked_item_offset(beta, beta.size(), tag, out);
    params.output_offset = checked_item_offset(out, out.size(), tag, out);
    params.shape[0] = checked_item_offset(g, g.size(), tag, out);
    params.shape[1] = checked_item_offset(h0, h0.size(), tag, out);
    params.shape[2] = checked_item_offset(hf, hf.size(), tag, out);
    params.dims = static_cast<uint32_t>(T);
    // Scalar g only: [B=1, T, Hv] (ndim gate; B==1 comes from fused_ready).
    // Bit2 selects the f32 gate load. A mask (offset in shape[3]) selects the
    // MASKED build of the kernel below.
    params.flags = (g.dtype() == float32 ? 4u : 0u);
    if (has_mask) {
      params.shape[3] = checked_item_offset(*mask, mask->size(), tag, out);
    }
    std::array<omarchy::ComputeBinding, 11> bindings{
        binding(q),      // 0 QBuf
        binding(k),      // 1 KBuf
        binding(v),      // 2 VBuf
        binding(g),      // 3 GBuf
        binding(beta),   // 4 BBuf
        binding(h0),     // 5 SIn
        binding(out),    // 6 YBuf
        binding(hf),     // 7 SOut
        has_mask ? binding(*mask) : binding(out),  // 8 MBuf (mask bytes; unused when maskless)
        binding(g),      // 9 GBufF - unused when g is bf16
        binding(out)};   // 10 Snap - unused (single pass)
    // One 128-thread workgroup per four (hv, dv) rows: grid (Hv, Dv/4).
    encoder.dispatch_compute(
        has_mask ? omarchy::ComputeKernel::GatedDeltaPrefillRecur32MaskedBF16
                 : omarchy::ComputeKernel::GatedDeltaPrefillRecur32BF16,
        bindings,
        params,
        static_cast<uint32_t>(Hv),
        Dv / 4u,
        1u);
    return;
  }
  const bool gdn_coopmat = fused_ready && T >= kGdnCoopmatMinTokens &&
      !has_mask && g.ndim() == 3 && !coopmat_gdn_disabled &&
      gdn_caps.cooperative_matrix_f32_8 && gdn_caps.subgroup_size == 32u;
  const bool gdn_batch = gdn_coopmat && gdn_batch_env &&
      kGdnCoopmatBatchSharedBytes <= gdn_caps.max_compute_shared_memory_size;
  const bool gdn_coopmat_base =
      gdn_coopmat &&
      (kGdnCoopmatSharedBytes <= gdn_caps.max_compute_shared_memory_size);
  if (gdn_batch || gdn_coopmat_base) {
    omarchy::ComputeParams params;
    params.count = Dv;
    params.lhs_size = checked_u32(q.data_size(), tag, out);
    params.rhs_size = checked_u32(h0.data_size(), tag, out);
    params.output_size = checked_u32(hf.data_size(), tag, out);
    params.matrix_m = checked_u32(Dk, tag, out);
    params.matrix_n = checked_u32(Dv, tag, out);
    params.matrix_k = checked_u32(Hv, tag, out);
    params.lhs_offset = checked_item_offset(q, q.size(), tag, out);
    params.rhs_offset = checked_item_offset(k, k.size(), tag, out);
    params.aux_size = checked_item_offset(v, v.size(), tag, out);
    params.aux_offset = checked_item_offset(beta, beta.size(), tag, out);
    params.output_offset = checked_item_offset(out, out.size(), tag, out);
    params.shape[0] = checked_item_offset(g, g.size(), tag, out);
    params.shape[1] = checked_item_offset(h0, h0.size(), tag, out);
    params.shape[2] = checked_item_offset(hf, hf.size(), tag, out);
    params.dims = static_cast<uint32_t>(T);
    // Scalar g only: [B=1, T, Hv] (ndim gate; B==1 comes from fused_ready).
    // Bit2 selects the f32 gate load.
    params.flags = (g.dtype() == float32 ? 4u : 0u);
    std::array<omarchy::ComputeBinding, 11> bindings{
        binding(q),      // 0 QBuf
        binding(k),      // 1 KBuf
        binding(v),      // 2 VBuf
        binding(g),      // 3 GBuf
        binding(beta),   // 4 BBuf
        binding(h0),     // 5 SIn
        binding(out),    // 6 YBuf
        binding(hf),     // 7 SOut
        binding(out),    // 8 MBuf - unused (maskless gate)
        binding(g),      // 9 GBufF - unused when g is bf16
        binding(out)};   // 10 Snap - unused (single pass)
    // Hoist pays its second dispatch + scratch only on long prefills
    // (+2..18% measured below 512), so the route is length-gated.
    if (gdn_hoist_env && T >= 512) {
      const uint32_t hoist_chunks =
          (static_cast<uint32_t>(T) + 7u) / 8u;
      size_t hoist_elems = static_cast<size_t>(Hv) * (Dv / 32) * 4 * 128 *
          hoist_chunks;
      array hoist_snap(Shape{static_cast<int>(hoist_elems)}, float32, nullptr, {});
      array::Flags snap_flags;
      snap_flags.contiguous = true;
      snap_flags.row_contiguous = true;
      hoist_snap.set_data(
          allocate_omarchy(hoist_snap.nbytes()),
          hoist_snap.size(),
          Strides{1},
          snap_flags,
          0);
      encoder.add_temporary(hoist_snap);
      auto hoist_bindings = bindings;
      hoist_bindings[10] = binding(hoist_snap);
      encoder.dispatch_compute(
          omarchy::ComputeKernel::GatedDeltaPrefillKktqkt,
          hoist_bindings,
          params,
          static_cast<uint32_t>(Hv),
          Dv / 32,
          hoist_chunks);
      encoder.dispatch_compute(
          omarchy::ComputeKernel::GatedDeltaPrefillCoopmatHoistBF16,
          hoist_bindings,
          params,
          static_cast<uint32_t>(Hv),
          Dv / 32,
          1);
      return;
    }
    encoder.dispatch_compute(
        gdn_batch ? omarchy::ComputeKernel::GatedDeltaPrefillCoopmatBatchBF16
                  : omarchy::ComputeKernel::GatedDeltaPrefillCoopmatBF16,
        bindings,
        params,
        static_cast<uint32_t>(Hv),
        Dv / 32,
        1);
    return;
  }

  // Chunked two-pass scan: pass 0 (one workgroup per head) computes the
  // per-chunk initial states into a snapshot scratch; pass 1 (heads x
  // chunks) replays the tokens chunk-parallel and writes the outputs.
  // Chunk-parallel arithmetic is identical token-by-token to the single
  // workgroup scan, so outputs are bit-identical to it.
  constexpr uint32_t kGdnChunk = 64;
  uint32_t chunks = (static_cast<uint32_t>(T) + kGdnChunk - 1) / kGdnChunk;
  size_t snap_elems = chunks > 1
      ? static_cast<size_t>(Hv) * Dv * Dk * (chunks - 1)
      : 1;
  array snapshots(Shape{static_cast<int>(snap_elems)}, float32, nullptr, {});
  array::Flags snap_flags;
  snap_flags.contiguous = true;
  snap_flags.row_contiguous = true;
  snapshots.set_data(
      allocate_omarchy(snapshots.nbytes()),
      snapshots.size(),
      Strides{1},
      snap_flags,
      0);
  if (chunks > 1) {
    encoder.add_temporary(snapshots);
  }

  omarchy::ComputeParams params;
  params.count = Dv;
  params.lhs_size = checked_u32(q.data_size(), tag, out);
  params.rhs_size = checked_u32(h0.data_size(), tag, out);
  params.output_size = checked_u32(hf.data_size(), tag, out);
  params.matrix_m = checked_u32(Dk, tag, out);
  params.matrix_n = checked_u32(Dv, tag, out);
  params.matrix_k = checked_u32(Hv, tag, out);
  // Item offsets into each bound buffer (views split from wider tensors
  // keep their base offset; the shader adds these to every index).
  params.lhs_offset = checked_item_offset(q, q.size(), tag, out);
  params.rhs_offset = checked_item_offset(k, k.size(), tag, out);
  params.aux_size = checked_item_offset(v, v.size(), tag, out);
  params.aux_offset = checked_item_offset(beta, beta.size(), tag, out);
  params.output_offset = checked_item_offset(out, out.size(), tag, out);
  params.shape[0] = checked_item_offset(g, g.size(), tag, out);
  params.shape[1] = checked_item_offset(h0, h0.size(), tag, out);
  params.shape[2] = checked_item_offset(hf, hf.size(), tag, out);
  params.dims = static_cast<uint32_t>(T);
  params.lhs_gap = kGdnChunk;
  params.rhs_gap = chunks;
  uint32_t g_flags = (g.ndim() == 4 ? 1u : 0u) | (g.dtype() == float32 ? 4u : 0u);
  if (has_mask) {
    params.shape[3] =
        checked_item_offset(*mask, mask->size(), tag, out);
    g_flags |= 2u;
  }
  omarchy::ComputeBinding snapshot_binding =
      chunks > 1 ? binding(snapshots) : binding(out);
  std::array<omarchy::ComputeBinding, 11> bindings{
      binding(q),
      binding(k),
      binding(v),
      binding(g),
      binding(beta),
      binding(h0),
      binding(out),
      binding(hf),
      has_mask ? binding(*mask) : binding(out),
      binding(g),
      snapshot_binding};
  // Pass 0: prefix scan, snapshots at chunk boundaries. A single chunk
  // has no boundary to snapshot, so pass 1 restores from h0 directly and
  // pass 0 is skipped (it wrote nothing).
  if (chunks > 1) {
    params.flags = g_flags;
    encoder.dispatch_compute(
        omarchy::ComputeKernel::GatedDeltaPrefillBF16,
        bindings,
        params,
        static_cast<uint32_t>(Hv) * kGdnWorkgroupsPerHead,
        1,
        1);
  }
  // Pass 1: chunk-parallel output replay.
  params.flags = g_flags | 8u;
  encoder.dispatch_compute(
      omarchy::ComputeKernel::GatedDeltaPrefillBF16,
      bindings,
      params,
      static_cast<uint32_t>(Hv) * kGdnWorkgroupsPerHead,
      chunks,
      1);
}

bool Int8Matmul::use_fallback(Stream s) {
  return s.device == Device::cpu;
}

// A/B kill switch for the tiled kernel (test_int8_matmul.cpp bit-compares the
// two routes): MLX_OMARCHY_INT8_NAIVE=1 dispatches the retired
// one-thread-per-element shader, kept as shaders/int8_matmul_naive.comp.
bool int8_naive_forced() {
  const char* env = omarchy::env_str("MLX_OMARCHY_INT8_NAIVE");
  return env != nullptr && env[0] == '1';
}

// Cooperative-matrix int8 route (shaders/int8_matmul_coop.comp). Opt-in
// only, via MLX_OMARCHY_INT8_COOPMAT=1: on the first hardware validation
// run (G13C, aurora 12.6, kernel 7.1.12-2-12.6-sep-ARCH, boot 55cc1c19)
// the driver reported cooperative_matrix_f16_8 and the route produced
// bitwise mismatches against the naive kernel, so it does not ship as
// the default until it passes the A/B matrix. The scalar f32-FMA route
// is the default on its exactness gate (see the dispatch below); the
// tiled int32-imad kernel covers the shapes outside that gate and is
// bitwise-identical to the naive kernel on
// the same boot (29/29 A/B assertions, forced via MLX_OMARCHY_INT8_COOPMAT=0).
bool int8_coopmat_enabled() {
  const char* env = omarchy::env_str("MLX_OMARCHY_INT8_COOPMAT");
  return env != nullptr && env[0] == '1';
}

// Route pins for the A/B bit-compare tests and benchmarks
// (test_int8_matmul.cpp): MLX_OMARCHY_INT8_IMAD=1 forces the tiled
// int32-imad kernel, MLX_OMARCHY_INT8_F32FMA=1 pins the f32-FMA route on
// the shapes its exactness gate admits (it cannot extend the gate; the
// pin only takes precedence over the coopmat opt-in).
bool int8_imad_forced() {
  const char* env = omarchy::env_str("MLX_OMARCHY_INT8_IMAD");
  return env != nullptr && env[0] == '1';
}

bool int8_f32fma_forced() {
  const char* env = omarchy::env_str("MLX_OMARCHY_INT8_F32FMA");
  return env != nullptr && env[0] == '1';
}

// The f32 cooperative-matrix route is on by default where the device
// reports the f32 8x8x8 shape; MLX_OMARCHY_INT8_COOPF32=0 pins the
// scalar f32-FMA route for A/B tests.
bool int8_coopf32_disabled() {
  const char* env = omarchy::env_str("MLX_OMARCHY_INT8_COOPF32");
  return env != nullptr && env[0] == '0';
}

// Symmetric-int8 matmul, shaders/int8_matmul.comp. X and W are read as
// uint word views (4 int8 bytes per word, sign extended in-shader), so the
// route needs no 8-bit storage capability; accumulation is exact int32 per
// group with float32 group sums, matching the composed fallback bit for
// bit. Spare ComputeParams::shape[0..2] carry the XS / WS / B element
// offsets (see the shader header).
void Int8Matmul::eval_gpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  const std::string tag = name();
  auto s = stream();
  auto& encoder = omarchy::get_command_encoder(s);
  array x = inputs.at(0);
  array xscale = inputs.at(1);
  array w = inputs.at(2);
  array wscale = inputs.at(3);
  array bias = inputs.at(4);
  array& out = outputs.at(0);
  std::optional<array> x_temp;
  std::optional<array> w_temp;
  std::optional<array> xs_temp;
  std::optional<array> ws_temp;
  std::optional<array> b_temp;
  const array& xd = ensure_dense(x, x.flags().row_contiguous, x_temp, encoder, s);
  const array& wd = ensure_dense(w, w.flags().row_contiguous, w_temp, encoder, s);
  const array& xsd = ensure_dense(
      xscale, xscale.flags().row_contiguous, xs_temp, encoder, s);
  const array& wsd = ensure_dense(
      wscale, wscale.flags().row_contiguous, ws_temp, encoder, s);
  const array& bd = ensure_dense(bias, bias.flags().row_contiguous, b_temp, encoder, s);
  out.set_data(allocate_omarchy(out.nbytes()));
  if (out.size() == 0 || xd.size() == 0) {
    return;
  }
  if (xd.offset() % 4 != 0 || wd.offset() % 4 != 0) {
    omarchy::unsupported(tag + " int8 word alignment", out);
  }
  const bool fused = swiglu();
  const uint32_t rows = static_cast<uint32_t>(xd.shape(0));
  const uint32_t n =
      fused ? static_cast<uint32_t>(wd.shape(0) / 2)
            : static_cast<uint32_t>(wd.shape(0));
  omarchy::ComputeParams params;
  params.count = checked_u32(static_cast<uint64_t>(rows) * n, tag, out);
  params.reduce_size = checked_u32(static_cast<uint64_t>(group()), tag, out);
  params.lhs_offset = checked_item_offset(xd, xd.size(), tag, out);
  params.rhs_offset = checked_item_offset(wd, wd.size(), tag, out);
  params.output_offset = checked_item_offset(out, out.size(), tag, out);
  params.matrix_m = rows;
  params.matrix_n = n;
  params.matrix_k =
      checked_u32(static_cast<uint64_t>(xd.shape(1)), tag, out);
  params.flags = fused ? 1u : 0u;
  params.shape[0] = checked_item_offset(xsd, xsd.size(), tag, out);
  params.shape[1] = checked_item_offset(wsd, wsd.size(), tag, out);
  params.shape[2] = checked_item_offset(bd, bd.size(), tag, out);
  std::array<omarchy::ComputeBinding, 6> bindings{
      binding(xd),
      binding(xsd),
      binding(wd),
      binding(wsd),
      binding(bd),
      binding(out)};
  // Tiled path: one 16x16 output tile per workgroup, grid-stride over both
  // tile axes, so every output is written under any dispatch clamp (the same
  // contract qmm_tile.comp uses) without host-side chunking. The naive path
  // keeps the logical-chunk loop: its shader indexes one thread per output
  // element with no grid-stride loop, so one dispatch covers at most
  // kMaxComputeGroupCountX * kComputeThreadsPerGroup elements, chunked the way
  // LogicalOrBool is chunked (dispatch_logical_chunked); each dispatch
  // receives its first output element in shape[3]. For count <= one chunk this
  // is a single dispatch with shape[3] == 0, identical to the unchunked path.
  // The cooperative-matrix path (shaders/int8_matmul_coop.comp) is the
  // landed default when the device reports cooperative_matrix_f16_8 with
  // subgroup size 32 and the reduction size is a multiple of 8 (the MMA
  // flush granularity). f16xf16 -> f32 accumulation is bit-identical to
  // int32-per-group: |x*w| <= 16129, group sums <= 256*16129 < 2^24.
  if (int8_naive_forced()) {
    for (uint32_t first = 0; first < params.count;) {
      const uint32_t end = omarchy::next_logical_chunk_end(first, params.count);
      params.shape[3] = first;
      encoder.dispatch_compute(
          omarchy::ComputeKernel::Int8MatmulNaiveOp,
          bindings,
          params,
          omarchy::compute_dispatch_group_count(end - first));
      first = end;
    }
    return;
  }
  params.shape[3] = 0u;
  const auto& caps = encoder.device().capabilities();
  const bool coopmat_ready =
      int8_coopmat_enabled() && caps.cooperative_matrix_f16_8 &&
      caps.subgroup_size == 32u && params.matrix_k >= 8u &&
      (params.matrix_k % 8u) == 0u &&
      (params.reduce_size % 8u) == 0u && (params.matrix_k % 4u) == 0u;
  if (coopmat_ready && !int8_f32fma_forced()) {
    const uint32_t n_groups = (params.matrix_n + 31u) / 32u;
    const uint32_t m_groups = (params.matrix_m + 15u) / 16u;
    encoder.dispatch_compute(
        omarchy::ComputeKernel::Int8MatmulCoopOp,
        bindings,
        params,
        std::min(n_groups, omarchy::kMaxComputeGroupCountX),
        std::min(m_groups, omarchy::kMaxComputeGroupCountX),
        1u);
    return;
  }
  // f32 cooperative-matrix route (shaders/int8_matmul_f32coop.comp), the
  // default where the device reports the f32 8x8x8 shape: the host widens
  // the int8 streams to exact f32 temps (the converting copy; int8
  // widening is exact), and the kernel runs per-group 8x8x8 f32 MMAs.
  // Exact by the same integer-sum argument as the scalar f32 route (see
  // the shader header): the int32 chunk scratch keeps every group at or
  // under the 2^31 int32 bound, group % 8 == 0 aligns the MMA k step,
  // and the per-group flush matches the other routes op for op. The
  // 32-row/32-column gate is the natural-offset contract of the tile.
  // Swiglu dispatches the coop kernel twice (gate half, value half) into
  // raw f32 totals (flags bit1) and finishes with the epilogue kernel,
  // which applies WS/B and stores bf16(silu(gate) * value) with ONE bf16
  // rounding - the exact op sequence of the scalar swiglu kernel.
  const bool coop_f32_base = !int8_imad_forced() && !int8_f32fma_forced() &&
      !int8_coopf32_disabled() &&
      encoder.device().capabilities().cooperative_matrix_f32_8 &&
      (params.matrix_k % 8u) == 0u && (params.reduce_size % 8u) == 0u &&
      params.reduce_size >= 32u && params.reduce_size <= 131072u &&
      params.matrix_m >= 32u && params.matrix_n >= 32u;
  const bool coop_f32_ready = coop_f32_base && !fused;
  const bool coop_f32_swiglu = coop_f32_base && fused;
  if (coop_f32_ready || coop_f32_swiglu) {
    // Groups longer than 1024 reduce through an int32 scratch tile the
    // kernel clears per group and zeroes at entry; it cannot overflow
    // while group * 16384 <= 2^31 (the 131072 gate). The temps are
    // padded to 64-row multiples for natural block loads.
    const bool coop_chunked = params.reduce_size > 1024u;
    const auto pad64 = [](uint32_t v) { return (v + 63u) / 64u * 64u; };
    array xf(Shape({static_cast<int>(pad64(rows)), xd.shape(1)}), float32,
        nullptr, {});
    xf.set_data(allocate_omarchy(xf.nbytes()));
    encoder.add_temporary(xf);
    copy_gpu_inplace(
        xd,
        xf,
        Shape({xd.shape(0), xd.shape(1)}),
        Strides({xd.strides(0), xd.strides(1)}),
        Strides({xd.shape(1), 1}),
        0,
        0,
        CopyType::General,
        s);
    array wf(Shape({static_cast<int>(pad64(wd.shape(0))), wd.shape(1)}),
        float32, nullptr, {});
    wf.set_data(allocate_omarchy(wf.nbytes()));
    encoder.add_temporary(wf);
    copy_gpu_inplace(
        wd,
        wf,
        Shape({wd.shape(0), wd.shape(1)}),
        Strides({wd.strides(0), wd.strides(1)}),
        Strides({wd.shape(1), 1}),
        0,
        0,
        CopyType::General,
        s);
    array acc32(Shape({static_cast<int>(coop_chunked ? pad64(rows) : 1),
                    static_cast<int>(coop_chunked ? pad64(params.matrix_n) : 1)}),
        int32, nullptr, {});
    acc32.set_data(allocate_omarchy(acc32.nbytes()));
    encoder.add_temporary(acc32);
    auto acc32_binding = binding(acc32);
    std::optional<array> gt_temp;
    std::optional<array> vt_temp;
    if (coop_f32_swiglu) {
      gt_temp = array(Shape({static_cast<int>(rows),
          static_cast<int>(params.matrix_n)}), float32, nullptr, {});
      gt_temp->set_data(allocate_omarchy(gt_temp->nbytes()));
      encoder.add_temporary(*gt_temp);
      vt_temp = array(Shape({static_cast<int>(rows),
          static_cast<int>(params.matrix_n)}), float32, nullptr, {});
      vt_temp->set_data(allocate_omarchy(vt_temp->nbytes()));
      encoder.add_temporary(*vt_temp);
    }
    const uint32_t n_groups64 = (params.matrix_n + 63u) / 64u;
    const uint32_t m_groups64 = (params.matrix_m + 63u) / 64u;
    if (n_groups64 > omarchy::kMaxComputeGroupCountX ||
        m_groups64 > omarchy::kMaxComputeGroupCountX) {
      // The coopmat kernel has no grid-stride loop: refuse by name
      // instead of dropping tail tiles.
      omarchy::unsupported(
          tag + " with a 64-tile grid beyond the dispatch clamp", out);
    }
    const uint32_t coop_passes = coop_f32_swiglu ? 2u : 1u;
    for (uint32_t half = 0u; half < coop_passes; half++) {
      omarchy::ComputeParams coop_params = params;
      coop_params.lhs_offset = 0u;
      coop_params.rhs_offset = 0u;
      coop_params.shape[3] = pad64(params.matrix_n);
      if (coop_f32_swiglu) {
        // Raw f32 totals into the half's temp: no WS/B, no bf16 store.
        coop_params.count = checked_u32(
            static_cast<uint64_t>(rows) * n, tag, out);
        coop_params.flags = 2u;
        coop_params.output_offset = 0u;
        if (half == 1u) {
          const uint64_t value_base =
              static_cast<uint64_t>(n) * params.matrix_k;
          if (value_base > 0xffffffffu) {
            omarchy::unsupported(tag + " value-half weight offset", out);
          }
          coop_params.rhs_offset = static_cast<uint32_t>(value_base);
        }
      }
      array& half_out =
          coop_f32_swiglu ? (half == 0u ? *gt_temp : *vt_temp) : out;
      std::array<omarchy::ComputeBinding, 8> coop_bindings{
          binding(xf), binding(xsd), binding(wf), binding(wsd), binding(bd),
          binding(half_out), acc32_binding, binding(half_out)};
      encoder.dispatch_compute(
          omarchy::ComputeKernel::Int8MatmulF32CoopOp,
          coop_bindings,
          coop_params,
          n_groups64,
          m_groups64,
          1u);
    }
    if (coop_f32_swiglu) {
      omarchy::ComputeParams epi_params;
      epi_params.count =
          checked_u32(static_cast<uint64_t>(rows) * n, tag, out);
      epi_params.matrix_n = params.matrix_n;
      epi_params.output_offset = params.output_offset;
      epi_params.shape[1] = params.shape[1];
      epi_params.shape[2] = params.shape[2];
      std::array<omarchy::ComputeBinding, 5> epi_bindings{
          binding(*gt_temp), binding(*vt_temp), binding(wsd), binding(bd),
          binding(out)};
      encoder.dispatch_compute(
          omarchy::ComputeKernel::Int8SwigluEpilogueOp,
          epi_bindings,
          epi_params,
          omarchy::compute_dispatch_group_count(epi_params.count),
          1u,
          1u);
    }
    return;
  }
  // f32-FMA register-blocked route (shaders/int8_matmul_f32fma.comp), the
  // default for the shapes its exactness argument covers: groups up to
  // 1024 reduce purely in f32 (every partial sum stays <= 2^24, and the
  // worst int8 product magnitude is 16384 = (-128) * (-128)); longer
  // groups pour exact f32 chunk sums into int32 accumulators every
  // 1024 k-elements, which cannot overflow while group * 16384 <= 2^31,
  // i.e. group <= 131072. group >= 32 also keeps at most one group
  // boundary inside a 32-wide K step, which the shader's two-run split
  // relies on, and k_total % 4 == 0 keeps a staged word never partially
  // past the reduction. Everything else keeps the int32 tiled kernel, so
  // the default stays bit-identical for every legal input;
  // MLX_OMARCHY_INT8_IMAD=1 forces the tiled kernel for A/B benchmarks.
  if (!int8_imad_forced() && (params.matrix_k % 4u) == 0u &&
      params.reduce_size >= 32u && params.reduce_size <= 131072u) {
    const uint32_t n_groups = (params.matrix_n + 127u) / 128u;
    const uint32_t m_groups = (params.matrix_m + 15u) / 16u;
    encoder.dispatch_compute(
        omarchy::ComputeKernel::Int8MatmulF32FmaOp,
        bindings,
        params,
        std::min(n_groups, omarchy::kMaxComputeGroupCountX),
        std::min(m_groups, omarchy::kMaxComputeGroupCountX),
        1u);
    return;
  }
  const uint32_t n_groups = (params.matrix_n + 15u) / 16u;
  const uint32_t m_groups = (params.matrix_m + 15u) / 16u;
  encoder.dispatch_compute(
      omarchy::ComputeKernel::Int8MatmulOp,
      bindings,
      params,
      std::min(n_groups, omarchy::kMaxComputeGroupCountX),
      std::min(m_groups, omarchy::kMaxComputeGroupCountX),
      1u);
}

// Bonsai 1-bit affine decode (M=1), shaders/bonsai_qmv_q1.comp. The
// uint8 Bonsai 1-bit pack is not addressable through the qmm_vec.comp
// uint32 word reader, so this is a dedicated shader. The subgroup
// variant is the landed default (Honeykrisp gen-15+ reports
// subgroupSize==32); the tree fallback compiles for the gate at the
// capability report.
bool BonsaiQ1AffineQmv::use_fallback(Stream s) {
  return s.device == Device::cpu;
}

void BonsaiQ1AffineQmv::eval_gpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  const std::string tag = name();
  auto s = stream();
  auto& encoder = omarchy::get_command_encoder(s);
  const array& x = inputs.at(0);
  const array& w = inputs.at(1);
  const array& scales = inputs.at(2);
  const array& biases = inputs.at(3);
  array& out = outputs.at(0);
  if (w.dtype() != uint8) {
    omarchy::unsupported(tag + " weights dtype (uint8)", out);
  }
  if (x.dtype() != float16 && x.dtype() != bfloat16 &&
      x.dtype() != float32) {
    omarchy::unsupported(tag + " x dtype (float16/bfloat16/float32)", out);
  }
  std::optional<array> x_temp;
  std::optional<array> w_temp;
  std::optional<array> sc_temp;
  std::optional<array> bi_temp;
  const array& xd =
      ensure_dense(x, x.flags().row_contiguous, x_temp, encoder, s);
  const array& wd =
      ensure_dense(w, w.flags().row_contiguous, w_temp, encoder, s);
  const array& scd = ensure_dense(
      scales, scales.flags().row_contiguous, sc_temp, encoder, s);
  const array& bid = ensure_dense(
      biases, biases.flags().row_contiguous, bi_temp, encoder, s);
  int k = static_cast<int>(x.shape(-1));
  int n = static_cast<int>(w.shape(0));
  out.set_data(allocate_omarchy(out.nbytes()));
  if (out.size() == 0) {
    return;
  }
  const auto& caps = encoder.device().capabilities();
  bool subgroup_ready =
      (caps.subgroup_size == 32u ||
       caps.subgroup_size_32_admitted_max_wg >= 256u) &&
      (caps.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0;
  omarchy::ComputeKernel kernel;
  switch (out.dtype()) {
    case float32:
      kernel = subgroup_ready
          ? omarchy::ComputeKernel::BonsaiQ1QmvSubgroupF32
          : omarchy::ComputeKernel::BonsaiQ1QmvTreeF32;
      break;
    case float16:
      kernel = subgroup_ready
          ? omarchy::ComputeKernel::BonsaiQ1QmvSubgroupF16
          : omarchy::ComputeKernel::BonsaiQ1QmvTreeF16;
      break;
    case bfloat16:
      kernel = subgroup_ready
          ? omarchy::ComputeKernel::BonsaiQ1QmvSubgroupBF16
          : omarchy::ComputeKernel::BonsaiQ1QmvTreeBF16;
      break;
    default:
      omarchy::unsupported(tag + " out dtype", out);
  }
  omarchy::ComputeParams params;
  params.count = checked_u32(n, tag, out);
  params.operation = 1u;
  params.reduce_size = checked_u32(static_cast<uint64_t>(group()), tag, out);
  params.matrix_m = 1u;
  params.matrix_n = checked_u32(n, tag, out);
  params.matrix_k = checked_u32(k, tag, out);
  params.lhs_offset = checked_item_offset(xd, xd.size(), tag, out);
  params.rhs_offset = checked_item_offset(wd, wd.size(), tag, out);
  params.aux_offset = checked_item_offset(scd, scd.size(), tag, out);
  params.aux_size = checked_item_offset(bid, bid.size(), tag, out);
  params.output_offset = checked_item_offset(out, out.size(), tag, out);
  std::array<omarchy::ComputeBinding, 5> bindings{
      binding(xd), binding(wd), binding(scd), binding(bid), binding(out)};
  constexpr uint32_t kColumnsPerGroup = 8u;
  uint32_t n_groups =
      (params.matrix_n + kColumnsPerGroup - 1u) / kColumnsPerGroup;
  // bonsai_qmv_q1.comp indexes one column per workgroup with no
  // grid-stride loop, so a clamped grid would silently drop the tail
  // columns. Refuse by name instead.
  if (n_groups > omarchy::kMaxComputeGroupCountX) {
    omarchy::unsupported(
        tag + " with more than " +
            std::to_string(omarchy::kMaxComputeGroupCountX *
                           kColumnsPerGroup) +
            " output columns",
        out);
  }
  encoder.dispatch_compute(
      kernel,
      bindings,
      params,
      n_groups,
      1u,
      1u);
}

// Bonsai small-batch decode (M=2..5), shaders/bonsai_qmv_wide.comp.
// One shader handles both 1-bit (uint8 packed) and 2-bit (uint32
// packed) Bonsai layouts; the bit-width rides in params.operation.
bool BonsaiQmvWide::use_fallback(Stream s) {
  return s.device == Device::cpu;
}

void BonsaiQmvWide::eval_gpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  const std::string tag = name();
  auto s = stream();
  auto& encoder = omarchy::get_command_encoder(s);
  const array& x = inputs.at(0);
  const array& w = inputs.at(1);
  const array& scales = inputs.at(2);
  const array& biases = inputs.at(3);
  array& out = outputs.at(0);
  if (bits() != 1 && bits() != 2) {
    omarchy::unsupported(tag + " bits", out);
  }
  if (w.dtype() != (bits() == 1 ? uint8 : uint32)) {
    omarchy::unsupported(tag + " weights dtype", out);
  }
  if (x.dtype() != float16 && x.dtype() != bfloat16 &&
      x.dtype() != float32) {
    omarchy::unsupported(tag + " x dtype (float16/bfloat16/float32)", out);
  }
  std::optional<array> x_temp;
  std::optional<array> w_temp;
  std::optional<array> sc_temp;
  std::optional<array> bi_temp;
  const array& xd =
      ensure_dense(x, x.flags().row_contiguous, x_temp, encoder, s);
  const array& wd =
      ensure_dense(w, w.flags().row_contiguous, w_temp, encoder, s);
  const array& scd = ensure_dense(
      scales, scales.flags().row_contiguous, sc_temp, encoder, s);
  const array& bid = ensure_dense(
      biases, biases.flags().row_contiguous, bi_temp, encoder, s);
  int M = static_cast<int>(x.shape(0));
  int k = static_cast<int>(x.shape(1));
  int n = static_cast<int>(w.shape(0));
  out.set_data(allocate_omarchy(out.nbytes()));
  if (out.size() == 0) {
    return;
  }
  if (M < 2 || M > 5) {
    omarchy::unsupported(tag + " M (2..5)", out);
  }
  const auto& caps = encoder.device().capabilities();
  bool subgroup_ready =
      (caps.subgroup_size == 32u ||
       caps.subgroup_size_32_admitted_max_wg >= 128u) &&
      (caps.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0;
  if (!subgroup_ready) {
    omarchy::unsupported(tag + " subgroup_size==32", out);
  }
  omarchy::ComputeKernel kernel;
  if (out.dtype() == bfloat16) {
    switch (M) {
      case 2:
        kernel = omarchy::ComputeKernel::BonsaiQmvWideSubgroupBF16R2;
        break;
      case 3:
        kernel = omarchy::ComputeKernel::BonsaiQmvWideSubgroupBF16R3;
        break;
      case 4:
        kernel = omarchy::ComputeKernel::BonsaiQmvWideSubgroupBF16R4;
        break;
      case 5:
        kernel = omarchy::ComputeKernel::BonsaiQmvWideSubgroupBF16R5;
        break;
      default:
        omarchy::unsupported(tag + " M (2..5)", out);
    }
  } else if (out.dtype() == float16) {
    switch (M) {
      case 2:
        kernel = omarchy::ComputeKernel::BonsaiQmvWideSubgroupF16R2;
        break;
      case 3:
        kernel = omarchy::ComputeKernel::BonsaiQmvWideSubgroupF16R3;
        break;
      case 4:
        kernel = omarchy::ComputeKernel::BonsaiQmvWideSubgroupF16R4;
        break;
      case 5:
        kernel = omarchy::ComputeKernel::BonsaiQmvWideSubgroupF16R5;
        break;
      default:
        omarchy::unsupported(tag + " M (2..5)", out);
    }
  } else {
    omarchy::unsupported(tag + " out dtype (float16/bfloat16)", out);
  }
  omarchy::ComputeParams params;
  params.count = checked_u32(n, tag, out);
  params.operation = checked_u32(static_cast<uint64_t>(bits()), tag, out);
  params.reduce_size = checked_u32(static_cast<uint64_t>(group()), tag, out);
  params.matrix_m = checked_u32(M, tag, out);
  params.matrix_n = checked_u32(n, tag, out);
  params.matrix_k = checked_u32(k, tag, out);
  params.lhs_offset = checked_item_offset(xd, xd.size(), tag, out);
  params.rhs_offset = checked_item_offset(wd, wd.size(), tag, out);
  params.aux_offset = checked_item_offset(scd, scd.size(), tag, out);
  params.aux_size = checked_item_offset(bid, bid.size(), tag, out);
  params.output_offset = checked_item_offset(out, out.size(), tag, out);
  std::array<omarchy::ComputeBinding, 5> bindings{
      binding(xd), binding(wd), binding(scd), binding(bid), binding(out)};
  // shaders/bonsai_qmv_wide.comp: each workgroup covers SLOTS_PER_GROUP
  // (= 4) weight rows, one per 32-lane slot, and each slot computes all
  // M x rows against its row.
  const uint32_t kRowsPerGroup = 4u;
  uint32_t n_groups = (params.matrix_n + kRowsPerGroup - 1u) / kRowsPerGroup;
  // bonsai_qmv_wide.comp indexes one weight row per workgroup with no
  // grid-stride loop, so a clamped grid would silently drop the tail
  // rows. Refuse by name instead.
  if (n_groups > omarchy::kMaxComputeGroupCountX) {
    omarchy::unsupported(
        tag + " with more than " +
            std::to_string(omarchy::kMaxComputeGroupCountX * kRowsPerGroup) +
            " output columns",
        out);
  }
  encoder.dispatch_compute(
      kernel,
      bindings,
      params,
      n_groups,
      1u,
      1u);
}

// EXL3 trellis tile decode (M3a option b), shaders/exl3_decode.comp.
// One workgroup per 128x128 block unpacks, MCG-decodes and Hadamard-
// reconstructs one expert weight matrix; the packed trellis stays uint16 and
// the caller picks the output dtype. Bit-exact to the sushi CPU reference
// (expert_exl3.zig) by construction; the doctest pins it.
bool Exl3Decode::use_fallback(Stream s) {
  return s.device == Device::cpu;
}

// Debug bisect hook for the Exl3Decode integration bug (MLX_OMARCHY_
// EXL3_DEBUG_DUMP=<dir>): forces one synchronize so the dispatch retires,
// then writes the three stage buffers as raw binary files and appends a
// manifest line. dec16 = f16-bit tile decode (uint32 words, stage A), tmp
// = f32 chain between the row and column Hadamard stages, out = final
// output in the caller's dtype. The comparison tool joins these against
// the CPU reference per stage.
void exl3_debug_dump_stages(
    omarchy::CommandEncoder& encoder,
    const std::string& tag,
    const array& dec16,
    const array& tmp,
    const array& out,
    int in_features,
    int out_features,
    int bits,
    int window) {
  const char* dir = omarchy::env_str("MLX_OMARCHY_EXL3_DEBUG_DUMP");
  if (dir == nullptr || dir[0] == '\0') {
    return;
  }
  encoder.synchronize("exl3 debug stage dump");
  static std::atomic<uint32_t> call_index{0};
  uint32_t idx = call_index.fetch_add(1);
  const char* dtype_tag = (out.dtype() == float32)   ? "f32"
      : (out.dtype() == float16)                     ? "f16"
                                                         : "bf16";
  std::string base = std::string(dir) + "/call" + std::to_string(idx);
  auto write_all = [&](const std::string& path, const void* data,
                       size_t bytes) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
  };
  write_all(base + "_dec16_u32.bin", dec16.data<uint8_t>(), dec16.nbytes());
  write_all(base + "_tmp_f32.bin", tmp.data<uint8_t>(), tmp.nbytes());
  write_all(
      base + "_out_" + dtype_tag + ".bin", out.data<uint8_t>(), out.nbytes());
  std::ofstream manifest(
      std::string(dir) + "/manifest.txt", std::ios::app);
  manifest << "call=" << idx << " tag=" << tag << " in=" << in_features
           << " out=" << out_features << " bits=" << bits
           << " window=" << window << " dtype=" << dtype_tag
           << " dec16_words=" << (dec16.nbytes() / 4)
           << " tmp_floats=" << (tmp.nbytes() / 4)
           << " out_bytes=" << out.nbytes() << "\n";
}

void Exl3Decode::eval_gpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  const std::string tag = name();
  auto s = stream();
  auto& encoder = omarchy::get_command_encoder(s);
  const array& trellis = inputs.at(0);
  const array& suh = inputs.at(1);
  const array& svh = inputs.at(2);
  array& out = outputs.at(0);
  // suh/svh travel as float16-typed arrays in sushi (the host path reads
  // their raw bit patterns); uint16 carries the identical bytes. The
  // trellis is uint16 everywhere.
  if (trellis.dtype() != uint16 ||
      !(suh.dtype() == uint16 || suh.dtype() == float16) ||
      !(svh.dtype() == uint16 || svh.dtype() == float16)) {
    omarchy::unsupported(
        tag + " input dtype (uint16 trellis, uint16/float16 suh/svh)", out);
  }
  if (out.dtype() != float16 && out.dtype() != bfloat16 &&
      out.dtype() != float32) {
    omarchy::unsupported(tag + " out dtype (float16/bfloat16/float32)", out);
  }
  uint32_t packed_n = checked_u32(
      static_cast<size_t>(bits_) * 16, tag, out);
  uint32_t mask = (1u << window_) - 1u;
  uint32_t blocks = checked_u32(
      static_cast<size_t>(in_features_) / 128 *
          static_cast<size_t>(out_features_) / 128,
      tag,
      out);
  // One workgroup per block, no grid-stride loop in the shader: a clamped
  // grid would silently drop blocks.
  if (blocks > omarchy::kMaxComputeGroupCountX) {
    omarchy::unsupported(
        tag + " with more than " +
            std::to_string(omarchy::kMaxComputeGroupCountX) + " blocks",
        out);
  }
  std::optional<array> t_temp;
  std::optional<array> sh_temp;
  std::optional<array> sv_temp;
  const array& td = ensure_dense(
      trellis, trellis.flags().row_contiguous, t_temp, encoder, s);
  const array& shd = ensure_dense(
      suh, suh.flags().row_contiguous, sh_temp, encoder, s);
  const array& svd = ensure_dense(
      svh, svh.flags().row_contiguous, sv_temp, encoder, s);
  out.set_data(allocate_omarchy(out.nbytes()));
  if (out.size() == 0) {
    return;
  }
  // Per-block scratch: the f16-bit tile decode (uint words) and the f32
  // Hadamard chain between the row and column stages.
  const size_t scratch_words = static_cast<size_t>(blocks) * 16384;
  // Debug knob for the scratch-offset transport: when
  // MLX_OMARCHY_EXL3_SCRATCH_PAD is set to N > 0, dec16 and tmp share one
  // backing buffer with an N-word pad in front of dec16 (element offset N)
  // and a different non-zero gap before tmp (element offset 2N + words), so
  // checked_item_offset reports non-zero scratch offsets end to end. The
  // default (unset or 0) keeps the standalone allocations unchanged.
  int scratch_pad = 0;
  if (const char* pad_env = omarchy::env_str("MLX_OMARCHY_EXL3_SCRATCH_PAD")) {
    scratch_pad = std::atoi(pad_env);
  }
  if (scratch_pad < 0) {
    omarchy::unsupported(
        tag + " scratch pad (MLX_OMARCHY_EXL3_SCRATCH_PAD >= 0)", out);
  }
  array dec16({static_cast<int>(scratch_words)}, uint32, nullptr, {});
  array tmp({static_cast<int>(scratch_words)}, float32, nullptr, {});
  std::optional<array> scratch_backing;
  if (scratch_pad > 0) {
    scratch_backing = array(
        Shape{static_cast<int>(
            2 * scratch_pad + 2 * scratch_words)},
        uint32,
        nullptr,
        {});
    scratch_backing->set_data(allocate_omarchy(scratch_backing->nbytes()));
    array::Flags view_flags{true, true, false};
    dec16.copy_shared_buffer(
        *scratch_backing,
        Strides{1},
        view_flags,
        scratch_words,
        scratch_pad);
    tmp.copy_shared_buffer(
        *scratch_backing,
        Strides{1},
        view_flags,
        scratch_words,
        2 * scratch_pad + static_cast<int64_t>(scratch_words));
  } else {
    dec16.set_data(allocate_omarchy(dec16.nbytes()));
    tmp.set_data(allocate_omarchy(tmp.nbytes()));
  }
  for (const auto* a : std::vector<const array*>{&td, &shd, &svd, &dec16, &tmp, &out}) {
    encoder.add_temporary(*a);
  }
  if (scratch_backing) {
    encoder.add_temporary(*scratch_backing);
  }
  omarchy::ComputeKernel kernel;
  switch (out.dtype()) {
    case float32:
      kernel = omarchy::ComputeKernel::Exl3DecodeF32;
      break;
    case float16:
      kernel = omarchy::ComputeKernel::Exl3DecodeF16;
      break;
    case bfloat16:
      kernel = omarchy::ComputeKernel::Exl3DecodeBF16;
      break;
    default:
      omarchy::unsupported(tag + " out dtype", out);
  }
  omarchy::ComputeParams params;
  params.count = blocks;
  params.matrix_m = packed_n;
  params.matrix_n = mask;
  // Global out-tile stride (out_features / 16): the shader walks the
  // trellis row-major over the [in/16, out/16] tile grid, matching the
  // sushi bank layout and the CPU reference, not per-block tile runs.
  params.matrix_k = checked_u32(
      static_cast<size_t>(out_features_) / 16, tag, out);
  params.lhs_offset = checked_item_offset(td, td.size(), tag, out);
  params.rhs_offset = checked_item_offset(shd, shd.size(), tag, out);
  params.aux_offset = checked_item_offset(svd, svd.size(), tag, out);
  params.output_offset = checked_item_offset(out, out.size(), tag, out);
  // Scratch carries its element offsets the same way: the allocator may
  // co-allocate dec16 and tmp into one VkBuffer, and binding() binds the
  // whole buffer from byte 0.
  params.lhs_size = checked_item_offset(dec16, dec16.size(), tag, out);
  params.aux_size = checked_item_offset(tmp, tmp.size(), tag, out);
  // The trellis and the packed f16/bf16 outputs are addressed as uint32
  // words in the shader: their byte offsets must land on a word boundary
  // (even uint16 element counts).
  if (td.offset() % 4 != 0) {
    omarchy::unsupported(tag + " trellis byte offset", out);
  }
  if (out.dtype() != float32 && out.offset() % 4 != 0) {
    omarchy::unsupported(tag + " packed output byte offset", out);
  }
  std::array<omarchy::ComputeBinding, 6> bindings{
      binding(td), binding(shd), binding(svd), binding(dec16),
      binding(tmp), binding(out)};
  encoder.dispatch_compute(kernel, bindings, params, blocks);
  exl3_debug_dump_stages(
      encoder, tag, dec16, tmp, out, in_features_, out_features_, bits_,
      window_);
}

// Bonsai 1-bit affine dequantize, shaders/bonsai_dequant_q1.comp.
// One workgroup per output row; row stride 32 k values per lane.
bool BonsaiQ1Dequantize::use_fallback(Stream s) {
  return s.device == Device::cpu;
}

void BonsaiQ1Dequantize::eval_gpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  const std::string tag = name();
  auto s = stream();
  auto& encoder = omarchy::get_command_encoder(s);
  const array& w = inputs.at(0);
  const array& scales = inputs.at(1);
  const array& biases = inputs.at(2);
  array& out = outputs.at(0);
  if (w.dtype() != uint8) {
    omarchy::unsupported(tag + " weights dtype (uint8)", out);
  }
  if (out.dtype() != float16 && out.dtype() != bfloat16 &&
      out.dtype() != float32) {
    omarchy::unsupported(tag + " out dtype (float16/bfloat16/float32)", out);
  }
  std::optional<array> w_temp;
  std::optional<array> sc_temp;
  std::optional<array> bi_temp;
  const array& wd =
      ensure_dense(w, w.flags().row_contiguous, w_temp, encoder, s);
  const array& scd = ensure_dense(
      scales, scales.flags().row_contiguous, sc_temp, encoder, s);
  const array& bid = ensure_dense(
      biases, biases.flags().row_contiguous, bi_temp, encoder, s);
  int n = static_cast<int>(w.shape(0));
  int k = static_cast<int>(w.shape(1)) * 8;
  out.set_data(allocate_omarchy(out.nbytes()));
  if (out.size() == 0) {
    return;
  }
  omarchy::ComputeKernel kernel;
  switch (out.dtype()) {
    case float32:
      kernel = omarchy::ComputeKernel::BonsaiQ1DequantF32;
      break;
    case float16:
      kernel = omarchy::ComputeKernel::BonsaiQ1DequantF16;
      break;
    case bfloat16:
      kernel = omarchy::ComputeKernel::BonsaiQ1DequantBF16;
      break;
    default:
      omarchy::unsupported(tag + " out dtype", out);
  }
  omarchy::ComputeParams params;
  params.count = checked_u32(static_cast<uint64_t>(n) * k, tag, out);
  params.reduce_size = checked_u32(static_cast<uint64_t>(group()), tag, out);
  params.matrix_n = checked_u32(n, tag, out);
  params.matrix_k = checked_u32(k, tag, out);
  params.rhs_offset = checked_item_offset(wd, wd.size(), tag, out);
  params.aux_offset = checked_item_offset(scd, scd.size(), tag, out);
  params.aux_size = checked_item_offset(bid, bid.size(), tag, out);
  params.output_offset = checked_item_offset(out, out.size(), tag, out);
  std::array<omarchy::ComputeBinding, 4> bindings{
      binding(wd), binding(scd), binding(bid), binding(out)};
  // shaders/bonsai_dequant_q1.comp maps one ROW per workgroup
  // (row = gl_WorkGroupID.x, lanes walk the row's packed bytes). The
  // generic element-count formula ceil(n*k/256) under-dispatches for
  // k < 256 and silently leaves rows 1..n-1 unwritten (zeros) — first
  // seen on hardware 2026-10-07 (G13G): n=2 k=64 produced row0 exact,
  // row1 all-zero. The shader has no grid-stride loop either, so a
  // clamped grid would drop rows >= 65535; refuse by name instead.
  if (static_cast<uint64_t>(n) > omarchy::kMaxComputeGroupCountX) {
    omarchy::unsupported(
        tag + " with more than " +
            std::to_string(omarchy::kMaxComputeGroupCountX) + " rows",
        out);
  }
  encoder.dispatch_compute(
      kernel,
      bindings,
      params,
      checked_u32(n, tag, out));
}

bool GreedyQuantizedArgmax::use_fallback(Stream s) {
  return s.device == Device::cpu;
}

// Greedy-argmax head, shaders/qmm_vec.comp QMM_VEC_GREEDY stages 0-7.
// Its exact stage IS the QmmVecQ4WordSubgroupBF16 column, so the route
// holds only where QuantizedMatmul::eval_gpu picks that kernel for the
// single decode row; elsewhere the composed fallback answers.
void GreedyQuantizedArgmax::eval_gpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  const std::string tag = name();
  auto s = stream();
  auto& encoder = omarchy::get_command_encoder(s);
  const auto& caps = encoder.device().capabilities();
  bool subgroup_ready =
      (caps.subgroup_size == 32u || caps.subgroup_size_32_wide_admitted ||
       caps.subgroup_size_32_admitted_max_wg >= 256u) &&
      (caps.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0;
  omarchy::capsim::require_backed(
      encoder.device(),
      caps,
      subgroup_ready,
      "QmmVec*Subgroup*",
      "subgroup_size==32||32-wide||pin32_wg>=256+subgroup_ops_mask[ARITHMETIC]",
      ((encoder.device().hardware_capabilities().subgroup_size == 32u ||
        encoder.device().hardware_capabilities()
            .subgroup_size_32_wide_admitted ||
        encoder.device().hardware_capabilities()
                .subgroup_size_32_admitted_max_wg >= 256u) &&
       (encoder.device().hardware_capabilities().subgroup_operations &
        VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0));
  const array& w = inputs.at(1);
  const array& x = inputs.at(0);
  uint32_t n = static_cast<uint32_t>(w.shape(0));
  uint32_t k_dim = static_cast<uint32_t>(x.shape(-1));
  // The subgroup stage's lane-per-group mapping is K = 2048-specific;
  // the non-subgroup word chain is K-generic over 64-wide groups, so
  // the word route also serves K != 2048 on subgroup-capable devices.
  // Both routes bind w and high_bits whole; where a device reports the
  // Vulkan-minimum maxStorageBufferRange a large vocab does not fit one
  // binding and the encoder would refuse the dispatch, so compose then
  // (a 128 MiB range serves n <= 104857 rows at K = 2560).
  const VkDeviceSize range_limit = caps.max_storage_buffer_range;
  const uint64_t w_bytes = static_cast<uint64_t>(n) * k_dim / 8u * 4u;
  const uint64_t plane_bytes = static_cast<uint64_t>(n) * k_dim * 3u / 32u * 4u;
  const bool bindings_fit =
      range_limit == 0u ||
      (w_bytes <= range_limit && plane_bytes <= range_limit);
  const bool prefer_word = omarchy::greedy_word_preferred(caps.device_name);
  bool subgroup_ok =
      !prefer_word && subgroup_ready && k_dim == 2048u && bindings_fit;
  bool word_ok = omarchy::q4_word_enabled() &&
      caps.storage_buffer_16bit_access && caps.shader_int16 &&
      k_dim % 64u == 0u && bindings_fit &&
      // The single-workgroup merge reads at most 256 logsumexp
      // partials, the same bound the chunked route serves.
      n <= 4096u * 256u;
  if (!subgroup_ok && !word_ok) {
    auto result = fallback_(inputs);
    settle(result);
    encoder.synchronize("greedy_argmax_fallback");
    outputs.at(0).copy_shared_buffer(result.at(0));
    outputs.at(1).copy_shared_buffer(result.at(1));
    return;
  }
  if (!subgroup_ok) {
    // DEC-46: the non-subgroup word column gets the same fused answer in
    // three dispatches (shaders/qmm_vec.comp QMM_VEC_GREEDY_WORD): op 0
    // is the lm_head GEMV itself (one row per 32-lane slot, the exact
    // single-row chain, bf16 logits to scratch); op 1 runs one workgroup
    // per 4096-element vocab chunk — a logsumexp_chunk-identical (m, s)
    // partial, an edge partial, and near-max candidates; op 2 merges the
    // partials (logsumexp_combine verbatim) and picks the lowest index
    // normalizing to bf16(max - lse). The 0xFFFFFFFF token sentinel is
    // for candidate-buffer overflow; the python head composes then.
    std::optional<array> x_temp;
    std::optional<array> w_temp;
    std::optional<array> scales_temp;
    std::optional<array> biases_temp;
    const array& x_d = ensure_dense(
        x,
        x.flags().row_contiguous && x.offset() % (8 * x.itemsize()) == 0,
        x_temp,
        encoder,
        s);
    const array& w_d =
        ensure_dense(w, w.flags().row_contiguous, w_temp, encoder, s);
    const array& scales_d = ensure_dense(
        inputs.at(2), inputs.at(2).flags().row_contiguous, scales_temp,
        encoder, s);
    const array& biases_d = ensure_dense(
        inputs.at(3), inputs.at(3).flags().row_contiguous, biases_temp,
        encoder, s);
    array& token = outputs.at(0);
    array& stats = outputs.at(1);
    token.set_data(allocate_omarchy(token.nbytes()));
    stats.set_data(allocate_omarchy(stats.nbytes()));
    auto scratch = [&](Dtype dtype, int size) {
      array a({size}, dtype, nullptr, {});
      a.set_data(allocate_omarchy(a.nbytes()));
      encoder.add_temporary(a);
      return a;
    };
    uint32_t chunks = (n + 4095u) / 4096u;
    // Candidate capacity equals the row count: candidates are emitted
    // per row, so the counter can never reach the cap and the 0xFFFFFFFF
    // overflow sentinel can never fire — the python head skips its
    // per-token device sync on that guarantee.
    uint32_t cand_cap = n;
    array logits = scratch(bfloat16, static_cast<int>(n));
    array partials = scratch(float32, static_cast<int>(chunks) * 2);
    array partial_ext = scratch(uint32, static_cast<int>(chunks) * 2);
    array candidates = scratch(uint32, static_cast<int>(cand_cap) * 2);
    array gstate = scratch(uint32, 4);
    omarchy::ComputeParams params;
    params.matrix_n = n;
    params.matrix_k = static_cast<uint32_t>(x.shape(-1));
    params.output_size = cand_cap;
    params.lhs_offset = checked_item_offset(x_d, x_d.size(), tag, token);
    params.rhs_offset = checked_item_offset(w_d, w_d.size(), tag, token);
    params.aux_offset =
        checked_item_offset(scales_d, scales_d.size(), tag, token);
    params.aux_size =
        checked_item_offset(biases_d, biases_d.size(), tag, token);
    std::array<omarchy::ComputeBinding, 11> bindings{
        binding(x_d),
        binding(w_d),
        binding(scales_d),
        binding(biases_d),
        binding(partials),
        binding(partial_ext),
        binding(candidates),
        binding(gstate),
        binding(token),
        binding(stats),
        binding(logits)};
    encoder.fill_buffer(
        binding(gstate).buffer, 0u, gstate.nbytes(), 0);
    // The logits GEMV dispatches the same vec kernel the composed
    // QuantizedMatmul picks for this contract — geometry.word on
    // subgroup parts, the plain word column elsewhere — so the logits
    // row is bit- and speed-identical; only the binding's output moves
    // to the scratch.
    omarchy::ComputeKernel gemv_kernel =
        omarchy::ComputeKernel::QmmVecQ4WordBF16;
    uint32_t gemv_groups = (n + 7u) / 8u;
    if (subgroup_ready) {
      const auto& geometry = qmm_geometry();
      // Same fallback the QMM applies: the w2 word builds need an
      // even rhs_offset (params.shape[1] is 0 for 2D w).
      if (!geometry.word_w2 || (params.rhs_offset % 2u == 0u)) {
        if (geometry.word_n_max != 0u && n > geometry.word_n_max &&
            geometry.word_wide != omarchy::ComputeKernel::Count) {
          gemv_kernel = geometry.word_wide;
          gemv_groups = (n + geometry.wide_columns - 1u) / geometry.wide_columns;
        } else {
          gemv_kernel = geometry.word;
          gemv_groups = (n + geometry.columns - 1u) / geometry.columns;
        }
        const auto& caps = encoder.device().capabilities();
        // BEY-05: the 512-thread (32 cols/WG) R2S16W2FastMidsbB1 build is the
        // default logits GEMV on G13C (batch-1, K % 512 == 0, N % 8 == 0;
        // measured on jw16 with the BLK=8 SDPA arm); elsewhere keeps the
        // R2S32/default pick. MLX_OMARCHY_LM_R2S16=0/1 overrides.
        const char* lm_r2s16_env = omarchy::env_str("MLX_OMARCHY_LM_R2S16");
        const char* lm_r2s32_env = omarchy::env_str("MLX_OMARCHY_LM_R2S32");
        const bool lm_r2s32_forced = lm_r2s32_env != nullptr &&
            lm_r2s32_env[0] != '\0' && std::strcmp(lm_r2s32_env, "0") != 0;
        const bool lm_r2s16_want =
            (lm_r2s16_env != nullptr && lm_r2s16_env[0] != '\0')
                ? (std::strcmp(lm_r2s16_env, "0") != 0)
                : !lm_r2s32_forced &&
                      caps.device_name.find("G13C") != std::string::npos;
        if (lm_r2s16_want && n >= 65536u && (params.rhs_offset % 2u == 0u) &&
            (params.matrix_k % 512u == 0u) && (n % 8u == 0u) &&
            x.size() == static_cast<size_t>(params.matrix_k) &&
            encoder.device().hardware_capabilities().subgroup_size == 32u &&
            caps.max_compute_work_group_invocations >= 512u &&
            caps.max_compute_work_group_size[0] >= 512u) {
          gemv_kernel =
              omarchy::ComputeKernel::QmmVecQ4WordSubgroupBF16R2S16W2FastMidsbB1;
          gemv_groups = (n + 31u) / 32u;
        }
        const bool lm_r2s32_want =
            (lm_r2s32_env != nullptr && lm_r2s32_env[0] != '\0')
                ? (std::strcmp(lm_r2s32_env, "0") != 0)
                : omarchy::qmm_lm_r2s32_default(caps.device_name);
        // R2S32W2's 1024-lane workgroup is over the 512-lane bound the
        // 32-pin admission was derived at: native-32 only, checked on
        // hardware truth so a simulated subgroup_size cannot arm it.
        if (lm_r2s32_want && !lm_r2s16_want && n >= 65536u &&
            (params.rhs_offset % 2u == 0u) &&
            encoder.device().hardware_capabilities().subgroup_size == 32u &&
            caps.max_compute_work_group_invocations >= 1024u &&
            caps.max_compute_work_group_size[0] >= 1024u) {
          const bool lm_fo = (static_cast<uint32_t>(x.shape(-1)) % 512u == 0u) &&
              (n % 8u == 0u) &&
              omarchy::qmm_g14c_fast_only_default_part(caps.device_name);
          const char* lmb1_env = omarchy::env_str("MLX_OMARCHY_LM_B1");
          const bool lmb1_allow =
              (lmb1_env == nullptr || lmb1_env[0] == '\0' ||
               std::strcmp(lmb1_env, "0") != 0);
          if (lm_fo && lmb1_allow) {
            gemv_kernel = omarchy::ComputeKernel::
                QmmVecQ4WordSubgroupBF16R2S32W2FastB1;
          } else {
            gemv_kernel = lm_fo
                ? omarchy::ComputeKernel::QmmVecQ4WordSubgroupBF16R2S32W2Fast
                : omarchy::ComputeKernel::QmmVecQ4WordSubgroupBF16R2S32W2;
          }
          gemv_groups = (n + 63u) / 64u;
        }
      } else {
        gemv_kernel = omarchy::ComputeKernel::QmmVecQ4WordSubgroupBF16;
      }
    }
    omarchy::ComputeParams gemv_params;
    gemv_params.count = n;
    gemv_params.operation = 4u;    // bits: the vec kernels read it there
    gemv_params.reduce_size = 64u; // group size
    gemv_params.output_size = n;
    gemv_params.lhs_offset = params.lhs_offset;
    gemv_params.rhs_offset = params.rhs_offset;
    gemv_params.aux_offset = params.aux_offset;
    gemv_params.aux_size = params.aux_size;
    gemv_params.matrix_m = 1u;
    gemv_params.matrix_n = n;
    gemv_params.matrix_k = params.matrix_k;
    gemv_params.shape[0] = 1u;
    // 2D operands broadcast across the batch: shape[1]/shape[2] stay 0;
    // flags bit 0 stays clear for the transposed weight.
    std::array<omarchy::ComputeBinding, 5> gemv_bindings{
        binding(x_d),
        binding(w_d),
        binding(scales_d),
        binding(biases_d),
        binding(logits)};
    encoder.dispatch_compute(
        gemv_kernel,
        gemv_bindings,
        gemv_params,
        gemv_groups,
        1u,
        1u);
    params.operation = 1u;
    encoder.dispatch_compute(
        omarchy::ComputeKernel::QmmVecGreedyWordBF16,
        bindings,
        params,
        chunks,
        1u,
        1u);
    params.operation = 2u;
    encoder.dispatch_compute(
        omarchy::ComputeKernel::QmmVecGreedyWordBF16,
        bindings,
        params,
        1u,
        1u,
        1u);
    return;
  }
  // MLX_OMARCHY_GREEDY_PRUNE_TEST (qualification only): "full" forces the
  // full exact path, "keep" keeps every row as a survivor.
  static const uint32_t test_flags = [] {
    const char* env = omarchy::env_str("MLX_OMARCHY_GREEDY_PRUNE_TEST");
    if (env == nullptr) {
      return 0u;
    }
    return std::strcmp(env, "full") == 0 ? 1u
        : std::strcmp(env, "keep") == 0  ? 2u
                                         : 0u;
  }();
  std::optional<array> x_temp;
  std::optional<array> w_temp;
  std::optional<array> scales_temp;
  std::optional<array> biases_temp;
  std::optional<array> plane_temp;
  // The Q4 word column reads x as uvec4: a 16-byte-aligned dense row.
  const array& x_d = ensure_dense(
      x,
      x.flags().row_contiguous && x.offset() % (8 * x.itemsize()) == 0,
      x_temp,
      encoder,
      s);
  const array& w_d =
      ensure_dense(w, w.flags().row_contiguous, w_temp, encoder, s);
  const array& scales_d = ensure_dense(
      inputs.at(2), inputs.at(2).flags().row_contiguous, scales_temp,
      encoder, s);
  const array& biases_d = ensure_dense(
      inputs.at(3), inputs.at(3).flags().row_contiguous, biases_temp,
      encoder, s);
  const array& plane_d = ensure_dense(
      inputs.at(4), inputs.at(4).flags().row_contiguous, plane_temp,
      encoder, s);
  array& token = outputs.at(0);
  array& stats = outputs.at(1);
  token.set_data(allocate_omarchy(token.nbytes()));
  stats.set_data(allocate_omarchy(stats.nbytes()));
  auto scratch = [&](Dtype dtype, int size) {
    array a({size}, dtype, nullptr, {});
    a.set_data(allocate_omarchy(a.nbytes()));
    encoder.add_temporary(a);
    return a;
  };
  array state = scratch(uint32, 128);
  array bounds = scratch(float32, static_cast<int>(n));
  array survivors = scratch(uint32, static_cast<int>(n));
  array row_values = scratch(float32, static_cast<int>(n));
  omarchy::ComputeParams params;
  params.matrix_n = n;
  params.matrix_k = static_cast<uint32_t>(x.shape(-1));
  params.lhs_offset = checked_item_offset(x_d, x_d.size(), tag, token);
  params.rhs_offset = checked_item_offset(w_d, w_d.size(), tag, token);
  params.aux_offset =
      checked_item_offset(scales_d, scales_d.size(), tag, token);
  params.aux_size = checked_item_offset(biases_d, biases_d.size(), tag, token);
  params.rhs_size = checked_item_offset(plane_d, plane_d.size(), tag, token);
  params.flags = test_flags;
  std::array<omarchy::ComputeBinding, 11> bindings{
      binding(x_d),
      binding(w_d),
      binding(scales_d),
      binding(biases_d),
      binding(plane_d),
      binding(token),
      binding(state),
      binding(bounds),
      binding(survivors),
      binding(row_values),
      binding(stats)};
  // MLX_OMARCHY_GREEDY_FUSE=1: the eight stages collapse to three
  // dispatches (qmm_vec.comp stages 8-10: prologue+bounds+candidates,
  // prune+exact+select, flagged full). Cross-stage state is zeroed by a
  // fill so the same-dispatch atomics start deterministic; each merged
  // stage's last workgroup runs the single-workgroup epilogue inline.
  const bool fused_stages =
      omarchy::env_flag("MLX_OMARCHY_GREEDY_FUSE");
  if (fused_stages) {
    encoder.fill_buffer(binding(state).buffer, 0u, state.nbytes(), 0);
    const std::array<uint32_t, 3> fused_groups{
        (n + 127u) / 128u, (n + 255u) / 256u, 256u};
    for (uint32_t i = 0; i < fused_groups.size(); ++i) {
      params.operation = 8u + i;
      encoder.dispatch_compute(
          omarchy::ComputeKernel::QmmVecGreedyBF16,
          bindings,
          params,
          fused_groups[i],
          1u,
          1u);
    }
    return;
  }
  // Stage group counts: prologue 1; bounds 128 rows per workgroup;
  // candidates and survivors 64 x 8 columns in flight; compact 256 rows
  // per workgroup; select 1; full rows 256 x 8 in flight (flagged tokens
  // only); full select 1.
  const std::array<uint32_t, 8> groups{
      1u, (n + 127u) / 128u, 64u, (n + 255u) / 256u, 64u, 1u, 256u, 1u};
  for (uint32_t stage = 0; stage < groups.size(); ++stage) {
    params.operation = stage;
    encoder.dispatch_compute(
        omarchy::ComputeKernel::QmmVecGreedyBF16,
        bindings,
        params,
        groups[stage],
        1u,
        1u);
  }
}


namespace {

// Wave 9: fused fast-op kernels. Every kernel mirrors the exact fallback
// algebra in mlx/fast.cpp; per-row statistics reduce in shared memory with
// float32 arithmetic for every storage dtype.

void require_norm_input(
    const std::string& tag,
    const array& x,
    array& out,
    omarchy::CommandEncoder& encoder) {
  require_float_dtype(tag, x, out, encoder);
  if (!x.flags().row_contiguous) {
    omarchy::unsupported("non-contiguous " + tag, out);
  }
}

void require_norm_parameter(
    const std::string& tag,
    const array& parameter,
    size_t row_length,
    array& out) {
  if (!parameter.flags().row_contiguous) {
    omarchy::unsupported("non-contiguous " + tag, out);
  }
  if (
      parameter.dtype() != out.dtype() ||
      !(parameter.size() == 1 || parameter.shape(-1) == row_length)) {
    omarchy::unsupported(tag + " parameter shape", out);
  }
}

// A weightless VJP writes a scalar zero, the upstream zeros_like(w) form.
void zero_fill(array& out) {
  out.set_data(allocate_omarchy(out.nbytes()));
  if (out.size() != 0) {
    std::memset(out.data<uint8_t>(), 0, out.nbytes());
  }
}

omarchy::ComputeParams norm_params(
    const array& x,
    size_t row_length,
    float eps,
    const std::string& tag,
    array& out) {
  omarchy::ComputeParams params;
  params.count = checked_u32(x.size(), tag, out);
  params.reduce_size = checked_u32(row_length, tag, out);
  params.output_size = checked_u32(x.size() / row_length, tag, out);
  params.lhs_offset = checked_item_offset(x, x.size(), tag, out);
  params.alpha = eps;
  return params;
}

} // namespace
bool CrossEntropy::use_fallback(Stream s) {
  // Issue 1023: the fused Vulkan kernel is unreachable on a CPU stream,
  // so the old unconditional false left mlx core's bare NYI as the only
  // outcome. The composed fallback's ingredients all run on CPU.
  return s.device == Device::cpu;
}

void CrossEntropy::eval_gpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  const std::string tag = name();
  array& out = outputs.at(0);
  const array& in_x = inputs.at(0);
  const array& in_y = inputs.at(1);
  auto s = stream();
  auto& encoder = omarchy::get_command_encoder(s);
  std::optional<array> x_temp;
  std::optional<array> y_temp;
  const array& x =
      ensure_dense(in_x, in_x.flags().row_contiguous, x_temp, encoder, s);
  const array& y =
      ensure_dense(in_y, in_y.flags().row_contiguous, y_temp, encoder, s);
  require_float_dtype(tag, x, x, encoder);
  if (out.dtype() != float32) {
    omarchy::unsupported(tag + " output dtype", out);
  }
  if (y.dtype() != int32) {
    omarchy::unsupported(tag + " targets dtype", out);
  }
  size_t row_length = x.shape(-1);
  out.set_data(allocate_omarchy(out.nbytes()));
  if (out.size() == 0) {
    return;
  }
  // loss = lse - score per row, one fused row kernel; the output is always
  // float32, matching the upstream astype(loss, float32).
  auto params = norm_params(x, row_length, 0.0f, tag, out);
  params.rhs_offset = checked_item_offset(y, y.size(), tag, out);
  params.output_offset = checked_item_offset(out, out.size(), tag, out);
  std::array<omarchy::ComputeBinding, 3> bindings{
      binding(x), binding(y), binding(out)};
  auto kernel = select_float_kernel(
      x.dtype(),
      omarchy::ComputeKernel::CrossEntropyF32,
      omarchy::ComputeKernel::CrossEntropyF16,
      omarchy::ComputeKernel::CrossEntropyBF16);
  encoder.dispatch_compute(
      kernel,
      bindings,
      params,
      std::min(params.output_size, omarchy::kMaxComputeGroupCountX));
}

bool RMSNorm::use_fallback(Stream s) {
  // Issue 1023: the fused Vulkan kernel is unreachable on a CPU stream,
  // so the old unconditional false left mlx core's bare NYI as the only
  // outcome. The composed fallback's ingredients all run on CPU.
  return s.device == Device::cpu;
}
void RMSNorm::eval_gpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  const std::string tag = name();
  array& out = outputs.at(0);
  const array& in_x = inputs.at(0);
  const array& in_w = inputs.at(1);
  auto s = stream();
  auto& encoder = omarchy::get_command_encoder(s);
  std::optional<array> x_temp;
  std::optional<array> w_temp;
  const array& x =
      ensure_dense(in_x, in_x.flags().row_contiguous, x_temp, encoder, s);
  const array& w =
      ensure_dense(in_w, in_w.flags().row_contiguous, w_temp, encoder, s);
  require_norm_input(tag, x, out, encoder);
  require_norm_parameter(tag, w, x.shape(-1), out);
  size_t row_length = x.shape(-1);
  out.set_data(allocate_omarchy(out.nbytes()));
  if (out.size() == 0) {
    return;
  }
  auto params = norm_params(x, row_length, eps_, tag, out);
  params.rhs_offset = checked_item_offset(w, w.size(), tag, out);
  params.output_offset = checked_item_offset(out, out.size(), tag, out);
  params.lhs_size = checked_u32(w.size(), tag, out);
  std::array<omarchy::ComputeBinding, 4> bindings{
      binding(x), binding(w), binding(w), binding(out)};
  omarchy::ComputeKernel kernel;
  if (out.dtype() == float16 &&
      omarchy::fused_trio_enabled(encoder.device())) {
    // Trio pipeline: the near-copied RMS row body on the shared decode
    // pipeline (params.matrix_n 0 is the norm mode).
    kernel = omarchy::ComputeKernel::FastTrioNormF16;
  } else {
    kernel = select_float_kernel(
        out.dtype(),
        omarchy::ComputeKernel::FastRmsNormF32,
        omarchy::ComputeKernel::FastRmsNormF16,
        omarchy::ComputeKernel::FastRmsNormBF16);
    if (out.dtype() == bfloat16 &&
        apple_norm_enabled(
            encoder.device(), row_length, x.size() / row_length)) {
      kernel = omarchy::ComputeKernel::FastRmsNormAppleBF16;
      // M2D-1 screens: the 128-lane build (same reduction tree, four
      // subgroups) is opt-in for the 128- vs 256-thread screen;
      // MLX_OMARCHY_NORM_VECIO=0 forces the per-element IO path (the
      // packed uvec4/word paths are bit-identical by construction).
      if (omarchy::env_flag("MLX_OMARCHY_NORM_WG128")) {
        kernel = omarchy::ComputeKernel::FastRmsNormAppleBF16WG128;
      }
      if (omarchy::env_str("MLX_OMARCHY_NORM_VECIO") != nullptr &&
          !omarchy::env_flag("MLX_OMARCHY_NORM_VECIO")) {
        params.flags |= 1u;
      }
    }
  }
  encoder.dispatch_compute(
      kernel,
      bindings,
      params,
      std::min(params.output_size, omarchy::kMaxComputeGroupCountX));
}

bool RMSNormGated::use_fallback(Stream s) {
  // Issue 1023: the fused Vulkan kernel is unreachable on a CPU stream,
  // so the old unconditional false left mlx core's bare NYI as the only
  // outcome. The composed fallback's ingredients all run on CPU.
  return s.device == Device::cpu;
}

// Fused GDN decode chain epilogue: rms_norm + silu(gate)*normed in one
// dispatch (mode 0). Bit-exact to the composed
// FastRmsNorm(Apple)BF16 -> CastBF16F32 x2 -> FusedChainF32(sigmoid,mul,mul)
// -> CastF32BF16 sequence because both paths pick the same row reduction
// through apple_norm_enabled() and every intermediate the composed path
// rounds to bf16 is rounded identically here; see fast_norm_gated.comp.
void RMSNormGated::eval_gpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  const std::string tag = name();
  array& out = outputs.at(0);
  const array& in_x = inputs.at(0);
  const array& in_gate = inputs.at(1);
  const array& in_w = inputs.at(2);
  auto s = stream();
  auto& encoder = omarchy::get_command_encoder(s);
  std::optional<array> x_temp;
  std::optional<array> gate_temp;
  std::optional<array> w_temp;
  const array& x =
      ensure_dense(in_x, in_x.flags().row_contiguous, x_temp, encoder, s);
  const array& gate = ensure_dense(
      in_gate, in_gate.flags().row_contiguous, gate_temp, encoder, s);
  const array& w =
      ensure_dense(in_w, in_w.flags().row_contiguous, w_temp, encoder, s);
  require_norm_input(tag, x, out, encoder);
  require_norm_parameter(tag, w, x.shape(-1), out);
  if (out.dtype() != bfloat16) {
    omarchy::unsupported(tag + " output dtype", out);
  }
  if (gate.shape() != x.shape() || gate.dtype() != x.dtype()) {
    omarchy::unsupported(tag + " gate shape/dtype", out);
  }
  size_t row_length = x.shape(-1);
  out.set_data(allocate_omarchy(out.nbytes()));
  if (out.size() == 0) {
    return;
  }
  auto params = norm_params(x, row_length, eps_, tag, out);
  params.operation = 0u;
  params.rhs_offset = checked_item_offset(w, w.size(), tag, out);
  params.output_offset = checked_item_offset(out, out.size(), tag, out);
  params.lhs_size = checked_u32(w.size(), tag, out);
  params.aux_offset = checked_item_offset(gate, gate.size(), tag, out);
  std::array<omarchy::ComputeBinding, 4> bindings{
      binding(x), binding(w), binding(gate), binding(out)};
  const bool apple_norm = apple_norm_enabled(
      encoder.device(), row_length, out.size() / row_length);
  encoder.dispatch_compute(
      apple_norm ? omarchy::ComputeKernel::FastNormGatedOnlyAppleBF16
                 : omarchy::ComputeKernel::FastNormGatedOnlyBF16,
      bindings,
      params,
      std::min(params.output_size, omarchy::kMaxComputeGroupCountX));
}

bool RMSNormScaled::use_fallback(Stream s) {
  // Issue 1023: the fused Vulkan kernel is unreachable on a CPU stream,
  // so the old unconditional false left mlx core's bare NYI as the only
  // outcome. The composed fallback's ingredients all run on CPU.
  return s.device == Device::cpu;
}

// Fused rms_norm + scalar multiply (mode 1): replaces
// FastRmsNorm(Apple)BF16 + ElementwiseBF16(mul) with the bf16-rounded scalar
// the graph's promote cast materializes; the shader re-rounds
// params.beta with the same RNE, so no scalar buffer is bound.
void RMSNormScaled::eval_gpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  const std::string tag = name();
  array& out = outputs.at(0);
  const array& in_x = inputs.at(0);
  const array& in_w = inputs.at(1);
  auto s = stream();
  auto& encoder = omarchy::get_command_encoder(s);
  std::optional<array> x_temp;
  std::optional<array> w_temp;
  const array& x =
      ensure_dense(in_x, in_x.flags().row_contiguous, x_temp, encoder, s);
  const array& w =
      ensure_dense(in_w, in_w.flags().row_contiguous, w_temp, encoder, s);
  require_norm_input(tag, x, out, encoder);
  require_norm_parameter(tag, w, x.shape(-1), out);
  if (out.dtype() != bfloat16) {
    omarchy::unsupported(tag + " output dtype", out);
  }
  size_t row_length = x.shape(-1);
  out.set_data(allocate_omarchy(out.nbytes()));
  if (out.size() == 0) {
    return;
  }
  auto params = norm_params(x, row_length, eps_, tag, out);
  params.operation = 1u;
  params.beta = scale_;
  params.rhs_offset = checked_item_offset(w, w.size(), tag, out);
  params.output_offset = checked_item_offset(out, out.size(), tag, out);
  params.lhs_size = checked_u32(w.size(), tag, out);
  std::array<omarchy::ComputeBinding, 4> bindings{
      binding(x), binding(w), binding(out), binding(out)};
  const bool apple_norm = apple_norm_enabled(
      encoder.device(), row_length, out.size() / row_length);
  encoder.dispatch_compute(
      apple_norm ? omarchy::ComputeKernel::FastNormGatedAppleBF16
                 : omarchy::ComputeKernel::FastNormGatedBF16,
      bindings,
      params,
      std::min(params.output_size, omarchy::kMaxComputeGroupCountX));
}

// GDN decode conv: the state++x concatenation folds into the conv read.
// Bit-exact to CopyGeneral x2 (Concatenate) -> ConvBF16 because the
// concatenation is value-transparent and the tap accumulation is the
// conv.comp body verbatim; the carry-out state moves as raw bits. See
// gdn_conv_decode.comp.
void GdnConvUpdate::eval_gpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  const std::string tag = name();
  auto s = stream();
  auto& encoder = omarchy::get_command_encoder(s);
  array in_state = inputs.at(0);
  array in_x = inputs.at(1);
  array in_w = inputs.at(2);
  // Materialize any non-row-contiguous input into a dense temporary.
  // Row-contiguous inputs may carry a nonzero storage offset (sibling
  // GEMV member views): the decode kernel honors lhs/rhs/aux offsets.
  bool any_strided = false;
  for (const auto& x : inputs) {
    any_strided = any_strided || !x.flags().row_contiguous;
  }
  if (any_strided) {
    std::vector<array> dense;
    dense.reserve(inputs.size());
    for (const auto& x : inputs) {
      if (x.flags().row_contiguous) {
        dense.push_back(x);
      } else {
        dense.push_back(contiguous_copy_gpu(x, s));
        encoder.add_temporary(dense.back());
      }
    }
    in_state = dense[0];
    in_x = dense[1];
    in_w = dense[2];
  }
  array& out = outputs.at(0);
  array& state_out = outputs.at(1);
  if (in_x.shape(1) != 1 || in_state.shape(1) != in_w.shape(1) - 1 ||
      in_state.shape(0) != in_x.shape(0) ||
      in_state.shape(2) != in_x.shape(2) || in_w.shape(0) != in_x.shape(2) ||
      in_w.shape(2) != 1 || in_state.dtype() != bfloat16 ||
      in_x.dtype() != bfloat16 || in_w.dtype() != bfloat16 ||
      out.dtype() != bfloat16 || state_out.dtype() != bfloat16) {
    omarchy::unsupported(tag + " shape/dtype", out);
  }
  const int B = in_x.shape(0);
  const int C = in_x.shape(2);
  // MLX conv weight layout: [C_out, K, C_in/groups].
  const int K = in_w.shape(1);
  out.set_data(allocate_omarchy(out.nbytes()));
  state_out.set_data(allocate_omarchy(state_out.nbytes()));
  if (out.size() == 0) {
    return;
  }
  omarchy::ComputeParams params;
  params.count = checked_u32(static_cast<size_t>(B) * C, tag, out);
  params.operation = checked_u32(K, tag, out);
  params.lhs_size = checked_u32(K - 1, tag, out);
  params.reduce_size = checked_u32(C, tag, out);
  params.lhs_offset = checked_item_offset(in_state, in_state.size(), tag, out);
  params.rhs_offset = checked_item_offset(in_x, in_x.size(), tag, out);
  params.aux_offset = checked_item_offset(in_w, in_w.size(), tag, out);
  params.output_offset = checked_item_offset(out, out.size(), tag, out);
  params.in_strides[0] =
      checked_item_offset(state_out, state_out.size(), tag, out);
  if (activates()) {
    params.flags |= 1u;
  }
  if (qk_key_dim() > 0) {
    // F4: the q/k rms_norm_scaled pair folds into the kernel epilogue. Each
    // workgroup owns two adjacent 128-channel halves; a half stays inside
    // one conv row exactly when reduce_size is a multiple of 128, q/k
    // boundaries align when qk_key_dim is a multiple of 128, and one
    // grid-stride iteration holds when count is a multiple of 256.
    // scripts/patch-mlx-lm-qknorm.py routes key_dim % 256 == 0 with
    // B*C % 256 == 0 and does not constrain C % 256, so C % 256 == 128
    // (e.g. key_dim 256 + value 128) must run, not refuse. Refuse
    // unsupported geometry rather than skip the epilogue.
    if (qk_key_dim() % 128 != 0 || params.reduce_size % 128u != 0u ||
        params.count % 256u != 0u) {
      omarchy::unsupported(tag + " qk-norm epilogue geometry", out);
    }
    params.flags |= 2u;
    params.rhs_size = checked_u32(static_cast<size_t>(qk_key_dim()), tag, out);
    params.matrix_m = std::bit_cast<uint32_t>(qk_scale_q());
    params.matrix_n = std::bit_cast<uint32_t>(qk_scale_k());
    params.matrix_k = std::bit_cast<uint32_t>(qk_eps());
  }
  std::array<omarchy::ComputeBinding, 5> bindings{
      binding(in_state),
      binding(in_x),
      binding(in_w),
      binding(out),
      binding(state_out)};
  uint32_t groups = (params.count + 255u) / 256u;
  // The fused epilogue reproduces the composed rms_norm pair at the 128-wide
  // q/k halves; apple_norm_shape_selected() serves 128 from the deployed
  // kernels, so the epilogue follows it to keep fused == composed.
  const bool apple_norm =
      qk_key_dim() > 0 &&
      apple_norm_enabled(encoder.device(), size_t{128}, size_t{params.count});
  encoder.dispatch_compute(
      apple_norm ? omarchy::ComputeKernel::GdnConvDecodeAppleBF16
                 : omarchy::ComputeKernel::GdnConvDecodeBF16,
      bindings,
      params,
      std::min(groups, omarchy::kMaxComputeGroupCountX),
      1,
      1);
}

// Fused GDN decode conv + gated-delta step (fast::gdn_conv_delta_update,
// MLX_OMARCHY_GDN_CONV_DELTA). One dispatch of gated_delta_decode_perrow_pf.comp
// -DGDN_CONV_FUSED replaces GdnConvDecodeBF16 + the untiled prefetch delta
// kernel; the conv, SiLU and q/k norm statements are gdn_conv_decode.comp's and
// the delta body is the unfused kernel's, so the bytes must match the pair.
// That only holds where the unfused route would pick the same delta kernel, so
// this mirrors GatedDeltaUpdate::eval_gpu's choice for the one geometry the op
// covers (decode, raw gates, bf16 A_log, equal head counts, no mask) and runs
// the composed fallback everywhere else (the same pattern as the VJP).
bool GdnConvDeltaUpdate::f32_a_log_supported(Stream s) {
  if (s.device != Device::gpu ||
      decode_path_override("MLX_OMARCHY_GDN_PF") == 0) {
    return false;
  }
  auto& dev = omarchy::device(s.device.index);
  const auto& caps = dev.capabilities();
  const char* gdn_coal_env = omarchy::env_str("MLX_OMARCHY_GDN_COALESCED");
  const bool gdn_coal_want = (gdn_coal_env != nullptr && gdn_coal_env[0] != '\0')
      ? (std::strcmp(gdn_coal_env, "0") != 0)
      : omarchy::gdn_conv_coalesced_f32a_default(caps.device_name);
  if (!gdn_coal_want || dev.compute().binding_limit() < 13u) {
    return false;
  }
  constexpr VkSubgroupFeatureFlags kGdnSgFeatures =
      VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
      VK_SUBGROUP_FEATURE_SHUFFLE_BIT |
      VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT;
  return (caps.subgroup_size == 32u ||
          caps.subgroup_size_32_admitted_max_wg >= 1024u) &&
      (caps.subgroup_operations & kGdnSgFeatures) == kGdnSgFeatures &&
      caps.max_compute_work_group_invocations >= 1024u &&
      caps.max_compute_work_group_size[0] >= 1024u;
}

void GdnConvDeltaUpdate::eval_gpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  const std::string tag = name();
  auto s = stream();
  auto& encoder = omarchy::get_command_encoder(s);
  // Inputs: conv state, qkv row, conv weight, a, b, A_log, dt_bias, recurrent state, and optionally the
  // gate z and the norm weight (then output 0 is rms_norm_gated(delta output, z, weight)).
  // Outputs: delta output, recurrent state out, conv carry-out state.
  const bool with_norm = inputs.size() == 10;
  auto* ba_fold = omarchy::find_gdn_inproj_ba_fold(outputs.at(0));
  const int B = inputs.at(1).shape(0);
  const int C = inputs.at(1).shape(2);
  const int K = inputs.at(2).shape(1);
  const int Hv = inputs.at(3).shape(2);
  const int Hk = key_dim() / 128;
  const bool equal_heads = Hv == Hk;
  const uint32_t dk = 128;
  // The unfused route's kernel choice (GatedDeltaUpdate::eval_gpu), restated for this geometry.
  const std::string& device_name = encoder.device().capabilities().device_name;
  const bool tile_on = gdn_decode_tile_enabled(encoder);
  const bool bf16a_untiled_default =
      decode_path_override("MLX_OMARCHY_GDN_DECODE_TILE") < 0 &&
      omarchy::gdn_bf16a_untiled_default(device_name, Hk, Hv);
  const bool gdn_pf_env = decode_path_override("MLX_OMARCHY_GDN_PF") != 0;
  array h0 = inputs.at(7);
  auto check_dense_inputs = [&](bool skip_ba) {
    for (size_t i = 0; i < inputs.size(); ++i) {
      if (skip_ba && (i == 3 || i == 4)) {
        continue;
      }
      if (!inputs[i].flags().row_contiguous) {
        return false;
      }
    }
    return true;
  };
  bool dense_inputs = check_dense_inputs(ba_fold != nullptr);
  const uint32_t h0_offset = dense_inputs
      ? checked_item_offset(h0, h0.size(), tag, outputs.at(0))
      : 0u;
  bool gdn_pf = gdn_pf_env && dense_inputs && (h0_offset % 4u) == 0u;
  bool decode_tile = tile_on && !(bf16a_untiled_default && gdn_pf);
  const bool apple_norm = apple_norm_enabled(encoder.device(), size_t{128}, size_t{static_cast<size_t>(B) * C});
  const bool a_log_f32 = inputs.at(5).dtype() == float32;
  const char* gdn_coal_env = omarchy::env_str("MLX_OMARCHY_GDN_COALESCED");
  const bool gdn_coal_set = gdn_coal_env != nullptr && gdn_coal_env[0] != '\0';
  const bool gdn_coal_want = gdn_coal_set
      ? (std::strcmp(gdn_coal_env, "0") != 0)
      : (a_log_f32 ? omarchy::gdn_conv_coalesced_f32a_default(device_name)
                   : omarchy::gdn_conv_coalesced_default(device_name, Hk, Hv));
  const auto& gdn_caps = encoder.device().capabilities();
  constexpr VkSubgroupFeatureFlags kGdnSgFeatures =
      VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
      VK_SUBGROUP_FEATURE_SHUFFLE_BIT |
      VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT;
  const bool gdn_coal_sg32_ok = gdn_coal_want && with_norm && dk == 128u &&
      (gdn_caps.subgroup_size == 32u ||
       gdn_caps.subgroup_size_32_admitted_max_wg >= 1024u) &&
      (gdn_caps.subgroup_operations & kGdnSgFeatures) == kGdnSgFeatures &&
      gdn_caps.max_compute_work_group_invocations >= 1024u &&
      gdn_caps.max_compute_work_group_size[0] >= 1024u;
  const auto whole_zero_dense = [](const array& a) {
    return a.data_shared_ptr() != nullptr && a.flags().row_contiguous &&
        a.offset() == 0 && a.size() == a.data_size();
  };
  bool use_ba_fold = false;
  if (ba_fold != nullptr) {
    // GdnConvDeltaUpdate always runs in raw-gates mode (flag bit 8 set below);
    // verify the coalesced Sg32 kernel + 18-binding + aligned-x contract before
    // adopting, and replay the skipped a/b QuantizedMatmul nodes on any miss.
    const bool base_ok = B == 1 && K == 4 && gdn_pf && !apple_norm &&
        (a_log_f32 ? gdn_coal_sg32_ok
                   : (equal_heads ? decode_tile == false : true));
    const bool ba_ok = base_ok && with_norm && gdn_coal_sg32_ok &&
        encoder.device().compute().binding_limit() >= 18u &&
        ba_fold->x.data_shared_ptr() != nullptr &&
        ba_fold->x.flags().row_contiguous &&
        ba_fold->x.offset() % (8 * ba_fold->x.itemsize()) == 0 &&
        ba_fold->k > 0u && (ba_fold->k % 512u) == 0u &&
        ba_fold->hv == static_cast<uint32_t>(Hv) &&
        whole_zero_dense(ba_fold->w_a) && whole_zero_dense(ba_fold->s_a) &&
        whole_zero_dense(ba_fold->b_a) && whole_zero_dense(ba_fold->w_b) &&
        whole_zero_dense(ba_fold->s_b) && whole_zero_dense(ba_fold->b_b);
    if (ba_ok) {
      use_ba_fold = true;
    } else {
      omarchy::replay_gdn_inproj_ba_fold(outputs.at(0), s);
      ba_fold = nullptr;
      dense_inputs = check_dense_inputs(false);
      gdn_pf = gdn_pf_env && dense_inputs && (h0_offset % 4u) == 0u;
      decode_tile = tile_on && !(bf16a_untiled_default && gdn_pf);
    }
  }
  // Equal heads: the fused kernel must byte-match the unfused pair, so it only runs where the
  // unfused route picks the same untiled prefetch delta kernel. Unequal heads: the GQA fused
  // variant is the only fused build and the unfused route's kernel choice does not bind it.
  // f32 A_log (Qwen3.5-9B): handled exclusively by the coalesced Sg32 fused conv+delta+norm kernel.
  const bool supported = B == 1 && K == 4 && gdn_pf && !apple_norm &&
      (a_log_f32 ? gdn_coal_sg32_ok
                 : (equal_heads ? decode_tile == false : true)) &&
      encoder.device().compute().binding_limit() >= (with_norm ? 13u : 11u);
  if (!supported) {
    auto result = fallback_(inputs);
    settle(result);
    encoder.synchronize("gdn_conv_delta_fallback");
    for (int i = 0; i < 3; ++i) {
      outputs.at(i).copy_shared_buffer(result.at(i));
    }
    return;
  }
  array in_state = inputs.at(0);
  array in_x = inputs.at(1);
  array in_w = inputs.at(2);
  array a_in = inputs.at(3);
  array b_in = inputs.at(4);
  array A_log = inputs.at(5);
  array dt_bias = inputs.at(6);
  array& out = outputs.at(0);
  array& hf = outputs.at(1);
  array& conv_state_out = outputs.at(2);
  // The recurrent-state output and the conv carry-out are fresh allocations, never
  // aliases of the inputs: other workgroups keep reading the old conv state while
  // the channel's owner writes the new one.
  out.set_data(allocate_omarchy(out.nbytes()));
  hf.set_data(allocate_omarchy(hf.nbytes()));
  conv_state_out.set_data(allocate_omarchy(conv_state_out.nbytes()));
  const bool wide_default = bf16a_untiled_default &&
      omarchy::gdn_pf_wide_default(device_name, Hk, Hv);
  const char* pf_wide_env = omarchy::env_str("MLX_OMARCHY_GDN_PF_WIDE");
  const bool pf_wide_want = pf_wide_env != nullptr
      ? (pf_wide_env[0] == '1' && pf_wide_env[1] == '\0')
      : wide_default;
  const bool pf_wide = pf_wide_want && equal_heads && (dk % 32u) == 0u;
  omarchy::ComputeParams params;
  params.count = dk;
  params.operation = checked_u32(K, tag, out);
  params.lhs_size = checked_u32(K - 1, tag, out);
  params.rhs_size = checked_u32(static_cast<size_t>(key_dim()), tag, out);
  params.reduce_size = checked_u32(C, tag, out);
  params.matrix_m = dk;
  params.matrix_n = dk;
  params.matrix_k = checked_u32(static_cast<size_t>(B) * Hv, tag, out);
  params.lhs_offset = checked_item_offset(in_state, in_state.size(), tag, out);
  params.rhs_offset = checked_item_offset(in_x, in_x.size(), tag, out);
  params.aux_size = checked_item_offset(in_w, in_w.size(), tag, out);
  params.output_offset = checked_item_offset(out, out.size(), tag, out);
  params.shape[1] = h0_offset;
  params.shape[2] = checked_item_offset(hf, hf.size(), tag, out);
  params.dims = 1u;
  // Raw gates (flag bit 8): a, b, A_log, dt_bias as in the unfused dispatch; A_log and dt_bias are
  // per model head, so the shader reads head % Hv (in_strides[2]); in_strides[3] = 0 means equal heads,
  // otherwise it carries Hk and the conv prologue reads q/k channels by the key-head index.
  if (use_ba_fold) {
    params.shape[0] = ba_fold->k;
    params.aux_offset = checked_item_offset(ba_fold->x, ba_fold->x.size(), tag, out);
  } else {
    params.aux_offset = checked_item_offset(b_in, b_in.size(), tag, out);
    params.shape[0] = checked_item_offset(a_in, a_in.size(), tag, out);
  }
  params.in_strides[0] = checked_item_offset(A_log, A_log.size(), tag, out);
  if (a_log_f32) {
    params.in_strides[0] *= 2u;
    params.flags |= 512u;
  }
  params.in_strides[1] = checked_item_offset(dt_bias, dt_bias.size(), tag, out);
  params.in_strides[2] = checked_u32(Hv, tag, out);
  params.in_strides[3] = equal_heads ? 0u : checked_u32(static_cast<size_t>(Hk), tag, out);
  params.flags |= 8u;
  params.out_strides[0] = checked_item_offset(conv_state_out, conv_state_out.size(), tag, out);
  params.out_strides[1] = std::bit_cast<uint32_t>(qk_eps());
  params.out_strides[2] = std::bit_cast<uint32_t>(qk_scale_q());
  params.out_strides[3] = std::bit_cast<uint32_t>(qk_scale_k());
  array norm_gate = with_norm ? inputs.at(8) : a_in;
  array norm_weight = with_norm ? inputs.at(9) : a_in;
  if (with_norm) {
    // The epilogue's fields (see gated_delta_decode_perrow_pf.comp): gate and weight item offsets, eps.
    params.shape[3] = checked_item_offset(norm_gate, norm_gate.size(), tag, out);
    params.output_size = checked_item_offset(norm_weight, norm_weight.size(), tag, out);
    params.alpha = norm_eps();
  }
  if (use_ba_fold) {
    encoder.add_temporary(ba_fold->x);
    encoder.add_temporary(ba_fold->w_a);
    encoder.add_temporary(ba_fold->s_a);
    encoder.add_temporary(ba_fold->b_a);
    encoder.add_temporary(ba_fold->w_b);
    encoder.add_temporary(ba_fold->s_b);
    encoder.add_temporary(ba_fold->b_b);
    std::array<omarchy::ComputeBinding, 18> ba_bindings{
        binding(in_state),
        binding(in_x),
        binding(in_w),
        binding(ba_fold->x),
        binding(ba_fold->w_a),
        binding(h0),
        binding(out),
        binding(hf),
        binding(A_log),
        binding(dt_bias),
        binding(conv_state_out),
        binding(norm_gate),
        binding(norm_weight),
        binding(ba_fold->s_a),
        binding(ba_fold->b_a),
        binding(ba_fold->w_b),
        binding(ba_fold->s_b),
        binding(ba_fold->b_b)};
    omarchy::commit_gdn_inproj_ba_fold(outputs.at(0));
    encoder.dispatch_compute(
        omarchy::ComputeKernel::GatedDeltaDecodeConvNormBaBF16Sg32,
        ba_bindings,
        params,
        static_cast<uint32_t>(B * Hv),
        1,
        1);
    return;
  }
  std::array<omarchy::ComputeBinding, 13> bindings{
      binding(in_state),
      binding(in_x),
      binding(in_w),
      binding(a_in),
      binding(b_in),
      binding(h0),
      binding(out),
      binding(hf),
      binding(A_log),
      binding(dt_bias),
      binding(conv_state_out),
      binding(norm_gate),
      binding(norm_weight)};
  omarchy::ComputeKernel kernel = !equal_heads
      ? (with_norm ? omarchy::ComputeKernel::GatedDeltaDecodeConvNormBF16PfGqa
                   : omarchy::ComputeKernel::GatedDeltaDecodeConvBF16PfGqa)
      : with_norm
      ? (pf_wide ? omarchy::ComputeKernel::GatedDeltaDecodeConvNormBF16PfWide
                 : omarchy::ComputeKernel::GatedDeltaDecodeConvNormBF16Pf)
      : (pf_wide ? omarchy::ComputeKernel::GatedDeltaDecodeConvBF16PfWide
                 : omarchy::ComputeKernel::GatedDeltaDecodeConvBF16Pf);
  if (gdn_coal_sg32_ok &&
      (params.shape[1] % 4u) == 0u && (params.shape[2] % 4u) == 0u) {
    const char* sg32_fast_env = omarchy::env_str("MLX_OMARCHY_GDN_SG32_FAST");
    const bool sg32_fast = (sg32_fast_env != nullptr && sg32_fast_env[0] != '\0')
        ? (std::strcmp(sg32_fast_env, "0") != 0)
        : omarchy::gdn_conv_sg32_fast_default(device_name);
    const uint32_t hv_b = params.in_strides[2];
    const uint32_t hk_b = params.in_strides[3];
    const bool pow2_gqa = (hk_b == 0u) ||
        (hv_b != 0u && (hv_b & (hv_b - 1u)) == 0u &&
         (hk_b & (hk_b - 1u)) == 0u && hv_b >= hk_b);
    const bool sg32_fast_elig = sg32_fast && B == 1 &&
        params.operation == 4u && params.lhs_size == 3u && pow2_gqa;
    kernel = sg32_fast_elig
        ? omarchy::ComputeKernel::GatedDeltaDecodeConvNormBF16Sg32Fast
        : omarchy::ComputeKernel::GatedDeltaDecodeConvNormBF16Sg32;
  }
  encoder.dispatch_compute(
      kernel,
      std::span<const omarchy::ComputeBinding>(bindings.data(), with_norm ? 13u : 11u),
      params,
      static_cast<uint32_t>(B * Hv),
      1,
      1);
}

bool LayerNorm::use_fallback(Stream s) {
  // Issue 1023: the fused Vulkan kernel is unreachable on a CPU stream,
  // so the old unconditional false left mlx core's bare NYI as the only
  // outcome. The composed fallback's ingredients all run on CPU.
  return s.device == Device::cpu;
}

void LayerNorm::eval_gpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  const std::string tag = name();
  array& out = outputs.at(0);
  const array& in_x = inputs.at(0);
  const array& in_w = inputs.at(1);
  const array& in_b = inputs.at(2);
  auto s = stream();
  auto& encoder = omarchy::get_command_encoder(s);
  std::optional<array> x_temp;
  std::optional<array> w_temp;
  std::optional<array> b_temp;
  const array& x =
      ensure_dense(in_x, in_x.flags().row_contiguous, x_temp, encoder, s);
  const array& w =
      ensure_dense(in_w, in_w.flags().row_contiguous, w_temp, encoder, s);
  const array& b =
      ensure_dense(in_b, in_b.flags().row_contiguous, b_temp, encoder, s);
  require_norm_input(tag, x, out, encoder);
  require_norm_parameter(tag, w, x.shape(-1), out);
  require_norm_parameter(tag, b, x.shape(-1), out);
  size_t row_length = x.shape(-1);
  out.set_data(allocate_omarchy(out.nbytes()));
  if (out.size() == 0) {
    return;
  }
  auto params = norm_params(x, row_length, eps_, tag, out);
  params.rhs_offset = checked_item_offset(w, w.size(), tag, out);
  params.aux_offset = checked_item_offset(b, b.size(), tag, out);
  params.output_offset = checked_item_offset(out, out.size(), tag, out);
  params.lhs_size = checked_u32(w.size(), tag, out);
  params.aux_size = checked_u32(b.size(), tag, out);
  std::array<omarchy::ComputeBinding, 4> bindings{
      binding(x), binding(w), binding(b), binding(out)};
  auto kernel = select_float_kernel(
      out.dtype(),
      omarchy::ComputeKernel::FastLayerNormF32,
      omarchy::ComputeKernel::FastLayerNormF16,
      omarchy::ComputeKernel::FastLayerNormBF16);
  encoder.dispatch_compute(
      kernel,
      bindings,
      params,
      std::min(params.output_size, omarchy::kMaxComputeGroupCountX));
}

void RMSNormVJP::eval_gpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  const std::string tag = name();
  array& dx = outputs.at(0);
  array& dw = outputs.at(1);
  const array& in_x = inputs.at(0);
  const array& in_w = inputs.at(1);
  const array& in_g = inputs.at(2);
  auto s = stream();
  auto& encoder = omarchy::get_command_encoder(s);
  std::optional<array> x_temp;
  std::optional<array> w_temp;
  std::optional<array> g_temp;
  const array& x =
      ensure_dense(in_x, in_x.flags().row_contiguous, x_temp, encoder, s);
  const array& w =
      ensure_dense(in_w, in_w.flags().row_contiguous, w_temp, encoder, s);
  const array& g =
      ensure_dense(in_g, in_g.flags().row_contiguous, g_temp, encoder, s);
  require_norm_input(tag, x, dx, encoder);
  require_norm_parameter(tag, w, x.shape(-1), dx);
  size_t row_length = x.shape(-1);
  if (x.size() == 0) {
    dx.set_data(allocate_omarchy(dx.nbytes()));
    zero_fill(dw);
    return;
  }
  // dx = gw * n - x * mean(gw * x) * n^3, one fused row kernel.
  dx.set_data(allocate_omarchy(dx.nbytes()));
  auto params = norm_params(x, row_length, eps_, tag, dx);
  params.rhs_offset = checked_item_offset(w, w.size(), tag, dx);
  params.aux_offset = checked_item_offset(g, g.size(), tag, dx);
  params.output_offset = checked_item_offset(dx, dx.size(), tag, dx);
  params.lhs_size = checked_u32(w.size(), tag, dx);
  std::array<omarchy::ComputeBinding, 4> bindings{
      binding(x), binding(w), binding(g), binding(dx)};
  auto dx_kernel = select_float_kernel(
      dx.dtype(),
      omarchy::ComputeKernel::FastRmsNormVjpDxF32,
      omarchy::ComputeKernel::FastRmsNormVjpDxF16,
      omarchy::ComputeKernel::FastRmsNormVjpDxBF16);
  encoder.dispatch_compute(
      dx_kernel,
      bindings,
      params,
      std::min(params.output_size, omarchy::kMaxComputeGroupCountX));
  // dw = sum_rows(g * x * n); a scalar weight keeps the upstream
  // zeros_like(w) result.
  if (w.ndim() == 0) {
    zero_fill(dw);
    return;
  }
  dw.set_data(allocate_omarchy(dw.nbytes()));
  // Stage 1 scatters one row's per-column contributions per workgroup;
  // stage 2 sums the rows. A single workgroup used to loop all rows with
  // a barrier per tile, and llvmpipe stops honoring those barriers past
  // roughly a thousand row iterations (NaN dw at 8x100x1024 and up).
  array dw_partial(Shape{static_cast<int>(x.size())}, float32, nullptr, {});
  dw_partial.set_data(allocate_omarchy(dw_partial.nbytes()));
  encoder.add_temporary(dw_partial);
  auto dw_params = norm_params(x, row_length, eps_, tag, dw_partial);
  dw_params.rhs_offset = checked_item_offset(g, g.size(), tag, dw);
  dw_params.output_offset = 0;
  std::array<omarchy::ComputeBinding, 3> dw_bindings{
      binding(x), binding(g), binding(dw_partial)};
  auto dw_kernel = select_float_kernel(
      dw.dtype(),
      omarchy::ComputeKernel::FastRmsNormVjpDwF32,
      omarchy::ComputeKernel::FastRmsNormVjpDwF16,
      omarchy::ComputeKernel::FastRmsNormVjpDwBF16);
  encoder.dispatch_compute(
      dw_kernel,
      dw_bindings,
      dw_params,
      std::min(dw_params.output_size, omarchy::kMaxComputeGroupCountX));
  omarchy::ComputeParams reduce_params = dw_params;
  reduce_params.lhs_offset = 0;
  reduce_params.reduce_size = dw_params.output_size;
  reduce_params.output_size = checked_u32(row_length, tag, dw);
  reduce_params.output_offset = checked_item_offset(dw, dw.size(), tag, dw);
  std::array<omarchy::ComputeBinding, 2> reduce_bindings{
      binding(dw_partial), binding(dw)};
  auto reduce_kernel = select_float_kernel(
      dw.dtype(),
      omarchy::ComputeKernel::FastRmsNormVjpDwReduceF32,
      omarchy::ComputeKernel::FastRmsNormVjpDwReduceF16,
      omarchy::ComputeKernel::FastRmsNormVjpDwReduceBF16);
  encoder.dispatch_compute(
      reduce_kernel,
      reduce_bindings,
      reduce_params,
      std::min(
          (reduce_params.output_size + 255u) / 256u,
          omarchy::kMaxComputeGroupCountX));
}

void LayerNormVJP::eval_gpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  const std::string tag = name();
  array& dx = outputs.at(0);
  array& dw = outputs.at(1);
  array& db = outputs.at(2);
  const array& in_x = inputs.at(0);
  const array& in_w = inputs.at(1);
  const array& in_b = inputs.at(2);
  const array& in_g = inputs.at(3);
  auto s = stream();
  auto& encoder = omarchy::get_command_encoder(s);
  std::optional<array> x_temp;
  std::optional<array> w_temp;
  std::optional<array> b_temp;
  std::optional<array> g_temp;
  const array& x =
      ensure_dense(in_x, in_x.flags().row_contiguous, x_temp, encoder, s);
  const array& w =
      ensure_dense(in_w, in_w.flags().row_contiguous, w_temp, encoder, s);
  const array& b =
      ensure_dense(in_b, in_b.flags().row_contiguous, b_temp, encoder, s);
  const array& g =
      ensure_dense(in_g, in_g.flags().row_contiguous, g_temp, encoder, s);
  require_norm_input(tag, x, dx, encoder);
  require_norm_parameter(tag, w, x.shape(-1), dx);
  require_norm_parameter(tag, b, x.shape(-1), dx);
  size_t row_length = x.shape(-1);
  if (x.size() == 0) {
    dx.set_data(allocate_omarchy(dx.nbytes()));
    zero_fill(dw);
    zero_fill(db);
    return;
  }
  // dx = (wg - mean(wg)) * n - (x - mu) * mean(wg * (x - mu)) * n^3.
  dx.set_data(allocate_omarchy(dx.nbytes()));
  auto params = norm_params(x, row_length, eps_, tag, dx);
  params.rhs_offset = checked_item_offset(w, w.size(), tag, dx);
  params.aux_offset = checked_item_offset(g, g.size(), tag, dx);
  params.output_offset = checked_item_offset(dx, dx.size(), tag, dx);
  params.lhs_size = checked_u32(w.size(), tag, dx);
  std::array<omarchy::ComputeBinding, 4> bindings{
      binding(x), binding(w), binding(g), binding(dx)};
  auto dx_kernel = select_float_kernel(
      dx.dtype(),
      omarchy::ComputeKernel::FastLayerNormVjpDxF32,
      omarchy::ComputeKernel::FastLayerNormVjpDxF16,
      omarchy::ComputeKernel::FastLayerNormVjpDxBF16);
  encoder.dispatch_compute(
      dx_kernel,
      bindings,
      params,
      std::min(params.output_size, omarchy::kMaxComputeGroupCountX));
  // dw = sum_rows(g * (x - mu) * n); db = sum_rows(g) through the general
  // reduction. Scalar parameters keep the upstream zeros_like form.
  if (w.ndim() != 0) {
    dw.set_data(allocate_omarchy(dw.nbytes()));
    // Stage 1 scatters one row's per-column contributions per workgroup;
    // stage 2 sums the rows. A single workgroup used to loop all rows with
    // a barrier per tile, and llvmpipe stops honoring those barriers past
    // roughly a thousand row iterations (NaN dw at 8x100x1024 and up).
    array dw_partial(Shape{static_cast<int>(x.size())}, float32, nullptr, {});
    dw_partial.set_data(allocate_omarchy(dw_partial.nbytes()));
    encoder.add_temporary(dw_partial);
    auto dw_params = norm_params(x, row_length, eps_, tag, dw_partial);
    dw_params.rhs_offset = checked_item_offset(g, g.size(), tag, dw);
    dw_params.output_offset = 0;
    std::array<omarchy::ComputeBinding, 3> dw_bindings{
        binding(x), binding(g), binding(dw_partial)};
    auto dw_kernel = select_float_kernel(
        dw.dtype(),
        omarchy::ComputeKernel::FastLayerNormVjpDwF32,
        omarchy::ComputeKernel::FastLayerNormVjpDwF16,
        omarchy::ComputeKernel::FastLayerNormVjpDwBF16);
    encoder.dispatch_compute(
        dw_kernel,
        dw_bindings,
        dw_params,
        std::min(dw_params.output_size, omarchy::kMaxComputeGroupCountX));
    omarchy::ComputeParams reduce_params = dw_params;
    reduce_params.lhs_offset = 0;
    reduce_params.reduce_size = dw_params.output_size;
    reduce_params.output_size = checked_u32(row_length, tag, dw);
    reduce_params.output_offset = checked_item_offset(dw, dw.size(), tag, dw);
    std::array<omarchy::ComputeBinding, 2> reduce_bindings{
        binding(dw_partial), binding(dw)};
    auto reduce_kernel = select_float_kernel(
        dw.dtype(),
        omarchy::ComputeKernel::FastRmsNormVjpDwReduceF32,
        omarchy::ComputeKernel::FastRmsNormVjpDwReduceF16,
        omarchy::ComputeKernel::FastRmsNormVjpDwReduceBF16);
    encoder.dispatch_compute(
        reduce_kernel,
        reduce_bindings,
        reduce_params,
        std::min(
            (reduce_params.output_size + 255u) / 256u,
            omarchy::kMaxComputeGroupCountX));
  } else {
    zero_fill(dw);
  }
  if (b.ndim() != 0) {
    db.set_data(allocate_omarchy(db.nbytes()));
    std::vector<int> axes(g.ndim() - 1);
    std::iota(axes.begin(), axes.end(), 0);
    dispatch_reduce_general(
        tag,
        ReduceSumOperation,
        g,
        db,
        axes,
        encoder,
        select_reduce_general_kernel(g.dtype()));
  } else {
    zero_fill(db);
  }
}

void CrossEntropyVJP::eval_gpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  const std::string tag = name();
  array& out = outputs.at(0);
  const array& in_x = inputs.at(0);
  const array& in_y = inputs.at(1);
  const array& loss = inputs.at(2);
  const array& in_g = inputs.at(3);
  auto s = stream();
  auto& encoder = omarchy::get_command_encoder(s);
  std::optional<array> x_temp;
  std::optional<array> y_temp;
  std::optional<array> g_temp;
  const array& x = ensure_dense(
      in_x, in_x.flags().row_contiguous, x_temp, encoder, s);
  const array& y = ensure_dense(
      in_y, in_y.flags().row_contiguous, y_temp, encoder, s);
  const array& g = ensure_dense(
      in_g, in_g.flags().row_contiguous, g_temp, encoder, s);
  require_norm_input(tag, x, out, encoder);
  if (y.dtype() != int32) {
    omarchy::unsupported(tag + " targets dtype", out);
  }
  if (g.dtype() != float32 || loss.dtype() != float32) {
    omarchy::unsupported(tag + " cotangent dtype", out);
  }
  size_t row_length = x.shape(-1);
  out.set_data(allocate_omarchy(out.nbytes()));
  if (out.size() == 0) {
    return;
  }
  // The kernel recomputes the stable row logsumexp from the logits, so p is
  // the exact softmax probability; the loss input only rides along.
  auto params = norm_params(x, row_length, 0.0f, tag, out);
  params.rhs_offset = checked_item_offset(y, y.size(), tag, out);
  params.aux_offset = checked_item_offset(g, g.size(), tag, out);
  params.output_offset = checked_item_offset(out, out.size(), tag, out);
  std::array<omarchy::ComputeBinding, 4> bindings{
      binding(x), binding(y), binding(g), binding(out)};
  auto kernel = select_float_kernel(
      out.dtype(),
      omarchy::ComputeKernel::CrossEntropyVjpF32,
      omarchy::ComputeKernel::CrossEntropyVjpF16,
      omarchy::ComputeKernel::CrossEntropyVjpBF16);
  encoder.dispatch_compute(
      kernel,
      bindings,
      params,
      std::min(params.output_size, omarchy::kMaxComputeGroupCountX));
}

bool RoPE::use_fallback(Stream s) {
  // Issue 1023: the fused Vulkan kernel is unreachable on a CPU stream,
  // so the old unconditional false left mlx core's bare NYI as the only
  // outcome. The composed fallback's ingredients all run on CPU.
  return s.device == Device::cpu;
}

// Fused RoPE absorbs the eager composition's Sin and Cos primitives, so it
// carries their kTrigArgumentLimit gate: "A correction on
// the record", pins that a path which runs a primitive without going
// through its eval_gpu must carry that primitive's gates. The eager gate
// reduced the materialized theta tensor; this path never builds one, so the
// bound comes from the factors instead:
//
//   max|theta| <= (max_b |off_b| + (T - 1)) * |scale| * max_i |inv_freq_i|
//
// For the non-negative offsets every caller sends this is exact (the
// per-batch positions run off_b .. off_b + T - 1); mixed signs take the
// triangle inequality, which can only refuse marginally earlier, never
// later. max_i |inv_freq_i| is exactly 1.0 for base >= 1 (exp(0) = 1.0 in
// any IEEE exp), a host exp otherwise (an ulp caveat at the refusal
// boundary only), and the reciprocal of the smallest magnitude when freqs
// are given. Only the tiny offset and freqs arrays are read, behind the
// same stream-ordered synchronize trig_argument_gate documents: an
// unordered mapped read raced its own submission on hardware and returned
// recycled-page garbage.
void rope_trig_gate(
    const std::string& name,
    const array& in,
    const array& offset,
    const array* freqs,
    int dims,
    float base,
    float scale,
    const array& out) {
  Stream stream =
      out.has_primitive() ? out.primitive().stream() : default_stream(Device::gpu);
  int T = in.shape(-2);
  float worst_offset;
  if (offset.size() == 1) {
    // A scalar constructed from a host int (what an mlx_lm decode step
    // passes) is Status::available from construction with no primitive:
    // nothing on the queue can be writing it, so it is read directly.
    // Anything else may still be in flight and takes the stream-ordered
    // synchronize. is_available() is NOT the test: it promotes an
    // in-flight evaluated array with no event. Draining the queue for
    // every offset cost two host round trips per decoder layer, 48 per
    // token (receipts/2026-09-04-rope-gate-drain.md).
    bool host_constant = offset.status() == array::Status::available &&
        !offset.has_primitive();
    if (!host_constant) {
      // Mirror the vector path below: settle schedules the offset if it
      // is still unscheduled, and synchronize proves its bytes are final
      // before the mapped read.
      settle({offset});
      omarchy::get_command_encoder(stream).synchronize("rope_offset_scalar");
      // The offset may carry an async-eval event latch from the pass that
      // dispatched it - typically THIS pass, when the model graph runs
      // inside an async_eval tape (mlx_lm BatchGenerator split/decode
      // step with a padded-batch cache offset array). That latch's only
      // signaler is the owning pass's epilogue commit, still ahead of
      // this mid-tape readback, so item()'s event wait can never be
      // satisfied: the dispatching thread deadlocked until the watchdog
      // fired and the generation thread died ('Vulkan timeline counter
      // failed to advance ... target=1', the mlx_lm.server / oMLX
      // prefill serving hangs - private receipt 2026-09-19, mlx_lm server hang, 16-inch M1 Max).
      // synchronize() above proved the data is final, so drop the stale
      // latch and read.
      offset.detach_event();
    }
    worst_offset = std::abs(static_cast<float>(offset.item<int>()));
  } else if (
      offset.status() == array::Status::available && !offset.has_primitive() &&
      offset.dtype() == int32 && offset.flags().row_contiguous) {
    // A host-built per-batch offset (mx.array(list), as mlx_lm's
    // BatchKVCache stores with MLX_OMARCHY_KV_HOST_OFFSET=1) has no
    // producer on the queue, the same proof as the scalar branch: read it
    // directly instead of reducing it on the device behind a host join.
    const int32_t* values = offset.data<int32_t>();
    worst_offset = 0.0f;
    for (size_t i = 0; i < offset.size(); ++i) {
      worst_offset = std::max(worst_offset, std::abs(static_cast<float>(values[i])));
    }
  } else {
    array offset_worst =
        astype(max(abs(offset, stream), stream), float32, stream);
    // settle, not eval(): a nested blocking eval cannot complete here
    // (its epilogue skips signal+commit at nest depth > 1) - same class
    // as the trig gate; the synchronize below orders the read.
    settle({offset_worst});
    omarchy::get_command_encoder(stream).synchronize("rope_offset_vector");
    worst_offset = offset_worst.item<float>();
  }
  float inv_freq_bound;
  if (freqs != nullptr) {
    // Read the (tiny) freqs array on the host after settle + synchronize, like
    // the scalar offset branch, instead of building min(abs(freqs)) behind a
    // nested join. The nested graph waits on the async-eval latch of an input
    // this pass already evaluated, and only the outer epilogue signals that
    // latch, so the join never completes mid-tape (gemma-4 prefill under
    // async_eval: 'Vulkan timeline counter failed to advance', JOIN
    // reason=rope_freqs_bound; receipts/2026-10-10-rope-freqs-host-read/).
    // MLX_OMARCHY_NO_ROPE_FREQS_HOST=1 restores the nested path. Read on every
    // call: nothing here caches environment state.
    const bool host_read = !omarchy::env_flag("MLX_OMARCHY_NO_ROPE_FREQS_HOST") &&
        !omarchy::device_local_activations_enabled() &&
        freqs->dtype() == float32 && freqs->flags().row_contiguous &&
        freqs->size() > 0;
    if (omarchy::env_str("MLX_OMARCHY_TRACE_DISPATCH") != nullptr) {
      fprintf(
          stderr,
          "[rtmod] ROPE-FREQS size=%zu status=%d has_primitive=%d host_read=%d\n",
          freqs->size(),
          static_cast<int>(freqs->status()),
          freqs->has_primitive() ? 1 : 0,
          host_read ? 1 : 0);
    }
    const size_t n_freqs =
        std::min<size_t>(freqs->size(), static_cast<size_t>(dims / 2));
    if (host_read && n_freqs > 0) {
      settle({*freqs});
      omarchy::get_command_encoder(stream).synchronize("rope_freqs_host");
      freqs->detach_event();
      const float* values = freqs->data<float>();
      float smallest = std::abs(values[0]);
      for (size_t i = 0; i < n_freqs; ++i) {
        const float magnitude = std::abs(values[i]);
        if (std::isnan(magnitude)) {
          smallest = magnitude;
          break;
        }
        smallest = std::min(smallest, magnitude);
      }
      inv_freq_bound = 1.0f / smallest;
    } else {
      array freqs_min = min(abs(*freqs, stream), stream);
      settle({freqs_min});
      omarchy::get_command_encoder(stream).synchronize("rope_freqs_bound");
      inv_freq_bound = 1.0f / freqs_min.item<float>();
    }
  } else {
    float beta = static_cast<float>(std::log(base) / (dims / 2));
    inv_freq_bound =
        (beta >= 0.0f) ? 1.0f : std::exp(-static_cast<float>(dims / 2 - 1) * beta);
  }
  const float max_pos = (worst_offset + (T - 1)) * std::abs(scale);
  float bound = (max_pos == 0.0f) ? 0.0f : max_pos * inv_freq_bound;
  if (bound > kTrigArgumentLimit) {
    throw std::runtime_error(
        "[omarchy] " + name + " rotational argument magnitude " +
        std::to_string(bound) + " exceeds the trig reduction limit " +
        std::to_string(kTrigArgumentLimit) +
        " on this backend: the fused kernel reduces sin/cos arguments"
        " in-shader (shaders/omarchy_trig.h), which is accurate only up"
        " to this bound and returns NaN above it; the host bound check"
        " refuses instead of dispatching above the envelope. Run it on an"
        " explicit CPU stream to use the CPU implementation.");
  }
}

void RoPE::eval_gpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  const std::string tag = name();
  array& out = outputs.at(0);
  const array& in = inputs.at(0);
  const array& offset = inputs.at(1);
  auto s = stream();
  auto& encoder = omarchy::get_command_encoder(s);

  // FENCE (2026-09-03): the inverse/VJP path has not passed equivalence
  // against the composed fallback (5 of 160 element checks), so it rides
  // the composition. Forward per-batch [B] int32 offsets passed on
  // 2026-10-07: every batch row equals a scalar-offset call on that row bit
  // for bit, in the same dispatch count (AGX, test_fast_ops.cpp), and the
  // fallback's synchronize had cost a host join per call, 12 per step at
  // B > 1 on Qwen3.8 (receipts/2026-10-07). MLX_OMARCHY_ROPE_VECTOR_OFFSET=0
  // (read per call) routes them back to the composition.
  const bool vector_offset_fused = forward_ && offset.ndim() == 1 &&
      offset.size() > 1 && offset.shape(0) == in.shape(0) &&
      offset.dtype() == int32 &&
      decode_path_override("MLX_OMARCHY_ROPE_VECTOR_OFFSET") != 0;
  if (!forward_ || (offset.size() > 1 && !vector_offset_fused)) {
    auto result = fallback_(inputs);
    // Record-only settle: fallback nodes join the open batch, and the
    // synchronize below submits and orders the buffer handoff. A nested
    // blocking eval() here deadlocks on the skipped nested epilogue.
    settle({result[0]});
    encoder.synchronize("rope_fallback");
    out.copy_shared_buffer(result[0]);
    return;
  }

  require_float_dtype(tag, in, out, encoder);
  if (out.size() == 0) {
    out.set_data(allocate_omarchy(out.nbytes()));
    return;
  }
  // rope_rms_norm rides inputs[2] as the norm weight; freqs and the norm
  // are mutually exclusive (enforced where the primitive is built), so the
  // slot meaning is decided by has_norm(), not by the input count.
  const bool with_norm = has_norm();
  const array& norm_weight = with_norm ? inputs.at(2) : in;
  bool with_freqs = inputs.size() == 3 && !with_norm;
  rope_trig_gate(
      tag,
      in,
      offset,
      with_freqs ? &inputs.at(2) : nullptr,
      dims_,
      base_,
      scale_,
      out);


  // Producer-direct KV write: when the eager planner claimed this
  // RoPE output as a SliceUpdate pair member, the rotated rows below
  // store straight into the updated cache copy's window and the merged
  // pair dispatch disappears. Aborts unwind to that dispatch.
  omarchy::KvDirectWindow* kv_window =
      (out.size() > 0 &&
       (out.dtype() == float16 || out.dtype() == bfloat16) &&
       inputs.size() == (with_norm ? 3u : 2u))
      ? omarchy::find_rope_kv_redirect(out)
      : nullptr;
  if (kv_window) {
    omarchy::KvDirectWindow& window = *kv_window;
    // The rope writes its rows into the buffer the member array exposes.
    if (
        (!window.prebound && window.node.data_shared_ptr() != nullptr) ||
        window.base.data_shared_ptr() == nullptr ||
        window.base.dtype() != out.dtype() ||
        (out.dtype() == bfloat16 && (kv_window->offset & 1u) != 0u) ||
        !window.base.flags().row_contiguous ||
        window.base.size() != window.base.data_size() ||
        window.base.offset() % window.base.itemsize() != 0 ||
        !omarchy::input_ready(window.base, s) ||
        !omarchy::input_ready(in, s) ||
        !omarchy::input_ready(offset, s)) {
      // The values side already stored its rows (find_rope_kv_redirect
      // only fires after that commit), so unwinding to the merged pair
      // dispatch is impossible: the redirected sum buffer never
      // materializes. Fail loudly instead of corrupting the cache.
      throw std::runtime_error(
          "[mlx-omarchy] direct KV write committed values but the keys "
          "window is not dispatchable");
    }
    omarchy::bind_kv_window_storage(window, s);
  }
  bool kv_direct = kv_window != nullptr;
  // The kernel never rotates in place: the input binding is readonly, the
  // output binding writeonly, and they never alias (an aliased
  // readonly/writeonly pair drops stores on llvmpipe - observed
  // 2026-09-03 - so every case below reads the input buffer directly or
  // through a temporary and writes a fresh output). The stride cases
  // mirror the upstream Metal decision tree (mlx/backend/metal/rope.cpp).
  int ndim = in.ndim();
  int B = in.shape(0);
  int T = in.shape(-2);
  int D = in.shape(-1);
  int half_dims = dims_ / 2;
  bool direct_bf16 = out.dtype() == bfloat16;
  bool passthrough = dims_ < D;
  // The pair-granular packed bf16 word store covers a word only when
  // both lanes are written: the passthrough row extent and the
  // rotation half must both be even (rotation pairs straddle the
  // half boundary otherwise).
  if (direct_bf16 &&
      (((passthrough && (D % 2) != 0)) || (half_dims % 2) != 0)) {
    omarchy::unsupported(tag + " bf16 odd rotation pair", out);
  }
  size_t mat_size = static_cast<size_t>(T) * D;
  std::optional<array> normalized;
  const array* src = &in;
  bool row_contiguous = src->flags().row_contiguous;
  bool head_seq_transpose = false;
  int64_t strides[3];

  int dispatch_ndim = ndim;
  while (in.shape(-dispatch_ndim) == 1 && dispatch_ndim > 3) {
    dispatch_ndim--;
  }
  int N = 1;
  for (int i = 1; i < (ndim - 2); ++i) {
    N *= in.shape(i);
  }
  if (row_contiguous) {
    strides[0] = mat_size;
    strides[1] = src->strides()[ndim - 2];
    strides[2] = src->strides()[ndim - 1];
  } else if (dispatch_ndim == 3) {
    // Handle non-contiguous 3D inputs
    strides[0] = src->strides()[ndim - 3];
    strides[1] = src->strides()[ndim - 2];
    strides[2] = src->strides()[ndim - 1];
  } else if (
      ndim == 4 &&
      // batch dim is regularly strided
      src->strides()[0] == static_cast<int64_t>(T) * N * D &&
      // sequence and head dimensions are transposed
      src->strides()[1] == D &&
      src->strides()[2] == static_cast<int64_t>(N) * D) {
    head_seq_transpose = true;
    strides[0] = src->strides()[1];
    strides[1] = src->strides()[2];
    strides[2] = src->strides()[3];
  } else {
    // Copy non-contiguous > 3D inputs into a contiguous temporary and
    // rotate from there.
    normalized = array(in.shape(), in.dtype(), nullptr, {});
    copy_gpu(in, *normalized, CopyType::General, s);
    encoder.add_temporary(*normalized);
    src = &*normalized;
    strides[0] = mat_size;
    strides[1] = (*normalized).strides()[ndim - 2];
    strides[2] = (*normalized).strides()[ndim - 1];
  }

  // A size-1 offset is a scalar no matter its rank: the composition
  // broadcasts it to every batch. A (1,)-shaped array has stride 1, so
  // borrowing it verbatim would read past the buffer for b > 0 (found
  // 2026-09-03 by the fence's scalar-offset equivalence test, at the
  // first element of batch 1).
  int64_t offset_stride =
      (offset.size() == 1 || offset.ndim() == 0) ? 0 : offset.strides()[0];
  omarchy::ComputeParams params;
  params.count = checked_u32(
      static_cast<size_t>(B) * N * T * (passthrough ? D : half_dims),
      tag,
      out);
  // The fused norm+rope kernel runs one workgroup per rotation row; every
  // other route keeps the pair-granular word enumeration.
  const bool fuse_norm = with_norm && direct_bf16 && !traditional_ &&
      norm_weight.dtype() == bfloat16 &&
      norm_weight.size() == static_cast<size_t>(D) && D > 0 && D <= 256u &&
      (D % 2) == 0u && strides[2] == 1;
  if (fuse_norm) {
    params.count = checked_u32(static_cast<size_t>(B) * N * T, tag, out);
    // Reused push-constant fields (ComputeParams is pushed whole at the
    // Vulkan-minimum 128 bytes, so nothing may grow it; see
    // shaders/fast_rope_norm.comp): eps bits ride `operation`, the norm row
    // length rides `reduce_size`, and the weight item offset rides
    // `aux_offset` (freqs and the norm are mutually exclusive).
    params.operation = std::bit_cast<uint32_t>(norm_eps());
    params.reduce_size = checked_u32(D, tag, out);
    params.aux_offset =
        checked_item_offset(norm_weight, norm_weight.size(), tag, out);
  } else if (direct_bf16 && passthrough) {
    // The pair-granular bf16 main enumerates output words: D/2 per row.
    params.count = checked_u32(params.count / 2, tag, out);
  }
  params.dims = checked_u32(half_dims, tag, out);
  params.flags = (forward_ ? 1u : 0u) | (traditional_ ? 2u : 0u) |
      (head_seq_transpose ? 4u : 0u) | (passthrough ? 8u : 0u);
  params.alpha = scale_;
  params.beta = static_cast<float>(std::log(base_) / half_dims);
  params.lhs_offset = checked_item_offset(*src, in.size(), tag, out);
  params.rhs_offset = checked_item_offset(offset, offset.size(), tag, out);
  params.output_offset = checked_item_offset(out, out.size(), tag, out);
  params.matrix_m = checked_u32(offset_stride, tag, out);
  params.shape[0] = checked_u32(N, tag, out);
  params.shape[1] = checked_u32(T, tag, out);
  params.shape[2] = checked_u32(D, tag, out);
  params.in_strides[0] = checked_u32(strides[0], tag, out);
  params.in_strides[1] = checked_u32(strides[1], tag, out);
  params.in_strides[2] = checked_u32(strides[2], tag, out);
  // The output is freshly allocated here, so it is row contiguous.
  params.out_strides[0] = checked_u32(mat_size, tag, out);
  params.out_strides[1] = checked_u32(D, tag, out);
  params.out_strides[2] = 1u;
  if (kv_direct) {
    params.output_offset = kv_window->offset;
    params.out_strides[0] = kv_window->strides[0];
    params.out_strides[1] = kv_window->strides[1];
    params.out_strides[2] = kv_window->strides[2];
  }
  if (with_freqs) {
    params.aux_offset =
        checked_item_offset(inputs.at(2), inputs.at(2).size(), tag, out);
  }
  // The no-freqs shader variants declare three bindings; the freqs slot
  // doubles the offset binding like the scalar-weight norm kernels do.
  // The bfloat16 shader legs read and store packed bf16 words with the
  // repo's constant-shift form (commit cf68e7d): a uint16_t-typed block
  // compiled from that source returned recycled memory on llvmpipe.
  array rope_output = out;
  if (kv_direct) {
    rope_output = kv_window->node;
  } else {
    out.set_data(allocate_omarchy(out.nbytes()));
  }
  std::array<omarchy::ComputeBinding, 5> bindings{
      binding(*src),
      binding(rope_output),
      binding(offset),
      binding(with_freqs ? inputs.at(2) : offset),
      // Binding slot 4 is read only by FastRopeNormBF16; the other rope
      // kernels leave it untouched. Without the norm it harmlessly repeats
      // the input binding.
      binding(norm_weight)};
  omarchy::ComputeKernel kernel;
  // The half-split form (flags bits 1 traditional and 3 passthrough clear)
  // has builds with the other branches folded away: the general kernel's
  // code size dominates a decode-sized RoPE on G16 (Apple M4), which
  // fetches a short kernel's code cold at each dispatch. The route is the
  // default only on the parts of omarchy::rope_half_split_default_part,
  // decided for the executing device; MLX_OMARCHY_NO_ROPE_HALF_SPLIT, read
  // once, wins when it is 1 (general builds) or 0 (half-split builds) on
  // every part; any other value counts as unset
  // (omarchy::rope_half_split_setting).
  static const int half_split_setting = omarchy::rope_half_split_setting(
      omarchy::env_str("MLX_OMARCHY_NO_ROPE_HALF_SPLIT"));
  const bool half_split_route = half_split_setting >= 0
      ? half_split_setting == 1
      : omarchy::rope_half_split_default_part(
            encoder.device().capabilities().device_name);
  const bool half_split =
      half_split_route && (params.flags & 0xau) == 0u;
  if (fuse_norm) {
    // row_length rides reduce_size (== D) and the row count is B*N*T; the
    // shared shape guard keeps the fused kernel's row-reduction order
    // identical to the composed rms_norm the fallback would select.
    // D=128 is the one rope shape the shared guard never serves: its
    // subgroup build is admitted at decode row counts on the parts of
    // norm_apple_128_default_part instead (the measured gated/scaled
    // losses stay on the shared-tree family). The subgroup reduction
    // order differs from the composed chain's tree there; the fused ==
    // composed bit checks bound any rounding tie it can introduce.
    // (M2D-3) D <= 128 rows dispatch the 128-thread builds: the 256-thread
    // build idles threads 128..255 there, and the 128-thread reduction is
    // bit-identical because the dropped threads contribute exact +0.0 (the
    // 256-thread tree's stride-128 step is (+0.0)-neutral at these rows).
    const bool w128 = static_cast<size_t>(D) <= 128u;
    kernel = (params.reduce_size == 128u
                  ? params.count <= 64u &&
                          apple_norm_128_allowed(encoder.device()) &&
                          apple_norm_subgroup_ready(encoder.device())
                  : apple_norm_enabled(
                        encoder.device(),
                        static_cast<size_t>(params.reduce_size),
                        static_cast<size_t>(params.count)))
        ? (w128 ? omarchy::ComputeKernel::FastRopeNormAppleBF16W128
                : omarchy::ComputeKernel::FastRopeNormAppleBF16)
        : (w128 ? omarchy::ComputeKernel::FastRopeNormBF16W128
                : omarchy::ComputeKernel::FastRopeNormBF16);

  } else if (direct_bf16) {
    kernel = half_split
        ? (with_freqs ? omarchy::ComputeKernel::FastRopeFreqsHalfSplitBF16
                      : omarchy::ComputeKernel::FastRopeHalfSplitBF16)
        : (with_freqs ? omarchy::ComputeKernel::FastRopeFreqsBF16
                      : omarchy::ComputeKernel::FastRopeBF16);
  } else if (half_split && rope_output.dtype() == float16) {
    kernel = with_freqs ? omarchy::ComputeKernel::FastRopeFreqsHalfSplitF16
                        : omarchy::ComputeKernel::FastRopeHalfSplitF16;
  } else {
    kernel = select_float_kernel(
        rope_output.dtype(),
        with_freqs ? omarchy::ComputeKernel::FastRopeFreqsF32
                   : omarchy::ComputeKernel::FastRopeF32,
        with_freqs ? omarchy::ComputeKernel::FastRopeFreqsF16
                   : omarchy::ComputeKernel::FastRopeF16,
        with_freqs ? omarchy::ComputeKernel::FastRopeFreqsBF16
                   : omarchy::ComputeKernel::FastRopeBF16);
  }
  encoder.dispatch_compute(
      kernel,
      bindings,
      params,
      fuse_norm ? params.count
                : omarchy::compute_dispatch_group_count(params.count));
  if (kv_direct) {
    omarchy::commit_rope_kv_redirect(out);
  }
}

// Float-to-float cast of `x` into a fresh temporary; a strided `x` is made
// contiguous first.
array cast_float_in_eval(
    const array& x,
    Dtype dtype,
    omarchy::CommandEncoder& encoder,
    const Stream& s) {
  array wide(x.shape(), dtype, nullptr, {});
  if (x.flags().row_contiguous) {
    copy_gpu(x, wide, CopyType::Vector, s);
  } else {
    array dense = contiguous_copy_gpu(x, s);
    encoder.add_temporary(dense);
    copy_gpu(dense, wide, CopyType::Vector, s);
  }
  encoder.add_temporary(wide);
  return wide;
}

// The float32-score composition softmaxes in f32 and reads the sinks in the
// same dtype, while a model stores them in whatever dtype it loaded (gpt-oss:
// bf16 sinks with bf16 q). Returns `sinks` unchanged when the dtype already
// matches, else a widened copy kept in `holder`; non-float sinks stay a named
// refusal. The storage-dtype composition does not call this: the SDPA op casts
// sinks to its own dtype before eval, so there they always match.
const array* cast_sinks_in_eval(
    const array* sinks,
    Dtype dtype,
    std::optional<array>& holder,
    const std::string& tag,
    array& out,
    omarchy::CommandEncoder& encoder,
    const Stream& s) {
  if (sinks == nullptr || sinks->dtype() == dtype) {
    return sinks;
  }
  if (sinks->dtype() != float32 && sinks->dtype() != bfloat16 &&
      sinks->dtype() != float16) {
    omarchy::unsupported("attention sinks dtype " + tag, out);
  }
  holder = cast_float_in_eval(*sinks, dtype, encoder, s);
  return &*holder;
}

void ScaledDotProductAttention::eval_gpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  const std::string tag = name();
  array& out = outputs.at(0);
  const array& q = inputs.at(0);
  const array& k = inputs.at(1);
  const array& v = inputs.at(2);
  auto s = stream();
  auto& encoder = omarchy::get_command_encoder(s);
  require_float_dtype(tag, q, out, encoder);
  require_float_dtype(tag, k, out, encoder);
  require_float_dtype(tag, v, out, encoder);
  if (q.ndim() != 4 || k.ndim() != 4 || v.ndim() != 4) {
    omarchy::unsupported("attention rank " + tag, out);
  }
  int batch = q.shape(0);
  int heads = q.shape(1);
  int q_len = q.shape(2);
  int head_dim = q.shape(3);
  int kv_heads = k.shape(1);
  int k_len = k.shape(2);
  int v_dim = v.shape(3);
  if (
      k.shape(0) != batch || v.shape(0) != batch || k.shape(3) != head_dim ||
      v.shape(1) != kv_heads || v.shape(2) != k_len ||
      out.shape() != Shape{batch, heads, q_len, v_dim}) {
    omarchy::unsupported("attention shapes " + tag, out);
  }
  if (kv_heads == 0 || heads % kv_heads != 0) {
    omarchy::unsupported("attention head split " + tag, out);
  }
  int repeats = heads / kv_heads;
  if (out.size() == 0) {
    out.set_data(allocate_omarchy(out.nbytes()));
    return;
  }

  // Optional SDPA output-gate epilogue resolver shared by the OnlineRope,
  // Online, and Split-K decode routes (B=1, q_len=1, bf16): verifies the gate
  // input is materialized and computes its flat offset and per-head stride.
  struct ResolvedSdpaOutgate {
    array* tail{nullptr};
    const array* gate{nullptr};
    uint32_t gate_offset{0u};
    uint32_t gate_head_stride{0u};
  };
  auto resolve_sdpa_outgate = [&]() -> std::optional<ResolvedSdpaOutgate> {
    if (batch != 1 || q_len != 1 || out.dtype() != bfloat16) {
      return std::nullopt;
    }
    const omarchy::SdpaOutgatePlan* plan = omarchy::find_sdpa_outgate(out);
    if (plan == nullptr) {
      return std::nullopt;
    }
    if (plan->tail.dtype() != bfloat16 ||
        plan->tail.data_shared_ptr() != nullptr ||
        plan->tail.shape() != Shape{1, 1, heads * head_dim} ||
        plan->tail.primitive().stream() != s) {
      return std::nullopt;
    }
    const array& g = plan->gate_src;
    if (g.dtype() != bfloat16 || g.data_shared_ptr() == nullptr ||
        g.status() == array::Status::unscheduled ||
        (g.event().valid() && !g.event().is_signaled() &&
         g.event().stream() != s)) {
      return std::nullopt;
    }
    uint32_t g_head_stride = 0u;
    if (g.ndim() == 4 && g.shape() == Shape{1, 1, heads, head_dim} &&
        g.strides()[3] == 1) {
      g_head_stride = checked_u32(g.strides()[2], tag, out);
    } else if (
        g.ndim() == 3 && g.shape() == Shape{1, 1, heads * head_dim} &&
        g.flags().row_contiguous) {
      g_head_stride = checked_u32(head_dim, tag, out);
    } else {
      return std::nullopt;
    }
    ResolvedSdpaOutgate r;
    r.tail = const_cast<array*>(&plan->tail);
    r.gate = &g;
    r.gate_offset = checked_item_offset(g, g.size(), tag, out);
    r.gate_head_stride = g_head_stride;
    return r;
  };

  // Single-dispatch fused Q/K RMSNorm+RoPE+KV-cache-write+online-softmax bf16
  // decode SDPA (HD=128 or HD=256, batch 1, q_len 1, with optional fused
  // output-gate epilogue). Runs before any access to q's data buffer because
  // q_rope and k_rope were skipped on the tape.
  if (const omarchy::SdpaOnlineRopeCtx* rope_ctx =
          omarchy::find_sdpa_online_rope(out, s)) {
    const auto& decode_caps = encoder.device().capabilities();
    const std::string& rope_dev = decode_caps.device_name;
    const auto kv_coherent = [&rope_dev](omarchy::ComputeKernel kern) {
      if (!omarchy::sdpa_kv_coherent_part(rope_dev)) {
        return kern;
      }
      switch (kern) {
        case omarchy::ComputeKernel::SdpaDecodeOnlineRopeSg32BF16Hd128:
          return omarchy::ComputeKernel::
              SdpaDecodeOnlineRopeSg32BF16Hd128Coh;
        case omarchy::ComputeKernel::SdpaDecodeOnlineRopeSg32BF16Hd256:
          return omarchy::ComputeKernel::
              SdpaDecodeOnlineRopeSg32BF16Hd256Coh;
        case omarchy::ComputeKernel::
            SdpaDecodeOnlineRopeOutgateSg32BF16Hd128:
          return omarchy::ComputeKernel::
              SdpaDecodeOnlineRopeOutgateSg32BF16Hd128Coh;
        case omarchy::ComputeKernel::
            SdpaDecodeOnlineRopeOutgateSg32BF16Hd256:
          return omarchy::ComputeKernel::
              SdpaDecodeOnlineRopeOutgateSg32BF16Hd256Coh;
        case omarchy::ComputeKernel::
            SdpaDecodeOnlineRopeOutgateSg32BF16Hd256Split:
          return omarchy::ComputeKernel::
              SdpaDecodeOnlineRopeOutgateSg32BF16Hd256SplitCoh;
        default:
          return kern;
      }
    };
    const bool is_hd256 = head_dim == 256;
    const uint32_t min_shared = is_hd256 ? 17152u : 16896u;
    const uint32_t vec_align = is_hd256 ? 8u : 4u;
    const uint32_t vec_shift = is_hd256 ? 3u : 2u;
    constexpr VkSubgroupFeatureFlags kOnlineRopeSubgroupFeatures =
        VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
        VK_SUBGROUP_FEATURE_SHUFFLE_BIT |
        VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT;
    const bool online_rope_device_ready =
        (decode_caps.subgroup_size == 32u ||
         decode_caps.subgroup_size_32_admitted_max_wg >= 1024u) &&
        decode_caps.max_compute_work_group_invocations >= 1024u &&
        decode_caps.max_compute_work_group_size[0] >= 1024u &&
        decode_caps.max_compute_shared_memory_size >= min_shared &&
        encoder.device().compute().binding_limit() >= 8u &&
        (decode_caps.subgroup_operations & kOnlineRopeSubgroupFeatures) ==
            kOnlineRopeSubgroupFeatures;
    bool dispatched = false;
    if (online_rope_device_ready && q.dtype() == bfloat16 &&
        k.dtype() == bfloat16 && v.dtype() == bfloat16 &&
        out.dtype() == bfloat16 && inputs.size() == 3 && !has_sinks_ &&
        !output_logsumexp_ && batch == 1 && q_len == 1 &&
        (head_dim == 128 || head_dim == 256) && v_dim == head_dim &&
        k_len > 0 && kv_heads > 0 && heads % kv_heads == 0 &&
        rope_ctx->rope_dims > 0 && (rope_ctx->rope_dims % 2) == 0 &&
        rope_ctx->rope_dims <= head_dim &&
        k.strides()[3] == 1 && v.strides()[3] == 1 &&
        k.strides()[1] % vec_align == 0 && k.strides()[2] % vec_align == 0 &&
        v.strides()[1] % vec_align == 0 && v.strides()[2] % vec_align == 0 &&
        rope_ctx->k_window != nullptr &&
        rope_ctx->k_window->node.data_shared_ptr() != nullptr &&
        k.data_shared_ptr() != nullptr && v.data_shared_ptr() != nullptr &&
        k.buffer().ptr() == rope_ctx->k_window->node.buffer().ptr() &&
        rope_ctx->k_window->strides[0] ==
            static_cast<uint32_t>(k.strides()[1])) {
      const uint32_t k_base_elems = checked_item_offset(k, k.size(), tag, out);
      const uint32_t v_base_elems = checked_item_offset(v, v.size(), tag, out);
      const uint32_t k_win_node_elems = checked_item_offset(
          rope_ctx->k_window->node, rope_ctx->k_window->node.size(), tag, out);
      const uint32_t k_write_elems =
          k_win_node_elems + rope_ctx->k_window->offset;
      const uint64_t expected_write = static_cast<uint64_t>(k_base_elems) +
          static_cast<uint64_t>(k_len - 1) *
              static_cast<uint64_t>(k.strides()[2]);
      if (k_base_elems % vec_align == 0u && v_base_elems % vec_align == 0u &&
          k_write_elems % vec_align == 0u &&
          static_cast<uint64_t>(k_write_elems) == expected_write) {
        const array& q_raw = *rope_ctx->q_raw;
        const array& k_raw = *rope_ctx->k_raw;
        const array& off = *rope_ctx->offset;
        const array& qw = rope_ctx->has_norm ? *rope_ctx->q_weight : q_raw;
        const array& kw = rope_ctx->has_norm ? *rope_ctx->k_weight : k_raw;
        encoder.add_temporary(q_raw);
        encoder.add_temporary(k_raw);
        encoder.add_temporary(off);
        if (rope_ctx->has_norm) {
          encoder.add_temporary(qw);
          encoder.add_temporary(kw);
        }
        encoder.add_temporary(rope_ctx->k_window->node);
        const bool use_apple_norm = is_hd256 &&
            apple_norm_enabled(
                encoder.device(), 256u, static_cast<size_t>(heads));
        const uint32_t rot_half = static_cast<uint32_t>(rope_ctx->rope_dims / 2);
        omarchy::ComputeParams rp;
        rp.count = k_write_elems >> vec_shift;
        rp.operation = std::bit_cast<uint32_t>(rope_ctx->norm_eps);
        rp.lhs_size =
            rope_ctx->has_norm ? checked_item_offset(qw, qw.size(), tag, out)
                               : 0u;
        rp.rhs_size =
            rope_ctx->has_norm ? checked_item_offset(kw, kw.size(), tag, out)
                               : 0u;
        rp.reduce_size = rope_ctx->q_head_stride;
        rp.output_size = rope_ctx->k_head_stride;
        rp.lhs_offset = checked_item_offset(q_raw, q_raw.size(), tag, out);
        rp.rhs_offset = k_base_elems;
        rp.aux_size = checked_item_offset(k_raw, k_raw.size(), tag, out);
        rp.aux_offset = v_base_elems;
        rp.matrix_m = checked_u32(heads, tag, out);
        rp.matrix_n = checked_u32(kv_heads, tag, out);
        rp.matrix_k = checked_u32(k_len, tag, out);
        rp.flags = (rope_ctx->has_norm ? 1u : 0u) | 2u |
            (use_apple_norm ? 4u : 0u);
        rp.alpha = scale_;
        rp.beta = static_cast<float>(
            std::log(static_cast<double>(rope_ctx->rope_base)) /
            static_cast<double>(rot_half));
        rp.dims = checked_item_offset(off, off.size(), tag, out);
        rp.shape[0] = std::bit_cast<uint32_t>(rope_ctx->rope_scale);
        rp.shape[1] = checked_u32(k.strides()[1], tag, out);
        rp.shape[2] = checked_u32(k.strides()[2], tag, out);
        rp.shape[3] = rope_ctx->k_window->strides[0];
        rp.in_strides[0] = rot_half;
        rp.in_strides[1] = checked_u32(v.strides()[1], tag, out);
        rp.in_strides[2] = checked_u32(v.strides()[2], tag, out);
        std::optional<ResolvedSdpaOutgate> og;
        if (encoder.device().compute().binding_limit() >= 9u) {
          og = resolve_sdpa_outgate();
        }
        if (og.has_value()) {
          array& tail_out = *og->tail;
          tail_out.set_data(allocate_omarchy(tail_out.nbytes()));
          encoder.add_temporary(tail_out);
          encoder.add_temporary(*og->gate);
          rp.output_offset =
              checked_item_offset(tail_out, tail_out.size(), tag, out);
          rp.out_strides[0] = checked_u32(head_dim, tag, out);
          rp.out_strides[1] = og->gate_offset;
          rp.out_strides[2] = og->gate_head_stride;
          std::array<omarchy::ComputeBinding, 9> rb_og{
              binding(q_raw),
              binding(k),
              binding(v),
              binding(tail_out),
              binding(k_raw),
              binding(qw),
              binding(kw),
              binding(off),
              binding(*og->gate)};
          uint32_t split_k = 1u;
          if (is_hd256 && rp.matrix_m <= 64u &&
              encoder.device().compute().binding_limit() >= 11u) {
            const char* sp_env =
                omarchy::env_str("MLX_OMARCHY_SDPA_ONLINE_ROPE_SPLIT");
            uint32_t want_split = 1u;
            if (sp_env != nullptr && sp_env[0] != '\0') {
              if (std::strcmp(sp_env, "2") == 0) {
                want_split = 2u;
              } else if (std::strcmp(sp_env, "4") == 0) {
                want_split = 4u;
              } else if (std::strcmp(sp_env, "8") == 0) {
                want_split = 8u;
              }
            } else {
              want_split = omarchy::sdpa_online_rope_split_default(
                  encoder.device().capabilities().device_name,
                  rp.matrix_m,
                  rp.matrix_k);
            }
            if (want_split > 1u && rp.matrix_k >= want_split * 32u) {
              split_k = want_split;
            }
          }
          if (split_k > 1u) {
            array split_scratch(
                Shape{static_cast<int>(rp.matrix_m * split_k * 260u)},
                float32,
                nullptr,
                {});
            split_scratch.set_data(allocate_omarchy(split_scratch.nbytes()));
            encoder.add_temporary(split_scratch);
            rp.out_strides[3] = split_k;
            std::array<omarchy::ComputeBinding, 11> rb_og_split{
                binding(q_raw),
                binding(k),
                binding(v),
                binding(tail_out),
                binding(k_raw),
                binding(qw),
                binding(kw),
                binding(off),
                binding(*og->gate),
                binding(split_scratch),
                encoder.resnorm_ticket_binding()};
            encoder.dispatch_compute(
                kv_coherent(omarchy::ComputeKernel::
                                SdpaDecodeOnlineRopeOutgateSg32BF16Hd256Split),
                rb_og_split,
                rp,
                rp.matrix_m * split_k);
          } else {
            const bool sdpa_g13c =
                !is_hd256 &&
                omarchy::sdpa_g13c_fast_default_part(
                    encoder.device().capabilities().device_name);
            const bool sdpa_hd256_fast = is_hd256 &&
                (rot_half & 1u) == 0u &&
                omarchy::sdpa_g14c_hd256_fast_default_part(
                    encoder.device().capabilities().device_name);
            const auto og_kernel = is_hd256
                ? (sdpa_hd256_fast
                       ? omarchy::ComputeKernel::
                             SdpaDecodeOnlineRopeOutgateSg32BF16Hd256Fast
                       : omarchy::ComputeKernel::
                             SdpaDecodeOnlineRopeOutgateSg32BF16Hd256)
                : (sdpa_g13c
                       ? omarchy::ComputeKernel::
                             SdpaDecodeOnlineRopeOutgateSg32BF16Hd128G13C
                       : omarchy::ComputeKernel::
                             SdpaDecodeOnlineRopeOutgateSg32BF16Hd128);
            encoder.dispatch_compute(
                kv_coherent(og_kernel), rb_og, rp, rp.matrix_m);
          }
          omarchy::commit_sdpa_online_rope(out);
          omarchy::commit_sdpa_outgate(out);
          dispatched = true;
        } else {
          out.set_data(allocate_omarchy(out.nbytes()));
          rp.output_offset = checked_item_offset(out, out.size(), tag, out);
          rp.out_strides[0] = checked_u32(out.strides()[1], tag, out);
          std::array<omarchy::ComputeBinding, 8> rb{
              binding(q_raw),
              binding(k),
              binding(v),
              binding(out),
              binding(k_raw),
              binding(qw),
              binding(kw),
              binding(off)};
          const bool sdpa_g13c =
              !is_hd256 &&
              omarchy::sdpa_g13c_fast_default_part(
                  encoder.device().capabilities().device_name);
          const bool sdpa_hd256_fast = is_hd256 &&
              (rot_half & 1u) == 0u &&
              omarchy::sdpa_g14c_hd256_fast_default_part(
                  encoder.device().capabilities().device_name);
          const auto kernel = is_hd256
              ? (sdpa_hd256_fast
                     ? omarchy::ComputeKernel::
                           SdpaDecodeOnlineRopeSg32BF16Hd256Fast
                     : omarchy::ComputeKernel::
                           SdpaDecodeOnlineRopeSg32BF16Hd256)
              : (sdpa_g13c
                     ? [&] {
                           const uint32_t blk = omarchy::sdpa_g13c_blk_setting();
                           switch (blk) {
                             case 8u:
                               return omarchy::ComputeKernel::
                                   SdpaDecodeOnlineRopeSg32BF16Hd128G13CB8;
                             case 6u:
                               return omarchy::ComputeKernel::
                                   SdpaDecodeOnlineRopeSg32BF16Hd128G13CB6;
                             case 4u:
                               return omarchy::ComputeKernel::
                                   SdpaDecodeOnlineRopeSg32BF16Hd128G13CB4;
                             case 2u:
                               return omarchy::ComputeKernel::
                                   SdpaDecodeOnlineRopeSg32BF16Hd128G13C;
                             default:
                               break;
                           }
                           // BEY-05: BLK=8 halves the online-softmax rescales
                           // per token vs BLK=4 at long ctx; measured +0.5%
                           // decode on jw16 (M1 Max). G13C only — G14C/G18G
                           // keep their measured BLK=4 route.
                           if (rp.matrix_k >= 1024u) {
                             return encoder.device()
                                            .capabilities()
                                            .device_name.find("G13C") !=
                                        std::string::npos
                                 ? omarchy::ComputeKernel::
                                       SdpaDecodeOnlineRopeSg32BF16Hd128G13CB8
                                 : omarchy::ComputeKernel::
                                       SdpaDecodeOnlineRopeSg32BF16Hd128G13CB4;
                           }
                           return omarchy::ComputeKernel::
                               SdpaDecodeOnlineRopeSg32BF16Hd128G13C;
                         }()
                     : omarchy::ComputeKernel::
                           SdpaDecodeOnlineRopeSg32BF16Hd128);
          encoder.dispatch_compute(
              kv_coherent(kernel), rb, rp, rp.matrix_m);
          omarchy::commit_sdpa_online_rope(out);
          dispatched = true;
        }
      }
    }
    if (dispatched) {
      return;
    }
    omarchy::abort_sdpa_online_rope(out, s);
  }

  // Shared commit of the attention result into the output: with GQA the
  // result is 5-D (kv, repeat) while out is 4-D (heads). The flat
  // row-major layouts match, so share the buffer under out's own
  // strides: copy_shared_buffer(result) alone would install 5-D strides
  // and a 5-element stride vector on a 4-D array, and every later
  // reader would walk wrong addresses (the upstream fallback flattens
  // axes 1-2 here).
  auto commit_result = [&](const array& result) {
    if (repeats > 1) {
      Strides out_strides(out.ndim(), 1);
      for (int axis = out.ndim() - 2; axis >= 0; --axis) {
        out_strides[axis] = out_strides[axis + 1] * out.shape(axis + 1);
      }
      array::Flags flags;
      flags.contiguous = true;
      flags.row_contiguous = true;
      auto max_dim = std::max_element(out.shape().begin(), out.shape().end());
      flags.col_contiguous = out.size() <= 1 || out.size() == *max_dim;
      out.copy_shared_buffer(result, out_strides, flags, result.data_size());
    } else {
      out.copy_shared_buffer(result);
    }
  };

  auto make_mask_view = [&](const array& base, Shape shape, Strides strides) {
    array view(std::move(shape), base.dtype(), nullptr, {});
    array::Flags flags;
    flags.contiguous = base.flags().contiguous;
    flags.row_contiguous = false;
    flags.col_contiguous = false;
    view.copy_shared_buffer(base, strides, flags, base.data_size());
    encoder.add_temporary(view);
    return view;
  };
  auto prepare_mask = [&](const array& input, const Shape& score_shape) {
    array mask = input;
    if (repeats > 1 && mask.ndim() >= 3) {
      int head_axis = mask.ndim() - 3;
      Shape shape = mask.shape();
      Strides strides = mask.strides();
      int64_t head_stride = strides[head_axis];
      if (shape[head_axis] == 1) {
        shape.insert(shape.begin() + head_axis + 1, 1);
        strides.insert(strides.begin() + head_axis + 1, 0);
      } else {
        if (shape[head_axis] != heads) {
          omarchy::unsupported("attention mask shape " + tag, out);
        }
        shape[head_axis] = kv_heads;
        shape.insert(shape.begin() + head_axis + 1, repeats);
        strides[head_axis] = head_stride * repeats;
        strides.insert(strides.begin() + head_axis + 1, head_stride);
      }
      mask = make_mask_view(mask, std::move(shape), std::move(strides));
    }
    if (mask.ndim() > score_shape.size()) {
      omarchy::unsupported("attention mask shape " + tag, out);
    }
    Strides strides(score_shape.size(), 0);
    int offset = static_cast<int>(score_shape.size()) - mask.ndim();
    for (int axis = 0; axis < mask.ndim(); ++axis) {
      int target_axis = offset + axis;
      if (mask.shape(axis) == score_shape[target_axis]) {
        strides[target_axis] = mask.strides()[axis];
      } else if (mask.shape(axis) != 1) {
        omarchy::unsupported("attention mask shape " + tag, out);
      }
    }
    if (mask.shape() != score_shape || mask.strides() != strides) {
      mask = make_mask_view(mask, score_shape, std::move(strides));
    }
    return mask;
  };

  // f16 runs at f16 storage end to end: the scores and probs matmuls
  // keep f16 operands and accumulate in float inside the shader
  // (matmul.comp), the scale rides the scores matmul's alpha, and the
  // softmax runs float math over f16 storage (softmax_suffix.comp). The
  // only new rounding against the f32 composition below is f16 storage
  // of the score and prob intermediates; the qmm decode path already
  // runs this pattern. Deletes the three q/k/v upcasts, the scale
  // broadcast and multiply, and the output downcast per call.
  //
  // bfloat16 rides the same shape under MLX_OMARCHY_SDPA_BF16_FAST
  // (default off until the M1 equivalence leg passes; any value other
  // than "0" enables): MatmulBF16, SoftmaxBF16, and ElementwiseBF16 are
  // the proven uint16_t-typed USE_BF16 legs the projections, the
  // residual adds, and the norm already run - float accumulation inside
  // the shader, bf16 storage with round-to-nearest-even stores on both
  // drivers. Scores store bf16 (2^-8 relative rounding per stored
  // score), and the output stays bf16 end to end. Deletes the three
  // q/k/v upcasts, the f32 scale multiply, the f32 softmax, and the
  // output downcast per call. The causal mask is not materialized on
  // either storage dtype (see the scores matmul below). Single-query
  // decode never reaches this route: the fused kernel above returns
  // first, so this arm is prefill-shaped traffic only.
  bool bf16_fast = false;
  if (q.dtype() == bfloat16) {
    const auto& sel_caps = encoder.device().capabilities();
    const bool coopmat_composed_capable =
        sel_caps.cooperative_matrix_f32_8 &&
        sel_caps.subgroup_size == 32u &&
        !omarchy::env_flag("MLX_OMARCHY_NO_COOPMAT");
    bf16_fast = omarchy::sdpa_bf16_fast_enabled(
        omarchy::env_str("MLX_OMARCHY_SDPA_BF16_FAST"),
        coopmat_composed_capable,
        q_len > 1);
  }

  // Decode uses native Metal's 32-key online-softmax order directly over
  // Q and the strided KV cache. This replaces both attention matmuls, both
  // layout copies, softmax, and the q/k/v upcasts with one dispatch per
  // layer. float16 rides the proven SdpaDecodeNativeF16 arm. bfloat16
  // rides the same structure through the -DBF16_IO blob: exact widening
  // in, RNE stores, every intermediate in float32 (upstream Metal keeps
  // every attention intermediate in float32, sdpa_vector.h:50), and the
  // one-pass 32-stream merge at every context length - the f32 partial
  // array the two-pass needs cannot fit the workgroup store at the
  // 128-block crossover, and the bf16 parity contract is the f32-score
  // composition below, not native's two-pass partial format.
  const char* decode_env = omarchy::env_str("MLX_OMARCHY_SDPA_DECODE_NATIVE");
  const auto& decode_caps = encoder.device().capabilities();
  constexpr VkSubgroupFeatureFlags kDecodeSubgroupFeatures =
      VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
      VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
  constexpr uint32_t kDecodeSharedBytes =
      (32u * 32u + 2u * 128u + 128u * 32u) * sizeof(float);
  // The f16 arm needs 32-wide subgroups with basic, arithmetic and shuffle
  // operations, a 1024-lane workgroup and the shared stream above. The
  // kernel does not use the cooperative matrix, but the gate keeps
  // requiring one except on the parts sdpa_decode_f16_without_coopmat_part
  // names (G16S at every length, G15S in the one-pass range), so no other
  // part changes route.
  auto decode_subgroup_gate = [&](const omarchy::CapabilityReport& c) {
    return (c.cooperative_matrix_f32_8 ||
            omarchy::sdpa_decode_f16_without_coopmat_part(
                c.device_name, static_cast<uint32_t>(k_len))) &&
        (c.subgroup_size == 32u ||
         c.subgroup_size_32_admitted_max_wg >= 1024u) &&
        c.max_compute_work_group_invocations >= 1024u &&
        c.max_compute_work_group_size[0] >= 1024u &&
        c.max_compute_shared_memory_size >= kDecodeSharedBytes &&
        (c.subgroup_operations & kDecodeSubgroupFeatures) ==
            kDecodeSubgroupFeatures;
  };
  const bool decode_subgroup_ready = decode_subgroup_gate(decode_caps);
  // The composition-exact bf16 arm uses no subgroup operations at all - its
  // per-thread work and barriers need only the 256-thread workgroup and the
  // static shared the arm declares (29,952 bytes at query width 64, 30,720
  // at the Qwen3.8 full-attention width 256, against the 32 KiB device
  // limit) - so it gates on those alone and engages on any device that
  // meets them, including software drivers, where its bit-identity against
  // the composition is testable.
  // Perf-only shape gate: below 256 keys the hd64 arm's serial accumulation
  // loses to the composition (34.1 vs 31.2 ms/token at the short leg); at
  // and above it the arm wins (34.4 vs 34.7 at 262, 39.9 vs 43.3 at 1K).
  // The gate cannot move a digest: both routes store identical words for
  // every input, so either side of the boundary the token stream is the
  // base stream.
  // The bf16 arm's shared scales with the query width: (width + 7168-key
  // f32 score stream + 256-lane tree) floats. Attn128 compiles the arm at
  // every multiple of 32 up to 256 next to the qualified 64 and 256.
  constexpr uint32_t kDecodeBf16StreamKeys = 7168u;
  auto decode_bf16_shared_required_for = [&](uint32_t width) {
    return (width + kDecodeBf16StreamKeys + 256u) * sizeof(float);
  };
  const uint32_t decode_bf16_shared_required =
      decode_bf16_shared_required_for(static_cast<uint32_t>(head_dim));
  // Perf-only engagement windows per bf16 query width. Bitwise identity
  // holds for every k (both routes store identical words), so a boundary
  // can move only the wall, never a token. Widths 64 and 256 keep their
  // previously measured windows (comment below). Width 128 was measured on
  // the M2 Max (2026-10-01, q 1x16x1x128 GQA 16/8 over strided bf16 cache
  // views, fused vs composition alternating in one process, median of 3x200
  // one-eval calls): the arm wins at every k from 1 (214 vs 349 us) through
  // 7168 (1882 vs 2552 us) and stores identical words at all 20 grid
  // points, so it engages over the whole shared-memory stream. A width
  // without a measured winning range stays off this table and composes.
  struct DecodeBf16Window {
    uint32_t width;
    uint32_t k_min;
    uint32_t k_max;
  };
  constexpr DecodeBf16Window kDecodeBf16Windows[] = {
      {64, 256, 2048}, {128, 1, 7168}, {256, 12, 7168}};
  // Perf-only k window: bitwise identity holds for every k (both routes
  // store identical words), so the boundary cannot move a token - only the
  // wall. Width 64 keeps the measured 256..2048 window from the original
  // qualification. Width 256 re-measured on t6001-host (Qwen3.8 decode
  // shapes, one-call wall, 300 reps): the arm is at or above the
  // composition from 24 keys through the 128-key tie point and loses
  // beyond it (the single-workgroup-per-head walk loses to the
  // composition's parallel GEMV tiles once the key stream dominates), so
  // the arm engages from 12 keys - just under the 13-key first decode step
  // of a 12-token prompt - through 128; larger contexts keep the
  // composition. The 128 cap is also the measured-safe side of both
  // 2026-09-24 sweeps (private SDPA k512 receipt): the arm
  // wins through 192 keys, ties near 256-300, and loses 33-46% in the
  // 448..544 contract regime (502.9 vs 339.8 us at 512), where the shipped
  // <=2048 bound had been routing decode to the slower arm.
  const bool decode_bf16_ready =
      decode_caps.max_compute_work_group_invocations >= 256u &&
      decode_caps.max_compute_work_group_size[0] >= 256u &&
      decode_caps.max_compute_shared_memory_size >=
          decode_bf16_shared_required;
  const bool decode_bf16_probe = q.dtype() == bfloat16;
  const bool decode_route_ready =
      decode_bf16_probe ? decode_bf16_ready : decode_subgroup_ready;
  // Width-keyed engagement window lookup; only meaningful for the bf16
  // arm. f16 routes engage unconditionally on their compiled widths.
  const DecodeBf16Window* decode_window = nullptr;
  if (decode_bf16_probe) {
    for (const auto& candidate : kDecodeBf16Windows) {
      if (candidate.width == static_cast<uint32_t>(head_dim)) {
        decode_window = &candidate;
        break;
      }
    }
  }
  // Multi-token verify rows (q_len 2..16, causal, bf16, hd128): one
  // dispatch per (head, row); each row reproduces the single-query arm
  // over its visible key prefix, so verify rows are bit-identical to
  // the same tokens decoded alone. Read live; kill switch:
  // MLX_OMARCHY_SDPA_DECODE_ROWS=0.
  const bool sdpa_rows_disabled =
      []() {
        const char* env = omarchy::env_str("MLX_OMARCHY_SDPA_DECODE_ROWS");
        return env != nullptr && std::strcmp(env, "0") == 0;
      }();
  const bool sdpa_rows_route = decode_bf16_probe && !sdpa_rows_disabled &&
      do_causal_ && batch == 1 && q_len >= 2 && q_len <= 16 &&
      head_dim == 128 && v_dim == head_dim && k_len >= q_len &&
      k_len <= kDecodeBf16StreamKeys;
  // Verify rows on the split-K route (bf16, causal, batch 1, q_len 2..16, width 128 or 256): one pass-1 and pass-2 pair per row over that row's key
  // prefix, so each row is bit-equal to the same token decoded alone on the split route. Default on wherever the split route itself engages
  // (MLX_OMARCHY_SDPA_DECODE_SPLIT and the per-chip key threshold): past kDecodeBf16StreamKeys the alternative is the composed route, which
  // costs about 10x the split pair per row at 8K keys and grows with the cache. MLX_OMARCHY_SDPA_SPLIT_ROWS=0 keeps the composed route.
  const bool split_rows_route = decode_bf16_probe && do_causal_ && batch == 1 && q_len >= 2 && q_len <= 16 &&
      k_len >= q_len &&
      static_cast<uint32_t>(q_len) <=
          omarchy::sdpa_split_rows_max_q(decode_caps.device_name) &&
      decode_path_override("MLX_OMARCHY_SDPA_SPLIT_ROWS") != 0;
  // Batched decode (q_len 1, bf16, one-pass): workgroup z walks the batch
  // with per-row base offsets; each row runs the single-row arithmetic, so
  // B > 1 stays bit-identical to the composed route it replaces.
  // MLX_OMARCHY_SDPA_DECODE_BATCH=0 restores the batch == 1 gate; it is read
  // on every batched call, so it can be flipped inside one process.
  const bool decode_batch_ok = batch == 1 ||
      (decode_bf16_probe && q_len == 1 &&
          decode_path_override("MLX_OMARCHY_SDPA_DECODE_BATCH") != 0);
  // One-dispatch subgroup decode route (issue omarchy-mlx#985): bf16, head width 128, batch 1, one query token, 32 query heads
  // over 8 key-value heads, 512..640 visible keys. One 32-lane workgroup per query head walks its key-value head's whole key
  // axis in registers - no shared memory, no scratch, no second dispatch (sdpa_decode_onedisp.comp; unlike the online route
  // below it holds no shared-memory tile). Float32 arithmetic in a different order, so the result is not bit-equal to the
  // fused kernel (gated against a float64 reference in test_sdpa_split.cpp). Opt-in only: MLX_OMARCHY_SDPA_ONEDISP, any
  // non-empty value other than "0" selects it ahead of the routes below, "0" or unset keeps them unchanged. Needs 8-byte K
  // and V loads (element offsets, head strides and key strides multiples of 4) and a 32-lane subgroup with arithmetic ops.
  // Shapes or alignment outside the gate keep the old path unchanged.
  {
    const int onedisp_env = decode_path_override("MLX_OMARCHY_SDPA_ONEDISP");
    constexpr VkSubgroupFeatureFlags kOnedispSubgroupFeatures =
        VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;
    const bool onedisp_device_ready = decode_caps.subgroup_size == 32u &&
        decode_caps.max_compute_work_group_invocations >= 32u &&
        decode_caps.max_compute_work_group_size[0] >= 32u &&
        (decode_caps.subgroup_operations & kOnedispSubgroupFeatures) == kOnedispSubgroupFeatures;
    if (onedisp_env > 0 && onedisp_device_ready &&
        (decode_env == nullptr || std::strcmp(decode_env, "0") != 0) &&
        q.dtype() == bfloat16 && k.dtype() == bfloat16 && v.dtype() == bfloat16 && out.dtype() == bfloat16 &&
        inputs.size() == 3 && !has_sinks_ && !output_logsumexp_ && batch == 1 && q_len == 1 &&
        heads == 32 && kv_heads == 8 && head_dim == 128 && v_dim == head_dim &&
        k_len >= 512 && k_len <= 640 &&
        q.strides()[3] == 1 && k.strides()[3] == 1 && v.strides()[3] == 1 && out.strides()[3] == 1 &&
        k.strides()[1] % 4 == 0 && k.strides()[2] % 4 == 0 &&
        v.strides()[1] % 4 == 0 && v.strides()[2] % 4 == 0) {
      omarchy::ComputeParams onedisp_params;
      onedisp_params.lhs_offset = checked_item_offset(q, q.size(), tag, out);
      onedisp_params.rhs_offset = checked_item_offset(k, k.size(), tag, out);
      onedisp_params.aux_offset = checked_item_offset(v, v.size(), tag, out);
      onedisp_params.output_offset = checked_item_offset(out, out.size(), tag, out);
      if (onedisp_params.rhs_offset % 4u == 0u && onedisp_params.aux_offset % 4u == 0u) {
        out.set_data(allocate_omarchy(out.nbytes()));
        onedisp_params.count = checked_u32(out.size(), tag, out);
        onedisp_params.matrix_m = checked_u32(heads, tag, out);
        onedisp_params.matrix_k = checked_u32(k_len, tag, out);
        onedisp_params.alpha = scale_;
        onedisp_params.shape[0] = checked_u32(q.strides()[1], tag, out);
        onedisp_params.shape[1] = checked_u32(k.strides()[1], tag, out);
        onedisp_params.shape[2] = checked_u32(k.strides()[2], tag, out);
        onedisp_params.in_strides[1] = checked_u32(v.strides()[1], tag, out);
        onedisp_params.in_strides[2] = checked_u32(v.strides()[2], tag, out);
        onedisp_params.out_strides[0] = checked_u32(out.strides()[1], tag, out);
        std::array<omarchy::ComputeBinding, 4> onedisp_bindings{binding(q), binding(k), binding(v), binding(out)};
        encoder.dispatch_compute(
            omarchy::ComputeKernel::SdpaDecodeOnedispBF16Hd128, onedisp_bindings, onedisp_params, onedisp_params.matrix_m);
        return;
      }
    }
  }
  // Single-dispatch online-softmax bf16 decode route (HD=128 or HD=256,
  // batch 1, q_len 1): one 1024-thread (32-subgroup) or 512-thread (16-subgroup
  // for HD=256 when MLX_OMARCHY_SDPA_ONLINE=16) workgroup per query head,
  // coalesced K/V loads (uvec2 for HD=128, uvec4 for HD=256), zero scratch /
  // atomics / pass-2. MLX_OMARCHY_SDPA_ONLINE: "0" disables, "16" forces the
  // 16-subgroup HD=256 kernel, any other non-empty value forces 32-subgroup;
  // unset defers to an enabled split-K override, otherwise follows
  // omarchy::sdpa_online_default. A split override exported as "0" disables
  // it - it must not veto the online default (issue 1017: an arm that wrote
  // =0 instead of unsetting ran the legacy route).
  {
    const char* online_raw = omarchy::env_str("MLX_OMARCHY_SDPA_ONLINE");
    const int online_env = decode_path_override("MLX_OMARCHY_SDPA_ONLINE");
    const bool explicit_split_override =
        decode_path_override("MLX_OMARCHY_SDPA_DECODE_SPLIT") > 0 ||
        decode_path_override("MLX_OMARCHY_SDPA_SPLIT_PV") > 0 ||
        decode_path_override("MLX_OMARCHY_SDPA_SPLIT_BK64") > 0 ||
        decode_path_override("MLX_OMARCHY_SDPA_SPLIT_MERGE") > 0 ||
        decode_path_override("MLX_OMARCHY_SDPA_SPLIT_P1KV") > 0;
    const bool online_wanted = online_env > 0 ||
        (online_env < 0 && !explicit_split_override &&
         (head_dim == 128 || head_dim == 256) &&
         omarchy::sdpa_online_default(
             decode_caps.device_name,
             static_cast<uint32_t>(k_len),
             static_cast<int>(head_dim)));
    if (online_wanted) {
      const bool online_sg16 = head_dim == 256 && online_raw != nullptr &&
          std::strcmp(online_raw, "16") == 0;
      const uint32_t min_threads = online_sg16 ? 512u : 1024u;
      const uint32_t min_shared = online_sg16 ? 8320u : 16640u;
      constexpr VkSubgroupFeatureFlags kOnlineSubgroupFeatures =
          VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
          VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
      const bool online_device_ready =
          (decode_caps.subgroup_size == 32u ||
           decode_caps.subgroup_size_32_admitted_max_wg >= min_threads) &&
          decode_caps.max_compute_work_group_invocations >= min_threads &&
          decode_caps.max_compute_work_group_size[0] >= min_threads &&
          decode_caps.max_compute_shared_memory_size >= min_shared &&
          (decode_caps.subgroup_operations & kOnlineSubgroupFeatures) ==
              kOnlineSubgroupFeatures;
      const uint32_t online_align = head_dim == 256 ? 8u : 4u;
      if (online_device_ready &&
          (decode_env == nullptr || std::strcmp(decode_env, "0") != 0) &&
          q.dtype() == bfloat16 && k.dtype() == bfloat16 &&
          v.dtype() == bfloat16 && out.dtype() == bfloat16 &&
          inputs.size() == 3 && !has_sinks_ && !output_logsumexp_ &&
          batch == 1 && q_len == 1 &&
          (head_dim == 128 || head_dim == 256) && v_dim == head_dim &&
          k_len > 0 && kv_heads > 0 && heads % kv_heads == 0 &&
          q.strides()[3] == 1 && k.strides()[3] == 1 && v.strides()[3] == 1 &&
          k.strides()[1] % online_align == 0 &&
          k.strides()[2] % online_align == 0 &&
          v.strides()[1] % online_align == 0 &&
          v.strides()[2] % online_align == 0) {
        // A pending q-only rope fold skipped the rope that produced q;
        // this route binds the rope output, so replay it first.
        omarchy::abort_sdpa_online_rope(out, s);
        omarchy::ComputeParams online_params;
        online_params.rhs_offset = checked_item_offset(k, k.size(), tag, out);
        online_params.aux_offset = checked_item_offset(v, v.size(), tag, out);
        if (online_params.rhs_offset % online_align == 0u &&
            online_params.aux_offset % online_align == 0u) {
          online_params.matrix_m = checked_u32(heads, tag, out);
          online_params.matrix_n = checked_u32(kv_heads, tag, out);
          online_params.matrix_k = checked_u32(k_len, tag, out);
          online_params.alpha = scale_;
          online_params.lhs_offset = checked_item_offset(q, q.size(), tag, out);
          online_params.shape[0] = checked_u32(q.strides()[1], tag, out);
          online_params.shape[1] = checked_u32(k.strides()[1], tag, out);
          online_params.shape[2] = checked_u32(k.strides()[2], tag, out);
          online_params.in_strides[1] = checked_u32(v.strides()[1], tag, out);
          online_params.in_strides[2] = checked_u32(v.strides()[2], tag, out);
          if (encoder.device().compute().binding_limit() >= 5u) {
            if (auto og = resolve_sdpa_outgate(); og.has_value()) {
              array& tail_out = *og->tail;
              tail_out.set_data(allocate_omarchy(tail_out.nbytes()));
              encoder.add_temporary(tail_out);
              encoder.add_temporary(*og->gate);
              online_params.count = checked_u32(tail_out.size(), tag, out);
              online_params.output_offset =
                  checked_item_offset(tail_out, tail_out.size(), tag, out);
              online_params.out_strides[0] = checked_u32(head_dim, tag, out);
              online_params.out_strides[1] = og->gate_offset;
              online_params.out_strides[2] = og->gate_head_stride;
              std::array<omarchy::ComputeBinding, 5> og_bindings{
                  binding(q),
                  binding(k),
                  binding(v),
                  binding(tail_out),
                  binding(*og->gate)};
              const auto og_kernel = head_dim == 256
                  ? (online_sg16
                         ? omarchy::ComputeKernel::
                               SdpaDecodeOnlineOutgateSg16BF16Hd256
                         : omarchy::ComputeKernel::
                               SdpaDecodeOnlineOutgateSg32BF16Hd256)
                  : omarchy::ComputeKernel::
                        SdpaDecodeOnlineOutgateSg32BF16Hd128;
              encoder.dispatch_compute(
                  og_kernel, og_bindings, online_params,
                  online_params.matrix_m);
              omarchy::commit_sdpa_outgate(out);
              return;
            }
          }
          out.set_data(allocate_omarchy(out.nbytes()));
          online_params.count = checked_u32(out.size(), tag, out);
          online_params.output_offset =
              checked_item_offset(out, out.size(), tag, out);
          online_params.out_strides[0] = checked_u32(out.strides()[1], tag, out);
          std::array<omarchy::ComputeBinding, 4> online_bindings{
              binding(q), binding(k), binding(v), binding(out)};
          const auto online_kernel = head_dim == 256
              ? (online_sg16
                     ? omarchy::ComputeKernel::SdpaDecodeOnlineSg16BF16Hd256
                     : omarchy::ComputeKernel::SdpaDecodeOnlineSg32BF16Hd256)
              : omarchy::ComputeKernel::SdpaDecodeOnlineSg32BF16Hd128;
          encoder.dispatch_compute(
              online_kernel, online_bindings, online_params,
              online_params.matrix_m);
          return;
        }
      }
    }
    // Single-dispatch online-softmax bf16 decode route with additive bf16 mask
    // and/or attention sinks (HD=128, batch 1, q_len 1, any GQA ratio including
    // 24Q/8KV for Inkling-2-Mini). Engages across all k_len > 0 because neither
    // the unmasked online route nor split-K accepts sinks or per-head additive
    // masks; MLX_OMARCHY_SDPA_ONLINE=0 or MLX_OMARCHY_SDPA_DECODE=0 disables it.
    const bool has_arr_mask =
        (inputs.size() == 5) || (inputs.size() == 4 && !has_sinks_);
    if ((has_sinks_ || has_arr_mask) && online_env != 0 &&
        (decode_env == nullptr || std::strcmp(decode_env, "0") != 0) &&
        !(do_causal_ && has_arr_mask) && !output_logsumexp_ &&
        encoder.device().compute().binding_limit() >= 6u &&
        q.dtype() == bfloat16 && k.dtype() == bfloat16 &&
        v.dtype() == bfloat16 && out.dtype() == bfloat16 &&
        batch == 1 && q_len == 1 && head_dim == 128 && v_dim == 128 &&
        k_len > 0 && kv_heads > 0 && heads % kv_heads == 0 &&
        q.strides()[3] == 1 && k.strides()[3] == 1 && v.strides()[3] == 1 &&
        k.strides()[1] % 4 == 0 && k.strides()[2] % 4 == 0 &&
        v.strides()[1] % 4 == 0 && v.strides()[2] % 4 == 0) {
      constexpr uint32_t kMsThreads = 1024u;
      constexpr uint32_t kMsShared = 16640u;
      constexpr VkSubgroupFeatureFlags kMsFeatures =
          VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
          VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
      const bool ms_device_ready =
          (decode_caps.subgroup_size == 32u ||
           decode_caps.subgroup_size_32_admitted_max_wg >= kMsThreads) &&
          decode_caps.max_compute_work_group_invocations >= kMsThreads &&
          decode_caps.max_compute_work_group_size[0] >= kMsThreads &&
          decode_caps.max_compute_shared_memory_size >= kMsShared &&
          (decode_caps.subgroup_operations & kMsFeatures) == kMsFeatures;
      const array* mask_arr = has_arr_mask ? &inputs.at(3) : nullptr;
      const array* sinks_arr =
          has_sinks_ ? &inputs.at(inputs.size() - 1) : nullptr;
      const bool mask_ok = mask_arr == nullptr ||
          (mask_arr->dtype() == bfloat16 && mask_arr->ndim() == 4 &&
           mask_arr->shape(0) == 1 &&
           (mask_arr->shape(1) == 1 || mask_arr->shape(1) == heads) &&
           mask_arr->shape(2) == 1 && mask_arr->shape(3) == k_len &&
           mask_arr->offset() >= 0 && (mask_arr->offset() % 2) == 0 &&
           mask_arr->strides()[1] >= 0 && mask_arr->strides()[3] >= 0);
      const bool sinks_ok = sinks_arr == nullptr ||
          (sinks_arr->dtype() == bfloat16 && sinks_arr->ndim() == 1 &&
           sinks_arr->shape(0) == heads &&
           sinks_arr->offset() >= 0 && (sinks_arr->offset() % 2) == 0 &&
           sinks_arr->strides()[0] >= 0);
      if (ms_device_ready && mask_ok && sinks_ok) {
        omarchy::abort_sdpa_online_rope(out, s);
        omarchy::ComputeParams ms_params;
        ms_params.rhs_offset = checked_item_offset(k, k.size(), tag, out);
        ms_params.aux_offset = checked_item_offset(v, v.size(), tag, out);
        if ((ms_params.rhs_offset % 4u) == 0u &&
            (ms_params.aux_offset % 4u) == 0u) {
          out.set_data(allocate_omarchy(out.nbytes()));
          ms_params.count = checked_u32(out.size(), tag, out);
          ms_params.matrix_m = checked_u32(heads, tag, out);
          ms_params.matrix_n = checked_u32(kv_heads, tag, out);
          ms_params.matrix_k = checked_u32(k_len, tag, out);
          ms_params.alpha = scale_;
          ms_params.lhs_offset = checked_item_offset(q, q.size(), tag, out);
          ms_params.output_offset =
              checked_item_offset(out, out.size(), tag, out);
          ms_params.shape[0] = checked_u32(q.strides()[1], tag, out);
          ms_params.shape[1] = checked_u32(k.strides()[1], tag, out);
          ms_params.shape[2] = checked_u32(k.strides()[2], tag, out);
          ms_params.in_strides[1] = checked_u32(v.strides()[1], tag, out);
          ms_params.in_strides[2] = checked_u32(v.strides()[2], tag, out);
          ms_params.out_strides[0] = checked_u32(out.strides()[1], tag, out);
          ms_params.flags =
              (mask_arr != nullptr ? 1u : 0u) |
              (sinks_arr != nullptr ? 2u : 0u);
          if (mask_arr != nullptr) {
            ms_params.shape[3] = checked_u32(mask_arr->offset() / 2, tag, out);
            ms_params.in_strides[0] = mask_arr->shape(1) == 1
                ? 0u
                : checked_u32(mask_arr->strides()[1], tag, out);
            ms_params.in_strides[3] =
                checked_u32(mask_arr->strides()[3], tag, out);
          }
          if (sinks_arr != nullptr) {
            ms_params.aux_size = checked_u32(sinks_arr->offset() / 2, tag, out);
            ms_params.dims = checked_u32(sinks_arr->strides()[0], tag, out);
          }
          std::array<omarchy::ComputeBinding, 6> ms_bindings{
              binding(q),
              binding(k),
              binding(v),
              binding(out),
              mask_arr != nullptr ? binding(*mask_arr) : binding(q),
              sinks_arr != nullptr ? binding(*sinks_arr) : binding(q)};
          encoder.dispatch_compute(
              omarchy::ComputeKernel::SdpaDecodeOnlineMaskSinksSg32BF16Hd128,
              ms_bindings,
              ms_params,
              ms_params.matrix_m);
          return;
        }
      }
    }
  }
  // Split-K decode route (bf16, head width 128 or 256, one query token, batch 1): pass 1 per (key-value head, block of 128 keys) for the
  // query heads that share the key-value head, pass 2 per query head (sdpa_decode_split_p1.comp, sdpa_decode_split_p2.comp). The
  // fused kernel above is one 256-thread workgroup per query head, a serial chain at decode lengths; this route spreads the keys over
  // blocks and reads each K and V row once per group. Float32 arithmetic in a different order, so the result is not bit-equal to the
  // fused kernel (gated against a float64 reference in test_sdpa_split.cpp). MLX_OMARCHY_SDPA_DECODE_SPLIT: any non-empty value other than "0" forces the route, "0" disables it, unset or empty
  // follows omarchy::sdpa_split_default. Needs 16-byte K rows (element offset and strides multiples of 8) and even V offset and strides.
  {
    const int split_env = decode_path_override("MLX_OMARCHY_SDPA_DECODE_SPLIT");
    const uint32_t split_group = (kv_heads > 0 && heads % kv_heads == 0) ? static_cast<uint32_t>(heads / kv_heads) : 0u;
    constexpr VkSubgroupFeatureFlags kSplitSubgroupFeatures =
        VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;
    const bool split_device_ready = decode_caps.subgroup_size == 32u &&
        decode_caps.max_compute_work_group_invocations >= 128u &&
        decode_caps.max_compute_work_group_size[0] >= 128u &&
        (decode_caps.subgroup_operations & kSplitSubgroupFeatures) == kSplitSubgroupFeatures;
    const bool split_wanted = split_env > 0 ||
        (split_env < 0 && omarchy::sdpa_split_default(decode_caps.device_name, static_cast<uint32_t>(k_len), head_dim));
    if (split_wanted && split_device_ready &&
        (decode_env == nullptr || std::strcmp(decode_env, "0") != 0) &&
        q.dtype() == bfloat16 && k.dtype() == bfloat16 && v.dtype() == bfloat16 && out.dtype() == bfloat16 &&
        inputs.size() == 3 && !has_sinks_ && !output_logsumexp_ && batch == 1 && (q_len == 1 || split_rows_route) &&
        (head_dim == 128 || head_dim == 256) && v_dim == head_dim && k_len > 0 && 1048577 > k_len &&
        (split_group == 1u || split_group == 2u || split_group == 4u || split_group == 8u) &&
        q.strides()[3] == 1 && k.strides()[3] == 1 && v.strides()[3] == 1 &&
        k.strides()[1] % 8 == 0 && k.strides()[2] % 8 == 0 && v.strides()[1] % 2 == 0 && v.strides()[2] % 2 == 0) {
      omarchy::ComputeParams split_params;
      split_params.rhs_offset = checked_item_offset(k, k.size(), tag, out);
      split_params.aux_offset = checked_item_offset(v, v.size(), tag, out);
      if (split_params.rhs_offset % 8u == 0u && split_params.aux_offset % 2u == 0u) {
        split_params.count = checked_u32(out.size(), tag, out);
        split_params.matrix_m = checked_u32(heads, tag, out);
        split_params.matrix_n = checked_u32(kv_heads, tag, out);
        split_params.matrix_k = checked_u32(k_len, tag, out);
        split_params.alpha = scale_;
        split_params.lhs_offset = checked_item_offset(q, q.size(), tag, out);
        split_params.shape[0] = checked_u32(q.strides()[1], tag, out);
        split_params.shape[1] = checked_u32(k.strides()[1], tag, out);
        split_params.shape[2] = checked_u32(k.strides()[2], tag, out);
        split_params.shape[3] = checked_u32(q.strides()[3], tag, out);
        split_params.in_strides[0] = checked_u32(k.strides()[3], tag, out);
        split_params.in_strides[1] = checked_u32(v.strides()[1], tag, out);
        split_params.in_strides[2] = checked_u32(v.strides()[2], tag, out);
        split_params.in_strides[3] = checked_u32(v.strides()[3], tag, out);
        const bool split_wide = head_dim == 256;
        // Value-phase variant (8-byte value loads, 32 keys per lane chain instead of 128): MLX_OMARCHY_SDPA_SPLIT_PV, any non-empty value other than "0" selects it,
        // unset or empty follows omarchy::sdpa_split_pv_default. Needs V element offset, head stride and key stride multiples of 4.
        const int pv_env = decode_path_override("MLX_OMARCHY_SDPA_SPLIT_PV");
        const bool pv_aligned = split_params.aux_offset % 4u == 0u && v.strides()[1] % 4 == 0 && v.strides()[2] % 4 == 0;
        const bool pv = !split_wide && pv_aligned && (pv_env > 0 || (pv_env < 0 && omarchy::sdpa_split_pv_default(decode_caps.device_name, static_cast<uint32_t>(k_len))));
        // 64-key blocks (twice the workgroups, half the K-load chain per thread; sdpa_decode_split_p1v_bk64.comp): MLX_OMARCHY_SDPA_SPLIT_BK64, any non-empty value other than "0" selects it,
        // unset or empty follows omarchy::sdpa_split_bk64_default. Value-phase variant with four query heads per key-value head only.
        const int bk64_env = decode_path_override("MLX_OMARCHY_SDPA_SPLIT_BK64");
        // The kernel loads Q through the same 16-byte path as K (one uvec4 per
        // 8 dims), so the query element offset and head stride must be
        // multiples of 8.
        const bool bk64_q_aligned =
            split_params.lhs_offset % 8u == 0u && q.strides()[1] % 8 == 0;
        const bool bk64 = pv && split_group == 4u && bk64_q_aligned && (bk64_env > 0 || (bk64_env < 0 && omarchy::sdpa_split_bk64_default(decode_caps.device_name, static_cast<uint32_t>(k_len))));
        uint32_t split_block_keys = bk64 ? 64u : 128u;
        // Width 256 (the Qwen3.5 and Qwen3.8 full-attention layers): the value-phase variant has its own rule, omarchy::sdpa_split_pv_wide
        // (unset follows the per-chip default, "0" keeps the old pass 1, any other value selects the variant).
        const bool pv_wide = omarchy::sdpa_split_pv_wide(head_dim, split_group, static_cast<uint32_t>(kv_heads), pv_env, static_cast<uint32_t>(k_len),
                                                         decode_caps.device_name, split_params.aux_offset, v.strides()[1], v.strides()[2]);
        omarchy::ComputeKernel split_p1 = pv ? omarchy::ComputeKernel::SdpaDecodeSplitP1VR4BF16Hd128 : omarchy::ComputeKernel::SdpaDecodeSplitP1R4BF16Hd128;
        if (split_wide) {
          split_p1 = split_group == 1u ? omarchy::ComputeKernel::SdpaDecodeSplitP1R1BF16Hd256
              : split_group == 2u ? omarchy::ComputeKernel::SdpaDecodeSplitP1R2BF16Hd256
              : split_group == 8u ? omarchy::ComputeKernel::SdpaDecodeSplitP1R8BF16Hd256
                                  : pv_wide ? omarchy::ComputeKernel::SdpaDecodeSplitP1VR4BF16Hd256
                                            : omarchy::ComputeKernel::SdpaDecodeSplitP1R4BF16Hd256;
        } else if (split_group == 1u) {
          split_p1 = pv ? omarchy::ComputeKernel::SdpaDecodeSplitP1VR1BF16Hd128 : omarchy::ComputeKernel::SdpaDecodeSplitP1R1BF16Hd128;
        } else if (split_group == 2u) {
          split_p1 = pv ? omarchy::ComputeKernel::SdpaDecodeSplitP1VR2BF16Hd128 : omarchy::ComputeKernel::SdpaDecodeSplitP1R2BF16Hd128;
        } else if (split_group == 8u) {
          split_p1 = pv ? omarchy::ComputeKernel::SdpaDecodeSplitP1VR8BF16Hd128 : omarchy::ComputeKernel::SdpaDecodeSplitP1R8BF16Hd128;
        }
        if (bk64) {
          split_p1 = omarchy::ComputeKernel::SdpaDecodeSplitP1VBk64R4BF16Hd128;
        }
        // Single-dispatch variant (value-phase pass 1 with the merge folded into the last block's workgroup,
        // sdpa_decode_split_p1m.comp): MLX_OMARCHY_SDPA_SPLIT_MERGE, same flag contract as the other split switches. Pass-1
        // workgroups bump a per-head slot in the encoder's persistent counter pool and the last finisher runs the merge
        // inline and resets the slot, so the route is one dispatch per call. Prototype on the width-128 value-phase
        // route only, four query heads per key-value head.
        const int merge_env = decode_path_override("MLX_OMARCHY_SDPA_SPLIT_MERGE");
        // An explicit select beats the bk64 default (the merge prototype is its own pass 1); an unset flag keeps
        // bk64's route because the merge's block counter only covers the 128-key value-phase shape.
        bool split_merge = pv && !split_wide && split_group == 4u &&
            encoder.device().compute().binding_limit() >= 6 &&
            (merge_env > 0 || (merge_env < 0 && !bk64 && omarchy::sdpa_split_merge_default(decode_caps.device_name, static_cast<uint32_t>(k_len))));
        const uint32_t split_rows = split_rows_route ? static_cast<uint32_t>(q_len) : 1u;
        // M2D-4: fold the query's rope_rms_norm into the 64-key value-phase
        // pass 1 when the tape planned a q-only rope fold for this node
        // (fused_chain.cpp). The folded build needs two extra binding
        // slots (norm weight + rope offsets) and reproduces the
        // shared-tree norm at row length 128 bit for bit. Anything else
        // replays the skipped rope and rides the unfused pass 1.
        const omarchy::SdpaOnlineRopeCtx* split_qrope = nullptr;
        if (bk64 && head_dim == 128 && split_rows == 1u && !split_merge &&
            encoder.device().compute().binding_limit() >= 6u) {
          const auto* rctx = omarchy::find_sdpa_split_qrope(out, s);
          if (rctx != nullptr && rctx->has_norm &&
              rctx->rope_dims == static_cast<int>(head_dim) &&
              (rctx->rope_dims % 2) == 0 && rctx->q_weight != nullptr &&
              rctx->offset != nullptr) {
            split_qrope = rctx;
            split_p1 = omarchy::ComputeKernel::SdpaDecodeSplitP1VBk64R4BF16Hd128Qrope;
          }
        }
        if (split_qrope == nullptr) {
          // No fold (or the fold contract refused): a pending q-only plan
          // must replay its skipped rope before the unfused bindings
          // read q.
          omarchy::abort_sdpa_online_rope(out, s);
        } else {
          encoder.add_temporary(*split_qrope->q_raw);
          encoder.add_temporary(*split_qrope->q_weight);
          encoder.add_temporary(*split_qrope->offset);
        }
        omarchy::ComputeKernel split_p2 = split_wide ? omarchy::ComputeKernel::SdpaDecodeSplitP2BF16Hd256
            : bk64 ? omarchy::ComputeKernel::SdpaDecodeSplitP2Bk64BF16Hd128 : omarchy::ComputeKernel::SdpaDecodeSplitP2BF16Hd128;
        // Coalesced-K+V split-K pass 1 (MLX_OMARCHY_SDPA_SPLIT_P1KV=32|64|128,
        // otherwise omarchy::sdpa_split_p1kv_default).
        const int p1kv_bk = [&]() -> int {
          const char* raw = std::getenv("MLX_OMARCHY_SDPA_SPLIT_P1KV");
          if (raw == nullptr || raw[0] == '\0') {
            return static_cast<int>(omarchy::sdpa_split_p1kv_default(
                decode_caps.device_name,
                static_cast<int>(head_dim),
                static_cast<uint32_t>(k_len)));
          }
          return std::atoi(raw);
        }();
        const bool p1kv_v_aligned = split_wide
            ? (split_params.aux_offset % 8u == 0u && v.strides()[1] % 8 == 0 && v.strides()[2] % 8 == 0)
            : pv_aligned;
        const bool p1kv_shuffle_ok = split_wide ||
            ((decode_caps.subgroup_operations & VK_SUBGROUP_FEATURE_SHUFFLE_BIT) != 0u);
        if ((p1kv_bk == 32 || p1kv_bk == 64 || p1kv_bk == 128) &&
            split_group == 4u && p1kv_v_aligned && p1kv_shuffle_ok) {
          split_merge = false;
          split_block_keys = static_cast<uint32_t>(p1kv_bk);
          if (split_wide) {
            if (p1kv_bk == 32) {
              split_p1 = omarchy::ComputeKernel::SdpaDecodeSplitP1KVBk32R4BF16Hd256;
              split_p2 = omarchy::ComputeKernel::SdpaDecodeSplitP2Bk32BF16Hd256;
            } else if (p1kv_bk == 64) {
              split_p1 = omarchy::ComputeKernel::SdpaDecodeSplitP1KVBk64R4BF16Hd256;
              split_p2 = omarchy::ComputeKernel::SdpaDecodeSplitP2Bk64BF16Hd256;
            } else {
              split_p1 = omarchy::ComputeKernel::SdpaDecodeSplitP1KVBk128R4BF16Hd256;
              split_p2 = omarchy::ComputeKernel::SdpaDecodeSplitP2BF16Hd256;
            }
          } else {
            if (p1kv_bk == 32) {
              split_p1 = omarchy::ComputeKernel::SdpaDecodeSplitP1KVBk32R4BF16Hd128;
              split_p2 = omarchy::ComputeKernel::SdpaDecodeSplitP2Bk32BF16Hd128;
            } else if (p1kv_bk == 64) {
              split_p1 = omarchy::ComputeKernel::SdpaDecodeSplitP1KVBk64R4BF16Hd128;
              split_p2 = omarchy::ComputeKernel::SdpaDecodeSplitP2Bk64BF16Hd128;
            } else {
              split_p1 = omarchy::ComputeKernel::SdpaDecodeSplitP1KVBk128R4BF16Hd128;
              split_p2 = omarchy::ComputeKernel::SdpaDecodeSplitP2BF16Hd128;
            }
          }
        }
        std::optional<ResolvedSdpaOutgate> split_og;
        omarchy::ComputeKernel split_p2_og = split_p2;
        if (split_rows == 1u && !split_merge) {
          bool has_og_kernel = true;
          if (split_p2 == omarchy::ComputeKernel::SdpaDecodeSplitP2BF16Hd256) {
            split_p2_og =
                omarchy::ComputeKernel::SdpaDecodeSplitP2OutgateBF16Hd256;
          } else if (
              split_p2 ==
              omarchy::ComputeKernel::SdpaDecodeSplitP2Bk32BF16Hd256) {
            split_p2_og =
                omarchy::ComputeKernel::SdpaDecodeSplitP2OutgateBk32BF16Hd256;
          } else if (
              split_p2 ==
              omarchy::ComputeKernel::SdpaDecodeSplitP2Bk64BF16Hd256) {
            split_p2_og =
                omarchy::ComputeKernel::SdpaDecodeSplitP2OutgateBk64BF16Hd256;
          } else if (
              split_p2 == omarchy::ComputeKernel::SdpaDecodeSplitP2BF16Hd128) {
            split_p2_og =
                omarchy::ComputeKernel::SdpaDecodeSplitP2OutgateBF16Hd128;
          } else {
            has_og_kernel = false;
          }
          if (has_og_kernel) {
            split_og = resolve_sdpa_outgate();
          }
        }
        if (split_og.has_value()) {
          array& tail_out = *split_og->tail;
          tail_out.set_data(allocate_omarchy(tail_out.nbytes()));
          encoder.add_temporary(tail_out);
          encoder.add_temporary(*split_og->gate);
          split_params.output_offset =
              checked_item_offset(tail_out, tail_out.size(), tag, out);
        } else {
          out.set_data(allocate_omarchy(out.nbytes()));
          split_params.output_offset =
              checked_item_offset(out, out.size(), tag, out);
        }
        const uint32_t split_q_offset = split_params.lhs_offset;
        const uint32_t split_out_offset = split_params.output_offset;
        const uint32_t split_q_row = checked_u32(q.strides()[2], tag, out);
        const uint32_t split_out_row = checked_u32(out.strides()[2], tag, out);
        split_params.out_strides[0] = split_rows > 1u ? checked_u32(out.strides()[1], tag, out) : 0u;
        // Verify rows: row r sees the first k_len - q_len + 1 + r keys; each row runs the one-token pair on its own scratch.
        // The merge kernel is the 128-key pass 1 even when the bk64 default is on — its grid must count 128-key blocks
        // or the extra workgroups write out-of-range headers into the next head's block 0.
        const uint32_t p1_block_keys = split_merge ? 128u : split_block_keys;
        for (uint32_t row = 0; row < split_rows; ++row) {
          const uint32_t row_k = static_cast<uint32_t>(k_len) - (split_rows - 1u - row);
          const uint32_t row_blocks = (row_k + p1_block_keys - 1u) / p1_block_keys;
          const uint64_t scratch_floats = static_cast<uint64_t>(heads) * row_blocks * static_cast<uint64_t>(head_dim + 4);
          array scratch(Shape{static_cast<int>(scratch_floats)}, float32, nullptr, {});
          scratch.set_data(allocate_omarchy(scratch.nbytes()));
          encoder.add_temporary(scratch);
          split_params.matrix_k = row_k;
          split_params.lhs_offset = split_q_offset + row * split_q_row;
          split_params.output_offset = split_out_offset + row * split_out_row;
          if (split_merge) {
            std::array<omarchy::ComputeBinding, 6> merge_bindings{
                binding(q), binding(k), binding(v), binding(scratch), binding(out),
                encoder.sdpa_merge_counters(split_params.matrix_m)};
            encoder.dispatch_compute(omarchy::ComputeKernel::SdpaDecodeSplitP1MR4BF16Hd128,
                                     merge_bindings, split_params, split_params.matrix_n, row_blocks);
          } else if (split_qrope != nullptr) {
            const uint32_t save_matrix_m = split_params.matrix_m;
            const uint32_t save_out_offset = split_params.output_offset;
            const uint32_t save_lhs_offset = split_params.lhs_offset;
            const uint32_t save_shape0 = split_params.shape[0];
            const uint32_t save_shape3 = split_params.shape[3];
            // The rope fields ride the split kernel's free push fields
            // (the p1v_bk64 SDPA_QROPE contract): eps bits, rope scale
            // bits, freq exponent log(base)/half_dims, half dims, the row
            // time index, the offsets buffer offset, the weight offset.
            split_params.operation =
                std::bit_cast<uint32_t>(split_qrope->norm_eps);
            split_params.lhs_size =
                std::bit_cast<uint32_t>(split_qrope->rope_scale);
            split_params.beta = static_cast<float>(
                std::log(static_cast<double>(split_qrope->rope_base)) /
                static_cast<double>(split_qrope->rope_dims / 2));
            split_params.dims =
                static_cast<uint32_t>(split_qrope->rope_dims / 2);
            split_params.matrix_m = 0u;
            split_params.aux_size = checked_item_offset(
                *split_qrope->q_weight, split_qrope->q_weight->size(), tag, out);
            split_params.output_offset = checked_item_offset(
                *split_qrope->offset, split_qrope->offset->size(), tag, out);
            split_params.lhs_offset = checked_item_offset(
                *split_qrope->q_raw, split_qrope->q_raw->size(), tag, out);
            split_params.shape[0] = split_qrope->q_head_stride;
            split_params.shape[3] = 1u;
            std::array<omarchy::ComputeBinding, 6> split_bindings{
                binding(*split_qrope->q_raw),
                binding(k),
                binding(v),
                binding(scratch),
                binding(*split_qrope->q_weight),
                binding(*split_qrope->offset)};
            encoder.dispatch_compute(split_p1, split_bindings, split_params, split_params.matrix_n, row_blocks);
            split_params.matrix_m = save_matrix_m;
            split_params.output_offset = save_out_offset;
            split_params.lhs_offset = save_lhs_offset;
            split_params.shape[0] = save_shape0;
            split_params.shape[3] = save_shape3;
            std::array<omarchy::ComputeBinding, 2> split_pass2{binding(scratch), binding(out)};
            encoder.dispatch_compute(split_p2, split_pass2, split_params, split_params.matrix_m);
            omarchy::commit_sdpa_online_rope(out);
          } else {
            std::array<omarchy::ComputeBinding, 4> split_bindings{binding(q), binding(k), binding(v), binding(scratch)};
            encoder.dispatch_compute(split_p1, split_bindings, split_params, split_params.matrix_n, row_blocks);
            if (split_og.has_value()) {
              split_params.out_strides[0] = checked_u32(head_dim, tag, out);
              split_params.out_strides[1] = split_og->gate_offset;
              split_params.out_strides[2] = split_og->gate_head_stride;
              std::array<omarchy::ComputeBinding, 3> split_pass2_og{
                  binding(scratch),
                  binding(*split_og->tail),
                  binding(*split_og->gate)};
              encoder.dispatch_compute(
                  split_p2_og, split_pass2_og, split_params,
                  split_params.matrix_m);
              omarchy::commit_sdpa_outgate(out);
            } else {
              std::array<omarchy::ComputeBinding, 2> split_pass2{binding(scratch), binding(out)};
              encoder.dispatch_compute(split_p2, split_pass2, split_params, split_params.matrix_m);
            }
          }
        }
        return;
      }
    }
  }
  // Neither fused nor split took this call: a pending q-only rope fold
  // still holds its skipped rope; replay it before the paths below read
  // the rope's output.
  omarchy::abort_sdpa_online_rope(out, s);
  std::optional<omarchy::SdpaDecodeMaskLayout> decode_mask;
  omarchy::ComputeBinding mask_binding{};
  if (inputs.size() == 4 && !has_sinks_ && !do_causal_ &&
      batch == 2 && q_len == 1 && head_dim == 128 && decode_bf16_probe &&
      !bf16_fast && encoder.device().compute().binding_limit() >= 5 &&
      omarchy::sdpa_decode_mask_fused_enabled(
          omarchy::env_str("MLX_OMARCHY_SDPA_DECODE_BOOL_MASK"))) {
    const auto& mask = inputs[3];
    if (mask.dtype() == bfloat16 && mask.ndim() == 4 &&
        mask.shape(0) == batch && mask.shape(1) == heads &&
        mask.shape(2) == 1 && mask.shape(3) == k_len && k_len > 0 &&
        mask.offset() >= 0 && mask.offset() % mask.itemsize() == 0) {
      const auto offset = static_cast<uint64_t>(mask.offset());
      mask_binding = binding(mask);
      if (offset < mask_binding.range) {
        decode_mask = omarchy::sdpa_decode_mask_layout(
            offset / mask.itemsize(), (mask_binding.range - offset) / mask.itemsize(),
            mask.strides()[0], mask.strides()[1], mask.strides()[3],
            batch, heads, k_len);
      }
    }
  }
  if ((decode_env == nullptr || std::strcmp(decode_env, "0") != 0) &&
      decode_route_ready && (inputs.size() == 3 || decode_mask) && !has_sinks_ &&
      !output_logsumexp_ && decode_batch_ok &&
      (q_len == 1 || sdpa_rows_route) &&
      (q.dtype() == float16 || q.dtype() == bfloat16) &&
      ((q.dtype() == float16 &&
           ((head_dim == 64 && v_dim == 64) ||
               (head_dim == 128 && v_dim == 128))) ||
          (decode_bf16_probe && head_dim % 32 == 0 && head_dim >= 32 &&
               head_dim <= 256 && v_dim == head_dim &&
               decode_window != nullptr)) &&
      k_len > 0 &&
      (q.dtype() != bfloat16 ||
          (k_len >= decode_window->k_min && k_len <= decode_window->k_max)) &&
      q.strides()[3] == 1 && k.strides()[3] == 1 && v.strides()[3] == 1) {
    const bool decode_bf16 = decode_bf16_probe;
    // f16 lanes carry SDPA_DIM/64 dim pairs; the bf16 arm's shared layout
    // is width-driven inside the shader, so it keeps one pair here.
    const uint32_t decode_pairs =
        decode_bf16 ? 1u : static_cast<uint32_t>(head_dim) / 64u;
    auto decode_kernel_name = [&]() {
      if (decode_bf16) {
        switch (head_dim) {
          case 32:
            return "SdpaDecodeNativeBF16Hd32";
          case 96:
            return "SdpaDecodeNativeBF16Hd96";
          case 128:
            return "SdpaDecodeNativeBF16Hd128";
          case 160:
            return "SdpaDecodeNativeBF16Hd160";
          case 192:
            return "SdpaDecodeNativeBF16Hd192";
          case 224:
            return "SdpaDecodeNativeBF16Hd224";
          case 256:
            return "SdpaDecodeNativeBF16Hd256";
          default:
            return "SdpaDecodeNativeBF16";
        }
      }
      return head_dim == 128 ? "SdpaDecodeNativeF16Hd128"
                             : "SdpaDecodeNativeF16";
    };
    auto one_pass_kernel = [&]() {
      if (decode_bf16) {
        switch (head_dim) {
          case 32:
            return omarchy::ComputeKernel::SdpaDecodeNativeBF16Hd32;
          case 96:
            return omarchy::ComputeKernel::SdpaDecodeNativeBF16Hd96;
          case 128:
            return omarchy::ComputeKernel::SdpaDecodeNativeBF16Hd128;
          case 160:
            return omarchy::ComputeKernel::SdpaDecodeNativeBF16Hd160;
          case 192:
            return omarchy::ComputeKernel::SdpaDecodeNativeBF16Hd192;
          case 224:
            return omarchy::ComputeKernel::SdpaDecodeNativeBF16Hd224;
          case 256:
            return omarchy::ComputeKernel::SdpaDecodeNativeBF16Hd256;
          default:
            return omarchy::ComputeKernel::SdpaDecodeNativeBF16;
        }
      }
      return head_dim == 128
          ? omarchy::ComputeKernel::SdpaDecodeNativeF16Hd128
          : omarchy::ComputeKernel::SdpaDecodeNativeF16;
    };
    out.set_data(allocate_omarchy(out.nbytes()));
    omarchy::ComputeParams params;
    params.count = checked_u32(out.size(), tag, out);
    params.matrix_m = checked_u32(heads, tag, out);
    params.matrix_n = checked_u32(kv_heads, tag, out);
    params.matrix_k = checked_u32(k_len, tag, out);
    params.alpha = scale_;
    // Two-pass block count from sdpa_decode_f16_two_pass_blocks (0 selects
    // the one-pass 32-SIMD decode kernel). bf16 always runs one-pass (see
    // above).
    params.flags = decode_bf16
        ? 0u
        : omarchy::sdpa_decode_f16_two_pass_blocks(params.matrix_k);
    params.lhs_offset = checked_item_offset(q, q.size(), tag, out);
    params.rhs_offset = checked_item_offset(k, k.size(), tag, out);
    params.aux_offset = checked_item_offset(v, v.size(), tag, out);
    params.output_offset = checked_item_offset(out, out.size(), tag, out);
    params.shape[0] = checked_u32(q.strides()[1], tag, out);
    params.shape[1] = checked_u32(k.strides()[1], tag, out);
    params.shape[2] = checked_u32(k.strides()[2], tag, out);
    params.shape[3] = checked_u32(q.strides()[3], tag, out);
    params.in_strides[0] = checked_u32(k.strides()[3], tag, out);
    params.in_strides[1] = checked_u32(v.strides()[1], tag, out);
    params.in_strides[2] = checked_u32(v.strides()[2], tag, out);
    params.in_strides[3] = checked_u32(v.strides()[3], tag, out);
    std::array<omarchy::ComputeBinding, 4> bindings{
        binding(q), binding(k), binding(v), binding(out)};
    // The bf16 arm uses neither the cooperative matrix nor subgroup
    // operations; only the f16 arm depends on the gate above.
    if (!decode_bf16) {
      omarchy::capsim::require_backed(
          encoder.device(),
          decode_caps,
          decode_subgroup_ready,
          decode_kernel_name(),
          "cooperative_matrix_fp32_8x8x8+subgroup32_basic_arithmetic_shuffle+"
          "workgroup_limits+shared_memory_limit_bytes",
          decode_subgroup_gate(encoder.device().hardware_capabilities()));
    }
    if (params.flags != 0u) {
      // Native-shape per-block two-pass (f16 only; bf16 always one-pass).
      // The fused kernel keeps one workgroup per head, so its walk runs
      // k/32 sequential key-steps per subgroup no matter how the blocks
      // split; native Metal instead grids heads x blocks with one 32-thread
      // simdgroup per block, dropping the serial depth to ~k/blocks with
      // heads*blocks concurrent chains. Pass 1 reproduces the fused
      // kernel's per-block loop exactly and stores the same f16/f32 block
      // partials; pass 2 folds them with the fused kernel's pass-2 code
      // unchanged, so the pair is bit-identical to the fused two-pass.
      const uint32_t blocks = params.flags;
      // Scratch words per head: blocks max + blocks sum +
      // blocks*32*PAIRS packed f16 output-pair words (uint32 each),
      // matching the shaders' SCRATCH_STRIDE_FACTOR layout.
      const uint64_t scratch_words = static_cast<uint64_t>(heads) * blocks *
          (2u + 32u * decode_pairs);
      array scratch(
          Shape{static_cast<int>(scratch_words)}, uint32, nullptr, {});
      scratch.set_data(allocate_omarchy(scratch.nbytes()));
      encoder.add_temporary(scratch);
      std::array<omarchy::ComputeBinding, 4> pass1_bindings{
          binding(q), binding(k), binding(v), binding(scratch)};
      omarchy::ComputeParams pass1_params = params;
      pass1_params.count = checked_u32(scratch_words, tag, out);
      encoder.dispatch_compute(
          head_dim == 128
              ? omarchy::ComputeKernel::SdpaDecodeNativeTwoPassP1F16Hd128
              : omarchy::ComputeKernel::SdpaDecodeNativeTwoPassP1F16,
          pass1_bindings,
          pass1_params,
          params.matrix_m,
          blocks);
      std::array<omarchy::ComputeBinding, 2> pass2_bindings{
          binding(scratch), binding(out)};
      encoder.dispatch_compute(
          head_dim == 128
              ? omarchy::ComputeKernel::SdpaDecodeNativeTwoPassP2F16Hd128
              : omarchy::ComputeKernel::SdpaDecodeNativeTwoPassP2F16,
          pass2_bindings,
          params,
          params.matrix_m);
      return;
    }
    if (sdpa_rows_route) {
      // One dispatch per (head, row): gl_WorkGroupID.y selects the
      // verify row; the kernel derives each row's causal key bound from
      // dims (q_len) and walks the single-query arm over the visible
      // prefix. out_strides[0] carries the q row stride (D);
      // out_strides[1]/[2] carry the out head/row strides so the
      // out-transpose fold can store (1,S,H*D) directly.
      params.dims = checked_u32(q_len, tag, out);
      params.out_strides[0] = checked_u32(q.strides()[2], tag, out);
      // A planned materializing Reshape whose view chain maps out's
      // (1,H,S,D) layout to (1,S,H*D) takes the kernel's store into its
      // own buffer — head stride D, row stride H*D — and the transpose
      // copy dispatch is skipped. The dispatch re-verifies the reshape's
      // shape contract; any mismatch keeps the ordinary path and the
      // reshape evaluates normally.
      if (const array* transpose_plan =
              omarchy::find_sdpa_transpose_out(out);
          transpose_plan != nullptr &&
          transpose_plan->shape() == Shape{1, q_len, heads * head_dim} &&
          transpose_plan->dtype() == bfloat16 &&
          transpose_plan->primitive().stream() == s &&
          transpose_plan->data_shared_ptr() == nullptr &&
          out.flags().contiguous) {
        array& transpose_out =
            const_cast<array&>(*transpose_plan);
        transpose_out.set_data(
            allocate_omarchy(transpose_out.nbytes()));
        encoder.add_temporary(transpose_out);
        std::array<omarchy::ComputeBinding, 4> transpose_bindings{
            binding(q),
            binding(k),
            binding(v),
            binding(transpose_out)};
        params.output_offset = checked_item_offset(
            transpose_out, transpose_out.size(), tag, out);
        params.out_strides[1] = checked_u32(head_dim, tag, out);
        params.out_strides[2] =
            checked_u32(heads * head_dim, tag, out);
        encoder.dispatch_compute(
            omarchy::ComputeKernel::SdpaDecodeRowsBF16Hd128,
            transpose_bindings,
            params,
            params.matrix_m,
            static_cast<uint32_t>(q_len));
        omarchy::commit_sdpa_transpose_out(out);
        return;
      }
      params.out_strides[1] = checked_u32(out.strides()[1], tag, out);
      params.out_strides[2] = checked_u32(out.strides()[2], tag, out);
      encoder.dispatch_compute(
          omarchy::ComputeKernel::SdpaDecodeRowsBF16Hd128,
          bindings,
          params,
          params.matrix_m,
          static_cast<uint32_t>(q_len));
      return;
    }
    // Batch strides for workgroup z: q out_strides[2], k lhs_size, v
    // rhs_size, out out_strides[3]. Batch 1 dispatches z = 0 only.
    params.out_strides[2] = checked_u32(q.strides()[0], tag, out);
    params.out_strides[3] = checked_u32(out.strides()[0], tag, out);
    params.lhs_size = checked_u32(k.strides()[0], tag, out);
    params.rhs_size = checked_u32(v.strides()[0], tag, out);
    if (decode_mask) {
      params.aux_size = decode_mask->offset;
      params.reduce_size = decode_mask->batch;
      params.output_size = decode_mask->head;
      params.operation = decode_mask->key;
      std::array<omarchy::ComputeBinding, 5> masked_bindings{
          bindings[0], bindings[1], bindings[2], bindings[3], mask_binding};
      encoder.dispatch_compute(
          omarchy::ComputeKernel::SdpaDecodeMaskedBF16Hd128,
          masked_bindings, params, params.matrix_m, 1u, static_cast<uint32_t>(batch));
      return;
    }
    encoder.dispatch_compute(
        one_pass_kernel(),
        bindings,
        params,
        params.matrix_m,
        1u,
        static_cast<uint32_t>(batch));
    return;
  }
  // Route order for bf16 prefill (2026-10-09, TFProf receipt, 16-inch M1 Max G13C):
  // the chunked composed route measured 782 GMAC/s at the H3 demo shape
  // (56 heads, 6417 rows) against the flash kernel's 245 - 3.2x - with
  // route agreement at bf16 granularity (max abs diff 4.9e-4), and its
  // 1 GiB f32 score-chunk cap keeps every storage binding legal at any
  // sequence length. So composed serves whenever the device reports the
  // f32 8x8x8 cooperative matrix; the flash kernel (32-row q tiles,
  // online softmax, zero score memory) stays as the route for devices
  // without that shape and as an explicit pin.
  // MLX_OMARCHY_SDPA_PREFILL_FLASH: "1" pins flash (A/B), "0" forces
  // composed, unset/auto prefers composed and keeps flash for
  // non-coopmat devices; MIN_L keeps its meaning as a flash override
  // above a sequence length.
  const char* prefill_flash_env = omarchy::env_str("MLX_OMARCHY_SDPA_PREFILL_FLASH");
  const char* prefill_flash_min_l_env =
      omarchy::env_str("MLX_OMARCHY_SDPA_PREFILL_FLASH_MIN_L");
  uint32_t prefill_flash_min_l = 0;
  if (prefill_flash_min_l_env != nullptr) {
    unsigned long long parsed = 0;
    if (prefill_flash_min_l_env[0] != '\0' &&
        (parsed = std::strtoull(prefill_flash_min_l_env, nullptr, 10)) > 0 &&
        parsed <= 0xffffffffull) {
      prefill_flash_min_l = static_cast<uint32_t>(parsed);
    }
  }
  static const bool sdpa_coopmat_disabled =
      omarchy::env_flag("MLX_OMARCHY_NO_COOPMAT");
  const auto& sdpa_caps = encoder.device().capabilities();
  const bool composed_ready =
      q_len > 1 && head_dim > 0 && k_len > 0 &&
      q.dtype() == bfloat16 && k.dtype() == bfloat16 &&
      v.dtype() == bfloat16 && out.dtype() == bfloat16 &&
      sdpa_caps.cooperative_matrix_f32_8 && sdpa_caps.subgroup_size == 32u &&
      !sdpa_coopmat_disabled;
  const bool flash_pinned = prefill_flash_env != nullptr &&
      std::strcmp(prefill_flash_env, "1") == 0;
  const bool flash_min_l_requested = prefill_flash_min_l > 0 &&
      q_len >= static_cast<int>(prefill_flash_min_l);
  const bool flash_declined = prefill_flash_env != nullptr &&
      std::strcmp(prefill_flash_env, "0") == 0;
  const auto& flash_caps = sdpa_caps;
  const bool flash_route_ready =
      flash_caps.max_compute_work_group_size[0] >= 256u &&
      flash_caps.max_compute_work_group_invocations >= 256u &&
      flash_caps.max_compute_shared_memory_size >= 28928u;
  const uint64_t flash_score_elements =
      static_cast<uint64_t>(batch) * heads * q_len * k_len;
  const bool score_exceeds_heap_budget = flash_caps.total_memory > 0 &&
      flash_score_elements > flash_caps.total_memory / (4u * sizeof(float));
  // The composed route binds its whole score matrix: f32 words, or bf16
  // words under MLX_OMARCHY_SDPA_BF16_FAST. Past the device's storage
  // binding range (2 GiB - 1 on Borealis) the dispatch is refused, so such
  // a shape belongs to the flash kernel, which never materializes scores.
  const uint64_t score_item_bytes = bf16_fast ? 2u : 4u;
  const bool score_binding_too_large = flash_caps.max_storage_buffer_range > 0 &&
      flash_score_elements * score_item_bytes > flash_caps.max_storage_buffer_range;
  const bool flash_wants =
      flash_score_elements > (1ull << 30) || score_binding_too_large ||
      score_exceeds_heap_budget ||
      (prefill_flash_min_l > 0 &&
       q_len >= static_cast<int>(prefill_flash_min_l));
  // Route precedence: the pin and MIN_L are explicit flash overrides
  // UNLESS the operator has set MLX_OMARCHY_SDPA_PREFILL_FLASH=0, which
  // declines every flash route. Without !flash_declined on the overrides
  // the old A/B test arms (PREFILL_FLASH=0 + MIN_L=1) would both run
  // flash and compare flash with itself (w7Q review D3, 2026-10-09).
  if ((!flash_declined &&
       (flash_pinned || flash_min_l_requested ||
        (flash_wants && !composed_ready))) &&
      flash_route_ready && inputs.size() == 3 &&
      !do_causal_ && !has_sinks_ && !output_logsumexp_ && q_len > 1 &&
      q.dtype() == bfloat16 && k.dtype() == bfloat16 &&
      v.dtype() == bfloat16 && out.dtype() == bfloat16 &&
      head_dim == 128 && v_dim == 128 && k_len > 0 &&
      q.strides()[3] == 1 && k.strides()[3] == 1 &&
      v.strides()[3] == 1 && out.strides()[3] == 1 &&
      out.strides()[2] == v_dim &&
      // The kernel addresses every row as base + batch*batch_stride +
      // head*head_stride + row*row_stride, so any (B,H,S,HD) layout
      // works (contiguous or the H3 qkv-packed transpose view) as long
      // as every row start stays 8-element aligned for the uvec4 loads
      // and 2-element aligned for the packed output stores.
      q.strides()[0] % 8 == 0 && q.strides()[1] % 8 == 0 &&
      q.strides()[2] % 8 == 0 && k.strides()[0] % 8 == 0 &&
      k.strides()[1] % 8 == 0 && k.strides()[2] % 8 == 0 &&
      v.strides()[0] % 8 == 0 && v.strides()[1] % 8 == 0 &&
      v.strides()[2] % 8 == 0 &&
      checked_item_offset(q, q.size(), tag, out) % 8 == 0 &&
      checked_item_offset(k, k.size(), tag, out) % 8 == 0 &&
      checked_item_offset(v, v.size(), tag, out) % 8 == 0 &&
      checked_item_offset(out, out.size(), tag, out) % 2 == 0) {
    // Element guard: every buffer the kernel indexes stays inside
    // uint32 (the scores matrix never exists). Extents from the
    // actual strides: batch stride * batch + head stride * heads +
    // row stride * rows + one row.
    constexpr uint64_t kFlashMaxElements = 1ull << 31;
    const auto strided_extent = [](const array& a, int rows_axis) {
      return static_cast<uint64_t>(a.strides()[0]) *
              static_cast<uint64_t>(a.shape(0)) +
          static_cast<uint64_t>(a.strides()[1]) *
              static_cast<uint64_t>(a.shape(1)) +
          static_cast<uint64_t>(a.strides()[2]) *
              static_cast<uint64_t>(a.shape(2)) +
          static_cast<uint64_t>(a.strides()[3]) *
              static_cast<uint64_t>(a.shape(3));
    };
    if (strided_extent(q, 2) > kFlashMaxElements ||
        strided_extent(k, 2) > kFlashMaxElements ||
        strided_extent(v, 2) > kFlashMaxElements) {
      omarchy::unsupported("attention flash prefill operand elements " + tag, out);
    }
    out.set_data(allocate_omarchy(out.nbytes()));
    omarchy::ComputeParams params;
    params.matrix_m = checked_u32(q_len, tag, out);
    params.matrix_n = checked_u32(k_len, tag, out);
    params.alpha = scale_;
    // rhs_gap carries the GQA repeat count; dims carries the base q
    // tile of each dispatch; all offsets are 0 for contiguous inputs
    // (guarded above). q/k/v row strides support the H3 transpose
    // view (qkv_proj reshape + transpose(0,2,1,3)): with the row
    // stride equal to head_dim, the kernel reads rows contiguously
    // within the transposed view even though the array's overall
    // contiguous flag is false.
    params.rhs_gap = checked_u32(repeats, tag, out);
    params.lhs_offset = checked_item_offset(q, q.size(), tag, out);
    params.rhs_offset = checked_item_offset(k, k.size(), tag, out);
    params.aux_offset = checked_item_offset(v, v.size(), tag, out);
    params.output_offset = checked_item_offset(out, out.size(), tag, out);
    params.q_rowstride = checked_u32(q.strides()[2], tag, out);
    params.k_rowstride = checked_u32(k.strides()[2], tag, out);
    params.v_rowstride = checked_u32(v.strides()[2], tag, out);
    params.o_rowstride = checked_u32(out.strides()[2], tag, out);
    params.q_headstride = checked_u32(q.strides()[1], tag, out);
    params.k_headstride = checked_u32(k.strides()[1], tag, out);
    params.v_headstride = checked_u32(v.strides()[1], tag, out);
    params.q_batchstride = checked_u32(q.strides()[0], tag, out);
    params.k_batchstride = checked_u32(k.strides()[0], tag, out);
    params.v_batchstride = checked_u32(v.strides()[0], tag, out);
    std::array<omarchy::ComputeBinding, 4> flash_bindings{
        binding(q), binding(k), binding(v), binding(out)};
    // A capability simulation can route a shape here (the score-binding
    // and heap checks read the simulated limits); the kernel itself needs
    // the hardware's workgroup and shared memory.
    {
      const auto& hw = encoder.device().hardware_capabilities();
      omarchy::capsim::require_backed(
          encoder.device(),
          flash_caps,
          flash_route_ready,
          "SdpaPrefillFlashBF16Hd128",
          "workgroup_limits+shared_memory_limit_bytes",
          hw.max_compute_work_group_size[0] >= 256u &&
              hw.max_compute_work_group_invocations >= 256u &&
              hw.max_compute_shared_memory_size >= 28928u);
    }
    constexpr int kFlashRowsPerTile = 32;
    const int q_tiles = (q_len + kFlashRowsPerTile - 1) / kFlashRowsPerTile;
    // One q tile per dispatch: all heads ride the same dispatch, the
    // firmware timer stays ~5-12 ms per dispatch at full shape.
    //
    // The dispatches of one primitive would otherwise share a single
    // submission, and the work-group budget of the evaluator cannot see
    // them: a tile dispatch is only `heads` groups but each group walks the
    // whole key range. A device without a cooperative-matrix flash arm runs
    // this kernel at about 50 GMAC/s, so a 16384-token prefill of 8 heads
    // (550 GMAC) is one ~11 s submission, past the kernel's per-job GPU
    // timeout. Close the submission whenever the tiles recorded since the
    // last commit reach kFlashSubmitMacs multiply-accumulates (about 80 ms
    // at that rate). Scheduling only: results are unchanged.
    constexpr double kFlashSubmitMacs = 4.0e9;
    const double tile_macs = 2.0 * kFlashRowsPerTile * static_cast<double>(k_len) *
        128.0 * static_cast<double>(heads) * static_cast<double>(batch);
    double open_macs = 0.0;
    for (int tile = 0; tile < q_tiles; ++tile) {
      params.dims = checked_u32(tile, tag, out);
      encoder.dispatch_compute(
          omarchy::ComputeKernel::SdpaPrefillFlashBF16Hd128,
          flash_bindings,
          params,
          1u,
          static_cast<uint32_t>(heads),
          static_cast<uint32_t>(batch));
      open_macs += tile_macs;
      // commit() is not valid while a compiled tape records (see
      // dispatch_qmm_tile): the tiles then stay in one submission.
      if (!encoder.in_tape_recording && open_macs >= kFlashSubmitMacs &&
          tile + 1 < q_tiles) {
        encoder.commit("flash_submit_macs");
        open_macs = 0.0;
      }
    }
    return;
  }
#ifdef MLX_OMARCHY_BF16_DIRECT
  // Causal cooperative-matrix flash prefill (MatmulGap H35): scores never
  // reach memory, QK and PV run on the 8x8x8 matrix unit. Default ON for
  // every part that advertises the bf16 8x8 cooperative-matrix shape
  // (receipts/2026-11-15-m4-pro-g16s-sdpa-causal-flash): Qwen3-8B-4bit
  // pf2060 +6.2% median on G16S, ranges disjoint; pf520 and decode flat;
  // 32-token sha identical. MLX_OMARCHY_SDPA_CAUSAL_FLASH=0 is the kill
  // switch back to composed; =1 still forces the route on any eligible
  // part.
  // Contract: causal, bf16, hd 128, k_len >= q_len (k_len % 8 == 0, or ragged
  // via the tail twins below), no sinks,
  // no logsumexp, no array mask, 8-element aligned strides; anything else
  // keeps the composed route.
  {
    const char* cf_env = omarchy::env_str("MLX_OMARCHY_SDPA_CAUSAL_FLASH");
    const auto& cf_caps = encoder.device().capabilities();
    // No-gating default (2026-11-25): the route defaults on for every
    // part; the cooperative-matrix/subgroup/workgroup/shared-memory
    // probe below confines actual dispatch. Measured: G16S, G13G
    // (+7.1% pf2048), G13C (+9.05% pf2048); no part measured a loss.
    const bool cf_forced_on = cf_env != nullptr && cf_env[0] == '1';
    const bool cf_forced_off = cf_env != nullptr && cf_env[0] == '0';
    const bool cf_on = cf_forced_on || !cf_forced_off;
    // Ragged k_len (k_len % 8 != 0, e.g. mlx-lm prefilling prompt[:-1]) runs
    // the separate -DTAIL_K=1 twins whose hoisted partial-block epilogue leaves
    // the aligned SPIR-V untouched. Default on where measured (G13C, G14C) for
    // ragged k_len <= 1024; MLX_OMARCHY_SDPA_CAUSAL_FLASH_TAIL=1/0 forces it
    // on/off elsewhere.
    const char* cf_tail_env = omarchy::env_str("MLX_OMARCHY_SDPA_CAUSAL_FLASH_TAIL");
    const bool cf_tail_ok = omarchy::sdpa_causal_flash_tail_default(
        cf_tail_env, cf_caps.device_name.c_str(), k_len);
    if (cf_on &&
        cf_caps.cooperative_matrix_bf16_8 && cf_caps.subgroup_size == 32u &&
        cf_caps.max_compute_work_group_invocations >= 128u &&
        cf_caps.max_compute_shared_memory_size >= 9216u &&
        inputs.size() == 3 && do_causal_ && !has_sinks_ &&
        !output_logsumexp_ && q_len >= 64 && k_len >= q_len &&
        (k_len % 8 == 0 || cf_tail_ok) && q.dtype() == bfloat16 &&
        k.dtype() == bfloat16 &&
        v.dtype() == bfloat16 && out.dtype() == bfloat16 &&
        head_dim == 128 && v_dim == 128 && q.strides()[3] == 1 &&
        k.strides()[3] == 1 && v.strides()[3] == 1 &&
        out.strides()[3] == 1 && out.strides()[2] == v_dim &&
        q.strides()[0] % 8 == 0 && q.strides()[1] % 8 == 0 &&
        q.strides()[2] % 8 == 0 && k.strides()[0] % 8 == 0 &&
        k.strides()[1] % 8 == 0 && k.strides()[2] % 8 == 0 &&
        v.strides()[0] % 8 == 0 && v.strides()[1] % 8 == 0 &&
        v.strides()[2] % 8 == 0 &&
        checked_item_offset(q, q.size(), tag, out) % 8 == 0 &&
        checked_item_offset(k, k.size(), tag, out) % 8 == 0 &&
        checked_item_offset(v, v.size(), tag, out) % 8 == 0 &&
        checked_item_offset(out, out.size(), tag, out) % 8 == 0 &&
        static_cast<uint64_t>(batch) * heads * q_len * 128 < (1ull << 31) &&
        static_cast<uint64_t>(k.shape(0)) * k.strides()[0] < (1ull << 31) &&
        static_cast<uint64_t>(v.shape(0)) * v.strides()[0] < (1ull << 31) &&
        static_cast<uint64_t>(q.shape(0)) * q.strides()[0] < (1ull << 31)) {
      constexpr uint32_t kCausalFlashWgRows = 32u;
      out.set_data(allocate_omarchy(out.nbytes()));
      omarchy::ComputeParams params;
      params.matrix_m = checked_u32(q_len, tag, out);
      params.matrix_n = checked_u32(k_len, tag, out);
      params.alpha = scale_;
      params.rhs_gap = checked_u32(repeats, tag, out);
      params.lhs_offset = checked_item_offset(q, q.size(), tag, out);
      params.rhs_offset = checked_item_offset(k, k.size(), tag, out);
      params.aux_offset = checked_item_offset(v, v.size(), tag, out);
      params.output_offset = checked_item_offset(out, out.size(), tag, out);
      params.q_rowstride = checked_u32(q.strides()[2], tag, out);
      params.k_rowstride = checked_u32(k.strides()[2], tag, out);
      params.v_rowstride = checked_u32(v.strides()[2], tag, out);
      params.o_rowstride = checked_u32(out.strides()[2], tag, out);
      params.q_headstride = checked_u32(q.strides()[1], tag, out);
      params.k_headstride = checked_u32(k.strides()[1], tag, out);
      params.v_headstride = checked_u32(v.strides()[1], tag, out);
      params.q_batchstride = checked_u32(q.strides()[0], tag, out);
      params.k_batchstride = checked_u32(k.strides()[0], tag, out);
      params.v_batchstride = checked_u32(v.strides()[0], tag, out);
      std::array<omarchy::ComputeBinding, 4> cf_bindings{
          binding(q), binding(k), binding(v), binding(out)};
      // Q_CHUNK=8 twin (eight Q panels live, reused across the four
      // key-blocks of a tile; same add order, so output is bit-identical).
      // MLX_OMARCHY_SDPA_FLASH_QCHUNK=0 restores the 16-panel kernel.
      // No-gating default (2026-11-25): bit-identical and measured faster
      // where it ran (G16S, receipts/2026-11-15-m4-pro-g16s-sdpa-flash-
      // qchunk8); no part measured a loss, so every part takes the twin.
      const bool k_ragged = (k_len % 8) != 0;
      omarchy::ComputeKernel cf_kernel = k_ragged
          ? omarchy::ComputeKernel::SdpaCausalFlashCoopmatBF16Tail
          : omarchy::ComputeKernel::SdpaCausalFlashCoopmatBF16;
      const char* qchunk_env = omarchy::env_str("MLX_OMARCHY_SDPA_FLASH_QCHUNK");
      const bool qchunk_off = qchunk_env != nullptr && qchunk_env[0] == '0';
      if (!qchunk_off) {
        cf_kernel = k_ragged
            ? omarchy::ComputeKernel::SdpaCausalFlashCoopmatBF16Qchunk8Tail
            : omarchy::ComputeKernel::SdpaCausalFlashCoopmatBF16Qchunk8;
      }
      // K/V amortization (KV_HEADS=2): two query heads share one KV head's
      // staged K/V tile. Env-gated only — measured a wash-to-loss on the
      // Max parts (BEY-06). MLX_OMARCHY_SDPA_FLASH_KV=heads2 forces it
      // where the pair is legal and any other set value kills it.
      uint32_t cf_grid_y = static_cast<uint32_t>(heads);
      const char* kv_env = omarchy::env_str("MLX_OMARCHY_SDPA_FLASH_KV");
      if (!qchunk_off &&
          omarchy::sdpa_causal_flash_heads2_requested(
              kv_env,
              cf_caps.device_name.c_str(),
              static_cast<uint32_t>(repeats),
              static_cast<uint32_t>(heads))) {
        params.lhs_gap = checked_u32(heads, tag, out);
        cf_grid_y = static_cast<uint32_t>(heads / 2);
        cf_kernel = k_ragged
            ? omarchy::ComputeKernel::SdpaCausalFlashCoopmatBF16Qchunk8Heads2Tail
            : omarchy::ComputeKernel::SdpaCausalFlashCoopmatBF16Qchunk8Heads2;
      }
      encoder.dispatch_compute(
          cf_kernel,
          cf_bindings,
          params,
          (static_cast<uint32_t>(q_len) + kCausalFlashWgRows - 1u) /
              kCausalFlashWgRows,
          cf_grid_y,
          static_cast<uint32_t>(batch));
      return;
    }
  }
  // 16x16x16 twin for parts whose driver advertises only the WMMA-shaped
  // bf16 x bf16 -> f32 subgroup shape (RADV RDNA3+; kernels
  // SdpaCausalFlashCoopmat16BF16). Same contract as the 8x8x8 route with
  // k_len % 16 == 0 (16-key matrix blocks), q_len % 16 == 0 (the shader
  // backs the last workgroup up a full tile, so ragged query tails would
  // overlap stores), and a 64-lane subgroup. Default ON wherever the
  // exact shape is advertised; the same
  // MLX_OMARCHY_SDPA_CAUSAL_FLASH env kills (=0) or forces (=1) it.
  {
    const char* cf16_env = omarchy::env_str("MLX_OMARCHY_SDPA_CAUSAL_FLASH");
    const auto& cf16_caps = encoder.device().capabilities();
    const bool cf16_shape = omarchy::cooperative_matrix_advertises(
        cf16_caps.cooperative_matrix_shapes,
        omarchy::sdpa_causal_flash_coopmat16_bf16_shape());
    const bool cf16_on = omarchy::sdpa_causal_flash_coopmat16_enabled(
        cf16_env, cf16_shape, q_len, q_len % 16 == 0,
        (cf16_caps.subgroup_operations &
         VK_SUBGROUP_FEATURE_SHUFFLE_BIT) != 0u,
        cf16_caps.vulkan_memory_model);
    // One 64-lane subgroup per workgroup: admit when wave64 is native and
    // unpinned-or-64-pinned, or when a requiredSubgroupSize=64 pin is legal.
    const bool cf16_wave64 =
        (cf16_caps.subgroup_size_64_admitted ||
         (cf16_caps.subgroup_size == 64u &&
          (cf16_caps.required_subgroup_size == 0u ||
           cf16_caps.required_subgroup_size == 64u))) &&
        cf16_caps.max_compute_work_group_invocations >= 64u &&
        cf16_caps.max_compute_work_group_size[0] >= 64u;
    if (cf16_on && cf16_wave64 &&
        q_len >= 16 &&
        cf16_caps.max_compute_shared_memory_size >= 6144u &&
        inputs.size() == 3 && do_causal_ && !has_sinks_ &&
        !output_logsumexp_ && k_len >= q_len &&
        k_len % 16 == 0 && q.dtype() == bfloat16 &&
        k.dtype() == bfloat16 && v.dtype() == bfloat16 &&
        out.dtype() == bfloat16 && head_dim == 128 && v_dim == 128 &&
        q.strides()[3] == 1 && k.strides()[3] == 1 &&
        v.strides()[3] == 1 && out.strides()[3] == 1 &&
        out.strides()[2] == v_dim && q.strides()[0] % 8 == 0 &&
        q.strides()[1] % 8 == 0 && q.strides()[2] % 8 == 0 &&
        k.strides()[0] % 8 == 0 && k.strides()[1] % 8 == 0 &&
        k.strides()[2] % 8 == 0 && v.strides()[0] % 8 == 0 &&
        v.strides()[1] % 8 == 0 && v.strides()[2] % 8 == 0 &&
        checked_item_offset(q, q.size(), tag, out) % 8 == 0 &&
        checked_item_offset(k, k.size(), tag, out) % 8 == 0 &&
        checked_item_offset(v, v.size(), tag, out) % 8 == 0 &&
        checked_item_offset(out, out.size(), tag, out) % 8 == 0 &&
        static_cast<uint64_t>(batch) * heads * q_len * 128 < (1ull << 31) &&
        static_cast<uint64_t>(k.shape(0)) * k.strides()[0] < (1ull << 31) &&
        static_cast<uint64_t>(v.shape(0)) * v.strides()[0] < (1ull << 31) &&
        static_cast<uint64_t>(q.shape(0)) * q.strides()[0] < (1ull << 31)) {
      const auto& hw = encoder.device().hardware_capabilities();
      omarchy::capsim::require_backed(
          encoder.device(),
          cf16_caps,
          true,
          "SdpaCausalFlashCoopmat16BF16",
          "cooperative_matrix_bf16_16x16x16_wave64",
          omarchy::cooperative_matrix_advertises(
              hw.cooperative_matrix_shapes,
              omarchy::sdpa_causal_flash_coopmat16_bf16_shape()) &&
          (hw.subgroup_operations & VK_SUBGROUP_FEATURE_SHUFFLE_BIT) != 0u &&
          hw.vulkan_memory_model &&
          ((hw.subgroup_size_64_admitted ||
            (hw.subgroup_size == 64u &&
             (hw.required_subgroup_size == 0u ||
              hw.required_subgroup_size == 64u))) &&
           hw.max_compute_work_group_invocations >= 64u &&
           hw.max_compute_work_group_size[0] >= 64u));
      constexpr uint32_t kCausalFlash16WgRows = 16u;
      out.set_data(allocate_omarchy(out.nbytes()));
      omarchy::ComputeParams params;
      params.matrix_m = checked_u32(q_len, tag, out);
      params.matrix_n = checked_u32(k_len, tag, out);
      params.alpha = scale_;
      params.rhs_gap = checked_u32(repeats, tag, out);
      params.lhs_offset = checked_item_offset(q, q.size(), tag, out);
      params.rhs_offset = checked_item_offset(k, k.size(), tag, out);
      params.aux_offset = checked_item_offset(v, v.size(), tag, out);
      params.output_offset = checked_item_offset(out, out.size(), tag, out);
      params.q_rowstride = checked_u32(q.strides()[2], tag, out);
      params.k_rowstride = checked_u32(k.strides()[2], tag, out);
      params.v_rowstride = checked_u32(v.strides()[2], tag, out);
      params.o_rowstride = checked_u32(out.strides()[2], tag, out);
      params.q_headstride = checked_u32(q.strides()[1], tag, out);
      params.k_headstride = checked_u32(k.strides()[1], tag, out);
      params.v_headstride = checked_u32(v.strides()[1], tag, out);
      params.q_batchstride = checked_u32(q.strides()[0], tag, out);
      params.k_batchstride = checked_u32(k.strides()[0], tag, out);
      params.v_batchstride = checked_u32(v.strides()[0], tag, out);
      std::array<omarchy::ComputeBinding, 4> cf16_bindings{
          binding(q), binding(k), binding(v), binding(out)};
      encoder.dispatch_compute(
          omarchy::ComputeKernel::SdpaCausalFlashCoopmat16BF16,
          cf16_bindings,
          params,
          (static_cast<uint32_t>(q_len) + kCausalFlash16WgRows - 1u) /
              kCausalFlash16WgRows,
          static_cast<uint32_t>(heads),
          static_cast<uint32_t>(batch));
      return;
    }
  }
#endif
  // GQA regroup as pure stride views, so a non-contiguous cache
  // slice rides its own strides straight into the matmul;
  // reshape_in_eval would copy - it only views row-contiguous
  // inputs, and a cache slice never is one. q splits the heads axis
  // into (kv, repeat); k and v keep their kv heads and insert a
  // size-1 repeat axis the matmul broadcasts (stride pinned 0).
  auto regroup_view = [&](const array& base) {
    bool splits = base.shape(1) != kv_heads;
    int rep = splits ? repeats : 1;
    Shape shape = {
        base.shape(0), kv_heads, rep, base.shape(2), base.shape(3)};
    Strides strides(5);
    strides[0] = base.strides()[0];
    strides[1] = splits ? base.strides()[1] * rep : base.strides()[1];
    strides[2] = splits ? base.strides()[1] : 0;
    strides[3] = base.strides()[2];
    strides[4] = base.strides()[3];
    array view(std::move(shape), base.dtype(), nullptr, {});
    view.copy_shared_buffer(
        base, strides, {false, false, false}, base.size());
    encoder.add_temporary(view);
    return view;
  };
  // Scores past 2^30 bf16 elements pass the 2 GiB maxStorageBufferRange
  // (the encoder refuses the binding), so shapes the CHUNKED route will
  // actually take (non-causal, no mask/sinks/logsumexp, coopmat f32 -
  // composed_ready) skip this branch and reach it (2026-10-09, TFProf:
  // 56x6417^2 runs chunked composed at 782 GMAC/s). Every other shape
  // keeps this branch either way: masked, sinks, logsumexp, causal and
  // non-coopmat calls must keep the named storage-binding refusal, not
  // fall into an unchunked full-f32-score allocation (w7Q review).
  const bool bf16_big_scores =
      composed_ready && !do_causal_ && !has_sinks_ && !output_logsumexp_ &&
      inputs.size() == 3 && flash_score_elements > (1ull << 30);
  if ((q.dtype() == float16 || bf16_fast) && outputs.size() == 1 &&
      !bf16_big_scores) {
    const bool bf16 = q.dtype() == bfloat16;
    const Dtype storage_dtype = bf16 ? bfloat16 : float16;
    array qs = repeats > 1 ? regroup_view(q) : q;
    array ks = repeats > 1 ? regroup_view(k) : k;
    array vs = repeats > 1 ? regroup_view(v) : v;
    array keys_t = swapaxes_in_eval(ks, -1, -2);
    encoder.add_temporary(keys_t);
    Shape score_shape = qs.shape();
    score_shape.back() = k_len;
    // The causal case never materializes a mask: the softmax runs in
    // its causal mode (only keys <= k_len - q_len + position take
    // part, the rest store exact zeros, the same values the additive
    // storage-floor mask produced), so the scores matmul may skip the
    // fully masked column tiles and the probs matmul the k tiles past
    // every row's last key. That deletes a q_len x k_len host mask
    // fill and one full read-modify-write of the scores per call.
    const uint32_t causal_offset =
        do_causal_ ? static_cast<uint32_t>(k_len - q_len) : 0u;
    array scores(score_shape, storage_dtype, nullptr, {});
    dispatch_matmul(
        tag,
        {qs, keys_t},
        scores,
        scale_,
        0.0f,
        false,
        s,
        {causal_offset,
         do_causal_ ? CausalSkip::Columns : CausalSkip::None});
    encoder.add_temporary(scores);

    std::optional<array> masked;
    const array* sinks =
        has_sinks_ ? &inputs.at(inputs.size() - 1) : nullptr;
    if (sinks != nullptr && (*sinks).dtype() != storage_dtype) {
      omarchy::unsupported("attention sinks dtype " + tag, out);
    }
    const bool has_arr_mask =
        (inputs.size() == 5) || (inputs.size() == 4 && !has_sinks_);
    if (!do_causal_ && has_arr_mask) {
      const array& mask = inputs.at(3);
      if (mask.dtype() != storage_dtype) {
        omarchy::unsupported("attention mask dtype " + tag, out);
      }
      masked = prepare_mask(mask, scores.shape());
      array added(scores.shape(), storage_dtype, nullptr, {});
      dispatch_elementwise(tag, AddOperation, {scores, *masked}, added, s);
      masked = added;
      encoder.add_temporary(*masked);
    }
    const array& logits = masked ? *masked : scores;
    encoder.add_temporary(logits);

    array probs(logits.shape(), storage_dtype, nullptr, {});
    dispatch_softmax(
        tag,
        logits,
        probs,
        s,
        sinks,
        q_len,
        do_causal_,
        do_causal_ ? static_cast<int>(causal_offset) : 0);
    encoder.add_temporary(probs);

    Shape result_shape = probs.shape();
    result_shape.back() = v_dim;
    array result(result_shape, storage_dtype, nullptr, {});
    dispatch_matmul(
        tag,
        {probs, vs},
        result,
        1.0f,
        0.0f,
        false,
        s,
        {causal_offset, do_causal_ ? CausalSkip::K : CausalSkip::None});
    encoder.add_temporary(result);
    commit_result(result);
    return;
  }

  // The validated f32-score composition (the M1 4-bit degeneracy fix,
  // docs/2026-09-01-m1-4bit-greedy-sdpa-f16-scores.md): cast to
  // float32, scale, express GQA through the unflatten/expand_dims
  // shapes instead of mx.repeat, add the mask as a float32 additive
  // term, and keep every intermediate in float32 so score magnitudes
  // far beyond float16 stay finite. Only the result narrows back to
  // the output dtype.

  // The backend allocator is host-visible, so constants and the causal
  // mask are written straight into fresh allocations (the Load idiom)
  // before any command references them.
  auto to_f32 = [&](const array& x) {
    return cast_float_in_eval(x, float32, encoder, s);
  };
  auto broadcast_view = [&](const array& base, Shape shape) {
    array view(std::move(shape), base.dtype(), nullptr, {});
    view.copy_shared_buffer(base, Strides(view.ndim(), 0), {true, false, false}, base.size());
    encoder.add_temporary(view);
    return view;
  };

  // bfloat16 q/k/v skip the cast and scale passes: the attention builds
  // of matmul_coopmat.comp widen each bf16 operand exactly at staging
  // and multiply q by the scale there (the one f32 product the scale
  // pass stored), read the strided cache views through the GQA
  // regroup, and round the probs matmul's accumulator straight to the
  // bf16 output with the cast pass's store. The staged tiles, k order,
  // and coopMatMulAdd chain are the composition's, so every stored word
  // matches it. Gated to exactly the shapes whose two matmuls the
  // composition sends to MatmulF32Coopmat (q_len > 1, the coopmat
  // device gate of dispatch_matmul); everything else keeps the casts.
  // composed_ready above carries the identical condition.
  const bool bf16_direct = composed_ready;
  // Causal mode with every row holding at least one key: the softmax runs
  // its causal mode and never reads a masked score, so the scores matmul
  // skips fully masked column tiles and the probs matmul stops its k walk
  // at the last key a tile's rows reach (exact zeros past it).
  const bool causal_fast = do_causal_ && k_len >= q_len;
  const uint32_t causal_offset =
      causal_fast ? static_cast<uint32_t>(k_len - q_len) : 0u;

  array qs = q;
  array k32 = k;
  array v32 = v;
  if (bf16_direct) {
    omarchy::capsim::require_backed(
        encoder.device(),
        sdpa_caps,
        bf16_direct,
        "MatmulF32CoopmatQkBF16/MatmulF32CoopmatPvBF16",
        "cooperative_matrix_fp32_8x8x8",
        encoder.device().hardware_capabilities().cooperative_matrix_f32_8);
    if (repeats > 1) {
      qs = regroup_view(q);
      k32 = regroup_view(k);
      v32 = regroup_view(v);
    }
    // Chunked composed for score buffers that would exceed the storage
    // binding range: rows are independent, so the identical
    // QK -> softmax -> PV chain runs per q-row chunk and the PV coopmat
    // writes straight into the output's buffer through a row view (the
    // kernel consumes params.output_offset; matmul_coopmat_bf16.comp
    // adds it at the out_slice). Chunk rows are the largest power of two
    // keeping the f32 score chunk under the cap (1 GiB default, the
    // threshold where the unchunked composed still fits), so every shape
    // that fits keeps dispatching the unchunked code below unchanged and
    // byte-identically. MLX_OMARCHY_SDPA_CHUNK_MAX_BYTES is the
    // test-only knob: it lowers the cap (forcing multi-chunk at small
    // shapes) and engages this path even when the unchunked route would
    // fit, so a single fresh-process ticket can compare chunked and
    // single-chunk output byte-for-byte. Non-causal, no mask, no sinks,
    // single output; everything else keeps the routes below. Causal calls
    // join when every row holds a key (causal_fast): a chunk starting at row
    // row0 sees the keys up to causal_offset + row0, so the QK matmul, the
    // causal softmax and the PV matmul take that offset; the rows are still
    // independent and chunk starts are multiples of 64, so the tile
    // boundaries and each row's arithmetic match the whole pass.
    if (outputs.size() == 1 && (!do_causal_ || causal_fast) &&
        inputs.size() == 3 && !has_sinks_ && q_len > 1) {
      const uint64_t chunk_denom =
          static_cast<uint64_t>(batch) * heads * k_len * sizeof(float);
      uint64_t chunk_bytes_cap = 1ull << 30;
      bool chunk_engaged = false;
      if (const char* chunk_cap_env =
              omarchy::env_str("MLX_OMARCHY_SDPA_CHUNK_MAX_BYTES");
          chunk_cap_env != nullptr && chunk_cap_env[0] != '\0') {
        char* endp = nullptr;
        unsigned long long parsed = std::strtoull(chunk_cap_env, &endp, 10);
        if (endp != chunk_cap_env && parsed > 0) {
          chunk_bytes_cap = parsed;
          chunk_engaged = true;
        }
      }
      chunk_engaged = chunk_engaged ||
          chunk_denom * static_cast<uint64_t>(q_len) > chunk_bytes_cap;
      if (chunk_engaged) {
        auto row_chunk_view = [&](const array& base, uint32_t row0,
                                  uint32_t rows) {
          const int row_axis = base.ndim() - 2;
          Shape shape = base.shape();
          shape[row_axis] = rows;
          Strides strides = base.strides();
          array view(std::move(shape), base.dtype(), nullptr, {});
          view.copy_shared_buffer(
              base,
              strides,
              {false, false, false},
              view.size(),
              static_cast<int64_t>(row0) * strides[row_axis]);
          encoder.add_temporary(view);
          return view;
        };
        uint32_t chunk_rows = 64u;
        while (chunk_rows * 2u <= static_cast<uint32_t>(q_len) &&
               chunk_denom * (chunk_rows * 2ull) <= chunk_bytes_cap) {
          chunk_rows *= 2u;
        }
        array keys_t = swapaxes_in_eval(k32, -1, -2);
        encoder.add_temporary(keys_t);
        out.set_data(allocate_omarchy(out.nbytes()));
        // Chunks rotate through score and prob buffer sets that live for the
        // whole call. The encoder's hazard tracker barriers a write over an
        // earlier read, so each reuse is ordered, and a layer holds at most
        // two sets instead of every chunk's pair until the batch drains
        // (K = 61440, 32 heads: 3.75 GiB against 30 GiB). Two sets are held
        // only while they fit in a quarter of the heap; a smaller device
        // takes one (a 16 GB M1's 7.55 GiB heap held 16 GiB of pinned pairs
        // before). A tail chunk shorter than a set takes its own buffers.
        const uint64_t set_bytes = chunk_denom * chunk_rows * 2u;
        const size_t chunk_sets = set_bytes * 2u <=
                static_cast<uint64_t>(
                    omarchy::capability_report(0).total_memory) / 4u
            ? 2u
            : 1u;
        Shape set_shape = qs.shape();
        set_shape[qs.ndim() - 2] = chunk_rows;
        set_shape.back() = k_len;
        std::vector<std::pair<array, array>> sets;
        sets.reserve(chunk_sets);
        for (uint32_t row0 = 0; row0 < static_cast<uint32_t>(q_len);
             row0 += chunk_rows) {
          const uint32_t rows =
              std::min(chunk_rows, static_cast<uint32_t>(q_len) - row0);
          array qs_c = row_chunk_view(qs, row0, rows);
          Shape score_shape = qs_c.shape();
          score_shape.back() = k_len;
          // This chunk's first row is global row row0, so its causal offset
          // is causal_offset + row0 (0 and no skipping when not causal).
          const uint32_t chunk_causal_offset =
              causal_fast ? causal_offset + row0 : 0u;
          const bool reuse = rows == chunk_rows;
          const size_t slot = (row0 / chunk_rows) % chunk_sets;
          if (reuse && slot == sets.size()) {
            sets.emplace_back(
                array(set_shape, float32, nullptr, {}),
                array(set_shape, float32, nullptr, {}));
          }
          array scores_c = reuse
              ? sets[slot].first
              : array(score_shape, float32, nullptr, {});
          dispatch_matmul(
              tag,
              {qs_c, keys_t},
              scores_c,
              scale_,
              0.0f,
              false,
              s,
              {chunk_causal_offset,
               causal_fast ? CausalSkip::Columns : CausalSkip::None},
              omarchy::ComputeKernel::MatmulF32CoopmatQkBF16);
          encoder.add_temporary(scores_c);
          array probs_c = reuse
              ? sets[slot].second
              : array(scores_c.shape(), float32, nullptr, {});
          dispatch_softmax(
              tag,
              scores_c,
              probs_c,
              s,
              nullptr,
              rows,
              causal_fast,
              static_cast<int>(chunk_causal_offset));
          encoder.add_temporary(probs_c);
          // PV lands in a fresh contiguous chunk matrix; the strided
          // inplace copy then writes it into the output rows through the
          // row view. The coopmat matmul shader stores at
          // output_offset + batch_index * (m*n) and assumes a contiguous
          // batch-major output, so it cannot write the strided output
          // view directly: every head but the first stayed zero-filled
          // on G13C (2026-10-06). copy_gpu_inplace (unlike copy_gpu)
          // writes through an existing buffer and honors the view's
          // strides and offset.
          Shape result_shape = probs_c.shape();
          result_shape.back() = v_dim;
          array result_c(result_shape, bfloat16, nullptr, {});
          dispatch_matmul(
              tag,
              {probs_c, v32},
              result_c,
              1.0f,
              0.0f,
              false,
              s,
              {chunk_causal_offset,
               causal_fast ? CausalSkip::K : CausalSkip::None},
              omarchy::ComputeKernel::MatmulF32CoopmatPvBF16);
          encoder.add_temporary(result_c);
          // result_c is (batch, kv, repeat, rows, v_dim) when GQA regroups q;
          // the destination view must carry the same five axes, otherwise
          // copy_gpu_inplace pairs result_c's five dims with four strides
          // and every GQA row lands in the wrong place (MatmulGap H47).
          array out_c =
              row_chunk_view(repeats > 1 ? regroup_view(out) : out, row0, rows);
          // General, not Vector: the row view is strided (the parent's
          // head stride exceeds the chunk's), and a Vector copy writes
          // the destination flat - the same linear scatter the coopmat
          // output-store assumption produces. General maps through
          // o_strides and lands every row where the full output needs it.
          copy_gpu_inplace(
              result_c,
              out_c,
              result_c.shape(),
              result_c.strides(),
              out_c.strides(),
              /*i_offset=*/0,
              /*o_offset=*/0,
              CopyType::General,
              s);
        }
        return;
      }
    }
  } else {
    array q32 = to_f32(q);
    array scale_arr(scale_);
    scale_arr.set_data(allocate_omarchy(scale_arr.nbytes()));
    scale_arr.data<float>()[0] = scale_;
    encoder.add_temporary(scale_arr);
    qs = array(q32.shape(), float32, nullptr, {});
    dispatch_elementwise(
        tag,
        MultiplyOperation,
        {q32, broadcast_view(scale_arr, q32.shape())},
        qs,
        s);
    encoder.add_temporary(qs);

    k32 = to_f32(k);
    v32 = to_f32(v);
    if (repeats > 1) {
      qs = reshape_in_eval(
          qs, Shape{batch, kv_heads, repeats, q_len, head_dim}, s);
      k32 = reshape_in_eval(
          k32, Shape{batch, kv_heads, 1, k_len, head_dim}, s);
      v32 = reshape_in_eval(v32, Shape{batch, kv_heads, 1, k_len, v_dim}, s);
      encoder.add_temporary(qs);
      encoder.add_temporary(k32);
      encoder.add_temporary(v32);
    }
  }

  Shape score_shape = qs.shape();
  score_shape.back() = k_len;
  array scores(score_shape, float32, nullptr, {});
  array keys_t = swapaxes_in_eval(k32, -1, -2);
  encoder.add_temporary(keys_t);
  dispatch_matmul(
      tag,
      {qs, keys_t},
      scores,
      bf16_direct ? scale_ : 1.0f,
      0.0f,
      false,
      s,
      {causal_offset, causal_fast ? CausalSkip::Columns : CausalSkip::None},
      bf16_direct ? omarchy::ComputeKernel::MatmulF32CoopmatQkBF16
                  : omarchy::ComputeKernel::Count);
  encoder.add_temporary(scores);

  std::optional<array> masked;
  const array* sinks = has_sinks_ ? &inputs.at(inputs.size() - 1) : nullptr;
  std::optional<array> sinks_cast;
  sinks = cast_sinks_in_eval(sinks, float32, sinks_cast, tag, out, encoder, s);
  const bool has_arr_mask =
      (inputs.size() == 5) || (inputs.size() == 4 && !has_sinks_);
  if (!causal_fast && do_causal_) {
    // The additive causal mask holds 0 for attended positions and
    // -1e30 elsewhere: the same float32 tensor the validated
    // composition built from arange/greater_equal and
    // (1 - cast) * -1e30, without Select or repeat. Kept only for
    // k_len < q_len: a row with zero admissible keys normalizes to
    // 1/k_len under the additive mask but stores an all-zero row in
    // the softmax causal mode, so the two agree only from offset >= 0.
    array mask(Shape{q_len, k_len}, float32, nullptr, {});
    mask.set_data(allocate_omarchy(mask.nbytes()));
    float* values = mask.data<float>();
    int offset = k_len - q_len;
    for (int row = 0; row < q_len; ++row) {
      for (int col = 0; col < k_len; ++col) {
        values[row * k_len + col] = offset + row >= col ? 0.0f : -1e30f;
      }
    }
    encoder.add_temporary(mask);
    masked = array(scores.shape(), float32, nullptr, {});
    dispatch_elementwise(tag, AddOperation, {scores, mask}, *masked, s);
  } else if (has_arr_mask) {
    array mask = inputs.at(3).dtype() == float32
        ? inputs.at(3)
        : to_f32(inputs.at(3));
    mask = prepare_mask(mask, scores.shape());
    masked = array(scores.shape(), float32, nullptr, {});
    dispatch_elementwise(tag, AddOperation, {scores, mask}, *masked, s);
  }
  const array& logits = masked ? *masked : scores;
  encoder.add_temporary(logits);

  if (outputs.size() > 1) {
    // Training route (ScaledDotProductAttention::use_fallback sent it
    // here): the fused VJP consumes this lse together with its own
    // rebuild of S, so it must come from the same float32 score words the
    // backward's matmul reproduces. One workgroup per (B*H*qL) row; the
    // causal limit mirrors the softmax's causal mode.
    array& lse = outputs.at(1);
    lse.set_data(allocate_omarchy(lse.nbytes()));
    const int64_t lse_rows = static_cast<int64_t>(batch) * heads * q_len;
    omarchy::ComputeParams lse_params;
    lse_params.count = checked_u32(lse_rows, tag, out);
    lse_params.matrix_n = checked_u32(k_len, tag, out);
    lse_params.lhs_offset = checked_item_offset(logits, logits.size(), tag, out);
    lse_params.output_offset = checked_item_offset(lse, lse.size(), tag, out);
    lse_params.flags = causal_fast ? 1u : 0u;
    lse_params.dims = causal_fast ? causal_offset : 0u;
    std::array<omarchy::ComputeBinding, 2> lse_bindings{
        binding(logits), binding(lse)};
    encoder.dispatch_compute(
        omarchy::ComputeKernel::SdpaVjpLseF32,
        lse_bindings,
        lse_params,
        checked_u32(lse_rows, tag, out));
  }

  array probs(logits.shape(), float32, nullptr, {});
  dispatch_softmax(
      tag,
      logits,
      probs,
      s,
      sinks,
      q_len,
      causal_fast,
      static_cast<int>(causal_offset));
  encoder.add_temporary(probs);

  Shape result_shape = probs.shape();
  result_shape.back() = v_dim;
  array result(result_shape, bf16_direct ? bfloat16 : float32, nullptr, {});
  dispatch_matmul(
      tag,
      {probs, v32},
      result,
      1.0f,
      0.0f,
      false,
      s,
      {causal_offset, causal_fast ? CausalSkip::K : CausalSkip::None},
      bf16_direct ? omarchy::ComputeKernel::MatmulF32CoopmatPvBF16
                  : omarchy::ComputeKernel::Count);
  encoder.add_temporary(result);
  if (result.dtype() == out.dtype()) {
    commit_result(result);
  } else {
    copy_gpu(result, out, CopyType::Vector, s);
  }
}

// Fused SDPA backward (upstream #4563): delta = rowsum(o * cot_o), then
// per score element P = exp(scale*S - lse) and dS = P*(dP - delta)*scale,
// then dQ = dS K, dK = dS^T Q, dV = P^T dO with the GQA repeat group
// summed into the KV-head gradients. S and dP are rebuilt in float32 by
// the same dispatch_matmul calls the forward composition uses (the
// forward's lse comes from those score words), dS lands in S's buffer,
// and dK/dV tiles reduce over the repeat axis into the output dtype.
// The full-length float32 score buffers mirror the composed fallback's
// own footprint; kL/qL tiling is the named next lever, not a correctness
// need. Masks and sinks never reach this eval (the forward's use_fallback
// routed them to the composed graph).
void ScaledDotProductAttentionVJP::eval_gpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  const std::string tag = name();
  auto s = stream();
  auto& encoder = omarchy::get_command_encoder(s);
  if (has_sinks_) {
    omarchy::unsupported(tag + " sinks", outputs.at(0));
  }
  // Inputs: q, k, v, [mask], [sinks], o, lse, cot_o. Outputs: dq, dk, dv.
  const int n_in = static_cast<int>(inputs.size());
  array q = inputs.at(0);
  array k = inputs.at(1);
  array v = inputs.at(2);
  array o = inputs.at(n_in - 3);
  array lse = inputs.at(n_in - 2);
  array cot_o = inputs.at(n_in - 1);

  const int B = q.shape(0);
  const int H = q.shape(1);
  const int qL = q.shape(2);
  const int D = q.shape(3);
  const int Hk = k.shape(1);
  const int kL = k.shape(2);
  const int Dv = v.shape(3);
  const int G = H / Hk;
  const int BH = B * H;
  const int diag_off = kL - qL;

  auto& dq = outputs.at(0);
  auto& dk = outputs.at(1);
  auto& dv = outputs.at(2);

  if (dq.size() == 0) {
    dq.set_data(allocate_omarchy(dq.nbytes()));
    dk.set_data(allocate_omarchy(dk.nbytes()));
    dv.set_data(allocate_omarchy(dv.nbytes()));
    return;
  }

  // Dense temporaries for strided inputs (cache slices ride strided views).
  {
    std::vector<array> dense;
    bool any_strided = false;
    for (const array* x : {&q, &k, &v, &o, &lse, &cot_o}) {
      any_strided =
          any_strided || !x->flags().row_contiguous || x->offset() != 0;
    }
    if (any_strided) {
      dense.reserve(6);
      for (const array* x : {&q, &k, &v, &o, &lse, &cot_o}) {
        if (x->flags().row_contiguous && x->offset() == 0) {
          dense.push_back(*x);
        } else {
          dense.push_back(contiguous_copy_gpu(*x, s));
          encoder.add_temporary(dense.back());
        }
      }
      q = dense[0];
      k = dense[1];
      v = dense[2];
      o = dense[3];
      lse = dense[4];
      cot_o = dense[5];
    }
  }

  // Float32 score-plane operands: f32 stays, f16/bf16 widen exactly (the
  // forward's bf16-direct coopmat route stores the same words as this
  // cast path, so the lse from the forward matches this rebuild).
  auto to_f32 = [&](const array& x) {
    if (x.dtype() == float32) {
      return x;
    }
    array wide(x.shape(), float32, nullptr, {});
    copy_gpu(x, wide, CopyType::Vector, s);
    encoder.add_temporary(wide);
    return wide;
  };
  array q32 = to_f32(q);
  array k32 = to_f32(k);
  array v32 = to_f32(v);
  array co32 = to_f32(cot_o);

  // GQA regroup as pure reshape views of the contiguous f32 operands
  // (the forward's f32 route pattern): q splits the head axis into
  // (kv, repeat); k/v reshape to [B, Hk, 1, kL, D] so the matmul
  // broadcasts the size-1 group axis. q's flat layout after the split
  // is [B, Hk, rep, qL, D] which flattens back to [B, H, qL, D].
  auto head_split = [&](const array& base) -> array {
    if (G == 1) {
      return base;
    }
    // base is [B, H, rows, dim], row-major; H = Hk * G with kv-major
    // order, so a direct 5-D reshape splits H into (Hk, G).
    array split = reshape_in_eval(
        base, Shape{B, Hk, G, base.shape(2), base.shape(3)}, s);
    encoder.add_temporary(split);
    return split;
  };
  array q5 = head_split(q32);
  array k5 = k32;
  array v5 = v32;
  array co5 = head_split(co32);
  array o5 = head_split(o);
  if (G > 1) {
    k5 = reshape_in_eval(k32, Shape{B, Hk, 1, kL, D}, s);
    encoder.add_temporary(k5);
    v5 = reshape_in_eval(v32, Shape{B, Hk, 1, kL, Dv}, s);
    encoder.add_temporary(v5);
  }
  Shape score_shape = q5.shape();
  score_shape.back() = kL;
  array S(score_shape, float32, nullptr, {});
  array dP(score_shape, float32, nullptr, {});
  array P(score_shape, float32, nullptr, {});
  S.set_data(allocate_omarchy(S.nbytes()));
  dP.set_data(allocate_omarchy(dP.nbytes()));
  P.set_data(allocate_omarchy(P.nbytes()));
  encoder.add_temporary(S);
  encoder.add_temporary(dP);
  encoder.add_temporary(P);

  array keys_t = swapaxes_in_eval(k5, -1, -2);
  encoder.add_temporary(keys_t);
  array values_t = swapaxes_in_eval(v5, -1, -2);
  encoder.add_temporary(values_t);
  dispatch_matmul(tag, {q5, keys_t}, S, 1.0f, 0.0f, false, s);
  dispatch_matmul(tag, {co5, values_t}, dP, 1.0f, 0.0f, false, s);

  // delta = rowsum(o * cot_o): one workgroup per (B*H*qL) row.
  Shape odo_shape = q.shape();
  odo_shape.back() = 1;
  array odo(std::move(odo_shape), float32, nullptr, {});
  odo.set_data(allocate_omarchy(odo.nbytes()));
  encoder.add_temporary(odo);
  {
    omarchy::ComputeParams params;
    params.count = checked_u32(static_cast<int64_t>(BH) * qL, tag, dq);
    params.matrix_n = checked_u32(Dv, tag, dq);
    params.lhs_offset = checked_item_offset(o, o.size(), tag, dq);
    params.rhs_offset = checked_item_offset(cot_o, cot_o.size(), tag, dq);
    params.output_offset = checked_item_offset(odo, odo.size(), tag, dq);
    auto odo_kernel = [](Dtype dt) {
      if (dt == float16) {
        return omarchy::ComputeKernel::SdpaVjpOdoF16;
      }
      if (dt == bfloat16) {
        return omarchy::ComputeKernel::SdpaVjpOdoBF16;
      }
      return omarchy::ComputeKernel::SdpaVjpOdoF32;
    };
    std::array<omarchy::ComputeBinding, 3> bindings{
        binding(o), binding(cot_o), binding(odo)};
    encoder.dispatch_compute(
        odo_kernel(o.dtype()),
        bindings,
        params,
        checked_u32(static_cast<int64_t>(BH) * qL, tag, dq));
  }

  // P = exp(scale*S - lse), dS = P*(dP - delta)*scale (dS lands in S).
  {
    omarchy::ComputeParams params;
    params.matrix_m = checked_u32(qL, tag, dq);
    params.matrix_n = checked_u32(kL, tag, dq);
    params.matrix_k = checked_u32(BH, tag, dq);
    params.alpha = scale_;
    params.dims = checked_u32(static_cast<uint32_t>(diag_off), tag, dq);
    params.flags = do_causal_ ? 1u : 0u;
    params.lhs_offset = checked_item_offset(S, S.size(), tag, dq);
    params.rhs_offset = checked_item_offset(dP, dP.size(), tag, dq);
    params.output_offset = checked_item_offset(P, P.size(), tag, dq);
    params.shape[0] = checked_item_offset(lse, lse.size(), tag, dq);
    params.shape[1] = checked_item_offset(odo, odo.size(), tag, dq);
    std::array<omarchy::ComputeBinding, 5> bindings{
        binding(S), binding(dP), binding(lse), binding(odo), binding(P)};
    encoder.dispatch_compute(
        omarchy::ComputeKernel::SdpaVjpDsF32,
        bindings,
        params,
        (checked_u32(kL, tag, dq) + 15u) / 16u,
        (checked_u32(qL, tag, dq) + 7u) / 8u,
        checked_u32(BH, tag, dq));
  }

  // dQ = dS K (the K repeat axis broadcasts; the flat result is [B,H,qL,D]).
  Shape dq5_shape = q5.shape();
  array dq5(std::move(dq5_shape), float32, nullptr, {});
  dq5.set_data(allocate_omarchy(dq5.nbytes()));
  encoder.add_temporary(dq5);
  dispatch_matmul(tag, {S, k5}, dq5, 1.0f, 0.0f, false, s);
  copy_gpu(dq5, dq, CopyType::Vector, s);

  // dK = dS^T Q and dV = P^T dO per query head, GQA-summed into the
  // KV-head outputs. The tiles share the score plane's RANK: 5-D with
  // the GQA group axis, plain 4-D at rep=1 where head_split was a
  // no-op — but the ROW extent is kL (the transpose puts keys first:
  // dK = [kL,qL]x[qL,D]), NOT the score plane's qL rows. Taking the
  // whole S shape here allocated [B,H,qL,D]; at qL < kL the matmul's
  // batch_count = out.size()/(kL*D) undercounts (0 at qL=1, kL=2), the
  // dispatch launches no workgroups, and dk/dv keep their stale fill
  // while every earlier plane is correct (2026-10-07, receipts/
  // 2026-10-07-sdpa-vjp-fused-off; the 2026-10-03 zeros at rep=1 and
  // the B=2 half-written signature are this bug).
  Shape tile_shape = S.shape();
  tile_shape[tile_shape.size() - 2] = kL;
  tile_shape.back() = D;
  array dkt(tile_shape, float32, nullptr, {});
  tile_shape.back() = Dv;
  array dvt(tile_shape, float32, nullptr, {});
  dkt.set_data(allocate_omarchy(dkt.nbytes()));
  dvt.set_data(allocate_omarchy(dvt.nbytes()));
  encoder.add_temporary(dkt);
  encoder.add_temporary(dvt);
  // The dK/dV gemms need the transpose as the LEFT operand; the matmul
  // kernels take an rhs stride view but not an lhs one, so the
  // transposes materialize as dense copies (same footprint class as
  // the composed fallback's own transposed matmul copies).
  array s_t = swapaxes_in_eval(S, -1, -2);
  array s_t_dense(s_t.shape(), float32, nullptr, {});
  s_t_dense.set_data(allocate_omarchy(s_t_dense.nbytes()));
  copy_gpu(s_t, s_t_dense, CopyType::General, s);
  encoder.add_temporary(s_t_dense);
  array p_t = swapaxes_in_eval(P, -1, -2);
  array p_t_dense(p_t.shape(), float32, nullptr, {});
  p_t_dense.set_data(allocate_omarchy(p_t_dense.nbytes()));
  copy_gpu(p_t, p_t_dense, CopyType::General, s);
  encoder.add_temporary(p_t_dense);
  dispatch_matmul(tag, {s_t_dense, q5}, dkt, 1.0f, 0.0f, false, s);
  // dV = P^T dO - the COTANGENT, not the forward output o.
  dispatch_matmul(tag, {p_t_dense, co5}, dvt, 1.0f, 0.0f, false, s);

  auto reduce_kernel = [](Dtype dt) {
    if (dt == float16) {
      return omarchy::ComputeKernel::SdpaVjpReduceF16;
    }
    if (dt == bfloat16) {
      return omarchy::ComputeKernel::SdpaVjpReduceBF16;
    }
    return omarchy::ComputeKernel::SdpaVjpReduceF32;
  };
  auto gqa_reduce = [&](const array& tile, array& out, int dim) {
    omarchy::ComputeParams params;
    params.matrix_m = checked_u32(kL, tag, out);
    params.matrix_n = checked_u32(dim, tag, out);
    params.matrix_k = checked_u32(G, tag, out);
    params.lhs_offset = checked_item_offset(tile, tile.size(), tag, out);
    params.output_offset = checked_item_offset(out, out.size(), tag, out);
    std::array<omarchy::ComputeBinding, 2> bindings{binding(tile), binding(out)};
    encoder.dispatch_compute(
        reduce_kernel(out.dtype()),
        bindings,
        params,
        (checked_u32(dim, tag, out) + 31u) / 32u,
        (checked_u32(kL, tag, out) + 3u) / 4u,
        checked_u32(static_cast<int64_t>(B) * Hk, tag, out));
  };
  dk.set_data(allocate_omarchy(dk.nbytes()));
  dv.set_data(allocate_omarchy(dv.nbytes()));
  gqa_reduce(dkt, dk, D);
  gqa_reduce(dvt, dv, Dv);
}

void ConvertFP8::eval_gpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  const std::string tag = name();
  array& out = outputs.at(0);
  auto s = stream();
  auto& encoder = omarchy::get_command_encoder(s);
  std::optional<array> in_temp;
  const array& in =
      ensure_dense(inputs.at(0), inputs.at(0).flags().row_contiguous, in_temp, encoder, s);
  // E4M3 payloads travel as little-endian uint32 word packs of four bytes,
  // so the byte-side array offset must stay 4-byte aligned.
  auto word_aligned = [&](const array& value) {
    return checked_item_offset(value, value.size(), tag, out) % 4 == 0;
  };
  auto kernel = omarchy::ComputeKernel::Fp8ToF32;
  if (to_fp8_) {
    if (out.dtype() != uint8 ||
        (in.dtype() != float32 && in.dtype() != float16 &&
         in.dtype() != bfloat16)) {
      omarchy::unsupported(tag + " dtype", out);
    }
    if (!word_aligned(out)) {
      omarchy::unsupported(tag + " byte alignment", out);
    }
    kernel = select_float_kernel(
        in.dtype(),
        omarchy::ComputeKernel::Fp8FromF32,
        omarchy::ComputeKernel::Fp8FromF16,
        omarchy::ComputeKernel::Fp8FromBF16);
  } else {
    if (in.dtype() != uint8 ||
        (out.dtype() != float32 && out.dtype() != float16 &&
         out.dtype() != bfloat16)) {
      omarchy::unsupported(tag + " dtype", out);
    }
    if (!word_aligned(in)) {
      omarchy::unsupported(tag + " byte alignment", out);
    }
    kernel = select_float_kernel(
        out.dtype(),
        omarchy::ComputeKernel::Fp8ToF32,
        omarchy::ComputeKernel::Fp8ToF16,
        omarchy::ComputeKernel::Fp8ToBF16);
  }
  out.set_data(allocate_omarchy(out.nbytes()));
  if (out.size() == 0) {
    return;
  }
  omarchy::ComputeParams params;
  params.count = checked_u32(in.size(), tag, out);
  params.lhs_offset = checked_item_offset(in, in.size(), tag, out);
  params.output_offset = checked_item_offset(out, out.size(), tag, out);
  std::array<omarchy::ComputeBinding, 4> bindings{
      binding(in), binding(in), binding(in), binding(out)};
  uint32_t words = checked_u32((in.size() + 3) / 4, tag, out);
  encoder.dispatch_compute(
      kernel, bindings, params, omarchy::compute_dispatch_group_count(words));
}

void Quantize::eval_gpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  const std::string tag = name();
  array& out = outputs.at(0);
  auto& encoder = omarchy::get_command_encoder(out.primitive().stream());
  if (mode_ != QuantizationMode::Affine) {
    // Non-affine modes: mxfp4 (round-up e8m0 scale, fp4 e2m1 elements,
    // group 32), nvfp4 (e4m3 scale, fp4 elements, group 16, optional
    // float32 global scale), mxfp8 (round-up e8m0 scale, fp8 e4m3
    // elements, group 32). Conversions mirror the pinned Metal
    // fp4.h / fp8.h helpers bit for bit.
    const array& in_w = inputs.at(0);
    if (bits_ != 4 && bits_ != 8) {
      omarchy::unsupported(tag + " bits", out);
    }
    if (group_size_ != 16 && group_size_ != 32) {
      omarchy::unsupported(tag + " group size", out);
    }
    // ops.cpp binds the global scale to nvfp4 only. The operand count
    // that signals a bound global scale differs by direction: quantize
    // receives {w} plus the optional global scale, dequantize
    // {w, scales} plus it.
    if (!dequantize_ && inputs.size() > 1 && group_size_ != 16) {
      omarchy::unsupported(tag + " global scale", out);
    }
    if (dequantize_ && inputs.size() > 2 && group_size_ != 16) {
      omarchy::unsupported(tag + " global scale", out);
    }
    if (!dequantize_) {
      // Quantize direction: outputs {packed words, one scale byte per
      // group}. Scale bytes insert through the word view with lane
      // atomics, so rhs_offset carries the byte offset.
      array& scales = outputs.at(1);
      std::optional<array> global_scale;
      if (inputs.size() > 1) {
        global_scale = inputs.at(1);
      }
      dispatch_fp_quantize(
          tag,
          in_w,
          out,
          scales,
          global_scale,
          bits_,
          group_size_,
          out,
          stream());
      return;
    }

    // Dequantize direction: inputs {packed words, scale bytes} plus the
    // optional global scale; the output dtype is the ops-promoted
    // floating type (float16, bfloat16, or float32).
    std::optional<array> global_scale;
    if (inputs.size() > 2) {
      global_scale = inputs.at(2);
    }
    dispatch_fp_dequantize(
        tag,
        in_w,
        inputs.at(1),
        out,
        global_scale,
        bits_,
        group_size_,
        stream());
    return;
  }
  // Aligned affine packing: bits 2/4/8 pack uint32 words LSB first with
  // 32/bits values each; bits 3/5/6 pack byte-oriented - 8 values span
  // 3 bytes (bits 3), 8 values span 5 bytes (bits 5), 4 values span 3
  // bytes (bits 6) - into the same uint32 output typed words (upstream
  // CPU quantized.cpp / Metal affine_quantize). The byte stream is
  // exact whenever (group_size * bits) % 32 == 0, which the op-level
  // validation guarantees together with k % group_size == 0.
  if (bits_ != 2 && bits_ != 3 && bits_ != 4 && bits_ != 5 && bits_ != 6 &&
      bits_ != 8) {
    omarchy::unsupported(tag + " bits", out);
  }
  if (group_size_ <= 0 || (group_size_ * bits_) % 32 != 0) {
    omarchy::unsupported(tag + " group size", out);
  }
  if (!dequantize_) {
    const array& in_w = inputs.at(0);
    array& scales = outputs.at(1);
    array& biases = outputs.at(2);
    if (
        (in_w.dtype() != float16 && in_w.dtype() != bfloat16 &&
         in_w.dtype() != float32) ||
        scales.dtype() != in_w.dtype() || biases.dtype() != in_w.dtype()) {
      omarchy::unsupported(tag + " input dtype", out);
    }
    if (out.dtype() != uint32) {
      omarchy::unsupported(tag + " output dtype", out);
    }
    require_float_dtype(tag, in_w, scales, encoder);
    Shape packed_shape = in_w.shape();
    Shape parameter_shape = in_w.shape();
    packed_shape.back() = packed_shape.back() * bits_ / 32;
    parameter_shape.back() /= group_size_;
    if (
        out.shape() != packed_shape || scales.shape() != parameter_shape ||
        biases.shape() != parameter_shape) {
      omarchy::unsupported(tag + " shape", out);
    }
    std::optional<array> w_temp;
    const array& w = ensure_dense(
        in_w, in_w.flags().row_contiguous, w_temp, encoder, stream());
    out.set_data(allocate_omarchy(out.nbytes()));
    scales.set_data(allocate_omarchy(scales.nbytes()));
    biases.set_data(allocate_omarchy(biases.nbytes()));
    if (w.size() == 0) {
      return;
    }
    omarchy::ComputeParams params;
    params.count = checked_u32(w.size() / group_size_, tag, out);
    params.operation = static_cast<uint32_t>(bits_);
    params.lhs_size = checked_u32(w.size(), tag, out);
    params.rhs_size = checked_u32(scales.size(), tag, out);
    params.reduce_size = static_cast<uint32_t>(group_size_);
    params.output_size = checked_u32(out.size(), tag, out);
    params.lhs_offset = checked_item_offset(w, w.size(), tag, out);
    params.rhs_offset =
        checked_item_offset(scales, scales.size(), tag, out);
    params.output_offset = checked_item_offset(out, out.size(), tag, out);
    params.aux_size = checked_u32(biases.size(), tag, out);
    params.aux_offset = checked_item_offset(biases, biases.size(), tag, out);
    std::array<omarchy::ComputeBinding, 4> bindings{
        binding(w), binding(out), binding(scales), binding(biases)};
    auto kernel = select_float_kernel(
        in_w.dtype(),
        omarchy::ComputeKernel::QuantizeF32,
        omarchy::ComputeKernel::QuantizeF16,
        omarchy::ComputeKernel::QuantizeBF16);
    encoder.dispatch_compute(
        kernel,
        bindings,
        params,
        omarchy::compute_dispatch_group_count(params.count));
    return;
  }
  const array& in_w = inputs.at(0);
  const array& in_scales = inputs.at(1);
  const array& in_biases = inputs.at(2);
  // The output dtype is the promoted scales dtype (ops.cpp), and the
  // kernel reads the group parameters in that dtype, so mixed dtypes
  // stay a named rejection. Float64 parameters keep the named error.
  if (
      in_scales.dtype() != out.dtype() ||
      in_biases.dtype() != out.dtype() ||
      (in_scales.dtype() != float16 && in_scales.dtype() != bfloat16 &&
       in_scales.dtype() != float32)) {
    omarchy::unsupported(tag + " scales dtype", out);
  }
  require_float_dtype(tag, in_scales, out, encoder);
  if (in_w.dtype() != uint32) {
    omarchy::unsupported(tag + " weight dtype", out);
  }
  if (
      in_w.shape().size() != in_scales.shape().size() ||
      in_scales.shape() != in_biases.shape()) {
    omarchy::unsupported(tag + " scales shape", out);
  }
  size_t words_per_row = in_w.shape(-1);
  uint64_t out_columns =
      static_cast<uint64_t>(words_per_row) * 32u / bits_;
  uint64_t groups_per_row =
      static_cast<uint64_t>(in_scales.shape(-1));
  if (
      groups_per_row * group_size_ != out_columns ||
      !std::equal(
          in_w.shape().begin(),
          in_w.shape().end() - 1,
          in_scales.shape().begin())) {
    omarchy::unsupported(tag + " shape", out);
  }
  dispatch_affine_dequantize(
      tag, in_w, in_scales, in_biases, out, bits_, group_size_, stream());
}


} // namespace fast

namespace distributed {
OMARCHY_UNSUPPORTED_MULTI(AllReduce)
OMARCHY_UNSUPPORTED_MULTI(AllGather)
OMARCHY_UNSUPPORTED_MULTI(Send)
OMARCHY_UNSUPPORTED_MULTI(Recv)
OMARCHY_UNSUPPORTED_MULTI(ReduceScatter)
} // namespace distributed

} // namespace mlx::core
