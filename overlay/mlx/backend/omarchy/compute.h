// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

#pragma once

#include <vulkan/vulkan.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>
#include <span>
#include <string>
#include <unordered_map>
namespace mlx::core::omarchy {

inline constexpr uint32_t kComputeThreadsPerGroup = 256;
inline constexpr uint32_t kMaxComputeGroupCountX = 65535;
// Spec-minimum maxComputeWorkGroupCount[1]: same value as X, a different axis.
inline constexpr uint32_t kMaxComputeGroupCountY = 65535;
// Spec-minimum maxComputeWorkGroupCount[2]: same value as X, a different axis.
inline constexpr uint32_t kMaxComputeGroupCountZ = 65535;
inline constexpr uint32_t kFloatPowerOperation = 37;
// Vulkan's guaranteed floor for storage-buffer descriptors in one compute
// descriptor set layout. Any kernel may assume this many binding slots.
inline constexpr uint32_t kComputeBindingFloor = 4;
// Binding slots the backend wants when every shipped kernel gets its full
// workspace (multi-index scatter needs five). The live budget is fixed once
// per device at initialization: min(kComputeBindingBudget, the device's
// reported storage-buffer descriptor limits), and kernels needing more than
// that budget refuse by name instead of dispatching. The spec floor is why
// the pre-2026-09-02 four-slot constant was portable, not a device ceiling:
// real drivers report orders of magnitude more.
// Twenty-five slots fit the widest kernel today: the multi-weight decode
// GEMV binds x plus, per weight, packed words, scales, biases, the
// output, an Add addend, and the Add output (kQmmVecMultiBindings); the
// out-gate prologue variant adds three more. The triple-index scatter
// needs six.
inline constexpr uint32_t kComputeBindingBudget = 28;
// Bindings of the QmmVecQ4Multi kernels and their per-weight stride.
// Four weights cover a GatedDeltaNet layer's qkv/z/a/b projections of one
// normed row in one dispatch.
inline constexpr uint32_t kQmmVecMultiWeights = 4;
inline constexpr uint32_t kQmmVecMultiBindingsPerWeight = 6;
inline constexpr uint32_t kQmmVecMultiBindings =
    1 + kQmmVecMultiWeights * kQmmVecMultiBindingsPerWeight;
// Multi-token (verify / small-batch) GEMV route: the largest compiled
// token dimension (the token16 blob); rows 2..16 route to the token
// kernels, rows > 16 compose.
inline constexpr uint32_t kQmmVecTokenRowsMax = 16;
// The out-gate prologue adds three slots: the gate and pre-multiply
// vectors it reads, and the materialized product (kQmmVecMultiBindings + 3).
inline constexpr uint32_t kDenseVecMultiWeights = 3;
inline constexpr uint32_t kDenseVecMultiBindingsPerWeight = 2;
inline constexpr uint32_t kDenseVecMultiBindings =
    1 + kDenseVecMultiWeights * kDenseVecMultiBindingsPerWeight;

constexpr uint32_t compute_dispatch_group_count(uint32_t count) {
  if (count == 0) {
    return 0;
  }
  uint32_t groups = (count - 1) / kComputeThreadsPerGroup + 1;
  return groups < kMaxComputeGroupCountX ? groups : kMaxComputeGroupCountX;
}

constexpr bool compute_index_span_fits(uint64_t offset, uint64_t count) {
  constexpr uint64_t max_index = std::numeric_limits<uint32_t>::max();
  return count <= max_index && offset <= max_index &&
      (count == 0 || count - 1 <= max_index - offset);
}

// Clamp the final advance so a near-UINT32_MAX count cannot wrap.
inline constexpr uint32_t kLogicalChunkElements =
    kMaxComputeGroupCountX * kComputeThreadsPerGroup;

constexpr uint32_t next_logical_chunk_end(uint32_t first, uint32_t count) {
  const uint32_t remaining = count - first;
  const uint32_t chunk =
      remaining < kLogicalChunkElements ? remaining : kLogicalChunkElements;
  return first + chunk;
}

// Logits rows each QmmVecQ4Top1LogitsBF16 workgroup scans.
inline constexpr uint32_t kQmmQ4Top1LogitsRows = 4096u;

// QmmVecQ4Top1LogitsBF16 workgroups over active_n live rows, without the
// uint32 wrap of (active_n + rows - 1) / rows. Pure.
constexpr uint32_t qmm_q4_top1_logits_groups(uint32_t active_n) {
  return active_n / kQmmQ4Top1LogitsRows +
      (active_n % kQmmQ4Top1LogitsRows != 0u ? 1u : 0u);
}

// The QmmQ4Top1 GEMV route dispatches gemv_groups head workgroups and then
// qmm_q4_top1_logits_groups(active_n) top-1 workgroups, both along X. When
// either count is past kMaxComputeGroupCountX, QmmQ4Top1 keeps the fused
// S16/S8 route, which serves or refuses that vocab with its own guard. Pure.
constexpr bool qmm_q4_top1_gemv_grid_fits(uint32_t gemv_groups,
                                          uint32_t active_n) {
  return gemv_groups <= kMaxComputeGroupCountX &&
      qmm_q4_top1_logits_groups(active_n) <= kMaxComputeGroupCountX;
}

enum class ComputeKernel : uint16_t {
  ElementwiseF32,
  ElementwiseF16,
  ElementwiseBF16,
  CastF16F32,
  CastBoolF32,
  CastBoolI32,
  CastBoolF16,
  CastBoolBF16,
  CastF32F16,
  CastBF16F32,
  CastF32BF16,
  CastBF16F16,
  CastF16BF16,
  CastI32F32,
  CastU32F32,
  CastF32I32,
  CastI32F16,
  CastF16I32,
  CastI32BF16,
  CastBF16I32,
  ReduceF32,
  ReduceF16,
  ReduceBF16,
  MatmulF32,
  MatmulF32Coopmat,
  MatmulF16,
  MatmulBF16,
  // Dense single-row GEMV (decode shape); see shaders/matmul_vec.comp.
  MatmulVecF32,
  MatmulVecF16,
  MatmulVecBF16,
  FillF32,
  FillF16,
  FillBF16,
  SoftmaxF32,
  SoftmaxF16,
  SoftmaxBF16,
  LogSumExpF32,
  LogSumExpF16,
  LogSumExpBF16,
  SelectF32,
  SelectF16,
  SelectBF16,
  SelectI32,
  SelectBool,
  SelectComplex64,
  SelectI64,
  CompareF32,
  CompareF16,
  CompareBF16,
  CompareI32,
  CompareU32,
  CompareI64,
  CompareComplex,
  LogicalOrBool,
  CompareBool,
  CopyGeneralF32,
  CopyGeneralF16,
  SliceUpdatePairF16,
  CopyGeneralBF16,
  CopyGeneralU32,
  CopyGeneralBool,
  CopyGeneralU8,
  CopyGeneralU16,
  CopyGeneralU64,
  ArgReduceF32,
  ArgReduceF16,
  ArgReduceBF16,
  ArgReduceI8,
  ArgReduceU8,
  ArgReduceI16,
  ArgReduceU16,
  ArgReduceI32,
  ArgReduceU32,
  ArgReduceI64,
  ArgReduceU64,
  ArangeF32,
  ArangeF16,
  ArangeBF16,
  ArangeI32,
  ArangeU32,
  ArangeI64,
  ArangeU64,
  SortF32,
  SortF16,
  SortBF16,
  SortC64,
  ArgSortF32,
  ArgSortF16,
  ArgSortBF16,
  ArgSortC64,
  SortI32,
  SortU32,
  SortI8,
  SortU8,
  SortI16,
  SortU16,
  ArgSortI32,
  ArgSortU32,
  ArgSortI8,
  ArgSortU8,
  ArgSortI16,
  ArgSortU16,
  RandomBitsU32,
  ElementwiseI32,
  ElementwiseU32,
  ScanF32,
  ScanF16,
  ScanBF16,
  SearchSortedF32,
  SearchSortedF16,
  SearchSortedBF16,
  SearchSortedI32,
  SearchSortedU32,
  SearchSortedI64,
  ReduceGeneralF32,
  ReduceGeneralF16,
  ReduceGeneralBF16,
  ReduceGeneralI32,
  ReduceGeneralU32,
  ReduceGeneralI8,
  ReduceGeneralU8,
  ReduceGeneralI16,
  ReduceGeneralU16,
  ReduceGeneralI64,
  ReduceGeneralU64,
  ReduceGeneralComplex,
  AnyAllF32,
  AnyAllF16,
  AnyAllBF16,
  AnyAllI32,
  AnyAllU32,
  AnyAllBool,
  ScanGeneralF32,
  ScanGeneralF16,
  ScanGeneralBF16,
  ScanGeneralI32,
  ScanGeneralU32,
  ScanGeneralBool,
  ScanGeneralI8,
  ScanGeneralU8,
  ScanGeneralI16,
  ScanGeneralU16,
  ScanGeneralI64,
  ScanGeneralU64,
  ScanGeneralComplex,
  HadamardF32,
  HadamardF16,
  HadamardBF16,
  QmmF32,
  QmmF16,
  QmmBF16,
  DequantF32,
  DequantF16,
  ConvF32,
  ConvF16,
  ConvBF16,
  // Wave 5: indexing and scatter. The U32 kernels carry bitwise word
  // storage, so float32 shares them with int32 and uint32.
  GatherAxisU32,
  GatherAxisI64,
  GatherAxisF16,
  GatherAxisBF16,
  GatherAxisBool,
  GatherAxisComplex64,
  ScatterU32,
  ScatterF16,
  ScatterBF16,
  ScatterComplex64,
  ScatterAxisU32,
  ScatterAxisF16,
  ScatterAxisBF16,
  ScatterAxisComplex64,
  MaskedScatterU32,
  MaskedScatterF16,
  MaskedScatterBF16,
  MaskedScatterBool,
  ScatterMultiU32,
  ScatterMultiF16,
  ScatterMultiBF16,
  ScatterTripleU32,
  ScatterTripleF16,
  ScatterTripleBF16,
  ScatterBoolTriple,
  ScatterGeneralU32,
  ScatterGeneralF16,
  ScatterGeneralBF16,
  ScatterGeneralBool,
  ScatterGeneralU8,
  ScatterGeneralI8,
  ScatterGeneralU16,
  ScatterGeneralI16,
  SliceUpdateReduceF32,
  SliceUpdateReduceF16,
  SliceUpdateReduceBF16,
  SliceUpdateReduceU32,
  TakeF32,
  TakeF16,
  TakeBF16,
  TakeU32,
  TakeU16,
  TakeI64,
  TakeBool,
  TakeComplex64,
  TakeMultiF32,
  TakeMultiF16,
  TakeMultiBF16,
  TakeMultiU32,
  TakeMultiU16,
  TakeMultiI64,
  TakeMultiBool,
  TakeMultiComplex64,
  ClearU32,
  GreedyHighBitsU32,
  BlockMaskF32,
  GatherMmF32,
  GatherMmF16,
  GatherMmBF16,
  SegmentedMmF32,
  SegmentedMmF16,
  SegmentedMmBF16,
  GatherQmmF32,
  GatherQmmF16,
  GatherQmmBF16,
  GatherQmmNbF32,
  GatherQmmNbF16,
  GatherQmmNbBF16,
  // Subgroup gather variants: one workgroup per output element, K
  // split across lanes with a subgroupAdd reduction. The scalar
  // gather kernel is latency-bound at decode shapes (m == 1).
  GatherQmmSubF32,
  GatherQmmSubF16,
  GatherQmmSubBF16,
  GatherQmmNbSubF32,
  GatherQmmNbSubF16,
  GatherQmmNbSubBF16,
  // Wave 8: FFT. FftF32 is the radix-2 Cooley-Tukey pass (complex64 pairs
  // in shared memory); FftRealF32 strips the real part of a complex64
  // buffer into float32 for the irfft tail; FftStageF32 runs the
  // elementwise general-length stages (Cooley-Tukey twiddle multiply,
  // Bluestein chirp multiply, b-table build, pointwise FFT multiply, and
  // the Bluestein epilogue), one thread per element.
  FftF32,
  FftRealF32,
  FftStageF32,
  // Wave 9: fused and custom kernels. Norm forward and VJP kernels run one
  // workgroup per row with float32 arithmetic; the dw kernel runs a single
  // workgroup with per-column accumulators. ConvertFP8 pairs travel as
  // little-endian uint32 word packs of four E4M3 bytes.
  FastRmsNormF32,
  FastRmsNormF16,
  FastRmsNormBF16,
  FastLayerNormF32,
  FastLayerNormF16,
  FastLayerNormBF16,
  FastRmsNormVjpDxF32,
  FastRmsNormVjpDxF16,
  FastRmsNormVjpDxBF16,
  FastLayerNormVjpDxF32,
  FastLayerNormVjpDxF16,
  FastLayerNormVjpDxBF16,
  FastRmsNormVjpDwF32,
  FastRmsNormVjpDwF16,
  FastRmsNormVjpDwBF16,
  FastLayerNormVjpDwF32,
  FastLayerNormVjpDwF16,
  FastLayerNormVjpDwBF16,
  CrossEntropyVjpF32,
  CrossEntropyVjpF16,
  CrossEntropyVjpBF16,
  CrossEntropyF32,
  CrossEntropyF16,
  CrossEntropyBF16,
  // FusedRoPE: one thread rotates one (position, frequency) pair; the
  // Freqs variants take a float32 inv-frequencies source, the base
  // variants compute exp(-i * log(base)/(dims/2)) in-shader from the
  // precomputed beta push constant. See shaders/fast_rope.comp for the
  // contract cases and the push-constant field mapping.
  FastRopeF32,
  FastRopeF16,
  FastRopeBF16,
  FastRopeFreqsF32,
  FastRopeFreqsF16,
  FastRopeFreqsBF16,
  // FusedRoPE+RMSNorm (rope_rms_norm route): one workgroup per rotation row
  // reproduces the fast_norm.comp reduction inside fast_rope.comp's bf16
  // word math. bf16 only; every other shape composes the eager chain.
  FastRopeNormBF16,
  Fp8ToF32,
  Fp8ToF16,
  Fp8ToBF16,
  Fp8FromF32,
  Fp8FromF16,
  Fp8FromBF16,
  // Wave 7: linear algebra. One workgroup per batch matrix, float32
  // only, matching the upstream CPU dtype contract; SVD runs as a
  // sweeps kernel plus a separate finalize kernel.
  LinalgCholeskyF32,
  LinalgInverseF32,
  LinalgLuF32,
  LinalgQrF32,
  LinalgEighF32,
  LinalgEigF32,
  LinalgSvdF32,
  LinalgSvdFinalizeF32,
  // FixFastSdpaAndNorm (W9): dw stage 2 - column sum of the per-row
  // partials from the VjpDw kernels. The VjpDw enums above are the
  // partial stage; this one sums rows into the gradient dtype.
  FastRmsNormVjpDwReduceF32,
  FastRmsNormVjpDwReduceF16,
  FastRmsNormVjpDwReduceBF16,
  // WideRowTopK: one workgroup per row binary-searches the monotone key
  // and serially emits the argpartition indices. One variant per input
  // dtype (f32, f16, bf16).
  // Complex64Transport: complex64 transport and elementwise. One
  // element is a vec2 (re, im) pair in std430 storage, so offsets and
  // strides are item offsets exactly like the float32 kernels; no
  // 16-bit storage features are involved. ComplexElementwise carries
  // the operation code (conjugate/add/sub/mul/div/negate) in
  // params.operation; ComplexReal and ComplexImag extract one
  // component to float32; the Cast* pairs mirror the upstream
  // static_cast rules (real source promotes to (x, 0), complex64
  // source reads real()).
  ComplexElementwise,
  ComplexReal,
  ComplexImag,
  CastF32Complex64,
  CastI32Complex64,
  CastU32Complex64,
  CastBoolComplex64,
  CastF16Complex64,
  CastBF16Complex64,
  CastComplex64F32,
  FillComplex64,
  CopyGeneralComplex64,
  // ComplexAbs: magnitude |z| of a complex64 element into float32,
  // the value-side counterpart to compare_complex and the missing
  // piece upstream allclose needs for complex differences. The shader
  // (shaders/complex_extract.comp, operation 2) implements hypot(re,
  // im) with overflow-safe scaling so large-magnitude inputs do not
  ComplexAbs,
  // ComplexAbsAsComplex: same magnitude kernel but the output buffer
  // is complex64 (vec2): the magnitude lands in .x and 0 in .y so
  // the downstream Cast(complex64 -> float32) reads real() and gets
  // the magnitude. This is the path Abs::eval_gpu takes when ops.cpp
  // builds the primary output as complex64 and applies a separate
  // astype Cast downstream.
  ComplexAbsAsComplex,
  // ScatterDeterminism: float scatter reductions ride hardware fp32
  // atomic add where VK_EXT_shader_atomic_float reports
  // shaderBufferFloat32AtomicAdd (llvmpipe does; the M1 Honeykrisp
  // does NOT advertise the extension at all - the pre-2026-09-02
  // "measured on both" note was a misread of llvmpipe's feature list
  // on a box exposing both devices). The FADD variants accumulate
  // Sum/Prod in an fp32 per-element scratch and the Bool variants
  // carry packed-word byte read-modify-write; the f16/bf16 FADD blobs
  // also serve Prod for those dtypes. The FCAS variants are the
  // no-extension twins: op 11 is replaced by the op-17 compare-
  // exchange add, Prod's op 13 CAS is unchanged.
  ScatterFAddF32,
  ScatterFAddF16,
  ScatterFAddBF16,
  ScatterFAddMultiF32,
  ScatterFAddTripleF32,
  ScatterFAddGeneralF32,
  ScatterFCasF32,
  ScatterFCasF16,
  ScatterFCasBF16,
  ScatterFCasMultiF32,
  ScatterFCasTripleF32,
  ScatterFCasGeneralF32,
  ScatterBool,
  ScatterBoolMulti,
  ScatterAxisFAddF32,
  ScatterAxisFAddF16,
  ScatterAxisFAddBF16,
  ScatterAxisFCasF32,
  ScatterAxisFCasF16,
  ScatterAxisFCasBF16,
  ScatterAxisBool,
  // DecodeGemv: matrix-vector kernel for Qmm when lhs has a single
  // row (the decode shape). One workgroup owns eight output columns;
  // lanes stride single k steps so weight reads stay coalesced. The
  // default reduction is a five-round workgroup-shared tree.
  QmmVecF32,
  QmmVecF16,
  QmmVecBF16,
  // DecodeGemvSubgroup: same shader compiled with -DUSE_SUBGROUP=1,
  // replacing the tree with one subgroupAdd per 32-lane slot. Dispatch
  // is gated in primitives.cpp on caps.subgroup_size == 32 and the
  // ARITHMETIC subgroup-feature bit; a device that lacks either falls
  // back to QmmVecF32/16/BF16. These enum values live at the end so
  // older indices stay stable for the GPU-profile NDJSON stream.
  QmmVecSubgroupF32,
  QmmVecSubgroupF16,
  QmmVecSubgroupBF16,
  QmmTileF32,
  QmmTileF16,
  QmmTileBF16,
  FusedChainF32,
  FusedChainF16,
  QuantizeF32,
  QuantizeF16,
  ReduceGeneralBool,
  // Numeric casts: one blob per source/destination storage-width pair.
  // Runtime dtype codes preserve integer signedness, floating conversion,
  // and complex real-part projection without a per-dtype kernel matrix.
  CastIntW1W1,
  CastIntW1W2,
  CastIntW1W4,
  CastIntW1W8,
  CastIntW2W1,
  CastIntW2W2,
  CastIntW2W4,
  CastIntW2W8,
  CastIntW4W1,
  CastIntW4W2,
  CastIntW4W4,
  CastIntW4W8,
  CastIntW8W1,
  CastIntW8W2,
  CastIntW8W4,
  CastIntW8W8,
  // NarrowIntTail: widened-word bitwise variants for the 8/16/64-bit
  // integer family (BitwiseBinary and BitwiseInvert only; the host
  // refuses every other operation on these dtypes by name). W2 blobs
  // need 16-bit storage, W8 blobs the shaderInt64 feature.
  CompareU64,
  ElementwiseI8,
  ElementwiseU8,
  ElementwiseI16,
  ElementwiseU16,
  ElementwiseI64,
  ElementwiseU64,
  // NarrowIntTail: narrow-int comparisons. Byte variants ride the
  // packed word transport; 16-bit variants need 16-bit storage.
  CompareI8,
  CompareU8,
  CompareI16,
  CompareU16,
  // NarrowIntTail: 8/16-bit Scatter through the packed byte-insert
  // (8-bit) and plain 16-bit store winner writes, NONE reduce only.
  ScatterU8,
  ScatterI8,
  ScatterU16,
  ScatterI16,
  ScatterMultiU8,
  ScatterMultiI8,
  ScatterMultiU16,
  ScatterMultiI16,
  ScatterTripleU8,
  ScatterTripleI8,
  ScatterTripleU16,
  ScatterTripleI16,
  // NarrowIntTail: 64-bit and 16-bit non-zero scalar fills; the U64
  // variant rides shaderInt64, the U16 variant 16-bit storage.
  FillU64,
  FillU16,
  // MultiBlockSort: one global-memory bitonic compare-exchange stage
  // (shaders/sort_merge.comp) that continues sort_suffix past 1024-wide
  // rows. The host launches one dispatch per network stage and
  // alternates a ping-pong buffer pair; ARGSORT variants carry the
  // source positions in a parallel index buffer for the stable order.
  SortMergeF32,
  SortMergeF16,
  SortMergeBF16,
  SortMergeI32,
  SortMergeU32,
  ArgSortMergeF32,
  ArgSortMergeF16,
  ArgSortMergeBF16,
  ArgSortMergeC64,
  ArgSortMergeI32,
  ArgSortMergeU32,
  // Quantize-mode kernels (mxfp4 / nvfp4 / mxfp8): the affine shaders
  // compiled with -DFP_MODE=1. Byte-packed fp4/fp8 element codes, byte
  // scales through a uint word view, no bias term. Appended at the end
  // so older indices stay stable for the GPU-profile NDJSON stream.
  QuantizeFpF32,
  QuantizeFpF16,
  QuantizeFpBF16,
  DequantFpF32,
  DequantFpF16,
  DequantFpBF16,
  QmmFpF32,
  QmmFpF16,
  QmmFpBF16,
  QmmVecFpF32,
  QmmVecFpF16,
  QmmVecFpBF16,
  QmmVecSubgroupFpF32,
  QmmVecSubgroupFpF16,
  QmmVecSubgroupFpBF16,
  QmmTileFpF32,
  QmmTileFpF16,
  QmmTileFpBF16,
  // Gathered fp-mode matmul (gather_qmm.comp with -DFP_MODE=1
  // -DNO_BIAS=1): GatherQMM and GatherQQMM in the mxfp4 / nvfp4 /
  // mxfp8 modes, no bias term. Appended after the affine fp kernels
  // so older indices stay stable for the GPU-profile NDJSON stream.
  GatherQmmNbFpF32,
  GatherQmmNbFpF16,
  GatherQmmNbFpBF16,
  // GatherQmmNbFp plus the nvfp4 output global-scale correction: a
  // fifth binding carries the float32 global_scale_w word.
  GatherQmmNbFpHgsF32,
  GatherQmmNbFpHgsF16,
  GatherQmmNbFpHgsBF16,
  MatmulComplex64,
  // DecodeQ4Word is appended for GPU-profile enum stability. The six
  // binaries share one affine transposed 4-bit/group-64 kernel shape.
  QmmVecQ4WordF32,
  QmmVecQ4WordF16,
  QmmVecQ4WordBF16,
  QmmVecQ4WordSubgroupF32,
  QmmVecQ4WordSubgroupF16,
  QmmVecQ4WordSubgroupBF16,
  // Prefill register block for the transposed affine 4-bit/group-64 f16
  // path. Appended so existing GPU-profile kernel ids stay stable.
  QmmTileRbF16,
  // Prefill on the 8x8x8 fp32 cooperative matrix, same layout as
  // QmmTileRbF16 (shaders/qmm_coopmat.comp).
  QmmPrefillCoopmatF16,
  MatmulBF16Coopmat,
  // Eager BF16 SwiGLU fusion. Appended to keep profile kernel ids stable.
  FusedChainBF16,
  // Four-wide binary add/mul/div/sub on 16-bit storage
  // (shaders/binary_vec.comp); dispatch_float_elementwise_to gates on
  // alignment. Appended to keep profile kernel ids stable.
  BinaryVecF16,
  BinaryVecBF16,
  // Register-blocked f16 matmul (shaders/matmul_rb.comp), same
  // arithmetic as MatmulF16 on a 64x64 tile; dispatch_matmul gates on
  // matrix_m >= 32 and no bias.
  MatmulRbF16,
  // Straight-line four-wide SwiGLU chain (shaders/swiglu.comp) with the
  // fused_chain.comp rounding; dispatch_chain pattern-matches it.
  SwigluF16,
  SwigluBF16,
  // DecodeFusion multi-weight Q4 GEMV (shaders/qmm_vec.comp
  // QMM_VEC_MULTI): up to four transposed 4-bit/group-64 weights per
  // dispatch with optional fused Add epilogues. Appended to keep
  // profile kernel ids stable.
  QmmVecQ4MultiF32,
  QmmVecQ4MultiF16,
  QmmVecQ4MultiBF16,
  QmmVecQ4MultiSubgroupF32,
  QmmVecQ4MultiSubgroupF16,
  QmmVecQ4MultiSubgroupF16R2S4W2,
  QmmVecQ4MultiSubgroupBF16,
  // Non-contracted large-prefill fallback; appended to preserve profile ids.
  QmmTileRbPreciseF16,
  // Native-order single-query f16 attention; append-only profile id.
  SdpaDecodeNativeF16,
  // Affine quantize/dequantize bfloat16; append-only profile id.
  QuantizeBF16,
  DequantBF16,
  // Same shader compiled with -DBF16_IO=1 (uint16 word view, exact
  // widening, RNE stores, f32 internals, composition-exact arm); appended
  // to keep profile kernel ids stable.
  SdpaDecodeNativeBF16,
  // Scalar-FMA prefill kernels that leave the 8x8x8 cooperative matrix
  // (shaders/qmm_fma.comp, shaders/matmul_fma_bf16.comp); append-only
  // profile id.
  QmmPrefillFmaF16,
  MatmulBf16Fma,
  // Bench ladder variants of the FMA tile shape; removed once the
  // shape is picked.
  QmmPrefillFmaL16C4F16,
  QmmPrefillFmaL8C4F16,
  QmmPrefillFmaPreciseF16,
  MatmulBf16FmaL16C4,
  // Decode trio pipelines (shaders/fast_trio.comp compiled three
  // times, f16): near-copies of the standalone RMSNorm row, RoPE pair,
  // and SwiGLU kernels. One source, one straight-line body per
  // pipeline; a single mode-switched megashader measurably regressed
  // decode tok/s on Honeykrisp. Append-only profile ids.
  FastTrioNormF16,
  FastTrioRopePairF16,
  FastTrioSwigluF16,
  // Symmetric-int8 matmul with runtime-quantized activations
  // (shaders/int8_matmul.comp); fast::Int8Matmul. Append-only profile id.
  Int8MatmulOp,
  Custom,
  MatmulVecMultiBF16,
  // Finer-M twin of QmmPrefillCoopmatF16 (shaders/qmm_coopmat.comp with
  // -DTILE_ROWS=16) for a grid too small to fill a wide part.
  // Appended to keep profile kernel ids stable.
  QmmPrefillCoopmatM16F16,
  // bf16-activation twins of the coopmat pair: identical fp32 coopmat
  // math and k chain, bf16 x widening and RNE bfloat16 drain.
  // Appended to keep profile kernel ids stable.
  QmmPrefillCoopmatBF16,
  QmmPrefillCoopmatM16BF16,
  // Direct-global-load A twins of the bf16 coopmat pair: x is widened to
  // f32 by a cast pass, so the shader coopMatLoads A tiles straight from
  // the f32 buffer (bf16 -> f32 widening is exact, so the k chain is
  // bit-identical) and the x_s staging disappears. Append-only ids.
  QmmPrefillCoopmatBF16X32,
  QmmPrefillCoopmatM16BF16X32,
  // FULL_N twins (matrix_n % 32 == 0): column_ok compiled out.
  QmmPrefillCoopmatBF16X32FullN,
  QmmPrefillCoopmatM16BF16X32FullN,
  // M16 LDS_PAD / CHUNK_DEQ twins (q16 verify lever); append-only ids.
  QmmPrefillCoopmatM16BF16X32FullNLdsPad,
  QmmPrefillCoopmatM16BF16X32FullNChunk,
  QmmPrefillCoopmatM16BF16X32FullNChunkPad,
  // Native-shape two-pass long-context decode SDPA (f16): pass 1 runs one
  // 32-thread workgroup per (head, block) - native Metal's
  // sdpa_vector_2pass_1 grid - and writes the fused kernel's exact f16/f32
  // block partials to a scratch binding; pass 2 folds them with the fused
  // kernel's pass-2 code unchanged. Append-only profile ids.
  SdpaDecodeNativeTwoPassP1F16,
  SdpaDecodeNativeTwoPassP2F16,
  // Fused gated-delta-rule decode step (GDN linear attention, T=1, bf16
  // activations, f32 state). Append-only profile id.
  GatedDeltaDecodeBF16,
  // Fused gated-delta-rule prefill scan (same contract, T>1, one
  // workgroup per head scanning the token axis; state rides hf in
  // place). Append-only profile id.
  GatedDeltaPrefillBF16,
  // Chunked cooperative-matrix prefill scan (Metal gated_delta_fused_chunk
  // shape, C=8): single pass, one 128-thread workgroup per (head, Dv/32
  // slice), 4 simdgroups each holding an 8-row state slice as sixteen 8x8
  // f32 coopmat tiles; square bf16 Dk=Dv=128, Hk=Hv, maskless, scalar g,
  // coopmat device. Append-only profile id.
  GatedDeltaPrefillCoopmatBF16,
  // Round-trip-diet variant of the kernel above: identical per-element
  // arithmetic and order, restructured synchronization (double-buffered
  // chunk staging, 4-slice state-update waves). Selected only by
  // MLX_OMARCHY_GDN_BATCH. Append-only profile id.
  GatedDeltaPrefillCoopmatBatchBF16,
  // GDN prefill kkt/qkt hoist: pass A computes the state-independent
  // K.K^T / Q.K^T tiles for every chunk in parallel (bit-identical loop-1
  // sequence); pass B runs the recurrence off the f32 tiles on the
  // state-wave body. Default ON for T >= 512; kill switch
  // MLX_OMARCHY_GDN_HOIST=0.
  GatedDeltaPrefillKktqkt,
  GatedDeltaPrefillCoopmatHoistBF16,
  // Two-dispatch split of the batch coopmat prefill kernel: pass A
  // (SplitPrep) computes each chunk's state-independent tiles (K.K^T,
  // Q.K^T, N, (I+N)^-1 Neumann, QKt_tri, diag(beta)V) in parallel;
  // pass B (SplitWalk) runs the serial recurrence with those tiles
  // consumed from scratch. Identical per-element arithmetic and order -
  // outputs are bit-identical to GatedDeltaPrefillCoopmatBatchBF16.
  // Selected by MLX_OMARCHY_GDN_SPLIT (default ON). Append-only ids.
  GatedDeltaPrefillCoopmatSplitPrepBF16,
  GatedDeltaPrefillCoopmatSplitWalkBF16,
  // macOS-shape per-token recurrent prefill scan (Metal gated_delta_step
  // shape): one 32-lane subgroup per (hv, dv) row holds the row's
  // Dk/32 = 4 f32 state elements in registers and walks the token axis
  // sequentially; kv/o ride hardware subgroupAdd trees, so outputs are
  // NOT bit-identical to the chunked scan - the gate is the fp64
  // reference tolerance. Maskless scalar-g square bf16 shape on 32-lane
  // subgroup devices only. Selected only by MLX_OMARCHY_GDN_RECUR32=1.
  // Append-only profile id.
  GatedDeltaPrefillRecur32BF16,
  // Fused RMSNorm + SwiGLU-gate / RMSNorm + scalar-multiply epilogues
  // for the GDN decode chain (bf16). Mode 0 replaces
  // FastRmsNormBF16 + CastBF16F32 x2 + FusedChainF32(sigmoid,mul,mul)
  // + CastF32BF16; mode 1 replaces FastRmsNormBF16 +
  // ElementwiseBF16(mul). Same row reduction as fast_norm.comp.
  // Append-only profile id.
  FastNormGatedBF16,
  FastNormGatedOnlyBF16,
  // GDN decode conv: conv_input = concat(state, x) folded into the
  // depthwise conv read (T == 1) with the shifted carry-out state
  // written in-kernel. Replaces CopyGeneral x2 (concat halves) +
  // ConvBF16 + the trailing contiguous state view. Tap body copied
  // verbatim from conv.comp. Append-only profile id.
  GdnConvDecodeBF16,
  // The composition-exact bf16 decode arm at the Qwen3.8 full-attention
  // query width (same shader source, -DSDPA_DIM=256; every f32 op and
  // its order matches the composed path, so the route is bit-identical
  // to the composition it replaces). Append-only profile id.
  SdpaDecodeNativeBF16Hd256,
  // Greedy-argmax decode head (qmm_vec.comp QMM_VEC_GREEDY): bounds,
  // compaction, exact survivor columns, selection, and the flagged full
  // path, one kernel selected per stage. Append-only profile id.
  QmmVecGreedyBF16,
  // Four-wide contiguous unary Sigmoid on 16-bit storage
  // (shaders/unary_vec.comp); dispatch_float_elementwise_to gates on
  // alignment. Appended to keep profile kernel ids stable.
  UnaryVecF16,
  UnaryVecBF16,
  // Lean elementwise.comp builds (-DLITE: ops 0-10 only). Appended to keep profile ids stable.
  ElementwiseLiteF32,
  ElementwiseLiteF16,
  ElementwiseLiteBF16,
  // Standalone silu chain: shaders/swiglu.comp built with -DSILU_ONLY (up == 1.0).
  SiluF16,
  SiluBF16,
  // Depthwise 1-D conv (shaders/conv_dw1d.comp), bit-exact to conv.comp on that shape.
  ConvDw1dF32,
  ConvDw1dF16,
  ConvDw1dBF16,
  // f32-score SDPA composition matmuls on bf16 operands (shaders/matmul_coopmat.comp
  // A_BF16/B_BF16/A_SCALE and B_BF16/OUT_BF16), bit-identical to cast + f32 matmul + cast.
  MatmulF32CoopmatQkBF16,
  MatmulF32CoopmatPvBF16,
  // Legacy per-row GDN decode (shaders/gated_delta_decode_perrow.comp):
  // the pre-shared-tile kernel, bit-identical arithmetic, slower on
  // G13C, faster on G13G. Selected per chip; MLX_OMARCHY_GDN_DECODE_TILE
  // overrides. Append-only profile id.
  GatedDeltaDecodeBF16Untiled,
  GatedDeltaDecodeBF16Pf,
  // Out-gate prologue multi-weight decode GEMV
  // (qmm_vec.comp -DQMM_VEC_OUTGATE): x = out * sigmoid(gate) is
  // computed per x quad inside the kernel with the elementwise
  // arithmetic and rounding, so the standalone Sigmoid and Multiply
  // dispatches are deleted. bf16 + subgroup only. Append-only profile
  // id.
  QmmVecQ4MultiOutgateBF16,
  // Attn128 decode SDPA widths: the composition-exact bf16 arm at every
  // multiple of 32 up to 256 (same shader source, -DSDPA_DIM=N; every f32
  // op and its order matches the composed path, so each width is
  // bit-identical to the composition it replaces), and the f16 arm at
  // head_dim 128 (two dim pairs per lane) with its native-shape two-pass
  // pair. Append-only profile ids.
  SdpaDecodeNativeBF16Hd32,
  SdpaDecodeNativeBF16Hd96,
  SdpaDecodeNativeBF16Hd128,
  SdpaDecodeNativeBF16Hd160,
  SdpaDecodeNativeBF16Hd192,
  SdpaDecodeNativeBF16Hd224,
  SdpaDecodeNativeF16Hd128,
  SdpaDecodeNativeTwoPassP1F16Hd128,
  SdpaDecodeNativeTwoPassP2F16Hd128,
  // Attn128: one-workgroup-per-row small-k wide-row value Partition
  // (shaders/partition_smallk.comp) - radix-selects the kth largest key and
  // bitonic-sorts the k candidates in one dispatch, tail-slice bit-exact to
  // the wide-row sort path it replaces for finite rows. Append-only
  // profile ids.
  PartitionSmallKF32,
  PartitionSmallKF16,
  PartitionSmallKBF16,
  // VjpKernels fused backward kernels (append-only profile ids):
  // gated-delta-rule state recall + backward (upstream #4565) and the
  // SDPA VJP row-dot, P/dS, and GQA reduce passes (upstream #4563).
  GdnVjpSaveBF16,
  GdnVjpBF16,
  SdpaVjpOdoF32,
  SdpaVjpOdoF16,
  SdpaVjpOdoBF16,
  SdpaVjpDsF32,
  SdpaVjpLseF32,
  SdpaVjpReduceF32,
  SdpaVjpReduceF16,
  SdpaVjpReduceBF16,
  // Jw16NormApple: Apple-tree RMS norm port (one WG per row, per-thread
  // CONTIGUOUS N_READS=8 loads held in registers, subgroupSum + 1
  // second-level shared + subgroupSum, 3 barriers; reduction ORDER differs
  // from the deployed tree; admissible under the w76 numerics policy).
  FastRmsNormAppleBF16,
  // Apple-tree reductions for the fused decode RMSNorm epilogues. Same
  // 32-lane subgroup + shared partial structure as FastRmsNormAppleBF16.
  FastNormGatedAppleBF16,
  FastNormGatedOnlyAppleBF16,
  FastRopeNormAppleBF16,
  GdnConvDecodeAppleBF16,
  // Prefill-axes rasterization / issue-quality twins of the x32 FullN
  // prefill route (receipts/2026-10-03-prefill-axes): a different
  // workgroup-to-tile mapping (RasterSwap / RasterG2/G4/G8) or two
  // column tiles per A-tile load (TwoN), same per-output ascending-k
  // f32 chain - all digest-identical to the shipped kernels by
  // construction. Env-selected (MLX_OMARCHY_QMM_RASTER / _TWON /
  // _PERSIST in primitives.cpp). Append-only profile ids.
  QmmPrefillCoopmatBF16X32FullNRasterSwap,
  QmmPrefillCoopmatBF16X32FullNRasterG2,
  QmmPrefillCoopmatBF16X32FullNRasterG4,
  QmmPrefillCoopmatBF16X32FullNRasterG8,
  QmmPrefillCoopmatBF16X32FullNTwoN,
  // GDN decode, composed-order specializations (the three decode shaders
  // built with -DGDN_COMPOSED_ORDER=1): dispatched only for flag bit 9
  // (A_log f32) so the default kernels stay the v0.7.26 binaries.
  // Append-only profile ids.
  GatedDeltaDecodeBF16Composed,
  GatedDeltaDecodeBF16UntiledComposed,
  GatedDeltaDecodeBF16PfComposed,
  // QmmPeak twins of the g4 route (receipts/2026-10-04-qmm-roofline):
  // whole-chunk B dequant behind one fence (Chunk) and a padded shared
  // B-tile row stride (LdsPad), same per-output ascending-k f32 chain
  // - digest-identical to the shipped kernels by construction.
  // Env-selected (MLX_OMARCHY_QMM_CHUNK / _LDSPAD in primitives.cpp;
  // the padded stride is the landed default, =0 opts out).
  // Append-only profile ids.
  QmmPrefillCoopmatBF16X32FullNChunk,
  QmmPrefillCoopmatBF16X32FullNLdsPad,
  QmmPrefillCoopmatBF16X32FullNChunkPad,
  // Multi-token (verify / small-batch, q_len 2..16) grouped Q4 GEMV:
  // the multi-weight kernel with the token dimension inside the k walk
  // (per-row bit-identical to the single-token column); append-only
  // profile ids.
  QmmVecQ4MultiToken4SubgroupBF16,
  QmmVecQ4MultiToken16SubgroupBF16,
  QmmVecQ4MultiToken4BF16,
  QmmVecQ4MultiToken16BF16,
  QmmVecQ4MultiToken8SubgroupBF16,
  QmmVecQ4MultiToken8BF16,
  // Multi-token causal decode attention (q_len 2..16): per-row
  // single-query arm over the visible key prefix; append-only id.
  SdpaDecodeRowsBF16Hd128,
  // Flash-style bf16 SDPA prefill (shaders/sdpa_prefill_flash.comp):
  // online softmax, no materialized scores, for q_len where the
  // composed route's f32 score matrix exceeds the uint32 element or
  // descriptor byte limits. Append-only profile id.
  SdpaPrefillFlashBF16Hd128,
  // f16 matmul with fp16-operand cooperative matrices loaded straight
  // from the buffers (shaders/matmul_coopmat_direct.comp), one build per
  // orientation: Nn = row-major lhs and rhs, Nt = n-major rhs, Tn =
  // column-major lhs, Tt = both. Same stored bits as MatmulRbF16.
  // Append-only profile ids.
  MatmulDirectF16Nn,
  MatmulDirectF16Nt,
  MatmulDirectF16Tn,
  MatmulDirectF16Tt,
  // The same kernel on fp32 operand matrices for f32 matmul.
  // Append-only profile ids.
  MatmulDirectF32Nn,
  MatmulDirectF32Nt,
  MatmulDirectF32Tn,
  MatmulDirectF32Tt,
  MatmulDirectF16NtK4S8,
  MatmulDirectF16TnWS8,
  MatmulDirectF32NtK4S8,
  MatmulDirectF32NnK4S8, // retired (MatmulGap H36, H37): no row, no shader; the id stays (append-only)
  MatmulDirectF32TnWS8,
  // bf16 direct builds: only with GL_EXT_bfloat16 at build time and a
  // driver with bf16 cooperative matrices (cooperative_matrix_bf16_8).
  MatmulDirectBF16Nn,
  MatmulDirectBF16Nt,
  MatmulDirectBF16Tn,
  MatmulDirectBF16Tt,
  MatmulDirectBF16TnWS8,
  MatmulDirectBF16NtK4S8,
  // Batch-shared bf16 decode GEMV (MLX_OMARCHY_QMV_BATCH, default on, B <= 4).
  QmmVecQ4WordSubgroupBatch4BF16,
  // Small-row bf16 decode (MLX_OMARCHY_QMM_ROWS, default on, R <= 8 per
  // pass). Appended after Batch4 so profile kernel ids stay stable.
  // MLX_OMARCHY_QMM_MMA_ROWS (default off) diverts 4..16-row gate-passing
  // calls to the QmmPrefillCoopmat route instead of this chain.
  QmmVecQ4WordSubgroupRows8BF16,
  // Wider batch-shared bf16 decode GEMV (B <= 8): one dispatch for a short
  // verify pass of 5 to 8 rows, so the weight stream is read once instead of
  // once per 4-row block. Each row matches QmmVecQ4WordSubgroupBatch4BF16.
  QmmVecQ4WordSubgroupBatch8BF16,
  // Bonsai 1-bit / 2-bit affine decode: enum bindings for the shader
  // lookup tables in compute.cpp. The dispatch tables reference these
  // names; the matching fast primitives live in mlx/fast.cpp via the
  // bonsai-qmv patch (patches/mlx-fast-bonsai-qmv.patch).
  BonsaiQ1QmvSubgroupF32,
  BonsaiQ1QmvSubgroupF16,
  BonsaiQ1QmvSubgroupBF16,
  BonsaiQ1QmvTreeF32,
  BonsaiQ1QmvTreeF16,
  BonsaiQ1QmvTreeBF16,
  BonsaiQ1DequantF32,
  BonsaiQ1DequantF16,
  BonsaiQ1DequantBF16,
  BonsaiQmvWideSubgroupBF16R2,
  BonsaiQmvWideSubgroupBF16R3,
  BonsaiQmvWideSubgroupBF16R4,
  BonsaiQmvWideSubgroupBF16R5,
  BonsaiQmvWideSubgroupF16R2,
  BonsaiQmvWideSubgroupF16R3,
  BonsaiQmvWideSubgroupF16R4,
  BonsaiQmvWideSubgroupF16R5,
  // G14C f16 a @ b.T row (MatmulGap H29, H31).
  MatmulDirectF16NtK2S8,
  // Byte-identical copy of the pre-tiled int8_matmul.comp, kept selectable
  // through MLX_OMARCHY_INT8_NAIVE=1 for A/B bit-compare tests and
  // benchmarks (test_int8_matmul.cpp). Append-only profile id.
  Int8MatmulNaiveOp,
  // Cooperative-matrix f16xf16 -> f32 default (shaders/int8_matmul_coop.comp);
  // dispatched when the device reports cooperative_matrix_f16_8 and
  // subgroup size 32, the host falls back to the tiled int32-imad kernel
  // otherwise. Append-only profile id.
  Int8MatmulCoopOp,
  // f32-FMA register-blocked route (shaders/int8_matmul_f32fma.comp):
  // exact integer-valued f32 group accumulation, host-gated to
  // k_total % 4 == 0 and 32 <= group <= 1024 (the exact-f32 bound is
  // 16384 * 1024 = 2^24; see the shader header). Append-only profile id.
  Int8MatmulF32FmaOp,
  // f32 cooperative-matrix route (shaders/int8_matmul_f32coop.comp): the
  // host widens int8 X/W to exact f32 temps, the kernel runs per-group
  // 8x8x8 f32 MMAs (exact by the same 2^24 integer-sum argument; see the
  // shader header) and flushes per group. Host-gated to
  // k % 8 == 0, group % 8 == 0, 32 <= group <= 1024, m >= 32, n >= 32,
  // non-swiglu. Append-only profile id.
  Int8MatmulF32CoopOp,
  // Fused-SwiGLU epilogue for the swiglu two-matmul decomposition:
  // gate/value f32 totals in, silu(gate)*value with one bf16 rounding
  // out. Append-only profile id.
  Int8SwigluEpilogueOp,
  // Masked build of the recur32 prefill scan (same source, -DMASKED=1): a
  // per-token validity mask [1, T] in the mask binding (shape[3] offset); a
  // masked token leaves the state untouched and writes zero. Kept separate
  // from GatedDeltaPrefillRecur32BF16 because the mask branch in the maskless
  // loop cost the M1 8-12%. Append-only profile id.
  GatedDeltaPrefillRecur32MaskedBF16,
  // Causal flash prefill on the 8x8x8 cooperative matrix, bf16 hd 128, 8
  // query rows per subgroup (shaders/sdpa_prefill_flash_causal_coopmat.comp,
  // MatmulGap H35). Append-only profile id.
  SdpaCausalFlashCoopmatBF16,
  // Byte-table gather lanes (uint8/int8 tables) riding the word
  // transport of shaders/gather_take.comp USE_U8: BYTE_AT lane
  // extraction on reads, atomicOr byte merge into a pre-zeroed output.
  // Append-only profile id.
  TakeU8,
  TakeMultiU8,
  // Tiled sorted-expert gathered 4-bit/group-64 matmul for MoE prefill
  // (shaders/gather_qmm_tile.comp): 32 rows x 64 columns per workgroup, the
  // expert's weight tile dequantized once per run of rows. Appended to keep
  // profile kernel ids stable. Append-only profile id.
  GatherQmmTileF16,
  GatherQmmTileBF16,
  // EXL3 trellis tile decode (fast::Exl3Decode; shaders/exl3_decode.comp).
  // The packed trellis stays uint16; only the output dtype varies and the
  // f16/bf16 variants store integer RNE bit patterns.
  Exl3DecodeF32,
  Exl3DecodeF16,
  Exl3DecodeBF16,
  // Decode gather_qmm_sub reading the scales, biases and index arrays in
  // place (no per-call staging copy). Append-only profile id.
  GatherQmmSubDirectF16,
  GatherQmmSubDirectBF16,
  // Default coopmat prefill routes for 4-bit group 32, 8-bit group 64 and
  // 8-bit group 32 affine weights (QBITS/QGROUP builds of qmm_coopmat.comp).
  // Append-only profile ids.
  QmmPrefillCoopmatF16Q4G32,
  QmmPrefillCoopmatM16F16Q4G32,
  QmmPrefillCoopmatBF16X32Q4G32,
  QmmPrefillCoopmatM16BF16X32Q4G32,
  QmmPrefillCoopmatBF16X32FullNQ4G32,
  QmmPrefillCoopmatM16BF16X32FullNQ4G32,
  QmmPrefillCoopmatBF16X32FullNLdsPadQ4G32,
  QmmPrefillCoopmatF16Q8G64,
  QmmPrefillCoopmatM16F16Q8G64,
  QmmPrefillCoopmatBF16X32Q8G64,
  QmmPrefillCoopmatM16BF16X32Q8G64,
  QmmPrefillCoopmatBF16X32FullNQ8G64,
  QmmPrefillCoopmatM16BF16X32FullNQ8G64,
  QmmPrefillCoopmatBF16X32FullNLdsPadQ8G64,
  QmmPrefillCoopmatF16Q8G32,
  QmmPrefillCoopmatM16F16Q8G32,
  QmmPrefillCoopmatBF16X32Q8G32,
  QmmPrefillCoopmatM16BF16X32Q8G32,
  QmmPrefillCoopmatBF16X32FullNQ8G32,
  QmmPrefillCoopmatM16BF16X32FullNQ8G32,
  QmmPrefillCoopmatBF16X32FullNLdsPadQ8G32,
  // Multi-row word decode (m == 1) for 4-bit group 32, 8-bit group 64 and
  // 8-bit group 32 affine weights. Append-only profile ids.
  QmmVecWordSubgroupF16Q4G32,
  QmmVecWordSubgroupBF16Q4G32,
  QmmVecWordSubgroupF16Q8G64,
  QmmVecWordSubgroupBF16Q8G64,
  QmmVecWordSubgroupF16Q8G32,
  QmmVecWordSubgroupBF16Q8G32,
  // Multi-output forms of the direct decode kernel (4 and 8 outputs per workgroup).
  GatherQmmSubDirectR4F16,
  GatherQmmSubDirectR4BF16,
  GatherQmmSubDirectR8F16,
  GatherQmmSubDirectR8BF16,
  // 3-bit direct decode form (8 outputs per workgroup, f16 only): bit-stream codes, appended so earlier ids do not move.
  GatherQmmSubDirectR8Q3F16,
  // Streaming 6-bit affine decode (qmm_vec6.comp): 4 columns by 1 row for one activation row, 1 column by 8 rows for 2 to 32 rows.
  QmmVec6C4R1F16,
  QmmVec6C1R8F16,
  QmmVec6C4R1BF16,
  QmmVec6C1R8BF16,
  // mxfp4 subgroup decode (gather_qmm_sub.comp -DFP_MODE): appended so earlier ids do not move.
  GatherQmmNbSubFpF32,
  GatherQmmNbSubFpF16,
  GatherQmmNbSubFpBF16,
  // Workgroup-per-row suffix reduction (reduce_row.comp), appended so earlier ids do not move.
  ReduceRowF32,
  ReduceRowF16,
  ReduceRowBF16,
  // Word-per-lane gathered 4-bit group-64 decode (bf16, one 32-lane slot per output element).
  GatherQmmWordBF16,
  // Chunked ArgMin/ArgMax and LogSumExp for long rows (argreduce_chunk.comp, argreduce_combine.comp,
  // logsumexp_chunk.comp, logsumexp_combine.comp), appended so earlier ids do not move.
  ArgReduceChunkF32,
  ArgReduceChunkF16,
  ArgReduceChunkBF16,
  ArgReduceCombine,
  LogSumExpChunkF32,
  LogSumExpChunkF16,
  LogSumExpChunkBF16,
  LogSumExpCombineF32,
  LogSumExpCombineF16,
  LogSumExpCombineBF16,
  // Default-order GDN decode with the native GQA key-head index (gated_delta_decode.comp -DGDN_NATIVE_GQA_INDEX), appended so earlier ids do not move.
  GatedDeltaDecodeBF16Gqa,
  // 2-bit form of the same kernel (bf16, group 64 or 128): 16 codes per word, fp64-gated (no dense 2-bit qmv to match).
  GatherQmmWord2BF16,
  // Untiled prefetch GDN decode, composed order, with the native GQA key-head index (gated_delta_decode_perrow_pf.comp -DGDN_COMPOSED_ORDER -DGDN_NATIVE_GQA_INDEX), appended so earlier ids do not move.
  GatedDeltaDecodeBF16PfComposedGqa,
  // Untiled prefetch GDN decode with thirty-two state words in flight per round trip (gated_delta_decode_perrow_pf.comp -DGDN_PF_WIDE), default order, bf16 A_log; Dk a multiple of 32. Appended so earlier ids do not move.
  GatedDeltaDecodeBF16PfWide,
  // Split-K bf16 single-query decode SDPA, head width 128: pass 1 per (key-value head, block of 128 keys) for 1, 2, 4 or 8 query heads per key-value head (sdpa_decode_split_p1.comp -DSPLIT_R=N), pass 2 per query head (sdpa_decode_split_p2.comp). Appended so earlier ids do not move.
  SdpaDecodeSplitP1R1BF16Hd128,
  SdpaDecodeSplitP1R2BF16Hd128,
  SdpaDecodeSplitP1R4BF16Hd128,
  SdpaDecodeSplitP1R8BF16Hd128,
  SdpaDecodeSplitP1VR1BF16Hd128,
  SdpaDecodeSplitP1VR2BF16Hd128,
  SdpaDecodeSplitP1VR4BF16Hd128,
  SdpaDecodeSplitP1VR8BF16Hd128,
  SdpaDecodeSplitP2BF16Hd128,
  SdpaDecodeSplitP1VBk64R4BF16Hd128,
  // SDPA_QROPE build of the 64-key value-phase pass 1 (same .comp, -DSDPA_QROPE=1): the Q RMS norm + rotation folded into the Q load.
  SdpaDecodeSplitP1VBk64R4BF16Hd128Qrope,
  SdpaDecodeSplitP2Bk64BF16Hd128,
  // Single-dispatch value-phase split-K with the pass-2 merge folded into the last block's workgroup (sdpa_decode_split_p1m.comp, head width 128).
  SdpaDecodeSplitP1MR4BF16Hd128,
  // Head width 256 of the split-K pair (sdpa_decode_split_p1.comp / sdpa_decode_split_p2.comp -DHD=256): the Qwen3.5 and Qwen3.8 full-attention layers. Plain pass 1 only.
  SdpaDecodeSplitP1R1BF16Hd256,
  SdpaDecodeSplitP1R2BF16Hd256,
  SdpaDecodeSplitP1R4BF16Hd256,
  SdpaDecodeSplitP1R8BF16Hd256,
  SdpaDecodeSplitP2BF16Hd256,
  // One-dispatch bf16 decode SDPA, head width 128, four query heads per key-value head (sdpa_decode_onedisp.comp): one 32-lane workgroup per query head, no shared memory, no scratch, one dispatch. Appended so earlier ids do not move.
  SdpaDecodeOnedispBF16Hd128,
  // bf16 builds of the scalar-FMA Q4 prefill pair (shaders/qmm_fma.comp
  // -DUSE_BF16=1) for drivers without the fp32 cooperative matrix.
  // Appended to keep profile kernel ids stable.
  QmmPrefillFmaBF16,
  QmmPrefillFmaPreciseBF16,
  // FastRope{,Freqs}{BF16,F16} built with only the half-split branch
  // (shaders/fast_rope.comp -DROPE_HALF_SPLIT_ONLY): decode RoPE, whose
  // cost on G16 follows code size. Appended to keep profile kernel ids
  // stable.
  FastRopeHalfSplitBF16,
  FastRopeHalfSplitF16,
  FastRopeFreqsHalfSplitF16,
  FastRopeFreqsHalfSplitBF16,
  // Decode column-geometry variants of the bf16 subgroup Q4 word and multi
  // kernels (MLX_OMARCHY_QMM_GEOM=<rows>x<slots>); appended to keep profile
  // kernel ids stable.
  QmmVecQ4WordSubgroupBF16R2S16,
  QmmVecQ4MultiSubgroupBF16R2S16,
  // Fused GDN decode conv + gated-delta step (gated_delta_decode_perrow_pf.comp -DGDN_CONV_FUSED, plain and
  // -DGDN_PF_WIDE): default order, equal head counts. Appended to keep profile kernel ids stable.
  GatedDeltaDecodeConvBF16Pf,
  GatedDeltaDecodeConvBF16PfWide,
  // The same with the rms_norm_gated epilogue folded in (-DGDN_NORM_FUSED).
  GatedDeltaDecodeConvNormBF16Pf,
  GatedDeltaDecodeConvNormBF16PfWide,
  // Fused gated-delta decode with bf16 recurrent state: every decode route
  // keeps its own variant (order, head indexing, prefetch shape) and swaps
  // to the -DSTATE_BF16 twin of the same route when the recurrent state is
  // bf16. Selection swaps the twin inside the existing route tree, so the
  // opt-outs and the native GQA key indexing keep working per route.
  GatedDeltaDecodeStateBF16,
  GatedDeltaDecodeGqaStateBF16,
  GatedDeltaDecodeComposedStateBF16,
  GatedDeltaDecodeUntiledStateBF16,
  GatedDeltaDecodeUntiledComposedStateBF16,
  GatedDeltaDecodePfStateBF16,
  GatedDeltaDecodePfWideStateBF16,
  GatedDeltaDecodePfComposedStateBF16,
  GatedDeltaDecodePfComposedGqaStateBF16,
  // Value-phase variant of the width-256 split-K pass 1, four query heads per key-value head (shaders/sdpa_decode_split_p1v.comp -DSPLIT_R=4
  // -DHD=256): the Qwen3.5 and Qwen3.8 full-attention layers. Appended to keep profile kernel ids stable.
  SdpaDecodeSplitP1VR4BF16Hd256,
  // 4-bit group-128 decode GEMV: the word-format fast path built with
  // QGROUP=128 (constant-shift unpack, scale/bias stride K/128). Appended to
  // keep profile kernel ids stable.
  QmmVecQ4WordSubgroupBF16G128,
  // Causal flash Q_CHUNK=8 twin (shaders/sdpa_prefill_flash_causal_coopmat.comp
  // -DQ_CHUNK=8): eight 8-wide Q panels stay live and are reused across the
  // four key-blocks of a tile. Appended to keep profile kernel ids stable.
  SdpaCausalFlashCoopmatBF16Qchunk8,
  // Env-gated KV_HEADS=2 twin of the Q_CHUNK=8 causal flash kernel (not a
  // default): two GQA query heads share each K/V tile. Appended to keep
  // profile kernel ids stable.
  SdpaCausalFlashCoopmatBF16Qchunk8Heads2,
  // Dequant:matmad ratio twins of the landed 32-row G4+LdsPad qmm
  // prefill route (STEP_K=32, TILE_ROWS=64, SG4, CHEAP_DEQ). Opt-in via
  // MLX_OMARCHY_QMM_COOPMAT_STEPK, MLX_OMARCHY_QMM_COOPMAT_ROWS,
  // MLX_OMARCHY_QMM_CHEAP_DEQ. Appended to keep profile kernel ids stable.
  QmmPrefillCoopmatBF16X32FullNLdsPadCheap,
  QmmPrefillCoopmatBF16X32FullNLdsPadK32,
  QmmPrefillCoopmatBF16X32FullNLdsPadK32Cheap,
  QmmPrefillCoopmatM64BF16X32FullNLdsPad,
  QmmPrefillCoopmatM64BF16X32FullNLdsPadCheap,
  QmmPrefillCoopmatM64BF16X32FullNLdsPadK32,
  QmmPrefillCoopmatM64BF16X32FullNLdsPadK32Cheap,
  QmmPrefillCoopmatSG4BF16X32FullNLdsPad,
  QmmPrefillCoopmatSG4BF16X32FullNLdsPadCheap,
  QmmPrefillCoopmatSG4BF16X32FullNLdsPadK32,
  QmmPrefillCoopmatSG4BF16X32FullNLdsPadK32Cheap,
  // Register-blocked f32 matmul (shaders/matmul_rb.comp -DUSE_F32=1): the MatmulRbF16 tile with f32 storage, same
  // arithmetic as MatmulF32 (one float accumulator, ascending k, zero padding to a multiple of 16), so the stored bits
  // equal it. dispatch_matmul takes it for f32 at matrix_m >= 32 without bias when the f32 direct and cooperative-matrix
  // routes are unavailable. Appended to keep profile kernel ids stable.
  MatmulRbF32,
  SdpaDecodeMaskedBF16Hd128,
  MatmulBf16Bm32,
  ElementwisePowerF32,
  ElementwisePowerF16,
  ElementwisePowerBF16,
  // G18G builds of the latency-bound float linalg kernels at 128 lanes
  // (M6X-08); the 256-lane kernels above stay the default elsewhere.
  // Appended to keep profile kernel ids stable.
  LinalgInverseF32G18,
  LinalgQrF32G18,
  LinalgEigF32G18,
  // 128-lane fused_chain variants (shaders/fused_chain.comp
  // -DLOCAL_SIZE_X=128): four subgroups instead of eight, the reference
  // layout the G18G shared-program fetch is checked against. Appended to
  // keep profile kernel ids stable.
  FusedChainF32L128,
  FusedChainF16L128,
  FusedChainBF16L128,
  QmmVecQ4MultiSubgroupBF16R2S16W2,
  // Depthwise 2-D conv (shaders/conv_dw2d.comp), bit-exact to conv.comp
  // on the depthwise shape: one thread per output element, taps in
  // ascending (kh, kw) order, padding handled by bounds guards.
  ConvDw2dF32,
  ConvDw2dF16,
  ConvDw2dBF16,
  QmmVecQ4MultiSubgroupBF16R2S16KCONT,
  // Fused decode QMM + ResidualAdd + Apple RMSNorm (shaders/qmm_vec.comp
  // -DQMM_VEC_RESNORM=1), plain (2x16, 10 bindings) and out-gate prologue
  // (2x8, 13 bindings). Appended to keep profile kernel ids stable.
  QmmVecQ4ResNormBF16,
  QmmVecQ4OutgateResNormBF16,
  // FUSE-3 fold 1 (sdpa_decode_split_p1.comp -DSPLIT_R=4 -DHD=256
  // -DSDPA_QROPE=1, with and without APPLE_REDUCTION): split pass 1
  // computes fast_rope_norm's norm + rotation of the raw query in its Q
  // load, bit-identical to the unfused rope_rms_norm + pass 1 pair.
  // Appended so earlier profile kernel ids do not move.
  SdpaDecodeSplitP1R4BF16Hd256Qrope,
  SdpaDecodeSplitP1R4BF16Hd256QropeApple,
  QmmVecQ4MultiSubgroupBF16R2S4W2,
  // Gather + affine dequantize in one dispatch (quantized-embedding
  // prologue fold); appended to keep profile kernel ids stable.
  GatherDequantF32,
  GatherDequantF16,
  GatherDequantBF16,
  // bf16-operand 8x16x16 build for Intel/ANV parts whose driver
  // advertises bf16 x bf16 -> f32 subgroup shapes but not the shipped
  // f32 8x8x8 route (shaders/qmm_intel_bf16.comp). Appended to keep
  // profile kernel ids stable.
  QmmPrefillIntelBF16,
  // 16-lane subgroup build of the fused multi-weight kcont column
  // (shaders/qmm_vec.comp, QMM_LANES=16; requiredSubgroupSize 16).
  // Appended to keep profile kernel ids stable.
  QmmVecQ4MultiSubgroupBF16R2S16KCONTS16,
  // Lean contiguous / scalar-broadcast binary add/mul/div/sub
  // (shaders/binary_simple.comp). Appended to keep profile kernel ids stable.
  BinarySimpleF32,
  BinarySimpleF16,
  BinarySimpleBF16,
  // Coalesced-W K=64 prefill coopmat builds (64-row SG4 and 128-row SG8,
  // ragged-M and FULL_M twins, subgroup-private zero-barrier drain,
  // bit-exact with shipped QmmPrefillCoopmatBF16X32FullNLdsPad). Appended
  // to keep profile kernel ids stable.
  QmmPrefillCoopmatSG4BF16X32FullNLdsPadK64,
  QmmPrefillCoopmatSG4BF16X32FullNLdsPadK64FullM,
  QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64,
  QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64FullM,
  // fp16-operand 16x16x16 build of the QMM prefill coopmat kernel for
  // devices whose coopmat list has no fp32 8x8x8 shape (NVIDIA advertises
  // only 16-wide f16/bf16 entries): bf16 x staged as fp16, the
  // dequantized B stored fp16, fp32 accumulator (shaders/qmm_coopmat.comp
  // -DCMAT16). Appended to keep profile kernel ids stable.
  QmmPrefillCoopmat16BF16,
  // Unified 2x8w2 decode QMV builds (2 rows/slot x 8 slots = 256 threads/WG,
  // 16 cols/WG, hoisted uvec2 loads, dedicated 1-pass interleaved SwiGLU,
  // 1-pass ResNorm/OutgateResNorm). Appended to keep profile kernel ids stable.
  QmmVecQ4WordSubgroupBF16R2S8W2,
  QmmVecQ4MultiSubgroupBF16R2S8W2,
  QmmVecQ4SwigluBF16R2S8W2,
  QmmVecQ4ResNormBF16R2S8W2,
  QmmVecQ4OutgateResNormBF16R2S8W2,
  // Fused GDN decode conv + gated-delta step for unequal key/value head
  // counts (gated_delta_decode_perrow_pf.comp -DGDN_CONV_FUSED
  // -DGDN_NATIVE_GQA_INDEX): the conv prologue reads q and k channels by
  // the key-head index, the delta body is unchanged. Appended to keep
  // profile kernel ids stable.
  GatedDeltaDecodeConvBF16PfGqa,
  GatedDeltaDecodeConvNormBF16PfGqa,
  // 16x16x16 dense direct builds (matmul_coopmat_direct.comp -DCMAT16):
  // same tile geometry as the 8x8x8 family, for drivers whose coopmat
  // list has no fp32 8x8x8 shape (NVIDIA, ANV, RADV). fp16 operands;
  // bf16 operands gated on OMARCHY_BF16_DIRECT. Dispatched with a
  // requiredSubgroupSize 32 pin on drivers whose native subgroup size
  // differs. Appended to keep profile kernel ids stable.
  MatmulDirectF16C16Nn,
  MatmulDirectF16C16Nt,
  MatmulDirectF16C16Tn,
  MatmulDirectF16C16Tt,
  MatmulDirectBF16C16Nn,
  MatmulDirectBF16C16Nt,
  MatmulDirectBF16C16Tn,
  MatmulDirectBF16C16Tt,
  QmmVecGreedyWordBF16,
  // Coalesced-K+V split-K decode SDPA pass 1 and matching pass 2 builds
  // (shaders/sdpa_decode_split_p1kv.comp, sdpa_decode_split_p2.comp).
  // Appended to keep profile kernel ids stable.
  SdpaDecodeSplitP1KVBk32R4BF16Hd128,
  SdpaDecodeSplitP1KVBk64R4BF16Hd128,
  SdpaDecodeSplitP1KVBk128R4BF16Hd128,
  SdpaDecodeSplitP2Bk32BF16Hd128,
  SdpaDecodeSplitP1KVBk32R4BF16Hd256,
  SdpaDecodeSplitP1KVBk64R4BF16Hd256,
  SdpaDecodeSplitP1KVBk128R4BF16Hd256,
  SdpaDecodeSplitP2Bk32BF16Hd256,
  SdpaDecodeSplitP2Bk64BF16Hd256,
  // bf16 twin of the two-tensor SliceUpdate merge (slice_update_pair.comp
  // -DUSE_BF16): verbatim 16-bit copy, so the variant only changes the
  // element type. Appended to keep profile kernel ids stable.
  SliceUpdatePairBF16,
  // Token4 column carrying the residual+norm epilogue (qmm_vec.comp
  // QMM_VEC_TOKENS+RESNORM): the last finishing workgroup norms every
  // live token row of the materialized sum. Appended to keep profile
  // kernel ids stable.
  QmmVecQ4MultiToken4ResNormSubgroupBF16,
  // QMM_VEC_TOKENS+ROPE_EPI): the last finishing workgroup norms and
  // rotates the Q/K member rows of the layer's two fused-norm ropes,
  // storing queries to a fresh buffer and keys through the slice
  // pair's KV window. Appended to keep profile kernel ids stable.
  QmmVecQ4MultiToken4RopeEpiSubgroupBF16,
  // Per-member twin of the rope epilogue above: the same tail on the
  // single-weight Rows8 column, one dispatch per group member.
  QmmVecQ4WordSubgroupRows8RopeEpiBF16,
  // Dense bf16 matmul on the Intel/ANV 8x16x16 bf16 x bf16 -> f32
  // subgroup shape (shaders/matmul_coopmat_xe16.comp), for devices
  // without the fp32 8x8x8 shape the staged coopmat routes require.
  // Appended to keep profile kernel ids stable.
  MatmulBF16CoopmatXe16,
  // bf16-operand 8x16x16 build of the QMM prefill coopmat16 kernel for
  // Intel/ANV, whose coopmat list carries no M16 entry
  // (shaders/qmm_coopmat16_xe.comp): staged x_s tile, so ragged
  // matrix_m is covered where QmmPrefillIntelBF16's m%16 gate is not.
  // Appended to keep profile kernel ids stable.
  QmmPrefillCoopmat16XeBF16,
  // Both rope_rms_norm calls of one layer in one dispatch (the
  // FastTrioRopePair idea for the norm-carrying bf16 form). One
  // workgroup per rotation row per side; see shaders/fast_rope_norm_pair.comp.
  // Appended to keep profile kernel ids stable.
  FastRopeNormPairBF16,
  FastRopeNormPairAppleBF16,
  // Single-dispatch online-softmax bf16 decode SDPA for head width 128 or 256
  // (32 or 16 subgroups per query-head workgroup, coalesced uvec2/uvec4 K+V
  // loads, zero scratch/atomics). Appended to keep profile kernel ids stable.
  SdpaDecodeOnlineSg32BF16Hd128,
  SdpaDecodeOnlineRopeSg32BF16Hd128,
  SdpaDecodeOnlineSg32BF16Hd256,
  SdpaDecodeIndexedSg32BF16Hd256,
  SdpaDecodeOnlineSg16BF16Hd256,
  // Fused residual Add + RMSNorm, Apple-tree reduction (M2D-2): one
  // dispatch replaces BinaryVecBF16(Add) -> FastRmsNormAppleBF16 for
  // same-shape bf16 residual edges. Bit-exact by construction (the add
  // rounds h with the shared RNE helper and the reduction consumes the
  // rounded values). Appended to keep profile kernel ids stable.
  FastAddRmsNormAppleBF16,
  // M2D-3: 128-thread fused rope+norm variants for D <= 128 rows (the 256
  // -thread build wastes half its threads there). Appended to keep profile
  // kernel ids stable. Bit-exact to the 256-thread builds at these shapes:
  // the dropped threads 128..255 load 0.0 and contribute exact +0.0 to the
  // reduction, and the 256-thread tree's stride-128 step is therefore
  // (+0.0)-neutral on every element the 128-thread build computes.
  FastRopeNormBF16W128,
  FastRopeNormAppleBF16W128,
  // Fused SDPA output-gate epilogue (out * sigmoid(gate) with direct strided
  // gate read from q_proj split output), deleting CopyGeneral + Sigmoid +
  // Multiply dispatches and 2 CDM barriers per full-attention layer.
  // Bit-identical to the unfused sequence. Appended to keep profile ids stable.
  SdpaDecodeOnlineOutgateSg32BF16Hd128,
  SdpaDecodeOnlineOutgateSg32BF16Hd256,
  SdpaDecodeOnlineOutgateSg16BF16Hd256,
  SdpaDecodeSplitP2OutgateBF16Hd128,
  SdpaDecodeSplitP2OutgateBF16Hd256,
  SdpaDecodeSplitP2OutgateBk32BF16Hd256,
  SdpaDecodeSplitP2OutgateBk64BF16Hd256,
  // Single-dispatch fused Q/K RMSNorm+RoPE+KV-cache-write+online-softmax+
  // optional output-gate decode SDPA for HD=128 (outgate) and HD=256 (plain
  // and outgate, full or partial rotary width). Appended to keep profile ids
  // stable.
  SdpaDecodeOnlineRopeOutgateSg32BF16Hd128,
  SdpaDecodeOnlineRopeSg32BF16Hd256,
  SdpaDecodeOnlineRopeOutgateSg32BF16Hd256,
  // Coalesced-state fused GDN decode conv + gated-delta + gated-RMSNorm
  // (Dk == Dv == 128, f32 state, bf16 qkv/gates/out; 1024 threads, 32 SGs).
  // Appended to keep profile kernel ids stable.
  GatedDeltaDecodeConvNormBF16Sg32,
  // Coalesced-state standalone GDN decode (Dk == Dv == 128, f32 state, bf16
  // q/k/v/out, bf16 or f32 A_log, native GQA; 1024 threads, 32 SGs).
  GatedDeltaDecodeBF16Sg32,
  // Low-register dedicated SwiGLU (ROWS_PER_SLOT=1, SLOTS=8, W2; 2 live rows/SG
  // across gate+up) and 512-thread coalesced uvec4 ResNorm (ROWS=2, SLOTS=16, W2).
  // Appended to keep profile kernel ids stable.
  QmmVecQ4SwigluBF16R1S8W2,
  QmmVecQ4ResNormVec4BF16R2S16W2,
  // bf16-operand 16x16x16 build for parts whose driver advertises only
  // the WMMA-shaped bf16 x bf16 -> f32 subgroup shape (RADV RDNA3+;
  // shaders/qmm_coopmat16_bf16.comp). Distinct from QmmPrefillCoopmat16BF16,
  // the fp16-operand CMAT16 build. Appended to keep profile kernel ids
  // stable.
  QmmPrefillCoopmatBF16x16,
  // Single-dispatch split-K Q/K RMSNorm + RoPE + K-cache write + online-softmax
  // SDPA + outgate (HD=256, 32 subgroups, runtime split_k in out_strides[3]).
  // Appended to keep profile kernel ids stable.
  SdpaDecodeOnlineRopeOutgateSg32BF16Hd256Split,
  // 1024-thread (32 subgroups, 64 cols/WG) coalesced uvec4 ResNormVec4.
  QmmVecQ4ResNormVec4BF16R2S32W2,
  // 1024-thread (32 subgroups, 64 cols/WG) Q4 word subgroup decode GEMV for
  // large-vocabulary lm_head (Appended to keep profile kernel ids stable).
  QmmVecQ4WordSubgroupBF16R2S32W2,
  // bf16-operand 16x16x16 causal flash prefill for parts whose driver
  // advertises only the WMMA-shaped bf16 x bf16 -> f32 subgroup shape
  // (RADV RDNA3+; shaders/sdpa_prefill_flash_causal_coopmat16.comp),
  // one 64-lane subgroup per workgroup. Appended to keep profile kernel
  // ids stable.
  SdpaCausalFlashCoopmat16BF16,
  // 128-thread (4 subgroups) Q4 word subgroup GEMV (8 cols/WG) and dedicated
  // SwiGLU (4 cols/WG) for G14C occupancy headroom (Appended to keep profile
  // kernel ids stable).
  QmmVecQ4WordSubgroupBF16R2S4W2,
  QmmVecQ4SwigluBF16R1S4W2,
  // Cooperative 128-bit uvec4 coherent-L2 -> shmem load + packed 32-bit
  // output store in the last-WG R2S8W2 ResNorm epilogue (zero extra QMV regs,
  // bit-identical to QmmVecQ4ResNormBF16R2S8W2). Appended to keep profile ids
  // stable.
  QmmVecQ4ResNormBF16R2S8W2Vec,
  // Fast-tile-only CFG variants of R2S8W2 Q4 decode kernels (K % 512 == 0,
  // N % 8 == 0, even w_base; trims unreachable slow-path fallback loops to
  // reduce SPIR-V CFG size and AGX register pressure, bit-identical).
  // Appended to keep profile kernel ids stable.
  QmmVecQ4WordSubgroupBF16R2S8W2Fast,
  QmmVecQ4MultiSubgroupBF16R2S8W2Fast,
  QmmVecQ4SwigluBF16R2S8W2Fast,
  QmmVecQ4ResNormBF16R2S8W2VecFast,
  // Upfront 8-load 256-thread Multi GEMV for G14C (preserves 2-wait load
  // coalescing while leaving G13C on low-reg QmmVecQ4MultiSubgroupBF16R2S8W2).
  // Appended to keep profile kernel ids stable.
  QmmVecQ4MultiSubgroupBF16R2S8W2Upfront,
  // G13C-gated HD=128 SdpaOnlineRope (parallel Phase-A RoPE trig + 2-barrier
  // subgroupShuffleDown K pack + preloaded epilogue). Appended to keep profile
  // kernel ids stable.
  SdpaDecodeOnlineRopeSg32BF16Hd128G13C,
  SdpaDecodeOnlineRopeOutgateSg32BF16Hd128G13C,
  // G14C-gated fast Sg32 coalesced GDN conv+delta+norm: subgroupAdd reductions,
  // 4x vec4 s_in burst hoisted after barrier 1, and straight-line 4-row Phase-2
  // epilogue (MLX_OMARCHY_GDN_SG32_FAST=0/1). Appended to keep profile kernel
  // ids stable.
  GatedDeltaDecodeConvNormBF16Sg32Fast,
  // Coalesced-state fused GDN decode conv + gated-delta + gated-RMSNorm with
  // folded in_proj_a/b Q4/g64 projections executed concurrently on idle
  // subgroups 12 and 13 during Phase 1 (18 bindings, zero extra barriers).
  // Appended to keep profile kernel ids stable.
  GatedDeltaDecodeConvNormBaBF16Sg32,
  // G14C-gated fast-tile-only upfront Q4 decode variants (K % 512 == 0,
  // N % 8 == 0, even w_base; ResNormVec4 also requires row_length in {2048,4096},
  // norm_w_size != 1, and 8-element-aligned norm_w offset). Trims unreachable
  // slow-path loops and uses uniform sb_delta (0-ULP bit-identical). Appended
  // to keep profile kernel ids stable.
  QmmVecQ4WordSubgroupBF16R2S4W2Fast,
  QmmVecQ4WordSubgroupBF16R2S32W2Fast,
  QmmVecQ4MultiSubgroupBF16R2S8W2UpfrontFast,
  QmmVecQ4SwigluBF16R1S4W2Fast,
  QmmVecQ4ResNormVec4BF16R2S32W2Fast,
  // G14C-gated 512-thread upfront fast-tile-only Multi GEMV (32 cols/WG,
  // halves QKV preamble launches on Apple M2 Max; 0-ULP bit-identical).
  // Appended to keep profile kernel ids stable.
  QmmVecQ4MultiSubgroupBF16R2S16W2UpfrontFast,
  // G14C-gated 3-member plain+KV trimmed Multi GEMV (16 bindings: x + 3x5),
  // non-split HD=256 SdpaOnlineRope fast path, and fused GatherDequant+RMSNorm
  // prologue. Appended to keep profile kernel ids stable.
  QmmVecQ4MultiSubgroupBF16R2S16W2UpfrontFast3M,
  SdpaDecodeOnlineRopeSg32BF16Hd256Fast,
  SdpaDecodeOnlineRopeOutgateSg32BF16Hd256Fast,
  GatherDequantNormBF16,
  // G14C-gated compile-time ResNormVec4 D2048/D4096 specializations and
  // batch==1 Word/lm_head variants. Appended to keep profile kernel ids stable.
  QmmVecQ4ResNormVec4BF16R2S32W2FastD2048,
  QmmVecQ4ResNormVec4BF16R2S32W2FastD4096,
  QmmVecQ4WordSubgroupBF16R2S4W2FastB1,
  QmmVecQ4WordSubgroupBF16R2S32W2FastB1,
  // Fast-tile-only SwiGLU R1S8W2 (256 threads, 8 cols/WG) and upfront
  // fast-tile-only ResNormVec4 R2S16W2 (512 threads, 32 cols/WG, epilogue
  // norm_weight_v4 hoist + Pack32 + dead QMM output elision; 0-ULP
  // bit-identical). Appended to keep profile kernel ids stable.
  QmmVecQ4SwigluBF16R1S8W2Fast,
  QmmVecQ4ResNormVec4BF16R2S16W2Fast,
  // G13C-gated 3-weight fast-tile-only FIFO-upfront Multi GEMV (drops dead
  // which==3 loop/store when members.size() <= 3 and orders wv -> xa,xb -> s,b
  // before quads; 0-ULP bit-identical). Appended to keep profile kernel ids stable.
  QmmVecQ4MultiSubgroupBF16R2S8W2Fast3w,
  // Compile-time ResNormVec4 R2S16W2 D2048/D4096 specializations and 16-binding
  // 3-member plain+KV trimmed Multi R2S8W2UpfrontFast (0-ULP bit-identical).
  // Appended to keep profile kernel ids stable.
  QmmVecQ4ResNormVec4BF16R2S16W2FastD2048,
  QmmVecQ4ResNormVec4BF16R2S16W2FastD4096,
  QmmVecQ4MultiSubgroupBF16R2S8W2UpfrontFast3M,
  // G13C-gated HD=128 SdpaOnlineRope with 4-key K-first branchless blocked
  // online softmax (dispatched for k_len >= 1024; k_len < 1024 uses the 2-key
  // blocked path in SdpaDecodeOnlineRopeSg32BF16Hd128G13C). Appended to keep
  // profile kernel ids stable.
  SdpaDecodeOnlineRopeSg32BF16Hd128G13CB4,
  // G13C-gated D=4096 ResNormVec4 R2S32W2 fast-only mid-loop scale/bias
  // specialization (64 WGs = 2 full waves on 32 cores; 0-ULP bit-identical).
  // Appended to keep profile kernel ids stable.
  QmmVecQ4ResNormVec4BF16R2S32W2FastD4096Midsb,
  QmmVecQ4SwigluBF16R2S16W2Fast,
  QmmVecQ4WordSubgroupBF16R2S16W2FastMidsbB1,
  // Appended to keep profile kernel ids stable: G13C D=2560 ResNormVec R2S10W2Fast
  // (320 threads / 10 subgroups / 20 cols/WG = 128 WGs, exact 1-uvec4/thread epilogue).
  QmmVecQ4ResNormBF16R2S10W2VecFast,
  // Appended to keep profile kernel ids stable: G13C 1024-thread 3-member plain Multi GEMV.
  QmmVecQ4MultiSubgroupBF16R2S32W2UpfrontFast3M,
  QmmVecQ4MultiSubgroupBF16R2S15W2UpfrontFast4M,
  QmmVecQ4SwigluBF16R2S19W2Fast,
  // Appended to keep profile kernel ids stable: G14C D=2560 upfront 8-load
  // ResNormVec R2S20W2Fast (640 threads / 20 subgroups / 40 cols/WG = 64 WGs,
  // exact 1-uvec4/thread epilogue on lanes 0..319).
  QmmVecQ4ResNormBF16R2S20W2VecUpFast,
  // Paired bf16 RMSNorm for row_length <= 128: lanes 0-127 normalize
  // one row of tensor A, lanes 128-255 the same row of tensor B, in one
  // dispatch bit-identical to two FastRmsNormBF16 calls (the solo
  // kernel's stride-128 shared-tree step only ever adds the other
  // half's zeros). Planner pairs two same-shape same-eps RMSNorm nodes;
  // the GDN per-head q/k norms ([1,16,128]) are the driver.
  FastRmsNormPair128BF16,
  // Appended to keep profile kernel ids stable: 128-lane variant of
  // FastRmsNormAppleBF16 (NORM_WG=128), env-selected for the WG screen.
  FastRmsNormAppleBF16WG128,
  // Appended to keep profile kernel ids stable: G14C 34-WG/wave-packed QMM
  // decode builds (68 WGs D=2560 ResNormVec R2S19, 101 WGs 3M Multi R2S31,
  // and 67 WGs D=4096 ResNormVec4 R2S31 with 512-thread epilogue).
  QmmVecQ4ResNormBF16R2S19W2VecUpFast,
  QmmVecQ4MultiSubgroupBF16R2S31W2UpfrontFast3M,
  QmmVecQ4ResNormVec4BF16R2S31W2FastD4096T512,
  // Appended to keep profile kernel ids stable: ragged-M shift-back twins of
  // the SG4/SG8 K64 FullM prefill builds (matrix_m >= rows, M % rows != 0).
  QmmPrefillCoopmatSG4BF16X32FullNLdsPadK64ShiftM,
  QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64ShiftM,
  // Appended to keep profile kernel ids stable: hoisted partial-tail twins
  // of SdpaCausalFlashCoopmatBF16 for ragged k_len % 8 != 0.
  SdpaCausalFlashCoopmatBF16Tail,
  SdpaCausalFlashCoopmatBF16Qchunk8Tail,
  SdpaCausalFlashCoopmatBF16Qchunk8Heads2Tail,
  // M2D-3: 64-thread two-elements-per-thread rope+norm pair build for
  // D <= 128 rows (the decode 4B shape). Word-granular IO drops the scalar
  // half-word selects, the tree starts at stride 64 with the same
  // association, and a shared per-position cos/sin table replaces the
  // per-head recompute. Appended to keep profile kernel ids stable.
  FastRopeNormPairBF16W64,
  // CMAT16 staging variants (DEC-20) of QmmPrefillCoopmat16BF16:
  // STEP_K=32/64 dequant staging (K32/K64 on the 32-row tile) and the
  // 64-row SG4 / 128-row SG8 workgroup tiles (shaders/qmm_coopmat.comp
  // -DCMAT16 -DSTEP_K_VAL/-DTILE_ROWS -DSG4/-DSG8). Same per-output
  // ascending-k f32 chain as the shipped kernel; primitives.cpp makes
  // the 128-row SG8 STEP_K=32 tile the route default, falling back to
  // the shipped kernel where the device cannot back it. Appended to
  // keep profile kernel ids stable.
  QmmPrefillCoopmat16BF16K32,
  QmmPrefillCoopmat16BF16K64,
  QmmPrefillCoopmat16BF16M64,
  QmmPrefillCoopmat16BF16M64K32,
  QmmPrefillCoopmat16BF16M64K64,
  QmmPrefillCoopmat16BF16M128,
  QmmPrefillCoopmat16BF16M128K32,
  QmmPrefillCoopmat16BF16M128K64,
  QmmPrefillCoopmat16BF16M128K32N64,
  // Coherent-KV reads twins of the online-rope decode kernels
  // (-DSDPA_COHERENT_KV): the ValueCache binding compiles
  // `coherent readonly`, healing the G13G writeonly-store -> readonly-load
  // edge that corrupts sequential decode (omarchy-mlx#1365). Selected only
  // on the affected part; the qualifier costs decode on G14C. Appended to
  // keep profile kernel ids stable.
  SdpaDecodeOnlineRopeSg32BF16Hd128Coh,
  SdpaDecodeOnlineRopeSg32BF16Hd256Coh,
  SdpaDecodeOnlineRopeOutgateSg32BF16Hd128Coh,
  SdpaDecodeOnlineRopeOutgateSg32BF16Hd256Coh,
  SdpaDecodeOnlineRopeOutgateSg32BF16Hd256SplitCoh,
  // Appended to keep profile kernel ids stable: G13C HD=128 SdpaOnlineRope
  // generic N-key blocked online softmax builds (6-key and 8-key K-first
  // variants; 8-key is the G13C default at 1024+ keys, others reachable via
  // MLX_OMARCHY_SDPA_G13C_BLK).
  SdpaDecodeOnlineRopeSg32BF16Hd128G13CB6,
  SdpaDecodeOnlineRopeSg32BF16Hd128G13CB8,
  // Appended to keep profile kernel ids stable: DEC-04 screen kernels,
  // 256-thread single-row 8-col word QMV (R1S8W2) and its fast-only /
  // batch-1 variants. Reachable only via MLX_OMARCHY_QMM_GEOM=1x8w2.
  QmmVecQ4WordSubgroupBF16R1S8W2,
  QmmVecQ4WordSubgroupBF16R1S8W2Fast,
  QmmVecQ4WordSubgroupBF16R1S8W2FastB1,
  // nvfp4 subgroup gather decode with the per-expert output global scale
  // (gather_qmm_sub.comp -DFP_MODE -DUSE_OUT_GLOBAL_SCALE): the mxfp4
  // subgroup route's HGS twin. Appended so earlier ids do not move.
  GatherQmmNbSubFpHgsF32,
  GatherQmmNbSubFpHgsF16,
  GatherQmmNbSubFpHgsBF16,
  // Direct word-per-lane multi-row FP gather decode (gather_qmm_fp_word.comp):
  // nvfp4 (with or without out_global_scale), mxfp4, and mxfp8 with scales and
  // indices bound in place (zero staging copy). Appended so earlier ids stay stable.
  GatherQmmFpWordF32,
  GatherQmmFpWordF16,
  GatherQmmFpWordBF16,
  // Single-dispatch online-softmax bf16 decode SDPA (HD=128, SUBGROUPS=32)
  // with optional additive bf16 mask and/or attention sinks
  // (sdpa_decode_online.comp -DSDPA_MASK_SINKS=1). Appended so earlier ids stay stable.
  SdpaDecodeOnlineMaskSinksSg32BF16Hd128,
  // Single-dispatch fused float32 depth attention (BlockAttentionResidual /
  // MessageInput): blocks (K, N, D), partial (N, D), queries (Q, D) -> (N, Q, D).
  DepthAttentionF32,
  InklingShortConvBF16,
  InklingMessageGatePreBF16,
  InklingMessageGatePostF32,
  InklingL2ClipBF16,
  InklingGatedMulBF16,
  InklingSwigluInterleavedBF16,
  InklingMoeRouterF32,
  InklingMoeCombineBF16,
  InklingRelMaskBF16,
  InklingDynShortConvBF16,
  InklingRmsNormCastBF16,
  InklingMessageGatePostNormBF16,
  InklingQkvrNormBF16,
  InklingPostAttnConvNormBF16,
  InklingPostMlpConvResBF16,
  InklingL2ClipSg32BF16,
  InklingMoeRouterSg32F32,
  InklingMessageGatePostSg32F32,
  InklingMessageGatePostNormSg32BF16,
  InklingPostAttnConvNormSg32BF16,
  InklingPostMlpConvResSg32BF16,
  DepthAttentionNormBF16,
  DepthAttentionNormSg32BF16,
  InklingRelLogitsMaskBF16,
  InklingMessageGatePreDownBF16,
  InklingMoeRouterScoresSg32F32,
  InklingMoeRouterTopKF32,
  ReduceRowChunkF32,
  ReduceRowChunkF16,
  ReduceRowChunkBF16,
  ReduceRowCombineF32,
  ReduceRowCombineF16,
  ReduceRowCombineBF16,
  DepthAttentionSg32F32,
  InklingRmsNormCastSg32BF16,
  GatherQmmTileFpF16,
  GatherQmmTileFpBF16,
  InklingMoeRouterTopKSg32F32,
  // W8A8 prefill-only shadow quant kernels: runtime activation quantizer,
  // zero-staging direct-int8 f32 coopmat matmul, and expert-grouped MoE
  // gather_int8_matmul (f32 coopmat + portable int32 tile fallback).
  QuantizeInt8ActF32Op,
  QuantizeInt8ActF16Op,
  QuantizeInt8ActBF16Op,
  Int8MatmulF32CoopDirectOp,
  GatherInt8MatmulF32CoopOp,
  GatherInt8MatmulTileOp,
  // Native 16x16x16 SINT8xSINT8->SINT32 cooperative-matrix routes
  // (Apple M5 G17C NAX AGX3_MN_iGeMM16x16x16).
  Int8MatmulS8Coop16Op,
  GatherInt8MatmulS8Coop16Op,
  // Direct 16x16x16 bf16 cooperative-matrix tiled sorted-expert FP prefill
  // (shaders/gather_qmm_tile_fp_coopmat16_bf16.comp, four 32-lane subgroups,
  // 64x64x32 tile). Gated on OMARCHY_BF16_DIRECT and G17C by default.
  GatherQmmTileFpCoopmat16BF16,
  // Single-dispatch online-softmax affine-q8 KV decode SDPA (HD=128, SUBGROUPS=32,
  // group_size 64) with optional additive bf16 mask and/or attention sinks
  // (sdpa_decode_online_q8.comp). Appended so earlier ids stay stable.
  SdpaDecodeOnlineQ8MaskSinksSg32BF16Hd128,
  // Fused single-pass online block-Hadamard (RHT) + symmetric-int8 activation
  // quantization (shaders/quantize_int8_act_rht.comp). Appended before Count
  // so all earlier ComputeKernel ids stay stable.
  QuantizeInt8ActRhtF32Op,
  QuantizeInt8ActRhtF16Op,
  QuantizeInt8ActRhtBF16Op,
  // Dedicated 1-word batch-shared bf16 decode GEMV builds (K % 512 != 0 ||
  // N % 8 != 0). Appended to keep profile kernel ids stable.
  QmmVecQ4WordSubgroupBatch4W1BF16,
  QmmVecQ4WordSubgroupBatch8W1BF16,
  // Dedicated 4-bit (nvfp4/mxfp4) bf16 word-per-lane FP gather decode with
  // 3 KiB shared FP4/scale LUTs and bit-exact 2^-14-scaled float32 FMA order
  // (shaders/gather_qmm_fp4_word.comp). Appended to keep profile ids stable.
  GatherQmmFp4WordBF16,
  // Fused single-pass 16x16x16 bf16 cooperative-matrix dense FP prefill
  // (shaders/qmm_prefill_fp_coopmat16_nax_bf16.comp, nvfp4/mxfp4/mxfp8,
  // four 32-lane subgroups, 64x64x32 tile). Appended before Count so earlier
  // ComputeKernel ids stay stable.
  QmmPrefillFpCoopmat16NaxBF16,
  // Wide 256-thread (8-subgroup, 32 rows/WG) dense bf16 M=1 GEMV for large-N /
  // lm_head projections (0-ULP bit-identical to MatmulVecBF16).
  MatmulVecWideBF16,
  // Direct 16x16x16 bf16 cooperative-matrix sorted-expert dense GatherMM
  // (shaders/gather_mm_tile_coopmat16_bf16.comp, four 32-lane subgroups,
  // 64x64x32 tile, both B layouts + ragged N/K). Appended before Count so
  // earlier ComputeKernel ids stay stable.
  GatherMmTileCoopmat16BF16,
  // Native-32 16x16x16 bf16 cooperative-matrix causal flash attention prefill
  // (shaders/sdpa_prefill_flash_causal_coopmat16_nax.comp, head_dim=128,
  // ragged q_len/k_len, 9 KiB shmem). Appended before Count so earlier
  // ComputeKernel ids stay stable.
  SdpaCausalFlashCoopmat16NaxBF16,
  // Wide 8-bit M=1 word decode GEMV variants for large-N / lm_head decode:
  // 256-thread uvec2 group-128 word GEMV and 512-thread (16-subgroup,
  // 32 cols/WG) uvec2 group-64/32 word GEMVs (0-ULP bit-identical to baseline).
  QmmVecWordSubgroupBF16Q8G128,
  QmmVecWordSubgroupBF16Q8G64R2S16W2,
  QmmVecWordSubgroupBF16Q8G32R2S16W2,
  // Native-32 16x16x16 bf16 cooperative-matrix chunked GDN prefill (C=16,
  // shaders/gated_delta_prefill_coopmat16_nax.comp, Dk=Dv=128, 12.4 KiB shmem,
  // hi+lo bf16 split with exact float32 Tinv). Appended before Count so earlier
  // ComputeKernel ids stay stable.
  GatedDeltaPrefillCoopmat16NaxBF16,
  // Inkling-2 prefill attention with in-kernel relative-position bias,
  // per-row sinks, sliding window and first visible key on the 16x16x16
  // bf16 cooperative matrix (shaders/inkling_rel_attention_prefill_coopmat16.comp,
  // four 32-lane subgroups share one GQA group's K/V tiles). Appended before Count.
  InklingRelAttentionPrefillCoopmat16BF16,
  // Wide 256-lane (R2S8, 16 cols/WG) exact-row batch-5..8 bf16 decode GEMV
  // builds (2W for K % 512 == 0 && N % 8 == 0, 1W otherwise). Appended to
  // keep profile kernel ids stable.
  QmmVecQ4WordSubgroupBatch5R2S8BF16,
  QmmVecQ4WordSubgroupBatch5R2S8W1BF16,
  QmmVecQ4WordSubgroupBatch6R2S8BF16,
  QmmVecQ4WordSubgroupBatch6R2S8W1BF16,
  QmmVecQ4WordSubgroupBatch7R2S8BF16,
  QmmVecQ4WordSubgroupBatch7R2S8W1BF16,
  QmmVecQ4WordSubgroupBatch8R2S8BF16,
  QmmVecQ4WordSubgroupBatch8R2S8W1BF16,
  // Dense float16 16x16x16 cooperative-matrix GEMM (four 32-lane subgroups,
  // 64x64x32 tile, 12 KiB shmem, NN/NT/TN/TT, arbitrary alpha & ragged M/N/K,
  // shaders/matmul_coopmat16_nax_f16.comp). Appended before Count so earlier
  // ComputeKernel ids stay stable.
  MatmulF16Coopmat16Nax,
  // Fused single-pass 16x16x16 bf16 cooperative-matrix dense affine prefill
  // (shaders/qmm_prefill_coopmat16_nax_bf16.comp, q4/q8 group 32/64/128,
  // four 32-lane subgroups, 64x64x32 tile). Appended before Count so earlier
  // ComputeKernel ids stay stable.
  QmmPrefillCoopmat16NaxBF16,
  // Workgroup-per-row suffix scan for long rows
  // (shaders/scan_suffix_rows.comp, 256 lanes, tile-per-lane two-pass with a
  // shared Hillis-Steele prefix; float32 accumulation for every float dtype).
  // Appended before Count so earlier ComputeKernel ids stay stable.
  ScanRowsF32,
  ScanRowsF16,
  ScanRowsBF16,
  // Direct 16x16x16 bf16 cooperative-matrix tiled sorted-expert affine prefill
  // (shaders/gather_qmm_tile_affine_coopmat16_bf16.comp): native 5-bit bit-stream
  // decode inside the NAX tile load. Appended before Count so earlier ids stay stable.
  GatherQmmTileAffineCoopmat16BF16,
  // Workgroup-per-token Inkling-2 MessageGate pre-norm + down_proj
  // (shaders/inkling_message_gate_pre_down_token.comp, one norm reduction
  // per token, shared-staged bf16 normed vector, four lanes per output
  // row). Appended before Count so earlier ComputeKernel ids stay stable.
  InklingMessageGatePreDownTokenBF16,
  // 64-token tile Inkling-2 MessageGate pre-norm + down_proj
  // (shaders/inkling_message_gate_pre_down_tile.comp, 4-lane norm groups,
  // 64x64 K-chunked bf16 GEMM, weights streamed once per workgroup).
  // Appended before Count so earlier ComputeKernel ids stay stable.
  InklingMessageGatePreDownTileBF16,
  // Workgroup-per-token-pair Inkling-2 MessageGate pre-norm + down_proj
  // (shaders/inkling_message_gate_pre_down_pair.comp, two 128-lane norm
  // groups, both normed vectors staged in shared, one down_w stream for
  // two accumulator chains). Requires R <= 64 and D <= 2304.
  // Appended before Count so earlier ComputeKernel ids stay stable.
  InklingMessageGatePreDownPairBF16,
  // (shaders/partition_smallk_arg.comp) - the same radix select emitting
  // the full index permutation (the mx.argpartition route with a negative
  // kth): the router's 256-expert gate row lands here instead of the
  // multi-dispatch sort. Appended before Count so earlier ComputeKernel
  // ids stay stable.
  PartitionSmallKArgF32,
  PartitionSmallKArgF16,
  PartitionSmallKArgBF16,
  // mxfp4 word-decode gemv (shaders/qmm_vec.comp with -DFP_MODE=1
  // -DUSE_SUBGROUP=1 -DQMM_VEC_FP_WORD=1): a pair of weight words
  // (sixteen e2m1 nibbles) per lane step, one e8m0 scale byte per pair.
  // Transposed fp4 group-32 layouts only; per-element products are
  // bit-identical to the scalar fp path. Appended before Count so
  // earlier ComputeKernel ids stay stable.
  QmmVecFp4WordSubgroupF32,
  QmmVecFp4WordSubgroupF16,
  QmmVecFp4WordSubgroupBF16,
  // Affine 2/3-bit word-decode gemv columns (shaders/qmm_vec.comp with
  // -DUSE_SUBGROUP=1 -DQMM_VEC_Q2_WORD=1 / -DQMM_VEC_Q3_WORD=1): two
  // (q2) or three (q3) weight words per 32-element lane step, decoded
  // as eight-element octs in native qmv_impl shape with the
  // fma(scale, dot, sum * bias) block epilogue. Transposed group
  // 32/64/128 layouts. Appended before Count for stable profile ids.
  QmmVecQ2WordSubgroupF32,
  QmmVecQ2WordSubgroupF16,
  QmmVecQ2WordSubgroupBF16,
  QmmVecQ3WordSubgroupF32,
  QmmVecQ3WordSubgroupF16,
  QmmVecQ3WordSubgroupBF16,
  // Word-per-lane gathered affine decode for 3- and 5-bit bit-stream codes
  // (shaders/gather_qmm_word.comp -DSTREAM_BITS, 32-code chunks per lane), bf16 and f16.
  // Appended before Count so earlier ComputeKernel ids stay stable.
  GatherQmmWordQ3BF16,
  GatherQmmWordQ3F16,
  GatherQmmWordQ5BF16,
  GatherQmmWordQ5F16,
  // Channel-parallel split variants of the Inkling-2 conv+residual kernels plus
  // the shared normalize-apply pass
  // (shaders/inkling_post_attn_conv_norm.comp, inkling_post_mlp_conv_res.comp
  // with -DUSE_SPLIT=1; inkling_norm_apply_f32.comp). Appended before Count so
  // earlier ComputeKernel ids stay stable.
  InklingPostAttnConvNormSplitSg32BF16,
  InklingPostMlpConvResSplitSg32BF16,
  InklingNormApplyF32,
  // Decode split variants of the Inkling-2 depth-attention kernels: an
  // m-parallel scores pass plus a D-parallel mix pass
  // (shaders/depth_attention.comp with -DINKLING_SPLIT_SCORES=1 or
  // -DINKLING_SPLIT_MIX=1; depth_attention_norm.comp with -DUSE_SPLIT=1), and
  // the weighted normalize-apply pass
  // (shaders/depth_attention_norm_apply.comp). Appended before Count so
  // earlier ComputeKernel ids stay stable.
  DepthAttentionScoresSg32F32,
  DepthAttentionMixF32,
  DepthAttentionNormMixF32,
  DepthAttentionNormApplySg32BF16,
  // Small-M float32 matmul with the K sum spread over a 32-lane subgroup,
  // one output per subgroup (shaders/matmul_splitk_f32.comp). Appended
  // before Count so earlier ComputeKernel ids stay stable.
  MatmulSplitKF32,
  // Native-32 16x16x16 bf16 cooperative-matrix general (causal + bidirectional
  // / cross-attention) flash attention prefill
  // (shaders/sdpa_prefill_flash_coopmat16_nax_bf16.comp, hd=64 7 KiB shmem and
  // hd=128 bidirectional/cross-attn 9 KiB shmem, ragged q_len/k_len). Appended
  // before Count so earlier ComputeKernel ids stay stable.
  SdpaFlashCoopmat16NaxBF16Hd64,
  SdpaFlashBidirCoopmat16NaxBF16Hd128,
  // Native-32 16x16x16 float16 cooperative-matrix flash attention prefill
  // (shaders/sdpa_prefill_flash_coopmat16_nax_f16.comp, head_dim=64 and 128,
  // causal + non-causal/bidirectional/cross-attention, 6/8 KiB shmem).
  // Appended before Count so earlier ComputeKernel ids stay stable.
  SdpaFlashCoopmat16NaxF16Hd64,
  SdpaFlashCoopmat16NaxF16Hd128,
  // Fused single-pass 16x16x16 float16 cooperative-matrix dense FP quantized
  // prefill (nvfp4/mxfp4/mxfp8, shaders/qmm_prefill_fp_coopmat16_nax_f16.comp,
  // 12 KiB shmem, float32 e8m0 post-scale). Appended before Count so earlier
  // ComputeKernel ids stay stable.
  QmmPrefillFpCoopmat16NaxF16,
  // Direct-bound 16x16x16 float16 cooperative-matrix tiled sorted-expert dense
  // GatherMM (shaders/gather_mm_tile_coopmat16_f16.comp, 12.5 KiB shmem, both
  // B[E,K,N] and transposed B[E,N,K]). Appended before Count so earlier
  // ComputeKernel ids stay stable.
  GatherMmTileCoopmat16F16,
  // Dense 16x16x16 bf16 cooperative-matrix GEMM
  // (shaders/matmul_coopmat16_nax_bf16.comp, four 32-lane subgroups, 64x64x32
  // tile, all four orientations + arbitrary alpha + ragged M/N/K). Appended
  // before Count so earlier ComputeKernel ids stay stable.
  MatmulBF16Coopmat16Nax,
  // Direct-bound 16x16x16 float16 cooperative-matrix tiled sorted-expert FP
  // GatherQmm prefill (nvfp4/mxfp4/mxfp8, ragged N, float32 e8m0 post-scale,
  // shaders/gather_qmm_tile_fp_coopmat16_f16.comp, 12.5 KiB shmem). Appended
  // before Count so earlier ComputeKernel ids stay stable.
  GatherQmmTileFpCoopmat16F16,
  // Direct-bound 16x16x16 float16 cooperative-matrix tiled sorted-expert affine
  // GatherQmm prefill (q4/q8 g32/64/128, ragged N, 12.5 KiB shmem,
  // shaders/gather_qmm_tile_affine_coopmat16_f16.comp). Appended before Count so
  // earlier ComputeKernel ids stay stable.
  GatherQmmTileAffineCoopmat16F16,
  // Fused single-pass 16x16x16 float16 cooperative-matrix dense affine QMM
  // prefill (shaders/qmm_prefill_coopmat16_nax_f16.comp, q4/q8 g32/64/128,
  // four 32-lane subgroups, 64x64x32 tile, 12 KiB shmem). Appended before
  // Count so earlier ComputeKernel ids stay stable.
  QmmPrefillCoopmat16NaxF16,
  // Native-32 16x16x16 bf16 cooperative-matrix causal flash attention prefill
  // (shaders/sdpa_prefill_flash_causal_coopmat16_nax_hd256.comp, head_dim=256,
  // ragged q_len/k_len, 25 KiB shmem). Appended before Count so earlier
  // ComputeKernel ids stay stable.
  SdpaCausalFlashCoopmat16NaxBF16Hd256,
  // Multi-row word-per-lane 4-bit group-64 float16 gathered affine matvec
  // (shaders/gather_qmm_word.comp -DUSE_FP16=1). Appended before Count so
  // earlier ComputeKernel ids stay stable.
  GatherQmmWordF16,
  // 256-thread R4S8 fast-only coalesced uvec2 4-bit group-64 gathered affine
  // matvec (shaders/gather_qmm_q4_w2.comp -DROWS_PER_SG=4 -DSUBGROUPS=8).
  // Appended before Count so earlier ComputeKernel ids stay stable.
  GatherQmmQ4W2R4S8BF16,
  GatherQmmQ4W2R4S8F16,
  // Streamed-pointer 3-bit gather_qmm_word (G17C default; G13 keeps upfront
  // GatherQmmWordQ3*). Appended before Count so earlier ids stay stable.
  GatherQmmWordQ3FastBF16,
  GatherQmmWordQ3FastF16,
  // 2-rows-per-subgroup variant of the nvfp4/mxfp4 bf16 LUT gather decode
  // (shaders/gather_qmm_fp4_word.comp -DROWS_PER_SG=2). Appended before
  // Count so earlier ComputeKernel ids stay stable.
  GatherQmmFp4Word2BF16,
  // Zero-shmem 256-thread WG-uniform gathered FP4 (nvfp4/mxfp4) matvec with
  // interleaved branchless FP4 unpack and MIDSB scale hiding (G17C default).
  // Appended before Count so earlier ComputeKernel ids stay stable.
  GatherQmmFp4W2R4S8BF16,
  // Vectorized vec4 small-M float32 split-K GEMV with 4-row B reuse
  // (shaders/matmul_splitk_vec4_f32.comp, 128-lane WG). Appended before Count.
  MatmulSplitKVec4F32,
  // Vectorized vec4 subgroup-reduced float32 RMSNorm (256t register-cached up
  // to D=8192 and 128t 4-row/WG zero-barrier head-dim D=128). Appended before Count.
  FastRmsNormF32Vec4,
  FastRmsNormF32Sg128,
  // Compile-time specialized zero-shmem 256-thread R4S8 FP4 gather matvecs
  // (shaders/gather_qmm_fp4_w2.comp -DIS_NVFP4=1/0, single-register s_shift,
  // MIDSB xa+scales hiding, 0-ULP bit-exact to GatherQmmFpWordBF16).
  // Appended before Count so earlier ComputeKernel ids stay stable.
  GatherQmmNvfp4W2R4S8BF16,
  GatherQmmMxfp4W2R4S8BF16,
  // Fused Ergo MoE expert RMSNorm + weighted combine (2-pass multi-core) and
  // DecoderLayer post-branch residual + optional pre-branch RMSNorm+cast.
  // Appended before Count so earlier ComputeKernel ids stay stable.
  ErgoMoeInvRmsBF16,
  ErgoMoeInvRmsF16,
  ErgoMoeCombineBF16,
  ErgoMoeCombineF16,
  ErgoPostResNormBF16,
  // Tiled prefill Inkling-2 MessageGate post + MoE router scores (N >= 64).
  // Appended before Count so earlier ComputeKernel ids stay stable.
  InklingMessageGatePostTileF32,
  InklingMoeRouterScoresTileF32,
  // Split-K bf16 single-query decode SDPA (head_dim=128) with optional additive
  // bf16 mask and/or attention sinks (Wave 5D, fixed 128-key chunks +
  // deterministic fold; rep in {1, 2, 3, 4, 8}). Appended before Count.
  SdpaDecodeSplitMsP1R1BF16Hd128,
  SdpaDecodeSplitMsP1R2BF16Hd128,
  SdpaDecodeSplitMsP1R3BF16Hd128,
  SdpaDecodeSplitMsP1R4BF16Hd128,
  SdpaDecodeSplitMsP1R8BF16Hd128,
  SdpaDecodeSplitMsP2BF16Hd128,
  // Vectorized 16-byte (uvec4) axis-0 contiguous-row Take (0-ULP bitwise copy,
  // 1 index decode per row). Appended before Count so earlier ids stay stable.
  TakeRowVec4,
  // Split-K affine-q8 KV single-query decode SDPA (head_dim=128) with GQA K/V
  // sharing (rep in {1, 2, 3, 4, 8}), optional additive bf16 mask and sinks
  // (reuses SdpaDecodeSplitMsP2BF16Hd128). Appended before Count.
  SdpaDecodeSplitQ8MsP1R1BF16Hd128,
  SdpaDecodeSplitQ8MsP1R2BF16Hd128,
  SdpaDecodeSplitQ8MsP1R3BF16Hd128,
  SdpaDecodeSplitQ8MsP1R4BF16Hd128,
  SdpaDecodeSplitQ8MsP1R8BF16Hd128,
  // Wave 5B high-utilization 256-lane 128x128x32 BF16 NAX prefill kernels
  // (column-major padded sW, bf16vec4 sX, uvec2/uvec4 W, compile-time format).
  // Appended before Count so earlier ComputeKernel ids stay stable.
  GatherQmmTileNvfp4Coopmat16V2M128K32BF16,
  GatherQmmTileMxfp4Coopmat16V2M128K32BF16,
  GatherQmmTileMxfp8Coopmat16V2M128K32BF16,
  QmmPrefillQ4Coopmat16NaxV2M128K32BF16,
  QmmPrefillQ8Coopmat16NaxV2M128K32BF16,
  // Wave 6C MTP T=2..4 verify cliff fixes (all 0-ULP bit-exact per row vs T=1):
  // batch-shared affine Q8 g64 GEMV (256-lane uvec2, B in 2..4), multi-token
  // weight-sharing MessageGate pre_down (N in 2..4), and weight-sharing MoE
  // router scores (N in 2..4). Appended before Count so earlier ids stay stable.
  QmmVecQ8G64Batch4BF16,
  InklingMessageGatePreDownBatchBF16,
  InklingMoeRouterScoresBatchSg32F32,
  // Default coopmat prefill routes for 4-bit and 8-bit group-128 affine
  // weights (QGROUP=128 builds of qmm_coopmat.comp). Appended before Count
  // so earlier ComputeKernel ids stay stable.
  QmmPrefillCoopmatF16Q4G128,
  QmmPrefillCoopmatM16F16Q4G128,
  QmmPrefillCoopmatBF16X32Q4G128,
  QmmPrefillCoopmatM16BF16X32Q4G128,
  QmmPrefillCoopmatBF16X32FullNQ4G128,
  QmmPrefillCoopmatM16BF16X32FullNQ4G128,
  QmmPrefillCoopmatBF16X32FullNLdsPadQ4G128,
  QmmPrefillCoopmatF16Q8G128,
  QmmPrefillCoopmatM16F16Q8G128,
  QmmPrefillCoopmatBF16X32Q8G128,
  QmmPrefillCoopmatM16BF16X32Q8G128,
  QmmPrefillCoopmatBF16X32FullNQ8G128,
  QmmPrefillCoopmatM16BF16X32FullNQ8G128,
  QmmPrefillCoopmatBF16X32FullNLdsPadQ8G128,
  // Wave 7C dedicated zero-shmem 256-thread WG-uniform gathered MXFP8 matvec
  // (shaders/gather_qmm_mxfp8_w4.comp: uvec4 weight loads, MIDSB scales,
  // 0-ULP bit-exact to GatherQmmFpWordBF16). Appended before Count.
  GatherQmmMxfp8W4R4S8BF16,
  // Wave 8A grouped duplicate-expert FP4 gather matvec for multi-token decode /
  // MTP verify (16 <= index_count <= 128, cnt in 1..4 tokens per expert group,
  // 0-ULP bit-exact to GatherQmmFpWordBF16 and GatherQmmNvfp4W2R4S8BF16).
  // Appended before Count so earlier ComputeKernel ids stay stable.
  GatherQmmExpertGroup4,
  GatherQmmNvfp4W2Group4BF16,
  GatherQmmMxfp4W2Group4BF16,
  // Wave 8B multi-token weight-sharing Inkling-2 MessageGate post (2 <= N <= 8,
  // R <= 256, 256-lane 8-subgroup WG, 0-ULP bit-exact to
  // InklingMessageGatePostSg32F32). Appended before Count.
  InklingMessageGatePostBatchSg32F32,
  // Wave 8C grouped duplicate-expert MXFP8 gather matvec (16 <= index_count <= 128,
  // reuses GatherQmmExpertGroup4, 0-ULP bit-exact to GatherQmmFpWordBF16 and
  // GatherQmmMxfp8W4R4S8BF16). Appended before Count so earlier ComputeKernel
  // ids stay stable.
  GatherQmmMxfp8W4Group4BF16,
  // 32-row-per-workgroup build of the scalar-FMA bf16 prefill kernel
  // (shaders/qmm_fma.comp -DUSE_BF16=1 -DROWS=8): the small-m arm of the
  // non-coopmat route, so a prompt under 33 rows does not run the 64-row
  // tile's k chain on rows that do not exist. Bit-identical per output to
  // QmmPrefillFmaBF16. Appended before Count so earlier ids stay stable.
  QmmPrefillFmaRows8BF16,
  // 16-row-per-workgroup build of the scalar-FMA bf16 prefill kernel
  // (shaders/qmm_fma.comp -DUSE_BF16=1 -DROWS=4): probe twin of
  // QmmPrefillFmaRows8BF16 for the m<=32 arm, halving dead rows on
  // short prompts. Bit-identical per output. Appended before Count.
  QmmPrefillFmaRows4BF16,
  // Wave 8D 2-pass zero-logits-write 4-bit/group-64 affine quantized GEMV +
  // top-1 argmax (optional softcap + unpadded_vocab_size, 0 MB extra RAM).
  // Appended before Count so earlier ComputeKernel ids stay stable.
  QmmVecQ4Top1S8BF16,
  QmmVecQ4Top1S16BF16,
  QmmVecQ4Top1Merge,
  // Wave 9A subgroup-32 multi-token weight-sharing Inkling-2 MessageGate
  // pre-norm + down_proj (2 <= N <= 8, 5 barriers vs 59..119, 0-ULP bit-exact
  // to InklingMessageGatePreDownBF16 / BatchBF16). Appended before Count.
  InklingMessageGatePreDownBatchSg32BF16,
  // Wave 9C low-register coalesced uvec2/uvec4 exact-row batch-2..4 Q4 GEMV
  // (128-lane R2S4W2, 0-ULP bit-exact to QmmVecQ4WordSubgroupBF16 / Batch4BF16).
  QmmVecQ4Batch2W2S4BF16,
  QmmVecQ4Batch3W2S4BF16,
  QmmVecQ4Batch4W2S4BF16,
  // Wave 9B small-M (2..8) dense BF16 NT transposed matmul (256-lane 8-SG
  // uvec2 weight-sharing GEMV, 0-ULP bit-exact to MatmulVecBF16 row-by-row).
  // Appended before Count so earlier ComputeKernel ids stay stable.
  MatmulVecBatch4BF16,
  MatmulVecBatch8BF16,
  // Wave 9D single-dispatch 4-state-pipelined vec4 subgroup-32 fused depth
  // attention and depth_attention_norm (D <= 3072, D % 4 == 0, 1152 B shmem,
  // 2/3 barriers, <3e-7 vs float64). Appended before Count.
  DepthAttentionVec4Sg32F32,
  DepthAttentionNormVec4Sg32BF16,
  // Wave 9E vectorized vec4/uvec2 subgroup-32 Inkling-2 RMSNorm+cast and
  // MessageGate pre-norm + down_proj (N=1 register-cached 96 B shmem; N=2..4
  // streaming 384 B shmem, 2 barriers total). Appended before Count.
  InklingRmsNormCastVec4Sg32BF16,
  InklingMessageGatePreDownVec4Sg32BF16,
  InklingMessageGatePreDownBatch4Vec4Sg32BF16,
  // Wave 9F vectorized uvec2/vec4 subgroup-32 Inkling-2 MoE router scores
  // (64-lane 2-SG, 0 shmem, 0 barriers, exact BATCH_MAX=1/4/8 specializations
  // with 0.0 multi-vs-single float32 diff) and 0-ULP vec4 multi-WG
  // InklingNormApplyVec4F32. Appended before Count.
  InklingMoeRouterScoresVec4Sg32F32,
  InklingMoeRouterScoresBatch4Vec4Sg32F32,
  InklingMoeRouterScoresBatch8Vec4Sg32F32,
  InklingNormApplyVec4F32,
  // Wave 9G: zero-barrier single-pass subgroup-32 uvec2 InklingQkvrNorm +
  // 2D-grid uniform-rel-loaded 0-ULP InklingRelLogitsMask. Appended before Count.
  InklingQkvrNormSg32BF16,
  InklingRelLogitsMask2DBF16,
  // Wave 9H: single-dispatch zero-scratch SDPA decode (mask+sinks, k_len<=256),
  // 2-row/SG zero-shmem NVFP4 gather GEMV, and 256-lane low-reg Q4 batch 2..4.
  SdpaDecodeSingleMsBF16Hd128,
  // SdpaDecodeSingleMsBF16Hd128 + fused InklingGatedMul out-gate epilogue
  // (same bf16/sigmoid/bf16 elementwise arithmetic, gate at binding 6,
  // gate element offset in rhs_size, gate head stride in output_size).
  // Appended before Count.
  SdpaDecodeSingleMsOutgateBF16Hd128,
  GatherQmmNvfp4W2R2S8BF16,
  QmmVecQ4Batch2W2S8BF16,
  QmmVecQ4Batch3W2S8BF16,
  QmmVecQ4Batch4W2InlineS8BF16,
  // Wave 9I: 2-row/WG MessageGate pre-down vec4 sg32 and zero-shmem vec2 R=64
  // MessageGate post sg32. Appended right before Count.
  InklingMessageGatePreDownR2Vec4Sg32BF16,
  InklingMessageGatePreDownBatch4R2Vec4Sg32BF16,
  InklingMessageGatePostR64Vec2Sg32F32,
  InklingMessageGatePostBatch4R64Vec2Sg32F32,
  // Qwen4 QSA indexer: per-block relevance scores (matmul + relu-head-sum
  // + causal mask in one dispatch) and the top-k pick expansion into
  // (token indices, visibility mask). 256-lane workgroups, no subgroup
  // requirements. Appended before Count so earlier ComputeKernel ids
  // stay stable.
  IndexerScoreBF16,
  IndexerScoreF32,
  IndexerExpand,
  // EXL3 SLC-aware prefill pipeline (shaders/exl3_slc_*.comp). Appended
  // before Count so earlier ComputeKernel ids stay stable.
  Exl3SlcPlan,
  Exl3SlcCold2dCompact,
  Exl3SlcGatherBatch,
  Exl3SlcDeq,
  Exl3SlcHotGemm,
  Exl3SlcCold2d,
  Exl3SlcColdDown,
  Exl3SlcCombine,
  // Register-resident softmax twins of the Q_CHUNK=8 causal flash kernels
  // (-DREGSM=1): scores, max, sum and P stay in the cooperative-matrix
  // registers and P feeds the PV product as an f32 A operand. Default on
  // G16S (omarchy::sdpa_causal_flash_regsm_requested). Appended before
  // Count so earlier ComputeKernel ids stay stable.
  SdpaCausalFlashCoopmatBF16Qchunk8Rs,
  SdpaCausalFlashCoopmatBF16Qchunk8Heads2Rs,
  SdpaCausalFlashCoopmatBF16Qchunk8RsTail,
  SdpaCausalFlashCoopmatBF16Qchunk8Heads2RsTail,
  // Appended to keep profile kernel ids stable: G13C 256-thread 3-member
  // plain Multi GEMV (four rows per 32-lane slot).
  QmmVecQ4MultiSubgroupBF16R4S8W2UpfrontFast3M,
  QmmDirectQ4BF16,
  DequantQ4BF16V,
  MatmulDirectBF16NnK6S8,
  // Fused Qwen4 MoE router scores (F32 x/W, raw logits, one dispatch per
  // 4 experts). Appended before Count so earlier ids stay stable.
  Qwen4RouterScoresF32,
  // 8-lane subgroup specialization of GatedDeltaPrefillRecur32BF16
  // (llama.cpp#33645 lanes_8 / oMLX gated_delta.py): each 32-lane
  // subgroup carries four 128-wide state rows at 8 lanes/row, Dk/8 = 16
  // f32 elements per lane as four vec4s, kv/o reductions are three XOR
  // shuffles that stay inside the row's 8-lane group. Same scalar-g
  // maskless square bf16 contract as recur32 plus T >= 128 and
  // vec4-aligned h0/hf offsets; MLX_OMARCHY_GDN_RECUR8=0 keeps recur32.
  // Append-only profile id.
  GatedDeltaPrefillRecur8BF16,
  // Wave 10C: 1-row/lane low-register zero-tail-waste NVFP4 gather GEMV and
  // split-half pre-unpacked Q4 batch-2..4 GEMV. Appended before Count.
  GatherQmmNvfp4L8S8BF16,
  GatherQmmNvfp4L16S8BF16,
  GatherQmmNvfp4Group4L8S8BF16,
  GatherQmmNvfp4Group4L16S8BF16,
  QmmVecQ4Batch2LowRegL8S8BF16,
  QmmVecQ4Batch3LowRegL8S8BF16,
  QmmVecQ4Batch4LowRegL8S8BF16,
  QmmVecQ4Batch2LowRegL16S8BF16,
  QmmVecQ4Batch3LowRegL16S8BF16,
  QmmVecQ4Batch4LowRegL16S8BF16,
  QmmVecQ4Batch4LowRegL32S8BF16,
  // Wave 10D: shared-staged-x variant of the batch-8 R2S8 2W decode GEMV
  // (double-buffered 64-word x windows staged cooperatively into shared
  // memory, one barrier per window; bit-identical output). Env-gated
  // (MLX_OMARCHY_QMV_B8_XSTAGE). Appended before Count.
  QmmVecQ4WordSubgroupBatch8R2S8XsBF16,
  // f16x2 staged-convert twin of the batch-8 R2S8 2W decode GEMV
  // (MLX_OMARCHY_QMV_B8_F16XS, opt-in via =1 where caps.shader_float16):
  // bf16 x quads convert to f16x2 in the shared stage; row dots run
  // f16x2 fma chains. Accuracy-verified vs the serial chain, not bit-
  // identical. Appended before Count.
  QmmVecQ4WordSubgroupBatch8R2S8F16XsBF16,
  // f32 twins of the bf16 batch-shared GEMV family (QMM_BATCH_F32 builds):
  // scalar f32 x reads, each row bit-identical to QmmVecQ4WordSubgroupF32.
  QmmVecQ4WordSubgroupBatch4F32,
  QmmVecQ4WordSubgroupBatch4W1F32,
  QmmVecQ4WordSubgroupBatch8F32,
  QmmVecQ4WordSubgroupBatch8W1F32,
  QmmVecQ4WordSubgroupBatch5R2S8F32,
  QmmVecQ4WordSubgroupBatch5R2S8W1F32,
  QmmVecQ4WordSubgroupBatch6R2S8F32,
  QmmVecQ4WordSubgroupBatch6R2S8W1F32,
  QmmVecQ4WordSubgroupBatch7R2S8F32,
  QmmVecQ4WordSubgroupBatch7R2S8W1F32,
  QmmVecQ4WordSubgroupBatch8R2S8F32,
  QmmVecQ4WordSubgroupBatch8R2S8W1F32,
  // Shared-KV 256-thread (64 Q rows, 24-key tiles) causal flash prefill with
  // register-resident Q/softmax and bf16 P*V (handles aligned and ragged k_len).
  SdpaCausalFlashCoopmatBF16Steel,
  // 16-byte (uvec4) vectorized raw-bit transport for same-dtype CopyGeneral
  // and SliceUpdatePair when inner strides are 1 and inner extent, offsets,
  // and outer strides are 16-byte aligned. Bit-identical; appended before Count.
  CopyGeneralU128,
  SliceUpdatePairU128,
  // Zero-barrier 64-thread (2x subgroup-32) paired bf16 RMSNorm + full-width
  // half-split RoPE for head_dim == 128, with exact subgroupShuffleXor
  // 128-element tree reduction (0-ULP bit-identical to FastRopeNormBF16W128).
  // Appended before Count.
  FastRopeNormPairSg128BF16,
  MoeWeightedSumBF16,
  MoeSoftmaxTopkRenormBF16,
  MoeRegTopkRenormBF16,
  // Fused vectorized uvec4 residual Add + subgroup-reduced bf16 RMSNorm for
  // prefill shapes (shaders/fast_add_rms_norm_bf16_vec4.comp, 256 threads,
  // single-pass register cache up to row_length == 8192).
  FastAddRmsNormBF16Vec4,
  // SDPA_QROPE builds of the plain head-width-128 split-K pass 1
  // (sdpa_decode_split_p1.comp -DSDPA_QROPE=1): the Q RMS norm + rotation
  // folded into the Q load for every GQA repeat the route admits, the same
  // contract as SdpaDecodeSplitP1VBk64R4BF16Hd128Qrope on the 128-key
  // block pass 1. Appended before Count.
  SdpaDecodeSplitP1R1BF16Hd128Qrope,
  SdpaDecodeSplitP1R2BF16Hd128Qrope,
  SdpaDecodeSplitP1R4BF16Hd128Qrope,
  SdpaDecodeSplitP1R8BF16Hd128Qrope,
  // Same head-width-128 split-K pass 1 for the remaining integer GQA
  // ratios (3, 5, 6 and 7 query heads per key-value head;
  // sdpa_decode_split_p1.comp -DSPLIT_R=N). No value-phase variant:
  // groups outside {1,2,4,8} ride the plain pass 1. Appended before Count.
  SdpaDecodeSplitP1R3BF16Hd128,
  SdpaDecodeSplitP1R5BF16Hd128,
  SdpaDecodeSplitP1R6BF16Hd128,
  SdpaDecodeSplitP1R7BF16Hd128,
  // Single-dispatch 4-pass 8-bit LSD stable radix ArgSort for wide uint32 /
  // int32 rows (shaders/argsort_radix.comp): skips constant byte lanes via
  // OR/AND diff_mask and writes output directly on the last active pass.
  // Bit-identical to ArgSortMergeU32/I32; appended before Count.
  ArgSortRadixU32,
  ArgSortRadixI32,
  // Same kernel on float keys (order-preserving map, -0->+0, NaN last):
  // extends the radix route to vocab-wide float rows. Appended before
  // Count so earlier ComputeKernel ids stay stable.
  ArgSortRadixF32,
  ArgSortRadixF16,
  ArgSortRadixBF16,
  ArgSortRadixWideF32,
  ArgSortRadixWideF16,
  ArgSortRadixWideBF16,


  QmmPrefillCoopmatBF16Xbf16FullN,
  QmmPrefillCoopmatM16BF16Xbf16FullN,
  QmmPrefillCoopmatBF16Xbf16FullNQ4G32,
  QmmPrefillCoopmatM16BF16Xbf16FullNQ4G32,
  // Staged-x twins of the 64/128-row LdsPad FullN G4 family (the
  // CastBF16F32-eliminating route for large-M prefill): exact
  // bf16->f32 widen into x_s, bit-identical k chain. SG8 ships K32
  // only (a 128x64 x_s alone would fill the 32 KiB shared budget).
  QmmPrefillCoopmatSG4BF16Xbf16FullNLdsPad,
  QmmPrefillCoopmatSG4BF16Xbf16FullNLdsPadK32,
  QmmPrefillCoopmatSG4BF16Xbf16FullNLdsPadK64,
  QmmPrefillCoopmatM64BF16Xbf16FullNLdsPad,
  QmmPrefillCoopmatM64BF16Xbf16FullNLdsPadK32,
  QmmPrefillCoopmatSG8BF16Xbf16FullNLdsPadK32,
  QmmPrefillCoopmatBF16Xbf16FullNQ8G64,
  QmmPrefillCoopmatM16BF16Xbf16FullNQ8G64,
  QmmPrefillCoopmatBF16Xbf16FullNQ8G32,
  QmmPrefillCoopmatM16BF16Xbf16FullNQ8G32,
  QmmPrefillCoopmatBF16Xbf16FullNQ8G128,
  QmmPrefillCoopmatM16BF16Xbf16FullNQ8G128,
  QmmPrefillCoopmatBF16Xbf16Q8G64,
  QmmPrefillCoopmatM16BF16Xbf16Q8G64,
  QmmPrefillCoopmatBF16Xbf16Q8G32,
  QmmPrefillCoopmatM16BF16Xbf16Q8G32,
  QmmPrefillCoopmatBF16Xbf16Q8G128,
  QmmPrefillCoopmatM16BF16Xbf16Q8G128,
  // MXFP4 (group-32 e8m0) port of the 1-row/lane NVFP4 gather GEMV lanes
  // kernels (shaders/gather_qmm_mxfp4_lanes.comp): 8 or 16 lanes per output
  // row, zero shared memory, zero barriers, loop-invariant scale byte select.
  // Appended before Count.
  GatherQmmMxfp4L8S8BF16,
  GatherQmmMxfp4L16S8BF16,
  // MXFP4 (group-32 e8m0) port of the grouped duplicate-expert lanes kernels
  // (shaders/gather_qmm_mxfp4_group4_lanes.comp): same group-table contract
  // as the NVFP4 Group4 lanes kernels, e8m0 scale addressing. Appended before
  // Count.
  GatherQmmMxfp4Group4L8S8BF16,
  GatherQmmMxfp4Group4L16S8BF16,
  GegluBF16,
  DequantQ4BF16T,
  // Shared-KV 256-thread (64 Q rows, 16-key tiles) causal flash prefill for
  // head_dim == 256 (shaders/sdpa_prefill_flash_steel_hd256.comp): streams Q
  // from L1, stages 16-key K and V tiles into separate 8,192 B s_k/s_v buffers
  // (16,384 B total, 2 barriers/tile) with register-resident online softmax and
  // bf16 P*V. Appended before Count.
  SdpaCausalFlashCoopmatBF16SteelHd256,
  // Direct-bound 8x8x8 BF16 cooperative-matrix tiled sorted-expert affine
  // prefill kernel (shaders/gather_qmm_tile_affine_coopmat8.comp):
  // 32x64x32 tile with N-major uvec4 weight dequant and 128-bit uvec4 X
  // staging, for devices advertising {BF16, BF16, F32} 8x8x8 coopmat.
  // Appended before Count.
  GatherQmmTileAffineCoopmat8BF16,
  GatherQmmQ4W2R2S8SwigluBF16,
  // Inkling split conv+norm variants with the NormApply tail folded into
  // the last finishing chunk workgroup via a ticket in split_ticket_buf
  // (0-ULP: same ascending partial sum + elementwise multiply).
  // Appended before Count.
  InklingPostAttnConvNormSplitApplySg32BF16,
  InklingPostMlpConvResSplitApplySg32BF16,
  // Inkling MoE router scores (vec4 sg32) with the TopK pass folded into
  // the last finishing workgroup via a ticket in split_ticket_buf
  // (0-ULP: same score bits, same SG32 selection order). Appended before
  // Count.
  InklingMoeRouterFusedVec4Sg32F32,
  // Boolean-mask 256-thread (64 Q rows, 16-key tiles, 16,384 B s_k+s_v) flash
  // prefill for head_dim == 256 with empty-tile skipping
  // (shaders/sdpa_prefill_flash_steel_hd256_mask.comp). Appended before Count.
  SdpaMaskFlashCoopmatBF16SteelHd256,
  // 2-row-per-group vectorized (uvec4 K/Q, uint V/Y) 64-thread 8-lane GDN
  // prefill recurrence (shaders/gated_delta_prefill_recur8_r2.comp): 0-ULP
  // bit-identical to GatedDeltaPrefillRecur8BF16 on 8-aligned Q/K and
  // 2-aligned V/Y offsets. Appended before Count.
  GatedDeltaPrefillRecur8R2BF16,
  // 16-token-block shared-memory staging of K/Q/V/g/beta on the recur8
  // recurrence (aurora-lily#94 TBLK blocking): the sixteen rows one
  // workgroup carries read the same token rows, so staging them once
  // via coalesced u32 pairs replaces sixteen scalar-load passes.
  // Bit-identical to GatedDeltaPrefillRecur8BF16 on even K/Q/V offsets;
  // Opt-in: MLX_OMARCHY_GDN_RECUR8_STAGED=1 selects staged; unset keeps recur8/recur32. Appended before Count.
  GatedDeltaPrefillRecur8StagedBF16,
  // Pure n-fastest (RASTER_GM=1) twins of the SG8 K64 FullM / ShiftM
  // prefill builds: consecutive flattened workgroups cover one row band
  // before spilling, keeping the streamed A panel live-set at
  // TILE_M * matrix_k * 4 bytes instead of 4x. Bit-identical per-output
  // ascending-k chain; only the workgroup->tile assignment changes.
  // Appended before Count.
  QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64FullMN1,
  QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64ShiftMN1,
  // Zero-barrier 128-thread (4x subgroup-32, 4 rows/WG) bf16 RMSNorm + scale
  // and RMSNorm + SwiGLU gate for row_length == 128 (0-ULP bit-identical to
  // FastNormGatedBF16 / FastNormGatedOnlyBF16). Appended before Count.
  FastNormGatedSg128BF16,
  FastNormGatedOnlySg128BF16,
  // Single-input twin of FastRopeNormPairSg128BF16
  // (shaders/fast_rope_norm_sg128_bf16.comp): 256-thread (8x subgroup-32)
  // zero-barrier fused bf16 RMSNorm + full-width half-split RoPE for
  // head_dim == 128 rows. Exact subgroupShuffleXor 128-element tree
  // reduction, 0-ULP bit-identical to FastRopeNormBF16W128, 8 rows per
  // workgroup. Appended before Count.
  FastRopeNormSg128BF16,
  // Vectorized uvec4 subgroup-reduced bf16 RMSNorm (shaders/fast_rms_norm_bf16_vec4.comp,
  // 256 threads, single-pass register cache up to row_length == 8192). Appended before Count.
  FastRmsNormBF16Vec4,
  // Direct-bound 8x8x8 BF16 cooperative-matrix tiled sorted-expert FP prefill
  // kernel (shaders/gather_qmm_tile_fp_coopmat8_bf16.comp): 32x128x32 tile
  // covering nvfp4 (with optional out_global_scale), mxfp4, and mxfp8 for
  // devices advertising {BF16, BF16, F32} 8x8x8 cooperative matrix.
  // Appended before Count.
  GatherQmmTileFpCoopmat8BF16,
  // 4-way Dv-split GDN decode conv+delta
  // (shaders/gated_delta_decode_conv_coalesced.comp -DGDN_DVSPLIT4):
  // 4 workgroups per head (8 subgroups x 4 rows, 256 threads) restore core
  // occupancy at small B*Hv where one workgroup per head idles half the GPU.
  // Stages bf16-rounded outs in y_buf and per-row f32 ssq partials; the
  // gated-RMSNorm epilogue moves to GatedDeltaNormApplyBF16Sg32, which replays
  // the fused kernel's exact reduction order (bit-identical). Appended before Count.
  GatedDeltaDecodeConvNormSplit4BF16Sg32Fast,
  // Per-head gated-RMSNorm apply for the split4 kernel's staged outputs
  // (shaders/gdn_norm_apply_bf16_sg32.comp): 128 threads per (batch, head),
  // reads raw bf16 out + f32 ssq partials, writes normed bf16 in place.
  // Appended before Count.
  GatedDeltaNormApplyBF16Sg32,
  // Three-channel (q/k/v message gates sharing hidden_states) decode
  // batch twins of InklingMessageGatePreDownVec4Sg32BF16 and
  // InklingMessageGatePostR64Vec2Sg32F32: grid.y = channel, one
  // dispatch per op kind per gate triple. Appended before Count.
  InklingMessageGatePreDownX3Sg32BF16,
  InklingMessageGatePostX3Sg32F32,
  // Inkling-2 prefill attention with in-kernel relative-position bias,
  // per-row sinks, sliding window and first visible key on the 8x8x8 bf16
  // cooperative matrix (shaders/inkling_rel_attention_prefill_coopmat8.comp,
  // four 32-lane subgroups, 8 query rows x 32 keys, 16 KiB shmem). Appended
  // before Count.
  InklingRelAttentionPrefillCoopmat8BF16,
  // Zero-barrier bf16 RMSNorm for any row_length (shaders/fast_rms_norm_bf16_sg.comp,
  // 4x subgroup-32, 4 rows per workgroup): mirrors the FastRmsNormBF16
  // 256-thread shared-memory tree with 8 virtual lanes per physical lane.
  // Appended before Count.
  FastRmsNormBF16Sg,
  // Zero-barrier subgroup-32 softmax over the last axis for any
  // row_length (shaders/fast_softmax_sg.comp, 4x subgroup-32, 4 rows per
  // workgroup): mirrors softmax_suffix.comp's 256-thread shared-memory
  // max/sum trees with 8 virtual lanes per physical lane. Appended
  // before Count.
  FastSoftmaxF32Sg,
  FastSoftmaxF16Sg,
  FastSoftmaxBF16Sg,
  // Fused categorical sampler phase 1
  // (shaders/categorical_gumbel_chunk.comp): per-chunk argmax partials
  // over gumbel(key) + logits, merged by the ArgReduceCombine kernel.
  // Appended before Count.
  CategoricalGumbelChunkF32,
  CategoricalGumbelChunkF16,
  CategoricalGumbelChunkBF16,
  // Elementwise exp(x - m) / s normalize pass for the chunked long-row
  // softmax (softmax_normalize.comp): reuses LogSumExpChunk* for phase 1
  // and SoftmaxMsCombineF32 (softmax_mscombine.comp, a vec2 (max, sum)
  // merge) for phase 2, so only the grid-parallel tail is per-dtype.
  // Appended before Count so earlier ComputeKernel ids stay stable.
  SoftmaxNormalizeF32,
  SoftmaxNormalizeF16,
  SoftmaxNormalizeBF16,
  SoftmaxMsCombineF32,
  // SdpaOutgate epilogue twins of the one-pass bf16 native decode arm
  // (sdpa_decode_native.comp -DBF16_IO=1 -DSDPA_OUTGATE): the kernel
  // writes x*sigmoid(gate) straight into the claimed Multiply tail,
  // deleting the CopyGeneral+Sigmoid+Multiply tail dispatches on
  // devices the online-rope/split arms exclude (G13G, omarchy-mlx#1365)
  // and on any native-arm call a fused arm declined.
  SdpaDecodeNativeOutgateBF16,
  SdpaDecodeNativeOutgateBF16Hd32,
  SdpaDecodeNativeOutgateBF16Hd96,
  SdpaDecodeNativeOutgateBF16Hd128,
  SdpaDecodeNativeOutgateBF16Hd160,
  SdpaDecodeNativeOutgateBF16Hd192,
  SdpaDecodeNativeOutgateBF16Hd224,
  SdpaDecodeNativeOutgateBF16Hd256,
  // Index-tracking row Min/Max (reduce_row_extreme.comp): the
  // (value, index) pair reproduces the serial latest-index tie rule.
  // Appended before Count so earlier ComputeKernel ids stay stable.
  ReduceRowExtremeF32,
  ReduceRowExtremeF16,
  ReduceRowExtremeBF16,
  // Zero-barrier subgroup-32 LayerNorm over the last axis
  // (shaders/fast_layer_norm_sg.comp, 4x subgroup-32, 4 rows per
  // workgroup): mirrors fast_norm.comp's 256-thread sum/sumsq trees with
  // 8 virtual lanes per physical lane, fused into one input pass.
  // Appended before Count.
  FastLayerNormF32Sg,
  FastLayerNormF16Sg,
  FastLayerNormBF16Sg,

  // Zero-barrier f16 RMSNorm for any row_length
  // (shaders/fast_rms_norm_f16_sg.comp, 4x subgroup-32, 4 rows per
  // workgroup): mirrors the FastRmsNormF16 / FastTrioNormF16 256-thread
  // shared-memory tree with 8 virtual lanes per physical lane. Appended
  // before Count.
  FastRmsNormF16Sg,

  // Zero-barrier subgroup-32 float32 RMSNorm over the last axis
  // (shaders/fast_rms_norm_f32_sg.comp, 4x subgroup-32, 4 rows per
  // workgroup): mirrors fast_norm.comp's 256-thread sumsq tree with
  // 8 virtual lanes per physical lane. Appended before Count.
  FastRmsNormF32Sg,

  // Fused residual Add + RMSNorm (float32), zero-barrier subgroup-32
  // (shaders/fast_add_rms_norm_f32_sg.comp, 4x subgroup-32, 4 rows per
  // workgroup): h = x + r stored to res_out, norm computed on h with
  // the FastRmsNormF32Sg tree — bit-identical to the composed
  // BinaryVec(Add) -> FastRmsNormF32 sequence. Appended before Count.
  FastAddRmsNormF32Sg,

  // Zero-barrier fused residual Add + f16 RMSNorm
  // (shaders/fast_add_rms_norm_f16_sg.comp, 4x subgroup-32, 4 rows per
  // workgroup): the BinaryVecF16 residual add folded into the
  // FastRmsNormF16Sg pass, one dispatch replacing the composed pair.
  // Bit-identical to the pair it replaces. Appended before Count.
  FastAddRmsNormF16Sg,

  // Zero-barrier fused residual Add + bf16 RMSNorm
  // (shaders/fast_add_rms_norm_bf16_sg.comp, 4x subgroup-32, 4 rows per
  // workgroup): the BinaryVecBF16 residual add folded into the
  // FastRmsNormBF16Sg pass, one dispatch replacing the composed pair.
  // Bit-identical to the pair it replaces. Appended before Count.
  FastAddRmsNormBF16Sg,

  // Fused residual Add + LayerNorm (float32), zero-barrier subgroup-32
  // (shaders/fast_add_layer_norm_f32_sg.comp, 4x subgroup-32, 4 rows
  // per workgroup): h = x + r stored to res_out, LayerNorm computed on
  // h with the FastLayerNormF32Sg sum/sumsq trees — bit-identical to
  // the composed BinaryVec(Add) -> FastLayerNormF32 sequence. Appended
  // before Count.
  FastAddLayerNormF32Sg,

  // Fused Qwen4 hyper-connection mixer pair (HcResidualMix):
  // HcMixDownGateBF16 (shaders/hc_mix_down_gate.comp, 256 lanes) folds the
  // group RMSNorm + Q8-g64 affine GEMV + silu/sigmoid gate epilogue into
  // one dispatch writing normed/u/inject; HcMixUpCombineBF16
  // (shaders/hc_mix_up_combine.comp, 256 lanes) folds the second Q8-g64
  // GEMV + sigmoid*normed mean combine into one dispatch writing mixed.
  // The Q4 pair (hc_mix_down_gate_q4.comp, hc_mix_up_combine_q4.comp)
  // runs the same chain on 4-bit/g64 weights.
  // Appended before Count.
  HcMixDownGateBF16,
  HcMixUpCombineBF16,
  HcMixDownGateQ4BF16,
  HcMixUpCombineQ4BF16,
  // F16 residual+norm epilogue (shaders/qmm_vec.comp -DUSE_FP16
  // -DQMM_VEC_RESNORM, 8-slot 256-thread single-weight column, W1 loads):
  // single-weight Q4 word GEMV + residual Add epilogue + last-workgroup
  // RMSNorm over Sum0. W1 keeps the strided per-lane word chain the f16
  // word/multi kernels use (W2's adjacent-pair assignment would change
  // lane partials); the norm mirrors fast_norm.comp's 256-thread shared
  // tree (FastRmsNormF16 / FastTrioNormF16) under flag bit 26. Packed
  // vec/vec4 epilogue paths stay bf16-only. Appended before Count.
  QmmVecQ4ResNormF16R2S8,
  // Gathered NVFP4 matvec + InklingMoeCombine epilogue
  // (shaders/gather_qmm_nvfp4_combine_lanes.comp): wg loops all experts per
  // column chunk and accumulates wt[e] * acc_e in registers — one dispatch
  // replaces GatherQmmNvfp4 + InklingMoeCombine (0-ULP vs the pair).
  // Appended before Count.
  GatherQmmNvfp4L8S8CmbBF16,
  GatherQmmNvfp4L16S8CmbBF16,
  // Fused hyper-connection inject (shaders/hc_inject.comp, 256 lanes):
  // out = hyper + x*inject with the row/stream/channel broadcast and the
  // composed Multiply -> Add double rounding, one dispatch. Appended
  // before Count.
  HcInjectBF16,
  // Fused shared-expert gated residual (shaders/moe_shared_residual.comp,
  // 256 lanes): out = residual + expert*sigmoid(gate) with the composed
  // Sigmoid -> Multiply -> Add rounding, one dispatch. Appended before
  // Count.
  MoeSharedResidualBF16,
  // Four-column exact batch GEMV for 2-3 rows (QMM_BATCH_R4, 128 lanes, 16
  // columns per workgroup): the Batch{5..8}R2S8BF16 per-row chain with four
  // output columns per slot. Default on G13C (MLX_OMARCHY_QMV_BATCH_R4).
  // Appended before Count.
  QmmVecQ4WordSubgroupBatch2R4S4BF16,
  QmmVecQ4WordSubgroupBatch3R4S4BF16,
  // DEC-05 member-specialized Q4 multi decode: one live member body per
  // build (QMM_MULTI_MEMBER baked), runtime opt-in via
  // MLX_OMARCHY_QMM_MULTI_MEMBER. Appended before Count.
  QmmVecQ4MultiSubgroupBF16R2S8W2Member0,
  QmmVecQ4MultiSubgroupBF16R2S8W2Member1,
  QmmVecQ4MultiSubgroupBF16R2S8W2Member2,
  QmmVecQ4MultiSubgroupBF16R2S8W2Member3,
  // InklingQkvrNormSg32BF16 with the decode K and V short convolutions folded
  // in (shaders/inkling_qkvr_norm_sg32.comp -DQKVR_KV_CONV=1, 32 lanes): one
  // dispatch instead of two InklingShortConvBF16 and the norm, same roundings.
  // Appended before Count.
  InklingQkvrNormSg32KvConvBF16,
  QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64Swiglu,
  // The fused SwiGLU tile with a shifted last row tile for M % 128 != 0 (-DSHIFT_M).
  QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64SwigluShiftM,
  // Workgroup-per-row long-axis scans (shaders/scan_suffix_rows_ops.comp):
  // int32/uint32 (Sum/Min/Max), bool->int32 (Sum), and float (Min/Max).
  // Appended before Count so earlier profile ids do not move.
  ScanRowsI32,
  ScanRowsU32,
  ScanRowsBoolSum,
  ScanRowsMinMaxF32,
  ScanRowsMinMaxF16,
  ScanRowsMinMaxBF16,
  // Native 8x16x32 SINT8xSINT8->SINT32 cooperative-matrix route
  // (Intel Battlemage DPAS via ANV's VK_KHR_cooperative_matrix shape
  // list; shaders/int8_matmul_coop_i8.comp).
  Int8MatmulCoopI8Op,
  // 1-D transposed convolution overlap-add gather
  // (shaders/conv_transpose1d_ola.comp): follows a single
  // [B * L_in, C_in] @ [C_in, C_out * K] GEMM across f32/f16/bf16 and
  // any batch size. Appended before Count so earlier profile ids do not move.
  ConvTranspose1dOlaF32,
  ConvTranspose1dOlaF16,
  ConvTranspose1dOlaBF16,
  // v2 of the 8x16x32 SINT8 coop-mat route: same 64-lane 16x16 tile
  // geometry as v1, but the accumulator drains through registers using
  // ANV's measured fragment layout (lane owns column lane&15, rows
  // ((lane>>4)&1)+2*e) instead of the shared-memory drain
  // (shaders/int8_matmul_coop_i8_v2.comp). Opt-in via
  // MLX_OMARCHY_INT8_COOP_I8=2; appended before Count so earlier ids
  // do not move.
  Int8MatmulCoopI8V2Op,
  // Streaming GEMV route for matrix_m == 1: 256-lane workgroup, one lane
  // per output column, uvec4 SSBO streams, no shared memory or barriers
  // (shaders/int8_matmul_gemv_i8.comp). Opt-in via
  // MLX_OMARCHY_INT8_COOP_I8=3; appended before Count so earlier ids do
  // not move.
  Int8MatmulGemvI8Op,
  // Wide multi-workgroup LSD radix ArgSort for int32/uint32 rows (> 16384)
  // and value-output LSD radix Sort (single-WG and multi-WG) across
  // i32/u32/f32/f16/bf16 (shaders/argsort_radix.comp, argsort_radix_wide.comp
  // with -DSORT_VALUES=1). Appended before Count so earlier profile ids do
  // not move.
  ArgSortRadixWideI32,
  ArgSortRadixWideU32,
  SortRadixI32,
  SortRadixU32,
  SortRadixF32,
  SortRadixF16,
  SortRadixBF16,
  SortRadixWideI32,
  SortRadixWideU32,
  SortRadixWideF32,
  SortRadixWideF16,
  SortRadixWideBF16,
  // The NVFP4 lanes-8 gather with 2 rows per lane: one x load feeds both
  // rows of the lane. Appended before Count.
  GatherQmmNvfp4L8S8R2BF16,
  // Exact-row pre-unpacked batch-shared affine Q8 group-64 bf16 decode GEMV
  // for B in {2,3,5,6,7,8} (companion to QmmVecQ8G64Batch4BF16; 0-ULP
  // bit-identical per row to M=1 QmmVecWordSubgroupBF16Q8G64). Appended
  // before Count so earlier ComputeKernel profile ids stay stable.
  QmmVecQ8G64Batch2BF16,
  QmmVecQ8G64Batch3BF16,
  QmmVecQ8G64Batch5BF16,
  QmmVecQ8G64Batch6BF16,
  QmmVecQ8G64Batch7BF16,
  QmmVecQ8G64Batch8BF16,
  // Exact-row pre-unpacked batch-shared MXFP4 (4-bit e2m1, group-32 e8m0)
  // bf16 decode GEMV for 2 <= M <= 8 (0-ULP bit-identical per row to
  // QmmVecFp4WordSubgroupBF16). Appended before Count so earlier ids stay stable.
  QmmVecMxfp4Batch2BF16,
  QmmVecMxfp4Batch3BF16,
  QmmVecMxfp4Batch4BF16,
  QmmVecMxfp4Batch5BF16,
  QmmVecMxfp4Batch6BF16,
  QmmVecMxfp4Batch7BF16,
  QmmVecMxfp4Batch8BF16,
  // Exact-row pre-unpacked batch-shared affine Q4 group-32 and group-128 bf16
  // decode GEMV for 2 <= M <= 8 (0-ULP bit-identical per row to M=1
  // QmmVecWordSubgroupBF16Q4G32 / QmmVecQ4WordSubgroupBF16G128). Appended
  // before Count so earlier ComputeKernel profile ids stay stable.
  QmmVecQ4G32Batch2BF16,
  QmmVecQ4G32Batch3BF16,
  QmmVecQ4G32Batch4BF16,
  QmmVecQ4G32Batch5BF16,
  QmmVecQ4G32Batch6BF16,
  QmmVecQ4G32Batch7BF16,
  QmmVecQ4G32Batch8BF16,
  QmmVecQ4G128Batch2BF16,
  QmmVecQ4G128Batch3BF16,
  QmmVecQ4G128Batch4BF16,
  QmmVecQ4G128Batch5BF16,
  QmmVecQ4G128Batch6BF16,
  QmmVecQ4G128Batch7BF16,
  QmmVecQ4G128Batch8BF16,
  // Exact-row pre-unpacked low-register MXFP8 (8-bit e4m3, group-32 e8m0)
  // bf16 decode GEMV for 1 <= M <= 8 (0-ULP bit-identical per row across
  // M = 1..8). Appended before Count so earlier ComputeKernel ids stay stable.
  QmmVecMxfp8Batch1BF16,
  QmmVecMxfp8Batch2BF16,
  QmmVecMxfp8Batch3BF16,
  QmmVecMxfp8Batch4BF16,
  QmmVecMxfp8Batch5BF16,
  QmmVecMxfp8Batch6BF16,
  QmmVecMxfp8Batch7BF16,
  QmmVecMxfp8Batch8BF16,
  // Exact-row pre-unpacked NVFP4 (4-bit e2m1, group-16 e4m3) bf16 decode GEMV
  // for 1 <= M <= 8 (0-ULP bit-identical per row across M = 1..8). Appended
  // before Count so earlier ComputeKernel profile ids stay stable.
  QmmVecNvfp4Batch1BF16,
  QmmVecNvfp4Batch2BF16,
  QmmVecNvfp4Batch3BF16,
  QmmVecNvfp4Batch4BF16,
  QmmVecNvfp4Batch5BF16,
  QmmVecNvfp4Batch6BF16,
  QmmVecNvfp4Batch7BF16,
  QmmVecNvfp4Batch8BF16,
  // Exact-row pre-unpacked batch-shared affine Q8 group-32 and group-128 bf16
  // decode GEMV for 2 <= M <= 8 (0-ULP bit-identical per row to M=1
  // QmmVecWordSubgroupBF16Q8G32 / QmmVecWordSubgroupBF16Q8G128). Appended
  // before Count so earlier ComputeKernel profile ids stay stable.
  QmmVecQ8G32Batch2BF16,
  QmmVecQ8G32Batch3BF16,
  QmmVecQ8G32Batch4BF16,
  QmmVecQ8G32Batch5BF16,
  QmmVecQ8G32Batch6BF16,
  QmmVecQ8G32Batch7BF16,
  QmmVecQ8G32Batch8BF16,
  QmmVecQ8G128Batch2BF16,
  QmmVecQ8G128Batch3BF16,
  QmmVecQ8G128Batch4BF16,
  QmmVecQ8G128Batch5BF16,
  QmmVecQ8G128Batch6BF16,
  QmmVecQ8G128Batch7BF16,
  QmmVecQ8G128Batch8BF16,
  // Exact-row dense FP16 NT small-batch GEMV for 1 <= M <= 8 (0-ULP
  // bit-identical per row across M = 1..8). Appended before Count so earlier
  // ComputeKernel profile ids stay stable.
  MatmulVecBatch1F16,
  MatmulVecBatch2F16,
  MatmulVecBatch3F16,
  MatmulVecBatch4F16,
  MatmulVecBatch5F16,
  MatmulVecBatch6F16,
  MatmulVecBatch7F16,
  MatmulVecBatch8F16,
  // Exact-row dense FP32 NT small-batch GEMV for 1 <= M <= 8 (0-ULP
  // bit-identical per row across M = 1..8 and to MatmulSplitKVec4F32).
  // Appended before Count so earlier ComputeKernel profile ids stay stable.
  MatmulVecBatch1F32,
  MatmulVecBatch2F32,
  MatmulVecBatch3F32,
  MatmulVecBatch4F32,
  MatmulVecBatch5F32,
  MatmulVecBatch6F32,
  MatmulVecBatch7F32,
  MatmulVecBatch8F32,
  // Exact-row low-register affine 4-bit group-64 FP16 decode GEMV for
  // 2 <= M <= 8 (0-ULP bit-identical per row to M=1 QmmVecQ4WordSubgroupF16).
  // Appended before Count so earlier ComputeKernel profile ids stay stable.
  QmmVecQ4G64Batch2F16,
  QmmVecQ4G64Batch3F16,
  QmmVecQ4G64Batch4F16,
  QmmVecQ4G64Batch5F16,
  QmmVecQ4G64Batch6F16,
  QmmVecQ4G64Batch7F16,
  QmmVecQ4G64Batch8F16,
  // Exact-row pre-unpacked affine 8-bit group-32 and group-64 FP16 decode GEMV
  // for 2 <= M <= 8 (0-ULP bit-identical per row to M=1
  // QmmVecWordSubgroupF16Q8G32 / QmmVecWordSubgroupF16Q8G64). Appended before
  // Count so earlier ComputeKernel profile ids stay stable.
  QmmVecQ8G32Batch2F16,
  QmmVecQ8G32Batch3F16,
  QmmVecQ8G32Batch4F16,
  QmmVecQ8G32Batch5F16,
  QmmVecQ8G32Batch6F16,
  QmmVecQ8G32Batch7F16,
  QmmVecQ8G32Batch8F16,
  QmmVecQ8G64Batch2F16,
  QmmVecQ8G64Batch3F16,
  QmmVecQ8G64Batch4F16,
  QmmVecQ8G64Batch5F16,
  QmmVecQ8G64Batch6F16,
  QmmVecQ8G64Batch7F16,
  QmmVecQ8G64Batch8F16,
  // Exact-row pre-unpacked affine 2-bit and 3-bit (group 32/64/128) BF16
  // decode GEMV for 2 <= M <= 8 (0-ULP bit-identical per row to M=1
  // QmmVecQ{2,3}WordSubgroupBF16). Appended before Count so earlier
  // ComputeKernel profile ids stay stable.
  QmmVecQ2Batch2BF16,
  QmmVecQ2Batch3BF16,
  QmmVecQ2Batch4BF16,
  QmmVecQ2Batch5BF16,
  QmmVecQ2Batch6BF16,
  QmmVecQ2Batch7BF16,
  QmmVecQ2Batch8BF16,
  QmmVecQ3Batch2BF16,
  QmmVecQ3Batch3BF16,
  QmmVecQ3Batch4BF16,
  QmmVecQ3Batch5BF16,
  QmmVecQ3Batch6BF16,
  QmmVecQ3Batch7BF16,
  QmmVecQ3Batch8BF16,
  // InklingPostMlpConvRes split kernels that form x from the top-k expert
  // rows and routing weights (the InklingMoeCombine fold). Appended before
  // Count.
  InklingPostMlpConvResSplitCombineSg32BF16,
  InklingPostMlpConvResSplitApplyCombineSg32BF16,
  // DepthAttention(Norm) vec4 kernels that apply the RMS scale of an
  // Inkling split conv-norm pass to the partial row as they load it (the
  // NormApply fold). Appended before Count.
  DepthAttentionVec4ApplyFoldSg32F32,
  DepthAttentionNormVec4ApplyFoldSg32BF16,
  // Exact-row low-register affine 4-bit group-32 (2 <= M <= 8) and group-128
  // (1 <= M <= 8) FP16 decode GEMV. Appended before Count so earlier
  // ComputeKernel profile ids stay stable.
  QmmVecQ4G32Batch2F16,
  QmmVecQ4G32Batch3F16,
  QmmVecQ4G32Batch4F16,
  QmmVecQ4G32Batch5F16,
  QmmVecQ4G32Batch6F16,
  QmmVecQ4G32Batch7F16,
  QmmVecQ4G32Batch8F16,
  QmmVecQ4G128Batch1F16,
  QmmVecQ4G128Batch2F16,
  QmmVecQ4G128Batch3F16,
  QmmVecQ4G128Batch4F16,
  QmmVecQ4G128Batch5F16,
  QmmVecQ4G128Batch6F16,
  QmmVecQ4G128Batch7F16,
  QmmVecQ4G128Batch8F16,
  // Low-register single-acc 16x32x32 BF16 NAX cooperative-matrix affine
  // verify / small-M kernel (M <= 32 across two gl_WorkGroupID.y row
  // tiles, 64 lanes, 5 KiB shmem, zero-copy strided-x). Appended before
  // Count to keep earlier profile IDs stable.
  QmmPrefillCoopmat16NaxM16BF16,
  // 288-WG coalesced R==64 vec2 Inkling-2 MessageGate post + coherent last-WG
  // RmsNormCastVec4 tail (N==1 and batch-4 N=2..8, 0-ULP bit-identical to
  // InklingMessageGatePostR64Vec2Sg32F32 + InklingRmsNormCastVec4Sg32BF16).
  // Appended before Count to keep earlier profile IDs stable.
  InklingMessageGatePostNormR64Vec2Sg32BF16,
  InklingMessageGatePostNormBatch4R64Vec2Sg32BF16,
  // Multi-token (2 <= N <= 4) Inkling MoE router vec4 sg32 with paired
  // 2-subgroup TopK folded into the last finishing workgroup via
  // split_ticket_buf (0-ULP bit-identical to ScoresBatch4 + TopK).
  // Appended before Count to keep earlier profile IDs stable.
  InklingMoeRouterFusedBatch4Vec4Sg32F32,
  // QmmQ4Top1's GEMV route: the softcap and top-1 pass over the bf16 logits
  // row the head GEMV wrote. Appended before Count.
  QmmVecQ4Top1LogitsBF16,
  // 2-rows/lane next-weight/scale-prefetched NVFP4 Group4 lanes-8 gather
  // (0-ULP bit-identical to GatherQmmNvfp4Group4L8S8BF16). Appended before Count.
  GatherQmmNvfp4Group4L8S8R2BF16,
  // Coalesced uvec2/uvec4 inline-decode Q4 group-64 bf16 batch-8 GEMV
  // (eliminates 32 live nibble registers; 0-ULP bit-identical to
  // QmmVecQ4WordSubgroupBF16). Appended before Count.
  QmmVecQ4Batch8W2InlineS8BF16,
  // 2-rows/lane next-weight/scale-prefetched MXFP4 Group4 lanes-8 gather
  // (0-ULP bit-identical to GatherQmmMxfp4Group4L8S8BF16). Appended before Count.
  GatherQmmMxfp4Group4L8S8R2BF16,
  // RADV-wave64-exact SwiGLU GEMV: SLOTS_PER_GROUP=32 (1024 lanes = 16 wave64s
  // exactly, no tail waste). Appended before Count.
  QmmVecQ4SwigluBF16R2S32W2Fast,
  // 1024-thread (32 subgroups, 64 cols/WG) upfront fast-tile-only Multi GEMV;
  // probe variant for RADV wave64 occupancy vs the shipped R2S16 build
  // (MLX_OMARCHY_MULTI_R2S32). Appended before Count.
  QmmVecQ4MultiSubgroupBF16R2S32W2UpfrontFast,
  // Workgroup-parallel and chunked row product (float) and int64/uint64
  // row reductions. Appended before Count so earlier profile ids stay stable.
  ReduceRowProdSingleF32,
  ReduceRowProdSingleF16,
  ReduceRowProdSingleBF16,
  ReduceRowProdChunkF32,
  ReduceRowProdChunkF16,
  ReduceRowProdChunkBF16,
  ReduceRowProdMergeF32,
  ReduceRowProdMergeF16,
  ReduceRowProdMergeBF16,
  ReduceRowI64Chunk,
  ReduceRowI64Merge,
  ReduceRowU64Chunk,
  ReduceRowU64Merge,
  // Integer small-k wide-row Partition and ArgPartition
  // (shaders/partition_smallk.comp, partition_smallk_arg.comp with
  // -DI32_IO=1 / -DU32_IO=1). Appended before Count so earlier ComputeKernel
  // profile ids stay stable.
  PartitionSmallKI32,
  PartitionSmallKU32,
  PartitionSmallKArgI32,
  PartitionSmallKArgU32,
  // Coalesced 2-D tiled + chunked column reduction for leading/middle-axis
  // int32, uint32, and bool reductions (shaders/reduce_col_int.comp). Appended
  // before Count so earlier ComputeKernel profile ids stay stable.
  ReduceColI32,
  ReduceColU32,
  ReduceColBoolSum,
  ReduceColAnyAllBool,
  ReduceColAnyAllU32,
  // Exact-row dense BF16 NT small-batch GEMV for 1 <= M <= 8 (MatmulVecBatch4BF16
  // and MatmulVecBatch8BF16 keep their earlier profile ids). Appended before Count
  // so earlier ComputeKernel profile ids stay stable.
  MatmulVecBatch1BF16,
  MatmulVecBatch2BF16,
  MatmulVecBatch3BF16,
  MatmulVecBatch5BF16,
  MatmulVecBatch6BF16,
  MatmulVecBatch7BF16,
  // InklingRelLogitsMask2DBF16 on raw relative states with InklingQkvrNorm's
  // rel-head ScaledL2Clip folded in (shaders/inkling_rel_logits_mask_2d.comp
  // -DREL_NORM=1, 32 lanes). Appended before Count so earlier ComputeKernel
  // profile ids stay stable.
  InklingRelLogitsMask2DNormBF16,
  // SdpaDecodeSingleMsOutgateBF16Hd128 for one Inkling sliding-attention
  // decode token from its raw q, k, v and rel projections, with the QKVR head
  // norm, the K/V short conv and the rel-logits mask computed in the dispatch
  // (shaders/sdpa_decode_single_ms_bf16_hd128.comp -DSDPA_SELFNORM=1,
  // fast::InklingConvSdpaDecode). Appended before Count so earlier
  // ComputeKernel profile ids stay stable.
  SdpaDecodeSingleMsSelfNormBF16Hd128,
  ReduceColChunkF32,
  ReduceColChunkF16,
  ReduceColChunkBF16,
  ReduceColCombineF32,
  ReduceColCombineF16,
  ReduceColCombineBF16,
  ReduceRowChunkBool,
  ReduceRowChunkI32,
  ReduceRowChunkU32,
  ReduceRowChunkAnyAllF32,
  ReduceRowChunkAnyAllF16,
  ReduceRowChunkAnyAllBF16,
  ReduceRowCombineI32,
  ReduceRowCombineU32,
  // Appended before Count so earlier ComputeKernel profile ids stay stable.
  ArgReduceChunkI32,
  ArgReduceChunkU32,
  ArgReduceChunkI64,
  ArgReduceChunkU64,
  ArgReduceCombineI32,
  ArgReduceCombineU32,
  ArgReduceCombineI64,
  ArgReduceCombineU64,
  // Inkling o_proj -> InklingPostAttnConvNorm fold at decode: the R2S4W2
  // batch-1 o_proj GEMV with the conv-norm split pass as a per-column
  // epilogue (qmm_vec.comp QMM_VEC_INKLING_CONVRES), the depth-attention
  // vec4 folds that form the split partials from the unscaled row
  // (APPLY_FOLD_RECOMPUTE), and the split pass's sum-of-squares alone
  // (SPLIT_SUMSQ) for a NormApply off the vec4 route. Appended before Count
  // so earlier ComputeKernel profile ids stay stable.
  QmmVecQ4WordSubgroupBF16R2S4W2FastB1ConvResEpi,
  DepthAttentionVec4ApplyFoldRecomputeSg32F32,
  DepthAttentionNormVec4ApplyFoldRecomputeSg32BF16,
  InklingPostAttnConvNormSplitSumSqSg32BF16,
  // Composition-exact fused Q/K norm+rope+KV-write+SDPA+outgate decode
  // kernel for HD=256 bf16 (shaders/sdpa_decode_native_rope.comp): replaces
  // FastRopeNorm* x2 + SdpaDecodeNativeOutgateBF16Hd256 bit-identically
  // (native f32-score composition + fast_rope_norm-comp prologue), unlike
  // the online-softmax fused kernel it supersedes. 256-lane workgroup,
  // 9 bindings, k_len <= 7168 (s_stream bound). Appended before Count so
  // earlier ComputeKernel ids stay stable.
  SdpaDecodeNativeRopeOutgateBF16Hd256,
  // fast_rms_norm_f32_vec4.comp -DBF16_IN=1: the f32 vec4 RMSNorm with a
  // packed-bf16 input row widened in-register (x << 16, the exact bits
  // the standalone Cast kernel emits). Folds AsType(bf16 -> f32) ->
  // RMSNorm into one dispatch, bit-identical. Appended before Count so
  // earlier ComputeKernel ids stay stable.
  FastRmsNormBF16InF32Vec4,
  // Inkling expert output GEMM -> InklingMoeCombine -> InklingPostMlpConvRes
  // fold at decode: the nvfp4 lanes-8 two-rows-per-lane gather, one subgroup
  // per index row, with the combine and the conv-res split pass as an
  // epilogue (gather_qmm_nvfp4_lanes.comp CMB_CONVRES).
  GatherQmmNvfp4L8S8R2ConvResEpiBF16,
  // SLOTS_PER_GROUP=19 (608-thread, 38 cols/WG) siblings of the G18G
  // decode picks: the qkv 3-member multi (UPFIFO layout) and the
  // resnorm mirror epilogue (RESNORM_VEC). Per-column reduction trees
  // stay inside one slot in both, so only the per-WG column count
  // changes: 0-ULP bit-identical by construction. Appended before
  // Count so earlier ComputeKernel ids stay stable.
  QmmVecQ4MultiSubgroupBF16R2S19W2Fast3w,
  QmmVecQ4ResNormBF16R2S19W2Vec,
  // f16 build of moe_reg_topk_renorm_bf16.comp (-DUSE_FP16): same fused
  // softmax+top-K+renorm fold for f16-activation MoE routers (qwen2_moe
  // family, argpartition on -probs -> descending inds via flags bit 2).
  // Appended before Count so earlier ComputeKernel ids stay stable.
  MoeRegTopkRenormF16,
  // Coalesced uvec2/uvec4 inline-decode Q4 group-64 bf16 batch-5/6/7 GEMV
  // (same kernel family as QmmVecQ4Batch8W2InlineS8BF16, 0-ULP bit-identical
  // to the QmmVecQ4WordSubgroupBatch{5,6,7}R2S8BF16 routes). Appended before
  // Count so earlier ComputeKernel ids stay stable.
  QmmVecQ4Batch5W2InlineS8BF16,
  QmmVecQ4Batch6W2InlineS8BF16,
  QmmVecQ4Batch7W2InlineS8BF16,
  // Workgroup-per-row long-axis 64-bit integer scans
  // (shaders/scan_suffix_rows_ops.comp with -DUSE_I64=1 / -DUSE_U64=1).
  // Appended before Count so earlier profile ids do not move.
  ScanRowsI64,
  ScanRowsU64,
  // Intel/ANV 8x16x16 f16 DPAS q4-g64-transposed prefill, f16 twin of
  // QmmPrefillIntelBF16 (shaders/qmm_intel_f16.comp; f16 x f16 -> f32,
  // 64 lanes = 2 subgroups, 16x32 tile). Appended before Count so
  // earlier ComputeKernel ids stay stable.
  QmmPrefillIntelF16,
  // f16 single-weight Q4 word GEMV with paired-word (uvec2) weight loads,
  // 8 cols/WG; 0-ULP to QmmVecQ4WordSubgroupF16 (same per-lane FMA order).
  // Appended before Count so earlier ComputeKernel ids stay stable.
  QmmVecQ4WordSubgroupF16R2S4W2,
  // f16 twin of GatherQmmQ4W2R2S8SwigluBF16 (gather_qmm_q4_w2_swiglu.comp
  // with -DUSE_FP16): fused GatherQMM(gate)+GatherQMM(up)+SwiGLU for f16
  // affine-q4 MoE decode. Appended before Count so earlier ids stay stable.
  GatherQmmQ4W2R2S8SwigluF16,
  // f16 multi decode GEMV widened to 8 slots (16 columns, 256-lane
  // workgroup) with the same per-slot row-pair accumulation chain as
  // R2S4W2. Appended before Count so earlier ids stay stable.
  QmmVecQ4MultiSubgroupF16R2S8W2,
  QmmPrefillIntelF16M32,
  // 2-D transposed convolution overlap-add gather
  // (shaders/conv_transpose2d_ola.comp): follows a single
  // [B * H_in * W_in, C_in] @ [C_in, C_out * Kh * Kw] float32 GEMM for
  // f16 inputs, arbitrary batch, strides, and kernel dilations. Appended
  // before Count so earlier ComputeKernel profile ids stay stable.
  ConvTranspose2dOlaF16,
  // fused_chain.comp with -DUSE_BF16 -DF32_INTERMEDIATES: bf16 store but
  // f32 intermediate registers, for chains closed by a narrowing
  // f32->bf16 AsType tail. Appended before Count so earlier profile
  // kernel ids do not move.
  FusedChainF32ToBF16,
  FusedChainF32ToBF16L128,
  // Single-dispatch online-softmax affine-q4 KV decode SDPA (HD=128,
  // SUBGROUPS=32, group_size 64) with optional additive bf16 mask and/or
  // attention sinks (sdpa_decode_online_q4.comp). Appended before Count.
  SdpaDecodeOnlineQ4MaskSinksSg32BF16Hd128,
  // EXL3 fused multi-row GEMV (fast::Exl3GemvMr;
  // shaders/exl3_gemv_mr.comp). Appended before Count so earlier
  // ComputeKernel ids stay stable.
  Exl3GemvMrF32,
  // EXL3 multi-row GEMV K-split partial + reduce pair
  // (shaders/exl3_gemv_mr_ksplit{,_reduce}.comp): the in_blocks loop is
  // partitioned over grid.y so wide-CU devices get in_split x more
  // workgroups. Appended before Count so earlier ids stay stable.
  Exl3GemvMrKsplitF32,
  Exl3GemvMrKsplitReduceF32,
  // W2 pipelined-load variants (QMM_W2_PIPE): appended before Count so
  // earlier ComputeKernel ids stay stable.
  QmmVecQ4ResNormVec4BF16R2S32W2FastD4096P2,
  // Single-dispatch online-softmax KVarN K4V2 decode SDPA (HD=128,
  // SUBGROUPS=32): packed 4-bit per-channel K tiles, 2-bit per-token V
  // tiles, dual-axis fp16 scales, rotated bf16 residual, in-kernel FWHT
  // q-rotate and output un-rotate (sdpa_decode_kvarn_k4v2.comp).
  // Appended before Count so earlier ComputeKernel ids stay stable.
  SdpaDecodeKvarnK4V2Sg32BF16Hd128,
  // SUBGROUPS=8 build of the same shader for occupancy-limited
  // devices; MLX_OMARCHY_KVARN_SDPA_SG picks the variant.
  SdpaDecodeKvarnK4V2Sg8BF16Hd128,
  SdpaDecodeKvarnK4V2Sg16BF16Hd128,
  // SealKV Phase 2 fused Split-K P1 decode SDPA (sdpa_decode_sealkv_p1.comp).
  SdpaDecodeSealKvQ4P1R1BF16Hd128,
  SdpaDecodeSealKvQ4P1R2BF16Hd128,
  SdpaDecodeSealKvQ4P1R4BF16Hd128,
  SdpaDecodeSealKvQ4P1R8BF16Hd128,
  SdpaDecodeSealKvQ8P1R1BF16Hd128,
  SdpaDecodeSealKvQ8P1R2BF16Hd128,
  SdpaDecodeSealKvQ8P1R4BF16Hd128,
  SdpaDecodeSealKvQ8P1R8BF16Hd128,
  SdpaDecodeSealKvK4V2P1R1BF16Hd128,
  SdpaDecodeSealKvK4V2P1R2BF16Hd128,
  SdpaDecodeSealKvK4V2P1R4BF16Hd128,
  SdpaDecodeSealKvK4V2P1R8BF16Hd128,
  // Appended to keep profile kernel ids stable: QMM_W2_PIPE twins of the
  // plain-W2 (non-upfront) G13C hot tiles — swiglu R2S19 (608 threads) and
  // resnorm-midSB R2S10 (320 threads). Same math, double-buffered loads.
  QmmVecQ4SwigluBF16R2S19W2FastP2,
  QmmVecQ4ResNormBF16R2S10W2VecFastP2,
  // SealKV Phase 2B: head_dim=256 Split-K P1 + P2 (Qwen3.5/Qwen4/Gemma-3).
  SdpaDecodeSplitMsP2BF16Hd256,
  SdpaDecodeSealKvQ4P1R1BF16Hd256,
  SdpaDecodeSealKvQ4P1R2BF16Hd256,
  SdpaDecodeSealKvQ4P1R4BF16Hd256,
  SdpaDecodeSealKvQ4P1R8BF16Hd256,
  SdpaDecodeSealKvQ8P1R1BF16Hd256,
  SdpaDecodeSealKvQ8P1R2BF16Hd256,
  SdpaDecodeSealKvQ8P1R4BF16Hd256,
  SdpaDecodeSealKvQ8P1R8BF16Hd256,
  SdpaDecodeSealKvK4V2P1R1BF16Hd256,
  SdpaDecodeSealKvK4V2P1R2BF16Hd256,
  SdpaDecodeSealKvK4V2P1R4BF16Hd256,
  SdpaDecodeSealKvK4V2P1R8BF16Hd256,
  // Two-segment build of the R4 split-K decode pass 1 (same .comp,
  // -DSDPA_SEG=1): the dispatch's block index is offset by a segment base
  // and the scratch per-head stride is the merged block count, so a
  // shared prefix and a private tail each run one pass-1 dispatch into
  // one scratch without a concat. Appended before Count.
  SdpaDecodeSplitP1SegR4BF16Hd128,
  // SealKV Phase 3: fused GPU block-mean + 4-bit offset quant +
  // residual subtraction + affine Q2/Q4/Q8 quantization.
  SealKvSealBlocksBF16,
  // Float16 twins of split-K single-query decode SDPA (same .comp shaders
  // with -DUSE_F16=1, unpackHalf2x16 / packHalf2x16, float32 accumulation).
  // Appended before Count.
  SdpaDecodeSplitP1R1F16Hd128,
  SdpaDecodeSplitP1R2F16Hd128,
  SdpaDecodeSplitP1R4F16Hd128,
  SdpaDecodeSplitP1R8F16Hd128,
  SdpaDecodeSplitP2F16Hd128,
  SdpaDecodeSplitP1R1F16Hd256,
  SdpaDecodeSplitP1R2F16Hd256,
  SdpaDecodeSplitP1R4F16Hd256,
  SdpaDecodeSplitP1R8F16Hd256,
  SdpaDecodeSplitP2F16Hd256,
  // Float16 twins of BF16 R2S16W2UpfrontFast / UpfrontFast3M multi-weight
  // Q4 g64 decode GEMV (same qmm_vec.comp, 0-ULP bit-exact). Appended before Count.
  QmmVecQ4MultiSubgroupF16R2S16W2UpfrontFast,
  QmmVecQ4MultiSubgroupF16R2S16W2UpfrontFast3M,
  // Dedicated 8-binding float16 Q4 g64 SwiGLU/GeGLU decode GEMV (0-ULP
  // twin of QmmVecQ4SwigluBF16R2S16W2Fast). Appended before Count.
  QmmVecQ4SwigluF16R2S16W2Fast,
  SdpaDecodeSplitQ4MsP1R1BF16Hd128,
  SdpaDecodeSplitQ4MsP1R2BF16Hd128,
  SdpaDecodeSplitQ4MsP1R3BF16Hd128,
  SdpaDecodeSplitQ4MsP1R4BF16Hd128,
  SdpaDecodeSplitQ4MsP1R8BF16Hd128,
  GatherQmmQ4W2R2S8WsumBF16,
  GatherQmmQ4W2R2S8WsumF16,
  SdpaCausalFlashCoopmat16BF16Hd256,
  SdpaCausalFlashCoopmat16F16Hd64,
  SdpaCausalFlashCoopmat16F16,
  SdpaCausalFlashCoopmat16F16Hd256,
  SdpaDecodeSplitQ8MsP1R1BF16Hd256,
  SdpaDecodeSplitQ8MsP1R2BF16Hd256,
  SdpaDecodeSplitQ8MsP1R4BF16Hd256,
  SdpaDecodeSplitQ8MsP1R8BF16Hd256,
  SdpaDecodeSplitQ4MsP1R1BF16Hd256,
  SdpaDecodeSplitQ4MsP1R2BF16Hd256,
  SdpaDecodeSplitQ4MsP1R4BF16Hd256,
  SdpaDecodeSplitQ4MsP1R8BF16Hd256,
  QmmPrefillQ4Coopmat16NaxV2M128K32F16,
  QmmPrefillQ8Coopmat16NaxV2M128K32F16,
  GatherQmmTileAffineQ4Coopmat16V2M64K32F16,
  GatherQmmTileAffineQ8Coopmat16V2M64K32F16,
  GatherQmmTileAffineQ4Coopmat16V2M128K32F16,
  GatherQmmTileAffineQ8Coopmat16V2M128K32F16,
  GatherQmmTileAffineQ4Coopmat16V2M64K32BF16,
  GatherQmmTileAffineQ8Coopmat16V2M64K32BF16,
  GatherQmmTileAffineQ4Coopmat16V2M128K32BF16,
  GatherQmmTileAffineQ8Coopmat16V2M128K32BF16,
  GatherQmmQ8W4R4S8BF16,
  GatherQmmQ8W4R4S8F16,
  QmmVecNvfp4Batch1F16,
  QmmVecNvfp4Batch2F16,
  QmmVecNvfp4Batch3F16,
  QmmVecNvfp4Batch4F16,
  QmmVecNvfp4Batch5F16,
  QmmVecNvfp4Batch6F16,
  QmmVecNvfp4Batch7F16,
  QmmVecNvfp4Batch8F16,
  QmmVecMxfp4Batch2F16,
  QmmVecMxfp4Batch3F16,
  QmmVecMxfp4Batch4F16,
  QmmVecMxfp4Batch5F16,
  QmmVecMxfp4Batch6F16,
  QmmVecMxfp4Batch7F16,
  QmmVecMxfp4Batch8F16,
  QmmVecMxfp8Batch1F16,
  QmmVecMxfp8Batch2F16,
  QmmVecMxfp8Batch3F16,
  QmmVecMxfp8Batch4F16,
  QmmVecMxfp8Batch5F16,
  QmmVecMxfp8Batch6F16,
  QmmVecMxfp8Batch7F16,
  QmmVecMxfp8Batch8F16,
  QmmPrefillNvfp4Coopmat16NaxV2M128K32BF16,
  QmmPrefillMxfp4Coopmat16NaxV2M128K32BF16,
  QmmPrefillMxfp8Coopmat16NaxV2M128K32BF16,
  QmmPrefillNvfp4Coopmat16NaxV2M128K32F16,
  QmmPrefillMxfp4Coopmat16NaxV2M128K32F16,
  QmmPrefillMxfp8Coopmat16NaxV2M128K32F16,
  GatherQmmWord2F16,
  GatherQmmTileNvfp4Coopmat16V2M128K32F16,
  GatherQmmTileMxfp4Coopmat16V2M128K32F16,
  GatherQmmTileMxfp8Coopmat16V2M128K32F16,
  QmmVecWordSubgroupF16Q8G128,
  QmmVecQ8G128Batch2F16,
  QmmVecQ8G128Batch3F16,
  QmmVecQ8G128Batch4F16,
  QmmVecQ8G128Batch5F16,
  QmmVecQ8G128Batch6F16,
  QmmVecQ8G128Batch7F16,
  QmmVecQ8G128Batch8F16,
  Int8MatmulS8Coop16V2Op,
  GatherInt8MatmulS8Coop16V2Op,
  // Two-level multi-workgroup parallel long-row float sum scan
  // (shaders/scan_suffix_rows_chunk.comp). Appended before Count so earlier
  // ComputeKernel profile ids stay stable.
  ScanRowsBlockSumF32,
  ScanRowsBlockSumF16,
  ScanRowsBlockSumBF16,
  ScanRowsBlockEmitF32,
  ScanRowsBlockEmitF16,
  ScanRowsBlockEmitBF16,
  Int8MatmulS8Coop16V2RawF32Op,
  Int8MatmulGemvBatch1Op,
  Int8MatmulGemvBatch2Op,
  Int8MatmulGemvBatch3Op,
  Int8MatmulGemvBatch4Op,
  Int8MatmulGemvBatch5Op,
  Int8MatmulGemvBatch6Op,
  Int8MatmulGemvBatch7Op,
  Int8MatmulGemvBatch8Op,
  GatherInt8MatmulGemvOp,
  QmmPrefillCoopmatF16Q2,
  QmmPrefillCoopmatBF16X32Q2,
  QmmPrefillCoopmatF16Q3,
  QmmPrefillCoopmatBF16X32Q3,
  QmmPrefillCoopmatF16Q6,
  QmmPrefillCoopmatBF16X32Q6,
  QmmPrefillQ2Coopmat16NaxV2M128K32F16,
  QmmPrefillQ3Coopmat16NaxV2M128K32F16,
  QmmPrefillQ6Coopmat16NaxV2M128K32F16,
  QmmPrefillQ2Coopmat16NaxV2M128K32BF16,
  QmmPrefillQ3Coopmat16NaxV2M128K32BF16,
  QmmPrefillQ6Coopmat16NaxV2M128K32BF16,
  QuantizeInt8ActSgF32Op,
  QuantizeInt8ActSgF16Op,
  QuantizeInt8ActSgBF16Op,
  // 8x16x16 bf16 Q2/Q3/Q6 prefill (shaders/qmm_intel_q236_bf16.comp).
  // Appended before Count so earlier ComputeKernel ids stay stable.
  QmmPrefillIntelQ2BF16,
  QmmPrefillIntelQ3BF16,
  QmmPrefillIntelQ6BF16,
  // 6-bit word-per-lane bit-stream decode (shaders/gather_qmm_word.comp -DSTREAM_BITS=6).
  // Appended before Count so earlier ComputeKernel ids stay stable.
  GatherQmmWordQ6BF16,
  GatherQmmWordQ6F16,
  // Vectorized vec4-state + uvec2-Q/K native-GQA recur32 GDN prefill/verify
  // (shaders/gated_delta_prefill_recur32.comp -DVEC4_GQA=1).
  // Appended before Count so earlier ComputeKernel ids stay stable.
  GatedDeltaPrefillRecur32Vec4BF16,
  // QMM_W2_PIPE twin of the 256-lane serial fast tile (same defines
  // plus -DQMM_W2_PIPE): primes iteration 0's loads, then issues
  // wi_+1's weight/scale/bias/x loads before wi_'s fma block.
  // 0-ULP by construction. Appended before Count.
  QmmVecQ4ResNormBF16R2S8W2VecFastP2,
  // f16 build of the 8x8x8 coopmat sorted-expert affine prefill tile
  // (shaders/gather_qmm_tile_affine_coopmat8.comp -DUSE_FP16=1), for devices
  // advertising {F16, F16, F32} 8x8x8 coopmat. Appended before Count.
  GatherQmmTileAffineCoopmat8F16,
  // Row-blocked sorted-expert affine Q4 gather prefill
  // (shaders/gather_qmm_q4_w2_rows.comp): 3 sorted rows x 4 columns per
  // subgroup, each weight quad decoded once per block. Bit-identical to
  // GatherQmmQ4W2R4S8{BF16,F16}. Appended before Count.
  GatherQmmQ4W2RowsT3C4BF16,
  GatherQmmQ4W2RowsT3C4F16,
  // Expert-aligned builds of the coopmat8 affine tile (-DEXPERT_ALIGNED=1):
  // workgroup j runs the per-expert 32-row chunks that start in rows
  // [32j, 32j + 32), so a chunk never straddles two experts. Same
  // per-element bits as the fixed-block builds. Appended before Count.
  GatherQmmTileAffineCoopmat8ExpBF16,
  GatherQmmTileAffineCoopmat8ExpF16,
  // 8x16x16 bf16 Q8 prefill (shaders/qmm_intel_q236_bf16.comp -DQBITS=8).
  // Appended before Count so earlier ComputeKernel ids stay stable.
  QmmPrefillIntelQ8BF16,
  // QMM_W2_PIPE twin of the plain-W2 R2S8W2 fast word tile
  // (QmmVecQ4WordSubgroupBF16R2S8W2FastP2): identical geometry and fma
  // order, double-buffered weight/scale/bias/x loads. Appended before
  // Count so earlier ComputeKernel ids stay stable.
  QmmVecQ4WordSubgroupBF16R2S8W2FastP2,
  // 32-row m-tile twin of QmmPrefillIntelBF16 (qmm_intel_bf16.comp
  // -DTILE_M=32): each subgroup owns two 8-row blocks, halving grid
  // passes over the weight tensor for matrix_m % 32 == 0 calls. Same
  // operands and K-order accumulation -> bit-identical output.
  // Appended before Count so earlier ComputeKernel ids stay stable.
  QmmPrefillIntelBF16M32,
  // W2 twin of the 512-lane R2S16 word tile (qmm_vec.comp -DQMM_W2=1):
  // same 32 cols/WG geometry and per-lane FMA chain, uvec2 weight loads
  // -> bit-identical output.
  // Appended before Count so earlier ComputeKernel ids stay stable.
  QmmVecQ4WordSubgroupBF16R2S16W2,
  // QMM_W2_PIPE twin of the 1024-lane R2S32W2 fast swiglu tile
  // (QmmVecQ4SwigluBF16R2S32W2FastP2): identical geometry and fma order,
  // double-buffered weight/scale/bias/x loads on the serial fast-tile loop.
  // Appended before Count so earlier ComputeKernel ids stay stable.
  QmmVecQ4SwigluBF16R2S32W2FastP2,
  // -DSDPA_SHUFFLE_P=1 twins of the Wave 9H single-ms decode kernels
  // (shaders/sdpa_decode_single_ms_bf16_hd128.comp): the value phase reads
  // each key's exp score with subgroupShuffle(p, kk & 31) instead of the s_p
  // shared array + its workgroup barrier, which is only correct where each
  // warp IS a 32-lane subgroup (pinned). sdpa_shuffle_p_default_part (device.h)
  // selects these: default-on on BMG, opt-in via MLX_OMARCHY_SDPA_SHUFFLE_P=1,
  // kill-switch =0, never on llvmpipe or subgroup_size != 32.
  // Appended before Count so earlier ComputeKernel ids stay stable.
  SdpaDecodeSingleMsShufflePBF16Hd128,
  SdpaDecodeSingleMsOutgateShufflePBF16Hd128,
  SdpaDecodeSingleMsSelfNormShufflePBF16Hd128,
  // Row-batch twins of the single-ms decode kernels: gy carries the row
  // index (q_len==1 decode), per-row operand bases come from
  // batch_strides[7] appended to Params (sdpa_decode_single_ms_bf16_hd128
  // .comp -DSDPA_ROWS=1). Rows in one dispatch share k_len - the caller
  // groups by (end, rot_idx, S). Bit-exact per row vs B single dispatches.
  // Appended before Count so earlier ComputeKernel ids stay stable.
  SdpaDecodeSingleMsRowsBF16Hd128,
  SdpaDecodeSingleMsRowsShufflePBF16Hd128,
  // 64-row nvfp4 twin of the V2 gather tile: half the accumulators per subgroup
  // (fewer GPRs, more resident workgroups per core). Same K order per cell.
  // Appended before Count so earlier ComputeKernel ids stay stable.
  GatherQmmTileNvfp4Coopmat16V2M64K32BF16,
  // K=64 twin of the 64-row nvfp4 tile: half the barriers per K, uvec4 weight
  // loads. Appended before Count so earlier ComputeKernel ids stay stable.
  GatherQmmTileNvfp4Coopmat16V2M64K64BF16,
  // Large-tile twins of QmmPrefillIntelBF16M32 (shaders/qmm_intel_bf16_big.comp):
  // 128x128 (512 lanes) and 256x128 (1024 lanes) output tiles per workgroup.
  // Same operands and K-order accumulation -> bit-identical output.
  QmmPrefillIntelBF16T128,
  QmmPrefillIntelBF16T256,
  // 16x64-tile build of the same shader (SG_M=1, SG_N=4, BPS=2, NB=1): serves the
  // ragged (matrix_m % 16 != 0) tail calls; bit-identical to the 32x32 / Xe builds.
  QmmPrefillIntelBF16S16,
  // GatedDeltaPrefillBF16 built with -DLEGACY_PRODUCTS (each dot product formed
  // inside its chain stage): the MLX_OMARCHY_GDN_PREFILL_LEGACY=1 fallback.
  GatedDeltaPrefillLegacyBF16,
  // 64-row twin of the dense Q4 V2 NAX qmm tile: half the accumulators per
  // subgroup (fewer GPRs, more resident workgroups per core, no wasted rows at
  // M <= 64). Same K order per cell. Appended before Count so earlier
  // ComputeKernel ids stay stable.
  QmmPrefillQ4Coopmat16NaxV2M64K32BF16,
  // Large-tile twins of MatmulBF16CoopmatXe16 (shaders/matmul_coopmat_xe16_big.comp):
  // 128x128 (512 lanes) and 256x128 (1024 lanes) output tiles; bit-identical output.
  MatmulBF16CoopmatXe16T128,
  MatmulBF16CoopmatXe16T256,
  // TILE_K=64 build of the NAX V2 q4 bf16 prefill kernel: same per-16-k
  // accumulation order as the K32 build, so output bits are identical;
  // only the staged-K step (and with it the barrier count) changes.
  // Opt-in via MLX_OMARCHY_QMM_NAX_V2_K64=1 (see primitives.cpp).
  // Appended before Count so earlier ComputeKernel ids stay stable.
  QmmPrefillQ4Coopmat16NaxV2M128K64BF16,
  // Software-pipelined build of the NAX V2 q4 bf16 prefill kernel
  // (shaders/qmm_prefill_coopmat16_nax_v2_pipe_bf16.comp): the K loop
  // stages 16 k-elems per step into double buffers so the next step's
  // global loads + dequant overlap the current step's coopmat compute.
  // Same per-16-k accumulation order as the K32 build -> 0-ULP. LDS
  // 28,672 B <= 32 KiB, so 2 workgroups/CU is kept on 64 KiB-LDS CUs.
  // Opt-in via MLX_OMARCHY_QMM_NAX_V2_PIPE=1 (see primitives.cpp).
  // Appended before Count so earlier ComputeKernel ids stay stable.
  QmmPrefillQ4Coopmat16NaxV2M128K32PipeBF16,
  // 8-row-per-subgroup NVFP4 W2 decode (gather_qmm_fp4_w2.comp ROWS_PER_SG=8):
  // doubles cols/WG vs R4S8; Inkling down_proj N=2304 is an exact 36-WG tile.
  // Opt-in G17C down-only via MLX_OMARCHY_GATHER_FP4_DOWN_R8. Appended before
  // Count so earlier ComputeKernel ids stay stable.
  GatherQmmNvfp4W2R8S8BF16,
  // Grouped duplicate-expert 8-bit affine gathered matvec with 0-alloca
  // scalar-register lane_sum4_reg butterfly (gather_qmm_q8_w4_group4.comp).
  // Opt-in via MLX_OMARCHY_GATHER_QMM_Q8_GROUP4=1. Appended before Count.
  GatherQmmQ8W4Group4BF16,
  GatherQmmQ8W4Group4F16,
  // F16 twin of QmmVecQ4WordSubgroupBF16R2S32W2 (64 cols/WG, 1024 lanes,
  // wide lm_head GEMV). Same per-lane FMA order -> 0-ULP.
  // Appended before Count so earlier ComputeKernel ids stay stable.
  QmmVecQ4WordSubgroupF16R2S32W2,
  // 512-lane RMSNorm-epilogue twin of the pipelined D4096 ResNormVec4 tile
  // (QmmVecQ4ResNormVec4BF16R2S32W2FastD4096P3): identical QMM_W2_PIPE dot
  // loop to ...D4096P2, plus QMM_RESNORM_D4096_512T so the last-workgroup
  // norm runs on 512 lanes with 1 uvec4/thread instead of 256 lanes x 2
  // uvec4. The epilogue's different f32 reduction order (8-term/16-partial
  // vs P2's 16-term/8-partial) is not bit-exact
  // (~1 bf16 ULP on a fraction of rows); env opt-in only, unverified on
  // lavapipe. Appended before Count so earlier ComputeKernel ids stay
  // stable.
  QmmVecQ4ResNormVec4BF16R2S32W2FastD4096P3,
  // RADV GFX1201 (RDNA4) Q4 128x128x32 coopmat16 prefill kernels
  // (shaders/qmm_prefill_coopmat16_nax_v2_radv.comp): 20,480 B LDS (3 WGs/CU,
  // 2-way bank-conflict-free stride 36), packed uint32 sX/sW staging with
  // ubyte0..3 Q4 extraction, unbranched WMMA loop, and 64-K scale/bias reuse.
  // 0-ULP bit-exact to QmmPrefillQ4Coopmat16NaxV2M128K32{F16,BF16} on RADV
  // GFX1201. Appended before Count so earlier ComputeKernel ids stay stable.
  QmmPrefillQ4Coopmat16NaxV2M128K32RadvF16,
  QmmPrefillQ4Coopmat16NaxV2M128K32RadvBF16,
  // Fused MoE down-projection GatherQMM(Q4, gs=64, m==1, bf16) + weighted
  // combine + optional MoeSharedResidual (flags & 32) + optional HcInject
  // (flags & 64). 128 threads (2 rows/sg x 4 sg = 8 cols/WG), zero shmem,
  // zero barriers, 0-ULP bit-identical to the unfused GatherQmmQ4W2R4S8BF16 +
  // InklingMoeCombine + MoeSharedResidual + HcInject chain. Appended before
  // Count so earlier ids stay stable.
  GatherQmmQ4W2R2S4MoeEpiBF16,
  // Fused bf16-weight Qwen4 MoE router linear + top-K + softmax in one
  // dispatch via split_ticket_buf last-WG handoff (0-ULP bit-identical to
  // Qwen4RouterScoresF32 Mode 1 + MoeRegTopkRenormBF16 Mode 1).
  // Appended before Count so earlier ids stay stable.
  Qwen4RouterFusedTopkRenormBF16,
  // Grouped duplicate-expert affine 4-bit (g32/g64/g128) gather matvec for
  // multi-token decode / speculative verify (reuses GatherQmmExpertGroup4,
  // cnt in 1..4 tokens per expert group, 0-ULP bit-exact to
  // GatherQmmQ4W2R4S8{BF16,F16}). Appended before Count.
  GatherQmmQ4W2Group4BF16,
  GatherQmmQ4W2Group4F16,
  // RADV GFX1201 (RDNA4) expert-aligned Q4 16x16x16 coopmat16 affine MoE
  // prefill kernels (shaders/gather_qmm_tile_affine_coopmat16_v2_radv.comp):
  // WIN = TILE_M / 2 expert-aligned chunk partitioning (eliminates fixed-tile boundary
  // splits across experts), 15,872 B LDS (TM=64) / 20,480 B LDS (TM=128),
  // 2-way bank-conflict-free stride 36, packed uint32 sX/sW staging, 1x8
  // (TM=64) / interleaved 2x4 (TM=128) subgroup layouts, and branchless
  // clamped-X 64-K scale/bias reuse. 0-ULP bit-exact to
  // GatherQmmTileAffineQ4Coopmat16V2M{64,128}K32{F16,BF16}. Appended before
  // Count so earlier ComputeKernel ids stay stable.
  GatherQmmTileAffineQ4Coopmat16V2M64K32RadvF16,
  GatherQmmTileAffineQ4Coopmat16V2M128K32RadvF16,
  GatherQmmTileAffineQ4Coopmat16V2M64K32RadvBF16,
  GatherQmmTileAffineQ4Coopmat16V2M128K32RadvBF16,
  // 2-bit Lloyd-Max LM-head screen GEMV (shaders/lmhead_q2_screen.comp,
  // fast::lmhead_q2_screen): one lane per vocab row, no subgroup ops or
  // shmem - screening scores feed a candidate set + exact rescore; the
  // op is opt-in only (no production call site defaults to it).
  // Appended before Count so earlier ComputeKernel ids stay stable.
  LmHeadQ2ScreenF32,
  SdpaDecodeSplitQ8MsP1R8Stage64BF16Hd256,
  QmmVecQ2WordSubgroupF32ConstF16,
  QmmVecQ2WordSubgroupF32ConstBF16,
  // 256-thread (8 cols/WG) R1 sibling of the qkv 3-member Fast3w multi
  // decode kernel: same UPFIFO+MULTI_3W code path and in-slot
  // per-column reduction tree as R2S8W2Fast3w, so 0-ULP bit-identical;
  // halves per-lane register state and doubles the WG grid (16 -> 8
  // cols/WG). Env-gated probe (MLX_OMARCHY_MULTI_3W_R1S8).
  // Appended before Count so earlier ComputeKernel ids stay stable.
  QmmVecQ4MultiSubgroupBF16R1S8W2Fast3w,
  // 128-thread (4 cols/WG) R2 sibling of the qkv 3-member Fast3w multi
  // decode kernel: same UPFIFO+MULTI_3W code path and in-slot
  // per-column reduction tree as R2S8W2Fast3w, so 0-ULP bit-identical;
  // keeps R2 per-lane work while doubling the WG grid (8 -> 4 cols/WG).
  // Env-gated probe (MLX_OMARCHY_MULTI_3W_R2S4).
  // Appended before Count so earlier ComputeKernel ids stay stable.
  QmmVecQ4MultiSubgroupBF16R2S4W2Fast3w,
  // Row-layout twins of IndexerScore{BF16,F32}: one query row per workgroup,
  // each key read once for four heads. Opt-in
  // (MLX_OMARCHY_INDEXER_SCORE_ROW=1). Appended before Count so earlier
  // ComputeKernel ids stay stable.
  IndexerScoreRowBF16,
  IndexerScoreRowF32,
  // Lane-split LogSumExp for long rows (logsumexp_lanes.comp): bit-identical
  // to LogSumExp*, 256 serial lanes spread over many workgroups. Appended
  // before Count so earlier ComputeKernel ids stay stable.
  LogSumExpLanesMaxF32,
  LogSumExpLanesMaxF16,
  LogSumExpLanesMaxBF16,
  LogSumExpLanesSumF32,
  LogSumExpLanesSumF16,
  LogSumExpLanesSumBF16,
  LogSumExpLanesMergeF32,
  LogSumExpLanesMergeF16,
  LogSumExpLanesMergeBF16,
  // GatedDeltaDecodeConvNormBF16PfGqa with the conv taps of q, k and v loaded
  // in one burst (gated_delta_decode_perrow_pf.comp -DGDN_CONV_BURST4), four
  // taps only, bit-identical. Appended before Count so earlier ComputeKernel
  // ids stay stable.
  GatedDeltaDecodeConvNormBF16PfGqaBurst,
  // The burst build with thirty-two state words in flight per round trip in
  // both walks (-DGDN_PF_WIDE -DGDN_NO_STATE_TILE), bit-identical. Appended
  // before Count so earlier ComputeKernel ids stay stable.
  GatedDeltaDecodeConvNormBF16PfGqaBurstWide,
  // GatedDeltaPrefillBF16 with any number of (k, v, beta) steps per query
  // token (Gated DeltaProduct) and a rectangular state, at Dk = 128 and 64
  // (shaders/gated_delta_prefill.comp -DPRODUCT). Appended before Count so
  // earlier ComputeKernel ids stay stable.
  GatedDeltaProductBF16,
  GatedDeltaProductK64BF16,
  // K-slab variant of Exl3GemvMrF32 (exl3_gemv_mr.comp -DEXL3_KSLAB=1,
  // exl3_kslab.h). Appended before Count so kernel ids stay stable.
  Exl3GemvMrKslabF32,
  // Fused post-norm + residual add + pre-norm
  // (rms_norm_sandwich.comp; fast::RMSNormSandwich).
  RmsNormSandwichBF16,
  // Tiled SDPA backward and its sliding window (upstream #5214): the tile
  // accumulate and the training forward's window mask. Appended before Count
  // so kernel ids stay stable.
  SdpaVjpAccumF32,
  SdpaVjpWindowMaskF32,
  // Hypot (elementwise.comp -DHYPOT_ONLY).
  ElementwiseHypotF32,
  ElementwiseHypotF16,
  ElementwiseHypotBF16,
  // PLAIN_KV twins of the KV_HEADS=1 Q_CHUNK=8 causal flash kernels
  // (shaders/sdpa_prefill_flash_causal_coopmat.comp): K and V read with plain
  // indexing, bit-identical. Appended before Count so kernel ids stay stable.
  SdpaCausalFlashCoopmatBF16Qchunk8PlainKv,
  SdpaCausalFlashCoopmatBF16Qchunk8TailPlainKv,
  SdpaCausalFlashCoopmatBF16Qchunk8RsPlainKv,
  SdpaCausalFlashCoopmatBF16Qchunk8RsTailPlainKv,
  // norm_add_norm.comp: RMSNorm + residual add (+ next RMSNorm) in one dispatch.
  NormAddBF16,
  NormAddNormBF16,
  // WB #386: eight-agent 8x8 cooperative prefix, private tail, split merge.
  SdpaDecodeSharedPrefix,
  SdpaDecodePrivateTailHd64R4,
  SdpaDecodePrivateTailHd128R3,
  SdpaDecodePrivateTailHd128R4,
  SdpaDecodeSharedMergeHd64,
  ScanRowsInterleavedI32,
  ScanRowsInterleavedU32,
  // Split-K pass 1 at head width 256 for 8 query heads per key-value head
  // with 4, 2 or 1 of them a workgroup (sdpa_decode_split_p1.comp
  // -DSPLIT_SHARE), bit-identical to SdpaDecodeSplitP1R8BF16Hd256. Appended
  // before Count so earlier ComputeKernel ids stay stable.
  SdpaDecodeSplitP1R8By4BF16Hd256,
  SdpaDecodeSplitP1R8By2BF16Hd256,
  SdpaDecodeSplitP1R8By1BF16Hd256,
  // qmm_vec.comp -DQMM_VEC_HC_INJECT: the one-row Q4 g64 bf16 projection
  // with fast::HcInject as a per-column epilogue, on the plain 2x4 column
  // (the G17C pick) and on the R2S4W2 fast batch-1 column. 0-ULP to the
  // projection + HcInjectBF16. Appended before Count so kernel ids stay
  // stable.
  QmmVecQ4WordSubgroupBF16B1HcInjectEpi,
  QmmVecQ4WordSubgroupBF16R2S4W2FastB1HcInjectEpi,
  // Lean-4-certified 3-stage decoupled parallel Schur-Euler WY Gated
  // DeltaProduct (R = 3) cooperative-matrix prefill (C = 8, M = 24 = 3x8,
  // shaders/gated_delta_product_wy.comp, proofs/SchurEulerWy.lean).
  // Appended before Count so earlier ComputeKernel ids stay stable.
  GatedDeltaProductWyPrepBF16,
  GatedDeltaProductWyScanBF16,
  GatedDeltaProductWyOutBF16,
  GatedDeltaProductWyPrepK64BF16,
  GatedDeltaProductWyScanK64BF16,
  GatedDeltaProductWyOutK64BF16,
  // Two query rows per lane; same 32-row grid as SdpaPrefillFlashBF16Hd128.
  SdpaPrefillFlashBF16Hd128Reuse,
  // BEY-02: 1024-thread (32 subgroups, 64 cols/WG) mid-loop scale/bias
  // lm_head variant (SLOTS_PER_GROUP=32 + QMM_Q4_MIDSB + QMM_WORD_BATCH1,
  // no W2_UPFRONT — the lowreg body issues scale/bias loads between the
  // xa and xb quads so xb's FMAs hide their latency; 0-ULP vs the plain
  // lowreg body). Appended before Count so earlier ComputeKernel ids
  // stay stable.
  QmmVecQ4WordSubgroupBF16R2S32W2FastMidsbB1,
  // Composed attention only. Existing kernel IDs stay stable.
  SdpaAddBiasF32,
  SdpaAddBiasF16,
  SdpaAddBiasBF16,
  // Load-ahead twins of the K64 FullM / ShiftM prefill tiles (qmm_coopmat.comp
  // -DA_AHEAD), bit-identical. Appended before Count so earlier ComputeKernel
  // ids stay stable.
  QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64FullMAhead,
  QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64ShiftMAhead,
  QmmPrefillCoopmatSG4BF16X32FullNLdsPadK64FullMAhead,
  QmmPrefillCoopmatSG4BF16X32FullNLdsPadK64ShiftMAhead,
  // The same for the N1 (RASTER_GM=1) tiles.
  QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64FullMN1Ahead,
  QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64ShiftMN1Ahead,
  // The fused SwiGLU tiles with plain activation reads.
  QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64SwigluAhead,
  QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64SwigluShiftMAhead,
  // Head select for float32 ArgPartition, kth < 512, rows of 8193 to 2^20
  // (shaders/argpartition_head.comp, MLX_OMARCHY_ARGPARTITION_HEAD=1): the
  // first kth + 1 indices of the stable argsort, in 4 dispatches where the wide
  // radix sort takes 12. Appended before Count so kernel ids stay stable.
  ArgPartitionHeadF32,
  // Full-rate {F16, F16, F32} 8x8x8 coopmat dense Q4 prefill builds for
  // bf16-hybrid models on Apple M1-family GPUs (G13C/G13D/G13G).
  // Appended before Count so earlier ComputeKernel ids stay stable.
  QmmPrefillCoopmatSG4BF16F16C8FullNLdsPadK64,
  QmmPrefillCoopmatSG4BF16F16C8FullNLdsPadK64FullM,
  QmmPrefillCoopmatSG4BF16F16C8FullNLdsPadK64ShiftM,
  QmmPrefillCoopmatSG8BF16F16C8FullNLdsPadK64,
  QmmPrefillCoopmatSG8BF16F16C8FullNLdsPadK64FullM,
  QmmPrefillCoopmatSG8BF16F16C8FullNLdsPadK64ShiftM,
  QmmPrefillCoopmatSG8BF16F16C8FullNLdsPadK64FullMN1,
  QmmPrefillCoopmatSG8BF16F16C8FullNLdsPadK64ShiftMN1,
  // {F16, F16, F32} 8x8x8 coopmat sorted-expert affine gather_qmm prefill
  // for bf16-in/bf16-out models on Apple M1-family parts (G13C/G13D).
  // Appended before Count so earlier ComputeKernel ids stay stable.
  GatherQmmTileAffineCoopmat8BF16AsF16,
  GatherQmmTileAffineCoopmat8ExpBF16AsF16,
  // A-b probe twin of CastBF16F32 (cast_vec.comp): widens four packed
  // bf16 words per iteration via one uvec2 load + one vec4 store,
  // 0-ULP bit-identical; selected only under MLX_OMARCHY_CAST_V4=1.
  // Appended before Count so earlier ComputeKernel ids stay stable.
  CastBF16F32V4,
  Count,
};

struct ComputeBinding {
  VkBuffer buffer;
  VkDeviceSize offset;
  VkDeviceSize range;
  // Owning VulkanBuffer for batch stamping; null for placeholder slots.
  // A dispatch binds buffers that no add_temporary recorded (plain input
  // and output arrays), and an unstamped buffer whose array dies before
  // the batch drains would be recycled or destroyed while the queued
  // commands still reference it.
  const void* owner{nullptr};
  // Dependency-tracked byte window [tracked_offset, tracked_end). A zero
  // tracked_end keeps the bound [offset, offset+range) window.
  // binding(array) narrows it to the view's own element span so disjoint
  // views of one allocation do not collide in the tracker; the
  // descriptor still covers the allocation.
  VkDeviceSize tracked_offset{0};
  VkDeviceSize tracked_end{0};
};

struct ComputeParams {
  uint32_t count{0};
  uint32_t operation{0};
  uint32_t lhs_size{0};
  uint32_t rhs_size{0};
  uint32_t reduce_size{0};
  uint32_t output_size{0};
  uint32_t lhs_offset{0};
  uint32_t rhs_offset{0};
  uint32_t output_offset{0};
  uint32_t aux_size{0};
  uint32_t aux_offset{0};
  uint32_t matrix_m{0};
  uint32_t matrix_n{0};
  uint32_t matrix_k{0};
  // Elementwise-style broadcast transport selector: 0 keeps the inline
  // push-constant arrays; nonzero carries the collapsed rank and reads
  // [extents | lhs strides | rhs strides] from the axis-metadata
  // storage buffer (the reduce_general.comp binding-3 convention).
  // Matmul reuses the field as its inner-matrix K.
  // Matmul flag bits: 1 = rhs transposed, 2 = bias c used,
  // 4 = lhs transposed. Batch routing is data-driven: dims is the batch
  // axis count, shape[] the batch extents, and in_strides/out_strides[]
  // the per-operand batch strides in elements (0 = broadcast axis). The
  // shader unravels workgroup z over shape[] and offsets each operand.
  uint32_t flags{0};
  float alpha{1.0f};
  float beta{0.0f};
  // Broadcast rank for elementwise kernels; batch axis count for Matmul
  // kernels (0 for rank-2).
  uint32_t dims{0};
  uint32_t shape[4]{};
  uint32_t in_strides[4]{};
  uint32_t out_strides[4]{};
  // Matmul inner-matrix gaps in elements: the stored row stride, or the
  // stored column stride under the transposed flag. Dense operands
  // carry the natural gap; a cache slice carries its row gap and skips
  // materialization.
  uint32_t lhs_gap{0};
  uint32_t rhs_gap{0};
  // Per-buffer row stride in elements for non-contiguous operands
  // (the SdpaPrefillFlashBF16Hd128 kernel reads these for H3-style
  // transpose views of Q/K/V; zero / default for contiguous inputs).
  uint32_t q_rowstride{0};
  uint32_t k_rowstride{0};
  uint32_t v_rowstride{0};
  uint32_t o_rowstride{0};
  uint32_t q_headstride{0};
  uint32_t k_headstride{0};
  uint32_t v_headstride{0};
  uint32_t q_batchstride{0};
  uint32_t k_batchstride{0};
  uint32_t v_batchstride{0};
};

class ComputeRuntime {
 public:
  ComputeRuntime(
      VkDevice device,
      uint32_t binding_limit,
      uint32_t subgroup_size,
      uint32_t required_subgroup_size,
      bool subgroup_size_16_admitted,
      bool subgroup_size_32_admitted,
      bool subgroup_size_64_admitted,
      bool subgroup_size_32_wide_admitted,
      uint32_t subgroup_size_32_admitted_max_wg,
      bool subgroup_size_fixed_32 = false);
  ~ComputeRuntime();

  ComputeRuntime(const ComputeRuntime&) = delete;
  ComputeRuntime& operator=(const ComputeRuntime&) = delete;

  VkPipeline pipeline(ComputeKernel kernel);
  VkPipeline pipeline(
      const std::string& cache_key,
      std::span<const uint32_t> spirv);
  // Dynamic pipeline with an explicit entry point and specialization
  // constants: clspv-produced modules name their entry after the kernel
  // and drive the workgroup size from spec constants 0..2. The cache key
  // must already distinguish the specialization values.
  VkPipeline pipeline(
      const std::string& cache_key,
      std::span<const uint32_t> spirv,
      const std::string& entry_name,
      const VkSpecializationInfo* spec);
  VkPipelineLayout pipeline_layout() const {
    return pipeline_layout_;
  }
  // Storage-buffer binding slots available to any dispatch on this device:
  // the backend budget clamped by what the physical device reports. A kernel
  // needing more must refuse by name; kComputeBindingFloor is the minimum a
  // spec-conformant device reports, so slots up to the floor always exist.
  uint32_t binding_limit() const {
    return binding_limit_;
  }
  VkDescriptorSetLayout descriptor_layout() const {
    return descriptor_layout_;
  }
  // True when this runtime was built for push descriptors
  // (MLX_OMARCHY_PUSH_DESCRIPTORS=1 with VK_KHR_push_descriptor resolved):
  // the descriptor layout carries PUSH_DESCRIPTOR_BIT, so no set may be
  // allocated from it and every dispatch must push.
  bool push_descriptors() const {
    return push_descriptors_;
  }
  // Per-binding access of a built pipeline, reflected from the SPIR-V
  // NonWritable/NonReadable member decorations (GLSL readonly/writeonly).
  // Bit i of read_mask/write_mask set = binding i may be read/written; an
  // undecorated or unknown binding is read+write (conservative).
  // reads_grid_size: the module reads gl_NumWorkGroups (BuiltIn
  // NumWorkgroups), so it can stride over a clamped grid; true when unknown.
  struct BindingAccess {
    uint32_t read_mask{~0u};
    uint32_t write_mask{~0u};
    bool reads_grid_size{true};
  };
  BindingAccess binding_access(VkPipeline pipeline);

  // Drop ownership of Vulkan pipeline/layout handles without calling
  // vkDestroy* so teardown can free the host object while keeping handles
  // alive alongside an unretired VkDevice.
  void abandon_vulkan_handles();

 private:
  VkPipeline create_pipeline(ComputeKernel kernel);
  VkPipeline create_pipeline(
      std::span<const uint32_t> spirv,
      const std::string& entry_name,
      const VkSpecializationInfo* spec);
  // Same, with an explicit requiredSubgroupSize (0 keeps the runtime
  // default). Used by kernels built for a non-default slot width.
  VkPipeline create_pipeline(
      std::span<const uint32_t> spirv,
      const std::string& entry_name,
      const VkSpecializationInfo* spec,
      uint32_t required_subgroup_size);

  uint32_t binding_limit_{0};
  uint32_t subgroup_size_{0};
  uint32_t required_subgroup_size_{0};
  bool subgroup_size_16_admitted_{false};
  bool subgroup_size_32_admitted_{false};
  bool subgroup_size_64_admitted_{false};
  bool subgroup_size_32_wide_admitted_{false};
  uint32_t subgroup_size_32_admitted_max_wg_{0};
  bool subgroup_size_fixed_32_{false};
  bool push_descriptors_{false};

  VkDevice device_;
  VkDescriptorSetLayout descriptor_layout_{VK_NULL_HANDLE};
  VkPipelineLayout pipeline_layout_{VK_NULL_HANDLE};
  std::array<VkPipeline, static_cast<size_t>(ComputeKernel::Count)> pipelines_{};
  std::unordered_map<std::string, VkPipeline> dynamic_pipelines_;
  std::unordered_map<VkPipeline, BindingAccess> access_;
  std::mutex mutex_;
};


// Required requiredSubgroupSize pin (workgroup lanes) a kernel was built
// for, or 0 when the kernel is subgroup-width agnostic. The CMAT16 tile
// builds assume 32-lane subgroups; every tile twin must appear here so
// pipeline creation pins the width on native-wave64 drivers.
uint32_t kernel_subgroup32_workgroup(ComputeKernel kernel);

} // namespace mlx::core::omarchy
