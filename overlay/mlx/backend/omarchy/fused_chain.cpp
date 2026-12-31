// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

#include "mlx/backend/omarchy/fused_chain.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <type_traits>
#include <typeinfo>
#include <stdexcept>
#include <unordered_set>
#include <utility>
#include <vector>

#include "mlx/backend/common/slicing.h"
#include "mlx/backend/gpu/copy.h"
#include "mlx/backend/cpu/eval.h"
#include "mlx/backend/gpu/eval.h"
#include "mlx/fast.h"
#include "mlx/fast_primitives.h"
#include "mlx/backend/omarchy/allocator.h"
#include "mlx/backend/omarchy/capability_sim.h"
#include "mlx/backend/omarchy/compute.h"
#include "mlx/backend/omarchy/coopmat_select.h"
#include "mlx/backend/omarchy/device.h"
#include "mlx/backend/omarchy/encoder.h"
#include "mlx/backend/omarchy/gather_tile_policy.h"
#include "mlx/backend/omarchy/qmm_prefill_select.h"
#include "mlx/backend/omarchy/tape_index.h"
#include "mlx/primitives.h"
#include "mlx/transforms.h"
#include "mlx/utils.h"

namespace mlx::core::omarchy {

bool eager_fold_enabled() {
  const char* e = omarchy::env_str("MLX_OMARCHY_FOLD");
  return e == nullptr || e[0] == '\0' || std::strcmp(e, "0") != 0;
}

bool fused_chain_enabled() {
  return eager_fold_enabled() &&
      (omarchy::env_str("MLX_OMARCHY_FUSED_CHAIN") == nullptr ||
       env_flag("MLX_OMARCHY_FUSED_CHAIN"));
}

namespace {

using omarchy::sg8_swiglu_enabled;
using omarchy::kSg8SwigluFlag;
using omarchy::kSg8SwigluSharedBytes;
using omarchy::kSg8SwigluTileCols;
using omarchy::kSg8SwigluTileRows;

// Op codes: lockstep with the switch in shaders/fused_chain.comp. This
// is the chain's own packed-program space, mapped from primitives by
// chain_op_for below; the values are NOT the ElementwiseOperation enum
// from ../primitives.cpp (they diverge from 11 up).
enum ChainOperation : uint32_t {
  ChainAdd = 0,
  ChainMultiply = 1,
  ChainDivide = 2,
  ChainMaximum = 3,
  ChainExp = 4,
  ChainSigmoid = 5,
  ChainSquare = 6,
  ChainSqrt = 7,
  ChainRsqrt = 8,
  ChainSubtract = 9,
  ChainNegative = 10,
  ChainMinimum = 11,
  ChainTanh = 12,
  // Unary leaf->register move: the cast-edge member of a chain. The input
  // dtype rides the leaf's dtype code; the chain's storage dtype applies
  // the destination rounding, so the member is only admitted when the
  // source dtype decodes exactly under the leaf-load path and the
  // destination rounding matches the standalone cast kernel's.
  ChainCopy = 13,
};

// leaf_dtype codes (4 bits per slot-0/1 leaf in the leaf_dtype push word).
constexpr uint32_t kLeafStorage = 0;
constexpr uint32_t kLeafBool = 1;
constexpr uint32_t kLeafF16 = 2;
constexpr uint32_t kLeafBF16 = 3;
constexpr uint32_t kLeafF32 = 4;
constexpr uint32_t kLeafI32 = 5;
constexpr uint32_t kLeafU32 = 6;

std::optional<uint32_t> leaf_dtype_code_for(const Dtype dtype) {
  if (dtype == bool_) {
    return kLeafBool;
  }
  if (dtype == float16) {
    return kLeafF16;
  }
  if (dtype == bfloat16) {
    return kLeafBF16;
  }
  if (dtype == float32) {
    return kLeafF32;
  }
  if (dtype == int32) {
    return kLeafI32;
  }
  if (dtype == uint32) {
    return kLeafU32;
  }
  return std::nullopt;
}

// Instruction packing: op[7:0] | a[15:8] | b[23:16] | dst[31:24].
constexpr uint8_t kChainLeafBase = 0x10;
constexpr uint32_t kMaxChainLeaves = 3;
constexpr uint32_t kMaxChainInstrs = 8;

constexpr uint32_t pack_instruction(
    uint32_t op,
    uint32_t a,
    uint32_t b,
    uint32_t dst) {
  return (op & 0xffu) | ((a & 0xffu) << 8) | ((b & 0xffu) << 16) |
      ((dst & 0xffu) << 24);
}

std::optional<uint32_t> chain_op_for(const Primitive& p) {
  const auto& t = typeid(p);
  if (t == typeid(Add)) {
    return ChainAdd;
  }
  if (t == typeid(Multiply)) {
    return ChainMultiply;
  }
  if (t == typeid(Divide)) {
    return ChainDivide;
  }
  if (t == typeid(Maximum)) {
    return ChainMaximum;
  }
  if (t == typeid(Exp)) {
    return ChainExp;
  }
  if (t == typeid(Sigmoid)) {
    return ChainSigmoid;
  }
  if (t == typeid(Square)) {
    return ChainSquare;
  }
  if (t == typeid(Sqrt)) {
    // mx.rsqrt is Sqrt with the recip flag; mapping it to ChainSqrt returned sqrt(x).
    return static_cast<const Sqrt&>(p).state() ? ChainRsqrt : ChainSqrt;
  }
  if (t == typeid(Subtract)) {
    return ChainSubtract;
  }
  if (t == typeid(Negative)) {
    return ChainNegative;
  }
  if (t == typeid(Minimum)) {
    return ChainMinimum;
  }
  if (t == typeid(Tanh)) {
    return ChainTanh;
  }
  if (t == typeid(AsType)) {
    return ChainCopy;
  }
  return std::nullopt;
}

// Leaf broadcast addressing modes; lockstep with fused_chain.comp.
constexpr uint32_t kLeafDirect = 0;
constexpr uint32_t kLeafModLast = 1;
constexpr uint32_t kLeafDivLast = 2;
constexpr uint32_t kLeafScalar = 3;

std::optional<uint32_t> leaf_mode_for(
    const array& leaf,
    uint32_t count,
    uint32_t last_dim) {
  const size_t data_size = leaf.data_size();
  if (data_size == count) {
    return kLeafDirect;
  }
  if (data_size == 1) {
    return kLeafScalar;
  }
  if (last_dim == 0) {
    return std::nullopt;
  }
  const auto& shape = leaf.shape();
  // ModLast (address = index % last_dim) is correct exactly when every
  // output element (r, c) reads flat[c]: the leaf must be a single
  // physical row of last_dim elements (data_size == last_dim) whose
  // outer axes are pure broadcasts. Strides, not flags, prove that:
  // the last axis needs unit stride, and every outer axis needs stride
  // 0 (broadcast view) or a singleton shape (stride irrelevant). A
  // column broadcast - (64, 1) leaf expanded to (64, 64), strides
  // (1, 0) - has the same shape, data_size, and contiguous flag as the
  // row broadcast (0, 1) but its element (r, c) reads flat[r], which
  // index % last_dim cannot express; admitting it misindexed every
  // product (hardware-confirmed: fused sum 1.32 vs per-node -9.23).
  // The 2026-09-18 shape-only guard refused both broadcasts and cost
  // the row case its fusion (v0.7.0 recert fc pin anomaly); the
  // stride check refuses exactly the unsafe one.
  if (data_size == last_dim) {
    const auto& strides = leaf.strides();
    if (strides.empty() || strides.back() != 1) {
      return std::nullopt;
    }
    for (size_t i = 0; i + 1 < strides.size(); ++i) {
      if (strides[i] != 0 && shape[i] != 1) {
        return std::nullopt;
      }
    }
    return kLeafModLast;
  }
  // DivLast (address = index / last_dim) repeats each leaf element
  // last_dim consecutive outputs, which matches only a column-vector
  // leaf broadcast along its last axis (shape (..., count/last_dim, 1)).
  // A wide last axis such as (N, 1, L) needs the combined mapping
  // (index / (count/data_size)) * L + index % L, which the packed leaf
  // ABI cannot express; selecting DivLast from the data_size alone read
  // k[N, dv] for every dk and corrupted the GDN state update (F7: NaN
  // logits from step 4 on Bonsai-2-27B, reproduced standalone).
  if (count % last_dim == 0 && data_size == count / last_dim) {
    if (shape.back() == 1) {
      return kLeafDivLast;
    }
    return std::nullopt;
  }
  return std::nullopt;
}

} // namespace

struct FusedChainImpl {
  // Stable graph IDs replace references to scheduler tape entries: eager
  // entries are detached immediately after gpu::eval returns.
  std::vector<std::uintptr_t> node_ids;
  std::vector<array> node_arrays;
  std::vector<uint32_t> program;
  std::vector<array> leaves;
  std::vector<uint32_t> leaf_offsets;
  std::vector<uint32_t> leaf_modes;
  // Parallel to leaves: element dtype code for the uint-typed slot-0/1
  // buffers. kLeafStorage (0) is the common case; a nonzero code rides an
  // AsType member's source buffer.
  std::vector<uint32_t> leaf_dtypes;
  uint32_t count = 0;
  uint32_t last_dim = 0;
  Shape eval_shape;
  Dtype dtype = float32;
  std::optional<array> tail_array;
  // Member stream, captured at head-join so a scope-boundary flush can
  // drain an open chain on the right stream (the tail node may already
  // be detached, so it cannot be re-derived from tail_array then).
  std::optional<Stream> stream;
  bool gate_enabled = false;
  // Eager scans that admit only tape-private interior members (no
  // outside references) skip intermediate materialization: their
  // buffers are never read, and on a three-leaf program the generic
  // kernel has no free binding for them (slot 2 is leaf_c).
  bool materialize_intermediates = true;
  bool open = false;
  bool saw_tape_output = false;
  bool terminal_cast = false;
};

FusedChain::FusedChain(bool gate_enabled, bool materialize_intermediates)
    : impl_(std::make_unique<FusedChainImpl>()) {
  impl_->materialize_intermediates = materialize_intermediates;
  // The gate is read ONCE per tape evaluation by the owner
  // (eval_compiled_tape) and handed in, so the off path costs no env
  // lookups at all.
  impl_->gate_enabled = gate_enabled;
  impl_->materialize_intermediates = materialize_intermediates;
  impl_->node_ids.reserve(kMaxChainInstrs);
  impl_->node_arrays.reserve(kMaxChainInstrs);
  impl_->program.reserve(kMaxChainInstrs);
  impl_->leaves.reserve(kMaxChainLeaves);
  impl_->leaf_offsets.reserve(kMaxChainLeaves);
  impl_->leaf_modes.reserve(kMaxChainLeaves);
  impl_->leaf_dtypes.reserve(kMaxChainLeaves);
}
FusedChain::~FusedChain() = default;
FusedChain::FusedChain(FusedChain&& other)
    : impl_(std::move(other.impl_)) {}

FusedChain& FusedChain::operator=(FusedChain&& other) {
  if (this != &other) {
    // Hand the slot over without instantiating unique_ptr's deleter on
    // the incomplete impl type in caller translation units.
    auto* handed_over = other.impl_.release();
    impl_.reset(handed_over);
  }
  return *this;
}

bool FusedChain::can_start(const array& node) {
  // Pure op/dtype check; the DEFAULT-OFF gate lives in the
  // constructor argument (MLX_OMARCHY_FUSED_CHAIN, decided by the tape
  // interpreter).
  if (!node.has_primitive()) {
    return false;
  }
  if (node.dtype() != float32 && node.dtype() != float16 &&
      node.dtype() != bfloat16) {
    return false;
  }
  return chain_op_for(node.primitive()).has_value();
}

size_t FusedChain::size() const {
  return impl_->node_ids.size();
}

std::uintptr_t FusedChain::tail_id() const {
  return impl_->node_ids.back();
}

bool FusedChain::is_open() const {
  return impl_->open;
}

const Stream* FusedChain::open_stream() const {
  return impl_->stream ? &*impl_->stream : nullptr;
}

void FusedChain::reset_for_eval() {
  // Pooled slots keep their container capacity across evals; every
  // array reference and plan scratch resets so a stale chain can
  // never leak buffers or gate a new member.
  impl_->node_ids.clear();
  impl_->node_arrays.clear();
  impl_->program.clear();
  impl_->leaves.clear();
  impl_->leaf_offsets.clear();
  impl_->leaf_modes.clear();
  impl_->leaf_dtypes.clear();
  impl_->count = 0;
  impl_->last_dim = 0;
  impl_->eval_shape.clear();
  impl_->dtype = float32;
  impl_->tail_array.reset();
  impl_->stream.reset();
  impl_->open = false;
  impl_->saw_tape_output = false;
  impl_->terminal_cast = false;
}

bool FusedChain::carries(std::uintptr_t id) const {
  for (auto node_id : impl_->node_ids) {
    if (node_id == id) {
      return true;
    }
  }
  return false;
}

bool FusedChain::try_add(
    const array& node,
    const std::vector<array>& node_inputs,
    bool is_tape_output,
    bool allow_sibling) {
  if (impl_->saw_tape_output || impl_->terminal_cast) {
    return false;
  }
  if (impl_->node_ids.size() >= kMaxChainInstrs) {
    return false;
  }
  // Cached gate: read once per tape evaluation (constructor), not once
  // per node on the decode hot path.
  if (!impl_->gate_enabled) {
    return false;
  }
  if (!can_start(node)) {
    return false;
  }
  const auto op = chain_op_for(node.primitive()).value();
  // Eval-time broadcast shape of this node's output, derived from the
  // resolved inputs exactly as the per-node interpreter derives its
  // output shape. A shapeless tape serves decode from a prefill trace,
  // so node.shape() can be a stale trace shape; chain uniformity and
  // the dispatch count must key on what actually evaluates. The tail
  // contributes the chain's eval shape, not its tracing shape.
  auto is_prev = [&](const array& in) {
    return !impl_->node_ids.empty() && in.id() == impl_->node_ids.back();
  };
  Shape eval_shape;
  {
    int nd = 0;
    for (const auto& in : node_inputs) {
      nd = std::max(nd, static_cast<int>(
                            is_prev(in) ? impl_->eval_shape.size()
                                        : in.ndim()));
    }
    eval_shape.resize(nd, 0);
    for (const auto& in : node_inputs) {
      const bool prev = is_prev(in);
      const Shape& shape = prev ? impl_->eval_shape : in.shape();
      auto dd = nd - static_cast<int>(shape.size());
      for (int i = dd; i < nd; ++i) {
        eval_shape[i] = std::max(eval_shape[i], shape[i - dd]);
      }
    }
  }
  if (impl_->open) {
    // The narrowing-tail exception mirrors the planner: an f32 chain may
    // close on an AsType whose bf16 output the FusedChainBF16 store
    // writes with CastF32BF16-identical round-to-nearest-even math.
    bool slot2_bf16_ok = true;
    for (size_t li = 2; li < impl_->leaves.size(); ++li) {
      if (impl_->leaves[li].dtype() != bfloat16) {
        slot2_bf16_ok = false;
        break;
      }
    }
    const bool narrowing_tail =
        slot2_bf16_ok && op == ChainCopy &&
        impl_->dtype == float32 && node.dtype() == bfloat16;
    if (eval_shape != impl_->eval_shape ||
        (!narrowing_tail && node.dtype() != impl_->dtype)) {
      return false;
    }
  }

  uint32_t count = 0;
  uint32_t last_dim = 0;
  if (impl_->open) {
    count = impl_->count;
    last_dim = impl_->last_dim;
  } else {
    if (eval_shape.empty()) {
      // A scalar chain has nothing to fuse.
      return false;
    }
    int64_t n = 1;
    for (auto d : eval_shape) {
      n *= d;
    }
    if (n > std::numeric_limits<uint32_t>::max() || n == 0) {
      return false;
    }
    count = static_cast<uint32_t>(n);
    last_dim = static_cast<uint32_t>(eval_shape.back());
  }

  if (!impl_->open && node.dtype() != float32) {
    const auto& capabilities = device().capabilities();
    if ((node.dtype() == float16 && !capabilities.shader_float16) ||
        (node.dtype() == bfloat16 && !capabilities.shader_int16) ||
        !capabilities.storage_buffer_16bit_access) {
      return false;
    }
  }

  auto encode_leaf = [&](const array& in) -> std::optional<uint32_t> {
    const auto mode = leaf_mode_for(in, count, last_dim);
    if (!mode) {
      return std::nullopt;
    }
    // Direct leaves are read as linear row-major buffers, so storage
    // order must equal logical order: a column-contiguous (e.g.
    // transposed) leaf is `contiguous` but would fuse in storage order
    // and return permuted values (upstream test_compile_dynamic_dims).
    // Refuse those and let the per-node path preserve the layout.
    // Tiled (mod-last/div-last) leaves read a smaller shared buffer a
    // broadcast produced in logical order, so any contiguous source
    // works. Scalar leaves read only index 0 and are layout-independent.
    if (mode.value() == kLeafDirect) {
      if (!in.flags().row_contiguous) {
        return std::nullopt;
      }
    } else if (mode.value() != kLeafScalar && !in.flags().contiguous) {
      return std::nullopt;
    }
    // A leaf whose dtype differs from the chain's is an AsType member's
    // source buffer. The uint-typed slot-0/1 decode covers only source
    // dtypes whose standalone cast kernel rounds exactly like
    // ROUND_INTERMEDIATE: widenings to float32 (bool/f16/bf16/i32/u32
    // all land in f32 exactly as the Cast* kernels produce), f32->bf16
    // (same round-to-nearest-even word math), and bool->bf16/f16 (the
    // 0/1 values are exact in every storage dtype). Everything else -
    // any narrowing into float16, the f16/bf16 cross-conversions, and
    // integer targets of a float chain - keeps its own dispatch.
    // Slot 2's buffer doubles as the first-intermediate writeback, so
    // only storage-typed leaves may sit there.
    uint32_t leaf_dtype =
        leaf_dtype_code_for(in.dtype()).value_or(kLeafStorage);
    if (in.dtype() != node.dtype()) {
      // A leaf absent from node_inputs is the pre-cast source bound in
      // place of a skipped widening AsType: the decode widens it to
      // exactly the values the node asked for, so the ChainCopy-only
      // restriction does not apply.
      const bool via_dead_cast =
          std::none_of(node.inputs().begin(), node.inputs().end(),
                       [&in](const array& x) { return x.id() == in.id(); });
      if (op != ChainCopy && !via_dead_cast) {
        // A promoted operand arrives through its own AsType member;
        // any other dtype mismatch means the decode would apply a cast
        // the node never asked for.
        return std::nullopt;
      }
      const auto code = leaf_dtype_code_for(in.dtype());
      const bool dtype_ok = code.has_value() &&
          (node.dtype() == float32 ||
           (node.dtype() == bfloat16 &&
            (*code == kLeafBool || *code == kLeafF32)) ||
           (node.dtype() == float16 && *code == kLeafBool));
      if (!dtype_ok || impl_->leaves.size() >= 2) {
        return std::nullopt;
      }
      leaf_dtype = *code;
    }
    const size_t item_offset = in.offset() / in.itemsize();
    if (item_offset > std::numeric_limits<uint32_t>::max() / 2) {
      return std::nullopt;
    }
    for (size_t i = 0; i < impl_->leaves.size(); ++i) {
      if (impl_->leaves[i].id() == in.id() &&
          impl_->leaf_offsets[i] == item_offset &&
          impl_->leaf_modes[i] == mode.value() &&
          impl_->leaf_dtypes[i] == leaf_dtype) {
        return kChainLeafBase + static_cast<uint32_t>(i);
      }
    }
    if (impl_->leaves.size() >= kMaxChainLeaves) {
      return std::nullopt;
    }
    uint32_t span;
    switch (mode.value()) {
      case kLeafDirect:
        span = count;
        break;
      case kLeafModLast:
        span = last_dim;
        break;
      case kLeafDivLast:
        span = count / last_dim;
        break;
      default:
        span = 1;
        break;
    }
    if (!compute_index_span_fits(item_offset, span)) {
      return std::nullopt;
    }
    auto* leaf_vk = static_cast<const VulkanBuffer*>(in.buffer().ptr());
    const uint64_t byte_end =
        item_offset * in.itemsize() + span * in.itemsize();
    // Slots 0-1 read through the uint-word decode, so the last byte of a
    // sub-word element can sit up to 3 bytes before the containing
    // word's end; robustBufferAccess is not enabled, so the buffer must
    // cover the padded span. Slot 2 reads exact STORAGE_TYPE elements.
    const uint64_t read_end = byte_end +
        (impl_->leaves.size() < 2 && in.itemsize() < 4 ? 3u : 0u);
    if (read_end > leaf_vk->size) {
      return std::nullopt;
    }
    impl_->leaves.push_back(in);
    impl_->leaf_offsets.push_back(static_cast<uint32_t>(item_offset));
    impl_->leaf_modes.push_back(mode.value());
    impl_->leaf_dtypes.push_back(leaf_dtype);
    return kChainLeafBase + static_cast<uint32_t>(impl_->leaves.size() - 1);
  };

  // Operand resolution: a member input resolves to that member's
  // register — usually the previous member (a linear extension), but a
  // fork join may read any earlier member. Everything else must be an
  // addressable leaf.
  const uint32_t dst = static_cast<uint32_t>(impl_->node_ids.size());
  auto member_reg = [&](const array& in) -> std::optional<uint32_t> {
    for (uint32_t i = 0; i < impl_->node_ids.size(); ++i) {
      if (impl_->node_ids[i] == in.id()) {
        return i;
      }
    }
    return std::nullopt;
  };
  std::optional<uint32_t> a;
  std::optional<uint32_t> b;
  if (impl_->open && !member_reg(node_inputs[0]) &&
      (node_inputs.size() < 2 || !member_reg(node_inputs[1])) &&
      !allow_sibling) {
    // EXTENSIONS must consume a member register. A same-shape node
    // sharing no data with the chain would ride it as a NON-tail
    // interior member; closing the chain materializes the tail only,
    // so a consumer of that member outside the chain would resolve
    // nothing. Refusing here makes the interpreter close the chain
    // first; the sibling then opens a fresh chain of its own. Only a
    // fork member (a second branch head the scan placed deliberately)
    // may join with no chain input at all.
    return false;
  }
  // Leaves pushed for a REJECTED member are rolled back below, so the
  // chain never carries orphan slots.
  const size_t leaf_base = impl_->leaves.size();
  auto resolve = [&](const array& in) -> std::optional<uint32_t> {
    if (const auto reg = member_reg(in)) {
      return reg;
    }
    return encode_leaf(in);
  };
  if (node_inputs.size() == 1) {
    a = resolve(node_inputs[0]);
    b = a;
  } else if (node_inputs.size() == 2) {
    a = resolve(node_inputs[0]);
    b = resolve(node_inputs[1]);
  } else {
    return false;
  }
  if (!a || !b) {
    // Erase, not resize: array is not default-constructible.
    impl_->leaves.erase(
        impl_->leaves.begin() + static_cast<std::ptrdiff_t>(leaf_base),
        impl_->leaves.end());
    impl_->leaf_offsets.resize(leaf_base);
    impl_->leaf_modes.resize(leaf_base);
    impl_->leaf_dtypes.resize(leaf_base);
    return false;
  }


  impl_->program.push_back(pack_instruction(op, a.value(), b.value(), dst));
  impl_->node_ids.push_back(node.id());
  if (impl_->open && op == ChainCopy && impl_->dtype == float32 &&
      node.dtype() == bfloat16) {
    impl_->terminal_cast = true;
  }
  if (impl_->materialize_intermediates) {
    impl_->node_arrays.push_back(node);
  }
  impl_->dtype = node.dtype();
  impl_->tail_array = node;
  if (!impl_->open) {
    impl_->count = count;
    impl_->last_dim = last_dim;
    impl_->eval_shape = eval_shape;
    impl_->stream = node.primitive().stream();
    impl_->open = true;
  }
  if (is_tape_output) {
    impl_->saw_tape_output = true;
  }
  return true;
}

bool FusedChain::tail_is_tape_output() const {
  return impl_->saw_tape_output;
}

namespace {

// The SwiGLU program (r0 = sigmoid(g); r1 = g * r0; out = r1 * u, two
// direct leaves) gets the straight-line four-wide shaders/swiglu.comp
// with the interpreter's exact rounding, materialized intermediates
// included. Returns the (gate, up) leaf slots when the chain has that
// shape and the alignment the kernel needs, else nullopt and the
// interpreter runs.
std::optional<std::pair<uint32_t, uint32_t>> swiglu_leaves(
    const FusedChainImpl& chain) {
  if (chain.program.size() != 3 || chain.leaves.size() != 2 ||
      chain.node_ids.size() != 3 || (chain.count & 3u) != 0u ||
      chain.dtype == float32) {
    return std::nullopt;
  }
  for (uint32_t mode : chain.leaf_modes) {
    if (mode != kLeafDirect) {
      return std::nullopt;
    }
  }
  auto field = [&](size_t i, int shift) {
    return (chain.program[i] >> shift) & 0xffu;
  };
  uint32_t op0 = field(0, 0), a0 = field(0, 8), d0 = field(0, 24);
  uint32_t op1 = field(1, 0), a1 = field(1, 8), b1 = field(1, 16),
           d1 = field(1, 24);
  uint32_t op2 = field(2, 0), a2 = field(2, 8), b2 = field(2, 16),
           d2 = field(2, 24);
  if (op0 != ChainSigmoid || op1 != ChainMultiply || op2 != ChainMultiply ||
      a0 < kChainLeafBase || d2 != chain.node_ids.size() - 1) {
    return std::nullopt;
  }
  uint32_t gate = a0 - kChainLeafBase;
  // Multiplication commutes exactly, so either operand order matches.
  bool mul1_ok = (a1 == a0 && b1 == d0) || (a1 == d0 && b1 == a0);
  uint32_t up = a2 == d1 ? b2 : (b2 == d1 ? a2 : 0u);
  if (!mul1_ok || up < kChainLeafBase || up - kChainLeafBase == gate) {
    return std::nullopt;
  }
  up -= kChainLeafBase;
  if (gate >= chain.leaves.size() || up >= chain.leaves.size() ||
      (chain.leaf_offsets[gate] & 3u) != 0u ||
      (chain.leaf_offsets[up] & 3u) != 0u) {
    return std::nullopt;
  }
  return std::make_pair(gate, up);
}

// The standalone silu program (r0 = sigmoid(x); out = x * r0, one direct
// leaf). The generic interpreter runs it at ~8% of the memory roofline.
bool silu_leaf(const FusedChainImpl& chain) {
  if (chain.program.size() != 2 || chain.leaves.size() != 1 ||
      chain.node_ids.size() != 2 || (chain.count & 3u) != 0u ||
      chain.dtype == float32 || chain.leaf_modes[0] != kLeafDirect ||
      (chain.leaf_offsets[0] & 3u) != 0u) {
    return false;
  }
  auto field = [&](size_t i, int shift) {
    return (chain.program[i] >> shift) & 0xffu;
  };
  uint32_t op0 = field(0, 0), a0 = field(0, 8), d0 = field(0, 24);
  uint32_t op1 = field(1, 0), a1 = field(1, 8), b1 = field(1, 16),
           d1 = field(1, 24);
  return op0 == ChainSigmoid && op1 == ChainMultiply && a0 >= kChainLeafBase &&
      ((a1 == a0 && b1 == d0) || (a1 == d0 && b1 == a0)) &&
      d1 == chain.node_ids.size() - 1;
}

void dispatch_chain(
    FusedChainImpl& chain,
    array& out,
    const Stream& stream,
    bool materialize_intermediates) {
  auto& encoder = get_command_encoder(stream);
  out.set_data(mlx::core::allocator::malloc(out.nbytes()));
  if (materialize_intermediates) {
    for (size_t i = 0; i + 1 < chain.node_arrays.size(); ++i) {
      chain.node_arrays[i].set_data(
          mlx::core::allocator::malloc(chain.node_arrays[i].nbytes()));
    }
  }
  const bool materialize_nodes =
      materialize_intermediates && chain.node_arrays.size() == 3;
  if (auto leaves = swiglu_leaves(chain);
      leaves && materialize_nodes == materialize_intermediates) {
    ComputeParams params;
    params.count = chain.count;
    params.operation = chain.leaf_offsets[leaves->first];
    params.lhs_size = chain.leaf_offsets[leaves->second];
    params.rhs_size = materialize_nodes ? 1u : 0u;
    if (out.dtype() == float16 && fused_trio_enabled(encoder.device())) {
      // The trio pipeline keeps the same near-copied swiglu arithmetic
      // on the shared decode pipeline; out rides binding 4 and the
      // materialized intermediates bindings 5/6 (the fast_trio.comp
      // slot map). The ComputeParams swiglu mapping is unchanged.
      std::array<ComputeBinding, 7> trio_bindings{
          binding(chain.leaves[leaves->first]),
          binding(chain.leaves[leaves->second]),
          binding(out),
          binding(out),
          binding(out),
          binding(materialize_nodes ? chain.node_arrays[0] : out),
          binding(materialize_nodes ? chain.node_arrays[1] : out)};
      encoder.dispatch_compute(
          ComputeKernel::FastTrioSwigluF16,
          trio_bindings,
          params,
          compute_dispatch_group_count(chain.count / 4u));
      return;
    }
    std::array<ComputeBinding, 5> bindings{
        binding(chain.leaves[leaves->first]),
        binding(chain.leaves[leaves->second]),
        binding(out),
        binding(materialize_nodes ? chain.node_arrays[0] : out),
        binding(materialize_nodes ? chain.node_arrays[1] : out)};
    encoder.dispatch_compute(
        out.dtype() == float16 ? ComputeKernel::SwigluF16
                               : ComputeKernel::SwigluBF16,
        bindings,
        params,
        compute_dispatch_group_count(chain.count / 4u));
    return;
  }
  // Standalone silu (r0 = sigmoid(x); out = x * r0; one direct leaf): the
  // straight-line swiglu kernel built with up == 1.0, so the stored bits are
  // the interpreter's (x * r0 rounded, then * 1.0 exactly).
  if (!materialize_intermediates && silu_leaf(chain)) {
    ComputeParams params;
    params.count = chain.count;
    params.operation = chain.leaf_offsets[0];
    params.lhs_size = chain.leaf_offsets[0];
    params.rhs_size = 0u;
    std::array<ComputeBinding, 5> bindings{
        binding(chain.leaves[0]),
        binding(chain.leaves[0]),
        binding(out),
        binding(out),
        binding(out)};
    encoder.dispatch_compute(
        out.dtype() == float16 ? ComputeKernel::SiluF16
                               : ComputeKernel::SiluBF16,
        bindings,
        params,
        compute_dispatch_group_count(chain.count / 4u));
    return;
  }

  const size_t program_bytes = chain.program.size() * sizeof(uint32_t);
  auto program_data = mlx::core::allocator::malloc(program_bytes);
  Buffer program_buffer = program_data.buffer();
  std::memcpy(program_buffer.raw_ptr(), chain.program.data(), program_bytes);
  array program_keeper(
      Shape{static_cast<int>(chain.program.size())}, uint32, nullptr, {});
  array::Flags keeper_flags;
  keeper_flags.contiguous = true;
  keeper_flags.row_contiguous = true;
  keeper_flags.col_contiguous = true;
  program_keeper.set_data(
      std::move(program_data),
      program_keeper.size(),
      Strides{1},
      keeper_flags,
      0);
  encoder.add_temporary(program_keeper);

  ComputeParams params;
  params.count = chain.count;
  params.operation = static_cast<uint32_t>(chain.program.size());
  params.lhs_size = chain.last_dim;
  params.rhs_size = static_cast<uint32_t>(chain.node_ids.size() - 1);
  params.reduce_size = chain.leaf_offsets.size() > 0 ? chain.leaf_offsets[0] : 0;
  params.output_size = chain.leaf_offsets.size() > 1 ? chain.leaf_offsets[1] : 0;
  params.lhs_offset = chain.leaf_offsets.size() > 2 ? chain.leaf_offsets[2] : 0;
  params.rhs_offset = chain.leaf_modes.size() > 0 ? chain.leaf_modes[0] : 0;
  params.output_offset = chain.leaf_modes.size() > 1 ? chain.leaf_modes[1] : 0;
  params.aux_size = chain.leaf_modes.size() > 2 ? chain.leaf_modes[2] : 0;
  // Leaf slot 2 doubles as the first intermediate writeback
  // (fused_chain.comp's LeafCOrFirstIntermediate): with all three
  // leaf slots occupied there is no free writeback slot, so the
  // writeback flag and bindings drop out together or leaf2 is
  // clobbered by instruction 0's result.
  const bool write_intermediates =
      materialize_intermediates && chain.leaves.size() < kMaxChainLeaves;
  params.aux_offset = write_intermediates ? 1u : 0u;
  // Slot-0/1 leaf element dtype codes (4 bits each) for cast-edge
  // members; slot 2 stays storage-typed.
  params.matrix_m = (chain.leaf_dtypes.size() > 0 ? chain.leaf_dtypes[0] : 0u) |
      ((chain.leaf_dtypes.size() > 1 ? chain.leaf_dtypes[1] : 0u) << 4u);

  std::array<ComputeBinding, kMaxChainLeaves + 3> bindings{
      binding(out),
      binding(out),
      binding(out),
      binding(program_keeper),
      binding(out),
      binding(out)};
  for (size_t i = 0; i < chain.leaves.size(); ++i) {
    bindings[i] = binding(chain.leaves[i]);
  }
  if (write_intermediates && !chain.node_arrays.empty()) {
    bindings[2] = binding(chain.node_arrays[0]);
    if (chain.node_arrays.size() > 2) {
      bindings[5] = binding(chain.node_arrays[1]);
    }
  }

  // MLX_OMARCHY_FUSED_CHAIN_LANES=128 selects the four-subgroup
  // variants. The 256-lane and 128-lane kernels must produce
  // byte-identical output; the fused-chain test asserts it.
  const char* lanes_env = omarchy::env_str("MLX_OMARCHY_FUSED_CHAIN_LANES");
  const bool lanes128 = lanes_env && std::strcmp(lanes_env, "128") == 0;
  auto kernel = lanes128 ? ComputeKernel::FusedChainF32L128
                         : ComputeKernel::FusedChainF32;
  if (out.dtype() == float16) {
    kernel = lanes128 ? ComputeKernel::FusedChainF16L128
                      : ComputeKernel::FusedChainF16;
  } else if (out.dtype() == bfloat16) {
    if (chain.terminal_cast) {
      kernel = lanes128 ? ComputeKernel::FusedChainF32ToBF16L128
                        : ComputeKernel::FusedChainF32ToBF16;
    } else {
      kernel = lanes128 ? ComputeKernel::FusedChainBF16L128
                        : ComputeKernel::FusedChainBF16;
    }
  }
  encoder.dispatch_compute(
      kernel,
      bindings,
      params,
      compute_dispatch_group_count(chain.count));
}

} // namespace

std::optional<array> FusedChain::evaluate(const Stream& stream) {
  if (impl_->node_ids.empty()) {
    return std::nullopt;
  }
  // A graph-free value, like an eager node after the evaluator detaches
  // it. The tail's operands include the previous member's tracing-graph
  // array (the chain continuation), so an output that kept them as
  // inputs led any nested eval over a consumer's inputs - the Sin/Cos
  // argument gate's settle() - into the trace and its placeholder
  // inputs: "[eval] Attempting to eval an array without a primitive".
  array out(impl_->eval_shape, impl_->dtype, nullptr, {});
  dispatch_chain(*impl_, out, stream, false);
  out.set_status(array::Status::evaluated);
  return out;
}

void FusedChain::evaluate_tail(const Stream& stream) {
  impl_->open = false;
  if (impl_->node_ids.empty() || !impl_->tail_array) {
    return;
  }
  if (omarchy::env_str("MLX_OMARCHY_CHAIN_TRACE")) {
    std::fprintf(
        stderr,
        "[elem-chain] eval_tail tail=%zu members=%zu\n",
        impl_->tail_array->id(),
        impl_->node_ids.size());
  }
  dispatch_chain(
      *impl_, *impl_->tail_array, stream, impl_->materialize_intermediates);
  // Slots are reused within an eval: drain so a member that arrives
  // after this flush can re-head the chain cleanly instead of
  // appending onto a dispatched program.
  reset_for_eval();
}

namespace {

// Release-at-fire test seam counter (issue #1385): the planref runtime
// path increments it from the add-norm release sites, so it lives in
// this translation-unit-local block alongside them.
thread_local size_t test_release_count_ = 0;

// fork: a sibling interior member that consumes no chain input (a second
// branch head — e.g. the second sigmoid of mul(sigma(a), sigma(b))). It
// joins the open chain without consuming the tail's register.
enum class EagerStep : uint8_t {
  skip,
  sigmoid,
  gate_mul,
  output_mul,
  fork,
  // Generic eager elementwise-chain roles: group carries a slot index
  // into EagerFusionState::elem_chains, not a tape id.
  elem_head,
  elem_mid,
  elem_tail,
};

bool is_elem_chain_step(EagerStep step) {
  return step == EagerStep::elem_head || step == EagerStep::elem_mid ||
      step == EagerStep::elem_tail;
}

struct EagerRole {
  std::uintptr_t group;
  EagerStep step;
  // The planning scan proved every interior member tape-private, so
  // the dispatch may skip materializing their buffers.
  bool lazy_interior = false;
};

// A planned decode RoPE pair (query, key): pending until the first
// member evaluates, then done (one FastTrioRopePairF16 dispatch wrote both
// outputs) or failed (both nodes take the ordinary RoPE path).
struct RopePair {
  std::array<array, 2> nodes;
  // Indices into rope_norms for norm-carrying members (the fold the
  // pair dispatch absorbs); -1 means the plain 2-input form.
  std::array<int, 2> norm_folds{-1, -1};
  // dispatching marks a pair whose dispatch is on the stack: a nested
  // eval reaching either member must not re-fire dispatch_rope_pair
  // (its chain settle walks ancestors that include pair members, so a
  // re-entrant pair dispatch would recurse forever). The re-entrant
  // eval falls through to the fold arm or the ordinary path instead,
  // which materializes the node; the in-flight pair kernel then writes
  // bit-identical data over it.
  enum class State : uint8_t { pending, dispatching, done, failed } state{
      State::pending};
  // Set by release_completed() once this plan's refs are
  // dropped: the per-node sweep skips it instead of
  // re-releasing every finished plan on every node.
  bool released{false};
};

// A planned residual Add -> RMSNorm fold (M2D-2): the add produces the
// bf16 residual and the norm reads exactly it, same stream and shape.
// Pending until one FastAddRmsNormAppleBF16 dispatch at the add's tape
// position writes both outputs, then done; failed un-plans and both
// nodes take their ordinary paths.
struct AddNormPair {
  std::array<array, 2> nodes;
  enum class State : uint8_t { pending, done, failed } state{State::pending};
  // Set by release_completed() once this plan's refs are
  // dropped: the per-node sweep skips it instead of
  // re-releasing every finished plan on every node.
  bool released{false};
};

// A planned RMSNorm + RMSNorm pair (DEC-29): two same-shape same-eps
// bf16 RMSNorm nodes whose rows fit one half-workgroup (row_length <=
// 128) fuse into one FastRmsNormPair128BF16 dispatch at the first
// member's tape position, bit-identical to the two solo dispatches.
// The GDN per-head q/k norms ([1,16,128]) are the driver. Pending
// until the dispatch fires at the first member's eval; failed un-plans
// and both nodes take their ordinary paths.
struct NormNormPair {
  std::array<array, 2> nodes;
  enum class State : uint8_t { pending, done, failed } state{State::pending};
  // Set by release_completed() once this plan's refs are
  // dropped: the per-node sweep skips it instead of
  // re-releasing every finished plan on every node.
  bool released{false};
};

// A planned AsType(bf16 -> f32) -> RMSNorm fold: a private single-use
// cast widening a bf16 tensor feeds an f32 fast::RMSNorm. One
// FastRmsNormBF16InF32Vec4 dispatch binds the bf16 source and widens
// in-register, bit-identical to the cast + f32 norm pair it replaces;
// the cast never materializes. Pending until the dispatch fires at
// the first member's eval; failed un-plans and both nodes take their
// ordinary paths.
struct CastNormPair {
  std::array<array, 2> nodes;
  enum class State : uint8_t { pending, done, failed } state{State::pending};
  // Set by release_completed() once this plan's refs are
  // dropped: the per-node sweep skips it instead of
  // re-releasing every finished plan on every node.
  bool released{false};
};

// A planned RMSNorm -> residual Add (-> RMSNorm) fold: a private single-use
// bf16 RMSNorm feeds a same-shape Add, and optionally one RMSNorm reads the
// sum. One NormAddBF16 / NormAddNormBF16 dispatch at the first norm's tape
// position writes the sum and the second norm; the first norm never
// materializes. failed un-plans and every node takes its ordinary path.
struct NormAddFold {
  array pre;
  array add;
  std::optional<array> norm;
  enum class State : uint8_t { pending, done, failed } state{State::pending};
  // Set by release_completed() once this plan's refs are
  // dropped: the per-node sweep skips it instead of
  // re-releasing every finished plan on every node.
  bool released{false};
};

// A planned MessageGate channel batch: the three pre/post pairs of one
// gate triple, pending until the first pre's eval fires both x3
// dispatches, then done; failed un-plans and every node takes the
// ordinary path.
struct InklingMgBatchFold {
  InklingMgBatchPlan plan;
  enum class State : uint8_t { pending, dispatching, done, failed } state{
      State::pending};
  // Set by release_completed() once this plan's refs are
  // dropped: the per-node sweep skips it instead of
  // re-releasing every finished plan on every node.
  bool released{false};
};

// The RMSNorm -> RoPE fold never gives the norm (or the view between it
// and the rope) a buffer, so eval leaves those nodes evaluated without
// data. That is only safe when nothing outside this eval can read them:
// the references to each must be exactly the tape entry plus one per
// consumer input edge. A caller that still holds the normed tensor (and
// ropes it again in a later eval) adds a handle, and folding it would
// hand that later eval a buffer-less input.
static bool rope_norm_fold_node_private(const array& a, size_t consumer_edges) {
  return a.desc_use_count() == static_cast<long>(consumer_edges) + 1;
}

// A planned RMSNorm -> RoPE fold: the norm's only consumer is a plain
// two-input RoPE, reached directly or through one view op. Pending
// until the rope evaluates, then done (one FastRopeNorm dispatch read
// the pre-norm input and wrote the rope output) or failed (the norm and
// rope both take their own paths).
struct RopeNormFold {
  array norm;
  array rope;
  // The view node between norm and rope (Transpose/Reshape); absent
  // when the rope input is the norm output itself. Its layout is
  // replayed over the norm's input buffer for the fused dispatch.
  std::optional<array> view;
  // Eval detaches tape nodes (clears inputs and primitive), so the
  // fold keeps the pieces dispatch and the failure path need.
  array x;
  array w;
  std::shared_ptr<Primitive> norm_prim;
  std::shared_ptr<Primitive> view_prim;
  float eps;
  enum class State : uint8_t { pending, done, failed } state{State::pending};
  // Set by release_completed() once this plan's refs are
  // dropped: the per-node sweep skips it instead of
  // re-releasing every finished plan on every node.
  bool released{false};
};

// A planned quantized-embedding prologue fold: a dequantize-direction
// fast::Quantize whose three inputs each trace through single-use view
// ops to a Gather taking one full row of a table by the same index
// array. Pending until the Quantize evaluates, then done (one
// gather-dequant dispatch wrote the output) or failed (the gathers,
// views and dequantize replay on their own paths).
struct PrologueFold {
  array quant;
  array ids;
  array w;
  array scales;
  array biases;
  // Skipped tape nodes in dependency order (per arm: gather first,
  // then its views outward to the quant input) with the pieces the
  // failure replay needs: tape nodes are detached by eval time.
  struct ReplayStep {
    array node;
    std::shared_ptr<Primitive> prim;
    std::vector<array> inputs;
  };
  std::vector<ReplayStep> replay;
  int bits = 0;
  int group_size = 0;
  int64_t words_per_row = 0;
  int64_t groups_per_row = 0;
  int64_t nrows = 0;
  // Optional fused downstream fast::RMSNorm (MLX_OMARCHY_PROLOGUE_NORM):
  // writes both embed_out (quant) and norm_out in one 256-thread dispatch.
  std::optional<array> norm_out;
  std::optional<array> norm_weight;
  float norm_eps = 0.0f;
  bool norm_done = false;
  enum class State : uint8_t { pending, done, failed } state{State::pending};
  // Set by release_completed() once this plan's refs are
  // dropped: the per-node sweep skips it instead of
  // re-releasing every finished plan on every node.
  bool released{false};
};

// A planned decode GEMV group: pending until its first member
// evaluates, then done (every member and epilogue is written by the
// one dispatch) or failed (every node takes its own path).
struct GemvGroup {
  std::vector<GemvFusionMember> members;
  // SwiGLU store epilogue fold: set at plan time when the group is
  // exactly a chain's gate and up projections. The one dispatch writes
  // silu(gate) * up into this array and no swiglu dispatch exists.
  std::optional<array> swiglu_out;
  // Approximate GeGLU epilogue parameters when the paired epilogue computes
  // gelu_approx(gate) * up instead of silu(gate) * up.
  std::optional<GegluParams> geglu;
  // Out-gate prologue fold: set at plan time when the group's shared x
  // is the deleted Multiply(Sigmoid(gate), out) output. The one
  // dispatch reads gate and out directly and rebuilds x per workgroup.
  std::optional<OutgatePlan> outgate;
  // Trailing fast::RMSNorm epilogue over the single member's Add sum.
  std::optional<ResNormPlan> res_norm;
  bool res_norm_done{false};
  // Fused RMSNorm+RoPE q/k epilogue over two member outputs; the keys
  // side stores through the pair's producer-direct window.
  std::optional<RopeEpiPlan> rope_epi;
  bool rope_epi_done{false};
  enum class State : uint8_t { pending, done, failed } state{State::pending};
  // Set by release_completed() once this plan's refs are
  // dropped: the per-node sweep skips it instead of
  // re-releasing every finished plan on every node.
  bool released{false};
};

struct DenseGemvGroup {
  std::vector<array> nodes;
  std::optional<array> input;
  // Planned producer-direct write of a member's output row into the
  // values cache copy (indexed like |nodes|; empty keeps the member's
  // own buffer).
  std::vector<std::optional<KvDirectWindow>> sum_windows;
  enum class State : uint8_t { pending, done, failed } state{State::pending};
  // Set by release_completed() once this plan's refs are
  // dropped: the per-node sweep skips it instead of
  // re-releasing every finished plan on every node.
  bool released{false};
};

struct SliceUpdatePair {
  explicit SliceUpdatePair(const array& first, const array& second)
      : nodes{first, second} {}

  std::array<array, 2> nodes;
  enum class State : uint8_t { pending, deferred, done, failed } state{
      State::pending};
  // Producer-direct plan: windows[0] is the RoPE (keys) target,
  // windows[1] the GEMV Add-epilogue (values) target. When both
  // producers commit their stores the merged pair dispatch is skipped;
  // any abort unwinds to that dispatch unchanged.
  bool direct{false};
  std::array<std::optional<KvDirectWindow>, 2> windows;
  // Set when the GEMV group stored the values sum into windows[1]:
  // windows[1].node holds the rows, its sum buffer never materializes,
  // and the keys side must now commit too (it runs later by data
  // dependency).
  bool values_committed{false};
  // Inkling QKVR plan: the pair member (0 or 1) that takes the norm
  // node's K output; -1 for every other pair. The norm's eval builds
  // both windows (windows[0] keys) through claim_qkvr_kv_windows.
  int8_t qkvr_keys{-1};
};

// Decode-rows SDPA out-transpose fold: the verify route's (1,H,S,D)
// output feeds a single-consumer Transpose(0,2,1,3) whose view a
// materializing Reshape copies into (1,S,H*D). The rows kernel can
// write the transposed layout straight into the reshape's buffer
// (out_strides[1] head stride D, out_strides[2] row stride H*D),
// deleting the copy dispatch. reshape is the Reshape node; chain
// holds the view nodes between it and the attention so their evals
// skip once the fold fires.
struct SdpaTransposeFold {
  array reshape;
  std::vector<array> chain;
  bool fired{false};
};

struct SdpaOutgateFold {
  SdpaOutgatePlan plan;
  bool fired{false};
  // Set by release_completed() once this plan's refs are
  // dropped: the per-node sweep skips it instead of
  // re-releasing every finished plan on every node.
  bool released{false};
};

struct SdpaOnlineRopePlan {
  array q_rope;
  array k_rope;
  array sdpa;
  array q_raw;
  array k_raw;
  array offset;
  std::optional<array> q_weight;
  std::optional<array> k_weight;
  std::optional<array> q_view;
  std::optional<array> k_view;
  std::shared_ptr<Primitive> q_view_prim;
  std::shared_ptr<Primitive> k_view_prim;
  std::shared_ptr<Primitive> q_rope_prim;
  std::shared_ptr<Primitive> k_rope_prim;
  std::vector<array> q_rope_inputs;
  std::vector<array> k_rope_inputs;
  int q_norm_fold{-1};
  int k_norm_fold{-1};
  size_t pair_index{0};
  bool has_norm{false};
  float eps{0.0f};
  float base{0.0f};
  float scale{1.0f};
  int dims{0};
  SdpaOnlineRopeCtx ctx;
  bool q_skipped{false};
  bool k_skipped{false};
  // Q-side-only fold for the split-K route (M2D-4): the plan skips just
  // the query's rope_rms_norm; the K rope and the KV write run the
  // ordinary path. k_rope/k_raw mirror the q fields; pair_index is
  // unused and the state stays pending until the split route fires.
  bool q_fold_only{false};
  enum class State : uint8_t { pending, k_bound, done, failed } state{
      State::pending};
  // Set by release_completed() once this plan's refs are
  // dropped: the per-node sweep skips it instead of
  // re-releasing every finished plan on every node.
  bool released{false};
};

struct GdnInProjBaFold {
  enum class State : uint8_t { pending, done, failed };
  GdnInProjBaPlan plan;
  array a_node;
  std::shared_ptr<Primitive> a_prim;
  std::vector<array> a_inputs;
  array b_node;
  std::shared_ptr<Primitive> b_prim;
  std::vector<array> b_inputs;
  State state{State::pending};
  // Set by release_completed() once this plan's refs are
  // dropped: the per-node sweep skips it instead of
  // re-releasing every finished plan on every node.
  bool released{false};
};

// Fused MoE weighted expert combination:
// Fused MoE weighted sum (bf16 experts x bf16 or f32 scores -> bf16):
//   bf16 scores:
//     out = Reduce(Sum, Multiply(experts, Broadcast([ExpandDims|Reshape](scores))), axis=-2)
//     [optional: -> Squeeze] [optional: + addend]
//   f32 scores:
//     out = AsType(bf16, Reduce(Sum, Multiply(AsType(f32, experts), Broadcast([ExpandDims|Reshape](scores_f32))), axis=-2))
//     [optional: -> Squeeze] [optional: + addend]
// Replaces 2-5 dispatches with one uvec4 MoeWeightedSumBF16 dispatch (0-ULP bit-exact).
struct MoeWeightedSumFold {
  struct ReplayStep {
    array node;
    std::shared_ptr<Primitive> prim;
    std::vector<array> inputs;
  };
  array out;
  array experts;
  array scores;
  std::optional<array> addend;
  std::uintptr_t scores_parent_id{0};
  uint32_t n_rows{0};
  uint32_t k_experts{0};
  uint32_t d_dim{0};
  bool scores_f32{false};
  std::vector<ReplayStep> replay;
  enum class State : uint8_t { pending, done, failed } state{State::pending};
  // Set by release_completed() once this plan's refs are
  // dropped: the per-node sweep skips it instead of
  // re-releasing every finished plan on every node.
  bool released{false};
};

// Fused MoE softmax + top-K argpartition + take_along_axis [+ renorm]:
//   gates  = Softmax(logits, precise=true)
//   inds   = Slice(ArgPartition(gates, E - K, axis=-1), [..., E-K:E])
//   scores = GatherAxis(gates, inds, axis=-1) [/ Reduce(Sum) -> Broadcast -> Divide]
// Fires at the Slice node (writing both inds and scores in one 256-thread WG
// dispatch per row) and skips Softmax, ArgPartition, GatherAxis [, Sum, Bcast, Div].
struct MoeRouterFold {
  struct ReplayStep {
    array node;
    std::shared_ptr<Primitive> prim;
    std::vector<array> inputs;
  };
  array logits;
  array inds_out;
  array scores_out;
  uint32_t n_rows{0};
  uint32_t num_experts{0};
  uint32_t top_k{0};
  bool renorm{false};
  bool f32_topk_softmax{false};
  // Descending index order: inds = argpartition(-probs, K-1)[..., :K]
  // (qwen2_moe router shape) instead of the ascending tail slice.
  bool desc_inds{false};
  // Pre-fire skipped nodes (Softmax, ArgPartition) replayed if dispatch fails.
  std::vector<ReplayStep> pre_replay;
  // Post-fire skipped nodes (GatherAxis [, Reduce, Broadcast, Divide]).
  std::vector<array> post_skips;
  // Optional fused bf16-weight router matmul feeding Mode 1 (f32 top-K +
  // softmax): replaces Qwen4RouterScoresF32 + MoeRegTopkRenormBF16 with one
  // Qwen4RouterFusedTopkRenormBF16 dispatch via split_ticket_buf.
  bool fused_bf16w{false};
  // Recorded in MoeRouterFold Mode 1 before the fold copies `logits` into
  // `mf.logits` / `mf.pre_replay`, so Bf16RouterMatmulFold knows whether
  // `logits` had no external readers beyond Negative + GatherAxis.
  bool logits_private{false};
  std::optional<array> router_x;
  std::optional<array> router_w;
  std::uintptr_t router_x_parent_id{0};
  std::uintptr_t router_w_parent_id{0};
  uint32_t router_k_dim{0};
  enum class State : uint8_t { pending, done, failed } state{State::pending};
  // Set by release_completed() once this plan's refs are
  // dropped: the per-node sweep skips it instead of
  // re-releasing every finished plan on every node.
  bool released{false};
};

// Fused approximate GELU / GeGLU eager pass:
//   gelu_approx(x) = (0.5 * x) * (1.0 + tanh(c_sqrt2pi * (x + c_cubic * x^3)))
//   [optional: * up]
// Replaces 8 (gelu_approx) or 9 (GeGLU) serial elementwise dispatches with a
// single 8-bf16 uvec4 GegluBF16 dispatch (0-ULP bit-exact).
struct GegluFold {
  struct ReplayStep {
    array node;
    std::shared_ptr<Primitive> prim;
    std::vector<array> inputs;
  };
  array out;
  array gate;
  std::optional<array> up;
  float c_cubic{0.0f};
  float c_sqrt2pi{0.0f};
  std::vector<ReplayStep> replay;
  enum class State : uint8_t { pending, done, failed } state{State::pending};
  // Set by release_completed() once this plan's refs are
  // dropped: the per-node sweep skips it instead of
  // re-releasing every finished plan on every node.
  bool released{false};
};

// Unit-offset RMSNorm weight fold (`rms_norm(x, 1.0 + w)`):
// Skips private `Add(base_w, 1.0)` nodes feeding eligible bf16 RMSNorm /
// AddNormPair / RopeNormFold / RopePair sites and folds `+ 1.0` (bf16-rounded)
// into the norm weight load (0-ULP bit-exact).
struct UnitWeightFold {
  array add_node;
  array base_w;
  std::shared_ptr<Primitive> prim;
  std::vector<array> inputs;
  enum class State : uint8_t { pending, done, replayed } state{State::pending};
  // Set by release_completed() once this plan's refs are
  // dropped: the per-node sweep skips it instead of
  // re-releasing every finished plan on every node.
  bool released{false};
};

// Fused MoE GatherQMM(gate) + GatherQMM(up) + SwiGLU:
//   gate = GatherQMM(x, gate_w, gate_s, gate_b, lhs, rhs, bits=4, gs=64, T)
//   up   = GatherQMM(x, up_w,   up_s,   up_b,   lhs, rhs, bits=4, gs=64, T)
//   out  = silu(gate) * up
// Fires at the outer Multiply node (out), skipping gate, up, Sigmoid, inner
// Multiply (and private const-zero lhs Arange nodes when lhs == 0).
struct GatherQmmSwigluFold {
  struct ReplayStep {
    array node;
    std::shared_ptr<Primitive> prim;
    std::vector<array> inputs;
  };
  array out;
  array x;
  array gate_w;
  array gate_s;
  array gate_b;
  array up_w;
  array up_s;
  array up_b;
  std::optional<array> lhs;
  std::optional<array> rhs;
  uint32_t index_count{0};
  uint32_t n_dim{0};
  uint32_t k_dim{0};
  bool lhs_const_zero{false};
  std::vector<ReplayStep> replay;
  enum class State : uint8_t { pending, done, failed } state{State::pending};
  // Set by release_completed() once this plan's refs are
  // dropped: the per-node sweep skips it instead of
  // re-releasing every finished plan on every node.
  bool released{false};
};

// Fused bf16-weight -> f32-logits router linear projection:
//   x_f32 = [Flatten/Reshape](AsType(f32, x_bf16))
//   w_f32 = AsType(f32, Transpose(w_bf16, {1, 0}))
//   out   = [Unflatten/Reshape](Matmul(x_f32, w_f32))
// Replaces CopyGeneralBF16 (weight transpose) + 2x CastBF16F32 + Matmul with
// a single uvec4 Qwen4RouterScoresF32 (flags=1) dispatch reading bf16 x and
// row-major bf16 w directly.
struct Bf16RouterMatmulFold {
  struct ReplayStep {
    array node;
    std::shared_ptr<Primitive> prim;
    std::vector<array> inputs;
  };
  array out;
  array x;
  array w;
  std::uintptr_t x_parent_id{0};
  std::uintptr_t w_parent_id{0};
  uint32_t m_rows{0};
  uint32_t e_experts{0};
  uint32_t k_dim{0};
  std::vector<ReplayStep> replay;
  enum class State : uint8_t { pending, done, failed } state{State::pending};
  // Set by release_completed() once this plan's refs are
  // dropped: the per-node sweep skips it instead of
  // re-releasing every finished plan on every node.
  bool released{false};
};

// Fused FP GatherQMM (nvfp4/mxfp4/mxfp8, m == 1) + InklingSwigluInterleaved:
// skips the private GatherQMM node and dispatches the direct FP gather matvec
// with flags bit 3 set to apply 0-ULP SoftcappedSwiGLU directly in registers.
struct GatherFpSwigluFold {
  array gather_node;
  std::shared_ptr<Primitive> gather_prim;
  std::vector<array> gather_inputs;
  array swiglu_node;
  float gate_cap{0.0f};
  float up_cap{0.0f};
  enum class State : uint8_t { pending, done, failed } state{State::pending};
  // Set by release_completed() once this plan's refs are
  // dropped: the per-node sweep skips it instead of
  // re-releasing every finished plan on every node.
  bool released{false};
};
// Fused FP GatherQMM (nvfp4 lanes, m == 1) + InklingMoeCombine: skips the
// private GatherQMM node and dispatches the combine gather matvec which
// loops all index_count experts per column chunk, accumulating
// wt[e] * acc_e in registers (one dispatch, bit-identical combine output).
struct GatherFpCombineFold {
  struct ReplayStep {
    array node;
    std::shared_ptr<Primitive> prim;
    std::vector<array> inputs;
  };
  array gather_node;
  std::shared_ptr<Primitive> gather_prim;
  std::vector<array> gather_inputs;
  array combine_node;
  array wt;
  // Private view nodes between the gather and the combine (the model's
  // m == 1 squeeze), in producer-to-consumer order for failure replay.
  std::vector<ReplayStep> extra_replay;
  enum class State : uint8_t { pending, done, failed } state{State::pending};
  // Set by release_completed() once this plan's refs are
  // dropped: the per-node sweep skips it instead of
  // re-releasing every finished plan on every node.
  bool released{false};
};
// InklingMoeCombine + InklingPostMlpConvRes (decode, L == 1): skips the
// private combine node; the conv-res split kernel forms x from the combine's
// expert rows and routing weights (one dispatch fewer per MoE layer, the
// same bits). Where the expert rows come from a private nvfp4 GatherQMM (the
// expert output GEMM) through private views and the NormApply fold owns the
// conv-res, the fold skips the gather and the views too: one lanes-8 gather
// dispatch with the combine and the split pass as an epilogue writes the
// conv-res outputs, and the NormApply fold's consumer forms the RMS
// partials from the unscaled row (one dispatch and one wave fewer again).
// MLX_OMARCHY_INKLING_GATHER_CONVRES=0 keeps the gather.
struct MoeCombineConvResFold {
  array combine_node;
  std::shared_ptr<Primitive> combine_prim;
  std::vector<array> combine_inputs;
  array conv_node;
  // The gather, then the views, in producer order; empty when the gather
  // is not folded.
  std::vector<GatherFpCombineFold::ReplayStep> gather_steps;
  enum class State : uint8_t { pending, done, failed } state{State::pending};
  // Set by release_completed() once this plan's refs are
  // dropped: the per-node sweep skips it instead of
  // re-releasing every finished plan on every node.
  bool released{false};
};
// QuantizedMatmul (the o_proj) + InklingPostAttnConvNorm (decode, B == L ==
// 1): skips the private o_proj node; one GEMV dispatch with the conv-norm
// split pass as a per-column epilogue writes the conv-norm outputs, and the
// NormApply fold's consumer forms the RMS partials from the unscaled row
// (one dispatch and one wave fewer per attention layer, the same bits).
// MLX_OMARCHY_INKLING_OPROJ_CONVRES=0 disables it.
struct QmmConvResFold {
  array qmm_node;
  std::shared_ptr<Primitive> qmm_prim;
  std::vector<array> qmm_inputs;
  array conv_node;
  enum class State : uint8_t { pending, done, failed } state{State::pending};
  // Set by release_completed() once this plan's refs are
  // dropped: the per-node sweep skips it instead of
  // re-releasing every finished plan on every node.
  bool released{false};
};
// QuantizedMatmul (a sublayer's Q4 g64 output projection: GDN out_proj,
// attention o_proj) + HcInject (decode, one row): skips the private
// projection node; one GEMV dispatch adds x * inject into every
// hyper-connection stream as a per-column epilogue (one dispatch, one
// barrier and the projected row's store and load fewer per sublayer, the
// same bits). MLX_OMARCHY_QMM_HC_INJECT=0/1 overrides the per-part default
// (qmm_hc_inject_default_part).
struct QmmHcInjectFold {
  array qmm_node;
  std::shared_ptr<Primitive> qmm_prim;
  std::vector<array> qmm_inputs;
  array inject_node;
  enum class State : uint8_t { pending, done, failed } state{State::pending};
  // Set by release_completed() once this plan's refs are
  // dropped: the per-node sweep skips it instead of
  // re-releasing every finished plan on every node.
  bool released{false};
};
// InklingPostAttnConvNorm / InklingPostMlpConvRes + DepthAttention(Norm):
// the producer's split pass skips its NormApply and the consumer's vec4
// kernel applies the RMS scale as it loads the row (one dispatch fewer per
// site, the same bits). The state holds no arrays, so it adds no handle to
// either node. `produced` is set once the producer has dispatched.
struct NormApplyFold {
  std::uintptr_t consumer_id{0};
  bool normed_in_tape{false};
  bool produced{false};
  NormApplyDeferral deferral;
};
// Eager full-chain GDN decode fold for unpatched models (e.g., Qwen4):
//   Concatenate(conv_state, mixed_qkv) -> Convolution(dw, K=4) -> SiLU ->
//   Split(q, k, v) -> normalize_qk(q, k) -> GatedDeltaUpdate(raw) ->
//   RMSNormGated(out, gate=z, silu|sigmoid)
//   [+ Slice(-3:) -> Contiguous -> conv_state_out]
// Collapses ~13-16 dispatches per GDN layer into one
// GatedDeltaDecodeConvNormBF16Sg32Fast dispatch (0 new kernels, M1-M6).
struct GdnEagerConvFold {
  struct ReplayStep {
    array node;
    std::shared_ptr<Primitive> prim;
    std::vector<array> inputs;
  };
  array y_out;
  array hf_out;
  std::optional<array> conv_state_out;
  array conv_state;
  array mixed_qkv;
  array conv_w;
  array a_in;
  array b_in;
  array A_log;
  array dt_bias;
  array h0;
  array norm_gate;
  array norm_w;
  uint32_t hk{0};
  uint32_t hv{0};
  uint32_t key_dim{0};
  uint32_t conv_dim{0};
  float qk_eps{0.0f};
  float qk_scale_q{0.0f};
  float qk_scale_k{0.0f};
  float norm_eps{0.0f};
  bool sigmoid_gate{false};
  bool a_log_f32{false};
  // Anchors for fold-plan template extraction.
  std::uintptr_t concat_id{0};
  std::uintptr_t conv_id{0};
  std::uintptr_t gdn_id{0};
  std::uintptr_t norm_id{0};
  std::uintptr_t gate_owner_id{0};
  std::vector<ReplayStep> pre_replay;
  std::vector<array> post_skips;
  enum class State : uint8_t { pending, done, failed } state{State::pending};
  // Set by release_completed() once this plan's refs are
  // dropped: the per-node sweep skips it instead of
  // re-releasing every finished plan on every node.
  bool released{false};
};


// Fused MoE down-projection GatherQMM(Q4, gs=64, m==1, bf16) + weighted expert sum:
//   Form A (f32 scores, e.g. Qwen4):
//     g = GatherQMM(x, w, s, b, lhs, rhs, Affine, bits=4, gs=64, T) -> [Squeeze]
//     out = AsType(bf16, [Squeeze](Reduce(Sum, Multiply(AsType(f32, g),
//           Broadcast([ExpandDims|Reshape](scores_f32))), axis=-2)))
//   Form B (bf16 scores, e.g. Qwen3.5/3.6/DeepSeek/GLM):
//     g = GatherQMM(x, w, s, b, lhs, rhs, Affine, bits=4, gs=64, T) -> [Squeeze]
//     out = [Squeeze](Reduce(Sum, Multiply(g,
//           Broadcast([ExpandDims|Reshape](scores_bf16))), axis=-2))
// Replaces GatherQMM + [Cast] + Multiply + ReduceSum + [Cast] (plus optional
// private identity/zero Arange lhs chain) with one GatherQmmQ4W2R4S8BF16
// dispatch (params.flags & 1u), eliminating the [M, top_k, N] DRAM round-trip
// with 0-ULP bit-exact parity.
struct GatherQmmWsumFold {
  struct ReplayStep {
    array node;
    std::shared_ptr<Primitive> prim;
    std::vector<array> inputs;
  };
  array out;
  array x;
  array w;
  array s;
  array b;
  std::optional<array> lhs;
  array rhs;
  array scores;
  std::uintptr_t gather_id{0};
  std::uintptr_t scores_parent_id{0};
  uint32_t m_tokens{0};
  uint32_t top_k{0};
  uint32_t n_dim{0};
  uint32_t k_dim{0};
  bool w_is_f32{false};
  bool prod_round_bf16{false};
  bool lhs_ident{false};
  bool lhs_zero{false};
  bool is_f16{false};
  // Optional fused post-combine epilogues (bf16 only, GatherQmmQ4W2R2S4MoeEpiBF16):
  //   has_shared_residual: fast::MoeSharedResidual(out, shared_expert, shared_gate)
  //   has_hc_inject:       fast::HcInject(hyper, out, inject, hc_streams)
  std::optional<array> shared_expert;
  std::optional<array> shared_gate;
  std::optional<array> hyper;
  std::optional<array> inject;
  std::uintptr_t shared_node_id{0};
  std::uintptr_t hc_node_id{0};
  uint32_t hc_streams{0};
  bool has_shared_residual{false};
  bool has_hc_inject{false};
  std::vector<ReplayStep> replay;
  enum class State : uint8_t { pending, done, failed } state{State::pending};
  // Set by release_completed() once this plan's refs are
  // dropped: the per-node sweep skips it instead of
  // re-releasing every finished plan on every node.
  bool released{false};
};
// Fused eager RMSNorm + sigmoid/silu gate (bf16 -> f32 -> bf16):
//   normed = fast::RMSNorm(x, w, eps)                     (bf16)
//   out = AsType(bf16, Multiply(AsType(f32, normed), act(AsType(f32, gate))))
// where act(g) is Sigmoid(g) (sigmoid_only=true, Qwen4) or g * Sigmoid(g)
// (sigmoid_only=false, SiLU). Replaces 6-7 dispatches with one
// FastNormGatedOnly(Apple)BF16 dispatch (0-ULP bit-exact).
struct NormGatedFold {
  struct ReplayStep {
    array node;
    std::shared_ptr<Primitive> prim;
    std::vector<array> inputs;
    size_t expected_uses{1};
  };
  array out;
  array x;
  array w;
  array gate;
  std::uintptr_t norm_id{0};
  std::uintptr_t cast_gate_id{0};
  float eps{1e-6f};
  bool sigmoid_only{true};
  std::vector<ReplayStep> replay;
  enum class State : uint8_t { pending, done, failed } state{State::pending};
  // Set by release_completed() once this plan's refs are
  // dropped: the per-node sweep skips it instead of
  // re-releasing every finished plan on every node.
  bool released{false};
};


// MLX_OMARCHY_ROLE_PREFILTER=0 disables the union-membership index end
// to end: prepare() neither allocates it nor wires the insert marks,
// and the role walk probes every table as it did before the index.
const bool role_prefilter_on = [] {
  const char* env = omarchy::env_str("MLX_OMARCHY_ROLE_PREFILTER");
  return env == nullptr || std::string(env) != "0";
}();

// unordered_map subclass that marks every newly inserted key in a shared
// flat membership index (track_). try_eval_eager_fusion probes ~40 role
// tables per tape node; one membership lookup replaces ~45 misses for
// the ~90% of nodes that carry no role at all. Over-inclusion is safe:
// an erased or stale mark just costs the same walk it would have done.
template <typename V>
class RoleMap : public std::unordered_map<std::uintptr_t, V> {
  using Base = std::unordered_map<std::uintptr_t, V>;

 public:
  TapeIndex<std::uint8_t>* track_ = nullptr;

  V& operator[](std::uintptr_t key) {
    auto r = Base::try_emplace(key);
    if (r.second) {
      track(key);
    }
    return r.first->second;
  }

  template <class... Args>
  auto emplace(Args&&... args) {
    auto r = Base::emplace(std::forward<Args>(args)...);
    if (r.second) {
      track(r.first->first);
    }
    return r;
  }

  template <class... Args>
  auto insert(Args&&... args) {
    auto r = Base::insert(std::forward<Args>(args)...);
    if (r.second) {
      track(r.first->first);
    }
    return r;
  }

  template <class... Args>
  auto insert_or_assign(Args&&... args) {
    auto r = Base::insert_or_assign(std::forward<Args>(args)...);
    if (r.second) {
      track(r.first->first);
    }
    return r;
  }

  template <class... Args>
  auto try_emplace(Args&&... args) {
    auto r = Base::try_emplace(std::forward<Args>(args)...);
    if (r.second) {
      track(r.first->first);
    }
    return r;
  }

 private:
  void track(std::uintptr_t key) {
    if (track_ != nullptr) {
      (*track_)[key] = 1;
    }
  }
};

struct EagerFusionState {
  RoleMap<EagerRole> roles;
  std::unordered_map<std::uintptr_t, FusedChain> chains;
  // Generic elementwise-chain plans index this directly (elem_* roles
  // carry the slot), avoiding per-member map lookups and per-chain
  // node allocation on the eval hot path.
  std::vector<FusedChain> elem_chains;
  // Widening AsType (bf16/f16/etc -> f32) whose only tape consumer is an
  // elem-chain member: the chain binds the pre-cast buffer as its leaf
  // and the cast is skip-evaluated. If the member's try_add fails, the
  // eval-side settle hook materializes the skipped cast on demand.
  // as_node.id() -> index into chain_dead_cast_nodes.
  TapeIndex<size_t> chain_dead_casts;
  std::vector<array> chain_dead_cast_nodes;
  // Pre-cast source and primitive captured at plan time: the tape loop
  // detaches the skipped node, so eval must never read its inputs.
  std::vector<array> chain_dead_cast_sources;
  std::vector<std::shared_ptr<Primitive>> chain_dead_cast_prims;
  TapeIndex<size_t> gemv_roles;
  std::vector<GemvGroup> gemv_groups;
  TapeIndex<size_t> res_norm_skip_roles;
  std::vector<SdpaTransposeFold> sdpa_transpose_folds;
  // attention out array id -> fold index; reshape/view ids -> fold index
  RoleMap<size_t> sdpa_transpose_plans;
  RoleMap<size_t> sdpa_transpose_skip_roles;
  std::vector<SdpaOutgateFold> sdpa_outgate_folds;
  RoleMap<size_t> sdpa_outgate_plans;
  RoleMap<size_t> sdpa_outgate_skip_roles;
  std::vector<InklingMgBatchFold> inkling_mg_batch_folds;
  RoleMap<size_t> inkling_mg_batch_roles;
  std::vector<SdpaOnlineRopePlan> sdpa_online_rope_plans;
  RoleMap<size_t> sdpa_online_rope_skip_roles;
  RoleMap<size_t> sdpa_online_rope_su_roles;
  RoleMap<size_t> sdpa_online_rope_roles;
  TapeIndex<size_t> dense_gemv_roles;
  std::vector<DenseGemvGroup> dense_gemv_groups;
  TapeIndex<size_t> slice_update_roles;
  std::vector<SliceUpdatePair> slice_update_pairs;
  TapeIndex<size_t> rope_redirect_roles;
  TapeIndex<size_t> reshape_redirect_roles;
  TapeIndex<size_t> qkvr_redirect_roles;
  TapeIndex<size_t> rope_pair_roles;
  std::vector<RopePair> rope_pairs;
  TapeIndex<size_t> add_norm_roles;
  std::vector<AddNormPair> add_norm_pairs;
  TapeIndex<size_t> norm_norm_roles;
  std::vector<NormNormPair> norm_norm_pairs;
  TapeIndex<size_t> cast_norm_roles;
  std::vector<CastNormPair> cast_norm_pairs;
  TapeIndex<size_t> norm_add_roles;
  std::vector<NormAddFold> norm_adds;
  TapeIndex<size_t> rope_norm_skip_roles;
  TapeIndex<size_t> rope_norm_roles;
  std::vector<RopeNormFold> rope_norms;
  TapeIndex<size_t> prologue_skip_roles;
  TapeIndex<size_t> prologue_fold_roles;
  TapeIndex<size_t> prologue_norm_skip_roles;
  std::vector<PrologueFold> prologue_folds;
  TapeIndex<size_t> gdn_ba_skip_roles;
  TapeIndex<size_t> gdn_ba_roles;
  std::vector<GdnInProjBaFold> gdn_ba_folds;
  TapeIndex<size_t> moe_wsum_skip_roles;
  TapeIndex<size_t> moe_wsum_roles;
  std::vector<MoeWeightedSumFold> moe_wsum_folds;
  TapeIndex<size_t> moe_router_skip_roles;
  TapeIndex<size_t> moe_router_roles;
  std::vector<MoeRouterFold> moe_router_folds;
  TapeIndex<size_t> geglu_skip_roles;
  TapeIndex<size_t> geglu_roles;
  std::vector<GegluFold> geglu_folds;
  TapeIndex<size_t> unit_weight_skip_roles;
  std::vector<UnitWeightFold> unit_weight_folds;
  // Test seam: ids registered via register_skip_claim_for_test() behave
  // like foreign skip claims whose owner never fires.
  TapeIndex<size_t> test_skip_roles;
  TapeIndex<size_t> gather_swiglu_skip_roles;
  TapeIndex<size_t> gather_swiglu_roles;
  std::vector<GatherQmmSwigluFold> gather_swiglu_folds;
  static constexpr uint32_t kRouterBf16wFireBit = 1u << 31u;
  static constexpr uint32_t kRouterBf16wIdxMask = (1u << 31u) - 1u;
  TapeIndex<uint32_t> router_bf16w_roles;
  std::vector<Bf16RouterMatmulFold> router_bf16w_folds;
  TapeIndex<size_t> gather_fp_swiglu_skip_roles;
  TapeIndex<size_t> gather_fp_swiglu_roles;
  std::vector<GatherFpSwigluFold> gather_fp_swiglu_folds;
  TapeIndex<size_t> gather_fp_combine_skip_roles;
  TapeIndex<size_t> gather_fp_combine_roles;
  std::vector<GatherFpCombineFold> gather_fp_combine_folds;
  TapeIndex<size_t> moe_combine_convres_skip_roles;
  TapeIndex<size_t> moe_combine_convres_roles;
  std::vector<MoeCombineConvResFold> moe_combine_convres_folds;
  TapeIndex<size_t> qmm_convres_skip_roles;
  TapeIndex<size_t> qmm_convres_roles;
  std::vector<QmmConvResFold> qmm_convres_folds;
  TapeIndex<size_t> qmm_hc_inject_skip_roles;
  TapeIndex<size_t> qmm_hc_inject_roles;
  std::vector<QmmHcInjectFold> qmm_hc_inject_folds;
  TapeIndex<size_t> norm_apply_producer_roles;
  TapeIndex<size_t> norm_apply_consumer_roles;
  std::vector<NormApplyFold> norm_apply_folds;
  static constexpr uint32_t kGroupedRmsFireBit = 1u << 31u;
  static constexpr uint32_t kGroupedRmsIdxMask = (1u << 31u) - 1u;
  struct GroupedRmsNormFold {
    struct ReplayStep {
      array node;
      std::shared_ptr<Primitive> prim;
      std::vector<array> inputs;
    };
    array out;
    array x;
    array w_one;
    array w;
    std::uintptr_t x_parent_id{0};
    std::uintptr_t w_one_parent_id{0};
    std::uintptr_t w_parent_id{0};
    uint32_t num_groups{0};
    uint32_t group_dim{0};
    uint32_t total_rows{0};
    float eps{1e-6f};
    std::vector<ReplayStep> replay;
    enum class State : uint8_t { pending, done, failed } state{State::pending};
    // Set by release_completed() once this plan's refs are
    // dropped: the per-node sweep skips it instead of
    // re-releasing every finished plan on every node.
    bool released{false};
  };
  TapeIndex<uint32_t> grouped_rms_roles;
  std::vector<GroupedRmsNormFold> grouped_rms_folds;
  TapeIndex<size_t> norm_gated_skip_roles;
  TapeIndex<size_t> norm_gated_roles;
  std::vector<NormGatedFold> norm_gated_folds;
  static constexpr uint32_t kGatherWsumFireBit = 1u << 31u;
  static constexpr uint32_t kGatherWsumIdxMask = (1u << 31u) - 1u;
  TapeIndex<uint32_t> gather_wsum_roles;
  std::vector<GatherQmmWsumFold> gather_wsum_folds;
  TapeIndex<size_t> gdn_conv_skip_roles;
  TapeIndex<size_t> gdn_conv_roles;
  std::vector<GdnEagerConvFold> gdn_conv_folds;

  // Union membership index over every *_roles/*_plans/*_skip_roles key:
  // set by the RoleMap/TapeIndex track_ hooks wired in prepare(). One
  // find() here replaces ~45 per-table probes for roleless nodes.
  TapeIndex<std::uint8_t> role_members;

  void prepare(std::size_t tape_size) {
    {
      role_members.prepare(tape_size);
      roles.track_ = &role_members;
      gemv_roles.track_ = &role_members;
      res_norm_skip_roles.track_ = &role_members;
      sdpa_transpose_plans.track_ = &role_members;
      sdpa_transpose_skip_roles.track_ = &role_members;
      sdpa_outgate_plans.track_ = &role_members;
      sdpa_outgate_skip_roles.track_ = &role_members;
      inkling_mg_batch_roles.track_ = &role_members;
      sdpa_online_rope_skip_roles.track_ = &role_members;
      sdpa_online_rope_su_roles.track_ = &role_members;
      sdpa_online_rope_roles.track_ = &role_members;
      dense_gemv_roles.track_ = &role_members;
      slice_update_roles.track_ = &role_members;
      rope_redirect_roles.track_ = &role_members;
      reshape_redirect_roles.track_ = &role_members;
      qkvr_redirect_roles.track_ = &role_members;
      rope_pair_roles.track_ = &role_members;
      add_norm_roles.track_ = &role_members;
      norm_norm_roles.track_ = &role_members;
      cast_norm_roles.track_ = &role_members;
      norm_add_roles.track_ = &role_members;
      rope_norm_skip_roles.track_ = &role_members;
      rope_norm_roles.track_ = &role_members;
      prologue_skip_roles.track_ = &role_members;
      prologue_fold_roles.track_ = &role_members;
      prologue_norm_skip_roles.track_ = &role_members;
      gdn_ba_skip_roles.track_ = &role_members;
      gdn_ba_roles.track_ = &role_members;
      moe_wsum_skip_roles.track_ = &role_members;
      moe_wsum_roles.track_ = &role_members;
      moe_router_skip_roles.track_ = &role_members;
      moe_router_roles.track_ = &role_members;
      geglu_skip_roles.track_ = &role_members;
      geglu_roles.track_ = &role_members;
      unit_weight_skip_roles.track_ = &role_members;
      test_skip_roles.track_ = &role_members;
      gather_swiglu_skip_roles.track_ = &role_members;
      gather_swiglu_roles.track_ = &role_members;
      router_bf16w_roles.track_ = &role_members;
      gather_fp_swiglu_skip_roles.track_ = &role_members;
      gather_fp_swiglu_roles.track_ = &role_members;
      gather_fp_combine_skip_roles.track_ = &role_members;
      gather_fp_combine_roles.track_ = &role_members;
      moe_combine_convres_skip_roles.track_ = &role_members;
      moe_combine_convres_roles.track_ = &role_members;
      qmm_convres_skip_roles.track_ = &role_members;
      qmm_convres_roles.track_ = &role_members;
      qmm_hc_inject_skip_roles.track_ = &role_members;
      qmm_hc_inject_roles.track_ = &role_members;
      norm_apply_producer_roles.track_ = &role_members;
      norm_apply_consumer_roles.track_ = &role_members;
      grouped_rms_roles.track_ = &role_members;
      norm_gated_skip_roles.track_ = &role_members;
      norm_gated_roles.track_ = &role_members;
      gather_wsum_roles.track_ = &role_members;
      gdn_conv_skip_roles.track_ = &role_members;
      gdn_conv_roles.track_ = &role_members;
      chain_dead_casts.track_ = &role_members;
    }

    chain_dead_casts.prepare(tape_size * 2);
    chain_dead_cast_nodes.clear();
    chain_dead_cast_sources.clear();
    chain_dead_cast_prims.clear();
    gemv_roles.prepare(tape_size);
    res_norm_skip_roles.prepare(tape_size);
    dense_gemv_roles.prepare(tape_size);
    slice_update_roles.prepare(tape_size);
    rope_redirect_roles.prepare(tape_size);
    reshape_redirect_roles.prepare(tape_size);
    qkvr_redirect_roles.prepare(tape_size);
    rope_pair_roles.prepare(tape_size);
    add_norm_roles.prepare(tape_size);
    rope_norm_skip_roles.prepare(tape_size);
    rope_norm_roles.prepare(tape_size);
    prologue_skip_roles.prepare(tape_size);
    prologue_fold_roles.prepare(tape_size);
    prologue_norm_skip_roles.prepare(tape_size);
    gdn_ba_skip_roles.prepare(tape_size);
    gdn_ba_roles.prepare(tape_size);
    moe_wsum_skip_roles.prepare(tape_size);
    moe_wsum_roles.prepare(tape_size);
    moe_router_skip_roles.prepare(tape_size);
    moe_router_roles.prepare(tape_size);
    geglu_skip_roles.prepare(tape_size);
    geglu_roles.prepare(tape_size);
    unit_weight_skip_roles.prepare(tape_size);
    test_skip_roles.prepare(tape_size);
    gather_swiglu_skip_roles.prepare(tape_size);
    gather_swiglu_roles.prepare(tape_size);
    router_bf16w_roles.prepare(tape_size);
    gather_fp_swiglu_skip_roles.prepare(tape_size);
    gather_fp_swiglu_roles.prepare(tape_size);
    gather_fp_combine_skip_roles.prepare(tape_size);
    gather_fp_combine_roles.prepare(tape_size);
    moe_combine_convres_skip_roles.prepare(tape_size);
    moe_combine_convres_roles.prepare(tape_size);
    qmm_convres_skip_roles.prepare(tape_size);
    qmm_convres_roles.prepare(tape_size);
    qmm_hc_inject_skip_roles.prepare(tape_size);
    qmm_hc_inject_roles.prepare(tape_size);
    norm_apply_producer_roles.prepare(tape_size);
    norm_apply_consumer_roles.prepare(tape_size);
    grouped_rms_roles.prepare(tape_size);
    norm_gated_skip_roles.prepare(tape_size);
    norm_gated_roles.prepare(tape_size);
    gather_wsum_roles.prepare(tape_size);
    gdn_conv_skip_roles.prepare(tape_size);
    gdn_conv_roles.prepare(tape_size);
    norm_norm_roles.prepare(tape_size);
    cast_norm_roles.prepare(tape_size);
    norm_add_roles.prepare(tape_size);
  }

  // Called when the scope ends and the state returns to the pool: drops
  // every array reference the plans held so buffers can be reused
  // between evals. Container capacity is kept for the next scope.
  void reset() {
    roles.clear();
    chains.clear();
    for (auto& chain : elem_chains) {
      chain.reset_for_eval();
    }
    gemv_groups.clear();
    dense_gemv_groups.clear();
    slice_update_pairs.clear();
    rope_pairs.clear();
    add_norm_pairs.clear();
    norm_norm_pairs.clear();
    cast_norm_pairs.clear();
    norm_adds.clear();
    rope_norms.clear();
    prologue_folds.clear();
    gdn_ba_folds.clear();
    moe_wsum_folds.clear();
    moe_router_folds.clear();
    geglu_folds.clear();
    unit_weight_folds.clear();
    gather_swiglu_folds.clear();
    router_bf16w_folds.clear();
    gather_fp_swiglu_folds.clear();
    gather_fp_combine_folds.clear();
    moe_combine_convres_folds.clear();
    qmm_convres_folds.clear();
    qmm_hc_inject_folds.clear();
    norm_apply_folds.clear();
    grouped_rms_folds.clear();
    norm_gated_folds.clear();
    gather_wsum_folds.clear();
    gdn_conv_folds.clear();
    chain_dead_cast_nodes.clear();
    chain_dead_cast_sources.clear();
    chain_dead_cast_prims.clear();
    sdpa_transpose_folds.clear();
    sdpa_transpose_plans.clear();
    sdpa_transpose_skip_roles.clear();
    sdpa_outgate_folds.clear();
    sdpa_outgate_plans.clear();
    sdpa_outgate_skip_roles.clear();
    inkling_mg_batch_folds.clear();
    inkling_mg_batch_roles.clear();
    sdpa_online_rope_plans.clear();
    sdpa_online_rope_skip_roles.clear();
    sdpa_online_rope_su_roles.clear();
    sdpa_online_rope_roles.clear();
    detachable_members.clear();
  }

  // Claimed members whose owning plan reached a terminal state before
  // the member's own settle dispatch: the settle loop detaches them
  // right after they run, so their inputs() stop pinning producers.
  std::unordered_set<std::uintptr_t> detachable_members;

  // Drop the planner's array handles on plans that reached a terminal
  // state. Claim checks early-return on done/failed before reading the
  // stashed nodes, so the refs are dead weight once a plan fires: each
  // is a strong array copy and holds its buffer live (and counted) until
  // reset() at scope end. Releasing at fire lets the buffers die at last
  // use like unclaimed nodes; the batch binding keeps them physically
  // alive until submit regardless (issue #1385: +0.6 GB at 512-token
  // prefill on 4B). Runs once per tape node. slice_update_pairs,
  // sdpa_transpose_folds (self-releasing) and elem_chains are excluded:
  // the first re-pends for replay, the chains own their own lifecycle.
  void release_completed() {
    const array dead(0.0f);
    // Producer handles: drop the plan's copy only. Member handles
    // (claimed tape nodes the plan owns): also clear the shared desc's
    // input list — member/skip nodes are excluded from the settle-path
    // detach, so their inputs() keep producer intermediates live until
    // reset() without this. Clearing inputs on a member copy is safe at
    // terminal states: claims are unique per node, so no pending plan
    // can need the member's inputs again.
    auto release = [&dead](array& a) { a = dead; };
    // Member handles (claimed tape nodes): the member still dispatches at
    // its own settle position and reads inputs() there, so clearing is
    // only legal once the member itself has run. Dispatched members are
    // cleared in place; pending members are recorded so the settle loop
    // detaches them right after their own dispatch instead of retaining
    // producer intermediates until reset().
    auto release_member = [this, &dead](array& a) {
      if (a.status() != array::Status::unscheduled ||
          a.data_shared_ptr() != nullptr) {
        a.inputs().clear();
      } else {
        detachable_members.insert(a.id());
      }
      a = dead;
    };
    auto release_member_opt = [this, &dead](std::optional<array>& a) {
      if (a) {
        if (a->status() != array::Status::unscheduled ||
            a->data_shared_ptr() != nullptr) {
          a->inputs().clear();
        } else {
          detachable_members.insert(a->id());
        }
        a = dead;
      }
    };
    auto release_opt = [&dead](std::optional<array>& a) {
      if (a) {
        a = dead;
      }
    };
    // A window's node is the cache SliceUpdate. bind_kv_window_storage gives
    // it storage when its producer fires, ahead of the node's own turn, and
    // that turn still reads inputs()[0] to alias the output to the cache. So
    // storage does not show that the node ran; only its status does.
    auto release_window_opt = [this, &dead, &release_member](
                                  std::optional<KvDirectWindow>& w) {
      if (!w) {
        return;
      }
      if (w->node.status() != array::Status::unscheduled) {
        w->node.inputs().clear();
      } else {
        detachable_members.insert(w->node.id());
      }
      w->node = dead;
      release_member(w->base);
    };
    auto release_steps = [&dead, &release_member](auto& steps) {
      for (auto& step : steps) {
        release_member(step.node);
        step.inputs.clear();
      }
      steps.clear();
    };
    for (auto& pair : add_norm_pairs) {
      if ((pair.state == AddNormPair::State::done ||
          pair.state == AddNormPair::State::failed) &&
          !pair.released) {
          pair.released = true;
          ++test_release_count_;
        for (auto& n : pair.nodes) {
          release_member(n);
        }
      }
    }
    for (auto& fold : norm_adds) {
      if ((fold.state == NormAddFold::State::done ||
          fold.state == NormAddFold::State::failed) &&
          !fold.released) {
          fold.released = true;
          ++test_release_count_;
        release_member(fold.pre);
        release_member(fold.add);
        release_member_opt(fold.norm);
      }
    }
    for (auto& pair : norm_norm_pairs) {
      if ((pair.state == NormNormPair::State::done ||
          pair.state == NormNormPair::State::failed) &&
          !pair.released) {
          pair.released = true;
          ++test_release_count_;
        for (auto& n : pair.nodes) {
          release_member(n);
        }
      }
    }
    for (auto& pair : cast_norm_pairs) {
      if ((pair.state == CastNormPair::State::done ||
          pair.state == CastNormPair::State::failed) &&
          !pair.released) {
          pair.released = true;
          ++test_release_count_;
        for (auto& n : pair.nodes) {
          release_member(n);
        }
      }
    }
    for (auto& pair : rope_pairs) {
      if ((pair.state == RopePair::State::done ||
          pair.state == RopePair::State::failed) &&
          !pair.released) {
          pair.released = true;
          ++test_release_count_;
        // A norm-carrying member shares its desc with the linked
        // rope_norms fold: detach the member only once that fold is
        // terminal too, else a pending fold's replay loses its inputs.
        for (int i = 0; i < 2; ++i) {
          const int fi = pair.norm_folds[i];
          const bool folded =
              fi >= 0 && fi < static_cast<int>(rope_norms.size()) &&
              (rope_norms[fi].state == RopeNormFold::State::done ||
               rope_norms[fi].state == RopeNormFold::State::failed);
          if (fi < 0 || folded) {
            release_member(pair.nodes[i]);
          } else {
            release(pair.nodes[i]);
          }
        }
      }
    }
    for (auto& fold : rope_norms) {
      if ((fold.state == RopeNormFold::State::done ||
          fold.state == RopeNormFold::State::failed) &&
          !fold.released) {
          fold.released = true;
          ++test_release_count_;
        release_member(fold.norm);
        release_member(fold.rope);
        release_member_opt(fold.view);
        release(fold.x);
        release(fold.w);
      }
    }
    for (auto& fold : prologue_folds) {
      if ((fold.state == PrologueFold::State::done ||
          fold.state == PrologueFold::State::failed) &&
          !fold.released) {
          fold.released = true;
          ++test_release_count_;
        release(fold.quant);
        release(fold.ids);
        release(fold.w);
        release(fold.scales);
        release(fold.biases);
        release_steps(fold.replay);
        release_opt(fold.norm_out);
        release_opt(fold.norm_weight);
      }
    }
    for (auto& fold : gdn_ba_folds) {
      if ((fold.state == GdnInProjBaFold::State::done ||
          fold.state == GdnInProjBaFold::State::failed) &&
          !fold.released) {
          fold.released = true;
          ++test_release_count_;
        release(fold.plan.x);
        release(fold.plan.w_a);
        release(fold.plan.s_a);
        release(fold.plan.b_a);
        release(fold.plan.w_b);
        release(fold.plan.s_b);
        release(fold.plan.b_b);
        release_member(fold.a_node);
        fold.a_inputs.clear();
        release_member(fold.b_node);
        fold.b_inputs.clear();
      }
    }
    for (auto& group : gemv_groups) {
      if ((group.state == GemvGroup::State::done ||
          group.state == GemvGroup::State::failed) &&
          !group.released) {
          group.released = true;
          ++test_release_count_;
        for (auto& member : group.members) {
          release_member(member.node);
          release_member_opt(member.epilogue);
          release_member_opt(member.addend);
          release_window_opt(member.sum_window);
          if (member.out_view) {
            release_member(member.out_view->parent);
            member.out_view.reset();
          }
        }
        release_member_opt(group.swiglu_out);
        if (group.outgate) {
          release(group.outgate->gate);
          release(group.outgate->out);
          release_member(group.outgate->x);
          group.outgate.reset();
        }
        if (group.res_norm) {
          release_member(group.res_norm->out);
          release(group.res_norm->weight);
          group.res_norm.reset();
        }
        if (group.rope_epi) {
          for (auto* side : {&group.rope_epi->q, &group.rope_epi->k}) {
            release_member(side->rope);
            side->view_chain.clear();
            release_window_opt(side->window);
          }
          group.rope_epi.reset();
        }
      }
    }
    for (auto& group : dense_gemv_groups) {
      if ((group.state == DenseGemvGroup::State::done ||
          group.state == DenseGemvGroup::State::failed) &&
          !group.released) {
          group.released = true;
          ++test_release_count_;
        for (auto& n : group.nodes) {
          release_member(n);
        }
        release_opt(group.input);
        for (auto& w : group.sum_windows) {
          release_window_opt(w);
        }
      }
    }
    for (auto& plan : sdpa_online_rope_plans) {
      if ((plan.state == SdpaOnlineRopePlan::State::done ||
          plan.state == SdpaOnlineRopePlan::State::failed) &&
          !plan.released) {
          plan.released = true;
          ++test_release_count_;
        release_member(plan.q_rope);
        release_member(plan.k_rope);
        release_member(plan.sdpa);
        release(plan.q_raw);
        release(plan.k_raw);
        release(plan.offset);
        release_opt(plan.q_weight);
        release_opt(plan.k_weight);
        release_member_opt(plan.q_view);
        release_member_opt(plan.k_view);
        plan.q_rope_inputs.clear();
        plan.k_rope_inputs.clear();
      }
    }
    for (auto& fold : sdpa_outgate_folds) {
      if ((fold.fired) &&
          !fold.released) {
          fold.released = true;
          ++test_release_count_;
        release_member(fold.plan.tail);
        release(fold.plan.gate_src);
      }
    }
    for (auto& fold : moe_wsum_folds) {
      if ((fold.state == MoeWeightedSumFold::State::done ||
          fold.state == MoeWeightedSumFold::State::failed) &&
          !fold.released) {
          fold.released = true;
          ++test_release_count_;
        release_member(fold.out);
        release(fold.experts);
        release(fold.scores);
        release_opt(fold.addend);
        release_steps(fold.replay);
      }
    }
    for (auto& fold : moe_router_folds) {
      if ((fold.state == MoeRouterFold::State::done ||
          fold.state == MoeRouterFold::State::failed) &&
          !fold.released) {
          fold.released = true;
          ++test_release_count_;
        release_member(fold.logits);
        release_member(fold.inds_out);
        release_member(fold.scores_out);
        release_steps(fold.pre_replay);
        fold.post_skips.clear();
        release_opt(fold.router_x);
        release_opt(fold.router_w);
      }
    }
    for (auto& fold : geglu_folds) {
      if ((fold.state == GegluFold::State::done ||
          fold.state == GegluFold::State::failed) &&
          !fold.released) {
          fold.released = true;
          ++test_release_count_;
        release_member(fold.out);
        release(fold.gate);
        release_opt(fold.up);
        release_steps(fold.replay);
      }
    }
    for (auto& fold : unit_weight_folds) {
      if ((fold.state == UnitWeightFold::State::done ||
          fold.state == UnitWeightFold::State::replayed) &&
          !fold.released) {
          fold.released = true;
          ++test_release_count_;
        release_member(fold.add_node);
        release(fold.base_w);
        fold.inputs.clear();
      }
    }
    for (auto& fold : gather_swiglu_folds) {
      if ((fold.state == GatherQmmSwigluFold::State::done ||
          fold.state == GatherQmmSwigluFold::State::failed) &&
          !fold.released) {
          fold.released = true;
          ++test_release_count_;
        release_member(fold.out);
        release(fold.x);
        release(fold.gate_w);
        release(fold.gate_s);
        release(fold.gate_b);
        release(fold.up_w);
        release(fold.up_s);
        release(fold.up_b);
        release_opt(fold.lhs);
        release_opt(fold.rhs);
        release_steps(fold.replay);
      }
    }
    for (auto& fold : router_bf16w_folds) {
      if ((fold.state == Bf16RouterMatmulFold::State::done ||
          fold.state == Bf16RouterMatmulFold::State::failed) &&
          !fold.released) {
          fold.released = true;
          ++test_release_count_;
        release_member(fold.out);
        release(fold.x);
        release(fold.w);
        release_steps(fold.replay);
      }
    }
    for (auto& fold : gather_fp_swiglu_folds) {
      if ((fold.state == GatherFpSwigluFold::State::done ||
          fold.state == GatherFpSwigluFold::State::failed) &&
          !fold.released) {
          fold.released = true;
          ++test_release_count_;
        release_member(fold.gather_node);
        fold.gather_inputs.clear();
        release_member(fold.swiglu_node);
      }
    }
    for (auto& fold : gather_fp_combine_folds) {
      if ((fold.state == GatherFpCombineFold::State::done ||
          fold.state == GatherFpCombineFold::State::failed) &&
          !fold.released) {
          fold.released = true;
          ++test_release_count_;
        release_member(fold.gather_node);
        fold.gather_inputs.clear();
        release_member(fold.combine_node);
        release(fold.wt);
        release_steps(fold.extra_replay);
      }
    }
    for (auto& fold : moe_combine_convres_folds) {
      if ((fold.state == MoeCombineConvResFold::State::done ||
          fold.state == MoeCombineConvResFold::State::failed) &&
          !fold.released) {
          fold.released = true;
          ++test_release_count_;
        release_member(fold.combine_node);
        fold.combine_inputs.clear();
        release_member(fold.conv_node);
        release_steps(fold.gather_steps);
      }
    }
    for (auto& fold : qmm_convres_folds) {
      if ((fold.state == QmmConvResFold::State::done ||
          fold.state == QmmConvResFold::State::failed) &&
          !fold.released) {
          fold.released = true;
          ++test_release_count_;
        release_member(fold.qmm_node);
        fold.qmm_inputs.clear();
        release_member(fold.conv_node);
      }
    }
    for (auto& fold : qmm_hc_inject_folds) {
      if ((fold.state == QmmHcInjectFold::State::done ||
          fold.state == QmmHcInjectFold::State::failed) &&
          !fold.released) {
          fold.released = true;
          ++test_release_count_;
        release_member(fold.qmm_node);
        fold.qmm_inputs.clear();
        release_member(fold.inject_node);
      }
    }
    for (auto& fold : grouped_rms_folds) {
      if ((fold.state == GroupedRmsNormFold::State::done ||
          fold.state == GroupedRmsNormFold::State::failed) &&
          !fold.released) {
          fold.released = true;
          ++test_release_count_;
        release_member(fold.out);
        release(fold.x);
        release(fold.w_one);
        release(fold.w);
        release_steps(fold.replay);
      }
    }
    for (auto& fold : norm_gated_folds) {
      if ((fold.state == NormGatedFold::State::done ||
          fold.state == NormGatedFold::State::failed) &&
          !fold.released) {
          fold.released = true;
          ++test_release_count_;
        release_member(fold.out);
        release(fold.x);
        release(fold.w);
        release(fold.gate);
        release_steps(fold.replay);
      }
    }
    for (auto& fold : gather_wsum_folds) {
      if ((fold.state == GatherQmmWsumFold::State::done ||
          fold.state == GatherQmmWsumFold::State::failed) &&
          !fold.released) {
          fold.released = true;
          ++test_release_count_;
        release_member(fold.out);
        release(fold.x);
        release(fold.w);
        release(fold.s);
        release(fold.b);
        release_opt(fold.lhs);
        release(fold.rhs);
        release(fold.scores);
        release_opt(fold.shared_expert);
        release_opt(fold.shared_gate);
        release_opt(fold.hyper);
        release_opt(fold.inject);
        release_steps(fold.replay);
      }
    }
    for (auto& fold : gdn_conv_folds) {
      if ((fold.state == GdnEagerConvFold::State::done ||
          fold.state == GdnEagerConvFold::State::failed) &&
          !fold.released) {
          fold.released = true;
          ++test_release_count_;
        release_member(fold.y_out);
        release_member(fold.hf_out);
        release_member_opt(fold.conv_state_out);
        release(fold.conv_state);
        release(fold.mixed_qkv);
        release(fold.conv_w);
        release(fold.a_in);
        release(fold.b_in);
        release(fold.A_log);
        release(fold.dt_bias);
        release(fold.h0);
        release(fold.norm_gate);
        release(fold.norm_w);
        release_steps(fold.pre_replay);
        fold.post_skips.clear();
      }
    }
    for (auto& fold : inkling_mg_batch_folds) {
      if ((fold.state == InklingMgBatchFold::State::done ||
          fold.state == InklingMgBatchFold::State::failed) &&
          !fold.released) {
          fold.released = true;
          ++test_release_count_;
        for (auto& n : fold.plan.pre) {
          release_member(n);
        }
        for (auto& n : fold.plan.post) {
          release_member(n);
        }
        for (auto& v : fold.plan.pre_in) {
          v.clear();
        }
        for (auto& v : fold.plan.post_in) {
          v.clear();
        }
      }
    }
  }
};

thread_local EagerFusionState* eager_state = nullptr;
thread_local std::vector<std::uintptr_t> test_skip_claims;
thread_local double eager_dispatch_us = 0.0;
thread_local size_t eager_dispatch_calls = 0;

// One spare state per live scope, depth-capped: a decode eval builds the
// same ~10 role tables every step, and unordered_map pays a node
// allocation per insert plus bucket growth each time. Reused states keep
// their bucket/vector capacity so a steady-state eval allocates no map
// nodes at all for the TapeIndex tables and none for growth elsewhere.
// Nested scopes (a settle eval inside a dispatch) take distinct pool
// entries, so live tables are never shared.
std::vector<std::unique_ptr<EagerFusionState>>& fusion_state_pool() {
  static thread_local std::vector<std::unique_ptr<EagerFusionState>> pool;
  return pool;
}

bool is_op(const array* node, const std::type_info& op) {
  return node && node->has_primitive() && typeid(node->primitive()) == op;
}

// The normed output a NormApply fold defers: the partial input of a
// DepthAttention or DepthAttentionNorm `cons`, when it is the normed output
// of an InklingPostAttnConvNorm (output 1) or InklingPostMlpConvRes (output
// 2) that only `cons` holds besides its two siblings and, when it is the
// tape node, the tape. Null otherwise.
static const array* norm_apply_fold_input(const array& cons, bool in_tape) {
  const bool dan = is_op(&cons, typeid(fast::DepthAttentionNorm));
  if ((!dan && !is_op(&cons, typeid(fast::DepthAttention))) ||
      cons.inputs().size() != (dan ? 4u : 3u)) {
    return nullptr;
  }
  const array& nrm = cons.inputs()[1];
  if (!nrm.has_primitive() ||
      nrm.primitive().stream() != cons.primitive().stream()) {
    return nullptr;
  }
  const bool attn = is_op(&nrm, typeid(fast::InklingPostAttnConvNorm));
  if ((!attn && !is_op(&nrm, typeid(fast::InklingPostMlpConvRes))) ||
      nrm.siblings().size() != 2 || nrm.sibling_position() != (attn ? 1 : 2) ||
      nrm.desc_use_count() != 3 + (in_tape ? 1 : 0)) {
    return nullptr;
  }
  return &nrm;
}

// MLX_OMARCHY_INKLING_OPROJ_CONVRES=0 turns off the o_proj conv-res fold.
static bool qmm_convres_enabled() {
  const char* env = omarchy::env_str("MLX_OMARCHY_INKLING_OPROJ_CONVRES");
  return env == nullptr || env[0] == '\0' || std::strcmp(env, "0") != 0;
}

// The o_proj conv-res fold's tape shape: a private 4-input QuantizedMatmul
// that is the one-row x input of a 4-input InklingPostAttnConvNorm on its
// stream. Every conv-norm output holds the conv-norm inputs, so the
// o_proj has one reader edge per output.
static bool qmm_convres_fold_nodes(const array& qmm, const array& conv_node) {
  if (!is_op(&qmm, typeid(QuantizedMatmul)) || qmm.inputs().size() != 4 ||
      !is_op(&conv_node, typeid(fast::InklingPostAttnConvNorm)) ||
      conv_node.inputs().size() != 4 ||
      conv_node.inputs()[1].id() != qmm.id() ||
      qmm.primitive().stream() != conv_node.primitive().stream()) {
    return false;
  }
  const array& x = conv_node.inputs()[1];
  return x.ndim() == 3 && x.shape(0) == 1 && x.shape(1) == 1 &&
      rope_norm_fold_node_private(qmm, conv_node.siblings().size() + 1);
}

// Parts whose decode folds the output projection into HcInject by default.
// Pure.
inline bool qmm_hc_inject_default_part(const std::string& device_name) {
  (void)device_name;
  return false;
}

// MLX_OMARCHY_QMM_HC_INJECT=0/1 forces the projection + HcInject fold off or
// on; unset or empty follows qmm_hc_inject_default_part.
static bool qmm_hc_inject_enabled(const Device& device) {
  const char* env = omarchy::env_str("MLX_OMARCHY_QMM_HC_INJECT");
  if (env != nullptr && env[0] != '\0') {
    return std::strcmp(env, "0") != 0;
  }
  return qmm_hc_inject_default_part(device.capabilities().device_name);
}

// The projection + HcInject fold's tape shape: a private one-row affine Q4
// g64 bf16 QuantizedMatmul that is the x input, and only that input, of an
// HcInject on its stream.
static bool qmm_hc_inject_fold_nodes(const array& qmm, const array& inj) {
  if (!is_op(&qmm, typeid(QuantizedMatmul)) || qmm.inputs().size() != 4 ||
      !is_op(&inj, typeid(fast::HcInject)) || inj.inputs().size() != 3 ||
      inj.inputs()[1].id() != qmm.id() || inj.inputs()[0].id() == qmm.id() ||
      inj.inputs()[2].id() == qmm.id() ||
      qmm.primitive().stream() != inj.primitive().stream() ||
      qmm.primitive().stream().device.type != mlx::core::Device::gpu ||
      qmm.dtype() != bfloat16 || inj.dtype() != bfloat16 || qmm.ndim() < 1) {
    return false;
  }
  const auto [group_size, bits, mode, transpose] =
      static_cast<const QuantizedMatmul&>(qmm.primitive()).state();
  if (group_size != 64 || bits != 4 || mode != QuantizationMode::Affine ||
      !transpose) {
    return false;
  }
  const int64_t hc =
      static_cast<const fast::HcInject&>(inj.primitive()).hc();
  return static_cast<int64_t>(qmm.size()) == qmm.shape(-1) && hc >= 1 &&
      hc <= 32 &&
      static_cast<int64_t>(inj.size()) == hc * qmm.shape(-1) &&
      static_cast<int64_t>(inj.inputs()[2].size()) == hc &&
      rope_norm_fold_node_private(qmm, 1);
}

// MLX_OMARCHY_INKLING_GATHER_CONVRES=0/1 forces the expert output GEMM out of
// or into the combine conv-res fold. Default OFF on Apple G17C (M5 Max, 40 GPU
// cores): GatherQmmNvfp4L8S8R2ConvResEpiBF16 dispatches 36 workgroups at
// C=2304 and serializes 8 experts per workgroup, which under-subscribes G17C
// and loses ~1.4 tok/s at M=1 vs parallel GatherQmmNvfp4L8S8R2BF16 +
// MoeCombineConvResFold.
static bool gather_convres_enabled() {
  const char* env = omarchy::env_str("MLX_OMARCHY_INKLING_GATHER_CONVRES");
  if (env != nullptr && env[0] != '\0') {
    return std::strcmp(env, "0") != 0;
  }
  return device().capabilities().device_name.find("G17C") == std::string::npos;
}

// The combine conv-res fold's expert output GEMM: a bf16 nvfp4 GatherQMM
// with its output global scale (transposed, unsorted) on the combine's
// stream, read only by the next node of the chain.
static bool gather_convres_gather(const array& gather, const array& combine) {
  if (!is_op(&gather, typeid(GatherQMM)) || gather.inputs().size() != 6 ||
      gather.dtype() != bfloat16 ||
      gather.primitive().stream() != combine.primitive().stream() ||
      !rope_norm_fold_node_private(gather, 1)) {
    return false;
  }
  const auto [group_size, bits, mode, transpose, left_sorted, right_sorted] =
      static_cast<const GatherQMM&>(gather.primitive()).state();
  (void)left_sorted;
  return transpose && !right_sorted && mode == QuantizationMode::Nvfp4 &&
      bits == 4 && group_size == 16;
}

// A single-input metadata view between the expert output GEMM and the
// combine, read only by the next node of the chain.
static bool gather_convres_view(const array& view, const array& combine) {
  return (is_op(&view, typeid(Squeeze)) || is_op(&view, typeid(Reshape)) ||
          is_op(&view, typeid(ExpandDims))) &&
      view.inputs().size() == 1 && view.dtype() == bfloat16 &&
      view.primitive().stream() == combine.primitive().stream() &&
      rope_norm_fold_node_private(view, 1);
}

// Two RoPE offset inputs can share one buffer binding when they are the
// same node, or when both are host-constant int scalars with an equal
// value (the mlx_lm decode shape: cache.offset is a Python int, so each
// rope call materializes its own scalar array). Host-constant means
// status available and no primitive - nothing in flight can be writing
// it, the same test rope_trig_gate uses before reading an offset.
bool rope_offset_shared(const array& a, const array& b) {
  if (a.id() == b.id()) {
    return true;
  }
  return a.size() == 1 && b.size() == 1 && a.dtype() == int32 &&
      b.dtype() == int32 && a.status() == array::Status::available &&
      !a.has_primitive() && b.status() == array::Status::available &&
      !b.has_primitive() && a.item<int>() == b.item<int>();
}

// A binary op wraps a scalar operand in a Broadcast node on the tape, so
// the softcap's two caps reach the recognizer through one Broadcast each.
// Descend single-input Broadcasts to the scalar leaf they wrap.
const array& scalar_leaf(const array& a) {
  const array* n = &a;
  while (is_op(n, typeid(Broadcast)) && n->inputs().size() == 1) {
    n = &n->inputs()[0];
  }
  return *n;
}

// Two float scalars carry the same value: the same array, or two
// host-constant float32 scalars with an equal value (the mlx-lm softcap
// is a Python float, so `logits / c` and `* c` materialize their own
// scalar array). Host-constant has the rope_offset_shared meaning.
bool host_f32_scalar_equal(const array& a, const array& b) {
  if (a.id() == b.id()) {
    return true;
  }
  const array& sa = scalar_leaf(a);
  const array& sb = scalar_leaf(b);
  if (sa.id() == sb.id()) {
    return true;
  }
  return sa.size() == 1 && sb.size() == 1 && sa.dtype() == float32 &&
      sb.dtype() == float32 && sa.status() == array::Status::available &&
      !sa.has_primitive() && sb.status() == array::Status::available &&
      !sb.has_primitive() && sa.item<float>() == sb.item<float>();
}

// Joins the captured rope neighbor names for the plan trace line.
std::string joined_rope_neighbors(
    const std::vector<std::string>& names) {
  std::string joined;
  for (const auto& name : names) {
    joined += name;
    joined += ",";
  }
  return joined;
}
// Plan-time trace for the RoPE pair scan (MLX_OMARCHY_TRIO_TRACE=1):
// one line per decode-shaped plan, capped, so a no-claim is diagnosable.
struct RopePairScanTrace {
  size_t rope_nodes = 0;
  size_t rope_forward_scalar = 0;
  size_t rej_not_rope = 0;
  size_t rej_node_inputs = 0;
  size_t rej_node_offset = 0;
  size_t rej_node_dtype = 0;
  size_t rej_node_notforward = 0;
  size_t rej_state = 0;
  std::vector<std::string> rope_neighbor_after;
  std::vector<std::string> rope_shapes;
  size_t rej_offset = 0;
  size_t rej_shape = 0;
  size_t rej_claimed = 0;
  size_t rej_redirect = 0;
  size_t pairs = 0;
};

const array& dense_gemv_source(const array& x) {
  if (is_op(&x, typeid(Flatten)) && x.inputs().size() == 1 &&
      x.dtype() == x.inputs()[0].dtype() && x.size() == x.inputs()[0].size()) {
    return x.inputs()[0];
  }
  return x;
}

// Producer-direct KV write planning. Classification of one SliceUpdate
// pair member's update producer: the keys member's producer is a RoPE
// node, the values member's producer is a fused GEMV Add epilogue read
// through a provable chain of view-only ops (Transpose/Reshape).
enum class DirectKind : uint8_t { none, keys_rope, values_sum, dense_values };

struct DirectPlan {
  std::optional<KvDirectWindow> window;
  DirectKind kind{DirectKind::none};
  size_t group_index{0};
  size_t member_index{0};
  // View-only ops (Transpose/Reshape) between the pair's update input
  // and the Add sum, update first. All become window aliases.
  std::vector<array> view_chain;
};

// Element geometry of a paste window inside a SliceUpdate output:
// element offset and per-update-axis strides, plus the span the window
// covers. Arrays are attached later by aggregate init (KvDirectWindow
// holds arrays and is not default-constructible).
struct DirectGeometry {
  uint32_t offset{0};
  uint32_t strides[4]{};
  uint32_t ndim{0};
};

// Shared layout contract of a direct-write window: |member| is a full
// row-contiguous f16 or bf16 copy of the cache, and the paste window
// (from the member's own SliceUpdate geometry) fits inside it.
std::optional<DirectGeometry> direct_window_geometry(const array& member) {
  const auto& base = member.inputs()[0];
  const auto& upd = member.inputs()[1];
  if (
      (member.dtype() != float16 && member.dtype() != bfloat16) ||
      member.dtype() != base.dtype() || member.dtype() != upd.dtype() ||
      !base.flags().row_contiguous ||
      base.size() != base.data_size() ||
      base.offset() % base.itemsize() != 0 || upd.size() == 0 ||
      upd.ndim() == 0 || upd.ndim() > 4) {
    return std::nullopt;
  }
  const auto& primitive_state =
      static_cast<const SliceUpdate&>(member.primitive()).state();
  auto [offset, strides] = prepare_slice(
      member,
      std::get<1>(primitive_state),
      std::get<3>(primitive_state));
  uint64_t span = 0;
  DirectGeometry geometry;
  geometry.ndim = static_cast<uint32_t>(upd.ndim());
  for (int axis = 0; axis < upd.ndim(); ++axis) {
    if (upd.shape(axis) <= 0 || strides[axis] < 0 ||
        static_cast<uint64_t>(upd.shape(axis)) >
            std::numeric_limits<uint32_t>::max() ||
        static_cast<uint64_t>(strides[axis]) >
            std::numeric_limits<uint32_t>::max() ||
        (axis == upd.ndim() - 1 && strides[axis] != 1)) {
      return std::nullopt;
    }
    span += static_cast<uint64_t>(upd.shape(axis) - 1) * strides[axis];
    geometry.strides[axis] = static_cast<uint32_t>(strides[axis]);
  }
  if (offset > std::numeric_limits<uint32_t>::max() ||
      span > std::numeric_limits<uint32_t>::max() - offset ||
      offset + span >= member.size()) {
    return std::nullopt;
  }
  geometry.offset = static_cast<uint32_t>(offset);
  return geometry;
}

// A producer-direct window may write its cache in place only when this
// SliceUpdate holds the last handle to the cache and to its storage: no
// other tape node, view, snapshot, or caller can then still read the
// pre-update rows (MLX buffer donation). Ask before a plan copies the
// base handle, which would count as a second holder.
// MLX_OMARCHY_KV_INPLACE=0 forces the copy.
bool kv_window_in_place(const array& member) {
  const bool env_on = omarchy::env_str("MLX_OMARCHY_KV_INPLACE") == nullptr ||
      env_flag("MLX_OMARCHY_KV_INPLACE");
  const array& base = member.inputs()[0];
  const bool donatable = base.is_donatable();
  // MLX_OMARCHY_KV_TRACE: donation is the in-place gate; a refusal that
  // only shows up as a missing alias names no cause without the split.
  if (omarchy::env_str("MLX_OMARCHY_KV_TRACE") != nullptr) {
    auto data = base.data_shared_ptr();
    std::fprintf(
        stderr,
        "[kv-inplace] env=%d donatable=%d data_uses=%ld\n",
        static_cast<int>(env_on),
        static_cast<int>(donatable),
        data ? static_cast<long>(data.use_count()) : -1L);
  }
  return env_on && donatable;
}

// Keys: the RoPE kernel writes (matrix, time, feature) output strides,
// so the window's (batch, kv-head) axes must form one regular matrix
// axis. The RoPE fence (forward, scalar offset, fused-path conditions)
// is re-checked at dispatch; aborting there unwinds to the merged pair
// dispatch.
DirectPlan plan_keys_window(const array& member, const array* update) {
  DirectPlan plan;
  if (!is_op(update, typeid(fast::RoPE))) {
    return plan;
  }
  // rope_rms_norm (the fused q/k RMSNorm + RoPE) rides the same RoPE
  // primitive with the norm weight as a third input; the redirected
  // dispatch is norm-aware and gates inputs.size() == (with_norm ? 3 : 2)
  // itself, so both shapes plan identically.
  const bool with_norm =
      static_cast<const fast::RoPE&>(update->primitive()).has_norm();
  if (update->inputs().size() != (with_norm ? 3u : 2u)) {
    return plan;
  }
  auto geometry = direct_window_geometry(member);
  if (!geometry) {
    return plan;
  }
  const auto& upd = member.inputs()[1];
  const bool in_place = kv_window_in_place(member);
  uint32_t matrix_stride;
  if (upd.ndim() == 4) {
    uint64_t heads = static_cast<uint64_t>(upd.shape(1));
    if (heads == 0 ||
        static_cast<uint64_t>(geometry->strides[0]) !=
            heads * static_cast<uint64_t>(geometry->strides[1])) {
      return plan;
    }
    matrix_stride = geometry->strides[1];
  } else {
    matrix_stride = geometry->strides[0];
  }
  plan.window = KvDirectWindow{
      member,
      member.inputs()[0],
      geometry->offset,
      {matrix_stride, geometry->strides[upd.ndim() - 2], 1, 0},
      geometry->ndim,
      /*row_gap=*/0,
      /*head_dim=*/0,
      in_place};
  plan.kind = DirectKind::keys_rope;
  return plan;
}

// The array a chain of view-only ops (Transpose/Reshape) re-indexes,
// walked from |node|; |chain| collects the views, |node| first.
const array* view_chain_source(
    const array* node,
    std::vector<const array*>& chain) {
  while (is_op(node, typeid(Reshape)) || is_op(node, typeid(Transpose))) {
    chain.push_back(node);
    node = &node->inputs()[0];
  }
  return node;
}

// Proves that |chain| (update first) re-indexes the freshly written
// row-contiguous |source| without moving bytes, in the multi-token
// window store the row producers emit: element (head, m, dim) of the 4-D
// update |upd| reads source at m * heads * head_dim + head * head_dim +
// dim. The map composes forward from source: Transpose always composes,
// Reshape only from a contiguous map (a reshape of anything else
// materializes).
bool chain_maps_head_rows(
    const array& source,
    const std::vector<const array*>& chain,
    const array& upd) {
  auto contiguous_strides = [](const Shape& shape) {
    Strides strides(shape.size(), 0);
    strides.back() = 1;
    for (int ax = static_cast<int>(shape.size()) - 2; ax >= 0; --ax) {
      strides[ax] = strides[ax + 1] * shape[ax + 1];
    }
    return strides;
  };
  Shape map_shape(source.shape());
  Strides map_strides = contiguous_strides(map_shape);
  for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
    const array& view = **it;
    if (is_op(&view, typeid(Transpose))) {
      const auto& axes =
          static_cast<const Transpose&>(view.primitive()).state();
      if (axes.size() != map_shape.size()) {
        return false;
      }
      Shape next_shape(map_shape.size());
      Strides next_strides(map_shape.size());
      for (size_t ax = 0; ax < axes.size(); ++ax) {
        if (axes[ax] < 0 ||
            static_cast<size_t>(axes[ax]) >= map_shape.size()) {
          return false;
        }
        next_shape[ax] = map_shape[axes[ax]];
        next_strides[ax] = map_strides[axes[ax]];
      }
      map_shape = std::move(next_shape);
      map_strides = std::move(next_strides);
    } else {
      if (map_strides != contiguous_strides(map_shape)) {
        return false;
      }
      map_shape = view.shape();
      map_strides = contiguous_strides(map_shape);
    }
  }
  const int64_t head_dim = upd.shape(3);
  return map_shape == upd.shape() && map_strides[3] == 1 &&
      map_strides[1] == head_dim &&
      map_strides[2] == upd.shape(1) * head_dim;
}

// Values: the epilogue sum is one flat row of n_kv * head_dim columns;
// its store maps column c to offset + (c / head_dim) * row_gap +
// (c % head_dim), which needs a single batch and a window whose inner
// axis is contiguous.
DirectPlan plan_values_window(
    const array& member,
    const array* update,
    const TapeIndex<size_t>& uses,
    const std::vector<GemvGroup>& groups,
    const TapeIndex<size_t>& dense_roles,
    std::vector<DenseGemvGroup>& dense_groups) {
  DirectPlan plan;
  auto use_count = [&](const array& value) {
    auto* it = uses.find(value.id());
    return it == nullptr ? size_t{0} : *it;
  };
  // Walk the chain of view-only ops (Transpose/Reshape) from the
  // pair's update input down to the Add sum. Every view must have
  // exactly one consumer: the direct plan leaves no evaluated copy
  // behind that could serve a second one.
  std::vector<const array*> chain;
  const array* node = view_chain_source(update, chain);
  for (const array* view : chain) {
    if (use_count(*view) != 1) {
      return plan;
    }
  }
  if (dense_roles.count(node->id()) == 0 &&
      !is_op(node, typeid(QuantizedMatmul)) &&
      (!is_op(node, typeid(Add)) || use_count(*node) != 1)) {
    return plan;
  }
  const array* sum = node;
  bool found = false;
  // Dense-terminal: the sum is itself a dense bf16 decode GEMV group
  // member's output row (no Add epilogue). The group stores it through
  // the same producer-direct window contract.
  auto dense_it = dense_roles.find(sum->id());
  if (dense_it != nullptr) {
    if (use_count(*sum) != 1) {
      return plan;
    }
    const auto& group_nodes = dense_groups[*dense_it].nodes;
    for (size_t mi = 0; mi < group_nodes.size(); ++mi) {
      if (group_nodes[mi].id() == sum->id()) {
        plan.group_index = *dense_it;
        plan.member_index = mi;
        plan.kind = DirectKind::dense_values;
        found = true;
      }
    }
    if (!found) {
      return plan;
    }
  } else {
    for (size_t gi = 0; gi < groups.size() && !found; ++gi) {
      for (size_t mi = 0; mi < groups[gi].members.size(); ++mi) {
        const auto& candidate = groups[gi].members[mi].epilogue;
        if (candidate && candidate->id() == sum->id()) {
          plan.group_index = gi;
          plan.member_index = mi;
          plan.kind = DirectKind::values_sum;
          found = true;
        }
      }
    }
    // Raw-terminal: the sum is a fused GEMV group member's own output
    // row (v projections carry no Add epilogue). The dispatch stores
    // the rounded output into the window directly; the member's own
    // buffer stays a scratch write nothing reads.
    for (size_t gi = 0; gi < groups.size() && !found; ++gi) {
      for (size_t mi = 0; mi < groups[gi].members.size(); ++mi) {
        if (groups[gi].members[mi].node.id() == sum->id()) {
          if (use_count(*sum) != 1) {
            return plan;
          }
          plan.group_index = gi;
          plan.member_index = mi;
          plan.kind = DirectKind::values_sum;
          found = true;
        }
      }
    }
    if (!found) {
      return plan;
    }
  }
  const auto& base = member.inputs()[0];
  const auto& upd = member.inputs()[1];
  if (upd.ndim() != 4 || upd.shape(0) != 1 || base.shape(0) != 1 ||
      static_cast<size_t>(upd.shape(1)) * upd.shape(2) * upd.shape(3) !=
          sum->size()) {
    return plan;
  }
  auto geometry = direct_window_geometry(member);
  if (!geometry) {
    return plan;
  }
  uint32_t head_dim = static_cast<uint32_t>(upd.shape(3));
  if (head_dim == 0) {
    return plan;
  }
  // The chain must re-index the sum in the store order the GEMV writes:
  // element (head, m, dim) of the update reads the sum buffer at m *
  // n_kv*head_dim + head * head_dim + dim.
  if (!chain_maps_head_rows(*sum, chain, upd)) {
    return plan;
  }
  for (const array* view : chain) {
    plan.view_chain.push_back(*view);
  }
  const bool in_place = kv_window_in_place(member);
  plan.window = KvDirectWindow{
      member,
      base,
      geometry->offset,
      {geometry->strides[0],
       geometry->strides[1],
       geometry->strides[2],
       geometry->strides[3]},
      geometry->ndim,
      /*row_gap=*/geometry->strides[1],
      /*head_dim=*/head_dim,
      in_place};
  if (plan.kind == DirectKind::none) {
    plan.kind = DirectKind::values_sum;
  }
  return plan;
}

// Detect transpose_qkv() on Inkling QKVR primitives (present on
// InklingQkvrNorm, and automatically picked up on InklingQkvrConvNorm once
// extended to multi-token transpose_qkv).
template <typename T, typename = void>
struct HasTransposeQkv : std::false_type {};

template <typename T>
struct HasTransposeQkv<
    T,
    std::void_t<decltype(std::declval<const T&>().transpose_qkv())>>
    : std::true_type {};

template <typename T>
bool qkvr_primitive_transpose_qkv(const T& p) {
  if constexpr (HasTransposeQkv<T>::value) {
    return p.transpose_qkv();
  } else {
    return false;
  }
}

// Composes a view chain from an Inkling QKVR output into a 4D KV-cache update
// of shape (1, Hkv, L, Dq). Discriminates transpose_qkv (source layout
// (1, Hkv, L, Dq)) from plain layout (1, L, Hkv, Dq) even when Hkv == L.
bool qkvr_chain_maps_cache_window(
    const array& source,
    const std::vector<const array*>& chain,
    const array& upd,
    bool tqkv) {
  if (source.ndim() < 3 || source.size() != upd.size() ||
      upd.ndim() != 4 || upd.shape(0) != 1 || upd.shape(1) <= 0 ||
      upd.shape(2) <= 0 || upd.shape(3) <= 0) {
    return false;
  }
  // Dispatch indexes the KV-cache window with the producer's (Hkv, L, Dq), so
  // reject any same-numel reshape in |chain| that alters head/token/dim counts.
  const int64_t src_hkv = tqkv ? source.shape(source.ndim() - 3)
                               : source.shape(source.ndim() - 2);
  const int64_t src_seq = tqkv ? source.shape(source.ndim() - 2)
                               : source.shape(source.ndim() - 3);
  const int64_t src_dq = source.shape(source.ndim() - 1);
  if (upd.shape(1) != src_hkv || upd.shape(2) != src_seq ||
      upd.shape(3) != src_dq) {
    return false;
  }
  auto contiguous_strides = [](const Shape& shape) {
    Strides strides(shape.size(), 0);
    strides.back() = 1;
    for (int ax = static_cast<int>(shape.size()) - 2; ax >= 0; --ax) {
      strides[ax] = strides[ax + 1] * shape[ax + 1];
    }
    return strides;
  };
  Shape map_shape(source.shape());
  Strides map_strides = contiguous_strides(map_shape);
  for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
    const array& view = **it;
    if (is_op(&view, typeid(Transpose))) {
      const auto& axes =
          static_cast<const Transpose&>(view.primitive()).state();
      if (axes.size() != map_shape.size()) {
        return false;
      }
      Shape next_shape(map_shape.size());
      Strides next_strides(map_shape.size());
      for (size_t ax = 0; ax < axes.size(); ++ax) {
        if (axes[ax] < 0 ||
            static_cast<size_t>(axes[ax]) >= map_shape.size()) {
          return false;
        }
        next_shape[ax] = map_shape[axes[ax]];
        next_strides[ax] = map_strides[axes[ax]];
      }
      map_shape = std::move(next_shape);
      map_strides = std::move(next_strides);
    } else {
      if (map_strides != contiguous_strides(map_shape)) {
        return false;
      }
      map_shape = view.shape();
      map_strides = contiguous_strides(map_shape);
    }
  }
  if (map_shape != upd.shape() || map_strides[3] != 1) {
    return false;
  }
  const int64_t hkv = upd.shape(1);
  const int64_t seq_len = upd.shape(2);
  const int64_t head_dim = upd.shape(3);
  if (tqkv) {
    return (hkv == 1 || map_strides[1] == seq_len * head_dim) &&
        (seq_len == 1 || map_strides[2] == head_dim);
  }
  return (hkv == 1 || map_strides[1] == head_dim) &&
      (seq_len == 1 || map_strides[2] == hkv * head_dim);
}

// Inkling QKVR head norm as the producer of both cache windows: a pair whose
// updates map the K and V outputs (1 and 2) of one InklingQkvrNorm or
// InklingQkvrConvNorm node (1 <= L tokens) straight into contiguous per-head
// cache rows needs no paste dispatch. This only marks the pair; the norm's
// eval builds the windows (claim_qkvr_kv_windows), so donation is asked when
// the rows are stored. The plan cache keeps these pairs plain and every eval
// marks them again, which also re-reads MLX_OMARCHY_KV_DIRECT.
void plan_qkvr_kv_pairs(EagerFusionState& state) {
  if (!kv_direct_enabled()) {
    return;
  }
  // Multi-token (L > 1) producer-direct KV writes are opt-in via
  // MLX_OMARCHY_KV_DIRECT_MULTITOKEN=1 pending combined GPU parity + ABBA
  // calibration; single-token L == 1 stays default-ON untouched.
  const bool allow_multitoken = env_flag("MLX_OMARCHY_KV_DIRECT_MULTITOKEN");
  for (size_t index = 0; index < state.slice_update_pairs.size(); ++index) {
    auto& pair = state.slice_update_pairs[index];
    if (pair.direct) {
      continue;
    }
    const array* sources[2] = {nullptr, nullptr};
    for (int side = 0; side < 2; ++side) {
      const array& upd = pair.nodes[side].inputs()[1];
      std::vector<const array*> chain;
      const array* source = view_chain_source(&upd, chain);
      // A cache grown in this eval (a concatenate on the tape) is not
      // ready when the norm runs, so that step keeps the paste dispatch.
      const bool is_norm = is_op(source, typeid(fast::InklingQkvrNorm));
      const bool is_conv =
          !is_norm && is_op(source, typeid(fast::InklingQkvrConvNorm));
      if ((is_norm || is_conv) && upd.ndim() == 4 && upd.shape(0) == 1 &&
          (upd.shape(2) == 1 || (allow_multitoken && upd.shape(2) > 1)) &&
          source->size() == upd.size() &&
          pair.nodes[side].inputs()[0].status() !=
              array::Status::unscheduled) {
        const bool tqkv = is_norm
            ? qkvr_primitive_transpose_qkv(
                  static_cast<const fast::InklingQkvrNorm&>(source->primitive()))
            : qkvr_primitive_transpose_qkv(
                  static_cast<const fast::InklingQkvrConvNorm&>(
                      source->primitive()));
        if (qkvr_chain_maps_cache_window(*source, chain, upd, tqkv)) {
          sources[side] = source;
        }
      }
    }
    if (sources[0] == nullptr || sources[1] == nullptr ||
        sources[0]->primitive_id() != sources[1]->primitive_id()) {
      continue;
    }
    const int keys = sources[0]->sibling_position() == 1 ? 0 : 1;
    if (sources[keys]->sibling_position() != 1 ||
        sources[1 - keys]->sibling_position() != 2) {
      continue;
    }
    pair.direct = true;
    pair.qkvr_keys = static_cast<int8_t>(keys);
    state.qkvr_redirect_roles.put_if_absent(sources[keys]->id(), index);
  }
}
// The device that executes a tape node: its primitive's stream decides,
// not the default device index. Nodes on a CPU stream have none, and no
// fused route plans them.
const Device* stream_device(const array& node) {
  const Stream& stream = node.primitive().stream();
  if (stream.device.type != mlx::core::Device::gpu) {
    return nullptr;
  }
  return &device(stream.device.index);
}

bool node_gemv_enabled(const array& node) {
  const Device* d = stream_device(node);
  return d != nullptr && fused_gemv_enabled(*d);
}

// Epilogue-only group route (MLX_OMARCHY_QMM_EPILOGUE_GEMV): on parts where
// the multi-weight fused GEMV defaults off but the residual-norm epilogue
// defaults on (G14C), single-member groups carrying an Add epilogue still
// plan; multi-member x-sharing folds stay off. See device.h.
bool gemv_epilogue_only_route_enabled(const Device& device) {
  if (!fused_chain_enabled()) {
    return false;
  }
  const char* env = omarchy::env_str("MLX_OMARCHY_QMM_EPILOGUE_GEMV");
  if (env != nullptr && env[0] != '\0') {
    return std::strcmp(env, "0") != 0;
  }
  return gemv_epilogue_only_part(device.capabilities().device_name);
}

bool node_epilogue_gemv_enabled(const array& node) {
  const Device* d = stream_device(node);
  return d != nullptr && gemv_epilogue_only_route_enabled(*d);
}

bool node_trio_enabled(const array& node) {
  const Device* d = stream_device(node);
  return d != nullptr && fused_trio_enabled(*d);
}

// ---------------------------------------------------------------------------
// Per-shape fold-plan cache (thread-local).
//
// Autoregressive decode repeats the exact same graph topology on every token
// while only array handles, KV-cache write offsets, and KV-view slice lengths
// advance. We hash the tape's full structural + attribute + config signature
// (masking only the dynamic KV sequence axis on 4D Slice views over 4D
// SliceUpdate nodes while encoding SDPA online-rope regime transitions),
// cache the resulting fold plan as tape-index templates, and instantiate a
// fresh EagerFusionState on cache hit in linear time over the planned folds.
// Runtime-dependent checks (SliceUpdate state match, KV direct-window geometry
// and buffer donation, shared RoPE offsets, RopeNorm view flags) are
// revalidated on every replay; any mismatch declines the cached plan cleanly
// and falls through to the full planner.
// ---------------------------------------------------------------------------

struct FoldKeyHasher {
  uint64_t lo = 0x243f6a8885a308d3ull;
  uint64_t hi = 0x13198a2e03707344ull;

  void mix(uint64_t v) {
    lo ^= v + 0x9e3779b97f4a7c15ull + (lo << 6) + (lo >> 2);
    lo *= 0xbf58476d1ce4e5b9ull;
    lo ^= lo >> 31;
    hi ^= (v ^ lo) + 0x517cc1b727220a95ull + (hi << 7) + (hi >> 3);
    hi *= 0x94d049bb133111ebull;
    hi ^= hi >> 31;
  }

  void mix_bytes(const void* data, size_t n) {
    mix(static_cast<uint64_t>(n));
    const auto* p = static_cast<const uint8_t*>(data);
    size_t i = 0;
    while (i + 8 <= n) {
      uint64_t w = 0;
      std::memcpy(&w, p + i, 8);
      mix(w);
      i += 8;
    }
    if (i < n) {
      uint64_t tail = 0;
      std::memcpy(&tail, p + i, n - i);
      mix(tail);
    }
  }

  void mix_float(float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    mix(static_cast<uint64_t>(bits));
  }
};

bool fold_planner_trace_active() {
  return omarchy::env_str("MLX_OMARCHY_SWIGLU_TRACE") != nullptr ||
      omarchy::env_str("MLX_OMARCHY_KV_TRACE") != nullptr ||
      omarchy::env_str("MLX_OMARCHY_ROPE_EPI_TRACE") != nullptr ||
      omarchy::env_str("MLX_OMARCHY_ROPE_NORM_TRACE") != nullptr ||
      omarchy::env_str("MLX_OMARCHY_SDPA_ROPE_TRACE") != nullptr ||
      omarchy::env_str("MLX_OMARCHY_TRIO_TRACE") != nullptr;
}

void hash_fold_config(FoldKeyHasher& h) {
  auto mix_env = [&](const char* val) {
    if (val == nullptr) {
      h.mix(0x100000001ull);
    } else {
      h.mix(0x200000002ull);
      h.mix_bytes(val, std::strlen(val));
    }
  };
  mix_env(omarchy::env_str("MLX_OMARCHY_FUSED_CHAIN"));
  mix_env(omarchy::env_str("MLX_OMARCHY_NO_FUSION_GATE"));
  mix_env(omarchy::env_str("MLX_OMARCHY_OUTGATE_FOLD"));
  mix_env(omarchy::env_str("MLX_OMARCHY_GDN_INPROJ_BA_FOLD"));
  mix_env(omarchy::env_str("MLX_OMARCHY_GDN_COALESCED"));
  mix_env(omarchy::env_str("MLX_OMARCHY_FUSED_GEMV"));
  mix_env(omarchy::env_str("MLX_OMARCHY_F16_GEMV_UNFUSED"));
  mix_env(omarchy::env_str("MLX_OMARCHY_QMM_EPILOGUE_GEMV"));
  mix_env(omarchy::env_str("MLX_OMARCHY_GEMV_BALANCED_QKV"));
  mix_env(omarchy::env_str("MLX_OMARCHY_FUSED_GEMV_SWIGLU"));
  mix_env(omarchy::env_str(kSg8SwigluFlag));
  mix_env(omarchy::env_str("MLX_OMARCHY_QMM_VEC_TOKEN_MULTI"));
  mix_env(omarchy::env_str("MLX_OMARCHY_QMM_VEC_TOKEN_FOLD"));
  mix_env(omarchy::env_str("MLX_OMARCHY_QMM_VEC_Q4_WORD"));
  mix_env(omarchy::env_str("MLX_OMARCHY_KV_DIRECT"));
  mix_env(omarchy::env_str("MLX_OMARCHY_QMM_RESIDUAL_NORM"));
  mix_env(omarchy::env_str("MLX_OMARCHY_ROPE_EPI"));
  mix_env(omarchy::env_str("MLX_OMARCHY_SDPA_OUTGATE"));
  mix_env(omarchy::env_str("MLX_OMARCHY_SDPA_TRANSPOSE"));
  mix_env(omarchy::env_str("MLX_OMARCHY_ADD_NORM_FUSE"));
  mix_env(omarchy::env_str("MLX_OMARCHY_NORM_ADD_NORM"));
  mix_env(omarchy::env_str("MLX_OMARCHY_ROPE_NORM_FOLD"));
  mix_env(omarchy::env_str("MLX_OMARCHY_SDPA_ONLINE_ROPE"));
  mix_env(omarchy::env_str("MLX_OMARCHY_SDPA_ONLINE"));
  mix_env(omarchy::env_str("MLX_OMARCHY_SDPA_ONLINE_ROPE_MAX_KEYS"));
  mix_env(omarchy::env_str("MLX_OMARCHY_SDPA_DECODE_SPLIT"));
  mix_env(omarchy::env_str("MLX_OMARCHY_SDPA_SPLIT_PV"));
  mix_env(omarchy::env_str("MLX_OMARCHY_SDPA_SPLIT_BK64"));
  mix_env(omarchy::env_str("MLX_OMARCHY_SDPA_SPLIT_MERGE"));
  mix_env(omarchy::env_str("MLX_OMARCHY_SDPA_SPLIT_P1KV"));
  mix_env(omarchy::env_str("MLX_OMARCHY_SDPA_SPLIT_QROPE"));
  mix_env(omarchy::env_str("MLX_OMARCHY_SDPA_ONEDISP"));
  mix_env(omarchy::env_str("MLX_OMARCHY_FUSED_TRIO"));
  mix_env(omarchy::env_str("MLX_OMARCHY_ROPE_NORM_PAIR"));
  mix_env(omarchy::env_str("MLX_OMARCHY_NORM_PAIR128"));
  mix_env(omarchy::env_str("MLX_OMARCHY_PROLOGUE_FOLD"));
  mix_env(omarchy::env_str("MLX_OMARCHY_PROLOGUE_NORM"));
  mix_env(omarchy::env_str("MLX_OMARCHY_MOE_WEIGHTED_SUM"));
  mix_env(omarchy::env_str("MLX_OMARCHY_MOE_ROUTER_FUSE"));
  mix_env(omarchy::env_str("MLX_OMARCHY_QMM_GEGLU_FUSION"));
  mix_env(omarchy::env_str("MLX_OMARCHY_QMM_GEGLU_CLIP"));
  mix_env(omarchy::env_str("MLX_OMARCHY_GEGLU_FUSION"));
  mix_env(omarchy::env_str("MLX_OMARCHY_RMSNORM_UNIT_WEIGHT"));
  mix_env(omarchy::env_str("MLX_OMARCHY_GATHER_QMM_SWIGLU"));
  mix_env(omarchy::env_str("MLX_OMARCHY_ROUTER_BF16W_FUSE"));
  mix_env(omarchy::env_str("MLX_OMARCHY_QWEN4_ROUTER_FUSED"));
  mix_env(omarchy::env_str("MLX_OMARCHY_GATHER_FP_SWIGLU"));
  mix_env(omarchy::env_str("MLX_OMARCHY_GATHER_FP_COMBINE"));
  mix_env(omarchy::env_str("MLX_OMARCHY_GROUPED_RMSNORM_FUSE"));
  mix_env(omarchy::env_str("MLX_OMARCHY_NORM_GATED_FUSE"));
  mix_env(omarchy::env_str("MLX_OMARCHY_GATHER_Q4_WSUM"));
  mix_env(omarchy::env_str("MLX_OMARCHY_GATHER_Q4_MOE_EPI"));
  mix_env(omarchy::env_str("MLX_OMARCHY_GATHER_QMM_WORD"));
  mix_env(omarchy::env_str("MLX_OMARCHY_SWIGLU_PAIR_EXTRACT"));
  mix_env(omarchy::env_str("MLX_OMARCHY_GDN_EAGER_CONV_FUSE"));
  mix_env(omarchy::env_str("MLX_OMARCHY_EAGER_SIGMUL"));
  mix_env(omarchy::env_str("MLX_OMARCHY_INKLING_OPROJ_CONVRES"));
  mix_env(omarchy::env_str("MLX_OMARCHY_SOFTCAP_CHAIN"));
  mix_env(omarchy::env_str("MLX_OMARCHY_INKLING_GATHER_CONVRES"));
  mix_env(omarchy::env_str("MLX_OMARCHY_QMM_HC_INJECT"));
}

constexpr uint32_t kExternalSlotBit = 0x80000000u;

FoldPlanKey compute_fold_plan_key_impl(
    const std::deque<array>& tape,
    TapeIndex<uint32_t>& id_map) {
  id_map.prepare(tape.size() * 2 + 16);
  const uint32_t n = static_cast<uint32_t>(tape.size());
  for (uint32_t i = 0; i < n; ++i) {
    id_map.put_if_absent(tape[i].id(), i);
  }

  FoldKeyHasher h;
  hash_fold_config(h);
  h.mix(static_cast<uint64_t>(n));

  // Imported step graphs thread KV state as external inputs a concatenate
  // appends to each decode step — the concat-grown sibling of the
  // Slice(SliceUpdate) pattern masked below. Collect their leaf ids first so
  // the leaf's sequence axis also hashes length-agnostic.
  std::unordered_set<std::uintptr_t> kv_concat_leaves;
  for (const auto& node : tape) {
    if (node.has_primitive() &&
        typeid(node.primitive()) == typeid(Concatenate) && node.ndim() == 4 &&
        static_cast<const Concatenate&>(node.primitive()).state() == 2) {
      for (const auto& inp : node.inputs()) {
        kv_concat_leaves.insert(inp.id());
      }
    }
  }

  uint32_t next_ext = 0;
  for (uint32_t i = 0; i < n; ++i) {
    const array& node = tape[i];
    const bool has_prim = node.has_primitive();
    const std::type_info* ti = nullptr;
    if (has_prim) {
      Primitive& p = node.primitive();
      ti = &typeid(p);
      h.mix(static_cast<uint64_t>(ti->hash_code()));
      const Stream& st = p.stream();
      h.mix(
          (static_cast<uint64_t>(static_cast<int>(st.device.type)) << 32) |
          static_cast<uint32_t>(st.device.index));
      h.mix(static_cast<uint64_t>(st.index));
    } else {
      h.mix(0xfeedface00000001ull);
    }

    h.mix(static_cast<uint64_t>(node.dtype().val()));
    h.mix(static_cast<uint64_t>(node.ndim()));
    h.mix(static_cast<uint64_t>(node.siblings().size()));

    // KV-cache slice views (4D Slice over a 4D SliceUpdate, or a 3D Squeeze
    // dropping a unit head axis from such a 4D Slice, as in QSAIndexer) grow
    // their sequence axis by +1 each decode token. Mask that axis to (len > 0)
    // here and encode the exact SDPA online-rope k_len regime on the consuming
    // SDPA node below.
    auto is_kv_slice_4d = [&](const array& cand) -> bool {
      if (!is_op(&cand, typeid(Slice)) || cand.ndim() != 4 ||
          cand.inputs().empty()) {
        return false;
      }
      const uint32_t* src_pos = id_map.find(cand.inputs()[0].id());
      return src_pos != nullptr && (*src_pos & kExternalSlotBit) == 0 &&
          is_op(&tape[*src_pos], typeid(SliceUpdate)) &&
          tape[*src_pos].ndim() == 4;
    };
    int masked_kv_axis = -1;
    if (ti != nullptr && is_kv_slice_4d(node)) {
      masked_kv_axis = 2;
    } else if (
        ti != nullptr && *ti == typeid(Squeeze) && node.ndim() == 3 &&
        !node.inputs().empty()) {
      const uint32_t* src_pos = id_map.find(node.inputs()[0].id());
      if (src_pos != nullptr && (*src_pos & kExternalSlotBit) == 0) {
        const array& src = tape[*src_pos];
        if (is_kv_slice_4d(src) && src.shape(1) == 1 &&
            node.shape(0) == src.shape(0) && node.shape(1) == src.shape(2) &&
            node.shape(2) == src.shape(3)) {
          masked_kv_axis = 1;
        }
      }
    } else if (
        ti != nullptr &&
        (*ti == typeid(fast::InklingRelLogitsMask) ||
         *ti == typeid(fast::InklingRelLogitsMaskNorm)) &&
        node.ndim() == 4) {
      // Inkling relative-attention logits [B, H, q, keys]: the key axis
      // grows by +1 per decode token like the KV slice above, and no
      // planner pass reads this node, so the key would otherwise miss on
      // every decode step past the longest earlier generation.
      masked_kv_axis = 3;
    } else if (
        ti != nullptr && *ti == typeid(Concatenate) && node.ndim() == 4 &&
        static_cast<const Concatenate&>(node.primitive()).state() == 2) {
      // Concatenate-grown KV state [B, H, T, D]: the sequence axis grows
      // by +1 per decode token like the KV slice above.
      masked_kv_axis = 2;
    }
    h.mix(
        masked_kv_axis == 2
            ? 0x511ce001ull
            : (masked_kv_axis == 1
                   ? 0x511ce002ull
                   : (masked_kv_axis == 3 ? 0x511ce003ull : 0x511ce000ull)));
    for (int ax = 0; ax < node.ndim(); ++ax) {
      if (ax == masked_kv_axis) {
        h.mix(node.shape(ax) > 0 ? 1ull : 0ull);
      } else {
        h.mix(static_cast<uint64_t>(node.shape(ax)));
      }
    }

    const auto& inputs = node.inputs();
    h.mix(static_cast<uint64_t>(inputs.size()));
    for (const auto& inp : inputs) {
      if (const uint32_t* slot = id_map.find(inp.id()); slot != nullptr) {
        h.mix(static_cast<uint64_t>(*slot));
      } else {
        const uint32_t ext_slot = kExternalSlotBit | next_ext++;
        id_map.put_if_absent(inp.id(), ext_slot);
        h.mix(static_cast<uint64_t>(ext_slot));
        h.mix(static_cast<uint64_t>(inp.dtype().val()));
        h.mix(static_cast<uint64_t>(inp.ndim()));
        const bool kv_leaf = kv_concat_leaves.count(inp.id()) != 0;
        for (int ax = 0; ax < inp.ndim(); ++ax) {
          h.mix(
              kv_leaf && ax == 2
                  ? (inp.shape(ax) > 0 ? 1ull : 0ull)
                  : static_cast<uint64_t>(inp.shape(ax)));
        }
        if (inp.data_size() == 1 && !inp.has_primitive() &&
            inp.data_shared_ptr() != nullptr) {
          if (inp.dtype() == bfloat16) {
            h.mix(0x5ca1bf16ull ^ static_cast<uint64_t>(inp.data<uint16_t>()[0]));
          } else if (inp.dtype() == float32) {
            h.mix(0x5ca1f320ull ^ static_cast<uint64_t>(inp.data<uint32_t>()[0]));
          }
        }
      }
    }

    if (ti == nullptr) {
      continue;
    }
    Primitive& p = node.primitive();
    if (*ti == typeid(QuantizedMatmul)) {
      auto [group_size, bits, mode, transpose] =
          static_cast<const QuantizedMatmul&>(p).state();
      h.mix(static_cast<uint64_t>(group_size));
      h.mix(static_cast<uint64_t>(bits));
      h.mix(static_cast<uint64_t>(static_cast<int>(mode)));
      h.mix(transpose ? 1ull : 0ull);
    } else if (*ti == typeid(GatherQMM)) {
      auto [group_size, bits, mode, transpose, left_sorted, right_sorted] =
          static_cast<const GatherQMM&>(p).state();
      h.mix(static_cast<uint64_t>(group_size));
      h.mix(static_cast<uint64_t>(bits));
      h.mix(static_cast<uint64_t>(static_cast<int>(mode)));
      h.mix((transpose ? 1ull : 0ull) | (left_sorted ? 2ull : 0ull) |
            (right_sorted ? 4ull : 0ull));
    } else if (*ti == typeid(Arange)) {
      auto [start, stop, step] = static_cast<const Arange&>(p).state();
      uint64_t b0 = 0, b1 = 0, b2 = 0;
      std::memcpy(&b0, &start, sizeof(b0));
      std::memcpy(&b1, &stop, sizeof(b1));
      std::memcpy(&b2, &step, sizeof(b2));
      h.mix(b0);
      h.mix(b1);
      h.mix(b2);
    } else if (*ti == typeid(fast::InklingSwigluInterleaved)) {
      const auto& sp = static_cast<const fast::InklingSwigluInterleaved&>(p);
      h.mix_float(sp.gate_cap());
      h.mix_float(sp.up_cap());
    } else if (*ti == typeid(fast::InklingMessageGatePreDown)) {
      h.mix_float(
          static_cast<const fast::InklingMessageGatePreDown&>(p).eps());
    } else if (*ti == typeid(fast::RMSNorm)) {
      h.mix_float(static_cast<const fast::RMSNorm&>(p).state().second);
    } else if (*ti == typeid(fast::RoPE)) {
      const auto& rp = static_cast<const fast::RoPE&>(p);
      const auto& st = rp.state();
      h.mix(rp.has_norm() ? 1ull : 0ull);
      if (rp.has_norm()) {
        h.mix_float(rp.norm_eps());
      }
      h.mix(static_cast<uint64_t>(std::get<1>(st)));
      h.mix(std::get<2>(st) ? 1ull : 0ull);
      h.mix_float(std::get<3>(st));
      h.mix_float(std::get<4>(st));
      h.mix(std::get<5>(st) ? 1ull : 0ull);
      h.mix((p.stream().device.type == mlx::core::Device::gpu &&
             fast::RoPE::use_fallback(p.stream()))
                ? 1ull
                : 0ull);
    } else if (*ti == typeid(Transpose)) {
      const auto& axes = static_cast<const Transpose&>(p).state();
      h.mix(static_cast<uint64_t>(axes.size()));
      for (int ax : axes) {
        h.mix(static_cast<uint64_t>(ax));
      }
    } else if (*ti == typeid(SliceUpdate)) {
      const auto& st = static_cast<const SliceUpdate&>(p).state();
      h.mix(static_cast<uint64_t>(static_cast<int>(std::get<0>(st))));
      if (!inputs.empty()) {
        const array& base = inputs[0];
        uint64_t bflags = (base.flags().row_contiguous ? 1ull : 0ull) |
            (base.size() == base.data_size() ? 2ull : 0ull) |
            ((base.itemsize() != 0 && base.offset() % base.itemsize() == 0)
                 ? 4ull
                 : 0ull);
        h.mix(bflags);
      }
    } else if (*ti == typeid(Gather)) {
      const auto& gst = static_cast<const Gather&>(p).state();
      h.mix(static_cast<uint64_t>(gst.first.size()));
      for (int ax : gst.first) {
        h.mix(static_cast<uint64_t>(ax));
      }
      h.mix(static_cast<uint64_t>(gst.second.size()));
      for (auto sz : gst.second) {
        h.mix(static_cast<uint64_t>(sz));
      }
    } else if (*ti == typeid(fast::Quantize)) {
      const auto& qst = static_cast<const fast::Quantize&>(p).state();
      h.mix(static_cast<uint64_t>(std::get<1>(qst)));
      h.mix(static_cast<uint64_t>(std::get<2>(qst)));
      h.mix(static_cast<uint64_t>(static_cast<int>(std::get<3>(qst))));
      h.mix(std::get<4>(qst) ? 1ull : 0ull);
    } else if (*ti == typeid(fast::GdnConvDeltaUpdate)) {
      h.mix(static_cast<uint64_t>(
          static_cast<const fast::GdnConvDeltaUpdate&>(p).key_dim()));
    } else if (*ti == typeid(fast::ScaledDotProductAttention)) {
      if (node.ndim() == 4 && inputs.size() == 3 &&
          (node.shape(3) == 128 || node.shape(3) == 256) &&
          inputs[1].ndim() == 4) {
        const int64_t k_len = inputs[1].shape(2);
        uint64_t regime = (k_len > 0) ? 1ull : 0ull;
        if (const Device* d = stream_device(node);
            d != nullptr && k_len > 0) {
          const auto& caps = d->capabilities();
          if (sdpa_online_rope_enabled(
                  caps, static_cast<uint32_t>(k_len), node.shape(3), false)) {
            regime |= 2ull;
          }
          if (sdpa_online_rope_enabled(
                  caps, static_cast<uint32_t>(k_len), node.shape(3), true)) {
            regime |= 4ull;
          }
        }
        h.mix(regime);
      }
    }
  }
  return FoldPlanKey{h.lo, h.hi, tape.size()};
}

// Tape-position reference to any array referenced by a cached fold plan:
// either a tape node itself (input_idx == kSelf) or an input slot of a tape
// node. Holds no array handles so cached templates never retain GPU buffers.
struct NodeRef {
  static constexpr uint32_t kSelf = std::numeric_limits<uint32_t>::max();
  uint32_t tape_idx{0};
  uint32_t input_idx{kSelf};

  const array& resolve(const std::deque<array>& tape) const {
    return input_idx == kSelf ? tape[tape_idx]
                              : tape[tape_idx].inputs()[input_idx];
  }
};

struct RoleTmpl {
  uint32_t node_idx{0};
  uint32_t group_ref{0};
  EagerStep step{EagerStep::skip};
  bool lazy_interior{false};
};

struct GemvMemberTmpl {
  uint32_t node_idx{0};
  int32_t epilogue_idx{-1};
  std::optional<NodeRef> addend;
};

struct OutgateTmpl {
  NodeRef gate;
  NodeRef out;
  uint32_t x_idx{0};
  uint32_t sigmoid_idx{0};
};

struct ResNormTmpl {
  uint32_t norm_idx{0};
  NodeRef weight;
  float eps{0.0f};
  bool dead_qmm_out{false};
};

struct RopeEpiSideTmpl {
  uint32_t rope_idx{0};
  size_t member_index{0};
  std::vector<uint32_t> view_chain_indices;
  Shape view_shape;
  Strides view_strides;
  int64_t view_offset{0};
  size_t pair_index{0};
};

struct RopeEpiTmpl {
  RopeEpiSideTmpl q;
  RopeEpiSideTmpl k;
  int dims{0};
  bool traditional{false};
  float base{0.0f};
  float scale{1.0f};
  float norm_eps{0.0f};
};

struct GemvGroupTmpl {
  std::vector<GemvMemberTmpl> members;
  int32_t swiglu_out_idx{-1};
  std::vector<uint32_t> swiglu_role_indices;
  std::optional<GegluParams> geglu;
  std::optional<OutgateTmpl> outgate;
  std::optional<ResNormTmpl> res_norm;
  std::optional<RopeEpiTmpl> rope_epi;
};

struct DenseGemvGroupTmpl {
  std::vector<uint32_t> node_indices;
  NodeRef input;
};

struct SliceUpdatePairTmpl {
  uint32_t first_idx{0};
  uint32_t second_idx{0};
  bool direct{false};
  uint8_t rope_side{0};
  DirectKind sum_kind{DirectKind::none};
  size_t sum_group_index{0};
  size_t sum_member_index{0};
  uint32_t rope_idx{0};
  std::vector<uint32_t> sum_view_chain_indices;
};

struct SdpaTransposeTmpl {
  uint32_t sdpa_idx{0};
  uint32_t reshape_idx{0};
  std::vector<uint32_t> chain_indices;
};

struct SdpaOutgateTmpl {
  uint32_t sdpa_idx{0};
  uint32_t tail_idx{0};
  NodeRef gate_src;
  bool tail_token_major{false};
  std::vector<uint32_t> skip_indices;
};

struct InklingMgBatchTmpl {
  std::array<uint32_t, 3> pre_idx;
  std::array<uint32_t, 3> post_idx;
  float eps{0.f};
};

struct SdpaOnlineRopeTmpl {
  uint32_t q_rope_idx{0};
  uint32_t k_rope_idx{0};
  uint32_t sdpa_idx{0};
  NodeRef q_raw;
  NodeRef k_raw;
  NodeRef offset;
  std::optional<NodeRef> q_weight;
  std::optional<NodeRef> k_weight;
  int32_t q_view_idx{-1};
  int32_t k_view_idx{-1};
  int q_norm_fold{-1};
  int k_norm_fold{-1};
  size_t pair_index{0};
  bool has_norm{false};
  float eps{0.0f};
  float base{0.0f};
  float scale{1.0f};
  int dims{0};
  bool q_fold_only{false};
};

struct RopePairTmpl {
  uint32_t first_idx{0};
  uint32_t second_idx{0};
  std::array<int, 2> norm_folds{-1, -1};
};

struct AddNormPairTmpl {
  uint32_t add_idx{0};
  uint32_t norm_idx{0};
};

struct NormNormPairTmpl {
  uint32_t first_idx{0};
  uint32_t second_idx{0};
};

struct CastNormPairTmpl {
  uint32_t cast_idx{0};
  uint32_t norm_idx{0};
};

struct NormAddTmpl {
  uint32_t pre_idx{0};
  uint32_t add_idx{0};
  std::optional<uint32_t> norm_idx;
};

struct RopeNormTmpl {
  uint32_t norm_idx{0};
  uint32_t rope_idx{0};
  int32_t view_idx{-1};
  NodeRef x;
  NodeRef w;
  float eps{0.0f};
};

struct PrologueFoldTmpl {
  uint32_t quant_idx{0};
  NodeRef ids;
  NodeRef w;
  NodeRef scales;
  NodeRef biases;
  std::vector<uint32_t> replay_indices;
  int bits{0};
  int group_size{0};
  int64_t words_per_row{0};
  int64_t groups_per_row{0};
  int64_t nrows{0};
  int32_t norm_out_idx{-1};
  std::optional<NodeRef> norm_weight;
  float norm_eps{0.0f};
};

struct GdnInProjBaTmpl {
  uint32_t gdn_idx{0};
  uint32_t a_idx{0};
  uint32_t b_idx{0};
  NodeRef x;
  NodeRef w_a;
  NodeRef s_a;
  NodeRef b_a;
  NodeRef w_b;
  NodeRef s_b;
  NodeRef b_b;
  uint32_t k{0};
  uint32_t hv{0};
};

struct MoeWeightedSumTmpl {
  uint32_t out_idx{0};
  NodeRef experts;
  NodeRef scores;
  std::optional<NodeRef> addend;
  uint32_t n_rows{0};
  uint32_t k_experts{0};
  uint32_t d_dim{0};
  bool scores_f32{false};
  std::vector<uint32_t> replay_indices;
};

struct MoeRouterTmpl {
  NodeRef logits;
  uint32_t inds_idx{0};
  uint32_t scores_idx{0};
  uint32_t n_rows{0};
  uint32_t num_experts{0};
  uint32_t top_k{0};
  bool renorm{false};
  bool f32_topk_softmax{false};
  bool desc_inds{false};
  std::vector<uint32_t> pre_replay_indices;
  std::vector<uint32_t> post_skip_indices;
  bool fused_bf16w{false};
  std::optional<NodeRef> router_x;
  std::optional<NodeRef> router_w;
  uint32_t router_logits_idx{0};
  uint32_t router_k_dim{0};
};

struct GegluTmpl {
  uint32_t out_idx{0};
  NodeRef gate;
  std::optional<NodeRef> up;
  float c_cubic{0.0f};
  float c_sqrt2pi{0.0f};
  std::vector<uint32_t> replay_indices;
};

struct UnitWeightTmpl {
  uint32_t add_idx{0};
  NodeRef base_w;
};

struct GatherQmmSwigluTmpl {
  uint32_t out_idx{0};
  NodeRef x;
  NodeRef gate_w;
  NodeRef gate_s;
  NodeRef gate_b;
  NodeRef up_w;
  NodeRef up_s;
  NodeRef up_b;
  std::optional<NodeRef> lhs;
  std::optional<NodeRef> rhs;
  uint32_t index_count{0};
  uint32_t n_dim{0};
  uint32_t k_dim{0};
  bool lhs_const_zero{false};
  std::vector<uint32_t> replay_indices;
};

struct Bf16RouterMatmulTmpl {
  uint32_t out_idx{0};
  NodeRef x;
  NodeRef w;
  uint32_t m_rows{0};
  uint32_t e_experts{0};
  uint32_t k_dim{0};
  std::vector<uint32_t> replay_indices;
};

struct GatherFpSwigluTmpl {
  uint32_t gather_idx{0};
  uint32_t swiglu_idx{0};
  float gate_cap{0.0f};
  float up_cap{0.0f};
};
struct GatherFpCombineTmpl {
  uint32_t gather_idx{0};
  uint32_t combine_idx{0};
  // Private view nodes between gather and combine, producer order.
  std::vector<uint32_t> view_indices;
};
struct MoeCombineConvResTmpl {
  uint32_t combine_idx{0};
  uint32_t conv_idx{0};
  // The folded expert output GEMM, then its views, producer order.
  std::vector<uint32_t> gather_indices;
};
struct QmmConvResTmpl {
  uint32_t qmm_idx{0};
  uint32_t conv_idx{0};
};
struct QmmHcInjectTmpl {
  uint32_t qmm_idx{0};
  uint32_t inject_idx{0};
};
struct NormApplyTmpl {
  uint32_t consumer_idx{0};
  bool normed_in_tape{false};
};
struct GdnEagerConvTmpl {
  uint32_t y_out_idx{0};
  uint32_t gdn_idx{0};
  int32_t conv_state_out_idx{-1};
  NodeRef conv_state;
  NodeRef mixed_qkv;
  NodeRef conv_w;
  NodeRef a_in;
  NodeRef b_in;
  NodeRef A_log;
  NodeRef dt_bias;
  NodeRef h0;
  NodeRef norm_gate;
  NodeRef norm_w;
  uint32_t hk{0};
  uint32_t hv{0};
  uint32_t key_dim{0};
  uint32_t conv_dim{0};
  float qk_eps{0.0f};
  float qk_scale_q{0.0f};
  float qk_scale_k{0.0f};
  float norm_eps{0.0f};
  bool sigmoid_gate{false};
  bool a_log_f32{false};
  std::vector<uint32_t> pre_replay_indices;
  std::vector<uint32_t> post_skip_indices;
};


struct GatherQmmWsumTmpl {
  uint32_t out_idx{0};
  NodeRef x;
  NodeRef w;
  NodeRef s;
  NodeRef b;
  std::optional<NodeRef> lhs;
  NodeRef rhs;
  NodeRef scores;
  uint32_t m_tokens{0};
  uint32_t top_k{0};
  uint32_t n_dim{0};
  uint32_t k_dim{0};
  bool w_is_f32{false};
  bool prod_round_bf16{false};
  bool lhs_ident{false};
  bool lhs_zero{false};
  bool is_f16{false};
  std::optional<NodeRef> shared_expert;
  std::optional<NodeRef> shared_gate;
  std::optional<NodeRef> hyper;
  std::optional<NodeRef> inject;
  uint32_t hc_streams{0};
  bool has_shared_residual{false};
  bool has_hc_inject{false};
  std::vector<uint32_t> replay_indices;
};
struct GroupedRmsNormTmpl {
  uint32_t out_idx{0};
  NodeRef x;
  NodeRef w_one;
  NodeRef w;
  uint32_t num_groups{0};
  uint32_t group_dim{0};
  uint32_t total_rows{0};
  float eps{1e-6f};
  std::vector<uint32_t> replay_indices;
};
struct NormGatedTmpl {
  uint32_t out_idx{0};
  NodeRef x;
  NodeRef w;
  NodeRef gate;
  float eps{1e-6f};
  bool sigmoid_only{true};
  std::vector<std::pair<uint32_t, size_t>> replay_indices;
};


struct FoldPlanTemplate {
  std::vector<RoleTmpl> roles;
  std::vector<GemvGroupTmpl> gemv_groups;
  std::vector<DenseGemvGroupTmpl> dense_gemv_groups;
  std::vector<SliceUpdatePairTmpl> slice_update_pairs;
  std::vector<SdpaTransposeTmpl> sdpa_transpose_folds;
  std::vector<SdpaOutgateTmpl> sdpa_outgate_folds;
  std::vector<InklingMgBatchTmpl> inkling_mg_batch_folds;
  std::vector<SdpaOnlineRopeTmpl> sdpa_online_rope_plans;
  std::vector<RopePairTmpl> rope_pairs;
  std::vector<AddNormPairTmpl> add_norm_pairs;
  std::vector<NormNormPairTmpl> norm_norm_pairs;
  std::vector<CastNormPairTmpl> cast_norm_pairs;
  std::vector<NormAddTmpl> norm_adds;
  std::vector<RopeNormTmpl> rope_norms;
  std::vector<PrologueFoldTmpl> prologue_folds;
  std::vector<GdnInProjBaTmpl> gdn_ba_folds;
  std::vector<MoeWeightedSumTmpl> moe_wsum_folds;
  std::vector<MoeRouterTmpl> moe_router_folds;
  std::vector<GegluTmpl> geglu_folds;
  std::vector<UnitWeightTmpl> unit_weight_folds;
  std::vector<GatherQmmSwigluTmpl> gather_swiglu_folds;
  std::vector<Bf16RouterMatmulTmpl> router_bf16w_folds;
  std::vector<GatherFpSwigluTmpl> gather_fp_swiglu_folds;
  std::vector<GatherFpCombineTmpl> gather_fp_combine_folds;
  std::vector<MoeCombineConvResTmpl> moe_combine_convres_folds;
  std::vector<QmmConvResTmpl> qmm_convres_folds;
  std::vector<QmmHcInjectTmpl> qmm_hc_inject_folds;
  std::vector<NormApplyTmpl> norm_apply_folds;
  std::vector<GroupedRmsNormTmpl> grouped_rms_folds;
  std::vector<NormGatedTmpl> norm_gated_folds;
  std::vector<GatherQmmWsumTmpl> gather_wsum_folds;
  std::vector<GdnEagerConvTmpl> gdn_conv_folds;
};

struct FoldPlanCacheEntry {
  FoldPlanKey key;
  FoldPlanTemplate tmpl;
};

struct FoldPlanCacheState {
  static constexpr size_t kMaxEntries = 16;
  std::vector<FoldPlanCacheEntry> entries;
  uint64_t hits{0};
  uint64_t misses{0};
  uint64_t revalidation_fallbacks{0};
};

FoldPlanCacheState& fold_plan_cache_state() {
  static thread_local FoldPlanCacheState cache;
  return cache;
}

const FoldPlanTemplate* fold_plan_cache_lookup(const FoldPlanKey& key) {
  auto& cache = fold_plan_cache_state();
  for (size_t i = 0; i < cache.entries.size(); ++i) {
    if (cache.entries[i].key == key) {
      if (i > 0) {
        std::rotate(
            cache.entries.begin(),
            cache.entries.begin() + static_cast<ptrdiff_t>(i),
            cache.entries.begin() + static_cast<ptrdiff_t>(i + 1));
      }
      return &cache.entries[0].tmpl;
    }
  }
  return nullptr;
}

void fold_plan_cache_insert(const FoldPlanKey& key, FoldPlanTemplate&& tmpl) {
  auto& cache = fold_plan_cache_state();
  for (size_t i = 0; i < cache.entries.size(); ++i) {
    if (cache.entries[i].key == key) {
      cache.entries[i].tmpl = std::move(tmpl);
      if (i > 0) {
        std::rotate(
            cache.entries.begin(),
            cache.entries.begin() + static_cast<ptrdiff_t>(i),
            cache.entries.begin() + static_cast<ptrdiff_t>(i + 1));
      }
      return;
    }
  }
  if (cache.entries.size() >= FoldPlanCacheState::kMaxEntries) {
    cache.entries.pop_back();
  }
  cache.entries.insert(
      cache.entries.begin(), FoldPlanCacheEntry{key, std::move(tmpl)});
}

std::optional<uint32_t> find_tape_pos(
    std::uintptr_t id,
    const TapeIndex<uint32_t>& id_map) {
  const uint32_t* p = id_map.find(id);
  if (p == nullptr || (*p & kExternalSlotBit) != 0) {
    return std::nullopt;
  }
  return *p;
}

std::optional<NodeRef> find_node_ref(
    const array& target,
    uint32_t hint_idx,
    const std::deque<array>& tape,
    const TapeIndex<uint32_t>& id_map) {
  if (auto pos = find_tape_pos(target.id(), id_map)) {
    return NodeRef{*pos, NodeRef::kSelf};
  }
  const auto& inps = tape[hint_idx].inputs();
  for (uint32_t k = 0; k < static_cast<uint32_t>(inps.size()); ++k) {
    if (inps[k].id() == target.id()) {
      return NodeRef{hint_idx, k};
    }
  }
  // One-hop view unwrap (e.g. Broadcast(bias), Flatten(x), Reshape(gate_src)).
  for (uint32_t k = 0; k < static_cast<uint32_t>(inps.size()); ++k) {
    if (auto mid = find_tape_pos(inps[k].id(), id_map)) {
      const auto& minps = tape[*mid].inputs();
      for (uint32_t m = 0; m < static_cast<uint32_t>(minps.size()); ++m) {
        if (minps[m].id() == target.id()) {
          return NodeRef{*mid, m};
        }
      }
    }
  }
  return std::nullopt;
}

std::optional<FoldPlanTemplate> extract_fold_plan_template(
    const EagerFusionState& state,
    const std::deque<array>& tape,
    const TapeIndex<uint32_t>& id_map) {
  FoldPlanTemplate tmpl;
  const uint32_t n = static_cast<uint32_t>(tape.size());

  // 1. Roles (SwiGLU chain roles + Outgate/RopeEpi skip roles).
  tmpl.roles.reserve(state.roles.size());
  for (const auto& [id, role] : state.roles) {
    auto node_idx = find_tape_pos(id, id_map);
    if (!node_idx) {
      return std::nullopt;
    }
    uint32_t group_ref = 0;
    if (role.step == EagerStep::skip || is_elem_chain_step(role.step)) {
      group_ref = static_cast<uint32_t>(role.group);
    } else {
      auto tail_idx = find_tape_pos(role.group, id_map);
      if (!tail_idx) {
        return std::nullopt;
      }
      group_ref = *tail_idx;
    }
    tmpl.roles.push_back(
        RoleTmpl{*node_idx, group_ref, role.step, role.lazy_interior});
  }

  // 2. Quantized GEMV groups.
  tmpl.gemv_groups.reserve(state.gemv_groups.size());
  std::vector<std::vector<uint32_t>> extra_gemv_roles(state.gemv_groups.size());
  for (uint32_t i = 0; i < n; ++i) {
    if (const size_t* gi = state.gemv_roles.find(tape[i].id())) {
      const auto& g = state.gemv_groups[*gi];
      bool is_member_or_ep = false;
      for (const auto& m : g.members) {
        if (m.node.id() == tape[i].id() ||
            (m.epilogue && m.epilogue->id() == tape[i].id())) {
          is_member_or_ep = true;
          break;
        }
      }
      if (!is_member_or_ep) {
        extra_gemv_roles[*gi].push_back(i);
      }
    }
  }
  for (size_t gi = 0; gi < state.gemv_groups.size(); ++gi) {
    const auto& g = state.gemv_groups[gi];
    GemvGroupTmpl gt;
    gt.members.reserve(g.members.size());
    for (const auto& m : g.members) {
      auto node_idx = find_tape_pos(m.node.id(), id_map);
      if (!node_idx) {
        return std::nullopt;
      }
      GemvMemberTmpl mt;
      mt.node_idx = *node_idx;
      if (m.epilogue) {
        auto ep_idx = find_tape_pos(m.epilogue->id(), id_map);
        if (!ep_idx) {
          return std::nullopt;
        }
        mt.epilogue_idx = static_cast<int32_t>(*ep_idx);
        if (m.addend) {
          auto addend_ref = find_node_ref(*m.addend, *ep_idx, tape, id_map);
          if (!addend_ref) {
            return std::nullopt;
          }
          mt.addend = *addend_ref;
        }
      }
      gt.members.push_back(std::move(mt));
    }
    if (g.swiglu_out) {
      auto sw_idx = find_tape_pos(g.swiglu_out->id(), id_map);
      if (!sw_idx) {
        return std::nullopt;
      }
      gt.swiglu_out_idx = static_cast<int32_t>(*sw_idx);
      gt.swiglu_role_indices = std::move(extra_gemv_roles[gi]);
      gt.geglu = g.geglu;
    }
    if (g.outgate) {
      auto x_idx = find_tape_pos(g.outgate->x.id(), id_map);
      auto sig_idx = find_tape_pos(g.outgate->sigmoid_id, id_map);
      if (!x_idx || !sig_idx) {
        return std::nullopt;
      }
      auto gate_ref = find_node_ref(g.outgate->gate, *sig_idx, tape, id_map);
      auto out_ref = find_node_ref(g.outgate->out, *x_idx, tape, id_map);
      if (!gate_ref || !out_ref) {
        return std::nullopt;
      }
      gt.outgate = OutgateTmpl{*gate_ref, *out_ref, *x_idx, *sig_idx};
    }
    if (g.res_norm) {
      auto norm_idx = find_tape_pos(g.res_norm->out.id(), id_map);
      if (!norm_idx) {
        return std::nullopt;
      }
      auto w_ref = find_node_ref(g.res_norm->weight, *norm_idx, tape, id_map);
      if (!w_ref) {
        return std::nullopt;
      }
      gt.res_norm =
          ResNormTmpl{*norm_idx, *w_ref, g.res_norm->eps, g.res_norm->dead_qmm_out};
    }
    if (g.rope_epi) {
      auto extract_side = [&](const RopeEpiSide& s) -> std::optional<RopeEpiSideTmpl> {
        auto r_idx = find_tape_pos(s.rope.id(), id_map);
        if (!r_idx) {
          return std::nullopt;
        }
        RopeEpiSideTmpl st;
        st.rope_idx = *r_idx;
        st.member_index = s.member_index;
        st.view_chain_indices.reserve(s.view_chain.size());
        for (const auto& v : s.view_chain) {
          auto v_idx = find_tape_pos(v.id(), id_map);
          if (!v_idx) {
            return std::nullopt;
          }
          st.view_chain_indices.push_back(*v_idx);
        }
        st.view_shape = s.view_shape;
        st.view_strides = s.view_strides;
        st.view_offset = s.view_offset;
        st.pair_index = s.pair_index;
        return st;
      };
      auto qs = extract_side(g.rope_epi->q);
      auto ks = extract_side(g.rope_epi->k);
      if (!qs || !ks) {
        return std::nullopt;
      }
      gt.rope_epi = RopeEpiTmpl{
          std::move(*qs),
          std::move(*ks),
          g.rope_epi->dims,
          g.rope_epi->traditional,
          g.rope_epi->base,
          g.rope_epi->scale,
          g.rope_epi->norm_eps};
    }
    tmpl.gemv_groups.push_back(std::move(gt));
  }

  // 3. Dense GEMV groups.
  tmpl.dense_gemv_groups.reserve(state.dense_gemv_groups.size());
  for (const auto& dg : state.dense_gemv_groups) {
    if (dg.nodes.empty() || !dg.input) {
      return std::nullopt;
    }
    DenseGemvGroupTmpl dgt;
    dgt.node_indices.reserve(dg.nodes.size());
    for (const auto& nd : dg.nodes) {
      auto idx = find_tape_pos(nd.id(), id_map);
      if (!idx) {
        return std::nullopt;
      }
      dgt.node_indices.push_back(*idx);
    }
    auto in_ref = find_node_ref(*dg.input, dgt.node_indices[0], tape, id_map);
    if (!in_ref) {
      return std::nullopt;
    }
    dgt.input = *in_ref;
    tmpl.dense_gemv_groups.push_back(std::move(dgt));
  }

  // 4. SliceUpdate pairs + producer-direct KV bindings.
  std::vector<std::vector<uint32_t>> views_by_pair(
      state.slice_update_pairs.size());
  for (uint32_t i = 0; i < n; ++i) {
    if (const size_t* pi = state.reshape_redirect_roles.find(tape[i].id())) {
      views_by_pair[*pi].push_back(i);
    }
  }
  tmpl.slice_update_pairs.reserve(state.slice_update_pairs.size());
  for (size_t pi = 0; pi < state.slice_update_pairs.size(); ++pi) {
    const auto& pair = state.slice_update_pairs[pi];
    auto first_idx = find_tape_pos(pair.nodes[0].id(), id_map);
    auto second_idx = find_tape_pos(pair.nodes[1].id(), id_map);
    if (!first_idx || !second_idx) {
      return std::nullopt;
    }
    SliceUpdatePairTmpl pt;
    pt.first_idx = *first_idx;
    pt.second_idx = *second_idx;
    // A QKVR pair is stored plain: instantiation marks it again.
    pt.direct = pair.direct && pair.qkvr_keys < 0;
    if (pt.direct) {
      if (!pair.windows[0]) {
        return std::nullopt;
      }
      pt.rope_side =
          (pair.windows[0]->node.id() == pair.nodes[0].id()) ? 0 : 1;
      auto r_idx = find_tape_pos(
          pair.nodes[pt.rope_side].inputs()[1].id(), id_map);
      if (!r_idx) {
        return std::nullopt;
      }
      pt.rope_idx = *r_idx;
      pt.sum_view_chain_indices = std::move(views_by_pair[pi]);

      // Keys-only producer-direct (batched decode): sum_kind stays
      // DirectKind::none and the values member evals on the ordinary
      // path, so there is nothing more to record.
      if (!pair.windows[1]) {
        tmpl.slice_update_pairs.push_back(std::move(pt));
        continue;
      }

      const std::uintptr_t sum_su_id = pair.windows[1]->node.id();
      bool found_sum = false;
      for (size_t gi = 0; gi < state.gemv_groups.size() && !found_sum; ++gi) {
        for (size_t mi = 0; mi < state.gemv_groups[gi].members.size(); ++mi) {
          const auto& sw = state.gemv_groups[gi].members[mi].sum_window;
          if (sw && sw->node.id() == sum_su_id) {
            pt.sum_kind = DirectKind::values_sum;
            pt.sum_group_index = gi;
            pt.sum_member_index = mi;
            found_sum = true;
            break;
          }
        }
      }
      for (size_t gi = 0; gi < state.dense_gemv_groups.size() && !found_sum;
           ++gi) {
        const auto& sws = state.dense_gemv_groups[gi].sum_windows;
        for (size_t mi = 0; mi < sws.size(); ++mi) {
          if (sws[mi] && sws[mi]->node.id() == sum_su_id) {
            pt.sum_kind = DirectKind::dense_values;
            pt.sum_group_index = gi;
            pt.sum_member_index = mi;
            found_sum = true;
            break;
          }
        }
      }
      if (!found_sum) {
        return std::nullopt;
      }
    }
    tmpl.slice_update_pairs.push_back(std::move(pt));
  }

  // 5. SDPA out-transpose folds.
  tmpl.sdpa_transpose_folds.resize(state.sdpa_transpose_folds.size());
  for (size_t fi = 0; fi < state.sdpa_transpose_folds.size(); ++fi) {
    const auto& f = state.sdpa_transpose_folds[fi];
    auto r_idx = find_tape_pos(f.reshape.id(), id_map);
    if (!r_idx) {
      return std::nullopt;
    }
    tmpl.sdpa_transpose_folds[fi].reshape_idx = *r_idx;
    tmpl.sdpa_transpose_folds[fi].chain_indices.reserve(f.chain.size());
    for (const auto& c : f.chain) {
      auto c_idx = find_tape_pos(c.id(), id_map);
      if (!c_idx) {
        return std::nullopt;
      }
      tmpl.sdpa_transpose_folds[fi].chain_indices.push_back(*c_idx);
    }
  }
  for (const auto& [id, fi] : state.sdpa_transpose_plans) {
    auto s_idx = find_tape_pos(id, id_map);
    if (!s_idx) {
      return std::nullopt;
    }
    tmpl.sdpa_transpose_folds[fi].sdpa_idx = *s_idx;
  }

  // 6. SDPA out-gate folds.
  tmpl.sdpa_outgate_folds.resize(state.sdpa_outgate_folds.size());
  for (const auto& [id, fi] : state.sdpa_outgate_plans) {
    auto s_idx = find_tape_pos(id, id_map);
    if (!s_idx) {
      return std::nullopt;
    }
    tmpl.sdpa_outgate_folds[fi].sdpa_idx = *s_idx;
  }
  for (const auto& [id, fi] : state.sdpa_outgate_skip_roles) {
    auto sk_idx = find_tape_pos(id, id_map);
    if (!sk_idx) {
      return std::nullopt;
    }
    tmpl.sdpa_outgate_folds[fi].skip_indices.push_back(*sk_idx);
  }
  for (size_t fi = 0; fi < state.sdpa_outgate_folds.size(); ++fi) {
    const auto& f = state.sdpa_outgate_folds[fi];
    auto tail_idx = find_tape_pos(f.plan.tail.id(), id_map);
    if (!tail_idx) {
      return std::nullopt;
    }
    tmpl.sdpa_outgate_folds[fi].tail_idx = *tail_idx;
    uint32_t sig_hint = *tail_idx;
    for (uint32_t si : tmpl.sdpa_outgate_folds[fi].skip_indices) {
      if (is_op(&tape[si], typeid(Sigmoid))) {
        sig_hint = si;
        break;
      }
    }
    auto g_ref = find_node_ref(f.plan.gate_src, sig_hint, tape, id_map);
    if (!g_ref) {
      return std::nullopt;
    }
    tmpl.sdpa_outgate_folds[fi].gate_src = *g_ref;
    tmpl.sdpa_outgate_folds[fi].tail_token_major = f.plan.tail_token_major;
  }

  tmpl.inkling_mg_batch_folds.resize(state.inkling_mg_batch_folds.size());
  for (size_t fi = 0; fi < state.inkling_mg_batch_folds.size(); ++fi) {
    const auto& f = state.inkling_mg_batch_folds[fi];
    for (int ch = 0; ch < 3; ++ch) {
      auto p_idx = find_tape_pos(f.plan.pre[ch].id(), id_map);
      auto o_idx = find_tape_pos(f.plan.post[ch].id(), id_map);
      if (!p_idx || !o_idx) {
        return std::nullopt;
      }
      tmpl.inkling_mg_batch_folds[fi].pre_idx[ch] = *p_idx;
      tmpl.inkling_mg_batch_folds[fi].post_idx[ch] = *o_idx;
    }
    tmpl.inkling_mg_batch_folds[fi].eps = f.plan.eps;
  }

  // 7. Add -> RMSNorm pairs.
  tmpl.add_norm_pairs.reserve(state.add_norm_pairs.size());
  for (const auto& p : state.add_norm_pairs) {
    auto a_idx = find_tape_pos(p.nodes[0].id(), id_map);
    auto n_idx = find_tape_pos(p.nodes[1].id(), id_map);
    if (!a_idx || !n_idx) {
      return std::nullopt;
    }
    tmpl.add_norm_pairs.push_back(AddNormPairTmpl{*a_idx, *n_idx});
  }

  // 7b. RMSNorm + RMSNorm pairs.
  tmpl.norm_norm_pairs.reserve(state.norm_norm_pairs.size());
  for (const auto& p : state.norm_norm_pairs) {
    auto a_idx = find_tape_pos(p.nodes[0].id(), id_map);
    auto b_idx = find_tape_pos(p.nodes[1].id(), id_map);
    if (!a_idx || !b_idx) {
      return std::nullopt;
    }
    tmpl.norm_norm_pairs.push_back(NormNormPairTmpl{*a_idx, *b_idx});
  }

  // 7c. AsType(bf16 -> f32) -> RMSNorm pairs.
  tmpl.cast_norm_pairs.reserve(state.cast_norm_pairs.size());
  for (const auto& p : state.cast_norm_pairs) {
    auto c_idx = find_tape_pos(p.nodes[0].id(), id_map);
    auto n_idx = find_tape_pos(p.nodes[1].id(), id_map);
    if (!c_idx || !n_idx) {
      return std::nullopt;
    }
    tmpl.cast_norm_pairs.push_back(CastNormPairTmpl{*c_idx, *n_idx});
  }

  // 7d. RMSNorm -> residual Add (-> RMSNorm) folds.
  tmpl.norm_adds.reserve(state.norm_adds.size());
  for (const auto& f : state.norm_adds) {
    auto p_idx = find_tape_pos(f.pre.id(), id_map);
    auto a_idx = find_tape_pos(f.add.id(), id_map);
    if (!p_idx || !a_idx) {
      return std::nullopt;
    }
    NormAddTmpl nt{*p_idx, *a_idx, std::nullopt};
    if (f.norm) {
      auto n_idx = find_tape_pos(f.norm->id(), id_map);
      if (!n_idx) {
        return std::nullopt;
      }
      nt.norm_idx = *n_idx;
    }
    tmpl.norm_adds.push_back(nt);
  }

  // 8. RMSNorm -> RoPE folds.
  tmpl.rope_norms.reserve(state.rope_norms.size());
  for (const auto& f : state.rope_norms) {
    auto n_idx = find_tape_pos(f.norm.id(), id_map);
    auto r_idx = find_tape_pos(f.rope.id(), id_map);
    if (!n_idx || !r_idx) {
      return std::nullopt;
    }
    int32_t view_idx = -1;
    if (f.view) {
      auto v_idx = find_tape_pos(f.view->id(), id_map);
      if (!v_idx) {
        return std::nullopt;
      }
      view_idx = static_cast<int32_t>(*v_idx);
    }
    auto x_ref = find_node_ref(f.x, *n_idx, tape, id_map);
    auto w_ref = find_node_ref(f.w, *n_idx, tape, id_map);
    if (!x_ref || !w_ref) {
      return std::nullopt;
    }
    tmpl.rope_norms.push_back(
        RopeNormTmpl{*n_idx, *r_idx, view_idx, *x_ref, *w_ref, f.eps});
  }

  // 9. SDPA online-rope plans.
  tmpl.sdpa_online_rope_plans.reserve(state.sdpa_online_rope_plans.size());
  for (const auto& p : state.sdpa_online_rope_plans) {
    auto qr_idx = find_tape_pos(p.q_rope.id(), id_map);
    auto kr_idx = find_tape_pos(p.k_rope.id(), id_map);
    auto s_idx = find_tape_pos(p.sdpa.id(), id_map);
    if (!qr_idx || !kr_idx || !s_idx) {
      return std::nullopt;
    }
    const uint32_t q_hint = p.q_norm_fold >= 0
        ? tmpl.rope_norms[p.q_norm_fold].norm_idx
        : *qr_idx;
    const uint32_t k_hint = p.k_norm_fold >= 0
        ? tmpl.rope_norms[p.k_norm_fold].norm_idx
        : *kr_idx;
    auto q_raw_ref = find_node_ref(p.q_raw, q_hint, tape, id_map);
    auto k_raw_ref = find_node_ref(p.k_raw, k_hint, tape, id_map);
    auto off_ref = find_node_ref(p.offset, *qr_idx, tape, id_map);
    if (!q_raw_ref || !k_raw_ref || !off_ref) {
      return std::nullopt;
    }
    std::optional<NodeRef> qw_ref;
    std::optional<NodeRef> kw_ref;
    if (p.q_weight) {
      qw_ref = find_node_ref(*p.q_weight, q_hint, tape, id_map);
      if (!qw_ref) {
        return std::nullopt;
      }
    }
    if (p.k_weight) {
      kw_ref = find_node_ref(*p.k_weight, k_hint, tape, id_map);
      if (!kw_ref) {
        return std::nullopt;
      }
    }
    int32_t qv_idx = -1;
    int32_t kv_idx = -1;
    if (p.q_view) {
      auto v = find_tape_pos(p.q_view->id(), id_map);
      if (!v) {
        return std::nullopt;
      }
      qv_idx = static_cast<int32_t>(*v);
    }
    if (p.k_view) {
      auto v = find_tape_pos(p.k_view->id(), id_map);
      if (!v) {
        return std::nullopt;
      }
      kv_idx = static_cast<int32_t>(*v);
    }
    tmpl.sdpa_online_rope_plans.push_back(SdpaOnlineRopeTmpl{
        *qr_idx,
        *kr_idx,
        *s_idx,
        *q_raw_ref,
        *k_raw_ref,
        *off_ref,
        qw_ref,
        kw_ref,
        qv_idx,
        kv_idx,
        p.q_norm_fold,
        p.k_norm_fold,
        p.pair_index,
        p.has_norm,
        p.eps,
        p.base,
        p.scale,
        p.dims,
        p.q_fold_only});
  }

  // 10. RoPE pairs.
  tmpl.rope_pairs.reserve(state.rope_pairs.size());
  for (const auto& p : state.rope_pairs) {
    auto f_idx = find_tape_pos(p.nodes[0].id(), id_map);
    auto s_idx = find_tape_pos(p.nodes[1].id(), id_map);
    if (!f_idx || !s_idx) {
      return std::nullopt;
    }
    tmpl.rope_pairs.push_back(RopePairTmpl{*f_idx, *s_idx, p.norm_folds});
  }

  // 11. Quantized-embedding prologue folds.
  tmpl.prologue_folds.reserve(state.prologue_folds.size());
  for (const auto& f : state.prologue_folds) {
    auto q_idx = find_tape_pos(f.quant.id(), id_map);
    if (!q_idx || f.replay.empty()) {
      return std::nullopt;
    }
    PrologueFoldTmpl pt;
    pt.quant_idx = *q_idx;
    pt.replay_indices.reserve(f.replay.size());
    std::vector<uint32_t> gather_indices;
    for (const auto& step : f.replay) {
      auto s_idx = find_tape_pos(step.node.id(), id_map);
      if (!s_idx) {
        return std::nullopt;
      }
      pt.replay_indices.push_back(*s_idx);
      if (is_op(&tape[*s_idx], typeid(Gather))) {
        gather_indices.push_back(*s_idx);
      }
    }
    if (gather_indices.size() != 3) {
      return std::nullopt;
    }
    auto ids_ref = find_node_ref(f.ids, gather_indices[0], tape, id_map);
    auto w_ref = find_node_ref(f.w, gather_indices[0], tape, id_map);
    auto s_ref = find_node_ref(f.scales, gather_indices[1], tape, id_map);
    auto b_ref = find_node_ref(f.biases, gather_indices[2], tape, id_map);
    if (!ids_ref || !w_ref || !s_ref || !b_ref) {
      return std::nullopt;
    }
    pt.ids = *ids_ref;
    pt.w = *w_ref;
    pt.scales = *s_ref;
    pt.biases = *b_ref;
    pt.bits = f.bits;
    pt.group_size = f.group_size;
    pt.words_per_row = f.words_per_row;
    pt.groups_per_row = f.groups_per_row;
    pt.nrows = f.nrows;
    if (f.norm_out && f.norm_weight) {
      auto no_idx = find_tape_pos(f.norm_out->id(), id_map);
      if (!no_idx) {
        return std::nullopt;
      }
      auto nw_ref = find_node_ref(*f.norm_weight, *no_idx, tape, id_map);
      if (!nw_ref) {
        return std::nullopt;
      }
      pt.norm_out_idx = static_cast<int32_t>(*no_idx);
      pt.norm_weight = *nw_ref;
      pt.norm_eps = f.norm_eps;
    }
    tmpl.prologue_folds.push_back(std::move(pt));
  }

  // 12. GDN in_proj_a/b prologue folds.
  if (!state.gdn_ba_folds.empty()) {
    std::vector<int32_t> gdn_idx_by_fold(state.gdn_ba_folds.size(), -1);
    for (uint32_t i = 0; i < n; ++i) {
      if (is_op(&tape[i], typeid(fast::GdnConvDeltaUpdate))) {
        if (const size_t* fi = state.gdn_ba_roles.find(tape[i].id())) {
          gdn_idx_by_fold[*fi] = static_cast<int32_t>(i);
        }
      }
    }
    tmpl.gdn_ba_folds.reserve(state.gdn_ba_folds.size());
    for (size_t fi = 0; fi < state.gdn_ba_folds.size(); ++fi) {
      const auto& f = state.gdn_ba_folds[fi];
      auto a_idx = find_tape_pos(f.a_node.id(), id_map);
      auto b_idx = find_tape_pos(f.b_node.id(), id_map);
      if (gdn_idx_by_fold[fi] < 0 || !a_idx || !b_idx) {
        return std::nullopt;
      }
      auto x_ref = find_node_ref(f.plan.x, *a_idx, tape, id_map);
      auto wa_ref = find_node_ref(f.plan.w_a, *a_idx, tape, id_map);
      auto sa_ref = find_node_ref(f.plan.s_a, *a_idx, tape, id_map);
      auto ba_ref = find_node_ref(f.plan.b_a, *a_idx, tape, id_map);
      auto wb_ref = find_node_ref(f.plan.w_b, *b_idx, tape, id_map);
      auto sb_ref = find_node_ref(f.plan.s_b, *b_idx, tape, id_map);
      auto bb_ref = find_node_ref(f.plan.b_b, *b_idx, tape, id_map);
      if (!x_ref || !wa_ref || !sa_ref || !ba_ref || !wb_ref || !sb_ref ||
          !bb_ref) {
        return std::nullopt;
      }
      tmpl.gdn_ba_folds.push_back(GdnInProjBaTmpl{
          static_cast<uint32_t>(gdn_idx_by_fold[fi]),
          *a_idx,
          *b_idx,
          *x_ref,
          *wa_ref,
          *sa_ref,
          *ba_ref,
          *wb_ref,
          *sb_ref,
          *bb_ref,
          f.plan.k,
          f.plan.hv});
    }
  }

  // 13. MoE weighted-sum folds.
  tmpl.moe_wsum_folds.reserve(state.moe_wsum_folds.size());
  for (const auto& f : state.moe_wsum_folds) {
    auto out_idx = find_tape_pos(f.out.id(), id_map);
    if (!out_idx || f.replay.empty()) {
      return std::nullopt;
    }
    auto mul_idx = find_tape_pos(f.replay[0].node.id(), id_map);
    if (!mul_idx) {
      return std::nullopt;
    }
    uint32_t scores_hint = *mul_idx;
    if (f.scores_parent_id != 0) {
      if (auto sp = find_tape_pos(f.scores_parent_id, id_map)) {
        scores_hint = *sp;
      }
    }
    auto exp_ref = find_node_ref(f.experts, *mul_idx, tape, id_map);
    auto sc_ref = find_node_ref(f.scores, scores_hint, tape, id_map);
    if (!exp_ref || !sc_ref) {
      return std::nullopt;
    }
    std::optional<NodeRef> add_ref;
    if (f.addend) {
      add_ref = find_node_ref(*f.addend, *out_idx, tape, id_map);
      if (!add_ref) {
        return std::nullopt;
      }
    }
    std::vector<uint32_t> replay_indices;
    replay_indices.reserve(f.replay.size());
    for (const auto& step : f.replay) {
      auto s_idx = find_tape_pos(step.node.id(), id_map);
      if (!s_idx) {
        return std::nullopt;
      }
      replay_indices.push_back(*s_idx);
    }
    tmpl.moe_wsum_folds.push_back(MoeWeightedSumTmpl{
        *out_idx,
        *exp_ref,
        *sc_ref,
        std::move(add_ref),
        f.n_rows,
        f.k_experts,
        f.d_dim,
        f.scores_f32,
        std::move(replay_indices)});
  }

  // 13. MoE softmax + top-K + renorm router folds.
  tmpl.moe_router_folds.reserve(state.moe_router_folds.size());
  for (const auto& f : state.moe_router_folds) {
    auto inds_idx = find_tape_pos(f.inds_out.id(), id_map);
    auto scores_idx = find_tape_pos(f.scores_out.id(), id_map);
    if (!inds_idx || !scores_idx || f.pre_replay.empty()) {
      return std::nullopt;
    }
    std::optional<NodeRef> logits_ref;
    std::optional<NodeRef> router_x_ref;
    std::optional<NodeRef> router_w_ref;
    uint32_t router_logits_idx = 0;
    if (f.fused_bf16w) {
      auto l_idx = find_tape_pos(f.logits.id(), id_map);
      auto xp_idx = find_tape_pos(f.router_x_parent_id, id_map);
      auto wp_idx = find_tape_pos(f.router_w_parent_id, id_map);
      if (!l_idx || !xp_idx || !wp_idx || !f.router_x || !f.router_w) {
        return std::nullopt;
      }
      router_logits_idx = *l_idx;
      logits_ref = NodeRef{*l_idx, NodeRef::kSelf};
      router_x_ref = find_node_ref(*f.router_x, *xp_idx, tape, id_map);
      router_w_ref = find_node_ref(*f.router_w, *wp_idx, tape, id_map);
      if (!router_x_ref || !router_w_ref) {
        return std::nullopt;
      }
    } else {
      auto sm_idx = find_tape_pos(f.pre_replay[0].node.id(), id_map);
      if (!sm_idx) {
        return std::nullopt;
      }
      logits_ref = find_node_ref(f.logits, *sm_idx, tape, id_map);
      if (!logits_ref) {
        return std::nullopt;
      }
    }
    std::vector<uint32_t> pre_indices;
    pre_indices.reserve(f.pre_replay.size());
    for (const auto& step : f.pre_replay) {
      auto s_idx = find_tape_pos(step.node.id(), id_map);
      if (!s_idx) {
        return std::nullopt;
      }
      pre_indices.push_back(*s_idx);
    }
    std::vector<uint32_t> post_indices;
    post_indices.reserve(f.post_skips.size());
    for (const auto& ps : f.post_skips) {
      auto p_idx = find_tape_pos(ps.id(), id_map);
      if (!p_idx) {
        return std::nullopt;
      }
      post_indices.push_back(*p_idx);
    }
    tmpl.moe_router_folds.push_back(MoeRouterTmpl{
        *logits_ref,
        *inds_idx,
        *scores_idx,
        f.n_rows,
        f.num_experts,
        f.top_k,
        f.renorm,
        f.f32_topk_softmax,
        f.desc_inds,
        std::move(pre_indices),
        std::move(post_indices),
        f.fused_bf16w,
        std::move(router_x_ref),
        std::move(router_w_ref),
        router_logits_idx,
        f.router_k_dim});
  }

  // 14. Approximate GELU / GeGLU folds.
  tmpl.geglu_folds.reserve(state.geglu_folds.size());
  for (const auto& f : state.geglu_folds) {
    auto out_idx = find_tape_pos(f.out.id(), id_map);
    if (!out_idx || f.replay.empty()) {
      return std::nullopt;
    }
    auto d_idx = find_tape_pos(f.replay[0].node.id(), id_map);
    if (!d_idx) {
      return std::nullopt;
    }
    auto gate_ref = find_node_ref(f.gate, *d_idx, tape, id_map);
    if (!gate_ref) {
      return std::nullopt;
    }
    std::optional<NodeRef> up_ref;
    if (f.up) {
      up_ref = find_node_ref(*f.up, *out_idx, tape, id_map);
      if (!up_ref) {
        return std::nullopt;
      }
    }
    std::vector<uint32_t> replay_indices;
    replay_indices.reserve(f.replay.size());
    for (const auto& step : f.replay) {
      auto s_idx = find_tape_pos(step.node.id(), id_map);
      if (!s_idx) {
        return std::nullopt;
      }
      replay_indices.push_back(*s_idx);
    }
    tmpl.geglu_folds.push_back(GegluTmpl{
        *out_idx,
        *gate_ref,
        std::move(up_ref),
        f.c_cubic,
        f.c_sqrt2pi,
        std::move(replay_indices)});
  }

  // 14. Unit-offset RMSNorm weight folds.
  tmpl.unit_weight_folds.reserve(state.unit_weight_folds.size());
  for (const auto& f : state.unit_weight_folds) {
    auto add_idx = find_tape_pos(f.add_node.id(), id_map);
    if (!add_idx) {
      return std::nullopt;
    }
    auto base_ref = find_node_ref(f.base_w, *add_idx, tape, id_map);
    if (!base_ref) {
      return std::nullopt;
    }
    tmpl.unit_weight_folds.push_back(UnitWeightTmpl{*add_idx, *base_ref});
  }

  // 13. GatherQMM SwiGLU folds.
  tmpl.gather_swiglu_folds.reserve(state.gather_swiglu_folds.size());
  for (const auto& f : state.gather_swiglu_folds) {
    auto out_idx = find_tape_pos(f.out.id(), id_map);
    if (!out_idx || f.replay.empty()) {
      return std::nullopt;
    }
    std::vector<uint32_t> replay_indices;
    replay_indices.reserve(f.replay.size());
    std::vector<uint32_t> gqmm_indices;
    for (const auto& step : f.replay) {
      auto s_idx = find_tape_pos(step.node.id(), id_map);
      if (!s_idx) {
        return std::nullopt;
      }
      replay_indices.push_back(*s_idx);
      if (is_op(&tape[*s_idx], f.rhs ? typeid(GatherQMM) : typeid(QuantizedMatmul))) {
        gqmm_indices.push_back(*s_idx);
      }
    }
    if (gqmm_indices.size() != 2) {
      return std::nullopt;
    }
    // Determine which GatherQMM is gate vs up by matching weights.
    uint32_t gate_idx = gqmm_indices[0];
    uint32_t up_idx = gqmm_indices[1];
    if (tape[gate_idx].inputs()[1].id() != f.gate_w.id()) {
      std::swap(gate_idx, up_idx);
    }
    auto x_ref = find_node_ref(f.x, gate_idx, tape, id_map);
    auto gw_ref = find_node_ref(f.gate_w, gate_idx, tape, id_map);
    auto gs_ref = find_node_ref(f.gate_s, gate_idx, tape, id_map);
    auto gb_ref = find_node_ref(f.gate_b, gate_idx, tape, id_map);
    auto uw_ref = find_node_ref(f.up_w, up_idx, tape, id_map);
    auto us_ref = find_node_ref(f.up_s, up_idx, tape, id_map);
    auto ub_ref = find_node_ref(f.up_b, up_idx, tape, id_map);
    if (!x_ref || !gw_ref || !gs_ref || !gb_ref || !uw_ref || !us_ref || !ub_ref) {
      return std::nullopt;
    }
    std::optional<NodeRef> rhs_ref;
    if (f.rhs) {
      rhs_ref = find_node_ref(*f.rhs, gate_idx, tape, id_map);
      if (!rhs_ref) {
        return std::nullopt;
      }
    }
    std::optional<NodeRef> lhs_ref;
    if (f.lhs) {
      lhs_ref = find_node_ref(*f.lhs, gate_idx, tape, id_map);
      if (!lhs_ref) {
        return std::nullopt;
      }
    }
    tmpl.gather_swiglu_folds.push_back(GatherQmmSwigluTmpl{
        *out_idx,
        *x_ref,
        *gw_ref,
        *gs_ref,
        *gb_ref,
        *uw_ref,
        *us_ref,
        *ub_ref,
        std::move(lhs_ref),
        std::move(rhs_ref),
        f.index_count,
        f.n_dim,
        f.k_dim,
        f.lhs_const_zero,
        std::move(replay_indices)});
  }

  // 15. Fused bf16-weight -> f32-logits router matmul folds.
  tmpl.router_bf16w_folds.reserve(state.router_bf16w_folds.size());
  for (const auto& f : state.router_bf16w_folds) {
    auto out_idx = find_tape_pos(f.out.id(), id_map);
    auto x_p_idx = find_tape_pos(f.x_parent_id, id_map);
    auto w_p_idx = find_tape_pos(f.w_parent_id, id_map);
    if (!out_idx || !x_p_idx || !w_p_idx || f.replay.empty()) {
      return std::nullopt;
    }
    auto x_ref = find_node_ref(f.x, *x_p_idx, tape, id_map);
    auto w_ref = find_node_ref(f.w, *w_p_idx, tape, id_map);
    if (!x_ref || !w_ref) {
      return std::nullopt;
    }
    std::vector<uint32_t> replay_indices;
    replay_indices.reserve(f.replay.size());
    for (const auto& step : f.replay) {
      auto s_idx = find_tape_pos(step.node.id(), id_map);
      if (!s_idx) {
        return std::nullopt;
      }
      replay_indices.push_back(*s_idx);
    }
    tmpl.router_bf16w_folds.push_back(Bf16RouterMatmulTmpl{
        *out_idx,
        *x_ref,
        *w_ref,
        f.m_rows,
        f.e_experts,
        f.k_dim,
        std::move(replay_indices)});
  }

  // 16. Fused FP GatherQMM + InklingSwigluInterleaved folds.
  tmpl.gather_fp_swiglu_folds.reserve(state.gather_fp_swiglu_folds.size());
  for (const auto& f : state.gather_fp_swiglu_folds) {
    auto g_idx = find_tape_pos(f.gather_node.id(), id_map);
    auto s_idx = find_tape_pos(f.swiglu_node.id(), id_map);
    if (!g_idx || !s_idx) {
      return std::nullopt;
    }
    tmpl.gather_fp_swiglu_folds.push_back(
        GatherFpSwigluTmpl{*g_idx, *s_idx, f.gate_cap, f.up_cap});
  }
  // 17. Fused FP GatherQMM + InklingMoeCombine folds.
  tmpl.gather_fp_combine_folds.reserve(state.gather_fp_combine_folds.size());
  for (const auto& f : state.gather_fp_combine_folds) {
    auto g_idx = find_tape_pos(f.gather_node.id(), id_map);
    auto c_idx = find_tape_pos(f.combine_node.id(), id_map);
    if (!g_idx || !c_idx) {
      return std::nullopt;
    }
    std::vector<uint32_t> view_indices;
    view_indices.reserve(f.extra_replay.size());
    for (const auto& step : f.extra_replay) {
      auto v_idx = find_tape_pos(step.node.id(), id_map);
      if (!v_idx) {
        return std::nullopt;
      }
      view_indices.push_back(*v_idx);
    }
    tmpl.gather_fp_combine_folds.push_back(
        GatherFpCombineTmpl{*g_idx, *c_idx, std::move(view_indices)});
  }
  // 19. NormApply folds.
  tmpl.norm_apply_folds.reserve(state.norm_apply_folds.size());
  for (const auto& f : state.norm_apply_folds) {
    auto c_idx = find_tape_pos(f.consumer_id, id_map);
    if (!c_idx) {
      return std::nullopt;
    }
    tmpl.norm_apply_folds.push_back(NormApplyTmpl{*c_idx, f.normed_in_tape});
  }
  // 18. InklingMoeCombine + InklingPostMlpConvRes folds.
  tmpl.moe_combine_convres_folds.reserve(
      state.moe_combine_convres_folds.size());
  for (const auto& f : state.moe_combine_convres_folds) {
    auto c_idx = find_tape_pos(f.combine_node.id(), id_map);
    auto v_idx = find_tape_pos(f.conv_node.id(), id_map);
    if (!c_idx || !v_idx) {
      return std::nullopt;
    }
    std::vector<uint32_t> gather_indices;
    gather_indices.reserve(f.gather_steps.size());
    for (const auto& step : f.gather_steps) {
      auto g_idx = find_tape_pos(step.node.id(), id_map);
      if (!g_idx) {
        return std::nullopt;
      }
      gather_indices.push_back(*g_idx);
    }
    tmpl.moe_combine_convres_folds.push_back(
        MoeCombineConvResTmpl{*c_idx, *v_idx, std::move(gather_indices)});
  }
  // 18b. QuantizedMatmul (o_proj) + InklingPostAttnConvNorm folds.
  tmpl.qmm_convres_folds.reserve(state.qmm_convres_folds.size());
  for (const auto& f : state.qmm_convres_folds) {
    auto q_idx = find_tape_pos(f.qmm_node.id(), id_map);
    auto v_idx = find_tape_pos(f.conv_node.id(), id_map);
    if (!q_idx || !v_idx) {
      return std::nullopt;
    }
    tmpl.qmm_convres_folds.push_back(QmmConvResTmpl{*q_idx, *v_idx});
  }
  // 18c. QuantizedMatmul (output projection) + HcInject folds.
  tmpl.qmm_hc_inject_folds.reserve(state.qmm_hc_inject_folds.size());
  for (const auto& f : state.qmm_hc_inject_folds) {
    auto q_idx = find_tape_pos(f.qmm_node.id(), id_map);
    auto i_idx = find_tape_pos(f.inject_node.id(), id_map);
    if (!q_idx || !i_idx) {
      return std::nullopt;
    }
    tmpl.qmm_hc_inject_folds.push_back(QmmHcInjectTmpl{*q_idx, *i_idx});
  }
  // 15. Fused grouped RMSNorm (weight=None) + Reshape + Multiply(weight) folds.
  tmpl.grouped_rms_folds.reserve(state.grouped_rms_folds.size());
  for (const auto& f : state.grouped_rms_folds) {
    auto out_idx = find_tape_pos(f.out.id(), id_map);
    auto x_p_idx = find_tape_pos(f.x_parent_id, id_map);
    auto wo_p_idx = find_tape_pos(f.w_one_parent_id, id_map);
    auto w_p_idx = find_tape_pos(f.w_parent_id, id_map);
    if (!out_idx || !x_p_idx || !wo_p_idx || !w_p_idx || f.replay.empty()) {
      return std::nullopt;
    }
    auto x_ref = find_node_ref(f.x, *x_p_idx, tape, id_map);
    auto wo_ref = find_node_ref(f.w_one, *wo_p_idx, tape, id_map);
    auto w_ref = find_node_ref(f.w, *w_p_idx, tape, id_map);
    if (!x_ref || !wo_ref || !w_ref) {
      return std::nullopt;
    }
    std::vector<uint32_t> replay_indices;
    replay_indices.reserve(f.replay.size());
    for (const auto& step : f.replay) {
      auto s_idx = find_tape_pos(step.node.id(), id_map);
      if (!s_idx) {
        return std::nullopt;
      }
      replay_indices.push_back(*s_idx);
    }
    tmpl.grouped_rms_folds.push_back(GroupedRmsNormTmpl{
        *out_idx,
        *x_ref,
        *wo_ref,
        *w_ref,
        f.num_groups,
        f.group_dim,
        f.total_rows,
        f.eps,
        std::move(replay_indices)});
  }
  // 16. Eager RMSNorm + sigmoid/silu gate folds.
  tmpl.norm_gated_folds.reserve(state.norm_gated_folds.size());
  for (const auto& f : state.norm_gated_folds) {
    auto out_idx = find_tape_pos(f.out.id(), id_map);
    auto norm_idx = find_tape_pos(f.norm_id, id_map);
    auto cg_idx = find_tape_pos(f.cast_gate_id, id_map);
    if (!out_idx || !norm_idx || !cg_idx || f.replay.empty()) {
      return std::nullopt;
    }
    auto x_ref = find_node_ref(f.x, *norm_idx, tape, id_map);
    auto w_ref = find_node_ref(f.w, *norm_idx, tape, id_map);
    auto gate_ref = find_node_ref(f.gate, *cg_idx, tape, id_map);
    if (!x_ref || !w_ref || !gate_ref) {
      return std::nullopt;
    }
    std::vector<std::pair<uint32_t, size_t>> replay_indices;
    replay_indices.reserve(f.replay.size());
    for (const auto& step : f.replay) {
      auto s_idx = find_tape_pos(step.node.id(), id_map);
      if (!s_idx) {
        return std::nullopt;
      }
      replay_indices.emplace_back(*s_idx, step.expected_uses);
    }
    tmpl.norm_gated_folds.push_back(NormGatedTmpl{
        *out_idx,
        *x_ref,
        *w_ref,
        *gate_ref,
        f.eps,
        f.sigmoid_only,
        std::move(replay_indices)});
  }


  // 17. Fused GatherQMM(Q4, gs=64) + weighted expert sum folds.
  tmpl.gather_wsum_folds.reserve(state.gather_wsum_folds.size());
  for (const auto& f : state.gather_wsum_folds) {
    auto out_idx = find_tape_pos(f.out.id(), id_map);
    auto g_idx = find_tape_pos(f.gather_id, id_map);
    auto sp_idx = find_tape_pos(f.scores_parent_id, id_map);
    if (!out_idx || !g_idx || !sp_idx || f.replay.empty()) {
      return std::nullopt;
    }
    auto x_ref = find_node_ref(f.x, *g_idx, tape, id_map);
    auto w_ref = find_node_ref(f.w, *g_idx, tape, id_map);
    auto s_ref = find_node_ref(f.s, *g_idx, tape, id_map);
    auto b_ref = find_node_ref(f.b, *g_idx, tape, id_map);
    auto rhs_ref = find_node_ref(f.rhs, *g_idx, tape, id_map);
    auto sc_ref = find_node_ref(f.scores, *sp_idx, tape, id_map);
    if (!x_ref || !w_ref || !s_ref || !b_ref || !rhs_ref || !sc_ref) {
      return std::nullopt;
    }
    std::optional<NodeRef> lhs_ref;
    if (f.lhs) {
      lhs_ref = find_node_ref(*f.lhs, *g_idx, tape, id_map);
      if (!lhs_ref) {
        return std::nullopt;
      }
    }
    std::optional<NodeRef> se_ref;
    std::optional<NodeRef> sg_ref;
    if (f.has_shared_residual) {
      auto shr_idx = find_tape_pos(f.shared_node_id, id_map);
      if (!shr_idx || !f.shared_expert || !f.shared_gate) {
        return std::nullopt;
      }
      se_ref = find_node_ref(*f.shared_expert, *shr_idx, tape, id_map);
      sg_ref = find_node_ref(*f.shared_gate, *shr_idx, tape, id_map);
      if (!se_ref || !sg_ref) {
        return std::nullopt;
      }
    }
    std::optional<NodeRef> hyper_ref;
    std::optional<NodeRef> inject_ref;
    if (f.has_hc_inject) {
      auto hc_idx = find_tape_pos(f.hc_node_id, id_map);
      if (!hc_idx || !f.hyper || !f.inject) {
        return std::nullopt;
      }
      hyper_ref = find_node_ref(*f.hyper, *hc_idx, tape, id_map);
      inject_ref = find_node_ref(*f.inject, *hc_idx, tape, id_map);
      if (!hyper_ref || !inject_ref) {
        return std::nullopt;
      }
    }
    std::vector<uint32_t> replay_indices;
    replay_indices.reserve(f.replay.size());
    for (const auto& step : f.replay) {
      auto s_idx = find_tape_pos(step.node.id(), id_map);
      if (!s_idx) {
        return std::nullopt;
      }
      replay_indices.push_back(*s_idx);
    }
    tmpl.gather_wsum_folds.push_back(GatherQmmWsumTmpl{
        *out_idx,
        *x_ref,
        *w_ref,
        *s_ref,
        *b_ref,
        std::move(lhs_ref),
        *rhs_ref,
        *sc_ref,
        f.m_tokens,
        f.top_k,
        f.n_dim,
        f.k_dim,
        f.w_is_f32,
        f.prod_round_bf16,
        f.lhs_ident,
        f.lhs_zero,
        f.is_f16,
        std::move(se_ref),
        std::move(sg_ref),
        std::move(hyper_ref),
        std::move(inject_ref),
        f.hc_streams,
        f.has_shared_residual,
        f.has_hc_inject,
        std::move(replay_indices)});
  }
  // 15. Eager GDN conv + delta + gated-RMSNorm decode folds.
  tmpl.gdn_conv_folds.reserve(state.gdn_conv_folds.size());
  for (const auto& f : state.gdn_conv_folds) {
    auto y_idx = find_tape_pos(f.y_out.id(), id_map);
    auto concat_idx = find_tape_pos(f.concat_id, id_map);
    auto conv_idx = find_tape_pos(f.conv_id, id_map);
    auto gdn_idx = find_tape_pos(f.gdn_id, id_map);
    auto norm_idx = find_tape_pos(f.norm_id, id_map);
    auto gate_owner_idx = find_tape_pos(f.gate_owner_id, id_map);
    if (!y_idx || !concat_idx || !conv_idx || !gdn_idx || !norm_idx ||
        !gate_owner_idx) {
      return std::nullopt;
    }
    int32_t cso_idx = -1;
    if (f.conv_state_out) {
      auto ci = find_tape_pos(f.conv_state_out->id(), id_map);
      if (!ci) {
        return std::nullopt;
      }
      cso_idx = static_cast<int32_t>(*ci);
    }
    auto r_cs = find_node_ref(f.conv_state, *concat_idx, tape, id_map);
    auto r_qkv = find_node_ref(f.mixed_qkv, *concat_idx, tape, id_map);
    auto r_cw = find_node_ref(f.conv_w, *conv_idx, tape, id_map);
    auto r_a = find_node_ref(f.a_in, *gdn_idx, tape, id_map);
    auto r_b = find_node_ref(f.b_in, *gdn_idx, tape, id_map);
    auto r_alog = find_node_ref(f.A_log, *gdn_idx, tape, id_map);
    auto r_dt = find_node_ref(f.dt_bias, *gdn_idx, tape, id_map);
    auto r_h0 = find_node_ref(f.h0, *gdn_idx, tape, id_map);
    auto r_ng = find_node_ref(f.norm_gate, *gate_owner_idx, tape, id_map);
    auto r_nw = find_node_ref(f.norm_w, *norm_idx, tape, id_map);
    if (!r_cs || !r_qkv || !r_cw || !r_a || !r_b || !r_alog || !r_dt ||
        !r_h0 || !r_ng || !r_nw) {
      return std::nullopt;
    }
    std::vector<uint32_t> pre_indices;
    pre_indices.reserve(f.pre_replay.size());
    for (const auto& step : f.pre_replay) {
      auto si = find_tape_pos(step.node.id(), id_map);
      if (!si) {
        return std::nullopt;
      }
      pre_indices.push_back(*si);
    }
    std::vector<uint32_t> post_indices;
    post_indices.reserve(f.post_skips.size());
    for (const auto& ps : f.post_skips) {
      auto pi = find_tape_pos(ps.id(), id_map);
      if (!pi) {
        return std::nullopt;
      }
      post_indices.push_back(*pi);
    }
    tmpl.gdn_conv_folds.push_back(GdnEagerConvTmpl{
        *y_idx,
        *gdn_idx,
        cso_idx,
        *r_cs,
        *r_qkv,
        *r_cw,
        *r_a,
        *r_b,
        *r_alog,
        *r_dt,
        *r_h0,
        *r_ng,
        *r_nw,
        f.hk,
        f.hv,
        f.key_dim,
        f.conv_dim,
        f.qk_eps,
        f.qk_scale_q,
        f.qk_scale_k,
        f.norm_eps,
        f.sigmoid_gate,
        f.a_log_f32,
        std::move(pre_indices),
        std::move(post_indices)});
  }


  return tmpl;
}

bool instantiate_fold_plan(
    const FoldPlanTemplate& tmpl,
    const std::deque<array>& tape,
    EagerFusionState& state) {
  // 1. Quantized GEMV groups.
  state.gemv_groups.reserve(tmpl.gemv_groups.size());
  for (size_t gi = 0; gi < tmpl.gemv_groups.size(); ++gi) {
    const auto& gt = tmpl.gemv_groups[gi];
    GemvGroup group;
    group.members.reserve(gt.members.size());
    for (const auto& mt : gt.members) {
      const array& node = tape[mt.node_idx];
      GemvFusionMember member{node, std::nullopt, std::nullopt};
      state.gemv_roles.put_if_absent(node.id(), gi);
      if (mt.epilogue_idx >= 0) {
        const array& ep = tape[mt.epilogue_idx];
        member.epilogue = ep;
        state.gemv_roles.put_if_absent(ep.id(), gi);
        if (mt.addend) {
          member.addend = mt.addend->resolve(tape);
        }
      }
      group.members.push_back(std::move(member));
    }
    if (gt.swiglu_out_idx >= 0) {
      if (gt.geglu) {
        if (gt.members.size() != 2 ||
            !rope_norm_fold_node_private(tape[gt.members[0].node_idx], 4) ||
            !rope_norm_fold_node_private(tape[gt.members[1].node_idx], 2)) {
          return false;
        }
        for (uint32_t ri : gt.swiglu_role_indices) {
          if (static_cast<int32_t>(ri) != gt.swiglu_out_idx &&
              !rope_norm_fold_node_private(tape[ri], 1)) {
            return false;
          }
        }
      }
      group.swiglu_out = tape[gt.swiglu_out_idx];
      group.geglu = gt.geglu;
      for (uint32_t ri : gt.swiglu_role_indices) {
        state.gemv_roles.put_if_absent(tape[ri].id(), gi);
      }
    }
    if (gt.outgate) {
      const array& x = tape[gt.outgate->x_idx];
      const array& sig = tape[gt.outgate->sigmoid_idx];
      group.outgate = OutgatePlan{
          gt.outgate->gate.resolve(tape),
          gt.outgate->out.resolve(tape),
          x,
          sig.id()};
    }
    if (gt.res_norm) {
      const array& norm = tape[gt.res_norm->norm_idx];
      group.res_norm = ResNormPlan{
          norm,
          gt.res_norm->weight.resolve(tape),
          gt.res_norm->eps,
          gt.res_norm->dead_qmm_out};
      state.res_norm_skip_roles.put_if_absent(norm.id(), gi);
    }
    if (gt.rope_epi) {
      auto build_side = [&](const RopeEpiSideTmpl& st) {
        std::vector<array> vchain;
        vchain.reserve(st.view_chain_indices.size());
        for (uint32_t vi : st.view_chain_indices) {
          vchain.push_back(tape[vi]);
        }
        return RopeEpiSide{
            tape[st.rope_idx],
            st.member_index,
            std::move(vchain),
            st.view_shape,
            st.view_strides,
            st.view_offset,
            std::nullopt,
            st.pair_index};
      };
      group.rope_epi = RopeEpiPlan{
          build_side(gt.rope_epi->q),
          build_side(gt.rope_epi->k),
          gt.rope_epi->dims,
          gt.rope_epi->traditional,
          gt.rope_epi->base,
          gt.rope_epi->scale,
          gt.rope_epi->norm_eps};
    }
    state.gemv_groups.push_back(std::move(group));
  }

  // 2. Dense GEMV groups.
  state.dense_gemv_groups.reserve(tmpl.dense_gemv_groups.size());
  for (size_t gi = 0; gi < tmpl.dense_gemv_groups.size(); ++gi) {
    const auto& dgt = tmpl.dense_gemv_groups[gi];
    DenseGemvGroup group;
    group.input = dgt.input.resolve(tape);
    group.nodes.reserve(dgt.node_indices.size());
    for (uint32_t ni : dgt.node_indices) {
      const array& nd = tape[ni];
      group.nodes.push_back(nd);
      state.dense_gemv_roles.put_if_absent(nd.id(), gi);
    }
    state.dense_gemv_groups.push_back(std::move(group));
  }

  // 3. SliceUpdate pairs: revalidate runtime state match and recompute fresh
  // KV direct-write window offsets and buffer donation flags for this token.
  state.slice_update_pairs.reserve(tmpl.slice_update_pairs.size());
  for (size_t pi = 0; pi < tmpl.slice_update_pairs.size(); ++pi) {
    const auto& pt = tmpl.slice_update_pairs[pi];
    const array& first = tape[pt.first_idx];
    const array& second = tape[pt.second_idx];
    const auto& st0 = static_cast<const SliceUpdate&>(first.primitive()).state();
    const auto& st1 =
        static_cast<const SliceUpdate&>(second.primitive()).state();
    if (st0 != st1 || std::get<0>(st0) != SliceUpdate::None) {
      return false;
    }
    state.slice_update_roles.put_if_absent(first.id(), pi);
    state.slice_update_roles.put_if_absent(second.id(), pi);
    state.slice_update_pairs.emplace_back(first, second);
    if (pt.direct) {
      auto& pair = state.slice_update_pairs.back();
      // DirectKind::none encodes keys-only producer-direct (batched
      // decode): only the rope side's window is rebuilt; the values
      // member evals on the ordinary path.
      const bool keys_only = pt.sum_kind == DirectKind::none;
      const array& keys_member = pt.rope_side == 0 ? first : second;
      const array& vals_member = pt.rope_side == 0 ? second : first;
      auto keys_geom = direct_window_geometry(keys_member);
      if (!keys_geom) {
        return false;
      }
      const array& k_upd = keys_member.inputs()[1];
      uint32_t matrix_stride = 0;
      if (k_upd.ndim() == 4) {
        uint64_t heads = static_cast<uint64_t>(k_upd.shape(1));
        if (heads == 0 ||
            static_cast<uint64_t>(keys_geom->strides[0]) !=
                heads * static_cast<uint64_t>(keys_geom->strides[1])) {
          return false;
        }
        matrix_stride = keys_geom->strides[1];
      } else {
        matrix_stride = keys_geom->strides[0];
      }
      // Query donation BEFORE copying base handles into KvDirectWindow.
      const bool keys_in_place = kv_window_in_place(keys_member);
      KvDirectWindow keys_win{
          keys_member,
          keys_member.inputs()[0],
          keys_geom->offset,
          {matrix_stride, keys_geom->strides[k_upd.ndim() - 2], 1, 0},
          keys_geom->ndim,
          /*row_gap=*/0,
          /*head_dim=*/0,
          keys_in_place};
      if (!keys_only) {
        auto vals_geom = direct_window_geometry(vals_member);
        if (!vals_geom) {
          return false;
        }
        const array& v_upd = vals_member.inputs()[1];
        if (v_upd.ndim() != 4 || v_upd.shape(3) <= 0) {
          return false;
        }
        const uint32_t head_dim = static_cast<uint32_t>(v_upd.shape(3));
        const bool vals_in_place = kv_window_in_place(vals_member);
        KvDirectWindow vals_win{
            vals_member,
            vals_member.inputs()[0],
            vals_geom->offset,
            {vals_geom->strides[0],
             vals_geom->strides[1],
             vals_geom->strides[2],
             vals_geom->strides[3]},
            vals_geom->ndim,
            /*row_gap=*/vals_geom->strides[1],
            /*head_dim=*/head_dim,
            vals_in_place};
        if (pt.sum_kind == DirectKind::dense_values) {
          auto& windows =
              state.dense_gemv_groups[pt.sum_group_index].sum_windows;
          if (windows.size() <
              state.dense_gemv_groups[pt.sum_group_index].nodes.size()) {
            windows.resize(
                state.dense_gemv_groups[pt.sum_group_index].nodes.size());
          }
          windows[pt.sum_member_index] = vals_win;
        } else {
          state.gemv_groups[pt.sum_group_index]
              .members[pt.sum_member_index]
              .sum_window = vals_win;
        }
        pair.windows[1] = std::move(vals_win);
      }
      pair.windows[0] = std::move(keys_win);
      state.rope_redirect_roles.put_if_absent(tape[pt.rope_idx].id(), pi);
      for (uint32_t vi : pt.sum_view_chain_indices) {
        state.reshape_redirect_roles.put_if_absent(tape[vi].id(), pi);
      }
      pair.direct = true;
    }
  }
  plan_qkvr_kv_pairs(state);

  // Attach freshly computed keys windows to any RopeEpiPlan.
  for (auto& group : state.gemv_groups) {
    if (group.rope_epi) {
      const auto& pair = state.slice_update_pairs[group.rope_epi->k.pair_index];
      if (!pair.direct || !pair.windows[0]) {
        return false;
      }
      group.rope_epi->k.window = pair.windows[0];
    }
  }

  // 4. Roles (SwiGLU chain roles + Outgate/RopeEpi skip roles).
  for (const auto& rt : tmpl.roles) {
    // A lazy-interior role skipped materializing this member because the
    // scan proved it tape-private. The plan key does not see descriptor
    // use counts, so a replayed tape may hold a member that has since
    // gained an outside reference - recheck, else the outside reader
    // gets a buffer-less array. Interior members always have exactly
    // one tape consumer (the next chain step).
    if (rt.lazy_interior &&
        !rope_norm_fold_node_private(tape[rt.node_idx], 1)) {
      return false;
    }
    const std::uintptr_t group_val =
        (rt.step == EagerStep::skip || is_elem_chain_step(rt.step))
        ? static_cast<std::uintptr_t>(rt.group_ref)
        : tape[rt.group_ref].id();
    if (is_elem_chain_step(rt.step)) {
      while (state.elem_chains.size() <= rt.group_ref) {
        state.elem_chains.emplace_back(true, false);
      }
      // Head/mid members fold without materializing; if the replayed
      // tape grew an outside desc reference on one, that reader gets a
      // buffer-less array. Recheck the plan-time tape-privacy bound and
      // fall back to a fresh plan on drift (the lazy_interior recheck
      // above covers the same gap for the swiglu-family roles).
      if (rt.step != EagerStep::elem_tail &&
          tape[rt.node_idx].desc_use_count() !=
              static_cast<long>(2 + tape[rt.node_idx].siblings().size())) {
        return false;
      }
    }
    state.roles.emplace(
        tape[rt.node_idx].id(),
        EagerRole{group_val, rt.step, rt.lazy_interior});
  }

  // 5. SDPA out-gate folds.
  state.sdpa_outgate_folds.reserve(tmpl.sdpa_outgate_folds.size());
  for (size_t fi = 0; fi < tmpl.sdpa_outgate_folds.size(); ++fi) {
    const auto& ft = tmpl.sdpa_outgate_folds[fi];
    state.sdpa_outgate_folds.push_back(SdpaOutgateFold{
        SdpaOutgatePlan{
            tape[ft.tail_idx], ft.gate_src.resolve(tape), ft.tail_token_major},
        false});
    state.sdpa_outgate_plans.emplace(tape[ft.sdpa_idx].id(), fi);
    for (uint32_t si : ft.skip_indices) {
      state.sdpa_outgate_skip_roles.emplace(tape[si].id(), fi);
    }
  }

  for (const auto& ft : tmpl.inkling_mg_batch_folds) {
    const size_t fi = state.inkling_mg_batch_folds.size();
    InklingMgBatchPlan mg_plan{
        {tape[ft.pre_idx[0]], tape[ft.pre_idx[1]], tape[ft.pre_idx[2]]},
        {tape[ft.post_idx[0]],
         tape[ft.post_idx[1]],
         tape[ft.post_idx[2]]}};
    for (int ch = 0; ch < 3; ++ch) {
      const array& pre = tape[ft.pre_idx[ch]];
      const array& post = tape[ft.post_idx[ch]];
      mg_plan.pre_in[ch] = {
          pre.inputs()[0], pre.inputs()[1], pre.inputs()[2]};
      mg_plan.post_in[ch] = {
          post.inputs()[0],
          post.inputs()[1],
          post.inputs()[2],
          post.inputs()[3],
          post.inputs()[4]};
      mg_plan.pre_prim[ch] = pre.primitive_ptr();
      mg_plan.post_prim[ch] = post.primitive_ptr();
    }
    // Each channel carries its own eps; the plan applies one value to
    // all three, so a cached template is only valid when every
    // channel agrees with the serialized value.
    bool eps_ok = true;
    for (int ch = 0; ch < 3 && eps_ok; ++ch) {
      eps_ok =
          is_op(&tape[ft.pre_idx[ch]],
                typeid(fast::InklingMessageGatePreDown)) &&
          static_cast<const fast::InklingMessageGatePreDown&>(
              tape[ft.pre_idx[ch]].primitive())
                  .eps() == ft.eps;
    }
    if (!eps_ok) {
      continue;
    }
    mg_plan.eps = ft.eps;
    state.inkling_mg_batch_folds.push_back(InklingMgBatchFold{
        std::move(mg_plan), InklingMgBatchFold::State::pending});
    for (int ch = 0; ch < 3; ++ch) {
      state.inkling_mg_batch_roles.emplace(tape[ft.pre_idx[ch]].id(), fi);
      state.inkling_mg_batch_roles.emplace(tape[ft.post_idx[ch]].id(), fi);
    }
  }

  // 6. SDPA out-transpose folds.
  state.sdpa_transpose_folds.reserve(tmpl.sdpa_transpose_folds.size());
  for (size_t fi = 0; fi < tmpl.sdpa_transpose_folds.size(); ++fi) {
    const auto& ft = tmpl.sdpa_transpose_folds[fi];
    SdpaTransposeFold fold{tape[ft.reshape_idx], {}, false};
    fold.chain.reserve(ft.chain_indices.size());
    for (uint32_t ci : ft.chain_indices) {
      fold.chain.push_back(tape[ci]);
      state.sdpa_transpose_skip_roles.emplace(tape[ci].id(), fi);
    }
    state.sdpa_transpose_plans.emplace(tape[ft.sdpa_idx].id(), fi);
    state.sdpa_transpose_skip_roles.emplace(tape[ft.reshape_idx].id(), fi);
    state.sdpa_transpose_folds.push_back(std::move(fold));
  }

  // 7. Add -> RMSNorm pairs.
  state.add_norm_pairs.reserve(tmpl.add_norm_pairs.size());
  for (size_t pi = 0; pi < tmpl.add_norm_pairs.size(); ++pi) {
    const auto& pt = tmpl.add_norm_pairs[pi];
    const array& add = tape[pt.add_idx];
    const array& norm = tape[pt.norm_idx];
    state.add_norm_roles.put_if_absent(add.id(), pi);
    state.add_norm_roles.put_if_absent(norm.id(), pi);
    state.add_norm_pairs.push_back(AddNormPair{{add, norm}});
  }

  // 7b replay. RMSNorm + RMSNorm pairs.
  state.norm_norm_pairs.reserve(tmpl.norm_norm_pairs.size());
  for (size_t pi = 0; pi < tmpl.norm_norm_pairs.size(); ++pi) {
    const auto& pt = tmpl.norm_norm_pairs[pi];
    const array& first = tape[pt.first_idx];
    const array& second = tape[pt.second_idx];
    state.norm_norm_roles.put_if_absent(first.id(), pi);
    state.norm_norm_roles.put_if_absent(second.id(), pi);
    state.norm_norm_pairs.push_back(NormNormPair{{first, second}});
  }

  // 7c replay. AsType(bf16 -> f32) -> RMSNorm pairs: the fold's
  // single-consumer claim is re-checked at fire time too, but replay
  // refuses the whole template when a cast grew a second reader.
  state.cast_norm_pairs.reserve(tmpl.cast_norm_pairs.size());
  for (size_t pi = 0; pi < tmpl.cast_norm_pairs.size(); ++pi) {
    const auto& pt = tmpl.cast_norm_pairs[pi];
    const array& cast = tape[pt.cast_idx];
    const array& norm = tape[pt.norm_idx];
    if (!rope_norm_fold_node_private(cast, 1)) {
      return false;
    }
    state.cast_norm_roles.put_if_absent(cast.id(), pi);
    state.cast_norm_roles.put_if_absent(norm.id(), pi);
    state.cast_norm_pairs.push_back(CastNormPair{{cast, norm}});
  }

  // 7d replay. RMSNorm -> residual Add (-> RMSNorm) folds: refuse the whole
  // template when the first norm grew a second reader.
  state.norm_adds.reserve(tmpl.norm_adds.size());
  for (size_t fi = 0; fi < tmpl.norm_adds.size(); ++fi) {
    const auto& ft = tmpl.norm_adds[fi];
    const array& pre = tape[ft.pre_idx];
    const array& add = tape[ft.add_idx];
    if (!rope_norm_fold_node_private(pre, 1)) {
      return false;
    }
    NormAddFold fold{pre, add, std::nullopt};
    state.norm_add_roles.put_if_absent(pre.id(), fi);
    state.norm_add_roles.put_if_absent(add.id(), fi);
    if (ft.norm_idx) {
      fold.norm = tape[*ft.norm_idx];
      state.norm_add_roles.put_if_absent(fold.norm->id(), fi);
    }
    state.norm_adds.push_back(std::move(fold));
  }

  // 8. RMSNorm -> RoPE folds (revalidate view contiguity/offset).
  state.rope_norms.reserve(tmpl.rope_norms.size());
  for (size_t fi = 0; fi < tmpl.rope_norms.size(); ++fi) {
    const auto& ft = tmpl.rope_norms[fi];
    const array& n = tape[ft.norm_idx];
    const array& rope = tape[ft.rope_idx];
    const array& x = ft.x.resolve(tape);
    const array& w = ft.w.resolve(tape);
    if (!rope_norm_fold_node_private(n, 1) ||
        (ft.view_idx >= 0 &&
         !rope_norm_fold_node_private(tape[ft.view_idx], 1))) {
      return false;
    }
    std::optional<array> view_opt;
    std::shared_ptr<Primitive> view_prim;
    if (ft.view_idx >= 0) {
      const array& view = tape[ft.view_idx];
      if (!x.flags().row_contiguous ||
          (view.itemsize() != 0 && view.offset() % view.itemsize() != 0) ||
          view.shape(-1) != x.shape(-1)) {
        return false;
      }
      view_opt = view;
      view_prim = view.primitive_ptr();
      state.rope_norm_skip_roles.put_if_absent(view.id(), fi);
    }
    state.rope_norm_skip_roles.put_if_absent(n.id(), fi);
    state.rope_norm_roles.put_if_absent(rope.id(), fi);
    state.rope_norms.push_back(RopeNormFold{
        n,
        rope,
        std::move(view_opt),
        x,
        w,
        n.primitive_ptr(),
        std::move(view_prim),
        ft.eps});
  }

  // 9. SDPA online-rope plans (revalidate shared Q/K RoPE offsets).
  state.sdpa_online_rope_plans.reserve(tmpl.sdpa_online_rope_plans.size());
  for (size_t pi = 0; pi < tmpl.sdpa_online_rope_plans.size(); ++pi) {
    const auto& pt = tmpl.sdpa_online_rope_plans[pi];
    const array& q_rope = tape[pt.q_rope_idx];
    const array& k_rope = tape[pt.k_rope_idx];
    const array& sdpa = tape[pt.sdpa_idx];
    if (!pt.q_fold_only &&
        !rope_offset_shared(q_rope.inputs()[1], k_rope.inputs()[1])) {
      return false;
    }
    if (!pt.q_fold_only) {
      const auto& pair = state.slice_update_pairs[pt.pair_index];
      // windows[1] empty is the keys-only batched-decode mode.
      if (!pair.direct || !pair.windows[0] ||
          (!pair.windows[1] && sdpa.shape(0) <= 1)) {
        return false;
      }
    }
    std::optional<array> q_weight;
    std::optional<array> k_weight;
    if (pt.q_weight) {
      q_weight = pt.q_weight->resolve(tape);
    }
    if (pt.k_weight) {
      k_weight = pt.k_weight->resolve(tape);
    }
    std::optional<array> q_view;
    std::optional<array> k_view;
    std::shared_ptr<Primitive> q_view_prim;
    std::shared_ptr<Primitive> k_view_prim;
    if (pt.q_view_idx >= 0) {
      q_view = tape[pt.q_view_idx];
      q_view_prim = tape[pt.q_view_idx].primitive_ptr();
    }
    if (pt.k_view_idx >= 0) {
      k_view = tape[pt.k_view_idx];
      k_view_prim = tape[pt.k_view_idx].primitive_ptr();
    }
    state.sdpa_online_rope_plans.push_back(SdpaOnlineRopePlan{
        q_rope,
        k_rope,
        sdpa,
        pt.q_raw.resolve(tape),
        pt.k_raw.resolve(tape),
        pt.offset.resolve(tape),
        std::move(q_weight),
        std::move(k_weight),
        std::move(q_view),
        std::move(k_view),
        std::move(q_view_prim),
        std::move(k_view_prim),
        q_rope.primitive_ptr(),
        k_rope.primitive_ptr(),
        q_rope.inputs(),
        k_rope.inputs(),
        pt.q_norm_fold,
        pt.k_norm_fold,
        pt.pair_index,
        pt.has_norm,
        pt.eps,
        pt.base,
        pt.scale,
        pt.dims,
        SdpaOnlineRopeCtx{},
        false,
        false,
        pt.q_fold_only,
        SdpaOnlineRopePlan::State::pending});
    state.sdpa_online_rope_skip_roles.emplace(q_rope.id(), pi);
    if (!pt.q_fold_only) {
      state.sdpa_online_rope_skip_roles.emplace(k_rope.id(), pi);
      const auto& pair = state.slice_update_pairs[pt.pair_index];
      state.sdpa_online_rope_su_roles.emplace(pair.nodes[0].id(), pi);
      state.sdpa_online_rope_su_roles.emplace(pair.nodes[1].id(), pi);
    }
    state.sdpa_online_rope_roles.emplace(sdpa.id(), pi);
  }

  // 10. RoPE pairs (revalidate shared scalar offsets).
  state.rope_pairs.reserve(tmpl.rope_pairs.size());
  for (size_t pi = 0; pi < tmpl.rope_pairs.size(); ++pi) {
    const auto& pt = tmpl.rope_pairs[pi];
    const array& first = tape[pt.first_idx];
    const array& second = tape[pt.second_idx];
    if (!rope_offset_shared(first.inputs()[1], second.inputs()[1])) {
      return false;
    }
    state.rope_pair_roles.put_if_absent(first.id(), pi);
    state.rope_pair_roles.put_if_absent(second.id(), pi);
    RopePair pair{{first, second}};
    pair.norm_folds = pt.norm_folds;
    state.rope_pairs.push_back(std::move(pair));
  }

  // 11. Quantized-embedding prologue folds.
  state.prologue_folds.reserve(tmpl.prologue_folds.size());
  for (size_t fi = 0; fi < tmpl.prologue_folds.size(); ++fi) {
    const auto& pt = tmpl.prologue_folds[fi];
    const array& quant = tape[pt.quant_idx];
    std::vector<PrologueFold::ReplayStep> replay;
    replay.reserve(pt.replay_indices.size());
    for (uint32_t ri : pt.replay_indices) {
      const array& step_node = tape[ri];
      replay.push_back(PrologueFold::ReplayStep{
          step_node, step_node.primitive_ptr(), step_node.inputs()});
      state.prologue_skip_roles.put_if_absent(step_node.id(), fi);
    }
    state.prologue_fold_roles.put_if_absent(quant.id(), fi);
    std::optional<array> norm_out;
    std::optional<array> norm_weight;
    if (pt.norm_out_idx >= 0 && pt.norm_weight) {
      const array& no = tape[pt.norm_out_idx];
      norm_out = no;
      norm_weight = pt.norm_weight->resolve(tape);
      state.prologue_norm_skip_roles.put_if_absent(no.id(), fi);
    }
    state.prologue_folds.push_back(PrologueFold{
        quant,
        pt.ids.resolve(tape),
        pt.w.resolve(tape),
        pt.scales.resolve(tape),
        pt.biases.resolve(tape),
        std::move(replay),
        pt.bits,
        pt.group_size,
        pt.words_per_row,
        pt.groups_per_row,
        pt.nrows,
        std::move(norm_out),
        std::move(norm_weight),
        pt.norm_eps,
        false,
        PrologueFold::State::pending});
  }

  // 12. GDN in_proj_a/b prologue folds.
  state.gdn_ba_folds.reserve(tmpl.gdn_ba_folds.size());
  for (size_t fi = 0; fi < tmpl.gdn_ba_folds.size(); ++fi) {
    const auto& ft = tmpl.gdn_ba_folds[fi];
    const array& gdn = tape[ft.gdn_idx];
    const array& a_node = tape[ft.a_idx];
    const array& b_node = tape[ft.b_idx];
    state.gdn_ba_skip_roles.put_if_absent(a_node.id(), fi);
    state.gdn_ba_skip_roles.put_if_absent(b_node.id(), fi);
    state.gdn_ba_roles.put_if_absent(gdn.id(), fi);
    for (const auto& sib : gdn.siblings()) {
      state.gdn_ba_roles.put_if_absent(sib.id(), fi);
    }
    state.gdn_ba_folds.push_back(GdnInProjBaFold{
        GdnInProjBaPlan{
            ft.x.resolve(tape),
            ft.w_a.resolve(tape),
            ft.s_a.resolve(tape),
            ft.b_a.resolve(tape),
            ft.w_b.resolve(tape),
            ft.s_b.resolve(tape),
            ft.b_b.resolve(tape),
            ft.k,
            ft.hv},
        a_node,
        a_node.primitive_ptr(),
        a_node.inputs(),
        b_node,
        b_node.primitive_ptr(),
        b_node.inputs(),
        GdnInProjBaFold::State::pending});
  }

  // 13. MoE weighted-sum folds.
  state.moe_wsum_folds.reserve(tmpl.moe_wsum_folds.size());
  for (size_t fi = 0; fi < tmpl.moe_wsum_folds.size(); ++fi) {
    const auto& mt = tmpl.moe_wsum_folds[fi];
    const array& out_node = tape[mt.out_idx];
    std::vector<MoeWeightedSumFold::ReplayStep> replay;
    replay.reserve(mt.replay_indices.size());
    for (uint32_t ri : mt.replay_indices) {
      const array& step_node = tape[ri];
      if (!rope_norm_fold_node_private(step_node, 1)) {
        return false;
      }
      replay.push_back(MoeWeightedSumFold::ReplayStep{
          step_node, step_node.primitive_ptr(), step_node.inputs()});
      state.moe_wsum_skip_roles.put_if_absent(step_node.id(), fi);
    }
    state.moe_wsum_roles.put_if_absent(out_node.id(), fi);
    std::optional<array> addend;
    if (mt.addend) {
      addend = mt.addend->resolve(tape);
    }
    state.moe_wsum_folds.push_back(MoeWeightedSumFold{
        out_node,
        mt.experts.resolve(tape),
        mt.scores.resolve(tape),
        std::move(addend),
        0,
        mt.n_rows,
        mt.k_experts,
        mt.d_dim,
        mt.scores_f32,
        std::move(replay),
        MoeWeightedSumFold::State::pending});
  }

  // 13. MoE softmax + top-K + renorm router folds.
  state.moe_router_folds.reserve(tmpl.moe_router_folds.size());
  for (size_t fi = 0; fi < tmpl.moe_router_folds.size(); ++fi) {
    const auto& rt = tmpl.moe_router_folds[fi];
    const array& inds_node = tape[rt.inds_idx];
    const array& scores_node = tape[rt.scores_idx];
    std::vector<MoeRouterFold::ReplayStep> pre_replay;
    pre_replay.reserve(rt.pre_replay_indices.size());
    for (uint32_t ri : rt.pre_replay_indices) {
      const array& step_node = tape[ri];
      if (rt.fused_bf16w) {
        const size_t exp_uses = (ri == rt.router_logits_idx) ? 2u : 1u;
        if (!rope_norm_fold_node_private(step_node, exp_uses)) {
          return false;
        }
      }
      pre_replay.push_back(MoeRouterFold::ReplayStep{
          step_node, step_node.primitive_ptr(), step_node.inputs()});
      state.moe_router_skip_roles.put_if_absent(step_node.id(), fi);
    }
    std::vector<array> post_skips;
    post_skips.reserve(rt.post_skip_indices.size());
    for (uint32_t pi : rt.post_skip_indices) {
      const array& pnode = tape[pi];
      post_skips.push_back(pnode);
      state.moe_router_skip_roles.put_if_absent(pnode.id(), fi);
    }
    state.moe_router_roles.put_if_absent(inds_node.id(), fi);
    std::optional<array> rx;
    std::optional<array> rw;
    if (rt.fused_bf16w) {
      if (!rt.router_x || !rt.router_w) {
        return false;
      }
      rx = rt.router_x->resolve(tape);
      rw = rt.router_w->resolve(tape);
    }
    state.moe_router_folds.push_back(MoeRouterFold{
        rt.logits.resolve(tape),
        inds_node,
        scores_node,
        rt.n_rows,
        rt.num_experts,
        rt.top_k,
        rt.renorm,
        rt.f32_topk_softmax,
        rt.desc_inds,
        std::move(pre_replay),
        std::move(post_skips),
        rt.fused_bf16w,
        rt.fused_bf16w,
        std::move(rx),
        std::move(rw),
        0,
        0,
        rt.router_k_dim,
        MoeRouterFold::State::pending});
  }

  // 14. Approximate GELU / GeGLU folds.
  state.geglu_folds.reserve(tmpl.geglu_folds.size());
  for (size_t fi = 0; fi < tmpl.geglu_folds.size(); ++fi) {
    const auto& gt = tmpl.geglu_folds[fi];
    const array& out_node = tape[gt.out_idx];
    std::vector<GegluFold::ReplayStep> replay;
    replay.reserve(gt.replay_indices.size());
    for (uint32_t ri : gt.replay_indices) {
      const array& step_node = tape[ri];
      replay.push_back(GegluFold::ReplayStep{
          step_node, step_node.primitive_ptr(), step_node.inputs()});
      state.geglu_skip_roles.put_if_absent(step_node.id(), fi);
    }
    state.geglu_roles.put_if_absent(out_node.id(), fi);
    std::optional<array> up;
    if (gt.up) {
      up = gt.up->resolve(tape);
    }
    state.geglu_folds.push_back(GegluFold{
        out_node,
        gt.gate.resolve(tape),
        std::move(up),
        gt.c_cubic,
        gt.c_sqrt2pi,
        std::move(replay),
        GegluFold::State::pending});
  }

  // 14. Unit-offset RMSNorm weight folds.
  auto is_instantiated_unit_scalar = [](const array& a) -> bool {
    const array* src = &a;
    while (src->has_primitive() &&
           typeid(src->primitive()) == typeid(Broadcast) &&
           src->inputs().size() == 1) {
      src = &src->inputs()[0];
    }
    if (src->data_size() != 1 || src->has_primitive() ||
        src->data_shared_ptr() == nullptr) {
      return false;
    }
    if (src->dtype() == bfloat16) {
      return src->data<uint16_t>()[0] == 0x3F80u;
    }
    if (src->dtype() == float32) {
      return src->data<float>()[0] == 1.0f;
    }
    return false;
  };
  state.unit_weight_folds.reserve(tmpl.unit_weight_folds.size());
  for (size_t fi = 0; fi < tmpl.unit_weight_folds.size(); ++fi) {
    const auto& ut = tmpl.unit_weight_folds[fi];
    const array& add_node = tape[ut.add_idx];
    const array& base_w = ut.base_w.resolve(tape);
    if (!rope_norm_fold_node_private(add_node, 1) ||
        add_node.inputs().size() != 2) {
      return false;
    }
    const array& other = (add_node.inputs()[0].id() == base_w.id())
        ? add_node.inputs()[1]
        : add_node.inputs()[0];
    if (!is_instantiated_unit_scalar(other)) {
      return false;
    }
    state.unit_weight_skip_roles.put_if_absent(add_node.id(), fi);
    state.unit_weight_folds.push_back(UnitWeightFold{
        add_node,
        base_w,
        add_node.primitive_ptr(),
        add_node.inputs(),
        UnitWeightFold::State::pending});
  }

  // 13. GatherQMM SwiGLU folds.
  state.gather_swiglu_folds.reserve(tmpl.gather_swiglu_folds.size());
  for (size_t fi = 0; fi < tmpl.gather_swiglu_folds.size(); ++fi) {
    const auto& gt = tmpl.gather_swiglu_folds[fi];
    const array& out_node = tape[gt.out_idx];
    if (!gt.rhs) {
      for (uint32_t ri : gt.replay_indices) {
        const array& step_node = tape[ri];
        const size_t edges = ri == gt.replay_indices.front() ? 2 : 1;
        if (!rope_norm_fold_node_private(step_node, edges)) {
          return false;
        }
      }
    }
    std::vector<GatherQmmSwigluFold::ReplayStep> replay;
    replay.reserve(gt.replay_indices.size());
    for (uint32_t ri : gt.replay_indices) {
      const array& step_node = tape[ri];
      replay.push_back(GatherQmmSwigluFold::ReplayStep{
          step_node, step_node.primitive_ptr(), step_node.inputs()});
      state.gather_swiglu_skip_roles.put_if_absent(step_node.id(), fi);
    }
    state.gather_swiglu_roles.put_if_absent(out_node.id(), fi);
    std::optional<array> lhs;
    if (gt.lhs) {
      lhs = gt.lhs->resolve(tape);
    }
    state.gather_swiglu_folds.push_back(GatherQmmSwigluFold{
        out_node,
        gt.x.resolve(tape),
        gt.gate_w.resolve(tape),
        gt.gate_s.resolve(tape),
        gt.gate_b.resolve(tape),
        gt.up_w.resolve(tape),
        gt.up_s.resolve(tape),
        gt.up_b.resolve(tape),
        std::move(lhs),
        gt.rhs ? std::optional<array>(gt.rhs->resolve(tape)) : std::nullopt,
        gt.index_count,
        gt.n_dim,
        gt.k_dim,
        gt.lhs_const_zero,
        std::move(replay),
        GatherQmmSwigluFold::State::pending});
  }

  // 15. Fused bf16-weight -> f32-logits router matmul folds.
  state.router_bf16w_folds.reserve(tmpl.router_bf16w_folds.size());
  for (size_t fi = 0; fi < tmpl.router_bf16w_folds.size(); ++fi) {
    const auto& rt = tmpl.router_bf16w_folds[fi];
    const array& out_node = tape[rt.out_idx];
    std::vector<Bf16RouterMatmulFold::ReplayStep> replay;
    replay.reserve(rt.replay_indices.size());
    for (uint32_t ri : rt.replay_indices) {
      const array& step_node = tape[ri];
      if (!rope_norm_fold_node_private(step_node, 1)) {
        return false;
      }
      replay.push_back(Bf16RouterMatmulFold::ReplayStep{
          step_node, step_node.primitive_ptr(), step_node.inputs()});
      state.router_bf16w_roles.put_if_absent(
          step_node.id(), static_cast<uint32_t>(fi));
    }
    state.router_bf16w_roles.put_if_absent(
        out_node.id(),
        EagerFusionState::kRouterBf16wFireBit | static_cast<uint32_t>(fi));
    state.router_bf16w_folds.push_back(Bf16RouterMatmulFold{
        out_node,
        rt.x.resolve(tape),
        rt.w.resolve(tape),
        0,
        0,
        rt.m_rows,
        rt.e_experts,
        rt.k_dim,
        std::move(replay),
        Bf16RouterMatmulFold::State::pending});
  }

  // 16. Fused FP GatherQMM + InklingSwigluInterleaved folds.
  state.gather_fp_swiglu_folds.reserve(tmpl.gather_fp_swiglu_folds.size());
  for (size_t fi = 0; fi < tmpl.gather_fp_swiglu_folds.size(); ++fi) {
    const auto& ft = tmpl.gather_fp_swiglu_folds[fi];
    const array& gather_node = tape[ft.gather_idx];
    const array& swiglu_node = tape[ft.swiglu_idx];
    if (!rope_norm_fold_node_private(gather_node, 1)) {
      return false;
    }
    state.gather_fp_swiglu_skip_roles.put_if_absent(gather_node.id(), fi);
    state.gather_fp_swiglu_roles.put_if_absent(swiglu_node.id(), fi);
    state.gather_fp_swiglu_folds.push_back(GatherFpSwigluFold{
        gather_node,
        gather_node.primitive_ptr(),
        gather_node.inputs(),
        swiglu_node,
        ft.gate_cap,
        ft.up_cap,
        GatherFpSwigluFold::State::pending});
  }
  // 17. Fused FP GatherQMM + InklingMoeCombine folds.
  state.gather_fp_combine_folds.reserve(tmpl.gather_fp_combine_folds.size());
  for (size_t fi = 0; fi < tmpl.gather_fp_combine_folds.size(); ++fi) {
    const auto& ft = tmpl.gather_fp_combine_folds[fi];
    const array& gather_node = tape[ft.gather_idx];
    const array& combine_node = tape[ft.combine_idx];
    if (!rope_norm_fold_node_private(gather_node, 1) ||
        combine_node.inputs().size() != 2) {
      return false;
    }
    // Revalidate the private view chain between the gather and the
    // combine: producer order, each a single-input metadata view fed by
    // the previous node and feeding only the next.
    std::vector<GatherFpCombineFold::ReplayStep> extra_replay;
    extra_replay.reserve(ft.view_indices.size());
    const array* prev = &gather_node;
    for (uint32_t v_idx : ft.view_indices) {
      const array& vn = tape[v_idx];
      const bool is_view = is_op(&vn, typeid(Squeeze)) ||
          is_op(&vn, typeid(Reshape)) || is_op(&vn, typeid(ExpandDims));
      if (!is_view || vn.inputs().size() != 1 ||
          vn.inputs()[0].id() != prev->id() ||
          !rope_norm_fold_node_private(vn, 1)) {
        return false;
      }
      extra_replay.push_back(GatherFpCombineFold::ReplayStep{
          vn, vn.primitive_ptr(), vn.inputs()});
      prev = &tape[v_idx];
    }
    if (combine_node.inputs()[0].id() != prev->id()) {
      return false;
    }
    state.gather_fp_combine_skip_roles.put_if_absent(gather_node.id(), fi);
    state.gather_fp_combine_roles.put_if_absent(combine_node.id(), fi);
    for (uint32_t v_idx : ft.view_indices) {
      state.gather_fp_combine_skip_roles.put_if_absent(
          tape[v_idx].id(), fi);
    }
    state.gather_fp_combine_folds.push_back(GatherFpCombineFold{
        gather_node,
        gather_node.primitive_ptr(),
        gather_node.inputs(),
        combine_node,
        combine_node.inputs()[1],
        std::move(extra_replay),
        GatherFpCombineFold::State::pending});
  }
  // 19. NormApply folds, before the combine folds take a handle on a
  // conv-res output.
  state.norm_apply_folds.reserve(tmpl.norm_apply_folds.size());
  for (size_t fi = 0; fi < tmpl.norm_apply_folds.size(); ++fi) {
    const auto& ft = tmpl.norm_apply_folds[fi];
    const array& cons = tape[ft.consumer_idx];
    const array* nrm = norm_apply_fold_input(cons, ft.normed_in_tape);
    if (nrm == nullptr) {
      return false;
    }
    state.norm_apply_consumer_roles.put_if_absent(cons.id(), fi);
    state.norm_apply_producer_roles.put_if_absent(nrm->id(), fi);
    for (const auto& sib : nrm->siblings()) {
      state.norm_apply_producer_roles.put_if_absent(sib.id(), fi);
    }
    state.norm_apply_folds.push_back(
        NormApplyFold{cons.id(), ft.normed_in_tape, false, {}});
  }
  // 18. InklingMoeCombine + InklingPostMlpConvRes folds.
  state.moe_combine_convres_folds.reserve(
      tmpl.moe_combine_convres_folds.size());
  for (size_t fi = 0; fi < tmpl.moe_combine_convres_folds.size(); ++fi) {
    const auto& ft = tmpl.moe_combine_convres_folds[fi];
    const array& combine_node = tape[ft.combine_idx];
    const array& conv_node = tape[ft.conv_idx];
    // Every conv-res output holds the conv-res inputs, so the combine has
    // one reader edge per output.
    if (!is_op(&combine_node, typeid(fast::InklingMoeCombine)) ||
        combine_node.inputs().size() != 2 ||
        !is_op(&conv_node, typeid(fast::InklingPostMlpConvRes)) ||
        conv_node.inputs().size() != 4 ||
        conv_node.inputs()[1].id() != combine_node.id() ||
        !rope_norm_fold_node_private(
            combine_node, conv_node.siblings().size() + 1)) {
      return false;
    }
    // The folded expert output GEMM: the gather, then the views, each the
    // only input of the next node, behind a conv-res the NormApply fold
    // owns.
    std::vector<GatherFpCombineFold::ReplayStep> gather_steps;
    if (!ft.gather_indices.empty()) {
      const array* prev = &tape[ft.gather_indices.front()];
      if (!gather_convres_enabled() ||
          state.norm_apply_producer_roles.find(conv_node.id()) == nullptr ||
          !gather_convres_gather(*prev, combine_node)) {
        return false;
      }
      gather_steps.reserve(ft.gather_indices.size());
      gather_steps.push_back(GatherFpCombineFold::ReplayStep{
          *prev, prev->primitive_ptr(), prev->inputs()});
      for (size_t i = 1; i < ft.gather_indices.size(); ++i) {
        const array& vn = tape[ft.gather_indices[i]];
        if (!gather_convres_view(vn, combine_node) ||
            vn.inputs()[0].id() != prev->id()) {
          return false;
        }
        gather_steps.push_back(GatherFpCombineFold::ReplayStep{
            vn, vn.primitive_ptr(), vn.inputs()});
        prev = &vn;
      }
      if (combine_node.inputs()[0].id() != prev->id()) {
        return false;
      }
    }
    state.moe_combine_convres_skip_roles.put_if_absent(combine_node.id(), fi);
    for (const auto& step : gather_steps) {
      state.moe_combine_convres_skip_roles.put_if_absent(step.node.id(), fi);
    }
    // A settle can reach any conv-res output first, so each one carries
    // the role.
    state.moe_combine_convres_roles.put_if_absent(conv_node.id(), fi);
    for (const auto& sib : conv_node.siblings()) {
      state.moe_combine_convres_roles.put_if_absent(sib.id(), fi);
    }
    state.moe_combine_convres_folds.push_back(MoeCombineConvResFold{
        combine_node,
        combine_node.primitive_ptr(),
        combine_node.inputs(),
        conv_node,
        std::move(gather_steps),
        MoeCombineConvResFold::State::pending});
  }
  // 18b. QuantizedMatmul (o_proj) + InklingPostAttnConvNorm folds, after
  // the NormApply folds whose consumer forms the partials.
  state.qmm_convres_folds.reserve(tmpl.qmm_convres_folds.size());
  for (size_t fi = 0; fi < tmpl.qmm_convres_folds.size(); ++fi) {
    const auto& ft = tmpl.qmm_convres_folds[fi];
    const array& qmm_node = tape[ft.qmm_idx];
    const array& conv_node = tape[ft.conv_idx];
    if (!qmm_convres_enabled() ||
        !qmm_convres_fold_nodes(qmm_node, conv_node) ||
        state.norm_apply_producer_roles.find(conv_node.id()) == nullptr) {
      return false;
    }
    state.qmm_convres_skip_roles.put_if_absent(qmm_node.id(), fi);
    state.qmm_convres_roles.put_if_absent(conv_node.id(), fi);
    for (const auto& sib : conv_node.siblings()) {
      state.qmm_convres_roles.put_if_absent(sib.id(), fi);
    }
    state.qmm_convres_folds.push_back(QmmConvResFold{
        qmm_node,
        qmm_node.primitive_ptr(),
        qmm_node.inputs(),
        conv_node,
        QmmConvResFold::State::pending});
  }
  // 18c. QuantizedMatmul (output projection) + HcInject folds.
  state.qmm_hc_inject_folds.reserve(tmpl.qmm_hc_inject_folds.size());
  for (size_t fi = 0; fi < tmpl.qmm_hc_inject_folds.size(); ++fi) {
    const auto& ft = tmpl.qmm_hc_inject_folds[fi];
    const array& qmm_node = tape[ft.qmm_idx];
    const array& inject_node = tape[ft.inject_idx];
    if (!qmm_hc_inject_fold_nodes(qmm_node, inject_node)) {
      return false;
    }
    state.qmm_hc_inject_skip_roles.put_if_absent(qmm_node.id(), fi);
    state.qmm_hc_inject_roles.put_if_absent(inject_node.id(), fi);
    state.qmm_hc_inject_folds.push_back(QmmHcInjectFold{
        qmm_node,
        qmm_node.primitive_ptr(),
        qmm_node.inputs(),
        inject_node,
        QmmHcInjectFold::State::pending});
  }
  // 15. Fused grouped RMSNorm + Multiply(weight) folds.
  state.grouped_rms_folds.reserve(tmpl.grouped_rms_folds.size());
  for (size_t fi = 0; fi < tmpl.grouped_rms_folds.size(); ++fi) {
    const auto& gt = tmpl.grouped_rms_folds[fi];
    const array& out_node = tape[gt.out_idx];
    std::vector<EagerFusionState::GroupedRmsNormFold::ReplayStep> replay;
    replay.reserve(gt.replay_indices.size());
    for (uint32_t ri : gt.replay_indices) {
      const array& step_node = tape[ri];
      if (!rope_norm_fold_node_private(step_node, 1)) {
        return false;
      }
      replay.push_back(EagerFusionState::GroupedRmsNormFold::ReplayStep{
          step_node, step_node.primitive_ptr(), step_node.inputs()});
      state.grouped_rms_roles.put_if_absent(
          step_node.id(), static_cast<uint32_t>(fi));
    }
    state.grouped_rms_roles.put_if_absent(
        out_node.id(),
        EagerFusionState::kGroupedRmsFireBit | static_cast<uint32_t>(fi));
    state.grouped_rms_folds.push_back(EagerFusionState::GroupedRmsNormFold{
        out_node,
        gt.x.resolve(tape),
        gt.w_one.resolve(tape),
        gt.w.resolve(tape),
        0,
        0,
        0,
        gt.num_groups,
        gt.group_dim,
        gt.total_rows,
        gt.eps,
        std::move(replay),
        EagerFusionState::GroupedRmsNormFold::State::pending});
  }
  // 16. Eager RMSNorm + sigmoid/silu gate folds.
  state.norm_gated_folds.reserve(tmpl.norm_gated_folds.size());
  for (size_t fi = 0; fi < tmpl.norm_gated_folds.size(); ++fi) {
    const auto& nt = tmpl.norm_gated_folds[fi];
    const array& out_node = tape[nt.out_idx];
    std::vector<NormGatedFold::ReplayStep> replay;
    replay.reserve(nt.replay_indices.size());
    for (const auto& [ri, exp_uses] : nt.replay_indices) {
      const array& step_node = tape[ri];
      if (!rope_norm_fold_node_private(step_node, exp_uses)) {
        return false;
      }
      replay.push_back(NormGatedFold::ReplayStep{
          step_node, step_node.primitive_ptr(), step_node.inputs(), exp_uses});
      state.norm_gated_skip_roles.put_if_absent(step_node.id(), fi);
    }
    state.norm_gated_roles.put_if_absent(out_node.id(), fi);
    state.norm_gated_folds.push_back(NormGatedFold{
        out_node,
        nt.x.resolve(tape),
        nt.w.resolve(tape),
        nt.gate.resolve(tape),
        0,
        0,
        nt.eps,
        nt.sigmoid_only,
        std::move(replay),
        NormGatedFold::State::pending});
  }


  // 17. Fused GatherQMM(Q4, gs=64) + weighted expert sum folds.
  state.gather_wsum_folds.reserve(tmpl.gather_wsum_folds.size());
  for (size_t fi = 0; fi < tmpl.gather_wsum_folds.size(); ++fi) {
    const auto& gt = tmpl.gather_wsum_folds[fi];
    const array& out_node = tape[gt.out_idx];
    std::vector<GatherQmmWsumFold::ReplayStep> replay;
    replay.reserve(gt.replay_indices.size());
    for (uint32_t ri : gt.replay_indices) {
      const array& step_node = tape[ri];
      if (!rope_norm_fold_node_private(step_node, 1)) {
        return false;
      }
      replay.push_back(GatherQmmWsumFold::ReplayStep{
          step_node, step_node.primitive_ptr(), step_node.inputs()});
      state.gather_wsum_roles.put_if_absent(
          step_node.id(), static_cast<uint32_t>(fi));
    }
    state.gather_wsum_roles.put_if_absent(
        out_node.id(),
        EagerFusionState::kGatherWsumFireBit | static_cast<uint32_t>(fi));
    std::optional<array> lhs;
    if (gt.lhs) {
      lhs = gt.lhs->resolve(tape);
    }
    std::optional<array> se;
    std::optional<array> sg;
    if (gt.has_shared_residual) {
      if (!gt.shared_expert || !gt.shared_gate) {
        return false;
      }
      se = gt.shared_expert->resolve(tape);
      sg = gt.shared_gate->resolve(tape);
    }
    std::optional<array> hyper;
    std::optional<array> inject;
    if (gt.has_hc_inject) {
      if (!gt.hyper || !gt.inject) {
        return false;
      }
      hyper = gt.hyper->resolve(tape);
      inject = gt.inject->resolve(tape);
    }
    state.gather_wsum_folds.push_back(GatherQmmWsumFold{
        out_node,
        gt.x.resolve(tape),
        gt.w.resolve(tape),
        gt.s.resolve(tape),
        gt.b.resolve(tape),
        std::move(lhs),
        gt.rhs.resolve(tape),
        gt.scores.resolve(tape),
        0,
        0,
        gt.m_tokens,
        gt.top_k,
        gt.n_dim,
        gt.k_dim,
        gt.w_is_f32,
        gt.prod_round_bf16,
        gt.lhs_ident,
        gt.lhs_zero,
        gt.is_f16,
        std::move(se),
        std::move(sg),
        std::move(hyper),
        std::move(inject),
        0,
        0,
        gt.hc_streams,
        gt.has_shared_residual,
        gt.has_hc_inject,
        std::move(replay),
        GatherQmmWsumFold::State::pending});
  }
  // 15. Eager GDN conv + delta + gated-RMSNorm decode folds.
  state.gdn_conv_folds.reserve(tmpl.gdn_conv_folds.size());
  for (size_t fi = 0; fi < tmpl.gdn_conv_folds.size(); ++fi) {
    const auto& gt = tmpl.gdn_conv_folds[fi];
    const array& y_node = tape[gt.y_out_idx];
    const array& gdn_node = tape[gt.gdn_idx];
    if (gdn_node.siblings().size() != 1) {
      return false;
    }
    const array& hf_node =
        gdn_node.dtype() == float32 ? gdn_node : gdn_node.siblings()[0];
    std::optional<array> cso;
    if (gt.conv_state_out_idx >= 0) {
      cso = tape[static_cast<uint32_t>(gt.conv_state_out_idx)];
    }
    std::vector<GdnEagerConvFold::ReplayStep> pre_replay;
    pre_replay.reserve(gt.pre_replay_indices.size());
    for (uint32_t ri : gt.pre_replay_indices) {
      const array& step_node = tape[ri];
      pre_replay.push_back(GdnEagerConvFold::ReplayStep{
          step_node, step_node.primitive_ptr(), step_node.inputs()});
      state.gdn_conv_skip_roles.put_if_absent(step_node.id(), fi);
      for (const auto& sib : step_node.siblings()) {
        state.gdn_conv_skip_roles.put_if_absent(sib.id(), fi);
      }
    }
    std::vector<array> post_skips;
    post_skips.reserve(gt.post_skip_indices.size());
    for (uint32_t pi : gt.post_skip_indices) {
      const array& pnode = tape[pi];
      post_skips.push_back(pnode);
      state.gdn_conv_skip_roles.put_if_absent(pnode.id(), fi);
    }
    state.gdn_conv_roles.put_if_absent(y_node.id(), fi);
    state.gdn_conv_folds.push_back(GdnEagerConvFold{
        y_node,
        hf_node,
        std::move(cso),
        gt.conv_state.resolve(tape),
        gt.mixed_qkv.resolve(tape),
        gt.conv_w.resolve(tape),
        gt.a_in.resolve(tape),
        gt.b_in.resolve(tape),
        gt.A_log.resolve(tape),
        gt.dt_bias.resolve(tape),
        gt.h0.resolve(tape),
        gt.norm_gate.resolve(tape),
        gt.norm_w.resolve(tape),
        gt.hk,
        gt.hv,
        gt.key_dim,
        gt.conv_dim,
        gt.qk_eps,
        gt.qk_scale_q,
        gt.qk_scale_k,
        gt.norm_eps,
        gt.sigmoid_gate,
        gt.a_log_f32,
        0,
        0,
        0,
        0,
        0,
        std::move(pre_replay),
        std::move(post_skips),
        GdnEagerConvFold::State::pending});
  }


  return true;
}

void print_fold_timing(
    size_t tape_size,
    std::chrono::steady_clock::time_point plan_t0,
    const EagerFusionState& state,
    const char* cache_status) {
  const double plan_us =
      std::chrono::duration<double, std::micro>(
          std::chrono::steady_clock::now() - plan_t0)
          .count();
  std::fprintf(
      stderr,
      "[fold-time] plan tape=%zu us=%.0f gemv=%zu dense=%zu swiglu-roles=%zu "
      "rope-pairs=%zu rope-norms=%zu norm-norms=%zu prologues=%zu slice-pairs=%zu "
      "sdpa-folds=%zu rope-epis=%zu cache=%s\n",
      tape_size,
      plan_us,
      state.gemv_groups.size(),
      state.dense_gemv_groups.size(),
      state.roles.size(),
      state.rope_pairs.size(),
      state.rope_norms.size(),
      state.norm_norm_pairs.size(),
      state.prologue_folds.size(),
      state.slice_update_pairs.size(),
      state.sdpa_transpose_folds.size(),
      std::count_if(
          state.gemv_groups.begin(),
          state.gemv_groups.end(),
          [](const auto& g) { return g.rope_epi.has_value(); }),
      cache_status);
}

} // namespace

bool fold_plan_cache_enabled() {
  const char* env = omarchy::env_str("MLX_OMARCHY_FOLD_PLAN_CACHE");
  return env == nullptr || env[0] == '\0' || std::strcmp(env, "0") != 0;
}

bool qmm_f16_gemv_unfused_default(const std::string& device_name) {
  const char* env = omarchy::env_str("MLX_OMARCHY_F16_GEMV_UNFUSED");
  if (env != nullptr && env[0] != '\0') {
    return std::strcmp(env, "0") != 0;
  }
  const char* fg_env = omarchy::env_str("MLX_OMARCHY_FUSED_GEMV");
  if (fg_env != nullptr && fg_env[0] != '\0' && std::strcmp(fg_env, "0") != 0) {
    return false;
  }
  return device_name.find("RADV GFX1201") != std::string::npos;
}

FoldPlanKey compute_fold_plan_key(const std::deque<array>& tape) {
  env_note_eval();
  static thread_local TapeIndex<uint32_t> standalone_id_map;
  return compute_fold_plan_key_impl(tape, standalone_id_map);
}

size_t test_release_count() {
  return test_release_count_;
}

void reset_test_release_count() {
  test_release_count_ = 0;
}

FoldPlanCacheStats fold_plan_cache_stats() {
  const auto& c = fold_plan_cache_state();
  return FoldPlanCacheStats{
      c.hits, c.misses, c.revalidation_fallbacks, c.entries.size()};
}

void clear_fold_plan_cache() {
  auto& c = fold_plan_cache_state();
  c.entries.clear();
  c.hits = 0;
  c.misses = 0;
  c.revalidation_fallbacks = 0;
}

void register_skip_claim_for_test(const array& node) {
  test_skip_claims.push_back(node.id());
}

double* eval_phase_slots() {
  static thread_local double slots[8];
  return slots;
}

EagerFusionScope::EagerFusionScope(const std::deque<array>& tape)
    : previous_(eager_state), t0_(std::chrono::steady_clock::now()) {
  eager_state = nullptr;
  env_note_eval();
  if (previous_ != nullptr) {
    // A nested eval (the rope-pair pre-settle and friends) shadows the
    // outer state for its own tape. A consumer pulled into the nested
    // tape hits no role and evaluates ordinarily over a folded member,
    // so drain every open elementwise chain into its tail first.
    auto flush_open = [](FusedChain& chain) {
      if (chain.is_open()) {
        if (const Stream* chain_stream = chain.open_stream()) {
          chain.evaluate_tail(*chain_stream);
        }
      }
    };
    auto* outer = static_cast<EagerFusionState*>(previous_);
    for (auto& chain : outer->elem_chains) {
      flush_open(chain);
    }
    for (auto& kv : outer->chains) {
      flush_open(kv.second);
    }
  }
  if (!fused_chain_enabled()) {
    return;
  }
  // MLX_OMARCHY_EAGER_CENSUS=<path>: append one line per eager tape of at
  // least MLX_OMARCHY_EAGER_CENSUS_MIN nodes (default 500, so decode steps
  // and not scalar fix-ups) with the primitive-name histogram. Measurement
  // only; off by default. A node with no primitive is a graph input.
  static const char* const census_path =
      omarchy::env_str("MLX_OMARCHY_EAGER_CENSUS");
  if (census_path != nullptr) {
    static FILE* census_out = std::fopen(census_path, "a");
    static const size_t census_min = []() {
      const char* e = omarchy::env_str("MLX_OMARCHY_EAGER_CENSUS_MIN");
      return e ? static_cast<size_t>(std::strtoull(e, nullptr, 10))
               : size_t{500};
    }();
    if (census_out != nullptr && tape.size() >= census_min) {
      std::map<std::string, size_t> hist;
      size_t inputs = 0;
      for (const auto& node : tape) {
        if (node.has_primitive()) {
          ++hist[node.primitive().name()];
        } else {
          ++inputs;
        }
      }
      std::string line = "EAGER nodes=" + std::to_string(tape.size()) +
          " inputs=" + std::to_string(inputs);
      for (const auto& [name, count] : hist) {
        line += " " + name + "=" + std::to_string(count);
      }
      std::fprintf(census_out, "%s\n", line.c_str());
      std::fflush(census_out);
    }
  }
  static const bool fold_timing =
      omarchy::env_str("MLX_OMARCHY_FOLD_TIMING") != nullptr;
  const auto plan_t0 = std::chrono::steady_clock::now();

  // Prescan gate: every pass below needs an anchor primitive
  // (QuantizedMatmul or Matmul for GEMV groups, SliceUpdate for cache
  // pairs, Sigmoid for swiglu/out-gate plans, fast::RoPE for trio
  // plans, fast::Quantize for embedding prologue folds, fast::RMSNorm for
  // norm-norm pairs, fast::LayerNorm for the add-norm fold,
  // fast::InklingMoeCombine for its conv-res fold, the Inkling conv-norms
  // for the NormApply fold). Tapes with none
  // of these can fire no plan, so skip the node/use maps and all pattern
  // passes. Set MLX_OMARCHY_NO_FUSION_GATE to restore the unconditional scan.
  if (omarchy::env_str("MLX_OMARCHY_NO_FUSION_GATE") == nullptr) {
    bool anchor = false;
    for (const auto& node : tape) {
      if (is_op(&node, typeid(QuantizedMatmul)) ||
          is_op(&node, typeid(Matmul)) ||
          is_op(&node, typeid(SliceUpdate)) ||
          is_op(&node, typeid(Sigmoid)) ||
          is_op(&node, typeid(fast::RoPE)) ||
          is_op(&node, typeid(fast::Quantize)) ||
          is_op(&node, typeid(fast::RMSNorm)) ||
          is_op(&node, typeid(fast::LayerNorm)) ||
          is_op(&node, typeid(fast::ScaledDotProductAttention)) ||
          is_op(&node, typeid(Reduce)) ||
          is_op(&node, typeid(Softmax)) ||
          is_op(&node, typeid(Tanh)) ||
          is_op(&node, typeid(fast::InklingSwigluInterleaved)) ||
          is_op(&node, typeid(fast::InklingMessageGatePreDown)) ||
          is_op(&node, typeid(fast::InklingMoeCombine)) ||
          is_op(&node, typeid(fast::InklingPostAttnConvNorm)) ||
          is_op(&node, typeid(fast::InklingPostMlpConvRes))) {
        anchor = true;
        break;
      }
    }
    if (!anchor) {
      return;
    }
  }

  EagerFusionState* state;
  auto& pool = fusion_state_pool();
  if (pool.empty()) {
    state = new EagerFusionState;
  } else {
    state = pool.back().release();
    pool.pop_back();
  }
  eager_state = state;
  state->prepare(tape.size());
  std::vector<std::uintptr_t> test_claims;
  test_claims.swap(test_skip_claims);
  for (const std::uintptr_t id : test_claims) {
    state->test_skip_roles.put_if_absent(id, size_t{0});
  }

  const bool use_cache =
      fold_plan_cache_enabled() && !fold_planner_trace_active();
  static thread_local TapeIndex<uint32_t> key_id_map;
  FoldPlanKey plan_key{};
  const char* cache_status = "off";
  if (use_cache) {
    plan_key = compute_fold_plan_key_impl(tape, key_id_map);
    if (const FoldPlanTemplate* tmpl = fold_plan_cache_lookup(plan_key)) {
      if (instantiate_fold_plan(*tmpl, tape, *state)) {
        ++fold_plan_cache_state().hits;
        cache_status = "hit";
        if (fold_timing) {
          print_fold_timing(tape.size(), plan_t0, *state, cache_status);
        }
        return;
      }
      ++fold_plan_cache_state().revalidation_fallbacks;
      state->reset();
      state->prepare(tape.size());
    }
    ++fold_plan_cache_state().misses;
    cache_status = "miss";
  }
  // Tape-index scratch is thread-local and reused across passes. The maps
  // are only live for this planning section, so reuse is safe under nested
  // scopes: a nested scope's eval runs after this constructor returns,
  // never while it still holds the tables.
  static thread_local TapeIndex<const array*> nodes;
  static thread_local TapeIndex<size_t> uses;
  // consumer_of[input] = last tape node reading input; paired with the
  // uses count it is the single-consumer map without a second tape pass.
  static thread_local TapeIndex<const array*> consumer_of;
  static thread_local TapeIndex<std::array<std::uintptr_t, 2>> first_two_readers;
  static thread_local TapeIndex<char> claimed;
  nodes.prepare(tape.size());
  uses.prepare(tape.size() * 2);
  consumer_of.prepare(tape.size() * 2);
  first_two_readers.prepare(tape.size() * 2);
  claimed.prepare(tape.size());
  for (const std::uintptr_t id : test_claims) {
    claimed.put_if_absent(id, 1);
  }
  for (const auto& node : tape) {
    nodes.put_if_absent(node.id(), &node);
    for (const auto& input : node.inputs()) {
      size_t& u = uses[input.id()];
      if (u < 2) {
        first_two_readers[input.id()][u] = node.id();
      }
      ++u;
      consumer_of[input.id()] = &node;
    }
  }
  auto lookup = [&](const array& ref) -> const array* {
    auto* it = nodes.find(ref.id());
    return it == nullptr ? nullptr : *it;
  };
  // Eager full-chain GDN decode fold (MLX_OMARCHY_GDN_EAGER_CONV_FUSE=0
  // disables; default ON across M1-M6 when subgroup-32 + 1024-thread WG +
  // 13-binding contract holds). Runs before SwiGLU so silu/sigmoid norm
  // gates and conv1d SiLU are not claimed by elementwise chains first.
  {
    const char* gdn_ec_env = omarchy::env_str("MLX_OMARCHY_GDN_EAGER_CONV_FUSE");
    const bool gdn_ec_enabled =
        (gdn_ec_env == nullptr || gdn_ec_env[0] == '\0' ||
         std::strcmp(gdn_ec_env, "0") != 0);
    if (gdn_ec_enabled) {
      static thread_local TapeIndex<uint32_t> pos_of;
      pos_of.prepare(tape.size());
      for (uint32_t ti = 0; ti < static_cast<uint32_t>(tape.size()); ++ti) {
        pos_of.put_if_absent(tape[ti].id(), ti);
      }
      auto use_cnt = [&](const array& v) -> size_t {
        auto* it = uses.find(v.id());
        return it == nullptr ? size_t{0} : *it;
      };
      auto is_priv_node = [&](const array* n, const Stream& st, size_t extra_refs = 0) -> bool {
        return n != nullptr && !claimed.count(n->id()) &&
            n->has_primitive() && n->primitive().stream() == st &&
            use_cnt(*n) == 1 &&
            rope_norm_fold_node_private(*n, 1 + extra_refs);
      };
      auto is_priv_sibling = [&](const array& a, size_t consumer_edges) -> bool {
        const long in_tape = (lookup(a) != nullptr) ? 1 : 0;
        const long sib_refs = static_cast<long>(a.siblings().size());
        return a.desc_use_count() ==
            static_cast<long>(consumer_edges) + in_tape + sib_refs;
      };
      auto read_scalar_f32 = [&](const array& ref, float& out_val) -> bool {
        const array* src = &ref;
        for (int depth = 0; depth < 4; ++depth) {
          const array* bn = lookup(*src);
          if (bn == nullptr || bn->inputs().size() != 1) {
            break;
          }
          if (is_op(bn, typeid(Broadcast)) || is_op(bn, typeid(AsType)) ||
              is_op(bn, typeid(Reshape)) || is_op(bn, typeid(Full))) {
            src = &bn->inputs()[0];
            continue;
          }
          break;
        }
        if (src->size() != 1 || src->has_primitive() ||
            src->data_shared_ptr() == nullptr) {
          return false;
        }
        if (src->dtype() == bfloat16) {
          uint16_t raw = src->data<uint16_t>()[0];
          uint32_t bits = static_cast<uint32_t>(raw) << 16u;
          std::memcpy(&out_val, &bits, sizeof(float));
          return std::isfinite(out_val);
        }
        if (src->dtype() == float32) {
          out_val = src->data<float>()[0];
          return std::isfinite(out_val);
        }
        if (src->dtype() == float16) {
          out_val = static_cast<float>(src->data<float16_t>()[0]);
          return std::isfinite(out_val);
        }
        return false;
      };
      constexpr VkSubgroupFeatureFlags kGdnSgOps =
          VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
          VK_SUBGROUP_FEATURE_SHUFFLE_BIT |
          VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT;
      for (const auto& gdn : tape) {
        if (!is_op(&gdn, typeid(fast::GatedDeltaUpdate)) ||
            claimed.count(gdn.id()) || gdn.inputs().size() != 8 ||
            gdn.siblings().size() != 1) {
          continue;
        }
        const Stream st = gdn.primitive().stream();
        if (st.device.type != mlx::core::Device::gpu) {
          continue;
        }
        const auto& gdn_prim =
            static_cast<const fast::GatedDeltaUpdate&>(gdn.primitive());
        if (!gdn_prim.raw_gates()) {
          continue;
        }
        auto& dev = device(st.device.index);
        const auto& caps = dev.capabilities();
        // G18G keeps the fold closed with the op route: the fold emits
        // the same Sg32 conv+delta+norm kernel family that
        // gdn_conv_delta_norm_default_part refuses on the part (the
        // raw-gates decode kernel itself is admitted separately through
        // gdn_g18g_decode_fused_default_part).
        if (!omarchy::gdn_conv_delta_norm_default_part(caps.device_name)) {
          continue;
        }
        if ((caps.subgroup_size != 32u &&
             caps.subgroup_size_32_admitted_max_wg < 1024u) ||
            (caps.subgroup_operations & kGdnSgOps) != kGdnSgOps ||
            caps.max_compute_work_group_invocations < 1024u ||
            caps.max_compute_work_group_size[0] < 1024u ||
            dev.compute().binding_limit() < 13u) {
          continue;
        }
        const array& gdn_out =
            (gdn.sibling_position() == 0) ? gdn : gdn.siblings()[0];
        const array& hf_out =
            (gdn.sibling_position() == 1) ? gdn : gdn.siblings()[0];
        if (gdn_out.dtype() != bfloat16 || hf_out.dtype() != float32 ||
            gdn_out.ndim() != 4 || hf_out.ndim() != 4 ||
            gdn_out.shape(0) != 1 || gdn_out.shape(1) != 1 ||
            gdn_out.shape(3) != 128 || hf_out.shape(0) != 1 ||
            hf_out.shape(2) != 128 || hf_out.shape(3) != 128 ||
            use_cnt(gdn_out) != 1 || !is_priv_sibling(gdn_out, 1)) {
          continue;
        }
        const uint32_t hv = static_cast<uint32_t>(gdn_out.shape(2));
        if (static_cast<uint32_t>(hf_out.shape(1)) != hv) {
          continue;
        }
        const array& q_in = gdn.inputs()[0];
        const array& k_in = gdn.inputs()[1];
        const array& v_in = gdn.inputs()[2];
        const array& a_in = gdn.inputs()[3];
        const array& b_in = gdn.inputs()[4];
        const array& A_log = gdn.inputs()[5];
        const array& dt_bias = gdn.inputs()[6];
        const array& h0 = gdn.inputs()[7];
        if (q_in.dtype() != bfloat16 || k_in.dtype() != bfloat16 ||
            v_in.dtype() != bfloat16 || a_in.dtype() != bfloat16 ||
            b_in.dtype() != bfloat16 || dt_bias.dtype() != bfloat16 ||
            (A_log.dtype() != bfloat16 && A_log.dtype() != float32) ||
            h0.dtype() != float32 || q_in.ndim() != 4 || k_in.ndim() != 4 ||
            v_in.ndim() != 4 || q_in.shape(0) != 1 || q_in.shape(1) != 1 ||
            q_in.shape(3) != 128 || k_in.shape() != q_in.shape() ||
            v_in.shape() != gdn_out.shape() || h0.shape() != hf_out.shape() ||
            a_in.size() != hv || b_in.size() != hv || A_log.size() != hv ||
            dt_bias.size() != hv) {
          continue;
        }
        const uint32_t hk = static_cast<uint32_t>(q_in.shape(2));
        if (hk == 0u || hv % hk != 0u) {
          continue;
        }
        const uint32_t key_dim = hk * 128u;
        const uint32_t val_dim = hv * 128u;
        const uint32_t conv_dim = 2u * key_dim + val_dim;

        // Match normalize_qk on q and k: Multiply(RMSNorm(Reshape(split), 1), scale).
        auto match_qk_branch = [&](const array& qk_arr,
                                   const array*& mul_n,
                                   const array*& rms_n,
                                   const array*& res_n,
                                   const array*& bcast_skip,
                                   float& out_scale,
                                   float& out_eps,
                                   const array*& out_split_elem) -> bool {
          bcast_skip = nullptr;
          mul_n = lookup(qk_arr);
          // GatedDeltaUpdate has 2 siblings that each retain a copy of inputs().
          if (!is_priv_node(mul_n, st, 1) || !is_op(mul_n, typeid(Multiply)) ||
              mul_n->inputs().size() != 2) {
            return false;
          }
          const array* rms_ref = nullptr;
          const array* sc_ref = nullptr;
          if (read_scalar_f32(mul_n->inputs()[1], out_scale)) {
            rms_ref = &mul_n->inputs()[0];
            sc_ref = &mul_n->inputs()[1];
          } else if (read_scalar_f32(mul_n->inputs()[0], out_scale)) {
            rms_ref = &mul_n->inputs()[1];
            sc_ref = &mul_n->inputs()[0];
          } else {
            return false;
          }
          if (const array* bn = lookup(*sc_ref);
              is_priv_node(bn, st) && is_op(bn, typeid(Broadcast))) {
            bcast_skip = bn;
          }
          rms_n = lookup(*rms_ref);
          if (!is_priv_node(rms_n, st) || !is_op(rms_n, typeid(fast::RMSNorm)) ||
              rms_n->inputs().size() != 2 || rms_n->dtype() != bfloat16) {
            return false;
          }
          float w_one = 0.0f;
          if (!read_scalar_f32(rms_n->inputs()[1], w_one) || w_one != 1.0f) {
            return false;
          }
          out_eps = static_cast<const fast::RMSNorm&>(rms_n->primitive())
                        .state()
                        .second;
          res_n = lookup(rms_n->inputs()[0]);
          if (!is_priv_node(res_n, st) || !is_op(res_n, typeid(Reshape)) ||
              res_n->inputs().size() != 1) {
            return false;
          }
          out_split_elem = &res_n->inputs()[0];
          return true;
        };

        const array* q_mul = nullptr;
        const array* q_rms = nullptr;
        const array* q_res = nullptr;
        const array* q_bcast = nullptr;
        const array* k_mul = nullptr;
        const array* k_rms = nullptr;
        const array* k_res = nullptr;
        const array* k_bcast = nullptr;
        float q_scale = 0.0f;
        float k_scale = 0.0f;
        float q_eps = 0.0f;
        float k_eps = 0.0f;
        const array* split_q_p = nullptr;
        const array* split_k_p = nullptr;
        if (!match_qk_branch(q_in, q_mul, q_rms, q_res, q_bcast, q_scale, q_eps, split_q_p) ||
            !match_qk_branch(k_in, k_mul, k_rms, k_res, k_bcast, k_scale, k_eps, split_k_p) ||
            q_eps != k_eps) {
          continue;
        }
        const array& split_q = *split_q_p;
        const array& split_k = *split_k_p;
        const array* v_res = lookup(v_in);
        if (!is_priv_node(v_res, st, 1) || !is_op(v_res, typeid(Reshape)) ||
            v_res->inputs().size() != 1) {
          continue;
        }
        const array& split_v = v_res->inputs()[0];

        // Match Split(silu_out, [key_dim, 2*key_dim], axis=-1).
        if (!split_q.has_primitive() || !split_k.has_primitive() ||
            !split_v.has_primitive() || !is_op(&split_q, typeid(Split)) ||
            &split_q.primitive() != &split_k.primitive() ||
            &split_q.primitive() != &split_v.primitive() ||
            split_q.sibling_position() != 0 ||
            split_k.sibling_position() != 1 ||
            split_v.sibling_position() != 2 ||
            split_q.primitive().stream() != st) {
          continue;
        }
        const array* split_node = lookup(split_q);
        if (split_node == nullptr) split_node = lookup(split_k);
        if (split_node == nullptr) split_node = lookup(split_v);
        if (split_node == nullptr || claimed.count(split_node->id()) ||
            split_node->siblings().size() != 2 ||
            split_node->inputs().size() != 1 ||
            use_cnt(split_q) != 1 || use_cnt(split_k) != 1 ||
            use_cnt(split_v) != 1 ||
            !is_priv_sibling(split_q, 1) ||
            !is_priv_sibling(split_k, 1) ||
            !is_priv_sibling(split_v, 1)) {
          continue;
        }
        const auto [sp_indices, sp_axis] =
            static_cast<const Split&>(split_node->primitive()).state();
        if (sp_indices.size() != 2 ||
            sp_indices[0] != static_cast<int>(key_dim) ||
            sp_indices[1] != static_cast<int>(2u * key_dim) ||
            (sp_axis != -1 && sp_axis != 2)) {
          continue;
        }

        // Match SiLU(conv_out) = Multiply(conv_out, Sigmoid(conv_out)).
        // Split has 3 outputs (2 extra siblings retaining inputs()).
        const array* silu_mul = lookup(split_node->inputs()[0]);
        if (!is_priv_node(silu_mul, st, 2) || !is_op(silu_mul, typeid(Multiply)) ||
            silu_mul->inputs().size() != 2 || silu_mul->dtype() != bfloat16) {
          continue;
        }
        const array* silu_sig = nullptr;
        const array* conv_node = nullptr;
        for (int side = 0; side < 2; ++side) {
          const array* s = lookup(silu_mul->inputs()[side]);
          const array* c = lookup(silu_mul->inputs()[1 - side]);
          if (is_priv_node(s, st) && is_op(s, typeid(Sigmoid)) &&
              s->inputs().size() == 1 && c != nullptr &&
              s->inputs()[0].id() == c->id()) {
            silu_sig = s;
            conv_node = c;
            break;
          }
        }
        if (silu_sig == nullptr || conv_node == nullptr ||
            claimed.count(conv_node->id()) ||
            !is_op(conv_node, typeid(Convolution)) ||
            conv_node->primitive().stream() != st ||
            conv_node->inputs().size() != 2 ||
            conv_node->dtype() != bfloat16 ||
            use_cnt(*conv_node) != 2 ||
            !rope_norm_fold_node_private(*conv_node, 2)) {
          continue;
        }
        const auto [c_strides, c_pad_lo, c_pad_hi, c_kdil, c_idil, c_groups, c_flip] =
            static_cast<const Convolution&>(conv_node->primitive()).state();
        const array& conv_w = conv_node->inputs()[1];
        if (c_groups != static_cast<int>(conv_dim) || c_flip ||
            c_strides.size() != 1 || c_strides[0] != 1 ||
            c_pad_lo.size() != 1 || c_pad_lo[0] != 0 ||
            c_pad_hi.size() != 1 || c_pad_hi[0] != 0 ||
            c_kdil.size() != 1 || c_kdil[0] != 1 ||
            c_idil.size() != 1 || c_idil[0] != 1 ||
            conv_w.dtype() != bfloat16 || conv_w.ndim() != 3 ||
            conv_w.shape(0) != static_cast<int>(conv_dim) ||
            conv_w.shape(1) != 4 || conv_w.shape(2) != 1) {
          continue;
        }

        // Match Concatenate(conv_state[1,3,C], mixed_qkv[1,1,C], axis=1)
        // plus optional Slice(-3:) [-> Contiguous] for conv_state_out.
        const array* concat_node = lookup(conv_node->inputs()[0]);
        if (concat_node == nullptr || claimed.count(concat_node->id()) ||
            !is_op(concat_node, typeid(Concatenate)) ||
            concat_node->primitive().stream() != st ||
            concat_node->inputs().size() != 2 ||
            concat_node->dtype() != bfloat16 || concat_node->ndim() != 3 ||
            concat_node->shape(0) != 1 || concat_node->shape(1) != 4 ||
            concat_node->shape(2) != static_cast<int>(conv_dim)) {
          continue;
        }
        const int concat_axis =
            static_cast<const Concatenate&>(concat_node->primitive()).state();
        if (concat_axis != 1) {
          continue;
        }
        const array& conv_state = concat_node->inputs()[0];
        const array& mixed_qkv = concat_node->inputs()[1];
        if (conv_state.dtype() != bfloat16 || mixed_qkv.dtype() != bfloat16 ||
            conv_state.ndim() != 3 || mixed_qkv.ndim() != 3 ||
            conv_state.shape(0) != 1 || conv_state.shape(1) != 3 ||
            conv_state.shape(2) != static_cast<int>(conv_dim) ||
            mixed_qkv.shape(0) != 1 || mixed_qkv.shape(1) != 1 ||
            mixed_qkv.shape(2) != static_cast<int>(conv_dim)) {
          continue;
        }
        const size_t concat_uses = use_cnt(*concat_node);
        if (concat_uses != 1 && concat_uses != 2) {
          continue;
        }
        const bool skip_concat =
            rope_norm_fold_node_private(*concat_node, concat_uses);
        const array* cso_slice = nullptr;
        const array* cso_contig = nullptr;
        std::optional<array> conv_state_out;
        if (concat_uses == 2 && skip_concat) {
          auto* f2 = first_two_readers.find(concat_node->id());
          if (f2 == nullptr) {
            continue;
          }
          std::uintptr_t other_id =
              ((*f2)[0] == conv_node->id()) ? (*f2)[1] : (*f2)[0];
          auto* it_s = nodes.find(other_id);
          if (it_s == nullptr || *it_s == nullptr ||
              claimed.count((*it_s)->id()) || !is_op(*it_s, typeid(Slice)) ||
              (*it_s)->primitive().stream() != st ||
              (*it_s)->dtype() != bfloat16 || (*it_s)->ndim() != 3 ||
              (*it_s)->shape(0) != 1 || (*it_s)->shape(1) != 3 ||
              (*it_s)->shape(2) != static_cast<int>(conv_dim)) {
            continue;
          }
          const auto [sl_start, sl_end, sl_strides] =
              static_cast<const Slice&>((*it_s)->primitive()).state();
          if (sl_start.size() != 3 || sl_end.size() != 3 ||
              sl_strides.size() != 3 || sl_start[0] != 0 || sl_start[1] != 1 ||
              sl_start[2] != 0 || sl_end[0] != 1 || sl_end[1] != 4 ||
              sl_end[2] != static_cast<int>(conv_dim) ||
              sl_strides[0] != 1 || sl_strides[1] != 1 || sl_strides[2] != 1) {
            continue;
          }
          cso_slice = *it_s;
          const size_t sl_uses = use_cnt(*cso_slice);
          if (sl_uses == 1 && rope_norm_fold_node_private(*cso_slice, 1)) {
            auto* cit = consumer_of.find(cso_slice->id());
            if (cit != nullptr && *cit != nullptr &&
                !claimed.count((*cit)->id()) &&
                is_op(*cit, typeid(Contiguous)) &&
                (*cit)->primitive().stream() == st &&
                (*cit)->dtype() == bfloat16 &&
                (*cit)->shape() == cso_slice->shape()) {
              cso_contig = *cit;
              conv_state_out = *cso_contig;
            } else {
              conv_state_out = *cso_slice;
            }
          } else {
            conv_state_out = *cso_slice;
          }
        }

        // Match forward RMSNormGated(gdn_out, gate=z, silu|sigmoid).
        auto* norm_cit = consumer_of.find(gdn_out.id());
        if (norm_cit == nullptr || !is_priv_node(*norm_cit, st) ||
            !is_op(*norm_cit, typeid(fast::RMSNorm)) ||
            (*norm_cit)->inputs().size() != 2 ||
            (*norm_cit)->dtype() != bfloat16) {
          continue;
        }
        const array* norm_node = *norm_cit;
        const array& norm_w = norm_node->inputs()[1];
        if (norm_w.dtype() != bfloat16 || norm_w.ndim() != 1 ||
            norm_w.shape(0) != 128) {
          continue;
        }
        const float norm_eps =
            static_cast<const fast::RMSNorm&>(norm_node->primitive())
                .state()
                .second;
        std::vector<const array*> fwd_skips;
        fwd_skips.push_back(norm_node);
        const array* y_out_node = nullptr;
        array norm_gate(false);
        std::uintptr_t gate_owner_id = 0;
        bool sigmoid_gate = false;

        auto* after_norm_it = consumer_of.find(norm_node->id());
        if (after_norm_it == nullptr || *after_norm_it == nullptr ||
            claimed.count((*after_norm_it)->id()) ||
            (*after_norm_it)->primitive().stream() != st) {
          continue;
        }
        const array* after_norm = *after_norm_it;
        if (is_op(after_norm, typeid(AsType)) &&
            after_norm->dtype() == float32 &&
            is_priv_node(after_norm, st)) {
          fwd_skips.push_back(after_norm);
          auto* mul_it = consumer_of.find(after_norm->id());
          if (mul_it == nullptr || !is_priv_node(*mul_it, st) ||
              !is_op(*mul_it, typeid(Multiply)) ||
              (*mul_it)->inputs().size() != 2 ||
              (*mul_it)->dtype() != float32) {
            continue;
          }
          const array* mul_n = *mul_it;
          fwd_skips.push_back(mul_n);
          const array& other_ref = (mul_n->inputs()[0].id() == after_norm->id())
              ? mul_n->inputs()[1]
              : mul_n->inputs()[0];
          const array* other = lookup(other_ref);
          if (!is_priv_node(other, st)) {
            continue;
          }
          if (is_op(other, typeid(Sigmoid)) && other->inputs().size() == 1) {
            const array* z_cast = lookup(other->inputs()[0]);
            if (!is_priv_node(z_cast, st) || !is_op(z_cast, typeid(AsType)) ||
                z_cast->inputs().size() != 1 ||
                z_cast->inputs()[0].dtype() != bfloat16 ||
                z_cast->inputs()[0].shape() != gdn_out.shape()) {
              continue;
            }
            fwd_skips.push_back(z_cast);
            fwd_skips.push_back(other);
            norm_gate = z_cast->inputs()[0];
            gate_owner_id = z_cast->id();
            sigmoid_gate = true;
          } else if (is_op(other, typeid(Multiply)) &&
                     other->inputs().size() == 2) {
            const array* z_sig = nullptr;
            const array* z_cast = nullptr;
            for (int side = 0; side < 2; ++side) {
              const array* s = lookup(other->inputs()[side]);
              const array* zc = lookup(other->inputs()[1 - side]);
              if (is_priv_node(s, st) && is_op(s, typeid(Sigmoid)) &&
                  s->inputs().size() == 1 && zc != nullptr &&
                  s->inputs()[0].id() == zc->id() &&
                  is_op(zc, typeid(AsType)) && zc->inputs().size() == 1 &&
                  !claimed.count(zc->id()) && zc->primitive().stream() == st &&
                  use_cnt(*zc) == 2 && rope_norm_fold_node_private(*zc, 2) &&
                  zc->inputs()[0].dtype() == bfloat16 &&
                  zc->inputs()[0].shape() == gdn_out.shape()) {
                z_sig = s;
                z_cast = zc;
                break;
              }
            }
            if (z_sig == nullptr) {
              continue;
            }
            fwd_skips.push_back(z_cast);
            fwd_skips.push_back(z_sig);
            fwd_skips.push_back(other);
            norm_gate = z_cast->inputs()[0];
            gate_owner_id = z_cast->id();
            sigmoid_gate = false;
          } else {
            continue;
          }
          auto* cast_out_it = consumer_of.find(mul_n->id());
          if (cast_out_it == nullptr || *cast_out_it == nullptr ||
              claimed.count((*cast_out_it)->id()) ||
              !is_op(*cast_out_it, typeid(AsType)) ||
              (*cast_out_it)->primitive().stream() != st ||
              (*cast_out_it)->dtype() != bfloat16 ||
              (*cast_out_it)->shape() != gdn_out.shape()) {
            continue;
          }
          y_out_node = *cast_out_it;
        } else if (is_op(after_norm, typeid(Multiply)) &&
                   after_norm->inputs().size() == 2 &&
                   after_norm->dtype() == bfloat16 &&
                   after_norm->shape() == gdn_out.shape()) {
          const array& other_ref =
              (after_norm->inputs()[0].id() == norm_node->id())
                  ? after_norm->inputs()[1]
                  : after_norm->inputs()[0];
          const array* other = lookup(other_ref);
          if (!is_priv_node(other, st)) {
            continue;
          }
          if (is_op(other, typeid(Sigmoid)) && other->inputs().size() == 1 &&
              other->inputs()[0].dtype() == bfloat16 &&
              other->inputs()[0].shape() == gdn_out.shape()) {
            fwd_skips.push_back(other);
            norm_gate = other->inputs()[0];
            gate_owner_id = other->id();
            sigmoid_gate = true;
            y_out_node = after_norm;
          } else {
            continue;
          }
        } else {
          continue;
        }

        // Verify all external inputs are ready before y_out_node in execution
        // order (MLX tape executes from back to front: larger index runs first).
        const uint32_t* y_pos_p = pos_of.find(y_out_node->id());
        if (y_pos_p == nullptr) {
          continue;
        }
        const uint32_t y_pos = *y_pos_p;
        auto ready_before_y = [&](const array& dep) -> bool {
          if (const uint32_t* dp = pos_of.find(dep.id()); dp != nullptr) {
            return *dp > y_pos;
          }
          return true;
        };
        if (!ready_before_y(conv_state) || !ready_before_y(mixed_qkv) ||
            !ready_before_y(conv_w) || !ready_before_y(a_in) ||
            !ready_before_y(b_in) || !ready_before_y(A_log) ||
            !ready_before_y(dt_bias) || !ready_before_y(h0) ||
            !ready_before_y(norm_gate) || !ready_before_y(norm_w)) {
          continue;
        }
        // Verify neither hf_out nor conv_state_out is read before or at y_pos
        // (i.e. every tape reader executes strictly after y_out: rp < y_pos).
        auto readers_after_y = [&](const array& out_arr) -> bool {
          const size_t uc = use_cnt(out_arr);
          if (uc == 0) {
            return true;
          }
          if (uc <= 2) {
            auto* f2 = first_two_readers.find(out_arr.id());
            if (f2 == nullptr) return false;
            for (size_t ri = 0; ri < uc; ++ri) {
              const uint32_t* rp = pos_of.find((*f2)[ri]);
              if (rp == nullptr || *rp >= y_pos) return false;
            }
            return true;
          }
          for (uint32_t ti = y_pos; ti < static_cast<uint32_t>(tape.size()); ++ti) {
            for (const auto& inp : tape[ti].inputs()) {
              if (inp.id() == out_arr.id()) return false;
            }
          }
          return true;
        };
        if (!readers_after_y(hf_out) ||
            (conv_state_out && !readers_after_y(*conv_state_out))) {
          continue;
        }

        std::vector<std::pair<uint32_t, const array*>> all_skips;
        auto add_skip = [&](const array* n) {
          if (n == nullptr || n->id() == y_out_node->id()) {
            return;
          }
          if (const uint32_t* np = pos_of.find(n->id()); np != nullptr) {
            all_skips.emplace_back(*np, n);
          }
        };
        if (skip_concat) {
          add_skip(concat_node);
          add_skip(cso_slice);
          add_skip(cso_contig);
        }
        add_skip(conv_node);
        add_skip(silu_sig);
        add_skip(silu_mul);
        add_skip(split_node);
        add_skip(q_res);
        add_skip(q_rms);
        add_skip(q_bcast);
        add_skip(q_mul);
        add_skip(k_res);
        add_skip(k_rms);
        add_skip(k_bcast);
        add_skip(k_mul);
        add_skip(v_res);
        add_skip(&gdn);
        for (const array* fn : fwd_skips) {
          add_skip(fn);
        }
        // Sort in execution order (descending tape index).
        std::sort(
            all_skips.begin(),
            all_skips.end(),
            [](const auto& a, const auto& b) { return a.first > b.first; });
        all_skips.erase(
            std::unique(
                all_skips.begin(),
                all_skips.end(),
                [](const auto& a, const auto& b) {
                  return a.first == b.first;
                }),
            all_skips.end());

        std::vector<GdnEagerConvFold::ReplayStep> pre_replay;
        std::vector<array> post_skips;
        const size_t fi = state->gdn_conv_folds.size();
        for (const auto& [sp, sn] : all_skips) {
          if (sp > y_pos) {
            pre_replay.push_back(GdnEagerConvFold::ReplayStep{
                *sn, sn->primitive_ptr(), sn->inputs()});
          } else {
            post_skips.push_back(*sn);
          }
          state->gdn_conv_skip_roles.put_if_absent(sn->id(), fi);
          claimed.put_if_absent(sn->id(), 1);
          for (const auto& sib : sn->siblings()) {
            state->gdn_conv_skip_roles.put_if_absent(sib.id(), fi);
            claimed.put_if_absent(sib.id(), 1);
          }
        }
        state->gdn_conv_roles.put_if_absent(y_out_node->id(), fi);
        claimed.put_if_absent(y_out_node->id(), 1);
        state->gdn_conv_folds.push_back(GdnEagerConvFold{
            *y_out_node,
            hf_out,
            std::move(conv_state_out),
            conv_state,
            mixed_qkv,
            conv_w,
            a_in,
            b_in,
            A_log,
            dt_bias,
            h0,
            norm_gate,
            norm_w,
            hk,
            hv,
            key_dim,
            conv_dim,
            q_eps,
            q_scale,
            k_scale,
            norm_eps,
            sigmoid_gate,
            A_log.dtype() == float32,
            concat_node->id(),
            conv_node->id(),
            gdn.id(),
            norm_node->id(),
            gate_owner_id,
            std::move(pre_replay),
            std::move(post_skips),
            GdnEagerConvFold::State::pending});
      }
    }
  }
  // Eager RMSNorm + sigmoid/silu gate fold:
  //   out = AsType(bf16, Multiply(AsType(f32, fast::RMSNorm(x, w, eps)),
  //                               act(AsType(f32, gate))))
  // Placed before SwiGLU chain discovery so the SiLU branch is claimed as a
  // single FastNormGatedOnly(Apple)BF16 dispatch rather than a partial chain.
  // Default ON on 16-bit storage devices; MLX_OMARCHY_NORM_GATED_FUSE=0 disables.
  {
    const char* ng_env = omarchy::env_str("MLX_OMARCHY_NORM_GATED_FUSE");
    const bool ng_enabled =
        (ng_env == nullptr || ng_env[0] == '\0' ||
         std::strcmp(ng_env, "0") != 0);
    if (ng_enabled) {
      auto use_count = [&](const array& value) {
        auto* it = uses.find(value.id());
        return it == nullptr ? size_t{0} : *it;
      };
      for (const auto& out_node : tape) {
        if (!is_op(&out_node, typeid(AsType)) ||
            out_node.dtype() != bfloat16 ||
            claimed.count(out_node.id()) ||
            out_node.inputs().size() != 1 || out_node.ndim() == 0) {
          continue;
        }
        const array* mul = lookup(out_node.inputs()[0]);
        if (mul == nullptr || !is_op(mul, typeid(Multiply)) ||
            claimed.count(mul->id()) || mul->dtype() != float32 ||
            mul->inputs().size() != 2 || mul->shape() != out_node.shape() ||
            use_count(*mul) != 1 || !rope_norm_fold_node_private(*mul, 1)) {
          continue;
        }
        auto match_norm_side = [&](const array& ref,
                                   const array*& out_cast_norm,
                                   const array*& out_norm) -> bool {
          const array* cn = lookup(ref);
          if (cn == nullptr || !is_op(cn, typeid(AsType)) ||
              claimed.count(cn->id()) || cn->dtype() != float32 ||
              cn->inputs().size() != 1 || cn->shape() != mul->shape() ||
              use_count(*cn) != 1 || !rope_norm_fold_node_private(*cn, 1)) {
            return false;
          }
          const array* nm = lookup(cn->inputs()[0]);
          if (nm == nullptr || !is_op(nm, typeid(fast::RMSNorm)) ||
              claimed.count(nm->id()) || nm->dtype() != bfloat16 ||
              nm->inputs().size() != 2 || nm->shape() != mul->shape() ||
              use_count(*nm) != 1 || !rope_norm_fold_node_private(*nm, 1)) {
            return false;
          }
          if (nm->inputs()[0].dtype() != bfloat16 ||
              nm->inputs()[1].dtype() != bfloat16 ||
              nm->inputs()[0].shape() != nm->shape()) {
            return false;
          }
          const int64_t row_length = nm->shape(-1);
          if (row_length <= 0 ||
              (nm->inputs()[1].size() != 1 &&
               nm->inputs()[1].size() != static_cast<size_t>(row_length))) {
            return false;
          }
          out_cast_norm = cn;
          out_norm = nm;
          return true;
        };
        auto match_gate_side = [&](const array& ref,
                                   bool& out_sigmoid_only,
                                   const array*& out_cast_gate,
                                   const array*& out_sig,
                                   const array*& out_silu_mul) -> bool {
          const array* node = lookup(ref);
          if (node == nullptr || claimed.count(node->id()) ||
              node->dtype() != float32 || node->shape() != mul->shape() ||
              use_count(*node) != 1 ||
              !rope_norm_fold_node_private(*node, 1)) {
            return false;
          }
          if (is_op(node, typeid(Sigmoid)) && node->inputs().size() == 1) {
            const array* cg = lookup(node->inputs()[0]);
            if (cg == nullptr || !is_op(cg, typeid(AsType)) ||
                claimed.count(cg->id()) || cg->dtype() != float32 ||
                cg->inputs().size() != 1 || cg->shape() != mul->shape() ||
                cg->inputs()[0].dtype() != bfloat16 ||
                cg->inputs()[0].shape() != mul->shape() ||
                use_count(*cg) != 1 || !rope_norm_fold_node_private(*cg, 1)) {
              return false;
            }
            out_sigmoid_only = true;
            out_cast_gate = cg;
            out_sig = node;
            out_silu_mul = nullptr;
            return true;
          }
          if (is_op(node, typeid(Multiply)) && node->inputs().size() == 2) {
            const array* a = lookup(node->inputs()[0]);
            const array* b = lookup(node->inputs()[1]);
            const array* sig = is_op(a, typeid(Sigmoid))
                ? a
                : (is_op(b, typeid(Sigmoid)) ? b : nullptr);
            if (sig == nullptr || claimed.count(sig->id()) ||
                sig->inputs().size() != 1 || sig->shape() != mul->shape() ||
                use_count(*sig) != 1 ||
                !rope_norm_fold_node_private(*sig, 1)) {
              return false;
            }
            const array& other =
                (sig == a) ? node->inputs()[1] : node->inputs()[0];
            if (other.id() != sig->inputs()[0].id()) {
              return false;
            }
            const array* cg = lookup(other);
            if (cg == nullptr || !is_op(cg, typeid(AsType)) ||
                claimed.count(cg->id()) || cg->dtype() != float32 ||
                cg->inputs().size() != 1 || cg->shape() != mul->shape() ||
                cg->inputs()[0].dtype() != bfloat16 ||
                cg->inputs()[0].shape() != mul->shape() ||
                use_count(*cg) != 2 || !rope_norm_fold_node_private(*cg, 2)) {
              return false;
            }
            out_sigmoid_only = false;
            out_cast_gate = cg;
            out_sig = sig;
            out_silu_mul = node;
            return true;
          }
          return false;
        };
        const array* cast_norm = nullptr;
        const array* norm = nullptr;
        const array* cast_gate = nullptr;
        const array* sig = nullptr;
        const array* silu_mul = nullptr;
        bool sigmoid_only = true;
        bool matched = false;
        if (match_norm_side(mul->inputs()[0], cast_norm, norm) &&
            match_gate_side(
                mul->inputs()[1], sigmoid_only, cast_gate, sig, silu_mul)) {
          matched = true;
        } else if (
            match_norm_side(mul->inputs()[1], cast_norm, norm) &&
            match_gate_side(
                mul->inputs()[0], sigmoid_only, cast_gate, sig, silu_mul)) {
          matched = true;
        }
        if (!matched) {
          continue;
        }
        const Stream& st = out_node.primitive().stream();
        if (mul->primitive().stream() != st ||
            cast_norm->primitive().stream() != st ||
            norm->primitive().stream() != st ||
            cast_gate->primitive().stream() != st ||
            sig->primitive().stream() != st ||
            (silu_mul != nullptr && silu_mul->primitive().stream() != st)) {
          continue;
        }
        const Device* dev = stream_device(out_node);
        if (dev == nullptr ||
            !dev->capabilities().storage_buffer_16bit_access ||
            !dev->capabilities().shader_int16) {
          continue;
        }
        const float eps =
            static_cast<const fast::RMSNorm&>(norm->primitive()).state().second;
        std::vector<NormGatedFold::ReplayStep> replay;
        replay.push_back(NormGatedFold::ReplayStep{
            *norm, norm->primitive_ptr(), norm->inputs(), 1});
        replay.push_back(NormGatedFold::ReplayStep{
            *cast_norm, cast_norm->primitive_ptr(), cast_norm->inputs(), 1});
        replay.push_back(NormGatedFold::ReplayStep{
            *cast_gate,
            cast_gate->primitive_ptr(),
            cast_gate->inputs(),
            sigmoid_only ? size_t{1} : size_t{2}});
        replay.push_back(NormGatedFold::ReplayStep{
            *sig, sig->primitive_ptr(), sig->inputs(), 1});
        if (silu_mul != nullptr) {
          replay.push_back(NormGatedFold::ReplayStep{
              *silu_mul, silu_mul->primitive_ptr(), silu_mul->inputs(), 1});
        }
        replay.push_back(NormGatedFold::ReplayStep{
            *mul, mul->primitive_ptr(), mul->inputs(), 1});
        const size_t fi = state->norm_gated_folds.size();
        for (const auto& step : replay) {
          state->norm_gated_skip_roles.put_if_absent(step.node.id(), fi);
          claimed.put_if_absent(step.node.id(), 1);
        }
        state->norm_gated_roles.put_if_absent(out_node.id(), fi);
        claimed.put_if_absent(out_node.id(), 1);
        state->norm_gated_folds.push_back(NormGatedFold{
            out_node,
            norm->inputs()[0],
            norm->inputs()[1],
            cast_gate->inputs()[0],
            norm->id(),
            cast_gate->id(),
            eps,
            sigmoid_only,
            std::move(replay),
            NormGatedFold::State::pending});
      }
    }
  }
  // Swiglu chains planned for the GEMV store epilogue fold: the gate
  // and up leaves plus the tail array the fold will store into.
  struct SwigluPlan {
    std::uintptr_t gate_id;
    std::uintptr_t up_id;
    std::uintptr_t sigmoid_id;
    std::uintptr_t inner_id;
    array out;
  };
  std::vector<SwigluPlan> swiglu_plans;
  const bool swiglu_scan_trace =
      omarchy::env_str("MLX_OMARCHY_SWIGLU_TRACE") != nullptr;
  for (const auto& tail : tape) {
    if (!is_op(&tail, typeid(Multiply)) || tail.inputs().size() != 2 ||
        claimed.count(tail.id())) {
      continue;
    }
    const array* left = lookup(tail.inputs()[0]);
    const array* right = lookup(tail.inputs()[1]);
    const array* inner = is_op(left, typeid(Multiply)) ? left :
        (is_op(right, typeid(Multiply)) ? right : nullptr);
    if (swiglu_scan_trace) {
      const char* ln = left && left->has_primitive()
          ? left->primitive().name()
          : "<none>";
      const char* rn = right && right->has_primitive()
          ? right->primitive().name()
          : "<none>";
      std::fprintf(
          stderr,
          "[swiglu-scan] mul in0=%s in1=%s inner=%s uses_i=%zu\n",
          ln,
          rn,
          inner ? "mul" : "none",
          inner ? uses[inner->id()] : 0ul);
    }
    if (!inner || inner->inputs().size() != 2 || uses[inner->id()] != 1) {
      continue;
    }
    const array* inner_left = lookup(inner->inputs()[0]);
    const array* inner_right = lookup(inner->inputs()[1]);
    const array* sigmoid = is_op(inner_left, typeid(Sigmoid)) ? inner_left :
        (is_op(inner_right, typeid(Sigmoid)) ? inner_right : nullptr);
    if (swiglu_scan_trace) {
      const char* iln = inner_left && inner_left->has_primitive()
          ? inner_left->primitive().name()
          : "<none>";
      const char* irn = inner_right && inner_right->has_primitive()
          ? inner_right->primitive().name()
          : "<none>";
      std::fprintf(
          stderr,
          "[swiglu-scan]   inner in0=%s in1=%s sig=%s uses_s=%zu\n",
          iln,
          irn,
          sigmoid ? "sig" : "none",
          sigmoid ? uses[sigmoid->id()] : 0ul);
    }
    if (!sigmoid || sigmoid->inputs().size() != 1 ||
        uses[sigmoid->id()] != 1) {
      continue;
    }
    const array* up = inner == left ? right : left;
    const array& gate = sigmoid == inner_left ? inner->inputs()[1]
                                               : inner->inputs()[0];
    if (gate.id() != sigmoid->inputs()[0].id() ||
        tail.dtype() != inner->dtype() || tail.dtype() != sigmoid->dtype() ||
        tail.primitive().stream() != inner->primitive().stream() ||
        tail.primitive().stream() != sigmoid->primitive().stream() ||
        claimed.count(inner->id()) || claimed.count(sigmoid->id())) {
      continue;
    }
    const Device* dev = stream_device(tail);
    if (up != nullptr && dev != nullptr && tail.dtype() != float32 &&
        (fused_gemv_swiglu_enabled(*dev) ||
         (tail.dtype() == bfloat16 && tail.ndim() >= 2 &&
          is_op(&gate, typeid(QuantizedMatmul)) && is_op(up, typeid(QuantizedMatmul)) &&
          sg8_swiglu_enabled(dev->hardware_capabilities().device_name, tail.shape(-2),
                             tail.shape(-1), gate.inputs()[0].shape(-1))))) {
      swiglu_plans.push_back(SwigluPlan{
          gate.id(), up->id(), sigmoid->id(), inner->id(), tail});
    }
    const auto group = tail.id();
    state->roles.emplace(
        sigmoid->id(), EagerRole{group, EagerStep::sigmoid});
    state->roles.emplace(
        inner->id(), EagerRole{group, EagerStep::gate_mul});
    state->roles.emplace(
        tail.id(), EagerRole{group, EagerStep::output_mul});
    claimed.put_if_absent(sigmoid->id(), 1);
    claimed.put_if_absent(inner->id(), 1);
    claimed.put_if_absent(tail.id(), 1);
  }
  // Final-logit softcap: tail = Multiply(Tanh(Divide(x, c)), c). Three
  // elementwise dispatches on the vocab row fold to one chain program;
  // the interpreter runs the same `lhs / rhs`, `tanh(lhs)` and
  // `lhs * rhs` expressions the unfused kernels do, so the fold is
  // bit-identical. float32 only: unfused bf16 dispatches round per
  // dispatch while the chain computes in registers, which would change
  // the bits. The two caps are scalar leaves, so a single logits row
  // plus both scalars fits kMaxChainLeaves.
  {
    const char* softcap_env = omarchy::env_str("MLX_OMARCHY_SOFTCAP_CHAIN");
    const bool softcap_enabled =
        (softcap_env == nullptr || softcap_env[0] == '\0' ||
         std::strcmp(softcap_env, "0") != 0);
    if (softcap_enabled) {
      for (const auto& tail : tape) {
        if (!is_op(&tail, typeid(Multiply)) || tail.inputs().size() != 2 ||
            claimed.count(tail.id()) || tail.dtype() != float32) {
          continue;
        }
        const array* left = lookup(tail.inputs()[0]);
        const array* right = lookup(tail.inputs()[1]);
        const array* tanh_node = is_op(left, typeid(Tanh)) ? left :
            (is_op(right, typeid(Tanh)) ? right : nullptr);
        if (!tanh_node || tanh_node->inputs().size() != 1 ||
            uses[tanh_node->id()] != 1 || claimed.count(tanh_node->id()) ||
            tanh_node->dtype() != float32 ||
            tanh_node->primitive().stream() != tail.primitive().stream()) {
          continue;
        }
        const array& cap_out =
            tanh_node == left ? tail.inputs()[1] : tail.inputs()[0];
        const array* div_node = lookup(tanh_node->inputs()[0]);
        if (!is_op(div_node, typeid(Divide)) || div_node->inputs().size() != 2 ||
            uses[div_node->id()] != 1 || claimed.count(div_node->id()) ||
            div_node->dtype() != float32 ||
            div_node->primitive().stream() != tail.primitive().stream()) {
          continue;
        }
        // x / c: the dividend is any leaf; the divisor is a scalar that
        // holds the same value as the multiply's other operand — the
        // one softcap constant, reached as one array or two.
        const array& cap_in = div_node->inputs()[1];
        const array& logits = div_node->inputs()[0];
        if (cap_in.id() == logits.id() ||
            !host_f32_scalar_equal(cap_in, cap_out)) {
          continue;
        }
        const auto group = tail.id();
        // lazy_interior: the single-use checks above make both interior
        // members tape-private, so the dispatch keeps their values in
        // registers and leaves every binding slot for leaves (a chain
        // with materialized intermediates may only carry two leaves —
        // this motif needs three).
        state->roles.emplace(
            div_node->id(),
            EagerRole{group, EagerStep::sigmoid, /*lazy_interior=*/true});
        state->roles.emplace(
            tanh_node->id(),
            EagerRole{group, EagerStep::gate_mul, /*lazy_interior=*/true});
        state->roles.emplace(
            tail.id(), EagerRole{group, EagerStep::output_mul});
        claimed.put_if_absent(div_node->id(), 1);
        claimed.put_if_absent(tanh_node->id(), 1);
        claimed.put_if_absent(tail.id(), 1);
      }
    }
  }
  // Out-gate prologue plans: tail = Multiply(Sigmoid(gate), out) whose
  // sigmoid the tail alone reads and whose own single consumer is a
  // QuantizedMatmul (the group attach below verifies both). The group
  // dispatch rebuilds tail's value per workgroup with the elementwise
  // arithmetic and rounding, so the sigmoid and multiply dispatches the
  // pattern would create are deleted. Roles are registered only when a
  // group actually adopts the plan; otherwise every node evaluates
  // ordinarily.
  std::unordered_map<std::uintptr_t, OutgatePlan> outgate_plans;
  const char* outgate_raw = omarchy::env_str("MLX_OMARCHY_OUTGATE_FOLD");
  const bool outgate_explicit_on =
      outgate_raw != nullptr && outgate_raw[0] != '\0' &&
      !(outgate_raw[0] == '0' && outgate_raw[1] == '\0');
  const bool outgate_on = outgate_fold_enabled();
  for (const auto& tail : tape) {
    if (!outgate_on || !is_op(&tail, typeid(Multiply)) ||
        tail.inputs().size() != 2 ||
        claimed.count(tail.id()) || uses[tail.id()] != 1 ||
        tail.dtype() == float32) {
      continue;
    }
    if (!outgate_explicit_on) {
      if (const Device* td = stream_device(tail);
          td != nullptr && sdpa_outgate_enabled(td->capabilities())) {
        // Defer this tail to the SDPA out-gate epilogue. The defer must
        // see the same head_dim bound the epilogue resolution does
        // (RADV GFX1201: HD=256 only) — otherwise a tail whose SDPA
        // keeps the old route loses this fold for nothing. Unwind the
        // non-sigmoid operand's view chain to its SDPA node for the
        // width; tails that do not reach an admitted SDPA keep the
        // fold.
        int tail_hd = -1;
        const array* node = nullptr;
        for (const array& in : tail.inputs()) {
          const array* cand = lookup(in);
          if (cand != nullptr && is_op(cand, typeid(Sigmoid))) {
            continue;
          }
          node = cand;
          break;
        }
        int hops = 0;
        while (node != nullptr && node->inputs().size() == 1 &&
               (is_op(node, typeid(Reshape)) ||
                is_op(node, typeid(Transpose))) &&
               ++hops <= 4) {
          node = &node->inputs()[0];
        }
        if (node != nullptr &&
            is_op(node, typeid(fast::ScaledDotProductAttention)) &&
            node->ndim() == 4) {
          tail_hd = node->shape(3);
        }
        if (sdpa_outgate_route_enabled(td->capabilities(), tail_hd)) {
          continue;
        }
      }
    }
    const array* left = lookup(tail.inputs()[0]);
    const array* right = lookup(tail.inputs()[1]);
    const array* sigmoid = is_op(left, typeid(Sigmoid)) ? left
        : (is_op(right, typeid(Sigmoid)) ? right : nullptr);
    if (!sigmoid || sigmoid->inputs().size() != 1 ||
        uses[sigmoid->id()] != 1 || claimed.count(sigmoid->id()) ||
        tail.dtype() != sigmoid->dtype() ||
        tail.primitive().stream() != sigmoid->primitive().stream()) {
      continue;
    }
    const array& out = sigmoid == left ? tail.inputs()[1] : tail.inputs()[0];
    if (out.id() == sigmoid->inputs()[0].id()) {
      continue;  // x * sigmoid(x) is silu, not an out-gate product
    }
    outgate_plans.emplace(
        tail.id(),
        OutgatePlan{sigmoid->inputs()[0], out, tail, sigmoid->id()});
    claimed.put_if_absent(sigmoid->id(), 1);
    claimed.put_if_absent(tail.id(), 1);
  }
  for (size_t i = 1; i < tape.size(); ++i) {
    const array& first = tape[i - 1];
    const array& second = tape[i];
    if (!is_op(&first, typeid(SliceUpdate)) ||
        !is_op(&second, typeid(SliceUpdate)) ||
        first.inputs().size() != 2 || second.inputs().size() != 2 ||
        first.dtype() != second.dtype() ||
        (first.dtype() != float16 && first.dtype() != bfloat16) ||
        first.shape() != second.shape() ||
        first.inputs()[0].shape() != second.inputs()[0].shape() ||
        first.inputs()[1].shape() != second.inputs()[1].shape() ||
        first.primitive().stream() != second.primitive().stream() ||
        static_cast<const SliceUpdate&>(first.primitive()).state() !=
            static_cast<const SliceUpdate&>(second.primitive()).state() ||
        std::get<0>(static_cast<const SliceUpdate&>(first.primitive()).state()) !=
            SliceUpdate::None ||
        claimed.count(first.id()) || claimed.count(second.id())) {
      continue;
    }
    size_t index = state->slice_update_pairs.size();
    state->slice_update_roles.put_if_absent(first.id(), index);
    state->slice_update_roles.put_if_absent(second.id(), index);
    state->slice_update_pairs.emplace_back(first, second);
    claimed.put_if_absent(first.id(), 1);
    claimed.put_if_absent(second.id(), 1);
    ++i;
  }

  // GDN decode in_proj_a/b prologue fold (MLX_OMARCHY_GDN_INPROJ_BA_FOLD=1):
  // claim single-consumer Q4/g64 affine QuantizedMatmul nodes producing a and b
  // for fast::GdnConvDeltaUpdate before GEMV grouping when the coalesced Sg32
  // kernel is eligible, so the tiny [Hv, Hv] in_proj_a/b dispatches fold into
  // idle Phase-1 subgroups 12/13 (zero extra barriers, zero extra shared mem)
  // and leave [in_proj_qkv, in_proj_z] as a clean balanced 2-member pair.
  if (gdn_inproj_ba_fold_enabled()) {
    const char* gdn_coal_env = omarchy::env_str("MLX_OMARCHY_GDN_COALESCED");
    const bool gdn_coal_set =
        gdn_coal_env != nullptr && gdn_coal_env[0] != '\0';
    constexpr VkSubgroupFeatureFlags kGdnSgFeatures =
        VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
        VK_SUBGROUP_FEATURE_SHUFFLE_BIT |
        VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT;
    for (const auto& gdn : tape) {
      if (!is_op(&gdn, typeid(fast::GdnConvDeltaUpdate)) ||
          gdn.inputs().size() != 10 || claimed.count(gdn.id())) {
        continue;
      }
      const auto& stream = gdn.primitive().stream();
      if (stream.device.type != mlx::core::Device::gpu) {
        continue;
      }
      const auto& gdn_in_x = gdn.inputs()[1];
      const auto& gdn_in_w = gdn.inputs()[2];
      const auto& gdn_in_a = gdn.inputs()[3];
      if (gdn_in_x.ndim() != 3 || gdn_in_x.shape(0) != 1 ||
          gdn_in_w.ndim() < 2 || gdn_in_w.shape(1) != 4 ||
          gdn_in_a.ndim() != 3) {
        continue;
      }
      const auto& gdn_prim =
          static_cast<const fast::GdnConvDeltaUpdate&>(gdn.primitive());
      const int gdn_hv = gdn_in_a.shape(2);
      const int gdn_hk = gdn_prim.key_dim() / 128;
      const bool a_log_f32 = gdn.inputs()[5].dtype() == float32;
      auto& dev = device(stream.device.index);
      const auto& caps = dev.capabilities();
      // RADV equal-head is measured for the decode dispatch itself but
      // not for this fold, so ba_fold keeps the prior hk != hv admission
      // on RADV until measured (explicit env still opts in).
      const bool gdn_coal_want = gdn_coal_set
          ? (std::strcmp(gdn_coal_env, "0") != 0)
          : (a_log_f32 ? omarchy::gdn_conv_coalesced_f32a_default(caps.device_name)
                       : omarchy::gdn_conv_coalesced_default(
                             caps.device_name, gdn_hk, gdn_hv) &&
                             (caps.device_name.find("RADV GFX1201") ==
                                  std::string::npos ||
                              gdn_hk != gdn_hv));
      if (!gdn_coal_want ||
          (caps.subgroup_size != 32u &&
           caps.subgroup_size_32_admitted_max_wg < 1024u) ||
          (caps.subgroup_operations & kGdnSgFeatures) != kGdnSgFeatures ||
          caps.max_compute_work_group_invocations < 1024u ||
          caps.max_compute_work_group_size[0] < 1024u ||
          dev.compute().binding_limit() < 18u) {
        continue;
      }
      const array* a_node = lookup(gdn.inputs()[3]);
      const array* b_node = lookup(gdn.inputs()[4]);
      if (a_node == nullptr || b_node == nullptr || a_node == b_node ||
          !is_op(a_node, typeid(QuantizedMatmul)) ||
          !is_op(b_node, typeid(QuantizedMatmul)) ||
          a_node->inputs().size() != 4 || b_node->inputs().size() != 4 ||
          claimed.count(a_node->id()) || claimed.count(b_node->id()) ||
          uses[a_node->id()] != 1 || uses[b_node->id()] != 1 ||
          a_node->dtype() != bfloat16 || b_node->dtype() != bfloat16 ||
          a_node->primitive().stream() != stream ||
          b_node->primitive().stream() != stream) {
        continue;
      }
      auto [a_gs, a_bits, a_mode, a_tr] =
          static_cast<const QuantizedMatmul&>(a_node->primitive()).state();
      auto [b_gs, b_bits, b_mode, b_tr] =
          static_cast<const QuantizedMatmul&>(b_node->primitive()).state();
      if (a_mode != QuantizationMode::Affine || !a_tr || a_bits != 4 ||
          a_gs != 64 || b_mode != QuantizationMode::Affine || !b_tr ||
          b_bits != 4 || b_gs != 64) {
        continue;
      }
      const array& x = a_node->inputs()[0];
      if (b_node->inputs()[0].id() != x.id() || x.dtype() != bfloat16 ||
          x.ndim() < 2 || x.shape(-2) != 1 ||
          x.size() != static_cast<size_t>(x.shape(-1))) {
        continue;
      }
      const int64_t k = x.shape(-1);
      const array& w_a = a_node->inputs()[1];
      const array& s_a = a_node->inputs()[2];
      const array& bi_a = a_node->inputs()[3];
      const array& w_b = b_node->inputs()[1];
      const array& s_b = b_node->inputs()[2];
      const array& bi_b = b_node->inputs()[3];
      if (lookup(w_a) || lookup(s_a) || lookup(bi_a) || lookup(w_b) ||
          lookup(s_b) || lookup(bi_b) ||
          w_a.ndim() != 2 || w_b.ndim() != 2 ||
          s_a.ndim() != 2 || bi_a.ndim() != 2 ||
          s_b.ndim() != 2 || bi_b.ndim() != 2 ||
          w_a.dtype() != uint32 || w_b.dtype() != uint32) {
        continue;
      }
      const int64_t hv = w_a.shape(0);
      if (k <= 0 || (k % 512) != 0 || hv <= 0 || (hv % 8) != 0 ||
          hv != gdn_hv || w_b.shape(0) != hv || w_a.shape(1) != k / 8 ||
          w_b.shape(1) != k / 8 || s_a.shape(0) != hv ||
          s_a.shape(1) != k / 64 || bi_a.shape(0) != hv ||
          bi_a.shape(1) != k / 64 || s_b.shape(0) != hv ||
          s_b.shape(1) != k / 64 || bi_b.shape(0) != hv ||
          bi_b.shape(1) != k / 64 || s_a.dtype() != bfloat16 ||
          bi_a.dtype() != bfloat16 || s_b.dtype() != bfloat16 ||
          bi_b.dtype() != bfloat16 ||
          a_node->size() != static_cast<size_t>(hv) ||
          b_node->size() != static_cast<size_t>(hv)) {
        continue;
      }
      const size_t idx = state->gdn_ba_folds.size();
      state->gdn_ba_skip_roles.put_if_absent(a_node->id(), idx);
      state->gdn_ba_skip_roles.put_if_absent(b_node->id(), idx);
      state->gdn_ba_roles.put_if_absent(gdn.id(), idx);
      for (const auto& sib : gdn.siblings()) {
        state->gdn_ba_roles.put_if_absent(sib.id(), idx);
      }
      claimed.put_if_absent(a_node->id(), 1);
      claimed.put_if_absent(b_node->id(), 1);
      state->gdn_ba_folds.push_back(GdnInProjBaFold{
          GdnInProjBaPlan{
              x, w_a, s_a, bi_a, w_b, s_b, bi_b,
              static_cast<uint32_t>(k), static_cast<uint32_t>(hv)},
          *a_node, a_node->primitive_ptr(), a_node->inputs(),
          *b_node, b_node->primitive_ptr(), b_node->inputs(),
          GdnInProjBaFold::State::pending});
    }
  }

  // Decode GEMV groups (per node: MLX_OMARCHY_FUSED_GEMV for the device
  // that executes the node; the trio plan below does not depend on it). Candidates: affine transposed 4-bit/group-64
  // QuantizedMatmul nodes whose x is a single row and whose weight,
  // scale, and bias inputs were evaluated before this eval began (the
  // group dispatches when its FIRST member evaluates, so a later
  // member's inputs must already be readable). Nodes sharing one x form
  // groups of up to kQmmVecMultiWeights in tape order. A member's Add
  // epilogue is the Add that is the node's only consumer, same dtype
  // and size; its other operand may be any array that is ready when the
  // group dispatches (checked then, refused otherwise). A group of one
  // member without an epilogue gains nothing and is not planned.
  static thread_local TapeIndex<std::vector<const array*>> by_x;
  by_x.prepare(tape.size());
  std::vector<std::uintptr_t> x_order;
  for (const auto& node : tape) {
    if (!is_op(&node, typeid(QuantizedMatmul)) ||
        node.inputs().size() != 4 || claimed.count(node.id()) ||
        !(node_gemv_enabled(node) || node_epilogue_gemv_enabled(node))) {
      continue;
    }
    auto [group_size, bits, mode, transpose] =
        static_cast<const QuantizedMatmul&>(node.primitive()).state();
    if (mode != QuantizationMode::Affine || !transpose || bits != 4 ||
        group_size != 64 || lookup(node.inputs()[1]) ||
        lookup(node.inputs()[2]) || lookup(node.inputs()[3])) {
      continue;
    }
    const array& x = node.inputs()[0];
    if (x.ndim() < 2 || x.shape(-2) < 1 ||
        x.shape(-2) > 8 ||
        x.size() !=
            static_cast<size_t>(x.shape(-2)) *
                static_cast<size_t>(x.shape(-1))) {
      continue;
    }
    if (x.shape(-2) > 1 && !gemv_token_multi_enabled(*stream_device(node))) {
      continue;
    }
    // The multi-token Add epilogue fold has one deterministic divergence
    // on the AGX subgroup column (k=896 n=512 tokens=16, one element);
    // until root-caused the token route plans WITHOUT epilogues and the
    // residual/bias adds ride their separate eager dispatches. The fold
    // stays reachable for bisection via MLX_OMARCHY_QMM_VEC_TOKEN_FOLD=1.
    auto& group_list = by_x[x.id()];
    if (group_list.empty()) {
      x_order.push_back(x.id());
    }
    group_list.push_back(&node);
  }
  const char* swiglu_pair_env =
      omarchy::env_str("MLX_OMARCHY_SWIGLU_PAIR_EXTRACT");
  const bool swiglu_pair_extract_enabled =
      swiglu_pair_env == nullptr || swiglu_pair_env[0] == '\0' ||
      std::strcmp(swiglu_pair_env, "0") != 0;
  for (auto x_id : x_order) {
    const auto& raw_nodes = *by_x.find(x_id);
    auto plan_it = outgate_plans.find(x_id);
    bool x_has_plan = plan_it != outgate_plans.end();
    // Token rows share the single-token group planner; the out-gate
    // prologue is the one fold the token column does not carry, so a
    // multi-row x never adopts an outgate plan (a dispatch-time refusal
    // after adoption is fatal by contract).
    const int x_rows =
        raw_nodes.empty() ? 1 : raw_nodes.front()->inputs()[0].shape(-2);
    if (x_rows > 1) {
      x_has_plan = false;
    }
    // On RADV GFX1201, single-token F16 GemvGroups route through 512-lane
    // R2S16W2 kernels (wave-tail imbalance on 56 CUs, e.g. gx=64/176/192) or
    // fall back to 27.4 KiB R2S8W2 on unaligned N (e.g. Qwen1.5-MoE router
    // N=60 + shared_expert_gate N=1). Keeping single-token F16 projections
    // unfused routes every projection to the wave-balanced 128-lane
    // QmmVecQ4WordSubgroupF16R2S4W2 (and lm_head to R2S32W2), while leaving
    // swiglu_plans intact so GatherQmmQ4W2R2S8SwigluF16 stays fused.
    if (x_rows == 1 && !raw_nodes.empty() &&
        raw_nodes.front()->dtype() == float16) {
      const Device* d = stream_device(*raw_nodes.front());
      if (d != nullptr &&
          qmm_f16_gemv_unfused_default(d->capabilities().device_name)) {
        continue;
      }
    }
    // Extract SwiGLU (gate, up) pairs out of 3+-way shared-input GEMV windows
    // (e.g., shared_expert_gate [N=1] + gate_proj [N=512] + up_proj [N=512] in
    // shared-expert MoE blocks) so the SwiGLU store-epilogue fold attaches
    // across all chips (M1-M6) while the remaining projection(s) stay normal.
    std::vector<const array*> extracted_rem;
    const std::vector<const array*>* nodes_ptr = &raw_nodes;
    if (swiglu_pair_extract_enabled && x_rows == 1 && !x_has_plan &&
        raw_nodes.size() >= 3 && !swiglu_plans.empty()) {
      std::vector<bool> taken(raw_nodes.size(), false);
      bool any_taken = false;
      for (const auto& sp : swiglu_plans) {
        size_t gi_pos = raw_nodes.size();
        size_t ui_pos = raw_nodes.size();
        for (size_t k = 0; k < raw_nodes.size(); ++k) {
          if (taken[k]) continue;
          if (raw_nodes[k]->id() == sp.gate_id) gi_pos = k;
          if (raw_nodes[k]->id() == sp.up_id) ui_pos = k;
        }
        if (gi_pos == raw_nodes.size() || ui_pos == raw_nodes.size() ||
            gi_pos == ui_pos) {
          continue;
        }
        const array* gnode = raw_nodes[gi_pos];
        const array* unode = raw_nodes[ui_pos];
        if (gnode->dtype() != bfloat16 && gnode->dtype() != float16) {
          continue;
        }
        if (gnode->dtype() != unode->dtype() ||
            gnode->primitive().stream() != unode->primitive().stream() ||
            gnode->inputs()[1].shape(0) != unode->inputs()[1].shape(0)) {
          continue;
        }
        auto* gu = uses.find(gnode->id());
        auto* uu = uses.find(unode->id());
        if (gu == nullptr || *gu != 2 || uu == nullptr || *uu != 1) {
          continue;
        }
        const Device* gdev = stream_device(*gnode);
        if (gdev == nullptr || !fused_gemv_swiglu_enabled(*gdev)) {
          continue;
        }
        taken[gi_pos] = true;
        taken[ui_pos] = true;
        any_taken = true;
        GemvGroup pair;
        pair.members.push_back(GemvFusionMember{*gnode, std::nullopt, std::nullopt});
        pair.members.push_back(GemvFusionMember{*unode, std::nullopt, std::nullopt});
        const size_t pair_index = state->gemv_groups.size();
        state->gemv_roles.put_if_absent(gnode->id(), pair_index);
        state->gemv_roles.put_if_absent(unode->id(), pair_index);
        claimed.put_if_absent(gnode->id(), 1);
        claimed.put_if_absent(unode->id(), 1);
        state->gemv_groups.push_back(std::move(pair));
      }
      if (any_taken) {
        extracted_rem.reserve(raw_nodes.size());
        for (size_t k = 0; k < raw_nodes.size(); ++k) {
          if (!taken[k]) {
            extracted_rem.push_back(raw_nodes[k]);
          }
        }
        nodes_ptr = &extracted_rem;
      }
    }
    const auto& nodes = *nodes_ptr;
    // The multi-token Add epilogue fold has one deterministic divergence
    // on the AGX subgroup column (k=896 n=512 tokens=16, one element);
    // until root-caused the token route plans WITHOUT epilogues and the
    // residual/bias adds ride their separate eager dispatches. The fold
    // stays reachable for bisection via MLX_OMARCHY_QMM_VEC_TOKEN_FOLD=1.
    const char* token_fold_env =
        x_rows > 1 ? omarchy::env_str("MLX_OMARCHY_QMM_VEC_TOKEN_FOLD") : nullptr;
    const bool fold_ok =
        x_rows == 1 ||
        (token_fold_env != nullptr && std::strcmp(token_fold_env, "0") != 0);
    for (size_t start = 0; start < nodes.size();
         start += kQmmVecMultiWeights) {
      GemvGroup group;
      bool worth = x_has_plan && start == 0;
      for (size_t i = start; i < nodes.size() && i < start + kQmmVecMultiWeights;
           ++i) {
        const array& node = *nodes[i];
        GemvFusionMember member{node, std::nullopt, std::nullopt};
        if (auto* uses_p = uses.find(node.id());
            uses_p != nullptr && *uses_p == 1) {
          if (auto* consumer = consumer_of.find(node.id())) {
          const array* add = *consumer;
          if (fold_ok && is_op(add, typeid(Add)) &&
              add->inputs().size() == 2 &&
              add->dtype() == node.dtype() &&
              add->size() == node.size() &&
              add->primitive().stream() == node.primitive().stream() &&
              !claimed.count(add->id())) {
            const array* other = add->inputs()[0].id() == node.id()
                ? &add->inputs()[1]
                : &add->inputs()[0];
            const array* other_node = lookup(*other);
            // A bias arrives as Broadcast(bias) to the row's rank, a
            // view that adds no elements at one row (and only repeats
            // the n-vector across token rows at x_rows > 1); it sits in
            // the tape after the member in eval order, so read the bias
            // itself.
            if (is_op(other_node, typeid(Broadcast)) &&
                other_node->inputs().size() == 1 &&
                other_node->inputs()[0].size() *
                        static_cast<size_t>(x_rows) ==
                    node.size() &&
                other_node->size() == node.size() &&
                other_node->inputs()[0].dtype() == other_node->dtype()) {
              other = &other_node->inputs()[0];
              other_node = lookup(*other);
            }
            if (other->id() != node.id() &&
                (!other_node ||
                 other_node->primitive().stream() ==
                     node.primitive().stream())) {
              member.epilogue = *add;
              member.addend = *other;
            }
          }
          }
        }
        worth = worth || member.epilogue.has_value();
        group.members.push_back(std::move(member));
      }
      // Epilogue-only route (device.h gemv_epilogue_only_part): general
      // multi-member folds and epilogue-free singles keep their
      // per-node path; single-member Add-epilogue groups plan, plus
      // balanced bf16 groups on G14C unless MLX_OMARCHY_FUSED_GEMV is
      // explicitly set to 0: balanced 3-member QKV, and balanced
      // 2-member pairs (MLP gate/up, and the two pairs a 4-member GDN
      // in_proj window [6144, 2048, 16, 16] splits into).
      bool balanced_qkv = false;
      std::vector<GemvGroup> pair_groups;
      if (!node_gemv_enabled(*nodes[start]) && x_rows == 1 &&
          group.members.size() >= 2) {
        bool epilogue_free = true;
        bool all_bf16 = true;
        for (const auto& m : group.members) {
          epilogue_free = epilogue_free && !m.epilogue;
          all_bf16 = all_bf16 && m.node.dtype() == bfloat16;
        }
        const Device* d = stream_device(*nodes[start]);
        if (d != nullptr && epilogue_free && all_bf16 &&
            gemv_balanced_qkv_route_enabled(d->capabilities().device_name)) {
          std::vector<int64_t> widths;
          widths.reserve(group.members.size());
          for (const auto& m : group.members) {
            widths.push_back(m.node.inputs()[1].shape(0));
          }
          balanced_qkv = group.members.size() == 3 &&
              gemv_balanced_qkv_widths_ok(widths);
          if (!balanced_qkv) {
            // Width order before pairing: members sharing one x are
            // hazard-free siblings, so the window can be reordered to
            // sit like-sized members adjacent. A tape order such as
            // [2048, 16, 16, 6144] otherwise tests (2048,16) and
            // (16,6144), refuses both, and leaves the GDN in_proj
            // window unfused.
            std::stable_sort(
                group.members.begin(), group.members.end(),
                [](const GemvFusionMember& a, const GemvFusionMember& b) {
                  return a.node.inputs()[1].shape(0) >
                      b.node.inputs()[1].shape(0);
                });
            widths.clear();
            for (const auto& m : group.members) {
              widths.push_back(m.node.inputs()[1].shape(0));
            }
            // Split-pair admission: each consecutive member pair whose
            // widths sit within a 4:1 ratio plans as its own dispatch,
            // so an asymmetric window never folds as one group while
            // its balanced pairs still fuse (members outside a passing
            // pair stay on the per-node path).
            for (size_t p = 0; p + 1 < group.members.size(); ) {
              if (!gemv_balanced_pair_widths_ok(widths[p], widths[p + 1])) {
                ++p;
                continue;
              }
              GemvGroup pair;
              pair.members.push_back(std::move(group.members[p]));
              pair.members.push_back(std::move(group.members[p + 1]));
              pair_groups.push_back(std::move(pair));
              p += 2;
            }
          }
        }
      }
      if (!node_gemv_enabled(*nodes[start]) && !balanced_qkv &&
          pair_groups.empty() &&
          (group.members.size() != 1 || !group.members[0].epilogue)) {
        continue;
      }
      if (!pair_groups.empty()) {
        for (auto& pair : pair_groups) {
          const size_t pair_index = state->gemv_groups.size();
          for (const auto& member : pair.members) {
            state->gemv_roles.put_if_absent(member.node.id(), pair_index);
            claimed.put_if_absent(member.node.id(), 1);
          }
          state->gemv_groups.push_back(std::move(pair));
        }
        continue;
      }
      if (group.members.size() < 2 && !worth) {
        continue;
      }
      if (worth && start == 0 && x_has_plan) {
        group.outgate = std::move(plan_it->second);
      }
      size_t index = state->gemv_groups.size();
      for (const auto& member : group.members) {
        state->gemv_roles.put_if_absent(member.node.id(), index);
        claimed.put_if_absent(member.node.id(), 1);
        if (member.epilogue) {
          state->gemv_roles.put_if_absent(member.epilogue->id(), index);
          claimed.put_if_absent(member.epilogue->id(), 1);
        }
      }
      state->gemv_groups.push_back(std::move(group));
    }
  }
  // Out-gate attach validation. A group carrying a plan keeps it only
  // when the gate's only reader is the plan's sigmoid and out's only
  // reader the deleted multiply, and the folding producers share the
  // member stream. The sigmoid and multiply nodes then map to the
  // group as skip roles — true exactly when the group dispatched, so a
  // failed contract drops them back onto the ordinary path and the
  // multiply materializes x as before. (EagerRole.group carries the
  // gemv-group index for skip roles.)
  for (size_t gi = 0; gi < state->gemv_groups.size(); ++gi) {
    auto& group = state->gemv_groups[gi];
    if (!group.outgate) {
      continue;
    }
    OutgatePlan& plan = *group.outgate;
    auto gate_node = lookup(plan.gate);
    auto out_node = lookup(plan.out);
    const Stream& member_stream = group.members[0].node.primitive().stream();
    bool streams_ok =
        (!gate_node ||
         gate_node->primitive().stream() == member_stream) &&
        (!out_node || out_node->primitive().stream() == member_stream);
    if (!streams_ok || uses[plan.gate.id()] != 1 ||
        uses[plan.out.id()] != 1) {
      group.outgate.reset();
      continue;
    }
    // Everything the dispatch will check must be decided here: after
    // adoption the deleted nodes never evaluate, so a dispatch-time
    // refusal would leave their product unmaterialized. Whole-dense on
    // the two vectors is implied for tape-produced inputs (fresh whole
    // buffers, offset 0, row-contiguous) and the dispatch re-checks it;
    // the only genuinely open condition, input_ready, is guaranteed by
    // same-stream tape ordering.
    auto& encoder = get_command_encoder(member_stream);
    const auto& caps = encoder.device().capabilities();
    bool subgroup_ready =
        (caps.subgroup_size == 32u || caps.subgroup_size_32_wide_admitted ||
         caps.subgroup_size_32_admitted_max_wg >= 256u) &&
        (caps.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0;
    // The group dispatch refuses every group while the Q4 word path is off
    // (MLX_OMARCHY_QMM_VEC_Q4_WORD=0); adopting the fold then would leave the
    // deleted product unmaterialized.
    if (plan.x.dtype() != bfloat16 || !subgroup_ready ||
        !qmm_vec_q4_word_enabled() ||
        encoder.device().compute().binding_limit() <
            kQmmVecMultiBindings + 3 ||
        plan.gate.dtype() != plan.x.dtype() ||
        plan.out.dtype() != plan.x.dtype() ||
        plan.x.ndim() < 2 || plan.x.shape(-2) != 1) {
      group.outgate.reset();
      continue;
    }
    state->roles.emplace(
        plan.sigmoid_id, EagerRole{gi, EagerStep::skip});
    state->roles.emplace(plan.x.id(), EagerRole{gi, EagerStep::skip});
    claimed.put_if_absent(plan.sigmoid_id, 1);
    claimed.put_if_absent(plan.x.id(), 1);
  }
  // SwiGLU store epilogue fold. When a planned group is exactly the
  // gate and up projections of a planned swiglu chain — two members,
  // no Add epilogues, equal lengths, f16/bf16 — the group's dispatch
  // computes both dots per workgroup and stores only silu(gate) * up.
  // The gate leaf is read by the chain's sigmoid AND gate multiply,
  // the up leaf by the tail multiply; when those are each leaf's ONLY
  // readers, aliasing both projections onto the product is safe and
  // the chain's three nodes move to the group's roles: the first
  // member's eval fires the one dispatch and the standalone swiglu
  // dispatch never exists. Any runtime contract failure un-plans the
  // whole group onto the per-node path.
  if (omarchy::env_str("MLX_OMARCHY_SWIGLU_TRACE") != nullptr) {
    std::fprintf(
        stderr,
        "[swiglu-attach] plans=%zu groups=%zu\n",
        swiglu_plans.size(),
        state->gemv_groups.size());
  }
  if (!swiglu_plans.empty()) {
    // O(1) reader verification using first_two_readers recorded during the
    // initial tape pass (eliminates the prior O(G * P * N) full-tape scans).
    auto only_one_reader = [&](std::uintptr_t leaf, std::uintptr_t want) {
      auto* count = uses.find(leaf);
      if (count == nullptr || *count != 1) {
        return false;
      }
      auto* readers = first_two_readers.find(leaf);
      return readers != nullptr && (*readers)[0] == want;
    };
    auto only_two_readers =
        [&](std::uintptr_t leaf, std::uintptr_t w0, std::uintptr_t w1) {
          auto* count = uses.find(leaf);
          if (count == nullptr || *count != 2) {
            return false;
          }
          auto* readers = first_two_readers.find(leaf);
          if (readers == nullptr) {
            return false;
          }
          const std::uintptr_t r0 = (*readers)[0];
          const std::uintptr_t r1 = (*readers)[1];
          return (r0 == w0 && r1 == w1) || (r0 == w1 && r1 == w0);
        };
    {
      auto lookup_id = [&](std::uintptr_t id) -> const array* {
        auto* entry = nodes.find(id);
        return entry == nullptr ? nullptr : *entry;
      };
      for (const auto& plan : swiglu_plans) {
        const Device* dev = stream_device(plan.out);
        if (plan.out.dtype() != bfloat16 || plan.out.ndim() < 2 || dev == nullptr ||
            state->gemv_roles.find(plan.out.id()) != nullptr) {
          continue;
        }
        const Stream stream = plan.out.primitive().stream();
        auto eligible_projection = [&](const array* node) {
          if (!is_op(node, typeid(QuantizedMatmul)) ||
              node->primitive().stream() != stream || node->inputs().size() != 4 ||
              node->shape() != plan.out.shape() || node->dtype() != bfloat16 ||
              claimed.count(node->id()) || state->gemv_roles.find(node->id()) != nullptr) {
            return false;
          }
          const auto [group, bits, mode, transpose] =
              static_cast<const QuantizedMatmul&>(node->primitive()).state();
          const auto& in = node->inputs();
          return group == 64 && bits == 4 && mode == QuantizationMode::Affine && transpose &&
              in[1].dtype() == uint32 &&
              in[1].shape() == Shape{plan.out.shape(-1), in[0].shape(-1) / 8} &&
              in[2].dtype() == bfloat16 &&
              in[2].shape() == Shape{plan.out.shape(-1), in[0].shape(-1) / 64} &&
              in[3].dtype() == bfloat16 && in[3].shape() == in[2].shape() &&
              !lookup(in[1]) && !lookup(in[2]) && !lookup(in[3]);
        };
        const array* gate = lookup_id(plan.gate_id);
        const array* up = lookup_id(plan.up_id);
        const array* sig = lookup_id(plan.sigmoid_id);
        const array* inner = lookup_id(plan.inner_id);
        if (!eligible_projection(gate) || !eligible_projection(up) || !sig || !inner ||
            !only_two_readers(plan.gate_id, plan.sigmoid_id, plan.inner_id) ||
            !only_one_reader(plan.up_id, plan.out.id()) ||
            !rope_norm_fold_node_private(*gate, 2) || !rope_norm_fold_node_private(*up, 1) ||
            !rope_norm_fold_node_private(*sig, 1) || !rope_norm_fold_node_private(*inner, 1)) {
          continue;
        }
        const array& x = gate->inputs()[0];
        if (x.id() != up->inputs()[0].id() || x.dtype() != bfloat16 ||
            !(x.ndim() == 2 || (x.ndim() == 3 && x.shape(0) == 1)) ||
            !sg8_swiglu_enabled(dev->hardware_capabilities().device_name, x.shape(-2),
                                plan.out.shape(-1), x.shape(-1)) ||
            plan.out.size() > std::numeric_limits<uint32_t>::max()) {
          continue;
        }
        const size_t fi = state->gather_swiglu_folds.size();
        std::vector<GatherQmmSwigluFold::ReplayStep> replay;
        replay.reserve(4);
        for (const array* step : {gate, up, sig, inner}) {
          replay.push_back({*step, step->primitive_ptr(), step->inputs()});
          state->roles.erase(step->id());
          state->gather_swiglu_skip_roles.put_if_absent(step->id(), fi);
          claimed.put_if_absent(step->id(), 1);
        }
        state->roles.erase(plan.out.id());
        state->gather_swiglu_roles.put_if_absent(plan.out.id(), fi);
        state->gather_swiglu_folds.push_back(GatherQmmSwigluFold{
            plan.out, x, gate->inputs()[1], gate->inputs()[2], gate->inputs()[3],
            up->inputs()[1], up->inputs()[2], up->inputs()[3], std::nullopt, std::nullopt,
            0, static_cast<uint32_t>(plan.out.shape(-1)), static_cast<uint32_t>(x.shape(-1)),
            false, std::move(replay)});
      }
    }
    const bool swiglu_trace =
        omarchy::env_str("MLX_OMARCHY_SWIGLU_TRACE") != nullptr;
    for (size_t gi = 0; gi < state->gemv_groups.size(); ++gi) {
      auto& group = state->gemv_groups[gi];
      if (swiglu_trace) {
        std::fprintf(
            stderr,
            "[swiglu-attach] group %zu members=%zu ep0=%d ep1=%d f32=%d\n",
            gi,
            group.members.size(),
            static_cast<int>(group.members[0].epilogue.has_value()),
            group.members.size() > 1
                ? static_cast<int>(group.members[1].epilogue.has_value())
                : -1,
            static_cast<int>(
                group.members[0].node.dtype() == float32));
      }
      if (group.members.size() != 2 || group.members[0].epilogue ||
          group.members[1].epilogue ||
          group.members[0].node.dtype() == float32) {
        continue;
      }
      const std::uintptr_t gate_id = group.members[0].node.id();
      const std::uintptr_t up_id = group.members[1].node.id();
      if (group.members[0].node.inputs()[1].shape(0) !=
          group.members[1].node.inputs()[1].shape(0)) {
        if (swiglu_trace) {
          std::fprintf(stderr, "[swiglu-attach] group %zu n-mismatch\n", gi);
        }
        continue;
      }
      for (const auto& plan : swiglu_plans) {
        // The tape may hold the up projection before the gate one.
        // Weight slot 0 must be the gate for the epilogue's silu, so a
        // swapped group is reordered; the per-slot binding/output
        // wiring is positional, which makes the swap a no-op for the
        // plain multi-weight path.
        bool straight = plan.gate_id == gate_id && plan.up_id == up_id;
        bool swapped = plan.gate_id == up_id && plan.up_id == gate_id;
        if (!straight && !swapped) {
          continue;
        }
        bool gate_ok = only_two_readers(
            plan.gate_id, plan.sigmoid_id, plan.inner_id);
        bool up_ok = only_one_reader(plan.up_id, plan.out.id());
        if (swiglu_trace) {
          std::fprintf(
              stderr,
              "[swiglu-attach] group %zu id-match straight=%d swapped=%d "
              "gate_readers=%d up_readers=%d\n",
              gi,
              static_cast<int>(straight),
              static_cast<int>(swapped),
              static_cast<int>(gate_ok),
              static_cast<int>(up_ok));
        }
        if (!gate_ok || !up_ok) {
          continue;
        }
        if (swapped) {
          std::swap(group.members[0], group.members[1]);
        }
        group.swiglu_out = plan.out;
        for (std::uintptr_t id :
             {plan.sigmoid_id, plan.inner_id, plan.out.id()}) {
          state->roles.erase(id);
          state->gemv_roles.put_if_absent(id, gi);
        }
        break;
      }
    }
    // MoE GatherQMM(gate) + GatherQMM(up) + SwiGLU fusion
    // (GatherQmmQ4W2R2S8SwigluBF16): replaces 2 GatherQMM dispatches +
    // SwigluBF16 + serial barrier (+ broadcast lhs copies) with 1 dispatch.
    const char* gsw_env = omarchy::env_str("MLX_OMARCHY_GATHER_QMM_SWIGLU");
    const bool gsw_enabled =
        (gsw_env == nullptr || gsw_env[0] == '\0' ||
         std::strcmp(gsw_env, "0") != 0);
    if (gsw_enabled) {
      auto is_const_zero_lhs = [&](const array& a, const array*& out_arange) -> bool {
        out_arange = nullptr;
        const array* cur = &a;
        for (int hop = 0; hop < 4; ++hop) {
          const array* tn = lookup(*cur);
          if (tn == nullptr) {
            return false;
          }
          if (is_op(tn, typeid(Broadcast)) || is_op(tn, typeid(Reshape)) ||
              is_op(tn, typeid(ExpandDims))) {
            if (tn->inputs().size() != 1) {
              return false;
            }
            cur = &tn->inputs()[0];
            continue;
          }
          if (is_op(tn, typeid(Arange)) && tn->dtype() == uint32 &&
              tn->size() == 1) {
            const auto [st, sp, step] =
                static_cast<const Arange&>(tn->primitive()).state();
            if (st == 0.0) {
              out_arange = tn;
              return true;
            }
          }
          return false;
        }
        return false;
      };

      // Content-identity for lhs index producers: walk the same
      // elementwise-free view chain (Broadcast/Reshape/ExpandDims) on
      // both sides and accept when the leaf producers are the same op
      // with identical parameters (Arange state, Scalars, etc). The
      // decode path builds gate/up lhs as two equal Arange objects
      // whose array ids differ, so an id-equality check would reject
      // a semantically identical pair.
      auto lhs_same = [&](const array& a, const array& b) -> bool {
        const array* ca = &a;
        const array* cb = &b;
        for (int hop = 0; hop < 8; ++hop) {
          if (ca->id() == cb->id()) {
            return true;
          }
          const array* ta = lookup(*ca);
          const array* tb = lookup(*cb);
          if (ta == nullptr || tb == nullptr) {
            return false;
          }
          if (typeid(ta->primitive()) != typeid(tb->primitive())) {
            return false;
          }
          if (ta->inputs().size() != tb->inputs().size()) {
            return false;
          }
          if (is_op(ta, typeid(Broadcast)) || is_op(ta, typeid(Reshape)) ||
              is_op(ta, typeid(ExpandDims))) {
            if (ta->inputs().size() != 1) {
              return false;
            }
            ca = &ta->inputs()[0];
            cb = &tb->inputs()[0];
            continue;
          }
          if (is_op(ta, typeid(Arange)) && ta->dtype() == uint32) {
            const auto [sa, ea, da] =
                static_cast<const Arange&>(ta->primitive()).state();
            const auto [sb, eb, db] =
                static_cast<const Arange&>(tb->primitive()).state();
            return sa == sb && ea == eb && da == db;
          }
          return false;
        }
        return false;
      };
      for (const auto& plan : swiglu_plans) {
        if (state->gemv_roles.find(plan.out.id()) != nullptr ||
            state->gather_swiglu_roles.find(plan.out.id()) != nullptr ||
            (plan.out.dtype() != bfloat16 && plan.out.dtype() != float16)) {
          continue;
        }
        const Dtype swiglu_dt = plan.out.dtype();
        auto lookup_id = [&](std::uintptr_t id) -> const array* {
          auto* it = nodes.find(id);
          return it == nullptr ? nullptr : *it;
        };
        const array* gate = lookup_id(plan.gate_id);
        const array* up = lookup_id(plan.up_id);
        const array* sig = lookup_id(plan.sigmoid_id);
        const array* inner = lookup_id(plan.inner_id);
        if (gate == nullptr || up == nullptr || sig == nullptr ||
            inner == nullptr || !is_op(gate, typeid(GatherQMM)) ||
            !is_op(up, typeid(GatherQMM)) || claimed.count(gate->id()) ||
            claimed.count(up->id()) || gate->dtype() != swiglu_dt ||
            up->dtype() != swiglu_dt || gate->inputs().size() != 6 ||
            up->inputs().size() != 6) {
          continue;
        }
        if (!only_two_readers(plan.gate_id, plan.sigmoid_id, plan.inner_id) ||
            !only_one_reader(plan.up_id, plan.out.id()) ||
            !rope_norm_fold_node_private(*gate, 2) ||
            !rope_norm_fold_node_private(*up, 1)) {
          continue;
        }
        const auto [g_gs, g_bits, g_mode, g_tr, g_ls, g_rs] =
            static_cast<const GatherQMM&>(gate->primitive()).state();
        const auto [u_gs, u_bits, u_mode, u_tr, u_ls, u_rs] =
            static_cast<const GatherQMM&>(up->primitive()).state();
        if (g_mode != QuantizationMode::Affine ||
            u_mode != QuantizationMode::Affine || g_bits != 4 || u_bits != 4 ||
            g_gs != 64 || u_gs != 64 || !g_tr || !u_tr) {
          continue;
        }
        const array& x = gate->inputs()[0];
        if (x.id() != up->inputs()[0].id() || x.dtype() != swiglu_dt ||
            x.ndim() < 2 || x.shape(-2) != 1) {
          continue;
        }
        const array& gate_w = gate->inputs()[1];
        const array& gate_s = gate->inputs()[2];
        const array& gate_b = gate->inputs()[3];
        const array& lhs_g = gate->inputs()[4];
        const array& rhs = gate->inputs()[5];
        const array& up_w = up->inputs()[1];
        const array& up_s = up->inputs()[2];
        const array& up_b = up->inputs()[3];
        const array& lhs_u = up->inputs()[4];
        if (rhs.id() != up->inputs()[5].id() || rhs.dtype() != uint32 ||
            lhs_g.dtype() != uint32 || lhs_u.dtype() != uint32 ||
            gate_s.dtype() != swiglu_dt || gate_b.dtype() != swiglu_dt ||
            up_s.dtype() != swiglu_dt || up_b.dtype() != swiglu_dt ||
            gate->shape() != up->shape() || gate->shape() != plan.out.shape()) {
          continue;
        }
        const array* arange_g = nullptr;
        const array* arange_u = nullptr;
        const bool const_zero_lhs =
            is_const_zero_lhs(lhs_g, arange_g) &&
            is_const_zero_lhs(lhs_u, arange_u);
        // f16 folds only lhs pairs that are provably identical in
        // content (const-zero decode lhs, or two equal Arange leaves):
        // the eager f16 gather for a distinct index array picks a
        // different kernel family whose reduction order does not match
        // this kernel, so folding those would not be bit-exact. bf16
        // keeps the existing identical-lhs form.
        if (!const_zero_lhs &&
            (swiglu_dt == float16 ? !lhs_same(lhs_g, lhs_u)
                                  : lhs_g.id() != lhs_u.id())) {
          continue;
        }
        const int64_t k_dim = x.shape(-1);
        const int64_t n_dim = gate->shape(-1);
        const int64_t index_count = rhs.size();
        if (k_dim < 64 || (k_dim % 64) != 0 || n_dim < 8 || (n_dim % 8) != 0 ||
            index_count < 1 ||
            static_cast<int64_t>(gate->size()) != index_count * n_dim) {
          continue;
        }
        const Device* dev = stream_device(plan.out);
        if (dev == nullptr) {
          continue;
        }
        auto& mut_dev = device(plan.out.primitive().stream().device.index);
        const auto& caps = dev->capabilities();
        if (!omarchy::gather_qmm_sub_default_part(caps.device_name, caps.driver_sha) ||
            !caps.storage_buffer_16bit_access || !caps.shader_int16 ||
            (caps.subgroup_size != 32u &&
             caps.subgroup_size_32_admitted_max_wg < 256u) ||
            (caps.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) == 0u ||
            caps.max_compute_work_group_invocations < 256u ||
            caps.max_compute_work_group_size[0] < 256u ||
            mut_dev.compute().binding_limit() < 10u) {
          continue;
        }
        // Yield sorted-expert prefill (right_sorted == true) to the tiled
        // cooperative-matrix GatherQMM prefill routes (16x16x16 on G17C and
        // RADV GFX1201; 8x8x8 bf16 on G16S) whenever those routes will admit
        // the pair. Running the 1-row decode GEMV GatherQmmQ4W2R2S8Swiglu*
        // over sorted prefill rows bypasses hardware matrix tiles and slows
        // Qwen1.5-MoE pf2048 by ~1.68x on RX 9070.
        // MLX_OMARCHY_GATHER_QMM_SWIGLU_PREFILL=1 forces the decode fold even
        // during sorted prefill for A/B bisection.
        const char* gsw_pf_env =
            omarchy::env_str("MLX_OMARCHY_GATHER_QMM_SWIGLU_PREFILL");
        const bool gsw_force_prefill =
            gsw_pf_env != nullptr && gsw_pf_env[0] != '\0' &&
            std::strcmp(gsw_pf_env, "0") != 0;
        if (g_rs && u_rs && !gsw_force_prefill) {
          size_t tile_experts = 1;
          for (int axis = 0; axis + 2 < gate_w.ndim(); ++axis) {
            tile_experts *= static_cast<size_t>(gate_w.shape(axis));
          }
          const char* direct_env =
              omarchy::env_str("MLX_OMARCHY_GATHER_QMM_DIRECT");
          const char* tile_env =
              omarchy::env_str("MLX_OMARCHY_GATHER_QMM_TILE");
          const char* cm16_env =
              omarchy::env_str("MLX_OMARCHY_GATHER_QMM_COOPMAT16");
          const bool direct_ok =
              direct_env == nullptr || direct_env[0] != '0';
          const bool tile_disabled =
              tile_env != nullptr && tile_env[0] == '0';
          const bool cm16_forced = cm16_env != nullptr &&
              cm16_env[0] != '\0' && cm16_env[0] != '0';
          const bool cm16_rows = cm16_forced
              ? (index_count >= 16)
              : (index_count >= 64 &&
                 static_cast<size_t>(index_count) >=
                     omarchy::gather_qmm_tile_coopmat16_affine_min_rows_per_expert(
                         caps.device_name) *
                         tile_experts);
          constexpr uint32_t kTileCm16SharedBytes =
              (64u * 32u + 32u * 64u) * 2u + 4u * 16u * 16u * 4u + 64u * 4u;
          bool cm16_dtype_ok = false;
          if (swiglu_dt == float16) {
            cm16_dtype_ok = caps.shader_float16 && caps.vulkan_memory_model &&
                omarchy::cooperative_matrix_advertises(
                    caps.cooperative_matrix_shapes,
                    omarchy::matmul_direct_coopmat_shape_c16(
                        omarchy::CoopmatType::Float16));
          }
#ifdef MLX_OMARCHY_BF16_DIRECT
          else if (swiglu_dt == bfloat16) {
            cm16_dtype_ok = (n_dim % 64) == 0 && caps.cooperative_matrix_bf16 &&
                omarchy::cooperative_matrix_advertises(
                    caps.cooperative_matrix_shapes,
                    omarchy::qmm_prefill_coopmat16_bf16_shape());
          }
#endif
          const bool cm16_will_run = direct_ok && cm16_rows &&
              (cm16_forced || !tile_disabled) &&
              omarchy::gather_qmm_tile_coopmat16_default_part(
                  caps.device_name) &&
              cm16_dtype_ok &&
              (caps.subgroup_size == 32u ||
               caps.subgroup_size_32_admitted_max_wg >= 128u) &&
              caps.max_compute_shared_memory_size >= kTileCm16SharedBytes;
          bool cm8_will_run = false;
          bool cm8_dtype_ok = false;
          if (swiglu_dt == float16) {
            cm8_dtype_ok =
                caps.shader_float16 && caps.cooperative_matrix_f16_8;
          }
#ifdef MLX_OMARCHY_BF16_DIRECT
          else if (swiglu_dt == bfloat16) {
            cm8_dtype_ok = caps.cooperative_matrix_bf16_8;
          }
#endif
          if (!cm16_will_run && direct_ok && cm8_dtype_ok &&
              (n_dim % 64) == 0) {
            const char* cm8_env =
                omarchy::env_str("MLX_OMARCHY_GATHER_QMM_COOPMAT8");
            const bool cm8_forced = cm8_env != nullptr &&
                cm8_env[0] != '\0' && cm8_env[0] != '0';
            const bool cm8_rows = cm8_forced
                ? (index_count >= 16)
                : (index_count >= 64 &&
                   static_cast<size_t>(index_count) >=
                       omarchy::gather_qmm_tile_coopmat8_min_rows_per_expert(
                           caps.device_name) *
                           tile_experts);
            constexpr uint32_t kTileCm8SharedBytes =
                (32u * 5u + 128u * 5u) * 16u + 4u * 64u * 4u + 32u * 8u;
            cm8_will_run = cm8_rows && (cm8_forced || !tile_disabled) &&
                (swiglu_dt == float16
                     ? omarchy::gather_qmm_tile_coopmat8_f16_default_part(
                           caps.device_name)
                     : omarchy::gather_qmm_tile_coopmat8_default_part(
                           caps.device_name)) &&
                (caps.subgroup_size == 32u ||
                 caps.subgroup_size_32_admitted_max_wg >= 128u) &&
                caps.max_compute_shared_memory_size >= kTileCm8SharedBytes;
          }
          if (cm16_will_run || cm8_will_run) {
            continue;
          }
        }
        // Build replay steps in tape order (optional private const-zero lhs
        // chain first, then gate/up GatherQMM, Sigmoid, inner Multiply).
        std::vector<GatherQmmSwigluFold::ReplayStep> replay;
        auto maybe_skip_const_zero_chain = [&](const array& leaf_lhs) {
          std::vector<const array*> chain;
          const array* cur = &leaf_lhs;
          for (int hop = 0; hop < 4; ++hop) {
            const array* tn = lookup(*cur);
            if (tn == nullptr || claimed.count(tn->id())) {
              return;
            }
            auto* uc = uses.find(tn->id());
            if (uc == nullptr || *uc != 1 ||
                !rope_norm_fold_node_private(*tn, 1)) {
              return;
            }
            chain.push_back(tn);
            if (is_op(tn, typeid(Arange))) {
              for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
                replay.push_back({**it, (*it)->primitive_ptr(), (*it)->inputs()});
              }
              return;
            }
            if (tn->inputs().size() != 1) {
              return;
            }
            cur = &tn->inputs()[0];
          }
        };
        if (const_zero_lhs) {
          maybe_skip_const_zero_chain(lhs_g);
          if (lhs_u.id() != lhs_g.id()) {
            maybe_skip_const_zero_chain(lhs_u);
          }
        }
        auto g_pos = find_tape_pos(gate->id(), key_id_map);
        auto u_pos = find_tape_pos(up->id(), key_id_map);
        if (g_pos && u_pos && *u_pos < *g_pos) {
          replay.push_back({*up, up->primitive_ptr(), up->inputs()});
          replay.push_back({*gate, gate->primitive_ptr(), gate->inputs()});
        } else {
          replay.push_back({*gate, gate->primitive_ptr(), gate->inputs()});
          replay.push_back({*up, up->primitive_ptr(), up->inputs()});
        }
        replay.push_back({*sig, sig->primitive_ptr(), sig->inputs()});
        replay.push_back({*inner, inner->primitive_ptr(), inner->inputs()});

        const size_t fi = state->gather_swiglu_folds.size();
        for (std::uintptr_t id :
             {plan.sigmoid_id, plan.inner_id, plan.out.id()}) {
          state->roles.erase(id);
        }
        for (const auto& step : replay) {
          state->gather_swiglu_skip_roles.put_if_absent(step.node.id(), fi);
          claimed.put_if_absent(step.node.id(), 1);
        }
        state->gather_swiglu_roles.put_if_absent(plan.out.id(), fi);
        claimed.put_if_absent(plan.out.id(), 1);
        state->gather_swiglu_folds.push_back(GatherQmmSwigluFold{
            plan.out,
            x,
            gate_w,
            gate_s,
            gate_b,
            up_w,
            up_s,
            up_b,
            const_zero_lhs ? std::optional<array>{} : std::optional<array>{lhs_g},
            rhs,
            static_cast<uint32_t>(index_count),
            static_cast<uint32_t>(n_dim),
            static_cast<uint32_t>(k_dim),
            const_zero_lhs,
            std::move(replay),
            GatherQmmSwigluFold::State::pending});
      }
    }
  }
  // Approximate GeGLU epilogue attachment on 2-member bf16 decode GEMV groups:
  //   gate = QMM(x, W_gate), up = QMM(x, W_up)
  //   out  = ((0.5 * gate) * (1.0 + tanh(c_sqrt2pi * (gate + c_cubic * gate^3)))) * up
  // Fuses gate_proj + up_proj + all 9 GeGLU ops into ONE paired GEMV dispatch
  // (QmmVecQ4Swiglu / QmmVecQ4Multi with flags bit 25, 0-ULP bit-identical).
  // Default ON; MLX_OMARCHY_QMM_GEGLU_FUSION=0 disables. The newer
  // clipped GELU graph (e.g. Gemma4) is separately opt-in.
  {
    const bool clipped_enabled = omarchy::env_flag("MLX_OMARCHY_QMM_GEGLU_CLIP");
    const char* qg_env = omarchy::env_str("MLX_OMARCHY_QMM_GEGLU_FUSION");
    const bool qg_enabled =
        (qg_env == nullptr || qg_env[0] == '\0' || std::strcmp(qg_env, "0") != 0);
    if (qg_enabled && !state->gemv_groups.empty()) {
      auto use_count = [&](const array& value) {
        auto* it = uses.find(value.id());
        return it == nullptr ? size_t{0} : *it;
      };
      auto read_bf16_scalar = [&](const array& ref, float& out_val) -> bool {
        const array* src = &ref;
        if (const array* n = lookup(ref);
            n != nullptr && is_op(n, typeid(Broadcast)) &&
            n->inputs().size() == 1) {
          src = &n->inputs()[0];
        }
        if (src->size() != 1 || src->has_primitive() ||
            src->data_shared_ptr() == nullptr) {
          return false;
        }
        if (src->dtype() == bfloat16) {
          uint16_t raw = src->data<uint16_t>()[0];
          uint32_t bits = static_cast<uint32_t>(raw) << 16u;
          std::memcpy(&out_val, &bits, sizeof(float));
          return std::isfinite(out_val);
        }
        if (src->dtype() == float32) {
          out_val = src->data<float>()[0];
          return std::isfinite(out_val);
        }
        return false;
      };
      auto is_private_geglu_node = [&](const array* n,
                                       const array& anchor,
                                       size_t edges = 1) -> bool {
        return n != nullptr && n->has_primitive() && !claimed.count(n->id()) &&
            n->dtype() == bfloat16 && n->shape() == anchor.shape() &&
            n->primitive().stream() == anchor.primitive().stream() &&
            use_count(*n) == edges && rope_norm_fold_node_private(*n, edges);
      };
      auto except_scalar = [&](const array* n, float scalar) -> const array* {
        if (!n || n->inputs().size() != 2) {
          return nullptr;
        }
        float actual;
        for (int operand = 0; operand < 2; ++operand) {
          if (read_bf16_scalar(n->inputs()[operand], actual) && actual == scalar) {
            return &n->inputs()[1 - operand];
          }
        }
        return nullptr;
      };
      struct GemvGegluPlan {
        std::uintptr_t gate_id;
        std::uintptr_t up_id;
        array out;
        float c_cubic;
        float c_sqrt2pi;
        size_t gate_edges;
        size_t role_count;
        std::array<std::uintptr_t, 16> role_ids;
      };
      std::vector<GemvGegluPlan> geglu_plans;
      bool has_eligible_group = false;
      for (const auto& group : state->gemv_groups) {
        if (group.members.size() == 2 && !group.swiglu_out &&
            !group.members[0].epilogue && !group.members[1].epilogue &&
            group.members[0].node.dtype() == bfloat16 &&
            group.members[0].node.inputs()[1].shape(0) ==
                group.members[1].node.inputs()[1].shape(0)) {
          has_eligible_group = true;
          break;
        }
      }
      if (has_eligible_group) {
        for (const auto& u_node : tape) {
          if (!is_op(&u_node, typeid(Multiply)) || claimed.count(u_node.id()) ||
              u_node.dtype() != bfloat16 || u_node.inputs().size() != 2) {
            continue;
          }
          const Device* td = stream_device(u_node);
          if (td == nullptr || !fused_gemv_swiglu_enabled(*td)) {
            continue;
          }
          for (int side = 0; side < 2; ++side) {
            const array* s_node = lookup(u_node.inputs()[side]);
            const array& up_ref = u_node.inputs()[1 - side];
            const bool clipped = clipped_enabled && u_node.ndim() > 0 &&
                u_node.size() == static_cast<size_t>(u_node.shape(-1)) &&
                is_op(s_node, typeid(Add));
            if ((!clipped && !is_op(s_node, typeid(Multiply))) ||
                !is_private_geglu_node(s_node, u_node) ||
                s_node->inputs().size() != 2) {
              continue;
            }

            // Current nn.gelu_approx:
            // t = clip(gate, -10, 10), u = 1 + tanh(c * (t + a * t^3)),
            // v = stop_gradient(u), gelu = (0.5 * gate) * v + (0.5 * t) * (u - v).
            // The derivative correction matters to autograd, but at eval
            // u and v carry identical values. Only consume this exact graph.
            const array* primary = s_node;
            const array* correction = nullptr;
            if (clipped) {
              primary = nullptr;
              for (int term = 0; term < 2; ++term) {
                const array* candidate = lookup(s_node->inputs()[term]);
                if (is_op(candidate, typeid(Multiply)) &&
                    candidate->inputs().size() == 2 &&
                    (is_op(lookup(candidate->inputs()[0]), typeid(StopGradient)) ||
                     is_op(lookup(candidate->inputs()[1]), typeid(StopGradient)))) {
                  primary = candidate;
                  correction = lookup(s_node->inputs()[1 - term]);
                  break;
                }
              }
              if (!is_private_geglu_node(primary, u_node) ||
                  !is_op(correction, typeid(Multiply)) ||
                  !is_private_geglu_node(correction, u_node) ||
                  correction->inputs().size() != 2) {
                continue;
              }
            }

            const array* d_node = nullptr;
            const array* u_or_v = nullptr;
            for (int term = 0; term < 2; ++term) {
              const array* mul = lookup(primary->inputs()[term]);
              const array* rhs = lookup(primary->inputs()[1 - term]);
              if (is_op(mul, typeid(Multiply)) &&
                  is_op(rhs, clipped ? typeid(StopGradient) : typeid(Add))) {
                d_node = mul;
                u_or_v = rhs;
                break;
              }
            }
            if (!is_private_geglu_node(d_node, u_node)) {
              continue;
            }
            const array* gate_ref = except_scalar(d_node, 0.5f);
            if (!gate_ref) {
              continue;
            }
            const array* r_node = u_or_v;
            const array* center = gate_ref;
            std::array<const array*, 7> clip_roles{};
            if (clipped) {
              if (!is_private_geglu_node(u_or_v, u_node, 2) ||
                  u_or_v->inputs().size() != 1) {
                continue;
              }
              r_node = lookup(u_or_v->inputs()[0]);
              const array* delta = nullptr;
              const array* half_t = nullptr;
              for (int term = 0; term < 2; ++term) {
                const array* sub = lookup(correction->inputs()[term]);
                const array* half = lookup(correction->inputs()[1 - term]);
                if (is_op(sub, typeid(Subtract)) && is_op(half, typeid(Multiply))) {
                  delta = sub;
                  half_t = half;
                  break;
                }
              }
              if (!is_private_geglu_node(delta, u_node) ||
                  !is_private_geglu_node(half_t, u_node) ||
                  delta->inputs().size() != 2 || !r_node ||
                  delta->inputs()[0].id() != r_node->id() ||
                  delta->inputs()[1].id() != u_or_v->id()) {
                continue;
              }
              center = except_scalar(half_t, 0.5f);
              const array* hi = center ? lookup(*center) : nullptr;
              if (!is_op(hi, typeid(Minimum)) ||
                  !is_private_geglu_node(hi, u_node, 3)) {
                continue;
              }
              const array* lo_ref = except_scalar(hi, 10.0f);
              const array* lo = lo_ref ? lookup(*lo_ref) : nullptr;
              if (!is_op(lo, typeid(Maximum)) ||
                  !is_private_geglu_node(lo, u_node)) {
                continue;
              }
              const array* unclipped = except_scalar(lo, -10.0f);
              if (!unclipped || unclipped->id() != gate_ref->id()) {
                continue;
              }
              clip_roles = {primary, correction, delta, half_t, hi, lo, u_or_v};
            }
            if (!is_op(r_node, typeid(Add)) ||
                !is_private_geglu_node(r_node, u_node, clipped ? 2 : 1) ||
                r_node->inputs().size() != 2) {
              continue;
            }
            float c_one = 0.0f;
            const array* o_node = nullptr;
            if (read_bf16_scalar(r_node->inputs()[0], c_one) && c_one == 1.0f) {
              o_node = lookup(r_node->inputs()[1]);
            } else if (read_bf16_scalar(r_node->inputs()[1], c_one) &&
                       c_one == 1.0f) {
              o_node = lookup(r_node->inputs()[0]);
            } else {
              continue;
            }
            if (!is_op(o_node, typeid(Tanh)) ||
                !is_private_geglu_node(o_node, u_node) ||
                o_node->inputs().size() != 1) {
              continue;
            }
            const array* n_node = lookup(o_node->inputs()[0]);
            if (!is_op(n_node, typeid(Multiply)) ||
                !is_private_geglu_node(n_node, u_node) ||
                n_node->inputs().size() != 2) {
              continue;
            }
            float c_sqrt2pi = 0.0f;
            const array* k_node = nullptr;
            if (read_bf16_scalar(n_node->inputs()[0], c_sqrt2pi)) {
              k_node = lookup(n_node->inputs()[1]);
            } else if (read_bf16_scalar(n_node->inputs()[1], c_sqrt2pi)) {
              k_node = lookup(n_node->inputs()[0]);
            } else {
              continue;
            }
            if (!is_op(k_node, typeid(Add)) ||
                !is_private_geglu_node(k_node, u_node) ||
                k_node->inputs().size() != 2) {
              continue;
            }
            const array* j_node = nullptr;
            if (k_node->inputs()[0].id() == center->id()) {
              j_node = lookup(k_node->inputs()[1]);
            } else if (k_node->inputs()[1].id() == center->id()) {
              j_node = lookup(k_node->inputs()[0]);
            } else {
              continue;
            }
            if (!is_op(j_node, typeid(Multiply)) ||
                !is_private_geglu_node(j_node, u_node) ||
                j_node->inputs().size() != 2) {
              continue;
            }
            float c_cubic = 0.0f;
            const array* g_node = nullptr;
            if (read_bf16_scalar(j_node->inputs()[0], c_cubic)) {
              g_node = lookup(j_node->inputs()[1]);
            } else if (read_bf16_scalar(j_node->inputs()[1], c_cubic)) {
              g_node = lookup(j_node->inputs()[0]);
            } else {
              continue;
            }
            if (!is_op(g_node, typeid(Power)) ||
                !is_private_geglu_node(g_node, u_node) ||
                g_node->inputs().size() != 2 ||
                g_node->inputs()[0].id() != center->id()) {
              continue;
            }
            float c_exp = 0.0f;
            if (!read_bf16_scalar(g_node->inputs()[1], c_exp) || c_exp != 3.0f) {
              continue;
            }
            if (gate_ref->id() == up_ref.id() ||
                gate_ref->shape() != u_node.shape() ||
                up_ref.shape() != u_node.shape()) {
              continue;
            }
            // At +/-10 the canonical tanh rounds to +/-1 in BF16.
            // Beyond the clamp the same-sign cubic only increases its
            // magnitude, so the existing unclipped epilogue yields
            // the same activation for finite BF16 gate values.
            if (clipped &&
                ((c_cubic != 0.044677734375f && c_cubic != 0.044715f) ||
                 (c_sqrt2pi != 0.796875f && c_sqrt2pi != 0.7978845608f))) {
              continue;
            }
            geglu_plans.push_back(GemvGegluPlan{
                gate_ref->id(),
                up_ref.id(),
                u_node,
                c_cubic,
                c_sqrt2pi,
                clipped ? 2u : 3u,
                clipped ? 16u : 9u,
                {d_node->id(),
                 g_node->id(),
                 j_node->id(),
                 k_node->id(),
                 n_node->id(),
                 o_node->id(),
                 r_node->id(),
                 s_node->id(),
                 u_node.id()}});
            if (clipped) {
              size_t slot = 9;
              for (const array* n : clip_roles) {
                geglu_plans.back().role_ids[slot++] = n->id();
              }
            }
            break;
          }
        }
        for (size_t gi = 0; gi < state->gemv_groups.size(); ++gi) {
          auto& group = state->gemv_groups[gi];
          if (group.members.size() != 2 || group.swiglu_out ||
              group.members[0].epilogue || group.members[1].epilogue ||
              group.members[0].node.dtype() != bfloat16 ||
              group.members[0].node.inputs()[1].shape(0) !=
                  group.members[1].node.inputs()[1].shape(0)) {
            continue;
          }
          const std::uintptr_t m0_id = group.members[0].node.id();
          const std::uintptr_t m1_id = group.members[1].node.id();
          for (const auto& plan : geglu_plans) {
            bool straight = plan.gate_id == m0_id && plan.up_id == m1_id;
            bool swapped = plan.gate_id == m1_id && plan.up_id == m0_id;
            if (!straight && !swapped) {
              continue;
            }
            const array& gate_node = swapped ? group.members[1].node
                                             : group.members[0].node;
            const array& up_node = swapped ? group.members[0].node
                                           : group.members[1].node;
            if (use_count(gate_node) != plan.gate_edges ||
                !rope_norm_fold_node_private(gate_node, plan.gate_edges + 1) ||
                use_count(up_node) != 1 ||
                !rope_norm_fold_node_private(up_node, 2)) {
              continue;
            }
            if (swapped) {
              std::swap(group.members[0], group.members[1]);
            }
            group.swiglu_out = plan.out;
            group.geglu = GegluParams{plan.c_cubic, plan.c_sqrt2pi};
            for (size_t role = 0; role < plan.role_count; ++role) {
              const auto id = plan.role_ids[role];
              state->gemv_roles.put_if_absent(id, gi);
              claimed.put_if_absent(id, 1);
            }
            break;
          }
        }
      }
    }
  }
  static thread_local TapeIndex<std::vector<const array*>> dense_by_x;
  dense_by_x.prepare(tape.size());
  std::vector<std::uintptr_t> dense_x_order;
  for (const auto& node : tape) {
    if (!is_op(&node, typeid(Matmul)) || node.inputs().size() != 2 ||
        node.dtype() != bfloat16 || claimed.count(node.id()) ||
        !node_gemv_enabled(node)) {
      continue;
    }
    const array& x = node.inputs()[0];
    if (x.ndim() < 2 || x.shape(-2) != 1 ||
        x.size() != static_cast<size_t>(x.shape(-1))) {
      continue;
    }
    const array& source = dense_gemv_source(x);
    auto& dense_list = dense_by_x[source.id()];
    if (dense_list.empty()) {
      dense_x_order.push_back(source.id());
    }
    dense_list.push_back(&node);
  }
  for (auto x_id : dense_x_order) {
    const auto& nodes = *dense_by_x.find(x_id);
    for (size_t start = 0; start + 1 < nodes.size();
         start += kDenseVecMultiWeights) {
      DenseGemvGroup group;
      group.input = dense_gemv_source(nodes[start]->inputs()[0]);
      for (size_t i = start;
           i < nodes.size() && i < start + kDenseVecMultiWeights;
           ++i) {
        group.nodes.push_back(*nodes[i]);
      }
      if (group.nodes.size() < 2) {
        continue;
      }
      const size_t index = state->dense_gemv_groups.size();
      for (const auto& node : group.nodes) {
        state->dense_gemv_roles.put_if_absent(node.id(), index);
        claimed.put_if_absent(node.id(), 1);
      }
      state->dense_gemv_groups.push_back(std::move(group));
    }
  }
  // Producer-direct KV cache writes: when one pair member's new rows
  // come from a RoPE node (keys) and the other's from a fused GEMV
  // Add epilogue through a provable chain of view-only ops (values),
  // both producers store their rows straight into the updated cache
  // copies and the merged pair dispatch is deleted. Any structural
  // mismatch keeps the ordinary plan; runtime aborts unwind to it as
  // well. The values side is a GEMV group, so full-direct has nothing
  // to plan without one — but batched decode can still go keys-direct
  // only, so the scan runs unconditionally.
  if (kv_direct_enabled()) {
    for (size_t index = 0; index < state->slice_update_pairs.size();
         ++index) {
      auto& pair = state->slice_update_pairs[index];
      DirectPlan plans[2];
      bool classifiable = true;
      for (int side = 0; side < 2 && classifiable; ++side) {
        const array* update = lookup(pair.nodes[side].inputs()[1]);
        const size_t* use_p = update ? uses.find(update->id()) : nullptr;
        if (!update || use_p == nullptr || *use_p != 1) {
          classifiable = false;
          break;
        }
        plans[side] = plan_keys_window(pair.nodes[side], update);
        if (plans[side].kind == DirectKind::none) {
          plans[side] = plan_values_window(
              pair.nodes[side],
              update,
              uses,
              state->gemv_groups,
              state->dense_gemv_roles,
              state->dense_gemv_groups);
        }
      }
      if (!classifiable || plans[0].kind == DirectKind::none ||
          plans[1].kind == DirectKind::none ||
          plans[0].kind == plans[1].kind) {
        // Keys-only producer-direct for batched decode (B>1): the
        // values-side window needs a GEMV group, and the flat-x
        // contract means none forms once x carries a batch axis. The
        // keys RoPE window is already batch-general (the (batch, kv-head)
        // axes fold into one regular matrix axis), so plan just that
        // side: the fused online-RoPE SDPA writes each row's K through
        // it while the values member evaluates on the ordinary path.
        for (int side = 0; side < 2 && !pair.direct; ++side) {
          const array& member = pair.nodes[side];
          const array* update = lookup(member.inputs()[1]);
          const size_t* use_p = update ? uses.find(update->id()) : nullptr;
          if (update == nullptr || use_p == nullptr || *use_p != 1 ||
              update->ndim() != 4 || update->shape(0) <= 1) {
            continue;
          }
          DirectPlan keys_plan =
              plans[side].kind == DirectKind::keys_rope
              ? std::move(plans[side])
              : plan_keys_window(member, update);
          if (keys_plan.kind != DirectKind::keys_rope) {
            continue;
          }
          pair.windows[0] = std::move(keys_plan.window);
          state->rope_redirect_roles.put_if_absent(update->id(), index);
          pair.direct = true;
        }
        static int kv_trace = 0;
        if (omarchy::env_str("MLX_OMARCHY_KV_TRACE") != nullptr && kv_trace < 6) {
          ++kv_trace;
          std::fprintf(
              stderr,
              "[kv-plan] pair %zu: classifiable=%d kinds=%d,%d "
              "dense_groups=%zu\n",
              index,
              static_cast<int>(classifiable),
              static_cast<int>(plans[0].kind),
              static_cast<int>(plans[1].kind),
              state->dense_gemv_groups.size());
          // MLX_OMARCHY_KV_TRACE detail: per-side update primitive,
          // shapes, strides, and the values-side terminal check, so a
          // refusal names its structural cause.
          {
            for (int side = 0; side < 2; ++side) {
              const array& member = pair.nodes[side];
              const array* upd = lookup(member.inputs()[1]);
              if (!upd) {
                std::fprintf(stderr, "[kv-plan]   side %d: update gone\n", side);
                continue;
              }
              const char* opname = "no-primitive";
              if (upd->has_primitive()) {
                opname = typeid(upd->primitive()).name();
              }
              std::fprintf(
                  stderr,
                  "[kv-plan]   side %d: upd=%s shape=[", side, opname);
              for (auto d : upd->shape()) {
                std::fprintf(stderr, "%d,", static_cast<int>(d));
              }
              std::fprintf(stderr, "] strides=[");
              for (auto s : upd->strides()) {
                std::fprintf(stderr, "%lld,", static_cast<long long>(s));
              }
              std::fprintf(stderr, "] inputs=%zu", upd->inputs().size());
              const array& base = member.inputs()[0];
              std::fprintf(stderr, " base shape=[");
              for (auto d : base.shape()) {
                std::fprintf(stderr, "%d,", static_cast<int>(d));
              }
              std::fprintf(stderr, "]\n");
            }
          }
        }
        continue;
      }
      int rope_side = plans[0].kind == DirectKind::keys_rope ? 0 : 1;
      int sum_side = 1 - rope_side;
      DirectPlan& sum_plan = plans[sum_side];
      // Copy the values window into its GEMV member BEFORE the pair
      // moves it: an optional move leaves the source empty, and the
      // member's window must carry the arrays themselves.
      if (sum_plan.kind == DirectKind::dense_values) {
        auto& windows =
            state->dense_gemv_groups[sum_plan.group_index].sum_windows;
        if (windows.size() <
            state->dense_gemv_groups[sum_plan.group_index].nodes.size()) {
          windows.resize(
              state->dense_gemv_groups[sum_plan.group_index].nodes.size());
        }
        windows[sum_plan.member_index] = sum_plan.window;
      } else {
        state->gemv_groups[sum_plan.group_index]
            .members[sum_plan.member_index]
            .sum_window = sum_plan.window;
      }
      pair.windows[0] = std::move(plans[rope_side].window);
      pair.windows[1] = std::move(sum_plan.window);
      state->rope_redirect_roles.put_if_absent(
          pair.nodes[rope_side].inputs()[1].id(), index);
      for (const auto& view : sum_plan.view_chain) {
        state->reshape_redirect_roles.put_if_absent(view.id(), index);
      }
      pair.direct = true;
    }
  }
  plan_qkvr_kv_pairs(*state);
  // Backward epilogue fold (MLX_OMARCHY_QMM_RESIDUAL_NORM=1): a single-member
  // decode Qmm + ResidualAdd group whose materialized sum feeds a single-row
  // bf16/f16 fast::RMSNorm runs that norm in the last finishing workgroup
  // without an inter-dispatch barrier. Keeps Sum0 materialized so other consumers of
  // the residual sum (e.g., skip connections) read the identical bits.
  if (!state->gemv_groups.empty()) {
    std::unordered_map<std::uintptr_t, const array*> res_norms_by_in;
    for (const auto& node : tape) {
      if (!is_op(&node, typeid(fast::RMSNorm)) || node.inputs().size() != 2 ||
          claimed.count(node.id()) ||
          (node.dtype() != bfloat16 && node.dtype() != float16) ||
          lookup(node.inputs()[1]) != nullptr) {
        continue;
      }
      res_norms_by_in.try_emplace(node.inputs()[0].id(), &node);
    }
    if (!res_norms_by_in.empty()) {
      for (size_t gi = 0; gi < state->gemv_groups.size(); ++gi) {
        auto& group = state->gemv_groups[gi];
        if (group.members.size() != 1 || group.swiglu_out ||
            !group.members[0].epilogue || !group.members[0].addend ||
            group.members[0].sum_window) {
          continue;
        }
        const array& qmm = group.members[0].node;
        const array& add = *group.members[0].epilogue;
        // Rows 1 folds on the single-row resnorm kernel; rows 2..4 on
        // the token4+resnorm variant (dispatch re-verifies the full
        // contract and falls back eager when it cannot run).
        if ((qmm.dtype() != bfloat16 && qmm.dtype() != float16) ||
            qmm.inputs()[0].ndim() < 2 ||
            qmm.inputs()[0].shape(-2) > (qmm.dtype() == float16 ? 1 : 4)) {
          continue;
        }
        auto it = res_norms_by_in.find(add.id());
        if (it == res_norms_by_in.end()) {
          continue;
        }
        const array& norm = *it->second;
        const array& nw = norm.inputs()[1];
        const Device* d = stream_device(qmm);
        if (claimed.count(norm.id()) ||
            norm.primitive().stream() != qmm.primitive().stream() ||
            norm.ndim() < 1 || norm.size() != add.size() ||
            norm.shape(-1) != qmm.inputs()[1].shape(0) ||
            (qmm.dtype() == float16 &&
             (norm.shape(-1) != 3072 || group.outgate.has_value())) ||
            d == nullptr || !qmm_residual_norm_enabled(
                d->hardware_capabilities(), norm.shape(-1), group.outgate.has_value()) ||
            nw.dtype() != qmm.dtype() ||
            (nw.size() != 1 &&
             nw.size() != static_cast<size_t>(norm.shape(-1)))) {
          continue;
        }
        const float eps =
            static_cast<const fast::RMSNorm&>(norm.primitive()).state().second;
        auto* qmm_u = uses.find(qmm.id());
        auto* qmm_r = first_two_readers.find(qmm.id());
        const bool dead_qmm_out = (qmm_u != nullptr && *qmm_u == 1u &&
            qmm_r != nullptr && (*qmm_r)[0] == add.id());
        group.res_norm = ResNormPlan{norm, nw, eps, dead_qmm_out};
        state->res_norm_skip_roles.put_if_absent(norm.id(), gi);
        claimed.put_if_absent(norm.id(), 1);
      }
    }
  }
  // Fused RMSNorm+RoPE q/k epilogue fold (MLX_OMARCHY_ROPE_EPI): a
  // decode group's member outputs feed the two norm-fused fast::RoPE
  // nodes (query, keys) of one attention head set through
  // single-consumer view chains. The group's Token4 dispatch runs
  // both norms and rotations in its last finishing workgroup: the
  // query rows store into the rope node's own buffer, the keys rows
  // store through the slice pair's producer-direct window. The rope
  // nodes and their view chains are deleted, so every contract item
  // is decided here; a group of at most three members keeps the six
  // epilogue bindings inside the free weight slots.
  if (rope_epi_enabled() && !state->gemv_groups.empty()) {
    auto use_count = [&](const array& value) {
      auto* it = uses.find(value.id());
      return it == nullptr ? size_t{0} : *it;
    };
    // member node id -> (group index, member index); only groups that
    // can host the epilogue are indexed.
    std::unordered_map<std::uintptr_t, std::pair<size_t, size_t>>
        member_of;
    for (size_t gi = 0; gi < state->gemv_groups.size(); ++gi) {
      auto& group = state->gemv_groups[gi];
      if (group.members.size() > 3 || group.swiglu_out || group.outgate ||
          group.res_norm) {
        continue;
      }
      for (size_t mi = 0; mi < group.members.size(); ++mi) {
        member_of.try_emplace(
            group.members[mi].node.id(), std::make_pair(gi, mi));
      }
    }
    // group index -> rope candidates; each entry carries the node and
    // the resolved view chain + member index.
    struct RopeCand {
      const array* node;
      std::vector<array> chain;
      size_t member_index;
    };
    // Compose the chain's logical strides over the member storage. A
    // lazily-created view node's desc holds contiguous strides until
    // its own eval writes the real view strides via
    // copy_shared_buffer — and the skip-role'd chain never evals, so
    // the desc at plan/dispatch time cannot be trusted. Composing
    // Reshape (contiguous strides for the new shape) and Transpose
    // (strides permuted by axes) from the member's contiguous rows
    // yields the view geometry the epilogue must read.
    const auto compose_view = [](const array& member,
                                 const std::vector<array>& chain) {
      Shape shape(member.shape());
      Strides strides(shape.size(), 1);
      for (int d = static_cast<int>(shape.size()) - 2; d >= 0; --d) {
        strides[d] = strides[d + 1] * shape[d + 1];
      }
      for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
        const auto& prim = it->primitive();
        if (typeid(prim) == typeid(Transpose)) {
          const auto& axes = static_cast<const Transpose&>(prim).state();
          Shape tshape(axes.size());
          Strides tstrides(axes.size());
          for (size_t i = 0; i < axes.size(); ++i) {
            tshape[i] = shape[axes[i]];
            tstrides[i] = strides[axes[i]];
          }
          shape = std::move(tshape);
          strides = std::move(tstrides);
        } else {
          shape = Shape(it->shape());
          strides = Strides(shape.size(), 1);
          for (int d = static_cast<int>(shape.size()) - 2; d >= 0; --d) {
            strides[d] = strides[d + 1] * shape[d + 1];
          }
        }
      }
      return std::make_pair(std::move(shape), std::move(strides));
    };
    std::unordered_map<size_t, std::vector<RopeCand>> cands;
    const bool epi_trace =
        omarchy::env_str("MLX_OMARCHY_ROPE_EPI_TRACE") != nullptr;
    int tr_rope = 0, tr_shape = 0, tr_member = 0;
    for (const auto& node : tape) {
      if (!is_op(&node, typeid(fast::RoPE)) || claimed.count(node.id()) ||
          node.dtype() != bfloat16) {
        continue;
      }
      const auto& rp =
          static_cast<const fast::RoPE&>(node.primitive());
      const auto& st = rp.state();
      // Norm-fused ropes ride three inputs (x, offset, weight); the
      // fused-norm kernel route only covers forward non-traditional.
      if (!rp.has_norm() || node.inputs().size() != 3 ||
          !std::get<5>(st) || std::get<2>(st) ||
          node.inputs()[1].size() != 1 ||
          node.inputs()[2].dtype() != bfloat16) {
        if (epi_trace) {
          ++tr_rope;
        }
        continue;
      }
      std::vector<array> chain;
      const array* cur = &node.inputs()[0];
      bool ok = cur->dtype() == bfloat16;
      while (ok &&
             (is_op(cur, typeid(Reshape)) ||
              is_op(cur, typeid(Transpose)))) {
        if (use_count(*cur) != 1 || claimed.count(cur->id())) {
          ok = false;
          break;
        }
        chain.push_back(*cur);
        cur = &cur->inputs()[0];
      }
      if (!ok || cur->dtype() != bfloat16) {
        if (epi_trace) {
          ++tr_shape;
        }
        continue;
      }
      auto mit = member_of.find(cur->id());
      if (mit == member_of.end()) {
        if (epi_trace) {
          ++tr_member;
        }
        continue;
      }
      if (cur->primitive().stream() != node.primitive().stream()) {
        continue;
      }
      cands[mit->second.first].push_back(
          RopeCand{&node, std::move(chain), mit->second.second});
    }
    if (epi_trace) {
      std::fprintf(
          stderr,
          "[rope-epi] scan: ropes=%d shape_rej=%d member_rej=%d cand_groups=%zu\n",
          tr_rope,
          tr_shape,
          tr_member,
          cands.size());
      for (auto& e : cands) {
        std::fprintf(stderr, "[rope-epi]   group %zu sides=%zu\n", e.first, e.second.size());
      }
    }
    for (auto& entry : cands) {
      const size_t gi = entry.first;
      auto& sides = entry.second;
      if (sides.size() != 2) {
        continue;
      }
      // The keys side is the rope the slice pair redirect claimed;
      // the query side is the other. Exactly one of each.
      const RopeCand* qc = nullptr;
      const RopeCand* kc = nullptr;
      for (const auto& side : sides) {
        if (state->rope_redirect_roles.count(side.node->id())) {
          if (kc != nullptr) {
            qc = nullptr;
            break;
          }
          kc = &side;
        } else {
          qc = &side;
        }
      }
      if (qc == nullptr || kc == nullptr ||
          qc->member_index == kc->member_index ||
          // The keys rope's only consumer is the deleted slice update;
          // a second consumer would read an unmaterialized buffer.
          use_count(*kc->node) != 1) {
        if (epi_trace) {
          std::fprintf(
              stderr,
              "[rope-epi] group %zu: sides=%zu q=%d k=%d same_mi=%d same_off=%d k_use=%zu\n",
              gi,
              sides.size(),
              qc != nullptr,
              kc != nullptr,
              qc != nullptr && kc != nullptr &&
                  qc->member_index == kc->member_index,
              qc != nullptr && kc != nullptr &&
                  qc->node->inputs()[1].id() == kc->node->inputs()[1].id(),
              kc ? use_count(*kc->node) : 0);
        }
        continue;
      }
      // The keys window must already be planned producer-direct on
      // the pair that claimed the rope's output.
      const size_t pair_index =
          *state->rope_redirect_roles.find(kc->node->id());
      const auto& pair = state->slice_update_pairs[pair_index];
      if (!pair.direct || !pair.windows[0]) {
        if (epi_trace) {
          std::fprintf(
              stderr,
              "[rope-epi] group %zu: pair %zu direct=%d window=%d\n",
              gi,
              pair_index,
              pair.direct,
              pair.windows[0].has_value());
        }
        continue;
      }
      // The plan stores the query rope's state and the dispatch
      // applies it to both sides, so the keys rope must carry the
      // same parameters: dims, base, scale, and the norm epsilon.
      // Forward/non-traditional is already required per candidate.
      const auto& q_state =
          static_cast<const fast::RoPE&>(qc->node->primitive()).state();
      const auto& k_state =
          static_cast<const fast::RoPE&>(kc->node->primitive()).state();
      if (std::get<1>(q_state) != std::get<1>(k_state) ||
          std::get<3>(q_state) != std::get<3>(k_state) ||
          std::get<4>(q_state) != std::get<4>(k_state) ||
          static_cast<const fast::RoPE&>(qc->node->primitive())
                  .norm_eps() !=
              static_cast<const fast::RoPE&>(kc->node->primitive())
                  .norm_eps()) {
        if (epi_trace) {
          std::fprintf(
              stderr,
              "[rope-epi] group %zu: q/k rope state differs "
              "(dims %d/%d base %g/%g scale %g/%g)\n",
              gi,
              std::get<1>(q_state),
              std::get<1>(k_state),
              std::get<3>(q_state),
              std::get<3>(k_state),
              std::get<4>(q_state),
              std::get<4>(k_state));
        }
        continue;
      }
      const auto& st = q_state;
      auto& group = state->gemv_groups[gi];
      const auto q_layout = compose_view(
          group.members[qc->member_index].node, qc->chain);
      const auto k_layout = compose_view(
          group.members[kc->member_index].node, kc->chain);
      group.rope_epi = RopeEpiPlan{
          RopeEpiSide{
              *qc->node,
              qc->member_index,
              qc->chain,
              q_layout.first,
              q_layout.second,
              0,
              std::nullopt,
              pair_index},
          RopeEpiSide{
              *kc->node,
              kc->member_index,
              kc->chain,
              k_layout.first,
              k_layout.second,
              0,
              pair.windows[0],
              pair_index},
          std::get<1>(st),
          std::get<2>(st),
          std::get<3>(st),
          std::get<4>(st),
          static_cast<const fast::RoPE&>(qc->node->primitive())
              .norm_eps()};
      for (const auto* side : {qc, kc}) {
        state->roles.emplace(
            side->node->id(), EagerRole{gi, EagerStep::skip});
        claimed.put_if_absent(side->node->id(), 1);
        for (const auto& view : side->chain) {
          state->roles.emplace(view.id(), EagerRole{gi, EagerStep::skip});
          claimed.put_if_absent(view.id(), 1);
        }
      }
    }
  }
  // Decode SDPA out-gate epilogue fold (MLX_OMARCHY_SDPA_OUTGATE=1):
  // matches tail = Multiply(Reshape(Transpose(SDPA)), Sigmoid(gate)) for
  // single-token (B=1, q_len=1, HD=128|256) bf16 attention. When gate is
  // itself a post-SDPA Reshape of a pre-SDPA 4D (1,1,H,D) strided split view
  // (Qwen3.5/Qwen3.8 q_proj split), skips the gate CopyGeneral as well as
  // Sigmoid and Multiply, writing tail directly from SDPA.
  if (fused_chain_enabled()) {
    auto use_count = [&](const array& value) {
      auto* it = uses.find(value.id());
      return it == nullptr ? size_t{0} : *it;
    };
    auto contiguous_strides = [](const Shape& shape) {
      Strides strides(shape.size(), 0);
      strides.back() = 1;
      for (int ax = static_cast<int>(shape.size()) - 2; ax >= 0; --ax) {
        strides[ax] = strides[ax + 1] * shape[ax + 1];
      }
      return strides;
    };
    // Note: eval_impl pops from the back of tape (higher index runs earlier).
    std::unordered_map<std::uintptr_t, size_t> tape_pos;
    tape_pos.reserve(tape.size());
    for (size_t ti = 0; ti < tape.size(); ++ti) {
      tape_pos.emplace(tape[ti].id(), ti);
    }
    for (const auto& tail : tape) {
      if (!is_op(&tail, typeid(Multiply)) || tail.inputs().size() != 2 ||
          tail.dtype() != bfloat16 || claimed.count(tail.id()) ||
          tail.ndim() != 3 || tail.shape(0) != 1 || tail.shape(1) != 1) {
        continue;
      }
      const Device* tail_dev = stream_device(tail);
      if (tail_dev == nullptr ||
          !sdpa_outgate_enabled(tail_dev->capabilities())) {
        continue;
      }
      const array* left = lookup(tail.inputs()[0]);
      const array* right = lookup(tail.inputs()[1]);
      const array* sigmoid = is_op(left, typeid(Sigmoid)) ? left
          : (is_op(right, typeid(Sigmoid)) ? right : nullptr);
      if (sigmoid == nullptr || sigmoid->inputs().size() != 1 ||
          use_count(*sigmoid) != 1 || claimed.count(sigmoid->id()) ||
          sigmoid->dtype() != bfloat16 ||
          sigmoid->primitive().stream() != tail.primitive().stream()) {
        continue;
      }
      const array& out_in =
          sigmoid == left ? tail.inputs()[1] : tail.inputs()[0];
      const array& gate_flat = sigmoid->inputs()[0];
      if (out_in.id() == gate_flat.id() || out_in.dtype() != bfloat16 ||
          gate_flat.dtype() != bfloat16 || out_in.shape() != tail.shape() ||
          gate_flat.shape() != tail.shape()) {
        continue;
      }
      const array* out_view = lookup(out_in);
      if (out_view == nullptr || !is_op(out_view, typeid(Reshape)) ||
          use_count(*out_view) != 1 || claimed.count(out_view->id()) ||
          out_view->inputs().empty()) {
        continue;
      }
      std::vector<const array*> out_chain;
      const array* cur = &out_view->inputs()[0];
      bool ok = true;
      while (is_op(cur, typeid(Transpose)) || is_op(cur, typeid(Reshape))) {
        if (use_count(*cur) != 1 || claimed.count(cur->id())) {
          ok = false;
          break;
        }
        out_chain.push_back(cur);
        cur = &cur->inputs()[0];
      }
      if (!ok || out_chain.empty() ||
          !is_op(cur, typeid(fast::ScaledDotProductAttention)) ||
          cur->dtype() != bfloat16 || cur->ndim() != 4 ||
          cur->shape(0) != 1 || cur->shape(2) != 1 ||
          (cur->shape(3) != 128 && cur->shape(3) != 256) ||
          cur->inputs().size() != 3 || use_count(*cur) != 1 ||
          claimed.count(cur->id()) ||
          cur->primitive().stream() != tail.primitive().stream()) {
        continue;
      }
      const array& sdpa = *cur;
      const int heads = sdpa.shape(1);
      const int head_dim = sdpa.shape(3);
      if (!sdpa_outgate_route_enabled(tail_dev->capabilities(), head_dim)) {
        continue;
      }
      if (tail.shape() != Shape{1, 1, heads * head_dim}) {
        continue;
      }
      // Verify the view chain from contiguous (1,H,1,D) maps head-major
      // (head * D + d) contiguously into (1,1,H*D).
      Shape map_shape(sdpa.shape());
      Strides map_strides = contiguous_strides(map_shape);
      bool composes = true;
      for (auto it = out_chain.rbegin(); it != out_chain.rend(); ++it) {
        const array& view = **it;
        if (is_op(&view, typeid(Transpose))) {
          const auto& axes =
              static_cast<const Transpose&>(view.primitive()).state();
          if (axes.size() != map_shape.size()) {
            composes = false;
            break;
          }
          Shape next_shape(map_shape.size());
          Strides next_strides(map_shape.size());
          for (size_t ax = 0; ax < axes.size(); ++ax) {
            if (axes[ax] < 0 ||
                static_cast<size_t>(axes[ax]) >= map_shape.size()) {
              composes = false;
              break;
            }
            next_shape[ax] = map_shape[axes[ax]];
            next_strides[ax] = map_strides[axes[ax]];
          }
          if (!composes) {
            break;
          }
          map_shape = std::move(next_shape);
          map_strides = std::move(next_strides);
        } else {
          if (map_strides != contiguous_strides(map_shape)) {
            composes = false;
            break;
          }
          map_shape = view.shape();
          map_strides = contiguous_strides(map_shape);
        }
      }
      if (!composes || map_shape != Shape{1, 1, heads, head_dim} ||
          map_strides[2] != static_cast<ptrdiff_t>(head_dim) ||
          map_strides[3] != 1) {
        continue;
      }
      // Higher tape_pos runs earlier: sdpa must run before sigmoid and tail.
      const size_t sdpa_pos = tape_pos[sdpa.id()];
      if (tape_pos[sigmoid->id()] >= sdpa_pos ||
          tape_pos[tail.id()] >= sdpa_pos) {
        continue;
      }
      const array* gate_flat_node = lookup(gate_flat);
      const array* skip_gate_reshape = nullptr;
      std::optional<array> gate_src;
      if (gate_flat_node != nullptr &&
          is_op(gate_flat_node, typeid(Reshape)) &&
          use_count(*gate_flat_node) == 1 &&
          !claimed.count(gate_flat_node->id()) &&
          gate_flat_node->inputs().size() == 1 &&
          gate_flat_node->primitive().stream() == tail.primitive().stream() &&
          tape_pos[gate_flat_node->id()] < sdpa_pos) {
        const array& gsrc = gate_flat_node->inputs()[0];
        auto gsrc_pos = tape_pos.find(gsrc.id());
        if (gsrc.dtype() == bfloat16 && gsrc.ndim() == 4 &&
            gsrc.shape() == Shape{1, 1, heads, head_dim} &&
            (gsrc_pos == tape_pos.end() || gsrc_pos->second > sdpa_pos)) {
          gate_src = gsrc;
          skip_gate_reshape = gate_flat_node;
        }
      }
      if (!gate_src.has_value()) {
        auto gf_pos = tape_pos.find(gate_flat.id());
        if (gf_pos == tape_pos.end() || gf_pos->second > sdpa_pos) {
          gate_src = gate_flat;
        } else {
          continue;
        }
      }
      const size_t index = state->sdpa_outgate_folds.size();
      state->sdpa_outgate_folds.push_back(
          SdpaOutgateFold{SdpaOutgatePlan{tail, *gate_src}, false});
      state->sdpa_outgate_plans.emplace(sdpa.id(), index);
      claimed.put_if_absent(sdpa.id(), 1);
      for (const array* view : out_chain) {
        state->sdpa_outgate_skip_roles.emplace(view->id(), index);
        claimed.put_if_absent(view->id(), 1);
      }
      state->sdpa_outgate_skip_roles.emplace(out_view->id(), index);
      claimed.put_if_absent(out_view->id(), 1);
      if (skip_gate_reshape != nullptr) {
        state->sdpa_outgate_skip_roles.emplace(skip_gate_reshape->id(), index);
        claimed.put_if_absent(skip_gate_reshape->id(), 1);
      }
      state->sdpa_outgate_skip_roles.emplace(sigmoid->id(), index);
      claimed.put_if_absent(sigmoid->id(), 1);
      state->sdpa_outgate_skip_roles.emplace(tail.id(), index);
      claimed.put_if_absent(tail.id(), 1);
    }
    // InklingGatedMul tail variant of the same fold: Inkling wraps the
    // out-gate in one primitive — tail = InklingGatedMul(SDPA, Reshape
    // (gate)) with (1,H,1,D) bf16 operands — so claim tail plus the gate
    // view and let the SDPA dispatch write the gated row straight into
    // tail's buffer (same plan type, same kernel-side arithmetic).
    for (const auto& tail : tape) {
      if (!is_op(&tail, typeid(fast::InklingGatedMul)) ||
          tail.inputs().size() != 2 || tail.dtype() != bfloat16 ||
          claimed.count(tail.id()) || tail.ndim() != 4 ||
          tail.shape(0) != 1 ||
          (tail.shape(3) != 128 && tail.shape(3) != 256)) {
        continue;
      }
      const Device* tail_dev = stream_device(tail);
      if (tail_dev == nullptr ||
          !sdpa_outgate_enabled(tail_dev->capabilities())) {
        continue;
      }
      const array& x_in = tail.inputs()[0];
      const array& gate_flat = tail.inputs()[1];
      // The model transposes the attention output to (1,L,H,D) before
      // the gate multiply: unwind single-use Transpose/Reshape views
      // between the tail and the SDPA node (views, never dispatches).
      const array* sdpa_node = lookup(x_in);
      std::vector<const array*> x_chain;
      int x_hops = 0;
      while (sdpa_node != nullptr &&
             (is_op(sdpa_node, typeid(Transpose)) ||
              is_op(sdpa_node, typeid(Reshape))) &&
             use_count(*sdpa_node) == 1 &&
             sdpa_node->inputs().size() == 1 && x_hops < 4) {
        x_chain.push_back(sdpa_node);
        sdpa_node = lookup(sdpa_node->inputs()[0]);
        ++x_hops;
      }
      if (sdpa_node == nullptr ||
          !is_op(sdpa_node, typeid(fast::ScaledDotProductAttention)) ||
          sdpa_node->dtype() != bfloat16 ||
          sdpa_node->ndim() != 4 ||
          sdpa_node->shape(0) != 1 ||
          sdpa_node->shape(2) < 1 || sdpa_node->shape(2) > 8 ||
          sdpa_node->size() != tail.size() ||
          sdpa_node->inputs().size() < 3 ||
          use_count(*sdpa_node) != 1 ||
          claimed.count(sdpa_node->id()) ||
          sdpa_node->primitive().stream() != tail.primitive().stream()) {
        continue;
      }
      const int heads = sdpa_node->shape(1);
      const int q_len = sdpa_node->shape(2);
      const int head_dim = sdpa_node->shape(3);
      if ((q_len > 1 && head_dim != 128) ||
          !sdpa_outgate_route_enabled(tail_dev->capabilities(), head_dim)) {
        continue;
      }
      // Compose the view chain from the contiguous sdpa output (same
      // map_shape/map_strides rule as the Multiply/Sigmoid scanner):
      // a Transpose permutes (shape,strides), a Reshape needs a
      // contiguous intermediate map. The composed map must end at the
      // tail shape with head-major strides — otherwise a transpose
      // like (0,3,2,1) on (1,H,1,D) with H == D passes the coarse
      // shape gate while swapping head and feature indices.
      Shape map_shape(sdpa_node->shape());
      Strides map_strides = contiguous_strides(map_shape);
      bool composes = true;
      for (auto it = x_chain.rbegin(); it != x_chain.rend(); ++it) {
        const array& view = **it;
        if (is_op(&view, typeid(Transpose))) {
          const auto& axes =
              static_cast<const Transpose&>(view.primitive()).state();
          if (axes.size() != map_shape.size()) {
            composes = false;
            break;
          }
          Shape next_shape(map_shape.size());
          Strides next_strides(map_shape.size());
          for (size_t ax = 0; ax < axes.size(); ++ax) {
            if (axes[ax] < 0 ||
                static_cast<size_t>(axes[ax]) >= map_shape.size()) {
              composes = false;
              break;
            }
            next_shape[ax] = map_shape[axes[ax]];
            next_strides[ax] = map_strides[axes[ax]];
          }
          if (!composes) {
            break;
          }
          map_shape = std::move(next_shape);
          map_strides = std::move(next_strides);
        } else {
          if (map_strides != contiguous_strides(map_shape)) {
            composes = false;
            break;
          }
          map_shape = view.shape();
          map_strides = contiguous_strides(map_shape);
        }
      }
      if (!composes || map_shape != tail.shape() || map_shape.size() != 4 ||
          map_shape[0] != 1 || map_shape[3] != head_dim ||
          map_strides[3] != 1) {
        continue;
      }
      // Classify exact (1, L, H, D) token-major vs (1, H, L, D) head-major
      // layout from composed strides so H == L is unambiguous and any
      // same-numel reshape altering (H, L, D) is rejected.
      const bool tok_major = map_shape[1] == q_len && map_shape[2] == heads &&
          (q_len == 1 || map_strides[1] == static_cast<ptrdiff_t>(head_dim)) &&
          (heads == 1 ||
           map_strides[2] == static_cast<ptrdiff_t>(q_len * head_dim));
      const bool head_major = map_shape[1] == heads && map_shape[2] == q_len &&
          (heads == 1 ||
           map_strides[1] == static_cast<ptrdiff_t>(q_len * head_dim)) &&
          (q_len == 1 || map_strides[2] == static_cast<ptrdiff_t>(head_dim));
      if (!tok_major && !head_major) {
        continue;
      }
      const bool tail_token_major = tok_major;
      if (gate_flat.id() == x_in.id() || gate_flat.dtype() != bfloat16 ||
          gate_flat.shape() != tail.shape()) {
        continue;
      }
      const size_t sdpa_pos = tape_pos[sdpa_node->id()];
      if (tape_pos[tail.id()] >= sdpa_pos) {
        continue;
      }
      // The gate must exist before the sdpa dispatches: evaluated before
      // this eval or earlier in the tape. A Slice gate (the Inkling
      // packed q/r/gate/sink row) qualifies by its input, wherever the
      // view itself sits: resolve_sdpa_outgate materializes it.
      auto runs_before_sdpa = [&](const array& a) {
        auto pos = tape_pos.find(a.id());
        return pos == tape_pos.end() || pos->second > sdpa_pos;
      };
      auto gate_ready = [&](const array& a) {
        if (runs_before_sdpa(a)) {
          return true;
        }
        const array* view = lookup(a);
        return view != nullptr && is_op(view, typeid(Slice)) &&
            view->inputs().size() == 1 &&
            view->primitive().stream() == tail.primitive().stream() &&
            runs_before_sdpa(view->inputs()[0]);
      };
      const array* gate_node = lookup(gate_flat);
      const array* skip_gate_reshape = nullptr;
      std::optional<array> gate_src;
      if (gate_node != nullptr && is_op(gate_node, typeid(Reshape)) &&
          use_count(*gate_node) == 1 && !claimed.count(gate_node->id()) &&
          gate_node->inputs().size() == 1 &&
          gate_node->primitive().stream() == tail.primitive().stream()) {
        const array& gsrc = gate_node->inputs()[0];
        if (gsrc.dtype() == bfloat16 && gate_ready(gsrc)) {
          gate_src = gsrc;
          skip_gate_reshape = gate_node;
        }
      }
      if (!gate_src.has_value()) {
        if (gate_ready(gate_flat)) {
          gate_src = gate_flat;
        } else {
          continue;
        }
      }
      const size_t index = state->sdpa_outgate_folds.size();
      state->sdpa_outgate_folds.push_back(SdpaOutgateFold{
          SdpaOutgatePlan{tail, *gate_src, tail_token_major}, false});
      state->sdpa_outgate_plans.emplace(sdpa_node->id(), index);
      claimed.put_if_absent(sdpa_node->id(), 1);
      for (const array* view : x_chain) {
        state->sdpa_outgate_skip_roles.emplace(view->id(), index);
        claimed.put_if_absent(view->id(), 1);
      }
      if (skip_gate_reshape != nullptr) {
        state->sdpa_outgate_skip_roles.emplace(skip_gate_reshape->id(), index);
        claimed.put_if_absent(skip_gate_reshape->id(), 1);
      }
      state->sdpa_outgate_skip_roles.emplace(tail.id(), index);
      claimed.put_if_absent(tail.id(), 1);
    }
  }
  // MessageGate channel batch (q/k/v gates): three sibling
  // InklingMessageGatePreDown -> InklingMessageGatePost pairs sharing
  // one hidden_states row collapse into PreDownX3 + PostX3 fired at the
  // first pair's pre eval. The tape interleaves the six nodes
  // (pre,post,pre,post,pre,post), so every sibling is a skip role whose
  // buffer the fold dispatch writes ahead of its own eval.
  {
    auto mg_use_count = [&](const array& value) {
      auto* it = uses.find(value.id());
      return it == nullptr ? size_t{0} : *it;
    };
    // eval_impl pops from the back of tape, so any member can reach
    // eval first: every one carries the role and the first dispatch
    // writes all six buffers.
    std::unordered_map<std::uintptr_t, size_t> mg_tape_pos;
    mg_tape_pos.reserve(tape.size());
    std::unordered_map<std::uintptr_t, const array*> mg_post_by_states;
    mg_post_by_states.reserve(tape.size());
    for (size_t ti = 0; ti < tape.size(); ++ti) {
      mg_tape_pos.emplace(tape[ti].id(), ti);
      // eval builds the tape breadth-first from the outputs, so the
      // posts precede the pres regardless of creation order; index the
      // post by the pre-states it consumes instead of scanning a window.
      if (is_op(&tape[ti], typeid(fast::InklingMessageGatePost)) &&
          tape[ti].inputs().size() == 5) {
        mg_post_by_states.emplace(tape[ti].inputs()[0].id(), &tape[ti]);
      }
    }
    for (size_t pi = 0; pi < tape.size(); ++pi) {
      const array& pre0 = tape[pi];
      if (!is_op(&pre0, typeid(fast::InklingMessageGatePreDown)) ||
          pre0.inputs().size() != 3 || claimed.count(pre0.id()) ||
          pre0.dtype() != bfloat16) {
        continue;
      }
      const Device* mg_dev = stream_device(pre0);
      if (mg_dev == nullptr ||
          !inkling_mg_batch_enabled(mg_dev->capabilities())) {
        continue;
      }
      const array& h0 = pre0.inputs()[0];
      const int mg_D = h0.shape(-1);
      // One token row per gate regardless of leading dims: the decode
      // tape emits {1,1,D} rows while the MTP tape emits {1,15,D} and
      // correctly falls through to the solo kernels.
      if (h0.dtype() != float32 || mg_D <= 0 || (mg_D & 3) != 0 ||
          mg_D > 3072 || h0.size() != static_cast<size_t>(mg_D) ||
          h0.shape() != pre0.inputs()[1].shape() ||
          pre0.inputs()[1].dtype() != float32 ||
          pre0.inputs()[2].dtype() != bfloat16 ||
          pre0.inputs()[2].ndim() != 2 ||
          pre0.inputs()[2].shape(0) != 64 ||
          pre0.inputs()[2].shape(1) != 2 * mg_D ||
          pre0.size() != 64 || !h0.flags().row_contiguous ||
          !pre0.inputs()[1].flags().row_contiguous ||
          !pre0.inputs()[2].flags().row_contiguous) {
        continue;
      }
      const float mg_eps =
          static_cast<const fast::InklingMessageGatePreDown&>(
              pre0.primitive())
              .eps();
      std::array<const array*, 3> pres{&pre0, nullptr, nullptr};
      std::array<const array*, 3> posts{nullptr, nullptr, nullptr};
      int nch = 1;
      for (size_t pj = 0; pj < tape.size() && nch < 3; ++pj) {
        if (pj == pi) {
          continue;
        }
        const array& cand = tape[pj];
        // The q/k/v gates carry distinct hidden rows (q_states/k_states/
        // v_states), so siblings match on the structural contract alone:
        // same states shape, f32 h/msg of matching shape, same
        // down-weight shape, same eps.
        if (is_op(&cand, typeid(fast::InklingMessageGatePreDown)) &&
            cand.inputs().size() == 3 && !claimed.count(cand.id()) &&
            cand.dtype() == bfloat16 && cand.shape() == pre0.shape() &&
            cand.inputs()[0].dtype() == float32 &&
            cand.inputs()[0].shape() == h0.shape() &&
            cand.inputs()[1].dtype() == float32 &&
            cand.inputs()[1].shape() == cand.inputs()[0].shape() &&
            cand.inputs()[2].dtype() == bfloat16 &&
            cand.inputs()[2].shape() == pre0.inputs()[2].shape() &&
            cand.inputs()[0].flags().row_contiguous &&
            cand.inputs()[1].flags().row_contiguous &&
            cand.inputs()[2].flags().row_contiguous &&
            static_cast<const fast::InklingMessageGatePreDown&>(
                cand.primitive())
                    .eps() == mg_eps) {
          pres[nch++] = &cand;
        }
      }
      if (nch != 3) {
        continue;
      }
      bool mg_ok = true;
      for (int ch = 0; ch < 3 && mg_ok; ++ch) {
        auto pre_pos = mg_tape_pos.find(pres[ch]->id());
        if (pre_pos == mg_tape_pos.end() ||
            mg_use_count(*pres[ch]) != 1) {
          mg_ok = false;
          break;
        }
        auto post_it = mg_post_by_states.find(pres[ch]->id());
        const array* post =
            post_it == mg_post_by_states.end() ? nullptr : post_it->second;
        if (post == nullptr || claimed.count(post->id()) ||
            post->dtype() != float32 ||
            post->size() != static_cast<size_t>(mg_D) ||
            post->inputs()[1].dtype() != float32 ||
            post->inputs()[1].ndim() != 2 ||
            post->inputs()[1].shape(0) != mg_D ||
            post->inputs()[1].shape(1) != 64 ||
            post->inputs()[2].dtype() != float32 ||
            post->inputs()[2].shape() != post->inputs()[1].shape() ||
            !post->inputs()[1].flags().row_contiguous ||
            !post->inputs()[2].flags().row_contiguous ||
            post->inputs()[3].id() != pres[ch]->inputs()[0].id() ||
            post->inputs()[4].id() != pres[ch]->inputs()[1].id() ||
            post->primitive().stream() != pre0.primitive().stream()) {
          mg_ok = false;
          break;
        }
        posts[ch] = post;
      }
      if (!mg_ok) {
        continue;
      }
      InklingMgBatchPlan mg_plan{
          {*pres[0], *pres[1], *pres[2]},
          {*posts[0], *posts[1], *posts[2]}};
      for (int ch = 0; ch < 3; ++ch) {
        mg_plan.pre_in[ch] = {
            pres[ch]->inputs()[0],
            pres[ch]->inputs()[1],
            pres[ch]->inputs()[2]};
        mg_plan.post_in[ch] = {
            posts[ch]->inputs()[0],
            posts[ch]->inputs()[1],
            posts[ch]->inputs()[2],
            posts[ch]->inputs()[3],
            posts[ch]->inputs()[4]};
        mg_plan.pre_prim[ch] = pres[ch]->primitive_ptr();
        mg_plan.post_prim[ch] = posts[ch]->primitive_ptr();
      }
      mg_plan.eps = mg_eps;
      const size_t mg_idx = state->inkling_mg_batch_folds.size();
      state->inkling_mg_batch_folds.push_back(InklingMgBatchFold{
          std::move(mg_plan), InklingMgBatchFold::State::pending});
      for (int ch = 0; ch < 3; ++ch) {
        state->inkling_mg_batch_roles.emplace(pres[ch]->id(), mg_idx);
        claimed.put_if_absent(pres[ch]->id(), 1);
        state->inkling_mg_batch_roles.emplace(posts[ch]->id(), mg_idx);
        claimed.put_if_absent(posts[ch]->id(), 1);
      }
    }
  }
  // Decode-rows SDPA out-transpose fold: a materializing Reshape whose
  // single-consumer view chain bottoms out at a bf16
  // ScaledDotProductAttention is exactly the (1,H,S,D) -> (1,S,H*D)
  // transpose-copy the verify route's consumers build. The rows kernel
  // can store the transposed layout directly, deleting the copy. The
  // dispatch re-verifies the shape contract and falls back eager when
  // it cannot run. Per-device gate: sdpa_transpose_enabled (off on G13G,
  // where the kept-but-unwritten out buffer measured +0.30 GB peak on 4B
  // for ~-0.5% prefill); MLX_OMARCHY_SDPA_TRANSPOSE overrides.
  {
    auto use_count = [&](const array& value) {
      auto* it = uses.find(value.id());
      return it == nullptr ? size_t{0} : *it;
    };
    auto contiguous_strides = [](const Shape& shape) {
      Strides strides(shape.size(), 0);
      strides.back() = 1;
      for (int ax = static_cast<int>(shape.size()) - 2; ax >= 0; --ax) {
        strides[ax] = strides[ax + 1] * shape[ax + 1];
      }
      return strides;
    };
    for (const auto& node : tape) {
      if (!is_op(&node, typeid(Reshape)) || node.dtype() != bfloat16 ||
          claimed.count(node.id()) || node.ndim() != 3 ||
          node.shape(0) != 1 || node.inputs().empty()) {
        continue;
      }
      const Device* node_dev = stream_device(node);
      if (node_dev == nullptr ||
          !sdpa_transpose_enabled(node_dev->capabilities())) {
        continue;
      }
      std::vector<const array*> chain;
      const array* cur = &node.inputs()[0];
      bool ok = true;
      while (is_op(cur, typeid(Transpose)) || is_op(cur, typeid(Reshape))) {
        if (use_count(*cur) != 1) {
          ok = false;
          break;
        }
        chain.push_back(cur);
        cur = &cur->inputs()[0];
      }
      if (!ok || chain.empty() ||
          !is_op(cur, typeid(fast::ScaledDotProductAttention)) ||
          cur->dtype() != bfloat16 || cur->ndim() != 4 ||
          cur->shape(0) != 1 || use_count(*cur) != 1 ||
          claimed.count(cur->id())) {
        continue;
      }
      const array& sdpa = *cur;
      // Compose the view map from the contiguous (1,H,S,D) out through
      // the chain, sdpa-side first: Transpose always composes; a
      // Reshape composes only off a contiguous map.
      Shape map_shape(sdpa.shape());
      Strides map_strides = contiguous_strides(map_shape);
      bool composes = true;
      for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
        const array& view = **it;
        if (is_op(&view, typeid(Transpose))) {
          const auto& axes =
              static_cast<const Transpose&>(view.primitive()).state();
          if (axes.size() != map_shape.size()) {
            composes = false;
            break;
          }
          Shape next_shape(map_shape.size());
          Strides next_strides(map_shape.size());
          bool axes_ok = true;
          for (size_t ax = 0; ax < axes.size(); ++ax) {
            if (axes[ax] < 0 ||
                static_cast<size_t>(axes[ax]) >= map_shape.size()) {
              axes_ok = false;
              break;
            }
            next_shape[ax] = map_shape[axes[ax]];
            next_strides[ax] = map_strides[axes[ax]];
          }
          if (!axes_ok) {
            composes = false;
            break;
          }
          map_shape = std::move(next_shape);
          map_strides = std::move(next_strides);
        } else {
          if (map_strides != contiguous_strides(map_shape)) {
            composes = false;
            break;
          }
          map_shape = view.shape();
          map_strides = contiguous_strides(map_shape);
        }
      }
      // The chain's result must be exactly the (1,S,H,D) transposed
      // view of the out: strides (S*H*D, D, S*D, 1). The Reshape then
      // merges H*D contiguously, so node.shape is (1,S,H*D).
      if (!composes || map_shape.size() != 4 || map_shape[0] != 1 ||
          map_strides[0] != static_cast<ptrdiff_t>(
                                map_shape[1] * map_shape[2] * map_shape[3]) ||
          map_strides[1] != static_cast<ptrdiff_t>(map_shape[3]) ||
          map_strides[2] != static_cast<ptrdiff_t>(
                                map_shape[1] * map_shape[3]) ||
          map_strides[3] != 1 ||
          node.shape() !=
              Shape{1, map_shape[1], map_shape[2] * map_shape[3]}) {
        continue;
      }
      const size_t index = state->sdpa_transpose_folds.size();
      state->sdpa_transpose_folds.push_back(SdpaTransposeFold{node, {}, false});
      auto& fold = state->sdpa_transpose_folds.back();
      for (const array* view : chain) {
        fold.chain.push_back(*view);
        state->sdpa_transpose_skip_roles.emplace(view->id(), index);
        claimed.put_if_absent(view->id(), 1);
      }
      state->sdpa_transpose_plans.emplace(sdpa.id(), index);
      state->sdpa_transpose_skip_roles.emplace(node.id(), index);
      claimed.put_if_absent(node.id(), 1);
    }
  }

  // RMSNorm -> residual Add (-> RMSNorm) folds: the residual step of layers
  // that norm the output of a sub-layer (Gemma-4). The first norm must be
  // private to the add. norm_add_fold_enabled holds the device and width
  // gate, so a width the Apple-tree norm serves keeps its add+norm pair
  // below. MLX_OMARCHY_NORM_ADD_NORM=0 plans nothing.
  {
    std::unordered_map<std::uintptr_t, const array*> next_norm;
    auto plain_norm = [&](const array& n) {
      return is_op(&n, typeid(fast::RMSNorm)) && n.dtype() == bfloat16 &&
          n.ndim() > 0 && n.size() > 0 && n.inputs().size() == 2 &&
          n.inputs()[0].dtype() == bfloat16 &&
          n.inputs()[0].shape() == n.shape() &&
          n.inputs()[1].dtype() == bfloat16 &&
          n.inputs()[1].size() == static_cast<size_t>(n.shape(-1)) &&
          !claimed.count(n.id());
    };
    for (const auto& node : tape) {
      if (plain_norm(node) && is_op(&node.inputs()[0], typeid(Add))) {
        next_norm.emplace(node.inputs()[0].id(), &node);
      }
    }
    for (const auto& node : tape) {
      if (!is_op(&node, typeid(Add)) || node.dtype() != bfloat16 ||
          node.ndim() == 0 || node.inputs().size() != 2 ||
          claimed.count(node.id())) {
        continue;
      }
      const array* pre = nullptr;
      for (int side = 1; side >= 0 && pre == nullptr; --side) {
        const array& in = node.inputs()[side];
        const array& other = node.inputs()[1 - side];
        if (!plain_norm(in) || in.shape() != node.shape() ||
            other.dtype() != bfloat16 || other.shape() != node.shape() ||
            other.id() == in.id() ||
            in.primitive().stream() != node.primitive().stream()) {
          continue;
        }
        auto* u = uses.find(in.id());
        if (u != nullptr && *u == 1 && rope_norm_fold_node_private(in, 1)) {
          pre = &in;
        }
      }
      if (pre == nullptr) {
        continue;
      }
      const size_t row_length = node.shape(-1);
      if (!norm_add_fold_enabled(
              node.primitive().stream(),
              row_length,
              node.size() / row_length)) {
        continue;
      }
      NormAddFold fold{*pre, node, std::nullopt};
      auto it = next_norm.find(node.id());
      if (it != next_norm.end() && !claimed.count(it->second->id()) &&
          it->second->primitive().stream() == node.primitive().stream()) {
        fold.norm = *it->second;
      }
      const size_t index = state->norm_adds.size();
      state->norm_add_roles.put_if_absent(pre->id(), index);
      state->norm_add_roles.put_if_absent(node.id(), index);
      claimed.put_if_absent(pre->id(), 1);
      claimed.put_if_absent(node.id(), 1);
      if (fold.norm) {
        state->norm_add_roles.put_if_absent(fold.norm->id(), index);
        claimed.put_if_absent(fold.norm->id(), 1);
      }
      state->norm_adds.push_back(std::move(fold));
    }
  }

  // Fused residual Add -> RMSNorm pairs (M2D-2): a bf16, f32, or f16
  // same-shape elementwise Add whose reader is an unclaimed
  // fast::RMSNorm on the same stream folds into ONE fused add+norm
  // dispatch at the add's tape position (bf16: the apple/vec4 kernels;
  // f32: FastAddRmsNormF32Sg; f16: FastAddRmsNormF16Sg). F32
  // fast::LayerNorm readers fold the same way
  // (FastAddLayerNormF32Sg). The add's rounded residual stays
  // multi-reader safe: the fused kernel writes the residual buffer the
  // composed add would have written. The per-dtype device gate lives at
  // fire time (TU-local to primitives.cpp); a refused device un-plans
  // on the first fire and every node keeps today's route.
  // MLX_OMARCHY_ADD_NORM_FUSE=0 plans nothing (the off arm for the
  // bit-exactness test and bisection).
  if (omarchy::env_str("MLX_OMARCHY_ADD_NORM_FUSE") == nullptr ||
      omarchy::env_flag("MLX_OMARCHY_ADD_NORM_FUSE")) {
    std::unordered_map<std::uintptr_t, const array*> norm_by_in;
    for (const auto& node : tape) {
      const bool is_rms_norm = is_op(&node, typeid(fast::RMSNorm));
      const bool is_layer_norm = is_op(&node, typeid(fast::LayerNorm));
      if ((!is_rms_norm && !is_layer_norm) ||
          (is_rms_norm && node.dtype() != bfloat16 &&
           node.dtype() != float16 && node.dtype() != float32) ||
          (is_layer_norm && node.dtype() != float32) ||
          node.inputs().size() != (is_layer_norm ? 3 : 2) ||
          claimed.count(node.id())) {
        continue;
      }
      const array& in = node.inputs()[0];
      if (in.dtype() != node.dtype() || in.shape() != node.shape() ||
          !is_op(&in, typeid(Add)) || in.inputs().size() != 2 ||
          in.inputs()[0].dtype() != node.dtype() ||
          in.inputs()[1].dtype() != node.dtype() ||
          in.inputs()[0].shape() != in.shape() ||
          in.inputs()[1].shape() != in.shape() ||
          claimed.count(in.id())) {
        continue;
      }
      norm_by_in.emplace(in.id(), &node);
    }
    for (const auto& node : tape) {
      auto it = norm_by_in.find(node.id());
      if (it == norm_by_in.end() || claimed.count(node.id())) {
        continue;
      }
      const array* norm = it->second;
      if (norm->ndim() == 0) {
        continue;
      }
      size_t row_length = norm->shape(-1);
      if (row_length == 0) {
        continue;
      }
      size_t rows = norm->size() / row_length;
      const array& w = norm->inputs()[1];
      if (rows == 0 || w.dtype() != norm->dtype() ||
          (w.size() != 1 && w.size() != row_length) ||
          norm->primitive().stream() != node.primitive().stream() ||
          norm->inputs()[0].primitive().stream() != node.primitive().stream()) {
        continue;
      }
      if (is_op(norm, typeid(fast::LayerNorm))) {
        const array& b = norm->inputs()[2];
        if (b.dtype() != norm->dtype() ||
            (b.size() != 1 && b.size() != row_length)) {
          continue;
        }
      }
      // Layout and readiness gate entirely at fire time (#944 review):
      // plan-time nodes are unscheduled, so their flags are meaningless.
      // The apple_norm_enabled device gate lives at fire time (it is
      // TU-local to primitives.cpp); a refused device un-plans on the
      // first fire and both nodes take today's route.
      const size_t index = state->add_norm_pairs.size();
      state->add_norm_roles.put_if_absent(node.id(), index);
      state->add_norm_roles.put_if_absent(norm->id(), index);
      state->add_norm_pairs.push_back(AddNormPair{{node, *norm}});
      claimed.put_if_absent(norm->id(), 1);
    }
  }

  // AsType(bf16 -> f32) -> RMSNorm fold: an unclaimed f32
  // fast::RMSNorm whose input is a private single-use AsType widening
  // bf16 to f32 folds into ONE FastRmsNormBF16InF32Vec4 dispatch; the
  // kernel binds the cast's bf16 source and widens in-register
  // (x << 16, the exact bits the standalone Cast kernel emits), so the
  // cast's dispatch and the f32 intermediate's round trip disappear
  // bit-identically. The claim marks the cast single-consumer, so it
  // never materializes. Layout, weight readiness, and the device gate
  // all check at fire time; a refusal un-plans the pair and both nodes
  // take their ordinary paths. MLX_OMARCHY_CAST_NORM_BF16IN=0 refuses
  // the fold at dispatch; =2 force-admits.
  {
    for (const auto& node : tape) {
      if (!is_op(&node, typeid(fast::RMSNorm)) ||
          node.dtype() != float32 || node.ndim() == 0 ||
          node.shape(-1) < 256 || (node.shape(-1) & 15) != 0 ||
          node.size() % node.shape(-1) != 0 ||
          node.inputs().size() != 2 || claimed.count(node.id())) {
        continue;
      }
      const array& in = node.inputs()[0];
      if (!is_op(&in, typeid(AsType)) || in.inputs().size() != 1 ||
          in.dtype() != float32 || in.shape() != node.shape() ||
          in.inputs()[0].dtype() != bfloat16 ||
          in.inputs()[0].shape() != in.shape() ||
          in.primitive().stream() != node.primitive().stream() ||
          claimed.count(in.id())) {
        continue;
      }
      auto* u = uses.find(in.id());
      if (u == nullptr || *u != 1 || !rope_norm_fold_node_private(in, 1)) {
        continue;
      }
      const array& w = node.inputs()[1];
      if (w.dtype() != float32 ||
          (w.size() != 1 && w.size() != node.shape(-1))) {
        continue;
      }
      const size_t index = state->cast_norm_pairs.size();
      state->cast_norm_roles.put_if_absent(in.id(), index);
      state->cast_norm_roles.put_if_absent(node.id(), index);
      state->cast_norm_pairs.push_back(CastNormPair{{in, node}});
      claimed.put_if_absent(in.id(), 1);
      claimed.put_if_absent(node.id(), 1);
    }
  }

  // RMSNorm -> RoPE fold: a plain two-input fast::RoPE whose input is a
  // single-use fast::RMSNorm output gets the norm computed inside the
  // rope dispatch (the FastRopeNorm build; bf16 only). The claimed norm
  // never schedules, so its dispatch and the normed tensor's round trip
  // disappear. KV-direct windows stay armed: the fold runs the fused
  // primitive on the tape rope node itself.
  if (rope_norm_fold_enabled()) {
    static int fold_trace = 0;
    const bool trace = omarchy::env_str("MLX_OMARCHY_ROPE_NORM_TRACE") != nullptr;
    size_t cand = 0;
    for (const array& node : tape) {
      if (!is_op(&node, typeid(fast::RoPE)) || node.inputs().size() != 2 ||
          node.dtype() != bfloat16 ||
          static_cast<const fast::RoPE&>(node.primitive()).has_norm()) {
        continue;
      }
      ++cand;
      const array& in = node.inputs()[0];
      // The rope input is the RMSNorm output itself or one view of it.
      const array* norm_p = nullptr;
      const array* view_p = nullptr;
      if (is_op(&in, typeid(fast::RMSNorm))) {
        norm_p = &in;
      } else if (
          is_op(&in, typeid(Transpose)) || is_op(&in, typeid(Reshape))) {
        view_p = &in;
        norm_p = in.inputs().size() == 1 ? lookup(in.inputs()[0]) : nullptr;
      }
      if (norm_p == nullptr || !is_op(norm_p, typeid(fast::RMSNorm)) ||
          norm_p->inputs().size() != 2 || uses[norm_p->id()] != 1 ||
          uses[in.id()] != 1 || !rope_norm_fold_node_private(*norm_p, 1) ||
          (view_p != nullptr && !rope_norm_fold_node_private(in, 1)) ||
          claimed.count(norm_p->id()) ||
          claimed.count(in.id()) || claimed.count(node.id()) ||
          in.dtype() != bfloat16) {
        if (trace && fold_trace < 4) {
          ++fold_trace;
          std::fprintf(
              stderr,
              "[rope-norm] rej: norm=%d ninputs=%zu uses_in=%zu "
              "claim_in=%d claim_rope=%d indt=%d prim=%s\n",
              norm_p != nullptr && is_op(norm_p, typeid(fast::RMSNorm)),
              in.inputs().size(),
              uses.count(in.id()) ? uses[in.id()] : 0,
              static_cast<int>(claimed.count(in.id())),
              static_cast<int>(claimed.count(node.id())),
              static_cast<int>(in.dtype().val()),
              in.has_primitive() ? in.primitive().name() : "<none>");
        }
        continue;
      }
      const array& n = *norm_p;
      const array& x = n.inputs()[0];
      const array& w = n.inputs()[1];
      // A view between norm and rope reads a row-major norm output, so
      // its layout replays bit-exact only over a row-major norm input.
      // (x is lazy at plan time; data_size is not populated until eval.)
      if (view_p != nullptr &&
          (!x.flags().row_contiguous ||
           in.offset() % in.itemsize() != 0 ||
           in.shape(-1) != x.shape(-1))) {
        if (trace && fold_trace < 8) {
          ++fold_trace;
          std::fprintf(
              stderr,
              "[rope-norm] rej-view: rowc=%d off=%lld in_d=%d x_d=%d\n",
              static_cast<int>(x.flags().row_contiguous),
              static_cast<long long>(in.offset()),
              in.shape(-1),
              x.shape(-1));
        }
        continue;
      }
      const auto& st =
          static_cast<const fast::RoPE&>(node.primitive()).state();
      const array& src = view_p != nullptr ? in : x;
      const int d = x.ndim() > 0 ? x.shape(-1) : 0;
      if (x.dtype() != bfloat16 || w.dtype() != bfloat16 ||
          w.size() != static_cast<size_t>(d) || d <= 0 || d > 256 ||
          (d % 2) != 0 || src.strides().back() != 1 || std::get<2>(st) ||
          !std::get<5>(st) ||
          fast::RoPE::use_fallback(node.primitive().stream())) {
        if (trace && fold_trace < 4) {
          ++fold_trace;
          std::fprintf(
              stderr,
              "[rope-norm] rej2: xdt=%d wdt=%d wsize=%zu d=%d sback=%lld "
              "trad=%d fwd=%d\n",
              static_cast<int>(x.dtype().val()),
              static_cast<int>(w.dtype().val()),
              w.size(),
              d,
              static_cast<long long>(x.strides().back()),
              static_cast<int>(std::get<2>(st)),
              static_cast<int>(std::get<5>(st)));
        }
        continue;
      }
      const size_t index = state->rope_norms.size();
      state->rope_norm_skip_roles.put_if_absent(n.id(), index);
      state->rope_norm_skip_roles.put_if_absent(in.id(), index);
      state->rope_norm_roles.put_if_absent(node.id(), index);
      state->rope_norms.push_back(RopeNormFold{
          n,
          node,
          view_p != nullptr ? std::optional<array>(in) : std::nullopt,
          x,
          w,
          n.primitive_ptr(),
          view_p != nullptr ? view_p->primitive_ptr() : nullptr,
          static_cast<const fast::RMSNorm&>(n.primitive()).state().second});
      claimed.put_if_absent(n.id(), 1);
      claimed.put_if_absent(in.id(), 1);
      claimed.put_if_absent(node.id(), 1);
    }
    if (trace && fold_trace < 8) {
      ++fold_trace;
      std::fprintf(
          stderr,
          "[rope-norm] planned=%zu cand=%zu\n",
          state->rope_norms.size(),
          cand);
    }
  }
  // Fused Q/K RMSNorm+RoPE+KV-cache-write+online-softmax BF16 decode SDPA
  // (HD=128 or HD=256, batch 1, q_len 1; MLX_OMARCHY_SDPA_ONLINE_ROPE=1).
  // Collapses FastRopeNormBF16(Q) + FastRopeNormBF16(K -> k_cache) +
  // SdpaDecodeOnline (plus optional SdpaOutgate epilogue) into a single
  // 1024-thread dispatch per attention layer.
  if (fused_chain_enabled()) {
    for (const array& sdpa : tape) {
      if (!is_op(&sdpa, typeid(fast::ScaledDotProductAttention)) ||
          sdpa.dtype() != bfloat16 || sdpa.ndim() != 4 ||
          sdpa.shape(0) < 1 || sdpa.shape(0) > 8 ||
          sdpa.shape(2) != 1 ||
          (sdpa.shape(3) != 128 && sdpa.shape(3) != 256) ||
          sdpa.inputs().size() != 3 ||
          (claimed.count(sdpa.id()) &&
           !state->sdpa_outgate_plans.count(sdpa.id()))) {
        continue;
      }
      const int head_dim = sdpa.shape(3);
      const array* q_rope = lookup(sdpa.inputs()[0]);
      const array* k_in = lookup(sdpa.inputs()[1]);
      const array& v_in = sdpa.inputs()[2];
      if (q_rope == nullptr || k_in == nullptr ||
          q_rope->dtype() != bfloat16 || k_in->dtype() != bfloat16 ||
          v_in.dtype() != bfloat16 || k_in->ndim() != 4 || v_in.ndim() != 4 ||
          k_in->shape(0) != sdpa.shape(0) || k_in->shape(3) != head_dim ||
          v_in.shape(0) != sdpa.shape(0) || v_in.shape(3) != head_dim ||
          k_in->shape(2) <= 0 || k_in->shape(1) <= 0 ||
          sdpa.shape(1) % k_in->shape(1) != 0) {
        continue;
      }
      const Device* sdpa_dev = stream_device(sdpa);
      const bool has_outgate = state->sdpa_outgate_plans.count(sdpa.id()) != 0;
      if (sdpa_dev == nullptr ||
          (has_outgate && sdpa.shape(0) != 1)) {
        // eval_gpu resolves the outgate plan only on the batch-1 dispatch;
        // a batched fold would silently drop the gate, so stay unfused.
        // (Outgate formation is itself batch-1 gated, so this is belt and
        // suspenders for any plan that slips through.)
        continue;
      }
      const bool q_fold_only = !sdpa_online_rope_enabled(
          sdpa_dev->capabilities(),
          static_cast<uint32_t>(k_in->shape(2)),
          head_dim,
          has_outgate);
      if (q_fold_only && sdpa.shape(0) != 1) {
        // The split-qrope fused kernel indexes a single batch row; only
        // the full online-rope path got the per-row batched dispatch.
        continue;
      }
      if (q_fold_only &&
          (has_outgate ||
           !sdpa_split_qrope_enabled(
               sdpa_dev->capabilities(),
               static_cast<uint32_t>(k_in->shape(2)),
               head_dim))) {
        continue;
      }
      if (!is_op(q_rope, typeid(fast::RoPE)) || uses[q_rope->id()] != 1 ||
          state->rope_redirect_roles.count(q_rope->id()) ||
          state->sdpa_online_rope_skip_roles.count(q_rope->id()) ||
          (claimed.count(q_rope->id()) &&
           !state->rope_norm_roles.count(q_rope->id()))) {
        continue;
      }
      if (q_fold_only) {
        // M2D-4: the online route is disabled on this part — fold only
        // the query's rope_rms_norm into the split-K pass 1
        // (SdpaDecodeSplitP1VBk64R4BF16Hd128Qrope); the K rope and the KV
        // cache write run the ordinary path. Full-rotary, forward,
        // non-traditional, norm-carrying only: the folded kernel
        // reproduces the shared-tree reduction at row length 128 and
        // always applies the weight chain, so plain ropes keep the
        // unfused route.
        const auto& qr =
            static_cast<const fast::RoPE&>(q_rope->primitive());
        const auto& qst = qr.state();
        const int rope_dims = std::get<1>(qst);
        if (!std::get<5>(qst) || std::get<2>(qst) || rope_dims != head_dim ||
            q_rope->inputs().size() < 2 || q_rope->inputs()[1].size() != 1 ||
            q_rope->inputs()[1].dtype() != int32 ||
            q_rope->primitive().stream() != sdpa.primitive().stream()) {
          continue;
        }
        auto* q_fold_ptr = state->rope_norm_roles.find(q_rope->id());
        const bool q_inline_norm =
            qr.has_norm() && q_rope->inputs().size() == 3;
        const bool q_folded_norm = q_fold_ptr != nullptr && !qr.has_norm();
        bool has_norm = false;
        float eps = 0.0f;
        int q_fold_idx = -1;
        array q_raw = q_rope->inputs()[0];
        std::optional<array> q_weight;
        std::optional<array> q_view;
        std::shared_ptr<Primitive> q_view_prim;
        if (q_inline_norm) {
          if (q_rope->inputs()[2].dtype() != bfloat16 ||
              q_rope->inputs()[2].size() != static_cast<size_t>(head_dim)) {
            continue;
          }
          has_norm = true;
          eps = qr.norm_eps();
          q_weight = q_rope->inputs()[2];
        } else if (q_folded_norm) {
          const auto& qf = state->rope_norms[*q_fold_ptr];
          if (qf.w.size() != static_cast<size_t>(head_dim)) {
            continue;
          }
          has_norm = true;
          eps = qf.eps;
          q_fold_idx = static_cast<int>(*q_fold_ptr);
          q_raw = qf.x;
          q_weight = qf.w;
          q_view = qf.view;
          q_view_prim = qf.view_prim;
        } else {
          continue;
        }
        if (q_raw.dtype() != bfloat16) {
          continue;
        }
        const size_t plan_idx = state->sdpa_online_rope_plans.size();
        state->sdpa_online_rope_plans.push_back(SdpaOnlineRopePlan{
            *q_rope,
            *q_rope,
            sdpa,
            q_raw,
            q_raw,
            q_rope->inputs()[1],
            q_weight,
            q_weight,
            q_view,
            q_view,
            q_view_prim,
            q_view_prim,
            q_rope->primitive_ptr(),
            q_rope->primitive_ptr(),
            q_rope->inputs(),
            q_rope->inputs(),
            q_fold_idx,
            -1,
            0u,
            has_norm,
            eps,
            std::get<3>(qst),
            std::get<4>(qst),
            rope_dims,
            SdpaOnlineRopeCtx{},
            false,
            false,
            true,
            SdpaOnlineRopePlan::State::pending});
        state->sdpa_online_rope_skip_roles.emplace(q_rope->id(), plan_idx);
        state->sdpa_online_rope_roles.emplace(sdpa.id(), plan_idx);
        claimed.put_if_absent(q_rope->id(), 1);
        claimed.put_if_absent(sdpa.id(), 1);
        continue;
      }
      const array* k_su = k_in;
      if (is_op(k_su, typeid(Slice)) && !k_su->inputs().empty()) {
        k_su = lookup(k_su->inputs()[0]);
      }
      if (k_su == nullptr || !is_op(k_su, typeid(SliceUpdate))) {
        continue;
      }
      auto su_it = state->slice_update_roles.find(k_su->id());
      if (su_it == nullptr) {
        continue;
      }
      const size_t pair_idx = *su_it;
      const auto& pair = state->slice_update_pairs[pair_idx];
      // windows[1] empty is the keys-only batched-decode mode: the
      // values member evaluates on the ordinary path instead of a
      // producer-direct store.
      if (!pair.direct || !pair.windows[0].has_value() ||
          (!pair.windows[1].has_value() && sdpa.shape(0) <= 1) ||
          pair.windows[0]->node.id() != k_su->id() ||
          state->sdpa_online_rope_su_roles.count(k_su->id())) {
        continue;
      }
      const array* k_rope = lookup(k_su->inputs()[1]);
      if (k_rope == nullptr || !is_op(k_rope, typeid(fast::RoPE)) ||
          uses[k_rope->id()] != 1 || k_rope->dtype() != bfloat16 ||
          state->sdpa_online_rope_skip_roles.count(k_rope->id()) ||
          (claimed.count(k_rope->id()) &&
           !state->rope_norm_roles.count(k_rope->id()))) {
        continue;
      }
      auto red_it = state->rope_redirect_roles.find(k_rope->id());
      if (red_it == nullptr || *red_it != pair_idx) {
        continue;
      }
      if (q_rope->primitive().stream() != sdpa.primitive().stream() ||
          k_rope->primitive().stream() != sdpa.primitive().stream()) {
        continue;
      }
      const auto& qr = static_cast<const fast::RoPE&>(q_rope->primitive());
      const auto& kr = static_cast<const fast::RoPE&>(k_rope->primitive());
      const auto& qst = qr.state();
      const auto& kst = kr.state();
      // Forward, non-traditional, matching rotary dims (128 for HD=128; any
      // even 2..256 for HD=256), matching base/scale, shared scalar offset.
      const int rope_dims = std::get<1>(qst);
      const bool dims_ok = rope_dims == std::get<1>(kst) &&
          (head_dim == 128
               ? rope_dims == 128
               : (rope_dims > 0 && (rope_dims % 2) == 0 &&
                  rope_dims <= head_dim));
      if (!std::get<5>(qst) || !std::get<5>(kst) || std::get<2>(qst) ||
          std::get<2>(kst) || !dims_ok ||
          std::get<3>(qst) != std::get<3>(kst) ||
          std::get<4>(qst) != std::get<4>(kst) ||
          q_rope->inputs().size() < 2 || k_rope->inputs().size() < 2 ||
          q_rope->inputs()[1].size() != 1 ||
          q_rope->inputs()[1].dtype() != int32 ||
          !rope_offset_shared(q_rope->inputs()[1], k_rope->inputs()[1])) {
        continue;
      }
      auto* q_fold_ptr = state->rope_norm_roles.find(q_rope->id());
      auto* k_fold_ptr = state->rope_norm_roles.find(k_rope->id());
      const bool q_inline_norm = qr.has_norm() && q_rope->inputs().size() == 3;
      const bool k_inline_norm = kr.has_norm() && k_rope->inputs().size() == 3;
      const bool q_folded_norm = q_fold_ptr != nullptr && !qr.has_norm();
      const bool k_folded_norm = k_fold_ptr != nullptr && !kr.has_norm();
      const bool q_plain = !qr.has_norm() && q_rope->inputs().size() == 2 &&
          q_fold_ptr == nullptr;
      const bool k_plain = !kr.has_norm() && k_rope->inputs().size() == 2 &&
          k_fold_ptr == nullptr;
      bool has_norm = false;
      float eps = 0.0f;
      int q_fold_idx = -1;
      int k_fold_idx = -1;
      array q_raw = q_rope->inputs()[0];
      array k_raw = k_rope->inputs()[0];
      std::optional<array> q_weight;
      std::optional<array> k_weight;
      std::optional<array> q_view;
      std::optional<array> k_view;
      std::shared_ptr<Primitive> q_view_prim;
      std::shared_ptr<Primitive> k_view_prim;
      if (q_inline_norm && k_inline_norm) {
        if (qr.norm_eps() != kr.norm_eps() ||
            q_rope->inputs()[2].dtype() != bfloat16 ||
            k_rope->inputs()[2].dtype() != bfloat16 ||
            q_rope->inputs()[2].size() != static_cast<size_t>(head_dim) ||
            k_rope->inputs()[2].size() != static_cast<size_t>(head_dim)) {
          continue;
        }
        has_norm = true;
        eps = qr.norm_eps();
        q_weight = q_rope->inputs()[2];
        k_weight = k_rope->inputs()[2];
      } else if (q_folded_norm && k_folded_norm) {
        const auto& qf = state->rope_norms[*q_fold_ptr];
        const auto& kf = state->rope_norms[*k_fold_ptr];
        if (qf.eps != kf.eps ||
            qf.w.size() != static_cast<size_t>(head_dim) ||
            kf.w.size() != static_cast<size_t>(head_dim)) {
          continue;
        }
        has_norm = true;
        eps = qf.eps;
        q_fold_idx = static_cast<int>(*q_fold_ptr);
        k_fold_idx = static_cast<int>(*k_fold_ptr);
        q_raw = qf.x;
        k_raw = kf.x;
        q_weight = qf.w;
        k_weight = kf.w;
        q_view = qf.view;
        k_view = kf.view;
        q_view_prim = qf.view_prim;
        k_view_prim = kf.view_prim;
      } else if (q_plain && k_plain) {
        has_norm = false;
      } else {
        continue;
      }
      if (q_raw.dtype() != bfloat16 || k_raw.dtype() != bfloat16) {
        continue;
      }
      const size_t plan_idx = state->sdpa_online_rope_plans.size();
      state->sdpa_online_rope_plans.push_back(SdpaOnlineRopePlan{
          *q_rope,
          *k_rope,
          sdpa,
          q_raw,
          k_raw,
          q_rope->inputs()[1],
          q_weight,
          k_weight,
          q_view,
          k_view,
          q_view_prim,
          k_view_prim,
          q_rope->primitive_ptr(),
          k_rope->primitive_ptr(),
          q_rope->inputs(),
          k_rope->inputs(),
          q_fold_idx,
          k_fold_idx,
          pair_idx,
          has_norm,
          eps,
          std::get<3>(qst),
          std::get<4>(qst),
          rope_dims,
          SdpaOnlineRopeCtx{},
          false,
          false,
          false,
          SdpaOnlineRopePlan::State::pending});
      state->sdpa_online_rope_skip_roles.emplace(q_rope->id(), plan_idx);
      state->sdpa_online_rope_skip_roles.emplace(k_rope->id(), plan_idx);
      state->sdpa_online_rope_su_roles.emplace(pair.nodes[0].id(), plan_idx);
      state->sdpa_online_rope_su_roles.emplace(pair.nodes[1].id(), plan_idx);
      state->sdpa_online_rope_roles.emplace(sdpa.id(), plan_idx);
      claimed.put_if_absent(q_rope->id(), 1);
      claimed.put_if_absent(k_rope->id(), 1);
      claimed.put_if_absent(sdpa.id(), 1);
    }
    if (omarchy::env_str("MLX_OMARCHY_SDPA_ROPE_TRACE") != nullptr &&
        !state->sdpa_online_rope_plans.empty()) {
      static int sr_trace = 0;
      if (sr_trace < 4) {
        ++sr_trace;
        std::fprintf(
            stderr,
            "[sdpa-rope] planned=%zu\n",
            state->sdpa_online_rope_plans.size());
      }
    }
  }
  // RMSNorm + RMSNorm pair plan (DEC-29): two same-shape same-eps bf16
  // RMSNorm nodes whose row_length fits one half-workgroup (<= 128)
  // fuse into one FastRmsNormPair128BF16 dispatch when the first member
  // evaluates — lanes 0-127 normalize the first tensor's row, lanes
  // 128-255 the second's, bit-identical to the two solo dispatches (the
  // solo kernel's stride-128 tree step only ever adds zeros). The GDN
  // per-head q/k norms ([1,16,128]) are the driver. Pairing runs only
  // where measured (norm_pair128_default_part, MLX_OMARCHY_NORM_PAIR128
  // =1/0 overrides); any runtime refusal un-plans the pair and both
  // nodes take the ordinary RMSNorm path unchanged.
  if (fused_chain_enabled()) {
    std::vector<const array*> norm_nodes;
    for (const array& node : tape) {
      if (!is_op(&node, typeid(fast::RMSNorm)) || node.inputs().size() != 2 ||
          node.dtype() != bfloat16 || node.ndim() == 0 ||
          claimed.count(node.id())) {
        continue;
      }
      const int64_t row_length = node.shape(-1);
      if (row_length <= 0 || row_length > 128 ||
          node.size() % row_length != 0) {
        continue;
      }
      const array& w = node.inputs()[1];
      if (w.dtype() != bfloat16 ||
          (w.size() != 1 && w.size() != row_length)) {
        continue;
      }
      const Device* d = stream_device(node);
      if (d == nullptr ||
          !norm_norm_pair_enabled(d->capabilities().device_name)) {
        continue;
      }
      norm_nodes.push_back(&node);
    }
    static const bool nn_trace =
        omarchy::env_str("MLX_OMARCHY_NORM_PAIR_TRACE") != nullptr;
    if (nn_trace && !norm_nodes.empty()) {
      std::fprintf(stderr, "[nn-pair] tape eligible=%zu\n", norm_nodes.size());
    }
    size_t i = 1;
    while (i < norm_nodes.size()) {
      const array& first = *norm_nodes[i - 1];
      const array& second = *norm_nodes[i];
      const float first_eps =
          static_cast<const fast::RMSNorm&>(first.primitive()).state().second;
      const float second_eps =
          static_cast<const fast::RMSNorm&>(second.primitive()).state().second;
      const array& first_in = first.inputs()[0];
      const array& second_in = second.inputs()[0];
      if (first_eps != second_eps || first.shape() != second.shape() ||
          first.primitive().stream() != second.primitive().stream() ||
          first_in.id() == second_in.id() || first.id() == second_in.id() ||
          second.id() == first_in.id()) {
        static const bool nn_trace =
            omarchy::env_str("MLX_OMARCHY_NORM_PAIR_TRACE") != nullptr;
        if (nn_trace) {
          std::fprintf(
              stderr,
              "[nn-pair] refuse eps(%d) shape(%d) stream(%d) ids(%d%d%d)\n",
              first_eps != second_eps, first.shape() != second.shape(),
              first.primitive().stream() != second.primitive().stream(),
              first_in.id() == second_in.id(), first.id() == second_in.id(),
              second.id() == first_in.id());
        }
        i += 1;
        continue;
      }
      const size_t index = state->norm_norm_pairs.size();
      state->norm_norm_roles.put_if_absent(first.id(), index);
      state->norm_norm_roles.put_if_absent(second.id(), index);
      state->norm_norm_pairs.push_back(NormNormPair{{first, second}});
      i += 2;
    }
  }

  // Decode RoPE pair plan: two adjacent forward RoPE nodes sharing one
  // scalar offset input, one stream, float16 storage, identical rope
  // state (dims, traditional, base, scale, forward; no freqs), and no
  // passthrough tail (dims == last-axis extent) fuse into ONE
  // FastTrioRopePairF16 rope-pair dispatch when the first member evaluates.
  // The keys side keeps any planned producer-direct KV window; the
  // query side must not be one. Any runtime refusal un-plans the pair
  // and both nodes take the ordinary RoPE path unchanged.
  // (bf16 streams are covered by the F6 SliceUpdate pair widening below,
  // not by this f16-only rope-pair plan.)
  // Per node: MLX_OMARCHY_FUSED_TRIO for the device that executes it,
  // independent of MLX_OMARCHY_FUSED_GEMV.
  {
    RopePairScanTrace trace;
    // The RoPE nodes of one decode step are NOT tape-adjacent: each
    // rope call materializes its scalar offset between them and the
    // cache write views interleave, so collect the rope subsequence in
    // tape order and pair consecutive members (query, key).
    if (omarchy::env_str("MLX_OMARCHY_TRIO_TRACE") != nullptr) {
      size_t rope_ops = 0;
      size_t trio_ok = 0;
      for (const auto& node : tape) {
        if (is_op(&node, typeid(fast::RoPE))) {
          rope_ops += 1;
          trio_ok += node_trio_enabled(node) ? 1 : 0;
        }
      }
      std::fprintf(
          stderr,
          "[trio-scan] tape=%zu rope_ops=%zu trio_ok=%zu\n",
          tape.size(),
          rope_ops,
          trio_ok);
    }
    std::vector<const array*> rope_nodes;
    // The bf16 norm pair defaults on where FastRopeNormPairSg128BF16 is
    // admitted (G16S) and is opt-in elsewhere (MLX_OMARCHY_ROPE_NORM_PAIR=1);
    // off, norm ropes keep their solo paths and the scan pairs f16 ropes.
    for (const auto& node : tape) {
      if (!is_op(&node, typeid(fast::RoPE)) || !node_trio_enabled(node)) {
        continue;
      }
      const Device* rope_dev = stream_device(node);
      const int rope_seq_len =
          node.ndim() >= 2 ? node.shape(-2) : 1;
      const bool norm_pair_on = rope_dev != nullptr &&
          rope_norm_pair_enabled(
              rope_dev->capabilities().device_name, rope_seq_len);
      const auto& node_rope =
          static_cast<const fast::RoPE&>(node.primitive());
      // A bf16 rope the RMSNorm->RoPE fold claimed (or a 3-input
      // rope_rms_norm carrying its weight) pairs through the
      // FastRopeNormPair kernels; the pair absorbs the fold so its
      // claimed norm nodes stay skipped. Plain ropes keep the 2-input
      // f16 contract.
      const bool norm_rope =
          norm_pair_on &&
          (state->rope_norm_roles.count(node.id()) ||
           (node.inputs().size() == 3 && node_rope.has_norm()));
      if (node.inputs().size() != 2 && !norm_rope) {
        trace.rej_node_inputs += 1;
        continue;
      }
      if (node.inputs()[1].size() != 1) {
        trace.rej_node_offset += 1;
        continue;
      }
      if (node.dtype() != float16 &&
          !(norm_rope && node.dtype() == bfloat16)) {
        trace.rej_node_dtype += 1;
        continue;
      }
      if (!std::get<5>(
              static_cast<const fast::RoPE&>(node.primitive()).state())) {
        trace.rej_node_notforward += 1;
        continue;
      }
      if (trace.rope_shapes.size() < 6) {
        trace.rope_shapes.push_back(
            "idx" + std::to_string(static_cast<long>(&node - &tape.front())) +
            ":" + std::to_string(node.shape(-2)) + "x" +
            std::to_string(node.shape(-1)) + ":f" +
            std::to_string(std::get<1>(
                static_cast<const fast::RoPE&>(node.primitive()).state())) +
            ":off" +
            std::to_string(node.inputs()[1].status() ==
                           array::Status::available));
      }
      rope_nodes.push_back(&node);
    }
    trace.rope_nodes = rope_nodes.size();
    // Greedy sliding pairing: a stray unpairable rope node (47 vs 48 in
    // one measured plan) shifts fixed-parity pairs onto cross-layer
    // neighbors the runtime would have to refuse, so slide by one on a
    // failed pair instead.
    size_t i = 1;
    while (i < rope_nodes.size()) {
      const array& first = *rope_nodes[i - 1];
      const array& second = *rope_nodes[i];
      const auto& rope_first =
          static_cast<const fast::RoPE&>(first.primitive());
      const auto& rope_second =
          static_cast<const fast::RoPE&>(second.primitive());
      auto fold_index_of = [&](const array& n) -> int {
        auto it = state->rope_norm_roles.find(n.id());
        return it ? static_cast<int>(*it) : -1;
      };
      const int fold_first = fold_index_of(first);
      const int fold_second = fold_index_of(second);
      // Both sides take the same form: two plain ropes, two fold-claimed
      // ropes with one eps, or two 3-input rope_rms_norm ropes. A
      // fold/3-input mix is exotic enough to leave to the ordinary
      // paths.
      const bool first_3in =
          first.inputs().size() == 3 && rope_first.has_norm();
      const bool second_3in =
          second.inputs().size() == 3 && rope_second.has_norm();
      const bool fold_pair = fold_first >= 0 && fold_second >= 0;
      const bool prim_pair = first_3in && second_3in;
      if (rope_second.state() != rope_first.state() ||
          (fold_first >= 0) != (fold_second >= 0) ||
          first_3in != second_3in || (!fold_pair && !prim_pair &&
          (fold_first >= 0 || first_3in)) ||
          (fold_pair &&
           (state->rope_norms[fold_first].eps !=
            state->rope_norms[fold_second].eps)) ||
          (prim_pair && rope_first.norm_eps() != rope_second.norm_eps()) ||
          std::get<1>(rope_first.state()) % 2 != 0 ||
          first.primitive().stream() != second.primitive().stream()) {
        trace.rej_state += 2;
        i += 1;
        continue;
      }
      if (!rope_offset_shared(first.inputs()[1], second.inputs()[1])) {
        trace.rej_offset += 2;
        i += 1;
        continue;
      }
      const int pair_dims = std::get<1>(rope_first.state());
      if (first.shape().size() != second.shape().size() ||
          first.shape(-1) != second.shape(-1) ||
          first.shape(-2) != second.shape(-2) ||
          pair_dims > first.shape(-1) ||
          (pair_dims < first.shape(-1) &&
           (first.shape(-2) != 1 || (first.shape(-1) % 2) != 0 ||
            (pair_dims / 2) % 2 != 0))) {
        trace.rej_shape += 2;
        i += 1;
        continue;
      }
      // A fold-claimed rope's only claim is the fold the pair absorbs
      // (the fold itself refuses already-claimed ropes), so its claim
      // does not block pairing; any other claim does.
      auto non_fold_claim = [&](const array& n) {
        return claimed.count(n.id()) &&
            !state->rope_norm_roles.count(n.id());
      };
      if (non_fold_claim(first) || non_fold_claim(second)) {
        trace.rej_claimed += 2;
        i += 1;
        continue;
      }
      if (state->rope_redirect_roles.count(first.id())) {
        trace.rej_redirect += 2;
        i += 1;
        continue;
      }
      const size_t index = state->rope_pairs.size();
      state->rope_pair_roles.put_if_absent(first.id(), index);
      state->rope_pair_roles.put_if_absent(second.id(), index);
      RopePair new_pair{{first, second}};
      new_pair.norm_folds = {fold_first, fold_second};
      state->rope_pairs.push_back(std::move(new_pair));
      claimed.put_if_absent(first.id(), 1);
      claimed.put_if_absent(second.id(), 1);
      trace.pairs += 1;
      i += 2;
    }
    static int trio_trace_plans = 0;
    if (omarchy::env_str("MLX_OMARCHY_TRIO_TRACE") != nullptr &&
        trace.rope_nodes > 0 && trio_trace_plans < 3) {
      ++trio_trace_plans;
      std::fprintf(
          stderr,
          "[trio-plan] rope_nodes=%zu rope_forward_scalar=%zu "
          "rej_node_inputs=%zu rej_node_offset=%zu rej_node_dtype=%zu "
          "rej_node_notforward=%zu rej_state=%zu rej_offset=%zu "
          "rej_shape=%zu rej_claimed=%zu rej_redirect=%zu "
          "pairs_planned=%zu rope_neighbor_after=%s rope_shapes=%s\n",
          trace.rope_nodes,
          trace.rope_forward_scalar,
          trace.rej_node_inputs,
          trace.rej_node_offset,
          trace.rej_node_dtype,
          trace.rej_node_notforward,
          trace.rej_state,
          trace.rej_offset,
          trace.rej_shape,
          trace.rej_claimed,
          trace.rej_redirect,
          trace.pairs,
          joined_rope_neighbors(trace.rope_neighbor_after).c_str(),
          joined_rope_neighbors(trace.rope_shapes).c_str());
    }
  }

  // Quantized-embedding prologue fold: a dequantize-direction
  // fast::Quantize whose three inputs each trace through single-use
  // Squeeze/Reshape/ExpandDims views to a Gather taking one full row of
  // a table on axis 0 by the same index array gets one gather-dequant
  // dispatch; the gathers, views and dequantize never run on their
  // own. Word-pack affine dequantize only (bits 2/4/8); anything else
  // keeps the ordinary path. MLX_OMARCHY_PROLOGUE_FOLD=0 disables.
  const bool prologue_fold =
      omarchy::env_str("MLX_OMARCHY_PROLOGUE_FOLD") == nullptr ||
      env_flag("MLX_OMARCHY_PROLOGUE_FOLD");
  for (const auto& node : tape) {
    if (!prologue_fold) {
      break;
    }
    if (!is_op(&node, typeid(fast::Quantize)) ||
        node.inputs().size() != 3 || claimed.count(node.id())) {
      continue;
    }
    const auto qst =
        static_cast<const fast::Quantize&>(node.primitive()).state();
    const int group_size = std::get<1>(qst);
    const int bits = std::get<2>(qst);
    const auto mode = std::get<3>(qst);
    const bool dequantize = std::get<4>(qst);
    if (!dequantize || mode != QuantizationMode::Affine ||
        (bits != 2 && bits != 4 && bits != 8) || group_size <= 0 ||
        (group_size * bits) % 32 != 0) {
      continue;
    }
    std::vector<const array*> gathers(3, nullptr);
    std::vector<std::vector<const array*>> arm_views(3);
    const array* ids = nullptr;
    bool ok = true;
    for (int arm = 0; arm < 3 && ok; ++arm) {
      const array* cur = lookup(node.inputs()[arm]);
      while (ok && cur != nullptr &&
             (is_op(cur, typeid(Squeeze)) || is_op(cur, typeid(Reshape)) ||
              is_op(cur, typeid(ExpandDims)))) {
        if (uses[cur->id()] != 1 || cur->inputs().size() != 1 ||
            claimed.count(cur->id())) {
          ok = false;
          break;
        }
        arm_views[arm].push_back(cur);
        cur = lookup(cur->inputs()[0]);
      }
      if (!ok || cur == nullptr || !is_op(cur, typeid(Gather)) ||
          uses[cur->id()] != 1 || claimed.count(cur->id()) ||
          cur->inputs().size() != 2 ||
          cur->primitive().stream() != node.primitive().stream()) {
        break;
      }
      const auto gst =
          static_cast<const Gather&>(cur->primitive()).state();
      const array& table = cur->inputs()[0];
      // Single full-row take on axis 0: slice covers row 0..1 plus the
      // table's remaining extents in full.
      if (gst.first.size() != 1 || gst.first[0] != 0 ||
          gst.second.size() != static_cast<size_t>(table.ndim()) ||
          table.ndim() != 2 || gst.second[0] != 1 ||
          gst.second[1] != table.shape(1)) {
        break;
      }
      const array* idx = &cur->inputs()[1];
      if (ids == nullptr) {
        ids = idx;
      } else if (idx->id() != ids->id()) {
        break;
      }
      gathers[arm] = cur;
    }
    if (gathers[0] == nullptr || gathers[1] == nullptr ||
        gathers[2] == nullptr || ids == nullptr) {
      continue;
    }
    const array& w = gathers[0]->inputs()[0];
    const array& scales = gathers[1]->inputs()[0];
    const array& biases = gathers[2]->inputs()[0];
    const int64_t nrows = ids->size();
    const int64_t words_per_row = w.shape(1);
    const int64_t groups_per_row = scales.shape(1);
    const int64_t elems_per_row = words_per_row * (32 / bits);
    if (w.shape(0) != scales.shape(0) || w.shape(0) != biases.shape(0) ||
        scales.shape(1) != biases.shape(1) ||
        elems_per_row % group_size != 0 ||
        groups_per_row * group_size != elems_per_row ||
        node.size() != nrows * elems_per_row || nrows <= 0 ||
        (ids->dtype() != int32 && ids->dtype() != uint32) ||
        w.dtype() != uint32 || scales.dtype() != node.dtype() ||
        biases.dtype() != node.dtype() ||
        (node.dtype() != float32 && node.dtype() != float16 &&
         node.dtype() != bfloat16)) {
      continue;
    }
    std::vector<PrologueFold::ReplayStep> replay;
    for (int arm = 0; arm < 3; ++arm) {
      replay.push_back(
          PrologueFold::ReplayStep{
              *gathers[arm],
              gathers[arm]->primitive_ptr(),
              gathers[arm]->inputs()});
      for (auto it = arm_views[arm].rbegin(); it != arm_views[arm].rend();
           ++it) {
        replay.push_back(
            PrologueFold::ReplayStep{
                **it, (*it)->primitive_ptr(), (*it)->inputs()});
      }
    }
    const size_t index = state->prologue_folds.size();
    state->prologue_fold_roles.put_if_absent(node.id(), index);
    for (const auto& step : replay) {
      state->prologue_skip_roles.put_if_absent(step.node.id(), index);
      claimed.put_if_absent(step.node.id(), 1);
    }
    claimed.put_if_absent(node.id(), 1);
    state->prologue_folds.push_back(PrologueFold{
        node,
        *ids,
        w,
        scales,
        biases,
        std::move(replay),
        bits,
        group_size,
        words_per_row,
        groups_per_row,
        nrows,
        std::nullopt,
        std::nullopt,
        0.0f,
        false,
        PrologueFold::State::pending});
    // G14C-gated fused embedding GatherDequantBF16 + FastRmsNormAppleBF16
    // (MLX_OMARCHY_PROLOGUE_NORM): eliminates 1 serial CDM barrier + 1-WG gather.
    const Device* pn_dev = stream_device(node);
    if (pn_dev != nullptr &&
        omarchy::prologue_norm_default_part(
            pn_dev->hardware_capabilities().device_name) &&
        node.dtype() == bfloat16 && nrows == 1 && bits == 4 &&
        group_size == 64 &&
        (elems_per_row == 2048 || elems_per_row == 2560 ||
         elems_per_row == 4096)) {
      for (const auto& cand : tape) {
        if (!is_op(&cand, typeid(fast::RMSNorm)) || cand.inputs().size() != 2 ||
            claimed.count(cand.id()) || cand.dtype() != bfloat16 ||
            cand.primitive().stream() != node.primitive().stream() ||
            lookup(cand.inputs()[1]) != nullptr ||
            cand.size() != node.size()) {
          continue;
        }
        const array* cin = &cand.inputs()[0];
        bool match_in = (cin->id() == node.id());
        if (!match_in) {
          const array* v = lookup(*cin);
          if (v != nullptr &&
              (is_op(v, typeid(Reshape)) || is_op(v, typeid(Squeeze)) ||
               is_op(v, typeid(ExpandDims))) &&
              v->inputs().size() == 1 && v->inputs()[0].id() == node.id()) {
            match_in = true;
          }
        }
        if (!match_in) {
          continue;
        }
        const array& nw = cand.inputs()[1];
        if (nw.dtype() != bfloat16 ||
            (nw.size() != static_cast<size_t>(elems_per_row) &&
             nw.size() != 1u)) {
          continue;
        }
        const float eps =
            static_cast<const fast::RMSNorm&>(cand.primitive()).state().second;
        auto& pf = state->prologue_folds[index];
        pf.norm_out = cand;
        pf.norm_weight = nw;
        pf.norm_eps = eps;
        state->prologue_norm_skip_roles.put_if_absent(cand.id(), index);
        claimed.put_if_absent(cand.id(), 1);
        break;
      }
    }
  }
  // Fused MoE down-projection GatherQMM(Q4, gs=64, m==1, bf16) + weighted
  // expert sum (Form A: f32 scores + bf16 cast; Form B: bf16 scores).
  // Runs before MoeWeightedSumFold so Q4 decode/small-M sites fold directly
  // into GatherQmmQ4W2R4S8BF16 (params.flags & 1u, 0-ULP bit-exact).
  // Default ON; MLX_OMARCHY_GATHER_Q4_WSUM=0 or MLX_OMARCHY_GATHER_QMM_WORD=0 disables.
  {
    const char* gqw_env = omarchy::env_str("MLX_OMARCHY_GATHER_Q4_WSUM");
    const char* word_env = omarchy::env_str("MLX_OMARCHY_GATHER_QMM_WORD");
    const bool gqw_enabled =
        (gqw_env == nullptr || gqw_env[0] == '\0' ||
         std::strcmp(gqw_env, "0") != 0) &&
        (word_env == nullptr || word_env[0] != '0');
    if (gqw_enabled) {
      auto use_count = [&](const array& value) {
        auto* it = uses.find(value.id());
        return it == nullptr ? size_t{0} : *it;
      };
      auto is_const_zero_lhs = [&](const array& leaf) -> bool {
        const array* cur = &leaf;
        for (int hop = 0; hop < 4; ++hop) {
          const array* tn = lookup(*cur);
          if (tn == nullptr) {
            return false;
          }
          if (is_op(tn, typeid(Broadcast)) || is_op(tn, typeid(Reshape)) ||
              is_op(tn, typeid(ExpandDims))) {
            if (tn->inputs().size() != 1) {
              return false;
            }
            cur = &tn->inputs()[0];
            continue;
          }
          if (is_op(tn, typeid(Arange)) && tn->dtype() == uint32 &&
              tn->size() == 1) {
            const auto [st, sp, step] =
                static_cast<const Arange&>(tn->primitive()).state();
            (void)sp;
            (void)step;
            return st == 0.0;
          }
          return false;
        }
        return false;
      };
      auto is_identity_lhs = [&](const array& leaf, int64_t expected_count) -> bool {
        const array* cur = &leaf;
        for (int hop = 0; hop < 4; ++hop) {
          const array* tn = lookup(*cur);
          if (tn == nullptr) {
            return false;
          }
          if (is_op(tn, typeid(Reshape)) || is_op(tn, typeid(ExpandDims)) ||
              is_op(tn, typeid(Squeeze))) {
            if (tn->inputs().size() != 1) {
              return false;
            }
            cur = &tn->inputs()[0];
            continue;
          }
          if (is_op(tn, typeid(Arange)) && tn->dtype() == uint32 &&
              static_cast<int64_t>(tn->size()) == expected_count) {
            const auto [st, sp, step] =
                static_cast<const Arange&>(tn->primitive()).state();
            (void)sp;
            return st == 0.0 && step == 1.0;
          }
          return false;
        }
        return false;
      };
      const char* epi_env = omarchy::env_str("MLX_OMARCHY_GATHER_Q4_MOE_EPI");
      const bool moe_epi_enabled =
          (epi_env == nullptr || epi_env[0] == '\0' ||
           std::strcmp(epi_env, "0") != 0);
      for (const auto& red : tape) {
        if (claimed.count(red.id())) {
          continue;
        }
        const bool is_combine_op = is_op(&red, typeid(fast::InklingMoeCombine));
        if (!is_combine_op &&
            (!is_op(&red, typeid(Reduce)) ||
             (red.dtype() != float32 && red.dtype() != bfloat16 &&
              red.dtype() != float16) ||
             red.ndim() < 2 || red.inputs().size() != 1)) {
          continue;
        }
        const Stream st = red.primitive().stream();
        auto is_priv = [&](const array* n) -> bool {
          return n != nullptr && !claimed.count(n->id()) &&
              n->primitive().stream() == st && use_count(*n) == 1 &&
              rope_norm_fold_node_private(*n, 1);
        };
        bool is_f32_form = false;
        Dtype out_dtype = bfloat16;
        bool is_f16 = false;
        const array* out_node = &red;
        const array* red_sq = nullptr;
        const array* mul = nullptr;
        const array* g_f32 = nullptr;
        const array* scores = nullptr;
        const array* exp_bf16 = nullptr;
        std::uintptr_t scores_parent_id = 0;
        int64_t d_dim = 0;
        int64_t top_k = 0;
        int64_t m_tokens = 0;
        int64_t index_count = 0;
        size_t expected_exp_size = 0;
        if (is_combine_op) {
          if (red.dtype() != bfloat16 || red.inputs().size() != 2 ||
              red.ndim() < 1) {
            continue;
          }
          const array& exp_in = red.inputs()[0];
          const array& wt_in = red.inputs()[1];
          if (exp_in.dtype() != bfloat16 || wt_in.dtype() != float32 ||
              exp_in.ndim() < 2) {
            continue;
          }
          d_dim = exp_in.shape(-1);
          top_k = exp_in.shape(-2);
          if (d_dim < 8 || (d_dim % 8) != 0 || top_k < 2 || top_k > 16) {
            continue;
          }
          m_tokens = exp_in.size() / (top_k * d_dim);
          index_count = m_tokens * top_k;
          if (m_tokens < 1 || m_tokens > 16 ||
              static_cast<int64_t>(exp_in.size()) != index_count * d_dim ||
              static_cast<int64_t>(wt_in.size()) != index_count ||
              static_cast<int64_t>(red.size()) != m_tokens * d_dim ||
              red.shape(-1) != d_dim) {
            continue;
          }
          is_f32_form = true;
          out_dtype = bfloat16;
          is_f16 = false;
          scores = &wt_in;
          scores_parent_id = red.id();
          exp_bf16 = &exp_in;
          expected_exp_size = exp_in.size();
        } else {
          const auto& red_prim = static_cast<const Reduce&>(red.primitive());
          const auto& [reduce_type, axes] = red_prim.state();
          if (reduce_type != Reduce::Sum || axes.size() != 1 ||
              axes[0] != red.ndim() - 2) {
            continue;
          }
          is_f32_form = (red.dtype() == float32);
          if (is_f32_form) {
            if (!is_priv(&red)) {
              continue;
            }
            auto* c1p = consumer_of.find(red.id());
            const array* c1 = (c1p != nullptr) ? *c1p : nullptr;
            const array* c2 = c1;
            if (c1 != nullptr && is_op(c1, typeid(Squeeze)) && is_priv(c1) &&
                c1->dtype() == float32 && c1->size() == red.size()) {
              red_sq = c1;
              auto* c2p = consumer_of.find(c1->id());
              c2 = (c2p != nullptr) ? *c2p : nullptr;
            }
            if (c2 == nullptr || !is_op(c2, typeid(AsType)) ||
                claimed.count(c2->id()) || c2->primitive().stream() != st ||
                (c2->dtype() != bfloat16 && c2->dtype() != float16) ||
                c2->size() != red.size()) {
              continue;
            }
            out_node = c2;
          } else {
            if (is_priv(&red)) {
              auto* c1p = consumer_of.find(red.id());
              const array* c1 = (c1p != nullptr) ? *c1p : nullptr;
              if (c1 != nullptr && is_op(c1, typeid(Squeeze)) &&
                  !claimed.count(c1->id()) && c1->primitive().stream() == st &&
                  c1->dtype() == red.dtype() && c1->size() == red.size()) {
                out_node = c1;
              }
            }
          }
          out_dtype = out_node->dtype();
          is_f16 = (out_dtype == float16);
          mul = lookup(red.inputs()[0]);
          if (mul == nullptr || !is_op(mul, typeid(Multiply)) ||
              !is_priv(mul) || mul->dtype() != red.dtype() ||
              mul->ndim() != red.ndim() || mul->inputs().size() != 2) {
            continue;
          }
          d_dim = mul->shape(-1);
          top_k = mul->shape(-2);
          if (d_dim < 8 || (d_dim % 8) != 0 || top_k < 2 || top_k > 16) {
            continue;
          }
          m_tokens = mul->size() / (top_k * d_dim);
          if (m_tokens < 1 || m_tokens > 16 ||
              static_cast<int64_t>(out_node->size()) != m_tokens * d_dim ||
              out_node->ndim() < 1 || out_node->shape(-1) != d_dim) {
            continue;
          }
          index_count = m_tokens * top_k;
          expected_exp_size = mul->size();
          auto match_scores = [&](const array& inp,
                                  const array*& out_scores,
                                  std::uintptr_t& out_parent_id) -> bool {
            const array* bcast = lookup(inp);
            if (bcast == nullptr || !is_op(bcast, typeid(Broadcast)) ||
                bcast->inputs().size() != 1) {
              return false;
            }
            const array& bsrc = bcast->inputs()[0];
            if (bsrc.dtype() != red.dtype() || bsrc.ndim() != mul->ndim() ||
                bsrc.shape(-1) != 1 || bsrc.shape(-2) != top_k ||
                static_cast<int64_t>(bsrc.size()) != index_count) {
              return false;
            }
            const array* mid = lookup(bsrc);
            if (mid != nullptr &&
                (is_op(mid, typeid(ExpandDims)) ||
                 is_op(mid, typeid(Reshape))) &&
                mid->inputs().size() == 1 &&
                mid->inputs()[0].dtype() == red.dtype() &&
                static_cast<int64_t>(mid->inputs()[0].size()) == index_count) {
              out_scores = &mid->inputs()[0];
              out_parent_id = mid->id();
            } else {
              out_scores = &bsrc;
              out_parent_id = bcast->id();
            }
            return true;
          };
          const array* exp_in = nullptr;
          if (match_scores(mul->inputs()[1], scores, scores_parent_id)) {
            exp_in = &mul->inputs()[0];
          } else if (match_scores(mul->inputs()[0], scores, scores_parent_id)) {
            exp_in = &mul->inputs()[1];
          } else {
            continue;
          }
          exp_bf16 = exp_in;
          if (is_f32_form) {
            g_f32 = lookup(*exp_in);
            if (g_f32 == nullptr || !is_op(g_f32, typeid(AsType)) ||
                !is_priv(g_f32) || g_f32->dtype() != float32 ||
                g_f32->inputs().size() != 1 ||
                g_f32->inputs()[0].dtype() != out_dtype) {
              continue;
            }
            exp_bf16 = &g_f32->inputs()[0];
          } else if (exp_bf16->dtype() != out_dtype) {
            continue;
          }
        }
        const array* g_sq = nullptr;
        const array* g_cand = lookup(*exp_bf16);
        if (g_cand != nullptr && is_op(g_cand, typeid(Squeeze)) &&
            is_priv(g_cand) && g_cand->dtype() == out_dtype &&
            g_cand->inputs().size() == 1 &&
            g_cand->size() == expected_exp_size) {
          g_sq = g_cand;
          g_cand = lookup(g_sq->inputs()[0]);
        }
        if (g_cand == nullptr || !is_op(g_cand, typeid(GatherQMM)) ||
            !is_priv(g_cand) || g_cand->dtype() != out_dtype ||
            g_cand->inputs().size() != 6 || g_cand->ndim() < 2 ||
            g_cand->shape(-2) != 1 || g_cand->shape(-1) != d_dim ||
            static_cast<int64_t>(g_cand->size()) != index_count * d_dim) {
          continue;
        }
        const auto [gs, bits, mode, tr, ls, rs] =
            static_cast<const GatherQMM&>(g_cand->primitive()).state();
        (void)ls;
        if (mode != QuantizationMode::Affine || bits != 4 || gs != 64 ||
            !tr || rs) {
          continue;
        }
        const array& x = g_cand->inputs()[0];
        const array& w = g_cand->inputs()[1];
        const array& s = g_cand->inputs()[2];
        const array& b = g_cand->inputs()[3];
        const array& lhs = g_cand->inputs()[4];
        const array& rhs = g_cand->inputs()[5];
        if (x.dtype() != out_dtype || x.ndim() < 2 || x.shape(-2) != 1 ||
            s.dtype() != out_dtype || b.dtype() != out_dtype ||
            lhs.dtype() != uint32 || rhs.dtype() != uint32 ||
            static_cast<int64_t>(lhs.size()) != index_count ||
            static_cast<int64_t>(rhs.size()) != index_count) {
          continue;
        }
        const int64_t k_dim = x.shape(-1);
        if (k_dim < 64 || (k_dim % 64) != 0) {
          continue;
        }
        const bool lhs_zero = is_const_zero_lhs(lhs);
        const bool lhs_ident = !lhs_zero && is_identity_lhs(lhs, index_count);
        if (lhs_ident &&
            static_cast<int64_t>(x.size()) != index_count * k_dim) {
          continue;
        }
        if (lhs_zero && static_cast<int64_t>(x.size()) < k_dim) {
          continue;
        }
        const Device* dev = stream_device(red);
        if (dev == nullptr) {
          continue;
        }
        auto& mut_dev = device(st.device.index);
        const auto& caps = dev->capabilities();
        if (!caps.storage_buffer_16bit_access || !caps.shader_int16 ||
            (is_f16 && !caps.shader_float16) ||
            (caps.subgroup_size != 32u &&
             caps.subgroup_size_32_admitted_max_wg < 256u) ||
            (caps.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) == 0u ||
            caps.max_compute_work_group_invocations < 256u ||
            caps.max_compute_work_group_size[0] < 256u ||
            mut_dev.compute().binding_limit() < 8u) {
          continue;
        }
        std::vector<GatherQmmWsumFold::ReplayStep> replay;
        replay.reserve(10);
        if (lhs_zero || lhs_ident) {
          std::vector<const array*> chain;
          const array* cur = &lhs;
          bool ok_chain = false;
          for (int hop = 0; hop < 4; ++hop) {
            const array* tn = lookup(*cur);
            if (!is_priv(tn)) {
              break;
            }
            chain.push_back(tn);
            if (is_op(tn, typeid(Arange))) {
              ok_chain = true;
              break;
            }
            if (tn->inputs().size() != 1) {
              break;
            }
            cur = &tn->inputs()[0];
          }
          if (ok_chain) {
            for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
              replay.push_back(GatherQmmWsumFold::ReplayStep{
                  **it, (*it)->primitive_ptr(), (*it)->inputs()});
            }
          }
        }
        replay.push_back(GatherQmmWsumFold::ReplayStep{
            *g_cand, g_cand->primitive_ptr(), g_cand->inputs()});
        if (g_sq != nullptr) {
          replay.push_back(GatherQmmWsumFold::ReplayStep{
              *g_sq, g_sq->primitive_ptr(), g_sq->inputs()});
        }
        if (!is_combine_op) {
          if (g_f32 != nullptr) {
            replay.push_back(GatherQmmWsumFold::ReplayStep{
                *g_f32, g_f32->primitive_ptr(), g_f32->inputs()});
          }
          replay.push_back(GatherQmmWsumFold::ReplayStep{
              *mul, mul->primitive_ptr(), mul->inputs()});
          if (out_node != &red) {
            replay.push_back(GatherQmmWsumFold::ReplayStep{
                red, red.primitive_ptr(), red.inputs()});
          }
          if (red_sq != nullptr && out_node != red_sq) {
            replay.push_back(GatherQmmWsumFold::ReplayStep{
                *red_sq, red_sq->primitive_ptr(), red_sq->inputs()});
          }
        }
        // Greedily absorb trailing fast::MoeSharedResidual and fast::HcInject
        // into GatherQmmQ4W2R2S4MoeEpiBF16 (bf16 only, 12 bindings, 0-ULP).
        std::optional<array> shared_expert;
        std::optional<array> shared_gate;
        std::optional<array> hyper;
        std::optional<array> inject;
        std::uintptr_t shared_node_id = 0;
        std::uintptr_t hc_node_id = 0;
        uint32_t hc_streams = 0;
        bool has_shared_residual = false;
        bool has_hc_inject = false;
        if (!is_f16 && moe_epi_enabled &&
            mut_dev.compute().binding_limit() >= 12u &&
            (caps.subgroup_operations & VK_SUBGROUP_FEATURE_SHUFFLE_BIT) != 0u) {
          if (is_priv(out_node)) {
            if (auto* c_shr = consumer_of.find(out_node->id());
                c_shr != nullptr && *c_shr != nullptr) {
              const array* shr = *c_shr;
              if (is_op(shr, typeid(fast::MoeSharedResidual)) &&
                  !claimed.count(shr->id()) &&
                  shr->primitive().stream() == st &&
                  shr->dtype() == bfloat16 && shr->inputs().size() == 3 &&
                  shr->inputs()[0].id() == out_node->id() &&
                  shr->inputs()[1].dtype() == bfloat16 &&
                  shr->inputs()[2].dtype() == bfloat16 &&
                  shr->inputs()[1].shape() == out_node->shape() &&
                  static_cast<int64_t>(shr->inputs()[1].size()) ==
                      m_tokens * d_dim &&
                  static_cast<int64_t>(shr->inputs()[2].size()) == m_tokens &&
                  shr->shape() == out_node->shape()) {
                replay.push_back(GatherQmmWsumFold::ReplayStep{
                    *out_node, out_node->primitive_ptr(), out_node->inputs()});
                shared_expert = shr->inputs()[1];
                shared_gate = shr->inputs()[2];
                shared_node_id = shr->id();
                has_shared_residual = true;
                out_node = shr;
              }
            }
          }
          if (is_priv(out_node)) {
            if (auto* c_inj = consumer_of.find(out_node->id());
                c_inj != nullptr && *c_inj != nullptr) {
              const array* inj = *c_inj;
              if (is_op(inj, typeid(fast::HcInject)) &&
                  !claimed.count(inj->id()) &&
                  inj->primitive().stream() == st &&
                  inj->dtype() == bfloat16 && inj->inputs().size() == 3 &&
                  inj->inputs()[1].id() == out_node->id()) {
                const int hc =
                    static_cast<const fast::HcInject&>(inj->primitive()).hc();
                const array& hy = inj->inputs()[0];
                const array& ij = inj->inputs()[2];
                bool hy_ok = hc >= 1 && hc <= 16 &&
                    hy.dtype() == bfloat16 && ij.dtype() == bfloat16 &&
                    hy.ndim() == out_node->ndim() &&
                    hy.shape(-1) == static_cast<int64_t>(hc) * d_dim &&
                    static_cast<int64_t>(hy.size()) ==
                        m_tokens * static_cast<int64_t>(hc) * d_dim &&
                    ij.ndim() >= 1 && ij.shape(-1) == hc &&
                    (static_cast<int64_t>(ij.size()) ==
                         m_tokens * static_cast<int64_t>(hc) ||
                     static_cast<int64_t>(ij.size()) == hc) &&
                    inj->shape() == hy.shape();
                for (int d = 0; hy_ok && d + 1 < hy.ndim(); ++d) {
                  if (hy.shape(d) != out_node->shape(d)) {
                    hy_ok = false;
                  }
                }
                if (hy_ok) {
                  replay.push_back(GatherQmmWsumFold::ReplayStep{
                      *out_node, out_node->primitive_ptr(), out_node->inputs()});
                  hyper = hy;
                  inject = ij;
                  hc_node_id = inj->id();
                  hc_streams = static_cast<uint32_t>(hc);
                  has_hc_inject = true;
                  out_node = inj;
                }
              }
            }
          }
        }
        const size_t fi = state->gather_wsum_folds.size();
        for (const auto& step : replay) {
          state->gather_wsum_roles.put_if_absent(
              step.node.id(), static_cast<uint32_t>(fi));
          claimed.put_if_absent(step.node.id(), 1);
        }
        state->gather_wsum_roles.put_if_absent(
            out_node->id(),
            EagerFusionState::kGatherWsumFireBit | static_cast<uint32_t>(fi));
        claimed.put_if_absent(out_node->id(), 1);
        state->gather_wsum_folds.push_back(GatherQmmWsumFold{
            *out_node,
            x,
            w,
            s,
            b,
            (lhs_zero || lhs_ident) ? std::optional<array>{}
                                    : std::optional<array>{lhs},
            rhs,
            *scores,
            g_cand->id(),
            scores_parent_id,
            static_cast<uint32_t>(m_tokens),
            static_cast<uint32_t>(top_k),
            static_cast<uint32_t>(d_dim),
            static_cast<uint32_t>(k_dim),
            is_f32_form,
            !is_f32_form,
            lhs_ident,
            lhs_zero,
            is_f16,
            std::move(shared_expert),
            std::move(shared_gate),
            std::move(hyper),
            std::move(inject),
            shared_node_id,
            hc_node_id,
            hc_streams,
            has_shared_residual,
            has_hc_inject,
            std::move(replay),
            GatherQmmWsumFold::State::pending});
      }
    }
  }
  // MoE weighted expert combination fold:
  //   Reduce(Sum, Multiply(experts, Broadcast([ExpandDims|Reshape](scores))), axis=-2)
  //   [optional: -> Squeeze -> Add(..., addend)]
  // Default ON (0-ULP bit-exact to ElementwiseLiteBF16 + ReduceGeneralBF16 [+ BinaryVecBF16]);
  // MLX_OMARCHY_MOE_WEIGHTED_SUM=0 disables.
  {
    const char* mws_env = omarchy::env_str("MLX_OMARCHY_MOE_WEIGHTED_SUM");
    const bool mws_enabled =
        (mws_env == nullptr || mws_env[0] == '\0' ||
         std::strcmp(mws_env, "0") != 0);
    if (mws_enabled) {
      auto use_count = [&](const array& value) {
        auto* it = uses.find(value.id());
        return it == nullptr ? size_t{0} : *it;
      };
      // Build single-consumer map lazily only if we see a matching Reduce.
      std::unordered_map<std::uintptr_t, const array*> single_consumer;
      bool built_consumers = false;
      auto get_single_consumer = [&](const array& v) -> const array* {
        if (!built_consumers) {
          built_consumers = true;
          single_consumer.reserve(tape.size());
          for (const auto& tnode : tape) {
            for (const auto& in : tnode.inputs()) {
              auto it = single_consumer.find(in.id());
              if (it == single_consumer.end()) {
                single_consumer.emplace(in.id(), &tnode);
              } else {
                it->second = nullptr;
              }
            }
          }
        }
        auto it = single_consumer.find(v.id());
        return it == single_consumer.end() ? nullptr : it->second;
      };
      for (const auto& red : tape) {
        if (!is_op(&red, typeid(Reduce)) ||
            (red.dtype() != bfloat16 && red.dtype() != float32) ||
            claimed.count(red.id()) || red.ndim() < 2 ||
            red.inputs().size() != 1) {
          continue;
        }
        const bool is_f32_acc = (red.dtype() == float32);
        const auto& red_prim = static_cast<const Reduce&>(red.primitive());
        const auto& [reduce_type, axes] = red_prim.state();
        if (reduce_type != Reduce::Sum) {
          continue;
        }
        if (axes.size() != 1 || axes[0] != red.ndim() - 2) {
          continue;
        }
        const array* mul = lookup(red.inputs()[0]);
        if (mul == nullptr || !is_op(mul, typeid(Multiply)) ||
            claimed.count(mul->id()) || mul->dtype() != red.dtype() ||
            mul->ndim() != red.ndim() || mul->inputs().size() != 2 ||
            use_count(*mul) != 1 || !rope_norm_fold_node_private(*mul, 1)) {
          continue;
        }
        const int64_t d_dim = mul->shape(-1);
        const int64_t k_exp = mul->shape(-2);
        if (d_dim < 8 || (d_dim % 8) != 0 || k_exp < 1 || k_exp > 64) {
          continue;
        }
        const int64_t n_rows = mul->size() / (k_exp * d_dim);
        if (n_rows < 1 ||
            static_cast<uint64_t>(n_rows) * static_cast<uint64_t>(d_dim / 8) >
                std::numeric_limits<uint32_t>::max()) {
          continue;
        }
        const Device* dev = stream_device(red);
        if (dev == nullptr ||
            !dev->capabilities().storage_buffer_16bit_access ||
            !dev->capabilities().shader_int16) {
          continue;
        }
        const Dtype score_dt = is_f32_acc ? float32 : bfloat16;
        // Identify (experts, scores) among mul's two inputs.
        auto match_scores = [&](const array& inp,
                                const array*& out_scores,
                                std::uintptr_t& out_parent_id) -> bool {
          const array* bcast = lookup(inp);
          if (bcast == nullptr || !is_op(bcast, typeid(Broadcast)) ||
              bcast->inputs().size() != 1) {
            return false;
          }
          const array& bsrc = bcast->inputs()[0];
          if (bsrc.dtype() != score_dt || bsrc.ndim() != mul->ndim() ||
              bsrc.shape(-1) != 1 || bsrc.shape(-2) != k_exp ||
              bsrc.size() != n_rows * k_exp) {
            return false;
          }
          // Unwrap ExpandDims / Reshape from (..., K) -> (..., K, 1) if present.
          const array* mid = lookup(bsrc);
          if (mid != nullptr &&
              (is_op(mid, typeid(ExpandDims)) || is_op(mid, typeid(Reshape))) &&
              mid->inputs().size() == 1 &&
              mid->inputs()[0].dtype() == score_dt &&
              mid->inputs()[0].size() == n_rows * k_exp) {
            out_scores = &mid->inputs()[0];
            out_parent_id = mid->id();
          } else {
            out_scores = &bsrc;
            out_parent_id = bcast->id();
          }
          return true;
        };
        const array* scores = nullptr;
        const array* experts_in = nullptr;
        std::uintptr_t scores_parent_id = 0;
        if (match_scores(mul->inputs()[1], scores, scores_parent_id)) {
          experts_in = &mul->inputs()[0];
        } else if (match_scores(mul->inputs()[0], scores, scores_parent_id)) {
          experts_in = &mul->inputs()[1];
        } else {
          continue;
        }
        const array* experts = experts_in;
        const array* cast_exp = nullptr;
        if (is_f32_acc) {
          // F32 accumulation path requires experts to come from AsType(bf16 -> f32).
          cast_exp = lookup(*experts_in);
          if (cast_exp == nullptr || !is_op(cast_exp, typeid(AsType)) ||
              claimed.count(cast_exp->id()) || cast_exp->inputs().size() != 1 ||
              use_count(*cast_exp) != 1 ||
              !rope_norm_fold_node_private(*cast_exp, 1)) {
            continue;
          }
          experts = &cast_exp->inputs()[0];
        }
        if (experts->dtype() != bfloat16 || experts->shape() != mul->shape()) {
          continue;
        }
        std::vector<MoeWeightedSumFold::ReplayStep> replay;
        if (cast_exp != nullptr) {
          replay.push_back(MoeWeightedSumFold::ReplayStep{
              *cast_exp, cast_exp->primitive_ptr(), cast_exp->inputs()});
        }
        replay.push_back(MoeWeightedSumFold::ReplayStep{
            *mul, mul->primitive_ptr(), mul->inputs()});
        const array* bf16_sum_node = &red;
        if (is_f32_acc) {
          // F32 Reduce must feed [optional Squeeze ->] AsType(f32 -> bf16).
          if (use_count(red) != 1 || !rope_norm_fold_node_private(red, 1)) {
            continue;
          }
          const array* c0 = get_single_consumer(red);
          const array* pre_sqz = nullptr;
          const array* cast_cand = c0;
          if (c0 != nullptr && is_op(c0, typeid(Squeeze)) &&
              !claimed.count(c0->id()) && use_count(*c0) == 1 &&
              rope_norm_fold_node_private(*c0, 1)) {
            pre_sqz = c0;
            cast_cand = get_single_consumer(*c0);
          }
          if (cast_cand == nullptr || !is_op(cast_cand, typeid(AsType)) ||
              claimed.count(cast_cand->id()) ||
              cast_cand->dtype() != bfloat16 ||
              cast_cand->size() != red.size()) {
            continue;
          }
          replay.push_back(MoeWeightedSumFold::ReplayStep{
              red, red.primitive_ptr(), red.inputs()});
          if (pre_sqz != nullptr) {
            replay.push_back(MoeWeightedSumFold::ReplayStep{
                *pre_sqz, pre_sqz->primitive_ptr(), pre_sqz->inputs()});
          }
          bf16_sum_node = cast_cand;
        }
        // Check optional trailing [Squeeze ->] Add(..., addend).
        const array* out_node = bf16_sum_node;
        std::optional<array> addend;
        if (use_count(*bf16_sum_node) == 1 &&
            rope_norm_fold_node_private(*bf16_sum_node, 1)) {
          const array* c1 = get_single_consumer(*bf16_sum_node);
          const array* sqz = nullptr;
          const array* add_cand = c1;
          if (c1 != nullptr && is_op(c1, typeid(Squeeze)) &&
              !claimed.count(c1->id()) && use_count(*c1) == 1 &&
              rope_norm_fold_node_private(*c1, 1)) {
            sqz = c1;
            add_cand = get_single_consumer(*c1);
          }
          const array* tail = sqz != nullptr ? sqz : bf16_sum_node;
          if (add_cand != nullptr && is_op(add_cand, typeid(Add)) &&
              !claimed.count(add_cand->id()) && add_cand->dtype() == bfloat16 &&
              add_cand->size() == red.size() && add_cand->inputs().size() == 2) {
            const array* other = nullptr;
            if (add_cand->inputs()[0].id() == tail->id()) {
              other = &add_cand->inputs()[1];
            } else if (add_cand->inputs()[1].id() == tail->id()) {
              other = &add_cand->inputs()[0];
            }
            if (other != nullptr && other->dtype() == bfloat16 &&
                other->shape() == add_cand->shape() &&
                other->id() != tail->id()) {
              replay.push_back(MoeWeightedSumFold::ReplayStep{
                  *bf16_sum_node,
                  bf16_sum_node->primitive_ptr(),
                  bf16_sum_node->inputs()});
              if (sqz != nullptr) {
                replay.push_back(MoeWeightedSumFold::ReplayStep{
                    *sqz, sqz->primitive_ptr(), sqz->inputs()});
              }
              out_node = add_cand;
              addend = *other;
            }
          }
        }
        const size_t fi = state->moe_wsum_folds.size();
        for (const auto& step : replay) {
          state->moe_wsum_skip_roles.put_if_absent(step.node.id(), fi);
          claimed.put_if_absent(step.node.id(), 1);
        }
        state->moe_wsum_roles.put_if_absent(out_node->id(), fi);
        claimed.put_if_absent(out_node->id(), 1);
        state->moe_wsum_folds.push_back(MoeWeightedSumFold{
            *out_node,
            *experts,
            *scores,
            std::move(addend),
            scores_parent_id,
            static_cast<uint32_t>(n_rows),
            static_cast<uint32_t>(k_exp),
            static_cast<uint32_t>(d_dim),
            is_f32_acc,
            std::move(replay),
            MoeWeightedSumFold::State::pending});
      }
    }
  }
  // MoE router fold:
  //   gates = Softmax(logits, precise=true)
  //   inds = Slice(ArgPartition(gates, E - K, axis=-1), [..., E-K:E])
  //   scores = GatherAxis(gates, inds, axis=-1) [/ Reduce(Sum) -> Broadcast -> Divide]
  // Default ON on subgroup-32 devices with 16-bit storage;
  // MLX_OMARCHY_MOE_ROUTER_FUSE=0 disables.
  {
    const char* mr_env = omarchy::env_str("MLX_OMARCHY_MOE_ROUTER_FUSE");
    const bool mr_enabled =
        (mr_env == nullptr || mr_env[0] == '\0' ||
         std::strcmp(mr_env, "0") != 0);
    if (mr_enabled) {
      auto use_count = [&](const array& value) {
        auto* it = uses.find(value.id());
        return it == nullptr ? size_t{0} : *it;
      };
      constexpr VkSubgroupFeatureFlags kMrSgOps =
          VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
          VK_SUBGROUP_FEATURE_SHUFFLE_BIT |
          VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT;
      // Lazily build consumer lists only if a candidate Softmax appears.
      std::unordered_map<std::uintptr_t, std::vector<const array*>> consumers;
      bool built_consumers = false;
      auto get_consumers = [&](const array& v) -> const std::vector<const array*>* {
        if (!built_consumers) {
          built_consumers = true;
          consumers.reserve(tape.size());
          for (const auto& tnode : tape) {
            for (const auto& in : tnode.inputs()) {
              consumers[in.id()].push_back(&tnode);
            }
          }
        }
        auto it = consumers.find(v.id());
        return it == consumers.end() ? nullptr : &it->second;
      };
      for (const auto& sm : tape) {
        if (!is_op(&sm, typeid(Softmax)) || sm.dtype() != bfloat16 ||
            claimed.count(sm.id()) || sm.ndim() < 1 || sm.inputs().size() != 1) {
          continue;
        }
        if (!static_cast<const Softmax&>(sm.primitive()).state()) {
          continue;
        }
        const array& logits = sm.inputs()[0];
        if (logits.dtype() != bfloat16 || logits.shape() != sm.shape()) {
          continue;
        }
        const int64_t num_experts = sm.shape(-1);
        if (num_experts < 2 || num_experts > 256) {
          continue;
        }
        const int64_t n_rows = sm.size() / num_experts;
        if (n_rows < 1 ||
            static_cast<uint64_t>(n_rows) > kMaxComputeGroupCountX) {
          continue;
        }
        if (use_count(sm) != 2 || !rope_norm_fold_node_private(sm, 2)) {
          continue;
        }
        const Device* dev = stream_device(sm);
        if (dev == nullptr) {
          continue;
        }
        const auto& caps = dev->capabilities();
        if (!caps.storage_buffer_16bit_access || !caps.shader_int16 ||
            (caps.subgroup_size != 32u && !caps.subgroup_size_32_wide_admitted &&
             caps.subgroup_size_32_admitted_max_wg < 256u) ||
            (caps.subgroup_operations & kMrSgOps) != kMrSgOps ||
            caps.max_compute_work_group_invocations < 256u ||
            caps.max_compute_work_group_size[0] < 256u) {
          continue;
        }
        const auto* sm_cons = get_consumers(sm);
        if (sm_cons == nullptr || sm_cons->size() != 2) {
          continue;
        }
        const array* argp = nullptr;
        const array* ga = nullptr;
        for (const array* c : *sm_cons) {
          if (is_op(c, typeid(ArgPartition))) {
            argp = c;
          } else if (is_op(c, typeid(GatherAxis))) {
            ga = c;
          }
        }
        if (argp == nullptr || ga == nullptr || claimed.count(argp->id()) ||
            claimed.count(ga->id()) || use_count(*argp) != 1 ||
            !rope_norm_fold_node_private(*argp, 1)) {
          continue;
        }
        const auto [kth, ap_axis] =
            static_cast<const ArgPartition&>(argp->primitive()).state();
        if (ap_axis != static_cast<int>(sm.ndim()) - 1) {
          continue;
        }
        const int64_t top_k = num_experts - static_cast<int64_t>(kth);
        if (top_k < 1 || top_k > 16 || top_k >= num_experts) {
          continue;
        }
        const auto* ap_cons = get_consumers(*argp);
        if (ap_cons == nullptr || ap_cons->size() != 1) {
          continue;
        }
        const array* sl = (*ap_cons)[0];
        if (!is_op(sl, typeid(Slice)) || claimed.count(sl->id()) ||
            sl->dtype() != uint32 || sl->ndim() != sm.ndim()) {
          continue;
        }
        const auto [sl_start, sl_stop, sl_strides] =
            static_cast<const Slice&>(sl->primitive()).state();
        bool sl_ok = (sl_start.size() == sm.ndim() &&
                      sl_stop.size() == sm.ndim() &&
                      sl_strides.size() == sm.ndim());
        for (size_t d = 0; sl_ok && d < sm.ndim(); ++d) {
          if (sl_strides[d] != 1) {
            sl_ok = false;
          } else if (d + 1 < sm.ndim()) {
            if (sl_start[d] != 0 || sl_stop[d] != sm.shape(d)) {
              sl_ok = false;
            }
          } else {
            if (sl_start[d] != kth || sl_stop[d] != num_experts) {
              sl_ok = false;
            }
          }
        }
        if (!sl_ok) {
          continue;
        }
        if (ga->inputs().size() != 2 || ga->inputs()[0].id() != sm.id() ||
            ga->inputs()[1].id() != sl->id() ||
            static_cast<const GatherAxis&>(ga->primitive()).state() !=
                static_cast<int>(sm.ndim()) - 1 ||
            ga->dtype() != bfloat16 || ga->shape() != sl->shape()) {
          continue;
        }
        // Check optional renorm: scores / scores.sum(axis=-1, keepdims=True).
        // Check privacy before copying *ga into post_skips (copying bumps
        // ga->desc_use_count() by 1).
        const array* scores_out = ga;
        bool renorm = false;
        const array* renorm_sum = nullptr;
        const array* renorm_bcast = nullptr;
        const array* renorm_div = nullptr;
        if (use_count(*ga) == 2 && rope_norm_fold_node_private(*ga, 2)) {
          if (const auto* ga_cons = get_consumers(*ga);
              ga_cons != nullptr && ga_cons->size() == 2) {
            const array* sum_node = nullptr;
            const array* div_node = nullptr;
            for (const array* c : *ga_cons) {
              if (is_op(c, typeid(Reduce))) {
                sum_node = c;
              } else if (is_op(c, typeid(Divide))) {
                div_node = c;
              }
            }
            if (sum_node != nullptr && div_node != nullptr &&
                !claimed.count(sum_node->id()) &&
                !claimed.count(div_node->id()) &&
                sum_node->dtype() == bfloat16 &&
                div_node->dtype() == bfloat16 &&
                use_count(*sum_node) == 1 &&
                rope_norm_fold_node_private(*sum_node, 1)) {
              const auto& [rtype, raxes] =
                  static_cast<const Reduce&>(sum_node->primitive()).state();
              if (rtype == Reduce::Sum && raxes.size() == 1 &&
                  raxes[0] == static_cast<int>(sm.ndim()) - 1) {
                if (const auto* sum_cons = get_consumers(*sum_node);
                    sum_cons != nullptr && sum_cons->size() == 1) {
                  const array* bcast = (*sum_cons)[0];
                  if (is_op(bcast, typeid(Broadcast)) &&
                      !claimed.count(bcast->id()) &&
                      use_count(*bcast) == 1 &&
                      rope_norm_fold_node_private(*bcast, 1) &&
                      div_node->inputs().size() == 2 &&
                      div_node->inputs()[0].id() == ga->id() &&
                      div_node->inputs()[1].id() == bcast->id() &&
                      div_node->shape() == ga->shape()) {
                    renorm = true;
                    scores_out = div_node;
                    renorm_sum = sum_node;
                    renorm_bcast = bcast;
                    renorm_div = div_node;
                  }
                }
              }
            }
          }
        }
        std::vector<array> post_skips;
        post_skips.push_back(*ga);
        if (renorm) {
          post_skips.push_back(*renorm_sum);
          post_skips.push_back(*renorm_bcast);
          post_skips.push_back(*renorm_div);
        }
        const size_t fi = state->moe_router_folds.size();
        std::vector<MoeRouterFold::ReplayStep> pre_replay;
        pre_replay.push_back(MoeRouterFold::ReplayStep{
            sm, sm.primitive_ptr(), sm.inputs()});
        pre_replay.push_back(MoeRouterFold::ReplayStep{
            *argp, argp->primitive_ptr(), argp->inputs()});
        for (const auto& step : pre_replay) {
          state->moe_router_skip_roles.put_if_absent(step.node.id(), fi);
          claimed.put_if_absent(step.node.id(), 1);
        }
        for (const auto& ps : post_skips) {
          state->moe_router_skip_roles.put_if_absent(ps.id(), fi);
          claimed.put_if_absent(ps.id(), 1);
        }
        state->moe_router_roles.put_if_absent(sl->id(), fi);
        claimed.put_if_absent(sl->id(), 1);
        state->moe_router_folds.push_back(MoeRouterFold{
            logits,
            *sl,
            *scores_out,
            static_cast<uint32_t>(n_rows),
            static_cast<uint32_t>(num_experts),
            static_cast<uint32_t>(top_k),
            renorm,
            false,
            false,
            std::move(pre_replay),
            std::move(post_skips),
            false,
            false,
            std::nullopt,
            std::nullopt,
            0,
            0,
            0,
            MoeRouterFold::State::pending});
      }
      // Mode 1 (f32 top-K then softmax):
      //   inds   = [StopGradient](Slice(ArgPartition(Negative(logits), K-1, -1), [..., 0:K]))
      //   scores = Softmax(GatherAxis(logits, inds, axis=-1), axis=-1)
      // Matched backwards from Softmax(f32) using only O(1) lookup() (zero
      // consumer-map heap allocations). Replaces 5 GPU dispatches with one
      // MoeSoftmaxTopkRenormBF16 (flags=2) dispatch.
      for (const auto& sm_out : tape) {
        if (sm_out.dtype() != float32 || !sm_out.has_primitive() ||
            sm_out.inputs().size() != 1 || sm_out.ndim() < 1 ||
            claimed.count(sm_out.id()) || !is_op(&sm_out, typeid(Softmax))) {
          continue;
        }
        const int64_t top_k = sm_out.shape(-1);
        if (top_k < 1 || top_k > 16) {
          continue;
        }
        const Stream st = sm_out.primitive().stream();
        const array* ga = lookup(sm_out.inputs()[0]);
        if (ga == nullptr || !is_op(ga, typeid(GatherAxis)) ||
            claimed.count(ga->id()) || ga->primitive().stream() != st ||
            ga->dtype() != float32 || ga->inputs().size() != 2 ||
            ga->shape() != sm_out.shape() ||
            static_cast<const GatherAxis&>(ga->primitive()).state() !=
                static_cast<int>(sm_out.ndim()) - 1 ||
            use_count(*ga) != 1 || !rope_norm_fold_node_private(*ga, 1)) {
          continue;
        }
        const array& logits = ga->inputs()[0];
        if (logits.dtype() != float32 || logits.ndim() != sm_out.ndim()) {
          continue;
        }
        const int64_t num_experts = logits.shape(-1);
        if (num_experts < 2 || num_experts > 256 || top_k >= num_experts) {
          continue;
        }
        const int64_t n_rows = logits.size() / num_experts;
        if (n_rows < 1 ||
            static_cast<uint64_t>(n_rows) > kMaxComputeGroupCountX ||
            sm_out.size() != n_rows * top_k) {
          continue;
        }
        const array* inds_node = lookup(ga->inputs()[1]);
        if (inds_node == nullptr || claimed.count(inds_node->id()) ||
            inds_node->primitive().stream() != st ||
            inds_node->dtype() != uint32 ||
            inds_node->shape() != sm_out.shape()) {
          continue;
        }
        const array* sl = inds_node;
        bool sl_skipped = false;
        if (is_op(inds_node, typeid(StopGradient)) &&
            inds_node->inputs().size() == 1) {
          const array* sl_cand = lookup(inds_node->inputs()[0]);
          if (sl_cand == nullptr || claimed.count(sl_cand->id()) ||
              sl_cand->primitive().stream() != st ||
              use_count(*sl_cand) != 1 ||
              !rope_norm_fold_node_private(*sl_cand, 1)) {
            continue;
          }
          sl = sl_cand;
          sl_skipped = true;
        }
        if (!is_op(sl, typeid(Slice)) || sl->inputs().size() != 1 ||
            sl->dtype() != uint32 || sl->ndim() != logits.ndim()) {
          continue;
        }
        const auto [sl_start, sl_stop, sl_strides] =
            static_cast<const Slice&>(sl->primitive()).state();
        bool sl_ok = (sl_start.size() == logits.ndim() &&
                      sl_stop.size() == logits.ndim() &&
                      sl_strides.size() == logits.ndim());
        for (size_t d = 0; sl_ok && d < logits.ndim(); ++d) {
          if (sl_strides[d] != 1) {
            sl_ok = false;
          } else if (d + 1 < logits.ndim()) {
            if (sl_start[d] != 0 || sl_stop[d] != logits.shape(d)) {
              sl_ok = false;
            }
          } else {
            if (sl_start[d] != 0 || sl_stop[d] != top_k) {
              sl_ok = false;
            }
          }
        }
        if (!sl_ok) {
          continue;
        }
        const array* argp = lookup(sl->inputs()[0]);
        if (argp == nullptr || !is_op(argp, typeid(ArgPartition)) ||
            claimed.count(argp->id()) || argp->primitive().stream() != st ||
            argp->inputs().size() != 1 || use_count(*argp) != 1 ||
            !rope_norm_fold_node_private(*argp, 1)) {
          continue;
        }
        const auto [kth, ap_axis] =
            static_cast<const ArgPartition&>(argp->primitive()).state();
        if (ap_axis != static_cast<int>(logits.ndim()) - 1 ||
            static_cast<int64_t>(kth) + 1 != top_k) {
          continue;
        }
        const array* neg = lookup(argp->inputs()[0]);
        if (neg == nullptr || !is_op(neg, typeid(Negative)) ||
            claimed.count(neg->id()) || neg->primitive().stream() != st ||
            neg->dtype() != float32 || neg->inputs().size() != 1 ||
            neg->shape() != logits.shape() ||
            neg->inputs()[0].id() != logits.id() || use_count(*neg) != 1 ||
            !rope_norm_fold_node_private(*neg, 1)) {
          continue;
        }
        const Device* dev = stream_device(sm_out);
        if (dev == nullptr) {
          continue;
        }
        const auto& caps = dev->capabilities();
        if (!caps.storage_buffer_16bit_access || !caps.shader_int16 ||
            (caps.subgroup_size != 32u && !caps.subgroup_size_32_wide_admitted &&
             caps.subgroup_size_32_admitted_max_wg < 256u) ||
            (caps.subgroup_operations & kMrSgOps) != kMrSgOps ||
            caps.max_compute_work_group_invocations < 256u ||
            caps.max_compute_work_group_size[0] < 256u) {
          continue;
        }
        const bool logits_priv =
            use_count(logits) == 2 && rope_norm_fold_node_private(logits, 2);
        const size_t fi = state->moe_router_folds.size();
        std::vector<MoeRouterFold::ReplayStep> pre_replay;
        pre_replay.reserve(sl_skipped ? 3 : 2);
        pre_replay.push_back(MoeRouterFold::ReplayStep{
            *neg, neg->primitive_ptr(), neg->inputs()});
        pre_replay.push_back(MoeRouterFold::ReplayStep{
            *argp, argp->primitive_ptr(), argp->inputs()});
        if (sl_skipped) {
          pre_replay.push_back(MoeRouterFold::ReplayStep{
              *sl, sl->primitive_ptr(), sl->inputs()});
        }
        std::vector<array> post_skips;
        post_skips.reserve(2);
        post_skips.push_back(*ga);
        post_skips.push_back(sm_out);
        for (const auto& step : pre_replay) {
          state->moe_router_skip_roles.put_if_absent(step.node.id(), fi);
          claimed.put_if_absent(step.node.id(), 1);
        }
        for (const auto& ps : post_skips) {
          state->moe_router_skip_roles.put_if_absent(ps.id(), fi);
          claimed.put_if_absent(ps.id(), 1);
        }
        state->moe_router_roles.put_if_absent(inds_node->id(), fi);
        claimed.put_if_absent(inds_node->id(), 1);
        state->moe_router_folds.push_back(MoeRouterFold{
            logits,
            *inds_node,
            sm_out,
            static_cast<uint32_t>(n_rows),
            static_cast<uint32_t>(num_experts),
            static_cast<uint32_t>(top_k),
            false,
            true,
            false,
            std::move(pre_replay),
            std::move(post_skips),
            false,
            logits_priv,
            std::nullopt,
            std::nullopt,
            0,
            0,
            0,
            MoeRouterFold::State::pending});
      }
      // f16 negative-probs variant (qwen2_moe family):
      //   probs  = Softmax(logits, precise=true)                       [f16]
      //   inds   = [StopGradient](Slice(ArgPartition(Negative(probs),
      //                              K-1, -1), [..., 0:K]))           [u32]
      //   scores = GatherAxis(probs, inds, axis=-1)                    [f16]
      // The f16 softmax replays the same 256-thread halving tree
      // lane-locally as the bf16 form, so the fold is 0-ULP identical to
      // the unfused Softmax+Negative+ArgPartition+Slice+GatherAxis chain.
      // Reg-kernel only (32-lane): no 256-thread f16 variant exists.
      for (const auto& sm : tape) {
        if (!is_op(&sm, typeid(Softmax)) || sm.dtype() != float16 ||
            claimed.count(sm.id()) || sm.ndim() < 1 ||
            sm.inputs().size() != 1) {
          continue;
        }
        if (!static_cast<const Softmax&>(sm.primitive()).state()) {
          continue;
        }
        const Stream st = sm.primitive().stream();
        const array& logits = sm.inputs()[0];
        if (logits.dtype() != float16 || logits.shape() != sm.shape()) {
          continue;
        }
        const int64_t num_experts = sm.shape(-1);
        if (num_experts < 2 || num_experts > 256) {
          continue;
        }
        const int64_t n_rows = sm.size() / num_experts;
        if (n_rows < 1 ||
            static_cast<uint64_t>(n_rows) > kMaxComputeGroupCountX) {
          continue;
        }
        if (use_count(sm) != 2 || !rope_norm_fold_node_private(sm, 2)) {
          continue;
        }
        const Device* dev = stream_device(sm);
        if (dev == nullptr) {
          continue;
        }
        const auto& caps = dev->capabilities();
        if (!caps.storage_buffer_16bit_access || !caps.shader_int16 ||
            (caps.subgroup_size != 32u && !caps.subgroup_size_32_wide_admitted &&
             caps.subgroup_size_32_admitted_max_wg < 32u) ||
            (caps.subgroup_operations & kMrSgOps) != kMrSgOps ||
            caps.max_compute_work_group_invocations < 32u ||
            caps.max_compute_work_group_size[0] < 32u) {
          continue;
        }
        const auto* sm_cons = get_consumers(sm);
        if (sm_cons == nullptr || sm_cons->size() != 2) {
          continue;
        }
        const array* neg = nullptr;
        const array* ga = nullptr;
        for (const array* c : *sm_cons) {
          if (is_op(c, typeid(Negative))) {
            neg = c;
          } else if (is_op(c, typeid(GatherAxis))) {
            ga = c;
          }
        }
        if (neg == nullptr || ga == nullptr || claimed.count(neg->id()) ||
            claimed.count(ga->id()) || use_count(*neg) != 1 ||
            neg->primitive().stream() != st ||
            !rope_norm_fold_node_private(*neg, 1) ||
            neg->dtype() != float16 || neg->shape() != sm.shape() ||
            neg->inputs().size() != 1 || neg->inputs()[0].id() != sm.id()) {
          continue;
        }
        const auto* neg_cons = get_consumers(*neg);
        if (neg_cons == nullptr || neg_cons->size() != 1) {
          continue;
        }
        const array* argp = (*neg_cons)[0];
        if (!is_op(argp, typeid(ArgPartition)) || claimed.count(argp->id()) ||
            argp->primitive().stream() != st ||
            argp->inputs().size() != 1 ||
            argp->inputs()[0].id() != neg->id() || use_count(*argp) != 1 ||
            !rope_norm_fold_node_private(*argp, 1)) {
          continue;
        }
        const auto [kth, ap_axis] =
            static_cast<const ArgPartition&>(argp->primitive()).state();
        if (ap_axis != static_cast<int>(sm.ndim()) - 1) {
          continue;
        }
        const int64_t top_k = static_cast<int64_t>(kth) + 1;
        if (top_k < 1 || top_k > 16 || top_k >= num_experts) {
          continue;
        }
        const auto* ap_cons = get_consumers(*argp);
        if (ap_cons == nullptr || ap_cons->size() != 1) {
          continue;
        }
        const array* sl = (*ap_cons)[0];
        if (!is_op(sl, typeid(Slice)) || claimed.count(sl->id()) ||
            sl->primitive().stream() != st ||
            sl->dtype() != uint32 || sl->ndim() != sm.ndim()) {
          continue;
        }
        const auto [sl_start, sl_stop, sl_strides] =
            static_cast<const Slice&>(sl->primitive()).state();
        bool sl_ok = (sl_start.size() == sm.ndim() &&
                      sl_stop.size() == sm.ndim() &&
                      sl_strides.size() == sm.ndim());
        for (size_t d = 0; sl_ok && d < sm.ndim(); ++d) {
          if (sl_strides[d] != 1) {
            sl_ok = false;
          } else if (d + 1 < sm.ndim()) {
            if (sl_start[d] != 0 || sl_stop[d] != sm.shape(d)) {
              sl_ok = false;
            }
          } else {
            if (sl_start[d] != 0 || sl_stop[d] != top_k) {
              sl_ok = false;
            }
          }
        }
        if (!sl_ok) {
          continue;
        }
        if (ga->inputs().size() != 2 || ga->inputs()[0].id() != sm.id() ||
            ga->primitive().stream() != st || ga->dtype() != float16 ||
            static_cast<const GatherAxis&>(ga->primitive()).state() !=
                static_cast<int>(sm.ndim()) - 1) {
          continue;
        }
        // The gather's index operand is the slice or stop_gradient(slice).
        const array* inds_node = &ga->inputs()[1];
        bool sl_skipped = false;
        if (inds_node->id() != sl->id()) {
          if (!is_op(inds_node, typeid(StopGradient)) ||
              inds_node->inputs().size() != 1 ||
              inds_node->inputs()[0].id() != sl->id() ||
              inds_node->primitive().stream() != st ||
              claimed.count(inds_node->id())) {
            continue;
          }
          sl_skipped = true;
        }
        if (claimed.count(inds_node->id()) || inds_node->dtype() != uint32 ||
            inds_node->shape() != sl->shape() ||
            ga->shape() != sl->shape()) {
          continue;
        }
        const size_t fi = state->moe_router_folds.size();
        std::vector<MoeRouterFold::ReplayStep> pre_replay;
        pre_replay.reserve(sl_skipped ? 4 : 3);
        pre_replay.push_back(MoeRouterFold::ReplayStep{
            sm, sm.primitive_ptr(), sm.inputs()});
        pre_replay.push_back(MoeRouterFold::ReplayStep{
            *neg, neg->primitive_ptr(), neg->inputs()});
        pre_replay.push_back(MoeRouterFold::ReplayStep{
            *argp, argp->primitive_ptr(), argp->inputs()});
        if (sl_skipped) {
          pre_replay.push_back(MoeRouterFold::ReplayStep{
              *sl, sl->primitive_ptr(), sl->inputs()});
        }
        std::vector<array> post_skips;
        post_skips.push_back(*ga);
        for (const auto& step : pre_replay) {
          state->moe_router_skip_roles.put_if_absent(step.node.id(), fi);
          claimed.put_if_absent(step.node.id(), 1);
        }
        for (const auto& ps : post_skips) {
          state->moe_router_skip_roles.put_if_absent(ps.id(), fi);
          claimed.put_if_absent(ps.id(), 1);
        }
        state->moe_router_roles.put_if_absent(inds_node->id(), fi);
        claimed.put_if_absent(inds_node->id(), 1);
        state->moe_router_folds.push_back(MoeRouterFold{
            logits,
            *inds_node,
            *ga,
            static_cast<uint32_t>(n_rows),
            static_cast<uint32_t>(num_experts),
            static_cast<uint32_t>(top_k),
            false,
            false,
            true,
            std::move(pre_replay),
            std::move(post_skips),
            false,
            false,
            std::nullopt,
            std::nullopt,
            0,
            0,
            0,
            MoeRouterFold::State::pending});
      }
    }
  }
  // Approximate GELU / GeGLU eager fold:
  //   gelu_approx(x) = (0.5 * x) * (1.0 + tanh(c_sqrt2pi * (x + c_cubic * x^3)))
  //   [optional: * up]
  // or the current nn.gelu_approx, which clips x for tanh and adds a term that
  // only the gradient needs:
  //   t = clip(x, -10, 10), u = 1.0 + tanh(c_sqrt2pi * (t + c_cubic * t^3))
  //   v = stop_gradient(u), gelu_approx(x) = (0.5 * x) * v + (0.5 * t) * (u - v)
  // Replaces 8 or 9 (current form: 14 or 15) serial elementwise dispatches with
  // one 8-bf16 uvec4 GegluBF16 dispatch (0-ULP bit-exact). Default ON;
  // MLX_OMARCHY_GEGLU_FUSION=0 disables.
  {
    const char* geglu_env = omarchy::env_str("MLX_OMARCHY_GEGLU_FUSION");
    const bool geglu_enabled =
        (geglu_env == nullptr || geglu_env[0] == '\0' ||
         std::strcmp(geglu_env, "0") != 0);
    if (geglu_enabled) {
      auto use_count = [&](const array& value) {
        auto* it = uses.find(value.id());
        return it == nullptr ? size_t{0} : *it;
      };
      std::unordered_map<std::uintptr_t, const array*> single_consumer;
      bool built_consumers = false;
      auto get_single_consumer = [&](const array& value) -> const array* {
        if (!built_consumers) {
          built_consumers = true;
          single_consumer.reserve(tape.size());
          for (const auto& tnode : tape) {
            for (const auto& in : tnode.inputs()) {
              auto it = single_consumer.find(in.id());
              if (it == single_consumer.end()) {
                single_consumer.emplace(in.id(), &tnode);
              } else {
                it->second = nullptr;
              }
            }
          }
        }
        auto it = single_consumer.find(value.id());
        return it == single_consumer.end() ? nullptr : it->second;
      };
      auto read_bf16_scalar = [&](const array& ref, float& out_val) -> bool {
        const array* src = &ref;
        if (const array* n = lookup(ref);
            n != nullptr && is_op(n, typeid(Broadcast)) &&
            n->inputs().size() == 1) {
          src = &n->inputs()[0];
        }
        if (src->size() != 1 || src->has_primitive() ||
            src->data_shared_ptr() == nullptr) {
          return false;
        }
        if (src->dtype() == bfloat16) {
          uint16_t raw = src->data<uint16_t>()[0];
          uint32_t bits = static_cast<uint32_t>(raw) << 16u;
          std::memcpy(&out_val, &bits, sizeof(float));
          return std::isfinite(out_val);
        }
        if (src->dtype() == float32) {
          out_val = src->data<float>()[0];
          return std::isfinite(out_val);
        }
        return false;
      };
      auto is_private_node = [&](const array* n,
                                 const array& anchor,
                                 size_t edges = 1) -> bool {
        return n != nullptr && !claimed.count(n->id()) &&
            n->dtype() == bfloat16 && n->shape() == anchor.shape() &&
            n->primitive().stream() == anchor.primitive().stream() &&
            use_count(*n) == edges && rope_norm_fold_node_private(*n, edges);
      };
      auto match_bin_scalar = [&](const array& bin,
                                  const array*& out_var,
                                  float& out_c) -> bool {
        if (bin.inputs().size() != 2) {
          return false;
        }
        if (read_bf16_scalar(bin.inputs()[1], out_c)) {
          out_var = &bin.inputs()[0];
          return true;
        }
        if (read_bf16_scalar(bin.inputs()[0], out_c)) {
          out_var = &bin.inputs()[1];
          return true;
        }
        return false;
      };
      // The nodes only the current form has. `half_x` and `u` are the d and r
      // nodes of the older form, and `t` stands where it reads x.
      struct CurrentForm {
        const array* half_x{nullptr};
        const array* u{nullptr};
        const array* v{nullptr};
        const array* primary{nullptr};
        const array* t{nullptr};
        const array* lo{nullptr};
        const array* x{nullptr};
        const array* half_t{nullptr};
        const array* delta{nullptr};
        const array* correction{nullptr};
      };
      auto match_current_form =
          [&](const array& s) -> std::optional<CurrentForm> {
        // `node` is a private Multiply whose inputs, in either order, are a
        // `kind` node and a private Multiply; returns {kind node, multiply}.
        auto split = [&](const array* node, const std::type_info& kind)
            -> std::pair<const array*, const array*> {
          if (is_op(node, typeid(Multiply)) && is_private_node(node, s)) {
            for (int i = 0; i < 2; ++i) {
              const array* a = lookup(node->inputs()[i]);
              const array* b = lookup(node->inputs()[1 - i]);
              if (is_op(a, kind) && is_op(b, typeid(Multiply)) &&
                  is_private_node(b, s)) {
                return {a, b};
              }
            }
          }
          return {nullptr, nullptr};
        };
        for (int i = 0; i < 2; ++i) {
          CurrentForm f;
          f.primary = lookup(s.inputs()[i]);
          f.correction = lookup(s.inputs()[1 - i]);
          const auto value = split(f.primary, typeid(StopGradient));
          const auto zero = split(f.correction, typeid(Subtract));
          f.v = value.first;
          f.half_x = value.second;
          f.delta = zero.first;
          f.half_t = zero.second;
          if (f.v == nullptr || f.delta == nullptr ||
              !is_private_node(f.v, s, 2) || !is_private_node(f.delta, s)) {
            continue;
          }
          f.u = lookup(f.v->inputs()[0]);
          const array* t_ref = nullptr;
          const array* lo_ref = nullptr;
          float c = 0.0f;
          if (!is_op(f.u, typeid(Add)) || !is_private_node(f.u, s, 2) ||
              f.delta->inputs()[0].id() != f.u->id() ||
              f.delta->inputs()[1].id() != f.v->id() ||
              !match_bin_scalar(*f.half_t, t_ref, c) || c != 0.5f) {
            continue;
          }
          f.t = lookup(*t_ref);
          if (!is_op(f.t, typeid(Minimum)) || !is_private_node(f.t, s, 3) ||
              !match_bin_scalar(*f.t, lo_ref, c) || c != 10.0f) {
            continue;
          }
          f.lo = lookup(*lo_ref);
          if (!is_op(f.lo, typeid(Maximum)) || !is_private_node(f.lo, s) ||
              !match_bin_scalar(*f.lo, f.x, c) || c != -10.0f) {
            continue;
          }
          return f;
        }
        return std::nullopt;
      };
      for (const auto& s_node : tape) {
        const bool is_sum = is_op(&s_node, typeid(Add));
        if ((!is_sum && !is_op(&s_node, typeid(Multiply))) ||
            claimed.count(s_node.id()) || s_node.dtype() != bfloat16 ||
            s_node.inputs().size() != 2 || s_node.size() == 0 ||
            (s_node.size() % 8u) != 0u) {
          continue;
        }
        const array* d_node = nullptr;
        const array* r_node = nullptr;
        std::optional<CurrentForm> current;
        if (is_sum) {
          current = match_current_form(s_node);
          if (!current) {
            continue;
          }
          d_node = current->half_x;
          r_node = current->u;
        } else {
          const array* in0 = lookup(s_node.inputs()[0]);
          const array* in1 = lookup(s_node.inputs()[1]);
          if (is_op(in0, typeid(Multiply)) && is_op(in1, typeid(Add))) {
            d_node = in0;
            r_node = in1;
          } else if (is_op(in1, typeid(Multiply)) && is_op(in0, typeid(Add))) {
            d_node = in1;
            r_node = in0;
          } else {
            continue;
          }
          if (!is_private_node(d_node, s_node) ||
              !is_private_node(r_node, s_node)) {
            continue;
          }
        }
        const array* gate_ref = nullptr;
        float c_half = 0.0f;
        if (!match_bin_scalar(*d_node, gate_ref, c_half) || c_half != 0.5f ||
            gate_ref->dtype() != bfloat16 ||
            gate_ref->shape() != s_node.shape() ||
            (current && current->x->id() != gate_ref->id())) {
          continue;
        }
        const std::uintptr_t center = current ? current->t->id() : gate_ref->id();
        const array* o_ref = nullptr;
        float c_one = 0.0f;
        if (!match_bin_scalar(*r_node, o_ref, c_one) || c_one != 1.0f) {
          continue;
        }
        const array* o_node = lookup(*o_ref);
        if (!is_op(o_node, typeid(Tanh)) || !is_private_node(o_node, s_node) ||
            o_node->inputs().size() != 1) {
          continue;
        }
        const array* n_node = lookup(o_node->inputs()[0]);
        if (!is_op(n_node, typeid(Multiply)) ||
            !is_private_node(n_node, s_node)) {
          continue;
        }
        const array* k_ref = nullptr;
        float c_sqrt2pi = 0.0f;
        if (!match_bin_scalar(*n_node, k_ref, c_sqrt2pi)) {
          continue;
        }
        const array* k_node = lookup(*k_ref);
        if (!is_op(k_node, typeid(Add)) || !is_private_node(k_node, s_node) ||
            k_node->inputs().size() != 2) {
          continue;
        }
        const array* j_ref = nullptr;
        if (k_node->inputs()[0].id() == center) {
          j_ref = &k_node->inputs()[1];
        } else if (k_node->inputs()[1].id() == center) {
          j_ref = &k_node->inputs()[0];
        } else {
          continue;
        }
        const array* j_node = lookup(*j_ref);
        if (!is_op(j_node, typeid(Multiply)) ||
            !is_private_node(j_node, s_node)) {
          continue;
        }
        const array* g_ref = nullptr;
        float c_cubic = 0.0f;
        if (!match_bin_scalar(*j_node, g_ref, c_cubic)) {
          continue;
        }
        const array* g_node = lookup(*g_ref);
        if (!is_op(g_node, typeid(Power)) || !is_private_node(g_node, s_node) ||
            g_node->inputs().size() != 2 ||
            g_node->inputs()[0].id() != center) {
          continue;
        }
        // The shader does not clip. With nn.gelu_approx's own coefficients
        // tanh is +-1 in bf16 from |x| = 10 on, clipped or not.
        if (current &&
            ((c_cubic != 0.044677734375f && c_cubic != 0.044715f) ||
             (c_sqrt2pi != 0.796875f && c_sqrt2pi != 0.7978845608f))) {
          continue;
        }
        float c_exp = 0.0f;
        if (!read_bf16_scalar(g_node->inputs()[1], c_exp) || c_exp != 3.0f) {
          continue;
        }
        const array* out_node = &s_node;
        std::optional<array> up_arr;
        std::vector<GegluFold::ReplayStep> replay;
        replay.reserve(current ? 15 : 8);
        // Evaluation order; the plan cache finds x through the first step.
        auto add_steps = [&](std::initializer_list<const array*> nodes) {
          for (const array* n : nodes) {
            replay.push_back(
                GegluFold::ReplayStep{*n, n->primitive_ptr(), n->inputs()});
          }
        };
        replay.push_back(GegluFold::ReplayStep{
            *d_node, d_node->primitive_ptr(), d_node->inputs()});
        if (current) {
          add_steps({current->lo, current->t});
        }
        replay.push_back(GegluFold::ReplayStep{
            *g_node, g_node->primitive_ptr(), g_node->inputs()});
        replay.push_back(GegluFold::ReplayStep{
            *j_node, j_node->primitive_ptr(), j_node->inputs()});
        replay.push_back(GegluFold::ReplayStep{
            *k_node, k_node->primitive_ptr(), k_node->inputs()});
        replay.push_back(GegluFold::ReplayStep{
            *n_node, n_node->primitive_ptr(), n_node->inputs()});
        replay.push_back(GegluFold::ReplayStep{
            *o_node, o_node->primitive_ptr(), o_node->inputs()});
        replay.push_back(GegluFold::ReplayStep{
            *r_node, r_node->primitive_ptr(), r_node->inputs()});
        if (current) {
          add_steps({current->v, current->primary, current->half_t,
                     current->delta, current->correction});
        }
        if (use_count(s_node) == 1 && rope_norm_fold_node_private(s_node, 1)) {
          const array* u_cand = get_single_consumer(s_node);
          if (u_cand != nullptr && is_op(u_cand, typeid(Multiply)) &&
              !claimed.count(u_cand->id()) && u_cand->dtype() == bfloat16 &&
              u_cand->shape() == s_node.shape() &&
              u_cand->primitive().stream() == s_node.primitive().stream() &&
              u_cand->inputs().size() == 2) {
            const array* other = nullptr;
            if (u_cand->inputs()[0].id() == s_node.id()) {
              other = &u_cand->inputs()[1];
            } else if (u_cand->inputs()[1].id() == s_node.id()) {
              other = &u_cand->inputs()[0];
            }
            if (other != nullptr && other->dtype() == bfloat16 &&
                other->shape() == s_node.shape() &&
                other->id() != s_node.id()) {
              replay.push_back(GegluFold::ReplayStep{
                  s_node, s_node.primitive_ptr(), s_node.inputs()});
              out_node = u_cand;
              up_arr = *other;
            }
          }
        }
        const size_t fi = state->geglu_folds.size();
        for (const auto& step : replay) {
          state->geglu_skip_roles.put_if_absent(step.node.id(), fi);
          claimed.put_if_absent(step.node.id(), 1);
        }
        state->geglu_roles.put_if_absent(out_node->id(), fi);
        claimed.put_if_absent(out_node->id(), 1);
        state->geglu_folds.push_back(GegluFold{
            *out_node,
            *gate_ref,
            std::move(up_arr),
            c_cubic,
            c_sqrt2pi,
            std::move(replay),
            GegluFold::State::pending});
      }
    }
  }
  // Unit-offset RMSNorm weight fold (`rms_norm(x, 1.0 + w)`):
  // Skips private 1D bf16 `Add(w, 1.0)` nodes whose sole consumer is a bf16
  // fast::RMSNorm served by standalone RMSNorm::eval_gpu, AddNormPair,
  // RopeNormFold, or RopePair. Default ON;
  // MLX_OMARCHY_RMSNORM_UNIT_WEIGHT=0 disables.
  {
    const char* uw_env = omarchy::env_str("MLX_OMARCHY_RMSNORM_UNIT_WEIGHT");
    const bool uw_enabled =
        (uw_env == nullptr || uw_env[0] == '\0' ||
         std::strcmp(uw_env, "0") != 0);
    if (uw_enabled) {
      auto use_count = [&](const array& value) {
        auto* it = uses.find(value.id());
        return it == nullptr ? size_t{0} : *it;
      };
      auto read_bf16_scalar_one = [&](const array& ref) -> bool {
        const array* src = &ref;
        if (const array* n = lookup(ref);
            n != nullptr && is_op(n, typeid(Broadcast)) &&
            n->inputs().size() == 1) {
          src = &n->inputs()[0];
        }
        if (src->size() != 1 || src->has_primitive() ||
            src->data_shared_ptr() == nullptr) {
          return false;
        }
        if (src->dtype() == bfloat16) {
          return src->data<uint16_t>()[0] == 0x3F80u;
        }
        if (src->dtype() == float32) {
          return src->data<float>()[0] == 1.0f;
        }
        return false;
      };
      // Build single-consumer map lazily only when a qualifying Add is seen.
      std::unordered_map<std::uintptr_t, const array*> single_consumer;
      bool built_consumers = false;
      auto get_single_consumer = [&](const array& value) -> const array* {
        if (!built_consumers) {
          built_consumers = true;
          single_consumer.reserve(tape.size());
          for (const auto& tnode : tape) {
            for (const auto& in : tnode.inputs()) {
              auto it = single_consumer.find(in.id());
              if (it == single_consumer.end()) {
                single_consumer.emplace(in.id(), &tnode);
              } else {
                it->second = nullptr;
              }
            }
          }
        }
        auto it = single_consumer.find(value.id());
        return it == single_consumer.end() ? nullptr : it->second;
      };
      for (const auto& add_node : tape) {
        if (!is_op(&add_node, typeid(Add)) || claimed.count(add_node.id()) ||
            add_node.dtype() != bfloat16 || add_node.ndim() != 1 ||
            add_node.inputs().size() != 2 || use_count(add_node) != 1 ||
            !rope_norm_fold_node_private(add_node, 1)) {
          continue;
        }
        const array* base_w = nullptr;
        if (read_bf16_scalar_one(add_node.inputs()[0])) {
          base_w = &add_node.inputs()[1];
        } else if (read_bf16_scalar_one(add_node.inputs()[1])) {
          base_w = &add_node.inputs()[0];
        } else {
          continue;
        }
        if (base_w->dtype() != bfloat16 || base_w->shape() != add_node.shape() ||
            base_w->id() == add_node.id()) {
          continue;
        }
        const array* cons = get_single_consumer(add_node);
        if (cons == nullptr || !is_op(cons, typeid(fast::RMSNorm)) ||
            cons->dtype() != bfloat16 || cons->inputs().size() != 2 ||
            cons->inputs()[1].id() != add_node.id() ||
            cons->inputs()[0].dtype() != bfloat16 ||
            cons->primitive().stream() != add_node.primitive().stream()) {
          continue;
        }
        // Only engage when the consuming RMSNorm is served by a route that
        // implements unit-offset weights: standalone RMSNorm::eval_gpu,
        // AddNormPair, or RopeNormFold / RopePair.
        const bool norm_supported = !claimed.count(cons->id()) ||
            state->add_norm_roles.find(cons->id()) != nullptr ||
            state->rope_norm_skip_roles.find(cons->id()) != nullptr;
        if (!norm_supported) {
          continue;
        }
        const size_t fi = state->unit_weight_folds.size();
        state->unit_weight_skip_roles.put_if_absent(add_node.id(), fi);
        claimed.put_if_absent(add_node.id(), 1);
        state->unit_weight_folds.push_back(UnitWeightFold{
            add_node,
            *base_w,
            add_node.primitive_ptr(),
            add_node.inputs(),
            UnitWeightFold::State::pending});
      }
    }
  }
  // Fused bf16-weight -> f32-logits router matmul fold:
  //   out = [Unflatten/Reshape](Matmul([Flatten/Reshape](AsType(f32, x_bf16)),
  //                                    AsType(f32, Transpose(w_bf16, {1, 0}))))
  // Eliminates CopyGeneralBF16 (weight transpose) + 2x CastBF16F32 by reading
  // bf16 x and row-major bf16 w directly in Qwen4RouterScoresF32 (flags=1).
  // Default ON; MLX_OMARCHY_ROUTER_BF16W_FUSE=0 disables.
  {
    const char* rb_env = omarchy::env_str("MLX_OMARCHY_ROUTER_BF16W_FUSE");
    const bool rb_enabled =
        (rb_env == nullptr || rb_env[0] == '\0' ||
         std::strcmp(rb_env, "0") != 0);
    if (rb_enabled) {
      auto use_count = [&](const array& value) {
        auto* it = uses.find(value.id());
        return it == nullptr ? size_t{0} : *it;
      };
      constexpr VkSubgroupFeatureFlags kRbSgOps =
          VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;
      constexpr VkSubgroupFeatureFlags kRbFusedSgOps =
          VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
          VK_SUBGROUP_FEATURE_SHUFFLE_BIT |
          VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT;
      const char* qrf_env = omarchy::env_str("MLX_OMARCHY_QWEN4_ROUTER_FUSED");
      const bool qrf_enabled =
          (qrf_env == nullptr || qrf_env[0] == '\0' ||
           std::strcmp(qrf_env, "0") != 0);
      TapeIndex<uint32_t> moe_f32_logits_map;
      if (qrf_enabled && !state->moe_router_folds.empty()) {
        moe_f32_logits_map.prepare(state->moe_router_folds.size() * 2 + 4);
        for (size_t i = 0; i < state->moe_router_folds.size(); ++i) {
          const auto& mf = state->moe_router_folds[i];
          if (mf.f32_topk_softmax && !mf.fused_bf16w) {
            moe_f32_logits_map.put_if_absent(
                mf.logits.id(), static_cast<uint32_t>(i));
          }
        }
      }
      for (const auto& mm : tape) {
        if (mm.dtype() != float32 || mm.ndim() != 2 || mm.inputs().size() != 2 ||
            !mm.has_primitive() || mm.size() == 0 || claimed.count(mm.id()) ||
            !is_op(&mm, typeid(Matmul))) {
          continue;
        }
        const int64_t m_rows = mm.shape(0);
        const int64_t e_exp = mm.shape(1);
        // Measured crossover vs MatmulF32 coopmat: 1.85x-19.9x faster for
        // M <= 64 (4.7x at M=1 decode), break-even near M=128.
        if (m_rows < 1 || m_rows > 64 || e_exp < 1 || e_exp > 256) {
          continue;
        }
        const Stream st = mm.primitive().stream();
        auto is_priv = [&](const array* n) -> bool {
          return n != nullptr && !claimed.count(n->id()) &&
              n->primitive().stream() == st && use_count(*n) == 1 &&
              rope_norm_fold_node_private(*n, 1);
        };
        // RHS: AsType(f32, Transpose(w_bf16, {1, 0}))
        const array* f_node = lookup(mm.inputs()[1]);
        if (f_node == nullptr || !is_op(f_node, typeid(AsType)) ||
            !is_priv(f_node) || f_node->dtype() != float32 ||
            f_node->inputs().size() != 1 ||
            f_node->inputs()[0].dtype() != bfloat16) {
          continue;
        }
        const array* e_node = lookup(f_node->inputs()[0]);
        if (e_node == nullptr || !is_op(e_node, typeid(Transpose)) ||
            !is_priv(e_node) || e_node->dtype() != bfloat16 ||
            e_node->inputs().size() != 1) {
          continue;
        }
        const auto& t_axes =
            static_cast<const Transpose&>(e_node->primitive()).state();
        if (t_axes.size() != 2 || t_axes[0] != 1 || t_axes[1] != 0) {
          continue;
        }
        const array& w_arr = e_node->inputs()[0];
        if (w_arr.dtype() != bfloat16 || w_arr.ndim() != 2 ||
            w_arr.shape(0) != e_exp) {
          continue;
        }
        const int64_t k_dim = w_arr.shape(1);
        if (k_dim < 32 || (k_dim % 8) != 0) {
          continue;
        }
        // LHS: [Flatten/Reshape](AsType(f32, x_bf16))
        const array* c_node = nullptr;
        const array* b_cand = lookup(mm.inputs()[0]);
        if (b_cand != nullptr &&
            (is_op(b_cand, typeid(Flatten)) ||
             is_op(b_cand, typeid(Reshape))) &&
            is_priv(b_cand) && b_cand->dtype() == float32 &&
            b_cand->inputs().size() == 1 &&
            b_cand->inputs()[0].dtype() == float32) {
          c_node = b_cand;
          b_cand = lookup(c_node->inputs()[0]);
        }
        if (b_cand == nullptr || !is_op(b_cand, typeid(AsType)) ||
            !is_priv(b_cand) || b_cand->dtype() != float32 ||
            b_cand->inputs().size() != 1 ||
            b_cand->inputs()[0].dtype() != bfloat16) {
          continue;
        }
        const array& x_arr = b_cand->inputs()[0];
        if (x_arr.ndim() < 1 || x_arr.shape(-1) != k_dim ||
            x_arr.size() != m_rows * k_dim) {
          continue;
        }
        const Device* dev = stream_device(mm);
        if (dev == nullptr) {
          continue;
        }
        const auto& caps = dev->capabilities();
        if ((caps.subgroup_size != 32u && !caps.subgroup_size_32_wide_admitted &&
             caps.subgroup_size_32_admitted_max_wg < 128u) ||
            (caps.subgroup_operations & kRbSgOps) != kRbSgOps ||
            caps.max_compute_work_group_invocations < 128u ||
            caps.max_compute_work_group_size[0] < 128u) {
          continue;
        }
        // Optional trailing Unflatten / Reshape on mm.
        const array* out_node = &mm;
        bool mm_skipped = false;
        if (use_count(mm) == 1 && rope_norm_fold_node_private(mm, 1)) {
          if (auto* cu = consumer_of.find(mm.id());
              cu != nullptr && *cu != nullptr) {
            const array* u_cand = *cu;
            if ((is_op(u_cand, typeid(Unflatten)) ||
                 is_op(u_cand, typeid(Reshape))) &&
                !claimed.count(u_cand->id()) &&
                u_cand->primitive().stream() == st &&
                u_cand->dtype() == float32 && u_cand->ndim() >= 1 &&
                u_cand->shape(-1) == e_exp &&
                u_cand->size() == m_rows * e_exp) {
              out_node = u_cand;
              mm_skipped = true;
            }
          }
        }
        std::vector<Bf16RouterMatmulFold::ReplayStep> replay;
        replay.reserve(5);
        replay.push_back(Bf16RouterMatmulFold::ReplayStep{
            *b_cand, b_cand->primitive_ptr(), b_cand->inputs()});
        if (c_node != nullptr) {
          replay.push_back(Bf16RouterMatmulFold::ReplayStep{
              *c_node, c_node->primitive_ptr(), c_node->inputs()});
        }
        replay.push_back(Bf16RouterMatmulFold::ReplayStep{
            *e_node, e_node->primitive_ptr(), e_node->inputs()});
        replay.push_back(Bf16RouterMatmulFold::ReplayStep{
            *f_node, f_node->primitive_ptr(), f_node->inputs()});
        if (mm_skipped) {
          replay.push_back(Bf16RouterMatmulFold::ReplayStep{
              mm, mm.primitive_ptr(), mm.inputs()});
        }
        // If out_node (logits) feeds a private Mode 1 MoeRouterFold
        // (Negative + ArgPartition + Slice + GatherAxis + Softmax), merge the
        // bf16 router matmul into that MoeRouterFold so Qwen4RouterFusedTopkRenormBF16
        // runs linear + top-K + softmax in a single dispatch via split_ticket_buf.
        if (qrf_enabled && !state->moe_router_folds.empty()) {
          if (auto* mfit = moe_f32_logits_map.find(out_node->id());
              mfit != nullptr) {
            const uint32_t mf_idx = *mfit;
            auto& mf = state->moe_router_folds[mf_idx];
            auto& mut_dev = device(st.device.index);
            if (!mf.fused_bf16w && mf.f32_topk_softmax &&
                mf.n_rows == static_cast<uint32_t>(m_rows) &&
                mf.num_experts == static_cast<uint32_t>(e_exp) &&
                mf.n_rows >= 1u && mf.n_rows <= 64u &&
                mf.num_experts >= 2u && mf.num_experts <= 256u &&
                mf.top_k >= 1u && mf.top_k <= 16u &&
                mf.top_k < mf.num_experts &&
                out_node->primitive().stream() ==
                    mf.inds_out.primitive().stream() &&
                mf.logits_private &&
                mut_dev.compute().binding_limit() >= 6u &&
                (caps.subgroup_operations & kRbFusedSgOps) == kRbFusedSgOps) {
              std::vector<MoeRouterFold::ReplayStep> merged;
              merged.reserve(replay.size() + 1 + mf.pre_replay.size());
              for (auto& step : replay) {
                state->moe_router_skip_roles.put_if_absent(
                    step.node.id(), mf_idx);
                claimed.put_if_absent(step.node.id(), 1);
                merged.push_back(MoeRouterFold::ReplayStep{
                    std::move(step.node),
                    std::move(step.prim),
                    std::move(step.inputs)});
              }
              state->moe_router_skip_roles.put_if_absent(
                  out_node->id(), mf_idx);
              claimed.put_if_absent(out_node->id(), 1);
              merged.push_back(MoeRouterFold::ReplayStep{
                  *out_node, out_node->primitive_ptr(), out_node->inputs()});
              for (auto& step : mf.pre_replay) {
                merged.push_back(std::move(step));
              }
              mf.pre_replay = std::move(merged);
              mf.fused_bf16w = true;
              mf.router_x = x_arr;
              mf.router_w = w_arr;
              mf.router_x_parent_id = b_cand->id();
              mf.router_w_parent_id = e_node->id();
              mf.router_k_dim = static_cast<uint32_t>(k_dim);
              continue;
            }
          }
        }
        const size_t fi = state->router_bf16w_folds.size();
        for (const auto& step : replay) {
          state->router_bf16w_roles.put_if_absent(
              step.node.id(), static_cast<uint32_t>(fi));
          claimed.put_if_absent(step.node.id(), 1);
        }
        state->router_bf16w_roles.put_if_absent(
            out_node->id(),
            EagerFusionState::kRouterBf16wFireBit | static_cast<uint32_t>(fi));
        claimed.put_if_absent(out_node->id(), 1);
        state->router_bf16w_folds.push_back(Bf16RouterMatmulFold{
            *out_node,
            x_arr,
            w_arr,
            b_cand->id(),
            e_node->id(),
            static_cast<uint32_t>(m_rows),
            static_cast<uint32_t>(e_exp),
            static_cast<uint32_t>(k_dim),
            std::move(replay),
            Bf16RouterMatmulFold::State::pending});
      }
    }
  }
  // Fused FP GatherQMM (nvfp4/mxfp4/mxfp8, m == 1) + InklingSwigluInterleaved:
  // skips private GatherQMM nodes feeding InklingSwigluInterleaved directly and
  // computes 0-ULP SoftcappedSwiGLU inside the GatherQMM store epilogue.
  // Default ON; MLX_OMARCHY_GATHER_FP_SWIGLU=0 disables.
  {
    const char* gfs_env = omarchy::env_str("MLX_OMARCHY_GATHER_FP_SWIGLU");
    const bool gfs_enabled =
        (gfs_env == nullptr || gfs_env[0] == '\0' ||
         std::strcmp(gfs_env, "0") != 0);
    if (gfs_enabled) {
      auto use_count = [&](const array& value) {
        auto* it = uses.find(value.id());
        return it == nullptr ? size_t{0} : *it;
      };
      for (const auto& swiglu_node : tape) {
        if (!is_op(&swiglu_node, typeid(fast::InklingSwigluInterleaved)) ||
            claimed.count(swiglu_node.id()) ||
            swiglu_node.dtype() != bfloat16 ||
            swiglu_node.inputs().size() != 1 || swiglu_node.ndim() < 2) {
          continue;
        }
        const array* gather = lookup(swiglu_node.inputs()[0]);
        if (gather == nullptr || !is_op(gather, typeid(GatherQMM)) ||
            claimed.count(gather->id()) || gather->dtype() != bfloat16 ||
            gather->primitive().stream() != swiglu_node.primitive().stream() ||
            use_count(*gather) != 1 || !rope_norm_fold_node_private(*gather, 1) ||
            gather->ndim() < 2 || gather->shape(-2) != 1 ||
            gather->shape(-1) != swiglu_node.shape(-1) * 2) {
          continue;
        }
        const auto [group_size, bits, mode, transpose, left_sorted, right_sorted] =
            static_cast<const GatherQMM&>(gather->primitive()).state();
        (void)left_sorted;
        if (!transpose || mode == QuantizationMode::Affine || right_sorted) {
          continue;
        }
        const bool fp_layout_ok =
            (bits == 4 && (group_size == 16 || group_size == 32)) ||
            (bits == 8 && group_size == 32);
        const bool has_gs =
            (mode == QuantizationMode::Nvfp4 && gather->inputs().size() == 6);
        if (!fp_layout_ok || (gather->inputs().size() != 5 && !has_gs)) {
          continue;
        }
        const array& lhs = gather->inputs()[3 + (has_gs ? 1 : 0)];
        if (lhs.size() == 0 || lhs.size() > 128) {
          continue;
        }
        const auto& sp = static_cast<const fast::InklingSwigluInterleaved&>(
            swiglu_node.primitive());
        const size_t fi = state->gather_fp_swiglu_folds.size();
        state->gather_fp_swiglu_skip_roles.put_if_absent(gather->id(), fi);
        state->gather_fp_swiglu_roles.put_if_absent(swiglu_node.id(), fi);
        claimed.put_if_absent(gather->id(), 1);
        claimed.put_if_absent(swiglu_node.id(), 1);
        state->gather_fp_swiglu_folds.push_back(GatherFpSwigluFold{
            *gather,
            gather->primitive_ptr(),
            gather->inputs(),
            swiglu_node,
            sp.gate_cap(),
            sp.up_cap(),
            GatherFpSwigluFold::State::pending});
      }
    }
  }
  // Fused FP GatherQMM (nvfp4 lanes, m == 1) + InklingMoeCombine: skips the
  // private GatherQMM node feeding InklingMoeCombine directly and computes
  // the router-weighted expert sum inside the gather store epilogue.
  // Default OFF pending the real-model divergence fix;
  // MLX_OMARCHY_GATHER_FP_COMBINE=1 opts in.
  {
    const char* gfc_env = omarchy::env_str("MLX_OMARCHY_GATHER_FP_COMBINE");
    // Default OFF: on G17C the fold fires and changes decode output
    // (deterministic token divergence) while the A/B on clean inputs is
    // bit-identical — the trigger is in the model-graph context and is
    // still being isolated. Opt back in with =1 for debugging.
    const bool gfc_enabled =
        (gfc_env != nullptr && gfc_env[0] != '\0' &&
         std::strcmp(gfc_env, "0") != 0);
    if (gfc_enabled) {
      for (const auto& combine_node : tape) {
        if (!is_op(&combine_node, typeid(fast::InklingMoeCombine)) ||
            claimed.count(combine_node.id()) ||
            combine_node.dtype() != bfloat16 ||
            combine_node.inputs().size() != 2) {
          continue;
        }
        const array* gather = lookup(combine_node.inputs()[0]);
        const array& wt_node = combine_node.inputs()[1];
        // Inkling's experts call squeezes the m == 1 dim between the
        // gather and the combine: walk that private single-input view
        // chain (Squeeze/Reshape/ExpandDims, metadata-only) back to the
        // GatherQMM. The views are claimed below so their eval does not
        // materialize the gather the fused kernel replaces.
        std::vector<const array*> chain_views;
        while (gather != nullptr && chain_views.size() < 4 &&
               (is_op(gather, typeid(Squeeze)) ||
                is_op(gather, typeid(Reshape)) ||
                is_op(gather, typeid(ExpandDims))) &&
               gather->inputs().size() == 1 &&
               gather->dtype() == bfloat16 &&
               !claimed.count(gather->id()) && uses[gather->id()] == 1 &&
               gather->primitive().stream() ==
                   combine_node.primitive().stream() &&
               rope_norm_fold_node_private(*gather, 1)) {
          chain_views.push_back(gather);
          gather = lookup(gather->inputs()[0]);
        }
        if (gather == nullptr || !is_op(gather, typeid(GatherQMM)) ||
            claimed.count(gather->id()) || gather->dtype() != bfloat16 ||
            gather->primitive().stream() !=
                combine_node.primitive().stream() ||
            uses[gather->id()] != 1 ||
            !rope_norm_fold_node_private(*gather, 1) ||
            wt_node.dtype() != float32) {
          continue;
        }
        const auto [group_size, bits, mode, transpose, left_sorted,
                    right_sorted] =
            static_cast<const GatherQMM&>(gather->primitive()).state();
        (void)left_sorted;
        // The combine epilogue lives only in the NVFP4 lanes shaders and
        // needs the per-expert global-scale input.
        if (!transpose || mode != QuantizationMode::Nvfp4 || right_sorted ||
            bits != 4 || group_size != 16 || gather->inputs().size() != 6) {
          continue;
        }
        const array& lhs = gather->inputs()[4];
        if (lhs.size() == 0 || lhs.size() >= 16 ||
            wt_node.size() != lhs.size()) {
          continue;
        }
        const size_t fi = state->gather_fp_combine_folds.size();
        state->gather_fp_combine_skip_roles.put_if_absent(gather->id(), fi);
        state->gather_fp_combine_roles.put_if_absent(combine_node.id(), fi);
        claimed.put_if_absent(gather->id(), 1);
        claimed.put_if_absent(combine_node.id(), 1);
        std::vector<GatherFpCombineFold::ReplayStep> extra_replay;
        extra_replay.reserve(chain_views.size());
        for (const array* view : chain_views) {
          state->gather_fp_combine_skip_roles.put_if_absent(view->id(), fi);
          claimed.put_if_absent(view->id(), 1);
        }
        for (auto it = chain_views.rbegin(); it != chain_views.rend();
             ++it) {
          extra_replay.push_back(GatherFpCombineFold::ReplayStep{
              **it, (*it)->primitive_ptr(), (*it)->inputs()});
        }
        state->gather_fp_combine_folds.push_back(GatherFpCombineFold{
            *gather,
            gather->primitive_ptr(),
            gather->inputs(),
            combine_node,
            wt_node,
            std::move(extra_replay),
            GatherFpCombineFold::State::pending});
      }
    }
  }
  // InklingPostAttnConvNorm / InklingPostMlpConvRes + DepthAttention(Norm):
  // a normed output read only by a depth-attention partial input lets the
  // producer's split pass skip its NormApply; the consumer's vec4 kernel
  // applies the RMS scale as it loads the row, and its other routes run the
  // NormApply themselves. Planned before the combine folds, whose state
  // holds a conv-res output.
  for (const auto& cons : tape) {
    if (claimed.count(cons.id())) {
      continue;
    }
    const array* nrm = nullptr;
    if (is_op(&cons, typeid(fast::DepthAttention)) ||
        is_op(&cons, typeid(fast::DepthAttentionNorm))) {
      const array& in = cons.inputs()[1];
      if (uses[in.id()] == 1) {
        nrm = norm_apply_fold_input(cons, lookup(in) != nullptr);
      }
    }
    if (nrm == nullptr) {
      continue;
    }
    const size_t fi = state->norm_apply_folds.size();
    state->norm_apply_consumer_roles.put_if_absent(cons.id(), fi);
    state->norm_apply_producer_roles.put_if_absent(nrm->id(), fi);
    for (const auto& sib : nrm->siblings()) {
      state->norm_apply_producer_roles.put_if_absent(sib.id(), fi);
    }
    claimed.put_if_absent(cons.id(), 1);
    state->norm_apply_folds.push_back(
        NormApplyFold{cons.id(), lookup(*nrm) != nullptr, false, {}});
  }
  // InklingMoeCombine + InklingPostMlpConvRes (decode, L == 1): skips the
  // private combine node that feeds the conv-res x input; the conv-res split
  // kernel forms x per channel from the combine's expert rows and routing
  // weights. Off the split route the dispatch refuses and the combine
  // replays. Where the NormApply fold above owns the conv-res and the
  // expert rows come from a private nvfp4 GatherQMM through private views,
  // the fold skips those too; off the gather's lanes-8 two-rows-per-lane
  // kernel the dispatch refuses and the gather and the views replay.
  for (const auto& conv_node : tape) {
    if (!is_op(&conv_node, typeid(fast::InklingPostMlpConvRes)) ||
        claimed.count(conv_node.id()) || conv_node.inputs().size() != 4) {
      continue;
    }
    const array& x = conv_node.inputs()[1];
    const array* combine = lookup(x);
    // Every conv-res output holds the conv-res inputs, so the combine has
    // one reader edge per output.
    if (combine == nullptr || x.ndim() != 3 || x.shape(1) != 1 ||
        !is_op(combine, typeid(fast::InklingMoeCombine)) ||
        claimed.count(combine->id()) || combine->inputs().size() != 2 ||
        combine->primitive().stream() != conv_node.primitive().stream() ||
        uses[combine->id()] != 1 ||
        !rope_norm_fold_node_private(
            *combine, conv_node.siblings().size() + 1)) {
      continue;
    }
    // The expert output GEMM behind the combine's expert rows, through at
    // most four views (the model's m == 1 squeeze).
    std::vector<GatherFpCombineFold::ReplayStep> gather_steps;
    if (gather_convres_enabled() &&
        state->norm_apply_producer_roles.find(conv_node.id()) != nullptr) {
      std::vector<const array*> views;
      const array* g = lookup(combine->inputs()[0]);
      while (g != nullptr && views.size() < 4 && !claimed.count(g->id()) &&
             uses[g->id()] == 1 && gather_convres_view(*g, *combine)) {
        views.push_back(g);
        g = lookup(g->inputs()[0]);
      }
      if (g != nullptr && !claimed.count(g->id()) && uses[g->id()] == 1 &&
          gather_convres_gather(*g, *combine)) {
        gather_steps.reserve(views.size() + 1);
        gather_steps.push_back(GatherFpCombineFold::ReplayStep{
            *g, g->primitive_ptr(), g->inputs()});
        for (auto it = views.rbegin(); it != views.rend(); ++it) {
          gather_steps.push_back(GatherFpCombineFold::ReplayStep{
              **it, (*it)->primitive_ptr(), (*it)->inputs()});
        }
      }
    }
    const size_t fi = state->moe_combine_convres_folds.size();
    state->moe_combine_convres_skip_roles.put_if_absent(combine->id(), fi);
    for (const auto& step : gather_steps) {
      state->moe_combine_convres_skip_roles.put_if_absent(step.node.id(), fi);
      claimed.put_if_absent(step.node.id(), 1);
    }
    // A settle can reach any conv-res output first, so each one carries
    // the role.
    state->moe_combine_convres_roles.put_if_absent(conv_node.id(), fi);
    for (const auto& sib : conv_node.siblings()) {
      state->moe_combine_convres_roles.put_if_absent(sib.id(), fi);
    }
    claimed.put_if_absent(combine->id(), 1);
    claimed.put_if_absent(conv_node.id(), 1);
    state->moe_combine_convres_folds.push_back(MoeCombineConvResFold{
        *combine,
        combine->primitive_ptr(),
        combine->inputs(),
        conv_node,
        std::move(gather_steps),
        MoeCombineConvResFold::State::pending});
  }
  // QuantizedMatmul (the o_proj) + InklingPostAttnConvNorm (decode, B == L
  // == 1): skips the private o_proj node whose output is the conv-norm x
  // input; one GEMV dispatch with the split pass as a per-column epilogue
  // writes the conv-norm outputs. Only where the NormApply fold above
  // owns the conv-norm, since its consumer forms the RMS partials. Off the
  // R2S4W2 batch-1 GEMV or the split route the dispatch refuses and the
  // o_proj replays.
  if (qmm_convres_enabled()) {
    for (const auto& conv_node : tape) {
      if (!is_op(&conv_node, typeid(fast::InklingPostAttnConvNorm)) ||
          claimed.count(conv_node.id()) || conv_node.inputs().size() != 4 ||
          state->norm_apply_producer_roles.find(conv_node.id()) == nullptr) {
        continue;
      }
      const array* qmm = lookup(conv_node.inputs()[1]);
      if (qmm == nullptr || claimed.count(qmm->id()) ||
          uses[qmm->id()] != 1 || !qmm_convres_fold_nodes(*qmm, conv_node)) {
        continue;
      }
      const size_t fi = state->qmm_convres_folds.size();
      state->qmm_convres_skip_roles.put_if_absent(qmm->id(), fi);
      // A settle can reach any conv-norm output first, so each one carries
      // the role.
      state->qmm_convres_roles.put_if_absent(conv_node.id(), fi);
      for (const auto& sib : conv_node.siblings()) {
        state->qmm_convres_roles.put_if_absent(sib.id(), fi);
      }
      claimed.put_if_absent(qmm->id(), 1);
      claimed.put_if_absent(conv_node.id(), 1);
      state->qmm_convres_folds.push_back(QmmConvResFold{
          *qmm,
          qmm->primitive_ptr(),
          qmm->inputs(),
          conv_node,
          QmmConvResFold::State::pending});
    }
  }
  // QuantizedMatmul (a sublayer's output projection) + HcInject (decode, one
  // row): skips the private projection node; one GEMV dispatch writes the
  // injected streams. Runs after the MoE epilogue fold above, which claims
  // the HcInject behind a gather. Where the projection would not take a word
  // column the dispatch refuses and the projection replays.
  for (const auto& inj : tape) {
    if (!is_op(&inj, typeid(fast::HcInject)) || claimed.count(inj.id()) ||
        inj.inputs().size() != 3) {
      continue;
    }
    const Device* dev = stream_device(inj);
    if (dev == nullptr || !qmm_hc_inject_enabled(*dev)) {
      continue;
    }
    const array* qmm = lookup(inj.inputs()[1]);
    if (qmm == nullptr || claimed.count(qmm->id()) || uses[qmm->id()] != 1 ||
        !qmm_hc_inject_fold_nodes(*qmm, inj)) {
      continue;
    }
    const size_t fi = state->qmm_hc_inject_folds.size();
    state->qmm_hc_inject_skip_roles.put_if_absent(qmm->id(), fi);
    state->qmm_hc_inject_roles.put_if_absent(inj.id(), fi);
    claimed.put_if_absent(qmm->id(), 1);
    claimed.put_if_absent(inj.id(), 1);
    state->qmm_hc_inject_folds.push_back(QmmHcInjectFold{
        *qmm,
        qmm->primitive_ptr(),
        qmm->inputs(),
        inj,
        QmmHcInjectFold::State::pending});
  }
  // Fused grouped RMSNorm (weight=None) + Reshape + Multiply(weight):
  //   r1  = [Reshape](x)                         (..., G, D)
  //   rn  = fast::RMSNorm(r1, scalar_one, eps)   (..., G, D)
  //   r2  = Reshape(rn)                          (..., G*D)
  //   out = Multiply(r2, [Broadcast](w))         (..., G*D)
  // Eliminates the trailing Multiply dispatch and intermediate tensor traffic
  // via FastRmsNorm(Apple)BF16 with matrix_k = G and flags bit 1 (0-ULP
  // intermediate bf16 rounding). Default ON; MLX_OMARCHY_GROUPED_RMSNORM_FUSE=0
  // disables.
  {
    const char* gr_env = omarchy::env_str("MLX_OMARCHY_GROUPED_RMSNORM_FUSE");
    const bool gr_enabled =
        (gr_env == nullptr || gr_env[0] == '\0' ||
         std::strcmp(gr_env, "0") != 0);
    if (gr_enabled) {
      auto use_count = [&](const array& value) {
        auto* it = uses.find(value.id());
        return it == nullptr ? size_t{0} : *it;
      };
      for (const auto& mul : tape) {
        if (mul.dtype() != bfloat16 || mul.ndim() < 1 ||
            mul.inputs().size() != 2 || !mul.has_primitive() ||
            mul.size() == 0 || claimed.count(mul.id()) ||
            !is_op(&mul, typeid(Multiply))) {
          continue;
        }
        const Stream st = mul.primitive().stream();
        auto is_priv = [&](const array* n) -> bool {
          return n != nullptr && !claimed.count(n->id()) &&
              n->primitive().stream() == st && use_count(*n) == 1 &&
              rope_norm_fold_node_private(*n, 1);
        };
        const array* r2_node = nullptr;
        const array* rn_node = nullptr;
        int w_slot = -1;
        for (int slot = 0; slot < 2; ++slot) {
          const array* cand_r2 = lookup(mul.inputs()[slot]);
          if (cand_r2 == nullptr || !is_op(cand_r2, typeid(Reshape)) ||
              !is_priv(cand_r2) || cand_r2->dtype() != bfloat16 ||
              cand_r2->inputs().size() != 1) {
            continue;
          }
          const array* cand_rn = lookup(cand_r2->inputs()[0]);
          if (cand_rn == nullptr || !is_op(cand_rn, typeid(fast::RMSNorm)) ||
              !is_priv(cand_rn) || cand_rn->dtype() != bfloat16 ||
              cand_rn->inputs().size() != 2 || cand_rn->ndim() < 2) {
            continue;
          }
          r2_node = cand_r2;
          rn_node = cand_rn;
          w_slot = 1 - slot;
          break;
        }
        if (rn_node == nullptr || w_slot < 0) {
          continue;
        }
        const int64_t g_dim = rn_node->shape(-1);
        const int64_t n_groups = rn_node->shape(-2);
        const int64_t full_dim = n_groups * g_dim;
        if (n_groups < 2 || g_dim < 32 ||
            mul.shape(-1) != full_dim || mul.size() != rn_node->size()) {
          continue;
        }
        const int64_t total_rows = rn_node->size() / g_dim;
        if (total_rows <= 0 ||
            total_rows > std::numeric_limits<uint32_t>::max() ||
            full_dim > std::numeric_limits<uint32_t>::max()) {
          continue;
        }
        const array& w_one = rn_node->inputs()[1];
        if (w_one.dtype() != bfloat16 || w_one.size() != 1 ||
            w_one.has_primitive()) {
          continue;
        }
        // Optional input Reshape before RMSNorm (zero-copy view: unwrap even
        // when not skippable, and only skip/claim when private).
        const array* r1_node = lookup(rn_node->inputs()[0]);
        bool skip_r1 = false;
        array x_arr = rn_node->inputs()[0];
        std::uintptr_t x_parent_id = rn_node->id();
        if (r1_node != nullptr && is_op(r1_node, typeid(Reshape)) &&
            r1_node->dtype() == bfloat16 && r1_node->inputs().size() == 1 &&
            r1_node->inputs()[0].dtype() == bfloat16 &&
            r1_node->inputs()[0].size() == rn_node->size()) {
          x_arr = r1_node->inputs()[0];
          x_parent_id = r1_node->id();
          skip_r1 = is_priv(r1_node);
        }
        // Weight operand: [Broadcast](w_vec) where w_vec has size == G * D.
        // Broadcast is a zero-copy view (often scheduled outside the GPU
        // stream), so unwrap without requiring stream match / privacy.
        const array* bcast_node = lookup(mul.inputs()[w_slot]);
        bool skip_bcast = false;
        array w_arr = mul.inputs()[w_slot];
        std::uintptr_t w_parent_id = mul.id();
        if (bcast_node != nullptr && is_op(bcast_node, typeid(Broadcast)) &&
            bcast_node->dtype() == bfloat16 &&
            bcast_node->inputs().size() == 1) {
          w_arr = bcast_node->inputs()[0];
          w_parent_id = bcast_node->id();
          skip_bcast = is_priv(bcast_node);
        }
        if (w_arr.dtype() != bfloat16 || w_arr.size() != full_dim ||
            w_arr.ndim() < 1 || w_arr.shape(-1) != full_dim) {
          continue;
        }
        const float eps =
            static_cast<const fast::RMSNorm&>(rn_node->primitive())
                .state()
                .second;
        std::vector<EagerFusionState::GroupedRmsNormFold::ReplayStep> replay;
        replay.reserve(4);
        if (skip_r1) {
          replay.push_back(EagerFusionState::GroupedRmsNormFold::ReplayStep{
              *r1_node, r1_node->primitive_ptr(), r1_node->inputs()});
        }
        replay.push_back(EagerFusionState::GroupedRmsNormFold::ReplayStep{
            *rn_node, rn_node->primitive_ptr(), rn_node->inputs()});
        replay.push_back(EagerFusionState::GroupedRmsNormFold::ReplayStep{
            *r2_node, r2_node->primitive_ptr(), r2_node->inputs()});
        if (skip_bcast) {
          replay.push_back(EagerFusionState::GroupedRmsNormFold::ReplayStep{
              *bcast_node, bcast_node->primitive_ptr(), bcast_node->inputs()});
        }
        const size_t fi = state->grouped_rms_folds.size();
        for (const auto& step : replay) {
          state->grouped_rms_roles.put_if_absent(
              step.node.id(), static_cast<uint32_t>(fi));
          claimed.put_if_absent(step.node.id(), 1);
        }
        state->grouped_rms_roles.put_if_absent(
            mul.id(),
            EagerFusionState::kGroupedRmsFireBit | static_cast<uint32_t>(fi));
        claimed.put_if_absent(mul.id(), 1);
        state->grouped_rms_folds.push_back(EagerFusionState::GroupedRmsNormFold{
            mul,
            std::move(x_arr),
            w_one,
            std::move(w_arr),
            x_parent_id,
            rn_node->id(),
            w_parent_id,
            static_cast<uint32_t>(n_groups),
            static_cast<uint32_t>(g_dim),
            static_cast<uint32_t>(total_rows),
            eps,
            std::move(replay),
            EagerFusionState::GroupedRmsNormFold::State::pending});
      }
    }
  }
  // Generic Sigmoid -> Multiply pair fold (MLX_OMARCHY_EAGER_SIGMUL=0
  // disables; default ON). tail = Multiply(x, Sigmoid(g)) whose sigmoid
  // operand has one consumer and no outside reference folds into one
  // fused elementwise chain dispatch (r0 = sigmoid(g); out = x * r0),
  // deleting the standalone Sigmoid dispatch. Runs last among the
  // planning passes so the swiglu/out-gate/GDN/grouped-norm folds claim
  // their members first; only unclaimed leftovers pair here.
  {
    const char* sigmul_env = omarchy::env_str("MLX_OMARCHY_EAGER_SIGMUL");
    const bool sigmul_enabled =
        (sigmul_env == nullptr || sigmul_env[0] == '\0' ||
         std::strcmp(sigmul_env, "0") != 0);
    if (sigmul_enabled) {
      for (const auto& tail : tape) {
        if (!is_op(&tail, typeid(Multiply)) || tail.inputs().size() != 2 ||
            claimed.count(tail.id())) {
          continue;
        }
        const array* left = lookup(tail.inputs()[0]);
        const array* right = lookup(tail.inputs()[1]);
        auto foldable_sigmoid = [&](const array* s) {
          return s != nullptr && is_op(s, typeid(Sigmoid)) &&
              s->inputs().size() == 1 && uses[s->id()] == 1 &&
              !claimed.count(s->id()) &&
              rope_norm_fold_node_private(*s, 1) &&
              s->dtype() == tail.dtype() &&
              s->primitive().stream() == tail.primitive().stream();
        };
        const bool la = foldable_sigmoid(left);
        const bool lb = foldable_sigmoid(right);
        if (!la && !lb) {
          continue;
        }
        const array* sigmoid = la ? left : right;
        // mul(sigma(a), sigma(b)): a second foldable sigmoid operand
        // joins as a fork member — registers resolve positionally, so
        // the join reads both as registers and the pair fuses into the
        // chain's single dispatch. Evaluation order between sibling
        // sigmoids is not tape order, so either σ opens the chain and
        // the other joins as a sibling (fold_eager_member handles both).
        const array* fork = (la && lb && left != right) ? right : nullptr;
        // Chain a lone Multiply consumer of the tail: mul(sigma(a),b)*c
        // folds as sigmoid -> gate_mul -> output_mul (the swiglu 3-node
        // shape), so the residual multiply does not dispatch alone. The
        // tail must be tape-private (uses==1 and no external output ref)
        // since as a gate_mul member its buffer never materializes.
        const array* second = nullptr;
        if (uses[tail.id()] == 1 && rope_norm_fold_node_private(tail, 1)) {
          const array* cons = consumer_of[tail.id()];
          if (cons != nullptr && is_op(cons, typeid(Multiply)) &&
              cons->inputs().size() == 2 && !claimed.count(cons->id()) &&
              cons->dtype() == tail.dtype() &&
              cons->primitive().stream() == tail.primitive().stream()) {
            second = cons;
          }
        }
        const std::uintptr_t gid = second ? second->id() : tail.id();
        state->roles.emplace(
            sigmoid->id(),
            EagerRole{gid, EagerStep::sigmoid, /*lazy_interior=*/true});
        if (fork != nullptr) {
          state->roles.emplace(
              fork->id(),
              EagerRole{gid, EagerStep::fork, /*lazy_interior=*/true});
          claimed.put_if_absent(fork->id(), 1);
        }
        if (second != nullptr) {
          state->roles.emplace(
              tail.id(),
              EagerRole{gid, EagerStep::gate_mul, /*lazy_interior=*/true});
          state->roles.emplace(
              second->id(), EagerRole{gid, EagerStep::output_mul});
          claimed.put_if_absent(second->id(), 1);
        } else {
          state->roles.emplace(
              tail.id(), EagerRole{tail.id(), EagerStep::output_mul});
        }
        claimed.put_if_absent(sigmoid->id(), 1);
        claimed.put_if_absent(tail.id(), 1);
      }
    }
  // Generic elementwise chains - the LAST planning pass, after every
  // dedicated fold has claimed its nodes. Chains reuse the SwiGLU
  // trio's role contract exactly: sigmoid opens a FusedChain at the
  // first member, gate_mul extends it, output_mul closes it and
  // dispatches into the tail's array; the group key is the tail id.
  // Interior members never materialize, so each must be tape-private:
  // exactly one consumer edge and no outside desc references (any
  // in-tape input an unclaimed member reads is materialized: a fold
  // that meant to skip it would have failed its own use-count privacy
  // check because this member's edge raises uses). A chain extends
  // only along sole-consumer edges to a chainable node of the same
  // shape, dtype and stream; try_add re-verifies every member at
  // dispatch and closes the chain cleanly on refusal, so a plan that
  // over-reaches degrades to shorter chains plus ordinary evals.
  // MLX_OMARCHY_EAGER_CHAIN=0 restores per-node dispatch for these.
  const char* elem_chain_env = omarchy::env_str("MLX_OMARCHY_EAGER_CHAIN");
  const bool elem_chain_off = elem_chain_env != nullptr &&
      elem_chain_env[0] == '0' && elem_chain_env[1] == '\0';
  static const bool elem_chain_trace =
      omarchy::env_str("MLX_OMARCHY_CHAIN_TRACE") != nullptr;
  if (!elem_chain_off &&
      device().compute().binding_limit() >= kMaxChainLeaves + 3) {
    auto chainable = [&](const array* n) -> bool {
      // roles.emplace is insert-or-ignore: a node that already carries a
      // roles entry (an adopted out-gate skip, or any earlier fold that
      // skipped the claimed mark) keeps it, and the elem plan would
      // print the member into a group whose eval-time role diverges.
      return n != nullptr && !claimed.count(n->id()) &&
          !state->role_members.count(n->id()) &&
          FusedChain::can_start(*n);
    };
    // Tape-private: desc refs are exactly the tape entry, the single
    // consumer edge, and sibling aliases of the same desc.
    auto chain_private = [](const array& n) -> bool {
      return n.desc_use_count() ==
          static_cast<long>(2 + n.siblings().size());
    };
    // Dead widening cast: an AsType whose only tape consumer is the
    // member being added can be folded away entirely - the chain binds
    // the pre-cast buffer as the leaf and the cast's eval is skipped.
    // The eval-side settle hook re-materializes it if the member is
    // refused. Only widenings whose source the uint-word leaf decode
    // covers qualify (leaf_dtype_code_for set).
    auto dead_cast_source = [&](const array& in,
                                const array& member) -> const array* {
      if (!in.has_primitive() ||
          typeid(in.primitive()) != typeid(AsType) ||
          in.inputs().size() != 1 || in.dtype() != float32 ||
          !leaf_dtype_code_for(in.inputs()[0].dtype()).has_value() ||
          claimed.count(in.id()) || state->role_members.count(in.id()) ||
          !chain_private(in)) {
        return nullptr;
      }
      // The pre-cast source must produce a real buffer: a chainable
      // source could be claimed later as an interior member (never
      // materialized), and an already role-marked source's residency
      // depends on that fold's contract. Both would leave the leaf
      // binding and the settle fallback reading a null buffer.
      const array& src = in.inputs()[0];
      if (FusedChain::can_start(src) ||
          state->role_members.count(src.id()) ||
          claimed.count(src.id())) {
        return nullptr;
      }
      const size_t* u = uses.find(in.id());
      if (u == nullptr || *u != 1) {
        return nullptr;
      }
      const array* const* c = consumer_of.find(in.id());
      if (c == nullptr || *c == nullptr || (*c)->id() != member.id()) {
        return nullptr;
      }
      return &in.inputs()[0];
    };
    // Marks are speculative during member collection: a chain that
    // never reaches two members must not leave a skipped AsType behind,
    // so commit applies them only once the group is created.
    std::vector<const array*> pending_dead_casts;
    auto mark_dead_cast = [&](const array& as_node) {
      pending_dead_casts.push_back(&as_node);
    };
    // The node's only tape consumer when it is a chainable node that
    // reads it on the same stream and produces the same shape and
    // dtype. uses==1 makes consumer_of that sole consumer.
    auto sole_consumer = [&](const array& n) -> const array* {
      const size_t* u = uses.find(n.id());
      if (u == nullptr || *u != 1) {
        return nullptr;
      }
      const array* const* c = consumer_of.find(n.id());
      if (c == nullptr || !chainable(*c)) {
        return nullptr;
      }
      const array& cons = **c;
      if (cons.primitive().stream() != n.primitive().stream() ||
          cons.shape() != n.shape()) {
        return nullptr;
      }
      if (cons.dtype() != n.dtype()) {
        // Narrowing tail edge: an f32 member's output narrowed to bf16 by
        // a sole-consumer AsType joins as the terminal member; the
        // FusedChainBF16 store rounds f32->bf16 with the same
        // round-to-nearest-even math the CastF32BF16 kernel uses.
        if (!(n.dtype() == float32 &&
              cons.dtype() == bfloat16 &&
              typeid(cons.primitive()) == typeid(AsType))) {
          return nullptr;
        }
      }
      for (const auto& in : cons.inputs()) {
        if (in.id() == n.id()) {
          return &cons;
        }
      }
      return nullptr;
    };
    // Eval pops tape.back(), so reverse iteration is eval order:
    // producers are visited before their consumers and a maximal run
    // is claimed before any of its members can seed a shorter chain.
    size_t n_chains = 0;
    size_t n_chain_members = 0;
    for (auto it = tape.rbegin(); it != tape.rend(); ++it) {
      const array* cur = &*it;
      if (!chainable(cur) || !chain_private(*cur)) {
        continue;
      }
      const array* members[kMaxChainInstrs];
      size_t n_members = 0;
      // count/last_dim mirror try_add's eval_shape: same-shape chains
      // resolve to the member shape.
      uint32_t plan_count = 0;
      uint32_t plan_last_dim = 0;
      if (!cur->shape().empty()) {
        int64_t nprod = 1;
        for (auto d : cur->shape()) {
          nprod *= d;
        }
        if (nprod <= static_cast<int64_t>(
                         std::numeric_limits<uint32_t>::max())) {
          plan_count = static_cast<uint32_t>(nprod);
          plan_last_dim = static_cast<uint32_t>(cur->shape().back());
        }
      }
      // Leaf accounting mirrors encode_leaf: a chain that would
      // outgrow kMaxChainLeaves only degrades mid-eval, so stop the
      // plan at the last member whose leaves still fit. The eval-time
      // try_add stays the authority for cached replays.
      std::uintptr_t leaf_ids[kMaxChainLeaves + 1];
      size_t leaf_offs[kMaxChainLeaves + 1];
      uint32_t leaf_modes[kMaxChainLeaves + 1];
      size_t n_plan_leaves = 0;
      auto leaf_fits = [&](const array& in) -> bool {
        // An unmaterialized leaf reports data_size 0: its mode cannot
        // be classified during planning, so account it as one slot by
        // id and let the eval-time try_add verify it for real.
        if (in.data_size() == 0) {
          for (size_t i = 0; i < n_plan_leaves; ++i) {
            if (leaf_ids[i] == in.id()) {
              return true;
            }
          }
          if (n_plan_leaves >= kMaxChainLeaves) {
            return false;
          }
          leaf_ids[n_plan_leaves] = in.id();
          leaf_offs[n_plan_leaves] = 0;
          leaf_modes[n_plan_leaves] = kLeafScalar;
          ++n_plan_leaves;
          return true;
        }
        const auto mode = leaf_mode_for(in, plan_count, plan_last_dim);
        if (!mode) {
          return false;
        }
        if (mode.value() == kLeafDirect) {
          if (!in.flags().row_contiguous) {
            return false;
          }
        } else if (mode.value() != kLeafScalar && !in.flags().contiguous) {
          return false;
        }
        const size_t item_offset = in.offset() / in.itemsize();
        if (item_offset >
            static_cast<size_t>(std::numeric_limits<uint32_t>::max()) / 2) {
          return false;
        }
        for (size_t i = 0; i < n_plan_leaves; ++i) {
          if (leaf_ids[i] == in.id() && leaf_offs[i] == item_offset &&
              leaf_modes[i] == mode.value()) {
            return true;
          }
        }
        if (n_plan_leaves >= kMaxChainLeaves) {
          return false;
        }
        uint32_t span;
        switch (mode.value()) {
          case kLeafDirect:
            span = plan_count;
            break;
          case kLeafModLast:
            span = plan_last_dim;
            break;
          case kLeafDivLast:
            span = plan_count / plan_last_dim;
            break;
          default:
            span = 1;
            break;
        }
        if (!compute_index_span_fits(item_offset, span)) {
          return false;
        }
        // The buffer bound is verified at eval; leaf buffers may not
        // be materialized during planning.
        leaf_ids[n_plan_leaves] = in.id();
        leaf_offs[n_plan_leaves] = item_offset;
        leaf_modes[n_plan_leaves] = mode.value();
        ++n_plan_leaves;
        return true;
      };
      bool seed_ok = plan_count != 0;
      for (const auto& in : cur->inputs()) {
        if (!seed_ok) {
          break;
        }
        if (const array* dsrc = dead_cast_source(in, *cur)) {
          if (leaf_fits(*dsrc)) {
            mark_dead_cast(in);
            continue;
          }
        }
        if (!leaf_fits(in)) {
          seed_ok = false;
          break;
        }
      }
      if (seed_ok) {
        members[n_members++] = cur;
        while (n_members < kMaxChainInstrs) {
          const array* next = sole_consumer(*cur);
          if (next == nullptr || !chain_private(*cur)) {
            break;
          }
          bool fits = true;
          for (const auto& in : next->inputs()) {
            if (in.id() == cur->id()) {
              continue;
            }
            if (const array* dsrc = dead_cast_source(in, *next)) {
              if (leaf_fits(*dsrc)) {
                mark_dead_cast(in);
                continue;
              }
            }
            if (!leaf_fits(in)) {
              fits = false;
              break;
            }
          }
          if (!fits) {
            break;
          }
          cur = next;
          members[n_members++] = cur;
          // A dtype-changing member (narrowing AsType) is terminal:
          // letting a further member continue across the cast boundary
          // would evaluate its inputs at f32 precision while the
          // interpreter reads the rounded bf16 materialization.
          if (cur->dtype() != members[0]->dtype()) {
            break;
          }
        }
      }
      if (n_members < 2) {
        pending_dead_casts.clear();
        continue;
      }
      for (const array* as_node : pending_dead_casts) {
        state->chain_dead_cast_nodes.push_back(*as_node);
        state->chain_dead_cast_sources.push_back(as_node->inputs()[0]);
        state->chain_dead_cast_prims.push_back(as_node->primitive_ptr());
        state->chain_dead_casts.put_if_absent(
            as_node->id(), state->chain_dead_cast_nodes.size() - 1);
        claimed.put_if_absent(as_node->id(), 1);
      }
      pending_dead_casts.clear();
      if (elem_chain_trace) {
        std::fprintf(stderr, "[elem-chain] grp:");
        for (size_t mi = 0; mi < n_members; ++mi) {
          const array* mm = members[mi];
          std::fprintf(
              stderr, " %s#%zu(in:",
              mm->has_primitive() ? mm->primitive().name() : "?",
              mm->id());
          for (const auto& in : mm->inputs()) {
            std::fprintf(stderr, "%zu,", in.id());
          }
          std::fprintf(stderr, ")");
        }
        std::fprintf(stderr, "\n");
      }
      const std::uintptr_t group = state->elem_chains.size();
      state->elem_chains.emplace_back(true, false);
      for (size_t mi = 0; mi < n_members; ++mi) {
        const EagerStep step = (mi == 0) ? EagerStep::elem_head
            : (mi + 1 == n_members) ? EagerStep::elem_tail
                                    : EagerStep::elem_mid;
        state->roles.emplace(members[mi]->id(), EagerRole{group, step});
        claimed.put_if_absent(members[mi]->id(), 1);
      }
      ++n_chains;
      n_chain_members += n_members;
    }
    if (elem_chain_trace && n_chains > 0) {
      std::fprintf(
          stderr,
          "[elem-chain] tape=%zu chains=%zu members=%zu\n",
          tape.size(),
          n_chains,
          n_chain_members);

    }
  }
  }
    if (use_cache) {
    if (auto tmpl = extract_fold_plan_template(*state, tape, key_id_map)) {
      fold_plan_cache_insert(plan_key, std::move(*tmpl));
    }
  }
  if (fold_timing) {
    print_fold_timing(tape.size(), plan_t0, *state, cache_status);
  }
}


EagerFusionScope::~EagerFusionScope() {
  static const bool fold_timing =
      omarchy::env_str("MLX_OMARCHY_FOLD_TIMING") != nullptr;
  if (fold_timing) {
    double* ph = eval_phase_slots();
    std::fprintf(
        stderr,
        "[fold-time] span us=%.0f | dispatch us=%.0f n=%zu | eval us=%.0f "
        "n=%.0f dispatch-blk us=%.0f bookkeeping us=%.0f commit us=%.0f "
        "finalize us=%.0f\n",
        std::chrono::duration<double, std::micro>(
            std::chrono::steady_clock::now() - t0_)
            .count(),
        eager_dispatch_us,
        eager_dispatch_calls,
        ph[0],
        ph[5],
        ph[1],
        ph[2],
        ph[3],
        ph[4]);
    for (int i = 0; i < 8; ++i) {
      ph[i] = 0.0;
    }
  }
  eager_dispatch_us = 0.0;
  eager_dispatch_calls = 0;
  if (eager_state != nullptr) {
    eager_state->reset();
    auto& pool = fusion_state_pool();
    if (pool.size() < 4) {
      pool.emplace_back(eager_state);
    } else {
      delete eager_state;
    }
  }
  eager_state = static_cast<EagerFusionState*>(previous_);
}

// Out-gate prologue fold (sigmoid*multiply recomputed per o_proj workgroup).
// Chip-keyed like the other decode-path defaults: every o_proj workgroup
// redoes the gate on G13 (G13G dropped ~1.7%, H147; G13C M1 Max gained
// +2.79% 5/5 at ctx=512 and +2.47% 3/3 at ctx=2048 on Qwen3.5-9B paired ABBA
// when disabled atop the 2x8w2 QMV path) and on G14C (M2 Max B1 paired ABBA
// across Qwen3.8-2B and Qwen3.8-9B gained +0.97% to +1.92% when disabled,
// 11/11 pair wins).
// G17C (Apple M5 Max) joined the exclusion by default after the
// FUSED_CHAIN on/off decode ABBA on Inkling-2-Mini-4bit ran 8% slower
// fused (21.72 vs 23.63 tok/s, G2 dispatch): the fold fired by exclusion
// on ~20 GDN out-gates per token while every beneficial admission
// (GDN coalesced, SDPA online-rope/outgate) was closed to the part.
// MLX_OMARCHY_OUTGATE_FOLD=0/1 forces either arm.
bool outgate_fold_default_for_device(const std::string& device_name) {
  bool g13 = device_name.find("G13") != std::string::npos;
  bool g14c = device_name.find("G14C") != std::string::npos;
  bool g17c = device_name.find("G17C") != std::string::npos;
  return !g13 && !g14c && !g17c;
}

bool outgate_fold_enabled() {
  const char* v = omarchy::env_str("MLX_OMARCHY_OUTGATE_FOLD");
  if (v != nullptr && *v != '\0') {
    return !(v[0] == '0' && v[1] == '\0');
  }
  return outgate_fold_default_for_device(device().capabilities().device_name);
}

bool qmm_residual_norm_enabled(
    const CapabilityReport& caps, int norm_cols, bool outgate) {
  // The plain and out-gate kernels use 16 and 8 32-lane slots respectively.
  const uint32_t threads = outgate ? 256u : 512u;
  if (!fused_chain_enabled() ||
      (caps.subgroup_size != 32u && !caps.subgroup_size_32_wide_admitted &&
       caps.subgroup_size_32_admitted_max_wg < threads) ||
      (caps.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) == 0 ||
      caps.max_compute_work_group_invocations < threads ||
      caps.max_compute_work_group_size[0] < threads) {
    return false;
  }
  // Width+device admission is the correctness domain, checked before the
  // env knob: MLX_OMARCHY_QMM_RESIDUAL_NORM=1 must not admit a width the
  // epilogue was never validated on — on G13G an env-forced 3072 fold
  // produced output that was not bit-exact vs the composed fallback
  // (wEM instrumented repro, 2026-12-06). env=0 still disables
  // everywhere; env=1 equals the allowlist, so probing a new width or
  // part means widening this block, not overriding it.
  bool admitted;
  // Width allowlist: {256, 2048, 4096} on every part that passed the
  // subgroup-32 probe above. 2560 stays a measured exception: G13C,
  // G14C, plus non-unified-memory devices. G13G re-measured under the
  // R2S8W2UpfrontFast QMM default: a 10-pair interleaved jwm1 ABBA
  // (Qwen3-4B-4bit, 48 tokens, MLX_OMARCHY_QMM_RESIDUAL_NORM =0 vs =1
  // on one wheel, identical greedy ids) scores the fold at +1.2%
  // median (24.62 vs 24.33 tok/s, 8/10 pairs), superseding the DEC-31
  // -1.3% exclusion that predated UpfrontFast. G18G: on M6 the fold
  // collapses 649 standalone FastRmsNormAppleBF16 dispatches per decode
  // token to 1; 5-pair ABBA (Qwen3-4B-4bit, 64 tokens) scores +3.56%
  // gen tok/s (35.59 vs 34.37, 5/5 pairs), 0.0 max logit diff over a
  // 24-step greedy decode once the epilogue picks the R2S8W2Vec mirror
  // (the fast S10/REG_V4 variants are not bit-exact vs the standalone)
  // and the mirror computes mean_square via flag-guarded fma to match
  // the standalone's contracted total/row_length + eps (bit 27).
  if (norm_cols == 2560) {
    admitted = caps.device_name.find("G13C") != std::string::npos ||
        caps.device_name.find("G13D") != std::string::npos ||
        caps.device_name.find("G13G") != std::string::npos ||
        caps.device_name.find("G14C") != std::string::npos ||
        caps.device_name.find("G16S") != std::string::npos ||
        caps.device_name.find("G18G") != std::string::npos ||
        !caps.unified_memory;
  } else if (norm_cols == 1024) {
    // 1024 is not an Apple-admitted width on G13C: the epilogue takes
    // the fast_norm.comp halving-tree path (flag bit 26), which keeps
    // the fold bit-identical to the composed fallback. Measured on
    // G13C only.
    admitted = caps.device_name.find("G13C") != std::string::npos;
  } else if (norm_cols == 3072) {
    // 3072 (Llama-3.2-3B hidden) is admitted where measured: G13C
    // first. NOTE: the 3072 epilogue is NOT bit-exact on G13G (wEM
    // instrumented repro, 2026-12-06) — root-cause before widening.
    admitted = caps.device_name.find("G13C") != std::string::npos;
  } else if (norm_cols == 2304) {
    // 2304 (Inkling-2-Mini hidden) is admitted on G17C only, ahead of
    // the w7C bit-exactness + ABBA pass (G2 dispatch). The width is in
    // the correctness domain: do not widen without the instrumented
    // bit-exact check on the admitting part.
    admitted = caps.device_name.find("G17C") != std::string::npos;
  } else {
    admitted = norm_cols == 256 || norm_cols == 2048 || norm_cols == 4096;
  }
  const char* env = omarchy::env_str("MLX_OMARCHY_QMM_RESIDUAL_NORM");
  if (env != nullptr && env[0] != '\0') {
    return admitted && std::strcmp(env, "0") != 0;
  }
  return admitted;
}

bool fused_route_enabled(const char* variable, const std::string& device_name) {
  if (!fused_chain_enabled()) {
    return false;
  }
  if (omarchy::env_str(variable) != nullptr) {
    return env_flag(variable);
  }
  if (std::strcmp(variable, "MLX_OMARCHY_FUSED_GEMV") == 0) {
    return !fused_gemv_off_default_part(device_name);
  }
  return true;
}

bool fused_gemv_enabled(const Device& device) {
  return fused_route_enabled(
      "MLX_OMARCHY_FUSED_GEMV", device.capabilities().device_name);
}

// Balanced multi-member GEMV groups (3-member QKV + balanced 2-member pairs)
// on the epilogue-only route. MLX_OMARCHY_GEMV_BALANCED_QKV=1 enables on any
// part (including alongside MLX_OMARCHY_FUSED_GEMV=0 +
// MLX_OMARCHY_QMM_EPILOGUE_GEMV=1); =0 disables everywhere; unset follows
// gemv_balanced_qkv_part (G14C) and respects explicit MLX_OMARCHY_FUSED_GEMV=0.
bool gemv_balanced_qkv_route_enabled(const std::string& device_name) {
  if (!fused_chain_enabled()) {
    return false;
  }
  const char* bq_env = omarchy::env_str("MLX_OMARCHY_GEMV_BALANCED_QKV");
  const bool bq_set = bq_env != nullptr && bq_env[0] != '\0';
  if (bq_set && std::strcmp(bq_env, "0") == 0) {
    return false;
  }
  const char* fg_env = omarchy::env_str("MLX_OMARCHY_FUSED_GEMV");
  const bool explicit_gemv_off =
      fg_env != nullptr && fg_env[0] != '\0' &&
      !env_flag("MLX_OMARCHY_FUSED_GEMV");
  if (explicit_gemv_off && !bq_set) {
    return false;
  }
  const char* ep_env = omarchy::env_str("MLX_OMARCHY_QMM_EPILOGUE_GEMV");
  const bool epilogue_route = (ep_env != nullptr && ep_env[0] != '\0')
      ? (std::strcmp(ep_env, "0") != 0)
      : gemv_epilogue_only_part(device_name);
  if (!epilogue_route) {
    return false;
  }
  return bq_set ? true : gemv_balanced_qkv_part(device_name);
}

// MLX_OMARCHY_FUSED_GEMV_SWIGLU=0 keeps the SwiGLU store epilogue off
// (explicit MLX_OMARCHY_FUSED_GEMV=0 without MLX_OMARCHY_GEMV_BALANCED_QKV=1
// and MLX_OMARCHY_FUSED_CHAIN=0 also cover it); on by default whenever
// fused_gemv_enabled is on OR gemv_balanced_qkv_route_enabled is on.
bool fused_gemv_swiglu_route_enabled(const std::string& device_name) {
  if (!fused_chain_enabled()) {
    return false;
  }
  const bool route_active =
      fused_route_enabled("MLX_OMARCHY_FUSED_GEMV", device_name) ||
      gemv_balanced_qkv_route_enabled(device_name);
  if (!route_active) {
    return false;
  }
  const char* sw_env = omarchy::env_str("MLX_OMARCHY_FUSED_GEMV_SWIGLU");
  return sw_env == nullptr || sw_env[0] == '\0' ||
      env_flag("MLX_OMARCHY_FUSED_GEMV_SWIGLU");
}

bool fused_gemv_swiglu_enabled(const Device& device) {
  return fused_gemv_swiglu_route_enabled(device.capabilities().device_name);
}

// MLX_OMARCHY_QMM_VEC_TOKEN_MULTI=1 opts the grouped GEMV planner into
// rows 2..16 (the token column; OFF by default on AGX pending the
// data-dependent divergence bisect).
bool gemv_token_multi_enabled(const Device& device) {
  const char* env = omarchy::env_str("MLX_OMARCHY_QMM_VEC_TOKEN_MULTI");
  return fused_gemv_enabled(device) && env != nullptr && env[0] != '\0' &&
      std::strcmp(env, "0") != 0;
}

bool fused_trio_enabled(const Device& device) {
  return fused_route_enabled(
      "MLX_OMARCHY_FUSED_TRIO", device.capabilities().device_name);
}

bool kv_direct_enabled() {
  return fused_chain_enabled() &&
      (omarchy::env_str("MLX_OMARCHY_KV_DIRECT") == nullptr ||
       env_flag("MLX_OMARCHY_KV_DIRECT"));
}

bool rope_epi_enabled() {
  return fused_chain_enabled() &&
      omarchy::env_str("MLX_OMARCHY_ROPE_EPI") != nullptr &&
      env_flag("MLX_OMARCHY_ROPE_EPI");
}

bool rope_norm_fold_enabled() {
  return fused_chain_enabled() &&
      (omarchy::env_str("MLX_OMARCHY_ROPE_NORM_FOLD") == nullptr ||
       env_flag("MLX_OMARCHY_ROPE_NORM_FOLD"));
}

bool gdn_inproj_ba_fold_enabled() {
  // Measured negative on M2 Max G14C (DEC-03 ABBA, 2B, 2026-11): bit-exact
  // ids and ~55 fewer dispatches/token, but -2.65% tok/s at ctx512 and
  // -1.72% at ctx2048 -- the in-kernel a/b GEMVs on sg12/sg13 serialize
  // against the wide GDN work where separate 1-WG QMVs overlapped. Stays
  // opt-in until a subgroup assignment recovers it.
  return fused_chain_enabled() &&
      omarchy::env_str("MLX_OMARCHY_GDN_INPROJ_BA_FOLD") != nullptr &&
      env_flag("MLX_OMARCHY_GDN_INPROJ_BA_FOLD");
}

GdnInProjBaPlan* find_gdn_inproj_ba_fold(const array& gdn_out) {
  if (!eager_state) {
    return nullptr;
  }
  auto it = eager_state->gdn_ba_roles.find(gdn_out.id());
  if (it == nullptr) {
    return nullptr;
  }
  auto& fold = eager_state->gdn_ba_folds[*it];
  if (fold.state != GdnInProjBaFold::State::pending) {
    return nullptr;
  }
  return &fold.plan;
}

void commit_gdn_inproj_ba_fold(const array& gdn_out) {
  if (!eager_state) {
    return;
  }
  auto it = eager_state->gdn_ba_roles.find(gdn_out.id());
  if (it == nullptr) {
    return;
  }
  eager_state->gdn_ba_folds[*it].state = GdnInProjBaFold::State::done;
}

void replay_gdn_inproj_ba_fold(const array& gdn_out, const Stream& stream) {
  if (!eager_state) {
    return;
  }
  auto it = eager_state->gdn_ba_roles.find(gdn_out.id());
  if (it == nullptr) {
    return;
  }
  auto& fold = eager_state->gdn_ba_folds[*it];
  if (fold.state != GdnInProjBaFold::State::pending) {
    return;
  }
  fold.state = GdnInProjBaFold::State::failed;
  auto& encoder = get_command_encoder(stream);
  for (const auto& input : fold.a_inputs) {
    encoder.add_temporary(input);
  }
  std::vector<array> a_outs{fold.a_node};
  fold.a_prim->eval_gpu(fold.a_inputs, a_outs);
  for (const auto& input : fold.b_inputs) {
    encoder.add_temporary(input);
  }
  std::vector<array> b_outs{fold.b_node};
  fold.b_prim->eval_gpu(fold.b_inputs, b_outs);
}

bool rope_norm_pair_enabled(
    const std::string& device_name,
    int seq_len) {
  if (!fused_chain_enabled()) {
    return false;
  }
  const char* env = omarchy::env_str("MLX_OMARCHY_ROPE_NORM_PAIR");
  if (env != nullptr && env[0] != '\0') {
    return std::strcmp(env, "0") != 0;
  }
  return (seq_len >= 16 &&
          rope_norm_pair_sg128_default_part(device_name)) ||
      (seq_len == 1 && rope_norm_pair_decode_default_part(device_name));
}

// The paired 128-half-workgroup RMSNorm dispatch defaults on where its
// paired ABBA landed (norm_pair128_default_part); =1 enables on any
// part, =0 disables everywhere. Bit-identical to the two solo
// dispatches, so a screen only re-times it.
bool norm_norm_pair_enabled(const std::string& device_name) {
  if (!fused_chain_enabled()) {
    return false;
  }
  const char* env = omarchy::env_str("MLX_OMARCHY_NORM_PAIR128");
  if (env != nullptr && env[0] != '\0') {
    return std::strcmp(env, "0") != 0;
  }
  return norm_pair128_default_part(device_name);
}

// One-dispatch decode SDPA opt-in (omarchy-mlx#985): when set non-"0" the
// SDPA folds defer so ScaledDotProductAttention::eval_gpu can check its
// onedisp gate. "0" or unset keeps them.
static bool sdpa_onedisp_requested() {
  const char* v = omarchy::env_str("MLX_OMARCHY_SDPA_ONEDISP");
  return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
}

bool sdpa_online_rope_enabled(
    const CapabilityReport& caps,
    uint32_t k_len,
    int head_dim,
    bool has_outgate) {
  if (!fused_chain_enabled() || (head_dim != 128 && head_dim != 256)) {
    return false;
  }
  // An explicit one-dispatch request defers: this fold claims the node
  // before ScaledDotProductAttention::eval_gpu can check its onedisp gate
  // (omarchy-mlx#985).
  if (sdpa_onedisp_requested()) {
    return false;
  }
  const uint32_t min_shared = head_dim == 256 ? 17152u : 16896u;
  constexpr VkSubgroupFeatureFlags kOnlineRopeSubgroupFeatures =
      VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
      VK_SUBGROUP_FEATURE_SHUFFLE_BIT |
      VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT;
  const bool device_ok =
      (caps.subgroup_size == 32u ||
       caps.subgroup_size_32_admitted_max_wg >= 1024u) &&
      caps.max_compute_work_group_invocations >= 1024u &&
      caps.max_compute_work_group_size[0] >= 1024u &&
      caps.max_compute_shared_memory_size >= min_shared &&
      (caps.subgroup_operations & kOnlineRopeSubgroupFeatures) ==
          kOnlineRopeSubgroupFeatures;
  const char* env = omarchy::env_str("MLX_OMARCHY_SDPA_ONLINE_ROPE");
  if (env != nullptr && env[0] != '\0') {
    return std::strcmp(env, "0") != 0 && device_ok;
  }
  const char* online_env = omarchy::env_str("MLX_OMARCHY_SDPA_ONLINE");
  if (online_env != nullptr && std::strcmp(online_env, "0") == 0) {
    return false;
  }
  if (online_env == nullptr || online_env[0] == '\0') {
    // Same deference as the online_wanted gate in
    // ScaledDotProductAttention::eval_gpu: this fold dispatches ahead of
    // that gate, so without it a split arm still runs the fused kernel.
    // decode_path_override's contract governs the deference too: only
    // an enabled value requests a split-K arm. "0" disables the
    // override - it must not veto the online default (issue 1017:
    // an arm that wrote =0 instead of unsetting ran the legacy route).
    auto split_set = [](const char* name) {
      const char* v = omarchy::env_str(name);
      return v != nullptr && v[0] != '\0' &&
          !(v[0] == '0' && v[1] == '\0');
    };
    if (split_set("MLX_OMARCHY_SDPA_DECODE_SPLIT") ||
        split_set("MLX_OMARCHY_SDPA_SPLIT_PV") ||
        split_set("MLX_OMARCHY_SDPA_SPLIT_BK64") ||
        split_set("MLX_OMARCHY_SDPA_SPLIT_MERGE") ||
        split_set("MLX_OMARCHY_SDPA_SPLIT_P1KV")) {
      return false;
    }
  }
  if (!device_ok) {
    return false;
  }
  return sdpa_online_rope_default(caps.device_name, k_len, head_dim, has_outgate);
}

bool sdpa_split_qrope_enabled(
    const CapabilityReport& caps,
    uint32_t k_len,
    int head_dim) {
  if (!fused_chain_enabled() || head_dim != 128) {
    return false;
  }
  if (sdpa_onedisp_requested()) {
    return false;
  }
  const char* env = omarchy::env_str("MLX_OMARCHY_SDPA_SPLIT_QROPE");
  if (env != nullptr && env[0] != '\0') {
    return std::strcmp(env, "0") != 0;
  }
  return omarchy::sdpa_split_qrope_default(caps.device_name, k_len);
}

static bool resolve_sdpa_rope_head_stride(
    const array& raw,
    const std::optional<array>& view,
    const std::shared_ptr<Primitive>& view_prim,
    int expected_batch,
    int expected_heads,
    int expected_head_dim,
    uint32_t& head_stride_out,
    uint32_t& batch_stride_out) {
  if (raw.data_shared_ptr() == nullptr || raw.dtype() != bfloat16 ||
      raw.offset() % raw.itemsize() != 0) {
    return false;
  }
  auto contiguous_strides = [](const Shape& shape) {
    Strides strides(shape.size(), 0);
    strides.back() = 1;
    for (int ax = static_cast<int>(shape.size()) - 2; ax >= 0; --ax) {
      strides[ax] = strides[ax + 1] * shape[ax + 1];
    }
    return strides;
  };
  Strides strides;
  Shape shape;
  if (view.has_value()) {
    if (view->offset() % view->itemsize() != 0 ||
        view->shape(-1) != raw.shape(-1)) {
      return false;
    }
    shape = view->shape();
    if (view_prim && typeid(*view_prim) == typeid(Transpose)) {
      const auto& axes = static_cast<const Transpose&>(*view_prim).state();
      if (axes.size() != static_cast<size_t>(view->ndim()) ||
          raw.ndim() != static_cast<int>(axes.size()) ||
          raw.strides().back() != 1 ||
          axes.back() != static_cast<int>(axes.size()) - 1) {
        return false;
      }
      const Strides& parent = raw.strides();
      strides = Strides(axes.size(), 0);
      for (size_t ax = 0; ax < axes.size(); ++ax) {
        if (axes[ax] < 0 || static_cast<size_t>(axes[ax]) >= parent.size()) {
          return false;
        }
        strides[ax] = parent[axes[ax]];
      }
    } else {
      if (!raw.flags().row_contiguous) {
        return false;
      }
      strides = contiguous_strides(view->shape());
    }
  } else {
    shape = raw.shape();
    strides = raw.strides();
  }
  if (shape.size() != 4 || shape[0] != expected_batch ||
      shape[1] != expected_heads || shape[2] != 1 ||
      shape[3] != expected_head_dim || strides[3] != 1 ||
      strides[0] < 0 || strides[1] < 0 ||
      strides[0] > UINT32_MAX || strides[1] > UINT32_MAX) {
    return false;
  }
  head_stride_out = static_cast<uint32_t>(strides[1]);
  // Composed batch stride in raw-buffer elements: the folded-norm view
  // can permute axes, so raw.strides()[0] need not be the batch stride.
  batch_stride_out = static_cast<uint32_t>(strides[0]);
  return true;
}

static void replay_sdpa_rope_side(
    array& rope_node,
    const std::shared_ptr<Primitive>& rope_prim,
    const std::vector<array>& rope_inputs,
    int norm_fold_idx,
    const Stream& stream) {
  if (rope_node.data_shared_ptr() != nullptr) {
    return;
  }
  auto& encoder = get_command_encoder(stream);
  if (norm_fold_idx >= 0 && eager_state != nullptr) {
    auto& fold = eager_state->rope_norms[norm_fold_idx];
    if (fold.state != RopeNormFold::State::done) {
      fold.state = RopeNormFold::State::failed;
      encoder.add_temporary(fold.x);
      encoder.add_temporary(fold.w);
      std::vector<array> norm_in{fold.x, fold.w};
      std::vector<array> norm_out{fold.norm};
      fold.norm_prim->eval_gpu(norm_in, norm_out);
      if (fold.view.has_value()) {
        encoder.add_temporary(fold.norm);
        std::vector<array> view_in{fold.norm};
        std::vector<array> view_out{*fold.view};
        fold.view_prim->eval_gpu(view_in, view_out);
      }
    }
  }
  for (const auto& in : rope_inputs) {
    encoder.add_temporary(in);
  }
  std::vector<array> outs{rope_node};
  rope_prim->eval_gpu(rope_inputs, outs);
}

const SdpaOnlineRopeCtx* find_sdpa_online_rope(
    const array& out,
    const Stream& stream) {
  if (!eager_state) {
    return nullptr;
  }
  auto it = eager_state->sdpa_online_rope_roles.find(out.id());
  if (it == eager_state->sdpa_online_rope_roles.end()) {
    return nullptr;
  }
  auto& plan = eager_state->sdpa_online_rope_plans[it->second];
  if (plan.state != SdpaOnlineRopePlan::State::k_bound) {
    return nullptr;
  }
  auto& pair = eager_state->slice_update_pairs[plan.pair_index];
  uint32_t q_hs = 0;
  uint32_t k_hs = 0;
  uint32_t q_bs = 0;
  uint32_t k_bs = 0;
  const bool weights_ok = !plan.has_norm ||
      (plan.q_weight.has_value() && plan.k_weight.has_value() &&
       plan.q_weight->data_shared_ptr() != nullptr &&
       plan.k_weight->data_shared_ptr() != nullptr &&
       plan.q_weight->flags().row_contiguous &&
       plan.k_weight->flags().row_contiguous &&
       plan.q_weight->data_size() == plan.q_weight->size() &&
       plan.k_weight->data_size() == plan.k_weight->size() &&
       plan.q_weight->offset() % plan.q_weight->itemsize() == 0 &&
       plan.k_weight->offset() % plan.k_weight->itemsize() == 0);
  const bool off_ok = plan.offset.data_shared_ptr() != nullptr &&
      plan.offset.offset() % plan.offset.itemsize() == 0;
  const int expected_hd = plan.sdpa.shape(3);
  if (!pair.windows[0].has_value() ||
      pair.windows[0]->node.data_shared_ptr() == nullptr || !weights_ok ||
      !off_ok ||
      !resolve_sdpa_rope_head_stride(
          plan.q_raw,
          plan.q_view,
          plan.q_view_prim,
          plan.sdpa.shape(0),
          plan.sdpa.shape(1),
          expected_hd,
          q_hs,
          q_bs) ||
      !resolve_sdpa_rope_head_stride(
          plan.k_raw,
          plan.k_view,
          plan.k_view_prim,
          plan.sdpa.shape(0),
          plan.k_rope.shape(1),
          expected_hd,
          k_hs,
          k_bs)) {
    abort_sdpa_online_rope(out, stream);
    return nullptr;
  }
  plan.ctx = SdpaOnlineRopeCtx{
      &plan.q_raw,
      &plan.k_raw,
      &plan.offset,
      plan.has_norm ? &*plan.q_weight : nullptr,
      plan.has_norm ? &*plan.k_weight : nullptr,
      &*pair.windows[0],
      q_hs,
      k_hs,
      q_bs,
      k_bs,
      plan.has_norm,
      plan.eps,
      plan.base,
      plan.scale,
      plan.dims};
  return &plan.ctx;
}

const SdpaOnlineRopeCtx* find_sdpa_split_qrope(
    const array& out,
    const Stream& stream) {
  if (!eager_state) {
    return nullptr;
  }
  auto it = eager_state->sdpa_online_rope_roles.find(out.id());
  if (it == eager_state->sdpa_online_rope_roles.end()) {
    return nullptr;
  }
  auto& plan = eager_state->sdpa_online_rope_plans[it->second];
  if (!plan.q_fold_only ||
      plan.state != SdpaOnlineRopePlan::State::pending || !plan.q_skipped ||
      !plan.has_norm) {
    return nullptr;
  }
  const bool weight_ok = plan.q_weight.has_value() &&
      plan.q_weight->data_shared_ptr() != nullptr &&
      plan.q_weight->flags().row_contiguous &&
      plan.q_weight->data_size() == plan.q_weight->size() &&
      plan.q_weight->offset() % plan.q_weight->itemsize() == 0;
  const bool off_ok = plan.offset.data_shared_ptr() != nullptr &&
      plan.offset.offset() % plan.offset.itemsize() == 0;
  uint32_t q_hs = 0;
  uint32_t q_bs = 0;
  if (!weight_ok || !off_ok || plan.q_raw.data_shared_ptr() == nullptr ||
      plan.q_raw.ndim() != 4 || plan.q_raw.strides()[3] != 1 ||
      !resolve_sdpa_rope_head_stride(
          plan.q_raw,
          plan.q_view,
          plan.q_view_prim,
          plan.sdpa.shape(0),
          plan.sdpa.shape(1),
          plan.sdpa.shape(3),
          q_hs,
          q_bs)) {
    abort_sdpa_online_rope(out, stream);
    return nullptr;
  }
  plan.ctx = SdpaOnlineRopeCtx{
      &plan.q_raw,
      nullptr,
      &plan.offset,
      plan.q_weight.has_value() ? &*plan.q_weight : nullptr,
      nullptr,
      nullptr,
      q_hs,
      0,
      q_bs,
      0,
      plan.has_norm,
      plan.eps,
      plan.base,
      plan.scale,
      plan.dims};
  return &plan.ctx;
}

void commit_sdpa_online_rope(const array& out) {
  if (!eager_state) {
    return;
  }
  auto it = eager_state->sdpa_online_rope_roles.find(out.id());
  if (it == eager_state->sdpa_online_rope_roles.end()) {
    return;
  }
  auto& plan = eager_state->sdpa_online_rope_plans[it->second];
  plan.state = SdpaOnlineRopePlan::State::done;
  if (plan.q_norm_fold >= 0) {
    eager_state->rope_norms[plan.q_norm_fold].state = RopeNormFold::State::done;
  }
  if (plan.k_norm_fold >= 0) {
    eager_state->rope_norms[plan.k_norm_fold].state = RopeNormFold::State::done;
  }
  if (omarchy::env_str("MLX_OMARCHY_SDPA_ROPE_TRACE") != nullptr) {
    static int commit_trace = 0;
    if (commit_trace < 4) {
      ++commit_trace;
      std::fprintf(stderr, "[sdpa-rope] committed=%d\n", commit_trace);
    }
  }
}

void abort_sdpa_online_rope(const array& out, const Stream& stream) {
  if (!eager_state) {
    return;
  }
  auto it = eager_state->sdpa_online_rope_roles.find(out.id());
  if (it == eager_state->sdpa_online_rope_roles.end()) {
    return;
  }
  auto& plan = eager_state->sdpa_online_rope_plans[it->second];
  if (plan.state == SdpaOnlineRopePlan::State::done ||
      plan.state == SdpaOnlineRopePlan::State::failed) {
    return;
  }
  if (omarchy::env_str("MLX_OMARCHY_SDPA_ROPE_TRACE") != nullptr) {
    static int abort_trace = 0;
    if (abort_trace < 4) {
      ++abort_trace;
      std::fprintf(stderr, "[sdpa-rope] aborted=%d\n", abort_trace);
    }
  }
  plan.state = SdpaOnlineRopePlan::State::failed;
  // k_su already bound window.node to k_cache storage: temporarily re-arm
  // pair.state = pending so k_rope's replay writes straight into window.node.
  // q-only split plans carry no KV pair.
  bool rearmed = false;
  if (!plan.q_fold_only) {
    auto& pair = eager_state->slice_update_pairs[plan.pair_index];
    if (pair.direct && pair.windows[0].has_value() &&
        pair.windows[0]->node.data_shared_ptr() != nullptr) {
      pair.state = SliceUpdatePair::State::pending;
      rearmed = true;
    }
  }
  if (plan.q_skipped) {
    replay_sdpa_rope_side(
        plan.q_rope, plan.q_rope_prim, plan.q_rope_inputs, plan.q_norm_fold, stream);
  }
  if (plan.k_skipped) {
    replay_sdpa_rope_side(
        plan.k_rope, plan.k_rope_prim, plan.k_rope_inputs, plan.k_norm_fold, stream);
  }
  if (rearmed) {
    eager_state->slice_update_pairs[plan.pair_index].state =
        SliceUpdatePair::State::done;
  }
}

KvDirectWindow* find_rope_kv_redirect(const array& out) {
  if (!eager_state) {
    return nullptr;
  }
  auto it = eager_state->rope_redirect_roles.find(out.id());
  if (it == nullptr) {
    return nullptr;
  }
  auto& pair = eager_state->slice_update_pairs[*it];
  // A keys-only pair (windows[1] empty) has no values producer to wait
  // on: the abort path re-arms it to pending so a replayed k_rope writes
  // straight into the bound keys window.
  if (!pair.direct || pair.state != SliceUpdatePair::State::pending ||
      (pair.windows[1].has_value() && !pair.values_committed)) {
    return nullptr;
  }
  return &pair.windows[0].value();
}

void commit_rope_kv_redirect(const array& out) {
  if (!eager_state) {
    return;
  }
  auto it = eager_state->rope_redirect_roles.find(out.id());
  if (it == nullptr) {
    return;
  }
  auto& pair = eager_state->slice_update_pairs[*it];
  if (pair.direct && pair.state == SliceUpdatePair::State::pending) {
    pair.state = SliceUpdatePair::State::done;
  }
}

void abort_kv_direct() {
  if (!eager_state) {
    return;
  }
  for (auto& pair : eager_state->slice_update_pairs) {
    if (pair.direct && pair.state == SliceUpdatePair::State::pending) {
      pair.state = SliceUpdatePair::State::failed;
    }
  }
}

void commit_values_kv_write(const array& sum_node) {
  if (!eager_state) {
    return;
  }
  for (auto& pair : eager_state->slice_update_pairs) {
    if (pair.direct && pair.windows[1].has_value() &&
        pair.windows[1]->node.id() == sum_node.id()) {
      pair.values_committed = true;
      return;
    }
  }
}

std::array<std::optional<KvDirectWindow>, 2>* claim_qkvr_kv_windows(
    const array& k_out,
    uint32_t align,
    const Stream& stream) {
  if (!eager_state) {
    return nullptr;
  }
  const size_t* index = eager_state->qkvr_redirect_roles.find(k_out.id());
  if (index == nullptr) {
    return nullptr;
  }
  auto& pair = eager_state->slice_update_pairs[*index];
  if (pair.qkvr_keys < 0) {
    return nullptr;
  }
  auto unplan = [&pair]() {
    pair.direct = false;
    pair.qkvr_keys = -1;
    pair.state = SliceUpdatePair::State::pending;
    pair.windows = {};
    return nullptr;
  };
  if (!pair.direct || pair.state != SliceUpdatePair::State::pending) {
    return unplan();
  }
  for (int i = 0; i < 2; ++i) {
    const array& member =
        pair.nodes[i == 0 ? pair.qkvr_keys : 1 - pair.qkvr_keys];
    const array& base = member.inputs()[0];
    const array& upd = member.inputs()[1];
    auto geometry = direct_window_geometry(member);
    if (!geometry || member.data_shared_ptr() != nullptr ||
        base.data_shared_ptr() == nullptr || !input_ready(base, stream) ||
        upd.ndim() != 4 || upd.shape(0) != 1 || upd.shape(1) <= 0 ||
        upd.shape(2) <= 0 || upd.shape(3) <= 0) {
      return unplan();
    }
    // Multi-token writes step t * Dq inside each head's cache row, so the
    // time axis must be contiguous (stride == Dq) and non-overlapping across
    // heads.
    if (upd.shape(2) > 1 &&
        geometry->strides[2] != static_cast<uint32_t>(upd.shape(3))) {
      return unplan();
    }
    if (upd.shape(1) > 1 &&
        static_cast<uint64_t>(geometry->strides[1]) <
            static_cast<uint64_t>(upd.shape(2)) *
                static_cast<uint64_t>(upd.shape(3))) {
      return unplan();
    }
    // Ask donation before the window copies the base handle.
    const bool in_place = kv_window_in_place(member);
    const uint64_t offset =
        (in_place ? base.offset() / base.itemsize() : 0) + geometry->offset;
    const uint64_t span =
        static_cast<uint64_t>(upd.shape(1) - 1) * geometry->strides[1] +
        static_cast<uint64_t>(upd.shape(2) - 1) * geometry->strides[2] +
        static_cast<uint64_t>(upd.shape(3));
    if (offset % align != 0 || geometry->strides[1] % align != 0 ||
        !compute_index_span_fits(offset, span)) {
      return unplan();
    }
    pair.windows[i] = KvDirectWindow{
        member,
        base,
        geometry->offset,
        {geometry->strides[0],
         geometry->strides[1],
         geometry->strides[2],
         geometry->strides[3]},
        geometry->ndim,
        /*row_gap=*/0,
        /*head_dim=*/0,
        in_place};
  }
  bind_kv_window_storage(*pair.windows[0], stream);
  bind_kv_window_storage(*pair.windows[1], stream);
  return &pair.windows;
}

void commit_qkvr_kv_windows(const array& k_out) {
  if (!eager_state) {
    return;
  }
  if (const size_t* index = eager_state->qkvr_redirect_roles.find(k_out.id())) {
    eager_state->slice_update_pairs[*index].state =
        SliceUpdatePair::State::done;
  }
}

const array* find_sdpa_transpose_out(const array& out) {
  if (!eager_state) {
    return nullptr;
  }
  auto it = eager_state->sdpa_transpose_plans.find(out.id());
  if (it == eager_state->sdpa_transpose_plans.end()) {
    return nullptr;
  }
  auto& fold = eager_state->sdpa_transpose_folds[it->second];
  return fold.fired ? nullptr : &fold.reshape;
}

void commit_sdpa_transpose_out(const array& out) {
  if (!eager_state) {
    return;
  }
  auto it = eager_state->sdpa_transpose_plans.find(out.id());
  if (it != eager_state->sdpa_transpose_plans.end()) {
    auto& fold = eager_state->sdpa_transpose_folds[it->second];
    fold.fired = true;
    // Release the planner's handles immediately once SDPA has allocated and
    // written reshape's buffer; otherwise every folded layer's (1, S, H*D)
    // buffer stays pinned until ~EagerFusionScope() (+1.15 GB at 4k prefill).
    fold.reshape = array(0.0f);
    fold.chain.clear();
  }
}

bool sdpa_outgate_enabled(const CapabilityReport& caps) {
  // An explicit one-dispatch request defers: the planned outgate epilogue
  // would never fire inside the onedisp dispatch (omarchy-mlx#985).
  if (sdpa_onedisp_requested()) {
    return false;
  }
  const char* v = omarchy::env_str("MLX_OMARCHY_SDPA_OUTGATE");
  if (v != nullptr && *v != '\0') {
    return !(v[0] == '0' && v[1] == '\0');
  }
  return sdpa_outgate_default(caps.device_name);
}

bool sdpa_outgate_route_enabled(const CapabilityReport& caps, int head_dim) {
  if (!sdpa_outgate_enabled(caps)) {
    return false;
  }
  // An explicit request keeps the device-wide reach (it is how a new
  // part gets measured); the per-part head_dim bound applies to the
  // default only.
  const char* v = omarchy::env_str("MLX_OMARCHY_SDPA_OUTGATE");
  if (v != nullptr && *v != '\0') {
    return true;
  }
  return sdpa_outgate_head_dim_ok(caps.device_name, head_dim);
}

bool inkling_mg_batch_enabled(const CapabilityReport& caps) {
  const char* v = omarchy::env_str("MLX_OMARCHY_INKLING_MG_BATCH");
  if (v != nullptr && *v != '\0') {
    return !(v[0] == '0' && v[1] == '\0');
  }
  // Default to measured-fast parts only (same policy as the pair/token
  // kernels it replaces): on Intel Arc BMG G21 the x3 fold is a bitwise-
  // identical ~3% decode REGRESSION vs solo vec4/R2 paths (Inkling-2-
  // Mini-4bit n=64 ABBA: 45.5 vs 47.0 tok/s). Re-admit a part by
  // measurement; the env pin still overrides everywhere.
  return inkling_mg_predown_fast_part(caps.device_name);
}

bool sdpa_transpose_enabled(const CapabilityReport& caps) {
  // An explicit one-dispatch request defers: the onedisp dispatch writes
  // the head-major layout, so the transposed-store plan must not bind
  // (omarchy-mlx#985).
  if (sdpa_onedisp_requested()) {
    return false;
  }
  const char* v = omarchy::env_str("MLX_OMARCHY_SDPA_TRANSPOSE");
  if (v != nullptr && *v != '\0') {
    return !(v[0] == '0' && v[1] == '\0');
  }
  return sdpa_transpose_default(caps.device_name);
}

const SdpaOutgatePlan* find_sdpa_outgate(const array& out) {
  if (!eager_state) {
    return nullptr;
  }
  auto it = eager_state->sdpa_outgate_plans.find(out.id());
  if (it == eager_state->sdpa_outgate_plans.end()) {
    return nullptr;
  }
  auto& fold = eager_state->sdpa_outgate_folds[it->second];
  return fold.fired ? nullptr : &fold.plan;
}

void commit_sdpa_outgate(const array& out) {
  if (!eager_state) {
    return;
  }
  auto it = eager_state->sdpa_outgate_plans.find(out.id());
  if (it != eager_state->sdpa_outgate_plans.end()) {
    eager_state->sdpa_outgate_folds[it->second].fired = true;
  }
}

void bind_kv_window_storage(KvDirectWindow& window, const Stream& stream) {
  if (window.node.data_shared_ptr() != nullptr) {
    auto& encoder = get_command_encoder(stream);
    encoder.add_temporary(window.node);
    encoder.add_temporary(window.base);
    return;
  }
  if (window.in_place) {
    window.node.copy_shared_buffer(
        window.base,
        window.base.strides(),
        window.base.flags(),
        window.base.data_size());
  } else {
    window.node.set_data(mlx::core::allocator::malloc(window.node.nbytes()));
    copy_gpu(
        window.base,
        window.node,
        window.base.flags().contiguous ? CopyType::Vector : CopyType::General,
        stream);
  }
  auto& encoder = get_command_encoder(stream);
  encoder.add_temporary(window.node);
  encoder.add_temporary(window.base);
}

// Runs the fused FastRopeNorm eval on the tape rope node itself, so a
// claimed KV-direct window still binds inside eval_gpu. The norm's
// inputs carry the pre-norm tensor and weight; the rope node supplies
// the offset. Returns false when a runtime contract check fails; the
// caller then runs the norm and rope on their ordinary paths.
bool dispatch_rope_norm_fold(
    array& rope_node,
    const RopeNormFold& fold,
    const Stream& stream) {
  const auto& rp = static_cast<const fast::RoPE&>(rope_node.primitive());
  const array& x = fold.x;
  auto uw_fold = peek_unit_weight(fold.w);
  const array& w = uw_fold ? *uw_fold : fold.w;
  const array& off = rope_node.inputs()[1];
  const auto& view = fold.view;
  // Lazy view descs carry contiguous strides; the real strides only appear
  // at eval. Compose them the way the sum fold does: Transpose permutes the
  // parent's strides, and a Reshape over a contiguous parent is the
  // contiguous strides of the new shape.
  auto contiguous_strides = [](const Shape& shape) {
    Strides strides(shape.size(), 0);
    strides.back() = 1;
    for (int ax = static_cast<int>(shape.size()) - 2; ax >= 0; --ax) {
      strides[ax] = strides[ax + 1] * shape[ax + 1];
    }
    return strides;
  };
  Strides src_strides;
  if (view.has_value()) {
    Strides parent = contiguous_strides(x.shape());
    if (typeid(*fold.view_prim) == typeid(Transpose)) {
      const auto& axes =
          static_cast<const Transpose&>(*fold.view_prim).state();
      if (axes.size() != static_cast<size_t>(view->ndim())) {
        return false;
      }
      src_strides = Strides(axes.size(), 0);
      for (size_t ax = 0; ax < axes.size(); ++ax) {
        if (axes[ax] < 0 ||
            static_cast<size_t>(axes[ax]) >= parent.size()) {
          return false;
        }
        src_strides[ax] = parent[axes[ax]];
      }
    } else {
      src_strides = contiguous_strides(view->shape());
    }
  } else {
    src_strides = x.strides();
  }
  const int d = x.ndim() > 0 ? x.shape(-1) : 0;
  if (x.data_shared_ptr() == nullptr || w.data_shared_ptr() == nullptr ||
      off.data_shared_ptr() == nullptr || x.dtype() != bfloat16 ||
      w.dtype() != bfloat16 || rope_node.dtype() != bfloat16 ||
      w.size() != static_cast<size_t>(d) || d <= 0 || d > 256 ||
      (d % 2) != 0 || src_strides.back() != 1 ||
      (view.has_value() &&
       (!x.flags().row_contiguous || x.size() != x.data_size() ||
        view->offset() % view->itemsize() != 0 ||
        view->shape(-1) != x.shape(-1)))) {
    static int fold_run_trace = 0;
    if (omarchy::env_str("MLX_OMARCHY_ROPE_NORM_TRACE") != nullptr &&
        fold_run_trace < 4) {
      ++fold_run_trace;
      std::fprintf(
          stderr,
          "[rope-norm] dispatch refuse: xset=%d wset=%d offset=%d xdt=%d "
          "wdt=%d odt=%d d=%d sback=%lld\n",
          static_cast<int>(x.data_shared_ptr() != nullptr),
          static_cast<int>(w.data_shared_ptr() != nullptr),
          static_cast<int>(off.data_shared_ptr() != nullptr),
          static_cast<int>(x.dtype().val()),
          static_cast<int>(w.dtype().val()),
          static_cast<int>(rope_node.dtype().val()),
          d,
          static_cast<long long>(x.ndim() > 0 ? x.strides().back() : -1));
    }
    return false;
  }
  const auto& st = rp.state();
  // The view's layout replays over the norm's contiguous input buffer:
  // per-row RMSNorm and the view commute, so rope(view(norm(x))) ==
  // rope_rms_norm(view-of-x).
  const array* src = &x;
  std::optional<array> view_of_x;
  if (view.has_value()) {
    view_of_x = array(view->shape(), x.dtype(), nullptr, {});
    // The flags come from the same computation Transpose::eval runs over
    // the real strides, with the contiguous norm output as the parent.
    array::Flags vflags{};
    vflags.contiguous = true;
    vflags.row_contiguous = true;
    vflags.col_contiguous = true;
    int64_t f_stride = 1;
    int64_t b_stride = 1;
    for (int i = 0, ri = view->ndim() - 1; i < view->ndim(); ++i, --ri) {
      vflags.col_contiguous &=
          (src_strides[i] == f_stride || view->shape(i) == 1);
      f_stride *= view->shape(i);
      vflags.row_contiguous &=
          (src_strides[ri] == b_stride || view->shape(ri) == 1);
      b_stride *= view->shape(ri);
    }
    // The view node never evaluated, so its data_size stayed zero; the
    // span over x's row-major buffer is x's own (dense, same elements).
    view_of_x->copy_shared_buffer(
        x, src_strides, vflags, x.data_size(),
        view->offset() / view->itemsize());
    // input_ready refuses an unscheduled input; the buffer is resident.
    view_of_x->set_status(array::Status::available);
    src = &*view_of_x;
  }
  array fused = fast::rope_rms_norm(
      *src,
      std::get<1>(st),
      w,
      fold.eps,
      std::get<2>(st),
      std::get<3>(st),
      std::get<4>(st),
      off,
      stream);
  // When uw_fold is active, pass fold.w (the skipped Add handle) so
  // RoPE::eval_gpu peeks and commits the unit-weight fold: it extracts
  // base_w (w), binds base_w to the shader, and sets flags |= 16u.
  std::vector<array> inputs{*src, off, uw_fold ? fold.w : w};
  std::vector<array> outputs{rope_node};
  // The eval loop pins the tape rope's inputs (the skipped view and
  // offset); the fused dispatch actually reads x's buffer and the
  // weight, so pin them to this submission.
  auto& encoder = get_command_encoder(stream);
  encoder.add_temporary(*src);
  encoder.add_temporary(off);
  encoder.add_temporary(w);
  fused.primitive().eval_gpu(inputs, outputs);
  return true;
}

// One gather-dequant dispatch for a planned embedding prologue fold:
// binds the token-id buffer plus the three source tables and writes
// the dequantize output. ids is read on the GPU, so the index value
// never crosses the host. Returns false on a contract check; the
// caller then replays the ordinary gathers/views and lets the
// dequantize run normally.
bool dispatch_prologue_fold(
    array& node,
    PrologueFold& fold,
    const Stream& stream) {
  const array& ids = fold.ids;
  const array& w = fold.w;
  const array& scales = fold.scales;
  const array& biases = fold.biases;
  if (ids.data_shared_ptr() == nullptr || w.data_shared_ptr() == nullptr ||
      scales.data_shared_ptr() == nullptr ||
      biases.data_shared_ptr() == nullptr ||
      !ids.flags().row_contiguous || !w.flags().row_contiguous ||
      !scales.flags().row_contiguous || !biases.flags().row_contiguous ||
      ids.offset() % ids.itemsize() != 0 ||
      w.offset() % w.itemsize() != 0 ||
      scales.offset() % scales.itemsize() != 0 ||
      biases.offset() % biases.itemsize() != 0) {
    return false;
  }
  const uint64_t total = fold.nrows * fold.words_per_row;
  const uint64_t max32 = std::numeric_limits<uint32_t>::max();
  if (total > max32 || fold.bits > max32 || w.size() > max32 ||
      scales.size() > max32 || fold.group_size > max32 ||
      node.size() > max32 || w.offset() / w.itemsize() > max32 ||
      scales.offset() / scales.itemsize() > max32 ||
      biases.size() > max32 || biases.offset() / biases.itemsize() > max32 ||
      w.shape(0) > max32 || fold.words_per_row > max32 ||
      fold.groups_per_row > max32 ||
      ids.offset() / ids.itemsize() > max32) {
    return false;
  }
  node.set_data(mlx::core::allocator::malloc(node.nbytes()));
  if (node.size() == 0) {
    return true;
  }
  auto& encoder = get_command_encoder(stream);
  encoder.add_temporary(ids);
  encoder.add_temporary(w);
  encoder.add_temporary(scales);
  encoder.add_temporary(biases);
  // Fused GatherDequantBF16 + FastRmsNormAppleBF16 path (1 WG, 256 threads).
  if (fold.norm_out && fold.norm_weight &&
      fold.norm_weight->data_shared_ptr() != nullptr &&
      fold.norm_weight->flags().row_contiguous &&
      fold.norm_weight->offset() % fold.norm_weight->itemsize() == 0 &&
      fold.norm_out->size() == node.size()) {
    const auto& caps = encoder.device().capabilities();
    constexpr VkSubgroupFeatureFlags kPnSgOps =
        VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;
    if ((caps.subgroup_size == 32u || caps.subgroup_size_32_wide_admitted ||
         caps.subgroup_size_32_admitted_max_wg >= 256u) &&
        (caps.subgroup_operations & kPnSgOps) == kPnSgOps &&
        caps.max_compute_work_group_invocations >= 256u &&
        caps.max_compute_work_group_size[0] >= 256u) {
      array& norm_out = *fold.norm_out;
      const array& nw = *fold.norm_weight;
      norm_out.set_data(mlx::core::allocator::malloc(norm_out.nbytes()));
      encoder.add_temporary(nw);
      encoder.add_temporary(norm_out);
      ComputeParams params;
      params.count = static_cast<uint32_t>(fold.words_per_row);
      params.operation = static_cast<uint32_t>(fold.bits);
      params.lhs_size = static_cast<uint32_t>(nw.size());
      params.rhs_size = static_cast<uint32_t>(nw.offset() / nw.itemsize());
      params.reduce_size = static_cast<uint32_t>(node.size());
      params.output_size = static_cast<uint32_t>(fold.group_size);
      params.lhs_offset = static_cast<uint32_t>(w.offset() / w.itemsize());
      params.rhs_offset =
          static_cast<uint32_t>(scales.offset() / scales.itemsize());
      params.output_offset = 0u;
      params.aux_size = 0u;
      params.aux_offset =
          static_cast<uint32_t>(biases.offset() / biases.itemsize());
      params.matrix_m = static_cast<uint32_t>(w.shape(0));
      params.matrix_n = static_cast<uint32_t>(fold.words_per_row);
      params.matrix_k = static_cast<uint32_t>(fold.groups_per_row);
      params.flags = ids.dtype() == uint32 ? 1u : 0u;
      params.alpha = fold.norm_eps;
      params.dims = static_cast<uint32_t>(ids.offset() / ids.itemsize());
      std::array<ComputeBinding, 7> bindings{
          binding(ids),
          binding(w),
          binding(scales),
          binding(biases),
          binding(node),
          binding(nw),
          binding(norm_out)};
      encoder.dispatch_compute(
          ComputeKernel::GatherDequantNormBF16, bindings, params, 1u, 1u, 1u);
      fold.norm_done = true;
      return true;
    }
  }
  ComputeParams params;
  params.count = static_cast<uint32_t>(fold.nrows * fold.words_per_row);
  params.operation = static_cast<uint32_t>(fold.bits);
  params.lhs_size = static_cast<uint32_t>(w.size());
  params.rhs_size = static_cast<uint32_t>(scales.size());
  params.reduce_size = static_cast<uint32_t>(fold.group_size);
  params.output_size = static_cast<uint32_t>(node.size());
  params.lhs_offset =
      static_cast<uint32_t>(w.offset() / w.itemsize());
  params.rhs_offset =
      static_cast<uint32_t>(scales.offset() / scales.itemsize());
  params.aux_size = static_cast<uint32_t>(biases.size());
  params.aux_offset =
      static_cast<uint32_t>(biases.offset() / biases.itemsize());
  params.output_offset = 0;
  params.matrix_m = static_cast<uint32_t>(w.shape(0));
  params.matrix_n = static_cast<uint32_t>(fold.words_per_row);
  params.matrix_k = static_cast<uint32_t>(fold.groups_per_row);
  params.flags = ids.dtype() == uint32 ? 1u : 0u;
  params.dims =
      static_cast<uint32_t>(ids.offset() / ids.itemsize());
  std::array<ComputeBinding, 5> bindings{
      binding(ids), binding(w), binding(scales), binding(biases),
      binding(node)};
  const auto kernel = node.dtype() == float16
      ? ComputeKernel::GatherDequantF16
      : node.dtype() == bfloat16 ? ComputeKernel::GatherDequantBF16
                                 : ComputeKernel::GatherDequantF32;
  encoder.dispatch_compute(
      kernel, bindings, params, compute_dispatch_group_count(params.count));
  return true;
}

bool dispatch_moe_weighted_sum_fold(
    array& node,
    MoeWeightedSumFold& fold,
    const Stream& stream) {
  const array& experts = fold.experts;
  const array& scores = fold.scores;
  const uint32_t score_align = fold.scores_f32 ? 4u : 2u;
  if (experts.data_shared_ptr() == nullptr ||
      scores.data_shared_ptr() == nullptr ||
      !experts.flags().row_contiguous || !scores.flags().row_contiguous ||
      (experts.offset() % 16u) != 0u ||
      (scores.offset() % score_align) != 0u) {
    return false;
  }
  const bool has_add = fold.addend.has_value();
  const array& addend = has_add ? *fold.addend : experts;
  if (has_add &&
      (addend.data_shared_ptr() == nullptr || !addend.flags().row_contiguous ||
       (addend.offset() % 16u) != 0u || addend.size() != node.size())) {
    return false;
  }
  const uint64_t d8 = fold.d_dim / 8u;
  const uint64_t count = static_cast<uint64_t>(fold.n_rows) * d8;
  const uint64_t groups = (count + 63u) / 64u;
  const uint64_t max32 = std::numeric_limits<uint32_t>::max();
  if (count == 0u || count > max32 || groups > kMaxComputeGroupCountX ||
      (experts.offset() / 16u) > max32 || (scores.offset() / 2u) > max32 ||
      (has_add && (addend.offset() / 16u) > max32)) {
    return false;
  }
  auto& encoder = get_command_encoder(stream);
  const auto& caps = encoder.device().capabilities();
  if (!caps.storage_buffer_16bit_access || !caps.shader_int16) {
    return false;
  }
  node.set_data(mlx::core::allocator::malloc(node.nbytes()));
  encoder.add_temporary(experts);
  encoder.add_temporary(scores);
  if (has_add) {
    encoder.add_temporary(addend);
  }
  ComputeParams params{};
  params.count = static_cast<uint32_t>(count);
  params.lhs_offset = static_cast<uint32_t>(experts.offset() / 16u);
  params.rhs_offset = static_cast<uint32_t>(scores.offset() / 2u);
  params.aux_offset = has_add ? static_cast<uint32_t>(addend.offset() / 16u) : 0u;
  params.output_offset = static_cast<uint32_t>(node.offset() / 16u);
  params.matrix_m = fold.n_rows;
  params.matrix_n = static_cast<uint32_t>(d8);
  params.matrix_k = fold.k_experts;
  params.flags = (has_add ? 1u : 0u) | (fold.scores_f32 ? 2u : 0u);
  std::array<ComputeBinding, 4> bindings{
      binding(experts),
      binding(scores),
      binding(addend),
      binding(node)};
  encoder.dispatch_compute(
      ComputeKernel::MoeWeightedSumBF16,
      bindings,
      params,
      static_cast<uint32_t>(groups),
      1u,
      1u);
  // Release array handles immediately so intermediate buffers can recycle.
  fold.experts = array(0.0f);
  fold.scores = array(0.0f);
  fold.addend.reset();
  fold.out = array(0.0f);
  fold.replay.clear();
  return true;
}

bool dispatch_moe_router_fold(
    array& node,
    MoeRouterFold& fold,
    const Stream& stream) {
  if (fold.fused_bf16w) {
    if (!fold.router_x || !fold.router_w) {
      return false;
    }
    const array& x = *fold.router_x;
    const array& w = *fold.router_w;
    const uint64_t x_elems =
        static_cast<uint64_t>(fold.n_rows) *
        static_cast<uint64_t>(fold.router_k_dim);
    const uint64_t w_elems =
        static_cast<uint64_t>(fold.num_experts) *
        static_cast<uint64_t>(fold.router_k_dim);
    const uint64_t out_elems =
        static_cast<uint64_t>(fold.n_rows) * static_cast<uint64_t>(fold.top_k);
    const uint64_t max32 = std::numeric_limits<uint32_t>::max();
    if (x.data_shared_ptr() == nullptr || !x.flags().row_contiguous ||
        (x.offset() % 16u) != 0u || x.size() != x_elems ||
        w.data_shared_ptr() == nullptr || !w.flags().row_contiguous ||
        (w.offset() % 16u) != 0u || w.size() != w_elems ||
        node.size() != out_elems || fold.scores_out.size() != out_elems ||
        fold.n_rows == 0u || fold.n_rows > 64u ||
        fold.num_experts < 2u || fold.num_experts > 256u ||
        fold.top_k == 0u || fold.top_k > 16u ||
        fold.top_k >= fold.num_experts ||
        fold.router_k_dim < 32u || (fold.router_k_dim % 8u) != 0u ||
        (x.offset() / 16u) > max32 || (w.offset() / 16u) > max32) {
      return false;
    }
    auto& encoder = get_command_encoder(stream);
    const auto& caps = encoder.device().capabilities();
    const auto& hw = encoder.device().hardware_capabilities();
    constexpr VkSubgroupFeatureFlags kFusedSgOps =
        VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
        VK_SUBGROUP_FEATURE_SHUFFLE_BIT |
        VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT;
    if ((caps.subgroup_size != 32u && !caps.subgroup_size_32_wide_admitted &&
         caps.subgroup_size_32_admitted_max_wg < 128u) ||
        (caps.subgroup_operations & kFusedSgOps) != kFusedSgOps ||
        caps.max_compute_work_group_invocations < 128u ||
        caps.max_compute_work_group_size[0] < 128u ||
        encoder.device().compute().binding_limit() < 6u) {
      return false;
    }
    omarchy::capsim::require_backed(
        encoder.device(),
        caps,
        true,
        "Qwen4RouterFusedTopkRenormBF16",
        "subgroup_size==32||pin32_wg>=128+subgroup_ops_mask[BASIC|ARITHMETIC|SHUFFLE|SHUFFLE_RELATIVE]+max_wg>=128",
        (hw.subgroup_size == 32u || hw.subgroup_size_32_wide_admitted ||
         hw.subgroup_size_32_admitted_max_wg >= 128u) &&
            (hw.subgroup_operations & kFusedSgOps) == kFusedSgOps &&
            hw.max_compute_work_group_invocations >= 128u &&
            hw.max_compute_work_group_size[0] >= 128u);
    node.set_data(mlx::core::allocator::malloc(node.nbytes()));
    array& scores = fold.scores_out;
    scores.set_data(mlx::core::allocator::malloc(scores.nbytes()));
    array scores_scratch(
        Shape{static_cast<int>(fold.n_rows), static_cast<int>(fold.num_experts)},
        float32,
        nullptr,
        {});
    scores_scratch.set_data(
        mlx::core::allocator::malloc(scores_scratch.nbytes()));
    encoder.add_temporary(x);
    encoder.add_temporary(w);
    encoder.add_temporary(scores_scratch);
    encoder.add_temporary(scores);
    ComputeParams params{};
    params.count = fold.n_rows;
    params.lhs_offset = static_cast<uint32_t>(x.offset() / 16u);
    params.rhs_offset = static_cast<uint32_t>(w.offset() / 16u);
    params.output_offset = static_cast<uint32_t>(scores.offset() / 4u);
    params.aux_size = static_cast<uint32_t>(node.offset() / 4u);
    params.matrix_m = fold.num_experts;
    params.matrix_n = fold.router_k_dim / 8u;
    params.matrix_k = fold.top_k;
    std::array<ComputeBinding, 6> bindings{
        binding(x),
        binding(w),
        binding(scores_scratch),
        binding(node),
        binding(scores),
        encoder.split_ticket_binding()};
    encoder.dispatch_compute(
        ComputeKernel::Qwen4RouterFusedTopkRenormBF16,
        bindings,
        params,
        (fold.num_experts + 3u) / 4u,
        fold.n_rows,
        1u);
    fold.logits = array(0.0f);
    fold.inds_out = array(0.0f);
    fold.scores_out = array(0.0f);
    fold.router_x.reset();
    fold.router_w.reset();
    fold.pre_replay.clear();
    fold.post_skips.clear();
    return true;
  }
  const array& logits = fold.logits;
  const uint32_t align = fold.f32_topk_softmax ? 4u : 2u;
  if (logits.data_shared_ptr() == nullptr || !logits.flags().row_contiguous ||
      (logits.offset() % align) != 0u) {
    return false;
  }
  const uint64_t max32 = std::numeric_limits<uint32_t>::max();
  if ((logits.offset() / 2u) > max32 ||
      fold.n_rows == 0u || fold.n_rows > kMaxComputeGroupCountX) {
    return false;
  }
  auto& encoder = get_command_encoder(stream);
  const auto& caps = encoder.device().capabilities();
  constexpr VkSubgroupFeatureFlags kMrSgOps =
      VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
      VK_SUBGROUP_FEATURE_SHUFFLE_BIT |
      VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT;
  if (!caps.storage_buffer_16bit_access || !caps.shader_int16 ||
      (caps.subgroup_size != 32u && !caps.subgroup_size_32_wide_admitted &&
       caps.subgroup_size_32_admitted_max_wg < 256u) ||
      (caps.subgroup_operations & kMrSgOps) != kMrSgOps ||
      caps.max_compute_work_group_invocations < 256u ||
      caps.max_compute_work_group_size[0] < 256u) {
    return false;
  }
  node.set_data(mlx::core::allocator::malloc(node.nbytes()));
  array& scores = fold.scores_out;
  scores.set_data(mlx::core::allocator::malloc(scores.nbytes()));
  encoder.add_temporary(logits);
  encoder.add_temporary(scores);
  ComputeParams params{};
  params.count = fold.n_rows;
  params.lhs_offset = static_cast<uint32_t>(logits.offset() / 2u);
  params.rhs_offset = static_cast<uint32_t>(node.offset() / 4u);
  params.output_offset = static_cast<uint32_t>(scores.offset() / 2u);
  params.matrix_m = fold.n_rows;
  params.matrix_n = fold.num_experts;
  params.matrix_k = fold.top_k;
  params.flags = (fold.f32_topk_softmax ? 2u : 0u) |
      (fold.renorm ? 1u : 0u) | (fold.desc_inds ? 4u : 0u);
  std::array<ComputeBinding, 3> bindings{
      binding(logits),
      binding(node),
      binding(scores)};
  // Register-resident variant (moe_reg_topk_renorm_bf16.comp): one 32-lane
  // workgroup per row, no shared memory or barriers; bit-identical to the
  // 256-thread kernel. Default ON wherever a 32-lane subgroup-32
  // workgroup is native or the 32-pin is admitted for a 32-lane group;
  // MLX_OMARCHY_MOE_ROUTER_REG=0 keeps the 256-thread kernel.
  const char* rr_env = omarchy::env_str("MLX_OMARCHY_MOE_ROUTER_REG");
  const bool reg_kernel =
      (rr_env == nullptr || rr_env[0] == '\0' ||
       std::strcmp(rr_env, "0") != 0) &&
      (caps.subgroup_size == 32u || caps.subgroup_size_32_wide_admitted ||
       caps.subgroup_size_32_admitted_max_wg >= 32u);
  // The f16 fold is register-kernel only; without a 32-lane group the
  // matcher cannot have admitted it, but re-check so a stale fold still
  // fails closed to the unfused replay.
  if (logits.dtype() == float16 && !reg_kernel) {
    return false;
  }
  encoder.dispatch_compute(
      logits.dtype() == float16
          ? ComputeKernel::MoeRegTopkRenormF16
          : (reg_kernel ? ComputeKernel::MoeRegTopkRenormBF16
                        : ComputeKernel::MoeSoftmaxTopkRenormBF16),
      bindings,
      params,
      fold.n_rows,
      1u,
      1u);
  fold.logits = array(0.0f);
  fold.inds_out = array(0.0f);
  fold.scores_out = array(0.0f);
  fold.pre_replay.clear();
  fold.post_skips.clear();
  return true;
}

bool dispatch_geglu_fold(
    array& node,
    GegluFold& fold,
    const Stream& stream) {
  const array& gate = fold.gate;
  if (gate.data_shared_ptr() == nullptr || !gate.flags().row_contiguous ||
      (gate.offset() % 16u) != 0u || gate.size() != node.size() ||
      node.size() == 0 || (node.size() % 8u) != 0u) {
    return false;
  }
  const bool has_up = fold.up.has_value();
  const array& up = has_up ? *fold.up : gate;
  if (has_up &&
      (up.data_shared_ptr() == nullptr || !up.flags().row_contiguous ||
       (up.offset() % 16u) != 0u || up.size() != node.size())) {
    return false;
  }
  const uint64_t vec_count = static_cast<uint64_t>(node.size()) / 8u;
  const uint64_t max32 = std::numeric_limits<uint32_t>::max();
  if (vec_count == 0u || vec_count > max32 ||
      (gate.offset() / 16u) > max32 ||
      (has_up && (up.offset() / 16u) > max32)) {
    return false;
  }
  auto& encoder = get_command_encoder(stream);
  node.set_data(mlx::core::allocator::malloc(node.nbytes()));
  encoder.add_temporary(gate);
  if (has_up) {
    encoder.add_temporary(up);
  }
  const uint32_t groups = static_cast<uint32_t>(std::min<uint64_t>(
      (vec_count + 63u) / 64u,
      static_cast<uint64_t>(kMaxComputeGroupCountX)));
  ComputeParams params{};
  params.count = static_cast<uint32_t>(vec_count);
  params.lhs_offset = static_cast<uint32_t>(gate.offset() / 16u);
  params.rhs_offset = has_up ? static_cast<uint32_t>(up.offset() / 16u) : 0u;
  params.output_offset = static_cast<uint32_t>(node.offset() / 16u);
  params.flags = has_up ? 1u : 0u;
  params.alpha = fold.c_cubic;
  params.beta = fold.c_sqrt2pi;
  std::array<ComputeBinding, 3> bindings{
      binding(gate),
      binding(up),
      binding(node)};
  encoder.dispatch_compute(
      ComputeKernel::GegluBF16,
      bindings,
      params,
      groups,
      1u,
      1u);
  // Release array handles immediately so intermediate buffers can recycle.
  fold.gate = array(0.0f);
  fold.up.reset();
  fold.out = array(0.0f);
  fold.replay.clear();
  return true;
}

bool dispatch_sg8_swiglu(array& node, const GatherQmmSwigluFold& fold, const Stream& stream) {
  if (fold.x.dtype() != bfloat16) {
    return false;
  }
  auto& encoder = get_command_encoder(stream);
  const auto& caps = encoder.device().hardware_capabilities();
  if (!qmm_coopmat_tile_family_capable(caps) || !caps.storage_buffer_16bit_access ||
      !caps.shader_int16 || caps.max_compute_work_group_invocations < 256u ||
      caps.max_compute_work_group_size[0] < 256u ||
      caps.max_compute_shared_memory_size < kSg8SwigluSharedBytes ||
      encoder.device().compute().binding_limit() < 8u) {
    return false;
  }
  for (const char* knob : {"MLX_OMARCHY_NO_COOPMAT", "MLX_OMARCHY_QMM_NO_FULLN",
                           "MLX_OMARCHY_QMM_RASTER", "MLX_OMARCHY_QMM_NO_RASTER",
                           "MLX_OMARCHY_QMM_TWON", "MLX_OMARCHY_QMM_LDSPAD",
                           "MLX_OMARCHY_QMM_CHUNK", "MLX_OMARCHY_QMM_COOPMAT_ROWS",
                           "MLX_OMARCHY_QMM_COOPMAT_STEPK", "MLX_OMARCHY_QMM_XBF16"}) {
    if (omarchy::env_str(knob) != nullptr) {
      return false;
    }
  }
  const auto& x = fold.x;
  const std::array<const array*, 7> inputs{
      &x, &fold.gate_w, &fold.gate_s, &fold.gate_b, &fold.up_w, &fold.up_s, &fold.up_b};
  for (const array* input : inputs) {
    if (input->data_shared_ptr() == nullptr || input->offset() != 0 ||
        !input->flags().row_contiguous || input->size() != input->data_size() ||
        (input->event().valid() && !input->event().is_signaled() &&
         input->event().stream() != stream)) {
      return false;
    }
  }
  array x_f32(x.shape(), float32, nullptr, {});
  x_f32.set_data(mlx::core::allocator::malloc(x_f32.nbytes()));
  node.set_data(mlx::core::allocator::malloc(node.nbytes()));
  for (const array* input : inputs) {
    encoder.add_temporary(*input);
  }
  encoder.add_temporary(x_f32);
  ComputeParams widen{};
  widen.count = static_cast<uint32_t>(x.size());
  const std::array<ComputeBinding, 3> cast{binding(x), binding(x), binding(x_f32)};
  encoder.dispatch_compute(
      ComputeKernel::CastBF16F32, cast, widen, compute_dispatch_group_count(widen.count));
  ComputeParams params{};
  params.count = static_cast<uint32_t>(node.size());
  params.matrix_m = static_cast<uint32_t>(x.shape(-2));
  params.matrix_n = fold.n_dim;
  params.matrix_k = fold.k_dim;
  params.shape[0] = 1u;
  const std::array<ComputeBinding, 8> buffers{
      binding(x_f32), binding(fold.gate_w), binding(fold.gate_s), binding(fold.gate_b),
      binding(node), binding(fold.up_w), binding(fold.up_s), binding(fold.up_b)};
  // RASTER_GM=4 walks row tiles in groups of 4; a ragged M runs the shifted-last-tile twin.
  const uint32_t m_tiles = (params.matrix_m + kSg8SwigluTileRows - 1u) / kSg8SwigluTileRows;
  const uint32_t groups = (m_tiles + 3u) / 4u * 4u * (params.matrix_n / kSg8SwigluTileCols);
  encoder.dispatch_compute(
      params.matrix_m % kSg8SwigluTileRows == 0
          ? ComputeKernel::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64Swiglu
          : ComputeKernel::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64SwigluShiftM,
      buffers, params, std::min(groups, kMaxComputeGroupCountX));
  return true;
}

bool dispatch_gather_qmm_swiglu_fold(
    array& node,
    GatherQmmSwigluFold& fold,
    const Stream& stream) {
  if (!fold.rhs) {
    return dispatch_sg8_swiglu(node, fold, stream);
  }
  const array& x = fold.x;
  const array& gw = fold.gate_w;
  const array& gs = fold.gate_s;
  const array& gb = fold.gate_b;
  const array& uw = fold.up_w;
  const array& us = fold.up_s;
  const array& ub = fold.up_b;
  const array& rhs = *fold.rhs;
  if (x.data_shared_ptr() == nullptr || gw.data_shared_ptr() == nullptr ||
      gs.data_shared_ptr() == nullptr || gb.data_shared_ptr() == nullptr ||
      uw.data_shared_ptr() == nullptr || us.data_shared_ptr() == nullptr ||
      ub.data_shared_ptr() == nullptr || rhs.data_shared_ptr() == nullptr) {
    return false;
  }
  if (!x.flags().row_contiguous || !gw.flags().row_contiguous ||
      !gs.flags().row_contiguous || !gb.flags().row_contiguous ||
      !uw.flags().row_contiguous || !us.flags().row_contiguous ||
      !ub.flags().row_contiguous || !rhs.flags().row_contiguous) {
    return false;
  }
  if ((x.offset() % 16u) != 0u || (gw.offset() % 8u) != 0u ||
      (uw.offset() % 8u) != 0u || (gs.offset() % 2u) != 0u ||
      (gb.offset() % 2u) != 0u || (us.offset() % 2u) != 0u ||
      (ub.offset() % 2u) != 0u || (rhs.offset() % 4u) != 0u) {
    return false;
  }
  uint32_t flags = 0u;
  const array* lhs_ptr = &rhs;
  uint32_t lhs_off = 0u;
  if (fold.lhs_const_zero) {
    flags |= 2u;
  } else {
    if (!fold.lhs || fold.lhs->data_shared_ptr() == nullptr ||
        (fold.lhs->offset() % 4u) != 0u) {
      return false;
    }
    lhs_ptr = &*fold.lhs;
    lhs_off = static_cast<uint32_t>(lhs_ptr->offset() / 4u);
    if (lhs_ptr->flags().row_contiguous) {
      // dense 1-to-1 lhs_index[batch]
    } else if (lhs_ptr->data_size() == 1u) {
      bool all_zero_stride = true;
      for (int64_t st : lhs_ptr->strides()) {
        if (st != 0) {
          all_zero_stride = false;
          break;
        }
      }
      if (!all_zero_stride) {
        return false;
      }
      flags |= 4u;
    } else {
      return false;
    }
  }
  const uint64_t wg_per_batch = (static_cast<uint64_t>(fold.n_dim) + 7u) / 8u;
  const uint64_t total_wgs = static_cast<uint64_t>(fold.index_count) * wg_per_batch;
  const uint64_t max32 = std::numeric_limits<uint32_t>::max();
  if (total_wgs == 0u || total_wgs > max32 ||
      (x.offset() / 2u) > max32 || (gw.offset() / 4u) > max32 ||
      (uw.offset() / 4u) > max32 || (gs.offset() / 2u) > max32 ||
      (gb.offset() / 2u) > max32 || (us.offset() / 2u) > max32 ||
      (ub.offset() / 2u) > max32 || (rhs.offset() / 4u) > max32) {
    return false;
  }
  auto& encoder = get_command_encoder(stream);
  const auto& caps = encoder.device().capabilities();
  if (!caps.storage_buffer_16bit_access || !caps.shader_int16 ||
      (caps.subgroup_size != 32u && caps.subgroup_size_32_admitted_max_wg < 256u) ||
      (caps.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) == 0u ||
      caps.max_compute_work_group_invocations < 256u ||
      caps.max_compute_work_group_size[0] < 256u ||
      encoder.device().compute().binding_limit() < 10u) {
    return false;
  }
  node.set_data(mlx::core::allocator::malloc(node.nbytes()));
  encoder.add_temporary(x);
  encoder.add_temporary(gw);
  encoder.add_temporary(gs);
  encoder.add_temporary(gb);
  encoder.add_temporary(uw);
  encoder.add_temporary(us);
  encoder.add_temporary(ub);
  encoder.add_temporary(rhs);
  if (!fold.lhs_const_zero) {
    encoder.add_temporary(*lhs_ptr);
  }
  ComputeParams params{};
  params.lhs_offset = static_cast<uint32_t>(x.offset() / 2u);
  params.rhs_offset = static_cast<uint32_t>(gw.offset() / 4u);
  params.aux_offset = static_cast<uint32_t>(uw.offset() / 4u);
  params.output_offset = static_cast<uint32_t>(node.offset() / 2u);
  params.matrix_n = fold.n_dim;
  params.matrix_k = fold.k_dim;
  params.flags = flags;
  params.shape[0] = fold.index_count;
  params.shape[1] = static_cast<uint32_t>(gs.offset() / 2u);
  params.shape[2] = static_cast<uint32_t>(gb.offset() / 2u);
  params.shape[3] = static_cast<uint32_t>(us.offset() / 2u);
  params.in_strides[0] = static_cast<uint32_t>(ub.offset() / 2u);
  params.in_strides[1] = lhs_off;
  params.out_strides[0] = static_cast<uint32_t>(rhs.offset() / 4u);
  std::array<ComputeBinding, 10> bindings{
      binding(x),
      binding(gw),
      binding(gs),
      binding(gb),
      binding(uw),
      binding(us),
      binding(ub),
      binding(*lhs_ptr),
      binding(rhs),
      binding(node)};
  const uint32_t wgs = static_cast<uint32_t>(total_wgs);
  // f16 twin keeps the same bindings/params layout (all u16 offsets are
  // dtype-agnostic). Default-on for f16; MLX_OMARCHY_GATHER_SWIGLU_F16=0 is
  // the kill switch (0-ULP vs unfused either way, so this only moves speed).
  const bool swiglu_f16 = node.dtype() == float16;
  if (swiglu_f16) {
    const char* env = omarchy::env_str("MLX_OMARCHY_GATHER_SWIGLU_F16");
    if (env != nullptr && env[0] == 0x30 && env[1] == 0x00) {
      return false;
    }
  }
  encoder.dispatch_compute(
      swiglu_f16 ? ComputeKernel::GatherQmmQ4W2R2S8SwigluF16
                 : ComputeKernel::GatherQmmQ4W2R2S8SwigluBF16,
      bindings,
      params,
      std::min(wgs, kMaxComputeGroupCountX),
      1u,
      (wgs + kMaxComputeGroupCountX - 1u) / kMaxComputeGroupCountX);
  return true;
}

bool dispatch_bf16_router_matmul_fold(
    array& node,
    Bf16RouterMatmulFold& fold,
    const Stream& stream) {
  const array& x = fold.x;
  const array& w = fold.w;
  const uint64_t x_elems =
      static_cast<uint64_t>(fold.m_rows) * static_cast<uint64_t>(fold.k_dim);
  const uint64_t w_elems =
      static_cast<uint64_t>(fold.e_experts) * static_cast<uint64_t>(fold.k_dim);
  const uint64_t out_elems =
      static_cast<uint64_t>(fold.m_rows) * static_cast<uint64_t>(fold.e_experts);
  const uint64_t max32 = std::numeric_limits<uint32_t>::max();
  if (x.data_shared_ptr() == nullptr || !x.flags().row_contiguous ||
      (x.offset() % 16u) != 0u || x.size() != x_elems ||
      w.data_shared_ptr() == nullptr || !w.flags().row_contiguous ||
      (w.offset() % 16u) != 0u || w.size() != w_elems ||
      node.size() != out_elems || (x.offset() / 16u) > max32 ||
      (w.offset() / 16u) > max32) {
    return false;
  }
  const uint32_t gx = (fold.e_experts + 3u) / 4u;
  const uint32_t gy = fold.m_rows == 1u ? 1u : (fold.m_rows + 3u) / 4u;
  if (gx == 0u || gy == 0u || gy > 65535u) {
    return false;
  }
  auto& encoder = get_command_encoder(stream);
  node.set_data(mlx::core::allocator::malloc(node.nbytes()));
  encoder.add_temporary(x);
  encoder.add_temporary(w);
  ComputeParams params{};
  params.count = fold.e_experts;
  params.lhs_offset = static_cast<uint32_t>(x.offset() / 16u);
  params.rhs_offset = static_cast<uint32_t>(w.offset() / 16u);
  params.output_offset = static_cast<uint32_t>(node.offset() / 4u);
  params.matrix_m = fold.e_experts;
  params.matrix_n = fold.k_dim / 8u;
  params.matrix_k = fold.m_rows;
  params.flags = 1u;
  std::array<ComputeBinding, 3> bindings{
      binding(x),
      binding(w),
      binding(node)};
  encoder.dispatch_compute(
      ComputeKernel::Qwen4RouterScoresF32,
      bindings,
      params,
      gx,
      gy,
      1u);
  fold.x = array(0.0f);
  fold.w = array(0.0f);
  fold.out = array(0.0f);
  fold.replay.clear();
  return true;
}

bool dispatch_gather_qmm_wsum_fold(
    array& node,
    GatherQmmWsumFold& fold,
    const Stream& stream) {
  const array& x = fold.x;
  const array& w = fold.w;
  const array& s = fold.s;
  const array& b = fold.b;
  const array& rhs = fold.rhs;
  const array& scores = fold.scores;
  const bool use_moe_epi = fold.has_shared_residual || fold.has_hc_inject;
  if (use_moe_epi && fold.is_f16) {
    return false;
  }
  const uint64_t index_count =
      static_cast<uint64_t>(fold.m_tokens) * static_cast<uint64_t>(fold.top_k);
  const uint64_t out_elems = fold.has_hc_inject
      ? static_cast<uint64_t>(fold.m_tokens) *
          static_cast<uint64_t>(fold.hc_streams) *
          static_cast<uint64_t>(fold.n_dim)
      : static_cast<uint64_t>(fold.m_tokens) *
          static_cast<uint64_t>(fold.n_dim);
  if (x.data_shared_ptr() == nullptr || w.data_shared_ptr() == nullptr ||
      s.data_shared_ptr() == nullptr || b.data_shared_ptr() == nullptr ||
      rhs.data_shared_ptr() == nullptr || scores.data_shared_ptr() == nullptr) {
    return false;
  }
  if (!x.flags().row_contiguous || !w.flags().row_contiguous ||
      !s.flags().row_contiguous || !b.flags().row_contiguous ||
      !rhs.flags().row_contiguous || !scores.flags().row_contiguous) {
    return false;
  }
  if (rhs.size() != index_count || scores.size() != index_count ||
      node.size() != out_elems) {
    return false;
  }
  const uint32_t score_align = fold.w_is_f32 ? 4u : 2u;
  if ((x.offset() % 16u) != 0u || (w.offset() % 8u) != 0u ||
      (s.offset() % 2u) != 0u || (b.offset() % 2u) != 0u ||
      (rhs.offset() % 4u) != 0u || (scores.offset() % score_align) != 0u) {
    return false;
  }
  const array* lhs_ptr = &rhs;
  uint32_t lhs_off = 0u;
  if (!fold.lhs_ident && !fold.lhs_zero) {
    if (!fold.lhs || fold.lhs->data_shared_ptr() == nullptr ||
        !fold.lhs->flags().row_contiguous ||
        fold.lhs->size() != index_count || (fold.lhs->offset() % 4u) != 0u) {
      return false;
    }
    lhs_ptr = &*fold.lhs;
    lhs_off = static_cast<uint32_t>(lhs_ptr->offset() / 4u);
  }
  const uint64_t max32 = std::numeric_limits<uint32_t>::max();
  const array* se_ptr = &x;
  const array* sg_ptr = &x;
  uint32_t se_off = 0u;
  uint32_t sg_off = 0u;
  if (fold.has_shared_residual) {
    if (!fold.shared_expert || !fold.shared_gate ||
        fold.shared_expert->data_shared_ptr() == nullptr ||
        fold.shared_gate->data_shared_ptr() == nullptr ||
        !fold.shared_expert->flags().row_contiguous ||
        !fold.shared_gate->flags().row_contiguous ||
        (fold.shared_expert->offset() % 2u) != 0u ||
        (fold.shared_gate->offset() % 2u) != 0u ||
        fold.shared_expert->size() !=
            static_cast<uint64_t>(fold.m_tokens) *
                static_cast<uint64_t>(fold.n_dim) ||
        fold.shared_gate->size() != static_cast<uint64_t>(fold.m_tokens) ||
        (fold.shared_expert->offset() / 2u) > max32 ||
        (fold.shared_gate->offset() / 2u) > max32) {
      return false;
    }
    se_ptr = &*fold.shared_expert;
    sg_ptr = &*fold.shared_gate;
    se_off = static_cast<uint32_t>(se_ptr->offset() / 2u);
    sg_off = static_cast<uint32_t>(sg_ptr->offset() / 2u);
  }
  const array* hy_ptr = &x;
  const array* ij_ptr = &x;
  uint32_t hy_off = 0u;
  uint32_t ij_off = 0u;
  uint32_t ij_stride = 0u;
  if (fold.has_hc_inject) {
    if (!fold.hyper || !fold.inject || fold.hc_streams == 0u ||
        fold.hyper->data_shared_ptr() == nullptr ||
        fold.inject->data_shared_ptr() == nullptr ||
        !fold.hyper->flags().row_contiguous ||
        !fold.inject->flags().row_contiguous ||
        (fold.hyper->offset() % 2u) != 0u ||
        (fold.inject->offset() % 2u) != 0u ||
        fold.hyper->size() != out_elems ||
        (fold.inject->size() !=
             static_cast<uint64_t>(fold.m_tokens) *
                 static_cast<uint64_t>(fold.hc_streams) &&
         fold.inject->size() != static_cast<uint64_t>(fold.hc_streams)) ||
        (fold.hyper->offset() / 2u) > max32 ||
        (fold.inject->offset() / 2u) > max32) {
      return false;
    }
    hy_ptr = &*fold.hyper;
    ij_ptr = &*fold.inject;
    hy_off = static_cast<uint32_t>(hy_ptr->offset() / 2u);
    ij_off = static_cast<uint32_t>(ij_ptr->offset() / 2u);
    ij_stride = ij_ptr->size() == fold.hc_streams ? 0u : fold.hc_streams;
  }
  const uint64_t cols_per_wg = use_moe_epi ? 8u : 16u;
  const uint64_t wg_per_tok =
      (static_cast<uint64_t>(fold.n_dim) + cols_per_wg - 1u) / cols_per_wg;
  const uint64_t total_wgs = static_cast<uint64_t>(fold.m_tokens) * wg_per_tok;
  if (total_wgs == 0u || total_wgs > max32 ||
      (x.offset() / 2u) > max32 || (w.offset() / 4u) > max32 ||
      (s.offset() / 2u) > max32 || (b.offset() / 2u) > max32 ||
      (rhs.offset() / 4u) > max32 ||
      (scores.offset() / score_align) > max32) {
    return false;
  }
  auto& encoder = get_command_encoder(stream);
  const auto& caps = encoder.device().capabilities();
  const auto& hw = encoder.device().hardware_capabilities();
  const uint32_t min_bindings = use_moe_epi ? 12u : 8u;
  const uint32_t min_wg = use_moe_epi ? 128u : 256u;
  const VkSubgroupFeatureFlags req_sg_ops = use_moe_epi
      ? (VK_SUBGROUP_FEATURE_ARITHMETIC_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_BIT)
      : VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;
  if (!caps.storage_buffer_16bit_access || !caps.shader_int16 ||
      (fold.is_f16 && !caps.shader_float16) ||
      (caps.subgroup_size != 32u &&
       caps.subgroup_size_32_admitted_max_wg < min_wg) ||
      (caps.subgroup_operations & req_sg_ops) != req_sg_ops ||
      caps.max_compute_work_group_invocations < min_wg ||
      caps.max_compute_work_group_size[0] < min_wg ||
      encoder.device().compute().binding_limit() < min_bindings) {
    return false;
  }
  if (use_moe_epi) {
    omarchy::capsim::require_backed(
        encoder.device(),
        caps,
        true,
        "GatherQmmQ4W2R2S4MoeEpiBF16",
        "16bit_storage+shader_int16+subgroup_size==32||pin32_wg>=128+subgroup_ops_mask[ARITHMETIC|SHUFFLE]+max_wg>=128",
        hw.storage_buffer_16bit_access && hw.shader_int16 &&
            (hw.subgroup_size == 32u ||
             hw.subgroup_size_32_admitted_max_wg >= 128u) &&
            (hw.subgroup_operations & req_sg_ops) == req_sg_ops &&
            hw.max_compute_work_group_invocations >= 128u &&
            hw.max_compute_work_group_size[0] >= 128u);
  }
  node.set_data(mlx::core::allocator::malloc(node.nbytes()));
  encoder.add_temporary(x);
  encoder.add_temporary(w);
  encoder.add_temporary(s);
  encoder.add_temporary(b);
  encoder.add_temporary(rhs);
  encoder.add_temporary(scores);
  if (!fold.lhs_ident && !fold.lhs_zero) {
    encoder.add_temporary(*lhs_ptr);
  }
  if (fold.has_shared_residual) {
    encoder.add_temporary(*se_ptr);
    encoder.add_temporary(*sg_ptr);
  }
  if (fold.has_hc_inject) {
    encoder.add_temporary(*hy_ptr);
    encoder.add_temporary(*ij_ptr);
  }
  ComputeParams params{};
  params.reduce_size = 64u;
  params.lhs_offset = static_cast<uint32_t>(x.offset() / 2u);
  params.rhs_offset = static_cast<uint32_t>(w.offset() / 4u);
  params.output_offset = static_cast<uint32_t>(node.offset() / 2u);
  params.aux_size = static_cast<uint32_t>(scores.offset() / score_align);
  params.aux_offset = sg_off;
  params.matrix_m = fold.has_hc_inject ? fold.hc_streams : 1u;
  params.matrix_n = fold.n_dim;
  params.matrix_k = fold.k_dim;
  params.flags = 1u | (fold.w_is_f32 ? 2u : 0u) |
      (fold.prod_round_bf16 ? 4u : 0u) | (fold.lhs_ident ? 8u : 0u) |
      (fold.lhs_zero ? 16u : 0u) |
      (fold.has_shared_residual ? 32u : 0u) |
      (fold.has_hc_inject ? 64u : 0u);
  params.dims = fold.top_k;
  params.shape[0] = fold.m_tokens;
  params.shape[1] = se_off;
  params.shape[2] = static_cast<uint32_t>(s.offset() / 2u);
  params.shape[3] = static_cast<uint32_t>(b.offset() / 2u);
  params.in_strides[0] = lhs_off;
  params.in_strides[1] = hy_off;
  params.in_strides[2] = ij_off;
  params.in_strides[3] = ij_stride;
  params.out_strides[0] = static_cast<uint32_t>(rhs.offset() / 4u);
  const uint32_t wgs = static_cast<uint32_t>(total_wgs);
  if (use_moe_epi) {
    std::array<ComputeBinding, 12> epi_bindings{
        binding(x),
        binding(s),
        binding(w),
        binding(node),
        binding(b),
        binding(*lhs_ptr),
        binding(rhs),
        binding(scores),
        binding(*se_ptr),
        binding(*sg_ptr),
        binding(*hy_ptr),
        binding(*ij_ptr)};
    encoder.dispatch_compute(
        ComputeKernel::GatherQmmQ4W2R2S4MoeEpiBF16,
        epi_bindings,
        params,
        std::min(wgs, kMaxComputeGroupCountX),
        1u,
        (wgs + kMaxComputeGroupCountX - 1u) / kMaxComputeGroupCountX);
  } else {
    std::array<ComputeBinding, 8> bindings{
        binding(x),
        binding(s),
        binding(w),
        binding(node),
        binding(b),
        binding(*lhs_ptr),
        binding(rhs),
        binding(scores)};
    encoder.dispatch_compute(
        fold.is_f16 ? ComputeKernel::GatherQmmQ4W2R2S8WsumF16
                    : ComputeKernel::GatherQmmQ4W2R2S8WsumBF16,
        bindings,
        params,
        std::min(wgs, kMaxComputeGroupCountX),
        1u,
        (wgs + kMaxComputeGroupCountX - 1u) / kMaxComputeGroupCountX);
  }
  fold.out = array(0.0f);
  fold.x = array(0.0f);
  fold.w = array(0.0f);
  fold.s = array(0.0f);
  fold.b = array(0.0f);
  fold.lhs.reset();
  fold.rhs = array(0.0f);
  fold.scores = array(0.0f);
  fold.shared_expert.reset();
  fold.shared_gate.reset();
  fold.hyper.reset();
  fold.inject.reset();
  fold.replay.clear();
  return true;
}

bool dispatch_grouped_rms_norm_fold(
    array& node,
    EagerFusionState::GroupedRmsNormFold& fold,
    const Stream& stream) {
  const array& x = fold.x;
  const array& w = fold.w;
  const array& w_one = fold.w_one;
  const uint64_t expected_elems =
      static_cast<uint64_t>(fold.total_rows) * static_cast<uint64_t>(fold.group_dim);
  const uint64_t expected_w =
      static_cast<uint64_t>(fold.num_groups) * static_cast<uint64_t>(fold.group_dim);
  const uint64_t max32 = std::numeric_limits<uint32_t>::max();
  if (x.data_shared_ptr() == nullptr || !x.flags().row_contiguous ||
      (x.offset() % 2u) != 0u || x.size() != expected_elems ||
      w.data_shared_ptr() == nullptr || !w.flags().row_contiguous ||
      (w.offset() % 2u) != 0u || w.size() != expected_w ||
      w_one.data_shared_ptr() == nullptr || w_one.has_primitive() ||
      w_one.size() != 1 || w_one.dtype() != bfloat16 ||
      w_one.data<uint16_t>()[0] != 0x3f80u ||
      node.size() != expected_elems || (x.offset() / 2u) > max32 ||
      (w.offset() / 2u) > max32 ||
      (x.offset() / 2u) + expected_elems > max32 ||
      (w.offset() / 2u) + expected_w > max32) {
    return false;
  }
  auto& encoder = get_command_encoder(stream);
  node.set_data(mlx::core::allocator::malloc(node.nbytes()));
  encoder.add_temporary(x);
  encoder.add_temporary(w);
  ComputeParams params{};
  params.count = fold.total_rows * fold.group_dim;
  params.lhs_size = static_cast<uint32_t>(expected_w);
  params.reduce_size = fold.group_dim;
  params.output_size = fold.total_rows;
  params.lhs_offset = static_cast<uint32_t>(x.offset() / 2u);
  params.rhs_offset = static_cast<uint32_t>(w.offset() / 2u);
  params.output_offset = static_cast<uint32_t>(node.offset() / 2u);
  params.matrix_k = fold.num_groups;
  params.flags = 2u;  // 0-ULP intermediate bf16 rounding before weight multiply
  params.alpha = fold.eps;

  ComputeKernel kernel = ComputeKernel::FastRmsNormBF16;
  const auto& dev = encoder.device();
  const auto& caps = dev.capabilities();
  const bool apple_shape_ok =
      (fold.group_dim == 256u || fold.group_dim == 2048u ||
       fold.group_dim == 2560u || fold.group_dim == 4096u) &&
      (fold.group_dim < 2048u || fold.total_rows <= 64u);
  const bool apple_env_ok =
      omarchy::env_str("MLX_OMARCHY_NORM_APPLE") == nullptr ||
      omarchy::env_flag("MLX_OMARCHY_NORM_APPLE");
  const bool apple_2560_ok = fold.group_dim != 2560u ||
      omarchy::env_str("MLX_OMARCHY_NORM_APPLE_2560") == nullptr ||
      omarchy::env_flag("MLX_OMARCHY_NORM_APPLE_2560");
  const bool apple_4096_ok = fold.group_dim != 4096u ||
      omarchy::env_str("MLX_OMARCHY_NORM_APPLE_4096") == nullptr ||
      omarchy::env_flag("MLX_OMARCHY_NORM_APPLE_4096");
  const bool sg_ready =
      (caps.subgroup_size == 32u || caps.subgroup_size_32_wide_admitted ||
       caps.subgroup_size_32_admitted_max_wg >= 256u) &&
      (caps.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0u;
  if (apple_shape_ok && apple_env_ok && apple_2560_ok && apple_4096_ok &&
      sg_ready) {
    kernel = omarchy::env_flag("MLX_OMARCHY_NORM_WG128")
        ? ComputeKernel::FastRmsNormAppleBF16WG128
        : ComputeKernel::FastRmsNormAppleBF16;
    if (omarchy::env_str("MLX_OMARCHY_NORM_VECIO") != nullptr &&
        !omarchy::env_flag("MLX_OMARCHY_NORM_VECIO")) {
      params.flags |= 1u;
    }
  }
  const uint32_t dispatch_groups =
      std::min(params.output_size, kMaxComputeGroupCountX);
  std::array<ComputeBinding, 4> bindings{
      binding(x), binding(w), binding(w), binding(node)};
  encoder.dispatch_compute(kernel, bindings, params, dispatch_groups);
  fold.x = array(0.0f);
  fold.w = array(0.0f);
  fold.w_one = array(0.0f);
  fold.out = array(0.0f);
  fold.replay.clear();
  return true;
}

// Fires the planned MessageGate channel batch at the first pair's pre
// eval: settles sibling message views / weights (later tape slots),
// allocates the five sibling buffers, then records PreDownX3 followed
// by PostX3 so the post reads settled pre outputs in the same batch.
// Returns false on any contract miss; the trigger node and every
// skipped sibling then take the ordinary path.
bool dispatch_inkling_mg_batch(
    array& node,
    InklingMgBatchFold& fold,
    const Stream& stream) {
  auto& encoder = get_command_encoder(stream);
  const auto& caps = encoder.device().capabilities();
  const auto& hw = encoder.device().hardware_capabilities();
  if (!inkling_mg_batch_enabled(caps) ||
      encoder.device().compute().binding_limit() < 18 ||
      (hw.subgroup_size != 32u &&
       hw.subgroup_size_32_admitted_max_wg < 256u) ||
      (hw.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) ==
          0u ||
      hw.max_compute_work_group_invocations < 256u ||
      hw.max_compute_work_group_size[0] < 256u) {
    return false;
  }
  const float eps = fold.plan.eps;
  if (node.data_shared_ptr() != nullptr) {
    return false;
  }
  // The sibling buffers must be unwritten: a nested settle that already
  // ran any of them means their consumers read solo-dispatch data.
  for (int ch = 0; ch < 3; ++ch) {
    if (fold.plan.pre[ch].data_shared_ptr() != nullptr ||
        fold.plan.post[ch].data_shared_ptr() != nullptr) {
      return false;
    }
  }
  // bfs_max_width tape segments can leave producers for later
  // channels unscheduled when the first member evals; settle the
  // missing ancestors directly in dependency order, mirroring the
  // rope-pair ritual.
  auto& es = *eager_state;
  auto in_idx = [](const auto& m, std::uintptr_t id) -> bool {
    return m.find(id) != nullptr;
  };
  auto in_map = [](const auto& m, std::uintptr_t id) -> bool {
    return m.find(id) != m.end();
  };
  // Skip-claimed nodes are dead: the owning fold folds their work into
  // its own dispatch and never writes their buffer. They are descended
  // but never evaled, because the member above them can fire its fold
  // during this settle and that dispatch binds the skip node inputs
  // (weights, indices) as its own arguments.
  auto skip_claimed = [&](std::uintptr_t id) -> bool {
    if (role_prefilter_on &&
        es.role_members.find(id) == nullptr) {
      return false;
    }
    return in_idx(es.res_norm_skip_roles, id) ||
        in_idx(es.rope_norm_skip_roles, id) ||
        in_idx(es.prologue_skip_roles, id) ||
        in_idx(es.prologue_norm_skip_roles, id) ||
        in_idx(es.gdn_ba_skip_roles, id) ||
        in_idx(es.moe_wsum_skip_roles, id) ||
        in_idx(es.moe_router_skip_roles, id) ||
        in_idx(es.geglu_skip_roles, id) ||
        in_idx(es.unit_weight_skip_roles, id) ||
        in_idx(es.test_skip_roles, id) ||
        in_idx(es.gather_swiglu_skip_roles, id) ||
        in_idx(es.gather_fp_swiglu_skip_roles, id) ||
        in_idx(es.gather_fp_combine_skip_roles, id) ||
        in_idx(es.moe_combine_convres_skip_roles, id) ||
        in_idx(es.qmm_convres_skip_roles, id) ||
        in_idx(es.qmm_hc_inject_skip_roles, id) ||
        in_map(es.sdpa_transpose_skip_roles, id) ||
        in_map(es.sdpa_outgate_skip_roles, id) ||
        in_map(es.sdpa_online_rope_skip_roles, id) ||
        in_map(es.sdpa_online_rope_su_roles, id);
  };
  // A node in any claim map belongs to a pending fold plan; detaching
  // it would strip a member of the primitive or inputs that plan
  // replays or binds.
  auto member_claimed = [&](std::uintptr_t id) -> bool {
    if (role_prefilter_on &&
        es.role_members.find(id) == nullptr) {
      return false;
    }
    return es.roles.count(id) != 0 || in_idx(es.gemv_roles, id) ||
        in_idx(es.dense_gemv_roles, id) || in_idx(es.slice_update_roles, id) ||
        in_idx(es.rope_redirect_roles, id) ||
        in_idx(es.reshape_redirect_roles, id) ||
        in_idx(es.rope_pair_roles, id) || in_idx(es.add_norm_roles, id) ||
        in_idx(es.norm_norm_roles, id) || in_idx(es.cast_norm_roles, id) ||
        in_idx(es.norm_add_roles, id) ||
        in_idx(es.rope_norm_roles, id) ||
        in_idx(es.prologue_fold_roles, id) || in_idx(es.gdn_ba_roles, id) ||
        in_idx(es.moe_wsum_roles, id) || in_idx(es.moe_router_roles, id) ||
        in_idx(es.geglu_roles, id) || in_idx(es.gather_swiglu_roles, id) ||
        in_idx(es.gather_fp_swiglu_roles, id) ||
        in_idx(es.gather_fp_combine_roles, id) ||
        in_idx(es.moe_combine_convres_roles, id) ||
        in_idx(es.qmm_convres_roles, id) ||
        in_idx(es.qmm_hc_inject_roles, id) ||
        in_idx(es.norm_apply_producer_roles, id) ||
        in_idx(es.norm_apply_consumer_roles, id) ||
        in_map(es.sdpa_transpose_plans, id) ||
        in_map(es.sdpa_outgate_plans, id) ||
        in_map(es.sdpa_online_rope_roles, id) ||
        in_map(es.inkling_mg_batch_roles, id);
  };
  std::function<bool(const array&)> settle = [&](const array& x) -> bool {
    if (x.data_shared_ptr() != nullptr) {
      return true;
    }
    std::vector<array> order, deferred;
    {
      std::unordered_set<uintptr_t> seen;
      std::vector<std::pair<array, size_t>> stack;
      stack.emplace_back(x, 0);
      while (!stack.empty()) {
        auto& [cur, idx] = stack.back();
        if (idx == 0 &&
            (!seen.insert(cur.id()).second ||
             cur.data_shared_ptr() != nullptr ||
             cur.status() != array::Status::unscheduled)) {
          stack.pop_back();
          continue;
        }
        if (idx < cur.inputs().size()) {
          array in = cur.inputs()[idx];
          ++idx;
          stack.emplace_back(std::move(in), 0);
          continue;
        }
        if (cur.has_primitive()) {
          if (cur.primitive().stream() != stream) {
            return false;
          }
          (skip_claimed(cur.id()) ? deferred : order)
              .push_back(std::move(cur));
        }
        stack.pop_back();
      }
    }
    // A skip-claimed ancestor only gains data when its owner fold
    // fires, and the owner member may sit later in order; run the
    // loop to a fixpoint so dead nodes retry once their owners land.
    // When the owner declined at eval the fixpoint leaves dead
    // members behind, so the deferred nodes get a second fixpoint of
    // ordinary evaluation — the same fallback the folds' own replays
    // use for their claimed sets — before the settle gives up.
    std::vector<array> todo = order;
    for (int round = 0; round < 2; ++round) {
      for (int pass = 0; !todo.empty() && pass < 8; ++pass) {
      std::vector<array> pending;
      pending.reserve(todo.size());
      for (auto& n : todo) {
        if (n.data_shared_ptr() != nullptr ||
            n.status() != array::Status::unscheduled ||
            !n.has_primitive()) {
          continue;
        }
        // A node may not eval while an input is unwritten, except
        // claimed members: their fold dispatch binds plan-recorded
        // inputs, and a failed fold replays the skipped nodes first,
        // so dead skip inputs are safe for them alone.
        const bool n_member = member_claimed(n.id());
        bool inputs_unwritten = false;
        for (const auto& in : n.inputs()) {
          if (in.data_shared_ptr() != nullptr) {
            continue;
          }
          // A member may eval over a dead skip input only when the
          // fold rebinds that node inputs: those must all be resident.
          if (n_member && skip_claimed(in.id())) {
            bool skip_inputs_resident = true;
            for (const auto& sin : in.inputs()) {
              if (sin.data_shared_ptr() == nullptr) {
                skip_inputs_resident = false;
                break;
              }
            }
            if (skip_inputs_resident) {
              continue;
            }
          }
          inputs_unwritten = true;
          break;
        }
        if (inputs_unwritten) {
          pending.push_back(std::move(n));
          continue;
        }
        if (n.primitive().device() == mlx::core::Device::gpu) {
          gpu::eval(n, false);
        } else {
          cpu::eval(n);
        }
        if (n.data_shared_ptr() == nullptr) {
          // A SliceUpdate member can defer when its producers are not
          // resident yet; the pair dispatch writes both buffers, so
          // settle the pair inputs and dispatch it directly instead of
          // re-entering eval on the sibling (which throws while still
          // deferred).
          if (auto su = es.slice_update_roles.find(n.id());
              su != nullptr) {
            auto& pair = es.slice_update_pairs[*su];
            if (pair.state == SliceUpdatePair::State::deferred) {
              bool su_ready = true;
              for (auto& member : pair.nodes) {
                for (const auto& in : member.inputs()) {
                  su_ready = su_ready && settle(in);
                }
              }
              if (su_ready &&
                  dispatch_slice_update_pair(pair.nodes, stream) ==
                      SliceUpdatePairDispatch::done) {
                pair.state = SliceUpdatePair::State::done;
                for (auto& member : pair.nodes) {
                  member.set_status(array::Status::evaluated);
                }
              }
            }
          }
        }
        // A fired SDPA out-gate wrote its tail and leaves the SDPA output
        // unmaterialized by design: a retry would dispatch the plain
        // kernel a second time.
        const auto og = es.sdpa_outgate_plans.find(n.id());
        const bool outgate_fired = og != es.sdpa_outgate_plans.end() &&
            es.sdpa_outgate_folds[og->second].fired;
        if (n.data_shared_ptr() == nullptr && !outgate_fired) {
          pending.push_back(std::move(n));
          continue;
        }
        n.set_status(array::Status::evaluated);
        for (auto& sib : n.siblings()) {
          sib.set_status(array::Status::evaluated);
        }
        if (!n.is_tracer() && !skip_claimed(n.id()) &&
            (!member_claimed(n.id()) ||
             es.detachable_members.count(n.id()))) {
          n.detach();
        }
      }
      todo = std::move(pending);
      }
      if (round == 0 && !deferred.empty() &&
          x.data_shared_ptr() == nullptr) {
        for (auto& d : deferred) {
          todo.push_back(d);
        }
        continue;
      }
      break;
    }
    if (std::any_of(todo.begin(), todo.end(), [](const array& n) {
          return n.data_shared_ptr() == nullptr;
        })) {
      return false;
    }
    return x.data_shared_ptr() != nullptr;
  };
  const auto u32 = [](const array& x) -> std::optional<uint32_t> {
    // offset() is a byte offset; the kernels index in elements.
    if (x.offset() < 0 || x.offset() % x.itemsize() != 0) {
      return std::nullopt;
    }
    const int64_t e = x.offset() / x.itemsize();
    if (e > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
      return std::nullopt;
    }
    return static_cast<uint32_t>(e);
  };
  // h/msg rows must be 4-aligned f32 for the vec4 pre kernel.
  std::array<uint32_t, 3> h_off{};
  std::array<uint32_t, 3> msg_off{};
  std::array<uint32_t, 3> w_off{};
  for (int ch = 0; ch < 3; ++ch) {
    const array& h = fold.plan.pre_in[ch][0];
    const array& msg = fold.plan.pre_in[ch][1];
    const array& w = fold.plan.pre_in[ch][2];
    const array& wf = fold.plan.post_in[ch][1];
    const array& wm = fold.plan.post_in[ch][2];
    if (!settle(h) || !settle(msg) || !settle(w) || !settle(wf) ||
        !settle(wm)) {
      return false;
    }
    // The x3 kernels index each bound range densely; a strided view
    // that merely lands on an aligned offset would read garbage.
    if (!h.flags().row_contiguous || !msg.flags().row_contiguous ||
        !w.flags().row_contiguous || !wf.flags().row_contiguous ||
        !wm.flags().row_contiguous) {
      return false;
    }
    auto ho = u32(h);
    auto mo = u32(msg);
    auto wo = u32(w);
    if (!ho || (*ho & 3u) != 0u || !mo || (*mo & 3u) != 0u || !wo ||
        (*wo & 3u) != 0u || wf.offset() != 0 || wm.offset() != 0) {
      return false;
    }
    h_off[ch] = *ho;
    msg_off[ch] = *mo;
    w_off[ch] = *wo;
  }
  const uint32_t D =
      static_cast<uint32_t>(fold.plan.pre_in[0][0].shape(-1));
  const uint32_t R = static_cast<uint32_t>(
      fold.plan.pre_in[0][2].shape(0));
  for (int ch = 0; ch < 3; ++ch) {
    fold.plan.pre[ch].set_data(
        mlx::core::allocator::malloc(fold.plan.pre[ch].nbytes()));
    fold.plan.post[ch].set_data(
        mlx::core::allocator::malloc(fold.plan.post[ch].nbytes()));
    encoder.add_temporary(fold.plan.pre[ch]);
    encoder.add_temporary(fold.plan.post[ch]);
    encoder.add_temporary(fold.plan.pre_in[ch][0]);
    encoder.add_temporary(fold.plan.pre_in[ch][1]);
    encoder.add_temporary(fold.plan.pre_in[ch][2]);
    encoder.add_temporary(fold.plan.post_in[ch][1]);
    encoder.add_temporary(fold.plan.post_in[ch][2]);
    encoder.add_temporary(fold.plan.post_in[ch][4]);
  }
  {
    omarchy::ComputeParams params;
    params.count = 3u;
    params.matrix_m = R;
    params.matrix_n = D;
    params.alpha = eps;
    for (int ch = 0; ch < 3; ++ch) {
      params.shape[ch] = h_off[ch];
      params.in_strides[ch] = w_off[ch];
      params.out_strides[ch] = msg_off[ch];
    }
    std::array<omarchy::ComputeBinding, 12> bindings{
        binding(fold.plan.pre_in[0][0]),
        binding(fold.plan.pre_in[1][0]),
        binding(fold.plan.pre_in[2][0]),
        binding(fold.plan.pre_in[0][1]),
        binding(fold.plan.pre_in[1][1]),
        binding(fold.plan.pre_in[2][1]),
        binding(fold.plan.pre_in[0][2]),
        binding(fold.plan.pre_in[1][2]),
        binding(fold.plan.pre_in[2][2]),
        binding(fold.plan.pre[0]),
        binding(fold.plan.pre[1]),
        binding(fold.plan.pre[2])};
    encoder.dispatch_compute(
        omarchy::ComputeKernel::InklingMessageGatePreDownX3Sg32BF16,
        bindings,
        params,
        R,
        3u,
        1u);
  }
  {
    omarchy::ComputeParams params;
    params.count = 3u;
    params.matrix_m = D;
    params.matrix_k = R;
    for (int ch = 0; ch < 3; ++ch) {
      params.shape[ch] = h_off[ch];
      params.in_strides[ch] = msg_off[ch];
    }
    std::array<omarchy::ComputeBinding, 18> bindings{
        binding(fold.plan.pre[0]),
        binding(fold.plan.pre[1]),
        binding(fold.plan.pre[2]),
        binding(fold.plan.post_in[0][1]),
        binding(fold.plan.post_in[1][1]),
        binding(fold.plan.post_in[2][1]),
        binding(fold.plan.post_in[0][2]),
        binding(fold.plan.post_in[1][2]),
        binding(fold.plan.post_in[2][2]),
        binding(fold.plan.post_in[0][3]),
        binding(fold.plan.post_in[1][3]),
        binding(fold.plan.post_in[2][3]),
        binding(fold.plan.post_in[0][4]),
        binding(fold.plan.post_in[1][4]),
        binding(fold.plan.post_in[2][4]),
        binding(fold.plan.post[0]),
        binding(fold.plan.post[1]),
        binding(fold.plan.post[2])};
    encoder.dispatch_compute(
        omarchy::ComputeKernel::InklingMessageGatePostX3Sg32F32,
        bindings,
        params,
        (D + 7u) / 8u,
        3u,
        1u);
  }
  fold.state = InklingMgBatchFold::State::done;
  return true;
}

bool dispatch_gdn_eager_conv_fold(
    array& node,
    GdnEagerConvFold& fold,
    const Stream& stream) {
  auto is_dense_ready = [](const array& a) -> bool {
    return a.data_shared_ptr() != nullptr && a.flags().row_contiguous &&
        (a.offset() % a.itemsize()) == 0;
  };
  const array& cs = fold.conv_state;
  const array& qkv = fold.mixed_qkv;
  const array& cw = fold.conv_w;
  const array& a_in = fold.a_in;
  const array& b_in = fold.b_in;
  const array& A_log = fold.A_log;
  const array& dt_bias = fold.dt_bias;
  const array& h0 = fold.h0;
  const array& ng = fold.norm_gate;
  const array& nw = fold.norm_w;
  if (!is_dense_ready(cs) || !is_dense_ready(qkv) || !is_dense_ready(cw) ||
      !is_dense_ready(a_in) || !is_dense_ready(b_in) ||
      !is_dense_ready(A_log) || !is_dense_ready(dt_bias) ||
      !is_dense_ready(h0) || !is_dense_ready(ng) || !is_dense_ready(nw)) {
    return false;
  }
  const uint64_t h0_off = static_cast<uint64_t>(h0.offset() / 4u);
  const uint64_t max32 = std::numeric_limits<uint32_t>::max();
  if ((h0_off % 4u) != 0u || h0_off > max32) {
    return false;
  }
  auto& encoder = get_command_encoder(stream);
  const auto& caps = encoder.device().capabilities();
  if (!caps.storage_buffer_16bit_access || !caps.shader_int16 ||
      (caps.subgroup_size != 32u &&
       caps.subgroup_size_32_admitted_max_wg < 256u) ||
      (caps.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) == 0u ||
      caps.max_compute_work_group_invocations < 256u ||
      caps.max_compute_work_group_size[0] < 256u ||
      encoder.device().compute().binding_limit() < 8u) {
    return false;
  }
  constexpr VkSubgroupFeatureFlags kGdnSgOps =
      VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
      VK_SUBGROUP_FEATURE_SHUFFLE_BIT |
      VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT;
  if ((caps.subgroup_size != 32u &&
       caps.subgroup_size_32_admitted_max_wg < 1024u) ||
      (caps.subgroup_operations & kGdnSgOps) != kGdnSgOps ||
      caps.max_compute_work_group_invocations < 1024u ||
      caps.max_compute_work_group_size[0] < 1024u ||
      encoder.device().compute().binding_limit() < 13u) {
    return false;
  }

  node.set_data(mlx::core::allocator::malloc(node.nbytes()));
  array& hf = fold.hf_out;
  hf.set_data(mlx::core::allocator::malloc(hf.nbytes()));
  array cso_tmp(
      Shape{1, 3, static_cast<int>(fold.conv_dim)}, bfloat16, nullptr, {});
  array& cso = fold.conv_state_out ? *fold.conv_state_out : cso_tmp;
  cso.set_data(mlx::core::allocator::malloc(cso.nbytes()));

  encoder.add_temporary(cs);
  encoder.add_temporary(qkv);
  encoder.add_temporary(cw);
  encoder.add_temporary(a_in);
  encoder.add_temporary(b_in);
  encoder.add_temporary(A_log);
  encoder.add_temporary(dt_bias);
  encoder.add_temporary(h0);
  encoder.add_temporary(ng);
  encoder.add_temporary(nw);
  encoder.add_temporary(hf);
  encoder.add_temporary(cso);

  ComputeParams params{};
  params.count = 128u;
  params.operation = 4u;
  params.lhs_size = 3u;
  params.rhs_size = fold.key_dim;
  params.reduce_size = fold.conv_dim;
  params.output_size = static_cast<uint32_t>(nw.offset() / 2u);
  params.lhs_offset = static_cast<uint32_t>(cs.offset() / 2u);
  params.rhs_offset = static_cast<uint32_t>(qkv.offset() / 2u);
  params.output_offset = static_cast<uint32_t>(node.offset() / 2u);
  params.aux_size = static_cast<uint32_t>(cw.offset() / 2u);
  params.aux_offset = static_cast<uint32_t>(b_in.offset() / 2u);
  params.matrix_m = 128u;
  params.matrix_n = 128u;
  params.matrix_k = fold.hv;
  params.flags = 8u | (fold.a_log_f32 ? 512u : 0u) |
      (fold.sigmoid_gate ? 1024u : 0u);
  params.alpha = fold.norm_eps;
  params.dims = 1u;
  params.shape[0] = static_cast<uint32_t>(a_in.offset() / 2u);
  params.shape[1] = static_cast<uint32_t>(h0_off);
  params.shape[2] = static_cast<uint32_t>(hf.offset() / 4u);
  params.shape[3] = static_cast<uint32_t>(ng.offset() / 2u);
  params.in_strides[0] = static_cast<uint32_t>(
      (A_log.offset() / A_log.itemsize()) * (fold.a_log_f32 ? 2u : 1u));
  params.in_strides[1] = static_cast<uint32_t>(dt_bias.offset() / 2u);
  params.in_strides[2] = fold.hv;
  params.in_strides[3] = (fold.hk == fold.hv) ? 0u : fold.hk;
  params.out_strides[0] = static_cast<uint32_t>(cso.offset() / 2u);
  params.out_strides[1] = std::bit_cast<uint32_t>(fold.qk_eps);
  params.out_strides[2] = std::bit_cast<uint32_t>(fold.qk_scale_q);
  params.out_strides[3] = std::bit_cast<uint32_t>(fold.qk_scale_k);

  std::array<ComputeBinding, 13> bindings{
      binding(cs),
      binding(qkv),
      binding(cw),
      binding(a_in),
      binding(b_in),
      binding(h0),
      binding(node),
      binding(hf),
      binding(A_log),
      binding(dt_bias),
      binding(cso),
      binding(ng),
      binding(nw)};
  const bool pow2_heads =
      fold.hv > 0u && (fold.hv & (fold.hv - 1u)) == 0u &&
      fold.hk > 0u && (fold.hk & (fold.hk - 1u)) == 0u;
  const ComputeKernel gdn_conv_kernel = pow2_heads
      ? ComputeKernel::GatedDeltaDecodeConvNormBF16Sg32Fast
      : ComputeKernel::GatedDeltaDecodeConvNormBF16Sg32;
  encoder.dispatch_compute(
      gdn_conv_kernel,
      bindings,
      params,
      fold.hv,
      1u,
      1u);

  fold.y_out = array(0.0f);
  fold.hf_out = array(0.0f);
  fold.conv_state_out.reset();
  fold.conv_state = array(0.0f);
  fold.mixed_qkv = array(0.0f);
  fold.conv_w = array(0.0f);
  fold.a_in = array(0.0f);
  fold.b_in = array(0.0f);
  fold.A_log = array(0.0f);
  fold.dt_bias = array(0.0f);
  fold.h0 = array(0.0f);
  fold.norm_gate = array(0.0f);
  fold.norm_w = array(0.0f);
  fold.pre_replay.clear();
  fold.post_skips.clear();
  return true;
}



bool fusion_claimed(std::uintptr_t node_id) {
  return eager_state != nullptr &&
      eager_state->role_members.find(node_id) != nullptr;
}

bool try_eval_eager_fusion(array& node, const Stream& stream) {
  static const bool fold_timing =
      omarchy::env_str("MLX_OMARCHY_FOLD_TIMING") != nullptr;
  struct DispatchTimer {
    bool on;
    std::chrono::steady_clock::time_point t0;
    explicit DispatchTimer(bool enabled)
        : on(enabled),
          t0(enabled ? std::chrono::steady_clock::now()
                     : std::chrono::steady_clock::time_point{}) {}
    ~DispatchTimer() {
      if (on) {
        eager_dispatch_us +=
            std::chrono::duration<double, std::micro>(
                std::chrono::steady_clock::now() - t0)
                .count();
        ++eager_dispatch_calls;
      }
    }
  } dispatch_timer(fold_timing);
  if (!eager_state) {
    return false;
  }
  eager_state->release_completed();
  if (role_prefilter_on &&
      eager_state->role_members.find(node.id()) == nullptr) {
    return false;
  }
  // Replay one fold step whose node the skip path already detached:
  // eval into a fresh output carrying the primitive, then share the
  // buffer back so the tape node feeds its consumers.
  auto replay_step = [](omarchy::CommandEncoder& encoder, auto& step) {
    for (const auto& input : step.inputs) {
      encoder.add_temporary(input);
    }
    array tmp(
        step.node.shape(), step.node.dtype(), step.prim, {});
    std::vector<array> outs{tmp};
    step.prim->eval_gpu(step.inputs, outs);
    step.node.copy_shared_buffer(tmp);
    encoder.add_temporary(step.node);
  };
  if (eager_state->chain_dead_casts.find(node.id()) != nullptr) {
    return true;
  }
  if (auto skip = eager_state->res_norm_skip_roles.find(node.id());
      skip != nullptr) {
    return eager_state->gemv_groups[*skip].res_norm_done;
  }
  if (auto skip = eager_state->gdn_ba_skip_roles.find(node.id());
      skip != nullptr) {
    return eager_state->gdn_ba_folds[*skip].state !=
        GdnInProjBaFold::State::failed;
  }
  if (auto skip = eager_state->moe_wsum_skip_roles.find(node.id());
      skip != nullptr) {
    return eager_state->moe_wsum_folds[*skip].state !=
        MoeWeightedSumFold::State::failed;
  }
  if (auto mit = eager_state->moe_wsum_roles.find(node.id());
      mit != nullptr) {
    auto& fold = eager_state->moe_wsum_folds[*mit];
    if (fold.state == MoeWeightedSumFold::State::done) {
      return true;
    }
    if (fold.state == MoeWeightedSumFold::State::failed) {
      return false;
    }
    if (dispatch_moe_weighted_sum_fold(node, fold, stream)) {
      fold.state = MoeWeightedSumFold::State::done;
      return true;
    }
    fold.state = MoeWeightedSumFold::State::failed;
    auto& encoder = get_command_encoder(stream);
    for (auto& step : fold.replay) {
      replay_step(encoder, step);
    }
    fold.replay.clear();
    return false;
  }
  if (auto skip = eager_state->gather_swiglu_skip_roles.find(node.id());
      skip != nullptr) {
    return eager_state->gather_swiglu_folds[*skip].state !=
        GatherQmmSwigluFold::State::failed;
  }
  if (auto git = eager_state->gather_swiglu_roles.find(node.id());
      git != nullptr) {
    auto& fold = eager_state->gather_swiglu_folds[*git];
    if (fold.state == GatherQmmSwigluFold::State::done) {
      return true;
    }
    if (fold.state == GatherQmmSwigluFold::State::failed) {
      return false;
    }
    if (dispatch_gather_qmm_swiglu_fold(node, fold, stream)) {
      fold.state = GatherQmmSwigluFold::State::done;
      const array released(0.0f);
      fold.out = released;
      fold.x = released;
      fold.gate_w = released;
      fold.gate_s = released;
      fold.gate_b = released;
      fold.up_w = released;
      fold.up_s = released;
      fold.up_b = released;
      fold.lhs.reset();
      fold.rhs.reset();
      fold.replay.clear();
      return true;
    }
    fold.state = GatherQmmSwigluFold::State::failed;
    auto& encoder = get_command_encoder(stream);
    for (auto& step : fold.replay) {
      replay_step(encoder, step);
    }
    fold.replay.clear();
    return false;
  }
  if (auto skip = eager_state->moe_router_skip_roles.find(node.id());
      skip != nullptr) {
    return eager_state->moe_router_folds[*skip].state !=
        MoeRouterFold::State::failed;
  }
  if (auto rit = eager_state->moe_router_roles.find(node.id());
      rit != nullptr) {
    auto& fold = eager_state->moe_router_folds[*rit];
    if (fold.state == MoeRouterFold::State::done) {
      return true;
    }
    if (fold.state == MoeRouterFold::State::failed) {
      return false;
    }
    if (dispatch_moe_router_fold(node, fold, stream)) {
      fold.state = MoeRouterFold::State::done;
      return true;
    }
    fold.state = MoeRouterFold::State::failed;
    auto& encoder = get_command_encoder(stream);
    for (auto& step : fold.pre_replay) {
      replay_step(encoder, step);
    }
    fold.pre_replay.clear();
    fold.post_skips.clear();
    return false;
  }
  if (auto skip = eager_state->geglu_skip_roles.find(node.id());
      skip != nullptr) {
    return eager_state->geglu_folds[*skip].state != GegluFold::State::failed;
  }
  if (auto git = eager_state->geglu_roles.find(node.id()); git != nullptr) {
    auto& fold = eager_state->geglu_folds[*git];
    if (fold.state == GegluFold::State::done) {
      return true;
    }
    if (fold.state == GegluFold::State::failed) {
      return false;
    }
    if (dispatch_geglu_fold(node, fold, stream)) {
      fold.state = GegluFold::State::done;
      return true;
    }
    fold.state = GegluFold::State::failed;
    auto& encoder = get_command_encoder(stream);
    for (auto& step : fold.replay) {
      replay_step(encoder, step);
    }
    fold.replay.clear();
    return false;
  }
  if (auto skip = eager_state->unit_weight_skip_roles.find(node.id());
      skip != nullptr) {
    return eager_state->unit_weight_folds[*skip].state !=
        UnitWeightFold::State::replayed;
  }
  if (eager_state->router_bf16w_roles.size() != 0) {
    if (auto rit = eager_state->router_bf16w_roles.find(node.id());
        rit != nullptr) {
      const uint32_t tag = *rit;
      const uint32_t idx = tag & EagerFusionState::kRouterBf16wIdxMask;
      auto& fold = eager_state->router_bf16w_folds[idx];
      if ((tag & EagerFusionState::kRouterBf16wFireBit) == 0u) {
        return fold.state != Bf16RouterMatmulFold::State::failed;
      }
      if (fold.state == Bf16RouterMatmulFold::State::done) {
        return true;
      }
      if (fold.state == Bf16RouterMatmulFold::State::failed) {
        return false;
      }
      if (dispatch_bf16_router_matmul_fold(node, fold, stream)) {
        fold.state = Bf16RouterMatmulFold::State::done;
        return true;
      }
      fold.state = Bf16RouterMatmulFold::State::failed;
      auto& encoder = get_command_encoder(stream);
      for (auto& step : fold.replay) {
        replay_step(encoder, step);
      }
      fold.replay.clear();
      return false;
    }
  }
  if (auto skip = eager_state->gather_fp_swiglu_skip_roles.find(node.id());
      skip != nullptr) {
    return eager_state->gather_fp_swiglu_folds[*skip].state !=
        GatherFpSwigluFold::State::failed;
  }
  if (auto git = eager_state->gather_fp_swiglu_roles.find(node.id());
      git != nullptr) {
    auto& fold = eager_state->gather_fp_swiglu_folds[*git];
    if (fold.state == GatherFpSwigluFold::State::done) {
      return true;
    }
    if (fold.state == GatherFpSwigluFold::State::failed) {
      return false;
    }
    if (fold.gather_prim &&
        dispatch_gather_qmm_fp_swiglu(
            *fold.gather_prim,
            fold.gather_inputs,
            fold.gather_node.dtype(),
            node,
            fold.gate_cap,
            fold.up_cap,
            stream)) {
      fold.state = GatherFpSwigluFold::State::done;
      return true;
    }
    fold.state = GatherFpSwigluFold::State::failed;
    auto& encoder = get_command_encoder(stream);
    for (const auto& input : fold.gather_inputs) {
      encoder.add_temporary(input);
    }
    // The skip path already detached gather_node; eval the replay into
    // a fresh output and share the buffer back (same contract as the
    // gather_wsum replay below).
    array tmp(
        fold.gather_node.shape(),
        fold.gather_node.dtype(),
        fold.gather_prim,
        {});
    std::vector<array> g_outs{tmp};
    fold.gather_prim->eval_gpu(fold.gather_inputs, g_outs);
    fold.gather_node.copy_shared_buffer(tmp);
    encoder.add_temporary(fold.gather_node);
    return false;
  }
  if (auto skip = eager_state->gather_fp_combine_skip_roles.find(node.id());
      skip != nullptr) {
    return eager_state->gather_fp_combine_folds[*skip].state !=
        GatherFpCombineFold::State::failed;
  }
  if (auto cit = eager_state->gather_fp_combine_roles.find(node.id());
      cit != nullptr) {
    auto& fold = eager_state->gather_fp_combine_folds[*cit];
    if (fold.state == GatherFpCombineFold::State::done) {
      return true;
    }
    if (fold.state == GatherFpCombineFold::State::failed) {
      return false;
    }
    if (fold.gather_prim &&
        dispatch_gather_qmm_fp_combine(
            *fold.gather_prim,
            fold.gather_inputs,
            fold.gather_node.dtype(),
            node,
            fold.wt,
            stream)) {
      fold.state = GatherFpCombineFold::State::done;
      return true;
    }
    fold.state = GatherFpCombineFold::State::failed;
    auto& encoder = get_command_encoder(stream);
    for (const auto& input : fold.gather_inputs) {
      encoder.add_temporary(input);
    }
    // The skip path already detached gather_node; eval the replay into
    // a fresh output and share the buffer back (same contract as the
    // gather_wsum replay below).
    array tmp(
        fold.gather_node.shape(),
        fold.gather_node.dtype(),
        fold.gather_prim,
        {});
    std::vector<array> g_outs{tmp};
    fold.gather_prim->eval_gpu(fold.gather_inputs, g_outs);
    fold.gather_node.copy_shared_buffer(tmp);
    encoder.add_temporary(fold.gather_node);
    // The skipped view nodes between the gather and the combine replay
    // in producer order so the combine's real input materializes.
    for (auto& step : fold.extra_replay) {
      for (const auto& input : step.inputs) {
        encoder.add_temporary(input);
      }
      array step_tmp(step.node.shape(), step.node.dtype(), step.prim, {});
      std::vector<array> step_outs{step_tmp};
      step.prim->eval_gpu(step.inputs, step_outs);
      step.node.copy_shared_buffer(step_tmp);
      encoder.add_temporary(step.node);
    }
    fold.extra_replay.clear();
    return false;
  }
  if (auto skip = eager_state->moe_combine_convres_skip_roles.find(node.id());
      skip != nullptr) {
    return eager_state->moe_combine_convres_folds[*skip].state !=
        MoeCombineConvResFold::State::failed;
  }
  if (auto cit = eager_state->moe_combine_convres_roles.find(node.id());
      cit != nullptr) {
    auto& fold = eager_state->moe_combine_convres_folds[*cit];
    NormApplyFold* na = nullptr;
    if (auto nit = eager_state->norm_apply_producer_roles.find(node.id());
        nit != nullptr) {
      na = &eager_state->norm_apply_folds[*nit];
    }
    if (fold.state == MoeCombineConvResFold::State::done) {
      return true;
    }
    if (fold.state == MoeCombineConvResFold::State::failed) {
      return na != nullptr && na->produced;
    }
    auto& encoder = get_command_encoder(stream);
    // The skipped combine's inputs are operands of whichever dispatch
    // runs below, and no eval pins them as its inputs.
    for (const auto& input : fold.combine_inputs) {
      encoder.add_temporary(input);
    }
    auto outputs = node.outputs();
    if (!fold.gather_steps.empty()) {
      const auto& gather = fold.gather_steps.front();
      for (const auto& input : gather.inputs) {
        encoder.add_temporary(input);
      }
      // The planner admits the gather only where the NormApply fold owns
      // the conv-res, since its consumer forms the RMS partials.
      if (na != nullptr && gather.prim && fold.combine_inputs.size() == 2 &&
          dispatch_gather_post_mlp_conv_res(
              *gather.prim,
              gather.inputs,
              node.primitive(),
              node.inputs(),
              outputs,
              fold.combine_inputs[1],
              na->deferral)) {
        na->produced = true;
        fold.state = MoeCombineConvResFold::State::done;
        fold.combine_inputs.clear();
        fold.gather_steps.clear();
        return true;
      }
      // The skip path passed the gather and its views; eval them in
      // producer order into fresh outputs and share the buffers back, so
      // the combine's expert rows exist.
      for (auto& step : fold.gather_steps) {
        array tmp(step.node.shape(), step.node.dtype(), step.prim, {});
        std::vector<array> outs{tmp};
        step.prim->eval_gpu(step.inputs, outs);
        step.node.copy_shared_buffer(tmp);
        encoder.add_temporary(step.node);
      }
      fold.gather_steps.clear();
    }
    if (fold.combine_prim && fold.combine_inputs.size() == 2 &&
        dispatch_inkling_post_mlp_conv_res_combine(
            node.primitive(),
            node.inputs(),
            outputs,
            fold.combine_inputs[0],
            fold.combine_inputs[1],
            na != nullptr ? &na->deferral : nullptr)) {
      if (na != nullptr) {
        na->produced = true;
      }
      fold.state = MoeCombineConvResFold::State::done;
      fold.combine_inputs.clear();
      return true;
    }
    fold.state = MoeCombineConvResFold::State::failed;
    // The skip path passed the combine node; eval it into a fresh output
    // and share the buffer back so the conv-res reads its x.
    array tmp(
        fold.combine_node.shape(),
        fold.combine_node.dtype(),
        fold.combine_prim,
        {});
    std::vector<array> c_outs{tmp};
    fold.combine_prim->eval_gpu(fold.combine_inputs, c_outs);
    fold.combine_node.copy_shared_buffer(tmp);
    encoder.add_temporary(fold.combine_node);
    fold.combine_inputs.clear();
    if (na != nullptr) {
      dispatch_inkling_conv_norm(
          node.primitive(), node.inputs(), outputs, na->deferral);
      na->produced = true;
      return true;
    }
    return false;
  }
  if (auto skip = eager_state->qmm_hc_inject_skip_roles.find(node.id());
      skip != nullptr) {
    return eager_state->qmm_hc_inject_folds[*skip].state !=
        QmmHcInjectFold::State::failed;
  }
  if (auto iit = eager_state->qmm_hc_inject_roles.find(node.id());
      iit != nullptr) {
    auto& fold = eager_state->qmm_hc_inject_folds[*iit];
    if (fold.state != QmmHcInjectFold::State::pending) {
      return fold.state == QmmHcInjectFold::State::done;
    }
    auto& encoder = get_command_encoder(stream);
    // The skipped projection's inputs are operands of whichever dispatch
    // runs below, and no eval pins them as its inputs.
    for (const auto& input : fold.qmm_inputs) {
      encoder.add_temporary(input);
    }
    if (fold.qmm_prim &&
        dispatch_qmm_hc_inject(
            *fold.qmm_prim, fold.qmm_inputs, node.primitive(), node.inputs(),
            node)) {
      fold.state = QmmHcInjectFold::State::done;
      fold.qmm_inputs.clear();
      return true;
    }
    fold.state = QmmHcInjectFold::State::failed;
    // The skip path passed the projection; eval it into a fresh output and
    // share the buffer back so HcInject's own eval reads its x.
    array tmp(fold.qmm_node.shape(), fold.qmm_node.dtype(), fold.qmm_prim, {});
    std::vector<array> q_outs{tmp};
    fold.qmm_prim->eval_gpu(fold.qmm_inputs, q_outs);
    fold.qmm_node.copy_shared_buffer(tmp);
    encoder.add_temporary(fold.qmm_node);
    fold.qmm_inputs.clear();
    return false;
  }
  if (auto skip = eager_state->qmm_convres_skip_roles.find(node.id());
      skip != nullptr) {
    return eager_state->qmm_convres_folds[*skip].state !=
        QmmConvResFold::State::failed;
  }
  if (auto cit = eager_state->qmm_convres_roles.find(node.id());
      cit != nullptr) {
    auto& fold = eager_state->qmm_convres_folds[*cit];
    // The planner admits only a conv-norm the NormApply fold owns.
    auto& na = eager_state->norm_apply_folds
        [*eager_state->norm_apply_producer_roles.find(node.id())];
    if (fold.state == QmmConvResFold::State::done) {
      return true;
    }
    if (fold.state == QmmConvResFold::State::failed) {
      return na.produced;
    }
    auto& encoder = get_command_encoder(stream);
    // The skipped o_proj's inputs are operands of whichever dispatch runs
    // below, and no eval pins them as its inputs.
    for (const auto& input : fold.qmm_inputs) {
      encoder.add_temporary(input);
    }
    auto outputs = node.outputs();
    if (fold.qmm_prim &&
        dispatch_qmm_post_attn_conv_norm(
            *fold.qmm_prim, fold.qmm_inputs, node.primitive(), node.inputs(),
            outputs, na.deferral)) {
      na.produced = true;
      fold.state = QmmConvResFold::State::done;
      fold.qmm_inputs.clear();
      return true;
    }
    fold.state = QmmConvResFold::State::failed;
    // The skip path passed the o_proj node; eval it into a fresh output and
    // share the buffer back so the conv-norm reads its x.
    array tmp(fold.qmm_node.shape(), fold.qmm_node.dtype(), fold.qmm_prim, {});
    std::vector<array> q_outs{tmp};
    fold.qmm_prim->eval_gpu(fold.qmm_inputs, q_outs);
    fold.qmm_node.copy_shared_buffer(tmp);
    encoder.add_temporary(fold.qmm_node);
    fold.qmm_inputs.clear();
    dispatch_inkling_conv_norm(
        node.primitive(), node.inputs(), outputs, na.deferral);
    na.produced = true;
    return true;
  }
  if (auto pit = eager_state->norm_apply_producer_roles.find(node.id());
      pit != nullptr) {
    auto& fold = eager_state->norm_apply_folds[*pit];
    if (!fold.produced) {
      auto outputs = node.outputs();
      dispatch_inkling_conv_norm(
          node.primitive(), node.inputs(), outputs, fold.deferral);
      fold.produced = true;
    }
    return true;
  }
  if (auto cit = eager_state->norm_apply_consumer_roles.find(node.id());
      cit != nullptr) {
    auto& fold = eager_state->norm_apply_folds[*cit];
    if (!fold.deferral.partials && !fold.deferral.recompute) {
      return false;
    }
    auto outputs = node.outputs();
    dispatch_depth_attention_apply_fold(
        node.primitive(), node.inputs(), outputs, fold.deferral);
    fold.deferral.partials.reset();
    fold.deferral.recompute = false;
    return true;
  }
  if (eager_state->gather_wsum_roles.size() != 0) {
    if (auto git = eager_state->gather_wsum_roles.find(node.id());
        git != nullptr) {
      const uint32_t tag = *git;
      const uint32_t idx = tag & EagerFusionState::kGatherWsumIdxMask;
      auto& fold = eager_state->gather_wsum_folds[idx];
      if ((tag & EagerFusionState::kGatherWsumFireBit) == 0u) {
        return fold.state != GatherQmmWsumFold::State::failed;
      }
      if (fold.state == GatherQmmWsumFold::State::done) {
        return true;
      }
      if (fold.state == GatherQmmWsumFold::State::failed) {
        return false;
      }
      if (dispatch_gather_qmm_wsum_fold(node, fold, stream)) {
        fold.state = GatherQmmWsumFold::State::done;
        return true;
      }
      fold.state = GatherQmmWsumFold::State::failed;
      auto& encoder = get_command_encoder(stream);
      for (auto& step : fold.replay) {
        for (const auto& input : step.inputs) {
          encoder.add_temporary(input);
        }
        array tmp(step.node.shape(), step.node.dtype(), step.prim, {});
        std::vector<array> outs{tmp};
        step.prim->eval_gpu(step.inputs, outs);
        step.node.copy_shared_buffer(tmp);
        encoder.add_temporary(step.node);
      }
      fold.replay.clear();
      return false;
    }
  }
  if (eager_state->grouped_rms_roles.size() != 0) {
    if (auto grit = eager_state->grouped_rms_roles.find(node.id());
        grit != nullptr) {
      const uint32_t tag = *grit;
      const uint32_t idx = tag & EagerFusionState::kGroupedRmsIdxMask;
      auto& fold = eager_state->grouped_rms_folds[idx];
      if ((tag & EagerFusionState::kGroupedRmsFireBit) == 0u) {
        return fold.state != EagerFusionState::GroupedRmsNormFold::State::failed;
      }
      if (fold.state == EagerFusionState::GroupedRmsNormFold::State::done) {
        return true;
      }
      if (fold.state == EagerFusionState::GroupedRmsNormFold::State::failed) {
        return false;
      }
      if (dispatch_grouped_rms_norm_fold(node, fold, stream)) {
        fold.state = EagerFusionState::GroupedRmsNormFold::State::done;
        return true;
      }
      fold.state = EagerFusionState::GroupedRmsNormFold::State::failed;
      auto& encoder = get_command_encoder(stream);
      for (auto& step : fold.replay) {
        replay_step(encoder, step);
      }
      fold.replay.clear();
      return false;
    }
  }
  if (auto skip = eager_state->norm_gated_skip_roles.find(node.id());
      skip != nullptr) {
    return eager_state->norm_gated_folds[*skip].state !=
        NormGatedFold::State::failed;
  }
  if (auto ngit = eager_state->norm_gated_roles.find(node.id());
      ngit != nullptr) {
    auto& fold = eager_state->norm_gated_folds[*ngit];
    if (fold.state == NormGatedFold::State::done) {
      return true;
    }
    if (fold.state == NormGatedFold::State::failed) {
      return false;
    }
    if (dispatch_norm_gated_bf16(
            fold.x,
            fold.w,
            fold.gate,
            node,
            fold.eps,
            fold.sigmoid_only,
            stream)) {
      fold.state = NormGatedFold::State::done;
      fold.x = array(0.0f);
      fold.w = array(0.0f);
      fold.gate = array(0.0f);
      fold.out = array(0.0f);
      fold.replay.clear();
      return true;
    }
    fold.state = NormGatedFold::State::failed;
    auto& encoder = get_command_encoder(stream);
    for (auto& step : fold.replay) {
      replay_step(encoder, step);
    }
    fold.replay.clear();
    return false;
  }
  if (auto skip = eager_state->gdn_conv_skip_roles.find(node.id());
      skip != nullptr) {
    return eager_state->gdn_conv_folds[*skip].state !=
        GdnEagerConvFold::State::failed;
  }
  if (auto gcit = eager_state->gdn_conv_roles.find(node.id());
      gcit != nullptr) {
    auto& fold = eager_state->gdn_conv_folds[*gcit];
    if (fold.state == GdnEagerConvFold::State::done) {
      return true;
    }
    if (fold.state == GdnEagerConvFold::State::failed) {
      return false;
    }
    if (dispatch_gdn_eager_conv_fold(node, fold, stream)) {
      fold.state = GdnEagerConvFold::State::done;
      return true;
    }
    fold.state = GdnEagerConvFold::State::failed;
    auto& encoder = get_command_encoder(stream);
    for (auto& step : fold.pre_replay) {
      if (step.node.siblings().empty()) {
        replay_step(encoder, step);
      } else {
        for (const auto& input : step.inputs) {
          encoder.add_temporary(input);
        }
        array tmp(
            step.node.shape(), step.node.dtype(), step.prim, {});
        std::vector<array> outs(1 + step.node.siblings().size(), array(false));
        outs[step.node.sibling_position()] = tmp;
        for (const auto& sib : step.node.siblings()) {
          outs[sib.sibling_position()] = sib;
        }
        step.prim->eval_gpu(step.inputs, outs);
        step.node.copy_shared_buffer(tmp);
        encoder.add_temporary(step.node);
      }
    }
    fold.pre_replay.clear();
    fold.post_skips.clear();
    return false;
  }
  if (auto skip = eager_state->sdpa_transpose_skip_roles.find(node.id());
      skip != eager_state->sdpa_transpose_skip_roles.end()) {
    return eager_state->sdpa_transpose_folds[skip->second].fired;
  }
  if (auto skip = eager_state->sdpa_outgate_skip_roles.find(node.id());
      skip != eager_state->sdpa_outgate_skip_roles.end()) {
    return eager_state->sdpa_outgate_folds[skip->second].fired;
  }
  if (auto role = eager_state->inkling_mg_batch_roles.find(node.id());
      role != eager_state->inkling_mg_batch_roles.end()) {
    auto& fold = eager_state->inkling_mg_batch_folds[role->second];
    // Whichever of the six members evals first fires both x3 kernels;
    // a dispatching marker stops a nested settle from re-entering, and
    // a failed dispatch leaves every member on the ordinary path.
    if (fold.state == InklingMgBatchFold::State::done) {
      return true;
    }
    if (fold.state != InklingMgBatchFold::State::pending) {
      return false;
    }
    fold.state = InklingMgBatchFold::State::dispatching;
    const bool fired = dispatch_inkling_mg_batch(node, fold, stream);
    fold.state = fired ? InklingMgBatchFold::State::done
                       : InklingMgBatchFold::State::failed;
    return fired;
  }
  if (auto skip = eager_state->prologue_norm_skip_roles.find(node.id());
      skip != nullptr) {
    return eager_state->prologue_folds[*skip].norm_done;
  }
  if (auto skip = eager_state->prologue_skip_roles.find(node.id());
      skip != nullptr) {
    // The fold's dispatch owns this node while pending or done; on a
    // failed fold the fire arm replays every skipped node before the
    // dequantize runs, so nothing ever falls through unwritten.
    return eager_state->prologue_folds[*skip].state !=
        PrologueFold::State::failed;
  }
  if (auto fit = eager_state->prologue_fold_roles.find(node.id());
      fit != nullptr) {
    auto& fold = eager_state->prologue_folds[*fit];
    if (fold.state == PrologueFold::State::done) {
      return true;
    }
    if (fold.state == PrologueFold::State::failed) {
      return false;
    }
    if (fold.quant.status() == array::Status::evaluated &&
        fold.quant.data_shared_ptr() != nullptr) {
      // A nested settle scope already fired this fold; re-dispatching
      // would only rewrite the output.
      fold.state = PrologueFold::State::done;
      return true;
    }
    fold.state = dispatch_prologue_fold(node, fold, stream)
        ? PrologueFold::State::done
        : PrologueFold::State::failed;
    if (fold.state == PrologueFold::State::failed) {
      // Replay the skipped gathers and views in dependency order so
      // the ordinary dequantize path below reads settled inputs.
      auto& encoder = get_command_encoder(stream);
      for (auto& step : fold.replay) {
        replay_step(encoder, step);
      }
      return false;
    }
    return true;
  }
  if (auto skip = eager_state->rope_norm_skip_roles.find(node.id());
      skip != nullptr) {
    // The rope-side fold owns this norm's dispatch; a failed fold runs
    // it in place from the rope arm below, so skip only while the fold
    // can still fire.
    return eager_state->rope_norms[*skip].state !=
        RopeNormFold::State::failed;
  }
  if (auto sr_skip = eager_state->sdpa_online_rope_skip_roles.find(node.id());
      sr_skip != eager_state->sdpa_online_rope_skip_roles.end()) {
    auto& plan = eager_state->sdpa_online_rope_plans[sr_skip->second];
    if (plan.state != SdpaOnlineRopePlan::State::failed ||
        node.data_shared_ptr() != nullptr) {
      if (node.id() == plan.q_rope.id()) {
        plan.q_skipped = true;
      } else if (node.id() == plan.k_rope.id()) {
        plan.k_skipped = true;
      }
      return true;
    }
  }
  if (auto sr_su = eager_state->sdpa_online_rope_su_roles.find(node.id());
      sr_su != eager_state->sdpa_online_rope_su_roles.end()) {
    auto& plan = eager_state->sdpa_online_rope_plans[sr_su->second];
    auto& su_pair = eager_state->slice_update_pairs[plan.pair_index];
    const bool su_keys_only =
        su_pair.direct && !su_pair.windows[1].has_value();
    const bool su_is_keys = su_pair.windows[0].has_value() &&
        node.id() == su_pair.windows[0]->node.id();
    if (su_keys_only && !su_is_keys) {
      // Values member of a keys-only pair: no window to bind; the node
      // takes the ordinary SliceUpdate path.
      return false;
    }
    if (plan.state == SdpaOnlineRopePlan::State::k_bound ||
        plan.state == SdpaOnlineRopePlan::State::done) {
      return true;
    }
    if (plan.state == SdpaOnlineRopePlan::State::pending) {
      auto& pair = eager_state->slice_update_pairs[plan.pair_index];
      // Only check KV-window readiness here; q_raw/k_raw may live on sibling
      // tape branches not yet evaluated when v_su or k_su is visited. Their
      // buffers and head strides are validated at SDPA time in
      // find_sdpa_online_rope(). A keys-only pair has no values window or
      // producer commit to wait for.
      if (pair.direct && (pair.values_committed || su_keys_only) &&
          pair.windows[0].has_value() &&
          (su_keys_only ||
           (pair.windows[1].has_value() &&
            pair.windows[1]->node.data_shared_ptr() != nullptr)) &&
          pair.windows[0]->base.data_shared_ptr() != nullptr) {
        auto& win = *pair.windows[0];
        bind_kv_window_storage(win, stream);
        win.prebound = true;
        pair.state = SliceUpdatePair::State::done;
        plan.state = SdpaOnlineRopePlan::State::k_bound;
        return true;
      }
      // Runtime refusal before binding k_su: only replay ropes that were
      // already skipped (so their inputs are guaranteed evaluated); unvisited
      // ropes will execute normally when reached on the tape.
      plan.state = SdpaOnlineRopePlan::State::failed;
      pair.direct = false;
      pair.state = SliceUpdatePair::State::pending;
      if (plan.q_skipped) {
        replay_sdpa_rope_side(
            plan.q_rope, plan.q_rope_prim, plan.q_rope_inputs, plan.q_norm_fold, stream);
      }
      if (plan.k_skipped) {
        replay_sdpa_rope_side(
            plan.k_rope, plan.k_rope_prim, plan.k_rope_inputs, plan.k_norm_fold, stream);
      }
    }
  }
  if (auto rope_pair = eager_state->rope_pair_roles.find(node.id());
      rope_pair != nullptr) {
    auto& pair = eager_state->rope_pairs[*rope_pair];
    if (pair.state == RopePair::State::done) {
      return true;
    }
    if (pair.state == RopePair::State::pending) {
      if (pair.nodes[0].status() == array::Status::evaluated &&
          pair.nodes[1].status() == array::Status::evaluated) {
        // A settle pass already evaluated both members: the pair can
        // pop inside a nested settle scope before the outer tape
        // reaches it, and each scope plans the same pairs. One
        // dispatch wrote both outputs; re-firing only rewrites them.
        pair.state = RopePair::State::done;
        return true;
      }
      // A fold-carrying pair passes each side's stashed pre-norm input,
      // weight and eps; a successful dispatch owns the fold's norm
      // math, so the folds are consumed (their claimed norms stay
      // skipped).
      std::optional<RopePairNorm> pair_norms[2];
      std::array<const RopePairNorm*, 2> norm_ptrs{nullptr, nullptr};
      for (int s = 0; s < 2; ++s) {
        if (pair.norm_folds[s] >= 0) {
          const auto& f = eager_state->rope_norms[pair.norm_folds[s]];
          pair_norms[s].emplace(
              RopePairNorm{f.x, f.w, f.eps, f.view, f.view_prim});
          norm_ptrs[s] = &*pair_norms[s];
        }
      }
      pair.state = RopePair::State::dispatching;
      bool fired = dispatch_rope_pair(pair.nodes, norm_ptrs, stream);
      pair.state = fired ? RopePair::State::done : RopePair::State::failed;
      if (fired) {
        for (int s = 0; s < 2; ++s) {
          if (pair.norm_folds[s] >= 0) {
            eager_state->rope_norms[pair.norm_folds[s]].state =
                RopeNormFold::State::done;
          }
        }
        return true;
      }
      static int trio_run_trace = 0;
      if (omarchy::env_str("MLX_OMARCHY_TRIO_TRACE") != nullptr &&
          trio_run_trace < 3) {
        ++trio_run_trace;
        std::fprintf(
            stderr,
            "[trio-run] pair un-planned: runtime contract refused\n");
      }
    }
    // The pair is failed (refused now or on the other member's eval) or
    // dispatching (a nested eval reached a member mid-dispatch). A
    // fold-claimed rope still has its fold below: it replays the
    // claimed norm and view so the ordinary rope eval reads settled
    // inputs. A plain rope has no second coverage, so refuse it.
    if (eager_state->rope_norm_roles.find(node.id()) == nullptr) {
      return false;
    }
  }
  if (auto fold_it = eager_state->rope_norm_roles.find(node.id());
      fold_it != nullptr) {
    auto& fold = eager_state->rope_norms[*fold_it];
    if (fold.state == RopeNormFold::State::done) {
      return true;
    }
    if (fold.state == RopeNormFold::State::failed) {
      return false;
    }
    fold.state = dispatch_rope_norm_fold(node, fold, stream)
        ? RopeNormFold::State::done
        : RopeNormFold::State::failed;
    if (fold.state == RopeNormFold::State::failed) {
      // The skip arm never ran the norm or the view; dispatch both now
      // so the ordinary rope path below reads a settled input. Their
      // tape nodes are already detached, so use the stashed primitives
      // and inputs.
      auto& encoder = get_command_encoder(stream);
      encoder.add_temporary(fold.x);
      encoder.add_temporary(fold.w);
      std::vector<array> norm_in{fold.x, fold.w};
      std::vector<array> norm_out{fold.norm};
      fold.norm_prim->eval_gpu(norm_in, norm_out);
      if (fold.view.has_value()) {
        encoder.add_temporary(fold.norm);
        std::vector<array> view_in{fold.norm};
        std::vector<array> view_out{*fold.view};
        fold.view_prim->eval_gpu(view_in, view_out);
      }
      return false;
    }
    return true;
  }
  if (auto add_norm = eager_state->add_norm_roles.find(node.id());
      add_norm != nullptr) {
    auto& pair = eager_state->add_norm_pairs[*add_norm];
    if (pair.state == AddNormPair::State::done) {
      return true;
    }
    if (pair.state == AddNormPair::State::failed) {
      return false;
    }
    if (pair.nodes[0].status() == array::Status::evaluated &&
        pair.nodes[1].status() == array::Status::evaluated) {
      // A settle pass already evaluated both members; one dispatch
      // wrote both outputs, re-firing would only rewrite them.
      pair.state = AddNormPair::State::done;
      return true;
    }
    bool fired = dispatch_add_norm_pair(pair.nodes, stream);
    pair.state = fired ? AddNormPair::State::done : AddNormPair::State::failed;
    return pair.state == AddNormPair::State::done;
  }
  if (auto norm_norm = eager_state->norm_norm_roles.find(node.id());
      norm_norm != nullptr) {
    auto& pair = eager_state->norm_norm_pairs[*norm_norm];
    if (pair.state == NormNormPair::State::done) {
      return true;
    }
    if (pair.state == NormNormPair::State::failed) {
      return false;
    }
    if (pair.nodes[0].status() == array::Status::evaluated &&
        pair.nodes[1].status() == array::Status::evaluated) {
      // A settle pass already evaluated both members; one dispatch
      // wrote both outputs, re-firing would only rewrite them.
      pair.state = NormNormPair::State::done;
      return true;
    }
    bool fired = dispatch_norm_norm_pair(pair.nodes, stream);
    pair.state = fired ? NormNormPair::State::done : NormNormPair::State::failed;
    static const bool nn_trace =
        omarchy::env_str("MLX_OMARCHY_NORM_PAIR_TRACE") != nullptr;
    if (nn_trace) {
      std::fprintf(stderr, "[nn-pair] dispatch fired=%d\n", fired ? 1 : 0);
    }
    return pair.state == NormNormPair::State::done;
  }
  if (auto norm_add = eager_state->norm_add_roles.find(node.id());
      norm_add != nullptr) {
    auto& fold = eager_state->norm_adds[*norm_add];
    if (fold.state == NormAddFold::State::pending) {
      // A settle pass may already have evaluated the outputs.
      const bool settled = fold.add.status() == array::Status::evaluated &&
          (!fold.norm || fold.norm->status() == array::Status::evaluated);
      const bool fired = settled ||
          dispatch_norm_add_fold(
              fold.pre, fold.add, fold.norm ? &*fold.norm : nullptr, stream);
      fold.state = fired ? NormAddFold::State::done : NormAddFold::State::failed;
    }
    return fold.state == NormAddFold::State::done;
  }
  if (auto cast_norm = eager_state->cast_norm_roles.find(node.id());
      cast_norm != nullptr) {
    auto& pair = eager_state->cast_norm_pairs[*cast_norm];
    if (pair.state == CastNormPair::State::done) {
      return true;
    }
    if (pair.state == CastNormPair::State::failed) {
      return false;
    }
    if (pair.nodes[0].status() == array::Status::evaluated &&
        pair.nodes[1].status() == array::Status::evaluated) {
      // A settle pass already evaluated both members; one dispatch
      // covered both, re-firing would only rewrite the norm.
      pair.state = CastNormPair::State::done;
      return true;
    }
    bool fired = dispatch_cast_norm_pair(pair.nodes, stream);
    pair.state = fired ? CastNormPair::State::done : CastNormPair::State::failed;
    return pair.state == CastNormPair::State::done;
  }
  if (auto rope_pair = eager_state->rope_pair_roles.find(node.id());
      rope_pair != nullptr) {
    auto& pair = eager_state->rope_pairs[*rope_pair];
    if (pair.state == RopePair::State::done) {
      return true;
    }
    if (pair.state == RopePair::State::failed) {
      return false;
    }
    if (pair.nodes[0].status() == array::Status::evaluated &&
        pair.nodes[1].status() == array::Status::evaluated) {
      // A settle pass already evaluated both members: the pair can pop
      // inside a nested settle scope before the outer tape reaches it,
      // and each scope plans the same pairs. One dispatch wrote both
      // outputs; re-firing would only rewrite them.
      pair.state = RopePair::State::done;
      return true;
    }
    bool fired = dispatch_rope_pair(pair.nodes, stream);
    pair.state = fired ? RopePair::State::done : RopePair::State::failed;
    static int trio_run_trace = 0;
    if (!fired && omarchy::env_str("MLX_OMARCHY_TRIO_TRACE") != nullptr &&
        trio_run_trace < 3) {
      ++trio_run_trace;
      std::fprintf(
          stderr, "[trio-run] pair un-planned: runtime contract refused\n");
    }
    return pair.state == RopePair::State::done;
  }
  if (auto update = eager_state->slice_update_roles.find(node.id());
      update != nullptr) {
    auto& pair = eager_state->slice_update_pairs[*update];
    if (pair.direct && pair.windows[0].has_value() &&
        !pair.windows[1].has_value() &&
        node.id() != pair.windows[0]->node.id()) {
      // Keys-only pair (batched decode): the values member owns no
      // producer-direct window and its update may not have a producer
      // at all, so it evaluates on the ordinary SliceUpdate path.
      return false;
    }
    if (pair.direct) {
      if (pair.state == SliceUpdatePair::State::done) {
        // Producer-direct: both rows already landed in the live caches
        // through their windows, so the copies the ordinary path makes
        // are deleted - alias this output to its base (issue 1018: the
        // missing alias left keys_out on a fresh buffer and
        // in_place_pair false while every bit-exact check passed). Each
        // output aliases in its own eval hook; no cross-aliasing of the
        // sibling, whose eval may not have run yet. The alias only holds
        // when the window wrote in place: a donated-out window bound
        // this node to its own updated copy at bind time, and aliasing
        // it back to base would return the stale pre-update cache.
        const auto& win = pair.windows[0]->node.id() == node.id()
            ? *pair.windows[0]
            : *pair.windows[1];
        if (win.in_place) {
          const array& base = node.inputs()[0];
          node.copy_shared_buffer(base, base.strides(), base.flags(),
                                  base.data_size(), 0);
        }
        return true;
      }
      // The producers did not commit (abort or fence): un-plan the
      // direct write and run the ordinary merged pair dispatch below.
      pair.direct = false;
      pair.state = SliceUpdatePair::State::pending;
    }
    if (pair.state == SliceUpdatePair::State::done) {
      return true;
    }
    if (pair.state == SliceUpdatePair::State::failed) {
      return false;
    }
    auto result = dispatch_slice_update_pair(pair.nodes, stream);
    if (result == SliceUpdatePairDispatch::done) {
      pair.state = SliceUpdatePair::State::done;
      return true;
    }
    if (pair.state == SliceUpdatePair::State::deferred) {
      throw std::runtime_error(
          "[mlx-omarchy] deferred SliceUpdate pair did not become ready");
    }
    if (result == SliceUpdatePairDispatch::not_ready &&
        node.id() == pair.nodes[0].id()) {
      pair.state = SliceUpdatePair::State::deferred;
      return true;
    }
    pair.state = SliceUpdatePair::State::failed;
    return false;
  }
  if (auto reshape = eager_state->reshape_redirect_roles.find(node.id());
      reshape != nullptr) {
    auto& pair = eager_state->slice_update_pairs[*reshape];
    if (!pair.values_committed) {
      return false;
    }
    const auto& window = *pair.windows[1];
    Strides view_strides(window.strides, window.strides + window.ndim);
    array::Flags flags;
    flags.contiguous = false;
    flags.row_contiguous = false;
    flags.col_contiguous = false;
    node.copy_shared_buffer(
        window.base, view_strides, flags, node.data_size(), window.offset);
    return true;
  }
  if (auto dense = eager_state->dense_gemv_roles.find(node.id());
      dense != nullptr) {
    auto& group = eager_state->dense_gemv_groups[*dense];
    if (group.state == DenseGemvGroup::State::pending) {
      // Producer-direct values windows: same contract as the quantized
      // path. In place, the member's rows land straight in the live
      // cache; otherwise a fresh copy is enqueued first so the rows
      // land in order. A refusal un-plans the whole direct write and
      // unwinds to the merged pair dispatch.
      for (auto& window : group.sum_windows) {
        if (!window) {
          continue;
        }
        auto& w = *window;
        if (w.node.data_shared_ptr() != nullptr ||
            w.base.data_shared_ptr() == nullptr ||
            (w.base.dtype() != float16 && w.base.dtype() != bfloat16) ||
            !w.base.flags().row_contiguous ||
            w.base.size() != w.base.data_size() ||
            w.base.offset() % w.base.itemsize() != 0) {
          abort_kv_direct();
          group.sum_windows.clear();
          break;
        }
      }
      group.state = dispatch_dense_gemv_group(
                        group.nodes,
                        *group.input,
                        group.sum_windows.empty()
                            ? nullptr
                            : group.sum_windows.data(),
                        stream)
          ? DenseGemvGroup::State::done
          : DenseGemvGroup::State::failed;
      if (group.state == DenseGemvGroup::State::failed &&
          !group.sum_windows.empty()) {
        abort_kv_direct();
        group.sum_windows.clear();
      }
    }
    return group.state == DenseGemvGroup::State::done;
  }
  if (auto gemv = eager_state->gemv_roles.find(node.id());
      gemv != nullptr) {
    auto& group = eager_state->gemv_groups[*gemv];
    if (group.state == GemvGroup::State::pending) {
      group.state = dispatch_quantized_gemv_group(
                        group.members,
                        group.swiglu_out ? &*group.swiglu_out : nullptr,
                        stream,
                        group.outgate ? &*group.outgate : nullptr,
                        group.res_norm ? &*group.res_norm : nullptr,
                        &group.res_norm_done,
                        group.rope_epi ? &*group.rope_epi : nullptr,
                        &group.rope_epi_done,
                        group.geglu ? &*group.geglu : nullptr)
          ? GemvGroup::State::done
          : GemvGroup::State::failed;
      if (group.state == GemvGroup::State::failed && group.outgate) {
        // The deleted sigmoid and multiply never ran and cannot be
        // replayed here; a refusal after adoption is a planner bug,
        // not a fallback path (plan-time validation covers everything
        // but same-stream readiness, which tape ordering guarantees).
        throw std::runtime_error(
            "[mlx-omarchy] out-gate prologue group refused after fold "
            "adoption");
      }
    }
    return group.state == GemvGroup::State::done;
  }
  auto role_it = eager_state->roles.find(node.id());
  if (role_it == eager_state->roles.end()) {
    return false;
  }
  const auto role = role_it->second;
  if (role.step == EagerStep::skip) {
    // A node deleted by an adopted out-gate plan: true while its group
    // is pending or done (the group's dispatch owns the work and
    // materializes x; EagerRole.group carries the gemv group index),
    // false on a failed contract so the node evaluates ordinarily and
    // the multiply produces x as before.
    return eager_state->gemv_groups[role.group].state !=
        GemvGroup::State::failed;
  }
  if (role.step == EagerStep::sigmoid || role.step == EagerStep::fork) {
    // The chain interpreter binds up to kMaxChainLeaves + 3 buffers.
    if (device().compute().binding_limit() < kMaxChainLeaves + 3) {
      return false;
    }
    auto [chain_it, inserted] = eager_state->chains.try_emplace(
        role.group, true, !role.lazy_interior);
    if (!inserted) {
      // A sibling branch head (a second sigmoid of a fork) evaluated
      // first and already opened the chain: join it. Evaluation order
      // between sibling sigmoids is not tape order, so either one can
      // arrive at an open chain holding its group key.
      if (chain_it->second.try_add(
              node, node.inputs(), false, /*allow_sibling=*/true)) {
        return true;
      }
      chain_it->second.evaluate_tail(stream);
      eager_state->chains.erase(chain_it);
      return false;
    }
    if (!chain_it->second.try_add(node, node.inputs(), false)) {
      eager_state->chains.erase(chain_it);
      return false;
    }
    return true;
  }

  auto resolve_dead_cast_inputs = [&](const array& n) {
    std::vector<array> ins = n.inputs();
    for (auto& in : ins) {
      if (auto* di = eager_state->chain_dead_casts.find(in.id())) {
        in = eager_state->chain_dead_cast_sources[*di];
      }
    }
    return ins;
  };
  auto settle_dead_cast_inputs = [&](const array& n) {
    for (const auto& in : n.inputs()) {
      auto* di = eager_state->chain_dead_casts.find(in.id());
      if (di == nullptr) {
        continue;
      }
      array& dead = eager_state->chain_dead_cast_nodes[*di];
      if (dead.data_shared_ptr() != nullptr) {
        continue;
      }
      // The consuming member was refused and is about to evaluate
      // normally: run the skipped cast so its real input exists.
      array tmp(
          dead.shape(),
          dead.dtype(),
          eager_state->chain_dead_cast_prims[*di], {});
      std::vector<array> outs{tmp};
      eager_state->chain_dead_cast_prims[*di]->eval_gpu(
          {eager_state->chain_dead_cast_sources[*di]}, outs);
      dead.copy_shared_buffer(tmp);
    }
  };
  if (role.step == EagerStep::elem_head) {
    // The chain interpreter binds up to kMaxChainLeaves + 3 buffers.
    if (device().compute().binding_limit() < kMaxChainLeaves + 3) {
      return false;
    }
    if (role.group >= eager_state->elem_chains.size()) {
      return false;
    }
    auto& chain = eager_state->elem_chains[role.group];
    if (!chain.try_add(node, resolve_dead_cast_inputs(node), false)) {
      settle_dead_cast_inputs(node);
      if (omarchy::env_str("MLX_OMARCHY_CHAIN_TRACE")) {
        std::fprintf(
            stderr, "[elem-chain] head FAIL %s#%zu\n",
            node.primitive().name(), node.id());
      }
      return false;
    }
    return true;
  }
  if (role.step == EagerStep::elem_mid ||
      role.step == EagerStep::elem_tail) {
    if (role.group >= eager_state->elem_chains.size()) {
      return false;
    }
    auto& chain = eager_state->elem_chains[role.group];
    if (!chain.is_open()) {
      // The planned head (or an earlier member) failed to join, so the
      // slot is closed. Let this member re-head it: the rest of the
      // planned chain still fuses instead of every member falling
      // back to per-node dispatch.
      if (!chain.try_add(node, resolve_dead_cast_inputs(node), false)) {
        settle_dead_cast_inputs(node);
        if (omarchy::env_str("MLX_OMARCHY_CHAIN_TRACE")) {
          std::fprintf(
              stderr, "[elem-chain] orphan member %s#%zu\n",
              node.primitive().name(), node.id());
        }
        return false;
      }
      if (role.step == EagerStep::elem_tail) {
        chain.evaluate_tail(stream);
      }
      return true;
    }
    if (!chain.try_add(node, resolve_dead_cast_inputs(node), false)) {
      settle_dead_cast_inputs(node);
      if (omarchy::env_str("MLX_OMARCHY_CHAIN_TRACE")) {
        std::fprintf(
            stderr, "[elem-chain] try_add FAIL %s#%zu -> partial tail\n",
            node.primitive().name(), node.id());
      }
        chain.evaluate_tail(stream);
      return false;
    }
    if (role.step == EagerStep::elem_tail) {
      chain.evaluate_tail(stream);
    }
    return true;
  }

  auto chain_it = eager_state->chains.find(role.group);
  if (chain_it == eager_state->chains.end()) {
    if (omarchy::env_str("MLX_OMARCHY_CHAIN_TRACE")) {
      std::fprintf(
          stderr, "[elem-chain] orphan member %s#%zu\n",
          node.primitive().name(), node.id());
    }
    return false;
  }
  if (!chain_it->second.try_add(node, node.inputs(), false)) {
    if (omarchy::env_str("MLX_OMARCHY_CHAIN_TRACE")) {
      std::fprintf(
          stderr, "[elem-chain] try_add FAIL %s#%zu -> partial tail\n",
          node.primitive().name(), node.id());
    }
    chain_it->second.evaluate_tail(stream);
    eager_state->chains.erase(chain_it);
    return false;
  }
  if (role.step == EagerStep::output_mul) {
    chain_it->second.evaluate_tail(stream);
    eager_state->chains.erase(chain_it);
  }
  return true;
}

std::optional<array> peek_unit_weight(const array& weight) {
  if (!eager_state) {
    return std::nullopt;
  }
  auto* fi = eager_state->unit_weight_skip_roles.find(weight.id());
  if (fi == nullptr) {
    return std::nullopt;
  }
  auto& fold = eager_state->unit_weight_folds[*fi];
  if (fold.state == UnitWeightFold::State::replayed) {
    return std::nullopt;
  }
  if (fold.base_w.data_shared_ptr() == nullptr) {
    return std::nullopt;
  }
  return fold.base_w;
}

bool commit_unit_weight(const array& weight) {
  if (!eager_state) {
    return false;
  }
  auto* fi = eager_state->unit_weight_skip_roles.find(weight.id());
  if (fi == nullptr) {
    return false;
  }
  auto& fold = eager_state->unit_weight_folds[*fi];
  fold.state = UnitWeightFold::State::done;
  fold.inputs.clear();
  return true;
}

bool replay_unit_weight(const array& weight, const Stream& stream) {
  if (!eager_state) {
    return false;
  }
  auto* fi = eager_state->unit_weight_skip_roles.find(weight.id());
  if (fi == nullptr) {
    return false;
  }
  auto& fold = eager_state->unit_weight_folds[*fi];
  if (fold.state != UnitWeightFold::State::pending) {
    return false;
  }
  fold.state = UnitWeightFold::State::replayed;
  auto& encoder = get_command_encoder(stream);
  for (const auto& in : fold.inputs) {
    encoder.add_temporary(in);
  }
  std::vector<array> outs{fold.add_node};
  fold.prim->eval_gpu(fold.inputs, outs);
  fold.inputs.clear();
  return true;
}

namespace import_replay {
namespace {

struct Entry {
  CommandEncoder::Capture cap;
  Stream stream = mlx::core::default_stream(mlx::core::Device::gpu);
  // out_src[j] >= 0: output j is the caller's own input, returned
  // directly (exact-layout in-place donation). Otherwise output j's
  // value is copied out of held_outputs[j] after each replay — the
  // retained array's buffer is the captured write target, so replayed
  // nodes refresh it in place.
  std::vector<int> out_src;
  std::vector<array> held_outputs;
  // in_state[i] >= 0: input i's state is carried forward by held output
  // in_state[i] — a captured copy node read input i's leaf buffer and
  // wrote that output's buffer, so chained copies must read the held
  // buffer the prior copy left, not the caller's input again. -2 marks
  // an ambiguous edge (one input copied into two held outputs) where
  // sequential semantics cannot be reproduced and chaining must decline.
  std::vector<int> in_state;
  // Binds the entry to the graph that owns |fun|: a live table keeps
  // its Function* address unique, and a released table leaves an
  // expired weak ref whose stale entry is evicted on next lookup — so
  // a recycled address can never hit a recipe for the wrong graph
  // (pointer-ABA) and one-call imports do not leak tables.
  std::weak_ptr<const void> owner;
  // Serializes one replay plus its output copies: two callers sharing an
  // entry write the same held buffers, so a copy recorded after another
  // call's replay would read that call's values back.
  std::mutex replay_mu;
  // Per-input bounce arrays for carried inputs that would rebind onto a
  // buffer their consuming node also writes (populated once; the
  // detection comment lives at the use site).
  std::vector<int> bounce_idx;
  std::vector<int> bounce_src;
  std::vector<array> bounce_inputs;
  bool bounce_done = false;
  // Persistent per-copy token snapshot pools: call_chain used to
  // allocator::malloc() one fresh buffer per copy per call, so recording
  // K chained copies paid K host allocations every call. Two pools
  // alternate per call, so the arrays one call returns stay valid until
  // the second following call_chain on this entry rewrites them — a
  // pipelined caller can hold call N's tokens through call N+1. Safe:
  // the stream's in-order timeline wait orders a reused buffer's next
  // write after the prior call's snapshot read, and the entry holds
  // the arrays.
  std::vector<array> tok_pool[2];
  int tok_pool_parity = 0;
};

std::mutex g_mu;
std::unordered_map<uint64_t, Entry> g_entries;
// Sightings per key with the graph weakly referenced for the same ABA
// reason — an expired ref means the address may have been recycled, so
// the stale sighting is discarded and the count restarts.
std::unordered_map<uint64_t, std::pair<int, std::weak_ptr<const void>>>
    g_seen;
constexpr size_t kMaxKeys = 64;

bool enabled() {
  static const bool en = [] {
    const char* v = omarchy::env_str("MLX_OMARCHY_IMPORT_REPLAY");
    return v == nullptr || v[0] != '0';
  }();
  return en;
}

// MLX_OMARCHY_CHAIN_KICK for chain_kick_due: -1 when unset.
int chain_kick_every() {
  static const int every = [] {
    const char* v = omarchy::env_str("MLX_OMARCHY_CHAIN_KICK");
    return v == nullptr || v[0] == '\0' ? -1 : std::max(0, std::atoi(v));
  }();
  return every;
}

uint64_t signature(const void* fun, const std::vector<array>& inputs) {
  uint64_t h = 1469598103934665603ull;
  auto mix = [&h](uint64_t v) { h = (h ^ v) * 1099511628211ull; };
  mix(reinterpret_cast<uintptr_t>(fun));
  mix(inputs.size());
  for (const auto& a : inputs) {
    mix(static_cast<uint64_t>(a.dtype().val()));
    mix(a.ndim());
    for (auto d : a.shape()) {
      mix(static_cast<uint64_t>(d));
    }
    // Strides change how a kernel iterates the input; two calls with the
    // same shape but different layouts are different recipes. The storage
    // offset matters too: Copy/Fill/Update leaf rebinds only swap the
    // VkBuffer, so the captured byte offsets stay authoritative and must
    // match on every call.
    for (auto s : a.strides()) {
      mix(static_cast<uint64_t>(s));
    }
    mix(a.flags().contiguous ? 1 : 0);
    mix(static_cast<uint64_t>(a.offset()));
  }
  return h;
}

bool materialized(const array& a) {
  return a.data_shared_ptr() != nullptr;
}

} // namespace

std::vector<array> call(
    const void* fun,
    const std::shared_ptr<const void>& owner,
    const std::vector<array>& inputs) {
  if (!enabled()) {
    return {};
  }
  const uint64_t key = signature(fun, inputs);
  Entry* entry = nullptr;
  {
    std::lock_guard<std::mutex> lk(g_mu);
    auto it = g_entries.find(key);
    if (it != g_entries.end()) {
      if (it->second.owner.expired()) {
        // The owning graph is gone; this key may name a recycled
        // address for a different graph — drop the stale recipe.
        g_entries.erase(it);
      } else {
        entry = &it->second;
      }
    }
  }
  if (entry == nullptr) {
    return {};
  }
  for (const auto& a : inputs) {
    if (!materialized(a)) {
      return {};
    }
  }
  static const bool replay_dbg = omarchy::env_str("MLX_OMARCHY_REPLAY_DEBUG");
  if (replay_dbg) {
    std::fprintf(
        stderr,
        "[import_replay] replay key=%llx out_src=",
        static_cast<unsigned long long>(key));
    for (int s : entry->out_src) {
      std::fprintf(stderr, "%d ", s);
    }
    std::fprintf(stderr, "\n");
  }
  // Replay and its output copies are one operation per entry: an
  // interleaved second replay would overwrite the shared write targets
  // before this call's copies run.
  std::lock_guard<std::mutex> replay_lk(entry->replay_mu);
  auto& encoder = get_command_encoder(entry->stream);
  // BMG (Intel Arc Pro B60, ANV/xe): recipe replay is proven unsafe on
  // this driver — the sibling decode_replay path emits
  // nondeterministically wrong tokens at every depth (audit: captured
  // tracked windows go stale vs the live step's bindings, +256B
  // tracked_end drift on the K/V write leaves) and runs slower than
  // eager. Refuse replays on BMG until replay is proven correct there;
  // MLX_OMARCHY_IMPORT_REPLAY=2 force-opts in for debugging.
  // receipts/2026-12-13-w7x-bmg-replay-gate.md
  static const bool bmg_force = [] {
    const char* v = omarchy::env_str("MLX_OMARCHY_IMPORT_REPLAY");
    return v != nullptr && std::strcmp(v, "2") == 0;
  }();
  if (!bmg_force &&
      encoder.device().capabilities().device_name.find("BMG") !=
          std::string::npos) {
    return {};
  }
  // An index input whose host words are not readable now aborts the
  // replay — nothing was emitted, so the caller falls back to eager.
  if (!encoder.replay(entry->cap, inputs)) {
    return {};
  }
  std::vector<array> outs;
  outs.reserve(entry->out_src.size());
  for (size_t j = 0; j < entry->out_src.size(); ++j) {
    if (entry->out_src[j] >= 0) {
      outs.push_back(inputs[entry->out_src[j]]);
    } else {
      const array& src = entry->held_outputs[j];
      array fresh(
          allocator::malloc(src.nbytes()), src.shape(), src.dtype());
      copy_gpu(src, fresh, CopyType::Vector, entry->stream);
      outs.push_back(std::move(fresh));
    }
  }
  // Emit and submit the batch here: the returned outputs are plain
  // leaves (no event), so a consumer's cross-stream wait would not
  // flush this encoder and the replayed work could sit unsubmitted
  // while a later eval reads the outputs.
  encoder.emit_pending();
  // The fresh outputs carry no primitive, so eval()/wait() on them is
  // a no-op while their writes are still in flight. Attach a timeline
  // event signaled with this submission: evaluated-status arrays block
  // in wait() until the batch drains.
  Event done(entry->stream);
  done.set_value(1);
  done.signal(entry->stream);
  encoder.commit("import_replay");
  for (size_t j = 0; j < outs.size(); ++j) {
    if (entry->out_src[j] < 0) {
      outs[j].attach_event(done);
      outs[j].set_status(array::Status::evaluated);
    }
  }
  return outs;
}

static int _chain_call_ctr = 0;
static const bool _cdbg_nodes =
    omarchy::env_str("MLX_OMARCHY_CHAIN_DEBUG_NODES") != nullptr;
static const char* _cdbg_dump = omarchy::env_str("MLX_OMARCHY_CHAIN_DUMP");

static std::map<VkBuffer, std::vector<std::pair<VkDeviceSize, VkDeviceSize>>>
chain_wr_cov(const CommandEncoder::Capture& cap) {
  std::map<VkBuffer, std::vector<std::pair<VkDeviceSize, VkDeviceSize>>> cov;
  for (const auto& cn : cap.nodes) {
    for (uint32_t i = 0; i < cn.nw; ++i) {
      cov[cn.wr[i].buffer].emplace_back(cn.wr[i].offset, cn.wr[i].end);
    }
  }
  return cov;
}

std::vector<array> call_chain(
    const void* fun,
    const std::shared_ptr<const void>& owner,
    const std::vector<array>& inputs,
    int tok_in,
    int pos_in,
    int tok_out,
    int chain_len) {
  if (!enabled() || chain_len < 2 || tok_in < 0 ||
      tok_in >= static_cast<int>(inputs.size()) ||
      pos_in >= static_cast<int>(inputs.size())) {
    return {};
  }
  ++_chain_call_ctr;
  const uint64_t key = signature(fun, inputs);
  Entry* entry = nullptr;
  {
    std::lock_guard<std::mutex> lk(g_mu);
    auto it = g_entries.find(key);
    if (it != g_entries.end()) {
      if (it->second.owner.expired()) {
        g_entries.erase(it);
      } else {
        entry = &it->second;
      }
    }
  }
  if (entry == nullptr || tok_out < 0 ||
      tok_out >= static_cast<int>(entry->out_src.size()) ||
      entry->out_src[tok_out] >= 0) {
    // No recipe, or the token slot is a donated input — a chained graph
    // must produce the sampled token as a captured writer's output.
    return {};
  }
  for (const auto& a : inputs) {
    if (!materialized(a)) {
      return {};
    }
  }
  const array& held_tok = entry->held_outputs[tok_out];
  // Copy k's position input is the caller's pos + k. pos is host-known,
  // so K materialized scalar arrays are prepared once; leaf rebinds
  // swap whole VkBuffers, so each copy needs its own.
  std::vector<array> pos_bufs;
  if (pos_in >= 0) {
    // Caller pos is host-known; the DSU index readiness gate wants
    // contiguous 1-D int32, so each copy gets its own [1] int32 leaf —
    // a scalar pos leaf fails preflight and the chain stays eager.
    pos_bufs.reserve(chain_len);
    const int32_t pos0 = inputs[pos_in].item<int32_t>();
    for (int k = 1; k < chain_len; ++k) {
      const int32_t v = pos0 + k;
      pos_bufs.push_back(array(&v, {1}, int32));
    }
    for (const auto& p : pos_bufs) {
      if (!materialized(p)) {
        return {};
      }
    }
  }
  for (const int edge : entry->in_state) {
    if (edge == -2) {
      // One input copied into two held outputs — no single leaf buffer
      // reproduces sequential semantics, so the chain must stay eager.
      return {};
    }
  }
  // Copy-node detection only finds state outputs produced by an "out =
  // in" init copy (the non-donated slice_update pattern, e.g. KV pairs).
  // A state output written into its held buffer by a fused op leaves no
  // leaf edge and would stay frozen at the caller's value for every
  // copy — a deterministic wrong-token map. The imported step contract
  // is ins = (tok, pos, *state), outs = (tok, *state): every input that
  // is not tok or pos is a state slot, paired positionally with held
  // output i - (ins arity - outs arity). A state input whose edge cannot
  // be resolved — no positional partner, a donated partner that is not
  // its own buffer, or a shape/dtype transition — declines the chain:
  // replaying it would feed every copy the caller's frozen input.
  std::vector<int> carry(entry->in_state.begin(), entry->in_state.end());
  const int off =
      static_cast<int>(inputs.size() - entry->out_src.size());
  for (size_t i = 0; i < carry.size(); ++i) {
    if (carry[i] != -1 || static_cast<int>(i) == tok_in ||
        static_cast<int>(i) == pos_in) {
      continue;
    }
    const int j = static_cast<int>(i) - off;
    if (j < 0 || j >= static_cast<int>(entry->held_outputs.size()) ||
        j == tok_out) {
      return {};
    }
    if (entry->out_src[j] >= 0) {
      // A donated output is the input's own buffer: donation of input
      // i itself carries state in place (or passes it through), and
      // the caller's array already reproduces sequential semantics.
      if (entry->out_src[j] != static_cast<int>(i)) {
        return {};
      }
      continue;
    }
    const array& held = entry->held_outputs[j];
    if (held.shape() != inputs[i].shape() ||
        held.dtype() != inputs[i].dtype()) {
      return {};
    }
    carry[i] = j;
  }
  std::vector<std::vector<array>> inputs_k(chain_len, inputs);
  for (int k = 1; k < chain_len; ++k) {
    // Every copy writes the same captured output buffers, so a state
    // input reads the prior copies' accumulated writes from the held
    // buffer rather than the caller's input — sequential semantics.
    for (size_t i = 0; i < carry.size(); ++i) {
      if (carry[i] >= 0) {
        inputs_k[k][i] = entry->held_outputs[carry[i]];
      }
    }
    inputs_k[k][tok_in] = held_tok;
    if (pos_in >= 0) {
      inputs_k[k][pos_in] = pos_bufs[k - 1];
    }
  }
  std::lock_guard<std::mutex> replay_lk(entry->replay_mu);
  // A carried input that rebinds onto a buffer its consuming node also
  // writes turns the state update in-place through two descriptor
  // bindings. The captured kernels were authored for the eager layout
  // where in and out are distinct arrays; under aliasing, workgroups of
  // one dispatch can read rows a sibling workgroup is overwriting
  // (conv_state shift + split4 s_out), a cross-workgroup race no
  // in-dispatch ordering can fix. Detect such inputs once and give each
  // a private bounce array refreshed per copy, restoring the captured
  // in != out invariant.
  if (!entry->bounce_done) {
    for (size_t i = 0; i < carry.size(); ++i) {
      if (carry[i] < 0) {
        continue;
      }
      const VkBuffer hb = binding(entry->held_outputs[carry[i]]).buffer;
      bool aliases = false;
      for (const auto& lf : entry->cap.leaves) {
        if (lf.input_idx != i) {
          continue;
        }
        const auto& cn = entry->cap.nodes[lf.node_idx];
        // PendingNode::Kind::Dispatch == 0 (the enum is a private nested
        // type, so compare its value rather than naming it).
        if (static_cast<int>(cn.kind) != 0) {
          continue;
        }
        for (uint32_t w = 0; w < cn.nw; ++w) {
          if (cn.wr[w].buffer == hb) {
            aliases = true;
            break;
          }
        }
        if (aliases) {
          break;
        }
      }
      if (aliases) {
        const array& held = entry->held_outputs[carry[i]];
        entry->bounce_idx.push_back(static_cast<int>(i));
        entry->bounce_src.push_back(carry[i]);
        entry->bounce_inputs.emplace_back(
            allocator::malloc(held.nbytes()), held.shape(), held.dtype());
      }
    }
    entry->bounce_done = true;
  }
  auto& encoder = get_command_encoder(entry->stream);
  // Preflight every copy before any nodes hit the command buffer:
  // replay() emits into the open buffer as it goes, so a mid-chain
  // abort could not roll back. A patch that host-reads the tok leaf
  // fails preflight for k>0 (the held buffer is device-pending) and
  // the whole chain stays eager — graphs whose token feeds a DSU
  // index path need a different patch treatment.
  for (const auto& in_k : inputs_k) {
    if (!encoder.replay_preflight(entry->cap, in_k)) {
      return {};
    }
  }
  // A kick leaves every buffer of the committed copies in flight. A patch
  // host-reads its index input at each replay(), so a kick is safe only
  // when each copy reads its own index leaf: the per-copy pos arrays.
  // shortcut: a shared index input keeps one submission, hoist the patch reads above the first kick to lift it.
  bool kick_ok = true;
  for (const auto& patch : entry->cap.patches) {
    for (const auto& d : patch.dims) {
      kick_ok = kick_ok && static_cast<int>(d.input_idx) == pos_in;
    }
  }
  int copies_open = 0;
  std::vector<array> toks;
  toks.reserve(chain_len);
  // The snapshot pool for this call: alternating parity keeps the
  // previous call's returned token arrays readable through this call.
  auto& tok_pool = entry->tok_pool[entry->tok_pool_parity];
  if (static_cast<int>(tok_pool.size()) < chain_len) {
    tok_pool.reserve(chain_len);
    for (int i = static_cast<int>(tok_pool.size()); i < chain_len; ++i) {
      tok_pool.emplace_back(
          allocator::malloc(held_tok.nbytes()),
          held_tok.shape(),
          held_tok.dtype());
    }
  }
  for (int k = 0; k < chain_len; ++k) {
    if (k > 0) {
      for (size_t b = 0; b < entry->bounce_idx.size(); ++b) {
        copy_gpu(
            entry->held_outputs[entry->bounce_src[b]],
            entry->bounce_inputs[b],
            CopyType::Vector,
            entry->stream);
        inputs_k[k][entry->bounce_idx[b]] = entry->bounce_inputs[b];
        if (omarchy::env_str("MLX_OMARCHY_REPLAY_DEBUG")) {
          std::fprintf(
              stderr,
              "[chain_bounce] call=%d copy=%d input=%d carried_out=%d\n",
              _chain_call_ctr,
              k,
              entry->bounce_idx[b],
              entry->bounce_src[b]);
        }
      }
    }
    if (!encoder.replay(entry->cap, inputs_k[k])) {
      return {};
    }
    // The held buffer is the single captured write target: snapshot
    // this copy's draw inside the same batch before the next copy's
    // argmax overwrites it. The snapshot comes from the entry's
    // persistent pool, so steady-state chains do no host allocation.
    array& t = tok_pool[k];
    copy_gpu(held_tok, t, CopyType::Vector, entry->stream);
    toks.push_back(t);
    // The replay path records no eval nodes, so the eager flush never
    // sees it: apply the same budget here, at copy boundaries. Without it
    // K copies share one submission, which holds the queue for K tokens
    // (issue #19) and keeps the GPU idle until the last copy is recorded.
    ++copies_open;
    // Early kick (opt-in, MLX_OMARCHY_CHAIN_KICK_EARLY): when the
    // completion timeline (the hardware fence) shows every submission
    // so far has drained, the GPU is idle waiting on host record —
    // commit the open copies now instead of holding them to the flush
    // budget, so the remaining copies record while the GPU executes.
    // Scheduling only, like every kick. Off by default: no regime has
    // measured a gain yet.
    bool queue_drained = false;
    if (env_flag("MLX_OMARCHY_CHAIN_KICK_EARLY")) {
      const uint64_t last_done = encoder.last_submitted_completion();
      queue_drained = last_done != 0 &&
          encoder.device().completions().drained_value() >= last_done;
    }
    if (kick_ok && k + 1 < chain_len &&
        (queue_drained ||
         chain_kick_due(
            chain_kick_every(),
            copies_open,
            batch_over_budget(
                encoder.nodes(),
                encoder.batch_work(),
                batch_node_budget(),
                batch_work_budget(
                    encoder.device().hardware_capabilities().device_name,
                    encoder.batch_has_prefill(),
                    encoder.batch_has_moe_gather(),
                    encoder.batch_has_moe_gather_q4()))))) {
      if (omarchy::env_str("MLX_OMARCHY_REPLAY_DEBUG")) {
        std::fprintf(
            stderr,
            "[chain_kick] call=%d copy=%d nodes=%d work=%llu\n",
            _chain_call_ctr,
            k,
            encoder.nodes(),
            static_cast<unsigned long long>(encoder.batch_work()));
      }
      encoder.commit("import_replay_chain_kick");
      copies_open = 0;
    }
    if (_cdbg_nodes || _cdbg_dump) {
      encoder.synchronize("chain_node");
      const auto& cap = entry->cap;
      auto cov = chain_wr_cov(cap);
      for (size_t ni = 0; ni < cap.nodes.size(); ++ni) {
        const auto& cn = cap.nodes[ni];
        if (_cdbg_nodes) {
          std::fprintf(
              stderr, "[chain_span] call=%d copy=%d node=%zu", _chain_call_ctr,
              k, ni);
          for (uint32_t i = 0; i < cn.nr; ++i) {
            const VulkanBuffer* vb =
                allocator().lookup_buffer_handle(cn.rd[i].buffer);
            uint64_t sh = 1469598103934665603ull;
            bool skip = !vb || vb->inference_weight || vb->data == nullptr;
            auto it = cov.find(cn.rd[i].buffer);
            if (!skip && it != cov.end()) {
              const auto* bytes = static_cast<const uint8_t*>(vb->data);
              for (const auto& [lo, hi] : it->second) {
                VkDeviceSize q0 = std::max(cn.rd[i].offset, lo);
                VkDeviceSize q1 = std::min(cn.rd[i].end, hi);
                for (; q0 < q1 && q0 < vb->size; ++q0) {
                  sh = (sh ^ bytes[q0]) * 1099511628211ull;
                }
              }
            }
            std::fprintf(
                stderr, " r%llx-%llx#%zx@%p=%016llx%s",
                static_cast<unsigned long long>(cn.rd[i].offset),
                static_cast<unsigned long long>(cn.rd[i].end),
                vb ? static_cast<size_t>(vb->size) : 0,
                (void*)cn.rd[i].buffer,
                static_cast<unsigned long long>(sh),
                skip ? "S" : "");
          }
          for (uint32_t i = 0; i < cn.nw; ++i) {
            const VulkanBuffer* vb =
                allocator().lookup_buffer_handle(cn.wr[i].buffer);
            std::fprintf(
                stderr, " w%llx-%llx#%zx@%p",
                static_cast<unsigned long long>(cn.wr[i].offset),
                static_cast<unsigned long long>(cn.wr[i].end),
                vb ? static_cast<size_t>(vb->size) : 0,
                (void*)cn.wr[i].buffer);
          }
          std::fprintf(stderr, "\n");
        }
        if (_cdbg_dump) {
          for (uint32_t i = 0; i < cn.nr; ++i) {
            const VulkanBuffer* vb =
                allocator().lookup_buffer_handle(cn.rd[i].buffer);
            if (!vb || vb->inference_weight || !vb->data ||
                cn.rd[i].offset != 0 || cn.rd[i].end != vb->size) {
              continue;
            }
            const bool small = vb->size <= 0x4000;
            const bool keep =
                small || (ni <= 99 && (vb->size == 0x100000 ||
                                       vb->size == 0x80000 ||
                                       vb->size == 0x79400 ||
                                       vb->size == 0x3000));
            if (!keep) {
              continue;
            }
            char path[192];
            std::snprintf(
                path, sizeof(path),
                "%s/chain-dump-c%d-k%d-n%zu-r%u.bin",
                _cdbg_dump, _chain_call_ctr, k, ni, i);
            if (FILE* f = std::fopen(path, "wb")) {
              std::fwrite(vb->data, 1, vb->size, f);
              std::fclose(f);
            }
          }
        }
      }
      if (_cdbg_nodes) {
        for (const auto& lf : cap.leaves) {
          const auto& in = inputs_k[k][lf.input_idx];
          const auto bnd = binding(in);
          const VulkanBuffer* vb =
              allocator().lookup_buffer_handle(bnd.buffer);
          const VkDeviceSize lo =
              bnd.tracked_end != 0 ? bnd.tracked_offset : bnd.offset;
          const VkDeviceSize hi = bnd.tracked_end != 0
              ? bnd.tracked_end
              : bnd.offset + bnd.range;
          uint64_t sh = 1469598103934665603ull;
          uint64_t fh = 1469598103934665603ull;
          if (vb != nullptr && vb->data != nullptr) {
            const auto* bytes = static_cast<const uint8_t*>(vb->data);
            for (VkDeviceSize q = 0; q < vb->size; ++q) {
              fh = (fh ^ bytes[q]) * 1099511628211ull;
            }
            for (VkDeviceSize q = lo; q < hi && q < vb->size; ++q) {
              sh = (sh ^ bytes[q]) * 1099511628211ull;
            }
          }
          std::fprintf(
              stderr,
              "[chain_leaf] call=%d copy=%d node=%u slot=%u input=%u "
              "%llx-%llx@%p=%016llx f=%016llx\n",
              _chain_call_ctr,
              k,
              lf.node_idx,
              lf.slot,
              lf.input_idx,
              static_cast<unsigned long long>(lo),
              static_cast<unsigned long long>(hi),
              (void*)bnd.buffer,
              static_cast<unsigned long long>(sh),
              static_cast<unsigned long long>(fh));
        }
      }
    }
  }
  // Output tail under call()'s convention, emitted inside the same
  // batch: donated state returns the caller inputs, other outputs are
  // fresh copies of the pinned buffers (last copy's values).
  std::vector<array> tail;
  tail.reserve(entry->out_src.size());
  for (size_t j = 0; j < entry->out_src.size(); ++j) {
    if (entry->out_src[j] >= 0) {
      tail.push_back(inputs[entry->out_src[j]]);
    } else if (static_cast<int>(j) == tok_out) {
      tail.push_back(toks.back());
    } else {
      const array& src = entry->held_outputs[j];
      array fresh(
          allocator::malloc(src.nbytes()), src.shape(), src.dtype());
      copy_gpu(src, fresh, CopyType::Vector, entry->stream);
      tail.push_back(std::move(fresh));
    }
  }
  encoder.emit_pending();
  Event done(entry->stream);
  done.set_value(1);
  done.signal(entry->stream);
  encoder.commit("import_replay_chain");
  std::vector<array> outs;
  outs.reserve(toks.size() + tail.size());
  for (auto& t : toks) {
    t.attach_event(done);
    t.set_status(array::Status::evaluated);
    outs.push_back(t);
  }
  for (size_t j = 0; j < tail.size(); ++j) {
    if (entry->out_src[j] < 0 && static_cast<int>(j) != tok_out) {
      tail[j].attach_event(done);
      tail[j].set_status(array::Status::evaluated);
    }
    outs.push_back(std::move(tail[j]));
  }
  entry->tok_pool_parity ^= 1;
  return outs;
}

void maybe_capture(
    const void* fun,
    const std::shared_ptr<const void>& owner,
    const std::vector<array>& inputs,
    std::vector<array>& outs) {
  if (!enabled() || outs.empty()) {
    return;
  }
  const uint64_t key = signature(fun, inputs);
  {
    std::lock_guard<std::mutex> lk(g_mu);
    // Reclaim dead keys before enforcing capacity: an expired owner
    // means the graph is gone, so its sighting slot — or captured
    // entry, with its held output buffers — is free.
    for (auto it = g_seen.begin(); it != g_seen.end();) {
      if (it->second.second.expired()) {
        it = g_seen.erase(it);
      } else {
        ++it;
      }
    }
    for (auto it = g_entries.begin(); it != g_entries.end();) {
      if (it->second.owner.expired()) {
        it = g_entries.erase(it);
      } else {
        ++it;
      }
    }
    auto existing = g_seen.find(key);
    // The cap limits NEW sightings only — an already-tracked live key
    // must keep counting toward capture at capacity (wB4).
    if (g_entries.count(key) ||
        (existing == g_seen.end() && g_seen.size() >= kMaxKeys)) {
      return;
    }
    auto& sight = existing != g_seen.end()
        ? existing->second
        : g_seen.emplace(key, std::make_pair(0, owner)).first->second;
    sight.second = owner;
    int& seen = sight.first;
    ++seen;
    if (seen < 2) {
      return;
    }
    if (seen > 4) {
      // Capture already failed twice; leave the key eager.
      return;
    }
  }
  // Leaf buffers must be resident before capture so the binding map
  // names real VkBuffers.
  std::vector<array> lazy;
  for (const auto& in : inputs) {
    if (!materialized(in)) {
      lazy.push_back(in);
    }
  }
  if (!lazy.empty()) {
    eval(std::move(lazy));
  }
  std::unordered_map<VkBuffer, CommandEncoder::ReplayLeafInput> leaf_map;
  for (size_t i = 0; i < inputs.size(); ++i) {
    auto data = inputs[i].data_shared_ptr();
    if (!data) {
      return;
    }
    auto* vb = static_cast<const VulkanBuffer*>(data->buffer().ptr());
    if (!vb) {
      continue;
    }
    // A leaf_map keyed by VkBuffer maps every binding to one input index;
    // two inputs sharing a buffer (f(a,a) or disjoint views of it) would
    // rebind both slots to a single arg at replay. Refuse to capture.
    // The entry also pins the input's tracked byte window so a binding
    // to the same arena buffer at a different range can be told apart.
    const auto b = binding(inputs[i]);
    if (!leaf_map
             .emplace(
                 vb->buffer,
                 CommandEncoder::ReplayLeafInput{
                     static_cast<uint32_t>(i), b.tracked_offset, b.tracked_end})
             .second) {
      return;
    }
  }
  Stream stream = mlx::core::default_stream(mlx::core::Device::gpu);
  for (auto& o : outs) {
    if (o.has_primitive()) {
      stream = o.primitive().stream();
      break;
    }
  }
  auto& encoder = get_command_encoder(stream);
  encoder.begin_capture(std::move(leaf_map));
  std::vector<array> to_eval;
  to_eval.reserve(outs.size());
  for (auto& o : outs) {
    if (o.has_primitive()) {
      to_eval.push_back(o);
    }
  }
  try {
    eval(std::move(to_eval));
  } catch (...) {
    encoder.capture_abort();
    encoder.end_capture();
    throw;
  }
  auto cap = encoder.end_capture();
  static const bool replay_dbg = omarchy::env_str("MLX_OMARCHY_REPLAY_DEBUG");
  if (replay_dbg) {
    std::fprintf(
        stderr,
        "[import_replay] capture key=%llx ok=%d\n",
        static_cast<unsigned long long>(key),
        cap != nullptr);
  }
  if (!cap) {
    std::lock_guard<std::mutex> lk(g_mu);
    ++g_seen[key].first;
    return;
  }
  // Classify each output. A leaf-bound output is a donated input and is
  // only replayable when the output IS the input (identical layout) — a
  // view-aliased output would lose its view metadata at replay. Every
  // other output must have a unique buffer and a captured writer; one
  // with none was produced host-side and would replay stale content.
  Entry entry;
  entry.stream = stream;
  entry.out_src.reserve(outs.size());
  entry.held_outputs.reserve(outs.size());
  std::unordered_set<VkBuffer> out_seen;
  bool reject = false;
  for (size_t j = 0; j < outs.size() && !reject; ++j) {
    auto data = outs[j].data_shared_ptr();
    auto* vb = data
        ? static_cast<const VulkanBuffer*>(data->buffer().ptr())
        : nullptr;
    const VkBuffer buf = vb ? vb->buffer : VK_NULL_HANDLE;
    int src = -1;
    if (buf != VK_NULL_HANDLE) {
      if (auto it = cap->leaf_map.find(buf); it != cap->leaf_map.end()) {
        const array& in = inputs[it->second.input_idx];
        if (outs[j].shape() != in.shape() ||
            outs[j].strides() != in.strides() ||
            outs[j].offset() != in.offset()) {
          reject = true;
        } else {
          src = static_cast<int>(it->second.input_idx);
        }
      } else if (out_seen.insert(buf).second) {
        bool written = false;
        for (const auto& node : cap->nodes) {
          for (uint32_t w = 0; w < node.nw; ++w) {
            written |= node.wr[w].buffer == buf;
          }
          written |= node.dst == buf;
          if (written) {
            break;
          }
        }
        if (!written) {
          reject = true;
        }
      } else {
        reject = true;
      }
    } else {
      reject = true;
    }
    if (replay_dbg) {
      std::fprintf(
          stderr,
          "[import_replay] out=%zu buf=%p src=%d\n",
          j,
          static_cast<void*>(buf),
          src);
    }
    entry.out_src.push_back(src);
    entry.held_outputs.push_back(outs[j]);
  }
  if (!reject) {
    // A write binding leaf-rebound onto the caller's input scribbles on
    // a live array the graph never hands back — restrict leaf rebinds
    // to read bindings: write leaves on non-donated inputs (and reads
    // after the first write) keep their captured buffer, pinned here
    // so the recipe's stores land on private scratch.
    std::unordered_set<uint32_t> sink_pins;
    if (!cap->plan_write_sinks(entry.out_src, sink_pins)) {
      reject = true;
    }
    for (const uint32_t i : sink_pins) {
      if (auto data = inputs[i].data_shared_ptr()) {
        cap->held.push_back(std::move(data));
      }
    }
    // State-carry edges for call_chain: a captured Copy node whose src
    // is a leaf input and whose dst is a held output's buffer carries
    // that input forward (the non-donated slice-update "out = in" init
    // copy — a tape leaf always has refcount >= 2, so slice_update can
    // never donate for imported graphs and every state output lands in
    // a fresh captured buffer). Chained copies must read the held
    // buffer the prior copy wrote, not the caller's input again.
    entry.in_state.assign(inputs.size(), -1);
    for (const auto& leaf : cap->leaves) {
      // A kReplaySrcSlot leaf exists only for Copy nodes (capture_note).
      if (leaf.slot != CommandEncoder::kReplaySrcSlot) {
        continue;
      }
      const VkBuffer wbuf = cap->nodes[leaf.node_idx].dst;
      for (size_t j = 0; j < outs.size(); ++j) {
        if (entry.out_src[j] >= 0) {
          continue;
        }
        auto data = entry.held_outputs[j].data_shared_ptr();
        auto* jvb = data
            ? static_cast<const VulkanBuffer*>(data->buffer().ptr())
            : nullptr;
        if (jvb == nullptr || jvb->buffer != wbuf) {
          continue;
        }
        int& edge = entry.in_state[leaf.input_idx];
        if (edge == -1) {
          edge = static_cast<int>(j);
        } else if (edge != static_cast<int>(j)) {
          edge = -2;
        }
        break;
      }
    }
  }
  if (reject) {
    if (replay_dbg) {
      std::fprintf(
          stderr, "[import_replay] capture key=%llx rejected\n",
          static_cast<unsigned long long>(key));
    }
    std::lock_guard<std::mutex> lk(g_mu);
    ++g_seen[key].first;
    return;
  }
  // Replayed nodes refresh the held outputs' buffers on every call, so
  // the caller must not keep the capture call's own outputs — the next
  // replay would mutate arrays it still holds. Hand out private copies
  // instead and submit them before returning.
  for (size_t j = 0; j < outs.size(); ++j) {
    if (entry.out_src[j] < 0) {
      const array& held = entry.held_outputs[j];
      array fresh(
          allocator::malloc(held.nbytes()), held.shape(), held.dtype());
      copy_gpu(held, fresh, CopyType::Vector, stream);
      outs[j] = std::move(fresh);
    }
  }
  encoder.emit_pending();
  Event done(stream);
  done.set_value(1);
  done.signal(stream);
  encoder.commit("import_replay_capture");
  for (size_t j = 0; j < outs.size(); ++j) {
    if (entry.out_src[j] < 0) {
      outs[j].attach_event(done);
      outs[j].set_status(array::Status::evaluated);
    }
  }
  entry.cap = std::move(*cap);
  std::lock_guard<std::mutex> lk(g_mu);
  // Entry is immovable (replay_mu), so construct in place and move the
  // captured recipe members over.
  auto [it, inserted] = g_entries.try_emplace(key);
  if (inserted) {
    it->second.cap = std::move(entry.cap);
    it->second.stream = entry.stream;
    it->second.out_src = std::move(entry.out_src);
    it->second.held_outputs = std::move(entry.held_outputs);
    it->second.in_state = std::move(entry.in_state);
    it->second.owner = owner;
  }
}

} // namespace import_replay
} // namespace mlx::core::omarchy
