// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

#pragma once

#include <array>
#include <chrono>
#include <cstdint>
#include <deque>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "mlx/array.h"
#include "mlx/stream.h"

namespace mlx::core::omarchy {

// Fused elementwise chain: collapses a run of same-shape float
// unary/binary Compiled-tape nodes into ONE compute dispatch. The chain
// interpreter shader (shaders/fused_chain.comp) executes a packed
// instruction program with all intermediates in registers, so a
// k-op chain costs 1 dispatch instead of k. Honeykrisp register
// pressure stays at 8 scalars per invocation.
//
// Any node the chain cannot carry (unsupported op class, shape change,
// exotic broadcast, too many leaves, no tail dependency) makes the
// whole run fall back to the per-node tape path: loud refusal
// semantics are unchanged. bf16 nodes fuse through the chain's own
// bf16 kernels, which round every intermediate to the storage dtype
// exactly like per-node dispatch. The eager SwiGLU planner below keeps
// its own bf16 support with bf16 intermediate rounding.
//
// Fusion defaults on after exact-ID parity and paired performance validation on
// M1 hardware. MLX_OMARCHY_FUSED_CHAIN=0 restores the per-node path.

struct FusedChainImpl;
bool fused_chain_enabled();

// MLX_OMARCHY_FOLD=0 kill switch, shared by the tape-build planner gate
// (fused_chain_enabled) and the eval-time dispatch gate. Both gates must
// honor it: the planner claims nodes and leaves them hollow (status
// evaluated, no data) expecting the fold dispatch to fill them, so a
// switch that only stopped eval-time dispatch left those nodes to be
// read by the unfused path, which crashed on their null buffers
// (Borealis fold=0 SIGSEGV, the #2323 side finding). Only the exact
// string "0" disables, matching the other omarchy toggles.
bool eager_fold_enabled();

class FusedChain {
 public:
  // gate_enabled carries the fused-chain decision, read once per tape
  // evaluation; false makes every try_add refuse and preserves the per-node path.
  explicit FusedChain(bool gate_enabled, bool materialize_intermediates = true);
  ~FusedChain();

  FusedChain(const FusedChain&) = delete;
  FusedChain& operator=(const FusedChain&) = delete;
  FusedChain(FusedChain&&);
  FusedChain& operator=(FusedChain&&);

  // Pure op/dtype check (the gate lives in the constructor argument):
  // a float32/float16/bfloat16 fusable unary or binary elementwise primitive.
  static bool can_start(const array& node);

  // Attempts to append `node` with resolved `inputs`. Returns false if
  // the node cannot be carried; the caller then closes the chain before
  // it. `is_tape_output` members may only be the chain tail. Two hard
  // contracts:
  // - an EXTENSION (chain already open) must consume the tail's
  //   register; a no-dependency same-shape sibling is refused so the
  //   interpreter closes the chain and the sibling opens a fresh one
  //   (a non-tail interior member can be consumed from outside the
  //   chain and would never be materialized);
  // - leaves pushed for a rejected member are rolled back, so a
  //   refused add leaves no orphan slots behind.
  // Every refusal that would make a carried chain undispatchable (f16
  // capabilities, leaf bounds, broadcast form) is decided HERE, before
  // a node is accepted.
  bool try_add(
      const array& node,
      const std::vector<array>& inputs,
      bool is_tape_output,
      bool allow_sibling = false);

  // Dispatches the accumulated chain (1 or more nodes) as one fused
  // kernel. Returns the fused output as an evaluated, graph-free array
  // (no primitive, no inputs). Returns nullopt only for an empty chain:
  // refusals happen in try_add before acceptance.
  std::optional<array> evaluate(const Stream& stream);

  // Dispatch into the current tail's graph array. Used by eager fusion,
  // where the scheduler owns that array and no replacement descriptor may
  // be substituted for it.
  void evaluate_tail(const Stream& stream);

  // Number of tape nodes currently carried.
  size_t size() const;

  // Tracing-graph id of the chain's last member (size() > 0).
  std::uintptr_t tail_id() const;

  // True between the first accepted member and evaluate_tail.
  bool is_open() const;
  // The member stream recorded at head-join, while is_open().
  const Stream* open_stream() const;
  // Drops all carried members, leaves and the bound tail while keeping
  // container capacity; pooled states call this between evals.
  void reset_for_eval();
  // True when `id` is one of the carried members (interior members have
  // no materialized output; consumers of one must close the chain).
  bool carries(std::uintptr_t id) const;

  // True when the CURRENT tail is a tape output: the caller must close
  // the chain before adding anything else (interior tape outputs would
  // lose their materialized results).
  bool tail_is_tape_output() const;

 private:
  std::unique_ptr<FusedChainImpl> impl_;
};


// One eval_impl graph window. The scope preflights exact eager SwiGLU
// shapes (gate * sigmoid(gate) * up) whose two interior values have one
// consumer, then try_eval_eager_fusion defers those interior dispatches
// and records the three operations as one FusedChain dispatch. With the
// gate off this is an empty, allocation-free plan.
class EagerFusionScope {
 public:
  explicit EagerFusionScope(const std::deque<array>& tape);
  ~EagerFusionScope();

  EagerFusionScope(const EagerFusionScope&) = delete;
  EagerFusionScope& operator=(const EagerFusionScope&) = delete;

 private:
  void* previous_;
  std::chrono::steady_clock::time_point t0_;
};

// Returns true when the primitive was recorded (or deliberately deferred)
// by the active eager-fusion scope; false keeps the ordinary eval_gpu path.
bool try_eval_eager_fusion(array& node, const Stream& stream);

// Returns true when the active eager-fusion scope claims this node id.
// A claimed node's eval may deliberately leave its outputs without data
// (fused interior members, folded-away casts), so the debug output check
// must not require a buffer from it.
bool fusion_claimed(std::uintptr_t node_id);

// MLX_OMARCHY_FOLD_TIMING: thread-local phase accumulators shared with
// eval.cpp's per-node timers; the scope dtor prints and resets them.
// Slots: 0=eval() total, 1=dispatch block, 2=needs_commit bookkeeping,
// 3=encoder.commit in eval, 4=finalize total, 5=eval() node count.
double* eval_phase_slots();

// Structural + configuration key for caching an EagerFusionScope fold plan
// across repeated decode steps with the same graph shape.
struct FoldPlanKey {
  uint64_t lo{0};
  uint64_t hi{0};
  size_t tape_size{0};

  bool operator==(const FoldPlanKey& other) const {
    return lo == other.lo && hi == other.hi && tape_size == other.tape_size;
  }
  bool operator!=(const FoldPlanKey& other) const {
    return !(*this == other);
  }
};

// Computes the structural + configuration fold-plan cache key for |tape|.
FoldPlanKey compute_fold_plan_key(const std::deque<array>& tape);

// MLX_OMARCHY_FOLD_PLAN_CACHE=0 disables fold-plan reuse across eval scopes
// (default ON).
bool fold_plan_cache_enabled();

// Per-thread fold-plan cache telemetry (for unit tests and diagnostics).
struct FoldPlanCacheStats {
  uint64_t hits{0};
  uint64_t misses{0};
  uint64_t revalidation_fallbacks{0};
  size_t entries{0};
};

FoldPlanCacheStats fold_plan_cache_stats();
void clear_fold_plan_cache();

// Test seam: mark a tape node as skip-claimed by a foreign fold whose
// owner never fires in the next eval scope, so settle rituals exercise
// their deferred-fallback round. Drained by the next EagerFusionScope.
void register_skip_claim_for_test(const array& node);

// Test seam: release_completed() executions of per-plan release blocks on
// this thread. The released flag bounds each plan's release to one
// execution no matter how many later tape nodes re-run the sweep, so an
// eval of a tape with N terminal plans leaves the counter at exactly N.
size_t test_release_count();
void reset_test_release_count();

// Producer-direct KV cache write window. When a SliceUpdate pair's new
// rows can be stored by the row's PRODUCER (the RoPE kernel for keys,
// the fused GEMV Add epilogue for values, the Inkling QKVR head norm for
// both), the merged pair dispatch is deleted: the producer writes the
// updated cache copy's window directly and the copy of the bytes never
// happens. The window is the paste region of the SliceUpdate output
// |node| (a fresh copy of |base|, the cache), addressed in elements
// relative to the node buffer start.
struct KvDirectWindow {
  array node;
  array base;
  uint32_t offset{0};
  uint32_t strides[4]{};
  uint32_t ndim{0};
  // GEMV sum-store column map only: column c of the epilogue sum lands
  // at offset + (c / head_dim) * row_gap + (c % head_dim). Single-batch
  // decode only.
  uint32_t row_gap{0};
  uint32_t head_dim{0};
  // True when |base| was donatable at plan time (the SliceUpdate held the
  // last handle to it and its storage): the producer then writes the new
  // rows straight into |base|'s buffer (|node| shares that storage) and
  // the fresh cache copy disappears entirely.
  bool in_place{false};
  // True when |node|'s storage was already bound ahead of producer replay
  // (e.g. a fused SDPA-RoPE plan that fell back after binding k_su).
  bool prebound{false};
};

// DecodeFusion: one fused decode GEMV group. Up to kQmmVecMultiWeights
// affine transposed 4-bit/group-64 QuantizedMatmul nodes that read one
// single-row x, each optionally followed by the Add that is its only
// consumer (a bias or residual add), recorded as ONE QmmVecQ4Multi
// dispatch when the first member evaluates. Every member output and
// every Add output is materialized, so retained references stay valid.
// Dual-write strided member output (MLX_OMARCHY_QMM_DUAL_OUT): the
// member's output lives at |offset| inside the whole dense |parent|
// buffer; the dispatch aliases the member node into the parent (the
// swiglu-fold copy_shared_buffer precedent) and stores through
// out_strides[i] + column. Empty keeps today's whole-buffer output.
struct GemvOutView {
  array parent;
  uint32_t offset;
};

struct GemvFusionMember {
  array node;
  std::optional<array> epilogue;
  std::optional<array> addend;
  // Planned producer-direct write of the epilogue sum into the values
  // cache copy; empty keeps the sum in its own buffer.
  std::optional<KvDirectWindow> sum_window;
  // Planned dual-write strided output; empty keeps the whole buffer.
  std::optional<GemvOutView> out_view;
};

// Out-gate prologue fold: the group's shared x is the output of
// x = Multiply(Sigmoid(gate), |out|) whose only consumer is the group's
// first member. |gate| and |out| are the prologue vectors (element 0,
// whole, dense), |x| the deleted Multiply's output — the kernel
// recomputes it per workgroup with the elementwise arithmetic and
// rounds, and materializes it so retained references stay valid.
struct OutgatePlan {
  array gate;
  array out;
  array x;
  // The tape id of the deleted Sigmoid node: the gate's only allowed
  // reader when the plan attaches.
  std::uintptr_t sigmoid_id;
};

// Backward epilogue fold: a 1-member bf16 decode QMM + ResidualAdd group whose
// sum output is consumed by a single-row fast::RMSNorm. The dispatch runs
// the norm inside the last finishing workgroup without an extra launch or
// CDM barrier while keeping the sum materialized for other consumers.
struct ResNormPlan {
  array out;
  array weight;
  float eps;
  bool dead_qmm_out{false};
};

// GDN decode in_proj_a/b prologue fold: the single-consumer Q4/g64 affine
// QuantizedMatmul nodes producing a and b for fast::GdnConvDeltaUpdate fold
// into the coalesced Sg32 GDN dispatch's idle Phase-1 subgroups (sg 12/13),
// eliminating the tiny [Hv, Hv] in_proj_a/b dispatches and CDM barrier with
// zero extra barriers or shared memory.
struct GdnInProjBaPlan {
  array x;
  array w_a;
  array s_a;
  array b_a;
  array w_b;
  array s_b;
  array b_b;
  uint32_t k;
  uint32_t hv;
};

// MLX_OMARCHY_GDN_INPROJ_BA_FOLD=1 opts into folding in_proj_a/b into the
// coalesced Sg32 fast::gdn_conv_delta_update dispatch (default OFF until
// hardware-proved).
bool gdn_inproj_ba_fold_enabled();
// Lookup, commit, or replay a planned GdnInProjBaPlan for |gdn_out| (any
// output sibling of GdnConvDeltaUpdate). replay_gdn_inproj_ba_fold evaluates
// the skipped a/b QuantizedMatmul nodes in place before a dispatch-time
// fallback.
GdnInProjBaPlan* find_gdn_inproj_ba_fold(const array& gdn_out);
void commit_gdn_inproj_ba_fold(const array& gdn_out);
void replay_gdn_inproj_ba_fold(const array& gdn_out, const Stream& stream);

// Forward epilogue fold: a decode group's member outputs feed the two
// fused RMSNorm+RoPE nodes (q, k) of one attention head set. The last
// finishing workgroup of the group's dispatch runs both norms and
// rotations inline: the query rows store into the rope node's own
// fresh buffer, the keys rows store through the slice pair's planned
// producer-direct KV window. Both RoPE nodes and their input view
// chains are deleted, so every contract item is decided at plan time;
// a dispatch-time refusal leaves the ropes unmaterialized and is a
// plan error, never a fallback.
struct RopeEpiSide {
  // The fast::RoPE node (3 inputs: view of member out, offset, norm
  // weight); its eval is deleted. |member_index| picks the group's
  // member whose raw output row is the norm+rope source. |view_chain|
  // holds the Reshape/Transpose nodes between the member output and
  // the rope input, also deleted.
  array rope;
  size_t member_index;
  std::vector<array> view_chain;
  // The rope input view's LOGICAL layout over the member storage,
  // composed at plan time: a lazy view node's desc holds contiguous
  // strides until its own eval writes the real ones via
  // copy_shared_buffer, and the skip-role'd chain never evals, so the
  // desc never carries the view geometry. |view_offset| is the
  // element offset into the member storage (0 for the pure
  // reshape/transpose chains accepted here).
  Shape view_shape;
  Strides view_strides;
  int64_t view_offset = 0;
  // Keys side only: the pair's planned producer-direct window; the
  // epilogue stores the rotated keys rows through it. The query side
  // leaves |window| empty and writes |rope|'s own buffer.
  std::optional<KvDirectWindow> window;
  size_t pair_index;
};

struct RopeEpiPlan {
  RopeEpiSide q;
  RopeEpiSide k;
  // Rope scalar contract shared by both sides, copied out of the
  // primitive state at plan time.
  int dims;
  bool traditional;
  float base;
  float scale;
  float norm_eps;
};


// Validates the group against the kernel contract, allocates every
// output, and records the dispatch. |swiglu_out| plans the SwiGLU
// store epilogue: exactly two epilogue-free members of equal length N
// whose chain is silu(gate) * up; the dispatch computes both dots per
// workgroup and stores only the product into |swiglu_out|, and both
// member outputs alias that buffer (their only readers were the
// deleted swiglu dispatch). |outgate| plans the out-gate prologue:
// the shared x is the deleted Multiply(Sigmoid(gate), out) output, and
// the one dispatch reads gate and out directly, reconstructing x per
// workgroup with the elementwise arithmetic and rounding. |res_norm|
// plans the trailing fast::RMSNorm epilogue over the single member's
// Add sum; when it runs, |*res_norm_done| is set true. |rope_epi|
// plans the fused RMSNorm+RoPE q/k epilogue over two member outputs;
// when it runs, |*rope_epi_done| is set true. Returns false having
// allocated nothing when any member falls outside the contract; the
// caller then lets every node take its ordinary eval_gpu path.
// Defined in primitives.cpp beside QuantizedMatmul::eval_gpu.
struct GegluParams {
  float c_cubic{0.0f};
  float c_sqrt2pi{0.0f};
};

bool dispatch_quantized_gemv_group(
    std::vector<GemvFusionMember>& members,
    array* swiglu_out,
    const Stream& stream,
    OutgatePlan* outgate = nullptr,
    ResNormPlan* res_norm = nullptr,
    bool* res_norm_done = nullptr,
    RopeEpiPlan* rope_epi = nullptr,
    bool* rope_epi_done = nullptr,
    const GegluParams* geglu = nullptr);

bool dispatch_dense_gemv_group(
    std::vector<array>& nodes,
    const array& input,
    std::optional<KvDirectWindow>* sum_windows,
    const Stream& stream);

enum class SliceUpdatePairDispatch : uint8_t { done, not_ready, unsupported };
SliceUpdatePairDispatch dispatch_slice_update_pair(
    std::array<array, 2>& nodes,
    const Stream& stream);

// Ready to be read by a dispatch recorded now on `stream`: evaluated,
// and not waiting on another stream's unsignaled event (the eval loop
// performs that wait only ahead of the node's own turn).
inline bool input_ready(const array& value, const Stream& stream) {
  if (value.status() == array::Status::unscheduled) {
    return false;
  }
  if (value.event().valid() && !value.event().is_signaled() &&
      value.event().stream() != stream) {
    return false;
  }
  return true;
}

// Producer-direct KV write hooks for the planner's RoPE and GEMV producers.
// find_rope_kv_redirect returns the planned window for this RoPE output
// while its pair is still pending; commit marks the pair done (both
// producers wrote their windows, the merged pair dispatch is skipped);
// abort un-plans the direct write so the pair falls back to the ordinary
// merged SliceUpdatePair dispatch.
KvDirectWindow* find_rope_kv_redirect(const array& out);
void commit_rope_kv_redirect(const array& out);
void abort_kv_direct();
// Marks the values side of the direct write as stored: the GEMV group
// wrote the sum into the planned window. The keys side requires this
// before it will fire, and the reshaped sum view aliases the window
// once it is set.
void commit_values_kv_write(const array& sum_node);
// Gives the window's SliceUpdate output its storage before its
// producer's row stores: |base|'s own buffer when the window is in place,
// otherwise a fresh copy of |base| enqueued ahead of the stores. Pins
// both buffers to the open batch.
void bind_kv_window_storage(KvDirectWindow& window, const Stream& stream);

// Inkling QKVR head norm as the producer of both cache rows. The planner
// marks a pair whose two updates re-index the K and V outputs of one
// InklingQkvrNorm/InklingQkvrConvNorm node for one decode token. The
// norm's eval claims the pair: claim builds both windows (keys first)
// when the caches are ready and every window element offset and head
// stride is a multiple of |align|, binds their storage, and returns them;
// the caller then stores both rows and commits. A refusal un-plans the
// pair, and the merged pair dispatch writes the rows.
std::array<std::optional<KvDirectWindow>, 2>* claim_qkvr_kv_windows(
    const array& k_out,
    uint32_t align,
    const Stream& stream);
void commit_qkvr_kv_windows(const array& k_out);

// MLX_OMARCHY_KV_DIRECT=0 keeps both cache writes on the merged pair
// dispatch (the MLX_OMARCHY_FUSED_CHAIN gate also covers it).
bool kv_direct_enabled();

// MLX_OMARCHY_ROPE_NORM_FOLD=0 keeps the RMSNorm -> RoPE fold off (the
// MLX_OMARCHY_FUSED_CHAIN gate also covers it); on by default.
bool rope_norm_fold_enabled();
// MLX_OMARCHY_ROPE_EPI=1 opts the fused RMSNorm+RoPE q/k epilogue into
// the group's Token4 dispatch (off by default until measured).
bool rope_epi_enabled();

// MLX_OMARCHY_ROPE_NORM_PAIR=1/0 overrides the bf16 norm-rope pair scan.
// Default on for prefill sequences (T >= 16) where
// rope_norm_pair_sg128_default_part admits the zero-barrier
// FastRopeNormPairSg128BF16 kernel (G16S); opt-in elsewhere. The f16 trio
// pairs are unaffected; MLX_OMARCHY_FUSED_CHAIN and MLX_OMARCHY_FUSED_TRIO
// still cover the whole scan.
bool rope_norm_pair_enabled(
    const std::string& device_name = {},
    int seq_len = 1);
bool norm_norm_pair_enabled(const std::string& device_name);

// MLX_OMARCHY_SDPA_ONLINE_ROPE=1 opts the fused Q/K RMSNorm+RoPE+KV-write+
// online-softmax BF16 decode SDPA (HD=128 or HD=256) scan in.
struct CapabilityReport;
bool sdpa_online_rope_enabled(
    const CapabilityReport& caps,
    uint32_t k_len,
    int head_dim = 128,
    bool has_outgate = false);

struct SdpaOnlineRopeCtx {
  const array* q_raw{nullptr};
  const array* k_raw{nullptr};
  const array* offset{nullptr};
  const array* q_weight{nullptr};
  const array* k_weight{nullptr};
  KvDirectWindow* k_window{nullptr};
  uint32_t q_head_stride{0};
  uint32_t k_head_stride{0};
  // Composed batch strides in raw-buffer elements (view-permuted safe);
  // only meaningful when the SDPA batch is > 1.
  uint32_t q_batch_stride{0};
  uint32_t k_batch_stride{0};
  bool has_norm{false};
  float norm_eps{0.0f};
  float rope_base{0.0f};
  float rope_scale{1.0f};
  int rope_dims{128};
};

// Returns the planned fused Q/K RopeNorm+KV-write+SDPA context when the SDPA
// node has a bound pending plan, or nullptr otherwise.
const SdpaOnlineRopeCtx* find_sdpa_online_rope(
    const array& out,
    const Stream& stream);
void commit_sdpa_online_rope(const array& out);
void abort_sdpa_online_rope(const array& out, const Stream& stream);

// MLX_OMARCHY_SDPA_SPLIT_QROPE=1 opts the q-only rope fold for the split-K
// pass 1 (SdpaDecodeSplitP1VBk64R4BF16Hd128Qrope) in; unset follows
// omarchy::sdpa_split_qrope_default. The plan claims only the query's
// rope_rms_norm; the K rope and the KV cache write run the ordinary path.
bool sdpa_split_qrope_enabled(
    const CapabilityReport& caps,
    uint32_t k_len,
    int head_dim = 128);

// Returns the planned q-only rope fold for the split-K route when the SDPA
// node has a pending plan whose query rope was skipped on the tape, or
// nullptr otherwise. commit_sdpa_online_rope marks it done;
// abort_sdpa_online_rope replays the skipped rope.
const SdpaOnlineRopeCtx* find_sdpa_split_qrope(
    const array& out,
    const Stream& stream);

// find_sdpa_transpose_out returns the materializing Reshape node a
// decode-rows SDPA should store into directly (the planned
// (1,H,S,D) -> (1,S,H*D) out-transpose fold), or nullptr when the
// output has no planned fold or the fold already fired. The caller
// re-verifies the reshape's shape/stride contract before adopting it.
// commit marks the fold done so the view chain and reshape evals skip.
const array* find_sdpa_transpose_out(const array& out);
void commit_sdpa_transpose_out(const array& out);

// Fused SDPA output-gate epilogue (tail = Reshape(Transpose(SDPA)) *
// Sigmoid(gate), with optional strided gate Reshape bypass): SDPA writes the
// gated product directly into tail, skipping the gate copy, sigmoid, and
// multiply dispatches. Bit-identical to the unfused sequence.
struct SdpaOutgatePlan {
  array tail;
  array gate_src;
  // True when tail layout is (1, L, H, D); false for (1, H, L, D) or flat L==1.
  bool tail_token_major{false};
};
// MessageGate channel batch (q/k/v gates): three sibling
// InklingMessageGatePreDown -> InklingMessageGatePost pairs that share
// one hidden_states row collapse into one PreDownX3 + one PostX3
// dispatch fired at the first pair's pre eval; the other five nodes
// skip. Saves four dispatches per gate triple, bit-identical to the
// solo kernels.
struct InklingMgBatchPlan {
  std::array<array, 3> pre;
  std::array<array, 3> post;
  // Snapshots captured at claim/instantiate: non-trigger members are
  // skip-marked and detached before the last member evals, so dispatch
  // and failure replay bind these copies, not member->inputs().
  std::array<std::vector<array>, 3> pre_in;
  std::array<std::vector<array>, 3> post_in;
  std::array<std::shared_ptr<Primitive>, 3> pre_prim;
  std::array<std::shared_ptr<Primitive>, 3> post_prim;
  float eps{0.f};
};
bool sdpa_outgate_enabled(const CapabilityReport& caps);
bool sdpa_outgate_route_enabled(const CapabilityReport& caps, int head_dim);
bool inkling_mg_batch_enabled(const CapabilityReport& caps);
const SdpaOutgatePlan* find_sdpa_outgate(const array& out);
void commit_sdpa_outgate(const array& out);
bool sdpa_transpose_enabled(const CapabilityReport& caps);

class Device;
struct CapabilityReport;

// One fused decode route variable (MLX_OMARCHY_FUSED_GEMV or
// MLX_OMARCHY_FUSED_TRIO) for a device name: the MLX_OMARCHY_FUSED_CHAIN
// master gate must be on; then a set variable wins (any value other than
// "0" is on). Unset, MLX_OMARCHY_FUSED_GEMV is on except on the parts of
// fused_gemv_off_default_part (device.h), and MLX_OMARCHY_FUSED_TRIO is on
// on every part. Reads the environment on every call and caches nothing,
// so each caller decides for its own device.
bool fused_route_enabled(const char* variable, const std::string& device_name);

// MLX_OMARCHY_FUSED_GEMV=0 keeps every QuantizedMatmul, dense BF16
// decode GEMV group, and Add on the per-node path (the
// MLX_OMARCHY_FUSED_CHAIN gate also covers it). Unset, it follows
// fused_route_enabled for the device that executes the work.
bool fused_gemv_enabled(const Device& device);

// The active decode Qmm column geometry ("2x4", "4x8" or "2x16"): the
// chip-gated default plus the MLX_OMARCHY_QMM_GEOM override. For tests and
// docs; defined in primitives.cpp beside the geometry selection.
const char* qmm_geometry_name();
// MLX_OMARCHY_QMM_VEC_Q4_WORD (unset or 1: on). dispatch_quantized_gemv_group refuses every
// group when it is off, so the out-gate fold planner must consult it before adoption.
// Defined in primitives.cpp.
bool qmm_vec_q4_word_enabled();

// Returns the chip-keyed default for the out-gate prologue fold: off on G13
// and G14C, on elsewhere.
bool outgate_fold_default_for_device(const std::string& device_name);

// MLX_OMARCHY_OUTGATE_FOLD=0/1 overrides; unset falls back to
// outgate_fold_default_for_device(device().capabilities().device_name).
bool outgate_fold_enabled();

// Residual-norm decode fold: the default depends on width and on the
// executing device's subgroup and workgroup limits. The override can
// bypass the width policy, not hardware limits or the fused-chain switch.
bool qmm_residual_norm_enabled(
    const CapabilityReport& caps, int norm_cols, bool outgate);

// Balanced multi-member GEMV groups (3-member QKV and 2-member balanced pairs
// such as MLP gate/up and split GDN in_proj [6144,2048]+[16,16]) on the
// epilogue-only route: unset follows gemv_balanced_qkv_part (G14C only) and
// stays off when MLX_OMARCHY_FUSED_GEMV=0 is explicitly set;
// MLX_OMARCHY_GEMV_BALANCED_QKV=1 enables on any part with
// MLX_OMARCHY_QMM_EPILOGUE_GEMV=1 (including alongside
// MLX_OMARCHY_FUSED_GEMV=0); =0 disables everywhere.
bool gemv_balanced_qkv_route_enabled(const std::string& device_name);

// MLX_OMARCHY_FUSED_GEMV_SWIGLU=0 keeps the SwiGLU store epilogue
// (the gate/up GEMV group that stores silu(gate) * up directly) off
// (explicit MLX_OMARCHY_FUSED_GEMV=0 without MLX_OMARCHY_GEMV_BALANCED_QKV=1
// and MLX_OMARCHY_FUSED_CHAIN=0 also cover it); on by default where
// fused_gemv_enabled is on or where gemv_balanced_qkv_route_enabled is on.
bool fused_gemv_swiglu_route_enabled(const std::string& device_name);
bool fused_gemv_swiglu_enabled(const Device& device);

// MLX_OMARCHY_QMM_VEC_TOKEN_MULTI=1 opts the grouped GEMV planner into
// rows 2..16 (the token column; OFF by default on AGX pending the
// data-dependent divergence bisect).
bool gemv_token_multi_enabled(const Device& device);

// Trio: MLX_OMARCHY_FUSED_TRIO=0 keeps f16 RMSNorm rows, the fused
// SwiGLU chain dispatch, and RoPE pairs on their standalone kernels and
// paths (the MLX_OMARCHY_FUSED_CHAIN gate also covers it). The RMSNorm
// and SwiGLU legs have no row-count guard, so the gate reaches f16
// prefill as well as decode. Unset, it is on (fused_route_enabled, asked
// for the device that executes the work); it is independent of
// MLX_OMARCHY_FUSED_GEMV.
bool fused_trio_enabled(const Device& device);

// Validates a planned (query, key) RoPE pair against the FastTrioRopePairF16
// rope-pair contract, allocates the outputs, prepares the keys-side
// producer-direct KV window when one is planned, and records the ONE
// dispatch that rotates both tensors with the near-copied fast_rope
// arithmetic (fast_trio.comp mode 1). Returns false having allocated
// nothing when anything refuses; both nodes then take the ordinary
// RoPE path unchanged. Defined in primitives.cpp beside
// dispatch_quantized_gemv_group.

// Norm payload for one side of a norm-carrying rope pair: the pre-norm
// input and the RMSNorm weight the FastRopeNormPair kernels fold in,
// plus the norm's eps. A null entry means the plain 2-input pair form.
// The optional view (Transpose/Reshape between the norm output and the
// rope) replays over x's contiguous buffer the way
// dispatch_rope_norm_fold composes it.
struct RopePairNorm {
  array x;
  array w;
  float eps;
  std::optional<array> view;
  std::shared_ptr<Primitive> view_prim;
};

bool dispatch_rope_pair(
    std::array<array, 2>& nodes,
    const std::array<const RopePairNorm*, 2>& norms,
    const Stream& stream);
bool dispatch_rope_pair(std::array<array, 2>& nodes, const Stream& stream);

// Fused residual Add + RMSNorm pair (M2D-2): one FastAddRmsNormAppleBF16
// dispatch replaces BinaryVecBF16(Add) -> FastRmsNormAppleBF16 for a
// same-shape bf16 edge, writing the rounded residual (nodes[0]) and the
// normed output (nodes[1]) in the composed path's bit-exact order.
// Returns false having allocated nothing when anything refuses; both
// nodes then take their ordinary paths unchanged. Defined in
// primitives.cpp beside dispatch_rope_pair.
bool dispatch_add_norm_pair(std::array<array, 2>& nodes, const Stream& stream);
bool dispatch_norm_norm_pair(std::array<array, 2>& nodes, const Stream& stream);
// AsType(bf16 -> f32) -> RMSNorm pair fold: one
// FastRmsNormBF16InF32Vec4 dispatch at nodes[1]'s tape position binds
// the cast's bf16 input, widens in-register, and writes only the normed
// f32 output (nodes[0]'s single-consumer cast never materializes).
// Returns false having allocated nothing when anything refuses; both
// nodes then take their ordinary paths unchanged. Defined in
// primitives.cpp beside dispatch_add_norm_pair.
bool dispatch_cast_norm_pair(
    std::array<array, 2>& nodes,
    const Stream& stream);

// Parts where the norm+add(+norm) fold (norm_add_norm.comp) is on without a
// flag: width 1536 on G13C and G13G, both measured on Gemma-4 E2B decode
// (receipts/2026-12-24-g13c-norm-add-norm, receipts/2026-12-26-g13g-norm-add-norm).
inline bool norm_add_fold_default(
    const std::string& device_name, size_t row_length) {
  return row_length == 1536u &&
      (device_name.find("G13C") != std::string::npos ||
       device_name.find("G13G") != std::string::npos);
}

// RMSNorm -> residual Add (-> RMSNorm) fold: whether this device folds a bf16
// row of this length, and the dispatch. `norm` is null when no RMSNorm reads
// the sum. Defined in primitives.cpp beside dispatch_add_norm_pair.
bool norm_add_fold_enabled(
    const Stream& stream,
    size_t row_length,
    size_t rows);
bool dispatch_norm_add_fold(
    array& pre,
    array& add,
    array* norm,
    const Stream& stream);

// Unit-offset RMSNorm weight fusion (Gemma-2/Gemma-3 `rms_norm(x, 1.0 + w)`):
// eager fusion skips private `Add(base_w, 1.0)` nodes feeding eligible bf16
// RMSNorm / AddNormPair / RopeNormFold / RopePair sites; consumers peek and
// commit `base_w` and set the shader unit-offset flag (bit 4, or bit 5 for
// the K side of paired RoPE+RMSNorm).
std::optional<array> peek_unit_weight(const array& weight);
bool commit_unit_weight(const array& weight);
bool replay_unit_weight(const array& weight, const Stream& stream);

// Fused FP GatherQMM (nvfp4/mxfp4/mxfp8, m == 1) + InklingSwigluInterleaved
// epilogue fold: dispatches the direct FP gather matvec with flags bit 3 set
// to apply 0-ULP SoftcappedSwiGLU directly to interleaved (gate, up) pairs in
// registers, writing `swiglu_out` (width H = N/2) and eliminating both the
// intermediate `gate_up` buffer and the separate InklingSwigluInterleaved
// dispatch. Returns false having allocated nothing if any precondition fails.
bool dispatch_gather_qmm_fp_swiglu(
    const Primitive& gather_prim,
    const std::vector<array>& inputs,
    Dtype gather_dtype,
    array& swiglu_out,
    float gate_cap,
    float up_cap,
    const Stream& stream);
// Fused FP GatherQMM (nvfp4 lanes variants, m == 1) + InklingMoeCombine
// epilogue fold: each combine workgroup loops all top-k experts for its
// column chunk and accumulates wt[e] * acc_e in registers, writing
// `combine_out` (width N) directly. Bit-identical to the unfused
// GatherQMM + InklingMoeCombine pair and eliminates both the [K, N]
// expert buffer and the separate combine dispatch. Returns false having
// allocated nothing if any precondition fails.
bool dispatch_gather_qmm_fp_combine(
    const Primitive& gather_prim,
    const std::vector<array>& inputs,
    Dtype gather_dtype,
    array& combine_out,
    const array& wt,
    const Stream& stream);
// The NormApply fold: an Inkling split conv-norm pass (InklingPostAttnConvNorm
// or InklingPostMlpConvRes) skips its NormApply dispatch and leaves the
// normed output unscaled; the depth-attention consumer applies the RMS
// scale from the split's per-chunk sum-of-squares partials as it loads the
// row. `partials` holds rows * chunks float32 values. With `recompute` the
// producer wrote no partials (the o_proj and the expert output GEMM conv-res
// folds), and the consumer forms them from the unscaled row in the split
// pass's order.
struct NormApplyDeferral {
  std::optional<array> partials;
  uint32_t rows{0};
  uint32_t cols{0};
  uint32_t chunks{0};
  float eps{0.0f};
  bool recompute{false};
  // With `recompute`, the producer split pass's intra-chunk order over its
  // eight subgroup partials. The post-attn conv-norm split pins
  // 0,1,2,3,7,4,5,6 (the order nir_opt_reassociate emitted for its sum on
  // Borealis); the post-MLP conv-res combine split pins ascending 0..7.
  // The apply-fold consumers replay the recorded order.
  bool sg_order_asc{false};
};
// InklingMoeCombine + InklingPostMlpConvRes fold (decode, L == 1): the
// conv-res split kernel reads the combine's top-k expert rows and routing
// weights and forms each channel's x in the combine kernel's product and
// add order, so its outputs keep their bits and the combine dispatch and
// its output buffer go away. Returns false having allocated nothing if
// any precondition fails. `outputs` are the conv-res siblings in order.
// With `deferral` set it also takes the NormApply fold as
// dispatch_inkling_conv_norm does.
bool dispatch_inkling_post_mlp_conv_res_combine(
    Primitive& conv_prim,
    const std::vector<array>& conv_inputs,
    std::vector<array>& outputs,
    const array& experts,
    const array& route,
    NormApplyDeferral* deferral);
// QuantizedMatmul (the o_proj) + InklingPostAttnConvNorm fold (decode,
// B == L == 1): one GEMV dispatch with the split pass as a per-column
// epilogue writes the conv-norm outputs, and `deferral` asks the
// depth-attention consumer to form the RMS partials (recompute). Returns
// false having allocated nothing off the R2S4W2 batch-1 GEMV or the split
// route.
bool dispatch_qmm_post_attn_conv_norm(
    const Primitive& qmm_prim,
    const std::vector<array>& qmm_inputs,
    Primitive& conv_prim,
    const std::vector<array>& conv_inputs,
    std::vector<array>& outputs,
    NormApplyDeferral& deferral);
// QuantizedMatmul (a sublayer's Q4 g64 output projection) + HcInject fold
// (decode, one row): one GEMV dispatch writes hyper + x * inject per stream
// into `out`, with the bits of the two dispatches. Returns false having
// allocated nothing where the projection would not take a word column.
bool dispatch_qmm_hc_inject(
    const Primitive& qmm_prim,
    const std::vector<array>& qmm_inputs,
    Primitive& inject_prim,
    const std::vector<array>& inject_inputs,
    array& out);
// The expert output GEMM (a private nvfp4 GatherQMM) + InklingMoeCombine +
// InklingPostMlpConvRes fold (decode, B == L == 1, 8 index rows): one
// lanes-8 gather dispatch with the combine and the split pass as an
// epilogue writes the conv-res outputs, and `deferral` asks the
// depth-attention consumer to form the RMS partials (recompute). `route`
// is the combine's routing weights. Returns false having allocated
// nothing unless the gather would take the lanes-8 two-rows-per-lane
// kernel and the conv-res the split route.
bool dispatch_gather_post_mlp_conv_res(
    const Primitive& gather_prim,
    const std::vector<array>& gather_inputs,
    Primitive& conv_prim,
    const std::vector<array>& conv_inputs,
    std::vector<array>& outputs,
    const array& route,
    NormApplyDeferral& deferral);
// Dispatches an InklingPostAttnConvNorm or InklingPostMlpConvRes. A split
// route with a separate NormApply skips the NormApply and sets
// `deferral.partials`; every other route dispatches as eval_gpu does and
// leaves `deferral` empty.
void dispatch_inkling_conv_norm(
    Primitive& prim,
    const std::vector<array>& inputs,
    std::vector<array>& outputs,
    NormApplyDeferral& deferral);
// Dispatches a DepthAttention or DepthAttentionNorm whose partial input is
// the unscaled normed output `deferral` describes: the vec4 route applies
// the scale as it loads the row; any other route runs the NormApply first.
void dispatch_depth_attention_apply_fold(
    Primitive& prim,
    const std::vector<array>& inputs,
    std::vector<array>& outputs,
    const NormApplyDeferral& deferral);
bool dispatch_norm_gated_bf16(
    const array& x,
    const array& w,
    const array& gate,
    array& out,
    float eps,
    bool sigmoid_only,
    const Stream& stream);

namespace import_replay {
// Static dispatch-replay cache for imported (.mlxfn) graphs: the second
// call of one (function, input-signature) pair records the tape eval's
// PendingNode list; later calls rebind the caller's leaf buffers and
// emit the list directly, skipping tape build, fusion planning, and the
// per-node eval walk. Only fixed-shape graphs hit — a shape change is a
// different key. MLX_OMARCHY_IMPORT_REPLAY=0 disables; on any abort the
// entry is dropped and the call stays eager.
//
// call() returns the replayed outputs on a hit — state outputs come
// back as the input arrays themselves (in-place donation) and other
// outputs as fresh device copies of the pinned buffers — or an empty
// vector on a miss/abort, in which case the caller runs the normal
// path and invokes maybe_capture() afterwards.
// |owner| identifies the graph that contains |fun| and is held weakly:
// while the table lives its Function* address stays unique to that
// graph, and once it dies the stale entry's expired ref is evicted on
// next lookup — a recycled address can never replay a recipe for the
// wrong graph (pointer-ABA), and the cache never outlives its graphs.
std::vector<array> call(
    const void* fun,
    const std::shared_ptr<const void>& owner,
    const std::vector<array>& inputs);
// Layer-2 extension: K-step chained replay with device-side token
// feedback (the Merlin bf12 mechanism), in one submission unless a kick
// splits it (chain_kick_due). Copy k's
// tok leaf (input index |tok_in|) rebinds to copy k-1's pinned token
// output (held_outputs[tok_out]) and copy k's pos leaf (input index
// |pos_in|, skipped when negative) binds a host-prepared pos0+k array,
// so K decode steps run back-to-back with no host round trip between
// them. Each copy's token is snapshotted by a vector copy emitted
// inside the same batch — the shared held buffer alone would carry
// only the last draw. State inputs thread the same way: a captured
// copy node reading a leaf and writing a held output's buffer marks a
// state-carry edge, and copy k's leaf rebinds to that held buffer so
// later copies read the accumulated state the prior copies left
// (donation cannot rescue the input itself — a tape leaf's refcount
// keeps it unsharable, so slice_update's in-place arm never fires for
// imported graphs). The graph must produce the sampled token itself
// (argmax or fused categorical inside the recipe); a logits-emitting
// graph has nothing to feed back and is refused by the tok_out check.
// Requires an already-captured recipe: run call() twice first (the
// second call captures) or this returns empty like a miss.
// Returns {tok_0..tok_{K-1}} followed by the outputs under call()'s
// convention (donated state inputs returned as themselves) — or an
// empty vector on miss/abort, in which case the caller runs the
// per-token path unchanged.
// The returned token arrays are recycled: two snapshot pools alternate
// per call on each entry, so call N's tokens stay valid until call
// N+2 on the same entry overwrites them. Read or copy them before
// issuing a second chained call.
std::vector<array> call_chain(
    const void* fun,
    const std::shared_ptr<const void>& owner,
    const std::vector<array>& inputs,
    int tok_in,
    int pos_in,
    int tok_out,
    int chain_len);
// True when call_chain commits the open batch after a chained copy, so
// the GPU starts on the recorded copies while the host records the rest.
// A kick changes scheduling only: every submission waits on the previous
// one (proofs/Replay.lean, kick_order). |every| is MLX_OMARCHY_CHAIN_KICK:
// negative (unset) kicks when the open batch reaches the eager flush
// budget, N > 0 also kicks after every N copies, 0 never kicks.
// MLX_OMARCHY_CHAIN_KICK_EARLY=1 additionally kicks whenever the
// completion fence shows the queue fully drained (opt-in; off by
// default pending a measured gain).
inline bool chain_kick_due(int every, int copies_open, bool over_budget) {
  return every != 0 && (over_budget || (every > 0 && copies_open >= every));
}
void maybe_capture(
    const void* fun,
    const std::shared_ptr<const void>& owner,
    const std::vector<array>& inputs,
    std::vector<array>& outs);
} // namespace import_replay

// Whether to skip forming single-token F16 GemvGroups (multi-weight and
// SwiGLU store-epilogue folds) so every single-token F16 projection runs on
// the wave-balanced 128-lane QmmVecQ4WordSubgroupF16R2S4W2 (and lm_head on
// R2S32W2), while leaving swiglu_plans intact so GatherQmmQ4W2R2S8SwigluF16
// stays fused. On RADV GFX1201 (RX 9070, 56 CUs), 512-lane F16 R2S16W2
// kernels suffer severe wave-tail imbalance (gx=64/176/192) and unaligned N
// (e.g. Qwen1.5-MoE router N=60 + shared_expert_gate N=1) falls back to the
// 27.4 KiB QmmVecQ4MultiSubgroupF16R2S8W2 shader.
// MLX_OMARCHY_F16_GEMV_UNFUSED=1/0 overrides on any part; when unset, an
// explicit non-zero MLX_OMARCHY_FUSED_GEMV forces fused F16 GEMV groups on
// (matching fused_gemv_off_default_part).
bool qmm_f16_gemv_unfused_default(const std::string& device_name);

} // namespace mlx::core::omarchy