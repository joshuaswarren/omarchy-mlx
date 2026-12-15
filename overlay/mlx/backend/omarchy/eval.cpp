// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

// GPU evaluation entry points (mlx/backend/gpu/eval.h). Mirrors the CUDA
// backend's flow: run the primitive's eval_gpu, register input buffers as
// encoder temporaries, and commit when work was recorded.

#include "mlx/backend/gpu/eval.h"

#include <cstdlib>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <optional>
#include <typeinfo>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifdef MLX_OMARCHY_GPU_PROFILING
#include <cstdio>
#endif

#include "mlx/backend/omarchy/allocator.h"
#include "mlx/backend/omarchy/device.h"
#include "mlx/backend/omarchy/encoder.h"
#include "mlx/backend/omarchy/step_timeline.h"
#include "mlx/backend/omarchy/stream_budget.h"
#include "mlx/backend/omarchy/trace.h"
#include "mlx/primitives.h"
#include "mlx/device.h"
#include "mlx/stream.h"
#include "mlx/backend/omarchy/fused_chain.h"
#include "mlx/scheduler.h"

namespace mlx::core::gpu {

void init() {
  // Discovery errors surface later through omarchy::init_error() when a caller
  // actually asks for the GPU device; initialization must not throw here.
  omarchy::init();
}

namespace {
// 0 = undecided for this graph, 1 = first batch commits early, 2 = normal.
// Whether early commit applies is decided per graph from
// MLX_OMARCHY_BATCH_FIRST, which mlx-lm's generate_step sets only around
// prompt processing and the first token (pipelined decode keeps one submit
// per token; an early submit there only adds submit cost).
thread_local int g_first_state = 0;

// Prefill legs do not flag every batch: hybrid stacks like Inkling's
// record most prefill dispatches under kernel names shared with decode
// (router, combine, norms), so the per-batch flag leaves a mixed
// 15000/100000 cadence that measured -15% vs the uniform-15000 shape's
// +6.6% on G17C (receipts/2026-12-10-w80-g17c-prefill-budget-15000.md).
// Latch the flag for the rest of the graph once any batch records a
// flagged kernel; reset in finalize() with g_first_state. Decode evals
// never flag, so decode is untouched.
thread_local bool g_prefill_latch = false;

// MLX_OMARCHY_FOLD_TIMING: accumulates eval() host time per phase into
// omarchy::eval_phase_slots(); the eager-fusion scope dtor prints them.
struct EvalPhaseTimer {
  int phase;
  bool on;
  std::chrono::steady_clock::time_point t0;
  EvalPhaseTimer(int p, bool enabled)
      : phase(p),
        on(enabled),
        t0(enabled ? std::chrono::steady_clock::now()
                   : std::chrono::steady_clock::time_point{}) {}
  ~EvalPhaseTimer() {
    if (on) {
      omarchy::eval_phase_slots()[phase] +=
          std::chrono::duration<double, std::micro>(
              std::chrono::steady_clock::now() - t0)
              .count();
    }
  }
};

// Pure-op memo. Pure ops (no inputs, output is a deterministic function of
// the primitive parameters) get rebuilt once per layer per decode step in
// model code — Inkling-2 issues ~100 identical mx.arange index tensors per
// token, each a separate kernel dispatch. Since the output is a pure
// function of the parameters, the second and later instances alias the
// first result's buffer instead of dispatching. The memo holds a strong
// array reference so the buffer can never be donated or recycled into an
// in-place write. Default ON; MLX_OMARCHY_PURE_MEMO=0 disables.
struct PureMemoKey {
  const std::type_info* prim;
  uint64_t params[3];
  int32_t dtype;
  size_t size;
  int stream;
  int device;
  bool operator==(const PureMemoKey& o) const {
    return prim == o.prim && dtype == o.dtype && size == o.size &&
        stream == o.stream && device == o.device &&
        params[0] == o.params[0] && params[1] == o.params[1] &&
        params[2] == o.params[2];
  }
};
struct PureMemoKeyHash {
  size_t operator()(const PureMemoKey& k) const {
    size_t h = reinterpret_cast<size_t>(k.prim);
    auto mix = [&h](uint64_t v) {
      h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
    };
    mix(k.params[0]);
    mix(k.params[1]);
    mix(k.params[2]);
    mix(static_cast<uint64_t>(k.dtype));
    mix(k.size);
    mix(static_cast<uint64_t>(k.stream));
    mix(static_cast<uint64_t>(k.device));
    return h;
  }
};
constexpr size_t kPureMemoMax = 4096;
// Byte caps keep the memo to small index/metadata buffers: decode aranges
// are <= 64B; anything larger than kPureMemoMaxEntryBytes is never pinned,
// and total pinned bytes stay under kPureMemoMaxTotalBytes.
constexpr size_t kPureMemoMaxEntryBytes = 4096;
constexpr size_t kPureMemoMaxTotalBytes = 2u * 1024u * 1024u;
std::mutex g_pure_memo_mu;
// Intentionally leaked heap singleton: entries hold strong array
// references to GPU buffers, and a static-storage map would destruct
// during __cxa_finalize after the device/allocator is already gone.
std::unordered_map<PureMemoKey, array, PureMemoKeyHash>& g_pure_memo() {
  static auto* m =
      new std::unordered_map<PureMemoKey, array, PureMemoKeyHash>;
  return *m;
}
size_t g_pure_memo_bytes = 0;

bool pure_memo_params(const Primitive& prim, uint64_t bits[3]) {
  if (auto* a = dynamic_cast<const Arange*>(&prim)) {
    auto [start, stop, step] = a->state();
    bits[0] = std::bit_cast<uint64_t>(start);
    bits[1] = std::bit_cast<uint64_t>(stop);
    bits[2] = std::bit_cast<uint64_t>(step);
    return true;
  }
  return false;
}
} // namespace

void eval(array& arr) {
  static const bool fold_timing =
      std::getenv("MLX_OMARCHY_FOLD_TIMING") != nullptr;
  EvalPhaseTimer total_timer(0, fold_timing);
  if (fold_timing) {
    omarchy::eval_phase_slots()[5] += 1.0;
  }
  omarchy::trace::counters().gpu_primitive_dispatches++;
  if (!arr.has_primitive() || arr.status() == array::Status::evaluated) {
    // A nested settle eval (rope-pair pre-settle) already ran this
    // node and detached it: its kernel is recorded and its data is
    // resident. Re-running it would dispatch on detached inputs.
    if (omarchy::env_set("MLX_OMARCHY_TRIO_TRACE")) {
      std::fprintf(
          stderr,
          "[omarchy-eval] skip id=%zu settled=%d status=%d prim=%d\n",
          arr.id(),
          static_cast<int>(arr.data_shared_ptr() != nullptr),
          static_cast<int>(arr.status()),
          static_cast<int>(arr.has_primitive()));
    }
    return;
  }
#ifdef MLX_OMARCHY_GPU_PROFILING
  ++omarchy::trace::prim_counts()[arr.primitive().name()];
#endif
  auto outputs = arr.outputs();
  if (omarchy::env_set("MLX_OMARCHY_TRIO_TRACE")) {
    std::fprintf(
        stderr,
        "[omarchy-eval] run id=%zu prim=%s ninputs=%zu settled=%d\n",
        arr.id(),
        arr.has_primitive() ? arr.primitive().name() : "<detached>",
        arr.inputs().size(),
        static_cast<int>(arr.data_shared_ptr() != nullptr));
  }
  auto& stream = arr.primitive().stream();
  auto& encoder = omarchy::get_command_encoder(stream);
  omarchy::timeline::ScopedEvent tl_eval(
      omarchy::timeline::Kind::Enqueue,
      omarchy::timeline::SubKind::EvalNode,
      encoder.timeline_id());
  // Open-batch state BEFORE this op records: a batch spans every op
  // recorded between commits.
  bool batch_open = encoder.needs_commit();
  const uint64_t batch_open_t0 =
      (!batch_open &&
       MLX_OMARCHY_TIMELINE_UNLIKELY(omarchy::timeline::enabled()))
      ? omarchy::timeline::monotonic_ns()
      : 0;
  if (g_first_state == 0 && !batch_open) {
    g_first_state = omarchy::batch_first_budget() > 0 ? 1 : 2;
    static const bool trace_first = std::getenv("MLX_OMARCHY_BATCH_TRACE") != nullptr;
    if (trace_first) {
      std::fprintf(stderr, "[batchfirst] graph start state=%d last_completion=%llu drained=%llu\n",
                   g_first_state,
                   static_cast<unsigned long long>(encoder.last_submitted_completion()),
                   static_cast<unsigned long long>(encoder.device().completions().drained_value()));
    }
  }
  {
    EvalPhaseTimer dispatch_timer(1, fold_timing);
    // If the array is a tracer hold a reference
    std::vector<array> inputs;
    if (arr.is_tracer()) {
      inputs = arr.inputs();
    }
    bool fused;
    {
      omarchy::timeline::ScopedEvent tl_fuse(
          omarchy::timeline::Kind::Enqueue,
          omarchy::timeline::SubKind::FusionCheck,
          encoder.timeline_id());
      fused = omarchy::eager_fold_enabled() &&
          omarchy::try_eval_eager_fusion(arr, stream);
    }
    if (!fused) {
      omarchy::timeline::ScopedEvent tl_eg(
          omarchy::timeline::Kind::Enqueue,
          omarchy::timeline::SubKind::PrimEvalGpu,
          encoder.timeline_id());
      if (MLX_OMARCHY_TIMELINE_UNLIKELY(omarchy::timeline::enabled()) &&
          arr.has_primitive()) {
        const char* pname = arr.primitive().name();
        uint64_t h = 1469598103934665603ull;
        for (const char* p = pname; *p; ++p) {
          h = (h ^ static_cast<unsigned char>(*p)) * 1099511628211ull;
        }
        tl_eg.set_detail(h);
        static std::mutex prim_seen_mu;
        static std::unordered_set<std::string_view> prim_seen;
        std::lock_guard<std::mutex> prim_lk(prim_seen_mu);
        if (prim_seen.insert(pname).second) {
          std::fprintf(stderr, "[primhash] %llu %s\n",
              static_cast<unsigned long long>(h), pname);
        }
      }
      omarchy::trace::current_prim() = arr.has_primitive()
          ? std::string_view(arr.primitive().name())
          : std::string_view("<detached>");
      static const bool pure_memo_enabled = [] {
        const char* e = std::getenv("MLX_OMARCHY_PURE_MEMO");
        return e == nullptr || e[0] == '\0' || std::strcmp(e, "0") != 0;
      }();
      bool memo_satisfied = false;
      std::optional<PureMemoKey> memo_key;
      if (pure_memo_enabled && !arr.is_tracer() && outputs.size() == 1) {
        PureMemoKey k{};
        if (pure_memo_params(arr.primitive(), k.params)) {
          k.prim = &typeid(arr.primitive());
          k.dtype = static_cast<int32_t>(outputs[0].dtype().val());
          k.size = outputs[0].size();
          k.stream = stream.index;
          k.device = stream.device.index;
          {
            std::lock_guard<std::mutex> lk(g_pure_memo_mu);
            if (auto it = g_pure_memo().find(k); it != g_pure_memo().end()) {
              outputs[0].copy_shared_buffer(it->second);
              memo_satisfied = true;
            }
          }
          if (!memo_satisfied) {
            memo_key = k;
          }
        }
      }
      if (!memo_satisfied) {
        arr.primitive().eval_gpu(arr.inputs(), outputs);
        // MLX_OMARCHY_EVAL_DUMP (diagnostic): after each node dispatch,
        // synchronize and read every output buffer back to host, printing
        // a nonzero-byte census. Finds the first node whose computed
        // output diverges (e.g. all-zero) on a given driver. Slow: one
        // full queue drain + device->host copy per node per output.
        static const bool eval_dump =
            std::getenv("MLX_OMARCHY_EVAL_DUMP") != nullptr;
        if (eval_dump) {
          encoder.synchronize("eval_dump");
          for (size_t oi = 0; oi < outputs.size(); ++oi) {
            const auto& o = outputs[oi];
            const auto* vb =
                static_cast<const omarchy::VulkanBuffer*>(o.buffer().ptr());
            if (o.nbytes() == 0 || vb == nullptr ||
                vb->buffer == VK_NULL_HANDLE) {
              continue;
            }
            std::vector<uint8_t> host(o.nbytes());
            encoder.device().download_device_to_host(
                vb->buffer, host.data(), host.size());
            size_t nz = 0;
            for (const auto b : host) {
              nz += (b != 0) ? 1u : 0u;
            }
            std::string shp;
            for (const auto s : o.shape()) {
              shp += std::to_string(s);
              shp += 'x';
            }
            if (!shp.empty()) {
              shp.pop_back();
            }
            std::fprintf(
                stderr,
                "[dump] %s out%zu (%s) dtype=%d nz=%zu/%zu\n",
                arr.primitive().name(),
                oi,
                shp.c_str(),
                static_cast<int>(o.dtype().val()),
                nz,
                host.size());
          }
        }
        if (memo_key) {
          const size_t nbytes = outputs[0].nbytes();
          if (nbytes <= kPureMemoMaxEntryBytes) {
            std::lock_guard<std::mutex> lk(g_pure_memo_mu);
            if (g_pure_memo().size() < kPureMemoMax &&
                g_pure_memo_bytes + nbytes <= kPureMemoMaxTotalBytes) {
              if (g_pure_memo().emplace(*memo_key, outputs[0]).second) {
                g_pure_memo_bytes += nbytes;
              }
            }
          }
        }
      }
      omarchy::trace::current_prim() = std::string_view("");
    }
  }

  // Temporaries flush contract. A buffer must be pinned against
  // incomplete GPU work if and only if some recorded dispatch references
  // it. The eval that records work pins its inputs, outputs, and
  // siblings here; the batch carries those pins to its submission, and
  // the dispatcher releases them one completion after that submission.
  // An eval whose primitive records nothing (host-materialized scalars,
  // view rearrangements) pins nothing: no in-flight dispatch can
  // reference its buffers, and every consumer that reads them records
  // its own eval, which pins them as inputs. Without this rule the
  // temporaries of workless evals would accumulate until an unrelated
  // submission flushed them.
  if (encoder.needs_commit()) {
    EvalPhaseTimer bookkeeping_timer(2, fold_timing);
    if (!batch_open) {
      if (MLX_OMARCHY_TIMELINE_UNLIKELY(batch_open_t0 != 0)) {
        omarchy::timeline::record_span(
            omarchy::timeline::Kind::StepBegin,
            omarchy::timeline::SubKind::BatchOpen,
            batch_open_t0,
            batch_open_t0,
            encoder.timeline_id());
      }
      // One scheduler task and one completion notification per batch,
      // attached when the batch opens so that every close path
      // (finalize, event flush contract, node budget, host read sync)
      // carries the pairing exactly once.
      scheduler::notify_new_task(stream);
      encoder.add_completed_handler(
          [stream]() { scheduler::notify_task_completion(stream); });
    }
    // Keep used buffers alive until the submitted work completes. The
    // output is retained too (covers donated storage, where the output
    // reuses an input's buffer): every backing buffer of the submitted
    // commands must outlive the caller's references.
    {
      omarchy::timeline::ScopedEvent tl_bk(
          omarchy::timeline::Kind::Enqueue,
          omarchy::timeline::SubKind::EvalBookkeep,
          encoder.timeline_id());
      for (auto& in : arr.inputs()) {
        encoder.add_temporary(in);
      }
      for (auto& s : arr.siblings()) {
        encoder.add_temporary(s);
      }
      encoder.add_temporary(arr);
    }
    // Node budget: flush the batch so a long graph cannot pin unbounded
    // temporaries behind one open command buffer. Byte budget: flush
    // once the intermediates freed under this batch, which nothing can
    // recycle before it submits, reach their share of the batch limit (the
    // memory limit, capped at 90% of the heap; kBatchByteBudgetDivisor).
    // Work budget (MLX_OMARCHY_BATCH_WORK, issue #19): flush once the
    // batch's summed dispatch work-groups reach the per-submission GPU-time
    // proxy, so one submission never holds the queue long enough to stutter
    // the desktop.
    auto& alloc = omarchy::allocator();
    // First-batch-early (MLX_OMARCHY_BATCH_FIRST): per host thread, reset at
    // every finalize (graph end).
    const int budget = (g_first_state == 1)
        ? omarchy::batch_first_budget()
        : omarchy::batch_node_budget();
    if (encoder.nodes() >= budget) {
      g_first_state = 2;
    }
    // The latch arms only on a pure-prefill batch (no 1-token gather
    // decode kernels in it): MoE decode evals dispatch stray
    // QmmPrefillCoopmat* tiles inside batches that also carry GatherQmm*
    // gathers, so arming on any prefill-named kernel would pin the whole
    // decode eval to prefill_budget and mask the MoE budgets
    // (receipts/2026-12-11-w7x-g15s-batch-work-row.md). Real prefill
    // evals still latch on their first tile batch (attention/router
    // tiles precede the expert gathers), and while latched the gather
    // flags are masked so the eval keeps one uniform prefill cadence.
    g_prefill_latch = g_prefill_latch ||
        (encoder.batch_has_prefill() && !encoder.batch_has_moe_gather() &&
         !encoder.batch_has_moe_gather_q4());
    const bool stream_budget_hit = encoder.stream_budget_reached();
    if (stream_budget_hit ||
        omarchy::batch_over_budget(
            encoder.nodes(),
            encoder.batch_work(),
            budget,
            omarchy::batch_work_budget(
                encoder.device().hardware_capabilities().device_name,
                g_prefill_latch || encoder.batch_has_prefill(),
                !g_prefill_latch && encoder.batch_has_moe_gather(),
                !g_prefill_latch && encoder.batch_has_moe_gather_q4())) ||
        alloc.pending_quarantine_bytes() >=
            alloc.batch_limit() / omarchy::kBatchByteBudgetDivisor) {
      EvalPhaseTimer commit_timer(3, fold_timing);
      encoder.commit(
          stream_budget_hit ? "stream_budget" : "batch_over_budget");
    }
  }
}

void finalize(Stream s) {
  static const bool fold_timing =
      std::getenv("MLX_OMARCHY_FOLD_TIMING") != nullptr;
  EvalPhaseTimer finalize_timer(4, fold_timing);
  omarchy::trace::counters().omarchy_finalize_calls++;
  // MLX_OMARCHY_DEFER_COMMIT: keep the open batch across graph-eval
  // boundaries so consecutive evals share one command buffer and one
  // submit instead of one submit per eval. Batches still close at the
  // node/byte budgets inside eval() and whenever a waiter needs the work:
  // Event::signal queues onto the batch under defer, and every host and
  // GPU-side wait flushes the encoders that owe it first. Default on for
  // G18G (defer_commits_enabled); =1 opts in elsewhere, =0 opts out.
  auto& encoder = omarchy::get_command_encoder(s);
  if (omarchy::defer_commits_enabled(
          encoder.device().hardware_capabilities().device_name)) {
    return;
  }
  // Flush contract: the evaluator calls finalize at task-throttle points
  // and at graph end, and then waits on task-completion handlers. The
  // open batch must reach the queue here or those waits never complete.
  // Batching still happens: every dispatch recorded between finalizes
  // (one whole graph evaluation) shares one open command buffer.
  {
    static const bool trace_first = std::getenv("MLX_OMARCHY_BATCH_TRACE") != nullptr;
    if (trace_first) {
      std::fprintf(stderr, "[batchfirst] finalize\n");
    }
  }
  g_first_state = 0;
  g_prefill_latch = false;
  omarchy::timeline::ScopedEvent tl_fin(
      omarchy::timeline::Kind::StepEnd,
      omarchy::timeline::SubKind::Finalize,
      encoder.timeline_id(),
      static_cast<uint64_t>(encoder.nodes()));
  encoder.commit("finalize");
}


void synchronize(Stream s) {
  omarchy::get_command_encoder(s).synchronize();
}

void set_stream_budget(Stream s, double budget, double period) {
  omarchy::get_stream_budget(s.index)->set(budget, period);
}

void clear_stream_budget(Stream s) {
  omarchy::get_stream_budget(s.index)->clear();
}

void reset_stream_budget(Stream s) {
  omarchy::get_stream_budget(s.index)->reset();
}

double get_stream_usage(Stream s) {
  omarchy::device(s.device.index).join_completed_handlers();
  return omarchy::get_stream_budget(s.index)->usage();
}

bool check_budget(Stream s) {
  // Fast path: one relaxed atomic load when no stream has a budget.
  if (!omarchy::any_stream_budget()) {
    return true;
  }
  return omarchy::get_command_encoder(s).check_budget();
}

void wait_for_budget(Stream s) {
  omarchy::get_command_encoder(s).wait_for_budget();
}

extern "C" __attribute__((visibility("default"))) void
mlx_omarchy_trace_snapshot(
    mlx::core::omarchy::trace::MlxOmarchyTraceSnapshot* out) {
  auto& c = mlx::core::omarchy::trace::counters();
  out->gpu_primitive_dispatches = c.gpu_primitive_dispatches.load();
  out->vk_submissions = c.vk_submissions.load();
  out->vk_buffer_copies = c.vk_buffer_copies.load();
  out->vk_buffer_fills = c.vk_buffer_fills.load();
  out->vk_compute_dispatches = c.vk_compute_dispatches.load();
  out->omarchy_finalize_calls = c.omarchy_finalize_calls.load();
  out->commit_calls_with_work = c.commit_calls_with_work.load();
  out->commit_calls_noop = c.commit_calls_noop.load();
  out->barriers_emitted = c.barriers_emitted.load();
  out->barriers_skipped = c.barriers_skipped.load();
  out->barriers_compute_scoped = c.barriers_compute_scoped.load();
}

extern "C" __attribute__((visibility("default"))) std::uint64_t
mlx_omarchy_trace_snapshot_abi_size(void) {
  return sizeof(mlx::core::omarchy::trace::MlxOmarchyTraceSnapshot);
}

extern "C" __attribute__((visibility("default"))) void
mlx_omarchy_step_timeline_mark(int is_end, std::uint64_t step_id) {
  mlx::core::omarchy::timeline::record(
      is_end ? mlx::core::omarchy::timeline::Kind::StepEnd
             : mlx::core::omarchy::timeline::Kind::StepBegin,
      is_end ? mlx::core::omarchy::timeline::SubKind::StepEndMarker
             : mlx::core::omarchy::timeline::SubKind::StepBeginMarker,
      0,
      step_id);
}

// The mode the fused GatedDelta conv + delta op runs in: 0 = the stock route (the op is not called), 1 = conv + delta fused, 2 = conv + delta + gated norm
// fused. Resolved by omarchy::gdn_conv_delta_resolved_mode (device.h): an explicit MLX_OMARCHY_GDN_CONV_DELTA value overrides, unset follows the per-chip
// default. The mlx-lm patch reads this once at import: without the symbol (an older wheel) the patch keeps the stock route.
extern "C" __attribute__((visibility("default"))) int
mlx_omarchy_gdn_conv_delta_default(void) {
  auto& encoder = omarchy::get_command_encoder(default_stream(Device::gpu));
  const std::string& name = encoder.device().capabilities().device_name;
  return omarchy::gdn_conv_delta_resolved_mode(name);
}

#ifdef MLX_OMARCHY_GPU_PROFILING
extern "C" __attribute__((visibility("default"))) void
mlx_omarchy_prim_dump(const char* path) {
  std::FILE* f = std::fopen(path, "w");
  if (!f) {
    return;
  }
  for (auto& [name, count] : mlx::core::omarchy::trace::prim_counts()) {
    std::fprintf(
        f, "%.*s,%llu\n", static_cast<int>(name.size()), name.data(),
        static_cast<unsigned long long>(count));
  }
  std::fclose(f);
}

extern "C" __attribute__((visibility("default"))) void
mlx_omarchy_prim_reset(void) {
  mlx::core::omarchy::trace::prim_counts().clear();
}
#endif

} // namespace mlx::core::gpu
