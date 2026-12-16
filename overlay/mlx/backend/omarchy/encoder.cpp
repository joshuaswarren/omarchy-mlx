// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

#include "mlx/backend/omarchy/encoder.h"
#include <algorithm>
#include <limits>
#include <map>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string_view>
#include <unistd.h>
#include <sys/syscall.h>

#include "mlx/backend/omarchy/allocator.h"
#include "mlx/backend/omarchy/cpu_pd_hold.h"
#include "mlx/backend/omarchy/cpu_uclamp.h"
#include "mlx/backend/omarchy/device.h"
#include "mlx/backend/omarchy/step_timeline.h"
#include "mlx/backend/omarchy/trace.h"
#include "mlx/backend/omarchy/gpu_profiler.h"
#include "kernel_names.h"
#include "mlx/backend/omarchy/vulkan.h"
#include "mlx/scheduler.h"
#include "mlx/utils.h"

namespace mlx::core::omarchy {

namespace {

// Saturating byte-range end for dependency tracking. VK_WHOLE_SIZE and
// overflowing sizes clamp to the address space so a tracked range never
// under-covers the accesses it stands for.
inline VkDeviceSize tracked_range_end(VkDeviceSize offset, VkDeviceSize size) {
  if (size == VK_WHOLE_SIZE) {
    return UINT64_MAX;
  }
  VkDeviceSize end = offset + size;
  return end < offset ? UINT64_MAX : end;
}

// True once this thread begins TLS teardown. The sentinel in
// get_command_encoders() is constructed after the per-thread encoder table,
// so it destructs first and raises this flag: a thread-local encoder's
// destructor then must not synchronize()/commit() — the recorded batch can
// reference state TLS teardown already released (observed: SIGSEGV in
// __memcmpeq inside commit() under __call_tls_dtors on a worker thread's
// exit). Submitted work drains at vkDestroyDevice; uncommitted recording
// belongs to a dead thread anyway.
bool& encoder_thread_exiting() {
  static thread_local bool exiting = false;
  return exiting;
}

struct EncoderExitSentinel {
  ~EncoderExitSentinel() {
    encoder_thread_exiting() = true;
  }
};

// The byte window a binding contributes to the dependency tracker: the
// view's own span when binding(array) narrowed it, else the bound
// descriptor range.
inline TrackedRange binding_tracked_range(const ComputeBinding& b) {
  if (b.tracked_end != 0) {
    return {b.buffer, b.tracked_offset, b.tracked_end};
  }
  return {b.buffer, b.offset, tracked_range_end(b.offset, b.range)};
}

} // namespace

void wave_levels_into(
    std::span<const WaveNode> nodes,
    WaveIndex& index,
    std::vector<uint32_t>& levels) {
  // Earlier reads and writes of each buffer, one entry per exact byte range
  // with the highest level that touched it. A node takes 1 + the highest
  // level among overlapping earlier writes (RAW, WAW) and, for its writes,
  // overlapping earlier reads (WAR). Read-read pairs never hazard. Many
  // nodes that read one range, or write disjoint slices of one buffer, keep
  // each query short, so the pass stays near linear in the batch length.
  index.reset();
  levels.clear();
  levels.resize(nodes.size(), 0);
  auto highest = [](const std::vector<WaveRangeLevels>& v,
                    const BufferSlots& slots,
                    const TrackedRange& q) -> int64_t {
    // One slot table serves both indexes: a slot another index assigned
    // names a buffer this index has no entries for.
    const uint32_t s = slots.find(q.buffer);
    return s == UINT32_MAX || s >= v.size() ? -1 : v[s].max_overlap(q);
  };
  auto entry = [](std::vector<WaveRangeLevels>& v,
                  uint32_t s) -> WaveRangeLevels& {
    if (s >= v.size()) {
      v.resize(s + 1);
    }
    return v[s];
  };
  for (size_t i = 0; i < nodes.size(); ++i) {
    int64_t source = -1;
    for (const auto& r : nodes[i].reads) {
      source = std::max(source, highest(index.writers, index.slots, r));
    }
    for (const auto& w : nodes[i].writes) {
      source = std::max(
          {source,
           highest(index.writers, index.slots, w),
           highest(index.readers, index.slots, w)});
    }
    levels[i] = static_cast<uint32_t>(source + 1);
    for (const auto& r : nodes[i].reads) {
      entry(index.readers, index.slots.slot_of(r.buffer)).add(r, levels[i]);
    }
    for (const auto& w : nodes[i].writes) {
      entry(index.writers, index.slots.slot_of(w.buffer)).add(w, levels[i]);
    }
  }
}

std::vector<uint32_t> wave_levels(std::span<const WaveNode> nodes) {
  WaveIndex index;
  std::vector<uint32_t> levels;
  wave_levels_into(nodes, index, levels);
  return levels;
}

bool CommandEncoder::wave_sched() {
  // MLX_OMARCHY_WAVE_SCHED (docs/install-omarchy.md): unset means the
  // per-part default (wave_sched_default_part, device.h), 1 forces it on and
  // 0 off. When on (and only with gated barriers — wave mode rides the same
  // SPIR-V access reflection and tracker), dispatch/copy/fill nodes buffer at arrival
  // and submit() records the batch in greedy earliest-wave order with one
  // full dependency barrier between waves. Reordering is numerics-inert:
  // a node's inputs are final once its hazard sources complete, and every
  // hazard source of a node sits in a strictly earlier wave.
  static const bool on = []() {
    const char* e = std::getenv("MLX_OMARCHY_WAVE_SCHED");
    const bool want = e != nullptr
        ? env_flag("MLX_OMARCHY_WAVE_SCHED")
        : wave_sched_default_part(
              omarchy::device().capabilities().device_name);
    return want && gated_barriers();
  }();
  return on;
}

bool CommandEncoder::wave_diag() {
  // MLX_OMARCHY_WAVE_DIAG (census diagnostic): per flush, classify the
  // edge that determined each node's wave (RAW/WAW/WAR against the
  // max-level hazard source) and print a compact histogram. Counts only;
  // inert for recording.
  static const bool on = []() {
    const char* e = std::getenv("MLX_OMARCHY_WAVE_DIAG");
    return e != nullptr && env_flag("MLX_OMARCHY_WAVE_DIAG");
  }();
  return on;
}

bool CommandEncoder::export_dep_masks() {
  // MLX_OMARCHY_EXPORT_DEP_MASKS (design 22b395d phase 1): default ON
  // for the phase-1 branch — the computation reuses tracker state and
  // is provably inert (records are stored, never consumed).
  static const bool on = !env_flag("MLX_OMARCHY_NO_EXPORT_DEP_MASKS");
  return on;
}
bool CommandEncoder::dep_dump() {
  static const int n = []() {
    const char *v = getenv("MLX_OMARCHY_DEP_DUMP");
    return v ? atoi(v) : 0;
  }();
  return n > 0;
}
int CommandEncoder::dep_dump_n() {
  static const int n = []() {
    const char *v = getenv("MLX_OMARCHY_DEP_DUMP");
    return v ? atoi(v) : 0;
  }();
  return n;
}
bool CommandEncoder::gated_barriers() {
  // MLX_OMARCHY_GATED_BARRIERS (docs/install-omarchy.md): default ON since
  // 2026-09-29 (set 0 to restore the unconditional pre+post barriers).
  // Dispatch/copy/fill nodes record a barrier only when their buffer
  // ranges overlap unsynced work of the open batch. Read once: the gate
  // shapes recorded commands, so flipping it mid-batch would desync the
  // tracker from the command buffer.
  static const bool on = []() {
    return std::getenv("MLX_OMARCHY_GATED_BARRIERS") == nullptr ||
        env_flag("MLX_OMARCHY_GATED_BARRIERS");
  }();
  return on;
}

void CommandEncoder::record_dependency_barrier() {
  // The heaviest correct dependency: all commands, all memory access,
  // both directions. The tracker restarts after it because the barrier
  // orders everything recorded before it.
  VkMemoryBarrier full{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  full.srcAccessMask =
      VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
  full.dstAccessMask =
      VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
  vk::device_table().CmdPipelineBarrier(
      cmd_,
      VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
      VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
      0,
      1,
      &full,
      0,
      nullptr,
      0,
      nullptr);
  tracker_.clear();
  head_synced_ = true;
  transfer_accesses_.clear();
}

bool CommandEncoder::compute_barrier() {
  // A dispatch whose hazard is only earlier dispatches gets a compute-to-
  // compute barrier instead of the full one (select_compute_barrier: default
  // on for discrete GPUs, MLX_OMARCHY_COMPUTE_BARRIER=0/1 overrides). The
  // batch head or a copy, fill or inline update since the last full barrier
  // keeps the full barrier.
  static const bool on = []() {
    const int setting = std::getenv("MLX_OMARCHY_COMPUTE_BARRIER") == nullptr
        ? -1
        : (env_flag("MLX_OMARCHY_COMPUTE_BARRIER") ? 1 : 0);
    return select_compute_barrier(
        omarchy::device().capabilities().device_name,
        omarchy::device().physical_type(),
        setting);
  }();
  return on;
}

bool CommandEncoder::hazard_involves_transfer(
    std::span<const TrackedRange> reads,
    std::span<const TrackedRange> writes) const {
  const auto overlap = [](const TrackedRange& a, const TrackedRange& b) {
    return a.buffer == b.buffer && a.offset < b.end && b.offset < a.end;
  };
  for (const auto& t : transfer_accesses_) {
    if (t.write) {
      for (const auto& r : reads) {
        if (overlap(r, t.range)) {
          return true;
        }
      }
      for (const auto& w : writes) {
        if (overlap(w, t.range)) {
          return true;
        }
      }
    } else {
      for (const auto& w : writes) {
        if (overlap(w, t.range)) {
          return true;
        }
      }
    }
  }
  return false;
}

void CommandEncoder::record_dispatch_barrier(bool hazard_with_transfer) {
  if (!compute_barrier() || !head_synced_ || hazard_with_transfer) {
    record_dependency_barrier();
    return;
  }
  VkMemoryBarrier compute{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  compute.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  compute.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
  vk::device_table().CmdPipelineBarrier(
      cmd_,
      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
      0,
      1,
      &compute,
      0,
      nullptr,
      0,
      nullptr);
  trace::counters().barriers_compute_scoped++;
  // The compute barrier ordered earlier compute work only; keep the
  // still-unordered transfer accesses tracked so a later boundary sees
  // them (formerly the blanket transfer_since_barrier_ kept every
  // post-transfer boundary on the full path instead).
  tracker_.clear();
  for (const auto& t : transfer_accesses_) {
    if (t.write) {
      tracker_.add_write(t.range);
    } else {
      tracker_.add_read(t.range);
    }
  }
  head_synced_ = true;
}

void CommandEncoder::reset_dependency_tracking() {
  tracker_.clear();
  head_synced_ = false;
  transfer_accesses_.clear();
  widen_cache_.clear();
}

const array* CommandEncoder::find_widened_x_f32(
    VkBuffer buffer, uint64_t elem_offset, uint64_t elem_count) {
  tracker_.enable_epochs();
  const uint64_t epoch = tracker_.write_epoch(buffer);
  const bool wave = wave_sched();
  for (const auto& e : widen_cache_) {
    if (e.buffer != buffer || e.elem_offset != elem_offset ||
        e.elem_count != elem_count) {
      continue;
    }
    if (wave) {
      // Under wave scheduling the tracker updates at emit time, so the
      // epoch cannot see this batch's pending writes. Scan the nodes
      // buffered after the widen instead: a write to the source since
      // it was taken invalidates the share.
      bool rewritten = false;
      for (size_t i = e.note_pos; i < pending_.size() && !rewritten; ++i) {
        const PendingNode& n = pending_[i];
        for (uint32_t w = 0; w < n.nw; ++w) {
          if (n.wr[w].buffer == buffer) {
            rewritten = true;
            break;
          }
        }
      }
      if (rewritten) {
        continue;
      }
    } else if (e.epoch != epoch) {
      continue;
    }
    return &e.widened;
  }
  return nullptr;
}

void CommandEncoder::note_widened_x_f32(
    VkBuffer buffer,
    uint64_t elem_offset,
    uint64_t elem_count,
    array widened) {
  if (widen_cache_.size() >= 24) {
    return;
  }
  widen_cache_.push_back(
      {buffer,
       elem_offset,
       elem_count,
       tracker_.write_epoch(buffer),
       pending_.size(),
       std::move(widened)});
}

CommandEncoder::CommandEncoder(Device& device, int stream_index)
    : device_(device),
      budget_(stream_index >= 0 ? make_stream_budget(stream_index)
                                : std::make_shared<StreamBudget>()) {
  static std::atomic<uint16_t> next_encoder_id{1};
  encoder_id_ = next_encoder_id.fetch_add(1, std::memory_order_relaxed);
  auto& dt = vk::device_table();
  VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  pci.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT |
      VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  pci.queueFamilyIndex = device_.queue_family();
  VKX_CHECK(dt.CreateCommandPool(device_.handle(), &pci, nullptr, &pool_));

  std::array<VkCommandBuffer, kInFlightCommandBuffers> buffers{};
  VkCommandBufferAllocateInfo ai{
      VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  ai.commandPool = pool_;
  ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  ai.commandBufferCount = kInFlightCommandBuffers;
  VKX_CHECK(dt.AllocateCommandBuffers(device_.handle(), &ai, buffers.data()));
  VkEventCreateInfo event_info{VK_STRUCTURE_TYPE_EVENT_CREATE_INFO};
  for (int i = 0; i < kInFlightCommandBuffers; ++i) {
    slots_[i].cmd = buffers[i];
    VKX_CHECK(dt.CreateEvent(
        device_.handle(), &event_info, nullptr, &slots_[i].started));
  }
  const auto& caps = device_.capabilities();
  if (caps.submission_timestamps && caps.queue_timestamp_valid_bits > 0u &&
      caps.timestamp_period > 0.0f && dt.CreateQueryPool &&
      dt.CmdResetQueryPool && dt.CmdWriteTimestamp &&
      dt.GetQueryPoolResults) {
    VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qpi.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpi.queryCount = static_cast<uint32_t>(kInFlightCommandBuffers * 2);
    if (dt.CreateQueryPool(
            device_.handle(), &qpi, nullptr, &timestamp_pool_) !=
        VK_SUCCESS) {
      timestamp_pool_ = VK_NULL_HANDLE;
    }
  }
  prof::get().attach(this, device_);
}

bool CommandEncoder::check_budget() {
  if (budget_ops_ == 0 ||
      (budget_ops_ == StreamBudget::kNoLimit && budget_->is_limited())) {
    device_.join_completed_handlers();
    budget_ops_ = budget_->max_ops();
  }
  return budget_ops_ > 0;
}

void CommandEncoder::wait_for_budget() {
  if (needs_commit()) {
    commit("stream_budget_wait");
  }
  flush_deferred_signal_encoders();
  budget_ops_ = budget_->wait_for_ops(
      [this]() { device_.join_completed_handlers(); });
}

// Encoders that owe a deferred event signal, process-wide. get_command_
// encoders() is thread-local, so a wait on another thread cannot reach
// the producer's encoder through it; this map is the cross-thread route.
// Weak ownership: the flush may outlive the producer thread, and a raw
// pointer dereferenced after the registry lock drops is a UAF — the
// weak_ptr expires with the encoder instead.
namespace {
std::mutex& deferred_signal_registry_mutex() {
  static std::mutex m;
  return m;
}
std::unordered_map<CommandEncoder*, std::weak_ptr<CommandEncoder>>&
deferred_signal_registry() {
  static std::unordered_map<CommandEncoder*, std::weak_ptr<CommandEncoder>>
      encoders;
  return encoders;
}
} // namespace

void CommandEncoder::note_deferred_signals() {
  if (!deferred_signals_pending_.exchange(
          true, std::memory_order_acq_rel)) {
    std::lock_guard<std::mutex> lk(deferred_signal_registry_mutex());
    deferred_signal_registry()[this] = weak_from_this();
  }
}

CommandEncoder::~CommandEncoder() {
  // Drain pending work (and its temporaries) while the device is alive.
  // A wedged queue throws here; swallow so destruction can continue, the
  // bounded error already surfaced through synchronize().
  //
  // The command and descriptor pools are deliberately NOT destroyed
  // here. After a watchdog throw the newest submission is still in
  // flight, and even after a successful join Mesa signals a submission's
  // semaphores before its submit-final cleanup retires the command
  // buffer (see drain_through), so a pool destroy in this destructor can
  // free state the driver's queue thread still walks - observed as
  // teardown SIGSEGV, pure-virtual aborts, and Khronos-validation-layer
  // crashes after a watchdog throw. The pools are children of the
  // VkDevice; vkDestroyDevice releases them with it.
  if (!runtime_alive() || encoder_thread_exiting()) {
    return;
  }
  try {
    synchronize();
    if (resnorm_ticket_buf_.ptr()) {
      omarchy::allocator().free(resnorm_ticket_buf_);
      resnorm_ticket_buf_ = mlx::core::allocator::Buffer{nullptr};
    }
    if (split_ticket_buf_.ptr()) {
      omarchy::allocator().free(split_ticket_buf_);
      split_ticket_buf_ = mlx::core::allocator::Buffer{nullptr};
    }
  } catch (const std::exception&) {
  }
}

// Join this encoder's newest in-flight submission, if any, and refresh
// host mappings. After this, every command buffer this encoder submitted
// has left the pending state (the completion timeline is strictly
// ordered), so they can legally be begun again, and host reads see the
// submissions' final bytes.
void CommandEncoder::join_last_completion(const char* reason) {
  // Read the join target under op_mutex_: a foreign deferred-signal
  // commit can publish a newer completion while this thread sleeps in
  // the wait below, and the zero afterwards must not clobber it.
  uint64_t value;
  {
    std::lock_guard<std::recursive_mutex> op_lk(op_mutex_);
    value = last_completion_;
  }
  if (env_set("MLX_OMARCHY_TRACE_DISPATCH")) {
    fprintf(stderr, "[rtmod] JOIN tid=%lu reason=%s last=%lu\n", (unsigned long)syscall(SYS_gettid), reason,
            (unsigned long)value);
  }
  if (value == 0) {
    return;
  }
  // A queued deferred signal may be the only producer left that can
  // satisfy submissions this join (or a wait inside one of them) blocks
  // on; flush before blocking so the host wait always terminates.
  flush_deferred_signal_encoders();
  timeline::ScopedEvent tl_join(
      timeline::Kind::Readback,
      timeline::SubKind::SyncJoin,
      encoder_id_,
      value);
  uint64_t join_t0 = prof::get().profiling() ? prof::host_ns() : 0;
  device_.completions().wait(value);
  uint64_t wait_t1 = prof::get().profiling() ? prof::host_ns() : 0;
  {
    std::lock_guard<std::recursive_mutex> op_lk(op_mutex_);
    if (last_completion_ == value) {
      last_completion_ = 0;
    }
  }
  {
    timeline::ScopedEvent tl_inv(
        timeline::Kind::Readback,
        timeline::SubKind::InvalidateNoncoherent,
        encoder_id_,
        value);
    device_.completions().invalidate_batch_writes_through(
        device_.handle(), value);
  }
  uint64_t inval_t2 = prof::get().profiling() ? prof::host_ns() : 0;
  prof::get().on_join(this, value, join_t0, wait_t1, inval_t2, reason);
}

void CommandEncoder::ensure_recording() {
  if (recording_) {
    return;
  }
  uint64_t begin_t0 = prof::get().profiling() ? prof::host_ns() : 0;
  // Acquire a ring slot whose submission has completed. Newer submissions
  // keep executing on the device while this batch records; only when all
  // slots are in flight does the host join the oldest. The profiler's
  // begin cost includes this wait: it is the residual host-side stall the
  // 2026-09-02 profile attributed to per-record joins.
  auto& completions = device_.completions();
  int chosen = -1;
  uint64_t oldest_value = UINT64_MAX;
  int oldest = -1;
  for (int i = 0; i < kInFlightCommandBuffers; ++i) {
    uint64_t value = slots_[i].in_flight;
    if (value == 0 || completions.drained_value() >= value) {
      slots_[i].in_flight = 0;
      chosen = i;
      break;
    }
    if (value < oldest_value) {
      oldest_value = value;
      oldest = i;
    }
  }
  if (chosen < 0) {
    {
      timeline::ScopedEvent tl_slot(
          timeline::Kind::CmdBegin,
          timeline::SubKind::SlotWait,
          encoder_id_,
          oldest_value);
      completions.wait(oldest_value);
    }
    slots_[oldest].in_flight = 0;
    chosen = oldest;
  }
  current_slot_ = chosen;
  cmd_ = slots_[chosen].cmd;
  bound_pipeline_ = VK_NULL_HANDLE;
  {
    timeline::ScopedEvent tl_begin(
        timeline::Kind::CmdBegin,
        timeline::SubKind::Begin,
        encoder_id_,
        static_cast<uint64_t>(chosen));
    completions.reset_progress_event(slots_[chosen].started);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VKX_CHECK(vk::device_table().BeginCommandBuffer(cmd_, &bi));
    vk::device_table().CmdSetEvent(
        cmd_, slots_[chosen].started, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);
    slot_timestamp_armed_ = false;
    if (timestamp_pool_ != VK_NULL_HANDLE) {
      auto& dt = vk::device_table();
      const uint32_t qbase = static_cast<uint32_t>(chosen * 2);
      dt.CmdResetQueryPool(cmd_, timestamp_pool_, qbase, 2u);
      dt.CmdWriteTimestamp(
          cmd_, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, timestamp_pool_, qbase);
      slot_timestamp_armed_ = true;
    }
  }
  prof::get().on_begin(
      this, chosen, cmd_, begin_t0 != 0 ? prof::host_ns() - begin_t0 : 0);
  recording_ = true;
}

void CommandEncoder::upload_device_local_if_needed(
    VulkanBuffer* vb,
    bool read,
    bool write,
    VkDeviceSize offset,
    VkDeviceSize range,
    bool exact_write_coverage) {
    std::lock_guard<std::recursive_mutex> op_lk(op_mutex_);

  if (!vb || !vb->device_local) {
    return;
  }
  const size_t eff_range = range == VK_WHOLE_SIZE
      ? (vb->size > static_cast<size_t>(offset)
             ? vb->size - static_cast<size_t>(offset)
             : 0)
      : static_cast<size_t>(range);
  if (!vb->sync_state.needs_upload(
          read,
          write,
          static_cast<size_t>(offset),
          eff_range,
          vb->size,
          exact_write_coverage)) {
    return;
  }
  if (vb->host_shadow != nullptr) {
    auto& dt = vk::device_table();
    if (can_inline_update_device_local(vb->size) &&
        dt.CmdUpdateBuffer != nullptr) {
      uint64_t comp = omarchy::allocator().buffer_completion(vb);
      if (comp == kPendingCompletion) {
        // Same-stream pending work is already recorded in this encoder, so
        // program order plus the barrier tracker/wave scheduler orders the
        // inline vkCmdUpdateBuffer after it without flushing. Only flush if
        // another encoder holds the uncommitted use of vb.
        const bool on_this_encoder = batch_buffers_.count(vb) != 0;
        if (!on_this_encoder) {
          synchronize_pending_encoders();
          comp = omarchy::allocator().buffer_completion(vb);
        }
      }
      if (needs_inline_update_semaphore_wait(
              comp,
              kPendingCompletion,
              last_completion_,
              device_.completions().drained_value())) {
        add_semaphore_wait(device_.completions().semaphore(), comp, nullptr);
      }
      if (auto* noted = omarchy::allocator().note_buffer_handle(vb->buffer)) {
        batch_buffers_.insert(noted);
      }
      pending_write_bufs_.insert(vb->buffer);
      if (wave_sched() || capture_) {
        PendingNode node;
        node.kind = PendingNode::Kind::Update;
        node.prim = trace::current_prim();
        node.dst = vb->buffer;
        node.size = vb->size;
        node.write_offset = 0;
        const auto* src = static_cast<const uint8_t*>(vb->host_shadow);
        node.update_data.assign(src, src + vb->size);
        node.wr[node.nw++] = {vb->buffer, 0, vb->size};
        capture_note(node);
        if (wave_sched()) {
          pending_.push_back(node);
        }
      }
      if (!wave_sched()) {
        ensure_recording();
        if (tape_full_barriers()) {
          record_dependency_barrier();
        }
        if (gated_barriers()) {
          TrackedRange wr{vb->buffer, 0, vb->size};
          if (boundary_decision(
                  tracker_, {}, {&wr, 1}) ==
              BoundaryDecision::Barrier) {
            record_dependency_barrier();
            trace::counters().barriers_emitted++;
            prof::get().on_barrier(true);
          } else {
            trace::counters().barriers_skipped++;
            prof::get().on_barrier(false);
          }
          head_synced_ = true;
          tracker_.add_write(wr);
        }
        dt.CmdUpdateBuffer(cmd_, vb->buffer, 0, vb->size, vb->host_shadow);
        transfer_accesses_.push_back({{vb->buffer, 0, vb->size}, true});
        if (!gated_barriers()) {
          record_dependency_barrier();
        }
      }
    } else {
      uint64_t comp = omarchy::allocator().buffer_completion(vb);
      if (comp == kPendingCompletion) {
        synchronize("vram host upload");
        comp = omarchy::allocator().buffer_completion(vb);
      }
      if (comp != 0 && comp != kPendingCompletion) {
        device_.completions().wait(comp);
      }
      device_.upload_host_to_device(vb->buffer, vb->host_shadow, vb->size);
    }
  }
  vb->sync_state.commit_gpu_upload();
}

void CommandEncoder::commit_device_local_write(VulkanBuffer* vb) {
  if (vb && vb->device_local) {
    vb->sync_state.commit_gpu_write();
  }
}

void CommandEncoder::copy_buffer(
    VkBuffer src,
    VkBuffer dst,
    VkDeviceSize size,
    VkDeviceSize src_offset,
    VkDeviceSize dst_offset) {
    std::lock_guard<std::recursive_mutex> op_lk(op_mutex_);

  auto* src_vb = omarchy::allocator().lookup_buffer_handle(src);
  auto* dst_vb = omarchy::allocator().lookup_buffer_handle(dst);
  if (src_vb && src_vb == dst_vb) {
    upload_device_local_if_needed(src_vb, true, true, dst_offset, size, true);
    commit_device_local_write(src_vb);
  } else {
    upload_device_local_if_needed(src_vb, true, false, src_offset, size, false);
    upload_device_local_if_needed(dst_vb, false, true, dst_offset, size, true);
    commit_device_local_write(dst_vb);
  }
  if (auto* vb = omarchy::allocator().note_buffer_handle(src)) {
    batch_buffers_.insert(vb);
  }
  if (auto* vb = omarchy::allocator().note_buffer_handle(dst)) {
    batch_buffers_.insert(vb);
  }
  pending_write_bufs_.insert(dst);
  if (wave_sched() || capture_) {
    PendingNode node;
    node.kind = PendingNode::Kind::Copy;
    node.prim = trace::current_prim();
    node.src = src;
    node.dst = dst;
    node.size = size;
    node.src_offset = src_offset;
    node.dst_offset = dst_offset;
    node.rd[node.nr++] = {src, src_offset, tracked_range_end(src_offset, size)};
    node.wr[node.nw++] = {dst, dst_offset, tracked_range_end(dst_offset, size)};
    capture_note(node);
    if (wave_sched()) {
      pending_.push_back(node);
      node_count_++;
      trace::counters().vk_buffer_copies++;
      return;
    }
  }
  ensure_recording();
  // The tape-full diagnostic forces the heaviest dependency around the
  // copy and restarts tracking either way.
  if (tape_full_barriers()) {
    record_dependency_barrier();
  }
  if (gated_barriers()) {
    TrackedRange read{src, src_offset, tracked_range_end(src_offset, size)};
    TrackedRange write{dst, dst_offset, tracked_range_end(dst_offset, size)};
    if (boundary_decision(
            tracker_, {&read, 1}, {&write, 1}) ==
        BoundaryDecision::Barrier) {
      record_dependency_barrier();
      trace::counters().barriers_emitted++;
      prof::get().on_barrier(true);
    } else {
      trace::counters().barriers_skipped++;
      prof::get().on_barrier(false);
    }
    head_synced_ = true;
    tracker_.add_read(read);
    tracker_.add_write(write);
  }
  VkBufferCopy region{};
  region.srcOffset = src_offset;
  region.dstOffset = dst_offset;
  region.size = size;
  vk::device_table().CmdCopyBuffer(cmd_, src, dst, 1, &region);
  transfer_accesses_.push_back(
      {{src, src_offset, tracked_range_end(src_offset, size)}, false});
  transfer_accesses_.push_back(
      {{dst, dst_offset, tracked_range_end(dst_offset, size)}, true});
  node_count_++;
  trace::counters().vk_buffer_copies++;
}

void CommandEncoder::fill_buffer(
    VkBuffer dst,
    uint32_t value,
    VkDeviceSize size,
    VkDeviceSize offset) {
    std::lock_guard<std::recursive_mutex> op_lk(op_mutex_);

  auto* dst_vb = omarchy::allocator().lookup_buffer_handle(dst);
  upload_device_local_if_needed(dst_vb, false, true, offset, size, true);
  commit_device_local_write(dst_vb);
  if (auto* vb = omarchy::allocator().note_buffer_handle(dst)) {
    batch_buffers_.insert(vb);
  }
  pending_write_bufs_.insert(dst);
  if (wave_sched() || capture_) {
    PendingNode node;
    node.kind = PendingNode::Kind::Fill;
    node.prim = trace::current_prim();
    node.dst = dst;
    node.size = size;
    node.write_offset = offset;
    node.value = value;
    node.wr[node.nw++] = {dst, offset, tracked_range_end(offset, size)};
    capture_note(node);
    if (wave_sched()) {
      pending_.push_back(node);
      node_count_++;
      trace::counters().vk_buffer_fills++;
      return;
    }
  }
  ensure_recording();
  if (tape_full_barriers()) {
    record_dependency_barrier();
  }
  if (gated_barriers()) {
    TrackedRange write{dst, offset, tracked_range_end(offset, size)};
    if (boundary_decision(
            tracker_, {}, {&write, 1}) ==
        BoundaryDecision::Barrier) {
      record_dependency_barrier();
      trace::counters().barriers_emitted++;
      prof::get().on_barrier(true);
    } else {
      trace::counters().barriers_skipped++;
      prof::get().on_barrier(false);
    }
    head_synced_ = true;
    tracker_.add_write(write);
  }
  vk::device_table().CmdFillBuffer(cmd_, dst, offset, size, value);
  transfer_accesses_.push_back(
      {{dst, offset, tracked_range_end(offset, size)}, true});
  node_count_++;
  trace::counters().vk_buffer_fills++;
}

CommandEncoder::Capture::RecipeBufs& CommandEncoder::capture_bufs() {
  if (!capture_->recipe_bufs) {
    capture_->recipe_bufs = std::make_shared<Capture::RecipeBufs>();
  }
  return *capture_->recipe_bufs;
}

ComputeBinding CommandEncoder::resnorm_ticket_binding() {
    std::lock_guard<std::recursive_mutex> op_lk(op_mutex_);

  if (capture_) {
    auto& rb = capture_bufs();
    if (!rb.resnorm_ticket.ptr()) {
      rb.resnorm_ticket =
          omarchy::allocator().malloc(kResNormTicketStride);
      auto* vb = static_cast<VulkanBuffer*>(rb.resnorm_ticket.ptr());
      fill_buffer(vb->buffer, 0u, kResNormTicketStride, 0u);
    }
    auto* vb = static_cast<VulkanBuffer*>(rb.resnorm_ticket.ptr());
    return ComputeBinding{vb->buffer, 0, kResNormTicketStride, vb};
  }

  if (!resnorm_ticket_buf_.ptr()) {
    resnorm_ticket_buf_ = omarchy::allocator().malloc(
        kInFlightCommandBuffers * kResNormTicketStride);
    auto* vb = static_cast<VulkanBuffer*>(resnorm_ticket_buf_.ptr());
    fill_buffer(
        vb->buffer, 0u, kInFlightCommandBuffers * kResNormTicketStride, 0u);
  }
  auto* vb = static_cast<VulkanBuffer*>(resnorm_ticket_buf_.ptr());
  if (resnorm_ticket_slot_ < 0) {
    auto& completions = device_.completions();
    int chosen = -1;
    uint64_t oldest_value = UINT64_MAX;
    int oldest = 0;
    for (int i = 0; i < kInFlightCommandBuffers; ++i) {
      uint64_t value = resnorm_ticket_in_flight_[i];
      if (value == 0 || completions.drained_value() >= value) {
        resnorm_ticket_in_flight_[i] = 0;
        chosen = i;
        break;
      }
      if (value < oldest_value) {
        oldest_value = value;
        oldest = i;
      }
    }
    if (chosen < 0) {
      completions.wait(oldest_value);
      resnorm_ticket_in_flight_[oldest] = 0;
      chosen = oldest;
    }
    resnorm_ticket_slot_ = chosen;
  }
  return ComputeBinding{
      vb->buffer,
      static_cast<VkDeviceSize>(resnorm_ticket_slot_) * kResNormTicketStride,
      kResNormTicketStride,
      vb};
}

ComputeBinding CommandEncoder::split_ticket_binding() {
  if (capture_) {
    auto& rb = capture_bufs();
    if (!rb.split_ticket.ptr()) {
      rb.split_ticket =
          omarchy::allocator().malloc(kResNormTicketStride);
      auto* vb = static_cast<VulkanBuffer*>(rb.split_ticket.ptr());
      fill_buffer(vb->buffer, 0u, kResNormTicketStride, 0u);
    }
    auto* vb = static_cast<VulkanBuffer*>(rb.split_ticket.ptr());
    return ComputeBinding{vb->buffer, 0, kResNormTicketStride, vb};
  }

  if (!split_ticket_buf_.ptr()) {
    split_ticket_buf_ = omarchy::allocator().malloc(
        kInFlightCommandBuffers * kResNormTicketStride);
    auto* vb = static_cast<VulkanBuffer*>(split_ticket_buf_.ptr());
    fill_buffer(
        vb->buffer, 0u, kInFlightCommandBuffers * kResNormTicketStride, 0u);
  }
  auto* vb = static_cast<VulkanBuffer*>(split_ticket_buf_.ptr());
  if (split_ticket_slot_ < 0) {
    auto& completions = device_.completions();
    int chosen = -1;
    uint64_t oldest_value = UINT64_MAX;
    int oldest = 0;
    for (int i = 0; i < kInFlightCommandBuffers; ++i) {
      uint64_t value = split_ticket_in_flight_[i];
      if (value == 0 || completions.drained_value() >= value) {
        split_ticket_in_flight_[i] = 0;
        chosen = i;
        break;
      }
      if (value < oldest_value) {
        oldest_value = value;
        oldest = i;
      }
    }
    if (chosen < 0) {
      completions.wait(oldest_value);
      split_ticket_in_flight_[oldest] = 0;
      chosen = oldest;
    }
    split_ticket_slot_ = chosen;
  }
  return ComputeBinding{
      vb->buffer,
      static_cast<VkDeviceSize>(split_ticket_slot_) * kResNormTicketStride,
      kResNormTicketStride,
      vb};
}

// Allocate one descriptor set from the cached pool. A pool serves up to
// kDescriptorSetsPerPool dispatches; on exhaustion it is retired into the
// currently-recording submission's temporaries, so it is destroyed only
// after that submission completes — which is strictly after every earlier
// submission whose batches allocated sets from it (completion timeline
// values increase along the queue).
VkDescriptorSet CommandEncoder::acquire_descriptor_set(
    ComputeRuntime& compute) {
    std::lock_guard<std::recursive_mutex> op_lk(op_mutex_);

  timeline::ScopedEvent tl_desc(
      timeline::Kind::DescUpdate, timeline::SubKind::DescAlloc, encoder_id_);
  auto& dt = vk::device_table();
  // MLX_OMARCHY_TAPE_NO_REUSE (diagnostic, docs/install-omarchy.md):
  // every dispatch gets its own descriptor pool with exactly one set, so
  // no pool - and therefore no set - is shared with any other dispatch.
  // The pool retires into the current submission's temporaries with the
  // same lifetime rule as a retired cached pool below.
  if (tape_no_reuse()) {
    tl_desc.set_subkind(timeline::SubKind::DescPoolCreate);
    VkDescriptorPoolSize pool_size{};
    pool_size.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    pool_size.descriptorCount = compute.binding_limit();
    VkDescriptorPoolCreateInfo pool_info{
        VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool_info.maxSets = 1;
    pool_info.poolSizeCount = 1;
    pool_info.pPoolSizes = &pool_size;
    VkDescriptorPool pool{VK_NULL_HANDLE};
    VKX_CHECK(dt.CreateDescriptorPool(
        device_.handle(), &pool_info, nullptr, &pool));
    retired_pools_.push_back(std::shared_ptr<VkDescriptorPool>(
        new VkDescriptorPool(pool),
        [device = device_.handle()](VkDescriptorPool* owned) {
          vk::device_table().DestroyDescriptorPool(device, *owned, nullptr);
          delete owned;
        }));
    VkDescriptorSetLayout descriptor_layout = compute.descriptor_layout();
    VkDescriptorSetAllocateInfo allocate_info{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    allocate_info.descriptorPool = pool;
    allocate_info.descriptorSetCount = 1;
    allocate_info.pSetLayouts = &descriptor_layout;
    VkDescriptorSet descriptor_set{VK_NULL_HANDLE};
    VKX_CHECK(dt.AllocateDescriptorSets(
        device_.handle(), &allocate_info, &descriptor_set));
    return descriptor_set;
  }
  if (desc_pool_ == VK_NULL_HANDLE || desc_pool_remaining_ == 0) {
    tl_desc.set_subkind(timeline::SubKind::DescPoolCreate);
    if (desc_pool_ != VK_NULL_HANDLE) {
      retired_pools_.push_back(std::shared_ptr<VkDescriptorPool>(
          new VkDescriptorPool(desc_pool_),
          [device = device_.handle()](VkDescriptorPool* owned) {
            vk::device_table().DestroyDescriptorPool(device, *owned, nullptr);
            delete owned;
          }));
      desc_pool_ = VK_NULL_HANDLE;
    }
    VkDescriptorPoolSize pool_size{};
    pool_size.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    pool_size.descriptorCount =
        kDescriptorSetsPerPool * compute.binding_limit();
    VkDescriptorPoolCreateInfo pool_info{
        VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool_info.maxSets = kDescriptorSetsPerPool;
    pool_info.poolSizeCount = 1;
    pool_info.pPoolSizes = &pool_size;
    VKX_CHECK(dt.CreateDescriptorPool(
        device_.handle(), &pool_info, nullptr, &desc_pool_));
    desc_pool_remaining_ = kDescriptorSetsPerPool;
  }
  VkDescriptorSetLayout descriptor_layout = compute.descriptor_layout();
  VkDescriptorSetAllocateInfo allocate_info{
      VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
  allocate_info.descriptorPool = desc_pool_;
  allocate_info.descriptorSetCount = 1;
  allocate_info.pSetLayouts = &descriptor_layout;
  VkDescriptorSet descriptor_set{VK_NULL_HANDLE};
  VKX_CHECK(dt.AllocateDescriptorSets(
      device_.handle(), &allocate_info, &descriptor_set));
  desc_pool_remaining_--;
  return descriptor_set;
}

void CommandEncoder::dispatch_compute(
    ComputeKernel kernel,
    std::span<const ComputeBinding> bindings,
    const ComputeParams& params,
    uint32_t group_count_x,
    uint32_t group_count_y,
    uint32_t group_count_z) {
    std::lock_guard<std::recursive_mutex> op_lk(op_mutex_);

  if (group_count_x == 0 || group_count_y == 0 || group_count_z == 0) {
    return;
  }
  auto& compute = device_.compute();
  dispatch_compute_pipeline(
      compute.pipeline(kernel),
      kernel,
      bindings,
      params,
      group_count_x,
      group_count_y,
      group_count_z);
}

void CommandEncoder::dispatch_compute(
    const std::string& cache_key,
    std::span<const uint32_t> spirv,
    std::span<const ComputeBinding> bindings,
    const ComputeParams& params,
    uint32_t group_count_x,
    uint32_t group_count_y,
    uint32_t group_count_z) {
    std::lock_guard<std::recursive_mutex> op_lk(op_mutex_);

  if (group_count_x == 0 || group_count_y == 0 || group_count_z == 0) {
    return;
  }
  auto& compute = device_.compute();
  dispatch_compute_pipeline(
      compute.pipeline(cache_key, spirv),
      ComputeKernel::Custom,
      bindings,
      params,
      group_count_x,
      group_count_y,
      group_count_z);
}

void CommandEncoder::dispatch_compute(
    const std::string& cache_key,
    std::span<const uint32_t> spirv,
    const std::string& entry_name,
    const VkSpecializationInfo* spec,
    std::span<const ComputeBinding> bindings,
    const ComputeParams& params,
    uint32_t group_count_x,
    uint32_t group_count_y,
    uint32_t group_count_z) {
    std::lock_guard<std::recursive_mutex> op_lk(op_mutex_);

  if (group_count_x == 0 || group_count_y == 0 || group_count_z == 0) {
    return;
  }
  auto& compute = device_.compute();
  dispatch_compute_pipeline(
      compute.pipeline(cache_key, spirv, entry_name, spec),
      ComputeKernel::Custom,
      bindings,
      params,
      group_count_x,
      group_count_y,
      group_count_z);
}

void CommandEncoder::dispatch_compute_pipeline(
    VkPipeline pipeline,
    ComputeKernel profile_kernel,
    std::span<const ComputeBinding> bindings,
    const ComputeParams& params,
    uint32_t group_count_x,
    uint32_t group_count_y,
    uint32_t group_count_z) {
    std::lock_guard<std::recursive_mutex> op_lk(op_mutex_);

  const uint64_t enq_t0 =
      MLX_OMARCHY_TIMELINE_UNLIKELY(timeline::enabled())
          ? timeline::monotonic_ns()
          : 0;

  // The stuck-submit diagnostic names this kernel (trace.h); one relaxed
  // store per dispatch, unconditional so a hang report needs no env.
  trace::counters().last_dispatched_kernel.store(
      static_cast<int64_t>(profile_kernel), std::memory_order_relaxed);
  if (env_set("MLX_OMARCHY_TRACE_DISPATCH")) {
    fprintf(stderr,
            "[rtmod] DISPATCH kernel=%d count=%u gx=%u gy=%u gz=%u\n",
            static_cast<int>(profile_kernel), params.count, group_count_x,
            group_count_y, group_count_z);
    for (size_t b = 0; b < bindings.size(); ++b) {
      const auto* owned =
          static_cast<const VulkanBuffer*>(bindings[b].owner);
      fprintf(stderr,
              "[rtmod]   bind[%zu] off=%llu range=%llu alloc=%llu\n",
              b,
              static_cast<unsigned long long>(bindings[b].offset),
              static_cast<unsigned long long>(bindings[b].range),
              static_cast<unsigned long long>(owned ? owned->size : 0llu));
    }
    fflush(stderr);
  }
  auto& compute = device_.compute();
  uint32_t binding_limit = compute.binding_limit();
  if (bindings.empty() || bindings.size() > binding_limit) {
    throw std::invalid_argument(
        "[omarchy] compute dispatch needs " +
        std::to_string(bindings.size()) +
        " storage-buffer bindings; this device allows " +
        std::to_string(binding_limit) + ".");
  }
  // A range past maxStorageBufferRange is invalid Vulkan. Honeykrisp
  // reports INT32_MAX because its storage-buffer addressing uses 32-bit
  // offsets: a release build gives no guarantee past it, a debug build
  // asserts once the range passes UINT32_MAX. Refuse here instead.
  const VkDeviceSize range_limit =
      device_.capabilities().max_storage_buffer_range;
  for (size_t i = 0; i < bindings.size(); ++i) {
    if (bindings[i].range > range_limit) {
      throw std::invalid_argument(
          "[omarchy] " + std::string(trace::current_prim()) +
          " compute dispatch binds " + std::to_string(bindings[i].range) +
          " bytes at storage-buffer binding " + std::to_string(i) +
          "; this device's maxStorageBufferRange is " +
          std::to_string(range_limit) +
          " bytes. One binding cannot address that much memory.");
    }
  }
  // Every device must run 65535 workgroups per dimension. A kernel that reads
  // gl_NumWorkGroups strides over the grid it gets, so it runs right on the
  // clamped grid. A kernel that never reads it maps each workgroup to fixed
  // rows and would lose the rest without an error: refuse that one by name.
  if (group_count_x > kMaxComputeGroupCountX ||
      group_count_y > kMaxComputeGroupCountX ||
      group_count_z > kMaxComputeGroupCountX) {
    if (!compute.binding_access(pipeline).reads_grid_size) {
      throw std::invalid_argument(
          "[omarchy] " + std::string(trace::current_prim()) +
          " compute dispatch asks for " + std::to_string(group_count_x) +
          " x " + std::to_string(group_count_y) + " x " +
          std::to_string(group_count_z) +
          " workgroups for a kernel that maps each workgroup to fixed work; "
          "this backend dispatches at most " +
          std::to_string(kMaxComputeGroupCountX) + " per dimension.");
    }
    group_count_x = std::min(group_count_x, kMaxComputeGroupCountX);
    group_count_y = std::min(group_count_y, kMaxComputeGroupCountX);
    group_count_z = std::min(group_count_z, kMaxComputeGroupCountX);
  }
  // Write bindings join the open batch's write set so a host read of a
  // read-only-bound buffer (DynamicSliceUpdate's start indices) can
  // skip the drain safely. SPIR-V reflected like the wave/gated paths;
  // unknown bindings stay read+write. Cleared at the batch boundary.
  {
    const auto access = compute.binding_access(pipeline);
    for (size_t i = 0; i < bindings.size(); ++i) {
      if (((access.write_mask >> i) & 1u) != 0u) {
        pending_write_bufs_.insert(bindings[i].buffer);
      }
    }
  }
  // Flush the open batch before this dispatch if appending it would push
  // the summed work-groups over the calibrated budget
  // (batch_work_would_exceed, encoder.h). The eval/compiled flush sees the
  // batch only at node boundaries, so without this check a node whose
  // dispatches total more than the remaining budget lands the whole
  // overshoot in one submission.
  {
    const uint64_t groups = static_cast<uint64_t>(group_count_x) *
        group_count_y * group_count_z;
    if (omarchy::batch_work_would_exceed(
            batch_work_,
            groups,
            omarchy::batch_work_budget(
                device_.hardware_capabilities().device_name,
                batch_has_prefill_,
                batch_has_moe_gather_,
                batch_has_moe_gather_q4_))) {
      commit("batch_over_budget");
    }
  }
  bool any_device_local = false;
  for (const auto& item : bindings) {
    auto* vb = const_cast<VulkanBuffer*>(
        static_cast<const VulkanBuffer*>(item.owner));
    if (!vb) {
      vb = omarchy::allocator().lookup_buffer_handle(item.buffer);
    }
    if (vb && vb->device_local) {
      any_device_local = true;
      break;
    }
  }
  if (any_device_local) {
    const auto access = compute.binding_access(pipeline);
    struct AccessAgg {
      VulkanBuffer* vb{nullptr};
      bool read{false};
      bool write{false};
      VkDeviceSize min_off{UINT64_MAX};
      VkDeviceSize max_end{0};
    };
    std::array<AccessAgg, kComputeBindingBudget> aggs{};
    size_t agg_count = 0;
    for (size_t i = 0; i < bindings.size(); ++i) {
      auto* vb = const_cast<VulkanBuffer*>(
          static_cast<const VulkanBuffer*>(bindings[i].owner));
      if (!vb) {
        vb = omarchy::allocator().lookup_buffer_handle(bindings[i].buffer);
      }
      if (!vb || !vb->device_local) {
        continue;
      }
      const bool r = ((access.read_mask >> i) & 1u) != 0u;
      const bool w = ((access.write_mask >> i) & 1u) != 0u;
      const VkDeviceSize off = bindings[i].offset;
      const VkDeviceSize end = bindings[i].range == VK_WHOLE_SIZE
          ? static_cast<VkDeviceSize>(vb->size)
          : off + bindings[i].range;
      AccessAgg* slot = nullptr;
      for (size_t j = 0; j < agg_count; ++j) {
        if (aggs[j].vb == vb) {
          slot = &aggs[j];
          break;
        }
      }
      if (!slot) {
        slot = &aggs[agg_count++];
        slot->vb = vb;
      }
      slot->read = slot->read || r;
      slot->write = slot->write || w;
      slot->min_off = std::min(slot->min_off, off);
      slot->max_end = std::max(slot->max_end, end);
    }
    // Phase 1: complete every required host->device upload before marking any
    // binding device_dirty, so an exception mid-upload leaves both the failing
    // buffer's host_dirty and any sibling write target's device_dirty intact.
    for (size_t j = 0; j < agg_count; ++j) {
      const VkDeviceSize rng = aggs[j].max_end > aggs[j].min_off
          ? aggs[j].max_end - aggs[j].min_off
          : 0;
      // Compute shader descriptor bounds do not guarantee full-allocation
      // overwrite (e.g. Fill/slice kernels writing from output_offset), so
      // conservatively upload any host-dirty compute binding.
      upload_device_local_if_needed(
          aggs[j].vb,
          aggs[j].read,
          aggs[j].write,
          aggs[j].min_off,
          rng,
          /*exact_write_coverage=*/false);
    }
    // Phase 2: all uploads succeeded; mark write targets device_dirty.
    for (size_t j = 0; j < agg_count; ++j) {
      if (aggs[j].write) {
        commit_device_local_write(aggs[j].vb);
      }
    }
  }
  uint64_t enq_mid = 0;
  if (MLX_OMARCHY_TIMELINE_UNLIKELY(enq_t0 != 0)) {
    enq_mid = timeline::monotonic_ns();
    timeline::record_span(
        timeline::Kind::Enqueue,
        timeline::SubKind::EnqueueHead,
        enq_t0,
        enq_mid,
        encoder_id_,
        static_cast<uint64_t>(bindings.size()));
  }
  {
    // One allocator lock for the whole binding set (note_batch_buffers):
    // a per-binding lock + handle probe was ~10% of host encode on the
    // M1/M2 Max decode profile.
    std::array<VulkanBuffer*, kComputeBindingBudget> owners{};
    size_t owner_count = 0;
    for (const auto& item : bindings) {
      auto* buf =
          static_cast<VulkanBuffer*>(const_cast<void*>(item.owner));
      if (buf) {
        owners[owner_count++] = buf;
        batch_buffers_.insert(buf);
      }
    }
    omarchy::allocator().note_batch_buffers({owners.data(), owner_count});
  }
  add_batch_work(
      profile_kernel,
      static_cast<uint64_t>(group_count_x) * group_count_y * group_count_z);

  auto& dt = vk::device_table();
  // Push mode allocates no set: the layout carries PUSH_DESCRIPTOR_BIT,
  // so every write goes straight into the command buffer.
  const bool push_desc = compute.push_descriptors();
  VkDescriptorSet descriptor_set =
      push_desc ? VK_NULL_HANDLE : acquire_descriptor_set(compute);

  std::array<VkDescriptorBufferInfo, kComputeBindingBudget> buffer_info;
  std::array<VkWriteDescriptorSet, kComputeBindingBudget> writes;
  if (!push_desc || !wave_sched()) {
    for (uint32_t index = 0; index < bindings.size(); ++index) {
      buffer_info[index] = {
          bindings[index].buffer, bindings[index].offset, bindings[index].range};
      writes[index] = VkWriteDescriptorSet{
          VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
          nullptr,
          descriptor_set,
          index,
          0,
          1,
          VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
          nullptr,
          &buffer_info[index],
          nullptr};
    }
    if (!push_desc) {
      timeline::ScopedEvent tl_write(
          timeline::Kind::DescUpdate,
          timeline::SubKind::DescWrite,
          encoder_id_,
          static_cast<uint64_t>(bindings.size()));
      dt.UpdateDescriptorSets(
          device_.handle(),
          static_cast<uint32_t>(bindings.size()),
          writes.data(),
          0,
          nullptr);
      trace::counters().vk_descriptor_update_writes += bindings.size();
    }
  }

  if (wave_sched() || capture_) {
    // Buffer the node; submit() records it in wave order (emit_pending).
    // Everything order-independent happens here: binding-owner pinning,
    // work accounting, descriptor allocation and writing.
    PendingNode node;
    node.kind = PendingNode::Kind::Dispatch;
    node.prim = trace::current_prim();
    node.tape = in_tape_recording ? 1u : 0u;
    node.host_t0 = prof::get().profiling() ? prof::host_ns() : 0;
    node.pipeline = pipeline;
    node.profile_kernel = profile_kernel;
    for (size_t i = 0; i < bindings.size(); ++i) {
      node.bindings[i] = bindings[i];
    }
    node.binding_count = static_cast<uint32_t>(bindings.size());
    node.params = params;
    node.group_count_x = group_count_x;
    node.group_count_y = group_count_y;
    node.group_count_z = group_count_z;
    node.descriptor_set = descriptor_set;
    const auto access = compute.binding_access(pipeline);
    for (size_t i = 0; i < bindings.size(); ++i) {
      TrackedRange range = binding_tracked_range(bindings[i]);
      if (((access.read_mask >> i) & 1u) != 0u) {
        node.rd[node.nr++] = range;
      }
      if (((access.write_mask >> i) & 1u) != 0u) {
        node.wr[node.nw++] = range;
      }
    }
    capture_note(node);
    if (wave_sched()) {
      pending_.push_back(node);
      node_count_++;
      trace::counters().vk_compute_dispatches++;
      if (MLX_OMARCHY_TIMELINE_UNLIKELY(enq_t0 != 0)) {
        timeline::record_span(
            timeline::Kind::Enqueue,
            timeline::SubKind::EnqueueTail,
            enq_mid,
            timeline::monotonic_ns(),
            encoder_id_,
            static_cast<uint64_t>(bindings.size()));
      }
      return;
    }
  }

  ensure_recording();
  timeline::ScopedEvent tl_dispatch(
      timeline::Kind::CmdRecord,
      timeline::SubKind::Dispatch,
      encoder_id_,
      static_cast<uint64_t>(profile_kernel));
  uint64_t host_t0 = prof::get().profiling() ? prof::host_ns() : 0;
  // MLX_OMARCHY_TAPE_FULL_BARRIERS (diagnostic, docs/install-omarchy.md):
  // the heaviest correct dependency - all commands, all memory access,
  // both directions - ahead of every dispatch, on top of the regular
  // dependency below. Probes whether the driver drops an in-buffer
  // dependency the regular dependency already expresses. It also
  // restarts the gated tracker: the full barrier orders everything
  // recorded before it.
  if (tape_full_barriers()) {
    record_dependency_barrier();
  }
  // MLX_OMARCHY_GATED_BARRIERS (default on): one full barrier before the
  // dispatch only when a binding overlaps unsynced work of the open batch
  // (RAW/WAW against tracked writes, WAR against tracked reads). The first
  // node of a submission skips: the tracker is empty at the submission
  // boundary and the in-order timeline wait covers earlier work. Off: the
  // historic unconditional pre-dispatch barrier.
  bool barrier_recorded = false;
  if (gated_barriers()) {
    std::array<TrackedRange, kComputeBindingBudget> ranges{};
    for (size_t i = 0; i < bindings.size(); ++i) {
      ranges[i] = binding_tracked_range(bindings[i]);
    }
    // Per-binding access reflected from the pipeline's SPIR-V (readonly /
    // writeonly block qualifiers): read-only bindings no longer count as
    // writes, so read-read pairs (two consumers of one activation) skip the
    // barrier. Unknown bindings stay read+write. MLX_OMARCHY_DEP_RW=0
    // restores the all-read+write tracking.
    const auto access = compute.binding_access(pipeline);
    std::array<TrackedRange, kComputeBindingBudget> rd{};
    std::array<TrackedRange, kComputeBindingBudget> wr{};
    size_t nr = 0;
    size_t nw = 0;
    for (size_t i = 0; i < bindings.size(); ++i) {
      if (((access.read_mask >> i) & 1u) != 0u) {
        rd[nr++] = ranges[i];
      }
      if (((access.write_mask >> i) & 1u) != 0u) {
        wr[nw++] = ranges[i];
      }
    }
    if (boundary_decision(
            tracker_, {rd.data(), nr}, {wr.data(), nw}) ==
        BoundaryDecision::Barrier) {
      record_dispatch_barrier(
          hazard_involves_transfer({rd.data(), nr}, {wr.data(), nw}));
      trace::counters().barriers_emitted++;
      prof::get().on_barrier(true);
      barrier_recorded = true;
    } else {
      trace::counters().barriers_skipped++;
      prof::get().on_barrier(false);
    }
    head_synced_ = true;
    for (size_t i = 0; i < nr; ++i) {
      tracker_.add_read(rd[i]);
    }
    for (size_t i = 0; i < nw; ++i) {
      tracker_.add_write(wr[i]);
    }
    if (export_dep_masks()) {
      // Compute the two exported signals (design 22b395d): (a) whether
      // this dispatch's ranges are provably disjoint from everything
      // since the last explicit dependency (same proof
      // tracker_.needs_barrier just ran, inverted); (b) whether the launch
      // reuses the previous dispatch's binding-layout signature (the
      // mlx-level analogue of the driver's USC register configuration).
      uint32_t usc_signature = 0;
      for (size_t i = 0; i < bindings.size(); ++i) {
        usc_signature = usc_signature * 31 +
                        uint32_t((uintptr_t)ranges[i].buffer ^ ranges[i].offset ^
                                 ranges[i].end);
      }
      uint32_t usc_changed =
          (dep_have_prev_ && usc_signature != dep_prev_signature_) ? 1 : 0;
      dep_records_.push_back({static_cast<uint32_t>(barrier_recorded ? 0 : 1),
                              usc_changed, ++dep_seq_});
      dep_prev_signature_ = usc_signature;
      dep_have_prev_ = 1;
    }
  } else {
    VkMemoryBarrier before{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    before.srcAccessMask =
        VK_ACCESS_HOST_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT |
        VK_ACCESS_SHADER_WRITE_BIT;
    before.dstAccessMask =
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    dt.CmdPipelineBarrier(
        cmd_,
        VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT |
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0,
        1,
        &before,
        0,
        nullptr,
        0,
        nullptr);
    head_synced_ = true;
    trace::counters().barriers_emitted++;
    prof::get().on_barrier(true);
    barrier_recorded = true;
  }
  prof::get().before_dispatch(this, current_slot_, cmd_, barrier_recorded);

  VkPipelineLayout pipeline_layout = compute.pipeline_layout();
  if (pipeline != bound_pipeline_) {
    dt.CmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    bound_pipeline_ = pipeline;
  }
  if (push_desc) {
    timeline::ScopedEvent tl_push_write(
        timeline::Kind::DescUpdate,
        timeline::SubKind::DescWrite,
        encoder_id_,
        static_cast<uint64_t>(bindings.size()));
    dt.CmdPushDescriptorSetKHR(
        cmd_,
        VK_PIPELINE_BIND_POINT_COMPUTE,
        pipeline_layout,
        0,
        static_cast<uint32_t>(bindings.size()),
        writes.data());
  } else {
    dt.CmdBindDescriptorSets(
        cmd_,
        VK_PIPELINE_BIND_POINT_COMPUTE,
        pipeline_layout,
        0,
        1,
        &descriptor_set,
        0,
        nullptr);
  }
  dt.CmdPushConstants(
      cmd_,
      pipeline_layout,
      VK_SHADER_STAGE_COMPUTE_BIT,
      0,
      sizeof(params),
      &params);
  dt.CmdDispatch(cmd_, group_count_x, group_count_y, group_count_z);
  prof::get().after_dispatch(
      this,
      current_slot_,
      cmd_,
      profile_kernel,
      params,
      bindings,
      group_count_x,
      group_count_y,
      group_count_z,
      host_t0 != 0 ? prof::host_ns() - host_t0 : 0,
      in_tape_recording ? 1u : 0u);

  // Gated mode tracks this dispatch's writes instead of recording a
  // post barrier; the next node's overlap test consumes the tracking.
  if (!gated_barriers()) {
    VkMemoryBarrier after{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    after.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    after.dstAccessMask =
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT |
        VK_ACCESS_HOST_READ_BIT;
    dt.CmdPipelineBarrier(
        cmd_,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT |
            VK_PIPELINE_STAGE_HOST_BIT,
        0,
        1,
        &after,
        0,
        nullptr,
        0,
        nullptr);
    trace::counters().barriers_emitted++;
    prof::get().on_barrier(true);
  }
  if (tape_full_barriers()) {
    // Diagnostic: matching full barrier out of this dispatch, so every
    // dependency between two dispatches is the heaviest form (see the
    // pre-dispatch barrier above).
    record_dependency_barrier();
  }

  node_count_++;
  trace::counters().vk_compute_dispatches++;
  if (MLX_OMARCHY_TIMELINE_UNLIKELY(enq_t0 != 0)) {
    timeline::record_span(
        timeline::Kind::Enqueue,
        timeline::SubKind::EnqueueTail,
        enq_mid,
        timeline::monotonic_ns(),
        encoder_id_,
        static_cast<uint64_t>(bindings.size()));
  }
}

void CommandEncoder::add_batch_work(ComputeKernel kernel, uint64_t groups) {
  // Bounded GPU-time proxy for the work budget (encoder.h): the open
  // batch's summed work-group counts. Each factor is already clamped to
  // kMaxComputeGroupCountX, so the product fits uint64_t; accumulate
  // saturating so a pathologic sequence cannot wrap.
  batch_work_ =
      UINT64_MAX - batch_work_ > groups ? batch_work_ + groups : UINT64_MAX;
  if (batch_has_prefill_ && batch_has_moe_gather_ &&
      batch_has_moe_gather_q4_) {
    return;
  }
  static const auto kPrefillKernel = []() {
    std::array<bool, static_cast<size_t>(ComputeKernel::Count)> table{};
    for (size_t i = 0; i < table.size(); ++i) {
      table[i] = is_prefill_work_kernel_name(
          compute_kernel_name(static_cast<ComputeKernel>(i)));
    }
    return table;
  }();
  static const auto kMoeGatherDecodeKernel = []() {
    std::array<bool, static_cast<size_t>(ComputeKernel::Count)> table{};
    for (size_t i = 0; i < table.size(); ++i) {
      table[i] = is_moe_gather_decode_kernel_name(
          compute_kernel_name(static_cast<ComputeKernel>(i)));
    }
    return table;
  }();
  static const auto kMoeGatherQ4DecodeKernel = []() {
    std::array<bool, static_cast<size_t>(ComputeKernel::Count)> table{};
    for (size_t i = 0; i < table.size(); ++i) {
      table[i] = is_moe_gather_q4_decode_kernel_name(
          compute_kernel_name(static_cast<ComputeKernel>(i)));
    }
    return table;
  }();
  const auto idx = static_cast<size_t>(kernel);
  if (idx < kPrefillKernel.size()) {
    if (kPrefillKernel[idx]) {
      batch_has_prefill_ = true;
    }
    if (kMoeGatherDecodeKernel[idx]) {
      batch_has_moe_gather_ = true;
      if (kMoeGatherQ4DecodeKernel[idx]) {
        batch_has_moe_gather_q4_ = true;
      }
    }
  }
}

void CommandEncoder::emit_pending() {
  if (pending_.empty()) {
    return;
  }
  auto& dt = vk::device_table();
  auto& compute = device_.compute();
  ensure_recording();

  // A mid-submission flush (import replay emits once per chained copy)
  // starts a fresh wave schedule whose wave-0 nodes record no barrier
  // of their own. A nonzero tracked-access count proves earlier work
  // was already emitted into this submission — the tracker resets only
  // at submission boundaries — so this batch's head needs a real
  // boundary or its wave-0 nodes can overlap that earlier work.
  if (tracker_.tracked_accesses() != 0) {
    record_dependency_barrier();
  }

  wave_nodes_.clear();
  wave_nodes_.reserve(pending_.size());
  for (const auto& p : pending_) {
    wave_nodes_.push_back({{p.rd.data(), p.nr}, {p.wr.data(), p.nw}});
  }
  auto& levels = wave_levels_buf_;
  {
    timeline::ScopedEvent tl_sched(
        timeline::Kind::CmdRecord,
        timeline::SubKind::WaveSchedule,
        encoder_id_,
        static_cast<uint64_t>(pending_.size()));
    wave_levels_into(wave_nodes_, wave_index_, levels);
  }
  uint32_t waves = 0;
  for (uint32_t l : levels) {
    waves = std::max(waves, l);
  }

  if (wave_diag()) {
    // Classify the level-determining edge of every node: which access
    // class (RAW/WAW/WAR) against the deepest hazard source forces this
    // node into its wave. Nodes at level 0 are unforced.
    auto overlaps = [](const TrackedRange& a, const TrackedRange& b) {
      return a.buffer == b.buffer && a.offset < b.end && b.offset < a.end;
    };
    uint64_t hist[4] = {0, 0, 0, 0}; // none, raw, waw, war
    uint64_t depth_sum = 0;
    for (size_t i = 0; i < pending_.size(); ++i) {
      depth_sum += levels[i];
      if (levels[i] == 0) {
        hist[0]++;
        continue;
      }
      uint32_t best = 0;
      for (size_t j = 0; j < i; ++j) {
        if (levels[j] + 1 == levels[i]) {
          best = static_cast<uint32_t>(j);
          // keep the LAST node one wave below; any is representative
        }
      }
      const WaveNode& src = wave_nodes_[best];
      bool raw = false, waw = false, war = false;
      for (const auto& r : wave_nodes_[i].reads) {
        for (const auto& w : src.writes) {
          raw = raw || overlaps(r, w);
        }
      }
      for (const auto& w : wave_nodes_[i].writes) {
        for (const auto& tw : src.writes) {
          waw = waw || overlaps(w, tw);
        }
        for (const auto& tr : src.reads) {
          war = war || overlaps(w, tr);
        }
      }
      hist[raw ? 1 : (waw ? 2 : (war ? 3 : 0))]++;
    }
    std::fprintf(
        stderr,
        "[wave-diag] nodes=%zu waves=%u levels_sum=%llu class "
        "none=%llu raw=%llu waw=%llu war=%llu\n",
        pending_.size(),
        waves + 1,
        static_cast<unsigned long long>(depth_sum),
        static_cast<unsigned long long>(hist[0]),
        static_cast<unsigned long long>(hist[1]),
        static_cast<unsigned long long>(hist[2]),
        static_cast<unsigned long long>(hist[3]));
    std::fflush(stderr);
  }

  // Where the dropped head barrier was load-bearing,
  // boundary_head_barrier_part restores exactly one barrier at the
  // submission's wave 0, matching the pre-#1404 cadence (G18G bisect).
  const bool wave0_barrier =
      !head_synced_ &&
      omarchy::boundary_head_barrier_part(device_.hardware_capabilities().device_name);
  // Wave 0 has no wave boundary before it, and needs none (M2D-6, phase
  // 3): the tracker was cleared at the submission boundary, so nothing
  // here can hazard on earlier work beyond what the submission's
  // in-order wait already covers.
  head_synced_ = true;
  const std::string_view submit_prim = trace::current_prim();

  {
    timeline::ScopedEvent tl_emit(
        timeline::Kind::CmdRecord,
        timeline::SubKind::WaveEmit,
        encoder_id_,
        static_cast<uint64_t>(waves + 1));
    const size_t n_nodes = pending_.size();
    const size_t n_waves = static_cast<size_t>(waves) + 1;
    wave_counts_.assign(n_waves, 0);
    wave_has_transfer_.assign(n_waves, 0);
    for (size_t i = 0; i < n_nodes; ++i) {
      const uint32_t lv = levels[i];
      wave_counts_[lv]++;
      if (pending_[i].kind != PendingNode::Kind::Dispatch) {
        wave_has_transfer_[lv] = 1;
      }
    }
    wave_offsets_.resize(n_waves);
    uint32_t running = 0;
    for (size_t w = 0; w < n_waves; ++w) {
      wave_offsets_[w] = running;
      running += wave_counts_[w];
    }
    wave_order_.resize(n_nodes);
    for (size_t i = 0; i < n_nodes; ++i) {
      const uint32_t lv = levels[i];
      wave_order_[wave_offsets_[lv]++] = static_cast<uint32_t>(i);
    }
    std::array<VkDescriptorBufferInfo, kComputeBindingBudget> buffer_info;
    std::array<VkWriteDescriptorSet, kComputeBindingBudget> writes;
    size_t cursor = 0;
    // Push-constant elision state for this command buffer: push constants
    // persist per pipeline layout inside one command buffer, so a dispatch
    // that repeats the previous dispatch's pipeline and params byte-for-byte
    // can skip the CmdPushConstants call. Numerics-inert (the state after
    // the skipped push is identical); saves one driver call per repeat.
    ComputeParams last_pushed_params{};
    bool last_pushed_params_valid = false;
    for (uint32_t w = 0; w <= waves; ++w) {
    const uint32_t cnt = wave_counts_[w];
    const bool wave_pure_dispatch = (wave_has_transfer_[w] == 0);
    bool barrier_owed = (w > 0) || wave0_barrier;
    for (uint32_t k = 0; k < cnt; ++k) {
      const size_t i = wave_order_[cursor++];
      // One dependency barrier per wave, on the wave head; every later node
      // of the wave rides it hazard-free. Pure compute waves use
      // record_dispatch_barrier() when compute_barrier() is enabled.
      bool preceded_by_barrier = false;
      if (barrier_owed) {
        if (wave_pure_dispatch) {
          // The barrier orders the previous wave; it can stay
          // compute-scoped only when no node of this wave hazards on
          // the recorded transfer work (the wave's nodes are
          // wave_order_[cursor - 1 - k, cursor - 1 - k + cnt)).
          bool wave_transfer_hazard = false;
          const size_t wave_base = cursor - 1 - k;
          for (uint32_t j = k; j < cnt && !wave_transfer_hazard; ++j) {
            const PendingNode& dep = pending_[wave_order_[wave_base + j]];
            wave_transfer_hazard = hazard_involves_transfer(
                {dep.rd.data(), dep.nr}, {dep.wr.data(), dep.nw});
          }
          // Gate the wave-head barrier on the same range evidence the
          // non-wave path uses: when no node of this wave range-hazards
          // on work recorded since the last barrier, the barrier is
          // provably redundant and is skipped (the tracker carries
          // forward instead of clearing). Submission-boundary heads
          // (wave 0 under wave0_barrier) stay unconditional per the
          // #2424 G18G bisect.
          bool wave_tracker_hazard = false;
          if (w > 0 && !wave_transfer_hazard) {
            for (uint32_t j = 0; j < cnt && !wave_tracker_hazard; ++j) {
              const PendingNode& dep = pending_[wave_order_[wave_base + j]];
              wave_tracker_hazard =
                  boundary_decision(
                      tracker_,
                      {dep.rd.data(), dep.nr},
                      {dep.wr.data(), dep.nw}) == BoundaryDecision::Barrier;
            }
          }
          if (w == 0 || wave_transfer_hazard || wave_tracker_hazard) {
            record_dispatch_barrier(wave_transfer_hazard);
            trace::counters().barriers_emitted++;
            prof::get().on_barrier(true);
            preceded_by_barrier = true;
          } else {
            trace::counters().barriers_skipped++;
            prof::get().on_barrier(false);
          }
        } else {
          record_dependency_barrier();
          trace::counters().barriers_emitted++;
          prof::get().on_barrier(true);
          preceded_by_barrier = true;
        }
        barrier_owed = false;
      } else {
        trace::counters().barriers_skipped++;
        prof::get().on_barrier(false);
      }
      const PendingNode& node = pending_[i];
      if (node.kind == PendingNode::Kind::Dispatch) {
        if (tape_full_barriers()) {
          // Diagnostic: the heaviest dependency before every dispatch
          // (degenerates the wave schedule; not counted as a decision).
          record_dependency_barrier();
          preceded_by_barrier = true;
        }
        prof::get().before_dispatch(
            this, current_slot_, cmd_, preceded_by_barrier);
        VkPipelineLayout pipeline_layout = compute.pipeline_layout();
        const bool pipeline_changed = (node.pipeline != bound_pipeline_);
        if (pipeline_changed) {
          dt.CmdBindPipeline(
              cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, node.pipeline);
          bound_pipeline_ = node.pipeline;
        }
        if (compute.push_descriptors()) {
          for (uint32_t b = 0; b < node.binding_count; ++b) {
            buffer_info[b] = {node.bindings[b].buffer,
                              node.bindings[b].offset,
                              node.bindings[b].range};
            writes[b] = VkWriteDescriptorSet{
                VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                nullptr,
                VK_NULL_HANDLE,
                b,
                0,
                1,
                VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                nullptr,
                &buffer_info[b],
                nullptr};
          }
          timeline::ScopedEvent tl_push_write(
              timeline::Kind::DescUpdate,
              timeline::SubKind::DescWrite,
              encoder_id_,
              static_cast<uint64_t>(node.binding_count));
          dt.CmdPushDescriptorSetKHR(
              cmd_,
              VK_PIPELINE_BIND_POINT_COMPUTE,
              pipeline_layout,
              0,
              node.binding_count,
              writes.data());
        } else {
          dt.CmdBindDescriptorSets(
              cmd_,
              VK_PIPELINE_BIND_POINT_COMPUTE,
              pipeline_layout,
              0,
              1,
              &node.descriptor_set,
              0,
              nullptr);
        }
        if (pipeline_changed || !last_pushed_params_valid ||
            std::memcmp(
                &last_pushed_params, &node.params, sizeof(node.params)) !=
                0) {
          dt.CmdPushConstants(
              cmd_,
              pipeline_layout,
              VK_SHADER_STAGE_COMPUTE_BIT,
              0,
              sizeof(node.params),
              &node.params);
          last_pushed_params = node.params;
          last_pushed_params_valid = true;
        }
        {
          // Same kernel-tagged event as the direct path records, so a
          // timeline names every kernel recorded into a command buffer.
          timeline::ScopedEvent tl_dispatch(
              timeline::Kind::CmdRecord,
              timeline::SubKind::Dispatch,
              encoder_id_,
              static_cast<uint64_t>(node.profile_kernel));
          dt.CmdDispatch(
              cmd_,
              node.group_count_x,
              node.group_count_y,
              node.group_count_z);
        }
        trace::current_prim() = node.prim;
        prof::get().after_dispatch(
            this,
            current_slot_,
            cmd_,
            node.profile_kernel,
            node.params,
            std::span<const ComputeBinding>(
                node.bindings.data(), node.binding_count),
            node.group_count_x,
            node.group_count_y,
            node.group_count_z,
            node.host_t0 != 0 ? prof::host_ns() - node.host_t0 : 0,
            node.tape);
        trace::current_prim() = submit_prim;
        if (export_dep_masks()) {
          // A node that rode its wave's barrier is provably disjoint from
          // everything since that barrier (the level assignment proved no
          // hazard against any earlier node); a wave-head node recorded
          // the barrier itself.
          uint32_t usc_signature = 0;
          for (uint32_t b = 0; b < node.nr + node.nw; ++b) {
            const TrackedRange& r =
                b < node.nr ? node.rd[b] : node.wr[b - node.nr];
            usc_signature = usc_signature * 31 +
                uint32_t((uintptr_t)r.buffer ^ r.offset ^ r.end);
          }
          dep_records_.push_back(
              {static_cast<uint32_t>(preceded_by_barrier ? 0 : 1),
               static_cast<uint32_t>(
                   (dep_have_prev_ && usc_signature != dep_prev_signature_)
                       ? 1
                       : 0),
               ++dep_seq_});
          dep_prev_signature_ = usc_signature;
          dep_have_prev_ = 1;
        }
      } else if (node.kind == PendingNode::Kind::Copy) {
        VkBufferCopy region{};
        region.srcOffset = node.src_offset;
        region.dstOffset = node.dst_offset;
        region.size = node.size;
        dt.CmdCopyBuffer(cmd_, node.src, node.dst, 1, &region);
      } else if (node.kind == PendingNode::Kind::Fill) {
        dt.CmdFillBuffer(
            cmd_, node.dst, node.write_offset, node.size, node.value);
      } else {
        dt.CmdUpdateBuffer(
            cmd_,
            node.dst,
            node.write_offset,
            node.update_data.size(),
            node.update_data.data());
      }
      for (uint32_t r = 0; r < node.nr; ++r) {
        tracker_.add_read(node.rd[r]);
      }
      for (uint32_t r = 0; r < node.nw; ++r) {
        tracker_.add_write(node.wr[r]);
      }
      if (node.kind != PendingNode::Kind::Dispatch) {
        for (uint32_t r = 0; r < node.nr; ++r) {
          transfer_accesses_.push_back({node.rd[r], false});
        }
        for (uint32_t r = 0; r < node.nw; ++r) {
          transfer_accesses_.push_back({node.wr[r], true});
        }
      }
    }
    }
  }
  pending_.clear();
}

void CommandEncoder::commit(const char* reason) {
    std::lock_guard<std::recursive_mutex> op_lk(op_mutex_);

  if (!recording_ && pending_.empty() && wait_semaphores_.empty() &&
      signal_semaphores_.empty() && completed_handlers_.empty()) {
    trace::counters().commit_calls_noop++;
    if (env_set("MLX_OMARCHY_TRACE_DISPATCH")) {
      fprintf(stderr, "[rtmod] COMMIT-NOOP\n");
    }
    return;
  }
  trace::counters().commit_calls_with_work++;
  submit(reason);
}

void CommandEncoder::synchronize(const char* reason) {
  timeline::ScopedEvent tl_sync(
      timeline::Kind::StepEnd,
      timeline::SubKind::Synchronize,
      encoder_id_,
      static_cast<uint64_t>(node_count_));
  commit(reason);
  join_last_completion(reason);
}

void CommandEncoder::wait_outstanding_submissions() {
  // A deferred-signal producer on another stream may still hold an
  // uncommitted batch; flush it before snapshotting so its submission is
  // queued ahead of ours and its reserved value is included in the wait.
  // The flush runs before op_mutex_ for the same reason Event::wait does
  // it before recording: a flush on a foreign encoder can take that
  // encoder's op_mutex_, so holding ours here would let two encoders
  // deadlock each other's flush. Device-side waits written into a
  // submission get no later chance to flush - on a single in-order
  // queue a wait that lands ahead of its producer's submission blocks
  // the queue forever.
  flush_deferred_signal_encoders();
  std::lock_guard<std::recursive_mutex> op_lk(op_mutex_);

  // Timeline wait on the device completion semaphore at the newest
  // reserved value: the next submission this encoder commits starts only
  // after every submission reserved so far, on any stream, has completed.
  // The wait rides that next submission, so no extra submission is
  // created and the host never blocks. Reading the value here is safe
  // against self-deadlock: this stream's own next completion value is
  // reserved strictly later (at commit), so the waited value always
  // belongs to a submission queued ahead of ours.
  uint64_t value = device_.completions().last_reserved();
  if (value == 0) {
    return;
  }
  add_semaphore_wait(device_.completions().semaphore(), value, nullptr);
}

ComputeBinding CommandEncoder::sdpa_merge_counters(uint32_t heads) {
  // Two words per head: an arrival count and a publish count for the
  // single-dispatch split-K merge (sdpa_decode_split_p1m.comp).
  const uint32_t words = std::max<uint32_t>(2u * heads, 128u);
  if (capture_) {
    auto& rb = capture_bufs();
    if (rb.sdpa_counter_words == 0) {
      rb.sdpa_counter = omarchy::allocator().malloc(
          static_cast<size_t>(words) * sizeof(uint32_t));
      auto* vb = static_cast<VulkanBuffer*>(rb.sdpa_counter.ptr());
      fill_buffer(
          vb->buffer,
          0u,
          static_cast<VkDeviceSize>(words) * sizeof(uint32_t),
          0u);
      rb.sdpa_counter_words = words;
    }
    if (rb.sdpa_counter_words >= words) {
      auto* vb = static_cast<VulkanBuffer*>(rb.sdpa_counter.ptr());
      return ComputeBinding{
          vb->buffer,
          0u,
          static_cast<VkDeviceSize>(rb.sdpa_counter_words) *
              sizeof(uint32_t),
          vb};
    }
    // A larger counter than the recipe's would leave captured handles
    // dangling; decline this recipe and bind the live buffer.
    capture_mark_dirty();
  }
  if (sdpa_counter_words_ < words) {
    sdpa_counter_buf_ = omarchy::allocator().malloc(
        static_cast<size_t>(words) * sizeof(uint32_t));
    auto* vb = static_cast<VulkanBuffer*>(sdpa_counter_buf_.ptr());
    // In-stream fill (the resnorm ticket's pattern): the pool's one-time
    // zeroing is a recorded vkCmdFillBuffer ordered before the first merge
    // dispatch, so it can never land on a buffer the device never sees.
    fill_buffer(
        vb->buffer, 0u, static_cast<VkDeviceSize>(words) * sizeof(uint32_t), 0u);
    sdpa_counter_words_ = words;
  }
  auto* vb = static_cast<VulkanBuffer*>(sdpa_counter_buf_.ptr());
  return ComputeBinding{
      vb->buffer, 0u, static_cast<VkDeviceSize>(sdpa_counter_words_) * sizeof(uint32_t), vb};
}

void CommandEncoder::submit(const char* reason) {
  // The submitting thread may predate Runtime::init (the MLX stream thread).
  raise_cpu_clamp_this_thread();
  // Deferred signals let another thread queue (or this flush commit) wait/
  // signal ops against this encoder: serialize the snapshot below against
  // add_semaphore_wait/add_semaphore_signal.
  std::lock_guard<std::mutex> pending_lk(pending_sem_mutex_);
  auto& dt = vk::device_table();
  if (env_set("MLX_OMARCHY_TRACE_DISPATCH")) {
    fprintf(stderr, "[rtmod] SUBMIT-ENTER tid=%lu\n", (unsigned long)syscall(SYS_gettid));
  }
  // Wave scheduling: record the buffered nodes into the command buffer
  // now, in wave order, before the readback barrier and EndCommandBuffer.
  emit_pending();
  bool was_recording = recording_;
  uint64_t submit_t0 = prof::get().profiling() ? prof::host_ns() : 0;
  uint64_t close_t = 0;
  uint64_t queue_t0 = 0;
  uint64_t queue_t1 = 0;
  uint64_t submitted = 0;

  if (recording_) {
    timeline::ScopedEvent tl_end(
        timeline::Kind::CmdRecord,
        timeline::SubKind::CmdEnd,
        encoder_id_,
        static_cast<uint64_t>(node_count_));
    if (gated_barriers()) {
      VkMemoryBarrier readback{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
      readback.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
      readback.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
      dt.CmdPipelineBarrier(
          cmd_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
          VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &readback,
          0, nullptr, 0, nullptr);
      trace::counters().barriers_emitted++;
      prof::get().on_barrier(true);
    }
    if (slot_timestamp_armed_ && timestamp_pool_ != VK_NULL_HANDLE) {
      dt.CmdWriteTimestamp(
          cmd_,
          VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
          timestamp_pool_,
          static_cast<uint32_t>(current_slot_ * 2 + 1));
    }
    prof::get().on_buffer_end(this, current_slot_, cmd_);
    VKX_CHECK(dt.EndCommandBuffer(cmd_));
    close_t = prof::get().profiling() ? prof::host_ns() : 0;
  }

  const int budget_ops_submitted =
      (!suppress_budget_ && was_recording) ? node_count_ : 0;
  const bool has_external_waits = !wait_semaphores_.empty();
  const int ts_slot = current_slot_;
  const bool use_gpu_ts = was_recording && slot_timestamp_armed_ &&
      timestamp_pool_ != VK_NULL_HANDLE;
  const auto submit_wall = StreamBudget::Clock::now();

  auto& wait_sems = submit_wait_sems_;
  auto& wait_values = submit_wait_values_;
  auto& wait_stages = submit_wait_stages_;
  wait_sems.clear();
  wait_values.clear();
  wait_sems.reserve(wait_semaphores_.size() + 1);
  wait_values.reserve(wait_semaphores_.size() + 1);
  // In-order stream: this submission waits for the stream's previous
  // submission. Vulkan defines no execution or memory dependency between
  // submissions without a semaphore wait, and the per-dispatch barriers
  // cover hazards inside one command buffer only. Without this wait, a
  // submission queued behind long work can read a prior tiny submission's
  // output before that write lands (Honeykrisp: compiled 4-bit decode
  // read an eager one-element f32 as recycled page garbage, 20/20).
  // Waiting on an already-signaled timeline value is a driver
  // pass-through, so the shallow-queue case pays nothing.
  if (last_completion_ != 0) {
    wait_sems.push_back(device_.completions().semaphore());
    wait_values.push_back(last_completion_);
  }
  for (auto& pending : wait_semaphores_) {
    wait_sems.push_back(pending.semaphore);
    wait_values.push_back(pending.value);
  }
  wait_stages.assign(wait_sems.size(), VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);

  VkTimelineSemaphoreSubmitInfo timeline{
      VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
  timeline.waitSemaphoreValueCount = static_cast<uint32_t>(wait_values.size());
  timeline.pWaitSemaphoreValues = wait_values.data();

  VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
  si.pNext = &timeline;
  si.waitSemaphoreCount = static_cast<uint32_t>(wait_sems.size());
  si.pWaitSemaphores = wait_sems.data();
  si.pWaitDstStageMask = wait_stages.data();
  si.commandBufferCount = recording_ ? 1u : 0u;
  si.pCommandBuffers = recording_ ? &cmd_ : nullptr;

  // Every submission also signals the device completion timeline; user
  // (event) signals ride along in the same submission, in order.
  auto& signal_sems = submit_signal_sems_;
  auto& signal_values = submit_signal_values_;
  signal_sems.clear();
  signal_values.clear();
  signal_sems.reserve(signal_semaphores_.size() + 1);
  signal_values.reserve(signal_semaphores_.size() + 1);
  for (auto& pending : signal_semaphores_) {
    // Deferred signals let several Event::signal calls on the same Event
    // coalesce into one submission; pSignalSemaphores must not repeat a
    // semaphore, so merge to the highest value per handle. Every pending
    // on_submit still fires below regardless of the merge.
    bool merged = false;
    for (size_t i = 0; i < signal_sems.size(); ++i) {
      if (signal_sems[i] == pending.semaphore) {
        if (pending.value > signal_values[i]) {
          signal_values[i] = pending.value;
        }
        merged = true;
        break;
      }
    }
    if (!merged) {
      signal_sems.push_back(pending.semaphore);
      signal_values.push_back(pending.value);
    }
  }

  // Ownership moves to the dispatcher entry: each pending-semaphore
  // keepalive keeps its Event alive, and handlers run on the completion
  // thread. The batch's buffers need no shared_ptr: they were stamped
  // with the completion value below, and the allocator quarantine keeps
  // any freed-but-in-flight buffer out of the reuse cache until its
  // generation drains.
  std::vector<std::shared_ptr<void>> keepalive;
  for (auto& pool : retired_pools_) {
    keepalive.push_back(std::move(pool));
  }
  retired_pools_.clear();
  for (auto& pending : wait_semaphores_) {
    keepalive.push_back(std::move(pending.keepalive));
  }
  for (auto& pending : signal_semaphores_) {
    keepalive.push_back(std::move(pending.keepalive));
  }

  {
    // VkQueue is externally synchronized: the lock covers completion-value
    // assignment (timeline signals must increase along the queue) through
    // QueueSubmit and the dispatcher enqueue. It is never held across a
    // host wait.
    std::unique_lock<std::mutex> lk(device_.queue_mutex(), std::defer_lock);
    {
      timeline::ScopedEvent tl_qlock(
          timeline::Kind::QueueSubmit,
          timeline::SubKind::QueueLockWait,
          encoder_id_);
      lk.lock();
    }
    // Khronos guidance: HOST_VISIBLE memory without HOST_COHERENT needs an
    // explicit flush before submission.
    {
      timeline::ScopedEvent tl_flush(
          timeline::Kind::Readback,
          timeline::SubKind::FlushNoncoherent,
          encoder_id_);
      omarchy::allocator().flush_noncoherent(device_.handle());
    }
    uint64_t completion_value = device_.completions().reserve();
    // Hand the batch's write set to the dispatcher so completion-time
    // invalidation only touches the buffers this submission wrote. The
    // same set rides the resubmit record so a recovery resubmission at a
    // fresh completion value re-notes it.
    std::vector<VkBuffer> batch_writes(
        pending_write_bufs_.begin(), pending_write_bufs_.end());
    device_.completions().note_batch_writes(
        completion_value, std::vector<VkBuffer>(batch_writes));
    // GPU work is now in flight: keep the CPU complex out of the deep idle
    // state while it runs (T8103 GPU performance state; cpu_pd_hold.h).
    cpu_pd_hold_note_submit(device_, completion_value);
    // Stamp every buffer referenced by this batch with the completion
    // value just reserved. Free-before-drain sends such buffers to the
    // allocator quarantine; release_quarantine recycles them one
    // generation later. Semaphore keepalives still move into the
    // dispatcher payload below.
    {
      timeline::ScopedEvent tl_stamp(
          timeline::Kind::QueueSubmit,
          timeline::SubKind::StampBatch,
          encoder_id_,
          static_cast<uint64_t>(batch_buffers_.size()));
      omarchy::allocator().stamp_batch(batch_buffers_, completion_value);
    }
    batch_buffers_.clear();
    pending_write_bufs_.clear();
    VkSemaphore completion_sem = device_.completions().semaphore();
    signal_sems.push_back(completion_sem);
    signal_values.push_back(completion_value);
    timeline.signalSemaphoreValueCount =
        static_cast<uint32_t>(signal_values.size());
    timeline.pSignalSemaphoreValues = signal_values.data();
    si.signalSemaphoreCount = static_cast<uint32_t>(signal_sems.size());
    si.pSignalSemaphores = signal_sems.data();
    try {
      queue_t0 = prof::get().profiling() ? prof::host_ns() : 0;
      // Deterministic swallow simulation for the recovery ladder, in the
      // two field-observed classes:
      //
      // MLX_OMARCHY_TEST_DROP_SUBMIT drops the Nth (1-based) QueueSubmit
      // entirely, the way Honeykrisp drops submissions in burst windows:
      // the batch never begins, so its started event never sets and
      // recovery rung 1 (kick + resubmit at fresh values) must fire.
      //
      // MLX_OMARCHY_TEST_DROP_SIGNAL submits the Nth batch but strips
      // every timeline signal from it (ride-along user events AND the
      // device completion): the kernels execute and the started event
      // sets, but no signal ever publishes - the executed-but-unsignaled
      // class - so recovery rung 2 (host vkSignalSemaphore) must fire.
      //
      // Both share one submit sequence; the host still publishes the
      // completion entry, so the watchdog waits on a signal the GPU will
      // never (submit-drop) / did not (signal-strip) deliver. Comma-
      // separated 1-based ordinals: "1" hits the first submit, "1,2" the
      // first two (consecutive-swallow recovery proof).
      static std::atomic<uint64_t> submit_sequence{0};
      uint64_t ordinal = submit_sequence.fetch_add(1) + 1;
      auto env_hits_ordinal = [ordinal](const char* name) {
        const char* e = env_str(name);
        if (!e) {
          return false;
        }
        char* p = const_cast<char*>(e);
        while (*p) {
          if (strtoull(p, &p, 10) == ordinal) {
            return true;
          }
          if (*p == ',') {
            ++p;
          } else {
            break;
          }
        }
        return false;
      };
      bool simulate_drop = env_hits_ordinal("MLX_OMARCHY_TEST_DROP_SUBMIT");
      bool simulate_strip =
          !simulate_drop && env_hits_ordinal("MLX_OMARCHY_TEST_DROP_SIGNAL");
      if (simulate_strip) {
        si.signalSemaphoreCount = 0;
        si.pSignalSemaphores = nullptr;
        timeline.signalSemaphoreValueCount = 0;
        timeline.pSignalSemaphoreValues = nullptr;
      }
      if (simulate_drop) {
        fprintf(stderr, "[rtmod] TEST-DROP tid=%lu cv=%lu\n",
                (unsigned long)syscall(SYS_gettid), (unsigned long)completion_value);
      } else if (simulate_strip) {
        fprintf(stderr, "[rtmod] TEST-STRIP tid=%lu cv=%lu\n",
                (unsigned long)syscall(SYS_gettid), (unsigned long)completion_value);
      } else {
        timeline::ScopedEvent tl_qsub(
            timeline::Kind::QueueSubmit,
            timeline::SubKind::VkQueueSubmit,
            encoder_id_,
            completion_value);
        // No submission fence: recycle safety comes from the completion
        // timeline's one-generation rule (observing a later drain proves
        // the driver's submit-final cleanup), so a submit carries no
        // fence and the host issues no per-submit syncobj poll.
        const VkResult submit_result =
            dt.QueueSubmit(device_.queue(), 1, &si, VK_NULL_HANDLE);
        if (submit_result != VK_SUCCESS) {
          // A synchronous QueueSubmit failure is a rejection of this
          // submission, not a GPU hang: on Borealis the kernel's -EINVAL
          // surfaces through vk_device_set_lost, so it reports as
          // VK_ERROR_DEVICE_LOST even though the device is fine (issue
          // #526). A genuinely lost device is discovered at a wait or
          // poll, never inside the submit call. Name the failing
          // parameters so the kernel's rejection log can be matched
          // field-for-field.
          std::string waits;
          for (size_t i = 0; i < wait_sems.size(); ++i) {
            waits += (i ? "," : "") + std::to_string(wait_values[i]);
          }
          std::string signals;
          for (size_t i = 0; i < signal_sems.size(); ++i) {
            signals += (i ? "," : "") + std::to_string(signal_values[i]);
          }
          throw std::runtime_error(
              std::string("[omarchy] invalid submission: vkQueueSubmit "
                          "rejected with ") +
              vk::result_string(submit_result) +
              " (ordinal=" + std::to_string(ordinal) +
              " encoder=" + std::to_string(encoder_id_) +
              " cv=" + std::to_string(completion_value) +
              " nodes=" + std::to_string(node_count_) +
              " work=" + std::to_string(batch_work_) +
              " command_buffer=" + std::to_string(si.commandBufferCount) +
              " wait_values=[" + waits + "]" +
              " signal_values=[" + signals + "]" +
              ")");
        }
      }
      queue_t1 = prof::get().profiling() ? prof::host_ns() : 0;
    } catch (...) {
      // The submission never reached the driver: the ended command buffer
      // and the pending semaphore lists are dead (their keepalives have
      // already moved into the local payload and die with this frame).
      // Reset the encoder so it can be reused or destroyed cleanly; the
      // typed error propagates to the stream's error handling. The
      // batch's buffer stamps are harmless: those buffers stay alive via
      // their arrays or the quarantine.
      batch_buffers_.clear();
      pending_.clear();
      pending_write_bufs_.clear();
      dep_records_.clear();
      recording_ = false;
      slot_timestamp_armed_ = false;
      budget_ops_ = 0;
      resnorm_ticket_slot_ = -1;
      split_ticket_slot_ = -1;
      node_count_ = 0;
      batch_work_ = 0;
      batch_has_prefill_ = false;
      batch_has_moe_gather_ = false;
      batch_has_moe_gather_q4_ = false;
      wait_semaphores_.clear();
      signal_semaphores_.clear();
      completed_handlers_.clear();
      deferred_signals_pending_ = false;
      reset_dependency_tracking();
      // The reserved completion value can never signal GPU-side: without
      // a pending entry, later joins would block on drained_value_
      // forever. Publish the empty entry - its waiters get the typed
      // watchdog error instead of an unbounded join (reserved values must
      // always have a completion entry).
      device_.completions().enqueue(completion_value, {}, {});
      throw;
    }
    // Publish only after the submit: the dispatcher must never wait on a
    // value whose submission has not been handed to the driver.
    // Retain everything the batch put on the queue so the watchdog's
    // recovery ladder can resubmit it if Honeykrisp drops the submission
    // (erased when the completion drains).
    {
      CompletionDispatcher::ResubmitBatch batch;
      batch.value = completion_value;
      batch.cmd = recording_ ? cmd_ : VK_NULL_HANDLE;
      batch.wait_sems = wait_sems;
      batch.wait_values = wait_values;
      batch.signal_sems = signal_sems;
      batch.signal_values = signal_values;
      batch.writes = batch_writes;
      device_.completions().retain_for_resubmit(
          completion_value, std::move(batch));
    }
    // Publish the carrying completion value to every queued signal's
    // owner: deferred signals (defer_commits_enabled) could not name it at
    // queue time. Runs before the keepalive list moves into the
    // dispatcher — on a fire-and-forget Event the queued keepalive can
    // be the last reference, and a completion thread draining it first
    // would free the publish target under the hook.
    for (auto& pending : signal_semaphores_) {
      if (pending.on_submit) {
        pending.on_submit(completion_value);
      }
    }
    if (budget_ops_submitted > 0 && budget_) {
      const double reserved = budget_->commit(budget_ops_submitted);
      const auto& caps = device_.capabilities();
      const uint32_t valid_bits = caps.queue_timestamp_valid_bits;
      const double period_s =
          static_cast<double>(caps.timestamp_period) * 1e-9;
      completed_handlers_.push_back(
          [budget = budget_,
           device_handle = device_.handle(),
           ts_pool = timestamp_pool_,
           query_first = static_cast<uint32_t>(ts_slot * 2),
           valid_bits,
           period_s,
           ops = budget_ops_submitted,
           reserved,
           use_gpu_ts,
           has_external_waits,
           submit_wall]() {
            if (use_gpu_ts) {
              double start_s = 0.0;
              double end_s = 0.0;
              bool measured = false;
              if (runtime_alive() && ts_pool != VK_NULL_HANDLE) {
                uint64_t ticks[2] = {0, 0};
                VkResult qr = vk::device_table().GetQueryPoolResults(
                    device_handle,
                    ts_pool,
                    query_first,
                    2u,
                    sizeof(ticks),
                    ticks,
                    sizeof(uint64_t),
                    VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
                if (qr == VK_SUCCESS) {
                  auto [gs, ge] = budget->unwrap_gpu_ticks(
                      ticks[0], ticks[1], valid_bits, period_s);
                  start_s = gs;
                  end_s = ge;
                  measured = true;
                }
              }
              budget->complete(reserved, ops, start_s, end_s, measured);
              return;
            }
            auto done_wall = StreamBudget::Clock::now();
            double start_s = StreamBudget::monotonic_seconds(submit_wall);
            double end_s = StreamBudget::monotonic_seconds(done_wall);
            if (end_s < start_s) {
              end_s = start_s;
            }
            budget->complete(
                reserved, ops, start_s, end_s, !has_external_waits);
          });
    }
    device_.completions().enqueue(
        completion_value,
        std::move(keepalive),
        std::move(completed_handlers_),
        was_recording ? slots_[current_slot_].started : VK_NULL_HANDLE);
    last_completion_ = completion_value;
    submitted = completion_value;
    if (resnorm_ticket_slot_ >= 0) {
      resnorm_ticket_in_flight_[resnorm_ticket_slot_] = completion_value;
      resnorm_ticket_slot_ = -1;
    }
    if (split_ticket_slot_ >= 0) {
      split_ticket_in_flight_[split_ticket_slot_] = completion_value;
      split_ticket_slot_ = -1;
    }
    if (was_recording) {
      slots_[current_slot_].in_flight = completion_value;
    }
    trace::counters().vk_submissions++;
    if (env_set("MLX_OMARCHY_TRACE_DISPATCH")) {
      for (size_t wi = 0; wi < wait_sems.size(); ++wi) {
        uint64_t cnt = 0;
        dt.GetSemaphoreCounterValue(device_.handle(), wait_sems[wi], &cnt);
        fprintf(stderr,
                "[rtmod]   wait[%lu] sem=%p val=%lu cnt=%llu\n",
                (unsigned long)wi,
                (void*)wait_sems[wi],
                (unsigned long)wait_values[wi],
                (unsigned long long)cnt);
      }
      fprintf(stderr,
              "[rtmod] SUBMIT t=%lu tid=%lu cv=%lu waits=%lu sigs=%lu cmds=%u reason=%s\n",
              (unsigned long)std::chrono::duration_cast<std::chrono::nanoseconds>(
                  std::chrono::steady_clock::now().time_since_epoch()).count(),
              (unsigned long)syscall(SYS_gettid),
              (unsigned long)completion_value,
              (unsigned long)wait_sems.size(),
              (unsigned long)signal_values.size(),
              (unsigned)si.commandBufferCount,
              reason);
    }
  }

  recording_ = false;
  slot_timestamp_armed_ = false;
  budget_ops_ = 0;
  node_count_ = 0;
  batch_work_ = 0;
  batch_has_prefill_ = false;
  batch_has_moe_gather_ = false;
  batch_has_moe_gather_q4_ = false;
  pending_.clear();
  pending_write_bufs_.clear();
  // Phase-1 records have no consumer yet; bound the vector at the batch
  // boundary like every other per-batch list.
  dep_records_.clear();
  wait_semaphores_.clear();
  signal_semaphores_.clear();
  completed_handlers_.clear();
  deferred_signals_pending_ = false;
  // Drop the tracker at the submission boundary (M2D-6, phase 3): every
  // submission already waits on this stream's previous completion at
  // ALL_COMMANDS, so a carried range can never be a live hazard - it can
  // only alias a recycled VkBuffer and false-fire the next head barrier.
  // That is the 9B stall map's ResNorm -> Word edge: the decode loop
  // closes a submission between them each layer and the carried set
  // barriered 100% of the time on provably-dead ranges. Cleared state
  // means the next head always rides the in-order wait. Clears the
  // PAR-96 widen cache too: its entries were noted against this batch's
  // tracker epochs and pending nodes, so a survivor can only hit on a
  // recycled VkBuffer handle and return a stale f32 activation.
  reset_dependency_tracking();
  prof::get().on_submit_boundary(submitted, close_t, queue_t0, queue_t1);
  prof::get().on_submit_end(
      this,
      submitted,
      submit_t0 != 0 ? prof::host_ns() - submit_t0 : 0,
      was_recording ? current_slot_ : -1);

  // No vkResetCommandBuffer: the buffer may still be executing. The ring
  // slot is marked in flight above; ensure_recording() only reuses a slot
  // whose submission completed (or joins the oldest), and BeginCommandBuffer
  // then resets the buffer implicitly (the pool was created with
  // RESET_COMMAND_BUFFER_BIT).
}

CommandEncoder& get_command_encoder(Stream s) {
  // Mirrors the CUDA backend: the per-thread table misses for a stream
  // created on another thread, so fall back to the global thread-unsafe
  // table and finally raise the upstream std::runtime_error contract.
  // unordered_map::at would throw std::out_of_range, which escapes the
  // caller's catch(std::runtime_error) and terminates the process.
  auto& encoders = get_command_encoders();
  auto it = encoders.find(s.index);
  if (it == encoders.end()) {
    auto& global_encoders = get_global_command_encoders();
    it = global_encoders.find(s.index);
    if (it == global_encoders.end()) {
      throw std::runtime_error(
          "There is no Stream(gpu, " + std::to_string(s.index) +
          ") in current thread.");
    }
  }
  return *it->second;
}

std::unordered_map<int, std::shared_ptr<CommandEncoder>>&
get_command_encoders() {
  static thread_local std::unordered_map<int, std::shared_ptr<CommandEncoder>>
      encoders;
  // Constructed after `encoders` so it destructs FIRST at thread exit: the
  // flag it raises tells encoder destructors to skip synchronize()/commit().
  static thread_local EncoderExitSentinel exit_sentinel;
  (void)exit_sentinel;
  return encoders;
}

std::unordered_map<int, std::shared_ptr<CommandEncoder>>&
get_global_command_encoders() {
  static std::unordered_map<int, std::shared_ptr<CommandEncoder>>
      global_encoders;
  return global_encoders;
}

void synchronize_pending_encoders() {
  for (auto& [idx, enc] : get_command_encoders()) {
    if (enc->needs_commit()) {
      enc->synchronize("vram readback");
    }
  }
  for (auto& [idx, enc] : get_global_command_encoders()) {
    if (enc->needs_commit()) {
      enc->synchronize("vram readback");
    }
  }
}

void flush_deferred_signal_encoders() {
  // Snapshot the registry, then commit outside the lock: commits re-enter
  // note_deferred_signals() paths and must not hold it. Entries whose flag
  // cleared in the meantime (already submitted) are skipped, not pruned;
  // the destructor or the next flush drops them.
  std::vector<std::weak_ptr<CommandEncoder>> pending;
  {
    std::lock_guard<std::mutex> lk(deferred_signal_registry_mutex());
    pending.reserve(deferred_signal_registry().size());
    for (auto& [ptr, weak] : deferred_signal_registry()) {
      pending.push_back(weak);
    }
    deferred_signal_registry().clear();
  }
  // Commits run outside the registry lock and under each encoder's
  // op_mutex_, so a commit from a foreign thread serializes against the
  // owner's recording. lock() keeps the encoder alive through its own
  // destructor's wait: an expired entry means the producer already died,
  // and its destructor drained the batch.
  for (auto& weak : pending) {
    std::shared_ptr<CommandEncoder> enc = weak.lock();
    if (enc && enc->deferred_signals_pending()) {
      enc->commit("deferred_signal_flush");
    }
  }
}

// --- Imported-graph dispatch replay (M4 Arm 2) ---

bool CommandEncoder::capture_leaf_matches(const array& a) const {
  if (!capture_) {
    return false;
  }
  const auto* vb = static_cast<const VulkanBuffer*>(a.buffer().ptr());
  if (vb == nullptr) {
    return false;
  }
  auto it = capture_->leaf_map.find(vb->buffer);
  if (it == capture_->leaf_map.end()) {
    return false;
  }
  const auto r = binding_tracked_range(binding(a));
  return it->second.offset == r.offset && it->second.end == r.end;
}

bool CommandEncoder::capture_leaf_view(const array& a) const {
  // True when a's storage is any view of a captured leaf input's
  // buffer — an exact window match or a shifted/shrunk view of it.
  if (!capture_) {
    return false;
  }
  const auto* vb = static_cast<const VulkanBuffer*>(a.buffer().ptr());
  return vb != nullptr && capture_->leaf_map.count(vb->buffer) != 0;
}

void CommandEncoder::capture_mark_dirty() {
  std::lock_guard<std::recursive_mutex> op_lk(op_mutex_);
  if (capture_) {
    capture_->dirty = true;
  }
}

void CommandEncoder::capture_note(const PendingNode& node) {
  if (!capture_) {
    return;
  }
  const uint32_t idx = static_cast<uint32_t>(capture_->nodes.size());
  capture_->nodes.push_back(node);
  auto leaf = [&](VkBuffer buf, uint32_t slot, const TrackedRange& range) {
    auto it = capture_->leaf_map.find(buf);
    if (it == capture_->leaf_map.end()) {
      return;
    }
    if (it->second.offset != range.offset || it->second.end != range.end) {
      // Same VkBuffer arena, different byte window — this binding is an
      // arena-mate of an input, not the input itself. Rebinding it at
      // replay would write into the caller's buffer at the wrong range.
      capture_->dirty = true;
      return;
    }
    capture_->leaves.push_back({idx, slot, it->second.input_idx, buf, range});
  };
  if (node.kind == PendingNode::Kind::Dispatch) {
    for (uint32_t b = 0; b < node.binding_count; ++b) {
      leaf(node.bindings[b].buffer, b, binding_tracked_range(node.bindings[b]));
    }
  } else {
    // An Update bound to a caller input would replay its captured host
    // bytes, not the current step's: no recipe, so the tape is not
    // replayable.
    if (node.kind == PendingNode::Kind::Update &&
        capture_->leaf_map.count(node.dst) != 0) {
      capture_->dirty = true;
      return;
    }
    if (node.kind == PendingNode::Kind::Copy && node.nr > 0) {
      leaf(node.src, kReplaySrcSlot, node.rd[0]);
    }
    if (node.nw > 0) {
      leaf(node.dst, kReplayDstSlot, node.wr[0]);
    }
  }
}

void CommandEncoder::begin_capture(
    std::unordered_map<VkBuffer, ReplayLeafInput> leaf_map) {
  std::lock_guard<std::recursive_mutex> op_lk(op_mutex_);
  capture_ = std::make_unique<Capture>();
  capture_->leaf_map = std::move(leaf_map);
}

std::unique_ptr<CommandEncoder::Capture> CommandEncoder::end_capture() {
  std::lock_guard<std::recursive_mutex> op_lk(op_mutex_);
  auto cap = std::move(capture_);
  capture_.reset();
  if (cap && (cap->dirty || cap->nodes.empty())) {
    return nullptr;
  }
  return cap;
}

void CommandEncoder::capture_abort() {
  std::lock_guard<std::recursive_mutex> op_lk(op_mutex_);
  if (capture_) {
    capture_->dirty = true;
  }
}

bool CommandEncoder::Capture::plan_write_sinks(
    const std::vector<int>& out_src,
    std::unordered_set<uint32_t>& pin_inputs) {
  std::unordered_set<uint32_t> donated(out_src.begin(), out_src.end());
  // A captured node's write binding that covers a caller input's window
  // is a dead store into donated storage: the tape consumed the input,
  // the allocator reissued its bytes, and no output carries the write
  // back. Rebinding such a binding at replay would scribble on the
  // caller's live array, so write leaves — and reads of that window
  // after the first write — keep the captured buffer, which the caller
  // pins in |held|.
  auto writes_leaf = [&](const ReplayLeaf& leaf) {
    if (leaf.slot == kReplayDstSlot) {
      return true;
    }
    if (leaf.slot == kReplaySrcSlot) {
      return false;
    }
    const PendingNode& node = nodes[leaf.node_idx];
    for (uint32_t w = 0; w < node.nw; ++w) {
      if (node.wr[w].buffer == leaf.old_buffer &&
          node.wr[w].offset == leaf.old_range.offset &&
          node.wr[w].end == leaf.old_range.end) {
        return true;
      }
    }
    return false;
  };
  std::unordered_map<uint32_t, uint32_t> first_write;
  for (const auto& leaf : leaves) {
    if (!writes_leaf(leaf) || donated.count(leaf.input_idx)) {
      continue;
    }
    const PendingNode& node = nodes[leaf.node_idx];
    for (uint32_t r = 0; r < node.nr; ++r) {
      if (node.rd[r].buffer == leaf.old_buffer &&
          node.rd[r].offset == leaf.old_range.offset &&
          node.rd[r].end == leaf.old_range.end) {
        // One binding read and written by its own node cannot split
        // into a read rebind plus a write sink — refuse the recipe.
        return false;
      }
    }
    auto it = first_write.find(leaf.input_idx);
    if (it == first_write.end() || leaf.node_idx < it->second) {
      first_write[leaf.input_idx] = leaf.node_idx;
    }
  }
  for (auto& leaf : leaves) {
    auto it = first_write.find(leaf.input_idx);
    if (it == first_write.end()) {
      continue;
    }
    pin_inputs.insert(leaf.input_idx);
    if (writes_leaf(leaf) || leaf.node_idx > it->second) {
      leaf.sink = true;
    }
  }
  return true;
}

void CommandEncoder::capture_hold(const array& arr) {
  if (!capture_) {
    return;
  }
  if (auto data = arr.data_shared_ptr()) {
    capture_->held.push_back(data);
  }
}

void CommandEncoder::capture_output_offset_patch(
    const array& idx,
    uint64_t captured_items_offset,
    int64_t itemsize,
    int64_t span_lo,
    int64_t span_hi,
    std::vector<ReplayPatchDim> dims) {
  std::lock_guard<std::recursive_mutex> op_lk(op_mutex_);
  if (!capture_ || capture_->nodes.empty() || dims.empty()) {
    return;
  }
  auto* idx_buf =
      static_cast<const VulkanBuffer*>(idx.buffer().ptr());
  auto it = idx_buf ? capture_->leaf_map.find(idx_buf->buffer)
                    : capture_->leaf_map.end();
  if (it == capture_->leaf_map.end()) {
    // The index buffer is not a caller input: replay cannot re-derive
    // the offset, so this tape is not replayable.
    capture_->dirty = true;
    return;
  }
  // A view into an input's arena at a shifted byte window matches the
  // buffer but not the arg: capture reads word 0 of the view, replay
  // would read word 0 of the arg. Refuse instead of patching offsets
  // from the wrong words.
  const auto idx_range = binding_tracked_range(binding(idx));
  if (it->second.offset != idx_range.offset ||
      it->second.end != idx_range.end) {
    capture_->dirty = true;
    return;
  }
  auto& node = capture_->nodes.back();
  if (node.kind != PendingNode::Kind::Dispatch) {
    capture_->dirty = true;
    return;
  }
  // The patch re-derives the offset from flat int32 words, matching the
  // contiguous 1-D int32 index arrays the host path computes from. Wider
  // index dtypes (is_dynamic_offset_index_dtype admits int8..uint64) and
  // strided or scalar layouts cannot re-derive correctly from flat words:
  // refuse instead of patching offsets from the wrong words.
  if (idx.dtype() != int32 || idx.ndim() != 1 || idx.strides()[0] != 1 ||
      idx.size() < static_cast<int64_t>(dims.size())) {
    capture_->dirty = true;
    return;
  }
  const auto* words = idx.data<int32_t>();
  ReplayPatch patch;
  patch.node_idx = static_cast<uint32_t>(capture_->nodes.size() - 1);
  patch.span_lo = span_lo;
  patch.span_hi = span_hi;
  patch.dims = std::move(dims);
  uint64_t base = captured_items_offset;
  for (auto& d : patch.dims) {
    d.input_idx = it->second.input_idx;
    base -= static_cast<uint64_t>(
        static_cast<int64_t>(words[d.word_idx]) * d.stride_items);
  }
  patch.base_items = base;
  // The strided copy may divide output_offset by the u128 element
  // grouping; derive the divisor from the captured kernel first so a
  // capture at offset zero still selects u128 units.
  const uint64_t kernel_div =
      node.profile_kernel == ComputeKernel::CopyGeneralU128 &&
              itemsize > 0 && itemsize <= 16
          ? static_cast<uint64_t>(16 / itemsize)
          : 1;
  if (captured_items_offset % kernel_div != 0 ||
      node.params.output_offset != captured_items_offset / kernel_div) {
    capture_->dirty = true;
    return;
  }
  patch.divisor = static_cast<uint32_t>(kernel_div);
  // Every future offset must stay divisor-aligned: require each stride
  // term divisible, since base was captured aligned.
  for (const auto& d : patch.dims) {
    if (d.stride_items % patch.divisor != 0) {
      capture_->dirty = true;
      return;
    }
  }
  capture_->patches.push_back(std::move(patch));
}

bool CommandEncoder::replay_preflight(
    const Capture& cap,
    const std::vector<array>& inputs) {
  // The patch pass host-reads index words. Allocated storage is not
  // enough: match DynamicSliceUpdate::eval_gpu's readiness gate — the
  // latest writer must be drained, or the buffer's pending use must be
  // a read-only binding in this batch on coherent, non-device-local
  // memory with no transfer in flight — else the words may be stale.
  auto idx_host_ready = [this](const array& idx) {
    if (idx.data_shared_ptr() == nullptr || idx.dtype() != int32 ||
        idx.ndim() != 1 || idx.strides()[0] != 1) {
      return false;
    }
    auto* buf = static_cast<const VulkanBuffer*>(idx.buffer().ptr());
    if (buf == nullptr || buf->completion == 0) {
      return true;
    }
    if (buf->completion == kPendingCompletion) {
      return batch_holds(buf) && !pending_write_touches(buf->buffer) &&
          buf->coherent && !buf->device_local && !buf->transfer_in_flight;
    }
    return buf->completion <= device_.completions().drained_value();
  };
  for (const auto& patch : cap.patches) {
    for (const auto& d : patch.dims) {
      if (d.input_idx >= inputs.size()) {
        return false;
      }
      const auto& idx = inputs[d.input_idx];
      if (!idx_host_ready(idx) ||
          idx.size() <= static_cast<int64_t>(d.word_idx)) {
        return false;
      }
    }
  }
  for (const auto& leaf : cap.leaves) {
    // A stale recipe indexes past the live node or input lists, and a
    // lazy input has no buffer to rebind: the caller runs eager.
    if (leaf.node_idx >= cap.nodes.size() ||
        leaf.input_idx >= inputs.size() ||
        inputs[leaf.input_idx].data_shared_ptr() == nullptr ||
        inputs[leaf.input_idx].buffer().ptr() == nullptr) {
      return false;
    }
  }
  return true;
}

bool CommandEncoder::replay(
    const Capture& cap,
    const std::vector<array>& inputs) {
  std::lock_guard<std::recursive_mutex> op_lk(op_mutex_);
  static const bool replay_dbg = std::getenv("MLX_OMARCHY_REPLAY_DEBUG");
  if (replay_dbg) {
    std::fprintf(
        stderr,
        "[replay] nodes=%zu leaves=%zu patches=%zu pending_before=%zu\n",
        cap.nodes.size(),
        cap.leaves.size(),
        cap.patches.size(),
        pending_.size());
  }
  if (!replay_preflight(cap, inputs)) {
    if (replay_dbg) {
      std::fprintf(stderr, "[replay] aborted: preflight refused\n");
    }
    return false;
  }
  std::vector<PendingNode> nodes = cap.nodes;
  if (replay_dbg) {
    for (size_t ni = 0; ni < nodes.size(); ++ni) {
      const auto& n = nodes[ni];
      std::fprintf(
          stderr,
          "[replay] node=%zu kind=%d src=%p dst=%p size=%llu\n",
          ni, static_cast<int>(n.kind),
          static_cast<void*>(n.src), static_cast<void*>(n.dst),
          static_cast<unsigned long long>(n.size));
    }
  }
  for (const auto& leaf : cap.leaves) {
    if (leaf.sink) {
      // The binding keeps its captured buffer — pinned in cap.held — so
      // the recipe's writes never touch a live caller input.
      continue;
    }
    // replay_preflight bounded both indexes and proved the buffer exists.
    auto& node = nodes[leaf.node_idx];
    VkBuffer nb = static_cast<const VulkanBuffer*>(
                      inputs[leaf.input_idx].buffer().ptr())
                      ->buffer;
    if (replay_dbg) {
      std::fprintf(
          stderr,
          "[replay] leaf node=%u slot=%u input=%u %p->%p kind=%d kern=%d\n",
          leaf.node_idx,
          leaf.slot,
          leaf.input_idx,
          static_cast<void*>(leaf.old_buffer),
          static_cast<void*>(nb),
          static_cast<int>(node.kind),
          static_cast<int>(node.profile_kernel));
    }
    if (node.kind == PendingNode::Kind::Dispatch) {
      if (leaf.slot >= node.binding_count) {
        // Sentinel slots (kReplaySrcSlot/kReplayDstSlot) belong to
        // transfer nodes; one on a dispatch is a stale recipe — abort.
        return false;
      }
      auto& b = node.bindings[leaf.slot];
      // Re-derive the whole binding: fresh leaf arrays carry their own
      // storage offset and tracked view window.
      b = binding(inputs[leaf.input_idx]);
      const auto& captured = cap.nodes[leaf.node_idx];
      const auto to = binding_tracked_range(b);
      rebind_tracked_ranges(
          {node.rd.data(), node.nr}, captured.rd, leaf.old_range, to);
      rebind_tracked_ranges(
          {node.wr.data(), node.nw}, captured.wr, leaf.old_range, to);
    } else if (leaf.slot == kReplaySrcSlot) {
      // Rebinding swaps the VkBuffer but the captured src_offset names a
      // byte inside the caller's window: chained calls substitute a leaf
      // whose tracked window starts at a different offset (arena layout
      // is not signature-checked for the chain's substituted inputs), so
      // shift the offset by the window delta. Without it a carried
      // state copy reads the wrong bytes — and a rebound self-copy
      // misses the identity drop below and records a Vulkan-illegal
      // overlapping region.
      const auto nr = binding_tracked_range(binding(inputs[leaf.input_idx]));
      node.src = nb;
      node.src_offset =
          nr.offset + (node.src_offset - leaf.old_range.offset);
      const int64_t rd_shift = static_cast<int64_t>(nr.offset) -
          static_cast<int64_t>(leaf.old_range.offset);
      for (auto& r : node.rd) {
        if (r.buffer == leaf.old_buffer) {
          r.buffer = nb;
          if (r.offset == leaf.old_range.offset &&
              r.end == leaf.old_range.end) {
            r.offset = nr.offset;
            r.end = nr.end;
          } else {
            r.offset = static_cast<VkDeviceSize>(
                static_cast<int64_t>(r.offset) + rd_shift);
            r.end = static_cast<VkDeviceSize>(
                static_cast<int64_t>(r.end) + rd_shift);
            if (replay_dbg) {
              std::fprintf(stderr,
                  "[replay] SUBRANGE-RD node=%u off=%llx-%llx shifted by %lld\n",
                  leaf.node_idx,
                  static_cast<unsigned long long>(r.offset),
                  static_cast<unsigned long long>(r.end),
                  static_cast<long long>(rd_shift));
            }
          }
        }
      }
    } else {
      const auto nr = binding_tracked_range(binding(inputs[leaf.input_idx]));
      node.dst = nb;
      node.dst_offset =
          nr.offset + (node.dst_offset - leaf.old_range.offset);
      const int64_t wr_shift = static_cast<int64_t>(nr.offset) -
          static_cast<int64_t>(leaf.old_range.offset);
      for (auto& r : node.wr) {
        if (r.buffer == leaf.old_buffer) {
          r.buffer = nb;
          if (r.offset == leaf.old_range.offset &&
              r.end == leaf.old_range.end) {
            r.offset = nr.offset;
            r.end = nr.end;
          } else {
            r.offset = static_cast<VkDeviceSize>(
                static_cast<int64_t>(r.offset) + wr_shift);
            r.end = static_cast<VkDeviceSize>(
                static_cast<int64_t>(r.end) + wr_shift);
            if (replay_dbg) {
              std::fprintf(stderr,
                  "[replay] SUBRANGE-WR node=%u off=%llx-%llx shifted by %lld\n",
                  leaf.node_idx,
                  static_cast<unsigned long long>(r.offset),
                  static_cast<unsigned long long>(r.end),
                  static_cast<long long>(wr_shift));
            }
          }
        }
      }
    }
  }
  for (const auto& patch : cap.patches) {
    if (patch.node_idx >= nodes.size()) {
      return false;
    }
    int64_t items = static_cast<int64_t>(patch.base_items);
    bool within_window = true;
    for (const auto& d : patch.dims) {
      const int64_t start = static_cast<int64_t>(
          inputs[d.input_idx].data<int32_t>()[d.word_idx]);
      // The per-axis window the eager path validates before writing
      // (compute_dynamic_offset_host in slicing.cpp): a replayed start
      // outside [0, dim - win] is a write eager would refuse — abort so
      // the caller falls back instead of emitting it.
      if (start < 0 || d.win < 0 || d.dim < d.win || start > d.dim - d.win) {
        within_window = false;
        break;
      }
      items += start * d.stride_items;
    }
    // A negative re-derived offset cannot land in the u32 param either,
    // and the destination window must stay inside the i32 index span the
    // eager strided copy enforces (copy.cpp's out_lo/out_hi bound): a
    // replayed offset that pushes the window's span past it aborts to
    // eager instead of submitting an out-of-contract dispatch.
    if (!within_window || items < 0 ||
        items + patch.span_lo < 0 ||
        items + patch.span_hi >
            static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
      if (replay_dbg) {
        std::fprintf(
            stderr,
            "[replay] aborted: patched offset %lld outside the update window\n",
            static_cast<long long>(items));
      }
      return false;
    }
    nodes[patch.node_idx].params.output_offset =
        static_cast<uint32_t>(items / static_cast<int64_t>(patch.divisor));
    if (replay_dbg) {
      std::fprintf(
          stderr,
          "[replay] patch node=%u base=%llu items=%lld divisor=%u idx_in=%d w0=%d\n",
          patch.node_idx,
          static_cast<unsigned long long>(patch.base_items),
          static_cast<long long>(items),
          patch.divisor,
          patch.dims.empty() ? -1 : patch.dims[0].input_idx,
          patch.dims.empty() ? -1
              : inputs[patch.dims[0].input_idx].data<int32_t>()[patch.dims[0].word_idx]);
    }
  }
  if (replay_dbg) {
    // Hazard-window audit: after leaf rebinding, no rd/wr entry should
    // still name a captured leaf buffer — a residual entry means the
    // dep tracker orders that access against the caller's stale buffer
    // instead of the rebound one (a missing barrier edge).
    std::unordered_set<VkBuffer> leaf_bufs;
    for (const auto& leaf : cap.leaves) {
      leaf_bufs.insert(leaf.old_buffer);
    }
    size_t stale = 0;
    for (const auto& n : nodes) {
      for (uint32_t r = 0; r < n.nr; ++r) {
        if (leaf_bufs.count(n.rd[r].buffer)) {
          ++stale;
        }
      }
      for (uint32_t w = 0; w < n.nw; ++w) {
        if (leaf_bufs.count(n.wr[w].buffer)) {
          ++stale;
        }
      }
    }
    if (stale) {
      std::fprintf(
          stderr, "[replay] AUDIT stale leaf rd/wr entries=%zu\n", stale);
    }
    // External-state audit: buffers the recipe reads but never writes.
    // Weights are fine (stable content); anything else carries whatever
    // bytes the last writer left — replay-dependent state that breaks
    // repeatability. Rebound leaf reads are expected and skipped.
    std::unordered_set<VkBuffer> written, rebound;
    for (const auto& leaf : cap.leaves) {
      rebound.insert(leaf.old_buffer);
      auto* vb = static_cast<const VulkanBuffer*>(
          inputs[leaf.input_idx].buffer().ptr());
      if (vb) {
        rebound.insert(vb->buffer);
      }
    }
    for (const auto& n : nodes) {
      for (uint32_t w = 0; w < n.nw; ++w) {
        written.insert(n.wr[w].buffer);
      }
    }
    std::unordered_map<VkBuffer, uint32_t> ext_reads;
    std::unordered_map<VkBuffer, size_t> ext_node;
    std::unordered_map<VkBuffer, VkDeviceSize> ext_span;
    // Temporal audit: a non-leaf buffer read before its first recipe
    // write replays whatever bytes the buffer held at capture — frozen
    // leftovers where a fresh eager eval sees evolving state.
    std::unordered_map<VkBuffer, size_t> first_wr, first_rd;
    for (size_t ni = 0; ni < nodes.size(); ++ni) {
      const auto& n = nodes[ni];
      for (uint32_t r = 0; r < n.nr; ++r) {
        const VkBuffer b = n.rd[r].buffer;
        if (!written.count(b) && !rebound.count(b)) {
          ++ext_reads[b];
          if (!ext_node.count(b)) {
            ext_node[b] = ni;
            ext_span[b] = n.rd[r].end - n.rd[r].offset;
          }
        }
        if (!first_rd.count(b)) {
          first_rd[b] = ni;
        }
      }
      for (uint32_t w = 0; w < n.nw; ++w) {
        if (!first_wr.count(n.wr[w].buffer)) {
          first_wr[n.wr[w].buffer] = ni;
        }
      }
    }
    for (const auto& [b, ri] : first_rd) {
      auto wi = first_wr.find(b);
      if ((wi == first_wr.end() || ri < wi->second) &&
          !rebound.count(b)) {
        const char* tag = "?";
        if (const VulkanBuffer* vb = allocator().lookup_buffer_handle(b)) {
          tag = vb->inference_weight ? "weight" : "MUTABLE";
        }
        if (std::strcmp(tag, "MUTABLE") == 0) {
          std::fprintf(
              stderr,
              "[replay] AUDIT stale-read buf=%p first_rd=%zu first_wr=%zu\n",
              static_cast<void*>(b), ri,
              wi == first_wr.end() ? SIZE_MAX : wi->second);
        }
      }
    }
    for (const auto& [b, cnt] : ext_reads) {
      const char* tag = "?";
      VkDeviceSize bsz = 0;
      uint64_t h = 0;
      if (const VulkanBuffer* vb = allocator().lookup_buffer_handle(b)) {
        tag = vb->inference_weight ? "weight" : "MUTABLE";
        bsz = vb->size;
        // Diagnostic: hash the first read span so diverging runs can be
        // compared buffer-for-buffer — a MUTABLE buffer whose frozen
        // content differs between clean and diverging runs is the seed.
        if (std::strcmp(tag, "MUTABLE") == 0 && vb->data != nullptr) {
          h = 1469598103934665603ull;
          const auto* bytes = static_cast<const uint8_t*>(vb->data);
          const size_t ni2 = ext_node[b];
          for (uint32_t r = 0; r < nodes[ni2].nr; ++r) {
            const auto& rr = nodes[ni2].rd[r];
            if (rr.buffer != b) {
              continue;
            }
            for (VkDeviceSize p = rr.offset; p < rr.end && p < vb->size;
                 ++p) {
              h = (h ^ bytes[p]) * 1099511628211ull;
            }
          }
        }
      }
      const size_t ni = ext_node[b];
      std::fprintf(
          stderr,
          "[replay] AUDIT external-read buf=%p nodes=%u kind=%s node=%zu kern=%d span=%llu bufsize=%llu h=%016llx\n",
          static_cast<void*>(b), cnt, tag, ni,
          static_cast<int>(nodes[ni].profile_kernel),
          static_cast<unsigned long long>(ext_span[b]),
          static_cast<unsigned long long>(bsz),
          static_cast<unsigned long long>(h));
    }
  }
  // A chained call can rebind a leaf onto the held output buffer its own
  // copy node wrote: the read becomes a same-range self-copy. Identity
  // copies are no-ops, and vkCmdCopyBuffer forbids overlapping regions —
  // drop them before they reach pending_.
  nodes.erase(
      std::remove_if(
          nodes.begin(),
          nodes.end(),
          [](const PendingNode& n) {
            return n.kind == PendingNode::Kind::Copy && n.src == n.dst &&
                n.src_offset == n.dst_offset;
          }),
      nodes.end());
  // Captured descriptor sets are dead: their pool retired with the
  // capture submission. Allocate a fresh set per dispatch and write the
  // rebound bindings into it.
  auto& dt = vk::device_table();
  auto& compute = device_.compute();
  const bool push_desc = compute.push_descriptors();
  std::array<VkDescriptorBufferInfo, kComputeBindingBudget> buffer_info;
  std::array<VkWriteDescriptorSet, kComputeBindingBudget> writes;
  for (auto& node : nodes) {
    if (node.kind == PendingNode::Kind::Dispatch) {
      add_batch_work(
          node.profile_kernel,
          static_cast<uint64_t>(node.group_count_x) * node.group_count_y *
              node.group_count_z);
      for (uint32_t b = 0; b < node.binding_count; ++b) {
        if (auto* vb = omarchy::allocator().note_buffer_handle(
                node.bindings[b].buffer)) {
          batch_buffers_.insert(vb);
        }
      }
      for (uint32_t r = 0; r < node.nw; ++r) {
        pending_write_bufs_.insert(node.wr[r].buffer);
      }
      if (!push_desc) {
        node.descriptor_set = acquire_descriptor_set(compute);
        for (uint32_t b = 0; b < node.binding_count; ++b) {
          buffer_info[b] = {node.bindings[b].buffer,
                            node.bindings[b].offset,
                            node.bindings[b].range};
          writes[b] = VkWriteDescriptorSet{
              VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
              nullptr,
              node.descriptor_set,
              b,
              0,
              1,
              VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
              nullptr,
              &buffer_info[b],
              nullptr};
        }
        dt.UpdateDescriptorSets(
            device_.handle(), node.binding_count, writes.data(), 0, nullptr);
      }
    } else {
      if (auto* vb = omarchy::allocator().note_buffer_handle(node.src)) {
        batch_buffers_.insert(vb);
      }
      if (auto* vb = omarchy::allocator().note_buffer_handle(node.dst)) {
        batch_buffers_.insert(vb);
      }
      pending_write_bufs_.insert(node.dst);
    }
  }
  // Replayed nodes count toward the open batch like recorded ones, so the
  // flush budgets and the stream budget see them.
  node_count_ += static_cast<int>(nodes.size());
  pending_.insert(
      pending_.end(),
      std::make_move_iterator(nodes.begin()),
      std::make_move_iterator(nodes.end()));
  emit_pending();
  return true;
}

} // namespace mlx::core::omarchy
