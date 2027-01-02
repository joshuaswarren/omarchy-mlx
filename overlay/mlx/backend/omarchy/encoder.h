// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

#pragma once
#include <cstdlib>
#include <atomic>

#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#include "mlx/array.h"
#include "mlx/backend/omarchy/allocator.h"
#include "mlx/backend/omarchy/compute.h"
#include "mlx/backend/omarchy/dep_tracker.h"
#include "mlx/backend/omarchy/device.h"
#include "mlx/backend/omarchy/sparse_bind.h"
#include "mlx/backend/omarchy/stream_budget.h"
#include "mlx/stream.h"

namespace mlx::core::omarchy {

// Storage-buffer binding for |value|: its buffer from byte 0 (kernels
// add the array's element offset themselves) through the end of the
// allocation. When the block is past the device's maxStorageBufferRange
// but the array it was handed out for is not, through the last 16-byte unit
// the limit allows (storage_bind_size). dispatch_compute_pipeline refuses a
// range that is still past the limit. Whole words matter because
// the byte-lane kernels address whole words: a take over a 5-byte uint8
// table reads input word (in_elem >> 2) and a 3-byte output merges its
// last byte through atomicOr into word (out_elem >> 2), so a logical
// 3-byte range would have the shader touch a byte outside the bound
// range. BYTE_AT extracts only lanes below the array's element count
// and unclaimed output lanes stay at the host pre-zero fill, so the
// widened window keeps results bit-exact.
inline ComputeBinding binding(const array& value) {
  auto* buffer = static_cast<const VulkanBuffer*>(value.buffer().ptr());
  // Bind the full allocation. The range must cover every byte a dispatch
  // might write: the concatenate's second copy writes the upper half of a
  // buffer whose first-half view would declare a shorter range, and
  // conformant drivers drop writes outside the descriptor range. The
  // full-allocation range removes that class entirely. bind_size is less
  // only for a block that cannot be bound whole, and still covers every
  // byte of the array the block was handed out for.
  // The dependency tracker registers the bytes the shader can name
  // through the view, not the whole allocation: two disjoint views of
  // one buffer must not collide (the M2 stall map's ResNorm -> Word
  // edge barriered on every occurrence for ranges that are provably
  // disjoint). The window derives from shape*strides, not data_size,
  // which understates a strided footprint (the concat column slice).
  const auto [lo, hi] = view_hazard_window(
      value.offset(),
      value.ndim(),
      value.shape().data(),
      value.strides().data(),
      static_cast<int64_t>(value.itemsize()),
      buffer->size);
  // An array that reaches past bind_size takes the whole block, so it is
  // refused by name and never bound short.
  ComputeBinding b{
      buffer->buffer,
      0,
      std::max<VkDeviceSize>(
          hi > buffer->bind_size ? buffer->size : buffer->bind_size, 1),
      buffer};
  b.tracked_offset = lo;
  b.tracked_end = hi;
  return b;
}

// Vulkan consecutive binding updates apply because ComputeRuntime lays out
// identical, single-descriptor storage bindings starting at binding zero.
inline VkWriteDescriptorSet storage_buffer_write(
    std::span<const ComputeBinding> bindings,
    VkDescriptorSet set,
    std::array<VkDescriptorBufferInfo, kComputeBindingBudget>& info) {
  for (size_t i = 0; i < bindings.size(); ++i) {
    info[i] = {bindings[i].buffer, bindings[i].offset, bindings[i].range};
  }
  VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
  write.dstSet = set;
  write.descriptorCount = static_cast<uint32_t>(bindings.size());
  write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  write.pBufferInfo = info.data();
  return write;
}

// Per-stream command recorder over the device's single VkQueue. Recording
// is BATCHED: primitive evals append to an open command buffer and the
// buffer is submitted when a node/work budget is reached, a flush is
// demanded (semaphore operation, host read), or the in-flight ring is
// exhausted. Batching is order-safe because every dispatch is separated
// from its neighbors by a full dependency (MLX_OMARCHY_GATED_BARRIERS=0,
// the default: unconditional pre+post memory barriers per dispatch;
// =1: a barrier only when the node's ranges overlap work recorded since
// the last barrier, tracked per open batch), every submission waits on
// the completion-timeline value of this stream's previous submission
// (Vulkan defines no cross-submission dependency without a wait) and
// cross-submission waits use ALL_COMMANDS stage masks, so merging
// submissions weakens no dependency; it removes the per-eval host join
// between them. Temporaries and completion handlers released per
// submission still release exactly when that submission's GPU work
// finishes, via the device completion timeline.
//
// Command buffers come from a small ring so the device can execute one
// batch while the host records the next; the host blocks only when every
// ring slot is in flight (then it joins just the oldest) or when a host
// read demands it (synchronize()).
//
// Every submission signals a strictly increasing value on the device
// completion timeline; the device's CompletionDispatcher runs this
// submission's handlers and releases its temporaries and queued-semaphore
// ownership when the GPU work finishes. Cross-stream order comes from
// timeline semaphore waits and signals carried in the submissions;
// handler-only submissions (no recorded commands) still signal the
// timeline, so ordering with prior queue work is preserved.
// Caps recorded work and pinned buffers per submission. Larger batches reduce
// submit overhead but extend buffer lifetimes and watchdog exposure.
// Decode graphs (~585 nodes/token on jwm1) split into three submits per token
// at 256 (jwm1 decode profile, 2026-09-23, DecodeGap receipt); 4096 keeps a
// whole decode token on one submit. The byte budget below remains the real
// cap for large-tensor graphs, so prefill flush behavior is unchanged
// (2026-09-08 8.11 GB incident stays covered by the byte budget).
inline constexpr int kBatchNodeBudget = 4096;
// MLX_OMARCHY_BATCH_NODES=<n> overrides the node budget (default
// kBatchNodeBudget). A smaller budget submits the first nodes of a long graph
// while the host is still recording the rest, overlapping host record time
// with GPU execution; scheduling only, results are unchanged.
// MLX_OMARCHY_BATCH_FIRST=<n>: the FIRST batch of every graph evaluation is
// submitted after n nodes (default 0 = off, uses batch_node_budget()), the
// rest of the graph then rides the normal budget. The GPU starts on the head
// of a long graph while the host still records the tail (host record is
// ~45 us per dispatch on Linux and is otherwise fully exposed in synchronous
// paths), at the cost of one extra submit per graph. Scheduling only.
inline int batch_first_budget() {
  // Sampled once per graph eval via the env cache: mlx-lm's generate_step
  // sets the variable around prompt processing and clears it after the
  // first token, both eval-boundary changes.
  const char* e = env_str("MLX_OMARCHY_BATCH_FIRST");
  int n = e ? std::atoi(e) : 0;
  return n > 0 ? n : 0;
}
inline int batch_node_budget() {
  static const int v = []() {
    const char* e = omarchy::env_str("MLX_OMARCHY_BATCH_NODES");
    int n = e ? std::atoi(e) : 0;
    return n > 0 ? n : kBatchNodeBudget;
  }();
  return v;
}
// Estimated GPU time per submission, in dispatch work-groups. A queue
// submission monopolizes the GPU until it finishes: the compositor gets
// the queue only between submissions, so one long submission makes the
// desktop hitch for its whole length (issue #19: ~78 ms submissions
// stutter, 2-6 ms stay smooth, same GPU busy fraction). Dispatch
// durations are not cheaply measurable at record time, so the evaluator
// flushes the open batch once its summed work-group counts reach the
// budget. Per-group GPU cost is chip-dependent (order 0.1 ms per 1000
// groups on the M2 Max, 2 ms per 1000 groups on the 13-inch M1), so the
// default is a per-board table calibrated from device-timestamp profiles.
// A board's budget is the largest swept value that keeps its Qwen3-4B
// decode submission p50 in the 2-6 ms smooth band. For G13S, G14G and
// G17P (receipts/2026-11-13-batch-work-g13s-g14g-g16s-g17p) it must also
// keep the p99 at or under ~40 ms (half the ~78 ms stutter threshold) with
// no sampled submission reaching 78 ms, so the tail cannot hitch the
// desktop and not only the median does. Where one prefill dispatch
// already holds the 5000 tail above ~40 ms (it runs whole at any budget),
// the tail must stay at that 5000 floor instead (G16S Qwen3-8B, G15S
// Qwen3-4B). Each row's receipt, with its tail data where the receipt
// has it:
// receipts/2026-10-02-submission-cap-19 (G14C),
// receipts/2026-10-12-submission-cap-calibration (G13C),
// receipts/2026-11-21-g13g-batch-work-20000 (G13G, prior 20000 row),
// receipts/2026-11-27-g13g-batch-work-35000.md (G13G, 2B single-submit decode),
// receipts/2026-11-13-g18g-batch-work (G18G),
// receipts/2026-11-23-g621-batch-budget-submits (G18G),
// receipts/2026-11-24-m4-g16g-batch-work (G16G),
// receipts/2026-11-15-m4-pro-g16s-batch-work (G16S, 5000 floor),
// receipts/2026-11-22-m3-pro-g15s-batch-work (G15S, 5000 floor) and
// receipts/2026-11-13-g14c-batch-work (G14C 100000: GPU time per
// submission p50 3.9 ms, p99 6.3 ms, max 8.6 ms, queue interval p50
// 4.2 ms; 0 frames over 33.3 ms beside decode, not tested on a real
// compositor). Board codes key the rows like the direct-matmul routes
// above (matmul_direct_select.h): G13C M1 Max, G13G 13-inch M1, G13S M1
// Pro, G14C M2 Max, G14G M2, G15G M3, G15S M3 Pro, G16C M4 Max, G16G M4, G16S M4 Pro, G17P A18 Pro,
// G18G M6. A single dispatch whose group count alone exceeds the budget
// still runs whole: splitting happens between dispatches. Copies
// and fills are not counted; the node and byte budgets keep those
// batches bounded. MLX_OMARCHY_BATCH_WORK=<groups> overrides the table;
// =0 turns the work cap off (node and byte budgets still apply).
// Scheduling only: every submission already waits on this stream's
// previous completion and cross-submission waits use ALL_COMMANDS stage
// masks (batching note above), so splitting at any dispatch boundary
// preserves every dependency and results stay bit-identical.
struct BatchWorkCalibration {
  // CapabilityReport device-name substring, e.g. "Apple M1 Max (G13C)".
  std::string_view board;
  // Calibrated work-groups per submission (decode / general). A row is
  // added only once the board has been swept, so every row below is
  // measured; an unlisted board falls through to kBatchWorkFallback
  // (calibrated_batch_work() returns 0 for it).
  uint64_t budget;
  // Optional tighter work-group budget applied once an open batch records
  // a multi-token prefill / tiled-matrix kernel (is_prefill_work_kernel_name),
  // and used by dispatch_qmm_tile() for QMM prefill slicing. 0 reuses budget.
  uint64_t prefill_budget = 0;
  // Optional wider work-group budget applied once a batch records a
  // 1-token MoE gather-QMM kernel (is_moe_gather_decode_kernel_name);
  // the gather flag outranks a stray prefill-named kernel in the same
  // batch because a 1-token gather is decode work by definition — MoE
  // models dispatch QmmPrefillCoopmat* tiles inside decode
  // (receipts/2026-12-11-w7x-g15s-batch-work-row.md). MoE decode emits
  // many small per-expert work-groups (~100 ns/WG on G16S vs ~390 ns/WG
  // for dense GEMV), so a dense decode budget over-splits each token
  // into short submissions with idle inter-submit bubbles. 0 reuses
  // budget.
  uint64_t moe_decode_budget = 0;
  // Optional budget applied once a batch records an affine-4-bit
  // GatherQmmQ4* MoE gather kernel (is_moe_gather_q4_decode_kernel_name).
  // Q4 gather work-groups are far denser than the nvfp4 gathers
  // moe_decode_budget was calibrated on (Inkling-2-Mini), so one shared
  // point over- or under-splits a family on the same board. 0 reuses
  // moe_decode_budget.
  uint64_t moe_q4_decode_budget = 0;
};
inline constexpr BatchWorkCalibration kBatchWorkCalibration[] = {
    {"G13S", 10000},  // M1 Pro (16-inch, 16 GB, 16 GPU cores), Borealis Mesa be147e3625: Qwen3-4B submission p50 2.50 ms, p99 36.2 ms, max 43.2 ms; 20000 raised the p99 to 72.3 ms (max 86.0, at the #19 stutter); decode +17.4% 2B and +20.6% 4B against 5000, tokens identical (receipts/2026-11-13-batch-work-g13s-g14g-g16s-g17p, /tail)
    {"G13D", 80000},  // M1 Ultra (64 GPU cores): matches G13C; 80000 beat 160000 (+5.3% to +8.2%) and 200000 on Qwen4-35B-A3B decode (receipts/2026-12-05-m1-ultra-g13d.md)
    {"G13C", 80000, 15000, 40000, 20000},  // M1 Max (32 GPU cores): 40000 split every Qwen3-4B decode token mid-eval at layer 29 (~60k WG, 2 submits/tok); 80000 keeps the whole decode step in one submit (decode p50 10.61 ms, all-submissions including ctx=2048 prefill p99 32.05 ms / max 32.09 ms <= 33.3 ms; 200000 reached 63.72 ms prefill tail), +1.57% isolated / +2.30% with chunked vocab tail, greedy ids bit-identical to macOS (receipts/2026-11-26-g13c-batch-work-80000.md). prefill_budget=15000 (same submit-granularity mechanism as the G14C row): Qwen3-4B-4bit prefill512 +3.7% (median 684.2 vs 663.5 tok/s, 3 rounds interleaved) and prefill2048 +1.9% (609.5 vs 598.4) against the 80000 row, greedy text_sha identical in every arm; 25000/35000/50000/100000/150000 all measured slower than 15000 at 512 (receipts/2026-12-05-w9D-g13c-prefill-budget-15000.md). moe_decode_budget=40000: the optimum tracks the per-token submission cost — 60000 won at ~29 ms/~1300-dispatch tokens (receipts/2026-12-05-g13c-moe-decode-budget-60000), 160000 at ~21 ms/~1110 dispatches (receipts/2026-12-09-g13c-moe-decode-budget-160000), and the post-4afd474 head-norm decode is leaner still so the knee moved down a third time: matched-wheel ABBA on Inkling-2-Mini-4bit (nvfp4 gather-MoE) decode 53.09 vs 49.78 tok/s median (+6.6%), greedy ids_sha identical on all 18 windows; env-proxy dose 40000~60000 leads, 20000/30000 below and 80000-200000 slower. Qwen1.5-MoE-A2.7B-Chat-4bit control on the same wheels -0.9% (94.66 vs 95.55 tok/s med, ids identical) — the shared field trades a small affine-Q4 regression for the nvfp4 gain (receipts/2026-12-12-w7x-g13c-moe-decode-budget-40000.md). One submission stays near one decode token, under the 33.3 ms cap. moe_q4_decode_budget=20000: Qwen4-35B-A3B-oQ4e decode (affine Q4 GatherQmmQ4* family) matched-wheel quiescent A/B 22.63 vs 21.12 tok/s median (+7.1%, 12x 40-tok arms under the host GPU lock, zero arm overlap, greedy text_sha identical) against moe_decode=60000 on the same G13C row; env sweep peaked at 20000 over 40000/60000/80000/120000 and uncapped OOMed (receipts/2026-12-06-g13c-moe-q4-decode-budget-20000/RECEIPT.md) 24-core 14-inch part (m1max14): uniform doses 5000/40000/160000 are all below this row on Qwen3.8-2B (decode -0.3% to -11.1%, prefill -7.5% to -12.9%), while Qwen1.5-MoE-A2.7B-4bit decode peaks near a uniform 60000 (+6.8% decode, +5.8% prefill against this row, ids identical on every leg) - model-dependent against the 20000 calibration model and tails unmeasured, so the row is unchanged (receipts/2026-12-12-wFY-g13c-24core-batch-work-recur32.md).
    {"G13G", 35000, 20000, 0, 60000},  // 13-inch M1 (8 GPU cores): 20000 split every Qwen3.8-2B decode token across 2 submits (125 dispatches); 35000 keeps 2B@512 and 2B@2048 decode in 1 submit/tok (2B@512 +1.30% / 5/5 wins, decode p50 18.81 ms / p99 21.32 ms; Qwen3-4B decode 3 submits/tok, p99 21.53 ms at ctx=512 and 21.57 ms at ctx=2048, both <= 33 ms) while prefill_budget=20000 holds 4B prefill at baseline (4B@512 all p99 45.60 vs 45.34 ms; 4B@2048 all p99 83.31 vs 83.04 ms, avoiding the 128.36 ms uncapped-prefill tail), greedy ids bit-identical to macOS (receipts/2026-11-27-g13g-batch-work-35000.md). moe_q4_decode_budget=60000: no affine-Q4 MoE fits this board's single 3.65 GiB DEVICE_LOCAL heap (Qwen1.5-MoE-4bit ~7.4 GB cannot load), so the calibration rests on a synthetic gather_qmm chain (24 layers x 3 gathers, E=60 top-8, D=2048 I=1408 — Qwen1.5-MoE dims): env-proxied dose sweep 60000 med 42.05 vs inherited-35000 base 44.62 ms/step (-5.8%), dedicated 8-pair ABBA 42.045 vs 44.621 (min-B 42.1 < max-A 44.5, zero overlap); 20000 +6.6%, 80000 -2.0%, 120000 -2.4% (receipts/2026-12-12-w94-g13g-moe-q4-decode-budget.md). moe_decode_budget unmeasured: Inkling-2-Mini (17.3 GB) cannot fit an 8 GB part.
    {"G14C", 200000, 50000, 80000},  // M2 Max: the 100000 row split every Qwen3.8-9B decode token mid-eval at ~181 of ~357 dispatches (1.969 submissions per token); 200000 keeps the whole step in one submit (0.984), greedy ids identical (receipts/2026-11-24-g14c-batch-work-200000). Earlier row: +0.5% (Qwen3-4B), +0.9% (Qwen3.8-2B), +1.4% (Qwen3.8-9B) decode against 40000, 0 frames over 33.3 ms beside decode (receipts/2026-11-13-g14c-batch-work). prefill_budget=50000 (env-proxied 3-round sweep, Qwen3.8-2B-4bit): prefill512 594.7 -> 663.0 tok/s median (+11.4%), prefill2048 1081 -> 1257 tok/s (+16.3%), ids_sha identical; 25000 was slower and 100000 fell to +9% — smaller submits pipeline host emit against GPU exec (receipts/2026-12-05-w7x-g14c-prefill-budget-50000.md). moe_decode_budget=80000: env-proxied dose sweep + interleaved replication on Inkling-2-Mini-4bit (nvfp4 gather-MoE) decode 17.19/17.34/17.25 tok/s vs 16.09/16.57/16.56 at the inherited 200000 (+4.2% med, min-B > max-A), greedy ids_sha identical on every leg; the plateau runs 40000-100000 and falls off at 120000/160000. moe_q4_decode_budget left 0 (inherits 80000): Qwen1.5-MoE-A2.7B-Chat-4bit doses 20000-120000 all within ±1.7% of base (38.62 t/s at 80000, ids identical) — the affine-Q4 gather family is budget-insensitive on this board (receipts/2026-12-12-w82-g14c-moe-decode-budget-80000.md)

    {"G14G", 8000, 30000},  // M2 (13-inch, 8 GB, 8 GPU cores), Borealis Mesa be147e3625: Qwen3-4B submission p50 3.64 ms, p99 37.9 ms, max 47.8 ms; 10000 raised the p99 to 48.3 ms (max 56.3); decode +2.7% 2B and +2.7% 4B against 5000, tokens identical (same receipt, /tail). prefill_budget=30000: env-proxied 4-pair interleaved ABBA on Qwen3.8-2B-4bit (Borealis Mesa a47a8a6766, wheel +5caa93e7ca) — pf512 +4.1% (625 vs 601 pp_tps med, min-B > max-A) and pf2048 +4.2% (601.5 vs 577), greedy ids_sha identical on every leg; dose ladder 15000 +2.8% / 30000 +4.1% / 60000 +3.4% / 120000 +0.6% / 200000 -4.3% — knee at 30000. The uniform env proxy also put decode at 30000 (gen +1.6-2.1%) but the 8000 row holds the issue-19 stutter p99 cap, so decode stays 8000 (receipts/2026-12-12-w95-g14g-capability-sweep/RECEIPT.md)
    {"G15G", 8000},  // M3 (13-inch Air, 16 GB, 10 GPU cores), Borealis Mesa a47a8a6766: release-build submission GPU time (DRM scheduler, patched unset=8000) Qwen3-4B-Instruct-2507-4bit decode p50 29.122 ms / p99 29.899 ms / max 29.987 ms, all submissions p99 34.922 ms / max 37.364 ms (base @8000: 36.200 / 37.066 ms; <= 40 ms; 10000 raised all p99 to 51.732 ms), decode +1.55% (8 -> 5 submits/tok); Llama-3.2-3B-Instruct-4bit decode +2.12% (16 -> 12 submits/tok, dec p50 9.062 ms, all p99 28.328 ms / max 28.565 ms; 10000 raised all p99 to 42.118 ms); Qwen2.5-3B-Instruct-4bit decode +3.31% (20 -> 14 submits/tok, all p99 27.039 ms / max 27.524 ms); greedy ids identical on all three models (receipts/2026-12-09-g15g-batch-work)
    {"G15S", 15000, 0, 0, 30000},  // M3 Pro (14-inch, 18 GB, 14 GPU cores), Borealis Mesa a196911147: decode +6.6% (Qwen3.8-2B, 12 -> 4 submissions per token; score_bench +6.5%) and +5.3% (Qwen3-4B-2507, 20 -> 8 submissions per token; score_bench +6.2%) against 5000, greedy ids identical; release-build submission GPU time (DRM scheduler) Qwen3-4B decode p50 3.98 ms / p99 4.31 ms / max 4.62 ms, all submissions p99 45.17 ms / max 45.52 ms (5000 floor: 44.80 / 44.89 ms), Qwen3.8-2B all p99 38.42 ms / max 38.51 ms (under 40 ms); 20000 raised 4B all-submissions p99 to 65.14 ms (2B to 43.85 ms) and 30000 reached 80.08 ms with 7.40 ms decode p50 (receipts/2026-11-22-m3-pro-g15s-batch-work). 18-GPU-core bin (deviceID 0x6030, Borealis Mesa a47a8a6766): dense budget stays 15000 — the device-name row cannot split M3 Pro bins, the 14-core receipt measured 15000 > 5000 by +6.6%/+5.3%, and the 18-core box measured 5000 > 15000 by only +3.4% (dedicated 5-pair ABBA 87.9 vs 84.99 tok/s, ids identical) so 15000 is the min-regret shared value; prefill doses 8000/25000/40000/80000 all measured <= 15000 so the field inherits budget (receipts/2026-12-11-w7x-g15s-batch-work-row.md). moe_q4_decode_budget=30000: Qwen1.5-MoE-A2.7B-Chat-4bit (affine Q4 GatherQmmQ4* family) env-proxied dose sweep decode medians vs the 15000 baseline: 20000 +1.7%, 30000 +6.9% (peak), 40000 +4.7%, 60000 +3.2%, 80000 -2.4%, 5000 -6.7% (dense-dose inheritance would regress MoE decode — the split field exists for this), greedy ids_sha identical in every arm. The field only reaches this model after the flag-priority fix in batch_work_budget: its decode emits QmmPrefillCoopmat* kernels (shared-expert/router tiles), which set the prefill latch and pinned every decode batch to prefill_budget — gather flags now outrank that stray prefill flag (receipts/2026-12-11-w7x-g15s-batch-work-row.md). moe_decode_budget unmeasured: Inkling-2-Mini-4bit (19 GB) cannot load on this 18 GB part (VK_ERROR_OUT_OF_DEVICE_MEMORY at ~8.8 GB active), so nvfp4 gathers inherit budget.
    {"G16C", 5000, 0, 80000, 40000},  // M4 Max (MacBook Pro 16-inch, 32 GPU cores, G16C B1), Borealis Mesa a47a8a6766, build 7ca6e47: dense decode is fastest at the 5000 fallback (15000 -6.3%/-0.5% to -9.4%/-3.9% on Qwen3.8-2B/Qwen3-4B-2507 vs 2500 +2.3%, so the fallback already sits on the optimum) and no prefill_budget dose reached +3% (15000 gave +2.6% 2B, -0.2% 4B), so both dense fields stay at 5000. moe_decode_budget=80000: matched-wheel interleaved ABBA on Inkling-2-Mini-4bit (nvfp4 gather-MoE) gives decode +30.2% (65.20 vs 50.06 tok/s med, min-B > max-A, greedy ids_sha identical); env-proxy dose plateaus at 40000-80000 (+28.7%..+29.8%), 160000 +21.6% and 200000 +19.9% leave the plateau. moe_q4_decode_budget=40000: matched-wheel ABBA on Qwen1.5-MoE-A2.7B-Chat-4bit (affine Q4 GatherQmmQ4*) gives +9.2% (142.23 vs 130.30 tok/s med, ids identical); env-proxy dose 30000 +7.1%, 60000 +6.7%, 80000 +3.3%. Dense decode control on the same wheels: +0.06% (receipts/2026-12-11-w82-g16c-batch-work-row.md)
    {"G16G", 60000, 15000, 0, 40000},  // M4 (MacBook Pro 14-inch, Mac16,1, and MacBook Air 13-inch j713/t8132: the row re-verified on the Air — moe_q4 40000 confirmed against env-proxied dose arms {20k,60k,80k,160k} (MLX_OMARCHY_BATCH_WORK flat-override doses every batch class, encoder.h batch_work_budget) inside ±1.1%, receipts/2026-12-12-w82-g16g-m4air-plateau-sweep.md), system Mesa, v0.7.49: decode +35.1% (Qwen3.5 2B text, 4-bit g64, 34 -> 4 submissions per token, 36.33 -> 49.07 tok/s median of 5) against 5000, greedy ids identical (digest 90280d19); time per token is linear in the submit count (19.52 ms + 0.238 ms per submit, 7 budgets 5000-1000000, residuals under 0.7%), so the row is set by the smooth band, not a knee: about 4.9 ms GPU per decode submission; release-build submission GPU time (DRM scheduler, all submissions incl. prefill) p50 6.14 ms / p99 11.86 ms / max 18.44 ms; 120000 leaves the band (about 9.8 ms) and 1000000 doubles prefill to 0.70 s (receipts/2026-11-24-m4-g16g-batch-work). prefill_budget=15000: matched-wheel interleaved ABBA (fresh process per leg) gives Qwen3.8-2B-4bit prefill ~1035tok +11.2% (671.4 vs 603.9 tok/s med) and Qwen3-4B-4bit +8.8% (288.6 vs 265.3), greedy ids_sha identical on every leg, submissions 328 -> 860 for the same eval (smaller, pipelined); env sweep dose 30000 +4.2/+4.4%, 15000 +10.0/+6.4%, 8000 +9.9% (plateau) (receipts/2026-12-11-w82-g16g-prefill-budget-15000.md). moe_q4_decode_budget=40000: the G16C dose transfers — matched-wheel env-proxied 4-pair ABBA on Qwen1.5-MoE-A2.7B-Chat-4bit (affine Q4 GatherQmmQ4*) gives decode +2.7% (69.85 vs 68.01 tok/s med) against the inherited 60000, greedy ids_sha identical on all 8 legs; the G16C dense dose 5000 does NOT transfer (60000 stays +1.2% on Qwen3.8-2B, 8/8 ids identical); the nvfp4 moe_decode field is unmeasured — Inkling-2-Mini-4bit (17.3 GB weights) exceeds this board's 16 GB unified memory (receipts/2026-12-11-w7z-g16g-moe-q4-decode-budget-40000.md)
    {"G16S", 15000, 0, 60000, 30000},  // M4 Pro, Borealis Mesa 05ddb00f5c, 2x4 decode Qmm geometry: decode +13.1% (Qwen3-4B), +7.7% (Qwen3-8B), +17.7% (granite-4.0-1b) against 5000, greedy ids identical; release-build submission GPU time (DRM scheduler) Qwen3-4B p50 2.5 ms decode, p99 27.8 ms and max 28.5 ms over all submissions (5000: 27.2 / 28.0), Qwen3-8B max 54.7 ms (5000: 54.2); 30000 reached 94.6 ms (receipts/2026-11-15-m4-pro-g16s-batch-work). MoE decode (Qwen3.6-35B-A3B-4bit): 60000 cuts inter-submit bubbles (GPU busy 91.8% -> 96.6%, steady-state submit GPU p50 4.59 ms / p99 6.74 ms / max 6.74 ms) for +3.0%..+3.4% decode while leaving dense decode and prefill at 15000. moe_q4_decode_budget=30000: Qwen1.5-MoE-A2.7B-Chat-4bit (affine Q4 GatherQmmQ4* family) env-proxied ABBA dose sweep on G16S B1 (Mesa 26.3.0-devel 78d870ebcc) decode medians vs the inherited 60000: 20000 +1.7%, 30000 +2.5%/+3.0% across two interleaved rounds (121.2 vs 117.6 tok/s combined n=12/arm, min-dose > max-base), 40000 +1.7%, 80000 -4.2%, greedy ids_sha identical on every leg; prefill_budget stays 0 — doses 8000/25000/40000/80000 all <= +0.8% on Qwen3-4B prefill (80000 regresses -3.8%), matching the G15S/G16C dense-prefill shape; the 60000 nvfp4 row re-verified on Inkling-2-Mini-4bit (loads inside the 18.4 GiB heap budget): 40000 -0.8%, 80000 -6.4% decode (receipts/2026-12-12-w94-g16s-batch-work-row.md).
    {"G17C", 100000, 60000, 60000, 30000},  // M5 Max, Borealis Mesa: calibrated on M5 — no knee above 40000 (all budgets 40000-uncapped within ~1% on Inkling-2-Mini decode), 5000 harmful at -14% (over-splits every token); 100000 sits safely mid-band (receipts/2026-12-08-nvfp4-gather-w2-variants-m5-calibration.md). moe_decode_budget=60000: Inkling-2-Mini-4bit decode (nvfp4 gather-MoE) env-proxied sweep measured 85.25/85.27/85.01 tok/s vs 83.58/82.26/82.54 at 100000 (+2.8% median), greedy ids_sha identical in every leg; 40000 lands on the same plateau (85.08), 80000 falls back to 83.5, 20000 to 84.0 — same one-more-split shape as G13C's 60000 row (receipts/2026-12-11-g17c-moe-decode-budget-60000). moe_q4_decode_budget=30000: Qwen4-35B-A3B-4bit (affine Q4 GatherQmmQ4* family) post-fusion R2S8 dose sweep on G17C B1: 30000=75.73 tok/s sync / 121.50 pipelined vs 60000=71.48 / 122.31 — a Pareto knee trading ~4.25 tok/s (+5.9%) sync for ~0.81 tok/s (-0.66%) pipelined (matching G15S/G16S/G17S 30000); pipelined climbs 20k→60k while sync falls past 30k; greedy ids_sha identical; matched 8-leg ABBA +10.38% sync / +9.49% pipelined vs inherited 60000 on the shipped wheels, 0-ULP (receipts/2026-12-19-g17c-qwen4-moe-router-epi-fusion.md). prefill_budget=60000 (was 15000; receipts/2026-12-17-g17c-prefill-budget-60000.md: Inkling-2-Mini 2048-token prefill A B B A x2 at step 1024 865.30 -> 940.27 tok/s (1.087x, 30000 1.062x, 100000 1.107x), step 512 703.90 -> 770.48 (1.095x), ids identical, largest command buffer 12.7 ms; Qwen3-4B-4bit +0.5 to +1.9 percent) - the earlier 15000 calibration: smaller prefill submits pipeline host emit against GPU exec — Qwen3-4B-4bit prefill512 +15.0% (paired interleaved ABBA 699.5 vs 608.2 tok/s, min-A > max-B, ids bit-identical) and prefill2048 +6.3% (431.3 vs 405.7); 5000 equal at 512, 50000/200000 worse; decode untouched (prefill flag only on prefill-kernel batches). Inkling-2-Mini carries only decode-shared kernels on 34/61 of its prefill submissions, so the per-batch flag alone produced a pathological 15000/100000 mixed cadence (172.6 vs 202.9, -15%); the per-eval latch in eval.cpp/compiled.cpp restores a uniform cadence from the first flagged submission and lands Inkling-2-Mini prefill512 at 207.6 vs 203.1 median (+2.2%, 6/7 interleaved pairs, ids bit-identical) while keeping the Qwen3-4B win (receipts/2026-12-10-w80-g17c-prefill-budget-15000.md)
    {"G17P", 5000},  // A18 Pro (MacBook Neo, 8 GB, 5 GPU cores), Borealis Mesa c208afc352: equals the fallback. Qwen3-4B submission p50 4.35 ms, p99 24.8 ms, max 47.2 ms; 8000 would raise the p99 to 48.9 ms (same receipt)
    {"G17S", 5000, 0, 0, 30000},  // M5 Pro (14-inch, T6050, kernel 7.3.0-17.v272-28-ARCH, Borealis Mesa 78d870ebcc): dense/prefill budgets equal the fallback — measured flat, so G17C's {100000, 60000, 60000} (prefill was 15000 when this row was measured) must not be transplanted. Release wheel v0.7.56 (+9a89fad90) env-proxied sweep on m5pro14, greedy ids_sha 9c173beab671aa2b identical at every arm: Qwen3-4B-Instruct-2507-4bit decode 92.48/92.54/88.65/89.75 tok/s at 5000/15000/40000/100000 (16 -> 2.4 submissions per token, zero delta), prefill512 601.86/618.13/600.81/595.42; MLX_OMARCHY_DEFER_COMMIT on/off 93.57 vs 93.32 tok/s; synthetic gather-MoE decode (mx.gather_qmm, ~610 dispatches per token, 61x10 layers, E=64 top-8) affine Q4 337.08/339.06/338.35/339.13/339.42 ms at 5000/20000/40000/60000/100000 and nvfp4 327.63/329.10/330.86 at 5000/40000/100000 — every budget within noise, 5000 fastest. The board's submit cost is small enough that over-splitting does not register (contrast B60 +48%, G17C -14% at 5000); the 5000 row also keeps the smallest submissions for the issue-19 stutter cap (receipts/2026-12-11-w80-g17s-batch-work-5000.md). moe_q4_decode_budget=30000: real Qwen1.5-MoE-A2.7B-Chat-4bit (affine Q4 GatherQmmQ4* family — unlike w80's flat synthetic mx.gather_qmm census) env-proxied dose sweep decode medians vs the 5000 fallback: 20000 +1.1%, 30000 +2.1% (peak), 40000 +1.0%, 60000 -0.3%, 80000 -5.5%; dedicated 5-pair warm interleaved ABBA confirms the peak: B med 141.88 vs A 139.17 tok/s (+1.9%), min-B 141.64 > max-A 139.59 on all 10 legs, greedy ids_sha identical everywhere — small but real because the board's submit cost is low, matching the board-wide flat-dose character (receipts/2026-12-12-w7x-g17s-moe-q4-decode-budget.md). nvfp4 moe_decode_budget stays unmeasured: Inkling-2-Mini-4bit (17.3 GB weights) does not fit this board's 21 GB unified memory beside the runtime heap.
    {"G18G", UINT64_MAX},  // M6, uncapped: one submit per decode token. On the 4096e module the 40000 row mid-token submit boundary cost ~10% of 2B decode (6.49 -> 7.21 tok/s at one submit, ids identical; receipts/2026-11-23-g621-batch-budget-submits). The board runs headless, so the #19 stutter cap does not bind; node and byte budgets still bound large graphs.
    {"RTX 5060 Ti", 30000, 3000, 80000, 20000},  // NVIDIA RTX 5060 Ti 16 GB (ADTLINK UT4G eGPU over Thunderbolt), driver 620.73.04, opt-in VRAM activations, no display attached: budget=30000 (was 15000, 20000 before that): interleaved ABBA of the shipped 15000 row against MLX_OMARCHY_BATCH_WORK=30000 on one wheel, one discarded warm leg then 6 pairs per cell, decode tok/s median: Qwen3-4B +5.2% ctx512 / +4.6% ctx2048, Qwen3.8-9B +8.5% / +6.5%, Qwen3.5-2B +7.0% / +15.7%, Qwen3.5-0.8B +12.6% / +1.8% (4 of 6 pairs up, not separated from noise), and the full float32 logprob vector is identical at all 128 steps in every cell. The dose curve is not monotonic and has a cliff where one token's work-groups fit one submission: 35000 gains +8.7% on the 4B and loses 11% on the 0.8B, 40000 loses 8.8% on the 2B and 11% on the 0.8B, 20000 loses 6.6% on the 2B, so 30000 is the one dose positive on every model measured; models smaller than 0.8B are unmeasured and may fall into the single-submit regime (receipts/2026-12-18-rtx5060ti-batch-work-30000). Earlier calibration, dense decode 20000 — row-built-in 4-pair ABBA on the row wheel (no env vs MLX_OMARCHY_BATCH_WORK=40000) ~198.1 vs ~144.2 tok/s median (+37.4%); the underlying env-dose sweep estimates (MLX_OMARCHY_BATCH_WORK overrides all fields at once, not the shipped row) peaked at 20000 (med ~166 vs 40000 ~120 / 80000 ~126 / 10000 ~158 / 5000 ~156 tok/s under ambient load) — the decode step is ~44% host-bound over Thunderbolt, so mid-size submits pipeline host emit against GPU exec. prefill_budget=3000 (was 10000): release wheels that differ only in this row, interleaved, 5 rounds per cell, prefill_tps median against the previous row: Qwen3-4B +7.1% ctx512 / +1.8% ctx2048, Qwen3.8-9B +9.5% / +8.6%, Qwen3.5-2B +25.0% / +28.7%, Qwen3.5-0.8B +32.1% / +22.3%, and the full float32 logprob vector is identical at every step in every cell. Steady-state decode is unchanged; a fixed cost of about 15 ms at the start of decode shows as -1% to -6% tok/s over 64 to 256 tokens on Qwen3.5-2B (cause not identified). Env sweeps put the plateau at 1500 to 3000 on the small models and 5000 to 7500 on the 9B; models under 0.8B are unmeasured (receipts/2026-12-18-rtx5060ti-prefill-budget-3000). Earlier row, prefill 10000: built-in ABBA ~560.6 vs ~351.4 prefill_tps (+59.5%); env-dose sweep estimate peaked at 10000 (med ~578 vs 40000 ~355 / 20000 ~399 / 80000 ~366). moe_decode_budget=80000: Inkling-2-Mini-4bit (nvfp4 gather-MoE, ~1110 dispatches per token) dose sweep medians 80000 ~0.775 > 120000 ~0.7505 > 40000 ~0.734 > 20000 ~0.7205 (+6% over the old row). moe_q4_decode_budget=20000: row-built-in ABBA on Qwen1.5-MoE-A2.7B-Chat-4bit ~134.4 vs ~107.3 tok/s median (+25.2%). Greedy ids_sha256_16 identical on every leg on every model (the 2026-12-12 batch-work-20000 receipt for this card). The 15000 follow-up (neither value was swept above 20000 on a 4B or 9B model): 6-pair interleaved env-ABBA (MLX_OMARCHY_BATCH_WORK=15000 vs 20000, same +diag.rnpair4 wheel) resolved the 10000-20000 plateau — clean-pair medians ~209.4 vs ~205.4 tok/s (+~2%), every pair separated, ids identical on all 24 legs. Earlier 40000 row: receipts/2026-11-21-rtx-5060ti-batch-work
    {"B60", 120000},  // Intel Arc Pro B60 24 GB (BMG G21), xe on kernel 7.3.0-2-20261110.1-lab-ARCH, headless compute card: at the 5000 fallback an Inkling-2-Mini decode token split across ~58 submissions (dispatch census); 120000 folds the step into ~2 submits, +48% decode in the interleaved ABBA (8.8 -> 13.05 tok/s median, uncapped =0 won on paper but a rep hit VK_ERROR_DEVICE_LOST), greedy token ids identical to the 5000 arm on every rep (receipts/2026-12-06-b60-batch-work).
    {"GFX1201", 40000, 10000},  // AMD Radeon RX 9070 (RDNA4, 56 CU), RADV on aarch64 host, PCIe Gen5x16: at the 5000 fallback a Qwen3.8-2B-4bit decode token split across ~35 submissions (dispatch census), 40000 folds it to ~7; same-wheel interleaved ABBA leg medians under drifting ambient load: a5000 71.4-88.1 vs b40000 68.3-79.8 tok/s (adjacent pairs -4.3/+3.4/+6.6/+3.7%); row-built-in arm 70.1-101.5 (crow-1/crow-2 ~101 in the lightest window vs no 5000 arm over 88.1; crow-bw5000 lands in the a5000 band at the same budget); quiet-window env sweep 40000->92.5, >=120000 regresses to ~75-88 as long submits leave the slow radv emit path unpipelined; gpu_busy ~0-25% during decode, sclk boosts to 3.1 GHz when active, no throttle), greedy token ids identical across same-wheel arms (receipts/2026-12-10-rx9070-batch-work).
};
inline constexpr uint64_t kBatchWorkBudget = 40000;

// The budget for a board with no calibrated row: the shortest submissions
// measured to stay in the 2-6 ms band. It is a constant, not the minimum of
// the table, so recalibrating one board cannot change the default of boards
// nobody has measured.
inline constexpr uint64_t kBatchWorkFallback = 5000;

// Pure table lookup for the runtime doctest: the calibrated budget for a
// device name; 0 when no row's board substring matches (an unlisted board).
inline const BatchWorkCalibration* calibrated_batch_work_row(
    std::string_view device_name) {
  const BatchWorkCalibration* best = nullptr;
  for (const auto& row : kBatchWorkCalibration) {
    if (device_name.find(row.board) == std::string_view::npos) {
      continue;
    }
    if (!best || row.board.size() > best->board.size()) {
      best = &row;
    }
  }
  return best;
}

inline uint64_t calibrated_batch_work(std::string_view device_name) {
  const BatchWorkCalibration* best = calibrated_batch_work_row(device_name);
  return best ? best->budget : 0;
}

inline uint64_t calibrated_prefill_batch_work(std::string_view device_name) {
  const BatchWorkCalibration* best = calibrated_batch_work_row(device_name);
  if (!best) {
    return 0;
  }
  return best->prefill_budget > 0 ? best->prefill_budget : best->budget;
}

inline uint64_t calibrated_moe_decode_batch_work(std::string_view device_name) {
  const BatchWorkCalibration* best = calibrated_batch_work_row(device_name);
  if (!best) {
    return 0;
  }
  return best->moe_decode_budget > 0 ? best->moe_decode_budget : best->budget;
}

inline uint64_t calibrated_moe_q4_decode_batch_work(
    std::string_view device_name) {
  const BatchWorkCalibration* best = calibrated_batch_work_row(device_name);
  if (!best) {
    return 0;
  }
  if (best->moe_q4_decode_budget > 0) {
    return best->moe_q4_decode_budget;
  }
  return best->moe_decode_budget > 0 ? best->moe_decode_budget : best->budget;
}

// The three un-tiled Matmul kernels are the small-shape fallback (ragged,
// unaligned or 16..31-row shapes) and also run inside 1-token decode: MLA
// attention in DeepSeek-V2 decode dispatches 54 MatmulF16 per token, so
// counting them as prefill work put every decode submission under
// prefill_budget (receipts/2026-12-18-scalar-matmul-not-prefill-work). Tiled
// and direct Matmul kernels (Coopmat, Direct, Rb, Xe16) stay prefill work.
inline constexpr bool is_scalar_matmul_fallback_kernel_name(
    std::string_view name) {
  return name == "MatmulF32" || name == "MatmulF16" || name == "MatmulBF16";
}

// True when a ComputeKernel name belongs to a multi-token prefill or tiled
// matrix-multiply family (never 1-token decode GEMV/SDPA/GDN kernels). Used
// with BatchWorkCalibration::prefill_budget so a board can keep single-submit
// decode without enlarging prefill submissions. Including GatherQmmTile* also
// routes tiled MoE prefill batches to prefill_budget on boards where
// prefill_budget differs from budget (e.g. G13G: 35000 -> 20000, intended
// narrowing in the direction prefill_budget exists to enforce; unmeasured on
// G13G, measured on G16S where prefill_budget == budget == 15000).
inline constexpr bool is_prefill_work_kernel_name(std::string_view name) {
  return name.starts_with("QmmPrefill") ||
      name.starts_with("GatherQmmTile") ||
      name.starts_with("SdpaCausalFlash") ||
      name.starts_with("GatedDeltaPrefill") ||
      name == "QmmF32" || name == "QmmF16" || name == "QmmBF16" ||
      (name.starts_with("Matmul") && !name.starts_with("MatmulVec") &&
       !is_scalar_matmul_fallback_kernel_name(name));
}

// True when a ComputeKernel name belongs to a 1-token MoE gather-QMM decode
// family (never tiled prefill GatherQmmTile* kernels). Used with
// BatchWorkCalibration::moe_decode_budget on non-prefill batches.
inline constexpr bool is_moe_gather_decode_kernel_name(std::string_view name) {
  return name.starts_with("GatherQmm") && !name.starts_with("GatherQmmTile");
}

// True when a ComputeKernel name belongs to the affine-4-bit GatherQmmQ4*
// MoE gather decode family; nvfp4 gathers (GatherQmm*Fp*) stay under
// moe_decode_budget.
inline constexpr bool is_moe_gather_q4_decode_kernel_name(
    std::string_view name) {
  return name.starts_with("GatherQmmQ4");
}

// The default for an uncalibrated board: kBatchWorkFallback (shortest
// submissions). Under-budging costs a little submit overhead; over-budging is
// the stutter the cap exists to prevent.
inline uint64_t batch_work_fallback() {
  return kBatchWorkFallback;
}

// Test hook (issue 202): a value >= 0 replaces the budget for the whole process (0 turns the cap off), -1 (the default) leaves the
// environment variable and the board table in charge. The environment variable is read once per process, so a test that compares a
// split run with an unsplit one in the same process needs this. Atomic because primitives evaluate on the stream's worker thread.
inline std::atomic<long long>& batch_work_budget_test_override() {
  static std::atomic<long long> value{-1};
  return value;
}

inline uint64_t batch_work_budget(
    std::string_view device_name,
    bool has_prefill = false,
    bool has_moe_gather = false,
    bool has_moe_gather_q4 = false) {
  if (const long long forced = batch_work_budget_test_override().load(
          std::memory_order_relaxed);
      forced >= 0) {
    return static_cast<uint64_t>(forced);
  }
  // The env override is a process setting: read it once. A set but
  // non-positive value disables the cap, so "set" and its value stay
  // separate statics (issue 207).
  static const bool have_env =
      omarchy::env_str("MLX_OMARCHY_BATCH_WORK") != nullptr;
  static const long long env_value =
      have_env ? std::atoll(omarchy::env_str("MLX_OMARCHY_BATCH_WORK")) : 0;
  if (have_env) {
    return env_value > 0 ? static_cast<uint64_t>(env_value) : 0;
  }
  // Per-device calibration, cached on the name: the call sites run this
  // once per evaluated node, where the uncached path costs one getenv
  // plus an eight-row scan (75 ns measured on x86 with 81 environment
  // entries, issue 207 review), and the name comes from
  // hardware_capabilities(), a stable reference, so a one-entry
  // thread_local compare is enough. The name is copied so a caller
  // passing a temporary cannot leave a dangling view in the cache.
  thread_local std::string cached_name;
  thread_local uint64_t cached_budget = 0;
  thread_local uint64_t cached_prefill_budget = 0;
  thread_local uint64_t cached_moe_decode_budget = 0;
  thread_local uint64_t cached_moe_q4_decode_budget = 0;
  thread_local bool cached = false;
  if (cached && cached_name == device_name) {
    if (has_moe_gather_q4) {
      return cached_moe_q4_decode_budget;
    }
    if (has_moe_gather) {
      return cached_moe_decode_budget;
    }
    return has_prefill ? cached_prefill_budget : cached_budget;
  }
  const uint64_t budget = calibrated_batch_work(device_name);
  const uint64_t prefill = calibrated_prefill_batch_work(device_name);
  const uint64_t moe_decode = calibrated_moe_decode_batch_work(device_name);
  cached_budget = budget > 0 ? budget : batch_work_fallback();
  cached_prefill_budget = prefill > 0 ? prefill : batch_work_fallback();
  cached_moe_decode_budget =
      moe_decode > 0 ? moe_decode : batch_work_fallback();
  const uint64_t moe_q4_decode =
      calibrated_moe_q4_decode_batch_work(device_name);
  cached_moe_q4_decode_budget =
      moe_q4_decode > 0 ? moe_q4_decode : batch_work_fallback();
  cached_name.assign(device_name);
  cached = true;
  if (has_moe_gather_q4) {
    return cached_moe_q4_decode_budget;
  }
  if (has_moe_gather) {
    return cached_moe_decode_budget;
  }
  return has_prefill ? cached_prefill_budget : cached_budget;
}
// The one flush predicate for the open batch, shared by the eager
// evaluator (eval.cpp) and the compiled-tape recorder (compiled.cpp) so
// both close batches at the same points. omarchy_runtime_tests drives it
// deterministically with synthetic dispatch sequences and asserts the
// number of submissions and their boundaries; no GPU involved.
inline bool batch_over_budget(
    int nodes,
    uint64_t work,
    int node_budget,
    uint64_t work_budget) {
  return nodes >= node_budget || (work_budget > 0 && work >= work_budget);
}
// Dispatch-granularity companion to batch_over_budget: true when
// appending a dispatch of `next_groups` work-groups would push an
// already-open batch over `work_budget`. The node-level predicate sees
// the batch only after a node appended all of its dispatches, so a node
// can carry a submission past the budget by its whole dispatch total (a
// width-K speculative-verify round was observed submitting 148817
// work-groups against a 120000 row before the driver reported
// VK_ERROR_DEVICE_LOST, receipts/2026-12-06-b60-batch-work). Flushing
// before the crossing dispatch keeps a submission at or under the
// budget unless one dispatch's grid alone exceeds it - a single kernel
// launch cannot be split. Work-budget 0 is the uncapped opt-out, and an
// empty batch (batch_work 0) never flushes: a lone oversized dispatch
// must record somewhere.
inline bool batch_work_would_exceed(
    uint64_t batch_work,
    uint64_t next_groups,
    uint64_t work_budget) {
  return work_budget > 0 && batch_work > 0 &&
      (batch_work >= work_budget || next_groups > work_budget - batch_work);
}
// Byte budget for the same batch: freed intermediates stay pinned in the
// allocator quarantine until their batch submits and drains, so the open
// batch may hold at most 1/16 of the allocator memory limit in such bytes
// before the evaluator flushes it. Up to five generations can be pinned at
// once (four ring slots in flight plus the one-generation-late quarantine
// release), so the bound keeps batching-owed memory under a third of the
// limit. A 2,048-token Qwen2.5-0.5B forward held 8.11 GB in one 257-node
// batch against Honeykrisp's 7.56 GiB heap without this (2026-09-08).
inline constexpr size_t kBatchByteBudgetDivisor = 16;

// Deferred commits (DEC-23): keep the open batch across graph-eval
// boundaries so consecutive evals share one command buffer and one
// submission instead of one submission per eval. Under defer, finalize()
// returns without committing and Event::signal queues its semaphore signal
// onto the open batch instead of self-submitting; the batch still closes at
// the node/byte budgets inside eval() and whenever a waiter needs the work
// (Event::wait, host reads, GPU-side event waits flush every encoder that
// owes a deferred signal first). On the M6 (G18G), where each vkQueueSubmit
// costs driver helper work, the eval-boundary commits were ~4 submissions
// per decode token; deferral leaves the per-token host read as the single
// commit point. On the M5 family (G17C/G17S/G17D) the eval-boundary
// submits were measured neutral on 2B decode (0.999x median, ids
// identical, omarchy-mlx#1615): the 100000 batch-work row already keeps
// a decode token inside one submit, so the default stays opt-in there.
// GFX1201 (RX 9070, RADV on aarch64) stays opt-in too: 48 interleaved
// ABBA legs measured +1.5% mean / +2.6-4.8% median on 2B decode, but
// per-cycle pairing does not exclude a null effect under ambient load
// (receipts/2026-12-15-w7p-gfx1201-defer-commit.md).
// MLX_OMARCHY_DEFER_COMMIT=1 enables it on any part, =0 disables it
// everywhere.
inline std::atomic<long long>& defer_commits_test_override() {
  static std::atomic<long long> value{-1};
  return value;
}

inline bool defer_commits_enabled(std::string_view device_name) {
  if (const long long forced = defer_commits_test_override().load(
          std::memory_order_relaxed);
      forced >= 0) {
    return forced != 0;
  }
  static const bool have_env =
      omarchy::env_str("MLX_OMARCHY_DEFER_COMMIT") != nullptr;
  if (have_env) {
    static const long long env_value =
        std::atoll(omarchy::env_str("MLX_OMARCHY_DEFER_COMMIT"));
    return env_value != 0;
  }
  // GFX1201 (RX 9070, RDNA4, RADV on aarch64) was measured here:
  // 48 interleaved ABBA legs at +1.5% mean decode on Qwen3.8-2B-4bit,
  // per-cycle paired ratios not excluding a null effect — measured,
  // not established, so the default stays G18G-only and the part opts
  // in via the env
  // (receipts/2026-12-15-w7p-gfx1201-defer-commit.md).
  return device_name.find("G18G") != std::string_view::npos;
}

// Greedy earliest-wave schedule for one batch: level[i] is the smallest
// wave index such that every earlier tape node that node i hazards sits
// in a strictly smaller wave. A hazard is RAW (i reads a range an earlier
// node writes), WAW, or WAR (i writes a range an earlier node reads) over
// the exact tracked byte ranges. Nodes of equal level are pairwise
// hazard-free, so a stream that emits waves in tape order with one full
// dependency barrier between waves preserves every dependency of the tape
// order while letting hazard-free nodes run concurrently. Public so tests
// can assert the schedule contract without a device.
MLX_API std::vector<uint32_t> wave_levels(std::span<const WaveNode> nodes);

class MLX_API CommandEncoder
    : public std::enable_shared_from_this<CommandEncoder> {
 public:
  explicit CommandEncoder(Device& device, int stream_index = -1);
  ~CommandEncoder();

  CommandEncoder(const CommandEncoder&) = delete;
  CommandEncoder& operator=(const CommandEncoder&) = delete;

  // Record the array's buffer as referenced by the open batch. The raw
  // buffer is stamped kPendingCompletion now and with the submission's
  // completion value at submit(); the allocator quarantine keeps a
  // buffer whose array died mid-flight out of the reuse cache until the
  // driver provably finished that submission. No shared_ptr is held:
  // eager donation (is_donatable) must see the input's refcount at 1.
  void add_temporary(const array& arr) {
    std::lock_guard<std::recursive_mutex> op_lk(op_mutex_);
    auto data = arr.data_shared_ptr();
    if (!data) {
      return;
    }
    auto* buf = static_cast<VulkanBuffer*>(data->buffer().ptr());
    if (!buf) {
      return;
    }
    allocator().note_batch_buffer(buf);
    batch_buffers_.insert(buf);
    if (capture_) {
      capture_->held.push_back(data);
    }
  }

  // Record one dispatch binding's owning buffer exactly like
  // add_temporary records an array: ComputeBinding::owner covers the
  // buffers a dispatch binds that no add_temporary call registered
  // (plain input and output arrays), which otherwise could be freed
  // with completion == 0 while the queued commands still reference
  // them, and then be recycled or destroyed mid-flight.
  // PAR-96: one bf16-to-f32 activation widen per (x buffer, element
  // offset, element count) per batch instead of one per QMM call. The
  // attention and MLP QMMs of a layer read the same activation, and
  // sibling dispatches bound on the shared f32 buffer are read-after-
  // read: they launch barrier-free behind the first QMM instead of
  // each paying the dependent-to-coopmat boundary (~1.5 ms apiece on
  // AGX). Entry validity is the source buffer's write epoch, which
  // survives tracker clears, so a rewritten or recycled source can
  // never alias stale content. Disabled under wave scheduling, whose
  // tracker state updates at emit time rather than record time.
  const array* find_widened_x_f32(
      VkBuffer buffer,
      uint64_t elem_offset,
      uint64_t elem_count,
      Dtype target_dtype = float32);
  void note_widened_x_f32(
      VkBuffer buffer,
      uint64_t elem_offset,
      uint64_t elem_count,
      array widened);

  void note_binding_owner(const void* owner) {
    std::lock_guard<std::recursive_mutex> op_lk(op_mutex_);
    auto* buf = static_cast<VulkanBuffer*>(const_cast<void*>(owner));
    if (!buf) {
      return;
    }
    allocator().note_batch_buffer(buf);
    batch_buffers_.insert(buf);
  }

  // Handlers run on the device completion thread when this submission's
  // GPU work finishes.
  void add_completed_handler(std::function<void()> task) {
    std::lock_guard<std::recursive_mutex> op_lk(op_mutex_);
    completed_handlers_.push_back(std::move(task));
  }

  bool needs_commit() const {
    std::lock_guard<std::recursive_mutex> op_lk(op_mutex_);
    return node_count_ > 0;
  }

  // Deferred event signals (defer_commits_enabled): an Event::signal that
  // queued onto this batch without committing. Setting the flag also
  // registers the encoder in a process-wide set so flush_deferred_signal_
  // encoders() can reach encoders owned by other threads; the flag clears
  // at submit() and the entry is dropped by the flush or the destructor.
  void note_deferred_signals();

  bool deferred_signals_pending() const {
    return deferred_signals_pending_;
  }

  // True while eval_compiled_tape is recording a tape node's dispatches.
  // Set around each node's primitive.eval_gpu call; the GPU profiler
  // tags per-dispatch events with it so dispatch counts attribute
  // between the tape and eager paths. Recording is single-threaded per
  // encoder, so a plain bool is safe.
  bool in_tape_recording{false};

  // Per-stream GPU load balancing (ml-explore/mlx#5133).
  // Returns false if this stream must wait for its budget before the next op.
  bool check_budget();
  void wait_for_budget();
  bool stream_budget_reached() const {
    std::lock_guard<std::recursive_mutex> op_lk(op_mutex_);
    return budget_ops_ > 0 && budget_ops_ < StreamBudget::kNoLimit &&
        node_count_ >= budget_ops_;
  }
  void set_suppress_budget(bool suppress) {
    std::lock_guard<std::recursive_mutex> op_lk(op_mutex_);
    suppress_budget_ = suppress;
  }

  // Nodes recorded in the open batch. The evaluator flushes the batch at
  // kBatchNodeBudget so a long graph cannot pin unbounded temporaries
  // behind one open command buffer.
  int nodes() const {
    std::lock_guard<std::recursive_mutex> op_lk(op_mutex_);
    return node_count_;
  }

  // Summed dispatch work-group counts of the open batch: the bounded
  // GPU-time proxy the work budget flushes on (batch_work_budget).
  uint64_t batch_work() const {
    std::lock_guard<std::recursive_mutex> op_lk(op_mutex_);
    return batch_work_;
  }

  // True once the open batch has recorded a prefill / tiled-matrix kernel
  // (is_prefill_work_kernel_name), so batch_work_budget() can apply a tighter
  // prefill cap without splitting single-submit decode steps.
  bool batch_has_prefill() const {
    std::lock_guard<std::recursive_mutex> op_lk(op_mutex_);
    return batch_has_prefill_;
  }

  // True once the open batch has recorded a 1-token MoE gather-QMM decode
  // kernel (is_moe_gather_decode_kernel_name), so batch_work_budget() can
  // apply a board's moe_decode_budget when the batch is not a prefill batch.
  bool batch_has_moe_gather() const {
    std::lock_guard<std::recursive_mutex> op_lk(op_mutex_);
    return batch_has_moe_gather_;
  }

  // True once the open batch has recorded an affine-4-bit GatherQmmQ4*
  // MoE gather decode kernel, so batch_work_budget() can apply a board's
  // moe_q4_decode_budget.
  bool batch_has_moe_gather_q4() const {
    std::lock_guard<std::recursive_mutex> op_lk(op_mutex_);
    return batch_has_moe_gather_q4_;
  }

  // True when nothing is recorded, nothing is queued for submission, and
  // no batch buffers are pending stamping: the encoder owns no GPU work
  // and no lifetime obligations. An Event::signal issued on this state
  // moves the target timeline counter from the host instead of
  // submitting a signal-only command buffer; the batch-buffer check is
  // what makes the flush contract explicit — a signal on an encoder that
  // still owes a batch flush takes the queued path, which submits and
  // releases.
  bool idle() const {
    std::lock_guard<std::recursive_mutex> op_lk(op_mutex_);
    return !recording_ && pending_.empty() && wait_semaphores_.empty() &&
        signal_semaphores_.empty() && completed_handlers_.empty() &&
        batch_buffers_.empty();
  }

  // Synchronously stage a fresh R8_UINT page, independent of the open batch.
  std::shared_ptr<TexturePage> dispatch_texture_upload(
      VkExtent2D extent,
      std::span<const uint8_t> texels,
      bool request_sparse);

  // Detach and free a sparse page's memory, keeping its image. The caller
  // must first retire all GPU work that reads the page. On a timeout the
  // memory stays allocated until the unbind fence retires.
  void unmap_texture_page(const std::shared_ptr<TexturePage>& page);

  // Back an unmapped sparse page with fresh memory and upload |texels|.
  void map_texture_page(
      const std::shared_ptr<TexturePage>& page,
      std::span<const uint8_t> texels);

  // Record a device-to-device buffer copy. Both buffers must have
  // VK_BUFFER_USAGE_TRANSFER_* usage bits (all backend buffers do).
  void copy_buffer(
      VkBuffer src,
      VkBuffer dst,
      VkDeviceSize size,
      VkDeviceSize src_offset = 0,
      VkDeviceSize dst_offset = 0);

  // Record one compute dispatch. The binding count must not exceed the
  // device's runtime budget (ComputeRuntime::binding_limit()); kernels
  // needing more refuse by name at the primitive that builds them.
  void dispatch_compute(
      ComputeKernel kernel,
      std::span<const ComputeBinding> bindings,
      const ComputeParams& params,
      uint32_t group_count_x,
      uint32_t group_count_y = 1,
      uint32_t group_count_z = 1);
  void dispatch_compute(
      const std::string& cache_key,
      std::span<const uint32_t> spirv,
      std::span<const ComputeBinding> bindings,
      const ComputeParams& params,
      uint32_t group_count_x,
      uint32_t group_count_y = 1,
      uint32_t group_count_z = 1);
  // The metal2vk route: an explicit entry point and specialization
  // constants (clspv modules name entries after the kernel and take the
  // workgroup size from spec constants 0..2). The cache key must already
  // distinguish the specialization values.
  void dispatch_compute(
      const std::string& cache_key,
      std::span<const uint32_t> spirv,
      const std::string& entry_name,
      const VkSpecializationInfo* spec,
      std::span<const ComputeBinding> bindings,
      const ComputeParams& params,
      uint32_t group_count_x,
      uint32_t group_count_y = 1,
      uint32_t group_count_z = 1);

  // Record a four-byte-word fill. Size and offset must be multiples of 4.
  void fill_buffer(
      VkBuffer dst,
      uint32_t value,
      VkDeviceSize size,
      VkDeviceSize offset = 0);

  // Timeline semaphore operations for Event support. Waits apply to this
  // stream's next submission; signals are flushed by commit(). The keepalive
  // token (the owning Event's shared state) must stay held until the
  // submission completes: a queued wait or signal never stores a bare
  // VkSemaphore whose owner could be destroyed first.
  void add_semaphore_wait(
      VkSemaphore semaphore,
      uint64_t value,
      std::shared_ptr<void> keepalive) {
    std::lock_guard<std::recursive_mutex> op_lk(op_mutex_);
    std::lock_guard<std::mutex> lk(pending_sem_mutex_);
    wait_semaphores_.push_back({semaphore, value, std::move(keepalive)});
  }

  void add_semaphore_signal(
      VkSemaphore semaphore,
      uint64_t value,
      std::shared_ptr<void> keepalive,
      std::function<void(uint64_t)> on_submit = {}) {
    std::lock_guard<std::recursive_mutex> op_lk(op_mutex_);
    std::lock_guard<std::mutex> lk(pending_sem_mutex_);
    signal_semaphores_.push_back(
        {semaphore, value, std::move(keepalive), std::move(on_submit)});
  }

  // Submit recorded work, semaphore operations, and completion handlers.
  // Eager: every finalize flushes, one op-granular submission. Deeper
  // batching was measured (2026-09-03) and made generation 4.5x SLOWER:
  // the evaluator throttles at MAX_ACTIVE_TASKS with finalize plus
  // wait_for_one, so any flush granularity coarser than one op converts
  // its pipelined wait into a stop-and-wait proportional to batch
  // execution time — worse with deeper batches and longer models, never
  // better. A future attempt must flush when the scheduler would block,
  // not on a node budget (upstream-shape work). Safe to call repeatedly;
  // a no-op when nothing is pending. The reason tag rides the rtmod
  // SUBMIT trace line (DEC-41 callsite census).
  void commit(const char* reason = "commit");

  // Submit pending work and block (bounded) until it completes.
  void synchronize(const char* reason = "explicit");

  // Order this stream's next submission after every submission reserved so
  // far on any stream, without a host join: the ordering rides the next
  // submission as a timeline wait on the device completion semaphore. This
  // is the device-visible equivalent of a drain for GPU work. It cannot
  // order host writes to mapped memory, which still need synchronize().
  void wait_outstanding_submissions();

  // Persistent per-stream counter pool for the fused split-K merge (sdpa_decode_split_p1m.comp). Each head owns two
  // uint words — an arrival count and a publish count — and the merging workgroup resets both, so the pool is
  // self-cleaning: it needs zeroing only once, at (re)allocation. Sized to the largest head count seen.
  ComputeBinding sdpa_merge_counters(uint32_t heads);

  // True when every submission queued through this encoder has completed
  // and its handlers have run, and no batch is open with un-submitted
  // work. Host reads of input bytes are then sound.
  bool synchronized() const {
    std::lock_guard<std::recursive_mutex> op_lk(op_mutex_);
    return node_count_ == 0 &&
        (last_completion_ == 0 ||
         device_.completions().drained_value() >= last_completion_);
  }

  // True when any recorded-but-unsubmitted work of the open batch writes
  // buf (buffer-level, conservative: any byte counts). A buffer stamped
  // kPendingCompletion by read-only bindings only has no pending
  // mutation, so a host read of its mapped storage is safe. Unlike
  // tracker_ this set never forgets a write mid-batch: barriers order
  // earlier work but do not drain it. Cleared at the batch boundary.
  bool pending_write_touches(VkBuffer buf) const {
    return pending_write_bufs_.count(buf) != 0;
  }
  void note_pending_write(VkBuffer buf) {
    pending_write_bufs_.insert(buf);
  }

  // True when vb was noted into this encoder's open batch, for any
  // access. A kPendingCompletion stamp on a buffer this encoder does not
  // hold means another encoder's batch (or a stale stamp) — its writes
  // are invisible to pending_write_touches().
  bool batch_holds(const VulkanBuffer* vb) const {
    std::lock_guard<std::recursive_mutex> op_lk(op_mutex_);
    return batch_buffers_.count(const_cast<VulkanBuffer*>(vb)) != 0;
  }

  Device& device() {
    return device_;
  }

  uint16_t timeline_id() const noexcept {
    return encoder_id_;
  }

  uint64_t last_submitted_completion() const {
    std::lock_guard<std::recursive_mutex> op_lk(op_mutex_);
    return last_completion_;
  }

  // Return a 256-byte zero-initialized ticket buffer slice for the current
  // open batch so QmmVecQ4ResNorm* can elect its last finishing workgroup
  // without overlapping in-flight batches or competing encoders.
  ComputeBinding resnorm_ticket_binding();

  // Same protocol as resnorm_ticket_binding, one u32 ticket per work row
  // (64 slots per stride): Inkling split conv+norm last-chunk apply and
  // the fused MoE router scores->topk handoff elect their last finishing
  // workgroup per row without a tail dispatch. A slot returns to 0 after
  // use, so the buffer self-cleans between dispatches.
  ComputeBinding split_ticket_binding();

  // Distinct buffers bound to the open batch. A persistent buffer bound
  // by many dispatches counts once (pre-binding), so this stays small on
  // weight/KV-heavy graphs.
  size_t open_batch_buffer_count() const {
    std::lock_guard<std::recursive_mutex> op_lk(op_mutex_);
    return batch_buffers_.size();
  }

 private:
  // A semaphore operation pending in this encoder, plus the ownership token
  // that keeps the semaphore's owner alive until GPU completion. Signals may
  // carry an on_submit hook: the encoder fires it with the submission's
  // completion value so the Event can publish the generation that actually
  // carries its signal (deferred signals do not know it at queue time).
  struct PendingSemaphore {
    VkSemaphore semaphore;
    uint64_t value;
    std::shared_ptr<void> keepalive;
    std::function<void(uint64_t)> on_submit;
  };

  // One command buffer and one reusable execution-start marker. The event
  // is reset from the host only after this slot's prior completion drained,
  // then set by the device at the head of the next command buffer. It is not
  // destroyed with the encoder because a watchdog error can leave it pending;
  // vkDestroyDevice releases it with the command pool.
  static constexpr int kInFlightCommandBuffers = 4;
  struct Slot {
    VkCommandBuffer cmd{VK_NULL_HANDLE};
    VkEvent started{VK_NULL_HANDLE};
    uint64_t in_flight{0};
  };

  // Descriptor-set pool cache: sets are allocated from a large pool that
  // is created once per kDescriptorSetsPerPool dispatches instead of a
  // pool create/destroy per dispatch. A retired pool is kept alive until
  // the submission recording at retirement time completes, which is after
  // every submission whose batches allocated from it (timeline order).
  static constexpr uint32_t kDescriptorSetsPerPool = 2048;
  VkDescriptorSet acquire_descriptor_set(ComputeRuntime& compute);
  void dispatch_compute_pipeline(
      VkPipeline pipeline,
      ComputeKernel profile_kernel,
      std::span<const ComputeBinding> bindings,
      const ComputeParams& params,
      uint32_t group_count_x,
      uint32_t group_count_y,
      uint32_t group_count_z);
  void upload_device_local_if_needed(
      VulkanBuffer* vb,
      bool read,
      bool write,
      VkDeviceSize offset,
      VkDeviceSize range,
      bool exact_write_coverage);
  static void commit_device_local_write(VulkanBuffer* vb);

  // Pick a completed ring slot (joining the oldest only when all are in
  // flight) and begin recording into it.
  void ensure_recording();

  // Join this encoder's newest in-flight submission (if any) through the
  // CompletionDispatcher, clear last_completion_, and invalidate
  // noncoherent host mappings. Guarantees the newest command buffer has
  // left the pending state.
  void join_last_completion(const char* reason);
  void submit(const char* reason = "commit");

  // Dependency-gated barrier state (MLX_OMARCHY_GATED_BARRIERS, default
  // ON since 2026-09-29; set 0 to restore the unconditional pre+post
  // barriers). Buffer ranges recorded by the open batch since the last
  // barrier: a node skips its barrier only when neither its reads nor
  // its writes overlap an unsynced range. Dispatch bindings carry the
  // SPIR-V reflected read/write split, so read-read pairs skip.
  // head_synced_ marks the batch-head dependency resolved: the first
  // node of a fresh batch decides the boundary barrier on the carried
  // tracker (overlap or the access-budget fallback -> barrier; provably
  // disjoint ranges -> skip, riding the submission's in-order wait).
  // M2D-6, phase 2 of docs/research/m2d6-boundary-barrier-design.md.
  static bool gated_barriers();

  // Wave scheduling (MLX_OMARCHY_WAVE_SCHED, per-part default; requires gated
  // barriers). Arrival-ordered nodes buffered by the open batch instead
  // of recording straight into the command buffer; submit() records them
  // in wave_levels() order with one full dependency barrier between
  // waves. A hazard-free node therefore runs concurrently with its wave
  // instead of serializing behind a barrier its tape neighbors induced.
 public:
  struct PendingNode {
    enum class Kind : uint8_t { Dispatch, Copy, Fill, Update };
    Kind kind{Kind::Dispatch};
    // Profiler attribution, captured at arrival (emit happens later, at
    // submit): the evaluating primitive's name and the tape flag.
    std::string_view prim{};
    uint32_t tape{0};
    uint64_t host_t0{0};
    // Dispatch payload:
    VkPipeline pipeline{VK_NULL_HANDLE};
    ComputeKernel profile_kernel{};
    std::array<ComputeBinding, kComputeBindingBudget> bindings{};
    uint32_t binding_count{0};
    ComputeParams params{};
    uint32_t group_count_x{1};
    uint32_t group_count_y{1};
    uint32_t group_count_z{1};
    VkDescriptorSet descriptor_set{VK_NULL_HANDLE};
    // Copy/fill/update payload:
    VkBuffer src{VK_NULL_HANDLE};
    VkBuffer dst{VK_NULL_HANDLE};
    VkDeviceSize size{0};
    VkDeviceSize src_offset{0};
    VkDeviceSize dst_offset{0};
    VkDeviceSize write_offset{0};
    uint32_t value{0};
    std::vector<uint8_t> update_data{};
    // Hazard access sets (exact tracked ranges):
    std::array<TrackedRange, kComputeBindingBudget> rd{};
    std::array<TrackedRange, kComputeBindingBudget> wr{};
    uint32_t nr{0};
    uint32_t nw{0};
  };

 private:
  std::vector<PendingNode> pending_;

 public:
  // --- Imported-graph dispatch replay (M4 Arm 2) ---
  // begin_capture()/end_capture() bracket one fixed-shape tape eval:
  // every PendingNode the batch records while the flag is set is also
  // appended to capture_->nodes (all record modes), dispatch bindings
  // are scanned against the leaf map so replay can rebind the caller's
  // fresh input buffers, and every bound/held array's data_shared_ptr
  // lands in capture_->held so the intermediate buffers stay pinned for
  // the cache's lifetime. replay() pushes the recorded nodes back into
  // pending_ (rebinding leaf slots and re-deriving patched offsets
  // first) and emits them through the normal wave machinery, so hazard
  // ordering comes from the recorded rd/wr sets.
  struct ReplayLeaf {
    uint32_t node_idx;
    // Dispatch: index into PendingNode::bindings. Transfer nodes take
    // the sentinels below (src for Copy, dst for Copy/Fill/Update).
    uint32_t slot;
    uint32_t input_idx;
    VkBuffer old_buffer;
    TrackedRange old_range;
    // True when the binding keeps its captured buffer at replay instead
    // of rebinding the caller's input — the sink contract for write
    // leaves on inputs the graph does not return (Capture::
    // plan_write_sinks). The captured input's data stays pinned in
    // Capture::held, so the dead store lands on private scratch.
    bool sink{false};
  };
  static constexpr uint32_t kReplaySrcSlot = UINT32_MAX - 1;
  static constexpr uint32_t kReplayDstSlot = UINT32_MAX - 2;
  // A caller input keyed for leaf detection: the buffer alone is not
  // enough — allocator arenas pack unrelated arrays into one VkBuffer,
  // so the binding's tracked byte window must equal the input's.
  struct ReplayLeafInput {
    uint32_t input_idx;
    VkDeviceSize offset;
    VkDeviceSize end;
  };
  struct ReplayPatchDim {
    uint32_t input_idx;
    uint32_t word_idx;
    int64_t stride_items;
    // Eager per-axis window the replayed word must satisfy
    // (compute_dynamic_offset_host): 0 <= start <= dim - win. Without
    // these a replay could write outside the update window the eager
    // path would refuse.
    int64_t dim;
    int64_t win;
  };
  // Re-derives params.output_offset on a captured strided-copy dispatch:
  // items_offset = base + sum(word[dims[i].word_idx] * dims[i].stride),
  // written back divided by |divisor| (the u128 element grouping).
  // span_lo/span_hi are the destination window's signed span in element
  // units — the out_lo/out_hi the eager strided copy accumulates before
  // rejecting a window whose index span leaves i32 (copy.cpp). Replay
  // must apply the same bound: a re-derived offset that eager would
  // refuse aborts to the eager path instead of being submitted.
  struct ReplayPatch {
    uint32_t node_idx;
    uint64_t base_items;
    uint32_t divisor;
    int64_t span_lo;
    int64_t span_hi;
    std::vector<ReplayPatchDim> dims;
  };
  struct Capture {
    // Recipe-owned scratch for encoder-internal counter buffers bound
    // under capture (resnorm/split tickets, sdpa merge counters). A
    // captured node bakes one fixed offset, so sharing the encoder's
    // rotating in-flight pool lets a replay collide with live work
    // holding the same slot — and the captured zero-fill would clobber
    // slots live submissions still owe a completion to. These buffers
    // belong to the recipe entry and are freed when it dies.
    struct RecipeBufs {
      ~RecipeBufs() {
        if (!runtime_alive()) {
          return;
        }
        for (auto* b : {&resnorm_ticket, &split_ticket, &sdpa_counter}) {
          if (b->ptr()) {
            allocator().free(*b);
          }
        }
      }
      mlx::core::allocator::Buffer resnorm_ticket{nullptr};
      mlx::core::allocator::Buffer split_ticket{nullptr};
      mlx::core::allocator::Buffer sdpa_counter{nullptr};
      uint32_t sdpa_counter_words{0};
    };
    std::unordered_map<VkBuffer, ReplayLeafInput> leaf_map;
    std::vector<PendingNode> nodes;
    std::vector<ReplayLeaf> leaves;
    std::vector<ReplayPatch> patches;
    std::vector<std::shared_ptr<array::Data>> held;
    std::shared_ptr<RecipeBufs> recipe_bufs;
    bool dirty{false};
    // Restricts leaf rebinds to read bindings: marks |sink| on every
    // leaf that writes a caller input's window — and on every leaf-read
    // of that window after the first write — when the graph does not
    // return that input as an output (no |out_src| entry names it).
    // Inputs the graph returns rebind normally (the in-place donation
    // contract). Returns false when a single binding is read and
    // written by its own node — a read-modify-write leaf cannot split
    // and the recipe must stay eager. The caller pins each surviving
    // input's data in |held| so sunk writes land on a live buffer.
    bool plan_write_sinks(
        const std::vector<int>& out_src,
        std::unordered_set<uint32_t>& pin_inputs);
  };
  bool capturing() const {
    return capture_ != nullptr;
  }
  void begin_capture(std::unordered_map<VkBuffer, ReplayLeafInput> leaf_map);
  // Drains the capture state; returns nullptr when capture_abort marked
  // it dirty (a node no replay recipe exists for arrived mid-capture).
  std::unique_ptr<Capture> end_capture();
  void capture_abort();
  // Nodes recorded so far this capture; the DSU offset patch uses it to
  // verify its strided copy landed as exactly one dispatch.
  uint32_t capture_node_count() const {
    return capture_ ? static_cast<uint32_t>(capture_->nodes.size())
                    : UINT32_MAX;
  }
  // Register a params.output_offset patch against the last captured
  // node. idx resolves to a caller input through the leaf map;
  // |captured_items_offset| is the full item offset the node recorded
  // (pre-u128 division) and |dims| describes how to re-derive it.
  void capture_output_offset_patch(
      const array& idx,
      uint64_t captured_items_offset,
      int64_t itemsize,
      int64_t span_lo,
      int64_t span_hi,
      std::vector<ReplayPatchDim> dims);
  // Pin one array's buffer for the cache's lifetime; called from
  // add_temporary and the eval loop while capturing.
  void capture_hold(const array& arr);
  // The in-flight capture's recipe-owned scratch, created on first use.
  Capture::RecipeBufs& capture_bufs();
  // True while capturing when |a|'s tracked byte window equals a caller
  // input's — host-read bytes from it must not be baked into a recipe.
  bool capture_leaf_matches(const array& a) const;
  bool capture_leaf_view(const array& a) const;
  // Mark the in-flight capture unusable; end_capture then drops it.
  void capture_mark_dirty();
  // Rebind leaf slots to |inputs|, re-derive patched offsets from the
  // current index words, push every node into pending_, and emit.
  // Returns false when an index input's host words are not readable
  // now (same readiness gate as DynamicSliceUpdate::eval_gpu's host
  // read); nothing is emitted on failure, so the caller runs eager.
  bool replay(const Capture& cap, const std::vector<array>& inputs);
  // The exact gate set replay() applies before emitting anything:
  // every patch-referenced index input must pass the host-words
  // readiness check and every leaf input must carry a real VkBuffer.
  // import_replay::call_chain runs it once per chained copy up front —
  // replay() emits straight into the open command buffer, so a failure
  // discovered mid-chain could not be rolled back; with all copies
  // pre-flighted the loop below cannot fail.
  bool replay_preflight(
      const Capture& cap,
      const std::vector<array>& inputs);
  void capture_note(const PendingNode& node);
  // Emit any buffered PendingNodes into the current command buffer now
  // (replay() uses it to order output copies after the replayed list).
  void emit_pending();

 private:
  static bool wave_sched();
  static bool wave_diag();
  // Record the buffered nodes in wave order (wave_levels), one full
  // dependency barrier between waves plus the batch-head barrier, and
  // update the tracker exactly like the tape-order path. Called from
  // submit() before the command buffer is closed.

  /* Phase-1 dependency-export (design 22b395d): per-dispatch records
   * computed from the GATED_BARRIERS tracker, stored host-side, not
   * consumed yet (the driver learns nothing until phase 2). */
  struct DepRecord {
    uint32_t disjoint;
    uint32_t usc_changed;
    uint64_t seq;
  };
  static bool export_dep_masks();
  static bool dep_dump();
  static int dep_dump_n();
  std::vector<DepRecord> dep_records_;
  uint32_t dep_prev_signature_{0};
  uint32_t dep_have_prev_{0};
  uint64_t dep_seq_{0};
  void record_dependency_barrier();
  // Compute-to-compute barrier for a dispatch boundary when
  // MLX_OMARCHY_COMPUTE_BARRIER is on, the batch head is synced, and the
  // hazard that fired it does not involve recorded transfer-stage work
  // (a compute-stage barrier cannot order copies, fills or updates);
  // else the full one.
  void record_dispatch_barrier(bool hazard_with_transfer);
  // RAW/WAW of |reads|/|writes| against the recorded transfer writes,
  // plus WAR of |writes| against recorded transfer reads.
  bool hazard_involves_transfer(
      std::span<const TrackedRange> reads,
      std::span<const TrackedRange> writes) const;
  static bool compute_barrier();
  void reset_dependency_tracking();
  // Adds one dispatch to the open batch's work accounting: the work-group
  // sum and the kernel classes that select a batch_work_budget row.
  void add_batch_work(ComputeKernel kernel, uint64_t groups);
  DependencyTracker tracker_;
  bool head_synced_{false};
  // See find_widened_x_f32. Bounded; cleared on tracker reset.
  struct WidenEntry {
    VkBuffer buffer;
    uint64_t elem_offset;
    uint64_t elem_count;
    uint64_t epoch;
    // pending_ size when the widen was recorded; the wave-mode validity
    // scan reads nodes buffered after it.
    size_t note_pos;
    array widened;
  };
  std::vector<WidenEntry> widen_cache_;
  // Byte ranges touched by transfer-stage commands (copy/fill/update)
  // since the last full dependency barrier. A dispatch boundary takes the
  // compute-scoped barrier only when the hazard that fired it does not
  // involve this work; the entries stay tracked across compute barriers
  // (which cannot order transfer commands) until a full barrier clears
  // them. Replaces the transfer_since_barrier_ flag, which promoted every
  // post-transfer boundary to the full barrier regardless of the hazard.
  struct TransferAccess {
    TrackedRange range;
    bool write;
  };
  std::vector<TransferAccess> transfer_accesses_;

  Device& device_;
  uint16_t encoder_id_{0};
  VkCommandPool pool_{VK_NULL_HANDLE};
  std::array<Slot, kInFlightCommandBuffers> slots_{};
  int current_slot_{0};
  VkCommandBuffer cmd_{VK_NULL_HANDLE};
  static constexpr VkDeviceSize kResNormTicketStride = 256;
  mlx::core::allocator::Buffer resnorm_ticket_buf_{nullptr};
  mlx::core::allocator::Buffer split_ticket_buf_{nullptr};
  std::array<uint64_t, kInFlightCommandBuffers> split_ticket_in_flight_{};
  int split_ticket_slot_{-1};
  std::array<uint64_t, kInFlightCommandBuffers> resnorm_ticket_in_flight_{};
  int resnorm_ticket_slot_{-1};
  // Compute pipeline bound on cmd_ this recording. Reset at command
  // buffer begin; lets emit skip a redundant CmdBindPipeline when a run
  // of dispatches reuses one pipeline.
  VkPipeline bound_pipeline_{VK_NULL_HANDLE};
  bool recording_{false};
  int node_count_{0};
  uint64_t batch_work_{0};
  bool batch_has_prefill_{false};
  bool batch_has_moe_gather_{false};
  bool batch_has_moe_gather_q4_{false};
  uint64_t last_completion_{0};
  std::shared_ptr<StreamBudget> budget_;
  int budget_ops_{0};
  bool suppress_budget_{false};
  VkQueryPool timestamp_pool_{VK_NULL_HANDLE};
  bool slot_timestamp_armed_{false};
  VkDescriptorPool desc_pool_{VK_NULL_HANDLE};
  uint32_t desc_pool_remaining_{0};
  // Serializes every mutation of encoder state: deferred signals let a
  // waiter on another thread commit this encoder, and a foreign commit
  // is only legal when recording, queueing, and submit() cannot overlap
  // (Vulkan's external-synchronization rule). Recursive because public
  // entry points nest (synchronize -> commit -> submit, dispatch ->
  // emit_pending). Readers lock too: a foreign submit() clears the STL
  // containers these methods walk.
  mutable std::recursive_mutex op_mutex_;
  // Guards the pending semaphore lists: deferred signals let a waiter on
  // another thread commit this encoder, so queueing and submit()'s
  // snapshot must serialize against each other.
  std::mutex pending_sem_mutex_;
  std::vector<PendingSemaphore> wait_semaphores_;
  std::vector<PendingSemaphore> signal_semaphores_;
  std::atomic<bool> deferred_signals_pending_{false};
  // Raw buffers referenced by the open batch, pre-bound once each: a
  // persistent buffer (weights, KV) touched by many dispatches inserts
  // on its first binding and dedups on every later one, so submit() and
  // the allocator scan it once per batch rather than once per dispatch
  // binding. Owned by their arrays or, after free(), by the allocator
  // quarantine; the set only carries the completion stamp at submit
  // time.
  std::unordered_set<VulkanBuffer*> batch_buffers_;
  // VkBuffers written by recorded-but-unsubmitted work of the open
  // batch: dispatch write bindings, copy/fill/update destinations in
  // every mode (wave and straight-record). Backs
  // pending_write_touches(); cleared at the batch boundary.
  std::unordered_set<VkBuffer> pending_write_bufs_;
  std::unique_ptr<Capture> capture_;
  mlx::core::allocator::Buffer sdpa_counter_buf_{nullptr};
  uint32_t sdpa_counter_words_{0};
  // Descriptor pools retired during recording. They ride the dispatcher
  // payload (one-generation retire) so a set allocated from them cannot
  // outlive its pool.
  std::vector<std::shared_ptr<void>> retired_pools_;
  std::vector<std::function<void()>> completed_handlers_;

  // Per-submission scratch (the per-token arena): this storage survives
  // submit(), so emit_pending() and submit() stop re-allocating the same
  // vectors on every batch.
  std::vector<WaveNode> wave_nodes_;
  std::vector<uint32_t> wave_levels_buf_;
  std::vector<uint32_t> wave_counts_;
  std::vector<uint32_t> wave_offsets_;
  std::vector<uint32_t> wave_order_;
  std::vector<uint8_t> wave_has_transfer_;
  WaveIndex wave_index_;
  std::vector<VkSemaphore> submit_wait_sems_;
  std::vector<uint64_t> submit_wait_values_;
  std::vector<VkPipelineStageFlags> submit_wait_stages_;
  std::vector<VkSemaphore> submit_signal_sems_;
  std::vector<uint64_t> submit_signal_values_;
};

MLX_API CommandEncoder& get_command_encoder(Stream s);
std::unordered_map<int, std::shared_ptr<CommandEncoder>>&
get_command_encoders();
std::unordered_map<int, std::shared_ptr<CommandEncoder>>&
get_global_command_encoders();
void synchronize_pending_encoders();

// Commit every encoder holding a deferred event signal. Waiters call this
// before blocking on a timeline a queued signal could satisfy: the signal
// rides the owning batch's submission, which must exist for the wait to
// ever observe it.
void flush_deferred_signal_encoders();

} // namespace mlx::core::omarchy
