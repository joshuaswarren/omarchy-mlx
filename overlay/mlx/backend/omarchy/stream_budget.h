// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT
//
// Per-stream GPU load balancing (port of upstream ml-explore/mlx#5133 to the
// Omarchy Vulkan backend). Measures per-submission GPU time via Vulkan
// timestamp queries (with a monotonic wall-clock fallback when a driver or
// board disables submission timestamps) and paces budgeted streams using a
// one-sided Chebyshev (Cantelli) upper bound on per-op execution time.

#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <condition_variable>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <utility>

namespace mlx::core::omarchy {

class StreamBudget {
 public:
  using Clock = std::chrono::steady_clock;

  static constexpr int kNoLimit = std::numeric_limits<int>::max();
  // One-sided Chebyshev: P(x >= mean + k * std) <= 1 / (1 + k^2) = 5%.
  static constexpr double kBoundK = 4.36;
  // Weight of a new sample in the running mean and variance.
  static constexpr double kAlpha = 0.1;
  // Samples needed before the measured time per op is used.
  static constexpr int kWarmupSamples = 5;
  // Time per op to use before there are enough samples.
  static constexpr double kDefaultOpSeconds = 30e-6;
  // Max command buffers of a limited stream on the GPU at once. A small cap
  // corrects a wrong time estimate sooner.
  static constexpr int kMaxInflight = 4;

  ~StreamBudget();

  void set(double budget, double period);
  void clear();
  void reset();
  double usage();

  bool is_limited() const {
    return limited_.load(std::memory_order_relaxed);
  }

  // Max ops in a new command buffer. 0 means wait.
  int max_ops();
  // Wait until a new command buffer can start and return its max ops.
  // If `poll_fn` is non-empty and submissions are in flight, it is invoked
  // (unlocked) to drain completed GPU work without waiting for a slow
  // background poll interval.
  int wait_for_ops(const std::function<void()>& poll_fn = {});

  // Call when a command buffer with ops is committed. Return the reserved time.
  double commit(int ops);
  // Call when that command buffer completes. Set `measured` to false if its GPU
  // times include a wait or are unavailable.
  void complete(
      double reserved,
      int ops,
      double gpu_start,
      double gpu_end,
      bool measured);

  // Convert raw Vulkan GPU timestamp ticks (width `valid_bits`, period
  // `period_s` seconds/tick) into monotonic, wrap-safe seconds anchored at 0
  // on the first observation so double precision stays sub-nanosecond.
  std::pair<double, double> unwrap_gpu_ticks(
      uint64_t raw_start,
      uint64_t raw_end,
      uint32_t valid_bits,
      double period_s);

  // Convert a steady_clock time_point to seconds since a shared process epoch
  // for the monotonic fallback path.
  static double monotonic_seconds(Clock::time_point tp);

 private:
  void end_windows(Clock::time_point now);
  int max_ops_locked(Clock::time_point now);
  double expected_op_time() const;

  std::mutex mtx_;
  std::condition_variable cv_;
  std::atomic<bool> limited_{false};
  double budget_{0.0};
  double period_{0.0};
  double used_{0.0};
  double reserved_{0.0};
  int inflight_{0};
  Clock::time_point window_start_;
  int window_buffers_{0};
  // GPU end time of the latest completed buffer (for overlapping buffers).
  double last_gpu_end_{0.0};
  double usage_{0.0};

  // Running mean and variance of the GPU time per op.
  double mean_{0.0};
  double var_{0.0};
  int samples_{0};

  // GPU tick unwrap state (protected by mtx_).
  bool has_tick_anchor_{false};
  uint64_t last_raw_tick_{0};
  uint64_t unwrapped_last_tick_{0};
};

std::shared_ptr<StreamBudget> make_stream_budget(int index);
std::shared_ptr<StreamBudget> get_stream_budget(int index);
// Return true if any GPU stream currently has a budget.
bool any_stream_budget();

} // namespace mlx::core::omarchy
