// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

#include "mlx/backend/omarchy/stream_budget.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace mlx::core::omarchy {

namespace {

struct Registry {
  std::mutex mtx;
  std::unordered_map<int, std::weak_ptr<StreamBudget>> budgets;
};

Registry& registry() {
  static auto* r = new Registry();
  return *r;
}

// Number of streams with an active budget.
std::atomic<int> n_limited{0};

} // namespace

StreamBudget::~StreamBudget() {
  if (limited_.load(std::memory_order_relaxed)) {
    n_limited.fetch_sub(1, std::memory_order_relaxed);
  }
}

void StreamBudget::set(double budget, double period) {
  std::lock_guard<std::mutex> lk(mtx_);
  if (!limited_.exchange(true, std::memory_order_acq_rel)) {
    n_limited.fetch_add(1, std::memory_order_relaxed);
  }
  budget_ = budget;
  period_ = period;
  used_ = 0.0;
  window_start_ = Clock::now();
  window_buffers_ = 0;
  cv_.notify_all();
}

void StreamBudget::clear() {
  std::lock_guard<std::mutex> lk(mtx_);
  if (limited_.exchange(false, std::memory_order_acq_rel)) {
    n_limited.fetch_sub(1, std::memory_order_relaxed);
  }
  used_ = 0.0;
  cv_.notify_all();
}

void StreamBudget::reset() {
  std::lock_guard<std::mutex> lk(mtx_);
  if (!limited_.load(std::memory_order_relaxed)) {
    return;
  }
  auto now = Clock::now();
  end_windows(now);
  used_ = std::max(used_ - budget_, 0.0);
  window_start_ = now;
  window_buffers_ = 0;
  cv_.notify_all();
}

double StreamBudget::usage() {
  std::lock_guard<std::mutex> lk(mtx_);
  return usage_;
}

void StreamBudget::end_windows(Clock::time_point now) {
  double elapsed = std::chrono::duration<double>(now - window_start_).count();
  double n = std::floor(elapsed / period_);
  if (n >= 1.0) {
    used_ = std::max(used_ - n * budget_, 0.0);
    window_start_ += std::chrono::round<Clock::duration>(
        std::chrono::duration<double>(n * period_));
    window_buffers_ = 0;
  }
}

double StreamBudget::expected_op_time() const {
  return samples_ < kWarmupSamples ? kDefaultOpSeconds : mean_;
}

int StreamBudget::max_ops_locked(Clock::time_point now) {
  if (!limited_.load(std::memory_order_relaxed)) {
    return kNoLimit;
  }
  if (budget_ == 0.0) {
    return 0;
  }
  end_windows(now);
  if (inflight_ >= kMaxInflight) {
    return 0;
  }
  double op_bound = samples_ < kWarmupSamples
      ? kDefaultOpSeconds
      : mean_ + kBoundK * std::sqrt(std::max(var_, 0.0));
  double free = budget_ - used_ - reserved_;
  double ops = op_bound > 0.0 ? std::floor(free / op_bound)
                              : static_cast<double>(kNoLimit);
  if (ops > 0.0) {
    return static_cast<int>(std::min(ops, static_cast<double>(kNoLimit)));
  }
  // The first buffer of a window can always start, so a stream with an op
  // larger than the budget still makes progress.
  if (window_buffers_ == 0 && inflight_ == 0 && used_ < budget_) {
    return 1;
  }
  return 0;
}

int StreamBudget::max_ops() {
  if (!limited_.load(std::memory_order_relaxed)) {
    return kNoLimit;
  }
  std::lock_guard<std::mutex> lk(mtx_);
  return max_ops_locked(Clock::now());
}

int StreamBudget::wait_for_ops(const std::function<void()>& poll_fn) {
  std::unique_lock<std::mutex> lk(mtx_);
  int ops;
  while ((ops = max_ops_locked(Clock::now())) == 0) {
    if (budget_ == 0.0) {
      cv_.wait(lk);
    } else if (inflight_ > 0 && poll_fn) {
      lk.unlock();
      poll_fn();
      lk.lock();
      if ((ops = max_ops_locked(Clock::now())) != 0) {
        return ops;
      }
      if (!limited_.load(std::memory_order_relaxed) || budget_ == 0.0) {
        continue;
      }
      auto window_end = window_start_ +
          std::chrono::ceil<Clock::duration>(
              std::chrono::duration<double>(period_));
      auto poll_wake = Clock::now() + std::chrono::milliseconds(1);
      cv_.wait_until(lk, std::min(window_end, poll_wake));
    } else {
      auto window_end = window_start_ +
          std::chrono::ceil<Clock::duration>(
              std::chrono::duration<double>(period_));
      cv_.wait_until(lk, window_end);
    }
  }
  return ops;
}

double StreamBudget::commit(int ops) {
  std::lock_guard<std::mutex> lk(mtx_);
  inflight_++;
  window_buffers_++;
  double reserved = ops * expected_op_time();
  reserved_ += reserved;
  return reserved;
}

void StreamBudget::complete(
    double reserved,
    int ops,
    double gpu_start,
    double gpu_end,
    bool measured) {
  std::lock_guard<std::mutex> lk(mtx_);
  inflight_ -= 1;
  reserved_ = std::max(reserved_ - reserved, 0.0);
  double charge;
  if (measured && ops > 0) {
    charge = std::max(gpu_end - std::max(gpu_start, last_gpu_end_), 0.0);
    last_gpu_end_ = std::max(last_gpu_end_, gpu_end);
    double x = std::max(gpu_end - gpu_start, 0.0) / static_cast<double>(ops);
    if (samples_ == 0) {
      mean_ = x;
      var_ = 0.0;
    } else {
      double d = x - mean_;
      mean_ += kAlpha * d;
      var_ = (1.0 - kAlpha) * (var_ + kAlpha * d * d);
    }
    samples_ = std::min(samples_ + 1, kWarmupSamples);
  } else {
    // The GPU times include waits or are unavailable, so charge the estimate.
    charge = reserved;
  }
  used_ += charge;
  usage_ += charge;
  cv_.notify_all();
}

std::pair<double, double> StreamBudget::unwrap_gpu_ticks(
    uint64_t raw_start,
    uint64_t raw_end,
    uint32_t valid_bits,
    double period_s) {
  std::lock_guard<std::mutex> lk(mtx_);
  const uint64_t mask = (valid_bits >= 64u || valid_bits == 0u)
      ? ~uint64_t{0}
      : ((uint64_t{1} << valid_bits) - 1u);
  const uint64_t half_range = (valid_bits >= 64u || valid_bits == 0u)
      ? (uint64_t{1} << 63)
      : (uint64_t{1} << (valid_bits - 1u));
  const uint64_t t0 = raw_start & mask;
  const uint64_t t1 = raw_end & mask;
  const uint64_t delta = (t1 - t0) & mask;

  uint64_t unwrapped_t0 = 0;
  if (!has_tick_anchor_) {
    has_tick_anchor_ = true;
    unwrapped_t0 = 0;
    unwrapped_last_tick_ = delta;
    last_raw_tick_ = t1;
  } else {
    const uint64_t diff_fwd = (t0 - last_raw_tick_) & mask;
    if (diff_fwd < half_range) {
      unwrapped_t0 = unwrapped_last_tick_ + diff_fwd;
    } else {
      const uint64_t diff_back = (last_raw_tick_ - t0) & mask;
      unwrapped_t0 =
          unwrapped_last_tick_ >= diff_back ? unwrapped_last_tick_ - diff_back : 0;
    }
    const uint64_t unwrapped_t1 = unwrapped_t0 + delta;
    if (unwrapped_t1 >= unwrapped_last_tick_) {
      unwrapped_last_tick_ = unwrapped_t1;
      last_raw_tick_ = t1;
    }
  }
  const double start_s = static_cast<double>(unwrapped_t0) * period_s;
  const double end_s = static_cast<double>(unwrapped_t0 + delta) * period_s;
  return {start_s, end_s};
}

double StreamBudget::monotonic_seconds(Clock::time_point tp) {
  static const Clock::time_point kEpoch = Clock::now();
  return std::max(std::chrono::duration<double>(tp - kEpoch).count(), 0.0);
}

std::shared_ptr<StreamBudget> make_stream_budget(int index) {
  auto budget = std::make_shared<StreamBudget>();
  auto& r = registry();
  std::lock_guard<std::mutex> lk(r.mtx);
  std::erase_if(r.budgets, [](const auto& kv) { return kv.second.expired(); });
  r.budgets[index] = budget;
  return budget;
}

std::shared_ptr<StreamBudget> get_stream_budget(int index) {
  auto& r = registry();
  std::lock_guard<std::mutex> lk(r.mtx);
  auto it = r.budgets.find(index);
  auto budget = it == r.budgets.end() ? nullptr : it->second.lock();
  if (!budget) {
    throw std::invalid_argument(
        "There is no Stream(gpu, " + std::to_string(index) + ").");
  }
  return budget;
}

bool any_stream_budget() {
  return n_limited.load(std::memory_order_relaxed) > 0;
}

} // namespace mlx::core::omarchy
